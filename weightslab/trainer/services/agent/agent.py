import ast
import os
import re
import json
import time
import yaml
import logging
import threading
import pandas as pd

from abc import ABC, abstractmethod
from typing import Optional, List, Union, Literal, Callable, Dict, Any
from dotenv import load_dotenv
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# Ensure intent_prompt is accessible
from .intent_prompt import INTENT_PROMPT
from .notebook_prompt import NOTEBOOK_CODE_PROMPT
from .report_prompt import REPORT_ANALYSIS_PROMPT
from .opencode_chat import OpenCodeChat
from weightslab.data.sample_stats import SampleStatsEx
from weightslab.trainer.trainer_tools import get_layer_representations


# Set up logging
_LOGGER = logging.getLogger(__name__)


# Try to find .env in weightslab/ or parent root
env_path = Path(__file__).resolve().parents[3] / '.env'
load_dotenv(dotenv_path=env_path)
load_dotenv()


# ==========================================
# 1. PYDANTIC MODELS (Robust & Flexible)
# ==========================================

class Condition(BaseModel):
    column: str = Field(description="The column name to filter/check")
    op: Literal["==", "=", "equals", "!=", ">", "<", ">=", "<=", "between", "contains", "in", "not in", "is null", "is not null", "max", "min"] = Field(description="The operator")
    value: Optional[Union[float, int, str, List[Union[int, float, str]]]] = Field(default=None, description="The primary value")
    value2: Optional[Union[float, int]] = Field(default=None, description="The secondary value for 'between'")

class AtomicIntent(BaseModel):
    kind: Literal["keep", "drop", "sort", "group", "head", "tail", "reset", "analysis", "transform", "action", "model_info", "model_action", "noop", "clarify"] = Field(
        description="The type of operation. Use 'action' for external tasks like saving or plotting."
    )
    conditions: Optional[List[Condition]] = Field(default=None, description="Conditions for keep/drop")
    sort_by: Optional[List[str]] = Field(default=None, description="Exact column names to sort by")
    # Robustness: Accepts bool OR list of bools for multi-column sorting
    ascending: Optional[Union[bool, List[bool]]] = Field(default=None, description="True for ASC, False for DESC")
    # Robustness: Accepts (int) count OR (str) expression like "10%"
    n: Optional[Union[int, str]] = Field(default=None, description="Number of rows for head/tail (int or '10%')")
    drop_frac: Optional[float] = Field(default=None, description="Fraction of rows to drop (0.0 to 1.0)")
    keep_frac: Optional[float] = Field(default=None, description="Fraction of rows to keep (0.0 to 1.0)")
    analysis_expression: Optional[str] = Field(default=None, description="Pandas expression string for analysis queries")

    # Transformation (Column Modification)
    transform_code: Optional[str] = Field(default=None, description="Pandas expression for the new value (e.g. df['col'] * 2)")
    target_column: Optional[str] = Field(default=None, description="The column to create or modify")
    is_temporary: Optional[bool] = Field(
        default=False,
        description="True if target_column is scratch state used only to help compute a LATER step's result within this same request (e.g. two intermediate tags combined into a final one). It is dropped automatically once the whole request finishes executing. Never set this on the column the user actually asked for.",
    )

    # Future-proofing for Actions
    action_name: Optional[str] = Field(default=None, description="Name of the action (e.g. 'save_dataset')")
    action_params: Optional[Dict[str, Any]] = Field(default=None, description="Parameters for the action")

    # Model introspection / architecture management (kind="model_info"/"model_action")
    layer_query: Optional[List[Condition]] = Field(
        default=None,
        description="Conditions over layer attributes (layer_id, layer_name, layer_type, neurons_count, incoming_neurons_count, frozen) to select which layer(s) to inspect or act on. Omit to target every layer.",
    )
    model_query_expression: Optional[str] = Field(
        default=None,
        description="Pandas expression evaluated against `layers_df` for aggregate model questions (e.g. 'layers_df[\"neurons_count\"].sum()'). Use layer_query instead for simple filters.",
    )
    model_action_name: Optional[Literal["freeze", "reset", "unfreeze"]] = Field(
        default=None,
        description="Architecture operation to apply to the layer(s)/neuron(s) selected by layer_query. 'unfreeze' only ever touches currently-frozen layers/neurons.",
    )
    neuron_indices: Optional[List[int]] = Field(
        default=None,
        description="Specific neuron indices within the selected layer(s) for model_action. Omit to target the whole layer.",
    )

class Intent(BaseModel):
    reasoning: str = Field(description="The thought process or clarification question.")
    primary_goal: Literal["ui_manipulation", "data_analysis", "action", "model_management", "out_of_scope"] = Field(
        description="Whether the user wants to change the grid view, get an answer, perform an action, or inspect/manage the model's architecture."
    )
    steps: List[AtomicIntent] = Field(description="A sequence of atomic operations to execute in order.")


# ==========================================
# 2. HANDLER STRATEGY (The Logic Layer)
# ==========================================

class IntentHandler(ABC):
    def __init__(self, agent):
        self.agent = agent

    @abstractmethod
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        """Converts an atomic step into an execution dictionary."""
        pass

class SortHandler(IntentHandler):
    """Handles sorting logic. Maps 'group' intents to sort operations."""
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        # 1. Resolve columns (fuzzy match)
        raw_cols = step.sort_by or [c.column for c in step.conditions or []]
        resolved_cols = [self.agent._resolve_column(c) for c in raw_cols if c]
        resolved_cols = [c for c in resolved_cols if c] # Remove Nones

        if not resolved_cols: return None

        # 2. Determine Direction (Default: Ascending for sort, Descending for group)
        ascending = step.ascending if step.ascending is not None else (step.kind != "group")

        # 3. Safety Net: Check textual cues to override default Ascending
        if ascending is True:
            reasoning = context.reasoning.lower()
            desc_triggers = {"desc", "highest", "largest", "decreasing", "down", "worst"}

            # Force DESC for 'group' unless 'asc' is explicitly requested
            if step.kind == "group" and "asc" not in reasoning:
                ascending = False
            # Force DESC if reasoning contains trigger words
            elif any(t in reasoning for t in desc_triggers):
                ascending = False

        # 4. Broadcast boolean to match number of columns (Pandas requirement)
        if isinstance(ascending, bool):
            ascending = [ascending] * len(resolved_cols)
        elif len(ascending) < len(resolved_cols):
            ascending.extend([True] * (len(resolved_cols) - len(ascending)))

        return {
            "function": "df.sort_values",
            "params": {"by": resolved_cols, "ascending": ascending}
        }

class FilterHandler(IntentHandler):
    """Handles keep/drop logic and query construction."""
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        kind = step.kind

        # Case A: Structured Conditions
        if step.conditions:
            # Sequential Filtering Strategy: Apply filters before extrema (for "Highest X in subset Y")
            extremes = [c for c in step.conditions if c.op.lower() in ('max', 'min')]
            filters = [c for c in step.conditions if c.op.lower() not in ('max', 'min')]

            if kind == "keep" and extremes and filters:
                ops = []
                # 1. Apply standard filters
                expr_f = self.agent._build_python_mask(filters, n=None)
                if expr_f:
                    ops.append({"function": "df.apply_mask", "params": {"code": expr_f}})

                # 2. Apply extrema on the subset
                expr_e = self.agent._build_python_mask(extremes, n=step.n)
                if expr_e:
                    if step.keep_frac:
                        ops.append({"function": "df.drop", "params": {"index": f"df.index.difference(df[{expr_e}].sample(frac={step.keep_frac}).index)"}})
                    else:
                        ops.append({"function": "df.apply_mask", "params": {"code": expr_e}})
                return ops

            # Standard Logic (Single Step)
            expr = self.agent._build_python_mask(step.conditions, n=step.n)
            if not expr: return None

            if kind == "keep":
                # Handle sampling on keep result
                if step.keep_frac:
                    return {"function": "df.drop", "params": {"index": f"df.index.difference(df[{expr}].sample(frac={step.keep_frac}).index)"}}

                return {"function": "df.apply_mask", "params": {"code": expr}}

            else: # drop
                # If frac provided: Drop frac of matches.
                if step.drop_frac:
                     return {"function": "df.drop", "params": {"index": f"df[{expr}].sample(frac={step.drop_frac}).index"}}

                # Standard drop
                return {"function": "df.drop", "params": {"index": f"df[{expr}].index"}}

        # Case B: Free-form Expression (Top N, etc)
        elif step.analysis_expression:
            expr = self.agent._rewrite_origin_literals(self.agent._clean_code(step.analysis_expression))
            if kind == "keep":
                return {"function": "df.apply_mask", "params": {"code": expr}}
            else: # drop
                return {"function": "df.drop", "params": {"index": f"df.query({expr}).index"}}
        return None

class AnalysisHandler(IntentHandler):
    """Handles read-only analysis requests with robust column auto-correction."""
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        if not step.analysis_expression: return None

        raw_code = self.agent._clean_code(step.analysis_expression)

        # 1. Broad Regex: Matches any ['string'] or ["string"] pattern. This catches df['col'], df.loc['col'], and df[...]['col']
        pattern = r"(\[\s*['\"])(.*?)(['\"]\s*\])"

        def replace_col(match):
            prefix = match.group(1) # e.g. ['
            content = match.group(2) # e.g. signals//train_loss
            suffix = match.group(3) # e.g. ']

            resolved = self.agent._resolve_column(content) # Try to resolve the content to a real column

            if resolved:
                return f"{prefix}{resolved}{suffix}" # If we found a better match in the schema, use it

            return match.group(0) # If it's a value (e.g., 'bug' in tags), leave it alone

        fixed_code = re.sub(pattern, replace_col, raw_code)
        fixed_code = self.agent._rewrite_origin_literals(fixed_code)

        return {
            "function": "df.analyze",
            "params": {"code": fixed_code}
        }

class TransformHandler(IntentHandler):
    """Handles column creation and modification with column resolution."""
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        if not step.target_column or not step.transform_code: return None

        raw_code = self.agent._clean_code(step.transform_code)

        # Reuse robust column resolution logic (similar to AnalysisHandler)
        pattern = r"(\[\s*['\"])(.*?)(['\"]\s*\])"

        def replace_col(match):
            prefix = match.group(1)
            content = match.group(2)
            suffix = match.group(3)
            resolved = self.agent._resolve_column(content)
            if resolved:
                return f"{prefix}{resolved}{suffix}"
            return match.group(0)

        fixed_code = re.sub(pattern, replace_col, raw_code)
        fixed_code = self.agent._rewrite_origin_literals(fixed_code)

        return {
            "function": "df.modify",
            "params": {
                "col": step.target_column,
                "code": fixed_code,
                "temporary": bool(step.is_temporary),
            }
        }

class ViewHandler(IntentHandler):
    """Handles view resets and head/tail slicing."""
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        if step.kind == "reset":
            return {"function": "df.reset_view", "params": {"__agent_reset__": True}}
        elif step.kind in ["head", "tail"]:
            return {"function": f"df.{step.kind}", "params": {"n": step.n or 5}}
        return None

class ClarifyHandler(IntentHandler):
    """Handles ambiguity by returning the reasoning as a question."""
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        return {
            "function": "clarify",
            "params": {"reason": context.reasoning}
        }

class ActionHandler(IntentHandler):
    """Extensible handler for future actions (Save, Plot, etc)."""
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        if not step.action_name: return None
        return {
            "function": f"action.{step.action_name}",
            "params": step.action_params or {}
        }

class ModelInfoHandler(IntentHandler):
    """Read-only architecture questions (layer/neuron counts, frozen state, full dump)."""
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        agent = self.agent
        if not agent.model_available:
            return {"function": "model.info", "params": {"text": agent._format_layers_table()}}

        if step.model_query_expression:
            code = agent._clean_code(step.model_query_expression)
            try:
                result = eval(code, {"layers_df": agent.model_layers_df, "pd": pd})
                text = str(result)
            except Exception as e:
                text = f"Could not evaluate model query: {e}"
            return {"function": "model.info", "params": {"text": text}}

        selected = agent._select_layers(step.layer_query)
        return {"function": "model.info", "params": {"text": agent._format_layers_table(selected)}}

class ModelActionHandler(IntentHandler):
    """Architecture management: freeze/reset/unfreeze layers or specific neurons.

    `unfreeze` reuses the same `model.freeze` execution path: freezing a
    neuron TOGGLES its learning rate (new_lr = 1.0 - current_lr), so applying
    it again to an already-frozen neuron restores it — no separate backend
    primitive exists or is needed. To keep this safe, an unfreeze request is
    always constrained to layers/neurons that are ALREADY frozen, so it can
    never accidentally freeze something that wasn't frozen yet.
    """
    def build_op(self, step: AtomicIntent, context: Intent) -> Optional[dict]:
        agent = self.agent
        action = step.model_action_name
        if not action:
            return None

        if not agent.model_available:
            return {"function": "model.error", "params": {"reason": "No model is currently registered; there is no architecture to modify."}}

        if action == "unfreeze":
            return self._build_unfreeze_op(agent, step)

        selected = agent._select_layers(step.layer_query)
        layer_ids = [] if selected is None else selected["layer_id"].tolist()
        if not layer_ids:
            return {"function": "model.error", "params": {"reason": "No layers matched the given criteria; nothing was changed."}}

        return {
            "function": f"model.{action}",
            "params": {"layer_ids": layer_ids, "neuron_ids": step.neuron_indices or []},
        }

    @staticmethod
    def _build_unfreeze_op(agent, step: AtomicIntent) -> dict:
        selected = agent._select_layers(step.layer_query)
        layer_ids = [] if selected is None else selected["layer_id"].tolist()
        if not layer_ids:
            return {"function": "model.error", "params": {"reason": "No layers matched the given criteria; nothing to unfreeze."}}

        # Neuron-scoped unfreeze on a single resolved layer: only toggle the
        # subset of the requested neurons that are actually frozen.
        if step.neuron_indices and len(layer_ids) == 1:
            layer_id = layer_ids[0]
            neurons_df = agent.model_neurons_df
            frozen_ids = []
            if neurons_df is not None and not neurons_df.empty:
                mask = (
                    (neurons_df["layer_id"] == layer_id)
                    & (neurons_df["neuron_id"].isin(step.neuron_indices))
                    & (neurons_df["frozen"] == True)  # noqa: E712
                )
                frozen_ids = neurons_df.loc[mask, "neuron_id"].tolist()
            if not frozen_ids:
                return {"function": "model.error", "params": {"reason": f"None of the requested neurons in layer {layer_id} are currently frozen."}}
            return {"function": "model.freeze", "params": {"layer_ids": [layer_id], "neuron_ids": frozen_ids}}

        # Layer-scoped unfreeze: constrain to layers that are ACTUALLY frozen
        # (freeze toggles, so applying it to an unfrozen layer would freeze it).
        frozen_selected = selected[selected["frozen"] == True] if "frozen" in selected.columns else selected.iloc[0:0]  # noqa: E712
        frozen_layer_ids = frozen_selected["layer_id"].tolist()
        if not frozen_layer_ids:
            return {"function": "model.error", "params": {"reason": "None of the selected layers are currently frozen; nothing to unfreeze."}}

        return {"function": "model.freeze", "params": {"layer_ids": frozen_layer_ids, "neuron_ids": []}}


# ==========================================
# 3. THE AGENT (Orchestrator)
# ==========================================

class DataManipulationAgent:
    def __init__(self, context):
        """Initializes the agent with context and builds the column schema/index."""
        _LOGGER.info("Initializing DataManipulationAgent")
        self.ctx = context

        self._setup_schema()
        self._setup_model_schema()
        self._build_column_index()
        self._load_config()
        self._setup_providers()
        self.history = []

        # --- HANDLER REGISTRY ---
        self.handlers = {
            "sort": SortHandler(self),
            "group": SortHandler(self),
            "keep": FilterHandler(self),
            "drop": FilterHandler(self),
            "transform": TransformHandler(self),
            "analysis": AnalysisHandler(self),
            "head": ViewHandler(self),
            "tail": ViewHandler(self),
            "reset": ViewHandler(self),
            "clarify": ClarifyHandler(self),
            "action": ActionHandler(self),
            "model_info": ModelInfoHandler(self),
            "model_action": ModelActionHandler(self),
            "noop": None
        }

    @staticmethod
    def _format_samples_for_prompt(samples, max_items: int = 6, max_len: int = 60) -> str:
        """Render sample values compactly for the LLM prompt.

        The raw schema keeps full values (needed by _resolve_categorical_value),
        but object columns can hold huge reprs — absolute file paths, ArrayH5Proxy
        objects — that bloat the prompt by thousands of tokens for zero planning
        value. Truncate each value's length and cap the count for display only.
        """
        if not samples:
            return "[]"
        shown = []
        for v in samples[:max_items]:
            s = str(v)
            if len(s) > max_len:
                s = s[:max_len] + "…"
            shown.append(s)
        suffix = f", … (+{len(samples) - max_items} more)" if len(samples) > max_items else ""
        return "[" + ", ".join(repr(x) for x in shown) + "]" + suffix

    def _dataframe_fingerprint(self):
        """Cheap fingerprint of the shared dataframe, used to decide whether the
        (expensive) per-column stats schema needs rebuilding.

        Every mutation path in DataService surfaces as either a reassignment of
        ``_all_datasets_df`` (id changes) or a shape/column/index change, so
        this tuple is a correct invalidation signal without hashing the data.
        Numeric ranges/means can still drift during training without changing
        the fingerprint, but those only feed the LLM's numeric *hints*, never
        correctness (column resolution, origin values), so staleness is fine.
        """
        df = getattr(self.ctx, "_all_datasets_df", None)
        if df is None:
            return None
        try:
            return (id(df), df.shape, tuple(df.columns), tuple(df.index.names))
        except Exception:
            return None

    def _setup_schema(self):
        """Builds a rich column schema with statistical context for the LLM."""
        # Skip the expensive rebuild when the dataframe is unchanged since the
        # last build (same call is made on every query()); see plan Phase B.3.
        fp = self._dataframe_fingerprint()
        if (
            fp is not None
            and fp == getattr(self, "_schema_fp", None)
            and getattr(self, "df_schema", None) is not None
        ):
            return

        df = self.ctx._all_datasets_df

        # Internal bookkeeping columns/levels that the user should never query
        # against. ``annotation_id`` is the per-instance multi-index level and
        # ``_instance_signals`` is the nested per-instance signal dict produced
        # when the (sample_id, annotation_id) view is collapsed to one row per
        # sample. Hide both from the LLM-facing schema.
        INTERNAL_COLUMNS = {"annotation_id", "_instance_signals"}

        all_columns = [c for c in df.columns.tolist() if c not in INTERNAL_COLUMNS]
        index_columns = []

        if isinstance(df.index, pd.MultiIndex):
            for name in df.index.names:
                if name is not None and name not in INTERNAL_COLUMNS:
                    index_columns.append(name)
                    if name not in all_columns:
                        all_columns.append(name)
        elif df.index.name is not None and df.index.name not in INTERNAL_COLUMNS:
            index_columns.append(df.index.name)
            if df.index.name not in all_columns:
                all_columns.append(df.index.name)

        # Report the number of distinct samples, not raw rows. The shared
        # dataframe may still be annotation-expanded (one row per instance), so
        # falling back to len(df) would overstate the dataset size to the LLM.
        sample_level = SampleStatsEx.SAMPLE_ID.value
        try:
            if isinstance(df.index, pd.MultiIndex) and sample_level in (df.index.names or []):
                row_count = int(df.index.get_level_values(sample_level).nunique())
            elif sample_level in df.columns:
                row_count = int(df[sample_level].nunique())
            else:
                row_count = len(df)
        except Exception:
            row_count = len(df)

        column_metadata = {}
        for col in all_columns:
            try:
                # Get a slice to avoid giant overhead
                s = None
                if col in df.columns: s = df[col]
                elif col in index_columns: s = df.index.get_level_values(col)

                if s is not None:
                    dtype = str(s.dtype)
                    meta = {"dtype": dtype}

                    if "float" in dtype or "int" in dtype:
                        meta["range"] = [float(s.min()), float(s.max())]
                        meta["mean"] = float(s.mean()) if len(s) > 0 else 0
                    elif "object" in dtype or "category" in dtype or "string" in dtype:
                        # Categorical/String context
                        unique_vals = s.dropna().unique().tolist()
                        meta["samples"] = unique_vals[:10]
                        meta["unique_count"] = len(unique_vals)

                    column_metadata[col] = meta
            except:
                column_metadata[col] = {"dtype": "unknown"}

        self.df_schema = {
            'columns': all_columns,
            'index_columns': index_columns,
            'metadata': column_metadata,
            'row_count': row_count
        }
        self._build_column_index()
        self._schema_fp = fp

    def _setup_model_schema(self):
        """
        Builds small layer- and neuron-level tables describing the live
        model's architecture, mirroring `_setup_schema` but for `model.*`
        requests (introspection + freeze/reset/unfreeze) instead of
        dataframe requests.
        """
        layer_columns = [
            "layer_id", "layer_name", "layer_type", "neurons_count",
            "incoming_neurons_count", "kernel_size", "stride", "frozen",
        ]
        neuron_columns = ["layer_id", "neuron_id", "learning_rate", "frozen"]

        # Resolve the live model cheaply first so we can decide whether the
        # (potentially expensive) per-neuron walk below needs to rerun.
        model = None
        try:
            exp_ctx = getattr(self.ctx, "_ctx", None)
            if exp_ctx is None:
                _LOGGER.info("[Agent] No experiment context (_ctx) available on DataService; skipping model schema.")
            else:
                exp_ctx.ensure_components()
                model = exp_ctx.components.get("model")
                if model is None:
                    try:
                        from weightslab.backend.ledgers import list_models, get_model
                        registered = list_models()
                        model = get_model(registered[0]) if registered else None
                        if model == None:  # noqa: E711 -- an empty ledger Proxy: none wrapped
                            model = None
                    except Exception:
                        registered = "<could not list>"
                    if model is None:
                        _LOGGER.info(
                            "[Agent] components.get('model') returned None (ledger-registered model names: %s). "
                            "Model-related agent requests will report 'no model registered'. If a model IS "
                            "registered under a name other than the experiment name / 'experiment' / 'main', "
                            "ExperimentContext.ensure_components()'s model-resolution heuristic won't find it.",
                            registered,
                        )
        except Exception as e:
            _LOGGER.warning(f"[Agent] Failed to resolve model for schema: {e}", exc_info=True)
            model = None

        # Cache guard: same model object and not explicitly invalidated (frozen
        # state is mutated by model_action, which keeps the same object, so
        # invalidate_model_schema() is called after any model.* op) -> reuse the
        # already-built tables and skip the neuron walk. See plan Phase B.3.
        fp = (id(model),) if model is not None else None
        if (
            fp is not None
            and fp == getattr(self, "_model_schema_fp", None)
            and not getattr(self, "_model_schema_dirty", False)
            and getattr(self, "model_layers_df", None) is not None
        ):
            return

        self.model_layers_df = pd.DataFrame(columns=layer_columns)
        self.model_neurons_df = pd.DataFrame(columns=neuron_columns)
        self.model_available = False
        self._model_schema_fp = fp
        self._model_schema_dirty = False

        if model is None:
            return

        try:
            layer_rows = []
            neuron_rows = []
            for rep in get_layer_representations(model):
                lrs = [ns.learning_rate for ns in rep.neurons_statistics]
                # A layer is considered frozen when every neuron's learning
                # rate has been zeroed out (how `FREEZE` is implemented).
                frozen = bool(lrs) and all(lr == 0 for lr in lrs)
                layer_rows.append({
                    "layer_id": rep.layer_id,
                    "layer_name": rep.layer_name,
                    "layer_type": rep.layer_type,
                    "neurons_count": rep.neurons_count,
                    "incoming_neurons_count": rep.incoming_neurons_count,
                    "kernel_size": rep.kernel_size,
                    "stride": rep.stride,
                    "frozen": frozen,
                })
                for ns in rep.neurons_statistics:
                    neuron_rows.append({
                        "layer_id": rep.layer_id,
                        "neuron_id": ns.neuron_id.neuron_id,
                        "learning_rate": ns.learning_rate,
                        "frozen": ns.learning_rate == 0,
                    })
            if layer_rows:
                self.model_layers_df = pd.DataFrame(layer_rows, columns=layer_columns)
                self.model_available = True
            if neuron_rows:
                self.model_neurons_df = pd.DataFrame(neuron_rows, columns=neuron_columns)
        except Exception as e:
            _LOGGER.warning(f"[Agent] Failed to build model schema: {e}", exc_info=True)

    def invalidate_model_schema(self) -> None:
        """Force the next `_setup_model_schema()` to rebuild the layer/neuron
        tables even though the model object is unchanged.

        Freeze/reset/unfreeze mutate per-neuron learning rates (hence `frozen`
        flags) in place on the same model object, so the cheap identity
        fingerprint can't detect them. DataService calls this right after
        applying any `model.*` op so frozen state never goes stale."""
        self._model_schema_dirty = True

    def _build_layer_mask(self, conditions: List["Condition"]) -> Optional[str]:
        """Builds a boolean mask expression over `layers_df` (small in-memory
        layer table), analogous to `_build_python_mask` for the dataframe."""
        if not conditions or self.model_layers_df is None or self.model_layers_df.empty:
            return None

        parts = []
        for cond in conditions:
            col = cond.column
            if col not in self.model_layers_df.columns:
                continue

            op = cond.op.lower()
            if op in ("=", "equals"):
                op = "=="

            val = cond.value
            if col not in ("layer_name", "layer_type") and isinstance(val, str):
                low = val.strip().lower()
                if low in ("true", "false"):
                    val = (low == "true")
                else:
                    try:
                        val = float(val)
                    except ValueError:
                        pass

            col_ref = f"layers_df['{col}']"
            val_repr = repr(val)

            if op == "==": parts.append(f"({col_ref} == {val_repr})")
            elif op == "!=": parts.append(f"({col_ref} != {val_repr})")
            elif op == ">": parts.append(f"({col_ref} > {val_repr})")
            elif op == "<": parts.append(f"({col_ref} < {val_repr})")
            elif op == ">=": parts.append(f"({col_ref} >= {val_repr})")
            elif op == "<=": parts.append(f"({col_ref} <= {val_repr})")
            elif op == "contains": parts.append(f"({col_ref}.astype(str).str.contains({val_repr}, na=False, regex=False))")
            elif op == "in":
                v = val if isinstance(val, list) else [val]
                parts.append(f"({col_ref}.isin({v!r}))")
            elif op == "not in":
                v = val if isinstance(val, list) else [val]
                parts.append(f"(~{col_ref}.isin({v!r}))")

        return " & ".join(parts) if parts else None

    def _select_layers(self, conditions: Optional[List["Condition"]]) -> pd.DataFrame:
        """Returns the subset of `model_layers_df` matching `conditions` (all layers if none given)."""
        df = self.model_layers_df
        if df is None or df.empty or not conditions:
            return df
        expr = self._build_layer_mask(conditions)
        if not expr:
            return df
        try:
            return df[eval(expr, {"layers_df": df})]
        except Exception as e:
            _LOGGER.warning(f"[Agent] Failed to filter layers with {expr!r}: {e}")
            return df

    def _format_layers_table(self, df: Optional[pd.DataFrame] = None) -> str:
        target = df if df is not None else self.model_layers_df
        if not self.model_available or target is None or target.empty:
            return "No model is currently registered, so there is no architecture information available."

        lines = [f"Model has {len(target)} layer(s):"]
        for _, row in target.iterrows():
            lines.append(
                f"- Layer {row['layer_id']} ({row['layer_name']}/{row['layer_type']}): "
                f"\t{row['neurons_count']} neurons, incoming={row['incoming_neurons_count']}, "
                f"\tfrozen={row['frozen']}"
            )
        return "\n".join(lines)

    def _load_config(self):
        # OpenCode is the only supported agent backend: a local OpenCode
        # server (opencode.ai) backs every LLM call. No API key here -- the
        # credential lives in OpenCode's own config, entered once via
        # `opencode auth login` or the Weights Studio landing page's login
        # modal. OPENCODE_URL is the SAME shared root env var the frontend
        # reads (forwarded to window.WS_OPENCODE_URL by weightslab/ui/server.py's
        # _UI_ENV_GLOBALS) -- set it once and both sides point at one server.
        self.preferred_provider = "opencode"
        # Tracked separately from the resolved value itself: an address the
        # user (or agent_config.yaml, below) actually chose must never be
        # silently overridden by auto-discovery later (see
        # OpenCodeChat._ensure_reachable) -- only the bare "nobody said
        # anything" default is eligible for that.
        self._opencode_url_explicit = "OPENCODE_URL" in os.environ
        self.opencode_url = os.environ.get("OPENCODE_URL", "http://127.0.0.1:4096")
        # Same tracking, for the model this time: an unset value here is NOT
        # "let OpenCode pick a sensible default" -- it's "OpenCode picks
        # whatever's configured, arbitrarily" (see
        # OpenCodeChat._ensure_model_resolved for the live-confirmed failure
        # this caused). Only a value the user (or agent_config.yaml, below)
        # actually chose is exempt from that self-healing.
        self._opencode_model_explicit = "OPENCODE_MODEL" in os.environ
        self.opencode_model = os.environ.get("OPENCODE_MODEL", "")
        # agent_config.yaml's opencode_model lands here instead of pinning the
        # model: it SEEDS the shared choice (used when nothing has been chosen
        # yet, then published so the studio shows it), while a model picked in
        # the UI afterwards wins. Pinning it meant a run started after picking
        # a model in the studio silently went back to the yaml value.
        self._opencode_model_seed = ""
        # The same directory `weightslab start <dir>` roots the browser
        # landing-page agent at (WEIGHTSLAB_ROOT_LOG_DIR) -- the shared key
        # opencode_process.py's lock file is discovered/published under, so
        # this side and that one converge on one server with no extra
        # coordination. See _setup_providers/OpenCodeChat._ensure_reachable.
        self.opencode_workspace_dir = os.environ.get("WEIGHTSLAB_ROOT_LOG_DIR") or os.getcwd()

        repo_root = Path(__file__).resolve().parents[4] # weightslab/ root
        inner_pkg = Path(__file__).resolve().parents[3]

        env_paths = [repo_root / ".env", inner_pkg / ".env"]
        for ep in env_paths:
            if ep.exists():
                load_dotenv(dotenv_path=ep)
                _LOGGER.info(f"Loaded credentials from {ep}")
                break

        config_paths = [
            Path(os.environ.get("AGENT_CONFIG_PATH", repo_root)),
            Path(os.environ.get("AGENT_CONFIG_PATH", repo_root)) / ".agent_config.yaml",
            Path(os.environ.get("AGENT_CONFIG_PATH", repo_root)) / "agent_config.yaml",
            inner_pkg / "agent_config.yaml",
            Path.cwd() / "agent_config.yaml"
        ]
        # Overwritten below only when a file is actually applied, so the banner
        # can say "none found" instead of naming the last candidate it tried.
        self._config_source_path = "(no agent config file found)"
        for path in config_paths:
            # is_file, not exists: AGENT_CONFIG_PATH defaults to a directory
            # (the package root), which open() refuses with "Permission denied".
            if not path.is_file(): continue
            try:
                with open(path, 'r') as f:
                    cfg = yaml.safe_load(f)
                if not cfg or "agent" not in cfg: continue
                a_cfg = cfg["agent"]

                # OPENCODE
                if a_cfg.get("opencode_url"):
                    self._opencode_url_explicit = True
                self.opencode_url = a_cfg.get("opencode_url", self.opencode_url)
                _cfg_model = str(a_cfg.get("opencode_model") or "").strip()
                if _cfg_model:
                    # Seed, not pin -- see _opencode_model_seed above.
                    # OPENCODE_MODEL still wins: it is set per process, on purpose.
                    self._opencode_model_seed = _cfg_model

                self._config_source_path = path
                _LOGGER.info(f"Applied agent configuration from {path}")
                _LOGGER.debug(f"Agent Config: {cfg}")
                break
            except Exception as e:
                _LOGGER.warning(f"Error loading config from {path}: {e}")

        # The banner itself is emitted by _log_agent_configuration() AFTER
        # _setup_providers has resolved the model, so it names the model
        # actually in use instead of the pre-resolution blank -- which printed
        # "(server default)" and read as "the studio's pick was ignored".

    def _setup_providers(self, requested_model: Optional[str] = None):
        """(Re)build the OpenCode provider.

        `requested_model` is a model the USER just chose (CLI `agent model`,
        `agent init --model`, the SetAgentModel RPC). It must survive this
        call: the shared-config re-read below exists to follow the studio's
        picker, and it used to overwrite the very model the caller had just
        asked for -- `agent model X` answered "Model switched to <the old
        one>". A user choice is instead PUBLISHED to OpenCode's config, so it
        becomes the shared choice the studio picker and every other client see
        too, and is only pinned in-process when that write is refused.
        """
        self.chain_opencode = None
        self._opencode_chat = None
        initialized = False

        try:
            # Kept alongside the runnable (not just `self.chain_opencode`) so
            # get_context_usage() can read `.last_usage` off it after a call --
            # `as_runnable()` only hands back a RunnableLambda wrapping it.
            self._opencode_chat = OpenCodeChat(
                self.opencode_url, self.opencode_model,
                workspace_dir=self.opencode_workspace_dir,
                url_is_explicit=self._opencode_url_explicit,
                model_is_explicit=self._opencode_model_explicit,
                seed_model=getattr(self, "_opencode_model_seed", ""),
            )
            self.chain_opencode = self._opencode_chat.as_runnable()
            initialized = True
            # Resolve up front rather than on the first query: the model is
            # part of what the start-up banner reports, and a backend started
            # before the studio publishes its fallback so the UI adopts the
            # same model (see OpenCodeChat.resolve_model).
            try:
                if requested_model:
                    self._opencode_chat.model = requested_model
                    self.opencode_model = requested_model
                    if self._opencode_chat.publish_model(requested_model):
                        # Shared, not pinned: later turns keep re-reading the
                        # config, which now names this model -- so a studio
                        # pick after this still wins, as it should.
                        self._opencode_model_source = "user-published"
                    else:
                        # The config would not take it (read-only, older
                        # server). Pin it for this process so the switch the
                        # user asked for still takes effect.
                        self._opencode_chat.model_is_explicit = True
                        self._opencode_model_explicit = True
                        self._opencode_model_source = "user-pinned"
                else:
                    resolved, source = self._opencode_chat.resolve_model(publish_default=True)
                    if resolved:
                        self.opencode_model = resolved
                    self._opencode_model_source = source
                # _ensure_reachable may have moved us to a discovered server.
                self.opencode_url = self._opencode_chat.base_url
            except Exception as exc:  # noqa: BLE001 -- server down; lazy path retries
                _LOGGER.debug("[Agent] deferred OpenCode model resolution: %s", exc)
                self._opencode_model_source = "unresolved"
            _LOGGER.info(
                f"[Agent] OpenCode enabled: {self.opencode_url} "
                f"(model={self.opencode_model or 'unresolved'})"
            )
        except Exception as e:
            _LOGGER.error(f"OpenCode error: {e}")

        self._log_agent_configuration()
        return initialized

    # Human-readable provenance for the start-up banner.
    _MODEL_SOURCE_LABELS = {
        "pinned": "pinned by OPENCODE_MODEL",
        "pinned-published": ("pinned by OPENCODE_MODEL, and published to "
                             "OpenCode's config so the studio shows it"),
        "config-seed": ("from agent_config.yaml's opencode_model; nothing was "
                        "chosen in OpenCode's config yet"),
        "config-seed-published": ("from agent_config.yaml's opencode_model "
                                  "(nothing chosen yet), published to OpenCode's "
                                  "config so the studio shows it"),
        "opencode-config": "from OpenCode's config, which the studio model picker writes",
        "default": "built-in default; OpenCode's config could not be updated",
        "default-published": "built-in default, published to OpenCode's config for the studio",
        "user-published": "chosen here and published to OpenCode's config",
        "user-pinned": "chosen here; OpenCode's config refused the write, pinned to this backend",
        "kept": "kept from this session",
        "unresolved": "unresolved -- OpenCode unreachable, retried on the first query",
    }

    def _log_agent_configuration(self) -> None:
        """Start-up banner: the model actually in use, and where it came from."""
        source = getattr(self, "_opencode_model_source", "unresolved")
        detail = self._MODEL_SOURCE_LABELS.get(source, source)
        path = getattr(self, "_config_source_path", "(no agent config file found)")
        _LOGGER.info(
            "" + "\n" +
            "\n# #######################################" + "\n" +
            "# #######################################" + "\n" +
            f"Agent initialized from configuration {path}: " + "\n" +
            f"\tOpenCode URL={self.opencode_url}" + "\n" +
            f"\tModel={self.opencode_model or '(unresolved)'} ({detail})" + "\n" +
            "# #######################################" + "\n" +
            "# #######################################" + "\n" + ""
        )

    def is_available(self) -> bool:
        """Return True if the OpenCode provider is ready to serve requests."""
        return self.chain_opencode is not None

    def initialize_with_cloud_key(self, api_key: str, provider: str, model: Optional[str] = None) -> "tuple[bool, str]":
        """
        Initialize (or reinitialize) the OpenCode provider.

        Args:
            api_key: Unused -- OpenCode's credential lives in the OpenCode
                server's own config (``opencode auth login`` or the Weights
                Studio landing page's login modal), never in this agent.
            provider: Must be ``"opencode"`` -- the only supported backend.
            model: OpenCode's ``"providerID/modelID"`` model identifier.

        Returns:
            ``(True, success_message)`` or ``(False, error_message)``.
        """
        provider = (provider or "").lower()
        if provider != "opencode":
            return False, "Only OpenCode is supported as the agent backend."

        if model is not None and not model.strip():
            return False, "Model cannot be empty."

        requested = model.strip() if model and model.strip() else None
        if requested:
            self.opencode_model = requested
        self.preferred_provider = "opencode"

        success = self._setup_providers(requested_model=requested)
        if self.chain_opencode is None or not success:
            return False, "Could not reach the OpenCode server. Please verify OPENCODE_URL and that it is running."

        return True, "Agent initialized successfully via OpenCode. Ready to help you."

    def change_model(self, model: str) -> "tuple[bool, str]":
        """
        Switch the active OpenCode model, without re-entering credentials.

        Args:
            model: OpenCode's ``"providerID/modelID"`` model identifier.

        Returns:
            ``(True, success_message)`` or ``(False, error_message)``.
        """
        if not model or not model.strip():
            return False, "Model cannot be empty."

        requested = model.strip()
        self.opencode_model = requested
        success = self._setup_providers(requested_model=requested)
        if self.chain_opencode is None or not success:
            return False, "Could not reach the OpenCode server. Please verify OPENCODE_URL and that it is running."
        if self.opencode_model != requested:
            # Never report a switch that did not happen.
            return False, (f"Could not switch to {requested}: the model in use is "
                           f"{self.opencode_model}.")
        shared = self._opencode_model_source == "user-published"
        return True, (
            f"Model switched to {self.opencode_model}. "
            + ("Published to OpenCode's config, so the studio picker shows it too. "
               if shared else
               "OpenCode's config would not take it, so it is pinned to this backend only. ")
            + "Ready to help you."
        )

    def current_model(self) -> Optional[str]:
        """The model the NEXT query will actually use.

        `self.opencode_model` is only what was resolved when the provider was
        last (re)initialised. A model chosen in the studio afterwards lands in
        OpenCode's config, which every turn re-reads -- so reporting the
        snapshot made a UI pick look ignored (`agent status` kept naming the
        old model while queries already used the new one). Re-resolves here:
        one local GET, on a command the user typed.
        """
        chat = self._opencode_chat
        if chat is None:
            return self.opencode_model or None
        try:
            model, source = chat.resolve_model()
            if model:
                self.opencode_model = model
            self._opencode_model_source = source
            if source == "pinned":
                # A pin wins for this backend, so say plainly when the studio
                # is showing something else -- otherwise the two surfaces
                # disagree with no explanation anywhere.
                chosen = chat._configured_model()
                if chosen and chosen != self.opencode_model:
                    _LOGGER.warning(
                        "[Agent] OpenCode's configured model is %s (the studio's "
                        "pick), but this backend is pinned to %s by "
                        "OPENCODE_MODEL. Unset that variable to follow the "
                        "picker.", chosen, self.opencode_model)
        except Exception as exc:  # noqa: BLE001 -- report the last known model
            _LOGGER.debug("[Agent] current_model could not re-resolve: %s", exc)
        return self.opencode_model or None

    def _opencode_base_url(self) -> str:
        """Same self-heal `OpenCodeChat._ensure_reachable` gives every chat
        turn, for the CLI paths below that talk to the OpenCode server
        directly instead of through a chat call: without this, `agent
        models`/`_fetch_context_window` stayed pointed at the bare
        OPENCODE_URL default and failed outright ("connection refused")
        whenever nothing had spawned/discovered an OpenCode server yet,
        even though a chat turn right after would have self-healed fine."""
        if self._opencode_chat is not None:
            self._opencode_chat._ensure_reachable()
            return self._opencode_chat.base_url
        return self.opencode_url

    def get_available_models(self) -> "tuple[bool, list[str], str]":
        """
        Fetch every provider/model OpenCode is authenticated for, flattened
        into "providerID/modelID" strings (same convention used throughout
        the frontend).

        Returns:
            ``(True, model_ids, "")`` on success, or ``(False, [], error_message)``.
        """
        import urllib.request as _ur
        import json as _json

        try:
            url = f"{self._opencode_base_url().rstrip('/')}/config/providers"
            with _ur.urlopen(_ur.Request(url), timeout=10) as resp:
                data = _json.loads(resp.read().decode())
            models = []
            for provider in data.get("providers", []):
                provider_id = provider.get("id")
                if not provider_id:
                    continue
                provider_models = provider.get("models", {})
                model_ids = provider_models.keys() if isinstance(provider_models, dict) else \
                    (m.get("id") for m in provider_models if isinstance(m, dict))
                for model_id in model_ids:
                    if model_id:
                        models.append(f"{provider_id}/{model_id}")
            return True, sorted(models), ""
        except Exception as exc:
            _LOGGER.warning("get_available_models (opencode) error: %s", exc)
            return False, [], f"Could not reach the OpenCode server: {exc}"

    def _fetch_context_window(self, model: str) -> int:
        """Look up the active model's context-window size (tokens) from
        OpenCode's /config/providers -- same endpoint/shape as
        get_available_models, but this time reading each model's own `limit`
        metadata (models.dev schema: {context, output}) instead of just its
        id. Returns 0 (unknown) on any lookup failure or missing field --
        callers must degrade gracefully rather than treat 0 as an error."""
        if not model or "/" not in model:
            return 0
        provider_id, model_id = model.split("/", 1)

        import urllib.request as _ur
        import json as _json

        try:
            url = f"{self._opencode_base_url().rstrip('/')}/config/providers"
            with _ur.urlopen(_ur.Request(url), timeout=10) as resp:
                data = _json.loads(resp.read().decode())
            for provider in data.get("providers", []):
                if provider.get("id") != provider_id:
                    continue
                provider_models = provider.get("models", {})
                info = provider_models.get(model_id) if isinstance(provider_models, dict) else next(
                    (m for m in provider_models if isinstance(m, dict) and m.get("id") == model_id), None,
                )
                context = (info or {}).get("limit", {}).get("context")
                return int(context) if isinstance(context, (int, float)) else 0
        except Exception as exc:
            _LOGGER.warning("_fetch_context_window (opencode) error: %s", exc)
        return 0

    def get_context_usage(self) -> "tuple[bool, dict, str]":
        """
        Context-window usage for the active model, for the /context command.

        A fresh OpenCode session is created per agent call (opencode_chat.py),
        so there is no persistent session to total across turns -- this
        reports the LAST completed call's token usage (self._opencode_chat.
        last_usage), which is exactly the size of the context the NEXT call
        will resend (the full history is baked into the prompt text every
        time, see agent.py's own history= placeholder usage).

        Returns:
            ``(True, usage_dict, message)``. ``message`` is empty on a normal
            result, or a human-readable note ("no turns yet", etc.) when
            ``usage_dict`` is present but incomplete. ``(False, {}, error)``
            only when the agent isn't configured at all.
        """
        if self.preferred_provider != "opencode" or self._opencode_chat is None:
            return False, {}, "Agent not configured. Type /init to set up the agent."

        window = self._fetch_context_window(self.opencode_model) if self.opencode_model else 0
        usage = self._opencode_chat.last_usage
        base = {"model": self.opencode_model, "context_window": window}
        if usage is None:
            return True, base, "No agent turns yet in this session."

        return True, {
            **base,
            "input_tokens": usage.get("input", 0),
            "output_tokens": usage.get("output", 0),
            "reasoning_tokens": usage.get("reasoning", 0),
            "cache_read_tokens": usage.get("cache_read", 0),
            "cache_write_tokens": usage.get("cache_write", 0),
        }, ""

    def reset_connection(self) -> "tuple[bool, str]":
        """Clear the active OpenCode connection and revert the agent to the
        uninitialized state."""
        self.chain_opencode = None
        self._opencode_chat = None
        self.opencode_model = os.environ.get("OPENCODE_MODEL", "")
        self.preferred_provider = "opencode"

        return True, "Agent connection reset. Type /init to set up again."

    def clear_history(self) -> "tuple[bool, str]":
        """Wipe the conversation history (self.history) without touching the
        provider connection -- distinct from reset_connection, which drops the
        connection but leaves history untouched. Only affects this SDK agent's
        own history; OpenCode-backed sessions (the landing page, /loop jobs)
        manage their own, separate context and are untouched by this."""
        count = len(self.history)
        self.history = []
        return True, f"Cleared {count} history entries."

    def compact_history(self) -> "tuple[bool, str]":
        """Summarize self.history via OpenCode, replacing it with a single
        entry -- a real compaction (LLM summary), not a harder truncation of
        the existing self.history[-5:] read-time cap."""
        if not self.history:
            return True, "History is already empty; nothing to compact."

        if not self.chain_opencode:
            return False, "Could not compact history -- no provider available."

        transcript = "\n".join(self.history)
        summarize_prompt = ChatPromptTemplate.from_messages([
            ("system", "Summarize the following agent conversation log into a short, "
                       "dense paragraph that preserves the concrete actions taken and "
                       "any user preferences stated. Output only the summary text, no "
                       "preamble."),
            ("human", "{transcript}"),
        ])

        try:
            response = (summarize_prompt | self.chain_opencode).invoke({"transcript": transcript})
            summary = response.content if hasattr(response, "content") else str(response)
            summary = summary.strip()
            if summary:
                before = len(self.history)
                self.history = [f"Summary of {before} prior entries: {summary}"]
                return True, f"Compacted {before} entries into one summary."
        except Exception as e:
            _LOGGER.error(f"OpenCode failed to compact history: {e}")

        return False, "Could not compact history -- no provider available."

    def _build_column_index(self):
        """Builds normalized token indexes and lightweight synonyms for column resolution."""
        self._cols = list(self.df_schema['columns'])
        self._col_tokens = {c: set(t for t in re.split(r"[ _/:\.]+", str(c).lower()) if t) for c in self._cols}
        self._column_synonyms = {
            "loss": {"loss", "error", "score"}, "score": {"score", "loss", "error"},
            "age": {"age"}, "label": {"label", "class", "target"},
            "origin": {"origin", "split", "dataset"}, "sample_id": {"sample_id", "id", "sample", "index"},
            "prediction": {"prediction", "predicted", "output", "predicted_class", "target_class"}
        }

    def _resolve_column(self, user_name: str) -> Optional[str]:
        """Robust column resolution handling synonyms and nested signals (//)."""
        if not user_name: return None

        # Normalize Input: lowercase, replace spaces AND SLASHES with underscores
        user_lower = user_name.strip().lower()
        user_clean = re.sub(r"[ /_]+", "_", user_lower) # "signals//train_loss" -> "signals_train_loss"

        # 1. Exact Match (Fast path)
        if user_name in self._cols: return user_name

        # Fuzzy matching (substring/token) must not accidentally resolve a
        # generic word (e.g. "loss") to a `tag:*` control column just because
        # the tag's user-chosen name happens to contain that word as a
        # substring (e.g. a request for "loss" wrongly matching
        # `tag:high_train_loss`, a boolean column, causing a numpy "boolean
        # subtract"/"ambiguous truth value" crash downstream). Control
        # columns should only be reachable via fuzzy match when the user is
        # explicitly talking about tags.
        user_mentions_tag = "tag" in user_lower
        fuzzy_candidates = self._cols if user_mentions_tag else [c for c in self._cols if not str(c).startswith("tag:")]

        # 2. Substring / Normalized Match (The Fix) - matches "train loss" OR "signals//train_loss" to "signals//train_loss/mlt_loss"
        for c in fuzzy_candidates:
            c_lower = c.lower()
            c_clean = re.sub(r"[ /_]+", "_", c_lower) # Normalize candidate: "signals//train_loss/mlt_loss" -> "signals_train_loss_mlt_loss"

            # Check if input is a subset of the column (e.g. "train_loss" in "signals_train_loss_mlt_loss") OR if input is the start of the column (more precise)
            if user_clean in c_clean:
                return c

        # 3. Token Set Ratio (Synonyms)
        # Use a more aggressive split that eats slashes
        user_tokens = set(re.split(r"[ _/]+", user_lower))
        for t in list(user_tokens):
            for base, syns in self._column_synonyms.items():
                if t == base or t in syns:
                    user_tokens.update(syns)

        best_col, best_score = None, 0.0
        for c in fuzzy_candidates:
            c_tokens = self._col_tokens.get(c)
            if not c_tokens: continue
            score = len(user_tokens & c_tokens) / len(user_tokens | c_tokens)
            if score > best_score:
                best_score, best_col = score, c

        return best_col if best_score > 0.3 else None

    # Semantic families for dataset split naming. Any dataset may store its
    # origin values under different spellings ("test", "test_split",
    # "test_loader", "inf_split", "holdout", ...); this lets a user's natural
    # word ("test", "inference") deterministically resolve to whatever the
    # ACTUAL stored value is, instead of relying on the LLM to guess the
    # exact spelling or on prompt-only regex heuristics.
    _SPLIT_VALUE_FAMILIES = {
        "train": {"train", "training", "tr"},
        "val": {"val", "valid", "validation", "dev"},
        "test": {
            "test", "testing", "eval", "evaluation", "inference", "inf",
            "holdout", "hold",
        },
    }

    @classmethod
    def _split_family(cls, token: str) -> Optional[str]:
        for family, words in cls._SPLIT_VALUE_FAMILIES.items():
            if token in words:
                return family
        return None

    def _resolve_categorical_value(self, column: str, value: str):
        """
        Maps a user-provided literal (e.g. "test") to the actual value present
        in `column`'s data (e.g. "inf_split"), so origin/split filters never
        silently return zero rows because of a naming mismatch. Falls back to
        the original literal if no confident match is found.
        """
        if not isinstance(value, str):
            return value

        candidates = self.df_schema['metadata'].get(column, {}).get('samples')
        if not candidates:
            return value

        raw_lower = value.strip().lower()

        # 1. Exact match (case-insensitive) -> use the dataset's own casing.
        for c in candidates:
            if str(c).lower() == raw_lower:
                return c

        # 2. Substring containment either way (e.g. "test" <-> "test_split").
        for c in candidates:
            c_lower = str(c).lower()
            if raw_lower in c_lower or c_lower in raw_lower:
                return c

        # 3. Split-family match (train/val/test/inference/holdout synonyms),
        # tokenizing both the user value and each candidate on separators.
        user_tokens = set(re.split(r"[ _/\-]+", raw_lower)) - {""}
        user_families = {self._split_family(t) for t in user_tokens} - {None}
        if user_families:
            for c in candidates:
                c_tokens = set(re.split(r"[ _/\-]+", str(c).lower())) - {""}
                c_families = {self._split_family(t) for t in c_tokens} - {None}
                if user_families & c_families:
                    return c

        # 4. Generic token-overlap fallback (same spirit as _resolve_column).
        best_c, best_score = None, 0.0
        for c in candidates:
            c_tokens = set(re.split(r"[ _/\-]+", str(c).lower())) - {""}
            if not c_tokens or not user_tokens:
                continue
            score = len(user_tokens & c_tokens) / len(user_tokens | c_tokens)
            if score > best_score:
                best_score, best_c = score, c

        return best_c if best_score > 0.3 else value

    # Matches plain integers/decimals and scientific notation (e.g. "2e-4",
    # "1.5E+10", "-0.003"), used as a last-resort numeric coercion for
    # ordering comparisons when a column's dtype couldn't be reliably
    # classified (e.g. a numeric signal column stored as pandas `object`).
    _NUMERIC_LITERAL_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")

    @classmethod
    def _looks_numeric(cls, v) -> bool:
        return isinstance(v, str) and bool(cls._NUMERIC_LITERAL_RE.match(v.strip()))

    @classmethod
    def _coerce_numeric_literal(cls, v):
        """
        Best-effort numeric coercion (handles scientific notation like
        "2e-4"). Used as a fallback for ordering comparisons (>,<,>=,<=,
        between) when the target column's dtype metadata is missing or
        wrongly classified as categorical, so a numeric literal never
        survives as a string into a comparison and crashes at execution time
        (e.g. "'>' not supported between instances of 'float' and 'str'").
        Returns `v` unchanged (same object) if it doesn't look numeric.
        """
        if isinstance(v, (int, float)):
            return v
        if cls._looks_numeric(v):
            s = v.strip()
            try:
                return int(s)
            except ValueError:
                try:
                    return float(s)
                except ValueError:
                    pass
        return v

    def _coalesce_same_column_equality(self, conditions: List[Condition]) -> List[Condition]:
        """
        All entries of a `conditions` list are AND-ed together when compiled
        into a mask. Two (or more) equality conditions on the SAME column are
        therefore always contradictory — a column can't equal two different
        literals at once — so that always-empty result is virtually never
        what was intended; it's almost always a mis-planned OR (e.g. "keep
        validation or test samples" emitted as `origin=='val'` AND
        `origin=='test'`). Deterministically collapse such groups into a
        single `in` condition so the OR semantics the user actually asked for
        survive regardless of how the plan phrased it.
        """
        if not conditions or len(conditions) < 2:
            return conditions

        groups: Dict[str, List[Condition]] = {}
        result: List[Optional[Condition]] = []
        slot_of: Dict[str, int] = {}

        for cond in conditions:
            op = (cond.op or "").lower()
            if op in ("==", "=", "equals"):
                key = self._resolve_column(cond.column) or cond.column
                groups.setdefault(key, []).append(cond)
                if key not in slot_of:
                    slot_of[key] = len(result)
                    result.append(None)  # reserved slot, filled in below
            else:
                result.append(cond)

        for key, group in groups.items():
            idx = slot_of[key]
            if len(group) == 1:
                result[idx] = group[0]
            else:
                result[idx] = Condition(column=group[0].column, op="in", value=[c.value for c in group])

        return [c for c in result if c is not None]

    def _rewrite_origin_literals(self, code: str) -> str:
        """
        Post-processes free-form generated code (`transform_code`/
        `analysis_expression`) so any string literal compared against the
        `origin` column goes through the same deterministic split-value
        resolution as structured `conditions` — this path (raw Python code
        the LLM writes directly, e.g. for `transform`/`analysis` kinds) does
        NOT go through `_build_python_mask`, so without this it silently
        matches nothing when the LLM writes `df['origin'] == 'train'` but the
        actual stored value is `'train_loader'`.

        Handles `df['origin'] ==/!= 'X'` and the index-level equivalent
        `df.index.get_level_values('origin') ==/!= 'X'`, plus `.isin([...])`
        on either form. Falls back to the original code unchanged if it
        isn't a single parseable expression.
        """
        origin_col = SampleStatsEx.ORIGIN.value
        if not code or origin_col not in code:
            return code
        try:
            tree = ast.parse(code, mode="eval")
        except SyntaxError:
            return code

        agent = self

        def _is_origin_ref(node) -> bool:
            if isinstance(node, ast.Subscript):
                key = node.slice
                # Python <3.9 wraps the slice in an ast.Index; unwrap if present.
                if hasattr(ast, "Index") and isinstance(key, getattr(ast, "Index")):
                    key = key.value
                return (
                    isinstance(key, ast.Constant) and key.value == origin_col
                    and isinstance(node.value, ast.Name) and node.value.id == "df"
                )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get_level_values":
                return bool(node.args) and isinstance(node.args[0], ast.Constant) and node.args[0].value == origin_col
            return False

        def _resolve_const(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                resolved = agent._resolve_categorical_value(origin_col, node.value)
                if resolved != node.value:
                    return ast.copy_location(ast.Constant(value=resolved), node)
            return node

        class _Rewriter(ast.NodeTransformer):
            def visit_Compare(self, node):
                self.generic_visit(node)
                if _is_origin_ref(node.left):
                    node.comparators = [_resolve_const(c) for c in node.comparators]
                elif node.comparators and _is_origin_ref(node.comparators[0]) and isinstance(node.left, ast.Constant):
                    node.left = _resolve_const(node.left)
                return node

            def visit_Call(self, node):
                self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "isin" and _is_origin_ref(node.func.value):
                    if node.args and isinstance(node.args[0], (ast.List, ast.Tuple)):
                        node.args[0].elts = [_resolve_const(e) for e in node.args[0].elts]
                return node

        try:
            new_tree = _Rewriter().visit(tree)
            ast.fix_missing_locations(new_tree)
            return ast.unparse(new_tree)
        except Exception:
            return code

    def _build_python_mask(self, conditions: List[Condition], n: Optional[int] = None) -> Optional[str]:
        """Builds an explicit Python boolean mask (df['col'] == val) for Index stability."""
        if not conditions: return None
        conditions = self._coalesce_same_column_equality(conditions)
        parts = []
        for cond in conditions:
            resolved_col = self._resolve_column(cond.column)
            if not resolved_col: continue

            # 1. Determine Accessor
            if resolved_col in self.df_schema['index_columns']:
                col_ref = f"df.index.get_level_values('{resolved_col}')"
            else:
                col_ref = f"df['{resolved_col}']"

            # 2. Normalize Operator
            op = cond.op.lower()
            if op == "=" or op == "equals": op = "==" # Fix "equals"

            val = cond.value

            # 3. Special "Max/Min" Logic (Self-referential filtering)
            if op == "max":
                if resolved_col not in self.df_schema['index_columns']:
                    if n and n > 1:
                        # Top N
                        parts.append(f"(df.index.isin({col_ref}.nlargest({n}).index))")
                    else:
                        # Top 1 (Tie breaker)
                        parts.append(f"(df.index == {col_ref}.idxmax())")
                else:
                    parts.append(f"({col_ref} == {col_ref}.max())")
                continue
            if op == "min":
                if resolved_col not in self.df_schema['index_columns']:
                    if n and n > 1:
                        parts.append(f"(df.index.isin({col_ref}.nsmallest({n}).index))")
                    else:
                        parts.append(f"(df.index == {col_ref}.idxmin())")
                else:
                    parts.append(f"({col_ref} == {col_ref}.min())")
                continue

            # 4. Type Match & Value Resolution
            is_col_ref = False
            if isinstance(val, str):
                # Treat condition values as literals by default.
                # Only convert to a column reference on exact schema-name match,
                # never via fuzzy resolution, to avoid errors like "train" -> "train_loss".
                raw_val = val.strip()
                possible_col = None

                if raw_val in self.df_schema['columns']:
                    possible_col = raw_val
                else:
                    raw_val_lower = raw_val.lower()
                    for schema_col in self.df_schema['columns']:
                        if str(schema_col).lower() == raw_val_lower:
                            possible_col = schema_col
                            break

                if possible_col:
                    if possible_col in self.df_schema['index_columns']:
                        val = f"df.index.get_level_values('{possible_col}')"
                    else:
                        val = f"df['{possible_col}']"
                    is_col_ref = True

            if not is_col_ref:
                # It's a literal. Apply type correction to fix Index mismatches.
                meta = self.df_schema['metadata'].get(resolved_col, {})
                dtype = str(meta.get('dtype', '')).lower()
                is_categorical_dtype = 'str' in dtype or 'object' in dtype or 'category' in dtype
                is_ordering_op = op in (">", "<", ">=", "<=", "between")

                def cast_v(v):
                    try:
                        if isinstance(v, str) and is_categorical_dtype:
                            # Deterministically map the user's wording to the
                            # actual stored value (e.g. "test" -> "inf_split")
                            # instead of relying on an LLM-guessed spelling.
                            v = self._resolve_categorical_value(resolved_col, v)
                        if 'int' in dtype: return int(v)
                        if 'float' in dtype: return float(v)
                        if is_ordering_op:
                            # dtype metadata is missing/mis-detected (e.g. a
                            # numeric signal column stored as pandas `object`).
                            # An ordering comparison against a numeric-looking
                            # literal (even scientific notation like "2e-4")
                            # is always intended numerically, so coerce it
                            # regardless of the (unreliable) dtype string.
                            coerced = self._coerce_numeric_literal(v)
                            if coerced is not v:
                                return coerced
                        if is_categorical_dtype: return str(v)
                    except: pass
                    return v

                if isinstance(val, list):
                    val = [cast_v(v) for v in val]
                else:
                    val = cast_v(val)

                # Prepare val2 if needed for 'between'
                val2 = getattr(cond, 'value2', None)
                if val2 is not None:
                    val2 = repr(cast_v(val2))

                val = repr(val)

            # 5. Build Expression
            if op == "==": parts.append(f"({col_ref} == {val})")
            elif op == "!=": parts.append(f"({col_ref} != {val})")
            elif op == ">": parts.append(f"({col_ref} > {val})")
            elif op == "<": parts.append(f"({col_ref} < {val})")
            elif op == ">=": parts.append(f"({col_ref} >= {val})")
            elif op == "<=": parts.append(f"({col_ref} <= {val})")
            elif op == "between":
                # Ensure we have a val2
                if 'val2' in locals() and val2 is not None:
                    parts.append(f"({col_ref}.between({val}, {val2}))")
                else:
                    parts.append(f"({col_ref} >= {val})") # Fallback to >= if between used improperly
            elif op == "contains": parts.append(f"({col_ref}.astype(str).str.contains({val}, na=False, regex=False))")
            elif op == "in":
                # Ensure val is a list for .isin()
                if not val.startswith('['):
                    val = f"[{val}]"
                parts.append(f"({col_ref}.isin({val}))")
            elif op == "not in":
                if not val.startswith('['):
                    val = f"[{val}]"
                parts.append(f"(~{col_ref}.isin({val}))")
            elif op == "is null": parts.append(f"({col_ref}.isna())")
            elif op == "is not null": parts.append(f"({col_ref}.notna())")

        return " & ".join(parts) if parts else None

    def _clean_code(self, code: str) -> str:
        if not code or not isinstance(code, str): return ""
        code = re.sub(r"^python", "", code, flags=re.IGNORECASE)
        code = re.sub(r"^code:", "", code, flags=re.IGNORECASE)
        if "```" in code:
            match = re.search(r"```(?:python)?\n?(.*?)\n?```", code, re.DOTALL)
            code = match.group(1).strip() if match else code
        return code.strip()

    def _coerce_discard_intent(self, intent: Intent) -> None:
        # Invariant: WL never removes dataframe rows. Any kind="drop" with
        # conditions is rewritten to flip the `discarded` deny-list flag.
        coerced = False
        for step in intent.steps:
            if step.kind != "drop" or not step.conditions:
                continue
            expr = self._build_python_mask(step.conditions, n=step.n)
            if expr:
                step.kind, step.target_column = "transform", "discarded"
                step.transform_code = f"np.where({expr}, True, df['discarded'])"
                coerced = True
        if coerced:
            intent.reasoning += " [Note: agent tried to drop samples from view; rewrote as deny-list flag (discarded=True). Rephrase as 'hide' or 'show only' if you wanted view-only filtering.]"

    def _is_agent_writable_column(self, col: Optional[str]) -> bool:
        """
        Invariant: the agent may create NEW columns freely (derived signals),
        but must never overwrite values already recorded in an existing
        column. The only existing columns it may write to are the control
        columns it owns: `discarded` and any `tag:*` boolean column.
        """
        if not col:
            return False
        if col not in self.df_schema.get('columns', []):
            return True  # Does not exist yet -> creating a new column is always allowed.
        return col == "discarded" or col.startswith("tag:")

    def _coerce_protected_transform_intent(self, intent: Intent) -> None:
        # Invariant: the agent must never mutate values in an existing data
        # column (signals, labels, metadata, sample_id, origin, ...). Steps
        # that target such a column are dropped; the user is told to ask for
        # a new derived column instead.
        blocked = []
        kept_steps = []
        for step in intent.steps:
            if step.kind == "transform" and not self._is_agent_writable_column(step.target_column):
                blocked.append(step.target_column)
                continue
            kept_steps.append(step)
        if blocked:
            intent.steps = kept_steps
            intent.reasoning += (
                f" [Safety: refused to overwrite existing column(s) {blocked} — the agent "
                "may only create new columns or update tag:*/discarded control columns. "
                "Ask for a new derived column (e.g. 'create <name> from ...') instead.]"
            )

    def _resolve_intent_to_ops(self, intent: Intent) -> List[dict]:
        """Applies safety coercions then converts an intent into executable ops.

        Multi-step intents may reference, in a LATER step's conditions, a
        column an EARLIER `transform` step in the same intent is about to
        create (e.g. "Tag X with A and B. Then discard these data." — the
        drop condition targets the tag column created a moment before).
        Temporarily register those pending columns so column resolution treats
        them as valid instead of silently failing to match.
        """
        pending_columns = [
            step.target_column for step in intent.steps
            if step.kind == "transform" and step.target_column and step.target_column not in self._cols
        ]
        self._cols.extend(pending_columns)
        try:
            self._coerce_discard_intent(intent)
            self._coerce_protected_transform_intent(intent)
            return self._intent_to_pandas_op(intent)
        finally:
            for col in pending_columns:
                if col in self._cols:
                    self._cols.remove(col)

    def _intent_to_pandas_op(self, intent: Intent) -> List[dict]:
            """Dispatches structured intent steps to registered handlers."""
            if intent.primary_goal == "out_of_scope":
                return [{"function": "out_of_scope", "params": {"reason": intent.reasoning}}]

            ops = []
            for step in intent.steps:
                handler = self.handlers.get(step.kind)

                # 1. Handle missing handler
                if not handler:
                    if step.kind != "noop":
                        _LOGGER.warning(f"No handler registered for kind: {step.kind}")
                    continue

                # 2. Execute Handler
                try:
                    # Pass step parameters AND intent context (reasoning)
                    result = handler.build_op(step, intent)
                    if not result:
                        continue

                    # 3. Normalize result to a list (removes the list vs dict indentation)
                    new_ops = result if isinstance(result, list) else [result]

                    # 4. Log and Store
                    for op in new_ops:
                        _LOGGER.info(f"[Agent] Generated Op: {op['function']} with params {op.get('params')}")

                    ops.extend(new_ops)

                except Exception as e:
                    _LOGGER.error(f"Handler {step.kind} failed: {e}")

            # Auto-cleanup: scratch columns created only to help compute a
            # LATER step's result (is_temporary=True) never remain in the
            # live dataframe once the whole request has finished executing.
            final_targets = {
                s.target_column for s in intent.steps
                if s.kind == "transform" and not s.is_temporary and s.target_column
            }
            temp_columns = [
                s.target_column for s in intent.steps
                if s.kind == "transform" and s.is_temporary and s.target_column
                and s.target_column not in final_targets
            ]
            for col in dict.fromkeys(temp_columns):  # de-dup, preserve order
                ops.append({"function": "df.drop_column", "params": {"col": col}})

            return ops

    def _parse_intent_from_response(self, name: str, intent) -> Optional[Intent]:
        text = intent.content if hasattr(intent, 'content') else str(intent)
        if not text or not text.strip():
            return None

        # 1. Isolate JSON block
        start = text.find('{')
        end = text.rfind('}')
        if start == -1 or end == -1:
            # No JSON at all -- the LLM likely refused, asked a clarifying
            # question, or got confused by an ambiguous/malformed prompt.
            # Always surface its own words back to the user (truncated)
            # instead of a generic "Internal Agent Error", regardless of how
            # long the response is.
            _LOGGER.info(f"[{name}] No JSON found in response. Wrapping as out_of_scope.")
            return Intent(reasoning=text[:800].strip(), primary_goal="out_of_scope", steps=[])

        # 2. Extract and pre-clean (avoid breaking valid escaped newlines)
        json_str = text[start:end+1]

        # 3. Robust clean: replace actual newlines with spaces only if they aren't escaped
        # (Very basic heuristic for malformed LLM outputs)
        json_str = json_str.replace('\n', ' ').replace('\r', ' ')
        # Collapse multiple spaces
        json_str = re.sub(r'\s+', ' ', json_str).strip()

        try:
            # Try parsing with standard json
            data = json.loads(json_str)
            return Intent(**data)
        except Exception as e:
            _LOGGER.error(f"[{name}] JSON decode failed: {e}. String: {json_str[:200]}...")

            # 4. Emergency fallback: try to fix missing quotes around keys/values or trailing commas
            try:
                fixed_json = re.sub(r'("\s*:\s*"[^"]*")\s*(")', r'\1, \2', json_str) # Add missing comma between "key":"val" "key"
                fixed_json = re.sub(r'(false|true|null|\d+)\s*(")', r'\1, \2', fixed_json) # Add missing comma after primitives

                # Try parsing again
                data = json.loads(fixed_json)
                return Intent(**data)
            except Exception:
                pass

            # 5. Could not parse or repair the JSON either -- still give the
            # user something actionable instead of a hard "failed to
            # generate a plan" error further up the call chain.
            _LOGGER.warning(f"[{name}] Could not parse or repair JSON; wrapping raw text as out_of_scope.")
            return Intent(
                reasoning=f"The agent's response could not be parsed as a valid plan. Raw response (truncated): {text[:500].strip()}",
                primary_goal="out_of_scope",
                steps=[],
            )

    def _query_langchain(self, name: str, chain, instruction: str, system_prompt: str) -> Optional[dict]:
        try:
            _LOGGER.info(f"[{name}] Invoking chain: '{instruction[:50]}...'")
            # Using double braces for prompt formatting
            escaped_sys = system_prompt.replace("{", "{{").replace("}", "}}").replace("{{instruction}}", "{instruction}")

            # NOTE: If using RAG, add {{examples}} replacement here

            prompt = ChatPromptTemplate.from_messages([("system", escaped_sys), ("human", "{instruction}")])

            # Time the pure LLM round-trip (see plan Phase A). This is the
            # dominant cost of a query; ~chars/4 is a rough token estimate.
            prompt_chars = len(escaped_sys) + len(instruction)
            model_name = getattr(self, f"{name}_model", None) or name
            _t0 = time.perf_counter()
            response = (prompt | chain).invoke({"instruction": instruction})
            _llm_elapsed = time.perf_counter() - _t0

            _LOGGER.info(
                f"[{name}] LLM invoke took {_llm_elapsed:.2f}s "
                f"(model={model_name}, prompt~{prompt_chars} chars / ~{prompt_chars // 4} tokens)"
            )
            _LOGGER.info(f"[{name}] Response received")

            parsed_intent = None
            if isinstance(response, Intent):
                parsed_intent = response
            elif isinstance(response, dict):
                # with_structured_output can hand back a plain dict on some
                # langchain versions instead of the pydantic instance.
                try:
                    parsed_intent = Intent(**response)
                except Exception:
                    parsed_intent = self._parse_intent_from_response(name, response)
            else:
                parsed_intent = self._parse_intent_from_response(name, response)

            if parsed_intent:
                _LOGGER.info(f"[{name}] Reasoning: {parsed_intent.reasoning}")
                ops = self._resolve_intent_to_ops(parsed_intent)
                _LOGGER.info(f"[{name}] Converted to {len(ops)} operations")
                return ops
            return None

        except Exception as e:
            _LOGGER.warning(f"[{name}] Failed: {e}")
            # Remember the failure so query() can surface a specific message
            # (e.g. an auth/401 means the user isn't connected, not a planning bug).
            self._last_query_error = e
            return None

    @staticmethod
    def _is_auth_error(error) -> bool:
        """True when a provider error is an authentication/connection failure (401)."""
        if error is None:
            return False
        status = getattr(error, "status_code", None) or getattr(error, "code", None)
        if status == 401:
            return True
        text = str(error).lower()
        return (
            "401" in text
            or "unauthorized" in text
            or "user not found" in text
            or "invalid api key" in text
            or "no auth credentials" in text
            or "authentication" in text
        )

    def _try_query_provider(self, provider: str, instruction: str, system_prompt: str) -> Optional[List[dict]]:
            # 1. Dynamically find the chain (chain_opencode)
            chain = getattr(self, f"chain_{provider}", None)

            # 2. If it exists, use the standard LangChain method
            if chain:
                return self._query_langchain(provider, chain, instruction, system_prompt)

            return None

    def query(self, instruction: str, abort_event: Optional[threading.Event] = None, status_callback: Optional[Callable[[str], None]] = None) -> List[dict]:
        _query_t0 = time.perf_counter()
        _LOGGER.info(f"[Agent] Query started: '{instruction}'")
        if abort_event and abort_event.is_set(): return []

        # Reset per-query error tracking so a stale failure doesn't leak forward.
        self._last_query_error = None

        # Time the schema build (cheap when cached; see plan Phase A/B.3).
        _schema_t0 = time.perf_counter()
        self._setup_schema()
        self._setup_model_schema()
        _LOGGER.info(f"[Agent] Schema build took {time.perf_counter() - _schema_t0:.3f}s")

        # 1. Format metadata for the prompt
        schema_lines = []
        for col, meta in self.df_schema['metadata'].items():
            if col in self.df_schema['index_columns']:
                tag = "[INDEX]"
            else:
                tag = "[COL]"

            line = f"- {tag} `{col}` ({meta['dtype']})"
            if col == SampleStatsEx.ORIGIN.value and "samples" in meta:
                # Show the actual split values (handles ANY naming scheme,
                # not just train/val/test/inference/holdout), but give an
                # explicit, mechanical matching rule instead of leaving it to
                # freeform guessing — that's what previously caused the LLM to
                # confuse e.g. train_loader/val_loader. If it still can't tell
                # confidently, it should fall back to the user's plain word,
                # which _resolve_categorical_value then resolves deterministically.
                line += (
                    f" | This is the dataset SPLIT column. Actual values: {self._format_samples_for_prompt(meta['samples'], max_items=20)}. "
                    "Match the user's split word to whichever listed value "
                    "TEXTUALLY CONTAINS that word, case-insensitively (e.g. "
                    "'validation'/'val' -> the value containing 'val'; "
                    "'test'/'inference' -> the one containing 'test' or 'inf'; "
                    "'train' -> the one containing 'train'). Never swap two "
                    "listed values for each other. If unsure which one matches, "
                    "write the user's own plain word instead of guessing."
                )
            elif "range" in meta:
                line += f" | Range: {meta['range'][0]:.3f} to {meta['range'][1]:.3f} | Mean: {meta['mean']:.3f}"
            elif "samples" in meta:
                line += f" | Samples: {self._format_samples_for_prompt(meta['samples'])} | Unique: {meta['unique_count']}"
            schema_lines.append(line)

        formatted_schema = "\n".join(schema_lines)

        # 2. Format the live model architecture for the prompt (may be unavailable)
        if self.model_available:
            model_schema_lines = [
                f"- Layer `{row['layer_id']}` (`{row['layer_name']}` / {row['layer_type']}): "
                f"neurons_count={row['neurons_count']}, incoming_neurons_count={row['incoming_neurons_count']}, "
                f"frozen={row['frozen']}"
                for _, row in self.model_layers_df.iterrows()
            ]
            formatted_model_schema = "\n".join(model_schema_lines)
        else:
            formatted_model_schema = "No model is currently registered."

        system_prompt = INTENT_PROMPT.format(
            schema=formatted_schema,
            row_count=self.df_schema['row_count'],
            model_schema=formatted_model_schema,
            history="\\n".join(self.history[-5:]) if self.history else "None"
        )

        order = [self.preferred_provider]

        for provider in order:
            if abort_event and abort_event.is_set(): return []
            try:
                result = self._try_query_provider(provider, instruction, system_prompt)
                if result:
                    # Update History with Action
                    self.history.append(f"User: {instruction}")
                    self.history.append(f"Action: {len(result)} ops executed")
                    _LOGGER.info(f"[Agent] Query total wall time: {time.perf_counter() - _query_t0:.2f}s (provider={provider})")
                    return result
            except Exception as e:
                _LOGGER.error(f"Provider {provider} failed: {e}")
                continue

        # If we get here, all providers failed
        error_msg = "Internal Agent Error: Failed to generate a plan."
        if self._is_auth_error(self._last_query_error):
            # OpenCode rejected the request -- the agent isn't connected.
            # Invalidate the cached client so is_available()/CheckAgentHealth
            # immediately stop reporting "available" for a connection that
            # just proved broken, instead of leaving the health check
            # permanently stale until the process restarts.
            self.chain_opencode = None
            self._opencode_chat = None
            error_msg = (
                "Agent not connected: OpenCode rejected the request "
                "(401 Unauthorized). Re-initialize the agent with /init."
            )
        elif not self.is_available():
            error_msg = "No LLM provider configured. Please check your OpenCode server (OPENCODE_URL) and initialize the agent with /init."

        _LOGGER.info(f"[Agent] Query total wall time: {time.perf_counter() - _query_t0:.2f}s (no provider succeeded)")
        return [{"function": "out_of_scope", "params": {"reason": error_msg}}]

    # ------------------------------------------------------------------
    # Notebook code generation
    # ------------------------------------------------------------------

    def _compact_schema_for_prompt(self) -> str:
        """Return a "- `name` (dtype)" listing of the live dataframe, with
        index levels reported SEPARATELY from real columns.

        `sample_id`/`origin` are index levels on the notebook's `df` (set via
        `df.set_index([...], drop=True)` in DataService), never plain columns
        -- but `_setup_schema()` merges index-level names into the same
        `all_columns`/`metadata` structures it uses for its own stats-context
        purposes, so without this split the two are indistinguishable in the
        prompt and the LLM reliably emits `df["sample_id"]`/`df["origin"]`,
        which raises KeyError. `index_columns` is already computed by
        `_setup_schema()` for exactly this distinction; this method was simply
        not using it.

        Reuses the cached schema built for query() so notebook code-gen does not
        pay a second full stats pass.
        """
        try:
            self._setup_schema()
            schema = self.df_schema or {}
            meta = schema.get("metadata", {})
            index_names = set(schema.get("index_columns", []))

            column_lines = [f"- `{col}` ({info.get('dtype', '?')})"
                             for col, info in meta.items() if col not in index_names]
            index_lines = [f"- `{col}` ({info.get('dtype', '?')})"
                            for col, info in meta.items() if col in index_names]

            if not column_lines and not index_lines:
                return "(no dataframe columns available yet)"

            parts = ["Columns:\n" + "\n".join(column_lines) if column_lines
                     else "Columns: (none)"]
            if index_lines:
                parts.append(
                    "Index levels (NOT columns -- use df.index.get_level_values"
                    "('name') or df.reset_index() first, never df['name']):\n"
                    + "\n".join(index_lines)
                )
            return "\n\n".join(parts)
        except Exception as exc:
            _LOGGER.debug("notebook schema build failed: %s", exc)
            return "(dataframe schema unavailable)"

    @staticmethod
    def _extract_code_and_explanation(text: str):
        """Split an LLM reply into (code, explanation).

        Prefers a fenced ```python block; falls back to the first generic fence,
        then to treating the whole reply as code when no fence is present.
        """
        if text is None:
            return "", ""
        fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if fence:
            code = fence.group(1).strip()
            explanation = (text[:fence.start()] + text[fence.end():]).strip()
            return code, explanation
        return text.strip(), ""

    def generate_code(self, prompt: str, context_code: str = ""):
        """Propose Python for a notebook cell from a natural-language ``prompt``.

        This does NOT execute anything and does NOT touch the intent pipeline; it
        only asks OpenCode for runnable code. Returns a ``(code, explanation)``
        tuple. Raises RuntimeError when no provider is configured so the
        service can report a clean error.
        """
        if not self.is_available():
            raise RuntimeError(
                "Agent not configured. Initialize OpenCode with /init before "
                "using \">\" notebook cells."
            )

        system_prompt = NOTEBOOK_CODE_PROMPT.format(
            schema=self._compact_schema_for_prompt(),
            context_code=(context_code or "(none)").strip(),
        )
        # Escape braces the same way _query_langchain does so ChatPromptTemplate
        # does not treat stray { } in the schema/context as template variables.
        escaped_sys = system_prompt.replace("{", "{{").replace("}", "}}")
        chat_prompt = ChatPromptTemplate.from_messages(
            [("system", escaped_sys), ("human", "{instruction}")]
        )

        try:
            response = (chat_prompt | self.chain_opencode).invoke({"instruction": prompt})
            text = getattr(response, "content", None)
            if text is None:
                text = str(response)
            code, explanation = self._extract_code_and_explanation(text)
            self.history.append(f"User (notebook): {prompt}")
            self.history.append("Action: proposed notebook code")
            return code, explanation
        except Exception as exc:
            raise RuntimeError(f"Code generation failed: {exc}")

    # ------------------------------------------------------------------
    # Experiment report narrative
    # ------------------------------------------------------------------

    def generate_report_narrative(self, stats_summary: str) -> str:
        """Write the prose "Analysis" section for an experiment report from
        already-computed statistics (see weightslab/reporting.py's
        ``collect_report_context``). Grounded, not generative: the model only
        sees ``stats_summary`` (signal shapes + dataframe stats), never raw
        history, so it can comment on the numbers but not invent new ones.

        Mirrors ``generate_code``, but returns plain text (no code-fence
        extraction) and does not touch ``self.history`` -- this is a
        side-channel report artifact, not a step in the NL-to-data-operation
        conversation.
        """
        if not self.is_available():
            raise RuntimeError(
                "Agent not configured. Initialize OpenCode with /init before "
                "generating a report."
            )

        system_prompt = REPORT_ANALYSIS_PROMPT.format(
            stats_summary=(stats_summary or "(no data)").strip()
        )
        escaped_sys = system_prompt.replace("{", "{{").replace("}", "}}")
        chat_prompt = ChatPromptTemplate.from_messages(
            [("system", escaped_sys), ("human", "Write the analysis section.")]
        )

        try:
            response = (chat_prompt | self.chain_opencode).invoke({})
            text = getattr(response, "content", None)
            return text.strip() if text else str(response).strip()
        except Exception as exc:
            raise RuntimeError(f"Report narrative generation failed: {exc}")
