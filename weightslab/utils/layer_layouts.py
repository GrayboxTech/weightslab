"""How a layer lays out its neurons: which axis of its weight lists the
output neurons, and which size attributes follow when neurons are pruned or
added.

torch's own layers are known here (a transposed convolution and an embedding
keep their outputs on axis 1). Layers from other libraries register a
:class:`LayerLayout`; Hugging Face transformers' ``Conv1D`` -- a linear layer
whose weight is stored ``(in, out)``, used by GPT-2, GPT-1, CTRL ... -- is
registered below without importing transformers.

    from weightslab.utils.layer_layouts import LayerLayout, register_layer_layout
    register_layer_layout(LayerLayout(
        matches=lambda m: isinstance(m, MyTransposedLinear),
        out_axis=1,
        sync=lambda m, w: setattr(m, "out_features", int(w.shape[1]))))
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch as th
import torch.nn as nn


@dataclass
class LayerLayout:
    """*matches(module)* says whether this layout applies; *out_axis* is the
    weight axis of the output neurons (the input axis is the other one of a
    2-D weight); *sync(module, weight)* updates the module's size attributes
    after an edit changed its weight's shape; *in_out* returns
    ``(in_dim, out_dim, in_name, out_name)`` for WeightsLab's per-layer
    bookkeeping."""
    matches: Callable[[nn.Module], bool]
    out_axis: int = 0
    sync: Optional[Callable[[nn.Module, th.Tensor], None]] = None
    in_out: Optional[Callable[[nn.Module], Tuple[int, int, str, str]]] = None
    size_attrs: Tuple[str, ...] = ()      # put back when an edit is rolled back
    primary: str = ""                     # the parameter listing the neurons (default: weight)
    name: str = ""


_LAYOUTS: List[LayerLayout] = []


def register_layer_layout(layout: LayerLayout) -> None:
    """Add *layout*; later registrations win over earlier ones."""
    _LAYOUTS.insert(0, layout)


def layout_of(module: nn.Module) -> Optional[LayerLayout]:
    for layout in _LAYOUTS:
        try:
            if layout.matches(module):
                return layout
        except Exception:
            continue
    return None


def primary_param(module: nn.Module) -> str:
    """The parameter whose *out_axis* lists the module's neurons ('' = weight)."""
    layout = layout_of(module)
    return layout.primary if layout is not None else ""


def out_axis(module: nn.Module) -> int:
    """The axis of ``module.weight`` that lists its output neurons."""
    layout = layout_of(module)
    if layout is not None:
        return layout.out_axis
    if isinstance(module, (nn.modules.conv._ConvTransposeNd, nn.Embedding)):
        return 1
    return 0


def sync_sizes(module: nn.Module, weight: Optional[th.Tensor]) -> bool:
    """Update a registered layer's size attributes; False when none applies."""
    layout = layout_of(module)
    if layout is None or layout.sync is None:
        return False
    layout.sync(module, weight)
    return True


# ---------------------------------------------------------------------------
# Hugging Face transformers
# ---------------------------------------------------------------------------
def _is_hf_conv1d(module: nn.Module) -> bool:
    # transformers.pytorch_utils.Conv1D: weight (nx, nf), bias (nf,).
    return hasattr(module, "nf") and hasattr(module, "nx") and any(
        c.__name__ == "Conv1D" and c.__module__.startswith("transformers") for c in type(module).__mro__)


def _sync_hf_conv1d(module: nn.Module, weight: Optional[th.Tensor]) -> None:
    if weight is not None:
        module.nx, module.nf = int(weight.shape[0]), int(weight.shape[1])


register_layer_layout(LayerLayout(
    matches=_is_hf_conv1d, out_axis=1, sync=_sync_hf_conv1d,
    in_out=lambda m: (int(m.nx), int(m.nf), "nx", "nf"), size_attrs=("nf", "nx"),
    name="transformers Conv1D"))


def _is_hf_experts(module: nn.Module) -> bool:
    # transformers' mixture-of-experts weights (Mixtral, Qwen-MoE, DeepSeek,
    # gpt-oss ...): down_proj (experts, hidden, intermediate) next to
    # gate_up_proj / up_proj (experts, [2 x] intermediate, hidden).
    down = module._parameters.get("down_proj") if hasattr(module, "_parameters") else None
    return isinstance(down, th.Tensor) and down.ndim == 3 and \
        any(isinstance(module._parameters.get(n), th.Tensor) for n in ("gate_up_proj", "up_proj"))


def _sync_hf_experts(module: nn.Module, weight: Optional[th.Tensor]) -> None:
    down = module._parameters["down_proj"]
    if hasattr(module, "intermediate_dim"):
        module.intermediate_dim = int(down.shape[-1] if not getattr(module, "is_transposed", False)
                                      else down.shape[-2])


# An expert's neurons are its intermediate ones: neuron i of every expert
# (the experts share one 3-D tensor); the number of experts never changes.
register_layer_layout(LayerLayout(
    matches=_is_hf_experts, out_axis=2, primary="down_proj", sync=_sync_hf_experts,
    size_attrs=("intermediate_dim",), name="transformers experts"))


# ---------------------------------------------------------------------------
# Layers whose neurons must move together
# ---------------------------------------------------------------------------
# A forward can tie layers by arithmetic the trace cannot see: diffusers'
# attention takes ``head_dim = key.shape[-1] // heads`` and views q, k AND v
# with it, so to_q, to_k and to_v keep one width, neuron for neuron.
_TIED: List[Tuple[Callable[[nn.Module], bool], Callable[[nn.Module], List[nn.Module]]]] = []


def register_tied_layers(matches: Callable[[nn.Module], bool],
                         layers: Callable[[nn.Module], List[nn.Module]]) -> None:
    """For a module that *matches*, the output neurons of ``layers(module)``
    are coupled index by index (pruning neuron i of one prunes it in all)."""
    _TIED.insert(0, (matches, layers))


def tied_layers(module: nn.Module) -> List[nn.Module]:
    for matches, layers in _TIED:
        try:
            if matches(module):
                return [m for m in layers(module) if isinstance(m, nn.Module)]
        except Exception:
            continue
    return []


def _is_diffusers_attention(module: nn.Module) -> bool:
    return type(module).__module__.startswith("diffusers") and all(
        isinstance(getattr(module, n, None), nn.Module) for n in ("to_q", "to_k", "to_v"))


register_tied_layers(_is_diffusers_attention, lambda m: [m.to_q, m.to_k, m.to_v])
