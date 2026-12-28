"""
Experiment Hash Generation Module

This module generates stable, deterministic hashes for experiment tracking.
The hash is based on three key components:
    1. Model architecture (structure and layer configuration) - 8 bytes
    2. Hyperparameters (config values) - 8 bytes
    3. Data state (UIDs, discard status, tags) - 8 bytes

Combined into a 24-byte hash that allows tracking what changed between versions.
"""

import hashlib
import json
import logging
import torch as th

from typing import Any, Dict, Optional, Set

from weightslab.data.sample_stats import SampleStatsEx


logger = logging.getLogger(__name__)

# The segment of a component that was never wrapped (``wl.watch_or_edit``): a
# normal state of a partly wrapped run, not an error and not "not computed yet".
UNWRAPPED_HASH = "00000000"

# Hyperparameters WeightsLab (or the Studio's buttons) writes itself. A script
# that wraps none still has these in the ledger's placeholder.
MANAGED_CONFIG_KEYS = frozenset({
    'is_training', 'pause_at_step', 'experiment_name', 'auditor_mode', 'auditorMode', 'evaluation_mode'})


def config_is_unwrapped(config: Optional[Dict[str, Any]]) -> bool:
    """True when *config* holds nothing the user set: no hyperparameters were wrapped."""
    return not config or all(key in MANAGED_CONFIG_KEYS for key in config)


def segment_is_unwrapped(component: str, segment: Optional[str]) -> bool:
    """True when *segment* (8 characters of an experiment hash) says that its
    *component* ('hp', 'model' or 'data') was not wrapped.

    For hyperparameters that is also the hash of an empty config, which is what
    a run without wrapped hyperparameters gets.
    """
    if not segment or segment == UNWRAPPED_HASH:
        return True
    return component == 'hp' and segment == _EMPTY_CONFIG_HASH


def _plain_keys(value: Any) -> Any:
    """*value* with every dict key turned into a string, so it can be sorted."""
    if isinstance(value, dict):
        return {str(k): _plain_keys(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_keys(v) for v in value]
    return value


class ExperimentHashGenerator:
    """Generates deterministic hashes for experiment tracking.

    Computes three separate 8-byte hashes:
    - Hyperparameters hash (learning rate, batch size, etc.)
    - Model architecture hash (layers, parameters, structure)
    - Data hash (UIDs, discard status, tags)

    These are combined into a final 24-byte hash in order: HP_MODEL_DATA
    This allows tracking what changed between experiment versions.

    Attributes:
        _last_hash (str): The most recently generated combined hash (24 chars)
        _last_hp_hash (str): Hash of the hyperparameters (8 chars)
        _last_model_hash (str): Hash of the model architecture (8 chars)
        _last_data_hash (str): Hash of the data state (8 chars)
    """

    def __init__(self):
        self._last_hash: Optional[str] = None
        self._last_hp_hash: Optional[str] = None
        self._last_model_hash: Optional[str] = None
        self._last_data_hash: Optional[str] = None
        # Bumped by edits that change no architecture (freeze, perturb,
        # reset ...): part of the model hash, so the run after them is a new
        # one. Empty (the default) leaves every hash as it always was.
        self.model_revision: str = ""

    def generate_hash(
        self,
        model: Optional[th.nn.Module] = None,
        config: Optional[Dict[str, Any]] = None,
        data_state: Optional[Dict[str, Any]] = None,
        model_init_step: int = 0,
        _last_time_loaded: float = 0.0
    ) -> str:
        """Generate a unique hash for the current experiment configuration.

        Computes three separate 8-byte hashes and combines them into a 24-byte hash.
        This allows tracking which component changed (model, config, or data).

        Args:
            model: PyTorch model to hash (architecture only, not weights)
            config: Dictionary of hyperparameters
            data_state: Dictionary with 'uids', 'discarded', 'tags' for data samples

        Returns:
            str: A 24-character hexadecimal hash string (8 + 8 + 8)
        """
        # Generate individual 8-byte hashes
        if config != -1:
            hp_hash = self._hash_config(config) if config is not None else "00000000"
        else:
            hp_hash = self._last_hp_hash or "00000000" # If config is -1, keep previous HP hash to avoid marking as changed
        if model != -1:
            model_hash = self._hash_model(model, model_init_step=model_init_step, _last_time_loaded=_last_time_loaded) if model is not None else "00000000"
        else:
            model_hash = self._last_model_hash or "00000000" # If model is -1, keep previous model hash to avoid marking as changed
        if data_state != -1:
            data_hash = self._hash_data_state(data_state) if data_state is not None else "00000000"
        else:
            data_hash = self._last_data_hash or "00000000" # If data_state is -1, keep previous data hash to avoid marking as changed

        # Combine into 24-byte hash: HP (8) + MODEL (8) + DATA (8)
        final_hash = f"{hp_hash}{model_hash}{data_hash}"

        # Store for comparison
        self._last_hash = final_hash
        self._last_hp_hash = hp_hash
        self._last_model_hash = model_hash
        self._last_data_hash = data_hash

        logger.info(f"Generated experiment hash: {final_hash}- (HP: {hp_hash}, Model: {model_hash}, Data: {data_hash})")
        logger.debug(f" HP hash: {hp_hash}")
        logger.debug(f" Model hash: {model_hash}")
        logger.debug(f" Data hash: {data_hash}")

        return final_hash

    def get_hash(self, component: str) -> Optional[str]:
        """Get the most recently generated hash for a specific component.

        Args:
            component (str): The component for which to retrieve the hash ('hp', 'model', 'data')

        Returns:
            str or None: Last generated hash for the specified component (8 bytes), or None if no hash generated yet
        """
        if component == 'hp':
            return self._last_hp_hash
        elif component == 'model':
            return self._last_model_hash
        elif component == 'data':
            return self._last_data_hash
        else:
            raise ValueError("Invalid component. Must be 'hp', 'model', or 'data'.")
        return self._last_data_hash

    def has_changed(
        self,
        model: Optional[th.nn.Module] = None,
        config: Optional[Dict[str, Any]] = None,
        data_state: Optional[Dict[str, Any]] = None,
        model_init_step: int = 0,
        force: bool = False,
        _last_time_loaded: float = 0.0
    ) -> tuple[bool, Set[str]]:
        """Check if the experiment configuration has changed.

        Checks all three components: model architecture, hyperparameters, and data.

        Args:
            model: PyTorch model to check
            config: Dictionary of hyperparameters to check
            data_state: Dictionary with data state (uids, discarded, tags)

        Returns:
            tuple: (has_changed: bool, changed_components: Set[str])
                where changed_components can contain 'model', 'config', 'data'
        """
        changed_components = set()

        # Check HP
        if config is not None:
            hp_hash = self._hash_config(config)
            if hp_hash != self._last_hp_hash or force:
                changed_components.add('hp')

        # Check model
        if model is not None:
            model_hash = self._hash_model(model, model_init_step=model_init_step, _last_time_loaded=_last_time_loaded)
            if model_hash != self._last_model_hash or force:
                changed_components.add('model')

        # Check data
        if data_state is not None:
            data_hash = self._hash_data_state(data_state)
            if data_hash != self._last_data_hash or force:
                changed_components.add('data')

        has_changed = len(changed_components) > 0

        if has_changed:
            logger.info(f"Experiment configuration changed: {changed_components}")

        return has_changed, changed_components

    def _hash_model(self, model: th.nn.Module, model_init_step: int = 0, _last_time_loaded: float = 0.0) -> str:
        """Generate a hash from model architecture.

        This captures the model structure (layer types, parameters, connections)
        but not the actual weights, so the same architecture always produces
        the same hash.

        Args:
            model: PyTorch model

        Returns:
            str: Hash of model architecture (8 bytes)

        TODO (GP): Hash should be generated directly from the model class and computed on demand. Same for data and HP.
        Maybe later neurons tracking and values in the hash.
        """
        try:
            # Get model architecture info
            arch_info = []

            # Model class name
            # arch_info.append(f"previously_loaded:{_last_time_loaded}") # Add a unique timestamp to ensure different hash for each load, even if architecture is the same - Update 20260819 not sure of the goal here anymore
            arch_info.append(f"class:{model.__class__.__name__ if not hasattr(model, 'model') else model.model.__class__.__name__}")
            arch_info.append(f"init_step:{int(model_init_step)}")
            if self.model_revision:
                arch_info.append(f"revision:{self.model_revision}")
            signature = getattr(model, 'architecture_signature', None)
            if isinstance(signature, str):
                arch_info.append(f"signature:{signature}")

            # Layer structure
            modules = model.model.named_modules() if hasattr(model, 'model') else model.named_modules()
            for name, module in modules:
                # Remove these trackers from hash
                if 'train_dataset_tracker' in name or 'eval_dataset_tracker' in name:
                    continue
                if name: # Skip root module
                    module_info = f"{name}:{module.__class__.__name__}"

                    # Add key parameters for common layer types
                    if isinstance(module, th.nn.Module) and hasattr(module, 'in_neurons') and hasattr(module, 'out_neurons'):
                        module_info += f"_in{module.in_neurons}_out{module.out_neurons}"
                    if hasattr(module, 'operation_age'):
                        for op_type, age in module.operation_age.items():
                            module_info += f"_{op_type}->{age}"

                    arch_info.append(module_info)

            # Create hash from architecture description (8 bytes = 8 chars hex)
            arch_str = "|".join(sorted(arch_info))
            return hashlib.sha256(arch_str.encode()).hexdigest()[:8]

        except Exception as e:
            logger.warning(f"Failed to hash model architecture: {e}")
            # Fallback: use model repr (8 bytes)
            try:
                return hashlib.sha256(str(model).encode()).hexdigest()[:8]
            except Exception:
                return "00000000"

    def _hash_config(self, config: Dict[str, Any]) -> str:
        """Generate a hash from hyperparameters configuration.

        Args:
            config: Dictionary of hyperparameters

        Returns:
            str: Hash of configuration (8 bytes)
        """
        # Remove random state from config, i.e., root log dir as can be generated randomly
        # TODO (GP): Config from weightslab for experiment state should be in a cfg['exp_state'] or something not wrote and considered.
        config_cp = config.copy()
        # config_cp.pop('root_log_dir', None)  # Ensure a new root_log_dir change the hash: we continue the experiment with new hash
        config_cp.pop('is_training', None)
        config_cp.pop('pause_at_step', None)
        # experiment_name is a user-facing label managed by WeightsLab (see
        # CheckpointManager.rename_run) -- it must be renamable without ever
        # flipping which experiment hash a run resolves to.
        config_cp.pop('experiment_name', None)
        # config_cp.pop('auditor_mode', None) # Audit should be another state
        if 'auditor_mode' not in config_cp:
            config_cp['auditor_mode'] = False

        try:
            # Sort keys for deterministic hashing
            # Convert to JSON string for stable representation
            config_str = json.dumps(config_cp, sort_keys=True, default=str)
            return hashlib.sha256(config_str.encode()).hexdigest()[:8]
        except Exception as e:
            # E.g. keys of several types ({0: 'cat', 'other': 1}) can't be sorted.
            # Never the unwrapped hash: these hyperparameters are wrapped, and
            # training waits for their hash before it can start.
            logger.debug(f"Hashing the config with its keys as text: {e}")
            try:
                config_str = json.dumps(_plain_keys(config_cp), sort_keys=True, default=str)
            except Exception as e2:
                logger.warning(f"Failed to hash config as JSON, using its text: {e2}")
                config_str = str(config_cp)
            return hashlib.sha256(config_str.encode()).hexdigest()[:8]

    def _hash_data_state(self, data_state: Dict[str, Any]) -> str:
        """Generate a hash from data state (UIDs, discard status, tags).

        Args:
            data_state: Dictionary with 'uids', 'discarded', 'tags'
                - uids: List of sample UIDs
                - discarded: Set of discarded UIDs
                - tags: Dict mapping UID to list of tags

        Returns:
            str: Hash of data state (8 bytes)
        """
        import pandas as pd
        try:
            # Extract components
            uids = list(data_state.get(SampleStatsEx.DISCARDED.value, dict()).keys())
            discarded = data_state.get(SampleStatsEx.DISCARDED.value, dict())
            tags = data_state.get(SampleStatsEx.TAG.value, {})

            # Create deterministic representation
            # Sort UIDs and include discard status and tags
            data_info = []
            for uid in sorted(uids, key=lambda value: str(value)):
                val = discarded.get(uid, False)
                # Handle potential NaN or None: treat as False
                is_discarded = bool(val) if pd.notna(val) else False

                uid_tags = sorted(tags.get(uid, []))
                data_info.append(f"{uid}:d{int(is_discarded)}:t{','.join(uid_tags)}")

            data_str = "|".join(data_info)
            return hashlib.sha256(data_str.encode()).hexdigest()[:8]
        except Exception as e:
            logger.warning(f"Failed to hash data state: {e}")
            return "00000000"

    def get_last_hash(self) -> Optional[str]:
        """Get the most recently generated hash.

        Returns:
            str or None: Last generated hash (24 bytes), or None if no hash generated yet
        """
        return self._last_hash

    def get_component_hashes(self) -> Dict[str, Optional[str]]:
        """Get individual component hashes.

        Returns:
            dict: Dictionary with 'hp', 'model', 'data' hash values (8 bytes each)
                 and 'combined' (24 bytes total)
        """
        return {
            'hp': self._last_hp_hash,
            'model': self._last_model_hash,
            'data': self._last_data_hash,
            'combined': self._last_hash
        }

    def restore_hashes(
        self,
        component_hashes: Optional[Dict[str, Optional[str]]] = None,
        combined_hash: Optional[str] = None
    ) -> None:
        """Restore last known hashes so change detection stays consistent.

        This is used when reloading manager state to keep the hash generator
        in sync with the previously computed hashes. If a combined hash is
        provided, it is split into component hashes when they are missing.
        """
        hashes = component_hashes or {}

        hp_hash = hashes.get('hp') if isinstance(hashes, dict) else None
        model_hash = hashes.get('model') if isinstance(hashes, dict) else None
        data_hash = hashes.get('data') if isinstance(hashes, dict) else None

        combined = (hashes.get('combined') if isinstance(hashes, dict) else None) or combined_hash

        # If we have a combined hash, use it to fill missing components
        if combined and len(str(combined)) >= 24:
            combined_str = str(combined)[:24]
            hp_hash = hp_hash or combined_str[0:8]
            model_hash = model_hash or combined_str[8:16]
            data_hash = data_hash or combined_str[16:24]
            combined = combined_str

        # If components are present but combined is missing, rebuild combined
        if not combined and hp_hash and model_hash and data_hash:
            combined = f"{hp_hash}{model_hash}{data_hash}"

        self._last_hp_hash = hp_hash
        self._last_model_hash = model_hash
        self._last_data_hash = data_hash
        self._last_hash = combined

        logger.debug(
            f"Restored hashes hp={hp_hash}, model={model_hash}, data={data_hash}, combined={combined}"
        )

    def compare_hashes(self, hash1: str, hash2: str) -> Set[str]:
        """Compare two 24-byte hashes and identify what changed.

        Args:
            hash1: First hash (24 chars)
            hash2: Second hash (24 chars)

        Returns:
            Set of changed components: 'model', 'config', 'data'
        """
        if len(hash1) != 24 or len(hash2) != 24:
            logger.warning(f"Invalid hash lengths: {len(hash1)}, {len(hash2)}")
            return set()

        changed = set()

        # Compare each 8-byte segment (HP_MODEL_DATA)
        if hash1[0:8] != hash2[0:8]:
            changed.add('hp')
        if hash1[8:16] != hash2[8:16]:
            changed.add('model')
        if hash1[16:24] != hash2[16:24]:
            changed.add('data')

        return changed


# The hyperparameters segment of a run that wrapped none (see segment_is_unwrapped).
_EMPTY_CONFIG_HASH = ExperimentHashGenerator()._hash_config({})
