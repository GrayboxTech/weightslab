import time
import logging

from weightslab.components.global_monitoring import pause_controller


# Init global logger
logger = logging.getLogger(__name__)


class ExperimentContext:
    """
    Ledger-backed experiment context.

    Resolves and caches components from the GLOBAL_LEDGER:
    model, train/test dataloaders, optimizer, hyperparams, logger,
    and builds hyper_parameter descriptors used by the protocol.
    """

    def __init__(self, exp_name: str | None = None):
        # Accept an explicit experiment name or resolve from the ledger.
        self._exp_name = exp_name
        # Components resolved from GLOBAL_LEDGER (model, dataloaders, optimizer,
        # hyperparams, logger). Populated lazily by ensure_components().
        self._components = {}
        # Hyper-parameter descriptors
        self.hyper_parameters = None

    @property
    def components(self):
        self.ensure_components()
        return self._components

    @property
    def exp_name(self):
        return self._exp_name

    def ensure_components(self, force: bool = False):
        """Ensure ledger-backed components are resolved and available on
        `self` (model, train/test dataloaders, optimizer, hyperparams,
        logger).
        """
        # Simple caching to avoid thrashing the ledger on every RPC call
        now = time.time()
        if not force and self._components and (now - getattr(self, '_last_resolve_time', 0) < 5.0):
            return

        from weightslab.backend.ledgers import (
            get_checkpoint_manager,
            list_checkpoint_managers,
            get_hyperparams,
            list_hyperparams,
            get_model,
            list_models,
            get_dataloader,
            list_dataloaders,
            get_optimizer,
            list_optimizers,
            get_logger,
            list_loggers,
            resolve_hp_name,
            list_dataframes,
            get_dataframe,
        )

        # resolve model
        model = None
        try:
            names = list_models()
            if self._exp_name and self._exp_name in names:
                model = get_model(self._exp_name)
            elif "experiment" in names:
                model = get_model("experiment")
            elif "main" in names:
                model = get_model("main")
            elif len(names) == 1:
                model = get_model()
        except Exception:
            model = None
        if model == None:  # noqa: E711
            # An empty ledger Proxy: this script wraps no model. Services test
            # `model is None`, which a Proxy never is.
            model = None

        # resolve dataloaders (prefer explicit names 'train' / 'eval' / 'test' / 'train_loader' / 'test_loader')
        data_loaders = {}
        try:
            dnames = list_dataloaders()
            for dname in dnames:
                data_loaders[dname] = get_dataloader(dname) # pre-load to catch errors early
        except Exception:
            logger.error("Error while listing/resolving dataloaders", exc_info=True)
            pass

        # resolve optimizer
        optimizer = None
        try:
            onames = list_optimizers()
            if len(onames) == 1:
                optimizer = get_optimizer()
            elif "_optimizer" in onames:
                optimizer = get_optimizer("_optimizer")
        except Exception:
            optimizer = None

        # resolve hyperparams (by exp_name or single set)
        hyperparams = None
        try:
            hp_names = list_hyperparams()
            if self._exp_name and self._exp_name in hp_names:
                hyperparams = get_hyperparams(self._exp_name)
            else:
                hp_name = resolve_hp_name()
                if hp_name:
                    hyperparams = get_hyperparams(hp_name)
        except Exception:
            hyperparams = None

        # resolve logger
        signal_logger = None
        try:
            lnames = list_loggers()
            if len(lnames) == 1:
                signal_logger = get_logger()
            elif "main" in lnames:
                signal_logger = get_logger("main")
        except Exception:
            signal_logger = None

        # resolve checkpoint manager
        checkpoint_manager = None
        try:
            lnames = list_checkpoint_managers()
            if len(lnames) == 1:
                checkpoint_manager = get_checkpoint_manager()
            elif "main" in lnames:
                checkpoint_manager = get_checkpoint_manager("main")
        except Exception:
            checkpoint_manager = None

        # resolve dataframe manager
        df_manager = None
        try:
            dfnames = list_dataframes()
            if len(dfnames) == 1:
                df_manager = get_dataframe()
            elif "main" in dfnames:
                df_manager = get_dataframe("main")
        except Exception:
            df_manager = None

        self._components = {
            "model": model,
            "optimizer": optimizer,
            "hyperparams": hyperparams,
            "signal_logger": signal_logger,
            "trainer": pause_controller,
            "checkpoint_manager": checkpoint_manager,
            "df_manager": df_manager
        }
        self._components.update(data_loaders) # add all dataloaders found
        self._last_resolve_time = now

        # Build hyper-parameter descriptors used by the protocol. Use
        # ledger-backed hyperparams when available, with safe fallbacks.
        def _hp_getter(key, default=None):
            def _g():
                try:
                    hp = self._components.get("hyperparams")
                    if "." in key:
                        parts = key.split(".") if key else []
                        cur = hp
                        for p in parts:
                            cur = cur[p]
                        return cur
                    if isinstance(hp, dict):
                        return hp.get(key, default)
                    elif hasattr(hp, "get"):
                        return hp.get(key, default)
                except Exception:
                    pass
                return default

            return _g

        def _get_last_hash():
            # Try to get last checkpoint hash from checkpoint manager, otherwise return placeholder
            last_hash = "000000000000000000000000"
            try:
                chkpt_m = self._components.get("checkpoint_manager")
                if chkpt_m and hasattr(chkpt_m, "get_current_experiment_hash"):
                    resolved = chkpt_m.get_current_experiment_hash()
                    if resolved:
                        last_hash = resolved
            except Exception:
                pass
            # Return the full hash; the UI groups it into readable 8-char
            # dash-separated segments (no masking/truncation).
            return last_hash

        def _get_model_age():
            # Get model age from model if available (e.g. via get_age() or current_step), otherwise return -1
            model = self._components.get("model")
            if model:
                if hasattr(model, 'get_age'):
                    return int(model.get_age())
                elif hasattr(model, 'current_step'):
                    return int(model.current_step)
            return -1

        def _get_total_steps():
            # Try to infer Total = Current (Elapsed) + Remaining
            try:
                # Get current step from model
                current = 0
                model = self._components.get("model")
                if model:
                    if hasattr(model, 'get_age'):
                        current = int(model.get_age())
                    elif hasattr(model, 'current_step'):
                        current = int(model.current_step)

                # Get remaining from hyperparams
                remaining = _hp_getter("training_steps_to_do", 999)()

                # If explicit total is set, use it. Otherwise calculate.
                explicit_total = _hp_getter("total_training_steps", None)()
                if explicit_total is not None:
                    return explicit_total

                return current + int(remaining)
            except Exception:
                return 0

        # TODO (GP): expand hyper-parameters exposed here
        self.hyper_parameters = {
            ("Experiment Name", "experiment_name", "text", lambda: _hp_getter("experiment_name", "Anonymous")()),
            ("Last hash", "last_hash", "text", lambda: _get_last_hash()),
            ("Model Age", "model_age", "number", _get_model_age),
            ("Total Training Steps", "total_training_steps", "number", _get_total_steps),
            ("Left Training Steps", "training_left", "number", _hp_getter("training_steps_to_do", 999)),
            ("Eval Frequency", "eval_frequency", "number", _hp_getter("eval_full_to_train_steps_ratio", 100)),
            ("Checkpoint Frequency", "checkpoint_frequency", "number", _hp_getter("experiment_dump_to_train_steps_ratio", 100)),

            # ("Learning Rate", "learning_rate", "number", _hp_getter("optimizer.lr", _hp_getter("model.lr", 1e-3))),

            ("Batch Size", "batch_size", "number", _hp_getter("data.train_loader.batch_size", 'n.a.')),
            ("Val Batch Size", "val_batch_size", "number", _hp_getter("data.val_loader.batch_size", 'n.a.')),
            ("Test Batch Size", "test_batch_size", "number", _hp_getter("data.test_loader.batch_size", 'n.a.')),

            ("Is Training", "is_training", "number", _hp_getter("is_training", 0)),
            ("Auditor Mode", "auditor_mode", "number", _hp_getter("auditor_mode", 0)),
        }
