import os
import time
import types
import logging
import threading
import grpc
import pandas as pd

import weightslab.proto.experiment_service_pb2 as pb2
import weightslab.proto.experiment_service_pb2_grpc as pb2_grpc

from weightslab.components.global_monitoring import (
    weightslab_rlock, try_acquire_rlock, _GRPC_LOCK_TIMEOUT_S, guard_training_context, pause_controller)
from weightslab.trainer.trainer_tools import get_hyper_parameters_pb, get_layer_representation, get_layer_representations, get_data_set_representation
from weightslab.backend.ledgers import set_hyperparam, list_hyperparams, resolve_hp_name, get_hyperparams
from weightslab.backend import ledgers
from weightslab.backend.audit_logger import AuditLogger
from weightslab.trainer.services.model_service import ModelService
from weightslab.trainer.services.data_service import DataService
from weightslab.trainer.services.agent_service import AgentService
from weightslab.trainer.services.notebook_service import NotebookService
from weightslab.data.sample_stats import SampleStatsEx
from weightslab.components.evaluation_controller import eval_controller


# Logger
logger = logging.getLogger(__name__)


# Default cap on the number of per-sample logger points returned per sample in the
# break-by-slices view. A run with 10k tagged samples × 10k steps would otherwise
# stream 100M points. Override with the WL_MAX_POINTS_PER_SAMPLE env variable
# (see docs/configuration.rst). Set to 0 (or a negative value) to disable the cap.
_DEFAULT_MAX_POINTS_PER_SAMPLE = 200


def _max_points_per_sample() -> int:
    """Read WL_MAX_POINTS_PER_SAMPLE; 0/negative/invalid disables the cap (returns 0)."""
    raw = os.getenv("WL_MAX_POINTS_PER_SAMPLE")
    if raw is None or raw == "":
        return _DEFAULT_MAX_POINTS_PER_SAMPLE
    try:
        val = int(raw)
    except (TypeError, ValueError):
        logger.warning(
            "WL_MAX_POINTS_PER_SAMPLE=%r is not an integer — using default %d",
            raw, _DEFAULT_MAX_POINTS_PER_SAMPLE,
        )
        return _DEFAULT_MAX_POINTS_PER_SAMPLE
    return max(0, val)


def _downsample_uniform(series, max_points: int):
    """Reduce a per-sample, step-ordered ``series`` to at most ``max_points`` items.

    Uses evenly-spaced index selection that ALWAYS keeps the first and last point
    (so the curve's endpoints — start and most-recent value — are preserved) and
    samples the interior uniformly. This is a cheap, shape-preserving downsample;
    it does not invent interpolated values, it picks a representative subset of the
    real logged points. ``max_points <= 0`` means "no cap" (returns ``series``).
    """
    n = len(series)
    if max_points <= 0 or n <= max_points:
        return series
    return [series[index] for index in _uniform_indices(n, max_points)]


def _uniform_indices(n: int, max_points: int) -> list:
    """Evenly spaced indices across ``[0, n-1]``, inclusive of both endpoints.

    Factored out of ``_downsample_uniform`` so the outlier-preserving variant can
    reuse the exact same baseline instead of re-deriving one with a fixed stride —
    a stride starting at 0 silently drops the tail of a fixed-length run (with
    10000 points capped to 1000 the last kept index is 9990, so the most recent
    9 steps never reach the plot).
    """
    if max_points == 1:
        return [n - 1]
    seen = set()
    picked = []
    for i in range(max_points):
        index = round(i * (n - 1) / (max_points - 1))
        if index not in seen:
            seen.add(index)
            picked.append(index)
    return picked


def _outliers_pb(entry) -> list:
    """Convert a signal entry's stored outliers into ``SignalOutlier`` messages."""
    raw = entry.get("outliers") or []
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        sample_id = str(item.get("sample_id", ""))
        if not sample_id:
            continue
        try:
            value = float(item.get("value", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        out.append(pb2.SignalOutlier(sample_id=sample_id, value=value))
    return out


def _logger_point_pb(metric_name: str, entry: dict, sample_id: str = "") -> "pb2.LoggerDataPoint":
    """Build one ``LoggerDataPoint`` from a logger history/queue entry dict.

    Shared by the full-history and live-queue paths so the two can't drift on
    which fields they forward.
    """
    return pb2.LoggerDataPoint(
        metric_name=metric_name,
        model_age=entry.get("model_age", 0),
        metric_value=entry.get("metric_value", 0.0),
        experiment_hash=entry.get("experiment_hash", "N.A."),
        timestamp=int(entry.get("timestamp", time.time())),
        sample_id=sample_id,
        is_evaluation_marker=bool(entry.get("is_evaluation_marker", False)),
        split_name=str(entry.get("split_name", "")),
        evaluation_tags=[str(tag) for tag in entry.get("evaluation_tags", []) or []],
        point_note=str(entry.get("point_note", "")),
        audit_mode=bool(entry.get("audit_mode", False)),
        outliers=_outliers_pb(entry),
        outlier_count=int(entry.get("outlier_count", 0) or 0),
        sample_count=int(entry.get("sample_count", 0) or 0),
        trend_value=float(entry.get("trend_value") or 0.0),
        trend_margin=float(entry.get("trend_margin") or 0.0),
        # Explicit flags: a band of (0, 0) is indistinguishable from "no band" on
        # the wire, since proto3 scalars have no presence.
        has_trend_band=entry.get("trend_value") is not None and entry.get("trend_margin") is not None,
        value_min=float(entry.get("value_min") or 0.0),
        value_max=float(entry.get("value_max") or 0.0),
        has_value_range=entry.get("value_min") is not None and entry.get("value_max") is not None,
    )


def _downsample_preserving_outliers(signal_history, max_points: int):
    """Downsample ``signal_history`` to ~``max_points``, never dropping a spike.

    Uniform sampling is fine for the smooth body of a curve but would throw away
    exactly the anomalies the plot is meant to surface — an outlier is by nature
    a single step, so keeping 1 point in 5 loses 4 out of 5 of them. Points
    carrying outliers are therefore always kept, on top of the uniform baseline.

    The baseline comes from ``_uniform_indices`` rather than a fixed stride so the
    curve's endpoints survive: the most recent step is what the user is watching,
    and a stride anchored at index 0 drops the tail of a fixed-length run.

    The result can exceed ``max_points`` on a pathologically spiky run; that is
    the intended trade (completeness of anomalies over an exact cap).
    """
    n = len(signal_history)
    if max_points <= 0 or n <= max_points:
        return signal_history

    keep = set(_uniform_indices(n, max_points))
    keep.update(
        index for index, entry in enumerate(signal_history) if entry.get("outliers")
    )
    return [signal_history[index] for index in sorted(keep)]


class ExperimentService(pb2_grpc.ExperimentServiceServicer):
    """
    Domain-level experiment service that orchestrates model/data services
    and handles general experiment-related commands.
    """

    # Limit concurrent GetLatestLoggerData calls to 3 to avoid piling up under slow I/O
    _logger_data_semaphore = threading.Semaphore(3)

    def __init__(self, ctx, root_log_dir: str = None):
        self._ctx = ctx
        self.model_service = ModelService(ctx)
        self.data_service = DataService(ctx)
        # Let the data-manipulation agent invoke architecture ops (freeze/reset)
        # in-process, reusing the same code path as the ManipulateWeights RPC.
        self.data_service.model_service = self.model_service
        self.agent_service = AgentService(self.data_service)
        # Shared in-process notebook kernel (studio UI). Reuses the data service
        # for the live dataframe view and the agent for "> ..." code generation.
        self.notebook_service = NotebookService(self.data_service, root_log_dir)
        # Per-instance in-flight counter for GetLatestLoggerData
        self._logger_data_in_flight = 0
        self._logger_data_counter_lock = threading.Lock()

        # Initialize audit logger
        self.audit_logger = None
        if root_log_dir:
            try:
                self.audit_logger = AuditLogger(root_log_dir, ctx.exp_name or "default")
            except Exception as e:
                logger.warning(f"Failed to initialize audit logger: {e}")

    def _log_audit(
        self,
        action_type: str,
        status: str,
        details: dict = None,
        error: str = None,
    ) -> None:
        """Helper to log audit events if logger is available."""
        if self.audit_logger:
            try:
                self.audit_logger.log_event(
                    action_type=action_type,
                    status=status,
                    details=details,
                    error=error,
                )
            except Exception as e:
                logger.debug(f"Failed to log audit event: {e}")

    def _kick_eval_worker(self) -> None:
        """Best-effort trigger of backend-thread evaluation execution."""
        try:
            from weightslab import src as wl_src
            wl_src.trigger_pending_evaluation_async()
        except Exception as exc:
            logger.debug("[ExperimentService] Failed to kick eval worker: %s", exc)

    # -------------------------------------------------------------------------
    # Logger queue sync for WeightsStudio
    # -------------------------------------------------------------------------
    def GetLatestLoggerData(self, request, context):
        """
        Returns logger data for WeightsStudio polling.
        - If request_full_history is True: returns full history (limited by max_points per signal)
        - If request_full_history is False: returns only new data from the queue since last request
        - If break_by_slices is True: returns per-sample data filtered by tags
        """
        _t0 = time.monotonic()

        with self._logger_data_counter_lock:
            self._logger_data_in_flight += 1
            _in_flight = self._logger_data_in_flight

        logger.debug("GetLatestLoggerData: start (in_flight=%d, full_history=%s)",
                     _in_flight, request.request_full_history)

        # Concurrency cap: if already 3 calls in-flight, reject immediately
        acquired = self._logger_data_semaphore.acquire(blocking=False)
        if not acquired:
            elapsed_ms = (time.monotonic() - _t0) * 1000
            logger.warning("GetLatestLoggerData: concurrency cap hit (in_flight=%d), dropping after %.1fms",
                           _in_flight, elapsed_ms)
            with self._logger_data_counter_lock:
                self._logger_data_in_flight -= 1
            return pb2.GetLatestLoggerDataResponse(points=[])

        try:
            return self._get_latest_logger_data_impl(request, context)
        except Exception:
            elapsed_ms = (time.monotonic() - _t0) * 1000
            logger.exception("GetLatestLoggerData: handler exception after %.1fms (in_flight=%d)",
                             elapsed_ms, _in_flight)
            raise
        finally:
            self._logger_data_semaphore.release()
            with self._logger_data_counter_lock:
                self._logger_data_in_flight -= 1
            elapsed_ms = (time.monotonic() - _t0) * 1000
            _active = context.is_active() if context else True
            _level = logger.warning if elapsed_ms > 2000 else logger.debug
            _level("GetLatestLoggerData: done elapsed=%.1fms in_flight_peak=%d client_active=%s",
                   elapsed_ms, _in_flight, _active)

    def GetStepSamples(self, request, context):
        """Return every sample id behind one plotted step.

        The plot's "Highlight step samples" action shows the whole batch for a
        point, so the answer must come from the per-sample table rather than from
        the outlier list recorded on the aggregated point.
        """
        self._ctx.ensure_components()
        signal_logger = self._ctx.components.get("signal_logger")
        if signal_logger is None:
            return pb2.StepSamplesResponse(
                success=False, message="Signal logger unavailable")

        metric_name = str(request.metric_name or "")
        if not metric_name:
            return pb2.StepSamplesResponse(
                success=False, message="metric_name is required")

        # The UI asks by the name it displays, which is not always the name the
        # signal is stored under (see LoggerQueue.resolve_graph_name and the
        # GetSignalTrajectory RPC, which resolves the same way). Without this a
        # near-miss spelling reported "no per-sample data" -- indistinguishable
        # from a signal that genuinely logs only an aggregate.
        resolved = metric_name
        try:
            resolved = signal_logger.resolve_graph_name(metric_name) or metric_name
        except Exception:
            logger.debug("GetStepSamples: could not resolve %r, using it as-is",
                         metric_name, exc_info=True)

        try:
            sample_ids, total = signal_logger.get_step_sample_ids(
                resolved,
                str(request.experiment_hash or ""),
                int(request.model_age),
                int(request.max_samples or 0),
            )
        except Exception as exc:
            logger.exception("GetStepSamples failed for %s", metric_name)
            return pb2.StepSamplesResponse(success=False, message=str(exc))

        if not sample_ids:
            # Not an error: signals that log only an aggregate have no per-sample
            # rows, and the UI needs to tell that apart from a failure.
            return pb2.StepSamplesResponse(
                success=True,
                message=f"No per-sample data recorded for {resolved} at step {request.model_age}",
                sample_ids=[], total_available=0,
            )

        # Each id's own value at this exact step -- lets the "snapshot this
        # step" action save real per-sample numbers rather than just the ids.
        # `""` means "any run" for get_step_sample_ids above but query_per_sample_at_step
        # takes None for that, hence the conversion.
        exp_hash = str(request.experiment_hash or "") or None
        values_by_id = {}
        try:
            values_by_id = {
                str(sid): float(value)
                for sid, value in signal_logger.query_per_sample_at_step(
                    resolved, sample_ids, int(request.model_age), exp_hash)
            }
        except Exception:
            logger.debug("GetStepSamples: could not fetch per-sample values for %s",
                         metric_name, exc_info=True)
        sample_values = [values_by_id.get(sid, float("nan")) for sid in sample_ids]

        return pb2.StepSamplesResponse(
            success=True,
            message=f"{len(sample_ids)} of {total} sample(s)",
            sample_ids=sample_ids,
            total_available=total,
            sample_values=sample_values,
        )

    def _get_latest_logger_data_impl(self, request, context):
        self._ctx.ensure_components()
        components = self._ctx.components
        signal_logger = components.get("signal_logger")
        if signal_logger == None:
            return pb2.GetLatestLoggerDataResponse(points=[])

        # Drop the request early if the client already disconnected
        if context and not context.is_active():
            logger.debug("GetLatestLoggerData: client cancelled before processing")
            return pb2.GetLatestLoggerDataResponse(points=[])

        points = []

        # Handle break_by_slices mode
        if request.break_by_slices:
            tags = list(request.tags) if request.tags else []
            graph_name = request.graph_name if hasattr(request, 'graph_name') and request.graph_name else None

            # Get sample IDs that match the given tags
            sample_ids = set()
            if tags:
                # Get dataframe manager to query samples by tags
                df_manager = components.get("df_manager")
                if df_manager:
                    df = df_manager.get_df_view()
                    # Filter by tags: samples should have ALL specified tags
                    mask = None
                    for tag in tags:
                        tag_col = f"{SampleStatsEx.TAG.value}:{tag}"
                        if tag_col in df.columns:
                            if mask is None:
                                mask = df[tag_col] == True
                            else:
                                mask = mask & (df[tag_col] == True)

                    if mask is not None:
                        filtered_df = df[mask]
                        # Normalize to strings because logger sample_id is serialized as text.
                        if isinstance(filtered_df.index, pd.MultiIndex):
                            sample_ids = {str(sid) for sid in filtered_df.index.get_level_values(SampleStatsEx.SAMPLE_ID.value).tolist()}
                        else:
                            sample_ids = {str(sid) for sid in filtered_df.index.tolist()}

            if not graph_name or not sample_ids:
                return pb2.GetLatestLoggerDataResponse(points=[])

            # Query only this signal's compact arrays instead of inflating the whole
            # per-sample history into dicts (which OOMs on large signals). Eval/audit
            # per-sample data lives under eval-marker hashes, so derive audit_mode.
            now = int(time.time())
            eval_hashes = set(signal_logger.get_evaluation_marker_hashes())

            # AGGREGATE: numpy-vectorized mean per (exp_hash, step) over matching samples.
            # aggregate_per_sample_by_step uses np.unique + np.bincount — ~100× faster
            # than a Python loop for large sample counts. Scoped to the requested
            # hashes (usually just the one curve break-by-slices was asked for) so
            # this doesn't aggregate every run in the table when one run's worth is
            # all the client wants.
            exp_hashes = list(request.experiment_hashes) or None
            per_hash = signal_logger.aggregate_per_sample_by_step(
                graph_name, sample_ids=sample_ids, exp_hashes=exp_hashes
            )
            # Normalise None keys that come from experiments with no hash
            per_hash = {(h if h is not None else "N.A."): v for h, v in per_hash.items()}

            # Still cap each returned curve's length (a run can have 10k+ steps);
            # WL_MAX_POINTS_PER_SAMPLE bounds points per returned curve (endpoints kept).
            max_points = _max_points_per_sample()
            for exp_hash, series in per_hash.items():
                series.sort(key=lambda sv: sv[0]) # order by step (model age)
                series = _downsample_uniform(series, max_points)
                audit = exp_hash in eval_hashes
                for step, mean_val in series:
                    points.append(
                        pb2.LoggerDataPoint(
                            metric_name=graph_name,
                            model_age=step,
                            metric_value=mean_val,
                            experiment_hash=exp_hash,
                            timestamp=now,
                            sample_id="", # aggregated mean curve — not a single sample
                            audit_mode=audit,
                        )
                    )

            return pb2.GetLatestLoggerDataResponse(points=points)

        # Original behavior for non-break_by_slices mode
        if request.request_full_history:
            # NOTE: "full history" is a misnomer kept for wire compatibility --
            # the history is NEVER read in full. It is reduced to max_points per
            # curve inside DuckDB (see LoggerQueue.get_signal_history_downsampled),
            # optionally scoped to the visible step range and to the signals the
            # client actually has on screen. A hundred-million-row table must
            # never become a hundred million Python dicts here.
            max_points = request.max_points or 1000
            metric_names = list(request.metric_names) or None
            exp_hashes = list(request.experiment_hashes) or None
            x_min = request.x_min if request.has_x_range else None
            x_max = request.x_max if request.has_x_range else None

            # Cancellation guard before the potentially heavy history fetch
            if context and not context.is_active():
                logger.debug("GetLatestLoggerData: client cancelled before get_signal_history")
                return pb2.GetLatestLoggerDataResponse(points=[])

            # Per-curve shape is cheap (one grouped aggregate) and lets the
            # client show true extents/counts behind a decimated curve.
            curve_index = signal_logger.get_signal_curve_index(
                metric_names=metric_names, exp_hashes=exp_hashes)
            curves = [
                pb2.SignalCurveIndex(
                    metric_name=m, experiment_hash=h,
                    first_step=int(info["first_step"]),
                    last_step=int(info["last_step"]),
                    point_count=int(info["count"]),
                    value_min=info["value_min"],
                    value_max=info["value_max"],
                )
                for m, per_hash in curve_index.items()
                for h, info in per_hash.items()
            ]
            if request.index_only:
                return pb2.GetLatestLoggerDataResponse(
                    points=[], curves=curves, applied_max_points=max_points)

            _th = time.monotonic()
            history = signal_logger.get_signal_history_downsampled(
                max_points=max_points, metric_names=metric_names,
                exp_hashes=exp_hashes, x_min=x_min, x_max=x_max)
            _th_ms = (time.monotonic() - _th) * 1000
            if _th_ms > 500:
                logger.warning(
                    "get_signal_history_downsampled(max_points=%s, range=%s) took "
                    "%.1fms (slow — possible lock contention)",
                    max_points, (x_min, x_max), _th_ms)
            else:
                logger.debug("get_signal_history_downsampled() took %.1fms", _th_ms)

            # Normalize history to grouped list format:
            # - Legacy: List[signal_entry]
            # - Current: Dict[metric_name][experiment_hash][step] -> List[signal_entry]
            signal_groups = {}
            if isinstance(history, dict):
                for metric_name, experiments in history.items():
                    if metric_name not in signal_groups:
                        signal_groups[metric_name] = []
                    if not isinstance(experiments, dict):
                        continue
                    for _, steps in experiments.items():
                        if not isinstance(steps, dict):
                            continue
                        for _, entries in steps.items():
                            if isinstance(entries, list):
                                signal_groups[metric_name].extend(
                                    [entry for entry in entries if isinstance(entry, dict)]
                                )
                            elif isinstance(entries, dict):
                                signal_groups[metric_name].append(entries)
            elif isinstance(history, list):
                for s in history:
                    if not isinstance(s, dict):
                        continue
                    metric_name = s.get("metric_name", "")
                    if metric_name not in signal_groups:
                        signal_groups[metric_name] = []
                    signal_groups[metric_name].append(s)

            # No second downsample here. DuckDB already reduced to max_points
            # PER CURVE; re-reducing this flattened per-metric list would cap
            # all experiment hashes *together* — with 512 runs on one signal
            # that left each curve roughly max_points/512 points, which is what
            # made a many-run dashboard unreadable.
            for metric_name, signal_history in signal_groups.items():
                signal_history.sort(key=lambda item: (item.get("experiment_hash", ""),
                                                      item.get("model_age", 0)))
                for s in signal_history:
                    points.append(_logger_point_pb(metric_name, s))

            return pb2.GetLatestLoggerDataResponse(
                points=points, curves=curves, applied_max_points=max_points)
        else:
            # Return only queue (new data since last poll)
            if context and not context.is_active():
                logger.debug("GetLatestLoggerData: client cancelled before get_and_clear_queue")
                return pb2.GetLatestLoggerDataResponse(points=[])
            _tq = time.monotonic()
            queue_data = signal_logger.get_and_clear_queue()
            _tq_ms = (time.monotonic() - _tq) * 1000
            if _tq_ms > 200:
                logger.warning("get_and_clear_queue() took %.1fms (slow — possible lock contention)", _tq_ms)
            for s in queue_data:
                points.append(_logger_point_pb(s.get("metric_name", ""), s))

        return pb2.GetLatestLoggerDataResponse(points=points)

    def RestoreCheckpoint(self, request, context):
        """
        Restore a checkpoint from a given experiment hash.
        - Pauses training if not already paused
        - Calls checkpoint manager to load the state
        - Returns success flag and message
        """
        try:
            raw_experiment_hash = request.experiment_hash
            experiment_hash = raw_experiment_hash
            target_step = None
            load_weights_only = False

            if "@@weights_step=" in raw_experiment_hash:
                base_hash, payload = raw_experiment_hash.split("@@weights_step=", 1)
                experiment_hash = base_hash
                try:
                    target_step = int(payload.strip())
                    load_weights_only = True
                except Exception:
                    target_step = None
                    load_weights_only = False

            logger.info(
                f"Restoring checkpoint from hash: {experiment_hash}"
                + (f" (weights-only, target_step={target_step})" if load_weights_only and target_step is not None else "")
            )

            self._ctx.ensure_components()
            components = self._ctx.components

            # Pause training if it's currently running
            trainer = components.get("trainer")
            hp = components.get("hyperparams")
            if trainer:
                logger.info("Pausing training before restore...")
                trainer.pause()
                if hp is not None:
                    hp["is_training"] = False

            # Get checkpoint manager and load state
            checkpoint_manager = components.get("checkpoint_manager")
            if checkpoint_manager == None:
                checkpoint_manager = self._get_checkpoint_manager()
                if checkpoint_manager == None:
                    return pb2.RestoreCheckpointResponse(
                        success=False,
                        message="Checkpoint manager not initialized"
                    )

            # Load checkpoint by hash. Pausing only stops the NEXT step: the one
            # in flight still needs its weights for the backward pass ("modified
            # by an inplace operation", which ended the training script).
            if not try_acquire_rlock():
                return pb2.RestoreCheckpointResponse(
                    success=False,
                    message=(f"The training or evaluation step in progress did not finish within "
                             f"{_GRPC_LOCK_TIMEOUT_S:.0f}s; training is paused, try again")
                )
            try:
                if load_weights_only and target_step is not None:
                    success = checkpoint_manager.load_state(
                        experiment_hash,
                        load_model=True,
                        load_weights=True,
                        load_config=True,
                        load_data=True,
                        load_logger=False, # Don't load logger for weights-only restore to avoid overwriting signals,
                        target_step=target_step,
                    )
                else:
                    # The run's hyperparameters too: left as they were, resuming
                    # trained the restored weights with the previously loaded run's
                    # settings, and so logged under that run's hash.
                    success = checkpoint_manager.load_state(
                        experiment_hash,
                        load_config=True,
                        load_logger=False,  # don't overwrite the signals already in memory
                    )
            finally:
                weightslab_rlock.release()

            # What the run or this session did not wrap (left alone), or why it failed
            describe = getattr(checkpoint_manager, "describe_last_load", None)
            details = describe() if callable(describe) else ""
            details = details if isinstance(details, str) else ""
            report = getattr(checkpoint_manager, "last_load_report", None)
            weights_loaded = "weights" in report["loaded"] if isinstance(report, dict) else True

            # What the run or this session did not wrap (left alone), or why it failed
            describe = getattr(checkpoint_manager, "describe_last_load", None)
            details = describe() if callable(describe) else ""
            details = details if isinstance(details, str) else ""
            report = getattr(checkpoint_manager, "last_load_report", None)
            weights_loaded = "weights" in report["loaded"] if isinstance(report, dict) else True

            # Reply
            if success:
                logger.info(f"Successfully restored checkpoint: {experiment_hash}")
                # A restore can change any per-sample column (tags, discards and, for
                # a sibling root's run in multi-root mode, all of its stats): rebuild
                # the grid view now; the partial refresh only syncs a few columns.
                data_service = getattr(self, "data_service", None)
                if data_service is not None:
                    try:
                        data_service._slowUpdateInternals(force=True)
                    except Exception as e:
                        logger.debug(f"Grid view refresh after restore failed: {e}")
                self._log_audit(
                    "checkpoint_restore",
                    "success",
                    {
                        "checkpoint_id": experiment_hash,
                        "checkpoint_step": target_step,
                        "weights_only": load_weights_only,
                    },
                )
                return pb2.RestoreCheckpointResponse(
                    success=True,
                    message=(
                        f"Weights restored from checkpoint {experiment_hash}"
                        if load_weights_only and target_step is not None and weights_loaded
                        else f"Checkpoint {experiment_hash} restored successfully"
                    ) + (f": {details}" if details else "")
                )
            else:
                message = f"Failed to restore checkpoint {experiment_hash}" + (f": {details}" if details else "")
                logger.warning(message)
                self._log_audit(
                    "checkpoint_restore",
                    "failed",
                    {"checkpoint_id": experiment_hash},
                    error=message,
                )
                return pb2.RestoreCheckpointResponse(success=False, message=message)
        except Exception as e:
            logger.error(f"Error during checkpoint restore: {str(e)}")
            self._log_audit(
                "checkpoint_restore",
                "failed",
                {"checkpoint_id": experiment_hash},
                error=str(e),
            )
            return pb2.RestoreCheckpointResponse(
                success=False,
                message=f"Error: {str(e)}"
            )

    def _get_checkpoint_manager(self):
        self._ctx.ensure_components()
        checkpoint_manager = self._ctx.components.get("checkpoint_manager")
        if checkpoint_manager is None:
            checkpoint_manager = ledgers.get_checkpoint_manager()
        if checkpoint_manager == None:  # noqa: E711 -- also an empty ledger Proxy
            # Nothing wrapped so far brings one; the runs of a script that wraps
            # data only are in the data's own directory.
            pause_controller.create_manager_for_data_only(existing_only=True)
            checkpoint_manager = ledgers.get_checkpoint_manager()
        return None if checkpoint_manager == None else checkpoint_manager  # noqa: E711

    def ListExperimentRuns(self, request, context):
        """List every run (experiment hash) recorded under this root_log_dir,
        each with its stable, renamable experiment_name and notes."""
        try:
            checkpoint_manager = self._get_checkpoint_manager()
            if checkpoint_manager is None:
                return pb2.ListExperimentRunsResponse(runs=[])

            runs = [
                pb2.ExperimentRunInfo(
                    experiment_hash=run.get('hash', ''),
                    experiment_name=run.get('experiment_name', '') or '',
                    notes=run.get('notes', '') or '',
                    created=run.get('created', '') or '',
                    last_used=run.get('last_used', '') or '',
                    latest_weight_step=(
                        run.get('latest_weight_step')
                        if run.get('latest_weight_step') is not None
                        else -1
                    ),
                    is_current=bool(run.get('is_current', False)),
                    merged_segments=self._merged_segments_pb(checkpoint_manager, run),
                )
                for run in checkpoint_manager.list_runs()
            ]
            return pb2.ListExperimentRunsResponse(runs=runs)
        except Exception as e:
            logger.error(f"Error listing experiment runs: {str(e)}")
            return pb2.ListExperimentRunsResponse(runs=[])

    def RenameExperimentRun(self, request, context):
        """Rename a run's experiment_name (manifest-only; never changes its hash)."""
        try:
            checkpoint_manager = self._get_checkpoint_manager()
            if checkpoint_manager is None:
                return pb2.RenameExperimentRunResponse(
                    success=False, message="Checkpoint manager not initialized"
                )

            success = checkpoint_manager.rename_run(request.experiment_hash, request.new_name)
            self._log_audit(
                "experiment_rename",
                "success" if success else "failed",
                {"experiment_hash": request.experiment_hash, "new_name": request.new_name},
            )
            return pb2.RenameExperimentRunResponse(
                success=success,
                message=(
                    f"Renamed {request.experiment_hash} to '{request.new_name}'"
                    if success
                    else f"Failed to rename {request.experiment_hash}"
                ),
            )
        except Exception as e:
            logger.error(f"Error renaming experiment run: {str(e)}")
            return pb2.RenameExperimentRunResponse(success=False, message=f"Error: {str(e)}")

    def SetExperimentRunNotes(self, request, context):
        """Attach/replace a free-text note for a run (manifest-only)."""
        try:
            checkpoint_manager = self._get_checkpoint_manager()
            if checkpoint_manager is None:
                return pb2.SetExperimentRunNotesResponse(
                    success=False, message="Checkpoint manager not initialized"
                )

            success = checkpoint_manager.set_run_notes(request.experiment_hash, request.notes)
            return pb2.SetExperimentRunNotesResponse(
                success=success,
                message=(
                    "Notes saved"
                    if success
                    else f"Failed to save notes for {request.experiment_hash}"
                ),
            )
        except Exception as e:
            logger.error(f"Error setting experiment run notes: {str(e)}")
            return pb2.SetExperimentRunNotesResponse(success=False, message=f"Error: {str(e)}")

    @staticmethod
    def _merged_segments_pb(checkpoint_manager, run: dict) -> list:
        """A merged run's original runs, oldest first (empty for any other run)."""
        if not run.get('merged_from'):
            return []
        names = {m.get('hash'): m.get('experiment_name', '') for m in run.get('merged_from') or []}
        names[run.get('hash', '')] = run.get('experiment_name', '') or ''
        try:
            segments = checkpoint_manager.run_merge_segments(run.get('hash', ''), run)
        except Exception as e:
            logger.debug(f"Could not read merge segments of {run.get('hash')}: {e}")
            return []
        return [
            pb2.MergedRunSegment(
                experiment_hash=h, experiment_name=names.get(h, '') or '',
                first_step=int(lo), last_step=int(hi),
            )
            for h, lo, hi in segments
        ]

    def MergeExperimentRuns(self, request, context):
        """Merge two or more runs that share no step into one; the latest run keeps its hash."""
        hashes = [h for h in request.experiment_hashes if h]
        try:
            checkpoint_manager = self._get_checkpoint_manager()
            if checkpoint_manager is None:
                return pb2.MergeExperimentRunsResponse(
                    success=False, message="Checkpoint manager not initialized")
            if len(hashes) < 2:
                return pb2.MergeExperimentRunsResponse(
                    success=False, message=f"Pick at least two runs to merge (got {len(hashes)}).")

            result = checkpoint_manager.merge_runs(hashes)
            self._log_audit(
                "experiment_merge",
                "success" if result.get('success') else "failed",
                {"experiment_hashes": hashes, "merged_hash": result.get('merged_hash', '')},
                error=None if result.get('success') else result.get('message'),
            )
            return pb2.MergeExperimentRunsResponse(
                success=bool(result.get('success')),
                message=result.get('message', ''),
                merged_hash=result.get('merged_hash', '') or '',
                absorbed_hashes=list(result.get('absorbed_hashes') or []),
                gaps=[pb2.RunStepGap(after_step=int(a), before_step=int(b))
                      for a, b in result.get('gaps') or []],
            )
        except Exception as e:
            logger.error(f"Error merging experiment runs {hashes}: {e}")
            return pb2.MergeExperimentRunsResponse(success=False, message=f"Error: {e}")

    def SplitExperimentRun(self, request, context):
        """Give back the runs a merged run is made of."""
        try:
            checkpoint_manager = self._get_checkpoint_manager()
            if checkpoint_manager is None:
                return pb2.SplitExperimentRunResponse(
                    success=False, message="Checkpoint manager not initialized")

            result = checkpoint_manager.split_run(request.experiment_hash)
            self._log_audit(
                "experiment_split",
                "success" if result.get('success') else "failed",
                {"experiment_hash": request.experiment_hash,
                 "restored_hashes": list(result.get('restored_hashes') or [])},
                error=None if result.get('success') else result.get('message'),
            )
            return pb2.SplitExperimentRunResponse(
                success=bool(result.get('success')),
                message=result.get('message', ''),
                restored_hashes=list(result.get('restored_hashes') or []),
            )
        except Exception as e:
            logger.error(f"Error splitting experiment run {request.experiment_hash}: {e}")
            return pb2.SplitExperimentRunResponse(success=False, message=f"Error: {e}")

    # -------------------------------------------------------------------------
    # Evaluation mode RPC handlers
    # -------------------------------------------------------------------------
    def TriggerEvaluation(self, request, context):
        """Trigger an evaluation pass on the requested split.

        This stores the evaluation request in the global eval_controller.
        The actual pass runs in the training thread via ``run_pending_evaluation()``.
        """
        split_name = request.split_name or ""
        tags = list(request.tags) if request.tags else []
        use_full_set = bool(request.use_full_set)

        if not split_name:
            self._log_audit(
                "evaluation_start",
                "failed",
                error="split_name is required",
            )
            return pb2.TriggerEvaluationResponse(
                success=False,
                message="split_name is required",
            )

        accepted = eval_controller.request_evaluation(
            split_name=split_name,
            tags=tags,
            use_full_set=use_full_set,
        )

        if accepted:
            self._kick_eval_worker()
            logger.info(
                "[ExperimentService] TriggerEvaluation accepted: split=%s tags=%s full=%s",
                split_name, tags, use_full_set,
            )
            self._log_audit(
                "evaluation_start",
                "success",
                {
                    "eval_mode": split_name,
                    "tags": tags,
                    "use_full_set": use_full_set,
                },
            )
            return pb2.TriggerEvaluationResponse(
                success=True,
                message=f"Evaluation on '{split_name}' requested",
            )
        else:
            self._log_audit(
                "evaluation_start",
                "failed",
                error="Evaluation already in progress",
            )
            return pb2.TriggerEvaluationResponse(
                success=False,
                message="Evaluation already in progress",
            )

    def GetEvaluationStatus(self, request, context):
        """Return the current state of the evaluation controller."""
        status = eval_controller.get_status()
        progress = status.get("progress", {})
        return pb2.GetEvaluationStatusResponse(
            status=status.get("status", "idle"),
            current=int(progress.get("current", 0)),
            total=int(progress.get("total", 0)),
            message=str(progress.get("message", "")),
            error=str(status.get("error", "")),
            split_name=str(status.get("split_name", "")),
        )

    def CancelEvaluation(self, request, context):
        """Cancel a pending or running evaluation."""
        reason = str(request.reason or "Canceled by user")
        accepted = eval_controller.request_cancel(reason=reason)

        if accepted:
            logger.info("[ExperimentService] CancelEvaluation accepted: %s", reason)
            return pb2.CancelEvaluationResponse(
                success=True,
                message=f"Evaluation canceled: {reason}",
            )
        else:
            logger.info("[ExperimentService] CancelEvaluation rejected: no active evaluation")
            return pb2.CancelEvaluationResponse(
                success=False,
                message="No active evaluation to cancel",
            )

    def _get_live_hyper_parameter_descs(self, components):
        hyper_parameter_descs = list(get_hyper_parameters_pb(self._ctx.hyper_parameters))

        trainer = components.get("trainer") if components else None
        if trainer is None or not hasattr(trainer, "is_paused"):
            return hyper_parameter_descs

        # Trick for is training - tmp solution TODO(GP) Fix it
        is_training = not trainer.is_paused()

        hp_name = self._ctx.exp_name or resolve_hp_name()
        if hp_name:
            try:
                hp = get_hyperparams(hp_name)
                current_is_training = bool(hp.get("is_training", False)) if hasattr(hp, "get") else None
                if current_is_training is not None and current_is_training != is_training:
                    set_hyperparam(name=hp_name, key_path="is_training", value=is_training)
            except Exception:
                logger.debug("Failed to resync ledger is_training for %s", hp_name, exc_info=True)

        for desc in hyper_parameter_descs:
            if desc.name == "is_training" or desc.label in {"is_training", "Is Training"}:
                desc.type = "number"
                desc.numerical_value = 1.0 if is_training else 0.0
                desc.ClearField("string_value")
                return hyper_parameter_descs

        hyper_parameter_descs.append(
            pb2.HyperParameterDesc(
                label="Is Training",
                name="is_training",
                type="number",
                numerical_value=1.0 if is_training else 0.0,
            )
        )
        return hyper_parameter_descs

    def _handle_save_checkpoint(self, save_op, components, context):
        """Pause training and force-dump the current model weights.

        Implements the manual "Save weights" button. Training is paused *first*
        (so the weights are captured at a consistent point, between training
        steps) and only then are the latest weights written to a checkpoint —
        optionally with the optimizer state and/or a fresh architecture dump,
        per the ``SaveCheckpointOperation`` flags.

        If no model is registered there is nothing to dump: we return a clear
        failure *without* disrupting the run (training is left untouched).

        Returns a ``pb2.CommandResponse``.
        """
        save_optimizer = bool(getattr(save_op, "save_optimizer", False))
        save_architecture = bool(getattr(save_op, "save_architecture", False))
        audit_details = {
            "save_optimizer": save_optimizer,
            "save_architecture": save_architecture,
        }

        # 1) Resolve the model first. Without a registered model there is nothing
        # to dump — fail early so we don't needlessly pause a running experiment.
        model = components.get("model") if components else None
        if model is None:
            model = ledgers.get_model()
        if model == None:  # noqa: E711 -- also an empty ledger Proxy
            msg = (
                "No model registered — nothing to dump. Register one with "
                "watch_or_edit(model, flag='model')."
            )
            logger.warning("[SaveCheckpoint] %s", msg)
            self._log_audit("checkpoint_save", "failed", audit_details, error=msg)
            return pb2.CommandResponse(success=False, message=msg)

        # 2) Resolve the checkpoint manager (component cache, then ledger fallback).
        checkpoint_manager = components.get("checkpoint_manager") if components else None
        if checkpoint_manager is None:
            checkpoint_manager = ledgers.get_checkpoint_manager()
        if checkpoint_manager is None:
            msg = "Checkpoint manager not initialized"
            logger.warning("[SaveCheckpoint] %s", msg)
            self._log_audit("checkpoint_save", "failed", audit_details, error=msg)
            return pb2.CommandResponse(success=False, message=msg)

        # 3) Pause training before dumping. Acquire the global lock so any
        # in-flight training step has finished; clearing is_training keeps the
        # loop parked at its next pause point, so the subsequent save reads a
        # consistent model state.
        if not try_acquire_rlock():
            logger.error(
                "[SaveCheckpoint] weightslab_rlock timed out after %.0fs",
                _GRPC_LOCK_TIMEOUT_S,
            )
            if context is not None:
                context.abort(
                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                    f"Training lock not acquired within {_GRPC_LOCK_TIMEOUT_S:.0f}s",
                )
            return pb2.CommandResponse(success=False, message="Lock timeout")
        try:
            trainer = components.get("trainer") if components else None
            if trainer is not None:
                logger.info("[SaveCheckpoint] Pausing training before weights dump...")
                trainer.pause()
            hp = components.get("hyperparams") if components else None
            if hp is not None:
                try:
                    hp["is_training"] = False
                except Exception:
                    logger.debug("[SaveCheckpoint] Could not set is_training=False", exc_info=True)
        finally:
            weightslab_rlock.release()

        # 4) Ensure an experiment hash exists so save_model_checkpoint has a
        # target directory (a brand-new experiment may not have one yet).
        try:
            if getattr(checkpoint_manager, "current_exp_hash", None) is None:
                if hasattr(checkpoint_manager, "get_current_experiment_hash"):
                    checkpoint_manager.get_current_experiment_hash()
                if (
                    getattr(checkpoint_manager, "current_exp_hash", None) is None
                    and hasattr(checkpoint_manager, "update_experiment_hash")
                ):
                    checkpoint_manager.update_experiment_hash(first_time=True)
        except Exception:
            logger.debug("[SaveCheckpoint] Could not ensure experiment hash", exc_info=True)

        # 5) Dump the weights (force_dump_pending flushes any pending changes).
        try:
            checkpoint_path = checkpoint_manager.save_model_checkpoint(
                model=model,
                save_optimizer=save_optimizer,
                force_dump_pending=True,
            )
        except Exception as e:
            msg = f"Failed to save model weights: {e}"
            logger.error("[SaveCheckpoint] %s", msg)
            self._log_audit("checkpoint_save", "failed", audit_details, error=str(e))
            return pb2.CommandResponse(success=False, message=msg)

        if checkpoint_path is None:
            msg = "Failed to save model weights (no checkpoint produced)."
            logger.warning("[SaveCheckpoint] %s", msg)
            self._log_audit("checkpoint_save", "failed", audit_details, error=msg)
            return pb2.CommandResponse(success=False, message=msg)

        # 6) Optionally dump the architecture as well.
        arch_saved = False
        if save_architecture:
            try:
                arch_path = checkpoint_manager.save_model_architecture(model)
                arch_saved = arch_path is not None
            except Exception:
                logger.warning("[SaveCheckpoint] Could not save model architecture", exc_info=True)

        saved = ["weights"]
        if save_optimizer:
            saved.append("optimizer")
        if arch_saved:
            saved.append("architecture")
        msg = f"Saved {', '.join(saved)} (training paused)."
        logger.info("[SaveCheckpoint] %s -> %s", msg, checkpoint_path)
        audit_details["path"] = str(checkpoint_path)
        audit_details["architecture_saved"] = arch_saved
        self._log_audit("checkpoint_save", "success", audit_details)
        return pb2.CommandResponse(success=True, message=msg)

    def _handle_restart_instance(self):
        self._log_audit("restart_instance", "success", {})
        logger.warning(
            "[ExperimentCommand] Restart requested via UI; exiting process so the "
            "container's restart policy brings it back up and reloads the last checkpoint."
        )

        def _delayed_exit():
            # Give the gRPC response a moment to flush to the client before the
            # process dies.
            time.sleep(0.5)
            os._exit(0)

        threading.Thread(target=_delayed_exit, daemon=True).start()
        return pb2.CommandResponse(success=True, message="Restart requested. The instance will restart shortly.")

    # Training & hyperparameter commands
    # -------------------------------------------------------------------------
    def ExperimentCommand(self, request, context):
        if request.HasField("restart_operation"):
            return self._handle_restart_instance()

        self._ctx.ensure_components()
        components = self._ctx.components

        # Write requests
        if request.HasField("save_checkpoint_operation"):
            return self._handle_save_checkpoint(
                request.save_checkpoint_operation, components, context
            )

        if request.HasField("plot_note_operation"):
            note_op = request.plot_note_operation
            metric_name = str(note_op.metric_name or "")
            experiment_hash = str(note_op.experiment_hash or "")
            note_text = str(note_op.note or "")

            # Get Current Model Age
            try:
                model_age = int(note_op.model_age)
            except Exception:
                model_age = 0

            if not metric_name or not experiment_hash:
                return pb2.CommandResponse(success=False, message="metric_name and experiment_hash are required for plot notes")

            signal_logger = components.get("signal_logger") if isinstance(components, dict) else None
            if signal_logger is None:
                signal_logger = ledgers.get_logger()
            if signal_logger is None or not hasattr(signal_logger, "set_point_note"):
                return pb2.CommandResponse(success=False, message="Signal logger unavailable for plot notes")

            updated = bool(signal_logger.set_point_note(metric_name, experiment_hash, model_age, note_text))
            if not updated:
                return pb2.CommandResponse(
                    success=False,
                    message=f"Signal point not found for note update: {metric_name}@{experiment_hash}:{model_age}",
                )

            checkpoint_manager = components.get("checkpoint_manager") if isinstance(components, dict) else None
            if checkpoint_manager is None:
                try:
                    checkpoint_manager = ledgers.get_checkpoint_manager()
                except Exception:
                    checkpoint_manager = None
            if checkpoint_manager is not None and hasattr(checkpoint_manager, "flush_logger_to_disk"):
                try:
                    checkpoint_manager.flush_logger_to_disk()
                except Exception:
                    logger.debug("Could not persist logger history after note update", exc_info=True)

            # Log to audit trail
            self._log_audit(
                "note_write",
                "success",
                {
                    "metric_name": metric_name,
                    "model_age": model_age,
                    "note_text": note_text,
                    "note_action": "saved" if note_text.strip() else "cleared",
                },
            )

            return pb2.CommandResponse(
                success=True,
                message=(
                    f"Saved note for {metric_name} @ step {model_age}"
                    if note_text.strip()
                    else f"Cleared note for {metric_name} @ step {model_age}"
                ),
            )

        if request.HasField("save_checkpoint_operation"):
            op = request.save_checkpoint_operation

            checkpoint_manager = components.get("checkpoint_manager") if isinstance(components, dict) else None
            if checkpoint_manager is None:
                try:
                    checkpoint_manager = ledgers.get_checkpoint_manager()
                except Exception:
                    checkpoint_manager = None
            if checkpoint_manager is None:
                return pb2.CommandResponse(success=False, message="Checkpoint manager not initialized")

            # Resolve the live model. The ledger may hand back a proxy, so unwrap it
            # the same way checkpoint_manager._save_changes does before dumping.
            model = components.get("model") if isinstance(components, dict) else None
            if model is None:
                try:
                    model = ledgers.get_model()
                except Exception:
                    model = None
            if model is not None and callable(getattr(model, "get", None)):
                try:
                    inner = model.get()
                    if inner is not None:
                        model = inner
                except Exception:
                    pass
            if model is None:
                return pb2.CommandResponse(success=False, message="No model available to checkpoint")

            if getattr(checkpoint_manager, "current_exp_hash", None) is None:
                return pb2.CommandResponse(
                    success=False,
                    message="No experiment hash set yet; run at least one training step before saving.",
                )

            # Snapshot model state under the training lock so we never persist a
            # half-applied optimizer step (mirrors the load-checkpoint hygiene).
            if not try_acquire_rlock():
                logger.error(
                    "[ExperimentCommand] save_checkpoint: weightslab_rlock timed out after %.0fs",
                    _GRPC_LOCK_TIMEOUT_S,
                )
                return pb2.CommandResponse(
                    success=False,
                    message=f"Training busy: lock not acquired within {_GRPC_LOCK_TIMEOUT_S:.0f}s. Try again.",
                )

            ckpt_path = None
            try:
                # save_model_architecture is a no-op when the .pkl already exists,
                # so delete it first when a forced architecture re-dump is requested.
                if op.save_architecture:
                    try:
                        h = checkpoint_manager.current_exp_hash[8:-8]
                        arch_file = checkpoint_manager.models_dir / h / f"{h}_architecture.pkl"
                        if arch_file.exists():
                            arch_file.unlink()
                    except Exception as e:
                        logger.warning(f"Could not remove existing architecture file for forced re-dump: {e}")
                    checkpoint_manager.save_model_architecture(model)

                ckpt_path = checkpoint_manager.save_model_checkpoint(
                    model=model,
                    save_optimizer=bool(op.save_optimizer),
                    save_model_checkpoint=True,
                    force_dump_pending=True,
                )
            except Exception as e:
                logger.error(f"Error during manual checkpoint save: {e}")
                self._log_audit(
                    "checkpoint_save",
                    "failed",
                    {"save_architecture": bool(op.save_architecture), "save_optimizer": bool(op.save_optimizer)},
                    error=str(e),
                )
                return pb2.CommandResponse(success=False, message=f"Failed to save checkpoint: {e}")
            finally:
                weightslab_rlock.release()

            self._log_audit(
                "checkpoint_save",
                "success" if ckpt_path is not None else "failed",
                {
                    "experiment_hash": checkpoint_manager.current_exp_hash,
                    "save_architecture": bool(op.save_architecture),
                    "save_optimizer": bool(op.save_optimizer),
                    "checkpoint_file": str(ckpt_path) if ckpt_path else None,
                },
            )
            return pb2.CommandResponse(
                success=ckpt_path is not None,
                message=(
                    f"Saved model weights{' and architecture' if op.save_architecture else ''} for {checkpoint_manager.current_exp_hash}"
                    if ckpt_path is not None
                    else "Checkpoint save produced no weights file (weight dumping may be disabled in config)."
                ),
            )

        if request.HasField("hyper_parameter_change"):
            hyper_parameters = request.hyper_parameter_change.hyper_parameters

            # Get Hyper parameter context
            hp_name = None
            if self._ctx.exp_name:
                hp_name = self._ctx.exp_name
            else:
                hp_name = resolve_hp_name()
            if hp_name is None:
                hps = list_hyperparams()
                detailed_msg = f"Cannot find an active hyperparameter set (LEDGER_HPS={hps}, CTX_EXP={self._ctx.exp_name})"
                logger.error(detailed_msg)
                return pb2.CommandResponse(success=False, message=detailed_msg)

            # Pause the experiment for HP chanage
            trainer = components.get("trainer")
            if trainer:
                trainer.pause()
                set_hyperparam(name=hp_name, key_path="is_training", value=False)
            logger.info("[WeightsLab] UI Command: HP changed, experiment paused!")

            # Update HP
            try:
                hp_now = None
                hp_changes = {}
                if hyper_parameters.HasField("training_steps_to_do"):
                    hp_changes["training_steps_to_do"] = hyper_parameters.training_steps_to_do
                    set_hyperparam(
                        name=hp_name,
                        key_path="training_steps_to_do",
                        value=hyper_parameters.training_steps_to_do
                    )
                # TODO (GP): Disabled with modelling for now.
                # if hyper_parameters.HasField("learning_rate"):
                # hp_changes["learning_rate"] = hyper_parameters.learning_rate
                # set_hyperparam(
                # name=hp_name,
                # key_path="optimizer.lr",
                # value=hyper_parameters.learning_rate
                # )
                if hyper_parameters.HasField("batch_size"):
                    hp_changes["batch_size"] = hyper_parameters.batch_size
                    set_hyperparam(
                        name=hp_name,
                        key_path="data.train_loader.batch_size",
                        value=hyper_parameters.batch_size
                    )
                if hasattr(hyper_parameters, 'val_batch_size') and hyper_parameters.HasField("val_batch_size"):
                    hp_changes["val_batch_size"] = hyper_parameters.val_batch_size
                    set_hyperparam(
                        name=hp_name,
                        key_path="data.val_loader.batch_size",
                        value=hyper_parameters.val_batch_size
                    )
                elif hasattr(hyper_parameters, 'eval_batch_size') and hyper_parameters.HasField("eval_batch_size"):
                    hp_changes["val_batch_size"] = hyper_parameters.eval_batch_size
                    set_hyperparam(
                        name=hp_name,
                        key_path="data.val_loader.batch_size",
                        value=hyper_parameters.eval_batch_size
                    )
                if hyper_parameters.HasField("test_batch_size"):
                    hp_changes["test_batch_size"] = hyper_parameters.test_batch_size
                    set_hyperparam(
                        name=hp_name,
                        key_path="data.test_loader.batch_size",
                        value=hyper_parameters.test_batch_size
                    )
                if hyper_parameters.HasField("full_eval_frequency"):
                    hp_changes["full_eval_frequency"] = hyper_parameters.full_eval_frequency
                    set_hyperparam(
                        name=hp_name,
                        key_path="eval_full_to_train_steps_ratio",
                        value=hyper_parameters.full_eval_frequency
                    )
                if hyper_parameters.HasField("checkpont_frequency"):
                    hp_changes["checkpont_frequency"] = hyper_parameters.checkpont_frequency
                    set_hyperparam(
                        name=hp_name,
                        key_path="experiment_dump_to_train_steps_ratio",
                        value=hyper_parameters.checkpont_frequency
                    )

                # Log HP changes if any
                if hp_changes:
                    self._log_audit(
                        "hp_change",
                        "success",
                        {"changed_params": hp_changes},
                    )

                # Process evaluation_mode toggle (UI button switch)
                try:
                    if hyper_parameters.HasField("evaluation_mode"):
                        incoming_eval = bool(hyper_parameters.evaluation_mode)
                        set_hyperparam(
                            name=hp_name,
                            key_path="evaluation_mode",
                            value=incoming_eval,
                        )
                        self._log_audit(
                            "mode_switch",
                            "success",
                            {
                                "from_mode": "train",
                                "to_mode": "evaluation" if incoming_eval else "train",
                                "evaluation_mode": incoming_eval,
                            },
                        )
                        if incoming_eval:
                            # Switching to eval mode implies pausing training
                            trainer = components.get("trainer")
                            if trainer:
                                trainer.pause()
                                set_hyperparam(name=hp_name, key_path="is_training", value=False)
                            logger.info("[WeightsLab] UI Command: Switch to EVALUATION Mode")
                        else:
                            logger.info("[WeightsLab] UI Command: Exit EVALUATION Mode")
                except ValueError:
                    pass

                # If evaluation_config JSON was sent, trigger evaluation immediately
                try:
                    if hyper_parameters.HasField("evaluation_config") and hyper_parameters.evaluation_config:
                        import json as _json
                        cfg = _json.loads(hyper_parameters.evaluation_config)
                        if bool(cfg.get("cancel", False)):
                            accepted = eval_controller.request_cancel(str(cfg.get("reason", "Canceled by user")))
                            if not accepted:
                                logger.info("[ExperimentService] Cancel requested but no active evaluation")
                        else:
                            raw_max_steps = cfg.get("max_steps", cfg.get("steps", None))
                            max_steps = None
                            try:
                                if raw_max_steps is not None:
                                    parsed_steps = int(raw_max_steps)
                                    if parsed_steps > 0:
                                        max_steps = parsed_steps
                            except Exception:
                                max_steps = None

                            eval_controller.request_evaluation(
                                split_name=cfg.get("split", ""),
                                tags=cfg.get("tags", []),
                                use_full_set=cfg.get("use_full_set", True),
                                max_steps=max_steps,
                            )
                            self._kick_eval_worker()
                except (ValueError, Exception) as _ec:
                    logger.debug("evaluation_config parse error: %s", _ec)

                # Process auditor_mode FIRST so mode is set before we resume
                try:
                    if hyper_parameters.HasField("auditor_mode"):
                        incoming_audit = bool(hyper_parameters.auditor_mode)

                        # Read the CURRENT stored value to detect a real change
                        hp_now = get_hyperparams(hp_name)
                        current_audit = bool(hp_now.get("auditor_mode", False)) if hp_now else False

                        if incoming_audit != current_audit:
                            # Mode actually changed — pause and announce switch
                            trainer = components.get("trainer")
                            if trainer:
                                logger.info(f"\n[WeightsLab] Pausing to switch mode...")
                                trainer.pause()
                                set_hyperparam(name=hp_name, key_path="is_training", value=False)
                            mode_label = "AUDIT" if incoming_audit else "TRAIN"
                            logger.info(f"\n[WeightsLab] UI Command: Switch to {mode_label} Mode")
                            self._log_audit(
                                "mode_switch",
                                "success",
                                {
                                    "from_mode": "audit" if current_audit else "train",
                                    "to_mode": "audit" if incoming_audit else "train",
                                    "auditor_mode": incoming_audit,
                                },
                            )

                        # Always update the stored value (harmless no-op if unchanged)
                        set_hyperparam(
                            name=hp_name,
                            key_path="auditor_mode",
                            value=incoming_audit
                        )

                except ValueError:
                    pass

                # Process is_training AFTER mode is set — so Resume fires with correct mode
                if hyper_parameters.HasField("is_training"):
                    trainer = components.get("trainer")
                    if trainer is not None:
                        desired_is_training = bool(hyper_parameters.is_training)

                        if desired_is_training and (eval_controller.is_pending() or eval_controller.is_running()):
                            logger.info("\n[WeightsLab] Resume blocked: evaluation is pending/running")
                            desired_is_training = False

                        # Set number of steps desired to run before next pause if provided, based on current model age + requested nb_steps
                        if hyper_parameters.HasField("nb_steps"):
                            m = components.get("model") # Get model
                            m_age = m.get_age() if m is not None else guard_training_context.steps_without_model
                            logger.info(f"\n[WeightsLab] UI Command: Define number of steps at {hyper_parameters.nb_steps}")
                            if hyper_parameters.nb_steps > 0:
                                set_hyperparam(
                                    name=hp_name,
                                    key_path="pause_at_step",
                                    value=m_age+hyper_parameters.nb_steps
                                )

                        # If is_training flag is set, pause or resume accordingly
                        if desired_is_training:
                            logger.info("\n[WeightsLab] UI Command: RESUME")
                            trainer.resume()
                            self._log_audit(
                                "resume",
                                "success",
                                {"trainer_state": "running"},
                            )
                        else:
                            logger.info("\n[WeightsLab] UI Command: PAUSE")
                            trainer.pause()
                            self._log_audit(
                                "pause",
                                "success",
                                {"trainer_state": "paused"},
                            )

                        # Set training state and pause/resume accordingly
                        set_hyperparam(
                            name=hp_name,
                            key_path="is_training",
                            value=desired_is_training
                        )

            except Exception as e:
                return pb2.CommandResponse(
                    success=False,
                    message=f"Failed to set hyperparameters: {e}",
                )

            if request.HasField("load_checkpoint_operation"):
                if not try_acquire_rlock():
                    logger.error("[ExperimentCommand] weightslab_rlock timed out after %.0fs", _GRPC_LOCK_TIMEOUT_S)
                    context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, f"Training lock not acquired within {_GRPC_LOCK_TIMEOUT_S:.0f}s")
                    return pb2.CommandResponse(success=False, message="Lock timeout")
                try:
                    # Pause training if it's currently running
                    trainer = components.get("trainer")
                    hp = components.get("hyperparams")
                    if trainer:
                        logger.info("Pausing training before restore...")
                        trainer.pause()
                    if hp is not None:
                        hp["is_training"] = False
                finally:
                    weightslab_rlock.release()

                checkpoint_id = request.load_checkpoint_operation.checkpoint_id
                model = components.get("model")
                if model is None:
                    return pb2.CommandResponse(
                        success=False,
                        message="No model registered to load checkpoint",
                    )
                if hasattr(model, "load"):
                    try:
                        model.load(checkpoint_id)
                    except Exception as e:
                        return pb2.CommandResponse(
                            success=False,
                            message=str(e),
                        )
                # Successful checkpoint load return
                return pb2.CommandResponse(success=True, message=f"Loaded checkpoint {checkpoint_id}")

            # Default return for other commands (e.g. hyperparameter changes)
            return pb2.CommandResponse(success=True, message="Command executed successfully")

        # Read requests
        response = pb2.CommandResponse(success=True, message="")
        if request.get_hyper_parameters:
            response.hyper_parameters_descs.extend(
                self._get_live_hyper_parameter_descs(components)
            )

        if request.get_interactive_layers:
            model = components.get("model")
            if model is not None:
                if request.HasField("get_single_layer_info_id"):
                    response.layer_representations.extend(
                        [
                            get_layer_representation(
                                model.get_layer_by_id(request.get_single_layer_info_id)
                            )
                        ]
                    )
                else:
                    response.layer_representations.extend(
                        get_layer_representations(model)
                    )

        if request.get_data_records:
            from weightslab.backend.ledgers import get_dataloaders

            # Find the loader for the requested origin dynamically
            loader_names = get_dataloaders()
            ds = None
            for loader_name in loader_names:
                loader = components.get(loader_name)
                if loader is None:
                    continue
                tracked_ds = getattr(loader, "tracked_dataset", None)
                if tracked_ds and hasattr(tracked_ds, "_dataset_split"):
                    if tracked_ds._dataset_split == request.get_data_records:
                        ds = loader
                        break

            if ds is not None:
                dataset = getattr(ds, "tracked_dataset", ds)
                response.sample_statistics.CopyFrom(
                    get_data_set_representation(
                        dataset,
                        types.SimpleNamespace(
                            **{
                                "tasks": getattr(components.get("model"), "tasks", None),
                                "task_type": getattr(
                                    components.get("model"),
                                    "task_type",
                                    getattr(dataset, "task_type", "classification"),
                                ),
                                "num_classes": getattr(
                                    components.get("model"), "num_classes", None
                                ),
                            }
                        ),
                    )
                )
                response.sample_statistics.origin = request.get_data_records

        return response
