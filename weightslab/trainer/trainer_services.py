import os
import time
import grpc
import logging
from typing import Iterable
import weightslab.proto.experiment_service_pb2_grpc as pb2_grpc

from threading import Thread
from concurrent import futures

from weightslab.trainer.trainer_tools import *
from weightslab.backend.ledgers import get_hyperparams

from weightslab.trainer.experiment_context import ExperimentContext
from weightslab.trainer.services.experiment_service import ExperimentService

# Watchdog module ? also registers WATCHDOG log level and logger.watchdog()
from weightslab.watchdog import (
    WeighlabsWatchdog,
    RpcWatchdogState,
    RpcTimingAndWatchdogInterceptor,
    GrpcServerManager,
)
from weightslab.components.global_monitoring import weightslab_rlock

# Global logger
logger = logging.getLogger(__name__)
DEFAULT_GRPC_TLS_CERT_DIR = os.path.join("~", "certs")


def _is_truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


_WEIGHTSLAB_VERSION: str | None = None


def _weightslab_version() -> str:
    """Backend weightslab package version, resolved once and cached.

    Sent to the UI (via GetLatestLoggerDataResponse) so the studio can show the
    backend version alongside the UI version in the logo tooltip.
    """
    global _WEIGHTSLAB_VERSION
    if _WEIGHTSLAB_VERSION is None:
        try:
            from weightslab import __version__ as v
            _WEIGHTSLAB_VERSION = str(v or "")
        except Exception:
            _WEIGHTSLAB_VERSION = ""
    return _WEIGHTSLAB_VERSION


def _load_auth_tokens() -> set[str]:
    """Load accepted bearer/API-key tokens from env vars."""
    raw_values: list[str] = []
    single = os.getenv("GRPC_AUTH_TOKEN")
    many = os.getenv("GRPC_AUTH_TOKENS")
    if single:
        raw_values.append(single)
    if many:
        raw_values.extend(many.split(","))
    return {v.strip() for v in raw_values if v and v.strip()}


def _mapping_get(mapping_obj, key: str, default=None):
    """Read mapping-like values from dicts or ledger Proxy objects."""
    if mapping_obj is None:
        return default
    try:
        return mapping_obj.get(key, default, proxy=False)
    except TypeError:
        try:
            return mapping_obj.get(key, default)
        except Exception:
            pass
    except Exception:
        pass
    try:
        return mapping_obj[key]
    except Exception:
        return default


def _resolve_bool_setting(config: dict | None, config_key: str, env_var_name: str, default: str) -> bool:
    """Resolve bool with config-first precedence, then env var, then default."""
    config_value = _mapping_get(config, config_key)
    if config_value is not None:
        return _is_truthy(str(config_value))
    return _is_truthy(os.getenv(env_var_name, default))


def _resolve_tls_client_auth_setting(config: dict | None, grpc_tls_enabled: bool) -> bool:
    """Resolve mTLS client-auth with config/env precedence and TLS-aware fallback.

    If not defined in config or env, it inherits grpc_tls_enabled.
    """
    config_value = _mapping_get(config, "grpc_tls_require_client_auth", None)
    if config_value is not None:
        return _is_truthy(str(config_value))

    env_value = str(os.getenv("GRPC_TLS_REQUIRE_CLIENT_AUTH", "")).strip()
    if env_value:
        return _is_truthy(env_value)

    return bool(grpc_tls_enabled)


def _resolve_grpc_tls_path(
    config: dict | None,
    config_file_key: str,
    env_var_name: str,
    default_filename: str,
) -> str:
    """Resolve a TLS file path from env vars or the default user cert dir.

    Precedence:
    1. Config file path key, e.g. grpc_tls_cert_file
    2. Specific file env var, e.g. GRPC_TLS_CERT_FILE
    3. Config directory key grpc_tls_cert_dir
    4. Shared directory env var GRPC_TLS_CERT_DIR
    5. Default directory ~/certs
    """
    config_explicit_path = str(_mapping_get(config, config_file_key, "") or "").strip()
    if config_explicit_path:
        return os.path.expanduser(config_explicit_path)

    explicit_path = str(os.getenv(env_var_name, "")).strip()
    if explicit_path:
        return os.path.expanduser(explicit_path)

    config_dir = str(_mapping_get(config, "grpc_tls_cert_dir", "") or "").strip()
    if config_dir:
        return os.path.join(os.path.expanduser(config_dir), default_filename)

    cert_dir = str(os.getenv("GRPC_TLS_CERT_DIR", DEFAULT_GRPC_TLS_CERT_DIR)).strip()
    cert_dir = os.path.expanduser(cert_dir or DEFAULT_GRPC_TLS_CERT_DIR)
    return os.path.join(cert_dir, default_filename)


def _validate_file_exists(path: str, label: str) -> None:
    if not os.path.isfile(path):
        raise RuntimeError(
            f"{label} not found at '{path}'. "
            "Generate local certificates with 'weights_studio/docker/generate-dev-certs.ps1' "
            "(PowerShell) or 'weights_studio/docker/generate-dev-certs.sh' (bash), "
            "or set GRPC_TLS_* env vars to valid paths."
        )


def _run_security_preflight(
    *,
    grpc_tls_enabled: bool,
    grpc_tls_key_file: str,
    grpc_tls_cert_file: str,
    grpc_tls_ca_file: str,
    grpc_tls_require_client_auth: bool,
    auth_tokens: set[str],
) -> None:
    """Validate security-critical configuration before spawning gRPC threads."""
    # Run the checks first, accumulating a human-readable summary so the final
    # report can be emitted as a single contiguous block (no interleaved
    # per-line timestamps), mirroring the agent's configuration banner.
    lines: list[str] = []
    warnings: list[str] = []

    # --- TLS / mTLS ---
    if not grpc_tls_enabled:
        # A common misconfiguration with severe security implications.
        warnings.append(
            "GRPC_TLS_ENABLED=0. Traffic will be unencrypted. Use only for development."
        )
        lines.append("\tTLS: DISABLED (unencrypted traffic)")
    else:
        _validate_file_exists(grpc_tls_key_file, "gRPC TLS private key (GRPC_TLS_KEY_FILE)")
        _validate_file_exists(grpc_tls_cert_file, "gRPC TLS certificate (GRPC_TLS_CERT_FILE)")
        if grpc_tls_require_client_auth:
            _validate_file_exists(grpc_tls_ca_file, "gRPC TLS CA file (GRPC_TLS_CA_FILE)")

        lines.append("\tTLS: OK with:")
        lines.append(f"\t\tmTLS={grpc_tls_require_client_auth}, ")
        lines.append(f"\t\tcert={grpc_tls_cert_file}, ")
        lines.append(f"\t\tkey={grpc_tls_key_file}, ")
        lines.append(f"\t\tca={(grpc_tls_ca_file if grpc_tls_require_client_auth else '<unused>')}")

    # --- Auth tokens ---
    if auth_tokens:
        lines.append(f"\tAuth tokens: OK ({len(auth_tokens)} token(s) loaded):")
        lines.extend(
            f"\t\t- {auth_token[:4]}***{auth_token[-4:]}" for auth_token in auth_tokens
        )
    else:
        warnings.append(
            "No GRPC_AUTH_TOKEN/GRPC_AUTH_TOKENS configured. "
            "Only transport-level trust (TLS/mTLS) will protect RPC access."
        )
        lines.append("\tAuth tokens: NONE configured")

    # Emit the whole report at once for transparency.
    logger.info(
        "" + "\n" +
        "\n# #######################################" + "\n" +
        "# #######################################" + "\n" +
        "[gRPC] Security preflight checks:" + "\n" +
        "\n".join(lines) +
        ("" if not warnings else "\n" + "\n".join(f"\t! WARNING: {w}" for w in warnings)) + "\n" +
        "# #######################################" + "\n" +
        "# #######################################" + "\n" + ""
    )

def _iter_possible_tokens(invocation_metadata: Iterable[tuple[str, str]] | None):
    if not invocation_metadata:
        return

    for key, value in invocation_metadata:
        if not value:
            continue
        norm_key = str(key).strip().lower()
        norm_value = str(value).strip()

        if norm_key == "authorization":
            if norm_value.lower().startswith("bearer "):
                token = norm_value[7:].strip()
                if token:
                    yield token
            else:
                yield norm_value
        elif norm_key in {"x-api-key", "x-grpc-auth-token"}:
            yield norm_value


class AuthTokenInterceptor(grpc.ServerInterceptor):
    """Validates a token from gRPC metadata for every incoming RPC."""

    def __init__(self, accepted_tokens: set[str]):
        self._accepted_tokens = accepted_tokens

    def _is_authorized(self, handler_call_details: grpc.HandlerCallDetails) -> bool:
        for token in _iter_possible_tokens(handler_call_details.invocation_metadata):
            if token in self._accepted_tokens:
                return True
        return False

    @staticmethod
    def _abort_unary_unary(_, context):
        context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid gRPC auth token")

    @staticmethod
    def _abort_unary_stream(_, context):
        context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid gRPC auth token")
        yield from ()

    @staticmethod
    def _abort_stream_unary(request_iterator, context):
        del request_iterator
        context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid gRPC auth token")

    @staticmethod
    def _abort_stream_stream(request_iterator, context):
        del request_iterator
        context.abort(grpc.StatusCode.UNAUTHENTICATED, "Missing or invalid gRPC auth token")
        yield from ()

    def intercept_service(self, continuation, handler_call_details):
        handler = continuation(handler_call_details)
        if handler is None:
            return None

        if self._is_authorized(handler_call_details):
            return handler

        logger.warning("[gRPC] Unauthorized request denied for method=%s", handler_call_details.method)

        if handler.unary_unary:
            return grpc.unary_unary_rpc_method_handler(
                self._abort_unary_unary,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        if handler.unary_stream:
            return grpc.unary_stream_rpc_method_handler(
                self._abort_unary_stream,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        if handler.stream_unary:
            return grpc.stream_unary_rpc_method_handler(
                self._abort_stream_unary,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        if handler.stream_stream:
            return grpc.stream_stream_rpc_method_handler(
                self._abort_stream_stream,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )
        return handler


# ---------------------------------------------------------------------------
# Backward-compat note: RpcWatchdogState, RpcTimingAndWatchdogInterceptor and
# GrpcServerManager are now defined in weightslab.watchdog.grpc_watchdog and
# re-exported above. External code that imported them from trainer_services
# continues to work unchanged.
# ---------------------------------------------------------------------------


class ExperimentServiceServicer(pb2_grpc.ExperimentServiceServicer):
    """
    gRPC servicer for experiment-related services.

    This class now delegates to a domain-level ExperimentService instance
    which in turn uses smaller sub-services (model/data/etc.).
    """

    def __init__(self, exp_name: str = None, exp_service: ExperimentService | None = None, root_log_dir: str = None):
        if exp_service is None:
            ctx = ExperimentContext(exp_name=exp_name)
            exp_service = ExperimentService(ctx=ctx, root_log_dir=root_log_dir)
            self._ctx = ctx
        self._exp_service = exp_service

    # -------------------------------------------------------------------------
    # Sample retrieval (images / segmentation / recon)
    # -------------------------------------------------------------------------
    def GetSamples(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetSamples({request})")
        return self._exp_service.model_service.GetSamples(request, context)

    # -------------------------------------------------------------------------
    # Weights inspection
    # -------------------------------------------------------------------------
    def GetWeights(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetWeights({request})")
        return self._exp_service.model_service.GetWeights(request, context)

    # -------------------------------------------------------------------------
    # Activations
    # -------------------------------------------------------------------------
    def GetActivations(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetActivations({request})")
        return self._exp_service.model_service.GetActivations(request, context)

    # -------------------------------------------------------------------------
    # Modeling tab
    # -------------------------------------------------------------------------
    def GetModelArchitecture(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetModelArchitecture({request})")
        return self._exp_service.model_service.GetModelArchitecture(request, context)

    def StartModelRepresentation(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.StartModelRepresentation({request})")
        return self._exp_service.model_service.StartModelRepresentation(request, context)

    def GetModelRepresentation(self, request, context):
        return self._exp_service.model_service.GetModelRepresentation(request, context)

    def GetModelLayerDetails(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetModelLayerDetails({request})")
        return self._exp_service.model_service.GetModelLayerDetails(request, context)

    def EditModelLayer(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.EditModelLayer({request})")
        return self._exp_service.model_service.EditModelLayer(request, context)

    def StartModelComparison(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.StartModelComparison({request})")
        return self._exp_service.model_service.StartModelComparison(request, context)

    def GetModelComparison(self, request, context):
        return self._exp_service.model_service.GetModelComparison(request, context)

    def GetModelLayerComparison(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetModelLayerComparison({request})")
        return self._exp_service.model_service.GetModelLayerComparison(request, context)

    def StartFailureAnalysis(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.StartFailureAnalysis({request})")
        return self._exp_service.model_service.StartFailureAnalysis(request, context)

    def GetFailureAnalysis(self, request, context):
        return self._exp_service.model_service.GetFailureAnalysis(request, context)

    def AnswerFailureAnalysis(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.AnswerFailureAnalysis({request})")
        return self._exp_service.model_service.AnswerFailureAnalysis(request, context)

    # -------------------------------------------------------------------------
    # Data service helpers + RPCs (for weights_studio UI)
    # -------------------------------------------------------------------------
    def ApplyDataQuery(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.ApplyDataQuery({request})")
        return self._exp_service.data_service.ApplyDataQuery(request, context)

    def GetDataSamples(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetDataSamples({request})")
        return self._exp_service.data_service.GetDataSamples(request, context)

    def GetHistogram(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetHistogram({request})")
        return self._exp_service.data_service.GetHistogram(request, context)

    def GetProjection(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetProjection({request})")
        return self._exp_service.data_service.GetProjection(request, context)

    def GetMetaData(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetMetaData({request})")
        return self._exp_service.data_service.GetMetaData(request, context)

    def GetSignalTrajectory(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetSignalTrajectory({request})")
        return self._exp_service.data_service.GetSignalTrajectory(request, context)

    def GetPointCloud(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetPointCloud({request})")
        # Server-streaming RPC: delegate the generator directly.
        return self._exp_service.data_service.GetPointCloud(request, context)

    def GetMedia(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetMedia({request})")
        # Server-streaming RPC: delegate the generator directly.
        return self._exp_service.data_service.GetMedia(request, context)

    def EditDataSample(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.EditDataSample({request})")
        return self._exp_service.data_service.EditDataSample(request, context)

    def GetDataSplits(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetDataSplits({request})")
        return self._exp_service.data_service.GetDataSplits(request, context)

    def ExportAnnotations(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.ExportAnnotations({request})")
        return self._exp_service.data_service.ExportAnnotations(request, context)

    def CheckAgentHealth(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.CheckAgentHealth({request})")
        # Prefer explicit AgentService when present (new wiring).
        # Use vars(...) to avoid MagicMock auto-creating attributes that can
        # hide the real fallback path in unit/integration tests.
        agent_service = vars(self._exp_service).get("agent_service")
        if agent_service is not None and hasattr(agent_service, "CheckAgentHealth"):
            return agent_service.CheckAgentHealth(request, context)

        data_service = vars(self._exp_service).get("data_service")
        if data_service is not None:
            # Backward-compatible delegation expected by older tests/mocks.
            if hasattr(data_service, "CheckAgentHealth"):
                return data_service.CheckAgentHealth(request, context)

            # Real DataService fallback when no dedicated RPC method exists.
            if hasattr(data_service, "_is_agent_available"):
                import weightslab.proto.experiment_service_pb2 as pb2

                try:
                    available = bool(data_service._is_agent_available())
                except Exception:
                    available = False

                message = (
                    "Agent available. Ready to help you. Type /model to test another model or /reset to clear your API key and start over."
                    if available
                    else "Agent not configured. Type /init to set up."
                )
                return pb2.AgentHealthResponse(available=available, message=message)

        raise RuntimeError("ExperimentServiceServicer has no agent health provider configured")

    def InitializeAgent(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.InitializeAgent({request})")
        return self._exp_service.agent_service.InitializeAgent(request, context)

    def ChangeAgentModel(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.ChangeAgentModel({request})")
        return self._exp_service.agent_service.ChangeAgentModel(request, context)

    def GetAgentModels(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetAgentModels({request})")
        return self._exp_service.agent_service.GetAgentModels(request, context)

    def ResetAgent(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.ResetAgent({request})")
        return self._exp_service.agent_service.ResetAgent(request, context)

    # -------------------------------------------------------------------------
    # Notebook (shared in-process kernel)
    # -------------------------------------------------------------------------
    def RunNotebookCell(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.RunNotebookCell(cell_id={request.cell_id!r})")
        # Server-streaming RPC: delegate the generator directly.
        return self._exp_service.notebook_service.RunNotebookCell(request, context)

    def InterruptNotebookCell(self, request, context):
        logger.debug("\nExperimentServiceServicer.InterruptNotebookCell()")
        return self._exp_service.notebook_service.InterruptNotebookCell(request, context)

    def GetNotebook(self, request, context):
        logger.debug("\nExperimentServiceServicer.GetNotebook()")
        return self._exp_service.notebook_service.GetNotebook(request, context)

    def SaveNotebook(self, request, context):
        logger.debug("\nExperimentServiceServicer.SaveNotebook()")
        return self._exp_service.notebook_service.SaveNotebook(request, context)

    def GenerateNotebookCode(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GenerateNotebookCode(prompt={request.prompt!r})")
        return self._exp_service.notebook_service.GenerateNotebookCode(request, context)

    def GetStepSamples(self, request, context):
        """Every sample id behind one plotted step ("Highlight step samples").

        This servicer delegates RPC by RPC, so an implementation that exists on
        the domain service but has no method here never reaches it: the generated
        base class answers UNIMPLEMENTED instead. That is what happened to this
        one -- the studio's highlight action failed on every call and quietly
        showed only the off-trend samples the plot already had, which reads as
        "the whole batch is 2 samples" rather than as an error.
        """
        logger.debug(f"ExperimentServiceServicer.GetStepSamples({request})")
        return self._exp_service.GetStepSamples(request, context)

    # -------------------------------------------------------------------------
    # Logger data sync for WeightsStudio
    # -------------------------------------------------------------------------
    def GetLatestLoggerData(self, request, context):
        logger.debug(f"ExperimentServiceServicer.GetLatestLoggerData({request})")
        response = self._exp_service.GetLatestLoggerData(request, context)
        # Advertise the backend version to the UI (shown in the logo tooltip
        # next to the UI version). Best-effort: never fail the poll over this.
        try:
            response.weightslab_version = _weightslab_version()
        except Exception:
            pass
        return response

    # -------------------------------------------------------------------------
    # Training & hyperparameter commands
    # -------------------------------------------------------------------------
    def ExperimentCommand(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.ExperimentCommand({request})")
        return self._exp_service.ExperimentCommand(request, context)

    # -------------------------------------------------------------------------
    # Weight manipulation (architecture operations)
    # -------------------------------------------------------------------------
    def ManipulateWeights(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.ManipulateWeights({request})")
        return self._exp_service.model_service.ManipulateWeights(request, context)

    # -------------------------------------------------------------------------
    # Checkpoint restore
    # -------------------------------------------------------------------------
    def RestoreCheckpoint(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.RestoreCheckpoint({request})")
        return self._exp_service.RestoreCheckpoint(request, context)

    # -------------------------------------------------------------------------
    # Experiment runs (list / rename / notes)
    # -------------------------------------------------------------------------
    def ListExperimentRuns(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.ListExperimentRuns({request})")
        return self._exp_service.ListExperimentRuns(request, context)

    def RenameExperimentRun(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.RenameExperimentRun({request})")
        return self._exp_service.RenameExperimentRun(request, context)

    def SetExperimentRunNotes(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.SetExperimentRunNotes({request})")
        return self._exp_service.SetExperimentRunNotes(request, context)

    def MergeExperimentRuns(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.MergeExperimentRuns({request})")
        return self._exp_service.MergeExperimentRuns(request, context)

    def SplitExperimentRun(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.SplitExperimentRun({request})")
        return self._exp_service.SplitExperimentRun(request, context)

    # -------------------------------------------------------------------------
    # Evaluation mode
    # -------------------------------------------------------------------------
    def TriggerEvaluation(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.TriggerEvaluation({request})")
        return self._exp_service.TriggerEvaluation(request, context)

    def GetEvaluationStatus(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.GetEvaluationStatus({request})")
        return self._exp_service.GetEvaluationStatus(request, context)

    def CancelEvaluation(self, request, context):
        logger.debug(f"\nExperimentServiceServicer.CancelEvaluation({request})")
        return self._exp_service.CancelEvaluation(request, context)


# -----------------------------------------------------------------------------
# Serving gRPC communication
# -----------------------------------------------------------------------------
def grpc_serve(
    n_workers_grpc: int = None,
    grpc_host: str = None,
    grpc_port: int = None,
    force_parameters: bool = False,
    max_concurrent_rpcs: int = None,
    **_,
):
    """Configure trainer services such as gRPC server.
    Args:
        n_workers_grpc (int): Number of threads for the gRPC server.
        grpc_host (str): Interface to bind. Defaults to ``$GRPC_BACKEND_HOST``,
            else ``0.0.0.0``.
        grpc_port (int): Port number for the gRPC server. Defaults to
            ``$GRPC_BACKEND_PORT``, else ``50051``.
        force_parameters (bool): Kept for backward compatibility; explicit
            ``grpc_host`` / ``grpc_port`` arguments now take precedence over the
            environment either way.
    """
    import weightslab.trainer.trainer_services as trainer
    from weightslab.trainer.trainer_tools import force_kill_all_python_processes

    # Explicit arguments win, env vars are the fallback, then the defaults.
    # (The previous form was `env if not force_parameters or arg is None else arg`,
    # which parses as `(not force_parameters) or (arg is None)` — so with the
    # default force_parameters=False the env/default ALWAYS won and an explicit
    # `wl.serve(grpc_port=...)` was silently ignored.)
    grpc_host = grpc_host if grpc_host is not None else os.getenv("GRPC_BACKEND_HOST", "0.0.0.0")
    grpc_port = int(grpc_port) if grpc_port is not None else int(os.getenv("GRPC_BACKEND_PORT", 50051))
    watchdog_threshold_s = float(os.getenv("GRPC_WATCHDOG_STUCK_SECONDS", "180")) # 3 minutes default stuck threshold
    watchdog_interval_s = float(os.getenv("GRPC_WATCHDOG_INTERVAL_SECONDS", "5"))
    watchdog_exit_on_stuck = str(os.getenv("GRPC_WATCHDOG_EXIT_ON_STUCK", "0")).strip().lower() in {"1", "true", "yes", "on"}
    watchdog_restart_threshold = int(os.getenv("GRPC_WATCHDOG_RESTART_THRESHOLD", "3")) # Restart after 3 unhealthy checks
    watchdog_details_limit = int(os.getenv("GRPC_WATCHDOG_INFLIGHT_DETAILS_LIMIT", "10"))
    # Default state: ENABLED. weightslab_rlock's own acquire timeout
    # (_GRPC_LOCK_TIMEOUT_S in global_monitoring.py) is intentionally -1
    # (infinite) so a legitimately slow RPC holding the lock is never aborted
    # mid-work -- the watchdog is what's actually supposed to recover a
    # GENUINELY stuck holder (one that's dead/looping, not just busy), by
    # interrupting it after stuck_threshold_s (180s default) so the lock is
    # released for whoever's waiting. With watchdogs disabled, nothing ever
    # does that: a stuck holder keeps weightslab_rlock forever, every other
    # RPC that needs it queues behind it permanently, and (once the small
    # gRPC thread pool's workers are all parked on that queue) unrelated
    # RPCs that don't even touch this lock start timing out too. Still
    # opt-out via WEIGHTSLAB_DISABLE_WATCHDOGS=1 for a debugging session held
    # on a breakpoint past the threshold, where an async interrupt would be
    # unwelcome instead of a recovery.
    watchdog_disabled = str(os.getenv("WEIGHTSLAB_DISABLE_WATCHDOGS", "0")).strip().lower() in {"1", "true", "yes", "on"}
    config = get_hyperparams()
    grpc_tls_enabled = _resolve_bool_setting(config, "grpc_tls_enabled", "GRPC_TLS_ENABLED", "0")
    grpc_tls_key_file = _resolve_grpc_tls_path(
        config,
        "grpc_tls_key_file",
        "GRPC_TLS_KEY_FILE",
        "backend-server.key",
    )
    grpc_tls_cert_file = _resolve_grpc_tls_path(
        config,
        "grpc_tls_cert_file",
        "GRPC_TLS_CERT_FILE",
        "backend-server.crt",
    )
    grpc_tls_ca_file = _resolve_grpc_tls_path(
        config,
        "grpc_tls_ca_file",
        "GRPC_TLS_CA_FILE",
        "ca.crt",
    )
    grpc_tls_require_client_auth = _resolve_tls_client_auth_setting(config, grpc_tls_enabled)
    auth_tokens = _load_auth_tokens()
    max_concurrent_rpcs_env = os.getenv("GRPC_MAX_CONCURRENT_RPCS")
    if max_concurrent_rpcs_env is not None:
        max_concurrent_rpcs = int(max_concurrent_rpcs_env)
    elif max_concurrent_rpcs is None and n_workers_grpc is not None:
        max_concurrent_rpcs = int(n_workers_grpc)

    _run_security_preflight(
        grpc_tls_enabled=grpc_tls_enabled,
        grpc_tls_key_file=grpc_tls_key_file,
        grpc_tls_cert_file=grpc_tls_cert_file,
        grpc_tls_ca_file=grpc_tls_ca_file,
        grpc_tls_require_client_auth=grpc_tls_require_client_auth,
        auth_tokens=auth_tokens,
    )

    # Build watchdog components. In debug sessions, watchdogs can be disabled
    # to avoid lock/RPC timeout interruptions while paused on breakpoints.
    if watchdog_disabled:
        watchdog = None
        watchdog_state = RpcWatchdogState(stuck_threshold_s=watchdog_threshold_s)
        server_manager = GrpcServerManager()
        logger.info("[gRPC] Watchdogs disabled via WEIGHTSLAB_DISABLE_WATCHDOGS.")
    else:
        watchdog = WeighlabsWatchdog(
            stuck_threshold_s=watchdog_threshold_s,
            poll_interval_s=watchdog_interval_s,
            restart_threshold=watchdog_restart_threshold,
            exit_on_stuck=watchdog_exit_on_stuck,
            details_limit=watchdog_details_limit,
        )
        watchdog.register_lock("weightslab_rlock", weightslab_rlock)

        # Eval thread monitor — no timeout, just liveness. Lazy imports avoid
        # circular dependencies since weightslab.src imports trainer code.
        def _get_eval_controller():
            from weightslab.components.evaluation_controller import eval_controller as _ec
            return _ec

        def _get_eval_thread():
            import weightslab.src as _src
            return _src._EVAL_WORKER_THREAD

        watchdog.register_eval_monitor(
            get_controller=_get_eval_controller,
            get_thread=_get_eval_thread,
        )
        watchdog_state = watchdog.rpc_state # shared with RpcTimingAndWatchdogInterceptor
        server_manager = watchdog.server_manager # shared with serving_thread_callback
    logger.debug(
        f"grpc_serve called with parameters: n_workers_grpc={n_workers_grpc}, grpc_host={grpc_host}, grpc_port={grpc_port}, "
        f"watchdog_threshold_s={watchdog_threshold_s}, watchdog_interval_s={watchdog_interval_s}, watchdog_exit_on_stuck={watchdog_exit_on_stuck}, watchdog_restart_threshold={watchdog_restart_threshold}, "
        f"watchdog_details_limit={watchdog_details_limit}, max_concurrent_rpcs={max_concurrent_rpcs}"
    )

    def serving_thread_callback():
        logger.info("[gRPC] Thread callback started")
        try:
            while True: # Loop to allow restarts
                _effective_workers = n_workers_grpc or min(32, (os.cpu_count() or 1) + 4)
                logger.info(
                    "[gRPC] Creating ThreadPoolExecutor with %d worker threads (n_workers_grpc=%s, max_concurrent_rpcs=%s)",
                    _effective_workers, n_workers_grpc, max_concurrent_rpcs,
                )
                _max_msg = int(os.getenv("GRPC_MAX_MESSAGE_BYTES", 256 * 1024 * 1024)) # 256 MB
                server = grpc.server(
                    futures.ThreadPoolExecutor(
                        thread_name_prefix="WL-gRPC-Worker",
                        max_workers=_effective_workers,
                    ),
                    interceptors=[
                        RpcTimingAndWatchdogInterceptor(watchdog_state),
                        *( [AuthTokenInterceptor(auth_tokens)] if auth_tokens else [] ),
                    ],
                    options=[
                        ("grpc.max_send_message_length", _max_msg),
                        ("grpc.max_receive_message_length", _max_msg),
                    ],
                    maximum_concurrent_rpcs=max_concurrent_rpcs,
                )
                logger.info("[gRPC] Server object created")
                server_manager.set_server(server)

                # Get root_log_dir from checkpoint_manager if available
                root_log_dir = None
                try:
                    from weightslab.backend.ledgers import get_checkpoint_manager, get_viewer_workspace
                    checkpoint_mgr = get_checkpoint_manager()
                    if checkpoint_mgr and hasattr(checkpoint_mgr, 'root_log_dir'):
                        # A read-only viewer writes its audit log / notebook to its
                        # workspace, never into the experiment it shows.
                        root_log_dir = get_viewer_workspace() or str(checkpoint_mgr.root_log_dir)
                        logger.debug(f"[gRPC] Using root_log_dir from checkpoint_manager: {root_log_dir}")
                except Exception as e:
                    logger.debug(f"[gRPC] Could not get root_log_dir from checkpoint_manager: {e}")

                servicer = trainer.ExperimentServiceServicer(root_log_dir=root_log_dir)
                pb2_grpc.add_ExperimentServiceServicer_to_server(servicer, server)
                logger.info("[gRPC] Servicer added")

                bind_addr = f"{grpc_host}:{grpc_port}"
                logger.info("[gRPC] Attempting to bind to %s", bind_addr)

                if grpc_tls_enabled:
                    with open(grpc_tls_key_file, "rb") as f:
                        private_key = f.read()
                    with open(grpc_tls_cert_file, "rb") as f:
                        certificate_chain = f.read()

                    root_certificates = None
                    if grpc_tls_require_client_auth:
                        with open(grpc_tls_ca_file, "rb") as f:
                            root_certificates = f.read()

                    credentials = grpc.ssl_server_credentials(
                        private_key_certificate_chain_pairs=[(private_key, certificate_chain)],
                        root_certificates=root_certificates,
                        require_client_auth=grpc_tls_require_client_auth,
                    )
                    bound_port = server.add_secure_port(bind_addr, credentials)
                    logger.info(
                        "[gRPC] TLS enabled (mTLS=%s, cert=%s, key=%s, ca=%s)",
                        grpc_tls_require_client_auth,
                        grpc_tls_cert_file,
                        grpc_tls_key_file,
                        grpc_tls_ca_file if grpc_tls_require_client_auth else "<unused>",
                    )
                else:
                    bound_port = server.add_insecure_port(bind_addr)
                    logger.warning("[gRPC] TLS disabled; using insecure transport on %s", bind_addr)

                if bound_port == 0:
                    logger.error("[gRPC] Failed to bind to %s. Port might be in use.", bind_addr)
                    return

                logger.info("[gRPC] Port %d bound successfully.", bound_port)
                server.start()
                logger.info("[gRPC] Server started and listening on %s", bind_addr)
                # At exit, stop accepting calls before the worker pool is shut
                # down, or gRPC's _serve thread raises "cannot schedule new
                # futures after shutdown" on the next Studio poll.
                from weightslab.utils.interrupts import stop_grpc_server_before_executors
                stop_grpc_server_before_executors(server)

                # Wait for restart signal from watchdog
                while not server_manager.should_restart():
                    time.sleep(0.5)

                logger.watchdog("[gRPC] Restart requested. Gracefully shutting down (5s grace)...") # type: ignore[attr-defined]
                stop_event = server.stop(grace=5)
                stopped = stop_event.wait(timeout=6.0)
                if not stopped:
                    logger.watchdog("[gRPC] Graceful stop timed out; forcing immediate stop.") # type: ignore[attr-defined]
                    server.stop(grace=0).wait(timeout=1.0)

                cleared = watchdog_state.clear_for_restart()
                if cleared:
                    logger.watchdog("[gRPC] Cleared %d stale in-flight RPC records after restart.", cleared) # type: ignore[attr-defined]
                server_manager.clear_restart_request()
                logger.info("[gRPC] Server stopped. Restarting in 2s...")
                time.sleep(2)

        except Exception as e:
            logger.exception("[gRPC] Critical error in gRPC thread: %s", e)
            logger.exception("[gRPC] Watchdog will attempt to restart the server if configured to do so. Otherwise check if the BACKEND PORT {%d} is accessible and not blocked by firewall or in use by another process.", grpc_port)
        except KeyboardInterrupt:
            force_kill_all_python_processes()

    serving_thread = Thread(
        target=serving_thread_callback,
        daemon=True,
        name="WL-gRPC_Server",
    )
    serving_thread.start()
    if watchdog is not None:
        watchdog.start()

        logger.info(
            "[gRPC] Server and watchdog started (host=%s port=%d workers=%s threshold=%.1fs interval=%.1fs restart_after=%d exit_on_stuck=%s)",
            grpc_host, grpc_port, n_workers_grpc,
            watchdog_threshold_s, watchdog_interval_s,
            watchdog_restart_threshold, watchdog_exit_on_stuck,
        )
    else:
        logger.info(
            "[gRPC] Server started with watchdogs disabled (host=%s port=%d workers=%s)",
            grpc_host, grpc_port, n_workers_grpc,
        )

    # Resource monitoring (CPU/memory/disk/network/GPU/process) runs for the
    # whole server lifetime, independent of training steps. Enabled by
    # default; see docs/resource_monitoring.rst for the config file and
    # env var overrides (WEIGHTSLAB_DISABLE_RESOURCE_MONITORING, etc.).
    try:
        from weightslab.monitoring.resource_monitor import start_resource_monitor_from_config
        start_resource_monitor_from_config()
    except Exception:
        logger.exception("[gRPC] Failed to start resource monitor")

if __name__ == "__main__":
    grpc_serve()
