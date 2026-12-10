"""`weightslab mcp`: a Model Context Protocol server for a running experiment.

MCP clients (Claude Code, Claude Desktop, Cursor, ...) start this command and
talk to it over stdio. It is a plain gRPC client of the experiment's backend
(the one ``wl.serve()`` opens on ``GRPC_BACKEND_HOST:GRPC_BACKEND_PORT``), the
same as ``weightslab start``: same TLS / mTLS certificates, same auth token,
no new code path inside the training process.

Every tool here is READ-ONLY, on purpose:

* No tool calls ``ApplyDataQuery``: it replaces the data view the user is
  looking at in Weights Studio (``_all_datasets_df`` / ``_is_filtered``), so
  an agent "just looking" would change the user's grid.
* Training curves are read with ``request_full_history=True``. The other mode
  DRAINS the queue of new points the Studio plots poll, so the UI would miss
  them.

The tools take typed arguments and call the gRPC service directly, rather
than sending natural language to ``/agent-server/data-query``: that endpoint
goes through a second LLM inside WeightsLab, which an MCP client, already
an LLM, does not need.
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any, Callable, Optional

from weightslab.proto import experiment_service_pb2 as pb2
from weightslab.proto import experiment_service_pb2_grpc as pb2_grpc

# Hard caps on what one tool call returns: an MCP result goes straight into the
# client model's context window.
MAX_SAMPLES = 200
MAX_POINTS_PER_CURVE = 1000
DEFAULT_TIMEOUT_S = 30.0


class BackendUnavailable(RuntimeError):
    """The experiment's gRPC backend refused or failed the call."""


class BackendUnreachable(BackendUnavailable):
    """Nothing answers at the backend address (training not started, wrong port)."""


def _resolve_security() -> tuple[Optional[str], Optional[str]]:
    """(certs_dir, auth_token) to dial the backend with.

    Same rule as ``weightslab start``: TLS is on when certs exist in the certs
    dir, unless GRPC_TLS_ENABLED turns it off; the token comes with the certs.
    """
    if os.environ.get("GRPC_TLS_ENABLED", "true").strip().lower() in ("0", "false", "no", "off"):
        return None, os.environ.get("GRPC_AUTH_TOKEN", "").strip() or None
    from weightslab.security import CertAuthManager

    manager = CertAuthManager.from_env_or_default()
    if not manager.has_valid_certs():
        return None, os.environ.get("GRPC_AUTH_TOKEN", "").strip() or None
    try:
        token = manager.get_or_create_auth_token()
    except Exception:
        token = None
    return str(manager.certs_dir), token


# Binary payloads (images, masks, media) are for the Studio renderer, not for a
# language model's context.
_BINARY_STAT_TYPES = {"bytes", "rle_mask", "media", "image"}
MAX_ARRAY_VALUES = 32


def _finite(value: float) -> Optional[float]:
    """None for NaN / inf, which JSON cannot carry (a diverged loss is NaN)."""
    return value if math.isfinite(value) else None


def _stat_value(stat) -> Any:
    """A DataStat as a JSON value: its string (a number when it reads as one),
    its scalar, or its (capped) list."""
    if stat.value_string:
        try:
            number = float(stat.value_string)
        except ValueError:
            return stat.value_string
        return number if math.isfinite(number) else stat.value_string  # NaN is not JSON
    values = [_finite(float(v)) for v in stat.value[:MAX_ARRAY_VALUES]]
    if len(stat.value) == 1:
        return values[0]
    if len(stat.value) > MAX_ARRAY_VALUES:
        return {"shape": list(stat.shape) or [len(stat.value)], "first_values": values}
    return values or None


class ExperimentClient:
    """Read-only calls to a running experiment, returned as plain dicts."""

    def __init__(self, host: str, port: int, certs_dir: Optional[str] = None,
                 auth_token: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT_S):
        from weightslab.ui.server import _build_channel

        self.target = f"{host}:{port}"
        self.timeout = timeout
        self._channel = _build_channel(host, port, certs_dir)
        self._stub = pb2_grpc.ExperimentServiceStub(self._channel)
        self._metadata = []
        if auth_token:
            # Both spellings, as the UI server sends them (see _collect_metadata).
            self._metadata = [("x-grpc-token", auth_token),
                              ("authorization", f"Bearer {auth_token}")]

    @classmethod
    def from_env(cls) -> "ExperimentClient":
        host = os.environ.get("GRPC_BACKEND_HOST", "localhost")
        if host == "0.0.0.0":  # a bind address, not one to dial
            host = "localhost"
        port = int(os.environ.get("GRPC_BACKEND_PORT", "50051"))
        certs_dir, token = _resolve_security()
        return cls(host, port, certs_dir=certs_dir, auth_token=token)

    def close(self) -> None:
        self._channel.close()

    def _call(self, method: str, request):
        import grpc

        try:
            return getattr(self._stub, method)(
                request, timeout=self.timeout, metadata=self._metadata or None)
        except grpc.RpcError as err:
            code = err.code() if hasattr(err, "code") else None
            if code == grpc.StatusCode.UNAVAILABLE:
                raise BackendUnreachable(
                    f"No WeightsLab experiment answers at {self.target}. Is the training "
                    "script running with wl.serve(serving_grpc=True)? Set GRPC_BACKEND_HOST / "
                    "GRPC_BACKEND_PORT if it listens elsewhere.") from None
            details = err.details() if hasattr(err, "details") else str(err)
            raise BackendUnavailable(f"{method} failed ({code}): {details}") from None

    # ------------------------------------------------------------------ tools

    def get_experiment_state(self) -> dict:
        response = self._call("ExperimentCommand", pb2.TrainerCommand(get_hyper_parameters=True))
        hyperparameters = {}
        for desc in response.hyper_parameters_descs:
            if desc.HasField("string_value"):
                value: Any = desc.string_value
            elif desc.HasField("numerical_value"):
                value = desc.numerical_value
            else:
                value = None
            hyperparameters[desc.name or desc.label] = value
        runs = self.list_runs()["runs"]
        current = next((run for run in runs if run["is_current"]), None)
        return {"hyperparameters": hyperparameters, "current_run": current}

    def list_runs(self) -> dict:
        response = self._call("ListExperimentRuns", pb2.ListExperimentRunsRequest())
        return {"runs": [{
            "experiment_hash": run.experiment_hash,
            "name": run.experiment_name,
            "notes": run.notes,
            "created": run.created,
            "last_used": run.last_used,
            "latest_weight_step": run.latest_weight_step,
            "is_current": run.is_current,
        } for run in response.runs]}

    def list_signals(self) -> dict:
        response = self._call("GetLatestLoggerData", pb2.GetLatestLoggerDataRequest(
            request_full_history=True, index_only=True))
        return {"signals": [{
            "name": curve.metric_name,
            "experiment_hash": curve.experiment_hash,
            "first_step": curve.first_step,
            "last_step": curve.last_step,
            "point_count": curve.point_count,
            "min": _finite(curve.value_min),
            "max": _finite(curve.value_max),
        } for curve in response.curves]}

    def get_signal_history(self, signal_names: list[str], max_points: int = 200,
                           experiment_hash: Optional[str] = None) -> dict:
        if not signal_names:
            # An empty list means "every curve" to the backend: resource/* and all.
            raise BackendUnavailable("Pass the signal names to read (from list_signals).")
        max_points = max(1, min(int(max_points), MAX_POINTS_PER_CURVE))
        response = self._call("GetLatestLoggerData", pb2.GetLatestLoggerDataRequest(
            request_full_history=True,  # never the draining "new points only" mode
            max_points=max_points,
            metric_names=list(signal_names),
            experiment_hashes=[experiment_hash] if experiment_hash else [],
        ))
        curves: dict[tuple[str, str], list] = {}
        for point in response.points:
            if point.sample_id:  # per-sample points belong to break_by_slices
                continue
            curves.setdefault((point.metric_name, point.experiment_hash), []).append(
                {"step": point.model_age, "value": _finite(point.metric_value)})
        return {
            "max_points_per_curve": response.applied_max_points or max_points,
            "curves": [{"name": name, "experiment_hash": exp, "points": sorted(pts, key=lambda p: p["step"])}
                       for (name, exp), pts in curves.items()],
        }

    def _metadata_rows(self, start: int, count: int):
        response = self._call("GetMetaData", pb2.GetMetaDataRequest(start_index=start, records_cnt=count))
        if not response.success:
            raise BackendUnavailable(response.message or "GetMetaData failed")
        return response

    def list_sample_columns(self) -> dict:
        # all_metadata_names only lists the dataset's own metadata; the signals,
        # prediction, target and tag columns show up on the rows themselves.
        response = self._metadata_rows(0, 1)
        columns = list(response.all_metadata_names)
        for record in response.grid_records:
            columns += [stat.name for stat in record.data_stats if stat.name not in columns]
        return {"columns": columns}

    def get_samples(self, start: int = 0, count: int = 20,
                    columns: Optional[list[str]] = None) -> dict:
        start, count = max(0, int(start)), max(0, min(int(count), MAX_SAMPLES))
        # GetMetaData pages the user's current view, in its order, with every
        # column of each row. GetDataSamples with records_cnt=0 is answered as an
        # invalid request (no rows, nothing encoded) but still stamped with the
        # view's size and whether the user filtered it, which is all we read.
        rows = self._metadata_rows(start, count)
        view = self._call("GetDataSamples", pb2.DataSamplesRequest(
            start_index=0, records_cnt=0, include_raw_data=False, include_transformed_data=False))
        wanted = set(columns or [])
        return {
            "view_count": view.view_count,
            "total_count": view.total_count,
            "is_filtered_view": view.is_subview,
            "samples": [{
                "sample_id": record.sample_id,
                "values": {stat.name: _stat_value(stat) for stat in record.data_stats
                           if (not wanted or stat.name in wanted)
                           and stat.type not in _BINARY_STAT_TYPES and not stat.thumbnail
                           and not stat.name.startswith("_")},  # e.g. _timing, server diagnostics
            } for record in rows.grid_records],
        }

    def get_data_splits(self) -> dict:
        response = self._call("GetDataSplits", pb2.Empty())
        return {"splits": list(response.split_names)}

    def get_model_architecture(self) -> dict:
        response = self._call("GetModelArchitecture", pb2.ModelArchitectureRequest(refresh=False))
        if not response.success:
            raise BackendUnavailable(response.message or "GetModelArchitecture failed")
        return {
            "model_name": response.model_name,
            "model_age": response.model_age,
            "task_type": response.task_type,
            "total_parameters": response.total_parameters,
            "trainable_parameters": response.trainable_parameters,
            "traced": response.traced,
            "trace_message": response.trace_message,
            "layers": [{
                "id": node.id,
                "type": node.type,
                "parent_id": node.parent_id,
                "role": node.role,
                "layer_id": node.layer_id,
                "parameters": node.parameter_count,
                "input_shape": list(node.input_shape),
                "output_shape": list(node.output_shape),
                "frozen": node.frozen,
                "description": node.description,
            } for node in response.nodes],
            "edges": [[edge.source, edge.target] for edge in response.edges],
        }


_INSTRUCTIONS = """\
Read-only access to a running WeightsLab training experiment (PyTorch).
Start with get_experiment_state and list_signals, then drill down with
get_signal_history, list_sample_columns / get_samples and get_model_architecture.
Nothing here changes the experiment or what the user sees in Weights Studio.
"""


def build_server(client_factory: Callable[[], ExperimentClient] = ExperimentClient.from_env):
    """The MCP server, its tools bound to a lazily created ExperimentClient.

    Lazy so the MCP client can start this command before the training script
    runs: the backend only has to be up when a tool is called.
    """
    import anyio.to_thread
    from mcp.types import ToolAnnotations

    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer as _Server
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as _Server
        from mcp.server.fastmcp.exceptions import ToolError

    server = _Server("weightslab", instructions=_INSTRUCTIONS)
    # None of the tools changes anything. Claude Code runs read-only calls in
    # parallel and, in plan mode, can approve them through its classifier; it
    # still asks before the first call unless an allow rule names the tools.
    read_only = ToolAnnotations.model_validate(
        {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False})
    lock = threading.Lock()
    state: dict[str, ExperimentClient] = {}

    def _with_client(fn: Callable[[ExperimentClient], dict]) -> dict:
        with lock:
            if "client" not in state:
                state["client"] = client_factory()
            client = state["client"]
        try:
            return fn(client)
        except BackendUnreachable:
            # gRPC backs off reconnecting a dead target for up to two minutes;
            # a fresh channel lets the next call reach a backend started since.
            with lock:
                if state.get("client") is client:
                    del state["client"]
                    client.close()
            raise

    async def run(fn: Callable[[ExperimentClient], dict]) -> dict:
        """One blocking gRPC call, off the event loop (mcp 1.x runs a sync tool
        on it), with a backend error reaching the model as its message (the
        SDK replaces any other exception with a generic one)."""
        try:
            return await anyio.to_thread.run_sync(_with_client, fn)
        except BackendUnavailable as err:
            raise ToolError(str(err)) from None

    tool = server.tool

    @tool(annotations=read_only)
    async def get_experiment_state() -> dict:
        """Current hyperparameters (learning rate, batch size, is_training, ...) and the current run."""
        return await run(lambda c: c.get_experiment_state())

    @tool(annotations=read_only)
    async def list_runs() -> dict:
        """Every run (experiment hash) of this experiment, with names, notes and last checkpoint step."""
        return await run(lambda c: c.list_runs())

    @tool(annotations=read_only)
    async def list_signals() -> dict:
        """Every logged training signal (loss, metrics, ...) with its step range, point count, min and max."""
        return await run(lambda c: c.list_signals())

    @tool(annotations=read_only)
    async def get_signal_history(signal_names: list[str], max_points: int = 200,
                                 experiment_hash: Optional[str] = None) -> dict:
        """Values over training steps for the named signals (names from list_signals).

        Long curves are decimated to about max_points per curve (capped at 1000).
        """
        return await run(lambda c: c.get_signal_history(signal_names, max_points, experiment_hash))

    @tool(annotations=read_only)
    async def list_sample_columns() -> dict:
        """Names of every per-sample column (loss, prediction, tags, split, custom signals, ...)."""
        return await run(lambda c: c.list_sample_columns())

    @tool(annotations=read_only)
    async def get_samples(start: int = 0, count: int = 20, columns: Optional[list[str]] = None) -> dict:
        """A page of samples (loss, prediction, target, tags, metadata...) from the data view the
        user currently has in Weights Studio, in its order.

        columns limits the values returned (names from list_sample_columns); count is capped at 200.
        """
        return await run(lambda c: c.get_samples(start, count, columns))

    @tool(annotations=read_only)
    async def get_data_splits() -> dict:
        """The dataset splits (loaders) of the experiment, e.g. train / val."""
        return await run(lambda c: c.get_data_splits())

    @tool(annotations=read_only)
    async def get_model_architecture() -> dict:
        """The model's layers (type, shapes, parameter count, frozen) and the data flow between them."""
        return await run(lambda c: c.get_model_architecture())

    return server


def run_stdio() -> None:
    """Entry point of ``weightslab mcp``: serve MCP over stdin / stdout."""
    try:
        server = build_server()
    except ImportError:
        import sys

        sys.stderr.write("`weightslab mcp` needs the MCP SDK: pip install 'weightslab[mcp]'\n")
        sys.exit(1)
    server.run("stdio")
