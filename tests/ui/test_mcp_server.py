"""Tests for weightslab/mcp_server.py (`weightslab mcp`).

A REAL grpc.server() with a fake ExperimentService stands in for the training
process, as in test_server_data_query.py, so the request building and the
response translation are both exercised over the wire.
"""

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent import futures

import grpc

import weightslab.proto.experiment_service_pb2 as pb2
import weightslab.proto.experiment_service_pb2_grpc as pb2_grpc
from weightslab.mcp_server import BackendUnavailable, ExperimentClient

# RPCs that only read. Anything else reaching the fake backend is a bug.
_READ_ONLY_RPCS = {
    "ExperimentCommand", "ListExperimentRuns", "GetLatestLoggerData", "GetMetaData",
    "GetDataSamples", "GetDataSplits", "GetModelArchitecture",
}


def _stat(name, value):
    return pb2.DataStat(name=name, type="string", value_string=str(value))


class _FakeExperimentService(pb2_grpc.ExperimentServiceServicer):
    def __init__(self):
        self.calls = []  # (rpc name, request, invocation metadata)

    def _record(self, name, request, context):
        self.calls.append((name, request, dict(context.invocation_metadata())))

    def ExperimentCommand(self, request, context):
        self._record("ExperimentCommand", request, context)
        return pb2.CommandResponse(success=True, hyper_parameters_descs=[
            pb2.HyperParameterDesc(name="learning_rate", type="number", numerical_value=0.5),
            pb2.HyperParameterDesc(name="experiment_name", type="text", string_value="exp"),
        ])

    def ListExperimentRuns(self, request, context):
        self._record("ListExperimentRuns", request, context)
        return pb2.ListExperimentRunsResponse(runs=[
            pb2.ExperimentRunInfo(experiment_hash="h1", experiment_name="exp", is_current=True,
                                  latest_weight_step=40)])

    def GetLatestLoggerData(self, request, context):
        self._record("GetLatestLoggerData", request, context)
        if request.index_only:
            return pb2.GetLatestLoggerDataResponse(curves=[pb2.SignalCurveIndex(
                metric_name="train-loss", experiment_hash="h1", first_step=0, last_step=9,
                point_count=10, value_min=float("nan"), value_max=2.0)])
        return pb2.GetLatestLoggerDataResponse(applied_max_points=request.max_points, points=[
            pb2.LoggerDataPoint(metric_name="train-loss", experiment_hash="h1", model_age=5, metric_value=1.0),
            pb2.LoggerDataPoint(metric_name="train-loss", experiment_hash="h1", model_age=1, metric_value=float("inf")),
            # per-sample point: belongs to break_by_slices, not to the curve
            pb2.LoggerDataPoint(metric_name="train-loss", experiment_hash="h1", model_age=3,
                                metric_value=9.0, sample_id="7"),
        ])

    def GetMetaData(self, request, context):
        self._record("GetMetaData", request, context)
        rows = [pb2.DataRecord(sample_id=str(i), data_stats=[
            _stat("signals//train-loss", 0.25 * i), _stat("target", 1), _stat("tag:hard", "yes"),
            _stat("loss_nan", "nan"), _stat("_timing", "{}"),
            pb2.DataStat(name="image", type="bytes", thumbnail=b"\xff\xd8"),
        ]) for i in range(request.start_index, request.start_index + request.records_cnt)]
        return pb2.GetMetaDataResponse(success=True, all_metadata_names=["region"], grid_records=rows)

    def GetDataSamples(self, request, context):
        self._record("GetDataSamples", request, context)
        return pb2.DataSamplesResponse(success=True, view_count=40, total_count=100, is_subview=True)

    def GetDataSplits(self, request, context):
        self._record("GetDataSplits", request, context)
        return pb2.DataSplitsResponse(success=True, split_names=["train", "val"])

    def GetModelArchitecture(self, request, context):
        self._record("GetModelArchitecture", request, context)
        return pb2.ModelArchitectureResponse(
            success=True, model_name="Net", total_parameters=12, traced=True,
            nodes=[pb2.ModelGraphNode(id="fc", type="Linear", parameter_count=12,
                                      input_shape=[1, 3], output_shape=[1, 3])],
            edges=[pb2.ModelGraphEdge(source="@input", target="fc")])


class _BackendTestCase(unittest.TestCase):
    def setUp(self):
        self.servicer = _FakeExperimentService()
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        pb2_grpc.add_ExperimentServiceServicer_to_server(self.servicer, self.server)
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.client = ExperimentClient("127.0.0.1", self.port, auth_token="secret", timeout=10)

    def tearDown(self):
        self.client.close()
        self.server.stop(grace=None)

    def assert_read_only(self):
        called = {name for name, _, _ in self.servicer.calls}
        self.assertTrue(called <= _READ_ONLY_RPCS, called - _READ_ONLY_RPCS)


class ExperimentClientTests(_BackendTestCase):

    def test_experiment_state_reads_hyperparameters_and_current_run(self):
        state = self.client.get_experiment_state()
        self.assertEqual(state["hyperparameters"], {"learning_rate": 0.5, "experiment_name": "exp"})
        self.assertEqual(state["current_run"]["experiment_hash"], "h1")
        command = self.servicer.calls[0][1]
        self.assertTrue(command.get_hyper_parameters)
        self.assertFalse(command.HasField("hyper_parameter_change"))

    def test_curves_are_read_from_history_never_from_the_ui_queue(self):
        # request_full_history=False drains the queue the Studio plots poll.
        signals = self.client.list_signals()["signals"]
        history = self.client.get_signal_history(["train-loss"], max_points=50)
        requests = [req for name, req, _ in self.servicer.calls if name == "GetLatestLoggerData"]
        self.assertEqual(len(requests), 2)
        self.assertTrue(all(req.request_full_history for req in requests))
        self.assertEqual(list(requests[1].metric_names), ["train-loss"])

        self.assertIsNone(signals[0]["min"])  # NaN is not JSON
        curve = history["curves"][0]
        self.assertEqual([p["step"] for p in curve["points"]], [1, 5])  # sorted, per-sample point dropped
        self.assertIsNone(curve["points"][0]["value"])  # inf

    def test_empty_signal_list_is_refused_not_read_as_every_curve(self):
        with self.assertRaises(BackendUnavailable):
            self.client.get_signal_history([])
        self.assertEqual(self.servicer.calls, [])

    def test_max_points_is_capped(self):
        self.client.get_signal_history(["train-loss"], max_points=10 ** 6)
        request = self.servicer.calls[-1][1]
        self.assertEqual(request.max_points, 1000)

    def test_samples_page_the_current_view_without_binary_or_internal_columns(self):
        page = self.client.get_samples(start=2, count=2)
        self.assertEqual(page["view_count"], 40)
        self.assertTrue(page["is_filtered_view"])
        self.assertEqual([s["sample_id"] for s in page["samples"]], ["2", "3"])
        values = page["samples"][0]["values"]
        self.assertEqual(values, {"signals//train-loss": 0.5, "target": 1.0,
                                  "tag:hard": "yes", "loss_nan": "nan"})
        self.assertTrue(all(not isinstance(v, float) or math.isfinite(v) for v in values.values()))
        self.assert_read_only()

    def test_samples_columns_filter_and_count_cap(self):
        page = self.client.get_samples(count=10 ** 6, columns=["target"])
        self.assertEqual(page["samples"][0]["values"], {"target": 1.0})
        metadata_request = [req for name, req, _ in self.servicer.calls if name == "GetMetaData"][0]
        self.assertEqual(metadata_request.records_cnt, 200)

    def test_sample_columns_include_signals_and_tags(self):
        columns = self.client.list_sample_columns()["columns"]
        self.assertEqual(columns[0], "region")
        self.assertIn("signals//train-loss", columns)
        self.assertIn("tag:hard", columns)

    def test_architecture_and_splits(self):
        arch = self.client.get_model_architecture()
        self.assertEqual(arch["layers"][0]["id"], "fc")
        self.assertEqual(arch["edges"], [["@input", "fc"]])
        self.assertEqual(self.client.get_data_splits()["splits"], ["train", "val"])

    def test_every_call_carries_the_auth_token(self):
        self.client.list_runs()
        metadata = self.servicer.calls[0][2]
        self.assertEqual(metadata.get("authorization"), "Bearer secret")
        self.assertEqual(metadata.get("x-grpc-token"), "secret")

    def test_unreachable_backend_says_what_to_check(self):
        self.server.stop(grace=None)
        with self.assertRaises(BackendUnavailable) as caught:
            self.client.list_runs()
        self.assertIn("wl.serve", str(caught.exception))
        self.assertIn(str(self.port), str(caught.exception))


def _free_port():
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@unittest.skipUnless(importlib.util.find_spec("mcp"), "mcp SDK not installed")
class ServerTests(unittest.TestCase):
    """The MCP layer itself, called in-process (no stdio)."""

    def test_tools_are_annotated_read_only(self):
        import anyio
        from weightslab.mcp_server import build_server

        tools = anyio.run(build_server(lambda: None).list_tools)
        self.assertEqual(len(tools), 8)
        for tool in tools:
            hints = tool.annotations.model_dump(by_alias=True, exclude_none=True)
            self.assertEqual(hints.get("readOnlyHint"), True, tool.name)
            self.assertEqual(hints.get("destructiveHint"), False, tool.name)

    def test_backend_started_after_a_failed_call_is_reached_at_once(self):
        # gRPC backs off reconnecting a dead target (up to 2 min): the server
        # must drop that channel instead of failing until the backoff ends.
        import anyio
        from weightslab.mcp_server import build_server

        port = _free_port()
        made = []

        def factory():
            made.append(ExperimentClient("127.0.0.1", port, timeout=5))
            return made[-1]

        server = build_server(factory)

        async def call():
            return await server.call_tool("get_data_splits", {})

        for _ in range(3):  # the agent tries while training is not up yet
            with self.assertRaises(Exception) as caught:
                anyio.run(call)
            self.assertIn("wl.serve", str(caught.exception))

        backend = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
        pb2_grpc.add_ExperimentServiceServicer_to_server(_FakeExperimentService(), backend)
        backend.add_insecure_port(f"127.0.0.1:{port}")
        backend.start()
        try:
            self.assertIn("val", str(anyio.run(call)))
        finally:
            backend.stop(grace=None)
            made[-1].close()
        self.assertEqual(len(made), 4)  # one fresh channel after each unreachable call


def _weightslab_console_script():
    path = os.path.join(os.path.dirname(sys.executable), "weightslab")
    return path if os.path.isfile(path) else None


@unittest.skipUnless(_weightslab_console_script(), "weightslab console script not installed")
class StdioTests(_BackendTestCase):
    """`weightslab mcp` as an MCP client runs it: JSON-RPC lines on stdout only."""

    def setUp(self):
        try:
            import mcp  # noqa: F401
        except ImportError:
            self.skipTest("mcp SDK not installed (pip install 'weightslab[mcp]')")
        super().setUp()

    def test_stdout_carries_only_mcp_messages(self):
        env = {**os.environ, "GRPC_BACKEND_HOST": "127.0.0.1", "GRPC_BACKEND_PORT": str(self.port),
               "GRPC_TLS_ENABLED": "0", "WEIGHTSLAB_OPENCODE_AUTOINSTALL": "0"}
        env.pop("WEIGHTSLAB_SUPPRESS_BANNER", None)  # the banner must not reach stdout either
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "get_data_splits", "arguments": {}}},
        ]
        stderr = tempfile.TemporaryFile(mode="w+")  # never a pipe nobody reads: it could fill up
        proc = subprocess.Popen([_weightslab_console_script(), "mcp"], env=env, text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
        watchdog = threading.Timer(120, proc.kill)  # fail, never hang, if a reply never comes
        watchdog.start()
        try:
            for message in messages:
                proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()
            replies = {}
            while len(replies) < 3:
                line = proc.stdout.readline()
                if not line:
                    stderr.seek(0)
                    self.fail("stdout closed before every reply: " + stderr.read()[-3000:])
                reply = json.loads(line)  # raises on any non-JSON line (logs, banner)
                if "id" in reply:
                    replies[reply["id"]] = reply
        finally:
            watchdog.cancel()
            proc.kill()
            proc.communicate()
            stderr.close()

        tools = {tool["name"] for tool in replies[2]["result"]["tools"]}
        self.assertIn("get_samples", tools)
        result = replies[3]["result"]
        self.assertFalse(result.get("isError"))
        self.assertIn("val", json.dumps(result))
        self.assert_read_only()


if __name__ == "__main__":
    unittest.main()
