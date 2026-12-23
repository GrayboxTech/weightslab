"""A fake OpenCode **v2** server, the counterpart of ``fake_opencode.py`` (v1).

Routes, payloads and event sequences were captured from ``opencode serve``
2.6.7 answering through a local model. Two of its habits matter most here,
because both broke the v1 client: it refuses requests without its password, and
it answers any path outside its API with 200 and an HTML page.
"""

import base64
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SESSION = "ses_1"


def _event(kind, **data):
    return {"id": "evt_1", "created": 5, "type": kind, "data": {"sessionID": SESSION, **data}}


def text_turn(*deltas, message="msg_1"):
    """The events of a turn that answers with plain text."""
    ids = {"assistantMessageID": message}
    return [
        _event("session.execution.started"),
        _event("session.step.started", **ids, agent="build", started=1,
               model={"id": "m1", "providerID": "fake"}),
        _event("session.text.started", **ids, ordinal=0),
        *[_event("session.text.delta", **ids, ordinal=0, delta=d) for d in deltas],
        _event("session.text.ended", **ids, ordinal=0, text="".join(deltas)),
        _event("session.step.ended", **ids, finish="stop", cost=0,
               tokens={"input": 11, "output": 7, "reasoning": 0, "cache": {"read": 3, "write": 0}}),
        _event("session.execution.succeeded"),
    ]


def failed_turn(message):
    return [_event("session.execution.started"),
            _event("session.execution.failed", error={"type": "provider.invalid-request", "message": message})]


class FakeOpencodeV2:
    """Same use as ``FakeOpencode``: ``with FakeOpencodeV2(password="x") as server``."""

    def __init__(self, password="secret"):
        self.password = password
        self.script = text_turn("Hello ", "v2.")
        self.config = [{"type": "document", "path": "opencode.json",
                        "info": {"model": {"providerID": "fake", "model": "m1"}}}]
        self.messages = []
        #: (method, path, body) of every authorized API call.
        self.requests = []
        self._streams = []  # one queue per open event stream
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self))

    @property
    def base_url(self):
        return "http://127.0.0.1:%d" % self._server.server_address[1]

    def bodies(self, method, path):
        return [b for m, p, b in self.requests if (m, p) == (method, path)]

    def emit(self, event):
        for stream in list(self._streams):
            stream.put(event)

    def __enter__(self):
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_exc):
        self.emit(None)
        self._server.shutdown()
        self._server.server_close()


def _make_handler(state):
    expected = "Basic " + base64.b64encode(f"opencode:{state.password}".encode()).decode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _send(self, status, payload=None, ctype="application/json"):
            data = b"" if payload is None else (
                payload.encode() if isinstance(payload, str) else json.dumps(payload).encode())
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _handle(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            path = self.path.split("?")[0]
            if not path.startswith("/api/"):
                self._send(200, "<!doctype html><html></html>", "text/html; charset=utf-8")
                return
            if self.headers.get("Authorization") != expected:
                self._send(401, {"_tag": "UnauthorizedError", "message": "Authentication required"})
                return
            state.requests.append((self.command, path, body))
            session = f"/api/session/{SESSION}"
            where = {"location": {"directory": "/ws"}}
            replies = {
                "GET /api/info": {"version": "2.6.7", "pid": 1, "urls": [], "paths": {"tmp": "/tmp"}},
                "GET /api/config": state.config,
                "GET /api/model": {**where, "data": [
                    {"id": "m1", "providerID": "fake", "enabled": True, "limit": {"context": 9, "output": 2}},
                    {"id": "off", "providerID": "fake", "enabled": False, "limit": {}}]},
                "GET /api/provider": {**where, "data": [{"id": "fake", "name": "Fake"}]},
                "GET /api/model/default": {**where, "data": {"id": "m1", "providerID": "fake"}},
                "POST /api/session": {"data": {
                    "id": SESSION, "title": (body or {}).get("title"),
                    "location": (body or {}).get("location") or {"directory": "/ws"}, "time": {"created": 1}}},
                f"GET {session}/message": {"data": state.messages, "cursor": {}},
                f"POST {session}/prompt": {"data": {"id": "msg_u"}},
                f"POST {session}/interrupt": {"interrupted": True},
            }
            key = f"{self.command} {path}"
            if path == "/api/event":
                self._stream()
            elif key in (f"PATCH {session}", f"POST {session}/model", f"DELETE {session}"):
                self._send(204)
            elif key in replies:
                self._send(200, replies[key])
                if path.endswith("/prompt"):
                    for event in state.script:
                        state.emit(event)
            else:
                self._send(404, {"_tag": "NotFound"})

        do_GET = do_POST = do_PATCH = do_DELETE = _handle

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = queue.Queue()
            state._streams.append(events)
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    event = events.get()
                    if event is None:
                        return
                    self.wfile.write(f"event: message\ndata: {json.dumps(event)}\n\n".encode())
                    self.wfile.flush()
            except OSError:
                pass  # the reader is done
            finally:
                state._streams.remove(events)

    return Handler
