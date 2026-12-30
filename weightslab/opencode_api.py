"""One wire for both OpenCode server APIs (v1 and v2).

OpenCode 2 kept the ``opencode serve`` command but replaced the HTTP API: every
route moved under ``/api/*``, prompts return as soon as they are queued, events
have new names, and the server always wants a password. Its web app also answers
any unknown path with ``200`` and an HTML page, so a v1 client does not even get
a clean error from it.

The rest of weightslab speaks the v1 shapes. This module keeps it that way:
:func:`open_request` takes a v1 path and body and returns a v1-shaped response,
whichever version answers at ``base_url``. Against v1 it only forwards; against
v2 it translates the few routes weightslab uses. ``weights_studio``'s
``src/landing/agent/opencodeV2.ts`` is the same translation for the browser:
keep the two in step.

Stdlib only, like ``ui/server.py`` which uses it.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator, NamedTuple, Optional
from urllib.parse import quote, urlsplit

_LOGGER = logging.getLogger(__name__)

#: Set by the user for a password-protected server they run themselves
#: (OpenCode's own variable name; the server reads the same one).
PASSWORD_ENV_VAR = "OPENCODE_SERVER_PASSWORD"
USERNAME = "opencode"

# v2 lists its models from a snapshot that is empty for a moment after start.
_MODELS_SETTLE_SECONDS = 4.0

# v2 renamed the tools; the UI labels them by their v1 names.
_TOOL_NAMES = {"shell": "bash", "subagent": "task"}


class Probe(NamedTuple):
    """What answers at a base URL. ``version`` is 1, 2, or 0 for nothing."""

    version: int
    authorized: bool = True

    @property
    def ok(self) -> bool:
        return self.version > 0 and self.authorized


# --------------------------------------------------------------------------- #
# Local state: passwords of servers weightslab started, and the shared model
# --------------------------------------------------------------------------- #

_state_lock = threading.Lock()


def _state_path() -> Path:
    """In the user's home, never in the experiment directory: it holds server
    passwords, and experiment directories get shared."""
    return Path.home() / ".weightslab" / "opencode_state.json"


def _read_state() -> dict:
    try:
        data = json.loads(_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _update_state(**changes: Any) -> bool:
    path = _state_path()
    with _state_lock:
        state = _read_state()
        state.update(changes)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f)
            os.replace(tmp, path)
            return True
        except OSError as exc:
            _LOGGER.debug("Could not write %s: %s", path, exc)
            return False


def _clean(base_url: str) -> str:
    return base_url.rstrip("/")


def remember_password(base_url: str, password: str) -> None:
    """Keep the password of a server weightslab started, so the other process
    that adopts it through the lock file can use it too."""
    servers = _read_state().get("servers")
    servers = dict(servers) if isinstance(servers, dict) else {}
    servers[_clean(base_url)] = password
    # Ports get reused: only the latest few servers can still be alive.
    _update_state(servers=dict(list(servers.items())[-8:]))


def password_for(base_url: str) -> Optional[str]:
    """The password to send to ``base_url``, or None.

    ``OPENCODE_SERVER_PASSWORD`` goes only to ``OPENCODE_URL`` or this machine:
    a URL can also come from a lock file inside an experiment directory
    somebody else made.
    """
    base = _clean(base_url)
    servers = _read_state().get("servers")
    if isinstance(servers, dict) and servers.get(base):
        return str(servers[base])
    env = os.environ.get(PASSWORD_ENV_VAR, "")
    if env and (base == _clean(os.environ.get("OPENCODE_URL", "").strip())
                or urlsplit(base).hostname in ("127.0.0.1", "localhost", "::1")):
        return env
    return None


def mark_signed_in() -> None:
    _update_state(signed_in=True)


def signed_in() -> bool:
    """Whether `weightslab agent init` completed a login on this machine."""
    return _read_state().get("signed_in") is True


def auth_headers(base_url: str) -> dict:
    password = password_for(base_url)
    if not password:
        return {}
    token = base64.b64encode(f"{USERNAME}:{password}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


# --------------------------------------------------------------------------- #
# Version detection
# --------------------------------------------------------------------------- #

_versions: dict = {}


def _raw(base_url: str, path: str, method: str = "GET", body: Any = None,
         headers: Optional[dict] = None, timeout: float = 30.0):
    all_headers = {"Content-Type": "application/json"} if body is not None else {}
    all_headers.update(auth_headers(base_url))
    all_headers.update(headers or {})
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(_clean(base_url) + path, data=data, headers=all_headers, method=method)
    return urllib.request.urlopen(req, timeout=timeout)


def _raw_json(base_url: str, path: str, **kwargs: Any) -> Any:
    with _raw(base_url, path, **kwargs) as resp:
        raw = resp.read().decode("utf-8", "replace")
    return json.loads(raw) if raw.strip() else None


def _probe_path(base_url: str, path: str, timeout: float) -> str:
    """"json", "denied" (wants another password) or "" (not this API)."""
    try:
        with _raw(base_url, path, timeout=timeout) as resp:
            # Both versions serve their web app, as 200 text/html, on any path
            # their API does not know.
            is_page = "text/html" in str(resp.headers.get("Content-Type") or "")
            return "json" if 200 <= int(resp.status) < 300 and not is_page else ""
    except urllib.error.HTTPError as exc:
        return "denied" if exc.code == 401 else ""
    except Exception:  # noqa: BLE001 - nothing (usable) is listening
        return ""


def probe(base_url: str, timeout: float = 1.5) -> Probe:
    """Which OpenCode API answers at ``base_url``, and does it accept us?"""
    v1 = _probe_path(base_url, "/global/health", timeout)
    if v1 == "json":
        result = Probe(1)
    else:
        v2 = _probe_path(base_url, "/api/info", timeout)
        if v2 == "json":
            result = Probe(2)
        elif v1 == "denied":
            result = Probe(1, authorized=False)
        elif v2 == "denied":
            result = Probe(2, authorized=False)
        else:
            result = Probe(0)
    if result.version:
        _versions[_clean(base_url)] = result.version
    else:
        _versions.pop(_clean(base_url), None)
    return result


def api_version(base_url: str) -> int:
    """1 or 2. Defaults to 1 when nothing answers, so that the caller's own
    request is what reports the failure."""
    return _versions.get(_clean(base_url)) or probe(base_url).version or 1


# --------------------------------------------------------------------------- #
# The v1-shaped entry point
# --------------------------------------------------------------------------- #

class _Response:
    """The part of ``http.client.HTTPResponse`` callers use, over ready bytes."""

    def __init__(self, payload: Any, status: int = 200) -> None:
        self.status = status
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def close(self) -> None:
        pass

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_exc: Any) -> None:
        pass


def open_request(base_url: str, path: str, method: str = "GET", body: Optional[dict] = None,
                 headers: Optional[dict] = None, timeout: float = 30.0):
    """``urlopen`` for a v1 route, whichever version the server speaks.

    Raises what ``urlopen`` raises. ``GET /event`` returns an iterable of SSE
    lines carrying v1 events.
    """
    if api_version(base_url) == 1:
        if path == "/session" and body:  # v1 works where the server was started
            body = {k: v for k, v in body.items() if k != "directory"}
        try:
            return _raw(base_url, path, method=method, body=body, headers=headers, timeout=timeout)
        except urllib.error.HTTPError:
            raise
        except urllib.error.URLError:
            # Gone, or restarted as another version: look again next time.
            _versions.pop(_clean(base_url), None)
            raise
    try:
        return _open_v2(base_url, path, method, body, timeout)
    except urllib.error.HTTPError:
        raise
    except urllib.error.URLError:
        _versions.pop(_clean(base_url), None)
        raise


def _open_v2(base_url: str, path: str, method: str, body: Optional[dict], timeout: float):
    body = body or {}

    def call(target: str, verb: str = "GET", payload: Any = None) -> Any:
        return _raw_json(base_url, "/api" + target, method=verb, body=payload, timeout=timeout)

    if path == "/event":
        stream = _raw(base_url, "/api/event", headers={"Accept": "text/event-stream"}, timeout=timeout)
        return _EventStream(stream)
    if path == "/config":
        if method == "GET":
            return _Response({"model": _shared_model(call("/config"))})
        return _Response(_share_model(body.get("model"), call("/config")))
    if path == "/global/config" and method == "PATCH":
        return _Response(_share_model(body.get("model"), call("/config")))
    if path == "/config/providers":
        return _Response(_providers(call))
    if path == "/session" and method == "POST":
        payload: dict = {"title": body.get("title")}
        if body.get("directory"):
            payload["location"] = {"directory": body["directory"]}
        rules = _session_permissions(call("/config"))
        if rules:
            payload["permissions"] = rules
        return _Response(session_to_v1(call("/session", "POST", payload)["data"]))

    match = re.fullmatch(r"/session/([^/]+)(?:/(message|abort))?", path)
    if match:
        session = f"/session/{match.group(1)}"
        action = match.group(2)
        if action is None and method == "DELETE":
            call(session, "DELETE")
            return _Response(True)
        if action == "abort":
            call(f"{session}/interrupt", "POST", {})
            return _Response(True)
        if action == "message" and method == "GET":
            return _Response(messages_to_v1(_all_messages(call, session), match.group(1)))
        if action == "message" and method == "POST":
            _prompt(call, session, body)
            return _Response({})
    raise ValueError(f"OpenCode v2: no translation for {method} {path}")


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #

def _config_model(documents: Any) -> Optional[str]:
    """The model named by the server's config files (highest priority last)."""
    found = None
    for doc in documents if isinstance(documents, list) else []:
        model = ((doc or {}).get("info") or {}).get("model") if isinstance(doc, dict) else None
        if isinstance(model, dict) and model.get("providerID") and model.get("model"):
            found = f"{model['providerID']}/{model['model']}"
        elif isinstance(model, str) and "/" in model:
            found = model.split("#", 1)[0]  # "provider/model#variant"
    return found


def _shared_model(documents: Any) -> Optional[str]:
    """The model every weightslab surface uses.

    v1 kept it in OpenCode's config through ``PATCH /global/config``. The v2 API
    cannot write it, so the pick lives in weightslab's own state, next to what
    the config said at that time: a model changed in OpenCode's config since
    then is the newer choice, and wins.
    """
    configured = _config_model(documents)
    pick = _read_state().get("model")
    if isinstance(pick, dict) and pick.get("model") and pick.get("over") == configured:
        return str(pick["model"])
    return configured


def _share_model(model: Any, documents: Any) -> dict:
    if isinstance(model, str) and "/" in model:
        _update_state(model={"model": model, "over": _config_model(documents)})
    return {"model": _shared_model(documents)}


def _session_permissions(documents: Any) -> list:
    """v1 asks before touching files outside the workspace; v2 allows it unless
    told otherwise. Keep asking, except where the user's own config decides."""
    for doc in documents if isinstance(documents, list) else []:
        rules = ((doc or {}).get("info") or {}).get("permissions") if isinstance(doc, dict) else None
        for rule in rules if isinstance(rules, list) else []:
            if isinstance(rule, dict) and rule.get("action") == "external_directory":
                return []
    return [{"action": "external_directory", "resource": "*", "effect": "ask"}]


def _providers(call: Any) -> dict:
    """``GET /config/providers``: the usable models, by provider."""
    deadline = time.monotonic() + _MODELS_SETTLE_SECONDS
    while True:
        models = [m for m in (call("/model") or {}).get("data") or [] if m.get("enabled", True)]
        if models or time.monotonic() > deadline:
            break
        time.sleep(0.5)
    names = {p.get("id"): p.get("name") for p in (call("/provider") or {}).get("data") or []}
    providers: dict = {}
    for model in models:
        pid = str(model.get("providerID"))
        entry = providers.setdefault(pid, {"id": pid, "name": names.get(pid) or pid, "models": {}})
        entry["models"][str(model.get("id"))] = {"id": model.get("id"), "limit": model.get("limit")}
    default = (call("/model/default") or {}).get("data") or {}
    return {
        "providers": list(providers.values()),
        "default": {default["providerID"]: default["id"]} if default.get("id") else {},
    }


def _prompt(call: Any, session: str, body: dict) -> None:
    """v1 sets the model and the tools on each message, v2 on the session."""
    tools = body.get("tools")
    if isinstance(tools, dict) and any(value is False for value in tools.values()):
        # A caller that turns the mutating tools off wants a text answer. v2
        # has more ways to act (code mode, subagents...), so none is left on.
        call(session, "PATCH", {"permissions": [{"action": "*", "resource": "*", "effect": "deny"}]})
    model = body.get("model")
    if isinstance(model, dict) and model.get("modelID"):
        call(f"{session}/model", "POST",
             {"model": {"providerID": model.get("providerID"), "id": model["modelID"]}})
    text, files = [], []
    for part in body.get("parts") or []:
        if part.get("type") == "text":
            text.append(str(part.get("text") or ""))
        elif part.get("type") == "file":
            files.append({"uri": part.get("url"), "name": part.get("filename")})
    payload: dict = {"text": "\n\n".join(text)}
    if files:
        payload["files"] = files
    call(f"{session}/prompt", "POST", payload)


def _all_messages(call: Any, session: str) -> list:
    messages: list = []
    cursor = None
    for _ in range(50):
        query = f"cursor={quote(cursor, safe='')}" if cursor else "order=asc"
        page = call(f"{session}/message?limit=200&{query}") or {}
        batch = page.get("data") or []
        messages.extend(batch)
        cursor = (page.get("cursor") or {}).get("next")
        if not cursor or len(batch) < 200:
            break
    return messages


# --------------------------------------------------------------------------- #
# Payloads
# --------------------------------------------------------------------------- #

def session_to_v1(info: dict) -> dict:
    return {
        "id": info.get("id"),
        "title": info.get("title"),
        "directory": (info.get("location") or {}).get("directory"),
        "parentID": info.get("parentID"),
        "time": info.get("time") or {},
    }


def _error_to_v1(error: Any) -> dict:
    error = error if isinstance(error, dict) else {}
    return {"name": error.get("type") or "Error", "data": {"message": error.get("message") or ""}}


def _output_text(content: Any) -> str:
    return "".join(str(item.get("text") or "") for item in content or []
                   if isinstance(item, dict) and item.get("type") == "text")


def _part(session_id: str, message_id: str, key: str, **fields: Any) -> dict:
    return {"id": f"{message_id}:{key}", "messageID": message_id, "sessionID": session_id, **fields}


def _tool_part(session_id: str, message_id: str, call_id: str, name: str, state: dict) -> dict:
    return _part(session_id, message_id, call_id, type="tool", callID=call_id,
                 tool=_TOOL_NAMES.get(name, name), state=state)


def messages_to_v1(messages: list, session_id: str) -> list:
    """``GET /session/{id}/message``: ``[{info, parts}]``. Part ids match the
    ones :class:`_EventTranslator` gives the same parts live."""
    result = []
    for msg in messages:
        kind, mid = msg.get("type"), str(msg.get("id"))
        info: dict = {"id": mid, "sessionID": session_id, "time": msg.get("time") or {}}
        parts: list = []
        if kind == "user":
            info["role"] = "user"
            parts.append(_part(session_id, mid, "text:0", type="text", text=msg.get("text") or ""))
        elif kind == "assistant":
            model = msg.get("model") or {}
            info.update(role="assistant", modelID=model.get("id"), providerID=model.get("providerID"))
            for key in ("tokens", "finish", "cost"):
                if msg.get(key) is not None:
                    info[key] = msg[key]
            if msg.get("error"):
                info["error"] = _error_to_v1(msg["error"])
            counts = {"text": 0, "reasoning": 0}
            for item in msg.get("content") or []:
                ctype = item.get("type")
                if ctype in counts:
                    parts.append(_part(session_id, mid, f"{ctype}:{counts[ctype]}",
                                       type=ctype, text=item.get("text") or ""))
                    counts[ctype] += 1
                elif ctype == "tool":
                    parts.append(_tool_part(session_id, mid, str(item.get("id")),
                                            str(item.get("name")), _tool_state(item)))
        else:
            continue  # model switches, idle marks...: v1 has no message for them
        result.append({"info": info, "parts": parts})
    return result


def _tool_state(item: dict) -> dict:
    state, times = item.get("state") or {}, item.get("time") or {}
    status = state.get("status")
    out: dict = {
        "status": "pending" if status == "streaming" else status,
        "input": state.get("input") if isinstance(state.get("input"), dict) else {},
        "metadata": state.get("metadata") or {},
        "time": {"start": times.get("ran") or times.get("created"), "end": times.get("completed")},
    }
    if status == "completed":
        out["output"] = _output_text(state.get("content"))
    elif status == "error":
        out["error"] = str((state.get("error") or {}).get("message") or "")
    return out


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #

class _EventTranslator:
    """v2 events to v1 events, one stream's worth of state.

    v2 sends deltas, v1 the whole part each time, so the text and the tool
    calls in progress are kept here.
    """

    def __init__(self) -> None:
        self._text: dict = {}
        self._tools: dict = {}

    def translate(self, event: dict) -> list:
        kind = str(event.get("type") or "")
        data = event.get("data") or {}
        sid = data.get("sessionID")
        mid = str(data.get("assistantMessageID") or "")

        if kind == "session.created":
            return [_event("session.created", info=session_to_v1({**data, "id": sid}))]
        if kind == "session.step.started":
            model = data.get("model") or {}
            return [_event("message.updated", info={
                "id": mid, "sessionID": sid, "role": "assistant",
                "modelID": model.get("id"), "providerID": model.get("providerID"),
                "time": {"created": data.get("started")}})]
        if kind == "session.step.ended":
            for key in [k for k in self._text if k[0] == mid]:
                del self._text[key]
            return [_event("message.updated", info={
                "id": mid, "sessionID": sid, "role": "assistant",
                "tokens": data.get("tokens"), "finish": data.get("finish")})]

        match = re.fullmatch(r"session\.(text|reasoning)\.(started|delta|ended)", kind)
        if match:
            ctype, step = match.groups()
            key = (mid, f"{ctype}:{data.get('ordinal') or 0}")
            if step == "delta":
                self._text[key] = self._text.get(key, "") + str(data.get("delta") or "")
            else:
                self._text[key] = str(data.get("text") or "")
            return [_event("message.part.updated",
                           part=_part(sid, mid, key[1], type=ctype, text=self._text[key]))]

        if kind.startswith("session.tool."):
            return self._tool(kind[len("session.tool."):], event, data, sid, mid)

        if kind in ("session.execution.succeeded", "session.execution.interrupted"):
            return [_event("session.idle", sessionID=sid)]
        if kind == "session.execution.failed":
            return [_event("session.error", sessionID=sid, error=_error_to_v1(data.get("error")))]
        return []

    def _tool(self, step: str, event: dict, data: dict, sid: Any, mid: str) -> list:
        call_id = str(data.get("id"))
        if step == "input.started":
            self._tools[call_id] = (str(data.get("name") or "tool"), {"status": "pending", "input": {}})
        name, state = self._tools.get(call_id, ("tool", {"status": "pending", "input": {}}))
        if step == "called":
            state = {**state, "status": "running", "input": data.get("input") or {},
                     "time": {"start": event.get("created")}}
        elif step in ("success", "failed"):
            state = {**state, "metadata": data.get("metadata") or {},
                     "time": {**(state.get("time") or {}), "end": event.get("created")}}
            if step == "success":
                state.update(status="completed", output=_output_text(data.get("content")))
            else:
                state.update(status="error", error=str((data.get("error") or {}).get("message") or ""))
        elif step != "input.started":
            return []
        if step in ("success", "failed"):
            self._tools.pop(call_id, None)
        else:
            self._tools[call_id] = (name, state)
        return [_event("message.part.updated", part=_tool_part(sid, mid, call_id, name, state))]


def _event(kind: str, **properties: Any) -> dict:
    return {"type": kind, "properties": properties}


class _EventStream:
    """The v2 SSE stream, iterated as v1 SSE lines."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def close(self) -> None:
        self._stream.close()

    def __iter__(self) -> Iterator[bytes]:
        translator = _EventTranslator()
        data: list = []
        for raw in self._stream:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
                continue
            if line == "" and data:
                payload, data = "\n".join(data), []
                try:
                    events = translator.translate(json.loads(payload))
                except (ValueError, TypeError, AttributeError):
                    events = []
                for event in events:
                    yield b"data: " + json.dumps(event).encode("utf-8") + b"\n"
                    yield b"\n"
            # Callers check their deadline on each line: always give them one.
            yield b": \n"
