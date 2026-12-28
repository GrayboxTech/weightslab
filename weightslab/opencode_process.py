"""Cross-process discovery/spawn for a single OpenCode server per workspace.

Two independent things in this codebase each want a local ``opencode serve``
process rooted at an experiment directory: ``weightslab/ui/server.py``'s
``_OpencodeSession`` (backing the browser landing-page chat and ``/loop``
jobs) and ``trainer/services/agent/agent.py``'s ``DataManipulationAgent``
(the backend SDK agent, reached via the gRPC query bar). Historically the
only way to make them share ONE server instead of each spawning its own was
a human manually exporting ``OPENCODE_URL`` into both processes' environments
before starting either -- fragile in practice (a new terminal tab doesn't
inherit anything exported in another one, especially on Windows), and it did
nothing for the "whichever starts first" case: env vars can't be pushed
backwards in time into a process that already started.

This module adds a second, automatic handoff for that case: a small JSON
lock file dropped in the experiment's own workspace directory recording
which URL a live server is already answering on. Whichever side needs a
server first spawns one and writes the file; whichever side comes second
finds the file, health-checks the URL it names, and adopts it instead of
spawning a duplicate. The workspace directory is *already* the one thing
both sides independently agree on (``weightslab start <dir>`` and a training
script configured with ``root_log_dir=os.environ["WEIGHTSLAB_ROOT_LOG_DIR"]``
point at the exact same directory by construction), so it needs no new
coordination from the user -- unlike the env var, which needed the same
value typed into two separate shells.

``OPENCODE_URL`` remains the explicit override it always was and is checked
first here too: an operator who has deliberately pointed both sides at a
specific address (CI, a shared dev server, ...) still wins outright.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Optional

from weightslab import opencode_api, opencode_binary

_LOGGER = logging.getLogger(__name__)

# Generous: a cold `npx` run downloads the package before the server binds.
OPENCODE_START_TIMEOUT = 45.0

# The port a fresh spawn asks for BEFORE falling back to an OS-assigned one.
# 4096 is OpenCode's own documented default, which makes it the one port worth
# preferring: it is what `opencode serve` with no --port binds, and what
# weights_studio's opencodeClient.ts already falls back to when nothing tells
# the page otherwise (DEFAULT_BASE_URL there).
#
# Preferring a FIXED port rather than always taking a random one is what makes
# the browser side reachable in the setups where it isn't automatic -- a remote
# machine reached over SSH, a container, a VS Code Remote workspace. The page
# does not proxy through this server; it fetches the agent server directly at
# `http://127.0.0.1:<port>`, so that port has to be forwarded/published on its
# own, and a port that changes on every restart can never be forwarded once and
# left alone. Random is still the fallback, so a second experiment on the same
# machine (or anything else already holding 4096) keeps working untouched.
DEFAULT_OPENCODE_PORT = 4096

# Escape hatch for a machine where 4096 is spoken for by something permanent,
# or where a specific port is the one that happens to be forwarded/published.
PORT_ENV_VAR = "WEIGHTSLAB_OPENCODE_PORT"

# Host the spawned OpenCode server BINDS to. Loopback by default -- the server
# has filesystem access and must never be reachable off the machine on a normal
# local run. But in a container reached over an SSH tunnel / published port, the
# browser's request arrives on the container's network interface, not its
# loopback, so a 127.0.0.1-only bind is refused. Setting this to 0.0.0.0 (done
# in the weightslab dev container) lets the published port reach it. Only the
# BIND host changes; the URL handed to the browser stays 127.0.0.1 (which the
# tunnel maps), so this never widens what address the page is told to use.
HOST_ENV_VAR = "WEIGHTSLAB_OPENCODE_HOST"
DEFAULT_OPENCODE_HOST = "127.0.0.1"

# Dropped directly in the workspace directory, next to (and alongside) the
# AGENTS.md the landing-page agent already seeds there -- same "lives with
# the experiment" reasoning, and it means deleting/moving the experiment
# directory cleans this up too, with nothing to remember to do separately.
LOCK_FILENAME = ".wl_opencode.json"

# Seeded into a workspace before any OpenCode server is pointed at it. Both
# ship inside the package (pyproject.toml package-data) and are copied
# verbatim:
#
#   AGENTS.md      the weightslab integration reference. OpenCode loads a
#                  project-root AGENTS.md into the session context on its own
#                  (opencode.ai/docs/rules), and every spawn below uses
#                  cwd=workspace_dir, so this is what puts it in front of both
#                  chat surfaces -- including the /loop agent, which never
#                  fetches it over HTTP the way the landing chat can.
#   opencode.json  project config, found in that same directory
#                  (opencode.ai/docs/config: OpenCode "first looks for a
#                  config file in the current directory"). It names AGENTS.md
#                  in `instructions`, so the reference is declared explicitly
#                  rather than left to an auto-load traversal that depends on
#                  cwd and on locating a git root.
#
# Lives here rather than in ui/server.py because BOTH spawn paths need it and
# only one of them goes through the UI server: the backend SDK agent reaches
# resolve_or_spawn_opencode directly (OpenCodeChat._ensure_reachable), and a
# workspace it warms up first must not be left without them.
WORKSPACE_SEED_FILES = ("AGENTS.md", "opencode.json")


def _packaged_file(filename: str) -> Optional[Path]:
    """Locate a seed file shipped with the package.

    The package directory is what a `pip install` actually ships; the repo
    root is a checkout-only fallback for anything not (yet) moved inside.
    """
    here = Path(__file__).resolve()
    for candidate in (here.parent / filename, here.parents[1] / filename):
        if candidate.is_file():
            return candidate
    return None


def _default_shell() -> Optional[str]:
    """The shell OpenCode's exec tool should use in a seeded workspace, picked
    from what this machine actually has -- not left to OpenCode's own
    auto-discovery.

    On Windows that auto-discovery has picked inconsistently between
    cmd.exe, PowerShell and Git Bash depending on what happens to be on
    PATH (OpenCode issue #16479: its bash-tool prompt doesn't tell the model
    which shell it landed in), which is exactly what produced a live session
    retrying `sleep`/`cat`/`ps aux`, then `type`, across several failed
    turns before giving up on guessing. Every spawn in this module uses
    cwd=workspace_dir on THIS host (see resolve_or_spawn_opencode), so
    ``os.name`` here is authoritative for what the exec tool will run on --
    pinning it via opencode.json's ``shell`` key turns that guess into a
    stated fact the preamble can hand the model outright.

    POSIX already gets a sensible default (zsh/bash) from OpenCode itself
    with no observed mismatch, so only Windows needs pinning here.
    """
    if os.name != "nt":
        return None
    return "pwsh" if shutil.which("pwsh") else "powershell"


def _seed_opencode_config(source: Path, target: Path) -> None:
    """Copy opencode.json, pinning ``shell`` to _default_shell()'s answer.

    Parsed and re-serialized rather than byte-copied like AGENTS.md: the
    shipped template is deliberately platform-agnostic (checked into one
    repo, built on any OS), and the ``shell`` value can only be decided on
    the machine actually running this seed.
    """
    with open(source, "r", encoding="utf-8") as f:
        config = json.load(f)
    shell = _default_shell()
    if shell:
        config["shell"] = shell
    with open(target, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")


def ensure_workspace_agent_files(workspace_dir: str) -> None:
    """Copy WORKSPACE_SEED_FILES into ``workspace_dir`` if absent.

    Never overwrites: an existing AGENTS.md or opencode.json may be the
    user's OWN project instructions/config, which are not ours to replace.
    Best-effort per file, so one missing from the install or one unwritable
    target can't stop the other from being seeded.
    """
    for filename in WORKSPACE_SEED_FILES:
        target = Path(workspace_dir) / filename
        if target.exists():
            continue
        source = _packaged_file(filename)
        if source is None:
            continue
        try:
            if filename == "opencode.json":
                _seed_opencode_config(source, target)
            else:
                shutil.copyfile(source, target)
        except OSError:
            _LOGGER.debug("Could not seed %s into %s", filename, workspace_dir)


def shell_platform_note() -> dict:
    """Describe the exec-tool shell pinned by ensure_workspace_agent_files(),
    for server.py to hand to the browser (``/agent-server/start``'s response)
    so the landing-chat preamble can state the fact outright instead of
    hedging "if you're on Windows..." -- see _default_shell()'s docstring
    for why that hedge produced retry-guessing in practice. ``{"platform":
    "posix"}`` when nothing is pinned (this machine already gets a sensible
    default from OpenCode itself).
    """
    shell = _default_shell()
    if shell:
        return {"platform": "windows", "shell": shell}
    return {"platform": "posix"}

# Applied whenever this module spawns a fresh server with no browser Origin
# to base --cors on (the backend SDK agent has no such thing -- it never
# talks to OpenCode from a browser). These are the same origins `npm run
# agent`/`weightslab start` already treat as the standard dev/prod pair
# (localhost and 127.0.0.1, both the Vite dev port and weightslab's own
# default), so a browser landing-page chat that adopts this server later via
# the lock file is very likely covered without needing its own spawn at all.
# OpenCode's CORS list is fixed at process start, so this is a best-effort
# hedge, not a guarantee, for a workspace served on some other port.
DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:8080", "http://127.0.0.1:8080",
)


def lock_path(workspace_dir: str) -> Path:
    return Path(workspace_dir) / LOCK_FILENAME


def machine_lock_path() -> Path:
    """Machine-wide fallback lock, for sides that do NOT share a workspace.

    The per-workspace lock is the rendezvous when both halves agree on a
    directory — `weightslab start <dir>` and a backend whose
    WEIGHTSLAB_ROOT_LOG_DIR is that same dir. They frequently do not: the UI
    server generates its own workspace when started without one, while the
    training backend falls back to its cwd. Each then found no lock, spawned
    its OWN OpenCode, and the two sides ran different models with no error
    anywhere — the studio's model picker wrote one server's config while the
    backend read the other's.

    Machine-wide rather than per-user-per-project on purpose: OpenCode is a
    single local server by design, and OPENCODE_URL still overrides for anyone
    who genuinely wants several.
    """
    return Path.home() / ".weightslab" / LOCK_FILENAME


def read_lock(workspace_dir: str) -> Optional[dict]:
    try:
        with open(lock_path(workspace_dir), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("url"):
        return None
    return data


def read_machine_lock() -> Optional[dict]:
    """The machine-wide lock, or None when absent/unreadable."""
    try:
        with open(machine_lock_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("url"):
        return None
    return data


def write_lock(workspace_dir: str, url: str, pid: Optional[int] = None) -> None:
    payload = {"url": url, "pid": pid}
    # Publish machine-wide too, so a side that does not share this workspace
    # can still find this server instead of spawning a second one.
    try:
        machine = machine_lock_path()
        os.makedirs(machine.parent, exist_ok=True)
        with open(machine, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except OSError:
        _LOGGER.debug("Could not write the machine-wide OpenCode lock")
    try:
        os.makedirs(workspace_dir, exist_ok=True)
        with open(lock_path(workspace_dir), "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except OSError:
        # Best-effort: a later caller simply won't find this server via the
        # lock file and will spawn its own instead. Not worth failing the
        # caller's own successful spawn over a write it doesn't need for
        # itself.
        _LOGGER.warning("Could not write OpenCode lock file under %s", workspace_dir)


def opencode_bind_host() -> str:
    """Host the spawned OpenCode server binds to (``--hostname``).

    ``WEIGHTSLAB_OPENCODE_HOST`` overrides the loopback default -- set it to
    ``0.0.0.0`` so a container's published port / an SSH tunnel can reach the
    server. Distinct from the URL reported to the browser, which stays
    ``127.0.0.1`` on purpose (see HOST_ENV_VAR).
    """
    return os.environ.get(HOST_ENV_VAR, "").strip() or DEFAULT_OPENCODE_HOST


def default_opencode_port() -> int:
    """The port a fresh spawn asks for first -- DEFAULT_OPENCODE_PORT unless
    WEIGHTSLAB_OPENCODE_PORT overrides it. A malformed or out-of-range value is
    reported and ignored rather than raising: it should not be able to stop a
    server from starting at all, and silently swallowing it would leave the
    operator wondering why the port they set is not the one in use."""
    raw = os.environ.get(PORT_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_OPENCODE_PORT
    try:
        value = int(raw)
    except ValueError:
        _LOGGER.warning("Ignoring %s=%r: not a port number.", PORT_ENV_VAR, raw)
        return DEFAULT_OPENCODE_PORT
    if not 0 <= value <= 65535:
        _LOGGER.warning("Ignoring %s=%d: outside 0-65535.", PORT_ENV_VAR, value)
        return DEFAULT_OPENCODE_PORT
    return value


def free_port(preferred: int = 0) -> int:
    """Reserve an unused loopback port by binding and releasing it, taking
    ``preferred`` when it is free and an OS-assigned one when it is not.

    SO_REUSEADDR on the preferred bind so a port merely sitting in TIME_WAIT
    (the usual state right after a restart) still counts as available -- a
    server that was just stopped and started again should land back on the
    same port, not get bounced onto a random one. A port another process is
    actively LISTENing on still fails the bind, which is the case that
    genuinely needs the fallback.

    On Windows, SO_REUSEADDR also lets the bind succeed on a port in use when
    its listener set the flag too, as Python's HTTP servers do. The exclusive
    flag is what gives the behaviour described above there.
    """
    if preferred > 0:
        try:
            with socket.socket() as sock:
                sock.setsockopt(
                    socket.SOL_SOCKET,
                    getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)
                sock.bind(("127.0.0.1", preferred))
                return preferred
        except OSError:
            pass
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def pick_opencode_port() -> int:
    """Choose the port for a server about to be spawned, and say which one it
    is at INFO.

    Logged rather than left implicit because this is the one number the
    operator may have to act on -- it is what an SSH tunnel or a `docker run
    -p` has to name for the browser to reach the agent at all, and until now
    the only way to find it was `ps`. Reported on the way IN (before the spawn)
    so a server that then fails to come up still says which port it tried.
    """
    preferred = default_opencode_port()
    port = free_port(preferred)
    if port == preferred:
        _LOGGER.info("OpenCode: starting agent server on port %d.", port)
    else:
        _LOGGER.info(
            "OpenCode: port %d is in use; starting agent server on free port %d "
            "instead. Set %s to pin a different one.",
            preferred, port, PORT_ENV_VAR,
        )
    return port


def resolve_opencode_argv() -> Optional[list]:
    """Locate a way to run OpenCode, in preference order.

    1. The ``opencode`` the user installed (on PATH), v1 or v2: it is the
       version their config, plugins and logins were written for, and running
       another major against that config can fail to parse it.
       WEIGHTSLAB_OPENCODE_PREFER_MANAGED=1 skips this.
    2. The weightslab-managed binary (``opencode_binary``), provisioned now if
       needed (a one-time fetch from the npm registry, no Node required) --
       what makes a clean ``pip install weightslab`` work on its own.
    3. A managed binary of another version left by an earlier weightslab.
    4. The user's own ``opencode`` after all, when 1 was skipped.
    5. ``npx --yes`` as a last resort -- fetches into the npx cache on first
       use; deliberately not a global ``npm i -g`` (needs elevated perms and
       mutates the user's toolchain silently). Requires Node.
    """
    prefer_managed = opencode_binary.prefer_managed()
    host = None if prefer_managed else opencode_binary.find_host_binary()
    if host:
        return [host]
    managed = opencode_binary.ensure_managed_binary() or opencode_binary.find_any_managed_binary()
    if managed:
        return [str(managed)]
    host = opencode_binary.find_host_binary() if prefer_managed else None
    if host:
        return [host]
    npx = shutil.which("npx")
    if npx:
        return [npx, "--yes", f"{opencode_binary.npm_package()}@{opencode_binary.pinned_version()}"]
    return None


def spawn_env(argv: list, base_url: str) -> dict:
    """Environment for ``opencode serve``. v2 always asks for a password and
    makes up its own when given none, so give it one we know."""
    env = os.environ.copy()
    if len(argv) == 1:
        major = opencode_binary.binary_major(argv[0])
    else:  # npx: named by package
        major = 2 if any(str(arg).startswith("@opencode/cli") for arg in argv) else None
    if major is not None and major >= 2:
        password = env.get(opencode_api.PASSWORD_ENV_VAR) or secrets.token_urlsafe(24)
        env[opencode_api.PASSWORD_ENV_VAR] = password
        opencode_api.remember_password(base_url, password)
    return env


def opencode_healthy(base_url: str, timeout: float = 1.5) -> bool:
    """An OpenCode server, v1 or v2, answers there and lets us in."""
    found = opencode_api.probe(base_url, timeout=timeout)
    if found.version and not found.authorized:
        _LOGGER.warning(
            "OpenCode: the server at %s wants a password. Set %s to the one it "
            "was started with to use it.", base_url, opencode_api.PASSWORD_ENV_VAR)
    return found.ok


def _cors_origin_variants(origin: Optional[str]) -> list:
    """`localhost` and `127.0.0.1` are different origins to a CORS check --
    allow both spellings of whichever one we were given."""
    origins: list = []

    def add(value: str) -> None:
        if value and value not in origins:
            origins.append(value)

    if origin:
        add(origin)
        if "localhost" in origin:
            add(origin.replace("localhost", "127.0.0.1"))
        elif "127.0.0.1" in origin:
            add(origin.replace("127.0.0.1", "localhost"))
    return origins


def _kill_quietly(process: "subprocess.Popen") -> None:
    """Best-effort teardown for a spawn that turned out to be redundant (lost
    a race to another process's spawn, or never became healthy) -- NOT the
    general "stop a server someone is using" path, which this module has no
    opinion on: once adopted (by us or anyone else), nobody here kills it on
    exit. See the module docstring's reasoning on why a server discovered
    through this module is always treated as a detached, shared resource.
    """
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            process.terminate()
        process.wait(timeout=5)
    except Exception:  # pragma: no cover - best-effort cleanup
        pass


def resolve_or_spawn_opencode(workspace_dir: str, origin: Optional[str] = None,
                               timeout: float = OPENCODE_START_TIMEOUT) -> dict:
    """Find a live OpenCode server for ``workspace_dir``, spawning one only
    if nothing already answers for it. Returns ``{"ok": True, "url": ...,
    "source": "env"|"lockfile"|"spawned"}`` or ``{"ok": False, "error": ...}``.

    Precedence: an explicit ``OPENCODE_URL`` env var (if it's actually
    healthy) always wins -- an operator who set that deliberately is opting
    out of auto-discovery, not asking for it. Then the lock file for this
    workspace, if its recorded URL is still healthy (a dead/stale entry --
    the process it named exited -- is treated the same as no file at all).
    Only then does this spawn a new one.
    """
    # Before resolving anything, not just before spawning: an ADOPTED server
    # (env/lockfile) still creates its sessions in this workspace, and reads
    # both files per session rather than once at startup.
    ensure_workspace_agent_files(workspace_dir)

    external = os.environ.get("OPENCODE_URL", "").strip()
    if external and opencode_healthy(external):
        _LOGGER.info("OpenCode: using the server at %s (OPENCODE_URL).", external)
        return {"ok": True, "url": external, "source": "env"}

    lock = read_lock(workspace_dir)
    if lock and opencode_healthy(lock["url"]):
        _LOGGER.info(
            "OpenCode: reusing the running server at %s for workspace %s.",
            lock["url"], workspace_dir,
        )
        return {"ok": True, "url": lock["url"], "source": "lockfile"}

    # Nothing for THIS workspace: before spawning a second server, adopt one
    # already running on this machine. Without this the UI and the training
    # backend — which routinely disagree about the workspace — each ran their
    # own, so a model chosen in one was invisible to the other.
    shared = read_machine_lock()
    if shared and opencode_healthy(shared["url"]):
        _LOGGER.info(
            "OpenCode: adopting the server at %s (machine-wide lock) for "
            "workspace %s.", shared["url"], workspace_dir,
        )
        # Re-publish under this workspace so the next lookup here is direct.
        write_lock(workspace_dir, shared["url"], shared.get("pid"))
        return {"ok": True, "url": shared["url"], "source": "machine-lockfile"}

    argv = resolve_opencode_argv()
    if argv is None:
        return {
            "ok": False,
            "error": "Could not provision OpenCode: the managed binary download "
                     "failed (offline?) and no `opencode`/`npx` was found. Restore "
                     "network access, or install Node.js 20+ (provides npx), or "
                     "`npm i -g @opencode/cli`.",
        }

    port = pick_opencode_port()
    cors = list(_cors_origin_variants(origin))
    for value in DEFAULT_CORS_ORIGINS:
        if value not in cors:
            cors.append(value)
    cmd = argv + ["serve", "--hostname", opencode_bind_host(), "--port", str(port)]
    for value in cors:
        cmd += ["--cors", value]

    base_url = f"http://127.0.0.1:{port}"
    try:
        process = subprocess.Popen(
            cmd, cwd=workspace_dir, env=spawn_env(argv, base_url),
            # stdin too: a server never reads it, and inheriting the parent's
            # fails on Windows when that has none usable (a Jupyter kernel,
            # pythonw, a detached task) -- WinError 6 / 50 at spawn.
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            # Detached: this server is meant to outlive whichever side
            # happened to spawn it (the other side may still be using it
            # long after this process exits), so nobody's shutdown path
            # should take it down as a side effect. See _kill_quietly's
            # docstring for the one exception (a redundant spawn that lost
            # a race, below).
            start_new_session=True,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "error": str(exc)}

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        if opencode_healthy(base_url):
            # Another process may have won the same race and already
            # published its own server for this workspace while we were
            # spawning ours -- defer to it (first writer wins) rather than
            # leaving two live servers for one workspace.
            raced = read_lock(workspace_dir)
            if raced and raced["url"] != base_url and opencode_healthy(raced["url"]):
                _kill_quietly(process)
                _LOGGER.info(
                    "OpenCode: another server for %s appeared at %s while ours was "
                    "starting; using it and stopping our own.",
                    workspace_dir, raced["url"],
                )
                return {"ok": True, "url": raced["url"], "source": "lockfile"}
            write_lock(workspace_dir, base_url, process.pid)
            _LOGGER.info(
                "OpenCode: agent server ready at %s (pid %d, workspace %s).",
                base_url, process.pid, workspace_dir,
            )
            return {"ok": True, "url": base_url, "source": "spawned", "pid": process.pid}
        time.sleep(0.4)

    _kill_quietly(process)
    return {"ok": False, "error": f"The agent server did not come up within {int(timeout)}s."}
