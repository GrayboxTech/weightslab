"""WeightsLab command-line interface.

Docker-free. Commands:
  * ``weightslab start``            — run the native UI server (bundled SPA +
                                      gRPC-Web proxy), the pip-native replacement
                                      for the old Docker/Envoy stack.
  * ``weightslab start example``    — run a bundled PyTorch example.
  * ``weightslab se``               — set up the secure environment (TLS certs +
                                      gRPC auth token) in $WEIGHTSLAB_CERTS_DIR.
  * ``weightslab cli``              — attach a terminal to a running experiment.
  * ``weightslab tunnel``           — forward a remote gRPC backend to a local port.
  * ``weightslab export``           — export annotations to CVAT / Label Studio / V7.
  * ``weightslab agent init``       — provision and sign in to the OpenCode assistant.
"""

import argparse
import importlib.util
import os
import shutil
import stat
import subprocess
import sys
import logging
from pathlib import Path
from typing import Optional, Sequence

import yaml

from weightslab.security import CertAuthManager, env_certs_dir
from weightslab.tunnel import DEFAULT_LISTEN_PORT
from weightslab.components.experiment_naming import generate_experiment_name as _generate_experiment_name

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Capture whether WEIGHTSLAB_CERTS_DIR was already in the shell env when this
# process started (set by the user) vs. injected later by our own code.
_CERTS_DIR_IN_ORIGINAL_ENV: bool = "WEIGHTSLAB_CERTS_DIR" in os.environ


def _coerce_valid_port(value) -> Optional[int]:
    """Convert a value to a valid TCP port, or None when invalid."""
    try:
        port = int(value)
    except (TypeError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def _lookup_nested(mapping: dict, path: Sequence[str]):
    """Safely resolve a nested dict path and return None on missing keys."""
    cur = mapping
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _load_ui_port_from_experiment_config(explicit_path: Optional[str] = None) -> Optional[int]:
    """Read a preferred UI port from an experiment config file when available.

    Resolution order:
      1) explicit_path (if provided)
      2) $WEIGHTSLAB_EXPERIMENT_CONFIG
      3) ./config.yaml, ./config.yml, ./experiment_config.yaml, ./experiment_config.yml
    """
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_cfg = os.getenv("WEIGHTSLAB_EXPERIMENT_CONFIG", "").strip()
    if env_cfg:
        candidates.append(Path(env_cfg))
    cwd = Path.cwd()
    candidates.extend([
        cwd / "config.yaml",
        cwd / "config.yml",
        cwd / "experiment_config.yaml",
        cwd / "experiment_config.yml",
    ])

    first_existing = next((p for p in candidates if p.exists() and p.is_file()), None)
    if first_existing is None:
        return None

    try:
        payload = yaml.safe_load(first_existing.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug(f"Could not parse experiment config {first_existing}: {exc}")
        return None

    if not isinstance(payload, dict):
        return None

    candidate_values = [
        payload.get("ui_port"),
        payload.get("studio_port"),
        _lookup_nested(payload, ("studio", "port")),
        _lookup_nested(payload, ("weightslab", "ui_port")),
        _lookup_nested(payload, ("weightslab", "studio", "port")),
    ]
    for val in candidate_values:
        coerced = _coerce_valid_port(val)
        if coerced is not None:
            return coerced
    return None


def _resolve_ui_port(args) -> tuple[int, str]:
    """Resolve preferred UI port source: arg > config > env > default."""
    arg_port = _coerce_valid_port(getattr(args, "port", None))
    if arg_port is not None:
        return arg_port, "--port"

    config_port = _load_ui_port_from_experiment_config(getattr(args, "config", None))
    if config_port is not None:
        return config_port, "experiment config"

    env_port = _coerce_valid_port(os.getenv("WL_LAST_UI_PORT"))
    if env_port is not None:
        return env_port, "WL_LAST_UI_PORT"

    compat_env_port = _coerce_valid_port(os.getenv("WEIGHTSLAB_UI_PORT"))
    if compat_env_port is not None:
        return compat_env_port, "WEIGHTSLAB_UI_PORT"

    return 8080, "default"


def _tls_allowed_by_env() -> bool:
    """False when GRPC_TLS_ENABLED explicitly turns TLS off (0/false/no/off).

    Unset means allowed, matching the backend's import-time check, which
    enables TLS whenever it finds certs unless the variable says otherwise.
    """
    value = os.environ.get("GRPC_TLS_ENABLED", "true").strip().lower()
    return value not in ("0", "false", "no", "off")


def _persist_certs_dir(certs_dir_str: str) -> None:
    """Persist WEIGHTSLAB_CERTS_DIR so future terminals and the training backend find it.

    Windows — runs `setx` (permanent user env) and prints the PS one-liner for
               the current session.
    Linux/macOS — appends an export line to ~/.bashrc (idempotent) and prints the
               source command for the current session.
    """
    if not Path(certs_dir_str).is_absolute():
        logger.warning(f"Not persisting WEIGHTSLAB_CERTS_DIR={certs_dir_str!r}: not an absolute path.")
        return
    export_line = f'export WEIGHTSLAB_CERTS_DIR="{certs_dir_str}"'
    if _is_windows():
        result = subprocess.run(
            ["setx", "WEIGHTSLAB_CERTS_DIR", certs_dir_str],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        if result.returncode == 0:
            logger.info(" WEIGHTSLAB_CERTS_DIR saved permanently via setx (new terminals will have it)")
        else:
            logger.warning(f"setx failed — set it manually: setx WEIGHTSLAB_CERTS_DIR \"{certs_dir_str}\"")
        logger.info(f" Current terminal (PowerShell): $env:WEIGHTSLAB_CERTS_DIR = \"{certs_dir_str}\"")
    else:
        bashrc = Path.home() / ".bashrc"
        try:
            existing = bashrc.read_text(encoding="utf-8") if bashrc.exists() else ""
            if export_line not in existing:
                with open(bashrc, "a", encoding="utf-8") as f:
                    f.write(f"\n# Added by weightslab\n{export_line}\n")
                logger.info(f" WEIGHTSLAB_CERTS_DIR appended to {bashrc} (new terminals will have it)")
            else:
                logger.info(f" WEIGHTSLAB_CERTS_DIR already in {bashrc}")
        except OSError as e:
            logger.warning(f"Could not write to {bashrc}: {e}")
            logger.info(f" Add manually: {export_line}")
        logger.info(f" Current terminal: source ~/.bashrc (or open a new terminal)")


def _banner() -> str:
    """Return the WeightsLab ASCII banner, or a plain title if art is unavailable."""
    try:
        from weightslab.art import _BANNER
        return _BANNER
    except Exception:
        return "WeightsLab"


_DESCRIPTION = (
    _banner()
    + "\nWeightsLab — Inspect, Edit, and Evolve Neural Networks\n"
    + "Run the Weights Studio UI, bundled examples, and the secure "
    + "(TLS + gRPC auth) environment."
)

_EPILOG = """\
commands:
  se [CERTS_DIR]           Set up the secure environment: generate TLS
                           certificates + a gRPC auth token in CERTS_DIR
                           (default: $WEIGHTSLAB_CERTS_DIR, else
                           ~/.weightslab-certs). Then set WEIGHTSLAB_CERTS_DIR
                           (the single source of truth) so the backend + new
                           shells find them.
                             --force-certs   regenerate even if certs exist
                             --force-ubuntu  Windows only: generate with the
                                             bash script through WSL/Ubuntu
                                             instead of PowerShell (default)

  start [DIR]              Start the Weights Studio UI natively — no Docker.
                           Serves the bundled SPA and proxies gRPC-Web to a
                           running backend, all from one Python process.
                           HTTPS + mTLS when TLS certs are found
                           ($WEIGHTSLAB_CERTS_DIR, else ~/.weightslab-certs,
                           as the backend does), plain HTTP otherwise.
                           DIR is the experiment directory (created if missing)
                           used as root_log_dir — where this run's checkpoints,
                           logs and notebook.ipynb live. Omit DIR to create a
                           fresh randomly-named dir under the current folder.
                           (UI-only: run training separately with a main.py that
                           points its root_log_dir at the same directory.)
                             --port PORT           UI HTTP port (default 8080)
                             --config FILE         experiment config file used to read ui_port
                             --host HOST           UI bind host (default 0.0.0.0)
                             --backend-port PORT   backend gRPC port (default 50051)
                             --backend-host HOST   backend gRPC host (default localhost)
                             --no-browser          don't open a browser
                             --certs               require TLS (warn if no certs are found)
                             --no-certs            force plain HTTP, even with certs

  start example            Run a bundled PyTorch example (foreground; stop with
                           Ctrl+C). Installs the example's requirements first,
                           without prompting. Defaults to classification:
                             --cls      classification example (default)
                             --seg      segmentation example
                             --det      detection example
                             --clus     clustering example
                             --gen      image-generation example
                             --3d_det   3D LiDAR point-cloud detection example
                             --2d_det   2D LiDAR point-cloud detection example
                           One-level-at-a-time MNIST demos (four-way SDK approach):
                             --model    model interaction only
                             --data     data exploration only
                             --config   config management only
                             --logger   logger and signals only

  cli                      Open an interactive terminal connected to a
                           currently-running experiment (pause/resume, status,
                           evaluate, agent query, etc.). Auto-discovers the
                           running experiment; the experiment must be serving
                           the CLI (e.g. wl.serve(serving_cli=True)).
                             --port PORT   connect to a specific CLI port
                             --host HOST   connect to a specific host (default: localhost)

  tunnel                   Forward a REMOTE gRPC backend (e.g. a Colab run
                           behind `ngrok tcp 50051`) to a LOCAL port so
                           `weightslab start` can proxy to it. Raw TCP, so the
                           backend must be plaintext (the default).
                             ENDPOINT          remote host:port (e.g. bore.pub:12345)
                                               (default: $WEIGHTSLAB_TUNNEL_ENDPOINT)
                             --listen-port N   local port to expose (default 50051)
                             --listen-host H   interface to bind (default: auto)
                             --remote-port N   remote port, if not in ENDPOINT

  export                   Export bounding-box/segmentation annotations from
                           a running experiment (connects over gRPC, like
                           `cli`) to a relabeling-tool format, ready to hand
                           off to an outsourced relabeling pass.
                             --format, -f      cvat | label_studio | v7  (required)
                             OUTPUT            file path or directory (default: ".")
                             --origin O        restrict to one split/loader (default: all)
                             --predictions     export model predictions, not ground truth
                             --tag TAG         restrict to samples with this tag; repeat for
                                               multiple (matches ANY), default: all samples
                             --host H          backend host (default: 127.0.0.1)
                             --port N          backend gRPC port (default: 50051)

  agent init               Provision the OpenCode AI assistant (downloads the
                           binary, no Node.js needed), then run its interactive
                           sign-in so the Weights Studio agent is ready to use.
                             --provision-only  download/verify only; skip sign-in

examples:
  weightslab se                       # one-time secure setup (then export WEIGHTSLAB_CERTS_DIR)
  weightslab se --force-certs         # regenerate the certs
  weightslab se --force-ubuntu        # Windows: generate through WSL instead of PowerShell
  weightslab start                    # launch the UI at :8080 (HTTPS if certs exist)
                                      # (creates a fresh ./wl-<name> experiment dir)
  weightslab start ./exp/mnist_opt/   # use (or create) this experiment directory
  weightslab start --no-certs         # plain HTTP even when certs exist
  weightslab start --port 9000        # launch the UI on a custom port
  weightslab start --backend-port 50052   # proxy to a backend on a custom gRPC port
  weightslab start example            # run the classification demo (default)
  weightslab start example --seg      # run the segmentation demo
  weightslab start example --det      # run the detection demo
  weightslab start example --3d_det   # run the 3D LiDAR detection demo
  weightslab start example --data      # run the data-exploration-only demo
  weightslab cli                      # connect a terminal to the running experiment
  weightslab cli --port 60000         # connect to a specific CLI port
  weightslab tunnel bore.pub:12345    # expose a remote (Colab) backend at localhost:50051
  weightslab export --format cvat     # export all annotations to CVAT XML in "."
  weightslab export -f v7 out/ --origin val_loader   # V7/Darwin, val split only, into out/
  weightslab export -f cvat --tag ToReview            # only samples tagged ToReview, for relabeling
  weightslab agent init               # set up the AI assistant (OpenCode) once
"""


def _get_cert_script() -> Path:
    """Get the generate-certs-auth-token.sh script path."""
    return Path(__file__).parent / 'ui' / 'utils' / 'generate-certs-auth-token.sh'


def _get_cert_script_ps1() -> Path:
    """Get the generate-certs-auth-token.ps1 script path."""
    return Path(__file__).parent / 'ui' / 'utils' / 'generate-certs-auth-token.ps1'


def _is_windows() -> bool:
    """Check if running on Windows."""
    return sys.platform == 'win32'


def _make_executable(path) -> None:
    """Add the execute bit to a file so it can be run directly (POSIX only).

    pip installs the bundled ``.sh`` scripts as package data *without* the execute
    bit, and they are committed/shipped non-executable. ``_run_shell_script`` runs
    them as a command (``bash -c "VAR=... '/path/script.sh'"``), which requires
    the execute bit — otherwise bash fails with "Permission denied" until the user
    ``chmod +x`` by hand. This grants u+x,g+x,o+x (e.g. 0644 -> 0755) and is a
    best-effort no-op on Windows, where the POSIX execute bit is not used.
    """
    if _is_windows():
        return
    try:
        mode = os.stat(path).st_mode
        os.chmod(path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError as exc:
        logger.debug(f"Could not set execute bit on {path}: {exc}")


def _ensure_scripts_executable() -> None:
    """Make the bundled cert-generation shell script executable (POSIX only).

    Covers generate-certs-auth-token.sh under ``weightslab/ui/utils`` so a freshly
    pip-installed package can run it without the user having to ``chmod +x`` first.
    No-op on Windows.
    """
    if _is_windows():
        return
    utils_dir = Path(__file__).parent / 'ui' / 'utils'
    try:
        scripts = list(utils_dir.rglob('*.sh'))
    except OSError as exc:
        logger.debug(f"Could not enumerate bundled scripts under {utils_dir}: {exc}")
        return
    for script in scripts:
        _make_executable(script)


def _run_powershell_script(script_path: str, args: list = None, env_vars: dict = None) -> int:
    """Run a PowerShell script and return exit code."""
    if not _is_windows():
        logger.error("PowerShell certificate generation requires Windows")
        return 1

    cmd = [
        'powershell',
        '-NoProfile',
        '-ExecutionPolicy', 'Bypass',
        '-File', script_path
    ]

    if args:
        cmd.extend(args)

    try:
        env = os.environ.copy()
        if env_vars:
            env.update(env_vars)
        result = subprocess.run(cmd, env=env)
        return result.returncode
    except Exception as e:
        logger.error(f"Failed to run script: {e}")
        return 1


def _convert_to_git_bash_path(win_path: str) -> str:
    """Convert Windows path to Git Bash compatible format."""
    # Normalize backslashes to forward slashes explicitly: Path(...).as_posix()
    # does NOT convert '\' on POSIX hosts (e.g. Linux CI runners), so a Windows
    # input path would keep its separators there.
    p = str(win_path).replace("\\", "/")
    # Convert C:/Users/... to /mnt/c/Users/... for Git Bash
    if len(p) > 1 and p[1] == ':':
        drive = p[0].lower()
        rest = p[2:]
        return f"/mnt/{drive}{rest}"
    return p


def _run_shell_script(script_path: str, args: list = None, env_vars: dict = None) -> int:
    """Run a shell script using bash with proper environment variable passing."""

    try:
        # Fix line endings in the file before running
        with open(script_path, 'rb') as f:
            script_bytes = f.read()

        # Ensure Unix line endings
        fixed_bytes = script_bytes.replace(b'\r\n', b'\n').replace(b'\r', b'\n')

        # Write back if needed
        if fixed_bytes != script_bytes:
            with open(script_path, 'wb') as f:
                f.write(fixed_bytes)

        # We invoke the script as a command below (bash -c "VAR=... 'script'"),
        # which needs the execute bit. pip installs it without one, so add it here
        # (no-op on Windows). Uses the on-disk path before any Git Bash conversion.
        _make_executable(script_path)

        env = os.environ.copy()
        if env_vars:
            env.update(env_vars)
            # Debug: log all environment variables being passed
            for key, value in env_vars.items():
                logger.info(f"Passing env var: {key}={value}")

        # Build bash command - pass Windows path directly, script will handle conversion
        # # Process path to ensure it's compatible with bash, especially on Windows
        if _is_windows() and '\\' in script_path:
            script_path = script_path.replace("\\", "/") # Ensure path is Unix-style for bash
            script_path = _convert_to_git_bash_path(script_path)
            logger.info(f"Converted script path for bash: {script_path}")
        logger.info(f"Running shell script: {script_path} with args: {args} and env_vars: {env_vars}")

        # Build environment variable assignments for bash command
        env_assignments = ' '.join([f"{k}='{v}'" for k, v in env_vars.items()]) if env_vars else ""

        if env_assignments:
            # Pass env vars directly in bash command using -c flag
            # This works on Windows (Git Bash), Linux, and macOS
            logger.info('Using env assignments')
            bash_script_cmd = f"{env_assignments} '{script_path}'"
            if args:
                bash_script_cmd += " " + " ".join(f"'{arg}'" for arg in args)
            bash_cmd = ['bash', '-c', bash_script_cmd]
        else:
            logger.info('Not using env assignments')
            bash_cmd = ['bash', '-x', str(script_path)]
            if args:
                bash_cmd.extend(args)

        result = subprocess.run(bash_cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.stdout:
            for line in result.stdout.splitlines():
                logger.info(line)
        return result.returncode
    except FileNotFoundError:
        logger.error(f"Script file not found: {script_path}")
        return 1
    except Exception as e:
        logger.error(f"Failed to run script: {e}")
        return 1


def _generate_certs_bash(force_certs: bool, certs_dir) -> int:
    """Run generate-certs-auth-token.sh (through WSL when on Windows)."""
    cert_script = str(_get_cert_script())
    if not Path(cert_script).exists():
        logger.error(f"Shell script not found: {cert_script}")
        return 1

    env_vars = None
    if certs_dir is not None:
        # Shell scripts (bash/WSL) need a POSIX-style absolute path.
        if _is_windows():
            bash_certs_dir = _convert_to_git_bash_path(str(certs_dir))
        else:
            bash_certs_dir = str(certs_dir)
        env_vars = {'WEIGHTSLAB_CERTS_DIR': bash_certs_dir}

    script_args = ['--force-create-certs'] if force_certs else []
    logger.info("Attempting certificate generation with shell script...")
    return _run_shell_script(cert_script, script_args, env_vars)


def _generate_certs_powershell(force_certs: bool, certs_dir) -> int:
    """Run generate-certs-auth-token.ps1 with the host openssl (Windows only)."""
    cert_script_ps1 = str(_get_cert_script_ps1())
    if not Path(cert_script_ps1).exists():
        logger.error(f"PowerShell script not found: {cert_script_ps1}")
        return 1

    # Host-native path: PowerShell would resolve the /mnt/c/... form to C:\mnt\c\...
    env_vars = {'WEIGHTSLAB_CERTS_DIR': str(certs_dir)} if certs_dir is not None else None
    script_args = ['-ForceCreateCerts'] if force_certs else []
    logger.info("Attempting certificate generation with PowerShell script...")
    return _run_powershell_script(cert_script_ps1, script_args, env_vars)


def _generate_certs_with_fallback(force_certs: bool = False, certs_dir=None,
                                  force_ubuntu: bool = False) -> int:
    """Generate the dev certs with the script native to this OS.

    On Windows the PowerShell script runs first (host openssl, no WSL) and the
    bash script is only a fallback if it fails. ``force_ubuntu`` skips PowerShell
    and runs only the bash script, i.e. through WSL/Ubuntu on Windows. Elsewhere
    only the bash script applies, so ``force_ubuntu`` changes nothing.

    ``certs_dir`` is forwarded to the generation scripts as ``WEIGHTSLAB_CERTS_DIR``
    so certs land in the single source-of-truth directory (the scripts default to
    ``~/.weightslab-certs`` when it is not provided). The shell script receives a
    POSIX absolute path (``/mnt/c/...`` on Windows/WSL); PowerShell receives the
    host-native path (``C:/...``).
    """
    if _is_windows() and not force_ubuntu:
        exit_code = _generate_certs_powershell(force_certs, certs_dir)
        if exit_code == 0:
            return 0
        logger.warning(f"PowerShell script failed (exit code {exit_code})")
        logger.info("Falling back to bash (WSL) for certificate generation...")

    exit_code = _generate_certs_bash(force_certs, certs_dir)
    if exit_code != 0:
        logger.warning(f"Shell script failed (exit code {exit_code})")
    return exit_code


def ui_secure_environment(args):
    """`weightslab se`: create a certs directory with certs + gRPC token.

    The directory is the single source of truth — WEIGHTSLAB_CERTS_DIR is exported
    for this process and the user is asked to export it globally. Everything else
    (TLS on/off, auth on/off) is derived from the files in that directory by the
    backend and `weightslab start --certs`, so this command sets no other env.
    """
    logger.info("Setting up secure environment...")
    # Bundled .sh scripts ship without the execute bit (pip strips it); make them
    # runnable so the cert-generation script below doesn't fail on "Permission denied".
    _ensure_scripts_executable()

    force_certs = getattr(args, "force_certs", False)
    force_ubuntu = getattr(args, "force_ubuntu", False)
    no_auth = getattr(args, "no_auth", False)
    certs_dir = getattr(args, "certs_dir", None)
    if certs_dir:
        # Absolute path so Windows Python, WSL bash and the server agree on location.
        certs_dir = str(Path(certs_dir).resolve())
    else:
        # No CERTS_DIR: honour $WEIGHTSLAB_CERTS_DIR -- the directory `start --certs`
        # and the backend read -- before CertAuthManager's ~/.weightslab-certs
        # default. An unusable value (empty, relative) falls back with a warning.
        certs_dir = env_certs_dir()

    # Resolve the target directory first (no filesystem work in __init__), so we
    # can point the generation scripts at it via WEIGHTSLAB_CERTS_DIR.
    manager = CertAuthManager(certs_dir=certs_dir, enable_auth=not no_auth)

    exit_code = _generate_certs_with_fallback(
        force_certs=force_certs, certs_dir=manager.certs_dir, force_ubuntu=force_ubuntu)
    if exit_code != 0:
        logger.error("Certificate generation failed")
        sys.exit(1)

    manager.certs_dir.mkdir(parents=True, exist_ok=True)
    manager.get_or_create_auth_token()

    # Export ONLY the single source of truth for this process.
    os.environ["WEIGHTSLAB_CERTS_DIR"] = str(manager.certs_dir)

    logger.info("====================================================================")
    logger.info(" Certificates generated successfully")
    logger.info(" gRPC auth token created")
    logger.info(f" Certs and token stored in: {manager.certs_dir}")
    logger.info(f" WEIGHTSLAB_CERTS_DIR exported for this process: {manager.certs_dir}")
    logger.info("Then launch the secured UI with: weightslab start --certs")
    # Keep this the FINAL output so the user can't miss the action they must take.
    logger.warning("")
    logger.warning(" ACTION REQUIRED — set WEIGHTSLAB_CERTS_DIR globally so new shells "
                   "and the training backend find these certs (single source of truth):")
    logger.warning(f" (bash) echo 'export WEIGHTSLAB_CERTS_DIR=\"{manager.certs_dir}\"' >> ~/.bashrc && source ~/.bashrc")
    logger.warning(f" (Windows) setx WEIGHTSLAB_CERTS_DIR \"{manager.certs_dir}\"")
    logger.info("====================================================================")


# Bundled PyTorch examples, keyed by the CLI flag (e.g. --cls -> wl-classification).
# kind -> (dir_name, label, category) where category is the examples/ subfolder.
_EXAMPLES = {
    "cls": ("wl-classification", "classification", "PyTorch"),
    "seg": ("wl-segmentation", "segmentation", "PyTorch"),
    "det": ("wl-detection", "detection", "PyTorch"),
    "clus": ("wl-clustering", "clustering", "PyTorch"),
    "gen": ("wl-image-generation", "image generation", "PyTorch"),
    "3d_det": ("wl-3d-lidar-detection", "3D LiDAR detection", "Usecases"),
    "2d_det": ("wl-2d-lidar-detection", "2D LiDAR detection", "Usecases"),
    # One-level-at-a-time MNIST demos behind the four-way SDK approach docs.
    "model": ("wl-standalone-model", "standalone model-interaction", "PyTorch"),
    "data": ("wl-standalone-data", "standalone data-exploration", "PyTorch"),
    "config": ("wl-standalone-config", "standalone config-management", "PyTorch"),
    "logger": ("wl-standalone-logger", "standalone logger-and-signals", "PyTorch"),
}
_DEFAULT_EXAMPLE = "cls"


def _get_example_dir(name: str = "wl-classification", category: str = "PyTorch") -> Path:
    """Path to a bundled example directory (under examples/<category>/<name>)."""
    return Path(__file__).parent / 'examples' / category / name


def _requirements_install_command(req: Path) -> Optional[list]:
    """Command installing `req` into the current interpreter's environment.

    pip when this interpreter has it. Otherwise uv: environments uv creates
    (`uv venv`, `uv sync`, `uv tool install`, `uvx`) ship without pip, and uv
    exports its own binary path as $UV to the processes it runs. None when
    neither is available.
    """
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install", "-r", str(req),
                "--no-input", "--disable-pip-version-check"]
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv:
        # uv never prompts, so it needs no --no-input equivalent.
        return [uv, "pip", "install", "--python", sys.executable, "-r", str(req)]
    return None


def _install_example_requirements(example_dir: Path) -> None:
    """Install an example's requirements non-interactively, if a file is present.

    Looks for requirements.txt (then requirements.in) in the example directory and
    installs it into the current interpreter's environment, with pip or, in an
    environment uv created without pip, with uv (see
    `_requirements_install_command`). Never prompts. Non-fatal: a failure is
    logged and the example is still attempted, so a transient install hiccup
    doesn't block a run where deps are already satisfied.
    """
    for fname in ("requirements.txt", "requirements.in"):
        req = example_dir / fname
        if not req.exists():
            continue
        cmd = _requirements_install_command(req)
        if cmd is None:
            logger.warning(
                f"Cannot install {req}: this environment has neither pip nor uv. "
                "Continuing — the example may still run if deps are already installed."
            )
            return
        logger.info(f"Installing example requirements (non-interactive): {req}")
        try:
            subprocess.run(cmd, check=True)
        except (subprocess.CalledProcessError, OSError) as exc:  # OSError: stale $UV path
            logger.warning(
                f"Failed to install requirements ({req}): {exc}. "
                "Continuing — the example may still run if deps are already installed."
            )
        return # only the first matching requirements file is used


def example_start(args):
    """`weightslab start example [--cls|--seg|--det|...]`: run a bundled example.

    Defaults to the classification (cls) example. First installs the example's
    requirements (if a requirements file is present) without prompting, then runs
    its main.py with the current Python interpreter from its own directory so it
    resolves its sibling config.yaml. Runs in the foreground (serves until Ctrl+C).
    """
    kind = getattr(args, "example_kind", None) or _DEFAULT_EXAMPLE
    dir_name, label, category = _EXAMPLES.get(kind, _EXAMPLES[_DEFAULT_EXAMPLE])

    example_dir = _get_example_dir(dir_name, category)
    main_py = example_dir / "main.py"
    if not main_py.exists():
        logger.error(f"{label.capitalize()} example not found: {main_py}")
        sys.exit(1)

    # Install the example's own requirements first, without any interaction.
    _install_example_requirements(example_dir)

    logger.info(f"Starting the WeightsLab {label} ({kind}) example...")
    logger.info(f" {main_py}")
    # Install OpenCode in the background (logged) so it's ready if the user opens
    # the chat; the example itself is pure training and never needs it to run.
    # Configuration (sign-in) stays optional -- surface it as info, never an
    # error, so a run with no agent configured doesn't look like it failed.
    _prewarm_opencode()
    if not agent_is_configured():
        _log_agent_config_hint()
    logger.info("Weights Studio opens in your browser once the example serves (wl.serve) — "
                "or the example uses your running `weightslab start`. Stop it with Ctrl+C.")
    if not _CERTS_DIR_IN_ORIGINAL_ENV:
        manager = CertAuthManager.from_env_or_default()
        if manager.has_valid_certs():
            logger.warning(
                "WEIGHTSLAB_CERTS_DIR is not set in your shell environment. "
                "TLS will work this session (certs found at default location) "
                "but may not persist across terminals."
            )
            _persist_certs_dir(str(manager.certs_dir))
    try:
        env = os.environ.copy()
        env['WEIGHTSLAB_SUPPRESS_BANNER'] = '1'
        # `weightslab start` runs in its own terminal, so its
        # WEIGHTSLAB_ROOT_LOG_DIR export never reaches this process -- read the
        # directory it recorded and hand it to the example, so the run lands in
        # the experiment the UI is showing instead of a throwaway temp dir.
        # Anything already set in this shell wins: an explicit choice by the
        # user must not be overridden by the last UI launch.
        if not (env.get('WEIGHTSLAB_ROOT_LOG_DIR') or '').strip():
            try:
                from weightslab.utils.active_experiment import live_ui_experiment_dir
                adopted = live_ui_experiment_dir()
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"Could not read the active experiment directory: {exc}")
                adopted = None
            if adopted:
                env['WEIGHTSLAB_ROOT_LOG_DIR'] = adopted
                logger.info(f" Using the experiment directory from `weightslab start`: {adopted}")
            else:
                logger.warning(
                    " No experiment directory found (no WEIGHTSLAB_ROOT_LOG_DIR here and no "
                    "`weightslab start` on record) — this example will write to a temporary "
                    "directory. To keep the run, set WEIGHTSLAB_ROOT_LOG_DIR, or start the UI "
                    "first with `weightslab start DIR`."
                )
        else:
            logger.info(f" Using WEIGHTSLAB_ROOT_LOG_DIR from this shell: {env['WEIGHTSLAB_ROOT_LOG_DIR']}")
        result = subprocess.run([sys.executable, str(main_py)], cwd=str(example_dir), env=env)
    except KeyboardInterrupt:
        logger.info("Example stopped.")
        return
    if result.returncode != 0:
        sys.exit(result.returncode)


def cli_connect(args):
    """`weightslab cli [--port N] [--host H]`: open an interactive terminal
    connected to a currently-running experiment's CLI server.

    With no --port, auto-discovers the running experiment (the backend advertises
    its actual port on startup). Pass --port to target a specific server.
    """
    try:
        import weightslab.backend.cli as cli_backend
    except Exception as exc:
        logger.error(f"Could not load the WeightsLab CLI client: {exc}")
        sys.exit(1)

    port = getattr(args, "port", None)
    host = getattr(args, "host", None)
    exit_code = cli_backend.cli_connect(cli_port=port, cli_host=host)
    sys.exit(exit_code)


_EXPORT_FORMAT_VALUES = {
    "cvat": "EXPORT_FORMAT_CVAT",
    "label_studio": "EXPORT_FORMAT_LABEL_STUDIO",
    "v7": "EXPORT_FORMAT_V7_DARWIN",
}


def export_annotations_cli(args):
    """`weightslab export --format FMT [OUTPUT]`: export bounding-box/
    segmentation annotations from a running experiment to a relabeling-tool
    format (CVAT, Label Studio, or V7/Darwin), over the same gRPC connection
    the Weights Studio "Export" button uses.
    """
    try:
        import grpc
        from weightslab.proto import experiment_service_pb2 as pb2
        from weightslab.proto import experiment_service_pb2_grpc as pb2_grpc
    except Exception as exc:
        logger.error(f"Could not load the WeightsLab gRPC client: {exc}")
        sys.exit(1)

    host = args.host or "127.0.0.1"
    port = args.port or int(os.getenv("GRPC_BACKEND_PORT", "50051"))

    _max_msg = int(os.getenv("GRPC_MAX_MESSAGE_BYTES", 256 * 1024 * 1024))
    try:
        channel = grpc.insecure_channel(
            f"{host}:{port}",
            options=[
                ("grpc.max_send_message_length", _max_msg),
                ("grpc.max_receive_message_length", _max_msg),
            ],
        )
        grpc.channel_ready_future(channel).result(timeout=10)
    except Exception as exc:
        logger.error(
            f"Could not connect to a running WeightsLab backend at {host}:{port}: {exc}\n"
            f"Is training running with wl.serve(serving_grpc=True)?"
        )
        sys.exit(1)

    stub = pb2_grpc.ExperimentServiceStub(channel)
    request = pb2.ExportAnnotationsRequest(
        format=getattr(pb2, _EXPORT_FORMAT_VALUES[args.format]),
        origin=args.origin or "",
        include_predictions=bool(args.predictions),
        tags=args.tags or [],
    )
    try:
        metadata = []
        token = os.getenv("GRPC_AUTH_TOKEN", "").strip()
        if token:
            metadata.append(("authorization", f"Bearer {token}"))
        response = stub.ExportAnnotations(request, timeout=120, metadata=metadata or None)
    except grpc.RpcError as exc:
        logger.error(f"Export RPC failed: {exc}")
        sys.exit(1)

    if not response.success:
        logger.error(f"Export failed: {response.message}")
        sys.exit(1)

    output = args.output
    if not output or os.path.isdir(output) or str(output).endswith(("/", "\\")):
        directory = output or "."
        os.makedirs(directory, exist_ok=True)
        output = os.path.join(directory, response.filename)
    else:
        parent = os.path.dirname(output)
        if parent:
            os.makedirs(parent, exist_ok=True)

    with open(output, "wb") as f:
        f.write(response.payload)

    logger.info(
        f"Exported {response.image_count} image(s) to {os.path.abspath(output)} "
        f"({args.format} format)."
    )


def _resolve_experiment_dir(explicit: Optional[str]) -> Path:
    """Resolve (and create) the experiment directory for ``weightslab start``.

    ``explicit`` — a path given on the command line (``weightslab start ./exp/x``);
    created if missing. When omitted, a fresh randomly-named directory is created
    under the current working directory (``./wl-<adjective>-<noun>``). Returned as
    an absolute path so the backend, UI and notebook agree on one location.
    """
    if explicit:
        experiment_dir = Path(explicit).expanduser().resolve()
        if not experiment_dir.exists():
            # A relative path resolves against the shell's cwd; if that's not
            # what the caller expected, this creates an empty look-alike dir
            # instead of reusing the intended one (e.g. previous notebooks/
            # checkpoints) -- surface it instead of silently proceeding.
            logger.warning(
                f"Experiment directory {experiment_dir} does not exist yet; "
                f"creating it. If you meant to reuse an existing run, check "
                f"that this path is right (relative paths resolve against "
                f"the current directory: {Path.cwd()})."
            )
    else:
        experiment_dir = (Path.cwd() / _generate_experiment_name()).resolve()
        # Retry on the rare name collision so we never reuse an existing run's dir.
        while experiment_dir.exists():
            experiment_dir = (Path.cwd() / _generate_experiment_name()).resolve()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    return experiment_dir


def _print_experiment_guidance(experiment_dir: Path) -> None:
    """Tell the user which directory this run uses and how to point training at it.

    ``weightslab start`` is UI-only — it does not run training. The experiment
    directory only fills up once a training backend uses it as its
    ``root_log_dir``; this prints the one line that wires the two together.
    """
    d = str(experiment_dir)
    logger.info("=" * 60)
    logger.info(f" Experiment directory: {d}")
    logger.info(" (this run's checkpoints, logs and notebook.ipynb live here)")
    logger.info(" Point your training backend at it so the UI, data and notebook")
    logger.info(" all share this experiment — set it in your config:")
    logger.info("     root_log_dir: " + d)
    logger.info(" or export it in the terminal that launches your training:")
    if _is_windows():
        logger.info(f'     $env:WEIGHTSLAB_ROOT_LOG_DIR = "{d}"   (current PowerShell)')
        logger.info(f'     setx WEIGHTSLAB_ROOT_LOG_DIR "{d}"     (new terminals)')
    else:
        logger.info(f'     export WEIGHTSLAB_ROOT_LOG_DIR="{d}"')
    logger.info("=" * 60)


def _opencode_auth_paths() -> "list[Path]":
    """Candidate locations of OpenCode's own credential store (written by
    `opencode auth login`). Existence of any means the agent has been
    initialized on this machine."""
    candidates = []
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg:
        candidates.append(Path(xdg) / "opencode" / "auth.json")
    if _is_windows():
        for var in ("APPDATA", "LOCALAPPDATA"):
            base = os.environ.get(var)
            if base:
                candidates.append(Path(base) / "opencode" / "auth.json")
    candidates.append(Path.home() / ".local" / "share" / "opencode" / "auth.json")
    return candidates


def _agent_env_files() -> "list[Path]":
    """Candidate user-provided agent env files (.env). Mirrors the paths
    agent.py's _load_config actually loads, so "found here" == "used there"."""
    pkg_dir = Path(__file__).resolve().parent          # .../weightslab
    return [Path.cwd() / ".env", pkg_dir / ".env", pkg_dir.parent / ".env"]


def agent_is_configured() -> bool:
    """True if the agent has been initialized -- i.e. an env file / credential is
    present so it can be used without any further step:
      * OPENCODE_URL set (explicit server), or
      * a user `.env` present (agent.py loads it), or
      * a prior `opencode auth login` (v1's credential store exists), or
      * a completed `weightslab agent init` (v2 keeps credentials in a database
        it also creates without any login, so that one is remembered by us).

    Deliberately does NOT count agent_config.yaml: it ships in the repo/wheel and
    only carries URL/model *defaults*, not a credential, so counting it would
    make the "not initialized" hint never fire.
    """
    if os.environ.get("OPENCODE_URL", "").strip():
        return True
    if any(p.is_file() for p in _agent_env_files()):
        return True
    from weightslab import opencode_api
    return any(p.is_file() for p in _opencode_auth_paths()) or opencode_api.signed_in()


def _log_agent_config_hint() -> None:
    """Tell the user OpenCode is installed but the agent still needs a one-time
    sign-in -- an INFO note, not an error. The assistant is optional; a run that
    never uses it must not look broken."""
    logger.info(
        "OpenCode is installed, but the agent is not initialized yet — run "
        "`weightslab agent init` to sign in (or set OPENCODE_URL / add a .env at "
        "your project root). The assistant is optional; continuing without it."
    )


def _prewarm_opencode() -> None:
    """Install OpenCode in the background if not already present (logged).

    Delegates to the shared, once-per-process installer so the ~180 MB first-run
    download never blocks the UI, and repeated launches don't re-download.
    """
    from weightslab import opencode_binary
    opencode_binary.ensure_managed_binary_in_background(reason="weightslab start", logger=logger)


def _prewarm_opencode_or_hint() -> None:
    """Install OpenCode up front (background, logged) so the agent is ready, and
    -- separately -- hint how to sign in when nothing is configured yet.

    Installing the binary is unconditional: it is a free, one-time fetch and is
    what makes `weightslab start` leave the agent usable. Signing in stays
    opt-in (`weightslab agent init`); we only *hint* at it, never do it
    implicitly -- that is the "no agent env found -> no init, just info" rule.
    """
    _prewarm_opencode()
    if not agent_is_configured():
        _log_agent_config_hint()


def ui_start_native(args):
    """`weightslab start`: launch the Weights Studio UI natively (no Docker).

    Serves the pre-built SPA vendored in this package and proxies gRPC-Web to a
    running backend (started by ``wl.serve()``), all from one pure-Python HTTP
    server — like ``tensorboard``, the UI ships in the wheel.

    Serves HTTPS + mTLS to the backend when TLS certs are found in
    $WEIGHTSLAB_CERTS_DIR (else ~/.weightslab-certs; see
    CertAuthManager.from_env_or_default) -- the same rule the backend applies --
    and plain HTTP otherwise. ``--no-certs`` / GRPC_TLS_ENABLED=0 force HTTP.
    """
    try:
        from weightslab.ui import server as ui_server
    except Exception as exc:  # pragma: no cover - import guard
        logger.error(f"Could not load the WeightsLab UI server: {exc}")
        sys.exit(1)

    try:
        from weightslab import __version__ as _version
        from weightslab.utils.telemetry import ping_ui_launch
        ping_ui_launch(_version)
    except Exception as exc:
        logger.debug(f"Telemetry ping failed: {exc}")

    # Resolve (and create) the experiment directory for this run. `start` is
    # UI-only, so we export WEIGHTSLAB_ROOT_LOG_DIR for this process (picked up by
    # a backend launched from the same environment and by the notebook kernel's
    # root_log_dir fallback) and persist it for discovery, then tell the user how
    # to point their training backend at it.
    experiment_dir = _resolve_experiment_dir(getattr(args, "experiment_dir", None))
    os.environ["WEIGHTSLAB_ROOT_LOG_DIR"] = str(experiment_dir)
    os.environ["WL_LAST_EXPERIMENT_DIR"] = str(experiment_dir)
    # An environment variable reaches only THIS process and its children. A
    # training run started from another terminal is a different process tree,
    # so also record the directory in the marker file every later weightslab
    # process reads (weightslab.utils.active_experiment) -- without it, such a
    # run fell through to a throwaway %TEMP% directory while this UI listed an
    # empty reports/ from the directory established here.
    try:
        from weightslab.utils.active_experiment import record_ui_experiment
        record_ui_experiment(experiment_dir)
    except Exception as exc:  # noqa: BLE001 -- advisory record, never fatal
        logger.debug(f"Could not record the active experiment directory: {exc}")
    # Re-recorded below with the resolved ports, once they are known.
    _print_experiment_guidance(experiment_dir)

    # If the agent has been initialized, provision OpenCode up front (in the
    # background) so it is ready the moment the user opens the chat. If it has
    # NOT been initialized, do nothing but log how to enable it -- an
    # unconfigured run stays agent-free and error-free.
    _prewarm_opencode_or_hint()

    ui_host = getattr(args, "host", None) or os.getenv("WEIGHTSLAB_UI_HOST", "0.0.0.0")
    preferred_ui_port, ui_port_source = _resolve_ui_port(args)
    ui_port = preferred_ui_port
    backend_host = (getattr(args, "backend_host", None)
                    or os.getenv("GRPC_BACKEND_HOST", "localhost"))
    backend_port = (getattr(args, "backend_port", None)
                    or int(os.getenv("GRPC_BACKEND_PORT", "50051")))
    open_browser = not getattr(args, "no_browser", False)

    # Never bind the UI server on the same TCP port as the backend gRPC target.
    # If `weightslab start` grabs backend_port first, the training process cannot
    # start its gRPC server and the UI appears disconnected.
    if ui_port == backend_port:
        logger.warning(
            f"Requested UI port {ui_port} matches backend gRPC port {backend_port}; "
            "choosing a random free UI port to avoid collision."
        )
        ui_port = 0

    # TLS/auth: single source of truth is cert-file presence in the certs dir
    # ($WEIGHTSLAB_CERTS_DIR, else ~/.weightslab-certs) -- the same rule the
    # backend applies at import, so both ends agree: a backend that found certs
    # serves TLS and would reject a plaintext UI. GRPC_TLS_ENABLED=0/false or
    # --no-certs force plain HTTP; --certs only makes missing certs a warning.
    certs_dir = None
    grpc_auth_token = None
    want_certs = getattr(args, "certs", False)
    if getattr(args, "no_certs", False):
        logger.info("--no-certs: serving plain HTTP and dialing the backend without TLS.")
    elif want_certs or _tls_allowed_by_env():
        manager = CertAuthManager.from_env_or_default()
        if manager.has_valid_certs():
            certs_dir = str(manager.certs_dir)
            try:
                grpc_auth_token = manager.get_or_create_auth_token()
            except Exception:
                grpc_auth_token = None
            if not want_certs:
                logger.info(
                    f"TLS certs found in {certs_dir}: serving HTTPS and using mTLS to the "
                    "backend. Pass --no-certs for plain HTTP."
                )
        elif want_certs:
            logger.warning(
                f"--certs requested but no valid certs in {manager.certs_dir}. "
                "Run `weightslab se` first. Falling back to unsecured HTTP."
            )
    else:
        logger.info("GRPC_TLS_ENABLED is off: serving plain HTTP.")

    if not ui_server.has_static_assets():
        logger.warning(
            "No bundled UI assets found in this install. The gRPC-Web proxy will "
            "still run, but the web page is unavailable. Build the frontend and "
            "vendor it into this package (weights_studio: `ui/utils/build-and-deploy.sh`, "
            "then `weightslab/ui/utils/sync-frontend.sh`)."
        )

    # If the preferred UI port is taken, fall back to a free one.
    probe_host = "127.0.0.1" if ui_host in ("0.0.0.0", "::", "") else ui_host
    actual_port = ui_server.find_free_port(ui_port, host=probe_host)
    if actual_port != ui_port:
        logger.warning(f"Port {ui_port} is busy; using {actual_port} instead.")
        ui_port = actual_port
    logger.info(f"UI port source: {ui_port_source} (preferred {preferred_ui_port}, using {ui_port})")
    os.environ["WL_LAST_UI_PORT"] = str(ui_port)
    # Now that the ports are settled, stamp them on this UI's record: the
    # backend port is what lets this UI ask for the experiment directory of
    # ITS backend rather than of whichever backend started last -- the
    # difference that matters when two experiments run side by side.
    try:
        from weightslab.utils.active_experiment import record_ui_experiment
        record_ui_experiment(experiment_dir, ui_port=ui_port, backend_port=backend_port)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"Could not record the UI ports: {exc}")

    ui_server.serve_ui(
        ui_host=ui_host,
        ui_port=ui_port,
        backend_host=backend_host,
        backend_port=backend_port,
        open_browser=open_browser,
        certs_dir=certs_dir,
        grpc_auth_token=grpc_auth_token,
        block=True,
        experiment_dir=str(experiment_dir),
    )


def _add_ui_server_flags(p: argparse.ArgumentParser) -> None:
    """Attach flags for the native UI server."""
    p.add_argument('--port', type=int, default=None,
                   help='UI HTTP port (default: ui_port from --config / $WEIGHTSLAB_EXPERIMENT_CONFIG, '
                        'else $WL_LAST_UI_PORT, else $WEIGHTSLAB_UI_PORT, else 8080). '
                        'A busy port falls back to a free one.')
    p.add_argument('--config', default=None,
                   help='Experiment config file to read ui_port from (yaml/yml)')
    p.add_argument('--host', default=None,
                   help='UI bind host (default: $WEIGHTSLAB_UI_HOST, else 0.0.0.0)')
    p.add_argument('--backend-host', dest='backend_host', default=None,
                   help='Backend gRPC host to proxy to (default: $GRPC_BACKEND_HOST, else localhost)')
    p.add_argument('--backend-port', dest='backend_port', type=int, default=None,
                   help='Backend gRPC port to proxy to (default: $GRPC_BACKEND_PORT, else 50051)')
    p.add_argument('--no-browser', dest='no_browser', action='store_true',
                   help='Do not open the web browser automatically')
    tls = p.add_mutually_exclusive_group()
    tls.add_argument('--certs', action='store_true',
                     help='Require TLS: warn if no certs are found. Without either flag, '
                          'HTTPS + mTLS to the backend are used automatically when certs '
                          'exist in $WEIGHTSLAB_CERTS_DIR, else ~/.weightslab-certs '
                          '(generate them with `weightslab se`).')
    tls.add_argument('--no-certs', dest='no_certs', action='store_true',
                     help='Force plain HTTP and a plaintext backend connection, even '
                          'when certs exist (e.g. for a plaintext or tunnelled backend).')


def _add_example_kind_flags(p: argparse.ArgumentParser) -> None:
    """Attach the mutually-exclusive example-kind flags (default: classification)."""
    group = p.add_mutually_exclusive_group()
    group.add_argument("--cls", action="store_const", dest="example_kind", const="cls",
                       help="Run the classification example (default)")
    group.add_argument("--seg", action="store_const", dest="example_kind", const="seg",
                       help="Run the segmentation example")
    group.add_argument("--det", action="store_const", dest="example_kind", const="det",
                       help="Run the detection example")
    group.add_argument("--clus", action="store_const", dest="example_kind", const="clus",
                       help="Run the clustering example")
    group.add_argument("--gen", action="store_const", dest="example_kind", const="gen",
                       help="Run the image-generation example")
    group.add_argument("--3d_det", action="store_const", dest="example_kind", const="3d_det",
                       help="Run the 3D LiDAR point-cloud detection example")
    group.add_argument("--2d_det", action="store_const", dest="example_kind", const="2d_det",
                       help="Run the 2D LiDAR point-cloud detection example")
    group.add_argument("--model", action="store_const", dest="example_kind", const="model",
                       help="Run the standalone model-interaction example (MNIST)")
    group.add_argument("--data", action="store_const", dest="example_kind", const="data",
                       help="Run the standalone data-exploration example (MNIST)")
    group.add_argument("--config", action="store_const", dest="example_kind", const="config",
                       help="Run the standalone config-management example")
    group.add_argument("--logger", action="store_const", dest="example_kind", const="logger",
                       help="Run the standalone logger-and-signals example (MNIST)")
    p.set_defaults(example_kind=_DEFAULT_EXAMPLE)


def agent_init(args):
    """`weightslab agent init`: initialize the AI assistant.

    Provisions the OpenCode binary (Node-free, via weightslab.opencode_binary)
    and then runs `opencode auth login` so the user signs in once. This is the
    explicit opt-in that `weightslab start` / `start example` only *hint* at when
    no agent is configured -- nothing here happens implicitly.
    """
    from weightslab import opencode_api, opencode_binary

    path = None if opencode_binary.prefer_managed() else opencode_binary.find_host_binary()
    if not path:
        logger.info("Provisioning the OpenCode agent binary (no Node.js required)...")
        path = opencode_binary.ensure_managed_binary()
    if not path:
        logger.error(
            "Could not provision OpenCode (offline?). Retry with network access, "
            "or install Node.js 20+ and `npm i -g @opencode/cli`."
        )
        sys.exit(1)
    logger.info(f"OpenCode ready: {path}")

    if getattr(args, "provision_only", False):
        logger.info("Provision-only: skipping interactive sign-in.")
        logger.info(f"Sign in later with: weightslab agent init   (or: {path} auth login)")
        return

    logger.info("Launching `opencode auth login` — follow the prompts to sign in.")
    try:
        command = [str(path), "auth", "login"]
        if (opencode_binary.binary_major(path) or 1) >= 2:
            command.append("--standalone")  # else it leaves a background service running
        rc = subprocess.run(command).returncode
    except KeyboardInterrupt:
        logger.info("Sign-in cancelled. Re-run `weightslab agent init` anytime.")
        return
    if rc != 0:
        logger.warning(
            f"`opencode auth login` exited with code {rc}. "
            "Re-run `weightslab agent init` to try again."
        )
        sys.exit(rc)
    opencode_api.mark_signed_in()
    logger.info("Agent initialized. The assistant is now available in `weightslab start`.")


def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser (banner + detailed command reference).

    The CLI is intentionally minimal — exactly these commands:
        weightslab --help | -h | help
        weightslab se [CERTS_DIR] [--force-certs] [--force-ubuntu]
        weightslab start [DIR] [--port PORT] [--config FILE] [--host HOST]
                         [--backend-host HOST] [--backend-port PORT] [--no-browser]
                         [--certs | --no-certs]
        weightslab start example [--cls|--seg|--det|--clus|--gen|--3d_det|--2d_det
                                  |--model|--data|--config|--logger]
        weightslab cli [--port PORT] [--host HOST]
        weightslab tunnel [ENDPOINT] [--listen-port N] [--listen-host H] [--remote-port N]
        weightslab export --format {cvat,label_studio,v7} [OUTPUT] [--origin O]
                          [--predictions] [--tag TAG ...] [--host H] [--port N]
        weightslab agent init [--provision-only]
    """
    parser = argparse.ArgumentParser(
        prog="weightslab",
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="{se,start,cli,tunnel,export,agent,help}")

    # weightslab se [--force-certs] [--force-ubuntu] [certs_dir]
    se_parser = sub.add_parser("se", help="Set up the secure environment (TLS certs + gRPC auth token)")
    se_parser.add_argument('--force-certs', action='store_true', help='Regenerate certificates even if they already exist')
    se_parser.add_argument('--force-ubuntu', action='store_true',
                           help='Windows only: generate certs with the bash script through WSL/Ubuntu '
                                'instead of the default PowerShell script (no effect on Linux/macOS)')
    se_parser.add_argument('certs_dir', nargs='?', default=None,
                           help='Custom directory for certs/token (default: $WEIGHTSLAB_CERTS_DIR or ~/.weightslab-certs)')

    # weightslab cli [--port N] [--host H]
    cli_parser = sub.add_parser(
        "cli", help="Open an interactive terminal connected to the running experiment")
    cli_parser.add_argument('--port', type=int, default=None,
                            help='CLI server port (default: auto-discover the running experiment)')
    cli_parser.add_argument('--host', default=None,
                            help='CLI server host (default: localhost)')

    # weightslab tunnel ENDPOINT [--listen-port N] [--listen-host H] [--remote-port N]
    tunnel_parser = sub.add_parser(
        "tunnel",
        help="Forward a remote gRPC backend (e.g. a Colab run via `ngrok tcp 50051`) "
             "to a local port so `weightslab start` can proxy to it")
    tunnel_parser.add_argument(
        'endpoint', nargs='?', default=None,
        help="Remote backend endpoint host:port (e.g. bore.pub:12345). "
             "A tcp:// prefix is accepted. Default: $WEIGHTSLAB_TUNNEL_ENDPOINT.")
    tunnel_parser.add_argument(
        '--listen-port', '-p', type=int, default=DEFAULT_LISTEN_PORT,
        help=f"Local port to expose (default: {DEFAULT_LISTEN_PORT} — the port `weightslab start` proxies to)")
    tunnel_parser.add_argument(
        '--listen-host', default=None,
        help="Local interface to bind (default: 127.0.0.1 on Windows/macOS, 0.0.0.0 on Linux)")
    tunnel_parser.add_argument(
        '--remote-port', type=int, default=None,
        help="Remote port, if not included in ENDPOINT")

    # weightslab export --format FMT [OUTPUT] [--origin O] [--predictions] [--host H] [--port N]
    export_parser = sub.add_parser(
        "export",
        help="Export bounding-box/segmentation annotations from a running "
             "experiment to a relabeling-tool format (CVAT, Label Studio, or V7/Darwin)")
    export_parser.add_argument(
        '--format', '-f', required=True, choices=['cvat', 'label_studio', 'v7'],
        help="Target format: 'cvat' (XML), 'label_studio' (JSON), or 'v7' (Darwin JSON, zipped)")
    export_parser.add_argument(
        'output', nargs='?', default=None,
        help="Output file path or directory (default: current directory, using "
             "the format's default filename)")
    export_parser.add_argument(
        '--origin', default=None,
        help="Restrict to one registered split/loader (e.g. train_loader). Default: all splits.")
    export_parser.add_argument(
        '--predictions', action='store_true',
        help="Export model predictions instead of ground-truth targets.")
    export_parser.add_argument(
        '--tag', dest='tags', action='append', default=None,
        help="Restrict to samples carrying this tag (e.g. ToReview). Repeat "
             "for multiple tags -- a sample matching ANY of them is included. "
             "Default: all samples.")
    export_parser.add_argument(
        '--host', default=None, help="Backend host to connect to (default: 127.0.0.1)")
    export_parser.add_argument(
        '--port', type=int, default=None,
        help="Backend gRPC port to connect to (default: $GRPC_BACKEND_PORT or 50051)")

    # weightslab start [DIR] [--port N ...]  -> native UI server for an experiment dir
    # weightslab start example [--cls|...]   -> bundled example (rewritten in main()
    #                                           to the `example` alias below, because a
    #                                           positional DIR cannot coexist with a
    #                                           nested `example` subcommand in argparse)
    start_parser = sub.add_parser(
        "start",
        help="Start the Weights Studio UI natively (no Docker) for an experiment "
             "directory; or `start example` to run a bundled example")
    start_parser.add_argument(
        "experiment_dir", nargs="?", default=None,
        help="Experiment directory to use as the root_log_dir (created if missing). "
             "Omit to create a fresh, randomly-named directory under the current "
             "folder. Holds this run's checkpoints, logs and notebook.ipynb.")
    # Flags on the bare `start` command launch the native UI server.
    _add_ui_server_flags(start_parser)

    # Tolerate the swapped order: `weightslab example start [flags]` (and bare
    # `weightslab example`) behave exactly like `weightslab start example`. Hidden
    # from --help on purpose — a forgiving fallback. No help= at all: argparse
    # lists every subparser given one, and help=SUPPRESS prints "==SUPPRESS==".
    example_alias = sub.add_parser("example")
    example_alias_sub = example_alias.add_subparsers(dest="example_action")
    example_alias_start = example_alias_sub.add_parser(
        "start", help="Start a bundled PyTorch example (default: classification)")
    _add_example_kind_flags(example_alias_start)

    # weightslab agent init [--provision-only]
    agent_parser = sub.add_parser(
        "agent", help="Manage the AI assistant (OpenCode), e.g. `weightslab agent init`")
    agent_sub = agent_parser.add_subparsers(dest="agent_action", metavar="{init}")
    agent_init_parser = agent_sub.add_parser(
        "init", help="Provision OpenCode and sign in so the assistant is ready to use")
    agent_init_parser.add_argument(
        "--provision-only", action="store_true",
        help="Only download/verify the OpenCode binary; skip the interactive "
             "sign-in (for headless/CI environments).")

    sub.add_parser("help", help="Show this help message")

    return parser


def main():
    argv = sys.argv[1:]
    # `weightslab start example ...` routes to the bundled-example flow. The
    # `start` command takes an optional experiment-dir positional, which cannot
    # coexist with a nested `example` subcommand in argparse, so rewrite it to
    # the equivalent top-level alias `weightslab example start ...`.
    if argv[:2] == ["start", "example"]:
        argv = ["example", "start"] + argv[2:]

    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "help" or args.command is None:
        parser.print_help()
    elif args.command == "cli":
        cli_connect(args)
    elif args.command == "tunnel":
        from weightslab.tunnel import tunnel_connect
        tunnel_connect(args)
    elif args.command == "export":
        export_annotations_cli(args)
    elif args.command == "se":
        ui_secure_environment(args)
    elif args.command == "start":
        # Bare `weightslab start [DIR]` -> launch the native UI ( `start example`
        # was rewritten to the `example` command above).
        ui_start_native(args)
    elif args.command == "example":
        # Alias for `start example` — tolerate the swapped subcommand order.
        example_start(args)
    elif args.command == "agent":
        if getattr(args, "agent_action", None) == "init":
            agent_init(args)
        else:
            _build_parser().parse_args(["agent", "--help"])
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
