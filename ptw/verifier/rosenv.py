"""Helpers that start MoveIt workers in a clean ROS environment, separate from the ML virtualenv."""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKER_PKG = REPO / "ros_ws" / "src" / "ptw_moveit_worker"
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
SYSTEM_PYTHON = "/usr/bin/python3"
SAFE_DOMAINS = 102  # ROS_DOMAIN_ID 0..101 is the safe range on Linux
_ROS_PREFIXES = ("ROS_", "AMENT_", "COLCON_", "RMW_", "RCUTILS_")

__all__ = [
    "REPO",
    "ROS_SETUP",
    "SAFE_DOMAINS",
    "SYSTEM_PYTHON",
    "WORKER_PKG",
    "clean_ros_env",
    "lane_env",
    "ros_worker_command",
    "spawn_worker",
    "stop_process",
    "wait_ready",
]


# --- spawning workers ----------------------------------------------------------


def clean_ros_env(domain_id: int, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The worker's environment: no venv, no inherited PYTHONPATH/PYTHONHOME, its own ROS domain, localhost only."""
    src = dict(os.environ if base is None else base)
    venvs = {p for p in (src.get("VIRTUAL_ENV"), sys.prefix if sys.prefix != sys.base_prefix else None) if p}
    env = {k: v for k, v in src.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    path = [p for p in env.get("PATH", "").split(os.pathsep) if p and not any(p.startswith(v) for v in venvs)]
    env["PATH"] = os.pathsep.join(path or ["/usr/bin", "/bin"])
    env.update(
        ROS_DOMAIN_ID=str(int(domain_id)),
        ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    return env


def ros_worker_command(
    socket_path: str | Path,
    config_dir: str | Path = REPO / "configs",
    cache_dir: str | Path | None = None,
    pkg: str | Path = WORKER_PKG,
) -> list[str]:
    """argv for one MoveIt worker under system Python + /opt/ros/jazzy (never the ML venv)."""
    args = ["--socket", str(socket_path), "--config-dir", str(config_dir)]
    if cache_dir is not None:
        args += ["--cache-dir", str(cache_dir)]
    cmd = (
        f"source {ROS_SETUP} && export PYTHONPATH={shlex.quote(str(pkg))}:$PYTHONPATH && "
        f"exec {SYSTEM_PYTHON} -m ptw_moveit_worker.worker {' '.join(shlex.quote(a) for a in args)}"
    )
    return ["bash", "-c", cmd]


def spawn_worker(argv: Sequence[str], env: Mapping[str, str], log_path: str | Path) -> subprocess.Popen:
    """Start a worker with stdout+stderr appended to `log_path`."""
    log = open(log_path, "ab")  # noqa: SIM115 - owned by the process; closed in stop_process
    proc = subprocess.Popen(list(argv), env=dict(env), stdout=log, stderr=subprocess.STDOUT, cwd=REPO)
    proc._ptw_log = log  # type: ignore[attr-defined]
    return proc


def _log_tail(log_path: str | Path, n: int = 4000) -> str:
    try:
        return Path(log_path).read_bytes()[-n:].decode(errors="replace")
    except OSError:
        return ""


def wait_ready(proc: subprocess.Popen, sock: str | Path, timeout_s: float, log_path: str | Path) -> str:
    """Wait until the worker answers ping on `sock`; return its verifier_version."""
    deadline = time.monotonic() + timeout_s
    sock = Path(sock)
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"worker exited early (rc {proc.returncode}):\n{_log_tail(log_path)}")
        if sock.exists():
            v = _ping(sock)
            if v is not None:
                return v
        if time.monotonic() > deadline:
            raise RuntimeError(f"worker did not come up in {timeout_s:.0f} s:\n{_log_tail(log_path)}")
        time.sleep(0.1)


def stop_process(proc: subprocess.Popen | None, grace_s: float = 10.0, term: bool = True) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate() if term else proc.kill()
            proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        except ProcessLookupError:
            pass
    log = getattr(proc, "_ptw_log", None)
    if log is not None:
        log.close()


def lane_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """A .venv subprocess's environment: the caller's, minus PYTHONPATH/PYTHONHOME and every ROS/AMENT variable (and
    /opt/ros entries of PATH-like lists), so a sourced ROS shell cannot leak ROS packages into the venv.
    """
    src = dict(os.environ if base is None else base)
    env = {k: v for k, v in src.items() if k not in ("PYTHONPATH", "PYTHONHOME", "CMAKE_PREFIX_PATH")
           and not k.startswith(_ROS_PREFIXES)}  # fmt: skip
    for k in ("PATH", "LD_LIBRARY_PATH", "PKG_CONFIG_PATH"):
        if k in env:
            kept = [p for p in env[k].split(os.pathsep) if p and not p.startswith("/opt/ros/")]
            if kept:
                env[k] = os.pathsep.join(kept)
            else:
                del env[k]
    return env


def _ping(sock: Path, timeout_s: float = 5.0) -> str | None:
    """verifier_version from a worker's ping, or None if it does not answer yet."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout_s)
            s.connect(str(sock))
            f = s.makefile("rwb")
            f.write(b'{"op":"ping"}\n')
            f.flush()
            resp = json.loads(f.readline() or b"null")
    except (OSError, ValueError):
        return None
    if isinstance(resp, dict) and resp.get("ok") is True:
        return str(resp.get("verifier_version"))
    return None
