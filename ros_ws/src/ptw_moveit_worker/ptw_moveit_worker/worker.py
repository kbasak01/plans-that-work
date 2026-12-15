"""MoveIt feasibility worker. Runs under system Python with ROS 2 Jazzy, not in the ML virtualenv.

Serves JSON lines on a Unix socket: ping, load_scene, static_check and plan.

    source /opt/ros/jazzy/setup.bash
    PYTHONPATH=ros_ws/src/ptw_moveit_worker python3 -m ptw_moveit_worker.worker \
        --socket /tmp/ptw_w0.sock --config-dir configs/
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ptw_moveit_worker import geometry as G
from ptw_moveit_worker.memo import IKMemo

FLUSH_INTERVAL_S = 2.0
DEFAULT_BUDGET_S = 10.0  # plan: outer wall-clock cap when the request gives no budget_s


class App:
    """Request dispatch."""

    def __init__(self, cfg: G.Configs, verifier_version: str, memo: IKMemo):
        from ptw_moveit_worker.backend import StaticChecker  # ROS imports only here
        from ptw_moveit_worker.planner import MotionPlanner, Ros

        self.verifier_version = verifier_version
        self.memo = memo
        self.ros = Ros()
        self.checker = StaticChecker(cfg, memo, model=self.ros.model)
        self.planner = MotionPlanner(self.checker, self.ros)
        self.lock = threading.Lock()

    def handle_line(self, raw: bytes) -> dict[str, Any]:
        try:
            req = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as e:
            return {"ok": False, "error": f"bad_json: {e}"}
        if not isinstance(req, dict):
            return {"ok": False, "error": "bad_request: expected a JSON object"}
        with self.lock:
            try:
                return self.handle(req)
            except G.SceneOverlap as e:
                return {"ok": False, "error": str(e)}
            except G.SceneError as e:
                return {"ok": False, "error": f"bad_request: {e}"}
            except Exception as e:  # noqa: BLE001 - the worker must survive any request
                print(f"ptw_moveit_worker: internal error on {req.get('op')!r}: {e!r}", file=sys.stderr)
                return {"ok": False, "error": f"internal: {type(e).__name__}: {e}"}

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        if op == "ping":
            return {"ok": True, "verifier_version": self.verifier_version}
        if op == "load_scene":
            if "scene" not in req:
                raise G.SceneError("load_scene needs 'scene'")
            return {"ok": True, "signature": self.checker.load_scene(req["scene"])}
        if op == "static_check":
            sig = req.get("signature")
            if not isinstance(sig, str):
                raise G.SceneError("static_check needs 'signature'")
            res = self.checker.static_check(
                sig, req.get("object"), req.get("grasp"), req.get("placement"), req.get("support")
            )
            return res.response()
        if op == "plan":
            return self.plan(req)
        return {"ok": False, "error": f"unknown_op: {op!r}"}

    def plan(self, req: dict[str, Any]) -> dict[str, Any]:
        sig = req.get("signature")
        if not isinstance(sig, str):
            raise G.SceneError("plan needs 'signature'")
        seed = req.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise G.SceneError("seed must be an integer")
        budget = req.get("budget_s", DEFAULT_BUDGET_S)
        if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not budget > 0:
            raise G.SceneError("budget_s must be a positive number")
        r = self.planner.plan(
            sig, req.get("object"), req.get("grasp"), req.get("placement"), float(budget), req.get("support")
        )
        out: dict[str, Any] = {"result": r.result, "trajectory_id": r.trajectory_id, "seed": seed}
        if r.final_pose is not None:
            out["final_pose"] = r.final_pose
        if r.planners is not None:
            out["planners"] = r.planners
        if r.static_reason is not None:
            out["static_reason"] = r.static_reason
        if r.detail is not None:
            out["detail"] = r.detail
        if req.get("return_trajectory") is True and r.segments:
            out["segments"] = r.segments
        return out

    def maybe_flush(self) -> None:
        with self.lock:
            if self.memo.dirty:
                self.memo.flush()


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        app: App = self.server.app  # type: ignore[attr-defined]
        for raw in self.rfile:
            if not raw.strip():
                continue
            resp = app.handle_line(raw)
            try:
                self.wfile.write((json.dumps(resp, separators=(",", ":"), sort_keys=True) + "\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ptw_moveit_worker", description=__doc__.split("\n")[0])
    p.add_argument("--socket", required=True, help="Unix socket path to listen on")
    p.add_argument("--config-dir", required=True, help="directory with verifier_<v>.yaml and objects_<v>.yaml")
    p.add_argument("--cache-dir", default=None, help="persist the IK memo as <dir>/<verifier_version>.json")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = G.load_configs(args.config_dir)
    except G.ConfigError as e:
        print(f"ptw_moveit_worker: {e}", file=sys.stderr)
        return 2
    vv = G.compute_verifier_version(cfg)
    memo = IKMemo(vv, args.cache_dir)
    app = App(cfg, vv, memo)

    sock = Path(args.socket)
    if sock.exists():
        sock.unlink()
    sock.parent.mkdir(parents=True, exist_ok=True)
    server = _Server(str(sock), _Handler)
    server.app = app  # type: ignore[attr-defined]

    stop = threading.Event()

    def _stop(signum: int, frame: Any) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
    t.start()
    print(
        f"ptw_moveit_worker: listening on {sock} verifier_version={vv} memo_entries={len(memo)} pid={os.getpid()}",
        file=sys.stderr,
        flush=True,
    )
    last_flush = time.monotonic()
    try:
        while not stop.wait(0.2):
            if time.monotonic() - last_flush >= FLUSH_INTERVAL_S:
                app.maybe_flush()
                last_flush = time.monotonic()
    finally:
        server.shutdown()
        server.server_close()
        app.maybe_flush()
        if sock.exists():
            sock.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
