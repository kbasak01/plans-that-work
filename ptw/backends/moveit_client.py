"""Feasibility backend that talks to a MoveIt worker or the verifier pool over a Unix socket."""

from __future__ import annotations

import errno
import json
import socket
import threading
import time
from typing import Any

from ptw.core.candidates import Grasp
from ptw.core.scene import Pose, Scene
from ptw.verifier.protocol import ActionResult, BackendTimeout, ProtocolError, WorkerDied

__all__ = ["MoveItBackend"]

PLAN_RESULTS = ("pass", "timeout", "fail")


def _pose(p: Pose) -> dict[str, float]:
    return {"x": float(p.x), "y": float(p.y), "z": float(p.z), "yaw": float(p.yaw)}


def _scene_dict(scene: Scene | dict[str, Any]) -> dict[str, Any]:
    return scene.to_dict() if isinstance(scene, Scene) else scene


def _error(resp: dict[str, Any]) -> Exception:
    """The exception for an error reply."""
    err = str(resp.get("error", resp))
    if err.startswith("worker_unavailable"):
        return BackendTimeout(err)
    return ProtocolError(err)


class MoveItBackend:
    """FeasibilityBackend client."""

    def __init__(
        self,
        socket_path: str = "/tmp/ptw.sock",
        timeout_s: float | None = 60.0,
        plan_timeout_margin_s: float = 20.0,
        pool_timeout_s: float | None = None,
        connect_retry_s: float = 10.0,
    ) -> None:
        self.socket_path = str(socket_path)
        self.timeout_s = timeout_s
        self.plan_timeout_margin_s = float(plan_timeout_margin_s)
        self.pool_timeout_s = pool_timeout_s  # verify_* pool ops: None = wait as long as the pool needs
        self.connect_retry_s = float(connect_retry_s)  # retry EAGAIN / ECONNREFUSED / ENOENT this long, with backoff
        self._sock: socket.socket | None = None
        self._f: Any = None
        self._lock = threading.Lock()
        self._version: str | None = None
        self.timeouts = 0
        self.plan_log: list[dict[str, Any]] = []

    # --- transport ---------------------------------------------------------------------------------------------
    def _connect(self) -> None:
        """Connect, retrying transient refusals (a full listen backlog gives EAGAIN on Unix sockets; a starting server
        gives ENOENT or ECONNREFUSED) with exponential backoff for up to connect_retry_s seconds.
        """
        deadline = time.monotonic() + self.connect_retry_s
        delay = 0.01
        while True:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.settimeout(10.0)
                s.connect(self.socket_path)
            except OSError as e:
                s.close()
                transient = e.errno in (errno.EAGAIN, errno.ECONNREFUSED, errno.ENOENT)
                left = deadline - time.monotonic()
                if transient and left > 0:
                    time.sleep(min(delay, left))
                    delay = min(delay * 2, 0.5)
                    continue
                raise WorkerDied(f"cannot connect to {self.socket_path}: {e}") from e
            self._sock, self._f = s, s.makefile("rwb")
            return

    def close(self) -> None:
        for x in (self._f, self._sock):
            if x is not None:
                try:
                    x.close()
                except OSError:
                    pass
        self._sock = self._f = None

    def _call(self, req: dict[str, Any], timeout_s: float | None = -1.0) -> dict[str, Any]:
        """Send one request, read one reply. timeout_s=-1 means self.timeout_s; None waits forever."""
        t = self.timeout_s if timeout_s == -1.0 else timeout_s
        line = (json.dumps(req, separators=(",", ":")) + "\n").encode()
        with self._lock:
            if self._sock is None:
                self._connect()
            assert self._sock is not None
            try:
                self._sock.settimeout(t)
                self._f.write(line)
                self._f.flush()
                raw = self._f.readline()
            except TimeoutError as e:
                self.close()
                self.timeouts += 1
                raise BackendTimeout(f"{req.get('op')}: no reply within {t:.1f} s") from e
            except (ConnectionResetError, BrokenPipeError, OSError, ValueError) as e:
                self.close()
                raise WorkerDied(f"{req.get('op')}: {type(e).__name__}: {e}") from e
            if not raw:
                self.close()
                raise WorkerDied(f"{req.get('op')}: connection closed (EOF)")
        try:
            resp = json.loads(raw)
        except ValueError as e:
            raise ProtocolError(f"{req.get('op')}: unparseable reply {raw[:200]!r}") from e
        if not isinstance(resp, dict):
            raise ProtocolError(f"{req.get('op')}: reply is not an object")
        return resp

    def _ok(self, req: dict[str, Any], timeout_s: float | None = -1.0) -> dict[str, Any]:
        resp = self._call(req, timeout_s)
        if resp.get("ok") is not True:
            raise _error(resp)
        return resp

    # --- FeasibilityBackend --------------------------------------------------------------------------------------
    def ping(self) -> dict[str, Any]:
        resp = self._ok({"op": "ping"})
        self._version = str(resp["verifier_version"])
        return resp

    def version(self) -> str:
        if self._version is None:
            self.ping()
        assert self._version is not None
        return self._version

    def load_scene(self, scene: Scene | dict[str, Any]) -> str:
        return str(self._ok({"op": "load_scene", "scene": _scene_dict(scene)})["signature"])

    def static_check(
        self, signature: str, obj: str, grasp: Grasp, placement: Pose, support: str | None = None
    ) -> tuple[bool, str]:
        req: dict[str, Any] = {
            "op": "static_check",
            "signature": signature,
            "object": obj,
            "grasp": {"name": grasp.name},
            "placement": _pose(placement),
        }
        if support is not None:
            req["support"] = support
        resp = self._call(req)
        if resp.get("ok") is True:
            return True, "pass"
        if "reason" in resp and "error" not in resp:
            return False, str(resp["reason"])
        raise _error(resp)

    def plan(
        self,
        signature: str,
        obj: str,
        grasp: Grasp,
        placement: Pose,
        seed: int,
        budget_s: float,
        support: str | None = None,
    ) -> str:
        req: dict[str, Any] = {
            "op": "plan",
            "signature": signature,
            "object": obj,
            "grasp": {"name": grasp.name},
            "placement": _pose(placement),
            "seed": int(seed),
            "budget_s": float(budget_s),
        }
        if support is not None:
            req["support"] = support
        resp = self._call(req, max(float(budget_s), 0.0) + self.plan_timeout_margin_s)
        r = resp.get("result")
        if r not in PLAN_RESULTS:
            raise _error(resp)
        self.plan_log.append({"result": r, "detail": resp.get("detail"), "planners": resp.get("planners")})
        return str(r)

    # --- pool ops ------------------------------------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        return dict(self._ok({"op": "stats"})["stats"])

    def verify_action(
        self,
        scene: Scene | dict[str, Any],
        action: dict[str, Any],
        index: int = 0,
        budget: dict[str, Any] | None = None,
    ) -> tuple[ActionResult, bool]:
        """Pool op: the verdict on one action (cached or computed) and whether it came from the cache."""
        req: dict[str, Any] = {"op": "verify_action", "scene": _scene_dict(scene), "action": action, "index": index}
        if budget is not None:
            req["budget"] = budget
        resp = self._ok(req, self.pool_timeout_s)
        return ActionResult.from_dict(resp["result"]), bool(resp.get("cached", False))

    def verify_plan(
        self,
        scene: Scene | dict[str, Any],
        goal: Any,
        output: str | dict[str, Any],
        task_id: str = "",
        budget: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pool op: the rollout of one model output (raw text or plan JSON)."""
        return self.verify_plan_flags(scene, goal, output, task_id, budget)[0]

    def verify_plan_flags(
        self,
        scene: Scene | dict[str, Any],
        goal: Any,
        output: str | dict[str, Any],
        task_id: str = "",
        budget: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[bool]]:
        """Pool op verify_plan: (rollout, one `cached` flag per verified action: True if no lane ran for it)."""
        req: dict[str, Any] = {
            "op": "verify_plan",
            "scene": _scene_dict(scene),
            "goal": goal,
            "output": output,
            "task_id": task_id,
        }
        if budget is not None:
            req["budget"] = budget
        resp = self._ok(req, self.pool_timeout_s)
        return dict(resp["rollout"]), [bool(x) for x in resp.get("cached", [])]

    def verify_group(
        self, task: dict[str, Any], outputs: list[str | dict[str, Any]], budget: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Pool op: rollouts of a GRPO group's outputs for one task ({task_id, scene | objects+fixtures, goal}), in output
        order.
        """
        return self.verify_group_flags(task, outputs, budget)[0]

    def verify_group_flags(
        self, task: dict[str, Any], outputs: list[str | dict[str, Any]], budget: dict[str, Any] | None = None
    ) -> tuple[list[dict[str, Any]], list[list[bool]]]:
        """Pool op verify_group: (rollouts as verify_group returns them, one list of per-action `cached` flags per output:
        True if no lane ran the action for this request, a cache hit or a single-flight join; [] for an output that
        failed).
        """
        req: dict[str, Any] = {"op": "verify_group", "task": task, "outputs": outputs}
        if budget is not None:
            req["budget"] = budget
        resp = self._ok(req, self.pool_timeout_s)
        rollouts = list(resp["rollouts"])
        flags = resp.get("cached")
        if not isinstance(flags, list) or len(flags) != len(rollouts):
            flags = [[] for _ in rollouts]
        return rollouts, [[bool(x) for x in (f or [])] for f in flags]

    def __enter__(self) -> MoveItBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
