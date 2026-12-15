"""One pool lane: a subprocess that verifies actions against a single MoveIt worker.

python -m ptw.verifier.lane --socket <worker socket>
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import traceback
from typing import Any

from ptw.backends.moveit_client import MoveItBackend
from ptw.core.config import load_objects_config, load_verifier_config
from ptw.core.scene import Catalog, Scene
from ptw.core.schema import Destination, Move
from ptw.verifier.protocol import BackendTimeout, ProtocolError, WorkerDied
from ptw.verifier.sequential import verify_action


def move_from_action(action: dict[str, Any]) -> Move:
    """An action dict (sequential.action_dict / model-output JSON) as a Move; no validation beyond shape."""
    d = action["destination"]
    return Move(
        str(action["object"]),
        Destination(str(d["type"]), d.get("region"), d.get("relation"), d.get("anchor"), d.get("target")),
    )


def budget_cfg(vcfg: dict[str, Any], budget: tuple[int, float] | list[Any] | None) -> dict[str, Any]:
    """A copy of the verifier config with budget (mtc_max_pairs, mtc_max_seconds); the config itself if None."""
    if budget is None:
        return vcfg
    cfg = copy.deepcopy(vcfg)
    cfg["budget"]["mtc_max_pairs"] = int(budget[0])
    cfg["budget"]["mtc_max_seconds"] = float(budget[1])
    return cfg


class Lane:
    def __init__(self, socket_path: str, plan_timeout_margin_s: float = 20.0,
                 op_timeout_s: float = 120.0) -> None:  # fmt: skip
        self.catalog = Catalog(load_objects_config(), load_verifier_config())
        self.backend = MoveItBackend(socket_path, timeout_s=op_timeout_s, plan_timeout_margin_s=plan_timeout_margin_s,
                                     connect_retry_s=2.0)  # fmt: skip

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        if op == "ping":
            self.backend._version = None  # re-ask: the worker may have been restarted
            return {"ok": True, "verifier_version": self.backend.version()}
        if op != "verify_action":
            return {"ok": False, "kind": "internal", "error": f"unknown lane op {op!r}"}
        scene = Scene.from_dict(req["scene"])
        move = move_from_action(req["action"])
        cfg = budget_cfg(self.catalog.vcfg, req.get("budget"))
        t0 = self.backend.timeouts
        self.backend.plan_log = []
        res = verify_action(scene, self.catalog, move, self.backend, cfg, None, int(req.get("index", 0)))
        return {
            "ok": True,
            "result": res.to_dict(),
            "timed_out": self.backend.timeouts > t0,
            "plans": self.backend.plan_log,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ptw.verifier.lane")
    ap.add_argument("--socket", required=True, help="the worker's Unix socket")
    ap.add_argument("--plan-timeout-margin", type=float, default=20.0)
    ap.add_argument("--op-timeout", type=float, default=120.0)
    args = ap.parse_args(argv)
    lane = Lane(args.socket, args.plan_timeout_margin, args.op_timeout)
    out = sys.stdout.buffer
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        rid = None
        try:
            req = json.loads(raw)
            rid = req.get("id")
            resp = lane.handle(req)
        except ProtocolError as e:
            resp = {"ok": False, "kind": "protocol", "error": str(e)}
        except (WorkerDied, BackendTimeout) as e:  # outside a pair loop (ping, version): the worker is unusable
            resp = {"ok": False, "kind": "worker_died", "error": f"{type(e).__name__}: {e}"}
        except Exception as e:  # noqa: BLE001 - a lane reports, the pool decides
            traceback.print_exc(file=sys.stderr)
            resp = {"ok": False, "kind": "internal", "error": f"{type(e).__name__}: {e}"}
        resp["id"] = rid
        out.write((json.dumps(resp, separators=(",", ":")) + "\n").encode())
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
