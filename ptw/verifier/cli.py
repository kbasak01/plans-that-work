"""Verifier pool command line.

python -m ptw.verifier.cli serve --workers N --socket PATH [--cache PATH]
python -m ptw.verifier.cli verify --tasks FILE --predictions FILE --socket PATH --out FILE
python -m ptw.verifier.cli cache-merge --src FILE --dst FILE
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
from pathlib import Path
from typing import Any

from ptw.backends.moveit_client import MoveItBackend
from ptw.verifier.cache import merge
from ptw.verifier.pool import PoolConfig, serve_forever


def _pool_config(a: argparse.Namespace, workers: int) -> PoolConfig:
    return PoolConfig(
        workers=workers,
        socket_path=getattr(a, "socket", None),
        cache_path=getattr(a, "cache", None),
        ik_cache_dir=a.ik_cache_dir,
        domain_base=a.domain_base,
        work_dir=a.work_dir,
        plan_timeout_margin_s=a.plan_timeout_margin,
        op_timeout_s=a.op_timeout,
    )


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def cmd_verify(a: argparse.Namespace) -> int:
    tasks = {str(t["task_id"]): t for t in _read_jsonl(a.tasks)}
    preds = _read_jsonl(a.predictions)
    budget = None if a.budget_seconds is None else {"mtc_max_seconds": a.budget_seconds}
    local = threading.local()

    def one(p: dict[str, Any]) -> dict[str, Any]:
        if not hasattr(local, "c"):
            local.c = MoveItBackend(a.socket, timeout_s=None)
        t = tasks[str(p["task_id"])]
        scene = t["scene"] if "scene" in t else t
        output = p.get("raw_text") if p.get("raw_text") is not None else p.get("plan")
        return local.c.verify_plan(scene, t["goal"], output, task_id=str(p["task_id"]), budget=budget)

    with cf.ThreadPoolExecutor(max_workers=max(1, a.clients)) as ex:
        rollouts = list(ex.map(one, preds))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rollouts))
    print(f"ptw.verifier.cli verify: {len(rollouts)} rollouts -> {out}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ptw.verifier.cli", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def pool_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--ik-cache-dir", default=None, help="the workers' persisted IK memo directory")
        p.add_argument("--domain-base", type=int, default=40, help="worker i uses ROS_DOMAIN_ID (base + i) mod 102")
        p.add_argument("--work-dir", default=None, help="worker sockets and logs (default: a temp dir)")
        p.add_argument("--plan-timeout-margin", type=float, default=20.0,
                       help="worker socket timeout for plan = budget_s + this")  # fmt: skip
        p.add_argument("--op-timeout", type=float, default=120.0, help="worker socket timeout for other ops")

    s = sub.add_parser("serve", help="start the pool and serve its socket until SIGTERM")
    s.add_argument("--workers", type=int, required=True)
    s.add_argument("--socket", required=True)
    s.add_argument("--cache", default=None, help="verdict cache JSONL (append-only, first verdict final)")
    pool_args(s)

    v = sub.add_parser("verify", help="score predictions against a running pool -> rollouts.jsonl")
    v.add_argument("--tasks", required=True)
    v.add_argument("--predictions", required=True)
    v.add_argument("--socket", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--clients", type=int, default=8)
    v.add_argument(
        "--budget-seconds", type=float, default=None, help="override mtc_max_seconds (evaluation recheck: 60)"
    )

    m = sub.add_parser("cache-merge", help="append src entries whose keys dst lacks (first verdict final)")
    m.add_argument("--src", required=True)
    m.add_argument("--dst", required=True)

    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "serve":
        return serve_forever(_pool_config(a, a.workers))
    if a.cmd == "verify":
        return cmd_verify(a)
    if a.cmd == "cache-merge":
        n = merge(a.src, a.dst)
        print(f"ptw.verifier.cli cache-merge: {n} new entries {a.src} -> {a.dst}", file=sys.stderr)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
