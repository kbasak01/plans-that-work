"""Short SFT target plans: for each feasible train task, search for a shorter plan than the witness and verify it on the
MoveIt pool.

    python scripts/build_short_targets.py --in DATA/train.jsonl --out DATA/sft/train_sft.jsonl --socket POOL.sock
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

RECHECK_S = 60.0


def candidate(rec: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str]:
    """(short plan actions, rule) from the trace, or (None, why)."""
    t = rec.get("label_trace") or {}
    wit = (rec.get("witness_plan") or {}).get("plan") or []
    gms = [g["action"] for g in t.get("goal_moves", [])]
    d = rec.get("difficulty")
    if d == "d0":
        if "d0_routes" in t:
            return list(t["d0_routes"]), "d0_routes"
        if "d0_order" in t:
            return [gms[k] for k in t["d0_order"]], "d0_order"
        return None, "d0_without_order"
    if d in ("d1", "d2"):
        if "goal_moves_final" in t:
            gms = list(t["goal_moves_final"])
        blk = sorted({i for st in t.get("steps", []) if "resolvers" in st for i in st["resolvers"]})
        if any(i >= len(wit) for i in blk):
            return None, "resolver_out_of_range"
        return [wit[i] for i in blk] + [gms[k] for k in t.get("goal_order", [])], "blockers_then_goal"
    return None, f"difficulty_{d}"


def problems(ro: dict[str, Any], n: int) -> list[str]:
    p = []
    if not ro.get("parse_ok"):
        p.append(f"parse error {ro.get('parse_error')!r}")
    acts = ro.get("actions") or []
    p += [
        f"action {a.get('index')}: {a.get('outcome')} {a.get('reason_code')}"
        for a in acts
        if a.get("outcome") != "pass"
    ]
    if len(acts) != n or ro.get("executed_prefix") != n:
        p.append(f"executed {ro.get('executed_prefix')} of {n}")
    if not ro.get("goal_met"):
        p.append("goal not met")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="inp", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--clients", type=int, default=24)
    a = ap.parse_args(argv)
    from ptw.backends.moveit_client import MoveItBackend

    if a.out.exists():
        print(f"refusing to overwrite {a.out}", file=sys.stderr)
        return 2
    lines = a.inp.read_text(encoding="utf-8").splitlines()
    recs = [json.loads(x) for x in lines]
    with MoveItBackend(a.socket, timeout_s=30.0) as b:
        version = b.version()
    vv = {r.get("verifier_version") for r in recs}
    if vv != {version}:
        print(f"pool backend {version} but records carry {sorted(vv)}", file=sys.stderr)
        return 2

    local = threading.local()

    def client() -> MoveItBackend:
        if not hasattr(local, "b"):
            local.b = MoveItBackend(a.socket, timeout_s=300.0, pool_timeout_s=None)
        return local.b

    def one(i: int) -> dict[str, Any]:
        rec = recs[i]
        e: dict[str, Any] = {
            "task_id": rec["task_id"],
            "difficulty": rec.get("difficulty"),
            "family": rec.get("family"),
        }
        wit = rec["witness_plan"]["plan"]
        plan, rule = candidate(rec)
        e["rule"], e["witness_moves"] = rule, len(wit)
        if plan is None:
            e["status"] = "no_candidate"
            return e
        e["short_moves"] = len(plan)
        if len(plan) >= len(wit):
            e["status"] = "not_shorter"
            return e
        scene = rec["initial_scene"]
        out = {"plan": plan}
        t0 = time.perf_counter()
        try:
            ro = client().verify_plan(scene, rec["goal"], out, rec["task_id"])
            if any(x.get("outcome") == "unresolved" and x.get("reason_code") == "budget_exhausted"
                   for x in ro.get("actions") or []):  # fmt: skip
                e["rechecked"] = True
                ro = client().verify_plan(
                    scene, rec["goal"], out, rec["task_id"], budget={"mtc_max_seconds": RECHECK_S}
                )
            if ro.get("verifier_version") != version:
                e["problems"] = [f"rollout verifier_version {ro.get('verifier_version')}"]
            else:
                e["problems"] = problems(ro, len(plan))
        except Exception as ex:  # noqa: BLE001 - an infrastructure error is never a pass
            e["problems"] = [f"error: {type(ex).__name__}: {ex}"]
        e["time_s"] = round(time.perf_counter() - t0, 2)
        e["status"] = "verified" if not e["problems"] else "failed"
        if e["status"] == "verified":
            e["plan"] = plan
        return e

    idx = [i for i, r in enumerate(recs) if r.get("label") == "feasible"]
    t0 = time.time()
    results: dict[int, dict[str, Any]] = {}
    with cf.ThreadPoolExecutor(max_workers=a.clients) as ex:
        futs = {ex.submit(one, i): i for i in idx}
        for k, f in enumerate(cf.as_completed(futs), 1):
            results[futs[f]] = f.result()
            if k % 100 == 0:
                print(f"{k}/{len(idx)} done, {time.time() - t0:.0f} s", flush=True)

    out_lines = []
    for i, line in enumerate(lines):
        r = results.get(i)
        if r is None or r["status"] != "verified":
            out_lines.append(line)
            continue
        rec = json.loads(line)  # key order kept; only expert_plan changes
        rec["expert_plan"] = {"plan": r.pop("plan")}
        out_lines.append(json.dumps(rec, separators=(",", ":"), ensure_ascii=False))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    for r in results.values():
        r.pop("plan", None)

    res = list(results.values())
    st = Counter(r["status"] for r in res)
    by_d: dict[str, Any] = {}
    for d in ("d0", "d1", "d2"):
        rs = [r for r in res if r["difficulty"] == d]
        v = [r for r in rs if r["status"] == "verified"]
        by_d[d] = {"feasible": len(rs), "verified_short": len(v),
                   "witness_moves": sum(r["witness_moves"] for r in rs),
                   "target_moves": sum(r["short_moves"] if r["status"] == "verified" else r["witness_moves"] for r in rs)}  # fmt: skip
    report = {
        "backend": version, "input": str(a.inp),
        "input_sha256": hashlib.sha256(a.inp.read_bytes()).hexdigest(),
        "output": str(a.out), "output_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
        "records": len(recs), "feasible": len(idx), "status": dict(st), "rechecked": sum(bool(r.get("rechecked")) for r in res),
        "by_difficulty": by_d, "rules": dict(Counter(r["rule"] for r in res)),
        "wall_s": round(time.time() - t0, 1), "results": sorted(res, key=lambda r: r["task_id"]),
    }  # fmt: skip
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: report[k] for k in ("records", "feasible", "status", "rechecked", "by_difficulty", "output_sha256")}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
