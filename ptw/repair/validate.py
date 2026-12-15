"""Check that every corrected plan in a repair file verifies from its prefix state.

python -m ptw.repair.validate DATA/repair/train_repair_v1.jsonl [--socket SOCK]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ptw.repair.build import (
    VIEWS,
    PoolVerifier,
    Verifier,
    classify_failed,
    provenance_problems,
    read_jsonl,
    recheck_seconds,
    record_problems,
    rollout_summary,
    sha256_file,
    task_identity,
    verify_with_recheck,
)
from ptw.repair.perturb import scene_of

MAX_LISTED = 200


def _map_path(p: str, path_map: Sequence[tuple[str, str]]) -> Path:
    for root, local in path_map:
        if p.startswith(root.rstrip("/") + "/"):
            return Path(local) / p[len(root.rstrip("/")) + 1 :]
    return Path(p)


def file_checks(
    records: Sequence[dict[str, Any]],
    train_v1: dict[str, dict[str, Any]] | None = None,
    path_map: Sequence[tuple[str, str]] = (),
    allow_stub: bool = False,
) -> list[str]:
    errors: list[str] = []
    ids = Counter(str(r.get("repair_id")) for r in records)
    errors += [f"duplicate repair_id {k} (x{n})" for k, n in sorted(ids.items()) if n > 1]
    for r in records:
        errors += record_problems(r, allow_stub)
        tid = str((r.get("task") or {}).get("task_id"))
        if train_v1 is not None:
            v = train_v1.get(tid)
            if v is None:
                errors.append(f"{r.get('repair_id')}: task {tid} is not in train v1")
            elif json.dumps(v, sort_keys=True) != json.dumps(r["task"], sort_keys=True):
                same = task_identity(v) == task_identity(r["task"])
                errors.append(f"{r.get('repair_id')}: task differs from its v1 line (scene/goal/witness same: {same})")
        if path_map:
            for paths in ((r.get("task") or {}).get("image_paths"), r.get("prefix_image_paths")):
                for view in VIEWS:
                    p = (paths or {}).get(view)
                    if not p or not _map_path(str(p), path_map).is_file():
                        errors.append(f"{r.get('repair_id')}: image {p!r} not found")
    return errors + provenance_problems(records, allow_stub)


def reverify(
    records: Sequence[dict[str, Any]],
    verify: Verifier,
    *,
    failed_sample: float = 0.05,
    seed: int = 0,
    clients: int = 24,
    recheck_s: float | None = None,
) -> dict[str, Any]:
    """Corrected plans (all) from prefix_scene; failed plans (seeded sample) from the initial scene."""
    rs = recheck_seconds() if recheck_s is None else float(recheck_s)
    k_sample = 0 if failed_sample <= 0 or not records else max(1, round(failed_sample * len(records)))
    sample_ids = set(random.Random(seed).sample(sorted(str(r["repair_id"]) for r in records), k_sample))

    def corrected(r: dict[str, Any]) -> dict[str, Any]:
        rid, task = str(r["repair_id"]), r["task"]
        plan = r["corrected_plan"]["plan"]
        scene = {"scene_id": str(task.get("scene_id") or ""), **r["prefix_scene"]}
        out: dict[str, Any] = {"repair_id": rid}
        try:
            ro, re = verify_with_recheck(verify, scene, task["goal"], {"plan": plan}, f"{rid}#corrected", rs)
            acts = ro.get("actions") or []
            ok = (
                str(ro.get("verifier_version")) == str(r["verifier_version"])
                and bool(ro.get("goal_met"))
                and len(acts) == len(plan)
                and all(a.get("outcome") == "pass" for a in acts)
            )
            out |= {"ok": ok, "rechecked": re, **rollout_summary(ro)}
        except Exception as e:  # noqa: BLE001 - an infrastructure error is a failed check, never a pass
            out |= {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return out

    def failed(r: dict[str, Any]) -> dict[str, Any]:
        rid, task, f = str(r["repair_id"]), r["task"], r["failure"]
        plan = r["failed_plan"]["plan"]
        out: dict[str, Any] = {"repair_id": rid}
        try:
            ro, re = verify_with_recheck(verify, scene_of(task), task["goal"], {"plan": plan}, rid, rs)
            cls = classify_failed(ro, len(plan))
            got = cls if isinstance(cls, str) else {"outcome": cls[0], "index": cls[1]}
            code = None if isinstance(cls, str) else (cls[2] or {}).get("reason_code", "goal_unmet")
            ok = (
                not isinstance(cls, str)
                and cls[0] == f["outcome"]
                and cls[1] == f["index"]
                and (code or "goal_unmet") == f["reason_code"]
            )
            same_prefix = (ro.get("s_exec") or {}).get("objects") == r["prefix_scene"]["objects"]
            out |= {"ok": ok, "got": got, "reason_code": code, "rechecked": re, "same_prefix_scene": same_prefix}
        except Exception as e:  # noqa: BLE001
            out |= {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return out

    with cf.ThreadPoolExecutor(max_workers=max(1, clients)) as ex:
        corr = list(ex.map(corrected, records))
        fail = list(ex.map(failed, [r for r in records if str(r["repair_id"]) in sample_ids]))
    return {
        "corrected": {
            "n": len(corr),
            "ok": sum(x["ok"] for x in corr),
            "rechecked": sum(bool(x.get("rechecked")) for x in corr),
            "failures": [x for x in corr if not x["ok"]][:MAX_LISTED],
        },
        "failed_sample": {
            "fraction": failed_sample,
            "seed": seed,
            "n": len(fail),
            "ok": sum(x["ok"] for x in fail),
            "prefix_scene_differs": sum(x.get("same_prefix_scene") is False for x in fail),
            "failures": [x for x in fail if not x["ok"]][:MAX_LISTED],
        },
    }


def validate_file(
    path: str | os.PathLike[str],
    *,
    train_v1: str | os.PathLike[str] | None = None,
    verify: Verifier | None = None,
    failed_sample: float = 0.05,
    seed: int = 0,
    clients: int = 24,
    path_map: Sequence[tuple[str, str]] = (),
    recheck_s: float | None = None,
    allow_stub: bool = False,
) -> dict[str, Any]:
    """The JSON report. allow_stub: development only (otherwise a stub verifier_version is an error)."""
    records = read_jsonl(path)
    v1 = None
    if train_v1 is not None:
        v1 = {str(t["task_id"]): t for t in read_jsonl(train_v1) if t.get("kind") != "repair"}
    errors = file_checks(records, v1, path_map, allow_stub)
    report: dict[str, Any] = {
        "file": str(path),
        "sha256": sha256_file(path),
        "n_records": len(records),
        "n_tasks": len({str(r.get("task", {}).get("task_id")) for r in records}),
        "verifier_versions": dict(Counter(str(r.get("verifier_version")) for r in records)),
        "counts": {
            "type": dict(Counter(str((r.get("perturbation") or {}).get("type")) for r in records)),
            "outcome": dict(Counter(str((r.get("failure") or {}).get("outcome")) for r in records)),
            "family": dict(Counter(str((r.get("task") or {}).get("family")) for r in records)),
            "source": dict(Counter(str(r.get("source")) for r in records)),
        },
        "train_v1": None if train_v1 is None else {"path": str(train_v1), "sha256": sha256_file(train_v1)},
    }
    if verify is not None and not errors:
        rv = reverify(records, verify, failed_sample=failed_sample, seed=seed, clients=clients, recheck_s=recheck_s)
        report["reverify"] = rv
        n_bad = (rv["corrected"]["n"] - rv["corrected"]["ok"]) + (rv["failed_sample"]["n"] - rv["failed_sample"]["ok"])
        if n_bad:
            errors.append(
                f"re-verify: {rv['corrected']['n'] - rv['corrected']['ok']} corrected plan(s) and "
                f"{rv['failed_sample']['n'] - rv['failed_sample']['ok']} sampled failed plan(s) did not reproduce"
            )
    elif verify is not None:
        report["reverify"] = {"status": "skipped: file-level errors"}
    report["n_errors"] = len(errors)
    report["errors"] = errors[:MAX_LISTED]
    report["ok"] = not errors
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ptw.repair.validate", description="check a repair file")
    ap.add_argument("file")
    ap.add_argument("--train-v1", default=None, help="train JSONL (membership and task identity)")
    ap.add_argument("--socket", default=None, help="MoveIt pool socket: re-verify corrected (all) and failed (sample)")
    ap.add_argument("--failed-sample", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clients", type=int, default=24)
    ap.add_argument("--path-map", action="append", default=[], metavar="ROOT=LOCAL",
                    help="check image files under ROOT at LOCAL (repeatable)")  # fmt: skip
    ap.add_argument("--report", default=None, help="JSON report path")
    a = ap.parse_args(argv)
    pm = [tuple(x.split("=", 1)) for x in a.path_map]
    verify = PoolVerifier(a.socket) if a.socket else None
    rep = validate_file(a.file, train_v1=a.train_v1, verify=verify, failed_sample=a.failed_sample, seed=a.seed,
                        clients=a.clients, path_map=pm)  # fmt: skip
    text = json.dumps(rep, indent=1, sort_keys=True)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(text + "\n")
    summary = {k: rep[k] for k in ("file", "n_records", "n_errors", "ok")}
    if "reverify" in rep and "corrected" in rep["reverify"]:
        summary["corrected_ok"] = f"{rep['reverify']['corrected']['ok']}/{rep['reverify']['corrected']['n']}"
        summary["failed_sample_ok"] = (
            f"{rep['reverify']['failed_sample']['ok']}/{rep['reverify']['failed_sample']['n']}"
        )
    print(json.dumps(summary, indent=1))
    for e in rep["errors"][:20]:
        print("ERROR", e, file=sys.stderr)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
