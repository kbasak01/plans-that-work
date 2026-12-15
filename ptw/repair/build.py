"""Build repair examples on the MoveIt pool.

A repair example is a failing plan, the verifier's result, the scene after the executed prefix, and a corrected plan
that verifies from that scene.

    python -m ptw.repair.build run --scenes DIR --attempts ATTEMPTS.jsonl (--socket SOCK | --start-pool --work-dir DIR)
    python -m ptw.repair.build finalize --attempts ATTEMPTS.jsonl --train-v1 DATA/train.jsonl --out DATA/repair
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from ptw.core.config import load_objects_config, load_verifier_config
from ptw.core.scene import Catalog, Scene
from ptw.core.schema import MAX_ACTIONS
from ptw.repair.perturb import (
    BASES,
    TYPES,
    Perturbation,
    base_field,
    base_view,
    canonical_action,
    perturbations,
    scene_of,
    witness_actions,
)

REPO = Path(__file__).resolve().parents[2]
TRAIN = "train"
SOURCES = ("perturbed_witness", "perturbed_target", "pilot_failure")
STUB_PREFIX = "stub-"
DEFAULT_TARGET = 1000
VIEWS = ("user", "top")
GOAL_UNMET_REASON = "goal not met after all actions"
REPAIR_FILE = "train_repair_v1.jsonl"
REPAIR_LINK = "train_repair.jsonl"
MANIFEST = "manifest.json"
IMAGES_SHA = "provenance/images.sha256"
EXIT_REFUSED = 2


class LeakageError(ValueError):
    """A task that must never become a training repair (split != train, label != feasible)."""


class VersionError(RuntimeError):
    """A stub, missing or mismatched verifier_version: never a dropped attempt, always fatal."""


class Verifier(Protocol):
    def __call__(
        self,
        scene: dict[str, Any],
        goal: Any,
        plan_obj: dict[str, Any],
        task_id: str,
        budget: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


@lru_cache(maxsize=1)
def default_catalog() -> Catalog:
    return Catalog(load_objects_config(), load_verifier_config())


def recheck_seconds() -> float:
    return float(load_verifier_config()["budget"]["recheck_seconds"])


# --- verifiers -------------------------------------------------------------------------------------------------------
class PoolVerifier:
    """The MoveIt pool over its socket (ptw.backends.moveit_client), one client per thread."""

    def __init__(self, socket_path: str) -> None:
        self.socket_path = str(socket_path)
        self._local = threading.local()

    def client(self) -> Any:
        from ptw.backends.moveit_client import MoveItBackend

        if not hasattr(self._local, "b"):
            self._local.b = MoveItBackend(self.socket_path, timeout_s=120.0, pool_timeout_s=None)
        return self._local.b

    def version(self) -> str:
        return str(self.client().version())

    def __call__(
        self,
        scene: dict[str, Any],
        goal: Any,
        plan_obj: dict[str, Any],
        task_id: str,
        budget: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.client().verify_plan(scene, goal, plan_obj, task_id, budget=budget)


class StubVerifier:
    """Development only: ptw.verifier.sequential.verify_plan with the stub backend and an in-memory verdict cache."""

    def __init__(self, catalog: Catalog | None = None) -> None:
        from ptw.backends.stub import StubBackend
        from ptw.verifier.sequential import MemoryCache

        self.catalog = catalog or default_catalog()
        self.backend = StubBackend(self.catalog)
        self.cache = MemoryCache()
        self._lock = threading.Lock()

    def version(self) -> str:
        return str(self.backend.version())

    def __call__(
        self,
        scene: dict[str, Any],
        goal: Any,
        plan_obj: dict[str, Any],
        task_id: str,
        budget: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from ptw.verifier.sequential import verify_text

        cfg = copy.deepcopy(self.catalog.vcfg)
        if budget:
            cfg["budget"].update(budget)
        with self._lock:
            ro = verify_text(
                json.dumps(plan_obj), Scene.from_dict(scene), goal, self.backend, self.catalog, cfg, self.cache, task_id
            )
        return ro.to_dict()


def budget_exhausted(ro: dict[str, Any]) -> bool:
    return any(
        a.get("outcome") == "unresolved" and a.get("reason_code") == "budget_exhausted" for a in ro.get("actions") or []
    )


def unresolved(ro: dict[str, Any]) -> bool:
    return any(a.get("outcome") == "unresolved" for a in ro.get("actions") or [])


def verify_with_recheck(
    verify: Verifier, scene: dict[str, Any], goal: Any, plan_obj: dict[str, Any], task_id: str, recheck_s: float
) -> tuple[dict[str, Any], bool]:
    """a budget_exhausted action re-runs the WHOLE plan at budget.recheck_seconds; that verdict counts."""
    ro = verify(scene, goal, plan_obj, task_id)
    if budget_exhausted(ro):
        return verify(scene, goal, plan_obj, task_id, budget={"mtc_max_seconds": recheck_s}), True
    return ro, False


# --- one repair ------------------------------------------------------------------------------------------------------
def check_eligible(task: dict[str, Any]) -> None:
    """Raise LeakageError unless the task is a feasible train task (dev / test / heldout never become repairs)."""
    if task.get("split") != TRAIN:
        raise LeakageError(f"task {task.get('task_id')}: split {task.get('split')!r} refused (repairs are train only)")
    if task.get("label") != "feasible":
        raise LeakageError(f"task {task.get('task_id')}: label {task.get('label')!r} refused (feasible only)")


def check_version(version: str, task: dict[str, Any], allow_stub: bool) -> None:
    if not version or version == "None":
        raise VersionError("rollout without verifier_version")
    if version.startswith(STUB_PREFIX) and not allow_stub:
        raise VersionError(f"verifier_version {version!r}: repair labels come from the real verifier")
    if str(task.get("verifier_version")) != version:
        raise VersionError(
            f"task {task.get('task_id')} was labelled by {task.get('verifier_version')!r}, the verifier is {version!r}"
        )


def classify_failed(ro: dict[str, Any], n: int) -> tuple[str, int, dict[str, Any] | None] | str:
    """(outcome, k, failing action result | None) of a failed plan's rollout, or a drop reason."""
    if not ro.get("parse_ok"):
        return "parse_error"
    if ro.get("refused"):
        return "refused"
    acts = list(ro.get("actions") or [])
    if unresolved(ro):
        return "unresolved"
    k = int(ro.get("executed_prefix", -1))
    if acts and acts[-1].get("outcome") == "certified_fail":
        if k != len(acts) - 1 or not 0 <= k < n or any(a.get("outcome") != "pass" for a in acts[:-1]):
            return "inconsistent_rollout"
        return "certified_fail", k, acts[-1]
    if k == n and len(acts) == n and all(a.get("outcome") == "pass" for a in acts):
        return "perturbation_succeeded" if ro.get("goal_met") else ("goal_unmet", n, None)
    return "inconsistent_rollout"


def corrected_candidates(
    witness: Sequence[dict[str, Any]], positions: Sequence[int | None], k: int, max_actions: int = MAX_ACTIONS
) -> list[tuple[str, list[dict[str, Any]]]]:
    """[(rule, plan)]: (a) the witness positions not executed by the first k perturbed actions, in witness order; (b) the
    witness suffix from the first unexecuted position.
    """
    executed = {p for p in positions[:k] if p is not None}
    n = len(witness)
    a = [dict(witness[p]) for p in range(n) if p not in executed]
    m = next((p for p in range(n) if p not in executed), n)
    b = [dict(x) for x in witness[m:]]
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for rule, plan in (("a", a), ("b", b)):
        if plan and len(plan) <= max_actions and all(plan != q for _, q in out):
            out.append((rule, plan))
    return out


def rollout_summary(ro: dict[str, Any]) -> dict[str, Any]:
    acts = ro.get("actions") or []
    return {
        "outcomes": [a.get("outcome") for a in acts],
        "reason_codes": [a.get("reason_code") for a in acts],
        "executed_prefix": ro.get("executed_prefix"),
        "goal_met": bool(ro.get("goal_met")),
        "phi0": ro.get("phi0"),
        "phi_exec": ro.get("phi_exec"),
    }


def _passes(ro: dict[str, Any], n: int) -> bool:
    acts = ro.get("actions") or []
    return (
        bool(ro.get("parse_ok"))
        and not ro.get("refused")
        and not unresolved(ro)
        and len(acts) == n
        and all(a.get("outcome") == "pass" for a in acts)
        and int(ro.get("executed_prefix", -1)) == n
        and bool(ro.get("goal_met"))
    )


def make_repair(
    task: dict[str, Any],
    pert: Perturbation,
    verify: Verifier,
    *,
    recheck_s: float | None = None,
    train_version: str | None = None,
    allow_stub: bool = False,
    source: str | None = None,
    info: dict[str, Any] | None = None,
    base: str = "witness",
) -> tuple[dict[str, Any] | None, str | None]:
    """(repair record, None) or (None, drop reason)."""
    check_eligible(task)
    if source is None:
        source = "perturbed_target" if base == "sft_target" else "perturbed_witness"
    if source not in SOURCES:
        raise ValueError(f"source {source!r} not in {SOURCES}")
    rs = recheck_seconds() if recheck_s is None else float(recheck_s)
    tid = str(task["task_id"])
    witness = witness_actions(base_view(task, base))  # the base plan (positions index it)
    goal = task["goal"]
    scene = scene_of(task)
    n = len(pert.plan)
    max_actions = int(task.get("max_actions") or MAX_ACTIONS)
    ro, re_failed = verify_with_recheck(verify, scene, goal, pert.plan_obj, tid, rs)
    version = str(ro.get("verifier_version"))
    check_version(version, task, allow_stub)
    if info is not None:
        info.update(verifier_version=version, failed=rollout_summary(ro), rechecked_failed=re_failed)
    cls = classify_failed(ro, n)
    if isinstance(cls, str):
        return None, cls
    outcome, k, fail = cls
    s_exec = ro.get("s_exec") or {}
    prefix_scene = {"objects": s_exec.get("objects", []), "fixtures": s_exec.get("fixtures", [])}
    from_scene = {"scene_id": s_exec.get("scene_id") or scene.get("scene_id") or "", **prefix_scene}
    any_unresolved_corrected = False
    for rule, plan in corrected_candidates(witness, pert.positions, k, max_actions):
        cro, re_corr = verify_with_recheck(verify, from_scene, goal, {"plan": plan}, f"{tid}#corrected", rs)
        if str(cro.get("verifier_version")) != version:
            raise VersionError(
                f"{tid}: verifier_version changed mid-repair ({version} -> {cro.get('verifier_version')})"
            )
        if info is not None:
            info.setdefault("corrected_tried", []).append({"rule": rule, **rollout_summary(cro)})
        if not _passes(cro, len(plan)):
            any_unresolved_corrected |= unresolved(cro)
            continue
        failure = {
            "index": k,
            "outcome": outcome,
            "action": canonical_action(fail["action"]) if fail else None,
            "reason": str(fail.get("reason", "")) if fail else GOAL_UNMET_REASON,
            "reason_code": str(fail.get("reason_code", "")) if fail else "goal_unmet",
        }
        record = {
            "kind": "repair",
            "repair_id": pert.key(tid),
            "split": TRAIN,
            "verifier_version": version,
            "source": source,
            "task": task,
            "failed_plan": {"plan": pert.plan},
            "failure": failure,
            "prefix_scene": prefix_scene,
            "prefix_image_paths": None,
            "corrected_plan": {"plan": plan},
            "perturbation": {
                "type": pert.type,
                "detail": pert.detail,
                "base": {"field": base_field(task, base), "plan": witness},
            },
            "corrected_rule": rule,
            "rechecked": {"failed": re_failed, "corrected": re_corr},
            "train_version": train_version,
            "failed_rollout_summary": rollout_summary(ro),
        }
        return record, None
    if any_unresolved_corrected:
        return None, "corrected_unresolved"  # an unresolved verdict is never a "no plan" claim
    return None, "no_corrected_plan"


# --- inputs ----------------------------------------------------------------------------------------------------------
def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def scene_checkpoint_files(d: str | os.PathLike[str]) -> list[Path]:
    root = Path(d)
    return sorted(set(root.glob("shard_*/_scenes/*.json")) | set(root.glob("_scenes/*.json")))


def load_tasks(task_files: Iterable[str] = (), scene_dirs: Iterable[str] = ()) -> tuple[list[dict[str, Any]], Counter]:
    """Task records from JSONL files and scene checkpoints (scene.tasks[]), deduplicated by task_id (first wins)."""
    stats: Counter = Counter()
    raw: list[dict[str, Any]] = []
    for p in task_files:
        recs = [r for r in read_jsonl(p) if r.get("kind") != "repair"]
        raw += recs
        stats["task_file_records"] += len(recs)
    for d in scene_dirs:
        files = scene_checkpoint_files(d)
        stats["scene_checkpoints"] += len(files)
        for f in files:
            raw += list((json.loads(f.read_text()).get("scene") or {}).get("tasks") or [])
    out: dict[str, dict[str, Any]] = {}
    for t in raw:
        tid = str(t.get("task_id"))
        if t.get("split") != TRAIN:
            raise LeakageError(f"input task {tid}: split {t.get('split')!r}; only train tasks may be inputs")
        if t.get("label") not in ("feasible", "infeasible"):
            raise LeakageError(f"input task {tid}: label {t.get('label')!r} is not certified")
        if tid in out:
            stats["duplicates"] += 1
            if task_identity(out[tid]) != task_identity(t):
                stats["duplicates_differing"] += 1
            continue
        out[tid] = t
    tasks = sorted(out.values(), key=lambda t: str(t["task_id"]))
    stats["tasks"] = len(tasks)
    stats["feasible"] = sum(t["label"] == "feasible" for t in tasks)
    stats["infeasible_skipped"] = stats["tasks"] - stats["feasible"]
    return [t for t in tasks if t["label"] == "feasible"], stats


def task_identity(t: dict[str, Any]) -> str:
    return json.dumps({k: t.get(k) for k in ("objects", "fixtures", "goal", "witness_plan")}, sort_keys=True)


# --- perturbations for many tasks ------------------------------------------------------------------------------------
Cands = dict[tuple[str, str], list[Perturbation]]


def _perturb_one(args: tuple[dict[str, Any], int, str]) -> tuple[str, list[dict[str, Any]]]:
    task, seed, base = args
    return str(task["task_id"]), [p.to_dict() for p in perturbations(task, default_catalog(), seed, base=base)]


def perturb_all(tasks: Sequence[dict[str, Any]], seed: int, procs: int = 0, base: str = "witness") -> Cands:
    """{(task_id, type): [Perturbation]} for every task (process pool when procs > 1)."""
    jobs = [(t, seed, base) for t in tasks]
    if procs > 1 and len(jobs) > 1:
        import multiprocessing as mp

        with cf.ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("spawn")) as ex:
            res = list(ex.map(_perturb_one, jobs, chunksize=4))
    else:
        res = [_perturb_one(j) for j in jobs]
    out: Cands = {}
    for tid, ps in res:
        for p in ps:
            out.setdefault((tid, p["type"]), []).append(
                Perturbation(p["type"], p["n"], p["plan"], p["positions"], p["detail"])
            )
    return out


# --- selection -------------------------------------------------------------------------------------------------------
def load_type_weights(path: str | os.PathLike[str] | None) -> dict[str, float]:
    """Shares per perturbation type ({"weights": {...}} or a flat {type: share}); default: equal."""
    if path is None:
        return {t: 1.0 / len(TYPES) for t in TYPES}
    obj = json.loads(Path(path).read_text())
    w = obj.get("weights", obj)
    bad = sorted(set(w) - set(TYPES))
    if bad or any(float(v) < 0 for v in w.values()) or sum(float(v) for v in w.values()) <= 0:
        raise ValueError(f"bad type weights {w} (types {TYPES}, shares >= 0, sum > 0)")
    s = sum(float(v) for v in w.values())
    return {t: float(w.get(t, 0.0)) / s for t in TYPES}


def order_key(seed: int, task_id: str) -> str:
    return hashlib.sha256(f"{seed}|{task_id}".encode()).hexdigest()


@dataclass(frozen=True)
class Unit:
    task_id: str
    family: str
    types: tuple[str, ...]


def plan_units(tasks: Sequence[dict[str, Any]], cands: Cands, seed: int, weights: dict[str, float]) -> list[Unit]:
    """First-pass units in priority order."""
    assigned: Counter = Counter()
    strata: dict[tuple[str, str], deque[Unit]] = defaultdict(deque)
    for t in sorted(tasks, key=lambda t: order_key(seed, str(t["task_id"]))):
        tid, fam = str(t["task_id"]), str(t.get("family"))
        av = [x for x in TYPES if weights.get(x, 0.0) > 0 and cands.get((tid, x))]
        if not av:
            continue
        primary = min(av, key=lambda x: ((assigned[(fam, x)] + 1) / weights[x], TYPES.index(x)))
        assigned[(fam, primary)] += 1
        rest = sorted((x for x in av if x != primary), key=lambda x: (-weights[x], TYPES.index(x)))
        strata[(fam, primary)].append(Unit(tid, fam, (primary, *rest)))
    emitted: Counter = Counter()
    out: list[Unit] = []
    while True:
        live = [k for k, q in strata.items() if q]
        if not live:
            return out
        k = min(live, key=lambda k: ((emitted[k] + 1) / weights[k[1]], k))
        out.append(strata[k].popleft())
        emitted[k] += 1


class Attempts:
    """The incremental attempts JSONL (`path` None: in memory)."""

    def __init__(self, path: str | os.PathLike[str] | None, write: bool = True) -> None:
        self.path = None if path is None else Path(path)
        self.write = write
        self.entries: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.path is not None and self.path.exists():
            for e in read_jsonl(self.path):
                self.entries[str(e["key"])] = e

    def lookup(self, key: str, plan: list[dict[str, Any]], version: str | None) -> dict[str, Any] | None:
        e = self.entries.get(key)
        if e is None or e.get("plan") != plan or (version is not None and e.get("verifier_version") != version):
            return None
        return e

    def add(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.entries[str(entry["key"])] = entry
            if self.path is not None and self.write:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a") as f:
                    f.write(json.dumps(entry, separators=(",", ":")) + "\n")


UnitResult = tuple[str, dict[str, Any] | None]  # ("kept" | "none" | "error", record)


def walk_unit(
    tid: str,
    types: Sequence[str],
    cands: Cands,
    attempts: Attempts,
    version: str | None,
    attempt: Callable[[Perturbation], dict[str, Any]] | None = None,
) -> UnitResult:
    """A unit: the task's types in order, candidates n = 0, 1, ..."""
    for t in types:
        for p in cands.get((tid, t), []):
            e = attempts.lookup(p.key(tid), p.plan, version)
            if e is not None and e.get("status") == "kept":
                return "kept", e["record"]
    if attempt is None:
        return "none", None
    for t in types:
        for p in cands.get((tid, t), []):
            e = attempts.lookup(p.key(tid), p.plan, version)
            if e is None:
                e = attempt(p)
                if e.get("status") == "error":
                    return "error", None
            if e.get("status") == "kept":
                return "kept", e["record"]
    return "none", None


def _phase2_types(u: Unit, rec: dict[str, Any]) -> tuple[str, ...]:
    t = rec["perturbation"]["type"]
    return u.types[u.types.index(t) + 1 :] if t in u.types else ()


def select(
    units: Sequence[Unit], cands: Cands, attempts: Attempts, target: int, version: str | None
) -> list[dict[str, Any]]:
    """The first `target` kept repairs: phase 1 (one per task) in unit order, then phase 2 (a second type)."""
    kept1: list[tuple[Unit, dict[str, Any]]] = []
    for u in units:
        st, rec = walk_unit(u.task_id, u.types, cands, attempts, version)
        if st == "kept" and rec is not None:
            kept1.append((u, rec))
    out = [rec for _, rec in kept1][:target]
    for u, rec in kept1:
        if len(out) >= target:
            break
        st, rec2 = walk_unit(u.task_id, _phase2_types(u, rec), cands, attempts, version)
        if st == "kept" and rec2 is not None:
            out.append(rec2)
    return out


# --- build -----------------------------------------------------------------------------------------------------------
def run_build(
    tasks: Sequence[dict[str, Any]],
    verify: Verifier,
    *,
    version: str,
    attempts: Attempts,
    target: int = DEFAULT_TARGET,
    seed: int = 0,
    weights: dict[str, float] | None = None,
    clients: int = 24,
    recheck_s: float | None = None,
    train_version: str | None = None,
    allow_stub: bool = False,
    perturb_procs: int = 0,
    max_errors: int = 50,
    log: Callable[[str], None] = print,
    base: str = "witness",
) -> dict[str, Any]:
    """Run phase 1 (and phase 2 if short) until `target` repairs are kept; return the summary (funnel, yields)."""
    if version.startswith(STUB_PREFIX) and not allow_stub:
        raise VersionError(f"verifier_version {version!r}: the stub never labels repairs")
    for t in tasks:
        check_eligible(t)
        if str(t.get("verifier_version")) != version:
            raise VersionError(
                f"task {t['task_id']} labelled by {t.get('verifier_version')!r}, verifier is {version!r}"
            )
    weights = weights or load_type_weights(None)
    t0 = time.perf_counter()
    cands = perturb_all(tasks, seed, perturb_procs, base=base)
    log(f"perturbations: {sum(map(len, cands.values()))} candidates for {len(tasks)} tasks in "
        f"{time.perf_counter() - t0:.0f} s")  # fmt: skip
    by_id = {str(t["task_id"]): t for t in tasks}
    units = plan_units(tasks, cands, seed, weights)
    errors: Counter = Counter()

    def attempt(p: Perturbation, tid: str) -> dict[str, Any]:
        task = by_id[tid]
        info: dict[str, Any] = {}
        a0 = time.perf_counter()
        try:
            rec, why = make_repair(
                task,
                p,
                verify,
                recheck_s=recheck_s,
                train_version=train_version,
                allow_stub=allow_stub,
                info=info,
                base=base,
            )
        except (LeakageError, VersionError):
            raise
        except Exception as e:  # noqa: BLE001 - infrastructure (socket, worker): not a verdict, retried on rerun
            errors[type(e).__name__] += 1
            log(f"error {p.key(tid)}: {type(e).__name__}: {e}")
            return {"status": "error"}
        entry = {
            "key": p.key(tid), "task_id": tid, "type": p.type, "n": p.n, "family": task.get("family"),
            "difficulty": task.get("difficulty"), "plan": p.plan, "verifier_version": info.get("verifier_version"),
            "status": "kept" if rec else "dropped", "drop_reason": why, "record": rec,
            "failed": info.get("failed"), "rechecked_failed": info.get("rechecked_failed"),
            "corrected_tried": info.get("corrected_tried", []), "time_s": round(time.perf_counter() - a0, 3),
        }  # fmt: skip
        attempts.add(entry)
        return entry

    def run_phase(phase: list[Unit], have: int) -> dict[str, UnitResult]:
        results: dict[str, UnitResult] = {}
        it = iter(phase)
        kept = have
        inflight: dict[cf.Future[UnitResult], Unit] = {}
        with cf.ThreadPoolExecutor(max_workers=max(1, clients)) as ex:
            while True:
                while len(inflight) < max(1, clients) and kept < target and sum(errors.values()) <= max_errors:
                    u = next(it, None)
                    if u is None:
                        break
                    fn = lambda p, tid=u.task_id: attempt(p, tid)  # noqa: E731
                    inflight[ex.submit(walk_unit, u.task_id, u.types, cands, attempts, version, fn)] = u
                if not inflight:
                    break
                done, _ = cf.wait(inflight, return_when=cf.FIRST_COMPLETED)
                for f in done:
                    u = inflight.pop(f)
                    results[u.task_id] = f.result()
                    kept += results[u.task_id][0] == "kept"
                    if len(results) % 50 == 0:
                        log(f"  {len(results)} units, {kept} kept, {time.perf_counter() - t0:.0f} s")
        if sum(errors.values()) > max_errors:
            raise RuntimeError(f"more than {max_errors} infrastructure errors {dict(errors)}; rerun resumes")
        return results

    log(f"phase 1: {len(units)} units, target {target}")
    r1 = run_phase(units, 0)
    kept1 = sum(st == "kept" for st, _ in r1.values())
    phase2: list[Unit] = []
    if kept1 < target:
        for u in units:
            st, rec = r1.get(u.task_id, ("unknown", None))
            if st == "kept" and rec is not None and _phase2_types(u, rec):
                phase2.append(Unit(u.task_id, u.family, _phase2_types(u, rec)))
        log(f"phase 2: {len(phase2)} units (phase 1 kept {kept1})")
        run_phase(phase2, kept1)
    selected = select(units, cands, attempts, target, version)
    return summarize(selected, attempts, units, cands, version, errors) | {
        "target": target, "seed": seed, "type_weights": weights, "verifier_version": version, "base": base,
        "wall_s": round(time.perf_counter() - t0, 1),
    }  # fmt: skip


def summarize(
    selected: Sequence[dict[str, Any]],
    attempts: Attempts,
    units: Sequence[Unit],
    cands: Cands,
    version: str | None,
    errors: Counter | None = None,
) -> dict[str, Any]:
    """Funnel and yields: per family x type (attempted / kept / drop reasons) and of the selection."""
    tids = {u.task_id for u in units}
    rel = [
        e for e in attempts.entries.values()
        if e.get("task_id") in tids and (version is None or e.get("verifier_version") == version)
    ]  # fmt: skip
    by_ft: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for e in rel:
        c = by_ft[str(e.get("family"))][str(e.get("type"))]
        c["attempted"] += 1
        c[e["status"] if e["status"] == "kept" else f"drop:{e.get('drop_reason')}"] += 1
    sel: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for r in selected:
        sel[str(r["task"].get("family"))][r["perturbation"]["type"]][r["failure"]["outcome"]] += 1
    return {
        "units": len(units),
        "candidates": {t: sum(len(v) for (_, ty), v in cands.items() if ty == t) for t in TYPES},
        "attempts": len(rel),
        "kept_attempts": sum(e["status"] == "kept" for e in rel),
        "drop_reasons": dict(Counter(str(e.get("drop_reason")) for e in rel if e["status"] != "kept")),
        "rechecked_failed": sum(bool(e.get("rechecked_failed")) for e in rel),
        "errors": dict(errors or {}),
        "yield_by_family_type": {f: {t: dict(c) for t, c in d.items()} for f, d in sorted(by_ft.items())},
        "selected": len(selected),
        "selected_tasks": len({r["task"]["task_id"] for r in selected}),
        "selected_by_family_type_outcome": {f: {t: dict(c) for t, c in d.items()} for f, d in sorted(sel.items())},
        "selected_by_rule": dict(Counter(r.get("corrected_rule") for r in selected)),
        "selected_by_difficulty": dict(Counter(str(r["task"].get("difficulty")) for r in selected)),
    }


# --- rendering -------------------------------------------------------------------------------------------------------
def safe_stem(repair_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", repair_id.replace("#", "__"))


def prefix_image_paths(repair_id: str, path_root: str) -> dict[str, str]:
    stem = safe_stem(repair_id)
    return {v: f"{path_root.rstrip('/')}/repair/images/{stem}_{v}.jpg" for v in VIEWS}


def render_prefix(
    rec: dict[str, Any], catalog: Catalog, out_dir: str | os.PathLike[str], path_root: str, render: bool = True
) -> dict[str, Any]:
    """Render prefix_scene to out_dir/images/<stem>_{user,top}.jpg (if `render`) and set prefix_image_paths to the
    path_root/repair/images/... paths SFT will read.
    """
    stem = safe_stem(str(rec["repair_id"]))
    if render:
        from ptw.render.render import render_scene

        scene = Scene.from_dict({"scene_id": stem, **rec["prefix_scene"]})
        render_scene(scene, catalog, Path(out_dir) / "images", stem)
    rec["prefix_image_paths"] = prefix_image_paths(str(rec["repair_id"]), path_root)
    return rec


# --- finalize --------------------------------------------------------------------------------------------------------
class FinalizeRefused(RuntimeError):
    pass


def sha256_file(p: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "ptw"], capture_output=True,
                               text=True, check=True).stdout.strip()  # fmt: skip
        return head.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def record_problems(rec: dict[str, Any], allow_stub: bool = False) -> list[str]:
    """Final-file checks of one record (sft builders, version equality, index bounds, absolute image paths)."""
    from ptw.train import sft

    rid = rec.get("repair_id")
    p: list[str] = []
    task = rec.get("task") or {}
    if rec.get("kind") != "repair" or rec.get("split") != TRAIN or task.get("split") != TRAIN:
        p.append(f"{rid}: kind/split must be repair/train (task split {task.get('split')!r})")
    if task.get("label") != "feasible":
        p.append(f"{rid}: task label {task.get('label')!r}")
    if rec.get("source") not in SOURCES:
        p.append(f"{rid}: source {rec.get('source')!r}")
    v = str(rec.get("verifier_version"))
    if (v.startswith(STUB_PREFIX) and not allow_stub) or v == "None":
        p.append(f"{rid}: verifier_version {v!r}")
    if str(task.get("verifier_version")) != v:
        p.append(f"{rid}: task verifier_version {task.get('verifier_version')!r} != record {v!r}")
    f = rec.get("failure") or {}
    n = len((rec.get("failed_plan") or {}).get("plan") or [])
    k = f.get("index")
    if f.get("outcome") == "certified_fail":
        if not (isinstance(k, int) and 0 <= k < n) or f.get("action") != rec["failed_plan"]["plan"][k]:
            p.append(f"{rid}: certified_fail index {k} / action inconsistent with a {n}-action plan")
    elif f.get("outcome") == "goal_unmet":
        if k != n or f.get("action") is not None or f.get("reason_code") != "goal_unmet":
            p.append(f"{rid}: goal_unmet must have index = {n}, action null, reason_code goal_unmet")
    for name, paths in (
        ("task.image_paths", task.get("image_paths")),
        ("prefix_image_paths", rec.get("prefix_image_paths")),
    ):
        if not isinstance(paths, dict) or not all(
            isinstance(paths.get(x), str) and paths[x].startswith("/") for x in VIEWS
        ):
            p.append(f"{rid}: {name} must hold absolute user/top paths, got {paths!r}")
    try:
        sft.check_repair_record(rec)
        for variant in ("main", "blind", "privileged"):
            sft.build_repair_example(rec, variant)
    except Exception as e:  # noqa: BLE001
        p.append(f"{rid}: sft: {type(e).__name__}: {e}")
    return p


def provenance_problems(records: Sequence[dict[str, Any]], allow_stub: bool = False) -> list[str]:
    """sft.check_sft_provenance (train split, one real verifier_version). allow_stub (development only) checks the split and the
    single version but accepts a stub version, which sft always refuses.
    """
    from ptw.train import sft

    if allow_stub:
        vs = {str(r.get("verifier_version")) for r in records} | {
            str((r.get("task") or {}).get("verifier_version")) for r in records
        }
        splits = {r.get("split") for r in records} | {(r.get("task") or {}).get("split") for r in records}
        out = [] if len(vs) <= 1 else [f"several verifier versions {sorted(vs)}"]
        return out + ([] if splits <= {TRAIN} else [f"splits {sorted(map(str, splits))}"])
    try:
        sft.check_sft_provenance([], records)
    except Exception as e:  # noqa: BLE001
        return [f"check_sft_provenance: {e}"]
    return []


def finalize(
    attempts_path: str | os.PathLike[str],
    train_v1: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    path_root: str,
    *,
    target: int = DEFAULT_TARGET,
    seed: int = 0,
    weights: dict[str, float] | None = None,
    render: bool = True,
    force: bool = False,
    perturb_procs: int = 0,
    catalog: Catalog | None = None,
    allow_stub: bool = False,
    exclude: dict[str, str] | None = None,
    log: Callable[[str], None] = print,
    base: str = "witness",
) -> dict[str, Any]:
    """`exclude` {repair_id: reason}: kept attempts treated as not kept (e.g. over SFT max_length); selection fills their
    place from other kept attempts, and the manifest lists them.
    """
    if not path_root.startswith("/"):
        raise ValueError(f"--path-root must be absolute, got {path_root!r}")
    catalog = catalog or default_catalog()
    weights = weights or load_type_weights(None)
    out = Path(out_dir)
    attempts = Attempts(attempts_path, write=False)
    v1 = {str(r["task_id"]): r for r in read_jsonl(train_v1) if r.get("kind") != "repair"}
    funnel: Counter = Counter(attempts=len(attempts.entries))
    funnel["kept_attempts"] = sum(e.get("status") == "kept" for e in attempts.entries.values())
    exclude = dict(exclude or {})
    for key, why in sorted(exclude.items()):
        e = attempts.entries.get(key)
        if e is not None and e.get("status") == "kept":
            attempts.entries[key] = {**e, "status": f"excluded:{why}"}  # in memory only (write=False)
            funnel["excluded"] += 1
        else:
            funnel["exclude_unmatched"] += 1
            log(f"WARNING: --exclude key {key} matches no kept attempt")
    versions = {str(e.get("verifier_version")) for e in attempts.entries.values() if e.get("status") == "kept"}
    if len(versions) != 1:
        raise RuntimeError(f"attempts hold kept repairs from {len(versions)} verifier versions {sorted(versions)}")
    version = next(iter(versions))
    # one source task record per task (the record the perturbations were computed from)
    src: dict[str, dict[str, Any]] = {}
    for e in attempts.entries.values():
        if e.get("status") == "kept" and e.get("verifier_version") == version:
            src.setdefault(str(e["task_id"]), e["record"]["task"])
    tasks = []
    for tid, t in sorted(src.items()):
        if tid not in v1:
            funnel["tasks_not_in_v1"] += 1
            continue
        v = v1[tid]
        if v.get("split") != TRAIN or v.get("label") != "feasible":
            raise LeakageError(f"train v1 record {tid}: split {v.get('split')!r} label {v.get('label')!r}")
        if task_identity(v) != task_identity(t):
            funnel["tasks_v1_mismatch"] += 1
            continue
        tasks.append(t)
    funnel["tasks_in_v1"] = len(tasks)
    cands = perturb_all(tasks, seed, perturb_procs, base=base)
    units = plan_units(tasks, cands, seed, weights)
    selected = [copy.deepcopy(r) for r in select(units, cands, attempts, target, version)]
    funnel["selected"] = len(selected)
    if len(selected) < target:
        log(f"WARNING: only {len(selected)} repairs for a target of {target}")
    for r in selected:
        r["task"] = v1[str(r["task"]["task_id"])]
        r["train_version"] = "v1"
        r["prefix_image_paths"] = prefix_image_paths(str(r["repair_id"]), path_root)
    selected.sort(key=lambda r: str(r["repair_id"]))
    problems = [p for r in selected for p in record_problems(r, allow_stub)]
    problems += provenance_problems(selected, allow_stub)
    if problems:
        raise RuntimeError(f"{len(problems)} problem(s) in the selected repairs:\n" + "\n".join(problems[:50]))
    data = "".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in selected).encode()
    dst = out / REPAIR_FILE
    if dst.exists() and dst.read_bytes() != data and not force:
        raise FinalizeRefused(f"{dst} exists with different bytes; pass --force to replace it")
    if not render and not force and (out / IMAGES_SHA).exists() and (out / IMAGES_SHA).stat().st_size > 0:
        raise FinalizeRefused(f"{out} holds a rendered release; --no-render would erase its image provenance "
                              "(pass --force to replace it)")  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    sums: list[str] = []
    if render:
        log(f"rendering {len(selected)} prefix scenes into {out / 'images'} ...")
        for r in selected:
            render_prefix(r, catalog, out, path_root, render=True)
            for v in VIEWS:
                rel = f"images/{safe_stem(str(r['repair_id']))}_{v}.jpg"
                sums.append(f"{sha256_file(out / rel)}  {rel}")
    sums.sort(key=lambda s: s.split("  ", 1)[1])
    (out / "provenance").mkdir(parents=True, exist_ok=True)
    (out / IMAGES_SHA).write_text("".join(s + "\n" for s in sums))
    tmp = dst.with_suffix(".jsonl.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)
    link = out / REPAIR_LINK
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(REPAIR_FILE)
    counts: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for r in selected:
        counts[str(r["task"].get("family"))][r["perturbation"]["type"]][r["failure"]["outcome"]] += 1
    manifest = {
        "file": REPAIR_FILE,
        "link": REPAIR_LINK,
        "sha256": hashlib.sha256(data).hexdigest(),
        "count": len(selected),
        "tasks": len({r["task"]["task_id"] for r in selected}),
        "counts": {f: {t: dict(c) for t, c in d.items()} for f, d in sorted(counts.items())},
        "by_rule": dict(Counter(r["corrected_rule"] for r in selected)),
        "rechecked": {k: sum(bool(r["rechecked"][k]) for r in selected) for k in ("failed", "corrected")},
        "funnel": dict(funnel),
        "verifier_version": version,
        "train_version": "v1",
        "source": dict(Counter(r["source"] for r in selected)),
        "source_train": {"path": str(train_v1), "sha256": sha256_file(train_v1)},
        "attempts": {"path": str(attempts_path), "sha256": sha256_file(attempts_path)},
        "images": {
            "rendered": render,
            "count": len(sums),
            "sha256sums": IMAGES_SHA,
            "aggregate_sha256": sha256_file(out / IMAGES_SHA),
            "path_root": path_root,
        },
        "params": {"target": target, "seed": seed, "type_weights": weights, "base": base},
        "base_fields": dict(
            Counter(r["perturbation"]["base"]["field"] for r in selected if "base" in r["perturbation"])
        ),
        "excluded": dict(sorted(exclude.items())),
        "git_commit": git_commit(),
        "tool": "python -m ptw.repair.build finalize",
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


# --- MoveIt pool (fresh, own domains; never --ik-cache-dir) -----------------------------------------------------------
def ros_domains_in_use() -> set[int]:
    """ROS_DOMAIN_IDs of the MoveIt workers running on this host that we can see (best effort, /proc)."""
    used: set[int] = set()
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if b"ptw_moveit_worker" not in (d / "cmdline").read_bytes():
                continue
            for kv in (d / "environ").read_bytes().split(b"\0"):
                if kv.startswith(b"ROS_DOMAIN_ID="):
                    used.add(int(kv.split(b"=", 1)[1]))
        except (OSError, ValueError):
            continue
    return used


class Pool:
    """A MoveIt pool (own verdict cache under work_dir); stop() ends it."""

    def __init__(self, workers: int, work_dir: Path, domain_base: int = 88, start_timeout_s: float = 600.0) -> None:
        busy = sorted(ros_domains_in_use() & {(domain_base + i) % 102 for i in range(workers)})
        if busy:
            raise RuntimeError(f"ROS_DOMAIN_ID {busy} already used by running MoveIt workers (another pool on this "
                               f"host); pick a free --domain-base")  # fmt: skip
        work_dir.mkdir(parents=True, exist_ok=True)
        self.socket = str(work_dir / "pool.sock")
        self.log = work_dir / "pool.log"
        cmd = [sys.executable, "-m", "ptw.verifier.cli", "serve", "--workers", str(workers), "--socket", self.socket,
               "--cache", str(work_dir / "verdicts.jsonl"), "--work-dir", str(work_dir / "pool"),
               "--domain-base", str(domain_base)]  # fmt: skip
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._logf = open(self.log, "wb")  # noqa: SIM115 - closed in stop()
        self.proc = subprocess.Popen(cmd, stdout=self._logf, stderr=subprocess.STDOUT, env=env, cwd=str(REPO),
                                     start_new_session=True)  # fmt: skip
        self.version = self._wait(start_timeout_s)

    def _wait(self, timeout_s: float) -> str:
        from ptw.backends.moveit_client import MoveItBackend

        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"pool exited with {self.proc.returncode}; log {self.log}:\n{self._tail()}")
            if Path(self.socket).exists():
                try:
                    with MoveItBackend(self.socket, timeout_s=10.0, connect_retry_s=1.0) as b:
                        return str(b.version())
                except Exception:  # noqa: BLE001 - not ready yet
                    pass
            time.sleep(2.0)
        self.stop()
        raise RuntimeError(f"pool not ready after {timeout_s:.0f} s; log {self.log}:\n{self._tail()}")

    def _tail(self) -> str:
        try:
            return self.log.read_text(errors="replace")[-3000:]
        except OSError:
            return ""

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(10)
        self._logf.close()


# --- CLI -------------------------------------------------------------------------------------------------------------
def meta_path(attempts: str | os.PathLike[str]) -> Path:
    return Path(f"{attempts}.meta.json")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ptw.repair.build", description="build repair examples")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="verify perturbed witnesses and corrected plans on the MoveIt pool")
    r.add_argument("--tasks", action="append", default=[], help="task records JSONL (repeatable)")
    r.add_argument(
        "--scenes", action="append", default=[], help="generation run dir with shard_*/_scenes/*.json (repeatable)"
    )
    r.add_argument("--attempts", required=True, help="incremental attempts JSONL (appended; reused on rerun)")
    r.add_argument("--socket", default=None, help="a running MoveIt pool's socket")
    r.add_argument("--start-pool", action="store_true", help="start a fresh pool in --work-dir (stopped at the end)")
    r.add_argument("--work-dir", type=Path, default=None)
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--domain-base", type=int, default=88, help="ROS_DOMAIN_ID of worker 0")
    r.add_argument("--target", type=int, default=DEFAULT_TARGET)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--type-weights", default=None, help='JSON {"weights": {type: share}} (default: equal)')
    r.add_argument("--clients", type=int, default=24)
    r.add_argument("--perturb-procs", type=int, default=8)
    r.add_argument("--train-version", default="staging")
    r.add_argument("--base", choices=BASES, default="witness",
                   help="plan to perturb: witness, or sft_target = expert_plan if set else witness_plan")  # fmt: skip
    r.add_argument("--max-errors", type=int, default=50)
    r.add_argument("--summary", default=None, help="summary JSON (funnel, yields)")
    f = sub.add_parser("finalize", help="keep train tasks, select, render, write <data>/repair/")
    f.add_argument("--attempts", required=True)
    f.add_argument("--train-v1", required=True, help="the exported train JSONL")
    f.add_argument("--out", required=True, help="output dir, the dataset's repair/ subdirectory")
    f.add_argument("--path-root", required=True, help="absolute dataset dir used in image paths")
    f.add_argument("--target", type=int, default=DEFAULT_TARGET)
    f.add_argument("--seed", type=int, default=None, help="default: the run's seed (<attempts>.meta.json)")
    f.add_argument("--type-weights", default=None, help="default: the run's weights (<attempts>.meta.json)")
    f.add_argument("--perturb-procs", type=int, default=8)
    f.add_argument("--base", choices=BASES, default=None, help="default: the run's base (<attempts>.meta.json)")
    f.add_argument("--no-render", action="store_true", help="paths only, no images (NOT a release)")
    f.add_argument("--force", action="store_true", help="replace an existing train_repair_v1.jsonl")
    f.add_argument("--exclude", default=None, help='JSON {"excluded": {repair_id: reason}}')
    return ap


def _cmd_run(a: argparse.Namespace) -> int:
    if not a.tasks and not a.scenes:
        raise SystemExit("give --tasks and/or --scenes")
    if bool(a.socket) == bool(a.start_pool):
        raise SystemExit("give exactly one of --socket or --start-pool")
    if a.start_pool and a.work_dir is None:
        raise SystemExit("--start-pool needs --work-dir")
    tasks, stats = load_tasks(a.tasks, a.scenes)
    print(f"tasks: {dict(stats)}", flush=True)
    weights = load_type_weights(a.type_weights)
    pool = Pool(a.workers, a.work_dir, a.domain_base) if a.start_pool else None
    try:
        sock = pool.socket if pool else a.socket
        verify = PoolVerifier(sock)
        version = verify.version()
        print(f"verifier {version} at {sock}", flush=True)
        meta = {"seed": a.seed, "type_weights": weights, "target": a.target, "verifier_version": version,
                "base": a.base}  # fmt: skip
        Path(a.attempts).parent.mkdir(parents=True, exist_ok=True)
        meta_path(a.attempts).write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        summary = run_build(
            tasks, verify, version=version, attempts=Attempts(a.attempts), target=a.target, seed=a.seed,
            weights=weights, clients=a.clients, train_version=a.train_version, perturb_procs=a.perturb_procs,
            max_errors=a.max_errors, log=lambda s: print(s, flush=True), base=a.base,
        )  # fmt: skip
    finally:
        if pool:
            pool.stop()
    summary["inputs"] = {"tasks": a.tasks, "scenes": a.scenes, "load": dict(stats)}
    text = json.dumps(summary, indent=1, sort_keys=True)
    if a.summary:
        Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary).write_text(text + "\n")
    print(text)
    return 0 if summary["selected"] >= a.target else 1


def _cmd_finalize(a: argparse.Namespace) -> int:
    meta = json.loads(meta_path(a.attempts).read_text()) if meta_path(a.attempts).exists() else {}
    seed = a.seed if a.seed is not None else int(meta.get("seed", 0))
    weights = load_type_weights(a.type_weights) if a.type_weights else (meta.get("type_weights") or None)
    exclude = json.loads(Path(a.exclude).read_text())["excluded"] if a.exclude else None
    base = a.base or meta.get("base", "witness")
    try:
        m = finalize(a.attempts, a.train_v1, a.out, a.path_root, target=a.target, seed=seed, weights=weights,
                     render=not a.no_render, force=a.force, perturb_procs=a.perturb_procs,
                     exclude=exclude, base=base)  # fmt: skip
    except FinalizeRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(m, indent=1, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return _cmd_run(a) if a.cmd == "run" else _cmd_finalize(a)


if __name__ == "__main__":
    sys.exit(main())
