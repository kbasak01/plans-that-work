"""Measured dependencies and d0/d1/d2 difficulty labels.

python -m ptw.gen.labels --backend stub --in tasks.jsonl --out labelled.jsonl [--workers N]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ptw.core.candidates import Placement, apply_placement
from ptw.core.scene import Catalog, Scene
from ptw.core.schema import RELATIONS, Move
from ptw.gen.reverse import (
    DEFAULT_SOCKET,
    FAMILIES,
    FAMILY_CODE,
    SOCKET_ENV,
    STUB_NOTE,
    BackendUnavailable,
    Ctx,
    in_mv,
    make_backend,
    move_from_dict,
    on_mv,
    parallel_map,
    region_mv,
    rel_mv,
)
from ptw.gen.scenes import default_catalog
from ptw.verifier.protocol import ActionResult, FeasibilityBackend, Outcome
from ptw.verifier.sequential import action_dict

LABEL_VERSION = "labels-v2"
LEVELS = ("d0", "d1", "d2")
D0_EXHAUSTIVE = 3
MAX_BLOCKER_SET = 3


class Unresolved(Exception):
    def __init__(self, phase: str, code: str) -> None:
        super().__init__(f"{phase}: {code}")
        self.phase, self.code = phase, code


class Unexplained(Exception):
    pass


class LabelBackendMismatch(ValueError):
    """The labelling backend is not the one that built the task (record `verifier_version`)."""


# --- goal moves ----------------------------------------------------------------------------------------------------


def _pred_move(pred: dict[str, Any]) -> Move:
    p, a = pred["pred"], pred["args"]
    if p == "on":
        return on_mv(a[0], a[1])
    if p in ("in", "nested"):
        return in_mv(a[0], a[1])
    if p == "at":
        return region_mv(a[0], a[1])
    return rel_mv(a[0], p, a[1])


def goal_routes(
    pred: dict[str, Any], primary: Move, regions: Sequence[str], item_ids: Sequence[str] = ()
) -> list[Move]:
    """Every single action on the goal object that can be its goal move, primary route first: the primary route, the
    predicate's own action and, for an `at` or relative goal, a move to each region and a relative move with each
    relation to each other item (`item_ids`, scene order).
    """
    out = [primary]
    alts = [_pred_move(pred)]
    o = pred["args"][0]
    if pred["pred"] == "at" or pred["pred"] in RELATIONS:
        alts += [region_mv(o, r) for r in regions]
        alts += [rel_mv(o, rel, b) for b in item_ids if b != o for rel in RELATIONS]
    for m in alts:
        if m not in out:
            out.append(m)
    return out


@dataclass
class GoalMoves:
    moves: list[Move]
    witness_pos: list[int | None]  # witness index of each goal move (None: from the predicate)
    blockers: list[tuple[int, Move]]  # (witness index, move) of every other witness move
    order: list[int]  # goal order g (indices into moves)
    routes: list[list[Move]] = field(default_factory=list)  # goal_routes per goal move (primary first)


def goal_moves(task: dict[str, Any], regions: Sequence[str] = (), item_ids: Sequence[str] = ()) -> GoalMoves:
    preds = task["goal"]["predicates"]
    witness = [move_from_dict(a) for a in (task.get("witness_plan") or {"plan": []})["plan"]]
    last = {m.object: i for i, m in enumerate(witness)}
    moves: list[Move] = []
    pos: list[int | None] = []
    for p in preds:
        obj = p["args"][0]
        if obj in last:
            moves.append(witness[last[obj]])
            pos.append(last[obj])
        else:
            moves.append(_pred_move(p))
            pos.append(None)
    used = {i for i in pos if i is not None}
    blockers = [(i, m) for i, m in enumerate(witness) if i not in used]
    order = sorted(range(len(moves)), key=lambda k: (pos[k] is None, pos[k] if pos[k] is not None else k, k))
    routes = [goal_routes(p, m, regions, item_ids) for p, m in zip(preds, moves, strict=True)]
    return GoalMoves(moves, pos, blockers, order, routes)


def d0_orders(n: int, witness_order: list[int]) -> list[list[int]]:
    if n <= D0_EXHAUSTIVE:
        return [list(p) for p in itertools.permutations(range(n))]
    out: list[list[int]] = []
    for o in (list(range(n)), list(witness_order), list(reversed(range(n)))):
        if o not in out:
            out.append(o)
    return out


# --- probing -------------------------------------------------------------------------------------------------------


@dataclass
class Prober:
    ctx: Ctx
    probes: int = 0

    def verify(self, scene: Scene, move: Move, phase: str) -> ActionResult:
        self.probes += 1
        r = self.ctx.verify(scene, move)
        if r.outcome is Outcome.UNRESOLVED:
            raise Unresolved(phase, r.reason_code)
        return r

    def step(self, scene: Scene, move: Move, phase: str) -> tuple[Scene | None, ActionResult]:
        r = self.verify(scene, move, phase)
        if r.outcome is not Outcome.PASS:
            return None, r
        assert r.placement is not None and r.support is not None
        return apply_placement(scene, move.object, Placement(r.placement, r.support)), r

    def run(
        self, scene: Scene, moves: Sequence[Move], phase: str, skip_failed: bool = False
    ) -> tuple[Scene, int | None, ActionResult | None]:
        """Execute `moves` in order: (state, index of the first failing move or None, its result)."""
        s = scene
        for i, m in enumerate(moves):
            nxt, r = self.step(s, m, phase)
            if nxt is None:
                if skip_failed:
                    continue
                return s, i, r
            s = nxt
        return s, None, None


def _code_family(code: str) -> str:
    return code.split(":", 1)[0]


def dep_type(code: str, blocker_objs: Sequence[str], goal_objs: Sequence[str], pred: str | None) -> str:
    if pred in ("on", "nested") and blocker_objs and all(o in goal_objs for o in blocker_objs):
        return "build_order" if pred == "on" else "nesting_order"
    fam = _code_family(code)
    if fam == "grasp_collision":
        return "blocked_grasp"
    if fam == "covered":
        return "covered"
    if fam in ("place_collision", "no_candidate"):
        return "occupied_region"
    return f"other:{fam}"


@dataclass
class MDep:
    goal_move_index: int
    failing: Move
    code: str
    resolvers: list[int]  # witness indices of its blocker moves
    chain_of: int | None = None  # index (in the dependency list) of the dependency this one unblocks
    type: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _subsets(pool: list[int], k: int) -> list[list[int]]:
    return [list(c) for c in itertools.combinations(pool, k)]


def measure(task: dict[str, Any], backend: FeasibilityBackend, catalog: Catalog) -> dict[str, Any]:
    """The measured label of a feasible task: {difficulty, dependencies, label_trace}."""
    ctx = Ctx(backend, catalog)
    pr = Prober(ctx)
    preds = task["goal"]["predicates"]
    s0 = Scene.from_dict(task["initial_scene"])
    gm = goal_moves(task, ctx.regions, [it.id for it in s0.items()])
    trace: dict[str, Any] = {
        "version": LABEL_VERSION,
        "backend": backend.version(),
        "goal_moves": [
            {"index": k, "action": action_dict(m), "witness_index": gm.witness_pos[k]} for k, m in enumerate(gm.moves)
        ],
        "goal_order": gm.order,
        "goal_routes": [len(r) for r in gm.routes],
    }
    try:
        # d0
        orders = d0_orders(len(gm.moves), gm.order)
        trace["d0_orders_tried"] = len(orders)
        d0_fail: list[dict[str, Any]] = []
        for o in orders:
            s, fi, r = pr.run(s0, [gm.moves[k] for k in o], "d0")
            if fi is None and ctx.goal_met(s, preds):
                trace["d0_order"] = o
                trace["probes"] = pr.probes
                return {"difficulty": "d0", "dependencies": [], "label_trace": trace}
            d0_fail.append({"order": o, "fail_index": fi, "reason_code": r.reason_code if r else "goal_not_met"})
        trace["d0_failures"] = d0_fail[:6]
        if any(len(r) > 1 for r in gm.routes):
            for o in orders:
                found = _d0_routes(pr, s0, preds, gm, o)
                if found is not None:
                    trace["d0_order"] = o
                    trace["d0_routes"] = [action_dict(m) for m in found]
                    trace["probes"] = pr.probes
                    return {"difficulty": "d0", "dependencies": [], "label_trace": trace}
        deps = _dependencies(pr, s0, preds, gm, trace)
        inter = _interactions(pr, s0, gm, deps)
    except Unresolved as e:
        trace["null_reason"] = f"unresolved:{e.phase}"
        trace["unresolved_code"] = e.code
        trace["probes"] = pr.probes
        return {"difficulty": None, "dependencies": [], "label_trace": trace}
    except Unexplained as e:
        trace["null_reason"] = f"unexplained:{e}"
        trace["probes"] = pr.probes
        return {"difficulty": None, "dependencies": [], "label_trace": trace}

    witness = dict(gm.blockers)
    out = []
    for d in deps:
        out.append(
            {
                "type": d.type,
                "goal_move_index": d.goal_move_index,
                "blocker": [witness[i].object for i in d.resolvers],
                "blocker_moves": [action_dict(witness[i]) for i in d.resolvers],
                "reason_code": d.code,
                "failing_move": action_dict(d.failing),
                "chain_of": d.chain_of,
            }
        )
    trace["interactions"] = inter
    trace["probes"] = pr.probes
    if len(deps) == 1:
        level = "d1"
    elif inter:
        level = "d2"
    else:
        level = "d1"
        trace["independent_dependencies"] = True
    return {"difficulty": level, "dependencies": out, "label_trace": trace}


def _d0_routes(
    pr: Prober, s0: Scene, preds: list[dict[str, Any]], gm: GoalMoves, order: list[int]
) -> list[Move] | None:
    """Depth-first over the goal routes in `order`: the goal moves (in `order`) of a plan of goal moves alone that passes
    and meets the goal, or None.
    """

    def rec(s: Scene, i: int, chosen: list[Move]) -> list[Move] | None:
        if i == len(order):
            return chosen if pr.ctx.goal_met(s, preds) else None
        k = order[i]
        for j, m in enumerate(gm.routes[k]):
            nxt, _ = pr.step(s, m, "d0")
            if nxt is None or (j > 0 and not pr.ctx.any_holds(nxt, [preds[k]])):
                continue
            got = rec(nxt, i + 1, [*chosen, m])
            if got is not None:
                return got
        return None

    return rec(s0, 0, [])


def _dependencies(
    pr: Prober, s0: Scene, preds: list[dict[str, Any]], gm: GoalMoves, trace: dict[str, Any]
) -> list[MDep]:
    witness = dict(gm.blockers)
    goal_objs = [m.object for m in gm.moves]
    applied: list[int] = []
    deps: list[MDep] = []
    steps: list[dict[str, Any]] = []

    def seq(extra: Sequence[int]) -> list[Move]:
        return [witness[i] for i in sorted(set(applied) | set(extra))]

    for _ in range(sum(len(r) for r in gm.routes) + len(gm.blockers) + 1):
        pre = seq(())
        s, fi, r = pr.run(s0, pre + [gm.moves[k] for k in gm.order], "dependencies")
        if fi is None:
            if pr.ctx.goal_met(s, preds):
                trace["steps"] = steps
                if any("rerouted" in st for st in steps):
                    trace["goal_moves_final"] = [action_dict(m) for m in gm.moves]
                if not deps:
                    raise Unexplained("goal_moves_pass_after_no_blocker")
                return deps
            raise Unexplained("goal_not_met_after_goal_moves")
        if fi < len(pre):
            raise Unexplained("applied_blocker_fails")
        assert r is not None
        pos = fi - len(pre)
        k = gm.order[pos]
        alt = next(
            (
                m
                for m in gm.routes[k]
                if m != gm.moves[k]
                and (nxt := pr.step(s, m, "dependencies")[0]) is not None
                and pr.ctx.any_holds(nxt, [preds[k]])
            ),
            None,
        )
        if alt is not None:
            steps.append({"rerouted": k, "fail_code": r.reason_code, "to": action_dict(alt)})
            gm.moves[k] = alt
            continue
        prefix = [gm.moves[j] for j in gm.order[: pos + 1]]
        pool = [i for i, _ in gm.blockers if i not in applied]
        found: list[int] | None = None
        for size in range(1, min(MAX_BLOCKER_SET, len(pool)) + 1):
            for A in _subsets(pool, size):
                _, f2, _ = pr.run(s0, seq(A) + prefix, "dependencies")
                if f2 is None:
                    found = A
                    break
            if found is not None:
                break
        if found is None:
            raise Unexplained(f"no_blocker_set_frees_goal_move_{k}:{_code_family(r.reason_code)}")
        main = MDep(k, gm.moves[k], r.reason_code, list(found))
        deps.append(main)
        main_idx = len(deps) - 1
        step = {"goal_move_index": k, "fail_code": r.reason_code, "resolvers": list(found), "chain": []}
        # blockers that are themselves blocked in the current context
        for a in found:
            others = [b for b in found if b < a]  # blocker moves run before `a` in witness order
            ctx_moves = [witness[i] for i in applied if i < a]
            st, fa, _ = pr.run(s0, ctx_moves, "chain")
            if fa is not None:
                continue
            ra = pr.verify(st, witness[a], "chain")
            if ra.outcome is Outcome.PASS:
                continue
            frees: list[int] | None = None
            for size in range(1, len(others) + 1):
                for C in _subsets(others, size):
                    s2, f3, _ = pr.run(
                        s0, [witness[i] for i in sorted(set(i for i in applied if i < a) | set(C))], "chain"
                    )
                    if f3 is None and pr.verify(s2, witness[a], "chain").outcome is Outcome.PASS:
                        frees = C
                        break
                if frees is not None:
                    break
            if frees is None:
                continue  # freed only by a goal move or not at all within the set: keep it as a plain blocker
            sub = MDep(k, witness[a], ra.reason_code, list(frees), chain_of=main_idx)
            sub.type = dep_type(ra.reason_code, [witness[i].object for i in frees], goal_objs, None)
            deps.append(sub)
            main.resolvers = [b for b in main.resolvers if b not in frees]
            step["chain"].append({"blocked_blocker": a, "fail_code": ra.reason_code, "freed_by": list(frees)})
        pred = preds[k]["pred"]
        main.type = dep_type(main.code, [witness[i].object for i in main.resolvers], goal_objs, pred)
        steps.append(step)
        applied = sorted(set(applied) | set(found))
    raise Unexplained("iteration_bound")


def _interactions(pr: Prober, s0: Scene, gm: GoalMoves, deps: list[MDep]) -> list[list[int]]:
    witness = dict(gm.blockers)
    out: list[list[int]] = []
    for x, y in itertools.combinations(range(len(deps)), 2):
        X, Y = deps[x], deps[y]
        if X.chain_of == y or Y.chain_of == x:
            out.append([x, y])
            continue
        if _toggles(pr, s0, gm, witness, deps, x, y) or _toggles(pr, s0, gm, witness, deps, y, x):
            out.append([x, y])
    return out


def _toggles(pr: Prober, s0: Scene, gm: GoalMoves, witness: dict[int, Move], deps: list[MDep], x: int, y: int) -> bool:
    """Does applying X's blockers change Y's failing verdict or whether Y's blockers pass (all other dependencies' blockers
    applied, goal moves before Y's in order g run where they pass)?
    """
    X, Y = deps[x], deps[y]
    others = sorted({i for j, d in enumerate(deps) if j not in (x, y) for i in d.resolvers})
    pos = gm.order.index(Y.goal_move_index)
    goal_prefix = [gm.moves[j] for j in gm.order[:pos]] if Y.chain_of is None else []

    def view(with_x: bool) -> tuple[tuple[str, str], tuple[str, ...]]:
        base = sorted(set(others) | (set(X.resolvers) if with_x else set()))
        s, _, _ = pr.run(s0, [witness[i] for i in base] + goal_prefix, "interaction", skip_failed=True)
        r = pr.verify(s, Y.failing, "interaction")
        res = tuple(pr.verify(s, witness[i], "interaction").outcome.value for i in Y.resolvers)
        return (r.outcome.value, r.reason_code), res

    return view(False) != view(True)


# --- task records --------------------------------------------------------------------------------------------------


def label_task(task: dict[str, Any], backend: FeasibilityBackend, catalog: Catalog | None = None) -> dict[str, Any]:
    """A copy of the record with measured `difficulty`, `dependencies` and `label_trace` (`planted` untouched)."""
    catalog = catalog or default_catalog()
    bv = backend.version()
    tv = task.get("verifier_version")
    if tv is not None and tv != bv:
        raise LabelBackendMismatch(
            f"task {task.get('task_id')!r} was built with verifier_version {tv!r} but would be labelled by {bv!r}; "
            "label a task only with the backend that built it"
        )
    rec = dict(task)
    if task.get("label") != "feasible":
        rec.update(
            difficulty=None,
            dependencies=[],
            label_trace={"version": LABEL_VERSION, "backend": bv, "skipped": "infeasible"},
        )
        return rec
    rec.update(measure(task, backend, catalog))
    return rec


def _label_job(task: dict[str, Any], backend: FeasibilityBackend, catalog: Catalog, cfg: dict[str, Any]) -> dict:
    return label_task(task, backend, catalog)


def label_report(tasks: list[dict[str, Any]], backend_version: str, wall: float) -> dict[str, Any]:
    feas = [t for t in tasks if t["label"] == "feasible"]
    lv = [*LEVELS, "null"]

    def key(t: dict[str, Any]) -> str:
        return t["difficulty"] or "null"

    planted_levels = ("d0", "d1", "d1+", "d2")
    confusion = {
        p: {m: sum(1 for t in feas if t["planted"]["intended_difficulty"] == p and key(t) == m) for m in lv}
        for p in planted_levels
    }
    agree = sum(confusion[d][d] for d in LEVELS)
    per_fam: dict[str, Any] = {}
    for f in FAMILIES:
        ts = [t for t in feas if t["family"] == f]
        c = Counter(key(t) for t in ts)
        per_fam[FAMILY_CODE[f]] = {
            "tasks": len(ts),
            "counts": {m: c[m] for m in lv},
            "share": {m: round(c[m] / len(ts), 4) if ts else None for m in lv},
        }
    c_all = Counter(key(t) for t in feas)
    nulls = Counter(t["label_trace"].get("null_reason", "?").split(":", 1)[0] for t in feas if t["difficulty"] is None)
    dep_types = Counter(d["type"] for t in feas for d in t["dependencies"])
    indep = sum(bool(t["label_trace"].get("independent_dependencies")) for t in feas)
    d0_scenes = sorted({t["scene_id"] for t in feas if t["difficulty"] == "d0"})
    hard = [t for t in feas if t["difficulty"] in ("d1", "d2")]
    hard_scenes = sorted({t["scene_id"] for t in hard})
    all_scenes = sorted({t["scene_id"] for t in feas if t["difficulty"]})
    supply = {
        "need": {"d0": 70, "d1_d2": 130, "tasks": 200, "min_scenes": 60},
        "have": {
            "d0": c_all["d0"],
            "d1_d2": len(hard),
            "d1": c_all["d1"],
            "d2": c_all["d2"],
            "scenes_with_labelled_tasks": len(all_scenes),
            "scenes_with_d0": len(d0_scenes),
            "scenes_with_d1_d2": len(hard_scenes),
        },
    }
    supply["sufficient"] = bool(c_all["d0"] >= 70 and len(hard) >= 130 and len(all_scenes) >= 60)
    return {
        "label_version": LABEL_VERSION,
        "backend": backend_version,
        **({"note": STUB_NOTE} if backend_version.startswith("stub-") else {}),
        "rule": "configs/datagen.yaml difficulty_rule: independent multi-dependency tasks are d1, and any "
        "goal-satisfying route is a goal move",
        "tasks": len(tasks),
        "feasible": len(feas),
        "infeasible": len(tasks) - len(feas),
        "measured_counts": {m: c_all[m] for m in lv},
        "measured_share": {m: round(c_all[m] / len(feas), 4) if feas else None for m in lv},
        "per_family": per_fam,
        "confusion_planted_rows_measured_cols": confusion,
        "agreement_with_planted": {
            "same_level": agree,
            "of_planted_d0_d1_d2": sum(sum(confusion[d].values()) for d in LEVELS),
            "share": round(agree / max(1, sum(sum(confusion[d].values()) for d in LEVELS)), 4),
        },
        "null_reasons": dict(sorted(nulls.items())),
        "independent_multi_dependency_tasks": indep,
        "d0_on_alternative_route": sum("d0_routes" in t["label_trace"] for t in feas),
        "rerouted_in_dependency_search": sum("goal_moves_final" in t["label_trace"] for t in feas),
        "measured_dependency_types": dict(sorted(dep_types.items())),
        "probes": sum(t["label_trace"].get("probes", 0) for t in feas),
        "h1_pilot_supply": supply,
        "wall_time_s": round(wall, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ptw.gen.labels", description="measured difficulty labels")
    ap.add_argument("--backend", choices=("stub", "moveit"), required=True)
    ap.add_argument(
        "--socket", default=None, help=f"verifier pool socket for --backend moveit (default {DEFAULT_SOCKET})"
    )
    ap.add_argument("--in", dest="inp", required=True, help="tasks.jsonl from ptw.gen.reverse")
    ap.add_argument("--out", required=True, help="labelled tasks.jsonl")
    ap.add_argument("--report", default=None, help="label report JSON (default: next to --out)")
    ap.add_argument("--workers", type=int, default=1, help="worker processes (output does not depend on it)")
    a = ap.parse_args(argv)
    if a.socket:
        os.environ[SOCKET_ENV] = a.socket
    catalog = default_catalog()
    try:
        backend = make_backend(a.backend, catalog)
    except BackendUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    tasks = [json.loads(line) for line in Path(a.inp).read_text(encoding="utf-8").splitlines() if line.strip()]
    bv = backend.version()
    bad = sorted({str(t.get("verifier_version")) for t in tasks if t.get("verifier_version") != bv})
    if bad:
        print(
            f"error: --backend {a.backend} ({bv}) did not build these tasks (verifier_version {', '.join(bad)}); "
            "label tasks only with the backend that built them",
            file=sys.stderr,
        )
        return 2
    t0 = time.perf_counter()
    out = parallel_map(_label_job, tasks, a.backend, a.workers)
    wall = time.perf_counter() - t0
    op = Path(a.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    with open(op, "w", encoding="utf-8") as f:
        for t in out:
            f.write(json.dumps(t, separators=(",", ":")) + "\n")
    rep = label_report(out, backend.version(), wall)
    rp = Path(a.report) if a.report else op.with_name("labels_report.json")
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    m = rep["measured_counts"]
    print(f"labelled {len(out)} tasks in {wall:.1f} s: {m}; report {rp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
