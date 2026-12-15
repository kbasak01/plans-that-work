"""Failure taxonomy: one primary cause per failed rollout, assigned by a fixed cascade."""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from typing import Any

from ptw.core.candidates import grasp_set, placements
from ptw.core.preconditions import check_preconditions
from ptw.core.predicates import GoalChecker
from ptw.core.scene import TABLE, Catalog, Scene
from ptw.core.schema import Destination, Move, ParsedOutput
from ptw.verifier.protocol import UNCACHED_CODES, ActionResult, BackendError, FeasibilityBackend, Outcome, Rollout
from ptw.verifier.sequential import (
    PICK_CODES,
    VerdictStore,
    VerifyActionFn,
    _precondition_result,
    action_dict,
    normalize_goal,
    verify_plan,
)

FORMAT = "format"
REFUSAL_ERROR = "refusal_error"
UNRESOLVED = "unresolved_planning"
ORDERING = "ordering"
GRASP = "grasp_feasibility"
PLACEMENT = "placement_feasibility"
GROUNDING = "visual_grounding"
GOAL_INTERPRETATION = "goal_interpretation"
CAUSES = (FORMAT, REFUSAL_ERROR, UNRESOLVED, ORDERING, GRASP, PLACEMENT, GROUNDING, GOAL_INTERPRETATION)
EXECUTABILITY = (ORDERING, GRASP, PLACEMENT)
INFRASTRUCTURE = "verifier_infrastructure"
SECONDARY_ORDER = (INFRASTRUCTURE, *CAUSES)
LABEL_CONTRADICTION = "label_contradiction"
UNCLASSIFIED_INFRASTRUCTURE = "unclassified_infrastructure"
OTHER_LABELS = (LABEL_CONTRADICTION, UNCLASSIFIED_INFRASTRUCTURE)

FORMAT_PRECONDITIONS = ("unknown_object",)
GOAL_PRECONDITIONS = ("role_forbidden", "self_destination", "not_movable", "unknown_region")
MAX_BLOCKER_ROUNDS = 3
MAX_SWAPS = 2
MAX_GROUNDING_CANDIDATES = 64


# --- small helpers --------------------------------------------------------------------------------------------------


def move_from_action(a: dict[str, Any]) -> Move:
    d = a["destination"]
    return Move(
        a["object"], Destination(d["type"], d.get("region"), d.get("relation"), d.get("anchor"), d.get("target"))
    )


def as_rollout(r: Rollout | dict[str, Any]) -> Rollout:
    """Accept a Rollout or its JSON (rollouts.jsonl)."""
    if isinstance(r, Rollout):
        return r
    s = r.get("s_exec")
    return Rollout(
        task_id=r.get("task_id", ""),
        verifier_version=r.get("verifier_version", ""),
        parse_ok=bool(r["parse_ok"]),
        refused=bool(r.get("refused", False)),
        refusal_reason=r.get("refusal_reason"),
        actions=[ActionResult.from_dict(a) for a in r.get("actions", [])],
        executed_prefix=int(r.get("executed_prefix", 0)),
        goal_met=bool(r.get("goal_met", False)),
        phi0=float(r.get("phi0", 0.0)),
        phi_exec=float(r.get("phi_exec", 0.0)),
        s_exec=None if s is None else Scene.from_dict(s),
        parse_error=r.get("parse_error"),
    )


def goal_ids(goal: Sequence[dict[str, Any]] | dict[str, Any], scene: Scene) -> list[str]:
    """Scene ids named in the goal predicates (region names excluded), sorted."""
    return sorted({a for p in normalize_goal(goal) for a in p["args"] if isinstance(a, str) and a in scene})


def support_chain_ids(scene: Scene, item_id: str) -> list[str]:
    out, cur = [], scene[item_id].support
    while cur != TABLE and cur in scene and cur not in out:
        out.append(cur)
        cur = scene[cur].support
    return out


def move_ids(m: Move) -> list[str]:
    d = m.destination
    return [x for x in (m.object, d.anchor, d.target) if x is not None]


def _side_of_code(code: str) -> str:
    if code.startswith(PICK_CODES) or code.startswith("covered:"):
        return "pick"
    return "place"


def _blamed_id(code: str) -> str | None:
    """The movable a reason code blames, if any: grasp_collision:<id>, place_collision:<id>, covered:<holder>."""
    for prefix in ("grasp_collision:", "place_collision:"):
        if code.startswith(prefix):
            return code[len(prefix) :]
    return None


# --- step 4: reduced scene and static filter ------------------------------------------------------------------------


def reduced_scene(scene: Scene, goal: Sequence[dict[str, Any]] | dict[str, Any], move: Move, catalog: Catalog) -> Scene:
    """Keep fixtures, goal ids, the action's ids and their support chains; drop every other movable."""
    keep: set[str] = {it.id for it in scene.items() if not catalog.movable(it)}
    seeds = [i for i in goal_ids(goal, scene) + move_ids(move) if i in scene]
    for i in seeds:
        keep.add(i)
        keep.update(support_chain_ids(scene, i))
    return Scene([it for it in scene.items() if it.id in keep], scene.scene_id)


def static_filter(scene: Scene, catalog: Catalog, move: Move, backend: FeasibilityBackend) -> dict[str, Any]:
    """verify_action's exhaustive filter (steps 1-3) without MTC."""
    ok, why = check_preconditions(scene, catalog, move)
    if not ok:
        code, _ = _precondition_result(move, why)
        return {"passes": False, "code": code, "side": _side_of_code(code), "survivors": 0, "pairs": 0}
    cands = placements(scene, catalog, move)
    if not cands:
        return {"passes": False, "code": "no_candidate", "side": "place", "survivors": 0, "pairs": 0}
    sig = backend.load_scene(scene)
    grasps = grasp_set(scene[move.object], catalog)
    counts: dict[str, int] = {}
    pick_failed: set[str] = set()
    n = 0
    for p in cands:
        for g in grasps:
            n += 1
            ok, code = backend.static_check(sig, move.object, g, p.pose, support=p.support)
            if ok:
                return {"passes": True, "code": "pass", "side": None, "survivors": 1, "pairs": n}
            counts[code] = counts.get(code, 0) + 1
            if code.startswith(PICK_CODES):
                pick_failed.add(g.name)
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    side = "pick" if len(pick_failed) == len(grasps) else "place"
    blamed = sorted({b for b in (_blamed_id(c) for c in counts) if b})
    return {"passes": False, "code": top, "side": side, "survivors": 0, "pairs": n, "blamed": blamed}


def protected_ids(scene: Scene, move: Move) -> set[str]:
    out: set[str] = set()
    for i in move_ids(move):
        if i in scene:
            out.add(i)
            out.update(support_chain_ids(scene, i))
    return out


def destination_key(kind: str, where: str | None) -> tuple[str, str]:
    """('region', R) for at / region moves; ('receiver', T) for on / in / nested; ('anchor', A) for relations."""
    if kind in ("at", "region"):
        return ("region", str(where))
    if kind in ("on", "in", "nested"):
        return ("receiver", str(where))
    return ("anchor", str(where))


def shares_destination(obj: str, goal: Sequence[dict[str, Any]] | dict[str, Any], move: Move) -> bool:
    """Some goal predicate of `obj` has the failing action's destination (a capacity occupant)."""
    d = move.destination
    where = {"region": d.region, "relative": d.anchor}.get(d.type, d.target)
    key = destination_key(d.type, where)
    return any(
        p["args"][0] == obj and len(p["args"]) > 1 and destination_key(p["pred"], p["args"][1]) == key
        for p in normalize_goal(goal)
    )


def occupants(scene: Scene, move: Move, catalog: Catalog, candidates: Sequence[str]) -> list[str]:
    """The candidate ids occupying the destination of `move`."""
    d = move.destination
    if d.type == "region":
        area = catalog.region(str(d.region))
        return [i for i in candidates if catalog.footprint(scene[i]).intersects(area)]
    if d.type in ("on", "in") and d.target in scene:
        above = set(scene.above(str(d.target)))
        return [i for i in candidates if i in above]
    return list(candidates)


def without(scene: Scene, ids: Sequence[str]) -> Scene:
    drop = set(ids)
    for i in ids:
        drop.update(scene.above(i))
    return Scene([it for it in scene.items() if it.id not in drop], scene.scene_id)


# --- step 5: grounding search ---------------------------------------------------------------------------------------


def _relabel(moves: Sequence[Move], sigma: dict[str, str]) -> list[Move]:
    out = []
    for m in moves:
        d = m.destination
        out.append(
            Move(
                sigma.get(m.object, m.object),
                Destination(
                    d.type,
                    d.region,
                    d.relation,
                    None if d.anchor is None else sigma.get(d.anchor, d.anchor),
                    None if d.target is None else sigma.get(d.target, d.target),
                ),
            )
        )
    return out


def grounding_candidates(moves: Sequence[Move], scene: Scene, catalog: Catalog, gids: Sequence[str]) -> list[dict]:
    """Relabellings (<= MAX_SWAPS same-category transpositions) touching a goal id, deduplicated."""
    named = sorted({i for m in moves for i in move_ids(m)})
    by_cat: dict[str, list[str]] = {}
    for it in scene.items():
        if catalog.movable(it):
            by_cat.setdefault(it.category, []).append(it.id)
    trans = sorted(
        (a, b) for ids in by_cat.values() for a, b in itertools.combinations(sorted(ids), 2) if a in named or b in named
    )
    out: list[dict] = []
    seen: set[str] = set()
    orig = json.dumps([action_dict(m) for m in moves])
    for k in range(1, MAX_SWAPS + 1):
        for combo in itertools.permutations(trans, k):
            sigma: dict[str, str] = {}
            for a, b in combo:  # apply the transpositions in order: sigma <- (a b) o sigma
                for key in list(sigma) + [a, b]:
                    v = sigma.get(key, key)
                    sigma[key] = b if v == a else a if v == b else v
            sigma = {x: y for x, y in sigma.items() if x != y}
            if not sigma or not any(x in gids for x in sigma):
                continue
            swapped = _relabel(moves, sigma)
            key = json.dumps([action_dict(m) for m in swapped])
            if key == orig or key in seen:
                continue
            seen.add(key)
            out.append({"swaps": [list(t) for t in combo], "sigma": dict(sorted(sigma.items())), "moves": swapped})
            if len(out) >= MAX_GROUNDING_CANDIDATES:
                return out
    return out


# --- lexical secondary checks ---------------------------------------------------------------------------------------


def _asserted(m: Move) -> set[tuple[str, str, str]]:
    d = m.destination
    if d.type == "region":
        return {("at", m.object, str(d.region))}
    if d.type == "relative":
        return {(str(d.relation), m.object, str(d.anchor))}
    if d.type == "on":
        return {("on", m.object, str(d.target))}
    return {("in", m.object, str(d.target)), ("nested", m.object, str(d.target))}


def lexical_secondary(moves: Sequence[Move], task: dict[str, Any], scene0: Scene, catalog: Catalog) -> list[str]:
    preds = normalize_goal(task["goal"])
    gids = set(goal_ids(preds, scene0))
    out: list[str] = []
    moved = {m.object for m in moves}
    for m in moves:
        if m.object in gids or m.object not in scene0:
            continue
        cat = scene0[m.object].category
        if any(scene0[g].category == cat and g not in moved for g in gids):
            out.append(GROUNDING)
            break
    asserted = set().union(*[_asserted(m) for m in moves]) if moves else set()
    g0 = GoalChecker(scene0, catalog)
    for p in preds:
        if not g0.holds(p) and (p["pred"], *p["args"]) not in asserted:
            out.append(GOAL_INTERPRETATION)
            break
    return out


# --- classify -------------------------------------------------------------------------------------------------------


def _result(primary: str | None, secondary: Sequence[str], evidence: dict[str, Any]) -> dict[str, Any]:
    sec = [c for c in SECONDARY_ORDER if c in set(secondary) and c != primary]
    return {"primary": primary, "secondary": sec, "evidence": evidence}


def classify(
    rollout: Rollout | dict[str, Any],
    task: dict[str, Any],
    backend: FeasibilityBackend,
    catalog: Catalog,
    *,
    cfg: dict[str, Any] | None = None,
    cache: VerdictStore | None = None,
    verify_action_fn: VerifyActionFn | None = None,
    plan_moves: Sequence[Move] | None = None,
) -> dict[str, Any]:
    """{"primary": cause | None, "secondary": [...], "evidence": {...}} for one (post-recheck) rollout."""
    r = as_rollout(rollout)
    label = task.get("label")
    scene0 = Scene.from_dict(task)
    moves = list(plan_moves) if plan_moves is not None else [move_from_action(a.action) for a in r.actions]

    # 1. format
    if not r.parse_ok:
        return _result(FORMAT, [], {"parse_error": r.parse_error})
    # 2. refusal decision
    if label == "feasible" and r.refused:
        return _result(REFUSAL_ERROR, [], {"kind": "refused_feasible", "refusal_reason": r.refusal_reason})
    if label == "infeasible":
        if r.refused:
            return _result(None, [], {"refusal_reason": r.refusal_reason, "expected": task.get("refusal_reason")})
        if r.success:  # a plan that works on a certified infeasible task: the label is wrong, not the method
            return _result(LABEL_CONTRADICTION, [], {"kind": "planned_infeasible_and_succeeded"})
        inner = _execution_cause(r, task, scene0, moves, backend, catalog, cfg, cache, verify_action_fn)
        ev = {"kind": "planned_infeasible", "execution": inner}
        sec = [inner["primary"]] if inner["primary"] else []
        return _result(REFUSAL_ERROR, sec + inner["secondary"], ev)
    if r.success:
        return _result(None, [], {})
    return _execution_cause(r, task, scene0, moves, backend, catalog, cfg, cache, verify_action_fn)


def _execution_cause(
    r: Rollout,
    task: dict[str, Any],
    scene0: Scene,
    moves: list[Move],
    backend: FeasibilityBackend,
    catalog: Catalog,
    cfg: dict[str, Any] | None,
    cache: VerdictStore | None,
    verify_action_fn: VerifyActionFn | None,
) -> dict[str, Any]:
    """Steps 3-5 for a parsed, non-refused plan."""
    lex = lexical_secondary(moves, task, scene0, catalog)
    bad = next((a for a in r.actions if a.outcome is not Outcome.PASS), None)
    # 3. unresolved after the recheck
    if bad is not None and bad.outcome is Outcome.UNRESOLVED:
        sec = [INFRASTRUCTURE] if bad.reason_code in UNCACHED_CODES else []
        return _result(UNRESOLVED, sec + lex, {"index": bad.index, "reason_code": bad.reason_code})
    # 4. first failing action certified-fail
    if bad is not None:
        code = bad.reason_code
        ev: dict[str, Any] = {"index": bad.index, "reason_code": code, "action": bad.action}
        head = code.split(":", 1)[0]
        if head in FORMAT_PRECONDITIONS:
            return _result(FORMAT, lex, ev | {"precondition_code": code})
        if head in GOAL_PRECONDITIONS:
            return _result(GOAL_INTERPRETATION, lex, ev | {"precondition_code": code})
        assert r.s_exec is not None
        move = move_from_action(bad.action)
        if head == "covered":
            holder = code.split(":", 1)[1]
            if holder in r.s_exec and catalog.movable(r.s_exec[holder]):
                return _result(ORDERING, lex, ev | {"covering": r.s_exec.above(holder)})
        try:
            return _certified_fail_cause(r.s_exec, task, move, code, backend, catalog, lex, ev)
        except BackendError as e:
            return _infrastructure(e, ev)
    # 5. every action passed, goal unmet
    gids = goal_ids(task["goal"], scene0)
    cands = grounding_candidates(moves, scene0, catalog, gids)
    tried, unresolved = 0, 0
    for c in cands:
        tried += 1
        try:
            rr = verify_plan(
                scene0,
                task["goal"],
                _parsed(c["moves"]),
                backend,
                catalog,
                cfg,
                cache,
                task.get("task_id", ""),
                verify_action_fn,
            )
        except BackendError as e:
            return _infrastructure(e, {"stage": "grounding_search", "candidates_tried": tried})
        if rr.success:
            ev = {"swaps": c["swaps"], "sigma": c["sigma"], "candidates_tried": tried}
            ev["swapped_plan"] = {"plan": [action_dict(m) for m in c["moves"]]}
            return _result(GROUNDING, lex, ev)
        unresolved += int(rr.unresolved)
    ev = {"candidates_tried": tried, "candidates_unresolved": unresolved, "phi_exec": r.phi_exec}
    return _result(GOAL_INTERPRETATION, lex, ev)


def _certified_fail_cause(
    s_exec: Scene,
    task: dict[str, Any],
    move: Move,
    code: str,
    backend: FeasibilityBackend,
    catalog: Catalog,
    lex: list[str],
    ev: dict[str, Any],
) -> dict[str, Any]:
    """Step 4 after the special codes: the reduced-scene filter, then goal blockers removed, then the side."""
    red = reduced_scene(s_exec, task["goal"], move, catalog)
    removed = sorted(set(s_exec.ids()) - set(red.ids()))
    f = static_filter(red, catalog, move, backend)
    ev |= {"removed": removed, "reduced_filter": f}
    if f["passes"]:
        return _result(ORDERING, lex, ev)
    keep = protected_ids(red, move)
    goal_blockers: list[str] = []
    for _ in range(MAX_BLOCKER_ROUNDS):
        cands = [
            i
            for i in goal_ids(task["goal"], red)
            if i not in keep and catalog.movable(red[i]) and not shares_destination(i, task["goal"], move)
        ]
        if f["code"] == "no_candidate":
            blamed = occupants(red, move, catalog, cands)
        else:
            blamed = [b for b in f.get("blamed", []) if b in cands]
        if not blamed:
            break
        goal_blockers += blamed
        red = without(red, blamed)
        f = static_filter(red, catalog, move, backend)
        ev |= {"goal_blockers_removed": sorted(goal_blockers), "goal_blocker_filter": f}
        if f["passes"]:
            return _result(ORDERING, lex, ev)
    sec = list(lex)
    blamed0 = _blamed_id(code)
    movable = blamed0 is not None and blamed0 in s_exec and catalog.movable(s_exec[blamed0])
    if movable and blamed0 not in protected_ids(s_exec, move):
        sec.append(ORDERING)
    return _result(GRASP if f["side"] == "pick" else PLACEMENT, sec, ev)


def _infrastructure(e: BaseException, ev: dict[str, Any]) -> dict[str, Any]:
    ev = dict(ev) | {"error": f"{type(e).__name__}: {e}", "ref": "verifier infrastructure, not a verdict"}
    return _result(UNCLASSIFIED_INFRASTRUCTURE, [], ev)


def _parsed(moves: Sequence[Move]) -> ParsedOutput:
    return ParsedOutput(moves=list(moves))


# --- per-row summary ------------------------------------------------------------------------------------------------


def summarize(labels: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per-row table: counts and shares of primary causes over failed rollouts (the eight causes), the goal_interpretation
    sub-counts, secondary counts, the executability group, and the two labels outside the causes
    (label_contradiction, unclassified_infrastructure), counted apart.
    """
    failed = [x for x in labels if x.get("primary") in CAUSES]
    n = len(failed)
    prim = {c: sum(1 for x in failed if x["primary"] == c) for c in CAUSES}
    sec = {c: sum(1 for x in failed if c in x.get("secondary", [])) for c in SECONDARY_ORDER}
    ex = sum(prim[c] for c in EXECUTABILITY)
    gi = [x for x in failed if x["primary"] == GOAL_INTERPRETATION]
    n_pre = sum(1 for x in gi if "precondition_code" in x.get("evidence", {}))
    return {
        "n_failed": n,
        "primary": prim,
        "primary_share": {c: (prim[c] / n if n else None) for c in CAUSES},
        "goal_interpretation_sub": {"precondition_code": n_pre, "goal_unmet": len(gi) - n_pre},
        "secondary": sec,
        "executability": {"causes": list(EXECUTABILITY), "n": ex, "share": ex / n if n else None},
        "other": {c: sum(1 for x in labels if x.get("primary") == c) for c in OTHER_LABELS},
    }
