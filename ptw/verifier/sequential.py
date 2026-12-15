"""Stateful sequential verifier: checks a plan one action at a time.

For each action: symbolic preconditions, finite placement candidates, a static grasp and collision filter over
(placement, grasp) pairs in canonical order, then MoveIt Task Constructor planning on the survivors within a fixed
budget. The result is PASS, CERTIFIED_FAIL (no candidate or no pair survives the filter) or UNRESOLVED (the budget ran
out or every planned pair failed). The goal is checked once, after the whole plan.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from ptw.core.candidates import Placement, apply_placement, grasp_set, placements
from ptw.core.preconditions import check_preconditions
from ptw.core.predicates import GoalChecker
from ptw.core.scene import Catalog, Scene
from ptw.core.schema import Move, ParsedOutput, PlanParseError, parse_output
from ptw.verifier.protocol import ActionResult, BackendTimeout, FeasibilityBackend, Outcome, Rollout

PICK_CODES = ("no_ik_pick", "grasp_collision:")


# --- canonical action, keys, seeds -----------------------------------------------------------------------------------


def action_dict(move: Move) -> dict[str, Any]:
    """The action as model-output JSON: {"action": "move", "object", "destination": {non-null fields}}."""
    d = move.destination
    dest: dict[str, Any] = {"type": d.type}
    for k in ("region", "relation", "anchor", "target"):
        v = getattr(d, k)
        if v is not None:
            dest[k] = v
    return {"action": "move", "object": move.object, "destination": dest}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def budget_tuple(cfg: dict[str, Any]) -> tuple[int, float]:
    """The effective planning budget (mtc_max_pairs, mtc_max_seconds) that verify_action uses with `cfg`."""
    b = cfg["budget"]
    return int(b["mtc_max_pairs"]), float(b["mtc_max_seconds"])


def cache_key(signature: str, action: dict[str, Any], version: str, budget: tuple[int, float]) -> str:
    """Verdict cache key, also used by the persistent VerdictCache: sha256(signature | canonical action json | verifier
    version | pairs=<int> | s=<float repr>).
    """
    pairs, seconds = int(budget[0]), float(budget[1])
    tail = f"pairs={pairs}|s={seconds!r}"
    return hashlib.sha256(f"{signature}|{canonical_json(action)}|{version}|{tail}".encode()).hexdigest()


def planner_seed(signature: str, action: dict[str, Any], salt: str) -> int:
    """MTC seed from the scene-state signature and the action: first 32 bits of a sha256."""
    return int(hashlib.sha256(f"{signature}|{canonical_json(action)}|{salt}".encode()).hexdigest()[:8], 16)


class VerdictStore(Protocol):
    """What verify_action needs from a cache: MemoryCache here, ptw.verifier.cache.VerdictCache (persistent)."""

    def get(self, key: str) -> ActionResult | None: ...

    def put(self, key: str, result: ActionResult) -> Any: ...


class MemoryCache:
    """In-process verdict cache."""

    def __init__(self) -> None:
        self._d: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._d)

    def get(self, key: str) -> ActionResult | None:
        raw = self._d.get(key)
        if raw is None:
            self.misses += 1
            return None
        self.hits += 1
        return ActionResult.from_dict(json.loads(json.dumps(raw)))

    def put(self, key: str, result: ActionResult) -> None:
        self._d.setdefault(key, result.to_dict())  # the first verdict for a key is final


# --- goals ---------------------------------------------------------------------------------------------------------


def normalize_goal(goal: Sequence[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    """Accept a list of predicate dicts or a Goal {"predicates": [...]}."""
    if isinstance(goal, dict):
        if "predicates" not in goal:
            raise ValueError("goal dict must have a 'predicates' list")
        return list(goal["predicates"])
    return list(goal)


# --- reasons -------------------------------------------------------------------------------------------------------


def _dest_text(move: Move, located: bool = False) -> str:
    """'to region left' / 'right_of plate_1' / 'on block_1' / 'in tray_1'; located=True says 'in region left'."""
    d = move.destination
    if d.type == "region":
        return f"{'in' if located else 'to'} region {d.region}"
    if d.type == "relative":
        return f"{d.relation} {d.anchor}"
    return f"{d.type} {d.target}"


def _precondition_result(move: Move, why: str) -> tuple[str, str]:
    """for a failed precondition string from check_preconditions."""
    oid, d = move.object, move.destination
    head, _, rest = why.partition(":")
    if head == "covered":
        holder, _, kids = rest.partition(" holds ")
        return f"covered:{holder}", f"pick {oid}: covered by {kids}"
    if head == "not_movable":
        return why, f"pick {oid}: {rest} is a fixed fixture"
    if head == "role_forbidden":
        return why, f"place {oid}: {d.target} cannot receive {oid} with `{d.type}` ({rest})"
    if head == "anchor_not_on_table":
        return why, f"place {oid}: anchor {rest} does not rest directly on the table"
    if head == "self_destination":
        return why, f"place {oid}: the destination is the object itself"
    if head == "unknown_object":
        return why, f"move {oid}: unknown object {rest}"
    if head == "unknown_region":
        return why, f"place {oid}: unknown region {rest}"
    return why, f"move {oid}: {why}"


def _ranked(counts: dict[str, int]) -> list[tuple[str, int]]:
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def _filter_fail_reason(
    move: Move, counts: dict[str, int], pick_codes: dict[str, str], n_grasps: int, n_pairs: int
) -> str:
    """Human reason for a certified fail of the exhaustive filter."""
    oid = move.object
    if len(pick_codes) == n_grasps:  # every grasp fails before any placement is looked at
        per: dict[str, int] = {}
        for code in pick_codes.values():
            label = code.split(":", 1)[1] if code.startswith("grasp_collision:") else code
            per[label] = per.get(label, 0) + 1
        listed = ", ".join(f"{k} ×{v}" for k, v in _ranked(per))
        if all(c == "no_ik_pick" for c in pick_codes.values()):
            return f"pick {oid}: no IK solution for any of {n_grasps} grasps at its current pose"
        return f"pick {oid}: every grasp blocked ({listed})"
    listed = ", ".join(f"{k} ×{v}" for k, v in _ranked(counts))
    return f"place {oid} {_dest_text(move)}: all {n_pairs} grasp-placement pairs fail the static check ({listed})"


# --- one action ----------------------------------------------------------------------------------------------------


def _compute_action(
    scene: Scene, catalog: Catalog, move: Move, backend: FeasibilityBackend, cfg: dict[str, Any], index: int
) -> ActionResult:
    act = action_dict(move)
    oid = move.object

    def result(outcome: Outcome, code: str, reason: str, **kw: Any) -> ActionResult:
        return ActionResult(index, act, outcome, reason, reason_code=code, **kw)

    ok, why = check_preconditions(scene, catalog, move)  # step 1
    if not ok:
        code, reason = _precondition_result(move, why)
        return result(Outcome.CERTIFIED_FAIL, code, reason)

    cands = placements(scene, catalog, move)  # step 2, canonical order
    if not cands:
        return result(
            Outcome.CERTIFIED_FAIL, "no_candidate", f"place {oid}: no placement {_dest_text(move, located=True)}"
        )

    max_pairs, max_s = budget_tuple(cfg)  # the same pair verify_action puts in the cache key
    seed = planner_seed(scene.signature(), act, str(cfg["seeding"]["planner_seed_salt"]))
    sig = backend.load_scene(scene)
    grasps = grasp_set(scene[oid], catalog)

    counts: dict[str, int] = {}
    pick_codes: dict[str, str] = {}  # grasp name -> pick-side failure code (it does not depend on the placement)
    n_pairs = survivors = planned = 0
    spent = 0.0
    # Placement-major, grasp-minor: the order of ptw.core.candidates.iter_candidate_pairs, without recomputing the
    # placements that step 2 already produced.
    for p in cands:
        for g in grasps:
            n_pairs += 1
            ok, code = backend.static_check(sig, oid, g, p.pose, support=p.support)  # step 3
            if not ok:
                counts[code] = counts.get(code, 0) + 1
                if code.startswith(PICK_CODES):
                    pick_codes.setdefault(g.name, code)
                continue
            survivors += 1
            t0 = time.perf_counter()
            verdict = backend.plan(sig, oid, g, p.pose, seed, max_s - spent, support=p.support)  # step 4
            spent += time.perf_counter() - t0
            planned += 1
            if verdict == "pass":
                where = f"({p.pose.x:.2f}, {p.pose.y:.2f}, yaw {p.pose.yaw:g}) on {p.support}"
                return result(
                    Outcome.PASS,
                    "pass",
                    f"move {oid} {_dest_text(move)}: pass with {g.name} at {where}",
                    grasp=g,
                    placement=p.pose,
                    support=p.support,
                    pairs_tried=planned,
                )
            if planned >= max_pairs or spent >= max_s:
                return result(
                    Outcome.UNRESOLVED,
                    "budget_exhausted",
                    f"move {oid} {_dest_text(move)}: {planned} surviving pairs planned in {spent:.1f} s without a"
                    f" motion (budget {max_pairs} pairs / {max_s:g} s)",
                    pairs_tried=planned,
                )

    if survivors == 0:  # step 5: certified fail only when the exhaustive filter leaves nothing
        code = _ranked(counts)[0][0]
        reason = _filter_fail_reason(move, counts, pick_codes, len(grasps), n_pairs)
        return result(Outcome.CERTIFIED_FAIL, code, reason)
    return result(
        Outcome.UNRESOLVED,
        "no_motion",
        f"move {oid} {_dest_text(move)}: all {survivors} surviving pairs planned, none found a motion",
        pairs_tried=planned,
    )


def verify_action(
    scene: Scene,
    catalog: Catalog,
    move: Move,
    backend: FeasibilityBackend,
    cfg: dict[str, Any] | None = None,
    cache: VerdictStore | None = None,
    index: int = 0,
) -> ActionResult:
    """Verdict on one action in `scene` (steps 1–5, 7)."""
    t0 = time.perf_counter()
    cfg = catalog.vcfg if cfg is None else cfg
    key = cache_key(scene.signature(), action_dict(move), backend.version(), budget_tuple(cfg))
    if cache is not None:
        hit = cache.get(key)
        if hit is not None:
            hit.index = index
            hit.time_s = time.perf_counter() - t0
            return hit
    try:
        res = _compute_action(scene, catalog, move, backend, cfg, index)
    except BackendTimeout as e:
        res = ActionResult(
            index,
            action_dict(move),
            Outcome.UNRESOLVED,
            f"move {move.object} {_dest_text(move)}: verifier backend timed out ({e})",
            reason_code="backend_timeout",
        )
        res.time_s = time.perf_counter() - t0
        return res
    res.time_s = time.perf_counter() - t0
    if cache is not None:
        cache.put(key, res)
    return res


VerifyActionFn = Callable[..., ActionResult]
"""verify_action's signature: (scene, catalog, move, backend, cfg, cache, index) -> ActionResult."""


# --- whole outputs -------------------------------------------------------------------------------------------------


def verify_refusal(
    scene: Scene,
    goal: Sequence[dict[str, Any]] | dict[str, Any],
    parsed: ParsedOutput,
    backend: FeasibilityBackend,
    catalog: Catalog,
    task_id: str = "",
) -> Rollout:
    """A refusal executes nothing: s_exec is the initial scene and Φ_exec = Φ0."""
    phi0 = GoalChecker(scene, catalog).phi(normalize_goal(goal))
    return Rollout(
        task_id=task_id,
        verifier_version=backend.version(),
        parse_ok=True,
        refused=True,
        refusal_reason=parsed.refusal,
        s_exec=scene,
        phi0=phi0,
        phi_exec=phi0,
    )


def verify_plan(
    scene: Scene,
    goal: Sequence[dict[str, Any]] | dict[str, Any],
    parsed: ParsedOutput,
    backend: FeasibilityBackend,
    catalog: Catalog,
    cfg: dict[str, Any] | None = None,
    cache: VerdictStore | None = None,
    task_id: str = "",
    verify_action_fn: VerifyActionFn | None = None,
) -> Rollout:
    """`verify_action_fn` (default verify_action) computes each action's verdict; the pool passes one that goes through its
    queue, cache and lanes, so goal, Φ and s_exec are computed here in one place.
    """
    fn = verify_action if verify_action_fn is None else verify_action_fn
    if parsed.refused:
        return verify_refusal(scene, goal, parsed, backend, catalog, task_id)
    cfg = catalog.vcfg if cfg is None else cfg
    preds = normalize_goal(goal)
    phi0 = GoalChecker(scene, catalog).phi(preds)
    cur = scene
    actions: list[ActionResult] = []
    for i, move in enumerate(parsed.moves):
        res = fn(cur, catalog, move, backend, cfg, cache, i)
        actions.append(res)
        if res.outcome is not Outcome.PASS:
            break  # the rollout stops at the first action that does not pass
        assert res.placement is not None and res.support is not None
        cur = apply_placement(cur, move.object, Placement(res.placement, res.support))  # step 6
    prefix = sum(1 for a in actions if a.outcome is Outcome.PASS)
    g = GoalChecker(cur, catalog)
    return Rollout(
        task_id=task_id,
        verifier_version=backend.version(),
        parse_ok=True,
        actions=actions,
        executed_prefix=prefix,
        goal_met=prefix == len(parsed.moves) and g.goal_met(preds),
        phi0=phi0,
        phi_exec=g.phi(preds),
        s_exec=cur,
    )


def verify_text(
    text: str,
    scene: Scene,
    goal: Sequence[dict[str, Any]] | dict[str, Any],
    backend: FeasibilityBackend,
    catalog: Catalog,
    cfg: dict[str, Any] | None = None,
    cache: VerdictStore | None = None,
    task_id: str = "",
    verify_action_fn: VerifyActionFn | None = None,
) -> Rollout:
    """Parse one raw model output and verify it."""
    cfg = catalog.vcfg if cfg is None else cfg
    try:
        parsed = parse_output(text, scene.ids(), catalog.region_names(), int(cfg["plan"]["max_actions"]))
    except PlanParseError as e:
        phi0 = GoalChecker(scene, catalog).phi(normalize_goal(goal))
        return Rollout(
            task_id=task_id,
            verifier_version=backend.version(),
            parse_ok=False,
            parse_error=f"{e.kind}: {e.detail}",
            s_exec=scene,
            phi0=phi0,
            phi_exec=phi0,
        )
    return verify_plan(scene, goal, parsed, backend, catalog, cfg, cache, task_id, verify_action_fn)
