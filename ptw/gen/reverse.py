"""Feasible tasks by reverse construction.

A goal is built by canonical moves, a scramble is planted around it (blockers on top, crowded regions, covered objects),
and the reversed scramble is re-verified forward as the witness plan.

    python -m ptw.gen.reverse --backend stub --split dev --n-scenes 100 --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ptw.core.candidates import Placement, apply_placement, grasp_set, placements
from ptw.core.predicates import GoalChecker
from ptw.core.roles import BOWL_ORDER, TRAY_ITEMS, can_receive
from ptw.core.scene import TABLE, Catalog, Item, Scene
from ptw.core.schema import RELATIONS, Destination, Move, ParsedOutput
from ptw.gen.instructions import GRAMMAR_VERSION, render_instruction
from ptw.gen.scenes import default_catalog, family_slot, load_datagen_config, parse_scene_id, sample_scene
from ptw.verifier.protocol import ActionResult, BackendTimeout, FeasibilityBackend, Outcome
from ptw.verifier.sequential import PICK_CODES, MemoryCache, action_dict, verify_action, verify_plan

REVERSE_VERSION = "reverse-v1"
FAMILIES = ("F1_clear_and_place", "F2_stack", "F3_nest")
FAMILY_CODE = {"F1_clear_and_place": "F1", "F2_stack": "F2", "F3_nest": "F3"}
DIFFICULTIES = ("d0", "d1", "d2")
MAX_ATTEMPTS = 3  # task seeds tried per slot before the slot is left empty
WITNESS_BUDGET = 48  # verify_action calls the witness search may spend
MAX_BLOCKERS = 3
MAX_PLACE_BLOCKERS = 5  # blocked_place: the goal move has ~20 placements x 4 grasps to block, so more items are allowed
MAX_OCCUPIERS = 3
FILLER_TRIES = 10
BLOCKER_PREF = ("box", "cup", "bowl", "block")  # tall first; plates (0.02 m) never block a gripper
STUB_NOTE = (
    "Generated with the stub backend: for development only. Dataset tasks and labels come from the MoveIt backend."
)
CODES_FAIL_PLACE = ("no_candidate", "place_collision:")

# --- small helpers -------------------------------------------------------------------------------------------------


class Reject(Exception):
    """A construction attempt that produced no task; `cause` is the logged rejection cause."""

    def __init__(self, cause: str) -> None:
        super().__init__(cause)
        self.cause = cause


SOCKET_ENV = "PTW_VERIFIER_SOCKET"
DEFAULT_SOCKET = "/tmp/ptw.sock"
GEN_CLIENT_TIMEOUT_S = 900.0


class BackendUnavailable(RuntimeError):
    pass


def derive_seed(*parts: Any) -> int:
    """31-bit seed from sha256 of the ':'-joined parts (never Python's hash())."""
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def task_seed_for(scene_seed_: int, family: str, slot: int, attempt: int) -> int:
    return derive_seed("t3", scene_seed_, family, slot, attempt)


def mv(obj: str, type_: str, **kw: str) -> Move:
    return Move(obj, Destination(type_, **kw))


def region_mv(obj: str, region: str) -> Move:
    return mv(obj, "region", region=region)


def rel_mv(obj: str, relation: str, anchor: str) -> Move:
    return mv(obj, "relative", relation=relation, anchor=anchor)


def on_mv(obj: str, target: str) -> Move:
    return mv(obj, "on", target=target)


def in_mv(obj: str, target: str) -> Move:
    return mv(obj, "in", target=target)


def move_from_dict(d: dict[str, Any]) -> Move:
    dest = d["destination"]
    return Move(
        d["object"],
        Destination(dest["type"], dest.get("region"), dest.get("relation"), dest.get("anchor"), dest.get("target")),
    )


def plan_json(moves: Sequence[Move]) -> dict[str, Any]:
    return {"plan": [action_dict(m) for m in moves]}


def _pose(p: Any) -> dict[str, float]:
    return {"x": p.x, "y": p.y, "z": p.z, "yaw": p.yaw}


def probe_dict(r: ActionResult) -> dict[str, Any]:
    """Deterministic part of an action result (no timing)."""
    return {"action": r.action, "outcome": r.outcome.value, "reason_code": r.reason_code}


def make_backend(name: str, catalog: Catalog) -> FeasibilityBackend:
    """`stub` (development only) or `moveit`: a ptw.backends.moveit_client.MoveItBackend on the pool socket."""
    if name == "stub":
        from ptw.backends.stub import StubBackend

        return StubBackend(catalog)
    if name == "moveit":
        sock = os.environ.get(SOCKET_ENV, DEFAULT_SOCKET)
        try:
            from ptw.backends.moveit_client import MoveItBackend

            backend = MoveItBackend(
                socket_path=sock,
                connect_retry_s=2.0,
                timeout_s=GEN_CLIENT_TIMEOUT_S,
                plan_timeout_margin_s=GEN_CLIENT_TIMEOUT_S,
            )
            backend.version()  # ping: fail fast if the pool is not serving
            return backend  # type: ignore[return-value]
        except Exception as e:  # import, constructor or connection failure of the real backend: a message, not a trace
            raise BackendUnavailable(
                f"--backend moveit: could not reach the verifier pool through MoveItBackend at {sock} "
                f"({type(e).__name__}: {e}). Start it first: python -m ptw.verifier.cli serve --workers N "
                f"--socket {sock}"
            ) from e
    raise BackendUnavailable(f"unknown backend {name!r}; expected stub or moveit")


_GEN_RECHECK: list[float | None] = [None]
GEN_STATS: Counter[str] = Counter()
GEN_RECHECKS: list[dict[str, Any]] = []


def set_generation_recheck(seconds: float | None) -> None:
    """enable (seconds, e.g. budget.recheck_seconds) or disable (None) the generation-time recheck in this process."""
    _GEN_RECHECK[0] = None if seconds is None else float(seconds)


def generation_recheck() -> float | None:
    return _GEN_RECHECK[0]


def drain_generation_log() -> tuple[Counter[str], list[dict[str, Any]]]:
    """(verdict counters, computed recheck entries) since the last drain; both are reset."""
    stats, log = Counter(GEN_STATS), list(GEN_RECHECKS)
    GEN_STATS.clear()
    GEN_RECHECKS.clear()
    return stats, log


TIMEOUT_RETRIES = 2
SLOT_MAX_VERIFY = 1000
SLOT_MAX_RECHECKS = 10
_GEN_CAP: list[bool] = [False]
_SLOT_USE: list[Counter[str] | None] = [None]  # the running slot's verdict / recheck counts (None: no capped slot)


class SlotCap(Exception):
    """the running slot reached SLOT_MAX_VERIFY verdicts (`kind` "verify") or SLOT_MAX_RECHECKS rechecks ("recheck")."""

    def __init__(self, kind: str) -> None:
        super().__init__(f"slot_cap:{kind}")
        self.kind = kind


def set_generation_cap(on: bool) -> None:
    """enable or disable the per-slot cap in this process (parallel_map hands it to its worker processes)."""
    _GEN_CAP[0] = bool(on)


def generation_cap() -> bool:
    return _GEN_CAP[0]


def cap_settings() -> dict[str, Any]:
    """The settings in effect."""
    return {"on": _GEN_CAP[0], "slot_max_verify": SLOT_MAX_VERIFY, "slot_max_rechecks": SLOT_MAX_RECHECKS}


def _verdict_key(r: ActionResult) -> str:
    return r.outcome.value if r.outcome is not Outcome.UNRESOLVED else f"unresolved:{r.reason_code}"


# --- verifier context ----------------------------------------------------------------------------------------------


class Ctx:
    """Backend, catalog and a per-task verdict cache; counts verify calls."""

    def __init__(self, backend: FeasibilityBackend, catalog: Catalog, cfg: dict[str, Any] | None = None) -> None:
        self.backend = backend
        self.catalog = catalog
        self.vcfg = catalog.vcfg
        self.cfg = cfg or load_datagen_config()
        self.regions = catalog.region_names()
        self.cache = MemoryCache()
        self.calls = 0
        self.static_checks = 0  # direct backend.static_check calls by the search heuristics (not verdicts)
        self.unresolved = 0
        self._pick: dict[tuple[str, str], bool] = {}
        self.recheck_s = generation_recheck()
        self.recheck_cfg: dict[str, Any] | None = None
        if self.recheck_s is not None:
            from ptw.eval.score import budget_cfg

            self.recheck_cfg = budget_cfg(self.vcfg, self.recheck_s)
        self.recheck_log: list[dict[str, Any]] = []  # every recheck of this Ctx (cached ones too), in call order
        self.last_plan_rechecks: list[dict[str, Any]] = []  # the rechecks of the last Ctx.plan call

    def static_check(self, sig: Any, oid: str, grasp: Any, pose: Any, support: str) -> tuple[bool, str]:
        """Direct backend.static_check (search heuristics only, counted so the real backend load is visible)."""
        self.static_checks += 1
        ok, code = self.backend.static_check(sig, oid, grasp, pose, support=support)[:2]
        return ok, code

    def _va(self, scene: Scene, move: Move, cfg: dict[str, Any], cache: MemoryCache | None, index: int) -> ActionResult:
        """verify_action; in generation mode an UNRESOLVED `backend_timeout` is retried up to TIMEOUT_RETRIES times.
        verify_action reloads the scene, so a retry reaches a live worker, and a deterministic worker cannot change a
        real verdict.
        """
        r = verify_action(scene, self.catalog, move, self.backend, cfg, cache, index)
        tries = 0
        while self.recheck_cfg is not None and r.reason_code == "backend_timeout" and tries < TIMEOUT_RETRIES:
            tries += 1
            GEN_STATS["timeout_retries"] += 1
            r = verify_action(scene, self.catalog, move, self.backend, cfg, cache, index)
        if tries and r.reason_code == "backend_timeout":
            GEN_STATS["timeout_retries_exhausted"] += 1
        return r

    def _verdict(self, scene: Scene, move: Move, cache: MemoryCache | None, index: int) -> ActionResult:
        """verify_action at the verifier budget, then the recheck if it is on and the verdict is budget_exhausted."""
        use = _SLOT_USE[0]
        if use is not None:
            if use["verify"] >= SLOT_MAX_VERIFY:
                GEN_STATS["slot_cap:verify"] += 1
                raise SlotCap("verify")
            use["verify"] += 1
        r = self._va(scene, move, self.vcfg, cache, index)
        GEN_STATS["verdicts"] += 1
        if r.outcome is Outcome.UNRESOLVED:
            GEN_STATS["verdicts_unresolved_initial"] += 1
            GEN_STATS[f"initial:{_verdict_key(r)}"] += 1
        if self.recheck_cfg is not None and r.outcome is Outcome.UNRESOLVED and r.reason_code == "budget_exhausted":
            if use is not None:
                if use["rechecks"] >= SLOT_MAX_RECHECKS:
                    GEN_STATS["slot_cap:recheck"] += 1
                    raise SlotCap("recheck")
                use["rechecks"] += 1
            n0 = len(cache) if cache is not None else 0
            r2 = self._va(scene, move, self.recheck_cfg, cache, index)
            computed = cache is None or len(cache) > n0 or r2.reason_code == "backend_timeout"
            entry = {
                "index": index,
                "action": action_dict(move),
                "scene_signature": scene.signature(),
                "initial": {"outcome": r.outcome.value, "reason_code": r.reason_code},
                "recheck": {"outcome": r2.outcome.value, "reason_code": r2.reason_code},
                "recheck_seconds": self.recheck_s,
            }
            self.recheck_log.append({**entry, "cached": not computed})
            GEN_STATS["rechecks"] += 1
            GEN_STATS[f"recheck:{_verdict_key(r2)}"] += 1
            if computed:
                GEN_STATS["rechecks_computed"] += 1
                GEN_RECHECKS.append(entry)
            r = r2
        if r.outcome is Outcome.UNRESOLVED:
            GEN_STATS["verdicts_unresolved"] += 1
            GEN_STATS[f"final:{_verdict_key(r)}"] += 1
        return r

    def verify(self, scene: Scene, move: Move, fresh: bool = False) -> ActionResult:
        self.calls += 1
        r = self._verdict(scene, move, None if fresh else self.cache, 0)
        self.unresolved += r.outcome is Outcome.UNRESOLVED
        return r

    def step(self, scene: Scene, move: Move) -> tuple[Scene | None, ActionResult]:
        r = self.verify(scene, move)
        if r.outcome is not Outcome.PASS:
            return None, r
        assert r.placement is not None and r.support is not None
        return apply_placement(scene, move.object, Placement(r.placement, r.support)), r

    def pickable(self, scene: Scene, oid: str) -> bool:
        """Some grasp of `oid` passes the pick side of static_check at its current pose (search filter only; the moves
        themselves are always verified).
        """
        key = (scene.signature(), oid)
        if key not in self._pick:
            it = scene[oid]
            sig = self.backend.load_scene(scene)
            self._pick[key] = any(
                not self.static_check(sig, oid, g, it.pose, support=it.support)[1].startswith(PICK_CODES)
                for g in grasp_set(it, self.catalog)
            )
        return self._pick[key]

    def goal_met(self, scene: Scene, preds: list[dict[str, Any]]) -> bool:
        return GoalChecker(scene, self.catalog).goal_met(preds)

    def any_holds(self, scene: Scene, preds: list[dict[str, Any]]) -> bool:
        g = GoalChecker(scene, self.catalog)
        return any(g.holds(p) for p in preds)

    def plan(self, scene: Scene, preds: list[dict[str, Any]], moves: Sequence[Move]) -> Any:
        """Forward re-verification with a FRESH cache (independent of the construction's cache)."""
        self.calls += len(moves)
        n0 = len(self.recheck_log)

        def fn(sc: Scene, _cat: Catalog, move: Move, _be: Any, _cfg: Any, cache: Any, index: int) -> ActionResult:
            return self._verdict(sc, move, cache, index)

        ro = verify_plan(
            scene, preds, ParsedOutput(moves=list(moves)), self.backend, self.catalog, self.vcfg, None,
            verify_action_fn=fn,
        )  # fmt: skip
        self.last_plan_rechecks = self.recheck_log[n0:]
        return ro


def movables(scene: Scene) -> list[Item]:
    return [it for it in scene.items() if not it.is_fixture]


def on_table(scene: Scene, oid: str) -> bool:
    return scene[oid].support == TABLE


def regions_holding(ctx: Ctx, scene: Scene, oid: str) -> list[str]:
    g = GoalChecker(scene, ctx.catalog)
    return [r for r in ctx.regions if g.at(oid, r)]


# --- goals ---------------------------------------------------------------------------------------------------------


@dataclass
class GoalSpec:
    family: str
    preds: list[dict[str, Any]]
    build: list[Move]  # natural goal plan (build order) when the goal movers are free on the table
    movers: list[str]  # objects the goal moves, in build order
    fixed: list[str]  # receivers / anchors the scramble never moves (plate, anchor, base block, outer bowl)
    pre_build: list[Move] = field(default_factory=list)  # optional relocation of the base before building
    kind: str = ""  # F1: on | in | at | relative; F2/F3: chain length "k2" | "k3"

    def goal_move(self, oid: str) -> Move:
        return next(m for m in self.build if m.object == oid)

    @property
    def objects(self) -> list[str]:
        return list(self.movers) + [f for f in self.fixed if f not in self.movers]


def _rel_pred(rel: str, a: str, b: str) -> dict[str, Any]:
    return {"pred": rel, "args": [a, b]}


def f1_options(ctx: Ctx, scene: Scene, objs: Sequence[str] | None = None) -> dict[str, list[GoalSpec]]:
    """F1 goal options per destination type, in id / config order."""
    g = GoalChecker(scene, ctx.catalog)
    out: dict[str, list[GoalSpec]] = {"on": [], "in": [], "at": [], "relative": []}
    items = scene.items()
    for o in movables(scene):
        if objs is not None and o.id not in objs:
            continue
        if not on_table(scene, o.id) or scene.children(o.id):
            continue
        fam = "F1_clear_and_place"
        for p in items:
            if p.category == "plate" and p.id != o.id and can_receive("on", "plate", p.size, o.category, o.size):
                out["on"].append(
                    GoalSpec(
                        fam, [{"pred": "on", "args": [o.id, p.id]}], [on_mv(o.id, p.id)], [o.id], [p.id], kind="on"
                    )
                )
            if p.category == "tray" and o.category in TRAY_ITEMS:
                out["in"].append(
                    GoalSpec(
                        fam, [{"pred": "in", "args": [o.id, p.id]}], [in_mv(o.id, p.id)], [o.id], [p.id], kind="in"
                    )
                )
        for r in ctx.regions:
            if not g.at(o.id, r):
                out["at"].append(
                    GoalSpec(fam, [{"pred": "at", "args": [o.id, r]}], [region_mv(o.id, r)], [o.id], [], kind="at")
                )
        for a in items:
            if a.id == o.id or a.support != TABLE:  # an anchor must rest directly on the table
                continue
            for rel in RELATIONS:
                if not getattr(g, rel)(o.id, a.id):
                    out["relative"].append(
                        GoalSpec(
                            fam,
                            [_rel_pred(rel, o.id, a.id)],
                            [rel_mv(o.id, rel, a.id)],
                            [o.id],
                            [a.id],
                            kind="relative",
                        )
                    )
    return out


def chain_options(scene: Scene, family: str, k: int) -> list[list[str]]:
    """Chains (bottom / outermost first) of k blocks (F2) or bowls (F3) with strictly decreasing sizes."""
    cat = "block" if family == "F2_stack" else "bowl"
    by_size: dict[str, list[str]] = {s: [] for s in ("large", "medium", "small")}
    for it in movables(scene):
        if it.category == cat and on_table(scene, it.id) and not scene.children(it.id):
            by_size[it.size].append(it.id)
    sizes = [s for s in ("large", "medium", "small") if by_size[s]]
    combos: list[list[str]] = []
    size_sets = (
        [[a, b] for i, a in enumerate(sizes) for b in sizes[i + 1 :]]
        if k == 2
        else ([sizes] if len(sizes) == 3 else [])
    )
    for ss in size_sets:
        partial: list[list[str]] = [[]]
        for s in ss:
            partial = [p + [i] for p in partial for i in by_size[s]]
        combos += partial
    return combos


def chain_goal(family: str, chain: list[str]) -> GoalSpec:
    pred = "on" if family == "F2_stack" else "nested"
    preds = [{"pred": pred, "args": [chain[i + 1], chain[i]]} for i in range(len(chain) - 1)]
    build = [(on_mv if family == "F2_stack" else in_mv)(chain[i + 1], chain[i]) for i in range(len(chain) - 1)]
    return GoalSpec(family, preds, build, chain[1:], [chain[0]], kind=f"k{len(chain)}")


GOAL_TRIES = 3  # goal options tried per attempt before `goal_build:*` is logged


def goal_candidates(
    ctx: Ctx,
    scene: Scene,
    family: str,
    rng: random.Random,
    k: int,
    kinds: Sequence[str] = (),
    categories: Sequence[str] = (),
) -> list[GoalSpec]:
    """Up to GOAL_TRIES distinct goals for the family, in rng order."""
    out: list[GoalSpec] = []
    if family == "F1_clear_and_place":
        opts = f1_options(ctx, scene)
        for t in opts:
            opts[t] = [
                g
                for g in opts[t]
                if (not categories or _cat_match(scene[g.movers[0]], categories)) and ctx.pickable(scene, g.movers[0])
            ]
        while len(out) < GOAL_TRIES:
            types = [t for t in ("on", "in", "at", "relative") if opts[t] and (not kinds or t in kinds)]
            if not types:
                break
            pool = opts[rng.choice(types)]
            out.append(pool.pop(rng.randrange(len(pool))))
    else:

        def ok(c: list[str]) -> bool:
            return all(ctx.pickable(scene, x) for x in c[1:])

        combos = [c for c in chain_options(scene, family, k) if ok(c)]
        if not combos and k == 3:
            combos = [c for c in chain_options(scene, family, 2) if ok(c)]
        rng.shuffle(combos)
        for c in combos[:GOAL_TRIES]:
            goal = chain_goal(family, c)
            if rng.random() < 0.5:  # relocate the base into a region first: blockers pack next to it there
                goal.pre_build = [region_mv(goal.fixed[0], rng.choice(ctx.regions[:3]))]
            out.append(goal)
    if not out:
        raise Reject("no_goal_options")
    return out


def _cat_match(it: Item, categories: Sequence[str]) -> bool:
    """`it` matches one of `categories`: "<category>" or "<category>:<size>"."""
    return it.category in categories or f"{it.category}:{it.size}" in categories


def family_available(scene: Scene, family: str) -> bool:
    """Cheap content check (no verifier call): F2 needs two block sizes, F3 two bowl sizes, F1 any movable."""
    if family == "F1_clear_and_place":
        return bool(movables(scene))
    return bool(chain_options(scene, family, 2))


def build_goal(ctx: Ctx, s0: Scene, goal: GoalSpec) -> Scene:
    """Execute the goal's canonical moves."""
    s = s0
    done: list[Move] = []
    for m in goal.pre_build:
        nxt, _ = ctx.step(s, m)
        if nxt is not None:
            s = nxt
            done.append(m)
    goal.pre_build = done
    for m in goal.build:
        nxt, r = ctx.step(s, m)
        if nxt is None:
            raise Reject(f"goal_build:{r.reason_code.split(':')[0]}")
        s = nxt
    if not ctx.goal_met(s, goal.preds):
        raise Reject("goal_build:not_met")
    return s


# --- scramble ------------------------------------------------------------------------------------------------------


@dataclass
class Step:
    move: Move
    result: ActionResult
    before: Scene
    role: str


@dataclass
class Dep:
    type: str
    obj: str  # object whose witness move is probed
    probe: Move  # provisional probe (the goal move, or a move of a blocker/coverer)
    expect: tuple[str, ...]  # accepted reason-code prefixes
    by: list[str]  # objects moved to plant it
    chain_of: str | None = None  # for an interacting dependency: the dependency type it builds on
    use_witness_move: bool = False  # final probe = the witness's first move of `obj`


class Scrambler:
    def __init__(self, ctx: Ctx, goal: GoalSpec, start: Scene, length: int, rng: random.Random) -> None:
        self.ctx, self.goal, self.state, self.length, self.rng = ctx, goal, start, length, rng
        self.steps: list[Step] = []
        self.deps: list[Dep] = []
        self.involved: list[str] = []
        self.prefer: tuple[str, ...] = ()
        self.want_chain = False  # set by plant() while the first of >= 2 wanted dependencies is planted

    # --- bookkeeping ---
    @property
    def left(self) -> int:
        return self.length - len(self.steps)

    def apply(self, move: Move, role: str) -> bool:
        nxt, r = self.ctx.step(self.state, move)
        if nxt is None:
            return False
        self.steps.append(Step(move, r, self.state, role))
        self.state = nxt
        return True

    def mark(self) -> tuple[Scene, int]:
        return self.state, len(self.steps)

    def rollback(self, m: tuple[Scene, int]) -> None:
        self.state, n = m
        del self.steps[n:]

    def goal_ids(self) -> list[str]:
        return self.goal.objects

    def free(self, *, allow_goal_movers: bool = False) -> list[str]:
        """Movables that may be moved to plant or fill: not fixed, not involved, holding nothing (id order)."""
        out = []
        for it in movables(self.state):
            if it.id in self.goal.fixed or it.id in self.involved or self.state.children(it.id):
                continue
            if it.id in self.goal.movers and not allow_goal_movers:
                continue
            out.append(it.id)
        return out

    # --- probes ---
    def probe(self, dep: Dep, scene: Scene | None = None, fresh: bool = False) -> ActionResult:
        scene = self.state if scene is None else scene
        r = self.ctx.verify(scene, dep.probe, fresh=fresh)
        if dep.type in ("blocked_grasp",) and r.reason_code == "no_candidate":
            # masked by an empty destination: probe the pick with a move to a region that has candidates
            for reg in self.ctx.regions:
                alt = self.ctx.verify(scene, region_mv(dep.obj, reg), fresh=fresh)
                if alt.reason_code != "no_candidate":
                    return alt
        return r

    def dep_holds(self, dep: Dep, scene: Scene | None = None, fresh: bool = False) -> tuple[bool, ActionResult]:
        r = self.probe(dep, scene, fresh)
        ok = r.outcome is Outcome.CERTIFIED_FAIL and r.reason_code.startswith(dep.expect)
        return ok, r

    def all_deps_hold(self) -> bool:
        return all(self.dep_holds(d)[0] for d in self.deps)

    # --- take apart ---
    def take_apart(self) -> None:
        g = self.goal
        for oid in reversed(g.movers):  # top-down
            regions = list(self.ctx.regions)
            self.rng.shuffle(regions)
            done = False
            for reg in regions:
                m = self.mark()
                if self.apply(region_mv(oid, reg), "take_apart"):
                    own = [p for p in g.preds if p["args"][0] == oid]
                    if not self.ctx.any_holds(self.state, own):
                        done = True
                        break
                self.rollback(m)
            if not done:
                raise Reject("take_apart_failed")

    # --- planting operators ---
    def _fail_score(self, scene: Scene, probe: Move, prefix: str, pick_only: bool) -> float:
        """Share of the probe's (grasp, placement) pairs failing static_check with `prefix` (search heuristic only)."""
        cat = self.ctx.catalog
        oid = probe.object
        it = scene[oid]
        sig = self.ctx.backend.load_scene(scene)
        grasps = grasp_set(it, cat)
        if pick_only:
            pairs = [(g, Placement(it.pose, it.support)) for g in grasps]
        else:
            pairs = [(g, p) for p in placements(scene, cat, probe)[:20] for g in grasps]
        if not pairs:
            return 0.0
        bad = sum(
            1 for g, p in pairs if self.ctx.static_check(sig, oid, g, p.pose, support=p.support)[1].startswith(prefix)
        )
        return bad / len(pairs)

    def op_surround(self, x: str, probe: Move, dep_type: str) -> Dep | None:
        """Move free tall items next to `x` (relative to it, or into its region), greedily by the share of probe pairs they
        block, until the probe certified-fails with grasp_collision (`blocked_grasp`, up to MAX_BLOCKERS) or
        place_collision (`blocked_place` around the F2 base block, up to MAX_PLACE_BLOCKERS).
        """
        if not on_table(self.state, x) or self.left <= 0:
            return None
        prefix = "grasp_collision:" if dep_type == "blocked_grasp" else "place_collision:"
        pool = [b for b in self.free() if self.state[b].category in BLOCKER_PREF and b != x]
        pool.sort(key=lambda b: (BLOCKER_PREF.index(self.state[b].category), b))
        if not pool:
            return None
        m0 = self.mark()
        used: list[str] = []
        dep = Dep(dep_type, probe.object, probe, (prefix,), used)
        cap = MAX_BLOCKERS if dep_type == "blocked_grasp" else MAX_PLACE_BLOCKERS
        for _ in range(min(cap, self.left)):
            # Greedy over (blocker, destination) by the share of probe pairs blocked. A move that does not raise the
            # share is still taken: with the canonical relative order the first blocker on a side lands at the far
            # end of the lateral window and only the next one lands close (it must not stop the search).
            best: tuple[float, Move] | None = None
            dests = [Destination("relative", relation=r, anchor=x) for r in RELATIONS]
            dests += [Destination("region", region=r) for r in regions_holding(self.ctx, self.state, x)]
            for b in [b for b in pool if b not in used][: 2 if dep_type == "blocked_grasp" else 3]:
                for d in dests:
                    nxt, _ = self.ctx.step(self.state, Move(b, d))
                    if nxt is None:
                        continue
                    s = self._fail_score(nxt, probe, prefix, dep_type == "blocked_grasp")
                    if best is None or s > best[0]:
                        best = (s, Move(b, d))
            if best is None:
                break
            self.apply(best[1], f"plant:{dep_type}")
            used.append(best[1].object)
            if best[0] >= 1.0 and self.dep_holds(dep)[0]:
                self.involved += used + [x]
                return dep
        self.rollback(m0)
        return None

    def _coverers(self, x: str, pool: list[str]) -> tuple[str, list[str]]:
        """(destination type, candidate coverers) for covering `x`."""
        X = self.state[x]
        if X.category == "bowl":
            return "in", [
                c
                for c in pool
                if self.state[c].category == "bowl" and BOWL_ORDER[self.state[c].size] < BOWL_ORDER[X.size]
            ]
        if X.category in ("plate", "block"):
            return "on", [
                c for c in pool if can_receive("on", X.category, X.size, self.state[c].category, self.state[c].size)
            ]
        return "", []

    def _coverable(self, c: str, exclude: str) -> bool:
        """Some other free item could be put on / in `c` (so a covered_chain can build on it)."""
        _, cands = self._coverers(c, [o for o in self.free() if o not in (c, exclude)])
        return bool(cands)

    def op_cover(
        self, x: str, probe: Move, dep_type: str, expect: tuple[str, ...], pool: list[str], chain_of: str | None = None
    ) -> Dep | None:
        """Put one coverer on / in `x` (rng order over `pool`) so that `probe` certified-fails with `expect`."""
        if self.left <= 0 or self.state.children(x):
            return None
        dtype, cands = self._coverers(x, [c for c in pool if c != x and on_table(self.state, c)])
        self.rng.shuffle(cands)
        if self.want_chain:  # a d2 target: coverers that can themselves be covered first (stable sort keeps rng order)
            cands.sort(key=lambda c: not self._coverable(c, exclude=x))
        for c in cands[:4]:
            m = self.mark()
            if self.apply(Move(c, Destination(dtype, target=x)), f"plant:{dep_type}"):
                dep = Dep(dep_type, probe.object, probe, expect, [c], chain_of=chain_of)
                if dep_type in ("covered", "covered_chain"):
                    dep.use_witness_move = probe.object not in self.goal.movers
                if self.dep_holds(dep)[0]:
                    self.involved += [c, x]
                    return dep
            self.rollback(m)
        return None

    def op_occupy(self) -> Dep | None:
        """F1 `in` / `at` / `relative` goals: move free items into the goal destination until the goal move fails."""
        g = self.goal
        gm = g.build[0]
        if gm.destination.type == "on" or self.left <= 0:
            return None
        pool = self.free()
        if gm.destination.type == "in":
            pool = [c for c in pool if self.state[c].category in TRAY_ITEMS]
        pool.sort(key=lambda c: (-_size_rank(self.ctx.catalog, self.state[c]), c))  # large items first
        if self.want_chain:
            pool.sort(key=lambda c: not self._coverable(c, exclude=gm.object))
        m0 = self.mark()
        dep = Dep("occupied_region", gm.object, gm, CODES_FAIL_PLACE, [])
        for c in pool:
            if len(self.steps) - m0[1] >= MAX_OCCUPIERS or self.left <= 0:
                break
            if self.apply(Move(c, gm.destination), "plant:occupied_region"):
                dep.by.append(c)
                if self.dep_holds(dep)[0]:
                    self.involved += dep.by
                    return dep
        self.rollback(m0)
        return None

    def plant(self, n_deps: int) -> None:
        """Plant up to `n_deps` dependencies."""
        for k in range(n_deps):
            if self.left <= 0:
                return
            ops = self._ops()
            self.rng.shuffle(ops)
            if k > 0:
                ops = self._chain_ops() + ops
            if self.prefer:
                ops = [o for o in ops if o[0] in self.prefer] + [o for o in ops if o[0] not in self.prefer]
            self.want_chain = k == 0 and n_deps >= 2
            for _, op in ops:
                m, n_inv = self.mark(), len(self.involved)
                dep = op()
                if dep is None:
                    continue
                if any((d.type, d.obj) == (dep.type, dep.obj) for d in self.deps):
                    self.rollback(m)  # the same dependency twice on one object is not a second dependency
                    del self.involved[n_inv:]
                    continue
                self.deps.append(dep)
                break

    def _chain_ops(self) -> list[tuple[str, Callable[[], Dep | None]]]:
        """Interacting second dependency: cover an object planted by an earlier dependency (its witness move must then wait
        for the cover to be removed).
        """
        out: list[tuple[str, Callable[[], Dep | None]]] = []
        for d in list(self.deps):
            for b in d.by:
                if self.state[b].category in ("block", "plate", "bowl"):
                    probe = region_mv(b, self.ctx.regions[0])

                    def op(b: str = b, probe: Move = probe, d: Dep = d) -> Dep | None:
                        return self.op_cover(b, probe, "covered_chain", (f"covered:{b}",), self.free(), chain_of=d.type)

                    out.append(("covered_chain", op))
        return out

    def _ops(self) -> list[tuple[str, Callable[[], Dep | None]]]:
        """(dependency type, operator) pairs for the family, in a fixed order (plant() shuffles them)."""
        g, fam = self.goal, self.goal.family
        ops: list[tuple[str, Callable[[], Dep | None]]] = []
        if fam == "F1_clear_and_place":
            o, gm = g.movers[0], g.build[0]
            ops.append(("blocked_grasp", lambda: self.op_surround(o, gm, "blocked_grasp")))
            ops.append(("covered", lambda: self.op_cover(o, gm, "covered", (f"covered:{o}",), self.free())))
            if gm.destination.type == "on":
                p = gm.destination.target
                assert p is not None
                ops.append(
                    ("covered_target", lambda: self.op_cover(p, gm, "covered_target", CODES_FAIL_PLACE, self.free()))
                )
            else:
                ops.append(("occupied_region", self.op_occupy))
            return ops
        base, movers = g.fixed[0], g.movers
        first = g.build[0]  # b2 on b1 / m in l

        def bpool() -> list[str]:
            return self.free(allow_goal_movers=True)

        # F2: the largest block covered (build order); F3: a bowl in the outer bowl (wrong nesting order with the
        # goal's own smallest bowl, else a distractor bowl: covered target). Both probe the first build move.
        dtype = "build_order" if fam == "F2_stack" else ("nesting_order" if len(movers) == 2 else "covered_target")
        ops.append(
            (
                dtype,
                lambda: self.op_cover(base, first, dtype, CODES_FAIL_PLACE, [c for c in bpool() if c != first.object]),
            )
        )
        ops.append(("blocked_place", lambda: self.op_surround(base, first, "blocked_place")))
        for x in movers:
            gx = g.goal_move(x)
            ops.append(
                (
                    "covered",
                    lambda x=x, gx=gx: self.op_cover(
                        x, gx, "covered", (f"covered:{x}",), [c for c in bpool() if c != x]
                    ),
                )
            )
            ops.append(("blocked_grasp", lambda x=x, gx=gx: self.op_surround(x, gx, "blocked_grasp")))
        return ops

    # --- fillers ---
    def fill(self) -> None:
        while self.left > 0:
            # free distractors; if there are none, re-park a goal mover (its witness then restores it twice)
            pool = self.free() or self.free(allow_goal_movers=True)
            if not pool:
                raise Reject("no_filler")
            tries = 0
            placed = False
            while tries < FILLER_TRIES and not placed:
                tries += 1
                c = self.rng.choice(pool)
                if self.rng.random() < 0.7:
                    m = region_mv(c, self.rng.choice(self.ctx.regions))
                else:
                    anchors = [a.id for a in self.state.items() if a.id != c and a.support == TABLE]
                    m = rel_mv(c, self.rng.choice(RELATIONS), self.rng.choice(anchors))
                mk = self.mark()
                if self.apply(m, "filler"):
                    if self.all_deps_hold():
                        placed = True
                    else:
                        self.rollback(mk)
            if not placed:
                raise Reject("no_filler")


def _size_rank(catalog: Catalog, it: Item) -> float:
    return catalog.footprint(it).area


# --- witness -------------------------------------------------------------------------------------------------------


def _restore_options(ctx: Ctx, step: Step, goal: GoalSpec, first_move: bool) -> list[Destination]:
    x = step.move.object
    pre = step.before[x]
    if pre.support != TABLE:
        sup = step.before[pre.support]
        return [Destination("in" if sup.category in ("tray", "bowl") else "on", target=sup.id)]
    out: list[Destination] = []
    if x in goal.movers and first_move:
        d = goal.goal_move(x).destination
        if d.type in ("region", "relative"):
            out.append(d)
    for r in regions_holding(ctx, step.before, x):
        out.append(Destination("region", region=r))
    g = GoalChecker(step.before, ctx.catalog)
    anchors = [a for a in step.before.items() if a.id != x and a.support == TABLE]
    anchors.sort(key=lambda a: (math.hypot(a.pose.x - pre.pose.x, a.pose.y - pre.pose.y), a.id))
    n_rel = 0
    for a in anchors:
        if n_rel >= 2:
            break
        for rel in RELATIONS:
            if getattr(g, rel)(x, a.id):
                out.append(Destination("relative", relation=rel, anchor=a.id))
                n_rel += 1
                break
    for r in ctx.regions:
        out.append(Destination("region", region=r))
    uniq: list[Destination] = []
    for d in out:
        if d not in uniq:
            uniq.append(d)
    return uniq


def derive_witness(ctx: Ctx, steps: list[Step], goal: GoalSpec, start: Scene) -> list[Move] | None:
    """Reverse the scramble into grammar moves; bounded DFS over destination choices so the goal holds at the end."""
    first_idx: dict[str, int] = {}
    for i, st in enumerate(steps):
        first_idx.setdefault(st.move.object, i)
    order = list(reversed(range(len(steps))))
    opts = [_restore_options(ctx, steps[i], goal, first_idx[steps[i].move.object] == i) for i in order]
    objs = [steps[i].move.object for i in order]
    budget = [WITNESS_BUDGET]

    def dfs(state: Scene, j: int, acc: list[Move]) -> list[Move] | None:
        if j == len(opts):
            return acc if ctx.goal_met(state, goal.preds) else None
        for d in opts[j]:
            if budget[0] <= 0:
                return None
            budget[0] -= 1
            m = Move(objs[j], d)
            nxt, _ = ctx.step(state, m)
            if nxt is None:
                continue
            out = dfs(nxt, j + 1, acc + [m])
            if out is not None:
                return out
        return None

    return dfs(start, 0, [])


# --- feasible tasks ------------------------------------------------------------------------------------------------


PLANTED_LEVELS = ("d0", "d1", "d1+", "d2")


def planted_level(kept: Sequence[dict[str, Any]]) -> str:
    """Planted (construction-intent) level of the probe-verified planted dependencies: d0 (none), d1 (one), d2 (two or more
    of which one INTERACTS with another: a `chain_of` dependency on an object that an earlier kept dependency moved, so
    resolving one changes what the other needs, configs/datagen.yaml difficulty_rule) and "d1+" (two or more, all
    independent).
    """
    if not kept:
        return "d0"
    if len(kept) == 1:
        return "d1"
    return "d2" if interacting(kept) else "d1+"


def interacting(kept: Sequence[dict[str, Any]]) -> bool:
    return any(
        d["chain_of"] and any(d["object"] in e["by"] for e in kept if e is not d and e["type"] == d["chain_of"])
        for d in kept
    )


def target_for_seed(task_seed: int) -> str:
    """Default target difficulty of a task seed (d0/d1/d2 uniform), a function of the seed alone (reproducible)."""
    return DIFFICULTIES[derive_seed("target", task_seed) % len(DIFFICULTIES)]


def _base_fields(
    base: dict[str, Any], family: str, task_seed: int, init: Scene, preds: list[dict[str, Any]]
) -> dict[str, Any]:
    init_d = init.to_dict(split=base["split"], seed=base["seed"])
    return {
        "task_id": f"{base['scene_id']}-{FAMILY_CODE[family]}-{task_seed:010d}",
        "scene_id": base["scene_id"],
        "split": base["split"],
        "seed": task_seed,
        "scene_seed": base["seed"],
        "objects": init_d["objects"],
        "fixtures": init_d["fixtures"],
        "image_paths": None,
        "instruction": render_instruction({"predicates": preds}, init, task_seed),
        "instruction_source": "grammar",
        "grammar_version": GRAMMAR_VERSION,
        "family": family,
        "goal": {"predicates": preds},
    }


def build_feasible(
    base: dict[str, Any],
    family: str,
    task_seed: int,
    backend: FeasibilityBackend,
    catalog: Catalog | None = None,
    cfg: dict[str, Any] | None = None,
    *,
    target_difficulty: str | None = None,
    lengths: Sequence[int] | None = None,
    prefer: Sequence[str] = (),
    goal_kinds: Sequence[str] = (),
    goal_categories: Sequence[str] = (),
    stats: Counter[str] | None = None,
) -> dict[str, Any]:
    """One feasible task record from base scene `base`, or raise Reject(cause)."""
    catalog = catalog or default_catalog()
    ctx = Ctx(backend, catalog, cfg)
    try:
        return _build_feasible(
            ctx,
            base,
            family,
            task_seed,
            target_difficulty,
            lengths,
            tuple(prefer),
            tuple(goal_kinds),
            tuple(goal_categories),
            stats,
        )
    finally:
        if stats is not None:
            stats["verify_calls"] += ctx.calls
            stats["heuristic_static_checks"] += ctx.static_checks
            stats["unresolved_verdicts"] += ctx.unresolved


def _build_feasible(
    ctx: Ctx,
    base: dict[str, Any],
    family: str,
    task_seed: int,
    target_difficulty: str | None,
    lengths: Sequence[int] | None,
    prefer: tuple[str, ...],
    goal_kinds: tuple[str, ...],
    goal_categories: tuple[str, ...],
    stats: Counter[str] | None,
) -> dict[str, Any]:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    rng = random.Random(task_seed)
    max_len = int(ctx.cfg["max_scramble_moves"])
    overrides: dict[str, Any] = {}
    if target_difficulty is not None:
        overrides["target_difficulty"] = target_difficulty
    if lengths is not None:
        overrides["lengths"] = [int(x) for x in lengths]
    if prefer:
        overrides["prefer"] = list(prefer)
    if goal_kinds:
        overrides["goal_kinds"] = list(goal_kinds)
    if goal_categories:
        overrides["goal_categories"] = list(goal_categories)
    lengths = [int(x) for x in (lengths or ctx.cfg["scramble_lengths"]) if int(x) <= max_len]
    d_target = target_difficulty or target_for_seed(task_seed)
    n_dep = DIFFICULTIES.index(d_target)
    ok_lengths = [x for x in lengths if x >= 1 + n_dep]
    if not ok_lengths:
        raise Reject("no_scramble_length")
    L = rng.choice(ok_lengths)
    k = 3 if (L >= 2 + n_dep and rng.random() < 0.6) else 2
    if stats is not None:
        stats["_L"] = L  # read by the caller for the yield table
    s0 = Scene.from_dict(base)
    G: Scene | None = None
    cause = "goal_build:none"
    for goal in goal_candidates(ctx, s0, family, rng, k, goal_kinds, goal_categories):
        try:
            G = build_goal(ctx, s0, goal)
            break
        except Reject as r:
            cause = r.cause
    if G is None:
        raise Reject(cause)
    n_apart = len(goal.movers)
    if L < n_apart + n_dep:
        if L < n_apart:
            raise Reject("scramble_too_short")
        n_dep = L - n_apart

    sc = Scrambler(ctx, goal, G, L, rng)
    sc.prefer = prefer
    sc.take_apart()
    sc.plant(n_dep)
    sc.fill()
    init = sc.state
    if ctx.goal_met(init, goal.preds):
        raise Reject("goal_met_initially")

    witness = derive_witness(ctx, sc.steps, goal, init)
    if witness is None:
        raise Reject("witness_search_failed")
    ro = ctx.plan(init, goal.preds, witness)
    witness_rechecks = [{k: v for k, v in e.items() if k != "scene_signature"} for e in ctx.last_plan_rechecks]
    if not (ro.success and ro.executed_prefix == len(witness) and len(witness) <= max_len):
        raise Reject("witness_reverify_failed")

    # planted dependencies, re-probed on the initial scene with a fresh cache
    kept: list[dict[str, Any]] = []
    lost: list[str] = []
    for dep in sc.deps:
        if dep.use_witness_move:
            wm = next((m for m in witness if m.object == dep.obj), None)
            if wm is not None:
                dep.probe = wm
        ok, r = sc.dep_holds(dep, init, fresh=True)
        if ok:
            kept.append(
                {
                    "type": dep.type,
                    "object": dep.obj,
                    "by": list(dep.by),
                    "chain_of": dep.chain_of,
                    "probe": probe_dict(r),
                }
            )
        else:
            lost.append(dep.type)
    goal_only = ctx.plan(init, goal.preds, goal.build).success
    intended = planted_level(kept)
    if intended == "d0" and not goal_only:
        raise Reject("accidental_dependency")
    interaction = None
    if len(kept) >= 2:
        interaction = "chain" if interacting(kept) else "independent"

    rec = _base_fields(base, family, task_seed, init, goal.preds)
    rec.update(
        {
            "label": "feasible",
            "witness_plan": plan_json(witness),
            "certificate": None,
            "expert_plan": None,
            "dependencies": [],
            "difficulty": None,
            "planted": {
                "note": "construction intent, probe-verified on the initial scene; the measured labels are `dependencies` and "
                "`difficulty`",
                "target_difficulty": d_target,
                "intended_difficulty": intended,
                "dependencies": kept,
                "lost": lost,
                "interaction": interaction,
                "goal_kind": goal.kind,
                "scramble_length": L,
                "take_apart_moves": n_apart,
                "goal_only_plan_passes": goal_only,
                "goal_build": plan_json(goal.pre_build + goal.build)["plan"],
                "scramble": [
                    {
                        "action": action_dict(st.move),
                        "role": st.role,
                        "placement": _pose(st.result.placement),
                        "support": st.result.support,
                    }
                    for st in sc.steps
                ],
            },
            "verifier_version": ctx.backend.version(),
            "generator": {"version": REVERSE_VERSION, "datagen_version": ctx.cfg["version"], "overrides": overrides},
            "initial_scene": init.to_dict(split=base["split"], seed=base["seed"]),
        }
    )
    if ctx.recheck_s is not None:
        rec["witness_rechecked"] = bool(witness_rechecks)
        rec["witness_rechecks"] = witness_rechecks
    return rec


# --- diagnostic probes (reach codes in feasible scenes) ------------------------------------------------------------


def diagnostic_probes(
    task: dict[str, Any], backend: FeasibilityBackend, catalog: Catalog | None = None
) -> list[dict[str, Any]]:
    """Extra certified-fail probes on a task's initial scene (coverage of codes that planted dependencies do not
    produce): `no_ik_pick` (an out-of-reach movable moved to a region), `no_ik_place` (a pickable movable moved `on` /
    `in` an out-of-reach receiver or the tray, else `relative` to an out-of-reach movable) and `place_collision` (a
    pickable movable moved `on` / `in` a receiver hemmed in by tall items).
    """
    catalog = catalog or default_catalog()
    ctx = Ctx(backend, catalog)
    s = Scene.from_dict(task["initial_scene"])
    out: list[dict[str, Any]] = []

    def have(code: str) -> bool:
        return any(p["reason_code"].startswith(code) for p in out)

    def record(m: Move, codes: tuple[str, ...]) -> None:
        r = ctx.verify(s, m, fresh=True)
        if r.outcome is Outcome.CERTIFIED_FAIL:
            for code in codes:
                if r.reason_code.startswith(code) and not have(code):
                    out.append({"kind": "diagnostic", **probe_dict(r)})

    free = [it for it in movables(s) if not s.children(it.id)]
    sig = backend.load_scene(s)
    unreach: list[str] = []
    for it in free:
        codes = [ctx.static_check(sig, it.id, g, it.pose, support=it.support)[1] for g in grasp_set(it, catalog)]
        if codes and all(c == "no_ik_pick" for c in codes):
            unreach.append(it.id)
    for u in unreach:
        if have("no_ik_pick"):
            break
        for reg in ctx.regions:
            record(region_mv(u, reg), ("no_ik_pick",))
            if have("no_ik_pick"):
                break
    pick_ok = [it.id for it in free if it.support == TABLE and ctx.pickable(s, it.id)]
    for x in pick_ok:
        X = s[x]
        for t in s.items():
            if have("no_ik_place") and have("place_collision:"):
                return out
            if t.id == x or s.children(t.id):
                continue
            if t.category in ("plate", "block") and can_receive("on", t.category, t.size, X.category, X.size):
                record(on_mv(x, t.id), ("no_ik_place", "place_collision:"))
            if t.category == "tray" and X.category in TRAY_ITEMS:
                record(in_mv(x, t.id), ("no_ik_place", "place_collision:"))
    for x in pick_ok[:2]:
        for a in unreach:
            if have("no_ik_place"):
                return out
            if s[a].support == TABLE:
                for rel in RELATIONS:
                    record(rel_mv(x, rel, a), ("no_ik_place",))
                    if have("no_ik_place"):
                        break
    return out


def _cleared(scene: Scene, keep: Sequence[str]) -> Scene:
    return Scene([it for it in scene.items() if it.is_fixture or it.id in keep], scene.scene_id)


def _natural_probe(
    ctx: Ctx, scene: Scene, preds: list[dict[str, Any]], plan: Sequence[Move], codes: tuple[str, ...]
) -> dict[str, Any] | None:
    """The natural goal plan must stop at a certified fail whose reason code starts with one of `codes`."""
    ro = ctx.plan(scene, preds, plan)
    fail = next((a for a in ro.actions if a.outcome is not Outcome.PASS), None)
    if fail is None or fail.outcome is not Outcome.CERTIFIED_FAIL or not fail.reason_code.startswith(codes):
        return None
    return {"plan": plan_json(plan)["plan"], "index": fail.index, **probe_dict(fail)}


def _picks(ctx: Ctx, scene: Scene, oid: str) -> bool:
    """`oid` can be picked and placed somewhere in `scene` (a region move passes)."""
    return any(ctx.verify(scene, region_mv(oid, r)).outcome is Outcome.PASS for r in ctx.regions)


def center_window(catalog: Catalog, it: Item, area: tuple[str, Any]) -> tuple[float, float, float, float] | None:
    """Rectangle of admissible centers of cylinder `it` in an area: ("region", name) in world coordinates, or ("tray", tray
    item) in the tray frame.
    """
    r = float(catalog.spec(it)["radius"])
    if area[0] == "region":
        x0, x1, y0, y1 = (float(v) for v in catalog.vcfg["regions"][area[1]])
        m = float(catalog.vcfg["thresholds"]["at_margin"])
        x0, x1, y0, y1 = x0 + m, x1 - m, y0 + m, y1 - m
    else:
        ix, iy = (float(v) for v in catalog.spec(area[1])["inner"])
        x0, x1, y0, y1 = -ix / 2, ix / 2, -iy / 2, iy / 2
    w = (x0 + r, y0 + r, x1 - r, y1 - r)
    if w[0] > w[2] + 1e-9 or w[1] > w[3] + 1e-9:
        return None
    return w


def pair_cannot_fit(catalog: Catalog, a: Item, b: Item, area: tuple[str, Any]) -> bool:
    """Sufficient condition that cylinders a and b cannot both lie in the area without overlap: the largest distance
    between admissible centers is below the smallest non-overlap distance of their 64-gon footprints.
    """
    wa, wb = center_window(catalog, a, area), center_window(catalog, b, area)
    if wa is None or wb is None:
        return True
    dx = max(wa[2] - wb[0], wb[2] - wa[0])
    dy = max(wa[3] - wb[1], wb[3] - wa[1])
    ra, rb = float(catalog.spec(a)["radius"]), float(catalog.spec(b)["radius"])
    return math.hypot(dx, dy) < (ra + rb) * math.cos(math.pi / 64) - 1e-6


def _candidate(
    base: dict[str, Any],
    family: str,
    task_seed: int,
    s: Scene,
    preds: list[dict[str, Any]],
    reason: str,
    construction: dict[str, Any],
    probe: dict[str, Any],
    cleared_probe: dict[str, Any],
    backend: FeasibilityBackend,
) -> dict[str, Any]:
    rec = _base_fields(base, family, task_seed, s, preds)
    rec.update(
        {
            "label": None,
            "intended_reason": reason,
            "construction": construction,
            "probe": probe,
            "cleared_probe": cleared_probe,
            "witness_plan": None,
            "certificate": None,
            "expert_plan": None,
            "dependencies": [],
            "difficulty": None,
            "verifier_version": backend.version(),
            "generator": {"version": REVERSE_VERSION},
            "initial_scene": s.to_dict(split=base["split"], seed=base["seed"]),
        }
    )
    return rec


REACH_CODES = ("no_ik_pick", "no_ik_place")


def build_out_of_reach_candidates(
    base: dict[str, Any],
    family: str,
    task_seed: int,
    backend: FeasibilityBackend,
    catalog: Catalog | None = None,
    max_candidates: int = 1,
) -> list[dict[str, Any]]:
    """`out_of_reach` candidates (unlabelled): the goal object has no reachable grasp at its pose (`reach_object`; F1 goals
    on / in / at only, since a relative goal could be met by moving the anchor), the F2/F3 base or the F1 plate is
    unreachable to place on and to pick (`reach_destination`), or a large item into a tray whose usable cells are all
    out of reach (`reach_tray`).
    """
    catalog = catalog or default_catalog()
    ctx = Ctx(backend, catalog)
    rng = random.Random(derive_seed("reach", task_seed))
    s = Scene.from_dict(base)
    goals: list[GoalSpec] = []
    if family == "F1_clear_and_place":
        opts = f1_options(ctx, s)
        goals = opts["on"] + opts["in"] + opts["at"]
    else:
        for k in (3, 2):
            goals += [chain_goal(family, c) for c in chain_options(s, family, k)]
    rng.shuffle(goals)
    out: list[dict[str, Any]] = []
    for goal in goals[:12]:
        keep = goal.objects
        p = _natural_probe(ctx, s, goal.preds, goal.build, REACH_CODES)
        if p is None:
            continue
        c = _natural_probe(ctx, _cleared(s, keep), goal.preds, goal.build, REACH_CODES)
        if c is None or c["reason_code"] != p["reason_code"]:
            continue
        mover = p["action"]["object"]
        if p["reason_code"] == "no_ik_pick":
            kind = "reach_object"
        else:
            target = p["action"]["destination"].get("target")
            tgt = s[target] if target else None
            if s[mover].category == "cup":
                continue
            if tgt is not None and tgt.category == "tray":
                if not (s[mover].category == "plate" or (s[mover].category == "bowl" and s[mover].size != "small")):
                    continue
                kind = "reach_tray"
            elif tgt is not None and not _picks(ctx, _cleared(s, keep), tgt.id):
                kind = "reach_destination"
            else:
                continue  # an unreachable region / destination that can itself be moved: not a reach construction
        construction = {"type": kind, "object": mover, "goal_kind": goal.kind}
        out.append(_candidate(base, family, task_seed, s, goal.preds, "out_of_reach", construction, p, c, backend))
        if len(out) >= max_candidates:
            break
    return out


def build_no_space_candidates(
    base: dict[str, Any],
    family: str,
    task_seed: int,
    backend: FeasibilityBackend,
    catalog: Catalog | None = None,
    max_candidates: int = 1,
) -> list[dict[str, Any]]:
    """`no_space` candidates (unlabelled, F1 only): two plates in one region, or two of {plate, large bowl} in the tray
    (`space_pair`, with the pairwise center-window bound as the construction proof), or one large item in a region
    partly covered by a fixture (`space_fixture`: no candidate even on the cleared scene).
    """
    if family != "F1_clear_and_place":
        return []
    catalog = catalog or default_catalog()
    ctx = Ctx(backend, catalog)
    rng = random.Random(derive_seed("space", task_seed))
    s = Scene.from_dict(base)
    big = [it for it in movables(s) if it.category == "plate" or (it.category == "bowl" and it.size == "large")]
    trays = [it for it in s.items() if it.category == "tray"]
    goals: list[tuple[str, list[dict[str, Any]], list[Move], list[str], dict[str, Any]]] = []
    for i, a in enumerate(big):
        for b in big[i + 1 :]:
            if a.category == b.category == "plate":
                for r in ctx.regions:
                    if pair_cannot_fit(catalog, a, b, ("region", r)):
                        preds = [{"pred": "at", "args": [a.id, r]}, {"pred": "at", "args": [b.id, r]}]
                        goals.append(
                            ("space_pair", preds, [region_mv(a.id, r), region_mv(b.id, r)], [a.id, b.id], {"area": r})
                        )
            for t in trays:
                if pair_cannot_fit(catalog, a, b, ("tray", t)):
                    preds = [{"pred": "in", "args": [a.id, t.id]}, {"pred": "in", "args": [b.id, t.id]}]
                    goals.append(
                        (
                            "space_pair",
                            preds,
                            [in_mv(a.id, t.id), in_mv(b.id, t.id)],
                            [a.id, b.id, t.id],
                            {"area": t.id},
                        )
                    )
    fixtures = [it for it in s.items() if it.is_fixture]
    g = GoalChecker(s, catalog)
    for r in ctx.regions:
        reg = catalog.region(r)
        if not any(catalog.footprint(f).intersects(reg) for f in fixtures):
            continue
        for it in movables(s):
            if it.category in ("plate", "box") or (it.category == "bowl" and it.size in ("large", "medium")):
                if not g.at(it.id, r):
                    goals.append(
                        (
                            "space_fixture",
                            [{"pred": "at", "args": [it.id, r]}],
                            [region_mv(it.id, r)],
                            [it.id],
                            {"area": r},
                        )
                    )
    rng.shuffle(goals)
    out: list[dict[str, Any]] = []
    for kind, preds, plan, keep, extra in goals[:12]:
        cl = _cleared(s, keep)
        movers = [m.object for m in plan]
        if not all(_picks(ctx, cl, o) for o in movers):
            continue
        p = _natural_probe(ctx, s, preds, plan, CODES_FAIL_PLACE)
        c = _natural_probe(ctx, cl, preds, plan, CODES_FAIL_PLACE)
        if p is None or c is None:
            continue
        proof = "pairwise_center_window_bound" if kind == "space_pair" else "single_object_exhaustive_on_cleared_scene"
        construction = {"type": kind, "objects": movers, "proof": proof, **extra}
        out.append(_candidate(base, "F1_clear_and_place", task_seed, s, preds, "no_space", construction, p, c, backend))
        if len(out) >= max_candidates:
            break
    return out


def label_impossible(
    candidate: dict[str, Any],
    backend: FeasibilityBackend,
    certify: Callable[..., Any] | None = None,
    catalog: Catalog | None = None,
) -> dict[str, Any] | None:
    """certify an impossible-variant candidate (ptw.gen.certificates.certify on its initial scene and goal)."""
    if certify is None:
        from ptw.gen.certificates import certify as _certify

        certify = _certify
    catalog = catalog or default_catalog()
    cert = certify({"scene": candidate["initial_scene"], "goal": candidate["goal"]}, catalog, backend)
    if cert is None:
        return None
    rec = dict(candidate)
    rec["label"] = "infeasible"
    rec["certificate"] = cert.to_dict()
    rec["refusal_reason"] = cert.reason
    rec["planted"] = None
    return rec


# --- per-scene generation and the CLI ------------------------------------------------------------------------------


def task_kind(task_seed: int, share: float) -> str:
    """Whether a task seed is an impossible-variant slot: a function of the seed alone (reproducible)."""
    return "impossible" if task_seed % 10_000 < round(share * 10_000) else "feasible"


IMPOSSIBLE_CANDIDATES = 3  # candidates per builder tried for a certificate in one impossible slot


def build_impossible(
    base: dict[str, Any],
    family: str,
    task_seed: int,
    backend: FeasibilityBackend,
    catalog: Catalog,
    y: Yield | None = None,
    exclude_goals: Sequence[str] = (),
) -> dict[str, Any] | None:
    """One certified impossible task (label "infeasible") for the slot, or None."""
    order = [build_out_of_reach_candidates, build_no_space_candidates]
    random.Random(derive_seed("impossible", task_seed)).shuffle(order)
    n_cand = 0
    for builder in order:
        for cand in builder(base, family, task_seed, backend, catalog, max_candidates=IMPOSSIBLE_CANDIDATES):
            n_cand += 1
            if json.dumps(cand["goal"], sort_keys=True) in exclude_goals:
                if y is not None:
                    y.rejections["impossible:duplicate_goal"] += 1
                continue
            rec = label_impossible(cand, backend, catalog=catalog)
            if y is not None:
                y.impossible[f"candidates:{cand['intended_reason']}"] += 1
            if rec is None:
                if y is not None:
                    y.rejections[f"impossible:uncertified:{cand['construction']['type']}"] += 1
                continue
            if y is not None and rec["refusal_reason"] != cand["intended_reason"]:
                y.impossible["certified_reason_differs"] += 1
            return rec
    if y is not None and n_cand == 0:
        y.rejections["impossible:no_construction"] += 1
    return None


D2_MAX_ATTEMPTS = 8


@dataclass
class Yield:
    attempts: Counter[str] = field(default_factory=Counter)
    kept: Counter[str] = field(default_factory=Counter)
    rejections: Counter[str] = field(default_factory=Counter)
    difficulty: Counter[str] = field(default_factory=Counter)
    planted_types: Counter[str] = field(default_factory=Counter)
    impossible: Counter[str] = field(default_factory=Counter)
    stats: Counter[str] = field(default_factory=Counter)
    target: Counter[str] = field(default_factory=Counter)
    scene_slot: Counter[str] = field(default_factory=Counter)


def generate_scene(
    base: dict[str, Any], backend: FeasibilityBackend, catalog: Catalog, cfg: dict[str, Any], y: Yield
) -> list[dict[str, Any]]:
    """Tasks for one base scene, `tasks_per_scene` slots, in slot order."""
    share = float(cfg["impossible_share"])
    tasks: list[dict[str, Any]] = []
    goals_seen: list[str] = []
    s_base = Scene.from_dict(base)
    sc_slot = family_slot(*parse_scene_id(base["scene_id"]), cfg)
    y.scene_slot[f"scenes:{sc_slot}"] += 1
    for slot in range(int(cfg["tasks_per_scene"])):
        slot_rng = random.Random(derive_seed("slot", base["seed"], slot))
        want = "impossible" if slot_rng.random() < share else "feasible"
        target = DIFFICULTIES[slot_rng.randrange(len(DIFFICULTIES))]
        fam0 = slot_rng.randrange(len(FAMILIES))
        order = [FAMILIES[(fam0 + j) % len(FAMILIES)] for j in range(len(FAMILIES))]
        pref = next((f for f in FAMILIES if FAMILY_CODE[f] == sc_slot), None)
        if pref is not None and slot % 2 == 0:
            order = [pref] + [f for f in order if f != pref]
        fams = [f for f in order if family_available(s_base, f)]  # content check only (no verifier call)
        for f in order:
            if f not in fams:
                y.rejections[f"family_unavailable:{FAMILY_CODE[f]}"] += 1
        if want == "feasible":
            y.target[f"slots:{target}"] += 1
        cap = D2_MAX_ATTEMPTS if (want == "feasible" and target == "d2") else MAX_ATTEMPTS
        fallback: dict[str, Any] | None = None
        slot_kind = target if want == "feasible" else "impossible"
        y.stats[f"slots:{slot_kind}"] += 1
        _SLOT_USE[0] = Counter() if _GEN_CAP[0] else None
        try:
            fallback = _run_slot(
                base, backend, catalog, cfg, y, slot, want, target, fams, cap, share, tasks, goals_seen
            )
        except BackendTimeout:
            y.rejections["backend_timeout"] += 1
            y.stats["backend_timeout_slots"] += 1
            fallback = None
        except SlotCap as c:
            y.rejections[f"slot_cap:{c.kind}"] += 1
            y.stats[f"slot_cap:{c.kind}:{slot_kind}"] += 1
            fallback = None
        finally:
            _SLOT_USE[0] = None
        if want == "feasible" and fallback is not None:
            _keep(fallback, target, sc_slot, tasks, goals_seen, y)
        elif want == "feasible":
            y.target[f"empty:{target}"] += 1
    return tasks


def _run_slot(
    base: dict[str, Any],
    backend: FeasibilityBackend,
    catalog: Catalog,
    cfg: dict[str, Any],
    y: Yield,
    slot: int,
    want: str,
    target: str,
    fams: list[str],
    cap: int,
    share: float,
    tasks: list[dict[str, Any]],
    goals_seen: list[str],
) -> dict[str, Any] | None:
    """The attempts of one slot (generate_scene): an impossible slot appends its certified task to `tasks` and returns
    None; a feasible slot returns the task to keep (or None).
    """
    fallback: dict[str, Any] | None = None
    attempt, n_tried = 0, 0
    while fams and n_tried < cap and attempt < 400:
        family = fams[n_tried % len(fams)]
        ts = task_seed_for(base["seed"], family, slot, attempt)
        attempt += 1
        if task_kind(ts, share) != want or (want == "feasible" and target_for_seed(ts) != target):
            continue
        fc = FAMILY_CODE[family]
        n_tried += 1
        if want == "impossible":
            y.impossible["attempts"] += 1
            y.impossible[f"attempts:{fc}"] += 1
            rec = build_impossible(base, family, ts, backend, catalog, y, goals_seen)
            if rec is None:
                continue
            goals_seen.append(json.dumps(rec["goal"], sort_keys=True))
            tasks.append(rec)
            y.impossible[f"kept:{rec['refusal_reason']}"] += 1
            y.impossible[f"kept:{rec['construction']['type']}"] += 1
            y.impossible[f"kept:{fc}"] += 1
            y.scene_slot[f"{_scene_slot(base, cfg)}|infeasible"] += 1
            break
        st: Counter[str] = Counter()
        u0 = GEN_STATS["verdicts_unresolved"]
        try:
            rec = build_feasible(base, family, ts, backend, catalog, cfg, stats=st)
        except Reject as r:
            y.rejections[r.cause] += 1
            y.attempts[f"{fc}|L{st.get('_L', 'na')}"] += 1
            continue
        finally:
            y.stats["verify_calls"] += st["verify_calls"]
            y.stats["heuristic_static_checks"] += st["heuristic_static_checks"]
            y.stats["feasible_attempts"] += 1
            y.stats["feasible_attempts_with_unresolved"] += GEN_STATS["verdicts_unresolved"] > u0
        L = rec["planted"]["scramble_length"]
        y.attempts[f"{fc}|L{L}"] += 1
        key = json.dumps(rec["goal"], sort_keys=True)
        if key in goals_seen:
            y.rejections["duplicate_goal"] += 1
            continue
        if target == "d2" and rec["planted"]["intended_difficulty"] != "d2":
            y.target["d2_retry"] += 1
            if fallback is None:
                fallback = rec
            continue
        fallback = rec
        break
    return fallback


def _scene_slot(base: dict[str, Any], cfg: dict[str, Any]) -> str:
    return family_slot(*parse_scene_id(base["scene_id"]), cfg)


def _keep(rec: dict[str, Any], target: str, sc_slot: str, tasks: list, goals_seen: list[str], y: Yield) -> None:
    fc = FAMILY_CODE[rec["family"]]
    L = rec["planted"]["scramble_length"]
    lvl = rec["planted"]["intended_difficulty"]
    goals_seen.append(json.dumps(rec["goal"], sort_keys=True))
    tasks.append(rec)
    y.kept[f"{fc}|L{L}"] += 1
    y.difficulty[f"{fc}|{lvl}"] += 1
    y.difficulty[f"{fc}|target_{target}"] += 1
    y.target[f"{target}->{lvl}"] += 1
    y.scene_slot[f"{sc_slot}|{fc}"] += 1
    for d in rec["planted"]["dependencies"]:
        y.planted_types[d["type"]] += 1
    for t in rec["planted"]["lost"]:
        y.planted_types[f"lost:{t}"] += 1


def merge_yield(a: Yield, b: Yield) -> None:
    for name in (
        "attempts",
        "kept",
        "rejections",
        "difficulty",
        "planted_types",
        "impossible",
        "stats",
        "target",
        "scene_slot",
    ):
        getattr(a, name).update(getattr(b, name))


# Worker processes (spawn) hold their own backend; results are merged in job order, so the output does not depend on
# the number of workers.
_WORKER: dict[str, Any] = {}


def _worker_init(backend_name: str, recheck_s: float | None = None, slot_cap: bool = False) -> None:
    set_generation_recheck(recheck_s)
    set_generation_cap(slot_cap)
    catalog = default_catalog()
    _WORKER.update(catalog=catalog, backend=make_backend(backend_name, catalog), cfg=load_datagen_config())


def _call(job: tuple[Callable[..., Any], Any]) -> Any:
    fn, arg = job
    return fn(arg, _WORKER["backend"], _WORKER["catalog"], _WORKER["cfg"])


def parallel_map(fn: Callable[..., Any], args: Sequence[Any], backend_name: str, workers: int) -> list[Any]:
    """[fn(arg, backend, catalog, cfg) for arg in args], in order, over `workers` spawned processes (1 = inline)."""
    if workers <= 1 or len(args) <= 1:
        catalog = default_catalog()
        backend = make_backend(backend_name, catalog)
        cfg = load_datagen_config()
        return [fn(a, backend, catalog, cfg) for a in args]
    import multiprocessing as mp

    init = (backend_name, generation_recheck(), generation_cap())
    with mp.get_context("spawn").Pool(min(workers, len(args)), _worker_init, init) as pool:
        return pool.map(_call, [(fn, a) for a in args], chunksize=1)


def scene_job(
    arg: tuple[str, int], backend: FeasibilityBackend, catalog: Catalog, cfg: dict[str, Any]
) -> tuple[list[dict[str, Any]], Yield]:
    split, index = arg
    y = Yield()
    return generate_scene(sample_scene(split, index, cfg, catalog), backend, catalog, cfg, y), y


def yield_report(
    y: Yield, split: str, n_scenes: int, start: int, backend_version: str, wall: float, cfg: dict[str, Any]
) -> dict[str, Any]:
    lengths = [int(x) for x in cfg["scramble_lengths"]]
    table: dict[str, dict[str, Any]] = {}
    for fam in FAMILIES:
        fc = FAMILY_CODE[fam]
        row: dict[str, Any] = {}
        for L in [*lengths, "na"]:
            a, k = y.attempts[f"{fc}|L{L}"], y.kept[f"{fc}|L{L}"]
            if a or L != "na":
                row[f"L{L}"] = {"attempts": a, "kept": k, "yield": round(k / a, 4) if a else None}
        a_tot = sum(y.attempts[f"{fc}|L{L}"] for L in [*lengths, "na"])
        k_tot = sum(y.kept[f"{fc}|L{L}"] for L in lengths)
        row["total"] = {"attempts": a_tot, "kept": k_tot, "yield": round(k_tot / a_tot, 4) if a_tot else None}
        row["intended_difficulty"] = {d: y.difficulty[f"{fc}|{d}"] for d in PLANTED_LEVELS}
        row["target_difficulty"] = {d: y.difficulty[f"{fc}|target_{d}"] for d in DIFFICULTIES}
        table[fam] = row
    n_feas = sum(y.kept.values())
    n_imp = sum(y.impossible[f"kept:{r}"] for r in ("out_of_reach", "no_space"))
    a_imp = y.impossible["attempts"]
    return {
        "generator_version": REVERSE_VERSION,
        "backend": backend_version,
        **({"note": STUB_NOTE} if backend_version.startswith("stub-") else {}),
        "split": split,
        "start": start,
        "n_scenes": n_scenes,
        "datagen_seed": int(cfg["seed"]),
        "feasible_tasks": n_feas,
        "infeasible_tasks": n_imp,
        "yield_per_family_and_scramble_length": table,
        "planted_dependency_types": dict(sorted(y.planted_types.items())),
        "difficulty_quota": {
            "note": "per-slot target difficulty (d0/d1/d2 uniform from the slot seed); target -> planted level "
            "(d2 = an interacting pair, d1+ = independent pairs). Labels are measured, not taken from targets.",
            "d2_max_attempts": D2_MAX_ATTEMPTS,
            "max_attempts": MAX_ATTEMPTS,
            "target_slots": {d: y.target[f"slots:{d}"] for d in DIFFICULTIES},
            "target_to_planted": {t: {lvl: y.target[f"{t}->{lvl}"] for lvl in PLANTED_LEVELS} for t in DIFFICULTIES},
            "empty_slots": {d: y.target[f"empty:{d}"] for d in DIFFICULTIES},
            "d2_retries": y.target["d2_retry"],
            "planted_level_totals": {lvl: sum(y.target[f"{t}->{lvl}"] for t in DIFFICULTIES) for lvl in PLANTED_LEVELS},
        },
        "by_scene_family_slot": {
            slot: {
                "scenes": y.scene_slot[f"scenes:{slot}"],
                **{FAMILY_CODE[f]: y.scene_slot[f"{slot}|{FAMILY_CODE[f]}"] for f in FAMILIES},
                "infeasible": y.scene_slot[f"{slot}|infeasible"],
            }
            for slot in ("F2", "F3", "any")
        },
        "impossible": {
            "status": "certified by ptw.gen.certificates; uncertified candidates are excluded",
            "target_share": float(cfg["impossible_share"]),
            "slot_attempts": a_imp,
            "certified": n_imp,
            "attempt_yield": round(n_imp / a_imp, 4) if a_imp else None,
            "out_of_reach": y.impossible["kept:out_of_reach"],
            "no_space": y.impossible["kept:no_space"],
            "reach_share_of_impossible": round(y.impossible["kept:out_of_reach"] / n_imp, 4) if n_imp else None,
            "candidates_tried": {r: y.impossible[f"candidates:{r}"] for r in ("out_of_reach", "no_space")},
            "certified_reason_differs_from_intended": y.impossible["certified_reason_differs"],
            "by_construction": {
                k.split(":", 1)[1]: v
                for k, v in sorted(y.impossible.items())
                if k.startswith("kept:") and k.split(":", 1)[1] not in ("out_of_reach", "no_space", "F1", "F2", "F3")
            },
            "by_family": {FAMILY_CODE[f]: y.impossible[f"kept:{FAMILY_CODE[f]}"] for f in FAMILIES},
            "share_of_tasks": round(n_imp / (n_imp + n_feas), 4) if n_imp + n_feas else None,
            "below_10pct_flag": bool(n_imp + n_feas) and n_imp / (n_imp + n_feas) < 0.10,
        },
        "rejections": dict(sorted(y.rejections.items())),
        "verify_calls": y.stats["verify_calls"],
        "heuristic_static_checks": y.stats["heuristic_static_checks"],
        "heuristic_static_checks_note": "direct backend.static_check calls by search heuristics (Ctx.pickable, "
        "_fail_score) in feasible construction; not verdicts, but load on the backend",
        "wall_time_s": round(wall, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ptw.gen.reverse", description="reverse construction of feasible tasks")
    ap.add_argument("--backend", choices=("stub", "moveit"), required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--n-scenes", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", required=True, help="directory for tasks.jsonl and yield.json")
    ap.add_argument("--report", default=None, help="yield report (default <out>/report.json)")
    ap.add_argument("--workers", type=int, default=1, help="worker processes (output does not depend on it)")
    ap.add_argument(
        "--socket",
        default=None,
        help=f"verifier pool socket for --backend moveit (default ${SOCKET_ENV} or {DEFAULT_SOCKET})",
    )
    a = ap.parse_args(argv)
    if a.socket:
        os.environ[SOCKET_ENV] = a.socket

    cfg = load_datagen_config()
    catalog = default_catalog()
    try:
        backend = make_backend(a.backend, catalog)
    except BackendUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    y = Yield()
    t0 = time.perf_counter()
    tasks: list[dict[str, Any]] = []
    jobs = [(a.split, i) for i in range(a.start, a.start + a.n_scenes)]
    for t, yy in parallel_map(scene_job, jobs, a.backend, a.workers):
        tasks += t
        merge_yield(y, yy)
    wall = time.perf_counter() - t0
    with open(out / "tasks.jsonl", "w", encoding="utf-8") as f:
        for rec in tasks:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    rep = yield_report(y, a.split, a.n_scenes, a.start, backend.version(), wall, cfg)
    text = json.dumps(rep, indent=2) + "\n"
    (out / "yield.json").write_text(text, encoding="utf-8")
    rep_path = Path(a.report or Path(a.out) / "report.json")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(text, encoding="utf-8")
    n_inf = sum(t["label"] == "infeasible" for t in tasks)
    print(
        f"{len(tasks) - n_inf} feasible + {n_inf} infeasible (certified) tasks from {a.n_scenes} {a.split} scenes in "
        f"{wall:.1f} s -> {out}; yield log {rep_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
