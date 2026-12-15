"""Deterministic perturbations of a feasible task's witness plan."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ptw.core.candidates import apply_placement, placements
from ptw.core.preconditions import check_preconditions
from ptw.core.scene import TABLE, Catalog, Scene
from ptw.core.schema import MAX_ACTIONS, RELATIONS, Destination, Move, PlanParseError, parse_output
from ptw.verifier.sequential import action_dict, normalize_goal

TYPES = ("wrong_order", "missing_step", "wrong_target", "infeasible_placement")
MAX_PER_TYPE = 3
GEOMETRIC_PROBES = 8  # placements() calls per task for the geometric infeasible_placement pre-screen
EDGE_MARGIN = 0.15  # anchor this close to the table edge in the relation's direction: few or no relative cells
PRECONDITION_FAILS = ("role_forbidden", "anchor_not_on_table")


@dataclass
class Perturbation:
    type: str
    n: int
    plan: list[dict[str, Any]]
    positions: list[int | None]
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def plan_obj(self) -> dict[str, Any]:
        return {"plan": self.plan}

    def key(self, task_id: str) -> str:
        return f"{task_id}#{self.type}#{self.n}"

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "n": self.n, "plan": self.plan, "positions": self.positions, "detail": self.detail}


# --- task helpers --------------------------------------------------------------------------------------------------
def scene_of(task: dict[str, Any]) -> dict[str, Any]:
    """The scene the task starts from: the record's initial_scene, else its objects / fixtures (validate_dataset)."""
    if isinstance(task.get("initial_scene"), dict):
        return task["initial_scene"]
    return {"scene_id": task.get("scene_id"), "objects": task.get("objects", []), "fixtures": task.get("fixtures", [])}


def move_from_action(a: dict[str, Any]) -> Move:
    d = a["destination"]
    return Move(
        a["object"], Destination(d["type"], d.get("region"), d.get("relation"), d.get("anchor"), d.get("target"))
    )


def canonical_action(a: dict[str, Any]) -> dict[str, Any]:
    return action_dict(move_from_action(a))


def witness_actions(task: dict[str, Any]) -> list[dict[str, Any]]:
    plan = task.get("witness_plan")
    if isinstance(plan, dict):
        plan = plan.get("plan")
    if not plan:
        raise ValueError(f"task {task.get('task_id')}: no witness plan")
    return [canonical_action(a) for a in plan]


BASES = ("witness", "sft_target")


def base_field(task: dict[str, Any], base: str = "witness") -> str:
    """The plan field a repair perturbs."""
    if base not in BASES:
        raise ValueError(f"base {base!r} not in {BASES}")
    if base == "sft_target":
        ep = task.get("expert_plan")
        if ep.get("plan") if isinstance(ep, dict) else ep:
            return "expert_plan"
    return "witness_plan"


def base_view(task: dict[str, Any], base: str = "witness") -> dict[str, Any]:
    """The task as the perturbation code sees it: `witness_plan` replaced by the base plan."""
    field = base_field(task, base)
    if field == "witness_plan":
        return task
    out = {k: v for k, v in task.items() if k != "label_trace"}
    out["witness_plan"] = task[field]
    return out


def max_actions_of(task: dict[str, Any], catalog: Catalog) -> int:
    return int(task.get("max_actions") or catalog.vcfg.get("plan", {}).get("max_actions") or MAX_ACTIONS)


def task_rng(seed: int, task_id: str, ptype: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}|{task_id}|{ptype}".encode()).hexdigest()[:16], 16))


def goal_objects(task: dict[str, Any]) -> set[str]:
    return {str(p["args"][0]) for p in normalize_goal(task["goal"]) if p.get("args")}


def goal_positions(task: dict[str, Any], witness: Sequence[dict[str, Any]]) -> list[int]:
    """Witness indices of the goal moves: label_trace.goal_moves[].witness_index when it names the same action, else the
    last move of each goal-predicate object (first argument).
    """
    out: set[int] = set()
    for gm in (task.get("label_trace") or {}).get("goal_moves") or []:
        wi, act = gm.get("witness_index"), gm.get("action")
        try:
            if isinstance(wi, int) and 0 <= wi < len(witness) and canonical_action(act) == witness[wi]:
                out.add(wi)
        except (KeyError, TypeError):
            continue
    if out:
        return sorted(out)
    objs = goal_objects(task)
    last = {a["object"]: i for i, a in enumerate(witness) if a["object"] in objs}
    return sorted(last.values())


def dependency_info(task: dict[str, Any], n: int) -> tuple[set[tuple[int, int]], set[int]]:
    """(ordered pairs (earlier, later) that must keep their order, resolver positions) from label_trace."""
    lt = task.get("label_trace") or {}
    ok = lambda v: isinstance(v, int) and 0 <= v < n  # noqa: E731
    goal_wi = {gm.get("index"): gm.get("witness_index") for gm in lt.get("goal_moves") or []}
    pairs: set[tuple[int, int]] = set()
    resolvers: set[int] = set()
    for st in lt.get("steps") or []:
        g = goal_wi.get(st.get("goal_move_index"))
        for r in st.get("resolvers") or []:
            if ok(r):
                resolvers.add(r)
                if ok(g) and r < g:
                    pairs.add((r, g))
        for ch in st.get("chain") or []:
            b = ch.get("blocked_blocker")
            for f in ch.get("freed_by") or []:
                if ok(f):
                    resolvers.add(f)
                    if ok(b) and f < b:
                        pairs.add((f, b))
    return pairs, resolvers


def _ids(a: dict[str, Any]) -> set[str]:
    d = a["destination"]
    return {a["object"], *(v for v in (d.get("anchor"), d.get("target")) if v)}


# --- symbolic and approximate core replay ----------------------------------------------------------------------------
def symbolic_after(scene: Scene, move: Move) -> Scene:
    """Support-graph update only (poses unchanged): enough for check_preconditions, which reads supports only."""
    d = move.destination
    return scene.moved(move.object, scene[move.object].pose, d.target if d.type in ("on", "in") else TABLE)


def symbolic_first_failure(scene: Scene, catalog: Catalog, moves: Sequence[Move]) -> tuple[int, str] | None:
    cur = scene
    for i, m in enumerate(moves):
        ok, why = check_preconditions(cur, catalog, m)
        if not ok:
            return i, why
        cur = symbolic_after(cur, m)
    return None


def symbolic_states(scene: Scene, catalog: Catalog, moves: Sequence[Move]) -> list[Scene]:
    """The symbolic state before each move (len(moves) states; a failing precondition does not stop the replay)."""
    out, cur = [], scene
    for m in moves:
        out.append(cur)
        if m.object in cur and (m.destination.type not in ("on", "in") or m.destination.target in cur):
            cur = symbolic_after(cur, m)
    return out


def core_states(scene: Scene, catalog: Catalog, moves: Sequence[Move]) -> list[Scene]:
    """Approximate core state before each move: each witness move applied with its first canonical placement."""
    out, cur = [], scene
    for m in moves:
        out.append(cur)
        if not check_preconditions(cur, catalog, m)[0]:
            break
        ps = placements(cur, catalog, m)
        if not ps:
            break
        cur = apply_placement(cur, m.object, ps[0])
    return out


# --- destinations ----------------------------------------------------------------------------------------------------
def destinations(ids: Sequence[str], regions: Sequence[str], obj: str) -> list[Destination]:
    """Every destination of the plan schema for `obj`, in a fixed order (regions, relative, on, in)."""
    out = [Destination("region", region=r) for r in regions]
    others = [i for i in sorted(ids) if i != obj]
    out += [Destination("relative", relation=rel, anchor=a) for a in others for rel in RELATIONS]
    out += [Destination("on", target=t) for t in others]
    out += [Destination("in", target=t) for t in others]
    return out


def dest_dict(d: Destination) -> dict[str, Any]:
    return action_dict(Move("_", d))["destination"]


def _near_edge(scene: Scene, catalog: Catalog, d: Destination) -> bool:
    if d.type != "relative" or d.anchor not in scene:
        return False
    t = catalog.vcfg["table"]
    p = scene[d.anchor].pose
    room = {
        "left_of": p.x - float(t["x_min"]),
        "right_of": float(t["x_max"]) - p.x,
        "in_front_of": p.y - float(t["y_min"]),
        "behind": float(t["y_max"]) - p.y,
    }[str(d.relation)]
    return room < EDGE_MARGIN


# --- selection -------------------------------------------------------------------------------------------------------
Cand = tuple[int, Perturbation]


def _rank(cands: list[Cand], rng: random.Random) -> list[Perturbation]:
    keys = [rng.random() for _ in cands]  # drawn in enumeration order: deterministic
    order = sorted(range(len(cands)), key=lambda i: (-cands[i][0], keys[i]))
    return [cands[i][1] for i in order]


def _spread(ranked: list[Perturbation], group: Callable[[Perturbation], Any]) -> list[Perturbation]:
    """Keep the rank order but take one per group first (diversity), then the rest."""
    seen: set[Any] = set()
    first, rest = [], []
    for p in ranked:
        g = group(p)
        (rest if g in seen else first).append(p)
        seen.add(g)
    return first + rest


@dataclass
class _Ctx:
    task_id: str
    scene: Scene
    catalog: Catalog
    witness: list[dict[str, Any]]
    moves: list[Move]
    regions: list[str]
    max_actions: int
    goals: list[int]
    goal_objs: set[str]
    dep_pairs: set[tuple[int, int]]
    resolvers: set[int]
    sym: list[Scene]
    _core: list[Scene] | None = None

    @property
    def n(self) -> int:
        return len(self.witness)

    def core(self) -> list[Scene]:
        if self._core is None:
            self._core = core_states(self.scene, self.catalog, self.moves)
        return self._core

    def sym_fail(self, plan: Sequence[dict[str, Any]]) -> tuple[int, str] | None:
        return symbolic_first_failure(self.scene, self.catalog, [move_from_action(a) for a in plan])

    def valid(self, plan: list[dict[str, Any]]) -> bool:
        if not plan or len(plan) > self.max_actions or plan == self.witness:
            return False
        try:
            parse_output(json.dumps({"plan": plan}), self.scene.ids(), self.regions, self.max_actions)
        except PlanParseError:
            return False
        return True


def _wrong_order(c: _Ctx) -> list[Cand]:
    out: list[Cand] = []
    w = c.witness
    for i in range(c.n):
        for j in range(i + 1, c.n):
            if w[i] == w[j]:
                continue
            plan = list(w)
            plan[i], plan[j] = w[j], w[i]
            pos: list[int | None] = list(range(c.n))
            pos[i], pos[j] = j, i
            score, why = 0, ""
            if (i, j) in c.dep_pairs:
                score, why = 3, "dependency"
            fail = c.sym_fail(plan)
            if fail:
                score, why = 3, f"precondition:{fail[1]}"
            elif not score and w[i]["object"] == w[j]["object"]:
                score, why = (2, "same_goal_object") if w[i]["object"] in c.goal_objs else (1, "same_object")
            elif not score and _ids(w[i]) & _ids(w[j]):
                score, why = 1, "shared_id"
            if score:
                detail = {"swapped": [i, j], "actions": [w[i], w[j]], "rank": score, "why": why}
                out.append((score, Perturbation("wrong_order", 0, plan, pos, detail)))
    return out


def _missing_step(c: _Ctx) -> list[Cand]:
    out: list[Cand] = []
    w = c.witness
    if c.n < 2:
        return out
    last_goal = max(c.goals) if c.goals else -1
    for d in range(c.n):
        plan = w[:d] + w[d + 1 :]
        pos: list[int | None] = [p for p in range(c.n) if p != d]
        score, why = 0, ""
        if d in c.resolvers:
            score, why = 3, "dependency"
        fail = c.sym_fail(plan)
        if fail:
            score, why = 3, f"precondition:{fail[1]}"
        elif not score and d in c.goals:
            score, why = 2, "final_goal_move" if d == last_goal else "goal_move"
        elif not score and any(w[d]["object"] in _ids(w[e]) for e in range(d + 1, c.n)):
            score, why = 1, "later_reference"
        if score:
            detail = {"dropped": d, "action": w[d], "rank": score, "why": why}
            out.append((score, Perturbation("missing_step", 0, plan, pos, detail)))
    return out


def _replaced(c: _Ctx, a: int, d: Destination, ptype: str, detail: dict[str, Any]) -> Perturbation:
    plan = list(c.witness)
    plan[a] = action_dict(Move(c.witness[a]["object"], d))
    pos: list[int | None] = list(range(c.n))
    pos[a] = None
    return Perturbation(
        ptype, 0, plan, pos, {"index": a, "old": c.witness[a]["destination"], "new": dest_dict(d)} | detail
    )


def _wrong_target(c: _Ctx) -> list[Cand]:
    out: list[Cand] = []
    for g in c.goals:
        obj, old = c.witness[g]["object"], c.witness[g]["destination"]
        state = c.sym[g]
        for d in destinations(state.ids(), c.regions, obj):
            if dest_dict(d) == old or not check_preconditions(state, c.catalog, Move(obj, d))[0]:
                continue
            score = 2 if d.type == old["type"] else 1
            out.append((score, _replaced(c, g, d, "wrong_target", {"rank": score})))
    return out


def _infeasible(c: _Ctx, rng: random.Random) -> tuple[list[Perturbation], list[Perturbation]]:
    """(geometric, symbolic) pre-screened candidates, each ranked."""
    symbolic: list[Cand] = []
    probes: list[tuple[int, tuple[int, Destination]]] = []
    core = c.core()
    for a in range(c.n):
        obj, old = c.witness[a]["object"], c.witness[a]["destination"]
        state = c.sym[a]
        for d in destinations(state.ids(), c.regions, obj):
            if dest_dict(d) == old:
                continue
            ok, why = check_preconditions(state, c.catalog, Move(obj, d))
            if not ok:
                if why.startswith(PRECONDITION_FAILS):
                    symbolic.append((1, _replaced(c, a, d, "infeasible_placement", {"prescreen": why})))
                continue
            # Geometric probes (placements() costs 0.05-0.5 s): regions and the tray floor are large and rarely
            # empty, so they are not probed; a relative cell set next to a table edge and an occupied receiver are.
            if a >= len(core) or d.type == "region" or (d.type == "in" and state[str(d.target)].is_fixture):
                continue
            if d.type == "relative":
                score = 3 if _near_edge(core[a], c.catalog, d) else 0
            else:
                score = 2 if state.children(str(d.target)) else 1
            probes.append((score, (a, d)))
    pkeys = [rng.random() for _ in probes]
    geometric: list[Cand] = []
    for i in sorted(range(len(probes)), key=lambda i: (-probes[i][0], pkeys[i]))[:GEOMETRIC_PROBES]:
        a, d = probes[i][1]
        if not placements(core[a], c.catalog, Move(c.witness[a]["object"], d)):
            detail = {"prescreen": "no_candidate", "rank": probes[i][0]}
            geometric.append((probes[i][0], _replaced(c, a, d, "infeasible_placement", detail)))
    return _rank(geometric, rng), _spread(_rank(symbolic, rng), lambda p: (p.detail["prescreen"], p.detail["index"]))


def _finish(ranked: list[Perturbation], c: _Ctx, k: int) -> list[Perturbation]:
    out: list[Perturbation] = []
    seen: set[str] = set()
    for p in ranked:
        key = json.dumps(p.plan, sort_keys=True)
        if key in seen or not c.valid(p.plan):
            continue
        seen.add(key)
        p.n = len(out)
        out.append(p)
        if len(out) >= k:
            break
    return out


def perturbations(
    task: dict[str, Any],
    catalog: Catalog,
    seed: int,
    types: Sequence[str] = TYPES,
    max_per_type: int = MAX_PER_TYPE,
    base: str = "witness",
) -> list[Perturbation]:
    """Perturbed base plans (witness, or the SFT target: base_view) of one feasible task, by type in TYPES order, then n."""
    task = base_view(task, base)
    bad = [t for t in types if t not in TYPES]
    if bad:
        raise ValueError(f"unknown perturbation type(s) {bad}; expected {TYPES}")
    witness = witness_actions(task)
    moves = [move_from_action(a) for a in witness]
    scene = Scene.from_dict(scene_of(task))
    tid = str(task["task_id"])
    pairs, resolvers = dependency_info(task, len(witness))
    c = _Ctx(
        tid, scene, catalog, witness, moves, catalog.region_names(), max_actions_of(task, catalog),
        goal_positions(task, witness), goal_objects(task), pairs, resolvers, symbolic_states(scene, catalog, moves),
    )  # fmt: skip
    out: list[Perturbation] = []
    for t in TYPES:
        if t not in types:
            continue
        rng = task_rng(seed, tid, t)
        if t == "wrong_order":
            ranked = _rank(_wrong_order(c), rng)
        elif t == "missing_step":
            ranked = _rank(_missing_step(c), rng)
        elif t == "wrong_target":
            ranked = _spread(_rank(_wrong_target(c), rng), lambda p: (p.detail["index"], p.detail["new"]["type"]))
        else:
            geo, sym = _infeasible(c, rng)
            ranked = []
            for i in range(max(len(geo), len(sym))):  # geometric, symbolic, geometric, ...
                ranked += geo[i : i + 1] + sym[i : i + 1]
        out += _finish(ranked, c, max_per_type)
    return out
