"""Task-level impossibility certificates.

A reach certificate shows that a goal object can never be placed where the goal needs it, for any grasp and any
candidate placement. A space certificate shows by exhaustive search over the candidate grid that the required objects
cannot all fit.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import shapely

from ptw.core.candidates import Placement, grasp_set, placements, raw_candidates, table_grid
from ptw.core.predicates import EPS, OBJECT_PREDS, OVERLAP_AREA, OVERLAP_Z, GoalChecker, prisms_overlap, support_chain
from ptw.core.roles import BOWL_ORDER, can_receive
from ptw.core.scene import TABLE, Catalog, Item, Pose, Scene
from ptw.core.schema import RELATIONS, Destination, Move
from ptw.verifier.protocol import FeasibilityBackend
from ptw.verifier.sequential import normalize_goal

__all__ = [
    "REACH_STATEMENT",
    "SINGLE_ROLL_KINDS",
    "Certificate",
    "certify",
    "reach_certificate",
    "space_certificate",
]

REACH_STATEMENT = "no IK solution under the fixed seed schedule"
SINGLE_ROLL_KINDS = ("top", "edge")
SPACE_MAX_OBJECTS = 3
PROBE_POSITIONS = 8  # probe xy positions per object (each with every table yaw)
_RELATION_SLACK = 1e-3  # arithmetic prefilter slack before the exact GoalChecker test


@dataclass(frozen=True)
class Certificate:
    """A task-level infeasibility certificate."""

    type: str
    reason: str
    detail: dict[str, Any]
    time_s: float = field(default=0.0, compare=False)

    def to_dict(self, timing: bool = False) -> dict[str, Any]:
        """`certificate {type, detail}`; `detail` carries the reason."""
        detail = dict(self.detail)
        if timing:
            detail["time_s"] = round(self.time_s, 4)
        return {"type": self.type, "detail": detail}


# --- goal validity (precondition-only impossibilities are not certificates) -----------------------------------------


def _valid_goal(scene: Scene, catalog: Catalog, preds: list[dict[str, Any]]) -> bool:
    regions = catalog.vcfg["regions"]
    for p in preds:
        name, args = p.get("pred"), list(p.get("args", []))
        if name == "at":
            if len(args) != 2 or args[0] not in scene or args[1] not in regions:
                return False
            if not catalog.movable(scene[args[0]]):
                return False
            continue
        if name not in OBJECT_PREDS or len(args) != 2:
            return False
        a, b = args
        if a not in scene or b not in scene or a == b or not catalog.movable(scene[a]):
            return False
        A, B = scene[a], scene[b]
        if name == "on" and not can_receive("on", B.category, B.size, A.category, A.size):
            return False
        if name == "in" and (B.category != "tray" or not can_receive("in", "tray", B.size, A.category, A.size)):
            return False
        if name == "nested" and not (
            A.category == "bowl" and B.category == "bowl" and BOWL_ORDER[A.size] < BOWL_ORDER[B.size]
        ):
            return False
    return True


# --- reduced scenes -------------------------------------------------------------------------------------------------


def _fixture_ids(scene: Scene, catalog: Catalog) -> list[str]:
    return [i for i in scene.ids() if not catalog.movable(scene[i])]


def _reduced(scene: Scene, catalog: Catalog, keep: Sequence[str], moved: Item | None = None) -> Scene:
    """The robot's world for a check: the fixtures plus `keep` (every other movable removed)."""
    ids = sorted({*_fixture_ids(scene, catalog), *keep})
    items = [moved if moved is not None and i == moved.id else scene[i] for i in ids]
    return Scene(items, f"{scene.scene_id}#cert")


def _lemma_premises(catalog: Catalog) -> bool:
    """The numeric premises of the reach certificate on the loaded configs; False if a key is missing or bad."""
    try:
        return _lemma_premises_raw(catalog)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def _lemma_premises_raw(catalog: Catalog) -> bool:
    t = catalog.vcfg["thresholds"]
    on_v, nest_tol = float(t["on_vertical"]), float(t["nested_depth"])
    heights = []
    for cat, spec in catalog.cfg["categories"].items():
        if spec["movable"]:
            for size in spec["sizes"]:
                heights.append(catalog.height(Item("_", cat, Pose(0.0, 0.0), size=size)))
    bowl = catalog.cfg["categories"]["bowl"]
    depth = {k: float(v) for k, v in bowl["insertion_depth"].items()}
    bowl_h = {k: float(v["height"]) for k, v in bowl["sizes"].items()}
    floors = [float(s["floor_height"]) for s in catalog.cfg["categories"]["tray"]["sizes"].values()]
    two_level = [depth[f"{a}_in_{b}"] + depth[f"{b}_in_{c}"] for a, b, c in [("small", "medium", "large")]]
    inset = float(t["stability_inset"])
    max_offset = max(math.hypot(float(dx), float(dy)) for dx, dy in catalog.vcfg["candidates"]["on_offsets"])
    return (
        inset > 1e-4  # o overlaps d's top by a disc of radius inset (area >> OVERLAP_AREA)
        and max_offset <= inset + EPS  # an `on e` support has its centre over d's footprint
        and min(heights) > on_v + 1e-6  # o cannot sit below d's top; e reaches below d's top
        and max(floors) < min(heights) - on_v  # a tray-floor support is too low for on(o, d)
        and min(depth.values()) > on_v + 1e-6  # nested in e: z_e <= top(d) - (depth - on_vertical)
        and min(bowl_h.values()) > max(depth.values()) + on_v  # ... and top(e) > top(d)
        and min(depth.values()) - nest_tol > 1e-6  # nested: o's bottom above d's bottom ...
        and max(depth.values()) + nest_tol < min(bowl_h["medium"], bowl_h["large"])  # ... and below d's top
        and min(two_level) > max(depth.values()) + nest_tol  # d below o through another bowl misses the band
    )


def _supports_action_consistent(scene: Scene, catalog: Catalog) -> bool:
    """Lemma L's premise on the INITIAL scene: every support is the table, a tray, or a movable whose centre is within the
    largest `on` offset of the supported item's centre (as an `on` or nesting action would leave it).
    """
    max_off = max(math.hypot(float(dx), float(dy)) for dx, dy in catalog.vcfg["candidates"]["on_offsets"])
    for it in scene.items():
        if it.support == TABLE:
            continue
        if it.support not in scene:
            return False
        sup = scene[it.support]
        if sup.category == "tray":
            continue
        if not catalog.movable(sup):
            return False
        if math.hypot(it.pose.x - sup.pose.x, it.pose.y - sup.pose.y) > max_off + 1e-6:
            return False
    return True


def _scene_ok(scene: Scene, catalog: Catalog) -> bool:
    """Input guard for both certificates: no interpenetration off support chains and every interface stable."""
    return _interpenetration_free(scene, catalog) and GoalChecker(scene, catalog).scene_stable()


def _interpenetration_free(scene: Scene, catalog: Catalog) -> bool:
    """no two items interpenetrate unless one is in the other's support chain."""
    items = scene.items()
    chains = {it.id: support_chain(scene, it.id) for it in items}
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            if b.id in chains[a.id] or a.id in chains[b.id]:
                continue
            if prisms_overlap(catalog, a, b):
                return False
    return True


# --- static_check codes ----------------------------------------------------------------------------------------------


def _is_pick_code(code: str) -> bool:
    return code == "no_ik_pick" or code.startswith("grasp_collision:")


IK_PICK = "no_ik_pick"
IK_PLACE = "no_ik_place"


def _count(counts: dict[str, int], code: str) -> None:
    counts[code] = counts.get(code, 0) + 1


def _sorted_counts(counts: dict[str, int]) -> dict[str, int]:
    return {k: counts[k] for k in sorted(counts)}


def _frozen(scene: Scene, catalog: Catalog, backend: FeasibilityBackend, oid: str) -> dict[str, int] | None:
    """Pick-side codes if `oid` can never be picked (every grasp returns no_ik_pick at its current pose in the reduced
    scene: fixtures + oid + its support chain), else None.
    """
    obj = scene[oid]
    if not catalog.movable(obj):
        return {"fixture": 1}
    world = _reduced(scene, catalog, [oid, *support_chain(scene, oid)])
    sig = backend.load_scene(world)
    counts: dict[str, int] = {}
    for g in grasp_set(obj, catalog):
        # The placement is the object's own pose on its own support: it rests on a surface and lies within the table,
        # so the worker's out_of_bounds pre-check passes and the code reports the pick side (or a later stage).
        ok, code = backend.static_check(sig, oid, g, obj.pose, support=obj.support)
        if ok or code != IK_PICK:
            return None
        _count(counts, code)
    return _sorted_counts(counts)


# --- place side through probes ----------------------------------------------------------------------------------------


class _Probes:
    """Probe scenes for reading the place side of `oid`: fixtures + `fixed` + oid at a probe pose."""

    def __init__(self, scene: Scene, catalog: Catalog, backend: FeasibilityBackend, oid: str, fixed: Sequence[str]):
        self.scene, self.catalog, self.backend, self.oid = scene, catalog, backend, oid
        self.fixed = list(fixed)
        self._poses: Iterator[tuple[Pose, str]] = self._generate()
        self._loaded: list[tuple[str, Scene]] = []

    def _world(self, item: Item) -> Scene:
        return _reduced(self.scene, self.catalog, [*self.fixed, self.oid], moved=item)

    def _clear(self, world: Scene) -> bool:
        it = world[self.oid]
        return not any(prisms_overlap(self.catalog, it, o) for o in world.items() if o.id != self.oid)

    def _generate(self) -> Iterator[tuple[Pose, str]]:
        sc, c, obj = self.scene, self.catalog, self.scene[self.oid]
        on_fixed = obj.support == TABLE or (obj.support in sc and not c.movable(sc[obj.support]))
        if on_fixed and not any(self.oid in support_chain(sc, f) for f in self.fixed):
            if self._clear(self._world(obj)):
                yield obj.pose, obj.support
        t, base = c.vcfg["table"], c.vcfg["robot"]["base"]
        cx, cy = float(base["x"]), (float(t["y_min"]) + float(t["y_max"])) / 2
        grid = table_grid(c)
        n_yaw = len(c.vcfg["candidates"]["table_yaws"])
        cells = sorted((round(math.hypot(x - cx, y - cy), 6), i) for i, (x, y, _) in enumerate(grid[::n_yaw]))
        bound = shapely.box(float(t["x_min"]), float(t["y_min"]), float(t["x_max"]), float(t["y_max"])).buffer(EPS)
        positions = 0
        for _, i in cells:
            if positions >= PROBE_POSITIONS:
                return
            added = False
            for x, y, yaw in grid[i * n_yaw : (i + 1) * n_yaw]:
                p = Placement.make(x, y, c.table_z, yaw, TABLE)
                item = replace(obj, pose=p.pose, support=TABLE)
                if bound.covers(c.footprint(item)) and self._clear(self._world(item)):
                    added = True
                    yield p.pose, TABLE
            positions += added

    def get(self, k: int) -> tuple[str, Scene] | None:
        while len(self._loaded) <= k:
            nxt = next(self._poses, None)
            if nxt is None:
                return None
            pose, sup = nxt
            world = self._world(replace(self.scene[self.oid], pose=pose, support=sup))
            self._loaded.append((self.backend.load_scene(world), world))
        return self._loaded[k]

    @property
    def used(self) -> int:
        return len(self._loaded)


@dataclass
class _Scan:
    status: str  # blocked (every pair fails permanently) | reachable | undetermined
    codes: dict[str, int]
    pairs: int
    probes: int
    note: str = ""


def _place_scan(
    scene: Scene,
    catalog: Catalog,
    backend: FeasibilityBackend,
    oid: str,
    cands: list[Placement],
    fixed: Sequence[str],
) -> _Scan:
    """Place side of every (grasp, candidate) pair for `oid` (grasp-major here; the verdict set is order-free)."""
    grasps = grasp_set(scene[oid], catalog)
    multi = [g.name for g in grasps if g.kind not in SINGLE_ROLL_KINDS]
    if multi:
        return _Scan("undetermined", {}, 0, 0, f"multi-roll grasp {multi[0]}: place side not separable")
    probes = _Probes(scene, catalog, backend, oid, fixed)
    codes: dict[str, int] = {}
    pairs = 0
    for g in grasps:
        pending = list(range(len(cands)))
        k = 0
        while pending:
            got = probes.get(k)
            if got is None:
                return _Scan("undetermined", codes, pairs, probes.used, f"no probe where {g.name} passes the pick")
            sig, _ = got
            rest: list[int] = []
            for n, ci in enumerate(pending):
                p = cands[ci]
                ok, code = backend.static_check(sig, oid, g, p.pose, support=p.support)
                if ok:
                    return _Scan("reachable", codes, pairs, probes.used)
                if _is_pick_code(code):
                    rest = pending[n:]
                    break
                if code != IK_PLACE:
                    return _Scan("undetermined", codes, pairs, probes.used, f"non-IK code {code}")
                _count(codes, code)
                pairs += 1
            pending = rest
            k += 1
    return _Scan("blocked", _sorted_counts(codes), pairs, probes.used)


# --- reach -----------------------------------------------------------------------------------------------------------


def _goal_cands(scene: Scene, catalog: Catalog, name: str, o: str, arg: str) -> tuple[list[Placement], list[str]]:
    """(goal-satisfying candidates for o, ids that stay fixed in the probe scenes)."""
    if name == "at":
        world = _reduced(scene, catalog, [o])
        return placements(world, catalog, Move(o, Destination("region", region=arg))), []
    if name == "in":
        world = _reduced(scene, catalog, [o])
        return placements(world, catalog, Move(o, Destination("in", target=arg))), []
    fixed = [arg, *support_chain(scene, arg)]
    world = _reduced(scene, catalog, [o, *fixed])
    dest = Destination("on", target=arg) if name == "on" else Destination("in", target=arg)
    t = catalog.vcfg["table"]
    table = shapely.box(float(t["x_min"]), float(t["y_min"]), float(t["x_max"]), float(t["y_max"])).buffer(EPS)
    raw = raw_candidates(world, catalog, Move(o, dest))
    inside = [p for p in raw if table.covers(catalog.footprint(replace(world[o], pose=p.pose, support=p.support)))]
    return inside, fixed


def _relative_cells(world: Scene, catalog: Catalog, name: str, a: str, b: str, mover: str) -> list[Placement]:
    """Table-grid cells for `mover` (in the table, no overlap with anything in `world`) where name(a, b) holds with the
    other argument at its current pose.
    """
    c = catalog
    obj = world[mover]
    other = world[b if mover == a else a]
    t = c.vcfg["thresholds"]
    gap, lat, s = float(t["relation_gap"]), float(t["relation_lateral"]), _RELATION_SLACK
    yaws = [float(y) for y in c.vcfg["candidates"]["table_yaws"]]
    local = [c.footprint(replace(obj, pose=Pose(0.0, 0.0, 0.0, yaw))).bounds for yaw in yaws]
    ob = c.footprint(other).bounds
    tb = c.vcfg["table"]
    tx0, ty0, tx1, ty1 = (float(tb[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
    obstacles = [it for it in world.items() if it.id != mover]
    out: list[Placement] = []
    for idx, (x, y, yaw) in enumerate(table_grid(c)):
        lb = local[idx % len(yaws)]
        mb = (x + lb[0], y + lb[1], x + lb[2], y + lb[3])
        if mb[0] < tx0 - EPS or mb[1] < ty0 - EPS or mb[2] > tx1 + EPS or mb[3] > ty1 + EPS:
            continue
        A, B = (mb, ob) if mover == a else (ob, mb)
        ac = (x, y) if mover == a else (other.pose.x, other.pose.y)
        bc = (other.pose.x, other.pose.y) if mover == a else (x, y)
        if name == "right_of":
            ok = A[0] >= B[2] + gap - s and abs(ac[1] - bc[1]) <= lat + s
        elif name == "left_of":
            ok = A[2] <= B[0] - gap + s and abs(ac[1] - bc[1]) <= lat + s
        elif name == "behind":
            ok = A[1] >= B[3] + gap - s and abs(ac[0] - bc[0]) <= lat + s
        else:
            ok = A[3] <= B[1] - gap + s and abs(ac[0] - bc[0]) <= lat + s
        if not ok:
            continue
        p = Placement.make(x, y, c.table_z, yaw, TABLE)
        hyp = world.moved(mover, p.pose, TABLE)
        if not GoalChecker(hyp, c).holds({"pred": name, "args": [a, b]}):
            continue
        if any(prisms_overlap(c, hyp[mover], o) for o in obstacles):
            continue
        out.append(p)
    return out


class _FrozenCache:
    def __init__(self, scene: Scene, catalog: Catalog, backend: FeasibilityBackend) -> None:
        self.scene, self.catalog, self.backend = scene, catalog, backend
        self._d: dict[str, dict[str, int] | None] = {}

    def __call__(self, oid: str) -> dict[str, int] | None:
        if oid not in self._d:
            self._d[oid] = _frozen(self.scene, self.catalog, self.backend, oid)
        return self._d[oid]


def _reach_relative(
    scene: Scene, catalog: Catalog, backend: FeasibilityBackend, name: str, a: str, b: str, frozen: _FrozenCache
) -> dict[str, Any] | None:
    fa, fb = frozen(a), frozen(b)
    if fa is not None and fb is not None:
        return {
            "case": "relative_both_unreachable",
            "statement": f"{a} and {b} cannot be picked: {REACH_STATEMENT} for every grasp at their current poses, "
            "and the relation does not hold now",
            "pick_codes": {a: fa, b: fb},
        }
    g = GoalChecker(scene, catalog)
    for fixed_id, mover, fcodes in ((a, b, fa), (b, a, fb)):
        if fcodes is None:
            continue
        if not g._on_table(scene[fixed_id]):
            return {
                "case": "relative_one_unreachable",
                "statement": f"{fixed_id} cannot be picked ({REACH_STATEMENT}) and does not rest on the table",
                "pick_codes": {fixed_id: fcodes},
            }
        fixed = [fixed_id]
        world = _reduced(scene, catalog, [mover, *fixed])
        cells = _relative_cells(world, catalog, name, a, b, mover)
        if not cells:
            return None  # vacuous: not a reach argument
        scan = _place_scan(scene, catalog, backend, mover, cells, fixed)
        if scan.status != "blocked":
            return None
        return {
            "case": "relative_one_unreachable",
            "statement": f"{fixed_id} cannot be picked and no table cell where {mover} satisfies {name} has a "
            f"reachable place for any grasp: {REACH_STATEMENT}",
            "pick_codes": {fixed_id: fcodes},
            "mover": mover,
            "placements": len(cells),
            "pairs": scan.pairs,
            "place_codes": scan.codes,
            "probes": scan.probes,
        }
    return None


def _reach_pred(
    scene: Scene, catalog: Catalog, backend: FeasibilityBackend, p: dict[str, Any], frozen: _FrozenCache
) -> dict[str, Any] | None:
    name, args = p["pred"], list(p["args"])
    if GoalChecker(scene, catalog).holds(p):
        return None
    if name in RELATIONS:
        return _reach_relative(scene, catalog, backend, name, args[0], args[1], frozen)
    o, arg = args[0], args[1]
    if name in ("on", "nested"):
        if scene[o].support == arg or not _lemma_premises(catalog) or not _supports_action_consistent(scene, catalog):
            return None  # the reach certificate does not apply
    n_grasps = len(grasp_set(scene[o], catalog))
    fo = frozen(o)
    if fo is not None:
        return {
            "case": "object_unreachable",
            "object": o,
            "statement": f"{o}: {REACH_STATEMENT} for any of its {n_grasps} grasps at its current pose "
            "(robot + fixtures only); it can never be moved",
            "grasps": n_grasps,
            "pick_codes": fo,
        }
    out: dict[str, Any] = {}
    if name in ("on", "nested"):
        fd = frozen(arg)
        if fd is None:
            return None  # the destination can be picked, so it could be brought within reach
        out = {"destination": arg, "destination_pick_codes": fd}
    cands, fixed = _goal_cands(scene, catalog, name, o, arg)
    if not cands:
        return None
    scan = _place_scan(scene, catalog, backend, o, cands, fixed)
    if scan.status != "blocked":
        return None
    case = "destination_unreachable" if out else "goal_placements_unreachable"
    return {
        "case": case,
        "object": o,
        "statement": f"{o}: {REACH_STATEMENT} at the place pose for any of the {len(cands)} goal placements x "
        f"{n_grasps} grasps (robot + fixtures only)" + (f"; {arg} cannot be picked either" if out else ""),
        **out,
        "grasps": n_grasps,
        "placements": len(cands),
        "pairs": scan.pairs,
        "place_codes": scan.codes,
        "probes": scan.probes,
    }


def reach_certificate(
    scene: Scene, goal: Sequence[dict[str, Any]] | dict[str, Any], catalog: Catalog, backend: FeasibilityBackend
) -> Certificate | None:
    """Reach certificate for the first predicate (goal order) that is certified unreachable, else None."""
    t0 = time.perf_counter()
    preds = normalize_goal(goal)
    if not preds or not _valid_goal(scene, catalog, preds) or not _scene_ok(scene, catalog):
        return None
    frozen = _FrozenCache(scene, catalog, backend)
    for p in preds:
        d = _reach_pred(scene, catalog, backend, p, frozen)
        if d is not None:
            detail = {
                "reason": "out_of_reach",
                "predicate": {"pred": p["pred"], "args": list(p["args"])},
                **d,
                "checked_against": ["robot", *_fixture_ids(scene, catalog)],
                "backend": backend.version(),
            }
            return Certificate("reach", "out_of_reach", detail, time.perf_counter() - t0)
    return None


# --- space ---------------------------------------------------------------------------------------------------------


# Inscribed-disc overlap depth that certainly means interpenetration. Every footprint contains the disc of its
# inradius r around its centre (convex, centre inside); r >= CERTAIN_MIN_R for every v1 object (small block half side;
# the shortcut is skipped otherwise). Two discs of radii >= 0.02 m overlapping by depth >= 1 mm form a lens of area
# about (4/3) * sqrt(2 * 0.001 * 0.01) * 0.001 ~ 6e-6 m^2, far above OVERLAP_AREA (1e-8), so such pairs conflict
# without an exact intersection. Pairs with centre distance >= R_a + R_b (circumradii) cannot overlap at all. Only
# pairs in between are intersected exactly with shapely, so the conflict matrix equals prisms_overlap (tested).
CERTAIN_DEPTH = 1e-3
CERTAIN_MIN_R = 0.02


@dataclass
class _Domain:
    """Footprint-distinct placements of one required object, canonical order (first occurrence kept)."""

    oid: str
    cells: int  # candidate count before merging footprint-identical cells
    pls: list[Placement]  # the kept placements
    fps: np.ndarray  # shapely polygons, one per kept placement
    cx: np.ndarray
    cy: np.ndarray
    z0: np.ndarray
    z1: np.ndarray
    R: float  # circumradius of the footprint about its centre
    r: float  # inradius about its centre

    def take(self, idx: Sequence[int]) -> _Domain:
        i = np.asarray(idx, dtype=int)
        pls = [self.pls[k] for k in i.tolist()]
        return replace(self, pls=pls, fps=self.fps[i], cx=self.cx[i], cy=self.cy[i], z0=self.z0[i], z1=self.z1[i])


def _domain(scene: Scene, catalog: Catalog, p: dict[str, Any]) -> _Domain:
    o, arg = p["args"][0], p["args"][1]
    obj = scene[o]
    dest = Destination("region", region=arg) if p["pred"] == "at" else Destination("in", target=arg)
    cands = placements(_reduced(scene, catalog, [o]), catalog, Move(o, dest))
    if GoalChecker(scene, catalog).holds(p):
        cands = [Placement(obj.pose, obj.support), *cands]  # o may stay where it is
    # Footprint at the origin per yaw (lookup tables; order always comes from `cands`). A cell's footprint is the
    # local polygon translated to the cell centre, which is how Catalog.footprint places it.
    local: dict[float, np.ndarray] = {}
    shape_key: dict[float, tuple[tuple[float, float], ...]] = {}
    for c in cands:
        if c.pose.yaw not in local:
            fp0 = catalog.footprint(replace(obj, pose=Pose(0.0, 0.0, 0.0, c.pose.yaw)))
            xy = np.asarray(fp0.exterior.coords, dtype=float)
            local[c.pose.yaw] = xy
            shape_key[c.pose.yaw] = tuple(sorted((round(x, 9), round(y, 9)) for x, y in xy[:-1]))
    seen: set[tuple[Any, ...]] = set()  # membership only
    keep: list[Placement] = []
    for c in cands:
        key = (c.pose.x, c.pose.y, c.pose.z, shape_key[c.pose.yaw])
        if key not in seen:
            seen.add(key)
            keep.append(c)
    h = catalog.height(obj)
    fp0 = catalog.footprint(replace(obj, pose=Pose(0.0, 0.0, 0.0, 0.0)))
    R = float(np.max(np.hypot(*np.asarray(fp0.exterior.coords, dtype=float).T)))
    r = float(fp0.exterior.distance(shapely.Point(0.0, 0.0)))
    if not keep:
        e = np.zeros(0)
        return _Domain(o, len(cands), [], np.array([], dtype=object), e, e, e, e, R, r)
    cx = np.array([c.pose.x for c in keep])
    cy = np.array([c.pose.y for c in keep])
    coords = np.stack([local[c.pose.yaw] for c in keep]) + np.stack([cx, cy], axis=1)[:, None, :]
    z0 = np.array([c.pose.z for c in keep])
    return _Domain(o, len(cands), keep, shapely.polygons(coords), cx, cy, z0, z0 + h, R, r)


def _conflicts(A: _Domain, B: _Domain) -> np.ndarray:
    """conflict[i, j] iff prisms_overlap(A_i, B_j): z-overlap > OVERLAP_Z and footprint overlap area > OVERLAP_AREA."""
    d = np.hypot(A.cx[:, None] - B.cx[None, :], A.cy[:, None] - B.cy[None, :])
    dz = np.minimum(A.z1[:, None], B.z1[None, :]) - np.maximum(A.z0[:, None], B.z0[None, :])
    zov = dz > OVERLAP_Z
    if min(A.r, B.r) >= CERTAIN_MIN_R:
        m = zov & (d <= A.r + B.r - CERTAIN_DEPTH)
    else:
        m = np.zeros_like(zov)
    ia, ib = np.nonzero(zov & ~m & (d < A.R + B.R))
    if len(ia):
        area = shapely.area(shapely.intersection(A.fps[ia], B.fps[ib]))
        hit = area > OVERLAP_AREA
        m[ia[hit], ib[hit]] = True
    return m


def _greedy(ds: list[_Domain]) -> bool:
    """First-fit in canonical order: a cheap way to find a fit when the domains are roomy (never proves a misfit)."""
    chosen: list[_Domain] = []
    for d in ds:
        ok = np.ones(len(d.fps), dtype=bool)
        for c in chosen:
            ok &= ~_conflicts(c, d)[0]
        nz = np.flatnonzero(ok)
        if not len(nz):
            return False
        chosen.append(d.take([int(nz[0])]))
    return True


def _fits(domains: list[_Domain]) -> tuple[bool, int]:
    """Exhaustive search: is there one placement per object with no pairwise conflict?"""
    ds = sorted(domains, key=lambda d: (len(d.fps), d.oid))  # most constrained first; ties by id
    if any(len(d.fps) == 0 for d in ds):
        return False, 0
    if len(ds) == 1:
        return True, 1
    if _greedy(ds):
        return True, len(ds)
    c01 = _conflicts(ds[0], ds[1])
    if len(ds) == 2:
        free = ~c01
        return bool(free.any()), int(free.size)
    c02, c12 = _conflicts(ds[0], ds[2]), _conflicts(ds[1], ds[2])
    nodes = 0
    for i in range(len(ds[0].fps)):
        nodes += 1
        v1, v2 = ~c01[i], ~c02[i]
        if not v1.any() or not v2.any():
            continue
        nodes += int(v1.sum())
        if ((~c12[v1]) & v2).any():
            return True, nodes
    return False, nodes


def space_certificate(
    scene: Scene, goal: Sequence[dict[str, Any]] | dict[str, Any], catalog: Catalog
) -> Certificate | None:
    """Space certificate (pure geometry) for the goal's at/in objects, 1..3 of them; else None."""
    t0 = time.perf_counter()
    preds = normalize_goal(goal)
    if not preds or not _valid_goal(scene, catalog, preds) or not _scene_ok(scene, catalog):
        return None
    per: dict[str, dict[str, Any]] = {}
    for p in preds:
        if p["pred"] in ("at", "in"):
            o = p["args"][0]
            if o in per:
                return None  # two at/in predicates on one object: a symbolic question, not attempted
            per[o] = p
    req = sorted(per)
    if not req or len(req) > SPACE_MAX_OBJECTS:
        return None
    domains = [_domain(scene, catalog, per[o]) for o in req]
    found, nodes = _fits(domains)
    if found:
        return None
    distinct = [len(d.fps) for d in domains]
    detail = {
        "reason": "no_space",
        "objects": req,
        "predicates": [{"pred": per[o]["pred"], "args": list(per[o]["args"])} for o in req],
        "cleared": [i for i in scene.ids() if catalog.movable(scene[i]) and i not in per],
        "fixtures": _fixture_ids(scene, catalog),
        "cells": [d.cells for d in domains],
        "distinct_footprints": distinct,
        "search_space": int(np.prod(distinct)) if distinct else 0,
        "nodes": nodes,
        "model": "candidates (table grid 2 cm x 4 yaws, tray grid), full footprint containment, no fixture "
        "overlap; prism interpenetration > 1e-8 m^2 is a conflict, touching allowed",
    }
    return Certificate("space", "no_space", detail, time.perf_counter() - t0)


# --- both ----------------------------------------------------------------------------------------------------------


def _unpack(task: Any) -> tuple[Scene, Any]:
    if isinstance(task, dict):
        sc = task["scene"]
        return (sc if isinstance(sc, Scene) else Scene.from_dict(sc)), task["goal"]
    scene, goal = task
    return (scene if isinstance(scene, Scene) else Scene.from_dict(scene)), goal


def certify(task: Any, catalog: Catalog, backend: FeasibilityBackend) -> Certificate | None:
    """Reach first, then space."""
    scene, goal = _unpack(task)
    return reach_certificate(scene, goal, catalog, backend) or space_certificate(scene, goal, catalog)
