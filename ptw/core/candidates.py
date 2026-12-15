"""Finite placement and grasp candidates, their canonical order, and the scene update after a move."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

from shapely.geometry import box as sbox
from shapely.geometry.base import BaseGeometry

from .predicates import EPS, MITRE, OVERLAP_AREA, OVERLAP_Z, GoalChecker, prisms_overlap, support_chain
from .scene import TABLE, Catalog, Item, Pose, Scene
from .schema import RELATIONS, Move

COORD_DP = 4  # placement x, y, z are rounded to 0.1 mm so grid coordinates are exact decimal values
YAW_DP = 6
GAP_DP = 6  # relative ordering compares edge gaps rounded to 1 um, then the grid index


# --- grasps ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grasp:
    """One grasp of the fixed per-category set."""

    name: str  # e.g. "top_yaw45", "side_yaw90", "edge_yaw180"
    kind: str  # top | side | edge
    yaw: float


def _fmt_yaw(v: float) -> str:
    f = float(v)
    return str(int(f)) if f.is_integer() else repr(f)


def grasp_set(item: Item, catalog: Catalog) -> list[Grasp]:
    """Grasps for `item`: its category's entry in `candidates.grasps`, else `default`; config order."""
    cfg = catalog.vcfg["candidates"]["grasps"]
    spec = cfg[item.category] if item.category in cfg else cfg["default"]
    kind = spec["type"]
    if kind == "side_and_top":
        groups: list[tuple[str, list[Any]]] = [("side", list(spec["side_yaws"])), ("top", list(spec["top_yaws"]))]
    elif kind in ("top", "side", "edge"):
        groups = [(kind, list(spec["yaws"]))]
    else:
        raise ValueError(f"unknown grasp type {kind!r}")
    return [Grasp(f"{k}_yaw{_fmt_yaw(y)}", k, float(y)) for k, yaws in groups for y in yaws]


# --- placements -----------------------------------------------------------------------------------------------------


def _q(v: float) -> float:
    return round(float(v), COORD_DP) + 0.0  # + 0.0 turns -0.0 into 0.0 (stable JSON and hashes)


def _norm_yaw(v: float) -> float:
    return (round(float(v) % 360.0, YAW_DP) % 360.0) + 0.0


@dataclass(frozen=True)
class Placement:
    """Where the moved object ends up: its pose (z = bottom) and the id it rests on (`table`, tray id, object id)."""

    pose: Pose
    support: str

    @classmethod
    def make(cls, x: float, y: float, z: float, yaw: float, support: str) -> Placement:
        """Canonical form: x, y, z rounded to 4 decimals, yaw normalized to [0, 360)."""
        return cls(Pose(_q(x), _q(y), _q(z), _norm_yaw(yaw)), support)


def _axis(lo: float, hi: float, step: float) -> list[float]:
    """lo, lo + step, ... up to hi inclusive; integer multiples, never accumulated floats."""
    n = math.floor((hi - lo) / step + 1e-9)
    return [_q(lo + i * step) for i in range(n + 1)]


def table_grid(catalog: Catalog) -> list[tuple[float, float, float]]:
    """Global table grid (x, y, yaw) in canonical order; a cell's global grid index is its position in this list."""
    t, c = catalog.vcfg["table"], catalog.vcfg["candidates"]
    step = float(c["table_grid_spacing"])
    xs = _axis(float(t["x_min"]), float(t["x_max"]), step)
    ys = _axis(float(t["y_min"]), float(t["y_max"]), step)
    yaws = [float(y) for y in c["table_yaws"]]
    return [(x, y, yaw) for y in reversed(ys) for x in xs for yaw in yaws]


def tray_grid(tray: Item, catalog: Catalog) -> list[tuple[float, float, float]]:
    """Tray floor grid (world x, world y, yaw), canonical order, before any filtering."""
    c = catalog.vcfg["candidates"]
    step = float(c["tray_grid_spacing"])
    ix, iy = (float(v) for v in catalog.spec(tray)["inner"])
    kx = math.floor(ix / 2 / step + 1e-9)
    ky = math.floor(iy / 2 / step + 1e-9)
    th = math.radians(tray.pose.yaw)
    cs, sn = math.cos(th), math.sin(th)
    rows: list[tuple[float, float, int, tuple[float, float, float]]] = []
    for v in range(-ky, ky + 1):
        for u in range(-kx, kx + 1):
            lx, ly = u * step, v * step
            wx = _q(tray.pose.x + cs * lx - sn * ly)
            wy = _q(tray.pose.y + sn * lx + cs * ly)
            for j, ty in enumerate(c["tray_yaws"]):
                rows.append((-wy, wx, j, (wx, wy, _norm_yaw(tray.pose.yaw + float(ty)))))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return [r[3] for r in rows]


def edge_gap(relation: str, a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Edge gap between footprint bounds (minx, miny, maxx, maxy) of the moved object `a` and the anchor `b`."""
    if relation == "right_of":
        return a[0] - b[2]
    if relation == "left_of":
        return b[0] - a[2]
    if relation == "behind":
        return a[1] - b[3]
    if relation == "in_front_of":
        return b[1] - a[3]
    raise ValueError(f"unknown relation {relation!r}")


def _is_tray_dest(scene: Scene, move: Move) -> bool:
    d = move.destination
    return d.type == "in" and scene[d.target].category == "tray"


def raw_candidates(scene: Scene, catalog: Catalog, move: Move) -> list[Placement]:
    """All candidate placements of `move` before filtering, in generation order (the table grid order for region and
    relative, offset-major for `on`, the tray grid order for trays, one placement for nesting).
    """
    d = move.destination
    c = catalog.vcfg["candidates"]
    if d.type in ("region", "relative"):
        z = catalog.table_z
        return [Placement.make(x, y, z, yaw, TABLE) for x, y, yaw in table_grid(catalog)]
    if d.type == "on":
        t = scene[d.target]
        z = catalog.top_z(t)
        return [
            Placement.make(t.pose.x + float(dx), t.pose.y + float(dy), z, t.pose.yaw + float(yaw), t.id)
            for dx, dy in c["on_offsets"]
            for yaw in c["table_yaws"]
        ]
    if d.type == "in":
        t = scene[d.target]
        if t.category == "tray":
            z = catalog.floor_z(t)
            return [Placement.make(x, y, z, yaw, t.id) for x, y, yaw in tray_grid(t, catalog)]
        if t.category == "bowl":
            obj = scene[move.object]
            depth = float(catalog.cfg["categories"]["bowl"]["insertion_depth"][f"{obj.size}_in_{t.size}"])
            return [Placement.make(t.pose.x, t.pose.y, t.pose.z + depth, t.pose.yaw, t.id)]
        raise ValueError(f"`in` target must be a tray or a bowl, got {t.category}")
    raise ValueError(f"unknown destination type {d.type!r}")


# --- reference check ------------------------------------------------------------------------------------------------


def _table_rect(catalog: Catalog) -> BaseGeometry:
    t = catalog.vcfg["table"]
    return sbox(float(t["x_min"]), float(t["y_min"]), float(t["x_max"]), float(t["y_max"]))


def _chain_stable(g: GoalChecker, start: str) -> bool:
    """Stability at every object-on-object interface from `start` down its support chain."""
    s = g.s
    for x in [start, *support_chain(s, start)]:
        sup = s[x].support
        if sup in s and not s[sup].is_fixture and s[sup].category != "bowl":
            if not g.stable_interface(x, sup):
                return False
    return True


def _destination_holds(g: GoalChecker, catalog: Catalog, move: Move) -> bool:
    d, oid = move.destination, move.object
    if d.type == "region":
        return g.at(oid, d.region)
    if d.type == "relative":
        if d.relation not in RELATIONS or not getattr(g, d.relation)(oid, d.anchor):
            return False
        a, b = catalog.footprint(g.s[oid]).bounds, catalog.footprint(g.s[d.anchor]).bounds
        return edge_gap(d.relation, a, b) <= float(g.t["relative_max_edge_gap"]) + EPS
    if d.type == "on":
        return g.on(oid, d.target) and _chain_stable(g, d.target)
    if d.type == "in":
        if g.s[d.target].category == "tray":
            return g.in_tray(oid, d.target)
        return g.nested(oid, d.target) and _chain_stable(g, d.target)
    raise ValueError(f"unknown destination type {d.type!r}")


def _collides(scene: Scene, catalog: Catalog, moved: Item) -> bool:
    """Prism overlap of `moved` with any item except itself and its support chain (support, support's support, ...)."""
    exempt = [moved.id, *support_chain(scene, moved.id)]
    return any(prisms_overlap(catalog, moved, o) for o in scene.items() if o.id not in exempt)


def placement_ok(scene: Scene, catalog: Catalog, move: Move, placement: Placement) -> bool:
    """Reference check of one candidate on the hypothetical scene (assumes the move's preconditions passed)."""
    hyp = scene.moved(move.object, placement.pose, placement.support)
    g = GoalChecker(hyp, catalog)
    if not _destination_holds(g, catalog, move):
        return False
    moved = hyp[move.object]
    if not _is_tray_dest(scene, move) and not _table_rect(catalog).buffer(EPS).covers(catalog.footprint(moved)):
        return False
    return not _collides(hyp, catalog, moved)


# --- fast paths -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Obstacle:
    z0: float
    z1: float
    bounds: tuple[float, float, float, float]
    fp: BaseGeometry


def _obstacles(scene: Scene, catalog: Catalog, obj_id: str, support: str) -> list[_Obstacle]:
    """Items a placement of `obj_id` resting on `support` can collide with, footprints built once per call: every item
    except the object itself and the support chain (support, support's support, ...).
    """
    exempt = [obj_id]
    if support in scene:
        exempt += [support, *support_chain(scene, support)]
    out = []
    for o in scene.items():
        if o.id in exempt:
            continue
        fp = catalog.footprint(o)
        out.append(_Obstacle(o.pose.z, catalog.top_z(o), fp.bounds, fp))
    return out


def _hits(
    obstacles: list[_Obstacle],
    z0: float,
    z1: float,
    bounds: tuple[float, float, float, float],
    make_fp: Callable[[], BaseGeometry],
) -> bool:
    """predicates.prisms_overlap against each obstacle, with an AABB rejection first (the footprint intersection lies
    inside the AABB intersection, so its area is <= wx * wy).
    """
    x0, y0, x1, y1 = bounds
    fp = None
    for ob in obstacles:
        if min(z1, ob.z1) - max(z0, ob.z0) <= OVERLAP_Z:
            continue
        wx = min(x1, ob.bounds[2]) - max(x0, ob.bounds[0])
        wy = min(y1, ob.bounds[3]) - max(y0, ob.bounds[1])
        if wx <= 0.0 or wy <= 0.0 or wx * wy <= OVERLAP_AREA:
            continue
        if fp is None:
            fp = make_fp()
        if fp.intersection(ob.fp).area > OVERLAP_AREA:
            return True
    return False


def _table_placements(scene: Scene, catalog: Catalog, move: Move) -> list[Placement]:
    """region / relative: the same result as filtering `raw_candidates` with `placement_ok`, computed without a
    hypothetical scene per cell.
    """
    d, obj = move.destination, scene[move.object]
    t = catalog.vcfg["thresholds"]
    yaws = [float(y) for y in catalog.vcfg["candidates"]["table_yaws"]]
    local = [catalog.footprint(replace(obj, pose=Pose(0.0, 0.0, 0.0, yaw))).bounds for yaw in yaws]
    tz = _q(catalog.table_z)
    top = tz + catalog.height(obj)  # same expression as Catalog.top_z
    tb = _table_rect(catalog).bounds

    if d.type == "region":
        inner = catalog.region(d.region).buffer(-float(t["at_margin"]), join_style=MITRE)
        if inner.is_empty:
            return []
        win = inner.bounds  # the same polygon GoalChecker.at builds
        anchor_b = (0.0, 0.0, 0.0, 0.0)
        ax = ay = 0.0
    else:
        anchor = scene[d.anchor]
        if d.relation not in RELATIONS or not GoalChecker(scene, catalog)._on_table(anchor):
            return []
        win = tb
        anchor_b = catalog.footprint(anchor).bounds
        ax, ay = anchor.pose.x, anchor.pose.y
    gap_t, lat_t, max_gap = float(t["relation_gap"]), float(t["relation_lateral"]), float(t["relative_max_edge_gap"])
    obstacles = _obstacles(scene, catalog, obj.id, TABLE)

    kept: list[tuple[float, int, Placement]] = []
    for idx, (x, y, yaw) in enumerate(table_grid(catalog)):
        lb = local[idx % len(yaws)]
        x0, y0, x1, y1 = x + lb[0], y + lb[1], x + lb[2], y + lb[3]
        # table bound (and the region window for `at`), EPS-tolerant like the predicates' buffer(EPS).covers
        if x0 < tb[0] - EPS or y0 < tb[1] - EPS or x1 > tb[2] + EPS or y1 > tb[3] + EPS:
            continue
        if x0 < win[0] - EPS or y0 < win[1] - EPS or x1 > win[2] + EPS or y1 > win[3] + EPS:
            continue
        gap = 0.0
        if d.type == "relative":
            # same expressions as GoalChecker.right_of / left_of / behind / in_front_of
            if d.relation == "right_of":
                ok = x0 >= anchor_b[2] + gap_t - EPS and abs(y - ay) <= lat_t + EPS
            elif d.relation == "left_of":
                ok = x1 <= anchor_b[0] - gap_t + EPS and abs(y - ay) <= lat_t + EPS
            elif d.relation == "behind":
                ok = y0 >= anchor_b[3] + gap_t - EPS and abs(x - ax) <= lat_t + EPS
            else:
                ok = y1 <= anchor_b[1] - gap_t + EPS and abs(x - ax) <= lat_t + EPS
            if not ok:
                continue
            gap = edge_gap(d.relation, (x0, y0, x1, y1), anchor_b)
            if gap > max_gap + EPS:
                continue

        def make_fp(x: float = x, y: float = y, yaw: float = yaw) -> BaseGeometry:
            return catalog.footprint(replace(obj, pose=Pose(x, y, tz, yaw)))

        if _hits(obstacles, tz, top, (x0, y0, x1, y1), make_fp):
            continue
        kept.append((round(gap, GAP_DP), idx, Placement.make(x, y, tz, yaw, TABLE)))

    if d.type == "relative":
        kept.sort(key=lambda r: (r[0], r[1]))
    return [r[2] for r in kept]


def _supported_placements(scene: Scene, catalog: Catalog, move: Move) -> list[Placement]:
    """on / tray / nesting: at most a few hundred candidates."""
    raw = raw_candidates(scene, catalog, move)
    if not raw:
        return []
    obj = scene[move.object]
    h = catalog.height(obj)
    obstacles = _obstacles(scene, catalog, obj.id, raw[0].support)  # one support per move for these types
    check_table = not _is_tray_dest(scene, move)
    table = _table_rect(catalog).buffer(EPS)
    out = []
    for p in raw:
        hyp = scene.moved(obj.id, p.pose, p.support)
        if not _destination_holds(GoalChecker(hyp, catalog), catalog, move):
            continue
        fp = catalog.footprint(hyp[obj.id])
        if check_table and not table.covers(fp):
            continue
        if _hits(obstacles, p.pose.z, p.pose.z + h, fp.bounds, lambda fp=fp: fp):
            continue
        out.append(p)
    return out


# --- public entry points --------------------------------------------------------------------------------------------


def placements(scene: Scene, catalog: Catalog, move: Move) -> list[Placement]:
    """Feasible placements of `move` in canonical order."""
    if move.destination.type in ("region", "relative"):
        return _table_placements(scene, catalog, move)
    return _supported_placements(scene, catalog, move)


def iter_candidate_pairs(scene: Scene, catalog: Catalog, move: Move) -> Iterator[tuple[Grasp, Placement]]:
    """(grasp, placement) pairs, placement-major and grasp-minor, yielded lazily for the verifier's filter."""
    grasps = grasp_set(scene[move.object], catalog)
    for p in placements(scene, catalog, move):
        for g in grasps:
            yield g, p


def candidate_pairs(scene: Scene, catalog: Catalog, move: Move) -> list[tuple[Grasp, Placement]]:
    return list(iter_candidate_pairs(scene, catalog, move))


def apply_placement(scene: Scene, obj_id: str, placement: Placement) -> Scene:
    """State update on pass (verifier step 6): new pose and support; the object detaches from its old support."""
    kids = scene.children(obj_id)
    if kids:
        raise ValueError(f"{obj_id} holds {','.join(kids)}: cannot be moved (preconditions should reject this)")
    return scene.moved(obj_id, placement.pose, placement.support)
