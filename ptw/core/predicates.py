"""Goal predicates, the quasi-static stability rule and the goal progress score phi."""

from __future__ import annotations

from typing import Any

from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from .roles import BOWL_ORDER, can_receive
from .scene import TABLE, Catalog, Item, Scene

EPS = 1e-9
MITRE = 2  # shapely join_style for crisp inset rectangles
OVERLAP_AREA = 1e-8  # m^2: footprint overlap below this is touching, not interpenetration
OVERLAP_Z = 1e-6  # m: z-interval overlap below this is touching
OBJECT_PREDS = {"on": 2, "in": 2, "nested": 2, "left_of": 2, "right_of": 2, "behind": 2, "in_front_of": 2}


def support_chain(scene: Scene, item_id: str) -> list[str]:
    """Ids below `item_id` following `support` down to the table, nearest first (cycle-safe)."""
    out: list[str] = []
    cur = scene[item_id].support
    while cur in scene and cur not in out:
        out.append(cur)
        cur = scene[cur].support
    return out


def prisms_overlap(catalog: Catalog, a: Item, b: Item) -> bool:
    """Whether the simplified collision prisms (footprint x [z, z + height]) of `a` and `b` interpenetrate."""
    dz = min(catalog.top_z(a), catalog.top_z(b)) - max(a.pose.z, b.pose.z)
    if dz <= OVERLAP_Z:
        return False
    return catalog.footprint(a).intersection(catalog.footprint(b)).area > OVERLAP_AREA


class GoalChecker:
    def __init__(self, scene: Scene, catalog: Catalog) -> None:
        self.s = scene
        self.c = catalog
        self.t = catalog.vcfg["thresholds"]

    # --- helpers --------------------------------------------------------------------------------
    def _on_table(self, it: Item) -> bool:
        return it.support == TABLE and abs(it.pose.z - self.c.table_z) <= self.t["rest_on_surface"] + EPS

    def _bounds(self, it: Item) -> tuple[float, float, float, float]:
        return self.c.footprint(it).bounds  # minx, miny, maxx, maxy

    def contact_polygon(self, upper: Item, lower: Item) -> BaseGeometry:
        surf = self.c.top_surface(lower)
        if surf is None:
            return Point(0, 0).buffer(0)  # empty
        return self.c.footprint(upper).intersection(surf)

    # --- stability ------------------------------------------------------------------------------
    def stable_interface(self, upper_id: str, lower_id: str) -> bool:
        """COM of `upper` and everything above it projects inside the contact polygon inset by the margin."""
        upper, lower = self.s[upper_id], self.s[lower_id]
        stack = [upper_id, *self.s.above(upper_id)]
        mtot = sum(self.c.mass(self.s[i]) for i in stack)
        cx = sum(self.c.mass(self.s[i]) * self.s[i].pose.x for i in stack) / mtot
        cy = sum(self.c.mass(self.s[i]) * self.s[i].pose.y for i in stack) / mtot
        contact = self.contact_polygon(upper, lower)
        if contact.is_empty or contact.area <= EPS:
            return False
        # The contact polygon is the intersection of two convex shapes, hence convex, and for a convex polygon the
        # inset by d is exactly {p in polygon : dist(p, boundary) >= d}. The distance form is inclusive at the
        # boundary (within EPS) and does not degenerate when the inset collapses to a segment.
        com = Point(cx, cy)
        if not contact.buffer(EPS).covers(com):
            return False
        return contact.boundary.distance(com) >= self.t["stability_inset"] - EPS

    def scene_stable(self) -> bool:
        """Stability at every object-on-object interface (tray floor and table are rigid fixtures)."""
        for it in self.s.items():
            if it.support not in (TABLE,) and it.support in self.s and not self.s[it.support].is_fixture:
                if self.s[it.support].category == "bowl":
                    continue  # nesting: centered by the predicate, stability not defined by contact polygon
                if not self.stable_interface(it.id, it.support):
                    return False
        return True

    # --- predicates -----------------------------------------------------------------------------
    def on(self, a: str, b: str) -> bool:
        A, B = self.s[a], self.s[b]
        if not can_receive("on", B.category, B.size, A.category, A.size):
            return False
        if abs(A.pose.z - self.c.top_z(B)) > self.t["on_vertical"] + EPS:
            return False
        contact = self.contact_polygon(A, B)
        if contact.is_empty or contact.area <= EPS:
            return False
        return self.stable_interface(a, b)

    def in_tray(self, a: str, tray: str) -> bool:
        A, T = self.s[a], self.s[tray]
        if T.category != "tray" or not can_receive("in", "tray", T.size, A.category, A.size):
            return False
        if A.support != tray:
            return False  # stacked on something inside the tray is `on` that support, not `in` the tray
        if abs(A.pose.z - self.c.floor_z(T)) > self.t["rest_on_surface"] + EPS:
            return False
        return self.c.tray_inner(T).buffer(EPS).covers(self.c.footprint(A))

    def nested(self, small: str, large: str) -> bool:
        S, L = self.s[small], self.s[large]
        if S.category != "bowl" or L.category != "bowl":
            return False
        if BOWL_ORDER[S.size] >= BOWL_ORDER[L.size]:
            return False
        if ((S.pose.x - L.pose.x) ** 2 + (S.pose.y - L.pose.y) ** 2) ** 0.5 > self.t["nested_center"] + EPS:
            return False
        depth = self.c.cfg["categories"]["bowl"]["insertion_depth"][f"{S.size}_in_{L.size}"]
        if abs((S.pose.z - L.pose.z) - depth) > self.t["nested_depth"] + EPS:
            return False
        return self._nest_clear(S, L)

    def _support_chain(self, it: Item) -> list[str]:
        """Ids below `it` following `support` down to the table (cycle-safe)."""
        return support_chain(self.s, it.id)

    def _nest_clear(self, S: Item, L: Item) -> bool:
        """The simplified collision shapes do not interpenetrate."""
        rs, rl = float(self.c.spec(S)["radius"]), float(self.c.spec(L)["radius"])
        dist = ((S.pose.x - L.pose.x) ** 2 + (S.pose.y - L.pose.y) ** 2) ** 0.5
        if dist + rs > rl + EPS:
            return False
        exempt = [S.id, L.id, *self._support_chain(L)]
        exempt += [i for i in self.s.above(S.id) if self.s[i].category == "bowl"]
        for other in self.s.items():  # sorted by id; the result does not depend on the order
            if other.id in exempt:
                continue
            if prisms_overlap(self.c, S, other):
                return False
        return True

    def at(self, a: str, region: str) -> bool:
        A = self.s[a]
        if not self._on_table(A):
            return False
        inner = self.c.region(region).buffer(-self.t["at_margin"], join_style=MITRE)
        return inner.buffer(EPS).covers(self.c.footprint(A))

    def right_of(self, a: str, b: str) -> bool:
        A, B = self.s[a], self.s[b]
        if not (self._on_table(A) and self._on_table(B)):
            return False
        return (
            self._bounds(A)[0] >= self._bounds(B)[2] + self.t["relation_gap"] - EPS
            and abs(A.pose.y - B.pose.y) <= self.t["relation_lateral"] + EPS
        )

    def left_of(self, a: str, b: str) -> bool:
        A, B = self.s[a], self.s[b]
        if not (self._on_table(A) and self._on_table(B)):
            return False
        return (
            self._bounds(A)[2] <= self._bounds(B)[0] - self.t["relation_gap"] + EPS
            and abs(A.pose.y - B.pose.y) <= self.t["relation_lateral"] + EPS
        )

    def behind(self, a: str, b: str) -> bool:
        A, B = self.s[a], self.s[b]
        if not (self._on_table(A) and self._on_table(B)):
            return False
        return (
            self._bounds(A)[1] >= self._bounds(B)[3] + self.t["relation_gap"] - EPS
            and abs(A.pose.x - B.pose.x) <= self.t["relation_lateral"] + EPS
        )

    def in_front_of(self, a: str, b: str) -> bool:
        A, B = self.s[a], self.s[b]
        if not (self._on_table(A) and self._on_table(B)):
            return False
        return (
            self._bounds(A)[3] <= self._bounds(B)[1] - self.t["relation_gap"] + EPS
            and abs(A.pose.x - B.pose.x) <= self.t["relation_lateral"] + EPS
        )

    # --- goals ----------------------------------------------------------------------------------
    def _args_ok(self, name: str, args: list[Any]) -> bool:
        """Arity and argument kinds: `at` takes (object, region); every other predicate takes two scene ids."""
        if name == "at":
            return len(args) == 2 and args[0] in self.s and args[1] in self.c.vcfg["regions"]
        return len(args) == OBJECT_PREDS[name] and all(a in self.s for a in args)

    def holds(self, pred: dict[str, Any]) -> bool:
        name, args = pred["pred"], list(pred["args"])
        if name != "at" and name not in OBJECT_PREDS:
            raise ValueError(f"unknown predicate {name}")
        if not self._args_ok(name, args):
            return False
        if name == "on":
            return self.on(*args)
        if name == "in":
            return self.in_tray(*args)
        if name == "nested":
            return self.nested(*args)
        if name == "at":
            return self.at(*args)
        if name in ("left_of", "right_of", "behind", "in_front_of"):
            return getattr(self, name)(*args)
        raise ValueError(f"unknown predicate {name}")

    def goal_met(self, goal: list[dict[str, Any]]) -> bool:
        return all(self.holds(p) for p in goal) and self.scene_stable()

    def phi(self, goal: list[dict[str, Any]]) -> float:
        """Fraction of the goal's N predicates that hold."""
        if not goal:
            return 1.0
        return sum(self.holds(p) for p in goal) / len(goal)
