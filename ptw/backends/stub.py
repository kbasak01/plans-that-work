"""Geometric stand-in for the MoveIt backend, for quick runs without ROS.

Reach is a radial band around the robot base and grasps are checked against 2D footprints. Its version string starts
with "stub-", so its verdicts never mix with MoveIt verdicts in a cache.
"""

from __future__ import annotations

import math

from shapely import affinity
from shapely.geometry import Point
from shapely.geometry import box as sbox
from shapely.geometry.base import BaseGeometry

from ptw.core.candidates import Grasp
from ptw.core.config import verifier_version
from ptw.core.predicates import EPS, OVERLAP_AREA, prisms_overlap, support_chain
from ptw.core.scene import TABLE, Catalog, Item, Pose, Scene

REACH_MIN = 0.25
REACH_MAX = 0.80
GRIPPER_CLEARANCE = 0.02  # obstacles must rise more than this above the object's base to touch the fingers
TOP_BAR = (0.20, 0.02)  # length along the gripper yaw, width
SIDE_WIDTH = 0.08
SIDE_REACH = 0.10  # beyond the object's radius
EDGE_WIDTH = 0.02
EDGE_HALF = 0.03  # radial half-length around the rim


def _strip(x0: float, x1: float, width: float, cx: float, cy: float, yaw_deg: float) -> BaseGeometry:
    """Rectangle spanning [x0, x1] along the yaw direction and +-width/2 across it, from (cx, cy)."""
    r = sbox(x0, -width / 2, x1, width / 2)
    r = affinity.rotate(r, yaw_deg, origin=(0.0, 0.0))
    return affinity.translate(r, cx, cy)


class StubBackend:
    """FeasibilityBackend for development."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self._version = "stub-" + verifier_version()
        base = catalog.vcfg["robot"]["base"]
        self.base = (float(base["x"]), float(base["y"]))
        t = catalog.vcfg["table"]
        self._table = sbox(float(t["x_min"]), float(t["y_min"]), float(t["x_max"]), float(t["y_max"])).buffer(EPS)
        self._scenes: dict[str, Scene] = {}
        self._pick_memo: dict[tuple[str, str, str], tuple[bool, str]] = {}

    # --- protocol ------------------------------------------------------------------------------------------------
    def load_scene(self, scene: Scene) -> str:
        sig = scene.signature()
        self._scenes[sig] = scene
        return sig

    def version(self) -> str:
        return self._version

    def static_check(
        self, signature: str, obj: str, grasp: Grasp, placement: Pose, support: str | None = None
    ) -> tuple[bool, str]:
        scene = self._scenes[signature]  # KeyError: load_scene first
        key = (signature, obj, grasp.name)
        if key not in self._pick_memo:
            self._pick_memo[key] = self._pick_side(scene, scene[obj], grasp)
        ok, code = self._pick_memo[key]
        if not ok:
            return ok, code
        if support is None:
            support = self._infer_support(scene, obj, placement)
        return self._place_side(scene, scene[obj], grasp, placement, support)

    def plan(
        self,
        signature: str,
        obj: str,
        grasp: Grasp,
        placement: Pose,
        seed: int,
        budget_s: float,
        support: str | None = None,
    ) -> str:
        ok, _ = self.static_check(signature, obj, grasp, placement, support=support)
        return "pass" if ok else "fail"

    # --- geometry ------------------------------------------------------------------------------------------------
    def reachable(self, x: float, y: float) -> bool:
        d = math.hypot(x - self.base[0], y - self.base[1])
        return REACH_MIN - EPS <= d <= REACH_MAX + EPS

    def gripper_shape(self, item: Item, grasp: Grasp, x: float, y: float, yaw: float) -> BaseGeometry:
        """Gripper footprint for `grasp` on `item` centred at (x, y) with object yaw `yaw` (degrees)."""
        gyaw = yaw + grasp.yaw
        if grasp.kind == "top":
            length, width = TOP_BAR
            return _strip(-length / 2, length / 2, width, x, y, gyaw)
        r = float(self.catalog.spec(item)["radius"])  # side and edge grasps exist only for cylinders
        if grasp.kind == "side":
            return _strip(0.0, r + SIDE_REACH, SIDE_WIDTH, x, y, gyaw)
        if grasp.kind == "edge":
            return _strip(r - EDGE_HALF, r + EDGE_HALF, EDGE_WIDTH, x, y, gyaw)
        raise ValueError(f"unknown grasp kind {grasp.kind!r}")

    def _gripper_hits(self, scene: Scene, shape: BaseGeometry, base_z: float, exempt: list[str]) -> list[str]:
        c = self.catalog
        return [
            o.id
            for o in scene.items()  # id order
            if o.id not in exempt
            and c.top_z(o) > base_z + GRIPPER_CLEARANCE + EPS
            and c.footprint(o).intersection(shape).area > OVERLAP_AREA
        ]

    def _pick_side(self, scene: Scene, item: Item, grasp: Grasp) -> tuple[bool, str]:
        p = item.pose
        if not self.reachable(p.x, p.y):
            return False, "no_ik_pick"
        shape = self.gripper_shape(item, grasp, p.x, p.y, p.yaw)
        hits = self._gripper_hits(scene, shape, p.z, [item.id, *support_chain(scene, item.id)])
        if hits:
            return False, f"grasp_collision:{hits[0]}"
        return True, "pass"

    def _place_side(self, scene: Scene, item: Item, grasp: Grasp, pl: Pose, support: str) -> tuple[bool, str]:
        c = self.catalog
        placed = Item(item.id, item.category, pl, item.size, item.color, support)
        fp = c.footprint(placed)
        if support in scene and scene[support].category == "tray":
            bound = c.tray_inner(scene[support]).buffer(EPS)
        else:
            bound = self._table
        if not bound.covers(fp):
            return False, "out_of_bounds"
        if not self.reachable(pl.x, pl.y):
            return False, "no_ik_place"
        exempt = [item.id]
        if support in scene:
            exempt += [support, *support_chain(scene, support)]
        shape = self.gripper_shape(item, grasp, pl.x, pl.y, pl.yaw)
        hits = self._gripper_hits(scene, shape, pl.z, exempt)
        hits += [o.id for o in scene.items() if o.id not in exempt and prisms_overlap(c, placed, o)]
        if hits:
            return False, f"place_collision:{min(hits)}"
        return True, "pass"

    def _infer_support(self, scene: Scene, obj: str, pl: Pose) -> str:
        """Support for a placement given without one: the table at table height, else the first item (id order) whose
        receiving surface is at the placement's z and contains its xy (tray floor, top face, bowl insertion).
        """
        c = self.catalog
        tol = float(c.vcfg["thresholds"]["on_vertical"])
        if abs(pl.z - c.table_z) <= tol:
            return TABLE
        mover = scene[obj]
        for o in scene.items():
            if o.id == obj:
                continue
            if o.category == "tray":
                z, surf = c.floor_z(o), c.tray_inner(o)
            elif o.category == "bowl" and mover.category == "bowl":
                key = f"{mover.size}_in_{o.size}"
                depths = c.cfg["categories"]["bowl"]["insertion_depth"]
                if key not in depths:
                    continue
                z, surf = o.pose.z + float(depths[key]), c.footprint(o)
            else:
                surf = c.top_surface(o)
                if surf is None:
                    continue
                z = c.top_z(o)
            if abs(pl.z - z) <= tol and surf.buffer(EPS).contains(Point(pl.x, pl.y)):
                return o.id
        return TABLE
