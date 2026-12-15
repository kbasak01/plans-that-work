"""Scene state, object geometry and the scene signature.

User frame: x to the user's right, y away from the user, z up, meters, yaw in degrees. `pose.z` is the bottom of the
object.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.geometry import box as sbox

TABLE = "table"
FIXTURE_CATEGORIES = {"tray", "laptop"}


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    pose: Pose
    size: str = "default"
    color: str | None = None
    support: str = TABLE

    @property
    def is_fixture(self) -> bool:
        return self.category in FIXTURE_CATEGORIES


class Scene:
    """Immutable-by-convention scene."""

    def __init__(self, items: Iterable[Item], scene_id: str = "") -> None:
        self.scene_id = scene_id
        self._items: dict[str, Item] = {}
        for it in items:
            if it.id in self._items:
                raise ValueError(f"duplicate id {it.id}")
            self._items[it.id] = it

    # --- access -------------------------------------------------------------------------------
    def __getitem__(self, item_id: str) -> Item:
        return self._items[item_id]

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._items

    def ids(self) -> list[str]:
        return sorted(self._items)

    def items(self) -> list[Item]:
        return [self._items[i] for i in self.ids()]

    def children(self, item_id: str) -> list[str]:
        """Ids resting directly on or inside `item_id`, sorted."""
        return sorted(i for i, it in self._items.items() if it.support == item_id)

    def above(self, item_id: str) -> list[str]:
        """All ids transitively supported by `item_id`, sorted."""
        out: set[str] = set()
        stack = self.children(item_id)
        while stack:
            cur = stack.pop()
            if cur not in out:
                out.add(cur)
                stack.extend(self.children(cur))
        return sorted(out)

    def with_item(self, item: Item) -> Scene:
        items = dict(self._items)
        items[item.id] = item
        return Scene(items.values(), self.scene_id)

    def moved(self, item_id: str, pose: Pose, support: str) -> Scene:
        return self.with_item(replace(self._items[item_id], pose=pose, support=support))

    # --- identity -----------------------------------------------------------------------------
    def signature(self, quantum: float = 1e-4) -> str:
        """Order-independent hash of the physical state (ids, categories, sizes, rounded poses, supports)."""

        def q(v: float) -> int:
            return int(round(v / quantum))

        rows = [
            [
                it.id,
                it.category,
                it.size,
                q(it.pose.x),
                q(it.pose.y),
                q(it.pose.z),
                round(it.pose.yaw, 3) % 360,
                it.support,
            ]
            for it in self.items()
        ]
        return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()[:16]

    # --- io -----------------------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Scene:
        items = []
        for raw in list(d.get("objects", [])) + list(d.get("fixtures", [])):
            p = raw["pose"]
            items.append(
                Item(
                    id=raw["id"],
                    category=raw["category"],
                    pose=Pose(float(p["x"]), float(p["y"]), float(p.get("z", 0.0)), float(p.get("yaw", 0.0))),
                    size=raw.get("size", "default"),
                    color=raw.get("color"),
                    support=raw.get("support", TABLE),
                )
            )
        return cls(items, d.get("scene_id", ""))

    def to_dict(self, split: str | None = None, seed: int | None = None) -> dict[str, Any]:
        """Scene JSON, key order included: scene_id, [split], [seed], objects, fixtures."""
        objs, fix = [], []
        for it in self.items():
            pose = {"x": it.pose.x, "y": it.pose.y, "z": it.pose.z, "yaw": it.pose.yaw}
            if it.is_fixture:
                if it.size != "default" or it.support != TABLE:
                    raise ValueError(f"fixture {it.id} must have the default size and rest on the table")
                fix.append({"id": it.id, "category": it.category, "pose": pose})
            else:
                objs.append(
                    {
                        "id": it.id,
                        "category": it.category,
                        "color": it.color,
                        "size": it.size,
                        "pose": pose,
                        "support": it.support,
                    }
                )
        out: dict[str, Any] = {"scene_id": self.scene_id}
        if split is not None:
            out["split"] = split
        if seed is not None:
            out["seed"] = seed
        out["objects"] = objs
        out["fixtures"] = fix
        return out


class Catalog:
    """Object geometry from configs/objects.yaml."""

    def __init__(self, objects_cfg: dict[str, Any], verifier_cfg: dict[str, Any]) -> None:
        self.cfg = objects_cfg
        self.vcfg = verifier_cfg
        self.table_z = float(verifier_cfg["table"]["z"])

    def spec(self, item: Item) -> dict[str, Any]:
        cat = self.cfg["categories"][item.category]
        sizes = cat["sizes"]
        if item.size not in sizes:
            raise KeyError(f"{item.category} has no size {item.size!r}")
        return sizes[item.size]

    def shape(self, item: Item) -> str:
        return self.cfg["categories"][item.category]["shape"]

    def movable(self, item: Item) -> bool:
        return bool(self.cfg["categories"][item.category]["movable"])

    def mass(self, item: Item) -> float:
        return float(self.spec(item)["mass"])

    def height(self, item: Item) -> float:
        s, shape = self.spec(item), self.shape(item)
        if shape == "box":
            return float(s["size"][2])
        if shape == "cylinder":
            return float(s["height"])
        if shape == "tray":
            return float(s["outer"][2])
        raise ValueError(shape)

    def top_z(self, item: Item) -> float:
        return item.pose.z + self.height(item)

    def floor_z(self, item: Item) -> float:
        """Height of a tray's floor surface."""
        return item.pose.z + float(self.spec(item)["floor_height"])

    def _rect(self, item: Item, sx: float, sy: float) -> Polygon:
        r = sbox(-sx / 2, -sy / 2, sx / 2, sy / 2)
        r = affinity.rotate(r, item.pose.yaw, origin=(0, 0))
        return affinity.translate(r, item.pose.x, item.pose.y)

    def footprint(self, item: Item) -> Polygon:
        s, shape = self.spec(item), self.shape(item)
        if shape == "box":
            return self._rect(item, s["size"][0], s["size"][1])
        if shape == "cylinder":
            return Point(item.pose.x, item.pose.y).buffer(float(s["radius"]), quad_segs=16)
        if shape == "tray":
            return self._rect(item, s["outer"][0], s["outer"][1])
        raise ValueError(shape)

    def tray_inner(self, item: Item) -> Polygon:
        s = self.spec(item)
        return self._rect(item, s["inner"][0], s["inner"][1])

    def top_surface(self, item: Item) -> Polygon | None:
        """Surface that can support an `on` placement; None for categories that never support one."""
        if item.category in ("block", "plate", "box", "laptop", "cup"):
            return self.footprint(item)
        if item.category == "tray":
            return self.tray_inner(item)
        return None  # bowls are curved: never an `on` support

    def region(self, name: str) -> Polygon:
        x0, x1, y0, y1 = self.vcfg["regions"][name]
        return sbox(x0, y0, x1, y1)

    def region_names(self) -> list[str]:
        return list(self.vcfg["regions"])  # config order is the canonical order
