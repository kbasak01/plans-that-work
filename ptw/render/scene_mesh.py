"""Trimesh meshes of a scene for the renderer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from ptw.core.scene import Catalog, Item, Scene

SECTIONS = 48  # cylinder tessellation
VISUAL_WALL = 0.008  # m, drawn wall thickness of a bowl (the collision shape is an open cylinder)
VISUAL_FLOOR = 0.006  # m, drawn floor thickness of a bowl
TABLE_THICKNESS = 0.04
ROBOT_BASE_RADIUS = 0.08
ROBOT_BASE_HEIGHT = 0.05
ROBOT_COLUMN_RADIUS = 0.055
ROBOT_COLUMN_HEIGHT = 0.30

RGBA = tuple[float, float, float, float]

# sRGB in [0, 1]. Chosen to be far apart from each other and from the table, tray and laptop colours.
PALETTE: dict[str, RGBA] = {
    "red": (0.86, 0.08, 0.08, 1.0),
    "green": (0.08, 0.62, 0.18, 1.0),
    "blue": (0.10, 0.28, 0.92, 1.0),
    "yellow": (0.98, 0.86, 0.08, 1.0),
    "orange": (1.00, 0.48, 0.00, 1.0),
    "purple": (0.55, 0.15, 0.75, 1.0),
    "white": (0.97, 0.97, 0.97, 1.0),
    "black": (0.06, 0.06, 0.06, 1.0),
    "pink": (1.00, 0.55, 0.78, 1.0),  # heldout
    "cyan": (0.05, 0.85, 0.92, 1.0),  # heldout
}
UNKNOWN_RGBA: RGBA = (0.60, 0.60, 0.60, 1.0)  # an item without a palette colour
TABLE_RGBA: RGBA = (0.72, 0.62, 0.47, 1.0)  # light wood
TRAY_WALL_RGBA: RGBA = (0.40, 0.26, 0.14, 1.0)  # dark wood
TRAY_FLOOR_RGBA: RGBA = (0.50, 0.34, 0.20, 1.0)
LAPTOP_RGBA: RGBA = (0.58, 0.62, 0.70, 1.0)  # light blue-grey (distinct from the table, the room and black)
ROBOT_BASE_RGBA: RGBA = (0.45, 0.45, 0.48, 1.0)
ROBOT_COLUMN_RGBA: RGBA = (0.82, 0.82, 0.85, 1.0)
BOWL_FLOOR_SHADE = 0.6  # a bowl's floor is drawn darker than its wall so the opening reads from above


@dataclass(frozen=True)
class Part:
    """One coloured mesh in world coordinates."""

    owner: str
    name: str
    mesh: trimesh.Trimesh
    rgba: RGBA


def color_rgba(name: str | None) -> RGBA:
    return PALETTE.get(name or "", UNKNOWN_RGBA)


def _shade(rgba: RGBA, k: float) -> RGBA:
    return (rgba[0] * k, rgba[1] * k, rgba[2] * k, rgba[3])


def _pose_matrix(x: float, y: float, z: float, yaw_deg: float) -> np.ndarray:
    m = trimesh.transformations.rotation_matrix(np.radians(yaw_deg), [0.0, 0.0, 1.0])
    m[:3, 3] = [x, y, z]
    return m


def _placed(mesh: trimesh.Trimesh, item: Item, local_offset: tuple[float, float, float]) -> trimesh.Trimesh:
    """`mesh` (centred at the origin) moved by `local_offset` in the item frame, then to the item pose."""
    mesh = mesh.copy()
    mesh.apply_translation(local_offset)
    mesh.apply_transform(_pose_matrix(item.pose.x, item.pose.y, item.pose.z, item.pose.yaw))
    return mesh


def item_parts(item: Item, catalog: Catalog) -> list[Part]:
    s = catalog.spec(item)
    cat = item.category
    if cat in ("block", "box"):
        sx, sy, sz = (float(v) for v in s["size"])
        mesh = trimesh.creation.box(extents=(sx, sy, sz))
        return [Part(item.id, "body", _placed(mesh, item, (0, 0, sz / 2)), color_rgba(item.color))]
    if cat == "laptop":
        sx, sy, sz = (float(v) for v in s["size"])
        mesh = trimesh.creation.box(extents=(sx, sy, sz))
        return [Part(item.id, "base", _placed(mesh, item, (0, 0, sz / 2)), LAPTOP_RGBA)]
    if cat in ("cup", "plate"):
        r, h = float(s["radius"]), float(s["height"])
        mesh = trimesh.creation.cylinder(radius=r, height=h, sections=SECTIONS)
        return [Part(item.id, "body", _placed(mesh, item, (0, 0, h / 2)), color_rgba(item.color))]
    if cat == "bowl":
        r, h = float(s["radius"]), float(s["height"])
        rgba = color_rgba(item.color)
        wall = trimesh.creation.annulus(r_min=r - VISUAL_WALL, r_max=r, height=h, sections=SECTIONS)
        # floor edge embedded half-way into the wall: no coplanar faces (z-fighting would make pixels depend on the
        # draw order, which pyrender does not fix)
        floor = trimesh.creation.cylinder(radius=r - VISUAL_WALL / 2, height=VISUAL_FLOOR, sections=SECTIONS)
        return [
            Part(item.id, "floor", _placed(floor, item, (0, 0, VISUAL_FLOOR / 2)), _shade(rgba, BOWL_FLOOR_SHADE)),
            Part(item.id, "wall", _placed(wall, item, (0, 0, h / 2)), rgba),
        ]
    if cat == "tray":
        ox, oy, oz = (float(v) for v in s["outer"])
        ix, iy = (float(v) for v in s["inner"])
        fh = float(s["floor_height"])
        tx, ty = (ox - ix) / 2, (oy - iy) / 2
        floor = trimesh.creation.box(extents=(ix, iy, fh))  # between the walls: no coplanar faces with them
        wall_x = trimesh.creation.box(extents=(ox, ty, oz))  # front / back walls run along local x
        wall_y = trimesh.creation.box(extents=(tx, iy, oz))  # left / right walls between them
        return [
            Part(item.id, "floor", _placed(floor, item, (0, 0, fh / 2)), TRAY_FLOOR_RGBA),
            Part(item.id, "wall_front", _placed(wall_x, item, (0, -(oy - ty) / 2, oz / 2)), TRAY_WALL_RGBA),
            Part(item.id, "wall_back", _placed(wall_x, item, (0, (oy - ty) / 2, oz / 2)), TRAY_WALL_RGBA),
            Part(item.id, "wall_left", _placed(wall_y, item, (-(ox - tx) / 2, 0, oz / 2)), TRAY_WALL_RGBA),
            Part(item.id, "wall_right", _placed(wall_y, item, ((ox - tx) / 2, 0, oz / 2)), TRAY_WALL_RGBA),
        ]
    raise ValueError(f"no mesh for category {cat!r}")


def table_parts(catalog: Catalog) -> list[Part]:
    t = catalog.vcfg["table"]
    x0, x1, y0, y1, z = (float(t[k]) for k in ("x_min", "x_max", "y_min", "y_max", "z"))
    mesh = trimesh.creation.box(extents=(x1 - x0, y1 - y0, TABLE_THICKNESS))
    mesh.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, z - TABLE_THICKNESS / 2))
    return [Part("table", "top", mesh, TABLE_RGBA)]


def robot_parts(catalog: Catalog) -> list[Part]:
    b = catalog.vcfg["robot"]["base"]
    x, y, z = float(b["x"]), float(b["y"]), float(b["z"])
    base = trimesh.creation.cylinder(radius=ROBOT_BASE_RADIUS, height=ROBOT_BASE_HEIGHT, sections=SECTIONS)
    base.apply_translation((x, y, z + ROBOT_BASE_HEIGHT / 2))
    col = trimesh.creation.cylinder(radius=ROBOT_COLUMN_RADIUS, height=ROBOT_COLUMN_HEIGHT, sections=SECTIONS)
    col.apply_translation((x, y, z + ROBOT_BASE_HEIGHT - 0.01 + ROBOT_COLUMN_HEIGHT / 2))  # embedded: no coplanar faces
    return [Part("robot", "base", base, ROBOT_BASE_RGBA), Part("robot", "column", col, ROBOT_COLUMN_RGBA)]


def scene_parts(scene: Scene, catalog: Catalog) -> list[Part]:
    """Table, robot base, then every item in id order."""
    parts = table_parts(catalog) + robot_parts(catalog)
    for it in scene.items():
        parts.extend(item_parts(it, catalog))
    return parts
