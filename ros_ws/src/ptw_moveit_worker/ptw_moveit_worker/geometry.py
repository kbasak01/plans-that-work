"""Geometry for the MoveIt worker: configs, frames, scene parsing, grasp frames and IK seeds."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PLANNING_FRAME = "panda_link0"
ARM_GROUP = "panda_arm"
HAND_LINK = "panda_hand"
HAND_LINKS = ("panda_hand", "panda_leftfinger", "panda_rightfinger")
FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
TCP_OFFSET = 0.1034  # TCP = panda_hand + 0.1034 m along hand z (this URDF has no panda_hand_tcp link)
PREGRASP_DISTANCE = 0.10  # pre-grasp: 0.10 m back along the approach direction
TOP_GRASP_DEPTH = 0.02  # top grasps: TCP at top centre minus min(0.02, h/2)
EDGE_INSET = 0.02  # plate edge grasps: rim point at r - 0.02
FINGER_OPEN = 0.04  # panda_finger_joint1 upper limit (per finger)
QUAT_QUANTUM = 1e-3
TABLE_ID = "table"
TABLE_THICKNESS = 0.02
WALLS_SUFFIX = "__walls"  # tray walls are a separate collision body, reported under the tray's id
# Bowls: objects.yaml says the collision shape is an *open* cylinder. Modelled as a floor disc plus a polygonal
# shell of BOWL_SEGMENTS wall boxes inscribed in radius r (outer corners on r, outer faces at r cos(pi / N)), so
# nothing sticks out of the nominal cylinder; see bowl_prims for how the seams stay closed after the contact shrink.
BOWL_WALL = 0.005
BOWL_FLOOR = 0.005
BOWL_SEGMENTS = 16
URDF_PATH = "/opt/ros/jazzy/share/moveit_resources_panda_description/urdf/panda.urdf"
SRDF_PATH = "/opt/ros/jazzy/share/moveit_resources_panda_moveit_config/config/panda.srdf"
JOINT_LIMITS_PATH = "/opt/ros/jazzy/share/moveit_resources_panda_moveit_config/config/joint_limits.yaml"
CHOMP_PATH = "/opt/ros/jazzy/share/moveit_resources_panda_moveit_config/config/chomp_planning.yaml"
POS_RES = 1e4  # scene poses are rounded to 1e-4 m on parse (the signature resolution)
YAW_RES = 1e3  # and yaw to 1e-3 deg, mod 360
RANK_MOVABLE, RANK_FIXTURE, RANK_TABLE = 0, 1, 2
_EPS = 1e-9

GRASP_RE = re.compile(r"^(top|side|edge)_yaw(\d+)$")


class ConfigError(RuntimeError):
    """The verifier config lacks a key the worker needs."""


class SceneOverlap(ValueError):
    """load_scene: two bodies interpenetrate by more than the contact tolerance; str() is "scene_overlap:<a>,<b>"."""


class SceneError(ValueError):
    """Malformed Scene JSON or request (reported to the client as an error, never as a verdict)."""


# --------------------------------------------------------------------------------------------------- configs


@dataclass(frozen=True)
class Configs:
    verifier: dict[str, Any]
    objects: dict[str, Any]
    verifier_bytes: bytes
    objects_bytes: bytes


REQUIRED_KEYS = (
    ("seeding", "ik_seeds"),
    ("seeding", "ik_pose_quantum"),
    ("thresholds", "contact_tolerance"),
    ("thresholds", "on_vertical"),
    ("thresholds", "rest_on_surface"),
    ("table", "z"),
)


def load_configs(config_dir: str | Path) -> Configs:
    """Load verifier.yaml and objects.yaml; raise ConfigError if a required key is missing."""
    d = Path(config_dir)
    vb = (d / "verifier.yaml").read_bytes()
    ob = (d / "objects.yaml").read_bytes()
    cfg = Configs(yaml.safe_load(vb), yaml.safe_load(ob), vb, ob)
    for section, key in REQUIRED_KEYS:
        if not isinstance(cfg.verifier.get(section), dict) or key not in cfg.verifier[section]:
            raise ConfigError(f"verifier.yaml: missing required key {section}.{key}")
    if int(cfg.verifier["seeding"]["ik_seeds"]) != len(SEED_TABLE):
        raise ConfigError(
            f"verifier.yaml: seeding.ik_seeds={cfg.verifier['seeding']['ik_seeds']} but the worker's "
            f"SEED_TABLE has {len(SEED_TABLE)} rows"
        )
    return cfg


def contact_tolerance(cfg: Configs) -> float:
    """thresholds.contact_tolerance: touching / penetration up to this depth is not a collision."""
    return float(cfg.verifier["thresholds"]["contact_tolerance"])


def package_sources(module_dir: str | Path | None = None) -> list[tuple[str, bytes]]:
    """Every .py file of the worker module (this directory), as (relative posix path, bytes), sorted by path."""
    root = Path(module_dir) if module_dir is not None else Path(__file__).resolve().parent
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    return [(p.relative_to(root).as_posix(), p.read_bytes()) for p in files]


def verifier_version(
    cfg: Configs,
    sources: list[tuple[str, bytes]],
    urdf: bytes,
    srdf: bytes,
    extra: tuple[tuple[str, bytes], ...] = (),
) -> str:
    """Content address, sha256[:12] over: verifier yaml, objects yaml, every worker .py source (sorted by path), URDF and
    SRDF bytes, then ``extra`` in order.
    """
    h = hashlib.sha256()

    def part(tag: str, data: bytes) -> None:
        h.update(f"{tag}\0{len(data)}\0".encode())
        h.update(data)

    part("verifier_yaml", cfg.verifier_bytes)
    part("objects_yaml", cfg.objects_bytes)
    for name, data in sorted(sources):
        part(f"src:{name}", data)
    part("urdf", urdf)
    part("srdf", srdf)
    for tag, data in extra:
        part(f"extra:{tag}", data)
    return h.hexdigest()[:12]


def compute_verifier_version(cfg: Configs) -> str:
    extra = (("joint_limits", Path(JOINT_LIMITS_PATH).read_bytes()), ("chomp", Path(CHOMP_PATH).read_bytes()))
    return verifier_version(cfg, package_sources(), Path(URDF_PATH).read_bytes(), Path(SRDF_PATH).read_bytes(), extra)


# --------------------------------------------------------------------------------------------------- transforms


def rotz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    t = np.eye(4)
    t[0, 0], t[0, 1], t[1, 0], t[1, 1] = c, -s, s, c
    return t


def translation(x: float, y: float, z: float) -> np.ndarray:
    t = np.eye(4)
    t[:3, 3] = (x, y, z)
    return t


def pose_matrix(x: float, y: float, z: float, yaw_deg: float) -> np.ndarray:
    """Object frame (origin at the bottom centre, yaw about +z) in the frame the pose is given in."""
    t = rotz(math.radians(yaw_deg))
    t[:3, 3] = (x, y, z)
    return t


def invert(t: np.ndarray) -> np.ndarray:
    r = t[:3, :3]
    out = np.eye(4)
    out[:3, :3] = r.T
    out[:3, 3] = -r.T @ t[:3, 3]
    return out


def base_in_user(verifier_cfg: dict[str, Any]) -> np.ndarray:
    b = verifier_cfg["robot"]["base"]
    return pose_matrix(float(b["x"]), float(b["y"]), float(b["z"]), float(b["yaw"]))


def user_to_link0(t_user: np.ndarray, verifier_cfg: dict[str, Any]) -> np.ndarray:
    """A user-frame transform expressed in panda_link0."""
    return invert(base_in_user(verifier_cfg)) @ t_user


def matrix_to_quat(r: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> unit quaternion (w, x, y, z), Shepperd's method (deterministic branch choice)."""
    m00, m01, m02 = r[0, 0], r[0, 1], r[0, 2]
    m10, m11, m12 = r[1, 0], r[1, 1], r[1, 2]
    m20, m21, m22 = r[2, 0], r[2, 1], r[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)


def quat_to_matrix(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotvec(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (axis * angle), robust near 0 and pi."""
    c = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0))
    angle = math.acos(c)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if angle < 1e-7:
        return 0.5 * v
    if math.pi - angle < 1e-6:
        b = (r + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(b)))
        axis = b[:, i] / math.sqrt(max(b[i, i], _EPS))
        return axis * angle
    return v * (angle / (2.0 * math.sin(angle)))


# --------------------------------------------------------------------------------------------------- quantisation


PoseKey = tuple[tuple[int, int, int], tuple[int, int, int, int]]


def quantise_pose(t: np.ndarray, pos_quantum: float) -> PoseKey:
    """Position rounded to ``pos_quantum`` (1 mm in v1), quaternion rounded to 1e-3 with its sign normalised (first non-
    zero of w, x, y, z positive).
    """
    p = tuple(int(round(float(v) / pos_quantum)) for v in t[:3, 3])
    q = [int(round(v / QUAT_QUANTUM)) for v in matrix_to_quat(t[:3, :3])]
    for v in q:
        if v != 0:
            if v < 0:
                q = [-u for u in q]
            break
    return (p[0], p[1], p[2]), (q[0], q[1], q[2], q[3])


def dequantise_pose(key: PoseKey, pos_quantum: float) -> np.ndarray:
    """The exact pose IK is solved for."""
    (px, py, pz), (qw, qx, qy, qz) = key
    t = np.eye(4)
    t[:3, :3] = quat_to_matrix((qw * QUAT_QUANTUM, qx * QUAT_QUANTUM, qy * QUAT_QUANTUM, qz * QUAT_QUANTUM))
    t[:3, 3] = (px * pos_quantum, py * pos_quantum, pz * pos_quantum)
    return t


def pose_key_str(key: PoseKey) -> str:
    (px, py, pz), (qw, qx, qy, qz) = key
    return f"{px},{py},{pz}|{qw},{qx},{qy},{qz}"


# --------------------------------------------------------------------------------------------------- shapes


@dataclass(frozen=True)
class Shape:
    kind: str  # box | cylinder | tray
    height: float
    open_top: bool = False  # cylinder: bowl (floor disc + wall shell) instead of a solid cylinder
    size: tuple[float, float, float] | None = None  # box
    radius: float | None = None  # cylinder
    outer: tuple[float, float, float] | None = None  # tray
    inner: tuple[float, float] | None = None  # tray
    floor_height: float = 0.0  # tray


def item_shape(objects_cfg: dict[str, Any], category: str, size: str) -> Shape:
    cats = objects_cfg["categories"]
    if category not in cats:
        raise SceneError(f"unknown category {category!r}")
    sizes = cats[category]["sizes"]
    if size not in sizes:
        raise SceneError(f"unknown size {size!r} for category {category!r}")
    spec = sizes[size]
    kind = cats[category]["shape"]
    if kind == "box":
        sx, sy, sz = (float(v) for v in spec["size"])
        return Shape("box", sz, size=(sx, sy, sz))
    if kind == "cylinder":
        # bowls: "collision shape: open cylinder" (configs/objects.yaml)
        return Shape("cylinder", float(spec["height"]), radius=float(spec["radius"]), open_top=category == "bowl")
    if kind == "tray":
        ox, oy, oh = (float(v) for v in spec["outer"])
        ix, iy = (float(v) for v in spec["inner"])
        return Shape("tray", oh, outer=(ox, oy, oh), inner=(ix, iy), floor_height=float(spec["floor_height"]))
    raise SceneError(f"unsupported shape {kind!r}")


@dataclass(frozen=True)
class Prim:
    kind: str  # box: dims (sx, sy, sz); cylinder: dims (height, radius) as in shape_msgs/SolidPrimitive
    dims: tuple[float, ...]
    offset: tuple[float, float, float]  # primitive centre in the body frame
    yaw: float = 0.0  # primitive rotation about the body z axis (radians), applied at the offset


@dataclass(frozen=True)
class Body:
    """One collision object."""

    body_id: str
    report_id: str
    rank: int
    t_user: np.ndarray = field(compare=False, repr=False)
    prims: tuple[Prim, ...] = ()
    can_support: bool = True


def bowl_prims(shape: Shape, seam_pad: float = 0.0) -> tuple[Prim, ...]:
    """Open bowl: floor disc (BOWL_FLOOR thick, full radius) + BOWL_SEGMENTS wall boxes (BOWL_WALL thick, full height)
    forming a regular N-gon inscribed in r: box i at angle a_i = 2 pi i / N, outer face at r cos(pi / N), length 2 r
    sin(pi / N) + 2 seam_pad.
    """
    assert shape.radius is not None
    r, h, n = shape.radius, shape.height, BOWL_SEGMENTS
    assert BOWL_WALL > 2 * seam_pad
    rc = r * math.cos(math.pi / n) - BOWL_WALL / 2
    length = 2 * r * math.sin(math.pi / n) + 2 * seam_pad
    prims = [Prim("cylinder", (BOWL_FLOOR, r), (0.0, 0.0, BOWL_FLOOR / 2))]
    for i in range(n):
        a = 2 * math.pi * i / n
        prims.append(Prim("box", (BOWL_WALL, length, h), (rc * math.cos(a), rc * math.sin(a), h / 2), a))
    return tuple(prims)


def shape_prims(shape: Shape, seam_pad: float = 0.0) -> tuple[Prim, ...]:
    """Primitives of a box/cylinder/bowl in the object frame (origin at the bottom centre)."""
    if shape.kind == "box":
        assert shape.size is not None
        return (Prim("box", shape.size, (0.0, 0.0, shape.height / 2)),)
    if shape.kind == "cylinder" and shape.open_top:
        return bowl_prims(shape, seam_pad)
    if shape.kind == "cylinder":
        assert shape.radius is not None
        return (Prim("cylinder", (shape.height, shape.radius), (0.0, 0.0, shape.height / 2)),)
    raise SceneError(f"no single-body primitive for {shape.kind}")


def shrink_prims(prims: tuple[Prim, ...], tol: float) -> tuple[Prim, ...]:
    """World shapes shrunk by ``tol`` on every face (box: each dim - 2 tol; cylinder: h - 2 tol, r - tol), centres
    unchanged.
    """
    out = []
    for p in prims:
        if p.kind == "box":
            dims = tuple(max(d - 2 * tol, 1e-6) for d in p.dims)
        else:
            dims = (max(p.dims[0] - 2 * tol, 1e-6), max(p.dims[1] - tol, 1e-6))
        out.append(Prim(p.kind, dims, p.offset, p.yaw))
    return tuple(out)


def tray_prims(shape: Shape) -> tuple[tuple[Prim, ...], tuple[Prim, ...]]:
    """(floor, walls): floor = outer footprint x floor_height; 4 walls, thickness (outer - inner)/2, full height."""
    assert shape.outer is not None and shape.inner is not None
    ox, oy, oh = shape.outer
    ix, iy = shape.inner
    tx, ty = (ox - ix) / 2, (oy - iy) / 2
    fh = shape.floor_height
    floor = (Prim("box", (ox, oy, fh), (0.0, 0.0, fh / 2)),)
    walls = (
        Prim("box", (ox, ty, oh), (0.0, oy / 2 - ty / 2, oh / 2)),
        Prim("box", (ox, ty, oh), (0.0, -(oy / 2 - ty / 2), oh / 2)),
        Prim("box", (tx, iy, oh), (ox / 2 - tx / 2, 0.0, oh / 2)),
        Prim("box", (tx, iy, oh), (-(ox / 2 - tx / 2), 0.0, oh / 2)),
    )
    return floor, walls


# --------------------------------------------------------------------------------------------------- scenes


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    size: str
    x: float
    y: float
    z: float
    yaw: float
    support: str
    movable: bool  # listed under "objects" (movable) vs "fixtures"
    shape: Shape

    @property
    def t_user(self) -> np.ndarray:
        return pose_matrix(self.x, self.y, self.z, self.yaw)

    def top(self) -> float:
        """Height of the surface an object can rest on (tray: floor top)."""
        if self.shape.kind == "tray":
            return self.z + self.shape.floor_height
        return self.z + self.shape.height

    def contains_xy(self, x: float, y: float, margin: float = 1e-6) -> bool:
        a = math.radians(self.yaw)
        dx, dy = x - self.x, y - self.y
        u = math.cos(a) * dx + math.sin(a) * dy
        v = -math.sin(a) * dx + math.cos(a) * dy
        if self.shape.kind == "cylinder":
            assert self.shape.radius is not None
            return math.hypot(u, v) <= self.shape.radius + margin
        sx, sy = (self.shape.size[0], self.shape.size[1]) if self.shape.size else self.shape.outer[:2]  # type: ignore[index]
        return abs(u) <= sx / 2 + margin and abs(v) <= sy / 2 + margin


@dataclass(frozen=True)
class ParsedScene:
    signature: str
    items: dict[str, Item]
    bodies: tuple[Body, ...]  # ordered: movable < fixtures < table, then alphabetical


def _num(d: dict[str, Any], k: str, where: str) -> float:
    v = d.get(k)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise SceneError(f"{where}: {k!r} must be a finite number")
    return float(v)


def _parse_item(raw: Any, movable: bool, objects_cfg: dict[str, Any]) -> Item:
    if not isinstance(raw, dict):
        raise SceneError("scene entries must be objects")
    oid, cat = raw.get("id"), raw.get("category")
    if not isinstance(oid, str) or not oid or WALLS_SUFFIX in oid or oid == TABLE_ID:
        raise SceneError(f"bad id {oid!r}")
    if not isinstance(cat, str):
        raise SceneError(f"{oid}: bad category")
    size = raw.get("size") or "default"
    if not isinstance(size, str):
        raise SceneError(f"{oid}: bad size")
    pose = raw.get("pose")
    if not isinstance(pose, dict):
        raise SceneError(f"{oid}: missing pose")
    support = raw.get("support") or ""
    if not isinstance(support, str):
        raise SceneError(f"{oid}: bad support")
    shape = item_shape(objects_cfg, cat, size)
    yaw = _num(pose, "yaw", oid) if pose.get("yaw") is not None else 0.0
    # Round to the signature resolution, so every scene with a given signature is computed on identical poses
    # (a warm worker that hits the signature LRU and a fresh one agree bit for bit).
    return Item(
        oid,
        cat,
        size,
        int(round(_num(pose, "x", oid) * POS_RES)) / POS_RES,
        int(round(_num(pose, "y", oid) * POS_RES)) / POS_RES,
        int(round(_num(pose, "z", oid) * POS_RES)) / POS_RES,
        (int(round(yaw * YAW_RES)) % int(360 * YAW_RES)) / YAW_RES,
        support,
        movable,
        shape,
    )


def signature_rows(items: list[Item]) -> list[list[Any]]:
    rows = []
    for it in sorted(items, key=lambda i: i.id):
        rows.append(
            [
                it.id,
                it.category,
                it.size,
                int(round(it.x * POS_RES)),
                int(round(it.y * POS_RES)),
                int(round(it.z * POS_RES)),
                int(round(it.yaw * YAW_RES)) % int(360 * YAW_RES),  # round(yaw, 3) mod 360, in millidegrees
                it.support,
            ]
        )
    return rows


def scene_signature(items: list[Item]) -> str:
    """sha256 over id-sorted rows (id, category, size, x/y/z to 1e-4 m, yaw to 1e-3 deg mod 360, support)[:16]."""
    blob = json.dumps(signature_rows(items), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def table_body(verifier_cfg: dict[str, Any]) -> Body:
    t = verifier_cfg["table"]
    sx, sy = float(t["x_max"]) - float(t["x_min"]), float(t["y_max"]) - float(t["y_min"])
    cx, cy = (float(t["x_max"]) + float(t["x_min"])) / 2, (float(t["y_max"]) + float(t["y_min"])) / 2
    return Body(
        TABLE_ID,
        TABLE_ID,
        RANK_TABLE,
        translation(cx, cy, float(t["z"])),
        (Prim("box", (sx, sy, TABLE_THICKNESS), (0.0, 0.0, -TABLE_THICKNESS / 2)),),
    )


def parse_scene(scene: Any, cfg: Configs) -> ParsedScene:
    if not isinstance(scene, dict):
        raise SceneError("scene must be an object")
    objs, fixtures = scene.get("objects", []), scene.get("fixtures", [])
    if not isinstance(objs, list) or not isinstance(fixtures, list):
        raise SceneError("objects/fixtures must be lists")
    items = [_parse_item(o, True, cfg.objects) for o in objs] + [_parse_item(f, False, cfg.objects) for f in fixtures]
    by_id: dict[str, Item] = {}
    for it in items:
        if it.id in by_id:
            raise SceneError(f"duplicate id {it.id!r}")
        by_id[it.id] = it
    for it in items:
        if it.support and it.support != TABLE_ID and it.support not in by_id:
            raise SceneError(f"{it.id}: unknown support {it.support!r}")
    bodies: list[Body] = []
    pad = contact_tolerance(cfg)  # world bodies are checked shrunk by this (backend.LoadedScene)
    for it in items:
        rank = RANK_MOVABLE if it.movable else RANK_FIXTURE
        if it.shape.kind == "tray":
            floor, walls = tray_prims(it.shape)
            bodies.append(Body(it.id, it.id, rank, it.t_user, floor))
            bodies.append(Body(it.id + WALLS_SUFFIX, it.id, rank, it.t_user, walls, can_support=False))
        else:
            # an open bowl is never an allowed support: held objects and the robot are checked against it in full
            prims = shape_prims(it.shape, seam_pad=pad)
            bodies.append(Body(it.id, it.id, rank, it.t_user, prims, can_support=not it.shape.open_top))
    bodies.append(table_body(cfg.verifier))
    bodies.sort(key=lambda b: (b.rank, b.report_id, b.body_id))
    parsed = ParsedScene(scene_signature(items), by_id, tuple(bodies))
    pair = first_overlap(parsed, cfg)
    if pair is not None:
        raise SceneOverlap(f"scene_overlap:{pair[0]},{pair[1]}")
    return parsed


# --------------------------------------------------------------------------------------------------- overlaps
# Bodies are vertical prisms (boxes and cylinders, rotated about z only), so the penetration depth of two primitives
# is min(vertical overlap, planar penetration of the footprints); planar: disc-disc, rectangle-rectangle (separating
# axes = the 4 edge normals, exact for rectangles) and rectangle-disc.


@dataclass(frozen=True)
class _Solid:
    owner: str  # report id
    body: str  # body id (tray floor = tray id, tray walls = <id>__walls, table)
    kind: str
    cx: float
    cy: float
    z0: float
    z1: float
    yaw: float
    a: float  # box: half x / cylinder: radius
    b: float  # box: half y


def _solids(body_id: str, owner: str, t_user: np.ndarray, prims: tuple[Prim, ...]) -> list[_Solid]:
    byaw = math.atan2(t_user[1, 0], t_user[0, 0])
    out = []
    for p in prims:
        c = t_user @ np.array([*p.offset, 1.0])
        if p.kind == "box":
            sx, sy, sz = p.dims
            out.append(
                _Solid(owner, body_id, "box", c[0], c[1], c[2] - sz / 2, c[2] + sz / 2, byaw + p.yaw, sx / 2, sy / 2)
            )
        else:
            h, r = p.dims
            out.append(_Solid(owner, body_id, "cyl", c[0], c[1], c[2] - h / 2, c[2] + h / 2, 0.0, r, r))
    return out


def _rect_axes(s: _Solid) -> list[tuple[float, float]]:
    return [(math.cos(s.yaw), math.sin(s.yaw)), (-math.sin(s.yaw), math.cos(s.yaw))]


def _rect_extent(s: _Solid, ax: tuple[float, float]) -> float:
    (ux, uy), (vx, vy) = _rect_axes(s)
    return s.a * abs(ux * ax[0] + uy * ax[1]) + s.b * abs(vx * ax[0] + vy * ax[1])


def _planar_pen(p: _Solid, q: _Solid) -> float:
    if p.kind == "cyl" and q.kind == "cyl":
        return p.a + q.a - math.hypot(p.cx - q.cx, p.cy - q.cy)
    if p.kind == "box" and q.kind == "box":
        pen = math.inf
        for ax in _rect_axes(p) + _rect_axes(q):
            d = abs((q.cx - p.cx) * ax[0] + (q.cy - p.cy) * ax[1])
            pen = min(pen, _rect_extent(p, ax) + _rect_extent(q, ax) - d)
        return pen
    box, cyl = (p, q) if p.kind == "box" else (q, p)
    (ux, uy), (vx, vy) = _rect_axes(box)
    dx, dy = cyl.cx - box.cx, cyl.cy - box.cy
    u, v = abs(dx * ux + dy * uy) - box.a, abs(dx * vx + dy * vy) - box.b
    if u > 0 or v > 0:
        return cyl.a - math.hypot(max(u, 0.0), max(v, 0.0))
    return cyl.a + min(-u, -v)


def penetration(p: _Solid, q: _Solid) -> float:
    """Penetration depth of two primitives (<= 0: apart or touching)."""
    return min(min(p.z1, q.z1) - max(p.z0, q.z0), _planar_pen(p, q))


def _exempt(a: Item | None, b_owner: str, b_body: str, scene: ParsedScene, cfg: Configs) -> bool:
    """Contacts that are not interpenetration: (1) a declared support relation in vertical contact, i.e. the item's bottom
    within thresholds.rest_on_surface of the support's surface (table top, tray floor top, the object's top; a tray's
    walls are never exempt); (2) a bowl nested in an open bowl at the insertion depth (within rest_on_surface) with the
    centres within thresholds.nested_center.
    """
    if a is None:
        return False
    th = cfg.verifier["thresholds"]
    tol = float(th["rest_on_surface"]) + _EPS
    other = scene.items.get(b_owner)
    if a.support and a.support == b_owner and b_body in (TABLE_ID, b_owner):  # tray: the floor, not the walls
        if b_owner == TABLE_ID:
            return abs(a.z - float(cfg.verifier["table"]["z"])) <= tol
        if other is not None and not other.shape.open_top:
            return abs(a.z - other.top()) <= tol
    if other is not None and other.shape.open_top and a.category == other.category:
        depth = cfg.objects["categories"][other.category].get("insertion_depth", {}).get(f"{a.size}_in_{other.size}")
        centred = math.hypot(a.x - other.x, a.y - other.y) <= float(th["nested_center"]) + _EPS
        if depth is not None and centred and abs(a.z - (other.z + float(depth))) <= tol:
            return True
    return False


def first_overlap(scene: ParsedScene, cfg: Configs) -> tuple[str, str] | None:
    """The first (id-sorted) pair of scene bodies that interpenetrate by more than thresholds.contact_tolerance, ignoring
    declared supports in vertical contact and centred nesting at insertion depth (see _exempt).
    """
    tol = contact_tolerance(cfg)
    solids: list[_Solid] = []
    for it in sorted(scene.items.values(), key=lambda i: i.id):
        if it.shape.kind == "tray":
            floor, walls = tray_prims(it.shape)
            solids += _solids(it.id, it.id, it.t_user, floor) + _solids(it.id + WALLS_SUFFIX, it.id, it.t_user, walls)
        else:
            solids += _solids(it.id, it.id, it.t_user, shape_prims(it.shape))
    tb = table_body(cfg.verifier)
    solids += _solids(TABLE_ID, TABLE_ID, tb.t_user, tb.prims)
    owners = sorted({s.owner for s in solids})
    by_owner = {o: [s for s in solids if s.owner == o] for o in owners}
    for i, a in enumerate(owners):
        for b in owners[i + 1 :]:
            for p in by_owner[a]:
                for q in by_owner[b]:
                    if _exempt(scene.items.get(a), b, q.body, scene, cfg) or _exempt(
                        scene.items.get(b), a, p.body, scene, cfg
                    ):
                        continue
                    if penetration(p, q) > tol + _EPS:
                        return (a, b)
    return None


# --------------------------------------------------------------------------------------------------- placement


def footprint_in_table(item: Item, x: float, y: float, yaw: float, verifier_cfg: dict[str, Any]) -> bool:
    """Is the object's footprint, placed at (x, y, yaw), inside the table bounds?"""
    t = verifier_cfg["table"]
    s = item.shape
    if s.kind == "cylinder":
        assert s.radius is not None
        xs = [x - s.radius, x + s.radius]
        ys = [y - s.radius, y + s.radius]
    else:
        sx, sy = (s.size[0], s.size[1]) if s.size else s.outer[:2]  # type: ignore[index]
        a = math.radians(yaw)
        c, sn = math.cos(a), math.sin(a)
        corners = [(u * sx / 2, v * sy / 2) for u in (-1, 1) for v in (-1, 1)]
        xs = [x + c * u - sn * v for u, v in corners]
        ys = [y + sn * u + c * v for u, v in corners]
    return (
        min(xs) >= float(t["x_min"]) - _EPS
        and max(xs) <= float(t["x_max"]) + _EPS
        and min(ys) >= float(t["y_min"]) - _EPS
        and max(ys) <= float(t["y_max"]) + _EPS
    )


def placement_supports(scene: ParsedScene, target: str, x: float, y: float, z: float, tol: float) -> set[str]:
    """Body ids the held object may touch at place: the table, plus any other item whose resting surface is within ``tol``
    of the placement bottom and whose footprint contains (x, y).
    """
    out = {TABLE_ID}
    for it in scene.items.values():
        if it.id == target or it.shape.open_top or not it.contains_xy(x, y):
            continue
        if abs(it.top() - z) <= tol:
            out.add(it.id)
    return out


def resting_surfaces(scene: ParsedScene, target: Item, x: float, y: float, cfg: Configs) -> list[float]:
    """Heights a placed object's bottom may rest at: the table top (verifier table.z), the top (tray: floor top) of any
    other non-bowl item whose footprint contains (x, y), and, for a bowl going into an open bowl, that bowl's bottom +
    insertion_depth (objects.yaml insertion_depth["<held>_in_<bowl>"]).
    """
    out = [float(cfg.verifier["table"]["z"])]
    for it in scene.items.values():
        if it.id == target.id or not it.contains_xy(x, y):
            continue
        if not it.shape.open_top:
            out.append(it.top())
            continue
        depth = cfg.objects["categories"][it.category].get("insertion_depth", {})
        if target.category == it.category and f"{target.size}_in_{it.size}" in depth:
            out.append(it.z + float(depth[f"{target.size}_in_{it.size}"]))
    return sorted(out)


def check_support_id(scene: ParsedScene, target: Item, support: Any) -> str:
    """A placement's declared support."""
    if not isinstance(support, str) or not support:
        raise SceneError("support must be a non-empty string id")
    if support == target.id:
        raise SceneError(f"{target.id} cannot be placed on itself")
    if support != TABLE_ID and support not in scene.items:
        raise SceneError(f"unknown support {support!r}")
    return support


def rests_on_declared(
    scene: ParsedScene, target: Item, support: str, x: float, y: float, z: float, cfg: Configs
) -> bool:
    """The placement bottom is within thresholds.rest_on_surface of the declared support's surface (table: table.z; tray:
    floor top; object: its top; open bowl: the nesting depth only) and, for an item, (x, y) is over it.
    """
    tol = float(cfg.verifier["thresholds"]["rest_on_surface"]) + _EPS
    if support == TABLE_ID:
        return abs(z - float(cfg.verifier["table"]["z"])) <= tol
    it = scene.items[support]
    if not it.contains_xy(x, y):
        return False
    if it.shape.open_top:
        key = f"{target.size}_in_{it.size}"
        depth = cfg.objects["categories"][it.category].get("insertion_depth", {}).get(key)
        return target.category == it.category and depth is not None and abs(z - (it.z + float(depth))) <= tol
    return abs(z - it.top()) <= tol


def declared_support_bodies(scene: ParsedScene, support: str) -> set[str]:
    """Bodies the held object may touch at a declared support: the table, a tray's floor (not its walls) or the object
    itself; an open bowl is checked in full (nothing allowed).
    """
    if support == TABLE_ID:
        return {TABLE_ID}
    return set() if scene.items[support].shape.open_top else {support}


def rests_on_surface(scene: ParsedScene, target: Item, x: float, y: float, z: float, cfg: Configs) -> bool:
    """a placement whose bottom is not within thresholds.rest_on_surface of a support surface is out_of_bounds."""
    tol = float(cfg.verifier["thresholds"]["rest_on_surface"])
    return any(abs(z - s) <= tol + _EPS for s in resting_surfaces(scene, target, x, y, cfg))


# --------------------------------------------------------------------------------------------------- grasps


def grasp_set(verifier_cfg: dict[str, Any], category: str) -> dict[str, list[int]]:
    """Grasp kind -> allowed yaws (deg) for a category, from candidates.grasps."""
    g = verifier_cfg["candidates"]["grasps"]
    spec = g.get(category, g["default"])
    t = spec["type"]
    if t == "top":
        return {"top": [int(v) for v in spec["yaws"]]}
    if t == "edge":
        return {"edge": [int(v) for v in spec["yaws"]]}
    if t == "side_and_top":
        return {"side": [int(v) for v in spec.get("side_yaws", [])], "top": [int(v) for v in spec.get("top_yaws", [])]}
    raise SceneError(f"unknown grasp type {t!r}")


def grasp_names(verifier_cfg: dict[str, Any], category: str) -> list[str]:
    return [f"{k}_yaw{y}" for k, ys in grasp_set(verifier_cfg, category).items() for y in ys]


def parse_grasp(name: Any, category: str, verifier_cfg: dict[str, Any]) -> tuple[str, int]:
    if not isinstance(name, str):
        raise SceneError("grasp.name must be a string")
    m = GRASP_RE.match(name)
    allowed = grasp_set(verifier_cfg, category)
    if not m or int(m.group(2)) not in allowed.get(m.group(1), []):
        raise SceneError(f"grasp {name!r} not in the grasp set of {category}: {grasp_names(verifier_cfg, category)}")
    return m.group(1), int(m.group(2))


def grasp_rolls(kind: str) -> tuple[int, ...]:
    """side grasps try both hand rolls about the approach axis, x-down (0) first; top/edge grasps have one."""
    return (0, 1) if kind == "side" else (0,)


FAILURE_STAGES = ("no_ik_pick", "grasp_collision", "no_ik_place", "place_collision")


def failure_stage(reason: str) -> int:
    """Stage index of a static_check failure reason ("grasp_collision:<id>" -> 1)."""
    return FAILURE_STAGES.index(reason.split(":", 1)[0])


def furthest_failure(reasons: list[str]) -> int:
    """index of the roll whose failure got furthest (no_ik_pick < grasp_collision < no_ik_place < place_collision); on a
    tie the earliest roll, i.e. x-down.
    """
    assert reasons
    best = 0
    for i, r in enumerate(reasons):
        if failure_stage(r) > failure_stage(reasons[best]):
            best = i
    return best


def grasp_tcp_in_object(kind: str, k_deg: int, shape: Shape, roll: int = 0) -> np.ndarray:
    """TCP frame in the object frame (origin bottom centre)."""
    k = math.radians(k_deg)
    c, s = math.cos(k), math.sin(k)
    h = shape.height
    t = np.eye(4)
    if kind == "top":
        t[:3, 0], t[:3, 1], t[:3, 2] = (-s, c, 0.0), (c, s, 0.0), (0.0, 0.0, -1.0)
        t[:3, 3] = (0.0, 0.0, h - min(TOP_GRASP_DEPTH, h / 2))
    elif kind == "side":
        t[:3, 0], t[:3, 1], t[:3, 2] = (0.0, 0.0, -1.0), (s, -c, 0.0), (-c, -s, 0.0)
        t[:3, 3] = (0.0, 0.0, h / 2)
    elif kind == "edge":
        assert shape.radius is not None
        d = shape.radius - EDGE_INSET
        t[:3, 0], t[:3, 1], t[:3, 2] = (-s, c, 0.0), (c, s, 0.0), (0.0, 0.0, -1.0)
        t[:3, 3] = (d * c, d * s, h / 2)
    else:
        raise SceneError(f"unknown grasp kind {kind!r}")
    if roll:
        t = t @ np.diag([-1.0, -1.0, 1.0, 1.0])  # 180 deg about the approach axis (hand z): x-up for side grasps
    return t


def finger_opening(kind: str, k_deg: int, shape: Shape) -> float:
    """Per-finger joint value while holding: half the object's width across the fingers, clamped to the joint limit."""
    if kind == "edge":
        w = 2 * EDGE_INSET
    elif shape.kind == "box":
        assert shape.size is not None
        k = math.radians(k_deg)
        w = abs(shape.size[0] * math.cos(k)) + abs(shape.size[1] * math.sin(k))
    else:
        assert shape.radius is not None
        w = 2 * shape.radius
    return min(w / 2, FINGER_OPEN)


def pregrasp_from_tcp(t_tcp: np.ndarray) -> np.ndarray:
    return t_tcp @ translation(0.0, 0.0, -PREGRASP_DISTANCE)


def hand_from_tcp(t_tcp: np.ndarray) -> np.ndarray:
    return t_tcp @ translation(0.0, 0.0, -TCP_OFFSET)


# --------------------------------------------------------------------------------------------------- IK seeds


_Q7P, _Q7M, _Q7PI = "Q7+", "Q7-", "Q7pi"
_Row = tuple[float | None, float | None, float | None, float | None, float | None, float | None, float | str | None]
SEED_TABLE: tuple[_Row, ...] = (
    (None, None, None, None, None, None, None),  # 0 home
    (0.0, None, None, None, None, None, None),  # 1 aim
    (0.4, None, None, None, None, None, None),  # 2 aim + 0.4
    (-0.4, None, None, None, None, None, None),  # 3 aim - 0.4
    (0.0, None, None, -2.36, None, None, None),  # 4 aim, q4 -2.36
    (0.0, None, None, -1.57, None, None, None),  # 5 aim, q4 -1.57
    (0.0, None, None, None, None, None, _Q7P),  # 6 aim, q7 + pi/2
    (0.0, None, None, None, None, None, _Q7M),  # 7 aim, q7 - pi/2
    (-0.9, 0.55, 1.15, -2.99, 1.38, 3.65, _Q7M),  # 8  folded elbow, wrist over (near the base)
    (0.0, 0.3, 0.0, -2.8, -2.8, 3.2, None),  # 9
    (0.0, 0.3, 0.0, -2.8, 2.8, 3.2, _Q7PI),  # 10
    (0.0, 0.27, -0.35, -2.85, -2.1, 3.25, _Q7M),  # 11
    (0.0, 0.27, -0.35, -2.85, -2.1, 3.25, None),  # 12
    (0.0, 0.27, 0.35, -2.83, 2.15, 3.26, _Q7P),  # 13
    (-1.5, -0.6, 2.0, -2.95, 1.7, 2.6, None),  # 14
    (0.0, 0.3, 0.0, -2.8, -2.8, 3.2, _Q7PI),  # 15
    (0.9, 0.55, -1.15, -2.99, -1.38, 3.65, _Q7P),  # 16 mirror of 8
    (0.0, 0.27, 0.35, -2.83, 2.15, 3.26, None),  # 17 mirror of 12
    (0.0, 0.3, None, -2.0, None, None, None),  # 18 shoulder forward, elbow opened (mid reach)
    (0.0, None, None, None, None, None, _Q7PI),  # 19 wrist flipped
    (0.0, 0.6, None, -1.6, None, None, _Q7PI),  # 20 far reach, wrist flipped
    (-1.86, -0.89, 2.62, -2.74, -2.0, 1.8, -1.83),  # 21 side grasps: elbow over, wrist under
    (-0.01, -0.17, 0.37, -3.17, -2.64, 3.09, 3.14),  # 22 top grasps near the base, fully folded (q4, q7 clamp)
    (0.4, 0.0, None, -2.7, None, None, None),  # 23
)


def seed_schedule(
    home: list[float], target_xyz: np.ndarray, lo: np.ndarray, hi: np.ndarray, n_seeds: int
) -> list[np.ndarray]:
    """The fixed seed schedule (SEED_TABLE, exactly seeding.ik_seeds rows); depends only on the (quantised) target position
    in panda_link0.
    """
    assert n_seeds == len(SEED_TABLE), f"seeding.ik_seeds={n_seeds} != {len(SEED_TABLE)} SEED_TABLE rows"
    h = np.array(home, dtype=float)
    aim = float(np.clip(math.atan2(float(target_xyz[1]), float(target_xyz[0])), lo[0], hi[0]))
    q7 = {_Q7P: h[6] + math.pi / 2, _Q7M: h[6] - math.pi / 2, _Q7PI: h[6] - math.pi}
    out = []
    for row in SEED_TABLE:
        v = h.copy()
        if row[0] is not None:
            v[0] = aim + row[0]
        for j in range(1, 6):
            if row[j] is not None:
                v[j] = row[j]
        q7v = row[6]
        if q7v is not None:
            v[6] = q7[q7v] if isinstance(q7v, str) else q7v
        out.append(np.clip(v, lo, hi))
    return out
