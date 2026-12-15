"""Base scene sampler and scene validator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import weakref
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

from ptw.backends.stub import StubBackend
from ptw.core.candidates import grasp_set, table_grid
from ptw.core.config import ROOT, load_objects_config, load_verifier_config, load_yaml, verifier_version
from ptw.core.predicates import EPS, GoalChecker, prisms_overlap, support_chain
from ptw.core.scene import TABLE, Catalog, Item, Pose, Scene
from ptw.verifier.protocol import FeasibilityBackend

SAMPLER_VERSION = "sampler-v2"
Z_TOL = 1e-6  # m: pose.z must equal the support surface within this

# Scene ids must be globally unique across splits: records pooled across splits are keyed by scene_id (the
# scene-clustered bootstrap in ptw.eval.stats, image paths), and a per-split numbering would give e.g. dev 5 and
# test 5 the same id. Each split owns a fixed block of 100,000 ids, ranked as in configs/datagen.yaml
# generation_order. The blocks are fixed here in code, not derived from the config's split sizes, so ids never shift
# if those sizes change.
SPLIT_BLOCK_SIZE = 100_000
SPLIT_BLOCK: dict[str, int] = {
    "dev": 0,
    "test": 100_000,
    "heldout_large_scenes": 200_000,
    "heldout_human": 300_000,
    "train": 400_000,
}
_BLOCK_SPLIT = {v: k for k, v in SPLIT_BLOCK.items()}

# --- config ---------------------------------------------------------------------------------------------------------


DATAGEN_CONFIG_ENV = "PTW_DATAGEN_CONFIG"


def datagen_config_path() -> Path:
    """configs/datagen.yaml, or the file named by $PTW_DATAGEN_CONFIG."""
    return Path(os.environ.get(DATAGEN_CONFIG_ENV) or ROOT / "configs" / "datagen.yaml")


def load_datagen_config() -> dict[str, Any]:
    return _load_datagen(str(datagen_config_path().resolve()))


@lru_cache(maxsize=4)
def _load_datagen(path: str) -> dict[str, Any]:
    return load_yaml(Path(path))


@lru_cache(maxsize=1)
def default_catalog() -> Catalog:
    return Catalog(load_objects_config(), load_verifier_config())


def _schema(objects_cfg: dict[str, Any], datagen_cfg: dict[str, Any]) -> dict[str, Any]:
    cats = objects_cfg["categories"]
    movable = [c for c in cats if cats[c]["movable"]]
    fixed = [c for c in cats if not cats[c]["movable"]]
    sizes: list[str] = []
    for c in cats:
        sizes += [s for s in cats[c]["sizes"] if s not in sizes]
    pose = {
        "type": "object",
        "additionalProperties": False,
        "required": ["x", "y", "z", "yaw"],
        "properties": {k: {"type": "number"} for k in ("x", "y", "z", "yaw")},
    }
    item_id = {"type": "string", "pattern": "^[a-z]+_[1-9][0-9]*$"}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Scene",
        "type": "object",
        "additionalProperties": False,
        "required": ["scene_id", "split", "seed", "objects", "fixtures"],
        "properties": {
            "scene_id": {"type": "string", "pattern": "^s[0-9]{6}$"},
            "split": {"enum": list(datagen_cfg["splits"])},
            "seed": {"type": "integer", "minimum": 0},
            "objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "category", "color", "size", "pose", "support"],
                    "properties": {
                        "id": item_id,
                        "category": {"enum": movable},
                        "color": {"enum": list(objects_cfg["colors"])},  # held-out colors are not allowed
                        "size": {"enum": sizes},
                        "pose": pose,
                        "support": {"type": "string", "minLength": 1},
                    },
                },
            },
            "fixtures": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "category", "pose"],
                    "properties": {"id": item_id, "category": {"enum": fixed}, "pose": pose},
                },
            },
        },
    }


SCENE_SCHEMA: dict[str, Any] = _schema(load_objects_config(), load_datagen_config())
_VALIDATOR = jsonschema.Draft202012Validator(SCENE_SCHEMA)


def scene_seed(base_seed: int, split: str, index: int) -> int:
    """Scene seed: first 32 bits of sha256("<base_seed>:<split>:<index>"), masked to 31 bits."""
    return int(hashlib.sha256(f"{base_seed}:{split}:{index}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def scene_id_for(split: str, index: int) -> str:
    """Globally unique scene id of scene `index` of `split`: s<SPLIT_BLOCK[split] + index:06d>."""
    if split not in SPLIT_BLOCK:
        raise ValueError(f"unknown split {split!r}; expected one of {list(SPLIT_BLOCK)}")
    if not 0 <= index < SPLIT_BLOCK_SIZE:
        raise ValueError(f"scene index {index} outside [0, {SPLIT_BLOCK_SIZE}) for split {split!r}")
    return f"s{SPLIT_BLOCK[split] + index:06d}"


def parse_scene_id(scene_id: str) -> tuple[str, int]:
    """Inverse of `scene_id_for`: (split, index)."""
    if not (isinstance(scene_id, str) and len(scene_id) == 7 and scene_id[0] == "s" and scene_id[1:].isdigit()):
        raise ValueError(f"malformed scene_id {scene_id!r}; expected s<6 digits>")
    num = int(scene_id[1:])
    block = num - num % SPLIT_BLOCK_SIZE
    if block not in _BLOCK_SPLIT:
        raise ValueError(f"scene_id {scene_id!r} is in no split block")
    return _BLOCK_SPLIT[block], num - block


def objects_range(split: str, cfg: dict[str, Any]) -> tuple[int, int]:
    if split not in cfg["splits"]:
        raise ValueError(f"unknown split {split!r}; expected one of {list(cfg['splits'])}")
    lo, hi = cfg["heldout_objects_per_scene"] if split == "heldout_large_scenes" else cfg["objects_per_scene"]
    return int(lo), int(hi)


SLOT_CATEGORY = {"F2": "block", "F3": "bowl"}  # slot -> category that needs >= 2 distinct sizes
_SLOT_SEQ: dict[tuple[tuple[str, float], ...], list[str]] = {}


def family_shares(cfg: dict[str, Any]) -> tuple[tuple[str, float], ...]:
    shares = cfg["scene_sampler"].get("family_shares") or {"any": 1.0}
    out = tuple((str(k), float(v)) for k, v in shares.items())
    if any(k not in (*SLOT_CATEGORY, "any") for k, _ in out) or any(v < 0 for _, v in out):
        raise ValueError(f"scene_sampler.family_shares: keys must be F2, F3 or any with shares >= 0, got {shares}")
    if abs(sum(v for _, v in out) - 1.0) > 1e-6:
        raise ValueError(f"scene_sampler.family_shares must sum to 1, got {shares}")
    return out


def family_slot(split: str, index: int, cfg: dict[str, Any] | None = None) -> str:
    """Family slot ("F2", "F3" or "any") of scene `index` of `split`: largest-deficit round robin over
    `scene_sampler.family_shares` in config order (slot i goes to the family with the largest (i + 1) * share - count so
    far; ties to the earlier family).
    """
    cfg = cfg or load_datagen_config()
    if not 0 <= index < SPLIT_BLOCK_SIZE:
        raise ValueError(f"scene index {index} outside [0, {SPLIT_BLOCK_SIZE}) for split {split!r}")
    shares = family_shares(cfg)
    seq = _SLOT_SEQ.setdefault(shares, [])
    if len(seq) <= index:
        counts = Counter(seq)
        for i in range(len(seq), index + 1):
            best = max(range(len(shares)), key=lambda j: ((i + 1) * shares[j][1] - counts[shares[j][0]], -j))
            seq.append(shares[best][0])
            counts[shares[best][0]] += 1
    return seq[index]


def family_slot_problems(d: dict[str, Any], cfg: dict[str, Any] | None = None) -> list[str]:
    """The guarantee for scene JSON `d` (its slot from its scene_id): an F2 slot needs >= 2 distinct block sizes, an F3
    slot >= 2 distinct bowl sizes among the movables.
    """
    split, index = parse_scene_id(d["scene_id"])
    slot = family_slot(split, index, cfg)
    if slot not in SLOT_CATEGORY:
        return []
    cat = SLOT_CATEGORY[slot]
    sizes = sorted({o["size"] for o in d["objects"] if o["category"] == cat})
    return [] if len(sizes) >= 2 else [f"{slot} slot scene has {cat} sizes {sizes}, needs >= 2 distinct"]


# --- per-catalog cache ----------------------------------------------------------------------------------------------


class _Grid:
    """The global table grid and, per (category, size, yaws), the grid indices whose footprint lies in the table."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self.cells = table_grid(catalog)
        t = catalog.vcfg["table"]
        self.table = (float(t["x_min"]), float(t["y_min"]), float(t["x_max"]), float(t["y_max"]))
        self._in_table: dict[tuple[str, str, tuple[float, ...]], list[int]] = {}

    def in_table(self, category: str, size: str, yaws: tuple[float, ...]) -> list[int]:
        key = (category, size, yaws)
        if key not in self._in_table:
            probe = Item("probe", category, Pose(0.0, 0.0), size=size)
            local = {}
            for yaw in sorted(set(c[2] for c in self.cells)):
                local[yaw] = self.catalog.footprint(replace(probe, pose=Pose(0.0, 0.0, 0.0, yaw))).bounds
            tx0, ty0, tx1, ty1 = self.table
            out = []
            for i, (x, y, yaw) in enumerate(self.cells):
                if yaw not in yaws:
                    continue
                b = local[yaw]
                if x + b[0] >= tx0 - EPS and y + b[1] >= ty0 - EPS and x + b[2] <= tx1 + EPS and y + b[3] <= ty1 + EPS:
                    out.append(i)
            self._in_table[key] = out
        return self._in_table[key]


_GRIDS: weakref.WeakKeyDictionary[Catalog, _Grid] = weakref.WeakKeyDictionary()


def _grid(catalog: Catalog) -> _Grid:
    if catalog not in _GRIDS:
        _GRIDS[catalog] = _Grid(catalog)
    return _GRIDS[catalog]


# --- sampling -------------------------------------------------------------------------------------------------------


@dataclass
class _Spec:
    category: str
    size: str
    color: str | None
    yaws: tuple[float, ...]  # allowed yaws (all table yaws for movables, the drawn yaw for a fixture)


@dataclass(frozen=True)
class _Placed:
    item: Item
    bounds: tuple[float, float, float, float]
    fp: Any


class SamplingError(RuntimeError):
    pass


def _draw_movable(rng: random.Random, catalog: Catalog, taken: list[tuple[str, str, str]]) -> _Spec:
    cats = catalog.cfg["categories"]
    movable = [c for c in cats if cats[c]["movable"]]
    colors = list(catalog.cfg["colors"])
    yaws = tuple(float(y) for y in catalog.vcfg["candidates"]["table_yaws"])
    while True:  # the triple space (48) is far larger than any scene (<= 10), so this terminates quickly
        cat = rng.choice(movable)
        size = rng.choice(list(cats[cat]["sizes"]))
        color = rng.choice(colors)
        if (cat, size, color) not in taken:
            return _Spec(cat, size, color, yaws)


def _draw_reserved(
    rng: random.Random, catalog: Catalog, category: str, size: str, taken: list[tuple[str, str, str]]
) -> _Spec:
    """A reserved movable of `category` and `size`, colour uniform, (category, size, color) not in `taken`."""
    colors = list(catalog.cfg["colors"])
    yaws = tuple(float(y) for y in catalog.vcfg["candidates"]["table_yaws"])
    while True:
        color = rng.choice(colors)
        if (category, size, color) not in taken:
            return _Spec(category, size, color, yaws)


def _try_place(
    rng: random.Random, grid: _Grid, spec: _Spec, placed: list[_Placed], clearance: float, tries: int
) -> _Placed | None:
    catalog = grid.catalog
    cells = grid.in_table(spec.category, spec.size, spec.yaws)
    if not cells:
        return None
    tz = catalog.table_z
    for _ in range(tries):
        x, y, yaw = grid.cells[rng.choice(cells)]
        it = Item("new", spec.category, Pose(x, y, tz, yaw), size=spec.size, color=spec.color)
        fp = catalog.footprint(it)
        b = fp.bounds
        ok = True
        for p in placed:
            pb = p.bounds
            # AABB prefilter: if the boxes are >= clearance apart along an axis, so are the footprints
            if b[0] >= pb[2] + clearance or pb[0] >= b[2] + clearance:
                continue
            if b[1] >= pb[3] + clearance or pb[1] >= b[3] + clearance:
                continue
            if fp.distance(p.fp) < clearance - EPS:
                ok = False
                break
        if ok:
            return _Placed(it, b, fp)
    return None


def _assign_ids(placed: list[_Placed]) -> list[Item]:
    counts: Counter[str] = Counter()
    out = []
    for p in placed:
        counts[p.item.category] += 1
        out.append(replace(p.item, id=f"{p.item.category}_{counts[p.item.category]}"))
    return out


def _sample(
    split: str,
    index: int,
    seed: int,
    cfg: dict[str, Any],
    catalog: Catalog,
    backend: FeasibilityBackend,
) -> tuple[dict[str, Any], dict[str, int]]:
    sc = cfg["scene_sampler"]
    lo, hi = objects_range(split, cfg)
    scene_id = scene_id_for(split, index)  # validates split and index before any sampling
    rng = random.Random(seed)
    grid = _grid(catalog)
    clearance = float(sc["clearance"])
    tries = int(sc["max_place_tries"])

    # 1. content (fixtures, then movables)
    fixtures: list[_Spec] = []
    if rng.random() < float(sc["tray_prob"]):
        fixtures.append(_Spec("tray", "default", None, (float(rng.choice(sc["tray_yaws"])),)))
    if rng.random() < float(sc["laptop_prob"]):
        fixtures.append(
            _Spec("laptop", "default", None, (float(rng.choice(catalog.vcfg["candidates"]["table_yaws"])),))
        )
    n = rng.randint(lo, hi)
    movables: list[_Spec] = []
    slot = family_slot(split, index, cfg)
    reserved = 0
    if slot in SLOT_CATEGORY:
        cat = SLOT_CATEGORY[slot]
        for size in rng.sample(list(catalog.cfg["categories"][cat]["sizes"]), 2):
            movables.append(_draw_reserved(rng, catalog, cat, size, [(m.category, m.size, m.color) for m in movables]))  # type: ignore[misc]
        reserved = 2
    for _ in range(n - reserved):
        movables.append(_draw_movable(rng, catalog, [(m.category, m.size, m.color) for m in movables]))  # type: ignore[misc]

    stats = {"restarts": 0, "content_resamples": 0, "invalid": 0}
    for restart in range(int(sc["max_restarts"]) + 1):
        stats["restarts"] = restart
        placed_fix: list[_Placed] = []
        placed_mov: list[_Placed] = []
        ok = True
        # 2. poses: fixtures first (anywhere on the table), then movables
        for spec in fixtures:
            p = _try_place(rng, grid, spec, placed_fix, clearance, tries)
            if p is None:
                ok = False
                break
            placed_fix.append(p)
        for k in range(len(movables)):
            if not ok:
                break
            for _ in range(int(sc["max_content_resamples"]) + 1):
                p = _try_place(rng, grid, movables[k], placed_fix + placed_mov, clearance, tries)
                if p is not None:
                    placed_mov.append(p)
                    break
                stats["content_resamples"] += 1
                others = [(m.category, m.size, m.color) for j, m in enumerate(movables) if j != k]
                if k < reserved:
                    partner = movables[1 - k]
                    sizes = [z for z in catalog.cfg["categories"][partner.category]["sizes"] if z != partner.size]
                    movables[k] = _draw_reserved(rng, catalog, partner.category, rng.choice(sizes), others)  # type: ignore[arg-type]
                else:
                    movables[k] = _draw_movable(rng, catalog, others)  # type: ignore[arg-type]
            else:
                ok = False
        if not ok:
            continue
        items = _assign_ids(placed_fix) + _assign_ids(placed_mov)
        d = Scene(items, scene_id).to_dict(split=split, seed=seed)
        # 3. validity (stub-only sanity)
        if not validate_scene(d, catalog, backend=backend, cfg=cfg):
            return d, stats
        stats["invalid"] += 1
    raise SamplingError(f"{split} index {index} seed {seed}: no valid scene after {sc['max_restarts']} restarts")


def sample_scene_from_seed(
    split: str,
    index: int,
    seed: int,
    cfg: dict[str, Any] | None = None,
    catalog: Catalog | None = None,
    *,
    backend: FeasibilityBackend | None = None,
) -> dict[str, Any]:
    """The scene for (split, index, seed) as Scene JSON."""
    cfg = cfg or load_datagen_config()
    catalog = catalog or default_catalog()
    backend = backend or StubBackend(catalog)
    return _sample(split, index, seed, cfg, catalog, backend)[0]


def sample_scene(
    split: str,
    index: int,
    cfg: dict[str, Any] | None = None,
    catalog: Catalog | None = None,
    *,
    backend: FeasibilityBackend | None = None,
) -> dict[str, Any]:
    """Scene `index` of `split`: seed = scene_seed(datagen.seed, split, index), scene_id = scene_id_for(split, index)."""
    cfg = cfg or load_datagen_config()
    return sample_scene_from_seed(
        split, index, scene_seed(int(cfg["seed"]), split, index), cfg, catalog, backend=backend
    )


# --- validation -----------------------------------------------------------------------------------------------------


def schema_problems(d: Any) -> list[str]:
    """Structural problems against SCENE_SCHEMA (sorted, deterministic)."""
    errs = sorted(_VALIDATOR.iter_errors(d), key=lambda e: (list(map(str, e.absolute_path)), e.message))
    return [f"schema: /{'/'.join(map(str, e.absolute_path))}: {e.message}" for e in errs]


def _support_z(scene: Scene, catalog: Catalog, it: Item) -> float | None:
    """Height of the surface `it` should rest on, or None if the support cannot carry it."""
    if it.support == TABLE:
        return catalog.table_z
    sup = scene[it.support]
    if sup.category == "tray":
        return catalog.floor_z(sup)
    if sup.category == "bowl":
        if it.category != "bowl":
            return None
        depth = catalog.cfg["categories"]["bowl"]["insertion_depth"].get(f"{it.size}_in_{sup.size}")
        return None if depth is None else sup.pose.z + float(depth)
    if catalog.top_surface(sup) is None:
        return None
    return catalog.top_z(sup)


def validate_scene(
    d: dict[str, Any],
    catalog: Catalog | None = None,
    backend: FeasibilityBackend | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[str]:
    """Problems with Scene JSON `d` (empty list = valid): schema, referential and geometric checks, scene_id inside the
    split's id block (SPLIT_BLOCK), per-split movable count, and the stub-only pickability sanity check (>=
    `scene_sampler.min_pickable` movables have a grasp that passes StubBackend.static_check at their current pose and
    support, which is exactly the stub's pick-side check).
    """
    cfg = cfg or load_datagen_config()
    catalog = catalog or default_catalog()
    probs = schema_problems(d)
    if probs:
        return probs

    cats = catalog.cfg["categories"]
    objs, fixes = d["objects"], d["fixtures"]
    ids = [o["id"] for o in objs] + [f["id"] for f in fixes]
    dup = sorted(i for i, c in Counter(ids).items() if c > 1)
    if dup:
        probs.append(f"duplicate ids: {dup}")
    for raw in objs + fixes:
        if raw["id"].rsplit("_", 1)[0] != raw["category"]:
            probs.append(f"{raw['id']}: id does not match category {raw['category']}")
    for o in objs:
        if o["size"] not in cats[o["category"]]["sizes"]:
            probs.append(f"{o['id']}: size {o['size']!r} not valid for {o['category']}")
        if o["support"] != TABLE and (o["support"] not in ids or o["support"] == o["id"]):
            probs.append(f"{o['id']}: unknown support {o['support']!r}")
    triples = Counter((o["category"], o["size"], o["color"]) for o in objs)
    for t, c in sorted(triples.items()):
        if c > 1:
            probs.append(f"{c} objects share (category, size, color) {t}: descriptors not unique")
    try:
        id_split, _ = parse_scene_id(d["scene_id"])
    except ValueError as e:
        probs.append(str(e))
    else:
        if id_split != d["split"]:  # the schema already restricts split to the configured (= SPLIT_BLOCK) splits
            b = SPLIT_BLOCK[d["split"]]
            probs.append(
                f"scene_id {d['scene_id']} is in the {id_split} block, split {d['split']} needs [{b}, "
                f"{b + SPLIT_BLOCK_SIZE})"
            )
    lo, hi = objects_range(d["split"], cfg)
    if not lo <= len(objs) <= hi:
        probs.append(f"{len(objs)} movables, split {d['split']} needs {lo}-{hi}")
    if probs:
        return probs

    scene = Scene.from_dict(d)
    for it in scene.items():
        if it.support != TABLE and it.id in support_chain(scene, it.support):
            probs.append(f"{it.id}: support cycle")
    if probs:
        return probs

    # geometry
    t = catalog.vcfg["table"]
    tx0, ty0, tx1, ty1 = float(t["x_min"]), float(t["y_min"]), float(t["x_max"]), float(t["y_max"])
    fps = {it.id: catalog.footprint(it) for it in scene.items()}
    for it in scene.items():
        want = catalog.table_z if it.is_fixture else _support_z(scene, catalog, it)
        if want is None:
            probs.append(f"{it.id}: {it.support} cannot support a {it.category}")
        elif abs(it.pose.z - want) > Z_TOL:
            probs.append(f"{it.id}: z {it.pose.z} != support surface {want} ({it.support})")
        b = fps[it.id].bounds
        if b[0] < tx0 - EPS or b[1] < ty0 - EPS or b[2] > tx1 + EPS or b[3] > ty1 + EPS:
            probs.append(f"{it.id}: footprint outside the table")
    items = scene.items()
    chains = {it.id: support_chain(scene, it.id) for it in items}
    for i, a in enumerate(items):
        ba = fps[a.id].bounds
        for b_it in items[i + 1 :]:
            if a.id in chains[b_it.id] or b_it.id in chains[a.id]:
                continue  # support relation (direct or through the chain): contact is intended
            bb = fps[b_it.id].bounds
            if ba[0] >= bb[2] or bb[0] >= ba[2] or ba[1] >= bb[3] or bb[1] >= ba[3]:
                continue  # AABB prefilter
            if prisms_overlap(catalog, a, b_it):
                probs.append(f"{a.id} and {b_it.id} interpenetrate")
    if not GoalChecker(scene, catalog).scene_stable():
        probs.append("scene not stable")
    if probs:
        return probs

    # stub-only feasibility sanity (development filter, never labels)
    backend = backend or StubBackend(catalog)
    need = int(cfg["scene_sampler"]["min_pickable"])
    n_pick = len(pickable_ids(scene, catalog, backend, limit=need))  # early exit once `need` are found
    if n_pick < need:
        probs.append(f"only {n_pick} pickable movables under the stub, need {need}")
    return probs


def pickable_ids(scene: Scene, catalog: Catalog, backend: FeasibilityBackend, limit: int | None = None) -> list[str]:
    """Movables (id order) with some grasp passing StubBackend.static_check at their own pose and support (stub only)."""
    sig = backend.load_scene(scene)
    out: list[str] = []
    for it in scene.items():
        if it.is_fixture:
            continue
        if any(backend.static_check(sig, it.id, g, it.pose, support=it.support)[0] for g in grasp_set(it, catalog)):
            out.append(it.id)
            if limit is not None and len(out) >= limit:
                break
    return out


# --- CLI ------------------------------------------------------------------------------------------------------------


def _report(
    split: str, start: int, scenes: list[dict[str, Any]], stats: list[dict[str, int]], failures: list[str], wall: float
) -> dict[str, Any]:
    catalog = default_catalog()
    cfg = load_datagen_config()
    cats = catalog.cfg["categories"]
    movable = [c for c in cats if cats[c]["movable"]]
    objs = [o for d in scenes for o in d["objects"]]
    n_obj = max(len(objs), 1)
    n_sc = max(len(scenes), 1)
    cat_c = Counter(o["category"] for o in objs)
    col_c = Counter(o["color"] for o in objs)
    size_c = Counter(f"{o['category']}:{o['size']}" for o in objs)
    per = Counter(len(d["objects"]) for d in scenes)
    backend = StubBackend(catalog)
    reach = sum(backend.reachable(o["pose"]["x"], o["pose"]["y"]) for o in objs)
    pick = sum(len(pickable_ids(Scene.from_dict(d), catalog, backend)) for d in scenes)
    fix_reach = [
        backend.reachable(f["pose"]["x"], f["pose"]["y"])
        for d in scenes
        for f in d["fixtures"]
        if f["category"] == "tray"
    ]
    lo, hi = objects_range(split, cfg)
    slots = [family_slot(*parse_scene_id(d["scene_id"]), cfg) for d in scenes]
    slot_c = Counter(slots)
    guarantee_fail = sum(bool(family_slot_problems(d, cfg)) for d in scenes)

    def n_sizes(d: dict[str, Any], cat: str) -> int:
        return len({o["size"] for o in d["objects"] if o["category"] == cat})

    return {
        "family_note": "family-aware scene draw: F2-slot scenes guarantee >= 2 block sizes, F3-slot scenes >= 2 bowl "
        "sizes; category, size and colour shares are reported per split, not required to be uniform",
        "family_shares": dict(family_shares(cfg)),
        "family_slot_counts": {k: slot_c[k] for k, _ in family_shares(cfg)},
        "family_guarantee_failures": guarantee_fail,
        "f2_eligible_share": round(sum(n_sizes(d, "block") >= 2 for d in scenes) / n_sc, 4),
        "f3_eligible_share": round(sum(n_sizes(d, "bowl") >= 2 for d in scenes) / n_sc, 4),
        "sampler_version": SAMPLER_VERSION,
        "split": split,
        "start": start,
        "n_scenes": len(scenes),
        "n_movables": len(objs),
        "datagen_seed": int(cfg["seed"]),
        "verifier_version": verifier_version(),
        "category_counts": {c: cat_c[c] for c in movable},
        "category_share": {c: round(cat_c[c] / n_obj, 4) for c in movable},
        "color_counts": {c: col_c[c] for c in catalog.cfg["colors"]},
        "color_share": {c: round(col_c[c] / n_obj, 4) for c in catalog.cfg["colors"]},
        "heldout_color_count": sum(col_c[c] for c in catalog.cfg["heldout_colors"]),
        "size_counts": {f"{c}:{s}": size_c[f"{c}:{s}"] for c in movable for s in cats[c]["sizes"]},
        "fixture_share": {
            fx: round(sum(any(f["category"] == fx for f in d["fixtures"]) for d in scenes) / n_sc, 4)
            for fx in ("tray", "laptop")
        },
        "objects_per_scene": {str(k): per[k] for k in range(lo, hi + 1)},
        "stub_note": "reach/pickable shares use the development stub backend only (never labels)",
        "reachable_share_stub": round(reach / n_obj, 4),
        "pickable_share_stub": round(pick / n_obj, 4),
        "tray_reachable_center_share_stub": round(sum(fix_reach) / max(len(fix_reach), 1), 4),
        "restarts": dict(sorted(Counter(str(s["restarts"]) for s in stats).items(), key=lambda kv: int(kv[0]))),
        "invalid_resampled": sum(s["invalid"] for s in stats),
        "content_resamples": sum(s["content_resamples"] for s in stats),
        "validation_failures": len(failures),
        "validation_failure_examples": failures[:10],
        "wall_time_s": round(wall, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ptw.gen.scenes", description="base scene sampler")
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", required=True, help="JSONL, one Scene per line")
    ap.add_argument("--report", default=None, help="report path (default scenes_<split>.json in the current directory)")
    a = ap.parse_args(argv)

    cfg = load_datagen_config()
    objects_range(a.split, cfg)  # rejects unknown splits early
    catalog = default_catalog()
    backend = StubBackend(catalog)
    t0 = time.perf_counter()
    scenes, stats, failures = [], [], []
    for i in range(a.start, a.start + a.n):
        d, st = _sample(a.split, i, scene_seed(int(cfg["seed"]), a.split, i), cfg, catalog, backend)
        # independent re-validation with a fresh backend (catches any dependence on backend state)
        probs = validate_scene(d, catalog, backend=StubBackend(catalog), cfg=cfg) or family_slot_problems(d, cfg)
        if probs:
            failures.append(f"{d['scene_id']}: {probs[0]}")
        scenes.append(d)
        stats.append(st)
    wall = time.perf_counter() - t0

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for d in scenes:
            f.write(json.dumps(d, separators=(",", ":")) + "\n")
    rep_path = Path(a.report or f"scenes_{a.split}.json")
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep = _report(a.split, a.start, scenes, stats, failures, wall)
    rep_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"{len(scenes)} {a.split} scenes -> {out} ({wall:.1f} s, {len(failures)} invalid); report {rep_path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
