"""Validate an exported dataset directory: schema, splits, images, labels and a re-verified sample.

python scripts/validate_dataset.py DATA [--path-map ROOT=LOCAL ...] [--reverify-frac 0.01]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import jsonschema

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptw.core.config import load_objects_config, load_verifier_config  # noqa: E402
from ptw.core.scene import Catalog, Scene  # noqa: E402
from ptw.core.schema import PlanParseError, parse_output  # noqa: E402

# --- constants -------------------------------------------------------------------------------------------------------

DEFAULT_VERIFIER_VERSION = "4a45afb9fae8"
STUB_PREFIX = "stub-"  # ptw.backends.stub.StubBackend.version() = "stub-" + verifier_version(...)
RECORD_ORDER = (
    "task_id",
    "scene_id",
    "split",
    "seed",
    "objects",
    "image_paths",
    "instruction",
    "instruction_source",
    "family",
    "dependencies",
    "difficulty",
    "goal",
    "label",
    "certificate",
    "witness_plan",
    "expert_plan",
    "verifier_version",
)
# Output file name -> the records' `split` (ptw.gen.scenes.SPLIT_BLOCK names). Other names map to themselves.
RECORD_SPLIT = {"heldout_large": "heldout_large_scenes"}
SPLIT_BLOCK = {"dev": 0, "test": 100_000, "heldout_large_scenes": 200_000, "heldout_human": 300_000, "train": 400_000}
SPLIT_BLOCK_SIZE = 100_000
HUMAN_SPLIT = "heldout_human"
INSTRUCTION_SOURCES = ("grammar", "human", "llm_freeform")
HUMAN_ONLY_SOURCES = ("human", "llm_freeform")  # only in HUMAN_SPLIT; every other split is "grammar" only
FAMILIES = ("F1_clear_and_place", "F2_stack", "F3_nest")
DIFFICULTIES = ("d0", "d1", "d2")
PREDICATES = ("on", "in", "nested", "at", "left_of", "right_of", "in_front_of", "behind")
REFUSAL_FOR_CERT = {"reach": "out_of_reach", "space": "no_space"}
VIEWS = ("user", "top")
IMAGE_SIZE = 512
SYMLINKS = {"train_sft.jsonl": "train.jsonl"}
MANIFEST = "manifest.json"
IMAGE_HASHES = "images.sha256"  # provenance/<split>/images.sha256, `sha256sum` format, listed in the manifest
VERSIONED_SPLITS = ("train",)
SHARDED_SPLITS = ("train",)
REQUIRED_SPLITS = ("dev", "train")


class UsageError(Exception):
    """Exit 2: unusable arguments or input (nothing validated)."""


def base_split(name: str) -> str:
    """The split a file name belongs to: train_v2 -> train, else the name itself."""
    return name[:-3] if name.endswith("_v2") and name[:-3] in VERSIONED_SPLITS else name


def record_split(name: str) -> str:
    """The `split` value of the records in output file `<name>.jsonl`."""
    name = base_split(name)
    return RECORD_SPLIT.get(name, name)


_STR = {"type": "string", "minLength": 1}
_NUM = {"type": "number"}
_POSE = {
    "type": "object",
    "required": ["x", "y", "z", "yaw"],
    "properties": {"x": _NUM, "y": _NUM, "z": _NUM, "yaw": _NUM},
    "additionalProperties": False,
}
_OBJECT = {
    "type": "object",
    "required": ["id", "category", "pose", "support"],
    "properties": {"id": _STR, "category": _STR, "color": _STR, "size": _STR, "pose": _POSE, "support": _STR},
    "additionalProperties": False,
}
_FIXTURE = {
    "type": "object",
    "required": ["id", "category", "pose"],
    "properties": {"id": _STR, "category": _STR, "pose": _POSE, "size": _STR, "support": _STR},
    "additionalProperties": False,
}
_GOAL = {
    "type": "object",
    "required": ["predicates"],
    "properties": {
        "predicates": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["pred", "args"],
                "properties": {"pred": {"enum": list(PREDICATES)}, "args": {"type": "array", "items": _STR}},
                "additionalProperties": False,
            },
        }
    },
}
_PLAN = {"type": "object", "required": ["plan"], "properties": {"plan": {"type": "array", "minItems": 1}}}
TASK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": list(RECORD_ORDER),
    "properties": {
        "task_id": _STR,
        "scene_id": {"type": "string", "pattern": "^s[0-9]{6}$"},
        "split": _STR,
        "seed": {"type": "integer"},
        "objects": {"type": "array", "minItems": 1, "items": _OBJECT},
        "image_paths": {
            "type": "object",
            "required": list(VIEWS),
            "properties": {v: _STR for v in VIEWS},
            "additionalProperties": False,
        },
        "instruction": _STR,
        "instruction_source": {"enum": list(INSTRUCTION_SOURCES)},
        "family": {"enum": list(FAMILIES)},
        "dependencies": {"type": "array", "items": {"type": "object"}},
        "difficulty": {"enum": [*DIFFICULTIES, None]},
        "goal": _GOAL,
        "label": {"enum": ["feasible", "infeasible"]},
        "certificate": {
            "oneOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "required": ["type", "detail"],
                    "properties": {"type": {"enum": list(REFUSAL_FOR_CERT)}, "detail": {"type": "object"}},
                },
            ]
        },
        "witness_plan": {"oneOf": [{"type": "null"}, _PLAN]},
        "expert_plan": {"oneOf": [{"type": "null"}, _PLAN]},
        "verifier_version": _STR,
        "fixtures": {"type": "array", "items": _FIXTURE},
        "refusal_reason": {"enum": [*REFUSAL_FOR_CERT.values(), None]},
        "initial_scene": {"type": "object", "required": ["objects"]},
    },
}
_VALIDATOR = jsonschema.Draft202012Validator(TASK_SCHEMA)


# --- helpers ---------------------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def format_image_hashes(hashes: dict[str, str]) -> str:
    """`sha256sum` lines ("<sha256> <file name>"), sorted by file name (check with `cd images/<split> && sha256sum -c
    ../../provenance/<split>/images.sha256`).
    """
    return "".join(f"{h}  {n}\n" for n, h in sorted(hashes.items()))


def parse_image_hashes(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln, line in enumerate(text.splitlines(), 1):
        h, sep, n = line.partition("  ")
        if not sep or len(h) != 64 or not n or "/" in n or n in out:
            raise ValueError(f"line {ln}: {line[:100]!r} is not '<sha256>  <file name>' (or a duplicate name)")
        out[n] = h
    return out


def aggregate_image_sha256(hashes: dict[str, str]) -> str:
    """sha256 over the sorted "<file name> <sha256>" lines (the manifest's images.sha256)."""
    return hashlib.sha256("".join(f"{n} {h}\n" for n, h in sorted(hashes.items())).encode()).hexdigest()


def check_image_hashes(out: Path, name: str, entry: dict[str, Any], res: Result) -> set[str]:
    """Recompute the sha256 of every image of split `name` against its manifest-listed images.sha256: a missing or changed
    image fails.
    """
    img = entry.get("images") if isinstance(entry.get("images"), dict) else {}
    lst = img.get("sha256_list")
    if not isinstance(lst, str) or not lst:
        res.fail(f"manifest split {name!r}: no per-image sha256 list (images.sha256_list; re-export with the current "
                 f"export_dataset.py)")  # fmt: skip
        return set()
    lp = out / lst
    if not lp.is_file():
        res.fail(f"manifest split {name!r}: {lst} missing")
        return set()
    if img.get("sha256_list_sha256") != sha256_file(lp):
        res.fail(f"{lst}: sha256 differs from the manifest (edited after export?)")
    try:
        hashes = parse_image_hashes(lp.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        res.fail(f"{lst}: {e}")
        return set()
    if img.get("files") != len(hashes):
        res.fail(f"{lst}: {len(hashes)} images listed, manifest says {img.get('files')}")
    if img.get("sha256") != aggregate_image_sha256(hashes):
        res.fail(f"{lst}: aggregate sha256 differs from the manifest's images.sha256")
    d = out / str(img.get("dir") or f"images/{name}")
    present = {p.name for p in d.iterdir()} if d.is_dir() else set()
    bad = 0
    for n, h in sorted(hashes.items()):
        f = d / n
        if not f.is_file():
            res.fail(f"{d.name}/{n}: listed in {lst} but missing")
        elif sha256_file(f) != h:
            bad += 1
            res.fail(f"images/{name}/{n}: sha256 differs from {lst} (image changed after export / rsync)")
    res.image_hashes[name] = {"listed": len(hashes), "present": len(set(hashes) & present), "mismatched": bad}
    return set(hashes)


def parse_path_map(items: list[str]) -> list[tuple[str, str]]:
    """['ROOT=LOCAL', ...] -> [(ROOT, LOCAL), ...], longest ROOT first."""
    out = []
    for it in items:
        if "=" not in it:
            raise ValueError(f"--path-map {it!r}: expected ROOT=LOCAL")
        a, b = it.split("=", 1)
        out.append((a.rstrip("/"), b.rstrip("/")))
    return sorted(out, key=lambda ab: -len(ab[0]))


def map_path(path: str, path_map: list[tuple[str, str]]) -> Path:
    for a, b in path_map:
        if path == a or path.startswith(a + "/"):
            return Path(b + path[len(a) :])
    return Path(path)


def image_error(path: Path) -> str | None:
    """None if `path` is a fully decodable IMAGE_SIZE x IMAGE_SIZE JPEG, else what is wrong."""
    from PIL import Image

    if not path.is_file():
        return f"missing image {path}"
    try:
        with Image.open(path) as im:
            fmt, size = im.format, im.size
            im.load()
    except Exception as e:  # noqa: BLE001 - any decode error is a failure to report
        return f"unreadable image {path}: {type(e).__name__}: {e}"
    if fmt != "JPEG":
        return f"image {path} is {fmt}, not JPEG"
    if size != (IMAGE_SIZE, IMAGE_SIZE):
        return f"image {path} is {size[0]}x{size[1]}, not {IMAGE_SIZE}x{IMAGE_SIZE}"
    return None


def default_catalog() -> Catalog:
    return Catalog(load_objects_config(), load_verifier_config())


def scene_of(rec: dict[str, Any]) -> dict[str, Any]:
    """The scene the task starts from: the record's initial_scene, else its model-visible objects / fixtures."""
    if isinstance(rec.get("initial_scene"), dict):
        return rec["initial_scene"]
    return {"scene_id": rec.get("scene_id"), "objects": rec.get("objects", []), "fixtures": rec.get("fixtures", [])}


def _sorted_items(items: Any) -> list[Any]:
    return sorted(items or [], key=lambda o: str(o.get("id")) if isinstance(o, dict) else "")


# --- record-level checks (shared with scripts/export_dataset.py) -----------------------------------------------------


def record_errors(
    rec: Any,
    split_name: str,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
    catalog: Catalog | None = None,
    want_split: str | None = None,
) -> list[str]:
    """Every problem of one record of `<split_name>.jsonl` that needs neither the file system nor other records."""
    if not isinstance(rec, dict):
        return [f"record is {type(rec).__name__}, not an object"]
    errs: list[str] = []
    label = rec.get("label")
    if label not in ("feasible", "infeasible"):
        errs.append(f"label {label!r}: only feasible / infeasible tasks are exported (null-label / unresolved never)")
    keys = list(rec)
    if tuple(keys[: len(RECORD_ORDER)]) != RECORD_ORDER:
        missing = [k for k in RECORD_ORDER if k not in rec]
        errs.append(
            f"field order: the first {len(RECORD_ORDER)} keys must be the record order"
            + (f" (missing {missing})" if missing else f" (got {keys[: len(RECORD_ORDER)]})")
        )
    for e in sorted(_VALIDATOR.iter_errors(rec), key=lambda e: [str(p) for p in e.absolute_path]):
        where = "/".join(str(p) for p in e.absolute_path) or "<record>"
        if where != "label":  # reported above
            errs.append(f"schema {where}: {e.message[:200]}")
    stamps = {"verifier_version": rec.get("verifier_version")}
    trace = rec.get("label_trace")
    if isinstance(trace, dict) and "backend" in trace:
        stamps["label_trace.backend"] = trace["backend"]
    for where, v in stamps.items():
        if isinstance(v, str) and v.startswith(STUB_PREFIX):
            errs.append(f"{where} {v!r} is a stub-backend version: stub labels never enter the dataset")
        elif v != verifier_version:
            errs.append(f"{where} {v!r} != {verifier_version!r}")
    want_split = want_split or record_split(split_name)
    if rec.get("split") != want_split:
        errs.append(f"split {rec.get('split')!r} in {split_name}.jsonl (expected {want_split!r})")
    sid, tid = rec.get("scene_id"), rec.get("task_id")
    if isinstance(sid, str) and isinstance(tid, str) and not tid.startswith(sid + "-"):
        errs.append(f"task_id {tid!r} does not start with its scene_id {sid!r}")
    block = SPLIT_BLOCK.get(want_split)
    if block is not None and isinstance(sid, str) and sid[1:].isdigit():
        if not block <= int(sid[1:]) < block + SPLIT_BLOCK_SIZE:
            errs.append(f"scene_id {sid} is outside split {want_split!r}'s id block [{block}, {block + 99_999}]")
    src = rec.get("instruction_source")
    if src in HUMAN_ONLY_SOURCES and split_name != HUMAN_SPLIT:
        errs.append(f"instruction_source {src!r} outside {HUMAN_SPLIT} (other splits are 'grammar' only)")
    init = rec.get("initial_scene")
    if isinstance(init, dict):
        if init.get("scene_id") not in (None, sid):
            errs.append(f"initial_scene.scene_id {init.get('scene_id')!r} != scene_id {sid!r}")
        for k in ("objects", "fixtures"):
            if k in rec and _sorted_items(init.get(k)) != _sorted_items(rec.get(k)):
                errs.append(f"{k} differ from initial_scene.{k} (the model would see another scene than verified)")
    cert, witness, refusal = rec.get("certificate"), rec.get("witness_plan"), rec.get("refusal_reason")
    if label == "feasible":
        if cert is not None:
            errs.append("feasible task with a certificate")
        if rec.get("difficulty") not in DIFFICULTIES:
            errs.append(f"feasible task with difficulty {rec.get('difficulty')!r} (expected d0 | d1 | d2)")
        if refusal is not None:
            errs.append(f"feasible task with refusal_reason {refusal!r}")
        if not (isinstance(witness, dict) and isinstance(witness.get("plan"), list) and witness["plan"]):
            errs.append("feasible task without a non-empty witness_plan")
        else:
            errs += _witness_errors(rec, witness, catalog)
    elif label == "infeasible":
        if witness is not None:
            errs.append("infeasible task with a witness_plan")
        if not (
            isinstance(cert, dict) and cert.get("type") in REFUSAL_FOR_CERT and isinstance(cert.get("detail"), dict)
        ):
            errs.append(f"infeasible task without a reach | space certificate (certificate {str(cert)[:80]})")
        else:
            want = REFUSAL_FOR_CERT[cert["type"]]
            if refusal != want:
                errs.append(
                    f"refusal_reason {refusal!r} inconsistent with certificate type {cert['type']!r} ({want!r})"
                )
            dr = cert["detail"].get("reason")
            if dr is not None and dr != want:
                errs.append(f"certificate.detail.reason {dr!r} inconsistent with certificate type {cert['type']!r}")
    return errs


def _witness_errors(rec: dict[str, Any], witness: dict[str, Any], catalog: Catalog | None) -> list[str]:
    catalog = catalog if catalog is not None else default_catalog()
    n = int(catalog.vcfg["plan"]["max_actions"])
    try:
        scene = Scene.from_dict(scene_of(rec))
        parsed = parse_output(json.dumps(witness), scene.ids(), catalog.region_names(), n)
    except PlanParseError as e:
        return [f"witness_plan does not parse under the plan grammar (<= {n} moves): {e}"]
    except (KeyError, TypeError, ValueError) as e:
        return [f"witness_plan: scene unusable: {type(e).__name__}: {e}"]
    return ["witness_plan is a refusal"] if parsed.refused else []


# --- dataset-level validation -----------------------------------------------------------------------------------------


class Result:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.warnings: list[str] = []
        self.counts: dict[str, Counter[str]] = {}
        self.records: dict[str, list[dict[str, Any]]] = {}
        self.reverify: dict[str, Any] = {"status": "not_run"}
        self.image_hashes: dict[str, dict[str, int]] = {}
        self.versions: dict[str, dict[str, int]] = {}
        self.sources: dict[str, Counter[str]] = {}  # per split: instruction_source counts

    def fail(self, msg: str) -> None:
        self.failures.append(msg)

    @property
    def ok(self) -> bool:
        return not self.failures


def split_files(out: Path) -> list[Path]:
    """The split files of OUT (*.jsonl that are not symlinks), sorted."""
    return sorted(p for p in out.glob("*.jsonl") if not p.is_symlink())


def _lines_by_task(path: Path, res: Result) -> dict[str, str] | None:
    out: dict[str, str] = {}
    try:
        for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                out[str(json.loads(line)["task_id"])] = line
            except (json.JSONDecodeError, KeyError, TypeError):
                res.fail(f"{path.name}:{ln}: no task_id (superset check)")
    except (OSError, UnicodeDecodeError) as e:
        res.fail(f"{path.name}: unreadable: {e}")
        return None
    return out


def check_versions(out: Path, manifest: dict[str, Any], res: Result) -> None:
    """<split>_v2.jsonl, if present, is listed in the manifest with its base, and is a superset of <split>.jsonl (v1) with
    byte-identical shared lines; <split>_versions records both files' sha256.
    """
    msplits = manifest.get("splits") or {} if isinstance(manifest, dict) else {}
    for name in VERSIONED_SPLITS:
        v1p, v2p, v2n = out / f"{name}.jsonl", out / f"{name}_v2.jsonl", f"{name}_v2"
        tv = manifest.get(f"{name}_versions") if isinstance(manifest, dict) else None
        if not v2p.is_file() and v2n not in msplits:
            if v1p.is_file() and name in msplits and (not isinstance(tv, dict) or "v1" not in tv):
                res.fail(f"{MANIFEST}: {name}_versions.v1 missing")
            if isinstance(tv, dict) and "v2" in tv:
                res.fail(f"{MANIFEST}: {name}_versions.v2 listed but {v2p.name} missing")
            continue
        e1, e2 = msplits.get(name), msplits.get(v2n)
        if not v2p.is_file() or not isinstance(e2, dict) or not isinstance(e1, dict) or not v1p.is_file():
            res.fail(f"{v2p.name} and {v1p.name} must both exist and be listed in {MANIFEST}")
            continue
        sha1, sha2 = sha256_file(v1p), sha256_file(v2p)
        if (e2.get("base") or {}).get("sha256") != sha1:
            res.fail(f"{v2p.name}: base sha256 in {MANIFEST} is not the sha256 of {v1p.name} (v1 changed after v2?)")
        want = {"v1": {"file": v1p.name, "sha256": sha1}, "v2": {"file": v2p.name, "sha256": sha2, "base_sha256": sha1}}
        for ver, kv in want.items():
            got = (tv or {}).get(ver) if isinstance(tv, dict) else None
            if not isinstance(got, dict) or any(got.get(k) != v for k, v in kv.items()):
                res.fail(f"{MANIFEST}: {name}_versions.{ver} missing or not {kv}")
        l1, l2 = _lines_by_task(v1p, res), _lines_by_task(v2p, res)
        if l1 is None or l2 is None:
            continue
        missing = sorted(set(l1) - set(l2))
        changed = sorted(t for t in set(l1) & set(l2) if l1[t] != l2[t])
        for t in missing:
            res.fail(f"{v2p.name}: v1 task {t} missing (v2 must be a superset of {v1p.name})")
        for t in changed:
            res.fail(f"{v2p.name}: task {t}'s line differs from {v1p.name} (shared lines byte-identical)")
        only = sorted(set(l2) - set(l1))
        if e2.get("v2_only_task_ids") != only or ((tv or {}).get("v2") or {}).get("v2_only_task_ids") != only:
            res.fail(f"{MANIFEST}: v2_only_task_ids of {v2p.name} do not match the files ({len(only)} v2-only)")
        res.versions[name] = {"v1": len(l1), "v2": len(l2), "v2_only": len(only), "v1_missing_in_v2": len(missing),
                              "v1_lines_changed": len(changed)}  # fmt: skip


def manifest_shape_errors(manifest: Any) -> list[str]:
    """Why `manifest` does not have the shape export_dataset.py writes ([] if it does): the parts the checks index."""
    if not isinstance(manifest, dict):
        return [f"top level is {type(manifest).__name__}, not an object"]
    errs = []
    for k in ("splits", "symlinks", *(f"{v}_versions" for v in VERSIONED_SPLITS)):
        if not isinstance(manifest.get(k, {}), dict):
            errs.append(f"`{k}` is not an object")
    for k in VERSIONED_SPLITS:
        tv = manifest.get(f"{k}_versions")
        for ver, v in tv.items() if isinstance(tv, dict) else ():
            if not isinstance(v, dict):
                errs.append(f"`{k}_versions.{ver}` is not an object")
    splits = manifest.get("splits")
    for name, e in splits.items() if isinstance(splits, dict) else ():
        if not isinstance(e, dict):
            errs.append(f"splits.{name} is not an object")
            continue
        for k, typ in (("images", dict), ("base", dict), ("shards", list), ("excluded_task_ids", list), ("file", str)):
            if e.get(k) is not None and not isinstance(e[k], typ):
                errs.append(f"splits.{name}.{k} is not {'an object' if typ is dict else f'a {typ.__name__}'}")
        if isinstance(e.get("shards"), list) and not all(isinstance(x, dict) for x in e["shards"]):
            errs.append(f"splits.{name}.shards: an entry is not an object")
        if isinstance(e.get("excluded_task_ids"), list) and not all(isinstance(x, str) for x in e["excluded_task_ids"]):
            errs.append(f"splits.{name}.excluded_task_ids: an entry is not a string")
    return errs


def check_files(out: Path, res: Result) -> dict[str, Any]:
    """Manifest, sha256 / line counts and the train_sft symlink."""
    man_path = out / MANIFEST
    manifest: dict[str, Any] = {}
    if not man_path.is_file():
        res.fail(f"{MANIFEST} missing in {out}")
    else:
        try:
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise UsageError(f"{man_path}: unusable: {type(e).__name__}: {e}") from e
        bad = manifest_shape_errors(manifest)
        if bad:
            raise UsageError(f"{man_path}: not an export_dataset.py manifest: {'; '.join(bad)}")
    msplits = manifest.get("splits", {}) if isinstance(manifest, dict) else {}
    files = {p.stem: p for p in split_files(out)}
    listed: dict[str, set[str]] = {}
    for name, entry in msplits.items():
        p = out / str(entry.get("file", f"{name}.jsonl"))
        if not p.is_file():
            res.fail(f"manifest split {name!r}: {p.name} missing")
            continue
        if entry.get("sha256") != sha256_file(p):
            res.fail(f"{p.name}: sha256 differs from the manifest (edited after export?)")
        with open(p, "rb") as f:
            lines = sum(1 for _ in f)
        if entry.get("lines") != lines:
            res.fail(f"{p.name}: {lines} lines, manifest says {entry.get('lines')}")
        img_dir = str((entry.get("images") or {}).get("dir") or f"images/{name}")
        listed.setdefault(img_dir, set()).update(check_image_hashes(out, name, entry, res))
    for img_dir, names in sorted(listed.items()):
        d = out / img_dir
        for n in sorted({q.name for q in d.iterdir()} - names if d.is_dir() else ()):
            res.fail(f"{img_dir}/{n}: in no split's {IMAGE_HASHES} (not written by export_dataset.py)")
    check_versions(out, manifest, res)
    for name, entry in msplits.items():
        sh = entry.get("shards") or []
        if (entry.get("record_split") or name) in SHARDED_SPLITS:
            if not sh:
                res.fail(f"manifest split {name!r}: no shard provenance (merge.json shards with host.txt)")
            for s in sh:
                if not s.get("host") or not s.get("cpu_class"):
                    res.fail(f"manifest split {name!r}: shard {s.get('shard')} has no host.txt / CPU class")
            if entry.get("records_unmapped_to_shards"):
                res.fail(
                    f"manifest split {name!r}: {entry['records_unmapped_to_shards']} records map to no listed shard"
                )
        elif not entry.get("generation_host"):
            res.fail(f"manifest split {name!r}: no generation_host / shard provenance")
    for name in sorted(set(files) - set(msplits)):
        res.fail(f"{name}.jsonl is not in {MANIFEST} (not written by export_dataset.py?)")
    for link, target in SYMLINKS.items():
        lp, tp = out / link, out / target
        if not tp.exists():
            if lp.exists() or lp.is_symlink():
                res.fail(f"{link} present but {target} missing")
            continue
        if not lp.is_symlink():
            res.fail(f"{link} must be a symlink to {target}" + (" (it is a regular file)" if lp.exists() else ""))
        elif not lp.exists() or lp.resolve() != tp.resolve():
            res.fail(f"{link} -> {os.readlink(lp)} does not resolve to {target}")
    if not files:
        res.fail(f"no split files (*.jsonl) in {out}")
    return manifest


def check_records(
    out: Path,
    res: Result,
    manifest: dict[str, Any],
    verifier_version: str,
    path_map: list[tuple[str, str]],
) -> None:
    catalog = default_catalog()
    task_ids: dict[str, list[tuple[str, str]]] = {}  # task_id -> [(location, file stem)], one per file
    scene_split: dict[str, str] = {}
    excluded: dict[str, str] = {}
    for name, entry in (manifest.get("splits") or {}).items():
        for t in entry.get("excluded_task_ids") or []:
            excluded[t] = name
    for path in split_files(out):
        name = path.stem
        recs: list[dict[str, Any]] = []
        counts: Counter[str] = Counter()
        entry = (manifest.get("splits") or {}).get(name) or {}
        want = entry.get("record_split") or record_split(name)
        img_split = Path(str((entry.get("images") or {}).get("dir") or f"images/{base_split(name)}")).name
        if want not in SPLIT_BLOCK:
            res.warnings.append(f"{path.name}: split name {name!r} is not a known split; scene-id block not checked")
        with open(path, "rb") as f:
            for ln, raw in enumerate(f, 1):
                where = f"{path.name}:{ln}"
                try:
                    rec = json.loads(raw.decode("utf-8"))
                except UnicodeDecodeError as e:
                    res.fail(f"{where}: not UTF-8: {e}")
                    continue
                except json.JSONDecodeError as e:
                    res.fail(f"{where}: invalid JSON: {e}")
                    continue
                tid = rec.get("task_id") if isinstance(rec, dict) else None
                where = f"{where} {tid}"
                for e in record_errors(rec, name, verifier_version, catalog, want):
                    res.fail(f"{where}: {e}")
                if not isinstance(rec, dict):
                    continue
                seen = task_ids.setdefault(str(tid), [])
                for loc, other in seen:
                    if other == name:
                        res.fail(f"{where}: task_id twice in {path.name} (also at {loc})")
                    elif not _v1_v2_pair(other, name):
                        res.fail(f"{where}: task_id also at {loc}")
                if all(other != name for _, other in seen):
                    seen.append((f"{path.name}:{ln}", name))
                if tid in excluded:
                    res.fail(f"{where}: task_id is in {excluded[tid]}'s excluded.jsonl (null label) and was exported")
                sid = rec.get("scene_id")
                group = base_split(name)  # train and train_v2 are one split for scene overlap
                if sid in scene_split and scene_split[sid] != group:
                    res.fail(f"{where}: scene_id {sid} also in split {scene_split[sid]!r}")
                scene_split.setdefault(str(sid), group)
                for msg in _image_checks(rec, img_split, path_map, out):
                    res.fail(f"{where}: {msg}")
                counts[f"{rec.get('family')}|{rec.get('difficulty') or '-'}|{rec.get('label')}"] += 1
                recs.append(rec)
        res.records[name] = recs
        res.counts[name] = counts
        res.sources[name] = Counter(str(r.get("instruction_source")) for r in recs)
        if not recs:
            res.fail(f"{path.name}: 0 records (an exported split must not be empty: a bad merge / partial export?)")
        elif (base_split(name) in VERSIONED_SPLITS or base_split(name) in REQUIRED_SPLITS) and not any(
            r.get("label") == "feasible" for r in recs
        ):
            res.fail(
                f"{path.name}: no feasible records ({len(recs)} records): no witness to train on or re-verify (bad merge?)"
            )


def _v1_v2_pair(a: str, b: str) -> bool:
    """True for the file stems {X, X_v2} of a versioned split X."""
    return any({a, b} == {v, f"{v}_v2"} for v in VERSIONED_SPLITS)


def _image_checks(rec: dict[str, Any], name: str, path_map: list[tuple[str, str]], out: Path) -> list[str]:
    paths = rec.get("image_paths")
    if not isinstance(paths, dict):
        return ["image_paths missing"]
    errs = []
    for v in VIEWS:
        p = paths.get(v)
        if not isinstance(p, str) or not p:
            errs.append(f"image_paths.{v} missing")
            continue
        if not os.path.isabs(p):
            errs.append(f"image_paths.{v} {p!r} is not absolute")
        want = f"/images/{name}/{rec.get('task_id')}_{v}.jpg"
        if not p.endswith(want):
            errs.append(f"image_paths.{v} {p!r} does not end in {want!r}")
        local = map_path(p, path_map)
        e = image_error(local)
        if e:
            errs.append(e)
        copy = out / "images" / name / f"{rec.get('task_id')}_{v}.jpg"
        if local.resolve() != copy.resolve():
            errs.append(f"image_paths.{v} {p!r} -> {local} is not the hashed copy {copy} (wrong --path-map?)")
    return errs


# --- re-verification on the real backend ----------------------------------------------------------------------------


def _feasible_witnesses(recs: list[dict[str, Any]]) -> dict[str, str]:
    """{task_id: scene_id} of the feasible records with a witness plan."""
    return {
        r["task_id"]: str(r.get("scene_id"))
        for r in recs
        if r.get("label") == "feasible"
        and isinstance(r.get("task_id"), str)
        and isinstance(r.get("witness_plan"), dict)
        and r["witness_plan"].get("plan")
    }


def reverify_sample(records: dict[str, list[dict[str, Any]]], frac: float, seed: int) -> dict[str, list[str]]:
    """Per split (sorted names): sorted task ids of a seeded sample of k = max(1, ceil(frac x feasible)) feasible tasks
    (capped at the feasible count; [] for a split without feasible tasks).
    """
    out: dict[str, list[str]] = {}
    used_ids: set[str] = set()
    used_scenes: set[str] = set()
    for name in sorted(records):
        feas = _feasible_witnesses(records[name])
        ids = sorted(feas)
        if not ids:
            out[name] = []
            continue
        k = min(len(ids), max(1, math.ceil(frac * len(ids) - 1e-9)))
        order = random.Random(f"{seed}:{name}").sample(ids, len(ids))
        chosen: list[str] = []
        for pass_ in range(3):  # 0: new task of a new scene; 1: new task; 2: any task
            for t in order:
                if len(chosen) == k:
                    break
                if t in chosen or (pass_ < 2 and t in used_ids) or (pass_ == 0 and feas[t] in used_scenes):
                    continue
                chosen.append(t)
                used_scenes.add(feas[t])
        used_ids.update(chosen)
        out[name] = sorted(chosen)
    return out


def rollout_problems(rollout: dict[str, Any], n_moves: int, verifier_version: str) -> list[str]:
    """Why a witness rollout is not every action passing with the goal holding ([] if it is)."""
    p = []
    if rollout.get("verifier_version") != verifier_version:
        p.append(f"verifier_version {rollout.get('verifier_version')!r} != {verifier_version!r}")
    if not rollout.get("parse_ok"):
        p.append(f"parse error {rollout.get('parse_error')!r}")
    if rollout.get("refused"):
        p.append("verified as a refusal")
    acts = rollout.get("actions") or []
    for a in acts:
        if a.get("outcome") != "pass":
            p.append(
                f"action {a.get('index')}: {a.get('outcome')} {a.get('reason_code')} ({str(a.get('reason'))[:120]})"
            )
    if len(acts) != n_moves or rollout.get("executed_prefix") != n_moves:
        p.append(f"executed {rollout.get('executed_prefix')} of {n_moves} moves")
    if not rollout.get("goal_met"):
        p.append("goal does not hold after the witness")
    return p


def _budget_exhausted(rollout: dict[str, Any]) -> bool:
    return any(
        a.get("outcome") == "unresolved" and a.get("reason_code") == "budget_exhausted"
        for a in rollout.get("actions") or []
    )


def ros_domains_in_use() -> set[int]:
    """ROS_DOMAIN_IDs of the MoveIt workers running on this host that we can see (best effort, /proc)."""
    used: set[int] = set()
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if b"ptw_moveit_worker" not in (d / "cmdline").read_bytes():
                continue
            for kv in (d / "environ").read_bytes().split(b"\0"):
                if kv.startswith(b"ROS_DOMAIN_ID="):
                    used.add(int(kv.split(b"=", 1)[1]))
        except (OSError, ValueError):
            continue
    return used


class Pool:
    """A fresh MoveIt pool (empty verdict cache, own IK memo dir) for the re-verification; stop() ends it."""

    def __init__(self, workers: int, work_dir: Path, domain_base: int = 80, start_timeout_s: float = 600.0) -> None:
        busy = sorted(ros_domains_in_use() & {(domain_base + i) % 102 for i in range(workers)})
        if busy:
            raise RuntimeError(f"ROS_DOMAIN_ID {busy} already used by running MoveIt workers (another pool on this "
                               f"host); pick a free --domain-base")  # fmt: skip
        self.work_dir = work_dir
        self.socket = str(work_dir / "pool.sock")
        self.log = work_dir / "pool.log"
        (work_dir / "ik").mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "ptw.verifier.cli", "serve", "--workers", str(workers), "--socket", self.socket,
               "--cache", str(work_dir / "verdicts.jsonl"), "--ik-cache-dir", str(work_dir / "ik"),
               "--work-dir", str(work_dir / "pool"), "--domain-base", str(domain_base)]  # fmt: skip
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        self._logf = open(self.log, "wb")  # noqa: SIM115 - closed in stop()
        self.proc = subprocess.Popen(cmd, stdout=self._logf, stderr=subprocess.STDOUT, env=env, cwd=str(REPO),
                                     start_new_session=True)  # fmt: skip
        self.version = self._wait(start_timeout_s)

    def _wait(self, timeout_s: float) -> str:
        from ptw.backends.moveit_client import MoveItBackend

        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"pool exited with {self.proc.returncode}; log {self.log}:\n{self._tail()}")
            if Path(self.socket).exists():
                try:
                    with MoveItBackend(self.socket, timeout_s=10.0, connect_retry_s=1.0) as b:
                        return b.version()
                except Exception:  # noqa: BLE001 - not ready yet
                    pass
            time.sleep(2.0)
        self.stop()
        raise RuntimeError(f"pool not ready after {timeout_s:.0f} s; log {self.log}:\n{self._tail()}")

    def _tail(self) -> str:
        try:
            return self.log.read_text(errors="replace")[-3000:]
        except OSError:
            return ""

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(10)
        self._logf.close()


def reverify(
    records: dict[str, list[dict[str, Any]]],
    sample: dict[str, list[str]],
    socket_path: str,
    verifier_version: str,
    clients: int,
    recheck_s: float,
    default_s: float | None = None,
) -> dict[str, Any]:
    """Verify each sampled witness through the pool's verify_plan (ptw.verifier.sequential) from the record's initial scene
    and goal.
    """
    from ptw.backends.moveit_client import MoveItBackend

    by_id = {str(r.get("task_id")): (name, r) for name, rs in sorted(records.items()) for r in rs}
    local = threading.local()

    def client() -> MoveItBackend:
        if not hasattr(local, "b"):
            local.b = MoveItBackend(socket_path, timeout_s=120.0, pool_timeout_s=None)
        return local.b

    def verdict(ro: dict[str, Any], budget_s: float | None, n: int) -> dict[str, Any]:
        acts = ro.get("actions") or []
        return {"budget_s": budget_s, "outcomes": [a.get("outcome") for a in acts],
                "reason_codes": [a.get("reason_code") for a in acts], "goal_met": bool(ro.get("goal_met")),
                "problems": rollout_problems(ro, n, verifier_version)}  # fmt: skip

    def one(tid: str) -> dict[str, Any]:
        name, rec = by_id[tid]
        n = len(rec["witness_plan"]["plan"])
        t0 = time.perf_counter()
        entry: dict[str, Any] = {"task_id": tid, "split": name, "family": rec.get("family"),
                                 "difficulty": rec.get("difficulty"), "moves": n}  # fmt: skip
        try:
            ro = client().verify_plan(scene_of(rec), rec["goal"], rec["witness_plan"], tid)
            entry["default_budget"] = verdict(ro, default_s, n)
            if _budget_exhausted(ro):
                ro = client().verify_plan(scene_of(rec), rec["goal"], rec["witness_plan"], tid,
                                          budget={"mtc_max_seconds": recheck_s})  # fmt: skip
                entry["recheck"] = verdict(ro, recheck_s, n)
                entry["recheck_budget_s"] = recheck_s
            final = entry.get("recheck") or entry["default_budget"]
            entry["outcomes"], entry["reason_codes"] = final["outcomes"], final["reason_codes"]
            entry["goal_met"], entry["problems"] = final["goal_met"], final["problems"]
        except Exception as e:  # noqa: BLE001
            entry["problems"] = [f"error: {type(e).__name__}: {e}"]
        entry["ok"] = not entry["problems"]
        entry["time_s"] = round(time.perf_counter() - t0, 2)
        return entry

    owners: dict[str, list[str]] = {}
    for name in sorted(sample):
        for t in sample[name]:
            owners.setdefault(t, []).append(name)
    ids = list(owners)  # each task id verified once, even if two splits (train / train_v2) sampled it
    with cf.ThreadPoolExecutor(max_workers=max(1, clients)) as ex:
        results = list(ex.map(one, ids))
    for r in results:
        r["sampled_in"] = owners[r["task_id"]]
    return {
        "status": "done",
        "backend_version": verifier_version,
        "sampled": {k: len(v) for k, v in sample.items()},
        "verified": len(results),
        "passed": sum(r["ok"] for r in results),
        "failed": sum(not r["ok"] for r in results),
        "rechecked": sum("recheck_budget_s" in r for r in results),
        "results": results,
    }


# --- reporting -------------------------------------------------------------------------------------------------------


def _cert_type(rec: dict[str, Any]) -> Any:
    c = rec.get("certificate")
    return c.get("type") if isinstance(c, dict) else None


def counts_table(counts: dict[str, Counter[str]]) -> str:
    rows = [("split", "family", "difficulty", "label", "n")]
    for name in sorted(counts):
        for key in sorted(counts[name]):
            parts = key.split("|")
            fam, diff, lab = parts if len(parts) == 3 else (key, "?", "?")
            rows.append((name, fam, diff, lab, str(counts[name][key])))
        rows.append((name, "TOTAL", "", "", str(sum(counts[name].values()))))
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    return "\n".join("  ".join(c.ljust(w[i]) if i < 4 else c.rjust(w[i]) for i, c in enumerate(r)) for r in rows)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="validate_dataset.py", description="validate an exported dataset")
    ap.add_argument("out", type=Path, help="exported dataset directory (manifest.json, <split>.jsonl, images/)")
    ap.add_argument("--path-map", action="append", default=[], metavar="ROOT=LOCAL",
                    help="read image paths under ROOT from LOCAL instead (repeatable)")  # fmt: skip
    ap.add_argument("--verifier-version", default=DEFAULT_VERIFIER_VERSION)
    ap.add_argument("--reverify-frac", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="MoveIt workers of the re-verification pool")
    ap.add_argument("--clients", type=int, default=None, help="concurrent re-verify requests (default 2 x workers)")
    pool_src = ap.add_mutually_exclusive_group()
    pool_src.add_argument("--socket", default=None, help="reuse a running MoveIt pool instead of starting one")
    ap.add_argument("--domain-base", type=int, default=80,
                    help="ROS_DOMAIN_ID of the fresh pool's worker 0 (must not overlap other pools)")  # fmt: skip
    pool_src.add_argument("--work-dir", type=Path, default=None, help="re-verify pool work dir (default: a temp dir)")
    ap.add_argument("--no-reverify", action="store_true", help="file-level checks only (no re-verification)")
    ap.add_argument("--backend", choices=("moveit",), default="moveit", help="re-verify backend (never the stub)")
    ap.add_argument("--report", type=Path, default=None, help="JSON report path")
    return ap


POOL_STAT_KEYS = ("requests", "computed", "cache_hits", "cache_misses", "cache_size", "singleflight_joins")


def _pool_stats(sock: str) -> dict[str, Any]:
    from ptw.backends.moveit_client import MoveItBackend

    with MoveItBackend(sock, timeout_s=30.0) as b:
        st = b.stats()
    return {k: st.get(k) for k in POOL_STAT_KEYS}


def check_work_dir(wd: Path) -> None:
    """Raise UsageError if `wd` cannot be a FRESH pool's work dir: it already holds a verdict cache or an IK memo."""
    if wd.exists() and not wd.is_dir():
        raise UsageError(f"--work-dir {wd} is not a directory")
    if (wd / "verdicts.jsonl").exists():
        raise UsageError(f"--work-dir {wd} already has verdicts.jsonl: a warm verdict cache is not a fresh pool; "
                         f"use a new, empty directory")  # fmt: skip
    ik = wd / "ik"
    if ik.exists() and (not ik.is_dir() or any(ik.iterdir())):
        raise UsageError(f"--work-dir {wd}: ik/ is not empty (an IK memo from an earlier pool); use a new, empty "
                         f"directory")  # fmt: skip


def stale_hits(hits: int | None, cache_size_at_start: Any, fresh_pool: bool) -> int | None:
    """Verdict-cache hits on keys that existed BEFORE the run."""
    if not isinstance(hits, int):
        return None
    if fresh_pool and cache_size_at_start == 0:
        return 0
    return hits


def cache_file_audit(
    path: Path, t_start: float, cache_size_after: Any, computed: Any = None, hits: Any = None
) -> dict[str, Any]:
    """Positive evidence that a fresh pool recomputed everything: every verdict in its cache file (VerdictCache JSONL, `t`
    rounded to ms) was stored at or after `t_start`, the file holds as many keys as the pool reports, and the pool's
    counters agree: it cannot store more verdicts than it computed, and a cache hit needs a stored verdict.
    """
    out: dict[str, Any] = {"path": str(path), "entries": 0, "before_start": 0, "unreadable": 0,
                           "cache_size_after": cache_size_after, "problem": None}  # fmt: skip
    keys: set[str] = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                t, key = float(rec["t"]), str(rec["key"])
            except (ValueError, KeyError, TypeError):
                out["unreadable"] += 1
                continue
            out["entries"] += 1
            keys.add(key)
            if t < round(t_start, 3) - 0.001:
                out["before_start"] += 1
    out["distinct_keys"] = len(keys)
    if out["before_start"]:
        out["problem"] = f"{out['before_start']} verdicts stored before the run started"
    elif out["unreadable"]:
        out["problem"] = f"{out['unreadable']} unreadable lines in {path.name}"
    elif not isinstance(cache_size_after, int):
        out["problem"] = "pool cache size after the run unavailable"
    elif len(keys) != cache_size_after:
        out["problem"] = f"{len(keys)} keys in {path.name} != pool cache size {cache_size_after}"
    elif not isinstance(computed, int) or cache_size_after > computed:
        out["problem"] = f"pool cache size {cache_size_after} > verdicts computed in this run {computed}"
    elif isinstance(hits, int) and hits > 0 and cache_size_after == 0:
        out["problem"] = f"{hits} cache hits but the pool's cache is empty"
    out["all_from_run"] = out["problem"] is None
    return out


def run_reverify(a: argparse.Namespace, res: Result) -> None:
    sample = reverify_sample(res.records, a.reverify_frac, a.seed)
    for name in sorted(res.records):
        n_feas = len(_feasible_witnesses(res.records[name]))
        if n_feas and not sample.get(name):
            res.fail(f"re-verify: split {name!r} has {n_feas} feasible records but 0 sampled")
        elif not n_feas:
            res.warnings.append(f"{name}: no feasible task to re-verify")
    if not any(sample.values()):
        res.fail("re-verify: no feasible witness in any split")
        res.reverify = {"status": "nothing_to_verify"}
        return
    budget = load_verifier_config()["budget"]
    recheck_s = float(budget["recheck_seconds"])
    default_s = float(budget["mtc_max_seconds"]) if "mtc_max_seconds" in budget else None
    pool = None
    where: dict[str, Any] = {"work_dir": None, "socket": a.socket}
    try:
        if a.socket:
            sock = a.socket
        else:
            wd = (a.work_dir or Path(tempfile.mkdtemp(prefix="ptw_t9_reverify_"))).resolve()
            check_work_dir(wd)
            wd.mkdir(parents=True, exist_ok=True)
            where["work_dir"] = str(wd)
            print(f"\nre-verify: starting a fresh {a.workers}-worker MoveIt pool in {wd} ...", flush=True)
            pool = Pool(a.workers, wd, a.domain_base)
            sock = pool.socket
            where["socket"] = sock
        from ptw.backends.moveit_client import MoveItBackend

        with MoveItBackend(sock, timeout_s=30.0) as b:
            v = b.version()
        if v.startswith(STUB_PREFIX) or v != a.verifier_version:
            res.fail(f"re-verify backend version {v!r} != {a.verifier_version!r} (the stub is never allowed)")
            res.reverify = {"status": "refused", "backend_version": v, **where}
            return
        t_start = time.time()  # every verdict the fresh pool stores from here on is stamped t >= t_start
        try:
            st0: dict[str, Any] | None = _pool_stats(sock)
        except Exception as e:  # noqa: BLE001 - reported; passed needs the counts
            st0 = None
            res.warnings.append(f"re-verify: pool stats unavailable before the run: {type(e).__name__}: {e}")
        n = sum(len(x) for x in sample.values())
        print(f"re-verify: {n} witnesses on backend {v} ({a.clients or 2 * a.workers} clients) ...", flush=True)
        res.reverify = reverify(res.records, sample, sock, a.verifier_version, a.clients or 2 * a.workers, recheck_s,
                               default_s)  # fmt: skip
        res.reverify.update(seed=a.seed, frac=a.reverify_frac, fresh_pool=pool is not None, **where)
        try:
            st1: dict[str, Any] | None = _pool_stats(sock)
        except Exception as e:  # noqa: BLE001
            st1 = None
            res.warnings.append(f"re-verify: pool stats unavailable after the run: {type(e).__name__}: {e}")
        hits = None
        if st0 and st1 and isinstance(st0.get("cache_hits"), int) and isinstance(st1.get("cache_hits"), int):
            # a fresh pool: every hit since it started (0 before the run); a reused pool: the hits of this run
            hits = st1["cache_hits"] if pool is not None else st1["cache_hits"] - st0["cache_hits"]
        res.reverify["pool_stats"] = {"before": st0, "after": st1}
        res.reverify["cache_hits"] = hits
        size0 = (st0 or {}).get("cache_size")
        res.reverify["cache_size_at_start"] = size0
        stale = stale_hits(hits, size0, pool is not None)
        res.reverify["stale_cache_hits"] = stale
        res.reverify["intra_run_cache_hits"] = hits - stale if isinstance(hits, int) and stale is not None else None
        if pool is not None:
            audit = cache_file_audit(Path(where["work_dir"]) / "verdicts.jsonl", t_start, (st1 or {}).get("cache_size"),
                                     (st1 or {}).get("computed"), hits)  # fmt: skip
            res.reverify["cache_file"] = audit
            res.reverify["verdicts_all_from_run"] = audit["all_from_run"]
        else:
            res.reverify["verdicts_all_from_run"] = None
        print(f"re-verify: verdict-cache hits {hits} (stale {res.reverify['stale_cache_hits']}, intra-run "
              f"{res.reverify['intra_run_cache_hits']}), cache size at start {size0}, every cached verdict from this "
              f"run: {res.reverify['verdicts_all_from_run']} (pool stats before {st0}, after {st1})")  # fmt: skip
        for r in res.reverify["results"]:
            extra = ""
            if "recheck" in r:
                codes = sorted({c for c in r["default_budget"]["reason_codes"] if c})
                extra = f" (default budget: {codes}; whole-plan recheck at {r['recheck_budget_s']:.0f} s)"
            print(f"  {'PASS' if r['ok'] else 'FAIL'} {r['split']} {r['task_id']} {r['difficulty']} {r['moves']} moves "
                  f"{r['time_s']} s{extra}" + ("" if r["ok"] else f": {'; '.join(r['problems'])}"))  # fmt: skip
            if not r["ok"]:
                res.fail(f"re-verify {r['split']} {r['task_id']}: {'; '.join(r['problems'])}")
    except UsageError:
        raise
    except Exception as e:  # noqa: BLE001
        res.fail(f"re-verify could not run: {type(e).__name__}: {e}")
        res.reverify = {"status": "error", "error": str(e), **where}
    finally:
        if pool is not None:
            pool.stop()


def overall_verdict(res: Result, no_reverify: bool) -> tuple[bool, str]:
    """(passed, why): evidence needs every check passing AND the re-verification done on a FRESH pool (empty verdict cache
    and IK memo) with every sampled witness passing, 0 STALE verdict-cache hits, every cached verdict from this run, and
    dev + train present.
    """
    rv = res.reverify
    if no_reverify:
        return False, "NOT EVIDENCE (re-verify skipped)" if res.ok else "FAIL"
    if rv.get("status") != "done":
        return False, f"FAIL (re-verify {rv.get('status')})"
    n = rv.get("verified", sum((rv.get("sampled") or {}).values()))
    if not res.ok or rv.get("failed") or not n or rv.get("passed") != n:
        return False, "FAIL"
    if not rv.get("fresh_pool"):
        return False, "NOT EVIDENCE (reused pool)"
    missing = [s for s in REQUIRED_SPLITS if s not in res.records]
    if missing:
        return False, f"NOT EVIDENCE (no {' / '.join(missing)} split: needs {' and '.join(REQUIRED_SPLITS)})"
    if rv.get("cache_hits") is None:
        return False, "NOT EVIDENCE (pool cache-hit count unavailable)"
    if rv.get("cache_size_at_start"):
        return False, f"NOT EVIDENCE (verdict cache held {rv['cache_size_at_start']} entries at the start)"
    stale = rv.get("stale_cache_hits", rv["cache_hits"])
    if stale is None:
        return False, "NOT EVIDENCE (stale verdict-cache hits unknown)"
    if stale:
        return False, f"NOT EVIDENCE ({stale} stale verdict-cache hits: not every verdict was recomputed)"
    if rv.get("verdicts_all_from_run") is not True:
        why = (rv.get("cache_file") or {}).get("problem") or "not checked"
        return False, f"NOT EVIDENCE (the pool's verdict cache is not all from this run: {why})"
    return True, "PASS"


METHOD = (
    "File checks: manifest sha256 / line counts per split file, every image's sha256 against the manifest-listed "
    "provenance/<split>/images.sha256, shard provenance, train_sft.jsonl symlink. Record checks: "
    "task-record schema and field order, verifier_version, labels, certificates, witness grammar, splits, images "
    "(512 x 512 JPEG, resolving to the hashed copy). Re-verify: a seeded sample of ceil(frac x feasible) feasible "
    "witnesses per split (at least 1) is verified on the real MoveIt backend from the record's initial scene at the "
    "default MTC budget (budget.mtc_max_seconds); every action must pass and the goal must hold. Recheck: a "
    "witness with an unresolved budget_exhausted action at the default budget is verified again as a WHOLE plan "
    "from the initial scene at budget.recheck_seconds (60 s), and that verdict counts; both verdicts are recorded "
    "per sample (default_budget, recheck). passed requires ok AND the re-verify done on a fresh pool (empty "
    "verdict cache and IK memo, fresh_pool true; --work-dir must not hold verdicts.jsonl or a non-empty ik/) with "
    "every sample passing, 0 stale verdict-cache hits (hits on keys that existed before the run; intra-run hits "
    "on a (state, action) repeated within this run are reported, not stale), every verdict in the pool's cache "
    "file timestamped after the run started, and both dev and train present; the sample takes "
    "max(1, ceil(frac x feasible)) per split with feasible records, preferring unsampled scenes, each task id "
    "verified once. --socket (reused pool) and --no-reverify runs never pass."
)


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    out: Path = a.out
    res = Result()
    t0 = time.time()
    try:
        try:
            path_map = parse_path_map(a.path_map)
        except ValueError as e:
            raise UsageError(str(e)) from e
        if not out.is_dir():
            raise UsageError(f"{out} is not a directory")
        if not a.no_reverify and not 0 < a.reverify_frac <= 1:
            raise UsageError(f"--reverify-frac {a.reverify_frac}: must be in (0, 1]")
        if a.work_dir is not None:
            check_work_dir(a.work_dir)
        manifest = check_files(out, res)
        if manifest.get("verifier_version") not in (None, a.verifier_version):
            res.fail(f"{MANIFEST}: verifier_version {manifest.get('verifier_version')!r} != {a.verifier_version!r}")
        check_records(out, res, manifest, a.verifier_version, path_map)
        print(counts_table(res.counts))
        if HUMAN_SPLIT in res.sources:
            br = ", ".join(f"{k} {n}" for k, n in sorted(res.sources[HUMAN_SPLIT].items()))
            print(f"{HUMAN_SPLIT} instruction_source: {br or 'none'}")
        if a.no_reverify:
            res.reverify = {"status": "SKIPPED (--no-reverify): file-level validation only"}
        else:
            run_reverify(a, res)
    except (UsageError, UnicodeDecodeError, OSError) as e:
        print(f"error: validate_dataset: {type(e).__name__}: {e}" if not isinstance(e, UsageError)
              else f"error: validate_dataset: {e}", file=sys.stderr)  # fmt: skip
        return 2
    passed, verdict_why = overall_verdict(res, a.no_reverify)
    report = {
        "ok": res.ok,
        "pass": passed,
        "verdict": verdict_why,
        "out": str(out.resolve()),
        "verifier_version": a.verifier_version,
        "path_map": dict(path_map),
        "work_dir": res.reverify.get("work_dir"),
        "cache_hits": res.reverify.get("cache_hits"),
        "stale_cache_hits": res.reverify.get("stale_cache_hits"),
        "intra_run_cache_hits": res.reverify.get("intra_run_cache_hits"),
        "verdicts_all_from_run": res.reverify.get("verdicts_all_from_run"),
        "method": METHOD,
        "counts": {k: dict(sorted(v.items())) for k, v in sorted(res.counts.items())},
        "totals": {k: sum(v.values()) for k, v in sorted(res.counts.items())},
        "refusal_by_certificate": {
            k: dict(
                Counter(
                    f"{_cert_type(r)}->{r.get('refusal_reason')}"
                    for r in res.records[k]
                    if r.get("label") == "infeasible"
                )
            )  # fmt: skip
            for k in sorted(res.records)
        },
        "image_hashes": res.image_hashes,
        "train_versions": res.versions,
        "instruction_sources": {k: dict(sorted(v.items())) for k, v in sorted(res.sources.items())},
        "reverify": res.reverify,
        "failures": res.failures,
        "warnings": res.warnings,
        "wall_s": round(time.time() - t0, 1),
    }
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    for w in res.warnings:
        print(f"warning: {w}")
    if res.failures:
        print(f"\nvalidate_dataset: FAILED: {len(res.failures)} failure(s)", file=sys.stderr)
        for f in res.failures[:200]:
            print(f"  {f}", file=sys.stderr)
        if len(res.failures) > 200:
            print(f"  ... {len(res.failures) - 200} more (see --report)", file=sys.stderr)
    else:
        status = "OK (file-level only; re-verify SKIPPED)" if a.no_reverify else "OK"
        n_img = sum(v["listed"] for v in res.image_hashes.values())
        print(f"\nvalidate_dataset: {status}: {sum(report['totals'].values())} records in {len(res.counts)} splits, "
              f"{n_img} image sha256s checked")  # fmt: skip
    bar = "=" * 78 if passed else "!" * 78
    print(f"\n{bar}\n{verdict_why}" + ("" if passed else "  (pass=false in the report)") + f"\n{bar}")
    if a.no_reverify:
        print(
            "!! RE-VERIFICATION SKIPPED (--no-reverify): witnesses were NOT re-verified on the MoveIt backend.\n"
            "!! File-level check only; this run does not pass."
        )
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
