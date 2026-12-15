"""Export one generated split into the dataset layout: tasks JSONL, images and a manifest.

python scripts/export_dataset.py --split NAME --src RUN_DIR --out DATA [--path-root ROOT]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import validate_dataset as vd  # noqa: E402

FORMAT = "ptw-t9-export-v1"
INSTRUCTIONS_PROVENANCE = "instructions.jsonl"
INSTRUCTION_FIELDS = ("task_id", "instruction", "instruction_source", "instruction_author", "checker")
DEFAULT_HOST = "single host"
PROVENANCE_FILES = ("yield.json", "merge.json", "render.json")


class ExportError(Exception):
    """Exit 2: unusable input or output (not a record problem)."""


# --- inputs -----------------------------------------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[tuple[str, dict[str, Any]]]:
    """(raw line, parsed record) per non-empty line."""
    out = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                out.append((line, json.loads(line)))
            except json.JSONDecodeError as e:
                raise ExportError(f"{path}:{ln}: invalid JSON: {e}") from e
    return out


def parse_host_txt(text: str) -> dict[str, Any]:
    """slurm/datagen_array.sbatch's host.txt: 'host H', lscpu 'Model name:' / 'CPU(s):', 'flags: [no-]avx512', 'job J array
    A'.
    """
    info: dict[str, Any] = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("host "):
            info["host"] = s[5:].strip()
        elif s.startswith("Model name:"):
            info["cpu_model"] = s.split(":", 1)[1].strip()
        elif s.startswith("CPU(s):"):
            with contextlib.suppress(ValueError):
                info["cpus"] = int(s.split(":", 1)[1].strip())
        elif s.startswith("flags:"):
            info["avx512"] = s.split(":", 1)[1].strip() == "avx512"
        elif s.startswith("job "):
            parts = s.split()
            info["job"] = parts[1] if len(parts) > 1 else None
            if len(parts) > 3 and parts[2] == "array":
                info["array_index"] = parts[3]
    info["raw"] = text
    return info


def _read_host(host: Path) -> tuple[Path, dict[str, Any]]:
    try:
        return host, parse_host_txt(host.read_text(encoding="utf-8", errors="replace"))
    except OSError as e:
        raise ExportError(f"cannot read {host}: {e}") from e


def collect_hosts(globs: list[str]) -> dict[Path, tuple[Path, dict[str, Any]]]:
    """{resolved shard dir: (host.txt path, parsed)} for every host.txt under the globs."""
    out: dict[Path, tuple[Path, dict[str, Any]]] = {}
    for g in globs:
        matches = sorted(glob.glob(g))
        if not matches:
            print(f"warning: --shard-dirs {g!r} matches nothing", file=sys.stderr)
        for m in matches:
            p = Path(m)
            host = p if p.name == "host.txt" else p / "host.txt"
            if not host.is_file():
                print(f"warning: no host.txt in {p}", file=sys.stderr)
                continue
            out.setdefault(host.parent.resolve(), _read_host(host))
    return out


def cpu_class(info: dict[str, Any] | None) -> str | None:
    """'<cpu model> | avx512=<bool>'."""
    if not info:
        return None
    return f"{info.get('cpu_model')} | avx512={info.get('avx512')}"


def shard_index(name: str, info: dict[str, Any] | None) -> int | None:
    """Shard K of directory `name`: its trailing number (shard_K, train_shard_K, ...), else host.txt `array K`."""
    m = re.search(r"(\d+)$", name)
    arr = (info or {}).get("array_index")
    arr_k = int(arr) if isinstance(arr, str) and arr.isdigit() else None
    if m:
        k = int(m.group(1))
        if arr_k is not None and arr_k != k:
            raise ExportError(f"shard dir {name!r} has index {k} but its host.txt says `array {arr_k}`: wrong host.txt "
                              f"or a renamed shard dir")  # fmt: skip
        return k
    return arr_k


def shard_provenance(
    merge: dict[str, Any] | None,
    hosts: dict[Path, tuple[Path, dict[str, Any]]],
    tasks: list[dict[str, Any]],
    num_shards: int | None = None,
) -> dict[str, Any]:
    """Per merged shard: host / CPU class from `<dir>/host.txt`, else from the --shard-dirs host.txt whose directory has
    the same name (that name must be unique among the merge.json shards and among the --shard-dirs), and its exported
    record count (scene index % num_shards == the shard's index K).
    """
    listed = (merge or {}).get("shards", [])
    if not isinstance(listed, list) or not all(isinstance(s, dict) and isinstance(s.get("dir"), str) for s in listed):
        raise ExportError("merge.json `shards` must be a list of {dir, scenes}")
    names = Counter(Path(s["dir"]).name for s in listed)
    dup = sorted(k for k, c in names.items() if c > 1)
    if dup:
        raise ExportError(f"merge.json lists two shard directories with the same name {dup}: shard identity (and the "
                          f"--shard-dirs match) is ambiguous; rename one shard dir and merge again")  # fmt: skip
    by_name: dict[str, list[Path]] = {}
    for d in hosts:
        by_name.setdefault(d.name, []).append(d)
    n = num_shards
    per_shard: Counter[int] = Counter()
    if n:
        for r in tasks:
            sid = str(r.get("scene_id", ""))
            if sid[1:].isdigit():
                per_shard[(int(sid[1:]) % vd.SPLIT_BLOCK_SIZE) % n] += 1
    shards, missing, used, seen_idx = [], [], set(), {}
    for s in listed:
        d = Path(s["dir"])
        key = d.name
        own = d / "host.txt"
        h = _read_host(own) if own.is_file() else None
        if h is None and key in by_name:
            if len(by_name[key]) > 1:
                raise ExportError(f"--shard-dirs: {len(by_name[key])} host.txt dirs named {key!r} "
                                  f"({sorted(map(str, by_name[key]))}) for shard {d}: ambiguous, pass only one")  # fmt: skip
            h = hosts[by_name[key][0]]
            used.add(by_name[key][0])
        if h is None:
            missing.append(key)
        info = {k: v for k, v in h[1].items() if k != "raw"} if h else None
        idx = shard_index(key, info)
        if idx is not None:
            if idx in seen_idx:
                raise ExportError(f"shards {seen_idx[idx]!r} and {key!r} have the same shard index {idx}")
            seen_idx[idx] = key
            if n and idx >= n:
                raise ExportError(f"shard {key!r} has index {idx} >= --num-shards {n}")
        shards.append({"shard": key, "index": idx, "dir": s["dir"], "scenes": s.get("scenes"),
                       "records": per_shard.get(idx, 0) if idx is not None and n else None,
                       "host_txt": str(h[0]) if h else None, "host": info, "cpu_class": cpu_class(info)})  # fmt: skip
    classes = Counter(s["cpu_class"] for s in shards if s["cpu_class"])
    unmapped = sum(per_shard.values()) - sum(s["records"] or 0 for s in shards) if listed and n else 0
    unmatched = sorted(str(d) for d in hosts if d not in used and d not in {Path(s["dir"]).resolve() for s in listed})
    return {"shards": shards, "num_shards": n or None, "host_missing": missing,
            "host_unmatched": unmatched, "cpu_classes": dict(sorted(classes.items())),
            "records_unmapped_to_shards": unmapped}  # fmt: skip


def git_info() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(vd.REPO), *args], capture_output=True, text=True, check=True,
                                  timeout=20).stdout.strip()  # fmt: skip
        except (OSError, subprocess.SubprocessError):
            return None

    status = git("status", "--porcelain", "--", "scripts/export_dataset.py", "scripts/validate_dataset.py")
    return {"git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "scripts_dirty": None if status is None else bool(status)}  # fmt: skip


# --- export -----------------------------------------------------------------------------------------------------------


def check_source(
    tasks: list[tuple[str, dict[str, Any]]],
    excluded_ids: set[str],
    src: Path,
    name: str,
    verifier_version: str,
    record_split: str,
) -> tuple[list[str], dict[str, dict[str, Path]]]:
    """(refusals "task_id: reason", {task_id: {view: source image}})."""
    catalog = vd.default_catalog()
    refusals: list[str] = []
    images: dict[str, dict[str, Path]] = {}
    seen: set[str] = set()
    for i, (_, rec) in enumerate(tasks, 1):
        tid = str(rec.get("task_id")) if isinstance(rec, dict) else f"<line {i}>"
        errs = vd.record_errors(rec, name, verifier_version, catalog, record_split)
        if isinstance(rec, dict):
            if tid in seen:
                errs.append("duplicate task_id")
            seen.add(tid)
            if tid in excluded_ids:
                errs.append("task_id also in excluded.jsonl")
            paths = rec.get("image_paths") if isinstance(rec.get("image_paths"), dict) else {}
            imgs = {}
            for v in vd.VIEWS:
                p = paths.get(v)
                if not isinstance(p, str) or not p:
                    continue  # reported by the schema check
                if os.path.isabs(p) or ".." in Path(p).parts:
                    errs.append(f"image_paths.{v} {p!r} is not a path relative to the split directory")
                    continue
                f = src / p
                if not f.is_file():
                    errs.append(f"image {f} missing (render the split first: python -m ptw.gen.render_split)")
                imgs[v] = f
            images[tid] = imgs
        refusals += [f"{tid}: {e}" for e in errs]
    return refusals, images


def load_instructions(path: Path) -> list[dict[str, Any]]:
    """The lines of an --instructions file (exit 2 if unreadable or not JSON objects)."""
    try:
        rows = read_jsonl(path)
    except (OSError, UnicodeDecodeError) as e:
        raise ExportError(f"--instructions {path}: {type(e).__name__}: {e}") from e
    out = []
    for i, (_, r) in enumerate(rows, 1):
        if not isinstance(r, dict):
            raise ExportError(f"--instructions {path}: line {i} is not a JSON object")
        out.append(r)
    return out


def checker_accepted(chk: dict[str, Any]) -> bool:
    """A line is usable if the blinded checker recovered the goal (`final_pass: true`), or a human approved an override
    with a reason (`override: {approved_by, reason}`; reported as a checker failure, never as a pass).
    """
    if chk.get("final_pass") is True:
        return True
    ov = chk.get("override")
    return isinstance(ov, dict) and all(isinstance(ov.get(k), str) and ov[k].strip() for k in ("approved_by", "reason"))


def apply_instructions(
    tasks: list[tuple[str, dict[str, Any]]], rows: list[dict[str, Any]]
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """(tasks with the three instruction fields replaced, refusals)."""
    refusals: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(rows, 1):
        tid = str(r.get("task_id"))
        miss = [k for k in INSTRUCTION_FIELDS if k not in r]
        if miss:
            refusals.append(f"instructions line {i} ({tid}): missing {miss}")
        if tid in by_id:
            refusals.append(f"{tid}: more than one instruction")
        by_id.setdefault(tid, r)
        if r.get("instruction_source") != "llm_freeform":
            refusals.append(f"{tid}: instruction_source {r.get('instruction_source')!r} ('llm_freeform')")
        for k in ("instruction", "instruction_author"):
            if not isinstance(r.get(k), str) or not r[k].strip():
                refusals.append(f"{tid}: empty or non-string {k}")
        chk = r.get("checker")
        if not isinstance(chk, dict) or not checker_accepted(chk):
            refusals.append(f"{tid}: checker final_pass is not true and no human-approved override")
    src_ids = [str(rec.get("task_id")) for _, rec in tasks]
    refusals += [f"{t}: task has no instruction" for t in src_ids if t not in by_id]
    refusals += [f"{t}: instruction for a task not in the source" for t in sorted(set(by_id) - set(src_ids))]
    if refusals:
        return tasks, refusals
    out = []
    for _, rec in tasks:
        ov = by_id[str(rec["task_id"])]
        new: dict[str, Any] = {}
        for k, v in rec.items():
            if k == "instruction_author":
                continue  # re-inserted after verifier_version
            new[k] = ov[k] if k in ("instruction", "instruction_source") else v
            if k == "verifier_version":
                new["instruction_author"] = ov["instruction_author"]
        out.append((json.dumps(new, ensure_ascii=False), new))
    return out, []


def rewrite(rec: dict[str, Any], path_root: str, name: str) -> str:
    """The record as one JSON line with absolute image_paths; every other field and the key order unchanged."""
    out = dict(rec)
    out["image_paths"] = {v: f"{path_root}/images/{name}/{rec['task_id']}_{v}.jpg" for v in rec["image_paths"]}
    return json.dumps(out, ensure_ascii=False)


@contextlib.contextmanager
def locked(path: Path):  # noqa: ANN201
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _replace_dir(staged: Path, final: Path) -> None:
    old = final.with_name(final.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        final.rename(old)
    staged.rename(final)
    if old.exists():
        shutil.rmtree(old)


def _load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ExportError(f"{path}: unusable {what}: {type(e).__name__}: {e}") from e


def export(
    name: str,
    src: Path,
    out: Path,
    path_root: str | None = None,
    shard_globs: list[str] | None = None,
    verifier_version: str = vd.DEFAULT_VERIFIER_VERSION,
    record_split: str | None = None,
    num_shards: int | None = None,
    generation_host: str | None = None,
    require_hosts: bool | None = None,
    version: str = "v1",
    base: Path | None = None,
    force: bool = False,
    instructions: Path | None = None,
) -> dict[str, Any]:
    """Export DIR into OUT as split NAME."""
    if (
        not name
        or "/" in name
        or name.startswith(".")
        or name in {Path(k).stem for k in vd.SYMLINKS}
        or name.endswith("_v2")
    ):
        raise ExportError(f"bad split name {name!r}")
    if version not in ("v1", "v2"):
        raise ExportError(f"--version {version!r}: v1 or v2")
    if version == "v2" and name not in vd.VERSIONED_SPLITS:
        raise ExportError(f"--version v2 is only for {list(vd.VERSIONED_SPLITS)}")
    if base is not None and version != "v2":
        raise ExportError("--base is only for --version v2")
    if instructions is not None and name != vd.HUMAN_SPLIT:
        raise ExportError(f"--instructions is only for --split {vd.HUMAN_SPLIT}")
    record_split = record_split or vd.record_split(name)
    if require_hosts is None:
        require_hosts = name in vd.SHARDED_SPLITS
    src = src.resolve()
    out = out.resolve()
    if num_shards is not None and num_shards < 1:
        raise ExportError(f"--num-shards {num_shards} must be >= 1")
    if require_hosts and num_shards is None:
        raise ExportError(f"{name} is sharded: pass --num-shards (the run's shard count) for the scene index % N "
                          f"shard mapping")  # fmt: skip
    tasks_path, excl_path = src / "tasks.jsonl", src / "excluded.jsonl"
    if not tasks_path.is_file():
        raise ExportError(f"{tasks_path} missing: not a generation run directory")
    if not excl_path.is_file():
        raise ExportError(f"{excl_path} missing (ptw.gen.run always writes it); refusing to guess")
    root = (path_root or str(out)).rstrip("/")
    if not os.path.isabs(root):
        raise ExportError(f"--path-root {root!r} must be absolute")
    try:
        tasks = read_jsonl(tasks_path)
        excluded = read_jsonl(excl_path)
    except (OSError, UnicodeDecodeError) as e:
        raise ExportError(f"cannot read {src}: {type(e).__name__}: {e}") from e
    excluded_ids = {str(r.get("task_id")) if isinstance(r, dict) else repr(r) for _, r in excluded}
    instr_rows: list[dict[str, Any]] = []
    if instructions is not None:
        instructions = instructions.resolve()
        instr_rows = load_instructions(instructions)
        tasks, instr_refusals = apply_instructions(tasks, instr_rows)
        if instr_refusals:
            raise RefusedError(instr_refusals, len(tasks), len(excluded))
    refusals, images = check_source(tasks, excluded_ids, src, name, verifier_version, record_split)
    if refusals:
        raise RefusedError(refusals, len(tasks), len(excluded))
    merge = _load_json(src / "merge.json", "merge.json") if (src / "merge.json").is_file() else None
    if merge is not None and not isinstance(merge, dict):
        raise ExportError(f"{src / 'merge.json'}: not a JSON object")
    hosts = collect_hosts(shard_globs or [])
    shards = shard_provenance(merge, hosts, [r for _, r in tasks], num_shards)
    if any(sh["host"] for sh in shards["shards"]):
        shards["generation_host"] = "per shard (see shards)"
    else:
        shards["generation_host"] = generation_host or DEFAULT_HOST
    if require_hosts and (shards["host_missing"] or not shards["shards"]):
        what = shards["host_missing"] or ["no merge.json shards"]
        raise ExportError(f"{name}: shard host provenance missing: {what}; pass --shard-dirs with the "
                          f"shards' host.txt files")  # fmt: skip
    if require_hosts and shards["records_unmapped_to_shards"]:
        raise ExportError(f"{name}: {shards['records_unmapped_to_shards']} records map (scene index % "
                          f"{num_shards}) to no shard listed in merge.json: wrong --num-shards or shard names?")  # fmt: skip

    out_name = name if version == "v1" else f"{name}_{version}"  # train_v2: file, manifest entry, provenance dir
    stage: Path | None = None
    try:
        out.mkdir(parents=True, exist_ok=True)
        with locked(out.parent / f".{out.name}.export.lock"):
            man_path = out / vd.MANIFEST
            manifest = _load_json(man_path, vd.MANIFEST) if man_path.is_file() else {}
            if not isinstance(manifest, dict):
                raise ExportError(f"{man_path}: not a JSON object")
            if manifest.get("verifier_version") not in (None, verifier_version):
                raise ExportError(
                    f"{man_path}: verifier_version {manifest['verifier_version']!r} != {verifier_version!r}"
                )
            if manifest.get("path_root") not in (None, root):
                raise ExportError(f"{man_path}: path_root {manifest['path_root']!r} != {root!r} (one root per dataset)")
            msplits = manifest.get("splits", {})
            if not isinstance(msplits, dict) or not all(isinstance(v, dict) for v in msplits.values()):
                raise ExportError(f"{man_path}: `splits` must be an object of split entries (objects)")
            for k in ("symlinks", *(f"{v}_versions" for v in vd.VERSIONED_SPLITS)):
                if not isinstance(manifest.get(k, {}), dict):
                    raise ExportError(f"{man_path}: `{k}` must be an object")
            base_lines: dict[str, str] = {}
            base_hashes: dict[str, str] = {}
            base_entry: dict[str, Any] | None = None
            if version == "v1" and name in vd.VERSIONED_SPLITS and f"{name}_v2" in msplits:
                raise ExportError(f"{out / (name + '_v2.jsonl')} exists: {name}.jsonl (v1) is frozen under it; "
                                  f"a v1 re-export would change v2's base")  # fmt: skip
            if version == "v2":
                base_entry = msplits.get(name)
                if not isinstance(base_entry, dict):
                    raise ExportError(f"{man_path}: no {name!r} (v1) entry; export v1 into {out} first")
                base_path = (base or out / f"{name}.jsonl").resolve()
                if not base_path.is_file():
                    raise ExportError(f"--base {base_path} missing")
                base_sha = vd.sha256_file(base_path)
                if base_sha != base_entry.get("sha256") or vd.sha256_file(out / f"{name}.jsonl") != base_sha:
                    raise ExportError(f"--base {base_path} (sha256 {base_sha[:12]}) is not the v1 {name}.jsonl of "
                                      f"{man_path} (sha256 {str(base_entry.get('sha256'))[:12]})")  # fmt: skip
                try:
                    base_text = base_path.read_text(encoding="utf-8")
                except UnicodeDecodeError as e:
                    raise ExportError(f"--base {base_path}: not UTF-8: {e}") from e
                for ln, line in enumerate(base_text.splitlines(), 1):
                    try:
                        base_lines[str(json.loads(line)["task_id"])] = line
                    except (json.JSONDecodeError, KeyError, TypeError) as e:
                        raise ExportError(f"--base {base_path}:{ln}: unusable record: {e}") from e
                b_img = base_entry.get("images")
                lst = out / str((b_img if isinstance(b_img, dict) else {}).get("sha256_list") or "")
                if not lst.is_file():
                    raise ExportError(f"v1 image sha256 list {lst} missing (re-export v1 with this exporter)")
                try:
                    base_hashes = vd.parse_image_hashes(lst.read_text(encoding="utf-8"))
                except ValueError as e:  # UnicodeDecodeError included
                    raise ExportError(f"{lst}: {e}") from e
            stage = out / f".stage_{out_name}_{os.getpid()}"
            if stage.exists():
                shutil.rmtree(stage)
            (stage / "images").mkdir(parents=True)
            img_dir = out / "images" / name
            lines, counts, img_hashes, v2_refusals = [], Counter(), {}, []
            for _, rec in tasks:
                tid = str(rec["task_id"])
                line = rewrite(rec, root, name)
                lines.append(line)
                counts[f"{rec.get('family')}|{rec.get('difficulty') or '-'}|{rec.get('label')}"] += 1
                if tid in base_lines and base_lines[tid] != line:
                    v2_refusals.append(f"{tid}: v2 line differs from the v1 line of {name}.jsonl (v1 must be a "
                                       f"byte-identical subset of v2)")  # fmt: skip
                for v, f in images[tid].items():
                    fn = f"{tid}_{v}.jpg"
                    if tid in base_lines:  # a v1 image: never rewritten, the v2 source copy must be identical
                        h = vd.sha256_file(f)
                        if base_hashes.get(fn) != h:
                            v2_refusals.append(f"{tid}: image {fn} differs from the frozen v1 image")
                        img_hashes[fn] = h
                        continue
                    dst = stage / "images" / fn
                    shutil.copyfile(f, dst)
                    img_hashes[fn] = vd.sha256_file(dst)
            new_ids = {str(r["task_id"]) for _, r in tasks}
            v2_refusals += [f"{t}: v1 task missing from the v2 source (v1 must be a subset of v2)"
                            for t in sorted(set(base_lines) - new_ids)]  # fmt: skip
            if v2_refusals:
                raise RefusedError(v2_refusals, len(tasks), len(excluded))
            jsonl = stage / f"{out_name}.jsonl"
            jsonl.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            new_sha = vd.sha256_file(jsonl)
            final = out / f"{out_name}.jsonl"
            new_img_sha = vd.aggregate_image_sha256(img_hashes)
            prev = msplits.get(out_name)
            if prev is not None or final.is_file():
                # re-export guard (every split): identical -> no-op; different -> exit 2 unless --force
                old_sha = vd.sha256_file(final) if final.is_file() else None
                prev_d = prev if isinstance(prev, dict) else {}
                prev_img = prev_d.get("images") if isinstance(prev_d.get("images"), dict) else {}
                old_img_sha = prev_img.get("sha256")
                same_lines = old_sha == new_sha and prev_d.get("sha256") == new_sha
                same_imgs = old_img_sha == new_img_sha
                prev_src = prev_d.get("source") if isinstance(prev_d.get("source"), dict) else {}
                new_excl = vd.sha256_file(excl_path) if excl_path.is_file() else None
                same_excl = prev_src.get("excluded_sha256", new_excl) == new_excl
                prev_instr = prev_d.get("instructions") if isinstance(prev_d.get("instructions"), dict) else {}
                new_instr = vd.sha256_file(instructions) if instructions is not None else None
                same_instr = prev_instr.get("sha256") == new_instr
                if same_lines and same_imgs and same_excl and same_instr and not force:
                    return {**prev_d, "unchanged": True}
                if not force:
                    what = []
                    if not same_lines:
                        what.append(f"{out_name}.jsonl sha256 {str(old_sha or prev_d.get('sha256'))[:12]} -> "
                                    f"{new_sha[:12]}")  # fmt: skip
                    if not same_excl:
                        what.append("excluded.jsonl changed (manifest's excluded_task_ids would be stale)")
                    if not same_instr:
                        what.append(f"instruction file sha256 {str(prev_instr.get('sha256'))[:12]} -> "
                                    f"{str(new_instr)[:12]} (manifest provenance would be stale)")  # fmt: skip
                    if not same_imgs:
                        what.append(f"images ({prev_img.get('files')} -> {len(img_hashes)} files, aggregate sha256 "
                                    f"{str(old_img_sha)[:12]} -> {new_img_sha[:12]})")  # fmt: skip
                    hint = " or --version v2 for the top-up" if out_name in vd.VERSIONED_SPLITS else ""
                    raise ExportError(f"{out_name} is already exported in {out} and would change: {'; '.join(what)}. "
                                      f"An exported split is never overwritten silently: pass --force only to replace "
                                      f"a split that is not frozen yet{hint}")  # fmt: skip
            prov = stage / "provenance"
            prov.mkdir()
            for fn in PROVENANCE_FILES:
                if (src / fn).is_file():
                    shutil.copyfile(src / fn, prov / fn)
            if instructions is not None:
                shutil.copyfile(instructions, prov / INSTRUCTIONS_PROVENANCE)
            for sh in shards["shards"]:
                if sh["host_txt"]:
                    shutil.copyfile(sh["host_txt"], prov / f"host_{sh['shard']}.txt")
            (prov / vd.IMAGE_HASHES).write_text(vd.format_image_hashes(img_hashes), encoding="utf-8")
            entry = {
                "file": f"{out_name}.jsonl",
                "record_split": record_split,
                "version": version if name in vd.VERSIONED_SPLITS else None,
                "sha256": new_sha,
                "lines": len(lines),
                "bytes": jsonl.stat().st_size,
                "counts": dict(sorted(counts.items())),
                "labels": dict(sorted(Counter(str(r.get("label")) for _, r in tasks).items())),
                "exported": len(lines),
                "excluded": len(excluded),
                "excluded_reasons": dict(
                    sorted(
                        Counter(
                            str(r.get("excluded_reason") if isinstance(r, dict) else r) for _, r in excluded
                        ).items()
                    )
                ),
                "excluded_task_ids": sorted(excluded_ids),
                "refused": 0,
                "images": {
                    "dir": f"images/{name}",
                    "files": len(img_hashes),
                    "sha256": new_img_sha,
                    "sha256_list": f"provenance/{out_name}/{vd.IMAGE_HASHES}",
                    "sha256_list_sha256": vd.sha256_file(prov / vd.IMAGE_HASHES),
                },
                "path_root": root,
                "source": {
                    "dir": str(src),
                    "tasks_sha256": vd.sha256_file(tasks_path),
                    "excluded_sha256": vd.sha256_file(excl_path),
                    **{
                        f"{fn.split('.')[0]}_sha256": vd.sha256_file(src / fn)
                        for fn in PROVENANCE_FILES
                        if (src / fn).is_file()
                    },
                    "merge": merge,
                },  # fmt: skip
                **shards,
                "provenance_dir": f"provenance/{out_name}",
                "exporter": {"script": "scripts/export_dataset.py", **git_info()},
                "exported_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            }
            if instructions is not None:
                entry["instructions"] = {
                    "file": f"provenance/{out_name}/{INSTRUCTIONS_PROVENANCE}",
                    "source_path": str(instructions),
                    "sha256": vd.sha256_file(prov / INSTRUCTIONS_PROVENANCE),
                    "n": len(instr_rows),
                    "instruction_source": sorted({str(r["instruction_source"]) for r in instr_rows}),
                    "instruction_author": sorted({str(r["instruction_author"]) for r in instr_rows}),
                }
            if version == "v2":
                v2_only = sorted(new_ids - set(base_lines))
                entry["base"] = {"split": name, "file": f"{name}.jsonl", "sha256": base_entry["sha256"],
                                 "lines": len(base_lines)}  # fmt: skip
                entry["task_versions"] = {"v1": len(base_lines), "v2_only": len(v2_only)}
                entry["v2_only_task_ids"] = v2_only
            (out / "images").mkdir(exist_ok=True)
            (out / "provenance").mkdir(exist_ok=True)
            if version == "v1":
                # swap in: images, provenance, then the split file (the file is the commit point)
                _replace_dir(stage / "images", img_dir)
            else:
                # v2 adds images to v1's images/<name>/ (v1 files untouched); drops v2-only files of an earlier v2
                img_dir.mkdir(exist_ok=True)
                for f in sorted((stage / "images").iterdir()):
                    os.replace(f, img_dir / f.name)
                for f in sorted(img_dir.iterdir()):
                    if f.name not in img_hashes and f.name not in base_hashes:
                        f.unlink()
            _replace_dir(prov, out / "provenance" / out_name)
            os.replace(jsonl, final)
            shutil.rmtree(stage)
            stage = None
            links = {}
            for link, target in vd.SYMLINKS.items() if version == "v1" else ():
                if (out / target).exists():
                    lp = out / link
                    if lp.is_symlink() or lp.exists():
                        lp.unlink()
                    lp.symlink_to(target)
                    links[link] = target
            manifest.setdefault("format", FORMAT)
            manifest["verifier_version"] = verifier_version
            manifest["path_root"] = root
            manifest.setdefault("splits", {})[out_name] = entry
            manifest["splits"] = dict(sorted(manifest["splits"].items()))
            manifest["symlinks"] = {**manifest.get("symlinks", {}), **links}
            if name in vd.VERSIONED_SPLITS:
                tv = manifest.setdefault(f"{name}_versions", {})
                tv[version] = {"file": entry["file"], "sha256": new_sha, "n": len(lines)}
                if version == "v2":
                    tv["v2"].update(base_sha256=entry["base"]["sha256"], **entry["task_versions"],
                                    v2_only_task_ids=entry["v2_only_task_ids"])  # fmt: skip
            manifest["updated_at"] = entry["exported_at"]
            tmp = man_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
            os.replace(tmp, man_path)
    except OSError as e:
        raise ExportError(f"I/O error while exporting {name} into {out}: {type(e).__name__}: {e}") from e
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    return entry


class RefusedError(Exception):
    def __init__(self, refusals: list[str], n_tasks: int, n_excluded: int) -> None:
        super().__init__(f"{len(refusals)} problems")
        self.refusals, self.n_tasks, self.n_excluded = refusals, n_tasks, n_excluded


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="export_dataset.py", description="export a generated split")
    ap.add_argument("--split", required=True, help="output name: dev, train, test, heldout_large, heldout_human, ...")
    ap.add_argument(
        "--src", required=True, type=Path, help="generation run directory (tasks.jsonl, excluded.jsonl, images/)"
    )
    ap.add_argument("--out", required=True, type=Path, help="dataset directory (staging copy or the frozen dir)")
    ap.add_argument("--path-root", default=None, help="absolute root written into image_paths (default: --out)")
    ap.add_argument("--shard-dirs", action="append", default=[], metavar="GLOB",
                    help="shard directories holding host.txt (glob, repeatable)")  # fmt: skip
    ap.add_argument("--verifier-version", default=vd.DEFAULT_VERIFIER_VERSION)
    ap.add_argument("--record-split", default=None, help="records' split field (default: heldout_large -> "
                    "heldout_large_scenes, else --split)")  # fmt: skip
    ap.add_argument(
        "--num-shards",
        type=int,
        default=None,
        help="the run's shard count (scene index %% N = shard K); required for sharded splits (train)",
    )
    ap.add_argument(
        "--generation-host", default=None, help=f"provenance note for an unsharded split (default {DEFAULT_HOST!r})"
    )
    ap.add_argument("--version", choices=("v1", "v2"), default="v1",
                    help="train only: v2 writes train_v2.jsonl over the frozen v1 train.jsonl")  # fmt: skip
    ap.add_argument("--base", type=Path, default=None, help="v2: the frozen v1 train.jsonl (default OUT/train.jsonl)")
    ap.add_argument("--force", "--force-v1", dest="force", action="store_true",
                    help="replace an already exported split whose records or images would change (only before it is "
                         "frozen; never train v1 once train_v2 exists)")  # fmt: skip
    ap.add_argument("--instructions", type=Path, default=None,
                    help="heldout_human only: per-task llm_freeform instructions replacing the records' "
                         "instruction fields (data/heldout_human_instructions.jsonl)")  # fmt: skip
    a = ap.parse_args(argv)
    try:
        entry = export(
            a.split,
            a.src,
            a.out,
            a.path_root,
            a.shard_dirs,
            a.verifier_version,
            a.record_split,
            a.num_shards,
            a.generation_host,
            version=a.version,
            base=a.base,
            force=a.force,
            instructions=a.instructions,
        )
    except (ExportError, OSError, UnicodeDecodeError) as e:
        print(f"error: export_dataset: {e}", file=sys.stderr)
        return 2
    except RefusedError as e:
        print(f"export_dataset: REFUSED {a.split}: {len(e.refusals)} problem(s) in {a.src}/tasks.jsonl "
              f"({e.n_tasks} tasks, {e.n_excluded} excluded); nothing written:", file=sys.stderr)  # fmt: skip
        for r in e.refusals:
            print(f"  {r}", file=sys.stderr)
        return 1
    if entry.get("unchanged"):
        print(f"export_dataset: {a.split}: identical re-export ({entry.get('file')} sha256 "
              f"{str(entry.get('sha256'))[:12]}, {(entry.get('images') or {}).get('files')} images unchanged): "
              f"nothing written")  # fmt: skip
        return 0
    if not entry["exported"]:
        print(f"warning: {a.split}: 0 records exported (validate_dataset.py fails an empty split)", file=sys.stderr)
    for w in entry["host_missing"] if entry["generation_host"] == "per shard (see shards)" else []:
        print(f"warning: shard {w} of merge.json has no host.txt", file=sys.stderr)
    for w in entry["host_unmatched"]:
        print(f"warning: host.txt for {w} matches no shard in merge.json", file=sys.stderr)
    if entry.get("base"):
        tv = entry["task_versions"]
        print(f"export_dataset: {a.split} v2 -> {entry['file']}: {tv['v1']} v1 tasks byte-identical, "
              f"{tv['v2_only']} v2-only; {entry['base']['file']} and train_sft.jsonl untouched")  # fmt: skip
    print(f"export_dataset: {a.split}: {entry['exported']} exported, {entry['excluded']} excluded (not exported), "
          f"0 refused; {entry['images']['files']} images -> {a.out.resolve()}/{entry['file']} "
          f"(image root {entry['path_root']}, sha256 {entry['sha256'][:12]})")  # fmt: skip
    for k, n in entry["counts"].items():
        print(f"  {k.replace('|', '  ')}  {n}")
    if entry["shards"]:
        print(
            f"  shards: {len(entry['shards'])}, cpu classes {entry['cpu_classes']}, records per shard "
            f"{[s['records'] for s in entry['shards']]}"
        )
    else:
        print(f"  generation host: {entry['generation_host']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
