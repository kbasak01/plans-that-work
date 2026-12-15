"""Generate one split (or one shard of it) of the certified benchmark.

python -m ptw.gen.run --split dev [--backend moveit --socket SOCK] [--shard K --num-shards N]
    [--n-scenes N] [--config configs/datagen.yaml] --out DIR [--workers W] [--no-render]
python -m ptw.gen.run merge --out DIR SHARD_DIR [SHARD_DIR ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ptw.core.config import ROOT
from ptw.core.scene import Catalog, Scene
from ptw.gen import reverse
from ptw.gen.instructions import GRAMMAR_VERSION
from ptw.gen.labels import LABEL_VERSION, label_task
from ptw.gen.reverse import (
    DIFFICULTIES,
    FAMILIES,
    FAMILY_CODE,
    REVERSE_VERSION,
    SOCKET_ENV,
    BackendUnavailable,
    Yield,
    cap_settings,
    drain_generation_log,
    generate_scene,
    generation_cap,
    generation_recheck,
    make_backend,
    merge_yield,
    set_generation_cap,
    set_generation_recheck,
    yield_report,
)
from ptw.gen.scenes import (
    DATAGEN_CONFIG_ENV,
    SAMPLER_VERSION,
    SamplingError,
    default_catalog,
    load_datagen_config,
    parse_scene_id,
    sample_scene,
    scene_id_for,
)
from ptw.verifier.protocol import BackendTimeout, FeasibilityBackend

RUN_VERSION = "run-v2"
DEFAULT_CHUNK = 24
IMAGES = "images"
SCENES = "_scenes"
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
# Source trees whose code shapes the generated tasks or images (part of the checkpoint key).
SOURCE_DIRS = ("ptw/core", "ptw/gen", "ptw/verifier", "ptw/backends")
SOURCE_EXCLUDE = ("ptw/gen/render_split.py",)  # rendering only: never part of the label checkpoint key
YIELD_FIELDS = ("attempts", "kept", "rejections", "difficulty", "planted_types", "impossible", "stats", "target",
                "scene_slot")  # fmt: skip


class UsageError(ValueError):
    pass


# --- scenes, shards, keys ------------------------------------------------------------------------------------------


def shard_indices(start: int, n_scenes: int, shard: int, num_shards: int) -> list[int]:
    """Scene indices of shard `shard`: i in [start, start + n_scenes) with i % num_shards == shard, in index order."""
    if num_shards < 1 or not 0 <= shard < num_shards:
        raise UsageError(f"--shard {shard} must be in [0, --num-shards {num_shards})")
    return [i for i in range(start, start + n_scenes) if i % num_shards == shard]


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def config_hash(cfg: dict[str, Any]) -> str:
    return _sha(cfg)[:16]


def source_hash(root: Path = ROOT) -> str:
    """sha256 over the generation code (SOURCE_DIRS, *.py, path-sorted, without SOURCE_EXCLUDE)."""
    h = hashlib.sha256()
    for d in SOURCE_DIRS:
        for p in sorted((root / d).rglob("*.py")):
            if p.relative_to(root).as_posix() in SOURCE_EXCLUDE:
                continue
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def checkpoint_key(
    cfg: dict[str, Any], recheck_s: float | None, cap: dict[str, Any], split: str, backend_version: str
) -> str:
    """Everything besides the scene index that a scene's result depends on."""
    parts = {
        "run": RUN_VERSION,
        "backend": backend_version,
        "slot_cap": cap,
        "split": split,
        "datagen": config_hash(cfg),
        "reverse": REVERSE_VERSION,
        "labels": LABEL_VERSION,
        "grammar": GRAMMAR_VERSION,
        "sampler": SAMPLER_VERSION,
        "recheck_s": recheck_s,
        "source": source_hash(),
    }
    return _sha(parts)[:10]


def ordered_record(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: rec.get(k) for k in RECORD_ORDER}
    out.update({k: v for k, v in rec.items() if k not in RECORD_ORDER})
    return out


# --- one scene (worker job) ----------------------------------------------------------------------------------------


def _yield_dict(y: Yield) -> dict[str, dict[str, int]]:
    return {f: dict(sorted(getattr(y, f).items())) for f in YIELD_FIELDS}


def _yield_from(d: dict[str, dict[str, int]]) -> Yield:
    y = Yield()
    for f in YIELD_FIELDS:
        getattr(y, f).update(d.get(f, {}))
    return y


def _tag(entries: list[dict[str, Any]], **tags: Any) -> list[dict[str, Any]]:
    return [{**tags, **e} for e in entries]


def target_paths(task_id: str) -> dict[str, str]:
    """image_paths of a task, relative to the run directory (the files render_scene writes for stem = task_id)."""
    return {v: f"{IMAGES}/{task_id}_{v}.jpg" for v in ("user", "top")}


def render_task(rec: dict[str, Any], catalog: Catalog, out_dir: Path) -> dict[str, str]:
    """Render the task's initial scene into out_dir/images/; returns image_paths relative to out_dir."""
    from ptw.render.render import render_scene

    render_scene(Scene.from_dict(rec["initial_scene"]), catalog, out_dir / IMAGES, rec["task_id"])
    return target_paths(rec["task_id"])


def scene_run_job(
    arg: tuple[str, int, str] | tuple[str, int, str, bool],
    backend: FeasibilityBackend,
    catalog: Catalog,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """One scene: sample -> generate_scene -> label_task -> render (unless arg[3] is False)."""
    split, index, out_dir = arg[:3]
    render = bool(arg[3]) if len(arg) > 3 else True
    t0 = time.perf_counter()
    drain_generation_log()  # nothing from a previous job in this process
    sid = scene_id_for(split, index)
    res: dict[str, Any] = {"index": index, "scene_id": sid, "rejected": None, "tasks": [], "excluded": []}
    y = Yield()
    recheck_stats: Counter[str] = Counter()
    rechecks: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    try:
        base = sample_scene(split, index, cfg, catalog, backend=backend)
        raw = generate_scene(base, backend, catalog, cfg, y)
    except SamplingError:
        res["rejected"] = "sampling_error"
    except BackendTimeout:  # outside a verdict and outside a slot (sampling): the scene is rejected, the run goes on
        res["rejected"] = "backend_timeout"
    st, log = drain_generation_log()
    recheck_stats.update(st)
    rechecks += _tag(log, scene_id=sid, stage="construction")
    for rec in raw:
        try:
            lab = label_task(rec, backend, catalog)
        except BackendTimeout:
            lab = dict(rec)
            lab.update(difficulty=None, dependencies=[], label_trace={"null_reason": "backend_timeout:label"})
        st, log = drain_generation_log()
        recheck_stats.update(st)
        rechecks += _tag(log, task_id=rec["task_id"], stage="label")
        if lab["label"] == "feasible":
            lab["generation_rechecks"] = {
                "witness": len(lab.get("witness_rechecks", [])),
                "label_probes": st["rechecks"],
                "label_verdicts": st["verdicts"],
                "label_unresolved_initial": st["verdicts_unresolved_initial"],
            }
        else:
            lab.setdefault("witness_rechecked", None)  # no witness
        if lab["label"] == "feasible" and lab["difficulty"] is None:
            trace = lab.get("label_trace") or {}
            lab["excluded_reason"] = trace.get("null_reason", "null_label")
            res["excluded"].append(ordered_record(lab))
            continue
        lab["image_paths"] = render_task(lab, catalog, Path(out_dir)) if render else target_paths(lab["task_id"])
        res["tasks"].append(ordered_record(lab))
    res["yield"] = _yield_dict(y)
    res["recheck_stats"] = dict(sorted(recheck_stats.items()))
    res["rechecks"] = rechecks
    res["wall_s"] = round(time.perf_counter() - t0, 2)  # timing only: never part of the deterministic outputs
    return res


# --- report --------------------------------------------------------------------------------------------------------


def _share(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def run_report(
    scenes: list[dict[str, Any]],
    split: str,
    shard: int,
    num_shards: int,
    indices: list[int],
    backend_version: str,
    cfg: dict[str, Any],
    recheck_s: float | None,
    cap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """yield.json: deterministic (no wall time, no load)."""
    y = Yield()
    recheck_stats: Counter[str] = Counter()
    for s in scenes:
        merge_yield(y, _yield_from(s["yield"]))
        recheck_stats.update(s["recheck_stats"])
    tasks = [t for s in scenes for t in s["tasks"]]
    excluded = [t for s in scenes for t in s["excluded"]]
    rechecks = [e for s in scenes for e in s["rechecks"]]
    rep = yield_report(y, split, len(indices), indices[0] if indices else 0, backend_version, 0.0, cfg)
    rep.pop("wall_time_s", None)
    feas = [t for t in tasks if t["label"] == "feasible"]
    n_inf = len(tasks) - len(feas)
    measured = {
        FAMILY_CODE[f]: {d: sum(t["family"] == f and t["difficulty"] == d for t in feas) for d in DIFFICULTIES}
        for f in FAMILIES
    }
    null_reasons = Counter(t["excluded_reason"] for t in excluded)
    null_codes = Counter(str((t.get("label_trace") or {}).get("unresolved_code")) for t in excluded)
    reasons = [str(t["excluded_reason"]) for t in excluded]
    unresolved_tasks = sum(r.startswith(("unresolved:", "backend_timeout")) for r in reasons)
    built = len(tasks) + len(excluded)
    v, u0, u1 = (
        recheck_stats["verdicts"],
        recheck_stats["verdicts_unresolved_initial"],
        recheck_stats["verdicts_unresolved"],
    )
    witness_rechecked = sum(bool(t.get("witness_rechecked")) for t in feas)
    rep.update(
        {
            "run_version": RUN_VERSION,
            "label_version": LABEL_VERSION,
            "grammar_version": GRAMMAR_VERSION,
            "sampler_version": SAMPLER_VERSION,
            "datagen_config_sha": config_hash(cfg),
            "shard": shard,
            "num_shards": num_shards,
            "sharding": "scene index i belongs to shard i % num_shards",
            "scene_indices": {"first": indices[0] if indices else None, "last": indices[-1] if indices else None},
            "scenes": {
                "requested": len(indices),
                "rejected": dict(sorted(Counter(s["rejected"] for s in scenes if s["rejected"]).items())),
                "with_kept_tasks": sum(bool(s["tasks"]) for s in scenes),
            },
            "kept_tasks": {"feasible": len(feas), "infeasible": n_inf, "total": len(tasks)},
            "measured_difficulty": {
                "per_family": measured,
                "total": {d: sum(m[d] for m in measured.values()) for d in DIFFICULTIES},
            },
            "null_labels": {
                "note": "feasible tasks (witness re-verified) whose difficulty label is null; excluded from tasks.jsonl, kept "
                "in excluded.jsonl, never in training or the primary metric",
                "count": len(excluded),
                "by_null_reason": dict(sorted(null_reasons.items())),
                "by_unresolved_code": dict(sorted(null_codes.items())),
            },
            "backend_timeout": {
                "slot_rejections": y.stats["backend_timeout_slots"],
                "scene_rejections": sum(s["rejected"] == "backend_timeout" for s in scenes),
                "label_rejections": null_reasons["backend_timeout:label"],
            },
            "unresolved_share": {
                "note": "per verdict: every Ctx verdict (construction, witness re-verification, impossible-candidate "
                "probes, labelling probes; cache hits included), before and after the recheck. per task: "
                "built tasks (kept + excluded) whose label is unresolved (an UNRESOLVED labelling probe or a backend "
                "timeout); feasible construction attempts with >= 1 unresolved verdict after the recheck; impossible "
                "candidates that were not certified (dropped).",
                "per_verdict": {
                    "verdicts": v,
                    "unresolved_initial": u0,
                    "unresolved_after_recheck": u1,
                    "share_initial": _share(u0, v),
                    "share_after_recheck": _share(u1, v),
                    "by_code_initial": {k[8:]: n for k, n in sorted(recheck_stats.items()) if k.startswith("initial:")},
                    "by_code_after_recheck": {
                        k[6:]: n for k, n in sorted(recheck_stats.items()) if k.startswith("final:")
                    },
                },
                "per_task": {
                    "built_tasks": built,
                    "unresolved_tasks": unresolved_tasks,
                    "share": _share(unresolved_tasks, built),
                    "unexplained_tasks": sum(r.startswith("unexplained:") for r in reasons),
                    "feasible_attempts": y.stats["feasible_attempts"],
                    "feasible_attempts_with_unresolved": y.stats["feasible_attempts_with_unresolved"],
                    "attempt_share": _share(y.stats["feasible_attempts_with_unresolved"], y.stats["feasible_attempts"]),
                    "impossible_uncertified": sum(n for k, n in y.rejections.items() if k.startswith("impossible:unc")),
                },
            },
            "unresolved_at_generation_share": _share(unresolved_tasks, built),
            "slot_cap": slot_cap_section(y, cap),
            "recheck": {
                "rule": "an UNRESOLVED budget_exhausted verdict is re-verified at budget.recheck_seconds; only the "
                "recheck verdict counts; other unresolved codes are not rechecked",
                "recheck_seconds": recheck_s,
                "rechecks": recheck_stats["rechecks"],
                "rechecks_computed": recheck_stats["rechecks_computed"],
                "outcomes": {k[8:]: n for k, n in sorted(recheck_stats.items()) if k.startswith("recheck:")},
                "witness_rechecked_tasks": witness_rechecked,
                "witness_rechecked_share_of_kept_feasible": _share(witness_rechecked, len(feas)),
                "log": rechecks,
            },
        }
    )
    return rep


SLOT_KINDS = (*DIFFICULTIES, "impossible")


def slot_cap_section(y: Yield, cap: dict[str, Any] | None) -> dict[str, Any]:
    """capped slots per slot kind (feasible slots by target difficulty, impossible-variant slots)."""
    slots = {k: y.stats[f"slots:{k}"] for k in SLOT_KINDS}
    capped = {c: {k: y.stats[f"slot_cap:{c}:{k}"] for k in SLOT_KINDS} for c in ("verify", "recheck")}
    n_cap = {k: capped["verify"][k] + capped["recheck"][k] for k in SLOT_KINDS}
    return {
        "rule": "a generate_scene slot may request at most slot_max_verify verdicts and slot_max_rechecks "
        "rechecks; a slot that reaches either cap ends as rejection slot_cap:verify / slot_cap:recheck, no task",
        **(cap or {"on": False}),
        "slots": {**slots, "all": sum(slots.values())},
        "capped": {**{c: {**v, "all": sum(v.values())} for c, v in capped.items()}},
        "capped_share": {
            **{k: _share(n_cap[k], slots[k]) for k in SLOT_KINDS},
            "all": _share(sum(n_cap.values()), sum(slots.values())),
        },  # fmt: skip
    }


# --- CLI -----------------------------------------------------------------------------------------------------------


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _jsonl(recs: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs)


def _loadavg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def check_args(a: argparse.Namespace, cfg: dict[str, Any]) -> None:
    if a.split not in cfg["splits"]:
        raise UsageError(f"unknown split {a.split!r}; expected one of {list(cfg['splits'])}")
    if a.backend == "stub":
        if a.split != "dev":
            raise UsageError(
                f"--backend stub is for development only and only on the dev split; "
                f"split {a.split!r} needs --backend moveit"
            )
        if "data" in Path(a.out).resolve().parts:
            raise UsageError(
                f"refusing to write stub-backend output under a data/ directory ({a.out}): stub output never enters "
                "the dataset path"
            )
    if a.n_scenes is not None and a.n_scenes < 1:
        raise UsageError("--n-scenes must be >= 1")
    if a.chunk < 1 or a.workers < 1:
        raise UsageError("--chunk and --workers must be >= 1")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["scene"]


def checkpoint_meta(cfg: dict[str, Any], recheck_s: float | None, cap: dict[str, Any], split: str) -> dict[str, Any]:
    """What `merge` needs to rebuild yield.json from scene files alone (stored in every scene checkpoint)."""
    return {"run_version": RUN_VERSION, "split": split, "datagen_config_sha": config_hash(cfg), "recheck_s": recheck_s,
            "cap": cap}  # fmt: skip


def write_outputs(out: Path, scenes: list[dict[str, Any]], rep: dict[str, Any]) -> tuple[list, list]:
    """The deterministic outputs of a run or a merge: tasks.jsonl, excluded.jsonl, yield.json (scenes in index order)."""
    tasks = [t for s in scenes for t in s["tasks"]]
    excluded = [t for s in scenes for t in s["excluded"]]
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "tasks.jsonl", _jsonl(tasks))
    _write(out / "excluded.jsonl", _jsonl(excluded))
    _write(out / "yield.json", json.dumps(rep, indent=2) + "\n")
    return tasks, excluded


def scene_results(
    pending: list[int], split: str, out: Path, backend_name: str, workers: int, render: bool = True
) -> Iterator[dict[str, Any]]:
    """scene_run_job results for `pending`, as they finish. workers <= 1: inline, in index order; otherwise one spawn pool
    for the whole run, imap_unordered, no barrier.
    """
    jobs = [(split, i, str(out), render) for i in pending]
    if not jobs:
        return
    if workers <= 1:
        catalog = default_catalog()
        backend = make_backend(backend_name, catalog)
        cfg = load_datagen_config()
        for j in jobs:
            yield scene_run_job(j, backend, catalog, cfg)
        return
    import multiprocessing as mp

    init = (backend_name, generation_recheck(), generation_cap())
    with mp.get_context("spawn").Pool(min(workers, len(jobs)), reverse._worker_init, init) as pool:
        yield from pool.imap_unordered(reverse._call, [(scene_run_job, j) for j in jobs], chunksize=1)


def progress_line(res: dict[str, Any], load: list[float] | None, n_done: int, n_all: int) -> str:
    st = res["recheck_stats"]
    outcomes = ",".join(f"{k[8:]}={v}" for k, v in sorted(st.items()) if k.startswith("recheck:")) or "-"
    capped = sum(v for k, v in res["yield"]["rejections"].items() if k.startswith("slot_cap:"))
    rej = f" rejected={res['rejected']}" if res["rejected"] else ""
    return (
        f"run: [{n_done}/{n_all}] {res['scene_id']}{rej} kept={len(res['tasks'])} excluded={len(res['excluded'])} "
        f"verify={st.get('verdicts', 0)} rechecks={st.get('rechecks', 0)} ({outcomes}) capped_slots={capped} "
        f"wall={res.get('wall_s')}s load={load}"
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["merge"]:
        return merge_main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m ptw.gen.run", description="generate one split of the benchmark")
    ap.add_argument("--backend", choices=("stub", "moveit"), default="moveit")
    ap.add_argument("--split", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--n-scenes", type=int, default=None, help="scenes in the run (default: datagen splits[split])")
    ap.add_argument("--start", type=int, default=0, help="first scene index of the run")
    ap.add_argument("--socket", default=None, help=f"verifier pool socket for --backend moveit (default ${SOCKET_ENV})")
    ap.add_argument("--config", default=None, help="datagen config (default configs/datagen.yaml)")
    ap.add_argument("--out", required=True, help="output directory (tasks.jsonl, yield.json, images/, ...)")
    ap.add_argument("--workers", type=int, default=1, help="worker processes (no output depends on it)")
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, help="scenes per progress summary line")
    ap.add_argument("--report", default=None, help="run report (default <out>/report.json)")
    ap.add_argument("--no-render", action="store_true", help="label only: image_paths set, no JPEGs (render_split)")
    a = ap.parse_args(argv)
    if a.config:
        os.environ[DATAGEN_CONFIG_ENV] = str(Path(a.config).resolve())  # workers inherit it
    if a.socket:
        os.environ[SOCKET_ENV] = a.socket
    cfg = load_datagen_config()
    try:
        check_args(a, cfg)
        n_scenes = a.n_scenes if a.n_scenes is not None else int(cfg["splits"][a.split])
        indices = shard_indices(a.start, n_scenes, a.shard, a.num_shards)
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    render = not a.no_render
    if render:
        from ptw.render import render as R

        if not R.egl_available():
            print(
                "error: headless EGL rendering is unavailable (ptw/render/gl_env.py); run with --no-render and render "
                "later with python -m ptw.gen.render_split",
                file=sys.stderr,
            )
            return 2
    catalog = default_catalog()
    try:
        backend = make_backend(a.backend, catalog)
    except BackendUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    version = backend.version()
    recheck_s = float(catalog.vcfg["budget"]["recheck_seconds"])
    out = Path(a.out)
    (out / SCENES).mkdir(parents=True, exist_ok=True)
    set_generation_recheck(recheck_s)
    set_generation_cap(True)
    try:
        cap = cap_settings()
        key = checkpoint_key(cfg, recheck_s, cap, a.split, version)
        t0 = time.perf_counter()
        load_start = _loadavg()

        def ckpt(i: int) -> Path:
            return out / SCENES / f"{key}_{scene_id_for(a.split, i)}.json"

        meta = checkpoint_meta(cfg, recheck_s, cap, a.split)
        done = [i for i in indices if ckpt(i).exists()]
        done_set = set(done)
        if done:
            print(f"run: reusing {len(done)} scene checkpoints", file=sys.stderr)
        pending = [i for i in indices if i not in done_set]
        per_scene: list[dict[str, Any]] = []
        retry: list[int] = []  # scenes rejected by a worker timeout get one more attempt before being checkpointed
        results = scene_results(pending, a.split, out, a.backend, a.workers, render)
        for n, res in enumerate(results, 1):
            if res.get("rejected") == "backend_timeout" and res["index"] not in retry:
                retry.append(res["index"])
                print(f"run: {res['scene_id']} rejected by a worker timeout; retried after this pass", file=sys.stderr)
                continue
            _write(ckpt(res["index"]), json.dumps({"key": key, "backend": version, "meta": meta, "scene": res}))
            load = _loadavg()
            per_scene.append({"scene_id": res["scene_id"], "wall_s": res.get("wall_s"), "load": load})
            print(progress_line(res, load, len(done) + n, len(indices)), file=sys.stderr)
            if n % a.chunk == 0 or n == len(pending):
                print(
                    f"run: {len(done) + n}/{len(indices)} scenes done, {time.perf_counter() - t0:.0f} s",
                    file=sys.stderr,
                )
        for res in scene_results(sorted(retry), a.split, out, a.backend, a.workers, render):
            _write(ckpt(res["index"]), json.dumps({"key": key, "backend": version, "meta": meta, "scene": res}))
            print(progress_line(res, _loadavg(), len(indices), len(indices)) + " (retry)", file=sys.stderr)
    finally:
        set_generation_recheck(None)
        set_generation_cap(False)
    scenes = [_read(ckpt(i)) for i in indices]  # scene-index order, always from the files: byte-identical outputs
    wall = time.perf_counter() - t0
    load_end = _loadavg()

    rep = run_report(scenes, a.split, a.shard, a.num_shards, indices, version, cfg, recheck_s, cap)
    tasks, excluded = write_outputs(out, scenes, rep)
    if render:  # images of reused scenes, and any image a crash left missing or truncated
        from ptw.gen.render_split import render_dir

        render_dir(out, tasks, a.workers, mode="inline")
    machine = {
        "wall_time_s": round(wall, 2),
        "workers": a.workers,
        "cpu_count": os.cpu_count(),
        "loadavg_start": load_start,
        "loadavg_end": load_end,
        "scenes": per_scene,
        "reused_scene_checkpoints": [ckpt(i).name for i in done],
    }
    _write(out / "timing.json", json.dumps(machine, indent=2) + "\n")
    rep_path: Path | None = Path(a.report) if a.report else None
    if rep_path is None:
        rep_path = out / "report.json"
    if rep_path is not None:
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        full = {**rep, "machine": machine}
        full["recheck"] = {**rep["recheck"], "load_average": {"start": load_start, "end": load_end}}
        _write(rep_path, json.dumps(full, indent=2) + "\n")
    print(
        f"run: {a.split} shard {a.shard}/{a.num_shards}: {len(tasks)} kept tasks ({rep['kept_tasks']}), "
        f"{len(excluded)} excluded, unresolved-at-generation share {rep['unresolved_at_generation_share']}, "
        f"{rep['recheck']['rechecks']} rechecks, {wall:.1f} s -> {out}" + (f"; report {rep_path}" if rep_path else "")
    )
    return 0


# --- merge ---------------------------------------------------------------------------------------------------------


class MergeError(ValueError):
    pass


def collect_shards(shard_dirs: list[Path]) -> tuple[dict[str, Any], dict[int, tuple[Path, dict[str, Any]]]]:
    """(common {key, backend, meta}, {scene index: (shard dir, scene result)}) from the shards' _scenes/ files."""
    head: dict[str, set[str]] = {"key": set(), "backend": set(), "split": set()}
    common: dict[str, Any] = {}
    got: dict[int, tuple[Path, dict[str, Any]]] = {}
    for d in shard_dirs:
        files = sorted((d / SCENES).glob("*.json"))
        if not files:
            raise MergeError(f"{d}: no scene checkpoints in {d / SCENES}")
        for f in files:
            doc = json.loads(f.read_text(encoding="utf-8"))
            if "meta" not in doc:
                raise MergeError(f"{f}: checkpoint without meta (written by an older ptw.gen.run); regenerate it")
            head["key"].add(doc["key"])
            head["backend"].add(doc["backend"])
            head["split"].add(doc["meta"]["split"])
            common = {"key": doc["key"], "backend": doc["backend"], "meta": doc["meta"]}
            res = doc["scene"]
            split, index = parse_scene_id(res["scene_id"])
            if split != doc["meta"]["split"]:
                raise MergeError(f"{f}: scene {res['scene_id']} is not in split {doc['meta']['split']!r}")
            if index in got:
                raise MergeError(f"scene {res['scene_id']} is in two shard directories: {got[index][0]} and {d}")
            got[index] = (d, res)
    for what, vals in head.items():
        if len(vals) > 1:
            raise MergeError(f"mixed checkpoint {what}s across the shard directories: {sorted(vals)}")
    return common, got


def merge_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m ptw.gen.run merge", description="merge shard directories")
    ap.add_argument("shards", nargs="+", help="shard output directories (each with _scenes/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0, help="first scene index of the declared range")
    ap.add_argument("--n-scenes", type=int, default=None, help="scenes in the declared range (default: the split's)")
    ap.add_argument("--partial", action="store_true", help="merge an incomplete set (marked partial in yield.json)")
    ap.add_argument("--config", default=None, help="datagen config the shards used (default configs/datagen.yaml)")
    ap.add_argument("--report", default=None, help="run report (default <out>/report.json)")
    a = ap.parse_args(argv)
    if a.config:
        os.environ[DATAGEN_CONFIG_ENV] = str(Path(a.config).resolve())
    cfg = load_datagen_config()
    out = Path(a.out)
    try:
        shard_dirs = [Path(d) for d in a.shards]
        if out.resolve() in {d.resolve() for d in shard_dirs}:
            raise MergeError("--out must not be one of the shard directories")
        common, got = collect_shards(shard_dirs)
        meta, version = common["meta"], common["backend"]
        split = meta["split"]
        if version.startswith("stub-") and "data" in out.resolve().parts:
            raise MergeError(f"refusing to write stub-backend output under a data/ directory ({out})")
        if meta["datagen_config_sha"] != config_hash(cfg):
            raise MergeError("the shards were generated with a different datagen config than --config")
        n = a.n_scenes if a.n_scenes is not None else int(cfg["splits"][split])
        expected = list(range(a.start, a.start + n))
        outside = sorted(set(got) - set(expected))
        if outside:
            raise MergeError(f"{len(outside)} scenes outside the declared range [{a.start}, {a.start + n}): "
                             f"{[scene_id_for(split, i) for i in outside[:10]]}")  # fmt: skip
        missing = [i for i in expected if i not in got]
        if missing and not a.partial:
            raise MergeError(f"{len(missing)} of {n} scenes missing (first: "
                             f"{[scene_id_for(split, i) for i in missing[:10]]}); use --partial to inspect")  # fmt: skip
    except MergeError as e:
        print(f"error: merge: {e}", file=sys.stderr)
        return 2
    scenes = [got[i][1] for i in expected if i in got]
    rep = run_report(scenes, split, 0, 1, expected, version, cfg, meta["recheck_s"], meta["cap"])
    if missing:
        rep["partial"] = {"merged_scenes": len(scenes), "missing_scenes": [scene_id_for(split, i) for i in missing]}
    tasks, excluded = write_outputs(out, scenes, rep)
    copied = 0
    for i in expected:
        if i not in got:
            continue
        src_dir, res = got[i]
        for t in res["tasks"]:
            for p in t["image_paths"].values():
                src, dst = src_dir / p, out / p
                if src.is_file() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    copied += 1
    prov = {"key": common["key"], "backend": version, "split": split, "partial": bool(missing),
            "shards": [{"dir": str(d), "scenes": sum(v[0] == d for v in got.values())} for d in shard_dirs],
            "images_copied": copied}  # fmt: skip
    _write(out / "merge.json", json.dumps(prov, indent=2) + "\n")
    rep_path = Path(a.report) if a.report else None
    if rep_path is None:
        rep_path = out / "report.json"
    if rep_path is not None:
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        _write(rep_path, json.dumps({**rep, "merge": prov}, indent=2) + "\n")
    print(f"merge: {len(scenes)} scenes from {len(shard_dirs)} shards -> {out}: {len(tasks)} kept tasks, "
          f"{len(excluded)} excluded{' (PARTIAL)' if missing else ''}; {copied} images copied")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
