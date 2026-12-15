"""Aggregate scored rows into comparisons, tables and results/metrics.json.

The rows file (configs/eval/rows.yaml) names, per split, the tasks file and the result directory of each row.
Comparisons use the scene-clustered paired bootstrap in ptw.eval.stats.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import yaml

from ptw.core.config import ROOT
from ptw.eval import score as sc
from ptw.eval import taxonomy as tx
from ptw.eval.stats import cluster_bootstrap, paired_cluster_bootstrap, stratum_difference_bootstrap

SCHEMA = "metrics-v1"
N_BOOT = 10_000
ROLES = ("zs_small", "zs_large", "large_feedback", "sft_main", "grpo_main", "sft_blind", "sft_privileged")
DEFAULT_PRIMARY = "test"
DEFAULT_HELDOUT = ("heldout_large", "heldout_human")
SPLIT_ALIASES = {"heldout_large_scenes": "heldout_large"}
DIFFICULTY_STRATA = ("d0", "d1", "d2", "d1_d2")
DEV_ROW_PREFIX = "grpo_dev_ckpt"
CPU_FIELD = "Model name:"
TASKS_SHA_KEYS = ("tasks_sha256", "tasks_file_sha256")
TASKS_PATH_KEYS = ("tasks_path", "tasks_file", "tasks")

MULTIPLICITY_NOTE = (
    "Intervals are unadjusted 95% scene-clustered percentile intervals (n_boot resamples). grpo_vs_sft is the primary "
    "comparison; the others are secondary, context or descriptive."
)

_PAIRED = "paired"
_WITHIN = "within_row"
COMPARISONS: tuple[dict[str, Any], ...] = (
    {
        "id": "grpo_vs_sft",
        "priority": "primary",
        "kind": _PAIRED,
        "a": "grpo_main",
        "b": "sft_main",
        "metric": "S_confirmed",
        "strata": ("overall",),
        "splits": ("primary",),
    },
    {
        "id": "grpo_vs_sft_by_difficulty",
        "priority": "secondary",
        "kind": _PAIRED,
        "a": "grpo_main",
        "b": "sft_main",
        "metric": "S_confirmed",
        "strata": ("d1_d2", "d0", "d1", "d2", "dependency"),
        "splits": ("primary",),
    },
    {
        "id": "grpo_vs_sft_heldout",
        "priority": "secondary",
        "kind": _PAIRED,
        "a": "grpo_main",
        "b": "sft_main",
        "metric": "S_confirmed",
        "strata": ("overall", "d1_d2", "d0", "d1", "d2", "dependency"),
        "splits": ("heldout",),
    },
    {
        "id": "grpo_vs_sft_executability",
        "priority": "secondary",
        "kind": _PAIRED,
        "a": "sft_main",  # positive = GRPO has fewer executability failures
        "b": "grpo_main",
        "metric": "executability_failure",
        "strata": ("overall",),
        "splits": ("primary",),
    },
    {
        "id": "grpo_vs_zs_large",
        "priority": "context",
        "kind": _PAIRED,
        "a": "grpo_main",
        "b": "zs_large",
        "metric": "S_confirmed",
        "strata": ("overall", "d1_d2"),
        "splits": ("primary",),
    },
    {
        "id": "privileged_vs_main",
        "priority": "secondary",
        "kind": _PAIRED,
        "a": "sft_privileged",
        "b": "sft_main",
        "metric": "S_confirmed",
        "strata": ("overall", "d0", "d1", "d2"),
        "splits": ("primary",),
    },
    {
        "id": "main_vs_blind",
        "priority": "secondary",
        "kind": _PAIRED,
        "a": "sft_main",
        "b": "sft_blind",
        "metric": "S_confirmed",
        "strata": ("overall", "d0", "d1", "d2"),
        "splits": ("primary",),
    },
    {
        "id": "zs_small_d0_vs_d1_d2",
        "priority": "descriptive",
        "kind": _WITHIN,
        "a": "zs_small",
        "b": None,
        "metric": "S_confirmed",
        "strata": ("d0_vs_d1_d2",),
        "splits": ("primary",),
    },
    {
        "id": "zs_large_d0_vs_d1_d2",
        "priority": "descriptive",
        "kind": _WITHIN,
        "a": "zs_large",
        "b": None,
        "metric": "S_confirmed",
        "strata": ("d0_vs_d1_d2",),
        "splits": ("primary",),
    },
)

# Fields of metrics.json that must equal the recomputation exactly.
CROSS_CHECK: tuple[tuple[str, ...], ...] = (
    *(
        ("feasible", k)
        for k in (
            "n",
            "n_success",
            "n_unresolved",
            "n_failures",
            "outcomes",
            "S_confirmed",
            "S_resolved",
            "unresolved_rate",
        )
    ),  # fmt: skip
    *(
        ("infeasible", k)
        for k in (
            "n_infeasible",
            "n_refused_infeasible",
            "n_refused_feasible",
            "n_planned_infeasible",
            "n_format_infeasible",
            "precision",
            "recall",
            "reason_accuracy",
            "false_refusal_rate",
        )
    ),  # fmt: skip
    ("label_contradictions", "n"),
    ("taxonomy", "all", "primary"),
    ("taxonomy", "feasible", "primary"),
    ("taxonomy", "infeasible", "primary"),
    ("taxonomy", "all", "other"),
)


class AggregateRefusal(ValueError):
    """The inputs cannot be aggregated into reportable numbers; nothing is written."""


# --- small helpers --------------------------------------------------------------------------------------------------


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(p: str | Path) -> Path:
    """A config path: absolute as given, else relative to the repository root."""
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def norm_split(name: str) -> str:
    return SPLIT_ALIASES.get(str(name), str(name))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _is_todo(v: Any) -> bool:
    return v is None or (isinstance(v, str) and v.strip().upper().startswith("TODO"))


def _dig(d: Any, keys: Sequence[str]) -> Any:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return "<absent>"
        d = d[k]
    return d


def _dep_types(t: dict[str, Any]) -> list[str]:
    return sorted({d["type"] for d in t.get("dependencies") or []}) or ["none"]


def _stratum_pred(stratum: str) -> Callable[[dict[str, Any]], bool]:
    if stratum == "overall":
        return lambda t: True
    if stratum == "d1_d2":
        return lambda t: t.get("difficulty") in ("d1", "d2")
    if stratum.startswith("dependency:"):
        dep = stratum.split(":", 1)[1]
        return lambda t: dep in _dep_types(t)
    return lambda t: str(t.get("difficulty") or "null") == stratum


# --- config ---------------------------------------------------------------------------------------------------------


def _row_spec(role: str, v: Any) -> dict[str, Any]:
    """Normalized row spec: {"pending": True, "planned": ...} or {"dir", "rollouts", "metrics", "subset"}."""
    if _is_todo(v):
        return {"pending": True, "planned": v}
    if isinstance(v, str):
        v = {"dir": v}
    if not isinstance(v, dict) or "dir" not in v:
        raise AggregateRefusal(f"row {role}: expected a row dir, a mapping with `dir`, null or 'TODO ...', got {v!r}")
    if v.get("todo") or _is_todo(v["dir"]):
        return {"pending": True, "planned": v["dir"]}
    unknown = set(v) - {"dir", "rollouts", "metrics", "subset", "todo"}
    if unknown:
        raise AggregateRefusal(f"row {role}: unknown keys {sorted(unknown)}")
    return {"pending": False, "dir": str(v["dir"]), "rollouts": v.get("rollouts"), "metrics": v.get("metrics"),
            "subset": v.get("subset")}  # fmt: skip


def load_config(path: Path | str) -> dict[str, Any]:
    """Parse and normalize the row config (split aliases, labels, row specs)."""
    try:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        raise AggregateRefusal(
            f"{path}: cannot read the row config ({type(e).__name__}: {e})".replace("\n", " ")
        ) from e
    if not isinstance(raw.get("splits"), dict):
        raise AggregateRefusal(f"{path}: no `splits` mapping")
    splits: dict[str, dict[str, Any]] = {}
    for key, spec in raw["splits"].items():
        spec = spec or {}
        label = norm_split(spec.get("label", key))
        if label in splits:
            raise AggregateRefusal(f"{path}: split label {label!r} appears twice")
        rows_raw = spec.get("rows") or {}
        bad = sorted(set(rows_raw) - set(ROLES))
        if bad:
            raise AggregateRefusal(f"{path}: split {label}: unknown roles {bad}; roles are {list(ROLES)}")
        rows = {r: _row_spec(r, rows_raw.get(r)) for r in ROLES}
        tasks = spec.get("tasks")
        if _is_todo(tasks) and any(not s["pending"] for s in rows.values()):
            raise AggregateRefusal(f"{path}: split {label} maps rows but has no tasks file")
        pin = spec.get("tasks_sha256")
        src = spec.get("require_instruction_source")
        splits[label] = {"key": str(key), "tasks": None if _is_todo(tasks) else str(tasks), "rows": rows,
                         "tasks_sha256": None if _is_todo(pin) else str(pin),
                         "record_split": norm_split(spec.get("record_split", label)),
                         "require_instruction_source": None if _is_todo(src) else str(src)}  # fmt: skip
    return {
        "primary_split": norm_split(raw.get("primary_split", DEFAULT_PRIMARY)),
        "heldout_splits": [norm_split(s) for s in raw.get("heldout_splits", DEFAULT_HELDOUT)],
        "splits": splits,
    }


# --- tasks ----------------------------------------------------------------------------------------------------------


def check_split_tasks(split: str, spec: dict[str, Any], tasks: dict[str, Any]) -> None:
    """Optional per-split guards from the config."""
    want_split = spec.get("record_split") or split
    if tasks["info"]["record_splits"] != [want_split]:
        raise AggregateRefusal(f"split {split}: tasks file {tasks['path']} holds records of split(s) "
                               f"{tasks['info']['record_splits']}, expected only {want_split!r} (set `record_split` "
                               "if the label differs on purpose)")  # fmt: skip
    pin = spec.get("tasks_sha256")
    if pin and tasks["sha256"] != pin:
        raise AggregateRefusal(f"split {split}: tasks file {tasks['path']} has sha256 {tasks['sha256']}, the config "
                               f"pins {pin}")  # fmt: skip
    want = spec.get("require_instruction_source")
    if want:
        got = sorted({str(t.get("instruction_source")) for t in tasks["certified"].values()})
        if got != [want]:
            raise AggregateRefusal(f"split {split}: certified tasks have instruction_source {got}, the config requires "
                                   f"only {want!r}")  # fmt: skip
    tasks["info"]["tasks_sha256_pinned"] = bool(pin)
    tasks["info"]["instruction_sources"] = sorted({str(t.get("instruction_source")) for t in tasks["by_id"].values()})


def load_tasks(path_str: str) -> dict[str, Any]:
    p = resolve(path_str)
    if not p.is_file():
        raise AggregateRefusal(f"tasks file {path_str} not found")
    by_id: dict[str, dict[str, Any]] = {}
    for t in _jsonl(p):
        if t["task_id"] in by_id:
            raise AggregateRefusal(f"tasks file {path_str}: duplicate task_id {t['task_id']}")
        by_id[t["task_id"]] = t
    cert = {k: t for k, t in by_id.items() if sc.task_status(t) in ("feasible", "infeasible")}
    stub = sorted(
        {str(t.get("verifier_version")) for t in cert.values() if str(t.get("verifier_version")).startswith("stub")}
    )
    if stub:
        raise AggregateRefusal(f"tasks file {path_str}: stub-labelled tasks {stub}")
    feas = [t for t in cert.values() if t["label"] == "feasible"]
    digest = sha256_file(p)
    return {
        "path": path_str,
        "file": p,
        "sha256": digest,
        "by_id": by_id,
        "certified": cert,
        "info": {
            "path": path_str,
            "sha256": digest,
            "n_tasks": len(by_id),
            "n_certified": len(cert),
            "n_feasible": len(feas),
            "n_infeasible": len(cert) - len(feas),
            "n_scenes_feasible": len({t["scene_id"] for t in feas}),
            "record_splits": sorted({norm_split(str(t.get("split"))) for t in by_id.values()}),
        },
    }


def _subset_ids(path_str: str) -> list[str]:
    p = resolve(path_str)
    if not p.is_file():
        raise AggregateRefusal(f"subset file {path_str} not found")
    text = p.read_text()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(x)["task_id"] for x in text.splitlines() if x.strip()]
    if isinstance(obj, dict):
        obj = obj.get("task_ids")
    if not isinstance(obj, list):
        raise AggregateRefusal(f"subset file {path_str}: expected a list or {{'task_ids': [...]}}")
    return [str(x) for x in obj]


# --- one row --------------------------------------------------------------------------------------------------------


def cpu_class(row_dir: Path) -> tuple[str | None, list[dict[str, str]]]:
    """(CPU class or None if the row has no host file, [{path, sha256, cpu}]); host files must agree."""
    files = sorted(row_dir.glob("host_*.txt"))
    seen = []
    for f in files:
        names = [ln.split(CPU_FIELD, 1)[1].strip() for ln in f.read_text().splitlines() if ln.startswith(CPU_FIELD)]
        if len(names) != 1 or not names[0]:
            raise AggregateRefusal(f"{f}: expected one '{CPU_FIELD}' line")
        seen.append({"file": f.name, "sha256": sha256_file(f), "cpu": names[0]})
    classes = sorted({s["cpu"] for s in seen})
    if len(classes) > 1:
        raise AggregateRefusal(f"{row_dir}: host files disagree on the CPU class: {classes}")
    return (classes[0] if classes else None), seen


def _stratum_block(recs: Sequence[dict[str, Any]], tasks: dict[str, dict[str, Any]], n_boot: int, seed: int):
    n = len(recs)
    succ = sum(r["outcome"] == "success" for r in recs)
    unres = sum(r["outcome"] == "unresolved" for r in recs)
    ci = None
    if n:
        ci = cluster_bootstrap([tasks[r["task_id"]]["scene_id"] for r in recs],
                               [float(r["outcome"] == "success") for r in recs], n_boot, 0.95, seed)  # fmt: skip
    return {"n": n, "n_success": succ, "n_unresolved": unres, "S_confirmed": succ / n if n else None,
            "unresolved_rate": unres / n if n else None, "ci95": ci}  # fmt: skip


def _tasks_file_check(prov: dict[str, Any], tasks: dict[str, Any], where: str) -> str:
    for k in TASKS_SHA_KEYS:
        if prov.get(k):
            if prov[k] != tasks["sha256"]:
                raise AggregateRefusal(f"{where}: the row's tasks file sha256 {prov[k]} is not the split's tasks file "
                                       f"{tasks['path']} ({tasks['sha256']})")  # fmt: skip
            return "sha256 matches"
    for k in TASKS_PATH_KEYS:
        v = prov.get(k)
        if isinstance(v, str) and v:
            if Path(v).name != tasks["file"].name:
                raise AggregateRefusal(f"{where}: the row's tasks file {v} is not the split's tasks file "
                                       f"{tasks['path']}")  # fmt: skip
            return "file name matches (no sha256 recorded)"
    return "tasks file not recorded by row"


def load_row(
    split: str, role: str, spec: dict[str, Any], tasks: dict[str, Any], *, n_boot: int, seed: int
) -> dict[str, Any]:
    """Load, check and recompute one row; raises AggregateRefusal on any guard."""
    where = f"{split}/{role}"
    d = resolve(spec["dir"])
    for key in ("dir", "rollouts", "metrics"):
        if spec.get(key):
            pth = resolve(spec[key])
            if any(part.startswith(DEV_ROW_PREFIX) for part in (pth if key == "dir" else pth.parent).parts):
                raise AggregateRefusal(f"{where}: {spec[key]} is in a {DEV_ROW_PREFIX}* row (dev checkpoint "
                                       "rows are not aggregated)")  # fmt: skip
    outside = [spec[k] for k in ("rollouts", "metrics") if spec.get(k) and resolve(spec[k]).parent != d]
    rp = resolve(spec["rollouts"]) if spec["rollouts"] else d / "rollouts.jsonl"
    mp = resolve(spec["metrics"]) if spec["metrics"] else d / "metrics.json"
    if not rp.is_file():
        raise AggregateRefusal(f"{where}: rollouts file {rp} not found (unproduced rows are null or 'TODO ...')")
    if not mp.is_file():
        raise AggregateRefusal(f"{where}: metrics file {mp} not found")
    m = json.loads(mp.read_text())
    vv = m.get("verifier_version")
    if m.get("dev_only"):
        raise AggregateRefusal(f"{where}: metrics.json is dev_only ({m.get('WARNING', 'no reason given')})")
    if not vv:
        raise AggregateRefusal(f"{where}: metrics.json has no verifier_version")
    if str(vv).startswith("stub") or str(m.get("backend", "")).startswith("stub"):
        raise AggregateRefusal(f"{where}: stub backend {m.get('backend')!r} / {vv!r}")
    mism = (m.get("version_check") or {}).get("mismatch")
    if mism:
        raise AggregateRefusal(f"{where}: metrics.json version_check.mismatch {mism}")

    cert = tasks["certified"]
    recs: dict[str, dict[str, Any]] = {}
    for r in _jsonl(rp):
        for k in ("task_id", "label", "outcome", "verifier_version", "taxonomy"):
            if k not in r:
                raise AggregateRefusal(f"{where}: a rollout has no {k!r}")
        if r["task_id"] in recs:
            raise AggregateRefusal(f"{where}: duplicate rollout for task {r['task_id']}")
        recs[r["task_id"]] = r
    subset = None
    if spec["subset"]:
        sub_ids = _subset_ids(spec["subset"])
        if len(set(sub_ids)) != len(sub_ids):
            raise AggregateRefusal(f"{where}: subset file {spec['subset']} has duplicate task ids")
        out = [i for i in sub_ids if i not in cert]
        if out:
            raise AggregateRefusal(f"{where}: {len(out)} subset task ids are not certified tasks of {split}, e.g. "
                                   f"{out[0]}")  # fmt: skip
        subset = {"path": spec["subset"], "sha256": sha256_file(resolve(spec["subset"])), "n": len(sub_ids)}
        expected = set(sub_ids)
    else:
        expected = set(cert)
    extra = sorted(set(recs) - expected)
    if extra:
        raise AggregateRefusal(f"{where}: rollouts for {len(extra)} tasks outside the row's task set of {split}, e.g. "
                               f"{extra[0]} (wrong tasks file?)")  # fmt: skip
    missing = [i for i in cert if i in expected and i not in recs]
    if missing:
        raise AggregateRefusal(f"{where}: no rollout for {len(missing)} certified task(s) of {split}, e.g. "
                               f"{missing[0]} (a row scored on a subset needs `subset:`)")  # fmt: skip
    ordered = [recs[i] for i in cert if i in expected]  # tasks-file order
    for r in ordered:
        t = cert[r["task_id"]]
        rv, tv = str(r["verifier_version"]), str(t.get("verifier_version"))
        if rv.startswith("stub"):
            raise AggregateRefusal(f"{where}: stub rollout version {rv!r}")
        if rv != vv or tv != vv:
            raise AggregateRefusal(f"{where}: verifier_version differs on task {t['task_id']}: metrics.json {vv}, "
                                   f"rollout {rv}, task {tv}")  # fmt: skip
        if r["label"] != t["label"]:
            raise AggregateRefusal(f"{where}: rollout label {r['label']!r} differs from task {t['task_id']}'s "
                                   f"{t['label']!r}")  # fmt: skip
        if r.get("scene_id") is not None and r["scene_id"] != t["scene_id"]:
            raise AggregateRefusal(f"{where}: rollout scene_id {r['scene_id']} differs from task {t['task_id']}'s")

    re_m = sc.compute_metrics(ordered, cert, n_boot=n_boot, seed=seed)
    for keys in CROSS_CHECK:
        a, b = _dig(m, keys), _dig(re_m, keys)
        if a != b:
            raise AggregateRefusal(f"{where}: cross-check failed: metrics.json {'.'.join(keys)} = {a!r}, recomputed "
                                   f"from rollouts {b!r}")  # fmt: skip
    a = {k: (v.get("n"), v.get("n_success")) for k, v in (m.get("by_difficulty") or {}).items()}
    b = {k: (v["n"], v["n_success"]) for k, v in re_m["by_difficulty"].items()}
    if a != b:
        raise AggregateRefusal(f"{where}: cross-check failed: by_difficulty {a} vs recomputed {b}")

    cpu, hosts = cpu_class(d)
    prov_in = m.get("provenance") or {}
    prov: dict[str, Any] = {
        "model": prov_in.get("model"),
        "runner": prov_in.get("runner"),
        "model_fingerprint_sha256": (prov_in.get("model_fingerprint") or {}).get("sha256"),
        "prompt_variant": prov_in.get("prompt_variant"),
        "tasks_file_check": _tasks_file_check(
            {**prov_in, **{k: m[k] for k in (*TASKS_SHA_KEYS, *TASKS_PATH_KEYS) if m.get(k)}}, tasks, where
        ),
    }
    files: dict[str, Any] = {
        "dir": spec["dir"],
        "rollouts": {"path": str(spec["rollouts"] or Path(spec["dir"]) / "rollouts.jsonl"), "sha256": sha256_file(rp)},
        "metrics": {"path": str(spec["metrics"] or Path(spec["dir"]) / "metrics.json"), "sha256": sha256_file(mp)},
        "hosts": hosts,
        "overrides_outside_dir": outside,
    }
    mpp = d / "merge_provenance.json"
    if mpp.is_file():
        prov["grpo_provenance"] = json.loads(mpp.read_text()).get("grpo_provenance")
        files["merge_provenance"] = {"path": str(Path(spec["dir"]) / mpp.name), "sha256": sha256_file(mpp)}

    feas = [r for r in ordered if r["label"] == "feasible"]
    f = re_m["feasible"]
    feasible = {k: f[k] for k in ("n", "n_success", "n_unresolved", "n_failures", "outcomes", "S_confirmed",
                                  "S_resolved", "unresolved_rate")}  # fmt: skip
    feasible["ci95"] = {"S_confirmed": f["ci95"].get("S_confirmed"), "S_resolved": f["ci95"].get("S_resolved")}
    diffs = sorted({str(cert[r["task_id"]].get("difficulty") or "null") for r in feas} - set(DIFFICULTY_STRATA))
    by_diff = {
        s: _stratum_block([r for r in feas if _stratum_pred(s)(cert[r["task_id"]])], cert, n_boot, seed)
        for s in (*DIFFICULTY_STRATA, *diffs)
    }
    deps = sorted({x for r in feas for x in _dep_types(cert[r["task_id"]])})
    by_dep = {
        x: _stratum_block([r for r in feas if x in _dep_types(cert[r["task_id"]])], cert, n_boot, seed) for x in deps
    }
    taxo = {k: re_m["taxonomy"][k] for k in ("feasible", "infeasible", "all")}
    block: dict[str, Any] = {
        "status": "ok",
        "verifier_version": vv,
        "cpu_class": cpu,
        "provenance": prov,
        "files": files,
        "subset": subset,
        "feasible": feasible,
        "by_difficulty": by_diff,
        "by_dependency": by_dep,
        "refusal": re_m["infeasible"],
        "label_contradictions": re_m["label_contradictions"],
        "taxonomy": taxo,
        "efficiency": m.get("efficiency"),
        "cross_check": {"status": "agree", "fields": [".".join(k) for k in CROSS_CHECK] + ["by_difficulty.n"]},
    }
    if "feedback" in m:
        block["feedback"] = m["feedback"]
    # internal (stripped before output): per-task outcome and primary cause, feasible ids in tasks-file order
    block["_outcomes"] = {r["task_id"]: (r["outcome"], (r.get("taxonomy") or {}).get("primary")) for r in ordered}
    block["_feasible_ids"] = [r["task_id"] for r in feas]
    return block


# --- comparisons ----------------------------------------------------------------------------------------------------


def _score(metric: str, outcome: tuple[str, str | None]) -> float:
    o, primary = outcome
    if metric == "S_confirmed":
        return float(o == "success")
    if metric == "executability_failure":
        return float(o != "success" and primary in tx.EXECUTABILITY)
    raise ValueError(metric)


def _expand_strata(entry: dict[str, Any], tasks: dict[str, Any] | None) -> list[str]:
    out = []
    for s in entry["strata"]:
        if s != "dependency":
            out.append(s)
        elif tasks is None:
            out.append("dependency:*")
        else:
            feas = [t for t in tasks["certified"].values() if t["label"] == "feasible"]
            out.extend(f"dependency:{x}" for x in sorted({x for t in feas for x in _dep_types(t)}))
    return out


def _record(entry: dict[str, Any], split: str, stratum: str, **kw: Any) -> dict[str, Any]:
    rec = {
        "id": entry["id"],
        "priority": entry["priority"],
        "split": split,
        "stratum": stratum,
        "metric": entry["metric"],
        "a": entry["a"],
        "b": entry["b"],
        "status": "ok",
        "missing": [],
        "cpu_class": None,
        "diff": None,
        "lo": None,
        "hi": None,
        "p_le_0": None,
        "n_tasks": None,
        "n_scenes": None,
        "note": None,
        "detail": None,
    }
    rec.update(kw)
    return rec


def _pair_cpu(rows: Sequence[dict[str, Any]], names: Sequence[str], where: str) -> str:
    classes = [r["cpu_class"] for r in rows]
    if any(c is None for c in classes):
        return "unknown"
    if len(set(classes)) > 1:
        raise AggregateRefusal(f"{where}: rows {list(names)} were scored on different CPU classes {classes}")
    return classes[0]


def comparisons(
    cfg: dict[str, Any], rows: dict[str, dict[str, Any]], tasks: dict[str, dict[str, Any]], *, n_boot: int, seed: int
) -> list[dict[str, Any]]:
    out = []
    for e in COMPARISONS:
        splits = [s for tok in e["splits"] for s in ([cfg["primary_split"]] if tok == "primary"
                                                     else cfg["heldout_splits"])]  # fmt: skip
        for split in splits:
            tk = tasks.get(split)
            roles = [r for r in (e["a"], e["b"]) if r is not None]
            for stratum in _expand_strata(e, tk):
                where = f"{e['id']} on {split}/{stratum}"
                have = rows.get(split, {})
                missing = [r for r in roles if have.get(r, {}).get("status") != "ok"]
                if missing:
                    note = None if split in cfg["splits"] else f"split {split} not in the config"
                    out.append(_record(e, split, stratum, status="pending", missing=missing, note=note))
                    continue
                rs = [have[r] for r in roles]
                cpu = _pair_cpu(rs, roles, where)
                cert = tk["certified"]
                if e["kind"] == _PAIRED:
                    ra, rb = rs
                    if set(ra["_feasible_ids"]) != set(rb["_feasible_ids"]):
                        raise AggregateRefusal(f"{where}: the feasible task set of {e['a']} "
                                               f"({len(ra['_feasible_ids'])}) differs from {e['b']}'s "
                                               f"({len(rb['_feasible_ids'])}); paired rows need the same tasks")  # fmt: skip
                    pred = _stratum_pred(stratum)
                    ids = [i for i in ra["_feasible_ids"] if pred(cert[i])]
                    if not ids:
                        out.append(_record(e, split, stratum, status="skipped", cpu_class=cpu, n_tasks=0,
                                           note="no feasible task in this stratum"))  # fmt: skip
                        continue
                    res = paired_cluster_bootstrap(
                        [cert[i]["scene_id"] for i in ids],
                        [_score(e["metric"], ra["_outcomes"][i]) for i in ids],
                        [_score(e["metric"], rb["_outcomes"][i]) for i in ids],
                        n_boot=n_boot,
                        seed=seed,
                    )
                    out.append(_record(e, split, stratum, cpu_class=cpu, diff=res["diff"], lo=res["lo"], hi=res["hi"],
                                       p_le_0=res["p_le_0"], n_tasks=len(ids), n_scenes=res["n_scenes"]))  # fmt: skip
                else:
                    (ra,) = rs
                    ids = [i for i in ra["_feasible_ids"] if cert[i].get("difficulty") in ("d0", "d1", "d2")]
                    in_a = [cert[i]["difficulty"] == "d0" for i in ids]
                    if not any(in_a) or all(in_a):
                        out.append(_record(e, split, stratum, status="skipped", cpu_class=cpu, n_tasks=len(ids),
                                           note="d0 or d1/d2 has no feasible task"))  # fmt: skip
                        continue
                    res = stratum_difference_bootstrap(
                        [cert[i]["scene_id"] for i in ids],
                        [_score(e["metric"], ra["_outcomes"][i]) for i in ids],
                        in_a,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    tf = ra["taxonomy"]["feasible"]
                    detail = {"n_a": res["n_a"], "n_b": res["n_b"], "n_boot_used": res["n_boot_used"],
                              "contrast": "d0 - d1_d2", "executability_n": tf["executability"]["n"],
                              "n_failed_feasible": tf["n_failed"],
                              "executability_share": tf["executability"]["share"]}  # fmt: skip
                    out.append(_record(e, split, stratum, cpu_class=cpu, diff=res["diff"], lo=res["lo"], hi=res["hi"],
                                       n_tasks=len(ids), n_scenes=res["n_scenes"], detail=detail))  # fmt: skip
    return out


# --- the run --------------------------------------------------------------------------------------------------------


def run(
    config_path: Path | str,
    *,
    n_boot: int = N_BOOT,
    seed: int = 0,
    allow_unknown_cpu_class: bool = False,
) -> dict[str, Any]:
    """Aggregate every configured row; returns the metrics dict."""
    cfg = load_config(config_path)
    tasks: dict[str, dict[str, Any]] = {}
    rows: dict[str, dict[str, Any]] = {}
    for split, spec in cfg["splits"].items():
        if spec["tasks"] is not None:
            tasks[split] = load_tasks(spec["tasks"])
            check_split_tasks(split, spec, tasks[split])
        rows[split] = {}
        for role, rs in spec["rows"].items():
            if rs["pending"]:
                rows[split][role] = {"status": "pending", "planned": rs["planned"]}
            else:
                rows[split][role] = load_row(split, role, rs, tasks[split], n_boot=n_boot, seed=seed)
    loaded = [(s, r, b) for s, rr in rows.items() for r, b in rr.items() if b["status"] == "ok"]
    versions = sorted({b["verifier_version"] for _, _, b in loaded})
    if len(versions) > 1:
        raise AggregateRefusal(f"one verifier for all rows (PLAN §1): found verifier_versions {versions}")
    unknown = [f"{s}/{r}" for s, r, b in loaded if b["cpu_class"] is None]
    if unknown and not allow_unknown_cpu_class:
        raise AggregateRefusal(f"no host_*.txt (CPU class unknown) in row(s) {unknown}; "
                               "--allow-unknown-cpu-class is for dry runs only")  # fmt: skip
    comps = comparisons(cfg, rows, tasks, n_boot=n_boot, seed=seed)

    reasons = []
    if allow_unknown_cpu_class:
        reasons.append(f"--allow-unknown-cpu-class: CPU class not established for {unknown or 'no row'}")
    if cfg["primary_split"] != DEFAULT_PRIMARY:
        reasons.append(f"primary_split is {cfg['primary_split']!r}, not {DEFAULT_PRIMARY!r} (dry run)")
    relabelled = sorted(s for s, sp in cfg["splits"].items() if sp["record_split"] != s)
    if relabelled:
        reasons.append(f"split(s) {relabelled} read tasks of another record split (record_split override)")
    no_sha = [f"{s}/{r}" for s, r, b in loaded if b["provenance"]["tasks_file_check"] != "sha256 matches"]
    if no_sha:
        reasons.append(f"row(s) {no_sha} record no tasks_sha256 (ptw.eval.score metrics.json head)")
    split_off = [f"{s}/{r}" for s, r, b in loaded if b["files"]["overrides_outside_dir"]]
    if split_off:
        reasons.append(f"row(s) {split_off} read rollouts/metrics outside their row dir (host files may not apply)")
    for _, _, b in loaded:
        b.pop("_outcomes")
        b.pop("_feasible_ids")
    for rr in rows.values():
        for b in rr.values():
            _compact_row(b)
    return {
        "schema": SCHEMA,
        "provisional": bool(reasons),
        "provisional_reasons": reasons,
        "inputs": {"primary_split": cfg["primary_split"], "heldout_splits": cfg["heldout_splits"]},
        "settings": {"n_boot": n_boot, "seed": seed},
        "notes": {"multiplicity": MULTIPLICITY_NOTE, "definitions": sc.DEFINITIONS},
        "rows": rows,
        "comparisons": comps,
    }


def _model_name(model: Any) -> Any:
    """A hub id for a Hugging Face cache path, the directory name for any other local path."""
    if not isinstance(model, str) or not model.startswith("/"):
        return model
    hub = next((part for part in Path(model).parts if part.startswith("models--")), None)
    return hub[len("models--") :].replace("--", "/") if hub else Path(model).name


def _compact_row(b: dict[str, Any]) -> None:
    """Keep the model name, runner, prompt variant and checkpoint step; drop file paths and hashes."""
    b.pop("files", None)
    if isinstance(b.get("feedback"), dict):
        for k in ("row", "round0_row", "subset_file", "subset_sha256", "tasks_file", "tasks_sha256"):
            b["feedback"].pop(k, None)
    if isinstance(b.get("subset"), dict):
        b["subset"] = {"n": b["subset"].get("n")}
    prov = b.get("provenance")
    if not isinstance(prov, dict):
        return
    model = prov.get("model")
    g = prov.get("grpo_provenance")
    b["provenance"] = {
        "model": _model_name(model),
        "runner": prov.get("runner"),
        "prompt_variant": prov.get("prompt_variant"),
        "checkpoint_step": g.get("checkpoint_step") if isinstance(g, dict) else prov.get("checkpoint_step"),
    }


def dumps(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=1, ensure_ascii=False) + "\n"


# --- tables ---------------------------------------------------------------------------------------------------------

Table = tuple[list[str], list[list[Any]]]


def _ci(block: dict[str, Any] | None) -> tuple[Any, Any]:
    return (block["lo"], block["hi"]) if block else (None, None)


def _ckpt(b: dict[str, Any]) -> Any:
    return (b.get("provenance") or {}).get("checkpoint_step")


def _overall_row(split: str, role: str, b: dict[str, Any]) -> list[Any]:
    if b["status"] != "ok":
        return [split, role, "pending", None, None, None, None, None, None, None, None, None, None, None]
    f = b["feasible"]
    return [split, role, "ok", b["provenance"]["model"], f["n"], f["n_success"], f["S_confirmed"],
            *_ci(f["ci95"]["S_confirmed"]), f["S_resolved"], *_ci(f["ci95"]["S_resolved"]), f["unresolved_rate"],
            _ckpt(b)]  # fmt: skip


_OVERALL_HEAD = ["split", "role", "status", "model", "n", "n_success", "S_confirmed", "S_confirmed_lo",
                 "S_confirmed_hi", "S_resolved", "S_resolved_lo", "S_resolved_hi", "unresolved_rate",
                 "ckpt_step"]  # fmt: skip


def tables(result: dict[str, Any]) -> dict[str, Table]:
    """Raw tables (header, rows) keyed by name; write_tables formats them as .md and .csv."""
    prim = result["inputs"]["primary_split"]
    rows = result["rows"]
    out: dict[str, Table] = {}
    pr = rows.get(prim, {})
    main = [_overall_row(prim, r, pr.get(r, {"status": "pending"}))[1:] for r in ROLES]
    for x, r in zip(main, ROLES, strict=True):
        x.append((pr.get(r) or {}).get("cpu_class"))
    out["main"] = (_OVERALL_HEAD[1:] + ["cpu_class"], main)
    held = []
    for s in result["inputs"]["heldout_splits"]:
        held += [_overall_row(s, r, rows.get(s, {}).get(r, {"status": "pending"})) for r in ROLES]
    out["heldout"] = (_OVERALL_HEAD, held)
    ok = [(s, r, b) for s, rr in rows.items() for r, b in rr.items() if b["status"] == "ok"]
    strat_head = ["split", "role", "stratum", "n", "n_success", "S_confirmed", "S_confirmed_lo", "S_confirmed_hi",
                  "unresolved_rate"]  # fmt: skip
    for name, key in (("by_difficulty", "by_difficulty"), ("by_dependency", "by_dependency")):
        out[name] = (strat_head, [[s, r, k, v["n"], v["n_success"], v["S_confirmed"], *_ci(v["ci95"]),
                                   v["unresolved_rate"]] for s, r, b in ok for k, v in b[key].items()])  # fmt: skip
    rk = ["n_infeasible", "n_refused_infeasible", "n_refused_feasible", "n_planned_infeasible", "n_format_infeasible",
          "precision", "recall", "reason_accuracy", "false_refusal_rate"]  # fmt: skip
    out["refusal"] = (["split", "role", *rk], [[s, r, *(b["refusal"][k] for k in rk)] for s, r, b in ok])
    th = ["split", "role", "scope", "n_failed"]
    for c in tx.CAUSES:
        th += [c, f"{c}_share"]
    th += ["executability", "executability_share", *tx.OTHER_LABELS]
    trows = []
    for s, r, b in ok:
        for scope in ("feasible", "infeasible"):
            t = b["taxonomy"][scope]
            row = [s, r, scope, t["n_failed"]]
            for c in tx.CAUSES:
                row += [t["primary"][c], t["primary_share"][c]]
            row += [t["executability"]["n"], t["executability"]["share"], *(t["other"][c] for c in tx.OTHER_LABELS)]
            trows.append(row)
    out["taxonomy"] = (th, trows)
    ch = ["id", "priority", "split", "stratum", "metric", "contrast", "diff", "diff_lo", "diff_hi",
          "p_le_0", "n_tasks", "n_scenes", "cpu_class", "status"]  # fmt: skip
    crows = []
    for c in result["comparisons"]:
        contrast = f"{c['a']} - {c['b']}" if c["b"] else f"{c['a']}: d0 - d1_d2"
        st = c["status"]
        if st == "pending":
            st = f"pending (missing: {', '.join(c['missing'])})"
        elif st == "skipped":
            st = f"skipped ({c['note']})"
        crows.append([c["id"], c["priority"], c["split"], c["stratum"], c["metric"], contrast,
                      c["diff"], c["lo"], c["hi"], c["p_le_0"], c["n_tasks"], c["n_scenes"], c["cpu_class"], st])  # fmt: skip
    out["comparisons"] = (ch, crows)
    return out


def _fmt(v: Any, signed: bool = False) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:+.3f}" if signed else f"{v:.3f}"
    return str(v)


def to_markdown(head: list[str], rows: list[list[Any]], banner: str | None = None) -> str:
    """Columns X, X_lo, X_hi become "X [lo, hi]"; X, X_share become "X (share)"; diff columns are signed."""
    cols: list[tuple[str, Callable[[list[Any]], str]]] = []
    idx = {h: i for i, h in enumerate(head)}
    for h in head:
        if h.endswith(("_lo", "_hi", "_share")) and (h.rsplit("_", 1)[0] in idx):
            continue
        i, signed = idx[h], h == "diff"
        if f"{h}_lo" in idx and f"{h}_hi" in idx:
            lo, hi = idx[f"{h}_lo"], idx[f"{h}_hi"]

            def cell(r, i=i, lo=lo, hi=hi, signed=signed):
                if r[i] is None:
                    return "—"
                return f"{_fmt(r[i], signed)} [{_fmt(r[lo], signed)}, {_fmt(r[hi], signed)}]"

            cols.append((f"{h} [95% CI]", cell))
        elif f"{h}_share" in idx:
            sh = idx[f"{h}_share"]
            cols.append((f"{h} (share)", lambda r, i=i, sh=sh: f"{_fmt(r[i])} ({_fmt(r[sh])})"))
        elif h == "p_le_0":
            cols.append((h, lambda r, i=i: "<0.001" if r[i] is not None and 0 < r[i] < 0.001 else _fmt(r[i])))
        else:
            cols.append((h, lambda r, i=i, signed=signed: _fmt(r[i], signed)))
    lines = [f"**{banner}**", ""] if banner else []
    lines.append("| " + " | ".join(c for c, _ in cols) + " |")
    lines.append("|" + "|".join(" --- " for _ in cols) + "|")
    lines += ["| " + " | ".join(f(r) for _, f in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write_tables(result: dict[str, Any], out_dir: Path | str) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    banner = None
    if result["provisional"]:
        banner = "PROVISIONAL: " + "; ".join(result["provisional_reasons"])
    paths = []
    for name, (head, rows) in tables(result).items():
        md = out_dir / f"{name}.md"
        md.write_text(to_markdown(head, rows, banner))
        cp = out_dir / f"{name}.csv"
        with open(cp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            if banner:
                f.write(f"# {banner}\n")  # comment line (pandas: comment="#")
            w.writerow(head)
            w.writerows([["" if v is None else v for v in r] for r in rows])
        paths += [md, cp]
    return paths
