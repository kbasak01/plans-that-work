"""Feedback loop for the large-model baseline: up to three revisions per task.

Each revision sees the failing action, the verifier's outcome and reason, the executable prefix and a render of the
scene after that prefix.

    python -m ptw.eval.feedback subset ...
    python -m ptw.eval.feedback round --k K ...
    python -m ptw.eval.feedback summarize ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ptw.core.config import ROOT, load_objects_config, load_verifier_config
from ptw.core.predicates import GoalChecker
from ptw.core.scene import Catalog, Scene
from ptw.eval import score as sc
from ptw.eval.stats import cluster_bootstrap, paired_cluster_bootstrap
from ptw.verifier.sequential import normalize_goal

RESULTS_DIR = ROOT / "results"
SUBSET_PATH = ROOT / "results" / "feedback_subset.json"
SUBSET_N = 250
SUBSET_SEED = 20261210
MAX_REVISIONS = 3
VARIANT = "main"
N_BOOT = 10_000
INFEASIBLE = "infeasible"
STOPS = ("success", "refused", "format", "unresolved", "goal_at_prefix", "cap", "label_contradiction", "action_budget")
ACTION_BUDGET = "total"
STALE_PREDICTIONS = "predictions.stale.jsonl"
SUBSET_RULE = (
    "Certified test tasks only (ptw.eval.score.task_status; excluded tasks never enter). Strata: 'infeasible' "
    "(certified infeasible) and the feasible difficulties (field `difficulty`: d0, d1, d2). Quotas proportional to "
    "the input's stratum counts by largest remainder (floor of n*pop/total, the rest one each by largest fractional "
    "part, ties by stratum name). Within a stratum: random.Random(seed + int(sha256(stratum)[:8], 16)) shuffles the "
    "sorted scene ids, then each scene's tasks (sorted by task_id) in that scene order; tasks are drawn round-robin over "
    "the shuffled scenes (one task per scene per pass) until the quota. n >= the population takes every task."
)

Log = Callable[[str], None]
RenderFn = Callable[[Scene, Catalog, Path, str], dict[str, Any]]


class FeedbackError(RuntimeError):
    """An input that the loop must not run or summarize on (stale round, version mix, CPU-class mix...)."""


# --- io -------------------------------------------------------------------------------------------------------------
def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, path)
    return path


def write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)
    return path


def file_sha256(path: str | Path) -> str:
    return sc.file_sha256(path)


def default_catalog() -> Catalog:
    return Catalog(load_objects_config(), load_verifier_config())


def round_row(row: str, k: int) -> str:
    return f"{row}_r{k}"


def action_cap(task: dict[str, Any], catalog: Catalog | None = None) -> int:
    """The ORIGINAL task's action cap: its max_actions, else the verifier config's plan.max_actions."""
    if task.get("max_actions"):
        return int(task["max_actions"])
    vcfg = catalog.vcfg if catalog is not None else load_verifier_config()
    return int(vcfg["plan"]["max_actions"])


def scene_hash(scene: dict[str, Any]) -> str:
    """Short sha256 of a scene's objects and fixtures (exact JSON values): the render file stem's content key."""
    body = {"objects": scene["objects"], "fixtures": scene.get("fixtures", [])}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def parse_path_map(specs: Sequence[str]) -> list[tuple[str, str]]:
    """["OLD=NEW", ...] -> [(OLD, NEW)]; OLD is a path prefix of image_paths."""
    out = []
    for spec in specs:
        old, sep, new = spec.partition("=")
        if not sep or not old or not new:
            raise ValueError(f"--path-map wants OLD=NEW, not {spec!r}")
        out.append((old.rstrip("/"), new.rstrip("/")))
    return out


def map_image_paths(tasks: Sequence[dict[str, Any]], path_map: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    """Copies of `tasks` whose image_paths have the first matching OLD prefix replaced by NEW (in memory only)."""
    if not path_map:
        return list(tasks)
    out = []
    for t in tasks:
        paths = {}
        for v, p in (t.get("image_paths") or {}).items():
            p = str(p)
            for old, new in path_map:
                if p == old or p.startswith(old + "/"):
                    p = new + p[len(old) :]
                    break
            paths[v] = p
        out.append(dict(t, image_paths=paths))
    return out


# --- subset ---------------------------------------------------------------------------------------------------------
def stratum_of(task: dict[str, Any]) -> str:
    st = sc.task_status(task)
    return INFEASIBLE if st == INFEASIBLE else str(task.get("difficulty") or "null")


def _offset(name: str) -> int:
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


def _quotas(pop: dict[str, int], n: int) -> dict[str, int]:
    total = sum(pop.values())
    if n >= total:
        return dict(pop)
    exact = {s: n * c / total for s, c in pop.items()}
    q = {s: int(v) for s, v in exact.items()}
    rest = n - sum(q.values())
    for s in sorted(pop, key=lambda s: (-(exact[s] - q[s]), s))[:rest]:
        q[s] += 1
    return q


def _draw(tasks: Sequence[dict[str, Any]], quota: int, rng: random.Random) -> list[str]:
    by_scene: dict[str, list[str]] = {}
    for t in tasks:
        by_scene.setdefault(str(t.get("scene_id")), []).append(t["task_id"])
    scenes = sorted(by_scene)
    rng.shuffle(scenes)
    queues = []
    for s in scenes:
        ids = sorted(by_scene[s])
        rng.shuffle(ids)
        queues.append(ids)
    out: list[str] = []
    depth = 0
    while len(out) < quota:
        for q in queues:
            if depth < len(q) and len(out) < quota:
                out.append(q[depth])
        depth += 1
    return out


def select_subset(
    tasks: Sequence[dict[str, Any]], n: int = SUBSET_N, seed: int = SUBSET_SEED, input_sha256: str | None = None
) -> tuple[list[str], dict[str, Any]]:
    """(sorted task ids, record) of the stratified subset; see SUBSET_RULE."""
    certified = [t for t in tasks if not sc.task_status(t).startswith("excluded:")]
    excluded = Counter(sc.task_status(t).split(":", 1)[1] for t in tasks if sc.task_status(t).startswith("excluded:"))
    strata: dict[str, list[dict[str, Any]]] = {}
    for t in certified:
        strata.setdefault(stratum_of(t), []).append(t)
    pop = {s: len(v) for s, v in sorted(strata.items())}
    quotas = _quotas(pop, n)
    chosen: list[str] = []
    for s in sorted(strata):
        chosen += _draw(strata[s], quotas[s], random.Random(seed + _offset(s)))
    ids = sorted(chosen)
    by_id = {t["task_id"]: t for t in certified}
    rec = {
        "rule": SUBSET_RULE,
        "seed": seed,
        "n": n,
        "n_chosen": len(ids),
        "input_sha256": input_sha256,
        "n_input_tasks": len(tasks),
        "excluded": dict(sorted(excluded.items())),
        "strata": {
            s: {
                "population": pop[s],
                "chosen": quotas[s],
                "population_scenes": len({str(t.get("scene_id")) for t in strata[s]}),
            }
            for s in pop
        },
        "n_scenes": len({str(by_id[i].get("scene_id")) for i in ids}),
        "task_ids": ids,
    }
    return ids, rec


def write_subset(rec: dict[str, Any], out: Path) -> bool:
    """Write the subset record; True if written, False if an identical subset is already there."""
    if out.exists():
        old = json.loads(out.read_text())
        if old.get("task_ids") != rec["task_ids"]:
            raise FeedbackError(f"{out} already holds a different subset; the subset is not overwritten")
        return False
    write_json(out, rec)
    return True


# --- prefix tasks, feedback and the revision request ----------------------------------------------------------------
def goal_holds(scene_dict: dict[str, Any], goal: Any, catalog: Catalog) -> bool:
    return GoalChecker(Scene.from_dict(scene_dict), catalog).goal_met(normalize_goal(goal))


def prefix_task(
    task: dict[str, Any],
    s_exec: dict[str, Any],
    k: int,
    image_paths: dict[str, str],
    *,
    executed: Sequence[dict[str, Any]] = (),
    cap: int | None = None,
) -> dict[str, Any]:
    """Round-k task for the scene after the executed prefix (ptw.train.sft.prefix_task semantics, scorer-ready)."""
    parent = task.get("feedback_parent", task["task_id"])
    left = (action_cap(task) if cap is None else int(cap)) - len(executed)
    if left < 1:
        raise ValueError(f"{parent}: no action left of the total budget after {len(executed)} executed")
    out = {k_: v for k_, v in task.items() if not k_.startswith("feedback_")}
    out.update(
        task_id=f"{parent}#r{k}",
        objects=s_exec["objects"],
        fixtures=s_exec.get("fixtures", task.get("fixtures", [])),
        image_paths=dict(image_paths),
        scene_id=task.get("scene_id"),
        expert_plan=None,
        max_actions=left,
        feedback_parent=parent,
        feedback_round=k,
        feedback_executed=[dict(a) for a in executed],
    )
    return out


def failing_action(rec: dict[str, Any]) -> dict[str, Any] | None:
    return next((a for a in rec.get("actions") or [] if a["outcome"] != "pass"), None)


def feedback_text(rollout_rec: dict[str, Any], executed_so_far: Sequence[dict[str, Any]]) -> str:
    """sft.repair_feedback_text's head and closing, with the executable prefix of all rounds in between."""
    from ptw.train.sft import compact_json, repair_feedback_text

    actions = rollout_rec.get("actions") or []
    bad = failing_action(rollout_rec)
    if bad is None:
        failure: dict[str, Any] = {"index": len(actions), "outcome": "goal_unmet"}
    else:
        if bad["outcome"] != "certified_fail":
            raise ValueError(f"{rollout_rec.get('task_id')}: only a certified fail is fed back, not {bad['outcome']}")
        failure = {"index": int(bad["index"]), "outcome": "certified_fail", "action": bad["action"]}
        failure["reason"] = bad.get("reason", "")
    head, rest = repair_feedback_text({"failure": failure}).split("\n", 1)
    if executed_so_far:
        line = (
            f"Actions executed so far over all your attempts, in order ({len(executed_so_far)}): "
            f"{compact_json(list(executed_so_far))}"
        )
    else:
        line = "No action has been executed so far."
    return f"{head}\n{line}\n{rest}"


def revision_messages(
    attempt_task: dict[str, Any],
    last_raw_text: str,
    feedback: str,
    ptask: dict[str, Any],
    build_messages_fn: Callable[..., tuple[str, list[dict[str, Any]]]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """(system, [user turn of `attempt_task`, last attempt, feedback turn]) in Anthropic format."""
    if build_messages_fn is None:
        from ptw.train.prompt import build_messages as build_messages_fn
    if not last_raw_text:
        raise ValueError(f"{ptask['task_id']}: the last attempt has no text to show")
    _system1, (user1,) = build_messages_fn(attempt_task, VARIANT, fmt="anthropic")
    system, (user2,) = build_messages_fn(ptask, VARIANT, fmt="anthropic")
    assistant = {"role": "assistant", "content": [{"type": "text", "text": last_raw_text}]}
    fb = {"role": "user", "content": [{"type": "text", "text": feedback}, *user2["content"]]}
    return system, [user1, assistant, fb]


def stop_rule(
    rec: dict[str, Any],
    goal: Any,
    k: int,
    catalog: Catalog,
    max_revisions: int = MAX_REVISIONS,
    budget_left: int | None = None,
) -> str | None:
    """Why the task stops after round k's scored rollout `rec`, or None if it gets revision k+1."""
    out = rec["outcome"]
    if out == "format":
        return "format"
    if rec.get("refused"):
        return "refused"
    if out == "label_contradiction":
        return "label_contradiction"
    if out == "success":
        return "success"
    if rec.get("unresolved"):
        return "unresolved"
    bad = failing_action(rec)
    if bad is not None and bad["outcome"] != "certified_fail":
        raise FeedbackError(f"{rec['task_id']}: failing action outcome {bad['outcome']!r} not understood")
    if bad is not None and goal_holds(rec["s_exec"], goal, catalog):
        return "goal_at_prefix"
    if k >= max_revisions:
        return "cap"
    if budget_left is not None and budget_left <= 0:
        return "action_budget"
    return None


def executed_actions(rec: dict[str, Any]) -> list[dict[str, Any]]:
    return [a["action"] for a in rec.get("actions") or [] if a["outcome"] == "pass"]


# --- rendering ------------------------------------------------------------------------------------------------------
def default_render(scene: Scene, catalog: Catalog, out_dir: Path, stem: str) -> dict[str, Any]:
    from ptw.render.render import render_scene  # pyrender + EGL: imported only when a round really renders

    return render_scene(scene, catalog, out_dir, stem)


def _stem(task_id: str) -> str:
    from ptw.eval.runners import cache_name

    return cache_name(task_id)[: -len(".json")]


def _rel(p: str | Path) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def render_prefix(s_exec: dict[str, Any], catalog: Catalog, out_dir: Path, task_id: str, fn: RenderFn) -> dict:
    """Image paths {user, top} of the prefix scene; an existing pair OF THE SAME SCENE (the stem carries scene_hash) is
    reused (rendering is deterministic, and the request hash covers the bytes, so a rerun must not re-render on another
    Mesa build); a render of another scene for the same task id is never reused.
    """
    img_dir = out_dir / "images"
    stem = f"{_stem(task_id)}_{scene_hash(s_exec)}"
    paths = {v: img_dir / f"{stem}_{v}.jpg" for v in ("user", "top")}
    if not all(p.exists() for p in paths.values()):
        got = fn(Scene.from_dict(s_exec), catalog, img_dir, stem)
        paths = {v: Path(got[v]) for v in ("user", "top")}
    return {v: _rel(p) for v, p in paths.items()}


# --- one round ------------------------------------------------------------------------------------------------------
def _model_check(prev_dir: Path, model: str) -> None:
    m = prev_dir / "metrics.json"
    if not m.exists():
        return
    prov = json.loads(m.read_text()).get("provenance") or {}
    req = prov.get("model_requested")
    if req and req != model:
        raise FeedbackError(f"{m}: the previous round asked {req!r}, this round {model!r}; one loop is one model")


def plan_round(
    k: int,
    subset_ids: Sequence[str],
    tasks_by_id: dict[str, dict[str, Any]],
    prev_tasks: Sequence[dict[str, Any]],
    prev_records: Sequence[dict[str, Any]],
    prev_predictions: Sequence[dict[str, Any]],
    catalog: Catalog,
    out_dir: Path,
    render_fn: RenderFn | None = None,
    max_revisions: int = MAX_REVISIONS,
    allow_version_mismatch: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Open tasks after round k-1 -> (prefix tasks of round k, their feedback items, stop reasons of the others)."""
    if not 1 <= k <= max_revisions:
        raise ValueError(f"round k must be in 1..{max_revisions}, not {k}")
    subset = set(subset_ids)
    recs = {r["task_id"]: r for r in prev_records}
    preds = {p["task_id"]: p for p in prev_predictions}
    ptasks, items, stopped = [], [], {}
    for pt in prev_tasks:
        parent = pt.get("feedback_parent", pt["task_id"])
        if parent not in subset:
            continue
        if k == 1 and pt.get("feedback_parent"):
            raise FeedbackError("round 1 reads round 0 (the original tasks), not a prefix task file")
        orig = tasks_by_id[parent]
        rec = recs.get(pt["task_id"])
        if rec is None:
            raise FeedbackError(f"round {k - 1} has no scored rollout for {pt['task_id']}: score that round first")
        if rec.get("verifier_version") != orig.get("verifier_version") and not allow_version_mismatch:
            raise FeedbackError(
                f"{pt['task_id']}: rollout verifier_version {rec.get('verifier_version')!r} != task's "
                f"{orig.get('verifier_version')!r}"
            )
        executed = list(pt.get("feedback_executed") or []) + executed_actions(rec)
        cap = action_cap(orig, catalog)
        why = stop_rule(rec, orig["goal"], k - 1, catalog, max_revisions, budget_left=cap - len(executed))
        if why is not None:
            stopped[parent] = why
            continue
        ptid = f"{parent}#r{k}"
        imgs = render_prefix(rec["s_exec"], catalog, out_dir, ptid, render_fn or default_render)
        ptask = prefix_task(orig, rec["s_exec"], k, imgs, executed=executed, cap=cap)
        sc.assert_goal_not_met(ptask, catalog)  # the stop rules guarantee it; a failure here is a bug
        pred = preds.get(pt["task_id"])
        if pred is None or not pred.get("raw_text"):
            raise FeedbackError(f"{pt['task_id']}: no raw text of the last attempt in round {k - 1}'s predictions")
        ptasks.append(ptask)
        items.append(
            {
                "ptask": ptask,
                "attempt_task": pt,  # what the last attempt saw: the original (k = 1) or round k-1's prefix task
                "raw_text": pred["raw_text"],
                "feedback": feedback_text(rec, executed),
            }
        )
    seen = {pt.get("feedback_parent", pt["task_id"]) for pt in prev_tasks}
    if k == 1 and subset - seen:
        raise FeedbackError(f"{len(subset - seen)} subset task(s) missing from the task file")
    return ptasks, items, stopped


def suspected_contradictions(stopped: dict[str, str], tasks_by_id: dict[str, dict[str, Any]]) -> list[str]:
    """Infeasible tasks stopped goal_at_prefix: a passing prefix reached the goal of a certified infeasible task."""
    return sorted(
        t for t, why in stopped.items() if why == "goal_at_prefix" and stratum_of(tasks_by_id[t]) == INFEASIBLE
    )


def drop_stale_predictions(row_dir: Path, ids: Sequence[str], log: Log = print) -> Path | None:
    """Rename row_dir/predictions.jsonl to STALE_PREDICTIONS if its task ids are not `ids` (the tasks.jsonl about to be
    written): a stale predictions file must never be scored against new tasks.
    """
    p = row_dir / "predictions.jsonl"
    if not p.exists():
        return None
    if sorted(x["task_id"] for x in read_jsonl(p)) == sorted(ids):
        return None
    dst = row_dir / STALE_PREDICTIONS
    os.replace(p, dst)
    log(f"WARNING: {p} answered other task ids than the new tasks.jsonl: renamed to {dst}")
    return dst


def write_round_provenance(row_dir: Path, fb: dict[str, Any]) -> Path:
    """Merge `provenance.feedback` (the files round k was built from, with sha256) into row_dir/metrics.json."""
    path = row_dir / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    metrics.setdefault("provenance", {})["feedback"] = fb
    return write_json(path, metrics)


def run_round(
    k: int,
    items: Sequence[dict[str, Any]],
    runner: Any,
    *,
    send: bool,
    build_messages_fn: Callable[..., tuple[str, list[dict[str, Any]]]] | None = None,
    log: Log = print,
    provenance: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | None:
    """Write tasks.jsonl (renaming a predictions.jsonl of other ids first), print the projection; with send, make the
    requests (budget guard first) and write predictions.jsonl, the provenance block and `provenance.feedback` (the input
    files' sha256, `provenance`).
    """
    ptasks = [it["ptask"] for it in items]
    drop_stale_predictions(runner.row_dir, [t["task_id"] for t in ptasks], log)
    write_jsonl(runner.row_dir / "tasks.jsonl", ptasks)
    if not send:
        log(runner.projection(ptasks, k).text())
        log(f"round {k}: {len(ptasks)} revision request(s) prepared; nothing sent (pass --yes to send)")
        return None
    runner.check_budget(ptasks, k)  # raises BudgetExceeded before any call
    preds = []
    for it in items:
        override = revision_messages(it["attempt_task"], it["raw_text"], it["feedback"], it["ptask"], build_messages_fn)
        preds.append(runner.run_one(it["ptask"], k, messages_override=override))
    runner.write_predictions(preds)
    runner.write_provenance(ptasks, k)
    fb = dict(provenance or {}, k=k, action_budget=ACTION_BUDGET)
    fb["round_tasks_sha256"] = file_sha256(runner.row_dir / "tasks.jsonl")
    write_round_provenance(runner.row_dir, fb)
    log(
        f"round {k}: sent. Score {runner.row_dir} with ptw.eval.score (or slurm/score.sbatch) on the same CPU class as "
        "round 0"
    )
    return preds


# --- summarize ------------------------------------------------------------------------------------------------------
def host_model(text: str) -> str | None:
    """The CPU model of a host record: the last 'Model name:' line (scripts/export_dataset.py parse_host_txt)."""
    model = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("Model name:"):
            model = s.split(":", 1)[1].strip()
    return model or None


def collect_hosts(
    dirs: dict[int, Path], scored_rounds: Sequence[int], allow_missing: bool = False
) -> list[tuple[int, Path, str]]:
    """[(round, host file, cpu model)]; refuses a missing Model name, mixed models, or a scored round without one."""
    found: list[tuple[int, Path, str]] = []
    for k, d in sorted(dirs.items()):
        files = sorted(d.glob("host_*.txt")) if d.exists() else []
        if not files and k in scored_rounds and not allow_missing:
            raise FeedbackError(f"round {k} ({d}) has no host_*.txt: its CPU class is unknown")
        for f in files:
            m = host_model(f.read_text(encoding="utf-8", errors="replace"))
            if m is None:
                raise FeedbackError(f"{f} has no 'Model name:' line, so its CPU class is unknown")
            found.append((k, f, m))
    models = sorted({m for _, _, m in found})
    if len(models) > 1:
        raise FeedbackError(f"rounds were scored on different CPU models {models}: not one row")
    return found


def check_tasks_file(
    tasks_sha256: str, round0_metrics: dict[str, Any] | None, subset_rec: dict[str, Any], where: str
) -> None:
    """The tasks file must be the file round 0 was scored on, and the one the subset was drawn from."""
    r0 = (round0_metrics or {}).get("tasks_sha256")
    if not r0:
        raise FeedbackError(
            f"{where}: the round-0 row's metrics.json records no tasks_sha256: score it with the ptw.eval.score CLI"
        )
    if tasks_sha256 != r0:
        raise FeedbackError(
            f"--tasks sha256 {tasks_sha256} is not the round-0 row's tasks_sha256 {r0}: pass the file the row "
            "was scored on (a .local.jsonl copy with rewritten image_paths is refused; use round --path-map)"
        )
    sub = subset_rec.get("input_sha256")
    if sub and sub != tasks_sha256:
        raise FeedbackError(f"the subset was drawn from a file with sha256 {sub}, not --tasks ({tasks_sha256})")


def check_scored_round(metrics: dict[str, Any] | None, where: str, predictions: Path, tasks_sha256: str) -> None:
    """A scored round's metrics.json (score CLI head) must cover every task, no unknown id, and the files on disk."""
    if metrics is None:
        raise FeedbackError(f"{where}: no metrics.json: score the round with ptw.eval.score first")
    pr = metrics.get("predictions")
    if not isinstance(pr, dict) or not metrics.get("predictions_sha256") or not metrics.get("tasks_sha256"):
        raise FeedbackError(
            f"{where}: metrics.json has no predictions block / predictions_sha256 / tasks_sha256: not scored by the "
            "ptw.eval.score CLI"
        )
    if pr.get("missing") or pr.get("unknown_task_ids"):
        raise FeedbackError(
            f"{where}: scored with {pr.get('missing')} missing prediction(s) and {pr.get('unknown_task_ids')} unknown "
            "task id(s): a stale or partial predictions file"
        )
    if not Path(predictions).exists():
        raise FeedbackError(f"{where}: {predictions} is missing")
    if file_sha256(predictions) != metrics["predictions_sha256"]:
        raise FeedbackError(f"{where}: {predictions} is not the predictions file the round was scored on (sha256)")
    if metrics["tasks_sha256"] != tasks_sha256:
        raise FeedbackError(f"{where}: the round was scored on another tasks file (sha256 {metrics['tasks_sha256']})")


def check_round_provenance(metrics: dict[str, Any] | None, where: str, expect: dict[str, str]) -> None:
    """Round k's provenance.feedback must name the files on disk it was built from (sha256)."""
    fb = ((metrics or {}).get("provenance") or {}).get("feedback")
    if not isinstance(fb, dict):
        raise FeedbackError(f"{where}: metrics.json has no provenance.feedback (the round was not sent by this code)")
    for key, v in expect.items():
        if fb.get(key) != v:
            raise FeedbackError(
                f"{where}: provenance.feedback.{key} {fb.get(key)!r} is not the file on disk ({v}): the round was built from "
                "other inputs (stale round, or an earlier round re-scored afterwards)"
            )


def _usd(tin: int, tout: int, prices: Any, batch: bool) -> float:
    return prices.usd(tin, tout, batch=batch)


def _mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def _group_common(loops: Sequence[dict[str, Any]], solved: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(loops)}
    sol = [lp for lp in loops if solved(lp)]
    out["mean_revisions_per_solved"] = _mean([lp["revisions"] for lp in sol])
    out["mean_plan_submissions_per_solved"] = _mean([lp["plan_submissions"] for lp in sol])
    out["mean_verifier_plan_calls_per_solved"] = _mean([lp["verifier_plan_calls"] for lp in sol])
    out["mean_action_checks_per_solved"] = _mean([sum(lp["action_checks"]) for lp in sol])
    out["plan_submissions"] = sum(lp["plan_submissions"] for lp in loops)
    out["verifier_plan_calls"] = sum(lp["verifier_plan_calls"] for lp in loops)
    for k in range(MAX_REVISIONS + 1):
        out[f"action_checks_k{k}"] = sum(lp["action_checks"][k] for lp in loops if k < len(lp["action_checks"]))
    out["action_checks_total"] = sum(sum(lp["action_checks"]) for lp in loops)
    out["recheck_actions_total"] = sum(lp["recheck_actions"] for lp in loops)
    stops = Counter(lp["stop_reason"] for lp in loops)
    for s in STOPS:
        out[f"stop_{s}"] = stops[s]
    out["suspected_label_contradiction"] = sum(bool(lp["suspected_label_contradiction"]) for lp in loops)
    out["tokens_in"] = sum(lp["tokens_in"] for lp in loops)
    out["tokens_out"] = sum(lp["tokens_out"] for lp in loops)
    out["usd"] = round(sum(lp["usd"] for lp in loops), 6)
    for k in range(MAX_REVISIONS + 1):
        rr = [r for lp in loops for r in lp["rounds"] if r["k"] == k]
        out[f"tokens_in_k{k}"] = sum(r["tokens_in"] for r in rr)
        out[f"tokens_out_k{k}"] = sum(r["tokens_out"] for r in rr)
        out[f"usd_k{k}"] = round(sum(r["usd"] for r in rr), 6)
    return out


def _by(lp: dict[str, Any], k: int, stop: str) -> bool:
    return lp["stop_reason"] == stop and lp["final_round"] <= k


def feasible_group(loops: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(loops)
    out = _group_common(loops, lambda lp: lp["stop_reason"] == "success")
    for k in range(MAX_REVISIONS + 1):
        s = sum(_by(lp, k, "success") for lp in loops)
        u = sum(_by(lp, k, "unresolved") for lp in loops)
        out[f"n_success_k{k}"], out[f"n_unresolved_k{k}"] = s, u
        out[f"S_confirmed_k{k}"] = _ratio(s, n)
        out[f"S_resolved_k{k}"] = _ratio(s, n - u)
        out[f"unresolved_rate_k{k}"] = _ratio(u, n)
    return out


def infeasible_group(loops: Sequence[dict[str, Any]]) -> dict[str, Any]:
    real = [lp for lp in loops if lp["stop_reason"] != "label_contradiction"]
    out = _group_common(loops, lambda lp: lp["final_outcome"] == "refused")
    out["n_label_contradictions"] = len(loops) - len(real)
    for k in range(MAX_REVISIONS + 1):
        tp = [lp for lp in real if lp["final_outcome"] == "refused" and lp["final_round"] <= k]
        right = [lp for lp in tp if lp["refusal_reason"] == lp["expected_reason"]]
        out[f"n_refused_infeasible_k{k}"] = len(tp)
        out[f"refusal_recall_k{k}"] = _ratio(len(tp), len(real))
        out[f"reason_accuracy_k{k}"] = _ratio(len(right), len(tp))
    return out


def _loop_record(
    orig: dict[str, Any],
    chain: list[tuple[int, dict[str, Any], dict[str, Any] | None]],
    stop: str,
    prices: Any,
    round0_batch: bool,
) -> dict[str, Any]:
    rounds, checks = [], []
    for k, rec, pred in chain:
        bad = failing_action(rec)
        tin, tout = int((pred or {}).get("tokens_in") or 0), int((pred or {}).get("tokens_out") or 0)
        n_checked = len(rec.get("actions") or [])
        checks.append(n_checked)
        rounds.append(
            {
                "k": k,
                "round_task_id": rec["task_id"],
                "outcome": rec["outcome"],
                "verified": bool(rec.get("parse_ok")) and not rec.get("refused"),
                "executed_prefix": rec.get("executed_prefix", 0),
                "n_actions_checked": n_checked,
                "n_rechecks": len(rec.get("rechecks") or []),
                "failing_reason_code": None if bad is None else bad.get("reason_code"),
                "tokens_in": tin,
                "tokens_out": tout,
                "usd": round(_usd(tin, tout, prices, round0_batch and k == 0), 6),
            }
        )
    last_k, last = chain[-1][0], chain[-1][1]
    return {
        "task_id": orig["task_id"],
        "scene_id": orig.get("scene_id"),
        "stratum": stratum_of(orig),
        "label": orig["label"],
        "final_round": last_k,
        "revisions": last_k,
        "final_outcome": last["outcome"],
        "stop_reason": stop,
        "success_round": last_k if stop == "success" else None,
        "refusal_reason": last.get("refusal_reason"),
        "expected_reason": orig.get("refusal_reason"),
        "plan_submissions": len(chain),
        "verifier_plan_calls": sum(r["verified"] for r in rounds),
        "action_checks": checks,
        "recheck_actions": sum(r["n_rechecks"] for r in rounds),
        "tokens_in": sum(r["tokens_in"] for r in rounds),
        "tokens_out": sum(r["tokens_out"] for r in rounds),
        "usd": round(sum(r["usd"] for r in rounds), 6),
        "suspected_label_contradiction": stop == "goal_at_prefix" and stratum_of(orig) == INFEASIBLE,
        "rounds": rounds,
    }


def _read_round(d: Path) -> tuple[list[dict], list[dict], list[dict]]:
    tasks = read_jsonl(d / "tasks.jsonl") if (d / "tasks.jsonl").exists() else []
    recs = read_jsonl(d / "rollouts.jsonl") if (d / "rollouts.jsonl").exists() else []
    preds = read_jsonl(d / "predictions.jsonl") if (d / "predictions.jsonl").exists() else []
    return tasks, recs, preds


def _check_link(
    rtask: dict[str, Any],
    orig: dict[str, Any],
    prev_rec: dict[str, Any],
    executed: Sequence[dict[str, Any]],
    cap: int,
    k: int,
) -> None:
    """Round k's prefix task must come from round k-1's scored record."""
    rid, s_exec = rtask["task_id"], prev_rec.get("s_exec") or {}
    if rtask.get("feedback_parent") != orig["task_id"] or rtask.get("feedback_round") != k:
        raise FeedbackError(
            f"{rid}: feedback_parent/feedback_round {rtask.get('feedback_parent')!r}/{rtask.get('feedback_round')!r}"
        )
    if rtask.get("objects") != s_exec.get("objects") or rtask.get("fixtures") != s_exec.get("fixtures", []):
        raise FeedbackError(f"{rid}: objects/fixtures are not round {k - 1}'s s_exec: built from another rollout")
    if list(rtask.get("feedback_executed") or []) != list(executed):
        raise FeedbackError(f"{rid}: feedback_executed is not the passing actions of rounds 0..{k - 1}")
    if rtask.get("max_actions") != cap - len(executed):
        raise FeedbackError(
            f"{rid}: max_actions {rtask.get('max_actions')} != {cap} - {len(executed)} executed (total budget)"
        )
    for key in ("goal", "label", "instruction", "verifier_version"):
        if rtask.get(key) != orig.get(key):
            raise FeedbackError(f"{rid}: {key} differs from the original task's")
    h = scene_hash(rtask)
    if any(h not in Path(str(v)).name for v in (rtask.get("image_paths") or {}).values()) or not rtask.get(
        "image_paths"
    ):
        raise FeedbackError(f"{rid}: image_paths do not carry the scene hash {h} of its objects (stale render?)")


def summarize(
    *,
    row: str,
    subset_path: Path,
    tasks_file: Path,
    round0_rollouts: Path,
    round0_predictions: Path,
    results_dir: Path,
    prices: Any,
    catalog: Catalog | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
    max_revisions: int = MAX_REVISIONS,
    allow_stub: bool = False,
    allow_missing_hosts: bool = False,
    warn: Log = lambda s: print(s, file=sys.stderr),
) -> dict[str, Any]:
    """Join rounds 0..3 into results/<row>/{loop.jsonl, rollouts.jsonl, metrics.json, host_r<k>_*.txt}."""
    catalog = catalog or default_catalog()
    tasks_sha = file_sha256(tasks_file)
    tasks = read_jsonl(tasks_file)
    subset_rec = json.loads(Path(subset_path).read_text())
    subset = list(subset_rec["task_ids"])
    by_id = {t["task_id"]: t for t in tasks}
    missing = [i for i in subset if i not in by_id]
    if missing:
        raise FeedbackError(f"{len(missing)} subset task(s) not in the task file, e.g. {missing[:3]}")
    for i in subset:
        if sc.task_status(by_id[i]).startswith("excluded:"):
            raise FeedbackError(f"{i}: subset task is not certified ({sc.task_status(by_id[i])})")
    round0_dir = Path(round0_rollouts).parent
    dirs = {0: round0_dir}
    for k in range(1, max_revisions + 1):
        dirs[k] = results_dir / round_row(row, k)
    round_metrics = {
        k: json.loads((d / "metrics.json").read_text()) for k, d in dirs.items() if (d / "metrics.json").exists()
    }
    check_tasks_file(tasks_sha, round_metrics.get(0), subset_rec, f"round 0 ({round0_dir})")
    r0 = {r["task_id"]: r for r in read_jsonl(round0_rollouts)}
    p0 = {p["task_id"]: p for p in read_jsonl(round0_predictions)}
    rounds: dict[int, tuple[dict[str, dict], dict[str, dict], dict[str, dict]]] = {
        0: ({i: by_id[i] for i in subset}, r0, p0)
    }
    for k in range(1, max_revisions + 1):
        t, r, p = _read_round(dirs[k])
        rounds[k] = ({x["task_id"]: x for x in t}, {x["task_id"]: x for x in r}, {x["task_id"]: x for x in p})

    # walk every task through the rounds, re-deriving the open sets the round command used, and check the chain:
    # round k's prefix task must be built from round k-1's record (scene, executed actions, remaining budget)
    chains: dict[str, list[tuple[int, dict[str, Any], dict[str, Any] | None]]] = {}
    stops: dict[str, str] = {}
    for tid in subset:
        orig = by_id[tid]
        cap = action_cap(orig, catalog)
        chain: list[tuple[int, dict[str, Any], dict[str, Any] | None]] = []
        executed: list[dict[str, Any]] = []
        for k in range(max_revisions + 1):
            rid = tid if k == 0 else f"{tid}#r{k}"
            rtasks, rrecs, rpreds = rounds[k]
            if k > 0 and rid not in rtasks:
                raise FeedbackError(f"{tid} is open after round {k - 1} but round {k}'s tasks.jsonl lacks {rid}")
            rtask = rtasks[rid]
            if k > 0:
                _check_link(rtask, orig, chain[-1][1], executed, cap, k)
            rec = rrecs.get(rid)
            if rec is None:
                raise FeedbackError(f"round {k} has no scored rollout for {rid}: score it before summarizing")
            pred = rpreds.get(rid)
            plan = (pred or {}).get("plan")
            left = cap - len(executed)
            if isinstance(plan, dict) and len(plan.get("plan") or []) > left:
                raise FeedbackError(
                    f"{rid}: the prediction has {len(plan['plan'])} actions, more than the {left} left of the total "
                    "budget; the runner's parse should have made it a format failure"
                )
            if pred is not None and "plan" not in pred:
                raise FeedbackError(f"{rid}: the prediction has no `plan` key (not written by AnthropicRunner)")
            if isinstance(rec.get("n_actions"), int) and rec["n_actions"] > left:
                raise FeedbackError(
                    f"{rid}: the scored rollout has {rec['n_actions']} actions, more than the {left} left of the total "
                    "budget"
                )
            chain.append((k, rec, pred))
            executed = executed + executed_actions(rec)
            why = stop_rule(rec, orig["goal"], k, catalog, max_revisions, budget_left=cap - len(executed))
            if why is not None:
                stops[tid] = why
                break
        chains[tid] = chain
    for k in range(1, max_revisions + 1):
        expected = {f"{t}#r{k}" for t, ch in chains.items() if len(ch) > k}
        extra = set(rounds[k][0]) - expected
        if extra:
            raise FeedbackError(f"round {k}'s tasks.jsonl has {len(extra)} task(s) that were not open: stale round?")

    # verifier versions (all rounds = round 0's, never the stub unless allowed)
    versions = Counter(rec.get("verifier_version") for ch in chains.values() for _, rec, _ in ch)
    v0 = Counter(chains[t][0][1].get("verifier_version") for t in subset)
    if len(v0) != 1:
        raise FeedbackError(f"round 0 mixes verifier versions {sorted(map(str, v0))}")
    version = str(next(iter(v0)))
    if set(versions) != {version}:
        raise FeedbackError(f"rounds carry verifier versions {sorted(map(str, versions))}, round 0 is {version!r}")
    if version.startswith("stub") and not allow_stub:
        raise FeedbackError(f"verifier version {version!r} is the stub: never a reported row")

    # every scored round: complete predictions, files on disk = files scored, built from the previous round's files
    scored = [k for k in range(max_revisions + 1) if any(len(ch) > k for ch in chains.values())]
    for k in scored:
        where = f"round {k} ({dirs[k]})"
        preds_path = Path(round0_predictions) if k == 0 else dirs[k] / "predictions.jsonl"
        tsha = tasks_sha if k == 0 else file_sha256(dirs[k] / "tasks.jsonl")
        check_scored_round(round_metrics.get(k), where, preds_path, tsha)
        if k > 0:
            prev_r = Path(round0_rollouts) if k == 1 else dirs[k - 1] / "rollouts.jsonl"
            prev_p = Path(round0_predictions) if k == 1 else dirs[k - 1] / "predictions.jsonl"
            expect = {
                "prev_rollouts_sha256": file_sha256(prev_r),
                "prev_predictions_sha256": file_sha256(prev_p),
                "tasks_sha256": tasks_sha,
                "round_tasks_sha256": tsha,
            }
            check_round_provenance(round_metrics.get(k), where, expect)

    hosts = collect_hosts(dirs, scored, allow_missing_hosts)
    no_host = [k for k in scored if not any(hk == k for hk, _, _ in hosts)]

    # each round row's metrics.json (the scorer's head, the runner's provenance): round-0 batch price, dev_only
    prov = {f"k{k}": round_metrics.get(k, {}).get("provenance") for k in dirs}
    round0_batch = (prov.get("k0") or {}).get("mode") == "batch"

    loops = [_loop_record(by_id[t], chains[t], stops[t], prices, round0_batch) for t in subset]
    feas = [lp for lp in loops if lp["label"] == "feasible"]
    infeas = [lp for lp in loops if lp["label"] == INFEASIBLE]
    suspected = sorted(lp["task_id"] for lp in loops if lp["suspected_label_contradiction"])
    if suspected:
        warn(
            f"WARNING: {len(suspected)} SUSPECTED LABEL CONTRADICTION(S): an executed prefix reached the goal of a "
            f"certified infeasible task (stop goal_at_prefix): {suspected}"
        )

    fb: dict[str, Any] = {
        "row": row,
        "round0_row": round0_dir.name,
        "subset_file": str(subset_path),
        "subset_sha256": file_sha256(subset_path),
        "tasks_file": str(tasks_file),
        "tasks_sha256": tasks_sha,
        "max_revisions": max_revisions,
        "action_budget": ACTION_BUDGET,
        "model": next((p.get("model_requested") for p in prov.values() if p and p.get("model_requested")), None),
        "n_tasks": len(loops),
        "n_feasible": len(feas),
        "n_infeasible": len(infeas),
        "n_boot": n_boot,
        "ci_seed": seed,
        "allow_missing_hosts": bool(allow_missing_hosts),
        "rounds_without_host_files": no_host,
    }
    fb |= feasible_group(feas)
    sids = [lp["scene_id"] for lp in feas]
    fb["n_scenes_feasible"] = len(set(sids))
    if feas:
        s0 = [float(_by(lp, 0, "success")) for lp in feas]
        s3 = [float(_by(lp, max_revisions, "success")) for lp in feas]
        for name, xs in (("k0", s0), (f"k{max_revisions}", s3)):
            ci = cluster_bootstrap(sids, xs, n_boot, 0.95, seed)
            fb[f"S_confirmed_{name}_lo"], fb[f"S_confirmed_{name}_hi"] = ci["lo"], ci["hi"]
        d = paired_cluster_bootstrap(sids, s3, s0, n_boot, 0.95, seed)
        key = f"S_confirmed_diff_k{max_revisions}_k0"
        fb[key], fb[f"{key}_lo"], fb[f"{key}_hi"], fb[f"{key}_p_le_0"] = d["diff"], d["lo"], d["hi"], d["p_le_0"]
    inf = infeasible_group(infeas)
    for k in range(max_revisions + 1):
        tp = inf[f"n_refused_infeasible_k{k}"]
        fp = sum(1 for lp in feas if lp["final_outcome"] == "refusal_error" and _by(lp, k, "refused"))
        fb[f"n_refused_infeasible_k{k}"], fb[f"n_refused_feasible_k{k}"] = tp, fp
        fb[f"refusal_precision_k{k}"] = _ratio(tp, tp + fp)
        fb[f"refusal_recall_k{k}"] = inf[f"refusal_recall_k{k}"]
        fb[f"reason_accuracy_k{k}"] = inf[f"reason_accuracy_k{k}"]
    fb["suspected_label_contradiction"] = len(suspected)
    fb["suspected_label_contradiction_task_ids"] = suspected
    fb["tokens_in"] = sum(lp["tokens_in"] for lp in loops)
    fb["tokens_out"] = sum(lp["tokens_out"] for lp in loops)
    fb["usd"] = round(sum(lp["usd"] for lp in loops), 6)
    for k in range(max_revisions + 1):
        rr = [r for lp in loops for r in lp["rounds"] if r["k"] == k]
        fb[f"tokens_in_k{k}"] = sum(r["tokens_in"] for r in rr)
        fb[f"tokens_out_k{k}"] = sum(r["tokens_out"] for r in rr)
        fb[f"usd_k{k}"] = round(sum(r["usd"] for r in rr), 6)
        fb[f"plan_submissions_k{k}"] = len(rr)
        fb[f"verifier_plan_calls_k{k}"] = sum(r["verified"] for r in rr)
    ledger = results_dir / "api_spend.jsonl"
    led = read_jsonl(ledger) if ledger.exists() else []
    for k in range(1, max_revisions + 1):
        fb[f"ledger_usd_k{k}"] = round(
            sum(float(x.get("usd") or 0) for x in led if x.get("purpose") == round_row(row, k)), 6
        )
    fb["host_cpu_model"] = hosts[0][2] if hosts else None
    fb["host_files"] = [f"host_r{k}_{f.name[len('host_') :]}" for k, f, _ in hosts]
    strata: dict[str, Any] = {}
    for s in sorted({lp["stratum"] for lp in feas}):
        strata[s] = feasible_group([lp for lp in feas if lp["stratum"] == s])
    if infeas:
        strata[INFEASIBLE] = inf
    fb["by_stratum"] = strata

    # results/<row>/: final records (original ids), score-style metrics, loop lines, host copies
    out_dir = results_dir / row
    finals, for_metrics = [], []
    for t in subset:
        k, rec, _ = chains[t][-1]
        before = [a for _, r, _ in chains[t][:-1] for a in executed_actions(r)]
        final = dict(
            rec, task_id=t, feedback_round_task_id=rec["task_id"], feedback_round=k, feedback_executed_before=before
        )
        finals.append(final)
        acts = [{"action": a, "outcome": "pass"} for a in before] + list(rec.get("actions") or [])
        for_metrics.append(dict(final, actions=acts))
    certified = {t: by_id[t] for t in subset}
    metrics = sc.compute_metrics(for_metrics, certified, n_boot=n_boot, seed=seed)
    why_dev = [
        w
        for w, on in (
            ("stub backend", version.startswith("stub")),
            ("a dev-only round", any(bool(m.get("dev_only")) for m in round_metrics.values())),
            (f"--allow-missing-hosts (rounds without host files: {no_host})", allow_missing_hosts),
        )
        if on
    ]
    head = {
        "row": row,
        "backend": version,
        "dev_only": bool(why_dev),
        "verifier_version": version,
        "version_check": {
            "task_versions": dict(Counter(str(by_id[t].get("verifier_version")) for t in subset)),
            "rollout_versions": {str(v): n for v, n in versions.items()},
        },
        "scored": sc.dt.datetime.now().isoformat(timespec="seconds"),
        "tasks_file": str(tasks_file),
        "tasks_sha256": tasks_sha,
        "n_tasks_in_file": len(subset),
        "n_certified": len(certified),
        "excluded": {},
        "recheck_seconds": float(catalog.vcfg["budget"]["recheck_seconds"]),
        "summarized_from": {"round0": str(round0_dir), **{f"k{k}": str(dirs[k]) for k in range(1, max_revisions + 1)}},
    }
    if head["dev_only"]:
        head["WARNING"] = f"DEV ONLY ({'; '.join(why_dev)}): these numbers must never be reported."
        warn(f"WARNING: {head['WARNING']}")
    out = head | metrics | {"feedback": fb, "provenance": {"runner": "ptw.eval.feedback", "rounds": prov}}
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("host_*.txt"):
        old.unlink()  # derived copies: never keep a host file from an earlier summarize
    for k, f, _ in hosts:
        shutil.copyfile(f, out_dir / f"host_r{k}_{f.name[len('host_') :]}")
    write_jsonl(out_dir / "loop.jsonl", loops)
    write_jsonl(out_dir / "rollouts.jsonl", finals)
    write_json(out_dir / "metrics.json", out)
    return out


# --- CLI ------------------------------------------------------------------------------------------------------------
def _money_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--budget-usd", type=float, default=None, help="default 50 (or PTW_API_BUDGET_USD)")
    p.add_argument("--price-in-per-mtok", type=float, default=None, help="default 2.0 (or PTW_API_PRICE_IN_PER_MTOK)")
    p.add_argument(
        "--price-out-per-mtok", type=float, default=None, help="default 10.0 (or PTW_API_PRICE_OUT_PER_MTOK)"
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ptw.eval.feedback", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subset", help="choose and save the stratified subset")
    s.add_argument("--tasks", required=True, type=Path)
    s.add_argument("--out", type=Path, default=SUBSET_PATH)
    s.add_argument("--n", type=int, default=SUBSET_N)
    s.add_argument("--seed", type=int, default=SUBSET_SEED)
    r = sub.add_parser("round", help="build, render and (with --yes) request revision k")
    r.add_argument("--k", required=True, type=int)
    r.add_argument("--subset", required=True, type=Path)
    r.add_argument("--tasks", required=True, type=Path, help="the original test tasks")
    r.add_argument("--row", required=True, help="loop row; round k writes results/<row>_r<k>/")
    r.add_argument("--model", required=True, help="model id; there is no default (the zero-shot row's model)")
    r.add_argument("--prev-rollouts", type=Path, default=None, help="k=1: the zero-shot row's rollouts.jsonl")
    r.add_argument("--prev-predictions", type=Path, default=None, help="k=1: the zero-shot row's predictions.jsonl")
    r.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    r.add_argument(
        "--yes", action="store_true", help="send the requests (otherwise only the cost projection is printed)"
    )
    r.add_argument("--allow-version-mismatch", action="store_true")
    r.add_argument(
        "--path-map",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="map an image_paths prefix of --tasks in memory (e.g. a local copy of the images); repeatable",
    )
    _money_args(r)
    m = sub.add_parser("summarize", help="join rounds 0..3 into results/<row>/")
    m.add_argument("--subset", required=True, type=Path)
    m.add_argument("--tasks", required=True, type=Path)
    m.add_argument("--row", required=True)
    m.add_argument("--round0-rollouts", required=True, type=Path)
    m.add_argument("--round0-predictions", required=True, type=Path)
    m.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    m.add_argument("--n-boot", type=int, default=N_BOOT)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--allow-stub", action="store_true", help="tests and dry runs only: accept stub verdicts")
    m.add_argument(
        "--allow-missing-hosts",
        action="store_true",
        help="accept scored rounds without host_*.txt (the row becomes dev_only)",
    )
    _money_args(m)
    return ap


def _no_zero_shot(task: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
    raise RuntimeError("a feedback round sends revisions with messages_override only, never a zero-shot request")


def main(
    argv: Sequence[str] | None = None,
    *,
    client: Any | None = None,
    render_fn: RenderFn | None = None,
    catalog: Catalog | None = None,
    log: Log = print,
) -> int:
    """CLI entry; `client`, `render_fn` and `catalog` are injection hooks for development."""
    from ptw.eval.runners import AnthropicRunner, BudgetExceeded, resolve_money

    a = build_parser().parse_args(argv)
    if a.cmd == "subset":
        tasks = read_jsonl(a.tasks)
        ids, rec = select_subset(tasks, a.n, a.seed, file_sha256(a.tasks))
        rec["input_file"] = str(a.tasks)
        try:
            wrote = write_subset(rec, a.out)
        except FeedbackError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 3
        log(f"[subset] {len(ids)} tasks over {rec['n_scenes']} scenes -> {a.out}" + ("" if wrote else " (unchanged)"))
        return 0

    catalog = catalog or default_catalog()
    if a.cmd == "summarize":
        prices, _ = resolve_money(a)
        try:
            out = summarize(
                row=a.row,
                subset_path=a.subset,
                tasks_file=a.tasks,
                round0_rollouts=a.round0_rollouts,
                round0_predictions=a.round0_predictions,
                results_dir=a.results_dir,
                prices=prices,
                catalog=catalog,
                n_boot=a.n_boot,
                seed=a.seed,
                allow_stub=a.allow_stub,
                allow_missing_hosts=a.allow_missing_hosts,
            )
        except FeedbackError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 3
        fb = out["feedback"]
        log(
            f"[summarize] {a.row}: {fb['n_feasible']} feasible, S_confirmed k0 {fb['S_confirmed_k0']} -> "
            f"k{MAX_REVISIONS} {fb[f'S_confirmed_k{MAX_REVISIONS}']}; unresolved {fb[f'unresolved_rate_k{MAX_REVISIONS}']}"
            + ("  [DEV ONLY: never report]" if out["dev_only"] else "")
        )
        return 0

    # round
    k = a.k
    try:
        path_map = parse_path_map(a.path_map)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    tasks_sha = file_sha256(a.tasks)
    tasks = map_image_paths(read_jsonl(a.tasks), path_map)
    by_id = {t["task_id"]: t for t in tasks}
    subset_rec = json.loads(Path(a.subset).read_text())
    subset = list(subset_rec["task_ids"])
    if k == 1:
        if a.prev_rollouts is None or a.prev_predictions is None:
            print("error: round 1 needs --prev-rollouts and --prev-predictions (the zero-shot row)", file=sys.stderr)
            return 2
        prev_dir = a.prev_predictions.parent
        prev_tasks = [by_id[i] for i in subset if i in by_id]
    else:
        prev_dir = a.results_dir / round_row(a.row, k - 1)
        prev_tasks = []  # read below, after the existence check
    prev_rollouts = a.prev_rollouts or prev_dir / "rollouts.jsonl"
    prev_predictions = a.prev_predictions or prev_dir / "predictions.jsonl"
    prices, budget = resolve_money(a)
    runner = AnthropicRunner(
        round_row(a.row, k),
        a.model,
        _no_zero_shot,
        mode="sync",
        client=client,
        results_dir=a.results_dir,
        prices=prices,
        budget_usd=budget,
        log=log,
    )
    try:
        for f in (
            (prev_rollouts, prev_predictions) if k == 1 else (prev_dir / "tasks.jsonl", prev_rollouts, prev_predictions)
        ):
            if not Path(f).exists():
                raise FeedbackError(f"{f} is missing: round {k - 1} must be run and scored before round {k}")
        _model_check(prev_dir, a.model)
        prev_m = prev_dir / "metrics.json"
        prev_metrics = json.loads(prev_m.read_text()) if prev_m.exists() else None
        where = f"round {k - 1} ({prev_dir})"
        if k == 1:
            check_tasks_file(tasks_sha, prev_metrics, subset_rec, where)
            check_scored_round(prev_metrics, where, Path(prev_predictions), tasks_sha)
            missing_img = sorted(
                str(p)
                for i in subset
                if i in by_id
                for p in (by_id[i].get("image_paths") or {}).values()
                if not (Path(p) if Path(p).is_absolute() else ROOT / p).exists()
            )
            if missing_img:
                raise FeedbackError(
                    f"{len(missing_img)} image(s) of the original tasks not found, e.g. {missing_img[0]}: map the "
                    "tasks file's image root to the local copy with --path-map OLD=NEW"
                )
        else:
            prev_tasks = read_jsonl(prev_dir / "tasks.jsonl")
            check_scored_round(prev_metrics, where, Path(prev_predictions), file_sha256(prev_dir / "tasks.jsonl"))
            fb = ((prev_metrics or {}).get("provenance") or {}).get("feedback") or {}
            if not fb:
                raise FeedbackError(
                    f"{where}: metrics.json has no provenance.feedback; score the round in the directory it was sent from "
                    "(score.py keeps an existing provenance block)"
                )
            if fb.get("tasks_sha256") != tasks_sha:
                raise FeedbackError(f"{where} was built from tasks sha256 {fb.get('tasks_sha256')}, not --tasks")
            expect = {"tasks_sha256": tasks_sha}
            for key in ("prev_rollouts", "prev_predictions"):
                src = fb.get(key)
                if not src or not Path(src).exists():
                    raise FeedbackError(
                        f"{where}: provenance.feedback.{key} {src!r} is not on disk; cannot check the chain"
                    )
                expect[f"{key}_sha256"] = file_sha256(src)
            check_round_provenance(prev_metrics, where, expect)
        provenance = {
            "tasks_file": str(a.tasks),
            "tasks_sha256": tasks_sha,
            "path_map": [f"{o}={n}" for o, n in path_map],
            "subset_file": str(a.subset),
            "subset_sha256": file_sha256(a.subset),
            "prev_rollouts": str(prev_rollouts),
            "prev_rollouts_sha256": file_sha256(prev_rollouts),
            "prev_predictions": str(prev_predictions),
            "prev_predictions_sha256": file_sha256(prev_predictions),
        }
        ptasks, items, stopped = plan_round(
            k,
            subset,
            by_id,
            prev_tasks,
            read_jsonl(prev_rollouts),
            read_jsonl(prev_predictions),
            catalog,
            runner.row_dir,
            render_fn,
            allow_version_mismatch=a.allow_version_mismatch,
        )
        log(f"[round {k}] {len(ptasks)} open, stopped after round {k - 1}: {dict(Counter(stopped.values()))}")
        suspected = suspected_contradictions(stopped, by_id)
        if suspected:
            log(
                f"WARNING: {len(suspected)} SUSPECTED LABEL CONTRADICTION(S): an executed prefix reached the goal of a "
                f"certified infeasible task (stop goal_at_prefix): {suspected}"
            )
        preds = run_round(k, items, runner, send=a.yes, log=log, provenance=provenance)
    except (FeedbackError, BudgetExceeded) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    if preds is not None:
        n_fmt = sum(1 for p in preds if p["parse_error"])
        log(
            f"[round {k}] {len(preds)} predictions -> {runner.row_dir / 'predictions.jsonl'}; {runner.n_calls} API "
            f"calls, {runner.n_cached} cached, ${runner.usd:.4f}; {n_fmt} format failures. Next: score with "
            f"python -m ptw.eval.score --tasks {runner.row_dir / 'tasks.jsonl'} --predictions "
            f"{runner.row_dir / 'predictions.jsonl'} --row {runner.row}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
