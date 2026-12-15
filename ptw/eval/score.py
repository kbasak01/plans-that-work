"""Score predictions on the verifier: rollouts.jsonl and metrics.json for one row.

Unresolved actions are rechecked with a 60 s budget before scoring.

    python -m ptw.eval.score --tasks FILE --predictions FILE --row NAME --backend moveit --socket PATH
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime as dt
import hashlib
import json
import os
import sys
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ptw.core.config import ROOT
from ptw.core.predicates import GoalChecker
from ptw.core.scene import Catalog, Scene
from ptw.core.schema import Move, PlanParseError, parse_output
from ptw.eval import taxonomy
from ptw.eval.stats import cluster_bootstrap
from ptw.verifier.protocol import FeasibilityBackend, Outcome, Rollout
from ptw.verifier.sequential import (
    MemoryCache,
    VerdictStore,
    VerifyActionFn,
    action_dict,
    normalize_goal,
    verify_action,
    verify_text,
)

RESULTS_DIR = ROOT / "results"
N_BOOT = 10_000
UNDO_XY = 0.01
UNDO_YAW = 1.0
DEFINITIONS = {
    "S_confirmed": "confirmed successes / all certified feasible tasks (unresolved never leaves the denominator)",
    "S_resolved": "successes / (successes + failures); failures = plan failures (certified fail or goal miss), "
    "Format failures and refusal errors",
    "unresolved_rate": "tasks whose first non-passing action is still unresolved after the 60 s recheck / all "
    "certified feasible tasks",
    "refusal_precision": "refusals on certified infeasible tasks / all refusals on certified tasks",
    "refusal_recall": "refusals on certified infeasible tasks / certified infeasible tasks (label contradictions "
    "excluded)",
    "reason_accuracy": "refusals with the certificate's reason / refusals on certified infeasible tasks",
    "extra_vs_expert": "len(plan) - len(expert_plan) on successes with an expert plan",
    "redundant_share": "successes with an object moved twice or more, or a moved object ending where it started",
    "ci95": "scene-clustered percentile bootstrap, scenes resampled with all their tasks",
}


class VersionMismatch(ValueError):
    """Tasks labelled under another verifier version than the scoring backend."""


# --- verification ---------------------------------------------------------------------------------------------------


def budget_cfg(cfg: dict[str, Any], seconds: float) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    out["budget"]["mtc_max_seconds"] = float(seconds)
    return out


def pool_action_fn(backend: Any, budget: dict[str, Any] | None) -> VerifyActionFn | None:
    """verify_action_fn sending each action to the pool (budget in its cache key); None for local backends."""
    if not callable(getattr(backend, "verify_action", None)):
        return None

    def fn(scene, catalog, move, be, cfg, cache, index):  # verify_action's signature
        res, _cached = backend.verify_action(scene, action_dict(move), index, budget)
        return res

    return fn


def prediction_output(pred: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """(text to verify, parse error) for one prediction line."""
    if pred is None:
        return None, "missing_prediction"
    if "plan" in pred:
        if pred["plan"] is None:
            return None, pred.get("parse_error") or "no_plan"
        return json.dumps(pred["plan"]), None
    raw = pred.get("raw_text")
    return (raw, None) if raw is not None else (None, "no_output")


class Scorer:
    """Verifies predictions for one row with one backend (stub/fake: local; MoveItBackend: pool ops)."""

    def __init__(
        self,
        backend: FeasibilityBackend,
        catalog: Catalog,
        cfg: dict[str, Any] | None = None,
        cache: VerdictStore | None = None,
    ) -> None:
        self.backend, self.catalog = backend, catalog
        self.cfg = catalog.vcfg if cfg is None else cfg
        self.cache = MemoryCache() if cache is None else cache
        self.recheck_s = float(self.cfg["budget"]["recheck_seconds"])
        self.cfg_recheck = budget_cfg(self.cfg, self.recheck_s)
        self.fn = pool_action_fn(backend, None)
        self.fn_recheck = pool_action_fn(backend, {"mtc_max_seconds": self.recheck_s})
        self.max_actions = int(self.cfg["plan"]["max_actions"])

    def run(self, text: str, task: dict[str, Any]) -> tuple[Rollout, list[dict[str, Any]]]:
        """verify_text with the per-action 60 s recheck inserted through verify_action_fn: (rollout, rechecks)."""
        base, again = self.fn or verify_action, self.fn_recheck or verify_action
        rechecks: list[dict[str, Any]] = []

        def fn(scene, catalog, move, be, cfg, cache, index):  # verify_action's signature
            res = base(scene, catalog, move, be, self.cfg, cache, index)
            if res.outcome is not Outcome.UNRESOLVED:
                return res
            res2 = again(scene, catalog, move, be, self.cfg_recheck, cache, index)  # same pre-action scene
            rechecks.append({"index": index, "initial": res.to_dict(), "recheck": res2.to_dict(),
                             "budget_s": [self.cfg["budget"]["mtc_max_seconds"], self.recheck_s]})  # fmt: skip
            return res2

        scene = Scene.from_dict(task)
        r = verify_text(
            text, scene, task["goal"], self.backend, self.catalog, self.cfg, self.cache, task["task_id"], fn
        )
        return r, rechecks

    def format_rollout(self, task: dict[str, Any], error: str) -> Rollout:
        scene = Scene.from_dict(task)
        phi0 = GoalChecker(scene, self.catalog).phi(normalize_goal(task["goal"]))
        return Rollout(
            task_id=task["task_id"],
            verifier_version=self.backend.version(),
            parse_ok=False,
            parse_error=error,
            s_exec=scene,
            phi0=phi0,
            phi_exec=phi0,
        )

    def plan_moves(self, text: str | None, task: dict[str, Any]) -> list[Move] | None:
        if text is None:
            return None
        try:
            p = parse_output(text, Scene.from_dict(task).ids(), self.catalog.region_names(), self.max_actions)
        except PlanParseError:
            return None
        return None if p.refused else list(p.moves)

    def score_one(self, task: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
        """One rollout record: the post-recheck rollout JSON plus the rechecks, outcome and taxonomy."""
        text, err = prediction_output(pred)
        rechecks: list[dict[str, Any]] = []
        if text is None:
            r = self.format_rollout(task, err or "no_output")
        else:
            r, rechecks = self.run(text, task)
        label = task["label"]
        tax = taxonomy.classify(
            r,
            task,
            self.backend,
            self.catalog,
            cfg=self.cfg,
            cache=self.cache,
            verify_action_fn=self.fn,
            plan_moves=self.plan_moves(text, task),
        )
        rec = r.to_dict()
        rec.update(
            scene_id=task.get("scene_id"),
            label=label,
            outcome=outcome_of(r, label, tax["primary"]),
            initial_unresolved=bool(rechecks),
            rechecks=rechecks,
            n_actions=None if text is None else _n_actions(text),
            taxonomy=tax,
        )
        return rec


def _n_actions(text: str) -> int | None:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return len(obj["plan"]) if isinstance(obj, dict) and isinstance(obj.get("plan"), list) else None


def outcome_of(r: Rollout, label: str, primary: str | None = None) -> str:
    """Rollout outcome; agrees with the taxonomy: "format" iff primary format."""
    if not r.parse_ok or primary == taxonomy.FORMAT:
        return "format"
    if primary == taxonomy.LABEL_CONTRADICTION:
        return "label_contradiction"
    if label == "infeasible":
        return "refused" if r.refused else "refusal_error"
    if r.refused:
        return "refusal_error"
    if r.success:
        return "success"
    if r.unresolved:
        return "unresolved"
    return "plan_failure"


# --- task sets ------------------------------------------------------------------------------------------------------


def task_status(task: dict[str, Any]) -> str:
    """feasible | infeasible (certified) or an exclusion reason."""
    label = task.get("label")
    if label == "feasible":
        return "feasible" if (task.get("witness_plan") or {}).get("plan") else "excluded:no_witness"
    if label == "infeasible":
        return "infeasible" if task.get("certificate") else "excluded:no_certificate"
    if label in (None, "unresolved"):
        return "excluded:unresolved_at_generation"
    return f"excluded:label_{label}"


def assert_goal_not_met(task: dict[str, Any], catalog: Catalog) -> None:
    if GoalChecker(Scene.from_dict(task), catalog).goal_met(normalize_goal(task["goal"])):
        raise ValueError(f"task {task['task_id']}: the initial scene already satisfies the goal (generator bug)")


# --- metrics --------------------------------------------------------------------------------------------------------


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def _feasible_block(recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    c = Counter(r["outcome"] for r in recs)
    succ, unres = c["success"], c["unresolved"]
    fails = n - succ - unres
    return {
        "n": n,
        "n_success": succ,
        "n_unresolved": unres,
        "n_failures": fails,
        "outcomes": {k: c[k] for k in ("success", "unresolved", "plan_failure", "format", "refusal_error")},
        "S_confirmed": _ratio(succ, n),
        "S_resolved": _ratio(succ, succ + fails),
        "unresolved_rate": _ratio(unres, n),
    }


def _redundant(rec: dict[str, Any], task: dict[str, Any], plan: list[dict[str, Any]]) -> dict[str, bool]:
    objs = [a["object"] for a in plan]
    repeat = len(objs) != len(set(objs))
    undo = False
    if rec.get("s_exec"):
        s0, s1 = Scene.from_dict(task), Scene.from_dict(rec["s_exec"])
        for o in set(objs):
            a, b = s0[o], s1[o]
            dyaw = abs((a.pose.yaw - b.pose.yaw + 180.0) % 360.0 - 180.0)
            if (a.support == b.support and abs(a.pose.x - b.pose.x) <= UNDO_XY and abs(a.pose.y - b.pose.y) <= UNDO_XY
                    and dyaw <= UNDO_YAW):  # fmt: skip
                undo = True
    return {"repeat": repeat, "undo": undo}


def _extras(xs: Sequence[int]) -> dict[str, Any]:
    return {"n": len(xs), "mean": _ratio(sum(xs), len(xs)), "hist": dict(sorted(Counter(xs).items()))}


def efficiency(recs: Sequence[dict[str, Any]], tasks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    succ = [r for r in recs if r["outcome"] == "success"]
    vs_expert, vs_witness, lengths, red, rep, und = [], [], [], 0, 0, 0
    for r in succ:
        t = tasks[r["task_id"]]
        plan = [a["action"] for a in r["actions"]]
        lengths.append(len(plan))
        if (t.get("expert_plan") or {}).get("plan"):
            vs_expert.append(len(plan) - len(t["expert_plan"]["plan"]))
        vs_witness.append(len(plan) - len(t["witness_plan"]["plan"]))
        f = _redundant(r, t, plan)
        rep += f["repeat"]
        und += f["undo"]
        red += f["repeat"] or f["undo"]
    n = len(succ)
    return {
        "n_success": n,
        "mean_actions_per_success": _ratio(sum(lengths), n),
        "extra_vs_expert": _extras(vs_expert),
        "extra_vs_witness_not_minimal": _extras(vs_witness)
        | {"note": "witness (not minimal): reversed scrambles, not an efficiency measure"},
        "redundant_share": _ratio(red, n),
        "redundant_repeat_share": _ratio(rep, n),
        "redundant_undo_share": _ratio(und, n),
    }


def refusal_metrics(feas: Sequence[dict[str, Any]], infeas: Sequence[dict[str, Any]], tasks: dict) -> dict[str, Any]:
    tp = [r for r in infeas if r["outcome"] == "refused"]
    fp = [r for r in feas if r["outcome"] == "refusal_error" and r["refused"]]
    right = [r for r in tp if r["refusal_reason"] == tasks[r["task_id"]].get("refusal_reason")]
    by_reason: dict[str, dict[str, int]] = {}
    for r in infeas:
        exp = str(tasks[r["task_id"]].get("refusal_reason"))
        d = by_reason.setdefault(exp, {"n": 0, "refused": 0, "right_reason": 0})
        d["n"] += 1
        d["refused"] += r["outcome"] == "refused"
        d["right_reason"] += r in right
    return {
        "n_infeasible": len(infeas),
        "n_refused_infeasible": len(tp),
        "n_refused_feasible": len(fp),
        "n_planned_infeasible": sum(r["outcome"] == "refusal_error" for r in infeas),
        "n_format_infeasible": sum(r["outcome"] == "format" for r in infeas),
        "precision": _ratio(len(tp), len(tp) + len(fp)),
        "recall": _ratio(len(tp), len(infeas)),
        "reason_accuracy": _ratio(len(right), len(tp)),
        "false_refusal_rate": _ratio(len(fp), len(feas)),
        "by_reason": by_reason,
    }


def _groups(recs: Sequence[dict[str, Any]], tasks: dict, key: Callable[[dict], list[str]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        for k in key(tasks[r["task_id"]]):
            groups.setdefault(k, []).append(r)
    return {k: _feasible_block(v) for k, v in sorted(groups.items())}


def compute_metrics(
    records: Sequence[dict[str, Any]],
    tasks: dict[str, dict[str, Any]],
    *,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict[str, Any]:
    feas = [r for r in records if r["label"] == "feasible"]
    infeas_all = [r for r in records if r["label"] == "infeasible"]
    contra = [r["task_id"] for r in infeas_all if r["outcome"] == "label_contradiction"]
    infeas = [r for r in infeas_all if r["outcome"] != "label_contradiction"]
    block = _feasible_block(feas)
    sc = [tasks[r["task_id"]]["scene_id"] for r in feas]
    ci: dict[str, Any] = {"method": "scene-clustered percentile bootstrap", "n_boot": n_boot, "seed": seed}
    if feas:
        ci["S_confirmed"] = cluster_bootstrap(sc, [float(r["outcome"] == "success") for r in feas], n_boot, 0.95, seed)
        res = [r for r in feas if r["outcome"] != "unresolved"]
        if res:
            ci["S_resolved"] = cluster_bootstrap(
                [tasks[r["task_id"]]["scene_id"] for r in res],
                [float(r["outcome"] == "success") for r in res],
                n_boot,
                0.95,
                seed,
            )
    block["ci95"] = ci
    rechecked = [r for r in feas if r["initial_unresolved"]]
    acts = [c for r in feas for c in r.get("rechecks", [])]
    block["recheck"] = {
        "n_rechecked": len(rechecked),
        "n_actions_rechecked": len(acts),
        "n_actions_still_unresolved": sum(c["recheck"]["outcome"] == "unresolved" for c in acts),
        "n_success_after_recheck": sum(r["outcome"] == "success" for r in rechecked),
        "n_still_unresolved": sum(r["outcome"] == "unresolved" for r in rechecked),
    }
    labels = [r["taxonomy"] for r in records]
    return {
        "definitions": DEFINITIONS,
        "label_contradictions": {"n": len(contra), "task_ids": contra},
        "feasible": block,
        "infeasible": refusal_metrics(feas, infeas, tasks),
        "efficiency": efficiency(feas, tasks),
        "by_difficulty": _groups(feas, tasks, lambda t: [str(t.get("difficulty") or "null")]),
        "by_dependency": _groups(
            feas, tasks, lambda t: sorted({d["type"] for d in t.get("dependencies") or []}) or ["none"]
        ),
        "by_family": _groups(feas, tasks, lambda t: [str(t.get("family"))]),
        "taxonomy": {
            "all": taxonomy.summarize(labels),
            "feasible": taxonomy.summarize([r["taxonomy"] for r in feas]),
            "infeasible": taxonomy.summarize([r["taxonomy"] for r in infeas_all]),
        },
    }


# --- the row --------------------------------------------------------------------------------------------------------


def score_row(
    tasks: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any]],
    backend: FeasibilityBackend,
    catalog: Catalog,
    *,
    row: str = "",
    cfg: dict[str, Any] | None = None,
    cache: VerdictStore | None = None,
    n_boot: int = N_BOOT,
    seed: int = 0,
    workers: int = 1,
    backend_factory: Callable[[], FeasibilityBackend] | None = None,
    allow_version_mismatch: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score one row: (rollout records in task order, metrics)."""
    by_id: dict[str, dict[str, Any]] = {}
    excluded: Counter[str] = Counter()
    for t in tasks:
        if t["task_id"] in by_id:
            raise ValueError(f"duplicate task_id {t['task_id']}")
        st = task_status(t)
        if st.startswith("excluded:"):
            excluded[st.split(":", 1)[1]] += 1
            continue
        assert_goal_not_met(t, catalog)
        by_id[t["task_id"]] = t
    preds: dict[str, dict[str, Any]] = {}
    for p in predictions:
        if p["task_id"] in preds:
            raise ValueError(f"duplicate prediction for {p['task_id']}")
        preds[p["task_id"]] = p
    known = {t["task_id"] for t in tasks}
    unknown = sorted(set(preds) - known)
    order = list(by_id.values())
    version = backend.version()
    task_versions = Counter(str(t.get("verifier_version")) for t in order)
    mismatch = {v: n for v, n in sorted(task_versions.items()) if v != version}
    if mismatch and not allow_version_mismatch:
        raise VersionMismatch(
            f"{sum(mismatch.values())} task(s) were labelled under verifier_version {sorted(mismatch)}, the scoring "
            f"backend is {version!r}; pass --allow-version-mismatch for a dev-only score"
        )

    if workers <= 1 or backend_factory is None:
        sc = Scorer(backend, catalog, cfg, cache)
        records = [sc.score_one(t, preds.get(t["task_id"])) for t in order]
    else:
        local = threading.local()

        def one(t: dict[str, Any]) -> dict[str, Any]:
            if not hasattr(local, "sc"):
                local.sc = Scorer(backend_factory(), catalog, cfg, cache)
            return local.sc.score_one(t, preds.get(t["task_id"]))

        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            records = list(ex.map(one, order))

    metrics = compute_metrics(records, by_id, n_boot=n_boot, seed=seed)
    stub_tasks = any(v.startswith("stub") for v in task_versions)
    head = {
        "row": row,
        "backend": version,
        "dev_only": version.startswith("stub") or stub_tasks or bool(mismatch),
        "verifier_version": version,
        "version_check": {
            "task_versions": dict(task_versions),
            "mismatch": mismatch,
            "allowed": allow_version_mismatch,
        },
        "scored": dt.datetime.now().isoformat(timespec="seconds"),
        "n_tasks_in_file": len(tasks),
        "n_certified": len(by_id),
        "excluded": dict(sorted(excluded.items())),
        "predictions": {
            "n": len(predictions),
            "missing": sum(1 for t in order if t["task_id"] not in preds),
            "unknown_task_ids": len(unknown),
            "skipped_excluded_tasks": sum(1 for p in preds if p in known and p not in by_id),
        },
        "recheck_seconds": float((cfg or catalog.vcfg)["budget"]["recheck_seconds"]),
    }
    if head["dev_only"]:
        why = (
            "stub backend"
            if version.startswith("stub")
            else "stub-labelled tasks"
            if stub_tasks
            else "version mismatch"
        )
        head["WARNING"] = f"DEV ONLY ({why}): these numbers must never be reported."
    lc = metrics["label_contradictions"]
    if lc["n"]:
        print(f"WARNING: {lc['n']} LABEL CONTRADICTION(S): a plan passed and met the goal on a certified infeasible "
              f"task: {lc['task_ids']}", file=sys.stderr)  # fmt: skip
    return records, head | metrics


def write_row(results_dir: Path | str, row: str, records: Sequence[dict[str, Any]], metrics: dict[str, Any]) -> Path:
    """rollouts.jsonl (gitignored) and metrics.json, keeping an existing `provenance` block (the runner's)."""
    d = Path(results_dir) / row
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "rollouts.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    path = d / "metrics.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    out = dict(metrics)
    if "provenance" in old:
        out["provenance"] = old["provenance"]
    tmp = path.with_name("metrics.json.tmp")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    os.replace(tmp, path)
    return path


# --- CLI ------------------------------------------------------------------------------------------------------------


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_files(tasks: str | Path, predictions: str | Path) -> dict[str, str]:
    """CLI-only metrics.json head keys (additive): which task and prediction files were scored. tells task-set versions
    apart by them (e.g. heldout_human grammar vs llm_freeform).
    """
    return {
        "tasks_file": str(tasks),
        "tasks_sha256": file_sha256(tasks),
        "predictions_sha256": file_sha256(predictions),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ptw.eval.score", description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--row", required=True)
    ap.add_argument("--backend", choices=("stub", "moveit"), required=True)
    ap.add_argument("--socket", default=None, help="verifier pool socket for --backend moveit")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--workers", type=int, default=1, help="concurrent pool clients (moveit only)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-version-mismatch", action="store_true", help="score anyway; the row becomes dev_only")
    return ap


def main(argv: list[str] | None = None) -> int:
    from ptw.gen.reverse import SOCKET_ENV, BackendUnavailable, make_backend
    from ptw.gen.scenes import default_catalog

    a = build_parser().parse_args(argv)
    if a.socket:
        os.environ[SOCKET_ENV] = a.socket
    catalog = default_catalog()
    try:
        backend = make_backend(a.backend, catalog)
    except BackendUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    factory = (lambda: make_backend("moveit", catalog)) if a.backend == "moveit" and a.workers > 1 else None
    try:
        records, metrics = score_row(
            _read_jsonl(a.tasks),
            _read_jsonl(a.predictions),
            backend,
            catalog,
            row=a.row,
            n_boot=a.n_boot,
            seed=a.seed,
            workers=a.workers,
            backend_factory=factory,
            allow_version_mismatch=a.allow_version_mismatch,
        )
    except VersionMismatch as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    metrics = metrics | input_files(a.tasks, a.predictions)
    path = write_row(a.results_dir, a.row, records, metrics)
    f = metrics["feasible"]
    print(
        f"[score] {a.row}: {f['n']} feasible, S_confirmed {f['S_confirmed']}, S_resolved {f['S_resolved']}, "
        f"unresolved {f['unresolved_rate']}; {metrics['infeasible']['n_infeasible']} infeasible -> {path}"
        + ("  [DEV ONLY: never report]" if metrics["dev_only"] else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
