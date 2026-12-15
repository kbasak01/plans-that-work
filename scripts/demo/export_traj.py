"""Re-verify a plan on the MoveIt pool and export the joint trajectories of every action for the replay.

python scripts/demo/export_traj.py --socket /tmp/ptw_demo.sock                      # witness plan
python scripts/demo/export_traj.py --socket /tmp/ptw_demo.sock --plan scripts/demo/data/model_plan.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ptw.backends.moveit_client import MoveItBackend  # noqa: E402
from ptw.core.candidates import Placement, apply_placement  # noqa: E402
from ptw.core.scene import Pose, Scene  # noqa: E402
from ptw.gen.scenes import default_catalog  # noqa: E402
from ptw.verifier.sequential import planner_seed  # noqa: E402

TRAJ_VERSION = "traj-v1"


def load_task(path: Path) -> dict[str, Any]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if len(lines) != 1:
        sys.exit(f"{path}: expected one task record, found {len(lines)}")
    return json.loads(lines[0])


def load_plan(arg: str, task: dict[str, Any]) -> tuple[str, str | dict[str, Any]]:
    """(name, output for verify_plan): the witness, or a model output file."""
    if arg == "witness":
        return "witness", task["witness_plan"]
    p = Path(arg)
    if not p.exists():
        sys.exit(f"plan file {p} does not exist")
    raw = p.read_text()
    name = p.stem.removesuffix("_plan")
    try:
        d = json.loads(raw)
    except ValueError:
        return name, raw
    if isinstance(d, dict) and isinstance(d.get("output"), str):
        return name, d["output"]
    if isinstance(d, dict) and ("plan" in d or "infeasible" in d):
        return name, {k: d[k] for k in ("plan", "infeasible") if k in d}
    return name, raw


def scene_of(task: dict[str, Any]) -> dict[str, Any]:
    if task.get("initial_scene"):
        return task["initial_scene"]
    return {"scene_id": task["scene_id"], "objects": task["objects"], "fixtures": task.get("fixtures", [])}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--socket", default=os.environ.get("PTW_VERIFIER_SOCKET", "/tmp/ptw.sock"))
    p.add_argument("--task", type=Path, default=REPO / "scripts" / "demo" / "data" / "task.jsonl")
    p.add_argument("--plan", default="witness", help="'witness' or a model plan file")
    p.add_argument("--out", type=Path, default=None, help="default: the task's directory")
    p.add_argument("--allow-fail", action="store_true", help="export failing, goal-missing and refused plans too")
    p.add_argument("--name", default=None, help="output stem and plan_name (default: plan file stem minus _plan)")
    a = p.parse_args()
    if a.name is not None and (not a.name or "/" in a.name or a.name.startswith(".")):
        p.error("--name must be a plain file stem")

    task = load_task(a.task)
    name, output = load_plan(a.plan, task)
    if a.name is not None:
        name = a.name
    out_dir = a.out or a.task.parent
    catalog = default_catalog()
    vcfg = catalog.vcfg
    salt = str(vcfg["seeding"]["planner_seed_salt"])
    # The verifier gives a pair max_s - (time spent on earlier pairs of the action); the full budget here can only
    # differ for actions with pairs_tried > 1, and the planner is deterministic for a given seed when it finishes.
    budget_s = float(vcfg["budget"]["mtc_max_seconds"])
    backend = MoveItBackend(a.socket, timeout_s=300.0, plan_timeout_margin_s=120.0, pool_timeout_s=1800.0)
    vv = backend.version()
    if task.get("verifier_version") != vv:
        sys.exit(f"task verifier_version {task.get('verifier_version')} != pool {vv}; rebuild the task first")

    scene_d = scene_of(task)
    t0 = time.perf_counter()
    rollout, cached = backend.verify_plan_flags(scene_d, task["goal"], output, task_id=task["task_id"])
    print(f"verify_plan ({name}): {[(x['outcome'], x['reason_code']) for x in rollout['actions']]} "
          f"goal_met={rollout['goal_met']} ({time.perf_counter() - t0:.1f} s)", flush=True)  # fmt: skip
    out_dir.mkdir(parents=True, exist_ok=True)
    verdicts = {
        "task_id": task["task_id"],
        "verifier_version": vv,
        "plan": output,
        "cached": cached,
        "rollout": rollout,
    }
    # witness_rollout.json is build_scene.py's certification record: a re-export writes witness_export_rollout.json
    rollout_name = "witness_export_rollout.json" if name == "witness" else f"{name}_rollout.json"
    (out_dir / rollout_name).write_text(json.dumps(verdicts, indent=1) + "\n")
    # --allow-fail markers, added to the traj only when they apply
    extra: dict[str, Any] = {}
    unparsed = not rollout.get("parse_ok", True)
    if unparsed or rollout.get("refused"):
        print(f"plan did not parse or is a refusal: {rollout.get('parse_error') or rollout.get('refusal_reason')}")
        if not a.allow_fail:
            return 2
        if unparsed:
            extra["parse_error"] = rollout.get("parse_error") or "unparsed"
        else:
            extra["refused"] = True
            extra["refusal_reason"] = rollout.get("refusal_reason")
    bad = [x for x in rollout["actions"] if x["outcome"] != "pass"]
    if not extra and (bad or not rollout["actions"]):
        what = "abort" if not a.allow_fail else "--allow-fail, exporting the passing prefix"
        print(f"{what}: action {bad[0]['index'] if bad else '-'} is not pass "
              f"({bad[0]['outcome']} {bad[0]['reason_code']})" if bad else f"{what}: empty plan")  # fmt: skip
        if not a.allow_fail:
            return 2
        if bad:
            extra["failed_at"] = bad[0]["index"]
            extra["failure"] = bad[0]
        elif not rollout.get("goal_met", False):
            extra["goal_miss"] = True
    elif not extra and not rollout.get("goal_met", False):
        print("every action passes but the goal is not met", flush=True)
        if a.allow_fail:  # without --allow-fail such a plan is exported unmarked
            extra["goal_miss"] = True
    if "refused" in extra or "parse_error" in extra:
        n_export = 0
    else:
        n_export = int(extra.get("failed_at", len(rollout["actions"])))

    s = Scene.from_dict(scene_d)
    scenes = [s.to_dict()]
    actions: list[dict[str, Any]] = []
    for res in rollout["actions"][:n_export]:
        act, i = res["action"], res["index"]
        seed = planner_seed(s.signature(), act, salt)
        wsig = backend.load_scene(s)
        req = {
            "op": "plan",
            "signature": wsig,
            "object": act["object"],
            "grasp": {"name": res["grasp"]["name"]},
            "placement": res["placement"],
            "support": res["support"],
            "seed": seed,
            "budget_s": budget_s,
        }
        t1 = time.perf_counter()
        resp = backend._call({**req, "return_trajectory": True}, budget_s + 120.0)
        dt = time.perf_counter() - t1
        rep = backend._call(req, budget_s + 120.0)
        if resp.get("result") != "pass" or not resp.get("segments"):
            print(f"abort: plan of action {i} returned {resp.get('result')} ({resp.get('detail')})")
            return 3
        pl = res["placement"]
        fp = resp.get("final_pose") or {}
        dpos = math.dist([fp.get(k, math.nan) for k in "xyz"], [pl[k] for k in "xyz"])
        dyaw = ((fp.get("yaw", math.nan) - pl["yaw"] + 180.0) % 360.0) - 180.0 if fp else math.nan
        nxt = apply_placement(s, act["object"], Placement(Pose(**pl), res["support"]))
        segs = resp["segments"]
        actions.append(
            {
                "index": i,
                "action": act,
                "verdict": {
                    k: res.get(k)
                    for k in (
                        "outcome",
                        "reason_code",
                        "reason",
                        "grasp",
                        "placement",
                        "support",
                        "pairs_tried",
                        "time_s",
                    )
                },  # fmt: skip
                "verdict_cached": cached[i] if i < len(cached) else None,
                "plan_request": {k: v for k, v in req.items() if k != "signature"},
                "scene_signature": s.signature(),
                "worker_signature": wsig,
                "result": resp["result"],
                "planners": resp.get("planners"),
                "detail": resp.get("detail"),
                "trajectory_id": resp.get("trajectory_id"),
                "trajectory_id_repeat": rep.get("trajectory_id"),
                "trajectory_repeat_equal": resp.get("trajectory_id") == rep.get("trajectory_id"),
                "final_pose": fp,
                "final_pose_vs_placement": {"dpos_m": dpos, "dyaw_deg": dyaw},
                "plan_wall_s": round(dt, 3),
                "segments": segs,
            }
        )
        dur = sum(sg["times"][-1] for sg in segs if sg["times"])
        print(f"  action {i} {act['object']} -> {act['destination']}: {resp['result']} traj {resp.get('trajectory_id')[:12]} "
              f"repeat_equal={resp.get('trajectory_id') == rep.get('trajectory_id')} "
              f"{len([sg for sg in segs if sg['points']])} motion segments, {dur:.1f} s of motion; "
              f"final_pose - placement {dpos * 1000:.2f} mm", flush=True)  # fmt: skip
        s = nxt
        scenes.append(s.to_dict())

    if not extra.keys() & {"refused", "parse_error", "failed_at"} and rollout.get("s_exec") is not None:
        s_exec = Scene.from_dict(rollout["s_exec"])
        if s_exec.signature() != s.signature():
            print("abort: the exported final state differs from the rollout's s_exec")
            return 4
    out = {
        "version": TRAJ_VERSION,
        "task_id": task["task_id"],
        "plan_name": name,
        "instruction": task["instruction"],
        "goal": task["goal"],
        "verifier_version": vv,
        "home": vcfg["robot"]["home"],
        "plan": output,
        "rollout": {k: rollout.get(k) for k in ("executed_prefix", "goal_met", "phi0", "phi_exec")}
        | {"actions": rollout["actions"]},
        "scenes": scenes,
        "actions": actions,
        **extra,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{name}_traj.json"
    dst.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
