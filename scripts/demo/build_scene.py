"""Build and certify the demo scene "Stack the blocks, largest at the bottom." on the MoveIt pool.

    python -m ptw.verifier.cli serve --workers 1 --socket /tmp/ptw_demo.sock &
    python scripts/demo/build_scene.py --socket /tmp/ptw_demo.sock

Writes scene.json, task.jsonl and the witness rollout to --out (default scripts/demo/data).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ptw.backends.moveit_client import MoveItBackend  # noqa: E402
from ptw.core.scene import Scene  # noqa: E402
from ptw.gen.labels import label_task  # noqa: E402
from ptw.gen.scenes import default_catalog  # noqa: E402

INSTRUCTION = "Stack the blocks, largest at the bottom."
LARGE, MEDIUM, SMALL, BOX = "block_1", "block_2", "block_3", "box_1"
GOAL = {"predicates": [{"pred": "on", "args": [MEDIUM, LARGE]}, {"pred": "on", "args": [SMALL, MEDIUM]}]}
MIN_VISIBLE_PX = 150  # user-view pixels that change when the large block is removed (512 x 512 image)
SCENE_ID = "demo"
TASK_ID = "demo-F2"
STEM = "demo"

# large block (0.06 m cube) at (LX, LY); box_1 (0.12 x 0.10 x 0.14, yaw 0) in front of it (smaller y) with no gap
LX, LY = -0.05, 0.52
BOX_Y = round(LY - 0.03 - 0.05, 3)  # box_1 back face touches the large block's front face (0 cm gap)


def item(oid: str, cat: str, color: str, size: str, x: float, y: float, yaw: float = 0.0) -> dict[str, Any]:
    return {
        "id": oid,
        "category": cat,
        "color": color,
        "size": size,
        "pose": {"x": x, "y": y, "z": 0.0, "yaw": yaw},
        "support": "table",
    }


def candidate_scene(box_dx: float, side_box: bool) -> dict[str, Any]:
    objs = [
        item(LARGE, "block", "red", "large", LX, LY),
        item(MEDIUM, "block", "blue", "medium", 0.22, 0.36),
        item(SMALL, "block", "yellow", "small", 0.30, 0.22),
        item(BOX, "box", "orange", "default", round(LX + box_dx, 3), BOX_Y),
        item("cup_1", "cup", "green", "default", -0.40, 0.22),
    ]
    if side_box:  # right of the large block, 2 cm gap, its front face 0.5 cm behind box_1's back face
        objs.append(item("box_2", "box", "purple", "default", 0.06, 0.545))
    return {"scene_id": SCENE_ID, "split": "demo", "seed": 0, "objects": objs, "fixtures": []}


CANDIDATES: list[dict[str, Any]] = [
    {"name": "A_box_front_only", "box_dx": 0.0, "side_box": False,
     "about": "box_1 directly in front of the large block, no side neighbour"},
    {"name": "B_box_front_side_box", "box_dx": 0.0, "side_box": True,
     "about": "box_1 directly in front, box_2 2 cm to the right of the large block"},
    {"name": "C_box_front_left7_side_box", "box_dx": -0.07, "side_box": True,
     "about": "box_1 in front, shifted 7 cm left (covers 2 cm of the block's width), box_2 to the right"},
    {"name": "D_box_front_left6_side_box", "box_dx": -0.06, "side_box": True,
     "about": "box_1 in front, shifted 6 cm left (covers 3 cm of the block's 6 cm width), box_2 to the right"},
]  # fmt: skip


def mv(obj: str, dest: dict[str, Any]) -> dict[str, Any]:
    return {"action": "move", "object": obj, "destination": dest}


GOAL_ONLY = {"plan": [mv(MEDIUM, {"type": "on", "target": LARGE}), mv(SMALL, {"type": "on", "target": MEDIUM})]}
WITNESS = {"plan": [mv(BOX, {"type": "region", "region": "left"}), *copy.deepcopy(GOAL_ONLY["plan"])]}


def visible_px(scene: dict[str, Any]) -> int:
    """User-view pixels of the large block: render with and without it and count the pixels that differ."""
    import numpy as np

    from ptw.render.render import render_raw

    cat = default_catalog()
    full = render_raw(Scene.from_dict(scene), cat)["user"].astype(int)
    rest = copy.deepcopy(scene)
    rest["objects"] = [o for o in rest["objects"] if o["id"] != LARGE]
    without = render_raw(Scene.from_dict(rest), cat)["user"].astype(int)
    return int((np.abs(full - without).sum(axis=2) > 30).sum())


def summarize(rollout: dict[str, Any], cached: list[bool]) -> list[dict[str, Any]]:
    out = []
    for a, c in zip(rollout["actions"], cached + [False] * (len(rollout["actions"]) - len(cached)), strict=False):
        out.append({k: a.get(k) for k in ("index", "action", "outcome", "reason_code", "reason", "grasp", "placement",
                                          "support", "pairs_tried", "time_s")} | {"cached": c})  # fmt: skip
    return out


def task_record(scene: dict[str, Any], vv: str, cand: dict[str, Any], image_paths: dict[str, str] | None) -> dict:
    return {
        "task_id": TASK_ID,
        "scene_id": SCENE_ID,
        "split": "demo",
        "seed": 0,
        "scene_seed": None,
        "objects": scene["objects"],
        "fixtures": scene["fixtures"],
        "image_paths": image_paths,
        "instruction": INSTRUCTION,
        "instruction_source": "grammar",
        "grammar_version": "v1",
        "family": "F2_stack",
        "goal": GOAL,
        "label": "feasible",
        "witness_plan": WITNESS,
        "certificate": None,
        "expert_plan": None,
        "planted": {
            "note": "hand-built demo scene (scripts/demo/build_scene.py); measured labels are `dependencies` / "
            "`difficulty`",
            "candidate": cand["name"],
            "about": cand["about"],
            "intended": {"type": "occupied_region", "goal_move": GOAL_ONLY["plan"][0], "by": [BOX]},
        },
        "verifier_version": vv,
        "generator": {"version": "demo-v1", "script": "scripts/demo/build_scene.py"},
        "initial_scene": scene,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--socket", default=os.environ.get("PTW_VERIFIER_SOCKET", "/tmp/ptw.sock"))
    p.add_argument("--out", type=Path, default=REPO / "scripts" / "demo" / "data")
    a = p.parse_args()

    backend = MoveItBackend(a.socket, timeout_s=300.0, plan_timeout_margin_s=120.0, pool_timeout_s=1800.0)
    vv = backend.version()
    catalog = default_catalog()
    print(f"pool {a.socket}  verifier_version {vv}", flush=True)
    sweep: list[dict[str, Any]] = []
    kept: dict[str, Any] | None = None
    for cand in CANDIDATES:
        scene = candidate_scene(cand["box_dx"], cand["side_box"])
        Scene.from_dict(scene)  # parses
        row: dict[str, Any] = {"name": cand["name"], "about": cand["about"], "scene": scene, "rejected": None}
        row["visible_px"] = vis = visible_px(scene)
        t0 = time.perf_counter()
        ro, cached = backend.verify_plan_flags(scene, GOAL, GOAL_ONLY, task_id=f"{TASK_ID}:goal_only")
        row["goal_only"] = {"actions": summarize(ro, cached), "goal_met": ro["goal_met"],
                            "wall_s": round(time.perf_counter() - t0, 2)}  # fmt: skip
        fail = next((x for x in ro["actions"] if x["outcome"] != "pass"), None)
        print(f"[{cand['name']}] visible_px={vis} goal-only: "
              f"{[(x['outcome'], x['reason_code']) for x in ro['actions']]} goal_met={ro['goal_met']}", flush=True)  # fmt: skip
        if fail is None or fail["outcome"] != "certified_fail" or fail["reason_code"].split(":")[-1] != BOX:
            row["rejected"] = (
                "goal-only plan passes (box_1 does not block)" if fail is None else
                f"goal-only fails with {fail['outcome']} {fail['reason_code']}, not a certified fail naming {BOX}"
            )  # fmt: skip
        elif vis < MIN_VISIBLE_PX:
            row["rejected"] = f"large block hidden in the user image ({vis} px < {MIN_VISIBLE_PX})"
        if row["rejected"] is None:
            t0 = time.perf_counter()
            wro, wcached = backend.verify_plan_flags(scene, GOAL, WITNESS, task_id=f"{TASK_ID}:witness")
            row["witness"] = {"actions": summarize(wro, wcached), "goal_met": wro["goal_met"],
                              "wall_s": round(time.perf_counter() - t0, 2)}  # fmt: skip
            print(f"   witness: {[(x['outcome'], x['reason_code']) for x in wro['actions']]} "
                  f"goal_met={wro['goal_met']}", flush=True)  # fmt: skip
            if not (wro["goal_met"] and all(x["outcome"] == "pass" for x in wro["actions"])):
                row["rejected"] = "witness plan does not pass with goal_met"
        if row["rejected"] is None:
            t0 = time.perf_counter()
            lab = label_task(task_record(scene, vv, cand, None), backend, catalog)
            row["label"] = {"difficulty": lab["difficulty"], "dependencies": lab["dependencies"],
                            "wall_s": round(time.perf_counter() - t0, 2)}  # fmt: skip
            blockers = [d for d in lab["dependencies"] if BOX in (d.get("blocker") or [])]
            print(
                f"   label: {lab['difficulty']} {[(d['type'], d['blocker']) for d in lab['dependencies']]}", flush=True
            )
            if lab["difficulty"] not in ("d1", "d2") or not blockers:
                row["rejected"] = f"label {lab['difficulty']} without a {BOX} blocker"
            else:
                kept = {"cand": cand, "scene": scene, "rollout": wro, "cached": wcached, "goal_only": ro,
                        "goal_only_cached": cached, "label": lab}  # fmt: skip
        sweep.append(row)
        if row["rejected"]:
            print(f"   rejected: {row['rejected']}", flush=True)
        if kept is not None:
            print(f"   kept {cand['name']}", flush=True)
            break

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "sweep.json").write_text(json.dumps({"verifier_version": vv, "candidates": sweep}, indent=1) + "\n")
    if kept is None:
        print("no candidate met every criterion; see sweep.json", file=sys.stderr)
        return 1

    from ptw.render.render import render_scene

    scene = kept["scene"]
    img_dir = a.out / "images"
    render_scene(Scene.from_dict(scene), catalog, img_dir, STEM)
    rel = {v: str((img_dir / f"{STEM}_{v}.jpg").resolve().relative_to(REPO)) for v in ("user", "top")}
    rec = kept["label"]
    rec["image_paths"] = rel
    rec["expected"] = [
        {"kind": "witness", "index": x["index"], "action": x["action"], "outcome": x["outcome"],
         "reason_code": x["reason_code"]} for x in kept["rollout"]["actions"]
    ] + [{"kind": "goal_after_witness", "goal_met": kept["rollout"]["goal_met"]}] + [
        {"kind": "goal_only", "index": x["index"], "action": x["action"], "outcome": x["outcome"],
         "reason_code": x["reason_code"]} for x in kept["goal_only"]["actions"]
    ]  # fmt: skip
    (a.out / "scene.json").write_text(json.dumps(scene, indent=1) + "\n")
    (a.out / "task.jsonl").write_text(json.dumps(rec, separators=(",", ":")) + "\n")
    for name, ro, cached in (("witness", kept["rollout"], kept["cached"]),
                             ("goal_only", kept["goal_only"], kept["goal_only_cached"])):  # fmt: skip
        out = {"task_id": TASK_ID, "verifier_version": vv, "plan": WITNESS if name == "witness" else GOAL_ONLY,
               "cached": cached, "rollout": ro}  # fmt: skip
        (a.out / f"{name}_rollout.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}/{{scene.json,task.jsonl,witness_rollout.json,goal_only_rollout.json,sweep.json}} and "
          f"{rel['user']}, {rel['top']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
