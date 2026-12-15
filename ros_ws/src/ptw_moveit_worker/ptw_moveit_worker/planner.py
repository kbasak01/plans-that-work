"""MoveIt Task Constructor pick-and-place, home to home, for one (grasp, placement) pair."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from moveit.core.collision_detection import CollisionRequest, CollisionResult
from moveit.core.planning_scene import PlanningScene
from moveit.core.robot_model import RobotModel

from ptw_moveit_worker import geometry as G
from ptw_moveit_worker.backend import StaticChecker, StaticResult, collision_object, new_scene

JI_MAX_STEP = 0.01  # rad: JointInterpolation interpolates and checks every state at this joint step
DENSE_STEP = 0.01  # rad: dense re-check of MultiPlanner segments
PRESHAPE_MARGIN = 0.01
LINE_SEP = "#"  # stage name of a line-move waypoint: <move>#<j>
STAGE_TIMEOUT_S = 1.0e3  # MTC per-stage timeout; never binding (iteration caps and budget_s are)
CHOMP_OVERRIDES: dict[str, Any] = {
    "planning_time_limit": 1.0e3,  # wall clock: never binding, so CHOMP stops on iterations
    "max_iterations": 200,
    "max_iterations_after_collision_free": 5,
    "use_stochastic_descent": False,
    "enable_failure_recovery": False,
    "add_randomness": False,
    "use_hamiltonian_monte_carlo": False,
    "animate_path": False,
    "animate_endeffector": False,
    # Validate the waypoints; no time parameterisation (the raw CHOMP waypoints are what is hashed and re-checked)
    "response_adapters": ["default_planning_response_adapters/ValidateSolution"],
}
NODE_NAME = "ptw_moveit_worker"
MULTI_SEGMENTS = ("pregrasp", "transfer", "home")


def node_params() -> dict[str, Any]:
    chomp = yaml.safe_load(Path(G.CHOMP_PATH).read_text())
    chomp.update(CHOMP_OVERRIDES)
    return {
        "robot_description": Path(G.URDF_PATH).read_text(),
        "robot_description_semantic": Path(G.SRDF_PATH).read_text(),
        "robot_description_planning": yaml.safe_load(Path(G.JOINT_LIMITS_PATH).read_text()),
        "chomp": chomp,
    }


class Ros:
    """rclcpp (MTC's own binding) + one node with the generated parameters; the robot model that node loads."""

    def __init__(self) -> None:
        import rclcpp
        from moveit.task_constructor import core

        d = Path(tempfile.mkdtemp(prefix="ptw_worker_params_"))
        pf = d / "params.yaml"
        pf.write_text(yaml.safe_dump({"/**": {"ros__parameters": node_params()}}, sort_keys=True))
        rclcpp.init(["ptw_moveit_worker", "--ros-args", "--params-file", str(pf), "--log-level", "warn"])
        opts = rclcpp.NodeOptions()
        # CHOMP reads its parameters with get_parameter (no declare): overrides must be auto-declared to be seen
        opts.automatically_declare_parameters_from_overrides = True
        opts.allow_undeclared_parameters = True
        self.node = rclcpp.Node(NODE_NAME, opts)
        loader = core.Task("ptw_loader", False)
        loader.loadRobotModel(self.node)
        self.model: RobotModel = loader.getRobotModel()
        self._loader = loader


@dataclass
class Waypoints:
    q_pregrasp: list[float]
    q_grasp: list[float]
    q_place: list[float]
    q_preplace: list[float]
    line_pick: list[list[float]] | None
    line_place: list[list[float]] | None  # q_place -> line end (= q_preplace); None: JI fallback
    line_fail: dict[str, str]  # side ("pick"/"place") -> why its line is not used (no_ik/joint_step/off_line/collision)
    q_pregrasp_v5: list[float]  # static_check's separately solved pre-grasp / pre-place: the JI fallback endpoints
    q_preplace_v5: list[float]
    hold: float
    preshape: float
    t_obj_tcp: np.ndarray  # TCP in the object frame (static_check's grasp frame, accepted roll)
    t_hand_obj: np.ndarray  # object frame in the hand frame while held (the ideal grasp offset)
    pick_supports: list[str]
    place_supports: list[str]


@dataclass
class PlanResult:
    result: str
    trajectory_id: str | None = None
    final_pose: dict[str, float] | None = None
    static_reason: str | None = None
    detail: str | None = None
    segments: list[dict[str, Any]] = field(default_factory=list)  # [{name, planner, joint_names, points, times}]
    planners: dict[str, str] | None = None  # MultiPlanner segment -> "ji" | "chomp" (which one solved it)


def _round(v: float) -> float:
    return round(float(v), 6) + 0.0  # + 0.0 folds -0.0 into 0.0


def trajectory_id(segments: list[dict[str, Any]]) -> str:
    canon = [[s["name"], list(s["joint_names"]), [[_round(v) for v in p] for p in s["points"]]] for s in segments]
    return hashlib.sha256(json.dumps(canon, separators=(",", ":")).encode()).hexdigest()


def _yaw_deg(r: np.ndarray) -> float:
    return math.degrees(math.atan2(r[1, 0], r[0, 0])) % 360.0


class MotionPlanner:
    def __init__(self, checker: StaticChecker, ros: Ros):
        self.chk, self.ros, self.cfg = checker, ros, checker.cfg
        assert checker.model is ros.model, "static_check and MTC must share one robot model"
        self.model = checker.model
        self._req = CollisionRequest()

    # ------------------------------------------------------------------ waypoints

    def waypoints(self, ls: Any, item: G.Item, sr: StaticResult) -> Waypoints:
        """Joint waypoints of the accepted static_check chain."""
        assert sr.q_grasp and sr.q_pregrasp and sr.q_place and sr.q_preplace
        assert sr.pick_key is not None and sr.pick_seed is not None
        assert sr.place_key is not None and sr.place_seed is not None and sr.t_obj_tcp is not None
        lp = self.chk.line_waypoints("line_pick", sr.pick_key, sr.pick_seed, sr.q_grasp)
        lq = self.chk.line_waypoints("line_place", sr.place_key, sr.place_seed, sr.q_place)
        fail = {side: v for side, v in (("pick", lp), ("place", lq)) if isinstance(v, str)}
        line_pick = None if isinstance(lp, str) else lp
        line_place = None if isinstance(lq, str) else lq
        pick_sup = G.placement_supports(ls.parsed, item.id, item.x, item.y, item.z, self.chk.on_vertical)
        return Waypoints(
            q_pregrasp=line_pick[-1] if line_pick else sr.q_pregrasp,
            q_grasp=sr.q_grasp,
            q_place=sr.q_place,
            q_preplace=line_place[-1] if line_place else sr.q_preplace,
            line_pick=line_pick,
            line_place=line_place,
            line_fail=fail,
            q_pregrasp_v5=sr.q_pregrasp,
            q_preplace_v5=sr.q_preplace,
            hold=sr.fingers_hold,
            preshape=min(G.FINGER_OPEN, sr.fingers_hold + PRESHAPE_MARGIN),
            t_obj_tcp=sr.t_obj_tcp,
            t_hand_obj=G.invert(G.hand_from_tcp(sr.t_obj_tcp)),
            pick_supports=sorted(pick_sup),
            place_supports=list(sr.supports),
        )

    # ------------------------------------------------------------------ scenes

    def _world_scene(self, ls: Any, skip: str | None = None) -> PlanningScene:
        sc = new_scene(self.model)
        for b in ls.parsed.bodies:
            if b.report_id == skip and not b.body_id.endswith(G.WALLS_SUFFIX):
                continue
            sc.apply_collision_object(ls.msgs[b.body_id])
        return sc

    def _set(self, sc: PlanningScene, q: list[float], fingers: float) -> None:
        st = sc.current_state
        st.set_joint_group_positions(G.ARM_GROUP, np.array(q, dtype=float))
        st.set_joint_group_positions("hand", np.array([fingers]))
        st.update()

    def start_scene(self, ls: Any) -> PlanningScene:
        sc = self._world_scene(ls)
        self._set(sc, self.chk.home, G.FINGER_OPEN)
        return sc

    def _held_object_msg(self, item: G.Item, t_link0_obj: np.ndarray) -> Any:
        return collision_object(item.id, G.PLANNING_FRAME, t_link0_obj, G.shape_prims(item.shape))

    def _hand_link0(self, q: list[float], fingers: float) -> np.ndarray:
        st = self.chk.robot_state(q, fingers)
        return np.array(st.get_global_link_transform(G.HAND_LINK))

    # ------------------------------------------------------------------ dense re-check

    def _check_scene(self, ls: Any, item: G.Item, wp: Waypoints, seg: str) -> tuple[PlanningScene, float]:
        """This module's own copy of the scene a MultiPlanner segment runs in, and the finger value it holds."""
        if seg == "pregrasp":
            return self.start_scene(ls), wp.preshape
        if seg == "transfer":
            sc = self._world_scene(ls, skip=item.id)
            sc.process_attached_collision_object(self.chk.attached_object(item, wp.t_obj_tcp))
            return sc, wp.hold
        # home: the object rests where it was released
        sc = self._world_scene(ls, skip=item.id)
        t_obj = self._hand_link0(wp.q_place, wp.hold) @ wp.t_hand_obj
        sc.apply_collision_object(self._held_object_msg(item, t_obj))
        return sc, wp.preshape

    def dense_ok(self, sc: PlanningScene, fingers: float, points: list[list[float]]) -> bool:
        st = sc.current_state
        prev = None
        for p in points:
            q = np.array(p[:7], dtype=float)
            if prev is None:
                qs = [q]
            else:
                n = _steps(prev, q)
                qs = [prev + (q - prev) * (k / n) for k in range(1, n + 1)]
            for qq in qs:
                st.set_joint_group_positions(G.ARM_GROUP, qq)
                st.set_joint_group_positions("hand", np.array([fingers]))
                st.update()
                res = CollisionResult()
                sc.check_collision(self._req, res, st)
                if res.collision:
                    return False
            prev = q
        return True

    # ------------------------------------------------------------------ plan

    def plan(self, sig: str, obj: Any, grasp: Any, placement: Any, budget_s: float, support: Any = None) -> PlanResult:
        t0 = time.monotonic()
        ls = self.chk.get_scene(sig)
        sr = self.chk.static_check(sig, obj, grasp, placement, support)
        if not sr.ok:
            return PlanResult("fail", static_reason=sr.reason, detail="static_check")
        item = ls.parsed.items[obj]
        wp = self.waypoints(ls, item, sr)
        while True:
            r = self._attempt(ls, item, wp, t0, budget_s)
            if isinstance(r, PlanResult):
                return r
            wp = _without_line(wp, r, "collision")

    def _attempt(self, ls: Any, item: G.Item, wp: Waypoints, t0: float, budget_s: float) -> PlanResult | str:
        """One MTC task for these waypoints: its PlanResult, or the side ("pick"/"place") whose line short move had no
        solution (the caller retries with that side's JI fallback).
        """
        from moveit.task_constructor import core, stages

        if time.monotonic() - t0 > budget_s:
            return PlanResult("timeout", detail="budget")

        task = core.Task("ptw_pick_place", False)
        task.setRobotModel(self.model)
        jip = core.JointInterpolationPlanner()
        jip.max_step = JI_MAX_STEP
        chomp = core.PipelinePlanner(self.ros.node, "chomp", "")

        start = stages.FixedState("start")
        start.setState(self.start_scene(ls))
        task.add(start)
        names: list[str] = ["start"]

        def move_arm(name: str, q: list[float], planner: Any) -> Any:
            st = stages.MoveTo(name, planner)
            st.group = G.ARM_GROUP
            st.timeout = STAGE_TIMEOUT_S
            st.setGoal({j: float(v) for j, v in zip(G_ARM_JOINTS, q, strict=True)})
            return st

        def arm(name: str, q: list[float]) -> None:
            task.add(move_arm(name, q, jip))
            names.append(name)

        short: dict[str, str] = {}

        def line(name: str, qs: list[list[float]] | None, q_goal: list[float]) -> None:
            if qs is None:
                short[name] = "ji"
                arm(name, q_goal)
                return
            short[name] = "line"
            for j, q in enumerate(qs, 1):
                arm(f"{name}{LINE_SEP}{j}", q)

        def arm_multi(name: str, q: list[float]) -> None:
            # "MultiPlanner = JointInterpolation, then CHOMP", built as a Fallbacks container of two MoveTo stages:
            # MTC's MultiPlanner segfaults in task.plan() when every planner fails (Jazzy binary), the Fallbacks form
            # tries the same planners in the same order and simply fails.
            fb = core.Fallbacks(name)
            fb.insert(move_arm(name + ":ji", q, jip))
            fb.insert(move_arm(name + ":chomp", q, chomp))
            task.add(fb)
            names.append(name)

        def hand(name: str, f: float) -> None:
            st = stages.MoveTo(name, jip)
            st.group = "hand"
            st.timeout = STAGE_TIMEOUT_S
            st.setGoal({G.FINGER_JOINTS[0]: float(f)})
            task.add(st)
            names.append(name)

        def modify(name: str, *ops: tuple[str, tuple[Any, ...]]) -> None:
            st = stages.ModifyPlanningScene(name)
            for method, op_args in ops:  # configure before task.add: the task takes ownership of the stage
                getattr(st, method)(*op_args)
            task.add(st)
            names.append("-" + name)

        hand_links, oid = list(G.HAND_LINKS), item.id
        t_obj_grasp = self._hand_link0(wp.q_grasp, wp.hold) @ wp.t_hand_obj
        hand("preshape", wp.preshape)
        arm_multi("pregrasp", wp.q_pregrasp)
        modify("allow_hand_object", ("allowCollisions", (hand_links, [oid], True)))
        line("approach", None if wp.line_pick is None else [*reversed(wp.line_pick[:-1]), wp.q_grasp], wp.q_grasp)
        hand("close", wp.hold)
        modify("held_shape", ("addObject", (self._held_object_msg(item, t_obj_grasp),)))
        modify(
            "attach",
            ("attachObject", (oid, G.HAND_LINK)),
            ("allowCollisions", ([oid], wp.pick_supports, True)),
        )
        line("lift", wp.line_pick, wp.q_pregrasp)
        modify("lifted", ("allowCollisions", ([oid], wp.pick_supports, False)))
        arm_multi("transfer", wp.q_preplace)
        modify("allow_place_supports", ("allowCollisions", ([oid], wp.place_supports, True)))
        line("place", None if wp.line_place is None else [*reversed(wp.line_place[:-1]), wp.q_place], wp.q_place)
        hand("open", wp.preshape)
        modify("detach", ("detachObject", (oid, G.HAND_LINK)))
        line("retreat", wp.line_place, wp.q_preplace)
        modify("release", ("allowCollisions", (hand_links, [oid], False)))
        arm_multi("home", self.chk.home)

        remaining = budget_s - (time.monotonic() - t0)
        if remaining <= 0:
            return PlanResult("timeout", detail="budget")
        fired = threading.Event()

        def _preempt() -> None:
            fired.set()
            task.preempt()

        timer = threading.Timer(remaining, _preempt)
        timer.daemon = True
        timer.start()
        try:
            ok = bool(task.plan(1))
        finally:
            timer.cancel()
        if fired.is_set() or time.monotonic() - t0 > budget_s:
            return PlanResult("timeout", detail="budget")
        if not ok or len(task.solutions) == 0:
            at = _first_unsolved(task, names).split(LINE_SEP)[0]
            side = SHORT_SIDE.get(at)
            if side is not None and short[at] == "line":
                return side
            fb = _fallback_note(wp)
            return PlanResult("fail", detail=f"mtc: no solution at {at}" + (f"; {fb}" if fb else ""))

        msg = task.solutions[0].toMsg()
        subs = list(msg.sub_trajectory)
        if len(subs) != len(names):
            return PlanResult("fail", detail=f"mtc: {len(subs)} sub-trajectories for {len(names)} stages")
        segments = []
        for name, s in zip(names, subs, strict=True):
            jt = s.trajectory.joint_trajectory
            pts = [list(p.positions) for p in jt.points]
            times = [p.time_from_start.sec + 1e-9 * p.time_from_start.nanosec for p in jt.points]
            base = name.split(LINE_SEP)[0]
            if base in short:
                planner = short[base]
            else:
                planner = "chomp" if name in MULTI_SEGMENTS and "JointInterpolation" not in s.info.comment else "ji"
            if base != name and segments and segments[-1]["name"] == base:
                prev = segments[-1]  # next waypoint of a line move: append, skipping the repeated start point
                t_off = prev["times"][-1] if prev["times"] else 0.0
                prev["points"] += pts[1:]
                prev["times"] += [t_off + t for t in times[1:]]
                continue
            segments.append(
                {"name": base, "planner": planner, "joint_names": list(jt.joint_names), "points": pts, "times": times}
            )
        by_name = {s["name"]: s for s in segments}
        for seg in MULTI_SEGMENTS:
            s = by_name[seg]
            if s["points"] and list(s["joint_names"][:7]) != list(G_ARM_JOINTS):
                return PlanResult("fail", detail=f"{seg}: unexpected joints {s['joint_names']}")
            sc, f = self._check_scene(ls, item, wp, seg)
            if not self.dense_ok(sc, f, s["points"]):
                return PlanResult("fail", detail=f"{seg}: dense re-check collision")

        t_obj = G.base_in_user(self.cfg.verifier) @ self._hand_link0(wp.q_place, wp.hold) @ wp.t_hand_obj
        final = {
            "x": float(t_obj[0, 3]),
            "y": float(t_obj[1, 3]),
            "z": float(t_obj[2, 3]),
            "yaw": _yaw_deg(t_obj[:3, :3]),
        }
        used = {s["name"]: s["planner"] for s in segments if s["name"] in MULTI_SEGMENTS} | short
        fallback = _fallback_note(wp)
        return PlanResult(
            "pass",
            trajectory_id=trajectory_id(segments),
            final_pose=final,
            segments=segments,
            planners=used,
            detail=fallback or None,
        )


G_ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
SHORT_SIDE = {"approach": "pick", "lift": "pick", "place": "place", "retreat": "place"}


def _fallback_note(wp: Waypoints) -> str:
    """ "line_fallback: pick=joint_step,place=collision" for the sides on the JI fallback, else ""."""
    if not wp.line_fail:
        return ""
    return "line_fallback: " + ",".join(f"{side}={why}" for side, why in sorted(wp.line_fail.items()))


def _without_line(wp: Waypoints, side: str, why: str) -> Waypoints:
    """wp with `side`'s line replaced by the JI fallback: its endpoints become the pre-grasp / pre-place."""
    assert side not in wp.line_fail
    fail = {**wp.line_fail, side: why}
    if side == "pick":
        return replace(wp, line_pick=None, q_pregrasp=wp.q_pregrasp_v5, line_fail=fail)
    return replace(wp, line_place=None, q_preplace=wp.q_preplace_v5, line_fail=fail)


def _first_unsolved(task: Any, names: list[str]) -> str:
    """The first stage (in chain order) with no solution: where forward propagation stopped."""
    for n in names:
        key = n.lstrip("-")
        try:
            if len(task[key].solutions) == 0:
                return key
        except Exception:  # noqa: BLE001 - diagnostics only
            return key
    return "?"


def _steps(a: np.ndarray, b: np.ndarray) -> int:
    return max(1, int(math.ceil(float(np.max(np.abs(b - a))) / DENSE_STEP)))
