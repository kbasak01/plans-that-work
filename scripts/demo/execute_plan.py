#!/usr/bin/env python3
"""Replay a verified plan (export_traj.py output) on MoveIt mock hardware in RViz.

Runs under system Python with ROS 2 Jazzy; scripts/demo/run_demo.sh starts move_group and RViz first.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "ros_ws" / "src" / "ptw_moveit_worker"
sys.path.insert(0, str(PKG))
import numpy as np  # noqa: E402
from ptw_moveit_worker import geometry as G  # noqa: E402

ARM = [f"panda_joint{i}" for i in range(1, 8)]
ARM_ACTION = "/panda_arm_controller/follow_joint_trajectory"
HAND_ACTION = "/panda_hand_controller/gripper_cmd"
TEXT_TOPIC = "/ptw/demo_text"  # visualization_msgs/MarkerArray, one marker per word
TEXT_CHAR_W, TEXT_GAP_W, TEXT_LINE_H = 0.55, 0.35, 1.5  # x text height
RGBA = {
    "red": (0.86, 0.08, 0.08, 1.0),
    "green": (0.10, 0.65, 0.20, 1.0),
    "blue": (0.10, 0.30, 0.90, 1.0),
    "yellow": (0.95, 0.85, 0.10, 1.0),
    "orange": (0.95, 0.50, 0.10, 1.0),
    "purple": (0.55, 0.20, 0.75, 1.0),
    "white": (0.95, 0.95, 0.95, 1.0),
    "black": (0.10, 0.10, 0.10, 1.0),
}
TABLE_RGBA = (0.72, 0.60, 0.45, 1.0)


def scene_bodies(scene: dict[str, Any], cfg: G.Configs) -> dict[str, dict[str, Any]]:
    """body id -> {t_link0 (4x4), prims (shrunk), color}: the worker's planning-scene bodies of a Scene JSON."""
    parsed = G.parse_scene(scene, cfg)
    colors = {o["id"]: o.get("color") for o in scene.get("objects", []) + scene.get("fixtures", [])}
    tol = G.contact_tolerance(cfg)
    return {
        b.body_id: {
            "t_link0": G.user_to_link0(b.t_user, cfg.verifier),
            "prims": G.shrink_prims(b.prims, tol),
            "color": colors.get(b.report_id),
        }
        for b in parsed.bodies
    }


def yaw_deg(t: np.ndarray) -> float:
    return math.degrees(math.atan2(t[1, 0], t[0, 0]))


def pose_to_matrix(p: Any) -> np.ndarray:
    q = p.orientation
    w, x, y, z = q.w, q.x, q.y, q.z
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = (p.position.x, p.position.y, p.position.z)
    return t


def dest_text(d: dict[str, Any]) -> str:
    if d["type"] == "region":
        return f"to region {d['region']}"
    if d["type"] == "relative":
        return f"{d['relation']} {d['anchor']}"
    return f"{d['type']} {d['target']}"


class Replayer:
    def __init__(self, args: argparse.Namespace, traj: dict[str, Any]) -> None:
        import rclpy
        from control_msgs.action import FollowJointTrajectory, GripperCommand
        from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
        from rclpy.action import ActionClient
        from sensor_msgs.msg import JointState
        from visualization_msgs.msg import MarkerArray

        self.rclpy, self.args, self.traj = rclpy, args, traj
        self.cfg = G.load_configs(REPO / "configs")
        rclpy.init()
        self.node = rclpy.create_node("ptw_demo_replay")
        self.log = self.node.get_logger()
        self.apply_cli = self.node.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.get_cli = self.node.create_client(GetPlanningScene, "/get_planning_scene")
        self.arm = ActionClient(self.node, FollowJointTrajectory, ARM_ACTION)
        self.hand = ActionClient(self.node, GripperCommand, HAND_ACTION)
        self.text_pub = self.node.create_publisher(MarkerArray, TEXT_TOPIC, 10)
        self.joints: dict[str, float] = {}
        self.node.create_subscription(JointState, "/joint_states", self._on_js, 10)
        self.text = ""
        self._n_text = 0
        self._blink: tuple[list[str], tuple[float, ...], tuple[float, ...], bool] | None = None
        self.node.create_timer(0.5, self._republish_text)

    # --- plumbing ---------------------------------------------------------------------------------------------
    def _on_js(self, msg: Any) -> None:
        self.joints.update(zip(msg.name, msg.position, strict=False))

    def spin_for(self, seconds: float) -> None:
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            self.rclpy.spin_once(self.node, timeout_sec=min(0.05, max(0.0, t_end - time.monotonic())))

    def wait_future(self, fut: Any, timeout: float) -> Any:
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        return fut.result() if fut.done() else None

    def wait_ready(self) -> None:
        t_end = time.monotonic() + self.args.wait
        for what, ok in (
            ("/apply_planning_scene", lambda: self.apply_cli.wait_for_service(timeout_sec=1.0)),
            ("/get_planning_scene", lambda: self.get_cli.wait_for_service(timeout_sec=1.0)),
            (ARM_ACTION, lambda: self.arm.wait_for_server(timeout_sec=1.0)),
            (HAND_ACTION, lambda: self.hand.wait_for_server(timeout_sec=1.0)),
        ):
            while not ok():
                if time.monotonic() > t_end:
                    sys.exit(f"timed out after {self.args.wait:.0f} s waiting for {what}")
            self.log.info(f"ready: {what}")
        while not all(j in self.joints for j in ARM):
            self.spin_for(0.1)
            if time.monotonic() > t_end:
                sys.exit("no /joint_states for the arm")
        t_rviz = time.monotonic() + self.args.wait_rviz
        while self.node.count_subscribers(TEXT_TOPIC) == 0 and time.monotonic() < t_rviz:
            self.spin_for(0.2)
        if self.node.count_subscribers(TEXT_TOPIC) == 0:
            self.log.warn(f"no subscriber on {TEXT_TOPIC} after {self.args.wait_rviz:.0f} s (RViz not up?); going on")
        else:
            self.log.info(f"ready: RViz subscribed to {TEXT_TOPIC}")

    # --- text --------------------------------------------------------------------------------------------------
    def set_text(self, text: str) -> None:
        self.text = text
        self._republish_text()
        self.log.info(("text (not shown): " if self.args.no_text else "text: ") + text.replace("\n", " | "))

    def _republish_text(self) -> None:
        """The text as one TEXT_VIEW_FACING marker per word (MarkerArray), laid out in lines facing demo.rviz's camera.
        rviz2's text marker draws every space several characters wide and drops words of long multi-word strings, so
        words are placed one by one (approximate glyph width TEXT_CHAR_W x height).
        """
        from visualization_msgs.msg import Marker, MarkerArray

        if self.args.no_text:  # nothing is ever published on the text topic
            return
        h = float(self.args.text_size)
        anchor = G.user_to_link0(G.translation(*self.args.text_at), self.cfg.verifier)[:3, 3]
        yaw = float(self.args.text_view_yaw)
        right = np.array([-math.sin(yaw), math.cos(yaw), 0.0])  # image-right of an Orbit camera at this yaw
        stamp = self.node.get_clock().now().to_msg()
        arr = MarkerArray()
        n = 0
        for li, line in enumerate(self.text.split("\n")):
            words = line.split()
            widths = [max(1, len(w)) * TEXT_CHAR_W * h for w in words]
            gap = TEXT_GAP_W * h
            x = -(sum(widths) + gap * max(0, len(words) - 1)) / 2.0
            for w, wd in zip(words, widths, strict=True):
                pos = anchor + right * (x + wd / 2.0) - np.array([0.0, 0.0, li * TEXT_LINE_H * h])
                m = Marker()
                m.header.frame_id = G.PLANNING_FRAME
                m.header.stamp = stamp
                m.ns, m.id, m.type, m.action = "ptw_demo", n, Marker.TEXT_VIEW_FACING, Marker.ADD
                m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in pos)
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = m.scale.z = h
                m.color.r, m.color.g, m.color.b, m.color.a = (1.0, 1.0, 0.6, 1.0) if li == 0 else (1.0, 1.0, 1.0, 1.0)
                m.text = w
                arr.markers.append(m)
                n += 1
                x += wd + gap
        for k in range(n, self._n_text):  # words of a longer previous text
            m = Marker()
            m.header.frame_id = G.PLANNING_FRAME
            m.ns, m.id, m.action = "ptw_demo", k, Marker.DELETE
            arr.markers.append(m)
        self._n_text = n
        self.text_pub.publish(arr)

    # --- planning scene ----------------------------------------------------------------------------------------
    def apply(self, scene_msg: Any) -> bool:
        from moveit_msgs.srv import ApplyPlanningScene

        r = self.wait_future(self.apply_cli.call_async(ApplyPlanningScene.Request(scene=scene_msg)), 10.0)
        return bool(r and r.success)

    def get_scene(self) -> Any:
        from moveit_msgs.srv import GetPlanningScene

        req = GetPlanningScene.Request()
        c = req.components
        req.components.components = c.WORLD_OBJECT_NAMES | c.WORLD_OBJECT_GEOMETRY | c.ROBOT_STATE_ATTACHED_OBJECTS
        r = self.wait_future(self.get_cli.call_async(req), 10.0)
        return r.scene if r else None

    def load_initial_scene(self, scene: dict[str, Any]) -> None:
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, ObjectColor, PlanningScene

        sys.path.insert(0, str(PKG))
        from ptw_moveit_worker.backend import collision_object  # the worker's own CollisionObject builder

        ps = PlanningScene()
        ps.is_diff = True
        ps.robot_state.is_diff = True
        cur = self.get_scene()
        for aco in cur.robot_state.attached_collision_objects if cur else []:
            rm = AttachedCollisionObject()
            rm.object.id, rm.object.operation = aco.object.id, CollisionObject.REMOVE
            ps.robot_state.attached_collision_objects.append(rm)
        if ps.robot_state.attached_collision_objects:  # detach first, then remove everything from the world
            self.apply(ps)
            ps = PlanningScene()
            ps.is_diff = True
            cur = self.get_scene()
        for co in cur.world.collision_objects if cur else []:
            rm = CollisionObject()
            rm.id, rm.header.frame_id, rm.operation = co.id, co.header.frame_id, CollisionObject.REMOVE
            ps.world.collision_objects.append(rm)
        bodies = scene_bodies(scene, self.cfg)
        for bid, b in bodies.items():
            ps.world.collision_objects.append(collision_object(bid, G.PLANNING_FRAME, b["t_link0"], b["prims"]))
            oc = ObjectColor()
            oc.id = bid
            oc.color.r, oc.color.g, oc.color.b, oc.color.a = RGBA.get(b["color"] or "", TABLE_RGBA)
            ps.object_colors.append(oc)
        ok = self.apply(ps)
        self.log.info(f"/apply_planning_scene s_0: success={ok} ({len(bodies)} bodies: {', '.join(sorted(bodies))})")
        if not ok:
            sys.exit("could not load the scene into move_group")

    def highlight(self, oid: str, scene: dict[str, Any]) -> None:
        """Recolour every planning-scene body of scene object `oid` (a PlanningScene object_colors diff); with --highlight-
        blink the hold then alternates it with the object's own colour.
        """
        colors = {o["id"]: o.get("color") for o in scene.get("objects", []) + scene.get("fixtures", [])}
        bodies = [b for b in G.parse_scene(scene, self.cfg).bodies if oid in (b.report_id, b.body_id)]
        if not bodies:
            self.log.warn(f"--highlight {oid}: no such object in the scene; not highlighted")
            return
        own = RGBA.get(colors.get(bodies[0].report_id) or "", TABLE_RGBA)
        self._blink = ([b.body_id for b in bodies], tuple(float(v) for v in self.args.highlight_rgba), own, True)
        self._set_colors(self._blink[0], self._blink[1])
        self.log.info(f"highlight {oid} ({', '.join(b.body_id for b in bodies)}) rgba {self._blink[1]}")

    def _set_colors(self, ids: list[str], rgba: tuple[float, ...]) -> bool:
        from moveit_msgs.msg import ObjectColor, PlanningScene

        ps = PlanningScene()
        ps.is_diff = True
        ps.robot_state.is_diff = True
        for bid in ids:
            oc = ObjectColor()
            oc.id = bid
            oc.color.r, oc.color.g, oc.color.b, oc.color.a = rgba
            ps.object_colors.append(oc)
        ok = self.apply(ps)
        if not ok:
            self.log.warn(f"recolour {ids}: /apply_planning_scene failed")
        return ok

    def attach(self, oid: str, attach: bool) -> None:
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene

        self.spin_for(0.3)  # let move_group's state monitor see the last joint states first
        aco = AttachedCollisionObject()
        aco.link_name = G.HAND_LINK
        aco.object.id = oid
        aco.object.header.frame_id = G.HAND_LINK
        aco.object.operation = CollisionObject.ADD if attach else CollisionObject.REMOVE
        aco.touch_links = list(G.HAND_LINKS)
        ps = PlanningScene()
        ps.is_diff = True
        ps.robot_state.is_diff = True
        ps.robot_state.attached_collision_objects.append(aco)
        ok = self.apply(ps)
        self.log.info(f"{'attach' if attach else 'detach'} {oid}: success={ok}")

    # --- motion ------------------------------------------------------------------------------------------------
    def run_arm(self, names: list[str], points: list[list[float]], times: list[float], label: str) -> None:
        from builtin_interfaces.msg import Duration
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(names)
        last = 0.0
        for q, t in zip(points, times, strict=True):
            t = float(t) / self.args.speed
            if t <= last + 1e-6:  # the start point (t = 0, the current state) and repeated end points
                continue
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            pt.time_from_start = Duration(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)) % 1_000_000_000)
            goal.trajectory.points.append(pt)
            last = t
        if not goal.trajectory.points:
            return
        gh = self.wait_future(self.arm.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            sys.exit(f"{label}: arm goal rejected")
        res = self.wait_future(gh.get_result_async(), last + 30.0)
        code = res.result.error_code if res else None
        if code != 0:
            self.log.error(
                f"{label}: FollowJointTrajectory error_code={code} ({res.result.error_string if res else 'timeout'})"
            )
            sys.exit(5)

    def run_hand(self, value: float, label: str) -> None:
        from control_msgs.action import GripperCommand

        goal = GripperCommand.Goal()
        goal.command.position = float(value)
        goal.command.max_effort = 20.0
        gh = self.wait_future(self.hand.send_goal_async(goal), 10.0)
        if gh is None or not gh.accepted:
            sys.exit(f"{label}: gripper goal rejected")
        res = self.wait_future(gh.get_result_async(), 10.0)
        if res is None:
            self.log.warn(
                f"{label}: no GripperCommand result within 10 s; finger at {self.joints.get(G.FINGER_JOINTS[0])}"
            )
        else:
            r = res.result
            self.spin_for(0.2)  # the result's position can lag; report /joint_states too
            self.log.info(f"{label}: gripper -> {value:.3f} (reached {r.reached_goal}, stalled {r.stalled}; "
                          f"finger joint {self.joints.get(G.FINGER_JOINTS[0], math.nan):.4f})")  # fmt: skip

    def go_home(self) -> None:
        home = [float(v) for v in self.traj["home"]]
        cur = [self.joints[j] for j in ARM]
        dist = max(abs(a - b) for a, b in zip(home, cur, strict=True))
        t = max(2.0, dist / 0.5)  # <= 0.5 rad/s
        self.log.info(f"to home: max joint distance {dist:.3f} rad over {t:.1f} s")
        self.run_arm(ARM, [cur, home], [0.0, t * self.args.speed], "home")

    # --- drift -------------------------------------------------------------------------------------------------
    def drift(self, expected_scene: dict[str, Any]) -> dict[str, dict[str, float]]:
        exp = scene_bodies(expected_scene, self.cfg)
        cur = self.get_scene()
        got = {co.id: pose_to_matrix(co.pose) for co in (cur.world.collision_objects if cur else [])}
        attached = [a.object.id for a in (cur.robot_state.attached_collision_objects if cur else [])]
        out: dict[str, dict[str, float]] = {}
        for bid, b in exp.items():
            if bid not in got:
                out[bid] = {"missing": 1.0, "attached": float(bid in attached)}
                continue
            dp = float(np.linalg.norm(got[bid][:3, 3] - b["t_link0"][:3, 3]))
            dy = (yaw_deg(got[bid]) - yaw_deg(b["t_link0"]) + 180.0) % 360.0 - 180.0
            out[bid] = {"dpos_mm": dp * 1000.0, "dyaw_deg": dy}
        return out

    # --- the replay --------------------------------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        tr = self.traj
        n = len(tr["actions"])
        self.wait_ready()
        self.set_text(f"{tr['instruction']}\nloading the scene ({tr['plan_name']} plan, {n} actions)")
        self.load_initial_scene(tr["scenes"][0])
        self.spin_for(0.5)
        self.go_home()
        self.run_hand(G.FINGER_OPEN, "open")
        print("[replay] ready: scene loaded, arm at home, hand open", flush=True)
        log: dict[str, Any] = {"task_id": tr["task_id"], "plan_name": tr["plan_name"], "speed": self.args.speed,
                               "verifier_version": tr["verifier_version"], "initial_drift": self.drift(tr["scenes"][0]),
                               "actions": []}  # fmt: skip
        if scene_only(tr):
            why = "refused" if tr.get("refused") else f"output did not parse ({tr.get('parse_error')})"
            self.set_text(f"{tr['instruction']}\n{tr['plan_name']} plan: {why}; no motion")
            return log
        self.spin_for(self.args.pause)
        if self.args.preview:
            a0 = tr["actions"][0] if tr["actions"] else None
            first = f"move {a0['action']['object']} {dest_text(a0['action']['destination'])}" if a0 else "-"
            self.set_text(f"{tr['instruction']}\naction 1/{n}: {first}\nverifier: PASS (preview, no motion)")
            return log
        for a in tr["actions"]:
            i, act, v = a["index"], a["action"], a["verdict"]
            oid = act["object"]
            g = v["grasp"]["name"]
            pl = v["placement"]
            verdict = (
                f"verifier: {v['outcome'].upper()} ({g}, place at x {pl['x']:+.2f} y {pl['y']:.2f} on {v['support']})"
            )
            self.set_text(
                f"{tr['instruction']}\naction {i + 1}/{n}: move {oid} {dest_text(act['destination'])}\n{verdict}"
            )
            t0 = time.monotonic()
            for seg in a["segments"]:
                name = seg["name"]
                if name == "-attach":
                    self.attach(oid, True)
                elif name == "-detach":
                    self.attach(oid, False)
                elif not seg["points"] or name.startswith("-"):
                    continue
                elif list(seg["joint_names"][:7]) == ARM:
                    self.run_arm(seg["joint_names"], seg["points"], seg["times"], f"action {i} {name}")
                elif seg["joint_names"] and seg["joint_names"][0] == G.FINGER_JOINTS[0]:
                    self.run_hand(seg["points"][-1][0], f"action {i} {name}")
                else:
                    self.log.warn(f"action {i} {name}: unknown joints {seg['joint_names']}; skipped")
            self.spin_for(0.5)
            d = self.drift(tr["scenes"][i + 1])
            worst = max((x.get("dpos_mm", math.inf) for x in d.values()), default=0.0)
            self.log.info(f"action {i} done in {time.monotonic() - t0:.1f} s; drift vs verifier s_{i + 1}: "
                          f"{oid} {d[oid]}; worst object {worst:.2f} mm")  # fmt: skip
            log["actions"].append({"index": i, "action": act, "wall_s": round(time.monotonic() - t0, 2),
                                   "drift": d, "moved_object_drift": d.get(oid), "worst_dpos_mm": worst})  # fmt: skip
            self.spin_for(self.args.pause)
        log["final_worst_dpos_mm"] = max((x["worst_dpos_mm"] for x in log["actions"]), default=0.0)
        if "failed_at" in tr:
            if max(abs(self.joints[j] - float(h)) for j, h in zip(ARM, tr["home"], strict=True)) > 0.01:
                self.go_home()  # every exported action ends at home; this only guards an interrupted segment
            f = tr.get("failure") or {}
            self.set_text(f"{tr['instruction']}\nstopped before action {tr['failed_at'] + 1}: verifier "
                          f"{str(f.get('outcome', '?')).upper()} ({f.get('reason_code')})")  # fmt: skip
            log["failed_at"] = tr["failed_at"]
        else:
            goal = "goal met" if tr["rollout"]["goal_met"] else "goal NOT met"
            self.set_text(
                f"{tr['instruction']}\ndone: {n}/{n} actions verified PASS, {goal} (verifier {tr['verifier_version']})"
            )
        if self.args.highlight and ("failed_at" in tr or tr.get("goal_miss")):
            self.highlight(self.args.highlight, tr["scenes"][-1])
            log["highlight"] = self.args.highlight
        elif self.args.highlight:
            self.log.info(f"--highlight {self.args.highlight} ignored: the plan has no failure")
        return log

    def hold(self) -> None:
        print(f"[replay] hold: {self.args.hold:g} s", flush=True)
        t_end = time.monotonic() + (self.args.hold if self.args.hold >= 0 else math.inf)
        period = float(self.args.highlight_blink)
        try:
            while time.monotonic() < t_end:
                if self._blink and period > 0:
                    self.spin_for(min(period / 2.0, max(0.0, t_end - time.monotonic())))
                    ids, hl, own, on = self._blink
                    if time.monotonic() < t_end:
                        self._set_colors(ids, own if on else hl)
                        self._blink = (ids, hl, own, not on)
                else:
                    self.spin_for(0.5)
        except (KeyboardInterrupt, Exception):  # Ctrl-C, or rclpy's context shut down by the signal
            pass

    def close(self) -> None:
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def scene_only(traj: dict[str, Any]) -> bool:
    """A refused or unparsed plan (export_traj.py --allow-fail): the scene at home, no actions."""
    return bool(traj.get("refused") or traj.get("parse_error"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--traj", type=Path, default=REPO / "scripts" / "demo" / "data" / "witness_traj.json")
    p.add_argument("--speed", type=float, default=1.0, help="retime factor: 0.5 = half speed")
    p.add_argument("--pause", type=float, default=1.0, help="seconds at home between actions")
    p.add_argument("--wait", type=float, default=180.0, help="seconds to wait for move_group and the controllers")
    p.add_argument("--wait-rviz", type=float, default=60.0, help="seconds to wait for RViz to subscribe")
    p.add_argument("--hold", type=float, default=10.0, help="seconds to keep the final scene up (-1: until Ctrl-C)")
    p.add_argument(
        "--text-at",
        type=float,
        nargs=3,
        default=(-0.14, 1.04, 0.92),
        help="text position, user frame (above the robot in demo.rviz's view)",
    )
    p.add_argument("--text-size", type=float, default=0.05)
    p.add_argument(
        "--text-view-yaw", type=float, default=0.30, help="Orbit yaw of the camera the text faces (demo.rviz)"
    )
    p.add_argument("--preview", action="store_true", help="load the scene and text, go home, no actions (framing)")
    p.add_argument("--log", type=Path, default=None, help="default: <traj dir>/<plan>_exec_log.json")
    p.add_argument("--no-text", action="store_true", help="publish no text markers")
    p.add_argument("--highlight", default=None, metavar="OBJ", help="recolour OBJ after a failed or goal-missing plan")
    p.add_argument(
        "--highlight-rgba", type=float, nargs=4, default=(1.0, 0.0, 0.0, 1.0), help="highlight colour (default red)"
    )
    p.add_argument(
        "--highlight-blink",
        type=float,
        default=0.0,
        metavar="PERIOD",
        help="during the hold, alternate the highlight "
        "with the object's own colour every PERIOD/2 s (0: steady; useful when the scene has a red object)",
    )
    a = p.parse_args()
    if a.speed <= 0:
        p.error("--speed must be positive")
    traj = json.loads(a.traj.read_text())
    r = Replayer(a, traj)
    try:
        log = r.run()
        if a.preview or scene_only(traj):
            r.hold()
            return 0
        dst = a.log or a.traj.parent / f"{traj['plan_name']}_exec_log.json"
        dst.write_text(json.dumps(log, indent=1) + "\n")
        print(f"drift (mm) per action, moved object: "
              f"{[round(x['moved_object_drift'].get('dpos_mm', math.nan), 2) for x in log['actions']]}; worst object "
              f"over the run {log['final_worst_dpos_mm']:.2f} mm; log {dst}", flush=True)  # fmt: skip
        r.hold()
    finally:
        r.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
