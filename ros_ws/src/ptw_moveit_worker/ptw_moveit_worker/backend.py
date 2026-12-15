"""MoveIt side of the worker: robot model, IK, planning scenes and the static check."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from geometry_msgs.msg import Pose as PoseMsg
from moveit.core import World
from moveit.core.collision_detection import CollisionRequest, CollisionResult
from moveit.core.planning_scene import PlanningScene
from moveit.core.robot_model import RobotModel
from moveit.core.robot_state import RobotState
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from shape_msgs.msg import SolidPrimitive

from ptw_moveit_worker import geometry as G
from ptw_moveit_worker.memo import IKMemo

URDF = G.URDF_PATH
SRDF = G.SRDF_PATH
ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))

IK_DAMPING = 0.05
IK_MAX_ITERS = 200
IK_POS_TOL = 1e-3
IK_ROT_TOL = 0.01
IK_MAX_POS_STEP = 0.10  # task-space step clamp per iteration (m)
IK_MAX_ROT_STEP = 0.50  # (rad)
SCENE_LRU = 32
LINE_STEP = 0.01
LINE_CHECK_STEP = 0.01  # rad: on-line check of each joint-interpolated segment (= the MTC JI max_step)
LINE_POS_TOL = 1.5e-3  # m: TCP lateral distance from the line (IK_POS_TOL + 0.5 mm)
LINE_ROT_TOL = 0.015  # rad: TCP rotation from the line's orientation (IK_ROT_TOL + 0.005)
LINE_MAX_DEPTH = 4  # bisections per 1 cm segment (down to 0.625 mm)
LINE_MAX_JOINT_STEP = 0.2  # rad: consecutive 1 cm waypoints differing more on any joint (near-singular / fast
# null-space motion) -> the line fails
SELF = "self"


def new_scene(model: RobotModel) -> PlanningScene:
    """A PlanningScene with its *own* collision world."""
    return PlanningScene(model, World())


def arm_limits(model: RobotModel) -> tuple[np.ndarray, np.ndarray]:
    """panda_arm position bounds as MoveIt's robot model has them."""
    jmg = model.get_joint_model_group(G.ARM_GROUP)
    names = list(jmg.active_joint_model_names)
    assert names == list(ARM_JOINTS), names
    b = [jb[0] for jb in jmg.active_joint_model_bounds]
    return np.array([x.min_position for x in b]), np.array([x.max_position for x in b])


def _pose_msg(t: np.ndarray) -> PoseMsg:
    p = PoseMsg()
    p.position.x, p.position.y, p.position.z = (float(v) for v in t[:3, 3])
    w, x, y, z = G.matrix_to_quat(t[:3, :3])
    p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z = w, x, y, z
    return p


def collision_object(oid: str, frame: str, t: np.ndarray, prims: tuple[G.Prim, ...]) -> CollisionObject:
    co = CollisionObject()
    co.id = oid
    co.header.frame_id = frame
    co.pose = _pose_msg(t)
    for pr in prims:
        sp = SolidPrimitive()
        sp.type = SolidPrimitive.BOX if pr.kind == "box" else SolidPrimitive.CYLINDER
        sp.dimensions = [float(d) for d in pr.dims]
        co.primitives.append(sp)
        co.primitive_poses.append(_pose_msg(G.translation(*pr.offset) @ G.rotz(pr.yaw)))
    co.operation = CollisionObject.ADD
    return co


# --------------------------------------------------------------------------------------------------- IK


@dataclass
class IKTrace:
    q: np.ndarray
    pos_err: float
    rot_err: float
    converged: bool
    self_collision: bool = False
    iters: int = 0


REACH_MARGIN = 0.01  # m; > the 4.0 mm a converged DLS solution may move the wrist circle (see ReachBound)
_REACH_PROBES = (  # deterministic arm configurations on which the rigid-geometry constants are measured and checked
    (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785),
    (0.0, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0),
    (1.2, -1.5, 2.0, -2.9, -2.5, 3.5, -2.8),
    (-2.5, 1.7, -1.0, -0.5, 2.8, 0.2, 2.0),
    (0.7, 0.3, -2.8, -1.6, 1.1, 2.4, -0.4),
)


class ReachBound:
    """Exact necessary condition for a TCP pose (panda_link0) to have a converged IK solution."""

    def __init__(self, model: RobotModel, lo: np.ndarray, hi: np.ndarray):
        st = RobotState(model)
        st.set_to_default_values()
        vals: dict[str, list[float]] = {"sx": [], "sy": [], "sz": [], "l1": [], "l2": [], "r": [], "h": [], "perp": []}
        for q in _REACH_PROBES:
            st.set_joint_group_positions(G.ARM_GROUP, np.clip(np.array(q), lo, hi))
            st.update()
            p = {n: np.array(st.get_global_link_transform(f"panda_link{n}"))[:3, 3] for n in (2, 4, 6, 7)}
            t_tcp = np.array(st.get_global_link_transform(G.HAND_LINK)) @ G.translation(0.0, 0.0, G.TCP_OFFSET)
            z = t_tcp[:3, 2]
            for k, v in zip(("sx", "sy", "sz"), p[2], strict=True):
                vals[k].append(float(v))
            vals["l1"].append(float(np.linalg.norm(p[4] - p[2])))
            vals["l2"].append(float(np.linalg.norm(p[6] - p[4])))
            vals["r"].append(float(np.linalg.norm(p[6] - p[7])))
            vals["perp"].append(float(abs((p[6] - p[7]) @ z)))
            h = float((t_tcp[:3, 3] - p[7]) @ z)
            vals["h"].append(h)
            vals["perp"].append(float(np.linalg.norm(t_tcp[:3, 3] - p[7] - h * z)))
        for k, v in vals.items():
            if max(v) - min(v) > 1e-9 and k != "perp":
                raise RuntimeError(f"ReachBound: {k} depends on the configuration ({min(v)}..{max(v)})")
        if max(vals["perp"]) > 1e-9:
            raise RuntimeError("ReachBound: O6 is not in the plane normal to the TCP axis, or the TCP is off link7's z")
        self.shoulder = np.array([vals["sx"][0], vals["sy"][0], vals["sz"][0]])
        self.l1, self.l2, self.r, self.h = vals["l1"][0], vals["l2"][0], vals["r"][0], vals["h"][0]
        expected = (0.0, 0.0, 0.333, math.hypot(0.316, 0.0825), math.hypot(0.0825, 0.384), 0.088, 0.107 + G.TCP_OFFSET)
        got = (*self.shoulder, self.l1, self.l2, self.r, self.h)
        if max(abs(a - b) for a, b in zip(got, expected, strict=True)) > 1e-6:
            raise RuntimeError(f"ReachBound: robot model geometry {got} differs from the documented {expected}")
        self.limit = self.l1 + self.l2 + REACH_MARGIN
        self.rejected = 0

    def wrist_distance(self, target: np.ndarray) -> float:
        """Smallest distance from the shoulder to the circle O6 must lie on for this TCP pose."""
        z = target[:3, 2]
        d = self.shoulder - (target[:3, 3] - self.h * z)
        a = float(d @ z)
        radial = float(np.linalg.norm(d - a * z))
        return math.hypot(a, radial - self.r)

    def may_reach(self, target: np.ndarray) -> bool:
        if self.wrist_distance(target) > self.limit:
            self.rejected += 1
            return False
        return True


class IKSolver:
    """Damped-least-squares IK on panda_arm for the TCP (panda_hand + 0.1034 z)."""

    def __init__(self, model: RobotModel, lo: np.ndarray, hi: np.ndarray):
        self.model, self.lo, self.hi = model, lo, hi
        self.reach = ReachBound(model, lo, hi)
        self.state = RobotState(model)
        self.state.set_to_default_values()
        self.state.set_joint_group_positions("hand", np.array([G.FINGER_OPEN]))  # fingers open for self-collision
        self.state.update()
        self.self_scene = new_scene(model)
        self._ref = np.array([0.0, 0.0, G.TCP_OFFSET])
        self._req = CollisionRequest()

    def tcp(self, q: np.ndarray) -> np.ndarray:
        self.state.set_joint_group_positions(G.ARM_GROUP, q)
        self.state.update()
        t = np.array(self.state.get_global_link_transform(G.HAND_LINK))
        return t @ G.translation(0.0, 0.0, G.TCP_OFFSET)

    def trace(self, target: np.ndarray, seed: np.ndarray) -> IKTrace:
        q = np.clip(np.array(seed, dtype=float), self.lo, self.hi)
        pt, rt = target[:3, 3], target[:3, :3]
        lam2 = IK_DAMPING * IK_DAMPING
        ep_n = er_n = math.inf
        for it in range(IK_MAX_ITERS + 1):
            t = self.tcp(q)
            ep = pt - t[:3, 3]
            er = G.rotvec(rt @ t[:3, :3].T)
            ep_n, er_n = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if ep_n < IK_POS_TOL and er_n < IK_ROT_TOL:
                res = CollisionResult()
                self.self_scene.check_self_collision(self._req, res, self.state)
                return IKTrace(q, ep_n, er_n, True, bool(res.collision), it)
            if it == IK_MAX_ITERS:
                break
            if ep_n > IK_MAX_POS_STEP:
                ep = ep * (IK_MAX_POS_STEP / ep_n)
            if er_n > IK_MAX_ROT_STEP:
                er = er * (IK_MAX_ROT_STEP / er_n)
            e = np.concatenate([ep, er])
            j = np.array(self.state.get_jacobian(G.ARM_GROUP, G.HAND_LINK, self._ref, False))
            dq = j.T @ np.linalg.solve(j @ j.T + lam2 * np.eye(6), e)
            q = np.clip(q + dq, self.lo, self.hi)
        return IKTrace(q, ep_n, er_n, False, False, IK_MAX_ITERS)

    def solve(self, target: np.ndarray, seed: np.ndarray) -> list[float] | None:
        if not self.reach.may_reach(target):  # no configuration reaches it: DLS could only fail (ReachBound)
            return None
        tr = self.trace(target, seed)
        if not tr.converged or tr.self_collision:
            return None
        return [float(v) for v in tr.q]


# --------------------------------------------------------------------------------------------------- scenes


class LoadedScene:
    """Parsed scene + lazily built single-body planning scenes (plain, and with hand/fingers allowed to touch)."""

    def __init__(self, parsed: G.ParsedScene, model: RobotModel, cfg: G.Configs):
        self.parsed, self.model, self.cfg = parsed, model, cfg
        self._scenes: dict[tuple[str, bool], PlanningScene] = {}
        self.pick_stage: dict[tuple[str, str, int, int], PickStage] = {}  # see StaticChecker._pick_stage
        self.msgs = {b.body_id: self._msg(b) for b in parsed.bodies}

    def _msg(self, b: G.Body) -> CollisionObject:
        """The checked shape: the body shrunk by the contact tolerance."""
        prims = G.shrink_prims(b.prims, G.contact_tolerance(self.cfg))
        return collision_object(b.body_id, G.PLANNING_FRAME, G.user_to_link0(b.t_user, self.cfg.verifier), prims)

    def single(self, body_id: str, hand_allowed: bool = False) -> PlanningScene:
        key = (body_id, hand_allowed)
        sc = self._scenes.get(key)
        if sc is None:
            sc = new_scene(self.model)
            sc.apply_collision_object(self.msgs[body_id])
            if hand_allowed:
                acm = sc.allowed_collision_matrix  # a reference into this throwaway single-body scene
                for link in G.HAND_LINKS:
                    acm.set_entry(body_id, link, True)
            self._scenes[key] = sc
        return sc


# --------------------------------------------------------------------------------------------------- results


@dataclass
class StaticResult:
    ok: bool
    reason: str = ""
    roll: int = 0  # hand roll of the chain this result comes from (side grasps: 0 x-down, 1 x-up)
    pick_seed: int | None = None  # seed index whose solution is used (winner, or the reported colliding one)
    place_seed: int | None = None
    q_grasp: list[float] | None = None
    q_pregrasp: list[float] | None = None
    q_place: list[float] | None = None
    q_preplace: list[float] | None = None  # pre-place of the place seed (IK seeded from q_place)
    fingers_hold: float = G.FINGER_OPEN
    supports: list[str] = field(default_factory=list)
    t_grasp_tcp: np.ndarray | None = None  # quantised targets (panda_link0)
    t_place_tcp: np.ndarray | None = None
    t_obj_tcp: np.ndarray | None = None
    attached: AttachedCollisionObject | None = None
    pick_key: G.PoseKey | None = None  # quantised grasp TCP pose (memo key of the pick IK and its line)
    place_key: G.PoseKey | None = None  # quantised place TCP pose (memo key of the place / pre-place IK)

    def response(self) -> dict[str, Any]:
        return {"ok": True} if self.ok else {"ok": False, "reason": self.reason}


@dataclass(frozen=True)
class PickStage:
    """The pick half of one chain: a pure function of (loaded scene, object, grasp, roll), cached per LoadedScene."""

    gkey: G.PoseKey
    pick_seed: int | None
    q_grasp: list[float] | None
    q_pregrasp: list[float] | None
    reason: str  # "" (pick ok), "no_ik_pick" or "grasp_collision:<id>"


class StaticChecker:
    def __init__(self, cfg: G.Configs, memo: IKMemo, model: RobotModel | None = None):
        """``model``: the worker passes the robot model its rclcpp node loaded (same URDF/SRDF plus the joint_limits.yaml
        velocity/acceleration limits the planners need); standalone tools build it from the files.
        """
        self.cfg = cfg
        self.memo = memo
        self.model = model if model is not None else RobotModel(URDF, SRDF)
        self.lo, self.hi = arm_limits(self.model)
        self.ik = IKSolver(self.model, self.lo, self.hi)
        self.home = [float(v) for v in cfg.verifier["robot"]["home"]]
        self.pos_quantum = float(cfg.verifier["seeding"]["ik_pose_quantum"])
        self.n_seeds = int(cfg.verifier["seeding"]["ik_seeds"])
        assert self.n_seeds == len(G.SEED_TABLE), "seeding.ik_seeds must equal the SEED_TABLE length"
        self.on_vertical = float(cfg.verifier["thresholds"]["on_vertical"])
        self.scenes: OrderedDict[str, LoadedScene] = OrderedDict()
        self.base_scene = new_scene(self.model)  # robot only: self-collision checks
        self._req = CollisionRequest()
        self._state = RobotState(self.model)
        self._state.set_to_default_values()

    # ------------------------------------------------------------------ scenes

    def load_scene(self, scene: Any) -> str:
        parsed = G.parse_scene(scene, self.cfg)
        sig = parsed.signature
        if sig in self.scenes:
            self.scenes.move_to_end(sig)
        else:
            self.scenes[sig] = LoadedScene(parsed, self.model, self.cfg)
            while len(self.scenes) > SCENE_LRU:
                self.scenes.popitem(last=False)
        return sig

    def get_scene(self, sig: str) -> LoadedScene:
        ls = self.scenes.get(sig)
        if ls is None:
            raise G.SceneError(f"unknown_signature {sig!r} (load_scene first)")
        self.scenes.move_to_end(sig)
        return ls

    # ------------------------------------------------------------------ IK (memoised)

    def _seeds(self, target: np.ndarray) -> list[np.ndarray]:
        return G.seed_schedule(self.home, target[:3, 3], self.lo, self.hi, self.n_seeds)

    def pick_solution(self, key: G.PoseKey, i: int) -> list[list[float]] | None:
        """Seed i's [q_grasp, q_pregrasp] (pre-grasp seeded from that grasp solution), or None."""
        mkey = f"pick|{G.pose_key_str(key)}|{i}"
        hit = self.memo.get(mkey)
        if hit is not None:
            return hit or None
        tg = G.dequantise_pose(key, self.pos_quantum)
        if not self.ik.reach.may_reach(tg):  # = what every seed's DLS gives (ReachBound); skips the seed schedule
            return None
        qg = self.ik.solve(tg, self._seeds(tg)[i])
        qp = self.ik.solve(G.pregrasp_from_tcp(tg), np.array(qg)) if qg is not None else None
        val = [qg, qp] if qg is not None and qp is not None else None
        self.memo.put(mkey, val if val is not None else False)
        return val

    def place_solution(self, key: G.PoseKey, i: int) -> list[float] | None:
        mkey = f"place|{G.pose_key_str(key)}|{i}"
        hit = self.memo.get(mkey)
        if hit is not None:
            return hit or None
        tg = G.dequantise_pose(key, self.pos_quantum)
        if not self.ik.reach.may_reach(tg):  # = what every seed's DLS gives (ReachBound); skips the seed schedule
            return None
        q = self.ik.solve(tg, self._seeds(tg)[i])
        self.memo.put(mkey, q if q is not None else False)
        return q

    def preplace_solution(self, key: G.PoseKey, i: int, q_place: list[float]) -> list[float] | None:
        """Pre-place for place seed i: the place TCP backed off PREGRASP_DISTANCE along the approach, DLS IK seeded from
        that seed's place solution.
        """
        mkey = f"preplace|{G.pose_key_str(key)}|{i}"
        hit = self.memo.get(mkey)
        if hit is not None:
            return hit or None
        tp = G.pregrasp_from_tcp(G.dequantise_pose(key, self.pos_quantum))
        q = self.ik.solve(tp, np.array(q_place))
        self.memo.put(mkey, q if q is not None else False)
        return q

    def line_waypoints(self, tag: str, key: G.PoseKey, i: int, q_end: list[float]) -> list[list[float]] | str:
        """Joint waypoints of a short move on the straight TCP line: from the TCP of q_end (seed i's grasp / place
        solution) back PREGRASP_DISTANCE along the TCP z axis.
        """
        mkey = f"{tag}|{G.pose_key_str(key)}|{i}"
        hit = self.memo.get(mkey)
        if hit is not None:
            return hit
        out = self._line_chain(np.array(q_end))
        self.memo.put(mkey, out)  # waypoints, or the failure string
        return out

    def _line_chain(self, q_end: np.ndarray) -> list[list[float]] | str:
        t_end = self.ik.tcp(q_end)
        p_end, z_end, r_end = t_end[:3, 3].copy(), t_end[:3, 2].copy(), t_end[:3, :3].copy()

        def on_line(q: np.ndarray) -> bool:
            t = self.ik.tcp(q)
            v = t[:3, 3] - p_end
            lateral = float(np.linalg.norm(v - float(np.dot(v, z_end)) * z_end))
            rot = float(np.linalg.norm(G.rotvec(t[:3, :3] @ r_end.T)))
            return lateral <= LINE_POS_TOL and rot <= LINE_ROT_TOL

        def segment_ok(qa: np.ndarray, qb: np.ndarray) -> bool:
            n = max(1, int(math.ceil(float(np.max(np.abs(qb - qa))) / LINE_CHECK_STEP)))
            return all(on_line(qa + (qb - qa) * (k / n)) for k in range(1, n))

        def solve_at(s: float, seed: np.ndarray) -> np.ndarray | None:
            q = self.ik.solve(t_end @ G.translation(0.0, 0.0, -s), seed)
            return None if q is None else np.array(q)

        def refine(qa: np.ndarray, sa: float, qb: np.ndarray, sb: float, depth: int) -> list[np.ndarray] | str:
            """Waypoints after qa up to and including qb, bisected until every segment stays on the line."""
            if segment_ok(qa, qb):
                return [qb]
            if depth >= LINE_MAX_DEPTH:
                return "off_line"
            sm = 0.5 * (sa + sb)
            qm = solve_at(sm, qa)
            if qm is None:
                return "no_ik"
            left = refine(qa, sa, qm, sm, depth + 1)
            if isinstance(left, str):
                return left
            right = refine(qm, sm, qb, sb, depth + 1)
            return right if isinstance(right, str) else left + right

        d = G.PREGRASP_DISTANCE
        n = max(1, int(math.ceil(d / LINE_STEP - 1e-9)))
        coarse: list[tuple[float, np.ndarray]] = [(0.0, q_end)]
        for j in range(1, n + 1):
            qj = solve_at(j * d / n, coarse[-1][1])
            if qj is None:
                return "no_ik"
            coarse.append((j * d / n, qj))
        for (_, qa), (_, qb) in zip(coarse[:-1], coarse[1:], strict=True):
            if float(np.max(np.abs(qb - qa))) > LINE_MAX_JOINT_STEP:
                return "joint_step"  # near-singular / fast null-space motion: never joint-interpolated across
        chain: list[np.ndarray] = []
        for (sa, qa), (sb, qb) in zip(coarse[:-1], coarse[1:], strict=True):
            seg = refine(qa, sa, qb, sb, 0)
            if isinstance(seg, str):
                return seg
            chain += seg
        return [[float(v) for v in q] for q in chain]

    # ------------------------------------------------------------------ collision

    def robot_state(self, q: list[float], fingers: float) -> RobotState:
        st = self._state
        st.set_joint_group_positions(G.ARM_GROUP, np.array(q))
        st.set_joint_group_positions("hand", np.array([fingers]))
        st.update()
        return st

    def _hit(self, scene: PlanningScene, state: RobotState, self_only: bool = False) -> bool:
        res = CollisionResult()
        if self_only:
            scene.check_self_collision(self._req, res, state)
        else:
            scene.check_collision(self._req, res, state)
        return bool(res.collision)

    def grasp_contact(self, ls: LoadedScene, target: str, q: list[float], fingers: float) -> str | None:
        """SELF if the robot self-collides (an invalid IK solution), else the first ranked colliding body, else None."""
        st = self.robot_state(q, fingers)
        if self._hit(self.base_scene, st, self_only=True):
            return SELF
        for b in ls.parsed.bodies:
            if self._hit(ls.single(b.body_id, hand_allowed=b.report_id == target), st):
                return b.report_id
        return None

    def attached_object(self, item: G.Item, t_obj_tcp: np.ndarray) -> AttachedCollisionObject:
        t_hand_obj = G.invert(G.hand_from_tcp(t_obj_tcp))
        aco = AttachedCollisionObject()
        aco.link_name = G.HAND_LINK
        aco.object = collision_object(item.id, G.HAND_LINK, t_hand_obj, G.shape_prims(item.shape))
        aco.touch_links = list(G.HAND_LINKS)
        return aco

    def place_contact(
        self, ls: LoadedScene, target: str, aco: AttachedCollisionObject, supports: set[str], q: list[float], f: float
    ) -> str | None:
        """SELF if the robot self-collides or the held object hits the arm (an invalid IK solution), else the first ranked
        colliding body, else None.
        """
        robot = self.robot_state(q, f)
        if self._hit(self.base_scene, robot, self_only=True):
            return SELF
        scratch = new_scene(self.model)  # fresh per check: the attached state never leaks between checks
        scratch.process_attached_collision_object(aco)
        held = scratch.current_state
        held.set_joint_group_positions(G.ARM_GROUP, np.array(q))
        held.set_joint_group_positions("hand", np.array([f]))
        held.update()
        if self._hit(scratch, held, self_only=True):
            return SELF
        for b in ls.parsed.bodies:
            if b.report_id == target:
                continue  # it is in the hand now
            st = robot if b.body_id in supports else held
            if self._hit(ls.single(b.body_id), st):
                return b.report_id
        return None

    # ------------------------------------------------------------------ static_check

    def static_check(self, sig: str, obj: Any, grasp: Any, placement: Any, support: Any = None) -> StaticResult:
        """``support``: the placement's declared support id; honoured when given, inferred from the placement height only
        when None.
        """
        ls = self.get_scene(sig)
        if not isinstance(obj, str) or obj not in ls.parsed.items:
            raise G.SceneError(f"unknown object {obj!r}")
        item = ls.parsed.items[obj]
        if not item.movable:
            raise G.SceneError(f"{obj} is a fixture and cannot be picked")
        if not isinstance(grasp, dict):
            raise G.SceneError("grasp must be an object with a 'name'")
        kind, k = G.parse_grasp(grasp.get("name"), item.category, self.cfg.verifier)
        if not isinstance(placement, dict):
            raise G.SceneError("placement must be an object")
        px, py, pz = (G._num(placement, a, "placement") for a in ("x", "y", "z"))
        pyaw = G._num(placement, "yaw", "placement") if placement.get("yaw") is not None else 0.0

        if support is None:
            rests = G.rests_on_surface(ls.parsed, item, px, py, pz, self.cfg)
            supports = G.placement_supports(ls.parsed, obj, px, py, pz, self.on_vertical)
        else:
            sup = G.check_support_id(ls.parsed, item, support)
            rests = G.rests_on_declared(ls.parsed, item, sup, px, py, pz, self.cfg)
            supports = G.declared_support_bodies(ls.parsed, sup)
        if not G.footprint_in_table(item, px, py, pyaw, self.cfg.verifier):
            return StaticResult(ok=False, reason="out_of_bounds")
        if not rests:
            if support is not None:
                raise G.SceneError(
                    f"support_mismatch: {obj} at ({px:.4f}, {py:.4f}, z {pz:.4f}) does not rest on declared support"
                    f" {support!r}"
                )
            return StaticResult(ok=False, reason="out_of_bounds")

        results: list[StaticResult] = []
        for roll in G.grasp_rolls(kind):
            r = self._chain(ls, item, kind, k, roll, (px, py, pz, pyaw), supports)
            if r.ok:
                return r
            results.append(r)
        return results[G.furthest_failure([r.reason for r in results])]

    def _pick_stage(
        self, ls: LoadedScene, item: G.Item, kind: str, k: int, roll: int, t_obj_tcp: np.ndarray, hold: float
    ) -> PickStage:
        """Pick IK over the seeds, then grasp collision (grasp and pre-grasp states): the first valid collision-free seed
        wins; if every valid seed collides, the first one's contact is the reason.
        """
        ckey = (item.id, kind, k, roll)
        hit_ps = ls.pick_stage.get(ckey)
        if hit_ps is not None:
            return hit_ps
        obj = item.id
        gkey = G.quantise_pose(G.user_to_link0(item.t_user @ t_obj_tcp, self.cfg.verifier), self.pos_quantum)
        first: tuple[int, str] | None = None
        seed: int | None = None
        q_grasp = q_pregrasp = None
        for i in range(self.n_seeds):
            sol = self.pick_solution(gkey, i)
            if sol is None:
                continue
            qg, qp = sol
            hit = self.grasp_contact(ls, obj, qg, hold)
            if hit is None:
                hit = self.grasp_contact(ls, obj, qp, G.FINGER_OPEN)
            if hit == SELF:
                continue  # not a valid IK solution
            if hit is None:
                seed, q_grasp, q_pregrasp = i, qg, qp
                break
            if first is None:
                first = (i, hit)
                seed, q_grasp, q_pregrasp = i, qg, qp
        if q_grasp is None:
            reason = "no_ik_pick"
        elif first is not None and seed == first[0]:
            reason = f"grasp_collision:{first[1]}"
        else:
            reason = ""
        ps = PickStage(gkey, seed, q_grasp, q_pregrasp, reason)
        ls.pick_stage[ckey] = ps
        return ps

    def _chain(
        self,
        ls: LoadedScene,
        item: G.Item,
        kind: str,
        k: int,
        roll: int,
        placement: tuple[float, float, float, float],
        supports: set[str],
    ) -> StaticResult:
        obj = item.id
        px, py, pz, pyaw = placement
        t_obj_tcp = G.grasp_tcp_in_object(kind, k, item.shape, roll)
        hold = G.finger_opening(kind, k, item.shape)
        res = StaticResult(ok=False, roll=roll, fingers_hold=hold, t_obj_tcp=t_obj_tcp)

        # pick (cached: it does not depend on the placement)
        ps = self._pick_stage(ls, item, kind, k, roll, t_obj_tcp, hold)
        res.pick_key = ps.gkey
        res.t_grasp_tcp = G.dequantise_pose(ps.gkey, self.pos_quantum)
        res.pick_seed = ps.pick_seed
        res.q_grasp = None if ps.q_grasp is None else list(ps.q_grasp)
        res.q_pregrasp = None if ps.q_pregrasp is None else list(ps.q_pregrasp)
        if ps.reason:
            res.reason = ps.reason
            return res

        # place
        t_place_obj = G.pose_matrix(px, py, pz, pyaw)
        pkey = G.quantise_pose(G.user_to_link0(t_place_obj @ t_obj_tcp, self.cfg.verifier), self.pos_quantum)
        res.t_place_tcp = G.dequantise_pose(pkey, self.pos_quantum)
        res.place_key = pkey
        res.supports = sorted(supports)
        aco: AttachedCollisionObject | None = None  # built at the first valid place solution (pure; only used there)
        first: tuple[int, str] | None = None
        # An unreachable target (ReachBound) makes every place_solution None: skip the seed loop -> no_ik_place.
        seeds = range(self.n_seeds) if self.ik.reach.may_reach(res.t_place_tcp) else range(0)
        for i in seeds:
            q = self.place_solution(pkey, i)
            if q is None:
                continue
            qpp = self.preplace_solution(pkey, i, q)
            if qpp is None:
                continue
            if aco is None:
                aco = res.attached = self.attached_object(item, t_obj_tcp)
            hit = self.place_contact(ls, obj, aco, supports, q, hold)
            if hit == SELF:
                continue
            if hit is None:
                res.place_seed, res.q_place, res.q_preplace, res.ok = i, q, qpp, True
                return res
            if first is None:
                first = (i, hit)
                res.place_seed, res.q_place, res.q_preplace = i, q, qpp
        res.reason = f"place_collision:{first[1]}" if first is not None else "no_ik_place"
        return res


def package_dir() -> Path:
    return Path(__file__).resolve().parent.parent
