"""Types shared by the verifier, the backends, the reward and the evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from ptw.core.candidates import Grasp
from ptw.core.scene import Pose, Scene

__all__ = [
    "ActionResult",
    "BackendError",
    "BackendTimeout",
    "FeasibilityBackend",
    "Grasp",
    "Outcome",
    "ProtocolError",
    "Rollout",
    "WorkerDied",
    "UNCACHED_CODES",
]

UNCACHED_CODES = frozenset({"backend_timeout", "backend_crash"})


class BackendError(RuntimeError):
    """Base of the transport/backend errors raised by socket backends (ptw.backends.moveit_client)."""


class BackendTimeout(BackendError):
    """No reply within the socket timeout. verify_action turns it into an uncached UNRESOLVED `backend_timeout`."""


class ProtocolError(BackendError):
    """The backend answered {"ok": false, "error": ...}."""


class WorkerDied(BackendError):
    """EOF, reset or refused connection: the worker process is gone."""


class Outcome(StrEnum):
    PASS = "pass"
    CERTIFIED_FAIL = "certified_fail"
    UNRESOLVED = "unresolved"


def _pose_dict(p: Pose | None) -> dict[str, float] | None:
    return None if p is None else {"x": p.x, "y": p.y, "z": p.z, "yaw": p.yaw}


def _grasp_dict(g: Grasp | None) -> dict[str, Any] | None:
    return None if g is None else {"name": g.name, "kind": g.kind, "yaw": g.yaw}


@dataclass
class ActionResult:
    """Verdict on one action."""

    index: int
    action: dict[str, Any]
    outcome: Outcome
    reason: str
    grasp: Grasp | None = None
    placement: Pose | None = None
    support: str | None = None
    pairs_tried: int = 0
    time_s: float = 0.0
    reason_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Action-result JSON."""
        return {
            "index": self.index,
            "action": self.action,
            "outcome": self.outcome.value,
            "reason": self.reason,
            "reason_code": self.reason_code,
            "grasp": _grasp_dict(self.grasp),
            "placement": _pose_dict(self.placement),
            "support": self.support,
            "pairs_tried": self.pairs_tried,
            "time_s": self.time_s,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ActionResult:
        g, p = d.get("grasp"), d.get("placement")
        return cls(
            index=int(d["index"]),
            action=d["action"],
            outcome=Outcome(d["outcome"]),
            reason=d["reason"],
            grasp=None if g is None else Grasp(g["name"], g["kind"], float(g["yaw"])),
            placement=None if p is None else Pose(float(p["x"]), float(p["y"]), float(p["z"]), float(p["yaw"])),
            support=d.get("support"),
            pairs_tried=int(d.get("pairs_tried", 0)),
            time_s=float(d.get("time_s", 0.0)),
            reason_code=d.get("reason_code", ""),
        )


@dataclass
class Rollout:
    task_id: str
    verifier_version: str
    parse_ok: bool
    refused: bool = False
    refusal_reason: str | None = None
    actions: list[ActionResult] = field(default_factory=list)
    executed_prefix: int = 0
    goal_met: bool = False
    phi0: float = 0.0
    phi_exec: float = 0.0
    s_exec: Scene | None = None
    parse_error: str | None = None

    @property
    def unresolved(self) -> bool:
        return any(a.outcome is Outcome.UNRESOLVED for a in self.actions)

    @property
    def success(self) -> bool:
        return (
            self.parse_ok
            and not self.refused
            and self.goal_met
            and all(a.outcome is Outcome.PASS for a in self.actions)
        )

    def to_dict(self) -> dict[str, Any]:
        """Rollout JSON."""
        return {
            "task_id": self.task_id,
            "verifier_version": self.verifier_version,
            "parse_ok": self.parse_ok,
            "parse_error": self.parse_error,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "actions": [a.to_dict() for a in self.actions],
            "executed_prefix": self.executed_prefix,
            "goal_met": self.goal_met,
            "phi0": self.phi0,
            "phi_exec": self.phi_exec,
            "s_exec": None if self.s_exec is None else self.s_exec.to_dict(),
            "unresolved": self.unresolved,
        }


class FeasibilityBackend(Protocol):
    """Implemented by ptw.backends.stub.StubBackend (dev only) and ptw.backends.moveit_client.MoveItBackend."""

    def load_scene(self, scene: Scene) -> str: ...

    def static_check(
        self, signature: str, obj: str, grasp: Grasp, placement: Pose, support: str | None = None
    ) -> tuple[bool, str]:
        """IK + collision at grasp and at placement, no motion planning."""
        ...

    def plan(
        self,
        signature: str,
        obj: str,
        grasp: Grasp,
        placement: Pose,
        seed: int,
        budget_s: float,
        support: str | None = None,
    ) -> str:
        """Full MTC pick-and-place home→home."""
        ...

    def version(self) -> str: ...
