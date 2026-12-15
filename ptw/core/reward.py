"""GRPO reward and group advantages with masking of unresolved samples."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RolloutSummary:
    task_feasible: bool  # certified feasible (True) or certified impossible (False)
    parse_ok: bool
    refused: bool = False
    success: bool = False  # every action passed and the goal holds after the whole plan
    phi0: float = 0.0
    phi_exec: float = 0.0
    unresolved: bool = False  # some executed action came back unresolved


def reward_for_rollout(r: RolloutSummary, cfg: dict[str, Any]) -> float | None:
    if not r.parse_ok:
        return float(cfg["unparseable"])
    if not r.task_feasible:
        return float(cfg["correct_refusal"]) if r.refused else float(cfg["plan_on_impossible"])
    if r.refused:
        return -float(cfg["beta"])
    if r.unresolved:
        return None
    if r.success:
        return float(cfg["success"])
    alpha = 0.0 if cfg.get("binary_ablation") else float(cfg["alpha"])
    return alpha * max(0.0, r.phi_exec - r.phi0)


def group_advantages(rewards: list[float | None], scale: bool = True, eps: float = 1e-4) -> list[float] | None:
    """Advantages for one prompt's group; masked (None) samples get 0 and do not enter the statistics."""
    resolved = [x for x in rewards if x is not None]
    if len(resolved) < 2:
        return None
    mean = sum(resolved) / len(resolved)
    var = sum((x - mean) ** 2 for x in resolved) / (len(resolved) - 1)  # unbiased, as torch.std
    std = math.sqrt(var)
    if std < 1e-12:
        return None
    denom = (std + eps) if scale else 1.0
    return [0.0 if x is None else (x - mean) / denom for x in rewards]
