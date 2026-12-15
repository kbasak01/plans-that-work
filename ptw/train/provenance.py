"""Detect models trained on development data from the provenance files that SFT and merge write."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROVENANCE_FILES = ("sft_provenance.json", "merge_provenance.json")
DEV_FLAGS = ("allow_dev", "dev_only")
# provenance blocks nested in a provenance file that are scanned for DEV_FLAGS too (recursively)
NESTED_BLOCKS = ("sft_provenance", "config", "grpo_provenance", "run_config", "base_merge_provenance")
MAX_DEPTH = 6


class DevModelError(RuntimeError):
    """A model directory whose provenance marks it as a development (dry-run) model."""


def dev_model_reasons(model: str | os.PathLike[str]) -> list[str]:
    """Why `model` is a dev-only model: each '<file>[.<block>]: <flag>=true' found in its provenance files. [] for a
    directory without provenance files, or for a hub id (not a local directory).
    """
    d = Path(model)
    if not d.is_dir():
        return []
    reasons = []
    for name in PROVENANCE_FILES:
        p = d / name
        if not p.is_file():
            continue
        try:
            prov = json.loads(p.read_text())
        except ValueError as e:
            reasons.append(f"{name}: unreadable ({e})")
            continue
        reasons += _scan(name, prov)
    return reasons


def _scan(where: str, block: Any, depth: int = 0) -> list[str]:
    """'<where>: <flag>=true' for each DEV_FLAG set in `block`, its NESTED_BLOCKS and its phase_dev_flags entries."""
    if not isinstance(block, dict) or depth > MAX_DEPTH:
        return []
    out = [f"{where}: {k}=true" for k in DEV_FLAGS if block.get(k) is True]
    for k in NESTED_BLOCKS:
        out += _scan(f"{where}.{k}", block.get(k), depth + 1)
    phases = block.get("phase_dev_flags")
    if isinstance(phases, dict):
        for k, v in phases.items():
            out += _scan(f"{where}.phase_dev_flags.{k}", v, depth + 1)
    return out


def check_not_dev_model(model: str | os.PathLike[str], what: str) -> None:
    """Raise DevModelError if `model`'s provenance says allow_dev / dev_only (a dry-run model)."""
    reasons = dev_model_reasons(model)
    if reasons:
        raise DevModelError(
            f"{what} {model} is a development (dry-run) model ({'; '.join(reasons)}); it cannot be used outside a dev "
            "run. Train it without --allow-dev on the real split, or pass allow_dev / --allow-dev for a dev run"
        )


__all__ = ["DevModelError", "check_not_dev_model", "dev_model_reasons"]
