"""Config loading and the verifier version hash."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_verifier_config() -> dict[str, Any]:
    return load_yaml(CONFIGS / "verifier.yaml")


def load_objects_config() -> dict[str, Any]:
    return load_yaml(CONFIGS / "objects.yaml")


def load_reward_config() -> dict[str, Any]:
    return load_yaml(CONFIGS / "reward.yaml")


def verifier_version(worker_commit: str = "nocommit") -> str:
    """Hash of the verifier and object configs, used to key verdict caches."""
    h = hashlib.sha256()
    for name in ("verifier.yaml", "objects.yaml"):
        h.update((CONFIGS / name).read_bytes())
    h.update(worker_commit.encode())
    return h.hexdigest()[:12]
