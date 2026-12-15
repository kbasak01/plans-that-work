"""Scene-clustered (paired) bootstrap for success rates."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

import numpy as np


def _per_scene(scene_ids: Sequence[str], scores: Sequence[float]) -> tuple[list[str], np.ndarray, np.ndarray]:
    sums: OrderedDict[str, float] = OrderedDict()
    counts: OrderedDict[str, int] = OrderedDict()
    for s, v in zip(scene_ids, scores, strict=True):
        sums[s] = sums.get(s, 0.0) + float(v)
        counts[s] = counts.get(s, 0) + 1
    keys = list(sums)
    return keys, np.array([sums[k] for k in keys]), np.array([counts[k] for k in keys], dtype=float)


def cluster_bootstrap(
    scene_ids: Sequence[str], scores: Sequence[float], n_boot: int = 10_000, ci: float = 0.95, seed: int = 0
) -> dict[str, float]:
    """Mean of per-task scores with a percentile CI from resampling scenes (with all their tasks)."""
    _, sums, counts = _per_scene(scene_ids, scores)
    rng = np.random.default_rng(seed)
    n = len(sums)
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)
    stats = (w @ sums) / (w @ counts)
    lo, hi = np.quantile(stats, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {
        "mean": float(sums.sum() / counts.sum()),
        "lo": float(lo),
        "hi": float(hi),
        "n_tasks": int(counts.sum()),
        "n_scenes": n,
    }


def paired_cluster_bootstrap(
    scene_ids: Sequence[str],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Difference mean(a) - mean(b) on the same tasks, resampling the same scenes for both methods."""
    keys_a, sa, counts = _per_scene(scene_ids, scores_a)
    keys_b, sb, counts_b = _per_scene(scene_ids, scores_b)
    assert keys_a == keys_b and np.array_equal(counts, counts_b)
    rng = np.random.default_rng(seed)
    n = len(sa)
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)
    denom = w @ counts
    diffs = (w @ sa) / denom - (w @ sb) / denom
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    point = (sa.sum() - sb.sum()) / counts.sum()
    return {"diff": float(point), "lo": float(lo), "hi": float(hi), "p_le_0": float((diffs <= 0).mean()), "n_scenes": n}


def stratum_difference_bootstrap(
    scene_ids: Sequence[str],
    scores: Sequence[float],
    in_a: Sequence[bool],
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """mean(score | stratum A) - mean(score | stratum B) on one row's tasks (B = not A), with a percentile CI from
    resampling scenes with all their tasks, both strata from the same resample.
    """
    keys = list(OrderedDict.fromkeys(scene_ids))
    idx = {k: i for i, k in enumerate(keys)}
    s = np.zeros((len(keys), 2))
    c = np.zeros((len(keys), 2))
    for sid, v, a in zip(scene_ids, scores, in_a, strict=True):
        col = 0 if a else 1
        s[idx[sid], col] += float(v)
        c[idx[sid], col] += 1
    rng = np.random.default_rng(seed)
    n = len(keys)
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)
    with np.errstate(invalid="ignore", divide="ignore"):
        diffs = (w @ s[:, 0]) / (w @ c[:, 0]) - (w @ s[:, 1]) / (w @ c[:, 1])
    diffs = diffs[np.isfinite(diffs)]  # a resample with no task of one stratum has no difference
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    point = s[:, 0].sum() / c[:, 0].sum() - s[:, 1].sum() / c[:, 1].sum()
    return {"diff": float(point), "lo": float(lo), "hi": float(hi), "n_scenes": n, "n_boot_used": int(diffs.size),
            "n_a": int(c[:, 0].sum()), "n_b": int(c[:, 1].sum())}  # fmt: skip
