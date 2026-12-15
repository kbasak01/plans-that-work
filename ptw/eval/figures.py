"""Figures from the aggregated metrics. matplotlib is imported inside write_figures only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ptw.eval import taxonomy as tx
from ptw.eval.aggregate import ROLES

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
ROLE_COLOR = {r: SERIES[i] for i, r in enumerate(ROLES)}
CAUSE_COLOR = {c: SERIES[i] for i, c in enumerate(tx.CAUSES)}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
STRATA = ("d0", "d1", "d2", "d1_d2")


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update({
        "svg.hashsalt": "ptw", "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9, "axes.titleweight": "bold",
        "legend.frameon": False,
    })  # fmt: skip
    return plt


def _save(plt, fig, stem: Path) -> list[Path]:
    out = []
    for ext, meta in ((".svg", {"Date": None}), (".pdf", {"CreationDate": None, "ModDate": None})):
        p = stem.with_suffix(ext)
        fig.savefig(p, metadata=meta, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out


def _caveat(fig, result: dict[str, Any]) -> None:
    """The not-for-report stamp travels with the figure: a red line above the title."""
    if result["provisional"]:
        fig.text(0.0, 1.0, "PROVISIONAL: " + "; ".join(result["provisional_reasons"]), color="#b00020",
                 fontsize=6.5, ha="left", va="bottom")  # fmt: skip


def _ok_rows(result: dict[str, Any], split: str) -> list[tuple[str, dict[str, Any]]]:
    rr = result["rows"].get(split, {})
    return [(r, rr[r]) for r in ROLES if rr.get(r, {}).get("status") == "ok"]


def fig_difficulty(plt, result: dict[str, Any], stem: Path) -> list[Path]:
    split = result["inputs"]["primary_split"]
    rows = _ok_rows(result, split)
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    k = max(len(rows), 1)
    width = 0.7
    for j, (role, b) in enumerate(rows):
        xs, ys, lo, hi = [], [], [], []
        for i, s in enumerate(STRATA):
            v = b["by_difficulty"].get(s)
            if not v or v["n"] == 0:
                continue
            xs.append(i - width / 2 + width * (j + 0.5) / k)
            ys.append(v["S_confirmed"])
            lo.append(v["S_confirmed"] - v["ci95"]["lo"])
            hi.append(v["ci95"]["hi"] - v["S_confirmed"])
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=4.5, color=ROLE_COLOR[role], ecolor=ROLE_COLOR[role],
                    elinewidth=1.5, capsize=0, label=role, mec="white", mew=0.8)  # fmt: skip
    ax.set_xticks(range(len(STRATA)), ["d0", "d1", "d2", "d1–d2 pooled"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("S_confirmed")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(f"S_confirmed by difficulty, {split} split (95% scene-clustered CI)", loc="left")
    if len(rows) >= 2:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    if not rows:
        ax.text(0.5, 0.5, "no scored rows", ha="center", va="center", color=TEXT2, transform=ax.transAxes)
    _caveat(fig, result)
    return _save(plt, fig, stem)


def fig_taxonomy(plt, result: dict[str, Any], stem: Path) -> list[Path]:
    split = result["inputs"]["primary_split"]
    rows = _ok_rows(result, split)
    fig, ax = plt.subplots(figsize=(5.6, 0.45 * max(len(rows), 1) + 1.4))
    for y, (_role, b) in enumerate(rows):
        t = b["taxonomy"]["feasible"]
        left = 0.0
        for c in tx.CAUSES:
            share = t["primary_share"][c] or 0.0
            if share > 0:
                ax.barh(y, share, left=left, height=0.62, color=CAUSE_COLOR[c], edgecolor="white", linewidth=1.0,
                        label=c if y == 0 else None)  # fmt: skip
            left += share
        ax.text(1.01, y, f"n={t['n_failed']}", va="center", ha="left", color=TEXT2, fontsize=7)
    # every cause gets a legend entry even if absent in the first row
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAUSE_COLOR[c]) for c in tx.CAUSES]
    ax.legend(handles, list(tx.CAUSES), loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=6.5)
    ax.set_yticks(range(len(rows)), [r for r, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of failed rollouts on feasible tasks (primary cause)")
    ax.set_title(f"Primary failure causes, {split} split", loc="left")
    _caveat(fig, result)
    return _save(plt, fig, stem)


def fig_forest(plt, result: dict[str, Any], stem: Path) -> list[Path]:
    comps = [c for c in result["comparisons"] if c["status"] == "ok" and c["b"] is not None]
    fig, ax = plt.subplots(figsize=(5.6, 0.24 * max(len(comps), 1) + 1.0))
    color = SERIES[0]
    for y, c in enumerate(comps):
        primary = c["priority"] == "primary"
        ax.plot([c["lo"], c["hi"]], [y, y], color=color, lw=1.6, solid_capstyle="round")
        ax.plot([c["diff"]], [y], "o", ms=5, color=color, mfc=color if primary else "white", mew=1.4)
    labels = [f"{c['id']} · {c['split']} · {c['stratum']}  ({c['a']} − {c['b']})" for c in comps]
    ax.set_yticks(range(len(comps)), labels, fontsize=6.5)
    for lab, c in zip(ax.get_yticklabels(), comps, strict=True):
        if c["priority"] == "primary":
            lab.set_fontweight("bold")
    ax.invert_yaxis()
    ax.axvline(0, color=TEXT2, lw=0.8, zorder=0)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("paired difference a − b (95% scene-clustered CI, unadjusted)")
    ax.set_title("Paired comparisons", loc="left")
    if not comps:
        ax.text(0.5, 0.5, "no comparison available yet", ha="center", va="center", color=TEXT2,
                transform=ax.transAxes)  # fmt: skip
    _caveat(fig, result)
    return _save(plt, fig, stem)


def write_figures(result: dict[str, Any], out_dir: Path | str) -> list[Path]:
    """Write the three figures (.svg and .pdf each); raises ImportError if matplotlib is missing."""
    plt = _setup()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    paths += fig_difficulty(plt, result, out_dir / "s_confirmed_by_difficulty")
    paths += fig_taxonomy(plt, result, out_dir / "taxonomy_feasible")
    paths += fig_forest(plt, result, out_dir / "forest_comparisons")
    return paths
