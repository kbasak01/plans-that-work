#!/usr/bin/env python3
"""Aggregate scored rows into results/metrics.json, tables (.md, .csv) and figures (.svg, .pdf).

    python scripts/eval/make_tables.py --rows configs/eval/rows.yaml --out results/metrics.json \
        --tables results/tables --figures results/figures

Needs every row's rollouts.jsonl. Nothing is written if a check fails (exit 2). Figures need matplotlib.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptw.eval import aggregate as ag  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, required=True, help="row config YAML (configs/eval/rows.yaml)")
    ap.add_argument("--out", type=Path, required=True, help="metrics JSON to write")
    ap.add_argument("--tables", type=Path, required=True, help="directory for the .md and .csv tables")
    ap.add_argument("--figures", type=Path, required=True, help="directory for the .svg and .pdf figures")
    ap.add_argument(
        "--allow-unknown-cpu-class",
        action="store_true",
        help="accept rows without host_*.txt; marks the output provisional",
    )
    ap.add_argument("--n-boot", type=int, default=ag.N_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        res = ag.run(a.rows, n_boot=a.n_boot, seed=a.seed, allow_unknown_cpu_class=a.allow_unknown_cpu_class)
    except ag.AggregateRefusal as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    tmp.write_text(ag.dumps(res))
    tmp.replace(a.out)
    tables = ag.write_tables(res, a.tables)
    try:
        from ptw.eval import figures

        figs = figures.write_figures(res, a.figures)
    except ImportError as e:
        figs = []
        print(f"WARNING: figures SKIPPED, matplotlib unavailable ({e})", file=sys.stderr)
    n_ok = sum(c["status"] == "ok" for c in res["comparisons"])
    n_pend = sum(c["status"] == "pending" for c in res["comparisons"])
    print(
        f"[e9] {a.out}; {len(tables)} table files in {a.tables}; {len(figs)} figure files in {a.figures}; "
        f"comparisons ok {n_ok}, pending {n_pend}" + ("  [PROVISIONAL]" if res["provisional"] else "")
    )
    for c in res["comparisons"]:
        if c["status"] == "ok" and c["stratum"] == "overall":
            print(f"  {c['id']} {c['split']}: {c['a']} - {c['b']} = {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
