#!/usr/bin/env python3
"""Rewrite the image paths of an exported split to a local copy of the dataset, for the API runner.

python scripts/stage_split.py test --root $G/data --local LOCAL_DATA --out DIR    # -> DIR/test.local.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def rewrite(line: str, root: str, local: Path) -> str:
    rec = json.loads(line)
    new = {}
    for view, p in (rec.get("image_paths") or {}).items():
        if not str(p).startswith(root + "/"):
            raise ValueError(f"{rec.get('task_id')}: image path {p!r} is not under {root}")
        path = local / str(p)[len(root) + 1 :]
        if not path.exists():
            raise FileNotFoundError(f"{rec.get('task_id')}: image missing: {path}")
        new[view] = str(path)
    rec["image_paths"] = new
    return json.dumps(rec, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("split")
    ap.add_argument("--root", required=True, help="the dataset path recorded in image_paths (export --path-root)")
    ap.add_argument("--local", type=Path, required=True, help="local copy of the dataset directory")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    local, out_dir = a.local.resolve(), a.out.resolve()
    if out_dir == local or local in out_dir.parents:
        print(f"--out {out_dir} must not be inside {local}", file=sys.stderr)
        return 2
    src = local / f"{a.split}.jsonl"
    if not src.exists():
        print(f"{src} not found", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{a.split}.local.jsonl"
    n = 0
    with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        for line in f:
            if line.strip():
                g.write(rewrite(line, a.root.rstrip("/"), local) + "\n")
                n += 1
    print(f"{n} tasks -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
