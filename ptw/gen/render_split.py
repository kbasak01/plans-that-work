"""Render the images of a label-only generation run or of a merged run directory.

python -m ptw.gen.render_split DIR [--workers N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

from ptw.gen import run
from ptw.gen.scenes import default_catalog

RENDER_JSON = "render.json"


def image_ok(path: Path, size: int = 512) -> bool:
    """A readable, fully decodable JPEG of size x size."""
    try:
        with Image.open(path) as im:
            ok = im.format == "JPEG" and im.size == (size, size)
            im.load()
        return ok
    except (OSError, SyntaxError, ValueError):
        return False


def _render_job(arg: tuple[dict[str, Any], str]) -> str:
    rec, out = arg
    run.render_task(rec, default_catalog(), Path(out))
    return rec["task_id"]


def render_dir(
    out: Path, tasks: list[dict[str, Any]] | None = None, workers: int = 1, mode: str = "split"
) -> dict[str, Any]:
    """Render the missing / invalid images of `tasks` (default: out/tasks.jsonl) and write out/render.json."""
    from ptw.render import render as R

    t0 = time.perf_counter()
    out = Path(out)
    if tasks is None:
        lines = (out / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
        tasks = [json.loads(line) for line in lines if line.strip()]
    todo: list[dict[str, Any]] = []
    for t in tasks:
        want = run.target_paths(t["task_id"])
        if t.get("image_paths") != want:
            raise ValueError(f"task {t['task_id']}: image_paths {t.get('image_paths')} are not the target paths {want}")
        if not all(image_ok(out / p) for p in want.values()):
            todo.append(t)
    if todo and not R.egl_available():
        raise RuntimeError("headless EGL rendering is unavailable (ptw/render/gl_env.py)")
    if workers <= 1 or len(todo) <= 1:
        for t in todo:
            _render_job((t, str(out)))
    else:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(min(workers, len(todo))) as pool:
            for _ in pool.imap_unordered(_render_job, [(t, str(out)) for t in todo], chunksize=4):
                pass
    bad = [t["task_id"] for t in todo if not all(image_ok(out / p) for p in t["image_paths"].values())]
    if bad:
        raise RuntimeError(f"{len(bad)} tasks still lack valid images after rendering (first: {bad[:5]})")
    info: dict[str, Any] = {
        "mode": mode,
        "tasks": len(tasks),
        "rendered": len(todo),
        "skipped": len(tasks) - len(todo),
        "render_version": R.RENDER_VERSION,
        "render_config": R.render_config(),
        "renderer": {"pyrender_version": R.pyrender.__version__, "env": dict(R.GL_ENV_IN_EFFECT)},
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    if todo or R.egl_available():
        info["renderer"].update(R.gl_info())
    run._write(out / RENDER_JSON, json.dumps(info, indent=2) + "\n")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ptw.gen.render_split", description="render a label-only run")
    ap.add_argument("dir", help="run or merged directory with tasks.jsonl")
    ap.add_argument("--workers", type=int, default=1, help="render processes (images do not depend on it)")
    a = ap.parse_args(argv)
    out = Path(a.dir)
    if not (out / "tasks.jsonl").is_file():
        print(f"error: {out / 'tasks.jsonl'} not found", file=sys.stderr)
        return 2
    try:
        info = render_dir(out, None, a.workers)
    except (RuntimeError, ValueError) as e:
        print(f"error: render_split: {e}", file=sys.stderr)
        return 2
    print(
        f"render_split: {info['tasks']} tasks, {info['rendered']} rendered, {info['skipped']} skipped, "
        f"{info['wall_time_s']} s -> {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
