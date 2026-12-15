"""Assemble the static web demo (frontend, gallery data, Panda model) into one folder.

    python3 -m ptw.webdemo.site --out _site

All paths are relative, so the site works under any subpath.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent
REPO = WEB.parents[1]
STATIC = WEB / "static"
SITE_DATA = WEB / "site_data"
PANDA_FETCHED = REPO / "build" / "webdemo" / "panda"
PANDA_ROS = Path("/opt/ros/jazzy/share/moveit_resources_panda_description")
PANDA_MESHES = ("finger.dae", "hand.dae", *(f"link{i}.dae" for i in range(8)))
# a previous build holds only these top-level entries, so replacing it can never delete anything else
SITE_ENTRIES = {"index.html", "app.js", "replay.js", "editor.js", "ui.css", "vendor", "data", "assets"}
SKIP = shutil.ignore_patterns("*.py", "*.pyc", "__pycache__", "*.map", ".*")


class SiteError(RuntimeError):
    """The output folder or the Panda source is not what the site build expects."""


def panda_missing(panda: Path, need_license: bool = True) -> list[str]:
    need = ["urdf/panda.urdf", *(f"meshes/visual/{m}" for m in PANDA_MESHES)]
    if need_license:
        need.append("LICENSE")
    return [rel for rel in need if not (panda / rel).is_file()]


def default_panda() -> Path:
    """The fetched, pinned copy if complete; else the installed ROS package (local server only: it has no LICENSE)."""
    return PANDA_FETCHED if not panda_missing(PANDA_FETCHED) else PANDA_ROS


def check_out(out: Path) -> None:
    o = out.resolve()
    if o == REPO or o in REPO.parents or o == WEB or WEB in o.parents:
        raise SiteError(f"--out {out}: the repository, above it, or inside ptw/webdemo")
    if o.exists():
        entries = {p.name for p in o.iterdir()}
        if entries and not (entries <= SITE_ENTRIES and (o / "index.html").is_file()):
            raise SiteError(f"--out {out}: not empty and not a previous site build ({sorted(entries - SITE_ENTRIES)})")


def copy_site(out: Path, panda: Path, data: Path = SITE_DATA) -> None:
    """Write the static site to `out` (replacing a previous build there): frontend + data bundle + Panda files."""
    missing = panda_missing(panda)
    if missing:
        raise SiteError(f"Panda files missing in {panda}: {missing} (run scripts/webdemo/fetch_panda.sh)")
    if json.loads((data / "index.json").read_text()).get("version") != "w1-gallery-v1":
        raise SiteError(f"{data}: not a gallery bundle")
    check_out(out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(STATIC, out, ignore=SKIP)
    shutil.copytree(data, out / "data", ignore=SKIP)
    dst = out / "assets" / "panda"
    (dst / "urdf").mkdir(parents=True)
    (dst / "meshes" / "visual").mkdir(parents=True)
    shutil.copyfile(panda / "urdf" / "panda.urdf", dst / "urdf" / "panda.urdf")
    for m in PANDA_MESHES:
        shutil.copyfile(panda / "meshes" / "visual" / m, dst / "meshes" / "visual" / m)
    shutil.copyfile(panda / "LICENSE", dst / "LICENSE")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panda", type=Path, default=PANDA_FETCHED, help="fetch_panda.sh output (with LICENSE)")
    a = ap.parse_args(argv)
    try:
        copy_site(a.out, a.panda)
    except SiteError as e:
        print(f"[site] refused: {e}", file=sys.stderr)
        return 2
    n = sum(1 for p in a.out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in a.out.rglob("*") if p.is_file())
    print(f"[site] {n} files, {size / 1e6:.1f} MB -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
