"""Id marks in both views and the top-down overlay (regions, robot base, scale bar), drawn with PIL."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, MultiPoint, MultiPolygon, Polygon
from shapely.ops import polylabel, unary_union

from ptw.core.scene import Catalog, Item, Scene
from ptw.render.camera import SIZE, Camera, camera, project

ID_FONT_SIZE = 13
SMALL_FONT_SIZE = 12
PAD_X, PAD_Y = 3, 2
INK = (20, 20, 20)
PAPER = (255, 255, 255)
REGION_INK = (20, 60, 200)
DOT_RADIUS = 3
LABEL_GAP = 2
CROWD_RADIUS = 50
DISTS = (14, 24, 36, 50, 66, 84)
FAR_DISTS = (106, 130, 160, 200)
# image coordinates (v grows downward): NE, NW, SE, SW, E, W, N, S
DIRS = ((1, -1), (-1, -1), (1, 1), (-1, 1), (1, 0), (-1, 0), (0, -1), (0, 1))
COVER_WEIGHT = 2.0
DIST_WEIGHT = 0.25
SCALE_BAR_M = 0.10
SCALE_BAR_START = (0.36, -0.10)  # world (x, y) of the bar's left end, below the user edge
USER_ARROW_TIP_V = 444.0
USER_ARROW_TAIL_V = 488.0

Box = tuple[int, int, int, int]
_DEJAVU = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


@lru_cache(maxsize=4)
def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Pillow's bundled scalable default font (Pillow >= 10.1), else DejaVu Sans, else the bitmap default."""
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError, ImportError):
        if _DEJAVU.exists():
            return ImageFont.truetype(str(_DEJAVU), size)
        return ImageFont.load_default()


# --- geometry -------------------------------------------------------------------------------------------------------


def _above_union(scene: Scene, catalog: Catalog, item_id: str) -> Polygon | MultiPolygon | None:
    above = scene.above(item_id)
    if not above:
        return None
    return unary_union([catalog.footprint(scene[a]) for a in above])


def _largest(geom: Any) -> Polygon | None:
    polys = [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, Polygon) and not g.is_empty]
    if not polys:
        return None
    return sorted(polys, key=lambda p: (-round(p.area, 9), round(p.centroid.x, 6), round(p.centroid.y, 6)))[0]


def anchor_xyz(scene: Scene, catalog: Catalog, item: Item, view: str) -> tuple[float, float, float]:
    """The 3D point an item's id mark points at."""
    top = catalog.top_z(item)
    cover = _above_union(scene, catalog, item.id)
    if cover is None:
        return (item.pose.x, item.pose.y, top)
    fp = catalog.footprint(item)
    if view == "top":
        visible = _largest(fp.difference(cover))
        if visible is None or visible.area < 2e-5:
            return (item.pose.x, item.pose.y, top)
        p = polylabel(visible, tolerance=0.0005)
        return (float(p.x), float(p.y), top)
    # user view: front-most point of the footprint on the item's centre line, at mid-height
    x0, y0, x1, y1 = fp.bounds
    cut = fp.intersection(LineString([(item.pose.x, y0 - 1.0), (item.pose.x, y1 + 1.0)]))
    y_front = cut.bounds[1] if not cut.is_empty else y0
    return (item.pose.x, float(y_front), item.pose.z + catalog.height(item) / 2)


def object_mask(scene: Scene, catalog: Catalog, cam: Camera) -> np.ndarray:
    """Boolean SIZE x SIZE mask of where items appear: the hull of each footprint projected at its bottom and top."""
    im = Image.new("L", (SIZE, SIZE), 0)
    dr = ImageDraw.Draw(im)
    for it in scene.items():
        ring = np.asarray(catalog.footprint(it).exterior.coords)[:-1]
        z0, z1 = it.pose.z, catalog.top_z(it)
        pts3 = np.r_[np.c_[ring, np.full(len(ring), z0)], np.c_[ring, np.full(len(ring), z1)]]
        hull = MultiPoint([tuple(p) for p in project(pts3, cam)]).convex_hull
        dr.polygon([(float(x), float(y)) for x, y in np.asarray(hull.exterior.coords)], fill=1)
    return np.asarray(im, dtype=bool)


# --- boxes ----------------------------------------------------------------------------------------------------------


def _overlap(a: Box, b: Box, gap: int = 0) -> bool:
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])


def _overlap_area(a: Box, b: Box) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0]) + 1
    h = min(a[3], b[3]) - max(a[1], b[1]) + 1
    return max(w, 0) * max(h, 0)


def _union(*boxes: Box) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _inside(b: Box, margin: int = 1) -> bool:
    return b[0] >= margin and b[1] >= margin and b[2] <= SIZE - 1 - margin and b[3] <= SIZE - 1 - margin


def _segment_hits(p: np.ndarray, q: np.ndarray, b: Box) -> bool:
    n = int(np.ceil(np.hypot(*(q - p)))) + 1
    t = np.linspace(0.0, 1.0, max(n, 2))
    xs, ys = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
    return bool(np.any((xs >= b[0]) & (xs <= b[2]) & (ys >= b[1]) & (ys <= b[3])))


def _closest_on_box(p: np.ndarray, b: Box) -> np.ndarray:
    return np.array([min(max(p[0], b[0]), b[2]), min(max(p[1], b[1]), b[3])], dtype=float)


class _Coverage:
    def __init__(self, mask: np.ndarray) -> None:
        s = np.zeros((SIZE + 1, SIZE + 1), dtype=np.int64)
        s[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)
        self.s = s

    def frac(self, b: Box) -> float:
        x0, y0, x1, y1 = (min(max(v, 0), SIZE - 1) for v in b)
        s = self.s
        n = s[y1 + 1, x1 + 1] - s[y0, x1 + 1] - s[y1 + 1, x0] + s[y0, x0]
        return float(n) / float((x1 - x0 + 1) * (y1 - y0 + 1))


def _text_size(text: str, f: Any) -> tuple[int, int]:
    left, _, right, _ = f.getbbox(text)
    _, top, _, bottom = f.getbbox("Ag_|")
    return int(right - left), int(bottom - top)


def _box_at(attach: np.ndarray, d: tuple[int, int], w: int, h: int) -> Box:
    ax, ay = attach
    x0 = ax if d[0] > 0 else (ax - w + 1 if d[0] < 0 else ax - (w - 1) / 2)
    y0 = ay if d[1] > 0 else (ay - h + 1 if d[1] < 0 else ay - (h - 1) / 2)
    x0, y0 = int(round(x0)), int(round(y0))
    return (x0, y0, x0 + w - 1, y0 + h - 1)


# --- id labels ------------------------------------------------------------------------------------------------------


def place_labels(
    anchors: dict[str, np.ndarray], sizes: dict[str, tuple[int, int]], fixed: list[Box], cover: _Coverage
) -> dict[str, tuple[Box, dict[str, Any]]]:
    """Deterministic greedy placement."""
    ids = sorted(anchors)
    crowd = {i: sum(np.hypot(*(anchors[i] - anchors[j])) < CROWD_RADIUS for j in ids if j != i) for i in ids}
    order = sorted(ids, key=lambda i: (-crowd[i], i))
    placed: dict[str, tuple[Box, dict[str, Any]]] = {}
    dots = [anchors[i] for i in ids]

    def candidates(i: str, dists: tuple[int, ...]) -> list[tuple[int, int, Box]]:
        w, h = sizes[i]
        out = []
        for di, dist in enumerate(dists):
            for ki, d in enumerate(DIRS):
                u = np.array(d, dtype=float) / np.hypot(*d)
                out.append((di, ki, _box_at(anchors[i] + dist * u, d, w, h)))
        return out

    for i in order:
        boxes = [b for b, _ in placed.values()]
        chosen = None
        for pass_no, dists, strict in ((1, DISTS, True), (2, DISTS, False), (3, DISTS + FAR_DISTS, False)):
            best = None
            for di, ki, b in candidates(i, dists):
                if not _inside(b) or any(_overlap(b, o, LABEL_GAP) for o in boxes + fixed):
                    continue
                if strict:
                    if any(
                        b[0] - DOT_RADIUS <= p[0] <= b[2] + DOT_RADIUS
                        and b[1] - DOT_RADIUS <= p[1] <= b[3] + DOT_RADIUS
                        for p in dots
                    ):
                        continue
                    end = _closest_on_box(anchors[i], b)
                    if any(_segment_hits(anchors[i], end, o) for o in boxes):
                        continue
                cf = cover.frac(b)
                cost = COVER_WEIGHT * cf + DIST_WEIGHT * di + 0.01 * ki
                if best is None or cost < best[0] - 1e-12:
                    best = (
                        cost,
                        b,
                        {"pass": pass_no, "distance": dists[di], "direction": ki, "covered_frac": round(cf, 4)},
                    )
            if best is not None:
                chosen = best[1:]
                break
        if chosen is None:  # nothing fits: least total overlap with placed labels and the fixed overlay
            scored = []
            for di, ki, b in candidates(i, DISTS + FAR_DISTS):
                if not _inside(b, 0):
                    continue
                scored.append((sum(_overlap_area(b, o) for o in boxes + fixed), di, ki, b))
            _, di, ki, b = min(scored, key=lambda s: s[:3])
            chosen = (
                b,
                {
                    "pass": 4,
                    "distance": (DISTS + FAR_DISTS)[di],
                    "direction": ki,
                    "covered_frac": round(cover.frac(b), 4),
                },
            )
        placed[i] = chosen
    return placed


# --- fixed top-view overlay -----------------------------------------------------------------------------------------


def _text_box(
    dr: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, f: Any, *, dark: bool, anchor: str = "lt"
) -> Box:
    """A label box with `text`, its anchor point given in `anchor` terms of the box ("lt", "lm", "mt", "mm", ...)."""
    tw, th = _text_size(text, f)
    w, h = tw + 2 * PAD_X, th + 2 * PAD_Y
    x, y = xy
    x0 = x if anchor[0] == "l" else (x - w + 1 if anchor[0] == "r" else x - (w - 1) / 2)
    y0 = y if anchor[1] == "t" else (y - h + 1 if anchor[1] == "b" else y - (h - 1) / 2)
    b = (int(round(x0)), int(round(y0)), int(round(x0)) + w - 1, int(round(y0)) + h - 1)
    _draw_label(dr, b, text, f, dark=dark)
    return b


def _draw_label(dr: ImageDraw.ImageDraw, b: Box, text: str, f: Any, *, dark: bool) -> None:
    fill, ink = (INK, PAPER) if dark else (PAPER, INK)
    dr.rectangle(b, fill=fill, outline=INK, width=1)
    dr.text((b[0] + PAD_X, (b[1] + b[3] + 1) / 2), text, fill=ink, font=f, anchor="lm")


def _draw_regions(dr: ImageDraw.ImageDraw, catalog: Catalog, cam: Camera, cover: _Coverage) -> list[dict[str, Any]]:
    f = font(SMALL_FONT_SIZE)
    out: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    for name in catalog.region_names():
        x0, x1, y0, y1 = (float(v) for v in catalog.vcfg["regions"][name])
        (u0, v0), (u1, v1) = project(np.array([[x0, y1, 0.0], [x1, y0, 0.0]]), cam)
        b = (int(round(u0)), int(round(v0)), int(round(u1)), int(round(v1)))
        dr.rectangle(b, outline=REGION_INK, width=1)
        out.append({"kind": "region_line", "name": name, "text": None, "box": list(b)})
        # name inside one corner of the rectangle: the corner whose text covers the fewest object pixels
        bbox = dr.textbbox((0, 0), name, font=f, anchor="lt", stroke_width=2)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        corners = [
            (b[0] + 3, b[1] + 3),
            (b[2] - 3 - tw, b[1] + 3),
            (b[0] + 3, b[3] - 3 - th),
            (b[2] - 3 - tw, b[3] - 3 - th),
        ]
        best = min(range(4), key=lambda k: (round(cover.frac(_tb(corners[k], tw, th)), 4), k))
        tb = _tb(corners[best], tw, th)
        labels.append({"kind": "region_label", "name": name, "text": name, "box": list(tb), "_xy": corners[best]})
    for lab in labels:  # names on top of every line
        x, y = lab.pop("_xy")
        dr.text((x + 2, y + 2), lab["text"], fill=REGION_INK, font=f, anchor="lt", stroke_width=2, stroke_fill=PAPER)
    return out + labels


def _tb(xy: tuple[int, int], tw: int, th: int) -> Box:
    return (int(xy[0]), int(xy[1]), int(xy[0]) + tw, int(xy[1]) + th)


def _arrow(dr: ImageDraw.ImageDraw, tail: tuple[float, float], tip: tuple[float, float]) -> None:
    head = 9
    (tx, ty), (hx, hy) = tail, tip
    for w, col in ((7, INK), (3, PAPER)):
        dr.line([(tx, ty), (hx, hy + head - 2)], fill=col, width=w)
    tri = [(hx, hy), (hx - head, hy + head + 3), (hx + head, hy + head + 3)]
    dr.polygon(tri, fill=PAPER, outline=INK, width=2)


def _draw_fixed_top(dr: ImageDraw.ImageDraw, catalog: Catalog, cam: Camera) -> list[dict[str, Any]]:
    f = font(SMALL_FONT_SIZE)
    out: list[dict[str, Any]] = []
    # robot base ring + ROBOT label (dark box) to its right
    from ptw.render.scene_mesh import ROBOT_BASE_RADIUS

    b = catalog.vcfg["robot"]["base"]
    (ru, rv), (eu, _) = project(np.array([[b["x"], b["y"], 0.0], [b["x"] + ROBOT_BASE_RADIUS, b["y"], 0.0]]), cam)
    rr = eu - ru
    ring = (int(round(ru - rr)), int(round(rv - rr)), int(round(ru + rr)), int(round(rv + rr)))
    dr.ellipse(ring, outline=INK, width=2)
    lab = _text_box(dr, (ring[2] + 6, rv), "ROBOT", f, dark=True, anchor="lm")
    out.append(
        {
            "kind": "robot",
            "name": "robot",
            "text": "ROBOT",
            "box": list(_union(ring, lab)),
            "center": [round(ru, 2), round(rv, 2)],
        }
    )
    # 10 cm scale bar below the user edge
    x0, y0 = SCALE_BAR_START
    (bu0, bv), (bu1, _) = project(np.array([[x0, y0, 0.0], [x0 + SCALE_BAR_M, y0, 0.0]]), cam)
    bar = (int(round(bu0)), int(round(bv)) - 2, int(round(bu1)), int(round(bv)) + 2)
    dr.rectangle((bar[0] - 1, bar[1] - 4, bar[2] + 1, bar[3] + 1), fill=INK)
    dr.rectangle(bar, fill=PAPER)
    for u in (bar[0], bar[2]):
        dr.line([(u, bar[1] - 3), (u, bar[3])], fill=PAPER, width=1)
    lab = _text_box(dr, ((bar[0] + bar[2]) / 2, bar[1] - 7), "10 cm", f, dark=True, anchor="mb")
    out.append(
        {
            "kind": "scale_bar",
            "name": "scale_bar",
            "text": "10 cm",
            "box": list(_union((bar[0] - 1, bar[1] - 4, bar[2] + 1, bar[3] + 1), lab)),
            "meters": SCALE_BAR_M,
            "length_px": round(float(bu1 - bu0), 3),
            "ends": [[round(bu0, 2), round(bv, 2)], [round(bu1, 2), round(bv, 2)]],
        }
    )
    # USER arrow on the user's side (bottom), pointing up at the table
    ((cu, _),) = project(np.array([[0.0, 0.0, 0.0]]), cam)
    tail, tip = (cu, USER_ARROW_TAIL_V), (cu, USER_ARROW_TIP_V)
    _arrow(dr, tail, tip)
    lab = _text_box(dr, (cu, USER_ARROW_TAIL_V + 3), "USER", f, dark=True, anchor="mt")
    arrow_box = (int(round(cu)) - 10, int(USER_ARROW_TIP_V), int(round(cu)) + 10, int(USER_ARROW_TAIL_V))
    out.append(
        {
            "kind": "user_arrow",
            "name": "user_arrow",
            "text": "USER",
            "box": list(_union(arrow_box, lab)),
            "tip": [round(tip[0], 2), tip[1]],
            "tail": [round(tail[0], 2), tail[1]],
        }
    )
    return out


# --- entry point ----------------------------------------------------------------------------------------------------


def draw_overlay(img: Image.Image, scene: Scene, catalog: Catalog, view: str) -> list[dict[str, Any]]:
    """Draw the view's overlay onto `img` (in place) and return the drawn elements."""
    cam = camera(view)
    dr = ImageDraw.Draw(img)
    cover = _Coverage(object_mask(scene, catalog, cam))
    elements: list[dict[str, Any]] = []
    if view == "top":
        elements += _draw_regions(dr, catalog, cam, cover)
        elements += _draw_fixed_top(dr, catalog, cam)
    fixed = [tuple(e["box"]) for e in elements if e["kind"] != "region_line"]

    f = font(ID_FONT_SIZE)
    items = scene.items()
    a3 = {it.id: anchor_xyz(scene, catalog, it, view) for it in items}
    a2 = dict(zip(a3, project(np.array([a3[i] for i in a3]), cam), strict=True)) if items else {}
    sizes = {}
    for i in a3:
        tw, th = _text_size(i, f)
        sizes[i] = (tw + 2 * PAD_X, th + 2 * PAD_Y)
    placed = place_labels(a2, sizes, fixed, cover)  # type: ignore[arg-type]

    ids = sorted(a3)
    ends = {i: _closest_on_box(a2[i], placed[i][0]) for i in ids}
    for i in ids:  # leaders: white halo, dark core
        dr.line([tuple(a2[i]), tuple(ends[i])], fill=PAPER, width=3)
    for i in ids:
        dr.line([tuple(a2[i]), tuple(ends[i])], fill=INK, width=1)
    for i in ids:
        u, v = a2[i]
        dr.ellipse((u - DOT_RADIUS, v - DOT_RADIUS, u + DOT_RADIUS, v + DOT_RADIUS), fill=INK, outline=PAPER, width=1)
    for i in ids:
        _draw_label(dr, placed[i][0], i, f, dark=False)
        elements.append(
            {
                "kind": "id",
                "name": i,
                "text": i,
                "box": list(placed[i][0]),
                "anchor_xyz": [round(float(v), 6) for v in a3[i]],
                "leader": [
                    [round(float(a2[i][0]), 2), round(float(a2[i][1]), 2)],
                    [round(float(ends[i][0]), 2), round(float(ends[i][1]), 2)],
                ],
                "placement": placed[i][1],
            }
        )
    return elements
