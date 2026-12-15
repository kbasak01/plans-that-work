"""Dataset renderer: two 512 x 512 JPEG views of a scene, rendered offscreen with pyrender."""

from __future__ import annotations

import os
import time
import types
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ptw.render import gl_env

GL_ENV_IN_EFFECT = gl_env.configure()

import pyrender  # noqa: E402
from PIL import Image  # noqa: E402

from ptw.core.config import load_yaml  # noqa: E402
from ptw.core.scene import Catalog, Scene  # noqa: E402
from ptw.render.camera import CAMERAS, SIZE, VIEWS, Camera, camera, project  # noqa: E402,F401
from ptw.render.overlay import draw_overlay  # noqa: E402
from ptw.render.scene_mesh import scene_parts  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RENDER_VERSION = "render-v1"
BG_RGBA = (0.33, 0.35, 0.39, 1.0)  # the room around the table
# pyrender's shader treats base colours as linear and writes pow(colour, 1 / 2.2): palette colours (sRGB) are passed as
# colour ** 2.2, and the lights are tuned so that a top face comes out at about its palette colour (ambient + key +
# fill ~ 1.0 on an upward face), front faces ~0.75 of that and side faces ~0.65, so shapes read in the user view.
AMBIENT = 0.25
KEY_DIR = (0.30, 0.45, -1.0)  # travelling right, away from the user and down: lit from the user's front-left
KEY_INTENSITY = 2.4
FILL_DIR = (-0.55, -0.25, -0.7)
FILL_INTENSITY = 0.6
GAMMA = 2.2
# Depth-edge pass: a pixel on the near side of a depth jump to a neighbour is darkened, which outlines every visible
# object (an upward face is equally lit at any height, so a green block on a green plate would otherwise vanish from
# the top view). Thresholds stay above the depth change between neighbouring pixels of a smooth surface (the table seen
# at a slant in the user view) and below the thinnest step that matters (the 2 cm plate; the 5 mm tray floor is
# outlined by its walls instead).
EDGE_THRESHOLD_M = {"top": 0.008, "user": 0.015}
EDGE_DARKEN = 0.5
EDGE_DARK_LUM = 60.0
EDGE_LIFT = 70.0
ROUGHNESS = 0.9


@lru_cache(maxsize=1)
def render_config() -> dict[str, Any]:
    import os

    r = load_yaml(Path(os.environ.get("PTW_DATAGEN_CONFIG") or ROOT / "configs" / "datagen.yaml"))["render"]
    if int(r["size"]) != SIZE or str(r["format"]).lower() not in ("jpeg", "jpg"):
        raise ValueError(f"configs/datagen.yaml render {r} does not match the renderer (size {SIZE}, jpeg)")
    return {"size": int(r["size"]), "format": "jpeg", "quality": int(r["quality"])}


# --- GL -------------------------------------------------------------------------------------------------------------

_RENDERER: pyrender.OffscreenRenderer | None = None


def _draw_in_name_order(self: Any, scene: pyrender.Scene) -> list[pyrender.Node]:
    """Replacement for pyrender's Renderer._sorted_mesh_nodes: every mesh is opaque, so draw in node-name order."""
    return sorted(scene.mesh_nodes, key=lambda n: n.name or "")


def _select_software_egl_device() -> None:
    """Point pyrender at Mesa's software EGL device (gl_env.software_device_index) unless EGL_DEVICE_ID is set."""
    if "EGL_DEVICE_ID" in os.environ or os.environ.get("PYOPENGL_PLATFORM") != "egl":
        return
    from pyrender.platforms import egl

    query = getattr(egl, "_eglQueryDeviceStringEXT", None)  # pyrender2 0.2.2 internals (pinned)
    try:
        devices = egl.query_devices()
    except RuntimeError:  # no EGL_EXT_device_enumeration: pyrender uses the default display, nothing to choose
        return
    if not devices:
        return
    if query is None:
        warnings.warn(
            "pyrender has no eglQueryDeviceStringEXT: cannot select Mesa's software EGL device; "
            "using EGL_DEVICE_ID 0 (fails on nodes with /dev/dri)",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    idx = gl_env.software_device_index(devices, lambda d: query(d._display, gl_env.EGL_EXTENSIONS))
    os.environ["EGL_DEVICE_ID"] = str(idx)


def _renderer() -> pyrender.OffscreenRenderer:
    global _RENDERER
    if _RENDERER is None:
        _select_software_egl_device()
        r = pyrender.OffscreenRenderer(SIZE, SIZE)
        inner = getattr(r, "_renderer", None)  # pyrender2 0.2.2 internals (pinned)
        if inner is None or not hasattr(inner, "_sorted_mesh_nodes"):
            raise RuntimeError("pyrender internals changed: cannot fix the draw order (check the pyrender2 pin)")
        inner._sorted_mesh_nodes = types.MethodType(_draw_in_name_order, inner)
        _RENDERER = r
    return _RENDERER


def _probe_scene() -> pyrender.Scene:
    ps = pyrender.Scene(bg_color=BG_RGBA)
    ps.add(camera("top").pyrender_camera(), pose=camera("top").pose)
    return ps


def egl_available() -> bool:
    """True if a headless EGL context can be created and render one frame."""
    try:
        _renderer().render(_probe_scene())
        return True
    except Exception:  # no EGL / no Mesa: the caller skips rendering
        return False


@lru_cache(maxsize=1)
def gl_info() -> dict[str, str]:
    from OpenGL import GL

    r = _renderer()
    r.render(_probe_scene())  # makes the context current
    r._platform.make_current()  # noqa: SLF001
    return {
        "GL_RENDERER": GL.glGetString(GL.GL_RENDERER).decode(),
        "GL_VERSION": GL.glGetString(GL.GL_VERSION).decode(),
        "GL_VENDOR": GL.glGetString(GL.GL_VENDOR).decode(),
    }


def _light_pose(direction: tuple[float, float, float]) -> np.ndarray:
    """Pose of a directional light shining along `direction` (pyrender lights shine along their -z axis)."""
    z = -np.asarray(direction, float)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = x, y, z
    return pose


def _linear(rgba: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (rgba[0] ** GAMMA, rgba[1] ** GAMMA, rgba[2] ** GAMMA, rgba[3])


def build_pyrender_scene(scene: Scene, catalog: Catalog) -> pyrender.Scene:
    ps = pyrender.Scene(bg_color=BG_RGBA, ambient_light=(AMBIENT, AMBIENT, AMBIENT))
    for k, part in enumerate(scene_parts(scene, catalog)):
        mat = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=_linear(part.rgba), metallicFactor=0.0, roughnessFactor=ROUGHNESS
        )
        ps.add(
            pyrender.Mesh.from_trimesh(part.mesh, material=mat, smooth=False), name=f"{k:04d}:{part.owner}/{part.name}"
        )
    ps.add(pyrender.DirectionalLight(color=np.ones(3), intensity=KEY_INTENSITY), pose=_light_pose(KEY_DIR))
    ps.add(pyrender.DirectionalLight(color=np.ones(3), intensity=FILL_INTENSITY), pose=_light_pose(FILL_DIR))
    return ps


def metric_depth(depth: np.ndarray, cam: Camera) -> np.ndarray:
    """pyrender's depth image -> distance along the view axis in metres, background = +inf."""
    d = depth.astype(np.float64)
    bg = d <= 0.0
    n, f = cam.znear, cam.zfar
    if cam.kind == "orthographic":
        ndc = np.where(bg, 1.0, (f + n - 2.0 * n * f / np.where(bg, 1.0, d)) / (f - n))
        d = n + (ndc + 1.0) / 2.0 * (f - n)
    return np.where(bg, np.inf, d)


def edge_mask(depth_m: np.ndarray, threshold: float) -> np.ndarray:
    """Pixels on the near side of a depth jump > `threshold` m to a 4-neighbour (background counts as infinitely far)."""
    m = np.zeros(depth_m.shape, dtype=bool)
    pad = np.pad(depth_m, 1, mode="edge")
    c = pad[1:-1, 1:-1]
    for nb in (pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]):
        with np.errstate(invalid="ignore"):
            m |= np.isfinite(c) & ((nb - c) > threshold)
    return m


def apply_edges(color: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Darken edge pixels (EDGE_DARKEN); dark pixels are lifted toward grey instead so a black rim still shows."""
    out = color.astype(np.float32)
    lum = out @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dark = (lum < EDGE_DARK_LUM)[:, :, None]
    edged = np.where(dark, out * 0.5 + EDGE_LIFT, out * EDGE_DARKEN)
    out = np.where(edges[:, :, None], edged, out)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def render_raw(
    scene: Scene, catalog: Catalog, views: tuple[str, ...] = VIEWS, *, edges: bool = True
) -> dict[str, np.ndarray]:
    """Rendered RGB arrays (SIZE x SIZE x 3, uint8) per view, without the overlay, after the depth-edge pass."""
    ps = build_pyrender_scene(scene, catalog)
    r = _renderer()
    out: dict[str, np.ndarray] = {}
    for v in views:
        cam = camera(v)
        node = ps.add(cam.pyrender_camera(), pose=cam.pose)
        ps.main_camera_node = node
        color, depth = r.render(ps, flags=pyrender.RenderFlags.NONE)
        rgb = np.ascontiguousarray(color[:, :, :3])
        if edges:
            rgb = apply_edges(rgb, edge_mask(metric_depth(depth, cam), EDGE_THRESHOLD_M[v]))
        out[v] = rgb
        ps.remove_node(node)
    return out


# --- entry point ----------------------------------------------------------------------------------------------------


def render_scene(scene: Scene, catalog: Catalog, out_dir: str | Path, stem: str) -> dict[str, Any]:
    """Render both views with overlays to `out_dir/<stem>_{user,top}.jpg`."""
    cfg = render_config()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    raw = render_raw(scene, catalog)
    t1 = time.perf_counter()
    paths: dict[str, str] = {}
    elements: dict[str, list[dict[str, Any]]] = {}
    for v in VIEWS:
        img = Image.fromarray(raw[v], mode="RGB")
        elements[v] = draw_overlay(img, scene, catalog, v)
        p = out_dir / f"{stem}_{v}.jpg"
        img.save(p, format="JPEG", quality=cfg["quality"], subsampling=0, optimize=False)
        paths[v] = str(p)
    t2 = time.perf_counter()
    meta = {
        "scene_id": scene.scene_id,
        "renderer": {
            "name": "pyrender",
            "pyrender_version": pyrender.__version__,
            **gl_info(),
            "env": dict(GL_ENV_IN_EFFECT),
        },
        "image": {**cfg, "subsampling": "4:4:4"},
        "cameras": {v: camera(v).to_dict() for v in VIEWS},
        "elements": elements,
        "timing_s": {"render": round(t1 - t0, 4), "overlay_and_save": round(t2 - t1, 4)},
    }
    return {**paths, "meta": meta}
