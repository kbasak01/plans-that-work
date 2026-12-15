"""The two dataset cameras (user perspective, top-down orthographic) and `project()` on the renderer's matrices."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from ptw.render import gl_env

gl_env.configure()

import pyrender  # noqa: E402

SIZE = 512
TOP_CENTER_X = 0.0
TOP_CENTER_Y = 0.44
TOP_HALF_EXTENT = 0.64  # m; SIZE / (2 * TOP_HALF_EXTENT) = 400 px/m
TOP_HEIGHT = 2.0  # m, camera height (orthographic: only the clipping range depends on it)
USER_EYE = (0.0, -0.80, 1.45)
USER_TARGET = (0.0, 0.50, 0.0)
USER_YFOV_DEG = 45.0
ZNEAR = 0.05
ZFAR = 6.0


def look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    """Camera-to-world pose looking from `eye` at `target` with world +z as up (OpenGL convention)."""
    e, t = np.asarray(eye, float), np.asarray(target, float)
    f = (t - e) / np.linalg.norm(t - e)
    x = np.cross(f, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x, y, -f, e
    return pose


@dataclass(frozen=True)
class Camera:
    name: str
    kind: str  # "perspective" | "orthographic"
    pose: np.ndarray = field(repr=False)  # camera-to-world
    yfov_deg: float | None = None
    xmag: float | None = None
    ymag: float | None = None
    znear: float = ZNEAR
    zfar: float = ZFAR
    size: int = SIZE

    def pyrender_camera(self) -> pyrender.Camera:
        if self.kind == "orthographic":
            return pyrender.OrthographicCamera(xmag=self.xmag, ymag=self.ymag, znear=self.znear, zfar=self.zfar)
        return pyrender.PerspectiveCamera(
            yfov=float(np.radians(self.yfov_deg)), aspectRatio=1.0, znear=self.znear, zfar=self.zfar
        )

    def projection(self) -> np.ndarray:
        """The renderer's projection matrix (pyrender computes it the same way at render time)."""
        return self.pyrender_camera().get_projection_matrix(self.size, self.size)

    def view(self) -> np.ndarray:
        return np.linalg.inv(self.pose)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "width": self.size,
            "height": self.size,
            "camera_to_world": np.round(self.pose, 9).tolist(),
            "projection": np.round(self.projection(), 9).tolist(),
            "znear": self.znear,
            "zfar": self.zfar,
            "pixel_convention": "pixel-index: centre of pixel (row i, col j) at (u, v) = (j, i)",
        }
        if self.kind == "orthographic":
            d.update(xmag=self.xmag, ymag=self.ymag, px_per_m=self.size / (2 * self.xmag))
        else:
            d.update(yfov_deg=self.yfov_deg, eye=list(USER_EYE), target=list(USER_TARGET))
            f = (self.size / 2) / np.tan(np.radians(self.yfov_deg) / 2)
            d["intrinsics_px"] = {"fx": f, "fy": f, "cx": self.size / 2 - 0.5, "cy": self.size / 2 - 0.5}
        return d


def _top_pose() -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = [TOP_CENTER_X, TOP_CENTER_Y, TOP_HEIGHT]
    return pose


CAMERAS: dict[str, Camera] = {
    "user": Camera("user", "perspective", look_at(USER_EYE, USER_TARGET), yfov_deg=USER_YFOV_DEG),
    "top": Camera("top", "orthographic", _top_pose(), xmag=TOP_HALF_EXTENT, ymag=TOP_HALF_EXTENT),
}
VIEWS = ("user", "top")


def camera(cam: str | Camera) -> Camera:
    return cam if isinstance(cam, Camera) else CAMERAS[cam]


@lru_cache(maxsize=8)
def _pv(name: str) -> np.ndarray:
    c = CAMERAS[name]
    return c.projection() @ c.view()


def project(points_xyz: Any, cam: str | Camera) -> np.ndarray:
    """(N, 3) world points -> (N, 2) pixel coordinates (u, v) in the pixel-index convention."""
    c = camera(cam)
    pts = np.atleast_2d(np.asarray(points_xyz, dtype=float))
    pv = _pv(c.name) if CAMERAS.get(c.name) is c else c.projection() @ c.view()
    h = np.c_[pts, np.ones(len(pts))] @ pv.T
    ndc = h[:, :3] / h[:, 3:4]
    u = (ndc[:, 0] + 1.0) / 2.0 * c.size - 0.5
    v = (1.0 - ndc[:, 1]) / 2.0 * c.size - 0.5
    return np.c_[u, v]
