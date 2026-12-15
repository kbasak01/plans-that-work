"""Headless GL setup for the renderer. Call `configure()` before the first `import pyrender`."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

EGL_EXTENSIONS = 0x3055  # eglQueryDeviceStringEXT name for the device extension list
SOFTWARE_DEVICE_EXT = "EGL_MESA_device_software"

GL_ENV: dict[str, str] = {
    "PYOPENGL_PLATFORM": "egl",
    "EGL_PLATFORM": "surfaceless",
    "LIBGL_ALWAYS_SOFTWARE": "1",
    "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
}


def configure() -> dict[str, str]:
    """Set the GL_ENV defaults (setdefault) and return the values in effect."""
    for k, v in GL_ENV.items():
        os.environ.setdefault(k, v)
    return {k: os.environ[k] for k in GL_ENV}


def software_device_index(devices: Sequence[Any], query_ext: Callable[[Any], str | bytes | None]) -> int:
    """Index of the first device whose EGL_EXTENSIONS string (from `query_ext(device)`) has EGL_MESA_device_software."""
    seen: list[str] = []
    for i, dev in enumerate(devices):
        ext = query_ext(dev)
        if isinstance(ext, bytes):
            ext = ext.decode("ascii", "replace")
        ext = ext or ""
        if SOFTWARE_DEVICE_EXT in ext.split():
            return i
        seen.append(ext)
    raise RuntimeError(
        f"no EGL device has {SOFTWARE_DEVICE_EXT} ({len(seen)} devices, extensions {seen}); the renderer needs "
        "Mesa llvmpipe: check that Mesa's EGL (50_mesa.json) is installed, or set EGL_DEVICE_ID explicitly"
    )
