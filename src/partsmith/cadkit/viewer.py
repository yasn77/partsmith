"""Optional live push to standalone ocp_viewer or ocp_vscode 3D viewer."""

from __future__ import annotations

import importlib
import inspect
import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from partsmith.cadkit.types import CadAssembly


@dataclass
class ViewerStatus:
    """Result of attempting to push an assembly to ocp_viewer / ocp_vscode."""

    pushed: bool
    reason: str
    url: str | None = None


def _is_port_open(host: str, port: int, timeout_s: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _load_viewer_api() -> tuple[Callable[..., Any], Callable[..., Any]] | None:
    """Import (set_port, show) from standalone ocp_viewer or ocp_vscode."""
    for mod_name in ("ocp_viewer", "ocp_vscode"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        set_port_fn = getattr(mod, "set_port", None)
        show_fn = getattr(mod, "show", None)
        if callable(set_port_fn) and callable(show_fn):
            return set_port_fn, show_fn
    return None


def push_to_viewer(
    assembly: CadAssembly,
    *,
    host: str = "127.0.0.1",
    port: int = 3939,
) -> ViewerStatus:
    """Push a named assembly to ocp_viewer / ocp_vscode if reachable."""
    if not _is_port_open(host, port):
        return ViewerStatus(
            pushed=False,
            reason=f"3D viewer not listening on {host}:{port}",
        )

    api = _load_viewer_api()
    if api is None:
        return ViewerStatus(
            pushed=False,
            reason="ocp-viewer / ocp-vscode package is not installed (optional [viewer] extra)",
        )
    set_port, show = api

    colors = assembly.part_colors()
    objs = []
    names = []
    obj_colors = []
    for part in assembly.parts:
        if part.kind == "brep":
            objs.append(part.shape)
        else:
            # Viewer renders B-Rep/OCP shapes; skip pure mesh fallback cleanly
            continue
        names.append(part.name)
        obj_colors.append(colors[part.name])

    if not objs:
        return ViewerStatus(
            pushed=False,
            reason="No B-Rep shapes to display in 3D viewer (mesh-only assembly)",
        )

    try:
        if "host" in inspect.signature(set_port).parameters:
            set_port(port, host=host)
        else:
            set_port(port)
        show(*objs, names=names, colors=obj_colors, reset_camera=False)
    except Exception as exc:
        return ViewerStatus(pushed=False, reason=f"viewer show() failed: {exc}")

    return ViewerStatus(
        pushed=True,
        reason="ok",
        url=f"http://{host}:{port}",
    )
