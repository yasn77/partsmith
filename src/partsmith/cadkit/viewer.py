"""Optional live push to local ocp_vscode standalone 3D viewer."""

from __future__ import annotations

import socket
from dataclasses import dataclass

from partsmith.cadkit.types import CadAssembly


@dataclass
class ViewerStatus:
    """Result of attempting to push an assembly to ocp_vscode."""

    pushed: bool
    reason: str
    url: str | None = None


def _is_port_open(host: str, port: int, timeout_s: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def push_to_viewer(
    assembly: CadAssembly,
    *,
    host: str = "127.0.0.1",
    port: int = 3939,
) -> ViewerStatus:
    """Push a named assembly to ocp_vscode if the standalone viewer is reachable."""
    if not _is_port_open(host, port):
        return ViewerStatus(
            pushed=False,
            reason=f"ocp_vscode viewer not listening on {host}:{port}",
        )

    try:
        from ocp_vscode import set_port, show
    except ImportError:
        return ViewerStatus(
            pushed=False,
            reason="ocp_vscode package is not installed (optional [viewer] extra)",
        )

    colors = assembly.part_colors()
    objs = []
    names = []
    obj_colors = []
    for part in assembly.parts:
        if part.kind == "brep":
            objs.append(part.shape)
        else:
            # ocp_vscode primarily renders OCP shapes; skip pure mesh fallback cleanly
            continue
        names.append(part.name)
        obj_colors.append(colors[part.name])

    if not objs:
        return ViewerStatus(
            pushed=False,
            reason="No B-Rep shapes to display in ocp_vscode (mesh-only assembly)",
        )

    try:
        set_port(port)
        show(*objs, names=names, colors=obj_colors, reset_camera=False)
    except Exception as exc:
        return ViewerStatus(pushed=False, reason=f"ocp_vscode show() failed: {exc}")

    return ViewerStatus(
        pushed=True,
        reason="ok",
        url=f"http://{host}:{port}",
    )
