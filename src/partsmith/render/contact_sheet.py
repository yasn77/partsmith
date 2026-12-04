"""Headless color-coded 2x2 orthographic/isometric contact sheet renderer."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

from partsmith.cadkit.types import PART_PALETTE


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return (37, 99, 235)
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _view_bases() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Return [(title, right, up, cam_dir, draw_grid), ...] for the 4 quadrants."""
    iso_cam = _normalize(np.array([0.75, -1.0, 0.72], dtype=np.float64))
    iso_right = _normalize(np.cross(np.array([0.0, 0.0, 1.0]), iso_cam))
    iso_up = _normalize(np.cross(iso_cam, iso_right))

    return [
        (
            "Front (X-Z)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, -1.0, 0.0]),
            True,
        ),
        (
            "Side (Y-Z)",
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            True,
        ),
        (
            "Top (X-Y)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            True,
        ),
        (
            "Isometric",
            iso_right,
            iso_up,
            iso_cam,
            False,
        ),
    ]


def _draw_ortho_grid(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    center_3d: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    scale: float,
    grid_mm: float,
) -> None:
    """Draw world-aligned 10 mm grid lines and z=0 build-plate accent in an ortho panel."""
    x0, y0, x1, y1 = box
    cx_px = 0.5 * (x0 + x1)
    cy_px = 0.5 * (y0 + y1)

    c_u = float(np.dot(center_3d, right))
    c_v = float(np.dot(center_3d, up))

    half_w_mm = 0.5 * (x1 - x0) / scale
    half_h_mm = 0.5 * (y1 - y0) / scale

    u_min = math.floor((c_u - half_w_mm) / grid_mm) * grid_mm
    u_max = math.ceil((c_u + half_w_mm) / grid_mm) * grid_mm
    v_min = math.floor((c_v - half_h_mm) / grid_mm) * grid_mm
    v_max = math.ceil((c_v + half_h_mm) / grid_mm) * grid_mm

    u = u_min
    while u <= u_max + 1e-6:
        px = cx_px + (u - c_u) * scale
        if x0 <= px <= x1:
            is_origin = abs(u) < 1e-6
            color = (198, 206, 218) if is_origin else (232, 236, 242)
            draw.line([(px, y0), (px, y1)], fill=color, width=1)
        u += grid_mm

    v = v_min
    while v <= v_max + 1e-6:
        py = cy_px - (v - c_v) * scale
        if y0 <= py <= y1:
            is_bed = abs(v) < 1e-6
            color = (165, 180, 202) if is_bed else (232, 236, 242)
            draw.line([(x0, py), (x1, py)], fill=color, width=2 if is_bed else 1)
        v += grid_mm


def render_contact_sheet(
    part_meshes: dict[str, trimesh.Trimesh],
    part_colors: dict[str, str] | None,
    output_path: Path,
    *,
    grid_mm: float = 10.0,
    size: tuple[int, int] = (1280, 1040),
) -> Path:
    """Render a color-coded 2x2 contact sheet (Front/Side/Top/Iso) with legend and 10mm grid."""
    if not part_meshes:
        raise ValueError("render_contact_sheet requires at least one part mesh.")

    width, height = size
    header_h = 44
    legend_rows = max(1, math.ceil(len(part_meshes) / 2))
    legend_h = 24 + legend_rows * 28
    grid_h = height - header_h - legend_h
    quad_w = width // 2
    quad_h = grid_h // 2

    img = Image.new("RGB", (width, height), (249, 250, 252))
    draw = ImageDraw.Draw(img)
    font_title = _load_font(16)
    font_label = _load_font(14)
    font_small = _load_font(12)

    all_bounds = [m.bounds for m in part_meshes.values()]
    asm_min = np.min([b[0] for b in all_bounds], axis=0)
    asm_max = np.max([b[1] for b in all_bounds], axis=0)
    asm_center = 0.5 * (asm_min + asm_max)
    asm_size = asm_max - asm_min

    # Header
    draw.rectangle([(0, 0), (width, header_h)], fill=(239, 243, 248))
    draw.line([(0, header_h), (width, header_h)], fill=(208, 215, 226), width=1)
    header_text = (
        f"partsmith 4-View Inspection   |   "
        f"Overall: {asm_size[0]:.1f} x {asm_size[1]:.1f} x {asm_size[2]:.1f} mm   |   "
        f"Ortho Grid: {grid_mm:.0f} mm"
    )
    draw.text((16, 13), header_text, fill=(28, 36, 48), font=font_title)

    views = _view_bases()

    # Compute one uniform mm -> pixel scale across all 4 views for true visual proportion
    max_span_mm = 1.0
    for _, right, up, _, _ in views:
        for mesh in part_meshes.values():
            rel = mesh.vertices - asm_center
            u_vals = rel @ right
            v_vals = rel @ up
            span_u = 2.0 * float(np.max(np.abs(u_vals))) if len(u_vals) else 1.0
            span_v = 2.0 * float(np.max(np.abs(v_vals))) if len(v_vals) else 1.0
            max_span_mm = max(max_span_mm, span_u, span_v)

    pad_px = 36
    avail_w = max(40, quad_w - 2 * pad_px)
    avail_h = max(40, quad_h - 42 - pad_px)
    scale = min(avail_w / max_span_mm, avail_h / max_span_mm) * 0.90

    # Prepare per-part colors and optionally cap faces for very dense ComfyUI meshes
    resolved_colors: dict[str, tuple[int, int, int]] = {}
    for idx, name in enumerate(part_meshes):
        hex_c = (
            part_colors.get(name)
            if part_colors and name in part_colors
            else PART_PALETTE[idx % len(PART_PALETTE)]
        )
        resolved_colors[name] = _hex_to_rgb(hex_c)

    total_faces = sum(len(m.faces) for m in part_meshes.values())
    max_render_faces = 45000

    for q_idx, (title, right, up, cam_dir, draw_grid) in enumerate(views):
        col = q_idx % 2
        row = q_idx // 2
        qx0 = col * quad_w
        qy0 = header_h + row * quad_h
        qx1 = qx0 + quad_w
        qy1 = qy0 + quad_h

        plot_box = (qx0 + 8, qy0 + 30, qx1 - 8, qy1 - 8)
        draw.rectangle([qx0, qy0, qx1, qy1], fill=(252, 253, 255), outline=(214, 220, 230), width=1)

        if draw_grid:
            _draw_ortho_grid(draw, plot_box, asm_center, right, up, scale, grid_mm)

        draw.text((qx0 + 14, qy0 + 8), title, fill=(38, 48, 63), font=font_label)

        cx_px = 0.5 * (plot_box[0] + plot_box[2])
        cy_px = 0.5 * (plot_box[1] + plot_box[3])
        light_dir = _normalize(cam_dir + 0.38 * right + 0.55 * up)

        tri_2d_list: list[np.ndarray] = []
        tri_depths: list[np.ndarray] = []
        tri_colors: list[np.ndarray] = []

        for name, mesh in part_meshes.items():
            if len(mesh.faces) == 0:
                continue
            faces = mesh.faces
            normals = mesh.face_normals
            if total_faces > max_render_faces:
                step = max(1, total_faces // max_render_faces)
                faces = faces[::step]
                normals = normals[::step]

            facing = normals @ cam_dir
            vis_mask = facing > 0.0
            if not np.any(vis_mask):
                continue

            vis_faces = faces[vis_mask]
            vis_normals = normals[vis_mask]

            tri_verts = mesh.vertices[vis_faces]  # (F, 3, 3)
            rel = tri_verts - asm_center

            u = (rel @ right) * scale + cx_px
            v = cy_px - (rel @ up) * scale
            pts_2d = np.stack([u, v], axis=-1)  # (F, 3, 2)

            depths = np.mean(rel @ cam_dir, axis=1)
            ndotl = np.clip(vis_normals @ light_dir, 0.0, 1.0)
            shade = 0.34 + 0.66 * ndotl

            base_rgb = np.array(resolved_colors[name], dtype=np.float64)
            shaded_rgb = np.clip(shade[:, None] * base_rgb[None, :], 0, 255).astype(np.uint8)

            tri_2d_list.append(pts_2d)
            tri_depths.append(depths)
            tri_colors.append(shaded_rgb)

        if tri_2d_list:
            all_pts = np.concatenate(tri_2d_list, axis=0)
            all_depths = np.concatenate(tri_depths, axis=0)
            all_cols = np.concatenate(tri_colors, axis=0)
            order = np.argsort(all_depths, kind="mergesort")  # back-to-front

            use_outline = len(order) <= 6000
            for idx in order:
                poly = [
                    (float(all_pts[idx, 0, 0]), float(all_pts[idx, 0, 1])),
                    (float(all_pts[idx, 1, 0]), float(all_pts[idx, 1, 1])),
                    (float(all_pts[idx, 2, 0]), float(all_pts[idx, 2, 1])),
                ]
                r, g, b = int(all_cols[idx, 0]), int(all_cols[idx, 1]), int(all_cols[idx, 2])
                outline = (max(0, r - 22), max(0, g - 22), max(0, b - 22)) if use_outline else None
                draw.polygon(poly, fill=(r, g, b), outline=outline)

    # Bottom Legend Bar
    ly0 = header_h + 2 * quad_h
    draw.rectangle([(0, ly0), (width, height)], fill=(239, 243, 248))
    draw.line([(0, ly0), (width, ly0)], fill=(208, 215, 226), width=1)
    draw.text((16, ly0 + 6), "Named Parts:", fill=(38, 48, 63), font=font_small)

    col_w = (width - 32) // 2
    for idx, (name, mesh) in enumerate(part_meshes.items()):
        r_idx = idx // 2
        c_idx = idx % 2
        lx = 16 + c_idx * col_w
        ly = ly0 + 26 + r_idx * 26
        rgb = resolved_colors[name]
        draw.rectangle([(lx, ly + 2), (lx + 16, ly + 18)], fill=rgb, outline=(60, 70, 85))
        bmin, bmax = mesh.bounds
        sz = bmax - bmin
        label = f"{name}  ({sz[0]:.1f} x {sz[1]:.1f} x {sz[2]:.1f} mm)"
        draw.text((lx + 24, ly + 2), label, fill=(28, 36, 48), font=font_small)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(output_path), format="PNG")
    return output_path
