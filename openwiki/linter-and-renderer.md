---
type: "Reference"
title: "Gate 1 Printability Linter & Renderer"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-04T21:54:23.717Z
sources:
  - id: openwiki-source-68e0bcf0531cdfd8c8ea2d21
    resource: repo://src/partsmith/linter/checks.py
  - id: openwiki-source-656de95d26aeb5ecb106630e
    resource: repo://src/partsmith/render/contact_sheet.py
generated: { by: "antigravity", at: "2026-12-04T21:54:23.717Z" }
---

# Gate 1 Printability Linter & Renderer

Gate 1 provides fast, deterministic geometry verification (`src/partsmith/linter/`) paired with a headless software contact-sheet renderer (`src/partsmith/render/`).

---

## Gate 1 Deterministic Math Linter

Entrypoint: `lint_assembly_meshes(part_meshes, profile) -> LintReport` (`src/partsmith/linter/checks.py`, models in `src/partsmith/linter/report.py`).

### Checks Performed

1. **Manifold & Watertightness (`not_watertight` error):** Checks `mesh.is_watertight` and `mesh.is_volume` on every part.
2. **Disconnected Shells (`floating_bodies` error):** Counts connected triangle face components via `scipy.sparse.csgraph.connected_components` on `mesh.face_adjacency`.
3. **Floating Assembly Parts (`floating_part` error):** Performs BFS across expanded 3D bounding boxes starting from parts resting near `asm_min_z` to flag unsupported parts in multi-part assemblies.
4. **Build-Plate Alignment (`below_build_plate`, `floating_above_bed` errors):** Checks `asm_min_z < -0.1` or `asm_min_z > 0.1`.
5. **Build Volume Fit (`exceeds_build_volume` error):** Checks assembly `size_mm` against `(profile.bed_x_mm, profile.bed_y_mm, profile.bed_z_mm)`.
6. **Bed Contact Area (`low_bed_contact` warning):** Sums area of downward faces (`nz < -0.95`) within `0.15 mm` of `asm_min_z` and compares against `profile.min_bed_contact_mm2`.
7. **Unsupported Overhangs (`overhang_exceeds_limit` warning/error):** Computes `overhang_deg = degrees(arcsin(clamp(-nz, 0, 1)))` on non-bed downward faces (`centroid_z > asm_min_z + 0.25 mm`), automatically excluding faces supported directly underneath by another part in the assembly. Compares area exceeding `profile.max_overhang_deg + 0.5` against warning (`overhang_area_warn_mm2`) and error (`overhang_area_error_mm2`) limits.
8. **Minimum Wall Thickness (`thin_wall` error):** Uses deterministic seeded surface sampling (`count=400`, `seed=42`) with inward raycasts (`mesh.ray.intersects_location(..., multiple_hits=False)`), filtering corner-grazing artifacts (`dists > 0.08 mm` and preferring opposing normals `dot < -0.5`) and taking the 5th percentile against `profile.min_wall_mm`.

`LintReport.passed` is `True` when `error_count == 0`.

---

## Headless 2x2 Contact Sheet Renderer

Entrypoint: `render_contact_sheet(part_meshes, part_colors, output_path, grid_mm=10.0, size=(1280, 1040))` (`src/partsmith/render/contact_sheet.py`).

- Pure NumPy + Pillow software rasterizer with **zero X11/OpenGL/EGL dependencies**.
- Renders four quadrants (`Front (X-Z)`, `Side (Y-Z)`, `Top (X-Y)`, and `Isometric`) using a uniform millimeter-to-pixel scale across all views.
- Draws a **10 mm orthographic grid** and accented `z = 0` build-plate line on orthographic views.
- Color-codes each named part using `PART_PALETTE` with Lambertian shading, and renders a bottom legend mapping color swatches, part `.label` names, and `(W x D x H mm)` dimensions.
