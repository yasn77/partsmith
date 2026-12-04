"""Deterministic geometric and 3D-printability checks on trimesh assemblies."""

from __future__ import annotations

from collections import deque

import numpy as np
import trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as csgraph_connected_components

from partsmith.config import PrinterProfile
from partsmith.linter.report import LintIssue, LintReport, PartMetrics


def _count_shell_bodies(mesh: trimesh.Trimesh) -> int:
    """Count disconnected triangle shell components without requiring hole-filling."""
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return 0
    adj = mesh.face_adjacency
    if len(adj) == 0:
        return n_faces
    data = np.ones(len(adj), dtype=np.int8)
    graph = csr_matrix((data, (adj[:, 0], adj[:, 1])), shape=(n_faces, n_faces))
    n_comp, _ = csgraph_connected_components(graph, directed=False)
    return int(n_comp)


def _bbox_overlaps(
    a_min: np.ndarray,
    a_max: np.ndarray,
    b_min: np.ndarray,
    b_max: np.ndarray,
    pad: float,
) -> bool:
    """Return True if 3D bounding box a (expanded by pad) overlaps bounding box b."""
    return bool(np.all((a_max + pad) >= b_min) and np.all((b_max + pad) >= a_min))


def _estimate_min_wall_thickness(
    mesh: trimesh.Trimesh,
    *,
    sample_count: int = 400,
    seed: int = 42,
) -> float | None:
    """Estimate minimum wall thickness (mm) via seeded inward raycasts on a watertight mesh."""
    if not mesh.is_watertight or len(mesh.faces) < 4:
        return None

    points, face_idx = trimesh.sample.sample_surface(mesh, count=sample_count, seed=seed)
    if len(points) == 0:
        return None

    normals = mesh.face_normals[face_idx]
    origins = points - 1e-3 * normals
    directions = -normals

    try:
        locs, index_ray, index_tri = mesh.ray.intersects_location(
            origins, directions, multiple_hits=False
        )
    except Exception:
        return None

    if len(locs) == 0:
        return None

    dists = np.linalg.norm(locs - origins[index_ray], axis=1) + 1e-3
    valid_mask = dists > 0.08
    if not np.any(valid_mask):
        return None

    dists = dists[valid_mask]
    origin_normals = normals[index_ray[valid_mask]]
    hit_normals = mesh.face_normals[index_tri[valid_mask]]
    dots = np.einsum("ij,ij->i", origin_normals, hit_normals)

    # Prefer opposing wall faces (normal dot < -0.5) to reject perpendicular corner grazing hits
    opposing_dists = dists[dots < -0.5]
    chosen = opposing_dists if len(opposing_dists) >= 8 else dists
    if len(chosen) == 0:
        return None

    return float(np.percentile(chosen, 5))


def _supported_by_other_parts(
    centroids: np.ndarray,
    part_name: str,
    other_meshes: dict[str, trimesh.Trimesh],
) -> np.ndarray:
    """Return boolean mask of downward centroids supported directly underneath by another part."""
    supported = np.zeros(len(centroids), dtype=bool)
    if not other_meshes or len(centroids) == 0:
        return supported

    # Probe points slightly below downward-facing triangle centroids
    probe_pts = centroids.copy()
    probe_pts[:, 2] -= 0.10
    ray_dirs = np.tile(np.array([0.0, 0.0, -1.0]), (len(centroids), 1))

    for other_name, other_mesh in other_meshes.items():
        if other_name == part_name:
            continue
        omin, omax = other_mesh.bounds
        in_xy = (
            (centroids[:, 0] >= omin[0] - 0.1)
            & (centroids[:, 0] <= omax[0] + 0.1)
            & (centroids[:, 1] >= omin[1] - 0.1)
            & (centroids[:, 1] <= omax[1] + 0.1)
            & (centroids[:, 2] >= omin[2] - 0.05)
            & (centroids[:, 2] <= omax[2] + 0.25)
        )
        if not np.any(in_xy):
            continue

        idxs = np.where(in_xy)[0]
        if other_mesh.is_watertight:
            try:
                inside = other_mesh.contains(probe_pts[idxs])
                supported[idxs[inside]] = True
            except Exception:
                pass

        remaining = idxs[~supported[idxs]]
        if len(remaining) > 0:
            try:
                locs, ray_idx, _ = other_mesh.ray.intersects_location(
                    centroids[remaining] + np.array([0.0, 0.0, 0.05]),
                    ray_dirs[remaining],
                    multiple_hits=False,
                )
                if len(locs) > 0:
                    hit_z = locs[:, 2]
                    orig_z = centroids[remaining[ray_idx], 2]
                    close_hit = (orig_z - hit_z) <= 0.25
                    supported[remaining[ray_idx[close_hit]]] = True
            except Exception:
                pass

    return supported


def _compute_part_overhangs(
    part_name: str,
    mesh: trimesh.Trimesh,
    other_meshes: dict[str, trimesh.Trimesh],
    asm_min_z: float,
    max_overhang_deg: float,
) -> tuple[float, float, float]:
    """Return (bed_contact_area_mm2, unsupported_overhang_area_mm2, max_overhang_deg)."""
    if len(mesh.faces) == 0:
        return 0.0, 0.0, 0.0

    normals = mesh.face_normals
    areas = mesh.area_faces
    verts_z = mesh.vertices[mesh.faces, 2]
    centroids = mesh.triangles_center

    # Bed contact: flat downward faces resting at assembly minimum Z
    on_bed = (normals[:, 2] < -0.95) & np.all(verts_z <= (asm_min_z + 0.15), axis=1)
    bed_contact_area = float(np.sum(areas[on_bed]))

    # Downward faces above the bed
    downward_mask = (normals[:, 2] < -1e-4) & (~on_bed) & (centroids[:, 2] > (asm_min_z + 0.25))
    if not np.any(downward_mask):
        return bed_contact_area, 0.0, 0.0

    down_indices = np.where(downward_mask)[0]
    if len(other_meshes) > 1:
        supported = _supported_by_other_parts(centroids[down_indices], part_name, other_meshes)
        down_indices = down_indices[~supported]

    if len(down_indices) == 0:
        return bed_contact_area, 0.0, 0.0

    nz_clamped = np.clip(-normals[down_indices, 2], 0.0, 1.0)
    angles_deg = np.degrees(np.arcsin(nz_clamped))
    max_angle = float(np.max(angles_deg))

    # 0.5 deg tolerance avoids false positives on exact 45-deg chamfers/teardrops
    exceed_mask = angles_deg > (max_overhang_deg + 0.5)
    overhang_area = float(np.sum(areas[down_indices[exceed_mask]]))
    return bed_contact_area, overhang_area, max_angle


def lint_assembly_meshes(
    part_meshes: dict[str, trimesh.Trimesh],
    profile: PrinterProfile,
) -> LintReport:
    """Run all deterministic Gate 1 geometric and printability checks."""
    if not part_meshes:
        raise ValueError("lint_assembly_meshes requires at least one named part mesh.")

    issues: list[LintIssue] = []
    part_metrics: list[PartMetrics] = []

    all_bounds = [m.bounds for m in part_meshes.values()]
    asm_min = np.min([b[0] for b in all_bounds], axis=0)
    asm_max = np.max([b[1] for b in all_bounds], axis=0)
    asm_size = asm_max - asm_min
    asm_min_z = float(asm_min[2])

    # Build-plate Z alignment
    if asm_min_z < -0.1:
        issues.append(
            LintIssue(
                code="below_build_plate",
                severity="error",
                message=(
                    f"Assembly extends below build plate (min_z = {asm_min_z:.2f} mm < -0.1 mm)."
                ),
                metric={"min_z_mm": round(asm_min_z, 3)},
            )
        )
    elif asm_min_z > 0.1:
        issues.append(
            LintIssue(
                code="floating_above_bed",
                severity="error",
                message=f"Assembly floats above build plate (min_z = {asm_min_z:.2f} mm > 0.1 mm).",
                metric={"min_z_mm": round(asm_min_z, 3)},
            )
        )

    # Build volume envelope
    bed_limits = (profile.bed_x_mm, profile.bed_y_mm, profile.bed_z_mm)
    if (
        float(asm_size[0]) > profile.bed_x_mm + 1e-4
        or float(asm_size[1]) > profile.bed_y_mm + 1e-4
        or float(asm_size[2]) > profile.bed_z_mm + 1e-4
    ):
        issues.append(
            LintIssue(
                code="exceeds_build_volume",
                severity="error",
                message=(
                    f"Assembly size ({asm_size[0]:.1f} x {asm_size[1]:.1f} x {asm_size[2]:.1f} mm) "
                    f"exceeds printer bed ({bed_limits[0]:.1f} x {bed_limits[1]:.1f} x "
                    f"{bed_limits[2]:.1f} mm)."
                ),
                metric={
                    "size_mm": [round(float(x), 3) for x in asm_size],
                    "bed_mm": list(bed_limits),
                },
            )
        )

    # Multi-part grounded connectivity check (BFS from parts touching asm_min_z)
    names = list(part_meshes.keys())
    if len(names) > 1:
        pad = max(profile.clearance_mm, 0.25)
        grounded: set[str] = {
            n for n, m in part_meshes.items() if float(m.bounds[0][2]) <= asm_min_z + 0.2
        }
        queue = deque(grounded)
        while queue:
            cur = queue.popleft()
            c_min, c_max = part_meshes[cur].bounds
            for other in names:
                if other in grounded:
                    continue
                o_min, o_max = part_meshes[other].bounds
                if _bbox_overlaps(c_min, c_max, o_min, o_max, pad=pad):
                    grounded.add(other)
                    queue.append(other)
        for name in names:
            if name not in grounded:
                p_min_z = float(part_meshes[name].bounds[0][2])
                issues.append(
                    LintIssue(
                        code="floating_part",
                        severity="error",
                        part=name,
                        message=(
                            f"Part {name!r} (min_z = {p_min_z:.2f} mm) is not connected to the "
                            "build plate or any grounded part."
                        ),
                        metric={"min_z_mm": round(p_min_z, 3)},
                    )
                )

    total_bed_contact = 0.0
    total_overhang_area = 0.0
    min_walls: list[float] = []

    for name, mesh in part_meshes.items():
        watertight = bool(mesh.is_watertight)
        is_vol = bool(mesh.is_volume)
        body_count = _count_shell_bodies(mesh)

        if not watertight or not is_vol:
            issues.append(
                LintIssue(
                    code="not_watertight",
                    severity="error",
                    part=name,
                    message=(
                        f"Part {name!r} is non-manifold or not watertight "
                        f"(watertight={watertight}, is_volume={is_vol})."
                    ),
                )
            )

        if body_count > 1:
            issues.append(
                LintIssue(
                    code="floating_bodies",
                    severity="error",
                    part=name,
                    message=(
                        f"Part {name!r} contains {body_count} disconnected shell bodies; "
                        "merge or split into separate named parts."
                    ),
                    metric={"body_count": body_count},
                )
            )

        bed_area, overhang_area, max_oh = _compute_part_overhangs(
            name, mesh, part_meshes, asm_min_z, profile.max_overhang_deg
        )
        total_bed_contact += bed_area
        total_overhang_area += overhang_area

        est_wall = _estimate_min_wall_thickness(mesh)
        if est_wall is not None:
            min_walls.append(est_wall)
            if est_wall < profile.min_wall_mm:
                issues.append(
                    LintIssue(
                        code="thin_wall",
                        severity="error",
                        part=name,
                        message=(
                            f"Part {name!r} estimated minimum wall thickness ({est_wall:.2f} mm) "
                            f"is thinner than profile minimum ({profile.min_wall_mm:.2f} mm)."
                        ),
                        metric={
                            "estimated_min_wall_mm": round(est_wall, 3),
                            "min_wall_mm": profile.min_wall_mm,
                        },
                    )
                )

        bmin, bmax = mesh.bounds
        size = bmax - bmin
        part_metrics.append(
            PartMetrics(
                name=name,
                watertight=watertight,
                is_volume=is_vol,
                body_count=body_count,
                bounds_min=[round(float(x), 4) for x in bmin],
                bounds_max=[round(float(x), 4) for x in bmax],
                size_mm=[round(float(x), 4) for x in size],
                volume_mm3=round(float(abs(mesh.volume)), 4),
                overhang_area_mm2=round(overhang_area, 3),
                max_overhang_deg=round(max_oh, 2),
                estimated_min_wall_mm=round(est_wall, 3) if est_wall is not None else None,
            )
        )

    if total_bed_contact < profile.min_bed_contact_mm2:
        issues.append(
            LintIssue(
                code="low_bed_contact",
                severity="warning",
                message=(
                    f"Total build-plate contact area ({total_bed_contact:.2f} mm^2) is below "
                    f"recommended {profile.min_bed_contact_mm2:.2f} mm^2 (may need brim/raft)."
                ),
                metric={
                    "bed_contact_area_mm2": round(total_bed_contact, 3),
                    "min_bed_contact_mm2": profile.min_bed_contact_mm2,
                },
            )
        )

    if total_overhang_area > profile.overhang_area_error_mm2:
        issues.append(
            LintIssue(
                code="overhang_exceeds_limit",
                severity="error",
                message=(
                    f"Unsupported overhang area > {profile.max_overhang_deg:.1f} deg is "
                    f"{total_overhang_area:.2f} mm^2 "
                    f"(limit {profile.overhang_area_error_mm2:.2f} mm^2)."
                ),
                metric={
                    "overhang_area_mm2": round(total_overhang_area, 3),
                    "max_overhang_deg": profile.max_overhang_deg,
                },
            )
        )
    elif total_overhang_area > profile.overhang_area_warn_mm2:
        issues.append(
            LintIssue(
                code="overhang_exceeds_limit",
                severity="warning",
                message=(
                    f"Minor unsupported overhang area > {profile.max_overhang_deg:.1f} deg is "
                    f"{total_overhang_area:.2f} mm^2 "
                    f"(warning threshold {profile.overhang_area_warn_mm2:.2f} mm^2)."
                ),
                metric={
                    "overhang_area_mm2": round(total_overhang_area, 3),
                    "max_overhang_deg": profile.max_overhang_deg,
                },
            )
        )

    error_count = sum(1 for item in issues if item.severity == "error")
    warning_count = sum(1 for item in issues if item.severity == "warning")
    overall_min_wall = min(min_walls) if min_walls else None

    return LintReport(
        passed=(error_count == 0),
        error_count=error_count,
        warning_count=warning_count,
        assembly_bounds_min=[round(float(x), 4) for x in asm_min],
        assembly_bounds_max=[round(float(x), 4) for x in asm_max],
        assembly_size_mm=[round(float(x), 4) for x in asm_size],
        bed_contact_area_mm2=round(total_bed_contact, 3),
        overhang_area_mm2=round(total_overhang_area, 3),
        estimated_min_wall_mm=round(overall_min_wall, 3) if overall_min_wall is not None else None,
        issues=issues,
        parts=part_metrics,
    )
