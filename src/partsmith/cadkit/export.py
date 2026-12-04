"""Export CadAssembly artifacts (.3mf, .step, .stl, and per-part cached STLs)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import trimesh
from build123d import Compound, Mesher, Unit, export_step

from partsmith.cadkit.types import CadAssembly, CadKitError


@dataclass
class PartExportRecord:
    """Serialized summary for one named part in an exported assembly."""

    name: str
    color: str
    kind: str
    bounds_min: list[float]
    bounds_max: list[float]
    size_mm: list[float]
    volume_mm3: float
    stl_path: str


@dataclass
class ExportResult:
    """Paths and per-part metadata produced by export_assembly."""

    threemf_path: str
    step_path: str | None
    stl_path: str
    parts_dir: str
    parts: list[PartExportRecord]


def _export_3mf_scene(part_meshes: dict[str, trimesh.Trimesh], out_path: Path) -> None:
    """Export named parts to 3MF via trimesh.Scene (preserving object names in XML)."""
    scene = trimesh.Scene()
    for part_name, mesh in part_meshes.items():
        scene.add_geometry(mesh, node_name=part_name, geom_name=part_name)
    scene.export(str(out_path), file_type="3mf")


def export_assembly(
    assembly: CadAssembly,
    out_dir: Path,
    stem: str,
    *,
    tolerance: float = 0.05,
) -> ExportResult:
    """Export assembly to .3mf (named parts), .step (if B-Rep present), and STL files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    colors = assembly.part_colors()
    part_meshes: dict[str, trimesh.Trimesh] = {}
    records: list[PartExportRecord] = []

    for part in assembly.parts:
        mesh = part.to_trimesh(tolerance=tolerance)
        part_meshes[part.name] = mesh

        part_stl = parts_dir / f"{part.name}.stl"
        mesh.export(str(part_stl))

        bmin, bmax = part.bounds
        records.append(
            PartExportRecord(
                name=part.name,
                color=colors[part.name],
                kind=part.kind,
                bounds_min=[round(v, 4) for v in bmin],
                bounds_max=[round(v, 4) for v in bmax],
                size_mm=[round(v, 4) for v in part.size],
                volume_mm3=round(part.volume, 4),
                stl_path=str(part_stl),
            )
        )

    # Combined STL
    stl_path = out_dir / f"{stem}.stl"
    combined = (
        next(iter(part_meshes.values()))
        if len(part_meshes) == 1
        else trimesh.util.concatenate(list(part_meshes.values()))
    )
    combined.export(str(stl_path))

    # Named multi-part 3MF
    threemf_path = out_dir / f"{stem}.3mf"
    if assembly.has_only_brep():
        try:
            mesher = Mesher(unit=Unit.MM)
            for part in assembly.parts:
                part.shape.label = part.name
                mesher.add_shape(part.shape, part_number=part.name)
            mesher.write(str(threemf_path))
        except Exception:
            _export_3mf_scene(part_meshes, threemf_path)
    else:
        _export_3mf_scene(part_meshes, threemf_path)

    if not threemf_path.is_file():
        raise CadKitError(f"Failed to write 3MF output at {threemf_path}.")

    # STEP export for B-Rep components
    brep_shapes = [p.shape for p in assembly.parts if p.kind == "brep"]
    step_path_str: str | None = None
    if brep_shapes:
        step_path = out_dir / f"{stem}.step"
        target_shape = brep_shapes[0] if len(brep_shapes) == 1 else Compound(children=brep_shapes)
        export_step(target_shape, str(step_path))
        step_path_str = str(step_path)

    # Persist lightweight color/order metadata for fast `partsmith check` / render without rebuild
    meta_path = out_dir / "parts_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "assembly_name": assembly.name,
                "parts": [
                    {"name": r.name, "color": r.color, "stl_path": r.stl_path} for r in records
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return ExportResult(
        threemf_path=str(threemf_path),
        step_path=step_path_str,
        stl_path=str(stl_path),
        parts_dir=str(parts_dir),
        parts=records,
    )
