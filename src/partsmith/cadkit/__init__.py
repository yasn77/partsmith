"""cadkit micro-DSL: constrained ~20-function CAD API on build123d & manifold3d."""

from partsmith.cadkit.compose import (
    add,
    assemble,
    cut,
    intersect,
    mirror,
    pattern_linear,
    pattern_polar,
    place,
)
from partsmith.cadkit.features import (
    HEATSET_INSERTS,
    chamfer_base,
    chamfer_edges,
    counterbore,
    fillet_edges,
    heatset_boss,
    hole,
    shell,
)
from partsmith.cadkit.mesh_bridge import import_mesh, mesh_boolean
from partsmith.cadkit.primitives import (
    box,
    cone,
    cylinder,
    revolve,
    sketch_extrude,
    sphere,
)
from partsmith.cadkit.types import PART_PALETTE, CadAssembly, CadKitError, CadPart

__all__ = [
    "HEATSET_INSERTS",
    "PART_PALETTE",
    "CadAssembly",
    "CadKitError",
    "CadPart",
    "add",
    "assemble",
    "box",
    "chamfer_base",
    "chamfer_edges",
    "cone",
    "counterbore",
    "cut",
    "cylinder",
    "fillet_edges",
    "heatset_boss",
    "hole",
    "import_mesh",
    "intersect",
    "mesh_boolean",
    "mirror",
    "pattern_linear",
    "pattern_polar",
    "place",
    "revolve",
    "shell",
    "sketch_extrude",
    "sphere",
]
