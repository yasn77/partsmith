"""cadkit prompt cheatsheet and stateless LLM code generation / repair / edit helpers."""

from __future__ import annotations

import json

from partsmith.config import PrinterProfile
from partsmith.llm.client import OpenAICompatClient, extract_python_code

CADKIT_CHEATSHEET = """\
# cadkit Micro-DSL Reference (mm, Z-up, build plate at z = 0)
#
# SANDBOX & STRUCTURE RULES:
# - Only allowed imports: `cadkit` (or `from cadkit import ...`), `math`, `numpy` (pre-bound `np`).
# - Forbidden: os, sys, pathlib, open, eval, exec, getattr, dunder attributes (`__...__`).
# - Always define a top-level literal dictionary `PARAMS = {...}` (numbers/strings/bools only).
# - Always define `def build(p): ... return assemble(...)` returning a CadAssembly or CadPart.
# - Every CadPart must have a unique descriptive `name` (propagated to .label, .3mf, legend).
# - All primitives start centered in X/Y with bottom resting on z = 0. Keep walls >= min_wall_mm.
#
# PRIMITIVES (all start resting on z = 0, centered X/Y):
# - box(name: str, w: float, d: float, h: float) -> CadPart
# - cylinder(name: str, r: float, h: float) -> CadPart
# - cone(name: str, r1: float, r2: float, h: float) -> CadPart
# - sphere(name: str, r: float) -> CadPart
# - sketch_extrude(name: str, points: Sequence[tuple[float, float]], h: float) -> CadPart
#     Extrudes closed 2D [(x, y), ...] tuples only (no Z) upward along +Z from z = 0 to z = h.
# - revolve(name: str, profile_points: Sequence[tuple[float, float]],
#           angle: float = 360.0) -> CadPart
#     Revolves 2D [(r, z), ...] profile (r >= 0) around Z axis.
#
# 3D-PRINTING MECHANICAL FEATURES:
# - hole(part: CadPart, face: str, dia: float, depth: float | None = None,
#        pos: tuple[float, float] = (0.0, 0.0), teardrop: bool = False) -> CadPart
#     face: "+Z"|"top", "-Z"|"bottom", "+X"|"right", "-X"|"left", "+Y"|"back", "-Y"|"front".
#     pos=(u, v) offsets from face center (on side faces, v is Z offset).
#     ALWAYS set teardrop=True for horizontal holes on +X/-X/+Y/-Y faces to prevent >45deg overhang!
# - counterbore(part: CadPart, face: str, bore_d: float, bore_depth: float, hole_d: float,
#               depth: float | None = None, pos: tuple[float, float] = (0.0, 0.0)) -> CadPart
# - heatset_boss(name: str, m_size: str = "M3", h: float = 6.0, *,
#                od: float | None = None, hole_depth: float | None = None) -> CadPart
#     m_size in {"M2", "M2.5", "M3", "M4", "M5"}. Rests on z = 0.
# - fillet_edges(part: CadPart, axis: str | None = None, r: float = 1.0,
#                selector: str = "all") -> CadPart
#     axis: "X"|"Y"|"Z"|None; selector: "all"|"top"|"bottom". Keep r < wall thickness / 2.
# - chamfer_edges(part: CadPart, axis: str | None = None, r: float = 0.6,
#                 selector: str = "all") -> CadPart
#     45-deg printable chamfer; prefer over fillet_edges if OpenCascade fillet fails.
# - chamfer_base(part: CadPart, r: float = 0.4) -> CadPart
#     Elephant's-foot compensation chamfer on bottom z = min_z edges.
# - shell(part: CadPart, open_faces: str | Sequence[str] = "+Z", thickness: float = 2.0) -> CadPart
#     Hollows solid inward; ALWAYS apply shell() BEFORE small fillets or chamfers.
#
# PLACEMENT, PATTERNS & BOOLEANS:
# - place(part: CadPart, x: float = 0.0, y: float = 0.0, z: float = 0.0,
#         rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> CadPart
#     Rotates around local (0, 0, 0) FIRST, then translates to (x, y, z) (Euler XYZ deg).
#     Use part.bounds, part.size, part.center to stack parts flush without floating gaps!
# - mirror(part: CadPart, plane: str = "YZ", offset: float = 0.0,
#          name: str | None = None) -> CadPart
# - pattern_linear(part: CadPart, axis: str = "X", count: int = 2,
#                  spacing: float = 10.0, centered: bool = False) -> list[CadPart]
# - pattern_polar(part: CadPart, count: int = 4, radius: float = 10.0,
#                 axis: str = "Z", start_angle: float = 0.0) -> list[CadPart]
# - add(a: CadPart, b: CadPart | Sequence[CadPart], name: str | None = None) -> CadPart
#     Unions/joins solids a and b together.
# - cut(a: CadPart, b: CadPart | Sequence[CadPart], name: str | None = None) -> CadPart
#     Subtracts b from a (ALWAYS use cut(), never add(), for pockets, bores, and slots).
# - intersect(a: CadPart, b: CadPart | Sequence[CadPart], name: str | None = None) -> CadPart
# - assemble(*parts: CadPart | Sequence[CadPart], name: str = "assembly") -> CadAssembly
#
# MESH BRIDGE (HYBRID ORGANIC + CAD):
# - import_mesh(name: str, path: str, *, scale: float = 1.0, target_height_mm: float | None = None,
#               up_axis: str = "Z", ground: bool = True) -> CadPart
# - mesh_boolean(a: CadPart, b: CadPart | Sequence[CadPart], *,
#                op: str = "union", name: str | None = None) -> CadPart
#     op in {"union", "difference", "intersection"} using manifold3d watertight booleans.
#
# MINIMAL EXAMPLE:
#   from cadkit import box, hole, heatset_boss, chamfer_base, place, assemble
#   PARAMS = {"width": 60.0, "depth": 40.0, "base_h": 4.0, "boss_h": 8.0}
#   def build(p):
#       base = chamfer_base(box("base_plate", p["width"], p["depth"], p["base_h"]), r=0.4)
#       base = hole(base, "+Z", dia=4.5, pos=(-20.0, 0.0))
#       boss = place(heatset_boss("mount_boss", "M3", h=p["boss_h"]), x=20.0, z=p["base_h"])
#       return assemble(base, boss, name="mount_assembly")"""


def _format_printer_constraints(profile: PrinterProfile) -> str:
    return (
        f"Printer profile '{profile.name}': nozzle={profile.nozzle_mm} mm, "
        f"layer_height={profile.layer_height_mm} mm, min_wall={profile.min_wall_mm} mm, "
        f"max_overhang={profile.max_overhang_deg} deg, clearance={profile.clearance_mm} mm, "
        f"build_volume={profile.bed_x_mm} x {profile.bed_y_mm} x {profile.bed_z_mm} mm, "
        f"min_bed_contact={profile.min_bed_contact_mm2} mm^2."
    )


def generate_model_script(
    client: OpenAICompatClient,
    model: str,
    spec: str,
    recipes: list[tuple[str, str]],
    printer_profile: PrinterProfile,
    *,
    organic_mesh_path: str | None = None,
) -> str:
    """Generate a new parametric or hybrid cadkit model.py script from a design spec."""
    system_prompt = (
        f"{CADKIT_CHEATSHEET}\n\n"
        "Output ONLY valid, self-contained Python code for model.py inside a ```python block "
        "or plain Python text. Do not include commentary outside the code."
    )

    recipe_sections: list[str] = []
    for recipe_name, recipe_code in recipes:
        recipe_sections.append(f"### Recipe: {recipe_name}\n```python\n{recipe_code.strip()}\n```")
    recipes_text = "\n\n".join(recipe_sections) if recipe_sections else "(none)"

    hybrid_note = ""
    if organic_mesh_path:
        hybrid_note = (
            f"\nOrganic mesh asset path: {organic_mesh_path!r}\n"
            "Load this mesh with import_mesh(...) (ground=True) and integrate it cleanly "
            "with your parametric CAD parts using assemble(...) or mesh_boolean(...)."
        )

    user_prompt = (
        f"Design specification:\n{spec.strip()}\n\n"
        f"{_format_printer_constraints(printer_profile)}"
        f"{hybrid_note}\n\n"
        f"Reference cadkit recipes:\n{recipes_text}"
    )

    raw = client.chat_text(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return extract_python_code(raw)


def fix_model_script(
    client: OpenAICompatClient,
    model: str,
    current_code: str,
    directive: str,
    error_context: str = "",
) -> str:
    """Apply a stateless targeted repair directive to current model.py code."""
    system_prompt = (
        f"{CADKIT_CHEATSHEET}\n\n"
        "You are repairing a failing cadkit model.py script in a single stateless pass.\n"
        "Apply the exact directive while preserving top-level PARAMS = {...}, "
        "def build(p): return assemble(...), and unique part names.\n"
        "Output ONLY the complete corrected Python script."
    )

    err_section = f"\nError context:\n{error_context.strip()}\n" if error_context.strip() else ""
    user_prompt = (
        f"Directive:\n{directive.strip()}\n"
        f"{err_section}\n"
        f"Current model.py:\n```python\n{current_code.strip()}\n```"
    )

    raw = client.chat_text(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return extract_python_code(raw)


def edit_model_script(
    client: OpenAICompatClient,
    model: str,
    current_code: str,
    instruction: str,
    part_names: list[str],
    printer_profile: PrinterProfile,
) -> str:
    """Apply a structural user edit instruction to an existing cadkit model.py script."""
    system_prompt = (
        f"{CADKIT_CHEATSHEET}\n\n"
        "You are modifying an existing cadkit model.py script according to a user instruction.\n"
        "Keep top-level PARAMS = {...}, def build(p): return assemble(...), and existing "
        "named parts unless the instruction adds/renames/removes parts.\n"
        "Output ONLY the complete updated Python script."
    )

    user_prompt = (
        f"Edit instruction: {instruction.strip()}\n"
        f"Existing named parts: {json.dumps(part_names)}\n"
        f"{_format_printer_constraints(printer_profile)}\n\n"
        f"Current model.py:\n```python\n{current_code.strip()}\n```"
    )

    raw = client.chat_text(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return extract_python_code(raw)
