---
type: "Reference"
title: "`cadkit` Micro-DSL & Isolated Sandbox"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T02:38:50.074Z
sources:
  - id: openwiki-source-a4ce582c33bb801513cf89c7
    resource: repo://src/partsmith/cadkit/_worker.py
  - id: openwiki-source-f584a81b1bc307e2acbcca7a
    resource: repo://src/partsmith/cadkit/compose.py
  - id: openwiki-source-a99ea0814b8407764cb181bb
    resource: repo://src/partsmith/cadkit/export.py
  - id: openwiki-source-9f9997ec427fb8851e221828
    resource: repo://src/partsmith/cadkit/mesh_bridge.py
  - id: openwiki-source-9b5f29a39e80e00ca6ec52cb
    resource: repo://src/partsmith/cadkit/primitives.py
  - id: openwiki-source-54f50cdef6cd6e24e2cf4fcc
    resource: repo://src/partsmith/cadkit/sandbox.py
  - id: openwiki-source-af74ed152e063b99944a1729
    resource: repo://src/partsmith/cadkit/types.py
  - id: openwiki-source-e5bcafffd754b6fbe73dbb36
    resource: repo://src/partsmith/cadkit/viewer.py
generated: { by: "antigravity", at: "2026-12-05T02:38:50.074Z" }
---

# `cadkit` Micro-DSL & Isolated Sandbox

`cadkit` (`src/partsmith/cadkit/`) is `partsmith`'s constrained parametric CAD layer built on top of `build123d` (OpenCascade B-Rep) and `trimesh` / `manifold3d` mesh booleans. All geometry uses **millimeters (`mm`)**, **Z-up**, and a **`z = 0` build plate**.

---

## Core Types & Naming Guarantees

Defined in `src/partsmith/cadkit/types.py`:

- **`CadPart`:** Wraps either a `build123d` B-Rep shape (`kind == "brep"`) or a `trimesh.Trimesh` (`kind == "mesh"`). Enforces a non-empty `name` synced to `shape.label`, exposes `.bounds`, `.size`, `.center`, `.volume`, and `.to_trimesh(tolerance=0.05)`.
- **`CadAssembly`:** Holds one or more uniquely named `CadPart` objects and assigns deterministic hex colors from `PART_PALETTE`. Duplicate part names or empty assemblies raise `CadKitError`.

---

## Micro-DSL Surface (`partsmith.cadkit`)

### Primitives (`src/partsmith/cadkit/primitives.py`)

All primitives center in X/Y and rest at `z = 0` by default:

- `box(name, w, d, h)`
- `cylinder(name, r, h)`
- `cone(name, r1, r2, h)`
- `sphere(name, r)`
- `sketch_extrude(name, points, h)`
- `revolve(name, profile_points, angle=360.0)` (uses `build123d.revolve(..., revolution_arc=angle)`)

### 3D-Printing Features (`src/partsmith/cadkit/features.py`)

- `heatset_boss(name, m_size="M3", h=6.0, od=None, hole_depth=None)` — built-in `HEATSET_INSERTS` lookup for `M2`, `M2.5`, `M3`, `M4`, `M5`.
- `hole(part, face, dia, depth=None, pos=(0.0, 0.0), teardrop=False)` — supports `+Z`/`-Z`/`+X`/`-X`/`+Y`/`-Y` and aliases; when `teardrop=True` on horizontal faces, creates a 45-degree peaked teardrop cutter pointing along `+Z`.
- `counterbore(part, face, bore_d, bore_depth, hole_d, depth=None, pos=(0.0, 0.0))`
- `fillet_edges(part, axis=None, r=1.0, selector="all")`
- `chamfer_edges(part, axis=None, r=0.6, selector="all")`
- `chamfer_base(part, r=0.4)` — elephant's-foot compensation chamfer along `min_z` edges.
- `shell(part, open_faces="+Z", thickness=2.0)` — inward shelling via `build123d.offset(..., amount=-thickness, openings=...)` with `Kind.ARC` and `Kind.INTERSECTION` fallback.

### Composition & Hybrid Mesh Bridge (`compose.py`, `mesh_bridge.py`)

- `place(part, x=0, y=0, z=0, rx=0, ry=0, rz=0)` and `mirror(part, plane="YZ", offset=0, name=None)`
- `pattern_linear(part, axis="X", count=2, spacing=10.0, centered=False)` and `pattern_polar(part, count=4, radius=10.0, axis="Z", start_angle=0.0)`
- `add(a, b, name=None)`, `cut(a, b, name=None)`, `intersect(a, b, name=None)` — performs B-Rep booleans when all operands are B-Rep and automatically delegates to `manifold3d` via `mesh_boolean` if any operand is mesh-backed.
- `import_mesh(name, path, scale=1.0, target_height_mm=None, up_axis="Z", ground=True)` and `mesh_boolean(a, b, op="union", name=None)`.
- `shape_to_trimesh` merges tessellated vertices (`digits_vertex=5`), removes degenerate/duplicate faces, fixes normals, and falls back to an OCP STL export if needed for watertightness.

---

## Export & Live Viewer (`export.py`, `viewer.py`)

- `export_assembly(assembly, out_dir, stem)` writes:
  - `<stem>.3mf` with preserved per-part labels (via `build123d.Mesher(unit=Unit.MM)` for pure B-Rep assemblies or `trimesh.Scene` for hybrid/mesh assemblies)
  - `<stem>.step` when B-Rep shapes are present
  - `<stem>.stl`, per-part STLs in `out/parts/<name>.stl`, and `out/parts_meta.json`
- `push_to_viewer(assembly, host="127.0.0.1", port=3939)` checks TCP reachability (`0.3s` timeout), loads `_load_viewer_api()` preferring standalone `ocp_viewer` with `ocp_vscode` fallback, calls `set_port(port, host=host)` when supported by the viewer signature, and streams named colored B-Rep shapes while returning `ViewerStatus(..., url=f"http://{host}:{port}")`.

---

## Isolated Sandbox & `PARAMS` AST Tools (`sandbox.py`, `_worker.py`)

- `validate_script_ast(source, require_params=False)` restricts imports to `{"cadkit", "partsmith", "math", "numpy"}`, blocks dangerous calls/names (`eval`, `exec`, `open`, `getattr`, `__import__`, etc.) and `__dunder__` attributes, and optionally requires a literal top-level `PARAMS = {...}` dictionary.
- `extract_params(source)` and `patch_params_ast(source, updates, allow_new=False)` read and safely rewrite `PARAMS` entries without modifying geometry code.
- `execute_model_script(...)` spawns `python -m partsmith.cadkit._worker` in an isolated subprocess with restricted `__builtins__` and a hard timeout (`30s` default).
