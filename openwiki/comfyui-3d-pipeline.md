---
type: "Reference"
title: "ComfyUI Modular 3D Pipeline"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T00:05:25.517Z
sources:
  - id: openwiki-source-bc5dbb25ab12869dcf51b209
    resource: repo://src/partsmith/comfy/client.py
  - id: openwiki-source-1c8cfa283f747ec53abdade5
    resource: repo://src/partsmith/comfy/pipeline.py
  - id: openwiki-source-d22f0577c9ddc768d9a75c4a
    resource: repo://src/partsmith/comfy/registry.py
  - id: openwiki-source-2f02a9aec92fea0124c8439d
    resource: repo://templates/comfy/README.md
generated: { by: "antigravity", at: "2026-12-05T00:05:25.517Z" }
---

# ComfyUI Modular 3D Pipeline

`partsmith.comfy` (`src/partsmith/comfy/`) provides direct HTTP communication with a ComfyUI server (`http://127.0.0.1:8188` default, configurable for LAN GPU hosts) using modular, parameterized per-stage workflow JSON templates.

---

## Modular Stage Design

Because local 3D diffusion models (Hunyuan3D 2.1, TRELLIS.2 Int8) are Image-to-3D and compete for VRAM on a 12 GB card (`cuda:1`), `partsmith` splits generation into discrete stages and invokes `POST /free` (`{"unload_models": true, "free_memory": true}`) between stages:

1. **Stage 1 (`stage1_concept_image`):** Text prompt -> isolated single-object white-background concept image (`out/concept.png`), skipped when `--ref-image` is supplied.
2. **Optional Stage 1b (`stage1b_multiview`):** Reference/concept image -> multi-angle turnaround views (`out/multiview_*.png`).
3. **Stage 2 (`stage2_hunyuan3d_v2_1` or `stage2_trellis2_int8`):** Image -> 3D mesh generation followed by ComfyUI's built-in watertight cleanup chain (`WeldVertices` -> `FillHoles` -> `RemeshMesh` -> `DecimateMesh` -> `MeshToFile3D` -> `SaveGLB`).

---

## Components

- **`ComfyTemplateRegistry` (`src/partsmith/comfy/registry.py`):** Loads `<name>.json` + `<name>.meta.json` pairs from `templates/comfy/`, validates output nodes and parameter bindings (`[node_id, input_key]`), and renders deep-copied workflows via `render_workflow(name, params)`.
- **`ComfyClient` (`src/partsmith/comfy/client.py`):** Wraps ComfyUI's REST routes (`GET /system_stats`, `GET /object_info/{node_class}`, `POST /upload/image`, `POST /prompt`, polling `GET /history/{prompt_id}`, `GET /view`, and `POST /free`). Supports keyless local servers as well as authenticated remote/cloud endpoints via `api_key` + `auth_type` (`"bearer"`, `"x-api-key"`, or `"basic"`), optional `org_api_key` injected as `extra_data.api_key_comfy_org` in `POST /prompt`, and `check_health()` diagnostics for HTTP 401/403 authentication failures.
- **`run_modular_3d_pipeline` (`src/partsmith/comfy/pipeline.py`):** Coordinates Stage 1 -> `/free` -> optional Stage 1b -> `/free` -> Stage 2 -> `/free`, extracting output items (`images`/`3d`/`meshes`/`mesh`/`files`) and returning `ComfyStageResult`.
- **Hybrid CAD Integration:** For `organic_comfy` routes, the orchestrator wraps the downloaded mesh with `cadkit.import_mesh`; for `hybrid` routes, the coder integrates it with parametric mounts using `cadkit.mesh_boolean` (`manifold3d`).

See [templates/comfy/README.md](../templates/comfy/README.md) for instructions on adding custom workflow templates.
