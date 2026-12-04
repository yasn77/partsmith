# `partsmith` ComfyUI Workflow Template Registry

This directory stores pre-baked, modular ComfyUI API workflow templates and their parameter manifests.
`partsmith.comfy.ComfyTemplateRegistry` automatically discovers every paired `<name>.json` + `<name>.meta.json` in this directory so local LLMs only select template names and structured parameters—never raw node graphs.

---

## Modular 2-Stage Pipeline & `/free` VRAM Management

Local Image-to-3D diffusion pipelines (Hunyuan3D 2.1, TRELLIS.2 Int8) and 2D concept generators each consume ~6–10 GB of VRAM. On a 12 GB GPU (`cuda:1`), running them inside a single monolithic graph risks out-of-memory errors and hides intermediate results.

`partsmith` splits organic 3D generation into modular stages and calls `POST /free` (`{"unload_models": true, "free_memory": true}`) between every stage:

```text
Text Prompt ──► Stage 1 (concept_image) ──► concept.png ──► POST /free
                                                                │
      ┌─────────────────────────────────────────────────────────┘
      ▼
[Optional] Stage 1b (multiview) ──► multiview_*.png ──► POST /free
                                                            │
      ┌─────────────────────────────────────────────────────┘
      ▼
Stage 2 (image_to_3d + cleanup) ──► comfy_<template>.glb ──► POST /free
```

- **Text-driven:** Runs Stage 1 (with white-background isolated object framing), unloads VRAM via `/free`, optionally runs Stage 1b multi-angle turnaround + `/free`, then uploads `concept.png` to Stage 2 and runs `/free` again.
- **Reference-image-driven (`--ref-image`):** Skips Stage 1 and uploads the user-supplied image directly into Stage 1b (if enabled) and Stage 2.

---

## Bundled Templates

| Template | Stage | Output | Parameters |
| :--- | :--- | :--- | :--- |
| `stage1_concept_image` | `concept_image` | `image` | `prompt`, `checkpoint`, `seed`, `steps`, `width`, `height` |
| `stage1b_multiview` | `multiview` | `image` | `image`, `prompt`, `seed` |
| `stage2_hunyuan3d_v2_1` | `image_to_3d` | `mesh` | `image`, `checkpoint`, `seed`, `target_faces` |
| `stage2_trellis2_int8` | `image_to_3d` | `mesh` | `image`, `checkpoint`, `seed`, `target_faces` |

### Built-In Stage 2 Watertight Mesh Cleanup

Both Stage 2 templates wire the raw generator output through ComfyUI's built-in mesh repair nodes before export:

```text
LoadImage ─► 3D Generator ─► WeldVertices ─► FillHoles ─► RemeshMesh ─► DecimateMesh ─► MeshToFile3D ─► SaveGLB
```

This ensures downloaded `.glb` meshes are welded, hole-filled, manifold-remeshed, and decimated to `target_faces` before entering `cadkit.import_mesh()` or Gate 1 linting.

---

## Extending the Registry with Custom Templates

To add a new workflow (for example, `stage2_pixal3d`):

1. **Export the workflow in ComfyUI API format:**
   - Enable **Dev Mode Options** in ComfyUI Settings.
   - Click **Save (API Format)** and save the JSON as `templates/comfy/<name>.json`.
2. **Create the paired `<name>.meta.json` manifest:**
   - Describe the stage, output node, optional model loader metadata (for `/object_info` checkpoint inspection), and parameter bindings mapping `param_name -> [node_id, input_key]`.

### `.meta.json` Schema

```json
{
  "name": "stage2_pixal3d",
  "stage": "image_to_3d",
  "description": "Custom Pixal3D Image-to-3D workflow with mesh cleanup.",
  "model_loader_node": "CheckpointLoaderSimple",
  "model_input_field": "ckpt_name",
  "output_node_id": "10",
  "output_kind": "mesh",
  "parameters": {
    "image": ["1", "image"],
    "checkpoint": ["2", "ckpt_name"],
    "seed": ["4", "seed"],
    "target_faces": ["8", "target_face_count"]
  }
}
```

- `stage`: `"concept_image"`, `"multiview"`, or `"image_to_3d"`.
- `output_node_id`: Node ID in `<name>.json` whose ComfyUI `/history/{prompt_id}` entry holds the output image or mesh artifact.
- `output_kind`: `"image"` or `"mesh"`.
- `model_loader_node` / `model_input_field`: Optional loader node class and field queried via `GET /object_info/{node_class}` to list installed checkpoints.
- `parameters`: Maps high-level parameter names to `[node_id, input_key]` inside `<name>.json`. Any `None` or unmapped parameters passed to `render_workflow()` leave the template's baked default untouched.
