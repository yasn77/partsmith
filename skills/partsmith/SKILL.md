---
name: partsmith
description: Design, modify, build, inspect, and validate 3D-printable functional, organic, and hybrid CAD parts via the local partsmith CLI (cadkit parametric Code-CAD, modular ComfyUI 3D mesh generation, deterministic Gate 1 geometry linting, and Gate 2 Vision critique). Use whenever a user asks to create, edit, check, convert, or prepare a 3D-printable part, enclosure, bracket, mount, adapter, organizer, figurine, or hybrid STL/STEP/3MF assembly.
---

# `partsmith` — Local-First 3D Printing Design Skill

`partsmith` executes the full local CAD/mesh generation, verification, repair, export, and viewer workflow so you keep frontier-token usage near zero.

---

## 1. Role of the Outer Harness (Lead Engineer)

Act as **Lead Engineer**, not CAD coder:

- **Do not** hand-write raw `build123d`, `CadQuery`, OpenSCAD, or ComfyUI node JSON in the outer harness, and **do not** burn frontier tokens iterating turn-by-turn on geometry code.
- **Do** translate casual user requests into concrete, millimeter-accurate engineering specifications (overall dimensions, wall thicknesses, mounting hardware, clearances, overhang constraints, and explicit named sub-parts) and run a **single `partsmith` CLI command**.
- **Preserve exact part `.label` names** when forwarding user feedback to `partsmith edit` (e.g., *"Increase `top_clip` wall thickness by 1.5 mm while keeping `base_plate` width unchanged"*).
- Let the local `partsmith` engine handle System-1 routing, Recipe RAG / ComfyUI execution, configured OpenAI-compatible `cadkit` code generation, Gate 1 math linting (`~10 ms`), bounded stateless error triage (max 3 Gate-1 retries), 2×2 contact sheet rendering, Gate 2 local Vision critique (max 2 retries), `.3mf`/`.step`/`.stl` exports, live `ocp_vscode` push, and JSONL telemetry.

---

## 2. Complete CLI Reference

All 7 `partsmith` subcommands emit machine-readable JSON on `stdout` and progress/diagnostics on `stderr`:

| Command | Usage & Key Flags | Purpose |
| :--- | :--- | :--- |
| `new` | `partsmith new <dir> --spec "<spec>" [--ref-image <path>] [--llm <model>] [--decision-llm <model>] [--triage-llm <model>] [--vision-llm <model>] [--comfy <template>] [--profile <name_or_toml>] [--no-vision] [--no-viewer] [--config <toml>]` | Run full System-1 router → generation (`cadkit` / ComfyUI / hybrid) → Gate 1 → Gate 2 → Gate 3 pipeline into `<dir>`. |
| `edit` | `partsmith edit <dir> --instruction "<change>" [--llm <model>] [--decision-llm <model>] [--triage-llm <model>] [--vision-llm <model>] [--profile <name_or_toml>] [--no-vision] [--no-viewer] [--config <toml>]` | Patch existing `<dir>/model.py` (via typed AST `PARAMS` diff or stateless coder edit), snapshot to `history/`, re-lint, re-verify, and refresh viewer. |
| `build` | `partsmith build <dir> [--profile <name_or_toml>] [--no-viewer] [--config <toml>]` | Execute `<dir>/model.py` directly in the isolated sandbox (`30 s` timeout), run Gate 1 linter, render `out/preview_4view.png`, export artifacts, and push to `ocp_vscode` (use after manual edits). |
| `check` | `partsmith check <dir> [--profile <name_or_toml>] [--vision] [--decision-llm <model>] [--vision-llm <model>] [--spec "<spec>"] [--config <toml>]` | Run Gate 1 deterministic checks (and Gate 2 Vision critic via `vision_model`, `decision_model`, or `coder_model` when `--vision` is passed) on existing `<dir>/out/` meshes without modifying `model.py`. |
| `inspect` | `partsmith inspect <dir>` | Print `<dir>/manifest.json` (named parts, bounding boxes, volumes, exports, viewer status, lint & vision reports) as JSON. |
| `models` | `partsmith models [--config <toml>] [--llm-url <url>] [--decision-url <url>] [--comfy-url <url>]` | Query configured OpenAI LLM endpoint(s), OpenRouter Decisions catalog, and ComfyUI `/object_info` to list available models, vision capabilities, auth status, and 3D checkpoints. |
| `templates` | `partsmith templates` | List available ComfyUI workflow templates (`templates/comfy/`) and verified `cadkit` parametric recipes. |

### Configuration & Preflight

- Run `partsmith models` before a session to confirm OpenAI-compatible LLM, OpenRouter Decision API, and ComfyUI endpoint reachability, authentication status, vision capabilities, and available models/checkpoints without exposing secrets.
- Settings merge in order: `configs/default.toml` → `~/.config/partsmith/config.toml` → `--config <toml>` → `PARTSMITH_*` env vars. Keyless local endpoints (`llama-swap`, Ollama) omit auth headers; keyed OpenAI and ComfyUI endpoints read `*_api_key_env` (e.g., `OPENAI_API_KEY`), `"env:VAR_NAME"`, or `PARTSMITH_*_API_KEY[_ENV]` (`comfy_auth_type` supports `bearer`, `x-api-key`, and `basic`).
- **Decision Models & Fallback Chain:** Configuring `models.decision_model` (e.g., `cloudflare/clef`, `cloudflare/clef-flash`, `typesafe/jev-1.14` via `decision_base_url = "https://openrouter.ai/api/alpha/decisions"` and `OPENROUTER_API_KEY` or `decision_api_key_env`) routes System-1 choices and multimodal Gate 2 checks through OpenRouter's Decisions API. If the decision model is unset, missing its key, or unreachable, `partsmith` warns on `stderr` and falls back to `coder_model`. If the active fallback/vision LLM does not support vision, `partsmith` warns on `stderr` that visual checks are disabled and cleanly skips Gate 2 (`status = "ok"` if Gate 1 passes).

### Key Flags

- `--spec`: Millimeter-accurate functional/visual specification for `partsmith new`.
- `--instruction`: Part-scoped modification request (referencing `.label` names) for `partsmith edit`.
- `--ref-image <path>`: Reference image supplied directly to the ComfyUI Image-to-3D stage.
- `--llm <model>` / `--decision-llm <model>` / `--triage-llm <model>` / `--vision-llm <model>`: Override configured coder, Decision API (`cloudflare/clef`, `typesafe/jev-1.14`), System-1 triage, or Gate 2 Vision models.
- `--comfy <template>`: Override the ComfyUI Stage-2 3D workflow template (e.g., `stage2_hunyuan3d_v2_1`, `stage2_trellis2_int8`; run `partsmith templates` to inspect all stages).
- `--profile <name_or_toml>`: Printer profile name (default `fdm_04mm`) or custom TOML path.
- `--no-vision`: Skip Gate 2 Vision critique even when `vision_model` is configured.
- `--no-viewer`: Skip pushing the assembly to the `ocp_vscode` viewer.
- `--config <toml>`: Explicit TOML configuration file (layered over `configs/default.toml`, `~/.config/partsmith/config.toml`, and `PARTSMITH_*` env vars).

---

## 3. JSON Contract, Exit Codes & Workspace Layout

### Exit Codes

- **`0` — Passed:** Gate 1 passed, and Gate 2 passed or skipped (`--no-vision`, no model configured, or active model lacks vision support with a warning).
- **`2` — Gate 1 or Gate 2 Failure:** Printability checks failed, visual verification failed, or retry caps were reached / escalated. **All generated artifacts (`model.py`, `manifest.json`, `out/preview_4view.png`, and meshes) are still written** so you can inspect diagnostics and run a targeted `partsmith edit`.
- **`1` — Fatal Error:** Missing `model.py`/`manifest.json`, invalid config/profile, AST safety violation, sandbox crash/timeout, or unreachable service.

### Reading `manifest.json` and `out/preview_4view.png`

Each part workspace `<dir>/` contains:

```text
<dir>/
├── spec.json              # Original spec, selected profile, model metadata
├── model.py               # cadkit Python script (source of truth for parametric/hybrid)
├── manifest.json          # Named parts, bounds, volumes, exports, viewer, lint, vision
├── history/               # Timestamped snapshots from prior iterations
└── out/
    ├── <name>.3mf         # Slicer-ready multi-part 3MF preserving .label names
    ├── <name>.step        # B-Rep STEP export (parametric solids)
    ├── <name>.stl         # Triangle mesh export
    └── preview_4view.png  # Color-coded 2x2 contact sheet + legend + 10 mm grid
```

Inspect `stdout` JSON (or `<dir>/manifest.json`) for:
- `status`: `"ok"`, `"lint_failed"`, `"vision_failed"`, or `"error"`.
- `parts`: List of named sub-parts with `name`, bounds/sizes, volumes, and legend `color`.
- `lint`: Gate 1 deterministic report (`passed`, `error_count`, `warning_count`, `bed_contact_area_mm2`, `overhang_area_mm2`, `estimated_min_wall_mm`, `issues`).
- `vision`: Gate 2 verdict (`status`, `matches_spec`, `action`, `issues`, or skip note).
- `viewer`: Whether live push succeeded (`pushed`, `url`, `reason`).

---

## 4. Routing Guidelines (`parametric` vs. `organic_comfy` vs. `hybrid`)

Unless the user specifies an explicit workflow, write a clear `--spec` (and pass `--ref-image` / `--comfy` when appropriate) and let `partsmith`'s upfront System-1 router choose the pipeline:

- **`parametric` (`cadkit`):** Functional and mechanical parts requiring exact dimensions, clearances, brackets, enclosures, mounts, clips, adapters, counterbores, heat-set bosses, or `.step` CAD output.
- **`organic_comfy` (ComfyUI modular 2-stage + `--ref-image`):** Sculpted, artistic, figurine, terrain, or freeform organic meshes. Text specs run modular stages with VRAM clearing (`/free`) between stages (`Concept Image → [optional Multi-Angle Turnaround] → Image-to-3D → WeldVertices → FillHoles → RemeshMesh → DecimateMesh`). Pass `--ref-image <path>` whenever the user supplies a concept image or photo.
- **`hybrid`:** Designs combining an organic form with exact mechanical interfaces (e.g., a sculpted figurine with a parametric magnet pocket or Gridfinity base, or an ergonomic grip with `M3` mounting bosses). Describe both the organic body and exact mounting dimensions in `--spec`; `partsmith` combines the ComfyUI mesh and `cadkit` features using watertight `manifold3d` `mesh_boolean` operations.

---

## 5. 3D-Printing Design Rules (FDM `0.4 mm` Defaults — `fdm_04mm`)

Include these constraints when authoring specs and reviewing results:

- **Units & Coordinate System:** Everything is in **millimeters (`mm`)**, **Z-up**, with the build plate at **`z = 0`**. Default primitives rest on `z = 0` centered in X/Y.
- **Default Printer Profile (`fdm_04mm`):** `0.4 mm` nozzle, `0.2 mm` layer height, `256 × 256 × 256 mm` build volume, minimum `25.0 mm²` bed contact area.
- **Minimum Wall Thickness:** **`1.2 mm`** (`3×` nozzle diameter). Use `>= 1.6 mm`–`2.0 mm` for load-bearing clips, brackets, and bosses.
- **Clearances:** **`0.25 mm`** for sliding / slip fits (profile default); **`0.15 mm`** for tight / press fits.
- **Overhangs & Horizontal Holes:** Keep unsupported overhangs **`<= 45°`** from horizontal (Gate 1 warns above `5.0 mm²` and errors above `25.0 mm²` unsupported area). Require **`teardrop=True`** on horizontal holes (`+X`, `-X`, `+Y`, `-Y`) so the upper arch self-supports at `45°`.
- **Elephant's-Foot Compensation:** Use **`chamfer_base`** (default `r = 0.4 mm`) on bottom edges resting at `z = 0`.
- **Heat-Set Threaded Inserts (`M2`–`M5`):** `cadkit.heatset_boss(name, m_size, h)` provides built-in sizing:
  - `M2`: `3.2 mm` hole dia / `6.4 mm` boss OD
  - `M2.5`: `4.0 mm` hole dia / `7.6 mm` boss OD
  - `M3`: `4.0 mm` hole dia / `8.0 mm` boss OD
  - `M4`: `5.6 mm` hole dia / `10.4 mm` boss OD
  - `M5`: `6.4 mm` hole dia / `12.0 mm` boss OD
- **Mandatory Unique Part `.label` Names:** Every `CadPart` and boolean result must have an explicit, unique `name` (e.g., `base_plate`, `top_clip`, `gusset_rib`, `m3_boss`). Names propagate identically to `shape.label`, `.3mf` object names, the 2×2 render legend, `ocp_vscode`, and `manifest.json`.
- **Top-Level `PARAMS = {...}` Dictionary:** `model.py` scripts must define tunable dimensions in a top-level literal `PARAMS = {...}` dict so `partsmith edit` can apply zero-hallucination AST parameter updates.

---

## 6. Visual Review Workflow

Before delivering your final answer to the user:

1. **Inspect `manifest.json`** (or the `stdout` JSON) to verify `status`, `lint.passed`, `lint.issues`, `vision`, and part bounding boxes.
2. **Optionally open `<dir>/out/preview_4view.png`** (2×2 Front, Side, Top, Isometric contact sheet with a `10 mm` orthographic grid and color-coded `.label` legend) to visually double-check geometry, orientation, and hole placement.
3. **Direct the user to the 3D viewer (`ocp_viewer` / `ocp_vscode`, e.g., `http://127.0.0.1:3939` or Tailscale IP)** when running (launch standalone via `python -m ocp_viewer --host 0.0.0.0 --port 3939` in your tool environment, or `mise run viewer` inside the `partsmith` repo) so they can orbit, section, measure face-to-face distances, and click any named part to grab its exact `.label` identifier for follow-up `partsmith edit` tweaks.
4. **Summarize concisely:** Workspace path, Gate 1 / Gate 2 pass status, named parts & key dimensions, exported file paths (`.3mf`, `.step`, `.stl`, `preview_4view.png`), and any lint warnings or escalation notes if exit code was `2`.
