# `partsmith` Architecture

Local-first, zero-frontier-token 3D printing design engine combining parametric Code-CAD (`cadkit` on `build123d`), ComfyUI 3D mesh generation, deterministic geometry validation, and typed System-1 / Vision course correction.

---

## 1. Overview & Design Principles

`partsmith` enables small local models (~8B parameters) to produce reliable, 3D-printable models across both **functional/mechanical parts** and **organic/artistic meshes**, while keeping frontier-model harness token usage near zero.

Core architectural principles:

- **CLI + Portable `SKILL.md` First (MCP-Optional Later):** Works across any coding harness or directly from the terminal with **zero idle context-window tax**. A single shell command (`partsmith new` / `partsmith edit`) runs the entire multi-step generation, linting, and repair loop locally for free. Because the engine is cleanly separated from the CLI entrypoint, a thin (~30-line) MCP wrapper can be exposed later for GUI-only clients.
- **Collapse Degrees of Freedom for Small Models:** Untrained 8B models fail when handed sprawling APIs or raw ComfyUI node graphs. `partsmith` constrains the problem space at every interface:
  - **Parametric CAD:** ~15–20 function `cadkit` micro-DSL compiled to `build123d` B-Rep solids.
  - **Recipe RAG (Not Docs RAG):** Retrieves complete, verified working `cadkit` scripts rather than raw API reference docs.
  - **Organic 3D:** Pre-baked, parameterized ComfyUI workflow JSON templates populated via strict JSON Schema—small models never wire ComfyUI graphs.
  - **Typed System-1 Models:** Strict JSON schemas (`response_format` / GBNF grammar) for routing, OpenCascade error triage, simple parameter diffs, and visual inspection.
- **Stateless Short-Horizon Repair Loops:** Small models degrade rapidly over multi-turn failure histories. Every repair attempt uses a **fresh, short prompt** containing only the current `model.py` and the exact lint/triage/vision directive, capped at **3 retries**.
- **3-Gate Verification Funnel (Cheapest Check First):**
  1. **Gate 1:** Deterministic Python math linter (~10 ms, 100% accurate).
  2. **Gate 2:** Fast typed local Vision System-1 critic (runs only after Gate 1 passes).
  3. **Gate 3:** Handoff to the user and outer harness via live 3D viewport + structured outputs.
- **Shared Named-Part Vocabulary (`.label`):** Every logical sub-part has an explicit name shared identically across `model.py`, the live `ocp_vscode` assembly tree, `.3mf` exports, the color-coded 2×2 render legend, and the JSON manifest. Clicking a part in the viewer reveals the exact identifier needed for surgical edits.
- **Passive Telemetry for Fine-Tuning & A/B Benchmarking:** Every run appends prompts, model IDs, retry counts, lint/vision outcomes, and final `model.py` scripts to a structured JSONL log—enabling model benchmarking today and LoRA SFT / GRPO fine-tuning later.

---

## 2. End-to-End Architecture & Division of Labor

```mermaid
flowchart TD
    User["You (Natural Language + Part-Name Feedback)"] --> Harness["Any Harness (Guided by SKILL.md)\nTranslates casual feedback into sharp specs"]
    Harness -->|"1 shell call: partsmith new / edit"| CLI["partsmith CLI (Python)"]

    subgraph LocalEngine["Local Zero-Frontier-Token Pipeline"]
        CLI --> Router["System-1 Router (Typed JSON, GPU 0)\nPicks pipeline, comfy template, recipe tags"]
        Router -->|"parametric / hybrid"| Recipes["Recipe RAG (Top-2 Verified cadkit Scripts)"]
        Router -->|"organic / hybrid"| Comfy["ComfyUI REST + WS API (GPU 1)\nPre-baked JSON Templates + FillHoles + RemeshMesh"]
        Recipes --> Coder["Local Coder LLM (OpenAI API, GPU 0)\nWrites / patches cadkit script (stateless)"]
        Comfy -->|"Watertight GLB / STL"| CAD["cadkit Micro-DSL -> build123d + manifold3d\nNamed Parts (.label) + .3mf / .step / .stl"]
        Coder --> CAD

        CAD --> Gate1["Gate 1: Python Math Linter (~10 ms)\nWatertight, floating bodies, >45 deg overhangs, min wall, bed contact"]
        Gate1 -->|"Fail -> System-1 Triage\n(1-line typed fix directive, <=3 retries)"| Coder
        Gate1 -->|"Pass"| Render["2x2 Contact Sheet Renderer\nColor-coded named parts + legend + 10mm grid"]
        Render --> Gate2["Gate 2: Typed Vision Critic (Local VLM, GPU 0)\nChecks visual match to spec -> pass / fix_cad / escalate"]
        Gate2 -->|"fix_cad (part-scoped directive)"| Coder
    end

    Gate2 -->|"Pass / Cap reached"| Gate3["Gate 3: Handoff + JSONL Run Log"]
    Gate3 -->|"Auto-push named assembly"| Viewer["Live 3D Viewer (ocp_vscode)\nOrbit, click named parts, measure"]
    Gate3 -->|"Compact JSON manifest + preview PNG"| Harness
    Viewer -.->|"Inspect & reference part names"| User
```

### Division of Labor

| Actor | Role | Token Cost / Compute |
| :--- | :--- | :--- |
| **You** | Visual inspection in `ocp_vscode` or slicer, design judgment, part-name feedback (e.g., *"make `top_clip` 1.5 mm thicker"*) | Zero tokens |
| **Outer Harness** *(optional)* | Guided by `SKILL.md`; translates casual feedback into concrete engineering specs, runs `partsmith`, reads compact JSON summary | ~200–500 frontier tokens per session |
| **`partsmith` CLI** | Runs System-1 routing, Recipe RAG, ComfyUI execution, local 8B `cadkit` coding, Gate 1 math linting, System-1 error triage, Gate 2 visual check, exports, viewer push, and JSONL logging | **Zero frontier tokens** (100% local GPU) |

---

## 3. Hardware & Runtime Topology

Designed around a dual-GPU local server (e.g., 2× NVIDIA RTX 3060 12 GB VRAM) while remaining portable to single-GPU or LAN setups via configuration:

- **GPU 0 (`cuda:0`, 12 GB VRAM) — Local LLM Serving (OpenAI-Compatible REST API):**
  - Hosts local models via Ollama, vLLM, or `llama.cpp` server.
  - Supports **either**:
    - **Single Hybrid / Multimodal Model (~5–6 GB quantized):** e.g., `Qwen3-VL-8B` / `Qwen3-8B` (thinking OFF + JSON Schema for System-1 routing/triage; thinking ON for complex CAD coding), **or**
    - **Split Setup:** Quantized 8B coder (~5–6 GB) paired with a dedicated 1.5B–4B typed System-1 router / VLM (~1.5–3 GB).
- **GPU 1 (`cuda:1`, 12 GB VRAM) — Dedicated ComfyUI 3D Generation:**
  - Keeps full 12 GB VRAM free for local 3D diffusion pipelines (Hunyuan3D 2.0/2.1, TRELLIS.2 Int8, Pixal3D, Qwen Multi-Angle turnaround) without contending with LLM KV caches.
- **Deployment & Configurable Endpoints:**
  - `partsmith` runs locally on the client workstation, calling remote LAN URLs for the OpenAI-compatible LLM server and ComfyUI server (overridable via `configs/default.toml`, `~/.config/partsmith/config.toml`, or `PARTSMITH_*` env vars), while pushing live assemblies to a local `ocp_vscode` viewer (`127.0.0.1:3939`).
- **Python & Toolchain Management (`mise`):**
  - `mise.toml` pins **Python 3.12** (clean `build123d` / `OCP` / `ocp_vscode` / `manifold3d` wheel support; `requires-python >= 3.12`), `uv`, and `ruff`, manages `.venv`, and provides standardized project tasks (`install`, `test`, `lint`, `check`, `viewer`). Packaged via `pyproject.toml`.

---

## 4. Dual-Engine 3D Generation & Hybrid Assembly

### 4.1 Parametric CAD: `cadkit` Micro-DSL on `build123d`

Raw `build123d` and `CadQuery` have large object-oriented APIs where 8B models frequently mix Builder vs. Algebra syntax or hallucinate methods. OpenSCAD is easier for small models syntactically, but lacks true B-Rep fillets/chamfers, `.step` exports, and native Python math/part inspection.

`cadkit` solves this by exposing a **~15–20 function Python micro-DSL** whose entire specification fits in ~80 lines of system prompt while compiling directly to `build123d` B-Rep solids:

| Category | Core Primitives & Helpers |
| :--- | :--- |
| **Primitives** | `box(name, w, d, h)`, `cylinder(name, r, h)`, `cone(name, r1, r2, h)`, `sphere(name, r)`, `sketch_extrude(name, points, h)`, `revolve(name, profile_points, angle=360)` |
| **3D-Print Features** | `hole(part, face, dia, depth, pos=(0,0), teardrop=True)`, `counterbore(part, face, bore_d, bore_depth, hole_d, depth, pos=(0,0))`, `heatset_boss(name, m_size, h)`, `fillet_edges(part, axis, r)`, `chamfer_edges(part, axis, r)`, `chamfer_base(part, r=0.4)`, `shell(part, open_faces, thickness)` |
| **Composition** | `place(part, x=0, y=0, z=0, rx=0, ry=0, rz=0)`, `mirror(part, plane="XZ")`, `pattern_linear(part, axis, count, spacing)`, `pattern_polar(part, count, radius, axis="Z")`, `add(a, b, name=...)`, `cut(a, b, name=...)`, `intersect(a, b, name=...)`, `assemble(*parts)` |
| **Hybrid Mesh Bridge** | `import_mesh(name, path, scale=1.0)`, `mesh_boolean(a, b, op="union", name=...)` |

**Key guarantees of `cadkit`:**
- **Mandatory Named Parts:** Every created or combined part requires a `name` mapped to `part.label`, propagated identically to `ocp_vscode`, `.3mf` object names, the color-coded render legend, and `manifest.json`.
- **Enforced Top-Level `PARAMS` Dictionary:** LLM-generated `model.py` scripts must define tunable dimensions in a top-level `PARAMS = {...}` literal dictionary so System-1 can apply zero-hallucination dimension updates via safe AST patching, reserving the 8B coder for structural changes.
- **Consistent Units & Build-Plate Convention:** All dimensions are in **millimeters (`mm`)**, **Z-up**, with the build plate at **`z = 0`**. Primitives rest on `z = 0` by default (centered in X/Y, bottom at `z = 0`) so small models don't accidentally bury half a part below the bed.
- **Standard 3D-Printing Defaults:** Built-in heat-set insert table (`M2`–`M5`), teardrop horizontal holes to prevent top-arch droop, and elephant's-foot base chamfers (`chamfer_base`).
- **Subprocess Isolation & AST Guardrails:** LLM-generated `model.py` scripts run in an isolated worker subprocess with a hard timeout (default `30s`) and an import allowlist (`cadkit`, `math`, `numpy`). This prevents OpenCascade C++ segfaults or runaway boolean ops from crashing the `partsmith` orchestrator and blocks arbitrary shell/file access.
- **Recipe RAG (Not Docs RAG):** Maintains a curated corpus of verified, working `cadkit` 3D-printing scripts (e.g., snap-fit enclosure, L-bracket with gussets, cable clip, wall mount with teardrop holes, threaded mount, gear/adapter). On each `new` run, the top-2 matching recipes are injected into the prompt so the 8B adapts proven patterns instead of inventing from scratch.

### 4.2 Organic 3D: ComfyUI REST + WebSocket API

`partsmith` communicates directly with ComfyUI over its native HTTP + WebSocket API (`/object_info`, `/prompt`, `/history/{id}`, `/ws`, `/view`)—no MCP-to-MCP chaining required.

- **Modular 2-Stage Text-to-3D (or Direct Reference Image):** Local 3D models (Hunyuan3D 2.0/2.1, TRELLIS.2, Pixal3D) are **Image-to-3D** (or Multi-View-to-3D). Workflows use modular per-stage templates (`Concept Image → [optional Multi-Angle Turnaround] → Image-to-3D + Mesh Cleanup`) rather than monolithic graphs, calling ComfyUI `/free` between stages to clear 12 GB VRAM on `cuda:1` and allowing Gate 2 or the user to inspect the intermediate concept image:
  - **Text-driven:** `Text → Concept Image (white background) → /free → [optional Multi-Angle Turnaround → /free] → Image-to-3D → Mesh Cleanup`
  - **Image-driven (`--ref-image <path>`):** Uploads a user-supplied image directly into the Image-to-3D stage.
- **Extensible Template Registry (`templates/comfy/`):**
  - Stores verified workflow JSON graphs plus small parameter manifests (e.g., `hunyuan3d_v2_1.json`, `hunyuan3d_multiview.json`, `trellis2_int8.json`, `pixal3d_single.json`).
  - Built-in watertight cleanup chain runs inside the ComfyUI graph before export:
    `WeldVertices` → `FillHoles` → `RemeshMesh` (Narrow-Band Dual Contouring) → `DecimateMesh` → `MeshToFile3D` (`.glb`).
- **Grammar-Constrained Selection:**
  - The local LLM only fills a strict JSON schema: `{"template": "...", "prompt": "...", "ref_image": null, "checkpoint": "...", "seed": 42, "target_faces": 40000}`.
  - `partsmith` validates installed checkpoints against `/object_info`, injects parameters into the registered node IDs, submits to ComfyUI, and downloads the cleaned mesh into the part workspace.

### 4.3 Hybrid Assembly

When a design requires both organic geometry and exact mechanical interfaces (e.g., a sculpted figurine with a parametric magnet recess or Gridfinity base, or an ergonomic grip with M3 mounting bosses):
1. ComfyUI generates and remeshes the organic solid (`.glb` / `.stl`).
2. `cadkit` builds the exact parametric mount/interface.
3. `manifold3d` / `trimesh` performs guaranteed watertight mesh booleans (`union`, `difference`, `intersection`) and exports the unified `.3mf` / `.stl`.

---

## 5. 3-Gate Stateless Orchestration Loop & Typed System-1 Models

### 5.1 Configurable Model Slots

All model roles are decoupled and overridable via config files or CLI flags:

- `--llm` (`coder_model`): Generates and patches `cadkit` Python scripts (and acts as automatic fallback for decisions and Gate 2 vision if dedicated models are unavailable).
- `--decision-llm` (`decision_model`): Dedicated System-1 Decisions API model (`cloudflare/clef`, `cloudflare/clef-flash`, `typesafe/jev-1.14`) for calibrated routing, edit-mode classification, failure triage, ComfyUI template selection, and multimodal Gate 2 verification. Automatically falls back to `triage_model` / `coder_model` when unset or unreachable.
- `--triage-llm` (`triage_model`): Generative LLM override for System-1 routing, error triage, and parameter-diff edits when not using a dedicated Decision model.
- `--vision-llm` (`vision_model`): Explicit OpenAI multimodal VLM override for Gate 2. When unset, Gate 2 tries a vision-capable `decision_model`, then `coder_model`, and warns + disables visual checks if the active model does not support vision (or when `--no-vision` is passed).
- `--comfy` (`comfy_template` / checkpoint override): Selects the ComfyUI 3D workflow template.

### 5.2 Upfront System-1 Router

Before invoking CAD or ComfyUI, the System-1 router outputs a strict typed JSON plan:

```json
{
  "pipeline": "parametric | organic_comfy | hybrid",
  "comfy_template": "hunyuan3d_v2_1 | trellis2_int8 | null",
  "recipe_tags": ["wall_mount", "teardrop_hole", "fillet"],
  "complexity": "low | medium | high"
}
```

For straightforward dimension tweaks on an existing script (*"make `base_plate` 10 mm wider"*), the System-1 model can emit a typed parameter patch directly instead of regenerating the full file.

### 5.3 Gate 1: Deterministic Python Math Linter (~10 ms)

Every compiled B-Rep / mesh passes through deterministic geometric checks before any VLM or human sees it:

- **Execution & B-Rep Validity:** Script compiles cleanly and produces non-empty geometry with assigned `.label` part names.
- **Manifold / Watertight Check:** `trimesh.is_watertight` and `is_volume` verification.
- **Disconnected Bodies Check:** `trimesh.split()` detects unintended floating shells.
- **Overhang Angle Check:** Flags downward-facing surface area exceeding the printer profile threshold (default `> 45°` from build plate, excluding bed contact).
- **Minimum Wall Thickness Check:** Ray-cast / distance-field thickness sampling against nozzle-derived minimum (default `< 1.2 mm` / `3× 0.4 mm` nozzle).
- **Bed Contact & Build Volume Fit:** Verifies a flat bottom resting at `z = 0` with sufficient bed contact area and bounding box within the configured printer envelope (default `256 × 256 × 256 mm`).

**System-1 Error Triage & Circuit Breaker:**
When `build123d`/OpenCascade raises cryptic kernel exceptions (e.g., `StdFail_NotDone`) or Gate 1 fails, the System-1 Triage model receives `(failing_snippet, traceback, lint_report)` and returns:

```json
{
  "root_cause": "fillet_exceeds_wall_thickness",
  "action": "patch_param | simplify_feature | switch_to_chamfer | escalate",
  "target_part": "top_clip",
  "directive": "Reduce fillet radius on top_clip from 2.5mm to <= 1.0mm"
}
```

- Retries start **stateless** with only `(current model.py + 1-line directive)` (max 3 retries).
- Returning `escalate` (or repeating the same failure signature) trips the circuit breaker early instead of burning useless loops.

### 5.4 Gate 2: Color-Coded Renderer + Typed Vision System-1 Critic

Once Gate 1 passes, `partsmith` renders a **2×2 contact sheet (`preview_4view.png`)**:
- Views: **Front**, **Side**, **Top**, and **Isometric**.
- **Color-coded named parts** with a **legend rendered directly onto the PNG** (e.g., `Red = base_plate`, `Blue = top_clip`, `Green = m3_boss`).
- **10 mm orthographic grid** for visual scale/proportion sanity checking.

Gate 2 **auto-runs** whenever an explicit `vision_model`, a vision-capable `decision_model` (such as `cloudflare/clef` or `typesafe/jev-1.14`), or a fallback `coder_model` is active; if the active model does not declare/support vision (or `--no-vision` is passed), `partsmith` warns on `stderr` and gracefully disables Gate 2 with a note in `manifest.json`.

The Gate 2 Vision Critic evaluates `(original spec + preview_4view.png)` and emits a typed verdict:

```json
{
  "matches_spec": false,
  "action": "pass | fix_cad | regenerate_comfy | escalate",
  "issues": [
    {
      "part": "top_clip",
      "problem": "Clip faces inward instead of outward",
      "directive": "Rotate top_clip 180 degrees around Z"
    }
  ]
}
```

If `action == "fix_cad"`, the part-scoped directive triggers a stateless local retry before Gate 1 re-verifies. If `action == "regenerate_comfy"`, the ComfyUI stage re-runs with an updated seed/prompt. To prevent oscillation between Gate 1 and Gate 2, total retries are strictly bounded (default: max **3 Gate-1 retries** + max **2 Gate-2 visual retries**).

### 5.5 Gate 3: Handoff, Live Viewer & Run Telemetry

When both gates pass (or retry cap is reached):
1. **Exports:** `.3mf` (preserving named parts for OrcaSlicer / PrusaSlicer), `.step` (for parametric/B-Rep solids), `.stl`, `model.py`, `preview_4view.png`, and `manifest.json`.
2. **Live Viewer Push:** Auto-pushes the named assembly via `ocp_vscode` (`http://localhost:3939`) when running, enabling interactive orbit, sectioning, face-to-face measurement, and part-name click inspection.
3. **JSONL Run Log:** Appends run ID, timestamp, user/harness prompt, model IDs (`coder`, `triage`, `vision`, `comfy`), iteration count, Gate 1 + Gate 2 diagnostics, and final `model.py` to an append-only JSONL dataset for benchmarking and fine-tuning.

---

## 6. CLI Interface, Part Workspace & Printer Profiles

### 6.1 CLI Commands

Machine-readable JSON is emitted on `stdout`; progress and diagnostics go to `stderr`.

| Command | Purpose |
| :--- | :--- |
| `partsmith new <dir> --spec "..." [--ref-image <path>] [--llm ...] [--decision-llm ...] [--triage-llm ...] [--vision-llm ...] [--comfy ...] [--profile ...] [--no-vision]` | Run full router → generation → Gate 1 → Gate 2 → Gate 3 pipeline into `<dir>` |
| `partsmith edit <dir> --instruction "..." [--llm ...] [--decision-llm ...] [--triage-llm ...] [--vision-llm ...] [--no-vision]` | Patch existing `model.py` (via typed param diff or stateless coder edit), re-lint, re-verify, refresh viewer |
| `partsmith build <dir> [--no-viewer]` | Execute `model.py` directly, run Gate 1 linter, render 4-view PNG, export artifacts, refresh `ocp_vscode` (ideal after manual edits) |
| `partsmith check <dir> [--vision] [--decision-llm ...] [--vision-llm ...]` | Run Gate 1 (and optionally Gate 2) on existing outputs without modifying `model.py` |
| `partsmith inspect <dir>` | Print named parts, bounding boxes, volumes, and printability report as JSON |
| `partsmith models [--llm-url ...] [--decision-url ...] [--comfy-url ...]` | Query configured OpenAI endpoint(s), OpenRouter Decisions catalog, and ComfyUI `/object_info` to list available LLMs, vision flags, Decision models, and 3D checkpoints |
| `partsmith templates` | List available ComfyUI workflow templates and `cadkit` recipes |

### 6.2 Per-Part Workspace Layout

Each designed part lives in a clean self-contained directory:

```text
parts/hue_mount/
├── spec.json              # Original spec, selected profile, model metadata
├── model.py               # Readable cadkit Python script (source of truth for parametric/hybrid)
├── manifest.json          # Named parts, bounding boxes, volumes, Gate 1 & Gate 2 reports
├── history/               # Timestamped snapshots of prior iterations
└── out/
    ├── hue_mount.3mf      # Slicer-ready named multi-part 3MF
    ├── hue_mount.step     # B-Rep STEP (parametric parts)
    ├── hue_mount.stl      # Triangle mesh export
    └── preview_4view.png  # Color-coded 2x2 contact sheet with legend + 10mm grid
```

### 6.3 Default Printer Profile

Printer profiles are YAML/TOML configurable (`--profile`), defaulting to standard FDM settings:

- **Nozzle diameter:** `0.4 mm`
- **Layer height:** `0.2 mm`
- **Max unsupported overhang angle:** `45°`
- **Minimum wall thickness:** `1.2 mm` (`3×` nozzle diameter)
- **Standard sliding / press-fit clearance:** `0.25 mm`
- **Build volume:** `256 × 256 × 256 mm`

---

## 7. Repository Layout & Phased Implementation Roadmap

### Planned Repository Tree

```text
/home/yasser/git/yasn77/partsmith/
├── ARCHITECTURE.md
├── AGENTS.md
├── mise.toml
├── pyproject.toml
├── openwiki/                        # Persistent repository knowledge base (OpenWiki-managed)
├── configs/
│   ├── default.toml                 # Endpoints, model slots, retry limits, telemetry path
│   └── profiles/
│       └── fdm_04mm.toml            # Default 0.4mm FDM printer profile
├── templates/
│   └── comfy/                       # Pre-baked, extensible ComfyUI workflow JSONs + schemas
│       ├── hunyuan3d_v2_1.json
│       ├── trellis2_int8.json
│       └── README.md
├── skills/
│   └── partsmith/
│       └── SKILL.md                 # Portable harness skill (routing rules, CLI usage, print rules)
├── src/
│   └── partsmith/
│       ├── __init__.py
│       ├── cli.py                   # Typer/Click CLI + stdout JSON formatter
│       ├── config.py                # Settings, endpoints, printer profile loader
│       ├── cadkit/                  # Micro-DSL wrapper over build123d + manifold3d + viewer push
│       │   ├── __init__.py
│       │   ├── primitives.py
│       │   ├── features.py
│       │   ├── compose.py
│       │   ├── mesh_bridge.py
│       │   ├── export.py
│       │   └── viewer.py
│       ├── linter/                  # Gate 1 deterministic Python math linter
│       │   ├── __init__.py
│       │   ├── checks.py
│       │   └── report.py
│       ├── render/                  # Color-coded 2x2 contact sheet + legend + 10mm grid
│       │   └── contact_sheet.py
│       ├── llm/                     # OpenAI REST client + Decisions API client (Clef/Jev) + System-1 + Vision
│       │   ├── client.py
│       │   ├── decisions.py
│       │   ├── schemas.py
│       │   ├── router.py
│       │   ├── triage.py
│       │   └── vision_critic.py
│       ├── comfy/                   # ComfyUI REST/WS client + template registry + mesh fetch
│       │   ├── client.py
│       │   └── registry.py
│       ├── recipes/                 # Verified cadkit 3D-printing scripts + lightweight RAG retriever
│       │   ├── retriever.py
│       │   └── catalog/
│       └── pipeline/                # Stateless 3-gate orchestration loop + JSONL run logger
│           ├── orchestrator.py
│           └── telemetry.py
└── tests/
    ├── unit/
    └── integration/
```

### Phased Build Plan

1. **Phase 1 — Core CAD Engine, Gate 1 Linter & Viewer (`build` / `inspect` / `check`):**
   - `pyproject.toml`, config + printer profile loader.
   - `cadkit` micro-DSL (`build123d` + `.label` enforcement + `.3mf`/`.step`/`.stl` export + `ocp_vscode` push).
   - Gate 1 deterministic `trimesh` math linter + color-coded 2×2 contact sheet renderer.
   - Working `partsmith build`, `partsmith check`, and `partsmith inspect`.
2. **Phase 2 — LLM Engine, Recipe RAG, System-1 & Gate 2 Vision (`new` / `edit`):**
   - OpenAI-compatible REST client supporting per-role endpoints/models.
   - Initial verified `cadkit` recipe catalog + retriever.
   - Typed System-1 router, OpenCascade/lint error triage, stateless retry loop (max 3), and Gate 2 typed Vision critic.
   - JSONL run logger + `partsmith new`, `partsmith edit`, and `partsmith models` (LLM listing).
3. **Phase 3 — ComfyUI 3D Integration & Hybrid Booleans (`templates` / organic / hybrid):**
   - ComfyUI REST + WebSocket client + `/object_info` checkpoint inspection.
   - Extensible workflow template registry (`templates/comfy/`) with built-in watertight cleanup (`WeldVertices` → `FillHoles` → `RemeshMesh` → `DecimateMesh`).
   - `manifold3d` hybrid boolean assembly inside `cadkit` + `partsmith templates`.
4. **Phase 4 — Portable `SKILL.md`, Hardening & Tests:**
   - Complete `skills/partsmith/SKILL.md` for Antigravity and other coding harnesses.
   - Unit + integration tests (mocked LLM/ComfyUI + real `cadkit`/linter geometry tests).
   - Optional thin MCP server adapter if needed for non-shell clients.

---

## 8. Locked v1 Configuration Defaults

Confirmed v1 defaults (all overridable via `configs/default.toml`, user config, env vars, or CLI flags):

1. **Toolchain & Runtime (`mise.toml`):** Python **3.12** (`requires-python >= 3.12`), `uv`, `ruff`, and `.venv` managed via `mise`; repo documented in `AGENTS.md` and `openwiki/`.
2. **Deployment Topology:** Local client running `partsmith` and `ocp_vscode` (`127.0.0.1:3939`) talking to LAN/local URLs for the OpenAI-compatible LLM endpoint (`http://127.0.0.1:11434/v1` default) and ComfyUI (`http://127.0.0.1:8188` default).
3. **Generation & Guardrails:** Top-level `PARAMS = {...}` dict enforced in generated `model.py` for AST parameter patching; modular per-stage ComfyUI templates with `/free` VRAM clearing between stages; Gate 2 Vision Critic auto-runs when `vision_model` is configured (skips gracefully with a manifest note if unset or `--no-vision` is passed).
4. **Printer Profile (`fdm_04mm`):** `0.4 mm` nozzle, `0.2 mm` layer height, `45°` max overhang, `1.2 mm` min wall, `0.25 mm` fit clearance, and `256 × 256 × 256 mm` build volume.
5. **Build Order:** Phases 1 → 4 executed sequentially.
