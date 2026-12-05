# `partsmith`

**Local-first, zero-frontier-token 3D printing design engine** combining parametric Code-CAD (`cadkit` on `build123d`), modular ComfyUI 3D mesh generation, deterministic Gate 1 geometry math linting, and typed System-1 / Vision course correction.

`partsmith` lets any coding harness (or your own terminal) hand off iterative 3D modeling, error fixing, and printability checks to local ~8B models and ComfyUI—returning slicer-ready `.3mf` / `.step` / `.stl` exports, a color-coded 4-view PNG, and compact JSON on `stdout`.

---

## Key Features

- **Constrained `cadkit` Micro-DSL (`build123d` + `manifold3d`):**
  - ~20 opinionated Python functions (`box`, `cylinder`, `cone`, `sphere`, `sketch_extrude`, `revolve`, `hole` with 45° horizontal `teardrop=True`, `counterbore`, `heatset_boss`, `fillet_edges`, `chamfer_edges`, `chamfer_base`, `shell`, `place`, `mirror`, `pattern_linear`, `pattern_polar`, `add`, `cut`, `intersect`, `assemble`, `import_mesh`, `mesh_boolean`).
  - Consistent **millimeters (`mm`)**, **Z-up**, **build plate at `z = 0`** convention.
  - **Shared `.label` Vocabulary:** Every `CadPart` requires a unique name propagated identically across `model.py`, `.3mf` object names, the color-coded render legend, `ocp_vscode`, and `manifest.json`.
  - **Enforced Top-Level `PARAMS = {...}` Dict:** Enables zero-hallucination dimension updates via safe AST patching without invoking the coder LLM.
  - **Isolated Execution Sandbox:** AST import allowlisting (`cadkit`, `math`, `numpy`), blocked dangerous builtins/dunders, and hard subprocess timeout (`30s` default).
- **Verified Recipe RAG (`src/partsmith/recipes/`):** 8 runnable, Gate-1-verified `cadkit` recipes (`l_bracket_gusset`, `enclosure_open_box`, `wall_mount_teardrop`, `cable_clip_clamp`, `snap_fit_lid`, `flange_adapter_revolve`, `grid_tray_organizer`, `hybrid_plinth_base`) injected by tag/token match.
- **3-Gate Verification Funnel:**
  1. **Gate 1 (Deterministic Python Math Linter):** Watertight/manifold checks, disconnected shell detection, multi-part connectivity (`floating_part`), build-plate Z alignment, bed contact area, build-volume envelope, unsupported overhangs (`> 45°` with multi-part support filtering), and seeded raycast minimum wall thickness (`>= 1.2 mm`).
  2. **Gate 2 (Typed Vision Critic — Decision Model or Local VLM):** Inspects a pure NumPy/Pillow color-coded **2×2 contact sheet** (`Front`, `Side`, `Top`, `Isometric`, 10 mm orthographic grid, named-part legend). Uses an explicit `vision_model` override if configured, else a vision-capable Decision model (`cloudflare/clef`, `typesafe/jev-1.14`), else falls back to `coder_model`; warns on `stderr` and disables visual checks cleanly if the active model does not support vision or `--no-vision` is passed.
  3. **Gate 3 (Handoff, Optional Live Viewer & Telemetry):** Exports `.3mf`, `.step`, `.stl`, `preview_4view.png`, and `manifest.json`; optionally pushes named assemblies to local `ocp_vscode` (`127.0.0.1:3939`); logs `RunRecord` entries to JSONL (`~/.local/share/partsmith/runs.jsonl`).
- **Dedicated System-1 Decision Models (`src/partsmith/llm/decisions.py`):** Evaluates typed `noul`/`choice`/`score` queries via OpenRouter's Decisions API (`POST /api/alpha/decisions`) supporting Cloudflare **Clef** (`cloudflare/clef`, `cloudflare/clef-flash`, `cloudflare/clef-omni`) and TypeSafe **Jev** (`typesafe/jev-1.14`, `~typesafe/jev-latest`), falling back automatically to the generative LLM when unset or unreachable.
- **Modular ComfyUI 3D Pipeline (`templates/comfy/`):** Stage-split templates (`stage1_concept_image` → optional `stage1b_multiview` → `stage2_hunyuan3d_v2_1` / `stage2_trellis2_int8` with built-in `WeldVertices` → `FillHoles` → `RemeshMesh` → `DecimateMesh`) calling `POST /free` between stages to clear GPU VRAM.
- **Portable Harness Skill (`skills/partsmith/SKILL.md`):** Teaches coding harnesses to act as Lead Engineer—translating casual user feedback into millimeter specs and a single `partsmith` CLI invocation.

---

## Architecture

```mermaid
flowchart TD
    User["You (Natural Language + Part-Name Feedback)"] --> Harness["Any Harness (Guided by SKILL.md)\nTranslates casual feedback into sharp specs"]
    Harness -->|"1 shell call: partsmith new / edit"| CLI["partsmith CLI (Python)"]

    subgraph LocalEngine["Local Zero-Frontier-Token Pipeline"]
        CLI --> Router["System-1 Router (Typed JSON, GPU 0)\nPicks pipeline, comfy template, recipe tags"]
        Router -->|"parametric / hybrid"| Recipes["Recipe RAG (Top-2 Verified cadkit Scripts)"]
        Router -->|"organic / hybrid"| Comfy["ComfyUI REST API (GPU 1)\nModular Stage Templates + /free + RemeshMesh"]
        Recipes --> Coder["Local Coder LLM (OpenAI API, GPU 0)\nWrites / patches cadkit script (stateless)"]
        Comfy -->|"Watertight GLB / STL"| CAD["cadkit Micro-DSL -> build123d + manifold3d\nNamed Parts (.label) + .3mf / .step / .stl"]
        Coder --> CAD

        CAD --> Gate1["Gate 1: Python Math Linter (~10 ms)\nWatertight, floating bodies, >45 deg overhangs, min wall, bed contact"]
        Gate1 -->|"Fail -> System-1 Triage\n(1-line typed directive, <=3 retries)"| Coder
        Gate1 -->|"Pass"| Render["2x2 Contact Sheet Renderer\nColor-coded named parts + legend + 10mm grid"]
        Render --> Gate2["Gate 2: Typed Vision Critic (Local VLM, GPU 0)\nChecks visual match to spec -> pass / fix_cad / escalate"]
        Gate2 -->|"fix_cad (part-scoped directive)"| Coder
    end

    Gate2 -->|"Pass / Cap reached"| Gate3["Gate 3: Handoff + JSONL Run Log"]
    Gate3 -->|"Auto-push named assembly"| Viewer["Live 3D Viewer (ocp_vscode)\nOrbit, click named parts, measure"]
    Gate3 -->|"Compact JSON manifest + preview PNG"| Harness
    Viewer -.->|"Inspect & reference part names"| User
```

---

## Installation & Toolchain (`mise`)

`partsmith` uses [`mise`](https://mise.jdx.dev/) (`mise.toml`) to manage **Python 3.12**, `uv`, `ruff`, `.venv`, and project tasks:

```bash
mise trust
mise install
mise run install          # editable install + dev tools (pytest, ruff)
# Or include optional standalone ocp_vscode live 3D viewer:
mise run install-all
```

Common `mise` tasks:

```bash
mise run check            # ruff check src tests + pytest -v
mise run lint             # ruff check src tests
mise run fmt              # ruff format src tests
mise run test             # pytest -v
mise run viewer           # launch standalone ocp_vscode viewer on port 3939
```

---

## Configuration

Settings load in ascending precedence: built-in defaults → [configs/default.toml](configs/default.toml) → `~/.config/partsmith/config.toml` → `--config <path>` → `PARTSMITH_*` environment variables.

Both **OpenAI-compatible LLM endpoints** and **ComfyUI** work keyless by default (e.g., local `llama-swap`, Ollama, vLLM, or ComfyUI without auth) and support API keys via environment variable indirection so secrets do not have to live in TOML files:

```toml
[endpoints]
llm_base_url = "https://api.openai.com/v1"
llm_api_key_env = "OPENAI_API_KEY"          # or use literal "env:OPENAI_API_KEY"
triage_base_url = ""                         # optional separate endpoint + triage_api_key_env
vision_base_url = ""                         # optional separate endpoint + vision_api_key_env
decision_base_url = "https://openrouter.ai/api/alpha/decisions"
decision_api_key_env = "OPENROUTER_API_KEY"  # auto-read on openrouter.ai when left empty

[models]
coder_model = "Qwen3.8-27B-agentic"
decision_model = "cloudflare/clef"           # or "cloudflare/clef-flash", "typesafe/jev-1.14"

comfy_url = "https://comfy.example.com"
comfy_api_key_env = "COMFY_API_KEY"          # or "env:COMFY_API_KEY"
comfy_auth_type = "bearer"                   # "bearer" | "x-api-key" | "basic" (user:pass)
comfy_org_api_key_env = ""                   # optional extra_data.api_key_comfy_org for API nodes
```

Key environment variables:
- OpenAI LLM roles: `PARTSMITH_LLM_BASE_URL`, `PARTSMITH_LLM_API_KEY`, `PARTSMITH_LLM_API_KEY_ENV`, `PARTSMITH_TRIAGE_BASE_URL`, `PARTSMITH_TRIAGE_API_KEY`, `PARTSMITH_TRIAGE_API_KEY_ENV`, `PARTSMITH_VISION_BASE_URL`, `PARTSMITH_VISION_API_KEY`, `PARTSMITH_VISION_API_KEY_ENV`
- Decision API (Clef / Jev): `PARTSMITH_DECISION_BASE_URL`, `PARTSMITH_DECISION_API_KEY`, `PARTSMITH_DECISION_API_KEY_ENV`, `PARTSMITH_DECISION_MODEL`, `OPENROUTER_API_KEY`
- ComfyUI: `PARTSMITH_COMFY_URL`, `PARTSMITH_COMFY_API_KEY`, `PARTSMITH_COMFY_API_KEY_ENV`, `PARTSMITH_COMFY_AUTH_TYPE`, `PARTSMITH_COMFY_ORG_API_KEY`, `PARTSMITH_COMFY_ORG_API_KEY_ENV`
- Viewer & runtime: `PARTSMITH_VIEWER_HOST`, `PARTSMITH_VIEWER_PORT`, `PARTSMITH_CODER_MODEL`, `PARTSMITH_DECISION_MODEL`, `PARTSMITH_TRIAGE_MODEL`, `PARTSMITH_VISION_MODEL`, `PARTSMITH_PROFILE`, `PARTSMITH_SANDBOX_TIMEOUT_S`, `PARTSMITH_LLM_TIMEOUT_S`

Default printer profile ([configs/profiles/fdm_04mm.toml](configs/profiles/fdm_04mm.toml)):
- `0.4 mm` nozzle, `0.2 mm` layer height, `45°` max overhang, `1.2 mm` min wall, `0.25 mm` fit clearance, `256 × 256 × 256 mm` build volume.

---

## CLI Usage

Machine-readable JSON goes strictly to `stdout`; progress and diagnostics go to `stderr`.  
Exit codes: `0` = passed, `2` = Gate 1 / Gate 2 failure or escalation (artifacts & preview PNG still written), `1` = fatal config/runtime/execution error.

| Command | Description |
| :--- | :--- |
| `partsmith new <dir> --spec "..." [--ref-image <path>] [--llm ...] [--decision-llm ...] [--triage-llm ...] [--vision-llm ...] [--comfy ...] [--profile ...] [--no-vision] [--no-viewer]` | Design a parametric, organic, or hybrid part using the 3-gate local loop. |
| `partsmith edit <dir> --instruction "..." [--llm ...] [--decision-llm ...] [--triage-llm ...] [--vision-llm ...] [--profile ...] [--no-vision] [--no-viewer]` | Apply fast AST `PARAMS` patch (when applicable) or stateless coder edit, re-lint, and verify. |
| `partsmith build <dir> [--profile ...] [--no-viewer]` | Execute `<dir>/model.py` in sandbox, run Gate 1 linter, render `preview_4view.png`, export artifacts, and refresh `ocp_vscode`. |
| `partsmith check <dir> [--profile ...] [--vision] [--decision-llm ...] [--vision-llm ...] [--spec "..."]` | Run Gate 1 (and optionally Gate 2 Vision Critic) on existing exported meshes. |
| `partsmith inspect <dir>` | Dump named parts, bounding boxes, volumes, `params`, and reports from `manifest.json`. |
| `partsmith models [--llm-url ...] [--decision-url ...] [--comfy-url ...]` | List available models from OpenAI `/models`, OpenRouter Decisions catalog, and ComfyUI `/object_info/*`. |
| `partsmith templates` | List available modular ComfyUI workflow templates and `cadkit` recipes. |

### Quick Example

```bash
# Discover configured endpoints, LLMs, ComfyUI checkpoints, and templates
partsmith models
partsmith templates

# Generate a new parametric bracket using OpenRouter Cloudflare Clef for decisions
partsmith new parts/hue_mount \
  --spec "Wall mount 70x45x4mm with two M3 teardrop screw holes and 2mm flange" \
  --llm qwen3-8b \
  --decision-llm cloudflare/clef

# Apply a targeted parameter edit
partsmith edit parts/hue_mount --instruction "Increase base thickness to 5mm"
```

---

## Documentation & Harness Integration

- [ARCHITECTURE.md](ARCHITECTURE.md) — Full architectural specification and hardware topology.
- [AGENTS.md](AGENTS.md) — Agent rules, `mise` usage, and engineering invariants.
- [skills/partsmith/SKILL.md](skills/partsmith/SKILL.md) — Portable harness skill (copy or symlink into your agent's skills directory).
- [templates/comfy/README.md](templates/comfy/README.md) — Guide for customizing or adding ComfyUI stage workflow templates.
- [openwiki/quickstart.md](openwiki/quickstart.md) — Repository OpenWiki knowledge base.
