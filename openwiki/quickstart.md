---
type: "Reference"
title: "`partsmith` Quickstart"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T16:19:35.130Z
sources:
  - id: openwiki-source-72b5d686f860ea86c8592080
    resource: repo://mise.toml
  - id: openwiki-source-4014a6460241c6c4f41b0b04
    resource: repo://src/partsmith/cli.py
  - id: openwiki-source-afaa399e910227a7779bb315
    resource: repo://tests/integration/test_cli_full.py
generated: { by: "antigravity", at: "2026-12-05T16:19:35.130Z" }
---

# `partsmith` Quickstart

Get `partsmith` installed with `mise`, generate or edit 3D-printable parts via `new` / `edit` / `build`, inspect Gate 1 + Gate 2 results, and run the repository test suite.

---

## 1. Install Toolchain & Environment (`mise`)

```bash
mise trust
mise install
mise run install        # or `mise run install-all` for optional ocp_viewer / ocp_vscode viewer
```

This provisions Python `3.12`, `uv`, `ruff`, and `.venv` with `partsmith` installed in editable mode.

---

## 2. Discover Available Models, Auth Status & Templates

```bash
partsmith models      # Queries OpenAI LLM /models, ComfyUI /system_stats + /object_info, and auth status
partsmith templates   # Lists ComfyUI stage templates & 8 cadkit recipes
```

Configure defaults via `configs/default.toml`, `~/.config/partsmith/config.toml`, or `PARTSMITH_*` env vars:
- **Keyless local servers (`llama-swap`, Ollama, ComfyUI):** Leave API key fields empty (`""`).
- **Keyed OpenAI or ComfyUI endpoints:** Point `*_api_key_env` (e.g. `llm_api_key_env = "OPENAI_API_KEY"`, `comfy_api_key_env = "COMFY_API_KEY"`, `comfy_auth_type = "bearer"` \| `"x-api-key"` \| `"basic"`) or `"env:VAR"` references, or pass `PARTSMITH_*_API_KEY` at runtime (use `PARTSMITH_LLM_TIMEOUT_S` / `llm_timeout_s = 300` for slow cold model swaps).
- **Dedicated Decision Models (Clef / Jev on OpenRouter):** Set `models.decision_model = "cloudflare/clef"` (or `"cloudflare/clef-flash"`, `"typesafe/jev-1.14"`) and provide `OPENROUTER_API_KEY` (or `decision_api_key_env`). If the Decision model is unset or unreachable, `partsmith` warns on `stderr` and falls back automatically to `coder_model`. If the active model does not support vision, `partsmith` warns on `stderr` that visual checks are disabled and skips Gate 2 cleanly. See [CLI Commands & Configuration](cli-and-configuration.md) for all options.

---

## 3. Generate or Edit a Part Locally (`new` / `edit`)

```bash
# Launch optional standalone ocp_viewer on 0.0.0.0:3939 (set viewer_host for LAN/Tailscale)
mise run viewer

# Generate a parametric or hybrid part using Cloudflare Clef for Decisions + Gate 2
partsmith new parts/hue_mount \
  --spec "Wall mount 70x45x4mm with M3 teardrop screw holes and 2mm perimeter flange" \
  --llm qwen3-8b \
  --decision-llm cloudflare/clef

# Apply a targeted edit (System-1 patches PARAMS via AST when possible)
partsmith edit parts/hue_mount --instruction "Increase base thickness to 5mm"
```

---

## 4. Manual `model.py` Build, Check, and Inspect

```bash
# Execute model.py in isolated sandbox, run Gate 1 checks, render preview_4view.png
partsmith build parts/demo_bracket

# Re-check existing exported STLs against Gate 1 (add --vision for Gate 2)
partsmith check parts/demo_bracket --vision

# Inspect manifest.json (named parts, bounding boxes, volumes, lint/vision reports, exports)
partsmith inspect parts/demo_bracket
```

Outputs are written to `<dir>/out/` (`.3mf` with named objects, `.step`, `.stl`, per-part STLs, and `preview_4view.png`) and `<dir>/manifest.json`. Machine-readable JSON goes to `stdout`, while progress messages go to `stderr`.

---

## 5. Run Repository Checks

```bash
mise run check   # runs ruff lint and pytest -v
```

---

## Further Reading

- [Overview & Project Goals](overview.md)
- [Architecture & Pipeline Design](architecture.md)
- [cadkit Micro-DSL & Isolated Sandbox](cadkit-dsl-and-sandbox.md)
- [Gate 1 Printability Linter & Renderer](linter-and-renderer.md)
- [LLM, System-1 Critic & Recipe RAG](llm-and-system1.md)
- [ComfyUI Modular 3D Pipeline](comfyui-3d-pipeline.md)
- [Orchestrator, Telemetry & Harness Skill](orchestrator-telemetry-and-skill.md)
- [CLI Commands & Configuration](cli-and-configuration.md)
- [Development Toolchain & Testing](development-and-mise.md)
