---
type: "Reference"
title: "CLI Commands & Configuration"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-04T22:22:27.837Z
sources:
  - id: openwiki-source-8d17a82ad5c4382d410ae2c2
    resource: repo://configs/default.toml
  - id: openwiki-source-501ec117894113c296c87794
    resource: repo://configs/profiles/fdm_04mm.toml
  - id: openwiki-source-4014a6460241c6c4f41b0b04
    resource: repo://src/partsmith/cli.py
  - id: openwiki-source-0ff430b4fcabf6e466f87eeb
    resource: repo://src/partsmith/config.py
generated: { by: "antigravity", at: "2026-12-04T22:22:27.837Z" }
---

# CLI Commands & Configuration

`partsmith` exposes a Typer CLI (`src/partsmith/cli.py`, also runnable via `python -m partsmith`) designed for both direct terminal usage and harness automation.

---

## Output & Exit Code Contract

- **`stdout`:** Strictly machine-readable JSON payloads.
- **`stderr`:** Human-readable progress messages and diagnostics.
- **Exit codes:**
  - `0` — Success (passed Gate 1 and Gate 2 when active, or read/list commands succeeded).
  - `2` — Built / checked successfully, but Gate 1 printability linting, Gate 2 Vision critique, or escalation halted acceptance (`lint_failed`, `vision_failed`, `escalated`). Artifacts (`preview_4view.png`, `manifest.json`) are still written for inspection.
  - `1` — Missing files, invalid configuration, AST validation error, script runtime error, timeout, or LLM/ComfyUI transport error.

---

## CLI Subcommands

| Command | Behavior |
| :--- | :--- |
| `partsmith new <dir> --spec "..." [--ref-image ...] [--llm ...] [--triage-llm ...] [--vision-llm ...] [--comfy ...] [--profile ...] [--no-vision] [--no-viewer] [--config ...]` | Runs System-1 upfront routing, optional modular ComfyUI 3D pipeline, `cadkit` script generation with top-2 Recipe RAG matches, bounded stateless Gate 1 + Gate 2 verification loop, live `ocp_vscode` push, and JSONL run telemetry. |
| `partsmith edit <dir> --instruction "..." [--llm ...] [--triage-llm ...] [--vision-llm ...] [--profile ...] [--no-vision] [--no-viewer] [--config ...]` | Plans edit via System-1 (`param_patch` via AST `patch_params_ast` without invoking coder LLM, or structural `code_edit`), re-runs Gate 1 + Gate 2 verification, updates `manifest.json`, refreshes viewer, and logs telemetry. |
| `partsmith build <dir> [--profile ...] [--no-viewer] [--config ...]` | Executes `<dir>/model.py` in the isolated worker, runs Gate 1 linting, renders `<dir>/out/preview_4view.png`, extracts `PARAMS`, writes `<dir>/manifest.json`, and optionally pushes to `ocp_vscode`. |
| `partsmith check <dir> [--profile ...] [--vision] [--vision-llm ...] [--spec ...] [--config ...]` | Loads existing exported part STLs from `<dir>/out/`, runs Gate 1 checks (plus Gate 2 Vision Critic when `--vision` is passed and a vision model is configured), updates `manifest.json` if present, and emits the JSON report. |
| `partsmith inspect <dir>` | Reads and emits `<dir>/manifest.json` to `stdout`. |
| `partsmith models [--config ...] [--llm-url ...] [--comfy-url ...]` | Queries OpenAI `/models` and ComfyUI `/object_info/*` endpoints to report reachability, available LLMs, checkpoints, and configured slots. |
| `partsmith templates` | Lists all modular ComfyUI workflow templates and `cadkit` recipes as JSON. |

---

## Layered Configuration (`src/partsmith/config.py`)

`load_config(config_path=None)` merges settings in ascending precedence:

1. Built-in Pydantic defaults (`PartsmithConfig`)
2. Repository `configs/default.toml`
3. User `~/.config/partsmith/config.toml` (respecting `XDG_CONFIG_HOME`)
4. Explicit `--config <path>` file
5. `PARTSMITH_*` environment variables:
   - `PARTSMITH_LLM_BASE_URL`, `PARTSMITH_LLM_API_KEY`, `PARTSMITH_TRIAGE_BASE_URL`, `PARTSMITH_VISION_BASE_URL`
   - `PARTSMITH_COMFY_URL`, `PARTSMITH_VIEWER_HOST`, `PARTSMITH_VIEWER_PORT`
   - `PARTSMITH_CODER_MODEL`, `PARTSMITH_TRIAGE_MODEL`, `PARTSMITH_VISION_MODEL`
   - `PARTSMITH_PROFILE`, `PARTSMITH_SANDBOX_TIMEOUT_S`

### Default Printer Profile (`configs/profiles/fdm_04mm.toml`)

`load_printer_profile()` checks explicit file paths, `~/.config/partsmith/profiles/`, and `configs/profiles/`. The default `fdm_04mm` profile defines:

- Nozzle: `0.4 mm`, layer height: `0.2 mm`
- Max overhang: `45.0°`, warn area: `5.0 mm²`, error area: `25.0 mm²`
- Minimum wall thickness: `1.2 mm`, fit clearance: `0.25 mm`
- Build volume: `256.0 × 256.0 × 256.0 mm`, minimum bed contact: `25.0 mm²`
