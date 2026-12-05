---
type: "Reference"
title: "CLI Commands & Configuration"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T16:19:35.130Z
sources:
  - id: openwiki-source-8d17a82ad5c4382d410ae2c2
    resource: repo://configs/default.toml
  - id: openwiki-source-501ec117894113c296c87794
    resource: repo://configs/profiles/fdm_04mm.toml
  - id: openwiki-source-4014a6460241c6c4f41b0b04
    resource: repo://src/partsmith/cli.py
  - id: openwiki-source-0ff430b4fcabf6e466f87eeb
    resource: repo://src/partsmith/config.py
generated: { by: "antigravity", at: "2026-12-05T16:19:35.130Z" }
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
| `partsmith new <dir> --spec "..." [--ref-image ...] [--llm ...] [--decision-llm ...] [--triage-llm ...] [--vision-llm ...] [--comfy ...] [--profile ...] [--no-vision] [--no-viewer] [--config ...]` | Runs System-1 upfront routing (via Clef/Jev Decision API or fallback LLM), optional modular ComfyUI 3D pipeline, `cadkit` script generation with top-2 Recipe RAG matches, bounded stateless Gate 1 + Gate 2 verification loop, live `ocp_vscode` push, and JSONL run telemetry. |
| `partsmith edit <dir> --instruction "..." [--llm ...] [--decision-llm ...] [--triage-llm ...] [--vision-llm ...] [--profile ...] [--no-vision] [--no-viewer] [--config ...]` | Plans edit via System-1 (`param_patch` via AST `patch_params_ast` using scalar extraction, or structural `code_edit`), re-runs Gate 1 + Gate 2 verification, updates `manifest.json`, refreshes viewer, and logs telemetry. |
| `partsmith build <dir> [--profile ...] [--no-viewer] [--config ...]` | Executes `<dir>/model.py` in the isolated worker, runs Gate 1 linting, renders `<dir>/out/preview_4view.png`, extracts `PARAMS`, writes `<dir>/manifest.json`, and optionally pushes to `ocp_vscode`. |
| `partsmith check <dir> [--profile ...] [--vision] [--decision-llm ...] [--vision-llm ...] [--spec ...] [--config ...]` | Loads existing exported part STLs from `<dir>/out/`, runs Gate 1 checks (plus Gate 2 visual checks via `evaluate_gate2_vision` across `vision_model`, `decision_model`, or `coder_model` when `--vision` is passed, warning and skipping cleanly if vision is unsupported), updates `manifest.json` if present, and emits the JSON report. |
| `partsmith inspect <dir>` | Reads and emits `<dir>/manifest.json` to `stdout`. |
| `partsmith models [--config ...] [--llm-url ...] [--decision-url ...] [--comfy-url ...]` | Queries OpenAI `/models` (including `vision_models` capability hints), conditionally probes the OpenRouter Decisions catalog (`decision` section when configured or `--decision-url` is passed), and checks ComfyUI `/system_stats` + `/object_info/*` to report reachability, auth status (`auth_configured`, `auth_type`, `org_api_key_configured`), available models, checkpoints, and configured slots without leaking secrets. |
| `partsmith templates` | Lists all modular ComfyUI workflow templates and `cadkit` recipes as JSON. |

---

## Layered Configuration (`src/partsmith/config.py`)

`load_config(config_path=None)` merges settings in ascending precedence:

1. Built-in Pydantic defaults (`PartsmithConfig`)
2. Repository `configs/default.toml`
3. User `~/.config/partsmith/config.toml` (respecting `XDG_CONFIG_HOME`)
4. Explicit `--config <path>` file
5. `PARTSMITH_*` environment variables (where setting a direct `PARTSMITH_*_API_KEY` clears the corresponding TOML `*_api_key_env`):
   - OpenAI roles: `PARTSMITH_LLM_BASE_URL`, `PARTSMITH_LLM_API_KEY`, `PARTSMITH_LLM_API_KEY_ENV`, `PARTSMITH_TRIAGE_BASE_URL`, `PARTSMITH_TRIAGE_API_KEY`, `PARTSMITH_TRIAGE_API_KEY_ENV`, `PARTSMITH_VISION_BASE_URL`, `PARTSMITH_VISION_API_KEY`, `PARTSMITH_VISION_API_KEY_ENV`
   - Decision API (Clef / Jev): `PARTSMITH_DECISION_BASE_URL` (default `https://openrouter.ai/api/alpha/decisions`), `PARTSMITH_DECISION_API_KEY`, `PARTSMITH_DECISION_API_KEY_ENV`, `PARTSMITH_DECISION_MODEL` (plus automatic `OPENROUTER_API_KEY` fallback on `openrouter.ai`)
   - ComfyUI: `PARTSMITH_COMFY_URL`, `PARTSMITH_COMFY_API_KEY`, `PARTSMITH_COMFY_API_KEY_ENV`, `PARTSMITH_COMFY_AUTH_TYPE` (`bearer` \| `x-api-key` \| `basic`), `PARTSMITH_COMFY_ORG_API_KEY`, `PARTSMITH_COMFY_ORG_API_KEY_ENV`
   - Viewer & runtime: `PARTSMITH_VIEWER_HOST`, `PARTSMITH_VIEWER_PORT`, `PARTSMITH_CODER_MODEL`, `PARTSMITH_DECISION_MODEL`, `PARTSMITH_TRIAGE_MODEL`, `PARTSMITH_VISION_MODEL`, `PARTSMITH_PROFILE`, `PARTSMITH_SANDBOX_TIMEOUT_S`, `PARTSMITH_LLM_TIMEOUT_S` (controls `RetriesConfig.llm_timeout_s`, default `300s`, passed to OpenAI client calls in both `orchestrator` and `check --vision` to allow cold `llama-swap` model swaps)

### Endpoint Authentication & Env-Var Secret Indirection

- **Keyless by Default:** Leaving `*_api_key` and `*_api_key_env` empty omits `Authorization` / `X-API-Key` headers for local `llama-swap`, Ollama, vLLM, and unauthenticated ComfyUI servers.
- **Env-Var Indirection:** Credentials can be supplied via `*_api_key_env = "VAR_NAME"` or inline `*_api_key = "env:VAR_NAME"`. Secrets are resolved lazily by `EndpointsConfig.effective_*_api_key()` when a remote call is built so offline commands (`build`, `inspect`, `templates`) do not fail on unset runtime variables.
- **Decision API Key Resolution (`effective_decision_api_key` / `decision_requires_auth`):** Reads explicit `decision_api_key` / `decision_api_key_env` first, otherwise automatically checks `OPENROUTER_API_KEY` when `decision_base_url` targets `openrouter.ai` (returning `""` without raising when unset so the pipeline can fall back to `coder_model` cleanly). `decision_requires_auth()` returns `True` for `openrouter.ai`, `api.typesafe.ai`, or when `decision_api_key_env` is configured.
- **Cross-Host Role Key Isolation:** `effective_triage_api_key()` and `effective_vision_api_key()` inherit `llm_api_key` only when the role points to the same base URL as `llm_base_url` (or leaves its URL empty); different host URLs never receive the primary LLM key automatically.
- **ComfyUI Auth Modes:** `comfy_auth_type` supports `"bearer"` (`Authorization: Bearer`), `"x-api-key"` (`X-API-Key`), and `"basic"` (`Authorization: Basic` over `user:pass`), plus optional `comfy_org_api_key` / `comfy_org_api_key_env` passed as `extra_data.api_key_comfy_org` on `POST /prompt`.

### Default Printer Profile (`configs/profiles/fdm_04mm.toml`)

`load_printer_profile()` checks explicit file paths, `~/.config/partsmith/profiles/`, and `configs/profiles/`. The default `fdm_04mm` profile defines:

- Nozzle: `0.4 mm`, layer height: `0.2 mm`
- Max overhang: `45.0°`, warn area: `5.0 mm²`, error area: `25.0 mm²`
- Minimum wall thickness: `1.2 mm`, fit clearance: `0.25 mm`
- Build volume: `256.0 × 256.0 × 256.0 mm`, minimum bed contact: `25.0 mm²`
