---
type: "Reference"
title: "Development Toolchain & Testing"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T16:19:35.130Z
sources:
  - id: openwiki-source-8037e2358a2c4f9b2c722a11
    resource: repo://AGENTS.md
  - id: openwiki-source-72b5d686f860ea86c8592080
    resource: repo://mise.toml
  - id: openwiki-source-afaa399e910227a7779bb315
    resource: repo://tests/integration/test_cli_full.py
  - id: openwiki-source-7ca83aa141bee45522fb052e
    resource: repo://tests/integration/test_cli_phase1.py
  - id: openwiki-source-999e7c9106f00b50cb0fe764
    resource: repo://tests/unit/test_config.py
  - id: openwiki-source-72072c2729da33f3389f230f
    resource: repo://tests/unit/test_llm.py
  - id: openwiki-source-0d77571c330c0aea6ce2e58e
    resource: repo://tests/unit/test_recipes.py
generated: { by: "antigravity", at: "2026-12-05T16:19:35.130Z" }
---

# Development Toolchain & Testing

`partsmith` uses `mise` (`mise.toml`) as the single source of truth for Python version management, virtual environment provisioning, linting, formatting, and test tasks.

---

## Toolchain (`mise.toml`)

- **Tools:** `python = "3.12"`, `uv = "latest"`, `ruff = "latest"`
- **Auto-managed Virtualenv:** `_.python.venv = { path = ".venv", create = true }`
- **Standardized Tasks:**
  - `mise run install` — `uv pip install -e '.[dev]'`
  - `mise run install-all` — `uv pip install -e '.[dev,viewer]'` (adds optional `ocp-viewer` and `ocp-vscode`)
  - `mise run lint` — `ruff check src tests`
  - `mise run fmt` — `ruff format src tests`
  - `mise run test` — `pytest -v`
  - `mise run check` — runs `lint` and `test` (required before finishing any task)
  - `mise run viewer` — launches standalone `ocp_viewer` 3D viewer on `0.0.0.0:3939`

---

## Packaging (`pyproject.toml`)

- Built with `hatchling` from `src/partsmith`.
- `requires-python = ">=3.12"`.
- Core runtime libraries: `build123d>=0.9.0`, `trimesh>=4.4.0`, `manifold3d>=3.0.0`, `numpy>=1.26.0`, `scipy>=1.13.0`, `networkx>=3.0`, `lxml>=5.0.0`, `rtree>=1.2.0`, `Pillow>=10.0.0`, `pydantic>=2.7.0`, `typer>=0.12.0`, `httpx>=0.27.0`.

---

## Testing Suite (`tests/`)

- **Unit tests (`tests/unit/`):**
  - `test_config.py` — layered TOML loading, env overrides, OpenRouter/Decision API key resolution (`OPENROUTER_API_KEY`, `PARTSMITH_DECISION_*`), and printer profile resolution.
  - `test_cadkit.py` — primitives resting on `z = 0`, watertightness, `heatset_boss`, teardrop holes, counterbores, fillets/chamfers/shelling, patterns, `manifold3d` hybrid booleans, and `push_to_viewer` (`ocp_viewer` preference and `host` forwarding).
  - `test_sandbox.py` — AST import/call allowlist, `PARAMS` extraction/patching, isolated execution, and timeout enforcement.
  - `test_linter.py` — watertightness, disconnected shells, floating parts, stacked assemblies, bed alignment, build volume, 90-degree overhang vs. teardrop pass, and thin-wall checks.
  - `test_render.py` — 2x2 contact sheet dimensions, PNG validity, and non-blank part rendering.
  - `test_llm.py` — mocked `OpenAICompatClient` (`json_schema` + 400/422 fallback, `supports_vision()`, `is_vision_unsupported_error()`), `DecisionClient` (Clef & Jev `/api/alpha/decisions` queries, `prepare_decision_image_data_url()` bounds & compression, TypeSafe headers, refusals), and Clef/Jev routing/edit/triage/Gate 2 adapters.
  - `test_recipes.py` — `RecipeRetriever` ranking plus live AST, sandbox execution, and Gate 1 validation across all 8 catalog recipes.
  - `test_comfy.py` — `ComfyTemplateRegistry`, mocked `ComfyClient`, modular Stage 1 -> `/free` -> optional Stage 1b -> Stage 2 -> `/free` flows.
  - `test_telemetry.py` — JSONL `RunRecord` roundtrips and `skills/partsmith/SKILL.md` frontmatter/command checks.
  - `test_skill.py` — `skill-creator` `quick_validate.py` frontmatter length/character constraints, CLI subcommand documentation, and Stage-2 ComfyUI template parity checks.
- **Integration tests (`tests/integration/`):**
  - `test_cli_phase1.py` — `partsmith build`, `inspect`, and `check`, verifying `.3mf` XML (`3D/3dmodel.model`) contains every part `.label`, plus exit code `2` on Gate 1 failures.
  - `test_cli_full.py` — end-to-end `new` (parametric with Gate 1 triage + Gate 2 Vision `fix_cad`), Clef & Jev OpenRouter Decision API happy paths, missing-key/503 Decision fallback to `coder_model`, proactive & reactive vision-unsupported warnings/skips, fast-path `edit` (AST `PARAMS` patch), hybrid ComfyUI + `manifold3d` boolean pipelines, `models`, `templates`, and `check --vision`.

---

## Agent Rules (`AGENTS.md`)

- Use `mise` tasks instead of ad-hoc venvs or global Python installs.
- Verify external library docs against Context7, DeepWiki, or Web Search.
- Keep `openwiki/` synchronized via the OpenWiki MCP lifecycle after architectural, module, or CLI changes, and never manually edit OpenWiki-owned metadata or sidecars.
