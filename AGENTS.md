# `partsmith` Agent Guidelines (`AGENTS.md`)

`partsmith` is a local-first, zero-frontier-token 3D printing design CLI combining parametric Code-CAD (`cadkit` on `build123d`), modular ComfyUI 3D mesh generation, deterministic Gate 1 geometry math linting, and typed System-1 / Vision course correction.

Read [ARCHITECTURE.md](file:///home/yasser/git/yasn77/partsmith/ARCHITECTURE.md) before making architectural changes.

---

## 1. Environment, Tooling & Tasks (`mise`)

- **`mise` owns all Python versions, virtual environments, tools, and project tasks** via `mise.toml` (`python = "3.12"`, `uv`, `ruff`, `.venv`).
- Do **not** install packages into global system Python or invent ad-hoc venv paths.
- Use standardized `mise` tasks:
  - `mise run install` — install editable package + dev dependencies into `.venv`
  - `mise run install-all` — also install optional `ocp-vscode` viewer support
  - `mise run lint` — `ruff check src tests`
  - `mise run fmt` — `ruff format src tests`
  - `mise run test` — `pytest -v`
  - `mise run check` — runs `lint` and `test` (required before finishing any task)
  - `mise run viewer` — start standalone `ocp_vscode` viewer on port `3939`

---

## 2. Repository Knowledge Base (`OpenWiki`)

- `openwiki/` is the persistent, structured knowledge base for this repository.
- **Keep OpenWiki synchronized:** Whenever you add, rename, or materially change modules, CLI commands, `cadkit` APIs, ComfyUI templates, or architectural behavior, update `openwiki/` using the OpenWiki MCP lifecycle:
  1. `openwiki_begin(root="/home/yasser/git/yasn77/partsmith", mode="update")` (or `"init"` if uninitialized)
  2. `openwiki_submit_plan(...)`
  3. Repeat `openwiki_next_page(...)` → inspect source & write target Markdown page → `openwiki_submit_page(...)`
  4. `openwiki_finish(...)` (only report success after `finish` returns complete)
- **Never** manually edit OpenWiki-owned sidecars, indexes, logs, provenance files, or run metadata.

---

## 3. Up-to-Date Dependency Docs

Do **not** rely on stale training knowledge for library signatures or tool behavior (`build123d`, `cadquery-ocp`, `trimesh`, `manifold3d`, `ocp_vscode`, `pydantic`, `typer`, `httpx`, `mise`, ComfyUI). Always verify against current documentation using:
- **Context7** (`find-docs` skill / `npx ctx7@latest`)
- **DeepWiki MCP** (`ask_wiki_question` / `read_wiki_structure` / `read_wiki_contents`)
- **Web Search** when needed for recent releases or edge cases

---

## 4. Core `partsmith` Engineering Invariants

1. **Coordinate & Unit System:** All geometry uses **millimeters (`mm`)**, **Z-up**, with the build plate at **`z = 0`**. Default primitives rest on `z = 0` centered in X/Y.
2. **Shared Named-Part Vocabulary (`.label`):** Every `CadPart` and boolean output must have an explicit, unique `name` propagated to `shape.label`, `.3mf` object names, the color-coded 2×2 render legend, `ocp_vscode`, and `manifest.json`.
3. **Top-Level `PARAMS` Dict:** LLM-generated `model.py` scripts define tunable dimensions in a top-level `PARAMS = {...}` literal dictionary so System-1 can patch dimensions via safe AST updates.
4. **Sandbox Isolation:** Untrusted `model.py` scripts must execute inside the isolated subprocess worker (`partsmith.cadkit._worker`) with AST import allowlisting (`cadkit`, `math`, `numpy`) and a hard timeout (`30s` default).
5. **CLI I/O Contract:** Machine-readable JSON goes strictly to `stdout`; progress, diagnostics, and logs go to `stderr`.
6. **Bounded Stateless Retries:** Keep repair loops stateless (current `model.py` + exact directive only) and bounded (max 3 Gate-1 retries, max 2 Gate-2 visual retries). Dedicated Decision models (Clef/Jev via OpenRouter Decisions API) handle System-1 routing/triage/Gate 2 first when configured and fall back to the generative `coder_model` if unavailable. Gate 2 checks explicit `vision_model` -> vision-capable `decision_model` -> `coder_model`, and warns + disables visual checks gracefully if the active model lacks vision support or `--no-vision` is passed.
7. **Deterministic First:** Never ask an LLM to guess geometry facts (`watertight`, `overhang_deg`, `min_wall_mm`, `bed_contact_mm2`, bounding box) that Gate 1 computes deterministically in Python.

<!-- OPENWIKI:START -->

## OpenWiki

This repository has a generated `openwiki/` evidence index. It is optional just-in-time context, not required startup reading.

- Do not enumerate, preload, or search wikis at task start. Use retrieval when the user asks for it, when unfamiliar architecture or dependency behavior materially affects the task, or when source inspection leaves an important uncertainty. Stop once the question is grounded.
- When those conditions apply and OpenWiki retrieval tools are available, use `openwiki_search` for just-in-time context and `openwiki_read` for the relevant complete sections. If search returns `workspace_required`, ask which listed workspace to use and retry with its ID.
- Use `openwiki_list_workspaces` or `openwiki_list_wikis` when workspace membership itself needs to be discovered.
- If the retrieval tools are unavailable, read `openwiki/quickstart.md` and follow its links to the relevant pages.
- Treat source code and tests as authoritative. A brief's unknowns and review items are verification gaps, not automatic requirements.
- Prefer the narrowest quiet validation that proves the changed behavior. Preserve complete failure output.

Use the repository's documented maintenance process to refresh generated pages after source changes. Check its configuration and completed runs before relying on automatic updates. Do not hand-edit generated OpenWiki pages unless explicitly asked; prefer updating source code/docs and letting OpenWiki regenerate.

<!-- OPENWIKI:END -->
