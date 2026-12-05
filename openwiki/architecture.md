---
type: "Reference"
title: "Architecture & Pipeline Design"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T16:19:35.130Z
sources:
  - id: openwiki-source-362e06c30ccfdafd87339cb0
    resource: repo://ARCHITECTURE.md
  - id: openwiki-source-c0348a5a3fe1b582dc21b8d4
    resource: repo://src/partsmith/pipeline/orchestrator.py
generated: { by: "antigravity", at: "2026-12-05T16:19:35.130Z" }
---

# Architecture & Pipeline Design

`partsmith` is a local-first, zero-frontier-token 3D printing design engine combining parametric Code-CAD (`cadkit` on `build123d`), modular ComfyUI 3D mesh generation, deterministic geometry linting, and typed System-1 / Vision course correction.

> **Implementation Status:** Core Phases 1–4 are implemented (`cadkit` micro-DSL, AST/subprocess sandbox, Gate 1 deterministic math linter, headless color-coded 2x2 renderer, `ocp_vscode` push, layered TOML/env config, dedicated Decision API models [Clef/Jev on OpenRouter] with automatic `coder_model` fallback, OpenAI-compatible coder/triage/vision clients, proactive & reactive vision-capability detection, 8-recipe `cadkit` catalog, modular ComfyUI pipeline, stateless 3-gate `new`/`edit` orchestrator, JSONL telemetry, portable `SKILL.md`, and all 7 CLI subcommands). See [ARCHITECTURE.md](../ARCHITECTURE.md) for the full design specification.

---

## Core Design Principles

1. **CLI + Portable `SKILL.md` First (MCP-Optional Later):** Any coding harness or terminal invokes `partsmith` shell commands (`skills/partsmith/SKILL.md`) with zero idle context-window tax.
2. **Collapse Degrees of Freedom for Small Local Models:**
   - **Parametric CAD (`cadkit`):** Constrained Python micro-DSL compiled to `build123d` B-Rep solids (`mm`, Z-up, build plate at `z = 0`).
   - **Enforced `PARAMS` Dictionary:** Generated `model.py` scripts expose tunable dimensions in a top-level `PARAMS = {...}` dict literal for AST parameter patching (`patch_params_ast`).
   - **Recipe RAG (`partsmith.recipes`):** Retrieves complete verified `cadkit` recipes rather than raw library reference docs.
   - **Modular ComfyUI Templates (`partsmith.comfy`):** Pre-baked JSON templates split by stage (`Concept Image` -> optional `Multi-View` -> `Image-to-3D` + mesh cleanup) with `/free` calls between stages to clear VRAM.
3. **Stateless Short-Horizon Retries (`partsmith.pipeline.orchestrator`):** Bounded loops (max 3 Gate-1 retries + max 2 Gate-2 visual retries) passing only the current `model.py` and exact directive, plus a duplicate failure-signature circuit breaker.
4. **3-Gate Verification Funnel:**
   - **Gate 1:** Deterministic Python math linter (`trimesh` + `scipy` + `rtree`).
   - **Gate 2:** Typed Vision Critic inspecting the color-coded 2x2 contact sheet across an explicit -> Decision model (`cloudflare/clef`, `typesafe/jev-1.14`) -> fallback `coder_model` chain; warns on `stderr` and disables visual checks gracefully if the active model lacks vision support or `--no-vision` is passed.
   - **Gate 3:** Exports `.3mf`, `.step`, `.stl`, `preview_4view.png`, `manifest.json`, pushes live named assemblies to `ocp_vscode`, and appends `RunRecord` telemetry to JSONL.
5. **Shared Named-Part Vocabulary (`.label`):** Every `CadPart` enforces a unique non-empty name propagated identically to `shape.label`, `.3mf` object names, `ocp_vscode`, the 2x2 render legend, and `manifest.json`.

---

## Deployment & Hardware Topology

- **Local Client (`partsmith` + `ocp_viewer` / `ocp_vscode`):** Runs locally on the workstation, pushing live assemblies to the configured `viewer_host:viewer_port` (default `127.0.0.1:3939`, or a LAN/Tailscale IP) and emitting machine-readable JSON on `stdout` (`stderr` for diagnostics).
- **Remote / Local GPU Services & OpenRouter Decisions API (Configurable via TOML / `PARTSMITH_*` env):**
  - **Decisions API (`decision_base_url`, default `https://openrouter.ai/api/alpha/decisions`):** Queries Cloudflare Clef (`cloudflare/clef`, `cloudflare/clef-flash`, `cloudflare/clef-omni`) or TypeSafe Jev (`typesafe/jev-1.14`, `~typesafe/jev-latest`) for calibrated routing, edit planning, failure triage, and multimodal Gate 2 checks, falling back automatically to `coder_model` if unavailable.
  - **GPU 0 (`cuda:0`):** Any OpenAI-compatible LLM server (default `http://127.0.0.1:11434/v1`; works keyless with `llama-swap`/Ollama or keyed via per-role `*_api_key_env` / `PARTSMITH_*_API_KEY`) hosting coder, fallback triage, and optional Vision models.
  - **GPU 1 (`cuda:1`):** Dedicated ComfyUI HTTP endpoint (default `http://127.0.0.1:8188`; supports keyless local mode or `bearer`/`x-api-key`/`basic` auth + optional `comfy_org_api_key`) for organic 3D generation without KV-cache VRAM contention.

---

## Related Pages

- [Overview & Project Goals](overview.md)
- [cadkit Micro-DSL & Isolated Sandbox](cadkit-dsl-and-sandbox.md)
- [Gate 1 Printability Linter & Renderer](linter-and-renderer.md)
- [LLM, System-1 Critic & Recipe RAG](llm-and-system1.md)
- [ComfyUI Modular 3D Pipeline](comfyui-3d-pipeline.md)
- [Orchestrator, Telemetry & Harness Skill](orchestrator-telemetry-and-skill.md)
