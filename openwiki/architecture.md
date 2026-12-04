---
type: "Reference"
title: "Architecture & Pipeline Design"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-04T22:22:27.837Z
sources:
  - id: openwiki-source-362e06c30ccfdafd87339cb0
    resource: repo://ARCHITECTURE.md
  - id: openwiki-source-c0348a5a3fe1b582dc21b8d4
    resource: repo://src/partsmith/pipeline/orchestrator.py
generated: { by: "antigravity", at: "2026-12-04T22:22:27.837Z" }
---

# Architecture & Pipeline Design

`partsmith` is a local-first, zero-frontier-token 3D printing design engine combining parametric Code-CAD (`cadkit` on `build123d`), modular ComfyUI 3D mesh generation, deterministic geometry linting, and typed System-1 / Vision course correction.

> **Implementation Status:** Core Phases 1–4 are implemented (`cadkit` micro-DSL, AST/subprocess sandbox, Gate 1 deterministic math linter, headless color-coded 2x2 renderer, `ocp_vscode` push, layered TOML/env config, OpenAI-compatible System-1 router/triage & Vision critic, 8-recipe `cadkit` catalog, modular ComfyUI pipeline, stateless 3-gate `new`/`edit` orchestrator, JSONL telemetry, portable `SKILL.md`, and all 7 CLI subcommands). See [ARCHITECTURE.md](../ARCHITECTURE.md) for the full design specification.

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
   - **Gate 2:** Typed local Vision Critic inspecting the color-coded 2x2 contact sheet; auto-runs when `vision_model` is configured and skips gracefully with a manifest note if unset or `--no-vision` is passed.
   - **Gate 3:** Exports `.3mf`, `.step`, `.stl`, `preview_4view.png`, `manifest.json`, pushes live named assemblies to `ocp_vscode`, and appends `RunRecord` telemetry to JSONL.
5. **Shared Named-Part Vocabulary (`.label`):** Every `CadPart` enforces a unique non-empty name propagated identically to `shape.label`, `.3mf` object names, `ocp_vscode`, the 2x2 render legend, and `manifest.json`.

---

## Deployment & Hardware Topology

- **Local Client (`partsmith` + `ocp_vscode`):** Runs locally on the workstation, pushing live assemblies to `127.0.0.1:3939` and emitting machine-readable JSON on `stdout` (`stderr` for diagnostics).
- **Remote / Local GPU Services (Configurable via TOML / `PARTSMITH_*` env):**
  - **GPU 0 (`cuda:0`):** OpenAI-compatible LLM server (default `http://127.0.0.1:11434/v1`) hosting the ~8B coder LLM and typed System-1 / Vision models.
  - **GPU 1 (`cuda:1`):** Dedicated ComfyUI HTTP/WebSocket endpoint (default `http://127.0.0.1:8188`) for organic 3D generation without KV-cache VRAM contention.

---

## Related Pages

- [Overview & Project Goals](overview.md)
- [cadkit Micro-DSL & Isolated Sandbox](cadkit-dsl-and-sandbox.md)
- [Gate 1 Printability Linter & Renderer](linter-and-renderer.md)
- [LLM, System-1 Critic & Recipe RAG](llm-and-system1.md)
- [ComfyUI Modular 3D Pipeline](comfyui-3d-pipeline.md)
- [Orchestrator, Telemetry & Harness Skill](orchestrator-telemetry-and-skill.md)
