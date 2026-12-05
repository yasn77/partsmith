---
type: "Reference"
title: "Overview & Project Goals"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T16:19:35.130Z
sources:
  - id: openwiki-source-362e06c30ccfdafd87339cb0
    resource: repo://ARCHITECTURE.md
  - id: openwiki-source-05ccef8d4cf1698187f20464
    resource: repo://pyproject.toml
  - id: openwiki-source-f67366d09891355ff6547fb1
    resource: repo://skills/partsmith/SKILL.md
  - id: openwiki-source-4014a6460241c6c4f41b0b04
    resource: repo://src/partsmith/cli.py
generated: { by: "antigravity", at: "2026-12-05T16:19:35.130Z" }
---

# Overview & Project Goals

`partsmith` is a local-first, zero-frontier-token 3D printing design engine built in Python (`>=3.12`) to turn high-level functional and organic design prompts into validated, slicer-ready 3D models.

---

## Why `partsmith` Exists

Small local LLMs (~8B parameters) struggle with sprawling B-Rep APIs, raw vertex meshes, arbitrary ComfyUI node wiring, and long multi-turn error histories. `partsmith` solves this by combining:

1. **Constrained Parametric CAD (`cadkit`):** A ~20-function micro-DSL over `build123d` and `manifold3d` with `z = 0` build-plate conventions, top-level `PARAMS = {...}` dictionaries, and mandatory part naming.
2. **Deterministic Gate 1 Linting:** Fast Python geometry math checks (`watertight`, `floating_bodies`, overhangs, wall thickness, bed contact, build volume) instead of asking an LLM to guess physical metrics.
3. **Dedicated Decision Models (Clef & Jev), Recipe RAG & Vision Critique:** Evaluates calibrated `noul`/`choice`/`score` decisions and multimodal Gate 2 checks through OpenRouter's Decisions API (`cloudflare/clef`, `cloudflare/clef-flash`, `typesafe/jev-1.14`), automatically falling back to the generative LLM (`coder_model`) if unavailable, and warning cleanly while disabling Gate 2 when the active model lacks vision support. Paired with an 8-recipe verified `cadkit` catalog and keyless/keyed OpenAI-compatible coder endpoints.
4. **Modular ComfyUI 3D & Hybrid Booleans:** Stage-split ComfyUI workflows (`Concept Image` -> optional `Multi-View` -> `Image-to-3D` + cleanup, supporting keyless or authenticated endpoints) with `/free` VRAM clearing between stages and `manifold3d` boolean integration.
5. **Interactive Named-Part Feedback & Telemetry:** Exports `.3mf`, `.step`, `.stl`, a color-coded 4-view PNG, pushes named assemblies to `ocp_viewer` / `ocp_vscode`, and logs `RunRecord` entries to JSONL alongside a portable `SKILL.md`.

---

## Build Status

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1** | `cadkit` micro-DSL, AST/subprocess sandbox, Gate 1 math linter, 2x2 contact sheet renderer, `ocp_vscode` push, config/profile loader, `build`/`check`/`inspect` CLI, `mise` + OpenWiki | **Implemented** |
| **Phase 2** | OpenAI REST client, 8-recipe `cadkit` RAG catalog, System-1 router & error triage, stateless `new`/`edit` loop, Gate 2 Vision critic, JSONL run telemetry | **Implemented** |
| **Phase 3** | ComfyUI REST client, modular per-stage templates with `/free` VRAM clearing, `manifold3d` hybrid booleans, `models`/`templates` CLI | **Implemented** |
| **Phase 4** | Portable validated [SKILL.md](../skills/partsmith/SKILL.md), dedicated OpenRouter Decisions API (`cloudflare/clef`, `typesafe/jev-1.14`) with LLM fallback & vision-unsupported warnings, keyless/env-var auth, standalone `ocp_viewer`, full 86-test suite *(MCP wrapper remains optional)* | **Implemented** |

---

## Related Pages

- [Quickstart](quickstart.md)
- [Architecture & Pipeline Design](architecture.md)
- [CLI Commands & Configuration](cli-and-configuration.md)
- [LLM, System-1 Critic & Recipe RAG](llm-and-system1.md)
- [ComfyUI Modular 3D Pipeline](comfyui-3d-pipeline.md)
- [Orchestrator, Telemetry & Harness Skill](orchestrator-telemetry-and-skill.md)
- [Development Toolchain & Testing](development-and-mise.md)
