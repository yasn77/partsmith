---
type: "Reference"
title: "LLM, System-1 Critic & Recipe RAG"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-04T22:22:27.837Z
sources:
  - id: openwiki-source-eccb1c06c12db60e664f2f0a
    resource: repo://src/partsmith/llm/client.py
  - id: openwiki-source-0bbd960e043890472e74d014
    resource: repo://src/partsmith/llm/schemas.py
  - id: openwiki-source-543fa9eaa5c10651355bbf1f
    resource: repo://src/partsmith/llm/triage.py
  - id: openwiki-source-e678f2cbff3db3b1e840725e
    resource: repo://src/partsmith/llm/vision_critic.py
  - id: openwiki-source-f2af16a8bcbdf6d12b629aab
    resource: repo://src/partsmith/recipes/retriever.py
generated: { by: "antigravity", at: "2026-12-04T22:22:27.837Z" }
---

# LLM, System-1 Critic & Recipe RAG

`partsmith.llm` (`src/partsmith/llm/`) and `partsmith.recipes` (`src/partsmith/recipes/`) combine strict typed System-1 classification/critique with verified `cadkit` recipe retrieval to make small local models (~8B) reliable at 3D-printable CAD generation.

---

## OpenAI-Compatible Client & Strict Schemas

- **`OpenAICompatClient` (`src/partsmith/llm/client.py`):**
  - Talks to Ollama, vLLM, or `llama.cpp` over OpenAI REST routes (`GET /models`, `POST /chat/completions`).
  - `chat_json(...)` requests `response_format={"type": "json_schema", "json_schema": {"strict": True, ...}}` built via `strict_json_schema(...)` (recursive `additionalProperties: False` on object schemas with defined properties), automatically falling back to `{"type": "json_object"}` on HTTP 400/422 responses.
  - `chat_vision_json(...)` base64-encodes `preview_4view.png` (`data:image/png;base64,...`) in an OpenAI multimodal `image_url` message.
  - Strips optional `<think>...</think>` blocks and markdown code fences before Pydantic validation or Python extraction (`extract_python_code`).
- **Typed Schemas (`src/partsmith/llm/schemas.py`):** `RouteDecision`, `EditStrategy`, `TriageDiagnosis`, `VisionIssue`, `VisionVerdict`, and `ComfySelection` (all `extra="forbid"`).

---

## System-1 Roles & `cadkit` Coder

- **Router & Edit Planner (`src/partsmith/llm/router.py`):**
  - `route_design(...)` classifies specs into `"parametric"`, `"organic_comfy"`, or `"hybrid"`, selecting ComfyUI template and recipe tags.
  - `plan_edit(...)` chooses `"param_patch"` (scalar updates to existing `PARAMS` keys) vs. `"code_edit"` (structural script modification).
  - `select_comfy_params(...)` chooses ComfyUI template, clean-background `concept_prompt`, `use_multiview`, `seed`, and `target_faces`.
- **Error Triage & Circuit Breaker (`src/partsmith/llm/triage.py`):**
  - `failure_signature(...)` computes a normalized SHA-256 fingerprint over error text and sorted Gate 1 issue tokens.
  - `triage_failure(...)` trips an immediate `escalate` circuit breaker if the current signature already appears in `previous_signatures`; otherwise classifies into `patch_param`, `switch_to_chamfer`, `simplify_feature`, `fix_code`, or `escalate`.
- **Gate 2 Vision Critic (`src/partsmith/llm/vision_critic.py`):**
  - `critique_render(...)` inspects the color-coded 2x2 contact sheet (`Front`, `Side`, `Top`, `Isometric`) against the spec and named-part legend to emit `VisionVerdict` (`pass`, `fix_cad`, `regenerate_comfy`, or `escalate`).
- **`cadkit` Coder (`src/partsmith/llm/coder.py`):**
  - Embeds `CADKIT_CHEATSHEET` (micro-DSL signatures, `PARAMS = {...}` rule, `z = 0`, `.label`, `teardrop=True`, `chamfer_base`) in `generate_model_script`, stateless `fix_model_script`, and `edit_model_script`.

---

## Verified Recipe RAG (`src/partsmith/recipes/`)

`RecipeRetriever` (`src/partsmith/recipes/retriever.py`) indexes 8 runnable, Gate-1-verified `cadkit` scripts under `src/partsmith/recipes/catalog/`:

- `l_bracket_gusset.py`, `enclosure_open_box.py`, `wall_mount_teardrop.py`, `cable_clip_clamp.py`, `snap_fit_lid.py`, `flange_adapter_revolve.py`, `grid_tray_organizer.py`, `hybrid_plinth_base.py`.
- `retrieve(query, tags=..., top_k=2)` scores exact tag matches (`+3.0`) plus token overlap across metadata (`+1.0`), injecting top matching complete scripts into `generate_model_script`.
