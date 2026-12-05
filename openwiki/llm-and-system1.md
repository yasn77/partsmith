---
type: "Reference"
title: "LLM, System-1 Critic & Recipe RAG"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T16:19:35.130Z
sources:
  - id: openwiki-source-eccb1c06c12db60e664f2f0a
    resource: repo://src/partsmith/llm/client.py
  - id: openwiki-source-a917ade339b60c326df76795
    resource: repo://src/partsmith/llm/coder.py
  - id: openwiki-source-134f520fb0705de2345c84bf
    resource: repo://src/partsmith/llm/decisions.py
  - id: openwiki-source-84e1c364c8a747726b513427
    resource: repo://src/partsmith/llm/router.py
  - id: openwiki-source-0bbd960e043890472e74d014
    resource: repo://src/partsmith/llm/schemas.py
  - id: openwiki-source-543fa9eaa5c10651355bbf1f
    resource: repo://src/partsmith/llm/triage.py
  - id: openwiki-source-e678f2cbff3db3b1e840725e
    resource: repo://src/partsmith/llm/vision_critic.py
  - id: openwiki-source-f2af16a8bcbdf6d12b629aab
    resource: repo://src/partsmith/recipes/retriever.py
generated: { by: "antigravity", at: "2026-12-05T16:19:35.130Z" }
---

# LLM, System-1 Critic & Recipe RAG

`partsmith.llm` (`src/partsmith/llm/`) and `partsmith.recipes` (`src/partsmith/recipes/`) combine strict typed System-1 classification/critique with verified `cadkit` recipe retrieval to make small local models (~8B) reliable at 3D-printable CAD generation.

---

## OpenAI-Compatible Client & Strict Schemas

- **`OpenAICompatClient` (`src/partsmith/llm/client.py`):**
  - Talks to any OpenAI-compatible server (`llama-swap`, Ollama, vLLM, `llama.cpp`, OpenAI, OpenRouter) over OpenAI REST routes (`GET /models`, `POST /chat/completions`), omitting the `Authorization` header when `api_key` is empty and attaching `Authorization: Bearer <token>` when set.
  - Exposes `list_models_metadata()`, cached `supports_vision(model)` (`model_supports_vision_from_metadata()` checking `capabilities.vision`, `architecture.input_modalities`, and `architecture.modality`), and `is_vision_unsupported_error()` (matching `image input is not supported`, `mmproj`, and provider image-rejection errors).
  - `chat_json(...)` requests `response_format={"type": "json_schema", "json_schema": {"strict": True, ...}}` built via `strict_json_schema(...)` (recursive `additionalProperties: False` and `required = list(properties.keys())` on object schemas with defined properties), automatically falling back to `{"type": "json_object"}` on HTTP 400/422 responses.
  - `chat_vision_json(...)` base64-encodes `preview_4view.png` (`data:image/png;base64,...`) in an OpenAI multimodal `image_url` message.
  - Strips optional `<think>...</think>` blocks and markdown code fences before Pydantic validation or Python extraction (`extract_python_code`).
- **`DecisionClient` (`src/partsmith/llm/decisions.py`):**
  - Talks to OpenRouter's Decisions API (`POST /api/alpha/decisions`, normalized from base/OpenRouter URLs) or direct TypeSafe System One endpoints (`POST /v1/systemone`) supporting Cloudflare **Clef** (`cloudflare/clef`, `cloudflare/clef-flash`, `cloudflare/clef-omni`) and TypeSafe **Jev** (`typesafe/jev-1.14`, `~typesafe/jev-latest`, `typesafe/jev-1.13`).
  - Evaluates typed `noul` (`NoulAnswer`), `choice` (`ChoiceAnswer`), and `score` (`ScoreAnswer`) questions against text, JSON, or multimodal array states (`state = [plain_text, {"type": "image_url", ...}]`), raising `DecisionError` on HTTP failures or `refusal` answers.
  - `prepare_decision_image_data_url()` enforces Jev pixel bounds (`256..1568` px per side) and Clef/Workers AI byte limits (`<= 260 KB` PNG or adaptive JPEG recompression), adding `TypeSafe-Danger-Zone-Images: true` only when targeting `api.typesafe.ai`.
  - Queries `GET /api/v1/models?output_modalities=decisions` via `list_models_metadata()` / cached `supports_vision()`.
- **Typed Schemas (`src/partsmith/llm/schemas.py`):** `RouteDecision`, `EditStrategy`, `ParamPatch`, `TriageDiagnosis`, `VisionIssue`, `VisionVerdict`, and `ComfySelection` (all `extra="forbid"`).

---

## System-1 Roles & `cadkit` Coder

- **Router & Edit Planner (`src/partsmith/llm/router.py`):**
  - `route_design_decision(...)` / fallback `route_design(...)` classify specs into `"parametric"`, `"organic_comfy"`, or `"hybrid"`, selecting ComfyUI template and ranked `recipe_tags`.
  - `plan_edit_decision(...)` / fallback `plan_edit(...)` choose `"param_patch"` vs. `"code_edit"` (with `extract_param_updates(...)` using `ParamPatch` filtered to existing `PARAMS` keys for scalar diffs).
  - `select_comfy_params_decision(...)` / fallback `select_comfy_params(...)` select ComfyUI template, `use_multiview`, and target polygon count.
- **Error Triage & Circuit Breaker (`src/partsmith/llm/triage.py`):**
  - `failure_signature(...)` computes a normalized SHA-256 fingerprint over error text and sorted Gate 1 issue tokens.
  - `triage_failure_decision(...)` / fallback `triage_failure(...)` trip an immediate `escalate` circuit breaker if the current signature already appears in `previous_signatures`; the Decision adapter prioritizes high-signal `error_text` and compact `lint_issues` before `code_excerpt` to respect Clef's 2,000-token text window.
- **Gate 2 Vision Critic (`src/partsmith/llm/vision_critic.py`):**
  - `critique_render_decision(...)` evaluates multimodal `preview_4view.png` states via calibrated `matches_spec`, `action`, 5 visual defect `noul` checks, and `affected_part`; `critique_render(...)` provides the OpenAI chat-vision path.
- **`cadkit` Coder (`src/partsmith/llm/coder.py`):**
  - Embeds `CADKIT_CHEATSHEET` (micro-DSL signatures, `PARAMS = {...}` rule, `z = 0`, `.label`, `teardrop=True`, `chamfer_base`, 2D-only `sketch_extrude` tuples, local-origin rotate-first `place()` semantics, and explicit `add()` vs. `cut()` pocket/slot distinction) in `generate_model_script`, stateless `fix_model_script`, and `edit_model_script`.

---

## Verified Recipe RAG (`src/partsmith/recipes/`)

`RecipeRetriever` (`src/partsmith/recipes/retriever.py`) indexes 8 runnable, Gate-1-verified `cadkit` scripts under `src/partsmith/recipes/catalog/`:

- `l_bracket_gusset.py`, `enclosure_open_box.py`, `wall_mount_teardrop.py`, `cable_clip_clamp.py`, `snap_fit_lid.py`, `flange_adapter_revolve.py`, `grid_tray_organizer.py`, `hybrid_plinth_base.py`.
- `retrieve(query, tags=..., top_k=2)` scores exact tag matches (`+3.0`) plus token overlap across metadata (`+1.0`), injecting top matching complete scripts into `generate_model_script`.
