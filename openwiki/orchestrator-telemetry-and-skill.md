---
type: "Reference"
title: "Orchestrator, Telemetry & Harness Skill"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-05T16:19:35.130Z
sources:
  - id: openwiki-source-f67366d09891355ff6547fb1
    resource: repo://skills/partsmith/SKILL.md
  - id: openwiki-source-c0348a5a3fe1b582dc21b8d4
    resource: repo://src/partsmith/pipeline/orchestrator.py
  - id: openwiki-source-0469354bb6a24fe48053a15a
    resource: repo://src/partsmith/pipeline/telemetry.py
generated: { by: "antigravity", at: "2026-12-05T16:19:35.130Z" }
---

# Orchestrator, Telemetry & Harness Skill

`partsmith.pipeline` (`src/partsmith/pipeline/`) coordinates the full local generation and edit loop (`orchestrator.py`) alongside structured JSONL run logging (`telemetry.py`), paired with the portable harness guide in [skills/partsmith/SKILL.md](../skills/partsmith/SKILL.md).

---

## Stateless 3-Gate Orchestrator (`src/partsmith/pipeline/orchestrator.py`)

### `run_new_pipeline(...)` & Decision Coordination (`_DecisionCoordinator`)

1. **Upfront Role & Decision Resolution (`resolve_decision_client` + `_resolve_role_clients_and_models`):** Resolves per-role OpenAI-compatible clients (`coder`, fallback `triage`, optional explicit `vision`) plus `DecisionClient` when `decision_model` is configured (`--decision-llm` or `models.decision_model`). If Decision auth is missing or `DecisionError` occurs at runtime, `_DecisionCoordinator` emits a warning on `stderr`, disables `decision_cli` for the remainder of the run, and falls back to `triage_model` (if explicitly set) or `coder_model`. `route` (with optional `--comfy` / `--ref-image` overrides) classifies into `"parametric"`, `"organic_comfy"`, or `"hybrid"`.
2. **Stage A (ComfyUI, if `organic_comfy` or `hybrid`):** Lazily instantiates `ComfyClient` with configured `comfy_auth_type` and resolved credentials only when needed, selects workflow parameters via Decision API (`select_comfy_params_decision`) or fallback LLM, and executes `run_modular_3d_pipeline` with `/free` between stages.
3. **Stage B (`model.py` Synthesis):** Wraps `organic_comfy` meshes in a canonical `PARAMS` + `import_mesh` script or invokes `generate_model_script` with top-2 Recipe RAG matches. Saves `spec.json` and `model.py`.
4. **Stage C (Bounded Stateless Loop + `evaluate_gate2_vision`):**
   - Snapshots each iteration into `history/iter_XX.py`.
   - Runs `execute_model_script(..., require_params=True)`, Gate 1 `lint_assembly_meshes`, and `render_contact_sheet`.
   - On failure (up to `max_gate1_retries = 3`), runs `_DecisionCoordinator.triage` (`triage_failure_decision` or fallback `triage_failure`, with duplicate-signature `escalate` circuit breaker), applying `patch_params_ast` on `patch_param` or stateless `fix_model_script` otherwise.
   - Once Gate 1 passes, `evaluate_gate2_vision(...)` evaluates Gate 2 across `vision_model` (explicit override) -> vision-capable `decision_model` (Clef/Jev via `critique_render_decision`) -> fallback `coder_model`. Both proactive `/models` metadata checks (`supports_vision`) and reactive error matching (`is_vision_unsupported_error`) emit a warning on `stderr` and skip Gate 2 cleanly (`vision.status = "skipped"`, exit code `0` on Gate 1 pass) when the active model lacks vision support or `--no-vision` is passed. Handles `pass`, `fix_cad` (up to `max_gate2_retries = 2`), `regenerate_comfy`, or `escalate`.
5. **Stage D (Gate 3 Handoff):** Records active `"coder"`, `"decision"`, `"triage"`, `"vision"`, and `"comfy"` models in `manifest.json`, pushes the final successful assembly to `ocp_viewer` / `ocp_vscode` if reachable and not `--no-viewer` (reporting `skipped (build failed)`, `skipped (--no-viewer)`, or `3D viewer not listening on <host>:<port>` otherwise), and appends a `RunRecord` to telemetry.

### `run_edit_pipeline(...)`

- Calls `_DecisionCoordinator.plan_edit` (`plan_edit_decision` + scalar `extract_param_updates`, or fallback `plan_edit`).
- When `mode == "param_patch"` yields non-empty `param_updates`, applies `patch_params_ast` directly—without full code regeneration—before running the shared Stage C + Stage D verification and telemetry flow.
- When `mode == "code_edit"` (or AST patch fallback), forwards the full user `instruction` plus any distinct `strategy.directive` note into `edit_model_script` so detailed multi-part instructions are preserved.

---

## JSONL Run Telemetry (`src/partsmith/pipeline/telemetry.py`)

- `RunRecord` captures `run_id`, `timestamp`, `command` (`new`/`edit`/`build`), `project_dir`, `spec_or_instruction`, `pipeline`, `profile`, `models`, `gate1_attempts`, `gate2_attempts`, `gate1_passed`, `gate2_status`, `duration_s`, `status`, `params`, `final_code`, `lint_summary`, and `vision_summary`.
- `append_run_record` / `read_run_records` append and load compact JSONL lines at `cfg.telemetry.resolved_log_path()` (`~/.local/share/partsmith/runs.jsonl` by default) for model benchmarking and future LoRA/GRPO fine-tuning.

---

## Portable Harness Skill (`skills/partsmith/SKILL.md`)

- Instructs outer harnesses to act as Lead Engineer: run `partsmith models` as preflight to check OpenAI LLM, Decision API, vision capabilities, and ComfyUI checkpoints, document `--decision-llm` / `--decision-url` Clef/Jev setup and fallback/vision-skip exit-code `0` semantics, translate casual user feedback and clicked part names into millimeter-exact specs, run one `partsmith` CLI call (referencing accurate flags and `stage2_hunyuan3d_v2_1` / `stage2_trellis2_int8` templates), inspect `manifest.json` / `out/preview_4view.png`, launch standalone `ocp_viewer` (`python -m ocp_viewer --host 0.0.0.0 --port 3939` or `mise run viewer`) for interactive part inspection, and respect `fdm_04mm` 3D-printing rules.
- Validated by `tests/unit/test_skill.py` (alongside `tests/unit/test_telemetry.py`) against frontmatter naming/length constraints, CLI subcommand coverage, and real Stage-2 ComfyUI template names.
