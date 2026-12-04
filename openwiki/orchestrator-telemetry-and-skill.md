---
type: "Reference"
title: "Orchestrator, Telemetry & Harness Skill"
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-04T22:22:27.837Z
sources:
  - id: openwiki-source-f67366d09891355ff6547fb1
    resource: repo://skills/partsmith/SKILL.md
  - id: openwiki-source-c0348a5a3fe1b582dc21b8d4
    resource: repo://src/partsmith/pipeline/orchestrator.py
  - id: openwiki-source-0469354bb6a24fe48053a15a
    resource: repo://src/partsmith/pipeline/telemetry.py
generated: { by: "antigravity", at: "2026-12-04T22:22:27.837Z" }
---

# Orchestrator, Telemetry & Harness Skill

`partsmith.pipeline` (`src/partsmith/pipeline/`) coordinates the full local generation and edit loop (`orchestrator.py`) alongside structured JSONL run logging (`telemetry.py`), paired with the portable harness guide in [skills/partsmith/SKILL.md](../skills/partsmith/SKILL.md).

---

## Stateless 3-Gate Orchestrator (`src/partsmith/pipeline/orchestrator.py`)

### `run_new_pipeline(...)`

1. **Upfront System-1 Routing:** Invokes `route_design` (with optional `--comfy` / `--ref-image` overrides) to choose `"parametric"`, `"organic_comfy"`, or `"hybrid"`.
2. **Stage A (ComfyUI, if `organic_comfy` or `hybrid`):** Selects workflow parameters via `select_comfy_params` and executes `run_modular_3d_pipeline` with `/free` between stages.
3. **Stage B (`model.py` Synthesis):** Wraps `organic_comfy` meshes in a canonical `PARAMS` + `import_mesh` script or invokes `generate_model_script` with top-2 Recipe RAG matches. Saves `spec.json` and `model.py`.
4. **Stage C (Bounded Stateless Loop):**
   - Snapshots each iteration into `history/iter_XX.py`.
   - Runs `execute_model_script(..., require_params=True)`, Gate 1 `lint_assembly_meshes`, and `render_contact_sheet`.
   - On failure (up to `max_gate1_retries = 3`), runs System-1 `triage_failure` (with duplicate-signature `escalate` circuit breaker), applying `patch_params_ast` on `patch_param` or stateless `fix_model_script` otherwise.
   - Once Gate 1 passes, runs Gate 2 `critique_render` (auto-skipped with a manifest note if `vision_model` is unset or `--no-vision` is passed). Handles `pass`, `fix_cad` (up to `max_gate2_retries = 2`, looping back through Gate 1), `regenerate_comfy` (incremented seed + hint), or `escalate`.
5. **Stage D (Gate 3 Handoff):** Pushes the final assembly to `ocp_vscode` if reachable and not `--no-viewer`, writes `manifest.json`, and appends a `RunRecord` to telemetry.

### `run_edit_pipeline(...)`

- Calls System-1 `plan_edit(instruction, current_params, part_names)`.
- When `mode == "param_patch"`, applies `patch_params_ast` directly—bypassing the coder LLM completely—before running the shared Stage C + Stage D verification and telemetry flow.

---

## JSONL Run Telemetry (`src/partsmith/pipeline/telemetry.py`)

- `RunRecord` captures `run_id`, `timestamp`, `command` (`new`/`edit`/`build`), `project_dir`, `spec_or_instruction`, `pipeline`, `profile`, `models`, `gate1_attempts`, `gate2_attempts`, `gate1_passed`, `gate2_status`, `duration_s`, `status`, `params`, `final_code`, `lint_summary`, and `vision_summary`.
- `append_run_record` / `read_run_records` append and load compact JSONL lines at `cfg.telemetry.resolved_log_path()` (`~/.local/share/partsmith/runs.jsonl` by default) for model benchmarking and future LoRA/GRPO fine-tuning.

---

## Portable Harness Skill (`skills/partsmith/SKILL.md`)

- Instructs outer harnesses to act as Lead Engineer: translate casual user feedback and clicked part names into millimeter-exact specs, run one `partsmith` CLI call, inspect `manifest.json` / `out/preview_4view.png`, and respect `fdm_04mm` 3D-printing rules.
