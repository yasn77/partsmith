"""Stateless 3-gate orchestration pipeline for partsmith `new` and `edit` commands."""

from __future__ import annotations

import json
import socket
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import trimesh

from partsmith.cadkit.sandbox import (
    ExecutionResult,
    execute_model_script,
    extract_params,
    patch_params_ast,
)
from partsmith.cadkit.types import CadKitError
from partsmith.comfy import (
    ComfyClient,
    ComfyError,
    ComfyStageResult,
    ComfyTemplateRegistry,
    run_modular_3d_pipeline,
)
from partsmith.config import PartsmithConfig, PrinterProfile
from partsmith.linter import LintReport, lint_assembly_meshes
from partsmith.llm import (
    ComfySelection,
    DecisionClient,
    DecisionError,
    EditStrategy,
    LLMError,
    OpenAICompatClient,
    RouteDecision,
    TriageDiagnosis,
    VisionVerdict,
    critique_render,
    critique_render_decision,
    edit_model_script,
    failure_signature,
    fix_model_script,
    generate_model_script,
    is_vision_unsupported_error,
    plan_edit,
    plan_edit_decision,
    route_design,
    route_design_decision,
    select_comfy_params,
    select_comfy_params_decision,
    triage_failure,
    triage_failure_decision,
)
from partsmith.pipeline.telemetry import RunRecord, append_run_record
from partsmith.recipes import RecipeRetriever
from partsmith.render import render_contact_sheet


class OrchestratorError(Exception):
    """Raised on fatal configuration or orchestration errors."""


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def _is_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _load_stl_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"STL scene {path} contains no meshes.")
        return trimesh.util.concatenate(geoms)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Expected Trimesh from {path}, got {type(loaded).__name__}.")
    return loaded


def _save_history_snapshot(history_dir: Path, iteration: int, code: str) -> None:
    history_dir.mkdir(parents=True, exist_ok=True)
    snap = history_dir / f"iter_{iteration:02d}.py"
    snap.write_text(code, encoding="utf-8")


def _build_organic_wrapper_script(mesh_path: str, target_height_mm: float = 80.0) -> str:
    """Create a canonical PARAMS + import_mesh wrapper script for pure organic ComfyUI meshes."""
    return (
        "from cadkit import assemble, import_mesh\n\n"
        "PARAMS = {\n"
        f"    'target_height_mm': {target_height_mm},\n"
        "    'scale': 1.0,\n"
        "}\n\n\n"
        "def build(p):\n"
        "    mesh = import_mesh(\n"
        "        'organic_model',\n"
        f"        {mesh_path!r},\n"
        "        scale=float(p['scale']),\n"
        "        target_height_mm=float(p['target_height_mm']),\n"
        "        ground=True,\n"
        "    )\n"
        "    return assemble(mesh, name='organic_assembly')\n"
    )


def _build_and_lint_once(
    model_path: Path,
    out_dir: Path,
    stem: str,
    cfg: PartsmithConfig,
    printer_profile: PrinterProfile,
    *,
    require_params: bool = True,
    push_viewer: bool = False,
) -> tuple[ExecutionResult, LintReport | None, Path | None]:
    """Run isolated CAD execution, Gate 1 linting, and 2x2 contact sheet rendering."""
    exec_res = execute_model_script(
        model_path=model_path,
        out_dir=out_dir,
        stem=stem,
        timeout_s=cfg.retries.sandbox_timeout_s,
        push_viewer=push_viewer,
        viewer_host=cfg.endpoints.viewer_host,
        viewer_port=cfg.endpoints.viewer_port,
        require_params=require_params,
    )
    if not exec_res.ok:
        return exec_res, None, None

    part_meshes: dict[str, trimesh.Trimesh] = {}
    part_colors: dict[str, str] = {}
    for item in exec_res.parts:
        part_meshes[item["name"]] = _load_stl_mesh(Path(item["stl_path"]))
        part_colors[item["name"]] = item["color"]

    lint_report = lint_assembly_meshes(part_meshes, printer_profile)
    preview_path = render_contact_sheet(
        part_meshes=part_meshes,
        part_colors=part_colors,
        output_path=out_dir / "preview_4view.png",
    )
    return exec_res, lint_report, preview_path


def resolve_decision_client(
    cfg: PartsmithConfig,
    *,
    decision_model: str | None = None,
    fallback_model: str = "",
    decision_client: DecisionClient | None = None,
    warn_fn: Callable[[str], None] = _log,
) -> tuple[str, DecisionClient | None]:
    """Resolve the active Decision model & client, warning cleanly if auth is missing."""
    dec_m = (decision_model if decision_model is not None else cfg.models.decision_model).strip()
    if not dec_m:
        return "", None
    if decision_client is not None:
        return dec_m, decision_client

    fb_label = fallback_model or "(unset)"
    try:
        dec_key = cfg.endpoints.effective_decision_api_key()
    except ValueError as exc:
        warn_fn(
            f"[partsmith] Warning: Decision model '{dec_m}' unavailable ({exc}); "
            f"falling back to LLM '{fb_label}'."
        )
        return dec_m, None

    if cfg.endpoints.decision_requires_auth() and not dec_key:
        warn_fn(
            f"[partsmith] Warning: Decision model '{dec_m}' unavailable "
            f"(no API key configured for {cfg.endpoints.decision_base_url}); "
            f"falling back to LLM '{fb_label}'."
        )
        return dec_m, None

    cli = DecisionClient(
        base_url=cfg.endpoints.decision_base_url,
        api_key=dec_key,
        timeout_s=min(float(cfg.retries.llm_timeout_s), 60.0),
    )
    return dec_m, cli


def evaluate_gate2_vision(
    *,
    spec_text: str,
    preview_path: Path,
    part_names: list[str],
    lint_summary: dict[str, Any] | None = None,
    pipeline_kind: str = "parametric",
    no_vision: bool = False,
    vision_cli: OpenAICompatClient | None = None,
    vision_model: str = "",
    decision_cli: DecisionClient | None = None,
    decision_model: str = "",
    fallback_cli: OpenAICompatClient | None = None,
    fallback_model: str = "",
    warn_fn: Callable[[str], None] = _log,
) -> tuple[VisionVerdict | None, dict[str, Any], str]:
    """Run Gate 2 visual check across explicit vision_model -> decision_model -> coder_model.

    Returns ``(verdict_or_none, vision_info_dict, effective_model_used)``.
    Warns and skips cleanly when the active model does not support vision.
    """
    if no_vision:
        return None, {"status": "skipped", "reason": "Disabled via --no-vision."}, ""

    def _skip_unsupported(model_name: str) -> tuple[None, dict[str, Any], str]:
        msg = f"Visual checks disabled: model '{model_name}' does not support vision."
        warn_fn(f"[partsmith] Warning: {msg}")
        return None, {"status": "skipped", "reason": msg}, ""

    def _evaluated(
        verdict: VisionVerdict, model_name: str
    ) -> tuple[VisionVerdict, dict[str, Any], str]:
        return (
            verdict,
            {
                "status": "evaluated",
                "model": model_name,
                "matches_spec": verdict.matches_spec,
                "action": verdict.action,
                "summary": verdict.summary,
                "issues": [issue.model_dump() for issue in verdict.issues],
            },
            model_name,
        )

    # 1. Explicit --vision-llm or configured models.vision_model
    if vision_model and vision_cli is not None:
        if vision_cli.supports_vision(vision_model) is False:
            return _skip_unsupported(vision_model)
        warn_fn(f"[partsmith] Gate 2 Vision critique ({vision_model})...")
        try:
            verdict = critique_render(
                vision_cli,
                vision_model,
                spec_text,
                preview_path,
                part_names,
                lint_summary=lint_summary,
            )
            return _evaluated(verdict, vision_model)
        except LLMError as exc:
            if is_vision_unsupported_error(exc):
                return _skip_unsupported(vision_model)
            raise

    # 2. Dedicated Decision Model (Clef / Jev) when available & vision-capable
    if decision_model and decision_cli is not None:
        dec_vision = decision_cli.supports_vision(decision_model)
        if dec_vision is False:
            warn_fn(
                f"[partsmith] Warning: Decision model '{decision_model}' does not support vision; "
                f"falling back to LLM '{fallback_model or '(unset)'}'."
            )
        else:
            warn_fn(f"[partsmith] Gate 2 Vision critique via Decision model ({decision_model})...")
            try:
                verdict = critique_render_decision(
                    decision_cli,
                    decision_model,
                    spec_text,
                    preview_path,
                    part_names,
                    lint_summary=lint_summary,
                    pipeline_kind=pipeline_kind,
                )
                return _evaluated(verdict, decision_model)
            except DecisionError as exc:
                warn_fn(
                    f"[partsmith] Warning: Decision model '{decision_model}' "
                    f"failed Gate 2 ({exc}); falling back to LLM '{fallback_model or '(unset)'}'."
                )

    # 3. Fallback generative LLM (coder_model)
    if not fallback_model or fallback_cli is None:
        msg = "Visual checks disabled: no decision or vision-capable LLM configured."
        warn_fn(f"[partsmith] Warning: {msg}")
        return None, {"status": "skipped", "reason": msg}, ""

    if fallback_cli.supports_vision(fallback_model) is False:
        return _skip_unsupported(fallback_model)

    warn_fn(f"[partsmith] Gate 2 Vision critique fallback ({fallback_model})...")
    try:
        verdict = critique_render(
            fallback_cli,
            fallback_model,
            spec_text,
            preview_path,
            part_names,
            lint_summary=lint_summary,
        )
        return _evaluated(verdict, fallback_model)
    except LLMError as exc:
        if is_vision_unsupported_error(exc):
            return _skip_unsupported(fallback_model)
        raise


class _DecisionCoordinator:
    """Routes decision tasks to DecisionClient first, falling back to LLM on failure."""

    def __init__(
        self,
        *,
        decision_model: str,
        decision_cli: DecisionClient | None,
        fallback_model: str,
        fallback_cli: OpenAICompatClient,
        coder_model: str,
        coder_cli: OpenAICompatClient,
        vision_model: str,
        vision_cli: OpenAICompatClient | None,
    ) -> None:
        self.decision_model = decision_model
        self.decision_cli = decision_cli
        self.fallback_model = fallback_model
        self.fallback_cli = fallback_cli
        self.coder_model = coder_model
        self.coder_cli = coder_cli
        self.vision_model = vision_model
        self.vision_cli = vision_cli
        self.decision_used = False
        self.triage_model_used = fallback_model
        self.vision_model_used = ""

    def can_decide(self) -> bool:
        """Return True if a Decision model OR fallback LLM is configured."""
        return bool((self.decision_cli and self.decision_model) or self.fallback_model)

    def _disable_decision(self, exc: Exception) -> None:
        _log(
            f"[partsmith] Warning: Decision model '{self.decision_model}' failed ({exc}); "
            f"falling back to LLM '{self.fallback_model or '(unset)'}'."
        )
        self.decision_cli = None
        self.decision_used = False

    def route(
        self,
        spec: str,
        available_templates: list[str],
        available_tags: list[str],
        has_ref_image: bool,
    ) -> RouteDecision:
        """Route design via Decision model or fallback LLM."""
        if self.decision_cli is not None and self.decision_model:
            try:
                res = route_design_decision(
                    self.decision_cli,
                    self.decision_model,
                    spec,
                    available_templates=available_templates,
                    available_tags=available_tags,
                    has_ref_image=has_ref_image,
                )
                self.decision_used = True
                self.triage_model_used = self.decision_model
                return res
            except DecisionError as exc:
                self._disable_decision(exc)

        if not self.fallback_model:
            raise LLMError(
                f"Decision model '{self.decision_model}' unavailable and "
                "no fallback LLM configured."
            )
        self.triage_model_used = self.fallback_model
        return route_design(
            self.fallback_cli,
            self.fallback_model,
            spec,
            available_templates=available_templates,
            available_tags=available_tags,
            has_ref_image=has_ref_image,
        )

    def select_comfy(
        self,
        spec: str,
        available_templates: list[str],
        default_template: str | None = None,
    ) -> ComfySelection:
        """Select ComfyUI parameters via Decision model or fallback LLM."""
        if self.decision_cli is not None and self.decision_model:
            try:
                res = select_comfy_params_decision(
                    self.decision_cli,
                    self.decision_model,
                    spec,
                    available_templates=available_templates,
                    default_template=default_template,
                )
                self.decision_used = True
                self.triage_model_used = self.decision_model
                return res
            except DecisionError as exc:
                self._disable_decision(exc)

        if not self.fallback_model:
            return ComfySelection(
                template=default_template
                or (available_templates[0] if available_templates else "stage2_hunyuan3d_v2_1"),
                concept_prompt=spec,
            )
        self.triage_model_used = self.fallback_model
        return select_comfy_params(
            self.fallback_cli,
            self.fallback_model,
            spec,
            available_templates=available_templates,
            default_template=default_template,
        )

    def plan_edit(
        self,
        instruction: str,
        current_params: dict[str, Any],
        part_names: list[str],
    ) -> EditStrategy:
        """Plan an edit via Decision model or fallback LLM."""
        if self.decision_cli is not None and self.decision_model:
            try:
                res = plan_edit_decision(
                    self.decision_cli,
                    self.decision_model,
                    instruction,
                    current_params=current_params,
                    part_names=part_names,
                    param_extractor_client=self.coder_cli if self.coder_model else None,
                    param_extractor_model=self.coder_model,
                )
                self.decision_used = True
                self.triage_model_used = self.decision_model
                return res
            except DecisionError as exc:
                self._disable_decision(exc)

        if not self.fallback_model:
            raise OrchestratorError(
                f"Decision model '{self.decision_model}' unavailable and "
                "no fallback LLM configured."
            )
        self.triage_model_used = self.fallback_model
        return plan_edit(
            self.fallback_cli,
            self.fallback_model,
            instruction,
            current_params=current_params,
            part_names=part_names,
        )

    def triage(
        self,
        code: str,
        error_text: str,
        lint_report: dict[str, Any] | None = None,
        previous_signatures: list[str] | None = None,
        part_names: list[str] | None = None,
    ) -> TriageDiagnosis:
        """Triage a build or lint failure via Decision model or fallback LLM."""
        if self.decision_cli is not None and self.decision_model:
            try:
                try:
                    cur_params = extract_params(code)
                except Exception:
                    cur_params = {}
                res = triage_failure_decision(
                    self.decision_cli,
                    self.decision_model,
                    code,
                    error_text,
                    lint_report=lint_report,
                    previous_signatures=previous_signatures,
                    current_params=cur_params,
                    part_names=part_names,
                    param_extractor_client=self.coder_cli if self.coder_model else None,
                    param_extractor_model=self.coder_model,
                )
                self.decision_used = True
                self.triage_model_used = self.decision_model
                return res
            except DecisionError as exc:
                self._disable_decision(exc)

        self.triage_model_used = self.fallback_model
        return triage_failure(
            self.fallback_cli,
            self.fallback_model,
            code,
            error_text,
            lint_report=lint_report,
            previous_signatures=previous_signatures,
        )

    def critique_vision(
        self,
        *,
        spec_text: str,
        preview_path: Path,
        part_names: list[str],
        lint_summary: dict[str, Any] | None,
        pipeline_kind: str,
        no_vision: bool,
    ) -> tuple[VisionVerdict | None, dict[str, Any]]:
        """Run Gate 2 Vision check with explicit -> decision -> coder fallback chain."""
        verdict, v_info, used_model = evaluate_gate2_vision(
            spec_text=spec_text,
            preview_path=preview_path,
            part_names=part_names,
            lint_summary=lint_summary,
            pipeline_kind=pipeline_kind,
            no_vision=no_vision,
            vision_cli=self.vision_cli,
            vision_model=self.vision_model,
            decision_cli=self.decision_cli,
            decision_model=self.decision_model,
            fallback_cli=self.coder_cli if self.coder_model else None,
            fallback_model=self.coder_model,
        )
        self.vision_model_used = used_model
        if used_model and used_model == self.decision_model and self.decision_cli is not None:
            self.decision_used = True
        return verdict, v_info


def _resolve_role_clients_and_models(
    cfg: PartsmithConfig,
    *,
    llm_model: str | None,
    decision_model: str | None,
    triage_model: str | None,
    vision_model: str | None,
    no_vision: bool,
    coder_client: OpenAICompatClient | None,
    decision_client: DecisionClient | None,
    triage_client: OpenAICompatClient | None,
    vision_client: OpenAICompatClient | None,
) -> tuple[str, _DecisionCoordinator]:
    coder_m = llm_model or cfg.models.coder_model
    explicit_triage_m = triage_model or cfg.models.triage_model
    fallback_m = explicit_triage_m or coder_m
    vision_m = "" if no_vision else (vision_model or cfg.models.vision_model)

    try:
        llm_timeout = float(cfg.retries.llm_timeout_s)
        coder_cli = coder_client or OpenAICompatClient(
            base_url=cfg.endpoints.llm_base_url,
            api_key=cfg.endpoints.effective_llm_api_key(),
            timeout_s=llm_timeout,
        )
        if (
            triage_client is None
            and not explicit_triage_m
            and not cfg.endpoints.triage_base_url.strip()
        ):
            fallback_cli = coder_cli
        else:
            fallback_cli = triage_client or OpenAICompatClient(
                base_url=cfg.endpoints.effective_triage_base_url(),
                api_key=cfg.endpoints.effective_triage_api_key(),
                timeout_s=llm_timeout,
            )
        if vision_m:
            vision_cli = vision_client or OpenAICompatClient(
                base_url=cfg.endpoints.effective_vision_base_url(),
                api_key=cfg.endpoints.effective_vision_api_key(),
                timeout_s=llm_timeout,
            )
        else:
            vision_cli = None
    except ValueError as exc:
        raise OrchestratorError(f"Endpoint authentication configuration error: {exc}") from exc

    dec_m, dec_cli = resolve_decision_client(
        cfg,
        decision_model=decision_model,
        fallback_model=fallback_m,
        decision_client=decision_client,
    )
    coordinator = _DecisionCoordinator(
        decision_model=dec_m,
        decision_cli=dec_cli,
        fallback_model=fallback_m,
        fallback_cli=fallback_cli,
        coder_model=coder_m,
        coder_cli=coder_cli,
        vision_model=vision_m,
        vision_cli=vision_cli,
    )
    return coder_m, coordinator


def _run_verification_loop(
    *,
    project_dir: Path,
    model_path: Path,
    out_dir: Path,
    history_dir: Path,
    spec_text: str,
    pipeline_kind: Literal["parametric", "organic_comfy", "hybrid"],
    cfg: PartsmithConfig,
    printer_profile: PrinterProfile,
    coordinator: _DecisionCoordinator,
    coder_cli: OpenAICompatClient,
    coder_model: str,
    no_vision: bool,
    no_viewer: bool,
    comfy_cli: ComfyClient | None = None,
    comfy_registry: ComfyTemplateRegistry | None = None,
    comfy_selection: ComfySelection | None = None,
    comfy_res: ComfyStageResult | None = None,
    ref_image: Path | None = None,
) -> tuple[
    ExecutionResult,
    LintReport | None,
    Path | None,
    dict[str, Any],
    int,
    int,
    str,
    Literal["passed", "failed", "skipped", "escalated"],
]:
    """Execute bounded stateless Gate 1 + Gate 2 repair loop and final viewer push."""
    gate1_attempts = 0
    gate2_attempts = 0
    gate1_fixes_used = 0
    gate2_fixes_used = 0
    iter_counter = 0
    previous_signatures: list[str] = []
    escalated = False
    escalation_reason = ""
    gate2_status: Literal["passed", "failed", "skipped", "escalated"] = "skipped"
    vision_info: dict[str, Any] = {
        "status": "skipped",
        "reason": "vision_model is unset; Gate 2 skipped.",
    }
    exec_res = ExecutionResult(ok=False, error="Pipeline did not execute.")
    lint_report: LintReport | None = None
    preview_path: Path | None = None

    while True:
        # Gate 1 loop
        gate1_passed_round = False
        while True:
            iter_counter += 1
            gate1_attempts += 1
            current_code = model_path.read_text(encoding="utf-8")
            _save_history_snapshot(history_dir, iter_counter, current_code)

            _log(
                f"[partsmith] Gate 1 build/lint attempt {gate1_attempts} "
                f"(fixes used {gate1_fixes_used}/{cfg.retries.max_gate1_retries})..."
            )
            exec_res, lint_report, preview_path = _build_and_lint_once(
                model_path=model_path,
                out_dir=out_dir,
                stem=project_dir.name,
                cfg=cfg,
                printer_profile=printer_profile,
                require_params=True,
                push_viewer=False,
            )

            if exec_res.ok and lint_report is not None and lint_report.passed:
                gate1_passed_round = True
                break

            lint_dict = lint_report.model_dump() if lint_report is not None else None
            if exec_res.error:
                err_text = exec_res.error
                if exec_res.traceback:
                    err_text = f"{err_text}\n{exec_res.traceback[-600:]}"
            elif lint_report is not None:
                err_text = "; ".join(
                    f"[{i.code}:{i.part or 'assembly'}] {i.message}"
                    for i in lint_report.issues
                    if i.severity == "error"
                )
            else:
                err_text = "Unknown build failure."

            if gate1_fixes_used >= cfg.retries.max_gate1_retries:
                break

            if not coordinator.can_decide() or not coder_model:
                _log("[partsmith] Skipping repair: decision/triage or coder model not configured.")
                break

            sig = failure_signature(err_text, lint_dict)
            diag = coordinator.triage(
                current_code,
                err_text,
                lint_report=lint_dict,
                previous_signatures=previous_signatures,
                part_names=[p["name"] for p in exec_res.parts] if exec_res.parts else None,
            )
            previous_signatures.append(sig)
            _log(f"[partsmith] Triage diagnosis: action={diag.action} root={diag.root_cause}")

            if diag.action == "escalate":
                escalated = True
                escalation_reason = diag.directive or diag.root_cause
                break

            next_code: str | None = None
            if diag.action == "patch_param" and diag.param_updates:
                try:
                    next_code = patch_params_ast(current_code, diag.param_updates)
                except CadKitError as exc:
                    _log(f"[partsmith] AST param patch fallback to coder: {exc}")

            if next_code is None:
                next_code = fix_model_script(
                    coder_cli,
                    coder_model,
                    current_code,
                    diag.directive,
                    error_context=err_text,
                )

            model_path.write_text(next_code.rstrip() + "\n", encoding="utf-8")
            gate1_fixes_used += 1

        if not gate1_passed_round or escalated:
            if escalated:
                vision_info = {
                    "status": "skipped",
                    "reason": f"Escalated during Gate 1 triage: {escalation_reason}",
                }
            else:
                vision_info = {
                    "status": "skipped",
                    "reason": "Gate 1 printability failed; Gate 2 skipped.",
                }
            break

        # Gate 2 Vision Critic
        if no_vision:
            gate2_status = "skipped"
            vision_info = {
                "status": "skipped",
                "reason": "Disabled via --no-vision.",
            }
            break

        if preview_path is None or not preview_path.is_file():
            gate2_status = "skipped"
            vision_info = {
                "status": "skipped",
                "reason": "No preview_4view.png generated; Gate 2 skipped.",
            }
            break

        part_names = [p["name"] for p in exec_res.parts]
        verdict, vision_info = coordinator.critique_vision(
            spec_text=spec_text,
            preview_path=preview_path,
            part_names=part_names,
            lint_summary=lint_report.model_dump() if lint_report else None,
            pipeline_kind=pipeline_kind,
            no_vision=no_vision,
        )
        if verdict is None:
            gate2_status = "skipped"
            break

        gate2_attempts += 1

        if verdict.matches_spec or verdict.action == "pass":
            gate2_status = "passed"
            break

        if verdict.action == "escalate":
            gate2_status = "escalated"
            escalated = True
            escalation_reason = verdict.summary or "Vision critic requested escalation."
            break

        if gate2_fixes_used >= cfg.retries.max_gate2_retries:
            gate2_status = "failed"
            break

        if (
            verdict.action == "regenerate_comfy"
            and comfy_cli is not None
            and comfy_registry is not None
            and comfy_selection is not None
            and comfy_res is not None
        ):
            gate2_fixes_used += 1
            next_seed = comfy_selection.seed + gate2_fixes_used
            hint = "; ".join(i.directive for i in verdict.issues) or verdict.summary
            new_prompt = f"{comfy_selection.concept_prompt}. Adjustment: {hint}".strip()
            _log(f"[partsmith] Gate 2 regenerating ComfyUI mesh (seed={next_seed})...")
            comfy_res = run_modular_3d_pipeline(
                comfy_cli,
                comfy_registry,
                out_dir,
                prompt=new_prompt,
                template_3d=comfy_res.template_3d,
                ref_image=ref_image,
                multiview_template="stage1b_multiview" if comfy_selection.use_multiview else None,
                seed=next_seed,
                target_faces=comfy_selection.target_faces,
                checkpoint=comfy_selection.checkpoint,
            )
            if pipeline_kind == "organic_comfy":
                model_path.write_text(
                    _build_organic_wrapper_script(comfy_res.mesh_path),
                    encoding="utf-8",
                )
            elif coder_model:
                directive = (
                    f"Use updated organic mesh path {comfy_res.mesh_path!r} and address: {hint}"
                )
                patched = fix_model_script(
                    coder_cli,
                    coder_model,
                    model_path.read_text(encoding="utf-8"),
                    directive,
                )
                model_path.write_text(patched.rstrip() + "\n", encoding="utf-8")
            continue

        if not coder_model:
            gate2_status = "failed"
            break

        directive = (
            "; ".join(f"[{issue.part or 'assembly'}] {issue.directive}" for issue in verdict.issues)
            or verdict.summary
            or "Adjust geometry to match the design specification."
        )
        _log(f"[partsmith] Gate 2 repair directive -> coder: {directive}")
        repaired_code = fix_model_script(
            coder_cli,
            coder_model,
            model_path.read_text(encoding="utf-8"),
            directive,
            error_context=verdict.summary,
        )
        model_path.write_text(repaired_code.rstrip() + "\n", encoding="utf-8")
        gate2_fixes_used += 1

    # Push final successful assembly to ocp_vscode once if open
    if (
        exec_res.ok
        and not no_viewer
        and _is_port_open(cfg.endpoints.viewer_host, cfg.endpoints.viewer_port)
    ):
        push_res = execute_model_script(
            model_path=model_path,
            out_dir=out_dir,
            stem=project_dir.name,
            timeout_s=cfg.retries.sandbox_timeout_s,
            push_viewer=True,
            viewer_host=cfg.endpoints.viewer_host,
            viewer_port=cfg.endpoints.viewer_port,
            require_params=False,
        )
        if push_res.ok:
            exec_res.viewer_pushed = push_res.viewer_pushed
            exec_res.viewer_reason = push_res.viewer_reason
            exec_res.viewer_url = push_res.viewer_url
    elif not exec_res.ok:
        exec_res.viewer_pushed = False
        exec_res.viewer_reason = "skipped (build failed)"
    elif no_viewer:
        exec_res.viewer_pushed = False
        exec_res.viewer_reason = "skipped (--no-viewer)"
    elif not exec_res.viewer_reason:
        exec_res.viewer_pushed = False
        exec_res.viewer_reason = (
            f"3D viewer not listening on "
            f"{cfg.endpoints.viewer_host}:{cfg.endpoints.viewer_port}"
        )

    if not exec_res.ok:
        final_status = "error"
    elif escalated:
        final_status = "escalated"
    elif lint_report is None or not lint_report.passed:
        final_status = "lint_failed"
    elif gate2_status == "failed":
        final_status = "vision_failed"
    else:
        final_status = "ok"

    return (
        exec_res,
        lint_report,
        preview_path,
        vision_info,
        gate1_attempts,
        gate2_attempts,
        final_status,
        gate2_status,
    )


def _finalize_manifest_and_telemetry(
    *,
    command: Literal["new", "edit"],
    project_dir: Path,
    spec_or_instruction: str,
    pipeline_kind: Literal["parametric", "organic_comfy", "hybrid"],
    cfg: PartsmithConfig,
    printer_profile: PrinterProfile,
    models_used: dict[str, str],
    exec_res: ExecutionResult,
    lint_report: LintReport | None,
    preview_path: Path | None,
    vision_info: dict[str, Any],
    gate1_attempts: int,
    gate2_attempts: int,
    final_status: str,
    gate2_status: Literal["passed", "failed", "skipped", "escalated"],
    started_at: float,
    comfy_res: ComfyStageResult | None = None,
) -> tuple[dict[str, Any], int]:
    model_path = project_dir / "model.py"
    code_text = model_path.read_text(encoding="utf-8") if model_path.is_file() else ""
    try:
        params = extract_params(code_text) if code_text else {}
    except Exception:
        params = {}

    lint_dump = lint_report.model_dump() if lint_report is not None else None
    manifest: dict[str, Any] = {
        "status": final_status,
        "command": command,
        "pipeline": pipeline_kind,
        "project_dir": str(project_dir),
        "assembly_name": exec_res.assembly_name,
        "profile": printer_profile.name,
        "models": models_used,
        "params": params,
        "parts": exec_res.parts,
        "exports": {
            "3mf": exec_res.threemf_path,
            "step": exec_res.step_path,
            "stl": exec_res.stl_path,
            "preview_png": str(preview_path) if preview_path else None,
        },
        "viewer": {
            "pushed": exec_res.viewer_pushed,
            "reason": exec_res.viewer_reason,
            "url": exec_res.viewer_url,
        },
        "attempts": {
            "gate1": gate1_attempts,
            "gate2": gate2_attempts,
        },
        "lint": lint_dump,
        "vision": vision_info,
    }
    if comfy_res is not None:
        manifest["comfy"] = comfy_res.model_dump()
    if exec_res.error and not exec_res.ok:
        manifest["error"] = exec_res.error
        manifest["traceback"] = exec_res.traceback

    (project_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    duration_s = round(time.monotonic() - started_at, 3)
    record = RunRecord(
        run_id=uuid.uuid4().hex,
        timestamp=datetime.now(UTC).isoformat(),
        command=command,
        project_dir=str(project_dir),
        spec_or_instruction=spec_or_instruction,
        pipeline=pipeline_kind,
        profile=printer_profile.name,
        models=models_used,
        gate1_attempts=gate1_attempts,
        gate2_attempts=gate2_attempts,
        gate1_passed=bool(lint_report and lint_report.passed),
        gate2_status=gate2_status,
        duration_s=duration_s,
        status=final_status,
        params=params,
        final_code=code_text or None,
        lint_summary=(
            {
                "passed": lint_report.passed,
                "error_count": lint_report.error_count,
                "warning_count": lint_report.warning_count,
            }
            if lint_report
            else {}
        ),
        vision_summary=vision_info,
    )
    append_run_record(cfg.telemetry.resolved_log_path(), record)

    if final_status == "ok":
        exit_code = 0
    elif final_status == "error":
        exit_code = 1
    else:
        exit_code = 2
    return manifest, exit_code


def run_new_pipeline(
    *,
    project_dir: Path,
    spec: str,
    cfg: PartsmithConfig,
    printer_profile: PrinterProfile,
    ref_image: Path | None = None,
    llm_model: str | None = None,
    decision_model: str | None = None,
    triage_model: str | None = None,
    vision_model: str | None = None,
    comfy_template: str | None = None,
    no_vision: bool = False,
    no_viewer: bool = False,
    coder_client: OpenAICompatClient | None = None,
    decision_client: DecisionClient | None = None,
    triage_client: OpenAICompatClient | None = None,
    vision_client: OpenAICompatClient | None = None,
    comfy_client: ComfyClient | None = None,
) -> tuple[dict[str, Any], int]:
    """Run upfront routing, generation (CAD/Comfy/hybrid), Gate 1+2 loop, and Gate 3 handoff."""
    started = time.monotonic()
    project_dir = project_dir.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    out_dir = project_dir / "out"
    history_dir = project_dir / "history"
    model_path = project_dir / "model.py"

    coder_m, coordinator = _resolve_role_clients_and_models(
        cfg,
        llm_model=llm_model,
        decision_model=decision_model,
        triage_model=triage_model,
        vision_model=vision_model,
        no_vision=no_vision,
        coder_client=coder_client,
        decision_client=decision_client,
        triage_client=triage_client,
        vision_client=vision_client,
    )

    retriever = RecipeRetriever()
    registry = ComfyTemplateRegistry()
    avail_3d = [t.name for t in registry.list_templates(stage="image_to_3d")]
    avail_tags = retriever.all_tags()

    if not coordinator.can_decide() and comfy_template is None and ref_image is None:
        raise OrchestratorError(
            "No coder/decision/triage LLM configured. "
            "Pass --llm / --decision-llm / --triage-llm or set models in config."
        )

    if coordinator.can_decide():
        try:
            route: RouteDecision = coordinator.route(
                spec,
                available_templates=avail_3d,
                available_tags=avail_tags,
                has_ref_image=ref_image is not None,
            )
        except LLMError as exc:
            if comfy_template is not None or ref_image is not None:
                _log(
                    f"[partsmith] Warning: routing failed ({exc}); "
                    "defaulting to organic_comfy due to --comfy / --ref-image."
                )
                route = RouteDecision(
                    pipeline="organic_comfy",
                    comfy_template=comfy_template,
                )
            else:
                raise OrchestratorError(f"System-1 routing failed: {exc}") from exc
    else:
        route = RouteDecision(
            pipeline="organic_comfy" if (comfy_template or ref_image) else "parametric",
            comfy_template=comfy_template,
        )

    if comfy_template:
        route.comfy_template = comfy_template
        if route.pipeline == "parametric":
            route.pipeline = "hybrid" if coder_m else "organic_comfy"
    elif ref_image is not None and route.pipeline == "parametric":
        route.pipeline = "hybrid" if coder_m else "organic_comfy"

    _log(f"[partsmith] Routed pipeline={route.pipeline} complexity={route.complexity}")

    comfy_cli: ComfyClient | None = comfy_client
    comfy_selection: ComfySelection | None = None
    comfy_res: ComfyStageResult | None = None

    if route.pipeline in ("organic_comfy", "hybrid"):
        if comfy_cli is None:
            try:
                comfy_key = cfg.endpoints.effective_comfy_api_key()
                comfy_org_key = cfg.endpoints.effective_comfy_org_api_key()
            except ValueError as exc:
                raise OrchestratorError(
                    f"ComfyUI authentication configuration error: {exc}"
                ) from exc
            comfy_cli = ComfyClient(
                base_url=cfg.endpoints.comfy_url,
                api_key=comfy_key,
                auth_type=cfg.endpoints.comfy_auth_type,
                org_api_key=comfy_org_key,
            )
        if coordinator.can_decide():
            comfy_selection = coordinator.select_comfy(
                spec,
                available_templates=avail_3d,
                default_template=route.comfy_template,
            )
        else:
            comfy_selection = ComfySelection(
                template=route.comfy_template
                or (avail_3d[0] if avail_3d else "stage2_hunyuan3d_v2_1"),
                concept_prompt=spec,
            )
        chosen_tpl = comfy_template or comfy_selection.template
        _log(f"[partsmith] Running modular ComfyUI 3D pipeline (template={chosen_tpl})...")
        try:
            comfy_res = run_modular_3d_pipeline(
                comfy_cli,
                registry,
                out_dir,
                prompt=comfy_selection.concept_prompt,
                template_3d=chosen_tpl,
                ref_image=ref_image,
                multiview_template="stage1b_multiview" if comfy_selection.use_multiview else None,
                seed=comfy_selection.seed,
                target_faces=comfy_selection.target_faces,
                checkpoint=comfy_selection.checkpoint,
            )
        except ComfyError as exc:
            raise OrchestratorError(f"ComfyUI 3D pipeline failed: {exc}") from exc

    if route.pipeline == "organic_comfy" and comfy_res is not None:
        initial_code = _build_organic_wrapper_script(comfy_res.mesh_path)
    else:
        if not coder_m:
            raise OrchestratorError(
                "No coder LLM configured for parametric/hybrid code generation. "
                "Pass --llm or set models.coder_model in config."
            )
        recipes = retriever.retrieve(spec, tags=route.recipe_tags, top_k=2)
        recipe_pairs = [(r.name, r.code) for r in recipes]
        _log(f"[partsmith] Generating cadkit script with recipes {[r.name for r in recipes]}...")
        initial_code = generate_model_script(
            coordinator.coder_cli,
            coder_m,
            spec,
            recipe_pairs,
            printer_profile,
            organic_mesh_path=comfy_res.mesh_path if comfy_res else None,
        )

    model_path.write_text(initial_code.rstrip() + "\n", encoding="utf-8")

    spec_record = {
        "spec": spec,
        "pipeline": route.pipeline,
        "route": route.model_dump(),
        "profile": printer_profile.name,
        "ref_image": str(ref_image) if ref_image else None,
    }
    (project_dir / "spec.json").write_text(json.dumps(spec_record, indent=2), encoding="utf-8")

    (
        exec_res,
        lint_report,
        preview_path,
        vision_info,
        g1_attempts,
        g2_attempts,
        final_status,
        g2_status,
    ) = _run_verification_loop(
        project_dir=project_dir,
        model_path=model_path,
        out_dir=out_dir,
        history_dir=history_dir,
        spec_text=spec,
        pipeline_kind=route.pipeline,
        cfg=cfg,
        printer_profile=printer_profile,
        coordinator=coordinator,
        coder_cli=coordinator.coder_cli,
        coder_model=coder_m,
        no_vision=no_vision,
        no_viewer=no_viewer,
        comfy_cli=comfy_cli,
        comfy_registry=registry,
        comfy_selection=comfy_selection,
        comfy_res=comfy_res,
        ref_image=ref_image,
    )

    models_used = {
        "coder": coder_m,
        "decision": coordinator.decision_model if coordinator.decision_used else "",
        "triage": coordinator.triage_model_used,
        "vision": coordinator.vision_model_used,
        "comfy": comfy_res.template_3d if comfy_res else "",
    }
    return _finalize_manifest_and_telemetry(
        command="new",
        project_dir=project_dir,
        spec_or_instruction=spec,
        pipeline_kind=route.pipeline,
        cfg=cfg,
        printer_profile=printer_profile,
        models_used=models_used,
        exec_res=exec_res,
        lint_report=lint_report,
        preview_path=preview_path,
        vision_info=vision_info,
        gate1_attempts=g1_attempts,
        gate2_attempts=g2_attempts,
        final_status=final_status,
        gate2_status=g2_status,
        started_at=started,
        comfy_res=comfy_res,
    )


def run_edit_pipeline(
    *,
    project_dir: Path,
    instruction: str,
    cfg: PartsmithConfig,
    printer_profile: PrinterProfile,
    llm_model: str | None = None,
    decision_model: str | None = None,
    triage_model: str | None = None,
    vision_model: str | None = None,
    no_vision: bool = False,
    no_viewer: bool = False,
    coder_client: OpenAICompatClient | None = None,
    decision_client: DecisionClient | None = None,
    triage_client: OpenAICompatClient | None = None,
    vision_client: OpenAICompatClient | None = None,
) -> tuple[dict[str, Any], int]:
    """Patch an existing part (AST PARAMS diff or stateless coder edit), re-lint, and verify."""
    started = time.monotonic()
    project_dir = project_dir.resolve()
    model_path = project_dir / "model.py"
    if not model_path.is_file():
        raise OrchestratorError(f"model.py not found in {project_dir}")

    coder_m, coordinator = _resolve_role_clients_and_models(
        cfg,
        llm_model=llm_model,
        decision_model=decision_model,
        triage_model=triage_model,
        vision_model=vision_model,
        no_vision=no_vision,
        coder_client=coder_client,
        decision_client=decision_client,
        triage_client=triage_client,
        vision_client=vision_client,
    )
    if not coordinator.can_decide() and not coder_m:
        raise OrchestratorError(
            "No LLM or Decision model configured for edit. "
            "Pass --llm / --decision-llm / --triage-llm or set models in config."
        )

    current_code = model_path.read_text(encoding="utf-8")
    try:
        current_params = extract_params(current_code)
    except CadKitError:
        current_params = {}

    manifest_path = project_dir / "manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    spec_path = project_dir / "spec.json"
    existing_spec = ""
    pipeline_kind: Literal["parametric", "organic_comfy", "hybrid"] = "parametric"
    if spec_path.is_file():
        spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
        existing_spec = str(spec_data.get("spec") or "")
        p_raw = spec_data.get("pipeline")
        if p_raw in ("parametric", "organic_comfy", "hybrid"):
            pipeline_kind = p_raw

    part_names = [p["name"] for p in existing_manifest.get("parts", []) if "name" in p]
    out_dir = project_dir / "out"
    history_dir = project_dir / "history"

    strategy = coordinator.plan_edit(
        instruction,
        current_params=current_params,
        part_names=part_names,
    )
    _log(f"[partsmith] Edit strategy: mode={strategy.mode}")

    updated_code: str | None = None
    if strategy.mode == "param_patch" and strategy.param_updates:
        try:
            updated_code = patch_params_ast(current_code, strategy.param_updates)
            _log(f"[partsmith] Applied AST PARAMS patch: {strategy.param_updates}")
        except CadKitError as exc:
            _log(f"[partsmith] AST patch fallback to coder edit: {exc}")

    if updated_code is None:
        if not coder_m:
            raise OrchestratorError(
                "Edit requires structural code change but no coder_model is configured."
            )
        edit_prompt = (
            f"{instruction}\n\nAdditional edit plan note: {strategy.directive}"
            if strategy.directive and strategy.directive.strip() != instruction.strip()
            else instruction
        )
        updated_code = edit_model_script(
            coordinator.coder_cli,
            coder_m,
            current_code,
            edit_prompt,
            part_names=part_names,
            printer_profile=printer_profile,
        )

    model_path.write_text(updated_code.rstrip() + "\n", encoding="utf-8")

    spec_for_vision = (
        f"{existing_spec}\nLatest edit instruction: {instruction}".strip()
        if existing_spec
        else instruction
    )

    (
        exec_res,
        lint_report,
        preview_path,
        vision_info,
        g1_attempts,
        g2_attempts,
        final_status,
        g2_status,
    ) = _run_verification_loop(
        project_dir=project_dir,
        model_path=model_path,
        out_dir=out_dir,
        history_dir=history_dir,
        spec_text=spec_for_vision,
        pipeline_kind=pipeline_kind,
        cfg=cfg,
        printer_profile=printer_profile,
        coordinator=coordinator,
        coder_cli=coordinator.coder_cli,
        coder_model=coder_m,
        no_vision=no_vision,
        no_viewer=no_viewer,
    )

    models_used = {
        "coder": coder_m,
        "decision": coordinator.decision_model if coordinator.decision_used else "",
        "triage": coordinator.triage_model_used,
        "vision": coordinator.vision_model_used,
        "comfy": str(existing_manifest.get("models", {}).get("comfy", "")),
    }
    return _finalize_manifest_and_telemetry(
        command="edit",
        project_dir=project_dir,
        spec_or_instruction=instruction,
        pipeline_kind=pipeline_kind,
        cfg=cfg,
        printer_profile=printer_profile,
        models_used=models_used,
        exec_res=exec_res,
        lint_report=lint_report,
        preview_path=preview_path,
        vision_info=vision_info,
        gate1_attempts=g1_attempts,
        gate2_attempts=g2_attempts,
        final_status=final_status,
        gate2_status=g2_status,
        started_at=started,
    )
