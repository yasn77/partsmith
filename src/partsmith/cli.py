"""Typer CLI entrypoint for partsmith (JSON on stdout, diagnostics on stderr)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import trimesh
import typer

from partsmith.cadkit.sandbox import execute_model_script, extract_params
from partsmith.comfy import ComfyClient, ComfyError, ComfyTemplateRegistry
from partsmith.config import load_config, load_printer_profile
from partsmith.linter import lint_assembly_meshes
from partsmith.llm import (
    DecisionClient,
    DecisionError,
    LLMError,
    OpenAICompatClient,
    model_supports_vision_from_metadata,
)
from partsmith.pipeline import (
    OrchestratorError,
    evaluate_gate2_vision,
    resolve_decision_client,
    run_edit_pipeline,
    run_new_pipeline,
)
from partsmith.recipes import RecipeRetriever
from partsmith.render import render_contact_sheet

app = typer.Typer(
    name="partsmith",
    help=(
        "Local-first 3D printing design engine combining cadkit, ComfyUI 3D, "
        "and printability verification."
    ),
    no_args_is_help=True,
)


def _emit_json(data: dict[str, Any]) -> None:
    typer.echo(json.dumps(data, indent=2))


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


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


def _load_existing_part_meshes(
    project_dir: Path,
) -> tuple[dict[str, trimesh.Trimesh], dict[str, str]]:
    out_dir = project_dir / "out"
    meta_path = out_dir / "parts_meta.json"
    meshes: dict[str, trimesh.Trimesh] = {}
    colors: dict[str, str] = {}

    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for item in meta.get("parts", []):
            stl_p = Path(item["stl_path"])
            if stl_p.is_file():
                meshes[item["name"]] = _load_stl_mesh(stl_p)
                if "color" in item:
                    colors[item["name"]] = item["color"]
        if meshes:
            return meshes, colors

    parts_dir = out_dir / "parts"
    if parts_dir.is_dir():
        for stl_p in sorted(parts_dir.glob("*.stl")):
            meshes[stl_p.stem] = _load_stl_mesh(stl_p)
        if meshes:
            return meshes, colors

    for stl_p in sorted(out_dir.glob("*.stl")):
        meshes[stl_p.stem] = _load_stl_mesh(stl_p)
        break

    return meshes, colors


@app.command()
def new(
    directory: Annotated[
        Path, typer.Argument(help="Target workspace directory to create/populate.")
    ],
    spec: Annotated[str, typer.Option("--spec", help="Design specification in millimeters.")],
    ref_image: Annotated[
        Path | None, typer.Option("--ref-image", help="Optional reference image for Image-to-3D.")
    ] = None,
    llm: Annotated[str | None, typer.Option("--llm", help="Coder LLM model override.")] = None,
    decision_llm: Annotated[
        str | None,
        typer.Option(
            "--decision-llm",
            help=(
                "Dedicated Decision API model override "
                "(e.g., cloudflare/clef, typesafe/jev-1.14)."
            ),
        ),
    ] = None,
    triage_llm: Annotated[
        str | None, typer.Option("--triage-llm", help="System-1 router/triage model override.")
    ] = None,
    vision_llm: Annotated[
        str | None, typer.Option("--vision-llm", help="Gate 2 Vision Critic model override.")
    ] = None,
    comfy: Annotated[
        str | None, typer.Option("--comfy", help="ComfyUI 3D workflow template override.")
    ] = None,
    profile: Annotated[
        str | None, typer.Option("--profile", help="Printer profile name or TOML path.")
    ] = None,
    no_vision: Annotated[
        bool, typer.Option("--no-vision", help="Skip Gate 2 Vision Critic.")
    ] = False,
    no_viewer: Annotated[
        bool, typer.Option("--no-viewer", help="Do not push assembly to ocp_vscode.")
    ] = False,
    config: Annotated[
        Path | None, typer.Option("--config", help="Explicit TOML config override.")
    ] = None,
) -> None:
    """Design a new parametric, organic, or hybrid 3D-printable part via the local 3-gate loop."""
    try:
        cfg = load_config(config)
        printer_profile = load_printer_profile(profile, config=cfg)
        manifest, exit_code = run_new_pipeline(
            project_dir=directory,
            spec=spec,
            cfg=cfg,
            printer_profile=printer_profile,
            ref_image=ref_image,
            llm_model=llm,
            decision_model=decision_llm,
            triage_model=triage_llm,
            vision_model=vision_llm,
            comfy_template=comfy,
            no_vision=no_vision,
            no_viewer=no_viewer,
        )
    except (OrchestratorError, LLMError, ComfyError, FileNotFoundError) as exc:
        _emit_json({"status": "error", "error": str(exc)})
        raise typer.Exit(code=1) from exc

    _emit_json(manifest)
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@app.command()
def edit(
    directory: Annotated[
        Path, typer.Argument(help="Existing part workspace directory containing model.py.")
    ],
    instruction: Annotated[
        str, typer.Option("--instruction", help="Concrete engineering edit instruction.")
    ],
    llm: Annotated[str | None, typer.Option("--llm", help="Coder LLM model override.")] = None,
    decision_llm: Annotated[
        str | None,
        typer.Option(
            "--decision-llm",
            help=(
                "Dedicated Decision API model override "
                "(e.g., cloudflare/clef, typesafe/jev-1.14)."
            ),
        ),
    ] = None,
    triage_llm: Annotated[
        str | None, typer.Option("--triage-llm", help="System-1 edit/triage model override.")
    ] = None,
    vision_llm: Annotated[
        str | None, typer.Option("--vision-llm", help="Gate 2 Vision Critic model override.")
    ] = None,
    profile: Annotated[
        str | None, typer.Option("--profile", help="Printer profile name or TOML path.")
    ] = None,
    no_vision: Annotated[
        bool, typer.Option("--no-vision", help="Skip Gate 2 Vision Critic.")
    ] = False,
    no_viewer: Annotated[
        bool, typer.Option("--no-viewer", help="Do not push assembly to ocp_vscode.")
    ] = False,
    config: Annotated[
        Path | None, typer.Option("--config", help="Explicit TOML config override.")
    ] = None,
) -> None:
    """Patch an existing part (fast AST PARAMS update or coder edit), re-lint, and verify."""
    try:
        cfg = load_config(config)
        printer_profile = load_printer_profile(profile, config=cfg)
        manifest, exit_code = run_edit_pipeline(
            project_dir=directory,
            instruction=instruction,
            cfg=cfg,
            printer_profile=printer_profile,
            llm_model=llm,
            decision_model=decision_llm,
            triage_model=triage_llm,
            vision_model=vision_llm,
            no_vision=no_vision,
            no_viewer=no_viewer,
        )
    except (OrchestratorError, LLMError, ComfyError, FileNotFoundError) as exc:
        _emit_json({"status": "error", "error": str(exc)})
        raise typer.Exit(code=1) from exc

    _emit_json(manifest)
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


@app.command()
def build(
    directory: Annotated[
        Path, typer.Argument(help="Part workspace directory containing model.py.")
    ],
    profile: Annotated[
        str | None, typer.Option("--profile", help="Printer profile name or TOML path.")
    ] = None,
    no_viewer: Annotated[
        bool, typer.Option("--no-viewer", help="Do not push assembly to ocp_vscode.")
    ] = False,
    config: Annotated[
        Path | None, typer.Option("--config", help="Explicit TOML config override.")
    ] = None,
) -> None:
    """Execute model.py in sandbox, lint geometry, render 4-view PNG, and write manifest.json."""
    project_dir = directory.resolve()
    model_path = project_dir / "model.py"
    if not model_path.is_file():
        _emit_json({"status": "error", "error": f"model.py not found in {project_dir}"})
        raise typer.Exit(code=1)

    try:
        cfg = load_config(config)
        printer_profile = load_printer_profile(profile, config=cfg)
    except Exception as exc:
        _emit_json({"status": "error", "error": f"Configuration error: {exc}"})
        raise typer.Exit(code=1) from exc

    out_dir = project_dir / "out"
    _stderr(f"[partsmith] Building {model_path} with profile {printer_profile.name}...")
    exec_res = execute_model_script(
        model_path=model_path,
        out_dir=out_dir,
        stem=project_dir.name,
        timeout_s=cfg.retries.sandbox_timeout_s,
        push_viewer=not no_viewer,
        viewer_host=cfg.endpoints.viewer_host,
        viewer_port=cfg.endpoints.viewer_port,
    )
    if not exec_res.ok:
        _emit_json(
            {
                "status": "error",
                "error": exec_res.error,
                "traceback": exec_res.traceback,
            }
        )
        raise typer.Exit(code=1)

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

    try:
        params = extract_params(model_path.read_text(encoding="utf-8"))
    except Exception:
        params = {}

    if cfg.models.vision_model or cfg.models.decision_model or cfg.models.coder_model:
        vision_info = {
            "status": "skipped",
            "reason": "Run `partsmith check --vision` or `new`/`edit` to invoke Gate 2.",
        }
    else:
        vision_info = {
            "status": "skipped",
            "reason": "No vision, decision, or coder model configured; Gate 2 skipped.",
        }

    manifest: dict[str, Any] = {
        "status": "ok" if lint_report.passed else "lint_failed",
        "project_dir": str(project_dir),
        "assembly_name": exec_res.assembly_name,
        "profile": printer_profile.name,
        "params": params,
        "parts": exec_res.parts,
        "exports": {
            "3mf": exec_res.threemf_path,
            "step": exec_res.step_path,
            "stl": exec_res.stl_path,
            "preview_png": str(preview_path),
        },
        "viewer": {
            "pushed": exec_res.viewer_pushed,
            "reason": exec_res.viewer_reason,
            "url": exec_res.viewer_url,
        },
        "lint": lint_report.model_dump(),
        "vision": vision_info,
    }

    manifest_path = project_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _emit_json(manifest)

    if not lint_report.passed:
        raise typer.Exit(code=2)


@app.command()
def check(
    directory: Annotated[Path, typer.Argument(help="Part workspace directory to check.")],
    profile: Annotated[
        str | None, typer.Option("--profile", help="Printer profile name or TOML path.")
    ] = None,
    vision: Annotated[
        bool, typer.Option("--vision", help="Run Gate 2 Vision Critic when configured.")
    ] = False,
    decision_llm: Annotated[
        str | None,
        typer.Option(
            "--decision-llm",
            help=(
                "Dedicated Decision API model override "
                "(e.g., cloudflare/clef, typesafe/jev-1.14)."
            ),
        ),
    ] = None,
    vision_llm: Annotated[
        str | None, typer.Option("--vision-llm", help="Gate 2 Vision Critic model override.")
    ] = None,
    spec: Annotated[
        str | None, typer.Option("--spec", help="Optional design spec for Gate 2 Vision check.")
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", help="Explicit TOML config override.")
    ] = None,
) -> None:
    """Run Gate 1 printability checks (and optional Gate 2 Vision Critic) on existing outputs."""
    project_dir = directory.resolve()
    try:
        cfg = load_config(config)
        printer_profile = load_printer_profile(profile, config=cfg)
    except Exception as exc:
        _emit_json({"status": "error", "error": f"Configuration error: {exc}"})
        raise typer.Exit(code=1) from exc

    part_meshes, part_colors = _load_existing_part_meshes(project_dir)
    if not part_meshes:
        _emit_json(
            {
                "status": "error",
                "error": (
                    f"No exported meshes found in {project_dir / 'out'}. "
                    "Run `partsmith build` first."
                ),
            }
        )
        raise typer.Exit(code=1)

    _stderr(
        f"[partsmith] Checking {len(part_meshes)} part(s) with profile {printer_profile.name}..."
    )
    lint_report = lint_assembly_meshes(part_meshes, printer_profile)
    status = "ok" if lint_report.passed else "lint_failed"

    effective_vision_model = vision_llm or cfg.models.vision_model
    effective_decision_model = (
        decision_llm if decision_llm is not None else cfg.models.decision_model
    ).strip()
    has_any_checker = bool(
        effective_vision_model or effective_decision_model or cfg.models.coder_model
    )
    if not vision:
        if has_any_checker:
            vision_info: dict[str, Any] = {
                "status": "skipped",
                "reason": "Pass --vision to run Gate 2 Vision Critic during check.",
            }
        else:
            vision_info = {
                "status": "skipped",
                "reason": "No vision, decision, or coder model configured; Gate 2 skipped.",
            }
    elif not lint_report.passed:
        vision_info = {
            "status": "skipped",
            "reason": "Gate 1 printability failed; Gate 2 skipped.",
        }
    else:
        preview_png = project_dir / "out" / "preview_4view.png"
        if not preview_png.is_file():
            render_contact_sheet(part_meshes, part_colors or None, preview_png)
        spec_text = spec or ""
        spec_path = project_dir / "spec.json"
        pipeline_kind = "parametric"
        if spec_path.is_file():
            spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
            if not spec_text:
                spec_text = str(spec_data.get("spec") or "")
            p_raw = spec_data.get("pipeline")
            if p_raw in ("parametric", "organic_comfy", "hybrid"):
                pipeline_kind = p_raw
        if not spec_text:
            spec_text = f"3D printable part workspace: {project_dir.name}"

        try:
            vision_cli = (
                OpenAICompatClient(
                    base_url=cfg.endpoints.effective_vision_base_url(),
                    api_key=cfg.endpoints.effective_vision_api_key(),
                    timeout_s=float(cfg.retries.llm_timeout_s),
                )
                if effective_vision_model
                else None
            )
            dec_m, dec_cli = resolve_decision_client(
                cfg,
                decision_model=decision_llm,
                fallback_model=cfg.models.coder_model,
                warn_fn=_stderr,
            )
            fallback_m = cfg.models.coder_model
            fallback_cli = (
                OpenAICompatClient(
                    base_url=cfg.endpoints.llm_base_url,
                    api_key=cfg.endpoints.effective_llm_api_key(),
                    timeout_s=float(cfg.retries.llm_timeout_s),
                )
                if fallback_m
                else None
            )
            verdict, vision_info, _ = evaluate_gate2_vision(
                spec_text=spec_text,
                preview_path=preview_png,
                part_names=list(part_meshes.keys()),
                lint_summary=lint_report.model_dump(),
                pipeline_kind=pipeline_kind,
                no_vision=False,
                vision_cli=vision_cli,
                vision_model=effective_vision_model,
                decision_cli=dec_cli,
                decision_model=dec_m,
                fallback_cli=fallback_cli,
                fallback_model=fallback_m,
                warn_fn=_stderr,
            )
            if verdict is not None and not verdict.matches_spec and verdict.action != "pass":
                status = "escalated" if verdict.action == "escalate" else "vision_failed"
        except (LLMError, DecisionError, ValueError) as exc:
            _emit_json({"status": "error", "error": f"Gate 2 Vision Critic failed: {exc}"})
            raise typer.Exit(code=1) from exc

    payload: dict[str, Any] = {
        "status": status,
        "project_dir": str(project_dir),
        "profile": printer_profile.name,
        "lint": lint_report.model_dump(),
        "vision": vision_info,
    }

    manifest_path = project_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = status
        manifest["profile"] = printer_profile.name
        manifest["lint"] = payload["lint"]
        manifest["vision"] = vision_info
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _emit_json(payload)
    if status != "ok":
        raise typer.Exit(code=2)


@app.command()
def inspect(
    directory: Annotated[
        Path, typer.Argument(help="Part workspace directory containing manifest.json.")
    ],
) -> None:
    """Print part metadata, bounding boxes, volumes, and printability report from manifest.json."""
    project_dir = directory.resolve()
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.is_file():
        _emit_json(
            {
                "status": "error",
                "error": f"manifest.json not found in {project_dir}. Run `partsmith build` first.",
            }
        )
        raise typer.Exit(code=1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _emit_json(manifest)


@app.command()
def models(
    config: Annotated[
        Path | None, typer.Option("--config", help="Explicit TOML config override.")
    ] = None,
    llm_url: Annotated[
        str | None, typer.Option("--llm-url", help="Override OpenAI LLM base URL.")
    ] = None,
    decision_url: Annotated[
        str | None, typer.Option("--decision-url", help="Override OpenRouter/Decisions API URL.")
    ] = None,
    comfy_url: Annotated[
        str | None, typer.Option("--comfy-url", help="Override ComfyUI server URL.")
    ] = None,
) -> None:
    """Query configured LLM, Decision API, and ComfyUI /object_info endpoints for models."""
    try:
        cfg = load_config(config)
    except Exception as exc:
        _emit_json({"status": "error", "error": f"Configuration error: {exc}"})
        raise typer.Exit(code=1) from exc

    target_llm_url = llm_url or cfg.endpoints.llm_base_url
    target_dec_url = decision_url or cfg.endpoints.decision_base_url
    target_comfy_url = comfy_url or cfg.endpoints.comfy_url

    try:
        llm_api_key = cfg.endpoints.effective_llm_api_key()
    except ValueError as exc:
        llm_info: dict[str, Any] = {
            "base_url": target_llm_url,
            "reachable": False,
            "auth_configured": False,
            "models": [],
            "vision_models": [],
            "error": str(exc),
        }
    else:
        llm_cli = OpenAICompatClient(base_url=target_llm_url, api_key=llm_api_key)
        try:
            llm_meta = llm_cli.list_models_metadata()
            llm_models = [str(item["id"]) for item in llm_meta if "id" in item]
            llm_vision_models = [
                str(item["id"])
                for item in llm_meta
                if "id" in item and model_supports_vision_from_metadata(item) is True
            ]
            llm_info = {
                "base_url": target_llm_url,
                "reachable": True,
                "auth_configured": bool(llm_api_key),
                "models": llm_models,
                "vision_models": llm_vision_models,
            }
        except LLMError as exc:
            llm_info = {
                "base_url": target_llm_url,
                "reachable": False,
                "auth_configured": bool(llm_api_key),
                "models": [],
                "vision_models": [],
                "error": str(exc),
            }

    configured_dec_model = cfg.models.decision_model.strip()
    probe_decision = bool(
        configured_dec_model
        or decision_url
        or cfg.endpoints.decision_api_key.strip()
        or cfg.endpoints.decision_api_key_env.strip()
    )
    if not probe_decision:
        decision_info: dict[str, Any] = {
            "base_url": target_dec_url,
            "configured_model": "",
            "configured": False,
            "auth_configured": False,
            "reachable": None,
            "models": [],
        }
    else:
        try:
            dec_api_key = cfg.endpoints.effective_decision_api_key()
        except ValueError as exc:
            decision_info = {
                "base_url": target_dec_url,
                "configured_model": configured_dec_model,
                "configured": True,
                "auth_configured": False,
                "reachable": False,
                "vision_supported": None,
                "models": [],
                "error": str(exc),
            }
        else:
            dec_cli = DecisionClient(
                base_url=target_dec_url,
                api_key=dec_api_key,
                timeout_s=10.0,
            )
            vision_supported: bool | None = None
            dec_models: list[str] = []
            dec_error: str | None = None
            dec_reachable = False
            try:
                dec_meta = dec_cli.list_models_metadata()
                dec_reachable = True
                dec_models = [str(item["id"]) for item in dec_meta if "id" in item]
                if configured_dec_model:
                    for item in dec_meta:
                        if str(item.get("id", "")).strip() == configured_dec_model:
                            vision_supported = model_supports_vision_from_metadata(item)
                            break
            except DecisionError as exc:
                dec_error = str(exc)

            if cfg.endpoints.decision_requires_auth() and not dec_api_key and dec_error is None:
                dec_error = (
                    "No Decision API key configured; runtime will fall back to coder_model."
                )

            decision_info = {
                "base_url": target_dec_url,
                "configured_model": configured_dec_model,
                "configured": True,
                "auth_configured": bool(dec_api_key),
                "reachable": dec_reachable,
                "vision_supported": vision_supported,
                "models": dec_models,
            }
            if dec_error is not None:
                decision_info["error"] = dec_error

    registry = ComfyTemplateRegistry()
    loader_queries: set[tuple[str, str]] = {("CheckpointLoaderSimple", "ckpt_name")}
    for tpl in registry.list_templates():
        if tpl.model_loader_node and tpl.model_input_field:
            loader_queries.add((tpl.model_loader_node, tpl.model_input_field))

    try:
        comfy_api_key = cfg.endpoints.effective_comfy_api_key()
        comfy_org_api_key = cfg.endpoints.effective_comfy_org_api_key()
    except ValueError as exc:
        comfy_info: dict[str, Any] = {
            "base_url": target_comfy_url,
            "reachable": False,
            "auth_configured": False,
            "auth_type": cfg.endpoints.comfy_auth_type,
            "org_api_key_configured": False,
            "checkpoints": {},
            "error": str(exc),
        }
    else:
        comfy_cli = ComfyClient(
            base_url=target_comfy_url,
            timeout_s=10.0,
            api_key=comfy_api_key,
            auth_type=cfg.endpoints.comfy_auth_type,
            org_api_key=comfy_org_api_key,
        )
        comfy_reachable, comfy_error = comfy_cli.check_health()
        checkpoints: dict[str, list[str]] = {}
        if comfy_reachable:
            for node_cls, field in sorted(loader_queries):
                try:
                    checkpoints[f"{node_cls}.{field}"] = comfy_cli.list_checkpoints(
                        node_class=node_cls, input_field=field
                    )
                except ComfyError:
                    checkpoints[f"{node_cls}.{field}"] = []
        comfy_info = {
            "base_url": target_comfy_url,
            "reachable": comfy_reachable,
            "auth_configured": bool(comfy_api_key),
            "auth_type": cfg.endpoints.comfy_auth_type,
            "org_api_key_configured": bool(comfy_org_api_key),
            "checkpoints": checkpoints,
        }
        if comfy_error is not None:
            comfy_info["error"] = comfy_error

    _emit_json(
        {
            "status": "ok",
            "llm": llm_info,
            "decision": decision_info,
            "comfy": comfy_info,
            "configured_slots": {
                "coder_model": cfg.models.coder_model,
                "decision_model": cfg.models.decision_model,
                "triage_model": cfg.models.triage_model,
                "vision_model": cfg.models.vision_model,
            },
        }
    )


@app.command()
def templates() -> None:
    """List available modular ComfyUI workflow templates and cadkit recipes."""
    registry = ComfyTemplateRegistry()
    retriever = RecipeRetriever()
    _emit_json(
        {
            "status": "ok",
            "comfy_templates": [
                {
                    "name": t.name,
                    "stage": t.stage,
                    "output_kind": t.output_kind,
                    "description": t.description,
                    "parameters": sorted(t.parameters.keys()),
                }
                for t in registry.list_templates()
            ],
            "cadkit_recipes": [
                {
                    "name": r.name,
                    "title": r.title,
                    "tags": r.tags,
                    "description": r.description,
                }
                for r in retriever.list_recipes()
            ],
        }
    )


if __name__ == "__main__":
    app()
