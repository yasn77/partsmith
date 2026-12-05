"""Typed System-1 routing, edit strategy planning, and ComfyUI parameter selection."""

from __future__ import annotations

import json
from typing import Any

from partsmith.llm.client import LLMError, OpenAICompatClient
from partsmith.llm.decisions import ChoiceAnswer, DecisionClient, NoulAnswer
from partsmith.llm.schemas import ComfySelection, EditStrategy, ParamPatch, RouteDecision

_ROUTE_SYSTEM_PROMPT = """\
You are the System-1 design router for partsmith, a local 3D-printing CAD/mesh tool.
Classify the user's 3D part specification into one of three pipelines:
- "parametric": functional/mechanical geometry (brackets, mounts, enclosures, trays,
  clips, hooks, spacers, gears, boxes, adapters, organizers) best built with cadkit.
- "organic_comfy": organic, sculptural, artistic, figurine, creature, or botanical
  forms best generated via ComfyUI 3D mesh workflows.
- "hybrid": an organic/sculptural mesh combined with precision CAD mounting hardware
  (base plate, screw holes, heat-set bosses, clips, adapters).

Choose comfy_template from available_templates ONLY for "organic_comfy" or "hybrid"
(set null for "parametric"). Select relevant tags from available_tags for recipe lookup.
Respond strictly as JSON matching the RouteDecision schema."""

_EDIT_PLAN_SYSTEM_PROMPT = """\
You are the System-1 edit planner for partsmith parametric CAD scripts.
Given a user edit instruction, current top-level PARAMS dictionary, and named parts:
- Choose mode="param_patch" ONLY if the requested change can be achieved cleanly by
  modifying existing keys in PARAMS (e.g., dimensions, wall thickness, hole diameter,
  fillet radius, counts). Populate param_updates using ONLY keys present in PARAMS
  with scalar values (float | int | str | bool).
- Choose mode="code_edit" if structural changes are required (adding/removing parts,
  new holes or bosses, changing geometry topology/orientation, or missing PARAMS key),
  and write a clear single-sentence directive describing the exact edit.
Respond strictly as JSON matching the EditStrategy schema."""

_COMFY_SELECT_SYSTEM_PROMPT = """\
You are the System-1 ComfyUI workflow selector for partsmith 3D mesh generation.
Pick the best workflow template from available_templates (respecting default_template
when appropriate), rewrite the user specification into a concise, visually descriptive
concept_prompt suitable for single-object 3D mesh generation on a clean background,
and choose use_multiview, seed, and target_faces (typically 30000-50000 for 3D printing).
Respond strictly as JSON matching the ComfySelection schema."""


_EXTRACT_PARAMS_SYSTEM_PROMPT = """\
Extract ONLY the requested scalar parameter updates targeting existing keys in current_params.
Return ONLY keys present in current_params with updated float, int, str, or bool values.
If the edit cannot be expressed solely by updating existing keys, return an empty dict {}.
Respond strictly as JSON matching the ParamPatch schema."""


def extract_param_updates(
    client: OpenAICompatClient,
    model: str,
    instruction: str,
    current_params: dict[str, Any],
) -> dict[str, float | int | str | bool]:
    """Extract scalar PARAMS updates via LLM and filter strictly to existing PARAMS keys."""
    if not current_params:
        return {}
    user_prompt = (
        f"Edit instruction: {instruction.strip()}\n"
        f"Current PARAMS: {json.dumps(current_params)}"
    )
    messages = [
        {"role": "system", "content": _EXTRACT_PARAMS_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    patch = client.chat_json(model=model, messages=messages, schema_model=ParamPatch)
    return {k: v for k, v in patch.param_updates.items() if k in current_params}


def route_design_decision(
    client: DecisionClient,
    model: str,
    spec: str,
    available_templates: list[str],
    available_tags: list[str],
    has_ref_image: bool = False,
) -> RouteDecision:
    """Route a design specification via a dedicated Decisions API model (Clef / Jev)."""
    state = (
        f"3D-printable part specification: {spec.strip()}\n"
        f"Has reference image: {has_ref_image}\n"
        f"Available ComfyUI templates: {json.dumps(available_templates)}\n"
        f"Available CAD recipe tags: {json.dumps(available_tags[:250])}"
    )
    questions: dict[str, dict[str, Any]] = {
        "pipeline": {
            "type": "choice",
            "instructions": "Which generation pipeline fits this 3D part specification?",
            "criteria": {
                "parametric": (
                    "Functional or mechanical parts with exact dimensions (brackets, mounts, "
                    "stands, enclosures, clips, organizers, adapters, gears) built in cadkit."
                ),
                "organic_comfy": (
                    "Artistic, organic, sculptural, figurine, creature, or terrain meshes "
                    "generated via ComfyUI 3D workflows."
                ),
                "hybrid": (
                    "Organic/sculpted form combined with precision CAD mounting hardware, "
                    "pockets, screw holes, or adapters."
                ),
            },
        },
        "complexity": {
            "type": "choice",
            "instructions": "Estimate CAD modeling complexity.",
            "criteria": {
                "low": "Single primitive or simple extruded bracket/box/spacer",
                "medium": "Multi-feature bracket, stand, enclosure, or flanged part",
                "high": "Complex multi-part assembly, interlocking tolerances, or hybrid mesh",
            },
        },
    }
    if available_templates:
        tpl_criteria = {
            "none": "No ComfyUI template needed (parametric CAD only).",
            **{
                tpl: f"Use ComfyUI 3D template '{tpl}' for organic or hybrid generation."
                for tpl in available_templates[:250]
            },
        }
        questions["comfy_template"] = {
            "type": "choice",
            "instructions": (
                "Select the best ComfyUI 3D workflow template if organic/hybrid, else 'none'."
            ),
            "criteria": tpl_criteria,
        }

    if len(available_tags) >= 2:
        tag_list = available_tags[:250]
        questions["primary_recipe_tag"] = {
            "type": "choice",
            "instructions": "Pick the CAD recipe category tag most relevant to this specification.",
            "criteria": {tag: f"Relevant CAD pattern for '{tag}' designs." for tag in tag_list},
        }

    resp = client.decide(model=model, state=state, questions=questions)

    pipe_ans = resp.answers["pipeline"]
    assert isinstance(pipe_ans, ChoiceAnswer)
    pipeline = pipe_ans.choice
    if pipeline not in ("parametric", "organic_comfy", "hybrid"):
        pipeline = "parametric"

    comp_ans = resp.answers["complexity"]
    assert isinstance(comp_ans, ChoiceAnswer)
    complexity = comp_ans.choice
    if complexity not in ("low", "medium", "high"):
        complexity = "medium"

    chosen_template: str | None = None
    if pipeline in ("organic_comfy", "hybrid") and available_templates:
        if "comfy_template" in resp.answers:
            tpl_ans = resp.answers["comfy_template"]
            assert isinstance(tpl_ans, ChoiceAnswer)
            if tpl_ans.choice != "none" and tpl_ans.choice in available_templates:
                chosen_template = tpl_ans.choice
        if chosen_template is None:
            chosen_template = available_templates[0]

    recipe_tags: list[str] = []
    if "primary_recipe_tag" in resp.answers:
        tag_ans = resp.answers["primary_recipe_tag"]
        assert isinstance(tag_ans, ChoiceAnswer)
        if tag_ans.probabilities:
            ranked = sorted(tag_ans.probabilities.items(), key=lambda kv: -kv[1])
            recipe_tags = [k for k, p in ranked if p >= 0.08][:4]
            top_p = tag_ans.probabilities.get(tag_ans.choice, 0.0)
            if tag_ans.choice not in recipe_tags and (top_p >= 0.15 or not recipe_tags):
                recipe_tags.insert(0, tag_ans.choice)
                recipe_tags = recipe_tags[:4]
        elif tag_ans.choice in available_tags:
            recipe_tags = [tag_ans.choice]

    conf_str = (
        f"confidence={pipe_ans.confidence:.2f}"
        if pipe_ans.confidence is not None
        else "calibrated choice"
    )
    return RouteDecision(
        pipeline=pipeline,  # type: ignore[arg-type]
        comfy_template=chosen_template,
        recipe_tags=recipe_tags,
        complexity=complexity,  # type: ignore[arg-type]
        rationale=f"Decision model {model} chose pipeline={pipeline} ({conf_str}).",
    )


def plan_edit_decision(
    client: DecisionClient,
    model: str,
    instruction: str,
    current_params: dict[str, Any],
    part_names: list[str],
    *,
    param_extractor_client: OpenAICompatClient | None = None,
    param_extractor_model: str = "",
) -> EditStrategy:
    """Decide AST param_patch vs code_edit via Decision model, extracting scalars if needed."""
    if not current_params:
        return EditStrategy(
            mode="code_edit",
            directive=instruction.strip(),
            rationale="No PARAMS keys available for AST patching.",
        )

    state = {
        "edit_instruction": instruction.strip(),
        "named_parts": part_names,
        "current_params": current_params,
    }
    questions = {
        "mode": {
            "type": "choice",
            "instructions": (
                "Can this edit instruction be satisfied solely by updating existing keys in "
                "current_params, or does it require structural Python code edits?"
            ),
            "criteria": {
                "param_patch": (
                    "Only changes scalar values of existing keys in current_params "
                    "(width, thickness, radius, height, counts)."
                ),
                "code_edit": (
                    "Adds/removes/moves features or parts, changes geometry/topology/cutouts, "
                    "or needs keys absent from current_params."
                ),
            },
        }
    }
    resp = client.decide(model=model, state=state, questions=questions)
    mode_ans = resp.answers["mode"]
    assert isinstance(mode_ans, ChoiceAnswer)

    if (
        mode_ans.choice == "param_patch"
        and param_extractor_client is not None
        and param_extractor_model
    ):
        try:
            updates = extract_param_updates(
                param_extractor_client,
                param_extractor_model,
                instruction,
                current_params,
            )
        except LLMError:
            updates = {}
        if updates:
            return EditStrategy(
                mode="param_patch",
                param_updates=updates,
                directive="",
                rationale=(
                    f"Decision model {model} chose param_patch; "
                    f"extracted keys {sorted(updates.keys())}."
                ),
            )

    return EditStrategy(
        mode="code_edit",
        directive=instruction.strip(),
        rationale=f"Decision model {model} routed edit to code_edit.",
    )


def select_comfy_params_decision(
    client: DecisionClient,
    model: str,
    spec: str,
    available_templates: list[str],
    default_template: str | None = None,
) -> ComfySelection:
    """Select ComfyUI template and mesh settings via a Decisions API model."""
    state = (
        f"Specification: {spec.strip()}\n"
        f"Available ComfyUI templates: {json.dumps(available_templates)}\n"
        f"Default template preference: {default_template or 'none'}"
    )
    questions: dict[str, dict[str, Any]] = {
        "use_multiview": {
            "type": "noul",
            "instructions": (
                "Would generating multi-view turnaround angles meaningfully improve "
                "3D reconstruction consistency for this asymmetric/complex object?"
            ),
            "criteria": {
                "true": "Complex, asymmetric, or character/creature subject needing multiple views",
                "false": "Simple, symmetric, or single-view object",
            },
        },
        "mesh_detail": {
            "type": "choice",
            "instructions": "Select target mesh polygon detail for 3D printing.",
            "criteria": {
                "low": "Simple coarse block/blob form (~25000 faces)",
                "medium": "Standard sculpted print (~40000 faces)",
                "high": "Fine surface relief/creature detail (~50000 faces)",
            },
        },
    }
    if len(available_templates) >= 2:
        questions["template"] = {
            "type": "choice",
            "instructions": "Select the best ComfyUI 3D workflow template.",
            "criteria": {
                tpl: f"Use template '{tpl}' for Stage-2 3D generation."
                for tpl in available_templates[:250]
            },
        }

    resp = client.decide(model=model, state=state, questions=questions)

    chosen_tpl = default_template or (
        available_templates[0] if available_templates else "stage2_hunyuan3d_v2_1"
    )
    if "template" in resp.answers:
        tpl_ans = resp.answers["template"]
        assert isinstance(tpl_ans, ChoiceAnswer)
        if tpl_ans.choice in available_templates and not default_template:
            chosen_tpl = tpl_ans.choice

    mv_ans = resp.answers["use_multiview"]
    assert isinstance(mv_ans, NoulAnswer)
    detail_ans = resp.answers["mesh_detail"]
    assert isinstance(detail_ans, ChoiceAnswer)
    faces_map = {"low": 25000, "medium": 40000, "high": 50000}

    return ComfySelection(
        template=chosen_tpl,
        concept_prompt=(
            f"{spec.strip()}, single clean 3D printable object, studio lighting, "
            "plain white background"
        ),
        use_multiview=mv_ans.probability >= 0.5,
        checkpoint=None,
        seed=42,
        target_faces=faces_map.get(detail_ans.choice, 40000),
    )


def route_design(
    client: OpenAICompatClient,
    model: str,
    spec: str,
    available_templates: list[str],
    available_tags: list[str],
    has_ref_image: bool = False,
) -> RouteDecision:
    """Route a design specification to parametric, organic ComfyUI, or hybrid pipeline."""
    user_prompt = (
        f"Specification: {spec.strip()}\n"
        f"Has reference image: {has_ref_image}\n"
        f"Available ComfyUI templates: {json.dumps(available_templates)}\n"
        f"Available CAD recipe tags: {json.dumps(available_tags)}"
    )
    messages = [
        {"role": "system", "content": _ROUTE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return client.chat_json(model=model, messages=messages, schema_model=RouteDecision)


def plan_edit(
    client: OpenAICompatClient,
    model: str,
    instruction: str,
    current_params: dict[str, Any],
    part_names: list[str],
) -> EditStrategy:
    """Decide whether an edit can be AST-patched via PARAMS or requires code editing."""
    user_prompt = (
        f"Edit instruction: {instruction.strip()}\n"
        f"Named parts: {json.dumps(part_names)}\n"
        f"Current PARAMS: {json.dumps(current_params)}"
    )
    messages = [
        {"role": "system", "content": _EDIT_PLAN_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return client.chat_json(model=model, messages=messages, schema_model=EditStrategy)


def select_comfy_params(
    client: OpenAICompatClient,
    model: str,
    spec: str,
    available_templates: list[str],
    default_template: str | None = None,
) -> ComfySelection:
    """Select ComfyUI workflow template, concept prompt, and mesh settings."""
    user_prompt = (
        f"Specification: {spec.strip()}\n"
        f"Available ComfyUI templates: {json.dumps(available_templates)}\n"
        f"Default template preference: {default_template or 'none'}"
    )
    messages = [
        {"role": "system", "content": _COMFY_SELECT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return client.chat_json(model=model, messages=messages, schema_model=ComfySelection)
