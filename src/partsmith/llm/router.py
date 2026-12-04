"""Typed System-1 routing, edit strategy planning, and ComfyUI parameter selection."""

from __future__ import annotations

import json
from typing import Any

from partsmith.llm.client import OpenAICompatClient
from partsmith.llm.schemas import ComfySelection, EditStrategy, RouteDecision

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
