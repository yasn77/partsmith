"""Typed Gate 2 Vision critic inspecting color-coded 4-view contact sheets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from partsmith.llm.client import OpenAICompatClient
from partsmith.llm.schemas import VisionVerdict

_VISION_SYSTEM_PROMPT = """\
You are the Gate 2 visual quality critic for partsmith 3D-printable designs.
Inspect the attached 2x2 color-coded contact sheet containing:
- Top-left: Front (X-Z) with 10 mm grid and thicker z=0 build-plate line
- Top-right: Side (Y-Z) with 10 mm grid and thicker z=0 build-plate line
- Bottom-left: Top (X-Y) with 10 mm grid
- Bottom-right: Isometric 3D view
- Bottom legend: Color swatches mapping each named part and its exact mm dimensions

Verify alignment, orientation, connectivity, functional clearances, and overall proportions
against the user's design specification using the exact part names from the legend.
Choose action:
- "pass" (matches_spec=true): geometry and part arrangement clearly match the spec.
- "fix_cad" (matches_spec=false): parametric CAD alignment/orientation/proportion defect
  fixable in cadkit code; list specific VisionIssue items referencing exact part names.
- "regenerate_comfy" (matches_spec=false): organic/sculpted mesh shape looks wrong,
  malformed, or mismatched to the spec and needs ComfyUI regeneration.
- "escalate" (matches_spec=false): severe ambiguity or irreconcilable design conflict.
Respond strictly as JSON matching the VisionVerdict schema."""


def critique_render(
    client: OpenAICompatClient,
    model: str,
    spec: str,
    preview_png: Path,
    part_names: list[str],
    lint_summary: dict[str, Any] | None = None,
) -> VisionVerdict:
    """Inspect a 4-view contact sheet image against the spec and emit a VisionVerdict."""
    lint_text = json.dumps(lint_summary) if lint_summary is not None else "none"
    user_text = (
        f"Design specification: {spec.strip()}\n"
        f"Named parts in legend: {json.dumps(part_names)}\n"
        f"Gate 1 deterministic metrics: {lint_text}\n"
        "Inspect all 4 views (Front, Side, Top, Isometric) and return your VisionVerdict."
    )
    return client.chat_vision_json(
        model=model,
        system_prompt=_VISION_SYSTEM_PROMPT,
        user_text=user_text,
        image_path=preview_png,
        schema_model=VisionVerdict,
    )
