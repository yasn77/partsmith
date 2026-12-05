"""Typed Gate 2 Vision critic inspecting color-coded 4-view contact sheets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from partsmith.llm.client import OpenAICompatClient
from partsmith.llm.decisions import ChoiceAnswer, DecisionClient, NoulAnswer
from partsmith.llm.schemas import VisionIssue, VisionVerdict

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


_DEFECT_SPECS: list[tuple[str, str, str, str]] = [
    (
        "defect_missing_feature",
        "Check if any requested slot, cutout, hole, adapter, flange, or sub-part is missing.",
        "Requested feature or cutout appears missing from the rendered geometry.",
        "Add the missing feature or ensure boolean cut/slot subtracts through cleanly.",
    ),
    (
        "defect_wrong_orientation",
        "Check if any part is upside-down, rotated wrongly, or poorly supported for 3D printing.",
        "Part orientation or rotation does not match the design specification.",
        "Adjust part orientation or place(..., rx/ry/rz) rotation so it matches the spec.",
    ),
    (
        "defect_misaligned_parts",
        "Check if any sub-parts float, collide awkwardly, or sit misaligned.",
        "Parts appear misaligned, disconnected, or interfering in the 4-view sheet.",
        "Align part coordinates with place(...) so mating faces sit flush and centered properly.",
    ),
    (
        "defect_wrong_proportions",
        "Check if millimeter dimensions look clearly wrong against the 10mm grid.",
        "Visual proportions or dimensions do not match the millimeter specification.",
        "Adjust PARAMS dimensions so lengths, diameters, and heights match the spec.",
    ),
    (
        "defect_poor_mesh_quality",
        "Check if sculpted/organic ComfyUI geometry looks malformed, blobby, or off-concept.",
        "Organic mesh silhouette looks distorted or mismatched to the specification.",
        "Regenerate the organic mesh with an adjusted concept prompt and seed.",
    ),
]


def _compact_lint_for_vision(lint_summary: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(lint_summary, dict):
        return None
    compact: dict[str, Any] = {}
    for key in (
        "passed",
        "error_count",
        "warning_count",
        "bed_contact_area_mm2",
        "overhang_area_mm2",
        "estimated_min_wall_mm",
        "assembly_size_mm",
    ):
        if key in lint_summary:
            compact[key] = lint_summary[key]
    return compact or None


def critique_render_decision(
    client: DecisionClient,
    model: str,
    spec: str,
    preview_png: Path,
    part_names: list[str],
    lint_summary: dict[str, Any] | None = None,
    *,
    pipeline_kind: str = "parametric",
) -> VisionVerdict:
    """Inspect a 4-view contact sheet via multimodal Decisions model (Clef / Jev)."""
    compact_lint = _compact_lint_for_vision(lint_summary)
    lint_text = json.dumps(compact_lint) if compact_lint is not None else "none"
    context_text = (
        "Inspect this 2x2 color-coded 3D CAD contact sheet "
        "(Front X-Z, Side Y-Z, Top X-Y on a 10 mm grid, Isometric 3D view, and bottom "
        "named-parts dimension legend).\n"
        f"Design specification: {spec.strip()}\n"
        f"Named parts in legend: {json.dumps(part_names)}\n"
        f"Gate 1 deterministic metrics: {lint_text}"
    )

    questions: dict[str, dict[str, Any]] = {
        "matches_spec": {
            "type": "noul",
            "instructions": (
                "Does the rendered 3D assembly accurately match the design specification "
                "in geometry, cutouts, part alignment, orientation, and proportions?"
            ),
            "criteria": {
                "true": "Parts, cutouts, orientation, alignment, and mm dimensions match the spec.",
                "false": (
                    "Visible missing features, misalignment, wrong orientation, or wrong sizes."
                ),
            },
        },
        "action": {
            "type": "choice",
            "instructions": "Choose the Gate 2 visual verification action.",
            "criteria": {
                "pass": "Geometry matches the specification accurately.",
                "fix_cad": (
                    "Parametric CAD alignment, orientation, or feature defect fixable in cadkit."
                ),
                "regenerate_comfy": "Organic ComfyUI mesh looks malformed or off-concept.",
                "escalate": "Severe ambiguity or irreconcilable design conflict.",
            },
        },
    }
    for q_key, q_instr, _, _ in _DEFECT_SPECS:
        questions[q_key] = {"type": "noul", "instructions": q_instr}

    unique_parts = list(dict.fromkeys(p for p in part_names if p and p != "assembly"))
    if unique_parts:
        part_choices = [*unique_parts[:20], "assembly"]
        questions["affected_part"] = {
            "type": "choice",
            "instructions": "Which named part (or 'assembly') would any visual defect affect most?",
            "criteria": {p: f"Relates to named part '{p}'." for p in part_choices},
        }

    resp = client.decide(
        model=model,
        state=context_text,
        questions=questions,
        image_path=preview_png,
    )

    match_ans = resp.answers["matches_spec"]
    assert isinstance(match_ans, NoulAnswer)
    matches_prob = match_ans.probability

    action_ans = resp.answers["action"]
    assert isinstance(action_ans, ChoiceAnswer)
    action_choice = action_ans.choice

    if action_choice == "pass" and matches_prob >= 0.5:
        return VisionVerdict(
            matches_spec=True,
            action="pass",
            summary=f"Decision model {model} passed Gate 2 (matches_spec={matches_prob:.2f}).",
            issues=[],
        )

    defect_probs: list[tuple[float, str, str, str]] = []
    for q_key, _, problem_text, directive_text in _DEFECT_SPECS:
        ans = resp.answers[q_key]
        assert isinstance(ans, NoulAnswer)
        defect_probs.append((ans.probability, q_key, problem_text, directive_text))

    resolved_action = action_choice
    if resolved_action not in ("fix_cad", "regenerate_comfy", "escalate"):
        non_pass_probs = {
            k: v
            for k, v in action_ans.probabilities.items()
            if k in ("fix_cad", "regenerate_comfy", "escalate")
        }
        if non_pass_probs:
            resolved_action = max(non_pass_probs.items(), key=lambda kv: kv[1])[0]
        else:
            mesh_prob = next(
                (p for p, k, _, _ in defect_probs if k == "defect_poor_mesh_quality"),
                0.0,
            )
            if mesh_prob >= 0.5 and pipeline_kind != "parametric":
                resolved_action = "regenerate_comfy"
            else:
                resolved_action = "fix_cad"

    target_part: str | None = None
    if "affected_part" in resp.answers:
        part_ans = resp.answers["affected_part"]
        assert isinstance(part_ans, ChoiceAnswer)
        if part_ans.choice != "assembly":
            target_part = part_ans.choice

    flagged = [(p, prob_txt, dir_txt) for p, _, prob_txt, dir_txt in defect_probs if p >= 0.5]
    if not flagged and defect_probs:
        top_p, _, top_prob_txt, top_dir_txt = max(defect_probs, key=lambda item: item[0])
        flagged = [(top_p, top_prob_txt, top_dir_txt)]

    issues = [
        VisionIssue(
            part=target_part,
            problem=f"{prob_txt} (p={prob:.2f})",
            directive=dir_txt,
        )
        for prob, prob_txt, dir_txt in flagged
    ]

    summary = (
        f"Decision model {model} flagged {resolved_action} "
        f"(matches_spec={matches_prob:.2f})."
    )
    return VisionVerdict(
        matches_spec=False,
        action=resolved_action,  # type: ignore[arg-type]
        summary=summary,
        issues=issues,
    )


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
