"""Typed System-1 failure triage and duplicate-signature circuit breaker."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from partsmith.llm.client import LLMError, OpenAICompatClient
from partsmith.llm.decisions import ChoiceAnswer, DecisionClient
from partsmith.llm.router import extract_param_updates
from partsmith.llm.schemas import TriageDiagnosis

_LINE_NUM_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_TMP_PATH_RE = re.compile(r"/(?:tmp|var/folders)[^\s:'\"]+")
_WS_RE = re.compile(r"\s+")

_TRIAGE_SYSTEM_PROMPT = """\
You are the System-1 error triage engineer for partsmith parametric CAD scripts.
Given the failing cadkit Python script, error text, and optional Gate 1 lint report,
identify the root cause and return a concise, actionable repair diagnosis:
- "patch_param": fixable by updating existing numeric/scalar keys in PARAMS (fill param_updates).
- "switch_to_chamfer": fillet_edges failed (e.g., StdFail_NotDone or radius > edge/wall);
  switch fillet_edges(...) to chamfer_edges(...) or smaller radius.
- "simplify_feature": shell/boolean/fillet chain is over-constrained and must be simplified.
- "fix_code": requires structural cadkit fix (grounding at z=0, teardrop=True horizontal holes,
  thicker walls >= profile min, merging floating bodies, fixing unique part names).
- "escalate": irreconcilable failure that cannot be solved locally.
Keep directive concrete, referencing the target_part when known.
Respond strictly as JSON matching the TriageDiagnosis schema."""


def _normalize_error_text(error_text: str) -> str:
    text = error_text.strip()
    if not text:
        return ""
    if "Traceback (most recent call last):" in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = lines[-1] if lines else text
    text = _TMP_PATH_RE.sub("<tmp>", text)
    text = _LINE_NUM_RE.sub("line ?", text)
    text = _HEX_ADDR_RE.sub("0x?", text)
    text = _WS_RE.sub(" ", text).strip().lower()
    return text


def _extract_lint_tokens(lint_report: dict[str, Any] | None) -> list[str]:
    if not isinstance(lint_report, dict):
        return []
    issues = lint_report.get("issues")
    if isinstance(issues, list) and issues:
        tokens = {
            f"{item.get('severity', 'error')}:{item.get('code', '')}:{item.get('part') or ''}"
            for item in issues
            if isinstance(item, dict)
        }
        return sorted(tokens)
    if "passed" in lint_report:
        return [f"passed:{bool(lint_report['passed'])}"]
    return []


def failure_signature(error_text: str, lint_report: dict[str, Any] | None = None) -> str:
    """Compute a deterministic normalized fingerprint for a CAD or Gate 1 failure."""
    err_norm = _normalize_error_text(error_text)
    lint_tokens = _extract_lint_tokens(lint_report)
    canonical = f"{err_norm}|{'|'.join(lint_tokens)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


_ROOT_CAUSE_DIRECTIVES = {
    "fillet_or_chamfer_failed": (
        "Switch fillet_edges(...) to chamfer_edges(r=0.5) or reduce radius below wall thickness / 2"
    ),
    "thin_wall": "Increase wall or shell thickness to at least profile min_wall_mm (>= 1.6 mm)",
    "overhang_exceeds_limit": (
        "Eliminate >45 deg unsupported overhangs or use teardrop=True on horizontal holes"
    ),
    "floating_or_disconnected_part": (
        "Use part.bounds / part.size with place(...) or add(...) so all bodies overlap and connect"
    ),
    "not_grounded_at_z0": "Translate parts onto z = 0 build plate using place(..., z=0)",
    "non_watertight_or_boolean_error": (
        "Fix degenerate/coplanar boolean cuts or simplify intersecting geometry"
    ),
    "cadkit_api_or_syntax_error": (
        "Fix the Python syntax, sandbox allowlist, or cadkit function signature error"
    ),
    "exceeds_build_volume": "Scale down or reposition parts so assembly fits inside build_volume",
    "invalid_params_or_dimension": (
        "Correct out-of-range dimensions or top-level PARAMS literal values"
    ),
    "irreconcilable_spec": "Escalate: geometry constraints conflict irreconcilably",
}


def _compact_lint_issues(lint_report: dict[str, Any] | None) -> list[dict[str, str]]:
    if not isinstance(lint_report, dict):
        return []
    raw_issues = lint_report.get("issues")
    if not isinstance(raw_issues, list):
        return []
    compact: list[dict[str, str]] = []
    for item in raw_issues[:10]:
        if isinstance(item, dict):
            compact.append(
                {
                    "severity": str(item.get("severity", "error")),
                    "code": str(item.get("code", "")),
                    "part": str(item.get("part") or ""),
                    "message": str(item.get("message", ""))[:180],
                }
            )
    return compact


def _extract_part_names(
    lint_report: dict[str, Any] | None,
    part_names: list[str] | None,
) -> list[str]:
    names: list[str] = list(part_names or [])
    if isinstance(lint_report, dict):
        issues = lint_report.get("issues")
        if isinstance(issues, list):
            for item in issues:
                if isinstance(item, dict) and item.get("part"):
                    names.append(str(item["part"]))
    return list(dict.fromkeys(n for n in names if n and n != "assembly"))


def triage_failure_decision(
    client: DecisionClient,
    model: str,
    code: str,
    error_text: str,
    lint_report: dict[str, Any] | None = None,
    previous_signatures: list[str] | None = None,
    current_params: dict[str, Any] | None = None,
    *,
    part_names: list[str] | None = None,
    param_extractor_client: OpenAICompatClient | None = None,
    param_extractor_model: str = "",
) -> TriageDiagnosis:
    """Diagnose a CAD/lint failure via Decision model, keeping duplicate circuit breaker."""
    sig = failure_signature(error_text, lint_report)
    if previous_signatures and sig in previous_signatures:
        return TriageDiagnosis(
            root_cause="repeated_failure",
            action="escalate",
            target_part=None,
            param_updates={},
            directive=(
                f"Circuit breaker tripped: failure signature {sig} already occurred. "
                "Stop retrying and escalate."
            ),
        )

    compact_issues = _compact_lint_issues(lint_report)
    known_parts = _extract_part_names(lint_report, part_names)
    err_summary = error_text.strip()[:1200] or "(none)"

    # Keep high-signal error and lint fields first so Clef's 2,000-token window
    # never truncates the failure context.
    state: dict[str, Any] = {
        "error_text": err_summary,
        "lint_issues": compact_issues,
        "param_keys": sorted(current_params.keys()) if current_params else [],
        "part_names": known_parts,
        "code_excerpt": code.strip()[:3500],
    }
    questions: dict[str, dict[str, Any]] = {
        "action": {
            "type": "choice",
            "instructions": "Select the best repair action for this build or lint failure.",
            "criteria": {
                "patch_param": "Fixable by adjusting existing scalar keys in PARAMS.",
                "switch_to_chamfer": "Fillet failed (e.g. StdFail_NotDone); switch to chamfer.",
                "simplify_feature": "Shell, fillet, or boolean chain is over-constrained.",
                "fix_code": "Requires editing cadkit geometry, grounding, teardrop, or walls.",
                "escalate": "Irreconcilable failure that cannot be solved locally.",
            },
        },
        "root_cause": {
            "type": "choice",
            "instructions": "Classify the primary failure root cause.",
            "criteria": {
                "fillet_or_chamfer_failed": "OpenCascade fillet/chamfer error (StdFail_NotDone).",
                "thin_wall": "Wall or shell thickness below minimum printable threshold.",
                "overhang_exceeds_limit": (
                    "Unsupported overhang angle/area too large or non-teardrop hole."
                ),
                "floating_or_disconnected_part": "Disconnected shell or floating body.",
                "not_grounded_at_z0": "Part does not rest flat on z=0 build plate.",
                "non_watertight_or_boolean_error": (
                    "Non-manifold mesh or boolean cut/union failure."
                ),
                "cadkit_api_or_syntax_error": (
                    "Python syntax, NameError, TypeError, or sandbox error."
                ),
                "exceeds_build_volume": "Assembly exceeds printer bed dimensions.",
                "invalid_params_or_dimension": "Invalid dimension or zero/negative size.",
                "irreconcilable_spec": "Contradictory requirements.",
            },
        },
    }
    if known_parts:
        part_choices = [*known_parts[:20], "assembly"]
        questions["target_part"] = {
            "type": "choice",
            "instructions": "Which named part (or whole assembly) caused the failure?",
            "criteria": {p: f"Issue originates in '{p}'." for p in part_choices},
        }

    resp = client.decide(model=model, state=state, questions=questions)

    action_ans = resp.answers["action"]
    assert isinstance(action_ans, ChoiceAnswer)
    action = action_ans.choice
    if action not in (
        "patch_param",
        "simplify_feature",
        "switch_to_chamfer",
        "fix_code",
        "escalate",
    ):
        action = "fix_code"

    cause_ans = resp.answers["root_cause"]
    assert isinstance(cause_ans, ChoiceAnswer)
    root_cause = cause_ans.choice

    target_part: str | None = None
    if "target_part" in resp.answers:
        part_ans = resp.answers["target_part"]
        assert isinstance(part_ans, ChoiceAnswer)
        if part_ans.choice != "assembly":
            target_part = part_ans.choice

    base_directive = _ROOT_CAUSE_DIRECTIVES.get(
        root_cause,
        "Fix the CAD script error or Gate 1 printability violation.",
    )
    target_label = f" on part '{target_part}'" if target_part else ""
    top_err_line = err_summary.splitlines()[0][:200] if err_summary else ""
    directive = f"{base_directive}{target_label}."
    if top_err_line and top_err_line != "(none)":
        directive = f"{directive} Context: {top_err_line}"

    param_updates: dict[str, float | int | str | bool] = {}
    if (
        action == "patch_param"
        and current_params
        and param_extractor_client is not None
        and param_extractor_model
    ):
        try:
            param_updates = extract_param_updates(
                param_extractor_client,
                param_extractor_model,
                directive,
                current_params,
            )
        except LLMError:
            param_updates = {}

    return TriageDiagnosis(
        root_cause=root_cause,
        action=action,  # type: ignore[arg-type]
        target_part=target_part,
        param_updates=param_updates,
        directive=directive,
    )


def triage_failure(
    client: OpenAICompatClient,
    model: str,
    code: str,
    error_text: str,
    lint_report: dict[str, Any] | None = None,
    previous_signatures: list[str] | None = None,
) -> TriageDiagnosis:
    """Diagnose a CAD/lint failure, tripping an early circuit breaker on repeated signatures."""
    sig = failure_signature(error_text, lint_report)
    if previous_signatures and sig in previous_signatures:
        return TriageDiagnosis(
            root_cause="repeated_failure",
            action="escalate",
            target_part=None,
            param_updates={},
            directive=(
                f"Circuit breaker tripped: failure signature {sig} already occurred. "
                "Stop retrying and escalate."
            ),
        )

    lint_block = json.dumps(lint_report, indent=2) if lint_report is not None else "null"
    user_prompt = (
        f"Error text:\n{error_text.strip() or '(none)'}\n\n"
        f"Gate 1 lint report:\n{lint_block}\n\n"
        f"Current model.py:\n```python\n{code.strip()}\n```"
    )
    messages = [
        {"role": "system", "content": _TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return client.chat_json(model=model, messages=messages, schema_model=TriageDiagnosis)
