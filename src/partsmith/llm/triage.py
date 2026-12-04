"""Typed System-1 failure triage and duplicate-signature circuit breaker."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from partsmith.llm.client import OpenAICompatClient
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
