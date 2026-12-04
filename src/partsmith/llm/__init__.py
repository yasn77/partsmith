"""Typed local LLM client, System-1 router/triage/vision critic, and cadkit coder."""

from partsmith.llm.client import LLMError, OpenAICompatClient, extract_python_code
from partsmith.llm.coder import (
    CADKIT_CHEATSHEET,
    edit_model_script,
    fix_model_script,
    generate_model_script,
)
from partsmith.llm.router import plan_edit, route_design, select_comfy_params
from partsmith.llm.schemas import (
    ComfySelection,
    EditStrategy,
    RouteDecision,
    TriageDiagnosis,
    VisionIssue,
    VisionVerdict,
    strict_json_schema,
)
from partsmith.llm.triage import failure_signature, triage_failure
from partsmith.llm.vision_critic import critique_render

__all__ = [
    "CADKIT_CHEATSHEET",
    "ComfySelection",
    "EditStrategy",
    "LLMError",
    "OpenAICompatClient",
    "RouteDecision",
    "TriageDiagnosis",
    "VisionIssue",
    "VisionVerdict",
    "critique_render",
    "edit_model_script",
    "extract_python_code",
    "failure_signature",
    "fix_model_script",
    "generate_model_script",
    "plan_edit",
    "route_design",
    "select_comfy_params",
    "strict_json_schema",
    "triage_failure",
]
