"""Typed local LLM client, Decision API client, System-1 adapters, and cadkit coder."""

from partsmith.llm.client import (
    LLMError,
    OpenAICompatClient,
    extract_python_code,
    is_vision_unsupported_error,
    model_supports_vision_from_metadata,
)
from partsmith.llm.coder import (
    CADKIT_CHEATSHEET,
    edit_model_script,
    fix_model_script,
    generate_model_script,
)
from partsmith.llm.decisions import (
    ChoiceAnswer,
    DecisionClient,
    DecisionError,
    DecisionResponse,
    NoulAnswer,
    ScoreAnswer,
    prepare_decision_image_data_url,
)
from partsmith.llm.router import (
    extract_param_updates,
    plan_edit,
    plan_edit_decision,
    route_design,
    route_design_decision,
    select_comfy_params,
    select_comfy_params_decision,
)
from partsmith.llm.schemas import (
    ComfySelection,
    EditStrategy,
    ParamPatch,
    RouteDecision,
    TriageDiagnosis,
    VisionIssue,
    VisionVerdict,
    strict_json_schema,
)
from partsmith.llm.triage import failure_signature, triage_failure, triage_failure_decision
from partsmith.llm.vision_critic import critique_render, critique_render_decision

__all__ = [
    "CADKIT_CHEATSHEET",
    "ChoiceAnswer",
    "ComfySelection",
    "DecisionClient",
    "DecisionError",
    "DecisionResponse",
    "EditStrategy",
    "LLMError",
    "NoulAnswer",
    "OpenAICompatClient",
    "ParamPatch",
    "RouteDecision",
    "ScoreAnswer",
    "TriageDiagnosis",
    "VisionIssue",
    "VisionVerdict",
    "critique_render",
    "critique_render_decision",
    "edit_model_script",
    "extract_param_updates",
    "extract_python_code",
    "failure_signature",
    "fix_model_script",
    "generate_model_script",
    "is_vision_unsupported_error",
    "model_supports_vision_from_metadata",
    "plan_edit",
    "plan_edit_decision",
    "prepare_decision_image_data_url",
    "route_design",
    "route_design_decision",
    "select_comfy_params",
    "select_comfy_params_decision",
    "strict_json_schema",
    "triage_failure",
    "triage_failure_decision",
]
