"""Typed Pydantic v2 schemas and JSON Schema helpers for local System-1 / Vision models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class RouteDecision(BaseModel):
    """Typed System-1 routing plan choosing parametric, ComfyUI, or hybrid generation."""

    model_config = ConfigDict(extra="forbid")

    pipeline: Literal["parametric", "organic_comfy", "hybrid"]
    comfy_template: str | None = None
    recipe_tags: list[str] = Field(default_factory=list)
    complexity: Literal["low", "medium", "high"] = "medium"
    rationale: str = ""


class EditStrategy(BaseModel):
    """Typed edit plan selecting fast AST parameter patching vs full code editing."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["param_patch", "code_edit"]
    param_updates: dict[str, float | int | str | bool] = Field(default_factory=dict)
    directive: str = ""
    rationale: str = ""


class ParamPatch(BaseModel):
    """Lightweight typed scalar parameter extraction for AST PARAMS patching."""

    model_config = ConfigDict(extra="forbid")

    param_updates: dict[str, float | int | str | bool] = Field(default_factory=dict)


class TriageDiagnosis(BaseModel):
    """Typed System-1 diagnosis for OpenCascade kernel or Gate 1 lint failures."""

    model_config = ConfigDict(extra="forbid")

    root_cause: str
    action: Literal["patch_param", "simplify_feature", "switch_to_chamfer", "fix_code", "escalate"]
    target_part: str | None = None
    param_updates: dict[str, float | int | str | bool] = Field(default_factory=dict)
    directive: str


class VisionIssue(BaseModel):
    """Single visual proportion, alignment, or orientation issue reported by VLM."""

    model_config = ConfigDict(extra="forbid")

    part: str | None = None
    problem: str
    directive: str


class VisionVerdict(BaseModel):
    """Typed Gate 2 multimodal verification verdict on a 4-view contact sheet."""

    model_config = ConfigDict(extra="forbid")

    matches_spec: bool
    action: Literal["pass", "fix_cad", "regenerate_comfy", "escalate"]
    summary: str = ""
    issues: list[VisionIssue] = Field(default_factory=list)


class ComfySelection(BaseModel):
    """Typed System-1 selection of ComfyUI 3D workflow template and generation settings."""

    model_config = ConfigDict(extra="forbid")

    template: str
    concept_prompt: str
    use_multiview: bool = False
    checkpoint: str | None = None
    seed: int = 42
    target_faces: int = 40000


def _apply_strict_object_rules(node: Any) -> None:
    """Recursively enforce additionalProperties=False on object schemas with properties."""
    if isinstance(node, list):
        for item in node:
            _apply_strict_object_rules(item)
        return
    if not isinstance(node, dict):
        return

    # Leave open dict[str, ...] schemas (without explicit "properties") intact so their
    # additionalProperties value-type sub-schema is preserved.
    if node.get("type") == "object" and isinstance(node.get("properties"), dict):
        node["additionalProperties"] = False
        node["required"] = list(node["properties"].keys())

    for defs_key in ("$defs", "definitions"):
        defs = node.get(defs_key)
        if isinstance(defs, dict):
            for sub in defs.values():
                _apply_strict_object_rules(sub)

    props = node.get("properties")
    if isinstance(props, dict):
        for sub in props.values():
            _apply_strict_object_rules(sub)

    for key in ("items", "prefixItems", "anyOf", "oneOf", "allOf"):
        if key in node:
            _apply_strict_object_rules(node[key])

    addl = node.get("additionalProperties")
    if isinstance(addl, dict):
        _apply_strict_object_rules(addl)


def strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate an OpenAI-compatible strict JSON Schema for a Pydantic v2 BaseModel."""
    schema = model_cls.model_json_schema()
    _apply_strict_object_rules(schema)
    return schema
