"""Modular ComfyUI workflow template registry and parameter injection."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from partsmith.comfy.client import ComfyError


class _MissingTemplateError(ComfyError, KeyError):
    """Raised when a requested ComfyUI template does not exist in the registry."""

    def __str__(self) -> str:
        return Exception.__str__(self)


def _default_templates_dir() -> Path:
    """Resolve templates/comfy relative to the repo root with a CWD fallback."""
    candidate = Path(__file__).resolve().parents[3] / "templates" / "comfy"
    if candidate.is_dir():
        return candidate
    cwd_candidate = Path.cwd() / "templates" / "comfy"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return candidate


class ComfyTemplateMeta(BaseModel):
    """Metadata and parameter bindings for a ComfyUI API workflow template."""

    name: str
    stage: Literal["concept_image", "multiview", "image_to_3d"]
    description: str
    model_loader_node: str | None = None
    model_input_field: str | None = None
    output_node_id: str
    output_kind: Literal["image", "mesh"]
    parameters: dict[str, list[str]] = Field(default_factory=dict)


class ComfyTemplateRegistry:
    """Loads paired `<name>.json` + `<name>.meta.json` ComfyUI workflow templates."""

    def __init__(self, templates_dir: Path | None = None) -> None:
        self.templates_dir = (
            Path(templates_dir) if templates_dir is not None else _default_templates_dir()
        )
        self._entries: dict[str, tuple[ComfyTemplateMeta, dict[str, Any]]] = {}
        self._load_all()

    def _load_all(self) -> None:
        self._entries.clear()
        if not self.templates_dir.is_dir():
            return

        for meta_path in sorted(self.templates_dir.glob("*.meta.json")):
            stem_name = meta_path.name.removesuffix(".meta.json")
            workflow_path = meta_path.with_name(f"{stem_name}.json")
            if not workflow_path.is_file():
                raise ComfyError(
                    f"Missing workflow JSON for template metadata {meta_path}: "
                    f"expected {workflow_path}."
                )

            try:
                meta = ComfyTemplateMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
                workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ComfyError(f"Failed loading ComfyUI template '{stem_name}': {exc}") from exc

            if not isinstance(workflow, dict):
                raise ComfyError(
                    f"ComfyUI workflow {workflow_path} must be a JSON object mapping node IDs."
                )

            self._validate_bindings(meta, workflow, meta_path)
            self._entries[meta.name] = (meta, workflow)

    @staticmethod
    def _validate_bindings(
        meta: ComfyTemplateMeta,
        workflow: dict[str, Any],
        meta_path: Path,
    ) -> None:
        if meta.output_node_id not in workflow:
            raise ComfyError(
                f"Template {meta.name!r} ({meta_path}) output_node_id "
                f"{meta.output_node_id!r} not found in workflow."
            )
        for param_name, target in meta.parameters.items():
            if len(target) != 2:
                raise ComfyError(
                    f"Template {meta.name!r} parameter {param_name!r} must map to "
                    f"[node_id, input_key], got {target!r}."
                )
            node_id, _input_key = target
            node = workflow.get(node_id)
            if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                raise ComfyError(
                    f"Template {meta.name!r} parameter {param_name!r} targets missing node "
                    f"or inputs dict at node_id={node_id!r}."
                )

    def list_templates(self, stage: str | None = None) -> list[ComfyTemplateMeta]:
        """Return metadata for all loaded templates, optionally filtered by stage."""
        metas = [meta for meta, _ in self._entries.values()]
        if stage is not None:
            metas = [meta for meta in metas if meta.stage == stage]
        return metas

    def get(self, name: str) -> tuple[ComfyTemplateMeta, dict[str, Any]]:
        """Return `(meta, deep_copied_workflow)` for template `name`."""
        if name not in self._entries:
            available = ", ".join(sorted(self._entries)) or "<none>"
            raise _MissingTemplateError(
                f"Unknown ComfyUI template {name!r}. Available: {available}"
            )
        meta, workflow = self._entries[name]
        return meta, copy.deepcopy(workflow)

    def render_workflow(
        self,
        name: str,
        params: dict[str, Any],
    ) -> tuple[ComfyTemplateMeta, dict[str, Any]]:
        """Deep-copy template `name` and inject provided non-None parameters."""
        meta, workflow = self.get(name)
        for param_name, value in params.items():
            if value is None:
                continue
            target = meta.parameters.get(param_name)
            if target is None:
                continue
            node_id, input_key = target
            node = workflow.get(node_id)
            if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
                raise ComfyError(
                    f"Template {name!r} parameter {param_name!r} targets missing inputs "
                    f"at node {node_id!r}."
                )
            node["inputs"][input_key] = value
        return meta, workflow
