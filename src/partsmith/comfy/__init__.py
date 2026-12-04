"""ComfyUI integration package for partsmith."""

from __future__ import annotations

from partsmith.comfy.client import ComfyClient, ComfyError
from partsmith.comfy.pipeline import ComfyStageResult, run_modular_3d_pipeline
from partsmith.comfy.registry import ComfyTemplateMeta, ComfyTemplateRegistry

__all__ = [
    "ComfyClient",
    "ComfyError",
    "ComfyStageResult",
    "ComfyTemplateMeta",
    "ComfyTemplateRegistry",
    "run_modular_3d_pipeline",
]
