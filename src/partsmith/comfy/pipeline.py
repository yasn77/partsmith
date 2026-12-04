"""Modular multi-stage ComfyUI 3D generation pipeline with /free VRAM clearing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from partsmith.comfy.client import ComfyClient, ComfyError
from partsmith.comfy.registry import ComfyTemplateRegistry

_IMAGE_OUTPUT_KEYS: tuple[str, ...] = ("images", "files")
_MESH_OUTPUT_KEYS: tuple[str, ...] = ("3d", "meshes", "mesh", "files", "images")


class ComfyStageResult(BaseModel):
    """Structured result from executing the modular ComfyUI 3D pipeline."""

    concept_image_path: str | None = None
    multiview_paths: list[str] = Field(default_factory=list)
    mesh_path: str
    template_3d: str
    seed: int
    vram_freed_count: int = 0


def _frame_concept_prompt(prompt: str) -> str:
    """Wrap raw prompt with white-background isolated-object framing for Stage 1."""
    cleaned = prompt.strip()
    if "white background" in cleaned.lower():
        return cleaned
    return (
        f"{cleaned}, isolated single object centered on a pure solid white background, "
        "studio product lighting, sharp silhouette, clean full view"
    )


def _uploaded_image_ref(upload_resp: dict[str, Any], fallback_name: str) -> str:
    """Format ComfyUI /upload/image response into a LoadImage input filename."""
    name = str(upload_resp.get("name") or fallback_name)
    subfolder = str(upload_resp.get("subfolder") or "").strip("/")
    return f"{subfolder}/{name}" if subfolder else name


def _extract_output_items(
    outputs: dict[str, Any],
    output_node_id: str,
    keys: tuple[str, ...],
) -> list[dict[str, str]]:
    """Extract normalized ComfyUI output descriptors from `outputs[output_node_id]`."""
    if output_node_id not in outputs:
        raise ComfyError(
            f"ComfyUI history outputs missing expected node {output_node_id!r}. "
            f"Available nodes: {sorted(outputs.keys())}"
        )
    node_output = outputs[output_node_id]
    if not isinstance(node_output, dict):
        raise ComfyError(
            f"ComfyUI node {output_node_id!r} output must be a dict, "
            f"got {type(node_output).__name__}."
        )

    for key in keys:
        raw_items = node_output.get(key)
        if not raw_items:
            continue
        seq = raw_items if isinstance(raw_items, list) else [raw_items]
        parsed: list[dict[str, str]] = []
        for item in seq:
            if isinstance(item, dict) and item.get("filename"):
                parsed.append(
                    {
                        "filename": str(item["filename"]),
                        "subfolder": str(item.get("subfolder", "")),
                        "type": str(item.get("type", "output")),
                    }
                )
            elif isinstance(item, str) and item:
                parsed.append({"filename": item, "subfolder": "", "type": "output"})
        if parsed:
            return parsed

    raise ComfyError(
        f"No output artifacts found under keys {keys} for node {output_node_id!r}: {node_output}"
    )


def run_modular_3d_pipeline(
    client: ComfyClient,
    registry: ComfyTemplateRegistry,
    out_dir: Path,
    *,
    prompt: str,
    template_3d: str = "stage2_hunyuan3d_v2_1",
    ref_image: Path | None = None,
    concept_template: str = "stage1_concept_image",
    multiview_template: str | None = None,
    seed: int = 42,
    target_faces: int = 40000,
    checkpoint: str | None = None,
) -> ComfyStageResult:
    """Run Stage 1 (optional) -> [Stage 1b] -> Stage 2 Image-to-3D with /free between stages."""
    workspace_out = Path(out_dir)
    workspace_out.mkdir(parents=True, exist_ok=True)

    vram_freed_count = 0
    concept_image_path: str | None = None
    multiview_paths: list[str] = []

    if ref_image is not None:
        ref_path = Path(ref_image)
        if not ref_path.is_file():
            raise ComfyError(f"Reference image not found: {ref_path}")
        active_image_path = ref_path
    else:
        concept_meta, concept_wf = registry.render_workflow(
            concept_template,
            {
                "prompt": _frame_concept_prompt(prompt),
                "seed": seed,
            },
        )
        concept_pid = client.queue_prompt(concept_wf)
        concept_history = client.wait_for_prompt(concept_pid)
        concept_items = _extract_output_items(
            concept_history["outputs"],
            concept_meta.output_node_id,
            _IMAGE_OUTPUT_KEYS,
        )
        concept_item = concept_items[0]
        concept_dest = workspace_out / "concept.png"
        client.download_output(
            concept_item["filename"],
            concept_dest,
            subfolder=concept_item["subfolder"],
            file_type=concept_item["type"],
        )
        client.free_vram()
        vram_freed_count += 1
        concept_image_path = str(concept_dest)
        active_image_path = concept_dest

    if multiview_template:
        mv_upload = client.upload_image(active_image_path)
        mv_image_ref = _uploaded_image_ref(mv_upload, active_image_path.name)
        mv_meta, mv_wf = registry.render_workflow(
            multiview_template,
            {
                "image": mv_image_ref,
                "prompt": prompt,
                "seed": seed,
            },
        )
        mv_pid = client.queue_prompt(mv_wf)
        mv_history = client.wait_for_prompt(mv_pid)
        mv_items = _extract_output_items(
            mv_history["outputs"],
            mv_meta.output_node_id,
            _IMAGE_OUTPUT_KEYS,
        )
        for idx, mv_item in enumerate(mv_items):
            ext = Path(mv_item["filename"]).suffix or ".png"
            mv_dest = workspace_out / f"multiview_{idx}{ext}"
            client.download_output(
                mv_item["filename"],
                mv_dest,
                subfolder=mv_item["subfolder"],
                file_type=mv_item["type"],
            )
            multiview_paths.append(str(mv_dest))
        client.free_vram()
        vram_freed_count += 1

    stage2_upload = client.upload_image(active_image_path)
    stage2_image_ref = _uploaded_image_ref(stage2_upload, active_image_path.name)
    stage2_meta, stage2_wf = registry.render_workflow(
        template_3d,
        {
            "image": stage2_image_ref,
            "seed": seed,
            "target_faces": target_faces,
            "checkpoint": checkpoint,
        },
    )
    stage2_pid = client.queue_prompt(stage2_wf)
    stage2_history = client.wait_for_prompt(stage2_pid)
    mesh_items = _extract_output_items(
        stage2_history["outputs"],
        stage2_meta.output_node_id,
        _MESH_OUTPUT_KEYS,
    )
    mesh_item = mesh_items[0]
    mesh_ext = Path(mesh_item["filename"]).suffix or ".glb"
    mesh_dest = workspace_out / f"comfy_{template_3d}{mesh_ext}"
    client.download_output(
        mesh_item["filename"],
        mesh_dest,
        subfolder=mesh_item["subfolder"],
        file_type=mesh_item["type"],
    )
    client.free_vram()
    vram_freed_count += 1

    return ComfyStageResult(
        concept_image_path=concept_image_path,
        multiview_paths=multiview_paths,
        mesh_path=str(mesh_dest),
        template_3d=template_3d,
        seed=seed,
        vram_freed_count=vram_freed_count,
    )
