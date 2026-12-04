"""Append-only JSONL run telemetry for benchmarking and fine-tuning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class RunRecord(BaseModel):
    """Structured telemetry record emitted for each partsmith pipeline run."""

    run_id: str
    timestamp: str
    command: Literal["new", "edit", "build"]
    project_dir: str
    spec_or_instruction: str
    pipeline: Literal["parametric", "organic_comfy", "hybrid"]
    profile: str
    models: dict[str, str] = Field(default_factory=dict)
    gate1_attempts: int = 0
    gate2_attempts: int = 0
    gate1_passed: bool = False
    gate2_status: Literal["passed", "failed", "skipped", "escalated"] = "skipped"
    duration_s: float = 0.0
    status: str
    params: dict[str, Any] = Field(default_factory=dict)
    final_code: str | None = None
    lint_summary: dict[str, Any] = Field(default_factory=dict)
    vision_summary: dict[str, Any] = Field(default_factory=dict)


def append_run_record(log_path: Path, record: RunRecord) -> Path:
    """Append a RunRecord as a single compact JSON line and return the resolved path."""
    resolved = Path(log_path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    line = record.model_dump_json() + "\n"
    with resolved.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return resolved


def read_run_records(log_path: Path) -> list[RunRecord]:
    """Read all RunRecord entries from a JSONL telemetry file."""
    resolved = Path(log_path).expanduser().resolve()
    if not resolved.is_file():
        return []
    content = resolved.read_text(encoding="utf-8")
    if not content.strip():
        return []
    return [
        RunRecord.model_validate_json(line.strip()) for line in content.splitlines() if line.strip()
    ]
