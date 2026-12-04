"""Pydantic models for Gate 1 deterministic printability reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class LintIssue(BaseModel):
    """Single deterministic printability error or warning."""

    code: str
    severity: Literal["error", "warning"]
    part: str | None = None
    message: str
    metric: dict[str, Any] = Field(default_factory=dict)


class PartMetrics(BaseModel):
    """Geometric metrics computed for an individual named part."""

    name: str
    watertight: bool
    is_volume: bool
    body_count: int
    bounds_min: list[float]
    bounds_max: list[float]
    size_mm: list[float]
    volume_mm3: float
    overhang_area_mm2: float
    max_overhang_deg: float
    estimated_min_wall_mm: float | None = None


class LintReport(BaseModel):
    """Complete Gate 1 deterministic printability verification report."""

    passed: bool
    error_count: int
    warning_count: int
    assembly_bounds_min: list[float]
    assembly_bounds_max: list[float]
    assembly_size_mm: list[float]
    bed_contact_area_mm2: float
    overhang_area_mm2: float
    estimated_min_wall_mm: float | None = None
    issues: list[LintIssue] = Field(default_factory=list)
    parts: list[PartMetrics] = Field(default_factory=list)
