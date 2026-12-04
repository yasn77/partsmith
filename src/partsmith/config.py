"""Configuration and printer profile loading for partsmith."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def _default_repo_root() -> Path:
    """Resolve the repository root relative to this source file or CWD."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs").is_dir():
        return candidate
    cwd = Path.cwd()
    if (cwd / "configs").is_dir():
        return cwd
    return candidate


def user_config_dir() -> Path:
    """Return the user-level partsmith configuration directory."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "partsmith"


class EndpointsConfig(BaseModel):
    """Network and local viewer service endpoints."""

    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = "local"
    triage_base_url: str = ""
    vision_base_url: str = ""
    comfy_url: str = "http://127.0.0.1:8188"
    viewer_host: str = "127.0.0.1"
    viewer_port: int = Field(default=3939, ge=1, le=65535)

    def effective_triage_base_url(self) -> str:
        """Return triage endpoint URL, falling back to llm_base_url."""
        return self.triage_base_url or self.llm_base_url

    def effective_vision_base_url(self) -> str:
        """Return vision endpoint URL, falling back to llm_base_url."""
        return self.vision_base_url or self.llm_base_url


class ModelsConfig(BaseModel):
    """Configured model identifiers per role."""

    coder_model: str = ""
    triage_model: str = ""
    vision_model: str = ""


class RetriesConfig(BaseModel):
    """Bounded loop and sandbox execution limits."""

    max_gate1_retries: int = Field(default=3, ge=0, le=10)
    max_gate2_retries: int = Field(default=2, ge=0, le=10)
    sandbox_timeout_s: int = Field(default=30, ge=1, le=600)


class PrinterConfig(BaseModel):
    """Printer selection settings."""

    default_profile: str = "fdm_04mm"


class TelemetryConfig(BaseModel):
    """JSONL run telemetry settings."""

    log_path: str = "~/.local/share/partsmith/runs.jsonl"

    def resolved_log_path(self) -> Path:
        """Return expanded Path for the JSONL telemetry file."""
        return Path(self.log_path).expanduser()


class PrinterProfile(BaseModel):
    """Physical constraints and printability thresholds for a 3D printer."""

    name: str = "fdm_04mm"
    nozzle_mm: float = Field(default=0.4, gt=0.0)
    layer_height_mm: float = Field(default=0.2, gt=0.0)
    max_overhang_deg: float = Field(default=45.0, ge=0.0, le=90.0)
    min_wall_mm: float = Field(default=1.2, gt=0.0)
    clearance_mm: float = Field(default=0.25, ge=0.0)
    bed_x_mm: float = Field(default=256.0, gt=0.0)
    bed_y_mm: float = Field(default=256.0, gt=0.0)
    bed_z_mm: float = Field(default=256.0, gt=0.0)
    min_bed_contact_mm2: float = Field(default=25.0, ge=0.0)
    overhang_area_warn_mm2: float = Field(default=5.0, ge=0.0)
    overhang_area_error_mm2: float = Field(default=25.0, ge=0.0)


class PartsmithConfig(BaseModel):
    """Top-level validated configuration for partsmith."""

    endpoints: EndpointsConfig = Field(default_factory=EndpointsConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    retries: RetriesConfig = Field(default_factory=RetriesConfig)
    printer: PrinterConfig = Field(default_factory=PrinterConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override mapping into a copy of base."""
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _read_toml(path: Path) -> dict[str, Any]:
    """Read and parse a TOML file."""
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid TOML config structure in {path}")
    return data


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """Apply PARTSMITH_* environment variable overrides onto raw config dict."""
    env_map: list[tuple[str, tuple[str, str], Any]] = [
        ("PARTSMITH_LLM_BASE_URL", ("endpoints", "llm_base_url"), str),
        ("PARTSMITH_LLM_API_KEY", ("endpoints", "llm_api_key"), str),
        ("PARTSMITH_TRIAGE_BASE_URL", ("endpoints", "triage_base_url"), str),
        ("PARTSMITH_VISION_BASE_URL", ("endpoints", "vision_base_url"), str),
        ("PARTSMITH_COMFY_URL", ("endpoints", "comfy_url"), str),
        ("PARTSMITH_VIEWER_HOST", ("endpoints", "viewer_host"), str),
        ("PARTSMITH_VIEWER_PORT", ("endpoints", "viewer_port"), int),
        ("PARTSMITH_CODER_MODEL", ("models", "coder_model"), str),
        ("PARTSMITH_TRIAGE_MODEL", ("models", "triage_model"), str),
        ("PARTSMITH_VISION_MODEL", ("models", "vision_model"), str),
        ("PARTSMITH_PROFILE", ("printer", "default_profile"), str),
        ("PARTSMITH_SANDBOX_TIMEOUT_S", ("retries", "sandbox_timeout_s"), int),
    ]
    result = dict(raw)
    for env_key, (section, field), caster in env_map:
        val = os.environ.get(env_key)
        if val is None or val == "":
            continue
        sec_dict = dict(result.get(section, {}))
        sec_dict[field] = caster(val)
        result[section] = sec_dict
    return result


def load_config(
    config_path: str | Path | None = None,
    *,
    repo_root: Path | None = None,
) -> PartsmithConfig:
    """Load PartsmithConfig using layered TOML files and environment overrides.

    Precedence (lowest to highest):
    1. Built-in Pydantic defaults
    2. Repo ``configs/default.toml``
    3. User ``~/.config/partsmith/config.toml``
    4. Explicit ``config_path`` (if provided)
    5. ``PARTSMITH_*`` environment variables
    """
    root = repo_root or _default_repo_root()
    merged: dict[str, Any] = {}

    repo_default = root / "configs" / "default.toml"
    if repo_default.is_file():
        merged = _deep_merge(merged, _read_toml(repo_default))

    user_cfg = user_config_dir() / "config.toml"
    if user_cfg.is_file():
        merged = _deep_merge(merged, _read_toml(user_cfg))

    if config_path is not None:
        explicit = Path(config_path).expanduser()
        if not explicit.is_file():
            raise FileNotFoundError(f"Config file not found: {explicit}")
        merged = _deep_merge(merged, _read_toml(explicit))

    merged = _apply_env_overrides(merged)
    return PartsmithConfig.model_validate(merged)


def load_printer_profile(
    name_or_path: str | Path | None = None,
    *,
    config: PartsmithConfig | None = None,
    repo_root: Path | None = None,
) -> PrinterProfile:
    """Load a PrinterProfile from an explicit path, user config dir, or repo profiles."""
    target = (
        str(name_or_path)
        if name_or_path
        else (config.printer.default_profile if config else "fdm_04mm")
    )
    expanded = Path(target).expanduser()
    if expanded.is_file():
        return PrinterProfile.model_validate(_read_toml(expanded))

    filename = target if target.endswith(".toml") else f"{target}.toml"
    root = repo_root or _default_repo_root()
    candidates = [
        user_config_dir() / "profiles" / filename,
        root / "configs" / "profiles" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return PrinterProfile.model_validate(_read_toml(candidate))

    raise FileNotFoundError(
        f"Printer profile {target!r} not found. "
        f"Checked explicit path and {[str(c) for c in candidates]}"
    )
