"""Configuration and printer profile loading for partsmith."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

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


def _resolve_secret(literal: str, env_var: str, field_label: str) -> str:
    """Resolve an optional API key from an explicit env var name or 'env:VAR' reference."""
    var_name = env_var.strip()
    if var_name:
        val = os.environ.get(var_name, "").strip()
        if not val:
            raise ValueError(
                f"Environment variable {var_name!r} configured in {field_label}_env "
                "is not set or is empty."
            )
        return val

    raw = literal.strip()
    if raw.startswith("env:"):
        ref_var = raw[4:].strip()
        if not ref_var:
            raise ValueError(f"Invalid env reference {raw!r} in {field_label}.")
        val = os.environ.get(ref_var, "").strip()
        if not val:
            raise ValueError(
                f"Environment variable {ref_var!r} referenced by {field_label} "
                "is not set or is empty."
            )
        return val

    return raw


class EndpointsConfig(BaseModel):
    """Network and local viewer service endpoints."""

    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = ""
    llm_api_key_env: str = ""
    triage_base_url: str = ""
    triage_api_key: str = ""
    triage_api_key_env: str = ""
    vision_base_url: str = ""
    vision_api_key: str = ""
    vision_api_key_env: str = ""
    decision_base_url: str = "https://openrouter.ai/api/alpha/decisions"
    decision_api_key: str = ""
    decision_api_key_env: str = ""
    comfy_url: str = "http://127.0.0.1:8188"
    comfy_api_key: str = ""
    comfy_api_key_env: str = ""
    comfy_auth_type: Literal["bearer", "x-api-key", "basic"] = "bearer"
    comfy_org_api_key: str = ""
    comfy_org_api_key_env: str = ""
    viewer_host: str = "127.0.0.1"
    viewer_port: int = Field(default=3939, ge=1, le=65535)

    def effective_triage_base_url(self) -> str:
        """Return triage endpoint URL, falling back to llm_base_url."""
        return self.triage_base_url or self.llm_base_url

    def effective_vision_base_url(self) -> str:
        """Return vision endpoint URL, falling back to llm_base_url."""
        return self.vision_base_url or self.llm_base_url

    def effective_llm_api_key(self) -> str:
        """Resolve primary OpenAI-compatible LLM API key (empty string if keyless)."""
        return _resolve_secret(self.llm_api_key, self.llm_api_key_env, "endpoints.llm_api_key")

    def _effective_role_api_key(
        self,
        role_url: str,
        role_key: str,
        role_key_env: str,
        field_label: str,
    ) -> str:
        """Resolve role key; inherit llm key only when pointing at the same base URL."""
        if role_key.strip() or role_key_env.strip():
            return _resolve_secret(role_key, role_key_env, field_label)
        target = role_url.strip().rstrip("/")
        primary = self.llm_base_url.strip().rstrip("/")
        if not target or target == primary:
            return self.effective_llm_api_key()
        return ""

    def effective_triage_api_key(self) -> str:
        """Resolve triage LLM API key, inheriting llm key only on the same endpoint."""
        return self._effective_role_api_key(
            self.triage_base_url,
            self.triage_api_key,
            self.triage_api_key_env,
            "endpoints.triage_api_key",
        )

    def effective_vision_api_key(self) -> str:
        """Resolve vision LLM API key, inheriting llm key only on the same endpoint."""
        return self._effective_role_api_key(
            self.vision_base_url,
            self.vision_api_key,
            self.vision_api_key_env,
            "endpoints.vision_api_key",
        )

    def effective_decision_api_key(self) -> str:
        """Resolve Decision API key, auto-reading OPENROUTER_API_KEY on OpenRouter when unset."""
        if self.decision_api_key.strip() or self.decision_api_key_env.strip():
            return _resolve_secret(
                self.decision_api_key,
                self.decision_api_key_env,
                "endpoints.decision_api_key",
            )
        if "openrouter.ai" in self.decision_base_url.lower():
            return os.environ.get("OPENROUTER_API_KEY", "").strip()
        return ""

    def decision_requires_auth(self) -> bool:
        """Return True if the configured decision endpoint requires an API key."""
        url_lower = self.decision_base_url.lower()
        return (
            "openrouter.ai" in url_lower
            or "api.typesafe.ai" in url_lower
            or bool(self.decision_api_key_env.strip())
        )

    def effective_comfy_api_key(self) -> str:
        """Resolve ComfyUI endpoint auth token/credential (empty string if keyless)."""
        return _resolve_secret(
            self.comfy_api_key, self.comfy_api_key_env, "endpoints.comfy_api_key"
        )

    def effective_comfy_org_api_key(self) -> str:
        """Resolve optional ComfyUI Partner/API node key (empty string if unset)."""
        return _resolve_secret(
            self.comfy_org_api_key,
            self.comfy_org_api_key_env,
            "endpoints.comfy_org_api_key",
        )


class ModelsConfig(BaseModel):
    """Configured model identifiers per role."""

    coder_model: str = ""
    decision_model: str = ""
    triage_model: str = ""
    vision_model: str = ""


class RetriesConfig(BaseModel):
    """Bounded loop and sandbox execution limits."""

    max_gate1_retries: int = Field(default=3, ge=0, le=10)
    max_gate2_retries: int = Field(default=2, ge=0, le=10)
    sandbox_timeout_s: int = Field(default=30, ge=1, le=600)
    llm_timeout_s: int = Field(default=300, ge=5, le=1800)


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
        ("PARTSMITH_LLM_API_KEY_ENV", ("endpoints", "llm_api_key_env"), str),
        ("PARTSMITH_LLM_API_KEY", ("endpoints", "llm_api_key"), str),
        ("PARTSMITH_TRIAGE_BASE_URL", ("endpoints", "triage_base_url"), str),
        ("PARTSMITH_TRIAGE_API_KEY_ENV", ("endpoints", "triage_api_key_env"), str),
        ("PARTSMITH_TRIAGE_API_KEY", ("endpoints", "triage_api_key"), str),
        ("PARTSMITH_VISION_BASE_URL", ("endpoints", "vision_base_url"), str),
        ("PARTSMITH_VISION_API_KEY_ENV", ("endpoints", "vision_api_key_env"), str),
        ("PARTSMITH_VISION_API_KEY", ("endpoints", "vision_api_key"), str),
        ("PARTSMITH_DECISION_BASE_URL", ("endpoints", "decision_base_url"), str),
        ("PARTSMITH_DECISION_API_KEY_ENV", ("endpoints", "decision_api_key_env"), str),
        ("PARTSMITH_DECISION_API_KEY", ("endpoints", "decision_api_key"), str),
        ("PARTSMITH_COMFY_URL", ("endpoints", "comfy_url"), str),
        (
            "PARTSMITH_COMFY_AUTH_TYPE",
            ("endpoints", "comfy_auth_type"),
            lambda v: v.strip().lower(),
        ),
        ("PARTSMITH_COMFY_API_KEY_ENV", ("endpoints", "comfy_api_key_env"), str),
        ("PARTSMITH_COMFY_API_KEY", ("endpoints", "comfy_api_key"), str),
        ("PARTSMITH_COMFY_ORG_API_KEY_ENV", ("endpoints", "comfy_org_api_key_env"), str),
        ("PARTSMITH_COMFY_ORG_API_KEY", ("endpoints", "comfy_org_api_key"), str),
        ("PARTSMITH_VIEWER_HOST", ("endpoints", "viewer_host"), str),
        ("PARTSMITH_VIEWER_PORT", ("endpoints", "viewer_port"), int),
        ("PARTSMITH_CODER_MODEL", ("models", "coder_model"), str),
        ("PARTSMITH_DECISION_MODEL", ("models", "decision_model"), str),
        ("PARTSMITH_TRIAGE_MODEL", ("models", "triage_model"), str),
        ("PARTSMITH_VISION_MODEL", ("models", "vision_model"), str),
        ("PARTSMITH_PROFILE", ("printer", "default_profile"), str),
        ("PARTSMITH_SANDBOX_TIMEOUT_S", ("retries", "sandbox_timeout_s"), int),
        ("PARTSMITH_LLM_TIMEOUT_S", ("retries", "llm_timeout_s"), int),
    ]
    direct_clears_env = {
        "PARTSMITH_LLM_API_KEY": "llm_api_key_env",
        "PARTSMITH_TRIAGE_API_KEY": "triage_api_key_env",
        "PARTSMITH_VISION_API_KEY": "vision_api_key_env",
        "PARTSMITH_DECISION_API_KEY": "decision_api_key_env",
        "PARTSMITH_COMFY_API_KEY": "comfy_api_key_env",
        "PARTSMITH_COMFY_ORG_API_KEY": "comfy_org_api_key_env",
    }
    result = dict(raw)
    for env_key, (section, field), caster in env_map:
        val = os.environ.get(env_key)
        if val is None or val == "":
            continue
        sec_dict = dict(result.get(section, {}))
        sec_dict[field] = caster(val)
        if env_key in direct_clears_env:
            sec_dict[direct_clears_env[env_key]] = ""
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
