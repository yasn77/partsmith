"""Unit tests for configuration and printer profile loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from partsmith.config import load_config, load_printer_profile


def test_load_default_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cfg = load_config()
    assert cfg.endpoints.llm_base_url == "http://127.0.0.1:11434/v1"
    assert cfg.endpoints.llm_api_key == ""
    assert cfg.endpoints.llm_api_key_env == ""
    assert cfg.endpoints.decision_base_url == "https://openrouter.ai/api/alpha/decisions"
    assert cfg.endpoints.decision_api_key == ""
    assert cfg.endpoints.decision_api_key_env == ""
    assert cfg.endpoints.comfy_url == "http://127.0.0.1:8188"
    assert cfg.endpoints.comfy_api_key == ""
    assert cfg.endpoints.comfy_api_key_env == ""
    assert cfg.endpoints.comfy_auth_type == "bearer"
    assert cfg.endpoints.comfy_org_api_key == ""
    assert cfg.endpoints.viewer_host == "127.0.0.1"
    assert cfg.endpoints.viewer_port == 3939
    assert cfg.models.coder_model == ""
    assert cfg.models.decision_model == ""
    assert cfg.models.triage_model == ""
    assert cfg.models.vision_model == ""
    assert cfg.retries.max_gate1_retries == 3
    assert cfg.retries.max_gate2_retries == 2
    assert cfg.retries.sandbox_timeout_s == 30
    assert cfg.retries.llm_timeout_s == 300
    assert cfg.printer.default_profile == "fdm_04mm"


def test_secret_env_indirection_and_role_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    custom_cfg = tmp_path / "keys.toml"
    custom_cfg.write_text(
        "[endpoints]\n"
        'llm_base_url = "https://api.openai.com/v1"\n'
        'llm_api_key_env = "TEST_OPENAI_KEY"\n'
        'vision_base_url = "https://vision.example.com/v1"\n'
        'vision_api_key = "env:TEST_VISION_KEY"\n'
        'triage_base_url = "https://other.local/v1"\n'
        'comfy_url = "https://comfy.example.com"\n'
        'comfy_api_key_env = "TEST_COMFY_KEY"\n'
        'comfy_auth_type = "x-api-key"\n'
        'comfy_org_api_key_env = "TEST_COMFY_ORG_KEY"\n',
        encoding="utf-8",
    )

    # Unset env vars do not crash load_config(), only lazy key resolution
    monkeypatch.delenv("TEST_OPENAI_KEY", raising=False)
    monkeypatch.delenv("TEST_VISION_KEY", raising=False)
    monkeypatch.delenv("TEST_COMFY_KEY", raising=False)
    monkeypatch.delenv("TEST_COMFY_ORG_KEY", raising=False)
    cfg = load_config(custom_cfg)
    assert cfg.endpoints.comfy_auth_type == "x-api-key"

    with pytest.raises(ValueError, match="TEST_OPENAI_KEY"):
        cfg.endpoints.effective_llm_api_key()
    with pytest.raises(ValueError, match="TEST_VISION_KEY"):
        cfg.endpoints.effective_vision_api_key()
    with pytest.raises(ValueError, match="TEST_COMFY_KEY"):
        cfg.endpoints.effective_comfy_api_key()
    with pytest.raises(ValueError, match="TEST_COMFY_ORG_KEY"):
        cfg.endpoints.effective_comfy_org_api_key()

    # triage_base_url differs from llm_base_url and has no key -> must not leak llm_api_key
    assert cfg.endpoints.effective_triage_api_key() == ""

    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-openai-123")
    monkeypatch.setenv("TEST_VISION_KEY", "sk-vision-456")
    monkeypatch.setenv("TEST_COMFY_KEY", "cf-key-789")
    monkeypatch.setenv("TEST_COMFY_ORG_KEY", "cf-org-999")
    assert cfg.endpoints.effective_llm_api_key() == "sk-openai-123"
    assert cfg.endpoints.effective_vision_api_key() == "sk-vision-456"
    assert cfg.endpoints.effective_triage_api_key() == ""
    assert cfg.endpoints.effective_comfy_api_key() == "cf-key-789"
    assert cfg.endpoints.effective_comfy_org_api_key() == "cf-org-999"

    # Same-URL role inherits llm key when role key is unset
    same_url_cfg = tmp_path / "same_url.toml"
    same_url_cfg.write_text(
        '[endpoints]\n'
        'llm_base_url = "https://api.openai.com/v1"\n'
        'llm_api_key_env = "TEST_OPENAI_KEY"\n',
        encoding="utf-8",
    )
    same_cfg = load_config(same_url_cfg)
    assert same_cfg.endpoints.effective_triage_api_key() == "sk-openai-123"
    assert same_cfg.endpoints.effective_vision_api_key() == "sk-openai-123"

    # Direct PARTSMITH_*_API_KEY overrides TOML *_api_key_env even if env ref is unset
    monkeypatch.delenv("TEST_OPENAI_KEY", raising=False)
    monkeypatch.delenv("TEST_COMFY_KEY", raising=False)
    monkeypatch.setenv("PARTSMITH_LLM_API_KEY", "sk-direct-override")
    monkeypatch.setenv("PARTSMITH_COMFY_API_KEY", "cf-direct-override")
    monkeypatch.setenv("PARTSMITH_COMFY_AUTH_TYPE", "BASIC")
    overridden = load_config(custom_cfg)
    assert overridden.endpoints.effective_llm_api_key() == "sk-direct-override"
    assert overridden.endpoints.effective_comfy_api_key() == "cf-direct-override"
    assert overridden.endpoints.comfy_auth_type == "basic"


def test_config_explicit_and_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    custom_cfg = tmp_path / "custom.toml"
    custom_cfg.write_text(
        '[endpoints]\nllm_base_url = "http://192.168.1.50:11434/v1"\n'
        '[models]\ncoder_model = "qwen3-8b"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PARTSMITH_VISION_MODEL", "qwen3-vl-8b")
    monkeypatch.setenv("PARTSMITH_COMFY_URL", "http://192.168.1.50:8188")

    cfg = load_config(custom_cfg)
    assert cfg.endpoints.llm_base_url == "http://192.168.1.50:11434/v1"
    assert cfg.endpoints.comfy_url == "http://192.168.1.50:8188"
    assert cfg.models.coder_model == "qwen3-8b"
    assert cfg.models.vision_model == "qwen3-vl-8b"


def test_load_default_printer_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    profile = load_printer_profile("fdm_04mm")
    assert profile.name == "fdm_04mm"
    assert profile.nozzle_mm == 0.4
    assert profile.layer_height_mm == 0.2
    assert profile.max_overhang_deg == 45.0
    assert profile.min_wall_mm == 1.2
    assert profile.clearance_mm == 0.25
    assert profile.bed_x_mm == 256.0
    assert profile.bed_y_mm == 256.0
    assert profile.bed_z_mm == 256.0


def test_load_missing_printer_profile_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    with pytest.raises(FileNotFoundError):
        load_printer_profile("nonexistent_printer_profile")


def test_decision_config_keys_and_env_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_DECISION_KEY", raising=False)

    # Default OpenRouter URL reads OPENROUTER_API_KEY automatically without raising when unset
    default_cfg = load_config()
    assert default_cfg.endpoints.decision_requires_auth() is True
    assert default_cfg.endpoints.effective_decision_api_key() == ""

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-auto-secret")
    assert default_cfg.endpoints.effective_decision_api_key() == "or-auto-secret"

    # Explicit decision_api_key_env and direct PARTSMITH_DECISION_* overrides
    dec_cfg_path = tmp_path / "decision.toml"
    dec_cfg_path.write_text(
        "[endpoints]\n"
        'decision_base_url = "https://openrouter.ai/api/alpha/decisions"\n'
        'decision_api_key_env = "CUSTOM_DECISION_KEY"\n'
        "[models]\n"
        'decision_model = "cloudflare/clef"\n',
        encoding="utf-8",
    )
    loaded = load_config(dec_cfg_path)
    assert loaded.models.decision_model == "cloudflare/clef"
    with pytest.raises(ValueError, match="CUSTOM_DECISION_KEY"):
        loaded.endpoints.effective_decision_api_key()

    monkeypatch.setenv("CUSTOM_DECISION_KEY", "or-custom-key")
    assert loaded.endpoints.effective_decision_api_key() == "or-custom-key"

    monkeypatch.delenv("CUSTOM_DECISION_KEY", raising=False)
    monkeypatch.setenv("PARTSMITH_DECISION_API_KEY", "or-direct-override")
    monkeypatch.setenv("PARTSMITH_DECISION_MODEL", "typesafe/jev-1.14")
    monkeypatch.setenv("PARTSMITH_DECISION_BASE_URL", "http://localhost:8090/decisions")
    overridden = load_config(dec_cfg_path)
    assert overridden.endpoints.effective_decision_api_key() == "or-direct-override"
    assert overridden.models.decision_model == "typesafe/jev-1.14"
    assert overridden.endpoints.decision_base_url == "http://localhost:8090/decisions"
    assert overridden.endpoints.decision_requires_auth() is False
