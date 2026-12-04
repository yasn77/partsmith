"""Unit tests for configuration and printer profile loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from partsmith.config import load_config, load_printer_profile


def test_load_default_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cfg = load_config()
    assert cfg.endpoints.llm_base_url == "http://127.0.0.1:11434/v1"
    assert cfg.endpoints.comfy_url == "http://127.0.0.1:8188"
    assert cfg.endpoints.viewer_host == "127.0.0.1"
    assert cfg.endpoints.viewer_port == 3939
    assert cfg.models.coder_model == ""
    assert cfg.models.triage_model == ""
    assert cfg.models.vision_model == ""
    assert cfg.retries.max_gate1_retries == 3
    assert cfg.retries.max_gate2_retries == 2
    assert cfg.retries.sandbox_timeout_s == 30
    assert cfg.printer.default_profile == "fdm_04mm"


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
