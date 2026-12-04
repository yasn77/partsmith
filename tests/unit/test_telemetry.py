"""Unit tests for JSONL run telemetry and portable SKILL.md specification."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from partsmith.pipeline.telemetry import RunRecord, append_run_record, read_run_records

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_record(
    run_id: str,
    *,
    command: str = "new",
    pipeline: str = "parametric",
    gate2_status: str = "skipped",
    status: str = "ok",
    final_code: str | None = None,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        timestamp="2026-12-04T22:00:00Z",
        command=command,
        project_dir=f"/tmp/parts/{run_id}",
        spec_or_instruction="L-bracket 50x35mm with M3 holes",
        pipeline=pipeline,
        profile="fdm_04mm",
        models={"coder": "qwen3-8b", "triage": "qwen3-4b"},
        gate1_attempts=1,
        gate2_attempts=0 if gate2_status == "skipped" else 1,
        gate1_passed=status == "ok",
        gate2_status=gate2_status,
        duration_s=4.25,
        status=status,
        params={"width": 50.0, "depth": 35.0},
        final_code=final_code,
        lint_summary={"passed": status == "ok", "error_count": 0},
        vision_summary={"status": gate2_status},
    )


def _parse_yaml_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    assert lines and lines[0].strip() == "---", "SKILL.md must start with YAML frontmatter '---'"
    closing_idx = next(
        (idx for idx, line in enumerate(lines[1:], start=1) if line.strip() == "---"),
        None,
    )
    assert closing_idx is not None, "SKILL.md frontmatter is missing closing '---'"

    parsed: dict[str, str] = {}
    for raw_line in lines[1:closing_idx]:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert ":" in stripped, f"Malformed frontmatter line: {raw_line!r}"
        key, val = stripped.split(":", 1)
        cleaned = val.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
            cleaned = cleaned[1:-1]
        parsed[key.strip()] = cleaned
    return parsed


def test_run_record_defaults() -> None:
    record = RunRecord(
        run_id="run-defaults",
        timestamp="2026-12-04T22:00:00Z",
        command="build",
        project_dir="/tmp/parts/demo",
        spec_or_instruction="build model.py",
        pipeline="parametric",
        profile="fdm_04mm",
        status="ok",
    )
    assert record.models == {}
    assert record.gate1_attempts == 0
    assert record.gate2_attempts == 0
    assert record.gate1_passed is False
    assert record.gate2_status == "skipped"
    assert record.duration_s == 0.0
    assert record.params == {}
    assert record.final_code is None
    assert record.lint_summary == {}
    assert record.vision_summary == {}


def test_append_and_read_roundtrip_multiple_records(tmp_path: Path) -> None:
    log_path = tmp_path / "nested" / "telemetry" / "runs.jsonl"
    rec1 = _make_record(
        "run-1",
        command="new",
        pipeline="parametric",
        gate2_status="passed",
        final_code='PARAMS = {"w": 50.0}\n\ndef build(p):\n    return p\n',
    )
    rec2 = _make_record(
        "run-2",
        command="edit",
        pipeline="hybrid",
        gate2_status="failed",
        status="vision_failed",
    )
    rec3 = _make_record(
        "run-3",
        command="build",
        pipeline="organic_comfy",
        gate2_status="escalated",
        status="lint_failed",
    )

    out1 = append_run_record(log_path, rec1)
    out2 = append_run_record(log_path, rec2)
    out3 = append_run_record(log_path, rec3)

    expected_path = log_path.resolve()
    assert out1 == expected_path
    assert out2 == expected_path
    assert out3 == expected_path
    assert expected_path.is_file()

    raw_text = expected_path.read_text(encoding="utf-8")
    assert raw_text.endswith("\n")
    raw_lines = raw_text.splitlines()
    assert len(raw_lines) == 3
    for line in raw_lines:
        parsed_line = json.loads(line)
        assert isinstance(parsed_line, dict)

    loaded = read_run_records(log_path)
    assert loaded == [rec1, rec2, rec3]


def test_append_and_read_expands_user_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    tilde_path = Path("~/.local/share/partsmith/runs.jsonl")
    rec = _make_record("run-home")

    resolved = append_run_record(tilde_path, rec)
    assert resolved == (tmp_path / ".local" / "share" / "partsmith" / "runs.jsonl").resolve()
    assert resolved.is_file()

    loaded = read_run_records(tilde_path)
    assert loaded == [rec]


def test_read_run_records_missing_empty_and_blank_lines(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jsonl"
    assert read_run_records(missing) == []

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    assert read_run_records(empty_file) == []

    whitespace_file = tmp_path / "whitespace.jsonl"
    whitespace_file.write_text("\n   \n\t\n", encoding="utf-8")
    assert read_run_records(whitespace_file) == []

    mixed_file = tmp_path / "mixed.jsonl"
    rec1 = _make_record("run-a")
    rec2 = _make_record("run-b", command="edit")
    mixed_file.write_text(
        f"\n{rec1.model_dump_json()}\n\n  \n{rec2.model_dump_json()}\n\n",
        encoding="utf-8",
    )
    assert read_run_records(mixed_file) == [rec1, rec2]


def test_skill_md_exists_and_valid_frontmatter() -> None:
    skill_path = REPO_ROOT / "skills" / "partsmith" / "SKILL.md"
    assert skill_path.is_file(), f"Missing portable skill file at {skill_path}"

    content = skill_path.read_text(encoding="utf-8")
    frontmatter = _parse_yaml_frontmatter(content)
    assert frontmatter.get("name") == "partsmith"
    description = frontmatter.get("description", "")
    assert len(description) > 20
    assert "3d" in description.lower()


def test_skill_md_documents_all_cli_subcommands_and_contract() -> None:
    skill_path = REPO_ROOT / "skills" / "partsmith" / "SKILL.md"
    content = skill_path.read_text(encoding="utf-8")

    for subcommand in ("new", "edit", "build", "check", "inspect", "models", "templates"):
        assert re.search(rf"\bpartsmith\s+{subcommand}\b", content), (
            f"SKILL.md must document `partsmith {subcommand}`"
        )

    for required_flag in (
        "--spec",
        "--instruction",
        "--ref-image",
        "--llm",
        "--triage-llm",
        "--vision-llm",
        "--comfy",
        "--profile",
        "--no-vision",
        "--no-viewer",
    ):
        assert required_flag in content, f"SKILL.md must document {required_flag}"

    for required_concept in (
        "manifest.json",
        "preview_4view.png",
        "PARAMS",
        ".label",
        "ocp_vscode",
        "teardrop=True",
        "chamfer_base",
        "1.2 mm",
        "0.25 mm",
        "0.15 mm",
        "45°",
    ):
        assert required_concept in content, f"SKILL.md must cover {required_concept}"
