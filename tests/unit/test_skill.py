"""Validation tests for the portable skills/partsmith/SKILL.md package."""

from __future__ import annotations

import re
from pathlib import Path

from partsmith.comfy import ComfyTemplateRegistry

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SKILL_DIR = _REPO_ROOT / "skills" / "partsmith"
_SKILL_MD = _SKILL_DIR / "SKILL.md"
_ALLOWED_FRONTMATTER_KEYS = frozenset(
    {"name", "description", "license", "allowed-tools", "metadata", "compatibility"}
)


def _parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    assert lines and lines[0].strip() == "---", "SKILL.md must begin with YAML frontmatter '---'."
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    assert end_idx is not None, "SKILL.md frontmatter closing '---' not found."

    fm_lines = lines[1:end_idx]
    parsed: dict[str, str] = {}
    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        assert ":" in line and not line.startswith(" "), f"Malformed frontmatter line: {line!r}"
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val in {">-", ">", "|-", "|"}:
            i += 1
            block: list[str] = []
            while i < len(fm_lines) and (fm_lines[i].startswith(" ") or not fm_lines[i].strip()):
                block.append(fm_lines[i].strip())
                i += 1
            joiner = " " if val.startswith(">") else "\n"
            parsed[key] = joiner.join(part for part in block if part).strip()
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        parsed[key] = val
        i += 1
    return parsed


def test_skill_frontmatter_meets_skill_creator_rules() -> None:
    assert _SKILL_MD.is_file(), f"Missing {_SKILL_MD}"
    content = _SKILL_MD.read_text(encoding="utf-8")
    lines = content.splitlines()
    assert len(lines) <= 500, f"SKILL.md has {len(lines)} lines (max 500)."

    fm = _parse_frontmatter(content)
    unexpected_keys = set(fm.keys()) - _ALLOWED_FRONTMATTER_KEYS
    assert not unexpected_keys, f"Disallowed frontmatter keys: {sorted(unexpected_keys)}"

    name = fm.get("name", "").strip()
    assert name, "Frontmatter 'name' must be non-empty."
    assert len(name) <= 64
    assert re.fullmatch(r"[a-z0-9-]+", name), f"Invalid skill name: {name!r}"
    assert not name.startswith("-") and not name.endswith("-") and "--" not in name
    assert name == _SKILL_DIR.name, f"Skill name {name!r} must match directory {_SKILL_DIR.name!r}."

    description = fm.get("description", "").strip()
    assert description, "Frontmatter 'description' must be non-empty."
    assert len(description) <= 1024, f"Description too long: {len(description)} chars."
    assert "<" not in description and ">" not in description

    if "compatibility" in fm and fm["compatibility"]:
        assert len(fm["compatibility"]) <= 500


def test_skill_documentation_matches_cli_and_templates() -> None:
    content = _SKILL_MD.read_text(encoding="utf-8")

    for subcommand in ("new", "edit", "build", "check", "inspect", "models", "templates"):
        assert f"| `{subcommand}` |" in content, f"Missing CLI docs for {subcommand!r}."

    registry = ComfyTemplateRegistry()
    for tpl in registry.list_templates(stage="image_to_3d"):
        assert tpl.name in content, f"Stage-2 ComfyUI template {tpl.name!r} missing from SKILL.md."

    for stale_name in ("hunyuan3d_multiview", "pixal3d_single"):
        assert stale_name not in content, f"Stale ComfyUI template name {stale_name!r} found."
