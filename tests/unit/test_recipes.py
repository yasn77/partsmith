"""Unit tests for partsmith.recipes catalog, retriever, execution, and Gate 1 lint."""

from __future__ import annotations

from pathlib import Path

import pytest
import trimesh

from partsmith.cadkit.sandbox import execute_model_script, extract_params, validate_script_ast
from partsmith.config import load_printer_profile
from partsmith.linter import lint_assembly_meshes
from partsmith.recipes import Recipe, RecipeRetriever

_EXPECTED_RECIPE_NAMES = {
    "cable_clip_clamp",
    "enclosure_open_box",
    "flange_adapter_revolve",
    "grid_tray_organizer",
    "hybrid_plinth_base",
    "l_bracket_gusset",
    "snap_fit_lid",
    "wall_mount_teardrop",
}


def test_retriever_loads_all_recipes_and_tags() -> None:
    retriever = RecipeRetriever()
    recipes = retriever.list_recipes()

    assert len(recipes) == 8
    assert all(isinstance(r, Recipe) for r in recipes)
    assert {r.name for r in recipes} == _EXPECTED_RECIPE_NAMES
    assert [r.name for r in recipes] == sorted(r.name for r in recipes)

    for recipe in recipes:
        assert recipe.title
        assert recipe.tags
        assert recipe.description
        assert Path(recipe.path).is_file()
        assert "PARAMS" in recipe.code

    tags = retriever.all_tags()
    assert tags == sorted(set(tags))
    assert "bracket" in tags
    assert "enclosure" in tags
    assert "revolve" in tags


def test_retriever_ranking_and_tag_boost() -> None:
    retriever = RecipeRetriever()

    assert retriever.retrieve("L bracket mount", top_k=2)[0].name == "l_bracket_gusset"
    assert retriever.retrieve("electronics enclosure box", top_k=2)[0].name == "enclosure_open_box"
    assert retriever.retrieve("hose pipe adapter", top_k=2)[0].name == "flange_adapter_revolve"

    # Exact tag match (+3.0) should outrank description/token-only overlap
    lid_ranked = retriever.retrieve("box", tags=["lid"], top_k=2)
    assert len(lid_ranked) == 2
    assert lid_ranked[0].name == "snap_fit_lid"

    # Tie-break alphabetically by recipe name and respect top_k bounds
    tied = retriever.retrieve("zzzz_unmatched_query_token", top_k=8)
    assert [r.name for r in tied] == sorted(_EXPECTED_RECIPE_NAMES)
    assert retriever.retrieve("bracket", top_k=0) == []


@pytest.mark.parametrize(
    "recipe",
    RecipeRetriever().list_recipes(),
    ids=lambda r: r.name,
)
def test_recipe_executes_and_passes_gate1(recipe: Recipe, tmp_path: Path) -> None:
    ast_res = validate_script_ast(recipe.code, require_params=True)
    assert ast_res.valid, f"{recipe.name} AST invalid: {ast_res.errors}"
    assert ast_res.has_params

    params = extract_params(recipe.code)
    assert isinstance(params, dict) and params

    model_path = tmp_path / f"{recipe.name}.py"
    model_path.write_text(recipe.code, encoding="utf-8")

    exec_res = execute_model_script(
        model_path=model_path,
        out_dir=tmp_path / "out",
        stem=recipe.name,
        timeout_s=30,
        push_viewer=False,
        require_params=True,
    )
    assert exec_res.ok, f"{recipe.name} execution failed: {exec_res.error}\n{exec_res.traceback}"
    assert exec_res.parts

    part_meshes: dict[str, trimesh.Trimesh] = {}
    for part in exec_res.parts:
        stl_path = Path(part["stl_path"])
        assert stl_path.is_file(), f"Missing part STL for {part['name']}: {stl_path}"
        loaded = trimesh.load(str(stl_path), force="mesh")
        assert isinstance(loaded, trimesh.Trimesh)
        part_meshes[part["name"]] = loaded

    profile = load_printer_profile("fdm_04mm")
    report = lint_assembly_meshes(part_meshes, profile)
    assert report.passed, (
        f"{recipe.name} failed Gate 1: {[issue.model_dump() for issue in report.issues]}"
    )
