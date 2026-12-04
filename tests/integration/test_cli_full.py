"""End-to-end integration tests for new, edit, check --vision, models, and templates."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import trimesh
from PIL import Image
from typer.testing import CliRunner

import partsmith.llm.client as llm_client_mod
from partsmith.cli import app
from partsmith.pipeline.telemetry import read_run_records

runner = CliRunner()

_PARAMETRIC_THIN = """from cadkit import assemble, box, chamfer_base, shell

PARAMS = {
    "width": 30.0,
    "depth": 30.0,
    "height": 18.0,
    "thickness": 0.6,
}


def build(p):
    cup = shell(
        box("base_plate", p["width"], p["depth"], p["height"]),
        open_faces="+Z",
        thickness=p["thickness"],
    )
    cup = chamfer_base(cup, r=0.2)
    return assemble(cup, name="cup_assembly")
"""

_PARAMETRIC_WIDE = """from cadkit import assemble, box, chamfer_base, shell

PARAMS = {
    "width": 60.0,
    "depth": 30.0,
    "height": 18.0,
    "thickness": 2.4,
}


def build(p):
    cup = shell(
        box("base_plate", p["width"], p["depth"], p["height"]),
        open_faces="+Z",
        thickness=p["thickness"],
    )
    cup = chamfer_base(cup, r=0.4)
    return assemble(cup, name="cup_assembly")
"""


def _sample_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


def _sample_stl_bytes() -> bytes:
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
    return trimesh.exchange.stl.export_stl(sphere)


def _patch_httpx_clients(
    monkeypatch: pytest.MonkeyPatch,
    llm_handler: Any,
    comfy_handler: Any | None = None,
) -> None:
    orig_client = httpx.Client

    def dispatch(request: httpx.Request) -> httpx.Response:
        if request.url.host == "mock-comfy" and comfy_handler is not None:
            return comfy_handler(request)
        return llm_handler(request)

    def client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(dispatch)
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(llm_client_mod.httpx, "Client", client_factory)


def _chat_completion_json(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}]},
    )


def test_full_new_and_fast_edit_parametric_with_gate1_and_gate2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    telemetry_log = tmp_path / "telemetry" / "runs.jsonl"
    cfg_path = tmp_path / "partsmith.toml"
    cfg_path.write_text(
        f'[endpoints]\nllm_base_url = "http://mock-llm:11434/v1"\n'
        f'comfy_url = "http://mock-comfy:8188"\n'
        f'[models]\ncoder_model = "qwen3-8b"\n'
        f'triage_model = "qwen3-8b"\nvision_model = "qwen3-vl-8b"\n'
        f'[telemetry]\nlog_path = "{telemetry_log}"\n',
        encoding="utf-8",
    )

    state = {"coder_calls": 0, "vision_calls": 0, "triage_calls": 0}

    def llm_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3-8b"}]})

        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        user_content = msgs[1]["content"]
        schema_name = body.get("response_format", {}).get("json_schema", {}).get("name") or ""

        # Vision Critic call (multimodal list content)
        if isinstance(user_content, list) or schema_name == "VisionVerdict":
            assert any(
                part.get("type") == "image_url"
                and str(part["image_url"]["url"]).startswith("data:image/png;base64,")
                for part in user_content
            )
            state["vision_calls"] += 1
            if state["vision_calls"] == 1:
                verdict = {
                    "matches_spec": False,
                    "action": "fix_cad",
                    "summary": "Base plate should be 60mm wide.",
                    "issues": [
                        {
                            "part": "base_plate",
                            "problem": "Width is 30mm instead of 60mm.",
                            "directive": "Increase width to 60.0 mm.",
                        }
                    ],
                }
            else:
                verdict = {
                    "matches_spec": True,
                    "action": "pass",
                    "summary": "Matches 60mm tray specification.",
                    "issues": [],
                }
            return _chat_completion_json(json.dumps(verdict))

        # System-1 calls
        if schema_name == "RouteDecision":
            return _chat_completion_json(
                json.dumps(
                    {
                        "pipeline": "parametric",
                        "comfy_template": None,
                        "recipe_tags": ["enclosure", "shell"],
                        "complexity": "low",
                        "rationale": "Functional shelled tray",
                    }
                )
            )

        if schema_name == "TriageDiagnosis":
            state["triage_calls"] += 1
            return _chat_completion_json(
                json.dumps(
                    {
                        "root_cause": "thin_wall",
                        "action": "patch_param",
                        "target_part": "base_plate",
                        "param_updates": {"thickness": 2.4},
                        "directive": "Increase wall thickness to 2.4mm.",
                    }
                )
            )

        if schema_name == "EditStrategy":
            return _chat_completion_json(
                json.dumps(
                    {
                        "mode": "param_patch",
                        "param_updates": {"width": 80.0},
                        "directive": "",
                        "rationale": "Pure dimension change on PARAMS['width']",
                    }
                )
            )

        # Coder calls (initial generation + Gate 2 fix)
        state["coder_calls"] += 1
        if state["coder_calls"] == 1:
            return _chat_completion_json(f"```python\n{_PARAMETRIC_THIN}\n```")
        return _chat_completion_json(f"```python\n{_PARAMETRIC_WIDE}\n```")

    _patch_httpx_clients(monkeypatch, llm_handler)

    part_dir = tmp_path / "open_tray"
    res_new = runner.invoke(
        app,
        [
            "new",
            str(part_dir),
            "--spec",
            "60x30x18mm open tray",
            "--no-viewer",
            "--config",
            str(cfg_path),
        ],
    )
    assert res_new.exit_code == 0, res_new.output
    new_json = json.loads(res_new.stdout)

    assert new_json["status"] == "ok"
    assert new_json["attempts"]["gate1"] == 3  # thin fail -> triage AST patch -> Gate 2 wide fix
    assert new_json["attempts"]["gate2"] == 2
    assert new_json["lint"]["passed"] is True
    assert new_json["vision"]["status"] == "evaluated"
    assert new_json["vision"]["action"] == "pass"
    assert new_json["params"]["width"] == 60.0
    assert state["triage_calls"] == 1
    assert state["coder_calls"] == 2
    assert (part_dir / "history" / "iter_01.py").is_file()
    assert (part_dir / "history" / "iter_03.py").is_file()
    assert Path(new_json["exports"]["3mf"]).is_file()
    assert Path(new_json["exports"]["preview_png"]).is_file()

    # Now test fast-path AST PARAMS edit (should NOT invoke coder LLM at all)
    coder_calls_before_edit = state["coder_calls"]
    res_edit = runner.invoke(
        app,
        [
            "edit",
            str(part_dir),
            "--instruction",
            "Increase width to 80mm",
            "--no-viewer",
            "--config",
            str(cfg_path),
        ],
    )
    assert res_edit.exit_code == 0, res_edit.output
    edit_json = json.loads(res_edit.stdout)
    assert state["coder_calls"] == coder_calls_before_edit
    assert edit_json["params"]["width"] == 80.0
    assert edit_json["parts"][0]["size_mm"][0] == pytest.approx(80.0, abs=0.2)

    records = read_run_records(telemetry_log)
    assert len(records) == 2
    assert [r.command for r in records] == ["new", "edit"]
    assert all(r.gate1_passed and r.gate2_status == "passed" for r in records)


def test_full_hybrid_comfy_pipeline_and_vram_freeing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    telemetry_log = tmp_path / "runs.jsonl"
    cfg_path = tmp_path / "partsmith.toml"
    cfg_path.write_text(
        f'[endpoints]\nllm_base_url = "http://mock-llm:11434/v1"\n'
        f'comfy_url = "http://mock-comfy:8188"\n'
        f'[models]\ncoder_model = "qwen3-8b"\n'
        f'triage_model = "qwen3-8b"\nvision_model = ""\n'
        f'[telemetry]\nlog_path = "{telemetry_log}"\n',
        encoding="utf-8",
    )

    png_bytes = _sample_png_bytes()
    stl_bytes = _sample_stl_bytes()
    comfy_calls = {"free": 0, "prompts": 0, "uploads": 0}

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_txt = str(body["messages"][1]["content"])
        schema_name = body.get("response_format", {}).get("json_schema", {}).get("name") or ""

        if schema_name == "RouteDecision":
            return _chat_completion_json(
                json.dumps(
                    {
                        "pipeline": "hybrid",
                        "comfy_template": "stage2_hunyuan3d_v2_1",
                        "recipe_tags": ["hybrid", "plinth"],
                        "complexity": "medium",
                        "rationale": "Organic top + parametric plinth",
                    }
                )
            )
        if schema_name == "ComfySelection":
            return _chat_completion_json(
                json.dumps(
                    {
                        "template": "stage2_hunyuan3d_v2_1",
                        "concept_prompt": "sculpted orb on white background",
                        "use_multiview": False,
                        "checkpoint": None,
                        "seed": 7,
                        "target_faces": 20000,
                    }
                )
            )

        # Extract the exact organic_mesh_path provided to coder prompt
        marker = "Organic mesh asset path: "
        mesh_path_line = next(
            (line for line in user_txt.splitlines() if line.startswith(marker)),
            "",
        )
        mesh_path = (
            mesh_path_line.removeprefix(marker).strip().strip("'\"")
            if mesh_path_line
            else str(tmp_path / "hybrid_orb" / "out" / "comfy_stage2_hunyuan3d_v2_1.stl")
        )

        hybrid_script = (
            "from cadkit import add, assemble, cylinder, import_mesh, place\n\n"
            'PARAMS = {"base_r": 14.0, "base_h": 12.0, "top_h": 20.0}\n\n'
            "def build(p):\n"
            '    plinth = cylinder("plinth", r=p["base_r"], h=p["base_h"])\n'
            "    orb = place(\n"
            f'        import_mesh("orb", {mesh_path!r}, '
            'target_height_mm=p["top_h"], ground=True),\n'
            '        z=p["base_h"] - p["top_h"] * 0.5,\n'
            "    )\n"
            '    statue = add(plinth, orb, name="hybrid_statue")\n'
            '    return assemble(statue, name="hybrid_assembly")\n'
        )
        return _chat_completion_json(f"```python\n{hybrid_script}\n```")

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/prompt":
            comfy_calls["prompts"] += 1
            pid = f"pid-{comfy_calls['prompts']}"
            return httpx.Response(200, json={"prompt_id": pid, "number": comfy_calls["prompts"]})
        if request.method == "GET" and path.startswith("/history/"):
            pid = path.split("/")[-1]
            if pid == "pid-1":
                outputs = {
                    "7": {
                        "images": [{"filename": "concept.png", "subfolder": "", "type": "output"}]
                    }
                }
            else:
                outputs = {
                    "14": {"3d": [{"filename": "sculpt.stl", "subfolder": "", "type": "output"}]}
                }
            return httpx.Response(200, json={pid: {"outputs": outputs}})
        if request.method == "GET" and path == "/view":
            fname = request.url.params.get("filename", "")
            data = png_bytes if fname.endswith(".png") else stl_bytes
            return httpx.Response(200, content=data)
        if request.method == "POST" and path == "/upload/image":
            comfy_calls["uploads"] += 1
            return httpx.Response(
                200, json={"name": "uploaded.png", "subfolder": "", "type": "input"}
            )
        if request.method == "POST" and path == "/free":
            comfy_calls["free"] += 1
            return httpx.Response(200)
        return httpx.Response(404)

    _patch_httpx_clients(monkeypatch, llm_handler, comfy_handler)

    part_dir = tmp_path / "hybrid_orb"
    res = runner.invoke(
        app,
        [
            "new",
            str(part_dir),
            "--spec",
            "Sculpted orb on a 28mm diameter cylindrical plinth base",
            "--no-viewer",
            "--config",
            str(cfg_path),
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["status"] == "ok"
    assert payload["pipeline"] == "hybrid"
    assert payload["lint"]["passed"] is True
    assert payload["vision"]["status"] == "skipped"
    assert payload["comfy"]["vram_freed_count"] == 2
    assert comfy_calls["prompts"] == 2
    assert comfy_calls["uploads"] == 1
    assert comfy_calls["free"] == 2


def test_models_templates_and_check_vision_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cfg_path = tmp_path / "partsmith.toml"
    cfg_path.write_text(
        '[endpoints]\nllm_base_url = "http://mock-llm:11434/v1"\n'
        'comfy_url = "http://mock-comfy:8188"\n',
        encoding="utf-8",
    )

    def llm_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3-8b"}, {"id": "qwen3-vl-8b"}]})
        return _chat_completion_json(
            json.dumps(
                {
                    "matches_spec": True,
                    "action": "pass",
                    "summary": "Looks solid",
                    "issues": [],
                }
            )
        )

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {}})
        if request.url.path.startswith("/object_info/"):
            cls = request.url.path.split("/")[-1]
            field = (
                "ckpt_name"
                if cls == "CheckpointLoaderSimple"
                else ("model_name" if cls == "Trellis2ModelLoader" else "ckpt_name")
            )
            return httpx.Response(
                200,
                json={cls: {"input": {"required": {field: [["demo_model.safetensors"]]}}}},
            )
        return httpx.Response(404)

    _patch_httpx_clients(monkeypatch, llm_handler, comfy_handler)

    # 1. partsmith templates
    res_tpl = runner.invoke(app, ["templates"])
    assert res_tpl.exit_code == 0
    tpl_json = json.loads(res_tpl.stdout)
    assert len(tpl_json["comfy_templates"]) == 4
    assert len(tpl_json["cadkit_recipes"]) == 8

    # 2. partsmith models
    res_models = runner.invoke(app, ["models", "--config", str(cfg_path)])
    assert res_models.exit_code == 0
    models_json = json.loads(res_models.stdout)
    assert models_json["llm"]["reachable"] is True
    assert models_json["llm"]["models"] == ["qwen3-8b", "qwen3-vl-8b"]
    assert models_json["comfy"]["reachable"] is True
    assert "CheckpointLoaderSimple.ckpt_name" in models_json["comfy"]["checkpoints"]

    # 3. partsmith check --vision (unset skips cleanly, override evaluates Gate 2)
    part_dir = tmp_path / "box_check"
    part_dir.mkdir(parents=True)
    (part_dir / "model.py").write_text(_PARAMETRIC_WIDE, encoding="utf-8")
    assert runner.invoke(app, ["build", str(part_dir), "--no-viewer"]).exit_code == 0

    res_skip = runner.invoke(app, ["check", str(part_dir), "--vision", "--config", str(cfg_path)])
    assert res_skip.exit_code == 0
    assert json.loads(res_skip.stdout)["vision"]["status"] == "skipped"

    res_eval = runner.invoke(
        app,
        [
            "check",
            str(part_dir),
            "--vision",
            "--vision-llm",
            "qwen3-vl-8b",
            "--config",
            str(cfg_path),
        ],
    )
    assert res_eval.exit_code == 0
    assert json.loads(res_eval.stdout)["vision"]["status"] == "evaluated"
    assert json.loads(res_eval.stdout)["vision"]["action"] == "pass"
