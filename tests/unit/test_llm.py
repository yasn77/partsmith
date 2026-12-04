"""Unit tests for partsmith.llm client, schemas, router, triage, vision critic, and coder."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from partsmith.config import PrinterProfile
from partsmith.llm import (
    CADKIT_CHEATSHEET,
    ComfySelection,
    EditStrategy,
    LLMError,
    OpenAICompatClient,
    RouteDecision,
    TriageDiagnosis,
    VisionVerdict,
    critique_render,
    edit_model_script,
    extract_python_code,
    failure_signature,
    fix_model_script,
    generate_model_script,
    plan_edit,
    route_design,
    select_comfy_params,
    strict_json_schema,
    triage_failure,
)


def _chat_envelope(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _profile() -> PrinterProfile:
    return PrinterProfile(
        name="fdm_04mm",
        nozzle_mm=0.4,
        layer_height_mm=0.2,
        max_overhang_deg=45.0,
        min_wall_mm=1.2,
        clearance_mm=0.25,
        bed_x_mm=256.0,
        bed_y_mm=256.0,
        bed_z_mm=256.0,
    )


def test_strict_json_schema_locks_objects_and_preserves_open_dicts() -> None:
    vision_schema = strict_json_schema(VisionVerdict)
    assert vision_schema["additionalProperties"] is False
    issue_def = vision_schema["$defs"]["VisionIssue"]
    assert issue_def["type"] == "object"
    assert issue_def["additionalProperties"] is False

    edit_schema = strict_json_schema(EditStrategy)
    assert edit_schema["additionalProperties"] is False
    param_prop = edit_schema["properties"]["param_updates"]
    assert param_prop["type"] == "object"
    assert isinstance(param_prop["additionalProperties"], dict)
    assert "anyOf" in param_prop["additionalProperties"]

    triage_schema = strict_json_schema(TriageDiagnosis)
    assert triage_schema["additionalProperties"] is False
    assert isinstance(triage_schema["properties"]["param_updates"]["additionalProperties"], dict)


def test_list_models_and_errors() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "http://local.llm:11434/v1/models"
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"data": [{"id": "qwen3-8b"}, {"id": "qwen3-vl-8b"}]})

    client = OpenAICompatClient(
        "http://local.llm:11434/v1/",
        api_key="test-key",
        transport=httpx.MockTransport(ok_handler),
    )
    assert client.list_models() == ["qwen3-8b", "qwen3-vl-8b"]
    client.close()

    err_client = OpenAICompatClient(
        "http://local.llm:11434/v1",
        transport=httpx.MockTransport(lambda _req: httpx.Response(503, text="unavailable")),
    )
    with pytest.raises(LLMError, match="503"):
        err_client.list_models()

    def conn_err(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    conn_client = OpenAICompatClient(
        "http://local.llm:11434/v1",
        transport=httpx.MockTransport(conn_err),
    )
    with pytest.raises(LLMError, match="failed"):
        conn_client.list_models()


def test_chat_text_and_errors() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json=_chat_envelope("hello from model"))

    with OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(handler),
    ) as client:
        reply = client.chat_text(
            "qwen3-8b",
            [{"role": "user", "content": "Say hi"}],
            temperature=0.3,
            max_tokens=256,
        )

    assert reply == "hello from model"
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["body"]["model"] == "qwen3-8b"
    assert captured["body"]["temperature"] == 0.3
    assert captured["body"]["max_tokens"] == 256

    bad_client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={"choices": []})),
    )
    with pytest.raises(LLMError, match="choices"):
        bad_client.chat_text("qwen3-8b", [{"role": "user", "content": "hi"}])


def test_chat_json_strict_schema_and_fence_stripping() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        payload = json.dumps(
            {
                "pipeline": "parametric",
                "comfy_template": None,
                "recipe_tags": ["wall_mount", "teardrop_hole"],
                "complexity": "low",
                "rationale": "Simple geometric bracket",
            }
        )
        return httpx.Response(
            200,
            json=_chat_envelope(f"<think>internal check</think>\n```json\n{payload}\n```"),
        )

    client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(handler),
    )
    decision = client.chat_json(
        "qwen3-4b",
        [{"role": "user", "content": "Route wall bracket"}],
        RouteDecision,
    )
    assert decision.pipeline == "parametric"
    assert decision.recipe_tags == ["wall_mount", "teardrop_hole"]
    assert captured["body"]["response_format"]["type"] == "json_schema"
    assert captured["body"]["response_format"]["json_schema"]["strict"] is True
    assert captured["body"]["response_format"]["json_schema"]["name"] == "RouteDecision"

    invalid_client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json=_chat_envelope('{"pipeline": "unknown"}'))
        ),
    )
    with pytest.raises(LLMError, match="validation"):
        invalid_client.chat_json("qwen3-4b", [{"role": "user", "content": "x"}], RouteDecision)


@pytest.mark.parametrize("status_code", [400, 422])
def test_chat_json_fallback_to_json_object(status_code: int) -> None:
    requests_seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        if len(requests_seen) == 1:
            return httpx.Response(status_code, json={"error": "json_schema unsupported"})
        return httpx.Response(
            200,
            json=_chat_envelope(
                json.dumps(
                    {
                        "mode": "param_patch",
                        "param_updates": {"width": 75.0},
                        "directive": "",
                        "rationale": "Direct PARAMS key match",
                    }
                )
            ),
        )

    original_messages = [
        {"role": "system", "content": "Plan edit."},
        {"role": "user", "content": "x"},
    ]
    client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(handler),
    )
    res = client.chat_json("qwen3-4b", original_messages, EditStrategy)

    assert res.mode == "param_patch"
    assert res.param_updates == {"width": 75.0}
    assert len(requests_seen) == 2
    assert requests_seen[0]["response_format"]["type"] == "json_schema"
    assert requests_seen[1]["response_format"] == {"type": "json_object"}
    assert "EditStrategy" in requests_seen[1]["messages"][0]["content"]
    # Caller's messages list must remain unmodified
    assert original_messages[0]["content"] == "Plan edit."


def test_chat_vision_json_encodes_base64_image(tmp_path: Path) -> None:
    png_path = tmp_path / "preview.png"
    png_bytes = b"\x89PNG\r\n\x1a\nfake_png_bytes"
    png_path.write_bytes(png_bytes)

    jpg_path = tmp_path / "photo.jpg"
    jpg_bytes = b"\xff\xd8\xff\xe0fake_jpg_bytes"
    jpg_path.write_bytes(jpg_bytes)

    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(
            200,
            json=_chat_envelope(
                json.dumps(
                    {
                        "matches_spec": True,
                        "action": "pass",
                        "summary": "Looks aligned",
                        "issues": [],
                    }
                )
            ),
        )

    client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(handler),
    )

    verdict_png = client.chat_vision_json(
        "qwen3-vl-8b",
        "Inspect views.",
        "Check bracket.",
        png_path,
        VisionVerdict,
    )
    assert verdict_png.matches_spec is True
    assert verdict_png.action == "pass"
    img_url_png = seen_bodies[0]["messages"][1]["content"][1]["image_url"]["url"]
    assert img_url_png == f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"

    client.chat_vision_json("qwen3-vl-8b", "Inspect.", "Check.", jpg_path, VisionVerdict)
    img_url_jpg = seen_bodies[1]["messages"][1]["content"][1]["image_url"]["url"]
    assert img_url_jpg == f"data:image/jpeg;base64,{base64.b64encode(jpg_bytes).decode('ascii')}"

    with pytest.raises(LLMError, match="not found"):
        client.chat_vision_json(
            "qwen3-vl-8b", "Inspect.", "Check.", tmp_path / "missing.png", VisionVerdict
        )


def test_extract_python_code() -> None:
    fenced_py = "Here is the code:\n```python\nfrom cadkit import box\nPARAMS = {'w': 10}\n```"
    assert extract_python_code(fenced_py) == "from cadkit import box\nPARAMS = {'w': 10}"

    fenced_generic = "<think>ok</think>\n```\nx = 42\n```"
    assert extract_python_code(fenced_generic) == "x = 42"

    raw = "  PARAMS = {'w': 10}\n  "
    assert extract_python_code(raw) == "PARAMS = {'w': 10}"


def test_router_functions() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        schema_name = body["response_format"]["json_schema"]["name"]
        if schema_name == "RouteDecision":
            out = {
                "pipeline": "hybrid",
                "comfy_template": "hunyuan3d_v2_1",
                "recipe_tags": ["heatset_boss"],
                "complexity": "high",
                "rationale": "Dragon bust on mounting pedestal",
            }
        elif schema_name == "EditStrategy":
            out = {
                "mode": "param_patch",
                "param_updates": {"wall_t": 3.0},
                "directive": "",
                "rationale": "wall_t exists in PARAMS",
            }
        else:
            out = {
                "template": "hunyuan3d_v2_1",
                "concept_prompt": "low-poly dragon bust, clean watertight studio sculpture",
                "use_multiview": True,
                "checkpoint": None,
                "seed": 123,
                "target_faces": 35000,
            }
        return httpx.Response(200, json=_chat_envelope(json.dumps(out)))

    client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(handler),
    )

    route = route_design(
        client,
        "qwen3-4b",
        "Dragon bust mounted on M3 base",
        available_templates=["hunyuan3d_v2_1", "trellis2_int8"],
        available_tags=["heatset_boss", "wall_mount"],
        has_ref_image=True,
    )
    assert isinstance(route, RouteDecision)
    assert route.pipeline == "hybrid"
    assert route.comfy_template == "hunyuan3d_v2_1"
    assert "Has reference image: True" in seen[0]["messages"][1]["content"]

    edit = plan_edit(
        client,
        "qwen3-4b",
        "Make the wall thickness 3 mm",
        current_params={"wall_t": 2.0, "width": 50.0},
        part_names=["base_plate"],
    )
    assert isinstance(edit, EditStrategy)
    assert edit.mode == "param_patch"
    assert edit.param_updates == {"wall_t": 3.0}

    comfy = select_comfy_params(
        client,
        "qwen3-4b",
        "Dragon bust trophy",
        available_templates=["hunyuan3d_v2_1", "trellis2_int8"],
        default_template="hunyuan3d_v2_1",
    )
    assert isinstance(comfy, ComfySelection)
    assert comfy.template == "hunyuan3d_v2_1"
    assert comfy.use_multiview is True
    assert comfy.target_faces == 35000


def test_triage_failure_and_circuit_breaker() -> None:
    report_a = {
        "passed": False,
        "issues": [
            {"code": "thin_wall", "severity": "error", "part": "clip"},
            {"code": "floating_part", "severity": "error", "part": "boss"},
        ],
    }
    report_a_reordered = {
        "passed": False,
        "issues": [
            {"code": "floating_part", "severity": "error", "part": "boss"},
            {"code": "thin_wall", "severity": "error", "part": "clip"},
        ],
    }
    sig1 = failure_signature("Gate 1 failed at line 12 in /tmp/run1/model.py", report_a)
    sig2 = failure_signature("Gate 1 failed at line 45 in /tmp/run9/model.py", report_a_reordered)
    sig3 = failure_signature("StdFail_NotDone", {"passed": False, "issues": []})
    assert sig1 == sig2
    assert sig1 != sig3

    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json=_chat_envelope(
                json.dumps(
                    {
                        "root_cause": "fillet_exceeds_wall",
                        "action": "switch_to_chamfer",
                        "target_part": "clip",
                        "param_updates": {},
                        "directive": "Replace fillet_edges on clip with chamfer_edges(r=0.5).",
                    }
                )
            ),
        )

    client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(handler),
    )

    diag = triage_failure(
        client,
        "qwen3-4b",
        "PARAMS = {'r': 2.0}\n",
        "CadKitError: StdFail_NotDone",
        lint_report=None,
        previous_signatures=[sig1],
    )
    assert call_count == 1
    assert diag.action == "switch_to_chamfer"
    assert diag.target_part == "clip"

    # Repeated signature trips circuit breaker with ZERO LLM calls
    escalated = triage_failure(
        client,
        "qwen3-4b",
        "PARAMS = {'r': 2.0}\n",
        "Gate 1 failed at line 99 in /tmp/run2/model.py",
        lint_report=report_a,
        previous_signatures=[sig1],
    )
    assert call_count == 1
    assert escalated.root_cause == "repeated_failure"
    assert escalated.action == "escalate"


def test_critique_render(tmp_path: Path) -> None:
    png_path = tmp_path / "preview_4view.png"
    png_path.write_bytes(b"\x89PNG\r\n\x1a\nrender_bytes")

    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=_chat_envelope(
                json.dumps(
                    {
                        "matches_spec": False,
                        "action": "fix_cad",
                        "summary": "top_clip faces inward",
                        "issues": [
                            {
                                "part": "top_clip",
                                "problem": "Clip hook points inward instead of outward.",
                                "directive": "Rotate top_clip 180 degrees around Z (rz=180).",
                            }
                        ],
                    }
                )
            ),
        )

    client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(handler),
    )
    verdict = critique_render(
        client,
        "qwen3-vl-8b",
        "Wall mount with outward facing top clip",
        png_path,
        part_names=["base_plate", "top_clip"],
        lint_summary={"passed": True, "assembly_size_mm": [40.0, 20.0, 50.0]},
    )

    assert verdict.matches_spec is False
    assert verdict.action == "fix_cad"
    assert len(verdict.issues) == 1
    assert verdict.issues[0].part == "top_clip"

    user_content = seen_bodies[0]["messages"][1]["content"]
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "base_plate" in user_content[0]["text"]


def test_coder_functions_and_cheatsheet() -> None:
    sheet_lines = CADKIT_CHEATSHEET.splitlines()
    assert 65 <= len(sheet_lines) <= 95
    for token in (
        "PARAMS",
        "def build(p):",
        "assemble(",
        "z = 0",
        "teardrop=True",
        "chamfer_base",
        "heatset_boss",
        "import_mesh",
        "mesh_boolean",
    ):
        assert token in CADKIT_CHEATSHEET

    prompts: list[list[dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompts.append(body["messages"])
        code = (
            "```python\n"
            "from cadkit import box, assemble\n"
            "PARAMS = {'w': 40.0}\n"
            "def build(p):\n"
            "    return assemble(box('base', p['w'], 20.0, 5.0))\n"
            "```"
        )
        return httpx.Response(200, json=_chat_envelope(code))

    client = OpenAICompatClient(
        "http://127.0.0.1:11434/v1",
        transport=httpx.MockTransport(handler),
    )

    gen_code = generate_model_script(
        client,
        "qwen3-8b",
        "Mount plate for dragon statue",
        recipes=[("base_plate", "PARAMS = {'w': 30}\n")],
        printer_profile=_profile(),
        organic_mesh_path="/tmp/dragon.glb",
    )
    assert "def build(p):" in gen_code
    assert "/tmp/dragon.glb" in prompts[0][1]["content"]
    assert "base_plate" in prompts[0][1]["content"]

    fixed_code = fix_model_script(
        client,
        "qwen3-8b",
        "PARAMS = {'r': 5.0}\n",
        "Replace fillet_edges with chamfer_edges(r=0.5).",
        error_context="StdFail_NotDone",
    )
    assert "def build(p):" in fixed_code
    assert "StdFail_NotDone" in prompts[1][1]["content"]
    assert "Replace fillet_edges" in prompts[1][1]["content"]

    edited_code = edit_model_script(
        client,
        "qwen3-8b",
        gen_code,
        "Add two M3 heatset bosses on top",
        part_names=["base"],
        printer_profile=_profile(),
    )
    assert "def build(p):" in edited_code
    assert "Add two M3 heatset bosses on top" in prompts[2][1]["content"]
    assert "base" in prompts[2][1]["content"]
