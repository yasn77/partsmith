"""Unit tests for partsmith.comfy client, template registry, and modular 3D pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from partsmith.comfy import (
    ComfyClient,
    ComfyError,
    ComfyStageResult,
    ComfyTemplateMeta,
    ComfyTemplateRegistry,
    run_modular_3d_pipeline,
)


def _json_response(status_code: int, payload: Any) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=payload)


# ---------------------------------------------------------------------------
# ComfyTemplateRegistry tests
# ---------------------------------------------------------------------------


def test_registry_loads_bundled_templates_and_filters_by_stage() -> None:
    registry = ComfyTemplateRegistry()
    all_templates = registry.list_templates()
    names = {item.name for item in all_templates}
    assert names == {
        "stage1_concept_image",
        "stage1b_multiview",
        "stage2_hunyuan3d_v2_1",
        "stage2_trellis2_int8",
    }

    concept = registry.list_templates(stage="concept_image")
    assert [t.name for t in concept] == ["stage1_concept_image"]

    multiview = registry.list_templates(stage="multiview")
    assert [t.name for t in multiview] == ["stage1b_multiview"]

    image_to_3d = registry.list_templates(stage="image_to_3d")
    assert {t.name for t in image_to_3d} == {"stage2_hunyuan3d_v2_1", "stage2_trellis2_int8"}


def test_stage2_templates_include_watertight_cleanup_chain() -> None:
    registry = ComfyTemplateRegistry()
    expected_chain = [
        "LoadImage",
        "WeldVertices",
        "FillHoles",
        "RemeshMesh",
        "DecimateMesh",
        "MeshToFile3D",
        "SaveGLB",
    ]
    for template_name in ("stage2_hunyuan3d_v2_1", "stage2_trellis2_int8"):
        meta, workflow = registry.get(template_name)
        assert meta.stage == "image_to_3d"
        assert meta.output_kind == "mesh"
        class_types = [node["class_type"] for node in workflow.values()]
        for node_class in expected_chain:
            assert node_class in class_types, f"{template_name} missing {node_class}"
        assert workflow[meta.output_node_id]["class_type"] == "SaveGLB"


def test_registry_render_workflow_injects_params_and_deep_copies() -> None:
    registry = ComfyTemplateRegistry()
    _meta_orig, wf_orig = registry.get("stage1_concept_image")
    orig_seed = wf_orig["5"]["inputs"]["seed"]
    orig_steps = wf_orig["5"]["inputs"]["steps"]

    meta, rendered = registry.render_workflow(
        "stage1_concept_image",
        {
            "prompt": "miniature articulated frog, white background",
            "checkpoint": "flux1-dev.safetensors",
            "seed": 777,
            "steps": None,
            "width": 768,
            "height": 768,
        },
    )
    assert meta.name == "stage1_concept_image"
    assert rendered["2"]["inputs"]["text"] == "miniature articulated frog, white background"
    assert rendered["1"]["inputs"]["ckpt_name"] == "flux1-dev.safetensors"
    assert rendered["5"]["inputs"]["seed"] == 777
    assert rendered["5"]["inputs"]["steps"] == orig_steps
    assert rendered["4"]["inputs"]["width"] == 768
    assert rendered["4"]["inputs"]["height"] == 768

    # Mutating rendered workflow must not mutate the registry cache
    rendered["5"]["inputs"]["seed"] = 99999
    _meta_again, wf_again = registry.get("stage1_concept_image")
    assert wf_again["5"]["inputs"]["seed"] == orig_seed


def test_registry_missing_template_raises() -> None:
    registry = ComfyTemplateRegistry()
    with pytest.raises(ComfyError):
        registry.get("nonexistent_template")
    with pytest.raises(KeyError):
        registry.get("nonexistent_template")


def test_registry_custom_dir_and_missing_json_error(tmp_path: Path) -> None:
    wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "init.png"}},
        "2": {"class_type": "SaveGLB", "inputs": {"mesh": ["1", 0]}},
    }
    meta = ComfyTemplateMeta(
        name="custom_mesh",
        stage="image_to_3d",
        description="Custom user 3D workflow",
        output_node_id="2",
        output_kind="mesh",
        parameters={"image": ["1", "image"]},
    )
    (tmp_path / "custom_mesh.json").write_text(json.dumps(wf), encoding="utf-8")
    (tmp_path / "custom_mesh.meta.json").write_text(meta.model_dump_json(), encoding="utf-8")

    registry = ComfyTemplateRegistry(templates_dir=tmp_path)
    loaded_meta, loaded_wf = registry.render_workflow("custom_mesh", {"image": "uploaded.png"})
    assert loaded_meta.name == "custom_mesh"
    assert loaded_wf["1"]["inputs"]["image"] == "uploaded.png"

    (tmp_path / "broken.meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    with pytest.raises(ComfyError, match="Missing workflow JSON"):
        ComfyTemplateRegistry(templates_dir=tmp_path)


# ---------------------------------------------------------------------------
# ComfyClient tests (MockTransport)
# ---------------------------------------------------------------------------


def test_client_is_reachable_and_normalizes_url() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return _json_response(200, {"system": {"os": "linux"}})
        return _json_response(404, {})

    with ComfyClient("http://127.0.0.1:8188/", transport=httpx.MockTransport(ok_handler)) as c:
        assert c.base_url == "http://127.0.0.1:8188"
        assert c.is_reachable() is True

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return _json_response(404, {})
        if request.url.path == "/object_info/CheckpointLoaderSimple":
            return _json_response(200, {"CheckpointLoaderSimple": {}})
        return _json_response(404, {})

    with ComfyClient(transport=httpx.MockTransport(fallback_handler)) as c:
        assert c.is_reachable() is True

    def err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with ComfyClient(transport=httpx.MockTransport(err_handler)) as c:
        assert c.is_reachable() is False


def test_client_list_checkpoints() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/object_info/CheckpointLoaderSimple":
            return _json_response(
                200,
                {
                    "CheckpointLoaderSimple": {
                        "input": {
                            "required": {
                                "ckpt_name": [
                                    ["sd_xl_base_1.0.safetensors", "flux1-dev.safetensors"]
                                ]
                            }
                        }
                    }
                },
            )
        if request.url.path == "/object_info/Trellis2ModelLoader":
            return _json_response(
                200,
                {
                    "Trellis2ModelLoader": {
                        "input": {
                            "required": {
                                "model_name": ["COMBO", {"options": ["TRELLIS.2-4B-int8"]}]
                            }
                        }
                    }
                },
            )
        return _json_response(200, {})

    with ComfyClient(transport=httpx.MockTransport(handler)) as client:
        assert client.list_checkpoints() == [
            "sd_xl_base_1.0.safetensors",
            "flux1-dev.safetensors",
        ]
        assert client.list_checkpoints("Trellis2ModelLoader", "model_name") == ["TRELLIS.2-4B-int8"]
        assert client.list_checkpoints("UnknownLoader", "ckpt_name") == []


def test_client_upload_image_multipart(tmp_path: Path) -> None:
    img = tmp_path / "ref.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/upload/image"
        seen["content_type"] = request.headers.get("content-type", "")
        seen["body"] = request.content
        return _json_response(200, {"name": "ref.png", "subfolder": "", "type": "input"})

    with ComfyClient(transport=httpx.MockTransport(handler)) as client:
        res = client.upload_image(img, overwrite=False)

    assert res["name"] == "ref.png"
    assert "multipart/form-data" in seen["content_type"]
    assert b'name="overwrite"' in seen["body"]
    assert b"false" in seen["body"]
    assert b'name="image"' in seen["body"]
    assert b'filename="ref.png"' in seen["body"]
    assert b"FAKEPNG" in seen["body"]

    with ComfyClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ComfyError, match="not found"):
            client.upload_image(tmp_path / "missing.png")


def test_client_queue_prompt_and_error_handling() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert "prompt" in body
        assert body["client_id"] == "test-client"
        return _json_response(200, {"prompt_id": "pid-123", "number": 1, "node_errors": {}})

    with ComfyClient(transport=httpx.MockTransport(ok_handler)) as client:
        pid = client.queue_prompt({"1": {}}, client_id="test-client")
        assert pid == "pid-123"

    def node_err_handler(_request: httpx.Request) -> httpx.Response:
        return _json_response(
            200,
            {"prompt_id": "pid-bad", "node_errors": {"2": {"errors": ["Missing checkpoint"]}}},
        )

    with ComfyClient(transport=httpx.MockTransport(node_err_handler)) as client:
        with pytest.raises(ComfyError, match="node errors"):
            client.queue_prompt({"1": {}})


def test_client_wait_for_prompt_polling_error_and_timeout(tmp_path: Path) -> None:
    poll_count = 0

    def poll_handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        assert request.url.path == "/history/pid-1"
        poll_count += 1
        if poll_count < 3:
            return _json_response(200, {})
        return _json_response(
            200,
            {
                "pid-1": {
                    "outputs": {"7": {"images": [{"filename": "out.png"}]}},
                    "status": {"status_str": "success", "completed": True},
                }
            },
        )

    with ComfyClient(poll_interval_s=0.0, transport=httpx.MockTransport(poll_handler)) as client:
        entry = client.wait_for_prompt("pid-1", timeout_s=5.0)
        assert poll_count == 3
        assert entry["outputs"]["7"]["images"][0]["filename"] == "out.png"

    def err_handler(_request: httpx.Request) -> httpx.Response:
        return _json_response(
            200,
            {
                "pid-err": {
                    "outputs": {},
                    "status": {"status_str": "error", "messages": [["execution_error", "OOM"]]},
                }
            },
        )

    with ComfyClient(poll_interval_s=0.0, transport=httpx.MockTransport(err_handler)) as client:
        with pytest.raises(ComfyError, match="failed"):
            client.wait_for_prompt("pid-err", timeout_s=1.0)

    def never_ready_handler(_request: httpx.Request) -> httpx.Response:
        return _json_response(200, {})

    with ComfyClient(
        poll_interval_s=0.0, transport=httpx.MockTransport(never_ready_handler)
    ) as client:
        with pytest.raises(ComfyError, match="Timed out"):
            client.wait_for_prompt("pid-slow", timeout_s=0.01)


def test_client_download_output_and_free_vram(tmp_path: Path) -> None:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/view":
            calls.append(("GET", "/view", dict(request.url.params)))
            return httpx.Response(200, content=b"GLB-BINARY-DATA")
        if request.url.path == "/free":
            body = json.loads(request.content.decode("utf-8"))
            calls.append(("POST", "/free", body))
            return _json_response(200, {})
        return _json_response(404, {})

    dest = tmp_path / "nested" / "mesh.glb"
    with ComfyClient(transport=httpx.MockTransport(handler)) as client:
        written = client.download_output(
            "ComfyUI_00001_.glb", dest, subfolder="3d", file_type="output"
        )
        client.free_vram()

    assert written == dest
    assert dest.read_bytes() == b"GLB-BINARY-DATA"
    assert calls == [
        ("GET", "/view", {"filename": "ComfyUI_00001_.glb", "subfolder": "3d", "type": "output"}),
        ("POST", "/free", {"unload_models": True, "free_memory": True}),
    ]


# ---------------------------------------------------------------------------
# run_modular_3d_pipeline tests
# ---------------------------------------------------------------------------


def test_pipeline_text_driven_stage1_free_stage2_free(tmp_path: Path) -> None:
    registry = ComfyTemplateRegistry()
    events: list[str] = []
    submitted_prompts: list[dict[str, Any]] = []
    prompt_seq = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal prompt_seq
        path = request.url.path
        if path == "/prompt":
            prompt_seq += 1
            payload = json.loads(request.content.decode("utf-8"))
            submitted_prompts.append(payload["prompt"])
            pid = f"pid-{prompt_seq}"
            events.append(f"prompt:{pid}")
            return _json_response(200, {"prompt_id": pid, "node_errors": {}})
        if path == "/history/pid-1":
            events.append("history:pid-1")
            return _json_response(
                200,
                {
                    "pid-1": {
                        "outputs": {
                            "7": {
                                "images": [
                                    {
                                        "filename": "concept_00001_.png",
                                        "subfolder": "",
                                        "type": "output",
                                    }
                                ]
                            }
                        }
                    }
                },
            )
        if path == "/history/pid-2":
            events.append("history:pid-2")
            return _json_response(
                200,
                {
                    "pid-2": {
                        "outputs": {
                            "14": {
                                "3d": [
                                    {
                                        "filename": "partsmith_hunyuan3d_00001_.glb",
                                        "subfolder": "3d",
                                        "type": "output",
                                    }
                                ]
                            }
                        }
                    }
                },
            )
        if path == "/view":
            fname = request.url.params["filename"]
            events.append(f"view:{fname}")
            if fname.endswith(".png"):
                return httpx.Response(200, content=b"CONCEPT-PNG-BYTES")
            return httpx.Response(200, content=b"HUNYUAN-GLB-BYTES")
        if path == "/free":
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"unload_models": True, "free_memory": True}
            events.append("free")
            return _json_response(200, {})
        if path == "/upload/image":
            events.append("upload")
            assert b"CONCEPT-PNG-BYTES" in request.content
            return _json_response(
                200, {"name": "uploaded_concept.png", "subfolder": "", "type": "input"}
            )
        return _json_response(404, {})

    out_dir = tmp_path / "out"
    with ComfyClient(poll_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        result = run_modular_3d_pipeline(
            client,
            registry,
            out_dir,
            prompt="low-poly geometric owl figurine",
            template_3d="stage2_hunyuan3d_v2_1",
            seed=101,
            target_faces=25000,
            checkpoint="hunyuan_3d_v2.1_custom.safetensors",
        )

    assert isinstance(result, ComfyStageResult)
    assert result.concept_image_path == str(out_dir / "concept.png")
    assert (out_dir / "concept.png").read_bytes() == b"CONCEPT-PNG-BYTES"
    assert result.multiview_paths == []
    assert result.mesh_path == str(out_dir / "comfy_stage2_hunyuan3d_v2_1.glb")
    assert (out_dir / "comfy_stage2_hunyuan3d_v2_1.glb").read_bytes() == b"HUNYUAN-GLB-BYTES"
    assert result.template_3d == "stage2_hunyuan3d_v2_1"
    assert result.seed == 101
    assert result.vram_freed_count == 2

    assert events == [
        "prompt:pid-1",
        "history:pid-1",
        "view:concept_00001_.png",
        "free",
        "upload",
        "prompt:pid-2",
        "history:pid-2",
        "view:partsmith_hunyuan3d_00001_.glb",
        "free",
    ]

    stage1_wf, stage2_wf = submitted_prompts
    assert "low-poly geometric owl figurine" in stage1_wf["2"]["inputs"]["text"]
    assert "white background" in stage1_wf["2"]["inputs"]["text"].lower()
    assert stage1_wf["5"]["inputs"]["seed"] == 101

    assert stage2_wf["1"]["inputs"]["image"] == "uploaded_concept.png"
    assert stage2_wf["2"]["inputs"]["ckpt_name"] == "hunyuan_3d_v2.1_custom.safetensors"
    assert stage2_wf["6"]["inputs"]["seed"] == 101
    assert stage2_wf["12"]["inputs"]["target_face_count"] == 25000


def test_pipeline_ref_image_skips_stage1(tmp_path: Path) -> None:
    registry = ComfyTemplateRegistry()
    ref_png = tmp_path / "user_ref.png"
    ref_png.write_bytes(b"USER-REF-PNG")
    events: list[str] = []
    submitted_prompts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            events.append("upload")
            assert b"USER-REF-PNG" in request.content
            return _json_response(
                200, {"name": "user_ref.png", "subfolder": "refs", "type": "input"}
            )
        if path == "/prompt":
            events.append("prompt")
            submitted_prompts.append(json.loads(request.content.decode("utf-8"))["prompt"])
            return _json_response(200, {"prompt_id": "pid-trellis", "node_errors": {}})
        if path == "/history/pid-trellis":
            events.append("history")
            return _json_response(
                200,
                {
                    "pid-trellis": {
                        "outputs": {
                            "9": {
                                "meshes": [
                                    {
                                        "filename": "trellis_00001_.glb",
                                        "subfolder": "3d",
                                        "type": "output",
                                    }
                                ]
                            }
                        }
                    }
                },
            )
        if path == "/view":
            events.append("view")
            return httpx.Response(200, content=b"TRELLIS-GLB")
        if path == "/free":
            events.append("free")
            return _json_response(200, {})
        return _json_response(404, {})

    out_dir = tmp_path / "out_ref"
    with ComfyClient(poll_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        result = run_modular_3d_pipeline(
            client,
            registry,
            out_dir,
            prompt="ignored for stage 1",
            template_3d="stage2_trellis2_int8",
            ref_image=ref_png,
            seed=99,
            target_faces=15000,
            checkpoint="TRELLIS.2-4B-int8",
        )

    assert result.concept_image_path is None
    assert not (out_dir / "concept.png").exists()
    assert result.mesh_path == str(out_dir / "comfy_stage2_trellis2_int8.glb")
    assert (out_dir / "comfy_stage2_trellis2_int8.glb").read_bytes() == b"TRELLIS-GLB"
    assert result.vram_freed_count == 1
    assert events == ["upload", "prompt", "history", "view", "free"]

    assert len(submitted_prompts) == 1
    wf = submitted_prompts[0]
    assert wf["1"]["inputs"]["image"] == "refs/user_ref.png"
    assert wf["2"]["inputs"]["model_name"] == "TRELLIS.2-4B-int8"
    assert wf["3"]["inputs"]["seed"] == 99
    assert wf["7"]["inputs"]["target_face_count"] == 15000


def test_pipeline_optional_multiview_stage_and_fallback_keys(tmp_path: Path) -> None:
    registry = ComfyTemplateRegistry()
    events: list[str] = []
    prompt_seq = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal prompt_seq
        path = request.url.path
        if path == "/prompt":
            prompt_seq += 1
            pid = f"pid-{prompt_seq}"
            events.append(f"prompt:{pid}")
            return _json_response(200, {"prompt_id": pid, "node_errors": {}})
        if path == "/history/pid-1":
            return _json_response(
                200,
                {"pid-1": {"outputs": {"7": {"images": [{"filename": "c.png"}]}}}},
            )
        if path == "/history/pid-2":
            return _json_response(
                200,
                {
                    "pid-2": {
                        "outputs": {
                            "5": {
                                "images": [
                                    {"filename": "mv_front.png", "subfolder": "mv"},
                                    {"filename": "mv_back.png", "subfolder": "mv"},
                                ]
                            }
                        }
                    }
                },
            )
        if path == "/history/pid-3":
            return _json_response(
                200,
                {
                    "pid-3": {
                        "outputs": {
                            "14": {"files": [{"filename": "cleaned.stl", "subfolder": "3d"}]}
                        }
                    }
                },
            )
        if path == "/upload/image":
            events.append("upload")
            return _json_response(200, {"name": "up.png", "subfolder": "", "type": "input"})
        if path == "/view":
            fname = request.url.params["filename"]
            events.append(f"view:{fname}")
            return httpx.Response(200, content=f"BYTES:{fname}".encode())
        if path == "/free":
            events.append("free")
            return _json_response(200, {})
        return _json_response(404, {})

    out_dir = tmp_path / "out_mv"
    with ComfyClient(poll_interval_s=0.0, transport=httpx.MockTransport(handler)) as client:
        result = run_modular_3d_pipeline(
            client,
            registry,
            out_dir,
            prompt="sculpted dragon head",
            template_3d="stage2_hunyuan3d_v2_1",
            multiview_template="stage1b_multiview",
            seed=7,
        )

    assert result.concept_image_path == str(out_dir / "concept.png")
    assert result.multiview_paths == [
        str(out_dir / "multiview_0.png"),
        str(out_dir / "multiview_1.png"),
    ]
    assert (out_dir / "multiview_0.png").read_bytes() == b"BYTES:mv_front.png"
    assert (out_dir / "multiview_1.png").read_bytes() == b"BYTES:mv_back.png"
    assert result.mesh_path == str(out_dir / "comfy_stage2_hunyuan3d_v2_1.stl")
    assert (out_dir / "comfy_stage2_hunyuan3d_v2_1.stl").read_bytes() == b"BYTES:cleaned.stl"
    assert result.vram_freed_count == 3
    assert events == [
        "prompt:pid-1",
        "view:c.png",
        "free",
        "upload",
        "prompt:pid-2",
        "view:mv_front.png",
        "view:mv_back.png",
        "free",
        "upload",
        "prompt:pid-3",
        "view:cleaned.stl",
        "free",
    ]


def test_comfy_client_auth_headers_org_key_and_check_health() -> None:
    seen_headers: list[dict[str, str]] = []
    seen_prompts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append({k.lower(): v for k, v in request.headers.items()})
        if request.url.path == "/system_stats":
            if request.headers.get("authorization") == "Bearer deny":
                return _json_response(401, {"error": "invalid token"})
            return _json_response(200, {"system": {}})
        if request.url.path == "/prompt":
            seen_prompts.append(json.loads(request.content.decode("utf-8")))
            return _json_response(200, {"prompt_id": "pid-auth"})
        return _json_response(404, {})

    # 1. Keyless skips auth headers and omits extra_data
    with ComfyClient(transport=httpx.MockTransport(handler)) as keyless:
        assert keyless.check_health() == (True, None)
        keyless.queue_prompt({"1": {"class_type": "Test", "inputs": {}}})
    assert "authorization" not in seen_headers[0]
    assert "x-api-key" not in seen_headers[0]
    assert "extra_data" not in seen_prompts[0]

    # 2. Bearer auth + org_api_key
    seen_headers.clear()
    seen_prompts.clear()
    with ComfyClient(
        api_key="tok-123",
        auth_type="bearer",
        org_api_key="org-abc",
        transport=httpx.MockTransport(handler),
    ) as bearer_cli:
        assert bearer_cli.check_health() == (True, None)
        bearer_cli.queue_prompt({"1": {"class_type": "Test", "inputs": {}}})
    assert seen_headers[0]["authorization"] == "Bearer tok-123"
    assert seen_prompts[0]["extra_data"] == {"api_key_comfy_org": "org-abc"}

    # 3. X-API-Key
    seen_headers.clear()
    with ComfyClient(
        api_key="xkey-456",
        auth_type="x-api-key",
        transport=httpx.MockTransport(handler),
    ) as xkey_cli:
        assert xkey_cli.check_health() == (True, None)
    assert seen_headers[0]["x-api-key"] == "xkey-456"
    assert "authorization" not in seen_headers[0]

    # 4. Basic auth
    seen_headers.clear()
    with ComfyClient(
        api_key="user:secret",
        auth_type="basic",
        transport=httpx.MockTransport(handler),
    ) as basic_cli:
        assert basic_cli.check_health() == (True, None)
    assert seen_headers[0]["authorization"] == "Basic dXNlcjpzZWNyZXQ="

    # 5. 401 failure reason from check_health + invalid auth_type rejection
    with ComfyClient(
        api_key="deny",
        auth_type="bearer",
        transport=httpx.MockTransport(handler),
    ) as bad:
        ok, err = bad.check_health()
        assert ok is False
        assert err is not None and "401" in err and "authentication failed" in err

    with pytest.raises(ValueError, match="Unsupported ComfyUI auth_type"):
        ComfyClient(api_key="tok", auth_type="digest")  # type: ignore[arg-type]
