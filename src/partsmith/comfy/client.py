"""HTTP REST client for ComfyUI workflow submission, history polling, and asset transfer."""

from __future__ import annotations

import base64
import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Self

import httpx


class ComfyError(Exception):
    """Raised when ComfyUI communication, validation, or execution fails."""


def _build_comfy_auth_headers(api_key: str, auth_type: str) -> dict[str, str]:
    """Build HTTP authentication headers for ComfyUI endpoints."""
    token = api_key.strip()
    if not token:
        return {}
    mode = auth_type.strip().lower()
    if mode == "bearer":
        return {"Authorization": f"Bearer {token}"}
    if mode == "x-api-key":
        return {"X-API-Key": token}
    if mode == "basic":
        encoded = base64.b64encode(token.encode("utf-8")).decode("ascii")
        return {"Authorization": f"Basic {encoded}"}
    raise ValueError(
        f"Unsupported ComfyUI auth_type: {auth_type!r}. "
        "Expected 'bearer', 'x-api-key', or 'basic'."
    )


class ComfyClient:
    """Synchronous HTTP client for ComfyUI's native REST API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8188",
        timeout_s: float = 300.0,
        poll_interval_s: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        *,
        api_key: str = "",
        auth_type: Literal["bearer", "x-api-key", "basic"] = "bearer",
        org_api_key: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.poll_interval_s = poll_interval_s
        self._org_api_key = org_api_key.strip()
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=_build_comfy_auth_headers(api_key, auth_type),
            timeout=timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying httpx client."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ComfyError(f"ComfyUI {method} {path} failed: {exc}") from exc

        if resp.is_error:
            detail = self._extract_error_detail(resp)
            raise ComfyError(f"ComfyUI {method} {path} returned HTTP {resp.status_code}: {detail}")
        return resp

    def _request_json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        resp = self._request(method, path, **kwargs)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ComfyError(f"ComfyUI {method} {path} returned invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ComfyError(
                f"ComfyUI {method} {path} returned {type(payload).__name__}, expected object."
            )
        return payload

    @staticmethod
    def _extract_error_detail(resp: httpx.Response) -> str:
        try:
            data = resp.json()
        except ValueError:
            return resp.text[:300] or resp.reason_phrase
        if isinstance(data, dict):
            err = data.get("error")
            node_errors = data.get("node_errors")
            parts: list[str] = []
            if err:
                parts.append(str(err))
            if node_errors:
                parts.append(f"node_errors={node_errors}")
            if parts:
                return "; ".join(parts)
        return str(data)[:300]

    def check_health(self) -> tuple[bool, str | None]:
        """Check ComfyUI endpoint reachability and auth, returning (ok, error_detail)."""
        try:
            resp = self._client.get("/system_stats")
            if 200 <= resp.status_code < 300:
                return True, None
            if resp.status_code == 404:
                fallback = self._client.get("/object_info/CheckpointLoaderSimple")
                if 200 <= fallback.status_code < 300:
                    return True, None
                resp = fallback
            if resp.status_code in (401, 403):
                detail = self._extract_error_detail(resp)
                return False, f"HTTP {resp.status_code}: authentication failed ({detail})"
            return False, f"HTTP {resp.status_code}: {self._extract_error_detail(resp)}"
        except httpx.HTTPError as exc:
            return False, str(exc)

    def is_reachable(self) -> bool:
        """Return True if ComfyUI responds cleanly to /system_stats or /object_info."""
        ok, _ = self.check_health()
        return ok

    def get_object_info(self, node_class: str) -> dict[str, Any]:
        """Fetch ComfyUI node metadata from GET /object_info/{node_class}."""
        return self._request_json("GET", f"/object_info/{node_class}")

    def list_checkpoints(
        self,
        node_class: str = "CheckpointLoaderSimple",
        input_field: str = "ckpt_name",
    ) -> list[str]:
        """Return available checkpoint/model names for a ComfyUI loader node."""
        info = self.get_object_info(node_class)
        node_spec = info.get(node_class)
        if not isinstance(node_spec, dict):
            if isinstance(info.get("input"), dict):
                node_spec = info
            else:
                return []

        input_spec = node_spec.get("input")
        if not isinstance(input_spec, dict):
            return []

        field_spec: Any = None
        for section_name in ("required", "optional"):
            section = input_spec.get(section_name)
            if isinstance(section, dict) and input_field in section:
                field_spec = section[input_field]
                break

        if not isinstance(field_spec, list) or not field_spec:
            return []

        first = field_spec[0]
        if isinstance(first, list):
            return [str(item) for item in first if isinstance(item, str)]
        if (
            first == "COMBO"
            and len(field_spec) > 1
            and isinstance(field_spec[1], dict)
            and isinstance(field_spec[1].get("options"), list)
        ):
            return [str(item) for item in field_spec[1]["options"] if isinstance(item, str)]
        return []

    def upload_image(self, image_path: Path, overwrite: bool = True) -> dict[str, Any]:
        """Upload a local image to ComfyUI's input directory via POST /upload/image."""
        src = Path(image_path)
        if not src.is_file():
            raise ComfyError(f"Image file not found: {src}")

        mime_type = mimetypes.guess_type(src.name)[0] or "application/octet-stream"
        data = {"overwrite": "true" if overwrite else "false"}
        with src.open("rb") as fh:
            files = {"image": (src.name, fh, mime_type)}
            return self._request_json("POST", "/upload/image", files=files, data=data)

    def queue_prompt(self, workflow: dict[str, Any], client_id: str | None = None) -> str:
        """Submit a ComfyUI API workflow graph to POST /prompt and return prompt_id."""
        payload: dict[str, Any] = {
            "prompt": workflow,
            "client_id": client_id or uuid.uuid4().hex,
        }
        if self._org_api_key:
            payload["extra_data"] = {"api_key_comfy_org": self._org_api_key}
        data = self._request_json("POST", "/prompt", json=payload)
        if data.get("error"):
            raise ComfyError(f"ComfyUI rejected prompt: {data['error']}")
        node_errors = data.get("node_errors")
        if isinstance(node_errors, dict) and node_errors:
            raise ComfyError(f"ComfyUI prompt node errors: {node_errors}")
        prompt_id = data.get("prompt_id")
        if not prompt_id or not isinstance(prompt_id, str):
            raise ComfyError(f"ComfyUI /prompt response missing prompt_id: {data}")
        return prompt_id

    def wait_for_prompt(self, prompt_id: str, timeout_s: float | None = None) -> dict[str, Any]:
        """Poll GET /history/{prompt_id} until outputs appear or an error is reported."""
        effective_timeout = self.timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + effective_timeout

        while True:
            history = self._request_json("GET", f"/history/{prompt_id}")
            entry = history.get(prompt_id)
            if isinstance(entry, dict):
                status = entry.get("status")
                if isinstance(status, dict) and status.get("status_str") == "error":
                    messages = status.get("messages")
                    raise ComfyError(f"ComfyUI prompt {prompt_id} failed: {messages or status}")
                if "outputs" in entry and isinstance(entry["outputs"], dict):
                    return entry

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ComfyError(
                    f"Timed out waiting for ComfyUI prompt {prompt_id} after {effective_timeout}s."
                )
            if self.poll_interval_s > 0:
                time.sleep(min(self.poll_interval_s, remaining))

    def download_output(
        self,
        filename: str,
        dest_path: Path,
        subfolder: str = "",
        file_type: str = "output",
    ) -> Path:
        """Download a generated artifact via GET /view into dest_path."""
        resp = self._request(
            "GET",
            "/view",
            params={"filename": filename, "subfolder": subfolder, "type": file_type},
        )
        out = Path(dest_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(resp.content)
        return out

    def free_vram(self, unload_models: bool = True, free_memory: bool = True) -> None:
        """Request ComfyUI to unload cached models and free GPU memory via POST /free."""
        self._request(
            "POST",
            "/free",
            json={"unload_models": unload_models, "free_memory": free_memory},
        )
