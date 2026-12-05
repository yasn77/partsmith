"""OpenAI-compatible HTTP client supporting strict JSON Schema, fallback, and vision."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from partsmith.llm.schemas import strict_json_schema

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PY_FENCE_RE = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)[ \t]*\r?\n?(.*?)```", re.DOTALL)


_VISION_UNSUPPORTED_PHRASES = (
    "image input is not supported",
    "mmproj",
    "does not support vision",
    "does not support image",
    "not support image input",
    "no endpoints found that support image",
    "image_url is only supported",
    "image_url is not supported",
    "not a multimodal",
    "multimodal input is not supported",
    "vision is not supported",
    "vision not supported",
    "text-only model",
    "cannot read image",
)


class LLMError(Exception):
    """Raised on OpenAI-compatible HTTP failures or malformed/unparseable responses."""


def model_supports_vision_from_metadata(entry: dict[str, Any]) -> bool | None:
    """Inspect a /models catalog entry and return True/False if vision support is declared."""
    if not isinstance(entry, dict):
        return None
    caps = entry.get("capabilities")
    if isinstance(caps, dict) and isinstance(caps.get("vision"), bool):
        return caps["vision"]

    arch = entry.get("architecture")
    if isinstance(arch, dict):
        arch_mods = arch.get("input_modalities")
        if isinstance(arch_mods, list) and arch_mods:
            return any(str(m).strip().lower() == "image" for m in arch_mods)
        modality = arch.get("modality")
        if isinstance(modality, str) and "->" in modality:
            lhs = modality.split("->", 1)[0].lower()
            parts = [tok.strip() for tok in lhs.split("+") if tok.strip()]
            if parts:
                return "image" in parts

    top_mods = entry.get("input_modalities")
    if isinstance(top_mods, list) and top_mods:
        return any(str(m).strip().lower() == "image" for m in top_mods)
    return None


def is_vision_unsupported_error(exc: Exception) -> bool:
    """Return True if an exception indicates the active model or server lacks vision support."""
    msg = str(exc).lower()
    if any(phrase in msg for phrase in _VISION_UNSUPPORTED_PHRASES):
        return True
    if "unsupported content type" in msg and "image" in msg:
        return True
    if "image_url" in msg and any(tok in msg for tok in ("rejected", "400", "unsupported")):
        return True
    return False


def _strip_think_blocks(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


def _strip_json_fences(raw: str) -> str:
    cleaned = _strip_think_blocks(raw)
    match = _ANY_FENCE_RE.search(cleaned)
    if match and cleaned.startswith("```"):
        return match.group(1).strip()
    if match and not (cleaned.startswith("{") or cleaned.startswith("[")):
        return match.group(1).strip()
    return cleaned


def extract_python_code(raw: str) -> str:
    """Extract Python source from markdown code fences or return stripped raw text."""
    cleaned = _strip_think_blocks(raw)
    py_match = _PY_FENCE_RE.search(cleaned)
    if py_match:
        return py_match.group(1).strip()
    any_match = _ANY_FENCE_RE.search(cleaned)
    if any_match:
        return any_match.group(1).strip()
    return cleaned.strip()


def _guess_image_mime(image_path: Path, raw_bytes: bytes) -> str:
    suffix = image_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return "image/png"


def _extract_message_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMError("LLM response missing non-empty 'choices' array.")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMError("LLM response choice[0] is not a JSON object.")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMError("LLM response missing 'message' object.")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        joined = "".join(parts)
        if joined:
            return joined
    raise LLMError("LLM response message missing text 'content'.")


def _inject_schema_reminder(
    messages: list[dict[str, Any]],
    schema_name: str,
    schema_dict: dict[str, Any],
) -> list[dict[str, Any]]:
    reminder = (
        f"Respond ONLY with valid JSON conforming to the {schema_name} schema:\n"
        f"{json.dumps(schema_dict)}"
    )
    updated = [dict(msg) for msg in messages]
    if (
        updated
        and updated[0].get("role") == "system"
        and isinstance(updated[0].get("content"), str)
    ):
        updated[0]["content"] = f"{updated[0]['content']}\n\n{reminder}"
        return updated
    return [{"role": "system", "content": reminder}, *updated]


class OpenAICompatClient:
    """Synchronous client for local/remote OpenAI-compatible v1 chat and vision endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        timeout_s: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        normalized = base_url.strip().rstrip("/")
        if not normalized:
            raise LLMError("OpenAI-compatible base_url must not be empty.")
        self.base_url = normalized
        self._models_meta_cache: list[dict[str, Any]] | None = None
        headers: dict[str, str] = {}
        token = api_key.strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request_json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise LLMError(f"HTTP request to {self.base_url}{path} failed: {exc}") from exc

        if resp.is_error:
            body_preview = resp.text[:400].strip()
            raise LLMError(
                f"LLM endpoint {self.base_url}{path} returned HTTP {resp.status_code}: "
                f"{body_preview}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError(f"LLM endpoint {self.base_url}{path} returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise LLMError(f"Expected JSON object from {self.base_url}{path}, got {type(data)}.")
        return data

    def list_models_metadata(self) -> list[dict[str, Any]]:
        """List raw model metadata entries returned by GET /models."""
        data = self._request_json("GET", "/models")
        models = data.get("data")
        if not isinstance(models, list):
            raise LLMError("GET /models response missing 'data' list.")
        return [item for item in models if isinstance(item, dict)]

    def list_models(self) -> list[str]:
        """List available model identifiers from GET /models."""
        return [str(item["id"]) for item in self.list_models_metadata() if "id" in item]

    def supports_vision(self, model: str) -> bool | None:
        """Return True/False if /models metadata declares vision support for model, else None."""
        target = model.strip()
        if not target:
            return None
        if self._models_meta_cache is None:
            try:
                self._models_meta_cache = self.list_models_metadata()
            except (LLMError, ValueError):
                self._models_meta_cache = []
                return None
        for entry in self._models_meta_cache:
            if str(entry.get("id", "")).strip() == target:
                return model_supports_vision_from_metadata(entry)
        return None

    def chat_text(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        """Run a plain text chat completion and return the assistant message content."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        data = self._request_json("POST", "/chat/completions", json=payload)
        return _extract_message_content(data)

    def chat_json(
        self,
        model: str,
        messages: list[dict[str, Any]],
        schema_model: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        """Run a structured JSON completion with strict json_schema and 400/422 fallback."""
        schema_dict = strict_json_schema(schema_model)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_model.__name__,
                    "strict": True,
                    "schema": schema_dict,
                },
            },
        }

        try:
            resp = self._client.post("/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(
                f"HTTP request to {self.base_url}/chat/completions failed: {exc}"
            ) from exc

        if resp.status_code in (400, 422):
            fallback_payload: dict[str, Any] = {
                "model": model,
                "messages": _inject_schema_reminder(messages, schema_model.__name__, schema_dict),
                "temperature": temperature,
                "response_format": {"type": "json_object"},
            }
            data = self._request_json("POST", "/chat/completions", json=fallback_payload)
        elif resp.is_error:
            body_preview = resp.text[:400].strip()
            raise LLMError(
                f"LLM endpoint {self.base_url}/chat/completions returned HTTP {resp.status_code}: "
                f"{body_preview}"
            )
        else:
            try:
                data = resp.json()
            except ValueError as exc:
                raise LLMError("LLM chat completion returned invalid JSON envelope.") from exc
            if not isinstance(data, dict):
                raise LLMError(f"Expected JSON object response, got {type(data)}.")

        raw_content = _extract_message_content(data)
        cleaned_json = _strip_json_fences(raw_content)
        try:
            return schema_model.model_validate_json(cleaned_json)
        except ValidationError as exc:
            raise LLMError(f"Response failed {schema_model.__name__} validation: {exc}") from exc

    def chat_vision_json(
        self,
        model: str,
        system_prompt: str,
        user_text: str,
        image_path: Path,
        schema_model: type[T],
        *,
        temperature: float = 0.0,
    ) -> T:
        """Encode an image as a base64 data URI and query a multimodal model for typed JSON."""
        if not image_path.is_file():
            raise LLMError(f"Vision image file not found: {image_path}")
        raw_bytes = image_path.read_bytes()
        mime = _guess_image_mime(image_path, raw_bytes)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                ],
            },
        ]
        return self.chat_json(
            model=model,
            messages=messages,
            schema_model=schema_model,
            temperature=temperature,
        )
