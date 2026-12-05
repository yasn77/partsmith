"""Client for OpenRouter Decisions API (Cloudflare Clef, TypeSafe Jev) and System One."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from partsmith.llm.client import model_supports_vision_from_metadata


class DecisionError(Exception):
    """Raised on Decisions API transport, authentication, refusal, or schema errors."""


class NoulAnswer(BaseModel):
    """Binary yes/no probability answer returned for a `noul` question."""

    probability: float
    confidence: float | None = None


class ChoiceAnswer(BaseModel):
    """Multi-class classification answer returned for a `choice` question."""

    choice: str
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = None


class ScoreAnswer(BaseModel):
    """Ordered rubric evaluation answer returned for a `score` question."""

    score: float
    probabilities: dict[str, float] = Field(default_factory=dict)
    confidence: float | None = None


class DecisionResponse(BaseModel):
    """Parsed response envelope from a Decisions API request."""

    model: str
    provider: str | None = None
    answers: dict[str, NoulAnswer | ChoiceAnswer | ScoreAnswer]
    usage: dict[str, Any] = Field(default_factory=dict)


def _guess_raw_mime(image_path: Path, raw_bytes: bytes) -> str:
    suffix = image_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"} or raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return "image/png"


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode in {"RGBA", "LA"} or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def _clamp_dimensions(w: int, h: int, min_side: int, max_side: int) -> tuple[int, int]:
    if w <= 0 or h <= 0:
        return (min_side, min_side)
    new_w, new_h = w, h
    smallest = min(new_w, new_h)
    if smallest < min_side:
        scale = min_side / smallest
        new_w = math.ceil(new_w * scale)
        new_h = math.ceil(new_h * scale)
    largest = max(new_w, new_h)
    if largest > max_side:
        scale = max_side / largest
        new_w = int(new_w * scale)
        new_h = int(new_h * scale)
    return (
        max(min_side, min(max_side, new_w)),
        max(min_side, min(max_side, new_h)),
    )


def prepare_decision_image_data_url(
    image_path: Path,
    *,
    max_bytes: int = 260_000,
    min_side: int = 256,
    max_side: int = 1568,
) -> str:
    """Encode an image as PNG/JPEG data URL honoring Clef byte caps and Jev side bounds."""
    if not image_path.is_file():
        raise DecisionError(f"Decision image file not found: {image_path}")
    raw_bytes = image_path.read_bytes()

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            rgb = _to_rgb(opened)
    except (UnidentifiedImageError, OSError, ValueError):
        mime = _guess_raw_mime(image_path, raw_bytes)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return f"data:{mime};base64,{b64}"

    target_w, target_h = _clamp_dimensions(rgb.width, rgb.height, min_side, max_side)
    if (target_w, target_h) != rgb.size:
        rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

    png_buf = io.BytesIO()
    rgb.save(png_buf, format="PNG", optimize=True)
    png_bytes = png_buf.getvalue()
    if len(png_bytes) <= max_bytes:
        b64 = base64.b64encode(png_bytes).decode("ascii")
        return f"data:image/png;base64,{b64}"

    work = rgb
    for _ in range(3):
        smallest_jpg: bytes | None = None
        for quality in (85, 75, 65, 55, 45):
            jpg_buf = io.BytesIO()
            work.save(jpg_buf, format="JPEG", quality=quality, optimize=True)
            candidate = jpg_buf.getvalue()
            smallest_jpg = candidate
            if len(candidate) <= max_bytes:
                b64 = base64.b64encode(candidate).decode("ascii")
                return f"data:image/jpeg;base64,{b64}"

        next_w = max(min_side, int(work.width * 0.75))
        next_h = max(min_side, int(work.height * 0.75))
        if (next_w, next_h) == work.size:
            assert smallest_jpg is not None
            b64 = base64.b64encode(smallest_jpg).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
        work = work.resize((next_w, next_h), Image.Resampling.LANCZOS)

    final_buf = io.BytesIO()
    work.save(final_buf, format="JPEG", quality=45, optimize=True)
    b64 = base64.b64encode(final_buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _normalize_decision_endpoint(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise DecisionError("Decision endpoint URL must not be empty.")
    parsed = urlparse(cleaned)
    host = (parsed.netloc or "").lower()
    path = parsed.path.rstrip("/")
    if path.endswith("/decisions") or path.endswith("/systemone"):
        return cleaned
    if "openrouter.ai" in host and path.endswith("/api/v1"):
        return f"{cleaned[:-7]}/api/alpha/decisions"
    if path.endswith("/api"):
        return f"{cleaned}/alpha/decisions"
    return f"{cleaned}/api/alpha/decisions"


def _derive_models_url(endpoint_url: str) -> str | None:
    parsed = urlparse(endpoint_url)
    host = (parsed.netloc or "").lower()
    if "api.typesafe.ai" in host or not parsed.scheme or not parsed.netloc:
        return None
    return f"{parsed.scheme}://{parsed.netloc}/api/v1/models?output_modalities=decisions"


def _build_multimodal_state(state: Any, data_url: str) -> list[Any]:
    image_part = {"type": "image_url", "image_url": {"url": data_url}}
    if isinstance(state, str):
        items: list[Any] = [state]
    elif isinstance(state, list):
        items = []
        for elem in state:
            if isinstance(elem, str):
                items.append(elem)
            elif isinstance(elem, dict) and elem.get("type") == "image_url":
                items.append(elem)
            else:
                items.append(json.dumps(elem))
    else:
        items = [json.dumps(state)]
    items.append(image_part)
    return items


def _parse_answer(
    q_key: str,
    raw_ans: Any,
) -> NoulAnswer | ChoiceAnswer | ScoreAnswer:
    if not isinstance(raw_ans, dict):
        raise DecisionError(f"Malformed answer for {q_key!r}: expected JSON object.")
    ans_type = raw_ans.get("type")
    if ans_type == "refusal":
        raise DecisionError(f"Decision model refused to answer question {q_key!r}.")

    conf_raw = raw_ans.get("confidence")
    confidence = float(conf_raw) if isinstance(conf_raw, (int, float)) else None

    if ans_type == "noul":
        prob_raw = raw_ans.get("noul")
        if prob_raw is None:
            prob_raw = raw_ans.get("probability")
        if not isinstance(prob_raw, (int, float)):
            raise DecisionError(f"Noul answer {q_key!r} missing numeric probability.")
        return NoulAnswer(probability=float(prob_raw), confidence=confidence)

    if ans_type == "choice":
        choice_val = raw_ans.get("choice")
        if not isinstance(choice_val, str) or not choice_val:
            raise DecisionError(f"Choice answer {q_key!r} missing 'choice' string.")
        probs_raw = raw_ans.get("probabilities")
        probs = (
            {str(k): float(v) for k, v in probs_raw.items() if isinstance(v, (int, float))}
            if isinstance(probs_raw, dict)
            else {}
        )
        return ChoiceAnswer(choice=choice_val, probabilities=probs, confidence=confidence)

    if ans_type == "score":
        score_raw = raw_ans.get("score")
        if not isinstance(score_raw, (int, float)):
            raise DecisionError(f"Score answer {q_key!r} missing numeric 'score'.")
        probs_raw = raw_ans.get("probabilities")
        probs = (
            {str(k): float(v) for k, v in probs_raw.items() if isinstance(v, (int, float))}
            if isinstance(probs_raw, dict)
            else {}
        )
        return ScoreAnswer(score=float(score_raw), probabilities=probs, confidence=confidence)

    raise DecisionError(f"Unsupported answer type {ans_type!r} for question {q_key!r}.")


class DecisionClient:
    """Synchronous HTTP client for OpenRouter Decisions API and compatible System One endpoints."""

    def __init__(
        self,
        base_url: str = "https://openrouter.ai/api/alpha/decisions",
        api_key: str = "",
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.endpoint_url = _normalize_decision_endpoint(base_url)
        self.models_url = _derive_models_url(self.endpoint_url)
        self._models_meta_cache: list[dict[str, Any]] | None = None
        headers: dict[str, str] = {}
        token = api_key.strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> DecisionClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def list_models_metadata(self) -> list[dict[str, Any]]:
        """Query the OpenRouter decision models catalog if supported by this endpoint."""
        if not self.models_url:
            raise DecisionError(
                f"Model discovery is not supported for endpoint {self.endpoint_url}."
            )
        try:
            resp = self._client.get(self.models_url)
        except httpx.HTTPError as exc:
            raise DecisionError(f"HTTP request to {self.models_url} failed: {exc}") from exc

        if resp.is_error:
            body_preview = resp.text[:400].strip()
            raise DecisionError(
                f"Decision models endpoint {self.models_url} returned HTTP {resp.status_code}: "
                f"{body_preview}"
            )
        try:
            data = resp.json()
        except ValueError as exc:
            raise DecisionError(f"Decision models endpoint returned invalid JSON: {exc}") from exc
        models = data.get("data") if isinstance(data, dict) else None
        if not isinstance(models, list):
            raise DecisionError("Decision models response missing 'data' list.")
        return [item for item in models if isinstance(item, dict)]

    def list_models(self) -> list[str]:
        """List decision model identifiers from the OpenRouter catalog."""
        return [str(item["id"]) for item in self.list_models_metadata() if "id" in item]

    def supports_vision(self, model: str) -> bool | None:
        """Return True/False if decision model metadata declares image input, else None."""
        target = model.strip()
        if not target:
            return None
        if self._models_meta_cache is None:
            try:
                self._models_meta_cache = self.list_models_metadata()
            except (DecisionError, ValueError):
                self._models_meta_cache = []
                return None
        for entry in self._models_meta_cache:
            if str(entry.get("id", "")).strip() == target:
                return model_supports_vision_from_metadata(entry)
        return None

    def decide(
        self,
        model: str,
        state: Any,
        questions: dict[str, dict[str, Any]],
        *,
        image_path: Path | None = None,
    ) -> DecisionResponse:
        """Evaluate state against typed questions (`noul`, `choice`, `score`)."""
        if not model.strip():
            raise DecisionError("Decision model identifier must not be empty.")
        if not questions:
            raise DecisionError("Decisions request requires at least one question.")

        final_state = state
        extra_headers: dict[str, str] = {}
        if image_path is not None:
            data_url = prepare_decision_image_data_url(image_path)
            final_state = _build_multimodal_state(state, data_url)
            if "api.typesafe.ai" in self.endpoint_url.lower():
                extra_headers["TypeSafe-Danger-Zone-Images"] = "true"

        payload = {
            "model": model,
            "state": final_state,
            "questions": questions,
        }
        try:
            resp = self._client.post(
                self.endpoint_url,
                json=payload,
                headers=extra_headers or None,
            )
        except httpx.HTTPError as exc:
            raise DecisionError(
                f"HTTP request to {self.endpoint_url} failed: {exc}"
            ) from exc

        if resp.is_error:
            body_preview = resp.text[:400].strip()
            raise DecisionError(
                f"Decision endpoint {self.endpoint_url} returned HTTP {resp.status_code}: "
                f"{body_preview}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise DecisionError(f"Decision endpoint returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise DecisionError(f"Expected JSON object from {self.endpoint_url}.")

        raw_answers = data.get("answers")
        if not isinstance(raw_answers, dict):
            raise DecisionError("Decisions response missing 'answers' object.")

        parsed_answers: dict[str, NoulAnswer | ChoiceAnswer | ScoreAnswer] = {}
        for q_key in questions:
            if q_key not in raw_answers:
                raise DecisionError(f"Decisions response missing answer for question {q_key!r}.")
            parsed_answers[q_key] = _parse_answer(q_key, raw_answers[q_key])

        provider_raw = data.get("provider")
        usage_raw = data.get("usage")
        return DecisionResponse(
            model=str(data.get("model") or model),
            provider=str(provider_raw) if isinstance(provider_raw, str) else None,
            answers=parsed_answers,
            usage=dict(usage_raw) if isinstance(usage_raw, dict) else {},
        )
