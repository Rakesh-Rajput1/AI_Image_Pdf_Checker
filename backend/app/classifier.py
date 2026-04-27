"""AI-image classifier.

Uses the Hugging Face Inference API over HTTP so we don't need a working local
torch installation (avoids Windows / Python 3.14 DLL issues).

Set HF_TOKEN in .env for higher rate limits. Public models work without a token
but are rate-limited.
"""
from __future__ import annotations

import io
import logging
from typing import Any

import requests
from PIL import Image

from .config import settings

logger = logging.getLogger(__name__)

_last_error: str | None = None


def model_status() -> dict:
    return {
        "model_id": settings.hf_model_id,
        "mode": "huggingface-inference-api",
        "has_token": bool(settings.hf_token),
        "last_error": _last_error,
    }


# Label normalization: different models name the AI class differently.
_AI_LABEL_KEYWORDS = {
    "ai", "fake", "generated", "synthetic", "sdxl", "stable",
    "diffusion", "artificial", "gan", "midjourney",
}
_REAL_LABEL_KEYWORDS = {"real", "human", "natural", "photo", "authentic", "genuine"}


def _classify_label(label: str) -> str:
    low = label.lower()
    if any(k in low for k in _AI_LABEL_KEYWORDS):
        return "ai"
    if any(k in low for k in _REAL_LABEL_KEYWORDS):
        return "real"
    return "unknown"


def _normalize_image(image_bytes: bytes) -> bytes:
    """Re-encode to JPEG so the inference endpoint always gets a clean image."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # Cap the long side at 1024 px to keep API requests small/fast
    max_side = 1024
    if max(img.size) > max_side:
        ratio = max_side / max(img.size)
        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
        img = img.resize(new_size, Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _hf_infer(image_bytes: bytes) -> list[dict]:
    """Call HF Inference API. Returns list of {label, score} dicts.

    Tries the new router endpoint first, falls back to the legacy one.
    """
    global _last_error

    endpoints = [
        f"https://router.huggingface.co/hf-inference/models/{settings.hf_model_id}",
        f"https://api-inference.huggingface.co/models/{settings.hf_model_id}",
    ]
    headers_base = {"Content-Type": "application/octet-stream"}
    if settings.hf_token:
        headers_base["Authorization"] = f"Bearer {settings.hf_token}"

    last_err: str | None = None
    for url in endpoints:
        for attempt in range(2):
            try:
                params = {"wait_for_model": "true"} if attempt == 1 else None
                r = requests.post(
                    url,
                    headers=headers_base,
                    data=image_bytes,
                    params=params,
                    timeout=120 if attempt == 1 else 60,
                )
            except requests.RequestException as exc:
                last_err = f"network: {exc}"
                continue

            if r.status_code == 200:
                _last_error = None
                data = r.json()
                if isinstance(data, list):
                    return data
                if isinstance(data, dict) and "error" in data:
                    last_err = f"api: {data['error']}"
                    continue
                last_err = f"unexpected response: {str(data)[:200]}"
                continue

            if r.status_code in (503, 524) and attempt == 0:
                # Retry with wait_for_model
                continue

            last_err = f"HTTP {r.status_code} at {url.split('/')[2]}: {r.text[:200]}"
            break  # try next endpoint

    _last_error = last_err or "unknown HF inference error"
    if not settings.hf_token and "404" in (_last_error or ""):
        _last_error = (
            "HF Inference API requires a free token. "
            "Get one at https://huggingface.co/settings/tokens "
            "then set HF_TOKEN=hf_xxx in backend/.env and restart the server. "
            f"(underlying: {last_err})"
        )
    raise RuntimeError(_last_error)


def classify_image(image_bytes: bytes) -> dict:
    """Return {ai_score, real_score, verdict, raw} for one image."""
    try:
        normalized = _normalize_image(image_bytes)
    except Exception as exc:  # noqa: BLE001
        return {
            "ai_score": None,
            "real_score": None,
            "verdict": "unavailable",
            "raw": [],
            "error": f"image decode failed: {exc}",
        }

    try:
        raw = _hf_infer(normalized)
    except Exception as exc:  # noqa: BLE001
        return {
            "ai_score": None,
            "real_score": None,
            "verdict": "unavailable",
            "raw": [],
            "error": str(exc),
        }

    ai_score = 0.0
    real_score = 0.0
    for item in raw:
        if not isinstance(item, dict) or "label" not in item or "score" not in item:
            continue
        kind = _classify_label(item["label"])
        if kind == "ai":
            ai_score = max(ai_score, float(item["score"]))
        elif kind == "real":
            real_score = max(real_score, float(item["score"]))

    if ai_score == 0.0 and real_score == 0.0 and raw:
        # Binary models with non-standard labels: assume index 0 is AI by score
        top = max(raw, key=lambda x: x.get("score", 0))
        low = top.get("label", "").lower()
        if any(k in low for k in ("0", "ai", "fake", "synthetic", "label_0")):
            ai_score = float(top["score"])
        else:
            real_score = float(top["score"])

    verdict = "ai" if ai_score >= real_score else "real"
    return {
        "ai_score": round(ai_score, 4),
        "real_score": round(real_score, 4),
        "verdict": verdict,
        "raw": raw,
    }
