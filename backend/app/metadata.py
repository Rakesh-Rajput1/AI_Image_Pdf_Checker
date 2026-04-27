"""EXIF / metadata heuristics for spotting AI-generated images.

Many AI generators leave fingerprints:
  - Stable Diffusion / Automatic1111: PNG tEXt chunks "parameters", "Software"
  - ComfyUI: "prompt", "workflow"
  - DALL\u00b7E: "Software" containing "OpenAI" / "DALL"
  - Midjourney: filenames or XMP tags
  - Missing EXIF + uniform PNG often indicates synthetic origin
"""
from __future__ import annotations

import io
from typing import Any

import exifread
from PIL import Image

AI_SOFTWARE_KEYWORDS = [
    "stable diffusion", "automatic1111", "a1111", "comfyui", "invokeai",
    "midjourney", "dall", "openai", "firefly", "imagen", "leonardo",
    "novelai", "playground", "ideogram", "flux", "sdxl",
]

AI_PNG_KEY_HINTS = ["parameters", "prompt", "workflow", "negative_prompt", "sampler", "seed"]


def _scan_dict(d: dict[str, Any]) -> list[str]:
    hits: list[str] = []
    for k, v in d.items():
        s = f"{k}: {v}".lower()
        for kw in AI_SOFTWARE_KEYWORDS:
            if kw in s:
                hits.append(f"matched '{kw}' in {k}")
        for kw in AI_PNG_KEY_HINTS:
            if kw == k.lower() or f" {kw}" in f" {k.lower()}":
                hits.append(f"AI-tool metadata key: {k}")
    return hits


def analyze_image_metadata(image_bytes: bytes) -> dict:
    result: dict[str, Any] = {
        "format": None,
        "size": None,
        "has_exif": False,
        "exif_software": None,
        "png_text": {},
        "ai_indicators": [],
        "score": 0.0,  # 0..1, contribution of metadata to "AI" verdict
    }

    try:
        img = Image.open(io.BytesIO(image_bytes))
        result["format"] = img.format
        result["size"] = list(img.size)

        # PNG text chunks (Stable Diffusion etc.)
        if hasattr(img, "text") and img.text:
            result["png_text"] = {k: (v[:300] if isinstance(v, str) else str(v)[:300]) for k, v in img.text.items()}
            result["ai_indicators"].extend(_scan_dict(img.text))

        # Pillow EXIF
        try:
            exif = img.getexif()
            if exif and len(exif) > 0:
                result["has_exif"] = True
                # 305 = Software, 272 = Model, 271 = Make
                soft = exif.get(305)
                if soft:
                    result["exif_software"] = str(soft)
                    low = str(soft).lower()
                    for kw in AI_SOFTWARE_KEYWORDS:
                        if kw in low:
                            result["ai_indicators"].append(f"EXIF Software contains '{kw}'")
        except Exception:
            pass

        # exifread for richer tags
        try:
            tags = exifread.process_file(io.BytesIO(image_bytes), details=False)
            if tags:
                result["has_exif"] = True
                tag_dict = {k: str(v) for k, v in tags.items()}
                result["ai_indicators"].extend(_scan_dict(tag_dict))
        except Exception:
            pass

    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    # Heuristic score
    score = 0.0
    if result["ai_indicators"]:
        score = 0.95
    elif not result["has_exif"] and result["format"] == "PNG":
        # Camera photos are rarely PNG with no EXIF
        score = 0.35

    # Deduplicate
    result["ai_indicators"] = sorted(set(result["ai_indicators"]))
    result["score"] = round(score, 3)
    return result
