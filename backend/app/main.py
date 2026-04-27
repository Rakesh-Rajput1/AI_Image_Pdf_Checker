"""FastAPI app: /analyze endpoint accepts an image or PDF and returns a verdict."""
from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .classifier import classify_image, model_status
from .config import settings
from .metadata import analyze_image_metadata
from .ocr import is_available as ocr_available, ocr_image_bytes
from .pdf_utils import analyze_pdf_metadata, render_pdf_pages
from .text_analyzer import analyze_text_for_ai, extract_all_page_texts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("aidetect")

app = FastAPI(title="AI Content Detector", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

IMAGE_MIME = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "image/tiff"}
PDF_MIME = {"application/pdf"}


def _combined_verdict(
    metadata_score: float,
    model_ai_score: float | None,
    text_ai_score: float | None = None,
) -> dict[str, Any]:
    """Combine heuristic metadata score, image model, and text model probabilities."""
    # Merge image and text model scores: take the higher signal
    effective_model: float | None = None
    if model_ai_score is not None and text_ai_score is not None:
        effective_model = max(model_ai_score, text_ai_score)
    elif model_ai_score is not None:
        effective_model = model_ai_score
    elif text_ai_score is not None:
        effective_model = text_ai_score

    if effective_model is None:
        ai_prob = metadata_score
        confidence = "low" if metadata_score < 0.5 else "medium"
    else:
        # Metadata overrides when it fires with high confidence
        ai_prob = max(effective_model, metadata_score) if metadata_score >= 0.8 else (
            0.7 * effective_model + 0.3 * metadata_score
        )
        if ai_prob >= 0.85 or ai_prob <= 0.15:
            confidence = "high"
        elif ai_prob >= 0.65 or ai_prob <= 0.35:
            confidence = "medium"
        else:
            confidence = "low"

    label = "AI-generated" if ai_prob >= 0.5 else "Likely human / real"
    return {
        "ai_probability": round(float(ai_prob), 4),
        "label": label,
        "confidence": confidence,
    }


@app.get("/")
def root() -> dict:
    return {"service": "AI Content Detector", "status": "ok"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": model_status()}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    size_mb = len(data) / (1024 * 1024)
    if size_mb > settings.max_upload_mb:
        raise HTTPException(413, f"File too large ({size_mb:.1f} MB > {settings.max_upload_mb} MB)")

    ctype = (file.content_type or "").lower()
    name = (file.filename or "").lower()

    is_pdf = ctype in PDF_MIME or name.endswith(".pdf")
    is_image = ctype in IMAGE_MIME or any(name.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"))

    if not (is_pdf or is_image):
        raise HTTPException(415, f"Unsupported file type: {ctype or name}")

    if is_image:
        meta = analyze_image_metadata(data)
        cls = classify_image(data)
        verdict = _combined_verdict(meta["score"], cls.get("ai_score"))
        return {
            "kind": "image",
            "filename": file.filename,
            "size_bytes": len(data),
            "verdict": verdict,
            "metadata_analysis": meta,
            "model_analysis": cls,
        }

    # PDF
    pdf_meta = analyze_pdf_metadata(data)
    page_images = render_pdf_pages(data)
    page_texts = extract_all_page_texts(data, settings.pdf_max_pages)

    page_results: list[dict] = []
    max_image_ai = 0.0
    max_text_ai = 0.0

    for idx, img_bytes in enumerate(page_images, start=1):
        # Image-based AI detection
        cls = classify_image(img_bytes)
        if cls.get("ai_score") is not None:
            max_image_ai = max(max_image_ai, cls["ai_score"])

        # Text-based AI detection — try embedded text first, fall back to OCR
        page_text = page_texts[idx - 1] if idx - 1 < len(page_texts) else ""
        text_source = "embedded" if len(page_text.strip()) >= 80 else None
        if text_source is None and ocr_available():
            ocr_text = ocr_image_bytes(img_bytes)
            if len(ocr_text.strip()) >= 80:
                page_text = ocr_text
                text_source = "ocr"

        text_cls = analyze_text_for_ai(page_text)
        text_cls["text_source"] = text_source or ("none" if not ocr_available() else "ocr_empty")
        if text_cls.get("ai_score") is not None:
            max_text_ai = max(max_text_ai, text_cls["ai_score"])

        page_results.append({
            "page": idx,
            "model_analysis": cls,
            "text_analysis": text_cls,
        })

    model_score = max_image_ai if page_results else None
    text_score = max_text_ai if max_text_ai > 0 else None
    verdict = _combined_verdict(pdf_meta["score"], model_score, text_score)

    return {
        "kind": "pdf",
        "filename": file.filename,
        "size_bytes": len(data),
        "verdict": verdict,
        "metadata_analysis": pdf_meta,
        "pages_analyzed": len(page_results),
        "page_results": page_results,
        "note": None if page_images else "PDF page rendering unavailable (PyMuPDF not installed). Run: pip install pymupdf",
    }
