"""PDF analysis: metadata + per-page rendering for the image classifier."""
from __future__ import annotations

import io
import logging
from typing import Any

from pypdf import PdfReader

from .config import settings

logger = logging.getLogger(__name__)

AI_PDF_PRODUCER_KEYWORDS = [
    "chatgpt", "openai", "gpt-", "claude", "anthropic", "gemini", "bard",
    "midjourney", "stable diffusion", "dall", "canva ai", "copilot",
    "notion ai", "jasper", "writer.com", "sudowrite",
]


def analyze_pdf_metadata(pdf_bytes: bytes) -> dict:
    result: dict[str, Any] = {
        "pages": 0,
        "metadata": {},
        "ai_indicators": [],
        "score": 0.0,
    }
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        result["pages"] = len(reader.pages)
        meta = reader.metadata or {}
        flat = {}
        for k, v in meta.items():
            try:
                flat[str(k)] = str(v)
            except Exception:
                pass
        result["metadata"] = flat

        joined = " ".join(f"{k}={v}" for k, v in flat.items()).lower()
        for kw in AI_PDF_PRODUCER_KEYWORDS:
            if kw in joined:
                result["ai_indicators"].append(f"PDF metadata mentions '{kw}'")
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    if result["ai_indicators"]:
        result["score"] = 0.85
    result["ai_indicators"] = sorted(set(result["ai_indicators"]))
    return result


def render_pdf_pages(pdf_bytes: bytes, max_pages: int | None = None) -> list[bytes]:
    """Render PDF pages to PNG bytes using PyMuPDF (no external dependency)."""
    try:
        import fitz  # PyMuPDF
    except Exception:
        logger.warning("PyMuPDF not available")
        return []

    limit = max_pages if max_pages is not None else settings.pdf_max_pages
    out: list[bytes] = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        logger.warning("PyMuPDF open failed: %s", exc)
        return []

    try:
        page_count = doc.page_count
        end = page_count if not limit or limit <= 0 else min(limit, page_count)
        # ~150 DPI: matrix scale = 150/72 ≈ 2.08
        mat = fitz.Matrix(2.0, 2.0)
        for i in range(end):
            try:
                page = doc.load_page(i)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                out.append(pix.tobytes("png"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("PyMuPDF render page %d failed: %s", i, exc)
    finally:
        doc.close()
    return out
