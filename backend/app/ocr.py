"""OCR fallback for scanned PDFs using Tesseract.

PyMuPDF can only extract embedded text. Many real-world PDFs (forms,
scans, voter-IDs) are pure images with no text layer — they need OCR.

This module:
  - Auto-locates the tesseract binary (env var, common Windows paths)
  - Returns "" (empty string) if tesseract is unavailable, never raises
  - Caller decides whether to skip or warn
"""
from __future__ import annotations

import io
import logging
import os
import shutil
from pathlib import Path

from .config import settings

logger = logging.getLogger(__name__)

_TESSERACT_AVAILABLE: bool | None = None
_TESSERACT_CMD: str | None = None


def _locate_tesseract() -> str | None:
    """Find the tesseract executable. Returns absolute path or None."""
    # 1. Explicit override via env / settings
    if settings.tesseract_path and Path(settings.tesseract_path).exists():
        return settings.tesseract_path
    # 2. On PATH
    found = shutil.which("tesseract")
    if found:
        return found
    # 3. Common Windows install locations
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Tesseract-OCR\tesseract.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def is_available() -> bool:
    global _TESSERACT_AVAILABLE, _TESSERACT_CMD
    if _TESSERACT_AVAILABLE is not None:
        return _TESSERACT_AVAILABLE
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        _TESSERACT_AVAILABLE = False
        return False
    cmd = _locate_tesseract()
    if not cmd:
        _TESSERACT_AVAILABLE = False
        return False
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = cmd
    _TESSERACT_CMD = cmd
    _TESSERACT_AVAILABLE = True
    logger.info("Tesseract OCR available at %s", cmd)
    return True


def ocr_image_bytes(image_bytes: bytes) -> str:
    """Run OCR on a PNG/JPEG image. Returns extracted text (may be empty)."""
    if not is_available():
        return ""
    try:
        from PIL import Image
        import pytesseract
        img = Image.open(io.BytesIO(image_bytes))
        # Tesseract works best on grayscale images for printed text
        if img.mode != "L":
            img = img.convert("L")
        text = pytesseract.image_to_string(img, lang="eng")
        return text or ""
    except Exception as exc:
        logger.warning("OCR failed: %s", exc)
        return ""
