"""AI text detector via HuggingFace Inference API.

Extracts embedded text from PDF pages using PyMuPDF (no OCR needed for
most PDFs — they already have a text layer) and classifies whether each
paragraph was AI-written.

Model: Hello-SimpleAI/chatgpt-detector-roberta
  - Binary classifier: ChatGPT vs Human
  - 512 token context window (~350-400 words per chunk)
  - Input JSON: {"inputs": "plain text"}
  - Output: [[{"label": "ChatGPT", "score": 0.99}, {"label": "Human", ...}]]
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

import requests

from .config import settings

logger = logging.getLogger(__name__)

# RoBERTa has 512-token limit. 1 token ≈ 4 chars. 400 tokens ≈ 1600 chars.
_MAX_CHUNK_CHARS = 1200
_MIN_CHUNK_CHARS = 50      # skip headers / labels / single lines
_MAX_CHUNKS_PER_PAGE = 6   # cap API calls per page

# Field-level (Key: Value) detection
_MIN_FIELD_VALUE_CHARS = 60   # values shorter than this can't be reliably classified
_MAX_FIELDS_PER_PAGE = 8      # cap API calls per page for fields
_FIELD_LINE_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 _/\-]{1,40}?)\s*[:\-–]\s+(.+?)\s*$"
)
# Same key pattern but with no value on the line — value is on following line(s)
_FIELD_LABEL_ONLY_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9 _/\-]{1,40}?)\s*[:\-–]\s*$"
)

_AI_TEXT_LABEL_KEYWORDS = {"chatgpt", "gpt", "ai", "generated", "fake", "machine", "bot"}


def _normalize_text(text: str) -> str:
    """Collapse PDF hard line-wraps (single \n) into spaces while keeping real
    paragraph breaks (blank line = double \n). This restores natural sentence
    flow for the language model, which otherwise scores line-wrapped text poorly.
    """
    # Protect real paragraph breaks by replacing them with a sentinel
    text = re.sub(r"\n{2,}", "\x00", text)
    # Collapse soft line-wraps (single newline inside a paragraph) to space
    text = text.replace("\n", " ")
    # Restore paragraph breaks
    text = text.replace("\x00", "\n\n")
    # Collapse multiple spaces
    text = re.sub(r"  +", " ", text)
    return text.strip()


def _split_into_chunks(text: str) -> list[str]:
    """Split text into paragraph-based chunks sized for the model."""
    text = _normalize_text(text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n{2,}", text) if p.strip()]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) < _MIN_CHUNK_CHARS:
            continue
        if len(current) + len(para) + 2 <= _MAX_CHUNK_CHARS:
            current = (current + "\n\n" + para).strip() if current else para
        else:
            if current:
                chunks.append(current)
            current = para[:_MAX_CHUNK_CHARS]
    if current:
        chunks.append(current)
    return chunks[:_MAX_CHUNKS_PER_PAGE]


def _hf_text_infer(text: str) -> list[dict]:
    """POST text to HF Inference API, returns [{label, score}, ...]."""
    model_id = settings.hf_text_model_id
    endpoints = [
        f"https://router.huggingface.co/hf-inference/models/{model_id}",
        f"https://api-inference.huggingface.co/models/{model_id}",
    ]
    headers = {"Content-Type": "application/json"}
    if settings.hf_token:
        headers["Authorization"] = f"Bearer {settings.hf_token}"
    payload = json.dumps({"inputs": text})

    for url in endpoints:
        for attempt in range(2):
            try:
                params = {"wait_for_model": "true"} if attempt == 1 else None
                r = requests.post(url, headers=headers, data=payload,
                                  params=params, timeout=60)
            except requests.RequestException as exc:
                logger.warning("Text API request failed: %s", exc)
                continue

            if r.status_code == 200:
                data = r.json()
                # HF text classification returns [[{label, score}, ...]]
                if isinstance(data, list) and data:
                    inner = data[0]
                    if isinstance(inner, list):
                        return inner
                    if isinstance(inner, dict):
                        return data  # type: ignore[return-value]
                logger.warning("Unexpected text API response: %s", str(data)[:200])
                return []

            if r.status_code in (503, 524) and attempt == 0:
                continue

            logger.warning("Text API HTTP %d from %s", r.status_code, url.split("/")[2])
            break

    return []


def _ai_score_from_labels(labels: list[dict]) -> float:
    """Extract AI probability from label/score pairs."""
    for item in labels:
        lbl = item.get("label", "").lower()
        if any(k in lbl for k in _AI_TEXT_LABEL_KEYWORDS):
            return float(item.get("score", 0.0))
    # Fallback: the label that is NOT human/real
    for item in labels:
        lbl = item.get("label", "").lower()
        if not any(k in lbl for k in ("human", "real", "genuine")):
            return float(item.get("score", 0.0))
    return 0.0


def extract_all_page_texts(pdf_bytes: bytes, max_pages: int = 5) -> list[str]:
    """Extract embedded text from PDF pages using PyMuPDF (opened once)."""
    try:
        import fitz
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        end = min(max_pages, doc.page_count) if max_pages > 0 else doc.page_count
        return [doc.load_page(i).get_text("text") for i in range(end)]
    except Exception as exc:
        logger.warning("Text extraction from PDF failed: %s", exc)
        return []


def _extract_key_value_fields(text: str) -> list[dict]:
    """Detect "Key: Value" or "Key - Value" structured fields in the page text.

    Joins continuation lines (lines that don't themselves look like a new field)
    onto the previous field's value so multi-line bios/descriptions stay intact.
    Returns: [{"key": str, "value": str}]
    """
    fields: list[dict] = []
    current: dict | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            current = None
            continue
        # Inline pattern: "Key: value text..."
        m = _FIELD_LINE_RE.match(line)
        if m:
            key = m.group(1).strip()
            value = m.group(2).strip()
            if len(key.split()) <= 5:
                current = {"key": key, "value": value}
                fields.append(current)
                continue
        # Label-only pattern: "Key:" — next line(s) hold the value
        m2 = _FIELD_LABEL_ONLY_RE.match(line)
        if m2:
            key = m2.group(1).strip()
            if len(key.split()) <= 5:
                current = {"key": key, "value": ""}
                fields.append(current)
                continue
        # Continuation line — append to previous field's value if any
        if current is not None:
            current["value"] = (current["value"] + " " + line.strip()).strip()
    return [f for f in fields if f["value"]]


def _analyze_fields(fields: list[dict]) -> list[dict]:
    """Run AI classifier on each field whose value is long enough.

    Returns flagged fields sorted by ai_score desc:
        [{"key": str, "value": str, "ai_score": float}]
    Short values are silently skipped (cannot classify reliably).
    """
    if not fields:
        return []
    candidates = [f for f in fields if len(f["value"]) >= _MIN_FIELD_VALUE_CHARS]
    candidates = candidates[:_MAX_FIELDS_PER_PAGE]
    flagged: list[dict] = []
    for f in candidates:
        raw = _hf_text_infer(f["value"])
        if not raw:
            continue
        ai_score = _ai_score_from_labels(raw)
        if ai_score >= 0.5:
            flagged.append({
                "key": f["key"],
                "value": f["value"][:300] + ("…" if len(f["value"]) > 300 else ""),
                "ai_score": round(ai_score, 4),
            })
    flagged.sort(key=lambda x: x["ai_score"], reverse=True)
    return flagged


def analyze_text_for_ai(text: str) -> dict[str, Any]:
    """Analyse extracted text and return AI score + flagged snippets + flagged fields.

    Returns:
        {
            "ai_score": float | None,           # max AI score across chunks/fields
            "chunks_analyzed": int,
            "flagged_chunks": [{"snippet": str, "ai_score": float}],
            "flagged_fields": [{"key": str, "value": str, "ai_score": float}],
            "skipped"?: str,
            "error"?: str,
        }
    """
    clean = text.strip() if text else ""

    # Always provide a short excerpt so the UI can show what was extracted
    excerpt = (clean[:400] + ("…" if len(clean) > 400 else "")) if clean else ""

    # Field-level extraction works even when the page is mostly a form
    fields = _extract_key_value_fields(clean)
    flagged_fields = _analyze_fields(fields)

    if len(clean) < _MIN_CHUNK_CHARS:
        result: dict[str, Any] = {
            "ai_score": None,
            "chunks_analyzed": 0,
            "flagged_chunks": [],
            "flagged_fields": flagged_fields,
            "text_excerpt": excerpt,
            "text_length": len(clean),
        }
        if flagged_fields:
            result["ai_score"] = max(f["ai_score"] for f in flagged_fields)
        else:
            result["skipped"] = "not enough text on this page"
        return result

    chunks = _split_into_chunks(clean)
    if not chunks:
        result = {
            "ai_score": (max(f["ai_score"] for f in flagged_fields) if flagged_fields else None),
            "chunks_analyzed": 0,
            "flagged_chunks": [],
            "flagged_fields": flagged_fields,
            "text_excerpt": excerpt,
            "text_length": len(clean),
        }
        if not flagged_fields:
            result["skipped"] = "no paragraphs long enough to analyze"
        return result

    results = []
    for chunk in chunks:
        raw = _hf_text_infer(chunk)
        if not raw:
            continue
        ai_score = _ai_score_from_labels(raw)
        results.append({
            "snippet": chunk[:300] + ("…" if len(chunk) > 300 else ""),
            "ai_score": round(ai_score, 4),
        })

    if not results and not flagged_fields:
        return {
            "ai_score": None,
            "chunks_analyzed": 0,
            "flagged_chunks": [],
            "flagged_fields": [],
            "text_excerpt": excerpt,
            "text_length": len(clean),
            "error": "all API calls failed",
        }

    chunk_max = max((r["ai_score"] for r in results), default=0.0)
    field_max = max((f["ai_score"] for f in flagged_fields), default=0.0)
    max_ai = max(chunk_max, field_max)
    flagged = sorted(
        [r for r in results if r["ai_score"] >= 0.5],
        key=lambda x: x["ai_score"],
        reverse=True,
    )
    # Most-AI-leaning chunk for transparency even when nothing crosses 50%
    top_chunk = max(results, key=lambda x: x["ai_score"]) if results else None

    return {
        "ai_score": round(max_ai, 4),
        "chunks_analyzed": len(results),
        "flagged_chunks": flagged,
        "flagged_fields": flagged_fields,
        "text_excerpt": excerpt,
        "text_length": len(clean),
        "top_chunk": top_chunk,
    }
