"""Test OCR fallback: build a scanned-style PDF (image-only, no text layer)
containing AI-generated text, then verify the backend OCRs it and detects AI.
"""
from __future__ import annotations
import io
from pathlib import Path
import requests
from PIL import Image, ImageDraw, ImageFont
import fitz

API_URL = "http://localhost:8000/analyze"

AI_PARAGRAPH = (
    "In conclusion, the implementation of sustainable practices within "
    "organizational frameworks represents a multifaceted challenge that "
    "requires a comprehensive approach. By leveraging cutting-edge "
    "technologies and fostering a culture of continuous improvement, "
    "organizations can effectively navigate the complexities of modern "
    "business environments and achieve their strategic objectives."
)


def render_text_to_image(text: str, width: int = 1200, height: int = 1600) -> bytes:
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except Exception:
        font = ImageFont.load_default()

    # Word-wrap manually
    words = text.split()
    lines, current = [], ""
    for w in words:
        test = (current + " " + w).strip()
        if draw.textlength(test, font=font) > width - 80:
            lines.append(current)
            current = w
        else:
            current = test
    if current:
        lines.append(current)

    y = 80
    for ln in lines:
        draw.text((40, y), ln, fill="black", font=font)
        y += 40

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_scanned_pdf(text: str) -> bytes:
    img_bytes = render_text_to_image(text)
    img = Image.open(io.BytesIO(img_bytes))
    doc = fitz.open()
    page = doc.new_page(width=img.width / 2, height=img.height / 2)  # 2x DPI -> half pt size
    page.insert_image(page.rect, stream=img_bytes)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def main():
    pdf_bytes = build_scanned_pdf(AI_PARAGRAPH)
    out = Path(__file__).parent / "test_scanned.pdf"
    out.write_bytes(pdf_bytes)
    print(f"Built scanned PDF: {out} ({len(pdf_bytes)} bytes)")

    # Verify it has NO embedded text
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    embedded = doc.load_page(0).get_text("text")
    print(f"Embedded text length: {len(embedded.strip())} (should be ~0)")

    r = requests.post(
        API_URL,
        files={"file": ("test_scanned.pdf", pdf_bytes, "application/pdf")},
        timeout=240,
    )
    r.raise_for_status()
    data = r.json()

    print("\n" + "=" * 70)
    print("VERDICT:", data["verdict"]["label"],
          f"| AI={data['verdict']['ai_probability']*100:.1f}%",
          f"| confidence={data['verdict']['confidence']}")
    print("=" * 70)

    pg = data["page_results"][0]
    ta = pg["text_analysis"] or {}
    print(f"\nPage 1:")
    print(f"  Text source: {ta.get('text_source')}")
    print(f"  Text AI:     {ta.get('ai_score')}  (chunks={ta.get('chunks_analyzed')})")
    if ta.get("skipped"):
        print(f"  Skipped:     {ta['skipped']}")
    for chunk in ta.get("flagged_chunks", []):
        print(f"  ⚠ CHUNK {chunk['ai_score']*100:.0f}% AI: {chunk['snippet'][:120]}…")

    print("\n" + "-" * 70)
    print("ACCEPTANCE CHECK")
    print("-" * 70)
    src_ok = ta.get("text_source") == "ocr"
    ai_ok = (ta.get("ai_score") or 0) >= 0.5
    print(f"  Text source is OCR:        {'PASS' if src_ok else 'FAIL'}")
    print(f"  AI score >= 50%:           {'PASS' if ai_ok else 'FAIL'}")
    print(f"\nOVERALL: {'ALL PASS ✓' if src_ok and ai_ok else 'NEEDS WORK ✗'}")


if __name__ == "__main__":
    main()
