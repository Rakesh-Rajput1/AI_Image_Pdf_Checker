"""End-to-end test for FIELD-LEVEL AI text detection in PDF forms.

Builds a single PDF that mimics a form with mixed human and AI-generated
field values, then POSTs it to /analyze and verifies that:
  - Human-written fields (Name, Age, Email) are NOT flagged.
  - AI-written fields (Bio, Cover Letter) ARE flagged with high AI score.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

try:
    from fpdf import FPDF
except ImportError:
    print("Installing fpdf2...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "fpdf2", "--quiet", "--no-cache-dir"])
    from fpdf import FPDF

API_URL = "http://localhost:8000/analyze"

# Short human-written values (won't be classified — too short)
HUMAN_FIELDS = [
    ("Name", "John Doe"),
    ("Age", "32"),
    ("Email", "john@example.com"),
    ("City", "Mumbai"),
    ("Phone", "9876543210"),
]

# Long AI-written values (will be classified as AI)
AI_BIO = (
    "In conclusion, the implementation of sustainable practices within organizational "
    "frameworks represents a multifaceted challenge that requires a comprehensive "
    "approach. By leveraging cutting-edge technologies and fostering a culture of "
    "continuous improvement, organizations can effectively navigate the complexities "
    "of modern business environments and achieve their strategic objectives."
)

AI_COVER_LETTER = (
    "It is important to note that effective communication plays a pivotal role in "
    "fostering collaborative environments. Furthermore, by embracing a holistic "
    "approach, individuals and organizations alike can unlock unprecedented "
    "opportunities for growth and innovation. This comprehensive strategy ensures "
    "sustainable outcomes across diverse domains and stakeholder groups."
)

# A genuinely human-written long field
HUMAN_HOBBY = (
    "I love playing cricket on weekends with my college friends near the marine drive. "
    "Last sunday we got drenched in the rain and ate vada pav at the corner shop. "
    "It was super fun even though we lost the match by 4 wickets lol. My batting "
    "is okay but bowling is where i mess up most of the time."
)


def build_form_pdf() -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(20, 20, 20)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Job Application Form", ln=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", size=11)
    for k, v in HUMAN_FIELDS:
        pdf.cell(0, 7, f"{k}: {v}", ln=True)

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Hobby:", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, HUMAN_HOBBY)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Bio:", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, AI_BIO)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Cover Letter:", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, AI_COVER_LETTER)

    return bytes(pdf.output())


def main():
    pdf_bytes = build_form_pdf()
    out = Path(__file__).parent / "test_form.pdf"
    out.write_bytes(pdf_bytes)
    print(f"Built form PDF: {out} ({len(pdf_bytes)} bytes)")

    r = requests.post(
        API_URL,
        files={"file": ("test_form.pdf", pdf_bytes, "application/pdf")},
        timeout=180,
    )
    r.raise_for_status()
    data = r.json()

    print("\n" + "=" * 70)
    print("VERDICT:", data["verdict"]["label"],
          f"| AI={data['verdict']['ai_probability']*100:.1f}%",
          f"| confidence={data['verdict']['confidence']}")
    print("=" * 70)

    for p in data["page_results"]:
        ta = p.get("text_analysis", {}) or {}
        img_ai = (p.get("model_analysis") or {}).get("ai_score")
        print(f"\nPage {p['page']}:")
        print(f"  Image AI: {img_ai}")
        print(f"  Text AI:  {ta.get('ai_score')}  (chunks={ta.get('chunks_analyzed')})")
        if ta.get("skipped"):
            print(f"  Skipped: {ta['skipped']}")
        for chunk in ta.get("flagged_chunks", []):
            print(f"  ⚠ CHUNK {chunk['ai_score']*100:.0f}% AI: {chunk['snippet'][:100]}…")
        for fld in ta.get("flagged_fields", []):
            print(f"  ⚠ FIELD '{fld['key']}' = {fld['ai_score']*100:.0f}% AI: {fld['value'][:80]}…")

    # Acceptance check
    pg = data["page_results"][0]
    flagged_field_keys = {f["key"].lower() for f in (pg["text_analysis"].get("flagged_fields") or [])}

    print("\n" + "-" * 70)
    print("ACCEPTANCE CHECK")
    print("-" * 70)
    bio_flagged = "bio" in flagged_field_keys
    cover_flagged = "cover letter" in flagged_field_keys
    hobby_flagged = "hobby" in flagged_field_keys
    name_flagged = "name" in flagged_field_keys
    print(f"  Bio flagged as AI:          {'PASS' if bio_flagged else 'FAIL'}")
    print(f"  Cover Letter flagged as AI: {'PASS' if cover_flagged else 'FAIL'}")
    print(f"  Hobby NOT flagged (human):  {'PASS' if not hobby_flagged else 'FAIL'}")
    print(f"  Name NOT flagged (short):   {'PASS' if not name_flagged else 'FAIL'}")
    overall = bio_flagged and cover_flagged and not hobby_flagged and not name_flagged
    print(f"\nOVERALL: {'ALL PASS ✓' if overall else 'NEEDS WORK ✗'}")


if __name__ == "__main__":
    main()
