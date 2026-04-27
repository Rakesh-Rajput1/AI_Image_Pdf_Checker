"""End-to-end test: PDF with AI-written text and human text, verify detection."""
import io
import json
import sys
import requests
from pathlib import Path

# Build a real PDF using reportlab if available, otherwise use fpdf2 or pypdf
# Fallback: use pypdf to create a PDF with embedded text
try:
    from reportlab.pdfgen import canvas as rl_canvas
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False


AI_TEXT = """In conclusion, the implementation of sustainable practices within organizational frameworks represents a multifaceted challenge that requires a comprehensive approach. By leveraging cutting-edge technologies and fostering a culture of continuous improvement, organizations can effectively navigate the complexities of modern business environments while simultaneously contributing to broader societal goals.

Furthermore, the integration of advanced machine learning algorithms and natural language processing capabilities has revolutionized the way in which enterprises engage with their customers, optimize operational efficiency, and drive innovation across diverse industry verticals. The paradigm shift towards data-driven decision-making necessitates a robust technological infrastructure and a skilled workforce capable of harnessing the full potential of these transformative technologies.

It is imperative that stakeholders at all levels remain committed to these principles to ensure long-term viability and success. The multifaceted nature of this challenge underscores the importance of a holistic approach that encompasses all dimensions of organizational strategy and operations."""

HUMAN_TEXT = """yesterday i went to the market to buy some vegetables. the tomatoes were really expensive this week, like 3 dollars a kilo which is crazy. anyway i got some spinach and onions and made a quick stir fry for dinner. it wasnt amazing but it was fine.

my sister called in the evening and we talked for about an hour. she lives in another city now and we dont see each other that much anymore. she got a new dog last month, some kind of terrier mix. sounds cute."""


def build_pdf_with_fpdf(text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.set_margins(20, 20, 20)
    pdf.set_auto_page_break(auto=True, margin=20)
    for para in text.split("\n\n"):
        pdf.multi_cell(0, 6, para.strip())
        pdf.ln(4)
    return pdf.output()


def build_pdf_with_reportlab(text: str) -> bytes:
    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf)
    y = 750
    for para in text.split("\n\n"):
        words = para.strip().split()
        line = ""
        for word in words:
            test = (line + " " + word).strip()
            if len(test) > 85:
                c.drawString(40, y, line)
                y -= 15
                line = word
            else:
                line = test
        if line:
            c.drawString(40, y, line)
            y -= 20
        if y < 100:
            c.showPage()
            y = 750
    c.save()
    return buf.getvalue()


def test(label: str, pdf_bytes: bytes):
    print(f"\n{'='*60}")
    print(f"TEST: {label}")
    print(f"{'='*60}")
    r = requests.post(
        "http://localhost:8000/analyze",
        files={"file": (f"{label}.pdf", pdf_bytes, "application/pdf")},
        timeout=300,
    )
    if r.status_code != 200:
        print(f"ERROR: HTTP {r.status_code}: {r.text[:300]}")
        return

    d = r.json()
    print(f"VERDICT: {d['verdict']['label']} | AI={d['verdict']['ai_probability']*100:.1f}% | conf={d['verdict']['confidence']}")

    for pr in d.get("page_results", []):
        ta = pr.get("text_analysis", {})
        img = pr.get("model_analysis", {})
        print(f"\n  Page {pr['page']}:")
        print(f"    Image model → AI={img.get('ai_score', '?')}, Real={img.get('real_score', '?')}")
        print(f"    Text model  → AI={ta.get('ai_score')}, chunks={ta.get('chunks_analyzed')}, flagged={len(ta.get('flagged_chunks', []))}")
        if ta.get("skipped"):
            print(f"    [skipped: {ta['skipped']}]")
        for fc in ta.get("flagged_chunks", []):
            print(f"    ⚠ FLAGGED {fc['ai_score']*100:.0f}%: {fc['snippet'][:150]}...")


if __name__ == "__main__":
    if HAS_FPDF:
        print("Using fpdf2 to build PDFs")
        test("ai_written_text", build_pdf_with_fpdf(AI_TEXT))
        test("human_written_text", build_pdf_with_fpdf(HUMAN_TEXT))
    elif HAS_REPORTLAB:
        print("Using reportlab to build PDFs")
        test("ai_written_text", build_pdf_with_reportlab(AI_TEXT))
        test("human_written_text", build_pdf_with_reportlab(HUMAN_TEXT))
    else:
        print("Neither fpdf2 nor reportlab installed. Installing fpdf2...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "fpdf2", "-q"])
        from fpdf import FPDF
        HAS_FPDF = True
        test("ai_written_text", build_pdf_with_fpdf(AI_TEXT))
        test("human_written_text", build_pdf_with_fpdf(HUMAN_TEXT))
