from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def test_guide_html_present():
    htmls = list(ROOT.glob("*.html"))
    assert len(htmls) > 0, "No HTML guide found"
    txt = htmls[0].read_text(encoding="utf-8", errors="ignore")
    assert "<html" in txt.lower() and len(txt) > 1000
