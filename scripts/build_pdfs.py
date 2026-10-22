"""Export the final report to PDF.

    python scripts/build_pdfs.py

reports/final_report.md -> reports/final_report.pdf (Markdown -> print HTML -> headless Chrome).
Everything above the first `---` rule becomes the cover page. The contents page gets page numbers
from a first render when `pdftotext` (poppler) is installed. Requires Google Chrome. The slides
are exported separately (reports/presentation.pdf).
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

from bist_harness.settings import PROJECT_ROOT

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REPORTS = PROJECT_ROOT / "reports"
RUNNING_TITLE = "Integrated BIST 100 Agentic Financial Analytics Harness · Final Technical Report"
FONTS = ("https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;"
         "0,8..60,600;1,8..60,400&family=IBM+Plex+Sans:wght@400;500;600;700"
         "&family=JetBrains+Mono:wght@500&display=block")

CSS = """
:root { --ink: #1c2433; --navy: #13213b; --accent: #b4561a; --muted: #5a6475;
        --rule: #d9d4ca; --tint: #f5f2ec; }
@page { size: A4; margin: 22mm 20mm 20mm 20mm;
  @top-left { content: "__RUNNING__"; font: 500 7.5pt 'IBM Plex Sans', sans-serif;
              color: #8a8f99; vertical-align: bottom; padding-bottom: 4mm; }
  @bottom-right { content: counter(page); font: 600 8.5pt 'IBM Plex Sans', sans-serif;
                  color: var(--navy); }
  @bottom-left { content: "CSE-481 Engineering Economics · Akdeniz University";
                 font: 400 7.5pt 'IBM Plex Sans', sans-serif; color: #8a8f99; } }
@page :first { margin: 0; @top-left { content: none; } @bottom-right { content: none; }
               @bottom-left { content: none; } }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Source Serif 4', Charter, Georgia, serif; font-size: 10.4pt;
       line-height: 1.5; color: var(--ink); background: #ffffff; hyphens: auto;
       font-variant-numeric: lining-nums; }
h1, h2, h3, th, .cover, .toc, figcaption, .caption { font-family: 'IBM Plex Sans', sans-serif;
       text-align: left; hyphens: manual; }
p, li { orphans: 3; widows: 3; }
h2 { font-size: 15pt; font-weight: 600; color: var(--navy); margin: 22pt 0 8pt;
     padding-top: 6pt; border-top: 1.2pt solid var(--navy); break-after: avoid; }
h3 { font-size: 11.5pt; font-weight: 600; color: var(--navy); margin: 14pt 0 5pt;
     break-after: avoid; }
strong { font-weight: 600; }
code { font-family: 'JetBrains Mono', Menlo, monospace; font-size: 8.4pt; color: #3d4757;
       background: var(--tint); padding: 0.5pt 2.5pt; border-radius: 2pt; }
ul, ol { padding-left: 16pt; } li { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; font-family: 'IBM Plex Sans', sans-serif;
        font-size: 8.4pt; line-height: 1.35; margin: 4pt 0 14pt; break-inside: avoid;
        border-top: 1.2pt solid var(--navy); border-bottom: 1.2pt solid var(--navy); }
th { font-weight: 600; color: var(--navy); text-align: left; padding: 5pt 6pt;
     border-bottom: 0.7pt solid var(--navy); vertical-align: bottom; }
td { padding: 4pt 6pt; border-bottom: 0.4pt solid var(--rule); vertical-align: top;
     text-align: left; }
tr:last-child td { border-bottom: none; }
tbody tr:nth-child(even) td { background: #faf8f4; }
img { max-width: 100%; display: block; margin: 10pt auto 4pt; break-inside: avoid; }
p:has(> img) { break-inside: avoid; break-after: avoid; margin: 0; }
.caption { font-size: 8.4pt; line-height: 1.4; color: var(--muted); margin: 2pt 0 14pt; }
.caption.table { color: var(--navy); font-weight: 500; margin: 12pt 0 0; break-after: avoid; }
.caption b { color: var(--navy); font-weight: 600; }
h2#abstract { border-top: none; margin-top: 0; padding-top: 0; }
.abstract { background: var(--tint); border-left: 3pt solid var(--accent); padding: 12pt 16pt;
            margin-bottom: 14pt; }
.abstract p:last-child { margin-bottom: 0; }
.cover { height: 297mm; position: relative; break-after: page; color: #f5f2ec;
         background: linear-gradient(160deg, #13213b 0%, #1c3157 100%); padding: 34mm 24mm 0; }
.cover .band { position: absolute; right: 0; top: 0; width: 46mm; height: 297mm;
               background: linear-gradient(180deg, #e8742a 0%, #c2551a 100%); }
.cover .eyebrow { font: 500 8.5pt 'JetBrains Mono', monospace; letter-spacing: 1.6pt;
                  text-transform: uppercase; color: #f09a5b; margin: 0 0 18mm; }
.cover h1 { font-size: 32pt; line-height: 1.08; font-weight: 700; margin: 0 0 6mm; width: 130mm;
            letter-spacing: -0.3pt; }
.cover .kind { font-size: 15pt; font-weight: 500; color: #c9d3e3; margin: 0 0 30mm; }
.cover .meta { width: 125mm; border-top: 0.8pt solid #3a4c6e; }
.cover .meta div { display: flex; padding: 7pt 0; border-bottom: 0.8pt solid #3a4c6e;
                   font-size: 9.5pt; }
.cover .meta span:first-child { width: 34mm; color: #9fb0c9; text-transform: uppercase;
                                font-size: 7.5pt; letter-spacing: 1pt; padding-top: 2pt; }
.cover .note { position: absolute; left: 24mm; bottom: 22mm; width: 125mm; font-size: 8pt;
               line-height: 1.5; color: #9fb0c9; }
.abstract-page, .toc { break-after: page; }
.toc h2 { border-top: none; margin-top: 0; padding-top: 0; font-size: 20pt; margin-bottom: 14pt; }
.toc ol { list-style: none; padding: 0; margin: 0; font-size: 10.5pt; }
.toc li { display: flex; align-items: baseline; padding: 5pt 0;
          border-bottom: 0.4pt solid var(--rule); }
.toc li.sub { padding-left: 14pt; font-size: 9.5pt; color: var(--muted); border-bottom: none;
              padding-top: 2pt; padding-bottom: 2pt; }
.toc .title { flex: 1; } .toc .page { font-weight: 600; color: var(--navy); }
""".replace("__RUNNING__", RUNNING_TITLE)


def _cover(front_md: str) -> str:
    """Turn the Markdown front matter (title, kind, course line, **Label:** value lines, note)."""
    lines = [ln.strip() for ln in front_md.strip().splitlines() if ln.strip()]
    title = lines[0].lstrip("# ")
    meta, note, kind, course = [], [], "", ""
    for ln in lines[1:]:
        if ln.startswith(">"):
            note.append(ln.lstrip("> "))
        elif m := re.fullmatch(r"\*\*(.+?):\*\*\s*(.+)", ln):
            meta.append((m.group(1), m.group(2)))
        elif ln.startswith("**"):
            kind = ln.strip("*")
        else:
            course = ln
    rows = "".join(f"<div><span>{html.escape(k)}</span><span>{html.escape(v)}</span></div>"
                   for k, v in meta)
    return (f"<section class='cover'><div class='band'></div>"
            f"<p class='eyebrow'>{html.escape(course)}</p><h1>{html.escape(title)}</h1>"
            f"<p class='kind'>{html.escape(kind)}</p><div class='meta'>{rows}</div>"
            f"<p class='note'>{html.escape(' '.join(note))}</p></section>")


def _captions(body: str) -> str:
    """Italic-only paragraphs are captions; 'Table N.' captions sit above their table."""
    def repl(m: re.Match) -> str:
        text = m.group(1)
        kind = "table" if text.startswith("Table") else "figure"
        text = re.sub(r"^((?:Table|Figure) \d+\.)", r"<b>\1</b>", text)
        return f"<p class='caption {kind}'>{text}</p>"
    return re.sub(r"<p><em>((?:Table|Figure) \d+\..*?)</em></p>", repl, body, flags=re.S)


def _abstract(body: str) -> str:
    """Wrap the Abstract section (up to the next h2) in a tinted box."""
    return re.sub(r"(<h2 id=\"abstract\">Abstract</h2>)(.*?)(?=<h2)",
                  r"\1<div class='abstract'>\2</div>", body, count=1, flags=re.S)


def _toc(tokens: list[dict], pages: dict[str, int]) -> str:
    items = []
    for t in tokens[0]["children"] if tokens and tokens[0]["level"] == 1 else tokens:
        if t["name"] == "Abstract":
            continue
        page = pages.get(t["name"], "")
        items.append(f"<li><span class='title'>{html.escape(t['name'])}</span>"
                     f"<span class='page'>{page}</span></li>")
        for c in t["children"]:
            items.append(f"<li class='sub'><span class='title'>{html.escape(c['name'])}</span>"
                         f"<span class='page'>{pages.get(c['name'], '')}</span></li>")
    return f"<nav class='toc'><h2>Contents</h2><ol>{''.join(items)}</ol></nav>"


def report_html(md_path: Path, pages: dict[str, int] | None = None) -> tuple[str, list[str]]:
    """Return the print HTML and the heading names (for page lookup)."""
    front, body_md = md_path.read_text(encoding="utf-8").split("\n---\n", 1)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "toc"])
    body = _abstract(_captions(md.convert(body_md)))
    tokens = md.toc_tokens
    # cover, then the abstract on its own page, then the contents page, then the body
    abstract, rest = re.split(r"(?=<h2 id=\"1-introduction\")", body, maxsplit=1)
    doc = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
           f"<title>{md_path.stem}</title><link rel='stylesheet' href='{FONTS}'>"
           f"<style>{CSS}</style></head><body>{_cover(front)}"
           f"<section class='abstract-page'>{abstract}</section>"
           f"{_toc(tokens, pages or {})}{rest}</body></html>")
    names = [t["name"] for t in tokens] + [c["name"] for t in tokens for c in t["children"]]
    return doc, names


def chrome_pdf(doc: str, out: Path, base_dir: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=base_dir, delete=False,
                                     encoding="utf-8") as fh:
        fh.write(doc)
        tmp = Path(fh.name)
    try:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=10000", f"--print-to-pdf={out}", tmp.as_uri()],
                       check=True, capture_output=True, timeout=180)
    finally:
        tmp.unlink(missing_ok=True)


def heading_pages(pdf: Path, names: list[str]) -> dict[str, int]:
    """Find the page on which each heading first appears (after cover, abstract and contents)."""
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], check=True,
                          capture_output=True, text=True).stdout
    pages = text.split("\f")
    found = {}
    for name in names:
        for i, page in enumerate(pages[3:], start=4):
            if any(line.strip() == name for line in page.splitlines()):
                found[name] = i
                break
    return found


def main() -> None:
    report = REPORTS / "final_report.md"
    out = REPORTS / "final_report.pdf"
    doc, names = report_html(report)
    chrome_pdf(doc, out, REPORTS)
    if shutil.which("pdftotext"):
        doc, _ = report_html(report, heading_pages(out, names))
        chrome_pdf(doc, out, REPORTS)
    print("wrote", out)


if __name__ == "__main__":
    main()
