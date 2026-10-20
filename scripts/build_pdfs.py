"""Export the final report to PDF.

    python scripts/build_pdfs.py

reports/final_report.md -> reports/final_report.pdf (Markdown -> print HTML -> headless Chrome).
Requires Google Chrome. The slides are exported separately (reports/presentation.pdf).
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import markdown

from bist_harness.settings import PROJECT_ROOT

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REPORTS = PROJECT_ROOT / "reports"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.45; color: #0b0b0b; background: #ffffff; }
h1 { font-size: 20pt; margin: 0 0 6pt; color: #0b0b0b; }
h2 { font-size: 14pt; margin: 16pt 0 6pt; border-bottom: 1px solid #e4e3df; padding-bottom: 3pt;
     break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #f4f3f0; border-left: 3px solid #52514e;
             color: #52514e; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 6pt 0 10pt;
        break-inside: avoid; }
th, td { border: 1px solid #e4e3df; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f4f3f0; }
pre { font-family: Menlo, "DejaVu Sans Mono", monospace; font-size: 7.6pt; line-height: 1.25;
      background: #f7f7f5; padding: 6pt; border: 1px solid #e4e3df; white-space: pre;
      break-inside: avoid; overflow: hidden; }
code { font-family: Menlo, monospace; font-size: 8.8pt; }
img { max-width: 100%; display: block; margin: 6pt auto 4pt; break-inside: avoid; }
img + em, p > img { break-inside: avoid; }
p > em:only-child { display: block; text-align: center; font-size: 9pt; color: #52514e;
                    margin-top: -2pt; }
hr { border: none; border-top: 1px solid #e4e3df; margin: 10pt 0; }
"""


def report_html(md_path: Path) -> str:
    body = markdown.markdown(md_path.read_text(encoding="utf-8"),
                             extensions=["tables", "fenced_code", "sane_lists"])
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{md_path.stem}</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")


def chrome_pdf(html: str, out: Path, base_dir: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=base_dir, delete=False,
                                     encoding="utf-8") as fh:
        fh.write(html)
        tmp = Path(fh.name)
    try:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out}", tmp.as_uri()], check=True,
                       capture_output=True, timeout=180)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    report = REPORTS / "final_report.md"
    chrome_pdf(report_html(report), REPORTS / "final_report.pdf", REPORTS)
    print("wrote", REPORTS / "final_report.pdf")


if __name__ == "__main__":
    main()
