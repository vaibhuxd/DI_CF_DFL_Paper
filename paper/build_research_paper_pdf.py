"""
Builds a publication-quality IEEE double-column PDF (paper/research_paper.pdf)
directly from paper/manuscript_complete.md + 300-DPI figures in paper/figures/,
protecting all LaTeX math for crisp KaTeX typesetting via headless Edge Chromium.
"""
import base64
import os
import re
import subprocess
import markdown


EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def embed_figures_as_base64(md_text: str, base_dir: str) -> str:
    def repl(match):
        alt = match.group(1)
        rel_path = match.group(2)
        full_path = os.path.join(base_dir, rel_path)
        if not os.path.exists(full_path):
            return match.group(0)
        b64 = base64.b64encode(open(full_path, "rb").read()).decode("ascii")
        plain_alt = alt.replace("$", "").replace("\\", "").replace('"', "&quot;")
        fig_label = alt.split(":", 1)[0]
        fig_desc = alt.split(":", 1)[1] if ":" in alt else ""
        return (
            f'\n<figure class="full-span">\n'
            f'  <img src="data:image/png;base64,{b64}" alt="{plain_alt}" />\n'
            f'  <figcaption><strong>{fig_label}:</strong>{fig_desc}</figcaption>\n'
            f'</figure>\n'
        )
    return re.sub(r"!\[([^\]]+)\]\(([^)]+)\)", repl, md_text)


def md_to_html_preserving_math(md_text: str) -> str:
    """Protects $$...$$ and $...$ math expressions from Markdown mangling."""
    math_blocks = []

    def save_display(m):
        idx = len(math_blocks)
        expr = m.group(1).strip()
        # Extract optional \tag{N} for clean display
        math_blocks.append(("display", expr))
        return f"\n<div class='math-display'>@@MATH_{idx}@@</div>\n"

    def save_inline(m):
        idx = len(math_blocks)
        math_blocks.append(("inline", m.group(1)))
        return f"@@MATH_{idx}@@"

    # Protect display math $$...$$ first (multi-line allowed)
    protected = re.sub(r"\$\$(.*?)\$\$", save_display, md_text, flags=re.S)
    # Protect inline math $...$ (do not match escaped \$)
    protected = re.sub(r"(?<!\\)\$([^\$\n]+?)(?<!\\)\$", save_inline, protected)
    # Replace escaped \$ with literal $
    protected = protected.replace(r"\$", "$")

    html = markdown.markdown(
        protected,
        extensions=["tables", "fenced_code", "sane_lists"],
    )

    for idx, (kind, expr) in enumerate(math_blocks):
        token = f"@@MATH_{idx}@@"
        if kind == "display":
            html = html.replace(token, f"$${expr}$$")
        else:
            html = html.replace(token, f"${expr}$")
    return html


def build_research_paper_pdf():
    base_dir = os.path.abspath("paper")
    md_path = os.path.join(base_dir, "manuscript_complete.md")
    raw_md = open(md_path, encoding="utf-8").read()

    # Split top header (Title + Author block + Abstract + Keywords) from body so top spans full width
    parts = raw_md.split("\n---\n")
    # parts[0] = Title + Author block, parts[1] = Abstract, parts[2] = Keywords, parts[3:] = Body sections
    header_md = parts[0]
    abstract_md = parts[1]
    keywords_md = parts[2]
    body_md = "\n\n".join(parts[3:])

    # Clean title extraction
    title_match = re.search(r"^#\s+(.+)$", header_md, flags=re.M)
    title_text = title_match.group(1).strip() if title_match else "Research Paper"
    meta_lines = [ln.strip() for ln in header_md.splitlines() if ln.strip() and not ln.strip().startswith("#")]

    abs_clean = re.sub(r"^##\s+Abstract\s*", "", abstract_md.strip())
    kw_clean = re.sub(r"^##\s+Keywords\s*", "", keywords_md.strip())

    # Convert figures and markdown
    body_with_figs = embed_figures_as_base64(body_md, base_dir)
    abs_html = md_to_html_preserving_math(abs_clean)
    body_html = md_to_html_preserving_math(body_with_figs)

    # Wrap every <table> in a full-span container so wide multi-column tables never clip in 2-col layout
    body_html = body_html.replace("<table>", '<div class="table-wrap full-span"><table>')
    body_html = body_html.replace("</table>", "</table></div>")

    # Style Theorem / Proposition / Proof paragraphs nicely
    body_html = re.sub(
        r"<p><strong>(Theorem \d+[^<]*|Proposition \d+[^<]*)</strong>",
        r'<p class="theorem-block"><strong>\1</strong>',
        body_html,
    )
    body_html = re.sub(
        r"<p><em>Proof\.</em>",
        r'<p class="proof-block"><em>Proof.</em>',
        body_html,
    )

    # Format IEEE-like Roman numeral section headings for <h2>
    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
             "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII"]
    sec_counter = {"n": 0}

    def roman_h2(m):
        txt = m.group(1)
        # Strip leading "1. " etc.
        clean = re.sub(r"^\d+\.\s+", "", txt)
        if clean.lower() in ("references", "acknowledgments"):
            return f'<h2 class="sec-unnumbered">{clean.upper()}</h2>'
        idx = sec_counter["n"]
        sec_counter["n"] += 1
        num = roman[idx] if idx < len(roman) else str(idx + 1)
        return f"<h2>{num}. {clean.upper()}</h2>"

    body_html = re.sub(r"<h2>([^<]+)</h2>", roman_h2, body_html)

    # Make References section cleanly styled
    body_html = body_html.replace(
        '<h2 class="sec-unnumbered">REFERENCES</h2>',
        '<div class="references-section"><h2 class="sec-unnumbered">REFERENCES</h2>',
    )
    body_html = body_html.replace(
        "<h2>XV. SUPPLEMENTARY MATERIALS",
        '</div><h2 class="full-span-h2">SUPPLEMENTARY MATERIALS',
    )
    # Fallback if section numbering differed
    if '<div class="references-section">' in body_html and '</div><h2 class="full-span-h2">' not in body_html:
        body_html = re.sub(
            r"<h2>([A-Z]+\.\s+SUPPLEMENTARY MATERIALS[^<]*)</h2>",
            r'</div><h2 class="full-span-h2">\1</h2>',
            body_html,
        )

    meta_html = "".join(
        f'<div class="meta-line">{md_to_html_preserving_math(ln).replace("<p>", "").replace("</p>", "")}</div>'
        for ln in meta_lines
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title_text}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
  @page {{
    size: A4 portrait;
    margin: 16mm 14mm 18mm 14mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 9pt;
      color: #222;
    }}
  }}
  @page :first {{
    @bottom-center {{ content: "1"; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.0pt;
    line-height: 1.36;
    color: #111;
    margin: 0;
    padding: 0;
  }}
  .title-header {{
    text-align: center;
    margin-bottom: 10pt;
    padding-bottom: 8pt;
    border-bottom: 1.2pt solid #1a1a1a;
  }}
  .title-header h1 {{
    font-size: 16.5pt;
    line-height: 1.22;
    font-weight: 700;
    margin: 0 0 8pt 0;
    color: #000;
  }}
  .meta-line {{
    font-size: 8.8pt;
    line-height: 1.35;
    color: #222;
    margin: 1.5pt 0;
  }}
  .abstract-box {{
    background: #f8f9fb;
    border-left: 2.5pt solid #005b96;
    padding: 8pt 11pt;
    margin: 8pt 0 6pt 0;
    text-align: justify;
    font-size: 8.7pt;
    line-height: 1.35;
  }}
  .abstract-box .abs-label {{
    font-weight: 700;
    font-style: italic;
    color: #003d66;
  }}
  .keywords-line {{
    font-size: 8.4pt;
    margin: 4pt 0 11pt 0;
    padding-bottom: 6pt;
    border-bottom: 0.6pt solid #bbb;
    color: #222;
  }}
  .keywords-line strong {{
    font-style: italic;
    color: #003d66;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 6.2mm;
    text-align: justify;
    hyphens: auto;
  }}
  .full-span, .full-span-h2 {{
    column-span: all;
  }}
  h2 {{
    font-size: 9.8pt;
    font-weight: 700;
    text-align: center;
    letter-spacing: 0.35pt;
    margin: 11pt 0 5pt 0;
    padding-bottom: 2pt;
    border-bottom: 0.5pt solid #ccc;
    color: #002b4d;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.1pt;
    font-weight: 700;
    font-style: italic;
    margin: 8pt 0 3pt 0;
    color: #111;
    break-after: avoid;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 5.5pt 0;
  }}
  ul, ol {{
    margin: 3pt 0 6pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 2.5pt;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.0pt;
    background: #f1f3f5;
    padding: 0.5pt 2pt;
    border-radius: 2pt;
  }}
  .math-display {{
    margin: 4.5pt 0;
    text-align: center;
    max-width: 100%;
    overflow-x: visible;
    break-inside: avoid;
  }}
  .katex {{ font-size: 0.94em; }}
  .katex-display {{
    margin: 3.5pt 0 !important;
    font-size: 0.87em;
    max-width: 100%;
  }}
  .katex-display > .katex {{
    max-width: 100%;
  }}
  .theorem-block {{
    background: #f4f8fc;
    border-left: 2.2pt solid #0072B2;
    padding: 5.5pt 8pt;
    margin: 6pt 0;
    break-inside: avoid;
  }}
  .proof-block {{
    border-left: 1.2pt solid #888;
    padding: 3pt 8pt;
    margin: 4pt 0 7pt 0;
    font-size: 8.7pt;
  }}
  figure.full-span {{
    column-span: all;
    margin: 9pt 0 10pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure.full-span img {{
    max-width: 97%;
    height: auto;
    border: 0.4pt solid #ddd;
    padding: 2pt;
    background: #fff;
  }}
  figcaption {{
    font-size: 8.2pt;
    color: #222;
    margin-top: 3.5pt;
    text-align: left;
    padding: 0 8pt;
    line-height: 1.3;
  }}
  .table-wrap {{
    column-span: all;
    margin: 8pt 0 10pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.45pt;
    line-height: 1.26;
    margin: 0 auto;
  }}
  thead tr {{
    border-top: 1.3pt solid #111;
    border-bottom: 0.8pt solid #111;
    background: #f5f7fa;
  }}
  tbody tr:last-child {{
    border-bottom: 1.3pt solid #111;
  }}
  tbody tr:nth-child(even) {{
    background: #fbfcfd;
  }}
  th, td {{
    padding: 3.0pt 3.5pt;
    text-align: center;
    vertical-align: middle;
  }}
  th:first-child, td:first-child {{
    text-align: left;
    font-weight: 500;
  }}
  .references-section p {{
    font-size: 7.7pt;
    line-height: 1.28;
    padding-left: 14pt;
    text-indent: -14pt;
    margin-bottom: 3pt;
    text-align: left;
    word-break: break-word;
  }}
  a {{
    color: #005b96;
    text-decoration: none;
  }}
</style>
</head>
<body>

<div class="title-header">
  <h1>{title_text}</h1>
  {meta_html}
</div>

<div class="abstract-box">
  <span class="abs-label">Abstract—</span>{abs_html.replace("<p>", "").replace("</p>", "<br><br>").rstrip("<br>")}
</div>

<div class="keywords-line">
  <strong>Index Terms—</strong>{kw_clean}
</div>

<div class="two-col">
  {body_html}
</div>

<script>
  document.addEventListener("DOMContentLoaded", function() {{
    if (typeof renderMathInElement === "function") {{
      renderMathInElement(document.body, {{
        delimiters: [
          {{left: "$$", right: "$$", display: true}},
          {{left: "$", right: "$", display: false}}
        ],
        throwOnError: false,
        strict: false
      }});
    }}
  }});
</script>
</body>
</html>
"""

    html_path = os.path.join(base_dir, "research_paper.html")
    pdf_path = os.path.join(base_dir, "research_paper.pdf")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(full_html)

    file_url = "file:///" + html_path.replace("\\", "/")
    cmd = [
        EDGE_EXE,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--virtual-time-budget=12000",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(pdf_path):
        raise RuntimeError(f"Edge PDF build failed ({res.returncode}): {res.stderr}")
    print(f"Built {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")


if __name__ == "__main__":
    build_research_paper_pdf()
