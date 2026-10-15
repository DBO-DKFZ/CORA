"""
Render source texts from reader study JSONs as PNG images or PDF files.

Reads all group_*.json files from INPUT_DIR, renders each source text as a
styled document and writes to INPUT_DIR/group_XX/case_YY_source_Z.{png,pdf}.
"""

import argparse
import base64
import json
import random
import re
from pathlib import Path

import fitz  # pymupdf
import markdown as md_lib
import weasyprint
from PIL import Image
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_DIR = Path("./reader_studies/dermatology/materials/de")
# Where the MinerU-converted corpora live; figures referenced by a source text
# are resolved by basename against */**/vlm/images/ under this root.
CORPUS_ROOT = Path("./Data")

DOC_MARK_PALETTE = [
    "#f7f0b9",  # yellow
    "#c9e1fd",  # blue
    "#cfebd4",  # green
    "#fde1be",  # orange
    "#e4c8ed",  # purple
    "#beeaee",  # teal
    "#f4c9cf",  # pink
    "#e1d4de",  # mauve
]
GROUP         = None   # e.g. "group_06", "06", or "6"; None → all groups
CASE          = None         # e.g. 3; None → all cases in the group
PRUNE         = False        # delete orphaned source files
FONT_STYLE    = "latex"      # "latex" (CMU Serif) | "journal" (Times New Roman + Arial headings)
LANG          = "en"         # language of the source texts, for table hyphenation ("de" for the German derma study)
SAVE_HTML     = False        # also write standalone .html files
OUTPUT_FORMAT = "pdf"        # "pdf" | "png"

_FONT_STYLES = {
    # LaTeX default: CMU Serif everywhere, tighter line-height, smaller body
    "latex": {
        "body_font":    "'CMU Serif', 'Computer Modern', Georgia, serif",
        "heading_font": "'CMU Serif', 'Computer Modern', Georgia, serif",
        "font_size":    "20px",
        "line_height":  "1.6",
        "heading_extra_css": """\
  h2 { font-size: 1.25em; font-weight: bold; margin-bottom: 0.4em; }
  h3 { font-size: 1.08em; font-weight: bold; font-style: italic; }""",
    },
    # Traditional journal (Nature/Science): Times New Roman body, sans-serif headings
    "journal": {
        "body_font":    "'Times New Roman', Times, serif",
        "heading_font": "'Arial Narrow', Arial, sans-serif",
        "font_size":    "12px",
        "line_height":  "1.6",
        "heading_extra_css": """\
  h2 { font-size: 1.15em; font-weight: bold; text-transform: uppercase; letter-spacing: 0.04em; }
  h3 { font-size: 1.0em; font-weight: bold; }""",
    },
}

# ── Template ──────────────────────────────────────────────────────────────────
_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page { size: __PAGE_SIZE__; margin: __PAGE_MARGIN__; }
  __HTML_LAYOUT_CSS__
  body {
    font-family: __BODY_FONT__;
    font-size: __FONT_SIZE__;
    line-height: __LINE_HEIGHT__;
    color: #1a1a1a;
    background: __BACKGROUND_COLOR__;
    text-align: justify;
    hyphens: auto;
    __BODY_LAYOUT_CSS__
  }
  h1, h2, h3 {
    font-family: __HEADING_FONT__;
    color: #2c2c2c;
    margin-top: 1.6em;
  }
  body > :first-child { margin-top: 0 !important; }
  p:first-child { margin-top: 0; }
  __HEADING_EXTRA_CSS__
  ul, ol { padding-left: 1.8em; }
  li { margin-bottom: 3px; }
  li::marker { color: #888; }
  p { margin: 0.75em 0; }
  hr { display: none; }
  /* keep a wide figure inside the page box and off a page break; cap its height
     so a tall figure can't take over a whole page of the source */
  img { max-width: 100%; max-height: 110mm; width: auto; height: auto; object-fit: contain;
        display: block; margin: 0.6em auto;
        break-inside: avoid; page-break-inside: avoid; }
  table { width: 100%; border-collapse: collapse; font-size: 0.8em; overflow-wrap: break-word; }
  table.wide { font-size: 0.6em; }
  th, td { border: 1px solid #ccc; padding: 2px 3px; text-align: left; vertical-align: top; }
  th { background: #f0f0f0; font-weight: 600; }
  mark { background: __MARK_COLOR__; color: inherit; padding: 1px 0; border-radius: 2px; }
  strong { color: #111; }
  em { color: #555; }
</style>
</head>
<body>
__BODY__
</body>
</html>"""



# ── Inline LaTeX → Unicode ──────────────────────────────────────────────────
# The source texts contain inline math in $...$ delimiters (e.g. "$-50^{\circ}
# \mathrm{C}$"). Python-Markdown + WeasyPrint have no math support, so without
# this pass the raw LaTeX would render verbatim. We convert the inline math that
# actually occurs in the corpus to Unicode (Greek letters, relations, degree/
# prime, super/subscripts, \mathrm wrappers, spacing/escapes).
_LATEX_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι",
    "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π",
    "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
_LATEX_SYMBOLS = {
    "geq": "≥", "ge": "≥", "leq": "≤", "le": "≤", "neq": "≠", "ne": "≠",
    "approx": "≈", "equiv": "≡", "sim": "∼", "propto": "∝", "pm": "±",
    "mp": "∓", "times": "×", "cdot": "·", "div": "÷", "circ": "°", "deg": "°",
    "prime": "′", "to": "→", "rightarrow": "→", "leftarrow": "←",
    "Rightarrow": "⇒", "infty": "∞", "partial": "∂", "ldots": "…", "cdots": "⋯",
}
_LATEX_SUP = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶",
    "7": "⁷", "8": "⁸", "9": "⁹", "+": "⁺", "-": "⁻", "−": "⁻", "=": "⁼",
    "(": "⁽", ")": "⁾", "n": "ⁿ", "i": "ⁱ",
}
_LATEX_SUB = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆",
    "7": "₇", "8": "₈", "9": "₉", "+": "₊", "-": "₋", "−": "₋", "=": "₌",
    "(": "₍", ")": "₎",
}
_LATEX_FRAC = {
    ("1", "2"): "½", ("1", "4"): "¼", ("3", "4"): "¾", ("1", "3"): "⅓",
    ("2", "3"): "⅔",
}
_LATEX_GREEK_CHARS = "".join(_LATEX_GREEK.values())


def _to_script(content: str, table: dict) -> str:
    """Map each char of a super/subscript group via `table`. If any char can't be
    mapped, return the content unchanged (faithful fallback). Already-raised glyphs
    (°, ′, ″) pass through, so e.g. ^{\\circ} → °."""
    out = []
    for ch in content:
        if ch in table:
            out.append(table[ch])
        elif ch in ("°", "′", "″"):
            out.append(ch)
        else:
            return content
    return "".join(out)


def _latex_math_to_unicode(s: str) -> str:
    """Convert the body of one inline-math span (without the $ delimiters)."""
    def _frac(m):
        a, b = m.group(1), m.group(2)
        return _LATEX_FRAC.get((a, b), f"{a}⁄{b}")
    s = re.sub(r'\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}', _frac, s)
    # named commands → symbol/greek (unknown commands, incl. \mathrm, left intact).
    # Done BEFORE stripping wrappers so a control word stays delimited by the next
    # backslash: "\kappa\mathrm{B}" → "κ\mathrm{B}" (not the bogus command "\kappaB").
    s = re.sub(r'\\([a-zA-Z]+)', lambda m: _LATEX_SYMBOLS.get(m.group(1)) or _LATEX_GREEK.get(m.group(1)) or m.group(0), s)
    # text/upright wrappers → inner content
    s = re.sub(r'\\(?:mathrm|mathbf|mathit|mathsf|mathbb|text|operatorname)\s*\{([^{}]*)\}', r'\1', s)
    # super/subscripts (braced form first, then single-char)
    s = re.sub(r'\^\{([^{}]*)\}', lambda m: _to_script(m.group(1), _LATEX_SUP), s)
    s = re.sub(r'\^(\S)',         lambda m: _to_script(m.group(1), _LATEX_SUP), s)
    s = re.sub(r'_\{([^{}]*)\}',  lambda m: _to_script(m.group(1), _LATEX_SUB), s)
    s = re.sub(r'_(\S)',          lambda m: _to_script(m.group(1), _LATEX_SUB), s)
    # spacing commands
    s = (s.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ").replace("\\!", "")
          .replace("\\quad", "  ").replace("\\qquad", "    ").replace("\\ ", " "))
    # escaped specials
    for esc, lit in (("\\%", "%"), ("\\&", "&"), ("\\$", "$"), ("\\#", "#"),
                     ("\\_", "_"), ("\\{", "{"), ("\\}", "}")):
        s = s.replace(esc, lit)
    s = re.sub(r'[{}]', '', s)
    # LaTeX ignores inter-token whitespace: collapse spaces around Greek letters
    # so "\kappa \mathrm{B}" → "κB", "\gamma 1" → "γ1" (relations like "≥ 126" keep spacing)
    s = re.sub(r'(?<=[A-Za-z0-9%s])\s+(?=[%s])' % (re.escape(_LATEX_GREEK_CHARS), re.escape(_LATEX_GREEK_CHARS)), '', s)
    s = re.sub(r'(?<=[%s])\s+(?=[A-Za-z0-9])' % re.escape(_LATEX_GREEK_CHARS), '', s)
    s = re.sub(r' {2,}', ' ', s)
    return s.strip()


def _render_inline_latex(text: str) -> str:
    """Replace every inline $...$ math span in `text` with its Unicode rendering."""
    return re.sub(r'\$([^$\n]+)\$', lambda m: _latex_math_to_unicode(m.group(1)), text)


_FLOWCHART_DETAILS_RE = re.compile(
    r'<details>\s*<summary>flowchart</summary>\s*```mermaid\n.*?```\s*</details>',
    re.DOTALL,
)
_IMAGE_RE = re.compile(r'!\[([^\]]*)\]\(([^)]*)\)')

_IMAGE_EXT_MIME = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png", ".webp": "image/webp",
}

_image_index: dict[str, Path] | None = None


def _strip_flowchart_blocks(text: str) -> str:
    """MinerU transcribes algorithm figures into a Mermaid diagram wrapped in
    <details><summary>flowchart</summary>...</details>. There is no Mermaid
    renderer in the markdown->WeasyPrint path, so left in place it renders as
    raw, unreadable Mermaid syntax. Drop it: the figure itself is shown to
    the reader as the original image instead (see _embed_images), which is
    the faithful source rather than a lossy re-rendering of it.
    """
    return _FLOWCHART_DETAILS_RE.sub('', text)


def _build_image_index(corpus_root: Path) -> dict[str, Path]:
    """Map image basename -> absolute path for every MinerU-extracted figure.

    Source texts reference figures by a path relative to their own vlm/
    directory ("images/<sha>.jpg"), but a citation in the group JSON carries
    only document_id and text, not the document's location on disk. MinerU
    names images by content hash, so the basename is unique corpus-wide and
    is enough to resolve them without threading paths through the earlier
    pipeline stages.
    """
    index: dict[str, Path] = {}
    for path in corpus_root.glob("*/**/vlm/images/*"):
        if path.suffix.lower() in _IMAGE_EXT_MIME:
            index.setdefault(path.name, path)
    return index


def _embed_images(text: str, corpus_root: Path) -> str:
    """Inline each referenced figure as a base64 data URI.

    WeasyPrint is handed an HTML string with no base_url, so a relative
    "images/..." src can never resolve; embedding also keeps the rendered
    PDF (and any standalone HTML) self-contained. A reference that can't be
    resolved is dropped rather than left to render as a broken image.
    """
    global _image_index
    if _image_index is None:
        _image_index = _build_image_index(corpus_root)

    def _replace(m: re.Match) -> str:
        alt, src = m.group(1), m.group(2)
        path = _image_index.get(Path(src).name)
        if path is None or not path.is_file():
            return ''
        mime = _IMAGE_EXT_MIME.get(path.suffix.lower())
        if mime is None:
            return ''
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'![{alt}](data:{mime};base64,{b64})'

    return _IMAGE_RE.sub(_replace, text)


_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.S | re.I)
_ROW_RE   = re.compile(r"<tr\b.*?(?:</tr>|(?=<tr\b)|$)", re.S | re.I)
_CELL_RE  = re.compile(r"<t[dh]\b([^>]*)>", re.I)
_COLSPAN_RE = re.compile(r'colspan\s*=\s*["\']?(\d+)', re.I)
WIDE_TABLE_COLS = 9


def _tag_tables(html: str, lang: str) -> str:
    """Give every table a lang attribute so WeasyPrint hyphenates its cells
    (without it hyphens: auto is a no-op and a long word sets the column's
    minimum width, pushing wide tables off the page), and tag tables with
    >= WIDE_TABLE_COLS columns as class="wide" so the CSS can shrink their font."""
    def _ncols(table: str) -> int:
        return max((sum(int(c.group(1)) if (c := _COLSPAN_RE.search(attrs)) else 1
                        for attrs in _CELL_RE.findall(row))
                    for row in _ROW_RE.findall(table)), default=0)

    def _replace(m: re.Match) -> str:
        table = m.group(0)
        attrs = f' lang="{lang}"' + (' class="wide"' if _ncols(table) >= WIDE_TABLE_COLS else '')
        return re.sub(r"^<table\b", f"<table{attrs}", table, count=1, flags=re.I)

    return _TABLE_RE.sub(_replace, html)


def _build_html(text: str, doc_id: int, font_style: str = "latex", mark_color: str = "#fff176",
                is_pdf: bool = False, corpus_root: Path = CORPUS_ROOT, lang: str = LANG) -> str:
    cleaned = _strip_flowchart_blocks(text)
    cleaned = _embed_images(cleaned, corpus_root)
    cleaned = _render_inline_latex(cleaned)
    body_html = _tag_tables(md_lib.markdown(cleaned, extensions=["extra"]), lang)
    fs = _FONT_STYLES.get(font_style, _FONT_STYLES["latex"])
    if is_pdf:
        html_layout = "html { margin: 0; padding: 0; width: 210mm; }"
        body_layout = "margin: 0; width: 210mm; box-sizing: border-box; padding: 1cm 1.2cm;"
        page_size    = "A4"
        page_margin  = "0"
    else:
        html_layout = "html { width: 210mm; }"
        body_layout = "margin: 0; width: 210mm; box-sizing: border-box; padding: 0 24px;"
        page_size    = "A4"
        page_margin  = "0px 0px"
    return (
        _HTML_TEMPLATE
        .replace("__BODY_FONT__",         fs["body_font"])
        .replace("__HEADING_FONT__",      fs["heading_font"])
        .replace("__FONT_SIZE__",         fs["font_size"])
        .replace("__LINE_HEIGHT__",       fs["line_height"])
        .replace("__HEADING_EXTRA_CSS__", fs["heading_extra_css"])
        .replace("__BACKGROUND_COLOR__",  "#ffffff" if is_pdf else "#fafaf8")
        .replace("__MARK_COLOR__",        mark_color)
        .replace("__PAGE_SIZE__",         page_size)
        .replace("__PAGE_MARGIN__",       page_margin)
        .replace("__HTML_LAYOUT_CSS__",   html_layout)
        .replace("__BODY_LAYOUT_CSS__",   body_layout)
        .replace("__DOC_ID__",            str(doc_id))
        .replace("__BODY__",              body_html)
    )


def _trim_page_margins(pages: list[Image.Image], threshold: int = 240, gap: int = 40) -> list[Image.Image]:
    def content_bounds(img: Image.Image) -> tuple[int, int]:
        gray = img.convert("L")
        w, h = gray.size
        xs = range(0, w, max(1, w // 40))
        first, last = 0, h
        for row in range(h):
            if min(gray.getpixel((x, row)) for x in xs) < threshold:
                first = row
                break
        for row in range(h - 1, -1, -1):
            if min(gray.getpixel((x, row)) for x in xs) < threshold:
                last = row + 1
                break
        return first, last

    result = []
    for i, img in enumerate(pages):
        top, bottom = content_bounds(img)
        crop_top    = max(0, top - gap)             if i > 0                else 0
        crop_bottom = min(img.height, bottom + gap) if i < len(pages) - 1  else img.height
        result.append(img.crop((0, crop_top, img.width, crop_bottom)))
    return result


def _crop_trailing_whitespace(img: Image.Image, threshold: int = 240, padding: int = 20) -> Image.Image:
    gray = img.convert("L")
    w, h = gray.size
    xs = range(0, w, max(1, w // 40))
    last_content_row = 0
    for row in range(h - 1, -1, -1):
        if min(gray.getpixel((x, row)) for x in xs) < threshold:
            last_content_row = row
            break
    return img.crop((0, 0, w, min(h, last_content_row + padding)))


def render_source_as_png(text: str, doc_id: int, out_path: Path, font_style: str = "latex", mark_color: str = "#fff176",
                         corpus_root: Path = CORPUS_ROOT, lang: str = LANG) -> None:
    html = _build_html(text, doc_id, font_style=font_style, mark_color=mark_color, corpus_root=corpus_root, lang=lang)
    pdf_bytes = weasyprint.HTML(string=html).write_pdf()
    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    mat = fitz.Matrix(4, 4)  # 4× → ~288 dpi
    pages = [page.get_pixmap(matrix=mat, alpha=False) for page in pdf_doc]
    pil_pages = [Image.frombytes("RGB", (p.width, p.height), p.samples) for p in pages]
    if len(pil_pages) > 1:
        pil_pages = _trim_page_margins(pil_pages)
    total_h = sum(img.height for img in pil_pages)
    combined = Image.new("RGB", (pil_pages[0].width, total_h), (246, 245, 242))
    y = 0
    for img in pil_pages:
        combined.paste(img, (0, y))
        y += img.height
    combined = _crop_trailing_whitespace(combined)
    combined.save(str(out_path))


def _crop_pdf_last_page(pdf_bytes: bytes, padding_pt: int = 28) -> bytes:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[-1]
    blocks = page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, block_type)
    # figures count as content too: cropping to the last *text* block alone
    # would slice off a figure sitting at the foot of the page
    bottoms = [b[3] for b in blocks]
    bottoms += [info["bbox"][3] for info in page.get_image_info()]
    if not bottoms:
        return pdf_bytes
    last_y = max(bottoms) + padding_pt
    if last_y >= page.rect.height:
        return pdf_bytes
    page.set_cropbox(fitz.Rect(0, 0, page.rect.width, last_y))
    return doc.tobytes()


def render_source_as_pdf(text: str, doc_id: int, out_path: Path, font_style: str = "latex", mark_color: str = "#fff176",
                         corpus_root: Path = CORPUS_ROOT, lang: str = LANG) -> None:
    html = _build_html(text, doc_id, font_style=font_style, mark_color=mark_color, is_pdf=True, corpus_root=corpus_root, lang=lang)
    pdf_bytes = weasyprint.HTML(string=html).write_pdf()
    out_path.write_bytes(_crop_pdf_last_page(pdf_bytes))


def _norm_group(s: str) -> str:
    """Accept 'group_06', '06', or '6' and return canonical 'group_06'."""
    s = s.strip()
    return s if s.startswith("group_") else f"group_{int(s):02d}"


def _prune_stale_sources(img_dir: Path, case_index: int, valid_doc_ids: set[int], ext: str) -> list[str]:
    """Delete case_NN_source_* files whose document_id is no longer in the case. Returns removed names."""
    removed = []
    for f in img_dir.glob(f"case_{case_index:02d}_source_*.{ext}"):
        m = re.match(rf"case_{case_index:02d}_source_(\d+)\.{ext}$", f.name)
        if m and int(m.group(1)) not in valid_doc_ids:
            f.unlink()
            f.with_suffix(".html").unlink(missing_ok=True)
            removed.append(f.name)
    return removed


def main():
    ap = argparse.ArgumentParser(description="Render reader-study source texts as PNG images or PDFs.")
    ap.add_argument("--input-dir", type=Path, default=INPUT_DIR,
                    help=f"Directory with group_*.json files (default: {INPUT_DIR})")
    ap.add_argument("--group", default=GROUP,
                    help="Render only this group, e.g. 'group_06', '06', or '6'")
    ap.add_argument("--case", type=int, default=CASE,
                    help="Render only this case_index within the group")
    ap.add_argument("--prune", action="store_true", default=PRUNE,
                    help="Delete orphaned source files whose document_id is no longer used")
    ap.add_argument("--font-style", default=FONT_STYLE, choices=list(_FONT_STYLES),
                    help=f"Font style for plain renders: {list(_FONT_STYLES)} (default: {FONT_STYLE})")
    ap.add_argument("--format", default=OUTPUT_FORMAT, choices=["png", "pdf"],
                    help="Output format: 'png' (default) or 'pdf'")
    ap.add_argument("--corpus-root", type=Path, default=CORPUS_ROOT,
                    help=f"Root of the MinerU-converted corpora, used to resolve "
                         f"figures referenced by the source texts (default: {CORPUS_ROOT})")
    ap.add_argument("--lang", default=LANG,
                    help=f"Language of the source texts, used to hyphenate table cells (default: {LANG})")
    args = ap.parse_args()
    fmt = args.format

    input_dir = args.input_dir
    group_files = sorted(input_dir.glob("group_*/group_*.json"))
    if not group_files:
        raise FileNotFoundError(f"No group_*/group_*.json files found in {input_dir}")

    if args.group:
        target = _norm_group(args.group)
        group_files = [g for g in group_files if g.stem == target]
        if not group_files:
            raise FileNotFoundError(f"{target}.json not found in {input_dir}")
    print(f"Rendering {len(group_files)} group file(s) from {input_dir}"
          + (f" (case_index {args.case} only)" if args.case is not None else ""))

    for group_file in group_files:
        with open(group_file, encoding="utf-8") as f:
            cases = json.load(f)

        if args.case is not None:
            cases = [c for c in cases if int(c["case_index"]) == args.case]
            if not cases:
                raise ValueError(f"No case_index {args.case} in {group_file.name}")

        img_dir = group_file.parent  # e.g. results/.../group_01/
        img_dir.mkdir(exist_ok=True)

        n_sources = sum(len(c["used_sources"]) for c in cases)
        print(f"  {group_file.name}  {len(cases)} case(s)  {n_sources} source {fmt.upper()}s → {img_dir.name}/")

        render_fn = render_source_as_pdf if fmt == "pdf" else render_source_as_png

        for case in tqdm(cases, desc=f"  {group_file.stem}", leave=False):
            opts = case["answer_options"]
            chosen = case["llm_chosen_answer"]
            txt_lines = [
                case["question"],
                "",
                *[f"{k}. {v}" for k, v in opts.items()],
                "",
                f"LLM answer: {chosen}. {opts.get(chosen, '')}",
            ]
            txt_path = img_dir / f"case_{case['case_index']:02d}_question.txt"
            txt_path.write_text("\n".join(txt_lines), encoding="utf-8")

            case_palette = random.Random(case["case_index"]).sample(DOC_MARK_PALETTE, len(DOC_MARK_PALETTE))
            for i, src in enumerate(case["used_sources"]):
                stem = f"case_{case['case_index']:02d}_source_{src['document_id']}"
                out_path = img_dir / f"{stem}.{fmt}"
                mark_color = case_palette[i % len(case_palette)]
                render_fn(src["text"], src["document_id"], out_path, font_style=args.font_style,
                          mark_color=mark_color, corpus_root=args.corpus_root, lang=args.lang)
                if SAVE_HTML:
                    html_path = img_dir / f"{stem}.html"
                    html_path.write_text(
                        _build_html(src["text"], src["document_id"], font_style=args.font_style,
                                    mark_color=mark_color, is_pdf=(fmt == "pdf"),
                                    corpus_root=args.corpus_root, lang=args.lang), encoding="utf-8"
                    )

            if args.prune:
                valid = {s["document_id"] for s in case["used_sources"]}
                removed = _prune_stale_sources(img_dir, case["case_index"], valid, fmt)
                for name in removed:
                    print(f"    pruned stale {name}")

    print("\nDone.")


if __name__ == "__main__":
    main()
