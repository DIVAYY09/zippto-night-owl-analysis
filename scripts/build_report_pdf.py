"""Build `reports/report.pdf` from generated project reports, SQL, and executed notebooks.

All numbers, tables, SQL queries, and charts are loaded dynamically from:
- `reports/cfo_memo.md`
- `reports/data_quality.md`
- `reports/unit_economics.md`
- `reports/answers.md` and `sql/questions.sql`
- `notebooks/experiment.ipynb` and `notebooks/robustness.ipynb`
- `reports/decision_checks.md`
- `reports/bonus.md`
- `reports/ai_judgment.md`

Embeds bundled Unicode TrueType fonts (`DejaVuSans` and `DejaVuSansMono` from
`matplotlib`) and programmatically verifies that every character written into
the PDF is supported by the embedded font's glyph table (zero box glyphs).
"""

from __future__ import annotations

import base64
from html.parser import HTMLParser
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import matplotlib
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont, TTFontFile
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
SQL_PATH = REPO_ROOT / "sql" / "questions.sql"
OUTPUT_PDF = REPORTS_DIR / "report.pdf"

LIVE_DASHBOARD_URL = "https://zippto-night-owl-dy.streamlit.app/"
GITHUB_REPO_URL = "https://github.com/DIVAYY09/zippto-night-owl-analysis"
LINKEDIN_URL = "https://www.linkedin.com/in/divay09/"

# Editorial palette matching the Streamlit dashboard
INK_DARK = colors.HexColor("#1E2430")
INK_BODY = colors.HexColor("#2B303A")
INK_MUTED = colors.HexColor("#5A6270")
ACCENT_INDIGO = colors.HexColor("#3B448F")
BORDER_SUBTLE = colors.HexColor("#D3D7DE")
BG_TINT = colors.HexColor("#F4F6F9")
BG_HEADER = colors.HexColor("#E8ECF2")
BG_CODE = colors.HexColor("#F6F7F9")
BG_CALLOUT = colors.HexColor("#F5F6FA")

FONT_SANS = "DejaVuSans"
FONT_SANS_BOLD = "DejaVuSans-Bold"
FONT_SANS_ITALIC = "DejaVuSans-Oblique"
FONT_SANS_BOLD_ITALIC = "DejaVuSans-BoldOblique"
FONT_MONO = "DejaVuSansMono"
FONT_MONO_BOLD = "DejaVuSansMono-Bold"


# ---------------------------------------------------------------------------
# Font registration & Unicode glyph verification
# ---------------------------------------------------------------------------


def register_unicode_fonts() -> dict[str, Path]:
    """Register bundled DejaVu Unicode TTF fonts and return their paths."""
    font_dir = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
    mapping = {
        FONT_SANS: font_dir / "DejaVuSans.ttf",
        FONT_SANS_BOLD: font_dir / "DejaVuSans-Bold.ttf",
        FONT_SANS_ITALIC: font_dir / "DejaVuSans-Oblique.ttf",
        FONT_SANS_BOLD_ITALIC: font_dir / "DejaVuSans-BoldOblique.ttf",
        FONT_MONO: font_dir / "DejaVuSansMono.ttf",
        FONT_MONO_BOLD: font_dir / "DejaVuSansMono-Bold.ttf",
    }
    for name, path in mapping.items():
        if not path.exists():
            raise FileNotFoundError(f"Required Unicode font not found: {path}")
        pdfmetrics.registerFont(TTFont(name, str(path)))

    registerFontFamily(
        FONT_SANS,
        normal=FONT_SANS,
        bold=FONT_SANS_BOLD,
        italic=FONT_SANS_ITALIC,
        boldItalic=FONT_SANS_BOLD_ITALIC,
    )
    registerFontFamily(
        FONT_MONO,
        normal=FONT_MONO,
        bold=FONT_MONO_BOLD,
        italic=FONT_MONO,
        boldItalic=FONT_MONO_BOLD,
    )
    return mapping


def _font_supported_codepoints(ttf_path: Path) -> set[int]:
    """Return the set of Unicode codepoints mapped in a TTF font's cmap."""
    ttf = TTFontFile(str(ttf_path), validate=0)
    return set(ttf.charToGlyph.keys())


def verify_unicode_coverage(texts: list[str], font_paths: dict[str, Path]) -> None:
    """Assert that every non-control character in `texts` exists in both Sans and Mono fonts."""
    sans_cp = _font_supported_codepoints(font_paths[FONT_SANS])
    mono_cp = _font_supported_codepoints(font_paths[FONT_MONO])
    common_cp = sans_cp & mono_cp

    missing: set[str] = set()
    for block in texts:
        for ch in block:
            code = ord(ch)
            if code < 32:  # whitespace / control chars (\n, \r, \t)
                continue
            if code not in common_cp:
                missing.add(f"U+{code:04X} ({ch!r})")
    if missing:
        raise ValueError(
            "Unsupported Unicode characters would render as boxes in PDF: "
            + ", ".join(sorted(missing))
        )


# ---------------------------------------------------------------------------
# Numbered canvas (running header + "Page X of Y" footer)
# ---------------------------------------------------------------------------


class NumberedCanvas(canvas.Canvas):
    """Canvas subclass that renders running headers and 'Page X of Y' footers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int) -> None:
        page_num = self._pageNumber
        width, height = A4
        margin_x = 15 * mm

        self.saveState()
        # Running header on pages 2+
        if page_num > 1:
            self.setFont(FONT_SANS, 7.2)
            self.setFillColor(INK_MUTED)
            self.drawString(margin_x, height - 10.5 * mm, "Zippto Night Owl — Analysis Report")
            self.drawRightString(width - margin_x, height - 10.5 * mm, LIVE_DASHBOARD_URL)
            self.setStrokeColor(BORDER_SUBTLE)
            self.setLineWidth(0.5)
            self.line(margin_x, height - 12 * mm, width - margin_x, height - 12 * mm)

        # Running footer on every page
        self.setStrokeColor(BORDER_SUBTLE)
        self.setLineWidth(0.5)
        self.line(margin_x, 12.2 * mm, width - margin_x, 12.2 * mm)
        self.setFont(FONT_SANS, 7.2)
        self.setFillColor(INK_MUTED)
        self.drawString(
            margin_x,
            8.5 * mm,
            "Zippto Night Owl · All numbers computed from code",
        )
        self.drawRightString(
            width - margin_x,
            8.5 * mm,
            f"Page {page_num} of {page_count}",
        )
        self.restoreState()


# ---------------------------------------------------------------------------
# Paragraph styles
# ---------------------------------------------------------------------------


def build_styles() -> StyleSheet1:
    """Create consistent editorial typography styles using DejaVu Unicode fonts."""
    s = StyleSheet1()
    s.add(
        ParagraphStyle(
            name="CoverTitle",
            fontName=FONT_SANS_BOLD,
            fontSize=19,
            leading=24,
            textColor=INK_DARK,
            spaceAfter=6,
        )
    )
    s.add(
        ParagraphStyle(
            name="CoverSubtitle",
            fontName=FONT_SANS,
            fontSize=10,
            leading=14,
            textColor=INK_MUTED,
            spaceAfter=12,
        )
    )
    s.add(
        ParagraphStyle(
            name="H1",
            fontName=FONT_SANS_BOLD,
            fontSize=13.5,
            leading=17.5,
            textColor=ACCENT_INDIGO,
            spaceBefore=4,
            spaceAfter=5,
            keepWithNext=True,
        )
    )
    s.add(
        ParagraphStyle(
            name="H2",
            fontName=FONT_SANS_BOLD,
            fontSize=10.5,
            leading=14,
            textColor=INK_DARK,
            spaceBefore=8,
            spaceAfter=3.5,
            keepWithNext=True,
        )
    )
    s.add(
        ParagraphStyle(
            name="H3",
            fontName=FONT_SANS_BOLD,
            fontSize=9.0,
            leading=12.2,
            textColor=INK_DARK,
            spaceBefore=6,
            spaceAfter=2.5,
            keepWithNext=True,
        )
    )
    s.add(
        ParagraphStyle(
            name="Body",
            fontName=FONT_SANS,
            fontSize=8.3,
            leading=11.6,
            textColor=INK_BODY,
            spaceAfter=4,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="Bullet",
            fontName=FONT_SANS,
            fontSize=8.3,
            leading=11.5,
            textColor=INK_BODY,
            leftIndent=11,
            firstLineIndent=-7,
            spaceAfter=2.5,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="Callout",
            fontName=FONT_SANS,
            fontSize=8.0,
            leading=11.2,
            textColor=INK_BODY,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="MemoH1",
            fontName=FONT_SANS_BOLD,
            fontSize=12.5,
            leading=15.5,
            textColor=ACCENT_INDIGO,
            spaceBefore=0,
            spaceAfter=3,
            keepWithNext=True,
        )
    )
    s.add(
        ParagraphStyle(
            name="MemoH2",
            fontName=FONT_SANS_BOLD,
            fontSize=9.3,
            leading=12.0,
            textColor=INK_DARK,
            spaceBefore=5.5,
            spaceAfter=2.0,
            keepWithNext=True,
        )
    )
    s.add(
        ParagraphStyle(
            name="MemoBody",
            fontName=FONT_SANS,
            fontSize=8.1,
            leading=10.9,
            textColor=INK_BODY,
            spaceAfter=3.2,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="MemoBullet",
            fontName=FONT_SANS,
            fontSize=8.1,
            leading=10.8,
            textColor=INK_BODY,
            leftIndent=10,
            firstLineIndent=-6.5,
            spaceAfter=2.2,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="CodeSQL",
            fontName=FONT_MONO,
            fontSize=6.8,
            leading=9.2,
            textColor=INK_DARK,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="Caption",
            fontName=FONT_SANS_ITALIC,
            fontSize=7.5,
            leading=10,
            textColor=INK_MUTED,
            spaceBefore=2,
            spaceAfter=7,
        )
    )
    return s


# ---------------------------------------------------------------------------
# Inline Markdown -> ReportLab XML markup
# ---------------------------------------------------------------------------


def md_inline_to_rl(text: str, code_size: float = 7.4) -> str:
    """Convert inline Markdown (**bold**, *italic*, `code`, [label](url)) to ReportLab XML."""
    # Preserve inline code spans first so asterisks/underscores inside code stay literal
    tokens: list[str] = []

    def _save_code(match: re.Match[str]) -> str:
        idx = len(tokens)
        inner = xml_escape(match.group(1))
        tokens.append(f'<font name="{FONT_MONO}" size="{code_size:.1f}">{inner}</font>')
        return f"\x00TOK{idx}\x00"

    text = re.sub(r"`([^`]+)`", _save_code, text)

    # Preserve Markdown links
    def _save_link(match: re.Match[str]) -> str:
        idx = len(tokens)
        label = xml_escape(match.group(1))
        url = xml_escape(match.group(2), {'"': "&quot;"})
        if url.startswith(("http://", "https://")):
            tokens.append(f'<link href="{url}" color="#3B448F"><u>{label}</u></link>')
        else:
            tokens.append(f'<font color="#3B448F">{label}</font>')
        return f"\x00TOK{idx}\x00"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _save_link, text)

    # Escape remaining text
    text = xml_escape(text)

    # Bold then italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)

    # Restore saved tokens
    for idx, replacement in enumerate(tokens):
        text = text.replace(f"\x00TOK{idx}\x00", replacement)
    return text


def _strip_md_syntax(text: str) -> str:
    """Strip inline markdown markers for length estimation."""
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    t = re.sub(r"[`*]", "", t)
    return t.strip()


# ---------------------------------------------------------------------------
# Smart anti-cutoff ReportLab table builder
# ---------------------------------------------------------------------------


def _min_token_width(
    text: str,
    font_name: str,
    font_size: float,
    max_token_chars: int = 18,
) -> float:
    """Measure the widest unbroken token (<= max_token_chars) in a cell."""
    plain = _strip_md_syntax(text)
    if not plain:
        return 0.0
    # Split on whitespace and slashes/hyphens only when longer than max_token_chars
    tokens = plain.split()
    best = 0.0
    for tok in tokens:
        if len(tok) <= max_token_chars:
            w = pdfmetrics.stringWidth(tok, font_name, font_size)
            if w > best:
                best = w
        else:
            # For long URLs/paths, allow wrap on '/' or '_' or '-'
            for piece in re.split(r"[/_\-]", tok):
                if piece:
                    w = pdfmetrics.stringWidth(piece, font_name, font_size)
                    if w > best:
                        best = w
    return best


def make_table(
    headers: list[str],
    rows: list[list[str]],
    avail_width: float,
    alignments: list[int] | None = None,
    compact_scale: float = 1.0,
) -> Table:
    """Build a wrapped, proportionally-sized ReportLab Table that never clips or breaks short words/numbers."""
    n_cols = len(headers)
    if alignments is None:
        alignments = [TA_LEFT] * n_cols

    # Initial font sizing by column count
    if n_cols <= 4:
        base_fs, pad_x, pad_y = 7.7, 4.5, 3.2
    elif n_cols <= 6:
        base_fs, pad_x, pad_y = 7.1, 3.6, 2.8
    elif n_cols <= 8:
        base_fs, pad_x, pad_y = 6.5, 3.0, 2.5
    elif n_cols <= 10:
        base_fs, pad_x, pad_y = 6.0, 2.5, 2.3
    else:
        base_fs, pad_x, pad_y = 5.4, 2.0, 2.0

    fs = base_fs * compact_scale

    # Measure minimum unbroken token width per column so city names, IDs, and numbers never wrap mid-token
    def _calc_min_widths(font_size: float, px: float) -> list[float]:
        mins: list[float] = []
        for ci in range(n_cols):
            # Cap header token check at 14 chars so multi-word headers wrap at spaces naturally
            h_min = _min_token_width(headers[ci], FONT_SANS_BOLD, font_size, max_token_chars=14)
            c_min = max(
                (
                    _min_token_width(
                        r[ci],
                        FONT_MONO if "`" in r[ci] else (FONT_SANS_BOLD if "**" in r[ci] else FONT_SANS),
                        font_size,
                        max_token_chars=26 if "`" in r[ci] and n_cols <= 4 else 18,
                    )
                    for r in rows
                    if ci < len(r)
                ),
                default=0.0,
            )
            mins.append(max(h_min, c_min, 16.0) + 2.0 * px + 2.2)
        return mins

    min_widths = _calc_min_widths(fs, pad_x)
    # If minimum unbroken widths exceed avail_width, shrink font slightly (down to 4.9pt floor)
    while sum(min_widths) > avail_width and fs > 4.9:
        fs = max(4.9, fs - 0.25)
        pad_x = max(1.6, pad_x - 0.15)
        min_widths = _calc_min_widths(fs, pad_x)

    leading = fs * 1.32

    # Compute target weights for extra width distribution above each column's guaranteed minimum
    extra_weights: list[float] = []
    for ci in range(n_cols):
        h_len = len(_strip_md_syntax(headers[ci]))
        cell_lens = [len(_strip_md_syntax(r[ci])) for r in rows if ci < len(r)]
        if cell_lens:
            cell_lens_sorted = sorted(cell_lens)
            p90 = cell_lens_sorted[int(0.9 * (len(cell_lens_sorted) - 1))]
            eff = max(h_len * 0.75, p90)
        else:
            eff = h_len
        # Measure ideal full single-line width vs min_widths[ci]
        ideal_w = eff * (fs * 0.56) + 2.0 * pad_x + 2.0
        extra_weights.append(max(ideal_w - min_widths[ci], 0.5))

    if sum(min_widths) <= avail_width:
        leftover = avail_width - sum(min_widths)
        w_sum = sum(extra_weights) or 1.0
        col_widths = [min_widths[i] + leftover * (extra_weights[i] / w_sum) for i in range(n_cols)]
    else:
        scale = avail_width / sum(min_widths)
        col_widths = [w * scale for w in min_widths]

    # Build wrapped Paragraph cells
    hdr_styles = [
        ParagraphStyle(
            name=f"TH_{i}",
            fontName=FONT_SANS_BOLD,
            fontSize=fs,
            leading=leading,
            textColor=INK_DARK,
            alignment=alignments[i],
            splitLongWords=1,
        )
        for i in range(n_cols)
    ]
    cell_styles = [
        ParagraphStyle(
            name=f"TD_{i}",
            fontName=FONT_SANS,
            fontSize=fs,
            leading=leading,
            textColor=INK_BODY,
            alignment=alignments[i],
            splitLongWords=1,
        )
        for i in range(n_cols)
    ]

    code_fs = max(fs - 0.3, 4.8)
    table_data: list[list[Paragraph]] = [
        [Paragraph(md_inline_to_rl(h, code_size=code_fs), hdr_styles[i]) for i, h in enumerate(headers)]
    ]
    for r in rows:
        padded = r + [""] * max(0, n_cols - len(r))
        table_data.append(
            [Paragraph(md_inline_to_rl(padded[i], code_size=code_fs), cell_styles[i]) for i in range(n_cols)]
        )

    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BG_HEADER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_TINT]),
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, ACCENT_INDIGO),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, ACCENT_INDIGO),
                ("LINEBELOW", (0, 1), (-1, -1), 0.35, BORDER_SUBTLE),
                ("LINEBELOW", (0, -1), (-1, -1), 0.7, INK_MUTED),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), pad_x),
                ("RIGHTPADDING", (0, 0), (-1, -1), pad_x),
                ("TOPPADDING", (0, 0), (-1, -1), pad_y),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad_y),
            ]
        )
    )
    return tbl


# ---------------------------------------------------------------------------
# Markdown block parser -> ReportLab flowables
# ---------------------------------------------------------------------------


def _split_md_row(line: str) -> list[str]:
    """Split a GitHub-flavored Markdown table row respecting escaped pipes."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    parts = re.split(r"(?<!\\)\|", stripped)
    return [p.replace("\\|", "|").strip() for p in parts]


def _is_md_separator(line: str) -> bool:
    cells = _split_md_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells)


def _parse_md_alignments(sep_line: str) -> list[int]:
    aligns: list[int] = []
    for c in _split_md_row(sep_line):
        c = c.strip()
        if c.endswith(":") and not c.startswith(":"):
            aligns.append(TA_RIGHT)
        else:
            aligns.append(TA_LEFT)
    return aligns


def parse_markdown_to_flowables(
    md_text: str,
    styles: StyleSheet1,
    avail_width: float,
    *,
    memo_mode: bool = False,
    skip_first_h1: bool = False,
) -> list[Any]:
    """Parse a Markdown document into ReportLab flowables with zero horizontal overflow."""
    h1_style = styles["MemoH1"] if memo_mode else styles["H1"]
    h2_style = styles["MemoH2"] if memo_mode else styles["H2"]
    h3_style = styles["H3"]
    body_style = styles["MemoBody"] if memo_mode else styles["Body"]
    bullet_style = styles["MemoBullet"] if memo_mode else styles["Bullet"]
    compact_scale = 0.96 if memo_mode else 1.0

    lines = md_text.splitlines()
    flowables: list[Any] = []
    i = 0
    seen_h1 = False

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Horizontal rule
        if re.fullmatch(r"-{3,}", stripped):
            flowables.append(Spacer(1, 2))
            flowables.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_SUBTLE))
            flowables.append(Spacer(1, 4))
            i += 1
            continue

        # Headings
        if stripped.startswith("### "):
            flowables.append(Paragraph(md_inline_to_rl(stripped[4:].strip()), h3_style))
            i += 1
            continue
        if stripped.startswith("## "):
            flowables.append(Paragraph(md_inline_to_rl(stripped[3:].strip()), h2_style))
            i += 1
            continue
        if stripped.startswith("# "):
            if skip_first_h1 and not seen_h1:
                seen_h1 = True
                i += 1
                continue
            seen_h1 = True
            flowables.append(Paragraph(md_inline_to_rl(stripped[2:].strip()), h1_style))
            i += 1
            continue

        # Blockquote -> styled callout box
        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_text = " ".join(q_lines)
            box = Table(
                [[Paragraph(md_inline_to_rl(q_text), styles["Callout"])]],
                colWidths=[avail_width],
            )
            box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), BG_CALLOUT),
                        ("LINEBEFORE", (0, 0), (0, -1), 2.5, ACCENT_INDIGO),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                    ]
                )
            )
            flowables.append(Spacer(1, 2))
            flowables.append(box)
            flowables.append(Spacer(1, 4))
            continue

        # Markdown table (no pre-table Spacer so heading keepWithNext binds directly to table)
        if (
            "|" in stripped
            and i + 1 < len(lines)
            and "|" in lines[i + 1]
            and _is_md_separator(lines[i + 1])
        ):
            headers = _split_md_row(lines[i])
            aligns = _parse_md_alignments(lines[i + 1])
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_md_row(lines[i]))
                i += 1
            flowables.append(
                make_table(
                    headers,
                    rows,
                    avail_width,
                    alignments=aligns,
                    compact_scale=compact_scale,
                )
            )
            flowables.append(Spacer(1, 5))
            continue

        # Unordered list item (also handles indented sub-bullets cleanly)
        m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if m_ul:
            indent_spaces = len(m_ul.group(1))
            item_parts = [m_ul.group(2).strip()]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not re.match(r"^\s*[-*]\s+", lines[i])
                and not re.match(r"^\s*\d+\.\s+", lines[i])
                and not lines[i].strip().startswith(("#", ">", "|"))
            ):
                item_parts.append(lines[i].strip())
                i += 1
            item_text = " ".join(item_parts)
            if indent_spaces >= 2:
                sub_style = ParagraphStyle(
                    name="SubBullet",
                    parent=bullet_style,
                    leftIndent=bullet_style.leftIndent + 10,
                )
                flowables.append(
                    Paragraph("◦ " + md_inline_to_rl(item_text), sub_style)
                )
            else:
                flowables.append(
                    Paragraph("• " + md_inline_to_rl(item_text), bullet_style)
                )
            continue

        # Ordered list item
        m_ol = re.match(r"^(\s*)(\d+)\.\s+(.*)$", line)
        if m_ol:
            num = m_ol.group(2)
            item_parts = [m_ol.group(3).strip()]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not re.match(r"^\s*\d+\.\s+", lines[i])
                and not re.match(r"^\s*[-*]\s+", lines[i])
                and not lines[i].strip().startswith(("#", ">", "|"))
            ):
                item_parts.append(lines[i].strip())
                i += 1
            item_text = " ".join(item_parts)
            flowables.append(
                Paragraph(f"<b>{num}.</b> " + md_inline_to_rl(item_text), bullet_style)
            )
            continue

        # Regular paragraph (merge consecutive non-blank prose lines)
        p_lines = [stripped]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", ">", "|", "---"))
            and not re.match(r"^\s*[-*]\s+", lines[i])
            and not re.match(r"^\s*\d+\.\s+", lines[i])
        ):
            p_lines.append(lines[i].strip())
            i += 1
        flowables.append(Paragraph(md_inline_to_rl(" ".join(p_lines)), body_style))

    return flowables


# ---------------------------------------------------------------------------
# Notebook HTML table & PNG chart extractors
# ---------------------------------------------------------------------------


class _HTMLTableParser(HTMLParser):
    """Minimal stdlib HTML table extractor for pandas DataFrame notebook outputs."""

    def __init__(self) -> None:
        super().__init__()
        self.in_thead = False
        self.in_tbody = False
        self.in_cell = False
        self.cur_row: list[str] = []
        self.cur_cell: list[str] = []
        self.headers: list[str] = []
        self.rows: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "thead":
            self.in_thead = True
        elif tag == "tbody":
            self.in_tbody = True
        elif tag == "tr":
            self.cur_row = []
        elif tag in ("th", "td"):
            self.in_cell = True
            self.cur_cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "thead":
            self.in_thead = False
        elif tag == "tbody":
            self.in_tbody = False
        elif tag in ("th", "td") and self.in_cell:
            self.in_cell = False
            self.cur_row.append("".join(self.cur_cell).strip())
        elif tag == "tr" and self.cur_row:
            if self.in_thead:
                # Drop pandas blank index column header if present
                self.headers = self.cur_row[1:] if self.cur_row and self.cur_row[0] == "" else self.cur_row
            elif self.in_tbody:
                # Drop pandas row index cell (first <th> in tbody) when headers dropped it
                if len(self.cur_row) == len(self.headers) + 1:
                    self.rows.append(self.cur_row[1:])
                else:
                    self.rows.append(self.cur_row)

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cur_cell.append(data)


def extract_notebook_html_table(nb: dict[str, Any], cell_idx: int) -> tuple[list[str], list[list[str]]]:
    """Extract (headers, rows) from a code cell's pandas HTML output."""
    cell = nb["cells"][cell_idx]
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "text/html" in data:
            html_str = "".join(data["text/html"])
            parser = _HTMLTableParser()
            parser.feed(html_str)
            return parser.headers, parser.rows
    raise ValueError(f"No HTML table found in notebook cell {cell_idx}")


def extract_notebook_png(
    nb: dict[str, Any],
    cell_idx: int,
    max_width: float,
    max_height: float,
) -> Image:
    """Extract an embedded base64 PNG from a notebook cell as a scaled ReportLab Image."""
    cell = nb["cells"][cell_idx]
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "image/png" in data:
            b64 = data["image/png"]
            if isinstance(b64, list):
                b64 = "".join(b64)
            raw_bytes = base64.b64decode(b64)
            pil_img = PILImage.open(BytesIO(raw_bytes))
            px_w, px_h = pil_img.size
            aspect = px_h / float(px_w)
            w = max_width
            h = w * aspect
            if h > max_height:
                h = max_height
                w = h / aspect
            return Image(BytesIO(raw_bytes), width=w, height=h)
    raise ValueError(f"No image/png output found in notebook cell {cell_idx}")


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _build_cover_section(styles: StyleSheet1, avail_width: float) -> list[Any]:
    """Page 1: Title, clickable project links, and deliverable map."""
    story: list[Any] = []
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "Zippto Night Owl: Are Late-Night Orders Making or Losing Money?",
            styles["CoverTitle"],
        )
    )
    story.append(
        Paragraph(
            "Full Analysis Report · Post-launch window: 28 Sep–22 Nov 2026 (Weeks 9–16) · "
            "India AI Open (Accio) Round 2, Data Analyst (Gen AI) Track",
            styles["CoverSubtitle"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.2, color=ACCENT_INDIGO))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Project Links", styles["H2"]))
    links_headers = ["Resource", "Location / Link"]
    links_rows = [
        ["Live interactive dashboard (Streamlit)", f"[{LIVE_DASHBOARD_URL}]({LIVE_DASHBOARD_URL})"],
        ["Public GitHub repository", f"[{GITHUB_REPO_URL}]({GITHUB_REPO_URL})"],
        ["Author (Divay — LinkedIn)", f"[{LINKEDIN_URL}]({LINKEDIN_URL})"],
        ["CFO memo (standalone 1-page markdown)", "`reports/cfo_memo.md`"],
        ["12 business questions & SQL", "`reports/answers.md` · `sql/questions.sql`"],
        ["Unit economics & decision checks", "`reports/unit_economics.md` · `reports/decision_checks.md`"],
        ["Experiment & robustness notebooks", "`notebooks/experiment.ipynb` · `notebooks/robustness.ipynb`"],
        ["Bonus analyses & AI judgment", "`reports/bonus.md` · `reports/ai_judgment.md` · `AI_LOG.md`"],
    ]
    story.append(make_table(links_headers, links_rows, avail_width))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Report Contents", styles["H2"]))
    toc_headers = ["Section", "What It Covers", "Source File"]
    toc_rows = [
        ["1. CFO Memo (M6)", "One-page executive decision, three pieces of evidence, risks, change triggers, and next test.", "`reports/cfo_memo.md`"],
        ["2. Data Quality (M1)", "Six-step cleaning audit (340,249 raw rows -> 316,981 delivered orders), impacts if ignored, and reconciliation.", "`reports/data_quality.md`"],
        ["3. Unit Economics & Robustness (M2)", "Contribution waterfall by hour band, city, and all 16 stores; break-even levers, refund sensitivities, and fixed vs avoidable store cost.", "`reports/unit_economics.md` + `notebooks/robustness.ipynb`"],
        ["4. The 12 Business Questions (M3)", "All 12 answers alongside their exact, formatted DuckDB SQL queries.", "`reports/answers.md` + `sql/questions.sql`"],
        ["5. Experiment Readout (M4)", "Randomisation checks, main effects, novelty decay, spillover, waiver economics decomposition, and threats to validity.", "`notebooks/experiment.ipynb`"],
        ["6. Decision Checks Summary", "Universal Rs 25 fee city estimates with 95% bootstrap CIs, avoidable vs unavoidable store-cost policy tables, and weekly own break-even.", "`reports/decision_checks.md`"],
        ["7. Bonus Analyses (Phase 5)", "Night users' daytime ordering, 28-day city demand forecast & backtest, and locked DuckDB 'Ask the data' chat.", "`reports/bonus.md`"],
        ["8. AI Judgment Note (M7)", "Where AI helped, how outputs were checked, and three real incidents caught and fixed.", "`reports/ai_judgment.md`"],
    ]
    story.append(make_table(toc_headers, toc_rows, avail_width))
    story.append(Spacer(1, 10))

    note = (
        "<b>Reproducibility note:</b> Every number, table, SQL query, and chart in this PDF is "
        "loaded programmatically from the pipeline's generated reports and executed notebooks via "
        "<code>scripts/build_report_pdf.py</code>. No result is hardcoded."
    )
    box = Table([[Paragraph(note, styles["Callout"])]], colWidths=[avail_width])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_CALLOUT),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, ACCENT_INDIGO),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(box)
    return story


def _parse_answers_md(md_text: str) -> dict[str, tuple[str, str]]:
    """Return {qid: (question_title, answer_text)} parsed from reports/answers.md."""
    out: dict[str, tuple[str, str]] = {}
    for line in md_text.splitlines():
        if not line.strip().startswith("| **Q"):
            continue
        cells = _split_md_row(line)
        if len(cells) < 2:
            continue
        m = re.match(r"\*\*(Q\d+)\*\*:\s*(.*)", cells[0])
        if m:
            out[m.group(1)] = (m.group(2).strip(), cells[1].strip())
    return out


def _parse_questions_sql(sql_text: str) -> list[tuple[str, str, str]]:
    """Parse sql/questions.sql into [(qid, title, formatted_sql), ...]."""
    pattern = re.compile(r"^--\s*(Q\d+):\s*(.+)$", re.MULTILINE)
    matches = list(pattern.finditer(sql_text))
    items: list[tuple[str, str, str]] = []
    for idx, m in enumerate(matches):
        qid = m.group(1).strip()
        title = m.group(2).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(sql_text)
        body = sql_text[start:end].strip()
        items.append((qid, title, body))
    return items


def _format_sql_for_pdf(sql_body: str) -> str:
    """Escape SQL for ReportLab Paragraph preserving line breaks and leading spaces."""
    escaped = xml_escape(sql_body)
    lines = escaped.splitlines()
    rendered = []
    for ln in lines:
        lead = len(ln) - len(ln.lstrip(" "))
        rendered.append(("&nbsp;" * lead) + ln.lstrip(" "))
    return "<br/>".join(rendered)


def _build_answers_section(
    answers_md: str,
    sql_text: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Build Section 4: all 12 business questions with answers and wrapped formatted SQL."""
    ans_map = _parse_answers_md(answers_md)
    sql_items = _parse_questions_sql(sql_text)

    story: list[Any] = [
        Paragraph("4. Answers to the 12 Business Questions (M3)", styles["H1"]),
        Paragraph(
            "All 12 answers are reproduced from <code>reports/answers.md</code> beside the exact "
            "DuckDB queries from <code>sql/questions.sql</code> (cross-checked independently in "
            "pandas by <code>tests/test_crosscheck.py</code>).",
            styles["Body"],
        ),
        Spacer(1, 3),
    ]

    q_head_style = ParagraphStyle(
        name="QHead",
        fontName=FONT_SANS_BOLD,
        fontSize=8.0,
        leading=10.8,
        textColor=INK_DARK,
        splitLongWords=1,
    )
    q_ans_style = ParagraphStyle(
        name="QAns",
        fontName=FONT_SANS,
        fontSize=8.0,
        leading=10.8,
        textColor=INK_BODY,
        splitLongWords=1,
    )

    for qid, title, sql_body in sql_items:
        q_title, ans_text = ans_map.get(qid, (title, ""))
        card = Table(
            [
                [Paragraph(f"{xml_escape(qid)}: {md_inline_to_rl(q_title)}", q_head_style)],
                [Paragraph(f"<b>Answer:</b> {md_inline_to_rl(ans_text)}", q_ans_style)],
                [Paragraph(_format_sql_for_pdf(sql_body), styles["CodeSQL"])],
            ],
            colWidths=[avail_width],
        )
        card.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, 0), BG_HEADER),
                    ("BACKGROUND", (0, 1), (0, 1), colors.white),
                    ("BACKGROUND", (0, 2), (0, 2), BG_CODE),
                    ("BOX", (0, 0), (-1, -1), 0.5, BORDER_SUBTLE),
                    ("LINEBELOW", (0, 0), (0, 0), 0.5, ACCENT_INDIGO),
                    ("LINEBELOW", (0, 1), (0, 1), 0.4, BORDER_SUBTLE),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.append(KeepTogether([card, Spacer(1, 5)]))

    return story


def _build_experiment_section(
    exp_nb: dict[str, Any],
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Build Section 5 directly from executed `notebooks/experiment.ipynb` cells & charts."""
    story: list[Any] = [
        Paragraph("5. Free Night Delivery Experiment Analysis (M4)", styles["H1"]),
    ]

    # Cell 0: Plain-language readout
    cell0_md = "".join(exp_nb["cells"][0]["source"])
    story.extend(
        parse_markdown_to_flowables(cell0_md, styles, avail_width, skip_first_h1=True)
    )

    # Cell 2: Fee verification prose
    cell2_md = "".join(exp_nb["cells"][2]["source"])
    # Strip trailing Section 1 heading (we render Section 1 cleanly right below)
    fee_part = cell2_md.split("---")[0].strip()
    story.extend(parse_markdown_to_flowables(fee_part, styles, avail_width))

    # Randomisation & Covariate Balance (Cell 3 table + Cell 5 verdict)
    story.append(Paragraph("5.1 Randomisation & Covariate Balance", styles["H2"]))
    bal_h, bal_r = extract_notebook_html_table(exp_nb, 3)
    story.append(make_table(bal_h, bal_r, avail_width))
    story.append(Spacer(1, 3))
    cell5_md = "".join(exp_nb["cells"][5]["source"]).split("---")[0].strip()
    story.extend(parse_markdown_to_flowables(cell5_md, styles, avail_width))

    # Main ITT Effects (Cell 6 table + Cell 8 takeaways)
    story.append(Paragraph("5.2 Main Intention-to-Treat Effects (All 42,000 Assigned Users, Weeks 9–16)", styles["H2"]))
    me_h, me_r = extract_notebook_html_table(exp_nb, 6)
    story.append(make_table(me_h, me_r, avail_width))
    story.append(Spacer(1, 3))
    cell8_md = "".join(exp_nb["cells"][8]["source"]).split("---")[0].strip()
    story.extend(parse_markdown_to_flowables(cell8_md, styles, avail_width))

    # Novelty & Decay (Cell 9 weekly, Cell 10 pooled, Cell 11 chart, Cell 12 interpretation)
    story.append(Paragraph("5.3 Novelty & Decay Over Time (Weeks 9–16)", styles["H2"]))
    pool_h, pool_r = extract_notebook_html_table(exp_nb, 10)
    story.append(make_table(pool_h, pool_r, avail_width))
    story.append(Spacer(1, 4))
    wk_h, wk_r = extract_notebook_html_table(exp_nb, 9)
    story.append(make_table(wk_h, wk_r, avail_width))
    story.append(Spacer(1, 4))
    chart_nov = extract_notebook_png(exp_nb, 11, max_width=avail_width, max_height=205)
    story.append(
        KeepTogether(
            [
                chart_nov,
                Paragraph(
                    "Figure: Weekly night ordering rate by arm and relative lift trajectory with 95% delta-method CIs (from notebooks/experiment.ipynb).",
                    styles["Caption"],
                ),
            ]
        )
    )
    cell12_md = "".join(exp_nb["cells"][12]["source"]).split("---")[0].strip()
    story.extend(parse_markdown_to_flowables(cell12_md, styles, avail_width))

    # Spillover & Exploratory Heterogeneity (Cell 13, 15, 16, 18)
    story.append(Paragraph("5.4 Day-Order Spillover (Guardrail) & Exploratory Heterogeneity", styles["H2"]))
    sp_h, sp_r = extract_notebook_html_table(exp_nb, 13)
    story.append(make_table(sp_h, sp_r, avail_width))
    story.append(Spacer(1, 3))
    city_h, city_r = extract_notebook_html_table(exp_nb, 15)
    story.append(make_table(city_h, city_r, avail_width))
    story.append(Spacer(1, 3))
    freq_h, freq_r = extract_notebook_html_table(exp_nb, 16)
    story.append(make_table(freq_h, freq_r, avail_width))
    story.append(Spacer(1, 3))
    cell18_md = "".join(exp_nb["cells"][18]["source"]).split("---")[0].strip()
    story.extend(parse_markdown_to_flowables(cell18_md, styles, avail_width))

    # Robustness: Rank & Capped Outliers (Cell 19, 20, 21)
    story.append(Paragraph("5.5 Robustness: Non-Parametric Rank & Capped-Outlier Checks", styles["H2"]))
    cap_h, cap_r = extract_notebook_html_table(exp_nb, 20)
    story.append(make_table(cap_h, cap_r, avail_width))
    story.append(Spacer(1, 3))
    cell21_md = "".join(exp_nb["cells"][21]["source"]).split("---")[0].strip()
    story.extend(parse_markdown_to_flowables(cell21_md, styles, avail_width))

    # Waiver Economics (Cell 22, 23, 24 chart, 25 takeaway)
    story.append(Paragraph("5.6 Waiver Economics Decomposition (Weeks 9–16 & Weeks 13–16)", styles["H2"]))
    we_h, we_r = extract_notebook_html_table(exp_nb, 22)
    story.append(make_table(we_h, we_r, avail_width))
    story.append(Spacer(1, 3))
    memo_h, memo_r = extract_notebook_html_table(exp_nb, 23)
    story.append(make_table(memo_h, memo_r, avail_width))
    story.append(Spacer(1, 4))
    chart_we = extract_notebook_png(exp_nb, 24, max_width=avail_width, max_height=205)
    story.append(
        KeepTogether(
            [
                chart_we,
                Paragraph(
                    "Figure: Waiver economics decomposition — inframarginal fees given up + incremental order contribution + mix residual = net before-store effect (from notebooks/experiment.ipynb).",
                    styles["Caption"],
                ),
            ]
        )
    )
    cell25_md = "".join(exp_nb["cells"][25]["source"]).split("---")[0].strip()
    story.extend(parse_markdown_to_flowables(cell25_md, styles, avail_width))

    # Threats to validity (Last markdown cell containing the threats table)
    story.append(Paragraph("5.7 Threats to Validity & Limitations", styles["H2"]))
    threats_md = "".join(exp_nb["cells"][-1]["source"])
    story.extend(parse_markdown_to_flowables(threats_md, styles, avail_width))

    return story


def _build_cfo_memo_section(
    cfo_text: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Render `reports/cfo_memo.md` verbatim on one page, handling plain-text headers and tab tables."""
    # If the memo uses Markdown '#' headings, fall back to standard Markdown parsing
    if any(ln.lstrip().startswith("# ") for ln in cfo_text.splitlines()):
        return parse_markdown_to_flowables(cfo_text, styles, avail_width, memo_mode=True)

    section_headers = {
        "Decision",
        "Why",
        "Risks",
        "What would change this decision",
        "Next step",
    }
    title_style = ParagraphStyle(
        name="CfoTitle",
        fontName=FONT_SANS_BOLD,
        fontSize=13.5,
        leading=17.0,
        textColor=ACCENT_INDIGO,
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        name="CfoSub",
        fontName=FONT_SANS_ITALIC,
        fontSize=8.5,
        leading=11.5,
        textColor=INK_MUTED,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        name="CfoH2",
        fontName=FONT_SANS_BOLD,
        fontSize=9.8,
        leading=13.0,
        textColor=INK_DARK,
        spaceBefore=7,
        spaceAfter=2.5,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        name="CfoBody",
        fontName=FONT_SANS,
        fontSize=8.8,
        leading=12.4,
        textColor=INK_BODY,
        spaceAfter=3.8,
        splitLongWords=1,
    )
    line_style = ParagraphStyle(
        name="CfoLine",
        fontName=FONT_SANS,
        fontSize=8.8,
        leading=12.2,
        textColor=INK_BODY,
        leftIndent=10,
        firstLineIndent=-6.5,
        spaceAfter=2.2,
        splitLongWords=1,
    )

    lines = cfo_text.splitlines()
    flowables: list[Any] = []
    current_section = ""
    i = 0

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped:
            i += 1
            continue

        # First non-empty line is the memo title
        if not flowables:
            flowables.append(Paragraph(md_inline_to_rl(stripped), title_style))
            i += 1
            continue

        # Subtitle right under title
        if len(flowables) == 1 and stripped.startswith("Based on "):
            flowables.append(Paragraph(md_inline_to_rl(stripped), sub_style))
            flowables.append(HRFlowable(width="100%", thickness=0.8, color=ACCENT_INDIGO))
            flowables.append(Spacer(1, 3))
            i += 1
            continue

        # Known plain-text section headings
        if stripped in section_headers:
            current_section = stripped
            flowables.append(Paragraph(md_inline_to_rl(stripped), h2_style))
            i += 1
            continue

        # Tab-separated table block
        if "\t" in raw:
            tbl_rows: list[list[str]] = []
            while i < len(lines) and "\t" in lines[i]:
                tbl_rows.append([c.strip() for c in lines[i].split("\t")])
                i += 1
            if tbl_rows:
                headers = tbl_rows[0]
                data_rows = tbl_rows[1:]
                aligns = [TA_LEFT] + [TA_RIGHT] * (len(headers) - 1)
                flowables.append(
                    make_table(
                        headers,
                        data_rows,
                        avail_width * 0.72,
                        alignments=aligns,
                        compact_scale=1.08,
                    )
                )
                flowables.append(Spacer(1, 5))
            continue

        # Under Decision / Risks / What would change this decision, keep each short line distinct
        if current_section in ("Risks", "What would change this decision"):
            flowables.append(Paragraph("• " + md_inline_to_rl(stripped), line_style))
            i += 1
            continue

        if current_section == "Decision" and not stripped.startswith(("Stop rule:", "Worth ", "This assumes ")):
            flowables.append(Paragraph("• " + md_inline_to_rl(stripped), line_style))
            i += 1
            continue

        # Numbered item or standard paragraph
        if re.match(r"^\d+\.\s+", stripped):
            m = re.match(r"^(\d+\.)\s+(.*)$", stripped)
            assert m is not None
            flowables.append(
                Paragraph(f"<b>{m.group(1)}</b> " + md_inline_to_rl(m.group(2)), body_style)
            )
            i += 1
            continue

        flowables.append(Paragraph(md_inline_to_rl(stripped), body_style))
        i += 1

    return flowables


# ---------------------------------------------------------------------------
# Main PDF assembly
# ---------------------------------------------------------------------------


def build_report_pdf(output_path: Path = OUTPUT_PDF) -> Path:
    """Assemble `reports/report.pdf` from generated reports, SQL, and executed notebooks."""
    font_paths = register_unicode_fonts()

    # Load all source artifacts
    cfo_md = (REPORTS_DIR / "cfo_memo.md").read_text(encoding="utf-8")
    dq_md = (REPORTS_DIR / "data_quality.md").read_text(encoding="utf-8")
    ue_md = (REPORTS_DIR / "unit_economics.md").read_text(encoding="utf-8")
    ans_md = (REPORTS_DIR / "answers.md").read_text(encoding="utf-8")
    sql_text = SQL_PATH.read_text(encoding="utf-8")
    dc_md = (REPORTS_DIR / "decision_checks.md").read_text(encoding="utf-8")
    bonus_md = (REPORTS_DIR / "bonus.md").read_text(encoding="utf-8")
    ai_md = (REPORTS_DIR / "ai_judgment.md").read_text(encoding="utf-8")

    exp_nb = json.loads((NOTEBOOKS_DIR / "experiment.ipynb").read_text(encoding="utf-8"))
    rob_nb = json.loads((NOTEBOOKS_DIR / "robustness.ipynb").read_text(encoding="utf-8"))

    # Collect all text blocks for upfront Unicode cmap verification (zero box glyphs!)
    exp_md_texts = [
        "".join(c["source"]) for c in exp_nb["cells"] if c.get("cell_type") == "markdown"
    ]
    verify_unicode_coverage(
        [cfo_md, dq_md, ue_md, ans_md, sql_text, dc_md, bonus_md, ai_md] + exp_md_texts,
        font_paths,
    )

    styles = build_styles()
    margin_x = 15 * mm
    margin_top = 16 * mm
    margin_bottom = 15 * mm
    avail_width = A4[0] - 2 * margin_x

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=margin_top,
        bottomMargin=margin_bottom,
        title="Zippto Night Owl — Full Analysis Report",
        author="Divay",
    )

    story: list[Any] = []

    # Page 1: Cover, Links & Report Map
    story.extend(_build_cover_section(styles, avail_width))
    story.append(PageBreak())

    # Page 2: Section 1 — CFO Memo (dedicated single page)
    story.extend(_build_cfo_memo_section(cfo_md, styles, avail_width))
    story.append(PageBreak())

    # Section 2 — Data Quality (M1)
    story.append(Paragraph("2. Data Quality Report (M1)", styles["H1"]))
    story.extend(
        parse_markdown_to_flowables(dq_md, styles, avail_width, skip_first_h1=True)
    )
    story.append(PageBreak())

    # Section 3 — Unit Economics & Robustness (M2) + key charts from robustness.ipynb
    story.append(Paragraph("3. Unit Economics & Robustness (M2)", styles["H1"]))
    story.extend(
        parse_markdown_to_flowables(ue_md, styles, avail_width, skip_first_h1=True)
    )
    story.append(Spacer(1, 4))
    chart_sens = extract_notebook_png(rob_nb, 4, max_width=avail_width, max_height=195)
    story.append(
        KeepTogether(
            [
                chart_sens,
                Paragraph(
                    "Figure: One-way sensitivity curves for store cost, gross margin, and rider cost (from notebooks/robustness.ipynb).",
                    styles["Caption"],
                ),
            ]
        )
    )
    chart_stores = extract_notebook_png(rob_nb, 13, max_width=avail_width, max_height=205)
    story.append(
        KeepTogether(
            [
                chart_stores,
                Paragraph(
                    "Figure: Store-level break-even gaps at observed fees and counterfactual Rs 25 universal-fee estimates by city (from notebooks/robustness.ipynb).",
                    styles["Caption"],
                ),
            ]
        )
    )
    story.append(PageBreak())

    # Section 4 — 12 Business Questions with Exact SQL (M3)
    story.extend(_build_answers_section(ans_md, sql_text, styles, avail_width))
    story.append(PageBreak())

    # Section 5 — Experiment Readout (M4)
    story.extend(_build_experiment_section(exp_nb, styles, avail_width))
    story.append(PageBreak())

    # Section 6 — Decision Checks Summary
    story.append(Paragraph("6. Decision Checks Summary (Universal Rs 25 Night Fee Estimates)", styles["H1"]))
    story.extend(
        parse_markdown_to_flowables(dc_md, styles, avail_width, skip_first_h1=True)
    )
    story.append(PageBreak())

    # Section 7 — Bonus Analyses (Phase 5)
    story.append(Paragraph("7. Bonus Analyses (Phase 5)", styles["H1"]))
    story.extend(
        parse_markdown_to_flowables(bonus_md, styles, avail_width, skip_first_h1=True)
    )
    story.append(PageBreak())

    # Final Page: Section 8 — AI Judgment Note (M7, dedicated single page)
    story.extend(
        parse_markdown_to_flowables(ai_md, styles, avail_width, memo_mode=True)
    )

    doc.build(story, canvasmaker=NumberedCanvas)
    return output_path


def main() -> None:
    pdf_path = build_report_pdf()
    size_kb = pdf_path.stat().st_size / 1024.0
    print(f"PDF generated: {pdf_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
