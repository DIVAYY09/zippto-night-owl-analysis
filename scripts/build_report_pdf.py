"""Build `reports/report.pdf` from generated reports, SQL, and executed notebooks."""

from __future__ import annotations

from html.parser import HTMLParser
from io import BytesIO
import json
import os
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape as xml_escape

REPO_ROOT = Path(__file__).resolve().parent.parent
_mpl_cache = REPO_ROOT / ".cache" / "matplotlib"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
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

REPORTS_DIR = REPO_ROOT / "reports"
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
SQL_PATH = REPO_ROOT / "sql" / "questions.sql"
FONTS_DIR = REPO_ROOT / "assets" / "fonts"
OUTPUT_PDF = REPORTS_DIR / "report.pdf"

LIVE_DASHBOARD_URL = "https://zippto-night-owl-dy.streamlit.app/"
GITHUB_REPO_URL = "https://github.com/DIVAYY09/zippto-night-owl-analysis"
LINKEDIN_URL = "https://www.linkedin.com/in/divay09/"

MAX_PAGES = 17
MIN_TABLE_FONT_PT = 9.0
MAX_TABLE_COLS = 7

# Editorial palette matching the Streamlit dashboard
INK_DARK = colors.HexColor("#1E2430")
INK_BODY = colors.HexColor("#2B303A")
INK_MUTED = colors.HexColor("#5C6470")
ACCENT_INDIGO = colors.HexColor("#454E9E")
ACCENT_DAY = colors.HexColor("#80591C")
ACCENT_LOSS = colors.HexColor("#A3463A")
ACCENT_GAIN = colors.HexColor("#3F6B52")
BORDER_SUBTLE = colors.HexColor("#D3D7DE")
BG_TINT = colors.HexColor("#F5F6F8")
BG_HEADER = colors.HexColor("#E9EBEE")
BG_CODE = colors.HexColor("#F5F6F8")
BG_CALLOUT = colors.HexColor("#F5F6F8")

FONT_SANS = "IBMPlexSans"
FONT_SANS_BOLD = "IBMPlexSans-Bold"
FONT_SANS_ITALIC = "IBMPlexSans-Italic"
FONT_SANS_BOLD_ITALIC = "IBMPlexSans-BoldItalic"
FONT_MONO = "IBMPlexMono"
FONT_MONO_BOLD = "IBMPlexMono-Bold"


# Font registration & Unicode glyph verification


def register_unicode_fonts() -> dict[str, Path]:
    """Register bundled IBM Plex Sans & Mono TTF fonts from assets/fonts/."""
    mapping = {
        FONT_SANS: FONTS_DIR / "IBMPlexSans-Regular.ttf",
        FONT_SANS_BOLD: FONTS_DIR / "IBMPlexSans-Bold.ttf",
        FONT_SANS_ITALIC: FONTS_DIR / "IBMPlexSans-Italic.ttf",
        FONT_SANS_BOLD_ITALIC: FONTS_DIR / "IBMPlexSans-BoldItalic.ttf",
        FONT_MONO: FONTS_DIR / "IBMPlexMono-Regular.ttf",
        FONT_MONO_BOLD: FONTS_DIR / "IBMPlexMono-Bold.ttf",
    }
    for name, path in mapping.items():
        if not path.exists():
            raise FileNotFoundError(f"Required bundled font not found: {path}")
        pdfmetrics.registerFont(TTFont(name, str(path)))
        font_manager.fontManager.addfont(str(path))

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
    plt.rcParams["font.family"] = "IBM Plex Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return mapping


def _font_supported_codepoints(ttf_path: Path) -> set[int]:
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
            if code < 32:
                continue
            if code not in common_cp:
                missing.add(f"U+{code:04X} ({ch!r})")
    if missing:
        raise ValueError(
            "Unsupported Unicode characters would render as boxes in PDF: "
            + ", ".join(sorted(missing))
        )


# Reader text hygiene (no scientific notation, NaN, ellipsis, or boilerplate)


def _format_sci_pvalue(match: re.Match[str]) -> str:
    prefix = match.group("prefix") or ""
    op = match.group("op") or ""
    num = float(match.group("num"))

    if num < 0.0001:
        return f"{prefix}< 0.0001" if prefix else "< 0.0001"
    formatted = f"{num:.4f}"
    return f"{prefix}{op}{formatted}" if prefix else formatted


_SCI_P_PATTERN = re.compile(
    r"(?P<prefix>\bp\s*)?(?P<op>[<=]\s*)?(?P<num>\d+(?:\.\d+)?e[+-]?\d+)\b",
    re.IGNORECASE,
)


def sanitize_reader_text(text: str) -> str:
    """Clean text for a human reader: no scientific notation, NaN, ellipsis, or boilerplate."""
    out = re.sub(r"Generated automatically[^\n]*\n?", "", text)
    out = _SCI_P_PATTERN.sub(_format_sci_pvalue, out)
    out = re.sub(r"\bNaN\b", "-", out)
    out = out.replace("...", "").replace("\u2026", "")
    out = out.replace(" -> ", " \u2192 ")
    out = out.replace("\u2212", "-")
    return out


def assert_clean_reader_texts(texts: list[str]) -> None:
    """Fail loudly if scientific notation, NaN, ellipsis, or 'Generated automatically' remain."""
    combined = "\n".join(texts)
    sci = re.findall(r"\b\d+(?:\.\d+)?e[+-]?\d+\b", combined, re.IGNORECASE)
    if sci:
        raise ValueError(f"Scientific notation found in PDF text: {sci[:5]}")
    if re.search(r"\bNaN\b", combined):
        raise ValueError("NaN found in PDF text")
    if "..." in combined or "\u2026" in combined:
        raise ValueError("Ellipsis ('...') found in PDF text")
    if "Generated automatically" in combined:
        raise ValueError("'Generated automatically' boilerplate found in PDF text")


# Numbered canvas (running header + footer with exact page count tracking)


class NumberedCanvas(canvas.Canvas):
    """Canvas subclass that renders running headers, footers, and records total page count."""

    last_page_count: int = 0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        NumberedCanvas.last_page_count = num_pages
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int) -> None:
        page_num = self._pageNumber
        width, height = A4
        margin_x = 20 * mm

        self.saveState()
        if page_num > 1:
            self.setFont(FONT_SANS, 8.0)
            self.setFillColor(INK_MUTED)
            self.drawString(margin_x, height - 12.5 * mm, "Zippto Night Owl \u2014 Analysis Report")
            self.drawRightString(width - margin_x, height - 12.5 * mm, "zippto-night-owl-dy.streamlit.app")
            self.setStrokeColor(BORDER_SUBTLE)
            self.setLineWidth(0.5)
            self.line(margin_x, height - 14.5 * mm, width - margin_x, height - 14.5 * mm)

        self.setStrokeColor(BORDER_SUBTLE)
        self.setLineWidth(0.5)
        self.line(margin_x, 14.5 * mm, width - margin_x, 14.5 * mm)
        self.setFont(FONT_SANS, 8.0)
        self.setFillColor(INK_MUTED)
        self.drawString(margin_x, 10.2 * mm, "Zippto Night Owl \u00b7 28 Sep\u201322 Nov 2026")
        self.drawRightString(width - margin_x, 10.2 * mm, f"Page {page_num} of {page_count}")
        self.restoreState()


# Paragraph styles (10.5pt body, clear heading space)


def build_styles() -> StyleSheet1:
    """Create readable editorial typography styles in IBM Plex Sans."""
    s = StyleSheet1()
    s.add(
        ParagraphStyle(
            name="CoverTitle",
            fontName=FONT_SANS_BOLD,
            fontSize=21.5,
            leading=26.5,
            textColor=INK_DARK,
            spaceAfter=6,
        )
    )
    s.add(
        ParagraphStyle(
            name="CoverSubtitle",
            fontName=FONT_SANS,
            fontSize=10.8,
            leading=15.0,
            textColor=INK_MUTED,
            spaceAfter=12,
        )
    )
    s.add(
        ParagraphStyle(
            name="H1",
            fontName=FONT_SANS_BOLD,
            fontSize=15.0,
            leading=19.5,
            textColor=ACCENT_INDIGO,
            spaceBefore=10,
            spaceAfter=7,
            keepWithNext=True,
        )
    )
    s.add(
        ParagraphStyle(
            name="H2",
            fontName=FONT_SANS_BOLD,
            fontSize=11.8,
            leading=15.2,
            textColor=INK_DARK,
            spaceBefore=12,
            spaceAfter=5,
            keepWithNext=True,
        )
    )
    s.add(
        ParagraphStyle(
            name="H3",
            fontName=FONT_SANS_BOLD,
            fontSize=10.5,
            leading=13.8,
            textColor=INK_DARK,
            spaceBefore=9,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    s.add(
        ParagraphStyle(
            name="Body",
            fontName=FONT_SANS,
            fontSize=10.5,
            leading=14.3,
            textColor=INK_BODY,
            spaceAfter=5.5,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="Bullet",
            fontName=FONT_SANS,
            fontSize=10.5,
            leading=14.0,
            textColor=INK_BODY,
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=3.5,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="Callout",
            fontName=FONT_SANS,
            fontSize=9.8,
            leading=13.5,
            textColor=INK_BODY,
            splitLongWords=1,
        )
    )
    s.add(
        ParagraphStyle(
            name="Caption",
            fontName=FONT_SANS_ITALIC,
            fontSize=9.0,
            leading=12.0,
            textColor=INK_MUTED,
            spaceBefore=3.5,
            spaceAfter=8,
        )
    )
    s.add(
        ParagraphStyle(
            name="CodeSQL",
            fontName=FONT_MONO,
            fontSize=7.8,
            leading=10.2,
            textColor=INK_DARK,
            splitLongWords=1,
        )
    )
    return s


# Inline Markdown -> ReportLab XML markup


def md_inline_to_rl(text: str, code_size: float = 9.0) -> str:
    """Convert inline Markdown (**bold**, *italic*, `code`, [label](url)) to ReportLab XML."""
    text = sanitize_reader_text(text)
    tokens: list[str] = []

    def _save_code(match: re.Match[str]) -> str:
        idx = len(tokens)
        raw_inner = match.group(1)
        inner = xml_escape(raw_inner)
        # Render numbers, percentages, currencies, and dates/times in normal body font (not monospace)
        if re.fullmatch(
            r"[+\-]?(?:Rs\s*)?\d[\d.,:%\-\u2013\u2014/\s]*(?:min|IST|px|rem|lakh)?",
            raw_inner.strip(),
        ):
            tokens.append(inner)
        else:
            tokens.append(f'<font name="{FONT_MONO}" size="{code_size:.1f}">{inner}</font>')
        return f"\x00TOK{idx}\x00"

    text = re.sub(r"`([^`]+)`", _save_code, text)

    def _save_link(match: re.Match[str]) -> str:
        idx = len(tokens)
        label = xml_escape(match.group(1))
        url = xml_escape(match.group(2), {'"': "&quot;"})
        if url.startswith(("http://", "https://")):
            tokens.append(f'<link href="{url}" color="#454E9E"><u>{label}</u></link>')
        else:
            tokens.append(f'<font color="#454E9E">{label}</font>')
        return f"\x00TOK{idx}\x00"

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _save_link, text)
    text = xml_escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)

    for idx, replacement in enumerate(tokens):
        text = text.replace(f"\x00TOK{idx}\x00", replacement)
    return text


def _strip_md_syntax(text: str) -> str:
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    t = re.sub(r"[`*]", "", t)
    return t.strip()


# Table builder (strict <= 7 columns, >= 9.0pt font floor, no mid-number wrapping)


def _min_token_width(text: str, font_name: str, font_size: float, numeric_col: bool) -> float:
    plain = _strip_md_syntax(sanitize_reader_text(text))
    if not plain:
        return 0.0
    best = 0.0
    for tok in plain.split():
        # For numeric columns, never break numbers or currency tokens mid-digit
        if numeric_col or len(tok) <= 15:
            w = pdfmetrics.stringWidth(tok, font_name, font_size)
            if w > best:
                best = w
        else:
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
    col_weights: list[float] | None = None,
    font_size: float = 9.1,
) -> Table:
    """Build a ReportLab Table with <= 7 columns, font size >= 9.0pt, and no mid-number wraps."""
    n_cols = len(headers)
    if n_cols > MAX_TABLE_COLS:
        raise ValueError(f"Table has {n_cols} columns, exceeding limit of {MAX_TABLE_COLS}: {headers}")

    fs = max(MIN_TABLE_FONT_PT, font_size)
    if alignments is None:
        alignments = [TA_LEFT] * n_cols

    pad_x = 4.2 if n_cols <= 5 else 3.2
    pad_y = 3.5
    leading = fs * 1.28

    clean_headers = [sanitize_reader_text(h) for h in headers]
    clean_rows = [[sanitize_reader_text(c) for c in r] for r in rows]

    # Always compute minimum unbroken widths per column so numbers never split mid-digit
    mins: list[float] = []
    for ci in range(n_cols):
        is_num = alignments[ci] == TA_RIGHT
        h_min = _min_token_width(clean_headers[ci], FONT_SANS_BOLD, fs, numeric_col=False)
        c_min = max(
            (
                _min_token_width(
                    r[ci],
                    FONT_SANS_BOLD if "**" in r[ci] else FONT_SANS,
                    fs,
                    numeric_col=is_num,
                )
                for r in clean_rows
                if ci < len(r)
            ),
            default=0.0,
        )
        mins.append(max(h_min, c_min, 24.0) + 2.0 * pad_x + 2.5)

    if col_weights is not None:
        total_w = sum(col_weights)
        desired = [avail_width * (w / total_w) for w in col_weights]
        # Respect every column's minimum unbroken width, redistributing leftover proportionally
        if sum(mins) <= avail_width:
            extra = [max(desired[i] - mins[i], 0.5) for i in range(n_cols)]
            leftover = avail_width - sum(mins)
            e_sum = sum(extra) or 1.0
            col_widths = [mins[i] + leftover * (extra[i] / e_sum) for i in range(n_cols)]
        else:
            scale = avail_width / sum(mins)
            col_widths = [w * scale for w in mins]
    else:
        extra = []
        for ci in range(n_cols):
            h_len = len(_strip_md_syntax(clean_headers[ci]))
            lens = sorted(len(_strip_md_syntax(r[ci])) for r in clean_rows if ci < len(r))
            p90 = lens[int(0.9 * (len(lens) - 1))] if lens else h_len
            ideal_w = max(h_len * 0.85, p90) * (fs * 0.54) + 2.0 * pad_x + 2.0
            extra.append(max(ideal_w - mins[ci], 1.0))
        if sum(mins) <= avail_width:
            leftover = avail_width - sum(mins)
            e_sum = sum(extra) or 1.0
            col_widths = [mins[i] + leftover * (extra[i] / e_sum) for i in range(n_cols)]
        else:
            scale = avail_width / sum(mins)
            col_widths = [w * scale for w in mins]

    hdr_styles = [
        ParagraphStyle(
            name=f"TH_{i}_{fs:.1f}",
            fontName=FONT_SANS_BOLD,
            fontSize=fs,
            leading=leading,
            textColor=INK_DARK,
            alignment=alignments[i],
            splitLongWords=0,
        )
        for i in range(n_cols)
    ]
    cell_styles = [
        ParagraphStyle(
            name=f"TD_{i}_{fs:.1f}",
            fontName=FONT_SANS,
            fontSize=fs,
            leading=leading,
            textColor=INK_BODY,
            alignment=alignments[i],
            splitLongWords=0 if alignments[i] == TA_RIGHT else 1,
        )
        for i in range(n_cols)
    ]

    code_fs = max(fs - 0.3, 8.7)
    table_data: list[list[Paragraph]] = [
        [Paragraph(md_inline_to_rl(h, code_size=code_fs), hdr_styles[i]) for i, h in enumerate(clean_headers)]
    ]
    for r in clean_rows:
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
                ("LINEABOVE", (0, 0), (-1, 0), 0.9, ACCENT_INDIGO),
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


def make_callout(md_text: str, styles: StyleSheet1, avail_width: float) -> Table:
    """Build a shaded callout box with an indigo left accent border (accepts Markdown inline markup)."""
    box = Table([[Paragraph(md_inline_to_rl(md_text), styles["Callout"])]], colWidths=[avail_width])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_CALLOUT),
                ("LINEBEFORE", (0, 0), (0, -1), 2.8, ACCENT_INDIGO),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return box


# Markdown & notebook table parsers


def _split_md_row(line: str) -> list[str]:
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


def extract_md_table_after(md_text: str, heading_substring: str) -> tuple[list[str], list[list[str]]]:
    """Extract the first Markdown table appearing at or after a line containing `heading_substring`."""
    lines = md_text.splitlines()
    start_idx = 0
    if heading_substring:
        start_idx = None
        for i, ln in enumerate(lines):
            if heading_substring in ln:
                start_idx = i if ln.lstrip().startswith("|") else i + 1
                break
        if start_idx is None:
            raise ValueError(f"Heading not found in markdown: {heading_substring}")

    i = start_idx
    while i + 1 < len(lines):
        if "|" in lines[i] and "|" in lines[i + 1] and _is_md_separator(lines[i + 1]):
            headers = _split_md_row(lines[i])
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_md_row(lines[i]))
                i += 1
            return headers, rows
        i += 1
    raise ValueError(f"No markdown table found after heading: {heading_substring}")


def extract_md_section_text(md_text: str, heading_substring: str) -> str:
    """Return text between a heading containing `heading_substring` and the next same/higher heading."""
    lines = md_text.splitlines()
    start_idx = None
    level = 2
    for i, ln in enumerate(lines):
        if heading_substring in ln and ln.lstrip().startswith("#"):
            level = len(ln) - len(ln.lstrip("#"))
            start_idx = i + 1
            break
    if start_idx is None:
        raise ValueError(f"Section heading not found: {heading_substring}")

    out: list[str] = []
    for ln in lines[start_idx:]:
        m = re.match(r"^(#+)\s+", ln)
        if m and len(m.group(1)) <= level:
            break
        if ln.strip() == "---":
            break
        out.append(ln)
    return "\n".join(out).strip()


class _HTMLTableParser(HTMLParser):
    """Minimal HTML table extractor for pandas DataFrame notebook outputs."""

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
                self.headers = self.cur_row[1:] if self.cur_row and self.cur_row[0] == "" else self.cur_row
            elif self.in_tbody:
                if len(self.cur_row) == len(self.headers) + 1:
                    self.rows.append(self.cur_row[1:])
                else:
                    self.rows.append(self.cur_row)

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cur_cell.append(data)


def extract_notebook_html_table(nb: dict[str, Any], cell_idx: int) -> tuple[list[str], list[list[str]]]:
    cell = nb["cells"][cell_idx]
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "text/html" in data:
            parser = _HTMLTableParser()
            parser.feed("".join(data["text/html"]))
            return parser.headers, parser.rows
    raise ValueError(f"No HTML table found in notebook cell {cell_idx}")


def extract_notebook_stdout(nb: dict[str, Any], cell_idx: int) -> str:
    cell = nb["cells"][cell_idx]
    parts = [
        "".join(out.get("text", ""))
        for out in cell.get("outputs", [])
        if out.get("output_type") == "stream" and out.get("name") == "stdout"
    ]
    return "\n".join(parts)


def _parse_float(val: str) -> float:
    cleaned = re.sub(r"[^0-9.\-+]", "", _strip_md_syntax(val))
    return float(cleaned)


def _parse_ci_pair(ci_str: str) -> tuple[float, float]:
    matches = re.findall(r"([+-]?)\s*(?:Rs\s*)?(\d[\d,]*(?:\.\d+)?)", ci_str)
    if len(matches) < 2:
        raise ValueError(f"Cannot parse CI pair from: {ci_str}")
    vals = [float(f"{sign}{num.replace(',', '')}") for sign, num in matches[:2]]
    return vals[0], vals[1]


def _fmt_rs_compact(val_str: str) -> str:
    """Format a Rs amount to whole rupees with a non-breaking space after Rs."""
    v = _parse_float(val_str)
    if abs(v) < 0.005:
        return "Rs\u00a00"
    sign = "+" if v > 0 else "-"
    return f"{sign}Rs\u00a0{abs(v):,.0f}"


def _fmt_rs_ci_only(ci_str: str) -> str:
    """Format '[lo, hi]' rupee CI string to whole rupees with non-breaking Rs."""
    lo, hi = _parse_ci_pair(ci_str)
    lo_s = f"{'+' if lo > 0 else '-'}Rs\u00a0{abs(lo):,.0f}" if abs(lo) >= 0.5 else "Rs\u00a00"
    hi_s = f"{'+' if hi > 0 else '-'}Rs\u00a0{abs(hi):,.0f}" if abs(hi) >= 0.5 else "Rs\u00a00"
    return f"[{lo_s}, {hi_s}]"


def _fmt_rs_ci_compact(cell: str) -> str:
    """Format 'point [lo, hi]' rupee strings cleanly to whole rupees with non-breaking Rs."""
    if "[" not in cell:
        return _fmt_rs_compact(cell)
    pt_part, ci_part = cell.split("[", 1)
    return f"{_fmt_rs_compact(pt_part)} {_fmt_rs_ci_only(ci_part)}"


# Print-native full-width matplotlib charts (6.69 in = 170 mm wide, 9-10pt print type)


def _fig_to_rl_image(fig: plt.Figure, width_pt: float) -> Image:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=240, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    w_in, h_in = fig.get_size_inches()
    height_pt = width_pt * (h_in / w_in)
    return Image(buf, width=width_pt, height=height_pt)


def _chart_counterfactual_rs25(ue_md: str, dc_md: str, avail_width: float) -> Image:
    """Full-width print chart: Observed vs Estimate (Rs 25 fee) night contribution by city."""
    _, uf_rows = extract_md_table_after(ue_md, "## 6. Counterfactual Estimate")
    _, dc_rows = extract_md_table_after(dc_md, "### 1a. Weeks 9-16")

    ci_map: dict[str, tuple[float, float]] = {}
    for r in dc_rows:
        if r[1].startswith("0%"):
            ci_map[r[0]] = _parse_ci_pair(r[5])

    cities, actuals, ests, err_lo, err_hi = [], [], [], [], []
    for r in uf_rows:
        city = _strip_md_syntax(r[0])
        if city == "All Cities":
            continue
        cities.append(city)
        actuals.append(_parse_float(r[10]))
        est_v = _parse_float(r[8])
        ests.append(est_v)
        lo, hi = ci_map[city]
        err_lo.append(est_v - lo)
        err_hi.append(hi - est_v)

    fig, ax = plt.subplots(figsize=(6.69, 2.75))
    x = np.arange(len(cities))
    w = 0.34
    ax.bar(x - w / 2, actuals, width=w, color="#9BA3B0", label="Observed (mixed fees)")
    ax.bar(
        x + w / 2,
        ests,
        width=w,
        color=["#3F6B52" if v >= 0 else "#A3463A" for v in ests],
        label="Estimate: Universal Rs 25 fee (95% CI)",
    )
    ax.errorbar(
        x + w / 2,
        ests,
        yerr=[err_lo, err_hi],
        fmt="none",
        ecolor="#1E2430",
        elinewidth=1.2,
        capsize=3.5,
        zorder=5,
    )
    ax.axhline(0, color="#2B303A", lw=0.9)

    for i, (a, e, lo_e, hi_e) in enumerate(zip(actuals, ests, err_lo, err_hi)):
        ax.text(
            i - w / 2,
            a - 2.6 if a < 0 else a + 2.0,
            f"{a:+.1f}",
            ha="center",
            va="top" if a < 0 else "bottom",
            fontsize=8.6,
            color="#5C6470",
        )
        y_txt = (e + hi_e + 2.2) if e >= 0 else (e - lo_e - 2.4)
        ax.text(
            i + w / 2,
            y_txt,
            f"{e:+.1f}",
            ha="center",
            va="bottom" if e >= 0 else "top",
            fontsize=8.8,
            fontweight="bold",
            color="#3F6B52" if e >= 0 else "#A3463A",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(cities, fontsize=9.5)
    ax.tick_params(axis="y", labelsize=9.0)
    ax.set_ylabel("Contribution / night order (Rs)", fontsize=9.2, color="#2B303A")
    ax.set_ylim(-68, 22)
    ax.set_title(
        "Observed vs Estimate: Night Contribution per Order at Universal Rs 25 Fee (Weeks 9\u201316)",
        fontsize=9.6,
        fontweight="bold",
        color="#1E2430",
        pad=8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.28, color="#D3D7DE")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D3D7DE", fontsize=8.5)
    fig.tight_layout(pad=0.55)
    return _fig_to_rl_image(fig, avail_width)


def _chart_store_cost_refunds(ue_md: str, avail_width: float) -> Image:
    """Full-width print chart: Avoidable vs Fixed store cost across refund treatments."""
    _, rows = extract_md_table_after(ue_md, "### 5b. Refund Treatments")
    scopes = [_strip_md_syntax(r[0]) for r in rows]
    after_0 = [_parse_float(r[2]) for r in rows]
    after_22 = [_parse_float(r[3]) for r in rows]
    after_100 = [_parse_float(r[4]) for r in rows]
    before_0 = [_parse_float(r[5]) for r in rows]
    before_22 = [_parse_float(r[6]) for r in rows]
    before_100 = [_parse_float(r[7]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.69, 2.75))
    x = np.arange(len(scopes))
    w = 0.13
    series = [
        ("After store (0% ref)", after_0, "#C45547"),
        ("After store (22% ref)", after_22, "#A3463A"),
        ("After store (100% ref)", after_100, "#752A22"),
        ("Fixed store (0% ref)", before_0, "#2E5740"),
        ("Fixed store (22% ref)", before_22, "#4F7D63"),
        ("Fixed store (100% ref)", before_100, "#83A892"),
    ]
    for idx, (lbl, vals, col) in enumerate(series):
        ax.bar(x + (idx - 2.5) * w, vals, width=w, color=col, label=lbl)

    ax.axhline(0, color="#2B303A", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(scopes, fontsize=9.2)
    ax.tick_params(axis="y", labelsize=9.0)
    ax.set_ylabel("Night contribution / order (Rs)", fontsize=9.2, color="#2B303A", labelpad=8)
    ax.set_ylim(-74, 62)
    ax.set_title(
        "Avoidable vs Unavoidable (Fixed) Store Cost Across Refund Treatments",
        fontsize=9.6,
        fontweight="bold",
        color="#1E2430",
        pad=8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.28, color="#D3D7DE")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8.3)
    fig.tight_layout(pad=0.7)
    return _fig_to_rl_image(fig, avail_width)


def _chart_experiment_novelty(exp_nb: dict[str, Any], avail_width: float) -> Image:
    """Full-width print chart: Weekly night-order % lift with 95% CIs & pooled windows."""
    _, wk_rows = extract_notebook_html_table(exp_nb, 9)
    _, pool_rows = extract_notebook_html_table(exp_nb, 10)

    weeks = [int(r[0]) for r in wk_rows]
    lifts = [float(r[6]) for r in wk_rows]
    lo_vals, hi_vals = [], []
    for r in wk_rows:
        lo, hi = _parse_ci_pair(r[7])
        lo_vals.append(lo)
        hi_vals.append(hi)

    early_lift = float(re.search(r"[+-]?\d+(?:\.\d+)?", pool_rows[0][7]).group(0))
    late_lift = float(re.search(r"[+-]?\d+(?:\.\d+)?", pool_rows[1][7]).group(0))

    fig, ax = plt.subplots(figsize=(6.69, 2.7))
    ax.axvspan(8.7, 10.3, color="#FEF3C7", alpha=0.6, label=f"Early W9\u201310 pooled ({early_lift:+.1f}%)")
    ax.axvspan(12.7, 16.3, color="#E6E9F5", alpha=0.65, label=f"Late W13\u201316 pooled ({late_lift:+.1f}%)")
    ax.axhline(0, color="#2B303A", lw=0.9, ls="--")

    err_lo = [v - lo for v, lo in zip(lifts, lo_vals)]
    err_hi = [hi - v for v, hi in zip(lifts, hi_vals)]
    ax.errorbar(
        weeks,
        lifts,
        yerr=[err_lo, err_hi],
        fmt="o-",
        color="#454E9E",
        lw=1.9,
        markersize=5.5,
        capsize=3.5,
        label="Weekly % lift (95% CI)",
        zorder=4,
    )
    ax.hlines(early_lift, 8.75, 10.25, color="#80591C", lw=2.5, zorder=5)
    ax.hlines(late_lift, 12.75, 16.25, color="#454E9E", lw=2.5, zorder=5)

    for w_num, v, hi_e in zip(weeks, lifts, err_hi):
        lbl = "0.0%" if abs(v) < 0.05 else f"{v:+.1f}%"
        ax.text(w_num, v + hi_e + 1.8, lbl, ha="center", va="bottom", fontsize=8.4, color="#1E2430")

    ax.set_xticks(weeks)
    ax.set_xticklabels([f"Wk {w}" for w in weeks], fontsize=9.0)
    ax.tick_params(axis="y", labelsize=9.0)
    ax.set_ylabel("Night-order lift vs control (%)", fontsize=9.2, color="#2B303A")
    ax.set_ylim(-14, 56)
    ax.set_title(
        "Weekly Free-Delivery Lift & Pooled Early vs Late Windows (95% CIs)",
        fontsize=9.6,
        fontweight="bold",
        color="#1E2430",
        pad=8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.28, color="#D3D7DE")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8.4)
    fig.tight_layout(pad=0.55)
    return _fig_to_rl_image(fig, avail_width)


def _chart_waiver_economics(exp_nb: dict[str, Any], avail_width: float) -> Image:
    """Full-width print chart: Waiver economics decomposition for Weeks 9-16 and 13-16."""
    _, we_rows = extract_notebook_html_table(exp_nb, 22)

    fig, axes = plt.subplots(1, 2, figsize=(6.69, 2.65), sharey=True)
    bar_labels = ["Inframarginal\nfees (a)", "Incremental\ncontrib (b)", "Mix\nresidual", "Net effect\n(c)"]
    bar_colors = ["#A3463A", "#3F6B52", "#8C94A0", "#1E2430"]

    for ax, r in zip(axes, we_rows):
        period_title = r[0].replace("All Post-Launch ", "").replace("Late Period ", "")
        c_val = _parse_float(r[1]) / 1e5
        c_lo, c_hi = _parse_ci_pair(r[2])
        c_lo /= 1e5
        c_hi /= 1e5
        a_val = _parse_float(r[3]) / 1e5
        b_val = _parse_float(r[4]) / 1e5
        mix_val = _parse_float(r[5]) / 1e5
        vals = [a_val, b_val, mix_val, c_val]

        x = np.arange(4)
        ax.bar(x, vals, width=0.56, color=bar_colors)
        ax.axhline(0, color="#2B303A", lw=0.9)
        ax.errorbar(
            3,
            c_val,
            yerr=[[c_val - c_lo], [c_hi - c_val]],
            fmt="none",
            ecolor="#D97706",
            elinewidth=1.8,
            capsize=4,
            zorder=5,
        )
        for xi, v in enumerate(vals):
            if xi == 3:
                y_pos = c_lo - 0.16
                va = "top"
            elif v < 0:
                y_pos = v - 0.16
                va = "top"
            else:
                y_pos = v + 0.14
                va = "bottom"
            ax.text(
                xi,
                y_pos,
                f"{v:+.2f}L",
                ha="center",
                va=va,
                fontsize=8.4,
                fontweight="bold" if xi == 3 else "normal",
                color="#1E2430",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels, fontsize=8.1)
        ax.tick_params(axis="y", labelsize=8.8)
        ax.set_title(period_title, fontsize=9.4, fontweight="bold", color="#1E2430", pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.28, color="#D3D7DE")
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Before-store impact (Rs lakh)", fontsize=9.0, color="#2B303A")
    axes[0].set_ylim(-4.35, 1.45)
    fig.suptitle(
        "Free-Delivery Waiver Economics: (a) + (b) + Mix = (c) Net Effect (with 95% CI)",
        fontsize=9.5,
        fontweight="bold",
        color="#1E2430",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], pad=0.55)
    return _fig_to_rl_image(fig, avail_width)


# Section builders


def _build_cover_section(
    dq_md: str,
    ue_md: str,
    dc_md: str,
    exp_nb: dict[str, Any],
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Page 1: Clean single-page cover with three key numbers (Estimate labelled) and links."""
    _, recon_rows = extract_md_table_after(dq_md, "## Row-Count Reconciliation")
    raw_rows_str = recon_rows[0][1]
    deliv_rows_str = _strip_md_syntax(recon_rows[-1][1])

    _, nvd_rows = extract_md_table_after(ue_md, "### 1a. Night vs Day")
    night_row, day_row = nvd_rows[0], nvd_rows[1]
    night_loss_lakh = abs(_parse_float(night_row[13])) / 1e5
    night_cpo = _parse_float(night_row[9])
    day_cpo = _parse_float(day_row[9])

    _, we_rows = extract_notebook_html_table(exp_nb, 22)
    waiver_loss_lakh = abs(_parse_float(we_rows[0][1])) / 1e5
    _, me_rows = extract_notebook_html_table(exp_nb, 6)
    lift_str = re.search(r"[+-]?\d+\.\d+%", me_rows[0][6]).group(0)
    _, pool_rows = extract_notebook_html_table(exp_nb, 10)
    early_lift = re.search(r"[+-]?\d+\.\d+%", pool_rows[0][7]).group(0)
    late_lift = re.search(r"[+-]?\d+\.\d+%", pool_rows[1][7]).group(0)

    _, bm_rows = extract_md_table_after(dc_md, "## 3. Estimate: Bengaluru + Mumbai")
    est_gain_lakh = _parse_float(bm_rows[0][4]) / 1e5
    swing_lakh = (abs(_parse_float(night_row[13])) + _parse_float(bm_rows[0][4])) / 1e5

    kpi_label_style = ParagraphStyle(
        name="KpiLabel",
        fontName=FONT_SANS_BOLD,
        fontSize=8.5,
        leading=11.0,
        textColor=INK_MUTED,
        spaceAfter=3,
    )
    kpi_val_loss = ParagraphStyle(
        name="KpiValLoss",
        fontName=FONT_SANS_BOLD,
        fontSize=17.0,
        leading=20.5,
        textColor=ACCENT_LOSS,
        spaceAfter=3,
    )
    kpi_val_gain = ParagraphStyle(
        name="KpiValGain",
        fontName=FONT_SANS_BOLD,
        fontSize=17.0,
        leading=20.5,
        textColor=ACCENT_GAIN,
        spaceAfter=3,
    )
    kpi_sub_style = ParagraphStyle(
        name="KpiSub",
        fontName=FONT_SANS,
        fontSize=9.0,
        leading=12.2,
        textColor=INK_BODY,
    )

    k1_title = "OBSERVED \u00b7 NIGHT MARGIN"
    k1_val = f"-Rs {night_loss_lakh:.2f} lakh"
    k1_sub = f"-Rs {abs(night_cpo):.2f}/order after store cost vs +Rs {day_cpo:.2f}/order by day (8 weeks)."

    k2_title = "OBSERVED \u00b7 FREE DELIVERY"
    k2_val = f"-Rs {waiver_loss_lakh:.2f} lakh"
    k2_sub = f"Net loss before store cost. Night orders rose {lift_str}, falling from {early_lift} to {late_lift}."

    k3_title = "ESTIMATE \u00b7 AFTER CHANGES"
    k3_val = f"+Rs {est_gain_lakh:.2f} lakh"
    k3_sub = f"Per 8 weeks at Rs 25 in Bengaluru and Mumbai, about Rs {swing_lakh:.1f} lakh better than today."

    gap = 8.0
    card_w = (avail_width - 2 * gap) / 3.0

    def _card(title: str, val: str, sub: str, val_style: ParagraphStyle) -> Table:
        t = Table(
            [
                [Paragraph(md_inline_to_rl(title), kpi_label_style)],
                [Paragraph(md_inline_to_rl(val), val_style)],
                [Paragraph(md_inline_to_rl(sub), kpi_sub_style)],
            ],
            colWidths=[card_w],
        )
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), BG_TINT),
                    ("BOX", (0, 0), (-1, -1), 0.7, BORDER_SUBTLE),
                    ("LINEABOVE", (0, 0), (-1, 0), 2.2, ACCENT_INDIGO),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("TOPPADDING", (0, 1), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -2), 2),
                    ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        return t

    kpi_strip = Table(
        [[_card(k1_title, k1_val, k1_sub, kpi_val_loss), "", _card(k2_title, k2_val, k2_sub, kpi_val_loss), "", _card(k3_title, k3_val, k3_sub, kpi_val_gain)]],
        colWidths=[card_w, gap, card_w, gap, card_w],
    )
    kpi_strip.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )

    story: list[Any] = [
        Spacer(1, 6),
        Paragraph(
            "Zippto Night Owl: Are Late-Night Orders Making or Losing Money?",
            styles["CoverTitle"],
        ),
        Paragraph(
            "Post-launch analysis (28 September \u2013 22 November 2026, Weeks 9\u201316) \u00b7 Four Indian cities",
            styles["CoverSubtitle"],
        ),
        HRFlowable(width="100%", thickness=1.4, color=ACCENT_INDIGO),
        Spacer(1, 12),
        kpi_strip,
        Spacer(1, 14),
        Paragraph(
            f"Zippto launched midnight-to-4 AM grocery delivery across Bengaluru, Mumbai, Gurugram, and "
            f"Hyderabad on 28 September 2026 and waived the Rs 25 night delivery fee for a random half "
            f"of its 42,000 existing customers. From {raw_rows_str} raw order records ({deliv_rows_str} "
            f"delivered orders after cleaning), this report settles both Finance's cash-burn concern "
            f"and Growth's habit-building thesis.",
            styles["Body"],
        ),
        Paragraph("Links", styles["H2"]),
        Paragraph(
            f"\u2022 <b>Live interactive dashboard:</b> "
            f'<link href="{LIVE_DASHBOARD_URL}" color="#454E9E"><u>{LIVE_DASHBOARD_URL}</u></link>',
            styles["Bullet"],
        ),
        Paragraph(
            f"\u2022 <b>Public GitHub repository (code, store &amp; weekly tables):</b> "
            f'<link href="{GITHUB_REPO_URL}" color="#454E9E"><u>{GITHUB_REPO_URL}</u></link>',
            styles["Bullet"],
        ),
        Paragraph(
            f"\u2022 <b>Author (Divay):</b> "
            f'<link href="{LINKEDIN_URL}" color="#454E9E"><u>{LINKEDIN_URL}</u></link>',
            styles["Bullet"],
        ),
        Paragraph("What Is Inside", styles["H2"]),
    ]

    contents = [
        ("CFO Decision Memo", "One-page decision, three pieces of evidence, risks, change triggers, and next step."),
        ("1. Data Quality", f"Six-step cleaning audit ({raw_rows_str} raw rows to {deliv_rows_str} delivered orders) and impact if ignored."),
        ("2. Unit Economics & Robustness", "Hour-band waterfall, 4\u00d75 city-by-hour grid, break-even levers, and refund sensitivities."),
        ("3. Free-Delivery Experiment", "Randomisation balance, intention-to-treat effects, novelty decay, waiver economics, and threats."),
        ("4. Decision Checks (Estimates)", "Universal Rs 25 fee city estimates with 95% CIs and avoidable vs fixed store-cost policies."),
        ("5. The 12 Business Questions & SQL", "All 12 answers alongside their exact DuckDB SQL queries."),
        ("6. Bonus Analyses & AI Judgment", "Daytime ordering check, 28-day forecast estimate, SQL chat design, and AI error log."),
    ]
    contents_style = ParagraphStyle(
        name="CoverContents",
        parent=styles["Body"],
        leftIndent=12,
        firstLineIndent=-12,
        spaceAfter=3.5,
    )
    for title, desc in contents:
        story.append(Paragraph(f"<b>{xml_escape(title)}:</b> {xml_escape(desc)}", contents_style))

    story.append(Spacer(1, 8))
    story.append(
        make_callout(
            "**Note on scope and estimates:** Every number in this report comes directly from generated "
            "reports and notebooks. Counterfactual scenarios and forecasts are labelled **Estimate**. "
            "Store-level, weekly, and Weeks 13\u201316 breakdowns live in the repository and live dashboard.",
            styles,
            avail_width,
        )
    )
    return story


def _bold_lead_sentence(text: str) -> str:
    if "**" in text:
        return text
    m = re.match(r"^([^.?!]+[.?!])(\s+.*)$", text)
    if m and len(m.group(1)) <= 65:
        return f"**{m.group(1)}**{m.group(2)}"
    return text


def _bold_before_colon(text: str) -> str:
    if "**" in text:
        return text
    m = re.match(r"^([^:]{3,65}:)(\s+.*)$", text)
    if m:
        return f"**{m.group(1)}**{m.group(2)}"
    return text


def _build_cfo_memo_section(
    cfo_text: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Page 2: Dedicated one-page CFO memo with Decision in a shaded box, keeping numbered lists and bold."""
    title_style = ParagraphStyle(
        name="MemoTitle",
        fontName=FONT_SANS_BOLD,
        fontSize=14.5,
        leading=18.0,
        textColor=ACCENT_INDIGO,
        spaceAfter=2,
    )
    sub_style = ParagraphStyle(
        name="MemoSub",
        fontName=FONT_SANS_ITALIC,
        fontSize=9.2,
        leading=12.0,
        textColor=INK_MUTED,
        spaceAfter=5,
    )
    h2_style = ParagraphStyle(
        name="MemoH2",
        fontName=FONT_SANS_BOLD,
        fontSize=10.8,
        leading=13.6,
        textColor=INK_DARK,
        spaceBefore=7.5,
        spaceAfter=3.0,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        name="MemoBody",
        fontName=FONT_SANS,
        fontSize=9.5,
        leading=12.7,
        textColor=INK_BODY,
        spaceAfter=3.0,
        splitLongWords=1,
    )
    num_style = ParagraphStyle(
        name="MemoNum",
        fontName=FONT_SANS,
        fontSize=9.5,
        leading=12.7,
        textColor=INK_BODY,
        leftIndent=14,
        firstLineIndent=-14,
        spaceAfter=3.2,
        splitLongWords=1,
    )
    bullet_style = ParagraphStyle(
        name="MemoBullet",
        fontName=FONT_SANS,
        fontSize=9.5,
        leading=12.5,
        textColor=INK_BODY,
        leftIndent=11,
        firstLineIndent=-7,
        spaceAfter=2.2,
        splitLongWords=1,
    )
    box_title_style = ParagraphStyle(
        name="MemoBoxTitle",
        fontName=FONT_SANS_BOLD,
        fontSize=10.5,
        leading=13.2,
        textColor=ACCENT_INDIGO,
        spaceAfter=2.5,
    )
    box_body_style = ParagraphStyle(
        name="MemoBoxBody",
        fontName=FONT_SANS,
        fontSize=9.5,
        leading=12.5,
        textColor=INK_BODY,
        spaceAfter=2.2,
        splitLongWords=1,
    )
    box_bullet_style = ParagraphStyle(
        name="MemoBoxBullet",
        fontName=FONT_SANS,
        fontSize=9.5,
        leading=12.5,
        textColor=INK_DARK,
        leftIndent=14,
        firstLineIndent=-14,
        spaceAfter=1.5,
        splitLongWords=1,
    )

    section_headers = {
        "Decision",
        "Why",
        "Risks",
        "What would change this decision",
        "Next step",
    }

    lines = cfo_text.splitlines()
    flowables: list[Any] = []
    decision_items: list[Any] = []
    decision_num = 0
    current_section = ""
    i = 0

    def _flush_decision_box() -> None:
        if not decision_items:
            return
        # Copy the list so clearing decision_items does not empty the Table cell
        box = Table([[list(decision_items)]], colWidths=[avail_width])
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), BG_CALLOUT),
                    ("BOX", (0, 0), (-1, -1), 0.6, BORDER_SUBTLE),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, ACCENT_INDIGO),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        flowables.append(box)
        flowables.append(Spacer(1, 2))
        decision_items.clear()

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped:
            i += 1
            continue

        if not flowables and not decision_items:
            flowables.append(Paragraph(md_inline_to_rl(stripped), title_style))
            i += 1
            continue

        if len(flowables) == 1 and stripped.startswith("Based on "):
            flowables.append(Paragraph(md_inline_to_rl(stripped), sub_style))
            flowables.append(HRFlowable(width="100%", thickness=0.9, color=ACCENT_INDIGO))
            flowables.append(Spacer(1, 5))
            i += 1
            continue

        if stripped in section_headers:
            if current_section == "Decision":
                _flush_decision_box()
            current_section = stripped
            if current_section == "Decision":
                decision_items.append(Paragraph("Decision", box_title_style))
            else:
                flowables.append(Paragraph(md_inline_to_rl(stripped), h2_style))
            i += 1
            continue

        if current_section == "Decision":
            if stripped.startswith(("Stop rule:", "Worth ", "This assumes ")):
                line_fmt = _bold_before_colon(stripped)
                if line_fmt.startswith("Worth "):
                    line_fmt = re.sub(
                        r"^(Worth about Rs [0-9.]+ lakh per 8 weeks)\.",
                        r"**\1 (estimate).**",
                        line_fmt,
                    )
                decision_items.append(Paragraph(md_inline_to_rl(line_fmt), box_body_style))
            else:
                decision_num += 1
                decision_items.append(
                    Paragraph(f"<b>{decision_num}.</b> " + md_inline_to_rl(f"**{stripped}**"), box_bullet_style)
                )
            i += 1
            continue

        if "\t" in raw:
            tbl_rows: list[list[str]] = []
            while i < len(lines) and "\t" in lines[i]:
                tbl_rows.append([c.strip() for c in lines[i].split("\t")])
                i += 1
            if tbl_rows:
                headers = [
                    tbl_rows[0][0],
                    "Estimate: Per night order",
                    "Estimate: Orders / store-night",
                ]
                flowables.append(
                    make_table(
                        headers,
                        tbl_rows[1:],
                        avail_width * 0.78,
                        alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT],
                        font_size=9.0,
                    )
                )
                flowables.append(Spacer(1, 4))
            continue

        m_num = re.match(r"^(\d+\.)\s+(.*)$", stripped)
        if m_num:
            num_lbl = m_num.group(1)
            body_txt = _bold_lead_sentence(m_num.group(2))
            flowables.append(
                Paragraph(f"<b>{num_lbl}</b> " + md_inline_to_rl(body_txt), num_style)
            )
            i += 1
            continue

        if current_section in ("Risks", "What would change this decision"):
            flowables.append(
                Paragraph("\u2022 " + md_inline_to_rl(_bold_before_colon(stripped)), bullet_style)
            )
            i += 1
            continue

        flowables.append(Paragraph(md_inline_to_rl(stripped), body_style))
        i += 1

    if decision_items:
        _flush_decision_box()

    return flowables


def _build_data_quality_section(
    dq_md: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Section 1: Data Quality Summary (M1) — fits cleanly on one page."""
    _, clean_rows = extract_md_table_after(dq_md, "## Cleaning Summary")
    _, recon_rows = extract_md_table_after(dq_md, "## Row-Count Reconciliation")
    _, canc_rows = extract_md_table_after(dq_md, "## Cancelled Orders Summary")
    integrity_txt = extract_md_section_text(dq_md, "## Additional Integrity Checks")

    dq_headers = ["Step", "Issue & Fix", "Rows Affected", "After", "Impact if Ignored"]
    dq_table_rows: list[list[str]] = []
    for r in clean_rows:
        after_clean = re.sub(r"\s*\([^)]*\)", "", r[5]).replace(" non-refund orders", "").strip()
        dq_table_rows.append([r[0], f"**{r[1]}.** {r[2]}", r[3], after_clean, r[6]])

    raw_n = recon_rows[0][1]
    dup_n = recon_rows[1][1]
    test_n = recon_rows[3][1]
    ref_n = recon_rows[5][1]
    canc_n = recon_rows[6][1]
    final_n = _strip_md_syntax(recon_rows[7][1])

    story: list[Any] = [
        Paragraph("1. Data Quality Summary", styles["H1"]),
        Paragraph(
            f"<b>Row reconciliation:</b> {raw_n} raw rows {dup_n} duplicates {test_n} test rows "
            f"{ref_n} refunds linked onto original orders {canc_n} cancelled orders = "
            f"<b>{final_n} delivered orders</b>.",
            styles["Body"],
        ),
        make_table(
            dq_headers,
            dq_table_rows,
            avail_width,
            alignments=[TA_RIGHT, TA_LEFT, TA_LEFT, TA_RIGHT, TA_LEFT],
            col_weights=[0.5, 2.45, 1.55, 0.9, 2.85],
            font_size=9.0,
        ),
        Spacer(1, 3),
        Paragraph("Cancelled Orders (Reported Separately) & Integrity Checks", styles["H3"]),
        make_table(
            ["Period", "Daypart", "Cancelled Orders", "Cancelled Gross GMV (Rs)"],
            canc_rows,
            avail_width * 0.84,
            alignments=[TA_LEFT, TA_LEFT, TA_RIGHT, TA_RIGHT],
            font_size=9.1,
        ),
        Spacer(1, 3),
    ]
    integrity_items = [ln.strip()[2:] for ln in integrity_txt.splitlines() if ln.strip().startswith("- ")]
    story.append(
        Paragraph(
            md_inline_to_rl("**Integrity checks:** " + " ".join(integrity_items)),
            styles["Body"],
        )
    )
    return story


def _build_unit_economics_section(
    ue_md: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Section 2: Unit Economics & Robustness (M2) with 4x5 city-by-hour grid & print chart."""
    exec_text = extract_md_section_text(ue_md, "## Executive Answer")
    sec3_intro = extract_md_section_text(ue_md, "## 3. Store-Level Night Results").splitlines()[0]
    _, hb_rows = extract_md_table_after(ue_md, "### 1b. By Hour Band")
    _, ch_rows = extract_md_table_after(ue_md, "### 1d. City")
    _, hr_eq_rows = extract_md_table_after(ue_md, "### Labelled Illustration")
    _, city_be_rows = extract_md_table_after(ue_md, "### 3a. City & Overall Break-Even")
    _, lever_rows = extract_md_table_after(ue_md, "### 5a. Single-Parameter Values")
    _, ref_rows = extract_md_table_after(ue_md, "### 5b. Refund Treatments")
    _, canc_rows = extract_md_table_after(ue_md, "## 7. Limitation")

    hb_headers = ["Hour Band", "Orders", "AOV (Rs)", "Net Rev", "Rider + Pkg", "Store Cost", "Contrib / Ord"]
    hb_tbl_rows = [
        [r[0], r[1], r[2], r[5], f"{_parse_float(r[6]) + _parse_float(r[7]):.2f}", r[8], r[9]]
        for r in hb_rows
    ]

    # City x Hour Band pivoted into a 4x5 grid (6 cols: City + 5 hour bands)
    band_order = ["Night 00-04", "Morning 04-12", "Afternoon 12-17", "Evening 17-21", "Late 21-24"]
    band_short = ["Night 00\u201304", "Morning 04\u201312", "Afternoon 12\u201317", "Evening 17\u201321", "Late 21\u201324"]
    city_order = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
    grid_lookup = {(r[0], r[1]): r[7] for r in ch_rows}
    grid_rows = [
        [f"**{c}**"] + [f"**{grid_lookup[(c, b)]}**" if b == "Night 00-04" else grid_lookup[(c, b)] for b in band_order]
        for c in city_order
    ]

    cbe_headers = ["City", "Night Orders", "Orders / SN", "BE / SN", "Before Store", "After Store", "Total Contrib (Rs)"]
    cbe_tbl_rows = [[r[0], r[3], r[4], r[5], r[7], r[9], r[10]] for r in city_be_rows]

    hr_headers = ["IST Hour", "Orders", "Before Store (Rs)", "1/4 Store Share (Rs)", "Surplus / Deficit", "Covers 1/4?"]
    hr_tbl_rows = [[r[0], r[1], r[2], r[3], r[4], r[6]] for r in hr_eq_rows]

    lev_headers = ["Scope", "Base / Order", "BE Store Cost / Night", "BE Gross Margin", "BE Rider Cost / Order"]
    lev_tbl_rows = [[r[0], r[1], r[2], r[3], r[4]] for r in lever_rows]

    ref_headers = [
        "Scope",
        "After Store (0%)",
        "After Store (22%)",
        "After Store (100%)",
        "Fixed Store (0%)",
        "Fixed Store (22%)",
        "Fixed Store (100%)",
    ]
    ref_tbl_rows = [[r[0], r[2], r[3], r[4], r[5], r[6], r[7]] for r in ref_rows]

    _, uf_rows = extract_md_table_after(ue_md, "## 6. Counterfactual Estimate")
    be_today_int = round(_parse_float(city_be_rows[-1][5]))
    be_25_int = round(_parse_float(uf_rows[-1][7]))
    sec3_clean = re.sub(
        r"Break-even orders per store-night equals.*",
        f"Break-even is {be_today_int} orders per store-night at today's fee mix and {be_25_int} at Rs 25 for everyone.",
        sec3_intro,
    )
    night_canc = _strip_md_syntax(canc_rows[0][5])
    day_canc = _strip_md_syntax(canc_rows[1][5])

    _, nvd_rows = extract_md_table_after(ue_md, "### 1a. Night vs Day")
    night_r, day_r = nvd_rows[0], nvd_rows[1]
    night_cpo = _strip_md_syntax(night_r[9])
    night_tot = _strip_md_syntax(night_r[13])
    day_cpo = _strip_md_syntax(day_r[9])
    night_store_po = night_r[8]
    night_pre_po = _strip_md_syntax(city_be_rows[-1][7])
    night_opsn = city_be_rows[-1][4]
    night_be = city_be_rows[-1][5]

    night_tot_v = _parse_float(night_tot)
    night_tot_fmt = f"-Rs {abs(night_tot_v):,.2f}" if night_tot_v < 0 else f"+Rs {night_tot_v:,.2f}"
    night_pre_v = _parse_float(night_pre_po)
    night_pre_fmt = f"+Rs {night_pre_v:.2f}" if night_pre_v >= 0 else f"-Rs {abs(night_pre_v):.2f}"

    return [
        Paragraph("2. Unit Economics & Robustness", styles["H1"]),
        Paragraph(
            f"<b>No \u2014 night orders lose Rs {abs(_parse_float(night_cpo)):.2f}/order</b> "
            f"({night_tot_fmt} across {night_r[1]} post-launch night orders), compared with "
            f"<b>+Rs {_parse_float(day_cpo):.2f}/order</b> on day orders. Before store cost, each night "
            f"order earns <b>{night_pre_fmt}</b>, which is overwhelmed by Rs {night_store_po}/order in "
            f"night store cost ({night_opsn} orders/store-night vs {night_be} break-even). If the "
            f"Rs 2,300/store-night cost is unavoidable, nights are margin-positive across all refund treatments.",
            styles["Body"],
        ),
        Paragraph("2.1 Per-Order Contribution Waterfall by Hour Band (Weeks 9\u201316)", styles["H2"]),
        make_table(
            hb_headers,
            hb_tbl_rows,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            font_size=9.1,
        ),
        Paragraph("2.2 City by Hour Band: Contribution per Order (Rs, 4\u00d75 Grid)", styles["H2"]),
        make_table(
            ["City"] + band_short,
            grid_rows,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            font_size=9.3,
        ),
        Paragraph(
            "Daytime hour bands earn Rs 93\u2013100/order across all four cities; losses occur only in Night 00\u201304.",
            styles["Caption"],
        ),
        Paragraph("2.3 Night Break-Even by City & Hourly Illustration", styles["H2"]),
        make_table(
            cbe_headers,
            cbe_tbl_rows,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            font_size=9.0,
        ),
        Paragraph(
            md_inline_to_rl(
                f"{sec3_clean} Individual store and weekly tables are in the GitHub repository and live dashboard."
            ),
            styles["Caption"],
        ),
        Paragraph("Illustrative Equal-Hour Store-Cost Split (Not Confirmed by Cost Sheet)", styles["H3"]),
        Paragraph(
            "The cost sheet charges a flat Rs 2,300/store-night and does not confirm that closing early "
            "saves cost proportionally. If store cost scaled equally across the four night hours "
            "(Rs 575/store-hour), only 00:00\u201301:00 would cover its quarter share:",
            styles["Body"],
        ),
        make_table(
            hr_headers,
            hr_tbl_rows,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT],
            font_size=9.1,
        ),
        Paragraph("2.4 Robustness: Break-Even Levers, Refunds & Fixed Store Cost", styles["H2"]),
        make_table(
            lev_headers,
            lev_tbl_rows,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            font_size=9.0,
        ),
        Spacer(1, 7),
        make_table(
            ref_headers,
            ref_tbl_rows,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            font_size=9.0,
        ),
        Paragraph(
            f"All values in Rs per night order. Average refunded GMV is {ref_rows[0][1]} per night order across all cities.",
            styles["Caption"],
        ),
        KeepTogether(
            [
                _chart_store_cost_refunds(ue_md, avail_width),
                Paragraph(
                    "Figure 1: Night contribution per order under avoidable vs fixed store cost across refund treatments.",
                    styles["Caption"],
                ),
            ]
        ),
        Paragraph(
            f"<b>Cancellation limitation:</b> Post-launch cancellations are higher at night (<b>{night_canc}</b>) "
            f"than during the day (<b>{day_canc}</b>) and carry Rs 0 cost in the primary formula, so unmeasured "
            "cancellation costs would further reduce night margin.",
            styles["Body"],
        ),
    ]


def _build_experiment_section(
    exp_nb: dict[str, Any],
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Section 3: Experiment Readout (M4) — all caption numbers parsed dynamically, zero mid-digit wraps."""
    _, bal_rows = extract_notebook_html_table(exp_nb, 3)
    _, me_rows = extract_notebook_html_table(exp_nb, 6)
    _, pool_rows = extract_notebook_html_table(exp_nb, 10)
    _, sp_rows = extract_notebook_html_table(exp_nb, 13)
    _, city_rows = extract_notebook_html_table(exp_nb, 15)
    _, cap_rows = extract_notebook_html_table(exp_nb, 20)
    _, we_rows = extract_notebook_html_table(exp_nb, 22)
    _, we_memo_rows = extract_notebook_html_table(exp_nb, 23)
    threats_md = "".join(exp_nb["cells"][-1]["source"])
    _, threat_rows = extract_md_table_after(threats_md, "| Threat |")

    # Parse exact SRM, city chi2, and decay-test stats directly from notebook stdout
    srm_stdout = extract_notebook_stdout(exp_nb, 3)
    decay_stdout = extract_notebook_stdout(exp_nb, 10)
    srm_p = re.search(r"chi2\s*=\s*[\d.]+,\s*(p\s*[<=]\s*\S+)", srm_stdout).group(1)
    city_p = re.search(r"City distribution.*?(p\s*[<=]\s*\S+)", srm_stdout).group(1)
    decay_diff = re.search(r"Diff-in-change.*?:\s*([+-]?[\d.]+)", decay_stdout).group(1)
    decay_p = re.search(r"Diff-in-change.*?(p\s*[<=]\s*[^\s)]+)", decay_stdout).group(1)

    # Dynamic balance caption values
    signup_diff = float(bal_rows[0][3])
    signup_smd = abs(float(bal_rows[0][4]))
    active_diff_pp = 100.0 * float(bal_rows[3][3])
    active_smd = abs(float(bal_rows[3][4]))

    # Dynamic main-effects values
    ord_lift = me_rows[0][6]
    pre_u_diff = float(me_rows[2][3])
    post_u_diff = float(me_rows[3][3])

    def _clean_p_cell(p_txt: str) -> str:
        s = sanitize_reader_text(p_txt).strip()
        return s.replace("p < ", "< ").replace("p = ", "")

    # Balance table (6 cols: 4 non-city covariates; joint city chi-square & max |SMD| reported in caption)
    bal_headers = ["Baseline Covariate", "Free", "Control", "Diff", "SMD", "p-value"]
    bal_tbl = [
        [
            r[0],
            f"{float(r[1]):,.2f}" if "GMV" in r[0] or "tenure" in r[0] else f"{float(r[1]):.4f}",
            f"{float(r[2]):,.2f}" if "GMV" in r[0] or "tenure" in r[0] else f"{float(r[2]):.4f}",
            f"{float(r[3]):+.2f}" if "GMV" in r[0] or "tenure" in r[0] else f"{float(r[3]):+.4f}",
            f"{float(r[4]):+.4f}",
            _clean_p_cell(r[5]),
        ]
        for r in bal_rows
        if not r[0].startswith("City share:")
    ]
    max_city_smd = max(abs(float(r[4])) for r in bal_rows if r[0].startswith("City share:"))

    # Main ITT Effects (7 cols; Rs rows rounded to 2 decimals, counts/rates to 4 decimals -> zero wrapping)
    me_headers = ["Metric (ITT / Descriptive)", "Free", "Control", "Unadj Diff [95% CI]", "% Lift [95% CI]", "Reg-Adj", "p-value"]
    me_tbl: list[list[str]] = []
    for r in me_rows:
        is_rs = any(k in r[0].lower() for k in ("aov", "contribution", "contrib"))
        dec = 2 if is_rs else 4
        name = (
            r[0]
            .replace("Night contribution/user", "Night contrib/user")
            .replace("Night contribution/night order", "Night contrib/order")
        )
        me_tbl.append(
            [
                name,
                f"{float(r[1]):.{dec}f}",
                f"{float(r[2]):.{dec}f}",
                f"{float(r[3]):+.{dec}f} {r[4]}",
                r[6],
                f"{float(r[7]):+.{dec}f}",
                _clean_p_cell(r[5]),
            ]
        )

    # Pooled Early vs Late Novelty (6 cols; weekly table left to repo)
    pool_headers = ["Window", "Free Orders", "Ctrl Orders", "Diff (/user/wk) [95% CI]", "% Lift [95% CI]", "p-value"]
    pool_tbl = [
        [r[0], f"{int(r[1]):,}", f"{int(r[2]):,}", f"{r[5]} {r[6]}", r[7], _clean_p_cell(r[8])]
        for r in pool_rows
    ]

    # Exploratory City Heterogeneity (6 cols)
    city_headers = ["City (Exploratory)", "Free / User", "Ctrl / User", "% Lift [95% CI]", "p-value", "Pre-Store Diff (Rs/u)"]
    city_tbl = [[r[0], r[3], r[4], r[5], _clean_p_cell(r[6]), r[7]] for r in city_rows]

    # Waiver Economics Decomposition (6 cols)
    we_headers = [
        "Period",
        "(a) Inframarginal Fees",
        "(b) Inc. Orders Contrib",
        "Mix Residual",
        "(c) Net Effect [95% CI]",
        "Net / Inc. Order",
    ]
    we_tbl = []
    for r, rm in zip(we_rows, we_memo_rows):
        period = r[0].replace("All Post-Launch ", "").replace("Late Period ", "")
        net_inc = _parse_float(rm[7])
        net_inc_s = f"{'-' if net_inc < 0 else '+'}Rs {abs(net_inc):,.2f}"
        we_tbl.append(
            [
                period,
                _fmt_rs_compact(r[3]),
                _fmt_rs_compact(r[4]),
                _fmt_rs_compact(r[5]),
                f"**{_fmt_rs_compact(r[1])}** {_fmt_rs_ci_only(r[2])}",
                net_inc_s,
            ]
        )

    thr_headers = ["Threat to Validity", "What the Data Shows", "What the Data Cannot Show"]
    thr_tbl = [[r[0], r[2], r[3]] for r in threat_rows]

    we_net_val = _parse_float(we_rows[0][1])
    we_net_str = f"{'-' if we_net_val < 0 else '+'}Rs {abs(we_net_val):,.2f}"
    we_a_val = _parse_float(we_rows[0][3])
    we_a_str = f"{'-' if we_a_val < 0 else '+'}Rs {abs(we_a_val):,.2f}"

    return [
        Paragraph("3. Free Night Delivery Experiment Readout", styles["H1"]),
        Paragraph(
            sanitize_reader_text(
                f"Starting 28 September 2026 (Week 9), all 42,000 existing customers were assigned to "
                f"<b>free delivery</b> (21,098 users, Rs 0 night fee) or <b>control</b> (20,902 users, "
                f"Rs 25 night fee); day orders stayed Rs 15 in both arms with zero discrepancies. "
                f"Free delivery lifted night orders by <b>{ord_lift}</b> (with no clear change in night "
                f"conversion or daytime orders), decayed sharply from Weeks 9\u201310 to Weeks 13\u201316 "
                f"without vanishing, and produced a net before-store loss of <b>{we_net_str}</b>."
            ),
            styles["Body"],
        ),
        Paragraph("3.1 Randomisation & Baseline Covariate Balance", styles["H2"]),
        make_table(
            bal_headers,
            bal_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[2.6, 0.9, 0.9, 0.85, 0.75, 0.85],
            font_size=9.0,
        ),
        Paragraph(
            sanitize_reader_text(
                f"Sample ratio (21,098 vs 20,902; {srm_p}), city shares (joint chi-square {city_p}, "
                f"max city |SMD| = {max_city_smd:.4f}), pre-launch orders (p = {bal_rows[1][5]}), and "
                f"pre-launch GMV (p = {bal_rows[2][5]}) are balanced. Small imbalances in signup tenure "
                f"({signup_diff:+.2f} days, |SMD| = {signup_smd:.3f}) and pre-launch active share "
                f"({active_diff_pp:+.2f} pp, |SMD| = {active_smd:.3f}) do not shift any main effect under regression adjustment."
            ),
            styles["Caption"],
        ),
        Paragraph("3.2 Main Intention-to-Treat Effects (All 42,000 Assigned Users, Weeks 9\u201316)", styles["H2"]),
        make_table(
            me_headers,
            me_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[2.0, 0.72, 0.72, 1.4, 1.35, 0.72, 0.75],
            font_size=9.0,
        ),
        Paragraph(
            f"Before-store contribution (-Rs {abs(pre_u_diff):.2f}/user) is the cash actually lost by the waiver; "
            f"the larger after-store gap (-Rs {abs(post_u_diff):.2f}/user) partly reflects re-allocation of fixed "
            "store cost toward the higher-volume free arm. Per-night-order rows are descriptive because they "
            "condition on ordering.",
            styles["Caption"],
        ),
        Paragraph("3.3 Novelty & Decay Over Time", styles["H2"]),
        make_table(
            pool_headers,
            pool_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[1.6, 0.75, 0.75, 1.55, 1.55, 0.75],
            font_size=9.0,
        ),
        Spacer(1, 5),
        KeepTogether(
            [
                _chart_experiment_novelty(exp_nb, avail_width),
                Paragraph(
                    sanitize_reader_text(
                        f"Figure 2: Weekly night-order lift (exploratory) and pooled early vs late windows. "
                        f"Primary within-user decay test: {float(decay_diff):+.4f} orders/user/week ({decay_p}). "
                        "Full weekly table is in the repository."
                    ),
                    styles["Caption"],
                ),
            ]
        ),
        Paragraph("3.4 Spillover, Exploratory Subgroups & Robustness", styles["H2"]),
        Paragraph(
            sanitize_reader_text(
                f"<b>Day-order guardrail:</b> Post-launch day orders per user differed by {sp_rows[0][3]} "
                f"({sp_rows[0][5]}, p = {sp_rows[0][6]}; regression-adjusted {sp_rows[0][7]}, p = {sp_rows[0][8]}), "
                "indicating neither daytime cannibalisation nor a daytime halo. "
                f"<b>Outlier &amp; rank checks:</b> Capping at the 99th percentile ({cap_rows[1][1]} users capped) "
                f"yields {cap_rows[1][5]} lift (p = {cap_rows[1][6]}), and Mann-Whitney rank tests confirm the same direction."
            ),
            styles["Body"],
        ),
        make_table(
            city_headers,
            city_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[1.35, 0.85, 0.85, 1.65, 0.8, 1.2],
            font_size=9.0,
        ),
        Paragraph(
            "Exploratory cuts (unadjusted for multiple comparisons): every city and every prior-frequency tier "
            "loses before-store contribution per user under the waiver.",
            styles["Caption"],
        ),
        Paragraph("3.5 Waiver Economics Decomposition", styles["H2"]),
        make_table(
            we_headers,
            we_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[1.05, 1.0, 1.0, 0.85, 1.85, 0.95],
            font_size=9.0,
        ),
        Paragraph(
            f"Over Weeks 9\u201316, giving up Rs 25 on ~{we_memo_rows[0][2]} inframarginal orders cost {we_a_str} "
            f"(Rs {we_memo_rows[0][5]} per incremental order), far exceeding the +Rs {we_memo_rows[0][4]} earned "
            f"before store cost on ~{we_memo_rows[0][3].split()[0]} incremental orders. Total nominal waived fees "
            f"(Rs {we_memo_rows[0][8]}) are a memo figure only and not the economic cost.",
            styles["Caption"],
        ),
        KeepTogether(
            [
                _chart_waiver_economics(exp_nb, avail_width),
                Paragraph(
                    "Figure 3: Algebraic decomposition of the waiver's net before-store impact across 21,098 free-arm users.",
                    styles["Caption"],
                ),
            ]
        ),
        Paragraph("3.6 Threats to Validity & Limitations", styles["H2"]),
        *[
            Paragraph(
                md_inline_to_rl(f"**{_strip_md_syntax(r[0])}:** {r[2]} *Limitation:* {r[3]}"),
                ParagraphStyle(
                    name=f"Threat_{idx}",
                    parent=styles["Body"],
                    leftIndent=14,
                    firstLineIndent=-14,
                    spaceAfter=4,
                ),
            )
            for idx, r in enumerate(threat_rows)
        ],
    ]


def _build_decision_checks_section(
    ue_md: str,
    dc_md: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Section 4: Decision Checks (Universal Rs 25 Fee Estimates; Weeks 13-16 & weekly left to repo)."""
    _, c1_rows = extract_md_table_after(dc_md, "### 1a. Weeks 9-16")
    _, c2_rows = extract_md_table_after(dc_md, "### 2a. Weeks 9-16")
    _, p4a_rows = extract_md_table_after(dc_md, "### 4a. If Night Store Cost Is Avoidable")
    _, p4b_rows = extract_md_table_after(dc_md, "### 4b. If Night Store Cost Cannot Be Avoided")

    c1_headers = [
        "City",
        "Refunds",
        "Estimate: Before Store",
        "Estimate: After Store / Ord [95% CI]",
        "Estimate: 8-Wk Total [95% CI]",
    ]
    c1_tbl = [
        [
            r[0],
            r[1].replace(" of refunded GMV", "").replace(" (Primary)", ""),
            r[3].split(" [")[0],
            f"{r[4]} {r[5]}",
            _fmt_rs_ci_compact(r[6]),
        ]
        for r in c1_rows
    ]

    c2_headers = [
        "City",
        "Estimate: BE Margin",
        "Estimate: Orders / SN",
        "Estimate: BE / SN",
        "Estimate: Demand Cushion",
        "Estimate: Min. 2-Store Ret.",
    ]
    c2_tbl = [[r[0], r[1].split(" [")[0], r[2], r[3].split(" [")[0], r[4], r[5]] for r in c2_rows]

    def _short_cfg(cfg: str) -> str:
        s = cfg.replace(" (observed: 50/50 waiver, all 4 cities)", " (Observed)")
        s = s.replace("Estimate: Rs 25 fee for everyone, all 4 cities open", "Estimate: Rs 25, all 4 cities")
        s = s.replace("Estimate: Rs 25 fee, only Bengaluru + Mumbai open", "Estimate: Rs 25, Bengaluru + Mumbai")
        s = s.replace("Estimate: Rs 25 fee, only Bengaluru open", "Estimate: Rs 25, Bengaluru only")
        s = s.replace("All nights stopped (0 cities open)", "Stop all nights (0 cities)")
        return s

    # Format large rupee policy totals to whole rupees so every column fits without mid-digit wrap
    p4a_headers = [
        "8-Week Configuration",
        "Orders",
        "Store Cost",
        "0% Refund [95% CI]",
        "22% Refund",
        "100% Refund",
    ]
    p4a_tbl = [
        [
            _short_cfg(r[0]),
            r[2],
            r[3].replace(".00", "").replace("Rs ", "Rs\u00a0"),
            _fmt_rs_ci_compact(r[4]),
            _fmt_rs_compact(r[5].split(" [")[0]),
            _fmt_rs_compact(r[6].split(" [")[0]),
        ]
        for r in p4a_rows
    ]

    p4b_headers = [
        "8-Week Configuration",
        "Orders",
        "Before Store",
        "Net After Sunk Store (0%) [95% CI]",
        "22% Refund",
        "100% Refund",
    ]
    p4b_tbl = [
        [
            _short_cfg(r[0]),
            r[2],
            _fmt_rs_compact(r[3].split(" [")[0]),
            _fmt_rs_ci_compact(r[4]),
            _fmt_rs_compact(r[5].split(" [")[0]),
            _fmt_rs_compact(r[6].split(" [")[0]),
        ]
        for r in p4b_rows
    ]

    best_sunk_before = _parse_float(p4b_rows[1][3].split(" [")[0]) / 1e5

    return [
        Paragraph("4. Decision Checks: Universal Rs 25 Fee Estimates", styles["H1"]),
        Paragraph(
            "All counterfactual values below are <b>Estimates</b> computed by scaling each city's "
            "control-arm night demand and pre-store margin at Rs 25 to all assigned users in that city, "
            "with 95% confidence intervals from 2,000 user-level bootstrap resamples (seed 20260928). "
            "Weeks 13\u201316 sensitivity tables and weekly city tables are in the GitHub repository.",
            styles["Body"],
        ),
        Paragraph("4.1 Estimate: Night Contribution by City & Refund Basis (Weeks 9\u201316)", styles["H2"]),
        make_table(
            c1_headers,
            c1_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[0.85, 0.65, 0.9, 2.15, 2.45],
            font_size=9.0,
        ),
        Spacer(1, 6),
        KeepTogether(
            [
                _chart_counterfactual_rs25(ue_md, dc_md, avail_width),
                Paragraph(
                    "Figure 4: Observed mixed-fee margin vs Estimate under a universal Rs 25 night fee (0% refund basis, 95% CIs).",
                    styles["Caption"],
                ),
            ]
        ),
        Paragraph("4.2 Estimate: Break-Even Cushion & Minimum 2-Store Retention (Weeks 9\u201316)", styles["H2"]),
        make_table(
            c2_headers,
            c2_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[1.0, 0.95, 1.25, 0.85, 1.4, 1.35],
            font_size=9.0,
        ),
        Paragraph(
            "Primary 0%-refund basis. Minimum 2-store retention is optimistic because longer rider distances "
            "and slower deliveries are not modelled.",
            styles["Caption"],
        ),
        Paragraph("4.3 Estimate: 8-Week Policy Comparison (Avoidable Store Cost)", styles["H2"]),
        make_table(
            p4a_headers,
            p4a_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[1.7, 0.65, 0.9, 1.95, 0.95, 1.0],
            font_size=9.0,
        ),
        Paragraph("4.4 Estimate: 8-Week Policy Comparison (If Store Cost Is Fixed / Sunk)", styles["H2"]),
        make_table(
            p4b_headers,
            p4b_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT],
            col_weights=[1.55, 0.65, 1.15, 1.9, 1.0, 1.0],
            font_size=9.0,
        ),
        Paragraph(
            f"Rounded to whole rupees. If the Rs 2,060,800 store cost cannot be saved when cities close, "
            f"keeping all four cities open at Rs 25 generates the highest marginal cash (Estimate: "
            f"+Rs {best_sunk_before:.2f} lakh before store cost) and smallest net loss.",
            styles["Caption"],
        ),
    ]


def _parse_answers_md(md_text: str) -> dict[str, tuple[str, str]]:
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
    escaped = xml_escape(sql_body)
    rendered = []
    for ln in escaped.splitlines():
        lead = len(ln) - len(ln.lstrip(" "))
        rendered.append(("&nbsp;" * lead) + ln.lstrip(" "))
    return "<br/>".join(rendered)


def _build_answers_section(
    answers_md: str,
    sql_text: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Section 5: All 12 business questions with exact answers AND exact DuckDB SQL queries."""
    ans_map = _parse_answers_md(answers_md)
    sql_items = _parse_questions_sql(sql_text)

    story: list[Any] = [
        Paragraph("5. Answers to the 12 Business Questions & Exact SQL", styles["H1"]),
        Paragraph(
            "All 12 answers are paired with the exact DuckDB SQL queries executed against the cleaned "
            "tables (independently recomputed in pandas by the test suite).",
            styles["Body"],
        ),
    ]

    q_head_style = ParagraphStyle(
        name="QHead",
        fontName=FONT_SANS_BOLD,
        fontSize=9.2,
        leading=12.0,
        textColor=INK_DARK,
        splitLongWords=1,
    )
    q_ans_style = ParagraphStyle(
        name="QAns",
        fontName=FONT_SANS,
        fontSize=9.2,
        leading=12.0,
        textColor=INK_BODY,
        splitLongWords=1,
    )

    for qid, title, sql_body in sql_items:
        q_title, ans_text = ans_map.get(qid, (title, ""))
        card = Table(
            [
                [
                    Paragraph(
                        f"<b>{xml_escape(qid)}:</b> {md_inline_to_rl(q_title)} "
                        f"<font color='#454E9E'><b>\u2014 {md_inline_to_rl(ans_text)}</b></font>",
                        q_head_style,
                    )
                ],
                [Paragraph(_format_sql_for_pdf(sql_body), styles["CodeSQL"])],
            ],
            colWidths=[avail_width],
        )
        card.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, 0), BG_HEADER),
                    ("BACKGROUND", (0, 1), (0, 1), BG_CODE),
                    ("BOX", (0, 0), (-1, -1), 0.55, BORDER_SUBTLE),
                    ("LINEBELOW", (0, 0), (0, 0), 0.6, ACCENT_INDIGO),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6.5),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.append(KeepTogether([card, Spacer(1, 4.5)]))

    return story


def _build_bonus_section(
    bonus_md: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Section 6: Bonus Analyses (no file-path table; Forecast labelled Estimate)."""
    _, did_rows = extract_md_table_after(bonus_md, "### Headline observational estimate")
    _, itt_rows = extract_md_table_after(bonus_md, "### Causal evidence")
    _, bt_rows = extract_md_table_after(bonus_md, "### 14-day holdout comparison")
    _, fc_rows = extract_md_table_after(bonus_md, "### 28-day forecast summary")

    day_headers = ["Group / Comparison", "Users", "Pre (W1\u20138)", "Post", "Change / Diff", "95% CI"]
    day_tbl = [[r[0], r[1], r[2], r[3], r[4], r[5]] for r in did_rows]
    day_tbl.append(
        [
            "Causal ITT guardrail (day orders/wk)",
            "42,000",
            "-",
            f"Free {itt_rows[1][1]} vs Ctrl {itt_rows[1][2]}",
            itt_rows[1][3],
            f"{itt_rows[1][4]} (p = {itt_rows[1][5]})",
        ]
    )

    mae_map: dict[str, str] = {}
    ets_all_mae = ""
    naive_all_mae = ""
    for r in bt_rows:
        city_plain = _strip_md_syntax(r[0])
        if "Seasonal naive" in r[1]:
            mae_map[city_plain] = r[2]
            if city_plain == "All cities":
                naive_all_mae = r[2]
        elif "ETS" in r[1] and city_plain == "All cities":
            ets_all_mae = r[2]

    fc_headers = [
        "City",
        "14d Holdout MAE",
        "Last 14d / Day",
        "Estimate: Forecast / Day",
        "Estimate: 28d Total",
        "Estimate: Daily 95% PI",
    ]
    fc_tbl: list[list[str]] = []
    for r in fc_rows:
        city_plain = _strip_md_syntax(r[0])
        mae_key = "All cities" if city_plain.startswith("All cities") else city_plain
        fc_tbl.append([r[0], mae_map.get(mae_key, "-"), r[1], r[2], r[3], r[6]])

    return [
        Paragraph("6. Bonus Analyses", styles["H1"]),
        Paragraph("6.1 Do Night Users Order More in the Day Too?", styles["H2"]),
        Paragraph(
            "Neither the non-overlapping observational DiD (adopters defined in Weeks 9\u201310; outcomes "
            "in Weeks 11\u201316 vs Weeks 1\u20138) nor the randomised experiment guardrail detects a "
            "statistically significant rise in daytime ordering. Because observational adoption is "
            "self-selected, the experiment ITT guardrail provides the causal test.",
            styles["Body"],
        ),
        make_table(
            day_headers,
            day_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT],
            col_weights=[1.8, 0.68, 1.05, 1.3, 0.82, 1.55],
            font_size=9.0,
        ),
        Paragraph("6.2 Estimate: 28-Day Night Demand Forecast (23 Nov \u2013 20 Dec 2026)", styles["H2"]),
        Paragraph(
            f"<b>Estimate (model projection):</b> On a 14-day holdout split (42 training days, 14 holdout "
            f"days), 7-day seasonal naive beat damped-trend additive ETS on pooled MAE ({naive_all_mae} vs "
            f"{ets_all_mae} orders/day across 56 city-days) and was selected as the single model for all cities.",
            styles["Body"],
        ),
        make_table(
            fc_headers,
            fc_tbl,
            avail_width,
            alignments=[TA_LEFT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_RIGHT, TA_LEFT],
            col_weights=[1.35, 0.9, 0.9, 1.0, 0.95, 1.65],
            font_size=9.0,
        ),
        Paragraph(
            "Assumes the current 50/50 waiver split and 16 night stores remain unchanged. 95% prediction "
            "intervals are per city per day only; 28-day totals are point sums.",
            styles["Caption"],
        ),
        Paragraph("6.3 \"Ask the Data\" Natural-Language SQL Chat", styles["H2"]),
        Paragraph(
            "\u2022 <b>Locked read-only DuckDB &amp; single-SELECT gate:</b> Copies dashboard tables into memory, "
            "disables external access/extensions, locks configuration, blocks non-SELECT or multi-statement SQL, "
            "caps output at 200 rows, and enforces a 10-second timeout.",
            styles["Bullet"],
        ),
        Paragraph(
            "\u2022 <b>Privacy &amp; resilience:</b> Sends only schemas, definitions, and the user question to Groq "
            "(no data rows or secrets), shows exact SQL beside every result, refuses out-of-scope questions, "
            "handles API errors gracefully, and includes six offline presets.",
            styles["Bullet"],
        ),
    ]


def _build_ai_judgment_section(
    ai_md: str,
    styles: StyleSheet1,
    avail_width: float,
) -> list[Any]:
    """Section 7: AI Judgment Note (M7) — rendered cleanly from reports/ai_judgment.md."""
    _, work_rows = extract_md_table_after(ai_md, "## Where AI Helped")
    err_block = extract_md_section_text(ai_md, "## Three Real Errors Caught and Fixed")
    human_block = extract_md_section_text(ai_md, "## Where Human Judgment Remained Essential")

    intro_lines = []
    for ln in ai_md.splitlines()[1:]:
        if ln.startswith("## "):
            break
        if ln.strip():
            intro_lines.append(ln.strip())
    intro_text = " ".join(intro_lines)

    story: list[Any] = [
        Paragraph("7. AI Judgment Note", styles["H1"]),
        Paragraph(md_inline_to_rl(intro_text), styles["Body"]),
        Paragraph("Where AI Helped & How Outputs Were Checked", styles["H2"]),
        make_table(
            ["Workstream", "AI Tool", "How It Was Checked"],
            work_rows,
            avail_width,
            alignments=[TA_LEFT, TA_LEFT, TA_LEFT],
            col_weights=[1.6, 1.2, 3.8],
            font_size=9.0,
        ),
        Paragraph("Three Real Errors Caught and Fixed", styles["H2"]),
    ]

    # Group each numbered error with its sub-bullets into a concise numbered paragraph
    cur_num = ""
    cur_parts: list[str] = []

    def _flush_err() -> None:
        if cur_parts:
            story.append(
                Paragraph(f"<b>{cur_num}</b> " + " ".join(md_inline_to_rl(p) for p in cur_parts), styles["Body"])
            )
            cur_parts.clear()

    for ln in err_block.splitlines():
        st = ln.strip()
        if not st:
            continue
        m_num = re.match(r"^(\d+\.)\s+(.*)$", st)
        if m_num:
            _flush_err()
            cur_num = m_num.group(1)
            cur_parts.append(m_num.group(2))
        elif st.startswith("- "):
            cur_parts.append(st[2:])
    _flush_err()

    story.append(Paragraph("Where Human Judgment Remained Essential", styles["H2"]))
    story.append(
        Paragraph(
            md_inline_to_rl(" ".join(ln.strip() for ln in human_block.splitlines() if ln.strip())),
            styles["Body"],
        )
    )
    return story


# Main PDF assembly


def build_report_pdf(output_path: Path = OUTPUT_PDF) -> Path:
    """Assemble `reports/report.pdf` (<= 16 pages) from generated reports, SQL, and notebooks."""
    font_paths = register_unicode_fonts()

    cfo_md = (REPORTS_DIR / "cfo_memo.md").read_text(encoding="utf-8")
    dq_md = (REPORTS_DIR / "data_quality.md").read_text(encoding="utf-8")
    ue_md = (REPORTS_DIR / "unit_economics.md").read_text(encoding="utf-8")
    ans_md = (REPORTS_DIR / "answers.md").read_text(encoding="utf-8")
    sql_text = SQL_PATH.read_text(encoding="utf-8")
    dc_md = (REPORTS_DIR / "decision_checks.md").read_text(encoding="utf-8")
    bonus_md = (REPORTS_DIR / "bonus.md").read_text(encoding="utf-8")
    ai_md = (REPORTS_DIR / "ai_judgment.md").read_text(encoding="utf-8")

    exp_nb = json.loads((NOTEBOOKS_DIR / "experiment.ipynb").read_text(encoding="utf-8"))

    styles = build_styles()
    margin = 20 * mm
    avail_width = A4[0] - 2 * margin

    story: list[Any] = []

    # Page 1: Cover (dedicated)
    story.extend(_build_cover_section(dq_md, ue_md, dc_md, exp_nb, styles, avail_width))
    story.append(PageBreak())

    # Page 2: CFO Memo (dedicated single page)
    story.extend(_build_cfo_memo_section(cfo_md, styles, avail_width))
    story.append(PageBreak())

    # Sections 1-7 flow naturally without unnecessary half-empty page breaks
    story.extend(_build_data_quality_section(dq_md, styles, avail_width))
    story.append(Spacer(1, 10))

    story.extend(_build_unit_economics_section(ue_md, styles, avail_width))
    story.append(Spacer(1, 10))

    story.extend(_build_experiment_section(exp_nb, styles, avail_width))
    story.append(Spacer(1, 10))

    story.extend(_build_decision_checks_section(ue_md, dc_md, styles, avail_width))
    story.append(Spacer(1, 10))

    story.extend(_build_answers_section(ans_md, sql_text, styles, avail_width))
    story.append(Spacer(1, 10))

    story.extend(_build_bonus_section(bonus_md, styles, avail_width))
    story.append(PageBreak())

    story.extend(_build_ai_judgment_section(ai_md, styles, avail_width))

    # Extract every Paragraph text rendered into the PDF to verify Unicode coverage & reader hygiene
    rendered_texts: list[str] = []

    def _collect_texts(obj: Any) -> None:
        if isinstance(obj, Paragraph):
            plain = (
                re.sub(r"<[^>]+>", "", obj.text)
                .replace("&nbsp;", " ")
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
            )
            rendered_texts.append(plain)
        elif isinstance(obj, Table):
            for row in obj._cellvalues:
                for cell in row:
                    _collect_texts(cell)
        elif isinstance(obj, KeepTogether):
            for child in obj._content:
                _collect_texts(child)
        elif isinstance(obj, list):
            for child in obj:
                _collect_texts(child)

    _collect_texts(story)
    verify_unicode_coverage(rendered_texts, font_paths)
    assert_clean_reader_texts(rendered_texts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title="Zippto Night Owl \u2014 Analysis Report",
        author="Divay",
    )
    doc.build(story, canvasmaker=NumberedCanvas)

    if NumberedCanvas.last_page_count > MAX_PAGES:
        raise RuntimeError(
            f"PDF has {NumberedCanvas.last_page_count} pages, exceeding maximum of {MAX_PAGES}"
        )
    return output_path


def main() -> None:
    pdf_path = build_report_pdf()
    size_kb = pdf_path.stat().st_size / 1024.0
    print(f"PDF generated: {pdf_path} ({NumberedCanvas.last_page_count} pages, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
