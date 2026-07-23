"""
report_builder.py -- Document scaffolding for the ThermoVision AI final report.

Provides the Word styling, section/page-number machinery, field codes
(TOC, list of figures, list of tables) and the content helpers (heading,
paragraph, figure, table, callout) used by the content modules.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Emu

REPORT_DIR = Path(__file__).resolve().parent
FIG_DIR = REPORT_DIR / "figures"

BLACK = RGBColor(0x00, 0x00, 0x00)
ACCENT_RGB = RGBColor(0x1F, 0x4E, 0x79)
GREY_RGB = RGBColor(0x44, 0x44, 0x44)

BODY_FONT = "Calibri"
BODY_SIZE = Pt(11)

# Running counters, reset by build()
_state = {"fig": {}, "tab": {}, "figures": [], "tables": []}


# =============================================================================
# Low-level XML helpers
# =============================================================================

def _el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), v)
    return e


def add_field(paragraph, instr: str, placeholder: str = ""):
    """Insert a Word field code (PAGE, TOC, ...) into a paragraph."""
    run = paragraph.add_run()
    fld_begin = _el("w:fldChar", **{"w:fldCharType": "begin"})
    fld_begin.set(qn("w:dirty"), "true")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    fld_sep = _el("w:fldChar", **{"w:fldCharType": "separate"})
    fld_end = _el("w:fldChar", **{"w:fldCharType": "end"})

    run._r.append(fld_begin)
    run._r.append(instr_el)
    run._r.append(fld_sep)
    if placeholder:
        t = OxmlElement("w:t")
        t.text = placeholder
        run._r.append(t)
    run._r.append(fld_end)
    return run


def set_page_numbering(section, fmt: str = "decimal", start: int | None = None,
                       restart: bool = False):
    """Configure the page-number format for a section (decimal / lowerRoman)."""
    sectPr = section._sectPr
    for old in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(old)
    pg = _el("w:pgNumType", **{"w:fmt": fmt})
    if restart and start is not None:
        pg.set(qn("w:start"), str(start))
    sectPr.append(pg)


def add_footer_page_number(section, label_prefix: str = ""):
    """Centred 'Page N' footer."""
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if label_prefix:
        r = p.add_run(label_prefix)
        r.font.size = Pt(9)
        r.font.name = BODY_FONT
        r.font.color.rgb = GREY_RGB
    add_field(p, " PAGE ", "1")
    for r in p.runs:
        r.font.size = Pt(9)
        r.font.name = BODY_FONT
        r.font.color.rgb = GREY_RGB


def add_header_text(section, text: str):
    header = section.header
    header.is_linked_to_previous = False
    p = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run(text)
    r.font.size = Pt(8.5)
    r.font.name = BODY_FONT
    r.font.color.rgb = GREY_RGB
    r.italic = True
    _bottom_border(p)


def _bottom_border(paragraph, size=4, color="BFBFBF"):
    pPr = paragraph._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = _el("w:bottom", **{"w:val": "single", "w:sz": str(size),
                                "w:space": "1", "w:color": color})
    borders.append(bottom)
    pPr.append(borders)


def shade_cell(cell, hex_fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = _el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": hex_fill})
    tcPr.append(shd)


def keep_with_next(paragraph, on=True):
    pPr = paragraph._p.get_or_add_pPr()
    for tag in ("w:keepNext",):
        for old in pPr.findall(qn(tag)):
            pPr.remove(old)
    if on:
        pPr.append(_el("w:keepNext"))


def prevent_row_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(_el("w:cantSplit"))


def repeat_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(_el("w:tblHeader"))


# =============================================================================
# Document setup
# =============================================================================

def new_document() -> Document:
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = BODY_SIZE
    normal.font.color.rgb = BLACK
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), BODY_FONT)
    pf = normal.paragraph_format
    pf.space_after = Pt(5)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.10
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Dedicated caption styles. These exist so that the List of Figures and the
    # List of Tables can be generated as real TOC fields over a named style,
    # which is what makes their page numbers correct and updatable.
    from docx.enum.style import WD_STYLE_TYPE
    for style_name in ("FigureCaption", "TableCaption"):
        st = doc.styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = doc.styles["Normal"]
        st.font.name = BODY_FONT
        st.font.size = Pt(9)
        st.font.bold = False
        st.font.italic = True
        st.font.color.rgb = BLACK
        st.quick_style = False
        sf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            sf.set(qn(a), BODY_FONT)
        spf = st.paragraph_format
        spf.space_before = Pt(2)
        spf.space_after = Pt(9)
        spf.line_spacing = 1.0
        spf.alignment = (WD_ALIGN_PARAGRAPH.CENTER if style_name == "FigureCaption"
                         else WD_ALIGN_PARAGRAPH.LEFT)

    sizes = {"Heading 1": 18, "Heading 2": 14, "Heading 3": 12, "Heading 4": 11}
    spacing = {"Heading 1": (20, 10), "Heading 2": (14, 6),
               "Heading 3": (11, 4), "Heading 4": (9, 3)}
    for name, size in sizes.items():
        st = doc.styles[name]
        st.font.name = BODY_FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = BLACK
        st.font.italic = False
        r = st.element.get_or_add_rPr()
        rf = r.get_or_add_rFonts()
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(a), BODY_FONT)
        before, after = spacing[name]
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    for sec in doc.sections:
        sec.top_margin = Cm(2.4)
        sec.bottom_margin = Cm(2.2)
        sec.left_margin = Cm(2.6)
        sec.right_margin = Cm(2.2)

    _state["fig"] = {}
    _state["tab"] = {}
    _state["figures"] = []
    _state["tables"] = []
    return doc


# =============================================================================
# Content helpers
# =============================================================================

def h1(doc, number: str, text: str, page_break: bool = True):
    if page_break:
        doc.add_page_break()
    p = doc.add_heading(level=1)
    r = p.add_run(f"{number}  {text}" if number else text)
    r.font.color.rgb = BLACK
    _bottom_border(p, size=6, color="808080")
    return p


def h2(doc, number: str, text: str):
    p = doc.add_heading(level=2)
    r = p.add_run(f"{number}  {text}" if number else text)
    r.font.color.rgb = BLACK
    return p


def h3(doc, number: str, text: str):
    p = doc.add_heading(level=3)
    r = p.add_run(f"{number}  {text}" if number else text)
    r.font.color.rgb = BLACK
    return p


def para(doc, text: str, italic=False, size=None, align=None, space_after=None,
         bold=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = italic
    r.bold = bold
    r.font.color.rgb = BLACK
    if size:
        r.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def rich(doc, parts, align=None, space_after=None):
    """parts: list of (text, {'b':bool,'i':bool,'mono':bool})"""
    p = doc.add_paragraph()
    for text, fmt in parts:
        r = p.add_run(text)
        r.bold = fmt.get("b", False)
        r.italic = fmt.get("i", False)
        r.font.color.rgb = BLACK
        if fmt.get("mono"):
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
            rf = r._element.get_or_add_rPr().get_or_add_rFonts()
            for a in ("w:ascii", "w:hAnsi", "w:cs"):
                rf.set(qn(a), "Consolas")
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def bullets(doc, items, style="List Bullet", size=None):
    for it in items:
        if isinstance(it, tuple):
            lead, rest = it
            p = doc.add_paragraph(style=style)
            r = p.add_run(lead)
            r.bold = True
            r.font.color.rgb = BLACK
            r2 = p.add_run(rest)
            r2.font.color.rgb = BLACK
            if size:
                r.font.size = Pt(size); r2.font.size = Pt(size)
        else:
            p = doc.add_paragraph(style=style)
            r = p.add_run(it)
            r.font.color.rgb = BLACK
            if size:
                r.font.size = Pt(size)
        p.paragraph_format.space_after = Pt(3)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def numbered(doc, items, size=None):
    bullets(doc, items, style="List Number", size=size)


def code_block(doc, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text)
    r.font.name = "Consolas"
    r.font.size = Pt(9)
    r.font.color.rgb = BLACK
    rf = r._element.get_or_add_rPr().get_or_add_rFonts()
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), "Consolas")
    pPr = p._p.get_or_add_pPr()
    shd = _el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": "F2F2F2"})
    pPr.append(shd)
    return p


def callout(doc, title: str, body: str, kind: str = "info"):
    """A single-cell shaded table used as a highlight box."""
    fills = {"info": "EAF0F6", "warn": "F7ECEC", "good": "EDF3ED", "neutral": "F2F2F2"}
    edges = {"info": "1F4E79", "warn": "B03A2E", "good": "3C6E47", "neutral": "808080"}
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    shade_cell(cell, fills.get(kind, "F2F2F2"))
    _table_borders(tbl, color=edges.get(kind, "808080"), size=8)

    cell.text = ""
    p1 = cell.paragraphs[0]
    p1.paragraph_format.space_after = Pt(3)
    r = p1.add_run(title)
    r.bold = True
    r.font.size = Pt(10.5)
    r.font.color.rgb = BLACK

    p2 = cell.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p2.paragraph_format.space_after = Pt(2)
    r2 = p2.add_run(body)
    r2.font.size = Pt(10)
    r2.font.color.rgb = BLACK

    _cell_margins(cell)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return tbl


def _cell_margins(cell, top=90, bottom=90, left=140, right=140):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, val in (("w:top", top), ("w:bottom", bottom),
                     ("w:left", left), ("w:right", right)):
        mar.append(_el(tag, **{"w:w": str(val), "w:type": "dxa"}))
    tcPr.append(mar)


def _table_borders(table, color="808080", size=4, inner=True):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    edges = ["w:top", "w:left", "w:bottom", "w:right"]
    if inner:
        edges += ["w:insideH", "w:insideV"]
    for e in edges:
        borders.append(_el(e, **{"w:val": "single", "w:sz": str(size),
                                 "w:space": "0", "w:color": color}))
    tblPr.append(borders)


# =============================================================================
# Figures and tables with captions
# =============================================================================

MAX_FIG_HEIGHT_CM = 15.5   # leaves room for a caption plus some body text


def figure(doc, name: str, chapter: int, caption: str, width_cm: float = 14.2,
           max_height_cm: float = MAX_FIG_HEIGHT_CM):
    """Insert report/figures/<name>.png with an auto-numbered caption.

    The requested width is reduced where necessary so that no figure exceeds
    max_height_cm. Without this, tall diagrams orphan onto their own page and
    leave most of the preceding page empty.
    """
    path = FIG_DIR / f"{name}.png"
    n = _state["fig"].get(chapter, 0) + 1
    _state["fig"][chapter] = n
    tag = f"Figure {chapter}.{n}"

    if not path.exists():
        para(doc, f"[missing figure: {name}]", italic=True)
        return tag

    try:
        from PIL import Image as _PILImage
        with _PILImage.open(path) as im:
            iw, ih = im.size
        implied_h = width_cm * ih / iw
        if implied_h > max_height_cm:
            width_cm = max_height_cm * iw / ih
    except Exception:
        pass

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    keep_with_next(p)
    p.add_run().add_picture(str(path), width=Cm(width_cm))

    cp = doc.add_paragraph(style="FigureCaption")
    r1 = cp.add_run(f"{tag}   ")
    r1.bold = True
    r1.italic = False
    r1.font.size = Pt(9)
    r1.font.color.rgb = BLACK
    r2 = cp.add_run(caption)
    r2.font.size = Pt(9)
    r2.italic = True
    r2.font.color.rgb = BLACK

    _state["figures"].append((tag, caption))
    return tag


def table(doc, chapter: int, caption: str, headers: list, rows: list,
          widths: list | None = None, font_size: float = 9.0,
          header_fill: str = "1F4E79", align_left_first: bool = True,
          caption_above: bool = True):
    """Insert a formatted table with an auto-numbered caption."""
    n = _state["tab"].get(chapter, 0) + 1
    _state["tab"][chapter] = n
    tag = f"Table {chapter}.{n}"

    if caption_above:
        cp = doc.add_paragraph(style="TableCaption")
        cp.paragraph_format.space_before = Pt(7)
        cp.paragraph_format.space_after = Pt(3)
        keep_with_next(cp)
        r1 = cp.add_run(f"{tag}   ")
        r1.bold = True
        r1.italic = False
        r1.font.size = Pt(9)
        r1.font.color.rgb = BLACK
        r2 = cp.add_run(caption)
        r2.font.size = Pt(9)
        r2.italic = True
        r2.font.color.rgb = BLACK

    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _table_borders(tbl, color="9A9A9A", size=4)

    hdr = tbl.rows[0]
    repeat_header_row(hdr)
    prevent_row_split(hdr)
    for i, htext in enumerate(headers):
        c = hdr.cells[i]
        c.text = ""
        shade_cell(c, header_fill)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and align_left_first) else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.space_before = Pt(1)
        r = p.add_run(htext)
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if header_fill != "FFFFFF" else BLACK
        _cell_margins(c, 70, 70, 110, 110)

    for ri, row in enumerate(rows):
        tr = tbl.add_row()
        prevent_row_split(tr)
        for i, val in enumerate(row):
            c = tr.cells[i]
            c.text = ""
            if ri % 2 == 1:
                shade_cell(c, "F4F6F8")
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and align_left_first) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            txt = str(val)
            bold = txt.startswith("**") and txt.endswith("**")
            if bold:
                txt = txt[2:-2]
            r = p.add_run(txt)
            r.font.size = Pt(font_size)
            r.bold = bold
            r.font.color.rgb = BLACK
            _cell_margins(c, 60, 60, 110, 110)

    if widths:
        for row in tbl.rows:
            for i, w in enumerate(widths):
                if i < len(row.cells):
                    row.cells[i].width = Cm(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(6)
    _state["tables"].append((tag, caption))
    return tag


def get_lists():
    return _state["figures"], _state["tables"]
