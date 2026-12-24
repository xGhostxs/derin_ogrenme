"""Build report/final_report.pdf from report/final_report.md.

Pipeline: Markdown -> formatted DOCX (python-docx) -> PDF (Word COM export).
The Markdown file remains the single text source; the script only adds
layout, table/figure captions, page numbers and the figure gallery.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT_MD = ROOT / "report" / "final_report.md"
FIGURES = ROOT / "results" / "figures"
OUTPUT_PDF = ROOT / "report" / "final_report.pdf"

INK = RGBColor(0x0B, 0x22, 0x33)
DEEP = RGBColor(0x0F, 0x4C, 0x5C)
TEAL = RGBColor(0x1C, 0x7C, 0x7C)
GRAY = RGBColor(0x5B, 0x6B, 0x73)
CODE = RGBColor(0x14, 0x4F, 0x5E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

BODY_FONT = "Calibri"
HEAD_FONT = "Cambria"
CODE_FONT = "Consolas"
CONTENT_WIDTH_CM = 16.6

FIGURES_BEFORE_HEADING = {
    ("##", "3. Yöntem"): [
        ("eda_class_distribution.png", "Seçilen 12 sınıfın train/validation/test dağılımı", 15.0),
    ],
    ("###", "4.3 İstatistiksel karşılaştırma"): [
        ("comparison_metrics.png", "IA³ ve AdaLoRA test metrikleri", 15.0),
    ],
    ("###", "3.3 Eğitim ve adil karşılaştırma"): [
        ("architecture_eva02.png", "EVA-02-Base mimari akışı (224×224, 257 token, 768 boyut, 12 blok)", 14.5),
        ("ia3_mechanism.png", "IA³ ölçekleme mekanizması ve 89.100 parametre hesabı", 15.5),
        ("adalora_math_rank.png", "AdaLoRA matematiksel ifadesi ve epoch bazlı rank bütçesi (1008 → 672)", 15.5),
    ],
    ("###", "4.5 Eğitim eğrileri ve Grad-CAM"): [
        ("confusion_ia3.png", "IA³ test karmaşıklık matrisi", 12.5),
        ("confusion_adalora.png", "AdaLoRA test karmaşıklık matrisi", 12.5),
        ("confusion_side_by_side.png", "IA³ ve AdaLoRA test konfüzyon matrisleri (yan yana)", 16.0),
        ("class_f1_comparison.png", "Sınıf bazlı test F1 karşılaştırması (IA³ vs AdaLoRA)", 16.0),
        ("error_patterns.png", "En sık 7 karışma çifti (IA³ vs AdaLoRA)", 13.0),
        ("error_gallery_ia3.png", "IA³ yanlış sınıflandırma galerisi (temsilî)", 15.0),
        ("error_gallery_adalora.png", "AdaLoRA yanlış sınıflandırma galerisi (temsilî)", 15.0),
    ],
    ("###", "4.6 Early stopping ve bütçe notu"): [
        ("curves_ia3.png", "IA³ eğitim/validation eğrileri", 15.5),
        ("curves_adalora.png", "AdaLoRA eğitim/validation eğrileri", 15.5),
        ("gradcam_ia3.png", "IA³ Grad-CAM örnekleri", 14.0),
        ("gradcam_adalora.png", "AdaLoRA Grad-CAM örnekleri", 14.0),
        ("adalora_rank_budget.png", "AdaLoRA rank bütçesi (1008 → 672, epoch 17)", 15.0),
    ],
}

TABLE_SPECS = [
    (
        ("Ayar", "IA³", "AdaLoRA"),
        [7.6, 4.5, 4.5],
        "Eğitim koşu ayarları",
    ),
    (
        (
            "Yöntem",
            "Epoch",
            "Eğitilebilir parametre",
            "Parametre %",
            "Süre",
            "Peak VRAM",
            "En iyi val macro-F1",
            "En iyi epoch",
        ),
        [1.8, 1.8, 2.2, 2.0, 2.8, 1.7, 2.2, 1.8],
        "Gerçek T4 koşularının özeti",
    ),
    (
        (
            "Yöntem",
            "Accuracy",
            "Macro-F1",
            "Weighted F1",
            "Balanced accuracy",
            "Cohen's kappa",
            "Test N",
        ),
        [2.1, 2.2, 2.3, 2.3, 2.9, 2.4, 2.4],
        "Test kümesi metrikleri (1.800 görüntü)",
    ),
    (
        ("", "AdaLoRA doğru", "AdaLoRA yanlış"),
        [4.0, 6.3, 6.3],
        "McNemar eşleştirilmiş tablosu",
    ),
    (
        ("Sınıf", "IA³ F1", "AdaLoRA F1"),
        [8.6, 4.0, 4.0],
        "Sınıf bazlı test F1 karşılaştırması",
    ),
    (
        ("Gerçek → Tahmin", "IA³", "AdaLoRA"),
        [8.6, 4.0, 4.0],
        "En sık sınıf karışmaları",
    ),
]


# ---------------------------------------------------------------------------
# Low-level OOXML helpers
# ---------------------------------------------------------------------------


def _insert_before_first(parent, child, successor_tags: tuple[str, ...]) -> None:
    for tag in successor_tags:
        found = parent.find(qn(tag))
        if found is not None:
            found.addprevious(child)
            return
    parent.append(child)


def set_rfonts(rpr, name: str) -> None:
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)


def set_language(rpr, lang: str = "tr-TR") -> None:
    existing = rpr.find(qn("w:lang"))
    if existing is not None:
        rpr.remove(existing)
    el = OxmlElement("w:lang")
    el.set(qn("w:val"), lang)
    el.set(qn("w:eastAsia"), lang)
    el.set(qn("w:bidi"), "ar-SA")
    rpr.append(el)


def set_style_font(style, name: str, size: float, bold: bool = False, italic: bool = False) -> None:
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    rpr = style.element.get_or_add_rPr()
    set_rfonts(rpr, name)


def set_cell_shading(cell, fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    old = tcpr.find(qn("w:shd"))
    if old is not None:
        tcpr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    _insert_before_first(
        tcpr,
        shd,
        (
            "w:noWrap",
            "w:tcMar",
            "w:textDirection",
            "w:tcFitText",
            "w:vAlign",
            "w:hideMark",
        ),
    )


def set_paragraph_shading(paragraph, fill: str) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    _insert_before_first(
        ppr,
        shd,
        (
            "w:tabs",
            "w:suppressAutoHyphens",
            "w:kinsoku",
            "w:wordWrap",
            "w:overflowPunct",
            "w:topLinePunct",
            "w:autoSpaceDE",
            "w:autoSpaceDN",
            "w:bidi",
            "w:adjustRightInd",
            "w:snapToGrid",
            "w:spacing",
            "w:ind",
            "w:contextualSpacing",
            "w:mirrorIndents",
            "w:suppressOverlap",
            "w:jc",
        ),
    )


def set_paragraph_border(paragraph, edge: str, color: str, sz: int = 6, space: int = 4) -> None:
    ppr = paragraph._p.get_or_add_pPr()
    pBdr = ppr.find(qn("w:pBdr"))
    if pBdr is None:
        pBdr = OxmlElement("w:pBdr")
        _insert_before_first(
            ppr,
            pBdr,
            (
                "w:shd",
                "w:tabs",
                "w:suppressAutoHyphens",
                "w:kinsoku",
                "w:spacing",
                "w:ind",
                "w:jc",
            ),
        )
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), str(space))
    el.set(qn("w:color"), color)
    pBdr.append(el)


def set_table_borders(table, color: str = "B7CACA", sz: int = 4) -> None:
    tblpr = table._tbl.tblPr
    old = tblpr.find(qn("w:tblBorders"))
    if old is not None:
        tblpr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    _insert_before_first(
        tblpr,
        borders,
        ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook"),
    )


def set_table_cell_margins(table, top: int = 45, bottom: int = 45, left: int = 65, right: int = 65) -> None:
    tblpr = table._tbl.tblPr
    old = tblpr.find(qn("w:tblCellMar"))
    if old is not None:
        tblpr.remove(old)
    mar = OxmlElement("w:tblCellMar")
    for edge, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:w"), str(value))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    _insert_before_first(tblpr, mar, ("w:tblLook",))


def mark_header_row(row) -> None:
    trpr = row._tr.get_or_add_trPr()
    if trpr.find(qn("w:cantSplit")) is None:
        trpr.append(OxmlElement("w:cantSplit"))
    if trpr.find(qn("w:tblHeader")) is None:
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        trpr.append(el)


def mark_cant_split(row) -> None:
    trpr = row._tr.get_or_add_trPr()
    if trpr.find(qn("w:cantSplit")) is None:
        trpr.append(OxmlElement("w:cantSplit"))


# ---------------------------------------------------------------------------
# Runs, hyperlinks and inline Markdown
# ---------------------------------------------------------------------------


def styled_run(
    paragraph,
    text: str,
    *,
    font: str = BODY_FONT,
    size: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK,
    underline: bool = False,
):
    run = paragraph.add_run(text)
    run.font.name = font
    rpr = run._element.get_or_add_rPr()
    set_rfonts(rpr, font)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.underline = underline
    run.font.color.rgb = color
    return run


def add_hyperlink(paragraph, url: str, text: str, *, size: float, bold: bool = False) -> None:
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), BODY_FONT)
    rpr.append(rfonts)
    if bold:
        rpr.append(OxmlElement("w:b"))
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0F6E6E")
    rpr.append(color)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(round(size * 2))))
    rpr.append(sz)
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(int(round(size * 2))))
    rpr.append(szcs)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.append(u)

    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    run.append(rpr)
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


INLINE_RE = re.compile(
    r"(?P<bold>\*\*(?P<bold_text>.+?)\*\*)"
    r"|(?P<code>`(?P<code_text>[^`]+)`)"
    r"|(?P<link>\[(?P<link_text>[^\]]+)\]\((?P<link_url>[^)]+)\))"
    r"|(?P<bare>https?://[^\s)]+)"
    r"|(?P<italic>\*(?P<italic_text>[^*]+)\*)"
)


def add_inline(paragraph, text: str, *, size: float = 10.5, bold: bool = False) -> None:
    pos = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > pos:
            styled_run(paragraph, text[pos : match.start()], size=size, bold=bold)
        if match.group("bold"):
            add_inline(paragraph, match.group("bold_text"), size=size, bold=True)
        elif match.group("code"):
            styled_run(
                paragraph,
                match.group("code_text"),
                font=CODE_FONT,
                size=max(size - 1.0, 7.5),
                bold=bold,
                color=CODE,
            )
        elif match.group("link"):
            add_hyperlink(
                paragraph,
                match.group("link_url"),
                match.group("link_text"),
                size=size,
                bold=bold,
            )
        elif match.group("bare"):
            url = match.group("bare").rstrip(".,;")
            add_hyperlink(paragraph, url, url, size=size, bold=bold)
        elif match.group("italic"):
            styled_run(
                paragraph,
                match.group("italic_text"),
                size=size,
                bold=bold,
                italic=True,
            )
        pos = match.end()
    if pos < len(text):
        styled_run(paragraph, text[pos:], size=size, bold=bold)


# ---------------------------------------------------------------------------
# Document setup
# ---------------------------------------------------------------------------


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)

    normal = doc.styles["Normal"]
    set_style_font(normal, BODY_FONT, 10.5)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_language(normal.element.get_or_add_rPr())

    heading_specs = [
        ("Heading 1", 18.0, 18.0, 8.0),
        ("Heading 2", 13.5, 14.0, 6.0),
        ("Heading 3", 11.5, 10.0, 4.0),
    ]
    for name, size, before, after in heading_specs:
        style = doc.styles[name]
        set_style_font(style, HEAD_FONT if name != "Heading 3" else BODY_FONT, size, bold=True)
        style.font.color.rgb = DEEP if name != "Heading 3" else INK
        style.font.italic = False
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.line_spacing = 1.0
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    for name in ("List Bullet", "List Number"):
        style = doc.styles[name]
        set_style_font(style, BODY_FONT, 10.5)
        if name == "List Number":
            style.paragraph_format.left_indent = Cm(0.95)
            style.paragraph_format.first_line_indent = Cm(-0.55)
        else:
            style.paragraph_format.left_indent = Cm(0.65)
            style.paragraph_format.first_line_indent = Cm(-0.35)
        style.paragraph_format.space_after = Pt(3)
        style.paragraph_format.line_spacing = 1.15
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    cap = doc.styles.add_style("ReportCaption", WD_STYLE_TYPE.PARAGRAPH)
    cap.base_style = doc.styles["Normal"]
    set_style_font(cap, BODY_FONT, 9.0, italic=True)
    cap.font.color.rgb = GRAY
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(3)
    cap.paragraph_format.space_after = Pt(10)
    cap.paragraph_format.line_spacing = 1.0

    code = doc.styles.add_style("ReportCode", WD_STYLE_TYPE.PARAGRAPH)
    code.base_style = doc.styles["Normal"]
    set_style_font(code, CODE_FONT, 8.5)
    code.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    code.paragraph_format.space_before = Pt(4)
    code.paragraph_format.space_after = Pt(8)
    code.paragraph_format.line_spacing = 1.0
    code.paragraph_format.left_indent = Cm(0.25)

    quote = doc.styles.add_style("ReportQuote", WD_STYLE_TYPE.PARAGRAPH)
    quote.base_style = doc.styles["Normal"]
    set_style_font(quote, BODY_FONT, 10.0, italic=True)
    quote.font.color.rgb = GRAY
    quote.paragraph_format.left_indent = Cm(0.3)
    quote.paragraph_format.right_indent = Cm(0.3)
    quote.paragraph_format.space_before = Pt(4)
    quote.paragraph_format.space_after = Pt(10)
    quote.paragraph_format.line_spacing = 1.1

    # Page numbering starts at 0 on the title page; the first content page is 1.
    sectpr = section._sectPr
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:start"), "0")
    cols = sectpr.find(qn("w:cols"))
    if cols is not None:
        cols.addprevious(pg_num)
    else:
        sectpr.append(pg_num)

    section.different_first_page_header_footer = True

    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.text = ""
    fp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    fp.paragraph_format.tab_stops.add_tab_stop(
        Cm(CONTENT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT
    )
    fp.paragraph_format.space_before = Pt(2)
    fp.paragraph_format.space_after = Pt(0)
    set_paragraph_border(fp, "top", "C7D8D8", sz=4, space=4)
    styled_run(
        fp,
        "Bulut Altı Biyo-İndikatör Analizi\t\tSayfa ",
        size=8.5,
        color=GRAY,
    )
    field_run = fp.add_run()
    rpr = field_run._element.get_or_add_rPr()
    set_rfonts(rpr, BODY_FONT)
    field_run.font.size = Pt(8.5)
    field_run.font.color.rgb = GRAY
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    result = OxmlElement("w:t")
    result.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    for el in (fld_begin, instr, fld_sep, result, fld_end):
        field_run._r.append(el)

    title_page_footer = section.first_page_footer
    title_page_footer.is_linked_to_previous = False
    title_page_footer.paragraphs[0].text = ""

    doc.core_properties.title = "Bulut Altı Biyo-İndikatör Analizi"
    doc.core_properties.subject = (
        "EVA-02 üzerinde IA³ ve AdaLoRA ile fitoplankton sınıflandırması"
    )
    doc.core_properties.author = (
        "Eyüp Cankat Sümer, Buse Gündüz, Salih Emre Kesici, Yusuf Karaman"
    )
    doc.core_properties.keywords = "EVA-02, IA3, AdaLoRA, fitoplankton, WHOI-Plankton"
    doc.core_properties.comments = "Derin Öğrenme Projesi final raporu"
    doc.core_properties.language = "tr-TR"


def add_title_page(doc: Document) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(115)
    p.paragraph_format.space_after = Pt(0)
    styled_run(
        p,
        "DERİN ÖĞRENME PROJESİ  ·  FİNAL RAPORU",
        size=9.5,
        bold=True,
        color=TEAL,
    )

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    styled_run(p, "Bulut Altı Biyo-İndikatör Analizi", font=HEAD_FONT, size=27, bold=True, color=INK)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(20)
    p.paragraph_format.line_spacing = 1.1
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    styled_run(
        p,
        "EVA-02 üzerinde IA³ ve AdaLoRA ile fitoplankton sınıflandırması",
        size=14.5,
        color=DEEP,
    )

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(24)
    set_paragraph_border(p, "bottom", "0F4C5C", sz=8, space=1)

    for text, size, color, bold in (
        (
            "Ekip: Eyüp Cankat Sümer · Buse Gündüz · Salih Emre Kesici · Yusuf Karaman",
            11.0,
            INK,
            True,
        ),
        ("17 Aralık 2026", 10.5, GRAY, False),
        ("github.com/xGhostxs/derin_ogrenme", 10.0, TEAL, False),
    ):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        styled_run(p, text, size=size, bold=bold, color=color)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(200)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    styled_run(
        p,
        "Veri kaynağı: WHOI-Plankton (DOI 10.1575/1912/7341) · HF aynası nf-whoi/whoi-plankton-small",
        size=8.5,
        color=GRAY,
    )
    doc.add_page_break()


# ---------------------------------------------------------------------------
# Body elements
# ---------------------------------------------------------------------------


def add_heading_element(doc: Document, text: str, level: int) -> None:
    style = "Heading 1" if level == 1 else "Heading 2" if level == 2 else "Heading 3"
    p = doc.add_paragraph(style=style)
    add_inline(p, text, size={1: 18.0, 2: 13.5, 3: 11.5}[level], bold=True)
    # add_inline uses the body font; switch heading runs to the heading style fonts.
    head_font = HEAD_FONT if level != 3 else BODY_FONT
    for run in p.runs:
        if run.font.name == BODY_FONT:
            run.font.name = head_font
            set_rfonts(run._element.get_or_add_rPr(), head_font)


def add_paragraph_element(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    if text.startswith("**Durum:**"):
        p.style = doc.styles["ReportQuote"]
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.keep_together = True
        set_paragraph_shading(p, "EAF4F3")
        add_inline(p, text, size=10.0)
    else:
        if any(len(token) >= 28 for token in re.findall(r"`([^`]+)`", text)):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_inline(p, text, size=10.5)


def add_list_item(doc: Document, text: str, ordered: bool) -> None:
    p = doc.add_paragraph(style="List Number" if ordered else "List Bullet")
    add_inline(p, text, size=10.5)


def add_quote(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="ReportQuote")
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_paragraph_shading(p, "EAF4F3")
    add_inline(p, text, size=10.0)


def add_code_block(doc: Document, lines: list[str]) -> None:
    p = doc.add_paragraph(style="ReportCode")
    set_paragraph_shading(p, "F2F5F5")
    for edge in ("top", "bottom", "left", "right"):
        set_paragraph_border(p, edge, "D5E2E2", sz=4, space=4)
    for idx, line in enumerate(lines):
        run = styled_run(p, line, font=CODE_FONT, size=8.5, color=INK)
        if idx != len(lines) - 1:
            run.add_break()


def add_caption(doc: Document, label: str, text: str) -> None:
    p = doc.add_paragraph(style="ReportCaption")
    p.paragraph_format.keep_with_next = True
    styled_run(p, f"{label} — ", size=9.0, bold=True, italic=True, color=DEEP)
    styled_run(p, text, size=9.0, italic=True, color=GRAY)


def add_figure(doc: Document, filename: str, caption: str, number: int, width_cm: float) -> None:
    from PIL import Image

    path = FIGURES / filename
    if not path.exists():
        raise FileNotFoundError(f"Figür bulunamadı: {path}")
    with Image.open(path) as im:
        w_px, h_px = im.size
    width = width_cm
    max_height = 11.0
    height = width * h_px / w_px
    if height > max_height:
        width = width * max_height / height
        height = max_height

    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    shape = run.add_picture(str(path), width=Cm(width))
    docpr = shape._inline.docPr
    docpr.set("descr", caption)
    docpr.set("title", f"Şekil {number}")

    cap = doc.add_paragraph(style="ReportCaption")
    cap.paragraph_format.keep_together = True
    styled_run(cap, f"Şekil {number} — ", size=9.0, bold=True, italic=True, color=DEEP)
    styled_run(cap, caption, size=9.0, italic=True, color=GRAY)


def parse_table_lines(lines: list[str]) -> tuple[list[list[str]], list[str]]:
    rows: list[list[str]] = []
    aligns: list[str] = []
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if idx == 1 and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
            for c in cells:
                c = c.replace(" ", "")
                if c.startswith(":") and c.endswith(":"):
                    aligns.append("center")
                elif c.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            continue
        rows.append(cells)
    if len(rows) > 0 and len(aligns) != len(rows[0]):
        aligns = ["left"] * len(rows[0])
    return rows, aligns


def add_table(doc: Document, lines: list[str], index: int) -> None:
    rows, aligns = parse_table_lines(lines)
    if not rows:
        return
    ncols = len(rows[0])
    if any(len(r) != ncols for r in rows):
        raise ValueError(f"Tablo {index + 1} satırlarında sütun sayısı uyuşmuyor")

    spec = TABLE_SPECS[index] if index < len(TABLE_SPECS) else None
    if spec is not None and tuple(rows[0]) == spec[0]:
        _header, widths, caption = spec
    else:
        widths = [CONTENT_WIDTH_CM / ncols] * ncols
        caption = None
        if spec is not None:
            print(f"[uyarı] Tablo {index + 1} başlığı beklenenden farklı: {rows[0]}", flush=True)

    if caption:
        add_caption(doc, f"Tablo {index + 1}", caption)

    table = doc.add_table(rows=len(rows), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    set_table_cell_margins(table)

    for j, width in enumerate(widths):
        table.columns[j].width = Cm(width)

    for i, row_data in enumerate(rows):
        row = table.rows[i]
        if i == 0:
            mark_header_row(row)
        else:
            mark_cant_split(row)
        for j, text in enumerate(row_data):
            cell = row.cells[j]
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if i == 0:
                set_cell_shading(cell, "0F4C5C")
            elif i % 2 == 0:
                set_cell_shading(cell, "EEF5F5")
            else:
                set_cell_shading(cell, "FFFFFF")

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.alignment = {
                "left": WD_ALIGN_PARAGRAPH.LEFT,
                "right": WD_ALIGN_PARAGRAPH.RIGHT,
                "center": WD_ALIGN_PARAGRAPH.CENTER,
            }[aligns[j] if j < len(aligns) else "left"]
            if i < len(rows) - 1:
                p.paragraph_format.keep_with_next = True
            if i == 0:
                add_inline(p, text, size=8.5, bold=True)
                for run in p.runs:
                    run.font.color.rgb = WHITE
                for hl in p._p.findall(qn("w:hyperlink")):
                    pass
            else:
                add_inline(p, text, size=8.5)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(4)
    spacer.add_run("").font.size = Pt(2)


def collect_list_item(lines: list[str], i: int, prefix_re: str) -> tuple[str, int]:
    first = re.sub(prefix_re, "", lines[i].strip())
    parts = [first]
    i += 1
    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if not s:
            break
        if re.match(r"^([-*+] |\d+\. )", s) or s.startswith(("#", "|", "```", "> ")):
            break
        if raw.startswith((" ", "\t")):
            parts.append(s)
            i += 1
            continue
        break
    return " ".join(parts), i


def collect_paragraph(lines: list[str], i: int) -> tuple[str, int]:
    parts = [lines[i].strip()]
    i += 1
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            break
        if s.startswith(("#", "|", "```", "> ")) or re.match(r"^([-*+] |\d+\. )", s):
            break
        parts.append(s)
        i += 1
    return " ".join(parts), i


def read_source_lines(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    # Drop the top title and subtitle: they live on the title page.
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    while lines and not lines[0].strip():
        lines = lines[1:]
    if lines and lines[0].startswith("## "):
        lines = lines[1:]
    return lines


def build_body(doc: Document, lines: list[str]) -> None:
    i = 0
    table_idx = 0
    figure_idx = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            add_code_block(doc, code_lines)
            continue

        if stripped.startswith("|"):
            table_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            add_table(doc, table_lines, table_idx)
            table_idx += 1
            continue

        if stripped.startswith("### ") or stripped.startswith("## "):
            level = 2 if stripped.startswith("### ") else 1
            prefix = "###" if level == 2 else "##"
            title = stripped[len(prefix) + 1 :].strip()

            key = (prefix, title)
            if key in FIGURES_BEFORE_HEADING:
                for filename, caption, width in FIGURES_BEFORE_HEADING[key]:
                    figure_idx += 1
                    add_figure(doc, filename, caption, figure_idx, width)

            if level == 1 and (
                title.startswith("Kaynaklar") or title.startswith("Ek:")
            ):
                doc.add_page_break()
            add_heading_element(doc, title, level)
            i += 1
            continue

        if stripped.startswith("> "):
            add_quote(doc, stripped[2:].strip())
            i += 1
            continue

        if re.match(r"^- ", stripped):
            text, i = collect_list_item(lines, i, r"^- ")
            add_list_item(doc, text, ordered=False)
            continue

        if re.match(r"^\d+\. ", stripped):
            text, i = collect_list_item(lines, i, r"^\d+\. ")
            add_list_item(doc, text, ordered=True)
            continue

        text, i = collect_paragraph(lines, i)
        add_paragraph_element(doc, text)


# ---------------------------------------------------------------------------
# Export and verification
# ---------------------------------------------------------------------------


def export_docx_to_pdf(docx_path: Path, pdf_path: Path) -> None:
    import win32com.client as win32

    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(
            str(docx_path), ReadOnly=False, AddToRecentFiles=False
        )
        doc.ExportAsFixedFormat(
            OutputFileName=str(pdf_path),
            ExportFormat=17,
            OpenAfterExport=False,
            OptimizeFor=0,
            Range=0,
            Item=0,
            IncludeDocProps=True,
            KeepIRM=True,
            CreateBookmarks=1,
            DocStructureTags=True,
            BitmapMissingFonts=True,
            UseISO19005_1=False,
        )
        doc.Close(False)
    finally:
        word.Quit()


def verify_pdf(pdf_path: Path) -> list[str]:
    import fitz

    problems: list[str] = []
    doc = fitz.open(pdf_path)
    text = "\n".join(page.get_text() for page in doc)
    normalized = re.sub(r"\s+", " ", text)

    expected = [
        "0,9257",
        "0,9457",
        "89.100",
        "2.111.484",
        "%0,1038",
        "%2,4027",
        "0,000107",
        "0,0201",
        "23,7",
        "1,78",
        "0,8100",
        "0,8702",
        "5.260",
        "2.982,3",
        "5.304,4",
        "Özet",
        "1. Giriş",
        "2. Veri ve etik/lisans notu",
        "3. Yöntem",
        "4. Deneysel sonuçlar",
        "5. Sınırlılıklar",
        "6. Sonuç ve gelecek çalışma",
        "Kaynaklar",
        "Ek: Yeniden üretilebilirlik",
        "EVA-CLIP",
        "masked image modeling",
        "negatif kosinüs",
        "SwiGLU",
        "RoPE",
        "attn.q_proj",
        "mlp.fc1_g",
        "mlp.fc1_x",
        "84 lineer katman",
        "tinit=526",
        "Eyüp Cankat Sümer",
        "Buse Gündüz",
        "Salih Emre Kesici",
        "Yusuf Karaman",
        "online veri augmentasyonu",
        "gradient augmentation",
        "katman bazlı rank",
        "önem skoru",
        "diklik düzenleyicisi",
        "Efron",
        "Dietterich",
        "McNemar",
        "1.668",
        "1.703",
        "0,9833",
        "0,9832",
    ]
    for needle in expected:
        if needle not in normalized:
            problems.append(f"eksik metin: {needle!r}")
    for n in range(1, len(TABLE_SPECS) + 1):
        if f"Tablo {n} —" not in normalized:
            problems.append(f"eksik tablo altyazısı: Tablo {n}")
    figure_count = sum(len(items) for items in FIGURES_BEFORE_HEADING.values())
    for n in range(1, figure_count + 1):
        if f"Şekil {n} —" not in normalized:
            problems.append(f"eksik şekil altyazısı: Şekil {n}")

    toc = doc.get_toc()
    if len(toc) < 8:
        problems.append(f"PDF yer imi az: {len(toc)}")
    if doc.page_count < 10:
        problems.append(f"sayfa sayısı beklenenden az: {doc.page_count}")
    if "\ufffd" in text or "??" in text:
        problems.append("PDF metninde bozuk karakter veya '??' var")

    meta = doc.metadata or {}
    if "Bulut Altı" not in (meta.get("title") or ""):
        problems.append(f"PDF başlık metadata'sı beklenen değil: {meta.get('title')!r}")

    doc.close()
    return problems


def render_pages(pdf_path: Path, qa_dir: Path, dpi: int = 110) -> None:
    import fitz

    qa_dir.mkdir(parents=True, exist_ok=True)
    for old in qa_dir.glob("page-*.png"):
        old.unlink()
    doc = fitz.open(pdf_path)
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=dpi)
        pix.save(str(qa_dir / f"page-{idx:02d}.png"))
    print(f"QA sayfaları: {doc.page_count} → {qa_dir}")
    doc.close()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPORT_MD)
    parser.add_argument("--output", type=Path, default=OUTPUT_PDF)
    parser.add_argument("--qa-dir", type=Path, default=None)
    parser.add_argument("--keep-docx", type=Path, default=None)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    if not args.source.exists():
        print(f"Kaynak bulunamadı: {args.source}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="report_build_") as tmp:
        tmp_dir = Path(tmp)
        docx_path = tmp_dir / "final_report.docx"
        pdf_tmp = tmp_dir / "final_report.pdf"

        doc = Document()
        configure_document(doc)
        add_title_page(doc)
        build_body(doc, read_source_lines(args.source))
        doc.save(docx_path)

        if args.keep_docx is not None:
            args.keep_docx.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(docx_path, args.keep_docx)
            print(f"DOCX: {args.keep_docx}")

        export_docx_to_pdf(docx_path, pdf_tmp)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_tmp, args.output)
        print(f"PDF: {args.output} ({args.output.stat().st_size / 1024:.0f} KB)")

        if args.qa_dir is not None:
            render_pages(args.output, args.qa_dir)

    if not args.no_verify:
        problems = verify_pdf(args.output)
        if problems:
            print("Doğrulama sorunları:", file=sys.stderr)
            for problem in problems:
                print(f" - {problem}", file=sys.stderr)
            return 1
        print("Doğrulama: metin, tablo/şekil altyazıları, yer imleri ve metadata tamam.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
