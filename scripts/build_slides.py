"""Build slides/proje_sunum.pptx from the project content and figures.

The deck has exactly 10 widescreen (16:9) slides, speaker notes on every
slide, native editable tables and alt text on every picture.  Figures are the
verified 300 dpi PNG outputs under results/figures/; no chart is redrawn.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "results" / "figures"
OUTPUT = ROOT / "slides" / "proje_sunum.pptx"

# Canvas geometry (inches)
SLIDE_W = 13.333
SLIDE_H = 7.5
MARGIN = 0.65
CONTENT_W = SLIDE_W - 2 * MARGIN

# Design system
NAVY = "0B2233"
DEEP = "0F4C5C"
TEAL = "1C7C7C"
CORAL = "E76F51"
CORAL_DARK = "B84A32"
GOLD = "E9C46A"
MINT = "8FD3C7"
BG = "F7FAFA"
WHITE = "FFFFFF"
INK = "0B2233"
MUTED = "5F7279"
BORDER = "D5E3E3"
SOFT_TEAL = "E8F3F1"
SOFT_CORAL = "FBEDE8"
SOFT_GOLD = "FBF3DF"
DARK_CARD = "12374A"
DARK_BORDER = "245566"
FOOTER_DARK = "86A3AE"

HEAD = "Cambria"
BODY = "Calibri"

LENS_RING_COLORS = ("1A4050", "214C5B", "2B5F6C", "4F8E96")


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def set_bg(slide, color: str) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)


def no_shadow(shape) -> None:
    try:
        shape.shadow.inherit = False
    except Exception:
        pass


def add_shape(
    slide,
    kind,
    x,
    y,
    w,
    h,
    *,
    fill=WHITE,
    line=BORDER,
    line_width=1.0,
    radius=None,
    name=None,
):
    shape = slide.shapes.add_shape(
        kind, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(line_width)
    if radius is not None and len(shape.adjustments) > 0:
        shape.adjustments[0] = radius
    no_shadow(shape)
    if shape.has_text_frame:
        shape.text_frame.text = ""
    if name:
        shape.name = name
    return shape


def card(
    slide,
    x,
    y,
    w,
    h,
    *,
    fill=WHITE,
    line=BORDER,
    line_width=1.0,
    radius=0.085,
    shape_kind=MSO_SHAPE.ROUNDED_RECTANGLE,
    name=None,
):
    return add_shape(
        slide,
        shape_kind,
        x,
        y,
        w,
        h,
        fill=fill,
        line=line,
        line_width=line_width,
        radius=radius if shape_kind == MSO_SHAPE.ROUNDED_RECTANGLE else None,
        name=name,
    )


def add_rich(
    slide,
    x,
    y,
    w,
    h,
    paragraphs,
    *,
    size=14,
    color=INK,
    font=BODY,
    bold=False,
    italic=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    line_spacing=1.0,
    space_after=0,
    space_before=0,
    margins=(0, 0, 0, 0),
    name=None,
):
    """Add a text box.

    ``paragraphs`` is a string (split on newlines), a list whose items are
    strings or lists of ``(text, style_dict)`` runs.
    """
    box = slide.shapes.add_textbox(
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = Inches(margins[0])
    tf.margin_right = Inches(margins[1])
    tf.margin_top = Inches(margins[2])
    tf.margin_bottom = Inches(margins[3])
    tf.vertical_anchor = anchor

    if isinstance(paragraphs, str):
        paragraphs = paragraphs.split("\n")
    for idx, para in enumerate(paragraphs):
        if isinstance(para, str):
            runs = [(para, {})]
        else:
            runs = para
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        p.space_before = Pt(space_before if idx == 0 else 0)
        for text, style in runs:
            run = p.add_run()
            run.text = text
            f = run.font
            f.name = style.get("font", font)
            f.size = Pt(style.get("size", size))
            f.bold = style.get("bold", bold)
            f.italic = style.get("italic", italic)
            f.color.rgb = rgb(style.get("color", color))
    if name:
        box.name = name
    return box


def add_text(slide, x, y, w, h, text, **kwargs):
    return add_rich(slide, x, y, w, h, text, **kwargs)


def add_picture_box(
    slide,
    filename: str,
    x,
    y,
    w,
    h,
    alt_text: str,
    *,
    pad=0.12,
    name: str | None = None,
):
    path = FIGURES / filename
    if not path.exists():
        raise FileNotFoundError(f"Figür bulunamadı: {path}")
    with Image.open(path) as im:
        iw, ih = im.size
    avail_w = max(w - 2 * pad, 0.1)
    avail_h = max(h - 2 * pad, 0.1)
    scale = min(avail_w / iw, avail_h / ih)
    pw = iw * scale
    ph = ih * scale
    px = x + (w - pw) / 2
    py = y + (h - ph) / 2
    pic = slide.shapes.add_picture(
        str(path), Inches(px), Inches(py), Inches(pw), Inches(ph)
    )
    c_nv_pr = pic._element.nvPicPr.cNvPr
    c_nv_pr.set("descr", alt_text)
    c_nv_pr.set("title", alt_text)
    if name:
        c_nv_pr.set("name", name)
    return pic


def add_footer(slide, number: int, *, dark=False) -> None:
    color = FOOTER_DARK if dark else MUTED
    add_text(
        slide,
        MARGIN,
        7.14,
        7.2,
        0.22,
        "Bulut Altı Biyo-İndikatör Analizi · Derin Öğrenme Projesi",
        size=10,
        color=color,
    )
    add_text(
        slide,
        SLIDE_W - MARGIN - 1.1,
        7.14,
        1.1,
        0.22,
        f"{number:02d} / 10",
        size=10,
        color=color,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )


def add_header(slide, kicker: str, title: str, *, title_size=30) -> None:
    add_text(
        slide,
        MARGIN,
        0.42,
        CONTENT_W,
        0.24,
        kicker,
        size=11,
        color=TEAL,
        bold=True,
    )
    add_text(
        slide,
        MARGIN - 0.02,
        0.68,
        CONTENT_W + 0.04,
        0.64,
        title,
        size=title_size,
        color=NAVY,
        font=HEAD,
        bold=True,
        line_spacing=0.95,
    )


def add_notes(slide, presenter: str, duration: str, lines: list[str]) -> None:
    text = f"Süre: {duration} · Konuşmacı: {presenter}\n\n" + "\n".join(lines)
    slide.notes_slide.notes_text_frame.text = text


def draw_lens_motif(
    slide,
    cx: float,
    cy: float,
    diameter: float,
    *,
    ring_colors=LENS_RING_COLORS,
    plus_color=MINT,
    dot_color=CORAL,
) -> None:
    diameters = [1.0, 0.76, 0.55, 0.36]
    widths = [1.6, 1.35, 1.1, 1.0]
    for frac, color, width in zip(diameters, ring_colors, widths):
        d = diameter * frac
        ring = add_shape(
            slide,
            MSO_SHAPE.OVAL,
            cx - d / 2,
            cy - d / 2,
            d,
            d,
            fill=None,
            line=color,
            line_width=width,
            name="Mercek halkası",
        )
        ring.text_frame.text = ""
    arm = diameter * 0.16
    thick = max(diameter * 0.008, 0.015)
    add_shape(
        slide,
        MSO_SHAPE.RECTANGLE,
        cx - arm,
        cy - thick / 2,
        arm * 2,
        thick,
        fill=plus_color,
        line=None,
        name="Artı yatay",
    )
    add_shape(
        slide,
        MSO_SHAPE.RECTANGLE,
        cx - thick / 2,
        cy - arm,
        thick,
        arm * 2,
        fill=plus_color,
        line=None,
        name="Artı dikey",
    )
    dot_d = diameter * 0.045
    add_shape(
        slide,
        MSO_SHAPE.OVAL,
        cx + diameter * 0.13,
        cy - diameter * 0.15,
        dot_d,
        dot_d,
        fill=dot_color,
        line=None,
        name="Örnek noktası",
    )


def stat_card(
    slide,
    x,
    y,
    w,
    h,
    value: str,
    label: str,
    sub: str = "",
    *,
    accent=TEAL,
    label_color=INK,
    sub_color=MUTED,
    fill=WHITE,
    border=BORDER,
    value_size=32,
    label_size=11,
    sub_size=10,
    value_top=0.12,
) -> None:
    card(slide, x, y, w, h, fill=fill, line=border)
    inner = w - 0.42
    add_text(
        slide,
        x + 0.21,
        y + value_top,
        inner,
        0.56,
        value,
        size=value_size,
        color=accent,
        bold=True,
        line_spacing=0.95,
    )
    add_text(
        slide,
        x + 0.21,
        y + value_top + 0.60,
        inner,
        0.24,
        label,
        size=label_size,
        color=label_color,
        bold=True,
    )
    if sub:
        add_text(
            slide,
            x + 0.21,
            y + value_top + 0.85,
            inner,
            h - value_top - 0.88,
            sub,
            size=sub_size,
            color=sub_color,
            line_spacing=1.0,
        )


def set_cell_border(cell, color: str = BORDER, width_pt: float = 0.75) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        old = tc_pr.find(qn(tag))
        if old is not None:
            tc_pr.remove(old)
    for tag in ("a:lnB", "a:lnT", "a:lnR", "a:lnL"):
        ln = OxmlElement(tag)
        ln.set("w", str(int(width_pt * 12700)))
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solid = OxmlElement("a:solidFill")
        clr = OxmlElement("a:srgbClr")
        clr.set("val", color)
        solid.append(clr)
        ln.append(solid)
        dash = OxmlElement("a:prstDash")
        dash.set("val", "solid")
        ln.append(dash)
        tc_pr.insert(0, ln)


def set_table_cell(
    cell,
    text: str,
    *,
    size: float = 11.5,
    color: str = INK,
    bold: bool = False,
    fill: str = WHITE,
    align=PP_ALIGN.LEFT,
    border: str = BORDER,
    font: str = BODY,
) -> None:
    cell.fill.solid()
    cell.fill.fore_color.rgb = rgb(fill)
    cell.margin_left = Inches(0.09)
    cell.margin_right = Inches(0.09)
    cell.margin_top = Inches(0.02)
    cell.margin_bottom = Inches(0.02)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf = cell.text_frame
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 0.95
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)
    set_cell_border(cell, border, 0.75)


def add_styled_table(
    slide,
    x: float,
    y: float,
    col_widths: list[float],
    row_heights: list[float],
    rows: list[list[str]],
    *,
    header_fill: str = DEEP,
    header_color: str = WHITE,
    header_size: float = 11,
    body_size: float = 11,
    body_fills=(WHITE, SOFT_TEAL),
    aligns: list | None = None,
    bold_rows: set[int] | None = None,
    cell_colors: dict[tuple[int, int], str] | None = None,
    name: str | None = None,
):
    n_rows = len(rows)
    n_cols = len(col_widths)
    total_w = sum(col_widths)
    total_h = sum(row_heights)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(x), Inches(y), Inches(total_w), Inches(total_h)
    )
    table = shape.table
    table.first_row = False
    table.horz_banding = False
    if name:
        shape.name = name
    for idx, width in enumerate(col_widths):
        table.columns[idx].width = Inches(width)
    for idx, height in enumerate(row_heights):
        table.rows[idx].height = Inches(height)
    aligns = aligns or [PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * (n_cols - 1)
    bold_rows = bold_rows or set()
    cell_colors = cell_colors or {}
    for r, row in enumerate(rows):
        for c in range(n_cols):
            if r == 0:
                fill = header_fill
                color = header_color
                size = header_size
                bold = True
            else:
                fill = body_fills[(r - 1) % len(body_fills)]
                color = cell_colors.get((r, c), INK)
                size = body_size
                bold = r in bold_rows
            set_table_cell(
                table.cell(r, c),
                row[c],
                size=size,
                color=color,
                bold=bold,
                fill=fill,
                align=aligns[c] if c < len(aligns) else PP_ALIGN.CENTER,
            )
    return table


# ---------------------------------------------------------------------------
# Slide content
# ---------------------------------------------------------------------------


def slide_01_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, NAVY)
    draw_lens_motif(slide, 10.15, 3.45, 5.35)

    add_text(
        slide,
        MARGIN + 0.20,
        1.36,
        7.1,
        0.28,
        "DERİN ÖĞRENME PROJESİ · FİNAL SUNUMU",
        size=11,
        color=MINT,
        bold=True,
    )
    add_text(
        slide,
        MARGIN + 0.17,
        1.72,
        7.5,
        1.95,
        "Bulut Altı\nBiyo-İndikatör Analizi",
        size=40,
        color=WHITE,
        font=HEAD,
        bold=True,
        line_spacing=0.95,
    )
    add_text(
        slide,
        MARGIN + 0.20,
        3.78,
        7.0,
        0.90,
        "EVA-02 üzerinde IA³ ve AdaLoRA ile\nfitoplankton sınıflandırması",
        size=18,
        color="CBE5E0",
        line_spacing=1.12,
    )
    add_text(
        slide,
        MARGIN + 0.20,
        4.90,
        7.2,
        0.64,
        "Ekip: Eyüp Cankat Sümer · Buse Gündüz\nSalih Emre Kesici · Yusuf Karaman",
        size=14,
        color=WHITE,
        bold=True,
        line_spacing=1.05,
    )
    add_text(
        slide,
        MARGIN + 0.20,
        5.62,
        7.2,
        0.28,
        "17 Aralık 2026",
        size=13,
        color="92ABB4",
    )
    add_footer(slide, 1, dark=True)
    add_notes(
        slide,
        "Yusuf",
        "0:20",
        [
            "Konuşma metni: “Bu projede, mikroskop görüntülerinden 12 fitoplankton sınıfını sınıflandırmak için büyük bir görsel temel modeli iki hafif adaptör yaklaşımıyla uyarlıyoruz ve aynı test kümesinde karşılaştırıyoruz.”",
            "Akış: 10 slayt, toplam anlatım 9:30 (+ 0:30 pay = 10:00). Her ekip üyesi kendi bölümünü sunar.",
            "Tüm sayılar results/logs, results/metrics ve results/predictions çıktılarından alınmıştır; tahmini metrik yoktur.",
        ],
    )


def slide_02_motivation(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(slide, "MOTİVASYON", "Neden fitoplankton?")

    items = [
        "Fitoplankton ekosistem ve su kalitesi gözlemlerinde önemlidir.",
        "Görsel sınıflandırma, uzman incelemesini destekleme potansiyeli taşır.",
        "Benzer türler ince morfolojik ayrımlar gerektirir.",
        "Tam fine-tuning pahalıdır; parametre-verimli uyarlama aranır.",
    ]
    top = 1.52
    row_h = 0.95
    gap = 0.12
    for idx, text in enumerate(items, start=1):
        y = top + (idx - 1) * (row_h + gap)
        card(slide, MARGIN, y, 7.02, row_h)
        add_shape(
            slide,
            MSO_SHAPE.OVAL,
            MARGIN + 0.24,
            y + 0.24,
            0.46,
            0.46,
            fill=TEAL if idx != 4 else DEEP,
            line=None,
        )
        add_text(
            slide,
            MARGIN + 0.24,
            y + 0.24,
            0.46,
            0.46,
            f"{idx:02d}",
            size=12,
            color=WHITE,
            bold=True,
            align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        add_text(
            slide,
            MARGIN + 0.88,
            y + 0.11,
            5.95,
            0.73,
            text,
            size=14,
            color=INK,
            anchor=MSO_ANCHOR.MIDDLE,
            line_spacing=1.02,
        )

    right_x = 7.92
    right_w = SLIDE_W - MARGIN - right_x
    stats = [
        ("12", "seçilen sınıf", "WHOI-Plankton etiketleri", TEAL),
        ("12.000", "görüntü", "8.400 train · 1.800 val · 1.800 test", DEEP),
        ("1.800", "test görüntüsü", "12 sınıf × 150", TEAL),
    ]
    card_h = 1.30
    for idx, (value, label, sub, accent) in enumerate(stats):
        y = top + idx * (card_h + 0.14)
        stat_card(
            slide,
            right_x,
            y,
            right_w,
            card_h,
            value,
            label,
            sub,
            accent=accent,
            value_size=32,
            sub_size=10.5,
            value_top=0.10,
        )

    callout_y = 5.95
    card(
        slide,
        MARGIN,
        callout_y,
        CONTENT_W,
        0.78,
        fill=SOFT_CORAL,
        line="F3C4B5",
    )
    add_text(
        slide,
        MARGIN + 0.24,
        callout_y + 0.10,
        CONTENT_W - 0.48,
        0.58,
        [
            [
                ("Araştırma prototipi: ", {"bold": True, "color": CORAL_DARK}),
                (
                    "Model, laboratuvar uzmanının yerine geçen bir karar sistemi "
                    "olarak sunulmaz; sınıflandırmayı destekleyen bir prototiptir.",
                    {"color": INK},
                ),
            ]
        ],
        size=12.5,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    add_footer(slide, 2)
    add_notes(
        slide,
        "Yusuf",
        "0:40",
        [
            "Fitoplankton ekosistem ve su kalitesi gözlemlerinde birincil üretim ve su kalitesiyle ilişkilidir; mikroskop görüntülerinden sınıflandırma manuel incelemeyi destekleyebilir.",
            "Benzer türler ince morfolojik ayrımlar gerektirir; tam fine-tuning pahalıdır, bu yüzden parametre-verimli uyarlama aranır.",
            "Ölçek: 12 sınıf, 12.000 görüntü (8.400 train / 1.800 validation / 1.800 test); test kümesi 1.800 görüntü, sınıf başına 150.",
            "Vurgu: Bu bir araştırma prototipidir; laboratuvar uzmanının yerine geçen karar sistemi olarak sunulmayacak.",
        ],
    )


def slide_03_data(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(slide, "VERİ", "Veri: WHOI-Plankton aynası")

    left_x = MARGIN
    left_w = 5.28
    gap = 0.16
    half_w = (left_w - gap) / 2
    stat_card(
        slide,
        left_x,
        1.52,
        half_w,
        1.34,
        "12.000",
        "görüntü",
        "8.400 / 1.800 / 1.800",
        accent=TEAL,
        value_size=32,
        sub_size=10.5,
        value_top=0.10,
    )
    stat_card(
        slide,
        left_x + half_w + gap,
        1.52,
        half_w,
        1.34,
        "0",
        "duplicate · bozuk · hash çakışması",
        "tarama + SHA-256 kontrolü",
        accent=DEEP,
        value_size=32,
        label_size=10.5,
        sub_size=10.5,
        value_top=0.10,
    )

    detail_y = 3.00
    card(slide, left_x, detail_y, left_w, 1.48)
    add_text(
        slide,
        left_x + 0.20,
        detail_y + 0.12,
        left_w - 0.40,
        0.24,
        "Seçilen 12 sınıf ve stratified split",
        size=12,
        color=DEEP,
        bold=True,
    )
    detail_lines = [
        [("Her sınıf: ", {"bold": True}), ("700 train / 150 val / 150 test", {})],
        [("Seed 42 stratified split; ", {"bold": True}), ("12.000 benzersiz görüntü", {})],
        [
            ("source_split ", {"bold": True, "font": "Consolas", "color": DEEP}),
            ("HF kaynağı · ", {}),
            ("split ", {"bold": True, "font": "Consolas", "color": DEEP}),
            ("yeni bölüm", {}),
        ],
    ]
    add_rich(
        slide,
        left_x + 0.20,
        detail_y + 0.43,
        left_w - 0.38,
        0.98,
        [
            [("• ", {"color": TEAL, "bold": True})] + line
            for line in detail_lines
        ],
        size=11.5,
        color=INK,
        line_spacing=1.0,
        space_after=3,
    )

    callout1_y = 4.62
    card(slide, left_x, callout1_y, left_w, 0.86, fill=SOFT_GOLD, line="EAD8A8")
    add_text(
        slide,
        left_x + 0.20,
        callout1_y + 0.09,
        left_w - 0.40,
        0.68,
        [
            [
                ("Lisans ve erişim: ", {"bold": True, "color": "8A6417"}),
                (
                    "mirror lisans/erişim koşulları ve orijinal WHOI arşiviyle "
                    "ilişki ayrıca teyit edilmeli.",
                    {"color": INK},
                ),
            ]
        ],
        size=11.5,
        anchor=MSO_ANCHOR.MIDDLE,
        line_spacing=1.0,
    )
    callout2_y = 5.58
    card(slide, left_x, callout2_y, left_w, 0.86, fill=SOFT_CORAL, line="F3C4B5")
    add_text(
        slide,
        left_x + 0.20,
        callout2_y + 0.09,
        left_w - 0.40,
        0.68,
        [
            [
                ("Grup metadata'sı yok: ", {"bold": True, "color": CORAL_DARK}),
                (
                    "cruise/ROI bilgisi bulunmadığından grup bazlı sızıntı "
                    "kontrolü garanti değildir.",
                    {"color": INK},
                ),
            ]
        ],
        size=11.5,
        anchor=MSO_ANCHOR.MIDDLE,
        line_spacing=1.0,
    )
    add_text(
        slide,
        left_x,
        6.54,
        left_w,
        0.24,
        "Çıktılar: data/manifest.csv · data/splits.csv",
        size=10,
        color=MUTED,
    )

    right_x = 6.10
    right_w = SLIDE_W - MARGIN - right_x
    fig_card_y = 1.52
    fig_card_h = 4.92
    card(slide, right_x, fig_card_y, right_w, fig_card_h)
    add_picture_box(
        slide,
        "eda_class_distribution.png",
        right_x + 0.10,
        fig_card_y + 0.10,
        right_w - 0.20,
        fig_card_h - 0.52,
        "WHOI-Plankton: seçilen 12 sınıfın train, validation ve test dağılımı; her sınıf 700/150/150",
        pad=0.10,
        name="EDA sınıf dağılımı",
    )
    add_text(
        slide,
        right_x + 0.20,
        fig_card_y + fig_card_h - 0.38,
        right_w - 0.40,
        0.26,
        "12 sınıfın stratified dağılımı — her sınıf 700 train / 150 validation / 150 test",
        size=10,
        color=MUTED,
        italic=True,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 3)
    add_notes(
        slide,
        "Salih",
        "1:15",
        [
            "Kaynak: WHOI Annotated Plankton Images; küçük Hugging Face mirror. Seçilen 12 etiket, hash tekilleştirme ve seed-42 stratified split.",
            "12.000 benzersiz görüntü; taramada 0 duplicate, 0 bozuk örnek, split'ler arasında kaynak indeks veya SHA-256 çakışması yok.",
            "Train / validation / test = 8.400 / 1.800 / 1.800; her sınıf 700 / 150 / 150. source_split HF kaynağını, split yeni bölümü gösterir.",
            "Sınırlılık: mirror lisans/erişim koşulları ve orijinal WHOI arşivi ilişkisi ayrıca teyit edilmeli; grup/cruise metadata'sı olmadığı için grup bazlı sızıntı kontrolü garanti değil.",
            "Çıktılar: data/manifest.csv, data/splits.csv, results/figures/eda_class_distribution.png. Görseldeki her çubuk aynı 700/150/150 dağılımını gösterir.",
        ],
    )


def slide_04_pipeline(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(slide, "VERİ HATTI · EĞİTİM PROTOKOLÜ", "Veri hattı ve eğitim protokolü")

    steps = [
        ("Gri görüntü", "tek kanal", "5C6F76"),
        ("3 kanal", "RGB kopya", "2F6F7A"),
        ("Letterbox", "224×224 · en-boy korunur", "1C7C7C"),
        ("ImageNet norm.", "+ augmentasyon", "0F4C5C"),
    ]
    chev_w = 3.12
    chev_h = 1.16
    step_x = 2.95
    top = 1.50
    for idx, (title, sub, fill) in enumerate(steps):
        x = MARGIN + idx * step_x
        shape = add_shape(
            slide,
            MSO_SHAPE.CHEVRON,
            x,
            top,
            chev_w,
            chev_h,
            fill=fill,
            line=None,
            name=f"Adım {idx + 1}: {title}",
        )
        tf = shape.text_frame
        tf.clear()
        tf.word_wrap = True
        tf.margin_left = Inches(0.42 if idx else 0.26)
        tf.margin_right = Inches(0.24)
        tf.margin_top = Inches(0.04)
        tf.margin_bottom = Inches(0.04)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 0.95
        r = p.add_run()
        r.text = title
        r.font.name = BODY
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = rgb(WHITE)
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.line_spacing = 0.95
        r2 = p2.add_run()
        r2.text = sub
        r2.font.name = BODY
        r2.font.size = Pt(10)
        r2.font.bold = False
        r2.font.color.rgb = rgb("E2F0EE")

    left_w = 5.86
    card_y = 2.95
    card_h = 3.95
    card(slide, MARGIN, card_y, left_w, card_h)
    add_text(
        slide,
        MARGIN + 0.22,
        card_y + 0.14,
        left_w - 0.44,
        0.32,
        "Eğitim protokolü",
        size=15,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    protocol = [
        (
            "Aynı split ve seed (42)",
            "IA³ ve AdaLoRA için AdamW, cosine + %5 warmup, label smoothing 0.1.",
        ),
        (
            "Augmentasyon",
            "Letterbox sonrası flip, 180° rotasyon, hafif parlaklık/kontrast; validation/test yalnızca letterbox + normalizasyon.",
        ),
        (
            "Denge ve checkpoint",
            "Sınıflar dengeli → sampler yok, epoch örnekleri shuffle=True; checkpoint validation macro-F1 ile seçilir, test yalnızca son değerlendirme.",
        ),
        (
            "AMP overflow",
            "Scheduler/allocator ilerletilmez; IA³'te 1, AdaLoRA'da 2 optimizer adımı atlandı.",
        ),
    ]
    y = card_y + 0.58
    heights = [0.68, 0.98, 1.08, 0.62]
    for (lead, text), h in zip(protocol, heights):
        add_rich(
            slide,
            MARGIN + 0.22,
            y,
            left_w - 0.42,
            h,
            [
                [
                    ("▸ ", {"color": TEAL, "bold": True}),
                    (lead + ": ", {"bold": True, "color": DEEP}),
                    (text, {"color": INK}),
                ]
            ],
            size=11.5,
            line_spacing=1.02,
        )
        y += h

    right_x = 6.72
    right_w = SLIDE_W - MARGIN - right_x
    add_text(
        slide,
        right_x,
        card_y,
        right_w,
        0.30,
        "Eğitim ayarları — aynı split, seed 42",
        size=12,
        color=DEEP,
        bold=True,
    )
    rows = [
        ["Ayar", "IA³", "AdaLoRA"],
        ["Batch size", "32", "16"],
        ["Gradient accumulation", "1", "2"],
        ["Optimizer adımı / epoch", "263", "263"],
        ["Toplam planlanan adım", "5.260", "5.260"],
        ["Early stopping patience", "4", "4"],
    ]
    add_styled_table(
        slide,
        right_x,
        card_y + 0.38,
        [2.78, 1.58, 1.58],
        [0.48, 0.50, 0.50, 0.50, 0.50, 0.50],
        rows,
        header_fill=DEEP,
        header_size=11.5,
        body_size=11.5,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        cell_colors={(1, 2): CORAL_DARK, (2, 2): CORAL_DARK},
        name="Eğitim ayarları tablosu",
    )
    note_y = card_y + 0.38 + sum([0.48, 0.50, 0.50, 0.50, 0.50, 0.50]) + 0.14
    card(slide, right_x, note_y, right_w, 0.88, fill=SOFT_TEAL, line="C7DEDB")
    add_rich(
        slide,
        right_x + 0.18,
        note_y + 0.10,
        right_w - 0.36,
        0.68,
        [
            [
                ("263 adım/epoch × 20 epoch = 5.260 adım. ", {"bold": True, "color": DEEP}),
                (
                    "Gerçek koşuda IA³'te 1, AdaLoRA'da 2 overflow adımı atlandı; "
                    "atlanan adımlar loglarda ayrıca kaydedildi.",
                    {"color": INK},
                ),
            ]
        ],
        size=11,
        line_spacing=1.0,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    add_footer(slide, 4)
    add_notes(
        slide,
        "Salih",
        "1:15",
        [
            "Ön işleme: gri görüntü → 3 kanala çoğaltma → en-boy oranı korunarak letterbox 224×224 → ImageNet ortalama/standart sapmasıyla normalizasyon.",
            "Eğitimde letterbox sonrası yatay/dikey çevirme, 180° döndürme ve hafif parlaklık/kontrast değişimi; validation/test yalnızca letterbox + normalizasyon.",
            "Aynı split ve seed 42; AdamW, cosine decay + %5 warmup, label smoothing 0.1. Sınıflar dengeli olduğu için sampler yok, epoch örnekleri shuffle=True.",
            "Checkpoint validation macro-F1 ile seçilir; test yalnızca son değerlendirmede kullanılır.",
            "IA³: batch 32, grad accum 1; AdaLoRA: batch 16, grad accum 2. İkisinde de 263 optimizer adımı/epoch, planlanan 5.260 adım. AMP overflow'da scheduler/allocator ilerletilmez; IA³'te 1, AdaLoRA'da 2 adım atlandı.",
            "Normalizasyon notu: src/data.py ImageNet ortalama/standart sapması kullanıyor; timm'in EVA-02 varsayılanı CLIP normalizasyonudur. Bu fark raporun sınırlılıklar bölümünde açıkça belirtilir; tamamlanmış koşular yeniden eğitilmedi.",
        ],
    )


def slide_05_architecture(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(slide, "MODEL · EVA-02-BASE (ViT-B/14)", "EVA-02: MIM ön eğitimli güçlü omurga")

    # Input block
    card(
        slide,
        MARGIN,
        1.72,
        2.48,
        1.95,
        fill=SOFT_TEAL,
        line="BBDAD5",
    )
    add_text(
        slide,
        MARGIN + 0.18,
        1.88,
        2.12,
        0.34,
        "Görüntü",
        size=17,
        color=DEEP,
        font=HEAD,
        bold=True,
    )
    add_text(
        slide,
        MARGIN + 0.18,
        2.32,
        2.12,
        1.25,
        "Mikroskop görüntüsü\ngri → 3 kanal\nletterbox 224×224\n14×14 patch → 256 token + cls",
        size=11.5,
        color=INK,
        line_spacing=1.10,
    )

    # Arrow 1
    add_shape(
        slide,
        MSO_SHAPE.RIGHT_ARROW,
        3.28,
        2.42,
        0.62,
        0.54,
        fill=TEAL,
        line=None,
    )

    # Backbone block
    middle_x = 4.04
    middle_w = 5.28
    card(
        slide,
        middle_x,
        1.48,
        middle_w,
        2.42,
        fill=DEEP,
        line=DEEP,
    )
    add_text(
        slide,
        middle_x + 0.28,
        1.64,
        middle_w - 0.56,
        0.24,
        "OMURGA · DONDURULMUŞ",
        size=10,
        color=MINT,
        bold=True,
    )
    add_text(
        slide,
        middle_x + 0.28,
        1.88,
        middle_w - 0.56,
        0.50,
        "EVA-02-Base",
        size=26,
        color=WHITE,
        font=HEAD,
        bold=True,
    )
    add_text(
        slide,
        middle_x + 0.28,
        2.42,
        middle_w - 0.56,
        0.30,
        "ViT-B/14 · 12 blok · 768 boyut · 12 head (64)",
        size=13.5,
        color="D9EDEA",
    )
    add_text(
        slide,
        middle_x + 0.28,
        2.74,
        middle_w - 0.56,
        0.30,
        "SwiGLU 768→2048→768 · MLP içi LayerNorm(2048)",
        size=11.5,
        color="D9EDEA",
    )
    add_text(
        slide,
        middle_x + 0.28,
        3.02,
        middle_w - 0.56,
        0.30,
        "RoPE + öğrenilebilir mutlak konum · fc_norm + ortalama havuzlama",
        size=11,
        color="D9EDEA",
    )
    add_text(
        slide,
        middle_x + 0.28,
        3.40,
        middle_w - 0.56,
        0.26,
        "eva02_base_patch14_224.mim_in22k",
        size=11,
        color=MINT,
        font="Consolas",
    )

    # Arrow 2
    add_shape(
        slide,
        MSO_SHAPE.RIGHT_ARROW,
        9.48,
        2.42,
        0.62,
        0.54,
        fill=CORAL,
        line=None,
    )

    # Head block
    head_x = 10.26
    head_w = SLIDE_W - MARGIN - head_x
    card(
        slide,
        head_x,
        1.72,
        head_w,
        1.95,
        fill=SOFT_CORAL,
        line="F0BFAF",
    )
    add_text(
        slide,
        head_x + 0.18,
        1.88,
        head_w - 0.36,
        0.34,
        "12 sınıflı head",
        size=16.5,
        color=CORAL_DARK,
        font=HEAD,
        bold=True,
        line_spacing=0.95,
    )
    add_text(
        slide,
        head_x + 0.18,
        2.32,
        head_w - 0.36,
        1.25,
        "768 → 12 çıkış\n9.228 parametre\nEğitimde açık\nGövde dondurulmuş",
        size=11.5,
        color=INK,
        line_spacing=1.10,
    )

    # Pretraining and architecture detail cards
    cards_y = 3.98
    cards_h = 1.85
    left_w = 5.90
    right_x = MARGIN + left_w + 0.18
    right_w = SLIDE_W - MARGIN - right_x

    card(slide, MARGIN, cards_y, left_w, cards_h)
    add_text(
        slide,
        MARGIN + 0.20,
        cards_y + 0.12,
        left_w - 0.40,
        0.28,
        "Ön eğitim · MIM (ImageNet-22K)",
        size=13.5,
        color=DEEP,
        bold=True,
    )
    pretraining_lines = [
        "Öz-denetimli masked image modeling; etiket kullanılmaz.",
        "EVA-CLIP öğretmeni hedef görsel özellikleri üretir.",
        "Maskelenen bölgelerin dil hizalı özellikleri yeniden kurulur.",
        "Kayıp: negatif kosinüs benzerliği (öğrenci ↔ öğretmen).",
    ]
    add_rich(
        slide,
        MARGIN + 0.20,
        cards_y + 0.46,
        left_w - 0.38,
        cards_h - 0.56,
        [[("• ", {"color": TEAL, "bold": True}), (line, {"color": INK})] for line in pretraining_lines],
        size=11,
        line_spacing=1.0,
        space_after=4,
    )

    card(slide, right_x, cards_y, right_w, cards_h)
    add_text(
        slide,
        right_x + 0.20,
        cards_y + 0.12,
        right_w - 0.40,
        0.28,
        "Mimari özet ve timm model kartı",
        size=13.5,
        color=DEEP,
        bold=True,
    )
    architecture_lines = [
        "ViT-B/14 · 224×224 · 14×14 patch · 12 blok · 768 boyut",
        "12 dikkat başlığı (64) · SwiGLU 768→2048→768 · MLP içi LN",
        "RoPE + öğrenilebilir mutlak konum gömme · ortalama havuzlama",
        "85,8M parametre · 23,2 GMACs (224×224 giriş)",
    ]
    add_rich(
        slide,
        right_x + 0.20,
        cards_y + 0.46,
        right_w - 0.38,
        cards_h - 0.56,
        [[("• ", {"color": CORAL, "bold": True}), (line, {"color": INK})] for line in architecture_lines],
        size=11,
        line_spacing=1.0,
        space_after=4,
    )

    callout_y = 5.98
    card(slide, MARGIN, callout_y, CONTENT_W, 0.80, fill=SOFT_CORAL, line="F3C4B5")
    add_rich(
        slide,
        MARGIN + 0.22,
        callout_y + 0.10,
        CONTENT_W - 0.44,
        0.60,
        [
            [
                ("Dondurulmuş gövde + eğitilebilir 12 sınıflı head: ", {"bold": True, "color": CORAL_DARK}),
                (
                    "PEFT fabrikası src/models.py. G1 smoke testi altyapı doğrulamasıdır; "
                    "gerçek sınıflandırma performansı göstergesi değildir.",
                    {"color": INK},
                ),
            ]
        ],
        size=11.5,
        anchor=MSO_ANCHOR.MIDDLE,
        line_spacing=1.0,
    )
    add_footer(slide, 5)
    add_notes(
        slide,
        "Cankat",
        "1:00",
        [
            "EVA-02 Base, timm 224 px varyantı: eva02_base_patch14_224.mim_in22k. ViT-B/14: 224×224 giriş, 14×14 patch (16×16 = 256 patch token + 1 sınıf token), 768 gizli boyut, 12 blok, 12 dikkat başlığı (başlık boyutu 64).",
            "Her blokta ayrı q/k/v/proj projeksiyonları ve SwiGLU MLP: fc1_g kapı, fc1_x değer, 768→2048→768; MLP içinde 2048 boyutlu ek LayerNorm. RoPE + öğrenilebilir mutlak konum gömme; son temsil fc_norm LayerNorm + ortalama havuzlama.",
            "Ön eğitim: ImageNet-22K üzerinde öz-denetimli masked image modeling (MIM), EVA-CLIP öğretmeni; maskelenen bölgelerin dil hizalı görsel özellikleri negatif kosinüs benzerliği kaybıyla yeniden kurulur; etiket kullanılmaz.",
            "Timm model kartı: 85,8M parametre, 224×224 girişte 23,2 GMACs. Projede gövde dondurulur; yeni 12 sınıflı head (768×12 + 12 = 9.228 parametre) ve PEFT adaptörleri eğitilir; fabrika src/models.py.",
            "Gerçek koşularda IA³ için toplam 85.857.048 parametre (eğitilebilir 89.100), AdaLoRA adapter'leriyle toplam 87.879.516 parametre ölçüldü.",
            "G1 smoke test doğrulaması altyapı testidir; gerçek sınıflandırma performansı değildir.",
        ],
    )


def slide_06_ia3(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(slide, "PARAMETRE-VERİMLİ UYARLAMA · IA³", "IA³: %0,10 bütçeyle 0,9257")

    gap = 0.18
    card_w = (CONTENT_W - 3 * gap) / 4
    cards = [
        (
            "89.100",
            "eğitilebilir parametre",
            "85.857.048 toplamın %0,1038'i",
            TEAL,
        ),
        (
            "0,9257",
            "test macro-F1",
            "17/20 epoch · early stopping",
            TEAL,
        ),
        (
            "2.982 s",
            "eğitim süresi",
            "49 dk 42 s",
            DEEP,
        ),
        (
            "5,365 GiB",
            "peak VRAM",
            "T4 · aynı seed (42)",
            DEEP,
        ),
    ]
    for idx, (value, label, sub, accent) in enumerate(cards):
        stat_card(
            slide,
            MARGIN + idx * (card_w + gap),
            1.50,
            card_w,
            1.28,
            value,
            label,
            sub,
            accent=accent,
            value_size=32,
            sub_size=10,
            value_top=0.10,
        )

    fig_y = 2.95
    fig_h = 3.96
    fig_w = 7.70
    card(slide, MARGIN, fig_y, fig_w, fig_h)
    add_picture_box(
        slide,
        "curves_ia3.png",
        MARGIN + 0.12,
        fig_y + 0.12,
        fig_w - 0.24,
        fig_h - 0.52,
        "IA³ eğitim ve validation loss ile validation macro-F1 eğrileri; validation zirvesi epoch 13 civarında 0,9288",
        pad=0.06,
        name="IA³ eğitim eğrileri",
    )
    add_text(
        slide,
        MARGIN + 0.20,
        fig_y + fig_h - 0.36,
        fig_w - 0.40,
        0.24,
        "IA³ eğitim/validation eğrileri — validation macro-F1 epoch 13'te 0,9288, sonraki 4 epoch plato",
        size=10,
        color=MUTED,
        italic=True,
        align=PP_ALIGN.CENTER,
    )

    right_x = MARGIN + fig_w + 0.20
    right_w = SLIDE_W - MARGIN - right_x
    card(slide, right_x, fig_y, right_w, fig_h)
    add_text(
        slide,
        right_x + 0.22,
        fig_y + 0.15,
        right_w - 0.44,
        0.32,
        "IA³ nasıl çalışır?",
        size=15.5,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    rows = [
        (
            "Hedef modüller",
            "7 modül/blok × 12 = 84: attn.q/k/v/proj, mlp.fc1_g/fc1_x/fc2.",
        ),
        (
            "IA³ ölçekleme",
            "FF ölçekleri girişe (1×768, 1×768, 1×2048), dikkat ölçekleri çıkışa (768×1). 79.872 adaptör + 9.228 head = 89.100.",
        ),
        (
            "Validation zirvesi",
            "Epoch 13'te 0,9288; sonraki 4 epoch plato → epoch 17/20 early stop (patience 4).",
        ),
        (
            "Test sonucu",
            "Test macro-F1 0,9257; %0,1038 eğitilebilir parametre bütçesiyle.",
        ),
    ]
    y = fig_y + 0.58
    heights = [0.78, 0.96, 0.74, 0.66]
    for (lead, text), h in zip(rows, heights):
        add_rich(
            slide,
            right_x + 0.22,
            y,
            right_w - 0.44,
            h,
            [
                [(lead, {"bold": True, "color": TEAL})],
                [(text, {"color": INK})],
            ],
            size=11.5,
            line_spacing=1.02,
            space_after=1,
        )
        y += h
    add_footer(slide, 6)
    add_notes(
        slide,
        "Cankat",
        "1:00",
        [
            "IA³: backbone ağırlıkları dondurulur; öğrenilebilir ölçek vektörleri ara aktivasyonlara uygulanır.",
            "Hedef modüller her blokta 7 lineer katman: attn.q_proj, attn.k_proj, attn.v_proj, attn.proj, mlp.fc1_g, mlp.fc1_x, mlp.fc2; 12 blokta 84 katman. modules_to_save=['head'] ve task_type=None kullanılır.",
            "IA³ feedforward_modules=['mlp.fc1_g','mlp.fc1_x','mlp.fc2']: FF ölçekleri girişe (1×768, 1×768, 1×2048), dikkat projeksiyonları çıkışa (768×1) uygulanır. Blok başına 6.656; 79.872 adaptör + 9.228 head = 89.100 eğitilebilir parametre.",
            "Gerçek koşuda 89.100 / 85.857.048 eğitilebilir parametre; oran %0,1038. Eğitim 2.982 s (49 dk 42 s), peak VRAM 5,365 GiB.",
            "Validation macro-F1 epoch 13'te 0,9288 ile zirve yaptı; sonraki dört epoch'ta iyileşme olmadığı için epoch 17/20'de early stopping (patience 4).",
            "Test macro-F1 0,9257. Eğrilerde train loss düşerken validation'ın plato yapması erken durma kararının gerekçesi; test yalnızca en iyi checkpoint ile değerlendirildi.",
        ],
    )


def slide_07_adalora(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(
        slide,
        "PARAMETRE-VERİMLİ UYARLAMA · ADALoRA",
        "AdaLoRA: rank bütçesini eğitimde dağıtır",
    )

    gap = 0.18
    card_w = (CONTENT_W - 3 * gap) / 4
    cards = [
        (
            "2.111.484",
            "eğitilebilir parametre",
            "87.879.516 toplamın %2,4027'si",
            CORAL,
        ),
        (
            "0,9457",
            "test macro-F1",
            "20/20 epoch tamamlandı",
            CORAL,
        ),
        (
            "5.304 s",
            "eğitim süresi",
            "88 dk 24 s",
            DEEP,
        ),
        (
            "3,108 GiB",
            "peak VRAM",
            "T4 · aynı seed (42)",
            DEEP,
        ),
    ]
    for idx, (value, label, sub, accent) in enumerate(cards):
        stat_card(
            slide,
            MARGIN + idx * (card_w + gap),
            1.50,
            card_w,
            1.28,
            value,
            label,
            sub,
            accent=accent,
            value_size=32,
            sub_size=10,
            value_top=0.10,
        )

    fig_y = 2.95
    fig_h = 3.96
    fig_w = 7.70
    card(slide, MARGIN, fig_y, fig_w, fig_h)
    add_picture_box(
        slide,
        "adalora_rank_budget.png",
        MARGIN + 0.12,
        fig_y + 0.12,
        fig_w - 0.24,
        fig_h - 0.52,
        "AdaLoRA rank bütçesi eğitim boyunca: başlangıç 1008 rank, epoch 17'de 672 hedef rank; ara düşüşler mask güncelleme durumları",
        pad=0.06,
        name="AdaLoRA rank bütçesi",
    )
    add_text(
        slide,
        MARGIN + 0.20,
        fig_y + fig_h - 0.36,
        fig_w - 0.40,
        0.24,
        "AdaLoRA rank bütçesi: 1008 → 672 (epoch 17) — mavi alan min–max, yeşil kesikli hedef",
        size=10,
        color=MUTED,
        italic=True,
        align=PP_ALIGN.CENTER,
    )

    right_x = MARGIN + fig_w + 0.20
    right_w = SLIDE_W - MARGIN - right_x
    card(slide, right_x, fig_y, right_w, fig_h)
    add_text(
        slide,
        right_x + 0.22,
        fig_y + 0.15,
        right_w - 0.44,
        0.32,
        "Rank bütçesi nasıl dağıtılır?",
        size=15.5,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    rows = [
        (
            "Hedef modüller",
            "Aynı 84 katman; init_r=12 → target_r=8, toplam etkin rank 1008 → 672.",
        ),
        (
            "Dinamik bütçe",
            "Rank bütçesi tinit=526 ile total_step−tfinal=4.208 arasında önem skorlarına göre dağıtılır; her adımda güncellenir.",
        ),
        (
            "Neden daha yüksek?",
            "23,7× parametre (2.111.484), düşük-rank A/B + E güncellemesi, 84 katmanda rank dağıtımı, 20/20 epoch.",
        ),
        (
            "Sonuç ve sınır",
            "Val 0,9493 (epoch 16) · test 0,9457. Bütçeler eşit değil: IA³ 17/20, 4.470 adım.",
        ),
    ]
    y = fig_y + 0.58
    heights = [0.74, 0.96, 0.92, 0.72]
    for (lead, text), h in zip(rows, heights):
        add_rich(
            slide,
            right_x + 0.22,
            y,
            right_w - 0.44,
            h,
            [
                [(lead, {"bold": True, "color": CORAL_DARK})],
                [(text, {"color": INK})],
            ],
            size=11.5,
            line_spacing=1.02,
            space_after=1,
        )
        y += h
    add_footer(slide, 7)
    add_notes(
        slide,
        "Cankat",
        "1:00",
        [
            "AdaLoRA: LoRA'nın düşük-rank güncellemesi eğitimde dinamik rank bütçesiyle dağıtılır. Aynı 84 hedef katman: attn.q/k/v/proj ve mlp.fc1_g/fc1_x/fc2. init_r=12 → target_r=8; lora_alpha=16, lora_dropout=0.05, deltaT=10.",
            "total_step=5.260 için tinit=526 (warmup) ve tfinal=1.052 (son ince ayar); rank bütçesi tinit ile total_step−tfinal=4.208 arasında önem skorlarına göre dağıtılır. Her başarılı optimizer adımı sonrası global-step ve rank bütçesi güncellenir. Epoch 4 ve 11'deki geçici düşüşler mask güncelleme ara durumlarıdır; etkin rank toplamı epoch 17'de 672'ye oturur (başlangıç 1008).",
            "Gerçek koşuda 2.111.484 / 87.879.516 eğitilebilir parametre; oran %2,4027. Eğitim 5.304 s (88 dk 24 s), peak VRAM 3,108 GiB.",
            "20/20 epoch tamamlandı (5.258 optimizer adımı); en iyi validation macro-F1 epoch 16'da 0,9493, test macro-F1 0,9457. Logdaki early_stopped=true bayrağı patience eşiğinin son epoch'ta dolmasından kaynaklanır, erken durma değildir.",
            "Neden AdaLoRA daha yüksek? (1) 2.111.484 eğitilebilir parametre IA³'ün 89.100 parametresinin yaklaşık 23,7 katı; (2) IA³ kanal bazlı çarpımsal ölçekleme yaparken AdaLoRA düşük-rank A/B matrisleri ve E ölçekleme vektörüyle daha ifade gücü yüksek bir ağırlık güncellemesi öğrenir; (3) önem tabanlı rank dağıtıcısı 84 katman arasında bütçeyi göreve duyarlı yeniden paylaştırır; (4) AdaLoRA 20/20 epoch ve 5.258 adım tamamlarken IA³ 17/20 epoch ve 4.470 adımda erken durmuştur. Ancak parametre, epoch/adım ve öğrenme oranı (IA³ 1e-3, AdaLoRA 5e-4) bütçeleri eşit değildir; fark nedensel olarak tek başına yönteme atfedilemez.",
        ],
    )


def slide_08_comparison(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(
        slide,
        "SONUÇLAR",
        "Aynı test kümesi: +2,01 pp, ama 23,7× parametre",
    )

    left_w = 7.55
    right_x = MARGIN + left_w + 0.18
    right_w = SLIDE_W - MARGIN - right_x

    caption = "Aynı 1.800 test görüntüsü · en iyi validation checkpoint'i"
    add_text(slide, MARGIN, 1.48, left_w, 0.28, caption, size=11.5, color=DEEP, bold=True)

    rows = [
        ["Yöntem", "Epoch", "Eğitilebilir param.", "Test macro-F1", "Balanced acc.", "Kappa"],
        ["IA³", "17/20 (early stop)", "89.100", "0,9257", "0,9267", "0,9200"],
        ["AdaLoRA", "20/20", "2.111.484", "0,9457", "0,9461", "0,9412"],
    ]
    add_styled_table(
        slide,
        MARGIN,
        1.82,
        [0.98, 1.62, 1.50, 1.30, 1.18, 0.97],
        [0.50, 0.56, 0.56],
        rows,
        header_fill=DEEP,
        header_size=10.5,
        body_size=10.5,
        aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.CENTER,
            PP_ALIGN.RIGHT,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
            PP_ALIGN.CENTER,
        ],
        bold_rows={2},
        cell_colors={(2, 3): CORAL_DARK, (2, 4): CORAL_DARK, (2, 5): CORAL_DARK},
        name="Test sonuçları karşılaştırma tablosu",
    )

    chips_y = 3.62
    chips_h = 1.46
    chip_gap = 0.15
    chip_w = (left_w - 2 * chip_gap) / 3
    chips = [
        ("+0,0201", "macro-F1 farkı", "2,01 yüzde puanı", CORAL_DARK),
        ("23,7×", "daha fazla parametre", "2.111.484 / 89.100", CORAL_DARK),
        ("1,78×", "daha uzun eğitim", "5.304 s / 2.982 s", DEEP),
    ]
    for idx, (value, label, sub, accent) in enumerate(chips):
        stat_card(
            slide,
            MARGIN + idx * (chip_w + chip_gap),
            chips_y,
            chip_w,
            chips_h,
            value,
            label,
            sub,
            accent=accent,
            value_size=32,
            label_size=11,
            sub_size=10,
            value_top=0.12,
        )

    callout_y = 5.28
    card(
        slide,
        MARGIN,
        callout_y,
        left_w,
        0.95,
        fill=SOFT_CORAL,
        line="F3C4B5",
    )
    add_rich(
        slide,
        MARGIN + 0.18,
        callout_y + 0.09,
        left_w - 0.36,
        0.77,
        [
            [
                ("Eşit bütçe değil: ", {"bold": True, "color": CORAL_DARK}),
                (
                    "IA³ 17/20'de early stopping; AdaLoRA 20/20 tamamlandı. "
                    "Sonuçlar bu sınırlılık ve farklı parametre bütçesiyle okunmalı.",
                    {"color": INK},
                ),
            ]
        ],
        size=11.5,
        anchor=MSO_ANCHOR.MIDDLE,
        line_spacing=1.02,
    )
    add_text(
        slide,
        MARGIN,
        6.39,
        left_w,
        0.42,
        "Kaynaklar: results/tables/final_results.md · results/metrics/statistical_tests.json · results/figures/comparison_metrics.png",
        size=10,
        color=MUTED,
    )

    fig_card_y = 1.48
    fig_card_h = 2.96
    card(slide, right_x, fig_card_y, right_w, fig_card_h)
    add_picture_box(
        slide,
        "comparison_metrics.png",
        right_x + 0.10,
        fig_card_y + 0.08,
        right_w - 0.20,
        fig_card_h - 0.46,
        "IA³ ve AdaLoRA için accuracy, macro-F1 ve balanced accuracy karşılaştırmalı bar grafiği",
        pad=0.05,
        name="Test metrikleri karşılaştırması",
    )
    add_text(
        slide,
        right_x + 0.15,
        fig_card_y + fig_card_h - 0.34,
        right_w - 0.30,
        0.24,
        "Test kümesi metrikleri (1.800 görüntü)",
        size=10,
        color=MUTED,
        italic=True,
        align=PP_ALIGN.CENTER,
    )

    stat_y = 4.66
    stat_h = 2.13
    card(slide, right_x, stat_y, right_w, stat_h)
    add_text(
        slide,
        right_x + 0.22,
        stat_y + 0.15,
        right_w - 0.44,
        0.28,
        "İstatistiksel kanıt",
        size=14,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    stat_lines = [
        [("Bootstrap %95 GA: ", {"bold": True, "color": DEEP}), ("[0,0098, 0,0297]", {"bold": True})],
        [("McNemar: ", {"bold": True, "color": DEEP}), ("15,013 · p = 0,000107", {"bold": True})],
        [("1.000 bootstrap · seed 42 · aynı 1.800 test görüntüsü", {"color": MUTED})],
    ]
    add_rich(
        slide,
        right_x + 0.22,
        stat_y + 0.54,
        right_w - 0.44,
        stat_h - 0.64,
        stat_lines,
        size=12,
        color=INK,
        line_spacing=1.0,
        space_after=8,
    )
    add_footer(slide, 8)
    add_notes(
        slide,
        "Buse",
        "1:15",
        [
            "Aynı 1.800 test görüntüsü, her yöntem için validation macro-F1'ine göre seçilmiş en iyi checkpoint ile değerlendirildi.",
            "IA³: 17/20 (early stop), 89.100 eğitilebilir parametre, test macro-F1 0,9257, balanced accuracy 0,9267, kappa 0,9200.",
            "AdaLoRA: 20/20, 2.111.484 eğitilebilir parametre, test macro-F1 0,9457, balanced accuracy 0,9461, kappa 0,9412.",
            "Fark: AdaLoRA − IA³ macro-F1 = +0,0201 (2,01 yüzde puanı); eşleştirilmiş bootstrap %95 GA [0,0098, 0,0297] (1.000 bootstrap, seed 42); McNemar istatistiği 15,013, p = 0,000107.",
            "AdaLoRA yaklaşık 23,7 kat daha fazla eğitilebilir parametre (2.111.484 / 89.100) ve 1,78 kat daha uzun eğitim süresi (5.304 s / 2.982 s) kullanıyor.",
            "Eşit bütçe değil: IA³ 17/20'de durdu, AdaLoRA 20/20; bu nedenle yorum bu sınırlılıkla birlikte yapılır.",
            "Kaynaklar: results/tables/final_results.md, results/metrics/statistical_tests.json, results/figures/comparison_metrics.png.",
        ],
    )


def slide_09_gradcam(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(
        slide,
        "AÇIKLANABİLİRLİK · HATA ANALİZİ",
        "Grad-CAM: nereye bakıyor, nerede yanılıyor?",
    )

    fig_x = MARGIN
    fig_y = 1.50
    fig_w = 6.32
    fig_h = 5.36
    card(slide, fig_x, fig_y, fig_w, fig_h)
    add_picture_box(
        slide,
        "gradcam_ia3.png",
        fig_x + 0.10,
        fig_y + 0.10,
        fig_w - 0.20,
        fig_h - 0.48,
        "IA³ Grad-CAM örnekleri: doğru ve yanlış sınıflandırılmış test görüntülerinde hedef katman blocks[-1].norm1",
        pad=0.04,
        name="IA³ Grad-CAM örnekleri",
    )
    add_text(
        slide,
        fig_x + 0.16,
        fig_y + fig_h - 0.36,
        fig_w - 0.32,
        0.26,
        "IA³ Grad-CAM — doğru ve yanlış test örnekleri · hedef katman blocks[-1].norm1",
        size=10,
        color=MUTED,
        italic=True,
        align=PP_ALIGN.CENTER,
    )

    right_x = fig_x + fig_w + 0.20
    right_w = SLIDE_W - MARGIN - right_x

    # Card 1: target layer
    card1_y = 1.50
    card1_h = 0.98
    card(slide, right_x, card1_y, right_w, card1_h)
    add_rich(
        slide,
        right_x + 0.20,
        card1_y + 0.12,
        right_w - 0.40,
        card1_h - 0.22,
        [
            [
                ("Hedef katman: ", {"bold": True, "color": DEEP}),
                ("blocks[-1].norm1", {"bold": True, "font": "Consolas", "color": CORAL_DARK}),
            ],
            [
                ("Son ViT bloğunun norm1 çıktısı; CAM hedefi gerçek/tahmin sınıfını gösterir.", {"color": INK}),
            ],
        ],
        size=11.5,
        line_spacing=1.02,
        space_after=2,
    )

    # Card 2: weakest class with mini bars
    card2_y = 2.64
    card2_h = 1.58
    card(slide, right_x, card2_y, right_w, card2_h)
    add_text(
        slide,
        right_x + 0.20,
        card2_y + 0.12,
        right_w - 0.40,
        0.26,
        "En zayıf sınıf: Leptocylindrus",
        size=13.5,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    bar_x = right_x + 0.82
    bar_max_w = right_w - 0.82 - 1.10 - 0.20
    bar_rows = [
        ("IA³", 0.8100, "0,8100", TEAL, card2_y + 0.56),
        ("AdaLoRA", 0.8702, "0,8702", CORAL, card2_y + 0.98),
    ]
    for label, score, text, color, y in bar_rows:
        add_text(
            slide,
            right_x + 0.20,
            y - 0.03,
            0.58,
            0.22,
            label,
            size=10.5,
            color=INK,
            bold=True,
        )
        add_shape(
            slide,
            MSO_SHAPE.ROUNDED_RECTANGLE,
            bar_x,
            y + 0.03,
            bar_max_w,
            0.17,
            fill="E3EEEE",
            line=None,
            radius=0.5,
        )
        add_shape(
            slide,
            MSO_SHAPE.ROUNDED_RECTANGLE,
            bar_x,
            y + 0.03,
            max(bar_max_w * score, 0.12),
            0.17,
            fill=color,
            line=None,
            radius=0.5,
        )
        add_text(
            slide,
            bar_x + bar_max_w + 0.10,
            y - 0.03,
            0.80,
            0.22,
            text,
            size=10.5,
            color=color if color != CORAL else CORAL_DARK,
            bold=True,
            align=PP_ALIGN.RIGHT,
        )

    # Card 3: confusions
    card3_y = 4.38
    card3_h = 1.42
    card(slide, right_x, card3_y, right_w, card3_h)
    add_text(
        slide,
        right_x + 0.20,
        card3_y + 0.11,
        right_w - 0.40,
        0.26,
        "En sık karışmalar (IA³ / AdaLoRA)",
        size=13.5,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    confusion_lines = [
        [("dino30 → Thalassiosira: ", {"bold": True}), ("16 / 15", {"bold": True, "color": CORAL_DARK})],
        [("Leptocylindrus → Rhizosolenia: ", {"bold": True}), ("14 / 8", {"bold": True, "color": CORAL_DARK})],
        [("Leptocylindrus ↔ Cerataulina / Guinardia_delicatula", {"color": MUTED})],
    ]
    add_rich(
        slide,
        right_x + 0.20,
        card3_y + 0.45,
        right_w - 0.40,
        card3_h - 0.52,
        confusion_lines,
        size=11,
        color=INK,
        line_spacing=1.0,
        space_after=3,
    )

    # Caveat card
    caveat_y = 5.96
    card(
        slide,
        right_x,
        caveat_y,
        right_w,
        0.90,
        fill=SOFT_CORAL,
        line="F3C4B5",
    )
    add_rich(
        slide,
        right_x + 0.20,
        caveat_y + 0.10,
        right_w - 0.40,
        0.70,
        [
            [
                ("CAM ipucu verir, nedensellik değil: ", {"bold": True, "color": CORAL_DARK}),
                (
                    "Modelin baktığı bölgeye dair ipucu verir; biyolojik gerekçeyi tek başına kanıtlamaz.",
                    {"color": INK},
                ),
            ]
        ],
        size=11,
        anchor=MSO_ANCHOR.MIDDLE,
        line_spacing=1.0,
    )
    add_footer(slide, 9)
    add_notes(
        slide,
        "Buse",
        "1:15",
        [
            "Grad-CAM görselleştirmesi son ViT bloğunun blocks[-1].norm1 çıktısı üzerinden yapıldı; results/figures/gradcam_ia3.png ve results/figures/gradcam_adalora.png mevcut, slaytta IA³ örneği büyük gösteriliyor.",
            "En zayıf sınıf her iki modelde de Leptocylindrus: IA³ F1 0,8100; AdaLoRA F1 0,8702.",
            "En sık karışmalar: dino30 ↔ Thalassiosira ve Leptocylindrus ↔ Rhizosolenia / Cerataulina / Guinardia_delicatula. IA³'te dino30 → Thalassiosira 16, Leptocylindrus → Rhizosolenia 14; AdaLoRA'da aynı çiftler 15 ve 8.",
            "CAM modelin baktığı bölgeye dair ipucu verir; nedensellik kanıtı değildir. Tam sınıf tabloları results/tables/classification_report_*.csv ve error_analysis_*.csv; hata galerileri results/figures/error_gallery_ia3.png ve error_gallery_adalora.png.",
            "AdaLoRA rank bütçesi 1008 → 672 (epoch 17); ilgili figür results/figures/adalora_rank_budget.png, slayt 7'de gösteriliyor.",
        ],
    )


def slide_10_closing(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, NAVY)
    draw_lens_motif(
        slide,
        12.15,
        1.20,
        2.75,
        ring_colors=("16394A", "1C4658", "255565", "3D7A85"),
        plus_color="3D7A85",
        dot_color=CORAL,
    )

    add_text(
        slide,
        MARGIN,
        0.42,
        8.0,
        0.24,
        "KAPANIŞ",
        size=11,
        color=MINT,
        bold=True,
    )
    add_text(
        slide,
        MARGIN,
        0.68,
        11.4,
        0.70,
        "Sonuç: küçük bütçe, güçlü alternatif",
        size=36,
        color=WHITE,
        font=HEAD,
        bold=True,
    )

    gap = 0.18
    card_w = (CONTENT_W - 2 * gap) / 3
    stats = [
        (
            "0,9257",
            "IA³ test macro-F1",
            "89.100 param · %0,1038 · 17/20",
            MINT,
        ),
        (
            "0,9457",
            "AdaLoRA test macro-F1",
            "2.111.484 param · %2,4027 · 20/20",
            "F08A6E",
        ),
        (
            "23,7×",
            "daha fazla parametre",
            "1,78× daha uzun eğitim",
            GOLD,
        ),
    ]
    stat_y = 1.70
    stat_h = 1.48
    for idx, (value, label, sub, accent) in enumerate(stats):
        x = MARGIN + idx * (card_w + gap)
        card(slide, x, stat_y, card_w, stat_h, fill=DARK_CARD, line=DARK_BORDER)
        add_text(
            slide,
            x + 0.22,
            stat_y + 0.12,
            card_w - 0.44,
            0.58,
            value,
            size=34,
            color=accent,
            bold=True,
            line_spacing=0.95,
        )
        add_text(
            slide,
            x + 0.22,
            stat_y + 0.75,
            card_w - 0.44,
            0.24,
            label,
            size=11.5,
            color=WHITE,
            bold=True,
        )
        add_text(
            slide,
            x + 0.22,
            stat_y + 1.02,
            card_w - 0.44,
            0.32,
            sub,
            size=10.5,
            color="9CB8C2",
        )

    col_y = 3.58
    col_h = 2.10
    col_gap = 0.20
    col_w = (CONTENT_W - col_gap) / 2
    lists = [
        (
            "Sınırlılıklar",
            [
                "Küçük HF mirror · lisans belirsizliği · grup metadata'sı yok",
                "Tek seed · 12 sınıf · dış doğrulama yok",
                "IA³ 17/20 early stop · eşit olmayan parametre/epoch/adım ve LR",
                "ImageNet vs CLIP normalizasyon farkı · Grad-CAM nedensellik değil",
            ],
        ),
        (
            "Gelecek iş",
            [
                "IA³'yü 20 epoch'a tamamla; eşit epoch bütçesi",
                "AdaLoRA parametre bütçesini IA³'e yaklaştır",
                "Çoklu seed · tam koleksiyon · grup-bazlı split",
                "Bağımsız veri + CLIP normalizasyonu karşılaştırması",
            ],
        ),
    ]
    for idx, (title, lines) in enumerate(lists):
        x = MARGIN + idx * (col_w + col_gap)
        card(slide, x, col_y, col_w, col_h, fill=DARK_CARD, line=DARK_BORDER)
        add_text(
            slide,
            x + 0.22,
            col_y + 0.13,
            col_w - 0.44,
            0.30,
            title,
            size=15.5,
            color=MINT if idx == 0 else GOLD,
            font=HEAD,
            bold=True,
        )
        add_rich(
            slide,
            x + 0.22,
            col_y + 0.52,
            col_w - 0.44,
            col_h - 0.60,
            [
                [("• ", {"color": MINT if idx == 0 else GOLD, "bold": True}), (line, {"color": "D8E5E8"})]
                for line in lines
            ],
            size=12.5,
            line_spacing=1.0,
            space_after=7,
        )

    add_text(
        slide,
        MARGIN,
        6.06,
        8.0,
        0.52,
        "Teşekkürler · Sorular",
        size=25,
        color=WHITE,
        font=HEAD,
        bold=True,
    )
    add_footer(slide, 10, dark=True)
    add_notes(
        slide,
        "Yusuf",
        "0:30",
        [
            "AdaLoRA test macro-F1'de 2,01 pp önde (0,9457 vs 0,9257); ancak 23,7 kat daha fazla eğitilebilir parametre ve 1,78 kat daha uzun eğitim süresi kullanıyor. Farkın nedenleri: daha büyük parametre bütçesi, düşük-rank güncelleme, 84 katmanda dinamik rank dağıtımı ve 20/20 epoch tamamlama; bütçeler eşit olmadığı için nedensel yorum yapılmamalı.",
            "IA³, yalnızca %0,1038 eğitilebilir parametreyle 0,9257 macro-F1'e ulaşan güçlü bir parametre-verimliliği alternatifi.",
            "Sınırlılıklar: küçük mirror, lisans belirsizliği, grup metadata'sı eksikliği, tek seed, IA³'ün 17/20'de erken durması, eşit olmayan parametre/epoch/adım bütçesi ve öğrenme oranları, ImageNet vs CLIP normalizasyon farkı (timm varsayılanı CLIP), dış doğrulamanın olmaması.",
            "Gelecek iş: IA³'yü 20 epoch'a tamamlamak, AdaLoRA bütçesini IA³'e yaklaştırmak, çoklu seed, tam koleksiyon ve grup-bazlı split, bağımsız veri kaynağında dış doğrulama, CLIP normalizasyonuyla karşılaştırma.",
            "Prova notu: süre toplamı 9:30 anlatım + 0:30 pay = 10:00; her ekip üyesi kendi kod/teori alanını sunar.",
        ],
    )


# ---------------------------------------------------------------------------
# Build, verification and optional export
# ---------------------------------------------------------------------------


def build_deck(output: Path) -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    builders = [
        slide_01_cover,
        slide_02_motivation,
        slide_03_data,
        slide_04_pipeline,
        slide_05_architecture,
        slide_06_ia3,
        slide_07_adalora,
        slide_08_comparison,
        slide_09_gradcam,
        slide_10_closing,
    ]
    for builder in builders:
        builder(prs)
    props = prs.core_properties
    props.title = "Bulut Altı Biyo-İndikatör Analizi — Proje Sunumu"
    props.subject = "EVA-02 üzerinde IA³ ve AdaLoRA ile fitoplankton sınıflandırması"
    props.author = "Eyüp Cankat Sümer, Buse Gündüz, Salih Emre Kesici, Yusuf Karaman"
    props.keywords = "EVA-02, IA3, AdaLoRA, fitoplankton, WHOI-Plankton, derin öğrenme"
    props.comments = "10 slayt · 16:9 · konuşmacı notlu final sunum"
    props.language = "tr-TR"
    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)
    return prs


def _all_text(prs: Presentation) -> str:
    chunks: list[str] = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                chunks.append(shape.text_frame.text)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        chunks.append(cell.text)
        if slide.has_notes_slide:
            chunks.append(slide.notes_slide.notes_text_frame.text)
    return "\n".join(chunks)


def _expected_numbers() -> list[str]:
    def load(path: str):
        return json.loads((ROOT / path).read_text(encoding="utf-8"))

    ia3 = load("results/metrics/ia3_test.json")
    adalora = load("results/metrics/adalora_test.json")
    stats = load("results/metrics/statistical_tests.json")
    ia3_log = load("results/logs/ia3_whoi.json")
    ada_log = load("results/logs/adalora_whoi.json")

    def tr_num(value: float, decimals: int) -> str:
        return f"{value:.{decimals}f}".replace(".", ",")

    def int_tr(value: int) -> str:
        return f"{value:,}".replace(",", ".")

    expected = [
        tr_num(ia3["macro_f1"], 4),
        tr_num(adalora["macro_f1"], 4),
        tr_num(ia3["accuracy"], 4),
        tr_num(adalora["accuracy"], 4),
        tr_num(ia3["balanced_accuracy"], 4),
        tr_num(adalora["balanced_accuracy"], 4),
        tr_num(ia3["cohen_kappa"], 4),
        tr_num(adalora["cohen_kappa"], 4),
        int_tr(ia3_log["parameters"]["trainable"]),
        int_tr(ada_log["parameters"]["trainable"]),
        int_tr(ia3_log["parameters"]["total"]),
        int_tr(ada_log["parameters"]["total"]),
        tr_num(ia3_log["parameters"]["trainable_ratio_pct"], 4),
        tr_num(ada_log["parameters"]["trainable_ratio_pct"], 4),
        tr_num(stats["macro_f1_difference_adalora_minus_ia3"], 4),
        tr_num(stats["macro_f1_difference_adalora_minus_ia3"] * 100, 2),
        tr_num(stats["macro_f1_difference_95ci"][0], 4),
        tr_num(stats["macro_f1_difference_95ci"][1], 4),
        tr_num(stats["mcnemar_pvalue"], 6),
        tr_num(stats["mcnemar_statistic"], 3),
        tr_num(ia3["class_report"]["Leptocylindrus"]["f1-score"], 4),
        tr_num(adalora["class_report"]["Leptocylindrus"]["f1-score"], 4),
        tr_num(ia3_log["best_val_macro_f1"], 4),
        tr_num(ada_log["best_val_macro_f1"], 4),
        tr_num(ia3_log["peak_vram_gib"], 3),
        tr_num(ada_log["peak_vram_gib"], 3),
        "17/20",
        "20/20",
        "263",
        "5.260",
        "23,7×",
        "1,78×",
        "49 dk 42 s",
        "88 dk 24 s",
        "2.982 s",
        "5.304 s",
    ]
    return expected


def verify_deck(pptx_path: Path, prs: Presentation) -> list[str]:
    problems: list[str] = []
    if len(prs.slides) != 10:
        problems.append(f"slayt sayısı 10 değil: {len(prs.slides)}")
    if abs(prs.slide_width / 914400 - SLIDE_W) > 0.01:
        problems.append("slayt genişliği 16:9 değil")
    if abs(prs.slide_height / 914400 - SLIDE_H) > 0.01:
        problems.append("slayt yüksekliği 7,5 in değil")

    expected_presenters = [
        "Yusuf",
        "Yusuf",
        "Salih",
        "Salih",
        "Cankat",
        "Cankat",
        "Cankat",
        "Buse",
        "Buse",
        "Yusuf",
    ]
    expected_durations = [
        "0:20",
        "0:40",
        "1:15",
        "1:15",
        "1:00",
        "1:00",
        "1:00",
        "1:15",
        "1:15",
        "0:30",
    ]
    for idx, slide in enumerate(prs.slides, start=1):
        if not slide.has_notes_slide:
            problems.append(f"slayt {idx}: konuşmacı notu yok")
        else:
            note = slide.notes_slide.notes_text_frame.text
            if expected_presenters[idx - 1] not in note:
                problems.append(f"slayt {idx}: sunucu adı notta yok")
            if expected_durations[idx - 1] not in note:
                problems.append(f"slayt {idx}: süre notta yok")
            if len(note.strip()) < 80:
                problems.append(f"slayt {idx}: not çok kısa")
        pictures = [s for s in slide.shapes if s.shape_type == MSO_SHAPE_TYPE.PICTURE]
        if idx in (3, 6, 7, 8, 9) and not pictures:
            problems.append(f"slayt {idx}: beklenen figür yok")
        for picture in pictures:
            descr = picture._element.nvPicPr.cNvPr.get("descr") or ""
            if len(descr.strip()) < 15:
                problems.append(f"slayt {idx}: figür alt metni eksik")
        if len(slide.shapes) < 3:
            problems.append(f"slayt {idx}: görsel öğe eksik")

    text = _all_text(prs)
    normalized = text.replace("\u00a0", " ")
    for needle in _expected_numbers():
        if needle not in normalized:
            problems.append(f"sayı tutarsızlığı / eksik değer: {needle!r}")
    extra = [
        "12.000",
        "8.400",
        "1.800",
        "700",
        "150",
        "89.100",
        "2.111.484",
        "0,000107",
        "16 / 15",
        "14 / 8",
        "EVA-CLIP",
        "negatif kosinüs",
        "masked image modeling",
        "attn.q_proj",
        "mlp.fc1_g",
        "84 katman",
        "Eyüp Cankat Sümer",
        "Buse Gündüz",
        "Salih Emre Kesici",
        "Yusuf Karaman",
    ]
    for needle in extra:
        if needle not in normalized:
            problems.append(f"beklenen değer metinde yok: {needle!r}")
    if "???" in normalized or "\ufffd" in normalized:
        problems.append("bozuk karakter var")

    # No slide should contain empty text placeholders from the blank layout.
    if not pptx_path.exists() or pptx_path.stat().st_size < 100_000:
        problems.append("PPTX dosyası yok veya beklenenden küçük")

    return problems


def export_and_render(pptx_path: Path, pdf_path: Path, qa_dir: Path, dpi: int = 110) -> None:
    import fitz
    import win32com.client as win32

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    ppt = win32.DispatchEx("PowerPoint.Application")
    ppt.Visible = True
    try:
        pres = ppt.Presentations.Open(
            str(pptx_path.resolve()), ReadOnly=True, Untitled=False, WithWindow=False
        )
        try:
            pres.SaveAs(str(pdf_path.resolve()), 32)
        finally:
            pres.Close()
    finally:
        ppt.Quit()

    qa_dir.mkdir(parents=True, exist_ok=True)
    for old in qa_dir.glob("slide-*.png"):
        old.unlink()
    doc = fitz.open(pdf_path)
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=dpi)
        pix.save(str(qa_dir / f"slide-{idx:02d}.png"))
    print(f"PPT PDF: {pdf_path} | QA slaytları: {doc.page_count} -> {qa_dir}")
    doc.close()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--qa-dir", type=Path, default=None)
    parser.add_argument("--export-pdf", type=Path, default=None)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    prs = build_deck(args.output)
    print(f"PPTX: {args.output} ({args.output.stat().st_size / 1024:.0f} KB)")

    if not args.no_verify:
        problems = verify_deck(args.output, prs)
        if problems:
            print("Doğrulama sorunları:", file=sys.stderr)
            for problem in problems:
                print(f" - {problem}", file=sys.stderr)
            return 1
        print(
            "Doğrulama: 10 slayt, 16:9, notlar, figür alt metinleri ve sayılar tamam."
        )

    if args.qa_dir is not None or args.export_pdf is not None:
        with tempfile.TemporaryDirectory(prefix="slides_qa_") as tmp:
            pdf_path = args.export_pdf or Path(tmp) / "proje_sunum.pdf"
            if args.export_pdf is not None:
                args.export_pdf.parent.mkdir(parents=True, exist_ok=True)
            qa_dir = args.qa_dir or Path(tmp) / "pages"
            export_and_render(args.output, pdf_path, qa_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
