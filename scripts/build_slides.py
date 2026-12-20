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
    add_header(slide, "VERİ HATTI · EĞİTİM PROTOKOLÜ", "Veri hattı, validation ve eğitim protokolü")

    steps = [
        ("Gri görüntü", "tek kanal", "5C6F76"),
        ("3 kanal", "RGB kopya", "2F6F7A"),
        ("Letterbox", "224×224 · oran korunur", "1C7C7C"),
        ("ImageNet norm.", "+ online augmentasyon", "0F4C5C"),
    ]
    chev_w = 3.12
    chev_h = 0.94
    step_x = 2.95
    top = 1.48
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
        tf.margin_top = Inches(0.03)
        tf.margin_bottom = Inches(0.03)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 0.95
        r = p.add_run()
        r.text = title
        r.font.name = BODY
        r.font.size = Pt(12.5)
        r.font.bold = True
        r.font.color.rgb = rgb(WHITE)
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.line_spacing = 0.95
        r2 = p2.add_run()
        r2.text = sub
        r2.font.name = BODY
        r2.font.size = Pt(9.5)
        r2.font.bold = False
        r2.font.color.rgb = rgb("E2F0EE")

    # Left card: protocol, validation and augmentation explanation
    left_w = 6.55
    card_y = 2.60
    card_h = 4.28
    card(slide, MARGIN, card_y, left_w, card_h)
    add_text(
        slide,
        MARGIN + 0.22,
        card_y + 0.12,
        left_w - 0.44,
        0.30,
        "Eğitim protokolü, validation ve augmentasyon",
        size=14.5,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    protocol = [
        (
            "Online veri augmentasyonu (gradient augmentation değil): ",
            "Ayrı bir “gradient augmentation” işlemi yok. Kastedilen, eğitim girdilerine online veri "
            "augmentasyonu: letterbox sonrası yatay/dikey flip, 180° rotasyon, parlaklık/kontrast ±0,15. "
            "Validation ve test’e uygulanmaz.",
        ),
        (
            "Validation: ",
            "1.800 görüntü (150/sınıf); yalnızca letterbox + ImageNet normalizasyonu. En iyi checkpoint "
            "validation macro-F1 ile seçilir (IA³ epoch 13: 0,9288; AdaLoRA epoch 16: 0,9493); test 1.800 "
            "görüntüde yalnızca son değerlendirme.",
        ),
        (
            "Optimizasyon: ",
            "AdamW; öğrenme oranı IA³ 1e-3, AdaLoRA 5e-4; weight decay 0,01; cosine + %5 warmup; "
            "label smoothing 0,1; gradient clip 1,0; AMP açık. LR farkı yöntem bazlı seçildi, "
            "tarama yapılmadı → sınırlılık.",
        ),
        (
            "Denge ve AMP: ",
            "Sınıflar dengeli (700/150/150) → sampler yok, shuffle=True. AMP overflow’da scheduler/"
            "allocator ilerletilmez; IA³’te 1, AdaLoRA’da 2 optimizer adımı atlandı.",
        ),
    ]
    y = card_y + 0.52
    heights = [0.98, 0.90, 0.90, 0.74]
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
                    (lead, {"bold": True, "color": DEEP}),
                    (text, {"color": INK}),
                ]
            ],
            size=10.9,
            line_spacing=1.02,
        )
        y += h

    # Right card: batch size and gradient accumulation
    right_x = MARGIN + left_w + 0.18
    right_w = SLIDE_W - MARGIN - right_x
    right_card_y = 2.60
    right_card_h = 3.24
    card(slide, right_x, right_card_y, right_w, right_card_h)
    add_text(
        slide,
        right_x + 0.18,
        right_card_y + 0.11,
        right_w - 0.36,
        0.28,
        "Batch size ve gradient accumulation",
        size=13.2,
        color=DEEP,
        bold=True,
    )
    rows = [
        ["Ayar", "IA³", "AdaLoRA"],
        ["Mikro-batch", "32", "16"],
        ["Grad. accumulation", "1", "2"],
        ["Etkin batch", "32", "32"],
        ["Optimizer adımı / epoch", "263", "263"],
        ["Atlanan AMP adımı", "1", "2"],
    ]
    table_y = right_card_y + 0.46
    add_styled_table(
        slide,
        right_x + 0.16,
        table_y,
        [2.12, 1.52, 1.52],
        [0.35, 0.34, 0.34, 0.34, 0.34, 0.34],
        rows,
        header_fill=DEEP,
        header_size=10.2,
        body_size=10.2,
        aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER],
        cell_colors={(1, 2): CORAL_DARK, (2, 2): CORAL_DARK},
        name="Batch ve gradient accumulation tablosu",
    )
    add_rich(
        slide,
        right_x + 0.18,
        table_y + 2.10,
        right_w - 0.36,
        0.60,
        [
            [
                ("16 × 2 nasıl çalışır? ", {"bold": True, "color": DEEP}),
                (
                    "Her mini-batch 16; gradyanlar 2 adım biriktirilip tek optimizer adımı atılır. "
                    "Etkin batch 32 iki yöntemde de aynı → 8.400 / 32 = 262,5 → 263 adım/epoch.",
                    {"color": INK},
                ),
            ]
        ],
        size=9.8,
        line_spacing=1.0,
    )

    callout_y = 5.94
    card(slide, right_x, callout_y, right_w, 0.94, fill=SOFT_TEAL, line="C7DEDB")
    add_rich(
        slide,
        right_x + 0.18,
        callout_y + 0.09,
        right_w - 0.36,
        0.76,
        [
            [
                ("Neden farklı? ", {"bold": True, "color": DEEP}),
                (
                    "AdaLoRA’da daha küçük mikro-batch (16) T4 belleğinde kalmak içindir; "
                    "birikim sayesinde etkin batch ve optimizer adımı IA³ ile aynıdır. "
                    "Gerçekleşen adım: IA³ 4.470, AdaLoRA 5.258.",
                    {"color": INK},
                ),
            ]
        ],
        size=9.8,
        line_spacing=1.01,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    add_footer(slide, 4)
    add_notes(
        slide,
        "Salih",
        "1:15",
        [
            "Ön işleme: gri görüntü → 3 kanala çoğaltma → en-boy oranı korunarak letterbox 224×224 → ImageNet ortalama/standart sapmasıyla normalizasyon.",
            "“Gradient augmentation” ayrı bir işlem değil: kastedilen eğitim girdilerine online veri augmentasyonu. Eğitimde letterbox sonrası yatay/dikey çevirme, 180° döndürme ve hafif parlaklık/kontrast (±0,15); validation/test yalnızca letterbox + normalizasyon.",
            "Validation: 1.800 görüntü, sınıf başına 150; augmentasyon yok, yalnızca letterbox + ImageNet normalizasyonu. Checkpoint validation macro-F1 ile seçilir (IA³ epoch 13: 0,9288; AdaLoRA epoch 16: 0,9493); test 1.800 görüntüde yalnızca son değerlendirmede kullanılır.",
            "Optimizasyon: AdamW, öğrenme oranı IA³ 1e-3 / AdaLoRA 5e-4, weight decay 0,01, cosine decay + %5 warmup, label smoothing 0,1, gradient clip 1,0, AMP açık. LR farkı yöntem bazlı seçildi; LR taraması yapılmadı, bu bir sınırlılık.",
            "Batch/grad accumulation: IA³ 32 × 1; AdaLoRA 16 × 2. 16 × 2’de her mini-batch 16, gradyanlar 2 adım biriktirilir ve tek optimizer adımı atılır; etkin batch 32, 263 adım/epoch, planlanan 5.260 adım. Amaç AdaLoRA’da T4 belleğinde kalmaktır.",
            "Sınıflar dengeli olduğu için sampler yok, epoch örnekleri shuffle=True. AMP overflow’da scheduler/allocator ilerletilmez; IA³’te 1, AdaLoRA’da 2 optimizer adımı atlandı (global_step 4.470 vs 5.258).",
            "Normalizasyon notu: src/data.py ImageNet ortalama/standart sapması kullanıyor; timm’in EVA-02 varsayılanı CLIP normalizasyonudur. Bu fark raporun sınırlılıklar bölümünde açıkça belirtilir; tamamlanmış koşular yeniden eğitilmedi.",
        ],
    )


def slide_05_architecture(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(slide, "MODEL · EVA-02-BASE (ViT-B/14)", "EVA-02: MIM ön eğitimli omurga ve PEFT uyarlaması")

    fig_x = MARGIN
    fig_y = 1.48
    fig_w = 7.90
    fig_h = 5.42
    card(slide, fig_x, fig_y, fig_w, fig_h)
    add_picture_box(
        slide,
        "architecture_eva02.png",
        fig_x + 0.10,
        fig_y + 0.06,
        fig_w - 0.20,
        fig_h - 0.12,
        "EVA-02-Base mimari akışı: 224×224 görüntü, 14×14 patch, 256+1 token, 768 boyut, 12 transformer bloğu (çok başlı dikkat ve SwiGLU MLP), fc_norm + ortalama havuzlama ve 12 sınıflı head",
        pad=0.0,
        name="EVA-02 mimari diyagramı",
    )

    right_x = fig_x + fig_w + 0.18
    right_w = SLIDE_W - MARGIN - right_x

    # Card A: adaptation
    card_a_y = 1.48
    card_a_h = 1.48
    card(slide, right_x, card_a_y, right_w, card_a_h, fill=SOFT_TEAL, line="C7DEDB")
    add_text(
        slide,
        right_x + 0.18,
        card_a_y + 0.11,
        right_w - 0.36,
        0.26,
        "Hangi adaptasyon kullanıldı?",
        size=13.0,
        color=NAVY,
        bold=True,
    )
    add_rich(
        slide,
        right_x + 0.18,
        card_a_y + 0.42,
        right_w - 0.36,
        card_a_h - 0.50,
        [
            [
                ("• ", {"color": TEAL, "bold": True}),
                (
                    "Gövde dondurulmuş; yalnızca adaptörler + 12 sınıflı head (768→12, 9.228 parametre) eğitilir.",
                    {"color": INK},
                ),
            ],
            [
                ("• ", {"color": TEAL, "bold": True}),
                (
                    "Hedef her blokta 7 lineer katman: attn.q/k/v/proj + mlp.fc1_g/fc1_x/fc2 → 12×7 = 84 katman.",
                    {"color": INK},
                ),
            ],
        ],
        size=9.8,
        line_spacing=1.0,
        space_after=2,
    )

    # Card B: 768 meaning
    card_b_y = 3.08
    card_b_h = 1.62
    card(slide, right_x, card_b_y, right_w, card_b_h)
    add_text(
        slide,
        right_x + 0.18,
        card_b_y + 0.11,
        right_w - 0.36,
        0.26,
        "768 boyut ne demek?",
        size=13.0,
        color=DEEP,
        bold=True,
    )
    add_rich(
        slide,
        right_x + 0.18,
        card_b_y + 0.42,
        right_w - 0.36,
        card_b_h - 0.50,
        [
            [
                ("• ", {"color": CORAL, "bold": True}),
                ("Her token için 768 sayılık temsil vektörü (257 token × 768).", {"color": INK}),
            ],
            [
                ("• ", {"color": CORAL, "bold": True}),
                ("Dikkatte 768 = 12 baş × 64; SwiGLU 768→2048→768; head 768→12.", {"color": INK}),
            ],
            [
                ("• ", {"color": CORAL, "bold": True}),
                ("14×14 patch: 224/14=16 → 16×16=256 + 1 [CLS] = 257 token.", {"color": INK}),
            ],
        ],
        size=9.8,
        line_spacing=1.0,
        space_after=2,
    )

    # Card C: pretraining
    card_c_y = 4.82
    card_c_h = 1.08
    card(slide, right_x, card_c_y, right_w, card_c_h)
    add_text(
        slide,
        right_x + 0.18,
        card_c_y + 0.10,
        right_w - 0.36,
        0.24,
        "Ön eğitim ve model kartı",
        size=12.4,
        color=DEEP,
        bold=True,
    )
    add_text(
        slide,
        right_x + 0.18,
        card_c_y + 0.38,
        right_w - 0.36,
        card_c_h - 0.44,
        "ImageNet-22K’da etiketsiz masked image modeling (MIM); EVA-CLIP öğretmeni; negatif kosinüs kaybı. "
        "Timm: 85,8M parametre, 23,2 GMACs (224×224).",
        size=9.5,
        color=INK,
        line_spacing=1.0,
    )

    # Card D: caveat
    card_d_y = 6.02
    card_d_h = 0.88
    card(slide, right_x, card_d_y, right_w, card_d_h, fill=SOFT_CORAL, line="F3C4B5")
    add_rich(
        slide,
        right_x + 0.18,
        card_d_y + 0.09,
        right_w - 0.36,
        card_d_h - 0.18,
        [
            [
                ("Fabrika: ", {"bold": True, "color": CORAL_DARK}),
                ("src/models.py · ", {"color": INK, "font": "Consolas"}),
                ("eva02_base_patch14_224.mim_in22k", {"color": INK, "font": "Consolas"}),
            ],
            [
                ("G1 smoke testi altyapı doğrulamasıdır; performans göstergesi değildir.", {"color": INK}),
            ],
        ],
        size=8.9,
        line_spacing=1.0,
        space_after=2,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    add_footer(slide, 5)
    add_notes(
        slide,
        "Cankat",
        "1:00",
        [
            "EVA-02 Base, timm 224 px varyantı: eva02_base_patch14_224.mim_in22k. ViT-B/14: 224×224 giriş, 14×14 patch (16×16 = 256 patch token + 1 [CLS] = 257 token), 768 gizli boyut, 12 blok, 12 dikkat başlığı (başlık boyutu 64).",
            "Mimari akış: görüntü → 14×14 patch → 257 token → her token 768 boyutlu doğrusal gömme → 12 transformer bloğu → fc_norm LayerNorm + ortalama havuzlama → 768 boyutlu görüntü temsili → 12 sınıflı head (768→12).",
            "768 boyut ne demek? Her token için 768 sayılık temsil vektörü. Her blokta çok başlı öz-dikkat 768’i 12 başa böler (12×64); SwiGLU MLP 768→2048→768 genişletip geri indirir; head 768→12 çıkış üretir.",
            "Her blokta ayrı q/k/v/proj projeksiyonları ve SwiGLU MLP: fc1_g kapı, fc1_x değer, fc2 çıkış; MLP içinde 2048 boyutlu ek LayerNorm. RoPE + öğrenilebilir mutlak konum gömme; son temsil fc_norm LayerNorm + ortalama havuzlama.",
            "Ön eğitim: ImageNet-22K üzerinde öz-denetimli masked image modeling (MIM), EVA-CLIP öğretmeni; maskelenen bölgelerin dil hizalı görsel özellikleri negatif kosinüs benzerliği kaybıyla yeniden kurulur; etiket kullanılmaz.",
            "Hangi adaptasyon? Önceden eğitilmiş gövde dondurulur; yalnızca 12 sınıflı head (768×12 + 12 = 9.228 parametre) ve PEFT adaptörleri (IA³ veya AdaLoRA) eğitilir. Hedef her blokta 7 lineer katman: attn.q_proj, attn.k_proj, attn.v_proj, attn.proj, mlp.fc1_g, mlp.fc1_x, mlp.fc2 (12×7 = 84 katman). Fabrika src/models.py.",
            "Timm model kartı: 85,8M parametre, 224×224 girişte 23,2 GMACs. Gerçek koşularda IA³ için toplam 85.857.048 parametre (eğitilebilir 89.100), AdaLoRA adaptörleriyle toplam 87.879.516 parametre ölçüldü.",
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
            "85.857.048 toplamın %0,1038’i",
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
            "49 dk 42 s · IA³ 1,78× daha kısa",
            DEEP,
        ),
        (
            "5,365 GiB",
            "peak VRAM",
            "T4 · mikro-batch 32",
            DEEP,
        ),
    ]
    for idx, (value, label, sub, accent) in enumerate(cards):
        stat_card(
            slide,
            MARGIN + idx * (card_w + gap),
            1.48,
            card_w,
            1.30,
            value,
            label,
            sub,
            accent=accent,
            value_size=31,
            sub_size=9.6,
            value_top=0.10,
        )

    fig_y = 2.94
    fig_h = 3.98
    fig_w = 7.55
    card(slide, MARGIN, fig_y, fig_w, fig_h)
    add_picture_box(
        slide,
        "ia3_mechanism.png",
        MARGIN + 0.08,
        fig_y + 0.07,
        fig_w - 0.16,
        fig_h - 0.14,
        "IA³ mekanizması: dikkat projeksiyonlarında çıkışa, feedforward katmanlarında girişe uygulanan öğrenilebilir ölçek vektörleri; formüller ve 89.100 parametre hesabı",
        pad=0.0,
        name="IA³ ölçekleme diyagramı",
    )

    right_x = MARGIN + fig_w + 0.18
    right_w = SLIDE_W - MARGIN - right_x
    card(slide, right_x, fig_y, right_w, fig_h)
    add_text(
        slide,
        right_x + 0.20,
        fig_y + 0.11,
        right_w - 0.40,
        0.30,
        "IA³ nasıl çalışır?",
        size=14.5,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    rows = [
        (
            "Hedef modüller",
            "12 blok × 7 = 84 katman: attn.q/k/v/proj ve mlp.fc1_g/fc1_x/fc2. Aynı 84 katman AdaLoRA’da da hedef.",
        ),
        (
            "Ölçek yönü",
            "FF girişe (1×768, 1×768, 1×2048), dikkat çıkışa (768×1) çarpılır. 79.872 adaptör + 9.228 head = 89.100.",
        ),
        (
            "Sayıların anlamı",
            "%0,1038 = 89.100 / 85.857.048. Val 0,9288 (epoch 13) → test 0,9257 (−0,32 pp). Peak VRAM 5,365 GiB.",
        ),
        (
            "Optimizasyon ve erken durma",
            "AdamW lr 1e-3, wd 0,01, AMP. Epoch 13 zirve; 4 epoch plato → epoch 17/20 (patience 4).",
        ),
    ]
    y = fig_y + 0.50
    heights = [0.78, 0.78, 0.84, 0.82]
    for (lead, text), h in zip(rows, heights):
        add_rich(
            slide,
            right_x + 0.20,
            y,
            right_w - 0.40,
            h,
            [
                [(lead, {"bold": True, "color": TEAL})],
                [(text, {"color": INK})],
            ],
            size=10.2,
            line_spacing=1.0,
            space_after=1,
        )
        y += h
    add_footer(slide, 6)
    add_notes(
        slide,
        "Cankat",
        "1:00",
        [
            "IA³: backbone ağırlıkları dondurulur; öğrenilebilir ölçek vektörleri ara aktivasyonlara element-wise çarpılır (h ← ℓ ⊙ h).",
            "Hedef modüller her blokta 7 lineer katman: attn.q_proj, attn.k_proj, attn.v_proj, attn.proj, mlp.fc1_g, mlp.fc1_x, mlp.fc2; 12 blokta 84 katman. modules_to_save=['head'] ve task_type=None kullanılır.",
            "IA³ feedforward_modules=['mlp.fc1_g','mlp.fc1_x','mlp.fc2']: FF ölçekleri girişe (1×768, 1×768, 1×2048), dikkat projeksiyonları çıkışa (768×1) uygulanır. Blok başına 6.656; 79.872 adaptör + 9.228 head = 89.100 eğitilebilir parametre.",
            "Gerçek koşuda 89.100 / 85.857.048 eğitilebilir parametre; oran %0,1038. Eğitim 2.982 s (49 dk 42 s), peak VRAM 5,365 GiB; AdaLoRA’ya göre 1,78× daha kısa süre.",
            "Validation macro-F1 epoch 13’te 0,9288 ile zirve yaptı; sonraki dört epoch’ta iyileşme olmadığı için epoch 17/20’de early stopping (patience 4). Test 0,9257; validation→test farkı −0,32 pp.",
            "Optimizasyon: AdamW, lr 1e-3, weight decay 0,01, cosine + %5 warmup, label smoothing 0,1, AMP. Test yalnızca en iyi checkpoint ile bir kez değerlendirildi.",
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
            "87.879.516 toplamın %2,4027’si",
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
            "88 dk 24 s · 1,78× daha uzun",
            DEEP,
        ),
        (
            "3,108 GiB",
            "peak VRAM",
            "T4 · mikro-batch 16 × 2",
            DEEP,
        ),
    ]
    for idx, (value, label, sub, accent) in enumerate(cards):
        stat_card(
            slide,
            MARGIN + idx * (card_w + gap),
            1.48,
            card_w,
            1.30,
            value,
            label,
            sub,
            accent=accent,
            value_size=31,
            sub_size=9.6,
            value_top=0.10,
        )

    fig_y = 2.94
    fig_h = 3.98
    fig_w = 7.55
    card(slide, MARGIN, fig_y, fig_w, fig_h)
    add_picture_box(
        slide,
        "adalora_math_rank.png",
        MARGIN + 0.08,
        fig_y + 0.07,
        fig_w - 0.16,
        fig_h - 0.14,
        "AdaLoRA matematiksel ifadesi W=W₀+PΛQ, önem skoru ve diklik düzenleyicisi ile epoch bazlı gerçek rank toplamı grafiği: 1008 başlangıç, 672 hedef; katman bazlı rank logu yok notu",
        pad=0.0,
        name="AdaLoRA matematik ve rank grafiği",
    )

    right_x = MARGIN + fig_w + 0.18
    right_w = SLIDE_W - MARGIN - right_x
    card(slide, right_x, fig_y, right_w, fig_h)
    add_text(
        slide,
        right_x + 0.20,
        fig_y + 0.11,
        right_w - 0.40,
        0.30,
        "AdaLoRA nasıl çalışır?",
        size=14.5,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    rows = [
        (
            "Matematik",
            "W = W₀ + ΔW, ΔW = P Λ Q; W₀ dondurulmuş, Λ = diag(λ); PEFT’te A, E, B. Diklik düzenleyicisi + önem skoru rank’i belirler.",
        ),
        (
            "Rank bütçesi",
            "Aynı 84 katman; init_r=12 → target_r=8, toplam 1008 → 672. tinit=526, tfinal=1.052; dağıtım 526–4.208, maske her 10 adımda.",
        ),
        (
            "Katman bazlı rank?",
            "Katman bazlı rank dağılımı loglanmadı, repoda yok. Gerçek log epoch bazlı toplam + min–max: epoch 4: 883 (min 3), 11: 687 (min 0), 17: 672 (min 0, max 12).",
        ),
        (
            "Optimizasyon ve sonuç",
            "lr 5e-4, alpha 16, dropout 0,05, deltaT 10; 20/20 epoch, val 0,9493 (epoch 16) → test 0,9457.",
        ),
    ]
    y = fig_y + 0.50
    heights = [0.94, 0.82, 1.04, 0.66]
    for (lead, text), h in zip(rows, heights):
        add_rich(
            slide,
            right_x + 0.20,
            y,
            right_w - 0.40,
            h,
            [
                [(lead, {"bold": True, "color": CORAL_DARK})],
                [(text, {"color": INK})],
            ],
            size=10.1,
            line_spacing=1.0,
            space_after=1,
        )
        y += h
    add_footer(slide, 7)
    add_notes(
        slide,
        "Cankat",
        "1:00",
        [
            "AdaLoRA: LoRA’nın düşük-rank güncellemesi eğitimde dinamik rank bütçesiyle dağıtılır. Aynı 84 hedef katman: attn.q_proj/k_proj/v_proj/proj ve mlp.fc1_g/fc1_x/fc2. init_r=12 → target_r=8; lora_alpha=16, lora_dropout=0.05, deltaT=10.",
            "Matematik: W = W₀ + ΔW ve ΔW = P Λ Q; W₀ dondurulmuş, P (d1×r), Λ=diag(λ) (r×r), Q (r×d2). PEFT’te A, E, B üçlüsüne karşılık gelir. Önem skoru s_i = |λ_i|·(||∂L/∂P_i||² + ||∂L/∂Q_i||²) EMA ile yumuşatılır; diklik düzenleyicisi R(P,Q)=||PᵀP−QᵀQ||_F² toplam kayba γ·R olarak eklenir.",
            "total_step=5.260 için tinit=526 (ilk %10 bütçe ısınması) ve tfinal=1.052 (son %20 ince ayar); rank bütçesi 526–4.208 arasında kübik eğriyle 1008’den 672’ye iner. Maske her deltaT=10 adımda uygulanır, son fazda her adımda. Epoch 4 (883, min 3) ve 11 (687, min 0) geçici maske durumlarıdır; epoch 17’de 672’ye oturur (min 0, max 12).",
            "Katman bazlı rank: Eğitim logunda yalnızca epoch bazlı toplam ve min–max kaydedildi; katman bazlı rank dağılımı/geçmişi repoda yok, bu yüzden katman bazlı grafik çizmedik ve uydurmadık. Görebildiğimiz: 84 katman hedefi, bazı katmanların rank’i 0’a inebiliyor (min 0), en yüksek 12.",
            "Gerçek koşuda 2.111.484 / 87.879.516 eğitilebilir parametre; oran %2,4027; IA³’ün 23,7 katı. Eğitim 5.304 s (88 dk 24 s), peak VRAM 3,108 GiB (mikro-batch 16 × 2).",
            "20/20 epoch tamamlandı (5.258 optimizer adımı); en iyi validation macro-F1 epoch 16’da 0,9493, test macro-F1 0,9457. Logdaki early_stopped=true bayrağı patience eşiğinin son epoch’ta dolmasından kaynaklanır, erken durma değildir.",
            "Optimizasyon: AdamW, lr 5e-4, weight decay 0,01, cosine + %5 warmup, label smoothing 0,1, grad clip 1,0, AMP. IA³ lr 1e-3; iki bütçe eşit değil.",
            "Neden AdaLoRA daha yüksek? (1) 23,7× daha fazla eğitilebilir parametre; (2) düşük-rank A/B + E ile daha ifade gücü yüksek ağırlık güncellemesi; (3) 84 katmanda önem tabanlı rank dağıtımı; (4) 20/20 epoch ve 5.258 adım (IA³ 17/20, 4.470 adım). Ancak parametre, epoch/adım ve LR bütçeleri eşit değildir; fark nedensel olarak tek başına yönteme atfedilemez.",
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

    left_w = 6.55
    caption = "Aynı 1.800 test görüntüsü · en iyi validation checkpoint’i"
    add_text(slide, MARGIN, 1.44, left_w, 0.26, caption, size=10.6, color=DEEP, bold=True)

    rows = [
        ["Yöntem", "Epoch", "Eğitilebilir param.", "Test macro-F1", "Balanced acc.", "Kappa"],
        ["IA³", "17/20 (early stop)", "89.100", "0,9257", "0,9267", "0,9200"],
        ["AdaLoRA", "20/20", "2.111.484", "0,9457", "0,9461", "0,9412"],
    ]
    add_styled_table(
        slide,
        MARGIN,
        1.74,
        [0.95, 1.05, 1.35, 1.12, 1.10, 0.98],
        [0.42, 0.42, 0.42],
        rows,
        header_fill=DEEP,
        header_size=9.3,
        body_size=9.9,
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
    add_rich(
        slide,
        MARGIN,
        3.04,
        left_w,
        0.42,
        [
            [
                ("Neden bu metrikler? ", {"bold": True, "color": DEEP}),
                (
                    "Accuracy genel doğru oranı; macro-F1 (ana metrik) 12 sınıf F1’inin eşit ağırlıklı ortalaması; "
                    "balanced accuracy recall ortalaması; kappa şans düzeltmeli uyum. Sınıf bazlı P/R/F1 aşağıda.",
                    {"color": INK},
                ),
            ]
        ],
        size=8.7,
        line_spacing=1.0,
    )

    # Statistical evidence card
    right_x = MARGIN + left_w + 0.18
    right_w = SLIDE_W - MARGIN - right_x
    stat_y = 1.44
    stat_h = 2.02
    card(slide, right_x, stat_y, right_w, stat_h)
    add_text(
        slide,
        right_x + 0.18,
        stat_y + 0.10,
        right_w - 0.36,
        0.26,
        "İstatistiksel kanıt: neden paired bootstrap?",
        size=12.4,
        color=NAVY,
        font=HEAD,
        bold=True,
    )
    stat_lines = [
        [
            ("Fark: ", {"bold": True, "color": CORAL_DARK}),
            ("+0,0201 (%2,01); bootstrap %95 GA [0,0098; 0,0297] — sıfırı içermiyor.", {"color": INK}),
        ],
        [
            ("Neden bootstrap: ", {"bold": True, "color": DEEP}),
            (
                "aynı 1.800 görüntü üzerinde eşleştirilmiş (paired) yeniden örnekleme; normallik varsayımı yok; "
                "1.000 örnek, seed 42.",
                {"color": INK},
            ),
        ],
        [
            ("McNemar: ", {"bold": True, "color": DEEP}),
            ("15,013 · p = 0,000107 (discordant 21 vs 56); aynı görüntülerde ikili doğru/yanlış.", {"color": INK}),
        ],
        [
            ("McNemar tablosu: ", {"bold": True, "color": DEEP}),
            ("ikisi doğru 1.647; IA³ doğru / AdaLoRA yanlış 21; IA³ yanlış / AdaLoRA doğru 56; ikisi de yanlış 76.", {"color": INK}),
        ],
        [
            ("Kaynak: ", {"bold": True, "color": DEEP}),
            ("Efron & Tibshirani (1993); Dietterich (1998); McNemar (1947).", {"color": MUTED}),
        ],
    ]
    add_rich(
        slide,
        right_x + 0.18,
        stat_y + 0.40,
        right_w - 0.36,
        stat_h - 0.46,
        stat_lines,
        size=8.9,
        line_spacing=1.0,
        space_after=2,
    )

    # Class-wise F1 figure across full width
    fig_card_y = 3.54
    fig_card_h = 2.50
    card(slide, MARGIN, fig_card_y, CONTENT_W, fig_card_h)
    add_picture_box(
        slide,
        "class_f1_comparison.png",
        MARGIN + 0.08,
        fig_card_y + 0.04,
        CONTENT_W - 0.16,
        fig_card_h - 0.08,
        "IA³ ve AdaLoRA için 12 sınıfın test F1 karşılaştırması; en zayıf sınıf Leptocylindrus 0,8100 ve 0,8702, tüm sınıfların değerleri etiketli",
        pad=0.0,
        name="Sınıf bazlı test F1 karşılaştırması",
    )

    callout_y = 6.12
    card(slide, MARGIN, callout_y, CONTENT_W, 0.68, fill=SOFT_CORAL, line="F3C4B5")
    add_rich(
        slide,
        MARGIN + 0.20,
        callout_y + 0.07,
        CONTENT_W - 0.40,
        0.54,
        [
            [
                ("Eşit bütçe değil: ", {"bold": True, "color": CORAL_DARK}),
                (
                    "IA³ 17/20’de early stopping (4.470 adım); AdaLoRA 20/20 (5.258 adım). AdaLoRA 23,7× eğitilebilir "
                    "parametre ve 1,78× süre kullanıyor; fark bu sınırlılıkla okunmalı.",
                    {"color": INK},
                ),
            ]
        ],
        size=10.2,
        line_spacing=1.0,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    add_text(
        slide,
        MARGIN,
        6.85,
        CONTENT_W,
        0.20,
        "Kaynaklar: results/tables/final_results.md · results/metrics/statistical_tests.json · results/figures/class_f1_comparison.png",
        size=8.7,
        color=MUTED,
    )
    add_footer(slide, 8)
    add_notes(
        slide,
        "Buse",
        "1:15",
        [
            "Aynı 1.800 test görüntüsü, her yöntem için validation macro-F1’ine göre seçilmiş en iyi checkpoint ile değerlendirildi. Her sınıfta 150 test görüntüsü var.",
            "Metrik gerekçeleri: accuracy genel doğruluk oranı; macro-F1 ana metrik (12 sınıf F1’inin eşit ağırlıklı ortalaması, sınıf bazlı hataları cezalandırır); balanced accuracy recall ortalaması; Cohen’s kappa şans düzeltmeli uyum. Sınıf bazlı precision/recall/F1 ayrıca raporlandı.",
            "IA³: 17/20 (early stop), 89.100 eğitilebilir parametre, test macro-F1 0,9257, balanced accuracy 0,9267, kappa 0,9200. AdaLoRA: 20/20, 2.111.484 eğitilebilir parametre, test macro-F1 0,9457, balanced accuracy 0,9461, kappa 0,9412.",
            "Sınıf bazlı F1: en güçlü Thalassionema 0,9900 / 0,9967; en zayıf Leptocylindrus 0,8100 / 0,8702. AdaLoRA’nın en çok kazandığı sınıflar Rhizosolenia 0,8784 → 0,9369, Leptocylindrus 0,8100 → 0,8702, dino30 0,8772 → 0,9003; Thalassiosira 0,8954 → 0,9121. Chaetoceros_didymus_flagellate 0,9833 → 0,9832 ile tek küçük düşüş.",
            "Fark: AdaLoRA − IA³ macro-F1 = +0,0201 (2,01 yüzde puanı); eşleştirilmiş bootstrap %95 GA [0,0098; 0,0297] (1.000 bootstrap, seed 42). Neden bootstrap: aynı 1.800 görüntü üzerinde paired resampling, normallik varsayımı yok. Kaynaklar: Efron & Tibshirani (1993), An Introduction to the Bootstrap; Dietterich (1998); McNemar (1947).",
            "McNemar istatistiği 15,013, p = 0,000107; tablo: her ikisi doğru 1.647, IA³ doğru/AdaLoRA yanlış 21, IA³ yanlış/AdaLoRA doğru 56, ikisi de yanlış 76.",
            "AdaLoRA yaklaşık 23,7 kat daha fazla eğitilebilir parametre (2.111.484 / 89.100) ve 1,78 kat daha uzun eğitim süresi (5.304 s / 2.982 s) kullanıyor. Eşit bütçe değil: IA³ 17/20’de durdu (4.470 adım), AdaLoRA 20/20 (5.258 adım); yorum bu sınırlılıkla yapılır.",
            "Kaynaklar: results/tables/final_results.md, results/metrics/statistical_tests.json, results/figures/class_f1_comparison.png.",
        ],
    )


def slide_09_errors(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, BG)
    add_header(
        slide,
        "HATA ANALİZİ · KONFÜZYON MATRİSLERİ",
        "Nerede karışıyor? Konfüzyon matrisi ve hata desenleri",
    )

    top_y = 1.44
    top_h = 3.30
    conf_w = 7.55
    card(slide, MARGIN, top_y, conf_w, top_h)
    add_picture_box(
        slide,
        "confusion_side_by_side.png",
        MARGIN + 0.08,
        top_y + 0.04,
        conf_w - 0.16,
        top_h - 0.08,
        "IA³ ve AdaLoRA test konfüzyon matrisleri yan yana: 12 sınıf, satır gerçek sınıf, sütun tahmin edilen sınıf; hücrelerde görüntü sayıları ve sınıf numarası açıklaması",
        pad=0.0,
        name="IA³ ve AdaLoRA konfüzyon matrisleri",
    )

    err_x = MARGIN + conf_w + 0.18
    err_w = SLIDE_W - MARGIN - err_x
    card(slide, err_x, top_y, err_w, top_h)
    add_picture_box(
        slide,
        "error_patterns.png",
        err_x + 0.06,
        top_y + 0.04,
        err_w - 0.12,
        top_h - 0.08,
        "En sık 7 karışma çifti için IA³ ve AdaLoRA yanlış tahmin sayıları karşılaştırmalı yatay çubuk grafiği",
        pad=0.0,
        name="Hata desenleri grafiği",
    )

    label_y = 4.82
    add_text(
        slide,
        MARGIN,
        label_y,
        5.8,
        0.24,
        "Performans iyileştirme önerileri",
        size=11.5,
        color=DEEP,
        bold=True,
    )
    add_text(
        slide,
        MARGIN + 5.9,
        label_y,
        CONTENT_W - 5.9,
        0.24,
        "En zayıf sınıf: Leptocylindrus F1 0,8100 → 0,8702 · toplam hata 132 → 97",
        size=10.2,
        color=CORAL_DARK,
        bold=True,
        align=PP_ALIGN.RIGHT,
    )

    sug_y = 5.10
    sug_h = 1.44
    gap = 0.13
    sug_w = (CONTENT_W - 3 * gap) / 4
    suggestions = [
        (
            "1 · Bütçeyi eşitle",
            DEEP,
            "IA³’yü 20 epoch’a tamamla; aynı epoch/adım ve öğrenme oranı taramasıyla eşit bütçeli karşılaştırma yap.",
        ),
        (
            "2 · Normalizasyonu düzelt",
            CORAL_DARK,
            "EVA-02’nin beklediği CLIP mean/std ile yeniden eğit; ImageNet normalizasyonuyla karşılaştır.",
        ),
        (
            "3 · Zor sınıflara odaklan",
            DEEP,
            "Leptocylindrus, Rhizosolenia ve dino30 için daha fazla örnek/çözünürlük, hedefli augmentasyon ve sınıf bazlı hata analizi.",
        ),
        (
            "4 · Genellemeyi test et",
            CORAL_DARK,
            "En az 3 seed, grup-bazlı split ve dış veri doğrulaması; full fine-tuning ve sabit ranklı LoRA baseline’ları.",
        ),
    ]
    for idx, (title, accent, body) in enumerate(suggestions):
        x = MARGIN + idx * (sug_w + gap)
        card(slide, x, sug_y, sug_w, sug_h)
        add_text(
            slide,
            x + 0.15,
            sug_y + 0.12,
            sug_w - 0.30,
            0.24,
            title,
            size=11.0,
            color=accent,
            bold=True,
        )
        add_text(
            slide,
            x + 0.15,
            sug_y + 0.44,
            sug_w - 0.30,
            sug_h - 0.52,
            body,
            size=10.0,
            color=INK,
            line_spacing=1.02,
        )
    add_footer(slide, 9)
    add_notes(
        slide,
        "Buse",
        "1:15",
        [
            "Soldaki IA³, sağdaki AdaLoRA konfüzyon matrisi; satır gerçek sınıf, sütun tahmin edilen sınıf, her sınıftan 150 test görüntüsü var. Toplam doğru: IA³ 1.668/1.800 (132 hata), AdaLoRA 1.703/1.800 (97 hata).",
            "Sınıf numaraları şekilde listeli: 1 Thalassionema, 2 Thalassiosira, 3 Cylindrotheca, 4 Prorocentrum, 5 Cerataulina, 6 pennate, 7 Leptocylindrus, 8 Chaetoceros, 9 dino30, 10 Chaetoceros_didymus_flagellate, 11 Guinardia_delicatula, 12 Rhizosolenia.",
            "Sağdaki hata grafiği en sık 7 karışmayı IA³ / AdaLoRA olarak veriyor: dino30 → Thalassiosira 16 / 15; Leptocylindrus → Rhizosolenia 14 / 8; Leptocylindrus → Cerataulina 8 / 10; Thalassiosira → dino30 9 / 7; Rhizosolenia → Leptocylindrus 10 / 5; Leptocylindrus → Guinardia_delicatula 7 / 7; dino30 → Prorocentrum 9 / 3. Tek kötüleşen çift Leptocylindrus → Cerataulina.",
            "Sınıf bazlı en zayıf: Leptocylindrus — IA³ precision 0,8760, recall 0,7533, F1 0,8100; AdaLoRA precision 0,9185, recall 0,8267, F1 0,8702. Rhizosolenia F1 0,8784 → 0,9369; dino30 0,8772 → 0,9003; Thalassiosira 0,8954 → 0,9121.",
            "Hata deseni ince filamentli sınıflar (Leptocylindrus, Rhizosolenia, Cerataulina, Guinardia_delicatula) ve dino30 ↔ Thalassiosira çifti arasında yoğunlaşıyor. Tam tablolar results/tables/classification_report_*.csv ve error_analysis_*.csv dosyalarında.",
            "Grad-CAM (rapor/ek görseller): son blok blocks[-1].norm1 çıktısı üzerinden; modelin baktığı bölgeye dair ipucu verir, nedensellik kanıtı değildir. results/figures/gradcam_ia3.png ve gradcam_adalora.png.",
            "İyileştirme önerileri: (1) IA³’yü 20 epoch’a tamamlayıp eşit bütçe ve LR taraması; (2) EVA-02 için CLIP mean/std ile yeniden eğitim; (3) zor sınıflara hedefli veri/çözünürlük/augmentasyon; (4) çoklu seed, grup-bazlı split, dış doğrulama, full FT ve sabit ranklı LoRA baseline.",
            "Kaynaklar: results/figures/confusion_side_by_side.png, results/figures/error_patterns.png, results/figures/class_f1_comparison.png, results/metrics/*_test.json.",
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
        slide_09_errors,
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
        expected_pics = {3: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 2}
        if idx in expected_pics and len(pictures) < expected_pics[idx]:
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
        "online veri augmentasyonu",
        "gradient augmentation",
        "Efron & Tibshirani (1993)",
        "Dietterich (1998)",
        "McNemar (1947)",
        "katman bazlı rank",
        "768 = 12 baş × 64",
        "Her token için 768",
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
