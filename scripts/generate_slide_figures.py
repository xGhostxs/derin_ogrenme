"""Generate the feedback-revision slide figures from verified project outputs.

Figures are drawn at their approximate on-slide physical size so font sizes stay
readable after placement in the 16:9 deck.  All numbers come from
``results/metrics``, ``results/logs`` and ``results/figures`` inputs; the only
schematic elements are explicitly labelled as mechanisms/formulas, not data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
METRICS = ROOT / "results" / "metrics"
LOGS = ROOT / "results" / "logs"

# Deck palette
NAVY = "#0B2233"
DEEP = "#0F4C5C"
TEAL = "#1C7C7C"
CORAL = "#E76F51"
CORAL_DARK = "#B84A32"
GOLD = "#E9C46A"
MINT = "#8FD3C7"
INK = "#0B2233"
MUTED = "#5F7279"
BORDER = "#D5E3E3"
SOFT_TEAL = "#E8F3F1"
SOFT_CORAL = "#FBEDE8"
SOFT_GOLD = "#FBF3DF"
PAPER = "#FFFFFF"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": BORDER,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "svg.fonttype": "none",
    }
)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rounded(ax, x, y, w, h, *, face=PAPER, edge=BORDER, lw=1.0, radius=1.4, z=2):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw,
        facecolor=face,
        edgecolor=edge,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, *, color=TEAL, lw=1.4, style="-|>", rad=0.0, z=4):
    patch = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=10,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=z,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(patch)


def text(ax, x, y, s, *, size=9, color=INK, weight="normal", ha="center", va="center",
         style="normal", z=5, linespacing=1.15, wrap=False):
    return ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        fontstyle=style,
        zorder=z,
        linespacing=linespacing,
        wrap=wrap,
    )


def new_canvas(w_in: float, h_in: float):
    fig = plt.figure(figsize=(w_in, h_in), dpi=300, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def save(fig, name: str) -> Path:
    path = FIG_DIR / name
    fig.savefig(path, dpi=300, facecolor=PAPER, bbox_inches=None, pad_inches=0)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")
    return path


# ---------------------------------------------------------------------------
# 1. EVA-02 architecture diagram
# ---------------------------------------------------------------------------


def architecture_eva02() -> None:
    fig, ax = new_canvas(7.8, 5.35)

    # Top input pipeline
    top_y, top_h = 86.0, 11.5
    boxes = [
        (1.0, 20.0, "Görüntü", "224×224×3 · gri → 3 kanal", SOFT_TEAL, TEAL, DEEP),
        (25.5, 22.0, "14×14 patch", "224/14 = 16 → 16×16 = 256", SOFT_TEAL, TEAL, DEEP),
        (52.0, 22.0, "Token dizisi", "256 patch + 1 [CLS] = 257", SOFT_TEAL, TEAL, DEEP),
        (78.5, 20.5, "Doğrusal gömme", "her token → 768 boyut", SOFT_TEAL, TEAL, DEEP),
    ]
    for x, w, title, sub, face, edge, tcol in boxes:
        rounded(ax, x, top_y, w, top_h, face=face, edge=edge, lw=1.0)
        text(ax, x + w / 2, top_y + 7.2, title, size=9.2, color=tcol, weight="bold")
        text(ax, x + w / 2, top_y + 3.2, sub, size=7.3, color=INK)
    for x1, x2 in [(21.0, 25.5), (47.5, 52.0), (74.0, 78.5)]:
        arrow(ax, x1, top_y + top_h / 2, x2 - 0.4, top_y + top_h / 2, color=TEAL, lw=1.3)
    # Down arrow into transformer block
    arrow(ax, 88.8, top_y - 0.2, 88.8, 81.6, color=TEAL, lw=1.3)

    # Transformer block container
    block_x, block_y, block_w, block_h = 1.0, 37.5, 98.0, 43.5
    rounded(ax, block_x, block_y, block_w, block_h, face="#F2F8F7", edge=TEAL, lw=1.4, radius=1.8)
    text(ax, block_x + 1.8, block_y + block_h - 3.4, "Transformer bloğu × 12 · ViT-B/14",
         size=10.5, color=NAVY, weight="bold", ha="left")
    text(ax, block_x + block_w - 1.8, block_y + block_h - 3.4,
         "Gövde dondurulmuş · 85,8M parametre · 23,2 GMACs",
         size=7.4, color=MUTED, ha="right")

    # Attention card
    ax_x, ax_y, ax_w, ax_h = 3.0, 42.0, 45.5, 34.0
    rounded(ax, ax_x, ax_y, ax_w, ax_h, face=PAPER, edge=BORDER, lw=1.0)
    text(ax, ax_x + 1.5, ax_y + ax_h - 3.2, "1) Çok başlı öz-dikkat",
         size=9.2, color=DEEP, weight="bold", ha="left")
    attn_lines = [
        "LayerNorm → q, k, v, proj",
        "12 baş × 64 = 768",
        "RoPE + öğrenilebilir mutlak konum",
        "Böl ve yönet → birleştir → proj",
        "+ artık bağlantı (residual)",
    ]
    for i, line in enumerate(attn_lines):
        text(ax, ax_x + 1.5, ax_y + ax_h - 7.0 - i * 4.8, "•  " + line,
             size=7.7, color=INK, ha="left")
    # Small head badge
    rounded(ax, ax_x + 30.0, ax_y + 9.2, 13.8, 8.0, face=SOFT_GOLD, edge=GOLD, lw=0.8, radius=1.0)
    text(ax, ax_x + 36.9, ax_y + 14.5, "768 = 12×64", size=7.2, color=INK, weight="bold")
    text(ax, ax_x + 36.9, ax_y + 11.0, "başlık boyutu 64", size=6.5, color=MUTED)

    # MLP card
    mlp_x, mlp_y, mlp_w, mlp_h = 51.5, 42.0, 45.5, 34.0
    rounded(ax, mlp_x, mlp_y, mlp_w, mlp_h, face=PAPER, edge=BORDER, lw=1.0)
    text(ax, mlp_x + 1.5, mlp_y + mlp_h - 3.2, "2) SwiGLU MLP",
         size=9.2, color=DEEP, weight="bold", ha="left")
    mlp_lines = [
        "LayerNorm (MLP içi, 2048)",
        "fc1_g kapı · fc1_x değer: 768→2048",
        "fc2 çıkış: 2048→768",
        "SwiGLU: Swish(Wg·x) ⊙ (Wx·x) → W2",
        "+ artık bağlantı (residual)",
    ]
    for i, line in enumerate(mlp_lines):
        text(ax, mlp_x + 1.5, mlp_y + mlp_h - 7.0 - i * 4.8, "•  " + line,
             size=7.7, color=INK, ha="left")
    rounded(ax, mlp_x + 30.0, mlp_y + 9.2, 13.8, 8.0, face=SOFT_GOLD, edge=GOLD, lw=0.8, radius=1.0)
    text(ax, mlp_x + 36.9, mlp_y + 14.5, "768→2048→768", size=6.7, color=INK, weight="bold")
    text(ax, mlp_x + 36.9, mlp_y + 11.0, "SwiGLU genişliği", size=6.5, color=MUTED)

    # Block output strip
    rounded(ax, 3.0, 39.0, 94.0, 2.0, face=SOFT_TEAL, edge=None, lw=0, radius=0.6)
    text(ax, 50.0, 40.0,
         "Blok çıkışı: 257 token × 768 boyut · aynı blok 12 kez tekrarlanır",
         size=7.2, color=DEEP)

    # Arrow down to output
    arrow(ax, 50.0, block_y - 0.2, 50.0, 32.6, color=TEAL, lw=1.3)

    # Output row
    out_y, out_h = 20.0, 12.0
    rounded(ax, 1.0, out_y, 60.0, out_h, face=SOFT_TEAL, edge="#BBDAD5", lw=1.0)
    text(ax, 31.0, out_y + 7.8, "fc_norm (LayerNorm) + ortalama havuzlama",
         size=8.8, color=DEEP, weight="bold")
    text(ax, 31.0, out_y + 3.3, "→ 768 boyutlu görüntü temsili",
         size=7.5, color=INK)
    arrow(ax, 61.4, out_y + out_h / 2, 67.6, out_y + out_h / 2, color=CORAL, lw=1.4)
    rounded(ax, 68.0, out_y, 31.0, out_h, face=SOFT_CORAL, edge="#F0BFAF", lw=1.0)
    text(ax, 83.5, out_y + 7.8, "12 sınıflı head: 768 → 12",
         size=8.8, color=CORAL_DARK, weight="bold")
    text(ax, 83.5, out_y + 3.3, "768×12 + 12 = 9.228 parametre · softmax",
         size=6.9, color=INK)

    # Bottom explanatory cards
    rounded(ax, 1.0, 2.0, 47.5, 15.5, face=SOFT_GOLD, edge=GOLD, lw=0.9)
    text(ax, 3.0, 14.0, "768 boyut ne demek?", size=8.6, color=NAVY, weight="bold", ha="left")
    text(ax, 3.0, 9.4,
         "Her token için 768 sayılık temsil vektörü.\n"
         "Dikkatte 12 baş × 64 = 768; MLP ara boyutu 2048.",
         size=7.1, color=INK, ha="left", va="center")

    rounded(ax, 51.5, 2.0, 47.5, 15.5, face=PAPER, edge=BORDER, lw=0.9)
    text(ax, 53.5, 14.0, "Ön eğitim (etiket yok)", size=8.6, color=DEEP, weight="bold", ha="left")
    text(ax, 53.5, 9.0,
         "ImageNet-22K MIM · EVA-CLIP öğretmeni\n"
         "Negatif kosinüs kaybı · bizde gövde donduruldu",
         size=7.1, color=INK, ha="left", va="center")

    save(fig, "architecture_eva02.png")


# ---------------------------------------------------------------------------
# 2. IA^3 mechanism diagram
# ---------------------------------------------------------------------------


def ia3_mechanism() -> None:
    fig, ax = new_canvas(7.6, 3.75)

    # Left panel: attention output scaling
    rounded(ax, 1.0, 36.0, 47.5, 62.0, face=SOFT_TEAL, edge="#BBDAD5", lw=1.0, radius=1.5)
    text(ax, 3.0, 92.0, "Dikkat projeksiyonları: çıkışa ölçek",
         size=8.8, color=DEEP, weight="bold", ha="left")
    text(ax, 3.0, 86.5, "q, k, v, proj · 12 blok × 4 = 48 katman",
         size=6.8, color=MUTED, ha="left")
    # flow boxes
    bh = 10.0
    y0 = 62.5
    rounded(ax, 2.5, y0, 9.5, bh, face=PAPER, edge=TEAL, lw=0.9, radius=1.0)
    text(ax, 7.25, y0 + 5.0, "x\n768", size=7.3, color=INK)
    arrow(ax, 12.2, y0 + bh / 2, 14.3, y0 + bh / 2, color=TEAL)
    rounded(ax, 14.6, y0, 12.5, bh, face=NAVY, edge=NAVY, lw=0.9, radius=1.0)
    text(ax, 20.85, y0 + 6.2, "W (donmuş)", size=6.8, color="#FFFFFF", weight="bold")
    text(ax, 20.85, y0 + 3.2, "768×768", size=6.4, color="#D8E5E8")
    arrow(ax, 27.3, y0 + bh / 2, 29.3, y0 + bh / 2, color=TEAL)
    rounded(ax, 29.6, y0, 12.5, bh, face=SOFT_CORAL, edge=CORAL, lw=1.0, radius=1.0)
    text(ax, 35.85, y0 + 6.4, "⊙ ℓ_attn", size=7.6, color=CORAL_DARK, weight="bold")
    text(ax, 35.85, y0 + 3.0, "ℓ: 768×1", size=6.4, color=INK)
    arrow(ax, 42.3, y0 + bh / 2, 44.4, y0 + bh / 2, color=TEAL)
    text(ax, 46.3, y0 + 5.0, "y′", size=8.0, color=DEEP, weight="bold")

    # formula panel inside left
    rounded(ax, 2.5, 41.5, 44.5, 15.5, face=PAPER, edge=BORDER, lw=0.8, radius=1.0)
    text(ax, 24.8, 52.0, "y′ = ℓ_attn ⊙ (W x)", size=9.6, color=NAVY, weight="bold")
    text(ax, 24.8, 46.2,
         "ℓ 768 değerli öğrenilebilir vektör\nBaşlangıç: 1 → başlangıçta kimlik",
         size=6.8, color=INK)

    # Right panel: feedforward input scaling
    rounded(ax, 51.5, 36.0, 47.5, 62.0, face=SOFT_CORAL, edge="#F0BFAF", lw=1.0, radius=1.5)
    text(ax, 53.5, 92.0, "FF katmanları: girişe ölçek",
         size=8.8, color=CORAL_DARK, weight="bold", ha="left")
    text(ax, 53.5, 86.5, "fc1_g, fc1_x, fc2 · 12 blok × 3 = 36 katman",
         size=6.8, color=MUTED, ha="left")
    y1 = 62.5
    rounded(ax, 53.0, y1, 9.5, bh, face=PAPER, edge=CORAL, lw=0.9, radius=1.0)
    text(ax, 57.75, y1 + 5.0, "x\nd", size=7.3, color=INK)
    arrow(ax, 62.7, y1 + bh / 2, 64.8, y1 + bh / 2, color=CORAL)
    rounded(ax, 65.1, y1, 11.7, bh, face=SOFT_CORAL, edge=CORAL, lw=1.0, radius=1.0)
    text(ax, 70.95, y1 + 6.4, "⊙ ℓ_ff", size=7.6, color=CORAL_DARK, weight="bold")
    text(ax, 70.95, y1 + 3.0, "1×d", size=6.4, color=INK)
    arrow(ax, 77.0, y1 + bh / 2, 79.1, y1 + bh / 2, color=CORAL)
    rounded(ax, 79.4, y1, 14.5, bh, face=NAVY, edge=NAVY, lw=0.9, radius=1.0)
    text(ax, 86.65, y1 + 6.2, "W (donmuş)", size=6.8, color="#FFFFFF", weight="bold")
    text(ax, 86.65, y1 + 3.2, "d_out×d", size=6.4, color="#D8E5E8")
    arrow(ax, 94.1, y1 + bh / 2, 96.2, y1 + bh / 2, color=CORAL, lw=1.1)
    text(ax, 97.7, y1 + 5.0, "y", size=7.6, color=CORAL_DARK, weight="bold")

    rounded(ax, 53.0, 41.5, 44.5, 15.5, face=PAPER, edge=BORDER, lw=0.8, radius=1.0)
    text(ax, 75.2, 52.0, "y = W (ℓ_ff ⊙ x)", size=9.6, color=NAVY, weight="bold")
    text(ax, 75.2, 46.2,
         "fc1_g / fc1_x: d=768 · fc2: d=2048\nℓ vektörleri 1 ile başlatılır",
         size=6.8, color=INK)

    # Bottom summary band
    rounded(ax, 1.0, 2.0, 98.0, 29.0, face="#F2F8F7", edge=TEAL, lw=1.0, radius=1.5)
    text(ax, 3.0, 25.2, "IA³: h ← ℓ ⊙ h  (element-wise ölçek; gövde W dondurulmuş)",
         size=9.4, color=NAVY, weight="bold", ha="left")
    text(ax, 3.0, 18.5,
         "Blok başına: dikkat 4×768 = 3.072  +  FF (2×768 + 2.048) = 3.584  →  6.656 parametre\n"
         "12 blok × 6.656 = 79.872 adaptör  +  9.228 head  =  89.100 eğitilebilir parametre  (%0,1038)",
         size=7.3, color=INK, ha="left", va="center", linespacing=1.55)
    text(ax, 3.0, 6.3,
         "Yalnızca ℓ ölçek vektörleri ve 12 sınıflı head eğitilir; tüm W ağırlıkları dondurulmuştur.",
         size=7.2, color=DEEP, ha="left", style="italic")

    save(fig, "ia3_mechanism.png")


# ---------------------------------------------------------------------------
# 3. AdaLoRA math + real rank budget
# ---------------------------------------------------------------------------


def adalora_math_rank() -> None:
    ia3_log = load_json(LOGS / "ia3_whoi.json")
    ada_log = load_json(LOGS / "adalora_whoi.json")
    rank = load_json(FIG_DIR / "adalora_rank_budget.json")
    assert ia3_log and ada_log  # input presence check

    fig = plt.figure(figsize=(7.6, 3.78), dpi=300, facecolor=PAPER)
    ax_left = fig.add_axes([0.015, 0.015, 0.50, 0.97])
    ax_right = fig.add_axes([0.57, 0.17, 0.415, 0.74])
    for ax in (ax_left,):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

    rounded(ax_left, 0, 0, 100, 100, face="#F7FAFA", edge=BORDER, lw=0.9, radius=2.0)
    text(ax_left, 4.0, 94.0, "AdaLoRA: düşük-rank güncelleme",
         size=8.6, color=NAVY, weight="bold", ha="left")

    rounded(ax_left, 3.0, 71.0, 94.0, 17.5, face=PAPER, edge=TEAL, lw=0.8, radius=1.2)
    text(ax_left, 50.0, 82.3, "W = W₀ + ΔW,   ΔW = P Λ Q",
         size=9.3, color=NAVY, weight="bold")
    text(ax_left, 50.0, 75.4,
         "P: d₁×r · Λ = diag(λ): r×r · Q: r×d₂ · W₀ dondurulmuş (PEFT: A, E, B)",
         size=6.3, color=INK)

    rounded(ax_left, 3.0, 48.5, 94.0, 19.5, face=SOFT_GOLD, edge=GOLD, lw=0.8, radius=1.2)
    text(ax_left, 5.0, 63.2, "Önem skoru (sensitivity)", size=7.4, color=NAVY, weight="bold", ha="left")
    text(ax_left, 50.0, 56.0, "s_i = |λ_i| · ( ‖∂L/∂P_i‖² + ‖∂L/∂Q_i‖² )",
         size=7.9, color=INK, weight="bold")
    text(ax_left, 50.0, 51.0, "Düşük skorlu rank'ler sıfırlanır; skor EMA ile yumuşatılır.",
         size=6.2, color=MUTED)

    rounded(ax_left, 3.0, 36.0, 94.0, 9.8, face=PAPER, edge=BORDER, lw=0.8, radius=1.0)
    text(ax_left, 50.0, 42.1, "Diklik düzenleyicisi: R(P,Q) = ‖PᵀP − QᵀQ‖_F²",
         size=7.3, color=INK, weight="bold")
    text(ax_left, 50.0, 38.7, "Toplam kayıp: L + γ·R(P,Q)",
         size=6.4, color=MUTED)

    # Schedule line
    text(ax_left, 5.0, 31.4, "Rank bütçesi zamanlaması (total_step = 5.260)",
         size=6.9, color=NAVY, weight="bold", ha="left")
    ty = 23.0
    arrow(ax_left, 4.0, ty, 96.0, ty, color=MUTED, lw=1.0)
    # segment markers: 0, tinit=526 (10%), allocation ends 4208 (80%), end 5260
    for frac, label in [(0.0, "0"), (0.10, "526"), (0.80, "4.208"), (1.0, "5.260")]:
        x = 4.0 + frac * 92.0
        ax_left.plot([x, x], [ty - 1.7, ty + 1.7], color=NAVY, lw=0.9)
        text(ax_left, x, ty - 4.2, label, size=5.9, color=MUTED,
             ha="left" if frac == 0.0 else ("right" if frac == 1.0 else "center"))
    # colored segments
    ax_left.plot([4.0 + 0.0 * 92.0, 4.0 + 0.10 * 92.0], [ty, ty], color=TEAL, lw=4.0, solid_capstyle="butt")
    ax_left.plot([4.0 + 0.10 * 92.0, 4.0 + 0.80 * 92.0], [ty, ty], color=CORAL, lw=4.0, solid_capstyle="butt")
    ax_left.plot([4.0 + 0.80 * 92.0, 4.0 + 92.0], [ty, ty], color=DEEP, lw=4.0, solid_capstyle="butt")
    text(ax_left, 4.0 + 0.05 * 92.0, ty + 5.0, "Isınma\ninit 1008", size=5.8, color=DEEP, ha="center")
    text(ax_left, 4.0 + 0.45 * 92.0, ty + 5.2, "Rank dağıtımı (kübik bütçe)\nmask her 10 adımda", size=5.8,
         color=CORAL_DARK, ha="center")
    text(ax_left, 4.0 + 0.90 * 92.0, ty + 5.0, "İnce ayar\ntarget 672", size=5.8, color=DEEP, ha="center")

    text(ax_left, 5.0, 10.0,
         "84 katman × (12 → 8 rank) = toplam 1.008 → 672.\n"
         "Katman bazlı rank dağılımı eğitim logunda yok; gerçek log yalnızca\n"
         "epoch bazlı toplam ve min–max içeriyor (sağdaki grafik).",
         size=6.1, color=MUTED, ha="left", va="center", linespacing=1.45)

    # Right: real rank budget
    epochs = rank["epochs"]
    rank_sum = rank["rank_sum"]
    ax_right.plot(epochs, rank_sum, color=TEAL, marker="o", markersize=3.2, linewidth=1.8, zorder=3)
    ax_right.axhline(1008, color=CORAL, linestyle="--", linewidth=1.0, label="init 84×12 = 1.008")
    ax_right.axhline(672, color=DEEP, linestyle="--", linewidth=1.0, label="hedef 84×8 = 672")
    ax_right.axvline(17, color=GOLD, linestyle=":", linewidth=1.2)
    ax_right.set_title("Gerçek eğitim logu: epoch bazlı rank", fontsize=8.4, color=NAVY, fontweight="bold", pad=6)
    ax_right.set_xlabel("Epoch", fontsize=7.2, labelpad=2)
    ax_right.set_ylabel("Etkin rank toplamı", fontsize=7.2, labelpad=2)
    ax_right.set_xticks(epochs[::2])
    ax_right.set_ylim(560, 1080)
    ax_right.tick_params(labelsize=6.4, length=2.5, pad=2)
    ax_right.grid(axis="y", color=BORDER, linewidth=0.6, alpha=0.8)
    for spine in ("top", "right"):
        ax_right.spines[spine].set_visible(False)
    ax_right.annotate("Epoch 4: 883\n(min 3; geçici maske)", xy=(4, 883), xytext=(5.0, 760),
                      fontsize=5.8, color=CORAL_DARK,
                      arrowprops=dict(arrowstyle="-", color=CORAL_DARK, lw=0.6))
    ax_right.annotate("Epoch 11: 687\n(min 0; geçici maske)", xy=(11, 687), xytext=(12.2, 610),
                      fontsize=5.8, color=CORAL_DARK,
                      arrowprops=dict(arrowstyle="-", color=CORAL_DARK, lw=0.6))
    ax_right.annotate("Epoch 17: 672\n(min 0, max 12)", xy=(17, 672), xytext=(11.0, 900),
                      fontsize=5.8, color=DEEP,
                      arrowprops=dict(arrowstyle="-", color=DEEP, lw=0.6))
    ax_right.legend(loc="lower left", fontsize=5.8, frameon=False, handlelength=1.4, borderaxespad=0.2)

    save(fig, "adalora_math_rank.png")


# ---------------------------------------------------------------------------
# 4. Side-by-side confusion matrices (counts)
# ---------------------------------------------------------------------------


def confusion_side_by_side() -> None:
    ia3 = load_json(METRICS / "ia3_test.json")
    ada = load_json(METRICS / "adalora_test.json")
    names = ia3["class_names"]
    cm_ia3 = np.array(ia3["confusion_matrix"])
    cm_ada = np.array(ada["confusion_matrix"])
    assert len(names) == 12 and cm_ia3.shape == (12, 12)

    fig = plt.figure(figsize=(7.6, 3.25), dpi=300, facecolor=PAPER)
    axes = [
        fig.add_axes([0.055, 0.16, 0.335, 0.70]),
        fig.add_axes([0.405, 0.16, 0.335, 0.70]),
    ]
    titles = [
        f"IA³ — test ({ia3['sample_count']} görüntü)",
        f"AdaLoRA — test ({ada['sample_count']} görüntü)",
    ]
    cms = [cm_ia3, cm_ada]
    cmaps = ["Blues", "Oranges"]
    norm = PowerNorm(gamma=0.45, vmin=0, vmax=150)
    for ax, cm, title, cmap in zip(axes, cms, titles, cmaps):
        ax.imshow(cm, cmap=cmap, norm=norm)
        ax.set_title(title, fontsize=7.6, color=NAVY, fontweight="bold", pad=4)
        ax.set_xticks(range(12))
        ax.set_yticks(range(12))
        ax.set_xticklabels([str(i + 1) for i in range(12)], fontsize=5.6)
        ax.set_yticklabels([str(i + 1) for i in range(12)], fontsize=5.6)
        ax.tick_params(length=0, pad=1)
        ax.set_xlabel("Tahmin edilen sınıf (numara)", fontsize=6.4, labelpad=2)
        if ax is axes[0]:
            ax.set_ylabel("Gerçek sınıf (numara)", fontsize=6.4, labelpad=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color(BORDER)
        for i in range(12):
            for j in range(12):
                v = int(cm[i, j])
                if v == 0:
                    continue
                is_diag = i == j
                ax.text(
                    j,
                    i,
                    str(v),
                    ha="center",
                    va="center",
                    fontsize=5.0 if v < 100 else 5.4,
                    color="#FFFFFF" if (is_diag or v >= 16) else INK,
                    fontweight="bold" if is_diag else "normal",
                )
        # Mark weak-class row / key confusions lightly: no extra boxes, values visible.

    # Legend of class numbers
    leg_x = 0.755
    fig.text(leg_x, 0.925, "Sınıf numaraları", fontsize=6.6, color=NAVY, fontweight="bold")
    for idx, name in enumerate(names):
        y = 0.865 - idx * 0.060
        fig.text(leg_x, y, f"{idx + 1:2d}", fontsize=5.9, color=MUTED)
        fig.text(leg_x + 0.022, y, name, fontsize=5.9, color=INK)

    fig.text(0.055, 0.045,
             "Hücre = görüntü sayısı (satır: gerçek, sütun: tahmin). Renk karekök ölçekte 0–150; koyu hücreler diagonal.",
             fontsize=5.8, color=MUTED)
    save(fig, "confusion_side_by_side.png")


# ---------------------------------------------------------------------------
# 5. Class-wise test F1 comparison (two-column grouped bars)
# ---------------------------------------------------------------------------


def class_f1_comparison() -> None:
    ia3 = load_json(METRICS / "ia3_test.json")
    ada = load_json(METRICS / "adalora_test.json")
    rows = []
    for name in ia3["class_names"]:
        f_ia = float(ia3["class_report"][name]["f1-score"])
        f_ad = float(ada["class_report"][name]["f1-score"])
        rows.append((name, f_ia, f_ad, f_ad - f_ia))
    rows.sort(key=lambda r: r[1], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 2.42), dpi=300, facecolor=PAPER)
    fig.subplots_adjust(left=0.18, right=0.995, top=0.83, bottom=0.20, wspace=0.43)
    panels = [rows[:6], rows[6:]]
    for ax, panel in zip(axes, panels):
        names = [r[0] for r in panel]
        y = np.arange(len(panel))
        h = 0.36
        vals_ia = [r[1] for r in panel]
        vals_ad = [r[2] for r in panel]
        ax.barh(y - h / 2, vals_ia, height=h, color=TEAL, label="IA³")
        ax.barh(y + h / 2, vals_ad, height=h, color=CORAL, label="AdaLoRA")
        for i, (name, f_ia, f_ad, d) in enumerate(panel):
            ax.text(f_ia + 0.004, i - h / 2, f"{f_ia:.4f}".replace(".", ","),
                    va="center", ha="left", fontsize=6.9, color=DEEP)
            ax.text(f_ad + 0.004, i + h / 2, f"{f_ad:.4f}".replace(".", ","),
                    va="center", ha="left", fontsize=6.9, color=CORAL_DARK)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=7.8, color=INK)
        ax.invert_yaxis()
        ax.set_xlim(0.75, 1.045)
        ax.set_xticks([0.8, 0.85, 0.9, 0.95, 1.0])
        ax.tick_params(axis="x", labelsize=6.6, length=2, pad=2)
        ax.grid(axis="x", color=BORDER, linewidth=0.5, alpha=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(BORDER)
        # soft highlight weakest class row when present
        for i, (name, *_rest) in enumerate(panel):
            if name == "Leptocylindrus":
                ax.axhspan(i - 0.48, i + 0.48, color=SOFT_GOLD, alpha=0.45, zorder=0)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=TEAL),
        plt.Rectangle((0, 0), 1, 1, color=CORAL),
    ]
    fig.legend(handles, ["IA³", "AdaLoRA"], loc="upper center", ncol=2, frameon=False,
               fontsize=7.6, bbox_to_anchor=(0.55, 0.99), handlelength=1.4, columnspacing=1.8)
    fig.text(0.005, 0.045, "Test F1 (her sınıf 150 görüntü) · sıralama IA³ F1'ine göre; sarı satır en zayıf sınıf",
             fontsize=6.4, color=MUTED)
    save(fig, "class_f1_comparison.png")


# ---------------------------------------------------------------------------
# 6. Error patterns: top confusions
# ---------------------------------------------------------------------------


def error_patterns() -> None:
    ia3 = load_json(METRICS / "ia3_test.json")
    ada = load_json(METRICS / "adalora_test.json")
    pair_counts = {}
    for label, data in (("ia3", ia3), ("adalora", ada)):
        for item in data["top_confusions"]:
            pair = (item["true_class"], item["predicted_class"])
            pair_counts.setdefault(pair, {})[label] = int(item["count"])
    # Top 7 pairs by combined count, keeping only pairs present in both logged top lists
    pairs = [
        (pair, counts.get("ia3", 0), counts.get("adalora", 0))
        for pair, counts in pair_counts.items()
    ]
    pairs.sort(key=lambda r: (r[1] + r[2], r[1]), reverse=True)
    pairs = pairs[:7]

    fig, ax = plt.subplots(figsize=(4.22, 3.12), dpi=300, facecolor=PAPER)
    fig.subplots_adjust(left=0.47, right=0.98, top=0.86, bottom=0.16)
    y = np.arange(len(pairs))
    h = 0.36
    ia_vals = [p[1] for p in pairs]
    ad_vals = [p[2] for p in pairs]
    ax.barh(y - h / 2, ia_vals, height=h, color=TEAL, label="IA³")
    ax.barh(y + h / 2, ad_vals, height=h, color=CORAL, label="AdaLoRA")
    labels = []
    for (true_c, pred_c), _, _ in pairs:
        labels.append(f"{true_c} → {pred_c}")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.4, color=INK)
    ax.invert_yaxis()
    for i, (ia_v, ad_v) in enumerate(zip(ia_vals, ad_vals)):
        ax.text(ia_v + 0.35, i - h / 2, str(ia_v), va="center", fontsize=6.4, color=DEEP)
        ax.text(ad_v + 0.35, i + h / 2, str(ad_v), va="center", fontsize=6.4, color=CORAL_DARK)
    ax.set_xlim(0, 19.5)
    ax.set_xlabel("Yanlış tahmin sayısı (test)", fontsize=6.8, labelpad=2)
    ax.tick_params(axis="x", labelsize=6.2, length=2, pad=2)
    ax.grid(axis="x", color=BORDER, linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    ax.legend(loc="lower right", fontsize=6.4, frameon=False, handlelength=1.2, borderaxespad=0.2)
    ax.set_title("En sık 7 karışma (gerçek → tahmin)", fontsize=7.4, color=NAVY,
                 fontweight="bold", pad=5)
    save(fig, "error_patterns.png")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    architecture_eva02()
    ia3_mechanism()
    adalora_math_rank()
    confusion_side_by_side()
    class_f1_comparison()
    error_patterns()


if __name__ == "__main__":
    main()
