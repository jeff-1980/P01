"""Generate v3.0 Fig. 1 Hero Overview (180 x 112 mm) satisfying natcomm-craft & cns-paper-craft
#0 Fig. 1 Hard Gate:
  - Panel a: 4-column Paradigm Contrast Strip -> translucent funnel
  - Panel b: Three-Layer Evidence Architecture (Literature Audit -> GPU Homogenization/TO -> Explicit FE)
  - Panel c: REAL quantitative horizontal diverging bar chart of claimed vs equal-mass SEA changes
             across all four explicit-dynamic replications (K9, K4, B1 snail/spider/grass2 vs bamboo/wavy, K2 EC4),
             directly proving how unmatched baselines invert rankings while isolating genuine gains.

Outputs Fig1_hero_overview_v3.{pdf,svg,png} (600 DPI PNG + vector PDF/SVG).
Preserves all earlier Fig1..Fig5 files untouched.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle

OUT_DIR = Path(r"C:\Users\ThinkPad\claude_project\r42_s5_figures")
MM_TO_IN = 1.0 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

BLUE = "#0072B2"
CYAN = "#56B4E9"
ORANGE = "#D55E00"
GREEN = "#009E73"
RED = "#C0392B"
SLATE = "#2C3E50"


def add_rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#222933", lw=0.75, r=1.8, ls="-", zorder=2, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def add_arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.05, ls="-", ms=8.0, zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def make_fig1_hero_v3():
    W, H = 180.0, 112.0
    fig = plt.figure(figsize=(W * MM_TO_IN, H * MM_TO_IN))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, facecolor="#FFFFFF", edgecolor="none", zorder=0))

    # -----------------------------------------------------------------
    # PANEL a: Paradigm Contrast Strip (top, y = 70 .. 110 mm)
    # -----------------------------------------------------------------
    add_rbox(ax, 1.5, 70.0, 177.0, 40.5, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(3.5, 108.5, "a", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(8.0, 108.3, "Why claimed mechanical gains fail replication vs. our three-layer audit",
            fontsize=7.8, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    cols = [
        {
            "title": "Omitted conventions",
            "sub": "TPMS type, density rule,\ncontact gap unstated",
            "tag": "1.36–6.57× stiffness gap",
            "tag_fc": "#FCE8E6",
            "tag_tc": "#991B1B",
        },
        {
            "title": "Unmatched baselines",
            "sub": "Lighter reference or\npost-densification stroke",
            "tag": "Up to −27.9% reversal",
            "tag_fc": "#FCE8E6",
            "tag_tc": "#991B1B",
        },
        {
            "title": "Missing artifacts",
            "sub": "FE version (61.8%) &\nCAD/FE repos (93.4%) absent",
            "tag": "5.9% L2 reproducible",
            "tag_fc": "#FEF3C7",
            "tag_tc": "#92400E",
        },
        {
            "title": "This study (3-layer audit)",
            "sub": "Preregistered audit + GPU-TO\n+ equal-mass explicit FE",
            "tag": "Separates artifact vs. gain",
            "tag_fc": "#DBEAFE",
            "tag_tc": "#1E40AF",
        },
    ]

    x0 = 3.5
    col_w = 173.0 / 4.0
    for i, col in enumerate(cols):
        cx = x0 + i * col_w
        mid = cx + col_w / 2.0
        is_ours = (i == 3)

        if is_ours:
            add_rbox(ax, cx + 1.0, 71.5, col_w - 2.0, 32.5, fc="#EEF4FB", ec="#3B82F6", lw=0.85, r=1.8, zorder=2)
        if i > 0:
            ax.plot([cx, cx], [72.0, 103.5], color="#94A3B8", lw=0.65, ls=(0, (3, 2.5)), zorder=2)

        ax.text(mid, 102.2, col["title"], fontsize=7.2, fontweight="bold",
                ha="center", va="top", color="#1E3A8A" if is_ours else "#111827", zorder=4)
        ax.text(mid, 96.8, col["sub"], fontsize=6.2, ha="center", va="top",
                color="#374151", linespacing=1.28, zorder=4)

        if i == 0:
            add_rbox(ax, mid - 15.5, 80.2, 13.0, 6.2, fc="#FFFFFF", ec=BLUE, lw=0.7, r=1.0, zorder=3)
            ax.text(mid - 9.0, 83.3, "Sheet", fontsize=5.8, fontweight="bold", ha="center", va="center", color=BLUE, zorder=4)
            ax.text(mid, 83.3, "≠", fontsize=8.0, fontweight="bold", ha="center", va="center", color=RED, zorder=4)
            add_rbox(ax, mid + 2.5, 80.2, 13.0, 6.2, fc="#FFFFFF", ec=ORANGE, lw=0.7, r=1.0, zorder=3)
            ax.text(mid + 9.0, 83.3, "Skeletal", fontsize=5.8, fontweight="bold", ha="center", va="center", color=ORANGE, zorder=4)
        elif i == 1:
            ax.add_patch(Rectangle((mid - 13.5, 80.5), 11.0, 5.8, fc="#94A3B8", ec="#475569", lw=0.6, zorder=3))
            ax.text(mid - 8.0, 83.4, "Claimed", fontsize=5.6, ha="center", va="center", color="#FFFFFF", fontweight="bold", zorder=4)
            add_arrow(ax, mid - 2.0, 83.4, mid + 2.5, 83.4, color=RED, lw=0.95, ms=7, zorder=4)
            ax.add_patch(Rectangle((mid + 3.0, 80.5), 11.5, 5.8, fc="#FEE2E2", ec=RED, lw=0.7, zorder=3))
            ax.text(mid + 8.75, 83.4, "Equal-m", fontsize=5.6, ha="center", va="center", color=RED, fontweight="bold", zorder=4)
        elif i == 2:
            bh = [6.2, 1.5, 1.3]
            bl = ["L1", "L3", "L2"]
            bc = [BLUE, CYAN, ORANGE]
            for j in range(3):
                bx = mid - 12.0 + j * 9.0
                ax.add_patch(Rectangle((bx, 80.5), 6.0, bh[j], fc=bc[j], ec="none", alpha=0.88, zorder=3))
                ax.text(bx + 3.0, 79.8, bl[j], fontsize=5.4, ha="center", va="top", color="#374151", zorder=4)
            ax.plot([mid - 13.0, mid + 13.5], [80.5, 80.5], color="#475569", lw=0.6, zorder=3)
        else:
            for j, (lbl, ec_) in enumerate([("Audit", BLUE), ("GPU-TO", "#C79A3B"), ("FE", GREEN)]):
                bx = mid - 18.0 + j * 13.2
                add_rbox(ax, bx, 80.2, 10.2, 6.2, fc="#FFFFFF", ec=ec_, lw=0.75, r=1.0, zorder=3)
                ax.text(bx + 5.1, 83.3, lbl, fontsize=5.6, fontweight="bold", ha="center", va="center", color="#111827", zorder=4)
                if j < 2:
                    add_arrow(ax, bx + 10.3, 83.3, bx + 13.0, 83.3, color=SLATE, lw=0.8, ms=6, zorder=4)

        add_rbox(ax, mid - 18.5, 72.8, 37.0, 5.2, fc=col["tag_fc"], ec="none", lw=0, r=1.3, zorder=3)
        ax.text(mid, 75.4, col["tag"], fontsize=5.9, fontweight="bold", ha="center", va="center", color=col["tag_tc"], zorder=4)

    # Translucent funnel connector
    funnel = Polygon(
        [(134.5, 70.0), (177.0, 70.0), (146.0, 62.2), (34.0, 62.2)],
        closed=True, facecolor="#DBEAFE", edgecolor="none", alpha=0.55, zorder=1
    )
    ax.add_patch(funnel)
    add_arrow(ax, 90.0, 69.5, 90.0, 62.6, color="#3B82F6", lw=1.1, ms=8.5, zorder=3)

    # -----------------------------------------------------------------
    # PANEL b: Three-Layer Evidence Workflow (bottom-left, x = 1.5..112.5, y = 1.5..61.8)
    # -----------------------------------------------------------------
    add_rbox(ax, 1.5, 1.5, 111.0, 60.3, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(3.5, 60.2, "b", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(8.0, 60.0, "Three-layer evidence architecture (audit, homogenization, & explicit FE)",
            fontsize=7.5, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    layers = [
        {
            "x": 3.3, "w": 33.4, "fc": "#EEF4FB", "ec": "#6B93C4", "hdr_c": "#1E3A8A",
            "title": "Layer 1: Literature Audit",
            "fig": "Fig. 2 · Tables S3–S5",
            "boxes": [
                ("241 OA lattice papers", "177 PDF + 64 Europe PMC XML"),
                ("12-item frozen codebook", "3-LLM majority + PyMuPDF"),
                ("40-paper blind human gold", "93.3% match; κ = 0.70–0.96"),
            ],
        },
        {
            "x": 40.3, "w": 33.4, "fc": "#FEF6E2", "ec": "#C79A3B", "hdr_c": "#92400E",
            "title": "Layer 2: GPU Homogenization",
            "fig": "Figs. 3–4 · Table S1",
            "boxes": [
                ("5 TPMS families (float64)", r"$64^3$–$128^3$ voxel FE; $C_{11}, C_{12}, C_{44}$"),
                ("Convention & percolation", "Sheet vs. skeletal; thin-wall"),
                ("64³ Heaviside GPU-TO", r"91–93% $E_{\mathrm{HS}}$; $K \approx 98.5\%\,K_{\mathrm{HS}}$"),
            ],
        },
        {
            "x": 77.3, "w": 33.4, "fc": "#FDF0EA", "ec": "#C97A5B", "hdr_c": "#9A3412",
            "title": "Layer 3: Explicit Dynamics",
            "fig": "Figs. 5–6 · Table S2",
            "boxes": [
                ("4 bio-inspired crash studies", "K9, K4, K2 tubes; B1 honeycombs"),
                ("OpenCourant equal-mass FE", r"Avalle $\delta_d$, Igap=3, refEQ match"),
                ("30-pt LHS & mesh check", r"Simple-tube baseline; $h = 0.5$ mm"),
            ],
        },
    ]

    for idx, lay in enumerate(layers):
        lx, lw_ = lay["x"], lay["w"]
        add_rbox(ax, lx, 3.8, lw_, 50.8, fc=lay["fc"], ec=lay["ec"], lw=0.8, r=1.8, zorder=2)
        ax.text(lx + lw_ / 2, 53.0, lay["title"], fontsize=6.7, fontweight="bold",
                ha="center", va="top", color=lay["hdr_c"], zorder=4)
        ax.text(lx + lw_ / 2, 48.6, lay["fig"], fontsize=5.7,
                ha="center", va="top", color="#4B5563", zorder=4)

        for bi, (b_main, b_sub) in enumerate(lay["boxes"]):
            by = 33.8 - bi * 13.8
            add_rbox(ax, lx + 1.8, by, lw_ - 3.6, 11.2, fc="#FFFFFF", ec="#475569", lw=0.65, r=1.3, zorder=3)
            ax.text(lx + lw_ / 2, by + 7.5, b_main, fontsize=5.95, fontweight="bold",
                    ha="center", va="center", color="#111827", zorder=4)
            ax.text(lx + lw_ / 2, by + 3.2, b_sub, fontsize=5.2,
                    ha="center", va="center", color="#4B5563", zorder=4)

        if idx < 2:
            add_arrow(ax, lx + lw_ + 0.3, 29.2, lx + lw_ + 3.3, 29.2, color=SLATE, lw=1.05, ms=7.2, zorder=5)

    # Arrow from Panel b into Panel c
    add_arrow(ax, 112.6, 29.2, 114.9, 29.2, color=SLATE, lw=1.05, ms=7.2, zorder=5)

    # -----------------------------------------------------------------
    # PANEL c: REAL Quantitative Headline Chart (bottom-right, x = 115..178.5, y = 1.5..61.8)
    # -----------------------------------------------------------------
    add_rbox(ax, 115.0, 1.5, 63.5, 60.3, fc="#FFFFFF", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(117.0, 60.2, "c", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(121.2, 60.0, "Claimed vs. equal-mass SEA gain (%)",
            fontsize=7.3, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    # Embed a real Matplotlib inset axes inside Panel c (exact fractional coordinates of figure)
    # Panel c inner bounds: x = 132..176 mm, y = 14..54 mm
    ax_c = fig.add_axes([133.5 / W, 15.5 / H, 42.5 / W, 33.0 / H])
    ax_c.set_facecolor("none")

    # Exact verified numbers from exported CSVs (b1_equal_mass_comparison.csv, k2opt_summary_h0.5.csv, Table S2):
    # (label, paper_claimed_pct, equal_mass_fine_pct)
    cases = [
        ("B1 snail",    +21.7, -27.9),
        ("B1 spider",   +29.4, -12.0),
        ("K4 bamboo",   +26.9, -11.3),
        ("B1 grass2",   +40.2,  -8.3),
        ("K9 conical",   +8.6,  -3.5),
        ("B1 bamboo",   +26.9, +11.4),
        ("K2 EC4",      +68.5, +18.8),
        ("B1 wavy",     +23.7, +31.4),
    ]
    labels = [c[0] for c in cases]
    claimed = np.array([c[1] for c in cases])
    equalm = np.array([c[2] for c in cases])
    y_pos = np.arange(len(cases))

    # Shaded reversal region (x < 0)
    ax_c.axvspan(-36, 0, color="#FEE2E2", alpha=0.45, zorder=0)
    ax_c.axvline(0, color="#111827", lw=0.75, zorder=2)

    # Connecting arrows/segments from claimed to equal-mass
    for yi, cl, eq in zip(y_pos, claimed, equalm):
        col_line = RED if eq < 0 else GREEN
        ax_c.plot([cl, eq], [yi, yi], color=col_line, lw=1.0, alpha=0.85, zorder=2)

    # Claimed (gray hollow/filled squares) vs Equal-mass (red/green circles)
    ax_c.scatter(claimed, y_pos, marker="s", s=14, facecolor="#94A3B8", edgecolor="#475569",
                 lw=0.5, label="Paper claimed", zorder=3)
    neg_mask = equalm < 0
    ax_c.scatter(equalm[neg_mask], y_pos[neg_mask], marker="o", s=18, facecolor=RED, edgecolor="#FFFFFF",
                 lw=0.4, label="Equal-mass reversal", zorder=4)
    ax_c.scatter(equalm[~neg_mask], y_pos[~neg_mask], marker="o", s=18, facecolor=GREEN, edgecolor="#FFFFFF",
                 lw=0.4, label="Verified gain", zorder=4)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels, fontsize=5.7, color="#111827")
    ax_c.set_xlim(-35, 74)
    ax_c.set_xticks([-30, 0, 30, 60])
    ax_c.tick_params(axis="x", labelsize=5.7, pad=1.5)
    ax_c.tick_params(axis="y", length=2.0, pad=2.0)
    ax_c.set_xlabel("SEA change vs. baseline (%)", fontsize=6.0, labelpad=1.5, color="#111827")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.spines["left"].set_linewidth(0.6)
    ax_c.spines["bottom"].set_linewidth(0.6)
    ax_c.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.44, 1.21),
        ncol=2, fontsize=5.1, handletextpad=0.25, columnspacing=0.6, borderaxespad=0,
    )

    # Bottom actionable checklist banner inside Panel c
    add_rbox(ax, 117.5, 3.2, 58.5, 5.6, fc="#1E293B", ec="none", lw=0, r=1.3, zorder=3)
    ax.text(146.75, 6.0, "6-item Minimal Reproducibility Checklist (Table 1)",
            fontsize=5.7, fontweight="bold", ha="center", va="center", color="#FFFFFF", zorder=4)

    for ext in ("pdf", "svg"):
        fig.savefig(OUT_DIR / f"Fig1_hero_overview_v3.{ext}")
    fig.savefig(OUT_DIR / "Fig1_hero_overview_v3.png", dpi=600)
    plt.close(fig)
    print("Saved Fig1_hero_overview_v3.{pdf,svg,png}")


if __name__ == "__main__":
    make_fig1_hero_v3()
