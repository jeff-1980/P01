"""Generate Fig. 1 (Study Overview & Three-Layer Audit Pipeline) and refreshed Fig. 2
(Preregistered Literature Audit with v2.2 PyMuPDF Remediation & 40-Paper Human Gold Standard)
strictly following cns-figure-layout-craft (180 mm width, Nature Portfolio lowercase bold a, b, c,
Arial/Helvetica, muted low-saturation container tints, open spines, 600 DPI PNG + vector PDF/SVG).

Preserves all original Fig1..Fig5 files untouched.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle

OUT_DIR = Path(r"C:\Users\ThinkPad\claude_project\r42_s5_figures")
DATA_DIR = Path(r"D:\audit_data\_baseline_r42_g3")

MM_TO_IN = 1.0 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Colorblind-safe Okabe-Ito + cns-figure-layout-craft semantic palette
BLUE = "#0072B2"
CYAN = "#56B4E9"
ORANGE = "#D55E00"
GREEN = "#009E73"
RED = "#C0392B"
SLATE = "#2C3E50"
MUTED = "#64748B"


def add_rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#222933", lw=0.8, r=1.8, ls="-", zorder=2, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def add_arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.1, ls="-", ms=8.5, zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


# =====================================================================
# FIGURE 1: Study Overview & Three-Layer Audit Pipeline (180 x 108 mm)
# =====================================================================
def make_fig1_overview():
    W, H = 180.0, 108.0
    fig = plt.figure(figsize=(W * MM_TO_IN, H * MM_TO_IN))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, facecolor="#FFFFFF", edgecolor="none", zorder=0))

    # -----------------------------------------------------------------
    # PANEL a: Paradigm Contrast Strip (top, y = 66 .. 106 mm)
    # -----------------------------------------------------------------
    add_rbox(ax, 1.5, 66.0, 177.0, 40.5, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(3.5, 104.5, "a", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(8.0, 104.3, "Why claimed mechanical gains fail replication vs. our three-layer audit",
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
    col_w = 173.0 / 4.0  # 43.25 mm each
    for i, col in enumerate(cols):
        cx = x0 + i * col_w
        mid = cx + col_w / 2.0
        is_ours = (i == 3)

        if is_ours:
            add_rbox(ax, cx + 1.0, 67.5, col_w - 2.0, 32.5, fc="#EEF4FB", ec="#3B82F6", lw=0.85, r=1.8, zorder=2)
        if i > 0:
            ax.plot([cx, cx], [68.0, 99.5], color="#94A3B8", lw=0.65, ls=(0, (3, 2.5)), zorder=2)

        ax.text(mid, 98.2, col["title"], fontsize=7.2, fontweight="bold",
                ha="center", va="top", color="#1E3A8A" if is_ours else "#111827", zorder=4)
        ax.text(mid, 92.8, col["sub"], fontsize=6.2, ha="center", va="top",
                color="#374151", linespacing=1.28, zorder=4)

        # Clean vector glyph for each column (y = 76 .. 84)
        if i == 0:
            # Sheet vs skeletal bifurcation glyph
            add_rbox(ax, mid - 15.5, 76.2, 13.0, 6.2, fc="#FFFFFF", ec=BLUE, lw=0.7, r=1.0, zorder=3)
            ax.text(mid - 9.0, 79.3, "Sheet", fontsize=5.8, fontweight="bold", ha="center", va="center", color=BLUE, zorder=4)
            ax.text(mid, 79.3, "≠", fontsize=8.0, fontweight="bold", ha="center", va="center", color=RED, zorder=4)
            add_rbox(ax, mid + 2.5, 76.2, 13.0, 6.2, fc="#FFFFFF", ec=ORANGE, lw=0.7, r=1.0, zorder=3)
            ax.text(mid + 9.0, 79.3, "Skeletal", fontsize=5.8, fontweight="bold", ha="center", va="center", color=ORANGE, zorder=4)
        elif i == 1:
            # Mass mismatch bar glyph (claimed vs equal-mass)
            ax.add_patch(Rectangle((mid - 13.5, 76.5), 11.0, 5.8, fc="#94A3B8", ec="#475569", lw=0.6, zorder=3))
            ax.text(mid - 8.0, 79.4, "Claimed", fontsize=5.6, ha="center", va="center", color="#FFFFFF", fontweight="bold", zorder=4)
            add_arrow(ax, mid - 2.0, 79.4, mid + 2.5, 79.4, color=RED, lw=0.95, ms=7, zorder=4)
            ax.add_patch(Rectangle((mid + 3.0, 76.5), 11.5, 5.8, fc="#FEE2E2", ec=RED, lw=0.7, zorder=3))
            ax.text(mid + 8.75, 79.4, "Equal-m", fontsize=5.6, ha="center", va="center", color=RED, fontweight="bold", zorder=4)
        elif i == 2:
            # Missing steps cliff bars
            bh = [6.2, 1.5, 1.3]
            bl = ["L1", "L3", "L2"]
            bc = [BLUE, CYAN, ORANGE]
            for j in range(3):
                bx = mid - 12.0 + j * 9.0
                ax.add_patch(Rectangle((bx, 76.5), 6.0, bh[j], fc=bc[j], ec="none", alpha=0.88, zorder=3))
                ax.text(bx + 3.0, 75.8, bl[j], fontsize=5.4, ha="center", va="top", color="#374151", zorder=4)
            ax.plot([mid - 13.0, mid + 13.5], [76.5, 76.5], color="#475569", lw=0.6, zorder=3)
        else:
            # 3-box closed loop: Audit -> GPU -> FE
            for j, (lbl, ec_) in enumerate([("Audit", BLUE), ("GPU-TO", "#C79A3B"), ("FE", GREEN)]):
                bx = mid - 18.0 + j * 13.2
                add_rbox(ax, bx, 76.2, 10.2, 6.2, fc="#FFFFFF", ec=ec_, lw=0.75, r=1.0, zorder=3)
                ax.text(bx + 5.1, 79.3, lbl, fontsize=5.6, fontweight="bold", ha="center", va="center", color="#111827", zorder=4)
                if j < 2:
                    add_arrow(ax, bx + 10.3, 79.3, bx + 13.0, 79.3, color=SLATE, lw=0.8, ms=6, zorder=4)

        # Bottom tag pill
        add_rbox(ax, mid - 18.5, 68.8, 37.0, 5.2, fc=col["tag_fc"], ec="none", lw=0, r=1.3, zorder=3)
        ax.text(mid, 71.4, col["tag"], fontsize=5.9, fontweight="bold", ha="center", va="center", color=col["tag_tc"], zorder=4)

    # -----------------------------------------------------------------
    # Translucent funnel connector from Panel a (Col 4) to Panels b & c
    # -----------------------------------------------------------------
    funnel = Polygon(
        [(134.5, 66.0), (177.0, 66.0), (146.0, 58.2), (34.0, 58.2)],
        closed=True, facecolor="#DBEAFE", edgecolor="none", alpha=0.55, zorder=1
    )
    ax.add_patch(funnel)
    add_arrow(ax, 90.0, 65.5, 90.0, 58.6, color="#3B82F6", lw=1.1, ms=8.5, zorder=3)

    # -----------------------------------------------------------------
    # PANEL b: Three-Layer Evidence Workflow (bottom-left, x = 1.5..117.5, y = 1.5..57.8)
    # -----------------------------------------------------------------
    add_rbox(ax, 1.5, 1.5, 116.0, 56.3, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(3.5, 56.2, "b", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(8.0, 56.0, "Three-layer evidence architecture (audit, homogenization, & explicit FE)",
            fontsize=7.6, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    layers = [
        {
            "x": 3.5, "w": 35.0, "fc": "#EEF4FB", "ec": "#6B93C4", "hdr_c": "#1E3A8A",
            "title": "Layer 1: Literature Audit",
            "fig": "Fig. 2 · Tables S3–S5",
            "boxes": [
                ("241 OA lattice papers", "177 PDF + 64 Europe PMC XML"),
                ("12-item frozen codebook", "3-LLM majority + PyMuPDF"),
                ("40-paper blind human gold", "93.3% match; κ = 0.70–0.96"),
            ],
        },
        {
            "x": 42.0, "w": 35.0, "fc": "#FEF6E2", "ec": "#C79A3B", "hdr_c": "#92400E",
            "title": "Layer 2: GPU Homogenization",
            "fig": "Figs. 3–4 · Table S1",
            "boxes": [
                ("5 TPMS families (float64)", r"$64^3$–$128^3$ voxel FE; $C_{11}, C_{12}, C_{44}$"),
                ("Convention & percolation", "Sheet vs. skeletal; thin-wall"),
                ("64³ Heaviside GPU-TO", r"91–93% $E_{\mathrm{HS}}$; $K \approx 98.5\%\,K_{\mathrm{HS}}$"),
            ],
        },
        {
            "x": 80.5, "w": 35.0, "fc": "#FDF0EA", "ec": "#C97A5B", "hdr_c": "#9A3412",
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
        add_rbox(ax, lx, 3.8, lw_, 46.8, fc=lay["fc"], ec=lay["ec"], lw=0.8, r=1.8, zorder=2)
        ax.text(lx + lw_ / 2, 49.0, lay["title"], fontsize=6.9, fontweight="bold",
                ha="center", va="top", color=lay["hdr_c"], zorder=4)
        ax.text(lx + lw_ / 2, 44.8, lay["fig"], fontsize=5.8,
                ha="center", va="top", color="#4B5563", zorder=4)

        for bi, (b_main, b_sub) in enumerate(lay["boxes"]):
            by = 30.8 - bi * 12.6
            add_rbox(ax, lx + 2.0, by, lw_ - 4.0, 10.2, fc="#FFFFFF", ec="#475569", lw=0.65, r=1.3, zorder=3)
            ax.text(lx + lw_ / 2, by + 6.9, b_main, fontsize=6.1, fontweight="bold",
                    ha="center", va="center", color="#111827", zorder=4)
            ax.text(lx + lw_ / 2, by + 3.0, b_sub, fontsize=5.35,
                    ha="center", va="center", color="#4B5563", zorder=4)

        if idx < 2:
            add_arrow(ax, lx + lw_ + 0.3, 27.2, lx + lw_ + 3.2, 27.2, color=SLATE, lw=1.1, ms=7.5, zorder=5)

    # -----------------------------------------------------------------
    # PANEL c: Quantitative Verdict & Deliverable (bottom-right, x = 120.0..178.5, y = 1.5..57.8)
    # -----------------------------------------------------------------
    add_rbox(ax, 120.0, 1.5, 58.5, 56.3, fc="#FFFFFF", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(122.0, 56.2, "c", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(126.2, 56.0, "Headline findings & verdict",
            fontsize=7.6, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    # Arrow from Panel b into Panel c
    add_arrow(ax, 117.6, 27.2, 119.9, 27.2, color=SLATE, lw=1.1, ms=7.5, zorder=5)

    findings = [
        ("Reproducibility cliff", "L1 41.5% → L3 6.6% → L2 5.9%", "#EEF4FB", BLUE),
        ("TPMS convention bias", "1.36–6.57× E gap; P/I-WP flip", "#FEF6E2", "#B45309"),
        ("Equal-mass reversals (3/4)", "K9 −3.5%, K4 −11.3%, B1 −27.9%", "#FCE8E6", RED),
        ("Verified genuine gain (1/4)", "K2 EC4 +18.8–19.5% vs. LHS", "#E6F4EA", GREEN),
    ]
    for fi, (ftitle, fval, ffc, fec) in enumerate(findings):
        fy = 41.5 - fi * 9.8
        add_rbox(ax, 122.5, fy, 53.5, 8.2, fc=ffc, ec=fec, lw=0.7, r=1.3, zorder=2)
        ax.text(124.3, fy + 5.6, ftitle, fontsize=6.1, fontweight="bold", ha="left", va="center", color="#111827", zorder=4)
        ax.text(124.3, fy + 2.3, fval, fontsize=5.8, ha="left", va="center", color="#374151", zorder=4)

    # Bottom actionable checklist banner
    add_rbox(ax, 122.5, 3.6, 53.5, 6.8, fc="#1E293B", ec="none", lw=0, r=1.4, zorder=3)
    ax.text(149.25, 7.0, "6-item Minimal Reproducibility Checklist (Table 1)",
            fontsize=5.9, fontweight="bold", ha="center", va="center", color="#FFFFFF", zorder=4)

    for ext in ("pdf", "svg"):
        fig.savefig(OUT_DIR / f"Fig1_study_overview_pipeline.{ext}")
    fig.savefig(OUT_DIR / "Fig1_study_overview_pipeline.png", dpi=600)
    plt.close(fig)
    print("Saved Fig1_study_overview_pipeline.{pdf,svg,png}")


# =====================================================================
# FIGURE 2: Refreshed r42 G3 Literature Audit (v2.2 remediated, 180 x 82 mm)
# =====================================================================
def make_fig2_audit():
    pdf_miss = {}
    with open(DATA_DIR / "item_missingness.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pdf_miss[r["item"]] = float(r["missing_rate"]) * 100.0
    xml_miss = {}
    with open(DATA_DIR / "xml_item_missingness.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            xml_miss[r["item"]] = float(r["missing_rate"]) * 100.0

    label_map = {
        "I6_tpms_convention": "TPMS sheet/skeletal conv.",
        "I8_software_version": "FE software version",
        "I4_reldens_def": "Relative-density def.",
        "I10_mesh_size": "Mesh size / resolution",
        "I3_thickness": "Wall thickness / strut dia.",
        "I2_cell_size": "Unit-cell size",
        "I7_material_model": "Constitutive model",
        "I9_element_type": "Finite-element type",
        "I5_cells_boundary": "Cell count & array size",
        "I12_loading": "Loading protocol",
        "I11_boundary_cond": "Boundary conditions",
        "I1_cell_type": "Lattice / cell type",
    }
    items = sorted(pdf_miss.keys(), key=lambda k: pdf_miss[k])

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(180.0 * MM_TO_IN, 82.0 * MM_TO_IN),
        gridspec_kw={"width_ratios": [1.05, 1.30]},
    )

    # Panel a: Reproducibility cliff using v2.2 PyMuPDF-remediated census
    cats = [
        "L1: Geometry\nreconstructable",
        "L3: CAD/FE/code\nshared (strict)",
        "L2: Simulation\nreproducible",
    ]
    # Exact v2.2 remediated percentages (from corpus_l3_remediation_v22.csv & score_human_gold_v22.py)
    pdf_vals = [37.9, 7.9, 5.6]   # L1: 67/177, L3 strict: 14/177, L2 rem: 8/142
    xml_vals = [51.6, 3.1, 6.8]   # L1: 33/64,  L3 strict: 2/64,   L2 rem: 3/44
    mrg_vals = [41.5, 6.6, 5.9]   # L1: 100/241, L3 strict: 16/241, L2 rem: 11/186
    mrg_lo = [41.5 - 35.5, 6.6 - 4.1, 5.9 - 3.3]
    mrg_hi = [47.8 - 41.5, 10.5 - 6.6, 10.3 - 5.9]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax1.bar(x - w, pdf_vals, w, label="PDF cohort (n = 177)", color=BLUE, alpha=0.90)
    b2 = ax1.bar(x, xml_vals, w, label="XML sensitivity (n = 64)", color=CYAN, alpha=0.90)
    b3 = ax1.bar(
        x + w, mrg_vals, w, yerr=[mrg_lo, mrg_hi], capsize=2.2,
        label="Merged remediated (n = 241, 95% CI)", color=ORANGE, alpha=0.92,
        error_kw={"lw": 0.85, "ecolor": "#111827"},
    )

    # Broad L3 marker (any open repository: 9.5% [6.4, 13.9])
    ax1.scatter([1 + w], [9.5], marker="D", s=16, facecolors="#FFFFFF", edgecolors="#111827",
                linewidths=0.85, zorder=5, label="Broad L3 any repo (9.5%)")

    for bars, ci_hi in [(b1, [0, 0, 0]), (b2, [0, 0, 0]), (b3, mrg_hi)]:
        for bar, hi in zip(bars, ci_hi):
            h = bar.get_height()
            y_txt = h + hi + 1.3
            ax1.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=5.6, color="#111827")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=6.6)
    ax1.set_ylabel("Audited papers (%)", fontsize=7.3)
    ax1.tick_params(axis="y", labelsize=6.5)
    ax1.set_ylim(0, 68)
    ax1.set_title("Reproducibility cliff (n = 241, remediated)", fontsize=7.8, fontweight="bold", pad=6)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.35, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper right", fontsize=6.0, handlelength=1.4, labelspacing=0.32)

    ax1.text(
        0.34, 0.36,
        "40-paper blind human gold:\n"
        "  93.3% (112/120) post-fix\n"
        "  L1 κ=0.70, L2 κ=0.91 (NA 100%)\n"
        "  L3 κ=0.88 (PABAK=0.95)\n"
        "3-LLM Fleiss κ(L1): 0.87 / 0.79",
        transform=ax1.transAxes, fontsize=5.75, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#CBD5E1", lw=0.65),
    )
    ax1.text(-0.17, 1.07, "a", transform=ax1.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    # Panel b: Item-wise missingness rate
    y = np.arange(len(items))
    pv = [pdf_miss[k] for k in items]
    xv = [xml_miss.get(k, 0.0) for k in items]
    ax2.barh(y - 0.18, pv, height=0.35, color=BLUE, alpha=0.90, label="PDF cohort (n = 177)")
    ax2.barh(y + 0.18, xv, height=0.35, color=ORANGE, alpha=0.84, label="XML sensitivity (n = 64)")
    for yi, v in zip(y, pv):
        ax2.text(v + 1.2, yi - 0.18, f"{v:.1f}%", va="center", ha="left",
                 fontsize=6.0, color=BLUE, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([label_map[k] for k in items], fontsize=6.5)
    ax2.set_xlabel("Missingness rate among applicable papers (%)", fontsize=7.3)
    ax2.tick_params(axis="x", labelsize=6.5)
    ax2.set_xlim(0, 94)
    ax2.set_title("Item-wise reporting omission rates", fontsize=7.8, fontweight="bold", pad=6)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.35, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="lower right", fontsize=6.2, handlelength=1.4)
    ax2.text(-0.34, 1.07, "b", transform=ax2.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "Fig2_r42_literature_audit_v23.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Fig2_r42_literature_audit_v23.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig2_r42_literature_audit_v23.{pdf,png}")


if __name__ == "__main__":
    make_fig1_overview()
    make_fig2_audit()
