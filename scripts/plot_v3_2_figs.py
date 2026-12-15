"""Generate v3.2 forensic-clean 600 DPI figures resolving every visual/numeric item in mock_review_v3_1.md:
  - Fig1_hero_overview_v3_2: separates refined gains (green) from unrefined coarse-mesh h=0.75 gains
    (amber triangles: hier1, pomelo), shows K9 Igap=3 v=2.0 m/s (-4.4% common) and K2 vs both CT161 (+24.6%)
    and best 30-pt LHS (+18.8%).
  - Fig2_r42_literature_audit_v3_2: labels 3-LLM Fleiss kappa (PDF 0.87, XML 0.79, merged 0.85) and
    single-author in-sample gold-standard provenance clearly.
  - Fig3_tpms_ambiguity_gpu_v3_2: explicitly labels E_[100]/E_s on Panels b-c, overlays E_VRH ratios
    for Primitive & I-WP in Panel a to visualize the two-level anisotropy inversion, and declares the
    6 non-percolating skeletal cells.
  - Fig5_s5_tube_replications_v3_2: discloses K9 Igap=3 v=2.0 m/s primary vs Igap=0 v=10 m/s sensitivity,
    explicitly labels K4 0-delta_s SEA window and reconciles +41.2% SEA (0-delta_s) vs +24.1% EA (common).
  - Fig6_s5_b1_equal_mass_reversals_v3_2: Panel b plots all 5 refined B1 structures (Snail, Spider,
    Grass2, Bamboo at h=0.50 mm; Wavy at h=0.60 mm) eliminating figure-text drift.

Preserves all earlier figure files untouched.
"""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle

OUT_DIR = Path(r"C:\Users\ThinkPad\claude_project\r42_s5_figures")
DATA_DIR = Path(r"D:\audit_data\_baseline_r42_g3")
GPU_V4 = Path(r"C:\Users\ThinkPad\claude_project\r42_fe_gpu_v4_export")
GPU_V5 = GPU_V4 / "v5_full_tensor"
S5_DIR = Path(r"C:\Users\ThinkPad\claude_project\s5_fe_export")

MM_TO_IN = 1.0 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

BLUE = "#0072B2"
CYAN = "#56B4E9"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
AMBER = "#E69F00"
RED = "#C0392B"
SLATE = "#2C3E50"
DARK = "#2B2B2B"
GRAY = "#8C8C8C"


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


# =====================================================================
# 1. FIGURE 1 HERO OVERVIEW v3.2 (180 x 116 mm)
# =====================================================================
def make_fig1_v3_2():
    W, H = 180.0, 116.0
    fig = plt.figure(figsize=(W * MM_TO_IN, H * MM_TO_IN))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, facecolor="#FFFFFF", edgecolor="none", zorder=0))

    # Panel a
    add_rbox(ax, 1.5, 74.0, 177.0, 40.5, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(3.5, 112.5, "a", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(8.0, 112.3, "How omitted conventions and unmatched baselines can invert mechanical claims",
            fontsize=7.6, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    cols = [
        {"title": "Omitted conventions", "sub": "TPMS type, density rule,\ncontact gap unstated",
         "tag": "1.36–6.57× E[100] span", "tag_fc": "#FCE8E6", "tag_tc": "#991B1B"},
        {"title": "Unmatched baselines", "sub": "Lighter reference or\npost-densification stroke",
         "tag": "Up to −27.9% (h=0.50)", "tag_fc": "#FCE8E6", "tag_tc": "#991B1B"},
        {"title": "Missing artifacts", "sub": "FE version (61.8%) &\nCAD/FE repos (93.4%) absent",
         "tag": "5.9% L2 remediated", "tag_fc": "#FEF3C7", "tag_tc": "#92400E"},
        {"title": "This study (3-layer audit)", "sub": "Preregistered audit + GPU-TO\n+ equal-mass explicit FE",
         "tag": "Separates artifact vs. gain", "tag_fc": "#DBEAFE", "tag_tc": "#1E40AF"},
    ]
    x0, col_w = 3.5, 173.0 / 4.0
    for i, col in enumerate(cols):
        cx = x0 + i * col_w
        mid = cx + col_w / 2.0
        is_ours = (i == 3)
        if is_ours:
            add_rbox(ax, cx + 1.0, 75.5, col_w - 2.0, 32.5, fc="#EEF4FB", ec="#3B82F6", lw=0.85, r=1.8, zorder=2)
        if i > 0:
            ax.plot([cx, cx], [76.0, 107.5], color="#94A3B8", lw=0.65, ls=(0, (3, 2.5)), zorder=2)
        ax.text(mid, 106.2, col["title"], fontsize=7.2, fontweight="bold",
                ha="center", va="top", color="#1E3A8A" if is_ours else "#111827", zorder=4)
        ax.text(mid, 100.8, col["sub"], fontsize=6.2, ha="center", va="top",
                color="#374151", linespacing=1.28, zorder=4)

        if i == 0:
            add_rbox(ax, mid - 15.5, 84.2, 13.0, 6.2, fc="#FFFFFF", ec=BLUE, lw=0.7, r=1.0, zorder=3)
            ax.text(mid - 9.0, 87.3, "Sheet", fontsize=5.8, fontweight="bold", ha="center", va="center", color=BLUE, zorder=4)
            ax.text(mid, 87.3, "≠", fontsize=8.0, fontweight="bold", ha="center", va="center", color=RED, zorder=4)
            add_rbox(ax, mid + 2.5, 84.2, 13.0, 6.2, fc="#FFFFFF", ec=ORANGE, lw=0.7, r=1.0, zorder=3)
            ax.text(mid + 9.0, 87.3, "Skeletal", fontsize=5.8, fontweight="bold", ha="center", va="center", color=ORANGE, zorder=4)
        elif i == 1:
            ax.add_patch(Rectangle((mid - 13.5, 84.5), 11.0, 5.8, fc="#94A3B8", ec="#475569", lw=0.6, zorder=3))
            ax.text(mid - 8.0, 87.4, "Claimed", fontsize=5.6, ha="center", va="center", color="#FFFFFF", fontweight="bold", zorder=4)
            add_arrow(ax, mid - 2.0, 87.4, mid + 2.5, 87.4, color=RED, lw=0.95, ms=7, zorder=4)
            ax.add_patch(Rectangle((mid + 3.0, 84.5), 11.5, 5.8, fc="#FEE2E2", ec=RED, lw=0.7, zorder=3))
            ax.text(mid + 8.75, 87.4, "Equal-m", fontsize=5.6, ha="center", va="center", color=RED, fontweight="bold", zorder=4)
        elif i == 2:
            for j, (bh, bl, bc) in enumerate([(6.2, "L1", BLUE), (1.5, "L3", CYAN), (1.3, "L2", ORANGE)]):
                bx = mid - 12.0 + j * 9.0
                ax.add_patch(Rectangle((bx, 84.5), 6.0, bh, fc=bc, ec="none", alpha=0.88, zorder=3))
                ax.text(bx + 3.0, 83.8, bl, fontsize=5.4, ha="center", va="top", color="#374151", zorder=4)
            ax.plot([mid - 13.0, mid + 13.5], [84.5, 84.5], color="#475569", lw=0.6, zorder=3)
        else:
            for j, (lbl, ec_) in enumerate([("Audit", BLUE), ("GPU-TO", "#C79A3B"), ("FE", GREEN)]):
                bx = mid - 18.0 + j * 13.2
                add_rbox(ax, bx, 84.2, 10.2, 6.2, fc="#FFFFFF", ec=ec_, lw=0.75, r=1.0, zorder=3)
                ax.text(bx + 5.1, 87.3, lbl, fontsize=5.6, fontweight="bold", ha="center", va="center", color="#111827", zorder=4)
                if j < 2:
                    add_arrow(ax, bx + 10.3, 87.3, bx + 13.0, 87.3, color=SLATE, lw=0.8, ms=6, zorder=4)

        add_rbox(ax, mid - 18.5, 76.8, 37.0, 5.2, fc=col["tag_fc"], ec="none", lw=0, r=1.3, zorder=3)
        ax.text(mid, 79.4, col["tag"], fontsize=5.9, fontweight="bold", ha="center", va="center", color=col["tag_tc"], zorder=4)

    funnel = Polygon([(134.5, 74.0), (177.0, 74.0), (146.0, 66.2), (34.0, 66.2)],
                     closed=True, facecolor="#DBEAFE", edgecolor="none", alpha=0.55, zorder=1)
    ax.add_patch(funnel)
    add_arrow(ax, 90.0, 73.5, 90.0, 66.6, color="#3B82F6", lw=1.1, ms=8.5, zorder=3)

    # Panel b
    add_rbox(ax, 1.5, 1.5, 110.5, 64.3, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(3.5, 64.2, "b", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(8.0, 64.0, "Three-layer evidence architecture (audit, homogenization, & explicit FE)",
            fontsize=7.4, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    layers = [
        {"x": 3.2, "w": 33.2, "fc": "#EEF4FB", "ec": "#6B93C4", "hdr_c": "#1E3A8A",
         "title": "Layer 1: Literature Audit", "fig": "Fig. 2 · Tables S3–S5",
         "boxes": [
             ("241 OA lattice papers", "177 PDF + 64 Europe PMC XML"),
             ("12-item frozen codebook", "3-pass LLM + PyMuPDF check"),
             ("40-paper author gold set", "93.3% post-fix; κ = 0.70–0.91"),
         ]},
        {"x": 40.0, "w": 33.2, "fc": "#FEF6E2", "ec": "#C79A3B", "hdr_c": "#92400E",
         "title": "Layer 2: GPU Homogenization", "fig": "Figs. 3–4 · Table S1",
         "boxes": [
             ("5 TPMS families (float64)", r"$64^3$–$128^3$ cubic FE; $C_{11}, C_{12}, C_{44}$"),
             ("Convention & percolation", "Sheet vs. skeletal; thin-wall"),
             ("64³ Heaviside GPU-TO", r"91–93% $E_{\mathrm{HS}}$ ($\geq 0.2$); 33% ($0.1$)"),
         ]},
        {"x": 76.8, "w": 33.2, "fc": "#FDF0EA", "ec": "#C97A5B", "hdr_c": "#9A3412",
         "title": "Layer 3: Explicit Dynamics", "fig": "Figs. 5–6 · Table S2",
         "boxes": [
             ("4 bio-inspired crash studies", "K9, K4, K2 tubes; B1 honeycombs"),
             ("OpenCourant FE replications", r"Avalle $\delta_d$, Igap=3, refEQ match"),
             ("30-pt LHS & mesh checks", r"Simple-tube screen; $h = 0.5$ mm"),
         ]},
    ]
    for idx, lay in enumerate(layers):
        lx, lw_ = lay["x"], lay["w"]
        add_rbox(ax, lx, 3.8, lw_, 54.6, fc=lay["fc"], ec=lay["ec"], lw=0.8, r=1.8, zorder=2)
        ax.text(lx + lw_ / 2, 56.8, lay["title"], fontsize=6.65, fontweight="bold", ha="center", va="top", color=lay["hdr_c"], zorder=4)
        ax.text(lx + lw_ / 2, 52.3, lay["fig"], fontsize=5.65, ha="center", va="top", color="#4B5563", zorder=4)
        for bi, (b_main, b_sub) in enumerate(lay["boxes"]):
            by = 36.8 - bi * 14.8
            add_rbox(ax, lx + 1.8, by, lw_ - 3.6, 11.6, fc="#FFFFFF", ec="#475569", lw=0.65, r=1.3, zorder=3)
            ax.text(lx + lw_ / 2, by + 7.9, b_main, fontsize=5.9, fontweight="bold", ha="center", va="center", color="#111827", zorder=4)
            ax.text(lx + lw_ / 2, by + 3.2, b_sub, fontsize=5.0, ha="center", va="center", color="#4B5563", zorder=4)
        if idx < 2:
            add_arrow(ax, lx + lw_ + 0.3, 31.0, lx + lw_ + 3.3, 31.0, color=SLATE, lw=1.05, ms=7.2, zorder=5)

    add_arrow(ax, 112.1, 31.0, 114.4, 31.0, color=SLATE, lw=1.05, ms=7.2, zorder=5)

    # Panel c: All 10 cases, cleanly separating Reversals, Refined gains, and Unrefined coarse-mesh positives
    add_rbox(ax, 114.5, 1.5, 64.0, 64.3, fc="#FFFFFF", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(116.5, 64.2, "c", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(120.7, 64.0, "Claimed vs. replicated SEA/EA (%)",
            fontsize=7.1, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    ax_c = fig.add_axes([133.0 / W, 15.0 / H, 43.0 / W, 36.5 / H])
    ax_c.set_facecolor("none")

    # (label, paper_claimed, our_val, kind): kind in {'rev', 'coarse', 'gain'}
    cases = [
        ("B1 snail",      +21.7, -27.9, "rev"),
        ("B1 spider",     +29.4, -12.0, "rev"),
        ("K4 bamboo*",    +26.9, -11.3, "rev"),
        ("B1 grass2",     +40.2,  -8.3, "rev"),
        ("K9 conical†",    +8.6,  -4.4, "rev"),
        ("B1 hier1",      +38.1, +11.1, "coarse"),
        ("B1 pomelo",     +47.3, +12.0, "coarse"),
        ("B1 bamboo",     +26.9, +11.4, "gain"),
        ("K2 EC4 (CT/LHS)", +68.5, +18.8, "gain"),
        ("B1 wavy",       +23.7, +31.4, "gain"),
    ]
    labels = [c[0] for c in cases]
    claimed = np.array([c[1] for c in cases])
    ours = np.array([c[2] for c in cases])
    kinds = [c[3] for c in cases]
    y_pos = np.arange(len(cases))

    ax_c.axvspan(-36, 0, color="#FEE2E2", alpha=0.45, zorder=0)
    ax_c.axvline(0, color="#111827", lw=0.75, zorder=2)
    cmap_k = {"rev": RED, "coarse": AMBER, "gain": GREEN}
    for yi, cl, eq, kd in zip(y_pos, claimed, ours, kinds):
        ax_c.plot([cl, eq], [yi, yi], color=cmap_k[kd], lw=0.95, alpha=0.85, zorder=2)

    ax_c.scatter(claimed, y_pos, marker="s", s=11, facecolor="#94A3B8", edgecolor="#475569",
                 lw=0.45, label="Paper claimed", zorder=3)
    m_rev = np.array([k == "rev" for k in kinds])
    m_crs = np.array([k == "coarse" for k in kinds])
    m_gn = np.array([k == "gain" for k in kinds])
    ax_c.scatter(ours[m_rev], y_pos[m_rev], marker="o", s=14, facecolor=RED, edgecolor="#FFFFFF",
                 lw=0.35, label="Reversal / no gain", zorder=4)
    ax_c.scatter(ours[m_crs], y_pos[m_crs], marker="^", s=16, facecolor=AMBER, edgecolor="#FFFFFF",
                 lw=0.35, label="Coarse only (h=0.75)", zorder=4)
    ax_c.scatter(ours[m_gn], y_pos[m_gn], marker="o", s=14, facecolor=GREEN, edgecolor="#FFFFFF",
                 lw=0.35, label="Refined gain", zorder=4)
    # Also mark K2 vs CT161 (+24.6%) as an open green diamond on the K2 row!
    ax_c.scatter([+24.6], [8], marker="D", s=12, facecolor="#FFFFFF", edgecolor=GREEN, lw=0.75, zorder=5)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels, fontsize=5.1, color="#111827")
    ax_c.set_xlim(-35, 74)
    ax_c.set_xticks([-30, 0, 30, 60])
    ax_c.tick_params(axis="x", labelsize=5.4, pad=1.2)
    ax_c.tick_params(axis="y", length=1.8, pad=1.6)
    ax_c.set_xlabel("SEA / EA change vs. baseline (%)", fontsize=5.7, labelpad=1.2, color="#111827")
    ax_c.spines["left"].set_linewidth(0.6)
    ax_c.spines["bottom"].set_linewidth(0.6)
    ax_c.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.42, 1.24),
        ncol=2, fontsize=4.65, handletextpad=0.22, columnspacing=0.45, borderaxespad=0,
    )

    add_rbox(ax, 117.0, 2.9, 59.0, 5.4, fc="#1E293B", ec="none", lw=0, r=1.3, zorder=3)
    ax.text(146.5, 5.6, "6-item Minimal Reproducibility Checklist (Table 1)",
            fontsize=5.65, fontweight="bold", ha="center", va="center", color="#FFFFFF", zorder=4)

    for ext in ("pdf", "svg"):
        fig.savefig(OUT_DIR / f"Fig1_hero_overview_v3_2.{ext}")
    fig.savefig(OUT_DIR / "Fig1_hero_overview_v3_2.png", dpi=600)
    plt.close(fig)
    print("Saved Fig1_hero_overview_v3_2.{pdf,svg,png}")


# =====================================================================
# 2. FIGURE 2 LITERATURE AUDIT v3.2 (clear labels in inset)
# =====================================================================
def make_fig2_v3_2():
    pdf_miss = {r["item"]: float(r["missing_rate"]) * 100.0 for r in csv.DictReader(open(DATA_DIR / "item_missingness.csv", encoding="utf-8-sig"))}
    xml_miss = {r["item"]: float(r["missing_rate"]) * 100.0 for r in csv.DictReader(open(DATA_DIR / "xml_item_missingness.csv", encoding="utf-8-sig"))}
    label_map = {
        "I6_tpms_convention": "TPMS sheet/skeletal conv.",
        "I8_software_version": "FE software version*",
        "I4_reldens_def": "Relative-density def.",
        "I10_mesh_size": "Mesh size / resolution",
        "I3_thickness": "Wall thickness / strut dia.",
        "I2_cell_size": "Unit-cell size",
        "I7_material_model": "Constitutive model",
        "I9_element_type": "Finite-element type",
        "I5_cells_boundary": "Cell count & array size",
        "I12_loading": "Loading protocol*",
        "I11_boundary_cond": "Boundary conditions",
        "I1_cell_type": "Lattice / cell type",
    }
    items = sorted(pdf_miss.keys(), key=lambda k: pdf_miss[k])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(180.0 * MM_TO_IN, 82.0 * MM_TO_IN), gridspec_kw={"width_ratios": [1.05, 1.30]})

    cats = ["L1: Geometry\nreconstructable", "L3: CAD/FE/code\nshared (strict)", "L2: Simulation\nreproducible"]
    pdf_vals = [37.9, 7.9, 5.6]
    xml_vals = [51.6, 3.1, 6.8]
    mrg_vals = [41.5, 6.6, 5.9]
    mrg_lo = [41.5 - 35.5, 6.6 - 4.1, 5.9 - 3.3]
    mrg_hi = [47.8 - 41.5, 10.5 - 6.6, 10.3 - 5.9]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax1.bar(x - w, pdf_vals, w, label="PDF cohort (n = 177)", color=BLUE, alpha=0.90)
    b2 = ax1.bar(x, xml_vals, w, label="XML sensitivity (n = 64)", color=CYAN, alpha=0.90)
    b3 = ax1.bar(x + w, mrg_vals, w, yerr=[mrg_lo, mrg_hi], capsize=2.2,
                 label="Merged corpus census (95% CI)", color=ORANGE, alpha=0.92, error_kw={"lw": 0.85, "ecolor": "#111827"})
    ax1.scatter([1 + w], [9.5], marker="D", s=16, facecolors="#FFFFFF", edgecolors="#111827",
                linewidths=0.85, zorder=5, label="Broad L3 any repo (9.5%)")
    for bars, ci_hi in [(b1, [0, 0, 0]), (b2, [0, 0, 0]), (b3, mrg_hi)]:
        for bar, hi in zip(bars, ci_hi):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + hi + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=5.6, color="#111827")

    ax1.set_xticks(x); ax1.set_xticklabels(cats, fontsize=6.5)
    ax1.set_ylabel("Audited papers (%)", fontsize=7.2); ax1.tick_params(axis="y", labelsize=6.4)
    ax1.set_ylim(0, 68)
    ax1.set_title("Reproducibility cliff (n = 241, corpus census)", fontsize=7.5, fontweight="bold", pad=6)
    ax1.yaxis.grid(True, ls="--", alpha=0.35, lw=0.6); ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper right", fontsize=5.8, handlelength=1.35, labelspacing=0.30)
    ax1.text(
        0.33, 0.34,
        "40-paper single-author gold:\n"
        "  93.3% (112/120) in-sample\n"
        "  L1 κ=0.70, L2 κ=0.91 (NA 100%)\n"
        "  L3 κ=0.88 (PABAK=0.95)\n"
        "3-pass LLM Fleiss κ(L1):\n"
        "  0.87 PDF / 0.79 XML / 0.85 all",
        transform=ax1.transAxes, fontsize=5.35, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#CBD5E1", lw=0.65),
    )
    ax1.text(-0.17, 1.07, "a", transform=ax1.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    y = np.arange(len(items))
    pv = [pdf_miss[k] for k in items]
    xv = [xml_miss.get(k, 0.0) for k in items]
    ax2.barh(y - 0.18, pv, height=0.35, color=BLUE, alpha=0.90, label="PDF cohort (n = 177)")
    ax2.barh(y + 0.18, xv, height=0.35, color=ORANGE, alpha=0.84, label="XML sensitivity (n = 64)")
    for yi, v in zip(y, pv):
        ax2.text(v + 1.2, yi - 0.18, f"{v:.1f}%", va="center", ha="left", fontsize=6.0, color=BLUE, fontweight="bold")
    ax2.set_yticks(y); ax2.set_yticklabels([label_map[k] for k in items], fontsize=6.4)
    ax2.set_xlabel("Missingness rate among applicable papers (%)  (*BH-q < 0.05)", fontsize=7.0)
    ax2.tick_params(axis="x", labelsize=6.4); ax2.set_xlim(0, 94)
    ax2.set_title("Item-wise reporting omission rates", fontsize=7.6, fontweight="bold", pad=6)
    ax2.xaxis.grid(True, ls="--", alpha=0.35, lw=0.6); ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="lower right", fontsize=6.1, handlelength=1.4)
    ax2.text(-0.34, 1.07, "b", transform=ax2.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "Fig2_r42_literature_audit_v3_2.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Fig2_r42_literature_audit_v3_2.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig2_r42_literature_audit_v3_2.{pdf,png}")


# =====================================================================
# 3. FIGURE 3 TPMS AMBIGUITY v3.2 (explicit E_[100] & E_VRH labels + NP cells)
# =====================================================================
def make_fig3_v3_2():
    v5 = {(r["kind"], r["rho_nom"], r["style"], r["t_conv"], int(r["res"])): r
          for r in csv.DictReader(open(GPU_V5 / "tpms_fe_v5_full_tensor_res64.csv"))}
    v4 = {(r["kind"], r["rho_nom"], r["style"], r["t_conv"], int(r["res"])): r
          for r in csv.DictReader(open(GPU_V4 / "fe_gpu_v4_results.csv"))}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(180.0 * MM_TO_IN, 64.0 * MM_TO_IN))
    fams = ["gyroid", "diamond", "primitive", "iwp", "neovius"]
    colors = {"gyroid": BLUE, "diamond": ORANGE, "primitive": GREEN, "iwp": PURPLE, "neovius": AMBER}
    markers = {"gyroid": "o", "diamond": "s", "primitive": "^", "iwp": "D", "neovius": "v"}
    rhos = ["0.10", "0.20", "0.30", "0.40"]
    r_num = [0.10, 0.20, 0.30, 0.40]

    # Panel a: Solid = uniaxial E_[100] ratio; Dashed = isotropic E_VRH ratio for inverted families (P, I-WP)
    for fam in fams:
        xs, ys1, ysv = [], [], []
        for rn, rs in zip(r_num, rhos):
            es1 = float(v5[(fam, rs, "sheet", "volume_fraction", 64)]["E100"])
            ek1 = float(v5[(fam, rs, "skeletal", "volume_fraction", 64)]["E100"])
            esv = float(v5[(fam, rs, "sheet", "volume_fraction", 64)]["E_VRH"])
            ekv = float(v5[(fam, rs, "skeletal", "volume_fraction", 64)]["E_VRH"])
            if ek1 >= 1e-4:
                xs.append(rn); ys1.append(es1 / ek1); ysv.append(esv / ekv)
        lbl = "I-WP" if fam == "iwp" else fam.capitalize()
        ax1.plot(xs, ys1, marker=markers[fam], color=colors[fam], lw=1.3, ms=4.2, label=f"{lbl} ($E_{{[100]}}$)")
        if fam in ("primitive", "iwp"):
            ax1.plot(xs, ysv, marker=markers[fam], color=colors[fam], lw=1.0, ls="--", ms=3.5, mfc="#FFFFFF",
                     label=f"{lbl} ($E_{{\\mathrm{{VRH}}}}$)")

    ax1.axhline(1.0, color=DARK, ls="--", lw=0.8, alpha=0.8)
    ax1.axhspan(0.45, 1.0, color="#FDECEC", alpha=0.45)
    ax1.text(0.105, 0.52, "Uniaxial $E_{[100]}$:\nSkeletal > Sheet\n(restored >1 in $E_{\\mathrm{VRH}}$)",
             fontsize=4.9, color="#A02020", fontweight="bold")
    ax1.set_yscale("log"); ax1.set_ylim(0.45, 9.5)
    ax1.set_yticks([0.5, 1, 2, 4, 8]); ax1.set_yticklabels(["0.5", "1", "2", "4", "8"])
    ax1.yaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xticks(r_num); ax1.tick_params(labelsize=6.0)
    ax1.set_xlabel("Nominal relative density ρ", fontsize=6.8)
    ax1.set_ylabel("Sheet / skeletal stiffness ratio (log)", fontsize=6.6)
    ax1.set_title("Uniaxial $E_{[100]}$ vs. $E_{\\mathrm{VRH}}$ ratio", fontsize=7.2, fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.30, lw=0.5)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=4.65, loc="upper right", ncol=1, labelspacing=0.20)
    ax1.text(-0.20, 1.08, "a", transform=ax1.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    # Panel b: Explicit E_[100]/E_s label!
    cases_b = [
        ("Diamond\n0.10 skel.", "diamond", "0.10"),
        ("I-WP\n0.10 skel.", "iwp", "0.10"),
        ("Gyroid\n0.10 skel.", "gyroid", "0.10"),
        ("Diamond\n0.20 skel.", "diamond", "0.20"),
    ]
    xb = np.arange(len(cases_b))
    e_vf = [max(0.0, float(v4[(k, r, "skeletal", "volume_fraction", 64)]["E"])) for _, k, r in cases_b]
    e_tw = [max(0.0, float(v4[(k, r, "skeletal", "thin_wall", 64)]["E"])) for _, k, r in cases_b]
    w = 0.34
    ax2.bar(xb - w / 2, e_vf, w, color=BLUE, label="Exact volume fraction")
    ax2.bar(xb + w / 2, e_tw, w, color=ORANGE, label="Thin-wall misuse")
    ax2.annotate("False\ndisconnection\n(ρ: −77.9%)", xy=(0 + w/2, 0.001), xytext=(-0.18, 0.020),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8), fontsize=5.0, color="#A02020", fontweight="bold")
    ax2.annotate("False percolation\n(ρ: +32.2%)", xy=(1 + w/2, e_tw[1]), xytext=(1.32, 0.036),
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8), fontsize=5.0, color="#A02020", fontweight="bold")
    ax2.set_xticks(xb); ax2.set_xticklabels([c[0] for c in cases_b], fontsize=5.6)
    ax2.set_ylabel(r"Uniaxial modulus $E_{[100]} / E_s$", fontsize=6.8)
    ax2.tick_params(axis="y", labelsize=6.0); ax2.set_ylim(0, 0.052)
    ax2.set_title("Thin-wall misuse percolation flips", fontsize=7.2, fontweight="bold")
    ax2.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5); ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper right", fontsize=5.4)
    ax2.text(-0.22, 1.08, "b", transform=ax2.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    # Panel c: Explicit E_[100]/E_s label!
    conv_cases = [
        ("D 0.20 sh (tw)", "diamond", "0.20", "sheet", "thin_wall", ORANGE),
        ("D 0.20 sh (vf)", "diamond", "0.20", "sheet", "volume_fraction", BLUE),
        ("G 0.20 sh (vf)", "gyroid", "0.20", "sheet", "volume_fraction", GREEN),
        ("D 0.10 sh (vf)", "diamond", "0.10", "sheet", "volume_fraction", PURPLE),
        ("G 0.20 sk (vf)", "gyroid", "0.20", "skeletal", "volume_fraction", AMBER),
    ]
    res_list = [64, 96, 128]
    for lbl, k, r, st, cv, col in conv_cases:
        es = [float(v4[(k, r, st, cv, res)]["E"]) for res in res_list]
        d128 = abs(es[1] - es[2]) / es[2] * 100.0
        ax3.plot(res_list, es, marker="o", lw=1.2, ms=3.8, color=col, label=f"{lbl} ({d128:.1f}%)")
    ax3.set_xticks(res_list); ax3.set_xticklabels(["64³", "96³", "128³"], fontsize=6.0)
    ax3.set_xlabel("Voxel grid resolution", fontsize=6.8)
    ax3.set_ylabel(r"Uniaxial modulus $E_{[100]} / E_s$", fontsize=6.8)
    ax3.tick_params(axis="y", labelsize=6.0); ax3.set_ylim(0.022, 0.122)
    ax3.set_title("Voxel convergence (5 tested cases)", fontsize=7.2, fontweight="bold")
    ax3.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5)
    ax3.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=5.0, loc="center", bbox_to_anchor=(0.54, 0.34))
    ax3.text(-0.22, 1.08, "c", transform=ax3.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "Fig3_tpms_ambiguity_gpu_v3_2.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Fig3_tpms_ambiguity_gpu_v3_2.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig3_tpms_ambiguity_gpu_v3_2.{pdf,png}")


# =====================================================================
# 4. FIGURE 5 TUBE REPLICATIONS v3.2 (reconcile K9 Igap=3 & K4 windows)
# =====================================================================
def make_fig5_v3_2():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(180.0 * MM_TO_IN, 64.0 * MM_TO_IN))

    def load_fd(path):
        xs, ys = [], []
        with open(path) as f:
            r = csv.reader(f); next(r)
            for row in r:
                xs.append(float(row[0])); ys.append(float(row[1]))
        return np.array(xs), np.array(ys)

    # Use Igap=3 curve (K9/sensitivity_igap3/fd_T0_h1.3_v10.csv) for physically consistent self-contact!
    x0, f0 = load_fd(S5_DIR / "K9/sensitivity_igap3/fd_T0_h1.3_v10.csv")
    x5, f5 = load_fd(S5_DIR / "K9/sensitivity_igap3/fd_T5_h1.3_v10.csv")
    ax1.plot(x0, f0, color=BLUE, lw=1.1, label="CST (straight, Igap=3)")
    ax1.plot(x5, f5, color=ORANGE, lw=1.1, label="CCT5 (cone 5°, Igap=3)")
    ax1.axvline(82.75, color=DARK, ls="--", lw=0.85)
    ax1.axvspan(82.75, 92, color="#FDECEC", alpha=0.55)
    ax1.set_xlim(0, 92); ax1.set_ylim(0, 52)
    ax1.text(3.0, 40.5, "Igap=3, v=2.0 m/s (0–105 mm):\n  Pre-densif.: −4.4% common / −1.8% $\\delta_d$\n  Full stroke lock-up: +4.4% (2.27 MN)",
             fontsize=4.75, bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#CCCCCC", lw=0.6))
    ax1.set_xlabel("Crush displacement δ (mm)", fontsize=6.8)
    ax1.set_ylabel("Axial force F (kN)", fontsize=6.8)
    ax1.tick_params(labelsize=6.0)
    ax1.set_title("K9: Igap=3 crush & truncation effect", fontsize=7.1, fontweight="bold")
    ax1.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5)
    ax1.legend(frameon=False, loc="lower left", fontsize=5.3)
    ax1.text(-0.18, 1.08, "a", transform=ax1.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    # Panel b: K4 with exact 0-delta_s window & unrounded values
    k4_rows = {r["case"]: r for r in csv.DictReader(open(S5_DIR / "K4/main_igap3/k4_summary.csv"))}
    k4g0_rows = {r["case"]: r for r in csv.DictReader(open(S5_DIR / "K4/sensitivity_constgap2mm/k4_summary.csv"))}
    bars_k4 = ["SCT\n($\\delta_s$=83.8)", "BSCT\n($\\delta_s$=96.0)", "CT\n($\\delta_s$=96.0)"]
    sea_k4 = [float(k4_rows["SCT_h1.3_v10"]["SEA_0_ds_J_per_g"]),
              float(k4_rows["BSCT_h1.3_v10"]["SEA_0_ds_J_per_g"]),
              float(k4_rows["CT_h1.3_v10"]["SEA_0_ds_J_per_g"])]
    b_k4 = ax2.bar(np.arange(3), sea_k4, width=0.50, color=[GRAY, ORANGE, BLUE], alpha=0.90)
    for bar, v in zip(b_k4, sea_k4):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.0, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax2.annotate("−11.3% vs CT\n(paper: +26.9%)", xy=(1.08, sea_k4[1] + 3.0), xytext=(1.22, 57.0),
                 arrowprops=dict(arrowstyle="->", color="#A02020", lw=0.8), fontsize=5.3, color="#A02020", fontweight="bold")
    ax2.set_xticks(np.arange(3)); ax2.set_xticklabels(bars_k4, fontsize=5.6)
    ax2.set_ylabel(r"SEA over $0\text{–}\delta_s$ / total mass (J/g)", fontsize=6.4)
    ax2.tick_params(axis="y", labelsize=6.0); ax2.set_ylim(0, 75)
    ax2.set_title("K4: Protocol reversal vs. equal-m CT", fontsize=7.1, fontweight="bold")
    ax2.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5); ax2.set_axisbelow(True)

    axin = ax2.inset_axes([0.18, 0.67, 0.33, 0.28])
    ipcf_g3 = float(k4_rows["BSCT_h1.3_v10"]["IPCF_kN"])
    ipcf_g0 = float(k4g0_rows["BSCT_h1.3_v10"]["IPCF_kN"])
    axin.bar([0, 1], [ipcf_g3, ipcf_g0], color=[GREEN, RED], width=0.52)
    axin.set_xticks([0, 1]); axin.set_xticklabels(["Igap=3", "Igap=0"], fontsize=5.1)
    axin.set_ylabel("IPCF (kN)", fontsize=5.1, labelpad=1.0); axin.set_ylim(0, 285)
    axin.text(0, ipcf_g3 + 10, f"{ipcf_g3:.0f}", ha="center", fontsize=5.0)
    axin.text(1, ipcf_g0 + 10, f"{ipcf_g0:.0f}", ha="center", fontsize=5.0, color="#A02020", fontweight="bold")
    axin.set_title("Gap artifact", fontsize=5.4, pad=1.5); axin.tick_params(axis="y", labelsize=4.9, pad=1.0)
    ax2.text(-0.20, 1.08, "b", transform=ax2.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    # Panel c: K2
    k2_opt = {r["case"]: r for r in csv.DictReader(open(S5_DIR / "K2_optbase/k2opt_summary_h0.5.csv"))}
    sea_p05 = float(k2_opt["P05_h0.5"]["SEA_J_per_g"])
    sea_p30 = float(k2_opt["P30_h0.5"]["SEA_J_per_g"])
    labs_k2 = ["Paper CT\n(claimed)", "Equal-m\nCT161", "LHS rib\nP05", "LHS dbl\nP30", "Bio EC4\n(h=0.5)"]
    vals_k2 = [19.38, 24.84, sea_p05, sea_p30, 30.96]
    b_k2 = ax3.bar(np.arange(5), vals_k2, width=0.58, color=["#BDBDBD", BLUE, CYAN, CYAN, GREEN], alpha=0.92)
    for bar, v in zip(b_k2, vals_k2):
        ax3.text(bar.get_x() + bar.get_width()/2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax3.annotate("+18.8% vs P05\n(+24.6% vs CT161;\npaper: +68.5%)", xy=(4, 30.96), xytext=(0.95, 32.5),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.85), fontsize=5.1, color="#006B4E", fontweight="bold")
    ax3.set_xticks(np.arange(5)); ax3.set_xticklabels(labs_k2, fontsize=5.4)
    ax3.set_ylabel("SEA (0–20 mm / total mass, J/g)", fontsize=6.4)
    ax3.tick_params(axis="y", labelsize=6.0); ax3.set_ylim(0, 42)
    ax3.set_title("K2: Inflated claim vs. +19% gain", fontsize=7.1, fontweight="bold")
    ax3.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5); ax3.set_axisbelow(True)
    ax3.text(-0.20, 1.08, "c", transform=ax3.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "Fig5_s5_tube_replications_v3_2.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Fig5_s5_tube_replications_v3_2.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig5_s5_tube_replications_v3_2.{pdf,png}")


# =====================================================================
# 5. FIGURE 6 B1 HONEYCOMBS v3.2 (adds bamboo h=0.50 & wavy h=0.60!)
# =====================================================================
def make_fig6_v3_2():
    rows = list(csv.DictReader(open(S5_DIR / "B1/b1_equal_mass_comparison.csv")))
    r75 = {r["bio"]: r for r in rows if r["h"] == "0.75"}
    r50 = {r["bio"]: r for r in rows if r["h"] == "0.5"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(180.0 * MM_TO_IN, 72.0 * MM_TO_IN), gridspec_kw={"width_ratios": [1.32, 1.05]})

    order = sorted(r75.keys(), key=lambda k: float(r75[k]["gain_vs_equal_mass_refEQ_pct"]))
    y = np.arange(len(order))
    paper_gains = [(float(r75[k]["paper_SEA"]) / 5.35 - 1.0) * 100.0 for k in order]
    fe_unmatched = [float(r75[k]["gain_vs_unmatched_ref_pct"]) for k in order]
    fe_equal = [float(r75[k]["gain_vs_equal_mass_refEQ_pct"]) for k in order]

    ax1.axvline(0.0, color=DARK, ls="--", lw=0.9)
    ax1.axvspan(-32, 0, color="#FDECEC", alpha=0.5)
    for yi, pg, fe in zip(y, paper_gains, fe_equal):
        ax1.plot([fe, pg], [yi, yi], color="#BDBDBD", lw=1.4, zorder=1)
    ax1.scatter(paper_gains, y, s=34, color=GRAY, marker="s", zorder=3, label="Paper claimed (vs unmatched ref)")
    ax1.scatter(fe_unmatched, y, s=30, color=CYAN, marker="^", zorder=3, label="OpenCourant vs unmatched ref (h=0.75)")
    ax1.scatter(fe_equal, y, s=44, color=[ORANGE if v < 0 else GREEN for v in fe_equal],
                edgecolors=DARK, linewidths=0.55, marker="o", zorder=4, label="Equal-mass refEQ (h=0.75 mm)")
    for yi, fe in zip(y, fe_equal):
        if fe < 0:
            ax1.text(fe - 2.0, yi, f"{fe:+.1f}%", va="center", ha="right", fontsize=6.0, color="#A02020", fontweight="bold")
        else:
            ax1.text(fe, yi + 0.25, f"{fe:+.1f}%", va="bottom", ha="center", fontsize=5.9, color="#006B4E", fontweight="bold",
                     bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.85))
    ax1.set_ylim(-2.2, 6.85)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{k.capitalize()} ({float(r75[k]['mass_g']):.2f} g)" for k in order], fontsize=6.3)
    ax1.set_xlabel("SEA gain relative to baseline (0–12 mm / total mass, %)", fontsize=6.8)
    ax1.tick_params(axis="x", labelsize=6.2); ax1.set_xlim(-24, 68)
    ax1.set_title("B1: Unmatched vs. equal-mass re-evaluation (h=0.75)", fontsize=7.3, fontweight="bold")
    ax1.xaxis.grid(True, ls=":", alpha=0.38)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD", fontsize=5.35, loc="lower right")
    ax1.text(-22.5, 4.1, "Reversed\n(worse than\nplain hex)", fontsize=5.8, color="#A02020", fontweight="bold")
    ax1.text(-0.26, 1.07, "a", transform=ax1.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    # Panel b: ALL FIVE refined B1 cases (snail, spider, grass2, bamboo at h=0.50; wavy at h=0.60!)
    sub = ["snail", "spider", "grass2", "bamboo", "wavy"]
    x2 = np.arange(len(sub))
    g75 = [float(r75[k]["gain_vs_equal_mass_refEQ_pct"]) for k in sub]
    g_ref = [float(r50["snail"]["gain_vs_equal_mass_refEQ_pct"]),
             float(r50["spider"]["gain_vs_equal_mass_refEQ_pct"]),
             float(r50["grass2"]["gain_vs_equal_mass_refEQ_pct"]),
             float(r50["bamboo"]["gain_vs_equal_mass_refEQ_pct"]),
             (11.96 / 9.10 - 1.0) * 100.0]  # wavy h=0.60 mm (11.96 vs 9.10 J/g = +31.4%)
    w = 0.36
    ax2.axhline(0.0, color=DARK, ls="--", lw=0.9)
    b1 = ax2.bar(x2 - w / 2, g75, w, color=CYAN, alpha=0.90, label="Coarse (h = 0.75 mm)")
    ref_cols = [ORANGE if v < 0 else GREEN for v in g_ref]
    b2 = ax2.bar(x2 + w / 2, g_ref, w, color=ref_cols, alpha=0.92, label="Refined (h = 0.50; *0.60 mm)")
    for bar, v in zip(b1, g75):
        va = "bottom" if v >= 0 else "top"
        dy = 1.4 if v >= 0 else -1.4
        ax2.text(bar.get_x() + bar.get_width()/2 - 0.04, v + dy, f"{v:+.1f}%", ha="center", va=va, fontsize=5.2, color="#374151")
    for bar, v in zip(b2, g_ref):
        va = "bottom" if v >= 0 else "top"
        dy = 1.4 if v >= 0 else -1.4
        col_t = "#A02020" if v < 0 else "#006B4E"
        ax2.text(bar.get_x() + bar.get_width()/2 + 0.04, v + dy, f"{v:+.1f}%", ha="center", va=va, fontsize=5.4, color=col_t, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Snail", "Spider", "Grass2", "Bamboo", "Wavy*"], fontsize=6.2)
    ax2.set_ylabel("Equal-mass SEA gain vs. refEQ (%)", fontsize=6.8)
    ax2.tick_params(axis="y", labelsize=6.2); ax2.set_ylim(-36, 48)
    ax2.set_title("Mesh sensitivity across 5 refined pairs", fontsize=7.3, fontweight="bold")
    ax2.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5); ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper left", fontsize=5.5)
    ax2.text(-0.18, 1.07, "b", transform=ax2.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    fig.tight_layout(w_pad=1.9)
    fig.savefig(OUT_DIR / "Fig6_s5_b1_equal_mass_reversals_v3_2.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Fig6_s5_b1_equal_mass_reversals_v3_2.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig6_s5_b1_equal_mass_reversals_v3_2.{pdf,png}")


if __name__ == "__main__":
    make_fig1_v3_2()
    make_fig2_v3_2()
    make_fig3_v3_2()
    make_fig5_v3_2()
    make_fig6_v3_2()
