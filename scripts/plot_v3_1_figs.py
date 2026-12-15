"""Generate v3.1 forensic-remediated figures (600 DPI PNG + vector PDF/SVG):
  1. Fig1_hero_overview_v3_1: Unifies kappa (0.70-0.91 binary), adds B1 hier1 & pomelo (all 10 cases),
     and labels reversals accurately ("Baseline/protocol reversal", fixing K4 mislabeling).
  2. Fig4_gpu_to_vs_tpms_hs_v3_1: Adds I-WP sheet (all 5 TPMS families plotted) and annotates
     GPU-TO Zener anisotropy A_0.2 = 0.470 explicitly.
  3. Fig5_s5_tube_replications_v3_1: Fixes Panel b inset y-axis overlap and clarifies K9 v=10 m/s primary.

Preserves all prior figure files untouched.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle

OUT_DIR = Path(r"C:\Users\ThinkPad\claude_project\r42_s5_figures")
GPU_V5 = Path(r"C:\Users\ThinkPad\claude_project\r42_fe_gpu_v4_export\v5_full_tensor")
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
# 1. FIGURE 1 HERO OVERVIEW v3.1 (180 x 114 mm)
# =====================================================================
def make_fig1_v3_1():
    W, H = 180.0, 114.0
    fig = plt.figure(figsize=(W * MM_TO_IN, H * MM_TO_IN))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, facecolor="#FFFFFF", edgecolor="none", zorder=0))

    # Panel a (y = 72..112.5)
    add_rbox(ax, 1.5, 72.0, 177.0, 40.5, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(3.5, 110.5, "a", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(8.0, 110.3, "Why claimed mechanical gains fail replication vs. our three-layer audit",
            fontsize=7.8, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    cols = [
        {"title": "Omitted conventions", "sub": "TPMS type, density rule,\ncontact gap unstated",
         "tag": "1.36–6.57× stiffness gap", "tag_fc": "#FCE8E6", "tag_tc": "#991B1B"},
        {"title": "Unmatched baselines", "sub": "Lighter reference or\npost-densification stroke",
         "tag": "Up to −27.9% reversal", "tag_fc": "#FCE8E6", "tag_tc": "#991B1B"},
        {"title": "Missing artifacts", "sub": "FE version (61.8%) &\nCAD/FE repos (93.4%) absent",
         "tag": "5.9% L2 reproducible", "tag_fc": "#FEF3C7", "tag_tc": "#92400E"},
        {"title": "This study (3-layer audit)", "sub": "Preregistered audit + GPU-TO\n+ equal-mass explicit FE",
         "tag": "Separates artifact vs. gain", "tag_fc": "#DBEAFE", "tag_tc": "#1E40AF"},
    ]
    x0, col_w = 3.5, 173.0 / 4.0
    for i, col in enumerate(cols):
        cx = x0 + i * col_w
        mid = cx + col_w / 2.0
        is_ours = (i == 3)
        if is_ours:
            add_rbox(ax, cx + 1.0, 73.5, col_w - 2.0, 32.5, fc="#EEF4FB", ec="#3B82F6", lw=0.85, r=1.8, zorder=2)
        if i > 0:
            ax.plot([cx, cx], [74.0, 105.5], color="#94A3B8", lw=0.65, ls=(0, (3, 2.5)), zorder=2)
        ax.text(mid, 104.2, col["title"], fontsize=7.2, fontweight="bold",
                ha="center", va="top", color="#1E3A8A" if is_ours else "#111827", zorder=4)
        ax.text(mid, 98.8, col["sub"], fontsize=6.2, ha="center", va="top",
                color="#374151", linespacing=1.28, zorder=4)

        if i == 0:
            add_rbox(ax, mid - 15.5, 82.2, 13.0, 6.2, fc="#FFFFFF", ec=BLUE, lw=0.7, r=1.0, zorder=3)
            ax.text(mid - 9.0, 85.3, "Sheet", fontsize=5.8, fontweight="bold", ha="center", va="center", color=BLUE, zorder=4)
            ax.text(mid, 85.3, "≠", fontsize=8.0, fontweight="bold", ha="center", va="center", color=RED, zorder=4)
            add_rbox(ax, mid + 2.5, 82.2, 13.0, 6.2, fc="#FFFFFF", ec=ORANGE, lw=0.7, r=1.0, zorder=3)
            ax.text(mid + 9.0, 85.3, "Skeletal", fontsize=5.8, fontweight="bold", ha="center", va="center", color=ORANGE, zorder=4)
        elif i == 1:
            ax.add_patch(Rectangle((mid - 13.5, 82.5), 11.0, 5.8, fc="#94A3B8", ec="#475569", lw=0.6, zorder=3))
            ax.text(mid - 8.0, 85.4, "Claimed", fontsize=5.6, ha="center", va="center", color="#FFFFFF", fontweight="bold", zorder=4)
            add_arrow(ax, mid - 2.0, 85.4, mid + 2.5, 85.4, color=RED, lw=0.95, ms=7, zorder=4)
            ax.add_patch(Rectangle((mid + 3.0, 82.5), 11.5, 5.8, fc="#FEE2E2", ec=RED, lw=0.7, zorder=3))
            ax.text(mid + 8.75, 85.4, "Equal-m", fontsize=5.6, ha="center", va="center", color=RED, fontweight="bold", zorder=4)
        elif i == 2:
            for j, (bh, bl, bc) in enumerate([(6.2, "L1", BLUE), (1.5, "L3", CYAN), (1.3, "L2", ORANGE)]):
                bx = mid - 12.0 + j * 9.0
                ax.add_patch(Rectangle((bx, 82.5), 6.0, bh, fc=bc, ec="none", alpha=0.88, zorder=3))
                ax.text(bx + 3.0, 81.8, bl, fontsize=5.4, ha="center", va="top", color="#374151", zorder=4)
            ax.plot([mid - 13.0, mid + 13.5], [82.5, 82.5], color="#475569", lw=0.6, zorder=3)
        else:
            for j, (lbl, ec_) in enumerate([("Audit", BLUE), ("GPU-TO", "#C79A3B"), ("FE", GREEN)]):
                bx = mid - 18.0 + j * 13.2
                add_rbox(ax, bx, 82.2, 10.2, 6.2, fc="#FFFFFF", ec=ec_, lw=0.75, r=1.0, zorder=3)
                ax.text(bx + 5.1, 85.3, lbl, fontsize=5.6, fontweight="bold", ha="center", va="center", color="#111827", zorder=4)
                if j < 2:
                    add_arrow(ax, bx + 10.3, 85.3, bx + 13.0, 85.3, color=SLATE, lw=0.8, ms=6, zorder=4)

        add_rbox(ax, mid - 18.5, 74.8, 37.0, 5.2, fc=col["tag_fc"], ec="none", lw=0, r=1.3, zorder=3)
        ax.text(mid, 77.4, col["tag"], fontsize=5.9, fontweight="bold", ha="center", va="center", color=col["tag_tc"], zorder=4)

    funnel = Polygon([(134.5, 72.0), (177.0, 72.0), (146.0, 64.2), (34.0, 64.2)],
                     closed=True, facecolor="#DBEAFE", edgecolor="none", alpha=0.55, zorder=1)
    ax.add_patch(funnel)
    add_arrow(ax, 90.0, 71.5, 90.0, 64.6, color="#3B82F6", lw=1.1, ms=8.5, zorder=3)

    # Panel b (y = 1.5..63.8)
    add_rbox(ax, 1.5, 1.5, 111.0, 62.3, fc="#F8FAFC", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(3.5, 62.2, "b", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(8.0, 62.0, "Three-layer evidence architecture (audit, homogenization, & explicit FE)",
            fontsize=7.5, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    layers = [
        {"x": 3.3, "w": 33.4, "fc": "#EEF4FB", "ec": "#6B93C4", "hdr_c": "#1E3A8A",
         "title": "Layer 1: Literature Audit", "fig": "Fig. 2 · Tables S3–S5",
         "boxes": [
             ("241 OA lattice papers", "177 PDF + 64 Europe PMC XML"),
             ("12-item frozen codebook", "3-LLM majority + PyMuPDF"),
             ("40-paper blind human gold", "93.3% match; κ = 0.70–0.91"),
         ]},
        {"x": 40.3, "w": 33.4, "fc": "#FEF6E2", "ec": "#C79A3B", "hdr_c": "#92400E",
         "title": "Layer 2: GPU Homogenization", "fig": "Figs. 3–4 · Table S1",
         "boxes": [
             ("5 TPMS families (float64)", r"$64^3$–$128^3$ voxel FE; $C_{11}, C_{12}, C_{44}$"),
             ("Convention & percolation", "Sheet vs. skeletal; thin-wall"),
             ("64³ Heaviside GPU-TO", r"91–93% $E_{\mathrm{HS}}$; $A_{0.2}=0.47$"),
         ]},
        {"x": 77.3, "w": 33.4, "fc": "#FDF0EA", "ec": "#C97A5B", "hdr_c": "#9A3412",
         "title": "Layer 3: Explicit Dynamics", "fig": "Figs. 5–6 · Table S2",
         "boxes": [
             ("4 bio-inspired crash studies", "K9, K4, K2 tubes; B1 honeycombs"),
             ("OpenCourant equal-mass FE", r"Avalle $\delta_d$, Igap=3, refEQ match"),
             ("30-pt LHS & mesh check", r"Simple-tube baseline; $h = 0.5$ mm"),
         ]},
    ]
    for idx, lay in enumerate(layers):
        lx, lw_ = lay["x"], lay["w"]
        add_rbox(ax, lx, 3.8, lw_, 52.8, fc=lay["fc"], ec=lay["ec"], lw=0.8, r=1.8, zorder=2)
        ax.text(lx + lw_ / 2, 55.0, lay["title"], fontsize=6.7, fontweight="bold", ha="center", va="top", color=lay["hdr_c"], zorder=4)
        ax.text(lx + lw_ / 2, 50.6, lay["fig"], fontsize=5.7, ha="center", va="top", color="#4B5563", zorder=4)
        for bi, (b_main, b_sub) in enumerate(lay["boxes"]):
            by = 35.4 - bi * 14.2
            add_rbox(ax, lx + 1.8, by, lw_ - 3.6, 11.4, fc="#FFFFFF", ec="#475569", lw=0.65, r=1.3, zorder=3)
            ax.text(lx + lw_ / 2, by + 7.7, b_main, fontsize=5.95, fontweight="bold", ha="center", va="center", color="#111827", zorder=4)
            ax.text(lx + lw_ / 2, by + 3.2, b_sub, fontsize=5.2, ha="center", va="center", color="#4B5563", zorder=4)
        if idx < 2:
            add_arrow(ax, lx + lw_ + 0.3, 30.2, lx + lw_ + 3.3, 30.2, color=SLATE, lw=1.05, ms=7.2, zorder=5)

    add_arrow(ax, 112.6, 30.2, 114.9, 30.2, color=SLATE, lw=1.05, ms=7.2, zorder=5)

    # Panel c: ALL 10 replicated geometries (including B1 hier1 & pomelo; accurate legend for K4!)
    add_rbox(ax, 115.0, 1.5, 63.5, 62.3, fc="#FFFFFF", ec="#CBD5E1", lw=0.7, r=2.2, zorder=1)
    ax.text(117.0, 62.2, "c", fontsize=9.5, fontweight="bold", va="top", ha="left", color="#000000", zorder=5)
    ax.text(121.2, 62.0, "Claimed vs. fair-baseline SEA (%)",
            fontsize=7.3, fontweight="bold", va="top", ha="left", color="#111827", zorder=5)

    ax_c = fig.add_axes([133.5 / W, 15.2 / H, 42.5 / W, 35.5 / H])
    ax_c.set_facecolor("none")

    # All 10 replicated cases (verified from exported CSVs; K4 marked with * as equal-mass protocol reversal)
    cases = [
        ("B1 snail",    +21.7, -27.9),
        ("B1 spider",   +29.4, -12.0),
        ("K4 bamboo*",  +26.9, -11.3),
        ("B1 grass2",   +40.2,  -8.3),
        ("K9 conical",   +8.6,  -3.5),
        ("B1 hier1",    +38.1, +11.1),
        ("B1 bamboo",   +26.9, +11.4),
        ("B1 pomelo",   +47.3, +12.0),
        ("K2 EC4",      +68.5, +18.8),
        ("B1 wavy",     +23.7, +31.4),
    ]
    labels = [c[0] for c in cases]
    claimed = np.array([c[1] for c in cases])
    equalm = np.array([c[2] for c in cases])
    y_pos = np.arange(len(cases))

    ax_c.axvspan(-36, 0, color="#FEE2E2", alpha=0.45, zorder=0)
    ax_c.axvline(0, color="#111827", lw=0.75, zorder=2)
    for yi, cl, eq in zip(y_pos, claimed, equalm):
        ax_c.plot([cl, eq], [yi, yi], color=RED if eq < 0 else GREEN, lw=0.95, alpha=0.85, zorder=2)

    ax_c.scatter(claimed, y_pos, marker="s", s=12, facecolor="#94A3B8", edgecolor="#475569",
                 lw=0.45, label="Paper claimed", zorder=3)
    neg = equalm < 0
    ax_c.scatter(equalm[neg], y_pos[neg], marker="o", s=15, facecolor=RED, edgecolor="#FFFFFF",
                 lw=0.35, label="Reversal (equal-m/prot.)", zorder=4)
    ax_c.scatter(equalm[~neg], y_pos[~neg], marker="o", s=15, facecolor=GREEN, edgecolor="#FFFFFF",
                 lw=0.35, label="Verified gain", zorder=4)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels, fontsize=5.3, color="#111827")
    ax_c.set_xlim(-35, 74)
    ax_c.set_xticks([-30, 0, 30, 60])
    ax_c.tick_params(axis="x", labelsize=5.5, pad=1.2)
    ax_c.tick_params(axis="y", length=1.8, pad=1.8)
    ax_c.set_xlabel("SEA change vs. baseline (%)", fontsize=5.8, labelpad=1.2, color="#111827")
    ax_c.spines["left"].set_linewidth(0.6)
    ax_c.spines["bottom"].set_linewidth(0.6)
    ax_c.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.43, 1.21),
        ncol=2, fontsize=4.85, handletextpad=0.22, columnspacing=0.45, borderaxespad=0,
    )

    add_rbox(ax, 117.5, 3.0, 58.5, 5.5, fc="#1E293B", ec="none", lw=0, r=1.3, zorder=3)
    ax.text(146.75, 5.75, "6-item Minimal Reproducibility Checklist (Table 1)",
            fontsize=5.7, fontweight="bold", ha="center", va="center", color="#FFFFFF", zorder=4)

    for ext in ("pdf", "svg"):
        fig.savefig(OUT_DIR / f"Fig1_hero_overview_v3_1.{ext}")
    fig.savefig(OUT_DIR / "Fig1_hero_overview_v3_1.png", dpi=600)
    plt.close(fig)
    print("Saved Fig1_hero_overview_v3_1.{pdf,svg,png}")


# =====================================================================
# 2. FIGURE 4 (GPU-TO vs ALL 5 TPMS families + GPU-TO A_0.2=0.47)
# =====================================================================
def make_fig4_v3_1():
    to_rows = list(csv.DictReader(open(GPU_V5 / "to_3d_v2/to_3d_v2_res64_summary.csv")))
    to_b = {r["rho_nom"]: r for r in to_rows if r["obj"] == "bulk"}
    tpms_rows = list(csv.DictReader(open(GPU_V5 / "tpms_fe_v5_full_tensor_res64.csv")))
    by_k = {(r["kind"], r["rho_nom"], r["style"], r["t_conv"], int(r["res"])): r for r in tpms_rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(180.0 * MM_TO_IN, 74.0 * MM_TO_IN),
                                   gridspec_kw={"width_ratios": [1.38, 1.0]})
    rhos = ["0.10", "0.20", "0.30", "0.40"]
    r_num = np.array([0.10, 0.20, 0.30, 0.40])
    r_fine = np.linspace(0.05, 0.43, 100)
    K0 = 1.0 / (3.0 * (1.0 - 0.6))
    G0 = 1.0 / (2.0 * 1.3)
    K_hs = (4 * r_fine * K0 * G0) / (4 * G0 + 3 * (1 - r_fine) * K0)
    G_hs = (r_fine * G0 * (9 * K0 + 8 * G0)) / (9 * K0 + 8 * G0 + 6 * (1 - r_fine) * (K0 + 2 * G0))
    E_hs = (9 * K_hs * G_hs) / (3 * K_hs + G_hs)

    ax1.plot(r_fine, E_hs, color=DARK, ls="--", lw=1.4, label=r"Isotropic HS bound $E_{\mathrm{HS}}$")
    e_to = [float(to_b[r]["E_VRH_bin"]) for r in rhos]
    ax1.plot(r_num, e_to, color=ORANGE, marker="*", ms=7.8, lw=1.8,
             label=r"$64^3$ GPU-TO ($E_{\mathrm{VRH}}$, $A_{0.2}=0.47$)")

    ax1.text(
        0.422, 0.010,
        "64³ Heaviside GPU-TO (ρ = 0.20–0.40)\n"
        "K = 98.2–98.6% $K_{\\mathrm{HS}}$\n"
        "$E_{\\mathrm{VRH}}$ = 91.1–92.6% $E_{\\mathrm{HS}}$\n"
        "Anisotropy $A_{0.2}$ = 0.47; $M_{\\mathrm{nd}}$ = 0.026–0.038",
        fontsize=5.6, color="#9A3412", fontweight="bold", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFF7F0", edgecolor=ORANGE, lw=0.75, alpha=0.95),
    )

    for fam, st, col, mk, ls in [
        ("diamond", "sheet", BLUE, "s", "-"),
        ("gyroid", "sheet", GREEN, "o", "-"),
        ("neovius", "sheet", AMBER, "v", "-"),
        ("primitive", "sheet", PURPLE, "^", "-"),
        ("iwp", "sheet", CYAN, "D", "-"),
        ("gyroid", "skeletal", GREEN, "o", ":"),
    ]:
        ys = [float(by_k[(fam, r, st, "volume_fraction", 64)]["E_VRH"]) for r in rhos]
        a20 = float(by_k[(fam, "0.20", st, "volume_fraction", 64)]["Zener_A"])
        lbl_fam = "I-WP" if fam == "iwp" else fam.capitalize()
        ax1.plot(r_num, ys, color=col, marker=mk, ms=3.8, lw=1.15, ls=ls,
                 label=f"{lbl_fam} {st} ($A_{{0.2}}={a20:.2f}$)")

    ax1.set_xlabel("Relative density ρ", fontsize=7.2)
    ax1.set_ylabel(r"Polycrystalline VRH modulus $E_{\mathrm{VRH}} / E_s$", fontsize=7.2)
    ax1.tick_params(labelsize=6.4)
    ax1.set_xlim(0.07, 0.43)
    ax1.set_ylim(0, 0.275)
    ax1.set_title(r"64³ GPU-TO vs. all 5 TPMS families ($E_{\mathrm{VRH}}$ vs. $E_{\mathrm{HS}}$)", fontsize=7.6, fontweight="bold")
    ax1.yaxis.grid(True, ls="--", alpha=0.32, lw=0.6)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD", fontsize=5.35, loc="upper left", labelspacing=0.25)
    ax1.text(-0.15, 1.07, "a", transform=ax1.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    mask = np.load(GPU_V5 / "to_3d_v2/to_bulk_rho20_res64.npy")
    proj = mask.mean(axis=2)
    im = ax2.imshow(proj.T, origin="lower", cmap="Blues", vmin=0, vmax=1.0, aspect="equal")
    ax2.contour(mask[:, :, 32].T.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.0)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Through-thickness solid fraction", fontsize=6.6)
    cbar.ax.tick_params(labelsize=6.0)
    ax2.set_xticks([0, 32, 63])
    ax2.set_yticks([0, 32, 63])
    ax2.tick_params(labelsize=6.4)
    ax2.set_xlabel("Voxel x (res = 64)", fontsize=7.2)
    ax2.set_ylabel("Voxel y (res = 64)", fontsize=7.2)
    ax2.set_title("64³ TO cell (ρ=0.20; K=98.2%, $E_{\\mathrm{VRH}}$=91.1% HS)\nOrange contour: z=32 ($A_{0.2}=0.47$, $M_{\\mathrm{nd}}=0.026$)",
                  fontsize=6.9, fontweight="bold")
    ax2.text(-0.20, 1.07, "b", transform=ax2.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "Fig4_gpu_to_vs_tpms_hs_v3_1.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Fig4_gpu_to_vs_tpms_hs_v3_1.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig4_gpu_to_vs_tpms_hs_v3_1.{pdf,png}")


# =====================================================================
# 3. FIGURE 5 (Explicit tube replications — fix Panel b inset overlap)
# =====================================================================
def make_fig5_v3_1():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(180.0 * MM_TO_IN, 64.0 * MM_TO_IN))

    def load_fd(path):
        xs, ys = [], []
        with open(path) as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                xs.append(float(row[0])); ys.append(float(row[1]))
        return np.array(xs), np.array(ys)

    k9_dir = S5_DIR / "K9/curves"
    if not k9_dir.exists():
        k9_dir = Path(r"D:\s5_fe_export\K9\curves")
    x0, f0 = load_fd(k9_dir / "fd_T0_h1.3_v10.csv")
    x5, f5 = load_fd(k9_dir / "fd_T5_h1.3_v10.csv")
    ax1.plot(x0, f0, color=BLUE, lw=1.1, label="CST (straight ref.)")
    ax1.plot(x5, f5, color=ORANGE, lw=1.1, label="CCT5 (cone 5°)")
    ax1.axvline(77.5, color=DARK, ls="--", lw=0.85)
    ax1.axvspan(77.5, 105, color="#FDECEC", alpha=0.55)
    ax1.set_xlim(0, 105)
    ax1.set_ylim(0, 75)
    ax1.text(79.5, 48, "Densification\npenalty tail\n(up to 5.2 MN)", fontsize=5.4, color="#A02020", fontweight="bold")
    ax1.text(3.5, 57, "Pre-densif. (0–77.5 mm, v=10 m/s):\nEA −3.5% (paper: +8.6%)", fontsize=5.3,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F7F7F7", ec="#CCCCCC", lw=0.6))
    ax1.set_xlabel("Crush displacement δ (mm)", fontsize=6.8)
    ax1.set_ylabel("Axial force F (kN)", fontsize=6.8)
    ax1.tick_params(labelsize=6.0)
    ax1.set_title("K9: Densification & EA reversal", fontsize=7.2, fontweight="bold")
    ax1.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5)
    ax1.legend(frameon=False, loc="lower left", fontsize=5.6)
    ax1.text(-0.18, 1.08, "a", transform=ax1.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    # Panel b: K4 (move inset right so y-label never overlaps main spine!)
    k4_rows = {r["case"]: r for r in csv.DictReader(open(S5_DIR / "K4/main_igap3/k4_summary.csv"))}
    k4g0_rows = {r["case"]: r for r in csv.DictReader(open(S5_DIR / "K4/sensitivity_constgap2mm/k4_summary.csv"))}
    bars_k4 = ["SCT\n(no diaph.)", "BSCT\n(bamboo)", "CT\n(equal-m)"]
    sea_k4 = [float(k4_rows["SCT_h1.3_v10"]["SEA_0_ds_J_per_g"]),
              float(k4_rows["BSCT_h1.3_v10"]["SEA_0_ds_J_per_g"]),
              float(k4_rows["CT_h1.3_v10"]["SEA_0_ds_J_per_g"])]
    b_k4 = ax2.bar(np.arange(3), sea_k4, width=0.50, color=[GRAY, ORANGE, BLUE], alpha=0.90)
    for bar, v in zip(b_k4, sea_k4):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax2.annotate("−11.3% vs CT\n(paper: +26.9%)", xy=(1.08, sea_k4[1] + 3.0), xytext=(1.22, 57.0),
                 arrowprops=dict(arrowstyle="->", color="#A02020", lw=0.8), fontsize=5.4, color="#A02020", fontweight="bold")
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(bars_k4, fontsize=6.0)
    ax2.set_ylabel("Specific energy absorption SEA (J/g)", fontsize=6.8)
    ax2.tick_params(axis="y", labelsize=6.0)
    ax2.set_ylim(0, 75)
    ax2.set_title("K4: Protocol reversal vs. equal-m CT", fontsize=7.2, fontweight="bold")
    ax2.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5)
    ax2.set_axisbelow(True)

    # Cleanly shifted inset (y=0.67 gives generous gap above 34.8 bar label!)
    axin = ax2.inset_axes([0.18, 0.67, 0.33, 0.28])
    ipcf_g3 = float(k4_rows["BSCT_h1.3_v10"]["IPCF_kN"])
    ipcf_g0 = float(k4g0_rows["BSCT_h1.3_v10"]["IPCF_kN"])
    axin.bar([0, 1], [ipcf_g3, ipcf_g0], color=[GREEN, RED], width=0.52)
    axin.set_xticks([0, 1])
    axin.set_xticklabels(["Igap=3", "Igap=0"], fontsize=5.1)
    axin.set_ylabel("IPCF (kN)", fontsize=5.1, labelpad=1.0)
    axin.set_ylim(0, 285)
    axin.text(0, ipcf_g3 + 10, f"{ipcf_g3:.0f}", ha="center", fontsize=5.0)
    axin.text(1, ipcf_g0 + 10, f"{ipcf_g0:.0f}", ha="center", fontsize=5.0, color="#A02020", fontweight="bold")
    axin.set_title("Gap artifact", fontsize=5.4, pad=1.5)
    axin.tick_params(axis="y", labelsize=4.9, pad=1.0)
    ax2.text(-0.20, 1.08, "b", transform=ax2.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    # Panel c: K2
    k2_opt = {r["case"]: r for r in csv.DictReader(open(S5_DIR / "K2_optbase/k2opt_summary_h0.5.csv"))}
    sea_p05 = float(k2_opt["P05_h0.5"]["SEA_J_per_g"])
    sea_p30 = float(k2_opt["P30_h0.5"]["SEA_J_per_g"])
    labs_k2 = ["Paper CT\n(claimed)", "Equal-m\nCT161", "Best rib\nP05", "Best dbl\nP30", "Bio EC4\n(h=0.5)"]
    vals_k2 = [19.38, 24.84, sea_p05, sea_p30, 30.96]
    b_k2 = ax3.bar(np.arange(5), vals_k2, width=0.58, color=["#BDBDBD", BLUE, CYAN, CYAN, GREEN], alpha=0.92)
    for bar, v in zip(b_k2, vals_k2):
        ax3.text(bar.get_x() + bar.get_width()/2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax3.annotate("+18.8% genuine\nvs. best simple\n(paper: +68.5%)", xy=(4, 30.96), xytext=(1.35, 33.8),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.85), fontsize=5.4, color="#006B4E", fontweight="bold")
    ax3.set_xticks(np.arange(5))
    ax3.set_xticklabels(labs_k2, fontsize=5.4)
    ax3.set_ylabel("SEA at 0–20 mm crush (J/g)", fontsize=6.8)
    ax3.tick_params(axis="y", labelsize=6.0)
    ax3.set_ylim(0, 42)
    ax3.set_title("K2: Inflated claim vs. +19% gain", fontsize=7.2, fontweight="bold")
    ax3.yaxis.grid(True, ls="--", alpha=0.32, lw=0.5)
    ax3.set_axisbelow(True)
    ax3.text(-0.20, 1.08, "c", transform=ax3.transAxes, fontsize=9.2, fontweight="bold", va="top", ha="left")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "Fig5_s5_tube_replications_v3_1.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "Fig5_s5_tube_replications_v3_1.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig5_s5_tube_replications_v3_1.{pdf,png}")


if __name__ == "__main__":
    make_fig1_v3_1()
    make_fig4_v3_1()
    make_fig5_v3_1()
