# P01: Unreported Conventions and Unmatched Baselines Invert Claimed Mechanical Gains in Architected and Bio-Inspired Structures

Reproducibility package (`v3.0`) for:

> **Yi Wang**, *Unreported conventions and unmatched baselines invert claimed mechanical gains in architected and bio-inspired structures* (College of Engineering, Lishui University, China; ORCID: `0009-0003-3433-4981`).

## Repository Structure

- `manuscript/` — LaTeX source (`main_v3_0.tex`), Crossref-verified bibliography (`references_v3.bib`, 60 entries), supplementary tables (`supplementary_tables_S1_S2_v2_1.tex`, `supplementary_table_S3_v2_2.tex`), and compiled PDF (`main_v3_0.pdf`, 24 pages, 6 main figures).
- `figures/` — All 6 publication figures in vector `.pdf` and 600 DPI `.png` (plus `Fig1_hero_overview_v3.svg`).
- `scripts/` — Figure generation (`plot_fig1_hero_v3.py`, `plot_fig1_overview_and_fig2_v23.py`, `plot_all_5_figs.py`) and blinded human gold-standard scoring / full-corpus remediation scripts (`score_human_gold_v21.py`, `score_human_gold_v22.py`).
- `data/literature_audit/` — Preregistration protocol (`PREREG_G3.md`), 12-item PDF/XML missingness tables, 40-paper blinded human gold-standard scores and key, full-corpus PyMuPDF L3 remediation census (`n = 241`), and `PDF (L1=1, L2=0)` (`N = 50`) split-vote audit.
- `data/fe_benchmarks/` — Matrix-free `float64` GPU TPMS homogenization sweep (`fe_gpu_v4_results.csv`), K2 30-point LHS simple-tube summary (`k2opt_summary_h0.5.csv`), and B1 equal-mass honeycomb comparison (`b1_equal_mass_comparison.csv`).
- `SHA256SUMS.txt` & `verify_checksums.py` — Automated cryptographic integrity check across all archived artifacts.

## Key Verified Results (`v3.0`)

1. **Preregistered Literature Audit (`n = 241`: 177 PDF + 64 Europe PMC XML)**:
   - Geometric reconstructability (**L1**): `41.5%` (`100/241`, 95% Wilson CI `35.5–47.8%`).
   - Full simulation replicability (**L2**): `4.8%` raw (`9/186`) → **`5.9%`** remediated (`11/186`, 95% CI `3.3–10.3%`; `12.4%` even when excusing software version).
   - Open CAD/FE/code sharing (**L3**): `5.8%` raw (`14/241`) → **`6.6%`** strict (`16/241`, `4.1–10.5%`) / **`9.5%`** broad (`23/241`, `6.4–13.9%`).
   - **40-paper blinded human gold standard** (post-remediation `112/120 = 93.3%`): L1 $\kappa = 0.700$, L2 binary $\kappa = 0.910$ (3-class $\kappa_3 = 0.958$, NA `100%`), L3 $\kappa = 0.875$ (PABAK $= 0.950$).
2. **Full-Tensor `float64` GPU TPMS Homogenization & `64^3` Heaviside TO**:
   - Omitted `sheet` vs. `skeletal` conventions induce `1.36–6.57×` uniaxial stiffness discrepancies and invert rankings under uniaxial $E_{[100]}$ (restored under isotropic $E_{\text{VRH}}$).
   - `64^3` Heaviside GPU-TO cubic plate-lattices reach `98.2–98.6%` $K_{\text{HS}}$ and `91.1–92.6%` $E_{\text{HS}}$ ($M_{\text{nd}} = 0.026\text{--}0.038$).
3. **Explicit-Dynamic Bio-Inspired Replications (OpenCourant)**:
   - Reversals under equal-mass / pre-densification baselines: K9 `-3.5%`, K4 `-11.3%`, B1 `snail` `-27.9%`, `spider` `-12.0%`, `grass2` `-8.3%`.
   - Verified equal-mass gains: K2 `EC4` `+18.8–19.5%` (vs. 30-pt LHS simple tubes), B1 `bamboo` `+11.4%`, B1 `wavy` `+31.4%`.

## Verify Integrity

```bash
python verify_checksums.py
```

## License

MIT License (see `LICENSE`).
