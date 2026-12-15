# P01 v2.2 Remediation Audit Summary (L3 Full-Corpus Census & L2 Split-Vote / Mojibake Resolution)

## 1. Repair 1 — Exhaustive 241-Paper L3 Census (PyMuPDF URIs + Unstripped Text + XML)

- **Raw LLM L3**: Merged 14/241 (5.8%, 95% Wilson CI 3.5-9.5%) | PDF 12/177 (6.8%) | XML 2/64 (3.1%).
- **Remediated strict L3** (+`Q008` JOSS sidebar + `Q075` Zenodo FE models): Merged **16/241 (6.6%, 95% CI 4.1-10.5%)** | PDF 14/177 (7.9%) | XML 2/64 (3.1%).
- **Remediated broad L3 (any open data/code repository link)** (+6 stripped PDF general-data repos + `X011`): Merged **23/241 (9.5%, 95% CI 6.4-13.9%)** | PDF 20/177 (11.3%) | XML 3/64 (4.7%).

## 2. Repair 2 — Full `PDF (L1=1, L2=0)` (N=50) Split-Vote & PyMuPDF Audit

- Out of N=50 papers in `PDF (L1=1, L2=0)`, only **2** had a split LLM L2 vote (`Q015`, `Q168`), and BOTH landed by chance in the n=4 gold-set draw (exact hypergeometric p = 0.0049).
- All remaining **48** papers had unanimous `[0,0,0]` LLM votes: 31 missed 2-6 FE items, 12 missed only `I8_software_version` (**0/12** had any software version in direct PyMuPDF full-PDF check), and 5 missed only `I7` material or `I10` mesh.
- **Remediated strict L2 (census)**: Merged **11/186 (5.9%, 95% Wilson CI 3.3-10.3%)** | PDF 8/142 (5.6%) | XML 3/44 (6.8%).

## 3. Human Gold-Standard (n = 40) Agreement: Raw vs Pipeline-Remediated

| Version / Endpoint | n | TP/FP/FN/TN | Acc (95% CI) | Prec (95% CI) | Rec (95% CI) | F1 (95% CI) | kappa (95% CI) | PABAK (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Merged L1 | 40 | 19/1/5/15 | 85.0% [72.5, 95.0] | 0.950 [0.833, 1.000] | 0.792 [0.609, 0.952] | 0.864 [0.727, 0.960] | 0.700 [0.450, 0.900] | 0.700 [0.450, 0.900] |
| Raw Merged L2 | 29 | 6/0/2/21 | 93.1% [82.1, 100.0] | 1.000 [1.000, 1.000] | 0.750 [0.375, 1.000] | 0.857 [0.545, 1.000] | 0.813 [0.472, 1.000] | 0.862 [0.643, 1.000] |
| Raw Merged L3 | 40 | 2/0/3/35 | 92.5% [82.5, 100.0] | 1.000 [1.000, 1.000] | 0.400 [0.000, 1.000] | 0.571 [0.000, 1.000] | 0.538 [0.000, 1.000] | 0.850 [0.650, 1.000] |
| Raw Merged L2 (3-cl.) | 40 | NA=100% (11/11) | 95.0% [87.5, 100.0] | --- | --- | --- | 0.916 [0.775, 1.000] | 0.925 [0.812, 1.000] |
| Remediated Merged L1 | 40 | 19/1/5/15 | 85.0% [72.5, 95.0] | 0.950 [0.833, 1.000] | 0.792 [0.609, 0.952] | 0.864 [0.727, 0.960] | 0.700 [0.450, 0.900] | 0.700 [0.450, 0.900] |
| Remediated Merged L2 | 29 | 7/0/1/21 | 96.6% [88.9, 100.0] | 1.000 [1.000, 1.000] | 0.875 [0.600, 1.000] | 0.933 [0.750, 1.000] | 0.910 [0.689, 1.000] | 0.931 [0.778, 1.000] |
| Remediated Merged L3 | 40 | 4/0/1/35 | 97.5% [92.5, 100.0] | 1.000 [1.000, 1.000] | 0.800 [0.333, 1.000] | 0.889 [0.500, 1.000] | 0.875 [0.481, 1.000] | 0.950 [0.850, 1.000] |
| Remediated Merged L2 (3-cl.) | 40 | NA=100% (11/11) | 97.5% [92.5, 100.0] | --- | --- | --- | 0.958 [0.863, 1.000] | 0.962 [0.888, 1.000] |
