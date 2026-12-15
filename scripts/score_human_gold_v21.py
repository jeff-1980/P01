"""Comprehensive Human-vs-LLM scoring, 3-class L2 audit, disagreement export, and full-corpus calibration for P01 v2.1.

Reads (read-only):
  - human_gold_40_blind - 副本.csv (Yi Wang blind scores, n=40)
  - human_gold_40_key.csv          (hidden LLM majority votes, n=40)
  - D:/audit_data/_baseline_r42_g3/coding_majority.csv      (n=177 PDF corpus)
  - D:/audit_data/_baseline_r42_g3/xml_coding_majority.csv  (n=64 XML corpus)
  - D:/audit_data/_baseline_r42_g3/coding_{1,2,3}.csv & xml_coding_{1,2,3}.csv
  - D:/audit_data/_baseline_r42_g3/selfcheck_g3.jsonl       (n=20 pre-frozen PDF self-check)

Outputs (written into human_gold_40/ without modifying original files):
  - human_gold_40_metrics_v21.json
  - human_gold_40_metrics_v21.csv
  - human_gold_40_disagreements_v21.csv
  - human_gold_40_audit_report_v21.md
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest

DIR = os.path.dirname(os.path.abspath(__file__))
BASE = r'D:\audit_data\_baseline_r42_g3'

BLIND_CSV = os.path.join(DIR, 'human_gold_40_blind - 副本.csv')
KEY_CSV = os.path.join(DIR, 'human_gold_40_key.csv')

OUT_JSON = os.path.join(DIR, 'human_gold_40_metrics_v21.json')
OUT_CSV = os.path.join(DIR, 'human_gold_40_metrics_v21.csv')
OUT_DIFF_CSV = os.path.join(DIR, 'human_gold_40_disagreements_v21.csv')
OUT_MD = os.path.join(DIR, 'human_gold_40_audit_report_v21.md')

SEED = 42
B_BOOT = 2000


def load_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def binary_metrics(pairs: list[tuple[str, str]]) -> dict[str, float | int]:
    """Compute binary metrics treating Human as gold reference and LLM as prediction."""
    tp = sum(1 for h, m in pairs if h == '1' and m == '1')
    fp = sum(1 for h, m in pairs if h == '0' and m == '1')
    fn = sum(1 for h, m in pairs if h == '1' and m == '0')
    tn = sum(1 for h, m in pairs if h == '0' and m == '0')
    n = tp + fp + fn + tn
    if n == 0:
        return {
            'n': 0, 'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0,
            'acc': float('nan'), 'prec': float('nan'), 'rec': float('nan'),
            'f1': float('nan'), 'kappa': float('nan'), 'pabak': float('nan'),
            'human_rate': float('nan'), 'llm_rate': float('nan'),
            'mcnemar_p': float('nan'),
        }
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kap = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else (1.0 if abs(po - 1.0) < 1e-12 else 0.0)
    pabak = 2.0 * po - 1.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    rec = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    if (tp + fp) > 0 and (tp + fn) > 0 and (prec + rec) > 0:
        f1 = 2.0 * prec * rec / (prec + rec)
    elif (tp + fp) > 0 or (tp + fn) > 0:
        f1 = 0.0
    else:
        f1 = float('nan')
    mcnemar_p = float(binomtest(min(fp, fn), fp + fn, 0.5).pvalue) if (fp + fn) > 0 else 1.0
    return {
        'n': n, 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'acc': po, 'prec': prec, 'rec': rec, 'f1': f1,
        'kappa': kap, 'pabak': pabak,
        'human_rate': (tp + fn) / n, 'llm_rate': (tp + fp) / n,
        'mcnemar_p': mcnemar_p,
    }


def l2_three_class_metrics(pairs: list[tuple[str, str]]) -> dict[str, object]:
    """Compute 3-class (0 / 1 / NA) L2 agreement and NA-vs-applicable metrics."""
    labels = ('0', '1', 'NA')
    n = len(pairs)
    cm = {h: {m: 0 for m in labels} for h in labels}
    for h, m in pairs:
        cm[h][m] += 1
    po = sum(cm[l][l] for l in labels) / n if n else float('nan')
    ch = Counter(h for h, _ in pairs)
    cm_tot = Counter(m for _, m in pairs)
    pe = sum(ch[l] * cm_tot[l] for l in labels) / (n * n) if n else float('nan')
    kap3 = (po - pe) / (1.0 - pe) if n and abs(1.0 - pe) > 1e-12 else (1.0 if abs(po - 1.0) < 1e-12 else 0.0)
    pabak3 = (3.0 * po - 1.0) / 2.0 if n else float('nan')

    # NA agreement (1 = NA, 0 = applicable {0,1})
    na_pairs = [('1' if h == 'NA' else '0', '1' if m == 'NA' else '0') for h, m in pairs]
    na_bin = binary_metrics(na_pairs)
    return {
        'n': n,
        'confusion_matrix': cm,
        'acc': po,
        'kappa_3class': kap3,
        'pabak_3class': pabak3,
        'na_acc': na_bin['acc'],
        'na_tp': na_bin['tp'],
        'na_fp': na_bin['fp'],
        'na_fn': na_bin['fn'],
        'na_tn': na_bin['tn'],
        'na_kappa': na_bin['kappa'],
        'na_pabak': na_bin['pabak'],
    }


def boot_ci(vals: list[float]) -> tuple[float, float, int]:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    if not clean:
        return float('nan'), float('nan'), 0
    lo, hi = np.percentile(clean, [2.5, 97.5])
    return float(lo), float(hi), len(clean)


def bootstrap_group(rows: list[dict[str, str]], seed: int = SEED, B: int = B_BOOT) -> dict[str, object]:
    """Run paper-level bootstrap (seed=42, B=2000) across L1, L2 binary, L2 3-class, L3."""
    rng = random.Random(seed)
    n = len(rows)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]

    out: dict[str, object] = {}
    for ep in ('L1', 'L2', 'L3'):
        pt_pairs = [(r[f'{ep}_h'], r[f'{ep}_m']) for r in rows if r[f'{ep}_h'] in ('0', '1') and r[f'{ep}_m'] in ('0', '1')]
        pt = binary_metrics(pt_pairs)
        boot_stats = defaultdict(list)
        for idxs in draws:
            sub = [rows[i] for i in idxs]
            ps = [(r[f'{ep}_h'], r[f'{ep}_m']) for r in sub if r[f'{ep}_h'] in ('0', '1') and r[f'{ep}_m'] in ('0', '1')]
            bm = binary_metrics(ps)
            for k in ('acc', 'prec', 'rec', 'f1', 'kappa', 'pabak'):
                boot_stats[k].append(float(bm[k]))
        cis = {}
        for k in ('acc', 'prec', 'rec', 'f1', 'kappa', 'pabak'):
            lo, hi, n_val = boot_ci(boot_stats[k])
            cis[k] = {'point': pt[k], 'ci_low': lo, 'ci_high': hi, 'n_valid_boot': n_val}
        out[ep] = {'point': pt, 'ci': cis}

    # L2 3-class + NA
    pt3 = l2_three_class_metrics([(r['L2_h'], r['L2_m']) for r in rows])
    boot3 = defaultdict(list)
    for idxs in draws:
        sub = [rows[i] for i in idxs]
        m3 = l2_three_class_metrics([(r['L2_h'], r['L2_m']) for r in sub])
        for k in ('acc', 'kappa_3class', 'pabak_3class', 'na_acc', 'na_kappa', 'na_pabak'):
            boot3[k].append(float(m3[k]))
    cis3 = {}
    for k in ('acc', 'kappa_3class', 'pabak_3class', 'na_acc', 'na_kappa', 'na_pabak'):
        lo, hi, n_val = boot_ci(boot3[k])
        cis3[k] = {'point': pt3[k], 'ci_low': lo, 'ci_high': hi, 'n_valid_boot': n_val}
    out['L2_3class'] = {'point': pt3, 'ci': cis3}
    return out


def post_stratified_calibration(
    rows: list[dict[str, str]],
    pop_pdf: list[dict[str, str]],
    pop_xml: list[dict[str, str]],
    selfcheck_rows: list[dict[str, object]] | None = None,
    seed: int = SEED,
    B: int = B_BOOT,
) -> dict[str, object]:
    """Calibrate full-corpus (n=241) human-equivalent prevalence via exact (cohort, L1_llm, L2_llm) post-stratification."""
    pop_cells = Counter()
    pop_map = {}
    for coh, rs in (('PDF', pop_pdf), ('XML', pop_xml)):
        for r in rs:
            pop_cells[(coh, r['L1'].strip(), r['L2'].strip())] += 1
            pop_map[r['paper_id']] = (coh, r['L1'].strip(), r['L2'].strip(), r['L3'].strip())

    samp_by_cell: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        samp_by_cell[(r['cohort'], r['L1_m'], r['L2_m'])].append(r)

    def eval_calib(cell_dict: dict[tuple[str, str, str], list[dict[str, str]]], coh_filter: tuple[str, ...]) -> dict[str, float]:
        l1_h = l1_d = l3_h = l3_d = l2_h = l2_d = 0.0
        l1_m = l2_m = l3_m = 0.0
        for cell, Nh in pop_cells.items():
            if cell[0] not in coh_filter:
                continue
            sr = cell_dict[cell]
            w = Nh / len(sr)
            for r in sr:
                l1_d += w
                l3_d += w
                if r['L1_h'] == '1':
                    l1_h += w
                if r['L1_m'] == '1':
                    l1_m += w
                if r['L3_h'] == '1':
                    l3_h += w
                if r['L3_m'] == '1':
                    l3_m += w
                if r['L2_h'] in ('0', '1'):
                    l2_d += w
                    if r['L2_h'] == '1':
                        l2_h += w
                if r['L2_m'] in ('0', '1'):
                    if r['L2_m'] == '1':
                        l2_m += w
        return {
            'L1_human_cal': l1_h / l1_d, 'L1_llm_weighted': l1_m / l1_d,
            'L2_human_cal': l2_h / l2_d, 'L2_llm_weighted': l2_m / l2_d,
            'L3_human_cal': l3_h / l3_d, 'L3_llm_weighted': l3_m / l3_d,
        }

    pt = {
        name: eval_calib(samp_by_cell, flt)
        for name, flt in (('Merged', ('PDF', 'XML')), ('PDF', ('PDF',)), ('XML', ('XML',)))
    }

    rng = random.Random(seed)
    boot_vals = {name: defaultdict(list) for name in ('Merged', 'PDF', 'XML')}
    for _ in range(B):
        bs_cells = {c: [rng.choice(sr) for _ in range(len(sr))] for c, sr in samp_by_cell.items()}
        for name, flt in (('Merged', ('PDF', 'XML')), ('PDF', ('PDF',)), ('XML', ('XML',))):
            est = eval_calib(bs_cells, flt)
            for ep in ('L1', 'L2', 'L3'):
                boot_vals[name][ep].append(est[f'{ep}_human_cal'])

    out: dict[str, object] = {}
    for name, pop_subset in (('Merged', pop_pdf + pop_xml), ('PDF', pop_pdf), ('XML', pop_xml)):
        raw_llm = {}
        for ep in ('L1', 'L2', 'L3'):
            app = [r for r in pop_subset if r[ep].strip() in ('0', '1')]
            k = sum(1 for r in app if r[ep].strip() == '1')
            raw_llm[ep] = {'k': k, 'n': len(app), 'rate': k / len(app)}
        ep_res = {}
        for ep in ('L1', 'L2', 'L3'):
            lo, hi, n_val = boot_ci(boot_vals[name][ep])
            ep_res[ep] = {
                'raw_llm_rate': raw_llm[ep]['rate'],
                'raw_llm_k': raw_llm[ep]['k'],
                'raw_llm_n': raw_llm[ep]['n'],
                'calibrated_human_rate': pt[name][f'{ep}_human_cal'],
                'ci_low': lo,
                'ci_high': hi,
                'n_valid_boot': n_val,
            }
        out[name] = ep_res

    # Sensitivity check: pool human_gold_40 with non-overlapping selfcheck_g3 (n=59 unique)
    if selfcheck_rows:
        pooled_map = {r['paper_id']: dict(r) for r in rows}
        for s in selfcheck_rows:
            pid = str(s['paper_id'])
            if pid not in pooled_map:
                coh, l1m, l2m, l3m = pop_map[pid]
                pooled_map[pid] = {
                    'paper_id': pid, 'cohort': coh,
                    'L1_h': str(s['L1']), 'L2_h': str(s['L2']), 'L3_h': str(s['L3']),
                    'L1_m': l1m, 'L2_m': l2m, 'L3_m': l3m,
                }
        pooled_cells: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
        for r in pooled_map.values():
            pooled_cells[(r['cohort'], r['L1_m'], r['L2_m'])].append(r)
        p_merged = eval_calib(pooled_cells, ('PDF', 'XML'))
        p_pdf = eval_calib(pooled_cells, ('PDF',))
        out['pooled_n59_sensitivity'] = {
            'n_unique_papers': len(pooled_map),
            'Merged': {ep: p_merged[f'{ep}_human_cal'] for ep in ('L1', 'L2', 'L3')},
            'PDF': {ep: p_pdf[f'{ep}_human_cal'] for ep in ('L1', 'L2', 'L3')},
        }
    return out


def classify_disagreement(bno: str, pid: str, coh: str, ep: str, h: str, m: str) -> str:
    """Assign verified forensic root-cause category based on coder evidence and coder_in audit."""
    if ep == 'L3' and pid == 'Q162':
        return 'blind_stripping_deleted_zenodo_doi'
    if ep == 'L3' and pid == 'Q008':
        return 'pdftotext_missed_joss_sidebar_urls'
    if ep == 'L3' and pid == 'X011':
        return 'codebook_threshold_general_data_vs_cad_explicit'
    if ep == 'L2' and pid == 'Q168':
        return 'japanese_pdf_pdftotext_mojibake_missed_mesh'
    if ep == 'L2' and pid == 'Q015':
        return 'borderline_loading_rate_vs_fig4_bc'
    if ep == 'L1' and pid == 'X047':
        return 'llm_solved_eq3_for_d_vs_human_strict_explicit_value'
    if ep == 'L1' and coh == 'XML':
        return 'xml_missing_figures_shape_ambiguity'
    if ep == 'L1' and pid in ('Q103', 'Q096', 'Q079'):
        return 'borderline_unreported_secondary_dim_or_blend_rule'
    return 'other'


def main() -> None:
    blind = load_csv(BLIND_CSV)
    key_map = {r['blind_no']: r for r in load_csv(KEY_CSV)}
    pop_pdf = load_csv(os.path.join(BASE, 'coding_majority.csv'))
    pop_xml = load_csv(os.path.join(BASE, 'xml_coding_majority.csv'))
    pdf_maj_map = {r['paper_id']: r for r in pop_pdf}
    xml_maj_map = {r['paper_id']: r for r in pop_xml}

    pdf_coders = [{r['paper_id']: r for r in load_csv(os.path.join(BASE, f'coding_{i}.csv'))} for i in (1, 2, 3)]
    xml_coders = [{r['paper_id']: r for r in load_csv(os.path.join(BASE, f'xml_coding_{i}.csv'))} for i in (1, 2, 3)]
    selfcheck = [json.loads(line) for line in open(os.path.join(BASE, 'selfcheck_g3.jsonl'), encoding='utf-8')]

    rows = []
    for br in blind:
        bno = br['blind_no'].strip()
        kr = key_map[bno]
        assert br['paper_id'].strip() == kr['paper_id'].strip()
        assert br['cohort'].strip() == kr['cohort'].strip()
        rows.append({
            'blind_no': bno,
            'paper_id': br['paper_id'].strip(),
            'cohort': br['cohort'].strip(),
            'year': br['year'].strip(),
            'journal': br['journal'].strip(),
            'openalex_id': br['openalex_id'].strip(),
            'notes': br['notes'].strip(),
            'L1_h': br['L1_human'].strip(),
            'L2_h': br['L2_human'].strip(),
            'L3_h': br['L3_human'].strip(),
            'L1_m': kr['L1_llm'].strip(),
            'L2_m': kr['L2_llm'].strip(),
            'L3_m': kr['L3_llm'].strip(),
        })

    # 1. Cohort agreement + bootstrap CIs
    metrics_by_cohort = {
        'Merged': bootstrap_group(rows, seed=SEED, B=B_BOOT),
        'PDF': bootstrap_group([r for r in rows if r['cohort'] == 'PDF'], seed=SEED, B=B_BOOT),
        'XML': bootstrap_group([r for r in rows if r['cohort'] == 'XML'], seed=SEED, B=B_BOOT),
    }

    # 2. Disagreements export
    disagreements = []
    for r in rows:
        pid, coh, bno = r['paper_id'], r['cohort'], r['blind_no']
        maj = pdf_maj_map[pid] if coh == 'PDF' else xml_maj_map[pid]
        coders = pdf_coders if coh == 'PDF' else xml_coders
        for ep, vcol in (('L1', 'v1'), ('L2', 'v2'), ('L3', 'v3')):
            h, m = r[f'{ep}_h'], r[f'{ep}_m']
            if h != m:
                direction = 'LLM_underreport_FN' if (h == '1' and m == '0') else (
                    'LLM_overreport_FP' if (h == '0' and m == '1') else f'NA_mismatch_{h}_vs_{m}'
                )
                ev_list = []
                for idx, cd in enumerate(coders, 1):
                    cr = cd.get(pid, {})
                    ev_list.append(f'c{idx}={cr.get(ep)} ({cr.get(ep + "_evidence", "")})')
                disagreements.append({
                    'blind_no': bno,
                    'paper_id': pid,
                    'cohort': coh,
                    'year': r['year'],
                    'journal': r['journal'],
                    'endpoint': ep,
                    'human_label': h,
                    'llm_label': m,
                    'direction': direction,
                    'llm_votes': maj[vcol],
                    'root_cause_category': classify_disagreement(bno, pid, coh, ep, h, m),
                    'human_notes': r['notes'],
                    'llm_evidence': ' || '.join(ev_list),
                })

    with open(OUT_DIFF_CSV, 'w', newline='', encoding='utf-8-sig') as f:
        fields = [
            'blind_no', 'paper_id', 'cohort', 'year', 'journal', 'endpoint',
            'human_label', 'llm_label', 'direction', 'llm_votes',
            'root_cause_category', 'human_notes', 'llm_evidence',
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(disagreements)

    # 3. Directional bias summary across all 11 discordant endpoint cells and 10 unique papers
    n_fn_tot = sum(1 for d in disagreements if d['direction'] == 'LLM_underreport_FN')
    n_fp_tot = sum(1 for d in disagreements if d['direction'] == 'LLM_overreport_FP')
    pooled_cell_binom_p = float(binomtest(min(n_fn_tot, n_fp_tot), n_fn_tot + n_fp_tot, 0.5).pvalue)

    # 4. Post-stratified full-corpus calibration
    calib = post_stratified_calibration(rows, pop_pdf, pop_xml, selfcheck_rows=selfcheck, seed=SEED, B=B_BOOT)

    # 5. Write flat summary CSV
    csv_rows = []
    for coh in ('Merged', 'PDF', 'XML'):
        res = metrics_by_cohort[coh]
        for ep in ('L1', 'L2', 'L3'):
            pt = res[ep]['point']
            ci = res[ep]['ci']
            csv_rows.append({
                'cohort': coh, 'endpoint': ep, 'n': pt['n'],
                'tp': pt['tp'], 'fp': pt['fp'], 'fn': pt['fn'], 'tn': pt['tn'],
                'acc': f"{pt['acc']:.4f}", 'acc_ci': f"[{ci['acc']['ci_low']:.3f}, {ci['acc']['ci_high']:.3f}]",
                'prec': f"{pt['prec']:.4f}", 'prec_ci': f"[{ci['prec']['ci_low']:.3f}, {ci['prec']['ci_high']:.3f}]",
                'rec': f"{pt['rec']:.4f}", 'rec_ci': f"[{ci['rec']['ci_low']:.3f}, {ci['rec']['ci_high']:.3f}]",
                'f1': f"{pt['f1']:.4f}", 'f1_ci': f"[{ci['f1']['ci_low']:.3f}, {ci['f1']['ci_high']:.3f}]",
                'kappa': f"{pt['kappa']:.4f}", 'kappa_ci': f"[{ci['kappa']['ci_low']:.3f}, {ci['kappa']['ci_high']:.3f}]",
                'pabak': f"{pt['pabak']:.4f}", 'pabak_ci': f"[{ci['pabak']['ci_low']:.3f}, {ci['pabak']['ci_high']:.3f}]",
                'mcnemar_p': f"{pt['mcnemar_p']:.4f}",
            })
    with open(OUT_CSV, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    summary = {
        'seed': SEED,
        'bootstrap_B': B_BOOT,
        'n_total': len(rows),
        'n_perfect_all3_endpoints': sum(
            1 for r in rows if r['L1_h'] == r['L1_m'] and r['L2_h'] == r['L2_m'] and r['L3_h'] == r['L3_m']
        ),
        'total_cell_agreement': {
            'matched_cells': 120 - len(disagreements),
            'total_cells': 120,
            'rate': (120 - len(disagreements)) / 120.0,
        },
        'directional_bias': {
            'total_disagreements': len(disagreements),
            'llm_underreport_fn': n_fn_tot,
            'llm_overreport_fp': n_fp_tot,
            'pooled_cell_binom_p': pooled_cell_binom_p,
        },
        'metrics_by_cohort': metrics_by_cohort,
        'full_corpus_calibration': calib,
        'disagreements': disagreements,
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 6. Write concise Markdown audit report
    md = [
        '# P01 v2.1 Human Gold-Standard (n = 40) Calibration & Disagreement Audit\n',
        f'- **Sample**: 40 stratified papers (20 PDF + 20 XML, `seed=20261127`); bootstrap `seed={SEED}, B={B_BOOT}`.',
        f'- **Exact endpoint-cell agreement**: {120 - len(disagreements)}/120 ({(120 - len(disagreements))/120*100:.1f}%); '
        f'papers with 3/3 endpoint match: {summary["n_perfect_all3_endpoints"]}/40 ({summary["n_perfect_all3_endpoints"]/40*100:.1f}%).\n',
        '## 1. Binary Agreement Metrics (Human = Reference, LLM = Prediction)\n',
        '| Cohort | Endpoint | n | TP / FP / FN / TN | Acc (95% CI) | Prec (95% CI) | Rec (95% CI) | F1 (95% CI) | kappa (95% CI) | PABAK (95% CI) | McNemar p |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for coh in ('Merged', 'PDF', 'XML'):
        for ep in ('L1', 'L2', 'L3'):
            pt = metrics_by_cohort[coh][ep]['point']
            ci = metrics_by_cohort[coh][ep]['ci']
            def fmt(k, pct=False):
                v, lo, hi = ci[k]['point'], ci[k]['ci_low'], ci[k]['ci_high']
                if math.isnan(v):
                    return 'NA'
                if pct:
                    return f'{v*100:.1f}% ({lo*100:.1f}-{hi*100:.1f}%)'
                return f'{v:.3f} ({lo:.3f}-{hi:.3f})'
            md.append(
                f"| {coh} | {ep} | {pt['n']} | {pt['tp']}/{pt['fp']}/{pt['fn']}/{pt['tn']} | "
                f"{fmt('acc', True)} | {fmt('prec')} | {fmt('rec')} | {fmt('f1')} | {fmt('kappa')} | {fmt('pabak')} | {pt['mcnemar_p']:.4f} |"
            )

    md.append('\n## 2. L2 3-Class (0 / 1 / NA) Audit & NA Agreement\n')
    for coh in ('Merged', 'PDF', 'XML'):
        pt3 = metrics_by_cohort[coh]['L2_3class']['point']
        ci3 = metrics_by_cohort[coh]['L2_3class']['ci']
        cm = pt3['confusion_matrix']
        md.append(
            f"- **{coh} (n={pt3['n']})**: Acc = {pt3['acc']*100:.1f}% ({ci3['acc']['ci_low']*100:.1f}-{ci3['acc']['ci_high']*100:.1f}%), "
            f"3-class kappa = {pt3['kappa_3class']:.3f} ({ci3['kappa_3class']['ci_low']:.3f}-{ci3['kappa_3class']['ci_high']:.3f}), "
            f"3-class PABAK = {pt3['pabak_3class']:.3f} ({ci3['pabak_3class']['ci_low']:.3f}-{ci3['pabak_3class']['ci_high']:.3f}), "
            f"NA agreement = {pt3['na_acc']*100:.1f}% (NA matched: {pt3['na_tp']}/{pt3['na_tp']+pt3['na_fn']}, kappa_NA = {pt3['na_kappa']:.3f}). "
            f"Matrix (H rows 0/1/NA vs M cols 0/1/NA): "
            f"0->[{cm['0']['0']},{cm['0']['1']},{cm['0']['NA']}], "
            f"1->[{cm['1']['0']},{cm['1']['1']},{cm['1']['NA']}], "
            f"NA->[{cm['NA']['0']},{cm['NA']['1']},{cm['NA']['NA']}]."
        )

    md.append('\n## 3. Directional Bias & Post-Stratified Full-Corpus Calibration (n = 241)\n')
    md.append(
        f'- **Directional bias**: {n_fn_tot} of {len(disagreements)} discordant endpoint cells are `Human=1, LLM=0` '
        f'(LLM conservative under-reporting) vs {n_fp_tot} `Human=0, LLM=1` (pooled binomial p = {pooled_cell_binom_p:.4f}).'
    )
    for coh in ('Merged', 'PDF', 'XML'):
        md.append(f'- **{coh} post-stratified calibration**:')
        for ep in ('L1', 'L2', 'L3'):
            c = calib[coh][ep]
            md.append(
                f"  - {ep}: Raw LLM = {c['raw_llm_k']}/{c['raw_llm_n']} ({c['raw_llm_rate']*100:.1f}%) -> "
                f"Calibrated Human = {c['calibrated_human_rate']*100:.1f}% "
                f"(95% stratified bootstrap CI: {c['ci_low']*100:.1f}%-{c['ci_high']*100:.1f}%)"
            )
    p59 = calib['pooled_n59_sensitivity']
    md.append(
        f"- **Sensitivity pooling `human_gold_40` + non-overlapping `selfcheck_g3` (n={p59['n_unique_papers']} unique papers)**: "
        f"Merged L1 = {p59['Merged']['L1']*100:.1f}%, L2 = {p59['Merged']['L2']*100:.1f}%, L3 = {p59['Merged']['L3']*100:.1f}% "
        f"(PDF L1 = {p59['PDF']['L1']*100:.1f}%, L2 = {p59['PDF']['L2']*100:.1f}%, L3 = {p59['PDF']['L3']*100:.1f}%)."
    )

    md.append('\n## 4. All Human-vs-LLM Disagreements (n = 11 cells across 10 papers)\n')
    md.append('| Blind | Paper | Cohort | Endpoint | Human | LLM | Votes | Root Cause |')
    md.append('| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |')
    for d in disagreements:
        md.append(
            f"| {d['blind_no']} | {d['paper_id']} | {d['cohort']} | {d['endpoint']} | "
            f"{d['human_label']} | {d['llm_label']} | `{d['llm_votes']}` | `{d['root_cause_category']}` |"
        )

    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')

    print(open(OUT_MD, encoding='utf-8').read())


if __name__ == '__main__':
    main()
