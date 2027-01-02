"""Consistency audit: every number in the hand-written result tables of REPORT.md (main text)
is recomputed from the result files and compared, cell by cell, within the rounding shown."""
import os, re, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plots as P, analysis_v2 as A
from calib import block_bootstrap

REPORT = os.path.join(P.HERE, '..', 'report', 'REPORT.md')
NUM = re.compile(r'[−+-]?\d+(?:[  ]\d{3})*(?:\.\d+)?(?:e[−+-]?\d+)?')


def nums(cell):
    out = []
    for m in NUM.findall(cell.replace('−', '-')):
        out.append(float(m.replace(' ', '').replace(' ', '')))
    return out


def table(after_header):
    """Rows (list of cells) of the first markdown table whose header starts with `after_header`."""
    L = open(REPORT, encoding='utf-8').read().split('# Appendix B')[0].split('\n')
    for i, l in enumerate(L):
        if l.strip().startswith('| ' + after_header):
            rows = []
            for r in L[i + 2:]:
                if not r.strip().startswith('|'): break
                rows.append([c.strip() for c in r.strip().strip('|').split('|')])
            return rows
    raise KeyError(after_header)


ISSUES = []; CHECKED = [0]


def check(where, shown, expected):
    """shown: number as printed; expected: recomputed; tolerance = half a unit of the printed precision."""
    CHECKED[0] += 1
    s = f'{shown}'
    dec = len(s.split('.')[1]) if '.' in s and 'e' not in s else 0
    tol = 0.5 * 10 ** (-dec) + 1e-9 if 'e' not in s else abs(expected) * 0.06
    if abs(shown - expected) > tol: ISSUES.append(f'{where}: shown {shown}, recomputed {expected:.5g}')


def cell_numbers(cell): return nums(re.sub(r'\(.*?\)|coverage \d+ %', '', cell))


def main():
    A.exp1(); A.exp2(); A.exp3(); A.exp5(); A.exp6(); A.exp7(); A.exp8()
    R1, A2, S, B, best = A.exp1.R, A.exp2.A, A.exp3.S, A.exp3.B, A.exp3.best
    mean = lambda arrs: float(np.mean([a.mean() for a in arrs]))
    # ---- Exp. 1 parity table
    lab = {'Syn²Pre graded, independent': 'syn2pre_graded_indep', 'Syn²Pre hard, live': 'syn2pre_hard_live', 'Syn²Pre hard, independent': 'syn2pre_hard_indep',
           'Syn²Pre graded, live': 'syn2pre_graded_live', 'Kneser–Ney': 'kneser_ney', 'LSTM': 'lstm', 'Transformer': 'transformer', 'Bayes optimum': 'bayes'}
    for r in table('parity: accuracy / calibrated log-loss'):
        m = lab[re.sub(r'\*', '', r[0]).strip()]
        for N, c in zip([100, 300, 1000, 3000, 10000], r[1:]):
            a, l = cell_numbers(c.replace('*', ''))
            check(f'Exp1 {m} N={N} acc', a, mean(R1[('parity', N, m)]['acc'])); check(f'Exp1 {m} N={N} ll', l, mean(R1[('parity', N, m)]['cal']))
    # ---- Exp. 2 table (N = 4000)
    lab = {'Syn²Pre independent': ('syn2pre_indep', 'syn2pre_abs'), 'Syn²Pre-Δ independent': ('syn2pre_delta_indep', 'syn2pre_delta'),
           'Syn²Pre live': ('syn2pre_live', 'syn2pre_abs_live'), 'Gaussian process': ('gaussian_process',) * 2, 'Echo state network': ('esn',) * 2,
           'NVAR': ('nvar_poly', 'nvar'), 'LSTM': ('lstm',) * 2, 'Persistence': ('persistence',) * 2}
    for r in table('N = 4000'):
        mg, lz = lab[r[0]]; c = [cell_numbers(x.replace('*', '')) for x in r[1:]]
        check(f'Exp2 {r[0]} MG clean', c[0][0], np.mean(A2[('mackey_glass', 0.0, mg, 'nrmse')][4000]))
        check(f'Exp2 {r[0]} MG noise', c[1][0], np.mean(A2[('mackey_glass', 0.05, mg, 'nrmse')][4000]))
        check(f'Exp2 {r[0]} Lorenz', c[2][0], np.mean(A2[('lorenz', 0., lz, 'nrmse')][4000]))
        if c[3]: check(f'Exp2 {r[0]} VPT', c[3][0], np.mean(A2[('lorenz', 0., lz, 'vpt')][4000]))
    # ---- Exp. 3 table
    old = {r['N']: r['results'] for r in P.load('exp3_text.json') if 'order' not in r}
    lab = {'Syn²Pre ★: accuracy / calibrated bpc': None, 'Kneser–Ney: accuracy / bpc': 'kneser_ney', 'LSTM: accuracy / bpc': 'lstm', 'Transformer: accuracy / bpc': 'transformer'}
    for r in table('N chars'):
        m = lab[r[0]]
        for N, c in zip([2000, 8000, 32000, 128000, 391186], r[1:]):
            v = cell_numbers(c.replace('*', ''))
            if not v: continue
            if m is None: e = S[(N, best[N], 'hard_live')]['cal']
            elif N <= 32000: e = B[(N, m)]['cal']
            else: e = old[N][m]
            check(f'Exp3 {r[0]} N={N} acc', v[0], e['acc']); check(f'Exp3 {r[0]} N={N} bpc', v[1], e['bpc'])
    for r in table('Syn²Pre ★ minus'):
        b = {'Kneser–Ney': 'kneser_ney', 'LSTM': 'lstm', 'Transformer': 'transformer'}[r[0]]
        for N, c in zip([2000, 8000, 32000], r[1:]):
            d = np.mean(S[(N, best[N], 'hard_live')]['acc_pp'] - B[(N, b)]['acc_pp']) * 100
            check(f'Exp3 diff {b} N={N}', cell_numbers(c)[0], d)
    # ---- Exp. 5 table
    t = {'parity N=300, accuracy': 'parity_300', 'Mackey–Glass, NRMSE': 'mg', 'Lorenz-63, NRMSE': 'lorenz'}
    for r in table('task | variant'):
        task = t[r[0]]; v = r[1].split(' (')[0].replace(', ', '_').replace('independent', 'indep'); met = 'acc' if task.startswith('parity') else 'nrmse'
        for cond, c in zip(('full', 'psi_off', 'b2_off', 'both_off'), r[2:]):
            check(f'Exp5 {task} {v} {cond}', cell_numbers(c.replace('*', ''))[0], np.mean(A.exp5.A[(task, v, met, cond)]))
    # ---- Exp. 6 table
    lab = {v: k for k, v in A.INF_LAB.items()}
    for r in table('infilling accuracy'):
        m = lab[r[0]]
        for N, c in zip([300, 1000, 3000], r[1:]):
            check(f'Exp6 {m} N={N}', cell_numbers(c.replace('*', ''))[0], mean(A.exp6.R[(N, m)]['acc']))
    # ---- Exp. 8 table
    T = A.exp8.T
    lab = {'Syn²Pre graded, independent': 'syn2pre_graded_indep', 'Syn²Pre hard, live': 'syn2pre_hard_live'}
    for r in table('accuracy | parity N=100'):
        for (src, N), c in zip([(s, n) for s in ('parity', 'pfa') for n in (100, 300, 1000)], r[1:]):
            v = cell_numbers(c.replace('*', ''))
            if r[0] in lab: check(f'Exp8 {r[0]} {src} {N}', v[0], mean(R1[(src, N, lab[r[0]])]['acc']))
            else:
                k = 'lstm' if r[0].startswith('LSTM') else 'transformer'
                check(f'Exp8 {k} default {src} {N}', v[0], mean(R1[(src, N, k)]['acc'])); check(f'Exp8 {k} tuned {src} {N}', v[1], mean(T[(k, src, N)]['acc']))
    # ---- Exp. 7 (printed for inspection)
    d = A.exp7.d
    print('Exp7 check: syn 2k', d['syn2pre_text'][1]['train_s'], 's; 16k', d['syn2pre_text'][-1]['train_s'] / 60, 'min; extrap 391k',
          d['syn2pre_text'][-1]['train_s'] * (391186 / 16000) ** d['syn2pre_text_slope'] / 3600, 'h; KN 391k', d['kneser_ney'][-1]['train_s'])
    print(f'{CHECKED[0]} numbers checked, {len(ISSUES)} inconsistencies')
    for i in ISSUES: print('  ', i)
    json.dump(dict(checked=CHECKED[0], issues=ISSUES), open(os.path.join(P.RES, 'audit_report.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
