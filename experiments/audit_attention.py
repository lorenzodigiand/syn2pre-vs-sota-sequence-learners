"""Consistency audit for Parts 4-5 and for the Italian report.

1. Every number in the hand-written tables of Parts 4-5 of REPORT.md is compared, within the rounding shown,
   with the tables that analysis_attn.py generates from the result files (results_attention.md) and with the
   raw latency / equivalence files (results/exp_latency.json, results/verify_fastsyn.json).
2. Headline numbers quoted in the prose of the summary, Parts 4-5 and the conclusion are recomputed.
3. REPORT_it.md is compared with REPORT.md: every table cell by cell, and the numbers of every section's prose
   as multisets (the Italian text was translated by hand, with decimal commas).
Run analysis_attn.py first (EXTRA=1) so that results_attention.md is current.
"""
import os, re, sys, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', 'report')
EN = open(os.path.join(ROOT, 'REPORT.md'), encoding='utf-8').read()
IT = open(os.path.join(ROOT, 'REPORT_it.md'), encoding='utf-8').read()
GEN = open(os.path.join(ROOT, 'tables', 'results_attention.md'), encoding='utf-8').read()
LAT = json.load(open(os.path.join(HERE, 'results', 'exp_latency.json')))
VER = json.load(open(os.path.join(HERE, 'results', 'verify_fastsyn.json')))
ISSUES, CHECKED = [], [0]
NUM = re.compile(r'(?<![A-Za-z_])[−-]?\d+(?:[  ]\d{3})*(?:[.,]\d+)?')


def nums(s, comma=False):
    s = s.replace('−', '-').replace('*', '')
    out = []
    for m in NUM.findall(s):
        m = m.replace(' ', '').replace(' ', '')
        if comma: m = m.replace(',', '.')
        elif ',' in m: m = m.replace(',', '')
        try: out.append(float(m))
        except ValueError: pass
    return out


def check(where, shown, expected):
    CHECKED[0] += 1
    s = shown if isinstance(shown, str) else repr(shown)
    dec = len(s.split('.')[1]) if '.' in s else 0
    tol = 0.5 * 10 ** (-dec) + 1e-9
    if abs(float(s) - expected) > tol: ISSUES.append(f'{where}: shown {s}, expected {expected:.5g}')


def md_tables(text):
    """All markdown tables of `text` as lists of rows (cells stripped)."""
    T, cur = [], []
    for line in text.split('\n'):
        if line.strip().startswith('|'):
            cur.append([c.strip() for c in line.strip().strip('|').split('|')])
        elif cur: T.append(cur); cur = []
    if cur: T.append(cur)
    return [[r for r in t if not set(''.join(r)) <= set('-: ')] for t in T]


def table_after(text, header_start):
    for t in md_tables(text):
        if t[0][0].startswith(header_start): return t[1:]
    raise KeyError(header_start)


def gen_table(title_part):
    sec = GEN.split('### ')
    for s in sec:
        if s.startswith(title_part): return md_tables(s)[0][1:]
    raise KeyError(title_part)


def shown_nums(cell):  # numbers as printed (strings), ignoring parentheses and bold
    cell = re.sub(r'\(.*?\)', '', cell).replace('*', '')
    return [m.replace(' ', '').replace(' ', '') for m in NUM.findall(cell.replace('−', '-'))]


def first_nums(cell): return [float(x) for x in shown_nums(cell)]


LABEL_FIX = {'exact-match': 'exact-match'}


def part4_5():
    P = EN.split('# Part 4 —')[1].split('# Part 6 —')[0]
    # 4.1 parity
    g = {r[0]: r[1:] for r in gen_table('Attention ablation — Exp. 1 parity')}
    for r in table_after(P, 'parity, accuracy'):
        lab = r[0].replace('*', '').strip()
        if lab.startswith('Kneser'):
            for j, c in enumerate(r[1:]):
                for name, v in zip(('Kneser–Ney n-gram', 'LSTM', 'Transformer'), shown_nums(c)):
                    check(f'4.1 {name} col{j}', v, first_nums(g[name][j])[0])
            continue
        for j, c in enumerate(r[1:]): check(f'4.1 {lab} col{j}', shown_nums(c)[0], first_nums(g[lab][j])[0])
    # 4.2 chaos, N = 4000 (last column)
    g = {(r[0], r[1]): r[2:] for r in gen_table('Attention ablation — Exp. 2')}
    for r in table_after(P, 'N = 4000, one-step NRMSE'):
        lab = r[0].replace('*', '').strip()
        for sysname, c in zip(('mg0.0', 'mg0.05', 'lorenz'), r[1:4]):
            check(f'4.2 {lab} {sysname}', shown_nums(c)[0], first_nums(g[(sysname, lab)][-1])[0])
        if shown_nums(r[4]): check(f'4.2 {lab} VPT', shown_nums(r[4])[0], first_nums(g[('lorenz', lab)][-1])[1])
    # 4.3 text
    g = {r[0]: r[1:] for r in gen_table('Attention ablation — Exp. 3 text')}
    for r in table_after(P, 'accuracy / calibrated bpc'):
        lab = r[0].strip(); key = lab if lab in g else {'Kneser–Ney': 'Kneser–Ney n-gram'}.get(lab, lab)
        for j, c in enumerate(r[1:]):
            for a, b in zip(shown_nums(c), first_nums(g[key][j])): check(f'4.3 {lab} col{j}', a, b)
    # 4.5 infilling, N = 3000
    g = {r[0]: r[1:] for r in gen_table('Attention ablation — Exp. 6')}
    names = {'soft': 'soft', 'top-1': 'top1', 'exact-match': 'hard', 'none': 'none'}
    for r in table_after(P, 'infilling accuracy'):
        lab = r[0].replace('*', '').strip(); v = shown_nums(r[1])
        if lab in names:
            check(f'4.5 {lab} 8', v[0], first_nums(g[names[lab]][-1])[0]); check(f'4.5 {lab} 5', v[1], first_nums(g[names[lab] + '_local'][-1])[0])
        else:
            for a, n in zip(v, ('bilstm_mlm', 'kn_bayes', 'transformer_mlm')): check(f'4.5 {n}', a, first_nums(g[n][-1])[0])
    # 5.1 equivalence table
    cases = ['parity_N1000_k6', 'pfa_N1000_k3', 'text_N2000_k3', 'mackey_glass_N500', 'lorenz_N300_k2']
    for r, case in zip(table_after(P, 'case'), cases):
        v = VER[case]; t = v['train_s']
        q = [w['query_ms']['original'] / w['query_ms']['fast'] for w in v['conds'].values()]
        n = shown_nums(r[1]); check(f'5.1 {case} witnesses', n[0], v['witnesses'])
        tr = re.findall(r'\d+\.\d+', r[2]); check(f'5.1 {case} train orig', tr[0], t['original']); check(f'5.1 {case} train fast', tr[1], t['fast'])
        check(f'5.1 {case} train ratio', tr[2], t['original'] / t['fast'])
        qs = re.findall(r'[\d.]+', r[3]); check(f'5.1 {case} q min', qs[0], min(q)); check(f'5.1 {case} q max', qs[1], max(q))
        md = max(w['max_abs_diff'] for w in v['conds'].values())
        if r[4].strip() == '0': CHECKED[0] += 1; (md == 0) or ISSUES.append(f'5.1 {case} max diff shown 0, is {md}')
        else:
            mant, ex = re.match(r'([\d.]+)·10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)', r[4]).groups()
            ex = -int(ex.translate(str.maketrans('⁻⁰¹²³⁴⁵⁶⁷⁸⁹', '-0123456789')))
            check(f'5.1 {case} max diff mantissa', mant, md * 10 ** (-ex) if False else md / 10 ** (-ex))
        CHECKED[0] += 1
        if not all(w.get('same_coverage', True) and w.get('top1_agreement', 1.0) == 1.0 for w in v['conds'].values()):
            ISSUES.append(f'5.1 {case}: not all identical')
    # 5.3 latency table (text_32000)
    m = {'Syn²Pre optimized, soft attention, B2 off': 'syn2pre_fast_soft_indep', 'Syn²Pre optimized, exact-match, B2 off': 'syn2pre_fast_hard_indep',
         'Syn²Pre optimized, soft attention, B2 on': 'syn2pre_fast_soft_live', 'Syn²Pre optimized, exact-match, B2 on': 'syn2pre_fast_hard_live',
         'Syn²Pre without ψ, exact-match, B2 off': 'syn2pre_fast_nopsi_hard_indep', 'Kneser–Ney (order 5)': 'kneser_ney',
         'LSTM (1.08M parameters)': 'lstm_1thr', 'Transformer (0.82M parameters)': 'transformer_1thr'}
    for r in table_after(P, 'English text, N = 32 000'):
        L = LAT['text_32000|' + m[r[0].replace('*', '').strip()]]
        tr = shown_nums(r[1])
        check(f'5.3 {r[0]} train', tr[0], L['train_s'] if 'train_s' in L else L['step_s'])
        check(f'5.3 {r[0]} p50', shown_nums(r[2])[0], L['median_ms'])
        mb = float(shown_nums(r[3])[0]); CHECKED[0] += 1
        if abs(mb - L['mem_mb']) > max(0.5, 0.06 * L['mem_mb']): ISSUES.append(f'5.3 {r[0]} MB: shown {mb}, measured {L["mem_mb"]:.1f}')


def claims():
    """Headline numbers quoted in the prose (summary, Parts 4-5, conclusion)."""
    g1 = {r[0]: [first_nums(c)[0] for c in r[1:]] for r in gen_table('Attention ablation — Exp. 1 parity')}
    g3 = {r[0]: [first_nums(c) for c in r[1:]] for r in gen_table('Attention ablation — Exp. 3 text')}
    t = {(int(r[0]), int(r[1])): float(r[2]) for r in gen_table('Exp. 3: training time')}
    C = [('soft − exact-match at N=100 (points)', '7.5', 100 * (g1['soft, B2 off'][0] - g1['exact-match, B2 off'][0])),
         ('max B2 cost on parity, soft (points)', '27', 100 * max(a - b for a, b in zip(g1['soft, B2 off'], g1['soft, B2 on']))),
         ('391k best Syn²Pre accuracy (%)', '67.1', 100 * max(v[-1][0] for k, v in g3.items() if not k.startswith(('Kneser', 'LSTM', 'Transformer')))),
         ('391k Kneser–Ney accuracy (%)', '69.7', 100 * g3['Kneser–Ney n-gram'][-1][0]),
         ('391k gap to KN (points)', '2.6', 100 * (g3['Kneser–Ney n-gram'][-1][0] - max(v[-1][0] for k, v in g3.items() if not k.startswith(('Kneser', 'LSTM', 'Transformer'))))),
         ('391k training time (h)', '2.1', max(v for (N, k), v in t.items() if N == 391186 and k == 3) / 3600),
         ('391k order-4 training time (h)', '3.3', max(v for (N, k), v in t.items() if N == 391186 and k == 4) / 3600),
         ('391k soft gain from order 4 (points)', '4.8', 100 * (g3['soft, B2 off'][-1][0] - 0.604)),
         ('32k text, fast train min (s)', '78', LAT['text_32000|syn2pre_fast_hard_indep']['train_s']),
         ('32k text, fast train max (s)', '89', max(LAT[f'text_32000|syn2pre_fast_{v}']['train_s'] for v in ('soft_indep', 'hard_indep', 'soft_live', 'hard_live', 'top1_indep', 'none_indep'))),
         ('no-ψ train 32k (s)', '0.44', LAT['text_32000|syn2pre_fast_nopsi_hard_indep']['train_s']),
         ('parallel exact q/s (thousands)', '78.5', LAT['text_32000|syn2pre_fast_hard_parallel16']['parallel_qps'] / 1e3),
         ('LSTM 8-thread speed-up over 1 thread', '3.4', LAT['text_32000|lstm_1thr']['step_s'] / LAT['text_32000|lstm_8thr']['step_s']),
         ('parity soft fast latency (ms)', '0.10', LAT['parity_1000|syn2pre_fast_soft_indep']['median_ms']),
         ('parity exact fast latency (ms)', '0.03', LAT['parity_1000|syn2pre_fast_hard_indep']['median_ms']),
         ('Transformer latency 1 thread (ms)', '3.9', LAT['text_32000|transformer_1thr']['median_ms'])]
    for name, shown, val in C:
        if val != val: continue
        check('claim ' + name, shown, val)


def italian():
    cut = lambda s, a: s.split(a)[0]
    en_t = md_tables(cut(EN, '# Appendix B')); it_t = md_tables(cut(IT, '# Appendice B'))
    if len(en_t) != len(it_t): ISSUES.append(f'IT: {len(it_t)} tables vs {len(en_t)} in English')
    for i, (a, b) in enumerate(zip(en_t, it_t)):
        na = [x for r in a for c in r for x in nums(c)]; nb = [x for r in b for c in r for x in nums(c, comma=True)]
        CHECKED[0] += 1
        if na != nb:
            d = [(x, y) for x, y in zip(na, nb) if x != y][:3]
            ISSUES.append(f'IT table {i + 1} ("{a[0][0][:40]}"): numbers differ, first {d or (len(na), len(nb))}')
    # prose, section by section (headings paired in order)
    def sections(text, stop):
        text = cut(text, stop); parts = re.split(r'\n(?=#{1,2} )', text)
        out = []
        for p in parts:
            body = '\n'.join(l for l in p.split('\n')[1:] if not l.strip().startswith('|') and not l.strip().startswith('!['))
            body = re.sub(r'```.*?```', '', body, flags=re.S)
            out.append((p.split('\n')[0], body))
        return out
    se, si = sections(EN, '# Appendix B'), sections(IT, '# Appendice B')
    if len(se) != len(si): ISSUES.append(f'IT: {len(si)} sections vs {len(se)}')
    for (he, be), (hi, bi) in zip(se, si):
        ce = collections.Counter(nums(be)); ci = collections.Counter(nums(bi, comma=True))
        CHECKED[0] += 1
        if ce != ci:
            ISSUES.append(f'IT prose "{he[:45]}" / "{hi[:45]}": only EN {sorted((ce - ci).elements())[:8]} | only IT {sorted((ci - ce).elements())[:8]}')


def extra():
    """Section 4.6 summary table and Section 3.10 headline numbers (Experiments 9 and 10)."""
    D = os.path.join(HERE, 'results', 'b2mix')
    def acc(src, N, cond, which):
        R = [json.load(open(os.path.join(D, f'exp1_{src}_s{s}_N{N}.json')))[cond] for s in range(3)]
        return float(np.mean([r['sweep'][str(r['chosen']) if which == 'mix' else which]['test_acc'] for r in R]))
    def nr(pat, N, which):
        R = [json.load(open(os.path.join(D, f'exp2_{pat}_s{s}.json')))['soft'] for s in range(3)]
        return float(np.exp(np.mean(np.log([r['sweep'][str(r['chosen']) if which == 'mix' else which]['test'] for r in R]))))
    rows = {'parity, soft attention, N = 100': lambda w: acc('parity', 100, 'soft', w), 'parity, soft attention, N = 1000': lambda w: acc('parity', 1000, 'soft', w),
            'noisy automaton, soft attention, N = 1000': lambda w: acc('pfa', 1000, 'soft', w), 'noisy automaton, exact-match, N = 100': lambda w: acc('pfa', 100, 'hard', w),
            'Mackey–Glass, 5 % noise, N = 4000 (NRMSE)': lambda w: nr('mg_N4000_noise0.05', 4000, w), 'Lorenz-63, N = 4000 (NRMSE)': lambda w: nr('lorenz_N4000', 4000, w)}
    T46 = [t for t in md_tables(EN) if 'B2 replaces (reference)' in t[0]]
    assert len(T46) == 1, 'Section 4.6 table not found'
    for r in T46[0][1:]:
        if r[0] not in rows: ISSUES.append(f'4.6 unknown row {r[0]}'); continue
        for c, w in zip(r[1:4], ('0.0', '1.0', 'mix')): check(f'4.6 {r[0]} {w}', shown_nums(c)[0], rows[r[0]](w))
    X = json.load(open(os.path.join(HERE, 'results', 'exp9_neural_text.json')))
    for name, shown, val in (('Exp9 transformer 391k acc (%)', '70.1', 100 * X['transformer_391186']['acc']), ('Exp9 transformer 391k bpc', '1.45', X['transformer_391186']['bpc']),
                             ('Exp9 transformer 128k acc (%)', '64.3', 100 * X['transformer_128000']['acc']), ('Exp9 transformer 391k steps', '7000', X['transformer_391186']['steps'])):
        check('claim ' + name, shown, val)


def exp11():
    """Section 3.11 (Experiment 11): every table and prose number against results/exp11 via analysis_exp11."""
    import analysis_exp11 as A
    sec = EN.split('## 3.11 Experiment 11')[1].split('# Part 4 —')[0]
    M = {N: A.methods(N)[0] for N in A.NS}; y, _ = A.truth()
    # bits table, N = 1000
    lab = {'LF3, soft attention': ('lf3', 'soft'), 'LF3, exact-match': ('lf3', 'hard'), 'LF3, top-1': ('lf3', 'top1'),
           'LF3, no attention': ('lf3', 'none'), '1-nearest neighbour': ('knn', None), 'copy the next bit (B only)': ('rules', 'copy')}
    for r in table_after(sec, 'method (N = 1000'):
        m, c = lab[r[0]]
        for cell, (task, mk) in zip(r[1:], [(t, k) for t in ('bits', 'bits_al') for k in 'ABC']):
            if cell == '–': continue
            a = A.bits_acc(task, 1000, m, c, mk); check(f'3.11 bits {r[0]} {task} {mk}', shown_nums(cell)[0], 100 * np.mean(a))
    # MAE table, N = 1000
    key = {'last value (A, C) / linear interpolation (B)': 'rule', '1-nearest neighbour': 'nn1', 'k-nearest neighbours (k chosen on validation)': 'knn',
           'ridge regression (penalty chosen on validation)': 'ridge', 'LF3, soft attention (chosen on validation)': 'lf3', 'LF3, top-1': 'lf3_top1', 'LF3, no attention': 'lf3_none'}
    for r in table_after(sec, 'test MAE in kW, N = 1000'):
        for cell, mk in zip(r[1:], 'ABC'): check(f'3.11 MAE {r[0]} {mk}', shown_nums(cell)[0], M[1000][(key[r[0]], mk)]['test'])
    # cost table, N = 1000, mask B
    ck = {'last value / interpolation': 'rule', '1-nearest neighbour': 'nn1', 'ridge regression': 'ridge', 'LF3, original code': 'lf3_soft', 'LF3, our faster engine': 'fast_soft'}
    for r in table_after(sec, 'N = 1000, mask B'):
        v = M[1000][(ck[r[0]], 'B')]
        check(f'3.11 cost {r[0]} prep', shown_nums(r[1])[0], v['prep'])
        if not r[2].startswith(('–', '<')): check(f'3.11 cost {r[0]} fit', shown_nums(r[2])[0], v['fit'])
        q = shown_nums(r[3]); check(f'3.11 cost {r[0]} med', q[0], v['med']); check(f'3.11 cost {r[0]} p95', q[1], v['p95'])
        check(f'3.11 cost {r[0]} ram', shown_nums(r[4])[0], v['rss'])
        if r[5] != '–': check(f'3.11 cost {r[0]} size', shown_nums(r[5])[0], v['size'] / 1024)
    # prose claims
    d = lambda N, n, a, b: A.boot(M[N][(n, a)]['pred'], M[N][(n, b)]['pred'], y)
    bc, ba = d(1000, 'lf3', 'B', 'C'), d(1000, 'lf3', 'B', 'A')
    rng = lambda vals: (min(vals), max(vals))
    lf3_bc = rng([d(N, 'lf3', 'B', 'C')[0] for N in A.NS]); lf3_ba = rng([d(N, 'lf3', 'B', 'A')[0] for N in A.NS])
    nn = rng([d(N, 'nn1', 'B', o)[0] for N in A.NS for o in 'AC']); rd = rng([d(N, 'ridge', 'B', o)[0] for N in A.NS for o in 'AC'])
    vs_nn = rng([-A.boot(M[N][('lf3', mk)]['pred'], M[N][('nn1', mk)]['pred'], y)[0] for N in A.NS for mk in 'ABC'])
    vs_ref = rng([A.boot(M[N][('lf3', mk)]['pred'], M[N][(n, mk)]['pred'], y)[0] for N in A.NS for mk in 'ABC' for n in ('rule', 'knn', 'ridge')])
    L = {N: A.load('elec', N, 0, 'lf3') for N in A.NS}
    fit_x = rng([L[N]['fit_s'] / L[N]['fast_fit_s'] for N in A.NS])
    q_x = rng([np.mean([L[N]['res'][f'lf3|{m}|soft']['lat_med_ms'] for m in 'ABC']) / np.mean([L[N]['res'][f'fast|{m}|soft']['lat_med_ms'] for m in 'ABC']) for N in A.NS])
    fz = [A.load(t, N, s, 'lf3') for t in ('bits', 'bits_al') for N in A.E.SIZES for s in range(3)]
    claims11 = [('B−C', '−0.124', bc[0]), ('B−C lo', '−0.149', bc[1]), ('B−C hi', '−0.101', bc[2]), ('B−A', '−0.147', ba[0]), ('B−A lo', '−0.169', ba[1]),
                ('B−A hi', '−0.121', ba[2]), ('B vs C %', '26', 100 * (1 - M[1000][('lf3', 'B')]['test'] / M[1000][('lf3', 'C')]['test'])),
                ('B vs A %', '30', 100 * (1 - M[1000][('lf3', 'B')]['test'] / M[1000][('lf3', 'A')]['test'])),
                ('LF3 B−C range lo', '-0.16', lf3_bc[0]), ('LF3 B−C range hi', '-0.12', lf3_bc[1]), ('LF3 B−A range lo', '-0.17', lf3_ba[0]), ('LF3 B−A range hi', '-0.12', lf3_ba[1]),
                ('1-NN range lo', '-0.20', nn[0]), ('1-NN range hi', '-0.14', nn[1]), ('ridge range lo', '-0.12', rd[0]), ('ridge range hi', '-0.09', rd[1]),
                ('LF3 better than 1-NN lo', '0.035', vs_nn[0]), ('LF3 better than 1-NN hi', '0.091', vs_nn[1]),
                ('LF3 worse than refs lo', '0.018', vs_ref[0]), ('LF3 worse than refs hi', '0.116', vs_ref[1]),
                ('N=8000 LF3 A', '0.442', M[8000][('lf3', 'A')]['test']), ('N=8000 LF3 B', '0.324', M[8000][('lf3', 'B')]['test']), ('N=8000 LF3 C', '0.463', M[8000][('lf3', 'C')]['test']),
                ('N=8000 rule C', '0.389', M[8000][('rule', 'C')]['test']), ('N=8000 education s', '76', L[8000]['fit_s']), ('N=8000 query ms', '5.0', M[8000][('lf3_soft', 'B')]['med']),
                ('N=8000 state MB', '1.3', L[8000]['model_bytes'] / 2 ** 20), ('fit speed-up lo', '3.8', fit_x[0]), ('fit speed-up hi', '8.4', fit_x[1]),
                ('query speed-up lo', '4', q_x[0]), ('query speed-up hi', '10', q_x[1]), ('bits queries', '436320', sum(r['queries_answered'] for r in fz)),
                ('elec queries', '24768', L[1000]['queries_answered']), ('test targets', '1410', len(y)),
                ('frozen bits', '18', sum(r['frozen_ok'] for r in fz)), ('frozen elec', '6', sum(L[N]['frozen_ok'] for N in A.NS))]
    for name, shown, val in claims11: check('3.11 ' + name, shown.replace('−', '-'), val)
    for token in ('436,320 queries', '24,768 queries', '−0.124 [−0.149, −0.101]', '−0.147 [−0.169, −0.121]', '0.035–0.091 kW', '0.018–0.116 kW',
                  '0.442 / 0.324 / 0.463', '3.8–8.4×', '1.78 kW', '2.48 kW', '3.81 kW', '69 %'):
        CHECKED[0] += 1
        if token not in sec: ISSUES.append(f'3.11 prose: "{token}" not found')
    if not all(L[N]['fast_maxdiff'] == 0 for N in A.NS): ISSUES.append('3.11: fast engine answers not identical')


def exp11b():
    """Section 3.11 amendment (window chosen on validation): prose numbers against results/exp11b."""
    import analysis_exp11b as A
    sec = EN.split('**Choosing the window on validation (amendment).**')[1].split("**Answer to the feedback's questions.**")[0]
    y = A.truth(); NS = A.X.NS; sh = {N: A.shared(N) for N in NS}
    d = lambda N, m, a, b: A.boot(A.best(N, sh[N], m, a)['pred'], A.best(N, sh[N], m, b)['pred'], y)[0]
    lf_bc = [d(N, 'lf3', 'B', 'C') for N in NS]; lf_ba = [d(N, 'lf3', 'B', 'A') for N in NS]
    vs_nn = [-A.boot(A.best(N, sh[N], 'lf3', mk)['pred'], A.best(N, sh[N], 'nn1', mk)['pred'], y)[0] for N in NS for mk in 'ABC']
    vs_ref = [A.boot(A.best(N, sh[N], 'lf3', mk)['pred'], A.best(N, sh[N], m, mk)['pred'], y)[0] for N in NS for mk in 'ABC' for m in ('rule', 'knn', 'ridge')]
    own = lambda m: [A.own(N, m, mk)['test'] - A.best(N, 4, m, mk)['test'] for N in NS for mk in 'ABC']
    allown = own('nn1') + own('knn') + own('ridge') + own('lf3')
    ridgeA = [A.own(N, 'ridge', 'A')['test'] for N in (4000, 8000)]; knnB = [A.own(N, 'knn', 'B')['test'] for N in (2000, 4000, 8000)]
    L2, L24 = A.load(8000, 2, 'lf3'), A.load(8000, 24, 'lf3')
    hrs, kw = A.X.load_series()
    claims = [('test targets', '1320', len(y)), ('own lo', '-0.047', min(allown)), ('own hi', '0.040', max(allown)),
              ('ridge A lo', '0.364', min(ridgeA)), ('ridge A hi', '0.365', max(ridgeA)), ('rule A', '0.386', A.best(1000, 4, 'rule', 'A')['test']),
              ('knn B lo', '0.281', min(knnB)), ('knn B hi', '0.284', max(knnB)), ('interp B', '0.294', A.best(1000, 4, 'rule', 'B')['test']),
              ('lf3 own lo', '-0.028', min(own('lf3'))), ('lf3 own hi', '0.014', max(own('lf3'))),
              ('B-C lo', '0.117', -max(lf_bc)), ('B-C hi', '0.172', -min(lf_bc)), ('B-A lo', '0.127', -max(lf_ba)), ('B-A hi', '0.154', -min(lf_ba)),
              ('vs 1-NN lo', '0.049', min(vs_nn)), ('vs 1-NN hi', '0.088', max(vs_nn)), ('vs refs lo', '0.029', min(vs_ref)), ('vs refs hi', '0.122', max(vs_ref)),
              ('edu h2', '75', L2['fit_s']), ('edu h24', '122', L24['fit_s']),
              ('query h2', '4.1', np.mean([L2['res'][f'lf3_soft|{m}']['lat_med_ms'] for m in 'ABC'])),
              ('query h24', '8.4', np.mean([L24['res'][f'lf3_soft|{m}']['lat_med_ms'] for m in 'ABC'])),
              ('max RAM', '71', max(A.load(N, h, 'lf3')['rss_peak_mb'] for N in NS for h in A.X.HS))]
    for name, shown, val in claims: check('3.11b ' + name, shown, val)
    CHECKED[0] += 1
    if 'h = 2, 2, 4, 6, 6 and 6' not in sec or [sh[N] for N in NS] != [2, 2, 4, 6, 6, 6]: ISSUES.append(f'3.11b shared windows {[sh[N] for N in NS]}')
    CHECKED[0] += 1
    n = sum(1 for N in NS for h in A.X.HS for m in ('knn', 'ridge', 'lf3') if A.load(N, h, m) is not None)
    if n != 108 or '108 runs' not in sec: ISSUES.append(f'3.11b runs {n}')
    CHECKED[0] += 1
    if not all(A.load(N, h, 'lf3')['frozen_ok'] for N in NS for h in A.X.HS): ISSUES.append('3.11b frozen check failed')


def exp11c():
    """Section 3.11: one detail of the original code changed (results/exp11c)."""
    sec = EN.split('**A single detail of the original code.**')[1].split('**A query where LF3 and 1-NN disagree**')[0]
    R = {N: json.load(open(os.path.join(HERE, 'results', 'exp11c', f'N{N}.json'))) for N in (250, 500, 1000, 2000, 4000, 8000)}
    base = lambda r: (r['original_ms']['median'] + r['original_rerun_ms']['median']) / 2
    gain = lambda r: 100 * (1 - r['changed_ms']['median'] / base(r))
    for N, shown in ((250, '5.1'), (4000, '12.7'), (8000, '21.5')): check(f'3.11c gain N={N}', shown, gain(R[N]))
    for N, b, c in ((4000, '2.68', '2.34'), (8000, '4.58', '3.59')):
        check(f'3.11c base N={N}', b, base(R[N])); check(f'3.11c changed N={N}', c, R[N]['changed_ms']['median'])
    r8 = R[8000]; check('3.11c original runs differ N=8000 (%)', '9', 100 * abs(r8['original_rerun_ms']['median'] / r8['original_ms']['median'] - 1))
    for N, r in R.items():
        CHECKED[0] += 1
        if not (r['identical_records'] == r['queries'] == 8460 and r['frozen_ok']): ISSUES.append(f'3.11c N={N}: not identical or not frozen')
    CHECKED[0] += 1
    if '8,460 of 8,460' not in sec: ISSUES.append('3.11c prose: count not found')


if __name__ == '__main__':
    part4_5(); claims(); extra(); exp11(); exp11b(); exp11c(); italian()
    print(f'{CHECKED[0]} numbers / tables / sections checked, {len(ISSUES)} to review')
    for i in ISSUES: print(' -', i)
