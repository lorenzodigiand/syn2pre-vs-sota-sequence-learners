"""Tables for Experiment 10 (B2 mixing) and Experiment 9 (neural text baselines without a time cap).
Writes results_extra.md (English) or results_extra_it.md (LANG_REPORT=it)."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from calib import paired_diff_ci
IT = os.environ.get('LANG_REPORT') == 'it'
T = lambda en, it: it if IT else en
D = os.path.join(HERE, 'results', 'b2mix')
B = ['0.0', '0.1', '0.25', '0.5', '0.75', '0.9', '1.0']
f = lambda x, n=3: (f'{x:.{n}f}').replace('.', ',') if IT else f'{x:.{n}f}'
pp = lambda x: (f'{x:+.1f}').replace('.', ',') if IT else f'{x:+.1f}'


def table(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'


def ci(a, b):
    m, lo, hi = paired_diff_ci(a, b); s = f'{pp(100 * m)} [{pp(100 * lo)}, {pp(100 * hi)}]'
    return f'**{s}**' if lo > 0 or hi < 0 else s


def exp1():
    out = []
    for src, name in (('parity', T('sparse parity', 'parità sparsa')), ('pfa', T('noisy automaton', 'automa rumoroso'))):
        for cond, cn in (('soft', T('soft', 'morbida')), ('hard', T('exact-match', 'esatta'))):
            rows = []
            for N in (100, 300, 1000, 3000, 10000):
                R = [json.load(open(os.path.join(D, f'exp1_{src}_s{s}_N{N}.json')))[cond] for s in range(3)]
                acc = lambda b: np.mean([r['sweep'][b]['test_acc'] for r in R])
                pick = [str(r['chosen']) for r in R]
                mix = [np.array(r['sweep'][b]['acc_pp'], float) for r, b in zip(R, pick)]
                off = [np.array(r['sweep']['0.0']['acc_pp'], float) for r in R]; ori = [np.array(r['sweep']['1.0']['acc_pp'], float) for r in R]
                rows.append([str(N), f(acc('0.0')), f(acc('1.0')), f(float(np.mean([m.mean() for m in mix]))),
                             ', '.join(p.replace('.', ',') if IT else p for p in pick), ci(mix, ori), ci(mix, off)])
            out.append(f'**{name}, {T("attention", "attenzione")} {cn}**\n\n' + table(
                ['N', T('B2 off', 'B2 spenta'), T('B2 replaces (original)', 'B2 sostituisce (originale)'), T('B2 mixed', 'B2 mescolata'),
                 T('β chosen (3 seeds)', 'β scelto (3 semi)'), T('mixed − original (points)', 'mescolata − originale (punti)'),
                 T('mixed − off (points)', 'mescolata − spenta (punti)')], rows))
    return '\n'.join(out)


def exp2():
    rows = []
    for sysn, pat, lab in (('mg0', 'mg_N{N}_noise0.0', 'Mackey–Glass'), ('mg5', 'mg_N{N}_noise0.05', T('Mackey–Glass, 5 % noise', 'Mackey–Glass, rumore 5 %')),
                           ('lor', 'lorenz_N{N}', 'Lorenz-63')):
        for N in (250, 1000, 4000):
            R = [json.load(open(os.path.join(D, f'exp2_{pat.format(N=N)}_s{s}.json')))['soft'] for s in range(3)]
            g = lambda vals: float(np.exp(np.mean(np.log(vals))))
            off = g([r['sweep']['0.0']['test'] for r in R]); ori = g([r['sweep']['1.0']['test'] for r in R])
            mix = g([r['sweep'][str(r['chosen'])]['test'] for r in R])
            rows.append([lab, str(N), f(off, 4), f(ori, 4), f(mix, 4), ', '.join(str(r['chosen']).replace('.', ',') if IT else str(r['chosen']) for r in R)])
    return table([T('series', 'serie'), 'N', T('B2 off', 'B2 spenta'), T('B2 replaces (original)', 'B2 sostituisce (originale)'),
                  T('B2 mixed', 'B2 mescolata'), T('β chosen', 'β scelto')], rows)


def exp4():
    rows = []
    for Tg in (5, 20):
        for cond, cn in (('soft', T('soft', 'morbida')), ('hard', T('exact-match', 'esatta'))):
            R = [json.load(open(os.path.join(D, f'exp4_recall_{Tg}_w{Tg + 4}_s{s}.json')))[cond]['sweep'] for s in range(3)]
            rows.append([str(Tg), cn] + [f"{f(np.mean([r[b]['seen_combos'] for r in R]), 2)} / {f(np.mean([r[b]['unseen_combos'] for r in R]), 2)}" for b in B])
    return table(['T', T('attention', 'attenzione')] + [f'β = {b.replace(".", ",") if IT else b}' for b in B], rows)


def exp9():
    path = os.path.join(HERE, 'results', 'exp9_neural_text.json')
    if not os.path.exists(path): return ''
    new = json.load(open(path)); old = {r['N']: r['results'] for r in json.load(open(os.path.join(HERE, 'results', 'exp3_text.json'))) if 'results' in r and 'lstm' in r['results']}
    rows = []
    for key, v in new.items():
        kind, N = key.split('_'); N = int(N); o = old[N][kind]
        rows.append([{'lstm': 'LSTM', 'transformer': 'Transformer'}[kind], str(N), f(o['acc']), f(o['bpc'], 2), str(o['steps']),
                     f(v['acc']), f(v['bpc'], 2), str(v['steps']), T(v['stopped'], 'arresto anticipato' if v['stopped'] == 'early stopping' else 'limite di passi')])
    return table([T('model', 'modello'), 'N', T('acc. (Exp. 3)', 'acc. (Esp. 3)'), T('bpc (Exp. 3)', 'bpc (Esp. 3)'), T('steps (Exp. 3)', 'passi (Esp. 3)'),
                  T('acc. (no cap)', 'acc. (senza limite)'), T('bpc (no cap)', 'bpc (senza limite)'), T('steps (no cap)', 'passi (senza limite)'),
                  T('stopped by', 'fermato da')], rows)


if __name__ == '__main__':
    parts = [f'### {T("Exp. 10 — B2 mixing on the finite-state sources: test accuracy (mean of 3 seeds); paired 95 % CI, bold = excludes 0", "Esp. 10 — B2 mescolata sulle sorgenti a stati finiti: accuratezza di test (media di 3 semi); IC appaiato al 95 %, grassetto = esclude 0")}\n\n' + exp1()]
    if len(glob.glob(os.path.join(D, 'exp2_*.json'))) >= 45:
        parts.append(f'### {T("Exp. 10 — B2 mixing on chaotic series: one-step NRMSE, soft attention (geometric mean of 3 seeds)", "Esp. 10 — B2 mescolata sulle serie caotiche: NRMSE a un passo, attenzione morbida (media geometrica di 3 semi)")}\n\n' + exp2())
    parts.append(f'### {T("Exp. 10 — B2 mixing on delayed recall (window T + 4): episodes fully recalled, seen / unseen combinations, mean of 3 seeds", "Esp. 10 — B2 mescolata sul richiamo ritardato (finestra T + 4): episodi richiamati per intero, combinazioni viste / mai viste, media di 3 semi")}\n\n' + exp4())
    t9 = exp9()
    if t9: parts.append(f'### {T("Exp. 9 — neural text baselines without the wall-clock cap (8 threads, early stopping)", "Esp. 9 — baseline neurali sul testo senza limite di tempo (8 thread, arresto anticipato)")}\n\n' + t9)
    md = f'# {T("Extra experiments 9 and 10", "Esperimenti aggiuntivi 9 e 10")}\n\n' + '\n'.join(parts)
    open(os.path.join(HERE, '..', 'report', 'tables', 'results_extra_it.md' if IT else 'results_extra.md'), 'w', encoding='utf-8').write(md)
    print(md)
