"""Tables and figures for Experiment 11 (what does the second side add?).
Writes results_exp11.md (English) or results_exp11_it.md (LANG_REPORT=it), and
figures exp11_tradeoff[_it].png, exp11_scaling[_it].png (FIG_DIR / FIG_SCALE give the slide versions)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plots as P                                      # shared style, slide scaling
import matplotlib.pyplot as plt
from calib import block_bootstrap
import exp11_two_sided as E

IT = os.environ.get('LANG_REPORT') == 'it'
T = lambda en, it: it if IT else en
D = E.OUT
SL = P._SC < 1
f = lambda x, n=3: (f'{x:.{n}f}').replace('.', ',') if IT else f'{x:.{n}f}'
pc = lambda x: (f'{100 * x:.1f}').replace('.', ',') + ' %' if IT else f'{100 * x:.1f} %'
sg = lambda x, n=3: (f'{x:+.{n}f}').replace('.', ',') if IT else f'{x:+.{n}f}'
NS = E.SIZES + E.MORE


def table(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'
def load(task, N, s, m):
    p = os.path.join(D, f'{task}_N{N}_s{s}_{m}.json')
    return json.load(open(p)) if os.path.exists(p) else None


# ============================================================================ Part 1: bits
BITS = [('lf3', 'soft', T('LF3, soft attention', 'LF3, attenzione morbida')), ('lf3', 'hard', T('LF3, exact-match', 'LF3, corrispondenza esatta')),
        ('lf3', 'top1', T('LF3, top-1', 'LF3, top-1')), ('lf3', 'none', T('LF3, no attention', 'LF3, nessuna attenzione')),
        ('knn', None, T('1-nearest neighbour', '1-vicino più prossimo')), ('rules', 'copy', T('copy the next bit (B only)', 'copia il bit successivo (solo B)'))]


def bits_acc(task, N, m, c, mask):
    out = []
    for s in range(3):
        R = load(task, N, s, m)
        if R is None: return None
        key = {'lf3': f'lf3|{mask}|{c}', 'knn': f'knn1|{mask}|None', 'rules': f'rule|{mask}|copy'}[m]
        if key not in R['res']: return None
        out.append(R['res'][key]['test'])
    return out


def part1():
    out = []
    for N in E.SIZES:
        rows = []
        for m, c, lab in BITS:
            r = [lab]
            for task in ('bits', 'bits_al'):
                for mask in 'ABC':
                    a = bits_acc(task, N, m, c, mask)
                    r.append('–' if a is None else (pc(np.mean(a)) if max(a) - min(a) < 0.0005 else f'{pc(np.mean(a))} ({pc(min(a))}–{pc(max(a))})'))
            rows.append(r)
        out.append(f'**N = {N} {T("training windows", "finestre di addestramento")}** '
                   f'({T("mean of 3 seeds, range in brackets when the seeds differ", "media di 3 semi, intervallo tra parentesi se i semi differiscono")})\n\n' +
                   table([T('method', 'metodo'), T('(i) all offsets: A', '(i) tutti gli scostamenti: A'), '(i) B', '(i) C',
                          T('(ii) aligned: A', '(ii) allineate: A'), '(ii) B', '(ii) C'], rows))
    fz = [load(t, N, s, 'lf3') for t in ('bits', 'bits_al') for N in E.SIZES for s in range(3)]
    fz = [r for r in fz if r]
    ok = all(r['frozen_ok'] for r in fz); q = sum(r['queries_answered'] for r in fz)
    dif = max(r['fast_maxdiff'] for r in fz)
    out.append(T(f'Frozen state: {sum(r["frozen_ok"] for r in fz)} of {len(fz)} LF3 checkpoints unchanged after answering A, B and C '
                 f'({q:,} queries; only the two work counters advanced, by exactly one per query). Fast engine on the same queries: '
                 f'largest difference from the original {dif:.1e}.',
                 f'Stato congelato: {sum(r["frozen_ok"] for r in fz)} checkpoint LF3 su {len(fz)} invariati dopo aver risposto ad A, B e C '
                 f'({q:,} interrogazioni; avanzano solo i due contatori di lavoro, esattamente di uno per interrogazione). Motore veloce sulle '.replace(f'{q:,}', f'{q:,}'.replace(',', ' ')) +
                 f'stesse interrogazioni: differenza massima dall’originale {dif:.1e}'.replace('.', ',') + '.'))
    return '\n'.join(out), ok


# ============================================================================ Part 2: electricity
def truth():
    _, _, (Zt, _, ht) = E.elec_windows(); return Zt[:, E.T], ht


def methods(N):
    """name -> dict(pred, val, lat_med, lat_p95, fit, size, prep, rss, label); validation choices applied."""
    R = {m: load('elec', N, 0, m) for m in ('rules', 'knn', 'ridge', 'lf3')}
    out = {}
    for mask in 'ABC':
        def add(name, rec, key, label, fit, size, extra=''):
            r = rec['res'][key]
            out[(name, mask)] = dict(pred=np.array(r['pred']), val=r.get('val'), test=r['test'], med=r['lat_med_ms'], p95=r['lat_p95_ms'],
                                     fit=fit, size=size, prep=rec['prep_s'], rss=rec['rss_peak_mb'], label=label, extra=extra)
        if R['rules'] and 'limit' not in R['rules']:
            add('rule', R['rules'], f'rule|{mask}|None', T('last value / linear interp.', 'ultimo valore / interp. lineare'), 0., 0)
        if R['knn'] and 'limit' not in R['knn']:
            add('nn1', R['knn'], f'knn1|{mask}|None', T('1-nearest neighbour', '1-vicino più prossimo'), R['knn']['fit_s'], R['knn']['model_bytes'])
            ks = [k for k in E.K_GRID if f'knn{k}|{mask}|None' in R['knn']['res']]
            kb = min(ks, key=lambda k: R['knn']['res'][f'knn{k}|{mask}|None']['val'])
            add('knn', R['knn'], f'knn{kb}|{mask}|None', T('k-nearest neighbours', 'k vicini più prossimi'), R['knn']['fit_s'], R['knn']['model_bytes'], f'k = {kb}')
        if R['ridge'] and 'limit' not in R['ridge']:
            ab = min(E.ALPHA_GRID, key=lambda a: R['ridge']['res'][f'ridge{a}|{mask}|None']['val'])
            add('ridge', R['ridge'], f'ridge{ab}|{mask}|None', T('ridge regression', 'regressione ridge'), R['ridge']['fit_s'][str(ab)],
                R['ridge']['model_bytes'][str(ab)], f'α = {ab:g}')
        if R['lf3'] and 'limit' not in R['lf3']:
            L = R['lf3']
            for c, lab in (('soft', T('LF3, soft attention', 'LF3, attenzione morbida')), ('top1', 'LF3, top-1'),
                           ('none', T('LF3, no attention', 'LF3, nessuna attenzione'))):
                add(f'lf3_{c}', L, f'lf3|{mask}|{c}', lab, L['fit_s'], L['model_bytes'])
                add(f'fast_{c}', L, f'fast|{mask}|{c}', lab + T(' (fast engine)', ' (motore veloce)'), L['fast_fit_s'], L['model_bytes'])
            cb = min(('soft', 'top1'), key=lambda c: L['res'][f'lf3|{mask}|{c}']['val'])
            out[('lf3', mask)] = dict(out[(f'lf3_{cb}', mask)], label=T('LF3 (readout chosen on validation)', 'LF3 (lettura scelta in validazione)'),
                                      extra=T(cb, {'soft': 'morbida', 'top1': 'top-1'}[cb]))
    return out, R


def boot(a, b=None, y=None):
    """MAE difference (kW) with a 24-hour moving-block bootstrap, paired on identical targets."""
    x = np.abs(a - y) - (0 if b is None else np.abs(b - y))
    return block_bootstrap([x], B=2000, block=24)


def cic(m, lo, hi, n=3):
    s = f'{sg(m, n)} [{sg(lo, n)}, {sg(hi, n)}]'
    return f'**{s}**' if lo > 0 or hi < 0 else s


def part2():
    y, hrs = truth(); out = []; Ms = {N: methods(N) for N in NS}
    ran = [N for N in NS if ('lf3', 'A') in Ms[N][0]]
    lim = [(N, m, Ms[N][1][m]['limit']) for N in NS for m in Ms[N][1] if Ms[N][1][m] and 'limit' in Ms[N][1][m]]
    # E1: all methods at N = 1000
    N0 = 1000; M = Ms[N0][0]; rows = []
    for name in ('rule', 'nn1', 'knn', 'ridge', 'lf3_soft', 'lf3_top1', 'lf3_none', 'lf3'):
        if (name, 'A') not in M: continue
        rows.append([M[(name, 'A')]['label']] + [f(M[(name, mk)]['test']) + (f' ({M[(name, mk)]["extra"]})' if M[(name, mk)]['extra'] else '') for mk in 'ABC'])
    out.append(f'**{T("Test MAE in kW at N = 1000 training windows", "MAE sul test in kW con N = 1000 finestre di addestramento")}** '
               f'({len(y)} {T("test targets, March–April 2010; lower is better; in brackets the setting chosen on validation", "obiettivi di test, marzo–aprile 2010; più basso è meglio; tra parentesi l’impostazione scelta in validazione")})\n\n'
               + table([T('method', 'metodo'), T('A forecast (−4…−1)', 'A previsione (−4…−1)'), T('B gap (−2,−1,+1,+2)', 'B buco (−2,−1,+1,+2)'),
                        T('C short forecast (−2,−1)', 'C previsione breve (−2,−1)')], rows))
    # E2: scaling with N
    rows = []
    for N in ran:
        M = Ms[N][0]; r = [f'{N:,}'.replace(',', ' ' if IT else ',')]
        for mk in 'ABC':
            best = min(('rule', 'nn1', 'knn', 'ridge'), key=lambda n: M[(n, mk)]['test'])
            r.append(f"{f(M[('lf3', mk)]['test'])} / {f(M[('nn1', mk)]['test'])} / {f(M[(best, mk)]['test'])} ({ {'rule': T('rule', 'regola'), 'nn1': '1-NN', 'knn': 'k-NN', 'ridge': 'ridge'}[best]})")
        rows.append(r)
    out.append(f'**{T("Test MAE (kW) as the training set grows: LF3 / 1-NN / best reference method", "MAE sul test (kW) al crescere dell’addestramento: LF3 / 1-NN / miglior metodo di riferimento")}**\n\n'
               + table(['N', 'A', 'B', 'C'], rows))
    # E3: the second side
    rows = []
    for N in ran:
        M = Ms[N][0]; r = [f'{N:,}'.replace(',', ' ' if IT else ',')]
        for name in ('lf3', 'nn1', 'ridge'):
            r.append(cic(*boot(M[(name, 'B')]['pred'], M[(name, 'C')]['pred'], y)))
            r.append(cic(*boot(M[(name, 'B')]['pred'], M[(name, 'A')]['pred'], y)))
        rows.append(r)
    out.append(f'**{T("What the second side adds: MAE difference in kW (negative = B better), 95 % block-bootstrap CI", "Cosa aggiunge il secondo lato: differenza di MAE in kW (negativa = B migliore), IC 95 % bootstrap a blocchi")}**\n\n'
               + table(['N', T('LF3: B − C', 'LF3: B − C'), T('LF3: B − A', 'LF3: B − A'), '1-NN: B − C', '1-NN: B − A', 'ridge: B − C', 'ridge: B − A'], rows))
    # E4: LF3 against each reference, per mask, at every N
    rows = []
    for N in ran:
        M = Ms[N][0]
        for mk in 'ABC':
            rows.append([f'{N:,}'.replace(',', ' ' if IT else ','), mk] + [cic(*boot(M[('lf3', mk)]['pred'], M[(n, mk)]['pred'], y)) for n in ('rule', 'nn1', 'knn', 'ridge')])
    out.append(f'**{T("LF3 (readout chosen on validation) minus each reference method: MAE difference in kW (negative = LF3 better)", "LF3 (lettura scelta in validazione) meno ciascun metodo di riferimento: differenza di MAE in kW (negativa = LF3 migliore)")}**\n\n'
               + table(['N', T('mask', 'maschera'), T('− last value / interp.', '− ultimo valore / interp.'), '− 1-NN', '− k-NN', '− ridge'], rows))
    # T: cost
    rows = []
    for N in ran:
        M = Ms[N][0]
        for name in ('rule', 'nn1', 'ridge', 'lf3_soft', 'fast_soft'):
            v = M[(name, 'B')]
            rows.append([f'{N:,}'.replace(',', ' ' if IT else ','), v['label'].replace(T(' (fast engine)', ' (motore veloce)'), T(', fast engine', ', motore veloce')),
                         f(v['prep'], 2), f(v['fit'], 3) if v['fit'] else '0', f"{f(v['med'], 4)} / {f(v['p95'], 4)}", f(v['rss'], 0), f(v['size'] / 1024, 1)])
    out.append(f'**{T("Cost on the laptop (1 thread, fresh process per run; query times for mask B)", "Costo sul portatile (1 thread, processo nuovo per ogni prova; tempi di interrogazione per la maschera B)")}**\n\n'
               + table(['N', T('method', 'metodo'), T('data prep (s)', 'preparazione dati (s)'), T('fitting / education (s)', 'adattamento / educazione (s)'),
                        T('query median / p95 (ms)', 'interrogazione mediana / p95 (ms)'), T('peak RAM (MB)', 'RAM di picco (MB)'), T('stored model (KB)', 'modello salvato (KB)')], rows))
    # F: implementation change + frozen check
    rows = []
    for N in ran:
        L = Ms[N][1]['lf3']
        qo = np.mean([L['res'][f'lf3|{mk}|soft']['lat_med_ms'] for mk in 'ABC']); qf = np.mean([L['res'][f'fast|{mk}|soft']['lat_med_ms'] for mk in 'ABC'])
        rows.append([f'{N:,}'.replace(',', ' ' if IT else ','), f"{f(L['fit_s'], 2)} → {f(L['fast_fit_s'], 3)} (×{f(L['fit_s'] / L['fast_fit_s'], 1)})",
                     f"{f(qo, 3)} → {f(qf, 3)} (×{f(qo / qf, 1)})", f"{L['fast_maxdiff']:.1e}", T('yes', 'sì') if L['fast_nan_match'] else 'no',
                     T('yes', 'sì') if L['frozen_ok'] else 'no', f"{L['queries_answered']:,}".replace(',', ' ' if IT else ',')])
    out.append(f'**{T("Same queries, implementation changed: original LF3 → our fast engine; and the frozen-state check", "Stesse interrogazioni, implementazione cambiata: LF3 originale → nostro motore veloce; e verifica dello stato congelato")}**\n\n'
               + table(['N', T('education s', 'educazione s'), T('query ms (median, soft, mean of A/B/C)', 'interrogazione ms (mediana, morbida, media di A/B/C)'),
                        T('max |answer difference| (kW)', 'max |differenza nelle risposte| (kW)'),
                        T('same unanswered', 'stesse mancate risposte'), T('state unchanged', 'stato invariato'), T('queries answered', 'interrogazioni')], rows))
    if lim:
        out.append(T('Runs that reached a declared limit: ', 'Prove che hanno raggiunto un limite dichiarato: ') + '; '.join(f'N = {N}, {m}: {l}' for N, m, l in lim) + '.')
    else:
        out.append(T('No run reached the declared limits (30 min, 4 GB).', 'Nessuna prova ha raggiunto i limiti dichiarati (30 min, 4 GB).'))
    return '\n'.join(out), Ms, y, hrs, ran


# ============================================================================ worked disagreement
def example(Ms, y, hrs, N=1000, mask='B'):
    M = Ms[N][0]; a, b = M[('lf3', mask)]['pred'], M[('nn1', mask)]['pred']
    i = int(np.argmax(np.abs(a - b) * (np.abs(a - y) < np.abs(b - y))))       # largest disagreement where LF3 is the closer one
    d = E.elec_data(N); x = d['Xte'][i]; idx = E.MASKS[mask]
    from fastsyn import FastReal
    F = E.Fast('r'); F.fit(d['Z'], d['zidx'])
    row = [None] * E.W
    for p in idx: row[p] = float(x[p])
    xx = np.array([0. if v is None else v for v in row]); mk = np.array([v is not None for v in row])
    w = F.m._execute(xx, mk, False, False); top = np.argsort(-w)[:3]
    kw = lambda z: z * d['sd'] + d['mu']
    dist = ((d['Z'][:, idx] - x[idx]) ** 2).sum(1); nn = int(np.argmin(dist))
    off = ['−4', '−3', '−2', '−1', 't', '+1', '+2']
    show = lambda z, vis: ' · '.join((f'**{f(kw(v), 2)}**' if (p in vis) else f(kw(v), 2)) for p, v in enumerate(z))
    lines = [T(f'Target hour {hrs[i]} (mask {mask}: LF3 sees only the values at offsets {", ".join(off[p] for p in idx)}). '
               f'True value {f(y[i], 2)} kW; LF3 says {f(a[i], 2)} kW, 1-NN says {f(b[i], 2)} kW.',
               f'Ora obiettivo {hrs[i]} (maschera {mask}: LF3 vede solo i valori agli scostamenti {", ".join(off[p] for p in idx)}). '
               f'Valore vero {f(y[i], 2)} kW; LF3 dice {f(a[i], 2)} kW, 1-NN dice {f(b[i], 2)} kW.'),
             '',
             table([T('window (offsets −4 … +2, kW; bold = visible)', 'finestra (scostamenti −4 … +2, kW; grassetto = visibile)'), T('role', 'ruolo')],
                   [[show(x, idx), T('test query (true window)', 'interrogazione di test (finestra vera)')],
                    [show(d['Z'][nn], idx), T('1-NN: the single closest training window; it answers its own value at t', '1-NN: la finestra di addestramento più vicina; risponde il suo valore in t')]] +
                   [[show(d['Z'][j], idx), T(f'LF3 witness, attention weight {f(w[j], 2)}', f'testimone LF3, peso di attenzione {f(w[j], 2)}')] for j in top])]
    share = float(w[top].sum())
    lines.append(T(f'The three heaviest witnesses carry {pc(share)} of LF3’s attention; its answer is the attention-weighted mean of all stored windows at t, '
                   f'so one unusual neighbour cannot decide it alone.',
                   f'I tre testimoni più pesanti portano il {pc(share)} dell’attenzione di LF3; la sua risposta è la media pesata dall’attenzione di tutte le finestre '
                   f'memorizzate in t, quindi un solo vicino insolito non può decidere da solo.'))
    return '\n'.join(lines)


# ============================================================================ figures
COL = {'rule': '#8a8a8a', 'nn1': '#f47230', 'knn': '#00b894', 'ridge': '#6a4ce2', 'lf3_soft': '#257de0', 'lf3_top1': '#0b4f9c', 'lf3_none': '#b0b0b0'}
MK = {'rule': 'v', 'nn1': 'D', 'knn': 'P', 'ridge': 'X', 'lf3_soft': 'o', 'lf3_top1': 's', 'lf3_none': '^'}


def fig_tradeoff(Ms, N=1000):
    M = Ms[N][0]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    names = {'A': T('A · forecast (−4…−1)', 'A · previsione (−4…−1)'), 'B': T('B · gap (−2, −1, +1, +2)', 'B · buco (−2, −1, +1, +2)'),
             'C': T('C · short forecast (−2, −1)', 'C · previsione breve (−2, −1)')}
    for ax, mk in zip(axs, 'ABC'):
        for n in ('rule', 'nn1', 'knn', 'ridge', 'lf3_soft', 'lf3_top1', 'lf3_none'):
            v = M[(n, mk)]
            lab = v['label'] if n != 'rule' else T('last value (A, C) / linear interp. (B)', 'ultimo valore (A, C) / interp. lineare (B)')
            ax.scatter(v['med'], v['test'], s=80, color=COL[n], marker=MK[n], zorder=3, label=lab if mk == 'A' else None)
        o, q = M[('lf3_soft', mk)], M[('fast_soft', mk)]
        ax.scatter(q['med'], q['test'], s=60, facecolors='none', edgecolors=COL['lf3_soft'], zorder=3,
                   label=T('LF3 soft, fast engine (same answers)', 'LF3 morbida, motore veloce (stesse risposte)') if mk == 'A' else None)
        ax.annotate('', (q['med'], q['test']), (o['med'], o['test']), arrowprops=dict(arrowstyle='->', color='#999999', lw=1))
        ax.set_xscale('log'); ax.set_title(names[mk] if not SL else names[mk].split(' (')[0], loc='left')
        ax.set_xlabel(T('latency (ms, log)', 'latenza (ms, log)') if SL else T('median latency per query (ms, log)', 'latenza mediana per interrogazione (ms, log)'))
    axs[0].set_ylabel(T('test MAE (kW)', 'MAE sul test (kW)') if SL else T('test MAE (kW, lower is better)', 'MAE sul test (kW, più basso è meglio)'))
    if not SL:
        fig.suptitle(T(f'Error against latency, hourly household demand, N = {N} training windows, one thread',
                       f'Errore e latenza, domanda elettrica oraria di un’abitazione, N = {N} finestre, un thread'), x=.01, ha='left', fontsize=10)
    h, l = axs[0].get_legend_handles_labels()
    if SL: l = [x.replace(T(' (same answers)', ' (stesse risposte)'), '').replace(T('last value (A, C) / linear interp. (B)', 'ultimo valore (A, C) / interp. lineare (B)'),
                                                                                  T('last value / interpolation', 'ultimo valore / interpolazione')) for x in l]
    fig.legend(h, l, loc='lower center', ncol=3 if SL else 4, frameon=False, fontsize=plt.rcParams['font.size'] * 0.85)
    fig.tight_layout(rect=(0, 0.25 if SL else 0.17, 1, 1)); fig.savefig(os.path.join(P.FIG, f'exp11_tradeoff{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)


def fig_scaling(Ms, ran):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, mk in zip(axs, 'ABC'):
        for n in ('rule', 'nn1', 'knn', 'ridge', 'lf3_soft'):
            ys = [Ms[N][0][(n, mk)]['test'] for N in ran]
            ax.plot(ran, ys, color=COL[n], marker=MK[n], ms=6, ls='--' if n == 'rule' else '-', lw=1.5 if n == 'rule' else 2,
                    label=(Ms[ran[0]][0][(n, mk)]['label'] if n != 'rule' else T('last value / linear interp.', 'ultimo valore / interp. lineare')) if mk == 'A' else None)
        ax.set_xscale('log'); ax.set_xticks(ran); ax.set_xticklabels([f'{N:,}'.replace(',', ' ' if IT else ',') for N in ran], fontsize=8)
        ax.minorticks_off(); ax.set_title({'A': T('A · forecast', 'A · previsione'), 'B': T('B · gap', 'B · buco'), 'C': T('C · short forecast', 'C · previsione breve')}[mk], loc='left')
        ax.set_xlabel('N' if SL else T('training windows N', 'finestre di addestramento N'))
    axs[0].set_ylabel(T('test MAE (kW)', 'MAE sul test (kW)'))
    h, l = axs[0].get_legend_handles_labels()
    if SL: l = [x.replace(T('last value / linear interp.', 'ultimo valore / interp. lineare'), T('last value / interpolation', 'ultimo valore / interpolazione')) for x in l]
    fig.legend(h, l, loc='lower center', ncol=3 if SL else 5, frameon=False, fontsize=plt.rcParams['font.size'] * 0.85)
    fig.tight_layout(rect=(0, 0.2 if SL else 0.12, 1, 1)); fig.savefig(os.path.join(P.FIG, f'exp11_scaling{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)


if __name__ == '__main__':
    env = json.load(open(os.path.join(D, 'env.json')))
    s1, ok = part1(); s2, Ms, y, hrs, ran = part2(); ex = example(Ms, y, hrs)
    fig_tradeoff(Ms); fig_scaling(Ms, ran)
    if not SL:
        head = T(f'# Experiment 11 results (generated by analysis_exp11.py)\n\nMachine: {env["cpu"]}, {env["logical_cpus"]} logical CPUs, {env["ram_gb"]} GB visible RAM; '
                 f'Python {env["python"]}, numpy {env["numpy"]}; {env["os"]}; 1 thread for every method; limits {env["time_limit_s"] // 60} min and {env["mem_limit_gb"]:g} GB per run; '
                 f'Syn2Pre checksums ok: {env["syn2pre_checksums_ok"]}.\n',
                 f'# Risultati dell’Esperimento 11 (generati da analysis_exp11.py)\n\nMacchina: {env["cpu"]}, {env["logical_cpus"]} CPU logiche, {env["ram_gb"]} GB di RAM visibili; '
                 f'Python {env["python"]}, numpy {env["numpy"]}; {env["os"]}; 1 thread per ogni metodo; limiti {env["time_limit_s"] // 60} min e {env["mem_limit_gb"]:g} GB per prova; '
                 f'checksum di Syn2Pre corretti: {env["syn2pre_checksums_ok"]}.\n'.replace('True', 'sì'))
        md = '\n'.join([head, T('## Part 1: controlled check (repeated bits; accuracy on the first bit of each pair)',
                                '## Parte 1: verifica controllata (bit ripetuti; accuratezza sul primo bit di ogni coppia)'), s1,
                        T('## Part 2: hourly household electricity demand', '## Parte 2: domanda elettrica oraria di un’abitazione'), s2,
                        T('## A query where LF3 and 1-NN disagree (N = 1000, mask B)', '## Un’interrogazione in cui LF3 e 1-NN non sono d’accordo (N = 1000, maschera B)'), ex])
        open(os.path.join(HERE, '..', 'report', 'tables', f'results_exp11{"_it" if IT else ""}.md'), 'w').write(md + '\n')
        print(md)
