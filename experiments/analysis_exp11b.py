"""Tables and figure for the Experiment 11 amendment (window size chosen on validation).
Writes results_exp11b.md (English) or results_exp11b_it.md (LANG_REPORT=it), and
figures exp11_window[_it].png (FIG_DIR / FIG_SCALE give the slide version)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plots as P
import matplotlib.pyplot as plt
from calib import block_bootstrap
import exp11b_window as X

IT = os.environ.get('LANG_REPORT') == 'it'
T = lambda en, it: it if IT else en
SL = P._SC < 1
f = lambda x, n=3: (f'{x:.{n}f}').replace('.', ',') if IT else f'{x:.{n}f}'
sg = lambda x, n=3: (f'{x:+.{n}f}').replace('.', ',') if IT else f'{x:+.{n}f}'
nf = lambda N: f'{N:,}'.replace(',', ' ' if IT else ',')
METH = ['nn1', 'knn', 'ridge', 'lf3']
LAB = {'rule': T('last value / linear interp.', 'ultimo valore / interp. lineare'), 'nn1': T('1-nearest neighbour', '1-vicino più prossimo'),
       'knn': T('k-nearest neighbours', 'k vicini più prossimi'), 'ridge': T('ridge regression', 'regressione ridge'), 'lf3': T('LF3 (original code)', 'LF3 (codice originale)')}


def table(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'
def load(N, h, m):
    p = os.path.join(X.OUT, f'N{N}_h{h}_{m}.json')
    if not os.path.exists(p): return None
    R = json.load(open(p)); return None if 'limit' in R else R


def best(N, h, m, mask):
    """(val, test, pred, setting, latency) of method m at window h, other settings chosen on validation."""
    src = {'nn1': 'knn', 'knn': 'knn', 'ridge': 'ridge', 'lf3': 'lf3', 'rule': 'rules'}[m]
    R = load(N, 4 if m == 'rule' else h, src)
    if R is None: return None
    keys = {'nn1': ['knn1'], 'knn': [f'knn{k}' for k in X.E.K_GRID], 'ridge': [f'ridge{a}' for a in X.E.ALPHA_GRID],
            'lf3': ['lf3_soft', 'lf3_top1'], 'rule': ['rule']}[m]
    keys = [k for k in keys if f'{k}|{mask}' in R['res']]
    k = min(keys, key=lambda k: R['res'][f'{k}|{mask}']['val']); r = R['res'][f'{k}|{mask}']
    setting = (f'k = {k[3:]}' if m == 'knn' else f'α = {float(k[5:]):g}' if m == 'ridge'
               else T(k[4:], {'soft': 'morbida', 'top1': 'top-1'}[k[4:]]) if m == 'lf3' else '')
    return dict(val=r['val'], test=r['test'], pred=np.array(r['pred']), setting=setting, med=r['lat_med_ms'], h=h)


def truth():
    hrs, kw = X.load_series(); it = X.targets(hrs, kw, X.E.TEST_START, X.E.TEST_END); return kw[it]


def boot(a, b, y): return block_bootstrap([np.abs(a - y) - np.abs(b - y)], B=2000, block=24)
def cic(m, lo, hi):
    s = f'{sg(m)} [{sg(lo)}, {sg(hi)}]'
    return f'**{s}**' if lo > 0 or hi < 0 else s


def own(N, m, mask):
    c = [b for b in (best(N, h, m, mask) for h in X.HS) if b is not None]
    return min(c, key=lambda b: b['val'])


def shared(N):
    ok = [h for h in X.HS if all(best(N, h, m, mk) is not None for m in METH for mk in 'ABC')]
    return min(ok, key=lambda h: np.mean([best(N, h, m, mk)['val'] for m in METH for mk in 'ABC']))


def main():
    y = truth(); out = []
    NS = [N for N in X.NS if all(load(N, h, m) is not None for h in X.HS for m in ('knn', 'ridge', 'lf3'))]
    lim = [(N, h, m) for N in X.NS for h in X.HS for m in ('knn', 'ridge', 'lf3')
           if os.path.exists(os.path.join(X.OUT, f'N{N}_h{h}_{m}.json')) and load(N, h, m) is None]
    # 1. own window
    rows = []
    for N in NS:
        for m in ['rule'] + METH:
            r = [nf(N), LAB[m]]
            for mk in 'ABC':
                if m == 'rule':
                    b = best(N, 4, 'rule', mk); r.append(f(b['test'])); continue
                o, b4 = own(N, m, mk), best(N, 4, m, mk)
                r.append(f"{f(o['test'])} (h = {o['h']}{', ' + o['setting'] if o['setting'] else ''}; h = 4: {f(b4['test'])})")
            rows.append(r)
    out.append(f'**{T("Each method with its own window, chosen on validation: test MAE in kW (in brackets: the chosen h and setting, and the same method at the original h = 4)", "Ogni metodo con la propria finestra, scelta in validazione: MAE sul test in kW (tra parentesi: h e impostazione scelte, e lo stesso metodo con l’h = 4 originale)")}** '
               f'({len(y)} {T("test targets, the same for every h", "obiettivi di test, gli stessi per ogni h")})\n\n'
               + table(['N', T('method', 'metodo'), 'A', 'B', 'C'], rows))
    # 2. shared window
    rows, rows2, rows3 = [], [], []
    for N in NS:
        h = shared(N); B = {(m, mk): best(N, h, m, mk) for m in ['rule'] + METH for mk in 'ABC'}
        rows.append([nf(N), str(h)] + [f"{f(B[('lf3', mk)]['test'])} / {f(B[('nn1', mk)]['test'])} / {f(min(B[(m, mk)]['test'] for m in ('rule', 'knn', 'ridge')))}" for mk in 'ABC'])
        r = [nf(N), str(h)]
        for m in ('lf3', 'nn1', 'ridge'):
            r += [cic(*boot(B[(m, 'B')]['pred'], B[(m, 'C')]['pred'], y)), cic(*boot(B[(m, 'B')]['pred'], B[(m, 'A')]['pred'], y))]
        rows2.append(r)
        for mk in 'ABC':
            rows3.append([nf(N), str(h), mk] + [cic(*boot(B[('lf3', mk)]['pred'], B[(m, mk)]['pred'], y)) for m in ('rule', 'nn1', 'knn', 'ridge')])
    out.append(f'**{T("One shared window per N (lowest validation MAE averaged over the four methods and three masks): test MAE in kW, LF3 / 1-NN / best reference method", "Una finestra comune per ogni N (MAE di validazione più basso in media su quattro metodi e tre maschere): MAE sul test in kW, LF3 / 1-NN / miglior metodo di riferimento")}**\n\n'
               + table(['N', T('shared h', 'h comune'), 'A', 'B', 'C'], rows))
    out.append(f'**{T("What the second side adds at the shared window: MAE difference in kW (negative = B better), 95 % block-bootstrap CI", "Cosa aggiunge il secondo lato con la finestra comune: differenza di MAE in kW (negativa = B migliore), IC 95 % bootstrap a blocchi")}**\n\n'
               + table(['N', 'h', 'LF3: B − C', 'LF3: B − A', '1-NN: B − C', '1-NN: B − A', 'ridge: B − C', 'ridge: B − A'], rows2))
    out.append(f'**{T("LF3 minus each reference method at the shared window: MAE difference in kW (negative = LF3 better)", "LF3 meno ciascun metodo di riferimento con la finestra comune: differenza di MAE in kW (negativa = LF3 migliore)")}**\n\n'
               + table(['N', 'h', T('mask', 'maschera'), T('− last value / interp.', '− ultimo valore / interp.'), '− 1-NN', '− k-NN', '− ridge'], rows3))
    # 3. cost of the larger windows for LF3
    rows = []
    for N in NS:
        for h in X.HS:
            R = load(N, h, 'lf3')
            rows.append([nf(N), str(h), f(R['fit_s'], 2), f(np.mean([R['res'][f'lf3_soft|{mk}']['lat_med_ms'] for mk in 'ABC']), 3), f(R['rss_peak_mb'], 0),
                         f(R['model_bytes'] / 1024, 0), T('yes', 'sì') if R['frozen_ok'] else 'no'])
    out.append(f'**{T("LF3 cost by window (original code, 1 thread)", "Costo di LF3 per finestra (codice originale, 1 thread)")}**\n\n'
               + table(['N', 'h', T('education s', 'educazione s'), T('query ms (median, soft, mean of A/B/C)', 'interrogazione ms (mediana, morbida, media di A/B/C)'),
                        T('peak RAM MB', 'RAM di picco MB'), T('stored KB', 'salvato KB'), T('state unchanged', 'stato invariato')], rows))
    out.append(T('Runs that reached a declared limit: ', 'Prove che hanno raggiunto un limite dichiarato: ') + ('; '.join(f'N = {N}, h = {h}, {m}' for N, h, m in lim) if lim
               else T('none.', 'nessuna.')))
    return '\n'.join(out), NS


COL = {'nn1': '#f47230', 'knn': '#00b894', 'ridge': '#6a4ce2', 'lf3': '#257de0', 'rule': '#8a8a8a'}
MKR = {'nn1': 'D', 'knn': 'P', 'ridge': 'X', 'lf3': 'o', 'rule': 'v'}


def figure(N=1000):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True); hs = X.HS
    for ax, mk in zip(axs, 'ABC'):
        for m in ['rule'] + METH:
            ys = [best(N, 4 if m == 'rule' else h, m, mk)['val'] for h in hs]
            ax.plot(hs, ys, color=COL[m], marker=MKR[m], ms=6, ls='--' if m == 'rule' else '-', lw=1.5 if m == 'rule' else 2, label=LAB[m] if mk == 'A' else None)
        hsh = shared(N); ax.axvline(hsh, color='#999999', lw=1, ls=':')
        ax.set_xscale('log'); ax.set_xticks(hs); ax.set_xticklabels([str(h) for h in hs]); ax.minorticks_off()
        ax.set_title({'A': T('A · forecast (h past)', 'A · previsione (h passate)'), 'B': T('B · gap (h/2 each side)', 'B · buco (h/2 per lato)'),
                      'C': T('C · short forecast (h/2 past)', 'C · previsione breve (h/2 passate)')}[mk] if not SL else
                     {'A': T('A · forecast', 'A · previsione'), 'B': T('B · gap', 'B · buco'), 'C': T('C · short forecast', 'C · previsione breve')}[mk], loc='left')
        ax.set_xlabel(T('visible hours h', 'ore visibili h'))
    axs[0].set_ylabel(T('validation MAE (kW)', 'MAE di validazione (kW)'))
    if not SL:
        fig.suptitle(T(f'Choosing the window on validation, N = {N}; dotted line: the shared window', f'Scelta della finestra in validazione, N = {N}; linea punteggiata: la finestra comune'), x=.01, ha='left', fontsize=10)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3 if SL else 5, frameon=False, fontsize=plt.rcParams['font.size'] * 0.85)
    fig.tight_layout(rect=(0, 0.2 if SL else 0.12, 1, 1)); fig.savefig(os.path.join(P.FIG, f'exp11_window{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)


if __name__ == '__main__':
    md, NS = main(); figure()
    if not SL:
        md = T('# Experiment 11 amendment: the window chosen on validation (generated by analysis_exp11b.py)\n\n',
               '# Emendamento all’Esperimento 11: la finestra scelta in validazione (generato da analysis_exp11b.py)\n\n') + md
        open(os.path.join(HERE, '..', 'report', 'tables', f'results_exp11b{"_it" if IT else ""}.md'), 'w').write(md + '\n'); print(md)
