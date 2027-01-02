"""Analysis of the attention ablation (results/attn) and of the latency benchmark.
Writes figures to report/figures/ (and presentations/figures/ with FIG_DIR) and tables to report/tables/results_attention.md.
Labels can be produced in English (default) or Italian: LANG=it.
"""
import os, sys, glob, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plots as P                       # style, palette, helpers (honours FIG_DIR / FIG_SCALE)
import matplotlib, matplotlib.pyplot as plt
from calib import scores, tune, per_position, smooth, block_bootstrap, paired_diff_ci

IT = os.environ.get('LANG_REPORT', 'en') == 'it'
A = os.path.join(P.RES, 'attn'); V2 = os.path.join(P.RES, 'v2')
SYM = [f'{c}_{l}' for c in ('soft', 'hard', 'top1', 'none') for l in ('indep', 'live')]
REAL = [f'{c}_{l}' for c in ('soft', 'top1', 'none') for l in ('indep', 'live')]
T = (lambda en, it: it if IT else en)
CN = {'soft': T('soft', 'morbida'), 'hard': T('exact-match', 'esatta'), 'top1': 'top-1', 'none': T('none', 'nessuna')}
LN = {'indep': T('B2 off', 'B2 spenta'), 'live': T('B2 on', 'B2 accesa')}
CCOL = {'soft': '#257de0', 'hard': '#f47230', 'top1': '#00b894', 'none': '#8a8a8a'}
TABLES = []


def vlabel(v): c, l = v.split('_'); return f'{CN[c]}, {LN[l]}'


def vstyle(v):
    c, l = v.split('_'); return dict(color=CCOL[c], ls='-' if l == 'live' else '--', marker='o' if l == 'live' else 's', ms=5)


def fmt_pm(ci, d=3): return f'{ci[0]:.{d}f} ±{(ci[2] - ci[1]) / 2:.{d}f}'


# ================================================================== Exp 1
def exp1():
    files = sorted(glob.glob(os.path.join(A, 'exp1_*.npz')))
    if not files: return
    D = collections.defaultdict(list)
    for f in files:
        _, src, s, N = os.path.basename(f)[:-4].split('_'); D[(src, int(N[1:]))].append((int(s[1:]), np.load(f)))
    Ns = sorted({k[1] for k in D}); R = {}
    for (src, N), runs in D.items():
        for v in SYM:
            acc, cal, orders = [], [], []
            for seed, d in runs:
                y = d['y_test']; Pt = d[v + '_test']; lam = tune(d[v + '_val'], d['y_val'])
                acc.append(per_position(Pt, y)); cal.append(-np.log(smooth(Pt, lam)[np.arange(len(y)), y])); orders.append(int(d[v + '_order']))
            R[(src, N, v)] = dict(acc=acc, cal=cal, order=orders)
        for b in ('bayes', 'kneser_ney', 'lstm', 'transformer'):          # baselines: saved v2 predictions, same positions
            acc = []
            for seed, _ in runs:
                d = np.load(os.path.join(V2, f'exp1_{src}_s{seed}_N{N}.npz')); acc.append(per_position(d[b + '_test'], d['y_test']))
            R[(src, N, b)] = dict(acc=acc)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, src in zip(axs, ('parity', 'pfa')):
        ax.plot(Ns, [np.mean([x.mean() for x in R[(src, N, 'bayes')]['acc']]) for N in Ns], label=T('Bayes optimum', 'Ottimo bayesiano'), **P.style('bayes'))
        for v in SYM:
            ax.plot(Ns, [np.mean([x.mean() for x in R[(src, N, v)]['acc']]) for N in Ns], label=vlabel(v), **vstyle(v))
        ax.set_xscale('log'); P.xticks(ax, Ns); ax.set_xlabel(T('training tokens (N)', 'token di addestramento (N)')); ax.set_ylabel(T('test accuracy', 'accuratezza sul test'))
        ax.set_title({'parity': T('Sparse-parity recurrence', 'Ricorrenza di parità sparsa'), 'pfa': T('Random probabilistic automaton', 'Automa probabilistico casuale')}[src], loc='left', fontsize=10)
    axs[0].legend(fontsize=7.5, ncol=2, loc='center right')
    fig.suptitle(T('Attention ablation — finite-state sources (3 seeds; each variant picks its window on validation)',
                   'Ablazione dell’attenzione — sorgenti a stati finiti (3 semi; ogni variante sceglie la finestra in validazione)'), fontsize=10.5, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, f'attn_exp1{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)
    for src in ('parity', 'pfa'):
        rows = []
        for v in SYM + ['kneser_ney', 'lstm', 'transformer', 'bayes']:
            row = [vlabel(v) if v in SYM else P.LABEL.get(v, v)]
            for N in Ns:
                a = block_bootstrap(R[(src, N, v)]['acc'], B=300)
                c = f" / {np.mean([x.mean() for x in R[(src, N, v)]['cal']]):.2f}" if 'cal' in R[(src, N, v)] else ''
                row.append(fmt_pm(a) + c)
            rows.append(row)
        TABLES.append(f'### {T("Attention ablation", "Ablazione dell’attenzione")} — Exp. 1 {src}: {T("accuracy ± 95 % CI / calibrated log-loss (nats)", "accuratezza ± IC 95 % / log-loss calibrata (nat)")}\n\n'
                      + P.md_table(rows, [T('variant', 'variante')] + [f'N={N}' for N in Ns]))
        rows = []
        for v in SYM:
            if v == 'soft_live': continue
            row = [f"{vlabel('soft_live')} − {vlabel(v)}"]
            for N in Ns:
                d = paired_diff_ci(R[(src, N, 'soft_live')]['acc'], R[(src, N, v)]['acc'], B=300)
                sig = '**' if d[1] > 0 or d[2] < 0 else ''; row.append(f'{sig}{d[0]:+.3f}{sig}')
            rows.append(row)
        TABLES.append(f'### Exp. 1 {src}: {T("paired accuracy differences against soft attention with B2 (bold = 95 % CI excludes 0)", "differenze appaiate di accuratezza rispetto all’attenzione morbida con B2 (grassetto = IC 95 % esclude 0)")}\n\n'
                      + P.md_table(rows, [T('comparison', 'confronto')] + [f'N={N}' for N in Ns]))
    exp1.R = R; exp1.Ns = Ns


# ================================================================== Exp 2
def exp2():
    files = glob.glob(os.path.join(A, 'exp2_*.json'))
    if not files: return
    D = collections.defaultdict(list)
    for f in files:
        b = os.path.basename(f)[5:-5]; r = json.load(open(f))
        if b.startswith('mg'):
            _, N, nz, s = b.split('_'); D[('mg' + nz[5:], int(N[1:]))].append(r)
        else:
            _, N, s = b.split('_'); D[('lorenz', int(N[1:]))].append(r)
    Ns = sorted({k[1] for k in D}); rows = []
    for sysn in ('mg0.0', 'mg0.05', 'lorenz'):
        for v in REAL:
            gm = lambda N: float(np.exp(np.mean(np.log([r[v]['nrmse'] for r in D[(sysn, N)]]))))
            cell = lambda N: f'{gm(N):.4f}' + (f" / {np.mean([r[v]['vpt'] for r in D[(sysn, N)]]):.1f}" if 'vpt' in D[(sysn, N)][0][v] else '')
            rows.append([sysn, vlabel(v)] + [cell(N) for N in Ns])
    TABLES.append(f'### {T("Attention ablation", "Ablazione dell’attenzione")} — Exp. 2: {T("one-step NRMSE (geometric mean of 3 seeds) / free-run valid time (Lyapunov times, Lorenz)", "NRMSE a un passo (media geometrica di 3 semi) / tempo di previsione valido (tempi di Lyapunov, Lorenz)")}\n\n'
                  + P.md_table(rows, [T('system', 'sistema'), T('variant', 'variante')] + [f'N={N}' for N in Ns]))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    titles = {'mg0.0': 'Mackey–Glass', 'mg0.05': T('Mackey–Glass, 5 % noise', 'Mackey–Glass, rumore 5 %'), 'lorenz': 'Lorenz-63'}
    for ax, sysn in zip(axs, ('mg0.0', 'mg0.05', 'lorenz')):
        for v in REAL:
            ax.plot(Ns, [np.exp(np.mean(np.log([r[v]['nrmse'] for r in D[(sysn, N)]]))) for N in Ns], label=vlabel(v), **vstyle(v))
        ax.set_xscale('log'); ax.set_yscale('log'); P.xticks(ax, Ns); ax.set_xlabel(T('training samples (N)', 'campioni di addestramento (N)'))
        ax.set_ylabel(T('one-step NRMSE (log)', 'NRMSE a un passo (log)')); ax.set_title(titles[sysn], loc='left', fontsize=10)
    axs[0].legend(fontsize=8)
    fig.suptitle(T('Attention ablation — chaotic series (lower is better; geometric mean of 3 seeds)', 'Ablazione dell’attenzione — serie caotiche (più basso è meglio; media geometrica di 3 semi)'), fontsize=10.5, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, f'attn_exp2{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)
    exp2.D = D; exp2.Ns = Ns


# ================================================================== Exp 3
def exp3():
    files = glob.glob(os.path.join(A, 'exp3_*.npz'))
    if not files: return
    from text_data import splits
    tr, va, te, V = splits(); ix = {c: i for i, c in enumerate(V)}
    yv = np.array([ix[c] for c in va[8:1000]]); yt = np.array([ix[c] for c in te[8:2000]])
    S = collections.defaultdict(dict); info = {}
    for f in files:
        d = np.load(f); N, k = [int(x[1:]) for x in os.path.basename(f)[5:-4].split('_')]
        c = np.bincount([ix[x] for x in tr[:N]], minlength=len(V)) + 1.0; q = c / c.sum(); info[(N, k)] = (float(d['train_s']), int(d['witnesses']))
        for v in SYM:
            lam = tune(d[v + '_val'], yv, q)
            S[(N, v)][k] = dict(val=scores(d[v + '_val'], yv, lam, q)['nll'], test=scores(d[v + '_test'], yt, lam, q), raw=scores(d[v + '_test'], yt),
                                acc_pp=per_position(d[v + '_test'], yt), qms=float(d[v + '_query_ms']))
    Ns = sorted({k[0] for k in info}); best = {}
    for (N, v), byk in S.items():
        k = min(byk, key=lambda kk: byk[kk]['val']); best[(N, v)] = (k, byk[k])
    old = {r['N']: r['results'] for r in P.load('exp3_text.json') if 'order' not in r}
    rows = []
    for v in SYM:
        rows.append([vlabel(v)] + [f"{best[(N, v)][1]['test']['acc']:.3f} / {best[(N, v)][1]['test']['bpc']:.2f} (k={best[(N, v)][0]}, cov {best[(N, v)][1]['raw']['coverage']:.2f})" for N in Ns])
    for b in ('kneser_ney', 'lstm', 'transformer'):
        rows.append([P.LABEL[b]] + [f"{old[N][b]['acc']:.3f} / {old[N][b]['bpc']:.2f}" if N in old else '–' for N in Ns])
    TABLES.append(f'### {T("Attention ablation", "Ablazione dell’attenzione")} — Exp. 3 {T("text: accuracy / calibrated bpc (window order chosen on validation, coverage)", "testo: accuratezza / bpc calibrati (ordine scelto in validazione, copertura)")}\n\n'
                  + T('Syn²Pre now trained up to the full 391k-character corpus with the optimized engine. Baselines: v1 runs (uncalibrated bpc).',
                      'Syn²Pre ora addestrata fino all’intero corpus di 391k caratteri con il motore ottimizzato. Baseline: esecuzioni v1 (bpc non calibrati).') + '\n\n'
                  + P.md_table(rows, [T('variant', 'variante')] + [f'N={N}' for N in Ns]))
    rows = [[N, k, f'{info[(N, k)][0]:.0f}', info[(N, k)][1]] for (N, k) in sorted(info)]
    TABLES.append(f'### Exp. 3: {T("training time of the optimized engine (s, one thread) and stored witnesses", "tempo di addestramento del motore ottimizzato (s, un thread) e testimoni memorizzati")}\n\n'
                  + P.md_table(rows, ['N', T('order', 'ordine'), T('train s', 's addestr.'), T('witnesses', 'testimoni')]))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for j, met in enumerate(('acc', 'bpc')):
        ax = axs[j]
        BCOL = {'kneser_ney': '#191919', 'lstm': '#6a4ce2', 'transformer': '#8c6a00'}   # baselines: colours unused by the variants
        for b in ('kneser_ney', 'lstm', 'transformer'):
            xs = sorted(old); ax.plot(xs, [old[N][b][met] for N in xs], label=P.LABEL[b], color=BCOL[b], marker='D', ms=6, lw=2.5, ls='-')
        for v in ('soft_indep', 'hard_live', 'soft_live', 'hard_indep', 'top1_indep', 'none_live'):
            ax.plot(Ns, [best[(N, v)][1]['test'][met] for N in Ns], label='Syn²Pre ' + vlabel(v), **vstyle(v))
        ax.set_xscale('log'); P.xticks(ax, [2000, 8000, 32000, 128000, 391186]); ax.set_xlabel(T('training characters (N)', 'caratteri di addestramento (N)'))
        ax.set_ylabel(T('top-1 accuracy', 'accuratezza top-1') if met == 'acc' else (T('bits/char (calibrated)', 'bit/carattere (calibr.)') if P._SC < 1 else T('bits per character (calibrated)', 'bit per carattere (calibrati)')))
    axs[0].legend(fontsize=7, ncol=2)
    fig.suptitle(T('Attention ablation — character-level English; Syn²Pre now reaches the full corpus', 'Ablazione dell’attenzione — inglese a livello di carattere; Syn²Pre ora arriva all’intero corpus'), fontsize=10.5, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, f'attn_exp3{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)
    exp3.best = best; exp3.info = info; exp3.old = old; exp3.Ns = Ns


# ================================================================== Exp 4
def exp4():
    files = glob.glob(os.path.join(A, 'exp4_*.json'))
    if not files: return
    D = collections.defaultdict(list)
    for f in files:
        _, task, param, w, s = os.path.basename(f)[:-5].split('_'); D[(task, int(param), int(w[1:]))].append(json.load(open(f)))
    rows = []
    for (task, param, w) in sorted(D):
        for v in SYM:
            splits_ = D[(task, param, w)][0][v].keys()
            rows.append([task, param, w, vlabel(v)] + [f"{np.mean([r[v][sp] for r in D[(task, param, w)]]):.2f}" for sp in splits_])
    Ts = sorted({p for (t, p, w) in D if t == 'recall'})
    M = np.full((len(SYM), 2 * len(Ts)), np.nan)
    for i, v in enumerate(SYM):
        for j, T_ in enumerate(Ts):
            for h, sp in enumerate(('seen_combos', 'unseen_combos')):
                if ('recall', T_, T_ + 4) in D: M[i, 2 * j + h] = np.mean([r[v][sp] for r in D[('recall', T_, T_ + 4)]])
    fig, ax = plt.subplots(figsize=(11, 5.2)); ax.grid(False)
    ax.imshow(np.nan_to_num(M), cmap='Blues', vmin=0, vmax=1.15, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, '–' if np.isnan(M[i, j]) else f'{M[i, j]:.2f}', ha='center', va='center', fontsize=9, color='white' if M[i, j] > .6 else '#191919')
    ax.set_yticks(range(len(SYM))); ax.set_yticklabels([vlabel(v) for v in SYM], fontsize=9)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f'T={T_}\n' + (T('seen', 'viste') if h == 0 else T('unseen', 'non viste')) for T_ in Ts for h in (0, 1)], fontsize=8.5)
    for j in range(1, len(Ts)): ax.axvline(2 * j - .5, color='white', lw=3)
    ax.set_title(T('Delayed recall with a window that spans the gap (T+4): episodes fully recalled', 'Richiamo ritardato con finestra che copre l’intervallo (T+4): episodi richiamati per intero'), loc='left', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, f'attn_exp4{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)
    TABLES.append(f'### {T("Attention ablation", "Ablazione dell’attenzione")} — Exp. 4: {T("episodes fully correct (seen / unseen combinations, or n ≤ 12 / n = 13…24), mean of 3 seeds", "episodi completamente corretti (combinazioni viste / non viste, oppure n ≤ 12 / n = 13…24), media di 3 semi")}\n\n'
                  + P.md_table(rows, [T('task', 'compito'), 'T / n', T('window', 'finestra'), T('variant', 'variante'), 'A', 'B']))
    exp4.D = D


# ================================================================== Exp 6
def exp6():
    files = sorted(glob.glob(os.path.join(A, 'exp6_*.npz')))
    if not files: return
    R = collections.defaultdict(list)
    for f in files:
        s, N = os.path.basename(f)[5:-4].split('_'); s = int(s[1:]); N = int(N[1:])
        d = np.load(f); b = np.load(os.path.join(V2, f'exp6_s{s}_N{N}.npz')); y = b['y_test']
        for c in ('soft', 'hard', 'top1', 'none'):
            for tag in ('', '_local'):
                R[(N, c + tag)].append(per_position(d[f'{c}{tag}_test'], y))
        for m in ('oracle', 'kn_bayes', 'bilstm_mlm', 'transformer_mlm'): R[(N, m)].append(per_position(b[m + '_test'], y))
    Ns = sorted({k[0] for k in R}); names = sorted({k[1] for k in R}, key=lambda x: (x not in ('oracle',), x))
    rows = [[n] + [fmt_pm(block_bootstrap(R[(N, n)], B=300, block=1)) for N in Ns] for n in names]
    TABLES.append(f'### {T("Attention ablation", "Ablazione dell’attenzione")} — Exp. 6 {T("infilling accuracy (8-token window; _local = 5-token window)", "accuratezza di riempimento (finestra di 8 token; _local = finestra di 5)")}\n\n'
                  + P.md_table(rows, [T('model', 'modello')] + [f'N={N}' for N in Ns]))
    exp6.R = R


# ================================================================== latency
def latency():
    p = os.path.join(P.RES, 'exp_latency.json')
    if not os.path.exists(p): return
    L = json.load(open(p)); rows = []
    for key, v in L.items():
        if key.startswith('_'): continue
        task, name = key.split('|')
        rows.append([task, name] + [f"{v[c]:.3g}" if isinstance(v.get(c), (int, float)) else '–' for c in ('train_s', 'step_s', 'median_ms', 'p95_ms', 'mem_mb', 'parallel_qps', 'speedup')])
    TABLES.append(f'### {T("Latency, memory and throughput on the laptop CPU (idle machine, mains power, performance governor; one fresh process per row)", "Latenza, memoria e throughput sulla CPU del portatile (macchina inattiva, alimentazione di rete, governor performance; un processo nuovo per riga)")}\n\n'
                  + P.md_table(rows, [T('task', 'compito'), T('method', 'metodo'), T('train s', 's addestr.'), T('s / step', 's / passo'), 'p50 ms', 'p95 ms', 'MB', 'q/s (16 proc)', T('speed-up', 'accelerazione')]))
    latency.L = L


if __name__ == '__main__':
    for f in (exp1, exp2, exp3, exp4, exp6, latency): f()
    name = 'results_attention' + ('_it' if IT else '') + '.md'
    open(os.path.join(P.HERE, '..', 'report', 'tables', name), 'w').write('# ' + T('Attention ablation and efficiency tables', 'Tabelle: ablazione dell’attenzione ed efficienza') + '\n\n' + '\n'.join(TABLES))
    print('\n'.join(t.split('\n')[0] for t in TABLES))


# ================================================================== accuracy vs latency
def tradeoff():
    L = json.load(open(os.path.join(P.RES, 'exp_latency.json'))); exp1(); exp3()
    acc1 = lambda v: float(np.mean([x.mean() for x in exp1.R[('parity', 1000, v)]['acc']]))
    acc3 = lambda v: exp3.best[(32000, v)][1]['test']['acc']
    old = exp3.old
    panels = [('parity_1000', T('Sparse parity, N = 1000', 'Parità sparsa, N = 1000'), acc1, {'kneser_ney': acc1('kneser_ney'), 'lstm': acc1('lstm'), 'transformer': acc1('transformer')}),
              ('text_32000', T('English text, N = 32 000', 'Testo inglese, N = 32 000'), acc3, {'kneser_ney': old[32000]['kneser_ney']['acc'], 'lstm': old[32000]['lstm']['acc'], 'transformer': old[32000]['transformer']['acc']})]
    OFF = {('parity_1000', 'hard_indep'): (-4, 8), ('parity_1000', 'top1_indep'): (8, 5), ('parity_1000', 'soft_indep'): (-8, 6),
           ('parity_1000', 'hard_live'): (8, -13), ('text_32000', 'top1_indep'): (6, 5), ('text_32000', 'hard_live'): (-8, 8),
           ('text_32000', 'soft_indep'): (6, -12)}
    BCOL = {'kneser_ney': '#191919', 'lstm': '#6a4ce2', 'transformer': '#8c6a00'}
    SL = P._SC < 1
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (task, title, accf, base) in zip(axs, panels):
        for v in ('soft_indep', 'hard_indep', 'top1_indep', 'none_indep', 'soft_live', 'hard_live'):
            k = f'{task}|syn2pre_fast_{v}'
            if k not in L: continue
            ax.scatter(L[k]['median_ms'], accf(v), s=70, color=CCOL[v.split('_')[0]], marker='o' if v.endswith('live') else 's', zorder=3)
            off = OFF.get((task, v), (6, -3))
            if not SL: ax.annotate(vlabel(v), (L[k]['median_ms'], accf(v)), textcoords='offset points', xytext=off, fontsize=8,
                        ha='right' if off[0] < 0 else 'left')
            ko = f'{task}|syn2pre_original_{v}'
            if ko in L:
                ax.scatter(L[ko]['median_ms'], accf(v), s=40, facecolors='none', edgecolors=CCOL[v.split('_')[0]], zorder=3)
                ax.annotate('', (L[k]['median_ms'], accf(v)), (L[ko]['median_ms'], accf(v)), arrowprops=dict(arrowstyle='->', color='#999999', lw=1))
        for b, key in (('kneser_ney', 'kneser_ney'), ('lstm', 'lstm_1thr'), ('transformer', 'transformer_1thr')):
            k = f'{task}|{key}'
            ax.scatter(L[k]['median_ms'], base[b], s=80, color=BCOL[b], marker='D', zorder=3)
            if not SL: ax.annotate(P.LABEL[b], (L[k]['median_ms'], base[b]), textcoords='offset points', xytext=(6, 6) if b != 'kneser_ney' else (0, -16), fontsize=8.5, ha='left' if b != 'kneser_ney' else 'center', weight='bold')
        ax.set_xscale('log'); ax.set_xlabel(T('latency per prediction (ms, log)', 'latenza per previsione (ms, log)') if SL else T('median latency per prediction (ms, one thread, log scale)', 'latenza mediana per previsione (ms, un thread, scala log)'))
        ax.set_ylabel(T('test accuracy', 'accuratezza sul test')); ax.set_title(title, loc='left', fontsize=10)
    if SL:
        from matplotlib.lines import Line2D
        H = [Line2D([], [], ls='', marker='o' if v.endswith('live') else 's', ms=9, color=CCOL[v.split('_')[0]], label=vlabel(v))
             for v in ('soft_indep', 'hard_indep', 'top1_indep', 'none_indep', 'soft_live', 'hard_live')]
        H += [Line2D([], [], ls='', marker='D', ms=9, color=BCOL[b], label=P.LABEL[b]) for b in ('kneser_ney', 'lstm', 'transformer')]
        H += [Line2D([], [], ls='', marker='o', ms=8, mfc='none', mec='#777777', label=T('original Syn²Pre (→ optimized)', 'Syn²Pre originale (→ ottimizzato)'))]
        fig.legend(handles=H, loc='lower center', ncol=4, frameon=False, fontsize=matplotlib.rcParams['font.size'] * 0.85)
        fig.tight_layout(rect=(0, 0.2, 1, 1)); fig.savefig(os.path.join(P.FIG, f'tradeoff{"_it" if IT else ""}.png'), dpi=150); plt.close(fig); return
    axs[0].text(0.45, 0.03, T('squares: B2 off · circles: B2 on · diamonds: baselines', 'quadrati: B2 spenta · cerchi: B2 accesa · rombi: baseline'), transform=axs[0].transAxes, fontsize=8, color='#555555')
    fig.suptitle(T('Accuracy vs latency of Syn²Pre variants and baselines on the laptop CPU. Hollow circles + arrows: original Syn²Pre → optimized engine (same accuracy).',
                   'Accuratezza e latenza delle varianti di Syn²Pre e delle baseline sulla CPU del portatile. Cerchi vuoti + frecce: Syn²Pre originale → motore ottimizzato.'), fontsize=10, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, f'tradeoff{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)


def speedup_fig():
    V = json.load(open(os.path.join(P.RES, 'verify_fastsyn.json'))); L = json.load(open(os.path.join(P.RES, 'exp_latency.json')))
    rows = []
    for case in ('parity_N1000_k6', 'pfa_N1000_k3', 'text_N2000_k3', 'mackey_glass_N500', 'lorenz_N300_k2'):
        v = V[case]; t = v['train_s']
        q = {c: w['query_ms']['original'] / w['query_ms']['fast'] for c, w in v['conds'].items()}
        rows.append([case, v['witnesses'], f"{t['original']:.2f} → {t['fast']:.3f} (×{t['original'] / t['fast']:.1f})",
                     f"{min(q.values()):.1f}–{max(q.values()):.1f}", f"{max(w['max_abs_diff'] for w in v['conds'].values()):.1e}",
                     'yes' if all(w.get('same_coverage', True) and w.get('top1_agreement', 1.0) == 1.0 for w in v['conds'].values()) else 'no'])
    TABLES.append(f'### {T("Optimized engine: equivalence and speed-up against the original (verify_fastsyn.py)", "Motore ottimizzato: equivalenza e accelerazione rispetto all’originale (verify_fastsyn.py)")}\n\n'
                  + P.md_table(rows, [T('case', 'caso'), T('witnesses', 'testimoni'), T('training s, original → fast', 's addestr., originale → veloce'),
                                      T('query speed-up range', 'accelerazione query'), T('max |difference|', 'max |differenza|'), T('identical answers & top-1', 'risposte e top-1 identiche')]))


if __name__ == '__main__' and os.environ.get('EXTRA'):
    tradeoff(); speedup_fig()
    print(TABLES[-1])
