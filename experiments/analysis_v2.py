"""v2 analysis: calibrated scores, 95 % confidence intervals and paired differences.

Exp. 1 : results/v2/exp1_*.npz   (all models re-run, distributions saved)
Exp. 2 : results/exp2_chaos.json (v1) + results/exp2_v2.json (Syn2Pre-Δ, consistent selection)
Exp. 3 : results/v2/exp3_*.npz   (N <= 32k) + results/exp3_text.json (baselines at 128k, 391k)
CIs: moving-block bootstrap over test positions (block 50), pooled over seeds (Exp. 1, 3);
t-interval over the 3 seeds (Exp. 2).
"""
import os, glob, json, collections
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as st
import plots as P
from calib import scores, tune, per_position, smooth, block_bootstrap, paired_diff_ci

V2 = os.path.join(P.RES, 'v2')
SYN_MODELS = ['syn2pre_hard_live', 'syn2pre_hard_indep', 'syn2pre_graded_live', 'syn2pre_graded_indep']
P.LABEL.update({'syn2pre_graded_indep': 'Syn²Pre (graded, independent)', 'syn2pre_delta_indep': 'Syn²Pre-Δ (independent)',
                'syn2pre_delta_live': 'Syn²Pre-Δ (live)', 'syn2pre_abs': 'Syn²Pre (independent)', 'syn2pre_abs_live': 'Syn²Pre (live)', 'syn2pre_delta': 'Syn²Pre-Δ (independent)'})
DELTA = '#6a4ce2'  # not used for a baseline in Exp. 1/3; in Exp. 2 Δ gets the Syn2Pre hue with a different marker


def fmt_ci(m, lo, hi, d=3):
    return f'{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'


def tci(xs):
    xs = np.asarray(xs, float); m = xs.mean()
    if len(xs) < 2: return m, m, m
    h = st.t.ppf(.975, len(xs) - 1) * xs.std(ddof=1) / np.sqrt(len(xs)); return m, m - h, m + h


# =========================================================================== Exp. 1
def exp1():
    files = sorted(glob.glob(os.path.join(V2, 'exp1_*.npz')))
    if not files: return False
    D = collections.defaultdict(list)
    for f in files:
        _, src, s, N = os.path.basename(f)[:-4].split('_'); D[(src, int(N[1:]))].append(np.load(f))
    models = ['kneser_ney', 'lstm', 'transformer'] + SYN_MODELS
    R = {}                                    # (src, N, model) -> dict of per-seed arrays
    for (src, N), runs in D.items():
        for m in models + ['bayes']:
            acc, ll_raw, ll_cal, lams, orders = [], [], [], [], []
            for d in runs:
                y = d['y_test']
                if m == 'bayes': Pt = d['bayes_test']; lam = 1e-4
                else: Pt = d[m + '_test']; lam = tune(d[m + '_val'], d['y_val'])
                acc.append(per_position(Pt, y)); lams.append(lam)
                ll_raw.append(-np.log(smooth(Pt, 1e-4)[np.arange(len(y)), y]))
                ll_cal.append(-np.log(smooth(Pt, lam)[np.arange(len(y)), y]))
                if m + '_order' in d: orders.append(int(d[m + '_order']))
            R[(src, N, m)] = dict(acc=acc, raw=ll_raw, cal=ll_cal, lam=lams, order=orders)
    Ns = sorted({k[1] for k in R})
    # ---- figure
    show = ['bayes', 'kneser_ney', 'lstm', 'transformer', 'syn2pre_hard_live', 'syn2pre_graded_indep']
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.8))
    for i, src in enumerate(('parity', 'pfa')):
        for j, (met, lab) in enumerate((('acc', 'test accuracy'), ('cal', 'calibrated log-loss (nats/token)'))):
            ax = axs[i, j]
            for m in show:
                if (src, Ns[0], m) not in R: continue
                ci = [block_bootstrap(R[(src, N, m)][met], B=400) for N in Ns]
                mu = [c[0] for c in ci]; st_ = P.style(m)
                if m == 'syn2pre_graded_indep': st_['ls'] = '--'
                ax.plot(Ns, mu, label=P.LABEL.get(m, m), **st_)
                if m != 'bayes': ax.fill_between(Ns, [c[1] for c in ci], [c[2] for c in ci], color=st_['color'], alpha=.13, lw=0)
            ax.set_xscale('log'); P.xticks(ax, Ns); ax.set_xlabel('training tokens (N)'); ax.set_ylabel(lab)
            if j == 0: ax.set_title({'parity': 'Sparse-parity recurrence (5 % noise)', 'pfa': 'Random probabilistic automaton'}[src], loc='left', fontsize=10)
    axs[0, 0].legend(fontsize=8.5, loc='lower right')
    fig.suptitle('Exp. 1 — accuracy and calibrated log-loss vs training size (all models smoothed with a validation-tuned λ)\nbands: 95 % block-bootstrap CI pooled over 3 seeds', fontsize=10.5, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, 'exp1_finite_state.png'), dpi=150); plt.close(fig)
    # ---- tables
    for src in ('parity', 'pfa'):
        rows = []
        for m in ['bayes'] + models:
            row = [P.LABEL.get(m, m)]
            for N in Ns:
                a = block_bootstrap(R[(src, N, m)]['acc'], B=600); c = block_bootstrap(R[(src, N, m)]['cal'], B=600)
                row.append(f"{a[0]:.3f} ±{(a[2] - a[1]) / 2:.3f} / {c[0]:.2f}")
            rows.append(row)
        P.TABLES.append(f'### Exp. 1 — {src}: accuracy ± 95 % CI half-width / calibrated log-loss (nats); mean of 3 seeds\n\n' + P.md_table(rows, ['model'] + [f'N={N}' for N in Ns]))
        rows = []
        for m in SYN_MODELS:
            rows.append([P.LABEL[m]] + [f"{'/'.join(map(str, R[(src, N, m)]['order']))} · λ {'/'.join(f'{l:g}' for l in R[(src, N, m)]['lam'])} · raw {np.mean([x.mean() for x in R[(src, N, m)]['raw']]):.2f}" for N in Ns])
        P.TABLES.append(f'### Exp. 1 — {src}: Syn²Pre selected order per seed · tuned λ per seed · uncalibrated log-loss\n\n' + P.md_table(rows, ['variant'] + [f'N={N}' for N in Ns]))
        rows = []
        for b in ('kneser_ney', 'lstm', 'transformer'):
            row = [f'Syn²Pre hard live − {P.LABEL[b]}']
            for N in Ns:
                da = paired_diff_ci(R[(src, N, 'syn2pre_hard_live')]['acc'], R[(src, N, b)]['acc'], B=600)
                dl = paired_diff_ci(R[(src, N, 'syn2pre_hard_live')]['cal'], R[(src, N, b)]['cal'], B=600)
                sig = lambda d: '**' if d[1] > 0 or d[2] < 0 else ''
                row.append(f"{sig(da)}{da[0]:+.3f}{sig(da)} / {sig(dl)}{dl[0]:+.3f}{sig(dl)}")
            rows.append(row)
        P.TABLES.append(f'### Exp. 1 — {src}: paired differences, accuracy / calibrated log-loss (bold = 95 % CI excludes 0)\n\n' + P.md_table(rows, ['comparison'] + [f'N={N}' for N in Ns]))
    exp1.R = R
    return True


# =========================================================================== Exp. 2
def exp2():
    v1 = P.load('exp2_chaos.json'); v2 = P.load('exp2_v2.json'); nv = P.load('exp2_nvar_vpt.json')
    if not v1 or not v2: return False
    A = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in v1:
        for m, v in r['results'].items():
            if r['system'] == 'lorenz' and m in ('esn', 'nvar', 'syn2pre_indep', 'syn2pre_live'): continue   # replaced by v2
            key = m
            A[(r['system'], r.get('noise', 0.), key, 'nrmse')][r['N']].append(v['nrmse'])
            if 'vpt' in v and key not in ('syn2pre_abs',): A[(r['system'], r.get('noise', 0.), key, 'vpt')][r['N']].append(v['vpt'])
    for r in v2:
        for m, v in r['results'].items():
            A[(r['system'], r.get('noise', 0.), m, 'nrmse')][r['N']].append(v['nrmse'])
            if 'vpt' in v: A[(r['system'], r.get('noise', 0.), m, 'vpt')][r['N']].append(v['vpt'])
            if 'nrmse_live' in v: A[(r['system'], 0., m + '_live', 'nrmse')][r['N']].append(v['nrmse_live'])
    Ns = P.SIZES if hasattr(P, 'SIZES') else [250, 500, 1000, 2000, 4000]
    Ns = [250, 500, 1000, 2000, 4000]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9)); axs = axs.ravel()
    panels = [('mackey_glass', 0.0, 'nrmse', 'Mackey–Glass, clean: one-step NRMSE'),
              ('mackey_glass', 0.05, 'nrmse', 'Mackey–Glass, 5 % noise: one-step NRMSE'),
              ('lorenz', 0., 'nrmse', 'Lorenz-63: one-step NRMSE'), ('lorenz', 0., 'vpt', 'Lorenz-63: free-run valid time')]
    for ax, (s, nz, met, t) in zip(axs, panels):
        ms = ['persistence', 'esn', 'gaussian_process', 'nvar' if s == 'lorenz' else 'nvar_poly', 'lstm',
              'syn2pre_abs' if s == 'lorenz' else 'syn2pre_indep', 'syn2pre_delta' if s == 'lorenz' else 'syn2pre_delta_indep']
        if met == 'nrmse': ms.append('syn2pre_abs_live' if s == 'lorenz' else 'syn2pre_live')
        for m in ms:
            d = A[(s, nz, m, met)]
            if not d or (met == 'vpt' and m in ('persistence', 'syn2pre_live', 'syn2pre_abs_live')): continue
            if met == 'nrmse':            # geometric mean and t-interval on log10 values (log axis)
                ci = [tuple(10 ** np.array(tci(np.log10(np.maximum(d[N], 1e-12))))) for N in Ns]
            else:
                ci = [tci(d[N]) for N in Ns]
            st_ = P.style('syn2pre_indep' if m.startswith('syn2pre_delta') else m)
            if m.startswith('syn2pre_delta'): st_.update(marker='^', ms=6, ls='-.')
            ax.plot(Ns, [c[0] for c in ci], label=P.LABEL.get(m, m), **st_)
            if m != 'persistence': ax.fill_between(Ns, [c[1] for c in ci], [c[2] for c in ci], color=st_['color'], alpha=.12, lw=0)
        ax.set_xscale('log'); P.xticks(ax, Ns); ax.set_xlabel('training samples (N)'); ax.set_title(t, loc='left', fontsize=10)
        if met == 'nrmse': ax.set_yscale('log'); ax.set_ylabel('NRMSE (log scale, lower is better)')
        else: ax.set_ylabel('Lyapunov times (higher is better)')
    axs[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('Exp. 2 — chaotic dynamics, 3 seeds. NRMSE: geometric mean with 95 % t-interval on log values; VPT: mean ± 95 % t-interval.\nSyn²Pre-Δ = the same machine with the increment as target. Lorenz: hyper-parameters chosen on validation one-step error (one-step panels) or validation free-run time (VPT panel).', fontsize=10, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, 'exp2_chaos.png'), dpi=150); plt.close(fig)
    fm = lambda v: f'{v:.4f}' if v >= 1e-3 else f'{v:.1e}'
    for s, nz in (('mackey_glass', 0.0), ('mackey_glass', 0.05), ('lorenz', 0.)):
        ms = (['syn2pre_indep', 'syn2pre_live', 'syn2pre_delta_indep', 'syn2pre_delta_live', 'gaussian_process', 'esn', 'nvar_poly', 'lstm', 'persistence'] if s != 'lorenz'
              else ['syn2pre_abs', 'syn2pre_abs_live', 'syn2pre_delta', 'syn2pre_delta_live', 'gaussian_process', 'esn', 'nvar', 'lstm', 'persistence'])
        rows = []
        for m in ms:
            if not A[(s, nz, m, 'nrmse')]: continue
            lab = {'syn2pre_delta_live': 'Syn²Pre-Δ (live)', 'syn2pre_live': 'Syn²Pre (live)', 'syn2pre_abs_live': 'Syn²Pre (live)'}.get(m, P.LABEL.get(m, m))
            cell = lambda N: fm(np.mean(A[(s, nz, m, 'nrmse')][N])) + (f" / {tci(A[(s, nz, m, 'vpt')][N])[0]:.1f} ±{(tci(A[(s, nz, m, 'vpt')][N])[2] - tci(A[(s, nz, m, 'vpt')][N])[1]) / 2:.1f}" if A[(s, nz, m, 'vpt')] else '')
            rows.append([lab] + [cell(N) for N in Ns])
        P.TABLES.append(f"### Exp. 2 — {s} (noise {nz}): one-step NRMSE" + (' / valid prediction time ± 95 % CI half-width (Lyapunov times)' if s == 'lorenz' else '') +
                        '\n\n' + P.md_table(rows, ['model'] + [f'N={N}' for N in Ns]))
    exp2.A = A
    return True


# =========================================================================== Exp. 3
def exp3():
    syn = sorted(glob.glob(os.path.join(V2, 'exp3_syn_*.npz'))); base = sorted(glob.glob(os.path.join(V2, 'exp3_base_*.npz')))
    if not syn or not base: return False
    from text_data import splits
    tr, va, te, V = splits(); ix = {c: i for i, c in enumerate(V)}
    yv = np.array([ix[c] for c in va[8:1000]]); yt = np.array([ix[c] for c in te[8:2000]])
    def unigram(N):
        c = np.bincount([ix[x] for x in tr[:N]], minlength=len(V)) + 1.0; return c / c.sum()
    S = {}
    for f in syn:
        d = np.load(f); N, k = int(d['N']), int(d['order']); q = unigram(N)
        for mode in ('hard_live', 'hard_indep', 'graded_live'):
            Pv, Pt = d[mode + '_val'], d[mode + '_test']; lam = tune(Pv, yv, q)
            sv = scores(Pv, yv, lam, q)
            S[(N, k, mode)] = dict(val_nll=sv['nll'], lam=lam, raw=scores(Pt, yt), cal=scores(Pt, yt, lam, q), train_s=float(d['train_s']),
                                   acc_pp=per_position(Pt, yt), ll_pp=-np.log(smooth(Pt, lam, q)[np.arange(len(yt)), yt]))
    B = {}
    for f in base:
        d = np.load(f); N = int(os.path.basename(f)[:-4].split('_N')[1])
        for m in ('kneser_ney', 'lstm', 'transformer'):
            Pt = d[m + '_test']; q = unigram(N)
            lam = tune(d[m + '_val'], yv, q) if m + '_val' in d else 1e-4       # same calibration step as Syn2Pre
            B[(N, m)] = dict(cal=scores(Pt, yt, lam, q), raw=scores(Pt, yt), lam=lam, acc_pp=per_position(Pt, yt),
                             ll_pp=-np.log(smooth(Pt, lam, q)[np.arange(len(yt)), yt]))
    Ns = sorted({k[0] for k in S})
    best = {}                     # Syn2Pre order chosen on VALIDATION calibrated log-loss (hard live)
    for N in Ns:
        k = min([kk for (n, kk, mo) in S if n == N and mo == 'hard_live'], key=lambda kk: S[(N, kk, 'hard_live')]['val_nll'])
        best[N] = k
    old = {r['N']: r['results'] for r in P.load('exp3_text.json') if 'order' not in r}
    # ---- figure
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.9))
    allN = [2000, 8000, 32000, 128000, 391186]
    for j, (met, lab) in enumerate((('acc', 'top-1 next-char accuracy'), ('bpc', 'bits per character (lower is better)'))):
        ax = axs[j]
        for m in ('kneser_ney', 'lstm', 'transformer'):
            ys = [B[(N, m)]['cal'][met] if (N, m) in B else old[N][m][met] for N in allN]
            ax.plot(allN, ys, label=P.LABEL[m], **P.style(m))
            if met == 'acc':
                ci = [block_bootstrap([B[(N, m)]['acc_pp']], B=400) for N in Ns]; ax.fill_between(Ns, [c[1] for c in ci], [c[2] for c in ci], color=P.style(m)['color'], alpha=.12, lw=0)
        ys = [S[(N, best[N], 'hard_live')]['cal'][met] for N in Ns]
        ax.plot(Ns, ys, label='Syn²Pre (hard, live), calibrated, order chosen on validation', **P.style('syn2pre_hard_live'))
        if met == 'acc':
            ci = [block_bootstrap([S[(N, best[N], 'hard_live')]['acc_pp']], B=400) for N in Ns]; ax.fill_between(Ns, [c[1] for c in ci], [c[2] for c in ci], color=P.C['syn2pre'], alpha=.15, lw=0)
        else:
            ax.plot(Ns, [S[(N, best[N], 'hard_live')]['raw']['bpc'] for N in Ns], label='Syn²Pre (hard, live), uncalibrated', color=P.C['syn2pre'], ls=':', marker='o', ms=4)
            ax.axhline(np.log2(len(V)), **P.style('bayes')); ax.text(2100, np.log2(len(V)) + .12, 'uniform guess', color='#666666', fontsize=8)
        ax.set_xscale('log'); P.xticks(ax, allN); ax.set_xlabel('training characters (N)'); ax.set_ylabel(lab)
    axs[1].legend(fontsize=7.5, loc='upper right')
    fig.suptitle('Exp. 3 — character-level English (49 symbols). Bands: 95 % block-bootstrap CI on the 1 992 test positions.\nSyn²Pre limited to N ≤ 32k by its O(N²) training; its probabilities are interpolated with the unigram (λ tuned on validation).', fontsize=10, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, 'exp3_text.png'), dpi=150); plt.close(fig)
    # ---- tables
    rows = []
    for N in Ns:
        for m in ('kneser_ney', 'lstm', 'transformer'):
            a = block_bootstrap([B[(N, m)]['acc_pp']], B=800)
            b = B[(N, m)]
            rows.append([P.LABEL[m], N, fmt_ci(*a), f"{b['cal']['bpc']:.2f} ({b['raw']['bpc']:.2f})", f"{b['cal']['ece']:.3f} ({b['raw']['ece']:.3f})", '1.00', f"{b['lam']:g}"])
        for (n, k, mo), v in sorted(S.items()):
            if n != N: continue
            a = block_bootstrap([v['acc_pp']], B=800)
            rows.append([f"Syn²Pre {mo.replace('_', ', ')}, k={k}" + (' ★' if (k == best[N] and mo == 'hard_live') else ''), N, fmt_ci(*a),
                         f"{v['cal']['bpc']:.2f} ({v['raw']['bpc']:.2f})", f"{v['cal']['ece']:.3f} ({v['raw']['ece']:.3f})", f"{v['raw']['coverage']:.2f}", f"{v['lam']:g}"])
    P.TABLES.append('### Exp. 3 — character-level English, N ≤ 32k: accuracy [95 % CI], bpc and expected calibration error (ECE)\n\n'
                    'All models: calibrated value (uncalibrated in brackets); λ = validation-tuned interpolation weight with the training unigram. ★ = Syn²Pre order chosen on validation.\n\n'
                    + P.md_table(rows, ['model', 'N', 'accuracy [95 % CI]', 'bpc', 'ECE', 'coverage', 'λ']))
    rows = []
    for b in ('kneser_ney', 'lstm', 'transformer'):
        row = [f'Syn²Pre ★ − {P.LABEL[b]}']
        for N in Ns:
            s = S[(N, best[N], 'hard_live')]
            da = paired_diff_ci([s['acc_pp']], [B[(N, b)]['acc_pp']], B=800); dl = paired_diff_ci([s['ll_pp'] / np.log(2)], [B[(N, b)]['ll_pp'] / np.log(2)], B=800)
            sig = lambda d: '**' if d[1] > 0 or d[2] < 0 else ''
            row.append(f"{sig(da)}{da[0]:+.3f}{sig(da)} [{da[1]:+.3f}, {da[2]:+.3f}] / {sig(dl)}{dl[0]:+.2f}{sig(dl)} bpc")
        rows.append(row)
    P.TABLES.append('### Exp. 3 — paired differences on the same test positions: accuracy [95 % CI] / bpc (bold = CI excludes 0)\n\n' + P.md_table(rows, ['comparison'] + [f'N={N}' for N in Ns]))
    rows = [[P.LABEL[m], N, f"{old[N][m]['acc']:.3f}", f"{old[N][m]['bpc']:.2f}"] for N in (128000, 391186) for m in ('kneser_ney', 'lstm', 'transformer')]
    P.TABLES.append('### Exp. 3 — baselines at larger N (v1 run; Syn²Pre cannot be trained at this size)\n\n' + P.md_table(rows, ['model', 'N', 'accuracy', 'bpc']))
    exp3.S, exp3.B, exp3.best = S, B, best
    return True


# =========================================================================== Exp. 5 (ablation)
def exp5():
    d = P.load('exp5_ablation.json')
    if not d: return False
    A = collections.defaultdict(list)
    for r in d:
        for v, res in r['results'].items():
            for k, x in res.items():
                if k in ('acc', 'nll', 'nrmse'): A[(r['task'], v, k, r['cond'])].append(x)
    conds = ['full', 'psi_off', 'b2_off', 'both_off']; rows = []
    names = {'parity_100': 'parity, N=100', 'parity_300': 'parity, N=300', 'parity_1000': 'parity, N=1000', 'mg': 'Mackey–Glass, N=1000', 'lorenz': 'Lorenz-63, N=1000'}
    for t in names:
        for v in ('hard_live', 'hard_indep', 'graded_live', 'graded_indep', 'indep', 'live'):
            for met in ('acc', 'nrmse'):
                if (t, v, met, 'full') not in A: continue
                rows.append([names[t], v.replace('_', ', '), 'accuracy' if met == 'acc' else 'NRMSE'] +
                            [f"{np.mean(A[(t, v, met, c)]):.3f}" for c in conds])
    P.TABLES.append('### Exp. 5 — ablation of ψ (learned contrasts) and B2 (transition table); mean of 3 seeds\n\n'
                    'Parity windows are fixed (order 7 independent, 6 live); λ-calibrated log-losses move by ≤ 0.02 nats except where B2 is removed from live mode.\n\n'
                    + P.md_table(rows, ['task', 'variant', 'metric', 'full', 'ψ off', 'B2 off', 'both off']))
    exp5.A = A
    return True


# =========================================================================== Exp. 6 (infilling)
INF = ['oracle', 'syn2pre_graded_local', 'syn2pre_hard_local', 'syn2pre_graded', 'syn2pre_hard', 'kn_bayes', 'bilstm_mlm', 'transformer_mlm']
INF_LAB = {'oracle': 'Bayes oracle', 'syn2pre_graded_local': 'Syn²Pre graded, 5-token window', 'syn2pre_hard_local': 'Syn²Pre hard, 5-token window',
           'syn2pre_graded': 'Syn²Pre graded, 8-token window', 'syn2pre_hard': 'Syn²Pre hard, 8-token window', 'kn_bayes': 'Kneser–Ney + Bayes rule',
           'bilstm_mlm': 'BiLSTM masked model', 'transformer_mlm': 'Transformer masked model'}


def exp6():
    files = sorted(glob.glob(os.path.join(V2, 'exp6_*.npz')))
    if not files: return False
    D = collections.defaultdict(list)
    for f in files: D[int(os.path.basename(f)[:-4].split('_N')[1])].append(np.load(f))
    Ns = sorted(D); R = {}
    for N in Ns:
        for m in INF:
            acc, ll, edge, inner = [], [], [], []
            for d in D[N]:
                lam = 1e-4 if m == 'oracle' else tune(d[m + '_val'], d['y_val'])
                y = d['y_test']; Pt = d[m + '_test']; a = per_position(Pt, y); acc.append(a)
                ll.append(-np.log(smooth(Pt, lam)[np.arange(len(y)), y]))
                e = np.isin(d['j_test'], [0, 7]); edge.append(a[e]); inner.append(a[~e])
            R[(N, m)] = dict(acc=acc, ll=ll, edge=edge, inner=inner,
                             cov=np.mean([1 - np.isnan(d[m + '_test']).any(1).mean() for d in D[N]]))
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.7))
    sty = {'oracle': P.style('bayes'), 'kn_bayes': P.style('kneser_ney'), 'bilstm_mlm': P.style('lstm'), 'transformer_mlm': P.style('transformer'),
           'syn2pre_graded_local': dict(color=P.C['syn2pre'], marker='o', ms=5), 'syn2pre_hard': dict(color=P.C['syn2pre'], ls=':', marker='o', ms=4)}
    for ax, met, lab in ((axs[0], 'acc', 'infilling accuracy'), (axs[1], 'll', 'calibrated log-loss (nats)')):
        for m in sty:
            ci = [block_bootstrap(R[(N, m)][met], B=400, block=1) for N in Ns]
            ax.plot(Ns, [c[0] for c in ci], label=INF_LAB[m], **sty[m])
            if m != 'oracle': ax.fill_between(Ns, [c[1] for c in ci], [c[2] for c in ci], color=sty[m]['color'], alpha=.12, lw=0)
        ax.set_xscale('log'); P.xticks(ax, Ns); ax.set_xlabel('training tokens (N)'); ax.set_ylabel(lab)
    axs[0].legend(fontsize=8, loc='lower right')
    fig.suptitle('Exp. 6 — infilling one masked token in an 8-token window of the random automaton (3 seeds, 95 % bootstrap CI).\n'
                 'Syn²Pre answers with its ordinary forward-learned relation; the masked models are trained specifically for this task.', fontsize=10, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, 'exp6_infill.png'), dpi=150); plt.close(fig)
    rows = []
    for m in INF:
        row = [INF_LAB[m]]
        for N in Ns:
            a = block_bootstrap(R[(N, m)]['acc'], B=600, block=1); l = np.mean([x.mean() for x in R[(N, m)]['ll']])
            e = np.mean(np.concatenate(R[(N, m)]['edge'])); i = np.mean(np.concatenate(R[(N, m)]['inner']))
            row.append(f"{a[0]:.3f} ±{(a[2] - a[1]) / 2:.3f} / {l:.2f} · edge {e:.2f} · inner {i:.2f}" + (f" · cov {R[(N, m)]['cov']:.2f}" if m.startswith('syn2pre_hard') else ''))
        rows.append(row)
    P.TABLES.append('### Exp. 6 — infilling: accuracy ± 95 % CI half-width / calibrated log-loss · accuracy at window edges (j = 0, 7) · interior (j = 1…6)\n\n'
                    + P.md_table(rows, ['model'] + [f'N={N}' for N in Ns]))
    rows = []
    for b in ('kn_bayes', 'bilstm_mlm', 'transformer_mlm'):
        row = [f"Syn²Pre graded 5-token − {INF_LAB[b]}"]
        for N in Ns:
            da = paired_diff_ci(R[(N, 'syn2pre_graded_local')]['acc'], R[(N, b)]['acc'], B=600, block=1)
            sig = '**' if da[1] > 0 or da[2] < 0 else ''
            row.append(f"{sig}{da[0]:+.3f}{sig} [{da[1]:+.3f}, {da[2]:+.3f}]")
        rows.append(row)
    P.TABLES.append('### Exp. 6 — paired accuracy differences (bold = 95 % CI excludes 0)\n\n' + P.md_table(rows, ['comparison'] + [f'N={N}' for N in Ns]))
    exp6.R = R
    return True


# =========================================================================== Exp. 7 (timing)
def exp7():
    d = P.load('exp7_timing.json')
    if not d: return False
    fig, ax = plt.subplots(figsize=(8.5, 5))
    s = d['syn2pre_text']; ax.plot([r['N'] for r in s], [r['train_s'] for r in s], label=f"Syn²Pre, text (slope {d['syn2pre_text_slope']:.2f})", color=P.C['syn2pre'], marker='o')
    Nx = np.array([16000, 391186]); T16 = d['syn2pre_text'][-1]['train_s']
    ax.plot(Nx, T16 * (Nx / 16000) ** d['syn2pre_text_slope'], color=P.C['syn2pre'], ls=':', lw=1.5, label='Syn²Pre, text, extrapolated with the fitted slope')
    s = d['syn2pre_real']; ax.plot([r['N'] for r in s], [r['train_s'] for r in s], label=f"Syn²Pre, real windows (slope {d['syn2pre_real_slope']:.2f})", color=P.C['syn2pre'], marker='^', ls='-.')
    k = d['kneser_ney']; ax.plot([r['N'] for r in k], [r['train_s'] for r in k], label='Kneser–Ney (order 5), text', **P.style('kneser_ney'))
    for m in ('lstm', 'transformer'):
        st = d['neural'][m]['steps_to_convergence']; Ns = sorted(int(n) for n in st)
        ax.plot(Ns, [st[str(n)] * d['neural'][m]['step_s'] for n in Ns], label=f"{P.LABEL[m]}, text (steps used × s/step)", **P.style(m))
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('training size N (characters / samples)'); ax.set_ylabel('training time (s, one CPU thread)')
    ax.legend(fontsize=8); ax.set_title('Exp. 7 — training time vs data size on an idle machine, one thread per method', loc='left', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, 'exp7_timing.png'), dpi=150); plt.close(fig)
    rows = [['Syn²Pre text (order 3)', r['N'], f"{r['train_s']:.1f}", f"{r['query_ms']:.1f}", r['witnesses']] for r in d['syn2pre_text']]
    rows += [['Syn²Pre real (4 delays)', r['N'], f"{r['train_s']:.2f}", f"{r['query_ms']:.2f}", r['N']] for r in d['syn2pre_real']]
    rows += [['Kneser–Ney (order 5)', r['N'], f"{r['train_s']:.2f}", f"{r['query_ms']:.2f}", '–'] for r in d['kneser_ney']]
    for m in ('lstm', 'transformer'):
        n = d['neural'][m]; rows.append([P.LABEL[m] + f" ({n['params'] / 1e6:.2f}M params)", '391186', f"{n['step_s']:.3f} s/step × {n['steps_to_convergence']['391186']} steps", f"{n['query_ms']:.2f}", '–'])
    P.TABLES.append(f"### Exp. 7 — timings (one CPU thread, idle machine). Fitted exponent of Syn²Pre training time: text {d['syn2pre_text_slope']:.2f}, real {d['syn2pre_real_slope']:.2f}\n\n"
                    + P.md_table(rows, ['method', 'N', 'training time (s)', 'query (ms / prediction)', 'stored witnesses']))
    exp7.d = d
    return True


# =========================================================================== Exp. 8 (tuned baselines)
def exp8():
    files = sorted(glob.glob(os.path.join(V2, 'exp8_*.npz')))
    if not files or not hasattr(exp1, 'R') and not exp1(): return False
    R1 = exp1.R
    T = collections.defaultdict(dict)
    for f in files:
        _, kind, src, s, N = os.path.basename(f)[:-4].split('_'); T[(kind, src, int(N[1:]))][int(s[1:])] = np.load(f)
    rows, diffs = [], []
    Ns = [100, 300, 1000]
    for src in ('parity', 'pfa'):
        for kind in ('lstm', 'transformer'):
            for N in Ns:
                runs = T.get((kind, src, N), {})
                if len(runs) < 3: continue
                acc, cal, cfg = [], [], []
                for seed in (0, 1, 2):
                    d = np.load(os.path.join(V2, f'exp1_{src}_s{seed}_N{N}.npz')); t = runs[seed]
                    lam = tune(t['val'], d['y_val']); y = d['y_test']
                    acc.append(per_position(t['test'], y)); cal.append(-np.log(smooth(t['test'], lam)[np.arange(len(y)), y])); cfg.append(int(t['config_index']))
                a = block_bootstrap(acc, B=600); c = np.mean([x.mean() for x in cal])
                a0 = block_bootstrap(R1[(src, N, kind)]['acc'], B=600); c0 = np.mean([x.mean() for x in R1[(src, N, kind)]['cal']])
                rows.append([src, P.LABEL[kind], N, f"{a0[0]:.3f} / {c0:.2f}", f"{a[0]:.3f} ±{(a[2] - a[1]) / 2:.3f} / {c:.2f}", '/'.join(map(str, cfg))])
                for sm in ('syn2pre_graded_indep', 'syn2pre_hard_live'):
                    da = paired_diff_ci(R1[(src, N, sm)]['acc'], acc, B=600); dl = paired_diff_ci(R1[(src, N, sm)]['cal'], cal, B=600)
                    diffs.append(((src, kind, N, sm), da, dl))
                T[(kind, src, N)]['acc'] = acc; T[(kind, src, N)]['cal'] = cal
    P.TABLES.append('### Exp. 8 — tuned, deterministic neural baselines on Exp. 1 (accuracy / calibrated log-loss; mean of 3 seeds)\n\n'
                    'Config index refers to `CONFIGS` in `exp8_tuning.py` (chosen per seed on validation loss).\n\n'
                    + P.md_table(rows, ['source', 'model', 'N', 'default (Exp. 1)', 'tuned [± 95 % CI]', 'chosen configs']))
    rows = []
    for (src, kind, N, sm), da, dl in diffs:
        sig = lambda d: '**' if d[1] > 0 or d[2] < 0 else ''
        rows.append([src, f"{P.LABEL[sm]} − tuned {P.LABEL[kind]}", N, f"{sig(da)}{da[0]:+.3f}{sig(da)} [{da[1]:+.3f}, {da[2]:+.3f}]", f"{sig(dl)}{dl[0]:+.3f}{sig(dl)}"])
    P.TABLES.append('### Exp. 8 — paired differences Syn²Pre − tuned network (bold = 95 % CI excludes 0)\n\n' + P.md_table(rows, ['source', 'comparison', 'N', 'accuracy', 'calibrated log-loss']))
    # figure: accuracy, default vs tuned networks vs Syn2Pre
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, src in zip(axs, ('parity', 'pfa')):
        for m in ('bayes', 'kneser_ney', 'syn2pre_graded_indep', 'syn2pre_hard_live'):
            st_ = P.style(m)
            if m == 'syn2pre_graded_indep': st_['ls'] = '--'
            ax.plot(Ns, [np.mean([x.mean() for x in R1[(src, N, m)]['acc']]) for N in Ns], label=P.LABEL.get(m, m), **st_)
        for kind in ('lstm', 'transformer'):
            st_ = P.style(kind)
            ax.plot(Ns, [np.mean([x.mean() for x in R1[(src, N, kind)]['acc']]) for N in Ns], color=st_['color'], ls=':', marker='o', ms=3, alpha=.7, label=P.LABEL[kind] + ' (default)')
            ax.plot(Ns, [np.mean([x.mean() for x in T[(kind, src, N)]['acc']]) for N in Ns], label=P.LABEL[kind] + ' (tuned, 8 configs)', **st_)
        ax.set_xscale('log'); P.xticks(ax, Ns); ax.set_xlabel('training tokens (N)'); ax.set_ylabel('test accuracy')
        ax.set_title({'parity': 'Sparse-parity recurrence', 'pfa': 'Random probabilistic automaton'}[src], loc='left', fontsize=10)
    axs[0].legend(fontsize=7.5, loc='lower right')
    fig.suptitle('Exp. 8 — small-data regime of Exp. 1 with tuned, deterministic neural baselines (mean of 3 seeds)', fontsize=10.5, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(P.FIG, 'exp8_tuning.png'), dpi=150); plt.close(fig)
    exp8.T = T; exp8.diffs = diffs
    return True
