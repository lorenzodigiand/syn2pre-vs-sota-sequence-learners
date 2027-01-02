"""Figures and summary tables for all experiments (reads results/*.json)."""
import os, json, collections
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.figure
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
FIG = os.environ.get('FIG_DIR') or os.path.join(HERE, '..', 'report', 'figures'); os.makedirs(FIG, exist_ok=True)   # FIG_DIR: slide versions
# one fixed colour per method (validated categorical palette, fixed order)
C = {'syn2pre': '#257de0', 'kneser_ney': '#f47230', 'lstm': '#00b894', 'transformer': '#f2a600',
     'gaussian_process': '#ee7fac', 'esn': '#008a17', 'nvar': '#6a4ce2', 'ref': '#8a8a8a'}
LABEL = {'syn2pre_hard_live': 'Syn²Pre (hard, live)', 'syn2pre_graded_live': 'Syn²Pre (graded, live)',
         'syn2pre_hard_indep': 'Syn²Pre (hard, independent)', 'syn2pre_graded_indep': 'Syn²Pre (graded, independent)', 'syn2pre_indep': 'Syn²Pre (independent)',
         'syn2pre_live': 'Syn²Pre (live)', 'kneser_ney': 'Kneser–Ney n-gram', 'lstm': 'LSTM',
         'transformer': 'Transformer', 'bayes': 'Bayes optimum', 'gaussian_process': 'Gaussian process',
         'esn': 'Echo state network', 'nvar': 'NVAR', 'nvar_poly': 'NVAR (poly ridge)', 'persistence': 'Persistence'}
_SC = float(os.environ.get('FIG_SCALE', 1))        # < 1: smaller canvas, same fonts -> larger text (slide versions)
if _SC != 1 and not getattr(matplotlib.figure, '_slide_patched', False):   # once per process: plots.py is also imported as a module
    matplotlib.figure._slide_patched = True
    _subplots, _savefig = plt.subplots, matplotlib.figure.Figure.savefig
    def _sp(*a, figsize=None, **k): return _subplots(*a, figsize=None if figsize is None else (figsize[0] * _SC, figsize[1] * _SC), **k)
    def _sv(self, *a, dpi=150, **k): return _savefig(self, *a, dpi=dpi / _SC, **k)
    plt.subplots = _sp; matplotlib.figure.Figure.savefig = _sv
    # slide versions: no super-titles (the slide has its own), short panel titles, legends below the plots
    import math, matplotlib.axes
    matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
    _SHORT = {'Delayed recall': 'Delayed recall: episodes fully recalled', 'Richiamo ritardato': 'Richiamo ritardato: episodi richiamati per intero', 'Counting': 'Counting aⁿbⁿ (solid n ≤ 12, faded 13–24)', 'Exp. 7': ''}
    _setylabel = matplotlib.axes.Axes.set_ylabel
    _YSHORT = {'bits per character (lower is better)': 'bits per character', 'training time (s, one CPU thread)': 'training time (s)'}
    matplotlib.axes.Axes.set_ylabel = lambda self, label, *a, **k: _setylabel(self, _YSHORT.get(label, label), *a, **k)
    _settitle = matplotlib.axes.Axes.set_title
    def _st(self, label, *a, **k):
        for key, short in _SHORT.items():
            if str(label).startswith(key): label = short
        return _settitle(self, label, *a, **k)
    matplotlib.axes.Axes.set_title = _st
    _LSHORT = {'Syn²Pre (hard, live), calibrated, order chosen on validation': 'Syn²Pre (calibrated)',
               'Syn²Pre (hard, live), uncalibrated': 'Syn²Pre (uncalibrated)',
               'Syn²Pre, text, extrapolated with the fitted slope': 'Syn²Pre, text (extrapolated)',
               'LSTM, text (steps used × s/step)': 'LSTM, text', 'Transformer, text (steps used × s/step)': 'Transformer, text',
               'Kneser–Ney (order 5), text': 'Kneser–Ney, text'}
    _legend = matplotlib.axes.Axes.legend
    def _lg(self, *a, **k):
        h, l = self.get_legend_handles_labels(); l = [_LSHORT.get(x, x) for x in l]
        if len(self.figure.axes) == 1:                  # one plot: legend inside, top left, with headroom above the data
            if self.get_yscale() == 'log':
                lo, hi = self.get_ylim(); self.set_ylim(lo, hi * (hi / lo) ** 0.35)
            return _legend(self, h, l, loc='upper left', fontsize=matplotlib.rcParams['font.size'] * 0.8, frameon=False, ncol=2)
        self.figure._slide_legend = (h, l)
    matplotlib.axes.Axes.legend = _lg
    def _sv(self, *a, dpi=150, **k):
        if getattr(self, '_slide_legend', None):
            h, l = self._slide_legend; fs = matplotlib.rcParams['font.size'] * 0.9; W = self.get_size_inches()[0]
            entry = max(len(x) for x in l) * 0.55 * fs / 72 + 0.7          # inches per legend column
            ncol = max(1, min(len(l), 4, int(W * 0.97 // entry))); rows = math.ceil(len(l) / ncol)
            frac = (rows * 0.30 + 0.15) / self.get_size_inches()[1]
            self.tight_layout(rect=(0, frac, 1, 1))
            self.legend(h, l, loc='lower center', ncol=ncol, frameon=False, fontsize=matplotlib.rcParams['font.size'] * 0.9)
        return _savefig(self, *a, dpi=dpi / _SC, **k)
    matplotlib.figure.Figure.savefig = _sv
if os.environ.get('FIG_LANG'):                 # Italian figure versions (figlang.py)
    import figlang; figlang.install(os.environ['FIG_LANG'])
plt.rcParams.update({'font.size': float(os.environ.get('FIG_FONT', 10)), 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999999', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .8,
                     'axes.titleweight': 'bold', 'axes.titlesize': float(os.environ.get('FIG_FONT', 10)) + 1, 'legend.frameon': False, 'lines.linewidth': 2})


def style(m):
    if m in ('bayes', 'persistence'): return dict(color=C['ref'], ls='--', lw=1.5)
    if m.startswith('syn2pre'):
        ls = ':' if m in ('syn2pre_live', 'syn2pre_abs_live') else '--' if 'graded' in m else '-'
        return dict(color=C['syn2pre'], ls=ls, marker='o', ms=5)
    key = 'nvar' if m.startswith('nvar') else m
    return dict(color=C[key], marker='o', ms=4)


def xticks(ax, xs):
    ax.set_xticks(xs); ax.set_xticklabels([f'{x:,}'.replace(',', ' ') for x in xs]); ax.minorticks_off()


def curve(ax, xs, stats, m, label_end=True):
    xticks(ax, xs)
    mu = np.array([np.mean(stats[x]) for x in xs]); sd = np.array([np.std(stats[x]) for x in xs])
    st = style(m); ax.plot(xs, mu, label=LABEL.get(m, m), **st)
    if m not in ('bayes', 'persistence'): ax.fill_between(xs, mu - sd, mu + sd, color=st['color'], alpha=.12, lw=0)
    return mu


def load(name):
    p = os.path.join(RES, name); return json.load(open(p)) if os.path.exists(p) else None


def md_table(rows, header):
    s = '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n'
    return s + ''.join('| ' + ' | '.join(map(str, r)) + ' |\n' for r in rows)


TABLES = []


# ------------------------------------------------------------------ exp 1
def exp1():
    d = load('exp1_finite_state.json')
    if not d: return
    A = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in d:
        for m, v in r['results'].items():
            A[(r['source'], m, 'acc')][r['N']].append(v['acc']); A[(r['source'], m, 'nll')][r['N']].append(v['nll'])
    Ns = [100, 300, 1000, 3000, 10000]
    ms = ['bayes', 'kneser_ney', 'lstm', 'transformer', 'syn2pre_hard_live', 'syn2pre_graded_live']
    title = {'parity': 'Sparse-parity recurrence (x_t = x_{t-1}⊕x_{t-4}⊕x_{t-7}, 5 % noise)',
             'pfa': 'Random probabilistic automaton (10 states, 4 symbols)'}
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
    for i, src in enumerate(('parity', 'pfa')):
        for j, met in enumerate(('acc', 'nll')):
            ax = axs[i, j]
            for m in ms: curve(ax, Ns, A[(src, m, met)], m)
            ax.set_xscale('log'); xticks(ax, Ns); ax.set_xlabel('training tokens (N)')
            ax.set_ylabel('test accuracy' if met == 'acc' else 'test log-loss (nats/token)')
            ax.set_title(title[src] if j == 0 else ('' if True else ''), loc='left', fontsize=10)
            if met == 'nll': ax.set_ylim(0, 1.3 if src == 'parity' else 1.4)
    axs[0, 0].legend(loc='lower right', fontsize=9)
    fig.suptitle('Exp. 1 — Finite-memory symbolic sources: accuracy (left) and log-loss (right) vs training size\nmean ± sd over 3 seeds', fontsize=11, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'exp1_finite_state.png'), dpi=150); plt.close(fig)
    for src in ('parity', 'pfa'):
        rows = []
        for m in ms + ['syn2pre_hard_indep', 'syn2pre_graded_indep']:
            rows.append([LABEL.get(m, m)] + [f"{np.mean(A[(src, m, 'acc')][N]):.3f} / {np.mean(A[(src, m, 'nll')][N]):.2f}" for N in Ns])
        TABLES.append(f'### Exp. 1 — {src}: accuracy / log-loss (nats), mean of 3 seeds\n\n' + md_table(rows, ['model'] + [f'N={N}' for N in Ns]))


# ------------------------------------------------------------------ exp 2
def exp2():
    d = load('exp2_chaos.json'); nv = load('exp2_nvar_vpt.json')
    if not d: return
    nvd = {(r['N'], r['seed']): r['nvar_vpt_selected'] for r in (nv or [])}
    A = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in d:
        res = dict(r['results'])
        if r['system'] == 'lorenz' and (r['N'], r['seed']) in nvd: res['nvar'] = nvd[(r['N'], r['seed'])]
        for m, v in res.items():
            A[(r['system'], r.get('noise', 0.), m, 'nrmse')][r['N']].append(v['nrmse'])
            if 'vpt' in v: A[(r['system'], r.get('noise', 0.), m, 'vpt')][r['N']].append(v['vpt'])
    Ns = [250, 500, 1000, 2000, 4000]
    fig, axs = plt.subplots(2, 2, figsize=(12, 9)); axs = axs.ravel()
    panels = [('mackey_glass', 0.0, 'nrmse', 'Mackey–Glass, clean: one-step NRMSE'),
              ('mackey_glass', 0.05, 'nrmse', 'Mackey–Glass, 5 % noise: one-step NRMSE'),
              ('lorenz', 0, 'nrmse', 'Lorenz-63: one-step NRMSE'),
              ('lorenz', 0, 'vpt', 'Lorenz-63: free-run valid time')]
    for ax, (s, nz, met, t) in zip(axs, panels):
        for m in ['persistence', 'esn', 'gaussian_process', 'nvar' if s == 'lorenz' else 'nvar_poly', 'lstm', 'syn2pre_indep', 'syn2pre_live']:
            if met == 'vpt' and m in ('syn2pre_live', 'persistence'): continue
            if A[(s, nz, m, met)]: curve(ax, Ns, A[(s, nz, m, met)], m)
        ax.set_xscale('log'); xticks(ax, Ns); ax.set_xlabel('training samples (N)'); ax.set_title(t, loc='left', fontsize=10)
        if met == 'nrmse': ax.set_yscale('log'); ax.set_ylabel('NRMSE (log scale, lower is better)')
        else: ax.set_ylabel('Lyapunov times (higher is better)')
    axs[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('Exp. 2 — Chaotic dynamics (mean ± sd over 3 seeds)', fontsize=11, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'exp2_chaos.png'), dpi=150); plt.close(fig)
    for s, nz in (('mackey_glass', 0.0), ('mackey_glass', 0.05), ('lorenz', 0)):
        rows = []
        for m in ['syn2pre_indep', 'syn2pre_live', 'gaussian_process', 'esn', 'nvar' if s == 'lorenz' else 'nvar_poly', 'lstm', 'persistence']:
            fmt = lambda v: f'{v:.4f}' if v >= 1e-3 else f'{v:.1e}'
            cell = lambda N: fmt(np.mean(A[(s, nz, m, 'nrmse')][N])) + (f" / {np.mean(A[(s, nz, m, 'vpt')][N]):.1f}" if A[(s, nz, m, 'vpt')] else '')
            rows.append([LABEL.get(m, m)] + [cell(N) for N in Ns])
        TABLES.append(f"### Exp. 2 — {s} (noise {nz}): one-step NRMSE" + (' / valid prediction time (Lyapunov times)' if s == 'lorenz' else '') +
                      '\n\n' + md_table(rows, ['model'] + [f'N={N}' for N in Ns]))


# ------------------------------------------------------------------ exp 3
def exp3():
    parts = [load('exp3_text.json') or load('exp3_text_fromlog.json')]
    d = [r for p in parts if p for r in p]
    if not d: return
    syn = collections.defaultdict(dict); base = collections.defaultdict(dict)
    for r in d:
        if 'order' in r:
            for m, v in r['results'].items(): syn[(m, r['order'])][r['N']] = v
        else:
            for m, v in r['results'].items(): base[m][r['N']] = v
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    for j, met in enumerate(('acc', 'bpc')):
        ax = axs[j]
        for m in ('kneser_ney', 'lstm', 'transformer'):
            xs = sorted(base[m]); ax.plot(xs, [base[m][x][met] for x in xs], label=LABEL[m], **style(m))
        for (m, k), dd in sorted(syn.items()):
            if m != 'syn2pre_hard_live': continue
            xs = sorted(dd); st = style(m); st['alpha'] = .35 + .2 * (k - 2)
            ax.plot(xs, [dd[x][met] for x in xs], label=f'Syn²Pre (hard, live), order {k}', **st)
        if met == 'bpc': ax.axhline(np.log2(49), **style('bayes')); ax.text(2100, np.log2(49) + .1, 'uniform guess', color='#666666', fontsize=8)
        ax.set_xscale('log'); xticks(ax, [2000, 8000, 32000, 128000, 391186]); ax.set_xlabel('training characters (N)')
        ax.set_ylabel('top-1 next-char accuracy' if met == 'acc' else 'bits per character (lower is better)')
    axs[0].legend(fontsize=8)
    fig.suptitle('Exp. 3 — Character-level English (49 symbols); Syn²Pre limited to N ≤ 32k by its O(N²) training', fontsize=11, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'exp3_text.png'), dpi=150); plt.close(fig)
    rows = []
    for m in ('kneser_ney', 'lstm', 'transformer'):
        for N in sorted(base[m]):
            v = base[m][N]; rows.append([LABEL[m], N, f"{v['acc']:.3f}", f"{v['bpc']:.2f}", '1.00', f"{v['train_s']:.0f}" if 'train_s' in v else '< 60'])
    for (m, k), dd in sorted(syn.items()):
        for N in sorted(dd):
            v = dd[N]; rows.append([LABEL.get(m, m) + f' k={k}', N, f"{v['acc']:.3f}", f"{v['bpc']:.2f}", f"{v['coverage']:.2f}", f"{v['train_s']:.0f}" if v['train_s'] == v['train_s'] else 'see log'])
    TABLES.append('### Exp. 3 — character-level English (2000 test chars)\n\n' + md_table(rows, ['model', 'N', 'accuracy', 'bpc', 'coverage', 'train s']))


# ------------------------------------------------------------------ exp 4
def exp4():
    parts = [load('exp4_long_range.json') or load('exp4_long_range_fromlog.json')]
    d = [r for p in parts if p for r in p]
    if not d: return
    A = collections.defaultdict(list)
    for r in d:
        m = r['model']
        if r['task'] == 'recall' and m.startswith('syn2pre'):
            w = int(m.split('_')[-1]); m = '_'.join(m.split('_')[:2]) + ('_span' if w == r['param'] + 4 else f'_{w}')
        for split, v in r['results'].items(): A[(r['task'], r['param'], m, split)].append(v['episode_acc'])
    fig, axs = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    Ts = [0, 5, 20, 50]
    lab = {'syn2pre_hard_4': ('Syn²Pre hard, window 4', ':'), 'syn2pre_hard_8': ('Syn²Pre hard, window 8', '-.'),
           'syn2pre_hard_span': ('Syn²Pre hard, window T+4 (spans gap)', '-'), 'syn2pre_graded_span': ('Syn²Pre graded, window T+4', '--')}
    rowsm = ['lstm', 'transformer'] + list(lab); names = [LABEL.get(m, lab.get(m, (m,))[0]) for m in rowsm]
    cols = [(T, sp) for T in Ts for sp in ('seen_combos', 'unseen_combos')]
    M = np.full((len(rowsm), len(cols)), np.nan)
    for i, m in enumerate(rowsm):
        for j, (T, sp) in enumerate(cols):
            if m == 'syn2pre_hard_4' and T == 0: m2 = 'syn2pre_hard_span'
            elif m == 'syn2pre_hard_8' and T == 4: m2 = 'syn2pre_hard_span'
            else: m2 = m
            if A[('recall', T, m2, sp)]: M[i, j] = np.mean(A[('recall', T, m2, sp)])
    ax = axs[0]; ax.grid(False)
    ax.imshow(np.nan_to_num(M, nan=0), cmap='Blues', vmin=0, vmax=1.15, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; ax.text(j, i, '–' if np.isnan(v) else f'{v:.2f}', ha='center', va='center', fontsize=8,
                                 color='#666666' if np.isnan(v) else ('white' if v > .6 else '#191919'))
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=9)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f'T={T}\n' + ('seen' if sp == 'seen_combos' else 'unseen') for T, sp in cols], fontsize=8)
    for j in range(1, len(Ts)): ax.axvline(2 * j - .5, color='white', lw=3)
    ax.set_title('Delayed recall: episodes fully recalled (chance = 1/64 ≈ 0.02)\nseen = combinations in training, unseen = held-out (s1 = s3)', loc='left', fontsize=10)
    ax = axs[1]; models = ['lstm', 'transformer', 'syn2pre_hard_2', 'syn2pre_hard_4', 'syn2pre_hard_8', 'syn2pre_hard_16', 'syn2pre_hard_25', 'syn2pre_graded_8', 'syn2pre_graded_25']
    x = np.arange(len(models)); wdt = .38
    for k, (split, alpha) in enumerate((('in_dist', 1.), ('extrapolation', .45))):
        ys = [np.mean(A[('counting', 12, m, split)]) if A[('counting', 12, m, split)] else 0 for m in models]
        cols = [C['lstm'] if m == 'lstm' else C['transformer'] if m == 'transformer' else C['syn2pre'] for m in models]
        bars = ax.bar(x + (k - .5) * wdt, ys, wdt - .04, color=cols, alpha=alpha, label='n ≤ 12 (train range)' if k == 0 else 'n = 13…24 (extrapolation)')
        for xi, y in zip(x + (k - .5) * wdt, ys): ax.text(xi, y + .02, f'{y:.2f}', ha='center', fontsize=7, color='#444444')
    ax.set_xticks(x); ax.set_xticklabels(['LSTM', 'Transf.', 'S² w2', 'S² w4', 'S² w8', 'S² w16', 'S² w25', 'S² gr. w8', 'S² gr. w25'], rotation=30, fontsize=8)
    ax.set_ylabel('episodes fully correct'); ax.set_ylim(0, 1.12); ax.set_title('Counting aⁿbⁿ (solid: n ≤ 12, faded: n = 13…24)', loc='left', fontsize=10)
    fig.suptitle('Exp. 4 — Long-range dependencies and length generalisation', fontsize=11, x=.01, ha='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'exp4_long_range.png'), dpi=150); plt.close(fig)
    from calib import wilson
    def wcell(vals, per):
        if not vals: return '–'
        n = per * len(vals); k = int(round(np.mean(vals) * n)); lo, hi = wilson(k, n)
        return f'{k / n:.2f} [{lo:.2f}, {hi:.2f}]'
    rows = []
    for m in ['lstm', 'transformer'] + list(lab):
        rows.append([LABEL.get(m, lab.get(m, (m,))[0])] + [' / '.join(wcell(A[('recall', T, m, s)], 300) for s in ('seen_combos', 'unseen_combos')) for T in Ts])
    TABLES.append('### Exp. 4a — delayed recall: episodes fully recalled, seen / unseen combinations [95 % Wilson CI]\n\nNeural models: 3 seeds × 300 episodes per cell; Syn²Pre (deterministic): 300 episodes.\n\n' + md_table(rows, ['model'] + [f'T={T}' for T in Ts]))
    pretty = lambda m: LABEL.get(m) or ('Syn²Pre ' + ('hard' if 'hard' in m else 'graded') + ', window ' + m.split('_')[-1])
    rows = [[pretty(m)] + [wcell(A[('counting', 12, m, s)][:1] if m.startswith('syn2pre') else A[('counting', 12, m, s)], 12) for s in ('in_dist', 'extrapolation')] for m in models]
    TABLES.append('### Exp. 4b — counting aⁿbⁿ: episodes fully correct [95 % Wilson CI]\n\n12 test lengths per split; neural models pooled over 3 seeds (36 episodes); Syn²Pre is deterministic, so its 3 runs are identical and count once (12 episodes).\n\n' + md_table(rows, ['model', 'n ≤ 12', 'n = 13…24']))


if __name__ == '__main__':
    import analysis_v2 as A2
    for v2, v1 in ((A2.exp1, exp1), (A2.exp2, exp2), (A2.exp3, exp3)):
        if not v2(): v1()
    exp4()
    for f in (A2.exp5, A2.exp6, A2.exp7, A2.exp8): f()
    import re as _re
    ALL = A2.P.TABLES + TABLES          # analysis_v2 imports this file as module `plots`: merge both lists
    ALL = sorted(ALL, key=lambda t: int(_re.search(r'Exp\. (\d+)', t).group(1)))   # stable: keeps order within an experiment
    open(os.path.join(HERE, '..', 'report', 'tables', 'results_tables.md'), 'w').write('# Result tables (generated by experiments/plots.py)\n\n' + '\n'.join(ALL))
    print('\n'.join(ALL))
