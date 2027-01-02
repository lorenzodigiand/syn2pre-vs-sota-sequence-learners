"""Slide figure for the Experiment 11 worked query (N = 1000, mask B): what was visible, the window 1-NN copies,
and the answers of 1-NN and LF3 against the truth. Output presentations/figures/exp11_example[_it].png."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ.setdefault('FIG_DIR', os.path.join(HERE, '..', 'presentations', 'figures'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import analysis_exp11 as A, exp11_two_sided as E
IT = os.environ.get('LANG_REPORT') == 'it'; T = lambda en, it: it if IT else en
plt.rcParams.update({'font.size': 17, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999',
                     'axes.grid': True, 'grid.color': '#e6e6e6'})
N = 1000; Ms = {N: A.methods(N)}; y, hrs = A.truth(); M = Ms[N][0]
a, b = M[('lf3', 'B')]['pred'], M[('nn1', 'B')]['pred']
i = int(np.argmax(np.abs(a - b) * (np.abs(a - y) < np.abs(b - y))))
d = E.elec_data(N); kw = lambda z: z * d['sd'] + d['mu']; x = kw(d['Xte'][i]); vis = E.MASKS['B']
nn = kw(d['Z'][int(np.argmin(((d['Z'][:, vis] - d['Xte'][i][vis]) ** 2).sum(1)))])
off = np.arange(-4, 3); fig, ax = plt.subplots(figsize=(13, 5.2))
ax.plot(off, nn, color='#f47230', lw=2.5, ls='--', marker='o', ms=7, label=T('closest training window (1-NN copies its value at t)', 'finestra di addestramento più vicina (1-NN copia il suo valore in t)'))
ax.plot(off[vis], x[vis], ls='', marker='o', ms=15, color='#15202B', zorder=4, label=T('visible hours (both methods see only these)', 'ore visibili (entrambi i metodi vedono solo queste)'))
ax.axvspan(-0.45, 0.45, color='#e8f0fb', zorder=0)
ax.scatter([0], [y[i]], marker='*', s=520, color='#15202B', zorder=5, label=T(f'true value {y[i]:.2f} kW', f'valore vero {y[i]:.2f} kW'.replace('.', ',')))
ax.scatter([0], [b[i]], marker='D', s=220, color='#f47230', zorder=5, label=T(f'1-NN: {b[i]:.2f} kW', f'1-NN: {b[i]:.2f} kW'.replace('.', ',')))
ax.scatter([0], [a[i]], marker='o', s=300, color='#257de0', zorder=5, label=T(f'LF3 (average of similar windows): {a[i]:.2f} kW', f'LF3 (media di finestre simili): {a[i]:.2f} kW'.replace('.', ',')))
ax.set_xticks(off); ax.set_xticklabels([T('t−4', 't−4'), 't−3', 't−2', 't−1', T('t (hidden)', 't (nascosta)'), 't+1', 't+2'])
ax.set_ylabel('kW'); ax.set_ylim(0, 4.3); ax.set_xlim(-4.4, 2.4)
ax.legend(loc='upper left', frameon=False, fontsize=14)
if IT: ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')))
fig.tight_layout(); fig.savefig(os.path.join(os.environ['FIG_DIR'], f'exp11_example{"_it" if IT else ""}.png'), dpi=150); plt.close(fig)
print(hrs[i], round(y[i], 2), round(b[i], 2), round(a[i], 2))
