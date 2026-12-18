"""Supplement to Experiment 2 (Lorenz): NVAR with its ridge chosen on the *validation
free-run* valid prediction time instead of one-step error (one-step selection picks
near-zero ridges that are unstable in autonomous mode). Same data/test protocol."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from exp2_chaos import lorenz, vpt, nrmse, SIZES, OUT
from baselines import NVAR

H = 400; out = []
for N in SIZES:
    for seed in (0, 1, 2):
        X = lorenz(9000, seed=seed); sd = X.std(0)
        tr = X[:N + 1]; te = X[5000:9000]; starts = list(range(200, 3600, 170))[:20]
        vstarts = list(range(4000, 4600, 30))           # validation starts (inside 4000-5000)
        best = None
        for a in 10.0 ** np.arange(-9, 0):
            nv = NVAR(2, 1, a).fit(tr)
            v = np.mean([vpt(nv.free_run(X[:s + 1], H), X[s + 1:s + 1 + H], sd) for s in vstarts])
            if best is None or v > best[0]: best = (v, nv)
        nv = best[1]
        r = dict(nrmse=nrmse(nv.predict_teacher(te), te[nv.warm + 1:]), ridge=nv.ridge,
                 vpt=float(np.mean([vpt(nv.free_run(te[:s + 1], H), te[s + 1:s + 1 + H], sd) for s in starts])))
        print(N, seed, r, flush=True); out.append(dict(N=N, seed=seed, nvar_vpt_selected=r))
json.dump(out, open(os.path.join(OUT, 'exp2_nvar_vpt.json'), 'w'), indent=1)
