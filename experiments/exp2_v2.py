"""Experiment 2, v2 supplement (same data and splits as exp2_chaos.py).

1. Syn2Pre-Δ: the same Syn2Pre relation, but the right boundary is the *increment*
   x(t+h) - x(t) instead of x(t+h). GP, NVAR and LSTM already predict increments, so this
   removes a parametrisation handicap. The machine itself is unchanged.
2. Consistent model selection for every method with tunable hyper-parameters
   (Syn2Pre order, ESN, NVAR) on Lorenz:
     one-step metric  <- hyper-parameters chosen on validation one-step NRMSE,
     free-run VPT     <- hyper-parameters chosen on validation free-run VPT.
   (GP uses type-II ML and the LSTM has no tuned knob, so their v1 numbers stand.)
Output: results/exp2_v2.json
"""
import sys, os, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from exp2_chaos import mackey_glass, lorenz, mg_windows, nrmse, vpt, SIZES, OUT

H = 400
STARTS = list(range(200, 3600, 170))[:20]          # test free-run starts (as in v1)
VSTARTS = list(range(4020, 4600, 60))              # 10 validation free-run starts


def job_mg(N, noise, seed):
    from syn2pre_wrapper import Syn2PreWindows
    clean = mackey_glass(6000 + 24, seed=seed); rg = np.random.default_rng(100 + seed)
    obs = clean + noise * clean.std() * rg.normal(size=len(clean))
    t_tr = np.arange(18, 18 + N); t_te = np.arange(4800, 5800)
    Wtr, Wte = mg_windows(obs, t_tr), mg_windows(obs, t_te)
    Dtr = (obs[t_tr + 6] - Wtr[:, -1])[:, None]; Dte = (obs[t_te + 6] - Wte[:, -1])[:, None]; Yte = clean[t_te + 6]
    t0 = time.time(); m = Syn2PreWindows(4, 1).learn_windows(Wtr, Dtr); tt = time.time() - t0; R = {}
    for live in (False, True):
        P = m.predict_windows(Wte, Dte, live=live)
        P = np.array([w[-1] + (p[0] if p is not None else 0.) for w, p in zip(Wte, P)])
        R['syn2pre_delta_' + ('live' if live else 'indep')] = dict(nrmse=nrmse(P, Yte), train_s=tt)
    print('MG', N, noise, seed, {k: round(v['nrmse'], 4) for k, v in R.items()}, flush=True)
    return dict(system='mackey_glass', N=N, noise=noise, seed=seed, results=R)


def job_lz(N, seed):
    from syn2pre_wrapper import Syn2PreWindows
    from baselines import ESN, NVAR
    X = lorenz(9000, seed=seed); sd = X.std(0); tr = X[:N + 1]; va = X[4000:5000]; te = X[5000:9000]
    R = {}; t0 = time.time()

    def windows(S, k): return np.stack([S[i - k + 1:i + 1].ravel() for i in range(k - 1, len(S) - 1)]), S[k:]

    def free_run(m, k, delta, S, s):
        hist = list(S[s - k + 1:s + 1]); out = []
        for _ in range(H):
            p = m.predict_windows([np.ravel(hist[-k:])])[0]
            x = hist[-1] + p if delta else p; out.append(x); hist.append(x)
        return np.array(out)

    # ---- Syn2Pre absolute and Δ, order k in {1, 2}
    models = {}
    for delta in (False, True):
        for k in (1, 2):
            W, Y = windows(tr, k); T = Y - W[:, -3:] if delta else Y
            models[(delta, k)] = Syn2PreWindows(3 * k, 3).learn_windows(W, T)
    for delta in (False, True):
        tag = 'syn2pre_delta' if delta else 'syn2pre_abs'
        def onestep(k, S, live=False):
            W, Y = windows(S, k); T = Y - W[:, -3:] if delta else Y
            P = np.array(models[(delta, k)].predict_windows(W, T, live=live))
            return nrmse(P + W[:, -3:] if delta else P, Y)
        k1 = min((1, 2), key=lambda k: onestep(k, va))
        kv = max((1, 2), key=lambda k: np.mean([vpt(free_run(models[(delta, k)], k, delta, X, s), X[s + 1:s + 1 + H], sd) for s in VSTARTS]))
        v = [vpt(free_run(models[(delta, kv)], kv, delta, te, s), te[s + 1:s + 1 + H], sd) for s in STARTS]
        R[tag] = dict(nrmse=onestep(k1, te), nrmse_live=onestep(k1, te, live=True), order_onestep=k1, order_vpt=kv, vpt=float(np.mean(v)), vpt_all=v)

    # ---- NVAR: both selections
    grid = [NVAR(2, 1, a).fit(tr) for a in 10.0 ** np.arange(-9, 0)]
    one = min(grid, key=lambda nv: nrmse(nv.predict_teacher(va), va[nv.warm + 1:]))
    fr = max(grid, key=lambda nv: np.mean([vpt(nv.free_run(X[:s + 1], H), X[s + 1:s + 1 + H], sd) for s in VSTARTS]))
    R['nvar'] = dict(nrmse=nrmse(one.predict_teacher(te), te[one.warm + 1:]), ridge_onestep=one.ridge, ridge_vpt=fr.ridge,
                     vpt=float(np.mean([vpt(fr.free_run(te[:s + 1], H), te[s + 1:s + 1 + H], sd) for s in STARTS])))

    # ---- ESN: both selections over the v1 grid
    grid = []
    for rho in (0.6, 0.9, 1.2):
        for leak in (0.3, 1.0):
            for a in (1e-8, 1e-6, 1e-4):
                grid.append(ESN(n=600, rho=rho, leak=leak, ridge=a, in_scale=0.5, washout=min(100, N // 4), seed=seed).fit(tr[:-1], tr[1:]))
    one = min(grid, key=lambda e: nrmse(e.predict_teacher(X[3700:4000], va[:-1]), va[1:]))
    fr = max(grid, key=lambda e: np.mean([vpt(e.free_run(X[s - 300:s + 1], H), X[s + 1:s + 1 + H], sd) for s in VSTARTS]))
    R['esn'] = dict(nrmse=nrmse(one.predict_teacher(X[4700:5000], te[:-1]), te[1:]),
                    vpt=float(np.mean([vpt(fr.free_run(te[max(0, s - 300):s + 1], H), te[s + 1:s + 1 + H], sd) for s in STARTS])),
                    onestep_cfg=[one.rho, one.leak, one.ridge], vpt_cfg=[fr.rho, fr.leak, fr.ridge])
    print('LZ', N, seed, f'{time.time() - t0:.0f}s', {k: (round(v['nrmse'], 5), round(v['vpt'], 2)) for k, v in R.items()}, flush=True)
    return dict(system='lorenz', N=N, seed=seed, results=R)


def job(a): return job_mg(*a[1:]) if a[0] == 'mg' else job_lz(*a[1:])


if __name__ == '__main__':
    jobs = [('lz', N, s) for N in SIZES[::-1] for s in (0, 1, 2)] + \
           [('mg', N, nz, s) for N in SIZES[::-1] for nz in (0.0, 0.05) for s in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 4))) as ex:
        out = list(ex.map(job, jobs))
    json.dump(out, open(os.path.join(OUT, 'exp2_v2.json'), 'w'), indent=1)
