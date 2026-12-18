"""Experiment 2 - low-dimensional chaotic dynamics (real-valued sequences).

A) Mackey-Glass (tau=17), classic benchmark (Jang 1993):
   [x(t-18), x(t-12), x(t-6), x(t)] -> x(t+6); observational noise 0 % / 5 % of std,
   evaluated against the clean target. Metric: NRMSE = RMSE / std(target).
B) Lorenz-63 (dt = 0.025): one-step NRMSE and autonomous free-run forecast,
   valid prediction time (VPT, Lyapunov times, lambda_max = 0.906) at error 0.4.
Training sizes N in {250, 500, 1000, 2000, 4000}; validation used for all
hyper-parameter choices (Syn2Pre: order; others: ridge, spectral radius, ...).
"""
import sys, os, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results'); os.makedirs(OUT, exist_ok=True)
SIZES = [250, 500, 1000, 2000, 4000]
LYAP = 0.906; DT = 0.025


# ------------------------------------------------------------------ data
def mackey_glass(n, tau=17, dt=0.1, seed=0):
    rg = np.random.default_rng(seed)
    hist = int(tau / dt); x = list(1.2 + 0.2 * rg.random(hist + 1)); sub = int(1 / dt)
    out = []
    for i in range((n + 1000) * sub):
        xt, xd = x[-1], x[-hist - 1]
        x.append(xt + dt * (0.2 * xd / (1 + xd ** 10) - 0.1 * xt))
        if i % sub == 0: out.append(x[-1])
        if len(x) > 4 * hist: x = x[-2 * hist - 2:]
    return np.array(out[1000:1000 + n])


def lorenz(n, dt=DT, seed=0):
    rg = np.random.default_rng(seed)
    def f(s): return np.array([10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]])
    s = np.array([1., 1., 1.]) + rg.normal(size=3); out = []
    for i in range(n + 2000):
        for _ in range(10):  # RK4 with dt/10 sub-steps
            h = dt / 10; k1 = f(s); k2 = f(s + h / 2 * k1); k3 = f(s + h / 2 * k2); k4 = f(s + h * k3)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i >= 2000: out.append(s.copy())
    return np.array(out)


def mg_windows(x, idx):
    return np.stack([x[idx - 18], x[idx - 12], x[idx - 6], x[idx]], 1)


def nrmse(P, Y):
    P, Y = np.asarray(P, float), np.asarray(Y, float)
    return float(np.sqrt(np.mean((P - Y) ** 2)) / np.std(Y))


def poly(W, deg):
    from sklearn.preprocessing import PolynomialFeatures
    return PolynomialFeatures(deg).fit_transform(W)


def ridge_fit(Fm, Y, a):
    return np.linalg.solve(Fm.T @ Fm + a * np.eye(Fm.shape[1]), Fm.T @ Y)


# ------------------------------------------------------------------ Mackey-Glass
def job_mg(args):
    N, noise, seed = args
    from syn2pre_wrapper import Syn2PreWindows
    from baselines import ESN, train_window_lstm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
    clean = mackey_glass(6000 + 24, seed=seed)
    rg = np.random.default_rng(100 + seed)
    obs = clean + noise * clean.std() * rg.normal(size=len(clean))
    t_tr = np.arange(18, 18 + N); t_va = np.arange(4100, 4600); t_te = np.arange(4800, 5800)
    Wtr, Wva, Wte = mg_windows(obs, t_tr), mg_windows(obs, t_va), mg_windows(obs, t_te)
    Ytr, Yva = obs[t_tr + 6], obs[t_va + 6]; Yte = clean[t_te + 6]; Yva_c = clean[t_va + 6]
    R = {}; t0 = time.time()
    # Syn2Pre (graded; hard mode never matches unseen real windows)
    m = Syn2PreWindows(4, 1).learn_windows(Wtr, Ytr[:, None]); tt = time.time() - t0
    for live in (False, True):
        P = m.predict_windows(Wte, obs[t_te + 6][:, None], live=live)
        cov = np.mean([p is not None for p in P]); P = [p[0] if p is not None else Wte[i, -1] for i, p in enumerate(P)]
        R['syn2pre_' + ('live' if live else 'indep')] = dict(nrmse=nrmse(P, Yte), coverage=float(cov), train_s=tt, **m.stats())
    # persistence
    R['persistence'] = dict(nrmse=nrmse(Wte[:, -1], Yte))
    # polynomial ridge (NVAR-style features on the same 4 delays)
    best = None
    for deg in (2, 3, 4):
        for a in (1e-8, 1e-6, 1e-4, 1e-2):
            W = ridge_fit(poly(Wtr, deg), Ytr, a); e = nrmse(poly(Wva, deg) @ W, Yva_c)
            if best is None or e < best[0]: best = (e, deg, a, W)
    _, deg, a, W = best; R['nvar_poly'] = dict(nrmse=nrmse(poly(Wte, deg) @ W, Yte), deg=deg, ridge=a)
    # Gaussian process (ARD RBF + white noise), type-II ML hyper-parameters
    t1 = time.time()
    gp = GaussianProcessRegressor(C(1.) * RBF([1.] * 4) + WhiteKernel(1e-4), normalize_y=True, n_restarts_optimizer=1, random_state=0).fit(Wtr, Ytr)
    R['gaussian_process'] = dict(nrmse=nrmse(gp.predict(Wte), Yte), train_s=time.time() - t1)
    # ESN on the full-resolution series, readout to x(t+6)
    best = None
    for rho in (0.8, 1.0, 1.2):
        for leak in (0.3, 1.0):
            for a in (1e-8, 1e-6, 1e-4):
                esn = ESN(n=500, rho=rho, leak=leak, ridge=a, washout=min(100, N // 4), in_scale=1.0)
                esn.fit(obs[:18 + N][:, None], obs[6:24 + N][:, None])          # u(t) -> x(t+6)
                P = esn.predict_teacher(obs[3800:4100][:, None], obs[4100:4600][:, None])[:, 0]
                e = nrmse(P, Yva_c)
                if best is None or e < best[0]: best = (e, esn)
    esn = best[1]; P = esn.predict_teacher(obs[4300:4800][:, None], obs[4800:5800][:, None])[:, 0]
    R['esn'] = dict(nrmse=nrmse(P, Yte), rho=esn.rho, leak=esn.leak, ridge=esn.ridge)
    # LSTM on the delay window (as a length-4 sequence), predicting x(t+6)-x(t)
    mu, sd = obs.mean(), obs.std()
    net = train_window_lstm(((Wtr - mu) / sd)[:, :, None], ((Ytr - Wtr[:, -1]) / sd)[:, None],
                            ((Wva - mu) / sd)[:, :, None], ((Yva - Wva[:, -1]) / sd)[:, None], seed=seed, h=64)
    import torch
    with torch.no_grad(): P = net(torch.tensor((Wte - mu) / sd, dtype=torch.float32)[:, :, None]).numpy()[:, 0] * sd + Wte[:, -1]
    R['lstm'] = dict(nrmse=nrmse(P, Yte), train_s=net.train_seconds)
    print('MG', N, noise, seed, f'{time.time() - t0:.0f}s', {k: round(v['nrmse'], 4) for k, v in R.items()}, flush=True)
    return dict(system='mackey_glass', N=N, noise=noise, seed=seed, results=R)


# ------------------------------------------------------------------ Lorenz
def vpt(pred, true, sd, thr=0.4):
    e = np.sqrt(np.mean(((pred - true) / sd) ** 2, axis=1)); bad = np.flatnonzero(e > thr)
    return (bad[0] if len(bad) else len(e)) * DT * LYAP


def job_lorenz(args):
    N, seed = args
    import torch
    from syn2pre_wrapper import Syn2PreWindows
    from baselines import ESN, NVAR, train_window_lstm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
    X = lorenz(9000, seed=seed); sd = X.std(0)
    tr = X[:N + 1]; va = X[4000:5000]; te = X[5000:9000]
    starts = list(range(200, 3600, 170))[:20]; H = 400
    R = {}; t0 = time.time()

    def windows(S, k): return np.stack([S[i - k + 1:i + 1].ravel() for i in range(k - 1, len(S) - 1)]), S[k:]

    # ---- Syn2Pre: order k in {1,2}, chosen on validation one-step error
    best = None
    for k in (1, 2):
        W, Y = windows(tr, k); m = Syn2PreWindows(3 * k, 3).learn_windows(W, Y)
        Wv, Yv = windows(va, k); P = np.array(m.predict_windows(Wv))
        e = nrmse(P, Yv)
        if best is None or e < best[0]: best = (e, k, m)
    _, k, m = best; tt = time.time() - t0
    W, Y = windows(te, k)
    for live in (False, True):
        P = np.array(m.predict_windows(W, Y, live=live))
        R['syn2pre_' + ('live' if live else 'indep')] = dict(nrmse=nrmse(P, Y), order=k, train_s=tt, **m.stats())
    v = []
    for s in starts:
        hist = list(te[s - k + 1:s + 1]); out = []
        for _ in range(H):
            p = m.predict_windows([np.ravel(hist[-k:])])[0]; out.append(p); hist.append(p)
        v.append(vpt(np.array(out), te[s + 1:s + 1 + H], sd))
    R['syn2pre_indep']['vpt'] = float(np.mean(v)); R['syn2pre_indep']['vpt_all'] = v

    # ---- NVAR (Gauthier 2021): k=2, quadratic, ridge chosen on validation
    best = None
    for a in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        nv = NVAR(2, 1, a).fit(tr); P = nv.predict_teacher(va); e = nrmse(P, va[nv.warm + 1:])
        if best is None or e < best[0]: best = (e, nv)
    nv = best[1]; P = nv.predict_teacher(te)
    R['nvar'] = dict(nrmse=nrmse(P, te[nv.warm + 1:]), ridge=nv.ridge,
                     vpt=float(np.mean([vpt(nv.free_run(te[:s + 1], H), te[s + 1:s + 1 + H], sd) for s in starts])))

    # ---- ESN, hyper-parameters on validation
    best = None
    for rho in (0.6, 0.9, 1.2):
        for leak in (0.3, 1.0):
            for a in (1e-8, 1e-6, 1e-4):
                esn = ESN(n=600, rho=rho, leak=leak, ridge=a, in_scale=0.5, washout=min(100, N // 4), seed=seed).fit(tr[:-1], tr[1:])
                P = esn.predict_teacher(X[3700:4000], va[:-1]); e = nrmse(P, va[1:])
                if best is None or e < best[0]: best = (e, esn)
    esn = best[1]; P = esn.predict_teacher(X[4700:5000], te[:-1])
    R['esn'] = dict(nrmse=nrmse(P, te[1:]), rho=esn.rho, leak=esn.leak, ridge=esn.ridge,
                    vpt=float(np.mean([vpt(esn.free_run(te[max(0, s - 300):s + 1], H), te[s + 1:s + 1 + H], sd) for s in starts])))

    # ---- GP on increments (same order as Syn2Pre's best window)
    W, Y = windows(tr, 1); mu = tr.mean(0)
    t1 = time.time()
    gp = GaussianProcessRegressor(C(1.) * RBF([1.] * 3) + WhiteKernel(1e-6), normalize_y=True, n_restarts_optimizer=0, random_state=0).fit((W - mu) / sd, (Y - W) / sd)
    Wt, Yt = windows(te, 1); P = Wt + gp.predict((Wt - mu) / sd) * sd
    v = []
    for s in starts:
        x = te[s]; out = []
        for _ in range(H):
            x = x + gp.predict(((x - mu) / sd)[None])[0] * sd; out.append(x)
        v.append(vpt(np.array(out), te[s + 1:s + 1 + H], sd))
    R['gaussian_process'] = dict(nrmse=nrmse(P, Yt), vpt=float(np.mean(v)), train_s=time.time() - t1)

    # ---- LSTM on windows of 8 states, predicting the increment
    L = 8
    def lw(S): return np.stack([S[i - L + 1:i + 1] for i in range(L - 1, len(S) - 1)]), S[L:] - S[L - 1:-1]
    a, b = lw(tr); c, d = lw(va)
    mu = tr.mean(0); dsd = b.std(0)
    net = train_window_lstm((a - mu) / sd, b / dsd, (c - mu) / sd, d / dsd, seed=seed, h=64)
    e_, f_ = lw(te)
    with torch.no_grad(): P = te[L - 1:-1] + net(torch.tensor((e_ - mu) / sd, dtype=torch.float32)).numpy() * dsd
    v = []
    for s in starts:
        hist = list(te[s - L + 1:s + 1]); out = []
        with torch.no_grad():
            for _ in range(H):
                x = hist[-1] + net(torch.tensor(((np.array(hist[-L:]) - mu) / sd)[None], dtype=torch.float32)).numpy()[0] * dsd
                hist.append(x); out.append(x)
        v.append(vpt(np.array(out), te[s + 1:s + 1 + H], sd))
    R['lstm'] = dict(nrmse=nrmse(P, te[L:]), vpt=float(np.mean(v)), train_s=net.train_seconds)
    R['persistence'] = dict(nrmse=nrmse(te[:-1], te[1:]), vpt=0.0)
    print('LZ', N, seed, f'{time.time() - t0:.0f}s', {k: (round(v['nrmse'], 4), round(v.get('vpt', -1), 2)) for k, v in R.items()}, flush=True)
    return dict(system='lorenz', N=N, seed=seed, results=R)


def job(a):
    import torch; torch.set_num_threads(2)
    return job_mg(a[1:]) if a[0] == 'mg' else job_lorenz(a[1:])


if __name__ == '__main__':
    jobs = [('lz', N, s) for N in SIZES[::-1] for s in (0, 1, 2)] + \
           [('mg', N, nz, s) for N in SIZES[::-1] for nz in (0.0, 0.05) for s in (0, 1, 2)]
    if len(sys.argv) > 1: jobs = [j for j in jobs if j[0] == sys.argv[1]]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 6))) as ex:
        out = list(ex.map(job, jobs))
    json.dump(out, open(os.path.join(OUT, 'exp2_chaos.json'), 'w'), indent=1)
