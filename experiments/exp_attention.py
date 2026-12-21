"""Attention ablation of Syn2Pre on every experiment, with the verified-equivalent engine (fastsyn).

Variants = attention condition x B2 temporal attention:
  soft | hard | top1 | none    x    indep (B2 off) | live (B2 on)
(hard is omitted for real-valued data: an unseen real window never matches a stored one exactly.)
Each variant chooses its own window order on validation, as in the v2 protocol.
Data, splits, seeds and scored positions are those of exp1_v2 / exp2_v2 / exp3_v2 / exp4 / exp6,
so the baselines' saved predictions can be compared position by position.
Outputs: results/attn/<exp>_*.npz|json
Usage:  python exp_attention.py [exp1|exp2|exp3|exp4|exp6 ...]   (default: all)
"""
import sys, os, time, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results', 'attn'); os.makedirs(OUT, exist_ok=True)
SYM = [f'{c}_{l}' for c in ('soft', 'hard', 'top1', 'none') for l in ('indep', 'live')]
REAL = [f'{c}_{l}' for c in ('soft', 'top1', 'none') for l in ('indep', 'live')]


def split(v): c, l = v.split('_'); return c, l == 'live'


# ================================================================== Exp 1 (finite-state)
def exp1_job(args):
    source, seed, N = args; t0 = time.time()
    from exp1_finite_state import make_data
    from fastsyn import FastSym
    from calib import tune, scores
    train, val, test, bayes, V = make_data(source, seed); tr = [str(s) for s in train[:N]]; S0 = 9
    alpha = [str(i) for i in range(V)]; val_s = [str(s) for s in val]; test_s = [str(s) for s in test]
    yv, yt = np.array(val[S0:]), np.array(test[S0:]); best = {}
    for k in range(1, 10):
        if k >= len(tr) // 2: break
        m = FastSym(k, alpha).learn(tr)
        for v in SYM:
            c, live = split(v); Pv = m.predict_stream(val_s, c, live)[S0 - k:]
            lam = tune(Pv, yv); nll = scores(Pv, yv, lam)['nll']
            if v not in best or nll < best[v][0]: best[v] = (nll, k, m)
    out = dict(y_val=yv, y_test=yt)
    for v, (_, k, m) in best.items():
        c, live = split(v)
        out[v + '_val'] = m.predict_stream(val_s, c, live)[S0 - k:]; out[v + '_test'] = m.predict_stream(test_s, c, live)[S0 - k:]
        out[v + '_order'] = k
    np.savez_compressed(os.path.join(OUT, f'exp1_{source}_s{seed}_N{N}.npz'), **out)
    print('exp1', source, seed, N, f'{time.time() - t0:.0f}s', flush=True)


# ================================================================== Exp 2 (chaos)
def exp2_job(args):
    kind = args[0]; t0 = time.time()
    from fastsyn import FastReal
    from exp2_chaos import mackey_glass, lorenz, mg_windows, nrmse, vpt
    R = {}
    if kind == 'mg':
        _, N, noise, seed = args
        clean = mackey_glass(6000 + 24, seed=seed); rg = np.random.default_rng(100 + seed)
        obs = clean + noise * clean.std() * rg.normal(size=len(clean))
        t_tr = np.arange(18, 18 + N); t_te = np.arange(4800, 5800)
        m = FastReal(4, 1).learn_windows(mg_windows(obs, t_tr), obs[t_tr + 6][:, None])
        Wt = mg_windows(obs, t_te)
        for v in REAL:
            c, live = split(v); P = m.predict_windows(Wt, obs[t_te + 6][:, None], c, live)
            R[v] = dict(nrmse=nrmse([p[0] for p in P], clean[t_te + 6]))
        tag = f'mg_N{N}_noise{noise}_s{seed}'
    else:
        _, N, seed = args
        X = lorenz(9000, seed=seed); sd = X.std(0); tr = X[:N + 1]; va = X[4000:5000]; te = X[5000:9000]
        starts = list(range(200, 3600, 170))[:20]; vstarts = list(range(4020, 4600, 60)); H = 400

        def windows(S, k): return np.stack([S[i - k + 1:i + 1].ravel() for i in range(k - 1, len(S) - 1)]), S[k:]

        models = {k: FastReal(3 * k, 3).learn_windows(*windows(tr, k)) for k in (1, 2)}

        def free(m, k, S, s, c):
            hist = list(S[s - k + 1:s + 1]); out = []
            for _ in range(H):
                p = m.query(np.ravel(hist[-k:]), c, False); out.append(p); hist.append(p)
            return np.array(out)
        for v in REAL:
            c, live = split(v)
            def one(k, S):
                W, Y = windows(S, k); return nrmse(np.array(models[k].predict_windows(W, Y, c, live)), Y)
            k1 = min((1, 2), key=lambda k: one(k, va)); R[v] = dict(nrmse=one(k1, te), order=k1)
            if not live:
                kv = max((1, 2), key=lambda k: np.mean([vpt(free(models[k], k, X, s, c), X[s + 1:s + 1 + H], sd) for s in vstarts]))
                R[v]['vpt'] = float(np.mean([vpt(free(models[kv], kv, te, s, c), te[s + 1:s + 1 + H], sd) for s in starts]))
        tag = f'lorenz_N{N}_s{seed}'
    json.dump(R, open(os.path.join(OUT, f'exp2_{tag}.json'), 'w'))
    print('exp2', tag, f'{time.time() - t0:.0f}s', {k: round(v['nrmse'], 4) for k, v in R.items()}, flush=True)


# ================================================================== Exp 3 (text)
def exp3_job(args):
    N, k = args; t0 = time.time()
    from text_data import splits
    from fastsyn import FastSym
    tr, va, te, V = splits(); NTEST, NVAL, START = 2000, 1000, 8
    te = list(te[:NTEST]); va = list(va[:NVAL])
    m = FastSym(k, V).learn(list(tr[:N])); tt = time.time() - t0
    out = dict(train_s=tt, witnesses=m.n, b2=len(m.b2.m))
    for v in SYM:
        c, live = split(v); t1 = time.time()
        out[v + '_val'] = m.predict_stream(va, c, live)[START - k:]; out[v + '_test'] = m.predict_stream(te, c, live)[START - k:]
        out[v + '_query_ms'] = 1e3 * (time.time() - t1) / (len(va) + len(te))
    np.savez_compressed(os.path.join(OUT, f'exp3_N{N}_k{k}.npz'), **out)
    print('exp3', N, k, f'train {tt:.0f}s total {time.time() - t0:.0f}s witnesses {m.n}', flush=True)


# ================================================================== Exp 4 (long range)
def exp4_job(args):
    task, param, w, seed = args; t0 = time.time()
    from exp4_long_range import make_task
    from fastsyn import FastSym
    tr, va, te, V = make_task(task, param, seed); m = FastSym(w, V)
    for seq, _ in tr: m.learn(['^'] * (w - 1) + seq)
    R = {}
    for v in SYM:
        c, live = split(v); R[v] = {}
        for name, eps in te.items():
            ok_eps = []
            for seq, tgt in eps:
                P = m.predict_stream(['^'] * (w - 1) + seq, c, live); res = []
                for t, f in enumerate(tgt):
                    if not f: continue
                    p = P[t - 1]
                    if np.isnan(p).any(): res.append(False); continue
                    top = np.flatnonzero(p == p.max()); res.append(len(top) == 1 and V[top[0]] == seq[t])
                ok_eps.append(all(res))
            R[v][name] = float(np.mean(ok_eps))
    json.dump(R, open(os.path.join(OUT, f'exp4_{task}_{param}_w{w}_s{seed}.json'), 'w'))
    print('exp4', task, param, w, seed, f'{time.time() - t0:.0f}s', {k: list(v.values()) for k, v in R.items() if k.endswith('live')}, flush=True)


# ================================================================== Exp 6 (infilling)
def exp6_job(args):
    seed, N = args; t0 = time.time()
    from exp1_finite_state import PFA
    from exp6_infill import windows, W
    from fastsyn import FastSym
    pfa = PFA(seed); rg = np.random.default_rng(500 + seed)
    train = pfa.sample(N, rg); val = pfa.sample(1000, rg); test = pfa.sample(3000, rg)
    Xv, Jv = windows(np.array(val), 1000, rg); Xt, Jt = windows(np.array(test), 3000, rg)
    alpha = [str(i) for i in range(4)]; out = {}
    for width, tag in ((W, ''), (5, '_local')):
        m = FastSym(width - 1, alpha).learn([str(s) for s in train])
        for c in ('soft', 'hard', 'top1', 'none'):
            for split_, X, J in (('val', Xv, Jv), ('test', Xt, Jt)):
                P = np.full((len(X), 4), np.nan)
                for r, (x, j) in enumerate(zip(X, J)):
                    s0 = int(np.clip(j - width // 2, 0, W - width)); xx = x[s0:s0 + width]; jj = j - s0
                    row = [str(t) for t in xx]; row[jj] = None
                    o = m.query(row, c, False)
                    if o is not None: P[r] = o[jj] / o[jj].sum()
                out[f'{c}{tag}_{split_}'] = P
    np.savez_compressed(os.path.join(OUT, f'exp6_s{seed}_N{N}.npz'), **out)
    print('exp6', seed, N, f'{time.time() - t0:.0f}s', flush=True)


def run(job):
    import threadpoolctl
    with threadpoolctl.threadpool_limits(1):
        name, args = job
        return {'exp1': exp1_job, 'exp2': exp2_job, 'exp3': exp3_job, 'exp4': exp4_job, 'exp6': exp6_job}[name](args)


def jobs(which):
    J = []
    if 'exp3' in which:      # longest first
        J += [('exp3', (391186, 4)), ('exp3', (391186, 3)), ('exp3', (128000, 3)), ('exp3', (128000, 4))] + \
             [('exp3', (N, k)) for N in (32000, 8000, 2000) for k in (4, 3, 2)]
    if 'exp3_391k4' in which:  # single job: full corpus, window order 4
        J += [('exp3', (391186, 4))]
    if 'exp4' in which:
        for T in (50, 20, 5, 0):
            for w in sorted({T + 4, 8, 4}, reverse=True):
                for s in (0, 1, 2): J.append(('exp4', ('recall', T, w, s)))
        for w in (25, 16, 8, 4, 2):
            for s in (0, 1, 2): J.append(('exp4', ('counting', 12, w, s)))
    if 'exp1' in which:
        J += [('exp1', (src, s, N)) for N in (10000, 3000, 1000, 300, 100) for src in ('parity', 'pfa') for s in (0, 1, 2)]
    if 'exp2' in which:
        J += [('exp2', ('lorenz', N, s)) for N in (4000, 2000, 1000, 500, 250) for s in (0, 1, 2)]
        J += [('exp2', ('mg', N, nz, s)) for N in (4000, 2000, 1000, 500, 250) for nz in (0.0, 0.05) for s in (0, 1, 2)]
    if 'exp6' in which:
        J += [('exp6', (s, N)) for N in (3000, 1000, 300) for s in (0, 1, 2)]
    return J


if __name__ == '__main__':
    which = sys.argv[1:] or ['exp1', 'exp2', 'exp3', 'exp4', 'exp6']
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 15))) as ex:
        list(ex.map(run, jobs(which)))
