"""Experiment 10: a fix for B2. Instead of replacing the B1 attention with the B2 prediction (reference
behaviour), mix them: a = (1 - beta) * B1 + beta * B2. beta = 1 is the reference live mode, beta = 0 is B2 off.
beta is chosen on validation (with the window order where the task has one); the whole beta sweep is saved.
Data, splits, seeds and scoring are those of the attention ablation (exp_attention.py).
Outputs: results/b2mix/<exp>_*.json
"""
import sys, os, time, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results', 'b2mix'); os.makedirs(OUT, exist_ok=True)
BETAS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


def exp1_job(args):
    source, seed, N = args; t0 = time.time()
    from exp1_finite_state import make_data
    from fastsyn import FastSym
    from calib import tune, scores, per_position
    train, val, test, bayes, V = make_data(source, seed); tr = [str(s) for s in train[:N]]; S0 = 9
    alpha = [str(i) for i in range(V)]; val_s = [str(s) for s in val]; test_s = [str(s) for s in test]
    yv, yt = np.array(val[S0:]), np.array(test[S0:]); R = {}
    models = {k: FastSym(k, alpha).learn(tr) for k in range(1, 10) if k < len(tr) // 2}
    for cond in ('soft', 'hard'):
        sweep = {}
        for b in BETAS:
            best = None
            for k, m in models.items():
                m.b2_mix = b; Pv = m.predict_stream(val_s, cond, True)[S0 - k:]
                lam = tune(Pv, yv); nll = scores(Pv, yv, lam)['nll']
                if best is None or nll < best[0]: best = (nll, k, lam)
            nll, k, lam = best; m = models[k]; m.b2_mix = b
            Pt = m.predict_stream(test_s, cond, True)[S0 - k:]; st = scores(Pt, yt, lam)
            sweep[b] = dict(order=k, val_nll=nll, test_acc=st['acc'], test_nll=st['nll'], acc_pp=per_position(Pt, yt).tolist())
        chosen = min(BETAS, key=lambda b: sweep[b]['val_nll'])
        R[cond] = dict(sweep=sweep, chosen=chosen)
    json.dump(R, open(os.path.join(OUT, f'exp1_{source}_s{seed}_N{N}.json'), 'w'))
    print('exp1', source, seed, N, {c: (r['chosen'], round(r['sweep'][r['chosen']]['test_acc'], 3)) for c, r in R.items()}, f'{time.time() - t0:.0f}s', flush=True)


def exp2_job(args):
    kind = args[0]; t0 = time.time()
    from fastsyn import FastReal
    from exp2_chaos import mackey_glass, lorenz, mg_windows, nrmse
    R = {}
    if kind == 'mg':
        _, N, noise, seed = args
        clean = mackey_glass(6000 + 24, seed=seed); rg = np.random.default_rng(100 + seed)
        obs = clean + noise * clean.std() * rg.normal(size=len(clean))
        t_tr = np.arange(18, 18 + N); t_va = np.arange(3800, 4800); t_te = np.arange(4800, 5800)
        m = FastReal(4, 1).learn_windows(mg_windows(obs, t_tr), obs[t_tr + 6][:, None])
        for cond in ('soft', 'top1'):
            sweep = {}
            for b in BETAS:
                m.b2_mix = b
                ev = lambda t: nrmse([p[0] for p in m.predict_windows(mg_windows(obs, t), obs[t + 6][:, None], cond, True)], clean[t + 6])
                sweep[b] = dict(val=ev(t_va), test=ev(t_te))
            R[cond] = dict(sweep=sweep, chosen=min(BETAS, key=lambda b: sweep[b]['val']))
        tag = f'mg_N{N}_noise{noise}_s{seed}'
    else:
        _, N, seed = args
        X = lorenz(9000, seed=seed); tr = X[:N + 1]; va = X[4000:5000]; te = X[5000:9000]

        def windows(S, k): return np.stack([S[i - k + 1:i + 1].ravel() for i in range(k - 1, len(S) - 1)]), S[k:]
        models = {k: FastReal(3 * k, 3).learn_windows(*windows(tr, k)) for k in (1, 2)}
        for cond in ('soft', 'top1'):
            sweep = {}
            for b in BETAS:
                def one(k, S):
                    models[k].b2_mix = b; W, Y = windows(S, k)
                    return nrmse(np.array(models[k].predict_windows(W, Y, cond, True)), Y)
                vals = {k: one(k, va) for k in (1, 2)}; k1 = min(vals, key=vals.get)
                sweep[b] = dict(val=vals[k1], test=one(k1, te), order=k1)
            R[cond] = dict(sweep=sweep, chosen=min(BETAS, key=lambda b: sweep[b]['val']))
        tag = f'lorenz_N{N}_s{seed}'
    json.dump(R, open(os.path.join(OUT, f'exp2_{tag}.json'), 'w'))
    print('exp2', tag, {c: (r['chosen'], round(r['sweep'][r['chosen']]['test'], 4)) for c, r in R.items()}, f'{time.time() - t0:.0f}s', flush=True)


def exp4_job(args):
    T, seed = args; w = T + 4; t0 = time.time()
    from exp4_long_range import make_task
    from fastsyn import FastSym
    tr, va, te, V = make_task('recall', T, seed); m = FastSym(w, V)
    for seq, _ in tr: m.learn(['^'] * (w - 1) + seq)

    def ep_acc(eps, cond):
        ok = []
        for seq, tgt in eps:
            P = m.predict_stream(['^'] * (w - 1) + seq, cond, True); res = []
            for t, f in enumerate(tgt):
                if not f: continue
                p = P[t - 1]
                if np.isnan(p).any(): res.append(False); continue
                top = np.flatnonzero(p == p.max()); res.append(len(top) == 1 and V[top[0]] == seq[t])
            ok.append(all(res))
        return float(np.mean(ok))
    R = {}
    for cond in ('soft', 'hard'):
        sweep = {}
        for b in BETAS:
            m.b2_mix = b
            sweep[b] = dict(val=ep_acc(va, cond), **{name: ep_acc(eps, cond) for name, eps in te.items()})
        R[cond] = dict(sweep=sweep)
    json.dump(R, open(os.path.join(OUT, f'exp4_recall_{T}_w{w}_s{seed}.json'), 'w'))
    print('exp4', T, seed, {b: {n: round(x, 2) for n, x in v.items()} for b, v in R['soft']['sweep'].items()}, f'{time.time() - t0:.0f}s', flush=True)


def run(job):
    import threadpoolctl
    with threadpoolctl.threadpool_limits(1):
        name, args = job
        return {'exp1': exp1_job, 'exp2': exp2_job, 'exp4': exp4_job}[name](args)


def jobs(which):
    J = []
    if 'exp4' in which: J += [('exp4', (T, s)) for T in (20, 5) for s in (0, 1, 2)]
    if 'exp1' in which: J += [('exp1', (src, s, N)) for N in (10000, 3000, 1000, 300, 100) for src in ('parity', 'pfa') for s in (0, 1, 2)]
    if 'exp2' in which:
        J += [('exp2', ('lorenz', N, s)) for N in (4000, 2000, 1000, 500, 250) for s in (0, 1, 2)]
        J += [('exp2', ('mg', N, nz, s)) for N in (4000, 2000, 1000, 500, 250) for nz in (0.0, 0.05) for s in (0, 1, 2)]
    return J


if __name__ == '__main__':
    which = sys.argv[1:] or ['exp1', 'exp2', 'exp4']
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 6))) as ex:
        list(ex.map(run, jobs(which)))
