"""Latency, memory and throughput of Syn2Pre and the baselines on this CPU-only laptop
(AMD Ryzen 7 5825U, 8 cores / 16 threads, 16 GB, no GPU). Run ALONE on an idle machine.

Every (task, method) is measured in a fresh process: training time, per-prediction latency
(median and 95th percentile over individual predictions, streaming as in the experiments),
and peak resident memory above the process's baseline taken after libraries and data are
loaded (so it measures the model and its working memory, not e.g. the PyTorch import). Single-thread unless stated:
  * Syn2Pre original (the distribution, via the console-equivalent wrapper)
  * Syn2Pre fast (verified-equivalent engine) in each attention condition
  * Syn2Pre fast without psi (structural optimization; exact for hard mode)
  * Kneser-Ney, LSTM, Transformer (1 and 16 threads), ESN, NVAR, GP (real-valued tasks)
Throughput with all cores: Syn2Pre fast independent queries split over 16 processes (fork),
and the neural models with 16 torch threads, batched.
Output: results/exp_latency.json
"""
import sys, os, json, time, resource, gc
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'results', 'exp_latency.json')
NQ = 300


def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def lat(times):
    t = np.array(times) * 1e3; return dict(median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)))


# ------------------------------------------------------------------ tasks
def task_data(task):
    if task.startswith('parity'):
        from exp1_finite_state import make_data
        tr, va, te, b, V = make_data('parity', 0); N = int(task.split('_')[1])
        return 'sym', [str(s) for s in tr[:N]], [str(s) for s in te[:NQ + 20]], ['0', '1'], 7
    if task.startswith('text'):
        from text_data import splits
        tr, va, te, V = splits(); N = int(task.split('_')[1])
        return 'sym', list(tr[:N]), list(te[:NQ + 20]), V, 3
    from exp2_chaos import mackey_glass, mg_windows
    x = mackey_glass(6024); N = int(task.split('_')[1]); t = np.arange(18, 18 + N); q = np.arange(4800, 4800 + NQ)
    return 'real', (mg_windows(x, t), x[t + 6][:, None]), (mg_windows(x, q), x[q + 6][:, None]), None, None


# ------------------------------------------------------------------ measurements
def m_syn_original(task, cond, live):
    from verify_fastsyn import ref_query
    from syn2pre_wrapper import Syn2PreSequence, Syn2PreWindows
    kind, tr, te, V, k = task_data(task); gc.collect(); base = rss_mb(); t0 = time.perf_counter()
    if kind == 'sym':
        m = Syn2PreSequence(k, 's').learn(tr); tt = time.perf_counter() - t0; m.reset(); times = []
        for t in range(k, k + NQ):
            s = time.perf_counter(); ref_query(m, te[t - k:t] + [None], cond, live)
            if live: m._commit(te[t - k:t], te[t], cond == 'hard')
            times.append(time.perf_counter() - s)
    else:
        (W, Y), (Wt, Yt) = tr, te; m = Syn2PreWindows(4, 1).learn_windows(W, Y); tt = time.perf_counter() - t0; m.reset(); times = []
        for i in range(NQ):
            s = time.perf_counter(); ref_query(m, m._row(Wt[i], None), cond, live)
            if live: m._commit([Wt[i]], Yt[i], False)
            times.append(time.perf_counter() - s)
    return dict(train_s=tt, mem_mb=rss_mb() - base, **lat(times))


def m_syn_fast(task, cond, live, psi=True):
    from fastsyn import FastSym, FastReal
    kind, tr, te, V, k = task_data(task); gc.collect(); base = rss_mb()
    t0 = time.perf_counter()
    if kind == 'sym':
        m = FastSym(k, V, psi=psi).learn(tr); tt = time.perf_counter() - t0; m.reset(); times = []
        for t in range(k, k + NQ):
            s = time.perf_counter(); m.query(te[t - k:t] + [None], cond, live)
            if live: m.commit(te[t - k:t] + [te[t]], cond == 'hard')
            times.append(time.perf_counter() - s)
    else:
        (W, Y), (Wt, Yt) = tr, te; m = FastReal(4, 1).learn_windows(W, Y); tt = time.perf_counter() - t0; m.reset(); times = []
        for i in range(NQ):
            s = time.perf_counter(); m.query(Wt[i], cond, live)
            if live: m.commit(Wt[i], Yt[i])
            times.append(time.perf_counter() - s)
    return dict(train_s=tt, mem_mb=rss_mb() - base, **lat(times))


def _fork_worker(args):
    lo, hi = args; m, te, k, cond = _G
    for t in range(lo, hi): m.query(te[t - k:t] + [None], cond, False)
    return hi - lo


def m_syn_fast_parallel(task, cond, procs=16):
    """Throughput of independent queries split over `procs` forked processes."""
    global _G
    kind, tr, te, V, k = task_data(task)
    from fastsyn import FastSym
    m = FastSym(k, V).learn(tr); big = (te * 40)[: 40 * NQ]; _G = (m, big, k, cond)
    n = len(big) - k; t0 = time.perf_counter()
    for t in range(k, k + 200): m.query(big[t - k:t] + [None], cond, False)
    single = 200 / (time.perf_counter() - t0)
    edges = np.linspace(k, len(big), procs + 1).astype(int)
    with mp.get_context('fork').Pool(procs) as pool:
        t0 = time.perf_counter(); done = sum(pool.map(_fork_worker, list(zip(edges[:-1], edges[1:])))); dt = time.perf_counter() - t0
    return dict(single_qps=single, parallel_qps=done / dt, procs=procs, speedup=done / dt / single)


def m_kn(task):
    from baselines import KneserNey
    kind, tr, te, V, k = task_data(task); gc.collect(); base = rss_mb()
    ix = {c: i for i, c in enumerate(V)}; trn = [ix[c] for c in tr]; ten = [ix[c] for c in te]; o = 5 if task.startswith('text') else 7
    t0 = time.perf_counter(); m = KneserNey(o).fit([trn], range(len(V))); tt = time.perf_counter() - t0; times = []
    for t in range(o, o + NQ):
        s = time.perf_counter(); m.prob(ten[t - o:t]); times.append(time.perf_counter() - s)
    return dict(train_s=tt, mem_mb=rss_mb() - base, **lat(times))


def m_neural(task, kind, threads, steps_measured=30):
    import torch; torch.set_num_threads(threads)
    from baselines import LSTMLM, TransformerLM, _crop_batch
    import torch.nn.functional as F
    _, tr, te, V, k = task_data(task); gc.collect(); base = rss_mb()
    ix = {c: i for i, c in enumerate(V)}; trn = [ix[c] for c in tr]; ten = [ix[c] for c in te]; Vn = len(V)
    big = task.startswith('text'); L = 128 if big else 64
    net = (LSTMLM(Vn, 256 if big else 64, 2) if kind == 'lstm' else TransformerLM(Vn, 128 if big else 64, 4 if big else 2, ctx=L))
    opt = torch.optim.AdamW(net.parameters(), 1e-3); rg = np.random.default_rng(0); ts = []
    for i in range(steps_measured + 5):
        X, Y, M = _crop_batch([trn], None, min(L, len(trn) - 2), 32, rg); s = time.perf_counter()
        loss = F.cross_entropy(net(X).reshape(-1, Vn), Y.reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
        if i >= 5: ts.append(time.perf_counter() - s)
    net.eval(); times = []
    with torch.no_grad():
        if kind == 'lstm':                       # true streaming: one token in, carried state
            h = None
            for t in range(NQ):
                s = time.perf_counter(); e = net.emb(torch.tensor([[ten[t]]])); o, h = net.rnn(e, h); net.out(o); times.append(time.perf_counter() - s)
        else:                                    # no KV cache: re-run the causal window per token
            x = torch.tensor(ten)[None]
            for t in range(1, NQ + 1):
                s = time.perf_counter(); net(x[:, max(0, t - L):t]); times.append(time.perf_counter() - s)
    return dict(step_s=float(np.mean(ts)), params=sum(p.numel() for p in net.parameters()), mem_mb=rss_mb() - base, **lat(times))


def m_real_baseline(task, kind):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
    from exp2_chaos import poly, ridge_fit, mackey_glass
    from baselines import ESN
    _, (W, Y), (Wt, Yt), _, _ = task_data(task); gc.collect(); base = rss_mb(); t0 = time.perf_counter(); times = []
    if kind == 'gp':
        m = GaussianProcessRegressor(C(1.) * RBF([1.] * 4) + WhiteKernel(1e-4), normalize_y=True, random_state=0).fit(W, Y[:, 0]); tt = time.perf_counter() - t0
        for i in range(NQ): s = time.perf_counter(); m.predict(Wt[i:i + 1]); times.append(time.perf_counter() - s)
    elif kind == 'nvar':
        Wc = ridge_fit(poly(W, 3), Y[:, 0], 1e-6); tt = time.perf_counter() - t0
        for i in range(NQ): s = time.perf_counter(); poly(Wt[i:i + 1], 3) @ Wc; times.append(time.perf_counter() - s)
    else:
        x = mackey_glass(6024); N = len(W); esn = ESN(n=500, rho=1.0, leak=1.0, ridge=1e-6, washout=min(100, N // 4), in_scale=1.0)
        esn.fit(x[:18 + N][:, None], x[6:24 + N][:, None]); tt = time.perf_counter() - t0
        u = (x[4800:4800 + NQ][:, None] - esn.mu) / esn.sd; h = np.zeros(esn.n)
        for i in range(NQ):
            s = time.perf_counter()
            h = (1 - esn.leak) * h + esn.leak * np.tanh(esn.W @ h + esn.Win @ np.r_[1, u[i]]); np.r_[1, h] @ esn.Wout
            times.append(time.perf_counter() - s)
    return dict(train_s=tt, mem_mb=rss_mb() - base, **lat(times))


def call(spec):
    import threadpoolctl
    fn, args = spec
    lim = args[-1] if fn == 'm_neural' else 1
    with threadpoolctl.threadpool_limits(lim):
        return globals()[fn](*args)


def specs():
    S = []
    for task in ('parity_1000', 'text_2000', 'text_32000'):
        for cond, live in (('soft', False), ('hard', False), ('soft', True), ('hard', True)):
            if task != 'text_32000': S.append((task, f'syn2pre_original_{cond}_{"live" if live else "indep"}', 'm_syn_original', (task, cond, live)))
            S.append((task, f'syn2pre_fast_{cond}_{"live" if live else "indep"}', 'm_syn_fast', (task, cond, live)))
        for cond in ('top1', 'none'): S.append((task, f'syn2pre_fast_{cond}_indep', 'm_syn_fast', (task, cond, False)))
        S.append((task, 'syn2pre_fast_nopsi_hard_indep', 'm_syn_fast', (task, 'hard', False, False)))
        S.append((task, 'syn2pre_fast_nopsi_hard_live', 'm_syn_fast', (task, 'hard', True, False)))
        S.append((task, 'kneser_ney', 'm_kn', (task,)))
        for kind in ('lstm', 'transformer'):
            for th in (1, 8, 16): S.append((task, f'{kind}_{th}thr', 'm_neural', (task, kind, th)))
    S.append(('text_32000', 'syn2pre_fast_soft_parallel16', 'm_syn_fast_parallel', ('text_32000', 'soft')))
    S.append(('text_32000', 'syn2pre_fast_hard_parallel16', 'm_syn_fast_parallel', ('text_32000', 'hard')))
    for cond, live in (('soft', False), ('soft', True)):
        S.append(('mg_2000', f'syn2pre_original_{cond}_{"live" if live else "indep"}', 'm_syn_original', ('mg_2000', cond, live)))
        S.append(('mg_2000', f'syn2pre_fast_{cond}_{"live" if live else "indep"}', 'm_syn_fast', ('mg_2000', cond, live)))
    for kind in ('gp', 'nvar', 'esn'): S.append(('mg_2000', kind, 'm_real_baseline', ('mg_2000', kind)))
    return S


if __name__ == '__main__':
    R = json.load(open(OUT)) if os.path.exists(OUT) else {}
    info = {}
    try:
        info['power'] = open('/sys/class/power_supply/BAT0/status').read().strip()
        info['governor'] = open('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor').read().strip()
    except OSError: pass
    info['load_before'] = os.getloadavg(); R['_machine'] = info
    for task, name, fn, args in specs():
        key = f'{task}|{name}'
        if key in R: continue
        if fn == 'm_syn_fast_parallel':          # needs its own process pool: run from the (non-daemonic) main process
            R[key] = call((fn, args))
        else:
            with mp.get_context('spawn').Pool(1, maxtasksperchild=1) as pool:
                R[key] = pool.apply(call, ((fn, args),))
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in R[key].items()}, flush=True)
        json.dump(R, open(OUT, 'w'), indent=1)
