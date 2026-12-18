"""Experiment 3, v2: same protocol as exp3_text.py, but every model's predicted
distributions are saved (validation and test) so that
  * Syn2Pre's probabilities can be smoothed with a validation-tuned uniform mixture,
  * 95 % CIs and paired differences can be bootstrapped on identical positions.
Runs N <= 32k (where Syn2Pre is compared). Outputs: results/v2/exp3_*.npz
"""
import sys, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results', 'v2'); os.makedirs(OUT, exist_ok=True)
NTEST, NVAL, START = 2000, 1000, 8


def job_syn(N, k):
    from text_data import splits
    from syn2pre_wrapper import Syn2PreSequence
    from calib import dense
    tr, va, te, V = splits(); te = list(te[:NTEST]); va = list(va[:NVAL])
    t0 = time.time(); m = Syn2PreSequence(k, 's').learn(list(tr[:N])); tt = time.time() - t0
    out = dict(train_s=tt, order=k, N=N, **{f'stat_{a}': b for a, b in m.stats().items()})
    for hard, live in ((True, True), (True, False), (False, True)):
        name = f"{'hard' if hard else 'graded'}_{'live' if live else 'indep'}"
        for split, s in (('val', va), ('test', te)):
            p = m.predict_stream(s, live=live, hard=hard)
            out[f'{name}_{split}'] = dense(p[START - k:], V)
    np.savez_compressed(os.path.join(OUT, f'exp3_syn_N{N}_k{k}.npz'), **out)
    print('SYN', N, k, f'{time.time() - t0:.0f}s', flush=True)


def job_base(N):
    import torch; torch.set_num_threads(2)
    from text_data import splits
    from baselines import KneserNey, train_lm, lm_stream_probs
    tr, va, te, V = splits(); ix = {c: i for i, c in enumerate(V)}
    trn = [ix[c] for c in tr[:N]]; van = [ix[c] for c in va]; ten = [ix[c] for c in te[:NTEST]]
    t0 = time.time(); out = {}
    best = None
    for k in range(1, 9):
        m = KneserNey(k).fit([trn], range(len(V)))
        P = np.array([m.prob(van[max(0, t - k):t]) for t in range(8, 5000)])
        nll = -np.mean(np.log(P[np.arange(len(P)), van[8:5000]]))
        if best is None or nll < best[0]: best = (nll, k, m)
    _, k, m = best
    out['kneser_ney_test'] = np.array([m.prob(ten[max(0, t - k):t]) for t in range(START, len(ten))]); out['kneser_ney_order'] = k
    vv = van[:NVAL]
    out['kneser_ney_val'] = np.array([m.prob(vv[max(0, t - k):t]) for t in range(START, len(vv))])
    for kind, d in (('lstm', 256), ('transformer', 128)):
        net = train_lm(kind, [trn], [van[:8000]], len(V), L=128, d=d, layers=2 if kind == 'lstm' else 4, bs=32,
                       lr=2e-3 if kind == 'lstm' else 1e-3, patience=10, eval_every=100, max_steps=8000, seed=0, time_budget=1500)
        out[f'{kind}_test'] = lm_stream_probs(net, ten, 128)[START - 1:]; out[f'{kind}_train_s'] = net.train_seconds
        out[f'{kind}_val'] = lm_stream_probs(net, vv, 128)[START - 1:]
    np.savez_compressed(os.path.join(OUT, f'exp3_base_N{N}.npz'), **out)
    print('BASE', N, f'{time.time() - t0:.0f}s', flush=True)


def job(a): return job_syn(*a[1:]) if a[0] == 'syn' else job_base(*a[1:])


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'base':
        with ProcessPoolExecutor(max_workers=3) as ex: list(ex.map(job, [('base', N) for N in (32000, 8000, 2000)]))
        sys.exit()
    jobs = [('syn', 32000, 3), ('base', 32000), ('base', 8000), ('base', 2000)] + \
           [('syn', N, k) for N in (8000, 2000) for k in (4, 3, 2)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 10))) as ex:
        list(ex.map(job, jobs))
