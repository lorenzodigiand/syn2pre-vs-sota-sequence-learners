"""Experiment 1, v2 (same sources, sizes, splits and seeds as exp1_finite_state.py).

Changes w.r.t. v1:
  * every Syn2Pre variant (hard/graded x live/independent) selects its OWN order on validation;
  * every model (Syn2Pre and baselines alike) gets the same calibration step: interpolation
    with the uniform distribution, lambda tuned on validation log-loss;
  * all models are scored on the same positions (t >= 9, the largest Syn2Pre order) and their
    full predictive distributions are saved for paired block-bootstrap confidence intervals.
Output: results/v2/exp1_<source>_s<seed>_N<N>.npz
"""
import sys, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from exp1_finite_state import make_data, SIZES, SEEDS
OUT = os.path.join(os.path.dirname(__file__), 'results', 'v2'); os.makedirs(OUT, exist_ok=True)
S0 = 9            # first scored position for every model
ORDERS = range(1, 10)


def syn2pre(train, val, test, V):
    from syn2pre_wrapper import Syn2PreSequence
    from calib import dense, tune, scores
    vocab = [str(i) for i in range(V)]; out = {}; best = {}
    yv = np.array(val[S0:])
    for k in ORDERS:
        if k >= len(train) // 2: break
        m = Syn2PreSequence(k, 's').learn(train)
        for hard in (True, False):
            for live in (True, False):
                name = f"syn2pre_{'hard' if hard else 'graded'}_{'live' if live else 'indep'}"
                P = dense(m.predict_stream(val, live=live, hard=hard), vocab)[S0 - k:]
                lam = tune(P, yv); nll = scores(P, yv, lam)['nll']
                if name not in best or nll < best[name][0]: best[name] = (nll, k, lam, m)
    for name, (_, k, lam, m) in best.items():
        hard = 'hard' in name; live = 'live' in name
        out[name + '_val'] = dense(m.predict_stream(val, live=live, hard=hard), vocab)[S0 - k:]
        out[name + '_test'] = dense(m.predict_stream(test, live=live, hard=hard), vocab)[S0 - k:]
        out[name + '_order'] = k
    return out


def kn(train, val, test, V):
    from baselines import KneserNey
    best = None
    for k in range(1, 12):
        m = KneserNey(k).fit([train], range(V))
        P = np.array([m.prob(val[max(0, t - k):t]) for t in range(S0, len(val))])
        nll = -np.mean(np.log(P[np.arange(len(P)), val[S0:]]))
        if best is None or nll < best[0]: best = (nll, k, m)
    _, k, m = best
    return {'kneser_ney_val': np.array([m.prob(val[max(0, t - k):t]) for t in range(S0, len(val))]),
            'kneser_ney_test': np.array([m.prob(test[max(0, t - k):t]) for t in range(S0, len(test))]), 'kneser_ney_order': k}


def neural(kind, train, val, test, V, seed):
    import torch; torch.set_num_threads(2)
    from baselines import train_lm, lm_stream_probs
    L = min(64, len(train) - 2)
    m = train_lm(kind, [train], [val], V, L=L, d=64, layers=2, bs=32, lr=3e-3, patience=12, max_steps=6000, seed=seed, time_budget=600)
    return {f'{kind}_val': lm_stream_probs(m, val, L)[S0 - 1:], f'{kind}_test': lm_stream_probs(m, test, L)[S0 - 1:], f'{kind}_train_s': m.train_seconds}


def job(args):
    source, seed, N = args; t0 = time.time()
    train, val, test, bayes, V = make_data(source, seed); tr = train[:N]
    out = dict(V=V, y_val=np.array(val[S0:]), y_test=np.array(test[S0:]), bayes_test=bayes[S0:])
    out.update(kn(tr, val, test, V)); out.update(neural('lstm', tr, val, test, V, seed)); out.update(neural('transformer', tr, val, test, V, seed))
    out.update(syn2pre(tr, val, test, V))
    np.savez_compressed(os.path.join(OUT, f'exp1_{source}_s{seed}_N{N}.npz'), **out)
    print(source, seed, N, f'{time.time() - t0:.0f}s', {k: int(v) for k, v in out.items() if k.endswith('_order')}, flush=True)


if __name__ == '__main__':
    jobs = [(s, seed, N) for s in ('parity', 'pfa') for N in SIZES[::-1] for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 5))) as ex:
        list(ex.map(job, jobs))
