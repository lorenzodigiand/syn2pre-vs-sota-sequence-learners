"""Experiment 3 - character-level English (high entropy, sparse contexts, 49 symbols).

Corpus: Python language reference prose (text_data.py), 391k train / 23k val / 46k test chars.
Syn2Pre: order k in {2,3,4}, N in {2k, 8k} and {3,4} at N=32k (quadratic training
cost prevents more); hard (default) and graded inference, live and independent.
Baselines: Kneser-Ney (order chosen on validation), LSTM, Transformer, N up to 391k.
All models are scored on the same first NTEST test characters (positions >= 8).
"""
import sys, os, json, time, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results'); os.makedirs(OUT, exist_ok=True)
NTEST = 2000; START = 8


def job_syn(args):
    N, k = args
    from text_data import splits
    from syn2pre_wrapper import Syn2PreSequence, symbolic_scores
    tr, va, te, V = splits(); te = list(te[:NTEST])
    t0 = time.time(); m = Syn2PreSequence(k, 's').learn(list(tr[:N])); tt = time.time() - t0
    R = {}
    for hard, live in ((True, True), (True, False), (False, True)):
        t1 = time.time(); p = m.predict_stream(te, live=live, hard=hard)
        R[f"syn2pre_{'hard' if hard else 'graded'}_{'live' if live else 'indep'}"] = dict(
            symbolic_scores(p[START - k:], te[START:], len(V)), order=k, train_s=tt, test_s=time.time() - t1, **m.stats())
    print('SYN', N, k, {a: (round(b['acc'], 3), round(b['bpc'], 2), round(b['coverage'], 2)) for a, b in R.items()}, f'{time.time() - t0:.0f}s', flush=True)
    return dict(N=N, order=k, results=R)


def job_base(args):
    N, = args
    import torch; torch.set_num_threads(3)
    from text_data import splits
    from baselines import KneserNey, train_lm, lm_stream_probs, prob_scores
    tr, va, te, V = splits(); ix = {c: i for i, c in enumerate(V)}
    trn = [ix[c] for c in tr[:N]]; van = [ix[c] for c in va]; ten = [ix[c] for c in te[:NTEST]]
    R = {}; t0 = time.time()
    best = None
    for k in range(1, 9):
        m = KneserNey(k).fit([trn], range(len(V)))
        P = np.array([m.prob(van[max(0, t - k):t]) for t in range(8, 5000)])
        nll = -np.mean(np.log(P[np.arange(len(P)), van[8:5000]]))
        if best is None or nll < best[0]: best = (nll, k, m)
    _, k, m = best
    P = np.array([m.prob(ten[max(0, t - k):t]) for t in range(START, len(ten))])
    R['kneser_ney'] = dict(prob_scores(P, ten[START:]), order=k)
    for kind, d in (('lstm', 256), ('transformer', 128)):
        L = 128
        net = train_lm(kind, [trn], [van[:8000]], len(V), L=L, d=d, layers=2 if kind == 'lstm' else 4, bs=32, lr=2e-3 if kind == 'lstm' else 1e-3,
                       patience=10, eval_every=100, max_steps=8000, seed=0, time_budget=1500)
        P = lm_stream_probs(net, ten, L)
        R[kind] = dict(prob_scores(P[START - 1:], ten[START:]), train_s=net.train_seconds, steps=net.steps,
                       params=sum(p.numel() for p in net.parameters()))
    print('BASE', N, {a: (round(b['acc'], 3), round(b['bpc'], 2)) for a, b in R.items()}, f'{time.time() - t0:.0f}s', flush=True)
    return dict(N=N, results=R)


def job(a): return job_syn(a[1:]) if a[0] == 'syn' else job_base(a[1:])


if __name__ == '__main__':
    jobs = [('syn', 32000, 4), ('syn', 32000, 3)] + [('syn', N, k) for N in (8000, 2000) for k in (4, 3, 2)] + \
           [('base', N) for N in (391186, 128000, 32000, 8000, 2000)]
    if len(sys.argv) > 1: jobs = [j for j in jobs if j[0] == sys.argv[1]]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 6))) as ex:
        out = list(ex.map(job, jobs))
    json.dump(out, open(os.path.join(OUT, 'exp3_text' + ('_' + sys.argv[1] if len(sys.argv) > 1 else '') + '.json'), 'w'), indent=1)
