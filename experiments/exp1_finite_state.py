"""Experiment 1 - finite-memory symbolic sources, small-data regime.

Sources (known Bayes-optimal predictor):
  parity : x_t = x_{t-1} xor x_{t-4} xor x_{t-7}, each bit flipped w.p. 0.05
           (a sparse-parity recurrence: hard for gradient learners, finite context 7)
  pfa    : random probabilistic finite automaton, 10 hidden states, 4 symbols,
           2 outgoing transitions per state, symbol emitted on the transition.
           Optimal predictor = forward filter on the true automaton.
Protocol: train length N in {100,300,1000,3000,10000}; fixed validation (1000) for
order selection / early stopping; test 3000 tokens; 3 seeds.
"""
import sys, json, time, math, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results'); os.makedirs(OUT, exist_ok=True)
SIZES = [100, 300, 1000, 3000, 10000]
SEEDS = [0, 1, 2]
NVAL, NTEST = 1000, 3000


# ------------------------------------------------------------------ sources
def gen_parity(n, rg, eps=0.05):
    x = list(rg.integers(0, 2, 7))
    while len(x) < n + 7:
        b = x[-1] ^ x[-4] ^ x[-7]
        x.append(b ^ int(rg.random() < eps))
    return x[7:]


def parity_bayes(seq, eps=0.05):
    P = []
    for t in range(len(seq)):
        if t < 7: P.append([.5, .5]); continue
        b = seq[t - 1] ^ seq[t - 4] ^ seq[t - 7]; p = [eps, eps]; p[b] = 1 - eps; P.append(p)
    return np.array(P)


class PFA:
    def __init__(self, seed, S=10, A=4):
        rg = np.random.default_rng(1000 + seed)
        self.S, self.A = S, A
        self.T = np.zeros((S, A, S))       # T[s, a, s'] = P(a, s' | s)
        for s in range(S):
            dest = rg.choice(S, 2, replace=False); sym = rg.choice(A, 2, replace=False); p = rg.dirichlet([1, 1])
            for d, a, q in zip(dest, sym, p): self.T[s, a, d] += q

    def sample(self, n, rg):
        s = rg.integers(self.S); out = []
        flat = self.T.reshape(self.S, -1)
        for _ in range(n):
            k = rg.choice(flat.shape[1], p=flat[s]); a, s = divmod(k, self.S); out.append(int(a))
        return out

    def bayes(self, seq):
        # stationary initial belief
        M = self.T.sum(1); w, v = np.linalg.eig(M.T); pi = np.real(v[:, np.argmin(abs(w - 1))]); pi = abs(pi) / abs(pi).sum()
        b = pi; P = []
        for a in seq:
            pa = np.einsum('s,sad->a', b, self.T); P.append(pa)
            b = b @ self.T[:, a, :]; b /= b.sum()
        return np.array(P)


def make_data(source, seed):
    rg = np.random.default_rng(seed)
    if source == 'parity':
        train = gen_parity(max(SIZES), rg); val = gen_parity(NVAL, rg); test = gen_parity(NTEST, rg)
        bayes = parity_bayes(test); V = 2
    else:
        pfa = PFA(seed); train = pfa.sample(max(SIZES), rg); val = pfa.sample(NVAL, rg); test = pfa.sample(NTEST, rg)
        bayes = pfa.bayes(test); V = 4
    return train, val, test, bayes, V


# ------------------------------------------------------------------ runners
def run_syn2pre(train, val, test, V, orders=range(1, 10)):
    from syn2pre_wrapper import Syn2PreSequence, symbolic_scores
    res = {}
    for hard in (True, False):
        best = None
        for k in orders:
            if k >= len(train) // 2: break
            m = Syn2PreSequence(k, 's', hard=hard).learn(train)
            sv = symbolic_scores(m.predict_stream(val, live=True), val[k:], V)
            if best is None or sv['nll'] < best[0]['nll']: best = (sv, k, m)
        sv, k, m = best
        t0 = time.time(); m2 = Syn2PreSequence(k, 's', hard=hard).learn(train); tt = time.time() - t0
        for live in (True, False):
            s0 = max(k, 7)        # score the same positions (>=7) as the other models
            st = symbolic_scores(m2.predict_stream(test, live=live)[s0 - k:], test[s0:], V)
            res[f"syn2pre_{'hard' if hard else 'graded'}_{'live' if live else 'indep'}"] = dict(st, order=k, train_s=tt, **m2.stats())
    return res


def run_kn(train, val, test, V):
    from baselines import KneserNey
    best = None
    for k in range(1, 12):
        m = KneserNey(k).fit([train], range(V))
        P = np.array([m.prob(val[max(0, t - k):t]) for t in range(len(val))])
        nll = -np.mean(np.log(P[np.arange(len(val)), val]))
        if best is None or nll < best[0]: best = (nll, k, m)
    _, k, m = best
    P = np.array([m.prob(test[max(0, t - k):t]) for t in range(len(test))])
    return P, k


def run_neural(kind, train, val, test, V, seed):
    import torch; torch.set_num_threads(2)
    from baselines import train_lm, lm_stream_probs
    L = 64
    m = train_lm(kind, [train], [val], V, L=min(L, len(train) - 2), d=64, layers=2, bs=32, lr=3e-3, patience=12, max_steps=6000, seed=seed, time_budget=600)
    P = lm_stream_probs(m, test, min(L, len(train) - 2))        # predictions for test[1:]
    P = np.vstack([np.full((1, V), 1 / V), P])
    return P, m.train_seconds


def job(args):
    source, seed, N = args
    from baselines import prob_scores
    train, val, test, bayes, V = make_data(source, seed); tr = train[:N]
    t0 = time.time(); r = {}
    for name, (P, info) in [('kneser_ney', run_kn(tr, val, test, V)),
                            ('lstm', run_neural('lstm', tr, val, test, V, seed)),
                            ('transformer', run_neural('transformer', tr, val, test, V, seed))]:
        r[name] = dict(prob_scores(P[7:], test[7:]), info=info)          # score positions >= 7 for all
    syn = run_syn2pre(tr, val, test, V)
    for k, v in syn.items():
        # rescore Syn2Pre on the same positions (it predicts from position `order`)
        r[k] = v
    r['bayes'] = prob_scores(bayes[7:], test[7:])
    print(source, seed, N, f'{time.time() - t0:.0f}s', {k: round(v['acc'], 3) for k, v in r.items()}, flush=True)
    return dict(source=source, seed=seed, N=N, results=r)


if __name__ == '__main__':
    jobs = [(s, seed, N) for s in ('parity', 'pfa') for seed in SEEDS for N in SIZES]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 7))) as ex:
        out = list(ex.map(job, jobs))
    json.dump(out, open(os.path.join(OUT, 'exp1_finite_state.json'), 'w'), indent=1)
