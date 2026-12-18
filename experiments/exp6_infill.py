"""Experiment 6 - bidirectional completion (infilling): one masked token anywhere in a window.

Source: the random probabilistic automaton of Exp. 1 (10 states, 4 symbols), where the
Bayes-optimal infill p(x_j | rest of the 8-token window) is computed exactly by summing the
true automaton's window likelihood over the 4 candidates (stationary start).
Task: 8-token windows from a held-out stream, one position j in 0..7 masked (uniform).
Models:
  Syn2Pre   : ONE `:sequence` relation learned from the training stream as usual; the masked
              window is posed directly as a partial observation (hard and graded). Two widths:
              the full 8-token window (order 7), and a local 5-token window (order 4) around the gap.
              No retraining, no task-specific objective.
  KN-Bayes  : forward Kneser-Ney LM (order on validation); candidates scored by the
              likelihood of the whole window (Bayes rule) - reuse of a one-directional model.
  BiLSTM-MLM, Transformer-MLM : bidirectional masked-token models trained specifically on
              random masked windows of the training stream (BERT-style), early stopping on validation.
Training N in {300, 1000, 3000} tokens; 1000 validation / 3000 test windows; 3 seeds.
All models get the same validation-tuned uniform interpolation (calib.py).
Output: results/v2/exp6_s<seed>_N<N>.npz
"""
import sys, os, time, copy
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results', 'v2'); os.makedirs(OUT, exist_ok=True)
W = 8; SIZES = [300, 1000, 3000]


def windows(stream, n, rg):
    st = rg.integers(0, len(stream) - W, n); j = rg.integers(0, W, n)
    return np.array([stream[s:s + W] for s in st]), j


def oracle(pfa, X, J):
    M = pfa.T.sum(1); w, v = np.linalg.eig(M.T); pi = np.real(v[:, np.argmin(abs(w - 1))]); pi = abs(pi) / abs(pi).sum()
    P = np.zeros((len(X), pfa.A))
    for r, (x, j) in enumerate(zip(X, J)):
        for c in range(pfa.A):
            y = x.copy(); y[j] = c; b = pi.copy(); L = 1.0
            for a in y:
                b = b @ pfa.T[:, a, :]; s = b.sum(); L *= s
                if s == 0: break                  # impossible fill: likelihood 0
                b = b / s
            P[r, c] = L
        P[r] /= P[r].sum()
    return P


def syn2pre(train, X, J, hard, width=W):
    """width=W: the whole 8-token window is the observation; width=5: a relation of order 4,
    queried on the 5-token sub-window that contains the gap as centrally as possible."""
    from syn2pre_wrapper import Syn2PreSequence, NAME
    import observations as obs
    m = Syn2PreSequence(width - 1, 's').learn([str(t) for t in train]); P = np.full((len(X), 4), np.nan)
    for r, (x, j) in enumerate(zip(X, J)):
        s0 = int(np.clip(j - width // 2, 0, W - width)); x = x[s0:s0 + width]; j = j - s0
        row = [str(t) for t in x]; row[j] = None
        q = obs.query(m.lab, NAME, dict(m.cfg, hard=hard), m.I, row)
        if q['completed'] is None: continue
        w = q['symbol_weights'][str(j)]; P[r] = [w.get(str(c), 0.) for c in range(4)]; P[r] /= P[r].sum()
    return P


def kn_bayes(train, val, X, J):
    from baselines import KneserNey
    best = None
    for k in range(1, 8):
        m = KneserNey(k).fit([train], range(4))
        nll = -np.mean([np.log(m.prob(val[max(0, t - k):t])[val[t]]) for t in range(9, len(val))])
        if best is None or nll < best[0]: best = (nll, m, k)
    _, m, k = best; P = np.zeros((len(X), 4))
    for r, (x, j) in enumerate(zip(X, J)):
        for c in range(4):
            y = list(x); y[j] = c
            P[r, c] = np.exp(sum(np.log(m.prob(y[max(0, t - k):t])[y[t]]) for t in range(W)))
        P[r] /= P[r].sum()
    return P


def mlm(kind, train, Xv, Jv, evals, seed):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_num_threads(2); torch.manual_seed(seed); rg = np.random.default_rng(seed)
    MASK, d = 4, 64

    class BiLSTM(nn.Module):
        def __init__(s):
            super().__init__(); s.e = nn.Embedding(5, d); s.r = nn.LSTM(d, d, 2, batch_first=True, bidirectional=True); s.o = nn.Linear(2 * d, 4)
        def forward(s, x, j): h, _ = s.r(s.e(x)); return s.o(h[torch.arange(len(j)), j])

    class Enc(nn.Module):
        def __init__(s):
            super().__init__(); s.e = nn.Embedding(5, d); s.p = nn.Embedding(W, d)
            s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 2); s.o = nn.Linear(d, 4)
        def forward(s, x, j): h = s.t(s.e(x) + s.p(torch.arange(W))[None]); return s.o(h[torch.arange(len(j)), j])

    net = BiLSTM() if kind == 'bilstm' else Enc(); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    def batch(Xb, Jb):
        x = torch.tensor(Xb); y = x[torch.arange(len(Jb)), torch.tensor(Jb)].clone(); x[torch.arange(len(Jb)), torch.tensor(Jb)] = MASK
        return x, torch.tensor(Jb), y
    xv, jv, yv = batch(Xv, Jv); best, state, bad = 1e9, None, 0; t0 = time.time()
    for step in range(1, 6001):
        net.train(); Xb, Jb = windows(train, 64, rg); x, j, y = batch(Xb, Jb)
        loss = F.cross_entropy(net(x, j), y); opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            net.eval()
            with torch.no_grad(): vl = F.cross_entropy(net(xv, jv), yv).item()
            if vl < best - 1e-4: best, state, bad = vl, copy.deepcopy(net.state_dict()), 0
            else: bad += 1
            if bad >= 15 and step >= 1000: break
    net.load_state_dict(state); net.eval(); ts = time.time() - t0; res = []
    for X, J in evals:
        x, j, _ = batch(X, J)
        with torch.no_grad(): res.append(F.softmax(net(x, j), -1).numpy())
    return res, ts


def job(args):
    seed, N = args; t0 = time.time()
    from exp1_finite_state import PFA
    pfa = PFA(seed); rg = np.random.default_rng(500 + seed)
    train = pfa.sample(N, rg); val = pfa.sample(1000, rg); test = pfa.sample(3000, rg)
    Xv, Jv = windows(np.array(val), 1000, rg); Xt, Jt = windows(np.array(test), 3000, rg)
    out = dict(y_val=Xv[np.arange(len(Jv)), Jv], y_test=Xt[np.arange(len(Jt)), Jt], j_val=Jv, j_test=Jt,
               oracle_test=oracle(pfa, Xt, Jt), oracle_val=oracle(pfa, Xv, Jv))
    for hard in (True, False):
        for width, tag in ((W, ''), (5, '_local')):
            nm = 'syn2pre_' + ('hard' if hard else 'graded') + tag
            out[nm + '_val'] = syn2pre(train, Xv, Jv, hard, width); out[nm + '_test'] = syn2pre(train, Xt, Jt, hard, width)
    out['kn_bayes_val'] = kn_bayes(train, val, Xv, Jv); out['kn_bayes_test'] = kn_bayes(train, val, Xt, Jt)
    for kind in ('bilstm', 'transformer'):
        (Pv, Pt), ts = mlm(kind, np.array(train), Xv, Jv, [(Xv, Jv), (Xt, Jt)], seed)
        out[f'{kind}_mlm_val'], out[f'{kind}_mlm_test'], out[f'{kind}_mlm_train_s'] = Pv, Pt, ts
    np.savez_compressed(os.path.join(OUT, f'exp6_s{seed}_N{N}.npz'), **out)
    print('INFILL', seed, N, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    jobs = [(s, N) for N in SIZES[::-1] for s in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 5))) as ex:
        list(ex.map(job, jobs))
