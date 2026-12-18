"""Baselines used against Syn2Pre.

Symbolic sequences:  interpolated Kneser-Ney n-gram, LSTM, causal Transformer (GPT-style).
Real-valued series:  Echo State Network, NVAR (next-generation reservoir computing),
                     Gaussian-process regression, LSTM regressor.
All neural models are trained with Adam + early stopping on a validation split.
"""
import math, time, copy
from collections import defaultdict, Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# thread count is set by each experiment worker
DEV = 'cpu'


# =============================================================================
# Symbolic: interpolated Kneser-Ney
# =============================================================================
class KneserNey:
    """Interpolated Kneser-Ney with absolute discount D, context length `order`."""

    def __init__(self, order, D=0.75):
        self.n, self.D = order, D

    def fit(self, episodes, vocab):
        self.V = list(vocab); self.Vn = len(self.V)
        self.c = [defaultdict(Counter) for _ in range(self.n + 1)]   # c[k][ctx][w]
        for seq in episodes:
            for t in range(len(seq)):
                for k in range(0, self.n + 1):
                    if t - k < 0: break
                    self.c[k][tuple(seq[t - k:t])][seq[t]] += 1
        # continuation counts for lower orders
        self.cc = [defaultdict(Counter) for _ in range(self.n + 1)]
        for k in range(1, self.n + 1):
            for ctx, cnt in self.c[k].items():
                for w in cnt: self.cc[k - 1][ctx[1:]][w] += 1
        return self

    def prob(self, ctx):
        ctx = tuple(ctx)[-self.n:] if self.n else ()
        p = np.full(self.Vn, 1.0 / self.Vn)
        idx = {w: i for i, w in enumerate(self.V)}
        for k in range(0, len(ctx) + 1):
            h = ctx[len(ctx) - k:] if k else ()
            table = self.c[k] if k == len(ctx) else self.cc[k]
            cnt = table.get(h)
            if not cnt: continue
            tot = sum(cnt.values()); D = self.D
            new = np.zeros(self.Vn)
            for w, c in cnt.items():
                if w in idx: new[idx[w]] = max(c - D, 0) / tot
            new += D * len(cnt) / tot * p
            p = new
        return p / p.sum()


# =============================================================================
# Symbolic: neural next-token models
# =============================================================================
class LSTMLM(nn.Module):
    def __init__(self, V, d=128, layers=2, drop=0.1, io_drop=0.0):
        super().__init__()
        self.emb = nn.Embedding(V, d); self.rnn = nn.LSTM(d, d, layers, batch_first=True, dropout=drop if layers > 1 else 0)
        self.out = nn.Linear(d, V); self.io = nn.Dropout(io_drop)      # io_drop=0: identical to the v1/v2 model

    def forward(self, x):
        h, _ = self.rnn(self.io(self.emb(x))); return self.out(self.io(h))


class TransformerLM(nn.Module):
    def __init__(self, V, d=128, layers=3, heads=4, ctx=256, drop=0.1):
        super().__init__()
        self.emb = nn.Embedding(V, d); self.pos = nn.Embedding(ctx, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation='gelu')
        self.tr = nn.TransformerEncoder(layer, layers); self.ln = nn.LayerNorm(d); self.out = nn.Linear(d, V)
        self.ctx = ctx

    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.full((T, T), float('-inf')), 1)
        h = self.emb(x) + self.pos(torch.arange(T))[None]
        return self.out(self.ln(self.tr(h, mask=mask, is_causal=True)))


def make_windows(episodes, L, weights=None):
    """Cut episodes into (input, target, lossmask) blocks of length <= L (+1)."""
    X, Y, M = [], [], []
    for e, seq in enumerate(episodes):
        w = np.ones(len(seq)) if weights is None else weights[e]
        step = L
        for s in range(0, max(1, len(seq) - 1), step):
            a = seq[s:s + L + 1]
            if len(a) < 2: continue
            pad = L + 1 - len(a)
            X.append(list(a[:-1]) + [0] * pad); Y.append(list(a[1:]) + [0] * pad)
            m = list(w[s + 1:s + len(a)]) + [0] * pad; M.append(m)
    return torch.tensor(X), torch.tensor(Y), torch.tensor(M, dtype=torch.float)


def _crop_batch(episodes, weights, L, bs, rg):
    """Random crops of length L+1 (episodes shorter than that are taken whole, padded)."""
    X = np.zeros((bs, L), int); Y = np.zeros((bs, L), int); M = np.zeros((bs, L))
    lens = np.array([len(e) for e in episodes], float)
    idx = rg.choice(len(episodes), bs, p=lens / lens.sum())
    for r, e in enumerate(idx):
        seq = episodes[e]; w = np.ones(len(seq)) if weights is None else weights[e]
        s = rg.integers(0, len(seq) - L) if len(seq) > L + 1 else 0
        a = seq[s:s + L + 1]; n = len(a) - 1
        X[r, :n] = a[:-1]; Y[r, :n] = a[1:]; M[r, :n] = w[s + 1:s + 1 + n]
    return torch.tensor(X), torch.tensor(Y), torch.tensor(M, dtype=torch.float)


def train_lm(kind, train_eps, val_eps, V, *, L=128, train_w=None, val_w=None, max_steps=6000, eval_every=50,
             bs=32, lr=2e-3, patience=12, d=128, layers=None, seed=0, time_budget=900, min_steps=500,
             drop=0.1, weight_decay=0.01, deterministic=False, io_drop=0.0, **_):
    """Train an LSTM / Transformer next-token model on random crops; early stopping on
    validation loss evaluated every `eval_every` steps (patience in evaluations)."""
    if deterministic:                  # bit-reproducible runs: one thread, deterministic kernels
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed); rg = np.random.default_rng(seed)
    if kind == 'lstm': model = LSTMLM(V, d, layers or 2, drop=drop, io_drop=io_drop)
    else: model = TransformerLM(V, d, layers or 3, ctx=L, drop=drop)
    Xv, Yv, Mv = make_windows(val_eps, L, val_w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, bad, t0 = float('inf'), None, 0, time.time()
    for step in range(1, max_steps + 1):
        model.train(); Xb, Yb, Mb = _crop_batch(train_eps, train_w, L, bs, rg)
        loss = F.cross_entropy(model(Xb).reshape(-1, V), Yb.reshape(-1), reduction='none')
        loss = (loss * Mb.reshape(-1)).sum() / Mb.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % eval_every == 0:
            vl = eval_lm_loss(model, Xv, Yv, Mv, V)
            if vl < best - 1e-4: best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else: bad += 1
            if (bad >= patience and step >= min_steps) or (not deterministic and time.time() - t0 > time_budget): break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval(); model.train_seconds = time.time() - t0; model.steps = step; model.val_loss = best
    return model


@torch.no_grad()
def eval_lm_loss(model, X, Y, M, V):
    model.eval(); tot = n = 0.
    for i in range(0, len(X), 128):
        lg = model(X[i:i + 128]); l = F.cross_entropy(lg.reshape(-1, V), Y[i:i + 128].reshape(-1), reduction='none')
        tot += (l * M[i:i + 128].reshape(-1)).sum().item(); n += M[i:i + 128].sum().item()
    return tot / max(n, 1)


@torch.no_grad()
def lm_stream_probs(model, seq, L):
    """Causal next-token distribution for every position t>=1 of seq, sliding context <= L."""
    model.eval(); out = []
    x = torch.tensor(seq)
    if isinstance(model, LSTMLM) or len(seq) <= L:
        if isinstance(model, LSTMLM):
            P = F.softmax(model(x[None, :-1]), -1)[0]; return P.numpy()
        P = F.softmax(model(x[None, :-1]), -1)[0]; return P.numpy()
    # transformer, long stream: chunks with half-overlapping context
    probs = np.zeros((len(seq) - 1, model.out.out_features))
    first = F.softmax(model(x[None, :L]), -1)[0].numpy(); probs[:L] = first
    t = L
    while t < len(seq) - 1:
        a = t - L // 2; blk = x[a:a + L]
        P = F.softmax(model(blk[None]), -1)[0].numpy()
        k = min(L - L // 2, len(seq) - 1 - t)
        probs[t:t + k] = P[L // 2:L // 2 + k]; t += k
    return probs


def prob_scores(P, targets):
    """P: array (n,V) of probabilities, targets: int ids."""
    P = np.asarray(P); y = np.asarray(targets)
    pr = P[np.arange(len(y)), y]
    eps = 1e-4 / P.shape[1]
    nll = float(np.mean(-np.log((1 - 1e-4) * pr + eps)))
    return dict(acc=float(np.mean(P.argmax(1) == y)), nll=nll, bpc=nll / math.log(2), coverage=1.0)


# =============================================================================
# Real-valued: ESN, NVAR, GP, LSTM regressor
# =============================================================================
class ESN:
    """Leaky echo state network with ridge readout (Jaeger 2001; Lukosevicius 2012)."""

    def __init__(self, n=600, rho=0.9, leak=0.5, in_scale=0.5, ridge=1e-6, density=0.05, seed=0, washout=100):
        self.__dict__.update(locals()); del self.__dict__['self']

    def _init(self, d):
        rg = np.random.default_rng(self.seed)
        W = rg.normal(size=(self.n, self.n)) * (rg.random((self.n, self.n)) < self.density)
        W *= self.rho / max(abs(np.linalg.eigvals(W)))
        self.W, self.Win = W, rg.uniform(-self.in_scale, self.in_scale, (self.n, d + 1))

    def _run(self, U, h=None):
        H = np.zeros((len(U), self.n)); h = np.zeros(self.n) if h is None else h
        for t, u in enumerate(U):
            h = (1 - self.leak) * h + self.leak * np.tanh(self.W @ h + self.Win @ np.r_[1, u]); H[t] = h
        return H, h

    def fit(self, U, Y):
        """U[t] -> Y[t] (Y[t] = U[t+1] for one-step forecasting)."""
        self.mu, self.sd = U.mean(0), U.std(0) + 1e-12
        self._init(U.shape[1]); H, self.h = self._run((U - self.mu) / self.sd)
        H, Yn = H[self.washout:], ((Y - self.mu) / self.sd)[self.washout:]
        Z = np.c_[np.ones(len(H)), H]
        self.Wout = np.linalg.solve(Z.T @ Z + self.ridge * np.eye(Z.shape[1]), Z.T @ Yn)
        return self

    def predict_teacher(self, U_hist, U):
        """One-step predictions on U after warming the state up on U_hist."""
        _, h = self._run((U_hist - self.mu) / self.sd)
        H, _ = self._run((U - self.mu) / self.sd, h)
        return np.c_[np.ones(len(H)), H] @ self.Wout * self.sd + self.mu

    def free_run(self, U_hist, steps):
        _, h = self._run((U_hist - self.mu) / self.sd); out = []
        y = (np.c_[1, h[None]] @ self.Wout)[0]
        for _ in range(steps):
            out.append(y * self.sd + self.mu)
            h = (1 - self.leak) * h + self.leak * np.tanh(self.W @ h + self.Win @ np.r_[1, y])
            y = np.r_[1, h] @ self.Wout
        return np.array(out)


class NVAR:
    """Next-generation reservoir computing (Gauthier et al., Nat. Commun. 2021).
    Features: constant + k delayed copies (stride s) + unique quadratic monomials.
    Predicts the increment x[t+1]-x[t].
    """

    def __init__(self, k=2, s=1, ridge=1e-6):
        self.k, self.s, self.ridge = k, s, ridge

    def feats(self, X):
        lin = np.concatenate([X[(self.k - 1 - j) * self.s: len(X) - j * self.s] for j in range(self.k)], 1)
        iu = np.triu_indices(lin.shape[1])
        quad = (lin[:, :, None] * lin[:, None, :])[:, iu[0], iu[1]]
        return np.c_[np.ones(len(lin)), lin, quad]

    @property
    def warm(self): return (self.k - 1) * self.s

    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0)
        Z = (X - self.mu) / self.sd
        Fm = self.feats(Z[:-1]); D = Z[self.warm + 1:] - Z[self.warm:-1]
        self.W = np.linalg.solve(Fm.T @ Fm + self.ridge * np.eye(Fm.shape[1]), Fm.T @ D)
        return self

    def predict_teacher(self, X):
        """X includes warm-up; returns predictions of X[warm+1:]."""
        Z = (X - self.mu) / self.sd; Fm = self.feats(Z[:-1])
        return (Z[self.warm:-1] + Fm @ self.W) * self.sd + self.mu

    def free_run(self, X_hist, steps):
        Z = list((X_hist[-(self.warm + 1):] - self.mu) / self.sd); out = []
        for _ in range(steps):
            f = self.feats(np.array(Z[-(self.warm + 1):]))[-1]
            z = Z[-1] + f @ self.W; Z.append(z); out.append(z * self.sd + self.mu)
        return np.array(out)


class WindowLSTM(nn.Module):
    def __init__(self, d_in, d_out, h=64):
        super().__init__(); self.rnn = nn.LSTM(d_in, h, 2, batch_first=True); self.out = nn.Linear(h, d_out)

    def forward(self, x):
        h, _ = self.rnn(x); return self.out(h[:, -1])


def train_window_lstm(Xw, Yw, Xv, Yv, epochs=400, lr=3e-3, patience=25, seed=0, h=64, time_budget=600):
    """Xw: (N, window, d) normalised windows, Yw: (N, d) targets (increments)."""
    torch.manual_seed(seed)
    m = WindowLSTM(Xw.shape[2], Yw.shape[1], h); opt = torch.optim.Adam(m.parameters(), lr=lr)
    Xw, Yw, Xv, Yv = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xw, Yw, Xv, Yv))
    best, state, bad, t0 = 1e9, None, 0, time.time()
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=8)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xw))
        for i in range(0, len(Xw), 64):
            b = perm[i:i + 64]; loss = F.mse_loss(m(Xw[b]), Yw[b]); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = F.mse_loss(m(Xv), Yv).item()
        sched.step(vl)
        if vl < best * (1 - 1e-4): best, state, bad = vl, copy.deepcopy(m.state_dict()), 0
        else: bad += 1
        if bad > patience or time.time() - t0 > time_budget: break
    m.load_state_dict(state); m.eval(); m.train_seconds = time.time() - t0
    return m
