"""Calibration, scoring and confidence intervals shared by the v2 experiments.

* Syn2Pre returns {symbol: weight} or None (no completion). `dense` turns that into an
  (n, V) probability matrix; None rows become NaN and are later scored as uniform.
* `smooth` mixes with the uniform distribution: P_l = (1-l) P + l/V. With l = 1e-4 this is
  exactly the floor used in the first version of the report; l is tuned on validation.
* `block_bootstrap` gives 95 % CIs that respect the autocorrelation of sequence positions
  (moving blocks), pooled over seeds; `paired_diff_ci` does the same for a difference A-B
  computed on identical positions.
"""
import math
import numpy as np

LAMBDAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


def dense(preds, vocab):
    idx = {str(s): i for i, s in enumerate(vocab)}; V = len(vocab)
    P = np.full((len(preds), V), np.nan)
    for r, p in enumerate(preds):
        if p is None: continue
        row = np.zeros(V)
        for s, w in p.items():
            if s in idx: row[idx[s]] = w
        P[r] = row / row.sum() if row.sum() > 0 else np.nan
    return P


def smooth(P, lam, base=None):
    """Interpolate with a base distribution (uniform by default, or e.g. the training unigram:
    Jelinek-Mercer smoothing). Rows with no completion fall back to the base distribution."""
    V = P.shape[1]; q = np.full(V, 1.0 / V) if base is None else np.asarray(base, float)
    Q = np.where(np.isnan(P), q[None, :], P)
    return (1 - lam) * Q + lam * q[None, :]


def per_position(P, y):
    """Per-position fractional top-1 credit (ties shared; no answer = 1/V) and probability of truth."""
    V = P.shape[1]; y = np.asarray(y)
    none = np.isnan(P).any(1); Q = np.where(np.isnan(P), 1.0 / V, P)
    best = Q.max(1, keepdims=True); top = np.isclose(Q, best, rtol=0, atol=1e-12)
    credit = top[np.arange(len(y)), y] / top.sum(1)
    credit = np.where(none, 1.0 / V, credit)
    return credit.astype(float)


def scores(P, y, lam=1e-4, base=None):
    S = smooth(P, lam, base); y = np.asarray(y); pt = S[np.arange(len(y)), y]
    nll = float(np.mean(-np.log(pt)))
    return dict(acc=float(per_position(P, y).mean()), nll=nll, bpc=nll / math.log(2),
                coverage=float(1 - np.isnan(P).any(1).mean()), ece=ece(S, y), lam=lam)


def tune(Pval, yval, base=None):
    """lambda minimising validation log-loss."""
    return min(LAMBDAS, key=lambda l: scores(Pval, yval, l, base)['nll'])


def ece(S, y, bins=15):
    conf = S.max(1); pred = S.argmax(1); ok = (pred == np.asarray(y)).astype(float)
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def block_bootstrap(series_list, B=2000, block=50, seed=0):
    """series_list: one 1-D array per seed (per-position values). Returns (mean, lo, hi)."""
    rg = np.random.default_rng(seed); stats = []
    for _ in range(B):
        means = []
        for x in series_list:
            n = len(x); k = int(np.ceil(n / block)); starts = rg.integers(0, max(1, n - block + 1), k)
            idx = (starts[:, None] + np.arange(block)[None]).ravel()[:n]
            means.append(x[idx].mean())
        stats.append(np.mean(means))
    m = float(np.mean([x.mean() for x in series_list]))
    return m, float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def paired_diff_ci(a_list, b_list, **kw):
    return block_bootstrap([np.asarray(a) - np.asarray(b) for a, b in zip(a_list, b_list)], **kw)


def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d
