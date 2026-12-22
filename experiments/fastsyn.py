"""fastsyn — an optimized re-implementation of Syn2Pre Core 3 LF3's sequence path.

It computes the same quantities as the reference code (observations.acquire ->
coupled.acquire, observations.query -> coupled.execute, and the live commit), step by
step, but without the reference implementation's overheads:
  * no Instruction rebuild (np.vstack), validation or deepcopy of the state per new witness;
  * pre-allocated, amortised-growth arrays;
  * B2 kept as integer arrays (no parsing of 'u:v' string keys at every query);
  * no per-query trace / dict construction;
  * symbolic relations: one-hot coordinates are never materialised. Distances, the
    distinction radius and the psi (contrast) updates are computed on symbol ids, so a
    step costs O(n * positions) instead of O(n * positions * vocabulary).
Equivalence with the original is tested in verify_fastsyn.py (same predictions up to
floating-point rounding; see that file for the measured differences).

Attention conditions (the softmax over stored witnesses is Syn2Pre's attention):
  'soft'  graded softmax over all witnesses (the default for real-valued relations)
  'hard'  softmax restricted to exact matches on the observed coordinates (symbolic default)
  'top1'  graded attention, read out at its single most-attended witness (console readout=map)
  'none'  no query: every input coordinate masked, weights = witness counts (prior only)
B2 temporal attention: live=True (on) / False (off, independent probes).
"""
import numpy as np

TINY = np.finfo(float).tiny


def _softmax(z):
    """field.reflect on an already-summed log response z (-inf = excluded)."""
    z = np.asarray(z, float); a = np.zeros_like(z); valid = np.isfinite(z)
    if not valid.any(): return a
    a[valid] = np.exp(np.clip(z[valid] - z[valid].max(), -745, 0))
    return a / a.sum()


def _log(x):
    with np.errstate(divide='ignore'): return np.log(x)


class _B2:
    """Sparse transition counts between witnesses (unified.acquire / reflect_realize)."""

    def __init__(self):
        self.index = {}; self.u = []; self.v = []; self.m = []; self.out = np.zeros(16); self._arr = None

    def grow(self, n):
        if n > len(self.out): self.out = np.r_[self.out, np.zeros(max(n, 2 * len(self.out)) - len(self.out))]

    def add(self, u, v):
        k = self.index.get((u, v))
        if k is None:
            self.index[(u, v)] = len(self.m); self.u.append(u); self.v.append(v); self.m.append(1.0)
        else: self.m[k] += 1.0
        self.grow(u + 1); self.out[u] += 1.0; self._arr = None

    def arrays(self):
        if self._arr is None: self._arr = (np.array(self.u), np.array(self.v), np.array(self.m))
        return self._arr

    def realize(self, source, evidence, n):
        if not self.m: return np.zeros(n)
        U, V, M = self.arrays()
        z = _log(source[U]) + _log(evidence[V]) + _log(M / self.out[U])
        a = _softmax(z)
        return np.bincount(V, weights=a, minlength=n)


# ============================================================================ symbolic
class FastSym:
    """`:sequence NAME k s` relation. alphabet: every symbol that may occur (ids are internal;
    per-position vocabularies are tracked exactly as the reference code does)."""

    def __init__(self, order, alphabet, psi=True):
        """psi=False: structural optimization — skip the contrast (psi) plasticity during learning.
        Training becomes O(1) per event; hard-mode answers are unchanged (psi never enters them)."""
        self.psi = psi
        self.k = order; self.K = order + 1; self.alpha = list(alphabet); self.ix = {s: i for i, s in enumerate(self.alpha)}
        self.V = len(self.alpha); cap = 64
        self.Z = np.zeros((cap, self.K), np.int32); self.mass = np.zeros(cap); self.C = np.zeros((cap, self.K, self.V))
        self.P = np.zeros((cap, self.K)); self.cnt = np.zeros((self.K, self.V)); self.n = 0; self.rows = {}
        self.b2 = _B2(); self.last1 = np.zeros(cap); self.present = False
        self.b2_mix = None   # None: B2 replaces the B1 attention (reference); beta in [0,1]: mix (Exp. 10)

    # ------------------------------------------------------------------ storage
    def _grow(self):
        cap = 2 * len(self.mass)
        for name in ('Z', 'C', 'P'):
            a = getattr(self, name); b = np.zeros((cap,) + a.shape[1:], a.dtype); b[:len(a)] = a; setattr(self, name, b)
        for name in ('mass', 'last1'):
            a = getattr(self, name); setattr(self, name, np.r_[a, np.zeros(cap - len(a))])

    def reset(self):
        self.last1[:] = 0; self.present = False

    def _ids(self, row):
        return [None if s is None else self.ix[str(s)] for s in row]

    def _known(self, ids):
        return all(i is None or self.cnt[p, i] > 0 for p, i in enumerate(ids))

    # ------------------------------------------------------------------ psi (coupled.psi)
    def _psi(self, x, M, hard=False):
        """x: ids (K,), M: list of observed positions. Returns (a, ell, ok, mism)."""
        n = self.n; Z = self.Z[:n]; mass = self.mass[:n]
        if not M:
            ok = np.ones(n, bool); ell = np.zeros(n); return _softmax(_log(mass)), ell, ok, None
        Mi = np.array(M); xm = x[Mi]; mism = Z[:, Mi] != xm
        if hard:
            ok = ~mism.any(1); z = _log(mass); z[~ok] = -np.inf
            return _softmax(z), np.zeros(n), ok, None
        e = 2.0 * mism.sum(1)
        radius = self._radius(Z, Mi, e, n)
        b, j = np.nonzero(mism); p = Mi[j]
        q1 = np.exp(-.5 * self.C[b, p, x[p]]) / radius; q2 = np.exp(-.5 * self.C[b, p, Z[b, p]]) / radius
        ell = self.P[:n][:, Mi].sum(1) - .5 * np.bincount(b, weights=q1 + q2, minlength=n)
        a = _softmax(ell + _log(mass))
        return a, ell, np.ones(n, bool), (b, p, Z[b, p], q1, q2)

    def _radius(self, Z, Mi, e, n):
        if n < 2: return 1.0
        w = int(e.argmin()); dist = 2.0 * (Z[:, Mi] != Z[w, Mi]).sum(1); pos = dist[dist > 0]
        near = float(pos.min()) if len(pos) else 1.0
        qs = float(np.partition(e, 1)[1])
        if qs <= 0:
            pe = e[e > 0]; qs = float(pe.min()) if len(pe) else near
        c = self.cnt[Mi]; ncols = int(((c > 0) & (c < n)).sum())
        return max(min(qs, near) / max(1, ncols), TINY)

    def _evolve(self, info, delta, x):
        if info is None: return
        b, p, zb, q1, q2 = info; f = delta[b] / (1. + self.mass[b])
        v1 = f * (1. - 1. / (1. + q1)); v2 = f * (1. - 1. / (1. + q2))
        self.C[b, p, x[p]] += v1; self.C[b, p, zb] += v2; np.add.at(self.P, (b, p), v1 + v2)

    # ------------------------------------------------------------------ learning
    def acquire(self, row):
        x = np.array(self._ids(row)); key = tuple(x.tolist()); b = self.rows.get(key)
        if b is None:
            if self.n == len(self.mass): self._grow()
            b = self.n; self.rows[key] = b; self.Z[b] = x; self.mass[b] = 1.0; self.n += 1
            self.cnt[np.arange(self.K), x] += 1; self.b2.grow(self.n)
        else: self.mass[b] += 1.0
        n = self.n; cur = np.zeros(n); cur[b] = 1.0
        if not self.psi:
            if self.present: self.b2.add(int(self.last1[:n].argmax()), b)
            self.last1[:n] = cur; self.present = True; return
        L = list(range(self.k)); aL, _, _, iL = self._psi(x, L); aR, _, _, iR = self._psi(x, [self.k])
        source = self.last1[:n].copy() if self.present else np.zeros(n)
        realized = self.b2.realize(source, np.ones(n), n)
        if source.sum(): self.b2.add(int(source.argmax()), b)        # learning sources are one-hot
        if realized.sum():
            joint = _softmax(_log(aL) + _log(realized))
            if joint.sum(): aL = joint
        self._evolve(iL, cur - aL, x); self._evolve(iR, cur - aR, x)
        self.last1[:n] = cur; self.present = True

    def learn(self, seq):
        self.reset(); k = self.k
        for t in range(k, len(seq)): self.acquire(list(seq[t - k:t]) + [seq[t]])
        return self

    # ------------------------------------------------------------------ inference (coupled.execute)
    def _execute(self, x, M, hard, live):
        n = self.n; a, ell, ok, _ = self._psi(x, M, hard)
        if live and self.present and a.sum():
            prev = self.last1[:n]
            if prev.sum():
                ev = _softmax(np.where(ok, ell, -np.inf))
                dst = self.b2.realize(prev, ev, n)
                if dst.sum():
                    if self.b2_mix is None: a = dst                  # reference behaviour: B2 replaces B1
                    else: a = (1 - self.b2_mix) * a / a.sum() + self.b2_mix * dst / dst.sum()   # Exp. 10: mixing
        return a

    def query(self, row, cond='soft', live=False):
        """row: K entries, None = missing. Returns a probability vector over the alphabet for
        every missing position ({pos: vector}), or None (contradiction / unseen symbol)."""
        if cond == 'none': row = [None] * self.K          # no query: every coordinate masked
        ids = self._ids_safe(row)
        if ids is None: return None
        hard = cond == 'hard'
        M = [p for p, i in enumerate(ids) if i is not None]
        x = np.array([0 if i is None else i for i in ids])
        a = self._execute(x, M, hard, live)
        if not a.sum(): return None
        out = {}
        for p, i in enumerate(ids):
            if i is not None: continue
            if cond == 'top1':
                v = np.zeros(self.V); v[self.Z[int(a.argmax()), p]] = 1.0
            else: v = np.bincount(self.Z[:self.n, p], weights=a, minlength=self.V)
            out[p] = v
        return out

    def _ids_safe(self, row):
        try: ids = self._ids(row)
        except KeyError: return None
        return ids if self._known(ids) else None

    def commit(self, row, hard):
        """The live event: the actual full window is observed and becomes the new actuality."""
        ids = self._ids_safe(row)
        if ids is None: self.reset(); return
        a = self._execute(np.array(ids), list(range(self.K)), hard, True)
        if not a.sum(): self.reset(); return
        self.last1[:self.n] = a; self.present = True

    def predict_stream(self, seq, cond='soft', live=False):
        """Next-token completion along a test stream, as Syn2PreSequence.predict_stream.
        Returns an (len(seq)-k, V) array, NaN rows where Syn2Pre gives no completion."""
        self.reset(); k = self.k; out = np.full((len(seq) - k, self.V), np.nan)
        hard_commit = cond == 'hard'
        for t in range(k, len(seq)):
            r = self.query(list(seq[t - k:t]) + [None], cond, live)
            if r is not None:
                v = r[k]; out[t - k] = v / v.sum()
            if live: self.commit(list(seq[t - k:t]) + [seq[t]], hard_commit)
        return out


# ============================================================================ real-valued
class FastReal:
    """Real-valued relation `window (d_in reals) -> target (d_out reals)` with sequence
    semantics (`:sequence NAME k r`, or Syn2PreWindows). Dense, like the reference."""

    def __init__(self, d_in, d_out):
        self.m = d_in; self.d = d_in + d_out; cap = 64
        self.Y = np.zeros((cap, self.d)); self.C = np.zeros((cap, self.d)); self.mass = np.zeros(cap); self.n = 0
        self.mean = np.zeros(self.d); self.m2 = np.zeros(self.d); self.events = 0; self.rows = {}
        self.cmin = np.full(self.d, np.inf); self.cmax = np.full(self.d, -np.inf)
        self.b2 = _B2(); self.last1 = np.zeros(cap); self.present = False
        self.b2_mix = None   # None: B2 replaces the B1 attention (reference); beta in [0,1]: mix (Exp. 10)

    def _grow(self):
        cap = 2 * len(self.mass)
        for name in ('Y', 'C'):
            a = getattr(self, name); b = np.zeros((cap, self.d)); b[:len(a)] = a; setattr(self, name, b)
        for name in ('mass', 'last1'):
            a = getattr(self, name); setattr(self, name, np.r_[a, np.zeros(cap - len(a))])

    def reset(self):
        self.last1[:] = 0; self.present = False

    def _scale(self):
        v = self.m2 / max(self.events, 1)
        return np.where(v > 0, np.sqrt(np.maximum(v, 0)), 1.)

    def _radius(self, mask, sc, x):
        n = self.n
        if not mask.any() or n < 2: return 1.
        A = self.Y[:n][:, mask] / sc[mask]; e = np.sum((A - x[mask] / sc[mask]) ** 2, axis=1); w = int(e.argmin())
        dist = np.sum((A - A[w]) ** 2, axis=1); p = dist[dist > 0]; near = float(p.min()) if len(p) else 1.
        q = float(np.partition(e, 1)[1]); p = e[e > 0]
        if q <= 0: q = float(p.min()) if len(p) else near
        ncols = int(np.count_nonzero(self.cmax[mask] > self.cmin[mask]))
        return max(min(q, near) / max(1, ncols), TINY)

    def _psi(self, x, mask, hard=False, tol=1e-8):
        n = self.n; sc = self._scale(); Ym = self.Y[:n][:, mask]; Cm = self.C[:n][:, mask]
        r = (Ym - x[mask]) / sc[mask]; radius = self._radius(mask, sc, x)
        with np.errstate(over='ignore', invalid='ignore'):
            q = np.where(r == 0, 0., np.exp(-.5 * Cm) * r * r / radius)
        ell = (Cm - .5 * q).sum(1)
        z = ell + _log(self.mass[:n]); ok = np.ones(n, bool)
        if hard:
            ok = np.all(np.abs(Ym - x[mask]) <= tol, axis=1); ell = np.zeros(n); z = _log(self.mass[:n]); z[~ok] = -np.inf
        return _softmax(z), ell, ok, q

    def acquire(self, row):
        x = np.asarray(row, float); key = x.tobytes(); b = self.rows.get(key)
        if b is None:
            if self.n == len(self.mass): self._grow()
            b = self.n; self.rows[key] = b; self.Y[b] = x; self.mass[b] = 1.0; self.n += 1
            self.cmin = np.minimum(self.cmin, x); self.cmax = np.maximum(self.cmax, x); self.b2.grow(self.n)
        else: self.mass[b] += 1.0
        n = self.n; self.events += 1; delta = x - self.mean; self.mean += delta / self.events; self.m2 += delta * (x - self.mean)
        cur = np.zeros(n); cur[b] = 1.0
        ml = np.zeros(self.d, bool); ml[:self.m] = True; mr = ~ml
        aL, _, _, qL = self._psi(x, ml); aR, _, _, qR = self._psi(x, mr)
        source = self.last1[:n].copy() if self.present else np.zeros(n)
        realized = self.b2.realize(source, np.ones(n), n)
        if source.sum(): self.b2.add(int(source.argmax()), b)
        if realized.sum():
            joint = _softmax(_log(aL) + _log(realized))
            if joint.sum(): aL = joint
        for mask, q, a in ((ml, qL, aL), (mr, qR, aR)):
            dl = (cur - a)[:, None]; mm = self.mass[:n][:, None]
            self.C[:n, mask] = self.C[:n][:, mask] + dl / (1. + mm) * (1. - 1. / (1. + q))
        self.last1[:n] = cur; self.present = True

    def learn_windows(self, W, Y):
        self.reset()
        for w, y in zip(W, Y): self.acquire(np.r_[np.ravel(w), np.ravel(y)])
        return self

    def _execute(self, x, mask, hard, live):
        n = self.n; a, ell, ok, _ = self._psi(x, mask, hard)
        if live and self.present and a.sum():
            prev = self.last1[:n]
            if prev.sum():
                ev = _softmax(np.where(ok, ell, -np.inf))
                dst = self.b2.realize(prev, ev, n)
                if dst.sum():
                    if self.b2_mix is None: a = dst                  # reference behaviour: B2 replaces B1
                    else: a = (1 - self.b2_mix) * a / a.sum() + self.b2_mix * dst / dst.sum()   # Exp. 10: mixing
        return a

    def query(self, w, cond='soft', live=False):
        x = np.zeros(self.d); mask = np.zeros(self.d, bool)
        if cond != 'none': x[:self.m] = np.ravel(w); mask[:self.m] = True
        a = self._execute(x, mask, cond == 'hard', live)
        if not a.sum(): return None
        if cond == 'top1': return self.Y[int(a.argmax()), self.m:].copy()
        return (a @ self.Y[:self.n])[self.m:]

    def query_row(self, row, cond='soft'):
        """Exp. 11: any partial observation of the whole window (None = missing), frozen (no B2).
        Returns the completed window, as the reference's obs.query(...)['completed']."""
        x = np.array([0. if v is None else float(v) for v in row]); mask = np.array([v is not None for v in row])
        if cond == 'none': mask[:] = False
        a = self._execute(x, mask, cond == 'hard', False)
        if not a.sum(): return None
        if cond == 'top1': return self.Y[int(a.argmax())].copy()
        return a @ self.Y[:self.n]

    def commit(self, w, y, hard=False):
        x = np.r_[np.ravel(w), np.ravel(y)]; a = self._execute(x, np.ones(self.d, bool), hard, True)
        if not a.sum(): self.reset(); return
        self.last1[:self.n] = a; self.present = True

    def predict_windows(self, W, Y=None, cond='soft', live=False):
        self.reset(); out = []
        for i, w in enumerate(W):
            out.append(self.query(w, cond, live))
            if live: self.commit(w, Y[i], cond == 'hard')
        return out
