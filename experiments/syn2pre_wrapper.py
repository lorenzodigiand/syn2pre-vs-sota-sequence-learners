"""Thin, faithful wrapper around the Syn2Pre Core 3 LF3 reference implementation.

It drives the machine exactly as its own console does (observations.py):
  * education  = obs.acquire(...) on every complete window (":learn"),
  * evaluation = ":freeze" + bare "?" queries (live temporal actuality, commit=False),
                 followed by the committed observation of the true window,
                 exactly like observations.observe() in freeze policy.
No Syn2Pre file is modified; the package is imported from its folder.
"""
import sys, math
from pathlib import Path
from types import SimpleNamespace
import numpy as np

SYN = Path(__file__).resolve().parent.parent / 'Syn2Pre_Core3_LF3'
sys.path.insert(0, str(SYN))
import observations as obs          # noqa: E402
from synpre import BipolarOS        # noqa: E402

NAME = 'rel'


class Syn2PreSequence:
    """Next-token completion of a fixed-order window (":sequence NAME ORDER s|r").

    typ='s' : symbolic tokens (one-hot coordinates), typ='r' : real scalars.
    For vector streams pass dim>1: the window is order*dim reals -> dim reals.
    """

    def __init__(self, order, typ='s', dim=1, hard=None):
        self.order, self.typ, self.dim = order, typ, dim
        self.hard = (typ == 's') if hard is None else hard
        self.lab = SimpleNamespace(o=BipolarOS(), max_witnesses=0)
        self.cfg = dict(left=[typ] * (order * dim), right=[typ] * dim, order=order,
                        hard=self.hard, temperature=.1, readout='mean')
        self.I = None

    # ---------------------------------------------------------------- learning
    def _row(self, window, nxt):
        if self.dim == 1:
            return [self._tok(v) for v in window] + [self._tok(nxt)]
        tail = [None] * self.dim if nxt is None else [float(v) for v in nxt]
        return [float(v) for w in window for v in w] + tail

    def _tok(self, v):
        if v is None: return None
        return str(v) if self.typ == 's' else float(v)

    def reset(self):
        """":context" - forget live actuality, keep acquired relations."""
        if self.I is not None:
            self.lab.o.core.reset_actuality(self.I)

    def learn(self, seq):
        """Acquire every window of one episode in time order (B2 links consecutive)."""
        self.reset()
        k = self.order
        for t in range(k, len(seq)):
            obs.acquire(self.lab, NAME, self.cfg, self.I, self._row(seq[t - k:t], seq[t]))
            self.I = self.lab.o.instructions[NAME]
        return self

    # --------------------------------------------------------------- inference
    @property
    def vocab(self):
        return self.I.provenance['vocabulary'][-1] if self.I is not None else []

    def _query(self, window, live, hard):
        cfg = dict(self.cfg, hard=hard)
        row = self._row(window, None)[:-self.dim] + [None] * self.dim
        return obs.query(self.lab, NAME, cfg, self.I, row, live=live, commit=False)

    def _commit(self, window, nxt, hard):
        """Observe the actual full window as a live event (freeze policy)."""
        I = self.I; core = self.lab.o.core
        try:
            e = obs.encode(self._row(window, nxt), self.cfg['left'] + self.cfg['right'],
                           I.provenance['vocabulary'])
        except KeyError:
            core.reset_actuality(I); return
        m = I.minus.shape[1]
        o = core.observe(I, e[:m], e[m:], kind='sequence', hard=hard, temperature=.1)
        if o['result']['status'] == 'contradiction':
            core.reset_actuality(I)
        else:
            core.maintain_actuality(o)

    def predict_stream(self, seq, live=True, hard=None):
        """Causal evaluation over one test episode.

        Returns, for t>=order, symbolic: list of dicts {symbol: prob} or None
        (contradiction / unseen symbol = no completion); real: arrays or None.
        """
        hard = self.hard if hard is None else hard
        self.reset(); k = self.order; out = []
        for t in range(k, len(seq)):
            q = self._query(seq[t - k:t], live, hard)
            if q['completed'] is None:
                out.append(None)
            elif self.typ == 's':
                out.append(q['symbol_weights'][str(k)])
            else:
                out.append(np.array(q['missing_values'], float))
            if live:
                self._commit(seq[t - k:t], seq[t], hard)
        return out

    def stats(self):
        s = self.I.dyad_state
        return dict(B1=len(self.I.symbols), B2=len(s['population']),
                    contrast_nonzero=int(np.count_nonzero(s['contrast1'])))


def symbolic_scores(preds, targets, V):
    """Accuracy, log-loss (nats/token) and coverage. No completion -> uniform over V."""
    acc = ll = cov = 0
    for p, y in zip(preds, targets):
        y = str(y)
        if p is None:
            ll += math.log(V); acc += 1.0 / V; continue
        cov += 1
        tot = sum(p.values())
        # Light floor so that a zero probability yields finite loss (eps=1e-4 mixed with uniform).
        pr = (1 - 1e-4) * p.get(y, 0.) / tot + 1e-4 / V
        ll += -math.log(pr)
        best = max(p.values()); top = [s for s, w in p.items() if w == best]
        acc += (y in top) / len(top)
    n = len(targets)
    return dict(acc=acc / n, nll=ll / n, bpc=ll / n / math.log(2), coverage=cov / n)


class Syn2PreWindows(Syn2PreSequence):
    """Real-valued relation  window (d_in reals) -> target (d_out reals), with
    sequence semantics: consecutive windows of one episode are linked in B2, so the
    live (temporal) path is available exactly as for ":sequence ... r"."""

    def __init__(self, d_in, d_out, hard=False):
        self.order, self.typ, self.dim = 1, 'r', d_out
        self.hard = hard
        self.lab = SimpleNamespace(o=BipolarOS(), max_witnesses=0)
        self.cfg = dict(left=['r'] * d_in, right=['r'] * d_out, order=1,
                        hard=hard, temperature=.1, readout='mean')
        self.I = None

    def _row(self, window, nxt):
        tail = [None] * self.dim if nxt is None else [float(v) for v in np.ravel(nxt)]
        return [float(v) for v in np.ravel(window)] + tail

    def learn_windows(self, W, Y):
        self.reset()
        for w, y in zip(W, Y):
            obs.acquire(self.lab, NAME, self.cfg, self.I, self._row(w, y))
            self.I = self.lab.o.instructions[NAME]
        return self

    def predict_windows(self, W, Y=None, live=False):
        """One prediction per window. live=True needs the true targets Y, which are
        observed (committed) after each prediction, as in the console's freeze policy."""
        self.reset(); out = []
        for i, w in enumerate(W):
            q = self._query([w], live, self.hard)
            out.append(None if q['completed'] is None else np.array(q['missing_values'], float))
            if live:
                self._commit([w], Y[i], self.hard)
        return out

    def _query(self, window, live, hard):
        cfg = dict(self.cfg, hard=hard)
        row = self._row(window[0], None)
        return obs.query(self.lab, NAME, cfg, self.I, row, live=live, commit=False)

    def _commit(self, window, nxt, hard):
        I = self.I; core = self.lab.o.core
        e = self._row(window[0], nxt); m = I.minus.shape[1]
        o = core.observe(I, e[:m], e[m:], kind='sequence', hard=hard, temperature=.1)
        if o['result']['status'] == 'contradiction': core.reset_actuality(I)
        else: core.maintain_actuality(o)
