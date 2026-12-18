"""Equivalence check: syn2pre_wrapper.py vs the machine's REAL console controller.

The console is driven exactly as a user would type into Human Control
(Controller(Syn2Lab(state)).control(line), the object behind the web console and the
authors' script batches). For each test position we compare the console's answer with
the wrapper's answer:
  A) symbolic :sequence (parity source, order 6): hard/graded x live/independent.
     live        = feed tokens one by one after :freeze, ask a bare `?` before each token;
     independent = pose the explicit window "x1 ... xk ?" (the console's bilateral probe).
  B) real-valued :sequence (Mackey-Glass, order 4): graded, live and independent.
  C) Syn2PreWindows (used for delay-embedded / 3-D relations, which the console has no syntax
     for) against Syn2PreSequence on the same scalar windows.
Prints the maximum absolute difference per case; output: results/verify_wrapper.json
"""
import sys, os, json, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from syn2pre_wrapper import Syn2PreSequence, Syn2PreWindows, SYN          # puts the Syn2Pre folder on sys.path
os.chdir(SYN)                                                            # the console resolves paths from its own root
from syn2lab import Syn2Lab
from unified_lab import Controller

SCRATCH = tempfile.mkdtemp(prefix='console_')


def console(lines):
    c = Controller(Syn2Lab(os.path.join(SCRATCH, f'state_{np.random.randint(1e9)}.json'))); out = []
    try:
        for l in lines: out.append(c.control(l).get('result'))
    finally: c.stop()
    return out


def fmt(v): return repr(float(v)) if isinstance(v, float) else str(v)


def session(train, test, k, typ, hard, live):
    """Console session; returns one answer per position t >= k of `test`."""
    lines = [':new', f':sequence rel {k} {typ}', f':inference hard={str(hard).lower()}', ':learn', ' '.join(fmt(v) for v in train), ':freeze', ':context']
    marks = []
    if live:
        for t, v in enumerate(test):
            if t >= k: lines.append('?'); marks.append(len(lines) - 1)
            lines.append(fmt(v))
    else:
        for t in range(k, len(test)):
            lines.append(' '.join(fmt(v) for v in test[t - k:t]) + ' ?'); marks.append(len(lines) - 1)
    res = console(lines); return [res[i] for i in marks]


def compare_symbolic(ans, preds, k):
    d = 0.0
    for a, p in zip(ans, preds):
        if a.get('completed') is None or p is None:
            assert a.get('completed') is None and p is None, 'one side answered, the other did not'; continue
        w = a['symbol_weights'][str(k)]
        d = max(d, max(abs(w.get(s, 0.) - p.get(s, 0.)) for s in set(w) | set(p)))
    return d


def main():
    R = {}
    from exp1_finite_state import gen_parity
    rg = np.random.default_rng(0); train = [int(x) for x in gen_parity(300, rg)]; test = [int(x) for x in gen_parity(150, rg)]
    k = 6
    for hard in (True, False):
        m = Syn2PreSequence(k, 's', hard=hard).learn(train)
        for live in (True, False):
            ans = session(train, test, k, 's', hard, live); preds = m.predict_stream(test, live=live, hard=hard)
            assert len(ans) == len(preds)
            R[f"symbolic_{'hard' if hard else 'graded'}_{'live' if live else 'indep'}"] = dict(positions=len(ans), max_abs_diff=compare_symbolic(ans, preds, k))
            print(list(R.items())[-1], flush=True)
    from exp2_chaos import mackey_glass
    x = mackey_glass(2000)[::6]                       # one lag-6 phase of the classic benchmark series
    train, test = [float(v) for v in x[:200]], [float(v) for v in x[200:300]]; k = 4
    m = Syn2PreSequence(k, 'r', hard=False).learn(train)
    for live in (True, False):
        ans = session(train, test, k, 'r', False, live); preds = m.predict_stream(test, live=live, hard=False)
        d = max(abs(a['missing_values'][0] - p[0]) for a, p in zip(ans, preds))
        R[f"real_graded_{'live' if live else 'indep'}"] = dict(positions=len(ans), max_abs_diff=float(d)); print(list(R.items())[-1], flush=True)
    W = np.array([train[t - k:t] for t in range(k, len(train))]); Y = np.array(train[k:])[:, None]
    mw = Syn2PreWindows(k, 1).learn_windows(W, Y)
    Wt = np.array([test[t - k:t] for t in range(k, len(test))]); Yt = np.array(test[k:])[:, None]
    for live in (True, False):
        pw = mw.predict_windows(Wt, Yt, live=live); ps = m.predict_stream(test, live=live, hard=False)
        R[f"windows_vs_sequence_{'live' if live else 'indep'}"] = dict(positions=len(pw), max_abs_diff=float(max(abs(a[0] - b[0]) for a, b in zip(pw, ps))))
        print(list(R.items())[-1], flush=True)
    json.dump(R, open(os.path.join(HERE, 'results', 'verify_wrapper.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
