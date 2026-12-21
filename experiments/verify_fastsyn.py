"""Equivalence of fastsyn (optimized engine) with the original Syn2Pre code, for every
attention condition (soft / hard / top1 / none) with B2 off (independent) and on (live).

The original is driven through syn2pre_wrapper and observations.query, i.e. exactly as the
console answers (verify_wrapper.py showed 0.0 difference between the two). For each case we
report: positions compared, whether both sides answer the same positions, the maximum
absolute difference of the predicted distributions (symbols) or values (reals), and the
agreement of the top-1 prediction. Also times training and querying for both engines.
Output: results/verify_fastsyn.json
"""
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from syn2pre_wrapper import Syn2PreSequence, Syn2PreWindows, NAME
import observations as obs
from fastsyn import FastSym, FastReal
CONDS = ['soft', 'hard', 'top1', 'none']


# ---------------------------------------------------------------- original, per condition
def ref_query(m, row, cond, live):
    cfg = dict(m.cfg, hard=cond == 'hard', readout='map' if cond == 'top1' else 'mean')
    if cond == 'none': row = [None] * len(row)
    return obs.query(m.lab, NAME, cfg, m.I, row, live=live, commit=False)


def ref_sym_stream(m, seq, cond, live, alpha):
    m.reset(); k = m.order; out = np.full((len(seq) - k, len(alpha)), np.nan); ix = {s: i for i, s in enumerate(alpha)}
    for t in range(k, len(seq)):
        q = ref_query(m, [str(s) for s in seq[t - k:t]] + [None], cond, live)
        if q['completed'] is not None:
            v = np.zeros(len(alpha))
            if cond == 'top1': v[ix[q['completed'][k]]] = 1.0
            else:
                for s, w in q['symbol_weights'][str(k)].items(): v[ix[s]] = w
            out[t - k] = v / v.sum()
        if live: m._commit(seq[t - k:t], seq[t], cond == 'hard')
    return out


def ref_real_windows(m, W, Y, cond, live):
    m.reset(); out = []
    for i, w in enumerate(W):
        row = m._row(w, None)
        q = ref_query(m, row, cond, live)
        out.append(None if q['completed'] is None else np.array(q['completed'][len(row) - m.dim:], float))
        if live: m._commit([w], Y[i], cond == 'hard')
    return out


def compare_sym(A, B):
    na, nb = np.isnan(A).any(1), np.isnan(B).any(1); both = ~na & ~nb
    d = float(np.abs(A[both] - B[both]).max()) if both.any() else 0.0
    top = float(np.mean(A[both].argmax(1) == B[both].argmax(1))) if both.any() else 1.0
    return dict(positions=len(A), same_coverage=bool((na == nb).all()), max_abs_diff=d, top1_agreement=top)


# ---------------------------------------------------------------- cases
def sym_case(name, train, test, k, alpha, R):
    t0 = time.perf_counter(); m = Syn2PreSequence(k, 's').learn([str(s) for s in train]); t_ref = time.perf_counter() - t0
    t0 = time.perf_counter(); f = FastSym(k, alpha).learn([str(s) for s in train]); t_fast = time.perf_counter() - t0
    R[name] = dict(train_s=dict(original=t_ref, fast=t_fast), witnesses=len(m.I.symbols), conds={})
    assert f.n == len(m.I.symbols)
    for cond in CONDS:
        for live in (False, True):
            t0 = time.perf_counter(); A = ref_sym_stream(m, test, cond, live, alpha); tr = time.perf_counter() - t0
            t0 = time.perf_counter(); B = f.predict_stream([str(s) for s in test], cond, live); tf = time.perf_counter() - t0
            R[name]['conds'][f"{cond}_{'live' if live else 'indep'}"] = dict(compare_sym(A, B), query_ms=dict(original=1e3 * tr / len(A), fast=1e3 * tf / len(A)))
    print(name, json.dumps({k: (v['same_coverage'], f"{v['max_abs_diff']:.1e}", v['top1_agreement']) for k, v in R[name]['conds'].items()}), flush=True)


def real_case(name, W, Y, Wt, Yt, R):
    d_in, d_out = W.shape[1], Y.shape[1]
    t0 = time.perf_counter(); m = Syn2PreWindows(d_in, d_out).learn_windows(W, Y); t_ref = time.perf_counter() - t0
    t0 = time.perf_counter(); f = FastReal(d_in, d_out).learn_windows(W, Y); t_fast = time.perf_counter() - t0
    R[name] = dict(train_s=dict(original=t_ref, fast=t_fast), witnesses=len(m.I.symbols), conds={})
    for cond in CONDS:
        if cond == 'hard': continue                      # exact real matches never occur on unseen data
        for live in (False, True):
            t0 = time.perf_counter(); A = ref_real_windows(m, Wt, Yt, cond, live); tr = time.perf_counter() - t0
            t0 = time.perf_counter(); B = f.predict_windows(Wt, Yt, cond, live); tf = time.perf_counter() - t0
            d = max(float(np.abs(a - b).max()) for a, b in zip(A, B))
            R[name]['conds'][f"{cond}_{'live' if live else 'indep'}"] = dict(positions=len(A), max_abs_diff=d,
                                                                             query_ms=dict(original=1e3 * tr / len(A), fast=1e3 * tf / len(A)))
    print(name, json.dumps({k: f"{v['max_abs_diff']:.1e}" for k, v in R[name]['conds'].items()}), flush=True)


def infill_case(name, train, X, J, width, R):
    alpha = sorted({str(s) for s in train} | {str(s) for s in np.ravel(X)})
    m = Syn2PreSequence(width - 1, 's').learn([str(s) for s in train]); f = FastSym(width - 1, alpha).learn([str(s) for s in train])
    res = {}
    for cond in ('soft', 'hard', 'top1'):
        A = np.full((len(X), len(alpha)), np.nan); B = A.copy()
        for r, (x, j) in enumerate(zip(X, J)):
            s0 = int(np.clip(j - width // 2, 0, 8 - width)); x = x[s0:s0 + width]; j = j - s0
            row = [str(t) for t in x]; row[j] = None
            q = ref_query(m, row, cond, False)
            if q['completed'] is not None:
                v = np.zeros(len(alpha))
                if cond == 'top1': v[alpha.index(q['completed'][j])] = 1
                else:
                    for s, w in q['symbol_weights'][str(j)].items(): v[alpha.index(s)] = w
                A[r] = v / v.sum()
            o = f.query(row, cond, False)
            if o is not None: B[r] = o[j] / o[j].sum()
        res[cond] = compare_sym(A, B)
    R[name] = dict(conds=res)
    print(name, json.dumps({k: (v['same_coverage'], f"{v['max_abs_diff']:.1e}", v['top1_agreement']) for k, v in res.items()}), flush=True)


def main():
    R = {}
    from exp1_finite_state import make_data
    from exp2_chaos import mackey_glass, mg_windows, lorenz
    from text_data import splits
    tr, va, te, b, V = make_data('parity', 0)
    sym_case('parity_N1000_k6', tr[:1000], te[:400], 6, ['0', '1'], R)
    sym_case('parity_N300_k7', tr[:300], te[:400], 7, ['0', '1'], R)
    tr, va, te, b, V = make_data('pfa', 1)
    sym_case('pfa_N1000_k3', tr[:1000], te[:400], 3, [str(i) for i in range(4)], R)
    ttr, tva, tte, voc = splits()
    sym_case('text_N2000_k3', list(ttr[:2000]), list(tte[:300]), 3, voc, R)
    x = mackey_glass(6024); t = np.arange(18, 518); q = np.arange(4800, 5000)
    real_case('mackey_glass_N500', mg_windows(x, t), x[t + 6][:, None], mg_windows(x, q), x[q + 6][:, None], R)
    X = lorenz(1500); W = np.c_[X[:-2], X[1:-1]]
    real_case('lorenz_N300_k2', W[:300], X[2:302], W[1000:1150], X[1002:1152], R)
    from exp6_infill import windows
    from exp1_finite_state import PFA
    pfa = PFA(0); rg = np.random.default_rng(500); trn = pfa.sample(1000, rg); Xt, Jt = windows(np.array(pfa.sample(1000, rg)), 300, rg)
    infill_case('infill_N1000_w5', trn, Xt, Jt, 5, R); infill_case('infill_N1000_w8', trn, Xt, Jt, 8, R)
    json.dump(R, open(os.path.join(HERE, 'results', 'verify_fastsyn.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
