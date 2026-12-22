"""Experiment 11, amendment: the window size chosen on validation (EXP11_PLAN.md, amendment of 22 Dec 2026).

One parameter h (visible hours): A sees -h..-1, B sees -h/2..-1 and +1..+h/2 (same count as A), C sees
-h/2..-1 (same past as B). Window = offsets -h..+h/2, target index h. h in {2,4,6,8,12,24}; h = 4 is the
original design. Validation and test targets are FIXED for every h: hours with complete data t-24..t+12.
Methods as in exp11_two_sided.py (original LF3, frozen; 1-NN, k-NN, ridge). One fresh 1-thread process
per (N, h, method), limits 30 min / 4 GB enforced from outside.
Usage: python exp11b_window.py pilot | all        -> results/exp11b/*.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, pickle, hashlib, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import exp11_two_sided as E                      # same data periods, limits, rss(), env()
OUT = os.path.join(HERE, 'results', 'exp11b'); os.makedirs(OUT, exist_ok=True)
HS = [2, 4, 6, 8, 12, 24]; NS = E.SIZES + E.MORE; HMAX = max(HS)
WARMUP = E.WARMUP


def geom(h):
    W, T, g = h + 1 + h // 2, h, h // 2
    return W, T, {'A': list(range(0, h)), 'B': list(range(h - g, h)) + list(range(h + 1, h + 1 + g)), 'C': list(range(h - g, h))}


def load_series():
    import csv
    rows = list(csv.DictReader(open(os.path.join(HERE, 'data', 'household_hourly.csv'))))
    return [r['hour'] for r in rows], np.array([float(r['kw']) if r['kw'] else np.nan for r in rows])


def targets(hrs, kw, lo, hi):
    """Hours i with complete data i-24..i+12, all inside [lo, hi]: the same for every h."""
    out = []
    for i in range(HMAX, len(kw) - HMAX // 2):
        if hrs[i - HMAX] >= lo and hrs[i + HMAX // 2] <= hi and not np.isnan(kw[i - HMAX:i + HMAX // 2 + 1]).any(): out.append(i)
    return np.array(out)


def data(N, h):
    hrs, kw = load_series(); W, T, _ = geom(h)
    tr = [i for i in range(h, len(kw) - h // 2) if hrs[i + h // 2] <= E.TRAIN_END and not np.isnan(kw[i - h:i + h // 2 + 1]).any()][-N:]
    Z = np.array([kw[i - h:i + h // 2 + 1] for i in tr]); mu, sd = float(Z.mean()), float(Z.std())
    win = lambda idx: (np.array([kw[i - h:i + h // 2 + 1] for i in idx]) - mu) / sd
    iv = targets(hrs, kw, E.VAL_START, E.VAL_END); it = targets(hrs, kw, E.TEST_START, E.TEST_END)
    return dict(Z=(Z - mu) / sd, zidx=np.array(tr), Xval=win(iv), Xte=win(it), mu=mu, sd=sd, W=W, T=T, test_hours=[hrs[i] for i in it])


class LF3(E.LF3):
    def __init__(self, W, T):
        self.W, self.T = W, T
        sys.path.insert(0, os.path.join(HERE, '..', 'Syn2Pre_Core3_LF3'))
        import observations as obs; from synpre import BipolarOS; from types import SimpleNamespace
        self.obs, self.typ = obs, 'r'
        self.lab = SimpleNamespace(o=BipolarOS(), max_witnesses=0)
        self.cfg = dict(left=['r'] * (W - 1), right=['r'], order=W - 1, hard=False, temperature=.1, readout='mean')
        self.I = None

    def predict(self, x, mask, cond):
        row = [None] * self.W
        for p in mask: row[p] = float(x[p])
        cfg = dict(self.cfg, hard=False, readout='map' if cond == 'top1' else 'mean')
        q = self.obs.query(self.lab, 'rel', cfg, self.I, row, live=False, commit=False)
        return np.nan if q['completed'] is None else float(q['completed'][self.T])


def knn_pred(Z, T, x, mask, k):
    d = ((Z[:, mask] - x[mask]) ** 2).sum(1)
    nn = (d <= d.min()) if k == 1 else np.argpartition(d, min(k, len(d)) - 1)[:k]
    return float(Z[nn, T].mean())


def cell(N, h, method):
    t0 = time.perf_counter(); d = data(N, h); prep = time.perf_counter() - t0
    W, T, MK = geom(h); R = dict(N=N, h=h, method=method, prep_s=prep, n_val=len(d['Xval']), n_test=len(d['Xte']), mu=d['mu'], sd=d['sd'], res={})

    def evaluate(name, pred):
        for m, mask in MK.items():
            for x in d['Xval'][:WARMUP]: pred(x, mask)
            pv = np.array([pred(x, mask) for x in d['Xval']]); pt = np.empty(len(d['Xte'])); lat = np.empty(len(d['Xte']))
            for i, x in enumerate(d['Xte']):
                s = time.perf_counter(); pt[i] = pred(x, mask); lat[i] = time.perf_counter() - s
            y = lambda X: X[:, T]
            R['res'][f'{name}|{m}'] = dict(val=float(np.nanmean(np.abs(pv - y(d['Xval']))) * d['sd']), test=float(np.nanmean(np.abs(pt - y(d['Xte']))) * d['sd']),
                                           nan=int(np.isnan(pt).sum()), lat_med_ms=float(np.median(lat) * 1e3), lat_p95_ms=float(np.percentile(lat, 95) * 1e3),
                                           pred=(pt * d['sd'] + d['mu']).tolist())

    if method == 'lf3':
        s = time.perf_counter(); M = LF3(W, T); M.fit(d['Z'], d['zidx']); R['fit_s'] = time.perf_counter() - s
        R['model_bytes'] = M.size(); l0 = M.leaves()
        for c in ('soft', 'top1'): evaluate(f'lf3_{c}', lambda x, mask, c=c: M.predict(x, mask, c))
        l1 = M.leaves(); R['frozen_changed'] = sorted(k for k in set(l0) | set(l1) if l0.get(k) != l1.get(k))
        R['frozen_ok'] = set(R['frozen_changed']) <= {'os.core.audit.execute', 'os.core.ticks'}
    elif method == 'knn':
        Z = np.ascontiguousarray(d['Z']); R['fit_s'] = 0.; R['model_bytes'] = Z.nbytes
        for k in [k for k in E.K_GRID if k <= N]: evaluate(f'knn{k}', lambda x, mask, k=k: knn_pred(Z, T, x, mask, k))
    elif method == 'ridge':
        R['fit_s'] = {}
        for a in E.ALPHA_GRID:
            s = time.perf_counter(); w = {}
            for m, idx in MK.items():
                X = np.c_[d['Z'][:, idx], np.ones(len(d['Z']))]; Rg = a * np.eye(X.shape[1]); Rg[-1, -1] = 0
                w[m] = np.linalg.solve(X.T @ X + Rg, X.T @ d['Z'][:, T])
            R['fit_s'][str(a)] = time.perf_counter() - s
            evaluate(f'ridge{a}', lambda x, mask, w=w: float(x[mask] @ w[next(k for k, v in MK.items() if v == mask)][:-1] + w[next(k for k, v in MK.items() if v == mask)][-1]))
    elif method == 'rules':                       # h-independent, scored on the same fixed targets
        R['fit_s'] = 0.; R['model_bytes'] = 0
        evaluate('rule', lambda x, mask: float(x[T - 1]) if mask != MK['B'] else float((x[T - 1] + x[T + 1]) / 2))
    R['rss_peak_mb'] = E.rss() / 2 ** 20; R['wall_s'] = time.perf_counter() - t0
    return R


def launch(N, h, method):
    import psutil
    f = os.path.join(OUT, f'N{N}_h{h}_{method}.json')
    if os.path.exists(f): return json.load(open(f))
    p = subprocess.Popen([sys.executable, '-I', os.path.abspath(__file__), 'cell', str(N), str(h), method, f], cwd=HERE)
    ps = psutil.Process(p.pid); t0 = time.time(); peak = 0; hit = None
    while p.poll() is None:
        try: peak = max(peak, ps.memory_info().rss)
        except psutil.NoSuchProcess: break
        if time.time() - t0 > E.TIME_LIMIT: hit = 'time'
        if peak > E.MEM_LIMIT: hit = 'memory'
        if hit: p.kill(); p.wait(); break
        time.sleep(0.2)
    if hit or p.returncode:
        R = dict(N=N, h=h, method=method, limit=hit or f'exit {p.returncode}', wall_s=time.time() - t0)
        json.dump(R, open(f, 'w')); print('LIMIT', R, flush=True); return R
    R = json.load(open(f)); print(N, h, method, f"wall {R['wall_s']:.1f}s peak {R['rss_peak_mb']:.0f} MB", flush=True); return R


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'cell':
        N, h, method, f = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
        json.dump(cell(N, h, method), open(f, 'w')); sys.exit(0)
    json.dump(E.env(), open(os.path.join(OUT, 'env.json'), 'w'), indent=1)
    if what == 'pilot':
        launch(1000, 24, 'lf3')
    if what == 'all':
        for N in NS:
            launch(N, 4, 'rules')
            for h in HS:
                for m in ('knn', 'ridge', 'lf3'): launch(N, h, m)
