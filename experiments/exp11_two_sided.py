"""Experiment 11 - what does the second side add?  (planned before the runs; report, section 3.11)

One 7-position window, offsets -4..+2 around the target t (index 4). Three masks on the SAME target:
  A forecast        visible -4,-3,-2,-1   (indices 0,1,2,3)
  B fill a gap      visible -2,-1,+1,+2   (indices 2,3,5,6)
  C short forecast  visible -2,-1         (indices 2,3)
Part 1 'bits' : i.i.d. fair bits, each repeated twice; only the first of a pair is tested
                (expected: A = C = 50 %, B = 100 % for copy-next).  3 seeds.
Part 2 'elec' : UCI household hourly demand (data/household_hourly.csv), MAE in kW.
LF3 = the ORIGINAL Syn2Pre_Core3_LF3 code (observations.acquire / observations.query), frozen queries
(live=False, commit=False): ONE educated state answers all three masks; its pickled state is hashed
before and after answering. The fast engine (fastsyn) answers the same queries for the timing of an
implementation change, and its answers are compared with the original's.

Every (task, N, seed, method) cell runs in a FRESH process with 1 thread; the parent enforces the
declared limits (30 min wall time, 4 GB resident memory) and records any run that hits one.
Usage:  python exp11_two_sided.py pilot | bits | elec | all      -> results/exp11/*.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, pickle, hashlib, resource, platform, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'exp11'); os.makedirs(OUT, exist_ok=True)
W, T = 7, 4
MASKS = {'A': [0, 1, 2, 3], 'B': [2, 3, 5, 6], 'C': [2, 3]}
SIZES = [250, 500, 1000]; MORE = [2000, 4000, 8000]
TIME_LIMIT, MEM_LIMIT = 1800, 4 * 2 ** 30
WARMUP = 20
TRAIN_END, VAL_END, TEST_END = '2009-12-31 23:00', '2010-02-28 23:00', '2010-04-30 23:00'
VAL_START, TEST_START = '2010-01-01 00:00', '2010-03-01 00:00'
K_GRID = [1, 2, 3, 5, 10, 20, 50]; ALPHA_GRID = [1e-3, 1e-2, 0.1, 1., 10., 100.]


def rss():
    """Peak resident memory of THIS process (VmHWM; ru_maxrss would carry the parent's peak over exec)."""
    for line in open('/proc/self/status'):
        if line.startswith('VmHWM:'): return int(line.split()[1]) * 1024
    return 0


# ============================================================================ data
def bits_data(N, seed, n_test=2000, aligned=False):
    """aligned=False: N consecutive training windows (every offset, so both pair alignments).
    aligned=True : N training windows whose target index is the first of a pair, like the test."""
    rg = np.random.default_rng(1100 + seed)
    def stream(L): return np.repeat(rg.integers(0, 2, L // 2 + 2), 2)[:L]
    if aligned:
        tr = stream(2 * N + W + 2); st = [i for i in range(len(tr) - W + 1) if (i + T) % 2 == 0][:N]
    else:
        tr = stream(N + W - 1); st = list(range(N))
    Z = np.array([tr[i:i + W] for i in st]); zidx = np.array(st)
    te = stream(2 * n_test + 8)
    ts = [t for t in range(4, len(te) - 2, 2)][:n_test]               # even t = first of a pair
    X = np.array([te[t - 4:t + 3] for t in ts])
    assert all(x[T] == x[T + 1] for x in X) and len(X) == n_test
    return dict(Z=Z.astype(float), zidx=zidx, Xval=X[:200], Xte=X, mu=0., sd=1.)


def elec_windows():
    import csv
    rows = list(csv.DictReader(open(os.path.join(HERE, 'data', 'household_hourly.csv'))))
    hrs = [r['hour'] for r in rows]; kw = np.array([float(r['kw']) if r['kw'] else np.nan for r in rows])
    def period(lo, hi):
        out, idx = [], []
        for i in range(4, len(kw) - 2):
            a, b = hrs[i - 4], hrs[i + 2]
            if a >= lo and b <= hi:
                w = kw[i - 4:i + 3]
                if not np.isnan(w).any(): out.append(w); idx.append(i)
        return np.array(out), np.array(idx), [hrs[i] for i in idx]
    return period('0000', TRAIN_END), period(VAL_START, VAL_END), period(TEST_START, TEST_END)


def elec_data(N):
    (Ztr, itr, _), (Zv, _, _), (Zt, _, ht) = elec_windows()
    Z, zidx = Ztr[-N:], itr[-N:]                                     # last N windows, same end date
    mu, sd = float(Z.mean()), float(Z.std())                         # scaling from training windows only
    f = lambda a: (a - mu) / sd
    return dict(Z=f(Z), zidx=zidx, Xval=f(Zv), Xte=f(Zt), mu=mu, sd=sd, test_hours=ht)


# ============================================================================ methods
class LF3:
    """The original code. typ 's' (bits, tokens '0'/'1') or 'r' (standardized kW)."""
    def __init__(self, typ):
        sys.path.insert(0, os.path.join(HERE, '..', 'Syn2Pre_Core3_LF3'))
        import observations as obs; from synpre import BipolarOS; from types import SimpleNamespace
        self.obs, self.typ = obs, typ
        self.lab = SimpleNamespace(o=BipolarOS(), max_witnesses=0)
        self.cfg = dict(left=[typ] * (W - 1), right=[typ], order=W - 1, hard=(typ == 's'),
                        temperature=.1, readout='mean')
        self.I = None

    def tok(self, v): return str(int(v)) if self.typ == 's' else float(v)

    def fit(self, Z, zidx):
        prev = None
        for z, i in zip(Z, zidx):
            if self.I is not None and prev is not None and i != prev + 1:
                self.lab.o.core.reset_actuality(self.I)                 # gap in time: no B2 link across it
            self.obs.acquire(self.lab, 'rel', self.cfg, self.I, [self.tok(v) for v in z])
            self.I = self.lab.o.instructions['rel']; prev = i
        self.lab.o.core.reset_actuality(self.I)                         # frozen queries start clean

    def leaves(self):
        """sha256 of every leaf of the machine's whole state (BipolarOS), by attribute path."""
        out = {}
        def walk(o, path, depth):
            if depth < 7 and isinstance(o, dict): it = o.items()
            elif depth < 7 and hasattr(o, '__dict__'): it = vars(o).items()
            else: out[path] = hashlib.sha256(pickle.dumps(o)).hexdigest(); return
            for k, v in it: walk(v, f'{path}.{k}', depth + 1)
        walk(self.lab.o, 'os', 0); return out
    def size(self): return len(pickle.dumps(self.I))

    def predict(self, x, mask, cond):
        row = [None] * W
        if cond != 'none':
            for p in mask: row[p] = self.tok(x[p])
        cfg = dict(self.cfg, hard=(cond == 'hard'), readout='map' if cond == 'top1' else 'mean')
        q = self.obs.query(self.lab, 'rel', cfg, self.I, row, live=False, commit=False)
        if q['completed'] is None: return np.nan
        if self.typ == 'r': return float(q['completed'][T])
        if cond == 'top1': return float(q['completed'][T] == '1')
        w = q['symbol_weights'][str(T)]; s = sum(w.values())
        return w.get('1', 0.) / s


class Fast:
    """Our separate faster engine on the same windows (the 'implementation change')."""
    def __init__(self, typ):
        from fastsyn import FastSym, FastReal
        self.typ = typ
        self.m = FastSym(W - 1, ['0', '1']) if typ == 's' else FastReal(W - 1, 1)

    def fit(self, Z, zidx):
        prev = None
        for z, i in zip(Z, zidx):
            if prev is not None and i != prev + 1: self.m.reset()
            self.m.acquire([str(int(v)) for v in z] if self.typ == 's' else z); prev = i
        self.m.reset()

    def predict(self, x, mask, cond):
        row = [None] * W
        for p in mask: row[p] = str(int(x[p])) if self.typ == 's' else float(x[p])
        if self.typ == 'r':
            o = self.m.query_row(row, cond); return np.nan if o is None else float(o[T])
        o = self.m.query(row, cond, False)
        if o is None: return np.nan
        v = o[T]
        if cond == 'top1': return float(v[1] > 0)
        return v[1] / v.sum()


class KNN:
    def __init__(self, k): self.k = k
    def fit(self, Z, zidx): self.Z = np.ascontiguousarray(Z)
    def size(self): return self.Z.nbytes
    def predict(self, x, mask, cond=None):
        d = ((self.Z[:, mask] - x[mask]) ** 2).sum(1)
        if self.k == 1: nn = d <= d.min()                              # ties: average over all nearest
        else: nn = np.argpartition(d, min(self.k, len(d)) - 1)[:self.k]
        return float(self.Z[nn, T].mean())


class Ridge:
    def __init__(self, alpha): self.alpha = alpha
    def fit(self, Z, zidx):
        self.w = {}
        for m, idx in MASKS.items():
            X = np.c_[Z[:, idx], np.ones(len(Z))]; R = self.alpha * np.eye(X.shape[1]); R[-1, -1] = 0
            self.w[m] = np.linalg.solve(X.T @ X + R, X.T @ Z[:, T])
    def size(self): return sum(v.nbytes for v in self.w.values())
    def predict(self, x, mask, cond=None):
        m = next(k for k, v in MASKS.items() if v == mask)
        return float(x[mask] @ self.w[m][:-1] + self.w[m][-1])


def rule(x, mask, cond=None):
    """Last observed value (A, C) / linear interpolation (B); on bits, B = copy the next bit."""
    return float(x[3]) if mask != MASKS['B'] else (float(x[5]) if cond == 'copy' else float((x[3] + x[5]) / 2))


# ============================================================================ one cell (fresh process)
def timed_answers(pred, X, mask, cond, warm):
    for x in warm[:WARMUP]: pred(x, mask, cond)
    out = np.empty(len(X)); lat = np.empty(len(X))
    for i, x in enumerate(X):
        t0 = time.perf_counter(); out[i] = pred(x, mask, cond); lat[i] = time.perf_counter() - t0
    return out, lat


def score(task, pred, X, d):
    y = X[:, T]
    if task.startswith('bits'):                                         # accuracy, tie = half credit
        p = np.where(np.isnan(pred), .5, pred)
        return float(np.mean(np.where(p > .5, y == 1, np.where(p < .5, y == 0, .5))))
    return float(np.nanmean(np.abs(pred - y)) * d['sd'])               # MAE in kW


def cell(task, N, seed, method):
    t0 = time.perf_counter(); base = rss()
    d = bits_data(N, seed, aligned=(task == 'bits_al')) if task.startswith('bits') else elec_data(N)
    prep = time.perf_counter() - t0
    R = dict(task=task, N=N, seed=seed, method=method, prep_s=prep, rss_base_mb=base / 2 ** 20,
             n_test=len(d['Xte']), mu=d['mu'], sd=d['sd'], res={})
    typ = 's' if task.startswith('bits') else 'r'

    def evaluate(name, pred, conds, X_sel=None):
        for m, mask in MASKS.items():
            for c in conds:
                if c == 'copy' and m != 'B': continue
                pt, lat = timed_answers(pred, d['Xte'], mask, c, d['Xval'])
                r = dict(test=score(task, pt, d['Xte'], d), lat_med_ms=float(np.median(lat) * 1e3),
                         lat_p95_ms=float(np.percentile(lat, 95) * 1e3), nan=int(np.isnan(pt).sum()),
                         pred=(pt * d['sd'] + d['mu']).tolist() if task == 'elec' else pt.tolist())
                if task == 'elec':
                    pv = np.array([pred(x, mask, c) for x in d['Xval']]); r['val'] = score(task, pv, d['Xval'], d)
                R['res'][f'{name}|{m}|{c}'] = r

    if method == 'lf3':
        conds = ['soft', 'hard', 'top1', 'none'] if typ == 's' else ['soft', 'top1', 'none']
        t1 = time.perf_counter(); M = LF3(typ); M.fit(d['Z'], d['zidx']); R['fit_s'] = time.perf_counter() - t1
        R['model_bytes'] = M.size(); R['witnesses'] = len(M.I.symbols)
        l0 = M.leaves(); t0c = M.lab.o.core.ticks; evaluate('lf3', M.predict, conds); l1 = M.leaves()
        changed = sorted(k for k in set(l0) | set(l1) if l0.get(k) != l1.get(k))
        R['frozen_leaves'] = len(l0); R['frozen_changed'] = changed
        R['frozen_acquired_hash'] = hashlib.sha256(pickle.dumps(M.lab.o.instructions)).hexdigest()
        R['queries_answered'] = M.lab.o.core.ticks - t0c
        # frozen = every acquired quantity identical; only the two work counters may advance
        R['frozen_ok'] = set(changed) <= {'os.core.audit.execute', 'os.core.ticks'}
        R['rss_after_lf3_mb'] = rss() / 2 ** 20
        # implementation change: the fast engine on identical queries
        t1 = time.perf_counter(); F = Fast(typ); F.fit(d['Z'], d['zidx']); R['fast_fit_s'] = time.perf_counter() - t1
        evaluate('fast', F.predict, conds)
        R['fast_maxdiff'] = max(float(np.nanmax(np.abs(np.array(R['res'][k]['pred']) -
                                np.array(R['res'][k.replace('fast', 'lf3', 1)]['pred'])) + 0))
                                for k in R['res'] if k.startswith('fast'))
        R['fast_nan_match'] = all(np.array_equal(np.isnan(R['res'][k]['pred']),
                                  np.isnan(R['res'][k.replace('fast', 'lf3', 1)]['pred'])) for k in R['res'] if k.startswith('fast'))
    elif method == 'knn':
        ks = [1] if task.startswith('bits') else [k for k in K_GRID if k <= N]
        t1 = time.perf_counter(); M = KNN(1); M.fit(d['Z'], d['zidx']); R['fit_s'] = time.perf_counter() - t1
        R['model_bytes'] = M.size()
        for k in ks:
            M.k = k; evaluate(f'knn{k}', M.predict, [None])
    elif method == 'ridge':
        R['fit_s'] = {}; R['model_bytes'] = {}
        for a in ALPHA_GRID:
            t1 = time.perf_counter(); M = Ridge(a); M.fit(d['Z'], d['zidx']); R['fit_s'][str(a)] = time.perf_counter() - t1
            R['model_bytes'][str(a)] = M.size(); evaluate(f'ridge{a}', M.predict, [None])
    elif method == 'rules':
        R['fit_s'] = 0.; R['model_bytes'] = 0
        evaluate('rule', rule, ['copy'] if task.startswith('bits') else [None])
    R['rss_peak_mb'] = rss() / 2 ** 20; R['wall_s'] = time.perf_counter() - t0
    return R


# ============================================================================ driver (limits enforced from outside)
def env():
    import numpy, sklearn, psutil
    cpu = next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    chk = subprocess.run(['sha256sum', '-c', '--quiet', 'CORE3_LF3_SHA256SUMS'], cwd=os.path.join(HERE, '..', 'Syn2Pre_Core3_LF3'),
                         capture_output=True).returncode == 0
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), syn2pre_checksums_ok=chk, psutil=psutil.__version__,
                ram_gb=round(psutil.virtual_memory().total / 2 ** 30, 1), python=platform.python_version(),
                numpy=numpy.__version__, os=platform.platform(), threads=1,
                time_limit_s=TIME_LIMIT, mem_limit_gb=MEM_LIMIT / 2 ** 30)


def launch(task, N, seed, method):
    import psutil
    f = os.path.join(OUT, f'{task}_N{N}_s{seed}_{method}.json')
    if os.path.exists(f): return json.load(open(f))
    p = subprocess.Popen([sys.executable, '-I', os.path.abspath(__file__), 'cell', task, str(N), str(seed), method, f],
                         cwd=HERE); ps = psutil.Process(p.pid); t0 = time.time(); peak = 0; hit = None
    while p.poll() is None:
        try: peak = max(peak, ps.memory_info().rss)
        except psutil.NoSuchProcess: break
        if time.time() - t0 > TIME_LIMIT: hit = 'time'
        if peak > MEM_LIMIT: hit = 'memory'
        if hit: p.kill(); p.wait(); break
        time.sleep(0.2)
    if hit or p.returncode:
        R = dict(task=task, N=N, seed=seed, method=method, limit=hit or f'exit {p.returncode}',
                 wall_s=time.time() - t0, rss_monitor_mb=peak / 2 ** 20)
        json.dump(R, open(f, 'w')); print('LIMIT', R, flush=True); return R
    R = json.load(open(f)); R['rss_monitor_mb'] = peak / 2 ** 20; json.dump(R, open(f, 'w'))
    print(task, N, seed, method, f"fit {R.get('fit_s') if not isinstance(R.get('fit_s'), dict) else '-'}",
          f"wall {R['wall_s']:.1f}s peak {R['rss_peak_mb']:.0f} MB", flush=True)
    return R


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'cell':
        task, N, seed, method, f = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
        sys.path.insert(0, HERE)
        json.dump(cell(task, N, seed, method), open(f, 'w')); sys.exit(0)
    json.dump(env(), open(os.path.join(OUT, 'env.json'), 'w'), indent=1)
    if what == 'pilot':
        launch('elec', 250, 0, 'lf3')
    if what in ('bits', 'all'):
        for task in ('bits', 'bits_al'):
            for N in SIZES:
                for s in range(3):
                    for m in ('lf3', 'knn', 'rules'): launch(task, N, s, m)
    if what in ('elec', 'all'):
        for N in SIZES + MORE:
            for m in ('rules', 'knn', 'ridge', 'lf3'): launch('elec', N, 0, m)
