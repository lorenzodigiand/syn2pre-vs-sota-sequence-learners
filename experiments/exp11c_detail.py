"""Experiment 11, last feedback item: change ONE implementation detail of the original LF3 and repeat the
timing on identical queries, checking that the answers stayed the same before calling it a speed-up.

Profiling the frozen query path (synpre/coupled.py, execute) shows that one expression dominates: the
per-witness diagnostic record `actuality['b1']` is built by a Python loop over every witness,
    {str(j):float(a[j]) for j in ids}
The change replaces only that expression with the same dictionary built by vectorised conversions,
    dict(zip(map(str,ids.tolist()),a[ids].tolist()))
It is applied IN MEMORY, in this process only (as Experiment 5 did): the original source of execute is
read, that one expression is replaced (it must occur exactly once), and the function is re-created in
the module's own namespace. No file of Syn2Pre_Core3_LF3/ is changed.

Protocol per N (electricity, h = 4, the design of Exp. 11), in one fresh 1-thread process: educate the
original LF3 once; answer all test queries (masks A, B, C; soft and top-1) with the original function,
then with the changed one, then with the original again (A-B-A, to expose drift). For every query the
WHOLE returned record (completion, weights, every diagnostic field) must be identical, and the frozen
state must be unchanged. Output: results/exp11c/N<N>.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import sys, json, time, inspect, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import exp11_two_sided as E
OUT = os.path.join(HERE, 'results', 'exp11c'); os.makedirs(OUT, exist_ok=True)
OLD = '{str(j):float(a[j]) for j in ids}'
NEW = 'dict(zip(map(str,ids.tolist()),a[ids].tolist()))'


def changed_execute(coupled):
    src = inspect.getsource(coupled.execute)
    assert src.count(OLD) == 1, 'the expression to change must occur exactly once'
    ns = {}; exec(compile(src.replace(OLD, NEW), coupled.__file__ + ' [Exp. 11 change]', 'exec'), coupled.__dict__, ns)
    return ns['execute']


def run(N):
    d = E.elec_data(N); M = E.LF3('r'); M.fit(d['Z'], d['zidx'])
    from synpre import coupled
    original = coupled.execute; changed = changed_execute(coupled)
    obs = M.obs; l0 = M.leaves()
    def answers(fn):
        coupled.execute = fn; out, lat = [], []
        for c in ('soft', 'top1'):
            cfg = dict(M.cfg, hard=False, readout='map' if c == 'top1' else 'mean')
            for mk, mask in E.MASKS.items():
                rows = []
                for x in d['Xte']:
                    row = [None] * E.W
                    for p in mask: row[p] = float(x[p])
                    rows.append(row)
                for r in rows[:E.WARMUP]: obs.query(M.lab, 'rel', cfg, M.I, r, live=False, commit=False)
                for r in rows:
                    t = time.perf_counter(); q = obs.query(M.lab, 'rel', cfg, M.I, r, live=False, commit=False); lat.append(time.perf_counter() - t)
                    out.append(json.dumps(q, sort_keys=True, default=float))
        coupled.execute = original
        return out, np.array(lat)
    o1, t1 = answers(original); c, tc = answers(changed); o2, t2 = answers(original)
    l1 = M.leaves(); changed_leaves = sorted(k for k in set(l0) | set(l1) if l0.get(k) != l1.get(k))
    ms = lambda t: dict(median=float(np.median(t) * 1e3), p95=float(np.percentile(t, 95) * 1e3))
    return dict(N=N, queries=len(o1), identical_records=sum(a == b for a, b in zip(o1, c)), identical_original_rerun=sum(a == b for a, b in zip(o1, o2)),
                original_ms=ms(t1), changed_ms=ms(tc), original_rerun_ms=ms(t2), frozen_ok=set(changed_leaves) <= {'os.core.audit.execute', 'os.core.ticks'},
                change=dict(old=OLD, new=NEW), syn2pre_files_changed=False)


if __name__ == '__main__':
    if sys.argv[1] == 'cell':
        N = int(sys.argv[2]); json.dump(run(N), open(os.path.join(OUT, f'N{N}.json'), 'w'), indent=1); sys.exit(0)
    for N in E.SIZES + E.MORE:
        if os.path.exists(os.path.join(OUT, f'N{N}.json')): continue
        subprocess.run([sys.executable, '-I', os.path.abspath(__file__), 'cell', str(N)], cwd=HERE, check=True, timeout=E.TIME_LIMIT)
        R = json.load(open(os.path.join(OUT, f'N{N}.json')))
        print(N, R['identical_records'], '/', R['queries'], 'identical;', f"{R['original_ms']['median']:.3f} -> {R['changed_ms']['median']:.3f} ms (rerun {R['original_rerun_ms']['median']:.3f})", flush=True)
    chk = subprocess.run(['sha256sum', '-c', '--quiet', 'CORE3_LF3_SHA256SUMS'], cwd=os.path.join(HERE, '..', 'Syn2Pre_Core3_LF3')).returncode == 0
    print('Syn2Pre checksums ok:', chk)
