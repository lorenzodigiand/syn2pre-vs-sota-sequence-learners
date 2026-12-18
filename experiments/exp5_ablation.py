"""Experiment 5 - ablation of Syn2Pre's two adaptive mechanisms.

Conditions (each in its own process; the distribution files are NOT modified, the
functions are replaced in memory only):
  full      : the machine as distributed
  psi_off   : plasticity.psi returns the contrast unchanged -> B1 per-coordinate contrasts
              and B2 contrast coefficients never learn (stay 0)
  b2_off    : coupled.reflect2 returns an empty B2 actuality and coupled.acquire2 is a no-op
              -> no transition table is learned or used (live == independent)
  both_off  : both
Tasks (3 seeds, same data generators and splits as Exp. 1 and 2):
  parity N in {100, 300, 1000}: 4 inference variants at fixed orders (7 independent, 6 live);
  Mackey-Glass clean N=1000 and Lorenz-63 N=1000 (order 1): graded one-step NRMSE.
Output: results/exp5_ablation.json
"""
import sys, os, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results')


def patch(cond):
    import synpre.plasticity as pl, synpre.coupled as cp
    if cond in ('psi_off', 'both_off'):
        pl.psi = lambda contrast, distinction, discrepancy, mass: contrast
    if cond in ('b2_off', 'both_off'):
        cp.reflect2 = lambda s, source, evidence, n: ({}, np.zeros(n))
        cp.acquire2 = lambda s, source, destination: None


def job(args):
    cond, task, seed = args
    import syn2pre_wrapper as W            # imports synpre
    patch(cond)
    from calib import dense, tune, scores
    R = {}
    if task.startswith('parity'):
        from exp1_finite_state import make_data
        N = int(task.split('_')[1]); train, val, test, bayes, V = make_data('parity', seed); tr = train[:N]; S0 = 9
        vocab = ['0', '1']; yv = np.array(val[S0:]); yt = np.array(test[S0:])
        for hard, live, k in ((True, True, 6), (True, False, 7), (False, True, 6), (False, False, 7)):
            m = W.Syn2PreSequence(k, 's').learn(tr)
            Pv = dense(m.predict_stream(val, live=live, hard=hard), vocab)[S0 - k:]
            Pt = dense(m.predict_stream(test, live=live, hard=hard), vocab)[S0 - k:]
            lam = tune(Pv, yv); sc = scores(Pt, yt, lam)
            st = m.I.dyad_state
            R[f"{'hard' if hard else 'graded'}_{'live' if live else 'indep'}"] = dict(acc=sc['acc'], nll=sc['nll'], B2=len(st['population']),
                                                                                      contrast_nonzero=int(np.count_nonzero(st['contrast1'])))
    elif task == 'mg':
        from exp2_chaos import mackey_glass, mg_windows, nrmse
        x = mackey_glass(6000 + 24, seed=seed); t_tr = np.arange(18, 1018); t_te = np.arange(4800, 5800)
        m = W.Syn2PreWindows(4, 1).learn_windows(mg_windows(x, t_tr), x[t_tr + 6][:, None])
        for live in (False, True):
            P = m.predict_windows(mg_windows(x, t_te), x[t_te + 6][:, None], live=live)
            R['live' if live else 'indep'] = dict(nrmse=nrmse([p[0] for p in P], x[t_te + 6]))
    else:
        from exp2_chaos import lorenz, nrmse
        X = lorenz(9000, seed=seed); tr = X[:1001]; te = X[5000:9000]
        m = W.Syn2PreWindows(3, 3).learn_windows(tr[:-1], tr[1:])
        for live in (False, True):
            P = np.array(m.predict_windows(te[:-1], te[1:], live=live))
            R['live' if live else 'indep'] = dict(nrmse=nrmse(P, te[1:]))
    print(cond, task, seed, {k: {a: round(b, 4) for a, b in v.items()} for k, v in R.items()}, flush=True)
    return dict(cond=cond, task=task, seed=seed, results=R)


if __name__ == '__main__':
    jobs = [(c, t, s) for c in ('full', 'psi_off', 'b2_off', 'both_off')
            for t in ('parity_100', 'parity_300', 'parity_1000', 'mg', 'lorenz') for s in (0, 1, 2)]
    # one process per job, so that patches never leak between conditions
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 6)), max_tasks_per_child=1) as ex:
        out = list(ex.map(job, jobs))
    json.dump(out, open(os.path.join(OUT, 'exp5_ablation.json'), 'w'), indent=1)
