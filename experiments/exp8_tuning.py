"""Experiment 8 - are Syn2Pre's small-data wins in Exp. 1 robust to TUNED neural baselines?

Same sources, splits, seeds and scored positions as exp1_v2.py (N in {100, 300, 1000}, where
Syn2Pre wins). For each (source, N, seed) the LSTM and the Transformer are trained with 8
configurations (width, depth, dropout, weight decay, learning rate); the configuration with
the lowest validation loss is kept. Everything else (early stopping, calibration with a
validation-tuned lambda, paired bootstrap) is as in Exp. 1.
Training is DETERMINISTIC (one thread, deterministic kernels, no wall-clock budget), so every
number is bit-reproducible; `python exp8_tuning.py repro` checks this by running one job twice.
Output: results/v2/exp8_<model>_<source>_s<seed>_N<N>.npz
"""
import sys, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results', 'v2'); os.makedirs(OUT, exist_ok=True)
S0 = 9; SIZES = [100, 300, 1000]
#          d  layers dropout weight-decay lr
CONFIGS = [(16, 1, 0.0, 0.0, 1e-2), (32, 1, 0.0, 0.01, 3e-3), (32, 2, 0.1, 0.1, 3e-3), (64, 2, 0.1, 0.01, 3e-3),
           (64, 1, 0.3, 0.1, 3e-3), (64, 2, 0.3, 0.1, 1e-3), (128, 1, 0.0, 0.01, 1e-3), (128, 2, 0.3, 0.1, 1e-3)]


def job(args, tag=''):
    kind, source, seed, N = args
    import torch
    from exp1_finite_state import make_data
    from baselines import train_lm, lm_stream_probs
    train, val, test, _, V = make_data(source, seed); tr = train[:N]; L = min(64, len(tr) - 2)
    best = None; vls = []; t0 = time.time()
    for ci, (d, layers, drop, wd, lr) in enumerate(CONFIGS):
        m = train_lm(kind, [tr], [val], V, L=L, d=d, layers=layers, drop=drop, io_drop=drop if kind == 'lstm' else 0.0,
                     weight_decay=wd, lr=lr, bs=32, patience=12, max_steps=6000, seed=seed, deterministic=True)
        vls.append(m.val_loss)
        if best is None or m.val_loss < best[0]: best = (m.val_loss, ci, m)
    _, ci, m = best
    out = dict(val=lm_stream_probs(m, val, L)[S0 - 1:], test=lm_stream_probs(m, test, L)[S0 - 1:], config=np.array(CONFIGS[ci]),
               config_index=ci, val_losses=np.array(vls), seconds=time.time() - t0)
    np.savez_compressed(os.path.join(OUT, f'exp8_{kind}_{source}_s{seed}_N{N}{tag}.npz'), **out)
    print(kind, source, seed, N, 'config', CONFIGS[ci], f'{time.time() - t0:.0f}s', flush=True)


def repro():
    """Run one job twice in two fresh processes and compare the saved predictions bit for bit."""
    a = ('transformer', 'parity', 0, 300)
    with ProcessPoolExecutor(2, max_tasks_per_child=1) as ex:
        list(ex.map(job, [a, a], ['_repro1', '_repro2']))
    p = [np.load(os.path.join(OUT, f'exp8_transformer_parity_s0_N300_repro{i}.npz')) for i in (1, 2)]
    same = all(np.array_equal(p[0][k], p[1][k]) for k in ('val', 'test', 'val_losses'))
    print('bit-identical:', same); return same


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'repro':
        repro(); sys.exit()
    jobs = [(k, s, seed, N) for N in SIZES[::-1] for k in ('lstm', 'transformer') for s in ('parity', 'pfa') for seed in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 14))) as ex:
        list(ex.map(job, jobs))
