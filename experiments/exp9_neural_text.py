"""Experiment 9: the neural text baselines of Experiment 3 without their wall-clock cap.

In Experiment 3 the LSTM and Transformer were trained with a 25-minute wall-clock budget on a shared CPU, and every
Transformer run, plus the LSTM on the full corpus, stopped on that budget before early stopping. Here the runs that
were cut short are repeated with the same models, data, crops and hyper-parameters, but with 8 PyTorch threads (one
per physical core, the fastest setting on this laptop, Part 5) and a step limit instead of a time limit
(max 30 000 steps), so early stopping on validation loss ends every run. Output: results/exp9_neural_text.json.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'results'); NTEST, START = 2000, 8
JOBS = [('lstm', 391186)] + [('transformer', N) for N in (391186, 128000, 32000, 8000, 2000)]


def run(kind, N):
    import torch; torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 8)))
    from text_data import splits
    from baselines import train_lm, lm_stream_probs, prob_scores
    tr, va, te, V = splits(); ix = {c: i for i, c in enumerate(V)}
    trn = [ix[c] for c in tr[:N]]; van = [ix[c] for c in va]; ten = [ix[c] for c in te[:NTEST]]
    d = 256 if kind == 'lstm' else 128; L = 128
    net = train_lm(kind, [trn], [van[:8000]], len(V), L=L, d=d, layers=2 if kind == 'lstm' else 4, bs=32,
                   lr=2e-3 if kind == 'lstm' else 1e-3, patience=10, eval_every=100, max_steps=30000, seed=0,
                   time_budget=10 ** 9)                       # no wall-clock cap: early stopping decides
    P = lm_stream_probs(net, ten, L)
    return dict(prob_scores(P[START - 1:], ten[START:]), train_s=net.train_seconds, steps=net.steps, val_loss=net.val_loss,
                params=sum(p.numel() for p in net.parameters()), threads=torch.get_num_threads(),
                stopped='early stopping' if net.steps < 30000 else 'step limit')


if __name__ == '__main__':
    path = os.path.join(OUT, 'exp9_neural_text.json')
    R = json.load(open(path)) if os.path.exists(path) else {}
    for kind, N in JOBS:
        key = f'{kind}_{N}'
        if key in R: continue                                 # resumable
        t0 = time.time(); R[key] = run(kind, N)
        print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R[key].items()}, f'{time.time() - t0:.0f}s', flush=True)
        json.dump(R, open(path, 'w'), indent=1)
