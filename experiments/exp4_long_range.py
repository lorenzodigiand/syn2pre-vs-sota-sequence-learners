"""Experiment 4 - long-range dependencies and length generalisation.

A) Delayed recall: 3 random data symbols (alphabet 4), T fillers '.', delimiter ':',
   then the same 3 symbols must be produced.  T in {0, 5, 20, 50}.
   1000 training episodes; the 16 combinations with s1 == s3 are never shown in training.
   Test: 300 episodes of seen combinations + 300 of unseen combinations.
   Score: fraction of episodes with all 3 recalled symbols right.
   Syn2Pre windows w in {4, 8} and the spanning window w = T+4.
B) Counting a^n b^n: '^' a^n b^n '$'.  After the first b every token is determined.
   Train n in 1..12 (1000 episodes); test in-distribution n in 1..12 and
   extrapolation n in 13..24.  Score: fraction of episodes with ALL determined tokens right.
   Syn2Pre windows w in {2, 4, 8, 16, 25} (25 >= longest training episode).
Syn2Pre episodes are left-padded with w start symbols so that every position has a full
window (the console would otherwise answer need_context).  Neural nets get the
loss only on the scored positions (an advantage Syn2Pre cannot use).
"""
import sys, os, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results'); os.makedirs(OUT, exist_ok=True)
DATA = list('abcd')


# ------------------------------------------------------------------ tasks
def recall_episode(T, rg, k=3, unseen=False):
    while True:
        s = list(rg.choice(DATA, k))
        if (s[0] == s[2]) == unseen: break
    seq = ['^'] + s + ['.'] * T + [':'] + s + ['$']
    tgt = [0] * (len(seq) - k - 1) + [1] * k + [0]
    return seq, tgt


def counting_episode(n):
    seq = ['^'] + ['a'] * n + ['b'] * n + ['$']
    tgt = [0] * (n + 2) + [1] * n      # positions after the first b: the remaining b's and '$'
    return seq, tgt


def make_task(task, param, seed):
    rg = np.random.default_rng(seed)
    if task == 'recall':
        tr = [recall_episode(param, rg) for _ in range(1000)]; va = [recall_episode(param, rg) for _ in range(200)]
        te = {'seen_combos': [recall_episode(param, rg) for _ in range(300)],
              'unseen_combos': [recall_episode(param, rg, unseen=True) for _ in range(300)]}
        V = ['^', '.', ':', '$'] + DATA
    else:
        tr = [counting_episode(int(n)) for n in rg.integers(1, 13, 1000)]; va = [counting_episode(n) for n in range(1, 13)]
        te = {'in_dist': [counting_episode(n) for n in range(1, 13)], 'extrapolation': [counting_episode(n) for n in range(13, 25)]}
        V = ['^', 'a', 'b', '$']
    return tr, va, te, V


def episode_scores(pred_ok):
    """pred_ok: list (episodes) of lists of booleans over scored positions."""
    flat = [x for e in pred_ok for x in e]
    return dict(token_acc=float(np.mean(flat)), episode_acc=float(np.mean([all(e) for e in pred_ok])))


# ------------------------------------------------------------------ models
def run_syn2pre(tr, te, w, hard):
    from syn2pre_wrapper import Syn2PreSequence
    m = Syn2PreSequence(w, 's', hard=hard); t0 = time.time()
    for seq, _ in tr: m.learn(['^'] * (w - 1) + seq)
    tt = time.time() - t0; out = {}
    for name, eps in te.items():
        ok = []
        for seq, tgt in eps:
            s = ['^'] * (w - 1) + seq; P = m.predict_stream(s, live=True)        # P[i] predicts s[i+w]
            res = []
            for t, flag in enumerate(tgt):
                if not flag: continue
                p = P[t + (w - 1) - w]
                if p is None: res.append(False); continue
                best = max(p.values()); top = [c for c, v in p.items() if v == best]
                res.append(len(top) == 1 and top[0] == seq[t])
            ok.append(res)
        out[name] = episode_scores(ok)
    return out, dict(train_s=tt, **m.stats())


def run_neural(kind, tr, va, te, V, seed, L):
    import torch; torch.set_num_threads(2)
    from baselines import train_lm, lm_stream_probs
    ix = {c: i for i, c in enumerate(V)}
    enc = lambda eps: [[ix[c] for c in s] for s, _ in eps]
    m = train_lm(kind, enc(tr), enc(va), len(V), L=L, train_w=[np.array(t, float) for _, t in tr],
                 val_w=[np.array(t, float) for _, t in va], d=128, layers=2, bs=32, lr=2e-3, patience=15,
                 eval_every=50, max_steps=8000, min_steps=1500, seed=seed, time_budget=1200)
    out = {}
    for name, eps in te.items():
        ok = []
        for (s, tgt), x in zip(eps, enc(eps)):
            P = lm_stream_probs(m, x, L)       # P[t-1] predicts x[t]
            ok.append([int(P[t - 1].argmax()) == x[t] for t, f in enumerate(tgt) if f])
        out[name] = episode_scores(ok)
    return out, dict(train_s=m.train_seconds, steps=m.steps)


def job(args):
    task, param, model, seed = args
    tr, va, te, V = make_task(task, param, seed); t0 = time.time()
    if model.startswith('syn2pre'):
        _, mode, w = model.split('_'); res, info = run_syn2pre(tr, te, int(w), mode == 'hard')
    else:
        res, info = run_neural(model, tr, va, te, V, seed, L=64)
    print(task, param, model, seed, {k: round(v['episode_acc'], 3) for k, v in res.items()}, f'{time.time() - t0:.0f}s', flush=True)
    return dict(task=task, param=param, model=model, seed=seed, results=res, info=info)


if __name__ == '__main__':
    jobs = []
    for T in (50, 20, 5, 0):
        for model in ['lstm', 'transformer'] + [f'syn2pre_hard_{w}' for w in sorted({T + 4, 8, 4}, reverse=True)] + [f'syn2pre_graded_{T + 4}']:
            for seed in (0, 1, 2) if not model.startswith('syn') else (0,):
                jobs.append(('recall', T, model, seed))
    for model in ['lstm', 'transformer'] + [f'syn2pre_hard_{w}' for w in (25, 16, 8, 4, 2)] + ['syn2pre_graded_8', 'syn2pre_graded_25']:
        for seed in (0, 1, 2):
            jobs.append(('counting', 12, model, seed))
    if len(sys.argv) > 1: jobs = [j for j in jobs if j[0] == sys.argv[1]]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 6))) as ex:
        out = list(ex.map(job, jobs))
    json.dump(out, open(os.path.join(OUT, 'exp4_long_range' + ('_' + sys.argv[1] if len(sys.argv) > 1 else '') + '.json'), 'w'), indent=1)
