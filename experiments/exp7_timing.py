"""Experiment 7 - clean timings on an otherwise idle machine, ONE thread for every method.

* Syn2Pre, text (order 3, hard):  training time for N in {1k, 2k, 4k, 8k, 16k} characters,
  live query time per character; log-log slope of training time vs N.
* Syn2Pre, real windows (Mackey-Glass, 4 delays): N in {500, 1000, 2000, 4000}.
* Kneser-Ney (order 5) on text: fit time for N up to 391k; prediction time per character.
* LSTM / Transformer (Exp. 3 configurations): seconds per training step (batch 32 x 128 chars)
  and per predicted character; time to convergence = steps used in Exp. 3 x seconds/step.
Output: results/exp7_timing.json
"""
import sys, os, json, time
import numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'results')


def main():
    import torch; torch.set_num_threads(1)
    from text_data import splits
    from syn2pre_wrapper import Syn2PreSequence, Syn2PreWindows
    from baselines import KneserNey, LSTMLM, TransformerLM, _crop_batch
    import torch.nn.functional as F
    tr, va, te, V = splits(); R = {'syn2pre_text': [], 'syn2pre_real': [], 'kneser_ney': [], 'neural': {}}
    test = list(te[:500])
    for N in (1000, 2000, 4000, 8000, 16000):
        t0 = time.perf_counter(); m = Syn2PreSequence(3, 's').learn(list(tr[:N])); t1 = time.perf_counter()
        m.predict_stream(test, live=True); t2 = time.perf_counter()
        R['syn2pre_text'].append(dict(N=N, train_s=t1 - t0, query_ms=(t2 - t1) / (len(test) - 3) * 1e3, witnesses=len(m.I.symbols)))
        print('syn text', R['syn2pre_text'][-1], flush=True)
    from exp2_chaos import mackey_glass, mg_windows
    x = mackey_glass(6024)
    for N in (500, 1000, 2000, 4000):
        t = np.arange(18, 18 + N); t0 = time.perf_counter(); m = Syn2PreWindows(4, 1).learn_windows(mg_windows(x, t), x[t + 6][:, None]); t1 = time.perf_counter()
        q = np.arange(4800, 5300); m.predict_windows(mg_windows(x, q)); t2 = time.perf_counter()
        R['syn2pre_real'].append(dict(N=N, train_s=t1 - t0, query_ms=(t2 - t1) / len(q) * 1e3))
        print('syn real', R['syn2pre_real'][-1], flush=True)
    ix = {c: i for i, c in enumerate(V)}; trn = [ix[c] for c in tr]; ten = [ix[c] for c in te[:2000]]
    for N in (2000, 8000, 32000, 128000, 391186):
        t0 = time.perf_counter(); m = KneserNey(5).fit([trn[:N]], range(len(V))); t1 = time.perf_counter()
        for t in range(8, 508): m.prob(ten[t - 5:t])
        t2 = time.perf_counter()
        R['kneser_ney'].append(dict(N=N, train_s=t1 - t0, query_ms=(t2 - t1) / 500 * 1e3)); print('kn', R['kneser_ney'][-1], flush=True)
    rg = np.random.default_rng(0)
    for kind, net in (('lstm', LSTMLM(len(V), 256, 2)), ('transformer', TransformerLM(len(V), 128, 4, ctx=128))):
        opt = torch.optim.AdamW(net.parameters(), 1e-3); net.train(); ts = []
        for i in range(25):
            X, Y, M = _crop_batch([trn], None, 128, 32, rg); t0 = time.perf_counter()
            loss = F.cross_entropy(net(X).reshape(-1, len(V)), Y.reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
            if i >= 5: ts.append(time.perf_counter() - t0)
        net.eval(); x = torch.tensor(ten)[None]
        with torch.no_grad():
            t0 = time.perf_counter()
            if kind == 'lstm': net(x)
            else:
                for s in range(0, 1900, 64): net(x[:, s:s + 128])
            q = (time.perf_counter() - t0) / 2000 * 1e3
        R['neural'][kind] = dict(step_s=float(np.mean(ts)), query_ms=q, params=sum(p.numel() for p in net.parameters()))
        print(kind, R['neural'][kind], flush=True)
    old = {r['N']: r['results'] for r in json.load(open(os.path.join(OUT, 'exp3_text.json'))) if 'order' not in r}
    for kind in ('lstm', 'transformer'):
        R['neural'][kind]['steps_to_convergence'] = {N: old[N][kind]['steps'] for N in sorted(old)}
    Ns = np.array([r['N'] for r in R['syn2pre_text']]); T = np.array([r['train_s'] for r in R['syn2pre_text']])
    R['syn2pre_text_slope'] = float(np.polyfit(np.log(Ns[1:]), np.log(T[1:]), 1)[0])
    Ns = np.array([r['N'] for r in R['syn2pre_real']]); T = np.array([r['train_s'] for r in R['syn2pre_real']])
    R['syn2pre_real_slope'] = float(np.polyfit(np.log(Ns), np.log(T), 1)[0])
    json.dump(R, open(os.path.join(OUT, 'exp7_timing.json'), 'w'), indent=1); print('slopes', R['syn2pre_text_slope'], R['syn2pre_real_slope'])


if __name__ == '__main__':
    main()
