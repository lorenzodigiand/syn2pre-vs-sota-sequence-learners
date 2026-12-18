# Syn²Pre: how it works, and how it compares with state-of-the-art sequence learners

*Advanced Machine Learning — course project.*

## Abstract

Syn²Pre (Core 3 LF3) is an experimental learning machine. Instead of an optimised parametric model, it stores a finite relation of observed "witnesses" with counts and learned local contrasts, and couples this with a sparse table of transitions between witnesses. We first explain, from its source code, how it learns and infers. In short, it is an online, single-pass, adaptive-bandwidth kernel memory over fixed-order windows; in hard mode it becomes an unsmoothed frequency table, and its temporal "dyad" adds exactly one step of context. We then compare it with state-of-the-art and classical sequence learners: Kneser–Ney n-grams, LSTMs, Transformers, echo state networks, next-generation reservoir computing and Gaussian processes. The comparison covers four families of sequences, ordered from the most to the least favourable to its design. Every model gets the same validation-tuned calibration, and differences are tested with paired block-bootstrap confidence intervals. On short-memory symbolic processes with little data, Syn²Pre is the most accurate method on a deterministic rule, with significant margins: 76 % vs 50–57 % for Kneser–Ney, LSTM and Transformer after 100 tokens of a sparse-parity recurrence, a lead that survives hyper-parameter tuning of the neural baselines. With one smoothing parameter it is also the best calibrated on that rule. On a noisy automaton it is on par with the best methods, a tuned LSTM being marginally better. On chaotic real-valued series it is 10–1000× less accurate than reservoir computing and Gaussian processes, even when it predicts increments. On character-level English it is significantly below Kneser–Ney at every size and competitive with the neural models only up to about 8k characters; its O(N²) training stops it from scaling beyond 32k. It fails by construction on dependencies longer than its window and on any compositional or length generalisation. It can fill in missing tokens without retraining, but less accurately than dedicated masked models, and an ablation shows that its learned contrast plasticity has no measurable effect on any result.

# Executive summary

**The machine.** Syn²Pre stores every distinct observation it sees (a "witness") with a count. It answers a query, i.e. an observation with missing parts, by a similarity-weighted average of the stored witnesses. A second table (B2) counts transitions between consecutive witnesses, which gives a live sequence one extra step of context. In standard terms it is an **online, single-pass, count-based kernel memory over fixed-order windows**: in hard mode an unsmoothed n-gram table, in graded mode an adaptive-bandwidth nearest-neighbour estimator.

**The study.** We compared it with Kneser–Ney n-grams, LSTMs, Transformers, echo state networks, NVAR and Gaussian processes on eight experiments.
- All models saw the same data, were tuned on the same validation sets and had their probabilities calibrated in the same way.
- Differences are tested with 95 % confidence intervals; numbers are checked automatically against the result files.
- Syn²Pre was driven exactly as its own console drives it (verified: zero difference on 960 predictions).

| # | sequence type | Syn²Pre | best competitor | outcome |
|---|---|---|---|---|
| 1, 8 | deterministic finite-state rule (sparse parity), 100–300 tokens | **76 % / 91 %** accuracy | tuned Transformer 50 % / 71 %; Kneser–Ney 53 % / 82 % | **clear strength**, robust to tuning |
| 1, 8 | noisy finite-state automaton, 100–1000 tokens | 67–71 % | tuned LSTM, about 1 point better from 300 tokens | on par |
| 2 | chaotic real-valued series (Mackey–Glass, Lorenz) | Lorenz one-step error 0.005; forecast valid ≈ 2 Lyapunov times | echo state network: 1.7·10⁻⁶; 8.8 Lyapunov times | **weakness** (10–1000× worse) |
| 3 | character-level English | 54 % accuracy, 2.7 bits/char at 32k characters; cannot train further | Kneser–Ney 59 %, 2.2 bpc at 32k; LSTM 70 %, 1.5 bpc at 391k | weakness at scale |
| 4 | long-range memory (delayed recall, aⁿbⁿ) | 0 % on unseen combinations and longer strings | Transformer 100 % recall; LSTM 83 % on longer strings | **structural failure** |
| 5 | ablation of the machine's mechanisms | learned contrasts ψ: no measurable effect; B2: the only active mechanism | — | insight |
| 6 | filling a gap anywhere in a window | 82–86 %, with no retraining | masked models / KN + Bayes rule: 85–88 % | convenience, not an advantage |
| 7 | compute (one thread, idle machine) | training ∝ N^1.9: 6 min at 16k characters, ≈ 40 h at 391k | Kneser–Ney 1 s, LSTM 21 min at 391k | limits it to small data |

**When to use Syn²Pre.** Small symbolic data sets, especially deterministic rules and non-smooth ones such as parity, where a few hundred observations must be used immediately and every answer must be traceable. It needs no training loop and no tuning, and one learned relation answers questions in any direction.

**When not to use it.**
- Continuous signals: reservoir computing and Gaussian processes are orders of magnitude more accurate, and its live temporal mode makes forecasts worse.
- Large data sets: its training cost is quadratic.
- Any dependency longer than its window, or any need to generalise to unseen combinations or lengths.
- Applications that need calibrated probabilities out of the box: raw outputs need external smoothing.

# Introduction

The task of this project is to understand a learning machine provided by the course, Syn²Pre, and to measure its strengths and weaknesses against the state of the art on difficult machine-learning problems. The machine is distributed as a Python reference implementation (folder `Syn2Pre_Core3_LF3/`), with a web console, an "observation language" and a large set of historical documents. The authors describe it with their own terminology (bipolar OS, CoreISA, B1/B2 dyad, actuality, identification φ, differentiation ψ). A first contribution of this report is to translate that design into standard machine-learning terms (Part 1), which makes clear what kind of inductive bias it has.

The experimental study (Parts 2–4) is **organised by the kind of sequence**, not by dataset. We expect Syn²Pre's behaviour to depend on three properties of the sequence:
- **symbolic vs continuous** values;
- **short vs long** memory needed to predict the next element;
- **small vs large** amount of available data.

We therefore chose four problems that move from the most to the least favourable combination. Each problem includes a sweep (training size or dependency length), so the figures show *where* each method wins rather than a single number.

Three complementary analyses complete the picture:
- an **ablation** of the machine's two adaptive mechanisms, ψ and B2 (Experiment 5);
- a test of its claimed **bidirectional completion** ability, filling in a missing token anywhere in a window (Experiment 6);
- **clean timings** of every method on an idle machine (Experiment 7);
- a robustness check of Experiment 1 against **tuned, deterministic neural baselines** (Experiment 8).

| # | sequence type | problem | Syn²Pre expected to… |
|---|---|---|---|
| 1 | symbolic, finite memory, little data | sparse-parity recurrence; random probabilistic automaton | **excel** |
| 2 | real-valued, smooth deterministic chaos | Mackey–Glass (τ = 17), Lorenz-63 | be **mixed / weak** |
| 3 | symbolic, high entropy, sparse contexts | character-level English, up to 391k characters | be **competitive only with little data** |
| 4 | long-range / unbounded memory | delayed recall (gap T ≤ 50); counting aⁿbⁿ with length extrapolation | **fail** |

# Part 1 — How Syn²Pre works

*Machine studied:* **Syn²Pre Core 3 LF3** (P. Caianiello, DISIM, University of L'Aquila, release of 15 December 2026). The analysis comes from reading the source code (`synpre/*.py`, about 1000 lines, plus the `observations.py` front end) and from running the authors' verification suite (`verify_lf3.py`, which passes). No file of the distribution was modified: `sha256sum -c CORE3_LF3_SHA256SUMS` still passes.

![Figure 1. Architecture of Syn²Pre as implemented in the reference code. Learning (top) adds or reinforces one witness row per complete observation and counts transitions between consecutive witnesses; inference (bottom) weighs the stored witnesses against a partial observation and returns their weighted mean, optionally conditioned on the previous actuality through B2.](figures/architecture.png)

## 1.1 Software architecture

| layer | files | role |
|---|---|---|
| constitutive laws | `synpre/plasticity.py` (21 lines) | φ (mass accumulation) and ψ (contrast update) |
| field law | `synpre/field.py` | one response/normalisation law (softmax with log-mass prior) and its "realisation" (weighted mean) |
| B1/B2 kernel | `synpre/coupled.py`, `synpre/unified.py` | B1 witness field with per-coordinate contrasts; B2 sparse transition population |
| core | `synpre/core.py`, `synpre/actuality.py` | `Instruction` (the relation), `Core.observe` / `Core.maintain_actuality`, legacy operations (compose, quotient, reverse, …) |
| OS | `synpre/os.py` | named instructions, save/load, curriculum, program search (`study`) |
| front end | `observations.py`, `console.py`, `lab.py`, `*.html` | typed observation language (`:relation`, `:sequence`, `:learn`, `:freeze`, `?`), web and terminal consoles |

A typical session in the console:

```
:new
:sequence parity 1 s        # relation: window of 1 symbol -> next symbol
:learn
0 1 1 0 1 1 0 1 1 0 1 1      # every complete window becomes / reinforces a witness
:freeze                     # stop acquisition
:context                    # reset the live temporal state
0 1
?                           # ask for the next symbol (live)
```

## 1.2 The objects: instruction-relations made of witnesses

Syn²Pre has no "model" in the usual sense, i.e. no weights trained by an optimiser. Its unit of knowledge is a **finite relation** (`Instruction`) between a *left* boundary (minus) and a *right* boundary (plus), stored as a table of **witnesses**:

| element | meaning | where in the code |
|---|---|---|
| witness row `Y_b = [minus_b, plus_b]` | one complete observation, stored verbatim | `Instruction.minus/plus` |
| mass `m_b` | how many times that exact observation was seen (φ: `m ← m+1`) | `plasticity.phi`, `observations.acquire` |
| contrast `h_bj` | learned per-witness, per-coordinate coefficient (log-precision = −h/2) | `dyad_state['contrast1']` |
| B2 population | sparse counts of transitions *witness u → witness v* | `dyad_state['population']` |
| B2 plasticity | 2 contrast coefficients per B2 transition (only for distributed actualities) | `dyad_state['plastic2']` |

Typed observations are encoded like this:
- a real (`r`) coordinate becomes one scalar;
- a symbol (`s`) becomes a one-hot block whose vocabulary grows online.

A `:sequence NAME k` relation is simply the relation *window of k tokens → next token*. The machine stores each distinct (k+1)-gram as one witness. A `:relation NAME r*4 s` relation is a classifier from 4 reals to one symbol, stored the same way.

**Learning is memorisation plus local plasticity.** Each complete observation either creates a new witness (B1 grows by one row) or, if an identical row exists, increments its mass. The same event also runs two "plasticity" rules:

- **φ (identification):** `mass ← mass + 1`, for the B1 witness and for the B2 transition *previous actuality → current witness*.
- **ψ (differentiation):** `h ← h + (target − predicted)/(1+m) · (1 − 1/(1+q))`.
    - `target − predicted` is the error between the true witness indicator and the activation the machine would have produced from the *left* (or *right*) half alone.
    - `q` is the coordinate's normalised squared residual.
    - This is a residual-gated, mass-annealed update, closely related to learning vector quantisation (LVQ) and to discriminative metric learning. It widens the receptive field of witnesses that were under-predicted and sharpens competitors that were over-predicted.
    - In practice ψ has no measurable effect in our experiments (ablation, §3.6): none at all in hard mode, where only exact matches are admitted, and at most ±1.7 accuracy points, in no consistent direction, in graded mode.

There is no gradient descent, no epochs, no global loss and no hyper-parameter search. Learning is **one pass, online and incremental**.

## 1.3 Inference: one response/contraction law

A query is a partial observation: any subset of coordinates may be missing (`?`), on either side. For each witness `b` the machine computes a log-response over the **observed** coordinates only (`coupled.psi`):

```
r_bj = (Y_bj − x_j) / σ_j                  σ_j = running std of coordinate j
ρ    = min(dist. to 2nd-best witness, dist. best→nearest neighbour) / #varying coordinates
ℓ_b  = Σ_j [ h_bj − ½ · exp(−h_bj/2) · r_bj² / ρ ]
a_b  = m_b · exp(ℓ_b) / Σ_c m_c · exp(ℓ_c)          (field.reflect)
ŷ    = Σ_b a_b · Y_b                                (field.realize)
```

So the B1 field is an **adaptive-bandwidth Nadaraya–Watson kernel estimator** (a soft nearest-neighbour memory) with a count prior.
- Its bandwidth `ρ` is set automatically from the local witness spacing, which is why the authors call it "temperature-free".
- Missing coordinates are read off the weighted mean `ŷ`; for symbols, the one-hot block of `ŷ` is a probability distribution over the vocabulary.
- Because the relation is symmetric, the same table can be queried left→right, right→left, or for any interior missing value (imputation).

There are two inference modes:
- **Hard mode** (default for symbolic relations): only witnesses that match the observed coordinates exactly are admissible. The output is the empirical conditional distribution `count(context, y) / count(context)`, i.e. an **unsmoothed lookup table**. An unseen context returns `contradiction`, meaning no answer at all.
- **Graded mode** (default for real-valued data): every witness participates with its kernel weight.

## 1.4 The temporal "dyad": B1 + B2 and live actuality

The `Core` has only two state-transition entry points, `observe(...)` and `maintain_actuality(...)`. Between events it keeps a **B1 actuality**: the distribution `a` over witnesses that realised the last observed event. During a live sequence (`:freeze` followed by bare `?` queries), the B2 transition counts combine the previous actuality with the current evidence:

```
p(v | previous, evidence)  ∝  Σ_u a_prev(u) · m_uv / Σ_w m_uw  ·  evidence(v)
```

With exact symbolic windows this is precisely an **order-(k+1) Markov model built from order-k windows**: B2 adds exactly one extra step of context, as the authors note in `CORE03_README.md`. In our experiments this means that a live relation with window k performs like an independent relation with window k+1 (§3.1): B2 saves one window step, but adds no accuracy beyond it. The authors' verification suite shows this on a noisy `x_t = x_{t−1} ⊕ x_{t−2}` stream: an order-1 relation gets 44–56 % independently and 91–94 % live. We reproduced 43.8 % → 92.0 % with our own wrapper (§2.6). Independent probes (`execute`, `:test`) never use B2 and never change the state.

## 1.5 Complexity (measured)

- B1 stores every **distinct** window. On real-valued data every window is distinct, so the memory is the whole training set.
- Each acquisition rebuilds the instruction (`np.vstack`), resizes the contrast matrix and recomputes the response over all witnesses, so **training costs O(N²·d)**. Measured on an idle machine with one thread (§3.8): 2 000 real windows take 5 s and 16 000 text characters 6 minutes, with a fitted exponent of 1.7–1.9. Beyond roughly 10⁴ distinct witnesses it is impractical.
- A query costs O(N·d) plus a Python pass over the B2 dictionary: 1–70 ms in our measurements, against 0.03–0.1 ms for the baselines.

## 1.6 What Syn²Pre can and cannot do (from the design)

**Can**

- Learn online, in a single pass, from very few examples. Every observation is usable immediately (one-shot memorisation).
- Represent *any* finite deterministic or stochastic map exactly, including non-smooth ones such as XOR or parity, when queried in hard mode. Unlike gradient-trained models it has no bias toward smooth or low-degree functions.
- Answer arbitrary completion queries (forward, backward, imputation) with the same table, mixing real and symbolic coordinates. This works without any retraining, although dedicated models trained for the query are more accurate (§3.7).
- Get one extra step of temporal context for free from the live B2 actuality.
- Stay fully transparent: every answer can be traced to the witnesses and transitions that produced it (`:inspect`, `trace` fields).

**Cannot / limitations**

- **No generalisation beyond stored witnesses**, except kernel interpolation. Hard mode says nothing about unseen contexts. Graded mode uses a Hamming/Euclidean similarity that does not know which coordinates matter (no feature learning, no compositionality).
- **Fixed, educator-chosen window.** Dependencies longer than `order + 1` are invisible, and widening the window makes the number of distinct contexts grow exponentially.
- **No smoothing or calibration** in hard mode. Probabilities are raw relative frequencies, so a single unlucky observation can give probability 0 to the truth (infinite log-loss). An external one-parameter smoothing fixes most of this (§3.1).
- **No extrapolation** for real-valued data: predictions are convex combinations of stored targets.
- **Quadratic training and linear query cost**, so it does not scale to large data.
- The live B2 path assumes **exact recurrences**. On continuous data the actuality collapses onto one stored witness and locks the forecast onto the training trajectory (§3.4).
- It never feeds its own predictions back (the console states "Predictions never feed themselves back"), so multi-step forecasting must be done outside the machine.

# Part 2 — Methodology

## 2.1 How Syn²Pre is driven

All experiments use `experiments/syn2pre_wrapper.py`. It imports the unmodified package and drives it exactly as the console does:
- **education** (`:learn`) calls `observations.acquire` on every complete window, in time order, in a single pass; each episode starts with a fresh context (`:context`);
- **evaluation** (`:freeze` + bare `?`) queries the next element with the live actuality without committing it, then observes the true window as a live event, exactly as `observations.observe` does under the freeze policy.

We report up to four variants:
- **live** (B1 + B2 dyad) vs **independent** (B1 only, i.e. `:test` semantics);
- **hard** vs **graded** inference.

**Each variant selects its own window order on the validation set.** This matters: live mode gets one extra step of context from B2, so it often needs a window one step shorter than independent mode (§3.1). A query that returns `contradiction` (unseen context in hard mode) is scored as the base distribution of the calibration step below (uniform, or the training unigram for text).

## 2.2 Baselines

| family | model | configuration and training |
|---|---|---|
| classical symbolic | interpolated **Kneser–Ney** n-gram (discount 0.75) | order selected on validation log-loss (1–11 in Exp. 1; 1–8 in Exp. 3) |
| recurrent | **LSTM** next-token model | Exp. 1: 2×64 (67k params); Exp. 3: 2×256 (1.08M); Exp. 4: 2×128 (267k) |
| attention | causal **Transformer** (pre-LN, GELU, learned positions) | Exp. 1: 2 layers, d=64 (105k); Exp. 3: 4 layers, d=128, 4 heads, context 128 (822k); Exp. 4: 2 layers, d=128 (408k) |
| reservoir | **Echo state network** (leaky, ridge readout) | 500–600 units; spectral radius, leak and ridge selected on validation (18 combinations) |
| reservoir | **NVAR / next-generation RC** (Gauthier et al. 2021) | linear + quadratic monomials of 2 delays (Lorenz) or of the 4 classic delays (polynomial degree 2–4, MG); ridge selected on validation |
| kernel | **Gaussian process** regression | ARD-RBF + white noise, type-II maximum likelihood |
| recurrent | **LSTM regressor** | 2×64, window of 4 (MG) or 8 (Lorenz) inputs, predicts the increment |

All neural models use AdamW (weight decay 0.01), gradient clipping at 1.0, and random crops (or whole episodes) per batch. Validation loss is evaluated every 50–100 steps, with early stopping (patience 10–15 evaluations, at least 500–1500 steps, at most 6000–8000 steps, wall-clock budget 10–25 min). The best checkpoint is restored. In Experiment 4 the neural models receive the loss **only on the scored positions**, an advantage Syn²Pre cannot use.

## 2.3 Calibration step (applied to every model)

Raw Syn²Pre probabilities in hard mode are relative frequencies: a context seen once is predicted with certainty, and an unseen context gets no answer. A log-loss computed on such outputs mostly measures the arbitrary floor used to avoid log 0. We therefore apply the same one-parameter calibration to **every** symbolic model:

```
P_λ(y | context) = (1 − λ) · P(y | context) + λ · q(y)
```

- `q` is the uniform distribution (Experiment 1) or the add-one training unigram (Experiment 3; Jelinek–Mercer smoothing).
- `λ ∈ {10⁻⁴, …, 0.9}` is chosen on **validation** log-loss, separately for each model and run.

This does not change accuracy. Both calibrated and uncalibrated (λ = 10⁻⁴) values are reported in Appendix B.

## 2.4 Metrics

- **Symbolic:** top-1 accuracy (tied maxima share the credit; no answer counts as 1/V); calibrated log-loss in nats/token or bits/character; expected calibration error (ECE, 15 bins); **coverage**, the fraction of queries Syn²Pre answers at all.
- **Real-valued:** NRMSE = RMSE / std(target). For Lorenz free runs, the **valid prediction time (VPT)**: time until the per-coordinate normalised error exceeds 0.4, in Lyapunov times (λ_max = 0.906).
- **Episodic tasks:** fraction of episodes in which *all* scored tokens are correct.

## 2.5 Statistical analysis

- **Sequence experiments (Exp. 1 and 3).** Consecutive positions are correlated, so we use a **moving-block bootstrap** over test positions (block length 50, 400–2000 resamples), pooled over the 3 seeds in Exp. 1. Comparisons between Syn²Pre and a baseline are **paired**: the per-position difference is bootstrapped on identical positions. A difference is called significant when its 95 % interval excludes 0.
- **Exp. 2.** Mean and 95 % t-interval over the 3 seeds.
- **Exp. 4.** 95 % Wilson intervals on episode counts.

## 2.6 Data splits and seeds

Every method sees exactly the same training, validation and test streams. All models are scored on the same positions: from position 9 in Exp. 1 (the largest Syn²Pre window) and from position 8 in Exp. 3. Experiments 1 and 2 use 3 seeds (different data and initialisation). Experiment 3 uses one fixed corpus split. Experiment 4 uses 3 seeds for the neural models; Syn²Pre is deterministic, and its recall results use seed 0.

## 2.7 Compute

All runs used a 16-core CPU without GPU, in the course virtual environment (Python 3.12, PyTorch 2.14, scikit-learn 1.9). This caps the neural models at about 1M parameters and the Syn²Pre runs at about 3·10⁴ distinct windows. The first round of experiments took about 6 hours of wall-clock time with 8–15 parallel worker processes, and the revisions (§2.8, Appendix C) another 4 hours. Run times quoted in §3.1–3.5 were measured while many jobs shared the CPU; clean single-thread timings are given in §3.8. The slowest single jobs were Syn²Pre's: up to 4.1 hours each for the T = 50 recall runs, and 2–4 hours for 32k-character text.

## 2.8 Validity checks performed

1. **Reproduction of the authors' result.** Our wrapper reproduces the verification suite's live-vs-independent result on the noisy XOR recurrence: 43.8 % → 92.0 %, identical to `lf3_evidence/actuality_verification.json`.
2. **Integrity of the distribution.** `sha256sum -c CORE3_LF3_SHA256SUMS` passes. The only file touched is `lf3_evidence/actuality_verification.json`, which the authors' own `verify_lf3.py` rewrites deterministically.
3. **Neural training sanity.** A first version stopped after about 16 gradient steps on small data. It was replaced by step-based early stopping with a minimum number of steps before any result was recorded.
4. **Equivalence with the real console.** `experiments/verify_wrapper.py` runs identical sessions through the machine's own console controller (`Controller(Syn2Lab(...)).control(line)`, the object behind the web console and the authors' batch scripts) and through our wrapper.
    - Cases: symbolic `:sequence` in hard and graded mode, live (`:freeze` + bare `?`) and independent (explicit `x1 … xk ?` probes); a real-valued `:sequence`, live and independent; and the windows API used for the delay-embedded and 3-D relations, against the sequence API.
    - On all 960 compared predictions (768 of them against the console itself) the maximum absolute difference is **0.0**: every Syn²Pre number in this report is exactly what the console would answer.
5. **Determinism.** Syn²Pre is deterministic. Re-running the text baselines reproduced every v1 number exactly. The tuned neural baselines of Experiment 8 run in deterministic mode (one thread, deterministic kernels, no wall-clock budget); two independent runs of the same job gave **bit-identical** predictions.
6. **The negative live-mode result on continuous data** (§3.4) was checked on a clean quasi-periodic sine, to rule out a wrapper bug: NRMSE rises from 0.027 (independent) to 0.075 (live), with the actuality collapsing to a single witness of weight ≈ 1.
7. **Fairness revisions.** A first version of this study had three methodological weaknesses, all corrected here (details in Appendix C):
    - an arbitrary probability floor in the log-loss;
    - a single window order shared by all Syn²Pre variants;
    - absolute rather than incremental targets for Syn²Pre on flows, with inconsistent hyper-parameter selection.

## 2.9 Fairness summary

| experiment | tuned on validation | advantages given to the baselines | advantages given to Syn²Pre | remaining asymmetry |
|---|---|---|---|---|
| 1 finite-state | Syn²Pre: window order per variant; KN: order; nets: early stopping (Exp. 8: also 8 configurations each); all: λ | many epochs with early stopping; in Exp. 8 a hyper-parameter search | its window order is tuned per variant | small neural models (≤ 105k params in Exp. 1, up to 400k in Exp. 8) |
| 2 chaos | Syn²Pre: order, Δ target; ESN: 18 configs; NVAR: ridge; same rule for all | ESN sees the full-resolution Mackey–Glass series | Δ parametrisation tried for Syn²Pre only | GP and LSTM use one fixed configuration |
| 3 text | Syn²Pre: order; KN: order; nets: early stopping; all: λ | baselines also trained at 128k and 391k | — | nets capped at 25 min of CPU; Syn²Pre capped at 32k by its own cost |
| 4 long range | nets: early stopping | loss only on scored positions | windows up to the oracle size that spans the gap | Syn²Pre episodes padded with start symbols (adapter choice) |
| 6 infilling | Syn²Pre: none (fixed widths, both reported); KN: order; nets: early stopping; all: λ | masked models trained specifically for infilling | two window widths reported | KN uses the forward model plus Bayes rule |
| 7 timing | — | — | — | one CPU thread for every method |

# Part 3 — Results

## 3.1 Experiment 1 — finite-memory symbolic sources (Syn²Pre's home ground)

**Task.** Two sources whose Bayes-optimal predictor is known:
- **sparse parity:** `x_t = x_{t−1} ⊕ x_{t−4} ⊕ x_{t−7}`, each bit flipped with probability 0.05 (Bayes accuracy 94.5 %). This is a hard problem for gradient learners, because parity has no low-order correlations to follow (Barak et al. 2022);
- **random probabilistic finite automaton (PFA):** 10 hidden states, 4 symbols, 2 outgoing transitions per state. The optimal predictor is the forward filter on the true automaton (Bayes accuracy 73.8 %).

**Protocol.** Training length N ∈ {100, 300, 1000, 3000, 10000} tokens; a fixed validation stream (1000 tokens) for order selection, calibration and early stopping; 3000 test tokens; 3 seeds.

![Experiment 1. Accuracy (left) and calibrated log-loss (right) against training size for the sparse-parity recurrence (top) and the random automaton (bottom). Bands: 95 % block-bootstrap confidence intervals pooled over 3 seeds; dashed grey line: Bayes-optimal predictor.](figures/exp1_finite_state.png)

| parity: accuracy / calibrated log-loss | N=100 | 300 | 1 000 | 3 000 | 10 000 |
|---|---|---|---|---|---|
| **Syn²Pre graded, independent** | **0.764** / **0.49** | **0.910** / **0.29** | **0.938** / **0.27** | **0.945** / 0.23 | **0.945** / 0.22 |
| Syn²Pre hard, live | 0.690 / 0.51 | 0.877 / 0.31 | 0.912 / 0.31 | 0.940 / 0.25 | **0.945** / 0.22 |
| Syn²Pre hard, independent | 0.689 / 0.51 | 0.878 / 0.31 | 0.921 / 0.27 | 0.943 / 0.23 | **0.945** / 0.22 |
| Syn²Pre graded, live | 0.556 / 0.69 | 0.644 / 0.66 | 0.774 / 0.55 | 0.900 / 0.34 | 0.940 / 0.23 |
| Kneser–Ney | 0.528 / 0.68 | 0.823 / 0.41 | 0.908 / 0.29 | 0.941 / 0.23 | **0.945** / 0.22 |
| LSTM | 0.567 / 0.69 | 0.613 / 0.66 | 0.812 / 0.47 | 0.897 / 0.31 | 0.936 / 0.24 |
| Transformer | 0.499 / 0.69 | 0.590 / 0.65 | 0.876 / 0.35 | 0.870 / 0.35 | 0.856 / 0.37 |
| Bayes optimum | 0.945 / 0.21 | 0.945 / 0.21 | 0.945 / 0.21 | 0.945 / 0.21 | 0.945 / 0.21 |

95 % CI half-widths are 0.005–0.023 (Appendix B).

**Analysis.**

- **Sample efficiency.** With **100 training tokens**, Syn²Pre predicts 69–76 % of the bits correctly. All other learners are at chance: Kneser–Ney 53 %, LSTM 57 %, Transformer 50 %.
    - At 300 tokens Syn²Pre reaches 88–91 %, against 82 % for Kneser–Ney and about 60 % for the neural models.
    - The paired differences against every baseline are significant up to N = 300 (accuracy +5 to +29 points). Against the neural models they stay significant at every N.
    - Syn²Pre learns in one pass in under a second; the nets need minutes of training with early stopping, and the Transformer never reaches the optimum within the budget.
- **Calibrated, Syn²Pre's probabilities are also the best at small N on parity.** Its log-loss is 0.49–0.51 nats at N = 100 against 0.68–0.69 for all baselines, and 0.29–0.31 against 0.41 for Kneser–Ney at N = 300.
    - Uncalibrated, it was 0.62–0.75 nats: worse than Kneser–Ney, because contexts seen once are predicted with certainty. A single validation-tuned parameter (λ = 0.1–0.2 at small N, → 0 as data grow) removes the problem.
    - From N = 1000 on, Kneser–Ney and Syn²Pre differ by at most 0.02 nats; Kneser–Ney's small edge is statistically significant.
- **Graded independent inference is the best variant.** On an unseen 7-bit window, the nearest stored windows in Hamming distance mostly differ in one of the four *irrelevant* positions, so they carry the right answer more often than not. This is a useful inductive bias that pure lookup (hard mode, Kneser–Ney) lacks. The graded *live* variant, in contrast, is the worst: the dyad substitutes the successors of a collapsed actuality for the graded evidence (the mechanism of §3.4).
- **What the B2 dyad really contributes.** Live hard mode selects a window of 6 while independent mode selects 7, and with these choices the two are statistically tied. B2 supplies exactly one step of context, so a shorter window suffices, but it does not add accuracy beyond what a one-step longer window gives.

**Random automaton.** All methods converge to within 1–2 points of the optimum.
- At N ≤ 300 Syn²Pre is as accurate as the best untuned baseline (67–70 %), and significantly better than the Transformer (+18 points at N = 100). A *tuned* LSTM edges ahead by about one point from N = 300 (§3.9).
- From N = 1000 on, all methods except the Transformer at small N are within one point of each other.
- In calibrated log-loss Syn²Pre is slightly worse than Kneser–Ney at every N (+0.002 to +0.04 nats, significant up to N = 3000), and worse than the LSTM from N = 300 (+0.02 to +0.05 nats); at N = 100 it is better than the LSTM (−0.03). On a genuinely stochastic source, a plain frequency table with one global smoothing parameter is less refined than Kneser–Ney's discounting and back-off.

<div class="verdict">

**Verdict.** On short-memory symbolic sequences with little data, Syn²Pre is the most accurate learner we tested, with significant margins up to a few hundred tokens on the deterministic parity rule, a result that survives tuning of the neural baselines (§3.9). On the stochastic automaton the margins are small, and a tuned LSTM is slightly better from N = 300. Once its probabilities are smoothed with one validation-tuned parameter, it is also the best calibrated at small N on the parity rule. With more data it converges to the classical n-gram estimator, of which it is essentially an instance.

</div>

## 3.2 Experiment 2 — chaotic dynamics (real-valued, smooth)

**Tasks.**
- **Mackey–Glass** (τ = 17), the classic benchmark of Jang (1993): `[x(t−18), x(t−12), x(t−6), x(t)] → x(t+6)`. Clean, and with observation noise of 5 % of the signal's std; errors are always measured against the clean target.
- **Lorenz-63** (σ = 10, ρ = 28, β = 8/3, Δt = 0.025): one-step prediction of the 3-D state, and autonomous free runs of 400 steps from 20 starting points of the test segment.

**Protocol.** N ∈ {250, 500, 1000, 2000, 4000} training samples; 3 seeds.
- Syn²Pre uses graded inference (hard mode never matches an unseen real window). It is run in two parametrisations of the same relation:
    - **absolute** (window → next value);
    - **Syn²Pre-Δ** (window → increment), the target used by the GP, NVAR and LSTM.
- Hyper-parameters (Syn²Pre's window order 1–2, ESN, NVAR) are chosen on validation one-step error for the one-step metric, and on validation free-run VPT for the free-run metric.
- Free runs are done outside the machine, by feeding its predictions back as new independent queries.

![Experiment 2. One-step NRMSE (log scale) on Mackey–Glass without and with noise and on Lorenz-63, and free-run valid prediction time on Lorenz-63. Mean and 95 % t-interval over 3 seeds. Syn²Pre-Δ: the same machine with the increment as target.](figures/exp2_chaos.png)

| N = 4000 | MG clean NRMSE | MG 5 % noise NRMSE | Lorenz NRMSE | Lorenz VPT (Lyapunov times) |
|---|---|---|---|---|
| Syn²Pre independent | 0.0193 | 0.0680 | 0.0149 | 2.2 ± 1.0 |
| Syn²Pre-Δ independent | 0.0177 | 0.0729 | 0.0050 | 2.0 ± 0.8 |
| Syn²Pre live | 0.245 | 0.190 | 0.328 | – |
| Gaussian process | 0.0020 | 0.0562 | 9.8e-06 | 6.5 ± 0.9 |
| Echo state network | **1.5e-04** | **0.0235** | **1.7e-06** | **8.8 ± 0.2** |
| NVAR | 0.0224 | 0.0664 | 7.6e-05 | 5.5 ± 0.6 |
| LSTM | 0.0101 | 0.0607 | 0.0039 | 1.5 ± 0.6 |
| Persistence | 0.82 | 0.82 | 0.116 | 0 |

**Analysis.**

- **It does learn the dynamics, but weakly.** Syn²Pre's error falls steadily with N and is 40× better than persistence on Mackey–Glass (8× on Lorenz). On clean data, though, it is the weakest learned model: 10× worse than the GP on Mackey–Glass and more than 1000× worse than the GP or ESN on Lorenz.
- **The Δ parametrisation helps, but does not close the gap.**
    - On Lorenz it improves the one-step error about 3× at every N (0.0149 → 0.0050 at N = 4000), since the increment is a much smaller and smoother quantity. It remains 65× worse than NVAR and 500× worse than the GP.
    - On Mackey–Glass (target 6 steps ahead) it makes no difference.
    - It does not lengthen the free-run horizon (2.0 vs 2.2 Lyapunov times).
- **Why.** Syn²Pre is a Nadaraya–Watson average of stored targets. It cannot model the *local linear structure* of the flow and cannot extrapolate outside the convex hull of stored points, so its error is bounded by how densely the stored points cover the attractor. The GP, which is the same kernel idea solved properly as a regression, shows how much is lost.
- **Free run.** Syn²Pre keeps a valid trajectory for about 2 Lyapunov times, against 5.5–8.8 for NVAR, the GP and the ESN, with every method's hyper-parameters chosen on validation free runs. The LSTM is also weak here (1.2–3.8) and unstable at N = 4000.
- **Noise narrows the gap.** With 5 % observation noise every method approaches the noise floor. Syn²Pre's averaging then comes within 0.002–0.012 of the GP, NVAR and LSTM (0.068 vs 0.056–0.066); the ESN remains clearly best (0.024).
- **The live dyad hurts on continuous data** (NRMSE 0.07–0.48 against 0.005–0.14 independent, for both parametrisations). The mechanism is explained in §3.4.

<div class="verdict">

**Verdict.** On smooth real-valued sequences Syn²Pre is a working but weak analog forecaster, even with the most favourable target parametrisation. Reservoir computing and GPs dominate it, and its temporal dyad should be switched off.

</div>

## 3.3 Experiment 3 — character-level English (high entropy, sparse contexts)

**Task.** Next-character prediction on the English prose of the Python language reference, which ships with CPython (`pydoc_data.topics`, so no download was needed). The text is lower-cased, whitespace is collapsed and rare symbols are mapped to `#`, giving a 49-symbol alphabet. Splits are 391k training, 23k validation and 46k test characters; all models are scored on the same 1 992 test positions.

**Protocol.** Training size N ∈ {2k, 8k, 32k, 128k, 391k}.
- Syn²Pre is run with orders 2, 3 and 4 at N ≤ 8k, and order 3 at 32k. Larger N was not feasible because of its O(N²) training.
- The order reported as "Syn²Pre ★" is chosen on **validation** calibrated log-loss.
- The baselines are run at every N; at N ≤ 32k their predictions are saved for the paired comparison.

![Experiment 3. Top-1 next-character accuracy (left) and bits per character (right) against training size. Bands: 95 % block-bootstrap CIs. Syn²Pre (order chosen on validation) could not be trained beyond 32k characters; its uncalibrated bpc is shown dotted.](figures/exp3_text.png)

| N chars | 2k | 8k | 32k | 128k | 391k |
|---|---|---|---|---|---|
| Syn²Pre ★: accuracy / calibrated bpc | 0.339 / 3.81 | 0.453 / 3.19 | 0.539 / 2.71 | – | – |
| Kneser–Ney: accuracy / bpc | **0.367** / **3.44** | **0.512** / **2.74** | **0.588** / **2.21** | **0.644** / 1.78 | 0.697 / 1.52 |
| LSTM: accuracy / bpc | 0.310 / 3.87 | 0.457 / 2.97 | 0.565 / 2.31 | 0.641 / **1.75** | **0.698** / **1.46** |
| Transformer: accuracy / bpc | 0.222 / 4.02 | 0.345 / 3.44 | 0.534 / 2.60 | 0.614 / 1.83 | 0.615 / 1.79 |

All models at N ≤ 32k are calibrated with the same validation-tuned unigram interpolation. Values at 128k and 391k are uncalibrated (there is no Syn²Pre comparison at those sizes).

**Analysis.**

- **Accuracy.** Paired differences on the same positions, with 95 % CIs:

  | Syn²Pre ★ minus | 2k | 8k | 32k |
  |---|---|---|---|
  | Kneser–Ney | −2.8 points (significant) | −5.9 (significant) | −4.9 (significant) |
  | LSTM | +2.8 (significant) | −0.4 (tie) | −2.6 (significant) |
  | Transformer | +11.7 (significant) | +10.8 (significant) | +0.5 (tie) |

  At 2k–8k characters Syn²Pre lies between the classical n-gram and the neural models. At 32k the LSTM overtakes it and the Transformer catches up. It is always below Kneser–Ney, which has the same kind of estimator plus discounting and back-off across orders.
- **Probabilities.**
    - Calibrated, Syn²Pre reaches 2.7–3.8 bits/char. That is well below the uniform guess (5.6), better than the Transformer at 2k–8k (tied at 32k), tied with the LSTM at 2k, and 0.4–0.5 bits worse than Kneser–Ney at every size.
    - Uncalibrated, it was 4.5–8.8 bits/char, mostly worse than a uniform guess. The first version of this report presented that as a property of the machine; it is mainly the effect of unsmoothed relative frequencies plus refusals on unseen contexts.
    - The tuned interpolation weight is large (λ = 0.2–0.5, against 10⁻⁴–0.5 for the baselines): Syn²Pre needs heavy smoothing.
- **Coverage and order.** Higher orders are more specific but answer fewer queries in hard mode (order 4 at 2k answers only 34 %). The machine has no back-off mechanism like Kneser–Ney's to combine orders.
- **Scaling is the real limit.** Training Syn²Pre on 32k characters took 1.3 h (order 3) in this run and 2.2 h in the first run under heavier machine load; it is all Python/NumPy with O(N²) cost. Kneser–Ney takes seconds on 391k characters and the LSTM 26 minutes under the same load (21 minutes single-threaded on an idle machine, §3.8). Syn²Pre could not be run at 128k or 391k, where neural models and n-grams keep improving to about 70 % accuracy and 1.5 bits/char.
- **Transformer note.** It plateaus at 1.79 bpc on the full data because of the CPU time budget (25 min): at this scale it is under-trained relative to the LSTM.

<div class="verdict">

**Verdict.** On natural text Syn²Pre behaves like a calibratable but unsmoothed n-gram model. At tiny data sizes it matches or beats the neural models; it always stays below Kneser–Ney, and it cannot scale beyond a few tens of thousands of characters.

</div>

## 3.4 Mechanism of the live-mode failure on continuous data

On exact symbolic data, the previous actuality is a one-hot vector on the witness that actually occurred. B2 then gives the empirical distribution of its successors, which is exactly an extra step of Markov context.

On continuous data no window is ever repeated:
1. The previous actuality is a kernel distribution, and after a few live steps it collapses to essentially one stored witness (weight ≈ 1 in our trace).
2. B2 then replaces the current kernel evidence with the recorded successor of that single witness. The `if dst.sum(): a = dst` step in `coupled.execute` substitutes the evidence rather than mixing with it.
3. The forecast is therefore **locked onto the training trajectory** that happened to be closest one step ago.

In a chaotic system nearby trajectories diverge, so this lock costs accuracy even on a clean sine wave. The same substitution explains why the *graded live* variant is the weakest Syn²Pre variant on parity (§3.1). This is a design limit of the dyad: it assumes exact recurrence, not similarity.

## 3.5 Experiment 4 — long-range dependencies (structural failure)

**Task A — delayed recall.** Each episode is `^ s1 s2 s3 . . . (T fillers) : s1 s2 s3 $`, where s_i come from 4 data symbols; the model must reproduce the three symbols after `:`. Gap T ∈ {0, 5, 20, 50}. There are 1000 training episodes, and the 16 combinations with s1 = s3 never appear in training. The test uses 300 episodes of seen combinations and 300 of held-out ones.

**Task B — counting aⁿbⁿ.** Episodes are `^ aⁿ bⁿ $`; every token after the first `b` is determined by n. Training uses 1000 episodes with n ≤ 12. The test uses n = 1…12 (in distribution) and n = 13…24 (extrapolation).

**Protocol.** Syn²Pre episodes are left-padded with start symbols, so that every position has a full window. Windows w ∈ {4, 8, T+4} (recall) and w ∈ {2, 4, 8, 16, 25} (counting); w = T+4 is the smallest window that spans the gap.

![Experiment 4. Left: fraction of recall episodes fully reproduced, for each model and gap T, on seen and held-out symbol combinations. Right: counting aⁿbⁿ, episodes fully correct within the training lengths (solid) and on longer strings (faded). 95 % Wilson intervals are given in Appendix B.](figures/exp4_long_range.png)

**Delayed recall.**

- With a window shorter than the gap, Syn²Pre is at chance by construction. Window 8 still succeeds at T = 5, because the recalled symbol is 9 steps back and the live B2 adds that ninth step.
- With a window that **spans** the gap (w = T+4), Syn²Pre recalls 100 % of the combinations it has seen and **0 % of held-out combinations** (95 % CI [0, 0.013] on 300 episodes), at every T up to 50 and with both hard and graded inference. It memorises episodes and does not learn the copy *rule*.
- The wider window is also very expensive. T = 20 took 53 min, and T = 50 took about 4 hours of single-core compute per configuration (14 873 s hard, 14 269 s graded). For comparison, T ≤ 5 takes seconds, and the neural models need 12–37 min at T = 50.
- The **Transformer** solves every gap, including held-out combinations (100 %), because attention implements content-based copying.
- The **LSTM** generalises partially: 80 % → 47 % of held-out combinations as T grows from 5 to 20, and it collapses at T = 50 (about chance even on seen combinations).

**Counting aⁿbⁿ.**

- Syn²Pre's in-distribution accuracy rises with the window: 8 % → 17 % → 33 % → 75 % → 100 % for w = 2, 4, 8, 16, 25. It needs to see the *whole string* to count. Extrapolation is **0 % for every window** (95 % CI [0, 0.24] on 12 lengths), because longer strings contain unseen windows.
- The **LSTM** learns a counter: 100 % in distribution and 83 % [68, 92] on longer strings, the classic result of Gers & Schmidhuber (2001).
- The **Transformer** fits the training lengths (100 %) but extrapolates at 0 %, the known length-generalisation failure of learned absolute position embeddings (Delétang et al. 2023).

<div class="verdict">

**Verdict.** Syn²Pre has no internal state beyond the window plus one B2 step, and no mechanism to induce rules from memorised cases. Dependencies longer than the window, and any compositional or length generalisation, are out of reach. Recurrent and attention models handle at least one of them.

</div>

## 3.6 Experiment 5 — ablation of ψ and B2

**Question.** Which of the machine's two adaptive mechanisms actually matters?
- **ψ**: the learned per-witness, per-coordinate contrasts of B1, and the contrast coefficients of B2.
- **B2**: the transition table.

**Protocol.** Each mechanism is switched off by replacing the corresponding function in memory (`plasticity.psi` returns the contrast unchanged; `coupled.reflect2` / `coupled.acquire2` become no-ops). The distribution files are untouched. Tasks are parity at N = 100, 300, 1000 (window orders fixed at 7 independent and 6 live), and Mackey–Glass and Lorenz-63 at N = 1000; 3 seeds each.

| task | variant | full | ψ off | B2 off | both off |
|---|---|---|---|---|---|
| parity N=300, accuracy | hard, independent | 0.878 | 0.878 | 0.878 | 0.878 |
| parity N=300, accuracy | graded, independent | 0.910 | 0.917 | 0.910 | 0.917 |
| parity N=300, accuracy | hard, live (window 6) | 0.829 | 0.829 | 0.484 | 0.484 |
| parity N=300, accuracy | graded, live (window 6) | 0.649 | 0.648 | 0.487 | 0.477 |
| Mackey–Glass, NRMSE | live | 0.426 | 0.410 | **0.044** | **0.044** |
| Lorenz-63, NRMSE | live | 0.478 | 0.484 | **0.039** | **0.039** |

Full results for all sizes are in Appendix B.

**Analysis.**

- **ψ is practically inert.** In hard mode switching it off changes nothing, bit for bit, because only exactly matching witnesses are admitted and their response does not depend on the contrasts. In graded mode it moves accuracy by at most ±1.7 points, with no consistent sign, and log-loss by ≤ 0.02 nats. On real-valued data the effect is at most 0.016 NRMSE. Every result of this report therefore comes from the witness table, the counts, the adaptive bandwidth and B2, not from the contrast plasticity.
- **B2 is what makes live mode work on symbolic data.** With a window of 6, live hard mode reaches 83–90 % on parity for N ≥ 300 because B2 supplies the seventh bit; without B2 it falls to chance (48–49 %). Independent mode does not use B2 and is unaffected.
- **On continuous data, removing B2 fixes live mode.** Live NRMSE drops from 0.43–0.48 to the independent level (0.04): the trajectory lock described in §3.4 is entirely due to B2.

<div class="verdict">

**Verdict.** Of the two adaptive mechanisms, only B2 has an effect: positive on exact symbolic recurrences, strongly negative on continuous data. The contrast plasticity ψ does not measurably change any result.

</div>

## 3.7 Experiment 6 — bidirectional completion (infilling)

**Question.** Syn²Pre's relations can be queried with any coordinate missing, so a relation learned as *window → next token* can also fill a gap in the middle or at the start of a window. Is this native ability competitive with models trained for the task?

**Task.** Windows of 8 tokens from the random automaton of Experiment 1, with one position j ∈ {0,…,7} masked uniformly at random. The Bayes oracle sums the true automaton's likelihood of the window over the 4 candidates. Training streams have N ∈ {300, 1000, 3000} tokens; there are 1000 validation and 3000 test windows, and 3 seeds.

**Models.**
- **Syn²Pre:** its ordinary `:sequence` relation, learned forward, with the masked window posed as a partial observation. Two widths: the full 8-token window (order 7), and a 5-token window (order 4) placed around the gap.
- **Kneser–Ney + Bayes rule:** the forward n-gram scores the whole window for each candidate.
- **BiLSTM and Transformer masked models** (BERT-style), trained specifically on randomly masked windows.

All models get the same λ calibration.

![Experiment 6. Infilling accuracy (left) and calibrated log-loss (right) against training size. Bands: 95 % bootstrap CIs over test windows, pooled over 3 seeds.](figures/exp6_infill.png)

| infilling accuracy | N=300 | 1 000 | 3 000 |
|---|---|---|---|
| Bayes oracle | 0.885 | 0.881 | 0.880 |
| Syn²Pre graded, 5-token window | 0.816 | 0.830 | 0.847 |
| Syn²Pre graded, 8-token window | 0.776 | 0.824 | 0.860 |
| Syn²Pre hard, 8-token window | 0.658 (coverage 68 %) | 0.774 | 0.845 |
| Kneser–Ney + Bayes rule | **0.850** | 0.864 | 0.876 |
| BiLSTM masked model | 0.848 | **0.867** | **0.878** |
| Transformer masked model | 0.830 | 0.862 | 0.864 |

**Analysis.**

- **The native completion works, but it is the least accurate option.** The best Syn²Pre variant is 1.4–3.6 points below each baseline, significantly at every N (paired CIs in Appendix B). The gap is smallest against the Transformer masked model at small N.
- **The width trade-off reappears.** Conditioning on all 7 other tokens is the most informative in principle, but exact matches are rare: hard mode with the full window answers only 68 % of the queries at N = 300. A 5-token window around the gap is better with little data; the full window catches up at N = 3000.
- **Why the baselines do better.** Kneser–Ney + Bayes rule combines the evidence from many short contexts multiplicatively, and the masked models learn which neighbours matter. Syn²Pre needs whole windows that look alike.

<div class="verdict">

**Verdict.** Syn²Pre's bidirectional queries are a genuine convenience: one relation, learned once, answers forward, backward and infilling questions without any retraining. They are not an accuracy advantage: a forward n-gram used through Bayes' rule, or a small masked model, fills gaps more accurately.

</div>

## 3.8 Experiment 7 — compute cost on an idle machine

**Question.** The timings quoted elsewhere in this report were measured while many jobs shared the CPU. How do the methods compare when each one runs alone, on one thread, on an idle machine?

**Protocol.** The machine was otherwise idle and every method used one CPU thread.
- Syn²Pre: training time and live query time on text (order 3) for N = 1k…16k characters, and on Mackey–Glass windows for N = 500…4000.
- Kneser–Ney (order 5): fit and query time up to 391k characters.
- LSTM and Transformer (Experiment 3 configurations): seconds per training step and per predicted character. Their time to convergence is the number of steps they used in Experiment 3 multiplied by seconds per step.

![Experiment 7. Training time against data size, one CPU thread per method, log–log axes. The fitted exponent of Syn²Pre's training time is given in the legend; an exponent of 2 is quadratic.](figures/exp7_timing.png)

| method | training (N = 2k / 16k / 391k characters) | query per prediction |
|---|---|---|
| Syn²Pre, text order 3 | 7.4 s / **6.1 min** / ≈ 40 h (extrapolated) | 8 ms at 2k, **69 ms** at 16k |
| Kneser–Ney, order 5 | 0.01 s / 0.1 s / **1.1 s** | 0.03–0.05 ms |
| LSTM (1.08M parameters) | ≈ 10 min / ≈ 10 min / 21 min | 0.10 ms |
| Transformer (0.82M parameters) | ≈ 10 min / ≈ 10 min / 9 min (budget-limited) | 0.06 ms |

**Analysis.**

- **The training cost is quadratic, as predicted from the code.** The fitted exponent of training time against N is 1.87 on text and 1.69 on real-valued windows; the theoretical O(N²·d) is approached as N grows. Doubling the data multiplies Syn²Pre's training time by about 3.7.
- **There is a crossover.** At small N Syn²Pre is the fastest learner after Kneser–Ney (7 s at 2k characters against about 10 minutes of early-stopped neural training). Near 16k characters it becomes slower than the neural models, and on the full corpus it would need roughly 40 hours against 21 minutes for the LSTM and about 1 second for Kneser–Ney.
- **Queries are slow too.** Each prediction scans all stored witnesses and the B2 dictionary in Python: 69 ms per character at 16k, about 1 500× slower than Kneser–Ney and 700–1 100× slower than the neural models.
- **Memory** grows with the number of distinct windows (4 545 witnesses at 16k characters, each with a dense row of contrasts). Real-valued data never repeat, so there every training window is stored.

<div class="verdict">

**Verdict.** Syn²Pre is cheap exactly where it is accurate: little data. Its reference implementation scales quadratically in training and linearly in query time, which rules it out for data sets beyond a few tens of thousands of windows.

</div>

## 3.9 Experiment 8 — robustness to tuned, deterministic neural baselines

**Question.** Syn²Pre's main positive result is the small-data win of Experiment 1. There, the LSTM and Transformer used one fixed configuration and were trained multi-threaded (not bit-reproducible). Does the win survive properly tuned networks?

**Protocol.** Same sources, data, splits, seeds and scored positions as Experiment 1, at N ∈ {100, 300, 1000}.
- Each network is trained with 8 configurations: width 16–128, 1–2 layers, dropout 0–0.3, weight decay 0–0.1, learning rate 10⁻³–10⁻². The configuration with the lowest validation loss is kept, per seed.
- Training is deterministic: one thread, deterministic kernels, step limits instead of a wall-clock budget. Two runs of the same job produced bit-identical predictions.
- Calibration and paired bootstrap are as in Experiment 1.

![Experiment 8. Test accuracy of the default (dotted) and tuned (solid) networks against Syn²Pre and Kneser–Ney, in the small-data regime of Experiment 1. Mean of 3 seeds.](figures/exp8_tuning.png)

| accuracy | parity N=100 | 300 | 1 000 | automaton N=100 | 300 | 1 000 |
|---|---|---|---|---|---|---|
| Syn²Pre graded, independent | **0.764** | **0.910** | **0.938** | **0.678** | 0.695 | 0.706 |
| Syn²Pre hard, live | 0.690 | 0.877 | 0.912 | 0.673 | 0.697 | 0.706 |
| LSTM, default → tuned | 0.567 → 0.532 | 0.613 → 0.642 | 0.812 → 0.847 | 0.631 → 0.667 | 0.693 → **0.704** | 0.712 → **0.722** |
| Transformer, default → tuned | 0.499 → 0.498 | 0.590 → 0.707 | 0.876 → 0.895 | 0.491 → 0.551 | 0.629 → 0.661 | 0.708 → 0.712 |

**Analysis.**

- **Tuning helps the networks, sometimes a lot** (Transformer on parity at N = 300: 0.59 → 0.71), but where data are scarcest it cannot create information. At N = 100 the tuned networks are still at chance on parity.
- **The parity result is robust.** Syn²Pre's graded independent variant beats both tuned networks by **+4 to +27 accuracy points** and by 0.06–0.34 nats of calibrated log-loss, significantly at every N. The only non-significant comparison is live hard mode against the tuned Transformer at N = 1000 (+1.7 points, CI [−0.4, +3.3]).
- **On the stochastic automaton the picture is closer.** Syn²Pre still beats the tuned Transformer up to N = 300 (+12 points at N = 100, +3.5 at N = 300). The tuned LSTM, however, is significantly ahead from N = 300 (by 0.7–1.6 points) and has a better calibrated log-loss at every N (by 0.03–0.06 nats). The v1 statement that Syn²Pre matches the best baseline there holds only against untuned networks.

<div class="verdict">

**Verdict.** The headline strength survives tuned, reproducible baselines: on a deterministic finite-state rule with a few hundred observations, Syn²Pre is far ahead of every network. On a genuinely stochastic finite-state source with ≥ 300 observations, a well-tuned LSTM is marginally better.

</div>

# Part 4 — Discussion

## 4.1 Strength map

| sequence property | Syn²Pre | best competitor |
|---|---|---|
| short exact memory, symbolic, ≤ 300 tokens | **best**, significantly, also against tuned networks (parity: 76 % vs 50–57 % at N = 100) | Kneser–Ney at N ≥ 1000 (tie); tuned LSTM on the stochastic automaton (+1 point) |
| non-smooth rules (parity / XOR) | **exact** in hard mode; graded mode adds useful generalisation | gradient nets need ≥ 10× more data |
| one-shot / online learning, one pass, no tuning | **yes** | nets need epochs and early stopping |
| interpretability (each answer → witnesses) | **full** | n-gram: full; nets: none |
| bidirectional completion (infilling) | native, no retraining, but 1.4–3.6 points less accurate | BiLSTM masked model, KN + Bayes rule |
| contribution of the learned contrasts ψ | none measurable (ablation) | — |
| calibrated probabilities | poor raw; **good after one smoothing parameter** on finite-state data; below Kneser–Ney on text | Kneser–Ney, LSTM |
| smooth real-valued dynamics | weak: 10–1000× higher error, 65–500× even with Δ targets | ESN, GP |
| multi-step forecasting | about 2 Lyapunov times | ESN 8.8 |
| large data (> 10⁴ windows) | impractical: training exponent 1.7–1.9, ≈ 40 h for 391k characters | Kneser–Ney (1 s), LSTM (21 min) |
| dependencies longer than the window | **impossible** | Transformer, LSTM |
| generalisation to unseen combinations / lengths | **none** | Transformer (copy), LSTM (count) |

## 4.2 Interpretation

Every result can be predicted from one fact: **Syn²Pre is an exact, count-based associative memory over fixed-order windows, with a similarity-based fallback (graded mode) and a one-step transition table.** Its errors come from two sources, and they explain all four experiments:

- **Coverage** (has this exact window, or a close one, been seen?) dominates on symbolic data:
    - with few distinct contexts it is solved after a few hundred tokens — Experiment 1;
    - with many distinct contexts it is not — Experiment 3;
    - with contexts that grow exponentially with the dependency length it never is — Experiment 4.
- **Density** (how close is the nearest stored point?) dominates on real data — Experiment 2.

The competing methods all have something Syn²Pre lacks:
- smoothing and back-off (Kneser–Ney);
- learned features and state (LSTM);
- content-based addressing (Transformer);
- a dynamical prior (ESN, NVAR);
- a proper regression posterior (GP).

## 4.3 Threats to validity

- **Compute.** All models were trained on a CPU, and the neural models are small (≤ 1.1M parameters). The full-data Transformer in Experiment 3 is clearly under-trained, so the neural numbers in Experiment 3 are lower bounds. This does not affect the qualitative conclusions, which are driven by small-data regimes and by structural failures.
- **Run-to-run variability of the neural models.** In Experiments 1–4 and 6 the neural models were trained multi-threaded with a wall-clock budget, which is not bit-reproducible: re-running Experiment 1 changed the Transformer's parity accuracy at N = 10 000 from 0.895 to 0.856. Experiment 8 removes this for the small-data comparisons on which the main positive claim rests: it trains deterministically, and two runs were verified to be bit-identical. The other experiments' conclusions depend on large or structural differences that this variability cannot explain.
- **Calibration family.** All models get the same one-parameter interpolation. A richer calibration (e.g. Kneser–Ney-style back-off for Syn²Pre) could help it further, but would no longer evaluate the machine as distributed.
- **Seeds.** Experiment 3 and Syn²Pre's recall runs use a single data seed. Their CIs reflect sampling over test positions only.
- **Corpus.** The English corpus is technical prose, more repetitive than literary text; this favours memorising methods.
- **Infilling.** Syn²Pre's window width is our choice, not tuned on validation; both widths are reported, and neither reaches the baselines.
- **Long-window tasks.** In Experiment 4 the neural models get the loss only on the scored positions, and Syn²Pre episodes are padded with start symbols (our adapter choice). Neither choice can explain the 0 % held-out results, which follow from exact matching.

## 4.4 Possible improvements suggested by the experiments

1. **Back-off and smoothing inside the machine.** A single global interpolation weight already makes Syn²Pre's probabilities competitive on finite-state data. Kneser–Ney-style back-off across window orders would also address coverage on text.
2. **Mixing instead of substitution in the dyad.** Use B2 only when the previous actuality is exact (symbolic data), or mix its prediction with the independent B1 answer instead of replacing it. This would fix both the continuous-data failure and the weak graded-live variant.
3. **Incremental data structures.** Avoid `vstack` and full recomputation per event; use hashing for exact matches and KD-trees for graded ones. This would remove the O(N²) training cost.
4. **Local linear regression** instead of a weighted mean in graded mode, to approach GP/NVAR accuracy on flows.

# Conclusion

Syn²Pre is an online, exact, transparent associative memory over fixed-order windows. It is excellent when the world is a small finite-state symbolic process seen a few hundred times. On a deterministic rule it is the most accurate method we tested, with statistically significant margins over Kneser–Ney, LSTMs and Transformers, including networks whose hyper-parameters were tuned on validation; on a noisy finite-state source it is on par with the best methods, a tuned LSTM being marginally better. With one smoothing parameter it is also the best calibrated on the deterministic rule, and its graded mode even generalises sensibly to unseen contexts. It also represents non-smooth rules exactly, needs no tuning, explains every answer, and can answer completion questions in any direction without retraining, though less accurately than dedicated models. Our ablation shows that all of this comes from the witness table, the counts and the B2 transitions; the contrast plasticity ψ has no measurable effect.

It loses to standard methods as soon as the data are continuous, large, or need memory or abstraction beyond the window. In those regimes reservoir computing, Gaussian processes, LSTMs and Transformers are better by large margins, even when Syn²Pre is given its most favourable parametrisation, and the machine's temporal dyad, designed for exact recurrences, can make predictions worse.

# References

- Barak, B., Edelman, B., Goel, S., Kakade, S., Malach, E., Zhang, C. (2022). Hidden progress in deep learning: SGD learns parities near the computational limit. *NeurIPS*.
- Chen, S. F., Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech & Language* 13(4).
- Delétang, G. et al. (2023). Neural networks and the Chomsky hierarchy. *ICLR*.
- Gauthier, D. J., Bollt, E., Griffith, A., Barbosa, W. A. S. (2021). Next generation reservoir computing. *Nature Communications* 12, 5564.
- Gers, F. A., Schmidhuber, J. (2001). LSTM recurrent networks learn simple context-free and context-sensitive languages. *IEEE Trans. Neural Networks* 12(6).
- Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. *Neural Computation* 9(8).
- Jaeger, H. (2001). The "echo state" approach to analysing and training recurrent neural networks. GMD Report 148.
- Jang, J.-S. R. (1993). ANFIS: adaptive-network-based fuzzy inference system. *IEEE Trans. SMC* 23(3).
- Kneser, R., Ney, H. (1995). Improved backing-off for m-gram language modeling. *ICASSP*.
- Lorenz, E. N. (1963). Deterministic nonperiodic flow. *J. Atmospheric Sciences* 20.
- Lukoševičius, M. (2012). A practical guide to applying echo state networks. In *Neural Networks: Tricks of the Trade*, Springer.
- Mackey, M. C., Glass, L. (1977). Oscillation and chaos in physiological control systems. *Science* 197.
- Nadaraya, E. A. (1964). On estimating regression. *Theory of Probability and its Applications* 9; Watson, G. S. (1964). Smooth regression analysis. *Sankhyā A* 26.
- Pathak, J., Hunt, B., Girvan, M., Lu, Z., Ott, E. (2018). Model-free prediction of large spatiotemporally chaotic systems from data: a reservoir computing approach. *Physical Review Letters* 120.
- Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.
- Vlachas, P. R. et al. (2020). Backpropagation algorithms and reservoir computing in recurrent neural networks for the forecasting of complex spatiotemporal dynamics. *Neural Networks* 126.
- Caianiello, P. (2026). Syn²Pre Core 3 LF3 — reference implementation and documentation (`LF3_README.md`, `CORE03_README.md`, `TECHNICAL_MANUAL.md`).

# Appendix A — Reproducibility

Everything can be regenerated with one command from the project root: `bash run_all.sh` (about 20 hours on 16 cores), or `bash run_all.sh quick` (about 7 hours, reusing the slow Experiment 3 and 4 results). Exact package versions are pinned in `requirements.txt`, and `experiments/README.md` maps every script to the section of this report it produces. `experiments/audit_report.py` recomputes the 237 numbers of the main-text tables from the result files and compares them with this document (0 inconsistencies). The individual stages are:

```
cd experiments
PY=../../machine_learning/bin/python               # the course virtual environment
OPENBLAS_NUM_THREADS=1 $PY exp1_finite_state.py     # ~1 h on 16 cores
OPENBLAS_NUM_THREADS=1 $PY exp2_chaos.py            # ~1.5 h
$PY exp2_nvar_vpt.py                                # NVAR with free-run-selected ridge (2 min)
OPENBLAS_NUM_THREADS=1 $PY exp3_text.py             # several hours (Syn²Pre at 32k dominates)
OPENBLAS_NUM_THREADS=1 $PY exp4_long_range.py       # many hours (T=50 spanning windows dominate)
OPENBLAS_NUM_THREADS=1 $PY exp1_v2.py               # revision: per-variant orders, calibration, saved predictions (~1.5 h)
OPENBLAS_NUM_THREADS=1 $PY exp2_v2.py               # revision: Syn2Pre-Δ, consistent selection (~45 min)
OPENBLAS_NUM_THREADS=1 $PY exp3_v2.py               # revision: saved predictions for N <= 32k (~2.5 h)
$PY verify_wrapper.py                               # wrapper vs the real console: max difference 0.0
OPENBLAS_NUM_THREADS=1 $PY exp8_tuning.py repro      # determinism check (same job twice, bit-identical)
OPENBLAS_NUM_THREADS=1 $PY exp8_tuning.py            # tuned, deterministic neural baselines for Exp. 1 (~1 h)
OPENBLAS_NUM_THREADS=1 $PY exp5_ablation.py          # ψ / B2 ablation (~5 min)
OPENBLAS_NUM_THREADS=1 $PY exp6_infill.py            # infilling (~5 min)
OPENBLAS_NUM_THREADS=1 $PY exp7_timing.py            # timings, run ALONE on an idle machine (~40 min)
$PY diagram.py                                      # figures/architecture.png
$PY plots.py                                        # figures/ and results_tables.md (uses analysis_v2.py)
bash ../report_build/build.sh                       # REPORT.pdf from REPORT.md
```

| file | content |
|---|---|
| `experiments/syn2pre_wrapper.py` | faithful driver of the unmodified Syn²Pre package |
| `experiments/baselines.py` | Kneser–Ney, LSTM, Transformer, ESN, NVAR, LSTM regressor |
| `experiments/exp1…exp4*.py` | the four experiments (v1) |
| `experiments/exp1_v2.py`, `exp2_v2.py`, `exp3_v2.py` | the revision runs (Appendix C) |
| `experiments/calib.py`, `analysis_v2.py` | calibration, block bootstrap, Wilson intervals, v2 figures and tables |
| `experiments/results/*.json` | raw results (per seed, per model) |
| `experiments/logs/*.log` | progress logs; `from_logs.py` rebuilds results from them if a run is interrupted |
| `results_tables.md` | all tables (also Appendix B) |

# Appendix B — Complete result tables

<!-- TABLES -->

### Exp. 1 — parity: accuracy ± 95 % CI half-width / calibrated log-loss (nats); mean of 3 seeds

| model | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Bayes optimum | 0.945 ±0.005 / 0.21 | 0.945 ±0.005 / 0.21 | 0.945 ±0.005 / 0.21 | 0.945 ±0.005 / 0.21 | 0.945 ±0.005 / 0.21 |
| Kneser–Ney n-gram | 0.528 ±0.017 / 0.68 | 0.823 ±0.023 / 0.41 | 0.908 ±0.019 / 0.29 | 0.941 ±0.008 / 0.23 | 0.945 ±0.005 / 0.22 |
| LSTM | 0.567 ±0.017 / 0.69 | 0.613 ±0.016 / 0.66 | 0.812 ±0.021 / 0.47 | 0.897 ±0.011 / 0.31 | 0.936 ±0.006 / 0.24 |
| Transformer | 0.499 ±0.012 / 0.69 | 0.590 ±0.016 / 0.65 | 0.876 ±0.009 / 0.35 | 0.870 ±0.011 / 0.35 | 0.856 ±0.012 / 0.37 |
| Syn²Pre (hard, live) | 0.690 ±0.017 / 0.51 | 0.877 ±0.012 / 0.31 | 0.912 ±0.017 / 0.31 | 0.940 ±0.008 / 0.25 | 0.945 ±0.005 / 0.22 |
| Syn²Pre (hard, independent) | 0.689 ±0.017 / 0.51 | 0.878 ±0.012 / 0.31 | 0.921 ±0.014 / 0.27 | 0.943 ±0.006 / 0.23 | 0.945 ±0.005 / 0.22 |
| Syn²Pre (graded, live) | 0.556 ±0.019 / 0.69 | 0.644 ±0.021 / 0.66 | 0.774 ±0.021 / 0.55 | 0.900 ±0.010 / 0.34 | 0.940 ±0.006 / 0.23 |
| Syn²Pre (graded, independent) | 0.764 ±0.015 / 0.49 | 0.910 ±0.009 / 0.29 | 0.938 ±0.008 / 0.27 | 0.945 ±0.005 / 0.23 | 0.945 ±0.005 / 0.22 |

### Exp. 1 — parity: Syn²Pre selected order per seed · tuned λ per seed · uncalibrated log-loss

| variant | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Syn²Pre (hard, live) | 7/7/7 · λ 0.2/0.1/0.2 · raw 0.74 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.62 | 6/6/7 · λ 0.1/0.1/0.1 · raw 0.66 | 6/6/7 · λ 0.03/0.03/0.1 · raw 0.37 | 6/6/7 · λ 0.03/0.003/0.03 · raw 0.24 |
| Syn²Pre (hard, independent) | 7/7/7 · λ 0.2/0.1/0.2 · raw 0.75 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.62 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.54 | 7/7/7 · λ 0.03/0.03/0.1 · raw 0.32 | 7/7/7 · λ 0.03/0.003/0.03 · raw 0.23 |
| Syn²Pre (graded, live) | 5/5/4 · λ 0.7/0.7/0.7 · raw 1.92 | 7/7/6 · λ 0.5/0.7/0.7 · raw 2.92 | 6/6/6 · λ 0.3/0.3/0.5 · raw 1.64 | 6/6/6 · λ 0.1/0.03/0.2 · raw 0.52 | 6/6/6 · λ 0.03/0.003/0.03 · raw 0.25 |
| Syn²Pre (graded, independent) | 7/7/7 · λ 0.2/0.1/0.3 · raw 0.62 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.39 | 7/7/7 · λ 0.1/0.1/0.1 · raw 0.34 | 7/7/7 · λ 0.03/0.03/0.1 · raw 0.26 | 7/7/7 · λ 0.01/0.0001/0.03 · raw 0.22 |

### Exp. 1 — parity: paired differences, accuracy / calibrated log-loss (bold = 95 % CI excludes 0)

| comparison | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Syn²Pre hard live − Kneser–Ney n-gram | **+0.162** / **-0.167** | **+0.053** / **-0.099** | +0.004 / **+0.021** | **-0.001** / **+0.016** | -0.000 / **+0.002** |
| Syn²Pre hard live − LSTM | **+0.123** / **-0.180** | **+0.264** / **-0.352** | **+0.099** / **-0.157** | **+0.043** / **-0.063** | **+0.009** / **-0.020** |
| Syn²Pre hard live − Transformer | **+0.192** / **-0.185** | **+0.287** / **-0.339** | **+0.035** / -0.040 | **+0.070** / **-0.099** | **+0.089** / **-0.152** |

### Exp. 1 — pfa: accuracy ± 95 % CI half-width / calibrated log-loss (nats); mean of 3 seeds

| model | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Bayes optimum | 0.738 ±0.010 / 0.54 | 0.738 ±0.010 / 0.54 | 0.738 ±0.010 / 0.54 | 0.738 ±0.010 / 0.54 | 0.738 ±0.010 / 0.54 |
| Kneser–Ney n-gram | 0.669 ±0.011 / 0.77 | 0.679 ±0.011 / 0.65 | 0.707 ±0.010 / 0.62 | 0.724 ±0.010 / 0.57 | 0.726 ±0.011 / 0.56 |
| LSTM | 0.631 ±0.010 / 0.84 | 0.693 ±0.010 / 0.65 | 0.712 ±0.010 / 0.59 | 0.729 ±0.009 / 0.56 | 0.734 ±0.009 / 0.55 |
| Transformer | 0.491 ±0.012 / 1.14 | 0.629 ±0.011 / 0.80 | 0.708 ±0.010 / 0.62 | 0.725 ±0.010 / 0.56 | 0.733 ±0.009 / 0.55 |
| Syn²Pre (hard, live) | 0.673 ±0.010 / 0.81 | 0.697 ±0.010 / 0.67 | 0.706 ±0.011 / 0.64 | 0.722 ±0.011 / 0.58 | 0.730 ±0.010 / 0.56 |
| Syn²Pre (hard, independent) | 0.661 ±0.010 / 0.82 | 0.693 ±0.010 / 0.67 | 0.704 ±0.011 / 0.64 | 0.721 ±0.011 / 0.58 | 0.730 ±0.010 / 0.56 |
| Syn²Pre (graded, live) | 0.639 ±0.011 / 0.87 | 0.676 ±0.012 / 0.72 | 0.688 ±0.012 / 0.69 | 0.718 ±0.011 / 0.59 | 0.724 ±0.011 / 0.57 |
| Syn²Pre (graded, independent) | 0.678 ±0.011 / 0.80 | 0.695 ±0.010 / 0.66 | 0.706 ±0.011 / 0.63 | 0.721 ±0.011 / 0.58 | 0.731 ±0.010 / 0.57 |

### Exp. 1 — pfa: Syn²Pre selected order per seed · tuned λ per seed · uncalibrated log-loss

| variant | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Syn²Pre (hard, live) | 2/2/1 · λ 0.1/0.1/0.2 · raw 1.10 | 2/2/2 · λ 0.03/0.01/0.03 · raw 0.74 | 2/3/2 · λ 0.03/0.01/0.03 · raw 0.68 | 2/4/3 · λ 0.0001/0.003/0.01 · raw 0.59 | 2/5/4 · λ 0.0001/0.003/0.003 · raw 0.57 |
| Syn²Pre (hard, independent) | 3/3/2 · λ 0.1/0.1/0.2 · raw 1.08 | 3/3/3 · λ 0.03/0.01/0.03 · raw 0.72 | 3/4/3 · λ 0.03/0.01/0.03 · raw 0.68 | 3/5/4 · λ 0.0001/0.003/0.01 · raw 0.59 | 3/6/5 · λ 0.0001/0.003/0.003 · raw 0.57 |
| Syn²Pre (graded, live) | 1/2/1 · λ 0.03/0.1/0.2 · raw 1.03 | 1/2/2 · λ 0.01/0.01/0.03 · raw 0.75 | 1/3/2 · λ 0.0001/0.01/0.03 · raw 0.73 | 2/4/3 · λ 0.0001/0.01/0.01 · raw 0.61 | 2/4/3 · λ 0.0001/0.0001/0.003 · raw 0.57 |
| Syn²Pre (graded, independent) | 3/3/2 · λ 0.03/0.03/0.01 · raw 0.86 | 3/3/3 · λ 0.03/0.0001/0.001 · raw 0.67 | 3/4/3 · λ 0.0001/0.003/0.003 · raw 0.63 | 3/5/4 · λ 0.0001/0.003/0.001 · raw 0.58 | 4/6/5 · λ 0.0001/0.001/0.003 · raw 0.57 |

### Exp. 1 — pfa: paired differences, accuracy / calibrated log-loss (bold = 95 % CI excludes 0)

| comparison | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| Syn²Pre hard live − Kneser–Ney n-gram | +0.004 / **+0.037** | **+0.017** / **+0.018** | -0.000 / **+0.019** | -0.002 / **+0.007** | **+0.004** / +0.002 |
| Syn²Pre hard live − LSTM | **+0.041** / **-0.033** | +0.004 / **+0.025** | -0.006 / **+0.052** | **-0.007** / **+0.025** | -0.004 / **+0.018** |
| Syn²Pre hard live − Transformer | **+0.182** / **-0.330** | **+0.068** / **-0.132** | -0.002 / **+0.024** | -0.004 / **+0.019** | -0.003 / **+0.017** |

### Exp. 2 — mackey_glass (noise 0.0): one-step NRMSE

| model | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|
| Syn²Pre (independent) | 0.1181 | 0.0596 | 0.0439 | 0.0289 | 0.0193 |
| Syn²Pre (live) | 0.4102 | 0.2645 | 0.4265 | 0.2876 | 0.2453 |
| Syn²Pre-Δ (independent) | 0.1105 | 0.0602 | 0.0442 | 0.0272 | 0.0177 |
| Syn²Pre-Δ (live) | 0.3390 | 0.2663 | 0.3562 | 0.3256 | 0.1782 |
| Gaussian process | 0.0281 | 0.0095 | 0.0064 | 0.0028 | 0.0020 |
| Echo state network | 0.0268 | 0.0071 | 0.0021 | 1.9e-04 | 1.5e-04 |
| NVAR (poly ridge) | 0.0291 | 0.0251 | 0.0244 | 0.0227 | 0.0224 |
| LSTM | 0.0312 | 0.0228 | 0.0155 | 0.0119 | 0.0101 |
| Persistence | 0.8215 | 0.8215 | 0.8215 | 0.8215 | 0.8215 |

### Exp. 2 — mackey_glass (noise 0.05): one-step NRMSE

| model | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|
| Syn²Pre (independent) | 0.1355 | 0.0941 | 0.0826 | 0.0727 | 0.0680 |
| Syn²Pre (live) | 0.3667 | 0.2806 | 0.3336 | 0.1917 | 0.1903 |
| Syn²Pre-Δ (independent) | 0.1350 | 0.1033 | 0.0915 | 0.0786 | 0.0729 |
| Syn²Pre-Δ (live) | 0.2854 | 0.2309 | 0.3726 | 0.2020 | 0.1896 |
| Gaussian process | 0.0719 | 0.0690 | 0.0665 | 0.0638 | 0.0562 |
| Echo state network | 0.0840 | 0.0505 | 0.0343 | 0.0288 | 0.0235 |
| NVAR (poly ridge) | 0.0801 | 0.0737 | 0.0702 | 0.0674 | 0.0664 |
| LSTM | 0.0783 | 0.0693 | 0.0652 | 0.0628 | 0.0607 |
| Persistence | 0.8210 | 0.8210 | 0.8210 | 0.8210 | 0.8210 |

### Exp. 2 — lorenz (noise 0.0): one-step NRMSE / valid prediction time ± 95 % CI half-width (Lyapunov times)

| model | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|
| Syn²Pre (independent) | 0.0968 / 0.9 ±0.2 | 0.0496 / 1.0 ±0.9 | 0.0388 / 1.4 ±0.8 | 0.0230 / 2.0 ±0.2 | 0.0149 / 2.2 ±1.0 |
| Syn²Pre (live) | 0.3819 | 0.4554 | 0.4781 | 0.3837 | 0.3275 |
| Syn²Pre-Δ (independent) | 0.0298 / 1.0 ±0.7 | 0.0148 / 1.2 ±1.2 | 0.0117 / 1.3 ±0.8 | 0.0074 / 1.6 ±0.2 | 0.0050 / 2.0 ±0.8 |
| Syn²Pre-Δ (live) | 0.0733 | 0.0880 | 0.0860 | 0.0817 | 0.0786 |
| Gaussian process | 2.1e-04 / 5.1 ±1.5 | 2.1e-05 / 5.9 ±1.0 | 1.6e-05 / 6.1 ±0.8 | 1.2e-05 / 6.3 ±0.5 | 9.8e-06 / 6.5 ±0.9 |
| Echo state network | 0.0054 / 2.5 ±2.6 | 6.8e-05 / 5.1 ±3.5 | 2.1e-05 / 7.4 ±2.6 | 7.4e-06 / 8.2 ±0.4 | 1.7e-06 / 8.8 ±0.2 |
| NVAR | 2.3e-04 / 5.2 ±1.0 | 8.5e-05 / 5.0 ±1.8 | 8.4e-05 / 5.5 ±1.0 | 7.8e-05 / 5.4 ±0.4 | 7.6e-05 / 5.5 ±0.6 |
| LSTM | 0.0210 / 1.2 ±0.8 | 0.0026 / 2.5 ±1.2 | 0.0015 / 3.4 ±0.9 | 6.9e-04 / 3.8 ±1.0 | 0.0039 / 1.5 ±0.6 |
| Persistence | 0.1157 / 0.0 ±0.0 | 0.1157 / 0.0 ±0.0 | 0.1157 / 0.0 ±0.0 | 0.1157 / 0.0 ±0.0 | 0.1157 / 0.0 ±0.0 |

### Exp. 3 — character-level English, N ≤ 32k: accuracy [95 % CI], bpc and expected calibration error (ECE)

All models: calibrated value (uncalibrated in brackets); λ = validation-tuned interpolation weight with the training unigram. ★ = Syn²Pre order chosen on validation.

| model | N | accuracy [95 % CI] | bpc | ECE | coverage | λ |
|---|---|---|---|---|---|---|
| Kneser–Ney n-gram | 2000 | 0.367 [0.342, 0.392] | 3.44 (3.47) | 0.084 (0.106) | 1.00 | 0.1 |
| LSTM | 2000 | 0.310 [0.287, 0.333] | 3.87 (4.69) | 0.068 (0.293) | 1.00 | 0.5 |
| Transformer | 2000 | 0.222 [0.202, 0.239] | 4.02 (4.11) | 0.055 (0.122) | 1.00 | 0.3 |
| Syn²Pre graded, live, k=2 | 2000 | 0.195 [0.173, 0.214] | 4.41 (12.45) | 0.041 (0.457) | 1.00 | 0.7 |
| Syn²Pre hard, indep, k=2 | 2000 | 0.303 [0.278, 0.328] | 3.82 (7.42) | 0.054 (0.242) | 0.90 | 0.5 |
| Syn²Pre hard, live, k=2 ★ | 2000 | 0.339 [0.312, 0.365] | 3.81 (8.75) | 0.052 (0.332) | 0.90 | 0.5 |
| Syn²Pre graded, live, k=3 | 2000 | 0.152 [0.131, 0.172] | 4.50 (14.63) | 0.021 (0.620) | 1.00 | 0.9 |
| Syn²Pre hard, indep, k=3 | 2000 | 0.276 [0.251, 0.302] | 3.88 (7.19) | 0.022 (0.245) | 0.59 | 0.5 |
| Syn²Pre hard, live, k=3 | 2000 | 0.278 [0.253, 0.304] | 3.90 (7.51) | 0.019 (0.274) | 0.59 | 0.5 |
| Syn²Pre graded, live, k=4 | 2000 | 0.144 [0.123, 0.164] | 4.49 (15.05) | 0.030 (0.664) | 1.00 | 0.9 |
| Syn²Pre hard, indep, k=4 | 2000 | 0.197 [0.176, 0.221] | 4.12 (6.24) | 0.035 (0.186) | 0.34 | 0.5 |
| Syn²Pre hard, live, k=4 | 2000 | 0.198 [0.176, 0.220] | 4.12 (6.33) | 0.039 (0.196) | 0.34 | 0.5 |
| Kneser–Ney n-gram | 8000 | 0.512 [0.482, 0.540] | 2.74 (2.76) | 0.031 (0.054) | 1.00 | 0.1 |
| LSTM | 8000 | 0.457 [0.432, 0.484] | 2.97 (3.01) | 0.049 (0.075) | 1.00 | 0.2 |
| Transformer | 8000 | 0.345 [0.320, 0.368] | 3.44 (3.54) | 0.070 (0.148) | 1.00 | 0.3 |
| Syn²Pre graded, live, k=2 | 8000 | 0.343 [0.316, 0.372] | 3.84 (8.50) | 0.111 (0.282) | 1.00 | 0.7 |
| Syn²Pre hard, indep, k=2 | 8000 | 0.368 [0.345, 0.393] | 3.35 (4.61) | 0.049 (0.153) | 0.95 | 0.3 |
| Syn²Pre hard, live, k=2 | 8000 | 0.463 [0.437, 0.491] | 3.17 (5.89) | 0.104 (0.213) | 0.95 | 0.5 |
| Syn²Pre graded, live, k=3 | 8000 | 0.278 [0.253, 0.307] | 4.11 (11.38) | 0.057 (0.455) | 1.00 | 0.7 |
| Syn²Pre hard, indep, k=3 | 8000 | 0.426 [0.398, 0.455] | 3.17 (5.50) | 0.063 (0.196) | 0.82 | 0.3 |
| Syn²Pre hard, live, k=3 ★ | 8000 | 0.453 [0.424, 0.483] | 3.19 (6.19) | 0.061 (0.235) | 0.82 | 0.3 |
| Syn²Pre graded, live, k=4 | 8000 | 0.225 [0.199, 0.253] | 4.30 (13.05) | 0.057 (0.519) | 1.00 | 0.7 |
| Syn²Pre hard, indep, k=4 | 8000 | 0.380 [0.350, 0.411] | 3.40 (5.64) | 0.053 (0.176) | 0.62 | 0.3 |
| Syn²Pre hard, live, k=4 | 8000 | 0.383 [0.350, 0.414] | 3.43 (5.91) | 0.050 (0.193) | 0.62 | 0.3 |
| Kneser–Ney n-gram | 32000 | 0.588 [0.558, 0.619] | 2.21 (2.21) | 0.066 (0.068) | 1.00 | 0.003 |
| LSTM | 32000 | 0.565 [0.534, 0.592] | 2.31 (2.31) | 0.053 (0.053) | 1.00 | 0.0001 |
| Transformer | 32000 | 0.534 [0.502, 0.564] | 2.60 (2.62) | 0.121 (0.127) | 1.00 | 0.01 |
| Syn²Pre graded, live, k=3 | 32000 | 0.404 [0.372, 0.438] | 3.69 (7.99) | 0.096 (0.286) | 1.00 | 0.3 |
| Syn²Pre hard, indep, k=3 | 32000 | 0.513 [0.481, 0.544] | 2.62 (3.50) | 0.054 (0.096) | 0.92 | 0.1 |
| Syn²Pre hard, live, k=3 ★ | 32000 | 0.539 [0.506, 0.572] | 2.71 (4.47) | 0.037 (0.157) | 0.92 | 0.2 |

### Exp. 3 — paired differences on the same test positions: accuracy [95 % CI] / bpc (bold = CI excludes 0)

| comparison | N=2000 | N=8000 | N=32000 |
|---|---|---|---|
| Syn²Pre ★ − Kneser–Ney n-gram | **-0.028** [-0.041, -0.016] / **+0.37** bpc | **-0.059** [-0.070, -0.044] / **+0.45** bpc | **-0.049** [-0.060, -0.039] / **+0.51** bpc |
| Syn²Pre ★ − LSTM | **+0.028** [+0.006, +0.050] / -0.06 bpc | -0.004 [-0.028, +0.020] / **+0.22** bpc | **-0.026** [-0.042, -0.006] / **+0.40** bpc |
| Syn²Pre ★ − Transformer | **+0.117** [+0.091, +0.148] / **-0.21** bpc | **+0.108** [+0.081, +0.137] / **-0.25** bpc | +0.005 [-0.013, +0.025] / +0.12 bpc |

### Exp. 3 — baselines at larger N (v1 run; Syn²Pre cannot be trained at this size)

| model | N | accuracy | bpc |
|---|---|---|---|
| Kneser–Ney n-gram | 128000 | 0.644 | 1.78 |
| LSTM | 128000 | 0.641 | 1.75 |
| Transformer | 128000 | 0.614 | 1.83 |
| Kneser–Ney n-gram | 391186 | 0.697 | 1.52 |
| LSTM | 391186 | 0.698 | 1.46 |
| Transformer | 391186 | 0.615 | 1.79 |

### Exp. 4a — delayed recall: episodes fully recalled, seen / unseen combinations [95 % Wilson CI]

Neural models: 3 seeds × 300 episodes per cell; Syn²Pre (deterministic): 300 episodes.

| model | T=0 | T=5 | T=20 | T=50 |
|---|---|---|---|---|
| LSTM | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 0.80 [0.78, 0.83] | 1.00 [1.00, 1.00] / 0.47 [0.44, 0.50] | 0.02 [0.01, 0.03] / 0.00 [0.00, 0.00] |
| Transformer | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] / 1.00 [1.00, 1.00] |
| Syn²Pre hard, window 4 | – / – | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] |
| Syn²Pre hard, window 8 | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] | 0.01 [0.01, 0.03] / 0.00 [0.00, 0.01] |
| Syn²Pre hard, window T+4 (spans gap) | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] |
| Syn²Pre graded, window T+4 | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] | 1.00 [0.99, 1.00] / 0.00 [0.00, 0.01] |

### Exp. 4b — counting aⁿbⁿ: episodes fully correct [95 % Wilson CI]

12 test lengths per split; neural models pooled over 3 seeds (36 episodes); Syn²Pre is deterministic, so its 3 runs are identical and count once (12 episodes).

| model | n ≤ 12 | n = 13…24 |
|---|---|---|
| LSTM | 1.00 [0.90, 1.00] | 0.83 [0.68, 0.92] |
| Transformer | 1.00 [0.90, 1.00] | 0.00 [0.00, 0.10] |
| Syn²Pre hard, window 2 | 0.08 [0.01, 0.35] | 0.00 [0.00, 0.24] |
| Syn²Pre hard, window 4 | 0.17 [0.05, 0.45] | 0.00 [0.00, 0.24] |
| Syn²Pre hard, window 8 | 0.33 [0.14, 0.61] | 0.00 [0.00, 0.24] |
| Syn²Pre hard, window 16 | 0.75 [0.47, 0.91] | 0.00 [0.00, 0.24] |
| Syn²Pre hard, window 25 | 1.00 [0.76, 1.00] | 0.00 [0.00, 0.24] |
| Syn²Pre graded, window 8 | 0.33 [0.14, 0.61] | 0.00 [0.00, 0.24] |
| Syn²Pre graded, window 25 | 1.00 [0.76, 1.00] | 0.00 [0.00, 0.24] |

### Exp. 5 — ablation of ψ (learned contrasts) and B2 (transition table); mean of 3 seeds

Parity windows are fixed (order 7 independent, 6 live); λ-calibrated log-losses move by ≤ 0.02 nats except where B2 is removed from live mode.

| task | variant | metric | full | ψ off | B2 off | both off |
|---|---|---|---|---|---|---|
| parity, N=100 | hard, live | accuracy | 0.572 | 0.572 | 0.484 | 0.484 |
| parity, N=100 | hard, indep | accuracy | 0.689 | 0.689 | 0.689 | 0.689 |
| parity, N=100 | graded, live | accuracy | 0.528 | 0.526 | 0.480 | 0.477 |
| parity, N=100 | graded, indep | accuracy | 0.764 | 0.747 | 0.762 | 0.747 |
| parity, N=300 | hard, live | accuracy | 0.829 | 0.829 | 0.484 | 0.484 |
| parity, N=300 | hard, indep | accuracy | 0.878 | 0.878 | 0.878 | 0.878 |
| parity, N=300 | graded, live | accuracy | 0.649 | 0.648 | 0.487 | 0.477 |
| parity, N=300 | graded, indep | accuracy | 0.910 | 0.917 | 0.910 | 0.917 |
| parity, N=1000 | hard, live | accuracy | 0.904 | 0.904 | 0.491 | 0.491 |
| parity, N=1000 | hard, indep | accuracy | 0.921 | 0.921 | 0.921 | 0.921 |
| parity, N=1000 | graded, live | accuracy | 0.774 | 0.774 | 0.494 | 0.490 |
| parity, N=1000 | graded, indep | accuracy | 0.938 | 0.938 | 0.938 | 0.938 |
| Mackey–Glass, N=1000 | indep | NRMSE | 0.044 | 0.044 | 0.044 | 0.044 |
| Mackey–Glass, N=1000 | live | NRMSE | 0.426 | 0.410 | 0.044 | 0.044 |
| Lorenz-63, N=1000 | indep | NRMSE | 0.039 | 0.039 | 0.039 | 0.039 |
| Lorenz-63, N=1000 | live | NRMSE | 0.478 | 0.484 | 0.039 | 0.039 |

### Exp. 6 — infilling: accuracy ± 95 % CI half-width / calibrated log-loss · accuracy at window edges (j = 0, 7) · interior (j = 1…6)

| model | N=300 | N=1000 | N=3000 |
|---|---|---|---|
| Bayes oracle | 0.885 ±0.006 / 0.26 · edge 0.77 · inner 0.92 | 0.881 ±0.007 / 0.27 · edge 0.77 · inner 0.92 | 0.880 ±0.006 / 0.26 · edge 0.76 · inner 0.92 |
| Syn²Pre graded, 5-token window | 0.816 ±0.007 / 0.47 · edge 0.73 · inner 0.85 | 0.830 ±0.007 / 0.39 · edge 0.75 · inner 0.86 | 0.847 ±0.008 / 0.35 · edge 0.74 · inner 0.88 |
| Syn²Pre hard, 5-token window | 0.801 ±0.007 / 0.48 · edge 0.72 · inner 0.83 · cov 0.95 | 0.839 ±0.007 / 0.39 · edge 0.75 · inner 0.87 · cov 0.99 | 0.847 ±0.007 / 0.35 · edge 0.74 · inner 0.88 · cov 1.00 |
| Syn²Pre graded, 8-token window | 0.776 ±0.008 / 0.66 · edge 0.65 · inner 0.82 | 0.824 ±0.008 / 0.51 · edge 0.72 · inner 0.86 | 0.860 ±0.008 / 0.37 · edge 0.73 · inner 0.90 |
| Syn²Pre hard, 8-token window | 0.658 ±0.007 / 0.77 · edge 0.59 · inner 0.68 · cov 0.68 | 0.774 ±0.007 / 0.55 · edge 0.68 · inner 0.80 · cov 0.86 | 0.845 ±0.007 / 0.39 · edge 0.72 · inner 0.89 · cov 0.96 |
| Kneser–Ney + Bayes rule | 0.850 ±0.007 / 0.37 · edge 0.73 · inner 0.89 | 0.864 ±0.007 / 0.32 · edge 0.75 · inner 0.90 | 0.876 ±0.007 / 0.28 · edge 0.75 · inner 0.92 |
| BiLSTM masked model | 0.848 ±0.007 / 0.38 · edge 0.72 · inner 0.89 | 0.867 ±0.007 / 0.31 · edge 0.75 · inner 0.91 | 0.878 ±0.007 / 0.27 · edge 0.76 · inner 0.92 |
| Transformer masked model | 0.830 ±0.007 / 0.44 · edge 0.71 · inner 0.87 | 0.862 ±0.007 / 0.33 · edge 0.75 · inner 0.90 | 0.864 ±0.007 / 0.30 · edge 0.73 · inner 0.91 |

### Exp. 6 — paired accuracy differences (bold = 95 % CI excludes 0)

| comparison | N=300 | N=1000 | N=3000 |
|---|---|---|---|
| Syn²Pre graded 5-token − Kneser–Ney + Bayes rule | **-0.034** [-0.039, -0.028] | **-0.034** [-0.040, -0.029] | **-0.030** [-0.034, -0.025] |
| Syn²Pre graded 5-token − BiLSTM masked model | **-0.032** [-0.039, -0.025] | **-0.036** [-0.042, -0.030] | **-0.031** [-0.037, -0.026] |
| Syn²Pre graded 5-token − Transformer masked model | **-0.014** [-0.021, -0.007] | **-0.031** [-0.038, -0.025] | **-0.018** [-0.024, -0.012] |

### Exp. 7 — timings (one CPU thread, idle machine). Fitted exponent of Syn²Pre training time: text 1.87, real 1.69

| method | N | training time (s) | query (ms / prediction) | stored witnesses |
|---|---|---|---|---|
| Syn²Pre text (order 3) | 1000 | 2.1 | 3.6 | 597 |
| Syn²Pre text (order 3) | 2000 | 7.4 | 7.9 | 1097 |
| Syn²Pre text (order 3) | 4000 | 27.1 | 13.9 | 1741 |
| Syn²Pre text (order 3) | 8000 | 96.1 | 26.1 | 2844 |
| Syn²Pre text (order 3) | 16000 | 366.9 | 69.2 | 4545 |
| Syn²Pre real (4 delays) | 500 | 0.54 | 0.49 | 500 |
| Syn²Pre real (4 delays) | 1000 | 1.60 | 0.74 | 1000 |
| Syn²Pre real (4 delays) | 2000 | 5.17 | 1.17 | 2000 |
| Syn²Pre real (4 delays) | 4000 | 18.23 | 2.07 | 4000 |
| Kneser–Ney (order 5) | 2000 | 0.01 | 0.03 | – |
| Kneser–Ney (order 5) | 8000 | 0.09 | 0.03 | – |
| Kneser–Ney (order 5) | 32000 | 0.09 | 0.04 | – |
| Kneser–Ney (order 5) | 128000 | 0.38 | 0.04 | – |
| Kneser–Ney (order 5) | 391186 | 1.09 | 0.05 | – |
| LSTM (1.08M params) | 391186 | 0.540 s/step × 2300 steps | 0.10 | – |
| Transformer (0.82M params) | 391186 | 0.532 s/step × 1000 steps | 0.06 | – |

### Exp. 8 — tuned, deterministic neural baselines on Exp. 1 (accuracy / calibrated log-loss; mean of 3 seeds)

Config index refers to `CONFIGS` in `exp8_tuning.py` (chosen per seed on validation loss).

| source | model | N | default (Exp. 1) | tuned [± 95 % CI] | chosen configs |
|---|---|---|---|---|---|
| parity | LSTM | 100 | 0.567 / 0.69 | 0.532 ±0.014 / 0.69 | 2/1/5 |
| parity | LSTM | 300 | 0.613 / 0.66 | 0.642 ±0.018 / 0.63 | 4/6/1 |
| parity | LSTM | 1000 | 0.812 / 0.47 | 0.847 ±0.019 / 0.40 | 4/0/4 |
| parity | Transformer | 100 | 0.499 / 0.69 | 0.498 ±0.011 / 0.69 | 0/1/1 |
| parity | Transformer | 300 | 0.590 / 0.65 | 0.707 ±0.014 / 0.56 | 3/2/2 |
| parity | Transformer | 1000 | 0.876 / 0.35 | 0.895 ±0.009 / 0.32 | 4/3/3 |
| pfa | LSTM | 100 | 0.631 / 0.84 | 0.667 ±0.011 / 0.77 | 0/3/1 |
| pfa | LSTM | 300 | 0.693 / 0.65 | 0.704 ±0.010 / 0.63 | 5/5/4 |
| pfa | LSTM | 1000 | 0.712 / 0.59 | 0.722 ±0.010 / 0.58 | 5/0/4 |
| pfa | Transformer | 100 | 0.491 / 1.14 | 0.551 ±0.012 / 1.00 | 0/0/0 |
| pfa | Transformer | 300 | 0.629 / 0.80 | 0.661 ±0.010 / 0.72 | 4/5/4 |
| pfa | Transformer | 1000 | 0.708 / 0.62 | 0.712 ±0.011 / 0.60 | 5/5/2 |

### Exp. 8 — paired differences Syn²Pre − tuned network (bold = 95 % CI excludes 0)

| source | comparison | N | accuracy | calibrated log-loss |
|---|---|---|---|---|
| parity | Syn²Pre (graded, independent) − tuned LSTM | 100 | **+0.232** [+0.215, +0.249] | **-0.202** |
| parity | Syn²Pre (hard, live) − tuned LSTM | 100 | **+0.158** [+0.139, +0.177] | **-0.185** |
| parity | Syn²Pre (graded, independent) − tuned LSTM | 300 | **+0.269** [+0.254, +0.286] | **-0.339** |
| parity | Syn²Pre (hard, live) − tuned LSTM | 300 | **+0.235** [+0.221, +0.249] | **-0.326** |
| parity | Syn²Pre (graded, independent) − tuned LSTM | 1000 | **+0.090** [+0.078, +0.106] | **-0.138** |
| parity | Syn²Pre (hard, live) − tuned LSTM | 1000 | **+0.064** [+0.053, +0.075] | **-0.097** |
| parity | Syn²Pre (graded, independent) − tuned Transformer | 100 | **+0.266** [+0.245, +0.284] | **-0.203** |
| parity | Syn²Pre (hard, live) − tuned Transformer | 100 | **+0.192** [+0.172, +0.209] | **-0.186** |
| parity | Syn²Pre (graded, independent) − tuned Transformer | 300 | **+0.204** [+0.191, +0.219] | **-0.270** |
| parity | Syn²Pre (hard, live) − tuned Transformer | 300 | **+0.170** [+0.158, +0.183] | **-0.257** |
| parity | Syn²Pre (graded, independent) − tuned Transformer | 1000 | **+0.043** [+0.033, +0.051] | **-0.056** |
| parity | Syn²Pre (hard, live) − tuned Transformer | 1000 | +0.017 [-0.004, +0.033] | -0.015 |
| pfa | Syn²Pre (graded, independent) − tuned LSTM | 100 | **+0.011** [+0.004, +0.019] | **+0.028** |
| pfa | Syn²Pre (hard, live) − tuned LSTM | 100 | **+0.006** [+0.000, +0.012] | **+0.038** |
| pfa | Syn²Pre (graded, independent) − tuned LSTM | 300 | **-0.009** [-0.015, -0.002] | **+0.026** |
| pfa | Syn²Pre (hard, live) − tuned LSTM | 300 | **-0.007** [-0.014, -0.000] | **+0.041** |
| pfa | Syn²Pre (graded, independent) − tuned LSTM | 1000 | **-0.016** [-0.022, -0.010] | **+0.048** |
| pfa | Syn²Pre (hard, live) − tuned LSTM | 1000 | **-0.015** [-0.022, -0.009] | **+0.056** |
| pfa | Syn²Pre (graded, independent) − tuned Transformer | 100 | **+0.127** [+0.118, +0.138] | **-0.201** |
| pfa | Syn²Pre (hard, live) − tuned Transformer | 100 | **+0.122** [+0.114, +0.131] | **-0.191** |
| pfa | Syn²Pre (graded, independent) − tuned Transformer | 300 | **+0.034** [+0.026, +0.043] | **-0.067** |
| pfa | Syn²Pre (hard, live) − tuned Transformer | 300 | **+0.036** [+0.028, +0.045] | **-0.052** |
| pfa | Syn²Pre (graded, independent) − tuned Transformer | 1000 | **-0.006** [-0.010, -0.001] | **+0.028** |
| pfa | Syn²Pre (hard, live) − tuned Transformer | 1000 | **-0.006** [-0.010, -0.001] | **+0.036** |

<!-- /TABLES -->

# Appendix C — Revision notes

A first version of this report was revised after a critical review of its own workflow. The changes, and their effect on the conclusions:

| issue in v1 | correction in this version | effect |
|---|---|---|
| Log-loss used a fixed 10⁻⁴ uniform floor, so Syn²Pre's unsmoothed probabilities were penalised by an arbitrary constant | every model gets the same validation-tuned interpolation (§2.3); uncalibrated values kept in Appendix B | Syn²Pre goes from worst to best calibrated at small N on parity; on text from "worse than uniform" (4.5–8.8 bpc) to 2.7–3.8 bpc |
| All Syn²Pre variants shared the window order picked for the live mode | each variant picks its own order on validation | "independent mode near chance" and "graded mode needs 10× more data" were artifacts; graded independent is the best variant |
| Text: Syn²Pre's order picked on the test set | picked on validation | small change (8k: order 3 instead of 2) |
| Chaos: Syn²Pre predicted absolute values while GP/NVAR/LSTM predicted increments; NVAR selected on free runs, others on one-step error | Syn²Pre-Δ added; consistent selection rule for all tuned models | Lorenz one-step error 3× better; free-run horizon and overall ranking unchanged |
| Claimed strengths of the design (bidirectional queries) were not tested | Experiment 6 (infilling) | native completion works but is 1.4–3.6 points below dedicated models |
| The role of ψ and B2 was explained but not measured | Experiment 5 (ablation) | ψ has no measurable effect; B2 is the only active mechanism, positive on symbols, negative on flows |
| The wrapper was assumed, not shown, to behave like the console | `verify_wrapper.py` against the real console controller | maximum difference 0.0 on 960 predictions |
| Neural baselines of Exp. 1 used one fixed configuration and were not bit-reproducible | Experiment 8: 8 configurations per model, deterministic training | parity wins hold (+4 to +27 points); on the stochastic automaton a tuned LSTM is ~1 point better from N = 300 |
| Timings measured on an overloaded machine | Experiment 7, one thread per method on an idle machine | see §3.8 |
| After several revisions, numbers in the text could disagree with the regenerated results | `audit_report.py` (all main-text tables) and a manual check of the prose | tables: 0 of 237 numbers inconsistent; prose: 15 stale or over-general statements corrected |
| No uncertainty quantification | paired block-bootstrap CIs (Exp. 1, 3), t-intervals (Exp. 2), Wilson intervals (Exp. 4) | "Syn²Pre 53.9 % vs Transformer 53.4 %" type comparisons are now tested rather than ranked |

The qualitative picture (excellent on small finite-state symbolic data, weak on flows, limited on text, structurally unable to handle long-range dependencies) is unchanged. The revisions strengthened the first point, corrected several secondary claims, and added three new findings: native infilling is less accurate than dedicated models; the contrast plasticity ψ has no measurable effect; and on the stochastic automaton a tuned LSTM is marginally better than Syn²Pre from 300 tokens, while the parity wins survive tuning.
