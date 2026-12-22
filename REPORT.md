# Syn²Pre against strong reference sequence learners: completion quality, attention and efficiency on a CPU-only laptop

*Advanced Machine Learning — course project.*

## Abstract

Syn²Pre (Core 3 LF3) is an experimental learning machine. Instead of an optimised parametric model, it stores a finite relation of observed "witnesses" with counts and learned local contrasts, and couples this with a sparse table of transitions between witnesses. We first explain, from its source code, how it learns and infers. In standard terms it is an online, single-pass, adaptive-bandwidth kernel memory over fixed-order windows, and its inference law is a softmax attention over the stored windows, although the distribution never calls it that.

We then benchmark it against strong reference sequence learners, both modern and classical (Kneser–Ney n-grams, LSTMs, Transformers, echo state networks, next-generation reservoir computing and Gaussian processes) on four families of sequences and four completion tasks. We study it with and without its attention mechanism (soft, exact-match, top-1 or no attention, each with the temporal B2 attention on or off), and measure accuracy, latency, memory and feasibility on a CPU-only laptop. Every model gets the same validation-tuned calibration, and differences are tested with paired block-bootstrap confidence intervals.

Attention is what learns: without it Syn²Pre only reproduces symbol frequencies. Soft attention is its best mode while data are scarce, and the temporal B2 attention mostly overrides it and lowers accuracy; mixing B2 with B1 instead of letting it replace B1 removes that harm. On a deterministic finite-state rule with little data, soft-attention Syn²Pre is the most accurate method (76 % against 50–57 % after 100 tokens of a sparse-parity recurrence), a lead that survives hyper-parameter tuning of the neural baselines. With B2 off it also generalises delayed recall to held-out symbol combinations at every gap, overturning an earlier conclusion that held only with B2 on. On chaotic real-valued series it is 10–1000× less accurate than reservoir computing and Gaussian processes, and on English text it stays 2–6 points below Kneser–Ney at every size. Counting beyond the training lengths is out of reach.

On efficiency, most of the reference implementation's cost turns out to be overhead. A re-implementation that gives the same answers (bit-identical or within 10⁻¹³) is 3–80× faster and trains Syn²Pre on the full 391k-character corpus in 2.1 hours on one laptop core, against an estimated 40 hours. Without the inert contrast plasticity, exact-match training takes under a second. Its latency is then comparable to an LSTM's, and it needs 15 MB of memory against 290–590 MB for the neural models.

Finally, following the project feedback, a focused experiment asks what the second side of a gap adds. On hourly household electricity demand, seeing two hours after the target as well as two before lowers LF3's error by about a quarter to a third against two past hours, and one frozen LF3 state answers forward and two-sided queries alike. It beats a nearest-neighbour search through the same training windows, but last-value or linear-interpolation rules, k-nearest neighbours and ridge regression are more accurate.

# Executive summary

**The machine.** Syn²Pre stores every distinct observation it sees (a "witness") with a count. It answers a query, i.e. an observation with missing parts, by a softmax-weighted average of the stored witnesses: attention over its own memory. A second table (B2) counts transitions between consecutive witnesses, a temporal attention that gives a live sequence one extra step of context. In standard terms it is an **online, single-pass, count-based kernel memory over fixed-order windows**.

**The study.** We compared it with Kneser–Ney n-grams, LSTMs, Transformers, echo state networks, NVAR and Gaussian processes on eleven experiments. We re-ran every experiment in eight attention variants and measured latency, memory and feasibility on the laptop it was given: 8 cores, 16 GB, no GPU.
- All models saw the same data, were tuned on the same validation sets and had their probabilities calibrated in the same way.
- Differences are tested with 95 % confidence intervals; numbers are checked automatically against the result files.
- Syn²Pre was driven exactly as its own console drives it (verified: zero difference on 960 predictions). The optimized engine gives the same answers as the original in every condition.
- **The Syn²Pre distribution was never modified** (checksums verified). The ablations, the faster engine and the B2 fix are our own code, kept outside it (§2.11).

| # | question | Syn²Pre | best competitor | outcome |
|---|---|---|---|---|
| 1, 8 | deterministic finite-state rule (sparse parity), 100–300 tokens | **76 % / 91 %** accuracy | tuned Transformer 50 % / 71 %; Kneser–Ney 53 % / 82 % | **clear strength**, robust to tuning |
| 1, 8 | noisy finite-state automaton, 100–1000 tokens | 67–71 % | tuned LSTM, about 1 point better from 300 tokens | on par |
| 2 | chaotic real-valued series (Mackey–Glass, Lorenz) | Lorenz one-step error 0.005; forecast valid ≈ 2 Lyapunov times | echo state network: 1.7·10⁻⁶; 8.8 Lyapunov times | **weakness** (10–1000× worse) |
| 3 | character-level English | 67.1 % accuracy, 1.9 bits/char on the full 391k corpus | Transformer, Kneser–Ney, LSTM: 70 %, 1.5 bits/char | 2.6–3.0 points below |
| 4 | long-range memory | delayed recall: 100 % on held-out combinations with soft attention and B2 off (0 % with B2 on); counting: 0 % beyond the training lengths | Transformer 100 % recall; LSTM 83 % on longer strings | **recall: generalises; counting: fails** |
| A | attention on/off (all experiments) | without attention: symbol frequencies only; soft attention best while data are scarce; B2 on overrides B1 attention | — | the softmax over memory is what learns |
| 5 | ablation of the learned contrasts ψ | no measurable effect | — | ψ can be removed |
| 6 | filling a gap anywhere in a window | 82–86 %, with no retraining | masked models / KN + Bayes rule: 85–88 % | convenience, not an advantage |
| E | efficiency on the laptop CPU | same answers 3–80× faster; full corpus in 2.1 h; 0.03–0.8 ms per prediction; 15 MB | Kneser–Ney 0.09 ms, LSTM 0.4 ms / 290 MB, Transformer 3.9 ms / 590 MB | **feasible and light** |
| 11 | what the second side adds (feedback experiment): masks A (past), B (both sides), C (short past) on the same target | bits: 100 % on B once the pair alignment is unambiguous; electricity: B lowers LF3's error by 26–30 % at N = 1000; one frozen state answers all masks; unchanged when validation chooses the window | last value / linear interpolation, k-NN, ridge: 0.300 kW on B against LF3's 0.346 | **the second side helps every method; LF3 beats 1-NN, not the simple rules** |
| F | fixing B2: mixing it with B1 instead of replacing B1 (Exp. 10) | parity: 15–26 points above the original B2, back to the B2-off level; noisy Mackey–Glass: 10–22 % lower error than B2 off | — | **B2 can be fixed with one line** |

**When to use Syn²Pre.** Small symbolic data sets, especially deterministic rules and non-smooth ones such as parity, where a few hundred observations must be used immediately and every answer must be traceable. Use soft attention with B2 off. It needs no training loop and no tuning, runs comfortably on a laptop CPU, and one learned relation answers questions in any direction.

**When not to use it.**
- Continuous signals: reservoir computing and Gaussian processes are orders of magnitude more accurate, and B2 makes forecasts worse.
- Large, high-entropy data such as text: n-grams, LSTMs and Transformers remain more accurate, even though Syn²Pre can now be trained on such data.
- Any dependency longer than its window, or generalisation to unseen lengths.
- Applications that need calibrated probabilities out of the box: raw outputs need external smoothing.

# Introduction

The task of this project, as agreed with the professor, is to benchmark Syn²Pre (Core 3 LF3) against state-of-the-art baselines across diverse sequence types and completion tasks that represent challenging machine-learning problems. Beyond completion quality, it asks for the practical efficiency and optimization potential of Syn²Pre under strict resource constraints: a laptop without a dedicated GPU or other hardware acceleration, which gives a realistic, CPU-bound picture of the trade-offs among accuracy, latency and feasibility. Finally, it asks how the attention mechanism is implemented in Syn²Pre, and how the machine behaves with and without it.

The machine is distributed as a Python reference implementation (folder `Syn2Pre_Core3_LF3/`), with a web console, an "observation language" and a large set of historical documents. The authors describe it with their own terminology (bipolar OS, CoreISA, B1/B2 dyad, actuality, identification φ, differentiation ψ). A first contribution of this report is to translate that design into standard machine-learning terms (Part 1), including where its attention mechanism lies (§1.7), which makes its inductive bias clear.

The experimental study is **organised by the kind of sequence**, not by dataset. We expect Syn²Pre's behaviour to depend on three properties of the sequence:
- **symbolic vs continuous** values;
- **short vs long** memory needed to predict the next element;
- **small vs large** amount of available data.

We therefore chose four problems that move from the most to the least favourable combination (Part 3). Each problem includes a sweep (training size or dependency length), so the figures show *where* each method wins rather than a single number. Further analyses complete the picture:
- an **ablation** of the machine's two adaptive mechanisms, ψ and B2 (Experiment 5);
- a test of its **bidirectional completion** ability, filling in a missing token anywhere in a window (Experiment 6);
- **clean timings** of the reference implementation (Experiment 7);
- a robustness check against **tuned, deterministic neural baselines** (Experiment 8);
- the neural text baselines retrained **without a time cap** (Experiment 9);
- a re-run of every experiment **with and without attention** (Part 4), and a tested **fix for B2** (Experiment 10, §4.6);
- an **efficiency study** on the laptop CPU, with an optimized engine that gives the same answers (Part 5);
- a focused experiment requested in the project feedback: **what does the second side of a gap add**, on a controlled bit sequence and on real hourly electricity demand, with acquisition and use timed separately (Experiment 11, §3.11).

§2.12 states the scope of the comparison: the baselines are strong reference methods under the same budget, not reproductions of published state-of-the-art results.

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

With exact symbolic windows this is precisely an **order-(k+1) Markov model built from order-k windows**: B2 adds exactly one extra step of context, as the authors note in `CORE03_README.md`. In our experiments this means that a live relation with window k performs like an independent relation with window k+1 (§3.1): B2 saves one window step, but adds no accuracy beyond it. The authors' verification suite shows this on a noisy `x_t = x_{t−1} ⊕ x_{t−2}` stream: an order-1 relation gets 44–56 % independently and 91–94 % live. We reproduced 43.8 % → 92.0 % with our own wrapper (§2.8). Independent probes (`execute`, `:test`) never use B2 and never change the state.

## 1.5 Complexity (measured)

- B1 stores every **distinct** window. On real-valued data every window is distinct, so the memory is the whole training set.
- Each acquisition rebuilds the instruction (`np.vstack`), resizes the contrast matrix and recomputes the response over all witnesses, so **training costs O(N²·d)**. Measured on an idle machine with one thread (§3.8): 2 000 real windows take 5 s and 16 000 text characters 6 minutes, with a fitted exponent of 1.7–1.9. Beyond roughly 10⁴ distinct witnesses it is impractical.
- A query costs O(N·d) plus a Python pass over the B2 dictionary: 1–70 ms in our measurements, against 0.03–0.1 ms for the baselines.
- Most of this cost is implementation overhead: an engine that gives the same answers is 3–80× faster (§5.1).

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
- **Quadratic training and linear query cost** in the reference implementation (Part 5 shows how much of this cost can be removed).
- The live B2 path assumes **exact recurrences**. On continuous data the actuality collapses onto one stored witness and locks the forecast onto the training trajectory (§3.4).
- It never feeds its own predictions back (the console states "Predictions never feed themselves back"), so multi-step forecasting must be done outside the machine.

## 1.7 Where the attention is

The distribution never uses the word "attention": it does not occur in its code, documentation or manual. Its inference law, however, is attention in all but name. Written side by side:

```
Transformer attention:  a_b = softmax_b( q·k_b / √d ),                     output = Σ_b a_b v_b
Syn²Pre B1:             a_b = softmax_b( log m_b + Σ_{j observed} [ h_bj − ½ e^(−h_bj/2) (Y_bj − x_j)² / (σ_j² ρ) ] ),
                                                                            output = Σ_b a_b Y_b
```

| attention concept | in Syn²Pre | code |
|---|---|---|
| query | the partial observation x: its observed coordinates | `observe(...)`, `coupled.execute` |
| keys | the stored witnesses, restricted to the observed coordinates | `I.Y[:, mask]` |
| values | the whole witness rows, so missing coordinates are read off them | `field.realize` |
| score | negative scaled squared distance (not a dot product), plus the log-count prior | `coupled.psi` |
| temperature | set automatically by the local witness spacing ρ (distinction radius) | `distinction_radius` |
| learned per-dimension sharpness | the contrasts h_bj (ψ plasticity) | `contrast1` |
| masked / hard attention | hard mode admits only exact matches | `hard=True` |
| argmax (top-1) attention | the console's `readout=map` reads the single most-attended witness | `map_plus` |
| recurrent / temporal attention | B2: the previous actuality, weighted by transition counts, attends over the next witness | `reflect2` |

Two differences from Transformer attention matter for the results. First, the keys are the **stored training examples themselves**, not learned projections: Syn²Pre attends over its memory, like a kernel regressor or a nearest-neighbour model, and there is no learned query/key space. Second, the score is a **distance on raw coordinates**, so for symbols it counts mismatching positions: every position matters equally until the contrasts ψ change that (§3.6 showed that they hardly do).

We therefore define five attention conditions, used throughout Part 4:

| condition | what Syn²Pre does | console equivalent |
|---|---|---|
| **soft** | graded softmax over all witnesses | `hard=false` |
| **exact-match** | softmax restricted to witnesses that match every observed coordinate | `hard=true` (symbolic default) |
| **top-1** | soft attention, read out at its single most-attended witness | `hard=false readout=map` |
| **none** | no query at all: every input coordinate is masked, weights are the witness counts (a prior) | a query of all `?` |
| **B2 on / off** | temporal attention over transitions on (live mode) or off (independent probes) | `:freeze` + `?` vs explicit windows |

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

- **Sequence experiments (Exp. 1 and 3).** Consecutive positions are correlated, so we use a **moving-block bootstrap** over test positions (block length 50, 300–2000 resamples), pooled over the 3 seeds in Exp. 1. Comparisons between Syn²Pre and a baseline are **paired**: the per-position difference is bootstrapped on identical positions. A difference is called significant when its 95 % interval excludes 0.
- **Exp. 2.** Mean and 95 % t-interval over the 3 seeds (geometric mean for errors).
- **Exp. 4.** 95 % Wilson intervals on episode counts.

## 2.6 Data splits and seeds

Every method sees exactly the same training, validation and test streams. All models are scored on the same positions: from position 9 in Exp. 1 (the largest Syn²Pre window) and from position 8 in Exp. 3. Experiments 1, 2 and 4 use 3 seeds (different data and initialisation); Experiment 3 uses one fixed corpus split. Syn²Pre is deterministic. (In Part 3, Syn²Pre's recall results used seed 0 only; the Part 4 re-run uses all 3 seeds.)

## 2.7 Compute

Everything ran on one laptop (HP Pavilion 15): AMD Ryzen 7 5825U (Zen 3, 8 cores / 16 threads, up to 4.5 GHz, AVX2, 16 MB L3), 16 GB of RAM, no GPU or other accelerator (the integrated Radeon graphics were not used), Linux Mint 22.3. Software: Python 3.12, NumPy 2.5, PyTorch 2.14 (CPU), scikit-learn 1.9. This caps the neural models at about 1M parameters. To use the machine fully without distorting the measurements:
- independent jobs run in parallel processes, at most one per hardware thread (15 workers, one thread left for the system), each with BLAS and PyTorch limited to one thread to avoid oversubscription;
- latency and memory are measured one method at a time, in a fresh process, on an otherwise idle machine on mains power (§5.3).

Run times quoted in §3.1–3.5 were measured while many jobs shared the CPU; clean single-thread timings are in §3.8 (reference implementation) and Part 5 (optimized engine). The first round of experiments took about 6 hours of wall-clock time, the revisions another 4, and the attention ablation with the optimized engine 2.1 hours.

## 2.8 Validity checks performed

1. **Reproduction of the authors' result.** Our wrapper reproduces the verification suite's live-vs-independent result on the noisy XOR recurrence: 43.8 % → 92.0 %, identical to `lf3_evidence/actuality_verification.json`.
2. **Integrity of the distribution.** `sha256sum -c CORE3_LF3_SHA256SUMS` passes. The only file touched is `lf3_evidence/actuality_verification.json`, which the authors' own `verify_lf3.py` rewrites deterministically.
3. **Neural training sanity.** A first version stopped after about 16 gradient steps on small data. It was replaced by step-based early stopping with a minimum number of steps before any result was recorded.
4. **Equivalence with the real console.** `experiments/verify_wrapper.py` runs identical sessions through the machine's own console controller (`Controller(Syn2Lab(...)).control(line)`, the object behind the web console and the authors' batch scripts) and through our wrapper.
    - Cases: symbolic `:sequence` in hard and graded mode, live (`:freeze` + bare `?`) and independent (explicit `x1 … xk ?` probes); a real-valued `:sequence`, live and independent; and the windows API used for the delay-embedded and 3-D relations, against the sequence API.
    - On all 960 compared predictions (768 of them against the console itself) the maximum absolute difference is **0.0**: every Syn²Pre number in this report is exactly what the console would answer.
5. **Determinism.** Syn²Pre is deterministic. Re-running the text baselines reproduced every v1 number exactly. The tuned neural baselines of Experiment 8 run in deterministic mode (one thread, deterministic kernels, no wall-clock budget); two independent runs of the same job gave **bit-identical** predictions.
6. **The negative live-mode result on continuous data** (§3.4) was checked on a clean quasi-periodic sine, to rule out a wrapper bug: NRMSE rises from 0.027 (independent) to 0.075 (live), with the actuality collapsing to a single witness of weight ≈ 1.
7. **Equivalence of the optimized engine.** `experiments/verify_fastsyn.py` compares the optimized engine of §5.1 with the original code in every attention condition, live and independent, on symbolic, text, real-valued and infilling cases: same coverage and same top-1 prediction everywhere, bit-identical outputs for real-valued data and for exact-match and top-1 answers, and differences of at most 10⁻¹³ elsewhere. The surprising recall result of §4.4 was confirmed directly with the original code.
8. **Fairness revisions.** A first version of this study had three methodological weaknesses, all corrected here (details in Appendix C):
    - an arbitrary probability floor in the log-loss;
    - a single window order shared by all Syn²Pre variants;
    - absolute rather than incremental targets for Syn²Pre on flows, with inconsistent hyper-parameter selection.

## 2.9 Fairness summary

| experiment | tuned on validation | advantages given to the baselines | advantages given to Syn²Pre | remaining asymmetry |
|---|---|---|---|---|
| 1 finite-state | Syn²Pre: window order per variant; KN: order; nets: early stopping (Exp. 8: also 8 configurations each); all: λ | many epochs with early stopping; in Exp. 8 a hyper-parameter search | its window order is tuned per variant | small neural models (≤ 105k params in Exp. 1, up to 400k in Exp. 8) |
| 2 chaos | Syn²Pre: order, Δ target; ESN: 18 configs; NVAR: ridge; same rule for all | ESN sees the full-resolution Mackey–Glass series | Δ parametrisation tried for Syn²Pre only | GP and LSTM use one fixed configuration |
| 3 text | Syn²Pre: order; KN: order; nets: early stopping; all: λ | baselines also trained at 128k and 391k | — | nets capped at 25 min of CPU; in Part 3 Syn²Pre capped at 32k by the reference implementation's cost (Part 4 reaches 391k with the optimized engine) |
| 4 long range | nets: early stopping | loss only on scored positions | windows up to the oracle size that spans the gap | Syn²Pre episodes padded with start symbols (adapter choice) |
| 6 infilling | Syn²Pre: none (fixed widths, both reported); KN: order; nets: early stopping; all: λ | masked models trained specifically for infilling | two window widths reported | KN uses the forward model plus Bayes rule |
| 7 timing | — | — | — | one CPU thread for every method |

## 2.10 Attention conditions and the optimized engine

Part 4 re-runs every experiment in the eight attention variants of §1.7: soft, exact-match, top-1 or no attention, each with B2 on or off (exact-match is omitted for real-valued data, where an unseen window never matches exactly). Each variant chooses its own window order on validation; data, splits, seeds and scored positions are those of Part 3, and the baselines' saved predictions are reused. These runs use the optimized engine (§5.1), which gives the same answers as the original, so that all 144 jobs, including the full 391k-character corpus, fit in 2.1 hours.

## 2.11 What was and was not modified in Syn²Pre

**The Syn²Pre distribution itself was never modified.** No file in `Syn2Pre_Core3_LF3/` was edited at any point: `sha256sum -c CORE3_LF3_SHA256SUMS` passes after all runs, and the folder is unchanged since the first commit of this project's repository. (The authors' own `verify_lf3.py` regenerates `lf3_evidence/actuality_verification.json` with the same content.) Everything else is our own code, kept outside the distribution:

| what we did | where | how it touches Syn²Pre |
|---|---|---|
| Drive the machine | `experiments/syn2pre_wrapper.py` | imports the unmodified package and calls it exactly as its console does (identical answers, §2.8) |
| Switch off ψ or B2 (Experiment 5) | `experiments/exp5_ablation.py` | replaces three functions **in memory only**, inside that experiment's own process; no file changes |
| Run it faster (Parts 4–5) | `experiments/fastsyn.py` | a **separate re-implementation** of the same computations, verified to give the same answers as the original (§2.8, §5.1) |
| Train without ψ (§5.2) | option of `fastsyn.py` | skips the ψ update in our engine; exact-match answers stay identical |
| Mix B2 instead of replacing (Experiment 10, §4.6) | one line in `fastsyn.py` | a proposed **change to the method**, tested only in our engine; with the option unset the engine reproduces the reference |

So every result described as the reference or original implementation comes from the authors' code as distributed. Every result from the optimized engine is either verified to be equivalent to it or explicitly presented as a change (training without ψ, B2 mixing).

## 2.12 Scope of the claim

The project feedback pointed out that a claim of a state-of-the-art comparison needs, for each task, a published method reproduced with its published settings. This study does not make that claim in its strict sense. Its baselines are **strong, standard reference methods** of the main families, which are the methods a practitioner would try first on each kind of sequence:

- the interpolated Kneser–Ney n-gram;
- LSTM and Transformer networks;
- echo state networks;
- NVAR, the next-generation reservoir computing of Gauthier et al. (2021), with its published delay structure;
- Gaussian processes.

All of them were implemented by us, tuned on validation within the same CPU budget, and calibrated in the same way (§2.2–2.3). They were not reproductions of a specific paper's results on the same data. Where this report says "state of the art", it means these families and this protocol. A narrower benchmark, against reference methods under the same budget, is what the evidence supports. Experiment 11 (§3.11) follows the feedback's narrower design exactly.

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
- Syn²Pre is run with orders 2, 3 and 4 at N ≤ 8k, and order 3 at 32k. Larger N was not feasible with the reference implementation because of its O(N²) training; with the optimized engine of §5.1, Part 4 trains it up to the full corpus (§4.3).
- The order reported as "Syn²Pre ★" is chosen on **validation** calibrated log-loss.
- The baselines are run at every N; at N ≤ 32k their predictions are saved for the paired comparison.

![Experiment 3. Top-1 next-character accuracy (left) and bits per character (right) against training size. Bands: 95 % block-bootstrap CIs. Syn²Pre (order chosen on validation) could not be trained beyond 32k characters; its uncalibrated bpc is shown dotted.](figures/exp3_text.png)

| N chars | 2k | 8k | 32k | 128k | 391k |
|---|---|---|---|---|---|
| Syn²Pre ★: accuracy / calibrated bpc | 0.339 / 3.81 | 0.453 / 3.19 | 0.539 / 2.71 | (§4.3) | (§4.3) |
| Kneser–Ney: accuracy / bpc | **0.367** / **3.44** | **0.512** / **2.74** | **0.588** / **2.21** | **0.644** / 1.78 | 0.697 / 1.52 |
| LSTM: accuracy / bpc | 0.310 / 3.87 | 0.457 / 2.97 | 0.565 / 2.31 | 0.641 / **1.75** | **0.698** / **1.46** |
| Transformer: accuracy / bpc | 0.222 / 4.02 | 0.345 / 3.44 | 0.534 / 2.60 | 0.614 / 1.83 | 0.615 / 1.79 |

All models at N ≤ 32k are calibrated with the same validation-tuned unigram interpolation. The baselines' values at 128k and 391k are uncalibrated.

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
- **Scaling was the real limit of the reference implementation.** Training Syn²Pre on 32k characters took 1.3 h (order 3), all in Python/NumPy with O(N²) cost, against seconds for Kneser–Ney on 391k characters and 26 minutes for the LSTM. The optimized engine (Part 5) removes this limit, and Part 4 compares Syn²Pre at 128k and 391k as well (§4.3).
- **Transformer note.** It plateaus at 1.79 bpc on the full data because of the CPU time budget (25 min): at this scale it is under-trained relative to the LSTM. Experiment 9 (§3.10) retrains it without the cap: 70.1 % and 1.45 bpc on the full corpus, the best of all models.

<div class="verdict">

**Verdict.** On natural text Syn²Pre behaves like a calibratable but unsmoothed n-gram model. At tiny data sizes it matches or beats the neural models; it always stays below Kneser–Ney. In its reference implementation it cannot scale beyond a few tens of thousands of characters; the optimized engine removes that limit (§4.3, Part 5).

</div>

## 3.4 Mechanism of the live-mode failure on continuous data

On exact symbolic data, the previous actuality is a one-hot vector on the witness that actually occurred. B2 then gives the empirical distribution of its successors, which is exactly an extra step of Markov context.

On continuous data no window is ever repeated:
1. The previous actuality is a kernel distribution, and after a few live steps it collapses to essentially one stored witness (weight ≈ 1 in our trace).
2. B2 then replaces the current kernel evidence with the recorded successor of that single witness. The `if dst.sum(): a = dst` step in `coupled.execute` substitutes the evidence rather than mixing with it.
3. The forecast is therefore **locked onto the training trajectory** that happened to be closest one step ago.

In a chaotic system nearby trajectories diverge, so this lock costs accuracy even on a clean sine wave. The same substitution explains why the *graded live* variant is the weakest Syn²Pre variant on parity (§3.1). This is a design limit of the dyad: it assumes exact recurrence, not similarity.

## 3.5 Experiment 4 — long-range dependencies

**Task A — delayed recall.** Each episode is `^ s1 s2 s3 . . . (T fillers) : s1 s2 s3 $`, where s_i come from 4 data symbols; the model must reproduce the three symbols after `:`. Gap T ∈ {0, 5, 20, 50}. There are 1000 training episodes, and the 16 combinations with s1 = s3 never appear in training. The test uses 300 episodes of seen combinations and 300 of held-out ones.

**Task B — counting aⁿbⁿ.** Episodes are `^ aⁿ bⁿ $`; every token after the first `b` is determined by n. Training uses 1000 episodes with n ≤ 12. The test uses n = 1…12 (in distribution) and n = 13…24 (extrapolation).

**Protocol.** Syn²Pre episodes are left-padded with start symbols, so that every position has a full window. Windows w ∈ {4, 8, T+4} (recall) and w ∈ {2, 4, 8, 16, 25} (counting); w = T+4 is the smallest window that spans the gap. In this section Syn²Pre is evaluated in the live mode (B2 on) only; the full ablation is in §4.4.

![Experiment 4. Left: fraction of recall episodes fully reproduced, for each model and gap T, on seen and held-out symbol combinations. Right: counting aⁿbⁿ, episodes fully correct within the training lengths (solid) and on longer strings (faded). 95 % Wilson intervals are given in Appendix B.](figures/exp4_long_range.png)

**Delayed recall.**

- With a window shorter than the gap, Syn²Pre is at chance by construction. Window 8 still succeeds at T = 5, because the recalled symbol is 9 steps back and the live B2 adds that ninth step.
- With a window that **spans** the gap (w = T+4), Syn²Pre in the live mode recalls 100 % of the combinations it has seen and **0 % of held-out combinations** (95 % CI [0, 0.013] on 300 episodes), at every T and with both hard and graded inference. **This conclusion holds only with B2 on:** §4.4 shows that with B2 off, soft attention recalls 100 % of the held-out combinations.
- The wider window is also very expensive with the reference implementation: T = 20 took 53 min, and T = 50 about 4 hours of single-core compute per configuration (14 873 s hard, 14 269 s graded), against 12–37 min for the neural models. The optimized engine cuts these times (Part 5).
- The **Transformer** solves every gap, including held-out combinations (100 %), because attention implements content-based copying.
- The **LSTM** generalises partially: 80 % → 47 % of held-out combinations as T grows from 5 to 20, and it collapses at T = 50 (about chance even on seen combinations).

**Counting aⁿbⁿ.**

- Syn²Pre's in-distribution accuracy rises with the window: 8 % → 17 % → 33 % → 75 % → 100 % for w = 2, 4, 8, 16, 25. It needs to see the *whole string* to count. Extrapolation is **0 % for every window** (95 % CI [0, 0.24] on 12 lengths), because longer strings contain unseen windows.
- The **LSTM** learns a counter: 100 % in distribution and 83 % [68, 92] on longer strings, the classic result of Gers & Schmidhuber (2001).
- The **Transformer** fits the training lengths (100 %) but extrapolates at 0 %, the known length-generalisation failure of learned absolute position embeddings (Delétang et al. 2023).

<div class="verdict">

**Verdict.** Syn²Pre has no internal state beyond the window plus one B2 step. Dependencies longer than the window and length generalisation are out of reach. With B2 on it memorises episodes without generalising; with B2 off, soft attention generalises recall to held-out combinations as long as the window spans the gap (§4.4).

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

## 3.8 Experiment 7 — compute cost on an idle machine (reference implementation)

**Question.** The timings quoted elsewhere in this report were measured while many jobs shared the CPU. How do the methods compare when each one runs alone, on one thread, on an idle machine? This section measures Syn²Pre's reference implementation; Part 5 measures the optimized engine.

**Protocol.** The machine was otherwise idle and every method used one CPU thread.
- Syn²Pre: training time and live query time on text (order 3) for N = 1k…16k characters, and on Mackey–Glass windows for N = 500…4000.
- Kneser–Ney (order 5): fit and query time up to 391k characters.
- LSTM and Transformer (Experiment 3 configurations): seconds per training step and per predicted character. Their time to convergence is the number of steps they used in Experiment 3 multiplied by seconds per step.

![Experiment 7. Training time against data size, one CPU thread per method, log–log axes. The fitted exponent of Syn²Pre's training time is given in the legend; an exponent of 2 is quadratic.](figures/exp7_timing.png)

| method | training (N = 2k / 16k / 391k characters) | query per prediction |
|---|---|---|
| Syn²Pre (reference), text order 3 | 7.4 s / **6.1 min** / ≈ 40 h (extrapolated) | 8 ms at 2k, **69 ms** at 16k |
| Kneser–Ney, order 5 | 0.01 s / 0.1 s / **1.1 s** | 0.03–0.05 ms |
| LSTM (1.08M parameters) | ≈ 10 min / ≈ 10 min / 21 min | 0.10 ms |
| Transformer (0.82M parameters) | ≈ 10 min / ≈ 10 min / 9 min (budget-limited) | 0.06 ms |

**Analysis.**

- **The training cost is quadratic, as predicted from the code.** The fitted exponent of training time against N is 1.87 on text and 1.69 on real-valued windows; the theoretical O(N²·d) is approached as N grows. Doubling the data multiplies Syn²Pre's training time by about 3.7.
- **There is a crossover.** At small N Syn²Pre is the fastest learner after Kneser–Ney (7 s at 2k characters against about 10 minutes of early-stopped neural training). Near 16k characters it becomes slower than the neural models, and on the full corpus it would need roughly 40 hours against 21 minutes for the LSTM and about 1 second for Kneser–Ney.
- **Queries are slow too.** Each prediction scans all stored witnesses and the B2 dictionary in Python: 69 ms per character at 16k, about 1 500× slower than Kneser–Ney and 700–1 100× slower than the neural models.
- **Memory** grows with the number of distinct windows (4 545 witnesses at 16k characters, each with a dense row of contrasts). Real-valued data never repeat, so there every training window is stored.

<div class="verdict">

**Verdict.** Syn²Pre's reference implementation is cheap exactly where it is accurate: little data. It scales quadratically in training and linearly in query time, which rules it out for data sets beyond a few tens of thousands of windows. Part 5 shows how much of this cost belongs to the implementation rather than to the method.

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

## 3.10 Experiment 9 — neural text baselines without the time cap

**Why.** In Experiment 3 the neural models were trained with a 25-minute wall-clock budget on a shared CPU. Every Transformer run, and the LSTM on the full corpus, ended on that budget, so their text results could be lower bounds (§6.3).

**Protocol.** Those six runs are repeated with the same models, data, crops and hyper-parameters, but with 8 PyTorch threads (one per physical core, the fastest setting on this laptop, §5.3) and no time cap: at most 30 000 steps, with early stopping on validation loss deciding when to stop (`experiments/exp9_neural_text.py`). Every run ended by early stopping. Accuracy is on the same 1 992 test positions as Experiment 3, and bits per character are uncalibrated, as for the baselines in Experiment 3.

| model | N | acc. (Exp. 3) | bpc (Exp. 3) | steps (Exp. 3) | acc. (no cap) | bpc (no cap) | steps (no cap) | stopped by |
|---|---|---|---|---|---|---|---|---|
| LSTM | 391186 | 0.698 | 1.46 | 2300 | 0.692 | 1.46 | 2300 | early stopping |
| Transformer | 391186 | 0.615 | 1.79 | 1000 | 0.701 | 1.45 | 7000 | early stopping |
| Transformer | 128000 | 0.614 | 1.83 | 1100 | 0.643 | 1.80 | 3100 | early stopping |
| Transformer | 32000 | 0.534 | 2.62 | 1100 | 0.534 | 2.62 | 1700 | early stopping |
| Transformer | 8000 | 0.345 | 3.54 | 1100 | 0.345 | 3.54 | 1300 | early stopping |
| Transformer | 2000 | 0.222 | 4.11 | 1100 | 0.222 | 4.11 | 1100 | early stopping |

- **Only the two largest Transformer runs were cut short.** With enough steps the Transformer reaches 70.1 % and 1.45 bits/char on the full corpus, against 61.5 % and 1.79 after 1 000 steps, and is slightly ahead of Kneser–Ney (69.7 %, 1.52) and the LSTM (69.8 %, 1.46). At 128k it rises from 61.4 % to 64.3 %.
- **The other runs were already converged.** From 2k to 32k characters the Transformer's best checkpoint came before the old limit, so its results are identical. The LSTM on the full corpus stops at the same 2 300 steps; its accuracy differs by 0.6 points because multi-threaded training is not bit-reproducible.
- **What changes for Syn²Pre.** On the full corpus its best variant (67.1 %, §4.3) is 3.0 points below the best model instead of 2.6, and at 128k it is about 2 points below all three baselines. The small-data results, where Syn²Pre wins, never depended on the time cap.
- **Cost.** The full-corpus Transformer needed about 40 minutes (7 000 steps) with 8 threads, while other jobs were running.

## 3.11 Experiment 11 — what does the second side add?

**Why.** The project feedback asked for a small experiment in which both the quality of an answer and the work needed to produce it can be explained, before any broad comparison. It posed two questions. At a fixed CPU and memory budget, how much does seeing observations on **both sides** of a gap improve LF3's completion accuracy? And can the **same acquired state** answer forward and two-sided queries? The plan, including masks, data, baselines, metric and budget, was written down before any run (`EXP11_PLAN.md`), together with one pilot row measured before the full run. The script is `experiments/exp11_two_sided.py`, and the tables below come from `analysis_exp11.py` (`results_exp11.md`).

**Design.** LF3 learns complete 7-position windows (offsets −4 … +2 around a target t). It is then asked about the same target in three ways:

| query | visible offsets | purpose |
|---|---|---|
| A, forecast | −4, −3, −2, −1 | past only |
| B, fill a gap | −2, −1, +1, +2 | same number of observations as A |
| C, short forecast | −2, −1 | same past as B |

- **B − C** measures what two future observations add.
- **B − A** asks whether they are worth more than two older ones.
- Only A and C are possible in live forecasting.

Every method sees exactly the same visible positions in each comparison. LF3 is always the **original, unmodified code** (`observations.acquire` and `observations.query`). Queries are **frozen**: B2 is off, and nothing is committed after an answer. The original LF3 is educated once per training size, and that **single checkpoint answers all three masks**. Each (task, size, method) runs in its own fresh process with one thread, under limits declared in advance: 30 minutes and 4 GB per run. No run reached them.

**Part 1: a controlled check with a known answer.** The bits are independent and fair, each repeated twice, and only the first bit of a pair is tested. The past says nothing about that bit, so A and C should be at 50 %. The next observation reveals it, so a rule that copies the next bit scores 100 % on B. This checks masking, indexing and the readout. The setup is N = 250, 500 and 1000 training windows, 2,000 test targets from a separate stream, and 3 seeds.

Building this check exposed a subtlety, which is the main lesson of Part 1. If the training windows are taken at every offset, as a learner would see them in a stream, they contain both pair alignments. The visible pattern (a, a, b, b) with a ≠ b is then equally likely when the target is the first bit of a pair (answer b) as when it is the second (answer a). It occurs in a quarter of the test queries, so **no learner can exceed 87.5 % on B without being told the alignment**. The copy-next rule reaches 100 % only because the test design tells it which bit is first. We therefore ran the check twice:

- **(i) all offsets:** training windows at every offset;
- **(ii) aligned:** training windows aligned like the test, which makes the cue unambiguous.

| method (N = 1000, mean of 3 seeds) | (i) A | (i) B | (i) C | (ii) A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|
| LF3, soft attention | 50.8 % | 87.6 % | 50.5 % | 50.7 % | **100 %** | 49.2 % |
| LF3, exact-match | 51.0 % | 87.7 % | 50.5 % | 49.3 % | **100 %** | 49.7 % |
| LF3, top-1 | 51.1 % | 91.6 % (87.2–100 %) | 50.5 % | 50.4 % | **100 %** | 49.6 % |
| LF3, no attention | 49.6 % | 49.6 % | 49.6 % | 49.6 % | 49.6 % | 49.6 % |
| 1-nearest neighbour | 50.9 % | 87.7 % | 50.5 % | 49.3 % | **100 %** | 49.5 % |
| copy the next bit (B only) | – | 100 % | – | – | 100 % | – |

- **The check passes.** With aligned windows, every attentive LF3 variant and 1-NN score 100 % on B at every size and seed. A and C stay at 48–53 % in every run, so there is no sign of leakage from the future positions. Without attention LF3 is at chance everywhere, as expected.
- **At or near the 87.5 % ceiling.** With windows at every offset, exact-match LF3 and 1-NN score 87.2–88.1 %, exactly the ceiling.
- **Inspecting completions.** Soft and top-1 attention sometimes score higher, for example 100 % for soft attention at N = 250 with seed 0. Inspecting individual completions, as the feedback recommends, shows why. On the two ambiguous patterns, soft attention's weights for the two answers are 0.500 against 0.500 and 0.479 against 0.521: near-ties that the learned contrasts happen to break the right way in some seeds. Across seeds and sizes soft attention averages 87.6–95.8 %, and at N = 1000 it scores 49 % on the ambiguous queries. This is chance, not knowledge.
- **Frozen state.** All 18 LF3 checkpoints of Part 1 were unchanged after answering A, B and C (436,320 queries). The whole machine state is compared leaf by leaf, and the only fields that change are two work counters (`core.ticks`, `core.audit.execute`). They advance by exactly one per query, and no inference code reads them.

**Part 2: one real sequence.** We used hourly electricity demand from a single household: the UCI "Individual household electric power consumption" data set (CC BY 4.0), with one-minute readings averaged to hourly mean active power in kW. An hour with any missing minute is treated as missing, and no window may contain one.

- **Periods, fixed before making windows:** training up to 31 December 2009, validation in January–February 2010, test in March–April 2010 (1,410 test targets). Every window lies inside one period.
- **Training sizes:** N = 250, 500, 1000, 2000, 4000 and 8000 windows, all ending at the same hour, so the sizes are nested. The pilot used 0.3 % of the time limit, so the planned extension beyond 1000 was run.
- **Scaling:** estimated on the training windows only; errors are reported in kW.
- **Methods:**
  - **last observed value** for A and C, and **linear interpolation** between t−1 and t+1 for B;
  - **1-nearest neighbour** over the same visible coordinates;
  - **k-nearest neighbours** and **ridge regression**, with k and the penalty chosen on validation;
  - **LF3**, whose readout (soft or top-1) is chosen on validation; validation chose soft attention in all 18 cases.
- **Uncertainty:** 95 % intervals from a paired moving-block bootstrap with 24-hour blocks.

| test MAE in kW, N = 1000 | A forecast | B gap | C short forecast |
|---|---|---|---|
| last value (A, C) / linear interpolation (B) | **0.389** | **0.300** | **0.389** |
| 1-nearest neighbour | 0.564 | 0.408 | 0.552 |
| k-nearest neighbours (k chosen on validation) | 0.418 | 0.302 | 0.403 |
| ridge regression (penalty chosen on validation) | 0.419 | 0.302 | 0.413 |
| LF3, soft attention (chosen on validation) | 0.493 | 0.346 | 0.470 |
| LF3, top-1 | 0.570 | 0.409 | 0.552 |
| LF3, no attention | 0.668 | 0.668 | 0.668 |

![Experiment 11: error against median latency per query for each mask, N = 1000, one thread. Hollow circles and arrows: the same LF3 answers from our faster engine.](figures/exp11_tradeoff.png)

- **The second side helps a lot, and helps every method.** For LF3, B has 26 % lower error than C and 30 % lower than A at N = 1000. In kW, B − C is −0.124 [−0.149, −0.101] and B − A is −0.147 [−0.169, −0.121]. At every training size, B − C lies between −0.12 and −0.16 kW, and B − A between −0.12 and −0.17 kW, all with intervals excluding zero. Two future hours are worth clearly more than two older ones: the hours at t+1 and t+2 constrain the target from both sides. The same holds for 1-NN (−0.14 to −0.20 kW) and ridge (−0.09 to −0.12 kW).
- **One state answers every query type.** The same educated checkpoint answers forward and two-sided queries without retraining. Its state is unchanged after 24,768 queries at every N, with the same two work counters as the only changes. In contrast, ridge regression needs a separate model per mask.
- **LF3 beats a plain search through the training windows, but not the simple reference methods.** At every N and every mask, LF3 is 0.035–0.091 kW better than 1-NN. It is 0.018–0.116 kW worse than last value or interpolation, k-NN and ridge, and every one of these intervals excludes zero. The gap narrows as data grow: at N = 8000 LF3 reaches 0.442 / 0.324 / 0.463 kW on A / B / C, against 0.389 / 0.300 / 0.389 for the simple rules. LF3's soft attention concentrates on a handful of witnesses, so it behaves like a nearest-neighbour vote over a few windows, while validation picks k = 10–50 for k-NN. On a noisy household load, wider averaging (k-NN), a linear fit (ridge) and plain persistence all do better. The test months are also in a different season from the training windows, which favours methods that copy the current level rather than recall past windows.

![Experiment 11: test MAE as the number of training windows grows, for each mask.](figures/exp11_scaling.png)

**Cost on the laptop (one thread).**

| N = 1000, mask B | data prep | fitting / education | query median / p95 | peak RAM | stored model |
|---|---|---|---|---|---|
| last value / interpolation | 0.09 s | – | 0.0004 / 0.0004 ms | 50 MB | – |
| 1-nearest neighbour | 0.09 s | < 0.001 s | 0.018 / 0.025 ms | 50 MB | 55 KB |
| ridge regression | 0.09 s | < 0.001 s | 0.002 / 0.003 ms | 49 MB | 0.1 KB |
| LF3, original code | 0.09 s | 1.6 s | 0.73 / 0.77 ms | 49 MB | 159 KB |
| LF3, our faster engine | 0.09 s | 0.32 s | 0.14 / 0.16 ms | 49 MB | 159 KB |

Peak memory is about 50 MB for every method, of which 31 MB is the Python interpreter and numpy after loading. LF3's education grows roughly with N²: 76 s at N = 8000, with 5.0 ms per query and a 1.3 MB stored state. The full table for every N is in `results_exp11.md`.

**One implementation detail changed, same queries.** We timed the same queries again with our separate engine (§5.1) and checked the answers first. They are **identical** at every N (largest difference 0.0 kW, the same unanswered queries). Education is 3.8–8.4× faster and queries 4–10× faster, so here, and only after that check, the change is a speed-up.

**A single detail of the original code.** The feedback suggests changing *one* implementation detail, and the faster engine changes many. So we also profiled the original code answering frozen queries. One expression in `synpre/coupled.py` (`execute`) stood out: it builds a per-witness diagnostic record, the weight of every stored window, with a Python loop over all of them, even though almost every witness has a non-zero weight. We replaced only that expression with the same dictionary built by vectorised conversions. The change is made in memory, in the experiment's own process, as in Experiment 5; no file of the distribution changes, and the checksums still pass (`experiments/exp11c_detail.py`). For each N, one educated checkpoint answered all 8,460 test queries (masks A, B and C, soft and top-1) three times: with the original code, with the change, and with the original again.

- **Same answers:** the **whole returned record** (completion, weights and every diagnostic field) is identical for 8,460 of 8,460 queries at every N, and the frozen state is unchanged.
- **Speed-up:** the median query time falls by 5.1 % at N = 250, rising to 12.7 % at N = 4000 (2.68 → 2.34 ms) and 21.5 % at N = 8000 (4.58 → 3.59 ms). The comparison is against the mean of the two original runs. At N = 8000 those two runs themselves differ by 9 %, so that figure is the least precise.

Only after the identical-answers check do we call this a speed-up. It is a real but modest one: the remaining cost lies in the attention computation itself.

**A query where LF3 and 1-NN disagree** (N = 1000, mask B, 14 March 2010 at 12:00). LF3 sees only the values at t−2, t−1, t+1 and t+2: 1.15, 1.03, 1.76 and 1.03 kW. The true value is 1.78 kW.

- **1-NN** finds the single training window closest on those four values (0.91, 1.05, 1.86, 0.65 kW). That window had a 3.81 kW spike at t, so 1-NN answers 3.81 kW.
- **LF3** gives that same window the largest attention weight, 0.36. It also weights a window with 2.08 kW at t (0.25) and others. Its answer, the attention-weighted mean of the stored windows at t, is 2.48 kW. The three heaviest witnesses carry 69 % of the attention.

Averaging over several near neighbours protects LF3 against one unusual window. The same averaging, done more widely, is what makes k-NN and ridge better still.

**Choosing the window on validation (amendment).** The feedback asks that validation alone choose the window size, and the run above fixed it at 7 positions. An amendment to the plan, written before it was run, adds one window parameter h, the number of visible hours, and keeps the three comparisons intact:

- A sees the h hours before t;
- B sees h/2 hours before and h/2 after (the same count as A);
- C sees the h/2 hours before (the same past as B).

h = 4 is the design above. The grid is h ∈ {2, 4, 6, 8, 12, 24}, with the same 1,320 test targets for every h: the test hours that have complete data from t−24 to t+12. At h = 4 the new code reproduces the first run's answers exactly. Every method, and every LF3 readout, is re-run at every h and N (108 runs, none reaching a limit). Validation then makes two choices:

- **Each method's own window** shows how much tuning helps it. It changes test errors by −0.047 to +0.040 kW against h = 4, and the validation choice is sometimes slightly worse on test. Two reference methods gain the most:
  - ridge regression with a full day of past on A (h = 24) reaches 0.364–0.365 kW for N ≥ 4000. It is the only method that beats "copy the last value" (0.386 kW).
  - k-NN with h = 2 on B reaches 0.281–0.284 kW, below linear interpolation's 0.294.
  - LF3's own windows (h = 2–12) change its test error by only −0.028 to +0.014 kW.
- **One shared window per N** is the one with the lowest validation error averaged over the four methods and three masks: h = 2, 2, 4, 6, 6 and 6 for N = 250 to 8000. All methods then see identical positions, so this is the fair comparison. At this window every conclusion above holds, and every interval excludes zero:
  - B lowers LF3's error by 0.117–0.172 kW against C and 0.127–0.154 kW against A.
  - LF3 is 0.049–0.088 kW better than 1-NN.
  - LF3 is 0.029–0.122 kW worse than last value / interpolation, k-NN and ridge.

![Experiment 11 amendment: validation MAE against the number of visible hours h, N = 1000, each method with its other settings chosen on validation at each h. Dotted line: the shared window.](figures/exp11_window.png)

Longer windows cost LF3 little: at N = 8000, going from h = 2 to h = 24 raises education from 75 to 122 s and the median query from 4.1 to 8.4 ms, with at most 71 MB of memory. The full tables are in `results_exp11b.md` and Appendix D.

**Answer to the feedback's questions.** At a fixed laptop budget (one thread, about 50 MB, under 1 ms per query), access to both sides of the gap lowers LF3's error by about a quarter to a third, much more than two extra past observations. A single frozen LF3 state answers forward and two-sided queries alike, verified leaf by leaf. On this real sequence, however, simple reference methods are more accurate than LF3 at every size we tried, also when validation chooses the window size. The second side's benefit is a property of the data that every method exploits, not an advantage specific to LF3.

# Part 4 — Syn²Pre with and without attention

Every experiment of Part 3 was re-run in the eight variants of §1.7: soft, exact-match, top-1 or no attention, each with B2 temporal attention on or off. The verified-equivalent engine of §5.1 made this affordable. Each variant picks its own window order on the validation set, and data, splits, seeds and scored positions are those of Part 3, so the baselines' saved predictions are compared position by position. Where the two overlap, the re-run reproduces the Part 3 numbers exactly (e.g. parity at N = 100: 0.764 for soft attention with B2 off, 0.690 for exact-match with B2 on).

## 4.1 Finite-state sources

![Attention ablation on the finite-state sources of Experiment 1. Dashed lines: B2 off; solid lines: B2 on. Colours: soft, exact-match, top-1 and no attention. Mean of 3 seeds; each variant chooses its window on validation.](figures/attn_exp1.png)

| parity, accuracy | N=100 | 300 | 1 000 | 3 000 | 10 000 |
|---|---|---|---|---|---|
| **soft, B2 off** | **0.764** | **0.910** | **0.938** | **0.945** | **0.945** |
| top-1, B2 off | 0.707 | 0.896 | 0.922 | 0.941 | 0.945 |
| exact-match, B2 off | 0.689 | 0.878 | 0.921 | 0.943 | 0.945 |
| exact-match, B2 on | 0.690 | 0.877 | 0.912 | 0.940 | 0.945 |
| soft, B2 on | 0.556 | 0.644 | 0.774 | 0.900 | 0.940 |
| none, B2 on | 0.549 | 0.596 | 0.759 | 0.895 | 0.940 |
| none, B2 off | 0.495 | 0.499 | 0.495 | 0.502 | 0.502 |
| Kneser–Ney / LSTM / Transformer | 0.528 / 0.567 / 0.499 | 0.823 / 0.613 / 0.590 | 0.908 / 0.812 / 0.876 | 0.941 / 0.897 / 0.870 | 0.945 / 0.936 / 0.856 |

95 % confidence intervals, log-losses, the automaton and the paired tests are in Appendix D.

- **Attention is what learns.** Without attention and without B2, Syn²Pre can only output the overall symbol frequencies: chance on parity (0.50) and 0.43 on the automaton, flat in N. Every gain above that comes from attending to the stored windows.
- **Soft attention is the best mode.** On parity it is ahead of exact-match attention by 7.5, 3.3 and 1.7 points at N = 100, 300 and 1000, and ahead of top-1 by 5.7, 1.5 and 1.5 points (all significant); from N = 3000 all three are tied at the optimum. Spreading the weight over near matches generalises from the unseen windows that exact matching must refuse; reading out only the top witness throws part of that vote away.
- **B2 on overrides B1 attention.** With B2 on, soft, top-1 and no attention give practically the same accuracy (0.556, 0.559 and 0.549 at N = 100; soft and top-1 never differ by more than 0.3 points, and "none" trails them by at most 1.5 points except at N = 300, by 4.8). The reason is in the code: when the transition table produces an answer, it replaces the B1 attention weights (§3.4). B2 alone, with no B1 attention at all ("none, B2 on"), is a Markov chain over stored windows, and with enough data it learns parity as well as anything else (0.940 at N = 10 000).
- **B2 hurts soft attention on symbols too**, by 4 to 27 points on parity up to N = 3000. It helps only exact-match attention when the window is one step too short (§3.1). On the automaton all attentive variants are within 4 points. Soft attention with B2 off is significantly best at N = 100 and within half a point of the best variant elsewhere; top-1 is ahead of it by 0.5 points at N = 1000.
- **Top-1 costs calibration.** Its accuracy is close to soft attention, but a single witness gives a one-hot answer: its calibrated log-loss is 0.89–0.98 nats on the automaton against 0.57–0.80 for soft attention (both with B2 off).

## 4.2 Chaotic series

![Attention ablation on the chaotic series of Experiment 2: one-step NRMSE (log scale), geometric mean of 3 seeds. Dashed: B2 off; solid: B2 on.](figures/attn_exp2.png)

| N = 4000, one-step NRMSE | Mackey–Glass | MG, 5 % noise | Lorenz-63 | Lorenz VPT (Lyapunov t.) |
|---|---|---|---|---|
| **soft, B2 off** | **0.0188** | **0.0679** | **0.0148** | **2.2** |
| top-1, B2 off | 0.0240 | 0.0886 | 0.0188 | 2.1 |
| none, B2 off | 1.0000 | 1.0000 | 0.617 | 0.0 |
| soft, B2 on | 0.204 | 0.188 | 0.395 | – |
| top-1, B2 on | 0.208 | 0.188 | 0.395 | – |
| none, B2 on | 0.208 | 0.194 | 0.406 | – |

- **Soft attention again wins**: top-1's error is 27–30 % higher on all three series. Averaging the nearest stored states interpolates better than copying the single nearest one. Without attention the prediction is the training mean (NRMSE 1 on Mackey–Glass).
- **With B2 on, the B1 mode is irrelevant** (all three within 4 %) and all are 3–27× worse than soft attention alone: the trajectory lock of §3.4 replaces whatever B1 attended to.

## 4.3 Character-level English

![Attention ablation on character-level English, with the optimized engine up to the full corpus. Syn²Pre variants (colours as before) against Kneser–Ney, LSTM and Transformer.](figures/attn_exp3.png)

| accuracy / calibrated bpc | 2k | 8k | 32k | 128k | 391k |
|---|---|---|---|---|---|
| soft, B2 off | **0.339** / 3.87 | **0.454** / **3.08** | 0.531 / **2.55** | 0.621 / 2.14 | 0.652 / 1.94 |
| exact-match, B2 on | **0.339** / **3.81** | 0.453 / 3.19 | 0.530 / 2.59 | **0.624** / **2.11** | **0.671** / **1.93** |
| exact-match, B2 off | 0.276 / 3.88 | 0.426 / 3.17 | 0.513 / 2.62 | 0.577 / 2.12 | 0.646 / 1.96 |
| top-1, B2 off | 0.325 / 4.07 | 0.445 / 3.62 | **0.534** / 3.27 | 0.617 / 2.80 | 0.650 / 2.61 |
| soft, B2 on | 0.195 / 4.41 | 0.343 / 3.84 | 0.469 / 3.06 | 0.517 / 2.89 | 0.595 / 2.42 |
| none, B2 on | 0.176 / 4.45 | 0.323 / 3.90 | 0.462 / 3.09 | 0.499 / 3.02 | 0.581 / 2.49 |
| none, B2 off | 0.151 / 4.58 | 0.151 / 4.51 | 0.151 / 4.54 | 0.151 / 4.50 | 0.151 / 4.45 |
| Kneser–Ney | 0.367 / 3.47 | 0.512 / 2.76 | 0.588 / 2.21 | 0.644 / 1.78 | 0.697 / 1.52 |
| LSTM | 0.310 / 4.69 | 0.457 / 3.01 | 0.565 / 2.31 | 0.641 / 1.75 | 0.698 / 1.46 |
| Transformer | 0.222 / 4.11 | 0.345 / 3.54 | 0.534 / 2.62 | 0.614 / 1.83 | 0.615 / 1.79 |

Each Syn²Pre variant uses the window order (2, 3 or 4; 3 or 4 at 391k) chosen on validation; bold marks the best Syn²Pre value per column. Baseline values are those of Part 3 (bpc uncalibrated).

- **Syn²Pre now reaches the full corpus.** With the optimized engine, training on all 391k characters took 2.1 hours on one core at order 3 (24 643 witnesses) and 3.3 hours at order 4 (49 395 witnesses), and 128k characters took 45 minutes (order 3) or 65 minutes (order 4), all measured while other jobs shared the CPU. The reference implementation would have needed an estimated 40 hours for the full corpus (§3.8).
- **The best attention mode shifts with the amount of data.** Up to 128k characters, soft attention with B2 off and exact-match attention with B2 on are within 0.3 points of each other at every size (top-1 is equally close at 32k). At 391k, both choose window order 4, and exact-match attention with B2 on is 1.9 points ahead (0.671 against 0.652; paired 95 % CI [0.8, 3.1] points). With that much data nearly every context has exact matches (coverage 0.98), so the exact table is reliable, and B2 adds one more step of exact context. The window matters more than the attention mode: with order 3 the gap was 5 points (0.655 against 0.604), and order 4 gains soft attention 4.8 points.
- **Against the baselines.** At 391k the best Syn²Pre variant is 2.6 points below Kneser–Ney (0.697) and 2.7 below the LSTM (0.698), and 3.0 below the Transformer trained to convergence (0.701, Experiment 9; 0.615 with the Experiment 3 time cap). At 128k it is about 2 points below all three (Transformer 0.643 in Experiment 9). Its probabilities remain the weak side: 1.93 bits/char at best, against 1.45–1.52.
- **Without attention** Syn²Pre outputs the character frequencies (0.151); B2 alone, a Markov chain over stored windows, reaches 0.581 at 391k.

## 4.4 Long-range memory

![Delayed recall with a window that spans the gap (w = T + 4): fraction of episodes fully recalled, on combinations seen in training and on held-out combinations, for each attention variant. Mean of 3 seeds.](figures/attn_exp4.png)

This is where the ablation changes a conclusion of Part 3. There, the long-range experiment was run in the live mode (B2 on) only, and Syn²Pre recalled 0 % of the held-out symbol combinations at every gap. The ablation shows that this failure belongs to B2, not to the machine:

- **Soft attention with B2 off recalls 100 % of the held-out combinations** at T = 0, 5, 20 and 50, over 3 seeds. Every other variant scores at most 5 % on them, and all attentive variants still score 100 % on the seen combinations. We confirmed the result with the original code on 40 held-out episodes (40 of 40 with B2 off, 0 of 40 with B2 on).
- **Why soft attention generalises.** A held-out episode matches no stored window exactly, so exact-match attention has nothing to attend to. Soft attention spreads its weight over all the windows that differ in one position. Each of these predicts its own symbol, but the correct one collects the most weight. In the first held-out episode, for example, the correct symbol gets 0.50 of the attention and no wrong symbol more than 0.22. Generalisation is a weighted vote across near neighbours. Top-1 attention follows a single neighbour, which is often a wrong one, and B2 forces the prediction back onto the continuation of a memorised episode.
- **The limits do not change.** The window must still span the gap: with windows of 4 or 8, every variant is at chance. Counting aⁿbⁿ is not rescued either: every variant gets 0 % on strings longer than those seen in training (with window 25, 100 % within the training lengths for every attentive variant).

## 4.5 Infilling

| infilling accuracy, N = 3000 (8-token window / 5-token window) | |
|---|---|
| soft | **0.860** / 0.847 |
| top-1 | 0.858 / 0.847 |
| exact-match | 0.845 / 0.847 |
| none | 0.430 / 0.430 |
| BiLSTM masked model / KN + Bayes rule / Transformer masked model | 0.878 / 0.876 / 0.864 |

Soft attention is again the best Syn²Pre mode, and its advantage is largest when exact matches are rare. With the full 8-token window at N = 300, soft attention reaches 0.776 against 0.658 for exact matching, which answers only 68 % of the queries. None of the modes reaches the dedicated masked models (§3.7).

## 4.6 Fixing B2: mixing instead of replacing (Experiment 10)

The ablation shows why B2 hurts: when it is on, the code *replaces* the B1 attention with B2's prediction (`if dst.sum(): a = dst`, §1.4). Experiment 10 tests the fix proposed in §6.4: mix the two, a = (1 − β) · a_B1 + β · a_B2. β = 1 is the reference live mode and β = 0 is B2 off. β ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1} is chosen on validation together with the window order, with the data, splits and seeds of Part 4. The change is one line in the optimized engine (`experiments/exp10_b2mix.py`); left unset, the engine reproduces the reference, and β = 1 and β = 0 reproduce the live and B2-off predictions within 10⁻¹⁵.

| task | B2 off | B2 replaces (reference) | B2 mixed |
|---|---|---|---|
| parity, soft attention, N = 100 | 0.764 | 0.556 | 0.764 |
| parity, soft attention, N = 1000 | 0.938 | 0.774 | 0.920 |
| noisy automaton, soft attention, N = 1000 | 0.706 | 0.688 | 0.713 |
| noisy automaton, exact-match, N = 100 | 0.661 | 0.673 | 0.681 |
| Mackey–Glass, 5 % noise, N = 4000 (NRMSE) | 0.0679 | 0.1876 | 0.0533 |
| Lorenz-63, N = 4000 (NRMSE) | 0.0148 | 0.3950 | 0.0148 |

Accuracies are means of 3 seeds, NRMSE geometric means; all sizes and the paired confidence intervals are in Appendix D.

- **Mixing removes the damage.** On parity the mixed version is 15 to 26 points above the reference at N = 100–1000 (paired 95 % CIs exclude 0), and on the chaotic series the one-step error returns from 2.6–27 times worse to the B2-off level or below.
- **It helps where the data are noisy.** On the noisy automaton it gains up to 2.1 points over B2 off (exact-match attention, N = 100; significant up to N = 3000). On Mackey–Glass with 5 % noise its error is 10–22 % lower than with B2 off at every size: averaging B2's successor with the current vote smooths the noise.
- **It does not help on a deterministic rule or a clean flow.** On parity and Lorenz-63 validation chooses β close to 0 (always 0 on Lorenz-63), and the mixed results equal B2 off. On parity at N = 1000 validation chose β = 0.9 on two seeds, and the result is 1.7 points below B2 off.
- **Recall needs a cap, not tuning.** With soft attention, β ≤ 0.5 keeps the 100 % on unseen combinations at T = 5 and 20, and β ≥ 0.75 drops it to 0 %. The validation episodes contain only seen combinations, on which every β scores 100 %, so validation cannot find this limit: generalisation must be protected by design, by keeping β ≤ 0.5.
- **The ranking does not change.** Mixed B2 is still far behind the echo state network and the Gaussian process on chaotic series. The fix turns B2 from harmful into neutral or mildly useful; it does not turn Syn²Pre into a forecaster.

<div class="verdict">

**Verdict on attention.** Syn²Pre's softmax over stored windows is the mechanism that does the learning. In its soft form it is also the best way to use it while data are scarce or moderate: best or within half a point of the best on every task up to 128k text characters, clearly ahead of exact-match and top-1 attention on small data, and the only variant that generalises in delayed recall. B2 temporal attention mostly works against it. When on, it overrides B1 attention and lowers accuracy, except in two cases where it supplies one missing step of exact context: a window one step too short, and abundant text, where exact-match attention with B2 becomes the best mode. Mixing B2 with B1 instead of replacing it (§4.6) removes this harm and makes B2 mildly useful on noisy data.

</div>

# Part 5 — Efficiency and feasibility on a CPU-only laptop

The assignment asks how Syn²Pre trades accuracy, latency and feasibility when the only hardware is a laptop CPU. All numbers in this part come from that machine: an AMD Ryzen 7 5825U (Zen 3, 8 cores / 16 threads, up to 4.5 GHz, AVX2, 16 MB L3), 16 GB of RAM, no GPU or other accelerator, on mains power with the `performance` CPU governor. Every latency measurement ran in a fresh process on an otherwise idle machine, one method at a time.

## 5.1 Why the reference implementation is slow, and an equivalent engine that is not

Reading and profiling the reference code shows that most of its cost is implementation overhead, not the method itself:

1. **Every new witness rebuilds the whole relation.** `observations.acquire` creates a new `Instruction` by stacking all rows again (`np.vstack`), re-validates every stored value, and deep-copies the entire dyad state, including all contrasts and the B2 dictionary. That is O(n·d) memory traffic per event before any learning happens.
2. **Symbols are processed as dense one-hot vectors.** The ψ update and every query compute distances over all n·k·V one-hot columns, although each position differs in at most two of them.
3. **Every query re-parses B2.** Transitions are stored under string keys (`"u:v"`), which are split back into integers at each query, and a full trace dictionary is built for every answer.

`experiments/fastsyn.py` performs the same computations, step by step, without these overheads. It uses pre-allocated arrays, B2 as integer arrays, and, for symbols, distances and ψ updates on symbol ids, which costs O(n·k) per step instead of O(n·k·V). It lives outside the distribution and changes nothing in it. **It gives the same answers.** `verify_fastsyn.py` runs the original (through the same code path as the console, §2.8) and the engine side by side, in every attention condition, live and independent:

| case | stored windows | training, original → optimized | query speed-up | max. difference | same answers and top-1 |
|---|---|---|---|---|---|
| parity, N = 1000, window 6 | 124 | 0.74 s → 0.27 s (×2.7) | ×3.7–10.4 | 2.4·10⁻¹⁵ | yes |
| random automaton, N = 1000, window 3 | 44 | 0.60 s → 0.23 s (×2.6) | ×3.4–10.0 | 9.7·10⁻¹⁶ | yes |
| English text, N = 2000, window 3 | 1 097 | 7.5 s → 0.95 s (×7.9) | ×14–75 | 9.7·10⁻¹⁴ | yes |
| Mackey–Glass, N = 500 | 500 | 0.53 s → 0.13 s (×4.1) | ×4.5–7.5 | 0 | yes |
| Lorenz-63, N = 300, window 2 | 300 | 0.27 s → 0.07 s (×3.6) | ×3.9–6.4 | 0 | yes |

The differences are floating-point rounding (0 for real-valued data, bit-identical for exact-match and top-1 answers), and every case answers the same positions with the same top-1 prediction. **The gain grows with the size of the model:** on 32k text characters, training drops from 1.3 hours (§3.3) to 78–89 seconds, and the gap-50 recall runs from about 4 hours to 54 minutes. The training cost stays quadratic in the graded modes, because every ψ update touches every stored window, but with a far smaller constant.

## 5.2 A structural optimization: training without ψ

Experiment 5 showed that the contrast plasticity ψ never affects exact-match attention and changes graded results by at most 1.7 points. Without ψ, learning is nothing but counting: one table lookup and two increments per event. On 32k text characters training then takes **0.44 s instead of 78–89 s** (≈ 200× faster, and about 10 000× faster than the reference implementation). Exact-match answers stay **bit-identical**; we checked this on 1 000 test positions, live and independent. Graded answers would shift as in Experiment 5.

## 5.3 Latency, memory and parallelism

![Accuracy against median latency per prediction on the laptop CPU, one thread. Squares: Syn²Pre with B2 off; circles: with B2 on; diamonds: baselines. Hollow circles joined by arrows show the same variant in the reference implementation and in the optimized engine (same accuracy, lower latency).](figures/tradeoff.png)

| English text, N = 32 000 (one thread) | training | median latency per prediction | memory |
|---|---|---|---|
| Syn²Pre optimized, soft attention, B2 off | 89 s | 0.78 ms | 15 MB |
| Syn²Pre optimized, exact-match, B2 off | 78 s | 0.13 ms | 15 MB |
| Syn²Pre optimized, soft attention, B2 on | 87 s | 2.85 ms | 15 MB |
| Syn²Pre optimized, exact-match, B2 on | 87 s | 0.69 ms | 16 MB |
| Syn²Pre without ψ, exact-match, B2 off | **0.44 s** | 0.20 ms | 12 MB |
| Kneser–Ney (order 5) | 0.2 s | **0.09 ms** | 8 MB |
| LSTM (1.08M parameters) | 0.32 s / step (≈ 21 min) | 0.40 ms | ≈ 290 MB |
| Transformer (0.82M parameters) | 0.51 s / step | 3.9 ms (no KV cache) | ≈ 590 MB |

Memory is the peak resident memory above the process baseline, after libraries and data are loaded. The complete measurements, including the reference implementation, parity and Mackey–Glass, are in Appendix D.

- **Latency.** The optimized Syn²Pre answers in 0.13–0.8 ms in independent mode and 0.7–2.9 ms in live mode: the same range as the LSTM (0.40 ms) and up to 30 times faster than the Transformer without a key-value cache (3.9 ms). Kneser–Ney is fastest. The reference implementation was 3.6–11× slower on parity and 14–81× slower on text (Appendix D).
- **Memory.** Syn²Pre needs 15 MB for 32k characters, against about 290 MB for the LSTM and 590 MB for the Transformer (PyTorch's working memory). After Kneser–Ney, it is the lightest learned model.
- **Threads for the neural models.** PyTorch trains fastest with **8 threads, one per physical core**: 3.4× faster than one thread for the LSTM and 1.6–1.9× for the Transformer. With 16 threads (two per core, SMT) it is slightly *slower* than with 8, because the two threads of a core compete for its execution units. In a first measurement, taken while one other single-threaded job was running, 16 threads were even 4–10× slower than one: each step waits for the thread that shares a core with the busy job. On this laptop the right thread count is the number of physical cores, on an otherwise idle machine.
- **Parallel Syn²Pre queries.** Independent queries split over 16 processes reach 78 500 exact-match predictions per second (6.2× one process) and 3 700 soft-attention predictions per second (2.9×). The soft queries scale less because each scans the whole witness table, so they are limited by the laptop's memory bandwidth rather than by its cores.

## 5.4 Accuracy against latency

The figure in §5.3 puts accuracy and latency together.
- **Sparse parity (N = 1000).** Syn²Pre with soft attention is the most accurate model at 0.10 ms per prediction. With exact-match attention it is more accurate than the LSTM and the Transformer and faster than both (0.03 ms). Only Kneser–Ney is faster, and it is slightly less accurate.
- **English text (32k).** Kneser–Ney is both the most accurate and the fastest model. Syn²Pre ties the Transformer in accuracy at a fifth of its latency, and the LSTM is 3 points more accurate at a similar latency.

## 5.5 What is feasible on this laptop

| task | reference Syn²Pre | optimized Syn²Pre | without ψ (exact-match) | neural baselines |
|---|---|---|---|---|
| train on 32k text characters | 1.3 h | 78–89 s | 0.44 s | LSTM ≈ 3 min with 8 threads |
| train on the full 391k corpus | ≈ 40 h (extrapolated, order 3) | **2.1 h** (order 3, one core); 3.3 h at order 4 | seconds | LSTM ≈ 4 min with 8 threads (≈ 21 min with one) |
| recall with a 55-token window (T = 50) | ≈ 4 h per configuration | 54 min | — | 12–37 min |
| complete attention ablation (144 jobs, 15 workers) | days (estimated) | 2.1 h of wall-clock time | — | — |

<div class="verdict">

**Verdict.** Most of the reference implementation's cost belongs to the implementation, not to the method. An engine that computes exactly the same answers is 3–80× faster. It runs Syn²Pre on the full text corpus in two hours on one laptop core, and dropping the inert ψ plasticity makes exact-match training effectively free. On this CPU-only machine Syn²Pre then has competitive latency and the smallest memory footprint of the learned models. Its accuracy limits, set out in Parts 3 and 4, are unchanged, since these optimizations do not change the answers.

</div>

# Part 6 — Discussion

## 6.1 Strength map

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
| attention mode | soft attention best while data are scarce; B2 on overrides it, unless mixed with B1 (§4.6) | — |
| large data (> 10⁴ windows) | reference: impractical (≈ 40 h for 391k characters); optimized engine: 2.1 h; without ψ (exact-match): seconds | Kneser–Ney (1 s), LSTM (≈ 4 min with 8 threads) |
| latency and memory on a laptop CPU | 0.03–0.8 ms per prediction, 15 MB at 32k characters | Kneser–Ney 0.09 ms / 8 MB; LSTM 0.4 ms / 290 MB; Transformer 3.9 ms / 590 MB |
| dependencies longer than the window | **impossible** | Transformer, LSTM |
| generalisation to unseen combinations | **yes** with soft attention and B2 off (recall: 100 % held-out), none with B2 on | Transformer (copy) |
| generalisation to unseen lengths | **none** | LSTM (count) |

## 6.2 Interpretation

Every result can be predicted from one fact: **Syn²Pre is an attention over its own stored windows, with counts as a prior, plus a one-step transition table.** Soft attention lets it vote across near neighbours, which is where its generalisation comes from (parity, held-out recall); exact-match attention reduces it to a lookup table; and B2, when on, replaces the attention with the recorded successor of the previous state. Its errors come from two sources, and they explain all four experiments:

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

## 6.3 Threats to validity

- **Compute.** All models were trained on a CPU, and the neural models are small (≤ 1.1M parameters). In Experiment 3 the Transformer at 128k and 391k characters stopped on a 25-minute time cap; Experiment 9 retrains every capped run to convergence (§3.10), so the text comparison no longer understates the neural models. Larger networks, which a laptop cannot train in reasonable time, would likely do better still on the full corpus; this does not affect the small-data conclusions.
- **Run-to-run variability of the neural models.** In Experiments 1–4 and 6 the neural models were trained multi-threaded with a wall-clock budget, which is not bit-reproducible: re-running Experiment 1 changed the Transformer's parity accuracy at N = 10 000 from 0.895 to 0.856. Experiment 8 removes this for the small-data comparisons on which the main positive claim rests: it trains deterministically, and two runs were verified to be bit-identical. The other experiments' conclusions depend on large or structural differences that this variability cannot explain.
- **Calibration family.** All models get the same one-parameter interpolation. A richer calibration (e.g. Kneser–Ney-style back-off for Syn²Pre) could help it further, but would no longer evaluate the machine as distributed.
- **Seeds.** Experiment 3 uses a single corpus split; its CIs reflect sampling over test positions only.
- **Window at 391k.** Window orders 3 and 4 were run on the full corpus; order 5 (about 6 hours more) was not. Order 4 raised every attentive variant, so a longer window might narrow the gap to Kneser–Ney further.
- **Latency measurements.** They were taken on one laptop, with a fixed clock policy (`performance` governor) and on mains power; absolute times will differ on other machines, but the ratios between methods should hold on similar CPUs. The memory figure is the peak resident memory above a baseline taken after libraries are loaded.
- **Optimized engine.** All Part 4 results come from the re-implementation, which is verified equivalent on the cases of §2.8 (item 7) but was not compared exhaustively on every run; spot checks against the original (§4.4) agree exactly.
- **Corpus.** The English corpus is technical prose, more repetitive than literary text; this favours memorising methods.
- **Infilling.** Syn²Pre's window width is our choice, not tuned on validation; both widths are reported, and neither reaches the baselines.
- **Long-window tasks.** In Experiment 4 the neural models get the loss only on the scored positions, and Syn²Pre episodes are padded with start symbols (our adapter choice).
- **Experiment 11.** The real sequence is one household and one chronological split, so its intervals reflect sampling over test hours only. The training windows end in winter and the test is in spring, which favours methods that copy the current level. The masks follow the feedback's design. The window was first fixed at 7 positions, then chosen on validation in an amendment (h = 2–24 visible hours), which left every conclusion unchanged. The controlled check showed that its expected 100 % on B holds only when the training windows share the test's pair alignment (§3.11).

## 6.4 Possible improvements suggested by the experiments

1. **Back-off and smoothing inside the machine.** A single global interpolation weight already makes Syn²Pre's probabilities competitive on finite-state data. Kneser–Ney-style back-off across window orders would also address coverage on text.
2. **Mixing instead of substitution in the dyad.** Tested in this study (§4.6): mixing B2's prediction with the B1 attention, with the weight β chosen on validation, removes the harm B2 does (up to 26 points on parity, 2.6–27 times the error on chaotic series) and makes it mildly useful on noisy data. Delayed recall keeps its generalisation only with β ≤ 0.5, a limit that validation on seen combinations cannot find, so the weight should be capped by design.
3. **Incremental data structures.** Done in this study (§5.1): pre-allocated arrays, integer B2 and symbol-id distances give the same answers 3–80× faster. Hashing for exact matches and approximate nearest neighbours (e.g. KD-trees) for soft attention would remove the remaining linear scan per query.
4. **Local linear regression** instead of a weighted mean in graded mode, to approach GP/NVAR accuracy on flows.
5. **Drop ψ.** It has no measurable effect (Experiment 5), and without it exact-match training becomes a constant-time update (§5.2).

# Conclusion

Syn²Pre is an online, exact, transparent associative memory over fixed-order windows, and its inference law is a softmax attention over those stored windows. That attention is what does the learning. Soft attention, which lets the machine vote across near neighbours, is its best mode: on a small deterministic finite-state rule it is the most accurate method we tested, with significant margins over Kneser–Ney, LSTMs and Transformers, including tuned and reproducible networks. With B2 off, it also generalises delayed recall to held-out symbol combinations. The temporal B2 attention mostly works against it: when on, it replaces the B1 attention with the recorded successor of the previous state, which is right for exact recurrences and wrong almost everywhere else. Mixing the two instead, a one-line change, removes that harm and makes B2 mildly useful on noisy data. The contrast plasticity ψ has no measurable effect.

Standard methods win as soon as the data are continuous, large and high-entropy, or need memory beyond the window. Reservoir computing and Gaussian processes are orders of magnitude more accurate on chaotic series, and n-grams, LSTMs and a fully trained Transformer remain ahead on text even when Syn²Pre is trained on the full corpus.

On a CPU-only laptop the picture is better than the reference implementation suggests. An engine that gives the same answers is up to 80× faster and trains Syn²Pre on the full text corpus in two hours on one core. Without ψ, exact-match training is effectively free. Its latency is then comparable to an LSTM's and its memory footprint the smallest of the learned models. Syn²Pre is feasible on modest hardware; where it is not accurate, the cause is its inductive bias, not its cost.

The experiment requested in the feedback gives the same picture on a real sequence. Seeing both sides of a gap is worth much more than extra past (a quarter to a third lower error). One frozen LF3 state answers every kind of query, which is a genuine practical convenience. But on hourly household demand simple reference methods are more accurate at every size we tried.

# References

- Barak, B., Edelman, B., Goel, S., Kakade, S., Malach, E., Zhang, C. (2022). Hidden progress in deep learning: SGD learns parities near the computational limit. *NeurIPS*.
- Chen, S. F., Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech & Language* 13(4).
- Delétang, G. et al. (2023). Neural networks and the Chomsky hierarchy. *ICLR*.
- Gauthier, D. J., Bollt, E., Griffith, A., Barbosa, W. A. S. (2021). Next generation reservoir computing. *Nature Communications* 12, 5564.
- Hebrail, G., Berard, A. (2006). Individual household electric power consumption [data set]. UCI Machine Learning Repository, doi:10.24432/C58K54. License CC BY 4.0; used in Experiment 11, averaged to hourly values (`experiments/prep_household.py`).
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

Everything can be regenerated with one command from the project root: `bash run_all.sh` (about 27 hours on 16 threads), or `bash run_all.sh quick` (about 7 hours, reusing the slow Experiment 3 and 4 results). Exact package versions are pinned in `requirements.txt`, and `experiments/README.md` maps every script to the section of this report it produces. `experiments/audit_report.py` recomputes the 237 numbers of the main-text tables from the result files and compares them with this document (0 inconsistencies); `experiments/audit_attention.py` does the same for the tables and headline numbers of Parts 4–5 and of Experiment 11 with its amendment (§3.11), and compares every table and every section’s numbers of the Italian report with this one (543 checks, 0 inconsistencies). The individual stages are:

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
$PY verify_fastsyn.py                                # optimized engine vs original: equivalence and speed-up (~10 min)
$PY exp_attention.py                                # attention ablation, 144 jobs on 15 workers (~2.1 h)
$PY exp_latency.py                                  # latency / memory / throughput, run ALONE on an idle machine (~30 min)
$PY exp10_b2mix.py                                  # Exp. 10: B2 mixed with B1 instead of replacing it (~1 h on 6 workers)
$PY exp9_neural_text.py                             # Exp. 9: neural text baselines without the time cap (8 threads, ~3 h)
$PY analysis_b2mix.py                               # Exp. 9-10 tables (results_extra.md)
$PY -I prep_household.py household.zip             # Exp. 11 data: UCI household power (20.6 MB zip, sha256-checked) -> data/household_hourly.csv
$PY exp11_two_sided.py all                         # Exp. 11: bits check + electricity, one fresh 1-thread process per run (~10 min)
$PY analysis_exp11.py                              # Exp. 11 tables and figures (results_exp11.md)
$PY exp11b_window.py all                           # Exp. 11 amendment: window size chosen on validation, h = 2..24 (~50 min)
$PY analysis_exp11b.py                             # its tables and figure (results_exp11b.md)
$PY exp11c_detail.py all                           # Exp. 11: one detail of the original code changed in memory, identical answers, timing (~25 min)
EXTRA=1 $PY analysis_attn.py                        # Part 4-5 figures and results_attention.md
LANG_REPORT=it EXTRA=1 $PY analysis_attn.py         # the same in Italian (*_it.png, results_attention_it.md)
$PY diagram.py                                      # figures/architecture.png
$PY plots.py                                        # figures/ and results_tables.md (uses analysis_v2.py)
FIG_LANG=it $PY plots.py; FIG_LANG=it $PY diagram.py   # Italian versions of the figures (*_it.png)
$PY audit_attention.py                              # Parts 4-5 and Italian report consistency check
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
| `experiments/fastsyn.py` | optimized Syn²Pre engine, same answers as the original (§5.1) |
| `experiments/verify_fastsyn.py`, `results/verify_fastsyn.json` | equivalence test of the engine against the original |
| `experiments/exp_attention.py`, `results/attn/*.json` | attention ablation (Part 4) |
| `experiments/exp_latency.py`, `results/exp_latency.json` | latency, memory and throughput on the laptop CPU (Part 5) |
| `experiments/analysis_attn.py` | Part 4–5 figures and tables |
| `experiments/exp9_neural_text.py`, `exp10_b2mix.py`, `analysis_b2mix.py` | Experiments 9 (neural text baselines without the time cap) and 10 (B2 mixing), and their tables |
| `results_tables.md` | all tables of Part 3 (also Appendix B) |
| `results_attention.md` | all tables of Parts 4–5 (also Appendix D) |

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
| The attention mechanism was not identified or tested, and efficiency was measured only on the reference implementation | §1.7 (where the attention is), Part 4 (every experiment in eight attention variants), Part 5 (equivalent optimized engine, latency and memory on the laptop CPU) | delayed recall generalises with B2 off (the earlier 0 % held only with B2 on); full text corpus now feasible (2.1 h) |
| The neural text baselines stopped on a time cap; B2's harm was diagnosed but no fix was tested | Experiment 9 (capped runs retrained to convergence, 8 threads) and Experiment 10 (B2 mixed with B1, §4.6) | the Transformer becomes the best text model on the full corpus (70.1 %); mixing removes B2's harm and helps a little on noisy data |
| The project feedback asked for a focused experiment on what the second side of a gap adds, with acquisition and use timed separately, frozen queries verified, and the scope of the SOTA claim stated | Experiment 11 (§3.11), planned in advance with a pilot row (`EXP11_PLAN.md`); §2.12 (scope of the claim) | the second side lowers error by a quarter to a third for every method; one frozen LF3 state answers all masks; on real demand LF3 beats 1-NN but not simple reference methods; the bit check's 100 % needs the test's pair alignment; choosing the window on validation (amendment) changes no conclusion |
| No uncertainty quantification | paired block-bootstrap CIs (Exp. 1, 3), t-intervals (Exp. 2), Wilson intervals (Exp. 4) | "Syn²Pre 53.9 % vs Transformer 53.4 %" type comparisons are now tested rather than ranked |

The qualitative picture (excellent on small finite-state symbolic data, weak on flows, limited on text) is unchanged, with one correction from the attention study: within its window, Syn²Pre with soft attention and B2 off does generalise to unseen combinations; only dependencies beyond the window and length generalisation remain out of reach. The revisions strengthened the first point, corrected several secondary claims, and added three new findings: native infilling is less accurate than dedicated models; the contrast plasticity ψ has no measurable effect; and on the stochastic automaton a tuned LSTM is marginally better than Syn²Pre from 300 tokens, while the parity wins survive tuning.

# Appendix D — Attention ablation and efficiency tables

Generated by `experiments/analysis_attn.py` from `experiments/results/attn/` and `experiments/results/exp_latency.json`.

### Attention ablation — Exp. 1 parity: accuracy ± 95 % CI / calibrated log-loss (nats)

| variant | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| soft, B2 off | 0.764 ±0.014 / 0.49 | 0.910 ±0.009 / 0.29 | 0.938 ±0.008 / 0.27 | 0.945 ±0.005 / 0.23 | 0.945 ±0.005 / 0.22 |
| soft, B2 on | 0.556 ±0.018 / 0.69 | 0.644 ±0.021 / 0.66 | 0.774 ±0.020 / 0.55 | 0.900 ±0.009 / 0.34 | 0.940 ±0.006 / 0.23 |
| exact-match, B2 off | 0.689 ±0.016 / 0.51 | 0.878 ±0.011 / 0.31 | 0.921 ±0.013 / 0.27 | 0.943 ±0.006 / 0.23 | 0.945 ±0.005 / 0.22 |
| exact-match, B2 on | 0.690 ±0.016 / 0.51 | 0.877 ±0.011 / 0.31 | 0.912 ±0.017 / 0.31 | 0.940 ±0.008 / 0.25 | 0.945 ±0.005 / 0.22 |
| top-1, B2 off | 0.707 ±0.020 / 0.63 | 0.896 ±0.010 / 0.34 | 0.922 ±0.015 / 0.28 | 0.941 ±0.008 / 0.23 | 0.945 ±0.005 / 0.21 |
| top-1, B2 on | 0.559 ±0.018 / 0.69 | 0.643 ±0.021 / 0.65 | 0.774 ±0.020 / 0.54 | 0.900 ±0.009 / 0.33 | 0.940 ±0.006 / 0.23 |
| none, B2 off | 0.495 ±0.011 / 0.69 | 0.499 ±0.008 / 0.69 | 0.495 ±0.011 / 0.69 | 0.502 ±0.012 / 0.69 | 0.502 ±0.012 / 0.69 |
| none, B2 on | 0.549 ±0.016 / 0.69 | 0.596 ±0.021 / 0.68 | 0.759 ±0.021 / 0.56 | 0.895 ±0.010 / 0.35 | 0.940 ±0.006 / 0.23 |
| Kneser–Ney n-gram | 0.528 ±0.018 | 0.823 ±0.023 | 0.908 ±0.020 | 0.941 ±0.008 | 0.945 ±0.005 |
| LSTM | 0.567 ±0.016 | 0.613 ±0.015 | 0.812 ±0.022 | 0.897 ±0.011 | 0.936 ±0.006 |
| Transformer | 0.499 ±0.012 | 0.590 ±0.015 | 0.876 ±0.008 | 0.870 ±0.011 | 0.856 ±0.011 |
| Bayes optimum | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 | 0.945 ±0.005 |

### Exp. 1 parity: paired accuracy differences against soft attention with B2 (bold = 95 % CI excludes 0)

| comparison | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| soft, B2 on − soft, B2 off | **-0.208** | **-0.266** | **-0.163** | **-0.045** | **-0.005** |
| soft, B2 on − exact-match, B2 off | **-0.133** | **-0.234** | **-0.147** | **-0.043** | **-0.005** |
| soft, B2 on − exact-match, B2 on | **-0.134** | **-0.233** | **-0.137** | **-0.040** | **-0.004** |
| soft, B2 on − top-1, B2 off | **-0.151** | **-0.252** | **-0.148** | **-0.041** | **-0.005** |
| soft, B2 on − top-1, B2 on | -0.003 | +0.001 | +0.000 | -0.000 | +0.000 |
| soft, B2 on − none, B2 off | **+0.061** | **+0.145** | **+0.279** | **+0.398** | **+0.438** |
| soft, B2 on − none, B2 on | **+0.007** | **+0.048** | **+0.015** | **+0.005** | +0.000 |

### Attention ablation — Exp. 1 pfa: accuracy ± 95 % CI / calibrated log-loss (nats)

| variant | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| soft, B2 off | 0.678 ±0.010 / 0.80 | 0.695 ±0.010 / 0.66 | 0.706 ±0.010 / 0.63 | 0.721 ±0.010 / 0.58 | 0.731 ±0.010 / 0.57 |
| soft, B2 on | 0.639 ±0.011 / 0.87 | 0.676 ±0.012 / 0.72 | 0.688 ±0.011 / 0.69 | 0.718 ±0.011 / 0.59 | 0.724 ±0.010 / 0.57 |
| exact-match, B2 off | 0.661 ±0.010 / 0.82 | 0.693 ±0.011 / 0.67 | 0.704 ±0.011 / 0.64 | 0.721 ±0.010 / 0.58 | 0.730 ±0.010 / 0.56 |
| exact-match, B2 on | 0.673 ±0.009 / 0.81 | 0.697 ±0.011 / 0.67 | 0.706 ±0.011 / 0.64 | 0.722 ±0.010 / 0.58 | 0.730 ±0.010 / 0.56 |
| top-1, B2 off | 0.677 ±0.010 / 0.98 | 0.689 ±0.010 / 0.96 | 0.711 ±0.011 / 0.92 | 0.720 ±0.011 / 0.90 | 0.726 ±0.011 / 0.89 |
| top-1, B2 on | 0.639 ±0.011 / 1.05 | 0.668 ±0.012 / 1.00 | 0.696 ±0.011 / 0.95 | 0.719 ±0.010 / 0.90 | 0.729 ±0.010 / 0.88 |
| none, B2 off | 0.427 ±0.009 / 1.23 | 0.429 ±0.009 / 1.23 | 0.429 ±0.009 / 1.22 | 0.429 ±0.009 / 1.22 | 0.429 ±0.009 / 1.22 |
| none, B2 on | 0.620 ±0.010 / 0.86 | 0.683 ±0.011 / 0.72 | 0.693 ±0.011 / 0.69 | 0.718 ±0.011 / 0.59 | 0.724 ±0.010 / 0.57 |
| Kneser–Ney n-gram | 0.669 ±0.011 | 0.679 ±0.011 | 0.707 ±0.010 | 0.724 ±0.010 | 0.726 ±0.011 |
| LSTM | 0.631 ±0.010 | 0.693 ±0.010 | 0.712 ±0.010 | 0.729 ±0.009 | 0.734 ±0.009 |
| Transformer | 0.491 ±0.012 | 0.629 ±0.011 | 0.708 ±0.010 | 0.725 ±0.010 | 0.733 ±0.009 |
| Bayes optimum | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 | 0.738 ±0.009 |

### Exp. 1 pfa: paired accuracy differences against soft attention with B2 (bold = 95 % CI excludes 0)

| comparison | N=100 | N=300 | N=1000 | N=3000 | N=10000 |
|---|---|---|---|---|---|
| soft, B2 on − soft, B2 off | **-0.038** | **-0.019** | **-0.018** | **-0.003** | **-0.007** |
| soft, B2 on − exact-match, B2 off | **-0.021** | **-0.017** | **-0.017** | **-0.003** | **-0.006** |
| soft, B2 on − exact-match, B2 on | **-0.033** | **-0.021** | **-0.019** | **-0.003** | **-0.006** |
| soft, B2 on − top-1, B2 off | **-0.037** | **-0.013** | **-0.024** | -0.002 | -0.003 |
| soft, B2 on − top-1, B2 on | +0.000 | **+0.008** | **-0.009** | -0.001 | **-0.005** |
| soft, B2 on − none, B2 off | **+0.213** | **+0.247** | **+0.259** | **+0.290** | **+0.295** |
| soft, B2 on − none, B2 on | **+0.020** | **-0.007** | **-0.005** | +0.000 | +0.000 |

### Attention ablation — Exp. 2: one-step NRMSE (geometric mean of 3 seeds) / free-run valid time (Lyapunov times, Lorenz)

| system | variant | N=250 | N=500 | N=1000 | N=2000 | N=4000 |
|---|---|---|---|---|---|---|
| mg0.0 | soft, B2 off | 0.1152 | 0.0565 | 0.0437 | 0.0288 | 0.0188 |
| mg0.0 | soft, B2 on | 0.3907 | 0.2586 | 0.4007 | 0.2346 | 0.2041 |
| mg0.0 | top-1, B2 off | 0.1335 | 0.0736 | 0.0552 | 0.0370 | 0.0240 |
| mg0.0 | top-1, B2 on | 0.3912 | 0.2590 | 0.4008 | 0.2346 | 0.2081 |
| mg0.0 | none, B2 off | 1.0002 | 1.0002 | 1.0000 | 1.0000 | 1.0000 |
| mg0.0 | none, B2 on | 0.3997 | 0.2685 | 0.4049 | 0.2449 | 0.2078 |
| mg0.05 | soft, B2 off | 0.1331 | 0.0937 | 0.0826 | 0.0727 | 0.0679 |
| mg0.05 | soft, B2 on | 0.3582 | 0.2749 | 0.3113 | 0.1890 | 0.1876 |
| mg0.05 | top-1, B2 off | 0.1575 | 0.1182 | 0.1036 | 0.0950 | 0.0886 |
| mg0.05 | top-1, B2 on | 0.3586 | 0.2751 | 0.3115 | 0.1890 | 0.1876 |
| mg0.05 | none, B2 off | 1.0002 | 1.0002 | 1.0000 | 1.0000 | 1.0000 |
| mg0.05 | none, B2 on | 0.3694 | 0.2849 | 0.3141 | 0.1923 | 0.1935 |
| lorenz | soft, B2 off | 0.0912 / 0.9 | 0.0480 / 1.0 | 0.0365 / 1.4 | 0.0229 / 2.0 | 0.0148 / 2.2 |
| lorenz | soft, B2 on | 0.3718 | 0.3956 | 0.4733 | 0.3812 | 0.3950 |
| lorenz | top-1, B2 off | 0.0994 / 0.9 | 0.0556 / 1.1 | 0.0428 / 1.5 | 0.0274 / 2.0 | 0.0188 / 2.1 |
| lorenz | top-1, B2 on | 0.3702 | 0.3968 | 0.4734 | 0.3812 | 0.3950 |
| lorenz | none, B2 off | 0.6546 / 0.0 | 0.6331 / 0.0 | 0.6256 / 0.0 | 0.6183 / 0.0 | 0.6167 / 0.0 |
| lorenz | none, B2 on | 0.3871 | 0.4112 | 0.4912 | 0.4007 | 0.4055 |

### Attention ablation — Exp. 3 text: accuracy / calibrated bpc (window order chosen on validation, coverage)

Syn²Pre now trained up to the full 391k-character corpus with the optimized engine. Baselines: v1 runs (uncalibrated bpc).

| variant | N=2000 | N=8000 | N=32000 | N=128000 | N=391186 |
|---|---|---|---|---|---|
| soft, B2 off | 0.339 / 3.87 (k=3, cov 1.00) | 0.454 / 3.08 (k=3, cov 1.00) | 0.531 / 2.55 (k=3, cov 1.00) | 0.621 / 2.14 (k=4, cov 1.00) | 0.652 / 1.94 (k=4, cov 1.00) |
| soft, B2 on | 0.195 / 4.41 (k=2, cov 1.00) | 0.343 / 3.84 (k=2, cov 1.00) | 0.469 / 3.06 (k=2, cov 1.00) | 0.517 / 2.89 (k=3, cov 1.00) | 0.595 / 2.42 (k=3, cov 1.00) |
| exact-match, B2 off | 0.276 / 3.88 (k=3, cov 0.59) | 0.426 / 3.17 (k=3, cov 0.82) | 0.513 / 2.62 (k=3, cov 0.92) | 0.577 / 2.12 (k=3, cov 0.98) | 0.646 / 1.96 (k=4, cov 0.98) |
| exact-match, B2 on | 0.339 / 3.81 (k=2, cov 0.90) | 0.453 / 3.19 (k=3, cov 0.82) | 0.530 / 2.59 (k=2, cov 0.97) | 0.624 / 2.11 (k=3, cov 0.98) | 0.671 / 1.93 (k=4, cov 0.98) |
| top-1, B2 off | 0.325 / 4.07 (k=3, cov 1.00) | 0.445 / 3.62 (k=4, cov 1.00) | 0.534 / 3.27 (k=4, cov 1.00) | 0.617 / 2.80 (k=4, cov 1.00) | 0.650 / 2.61 (k=4, cov 1.00) |
| top-1, B2 on | 0.196 / 4.44 (k=2, cov 1.00) | 0.341 / 3.98 (k=2, cov 1.00) | 0.468 / 3.57 (k=2, cov 1.00) | 0.518 / 3.27 (k=3, cov 1.00) | 0.572 / 3.03 (k=4, cov 1.00) |
| none, B2 off | 0.151 / 4.58 (k=3, cov 1.00) | 0.151 / 4.51 (k=4, cov 1.00) | 0.151 / 4.54 (k=4, cov 1.00) | 0.151 / 4.50 (k=4, cov 1.00) | 0.151 / 4.45 (k=4, cov 1.00) |
| none, B2 on | 0.176 / 4.45 (k=2, cov 1.00) | 0.323 / 3.90 (k=2, cov 1.00) | 0.462 / 3.09 (k=2, cov 1.00) | 0.499 / 3.02 (k=3, cov 1.00) | 0.581 / 2.49 (k=3, cov 1.00) |
| Kneser–Ney n-gram | 0.367 / 3.47 | 0.512 / 2.76 | 0.588 / 2.21 | 0.644 / 1.78 | 0.697 / 1.52 |
| LSTM | 0.310 / 4.69 | 0.457 / 3.01 | 0.565 / 2.31 | 0.641 / 1.75 | 0.698 / 1.46 |
| Transformer | 0.222 / 4.11 | 0.345 / 3.54 | 0.534 / 2.62 | 0.614 / 1.83 | 0.615 / 1.79 |

### Exp. 3: training time of the optimized engine (s, one thread) and stored witnesses

| N | order | train s | witnesses |
|---|---|---|---|
| 2000 | 2 | 2 | 792 |
| 2000 | 3 | 3 | 1097 |
| 2000 | 4 | 4 | 1282 |
| 8000 | 2 | 18 | 1638 |
| 8000 | 3 | 33 | 2844 |
| 8000 | 4 | 54 | 3772 |
| 32000 | 2 | 157 | 2906 |
| 32000 | 3 | 410 | 6533 |
| 32000 | 4 | 705 | 10253 |
| 128000 | 3 | 2670 | 14079 |
| 128000 | 4 | 3875 | 25954 |
| 391186 | 3 | 7442 | 24643 |
| 391186 | 4 | 12007 | 49395 |

### Attention ablation — Exp. 4: episodes fully correct (seen / unseen combinations, or n ≤ 12 / n = 13…24), mean of 3 seeds

| task | T / n | window | variant | A | B |
|---|---|---|---|---|---|
| counting | 12 | 2 | soft, B2 off | 0.00 | 0.00 |
| counting | 12 | 2 | soft, B2 on | 0.08 | 0.00 |
| counting | 12 | 2 | exact-match, B2 off | 0.00 | 0.00 |
| counting | 12 | 2 | exact-match, B2 on | 0.08 | 0.00 |
| counting | 12 | 2 | top-1, B2 off | 0.00 | 0.00 |
| counting | 12 | 2 | top-1, B2 on | 0.08 | 0.00 |
| counting | 12 | 2 | none, B2 off | 0.00 | 0.00 |
| counting | 12 | 2 | none, B2 on | 0.08 | 0.00 |
| counting | 12 | 4 | soft, B2 off | 0.08 | 0.00 |
| counting | 12 | 4 | soft, B2 on | 0.17 | 0.00 |
| counting | 12 | 4 | exact-match, B2 off | 0.08 | 0.00 |
| counting | 12 | 4 | exact-match, B2 on | 0.17 | 0.00 |
| counting | 12 | 4 | top-1, B2 off | 0.08 | 0.00 |
| counting | 12 | 4 | top-1, B2 on | 0.17 | 0.00 |
| counting | 12 | 4 | none, B2 off | 0.00 | 0.00 |
| counting | 12 | 4 | none, B2 on | 0.17 | 0.00 |
| counting | 12 | 8 | soft, B2 off | 0.25 | 0.00 |
| counting | 12 | 8 | soft, B2 on | 0.33 | 0.00 |
| counting | 12 | 8 | exact-match, B2 off | 0.25 | 0.00 |
| counting | 12 | 8 | exact-match, B2 on | 0.33 | 0.00 |
| counting | 12 | 8 | top-1, B2 off | 0.25 | 0.00 |
| counting | 12 | 8 | top-1, B2 on | 0.33 | 0.00 |
| counting | 12 | 8 | none, B2 off | 0.00 | 0.00 |
| counting | 12 | 8 | none, B2 on | 0.33 | 0.00 |
| counting | 12 | 16 | soft, B2 off | 0.67 | 0.00 |
| counting | 12 | 16 | soft, B2 on | 0.75 | 0.00 |
| counting | 12 | 16 | exact-match, B2 off | 0.67 | 0.00 |
| counting | 12 | 16 | exact-match, B2 on | 0.75 | 0.00 |
| counting | 12 | 16 | top-1, B2 off | 0.67 | 0.00 |
| counting | 12 | 16 | top-1, B2 on | 0.75 | 0.00 |
| counting | 12 | 16 | none, B2 off | 0.00 | 0.00 |
| counting | 12 | 16 | none, B2 on | 0.75 | 0.00 |
| counting | 12 | 25 | soft, B2 off | 1.00 | 0.00 |
| counting | 12 | 25 | soft, B2 on | 1.00 | 0.00 |
| counting | 12 | 25 | exact-match, B2 off | 1.00 | 0.00 |
| counting | 12 | 25 | exact-match, B2 on | 1.00 | 0.00 |
| counting | 12 | 25 | top-1, B2 off | 1.00 | 0.00 |
| counting | 12 | 25 | top-1, B2 on | 1.00 | 0.00 |
| counting | 12 | 25 | none, B2 off | 0.00 | 0.00 |
| counting | 12 | 25 | none, B2 on | 1.00 | 0.00 |
| recall | 0 | 4 | soft, B2 off | 1.00 | 1.00 |
| recall | 0 | 4 | soft, B2 on | 1.00 | 0.00 |
| recall | 0 | 4 | exact-match, B2 off | 1.00 | 0.00 |
| recall | 0 | 4 | exact-match, B2 on | 1.00 | 0.00 |
| recall | 0 | 4 | top-1, B2 off | 1.00 | 0.00 |
| recall | 0 | 4 | top-1, B2 on | 1.00 | 0.00 |
| recall | 0 | 4 | none, B2 off | 0.00 | 0.05 |
| recall | 0 | 4 | none, B2 on | 1.00 | 0.00 |
| recall | 0 | 8 | soft, B2 off | 1.00 | 0.00 |
| recall | 0 | 8 | soft, B2 on | 1.00 | 0.00 |
| recall | 0 | 8 | exact-match, B2 off | 1.00 | 0.00 |
| recall | 0 | 8 | exact-match, B2 on | 1.00 | 0.00 |
| recall | 0 | 8 | top-1, B2 off | 1.00 | 0.00 |
| recall | 0 | 8 | top-1, B2 on | 1.00 | 0.00 |
| recall | 0 | 8 | none, B2 off | 0.00 | 0.05 |
| recall | 0 | 8 | none, B2 on | 1.00 | 0.00 |
| recall | 5 | 4 | soft, B2 off | 0.03 | 0.00 |
| recall | 5 | 4 | soft, B2 on | 0.03 | 0.00 |
| recall | 5 | 4 | exact-match, B2 off | 0.01 | 0.00 |
| recall | 5 | 4 | exact-match, B2 on | 0.01 | 0.00 |
| recall | 5 | 4 | top-1, B2 off | 0.03 | 0.00 |
| recall | 5 | 4 | top-1, B2 on | 0.03 | 0.00 |
| recall | 5 | 4 | none, B2 off | 0.00 | 0.00 |
| recall | 5 | 4 | none, B2 on | 0.02 | 0.00 |
| recall | 5 | 8 | soft, B2 off | 0.11 | 0.00 |
| recall | 5 | 8 | soft, B2 on | 1.00 | 0.00 |
| recall | 5 | 8 | exact-match, B2 off | 0.09 | 0.00 |
| recall | 5 | 8 | exact-match, B2 on | 1.00 | 0.00 |
| recall | 5 | 8 | top-1, B2 off | 0.11 | 0.00 |
| recall | 5 | 8 | top-1, B2 on | 1.00 | 0.00 |
| recall | 5 | 8 | none, B2 off | 0.00 | 0.00 |
| recall | 5 | 8 | none, B2 on | 1.00 | 0.00 |
| recall | 5 | 9 | soft, B2 off | 1.00 | 1.00 |
| recall | 5 | 9 | soft, B2 on | 1.00 | 0.00 |
| recall | 5 | 9 | exact-match, B2 off | 1.00 | 0.00 |
| recall | 5 | 9 | exact-match, B2 on | 1.00 | 0.00 |
| recall | 5 | 9 | top-1, B2 off | 1.00 | 0.00 |
| recall | 5 | 9 | top-1, B2 on | 1.00 | 0.00 |
| recall | 5 | 9 | none, B2 off | 0.00 | 0.00 |
| recall | 5 | 9 | none, B2 on | 1.00 | 0.00 |
| recall | 20 | 4 | soft, B2 off | 0.03 | 0.00 |
| recall | 20 | 4 | soft, B2 on | 0.03 | 0.00 |
| recall | 20 | 4 | exact-match, B2 off | 0.01 | 0.00 |
| recall | 20 | 4 | exact-match, B2 on | 0.01 | 0.00 |
| recall | 20 | 4 | top-1, B2 off | 0.03 | 0.00 |
| recall | 20 | 4 | top-1, B2 on | 0.03 | 0.00 |
| recall | 20 | 4 | none, B2 off | 0.00 | 0.00 |
| recall | 20 | 4 | none, B2 on | 0.02 | 0.00 |
| recall | 20 | 8 | soft, B2 off | 0.03 | 0.00 |
| recall | 20 | 8 | soft, B2 on | 0.03 | 0.00 |
| recall | 20 | 8 | exact-match, B2 off | 0.01 | 0.00 |
| recall | 20 | 8 | exact-match, B2 on | 0.01 | 0.00 |
| recall | 20 | 8 | top-1, B2 off | 0.03 | 0.00 |
| recall | 20 | 8 | top-1, B2 on | 0.03 | 0.00 |
| recall | 20 | 8 | none, B2 off | 0.00 | 0.00 |
| recall | 20 | 8 | none, B2 on | 0.02 | 0.00 |
| recall | 20 | 24 | soft, B2 off | 1.00 | 1.00 |
| recall | 20 | 24 | soft, B2 on | 1.00 | 0.00 |
| recall | 20 | 24 | exact-match, B2 off | 1.00 | 0.00 |
| recall | 20 | 24 | exact-match, B2 on | 1.00 | 0.00 |
| recall | 20 | 24 | top-1, B2 off | 1.00 | 0.00 |
| recall | 20 | 24 | top-1, B2 on | 1.00 | 0.00 |
| recall | 20 | 24 | none, B2 off | 0.00 | 0.00 |
| recall | 20 | 24 | none, B2 on | 1.00 | 0.00 |
| recall | 50 | 4 | soft, B2 off | 0.03 | 0.00 |
| recall | 50 | 4 | soft, B2 on | 0.03 | 0.00 |
| recall | 50 | 4 | exact-match, B2 off | 0.01 | 0.00 |
| recall | 50 | 4 | exact-match, B2 on | 0.01 | 0.00 |
| recall | 50 | 4 | top-1, B2 off | 0.03 | 0.00 |
| recall | 50 | 4 | top-1, B2 on | 0.03 | 0.00 |
| recall | 50 | 4 | none, B2 off | 0.00 | 0.00 |
| recall | 50 | 4 | none, B2 on | 0.02 | 0.00 |
| recall | 50 | 8 | soft, B2 off | 0.03 | 0.00 |
| recall | 50 | 8 | soft, B2 on | 0.03 | 0.00 |
| recall | 50 | 8 | exact-match, B2 off | 0.01 | 0.00 |
| recall | 50 | 8 | exact-match, B2 on | 0.01 | 0.00 |
| recall | 50 | 8 | top-1, B2 off | 0.03 | 0.00 |
| recall | 50 | 8 | top-1, B2 on | 0.03 | 0.00 |
| recall | 50 | 8 | none, B2 off | 0.00 | 0.00 |
| recall | 50 | 8 | none, B2 on | 0.02 | 0.00 |
| recall | 50 | 54 | soft, B2 off | 1.00 | 1.00 |
| recall | 50 | 54 | soft, B2 on | 1.00 | 0.00 |
| recall | 50 | 54 | exact-match, B2 off | 1.00 | 0.00 |
| recall | 50 | 54 | exact-match, B2 on | 1.00 | 0.00 |
| recall | 50 | 54 | top-1, B2 off | 1.00 | 0.00 |
| recall | 50 | 54 | top-1, B2 on | 1.00 | 0.00 |
| recall | 50 | 54 | none, B2 off | 0.00 | 0.00 |
| recall | 50 | 54 | none, B2 on | 1.00 | 0.00 |

### Attention ablation — Exp. 6 infilling accuracy (8-token window; _local = 5-token window)

| model | N=300 | N=1000 | N=3000 |
|---|---|---|---|
| oracle | 0.885 ±0.006 | 0.881 ±0.007 | 0.880 ±0.006 |
| bilstm_mlm | 0.848 ±0.008 | 0.867 ±0.007 | 0.878 ±0.007 |
| hard | 0.658 ±0.008 | 0.774 ±0.007 | 0.845 ±0.008 |
| hard_local | 0.801 ±0.008 | 0.839 ±0.007 | 0.847 ±0.007 |
| kn_bayes | 0.850 ±0.007 | 0.864 ±0.007 | 0.876 ±0.007 |
| none | 0.429 ±0.010 | 0.434 ±0.010 | 0.430 ±0.010 |
| none_local | 0.429 ±0.010 | 0.434 ±0.010 | 0.430 ±0.010 |
| soft | 0.776 ±0.008 | 0.824 ±0.007 | 0.860 ±0.008 |
| soft_local | 0.816 ±0.008 | 0.830 ±0.007 | 0.847 ±0.008 |
| top1 | 0.765 ±0.008 | 0.817 ±0.007 | 0.858 ±0.008 |
| top1_local | 0.811 ±0.008 | 0.830 ±0.007 | 0.847 ±0.008 |
| transformer_mlm | 0.830 ±0.007 | 0.862 ±0.007 | 0.864 ±0.007 |

### Latency, memory and throughput on the laptop CPU (idle machine, mains power, performance governor; one fresh process per row)

| task | method | train s | s / step | p50 ms | p95 ms | MB | q/s (16 proc) | speed-up |
|---|---|---|---|---|---|---|---|---|
| parity_1000 | syn2pre_original_soft_indep | 0.766 | – | 0.379 | 0.439 | 0.801 | – | – |
| parity_1000 | syn2pre_fast_soft_indep | 0.285 | – | 0.104 | 0.129 | 0.832 | – | – |
| parity_1000 | syn2pre_original_hard_indep | 0.762 | – | 0.35 | 0.417 | 0.984 | – | – |
| parity_1000 | syn2pre_fast_hard_indep | 0.287 | – | 0.0319 | 0.0392 | 1.08 | – | – |
| parity_1000 | syn2pre_original_soft_live | 0.78 | – | 1.15 | 1.27 | 0.727 | – | – |
| parity_1000 | syn2pre_fast_soft_live | 0.282 | – | 0.302 | 0.345 | 0.922 | – | – |
| parity_1000 | syn2pre_original_hard_live | 0.772 | – | 1.06 | 1.18 | 0.844 | – | – |
| parity_1000 | syn2pre_fast_hard_live | 0.282 | – | 0.136 | 0.174 | 1.04 | – | – |
| parity_1000 | syn2pre_fast_top1_indep | 0.293 | – | 0.105 | 0.171 | 0.742 | – | – |
| parity_1000 | syn2pre_fast_none_indep | 0.287 | – | 0.031 | 0.0401 | 0.867 | – | – |
| parity_1000 | syn2pre_fast_nopsi_hard_indep | 0.00507 | – | 0.0322 | 0.046 | 0.43 | – | – |
| parity_1000 | syn2pre_fast_nopsi_hard_live | 0.00419 | – | 0.138 | 0.181 | 0.43 | – | – |
| parity_1000 | kneser_ney | 0.00257 | – | 0.0197 | 0.0205 | 0 | – | – |
| parity_1000 | lstm_1thr | – | 0.0196 | 0.157 | 0.2 | 183 | – | – |
| parity_1000 | lstm_8thr | – | 0.0105 | 0.161 | 0.175 | 181 | – | – |
| parity_1000 | lstm_16thr | – | 0.0142 | 0.193 | 0.254 | 182 | – | – |
| parity_1000 | transformer_1thr | – | 0.0545 | 0.594 | 0.654 | 214 | – | – |
| parity_1000 | transformer_8thr | – | 0.0327 | 0.455 | 0.513 | 218 | – | – |
| parity_1000 | transformer_16thr | – | 0.0477 | 0.582 | 1.01 | 220 | – | – |
| text_2000 | syn2pre_original_soft_indep | 7.32 | – | 3.4 | 3.71 | 10.4 | – | – |
| text_2000 | syn2pre_fast_soft_indep | 0.945 | – | 0.2 | 0.219 | 2.13 | – | – |
| text_2000 | syn2pre_original_hard_indep | 7.16 | – | 2.92 | 3.53 | 10.2 | – | – |
| text_2000 | syn2pre_fast_hard_indep | 0.939 | – | 0.0388 | 0.0424 | 2.07 | – | – |
| text_2000 | syn2pre_original_soft_live | 7.21 | – | 9.24 | 10.4 | 10.2 | – | – |
| text_2000 | syn2pre_fast_soft_live | 0.935 | – | 0.638 | 0.686 | 2.14 | – | – |
| text_2000 | syn2pre_original_hard_live | 7.17 | – | 6.22 | 9.26 | 10.4 | – | – |
| text_2000 | syn2pre_fast_hard_live | 0.941 | – | 0.0771 | 0.213 | 2.31 | – | – |
| text_2000 | syn2pre_fast_top1_indep | 0.932 | – | 0.198 | 0.213 | 2.24 | – | – |
| text_2000 | syn2pre_fast_none_indep | 0.935 | – | 0.0406 | 0.0461 | 2.13 | – | – |
| text_2000 | syn2pre_fast_nopsi_hard_indep | 0.0119 | – | 0.039 | 0.0458 | 0.949 | – | – |
| text_2000 | syn2pre_fast_nopsi_hard_live | 0.0119 | – | 0.0709 | 0.212 | 1.07 | – | – |
| text_2000 | kneser_ney | 0.00822 | – | 0.0258 | 0.0344 | 0.668 | – | – |
| text_2000 | lstm_1thr | – | 0.312 | 0.41 | 0.431 | 294 | – | – |
| text_2000 | lstm_8thr | – | 0.0935 | 0.254 | 0.286 | 292 | – | – |
| text_2000 | lstm_16thr | – | 0.11 | 0.297 | 0.327 | 295 | – | – |
| text_2000 | transformer_1thr | – | 0.51 | 3.85 | 3.97 | 578 | – | – |
| text_2000 | transformer_8thr | – | 0.271 | 1.6 | 1.69 | 592 | – | – |
| text_2000 | transformer_16thr | – | 0.33 | 1.88 | 1.97 | 592 | – | – |
| text_32000 | syn2pre_fast_soft_indep | 88.9 | – | 0.782 | 0.838 | 14.7 | – | – |
| text_32000 | syn2pre_fast_hard_indep | 78.4 | – | 0.134 | 0.153 | 14.9 | – | – |
| text_32000 | syn2pre_fast_soft_live | 86.7 | – | 2.85 | 2.96 | 14.9 | – | – |
| text_32000 | syn2pre_fast_hard_live | 87.3 | – | 0.692 | 0.708 | 15.9 | – | – |
| text_32000 | syn2pre_fast_top1_indep | 87.1 | – | 0.781 | 0.839 | 14.8 | – | – |
| text_32000 | syn2pre_fast_none_indep | 80.5 | – | 0.301 | 0.323 | 15.8 | – | – |
| text_32000 | syn2pre_fast_nopsi_hard_indep | 0.435 | – | 0.204 | 0.243 | 11.6 | – | – |
| text_32000 | syn2pre_fast_nopsi_hard_live | 0.45 | – | 1.74 | 1.81 | 11.9 | – | – |
| text_32000 | kneser_ney | 0.215 | – | 0.0886 | 0.126 | 8.18 | – | – |
| text_32000 | lstm_1thr | – | 0.324 | 0.404 | 0.426 | 296 | – | – |
| text_32000 | lstm_8thr | – | 0.0943 | 0.261 | 0.306 | 290 | – | – |
| text_32000 | lstm_16thr | – | 0.109 | 0.303 | 0.35 | 298 | – | – |
| text_32000 | transformer_1thr | – | 0.508 | 3.92 | 3.98 | 597 | – | – |
| text_32000 | transformer_8thr | – | 0.316 | 3.14 | 3.31 | 589 | – | – |
| text_32000 | transformer_16thr | – | 0.322 | 1.84 | 1.93 | 584 | – | – |
| text_32000 | syn2pre_fast_soft_parallel16 | – | – | – | – | – | 3.72e+03 | 2.94 |
| text_32000 | syn2pre_fast_hard_parallel16 | – | – | – | – | – | 7.85e+04 | 6.18 |
| mg_2000 | syn2pre_original_soft_indep | 4.96 | – | 1.15 | 1.17 | 0 | – | – |
| mg_2000 | syn2pre_fast_soft_indep | 0.876 | – | 0.204 | 0.215 | 0 | – | – |
| mg_2000 | syn2pre_original_soft_live | 4.97 | – | 4.39 | 5.53 | 0 | – | – |
| mg_2000 | syn2pre_fast_soft_live | 0.889 | – | 0.983 | 1.04 | 0 | – | – |
| mg_2000 | gp | 15.7 | – | 0.105 | 0.114 | 571 | – | – |
| mg_2000 | nvar | 0.00935 | – | 0.193 | 0.208 | 1.29 | – | – |
| mg_2000 | esn | 0.204 | – | 0.0415 | 0.0576 | 25.2 | – | – |

## Experiments 9 and 10

Generated by `experiments/analysis_b2mix.py` from `experiments/results/b2mix/` and `experiments/results/exp9_neural_text.json`.

### Exp. 10 — B2 mixing on the finite-state sources: test accuracy (mean of 3 seeds); paired 95 % CI, bold = excludes 0

**sparse parity, attention soft**

| N | B2 off | B2 replaces (original) | B2 mixed | β chosen (3 seeds) | mixed − original (points) | mixed − off (points) |
|---|---|---|---|---|---|---|
| 100 | 0.764 | 0.556 | 0.764 | 0.0, 0.0, 0.0 | **+20.8 [+19.2, +22.5]** | +0.0 [+0.0, +0.0] |
| 300 | 0.910 | 0.644 | 0.908 | 0.75, 0.0, 0.0 | **+26.4 [+24.6, +28.5]** | -0.2 [-1.0, +0.2] |
| 1000 | 0.938 | 0.774 | 0.920 | 0.9, 0.9, 0.0 | **+14.6 [+12.9, +16.4]** | **-1.7 [-3.0, -0.8]** |
| 3000 | 0.945 | 0.900 | 0.944 | 0.0, 0.25, 0.75 | **+4.4 [+3.7, +5.2]** | **-0.1 [-0.1, -0.0]** |
| 10000 | 0.945 | 0.940 | 0.945 | 0.1, 0.1, 0.5 | **+0.4 [+0.2, +0.7]** | -0.0 [-0.1, +0.0] |

**sparse parity, attention exact-match**

| N | B2 off | B2 replaces (original) | B2 mixed | β chosen (3 seeds) | mixed − original (points) | mixed − off (points) |
|---|---|---|---|---|---|---|
| 100 | 0.689 | 0.690 | 0.690 | 1.0, 0.0, 0.0 | +0.0 [+0.0, +0.0] | **+0.1 [+0.1, +0.2]** |
| 300 | 0.878 | 0.877 | 0.878 | 1.0, 0.0, 0.0 | **+0.1 [+0.1, +0.2]** | +0.0 [+0.0, +0.0] |
| 1000 | 0.921 | 0.912 | 0.912 | 0.9, 0.9, 1.0 | +0.0 [+0.0, +0.0] | **-0.9 [-1.5, -0.4]** |
| 3000 | 0.943 | 0.940 | 0.942 | 0.5, 0.25, 1.0 | +0.2 [+0.0, +0.6] | **-0.1 [-0.1, -0.0]** |
| 10000 | 0.945 | 0.945 | 0.945 | 0.25, 0.1, 0.5 | +0.0 [+0.0, +0.0] | -0.0 [-0.1, +0.0] |

**noisy automaton, attention soft**

| N | B2 off | B2 replaces (original) | B2 mixed | β chosen (3 seeds) | mixed − original (points) | mixed − off (points) |
|---|---|---|---|---|---|---|
| 100 | 0.678 | 0.639 | 0.666 | 0.75, 0.75, 0.25 | **+2.7 [+2.0, +3.3]** | **-1.1 [-1.7, -0.6]** |
| 300 | 0.695 | 0.676 | 0.695 | 0.9, 0.25, 0.25 | **+2.0 [+1.4, +2.4]** | +0.1 [-0.3, +0.4] |
| 1000 | 0.706 | 0.688 | 0.713 | 0.0, 0.25, 0.5 | **+2.5 [+2.1, +3.0]** | **+0.7 [+0.4, +1.1]** |
| 3000 | 0.721 | 0.718 | 0.725 | 1.0, 0.5, 0.75 | **+0.6 [+0.3, +0.9]** | **+0.3 [+0.0, +0.5]** |
| 10000 | 0.731 | 0.724 | 0.731 | 1.0, 0.75, 0.75 | **+0.7 [+0.4, +1.0]** | +0.0 [-0.3, +0.4] |

**noisy automaton, attention exact-match**

| N | B2 off | B2 replaces (original) | B2 mixed | β chosen (3 seeds) | mixed − original (points) | mixed − off (points) |
|---|---|---|---|---|---|---|
| 100 | 0.661 | 0.673 | 0.681 | 0.75, 0.75, 0.75 | **+0.9 [+0.6, +1.1]** | **+2.1 [+1.7, +2.4]** |
| 300 | 0.693 | 0.697 | 0.699 | 0.9, 0.75, 0.25 | +0.2 [-0.1, +0.6] | **+0.6 [+0.2, +0.9]** |
| 1000 | 0.704 | 0.706 | 0.711 | 0.75, 0.5, 0.5 | **+0.5 [+0.1, +0.8]** | **+0.6 [+0.3, +1.0]** |
| 3000 | 0.721 | 0.722 | 0.725 | 0.1, 0.5, 0.75 | **+0.3 [+0.0, +0.5]** | **+0.3 [+0.1, +0.6]** |
| 10000 | 0.730 | 0.730 | 0.731 | 1.0, 0.75, 0.75 | +0.1 [-0.1, +0.3] | +0.1 [-0.1, +0.3] |

### Exp. 10 — B2 mixing on chaotic series: one-step NRMSE, soft attention (geometric mean of 3 seeds)

| series | N | B2 off | B2 replaces (original) | B2 mixed | β chosen |
|---|---|---|---|---|---|
| Mackey–Glass | 250 | 0.1152 | 0.3907 | 0.1080 | 0.5, 0.75, 0.25 |
| Mackey–Glass | 1000 | 0.0437 | 0.4007 | 0.0422 | 0.25, 0.5, 0.25 |
| Mackey–Glass | 4000 | 0.0188 | 0.2041 | 0.0189 | 0.5, 0.25, 0.25 |
| Mackey–Glass, 5 % noise | 250 | 0.1331 | 0.3582 | 0.1198 | 0.5, 0.9, 0.5 |
| Mackey–Glass, 5 % noise | 1000 | 0.0826 | 0.3113 | 0.0670 | 0.75, 0.75, 0.75 |
| Mackey–Glass, 5 % noise | 4000 | 0.0679 | 0.1876 | 0.0533 | 0.75, 0.75, 0.75 |
| Lorenz-63 | 250 | 0.0912 | 0.3718 | 0.0912 | 0.0, 0.0, 0.0 |
| Lorenz-63 | 1000 | 0.0365 | 0.4733 | 0.0365 | 0.0, 0.0, 0.0 |
| Lorenz-63 | 4000 | 0.0148 | 0.3950 | 0.0148 | 0.0, 0.0, 0.0 |

### Exp. 10 — B2 mixing on delayed recall (window T + 4): episodes fully recalled, seen / unseen combinations, mean of 3 seeds

| T | attention | β = 0.0 | β = 0.1 | β = 0.25 | β = 0.5 | β = 0.75 | β = 0.9 | β = 1.0 |
|---|---|---|---|---|---|---|---|---|
| 5 | soft | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| 5 | exact-match | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| 20 | soft | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |
| 20 | exact-match | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 |

### Exp. 9 — neural text baselines without the wall-clock cap (8 threads, early stopping)

| model | N | acc. (Exp. 3) | bpc (Exp. 3) | steps (Exp. 3) | acc. (no cap) | bpc (no cap) | steps (no cap) | stopped by |
|---|---|---|---|---|---|---|---|---|
| LSTM | 391186 | 0.698 | 1.46 | 2300 | 0.692 | 1.46 | 2300 | early stopping |
| Transformer | 391186 | 0.615 | 1.79 | 1000 | 0.701 | 1.45 | 7000 | early stopping |
| Transformer | 128000 | 0.614 | 1.83 | 1100 | 0.643 | 1.80 | 3100 | early stopping |
| Transformer | 32000 | 0.534 | 2.62 | 1100 | 0.534 | 2.62 | 1700 | early stopping |
| Transformer | 8000 | 0.345 | 3.54 | 1100 | 0.345 | 3.54 | 1300 | early stopping |
| Transformer | 2000 | 0.222 | 4.11 | 1100 | 0.222 | 4.11 | 1100 | early stopping |

## Experiment 11

Generated by `experiments/analysis_exp11.py` from `experiments/results/exp11/`.

Machine: AMD Ryzen 7 5825U with Radeon Graphics, 16 logical CPUs, 15.0 GB visible RAM; Python 3.12.3, numpy 2.5.4; Linux-7.0.0-44-generic-x86_64-with-glibc2.39; 1 thread for every method; limits 30 min and 4 GB per run; Syn2Pre checksums ok: True.

### Exp. 11 — Part 1: controlled check (repeated bits; accuracy on the first bit of each pair)
**N = 250 training windows** (mean of 3 seeds, range in brackets when the seeds differ)

| method | (i) all offsets: A | (i) B | (i) C | (ii) aligned: A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|
| LF3, soft attention | 50.3 % (49.6 %–51.2 %) | 95.8 % (87.3 %–100.0 %) | 50.1 % (50.0 %–50.1 %) | 49.5 % (48.8 %–50.1 %) | 100.0 % | 49.4 % (48.8 %–49.7 %) |
| LF3, exact-match | 50.3 % (49.6 %–51.2 %) | 87.7 % (87.3 %–88.1 %) | 50.1 % (50.0 %–50.1 %) | 49.0 % (48.2 %–50.1 %) | 100.0 % | 49.4 % (48.8 %–49.7 %) |
| LF3, top-1 | 49.8 % (48.9 %–50.8 %) | 87.5 % (75.3 %–100.0 %) | 49.6 % (48.9 %–50.0 %) | 49.4 % (48.2 %–50.9 %) | 100.0 % | 50.0 % (49.6 %–50.2 %) |
| LF3, no attention | 49.7 % (48.9 %–50.2 %) | 49.7 % (48.9 %–50.2 %) | 49.7 % (48.9 %–50.2 %) | 49.8 % (48.8 %–50.3 %) | 49.8 % (48.8 %–50.3 %) | 49.8 % (48.8 %–50.3 %) |
| 1-nearest neighbour | 50.3 % (49.6 %–51.2 %) | 87.7 % (87.3 %–88.1 %) | 50.1 % (50.0 %–50.1 %) | 49.3 % (48.8 %–50.1 %) | 100.0 % | 49.4 % (48.8 %–49.7 %) |
| copy the next bit (B only) | – | 100.0 % | – | – | 100.0 % | – |

**N = 500 training windows** (mean of 3 seeds, range in brackets when the seeds differ)

| method | (i) all offsets: A | (i) B | (i) C | (ii) aligned: A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|
| LF3, soft attention | 50.3 % (49.7 %–51.3 %) | 87.6 % (87.4 %–88.0 %) | 50.0 % (49.7 %–50.2 %) | 49.3 % (48.6 %–50.4 %) | 100.0 % | 49.5 % (49.1 %–50.0 %) |
| LF3, exact-match | 50.3 % (49.8 %–50.9 %) | 87.6 % (87.4 %–88.0 %) | 50.0 % (49.7 %–50.2 %) | 49.3 % (48.6 %–50.4 %) | 100.0 % | 49.5 % (49.1 %–50.0 %) |
| LF3, top-1 | 50.1 % (48.8 %–51.7 %) | 87.6 % (75.4 %–100.0 %) | 49.6 % (48.8 %–50.2 %) | 50.0 % (49.6 %–50.8 %) | 100.0 % | 49.5 % (49.1 %–50.0 %) |
| LF3, no attention | 49.8 % (48.8 %–50.3 %) | 49.8 % (48.8 %–50.3 %) | 49.8 % (48.8 %–50.3 %) | 49.6 % (49.4 %–50.0 %) | 49.6 % (49.4 %–50.0 %) | 49.6 % (49.4 %–50.0 %) |
| 1-nearest neighbour | 50.5 % (50.0 %–50.9 %) | 87.6 % (87.4 %–88.0 %) | 50.0 % (49.7 %–50.2 %) | 49.2 % (48.6 %–50.0 %) | 100.0 % | 49.5 % (49.1 %–50.0 %) |
| copy the next bit (B only) | – | 100.0 % | – | – | 100.0 % | – |

**N = 1000 training windows** (mean of 3 seeds, range in brackets when the seeds differ)

| method | (i) all offsets: A | (i) B | (i) C | (ii) aligned: A | (ii) B | (ii) C |
|---|---|---|---|---|---|---|
| LF3, soft attention | 50.8 % (50.0 %–51.4 %) | 87.6 % (87.2 %–88.0 %) | 50.5 % (50.0 %–50.9 %) | 50.7 % (48.4 %–52.8 %) | 100.0 % | 49.2 % (48.4 %–50.2 %) |
| LF3, exact-match | 51.0 % (50.0 %–52.2 %) | 87.7 % (87.2 %–88.0 %) | 50.5 % (50.0 %–50.9 %) | 49.3 % (48.4 %–51.0 %) | 100.0 % | 49.7 % (48.4 %–50.7 %) |
| LF3, top-1 | 51.1 % (50.8 %–51.4 %) | 91.6 % (87.2 %–100.0 %) | 50.5 % (50.0 %–50.9 %) | 50.4 % (49.1 %–51.6 %) | 100.0 % | 49.6 % (48.4 %–50.3 %) |
| LF3, no attention | 49.6 % (49.5 %–50.0 %) | 49.6 % (49.5 %–50.0 %) | 49.6 % (49.5 %–50.0 %) | 49.6 % (48.4 %–50.3 %) | 49.6 % (48.4 %–50.3 %) | 49.6 % (48.4 %–50.3 %) |
| 1-nearest neighbour | 50.9 % (50.0 %–51.8 %) | 87.7 % (87.2 %–88.0 %) | 50.5 % (50.0 %–50.9 %) | 49.3 % (48.4 %–51.0 %) | 100.0 % | 49.5 % (48.4 %–50.2 %) |
| copy the next bit (B only) | – | 100.0 % | – | – | 100.0 % | – |

Frozen state: 18 of 18 LF3 checkpoints unchanged after answering A, B and C (436,320 queries; only the two work counters advanced, by exactly one per query). Fast engine on the same queries: largest difference from the original 2.8e-16.
### Exp. 11 — Part 2: hourly household electricity demand
**Test MAE in kW at N = 1000 training windows** (1410 test targets, March–April 2010; lower is better; in brackets the setting chosen on validation)

| method | A forecast (−4…−1) | B gap (−2,−1,+1,+2) | C short forecast (−2,−1) |
|---|---|---|---|
| last value / linear interp. | 0.389 | 0.300 | 0.389 |
| 1-nearest neighbour | 0.564 | 0.408 | 0.552 |
| k-nearest neighbours | 0.418 (k = 20) | 0.302 (k = 20) | 0.403 (k = 50) |
| ridge regression | 0.419 (α = 0.001) | 0.302 (α = 10) | 0.413 (α = 0.001) |
| LF3, soft attention | 0.493 | 0.346 | 0.470 |
| LF3, top-1 | 0.570 | 0.409 | 0.552 |
| LF3, no attention | 0.668 | 0.668 | 0.668 |
| LF3 (readout chosen on validation) | 0.493 (soft) | 0.346 (soft) | 0.470 (soft) |

**Test MAE (kW) as the training set grows: LF3 / 1-NN / best reference method**

| N | A | B | C |
|---|---|---|---|
| 250 | 0.500 / 0.566 / 0.389 (rule) | 0.333 / 0.368 / 0.300 (rule) | 0.487 / 0.548 / 0.389 (rule) |
| 500 | 0.489 / 0.558 / 0.389 (rule) | 0.346 / 0.405 / 0.300 (rule) | 0.484 / 0.573 / 0.389 (rule) |
| 1,000 | 0.493 / 0.564 / 0.389 (rule) | 0.346 / 0.408 / 0.300 (rule) | 0.470 / 0.552 / 0.389 (rule) |
| 2,000 | 0.489 / 0.574 / 0.389 (rule) | 0.341 / 0.400 / 0.295 (k-NN) | 0.505 / 0.596 / 0.389 (rule) |
| 4,000 | 0.453 / 0.540 / 0.389 (ridge) | 0.334 / 0.392 / 0.287 (k-NN) | 0.469 / 0.559 / 0.387 (k-NN) |
| 8,000 | 0.442 / 0.521 / 0.389 (rule) | 0.324 / 0.378 / 0.288 (k-NN) | 0.463 / 0.547 / 0.386 (k-NN) |

**What the second side adds: MAE difference in kW (negative = B better), 95 % block-bootstrap CI**

| N | LF3: B − C | LF3: B − A | 1-NN: B − C | 1-NN: B − A | ridge: B − C | ridge: B − A |
|---|---|---|---|---|---|---|
| 250 | **-0.154 [-0.175, -0.134]** | **-0.167 [-0.186, -0.145]** | **-0.180 [-0.207, -0.154]** | **-0.198 [-0.226, -0.171]** | **-0.114 [-0.123, -0.104]** | **-0.122 [-0.133, -0.110]** |
| 500 | **-0.138 [-0.168, -0.116]** | **-0.143 [-0.165, -0.123]** | **-0.168 [-0.202, -0.139]** | **-0.153 [-0.180, -0.126]** | **-0.109 [-0.120, -0.098]** | **-0.114 [-0.126, -0.102]** |
| 1,000 | **-0.124 [-0.149, -0.101]** | **-0.147 [-0.169, -0.121]** | **-0.144 [-0.175, -0.115]** | **-0.156 [-0.182, -0.124]** | **-0.111 [-0.122, -0.100]** | **-0.118 [-0.130, -0.106]** |
| 2,000 | **-0.164 [-0.190, -0.141]** | **-0.148 [-0.173, -0.124]** | **-0.196 [-0.228, -0.169]** | **-0.174 [-0.204, -0.144]** | **-0.107 [-0.118, -0.097]** | **-0.111 [-0.123, -0.099]** |
| 4,000 | **-0.135 [-0.160, -0.115]** | **-0.119 [-0.140, -0.101]** | **-0.167 [-0.202, -0.139]** | **-0.148 [-0.175, -0.124]** | **-0.091 [-0.102, -0.083]** | **-0.091 [-0.100, -0.082]** |
| 8,000 | **-0.138 [-0.161, -0.119]** | **-0.118 [-0.139, -0.096]** | **-0.168 [-0.200, -0.140]** | **-0.143 [-0.176, -0.111]** | **-0.095 [-0.105, -0.085]** | **-0.094 [-0.104, -0.084]** |

**LF3 (readout chosen on validation) minus each reference method: MAE difference in kW (negative = LF3 better)**

| N | mask | − last value / interp. | − 1-NN | − k-NN | − ridge |
|---|---|---|---|---|---|
| 250 | A | **+0.110 [+0.087, +0.130]** | **-0.066 [-0.080, -0.055]** | **+0.054 [+0.035, +0.072]** | **+0.076 [+0.054, +0.095]** |
| 250 | B | **+0.033 [+0.020, +0.046]** | **-0.035 [-0.046, -0.025]** | **+0.018 [+0.005, +0.030]** | **+0.031 [+0.017, +0.043]** |
| 250 | C | **+0.097 [+0.075, +0.118]** | **-0.062 [-0.075, -0.048]** | **+0.076 [+0.058, +0.094]** | **+0.071 [+0.050, +0.092]** |
| 500 | A | **+0.100 [+0.077, +0.121]** | **-0.069 [-0.081, -0.057]** | **+0.063 [+0.042, +0.083]** | **+0.074 [+0.052, +0.096]** |
| 500 | B | **+0.046 [+0.032, +0.059]** | **-0.060 [-0.072, -0.049]** | **+0.035 [+0.023, +0.046]** | **+0.045 [+0.031, +0.058]** |
| 500 | C | **+0.095 [+0.069, +0.123]** | **-0.089 [-0.106, -0.073]** | **+0.085 [+0.064, +0.107]** | **+0.074 [+0.053, +0.099]** |
| 1,000 | A | **+0.104 [+0.076, +0.127]** | **-0.072 [-0.086, -0.056]** | **+0.075 [+0.055, +0.091]** | **+0.073 [+0.050, +0.092]** |
| 1,000 | B | **+0.046 [+0.030, +0.062]** | **-0.062 [-0.073, -0.052]** | **+0.043 [+0.030, +0.059]** | **+0.044 [+0.028, +0.061]** |
| 1,000 | C | **+0.080 [+0.060, +0.103]** | **-0.082 [-0.097, -0.068]** | **+0.067 [+0.051, +0.086]** | **+0.057 [+0.039, +0.078]** |
| 2,000 | A | **+0.100 [+0.074, +0.126]** | **-0.084 [-0.101, -0.069]** | **+0.078 [+0.058, +0.098]** | **+0.078 [+0.058, +0.098]** |
| 2,000 | B | **+0.042 [+0.024, +0.059]** | **-0.059 [-0.070, -0.048]** | **+0.046 [+0.032, +0.060]** | **+0.041 [+0.023, +0.058]** |
| 2,000 | C | **+0.116 [+0.095, +0.140]** | **-0.091 [-0.104, -0.079]** | **+0.103 [+0.088, +0.120]** | **+0.097 [+0.078, +0.118]** |
| 4,000 | A | **+0.063 [+0.045, +0.083]** | **-0.087 [-0.102, -0.072]** | **+0.057 [+0.043, +0.073]** | **+0.064 [+0.048, +0.080]** |
| 4,000 | B | **+0.034 [+0.017, +0.049]** | **-0.058 [-0.072, -0.046]** | **+0.047 [+0.033, +0.061]** | **+0.035 [+0.018, +0.050]** |
| 4,000 | C | **+0.080 [+0.062, +0.100]** | **-0.090 [-0.108, -0.076]** | **+0.082 [+0.068, +0.100]** | **+0.079 [+0.063, +0.097]** |
| 8,000 | A | **+0.053 [+0.033, +0.073]** | **-0.079 [-0.094, -0.064]** | **+0.048 [+0.032, +0.063]** | **+0.049 [+0.032, +0.067]** |
| 8,000 | B | **+0.024 [+0.010, +0.039]** | **-0.054 [-0.065, -0.043]** | **+0.037 [+0.023, +0.051]** | **+0.025 [+0.010, +0.040]** |
| 8,000 | C | **+0.073 [+0.056, +0.092]** | **-0.084 [-0.100, -0.071]** | **+0.076 [+0.062, +0.093]** | **+0.069 [+0.054, +0.086]** |

**Cost on the laptop (1 thread, fresh process per run; query times for mask B)**

| N | method | data prep (s) | fitting / education (s) | query median / p95 (ms) | peak RAM (MB) | stored model (KB) |
|---|---|---|---|---|---|---|
| 250 | last value / linear interp. | 0.09 | 0 | 0.0003 / 0.0004 | 49 | 0.0 |
| 250 | 1-nearest neighbour | 0.09 | 0.000 | 0.0128 / 0.0168 | 50 | 13.7 |
| 250 | ridge regression | 0.09 | 0.000 | 0.0025 / 0.0025 | 49 | 0.1 |
| 250 | LF3, soft attention | 0.09 | 0.213 | 0.3571 / 0.3965 | 49 | 40.3 |
| 250 | LF3, soft attention, fast engine | 0.09 | 0.056 | 0.0902 / 0.1075 | 49 | 40.3 |
| 500 | last value / linear interp. | 0.09 | 0 | 0.0004 / 0.0004 | 50 | 0.0 |
| 500 | 1-nearest neighbour | 0.09 | 0.000 | 0.0148 / 0.0199 | 49 | 27.3 |
| 500 | ridge regression | 0.09 | 0.000 | 0.0025 / 0.0026 | 49 | 0.1 |
| 500 | LF3, soft attention | 0.09 | 0.548 | 0.4765 / 0.5318 | 50 | 79.8 |
| 500 | LF3, soft attention, fast engine | 0.09 | 0.127 | 0.1067 / 0.1318 | 50 | 79.8 |
| 1,000 | last value / linear interp. | 0.09 | 0 | 0.0004 / 0.0004 | 50 | 0.0 |
| 1,000 | 1-nearest neighbour | 0.09 | 0.000 | 0.0181 / 0.0246 | 50 | 54.7 |
| 1,000 | ridge regression | 0.09 | 0.000 | 0.0025 / 0.0026 | 49 | 0.1 |
| 1,000 | LF3, soft attention | 0.09 | 1.607 | 0.7300 / 0.7730 | 49 | 158.9 |
| 1,000 | LF3, soft attention, fast engine | 0.09 | 0.316 | 0.1415 / 0.1608 | 49 | 158.9 |
| 2,000 | last value / linear interp. | 0.09 | 0 | 0.0004 / 0.0004 | 50 | 0.0 |
| 2,000 | 1-nearest neighbour | 0.09 | 0.000 | 0.0249 / 0.0315 | 49 | 109.4 |
| 2,000 | ridge regression | 0.09 | 0.000 | 0.0025 / 0.0025 | 49 | 0.1 |
| 2,000 | LF3, soft attention | 0.09 | 5.191 | 1.2017 / 1.2896 | 49 | 320.0 |
| 2,000 | LF3, soft attention, fast engine | 0.09 | 0.881 | 0.2103 / 0.2381 | 49 | 320.0 |
| 4,000 | last value / linear interp. | 0.09 | 0 | 0.0003 / 0.0004 | 50 | 0.0 |
| 4,000 | 1-nearest neighbour | 0.09 | 0.000 | 0.0381 / 0.0475 | 49 | 218.8 |
| 4,000 | ridge regression | 0.09 | 0.000 | 0.0024 / 0.0025 | 49 | 0.1 |
| 4,000 | LF3, soft attention | 0.09 | 18.614 | 5.3077 / 5.5512 | 49 | 642.3 |
| 4,000 | LF3, soft attention, fast engine | 0.09 | 2.669 | 0.3390 / 0.3718 | 49 | 642.3 |
| 8,000 | last value / linear interp. | 0.10 | 0 | 0.0003 / 0.0004 | 49 | 0.0 |
| 8,000 | 1-nearest neighbour | 0.09 | 0.000 | 0.0578 / 0.0736 | 50 | 437.5 |
| 8,000 | ridge regression | 0.09 | 0.000 | 0.0024 / 0.0025 | 49 | 0.1 |
| 8,000 | LF3, soft attention | 0.09 | 75.778 | 4.9554 / 5.2265 | 52 | 1286.6 |
| 8,000 | LF3, soft attention, fast engine | 0.09 | 9.021 | 0.5832 / 0.6423 | 52 | 1286.6 |

**Same queries, implementation changed: original LF3 → our fast engine; and the frozen-state check**

| N | education s | query ms (median, soft, mean of A/B/C) | max |answer difference| (kW) | same unanswered | state unchanged | queries answered |
|---|---|---|---|---|---|---|
| 250 | 0.21 → 0.056 (×3.8) | 0.353 → 0.088 (×4.0) | 0.0e+00 | yes | yes | 24,768 |
| 500 | 0.55 → 0.127 (×4.3) | 0.472 → 0.104 (×4.5) | 0.0e+00 | yes | yes | 24,768 |
| 1,000 | 1.61 → 0.316 (×5.1) | 0.715 → 0.136 (×5.2) | 0.0e+00 | yes | yes | 24,768 |
| 2,000 | 5.19 → 0.881 (×5.9) | 1.182 → 0.199 (×5.9) | 0.0e+00 | yes | yes | 24,768 |
| 4,000 | 18.61 → 2.669 (×7.0) | 3.150 → 0.315 (×10.0) | 0.0e+00 | yes | yes | 24,768 |
| 8,000 | 75.78 → 9.021 (×8.4) | 4.227 → 0.586 (×7.2) | 0.0e+00 | yes | yes | 24,768 |

No run reached the declared limits (30 min, 4 GB).
### Exp. 11 — A query where LF3 and 1-NN disagree (N = 1000, mask B)
Target hour 2010-03-14 12:00 (mask B: LF3 sees only the values at offsets −2, −1, +1, +2). True value 1.78 kW; LF3 says 2.48 kW, 1-NN says 3.81 kW.

| window (offsets −4 … +2, kW; bold = visible) | role |
|---|---|
| 0.33 · 0.87 · **1.15** · **1.03** · 1.78 · **1.76** · **1.03** | test query (true window) |
| 0.54 · 0.83 · **0.91** · **1.05** · 3.81 · **1.86** · **0.65** | 1-NN: the single closest training window; it answers its own value at t |
| 0.54 · 0.83 · **0.91** · **1.05** · 3.81 · **1.86** · **0.65** | LF3 witness, attention weight 0.36 |
| 1.58 · 1.37 · **0.81** · **0.82** · 2.08 · **1.65** · **0.75** | LF3 witness, attention weight 0.25 |
| 0.31 · 0.33 · **0.91** · **1.05** · 1.22 · **1.44** · **1.45** | LF3 witness, attention weight 0.08 |

The three heaviest witnesses carry 69.2 % of LF3’s attention; its answer is the attention-weighted mean of all stored windows at t, so one unusual neighbour cannot decide it alone.

### Exp. 11 — amendment: the window chosen on validation (`analysis_exp11b.py`)

**Each method with its own window, chosen on validation: test MAE in kW (in brackets: the chosen h and setting, and the same method at the original h = 4)** (1320 test targets, the same for every h)

| N | method | A | B | C |
|---|---|---|---|---|
| 250 | last value / linear interp. | 0.386 | 0.294 | 0.386 |
| 250 | 1-nearest neighbour | 0.539 (h = 2; h = 4: 0.559) | 0.358 (h = 4; h = 4: 0.358) | 0.541 (h = 4; h = 4: 0.541) |
| 250 | k-nearest neighbours | 0.404 (h = 2, k = 20; h = 4: 0.441) | 0.300 (h = 2, k = 10; h = 4: 0.307) | 0.405 (h = 4, k = 20; h = 4: 0.405) |
| 250 | ridge regression | 0.434 (h = 6, α = 10; h = 4: 0.421) | 0.294 (h = 2, α = 0.001; h = 4: 0.297) | 0.427 (h = 12, α = 10; h = 4: 0.413) |
| 250 | LF3 (original code) | 0.483 (h = 2, soft; h = 4: 0.488) | 0.335 (h = 2, soft; h = 4: 0.324) | 0.467 (h = 6, soft; h = 4: 0.481) |
| 500 | last value / linear interp. | 0.386 | 0.294 | 0.386 |
| 500 | 1-nearest neighbour | 0.573 (h = 2; h = 4: 0.551) | 0.439 (h = 8; h = 4: 0.399) | 0.573 (h = 4; h = 4: 0.573) |
| 500 | k-nearest neighbours | 0.396 (h = 2, k = 50; h = 4: 0.422) | 0.295 (h = 2, k = 20; h = 4: 0.304) | 0.397 (h = 2, k = 50; h = 4: 0.395) |
| 500 | ridge regression | 0.402 (h = 24, α = 10; h = 4: 0.412) | 0.295 (h = 4, α = 1; h = 4: 0.295) | 0.414 (h = 12, α = 0.001; h = 4: 0.407) |
| 500 | LF3 (original code) | 0.484 (h = 2, soft; h = 4: 0.483) | 0.337 (h = 2, soft; h = 4: 0.338) | 0.483 (h = 4, soft; h = 4: 0.483) |
| 1,000 | last value / linear interp. | 0.386 | 0.294 | 0.386 |
| 1,000 | 1-nearest neighbour | 0.555 (h = 2; h = 4: 0.556) | 0.400 (h = 4; h = 4: 0.400) | 0.551 (h = 4; h = 4: 0.551) |
| 1,000 | k-nearest neighbours | 0.399 (h = 2, k = 50; h = 4: 0.414) | 0.290 (h = 2, k = 20; h = 4: 0.296) | 0.399 (h = 4, k = 50; h = 4: 0.399) |
| 1,000 | ridge regression | 0.399 (h = 24, α = 10; h = 4: 0.417) | 0.295 (h = 2, α = 0.001; h = 4: 0.296) | 0.420 (h = 24, α = 10; h = 4: 0.410) |
| 1,000 | LF3 (original code) | 0.469 (h = 2, soft; h = 4: 0.486) | 0.337 (h = 4, soft; h = 4: 0.337) | 0.466 (h = 4, soft; h = 4: 0.466) |
| 2,000 | last value / linear interp. | 0.386 | 0.294 | 0.386 |
| 2,000 | 1-nearest neighbour | 0.558 (h = 6; h = 4: 0.566) | 0.391 (h = 4; h = 4: 0.391) | 0.551 (h = 12; h = 4: 0.598) |
| 2,000 | k-nearest neighbours | 0.408 (h = 4, k = 50; h = 4: 0.408) | 0.282 (h = 2, k = 50; h = 4: 0.288) | 0.408 (h = 6, k = 20; h = 4: 0.399) |
| 2,000 | ridge regression | 0.384 (h = 24, α = 1; h = 4: 0.409) | 0.295 (h = 4, α = 0.001; h = 4: 0.295) | 0.407 (h = 24, α = 0.001; h = 4: 0.406) |
| 2,000 | LF3 (original code) | 0.479 (h = 6, soft; h = 4: 0.484) | 0.332 (h = 4, soft; h = 4: 0.332) | 0.475 (h = 12, soft; h = 4: 0.504) |
| 4,000 | last value / linear interp. | 0.386 | 0.294 | 0.386 |
| 4,000 | 1-nearest neighbour | 0.535 (h = 6; h = 4: 0.532) | 0.382 (h = 6; h = 4: 0.384) | 0.531 (h = 12; h = 4: 0.561) |
| 4,000 | k-nearest neighbours | 0.384 (h = 2, k = 50; h = 4: 0.389) | 0.284 (h = 2, k = 50; h = 4: 0.279) | 0.383 (h = 4, k = 50; h = 4: 0.383) |
| 4,000 | ridge regression | 0.364 (h = 24, α = 1; h = 4: 0.387) | 0.294 (h = 12, α = 10; h = 4: 0.293) | 0.386 (h = 12, α = 0.001; h = 4: 0.387) |
| 4,000 | LF3 (original code) | 0.458 (h = 6, soft; h = 4: 0.448) | 0.323 (h = 6, soft; h = 4: 0.325) | 0.454 (h = 12, soft; h = 4: 0.467) |
| 8,000 | last value / linear interp. | 0.386 | 0.294 | 0.386 |
| 8,000 | 1-nearest neighbour | 0.526 (h = 6; h = 4: 0.521) | 0.373 (h = 4; h = 4: 0.373) | 0.530 (h = 12; h = 4: 0.546) |
| 8,000 | k-nearest neighbours | 0.384 (h = 2, k = 50; h = 4: 0.392) | 0.281 (h = 4, k = 50; h = 4: 0.281) | 0.383 (h = 4, k = 50; h = 4: 0.383) |
| 8,000 | ridge regression | 0.365 (h = 24, α = 0.001; h = 4: 0.391) | 0.295 (h = 12, α = 100; h = 4: 0.294) | 0.391 (h = 12, α = 0.001; h = 4: 0.392) |
| 8,000 | LF3 (original code) | 0.454 (h = 6, soft; h = 4: 0.440) | 0.327 (h = 6, soft; h = 4: 0.318) | 0.454 (h = 12, soft; h = 4: 0.461) |

**One shared window per N (lowest validation MAE averaged over the four methods and three masks): test MAE in kW, LF3 / 1-NN / best reference method**

| N | shared h | A | B | C |
|---|---|---|---|---|
| 250 | 2 | 0.483 / 0.539 / 0.386 | 0.335 / 0.384 / 0.294 | 0.507 / 0.572 / 0.386 |
| 500 | 2 | 0.484 / 0.573 / 0.386 | 0.337 / 0.403 / 0.294 | 0.491 / 0.574 / 0.386 |
| 1,000 | 4 | 0.486 / 0.556 / 0.386 | 0.337 / 0.400 / 0.294 | 0.466 / 0.551 / 0.386 |
| 2,000 | 6 | 0.479 / 0.558 / 0.386 | 0.326 / 0.379 / 0.294 | 0.463 / 0.536 / 0.386 |
| 4,000 | 6 | 0.458 / 0.535 / 0.386 | 0.323 / 0.382 / 0.290 | 0.450 / 0.524 / 0.382 |
| 8,000 | 6 | 0.454 / 0.526 / 0.386 | 0.327 / 0.382 / 0.292 | 0.443 / 0.521 / 0.382 |

**What the second side adds at the shared window: MAE difference in kW (negative = B better), 95 % block-bootstrap CI**

| N | h | LF3: B − C | LF3: B − A | 1-NN: B − C | 1-NN: B − A | ridge: B − C | ridge: B − A |
|---|---|---|---|---|---|---|---|
| 250 | 2 | **-0.172 [-0.193, -0.147]** | **-0.147 [-0.168, -0.127]** | **-0.187 [-0.220, -0.151]** | **-0.155 [-0.180, -0.128]** | **-0.117 [-0.127, -0.106]** | **-0.118 [-0.128, -0.108]** |
| 500 | 2 | **-0.154 [-0.175, -0.129]** | **-0.147 [-0.170, -0.122]** | **-0.171 [-0.201, -0.140]** | **-0.170 [-0.200, -0.136]** | **-0.112 [-0.123, -0.101]** | **-0.112 [-0.122, -0.101]** |
| 1,000 | 4 | **-0.129 [-0.155, -0.106]** | **-0.149 [-0.173, -0.123]** | **-0.151 [-0.182, -0.122]** | **-0.156 [-0.184, -0.124]** | **-0.114 [-0.124, -0.103]** | **-0.121 [-0.133, -0.108]** |
| 2,000 | 6 | **-0.137 [-0.159, -0.109]** | **-0.154 [-0.177, -0.130]** | **-0.157 [-0.186, -0.123]** | **-0.179 [-0.210, -0.147]** | **-0.112 [-0.123, -0.101]** | **-0.116 [-0.129, -0.102]** |
| 4,000 | 6 | **-0.126 [-0.152, -0.102]** | **-0.134 [-0.158, -0.113]** | **-0.141 [-0.179, -0.104]** | **-0.153 [-0.184, -0.123]** | **-0.094 [-0.104, -0.085]** | **-0.093 [-0.103, -0.084]** |
| 8,000 | 6 | **-0.117 [-0.138, -0.094]** | **-0.127 [-0.150, -0.106]** | **-0.138 [-0.167, -0.101]** | **-0.144 [-0.173, -0.116]** | **-0.098 [-0.108, -0.088]** | **-0.097 [-0.107, -0.087]** |

**LF3 minus each reference method at the shared window: MAE difference in kW (negative = LF3 better)**

| N | h | mask | − last value / interp. | − 1-NN | − k-NN | − ridge |
|---|---|---|---|---|---|---|
| 250 | 2 | A | **+0.097 [+0.074, +0.120]** | **-0.057 [-0.070, -0.041]** | **+0.079 [+0.061, +0.097]** | **+0.071 [+0.052, +0.093]** |
| 250 | 2 | B | **+0.041 [+0.030, +0.054]** | **-0.049 [-0.060, -0.038]** | **+0.036 [+0.024, +0.048]** | **+0.042 [+0.030, +0.054]** |
| 250 | 2 | C | **+0.122 [+0.095, +0.142]** | **-0.064 [-0.080, -0.050]** | **+0.104 [+0.081, +0.122]** | **+0.097 [+0.073, +0.117]** |
| 500 | 2 | A | **+0.099 [+0.069, +0.125]** | **-0.088 [-0.105, -0.071]** | **+0.089 [+0.065, +0.111]** | **+0.077 [+0.052, +0.100]** |
| 500 | 2 | B | **+0.043 [+0.029, +0.058]** | **-0.066 [-0.078, -0.056]** | **+0.042 [+0.030, +0.056]** | **+0.041 [+0.027, +0.056]** |
| 500 | 2 | C | **+0.105 [+0.080, +0.127]** | **-0.084 [-0.100, -0.068]** | **+0.094 [+0.075, +0.111]** | **+0.083 [+0.061, +0.104]** |
| 1,000 | 4 | A | **+0.100 [+0.070, +0.123]** | **-0.070 [-0.085, -0.054]** | **+0.071 [+0.052, +0.089]** | **+0.068 [+0.045, +0.089]** |
| 1,000 | 4 | B | **+0.043 [+0.026, +0.057]** | **-0.063 [-0.075, -0.053]** | **+0.041 [+0.026, +0.054]** | **+0.041 [+0.023, +0.056]** |
| 1,000 | 4 | C | **+0.081 [+0.055, +0.103]** | **-0.084 [-0.101, -0.070]** | **+0.067 [+0.050, +0.085]** | **+0.056 [+0.035, +0.077]** |
| 2,000 | 6 | A | **+0.094 [+0.066, +0.119]** | **-0.078 [-0.092, -0.065]** | **+0.060 [+0.043, +0.081]** | **+0.069 [+0.050, +0.090]** |
| 2,000 | 6 | B | **+0.032 [+0.017, +0.047]** | **-0.053 [-0.065, -0.041]** | **+0.029 [+0.015, +0.044]** | **+0.031 [+0.016, +0.047]** |
| 2,000 | 6 | C | **+0.077 [+0.047, +0.100]** | **-0.073 [-0.088, -0.062]** | **+0.055 [+0.035, +0.072]** | **+0.056 [+0.033, +0.073]** |
| 4,000 | 6 | A | **+0.072 [+0.053, +0.092]** | **-0.078 [-0.092, -0.064]** | **+0.064 [+0.049, +0.083]** | **+0.072 [+0.055, +0.091]** |
| 4,000 | 6 | B | **+0.029 [+0.012, +0.047]** | **-0.059 [-0.072, -0.048]** | **+0.034 [+0.018, +0.050]** | **+0.030 [+0.013, +0.049]** |
| 4,000 | 6 | C | **+0.064 [+0.041, +0.086]** | **-0.074 [-0.090, -0.060]** | **+0.067 [+0.051, +0.086]** | **+0.063 [+0.044, +0.081]** |
| 8,000 | 6 | A | **+0.068 [+0.045, +0.089]** | **-0.073 [-0.089, -0.059]** | **+0.066 [+0.049, +0.085]** | **+0.064 [+0.045, +0.083]** |
| 8,000 | 6 | B | **+0.033 [+0.016, +0.049]** | **-0.056 [-0.070, -0.045]** | **+0.035 [+0.022, +0.048]** | **+0.033 [+0.016, +0.051]** |
| 8,000 | 6 | C | **+0.058 [+0.032, +0.077]** | **-0.078 [-0.091, -0.062]** | **+0.062 [+0.044, +0.079]** | **+0.052 [+0.031, +0.069]** |

**LF3 cost by window (original code, 1 thread)**

| N | h | education s | query ms (median, soft, mean of A/B/C) | peak RAM MB | stored KB | state unchanged |
|---|---|---|---|---|---|---|
| 250 | 2 | 0.22 | 0.382 | 43 | 28 | yes |
| 250 | 4 | 0.23 | 0.400 | 43 | 40 | yes |
| 250 | 6 | 0.22 | 0.364 | 43 | 52 | yes |
| 250 | 8 | 0.22 | 0.377 | 43 | 64 | yes |
| 250 | 12 | 0.23 | 0.399 | 44 | 87 | yes |
| 250 | 24 | 0.25 | 0.456 | 44 | 158 | yes |
| 500 | 2 | 0.54 | 0.457 | 43 | 56 | yes |
| 500 | 4 | 0.61 | 0.478 | 43 | 80 | yes |
| 500 | 6 | 0.57 | 0.505 | 43 | 103 | yes |
| 500 | 8 | 0.58 | 0.517 | 43 | 127 | yes |
| 500 | 12 | 0.60 | 0.674 | 44 | 174 | yes |
| 500 | 24 | 0.85 | 0.695 | 44 | 315 | yes |
| 1,000 | 2 | 1.57 | 0.676 | 43 | 112 | yes |
| 1,000 | 4 | 1.61 | 0.710 | 43 | 159 | yes |
| 1,000 | 6 | 1.66 | 0.759 | 43 | 206 | yes |
| 1,000 | 8 | 1.70 | 0.781 | 43 | 253 | yes |
| 1,000 | 12 | 1.81 | 0.858 | 44 | 347 | yes |
| 1,000 | 24 | 2.36 | 1.097 | 46 | 628 | yes |
| 2,000 | 2 | 5.13 | 1.141 | 43 | 226 | yes |
| 2,000 | 4 | 5.39 | 1.199 | 44 | 320 | yes |
| 2,000 | 6 | 5.80 | 2.233 | 44 | 414 | yes |
| 2,000 | 8 | 5.91 | 1.314 | 44 | 508 | yes |
| 2,000 | 12 | 6.48 | 1.443 | 45 | 695 | yes |
| 2,000 | 24 | 7.47 | 1.806 | 48 | 1258 | yes |
| 4,000 | 2 | 18.18 | 2.004 | 43 | 455 | yes |
| 4,000 | 4 | 19.21 | 2.520 | 43 | 642 | yes |
| 4,000 | 6 | 20.26 | 2.627 | 45 | 830 | yes |
| 4,000 | 8 | 21.03 | 2.472 | 45 | 1017 | yes |
| 4,000 | 12 | 22.60 | 3.004 | 46 | 1393 | yes |
| 4,000 | 24 | 28.43 | 3.864 | 55 | 2518 | yes |
| 8,000 | 2 | 75.24 | 4.073 | 46 | 912 | yes |
| 8,000 | 4 | 86.06 | 4.453 | 47 | 1287 | yes |
| 8,000 | 6 | 89.98 | 4.619 | 49 | 1662 | yes |
| 8,000 | 8 | 93.39 | 5.069 | 49 | 2037 | yes |
| 8,000 | 12 | 102.13 | 5.878 | 54 | 2787 | yes |
| 8,000 | 24 | 121.80 | 8.394 | 71 | 5037 | yes |

Runs that reached a declared limit: none.
