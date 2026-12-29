# Experiment 11: what does the second side add? (plan, written before any run)

Written on 22 December 2026, in answer to the project feedback, before any Experiment 11 result
existed. The pilot row at the end was measured after this plan was written and before the full run.
Any departure from this plan is listed in the report (§3.11).

## Question

At a fixed CPU and memory budget, how much does seeing observations on **both sides** of a gap improve
LF3's completion accuracy? And can the **same acquired state** answer forward and two-sided queries?

## Masks (one 7-position window, offsets −4 … +2 around the target t)

| Query | Visible offsets | Purpose |
|---|---|---|
| A, forecast | −4, −3, −2, −1 | past only |
| B, fill a gap | −2, −1, +1, +2 | same count as A |
| C, short forecast | −2, −1 | same past as B |

B − C measures what two future observations add; B − A asks whether they are worth more than two
older ones. Only A and C are available in live forecasting. Every method sees exactly the same visible
positions within each comparison. The window length, 7, is the smallest one that covers all three
masks. It is fixed by the design and is not tuned.

## Part 1: controlled check (independent repeated bits)

Bits are i.i.d. with P(0) = P(1) = ½, and each bit is repeated twice. Only the first member of a pair
is tested. Expected accuracy is 50 % on A and C, and 100 % on B for a rule that copies the next bit.
Training uses N ∈ {250, 500, 1000} consecutive complete windows from one stream; the test uses 2,000
targets from a separate stream; 3 seeds.

Methods:
- LF3 (original code) in four attention conditions: soft, exact-match, top-1 and none;
- 1-nearest neighbour (Hamming distance on the visible positions; a tie votes among all nearest windows);
- the copy-next rule, which applies to B only.

This part checks masking, indexing and readout. If a past-only score stays well above 50 %, I will
look for leakage. If LF3 fails on B, I will inspect individual completions before changing anything.

## Part 2: one real sequence (hourly household electricity demand)

- **Source:** UCI "Individual household electric power consumption" (CC BY 4.0). It is one household,
  with one reading per minute from 2006 to 2010, averaged to hourly mean active power in kW. An hour
  with any missing minute counts as missing, and no window may contain a missing hour.
- **Periods, fixed before making windows:** training up to 2009-12-31 23:00; validation 2010-01-01 to
  2010-02-28; test 2010-03-01 to 2010-04-30. Every window lies inside one period.
- **Training sizes:** N ∈ {250, 500, 1000} windows, all ending at 2009-12-31 23:00 (the last N
  complete windows, so the sizes are nested). Scaling continues to 2000, 4000 and 8000 only if the
  pilot shows that it fits the budget.
- **Scaling:** mean and standard deviation from the N training windows only. All methods get the same
  standardized inputs, and errors are reported back in kW.
- **Primary metric:** mean absolute error (MAE) in kW on all test targets with a complete window. I
  give 95 % confidence intervals from a paired moving-block bootstrap with 24-hour blocks.
- **Methods:**
  - **LF3** (original code), in the soft, top-1 and none conditions; exact-match is meaningless on
    real values. The readout (soft or top-1) is chosen on validation.
  - **Last observed value** (masks A and C) and **linear interpolation** between t−1 and t+1 (mask B).
  - **1-nearest neighbour** over the same visible coordinates, for all three masks.
  - **k-nearest neighbours** and **ridge regression** on the visible coordinates, with k and the ridge
    penalty chosen on validation.
- **Validation decides:** LF3's readout, k, and the ridge penalty. Nothing is chosen on test.

## Budget and timing protocol

- **Machine:** AMD Ryzen 7 5825U (8 cores / 16 threads), 16 GB RAM, no GPU. The software versions are
  recorded with each run.
- **Same limits for every method:** 1 thread (BLAS and OpenMP set to 1), each (method, N) run in its
  own fresh process, at most **30 minutes** of wall time and at most **4 GB** of resident memory. A
  run that hits a limit is stopped and recorded as such.
- **Measured separately:**
  - **data preparation:** windowing and scaling;
  - **fitting or education:** LF3 acquisition, storing the windows for k-NN, solving the ridge;
  - **prediction:** single queries, after 20 warm-up queries, reported as the median and 95th
    percentile.
- **Memory and size:** peak resident memory of the process, and stored model size (the pickled state).
- **Frozen state:** LF3 is educated once per N, and that single checkpoint answers A, B and C. The
  state is hashed before and after all queries; the hashes must be equal.
- **Implementation change:** the same queries are timed again with our separate faster engine. The
  answers must agree (to 1e-9) before that is called a speed-up.

## Outputs

- A table of MAE and latency per mask and N, plus an error-against-latency figure for each mask.
- One worked query where LF3 and 1-NN disagree, showing what was visible.

## Pilot row

Measured after this plan, before the full run (`python exp11_two_sided.py pilot`): electricity, N = 250,
LF3 (original code), mask A, soft attention, 1 thread, fresh process.

| prep | education | query median / p95 | peak RAM (after imports) | stored state | validation MAE | frozen check |
|---|---|---|---|---|---|---|
| 0.09 s | 0.21 s | 0.36 / 0.40 ms | 49 MB (31 MB) | 40 KB | 0.572 kW | passed |

**Decision:** the budget is far from reached (10 s for the whole cell, about 0.6 % of the time limit),
so the run scales to N = 2000, 4000 and 8000 as planned.

**Two changes made while building the pilot, both before any full-run result:**
- **Memory:** peak memory is read from the process's own high-water mark (`VmHWM`), because
  `ru_maxrss` carries the parent's peak across `exec`.
- **Frozen check:** the original code keeps two work counters (`core.ticks`, `core.audit.execute`)
  that advance by one per query and are read by no inference code. The check therefore compares every
  other leaf of the machine's state and reports those two counters separately.

**One addition to Part 1:** the controlled check runs twice. Variant (i) trains on windows at every
offset, which contain both pair alignments. Variant (ii) trains on windows aligned like the test.
Without alignment, the visible pattern (a, a, b, b) is equally likely under both alignments, so in (i)
no learner can exceed 87.5 % on B. The copy-next rule reaches 100 % only because it is told the
alignment.

## Amendment, 22 December 2026: the window size chosen on validation

Written after the first run and before any run of this amendment. The feedback asks that validation
alone choose the window size, and the first run fixed it at 7. The fixed-window results above stay as
they are; this amendment adds the tuning and reports it separately (report §3.11, "Choosing the window
on validation").

- **One window parameter, h** (visible hours), keeps the three comparisons intact:
  - A sees the h hours before t;
  - B sees h/2 hours before and h/2 after (the same count as A);
  - C sees the h/2 hours before (the same past as B).
  - The window length is h + 1 + h/2. With h = 4 this is the original design.
- **Grid:** h ∈ {2, 4, 6, 8, 12, 24}; 24 hours is a full day of past for A.
- **The same targets for every h and method.** Validation and test targets are the hours with complete data from t−24 to t+12, so every window size is scored on the same targets. Training uses the last N complete windows of each length, ending at 2009-12-31 23:00, with N ∈ {250, 500, 1000, 2000, 4000, 8000}.
- **Methods:** 1-NN, k-NN (k on validation), ridge (penalty on validation) and LF3 with soft or top-1 attention (readout on validation). These are original code, frozen queries, one checkpoint per (N, h) answering all three masks. Last value and linear interpolation don't depend on h.
- **Two selections, both on validation MAE only:**
  - **Own window:** each method and mask takes its own best h, together with its other settings. This shows how much each method gains from tuning. Methods then see different hours, so this table ranks methods but does not compare them on identical positions.
  - **Shared window:** for each N, one h for everyone, the one with the lowest validation MAE averaged over the four methods and three masks. Every comparison between methods, and B − C and B − A, is reported at this shared h, so each comparison uses identical visible positions, as the feedback asks.
- **Budget:** the same as before (1 thread, a fresh process per run, 30 min and 4 GB). A run that hits a limit is recorded, and its h is left out of the selection at that N.
- **Pilot row** (before the full grid): N = 1000, h = 24, LF3 soft attention: education 2.4 s, whole run 21 s, peak RAM 46 MB, stored state 0.6 MB, frozen check passed, validation MAE 0.602 / 0.546 / 0.624 kW on A / B / C. A consistency check at h = 4, N = 250 reproduced the first run's answers exactly (difference 0.0 on all 1,320 shared test hours, all four methods).

## Last feedback item: one implementation detail

Done after the runs above (`exp11c_detail.py`). Profiling picked one expression in the original `coupled.execute`, and it was changed in memory only. The whole returned record was compared on identical queries (original, changed, original again). Answers are identical on all 8,460 queries at every N, and queries are 5–22 % faster (report §3.11).
