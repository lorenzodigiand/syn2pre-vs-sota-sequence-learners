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

**Decision:** the budget is far from reached (10 s for the whole cell, about 0.3 % of the time limit),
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
