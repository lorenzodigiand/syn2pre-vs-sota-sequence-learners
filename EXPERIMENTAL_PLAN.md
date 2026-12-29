# Syn²Pre Core 3 LF3 on a CPU-only laptop: short experimental plan

*Lorenzo Di Giandomenico · Advanced Machine Learning · December 2026*

**Status.** This is a summary of the design. The runs described here have already been carried out, and the results are in the project report. The detailed plan for Part 1 (`EXP11_PLAN.md`) was written before its runs and includes the pilot row below; the choice of window size on validation was added after the first results. I can change or repeat any part.

## Part 1. Focused experiment: what does the second side add?

**Question.** At a fixed CPU and memory budget, how much does seeing both sides of a gap improve LF3's completion accuracy? Can the same acquired state answer forward and two-sided queries?

| Query | Visible positions relative to t | Purpose |
|---|---|---|
| A, forecast | −4, −3, −2, −1 | past only |
| B, fill a gap | −2, −1, +1, +2 | same count as A |
| C, short forecast | −2, −1 | same past as B |

- **Controlled check.** Independent fair bits, each repeated twice; only the first of each pair is tested. Expected accuracy: 50 % on A and C, 100 % on B for a rule that copies the next bit.
- **Data source.** UCI "Individual household electric power consumption" (one home), averaged to hourly kW. Training up to 31 December 2009, validation January–February 2010, test March–April 2010. The periods are split before making windows, and scaling is estimated on training data only.
- **Training sizes.** 250, 500 and 1,000 windows ending on the same date, then up to 8,000 if the budget allows.
- **Baselines.** Last observed value (A, C), linear interpolation (B), 1-nearest neighbour, k-nearest neighbours and ridge regression, all on the same visible positions.
- **Primary metric.** Mean absolute error in kW, with 95 % block-bootstrap intervals.
- **Chosen on validation only.** Window size (2 to 24 visible hours), LF3's readout, k and the ridge penalty.
- **Frozen state.** One LF3 checkpoint per training size answers all three queries, and its state is compared before and after.

## CPU budget and timing

- **Machine.** AMD Ryzen 7 5825U (8 cores, 16 threads), 16 GB RAM, no GPU.
- **Limits for every Part 1 run.** 1 thread, a fresh process, at most 30 minutes and 4 GB.
- **Measured separately.** Data preparation, education or fitting, and single queries after warm-up (median and 95th percentile), plus peak RAM and stored model size.

**Pilot row** (electricity, 250 windows, original LF3, query A):

| Preparation | Education | Query, median / p95 | Peak RAM | Stored state | Validation MAE |
|---|---|---|---|---|---|
| 0.09 s | 0.21 s | 0.36 / 0.40 ms | 49 MB | 40 KB | 0.572 kW |

The whole pilot took 10 s, about 0.6 % of the time limit, so the larger sizes fit the budget.

## Part 2. Wider benchmark by type of sequence

| Sequence type | Task and data | Main comparisons | Metric |
|---|---|---|---|
| Finite rules | next symbol: sparse parity, random automaton; 100–10,000 tokens | Kneser–Ney, LSTM, Transformer | accuracy, log-loss |
| Chaotic signals | forecast: Mackey–Glass, Lorenz-63; 250–4,000 samples | echo state network, NVAR, Gaussian process, LSTM | NRMSE, valid prediction time |
| English text | next character: Python documentation; 2,000–391,000 characters | Kneser–Ney, LSTM, Transformer | accuracy, bits per character |
| Long memory | delayed recall (gaps up to 50), counting aⁿbⁿ | LSTM, Transformer | fully correct episodes |
| Gap filling | one hidden token in a window of 8 | masked LSTM and Transformer, Kneser–Ney with Bayes' rule | accuracy, log-loss |

- **Attention on and off.** Syn²Pre is tested with soft, exact-match, top-1 and no attention, each with the B2 transition table on and off. Exact match is left out for real-valued data.
- **Efficiency.** Training time, latency and memory of the original code, compared with a separate faster version that must give the same answers. The original Syn²Pre files are never modified.
- **Scope of the claim.** The baselines are standard reference methods, implemented and tuned on the same laptop. They are not reproductions of published state-of-the-art results.
