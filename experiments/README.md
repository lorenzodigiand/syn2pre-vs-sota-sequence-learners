# Experiments — Syn²Pre against strong reference sequence learners

Code behind every number, figure and table of [`../report/REPORT.md`](../report/REPORT.md) / `REPORT.pdf` (Italian: [`../report/REPORT_it.md`](../report/REPORT_it.md) / `REPORT_it.pdf`).
The Syn²Pre distribution in `../Syn2Pre_Core3_LF3/` is **never modified**: it is imported from its folder,
and `sha256sum -c CORE3_LF3_SHA256SUMS` still passes after all runs.

## Quick start

```bash
cd ..                                   # project root
bash run_all.sh                         # everything (~27 h on 16 threads), or:
bash run_all.sh quick                   # skip the slow Exp. 3 and 4, reuse their results (~7 h)
bash report/build/build.sh              # only rebuild REPORT.pdf from REPORT.md
bash report/build/build.sh it           # only rebuild REPORT_it.pdf from REPORT_it.md
```

Requirements: Python 3.12 with the packages pinned in [`../requirements.txt`](../requirements.txt)
(the course virtual environment `../../machine_learning` has exactly these), plus `pandoc` and
`weasyprint` for the PDF. All scripts set `OPENBLAS_NUM_THREADS=1` through `run_all.sh`.

## Files

| file | role | report |
|---|---|---|
| `syn2pre_wrapper.py` | drives the unmodified machine exactly as its console does (`:learn`, `:freeze` + `?`) | §2.1 |
| `verify_wrapper.py` | compares the wrapper with the machine's real console controller (max difference 0.0) | §2.8 |
| `baselines.py` | Kneser–Ney, LSTM, Transformer (optionally deterministic), ESN, NVAR, LSTM regressor | §2.2 |
| `calib.py` | dense distributions, validation-tuned smoothing, ECE, block bootstrap, Wilson intervals | §2.3–2.5 |
| `text_data.py` | the English corpus (Python language reference, ships with CPython) | §3.3 |
| `exp1_finite_state.py`, `exp1_v2.py` | Exp. 1 finite-state sources (v1, and the calibrated per-variant revision) | §3.1 |
| `exp2_chaos.py`, `exp2_nvar_vpt.py`, `exp2_v2.py` | Exp. 2 Mackey–Glass and Lorenz (v1, NVAR selection, Syn²Pre-Δ and consistent selection) | §3.2 |
| `exp3_text.py`, `exp3_v2.py` | Exp. 3 character-level English (v1 up to 391k; v2 with saved predictions up to 32k) | §3.3 |
| `exp4_long_range.py` | Exp. 4 delayed recall and aⁿbⁿ | §3.5 |
| `exp5_ablation.py` | Exp. 5 ψ / B2 ablation (functions replaced in memory only) | §3.6 |
| `exp6_infill.py` | Exp. 6 infilling vs masked models and Kneser–Ney + Bayes rule | §3.7 |
| `exp7_timing.py` | Exp. 7 single-thread timings — **run it on an otherwise idle machine** | §3.8 |
| `exp8_tuning.py` | Exp. 8 tuned, deterministic neural baselines; `exp8_tuning.py repro` checks bit-reproducibility | §3.9 |
| `analysis_v2.py`, `plots.py` | all figures (`../report/figures/`) and tables (`../report/tables/results_tables.md`, Appendix B) | — |
| `diagram.py` | architecture diagram (`../report/figures/architecture.png`) | §1 |
| `plots.py` with `FIG_DIR=../presentations/figures FIG_SCALE=0.68` | larger-text versions of the figures for the presentation slides | — |
| `fastsyn.py` | optimized Syn²Pre engine: same computations without the per-event rebuild, symbol ids instead of one-hot, integer B2; optional ψ-free tier | §5.1–5.2 |
| `verify_fastsyn.py` | equivalence of `fastsyn.py` with the original in every attention condition, and speed-ups (`results/verify_fastsyn.json`) | §2.8, §5.1 |
| `exp_attention.py` | attention ablation: Exp. 1–4 and 6 in eight variants (soft / exact-match / top-1 / none × B2 on/off), 15 parallel workers (`results/attn/`) | Part 4 |
| `exp_latency.py` | latency, memory and parallel throughput on the laptop CPU, one fresh process per method — **run on an idle machine** (`results/exp_latency.json`) | §5.3 |
| `analysis_attn.py` | Part 4–5 figures and tables (`../report/tables/results_attention.md`, Appendix D); `LANG_REPORT=it` for Italian, `EXTRA=1` for the trade-off figure | Parts 4–5 |
| `exp9_neural_text.py` | Exp. 9: the neural text baselines that hit Exp. 3's wall-clock cap, retrained with 8 threads and early stopping only | §3.10 |
| `exp10_b2mix.py` | Exp. 10: B2 mixed with the B1 attention (weight β chosen on validation) instead of replacing it (`results/b2mix/`) | §4.6 |
| `analysis_b2mix.py` | tables for Exp. 9–10 (`../report/tables/results_extra.md`, Italian with `LANG_REPORT=it`) | Appendix D |
| `prep_household.py` | Exp. 11 data: UCI household power consumption (CC BY 4.0, sha256-checked zip) averaged to hourly kW → `data/household_hourly.csv` | §3.11 |
| `exp11_two_sided.py` | Exp. 11: masks A (past), B (both sides), C (short past) on the same target; repeated-bit check and household demand; original LF3, frozen state verified; fresh 1-thread process per run with 30 min / 4 GB limits (`results/exp11/`) | §3.11 |
| `analysis_exp11.py` | tables and figures for Exp. 11 (`../report/tables/results_exp11.md`, Italian with `LANG_REPORT=it`; slide figures with `FIG_DIR`/`FIG_SCALE`) | §3.11, Appendix D |
| `exp11b_window.py` | Exp. 11 amendment: the window (visible hours h = 2..24, same targets for every h) chosen on validation for every method; own and shared window (`results/exp11b/`) | §3.11 |
| `analysis_exp11b.py` | its tables and figure (`../report/tables/results_exp11b.md`, Italian with `LANG_REPORT=it`) | §3.11, Appendix D |
| `exp11c_detail.py` | Exp. 11: one implementation detail of the original LF3 (`coupled.execute`'s per-witness record) changed in memory only; whole records compared on identical queries, A-B-A timing (`results/exp11c/`) | §3.11 |
| `audit_attention.py` | checks the Part 4–5 tables and headline numbers against the results, and the Italian report against the English one (tables cell by cell, each section’s numbers) | — |
| `figlang.py`, `figlang_it.json` | Italian versions of the Part 1–3 figures: with `FIG_LANG=it`, `plots.py` and `diagram.py` translate each figure’s texts at save time and write `*_it.png` | — |
| `audit_report.py` | recomputes every number of the main-text tables from `results/` and compares with `REPORT.md` | — |
| `from_logs.py` | rebuilds Exp. 3/4 result files from `logs/` if a run is interrupted | — |

## Outputs

- `results/*.json` — per-run summaries (v1 experiments, Exp. 2 supplement, ablation, timing, audits).
- `results/v2/*.npz` — saved predictive distributions on validation and test (Exp. 1, 3, 6, 8), used for
  calibration and paired bootstrap confidence intervals.
- `results/attn/*.json`, `results/exp_latency.json`, `results/verify_fastsyn.json` — attention ablation, laptop latency and engine equivalence.
- `logs/*.log` — progress logs of every run.

## Notes on reproducibility

- Syn²Pre is deterministic. Data generators are seeded (`seed` 0–2).
- The tuned networks of Exp. 8 are **bit-reproducible** (one thread, `torch.use_deterministic_algorithms`,
  no wall-clock budget). The neural runs of Exp. 1–4 and 6 used several threads and a time budget, so
  re-running them reproduces the results up to small numerical differences (discussed in §6.3).
- Wall-clock times inside §3.1–3.5 were measured under shared load; §3.8 and Part 5 give clean timings.
- Hardware: AMD Ryzen 7 5825U (8 cores / 16 threads), 16 GB RAM, no GPU. Absolute times will differ elsewhere.
- Slide decks: everything is in `../presentations/` (see its README).
