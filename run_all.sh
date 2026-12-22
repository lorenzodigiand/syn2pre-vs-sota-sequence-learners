#!/usr/bin/env bash
# Reproduce every result, figure and table of REPORT.md / REPORT_it.md, then rebuild REPORT.pdf and REPORT_it.pdf.
#
#   bash run_all.sh                 # everything (~27 h on 16 CPU threads; Syn2Pre's O(N^2) reference runs dominate)
#   bash run_all.sh quick           # skip the slow Exp. 3 and 4 (~7 h); their existing results are reused
#   PY=/path/to/python bash run_all.sh
#
# Stages run in the order the report depends on them. Each stage logs to experiments/logs/<stage>.log.
# Results go to experiments/results/, figures to figures/, tables to results_tables.md.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-../machine_learning/bin/python}"
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"     # absolute path, usable from any folder
export OPENBLAS_NUM_THREADS=1
MODE="${1:-all}"
mkdir -p experiments/logs
run() {                       # run <name> <script> [args...]
  local name=$1; shift
  echo "[$(date +%H:%M:%S)] $name"
  (cd experiments && "$PY" -W ignore "$@" > "logs/$name.log" 2>&1) || { echo "FAILED: $name (see experiments/logs/$name.log)"; exit 1; }
}

# 0. integrity of the distribution and equivalence of the wrapper with the real console
(cd Syn2Pre_Core3_LF3 && sha256sum -c --quiet CORE3_LF3_SHA256SUMS) && echo "Syn2Pre distribution: checksums OK"
run verify_wrapper  verify_wrapper.py
run exp8_repro      exp8_tuning.py repro

# 1. experiments (v1 runs first: later analyses reuse some of their outputs)
run exp1            exp1_finite_state.py
run exp1_v2         exp1_v2.py
run exp2            exp2_chaos.py
run exp2_nvar       exp2_nvar_vpt.py
run exp2_v2         exp2_v2.py
if [[ "$MODE" == all ]]; then
  run exp3          exp3_text.py          # several hours (Syn2Pre at 32k)
  run exp3_v2       exp3_v2.py            # ~2.5 h
  run exp4          exp4_long_range.py    # many hours (T=50 spanning windows)
fi
run exp5            exp5_ablation.py
run exp6            exp6_infill.py
run exp8            exp8_tuning.py
run exp7_timing     exp7_timing.py        # run on an otherwise idle machine: timings are reported as measured

# 1b. attention ablation and efficiency (Parts 4-5): optimized engine, verified against the original first
run verify_fastsyn  verify_fastsyn.py     # equivalence and speed-up of experiments/fastsyn.py (~10 min)
run attention       exp_attention.py      # 144 jobs on 15 worker processes (~2.1 h)
run latency         exp_latency.py        # run on an otherwise idle machine (~30 min)
run b2mix           exp10_b2mix.py        # Exp. 10: B2 mixed with B1 (~1 h)
run neural_text     exp9_neural_text.py   # Exp. 9: neural text baselines without the time cap (~3 h)
run exp11           exp11_two_sided.py all # Exp. 11 (feedback): what the second side adds; data/household_hourly.csv (~10 min, run on an idle machine)
run exp11b          exp11b_window.py all  # Exp. 11 amendment: window size chosen on validation, h = 2..24 (~50 min)
run exp11c          exp11c_detail.py all  # Exp. 11: one detail of the original code changed in memory; identical answers, timing (~25 min, idle machine)

# 2. figures, tables, audit, PDF
run diagram         diagram.py
run plots           plots.py
(cd experiments && FIG_LANG=it "$PY" -W ignore plots.py > logs/plots_it.log 2>&1 && FIG_LANG=it "$PY" -W ignore diagram.py >> logs/plots_it.log 2>&1) && echo "Italian figures: figures/*_it.png"
(cd experiments && FIG_DIR=../figures_slides FIG_SCALE=0.68 "$PY" -W ignore plots.py > logs/plots_slides.log 2>&1 && FIG_LANG=it FIG_DIR=../figures_slides FIG_SCALE=0.68 "$PY" -W ignore plots.py >> logs/plots_slides.log 2>&1) && echo "slide figures: figures_slides/"
(cd experiments && for L in en it; do LANG_REPORT=$L EXTRA=1 "$PY" -W ignore analysis_attn.py > logs/analysis_attn_$L.log 2>&1;
  FIG_DIR=../figures_slides FIG_SCALE=0.68 LANG_REPORT=$L EXTRA=1 "$PY" -W ignore analysis_attn.py >> logs/analysis_attn_$L.log 2>&1; done) && echo "attention figures and results_attention[_it].md"
run audit           audit_report.py
(cd experiments && "$PY" -W ignore analysis_b2mix.py > logs/analysis_b2mix.log 2>&1 && LANG_REPORT=it "$PY" -W ignore analysis_b2mix.py >> logs/analysis_b2mix.log 2>&1) && echo "results_extra[_it].md"
(cd experiments && for L in en it; do LANG_REPORT=$L "$PY" -W ignore analysis_exp11.py > logs/analysis_exp11_$L.log 2>&1;
  FIG_DIR=../figures_slides FIG_SCALE=0.68 LANG_REPORT=$L "$PY" -W ignore analysis_exp11.py >> logs/analysis_exp11_$L.log 2>&1; done) && echo "Exp. 11 figures and results_exp11[_it].md"
(cd experiments && for L in en it; do LANG_REPORT=$L "$PY" -W ignore analysis_exp11b.py > logs/analysis_exp11b_$L.log 2>&1;
  FIG_DIR=../figures_slides FIG_SCALE=0.68 LANG_REPORT=$L "$PY" -W ignore analysis_exp11b.py >> logs/analysis_exp11b_$L.log 2>&1; done) && echo "Exp. 11 amendment: figure and results_exp11b[_it].md"
run audit_attention audit_attention.py   # Parts 4-5 and Exp. 11 tables and claims, and the Italian report against the English one
bash report_build/build.sh
bash report_build/build.sh it
# 3. offline PDFs of the four slide decks (headless Firefox)
for D in "en_short Presentation_short_en.pdf" "it_short Presentazione_breve_it.pdf" "en_long Presentation_full_en.pdf" "it_long Presentazione_completa_it.pdf"; do
  python3 slides_src/export_pdf.py $D > /dev/null; done && echo "slide PDFs rebuilt"
echo "done: REPORT.pdf, REPORT_it.pdf"
