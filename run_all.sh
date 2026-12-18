#!/usr/bin/env bash
# Reproduce every result, figure and table of REPORT.md, then rebuild REPORT.pdf.
#
#   bash run_all.sh                 # everything (~20 h on 16 CPU cores; Syn2Pre's O(N^2) runs dominate)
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

# 2. figures, tables, audit, PDF
run diagram         diagram.py
run plots           plots.py
(cd experiments && FIG_DIR=../figures_slides FIG_SCALE=0.68 "$PY" -W ignore plots.py > logs/plots_slides.log 2>&1) && echo "slide figures: figures_slides/"
run audit           audit_report.py
bash report_build/build.sh
echo "done: REPORT.pdf"
