# Syn²Pre vs state-of-the-art sequence learners

Advanced Machine Learning — course project, Lorenzo Di Giandomenico, December 2026.

A study of the **Syn²Pre Core 3 LF3** learning machine (P. Caianiello, DISIM, University of L’Aquila):
how it works, and how it compares with Kneser–Ney n-grams, LSTMs, Transformers, echo state networks,
NVAR and Gaussian processes on eight experiments organised by the kind of sequence.

| what | where |
|---|---|
| Full report (49 pages) | [`REPORT.pdf`](REPORT.pdf) · source [`REPORT.md`](REPORT.md) |
| All result tables | [`results_tables.md`](results_tables.md) |
| Experiment code, results and logs | [`experiments/`](experiments/) — see [`experiments/README.md`](experiments/README.md) |
| Figures (report / slides) | [`figures/`](figures/) · [`figures_slides/`](figures_slides/) |
| Reproduce everything | `bash run_all.sh` (pinned versions in [`requirements.txt`](requirements.txt)) |
| Rebuild the PDF | `bash report_build/build.sh` |

`Syn2Pre_Core3_LF3/` is the **unmodified Syn²Pre distribution provided for the course** (not part of this
project's own work), kept here so that the experiments can be rerun; `sha256sum -c CORE3_LF3_SHA256SUMS`
inside it still passes.

The work was carried out with the assistance of an AI coding assistant (Claude).
