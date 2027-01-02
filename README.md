# Syn²Pre against strong reference sequence learners

Advanced Machine Learning — course project, Lorenzo Di Giandomenico, December 2026.

A study of the **Syn²Pre Core 3 LF3** learning machine (P. Caianiello, DISIM, University of L’Aquila):
how it works, where its attention mechanism is, and how it compares with Kneser–Ney n-grams, LSTMs,
Transformers, echo state networks, NVAR and Gaussian processes on eleven experiments organised by the kind
of sequence, with and without attention, measured for accuracy, latency and feasibility on a CPU-only
laptop (AMD Ryzen 7 5825U, 16 GB, no GPU).

| folder | content |
|---|---|
| [`report/`](report/) | full report in English ([PDF](report/REPORT.pdf), 102 pages) and Italian ([PDF](report/REPORT_it.pdf), 107 pages), experimental plan, figures and result tables |
| [`presentations/`](presentations/) | talks in PowerPoint: [English](presentations/Syn2Pre_short_en.pptx) and [Italian](presentations/Syn2Pre_breve_it.pptx), with their figures and sources |
| [`experiments/`](experiments/) | code, data, results and logs of every experiment ([guide](experiments/README.md)) |
| [`Syn2Pre_Core3_LF3/`](Syn2Pre_Core3_LF3/) | the original Syn²Pre distribution, unmodified |

To reproduce everything: `bash run_all.sh` (package versions in [`requirements.txt`](requirements.txt)).
To rebuild only the report PDFs: `bash report/build/build.sh` and `bash report/build/build.sh it`.

`Syn2Pre_Core3_LF3/` is the **unmodified Syn²Pre distribution provided for the course** (not part of this
project's own work), kept here so that the experiments can be rerun; `sha256sum -c CORE3_LF3_SHA256SUMS`
inside it still passes.

The work was carried out with the assistance of an AI coding assistant (Claude).
