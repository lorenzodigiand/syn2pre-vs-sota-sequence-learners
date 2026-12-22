# Syn²Pre against strong reference sequence learners

Advanced Machine Learning — course project, Lorenzo Di Giandomenico, December 2026.

A study of the **Syn²Pre Core 3 LF3** learning machine (P. Caianiello, DISIM, University of L’Aquila):
how it works, where its attention mechanism is, and how it compares with Kneser–Ney n-grams, LSTMs,
Transformers, echo state networks, NVAR and Gaussian processes on eleven experiments organised by the kind
of sequence, with and without attention, measured for accuracy, latency and feasibility on a CPU-only
laptop (AMD Ryzen 7 5825U, 16 GB, no GPU).

| what | where |
|---|---|
| Full report, English (102 pages) | [`REPORT.pdf`](REPORT.pdf) · source [`REPORT.md`](REPORT.md) |
| Full report, Italian (107 pages) | [`REPORT_it.pdf`](REPORT_it.pdf) · source [`REPORT_it.md`](REPORT_it.md) |
| All result tables | [`results_tables.md`](results_tables.md) · attention and efficiency: [`results_attention.md`](results_attention.md) ([Italian](results_attention_it.md)) |
| Experiment 11 (from the project feedback): plan written before the run, with the pilot row | [`EXP11_PLAN.md`](EXP11_PLAN.md) · results [`results_exp11.md`](results_exp11.md), window chosen on validation [`results_exp11b.md`](results_exp11b.md) · report §3.11 |
| Talks as PDF (offline copies, slides as images; rebuild with `python3 slides_src/export_pdf.py <deck> <out.pdf>`) | short: [`Presentation_short_en.pdf`](Presentation_short_en.pdf) · [`Presentazione_breve_it.pdf`](Presentazione_breve_it.pdf); full: [`Presentation_full_en.pdf`](Presentation_full_en.pdf) · [`Presentazione_completa_it.pdf`](Presentazione_completa_it.pdf) |
| Slide deck sources: short talk (15–20 min, 15 slides) and full talk (27 slides) | English: [`slides_src/en_short`](slides_src/en_short) · [`slides_src/en_long`](slides_src/en_long) · Italian: [`slides_src/it_short`](slides_src/it_short) · [`slides_src/it_long`](slides_src/it_long) |
| Experiment code, results and logs | [`experiments/`](experiments/) — see [`experiments/README.md`](experiments/README.md) |
| Figures (report / slides) | [`figures/`](figures/) · [`figures_slides/`](figures_slides/) |
| Reproduce everything | `bash run_all.sh` (pinned versions in [`requirements.txt`](requirements.txt)) |
| Rebuild the PDFs | `bash report_build/build.sh` · `bash report_build/build.sh it` |

`Syn2Pre_Core3_LF3/` is the **unmodified Syn²Pre distribution provided for the course** (not part of this
project's own work), kept here so that the experiments can be rerun; `sha256sum -c CORE3_LF3_SHA256SUMS`
inside it still passes.

The work was carried out with the assistance of an AI coding assistant (Claude).
