# Presentations

| file | content |
|---|---|
| [`Syn2Pre_short_en.pptx`](Syn2Pre_short_en.pptx) | short talk, English (15 slides, 15–20 minutes, with speaker notes) |
| [`Syn2Pre_breve_it.pptx`](Syn2Pre_breve_it.pptx) | short talk, Italian (15 slides, 15–20 minutes, with speaker notes) |
| [`figures/`](figures/) | slide versions of the charts, written by the scripts in `../experiments/` (`FIG_DIR=../presentations/figures`) |
| [`source/`](source/) | HTML sources of the original decks: short (`en_short`, `it_short`) and full, 27 slides (`en_long`, `it_long`) |

The PowerPoint files are the current versions of the short talk: they were edited by hand after the HTML sources.
To make a PDF from a source deck: `python3 presentations/source/export_pdf.py <deck> <out.pdf>` (needs Firefox and WeasyPrint).
