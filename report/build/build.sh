#!/usr/bin/env bash
# Build REPORT.pdf from REPORT.md:  pandoc (Markdown -> HTML, TOC)  ->  weasyprint (HTML -> PDF)
set -euo pipefail
cd "$(dirname "$0")"; ROOT=..
LANG_R="${1:-en}"
if [ "$LANG_R" = it ]; then SRC=REPORT_it.md; OUT=REPORT_it.pdf; TP=titlepage_it.html; ABSW="Sommario"; HTML=report_it.html; XCSS=(--css "file://$(realpath report_it.css)"); else XCSS=(); SRC=REPORT.md; OUT=REPORT.pdf; TP=titlepage.html; ABSW="Abstract"; HTML=report.html; fi
export SRC
# body = report without its first title lines; abstract = the paragraph under "## Abstract"
python3 - <<'PY'
import re
import os
src = '../' + os.environ['SRC']
md = open(src, encoding='utf-8').read()
tables = open('../tables/results_tables.md', encoding='utf-8').read().split('\n', 1)[1].strip()
md = re.sub(r'<!-- TABLES -->.*?<!-- /TABLES -->', lambda _: '<!-- TABLES -->\n\n' + tables + '\n\n<!-- /TABLES -->', md, flags=re.S)
open(src, 'w', encoding='utf-8').write(md)          # keep the Markdown report in sync
md = md.split('\n', 1)[1]                                   # drop the '# title' line
m = re.search(r'## (?:Abstract|Sommario)\n\n(.*?)\n\n(?=# )', md, re.S)
abstract = m.group(1).strip() if m else ''
md = md.replace(m.group(0), '') if m else md
md = re.sub(r'^\*Advanced Machine Learning.*\n', '', md, flags=re.M)
open('body.md', 'w', encoding='utf-8').write(md)
open('abstract.md', 'w', encoding='utf-8').write(abstract)
PY
ABS=$(pandoc abstract.md -t html)
python3 -c "import sys;t=open(sys.argv[2]).read().replace('ABSTRACT_PLACEHOLDER', sys.argv[1]);open('title.gen.html','w').write(t)" "<b>$ABSW.</b> ${ABS#<p>}" "$TP"
pandoc body.md -f markdown+tex_math_dollars+lists_without_preceding_blankline -t html5 -s --toc --toc-depth=2 --mathml \
  --metadata pagetitle="Syn2Pre report" --css "file://$(realpath report.css)" "${XCSS[@]}" --include-before-body title.gen.html \
  --resource-path="$ROOT" -o "$HTML"
weasyprint -u "$(realpath "$ROOT")/" "$HTML" "$ROOT/$OUT"
echo "built $ROOT/$OUT"
