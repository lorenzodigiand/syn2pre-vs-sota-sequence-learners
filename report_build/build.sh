#!/usr/bin/env bash
# Build REPORT.pdf from REPORT.md:  pandoc (Markdown -> HTML, TOC)  ->  weasyprint (HTML -> PDF)
set -euo pipefail
cd "$(dirname "$0")"; ROOT=..
# body = report without its first title lines; abstract = the paragraph under "## Abstract"
python3 - <<'PY'
import re
md = open('../REPORT.md', encoding='utf-8').read()
tables = open('../results_tables.md', encoding='utf-8').read().split('\n', 1)[1].strip()
md = re.sub(r'<!-- TABLES -->.*?<!-- /TABLES -->', lambda _: '<!-- TABLES -->\n\n' + tables + '\n\n<!-- /TABLES -->', md, flags=re.S)
open('../REPORT.md', 'w', encoding='utf-8').write(md)          # keep the Markdown report in sync
md = md.split('\n', 1)[1]                                   # drop the '# title' line
m = re.search(r'## Abstract\n\n(.*?)\n\n(?=# )', md, re.S)
abstract = m.group(1).strip() if m else ''
md = md.replace(m.group(0), '') if m else md
md = re.sub(r'^\*Advanced Machine Learning.*\n', '', md, flags=re.M)
open('body.md', 'w', encoding='utf-8').write(md)
open('abstract.md', 'w', encoding='utf-8').write(abstract)
PY
ABS=$(pandoc abstract.md -t html)
python3 -c "import sys;t=open('titlepage.html').read().replace('ABSTRACT_PLACEHOLDER', sys.argv[1]);open('title.gen.html','w').write(t)" "<b>Abstract.</b> ${ABS#<p>}"
pandoc body.md -f markdown+tex_math_dollars+lists_without_preceding_blankline -t html5 -s --toc --toc-depth=2 --mathml \
  --metadata pagetitle="Syn2Pre report" --css "file://$(realpath report.css)" --include-before-body title.gen.html \
  --resource-path="$ROOT" -o report.html
weasyprint -u "$(realpath "$ROOT")/" report.html "$ROOT/REPORT.pdf"
echo "built $ROOT/REPORT.pdf"
