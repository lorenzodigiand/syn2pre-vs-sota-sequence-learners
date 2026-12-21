"""Italian versions of the Part 1-3 figures without touching the plotting code.

With FIG_LANG=it, plots.py / analysis_v2.py / diagram.py call install(): every Figure.savefig first translates
the figure's texts (titles, axis labels, tick labels, legends, annotations) with the dictionary in figlang_it.json,
writes decimal commas in numeric tick labels, and saves to <name>_it.png. FIG_LANG=dump only lists the strings.
"""
import os, re, json
import matplotlib.figure, matplotlib.text

HERE = os.path.dirname(os.path.abspath(__file__))
DICT_PATH = os.path.join(HERE, 'figlang_it.json')
NUMERIC = re.compile(r'^[\s−\-+]*[\d\s  ]*[.,]?\d*%?$')


def texts(fig):
    out = list(fig.texts)
    if getattr(fig, '_suptitle', None) is not None: out.append(fig._suptitle)
    for lg in fig.legends: out += lg.get_texts() + [lg.get_title()]
    for ax in fig.axes:
        out += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        out += ax.get_xticklabels() + ax.get_yticklabels() + ax.texts
        out += [c for c in ax.get_children() if isinstance(c, matplotlib.text.Text)]
        if ax.get_legend() is not None: out += ax.get_legend().get_texts() + [ax.get_legend().get_title()]
    seen, uniq = set(), []
    for t in out:
        if id(t) not in seen: seen.add(id(t)); uniq.append(t)
    return uniq


def install(mode):
    orig = matplotlib.figure.Figure.savefig
    D = json.load(open(DICT_PATH, encoding='utf-8')) if mode == 'it' else {}
    found = set()

    def tr(s):
        if s in D: return D[s]
        if NUMERIC.match(s.strip() or 'x') and '.' in s: return s.replace('.', ',')
        out = s
        for k in sorted((k for k in D if k.startswith('~')), key=len, reverse=True):   # '~fragment': replaced inside longer strings
            out = out.replace(k[1:], D[k])
        return out

    def sv(self, fname, *a, **k):
        if mode == 'dump':
            for x in (getattr(self, '_slide_legend', None) or ((), ()))[1]: found.add(x)
            for t in texts(self):
                s = t.get_text()
                if s.strip() and not NUMERIC.match(s.strip()): found.add(s)
            with open(os.path.join(HERE, 'logs', 'figlang_strings.json'), 'w', encoding='utf-8') as f:
                json.dump(sorted(found), f, ensure_ascii=False, indent=0)
            return
        for ax in self.axes:                                 # tick labels: translate what each formatter produces
            for axis in (ax.xaxis, ax.yaxis):
                for get, put in ((axis.get_major_formatter, axis.set_major_formatter), (axis.get_minor_formatter, axis.set_minor_formatter)):
                    f = get()
                    if not getattr(f, '_figlang', False):
                        base = type(f)
                        def call(self, x, pos=None, _base=base): return tr(_base.__call__(self, x, pos))
                        f.__class__ = type('It' + base.__name__, (base,), {'__call__': call, '_figlang': True})
        for t in texts(self):
            s = t.get_text()
            if s: t.set_text(tr(s))
        if getattr(self, '_slide_legend', None):               # slide mode draws its legend at save time
            h, l = self._slide_legend; self._slide_legend = (h, [tr(x) for x in l])
        root, ext = os.path.splitext(str(fname))
        if not root.endswith('_it'): root += '_it'           # idempotent: the hook may be stacked (plots.py is imported twice)
        return orig(self, root + ext, *a, **k)

    matplotlib.figure.Figure.savefig = sv
