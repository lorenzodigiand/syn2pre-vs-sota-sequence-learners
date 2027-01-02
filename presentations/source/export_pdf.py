"""Offline PDF of a slide deck: each slide is rendered by headless Firefox at 1920x1080 and the
PNGs are joined losslessly into one PDF (pages are images; speaker notes are not included).
Usage: python3 presentations/source/export_pdf.py <deck> <out.pdf>     deck: en_short | it_short | en_long | it_long
Charts are referenced in the decks by artifact blob id; BLOBS maps each id to its file in presentations/figures/."""
import json, os, re, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # presentations/
BLOBS = {
 'en_short': {'2ae747ee96a9e78d75c17f513e4a36aa': 'exp11_example.png', '4c497f4f497aee88a0e0ba651840a03b': 'attn_exp1.png', '04bd6ae3ef8d61d98a5ac3c461f9cdc9': 'attn_exp4.png', '8d8b6bd30c516af39db6ae36f4f31975': 'tradeoff.png'},
 'it_short': {'1d6fd11f8db3a7302ac3e518bbf5965e': 'exp11_example_it.png', '34fa6d54d93fce900d2978d18924f487': 'attn_exp1_it.png', '20142739831d38673645f474d8995c93': 'attn_exp4_it.png', '53caf41c3da704ba753c53d01cea5860': 'tradeoff_it.png'},
 'en_long': {'fb8e8e005b140eb98662a1008e03bcad': 'exp11_example.png', 'f52bfe0f7fa32e07dce1879e59a62154': 'attn_exp1.png', 'e325ab544f2e59c23846d2158a79f023': 'attn_exp4.png', '0b867bc66ce1e38a0ab65dc8a6a5aac6': 'tradeoff.png',
             'a596074cb1552b2a55cded9a88968dd7': 'attn_exp3.png', '18e53af5b183877d903e3a2501e011db': 'exp2_chaos.png', 'eb83d87fc25e2f30f18c41709e65f487': 'exp7_timing.png',
             '375ec0679616569cc269a648345b808a': 'exp4_long_range.png', '9f43077a7f47f4225653ef6f71fced6a': 'exp8_tuning.png', '98cb39fae4dac39579aa4e24619bef7c': 'exp11_tradeoff.png'},
 'it_long': {'21ee881546f19ef8bed38d75fec04e87': 'exp11_example_it.png', '3c59ef3a2ccdb176f0bf70419ff702ca': 'attn_exp1_it.png', '5d6bf985f492261f2fdb2cd6b46fa2e6': 'attn_exp4_it.png', 'ba7a52f2455e34a519e6d6cba87e58f1': 'tradeoff_it.png',
             'c4130c3b2a91d52cfe6a579b093869de': 'attn_exp3_it.png', '02d9691c102f26479c5cbb51a2cf0f68': 'exp2_chaos_it.png', '3d1fd7be1daffb99357dad5452d67391': 'exp7_timing_it.png',
             '6b724b1eda2b14847f57536c178425b3': 'exp4_long_range_it.png', '8e93970bbfd2c3e003a18b58c88acd96': 'exp8_tuning_it.png', '95494971649e878aa9b14ae273c3c464': 'exp11_tradeoff_it.png'}}


def connector(m):
    """<x-connector> is drawn by the live viewer only; draw it as an SVG arrow here."""
    g = dict(re.findall(r'(x1|y1|x2|y2)="([0-9.]+)"', m.group(0)))
    return (f'<svg style="position:absolute;left:0;top:0;width:10px;height:10px;overflow:visible"><defs><marker id="ah" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto" markerUnits="userSpaceOnUse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="#15202B"/></marker></defs><line x1="{g["x1"]}" y1="{g["y1"]}" x2="{g["x2"]}" y2="{g["y2"]}" stroke="#15202B" stroke-width="3" marker-end="url(#ah)"/></svg>')


def render(L, S):
    src = os.path.join(ROOT, 'source', L, 'project'); d = json.load(open(os.path.join(src, 'deck.json')))
    css = open(os.path.join(src, 'deck.css')).read(); lang = 'it' if L.startswith('it') else 'en'
    fonts = ''.join(f'<link rel="stylesheet" href="{v["href"]}">' for v in d['faces'].values() if 'href' in v)
    os.makedirs(os.path.join(S, 'prof'), exist_ok=True); pngs = []
    for i, sid in enumerate(d['order'], 1):
        s = open(os.path.join(src, 'slides', f'{sid}.html'), encoding='utf-8').read()
        for b, f in BLOBS[L].items(): s = s.replace('/_blob/' + b, 'file://' + os.path.join(ROOT, 'figures', f))
        left = re.findall(r'/_blob/[0-9A-Za-z]+', s); assert not left, (sid, left)
        s = re.sub(r'<x-connector[^>]*></x-connector>', connector, s)
        html = (f'<html lang="{lang}"><head><meta charset="utf-8">{fonts}<style>{css}\nhtml,body{{margin:0;overflow:hidden;width:1920px;height:1080px;'
                f'counter-reset:page {i - 1}}} section{{width:1920px;height:1080px;position:relative;overflow:hidden}} aside{{display:none}} *{{animation:none!important}}</style></head><body>{s}</body></html>')
        h = os.path.join(S, f's{i:02d}.html'); p = os.path.join(S, f's{i:02d}.png'); open(h, 'w', encoding='utf-8').write(html)
        subprocess.run(['timeout', '60', 'firefox', '--headless', '-no-remote', '-profile', os.path.join(S, 'prof'), '--window-size=1920,1080',
                        '--screenshot', p, 'file://' + h], capture_output=True)
        assert os.path.exists(p), sid; pngs.append(p)
    return d, pngs


def main(L, out):
    S = tempfile.mkdtemp(prefix=f'deck_{L}_'); d, pngs = render(L, S)
    imgs = ''.join(f'<div class="p"><img src="file://{p}"></div>' for p in pngs)
    book = os.path.join(S, 'book.html')
    open(book, 'w', encoding='utf-8').write(f'<html><head><meta charset="utf-8"><title>{d["title"]}</title><meta name="author" content="Lorenzo Di Giandomenico"><style>@page{{size:1920px 1080px;margin:0}} body{{margin:0}} .p{{width:1920px;height:1080px;page-break-after:always}} .p:last-child{{page-break-after:auto}} img{{display:block;width:1920px;height:1080px}}</style></head><body>{imgs}</body></html>')
    subprocess.run(['weasyprint', '-u', 'file:///', book, out], check=True, capture_output=True)
    print(L, len(pngs), 'slides ->', out, '| slide images in', S)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
