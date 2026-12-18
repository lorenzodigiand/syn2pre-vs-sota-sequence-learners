"""Rebuild result JSON from the progress logs (used when a pool has not finished:
the logs contain every completed job's scores, rounded to 3 decimals / 2 for bpc)."""
import ast, json, re, os
H = os.path.dirname(os.path.abspath(__file__))
def parse(line):
    i = line.index('{'); j = line.rindex('}'); return line[:i].split(), ast.literal_eval(line[i:j + 1])
out = []
for l in open(os.path.join(H, 'logs/exp3.log')):
    if not l.startswith(('SYN', 'BASE')): continue
    head, d = parse(l)
    if head[0] == 'SYN':
        out.append(dict(N=int(head[1]), order=int(head[2]), results={m: dict(acc=a, bpc=b, coverage=c, train_s=float('nan')) for m, (a, b, c) in d.items()}))
    else:
        out.append(dict(N=int(head[1]), results={m: dict(acc=a, bpc=b) for m, (a, b) in d.items()}))
json.dump(out, open(os.path.join(H, 'results/exp3_text_fromlog.json'), 'w'), indent=1)
out = []
for l in open(os.path.join(H, 'logs/exp4.log')):
    if not l.startswith(('recall', 'counting')): continue
    head, d = parse(l)
    out.append(dict(task=head[0], param=int(head[1]), model=head[2], seed=int(head[3]), results={k: dict(episode_acc=v) for k, v in d.items()}))
json.dump(out, open(os.path.join(H, 'results/exp4_long_range_fromlog.json'), 'w'), indent=1)
print(len(out))
