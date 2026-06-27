#!/usr/bin/env python3
import re, sys, pathlib, statistics as st
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'logs')
pat_test = re.compile(r'(?P<name>test(?:_rotated)?) Accuracy: (?P<acc>[0-9.]+)')
pat_val = re.compile(r'best_val_acc\s*=\s*([0-9.]+)')
vals = {}
for p in root.rglob('*.log'):
    txt = p.read_text(errors='ignore')
    for m in pat_test.finditer(txt):
        vals.setdefault(m.group('name'), []).append(float(m.group('acc')))
print('summary for', root)
for k, arr in sorted(vals.items()):
    if len(arr) == 1:
        print(f'{k}: {arr[0]:.4f} (n=1)')
    else:
        print(f'{k}: {st.mean(arr):.4f} ± {st.pstdev(arr):.4f} (n={len(arr)}) values={arr}')

