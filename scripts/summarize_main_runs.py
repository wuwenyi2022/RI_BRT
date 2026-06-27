#!/usr/bin/env python3
"""Summarize main-method logs by method and seed."""
import pathlib
import re
import statistics as st
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "logs")
pat_file = re.compile(r"(?P<method>.+)_seed_(?P<seed>\d+)\.log$")
pat_test = re.compile(r"(?P<name>test(?:_rotated)?) Accuracy: (?P<acc>[0-9.]+)")
pat_val = re.compile(r"val_acc[^=]*=\s*(?P<acc>[0-9.]+)")

rows = {}
for p in sorted(root.rglob("*.log")):
    mfile = pat_file.match(p.name)
    if not mfile:
        continue
    method = mfile.group("method")
    seed = int(mfile.group("seed"))
    txt = p.read_text(errors="ignore")
    tests = [(m.group("name"), float(m.group("acc"))) for m in pat_test.finditer(txt)]
    if not tests:
        continue
    for name, acc in tests:
        rows.setdefault((method, name), {})[seed] = acc

print(f"summary for {root}")
for (method, metric), by_seed in sorted(rows.items()):
    vals = [by_seed[s] for s in sorted(by_seed)]
    if len(vals) == 1:
        stat = f"{vals[0]:.4f} (n=1)"
    else:
        stat = f"{st.mean(vals):.4f} 卤 {st.pstdev(vals):.4f} (n={len(vals)})"
    print(f"{method:10s} {metric:12s}: {stat} seeds={sorted(by_seed)} values={vals}")

