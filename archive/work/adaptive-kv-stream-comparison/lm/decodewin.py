#!/usr/bin/env python3
"""Aggregate a rocprofv3 kernel trace over the DECODE window only.

The window starts at the first decode-shaped `flash_attn_ext_f16<256, 256, 4, 8, ...>` dispatch (4 Q rows,
gx=128 -- the verify/decode band; the prefill instantiation is a different template), so the 63 k-token
prefill, which dominates a whole-run aggregate, is excluded by construction.

Usage: decodewin.py KERNEL_TRACE.csv
"""
import csv, sys
from collections import defaultdict

f = sys.argv[1]
rows = []
t0 = None
with open(f, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        if r.get("Kind") != "KERNEL_DISPATCH":
            continue
        try:
            st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        except (KeyError, ValueError):
            continue
        nm = r.get("Kernel_Name", "")
        if t0 is None and nm.startswith("void flash_attn_ext_f16<256, 256, 4, 8") and r.get("Grid_Size_X") == "128":
            t0 = st
        rows.append((st, en, nm, r.get("Grid_Size_X")))
if t0 is None:
    sys.exit("no decode FA dispatch found")
agg = defaultdict(lambda: [0, 0.0])
tend = 0
for st, en, nm, gx in rows:
    if st < t0:
        continue
    key = nm.split("(")[0][:50] + f" gx={gx}"
    agg[key][0] += 1
    agg[key][1] += (en - st) / 1000.0
    tend = max(tend, en)
tot = sum(v[1] for v in agg.values())
print(f"# {f}: decode window {(tend - t0) / 1e6:.1f} ms, kernel busy {tot:.1f} ms (sum of kernel durations)")
for k, (n, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:16]:
    print(f"{us:9.2f} us n={n:<6d} {k}")
