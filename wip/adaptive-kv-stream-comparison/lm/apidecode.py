#!/usr/bin/env python3
"""Aggregate the HIP API trace over the DECODE window (from the first decode-shaped FA dispatch in the
matching kernel trace to the last event), so the host-side cost per launch can be compared between two arms
that do identical GPU work.  Usage: apidecode.py HIPTrace.csv KernelTrace.csv"""
import csv, sys
from collections import defaultdict

hip_f, ker_f = sys.argv[1], sys.argv[2]
t0 = None
with open(ker_f, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        if r.get("Kind") != "KERNEL_DISPATCH":
            continue
        if r.get("Kernel_Name", "").startswith("void flash_attn_ext_f16<256, 256, 4, 8") and r.get("Grid_Size_X") == "128":
            t0 = int(r["Start_Timestamp"])
            break
if t0 is None:
    sys.exit("no decode FA dispatch")

agg = defaultdict(lambda: [0, 0.0, 0.0])   # fn -> [n, sum_us, max_us]
with open(hip_f, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        try:
            st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        except (KeyError, ValueError):
            continue
        if st < t0:
            continue
        fn = r.get("Function", "?")
        d = (en - st) / 1000.0
        a = agg[fn]
        a[0] += 1
        a[1] += d
        a[2] = max(a[2], d)

tot = sum(v[1] for v in agg.values())
print(f"# {hip_f}: decode-window HIP API total {tot/1000.0:.1f} ms over {sum(v[0] for v in agg.values())} calls")
for fn, (n, s, mx) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:40]:
    print(f"{s/1000.0:8.2f} ms  n={n:<7d} avg={s/n:7.2f} us  max={mx:9.1f} us  {fn}")
