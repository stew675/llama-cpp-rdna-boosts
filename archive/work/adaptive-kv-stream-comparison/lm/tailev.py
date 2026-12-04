#!/usr/bin/env python3
"""Print the last N events of a rocprofv3 trace, grouped, so the DECODE tail can be compared between
two runs whose prefill dwarfs it.  Args: <csv> <kernel|copy> [last_n]"""
import csv, sys
from collections import defaultdict
f, kind = sys.argv[1], sys.argv[2]
last_n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
rows = []
with open(f, newline="", errors="replace") as fh:
    for row in csv.DictReader(fh):
        if row.get("Kind") != ("KERNEL_DISPATCH" if kind == "kernel" else "MEMORY_COPY"):
            continue
        try:
            rows.append((int(row["Start_Timestamp"]), int(row["End_Timestamp"]), row))
        except (KeyError, ValueError):
            continue
rows.sort()
tail = rows[-last_n:]
agg = defaultdict(lambda: [0, 0.0])
for st, en, r in tail:
    if kind == "kernel":
        nm = r.get("Kernel_Name", "?").split("(")[0][:52]
        key = f"{nm} gx={r.get('Grid_Size_X')}"
    else:
        key = r.get("Direction", "?")
    agg[key][0] += 1
    agg[key][1] += (en - st) / 1000.0
span = (tail[-1][1] - tail[0][0]) / 1e6
print(f"# {f}: last {last_n} {kind} events spanning {span:.1f} ms")
for k, (n, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:14]:
    print(f"{us/1000.0:9.2f} ms n={n:<6d} {k}")
