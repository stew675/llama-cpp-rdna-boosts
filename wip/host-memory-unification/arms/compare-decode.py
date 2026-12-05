#!/usr/bin/env python3
"""Compare two rocprofv3 kernel traces over the DECODE WINDOW: per kernel (name prefix + grid), the
dispatch COUNT and the median/mean/p95 duration in each arm, and their ratio.

`decodewin.py` (archived, `archive/work/adaptive-kv-stream-comparison/lm/`) aggregates ONE trace; this is the
same window rule applied to an arm PAIR, because the campaign's question is "what moved between these two
arms", and a total (kernel busy) hides that only part of the kernel set moves.

The window is the archived one: it starts at the first decode-shaped
`void flash_attn_ext_f16<256, 256, 4, 8, ...> gx=128` dispatch (4 Q rows, the verify/decode band), so the
63 k prefill -- which dominates a whole-trace aggregate -- is excluded by construction.

Usage: compare-decode.py BAD_kernel_trace.csv GOOD_kernel_trace.csv [prefix_filter]
"""
import csv
import statistics
import sys
from collections import defaultdict


def load(path):
    rows, t0 = [], None
    with open(path, newline="", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if r.get("Kind") != "KERNEL_DISPATCH":
                continue
            try:
                st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            except (KeyError, ValueError):
                continue
            nm = r.get("Kernel_Name", "")
            if t0 is None and nm.startswith("void flash_attn_ext_f16<256, 256, 4, 8") \
                    and r.get("Grid_Size_X") == "128":
                t0 = st
            rows.append((st, en, nm, r.get("Grid_Size_X"), r.get("Queue_Id")))
    if t0 is None:
        sys.exit(f"{path}: no decode FA dispatch found")
    agg = defaultdict(list)
    queues = defaultdict(int)
    tend = 0
    for st, en, nm, gx, qid in rows:
        if st < t0:
            continue
        agg[f"{nm.split('(')[0][:46]} gx={gx}"].append((en - st) / 1000.0)
        queues[qid] += 1
        tend = max(tend, en)
    return agg, (tend - t0) / 1e6, queues


bad, bw, bq = load(sys.argv[1])
good, gw, gq = load(sys.argv[2])
flt = sys.argv[3] if len(sys.argv) > 3 else ""
print(f"# window  bad {bw:7.1f} ms   good {gw:7.1f} ms   (decode only)")
print(f"# kernel sum bad {sum(sum(v) for v in bad.values())/1000:7.2f} s   good {sum(sum(v) for v in good.values())/1000:7.2f} s")
print(f"# queues seen (dispatch count): bad {dict(bq)}  good {dict(gq)}")
print(f"{'kernel':50s} {'n_bad':>6s} {'n_good':>6s} {'bad med':>8s} {'good med':>8s} {'ratio':>6s} {'bad sum':>9s}")
for k in sorted(set(bad) | set(good), key=lambda k: -sum(bad.get(k, [0]))):
    if flt and flt not in k:
        continue
    b, g = bad.get(k, []), good.get(k, [])
    mb = statistics.median(b) if b else 0.0
    mg = statistics.median(g) if g else 0.0
    ratio = (mb / mg) if mg else 0.0
    print(f"{k[:50]:50s} {len(b):6d} {len(g):6d} {mb:8.1f} {mg:8.1f} {ratio:6.2f} {sum(b)/1000:9.2f}")
