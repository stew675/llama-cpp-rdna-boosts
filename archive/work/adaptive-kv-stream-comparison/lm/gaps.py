#!/usr/bin/env python3
"""Where does the GPU go IDLE?  A kernel timeline says how much work was executed; the gaps between
consecutive kernels say who starved.  For the decode window (the first decode-shaped FA dispatch onward)
print the gaps over a threshold with the kernel that precedes them, so a stall can be attributed to the
op that follows it (host-bound? copy-bound? a stream wait?).

Usage: gaps.py KERNEL_TRACE.csv [min_gap_us]
"""
import csv, sys
from collections import defaultdict

f = sys.argv[1]
min_gap = float(sys.argv[2]) if len(sys.argv) > 2 else 500.0   # us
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
        rows.append((st, en, nm.split("(")[0][:46], r.get("Stream_Id"), r.get("Grid_Size_X")))
rows = [r for r in rows if r[0] >= (t0 or 0)]
rows.sort()
prev_end = rows[0][1]
per_stream = defaultdict(int)
gaps = []
for st, en, nm, sid, gx in rows[1:]:
    g = (st - prev_end) / 1000.0
    if g >= min_gap:
        gaps.append((g, prev_end, nm, sid, gx))
        per_stream[sid] += g
    prev_end = max(prev_end, en)
tot = sum(g[0] for g in gaps)
print(f"# {f}: {len(gaps)} gaps >= {min_gap:.0f} us, {tot/1000.0:.2f} ms total")
print("by stream: " + ", ".join(f"stream {k}: {v/1000.0:.1f} ms" for k, v in sorted(per_stream.items())))
for g, t, nm, sid, gx in sorted(gaps, reverse=True)[:18]:
    print(f"{g/1000.0:8.2f} ms  after {nm:<48} stream={sid} gx={gx}")
