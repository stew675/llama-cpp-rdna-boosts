#!/usr/bin/env python3
"""Per-stream gap census of the decode window: which stream carries the holes, which kernels sit around
them, and how many kernels each stream runs.  Usage: streamgap.py TRACE.csv"""
import csv, sys
from collections import defaultdict

f = sys.argv[1]
rows, t0 = [], None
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
        rows.append((st, en, nm.split("(")[0][:44], r.get("Stream_Id"), r.get("Grid_Size_X")))
rows = [r for r in rows if r[0] >= (t0 or 0)]
rows.sort()

nk = defaultdict(int)
busy = defaultdict(float)
for st, en, nm, sid, gx in rows:
    nk[sid] += 1
    busy[sid] += (en - st) / 1000.0

gaps = defaultdict(list)          # (stream of the PREVIOUS kernel) -> [(gap_us, prev_name, next_name, next_stream)]
prev = None
for st, en, nm, sid, gx in rows:
    if prev is not None:
        g = (st - prev[1]) / 1000.0
        if g > 0:
            gaps[prev[3]].append((g, prev[2], nm))
    prev = (st, en, nm, sid)

win = (max(r[1] for r in rows) - min(r[0] for r in rows)) / 1e6
print(f"# {f}: window {win:.1f} ms")
for sid in sorted(nk):
    big = [x for x in gaps[sid] if x[0] >= 20]
    print(f"stream {sid}: kernels={nk[sid]:<6d} busy={busy[sid]/1000.0:8.2f} ms  gaps>=20us={len(big):<5d} "
          f"gap_sum={sum(x[0] for x in big)/1000.0:7.2f} ms  mean_gap={ (sum(x[0] for x in big)/len(big) if big else 0):6.1f} us")

# the pair that repeats most often across a gap >= 20 us, per stream
for sid in sorted(nk):
    big = [x for x in gaps[sid] if x[0] >= 20]
    if not big:
        continue
    cnt = defaultdict(lambda: [0, 0.0])
    for g, a, b in big:
        cnt[(a, b)][0] += 1
        cnt[(a, b)][1] += g
    print(f"\n--- stream {sid}: the gap pairs, most frequent first")
    for (a, b), (n, s) in sorted(cnt.items(), key=lambda kv: -kv[1][0])[:10]:
        print(f"{n:5d}x {s/n:8.1f} us avg  {a:<44} -> {b}")
