#!/usr/bin/env python3
"""Union-idle per time bucket over the decode window: WHERE is the GPU starved?"""
import csv, sys
from collections import defaultdict
kf = sys.argv[1]
bucket_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
ev, t0 = [], None
with open(kf, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        if r.get("Kind") != "KERNEL_DISPATCH":
            continue
        st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        if t0 is None and r.get("Kernel_Name", "").startswith("void flash_attn_ext_f16<256, 256, 4, 8") \
                and r.get("Grid_Size_X") == "128":
            t0 = st
        ev.append((st, en))
ev = [e for e in ev if e[0] >= t0]
ev.sort()
busy = defaultdict(float)
idle = defaultdict(float)
prev_end = ev[0][1]
b0 = ev[0][0]
for st, en in ev[1:]:
    b = int((st - b0) / (bucket_ms * 1e6))
    if st > prev_end:
        idle[b] += (st - prev_end) / 1000.0
    busy[b] += (en - st) / 1000.0
    prev_end = max(prev_end, en)
print(f"# {kf}: {bucket_ms:.0f} ms buckets, idle = union holes, busy = sum of kernel durations")
for b in sorted(set(busy) | set(idle)):
    print(f"{b*bucket_ms:8.0f} ms  busy={busy[b]/1000.0:7.2f} ms  idle={idle[b]/1000.0:7.2f} ms")
