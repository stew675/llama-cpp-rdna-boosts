#!/usr/bin/env python3
"""Correlate the decode window's GPU idle holes with the HIP API calls around them.

A hole between two kernels is either (a) the stream waiting on a dependency (a serve wait / copy-engine
event) or (b) the CPU not having submitted yet.  The API trace separates them: an async dependency leaves
the host inside some *other* call (or idle), while submission starvation puts the host inside
hipLaunchKernel of the very kernel that follows the hole.

Usage: gapcorr.py KERNEL_TRACE.csv HIP_API_TRACE.csv [min_gap_us]
"""
import csv, sys
from collections import Counter

kf, af = sys.argv[1], sys.argv[2]
min_gap = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0

ev, t0 = [], None
with open(kf, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        if r.get("Kind") != "KERNEL_DISPATCH":
            continue
        st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        if t0 is None and r.get("Kernel_Name", "").startswith("void flash_attn_ext_f16<256, 256, 4, 8") \
                and r.get("Grid_Size_X") == "128":
            t0 = st
        ev.append((st, en, r.get("Kernel_Name", "").split("(")[0][:38]))
ev = sorted(e for e in ev if e[0] >= t0)

holes = []
prev_end = ev[0][1]
for st, en, nm in ev[1:]:
    if st - prev_end >= min_gap * 1000:
        holes.append((prev_end, st, nm))
    prev_end = max(prev_end, en)

api = []
with open(af, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        try:
            st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        except (KeyError, ValueError):
            continue
        api.append((st, en, r.get("Function", "?")))
api.sort()

# walk the two sorted lists together: for each hole, which API call was in flight at its start?
i, before, in_flight = 0, Counter(), Counter()
for hs, he, nxt in holes:
    while i < len(api) and api[i][1] < hs:
        before[api[i][2]] += 1
        i += 1
    # find any API call spanning the hole start (cheap: look back a little)
    j = max(0, i - 8)
    found = "host-idle (submission starvation)"
    while j < len(api) and api[j][0] <= hs:
        if api[j][1] >= hs:
            found = api[j][2]
            break
        j += 1
    in_flight[found] += 1

print(f"# {kf}: {len(holes)} holes >= {min_gap:.0f} us, total {sum(h[1]-h[0] for h in holes)/1e6:.1f} ms")
print("in flight at hole start (the call the host was inside when the GPU starved):")
for k, v in in_flight.most_common(10):
    print(f"{v:6d}x {k}")
print("\nthe API call that ended just before the hole (last completed):")
for k, v in before.most_common(10):
    print(f"{v:6d}x {k}")
