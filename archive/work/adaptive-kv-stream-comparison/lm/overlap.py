#!/usr/bin/env python3
"""Do the copy engine's fills OVERLAP with the compute kernels?  The rate arms cannot answer this (both arms
report the same fill rate and the same copy volume); the timelines can.

Prints, for the decode window: copy busy time, kernel busy time, and the length of their intersection --
i.e. how much of the fill time was actually hidden behind compute.

Usage: overlap.py KERNEL_TRACE.csv COPY_TRACE.csv
"""
import csv, sys


def intervals(path, kind, t0):
    out = []
    with open(path, newline="", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if r.get("Kind") != kind:
                continue
            try:
                st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            except (KeyError, ValueError):
                continue
            if en <= t0:
                continue
            out.append((max(st, t0), en))
    out.sort()
    return out


def union_len(iv):
    tot, cur_s, cur_e = 0, None, None
    for s, e in iv:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            tot += cur_e - cur_s
            cur_s, cur_e = s, e
    if cur_s is not None:
        tot += cur_e - cur_s
    return tot


def intersect(a, b):
    i = j = 0
    tot = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


kf, cf = sys.argv[1], sys.argv[2]
t0 = None
with open(kf, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        if r.get("Kind") == "KERNEL_DISPATCH" and \
                r.get("Kernel_Name", "").startswith("void flash_attn_ext_f16<256, 256, 4, 8") and \
                r.get("Grid_Size_X") == "128":
            t0 = int(r["Start_Timestamp"])
            break
ker = intervals(kf, "KERNEL_DISPATCH", t0)
cp = intervals(cf, "MEMORY_COPY", t0)
kbusy = union_len(ker) / 1e6
cbusy = union_len(cp) / 1e6
both = intersect(ker, cp) / 1e6
span = (max(max(e for _, e in ker), max(e for _, e in cp)) - t0) / 1e6
print(f"# {kf}: window {span:.2f} ms")
print(f"  copy busy   {cbusy:8.2f} ms (union)")
print(f"  kernel busy {kbusy:8.2f} ms (union)")
print(f"  OVERLAP     {both:8.2f} ms  -> {100.0*both/cbusy if cbusy else 0:5.1f} % of the copy time is hidden")
