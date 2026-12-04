#!/usr/bin/env python3
"""Print an interleaved kernel + memory-copy timeline slice of the decode window, so a gap can be attributed
to the copy engine, to a stream wait, or to nothing at all.

Usage: timeline.py KERNEL_TRACE.csv COPY_TRACE.csv [start_ms_in_window] [span_ms]
"""
import csv, sys

kf, cf = sys.argv[1], sys.argv[2]
start_ms = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
span_ms = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0

ev = []
t0 = None
with open(kf, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        if r.get("Kind") != "KERNEL_DISPATCH":
            continue
        st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        if t0 is None and r.get("Kernel_Name", "").startswith("void flash_attn_ext_f16<256, 256, 4, 8") \
                and r.get("Grid_Size_X") == "128":
            t0 = st
        ev.append((st, en, "K", r.get("Stream_Id"), r.get("Kernel_Name", "").split("(")[0][:40]))
with open(cf, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        if r.get("Kind") != "MEMORY_COPY":
            continue
        st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        ev.append((st, en, "C", r.get("Stream_Id"),
                   r.get("Direction", "").replace("MEMORY_COPY_", "") + f" {int((en-st)/1000)}us"))
if t0 is None:
    sys.exit("no decode FA dispatch")
ev = [e for e in ev if e[0] >= t0]
ev.sort()
lo = t0 + start_ms * 1e6
hi = lo + span_ms * 1e6
prev_end = None
idle = 0.0
for st, en, kind, sid, what in ev:
    if st < lo or st > hi:
        continue
    gap = "" if prev_end is None else f"gap={(st-prev_end)/1000.0:7.1f}us"
    if prev_end is not None and st - prev_end > 0:
        idle += (st - prev_end) / 1000.0
    print(f"{(st-t0)/1e6:9.3f} ms {kind} stream={sid:<2} {gap:<16} {(en-st)/1000.0:8.1f} us  {what}")
    prev_end = max(prev_end or 0, en)
print(f"# idle (union) in slice: {idle/1000.0:.2f} ms of {span_ms:.1f} ms")
