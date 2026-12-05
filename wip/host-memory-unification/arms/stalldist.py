#!/usr/bin/env python3
"""Is a kernel family's decode-window cost a fixed quantum per dispatch, and is it INSIDE the dispatch
(a stall the profiler attributes to the kernel) or BETWEEN dispatches (the GPU idle)?  Those are different
mechanisms -- an in-kernel floor is a wait the kernel's waves perform, a between-kernel hole is a stream that
is not being fed -- and the aggregate in `compare-decode.py` cannot tell them apart.

For the decode window (the archived rule: the first decode-shaped FA dispatch onward) print, per kernel
family (name prefix + grid):
    n        dispatches in the window
    dur      min / p10 / p50 / p90 / max of the dispatch duration, us
    pre      the same quantiles of the hole BEFORE the dispatch (same stream), us
    cov      fraction of the dispatches with a memory copy in flight for >= 50 % of the dispatch

Usage: stalldist.py KERNEL_TRACE.csv [COPY_TRACE.csv] [name_prefix ...]
"""
import csv
import sys
from collections import defaultdict

kf = sys.argv[1]
cf = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".csv") else None
prefs = [a for a in sys.argv[2:] if not a.endswith(".csv")]

DECODE_FA = "void flash_attn_ext_f16<256, 256, 4, 8"


def quant(v, q):
    if not v:
        return float("nan")
    v = sorted(v)
    i = min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))
    return v[i]


rows, t0 = [], None
with open(kf, newline="", errors="replace") as fh:
    for r in csv.DictReader(fh):
        if r.get("Kind") != "KERNEL_DISPATCH":
            continue
        try:
            st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        except (KeyError, ValueError):
            continue
        nm = r.get("Kernel_Name", "")
        if t0 is None and nm.startswith(DECODE_FA) and r.get("Grid_Size_X") == "128":
            t0 = st
        rows.append((st, en, nm, r.get("Grid_Size_X")))
if t0 is None:
    sys.exit(f"{kf}: no decode FA dispatch found")
rows = [r for r in rows if r[0] >= t0]
rows.sort()
win_us = (max(r[1] for r in rows) - t0) / 1000.0

copies = []
if cf:
    with open(cf, newline="", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if r.get("Kind") != "MEMORY_COPY":
                continue
            try:
                st, en = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            except (KeyError, ValueError):
                continue
            if en >= t0:
                copies.append((max(st, t0), en))
copies.sort()


def copy_cover(st, en):
    """union of copy intervals overlapping [st,en], in us"""
    cov, cur0, cur1 = 0, None, None
    for a, b in copies:
        if b <= st:
            continue
        if a >= en:
            break
        a, b = max(a, st), min(b, en)
        if cur1 is None or a > cur1:
            if cur1 is not None:
                cov += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    if cur1 is not None:
        cov += cur1 - cur0
    return cov / 1000.0


dur = defaultdict(list)
pre = defaultdict(list)
cov = defaultdict(int)
prev_end = defaultdict(lambda: None)
for st, en, nm, gx in rows:
    key = nm.split("(")[0][:44] + f" gx={gx}"
    sid = nm  # gaps are per stream in the trace, but the compute stream carries the class of interest
    d = (en - st) / 1000.0
    if not prefs or any(p in nm for p in prefs):
        dur[key].append(d)
        if prev_end["k"] is not None and st > prev_end["k"]:
            pre[key].append((st - prev_end["k"]) / 1000.0)
        if cf and copy_cover(st, en) >= 0.5 * d:
            cov[key] += 1
    prev_end["k"] = max(prev_end["k"] or 0, en)

print(f"# {kf}: decode window {win_us:.1f} ms, {len(rows)} dispatches, "
      f"copy intervals {len(copies)}")
print(f"{'kernel':50s} {'n':>6s} | {'dur min':>7s} {'p10':>6s} {'p50':>6s} {'p90':>7s} {'max':>8s} "
      f"| {'pre p50':>7s} {'pre p90':>7s} | {'cov%':>5s}")
for k in sorted(dur, key=lambda k: -sum(dur[k])):
    d, p = dur[k], pre[k]
    c = 100.0 * cov[k] / max(1, len(d))
    print(f"{k[:50]:50s} {len(d):6d} | {min(d):7.1f} {quant(d,.1):6.1f} {quant(d,.5):6.1f} "
          f"{quant(d,.9):7.1f} {max(d):8.1f} | {quant(p,.5):7.1f} {quant(p,.9):7.1f} | {c:5.0f}")
