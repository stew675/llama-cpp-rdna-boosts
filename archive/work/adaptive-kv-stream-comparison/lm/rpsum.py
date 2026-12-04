#!/usr/bin/env python3
"""Summarise a rocprofv3 kernel/copy trace of the `--load-mode` A/B into 0.5 s buckets.

The question this answers is the one the census cannot: the staged arm does identical work in both
load modes (identical fills, identical launches, identical fill rate), so where does the 24.5 vs 16.5
t/s go?  A bucket table shows kernel BUSY time and H2D copy time per half-second, so a difference is
either "the same kernels take longer" or "the timeline has gaps the kernels do not fill".

Usage: rpsum.py <kernel_trace.csv> [<memory_copy_trace.csv>]
"""
import csv
import sys
from collections import defaultdict

BUCKET_NS = 500_000_000


def main() -> None:
    kf = sys.argv[1]
    cf = sys.argv[2] if len(sys.argv) > 2 else None

    ker = defaultdict(float)      # bucket -> kernel sum us
    ker_n = defaultdict(int)      # bucket -> kernel count
    by_name = defaultdict(lambda: [0, 0.0])
    t_min = None
    with open(kf, newline="", errors="replace") as f:
        for row in csv.DictReader(f):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            try:
                st = int(row["Start_Timestamp"])
                en = int(row["End_Timestamp"])
            except (KeyError, ValueError):
                continue
            if t_min is None or st < t_min:
                t_min = st
            b = (st - 0) // BUCKET_NS
            ker[b] += (en - st) / 1000.0
            ker_n[b] += 1
            nm = row.get("Kernel_Name", "?")
            # collapse the template args so the family is comparable
            nm = nm.split("(")[0][:60]
            by_name[nm][0] += 1
            by_name[nm][1] += (en - st) / 1000.0

    cp = defaultdict(lambda: defaultdict(float))
    cp_n = defaultdict(lambda: defaultdict(int))
    if cf:
        with open(cf, newline="", errors="replace") as f:
            for row in csv.DictReader(f):
                if row.get("Kind") != "MEMORY_COPY":
                    continue
                try:
                    st = int(row["Start_Timestamp"])
                    en = int(row["End_Timestamp"])
                except (KeyError, ValueError):
                    continue
                d = row.get("Direction", "?")
                b = st // BUCKET_NS
                cp[d][b] += (en - st) / 1000.0
                cp_n[d][b] += 1

    buckets = sorted(set(ker) | set().union(*[set(v) for v in cp.values()]) if cp else set(ker))
    print(f"{'t_s':>8} {'kern_n':>7} {'kern_ms':>10} {'h2d_n':>7} {'h2d_ms':>9} {'d2h_ms':>8}")
    base = buckets[0] if buckets else 0
    for b in buckets:
        print(f"{(b - base) * 0.5:8.1f} {ker_n.get(b, 0):7d} {ker[b] / 1000.0:10.1f} "
              f"{cp_n['MEMORY_COPY_HOST_TO_DEVICE'].get(b, 0):7d} "
              f"{cp['MEMORY_COPY_HOST_TO_DEVICE'].get(b, 0.0) / 1000.0:9.1f} "
              f"{cp['MEMORY_COPY_DEVICE_TO_HOST'].get(b, 0.0) / 1000.0:8.1f}")

    print("\ntop kernel families (whole run)")
    for nm, (n, us) in sorted(by_name.items(), key=lambda kv: -kv[1][1])[:18]:
        print(f"{us / 1e6:9.3f} s  n={n:<8d} {nm}")


if __name__ == "__main__":
    main()
