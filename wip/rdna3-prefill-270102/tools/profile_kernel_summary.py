#!/usr/bin/env python3
"""Summarise rocprofv3 --kernel-trace CSV files.

Usage:
    profile_kernel_summary.py TRACE.csv [COMPARE.csv] [--full] [--top N]

Aggregates kernel dispatch duration by kernel base name (template arguments and
parameter lists collapse, so instantiations from different arches merge) and prints a TSV table.  With
two files, prints local_ms, compare_ms, ratio (local / compare), launch counts
and base names in the first file's duration order.  Durations are End minus
Start in milliseconds (rocprofv3 timestamps are ns).

This is an investigation helper for wip/rdna3-prefill-270102/; it has no
effect on the delivery.
"""
import argparse
import csv
import sys
from collections import Counter


def load(path, full=False):
    by = Counter()
    cnt = Counter()
    total = 0.0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Kernel_Name", "")
            if not name:
                continue
            if not full:
                # Collapse template arguments and parameter lists; some kernels are
                # recorded with "void name<...>(...)" and others with a plain signature.
                if name.startswith("void "):
                    name = name[5:]
                for sep in ("<", "("):
                    if sep in name:
                        name = name.split(sep, 1)[0]
            try:
                start = int(row["Start_Timestamp"])
                end = int(row["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            dur_ms = (end - start) / 1e6
            by[name] += dur_ms
            cnt[name] += 1
            total += dur_ms
    return by, cnt, total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", help="rocprofv3 kernel trace CSV")
    ap.add_argument("compare", nargs="?", help="optional second trace CSV")
    ap.add_argument("--full", action="store_true", help="do not collapse template arguments")
    ap.add_argument("--top", type=int, default=0, help="limit rows to the top N by summed time")
    args = ap.parse_args(argv)

    a, ac, at = load(args.trace, args.full)
    if args.compare:
        b, bc, bt = load(args.compare, args.full)
        keys = sorted(set(a) | set(b), key=lambda k: -(a[k] + b[k]))
        print(f"# trace1: {args.trace}")
        print(f"# trace2: {args.compare}")
        print(f"# totals_ms: {at:.1f}\t{bt:.1f}\tratio={(at / bt) if bt else 0:.2f}")
        print("t1_ms\tt2_ms\tratio_t1_t2\tn_t1\tn_t2\tkernel")
        rows = keys if args.top <= 0 else keys[: args.top]
        for k in rows:
            ratio = (a[k] / b[k]) if b[k] else 0.0
            print(f"{a[k]:.1f}\t{b[k]:.1f}\t{ratio:.2f}\t{ac[k]}\t{bc[k]}\t{k}")
    else:
        keys = sorted(set(a), key=lambda k: -a[k])
        print(f"# trace: {args.trace}")
        print(f"# total_ms: {at:.1f}")
        print("ms\tpercent\tn\tkernel")
        rows = keys if args.top <= 0 else keys[: args.top]
        for k in rows:
            pct = (100.0 * a[k] / at) if at else 0.0
            print(f"{a[k]:.1f}\t{pct:.1f}\t{ac[k]}\t{k}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
