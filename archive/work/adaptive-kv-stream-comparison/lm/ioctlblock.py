#!/usr/bin/env python3
"""How long does the process BLOCK in each driver ioctl?  strace logs a line when a syscall RETURNS, so the gap
from one line to the next on the SAME thread is the first one's duration.  Aggregated over the last N seconds
of a run (the decode phase), this is the driver-side wait latency -- the thing rocm-systems #12528's
`evicted_ms` would name if this kernel exposed it.

Usage: ioctlblock.py STRACE.txt [tail_seconds]
"""
import re, sys
from collections import defaultdict
from datetime import datetime

f = sys.argv[1]
tail_s = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
pat = re.compile(r'^(\d+)\s+(\d\d:\d\d:\d\d\.\d+)\s+(\w+)\((.*)$')
rows = []
with open(f, errors='replace') as fh:
    for line in fh:
        m = pat.match(line)
        if not m:
            continue
        tid, ts, name, rest = m.group(1), m.group(2), m.group(3), m.group(4)
        rows.append((tid, datetime.strptime(ts, '%H:%M:%S.%f'), name, rest))
if not rows:
    sys.exit('no syscalls parsed')
rows.sort(key=lambda r: r[1])
t_end = rows[-1][1]
per_thread = defaultdict(list)
for tid, ts, name, rest in rows:
    per_thread[tid].append((ts, name, rest))

agg = defaultdict(lambda: [0, 0.0, 0.0])
for tid, evs in per_thread.items():
    for i in range(len(evs) - 1):
        ts, name, rest = evs[i]
        if (t_end - ts).total_seconds() > tail_s:
            continue
        d = (evs[i + 1][0] - ts).total_seconds() * 1e6
        a = agg[name]
        a[0] += 1
        a[1] += d
        a[2] = max(a[2], d)
tot = sum(v[1] for v in agg.values())
print(f"# {f}: last {tail_s:.0f} s, {sum(v[0] for v in agg.values())} syscalls, {tot/1000.0:.1f} ms accounted")
for name, (n, us, mx) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"{us/1000.0:9.2f} ms  n={n:<6d} avg={us/n:9.1f} us  max={mx/1000.0:9.2f} ms  {name}")
