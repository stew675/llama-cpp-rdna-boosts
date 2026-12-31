#!/usr/bin/env python3
"""Symbolize a hipalloc-trace TSV into named call sites.

    ./hipalloc-trace.so writes  module+0xOFF  frames (offsets from the module's load base).
    addr2line -f -C -e <module> 0xOFF  turns that into  function / file:line  -- the delivery's
    build keeps .symtab (Release, not stripped), so a static function inside libggml-hip.so
    resolves even though dladdr() in-process could not name it.

Usage:
    symbolize.py TRACE.tsv [--top N] [--bin-dir DIR] [--min-mib MIB]

Default bin dir: ~/llama.cpp/build-rocm/bin (override with --bin-dir or $LLAMA_BIN).
Reports:
  * the free-VRAM timeline's dip (min, when),
  * the largest events in time order (>= --min-mib),
  * call sites aggregated by the FIRST OUTSIDE-the-libraries frame (the llama.cpp/ggml frame that
    initiated the call), per module+offset -> function,
  * a per-op breakdown.
"""
import argparse
import collections
import os
import subprocess
import sys

LIB_PREFIXES = (
    "libamdhip64", "librocblas", "libhipblaslt", "librocfft", "libMIOpen", "libhipblas",
    "libamd_comgr", "libhsa-runtime64", "librocsolver", "libLLVM", "librocsparse",
    "hipalloc-trace",
)


def is_lib(module: str) -> bool:
    return any(module.startswith(p) for p in LIB_PREFIXES)


_cache = {}


def symbolize(bin_dir: str, module: str, off: str) -> str:
    key = (module, off)
    if key in _cache:
        return _cache[key]
    path = os.path.join(bin_dir, module)
    out = "?"
    if os.path.exists(path):
        try:
            r = subprocess.run(
                ["addr2line", "-f", "-C", "-e", path, off],
                capture_output=True, text=True, timeout=20,
            )
            lines = [x for x in r.stdout.strip().splitlines() if x]
            if len(lines) >= 2:
                fn, loc = lines[0], lines[1]
                if fn not in ("??", ""):
                    out = fn
                    if loc not in ("??:0", "??:?", ""):
                        out += f"  [{loc}]"
        except Exception:
            pass
    elif module != "-":
        out = f"(module not in {bin_dir})"
    _cache[key] = out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--bin-dir", default=os.environ.get("LLAMA_BIN", os.path.expanduser("~/llama.cpp/build-rocm/bin")))
    ap.add_argument("--min-mib", type=float, default=1.0, help="only report events at or above this")
    ap.add_argument("--all", action="store_true", help="also list every event in time order")
    ap.add_argument("--stacks", action="store_true", help="print the whole caller stack of each top event")
    args = ap.parse_args()

    # The trace is append-only and inherited across fork/exec by any wrapper that ends up with LD_PRELOAD in
    # its environment (`timeout`, `env`, a launcher script): such a wrapper prints its own header and an empty
    # #END, and the run asked for is the LAST process in the file.  So the pid is not taken from the first
    # header -- it is the pid that actually logged allocations.
    main_pid = None
    events = []            # (mono_ms, epoch_ms, op, size_b, ptr, ok, dev, free_mib, tot_mib, tid, frames)
    free_samples = []      # (mono_ms, dev, free_mib)
    header, footer = [], []
    with open(args.trace, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                (header if not events and not free_samples else footer).append(line.rstrip())
                continue
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "A" and len(parts) >= 12:
                events.append((int(parts[1]), int(parts[2]), parts[3], int(parts[4]), parts[5],
                               int(parts[6]), int(parts[7]), float(parts[8]), float(parts[9]),
                               parts[10], parts[11]))
            elif parts[0] == "F" and len(parts) >= 6:
                free_samples.append((int(parts[1]), int(parts[3]), float(parts[4])))

    # pick the pid that logged the allocations (a wrapper's header/#END carries none)
    pid_counts = collections.Counter(e[9].split(".")[0] for e in events)
    main_pid = pid_counts.most_common(1)[0][0] if pid_counts else None
    if main_pid is not None and len(pid_counts) > 1:
        others = sum(n for p, n in pid_counts.items() if p != main_pid)
        print(f"note: {len(pid_counts) - 1} other pid(s) logged {others} allocation(s) "
              f"(a wrapper process; dropped)")
        events = [e for e in events if e[9].split(".")[0] == main_pid]

    print("\n".join(header))
    print(f"events: {len(events)}   free samples: {len(free_samples)}")

    if free_samples:
        print("\nfree-VRAM timeline, per device:")
        devs = sorted({d for _, d, _ in free_samples})
        for d in devs:
            ss = [(m, f) for m, dd, f in free_samples if dd == d]
            mono, free = min(ss, key=lambda x: x[1])
            print(f"  dev {d}: {ss[0][1]:.0f} MiB at t={ss[0][0]} ms  ->  MIN {free:.0f} MiB at t={mono} ms"
                  f"  (used peak {ss[0][1] - free:.0f} MiB)")

    big = [e for e in events if e[3] >= args.min_mib * 1048576]
    print(f"\n=== {len(big)} events >= {args.min_mib:.1f} MiB, largest first (top {args.top}) ===")
    for e in sorted(big, key=lambda x: -x[3])[: args.top]:
        mono, _, op, size, ptr, ok, dev, free_mib, tot_mib, tid, frames = e
        callsite = next((fr for fr in frames.split("|") if not is_lib(fr.split("+")[0])), frames.split("|")[0])
        mod, off = (callsite.rsplit("+", 1) + ["0x0"])[:2] if "+" in callsite else (callsite, "0x0")
        name = symbolize(args.bin_dir, mod, off)
        print(f"  t={mono:>8} ms  dev{dev}  {size / 1048576:8.2f} MiB  {op:<22} free_after={free_mib:8.1f} MiB"
              f"  ok={ok}  <- {name}")
        if args.stacks:
            for i, fr in enumerate(frames.split("|")):
                m, o = fr.rsplit("+", 1)
                tag = "  <- " if i == 0 else "     "
                print(f"        {tag}{symbolize(args.bin_dir, m, o)}")
        if args.all:
            print(f"        raw: {callsite}")

    # aggregate by initiating (non-library) call site
    agg = collections.defaultdict(lambda: {"n": 0, "sum": 0, "max": 0, "first": None, "last": None})
    for e in big:
        mono, _, op, size, _p, _ok, dev, _f, _t, _tid, frames = e
        frames_l = frames.split("|")
        site = next((fr for fr in frames_l if not is_lib(fr.split("+")[0])), frames_l[0])
        key = (site, op, dev)
        a = agg[key]
        a["n"] += 1
        a["sum"] += size
        a["max"] = max(a["max"], size)
        a["first"] = mono if a["first"] is None else a["first"]
        a["last"] = mono

    print(f"\n=== call sites (initiating frame), by total bytes (top {args.top}) ===")
    for (site, op, dev), a in sorted(agg.items(), key=lambda kv: -kv[1]["sum"])[: args.top]:
        mod, off = site.rsplit("+", 1)
        name = symbolize(args.bin_dir, mod, off)
        print(f"  {a['sum'] / 1048576:9.1f} MiB total  x{a['n']:<4} max {a['max'] / 1048576:7.2f} MiB"
              f"  t={a['first']}..{a['last']} ms  dev{dev}  {op}")
        print(f"      {name}")

    print("\n=== per-op totals ===")
    per = collections.defaultdict(lambda: [0, 0, 0])
    for e in big:
        p = per[e[2]]
        _ = e
        p[0] += 1
        p[1] += e[3]
        p[2] = max(p[2], e[3])
    for op, (n, total, mx) in sorted(per.items(), key=lambda kv: -kv[1][1]):
        print(f"  {op:<24} x{n:<5} {total / 1048576:9.1f} MiB   max {mx / 1048576:8.2f} MiB")

    if args.all:
        print("\n=== every logged event, in time order ===")
        for e in events:
            mono, _, op, size, ptr, ok, dev, free_mib, _t, _tid, frames = e
            callsite = next((fr for fr in frames.split("|") if not is_lib(fr.split("+")[0])), frames.split("|")[0])
            mod, off = callsite.rsplit("+", 1)
            print(f"  t={mono:>8} ms  dev{dev}  {size / 1048576:8.2f} MiB  {op:<22} free_after={free_mib:8.1f}"
                  f"  <- {symbolize(args.bin_dir, mod, off)}")

    print("\n".join(footer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
