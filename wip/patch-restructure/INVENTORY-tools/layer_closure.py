#!/usr/bin/env python3
"""layer_closure.py -- "no layer references a later layer" measured on the r382 tree (T2's proof instrument).

The foundations rule (FOUNDATIONS.md) is: F(k) may reference only F(0..k-1).  `check-block-closure.py` checks
it at BLOCK granularity (and reports 32 violations on r382, corrected 2026-11-29); this script checks it at LAYER
granularity on the
applied tree, which is what the layer map has to satisfy and what the re-cut has to preserve.

Method
  1. symbols.tsv (from measure.py) gives every delivery symbol: its file, its defining block, its LAYER.
  2. inventory.tsv gives every touched file's OWNER layer.
  3. For each touched file, scan its text for tokens that are delivery symbols of a HIGHER layer than the
     file's own layer -> an upward reference.  Comments are stripped first (a name in a comment is not a use);
     string literals are KEPT (an env-var name lives in one, and F3 reading an F6 option is a real violation).
  4. Report per (file, layer, symbol, symbol_layer), and summarise the pairs of layers involved.

Caveats (deliberate, documented):
  * a symbol defined in the SAME file is never reported (same-layer by construction);
  * a symbol whose name is also an upstream identifier is filtered by measure.py's own context-line rule;
  * the tool reports, it does not judge: a pair like F1->F4 may be a seam that is fine to *call down* the
    other way once the code moves, so the map's §3.4 decides each cluster; the count is the workload.

Exit: 0 = no upward reference, 1 = upward references present (95 on r382; the re-cut must reach 0 with the
       seams allow-listed), 2 = usage error.

Usage:  ./layer_closure.py [--tree ~/llama-r382-ref] [--here .] [--max N]
"""
import argparse, collections, os, re, sys

ORDER = {"F0": 0, "F1": 1, "F2": 2, "F3": 3, "F4": 4, "F5": 5, "F6": 6, "F7": 7}
COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)
TOKEN = re.compile(r'[A-Za-z_]\w{3,}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=os.path.expanduser("~/llama-r382-ref"))
    ap.add_argument("--here", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--max", type=int, default=200, help="print at most N rows per layer pair")
    a = ap.parse_args()

    sym = {}
    for line in open(os.path.join(a.here, "symbols.tsv")):
        f = line.rstrip("\n").split("\t")
        if f[0] == "symbol":
            continue
        name, cls, path, block, layer, via = f
        if layer in ORDER:
            sym[name] = (layer, path)
    own = {}
    for line in open(os.path.join(a.here, "inventory.tsv")):
        f = line.rstrip("\n").split("\t")
        if f[0] == "path":
            continue
        own[f[0]] = f[3]

    # index: token -> list of (symbol, layer, defining file)
    by_name = collections.defaultdict(list)
    for name, (layer, path) in sym.items():
        by_name[name].append((layer, path))

    hits = collections.Counter()          # (file_layer, sym_layer) -> count
    rows = collections.defaultdict(set)   # (file_layer, sym_layer) -> {(file, sym, sym_layer, defining file)}
    scanned = 0
    for path, layer in sorted(own.items()):
        if layer not in ORDER:
            continue
        full = os.path.join(a.tree, path)
        if not os.path.isfile(full):
            continue
        try:
            txt = COMMENT.sub(" ", open(full, encoding="utf-8", errors="replace").read())
        except OSError:
            continue
        scanned += 1
        toks = set(TOKEN.findall(txt))
        for t in toks:
            for (slayer, sfile) in by_name.get(t, ()):
                if ORDER[slayer] <= ORDER[layer]:
                    continue
                if os.path.normpath(sfile) == os.path.normpath(path):
                    continue
                hits[(layer, slayer)] += 1
                rows[(layer, slayer)].add((path, t, sfile))

    total = sum(len(v) for v in rows.values())
    print(f"scanned {scanned} files; {len(sym)} delivery symbols")
    print(f"upward layer references (F(k) uses F(j>k)): {total} distinct (file,symbol) pair(s)\n")
    for (fl, sl), n in sorted(hits.items(), key=lambda kv: (ORDER[kv[0][0]], ORDER[kv[0][1]])):
        r = sorted(rows[(fl, sl)])
        print(f"=== {fl} uses {sl}: {len(r)} (file,symbol) pair(s)")
        for path, t, sfile in r[:a.max]:
            print(f"    {path:52s} {t:42s} <- {sl} {sfile}")
        if len(r) > a.max:
            print(f"    ... {len(r) - a.max} more")
        print()
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
