#!/usr/bin/env python3
"""render_map.py -- render the measured layer map tables (LAYER-MAP-TABLES.md).

Generated from inventory.tsv + symbols.tsv, so the map cannot drift from the measurement: re-run measure.py
then this, and diff the tables.  A reviewable map is the deliverable; this is its mechanical half.
"""
import collections, os

HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7"]
NAMES = {
    "F0": "ggml core plumbing", "F1": "CUDA backend scaffolding", "F2": "quantize / dispatch API",
    "F3": "kernel families", "F4": "the fusion extension", "F5": "model / loader / graph / context",
    "F6": "runtime features", "F7": "docs + catalogues + generated docs",
}


def main():
    inv = [l.rstrip("\n").split("\t") for l in open(HERE + "/inventory.tsv")][1:]
    sym = [l.rstrip("\n").split("\t") for l in open(HERE + "/symbols.tsv")][1:]
    nsym = collections.Counter(r[4] for r in sym)
    out = []
    out.append("# LAYER-MAP-TABLES — the measured file/symbol assignment (GENERATED, do not edit)\n")
    out.append("Regenerate: `python3 measure.py && python3 render_map.py`.  Owner layer per file, and the\n"
               "delivery symbols each layer owns (a symbol's layer is its defining file's layer, overridden by\n"
               "`LAYER-RULES.tsv` where the code belongs to another layer, and by the \"lowest layer that reads it\"\n"
               "rule for env vars / CLI options — `LAYER-MAP.md` §2).\n")
    for L in LAYERS:
        files = [f for f in inv if f[3] == L]
        created = [f for f in files if f[1] in ("A", "R")]
        edited = [f for f in files if f[1] == "M"]
        deleted = [f for f in files if f[1] == "D"]
        out.append(f"\n## {L} — {NAMES[L]}  ({len(files)} files: {len(created)} owned TUs, "
                   f"{len(edited)} upstream files with seams, {len(deleted)} deleted; {nsym[L]} symbols)\n")
        if created:
            out.append(f"**Owned TUs ({len(created)}).**\n\n")
            out.append("```\n")
            for f in sorted(created, key=lambda r: r[0]):
                note = f"   # {f[5]}" if f[5] else ""
                out.append(f"{f[0]}{note}\n")
            out.append("```\n")
        if edited:
            # group by directory to keep the map readable
            g = collections.Counter(os.path.dirname(f[0]) or "." for f in edited)
            out.append(f"**Upstream files with seams ({len(edited)}, by directory).**\n\n")
            out.append("| dir | files | seam layers |\n|---|---:|---|\n")
            for d, n in sorted(g.items(), key=lambda kv: (-kv[1], kv[0])):
                seams = sorted({s for f in edited if (os.path.dirname(f[0]) or ".") == d for s in f[4].split(",") if s})
                out.append(f"| `{d}/` | {n} | {' '.join(seams)} |\n")
            contended = [f for f in edited if len(f[2].split(",")) > 1]
            if contended:
                out.append("\n*Contended (more than one block touches it), file by file:*\n\n")
                out.append("| file | blocks | seam layers |\n|---|---|---|\n")
                for f in sorted(contended, key=lambda r: -len(r[2].split(","))):
                    out.append(f"| `{f[0]}` | {f[2]} | {f[4]} |\n")
        if deleted:
            out.append(f"\n**Deleted ({len(deleted)})** — the delivery removes these; the symbol-set check must\n"
                       f"treat them as intentional, not as a drop:\n\n```\n")
            for f in sorted(deleted):
                out.append(f"{f[0]}\n")
            out.append("```\n")
    open(HERE + "/LAYER-MAP-TABLES.md", "w").write("".join(out))
    print("wrote LAYER-MAP-TABLES.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
