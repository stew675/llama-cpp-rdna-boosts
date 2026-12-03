#!/usr/bin/env python3
"""closure_classify.py -- turn layer_closure.py's raw pairs into the map's three verdict buckets.

SEAM    a call from a lower layer's file into a higher layer's entry point, which is the documented seam
        (SEAMS.md §4): the call line ARRIVES with the higher layer's block, so a build without that block has
        no such line.  This is the property that makes a block independently applicable.
INVERT  lower-layer CODE (not a seam line) depends on a higher layer: a hook table called downward, a knob
        owned by a feature read by the plumbing, a model file reaching into a runtime feature.  Each of these
        is an item the re-cut must invert (register a callback / pass the decision in), never a rename.
HOSTED  the symbol is a family's code that physically lives in another layer's TU (mmvq.cu hosting the GDN
        epi/prescan arms).  Not a dependency defect, but a move owed: the family's block must carry it.
LATEBOUND  the "reference" is the symbol's NAME as a string in a proc-address lookup
        (`ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_region_buft")`), which is upstream's own
        plugin idiom: there is no compile-time or link-time dependency, and the named implementation can be
        absent (the caller handles nullptr).  Not an inversion -- but a *policy* smell when a generic file
        names a backend-specific plugin, so the map records it for a later tidy-up, not for the re-cut.

A pair is checked against the source: if the symbol appears in the file inside double quotes it is LATEBOUND,
otherwise the call is direct and the pair is judged by the rules below.
"""
import collections, os, sys

HERE = __file__.rsplit("/", 1)[0]
BUCKET = {}


TREE = os.path.expanduser("~/llama-r382-ref")


def is_latebound(path, sym):
    try:
        txt = open(os.path.join(TREE, path), encoding="utf-8", errors="replace").read()
    except OSError:
        return False
    return f'"{sym}"' in txt


def bucket(pair, path, sym):
    if is_latebound(path, sym):
        return "LATEBOUND"
    if pair in ("F1->F2", "F1->F4"):
        return "SEAM"
    if pair == "F1->F3":
        if path.endswith(("ggml-cuda-moe-cache-hooks.cu", "ggml-cuda-slab.cu")):
            return "INVERT"          # F1 hook/slab calling the F3 expert cache
        return "SEAM"                # the op dispatcher's call into a family entry
    if pair in ("F2->F3", "F2->F4"):
        return "HOSTED"              # mmvq.cu hosting the GDN epi/prescan arms
    if pair in ("F0->F6", "F1->F6", "F5->F6"):
        return "INVERT"              # a runtime feature reached from below
    return "REVIEW"


def main():
    rows, cur = [], None
    for line in open(HERE + "/layer-closure.txt"):
        if line.startswith("=== "):
            cur = line.split()[1] + "->" + line.split()[3].rstrip(":")
        elif line.startswith("    ") and "<-" in line:
            p = line.split()
            rows.append((cur, p[0], p[1]))
    b = collections.Counter()
    detail = collections.defaultdict(list)
    for pair, path, sym in rows:
        k = bucket(pair, path, sym)
        b[k] += 1
        detail[k].append((pair, path, sym))
    print("layer closure verdicts (measured on the r382 tree):")
    for k in ("SEAM", "INVERT", "HOSTED", "LATEBOUND", "REVIEW"):
        print(f"  {k:9s} {b[k]:4d}")
    print(f"  TOTAL   {sum(b.values()):4d}")
    out = open(HERE + "/layer-closure-verdicts.txt", "w")
    for k in ("INVERT", "HOSTED", "LATEBOUND", "REVIEW", "SEAM"):
        out.write(f"=== {k}: {b[k]}\n")
        for pair, path, sym in sorted(detail[k]):
            out.write(f"  {pair:9s} {path:50s} {sym}\n")
        out.write("\n")
    out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
