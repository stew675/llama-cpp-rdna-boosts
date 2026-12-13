#!/usr/bin/env python3
"""split-common.py -- S2: move the delivery's NARROW `common.cuh` additions into cone-sized headers.

`common.cuh` is upstream's catch-all and **318 objects** include it, so editing any delivery addition in it
rebuilds the whole backend (an edit, not a touch -- ccache does not help).  Measured (2026-12-13, r508 tree,
`depend.make` inverted to object sets): of the delivery's additions, 14 functions have a caller cone of 1-13
objects and the rest do not move (see MOVE below and the two exclusions).  Moving the 14 takes an edit of one
of them from 318 objects to ~13 (host group) / ~11 (device group).

MOVE is an EXPLICIT map, not a fan-out heuristic, and that is deliberate: the classification is the campaign's
measured decision ("S2's census", `../MEASUREMENTS.md` §M8), and a re-cut must reproduce it exactly at every
rung.  Three of the delivery's additions are NOT moved although the census lists them, because `common.cuh`
itself calls them -- moving one would force `common.cuh` to include the new header and put all 318 objects back
in the cone:

    ggml_cuda_is_copy_stream_index   used by common.cuh:301
    ggml_cuda_slab_stats_on          used by common.cuh:2522
    ggml_cuda_xor_lane               used by ggml_cuda_shfl_xor (common.cuh:665)

and four more stay because their cone is most of the backend already (`ggml_cuda_fattn_stage_max_bytes` 180,
`ggml_cuda_grid_stall_pad` 185, `ggml_cuda_mad` 195, `ggml_cuda_shfl_xor` ~everything): moving them buys
318 -> ~180 and would add a second wide header.  Struct field additions are out of scope (parked, `DESIGN.md`).

USAGE
    split-common.py FILE.cuh --out DIR          # write common.cuh + the two new headers into DIR
    split-common.py --self-test                 # the r508 release file must reproduce prototype-common/
    split-common.py --includes REPO             # print `file -> header` for the call sites that need an include
"""
import argparse
import importlib.util
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("split_policy", os.path.join(HERE, "split-policy.py"))
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

HOST_HDR = "ggml/src/ggml-cuda/common-rdna-host.cuh"
DEV_HDR = "ggml/src/ggml-cuda/common-rdna-dev.cuh"

# name -> destination ("host" = common-rdna-host.cuh, "dev" = common-rdna-dev.cuh)
MOVE = {
    "ggml_cuda_cache_geom_debug":         "host",
    "ggml_cuda_hc_post_rms_debug":        "host",
    "ggml_cuda_hc_post_rms_on":           "host",
    "ggml_cuda_mm_scale_foldable":        "host",
    "ggml_cuda_rdna3_wave_stall_pad":     "host",
    "ggml_cuda_work_alloc_debug":         "host",
    "ggml_cuda_bf16_producer_mode":       "host",
    "ggml_cuda_mm_scaled":                "host",
    "ggml_cuda_rms_norm_vec":             "host",
    "ggml_cuda_bf16_src1_cache_on":       "host",
    "ggml_cuda_is_view_or_noop":          "host",
    "ggml_cuda_nt_load":                  "dev",
    "ggml_cuda_bf16_perm_hh":             "dev",
    "ggml_cuda_bf16_perm_ll":             "dev",
}

HOST_PREAMBLE = """// The delivery's NARROW `common.cuh` additions, split out of it for build time.
//
// WHY.  `common.cuh` is upstream's catch-all and 318 objects include it, so an edit to anything in it rebuilds
// the whole backend -- measured on the r508 tree, and ccache cannot help because the preprocessed stream
// changes.  These functions are called by 1-13 objects each, so they live here and only their call sites
// include the header: an edit to one of them now rebuilds ~13 objects instead of 318.
//
// THE RULE THIS FILE ENFORCES: **`common.cuh` must never include this header** (nor
// `common-rdna-dev.cuh`), or the 318-object cone is back.  A function that `common.cuh` itself calls therefore
// cannot move here -- see the exclusions in `wip/fa-tu-decoupling/tools/split-common.py`.
//
// This is S2 of `wip/fa-tu-decoupling/`; the census and its numbers are `MEASUREMENTS.md` M8.
#pragma once

#include "common.cuh"
"""

DEV_PREAMBLE = """// The delivery's NARROW device-side `common.cuh` additions, split out of it for build time.
//
// Same rule as `common-rdna-host.cuh` (read that header first): **`common.cuh` must never include this file**,
// and nothing here may be called from `common.cuh` itself.  These three are device helpers whose callers are
// `unary.cu` plus the two tile-kernel headers, so an edit rebuilds ~11 objects instead of 318.
#pragma once

#include "common.cuh"
"""


def unit_range(lines, i):
    """[start, end) of the definition whose declaration line is `lines[i]`, including its leading comment block
    and any `template<...>` line.

    NOT the unit segmenter from `split-policy.py`: `common.cuh` is full of `#if defined(...)` regions, and a
    segmenter that balances only braces splits them ("unterminated conditional directive" -- found by building).
    So a construct is complete only when BOTH the brace depth and the preprocessor depth are back to zero, and
    the leading material is the contiguous `//` block plus an immediately preceding `template<...>` line.
    """
    k = i
    while k - 1 >= 0 and lines[k - 1].startswith("//"):
        k -= 1
    if k - 1 >= 0:
        p = lines[k - 1].strip()
        if p.startswith("template") and not p.endswith(";"):
            k -= 1
    depth = pp = 0
    started = False
    j = i
    # A TRUNCATED construct: an intermediate rung may hold a function's SIGNATURE with its body added by a later
    # block (block 0000 adds `static inline bool ggml_cuda_work_alloc_debug() {` and block 0001 adds the body).
    # A rung need only APPLY, not build (`AGENTS.md`, r332), so the extracted text is the partial construct --
    # but a brace scan would run through it into the next declaration.  So a column-0 line that starts a new
    # top-level construct truncates the unit.  Lines inside a body are indented in this codebase, and the
    # preprocessor is exempt (it is tracked by `pp`).
    NEW_TOP = re.compile(r"^(?:static\s+)?(?:GGML_HOST_DEVICE|__host__|__device__|static\s+inline|inline|template|"
                         r"enum|struct|union|class)\b|^[A-Za-z_][\w:<>,*&\s]*?\b\w+\s*\(")
    while j < len(lines):
        c = lines[j].split("//")[0]
        st = c.strip()
        if j > i and c[:1] not in (" ", "\t") and NEW_TOP.match(c):
            break
        if re.match(r"#\s*if", st):
            pp += 1
        elif re.match(r"#\s*endif", st):
            pp -= 1
        depth += c.count("{") - c.count("}")
        if "{" in c:
            started = True
        j += 1
        if started and depth == 0 and pp == 0 and st.endswith("}"):
            break
        if not started and depth == 0 and pp == 0 and st.endswith(";"):
            break
    return k, j


def find_def(lines, name):
    pat = re.compile(r"^\s*(?:static\s+)?(?:GGML_HOST_DEVICE|__host__\s+__device__|__device__|static\s+inline|"
                     r"inline|template[^\n]*)\s*[A-Za-z_][\w:<>,\s\*&]*?\b" + re.escape(name) + r"\s*\(")
    for i, ln in enumerate(lines):
        if pat.match(ln):
            return i
    return None


def split(text, tolerant=False):
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    ranges = {}
    for name in MOVE:
        i = find_def(lines, name)
        if i is None:
            if tolerant:
                continue
            raise SystemExit("split-common: no definition of " + name)
        a, b = unit_range(lines, i)
        if re.match(r"#\s*if", lines[a].strip()):
            raise SystemExit("split-common: " + name + " begins inside a conditional -- handle it by hand")
        # A definition that is not brace-balanced yet is a PARTIAL construct: an earlier block has added its
        # signature and a later one completes it (block 0000 opens `ggml_cuda_work_alloc_debug() {`, block 0001
        # fills it).  Moving it would leave a dangling `{` in the new header -- a construct split across blocks,
        # which block-syntax counts (it added exactly one row, 76 -> 77).  Leave it where it is at this rung;
        # the rung that completes it moves the whole thing.
        body = "\n".join(lines[a:b])
        if body.count("{") != body.count("}"):
            if tolerant:
                continue
            raise SystemExit("split-common: " + name + " is not brace-balanced at this rung")
        ranges[name] = (a, b)
    # overlapping ranges are a parsing bug, not a style problem
    ordered = sorted(ranges.items(), key=lambda kv: kv[1][0])
    for (n1, (a1, b1)), (n2, (a2, b2)) in zip(ordered, ordered[1:]):
        if a2 < b1:
            raise SystemExit(f"split-common: {n1} and {n2} overlap")
    keep, host, dev = [], [], []
    cursor = 0
    for name, (a, b) in ordered:
        keep.extend(lines[cursor:a])
        (host if MOVE[name] == "host" else dev).extend(lines[a:b] + [""])
        cursor = b
    keep.extend(lines[cursor:])
    # conservation: every original line appears exactly once, in order
    rebuilt = keep + [l for l in host + dev if l]
    if sorted(l for l in lines if l.strip()) != sorted(l for l in rebuilt if l.strip()):
        raise SystemExit("split-common: line conservation FAILED")
    while keep and not keep[-1].strip():
        keep.pop()
    out_common = "\n".join(keep) + "\n"
    def emit(pre, units):
        # never end a generated file with a blank line (the r495 discipline: `git am` reports it as a
        # whitespace error) and add no separator when the body is empty -- an intermediate rung legitimately
        # holds only one of the two groups.
        body = "\n".join(units).strip("\n")
        return pre + ("\n" + body + "\n" if body else "")
    out_host = emit(HOST_PREAMBLE, host)
    out_dev = emit(DEV_PREAMBLE, dev)
    return out_common, out_host, out_dev, sorted(n for n, _ in ranges.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--includes", metavar="REPO")
    ap.add_argument("--tolerant", action="store_true",
                    help="skip a name whose definition is absent (an intermediate rung of a re-cut)")
    args = ap.parse_args()

    if args.self_test:
        proto = os.path.join(os.path.dirname(HERE), "prototype-common")
        base = open(os.path.join(os.path.expanduser("~/llama.cpp"), "ggml/src/ggml-cuda/common.cuh")).read()
        # the file here is the PRE-S2 one: `git show` of the r507 tip (r508's common.cuh is unchanged by S1)
        base = subprocess.run(["git", "-C", os.path.expanduser("~/llama.cpp"), "show",
                               "8ab18c02b:ggml/src/ggml-cuda/common.cuh"],
                              capture_output=True, text=True).stdout
        c, h, d, moved = split(base)
        want = {"common.cuh": open(os.path.join(proto, "common.cuh")).read(),
                "common-rdna-host.cuh": open(os.path.join(proto, "common-rdna-host.cuh")).read(),
                "common-rdna-dev.cuh": open(os.path.join(proto, "common-rdna-dev.cuh")).read()}
        got = {"common.cuh": c, "common-rdna-host.cuh": h, "common-rdna-dev.cuh": d}
        rc = 0
        for f in want:
            if got[f] == want[f]:
                print(f"ok   {f}: {len(got[f].splitlines())} lines, BYTE-identical")
            else:
                rc = 1
                print(f"FAIL {f}: differs")
        print(f"     {len(moved)} function(s) moved")
        return rc

    if args.includes:
        repo = os.path.expanduser(args.includes)
        cuda = os.path.join(repo, "ggml/src/ggml-cuda")
        # never scan the two GENERATED headers (they hold the definitions, so they read as callers of
        # themselves -- that produced `#include "common-rdna-host.cuh"` inside common-rdna-host.cuh)
        skip = {"common.cuh", "common-rdna-host.cuh", "common-rdna-dev.cuh"}
        files = [f for f in os.listdir(cuda) if f.endswith((".cu", ".cuh")) and f not in skip]
        text = {f: open(os.path.join(cuda, f), errors="replace").read() for f in files}
        need = {}
        for name, where in MOVE.items():
            hdr = os.path.basename(HOST_HDR if where == "host" else DEV_HDR)
            for f in files:
                if f == "common.cuh" or not re.search(r"\b" + re.escape(name) + r"\s*\(", text[f]):
                    continue
                need.setdefault(f, set()).add(hdr)
        for f in sorted(need):
            print(f + "\t" + ",".join(sorted(need[f])))
        return 0

    if not args.file or not args.out:
        ap.error("FILE.cuh and --out DIR are required (or --self-test / --includes REPO)")
    c, h, d, moved = split(open(args.file).read(), tolerant=args.tolerant)
    os.makedirs(args.out, exist_ok=True)
    for name, txt in (("common.cuh", c), ("common-rdna-host.cuh", h), ("common-rdna-dev.cuh", d)):
        open(os.path.join(args.out, name), "w").write(txt)
        print(os.path.join(args.out, name))
    print(f"{len(moved)} function(s) moved: " + ", ".join(moved))
    return 0


if __name__ == "__main__":
    sys.exit(main())
