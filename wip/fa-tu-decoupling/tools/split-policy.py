#!/usr/bin/env python3
"""split-policy.py -- split one `fattn-rdna.cuh` state into the three files of the S1 layer split.

The re-cut tool behind `patches/`'s S1 split (see `../RECUT.md`).  A block re-cut needs the split state at
EVERY rung that touches the file -- five of them (blocks 0000, 0001, 0004, 0012, 0016) -- and doing that by
hand five times is how a re-cut loses a line.  This does it from the rung's own text, and `--self-test` proves
it against the known-good prototype before it is trusted:

    tools/split-policy.py --self-test

    the r507 release `fattn-rdna.cuh` split by this tool must equal
    `prototype/S1-policy-tu-split.patch`'s three files (unit for unit).

USAGE
    split-policy.py FILE.cuh --out DIR        write the three files into DIR
    split-policy.py --self-test               verify against prototype/ (needs a git checkout of ~/llama.cpp
                                              at the r507 tip, and the prototype patch)

CLASSIFICATION, and why it is this simple
    A translation unit is the unit of placement, so the tool segments the header into units and sends each one
    to exactly one of the three files:

      KERNEL  (`fattn-rdna.cuh`)         the four things a kernel instantiation reads at compile time:
                                         `GGML_CUDA_FA_Q8_CHUNK`, `enum fattn_kv_native_type`,
                                         `FATTN_KV_NATIVE_PER_OPERAND`, and
                                         `ggml_cuda_fattn_native_type_from_kernel<>`.  Matched by content, not
                                         by name, because the enum and the constexpr are what the device code
                                         compares against in `if constexpr`.
      POLICY API (`fattn-rdna-policy.cuh`) a generated declaration for every EXPORTED definition present.
      POLICY BODIES (`fattn-rdna-policy.cu`) everything else -- the exported definitions (losing `static
                                         inline`) and the internal helpers (keeping it).

    A leading comment block travels with the unit it introduces, so the prose stays next to the code it
    explains.  An intermediate rung may hold a PARTIAL function (block 0000 adds five of
    `ggml_cuda_fattn_type_pair_compiled`'s lines); that is fine -- a rung need only apply, never build
    (`AGENTS.md`: there is no per-block build requirement since r332).

EXIT: 0 ok, 1 the self-test failed, 2 usage/setup error.
"""

import argparse
import os
import re
import subprocess
import sys

# The 10 definitions that must be visible outside the policy TU, with the declaration emitted for each.
EXPORTED = {
    "ggml_cuda_fattn_kv_native_type":          "int       ggml_cuda_fattn_kv_native_type(const ggml_tensor * t);",
    "ggml_cuda_fattn_tile_kv_native_type":     "int       ggml_cuda_fattn_tile_kv_native_type(const ggml_tensor * K, const ggml_tensor * V);",
    "ggml_cuda_fattn_type_pair_compiled":      "bool      ggml_cuda_fattn_type_pair_compiled(const ggml_type type);",
    "ggml_cuda_fattn_tile_type":               "ggml_type ggml_cuda_fattn_tile_type(const ggml_tensor * K, const ggml_tensor * V, const int cc);",
    "ggml_cuda_fattn_tile_type_op":            "ggml_type ggml_cuda_fattn_tile_type_op(const ggml_tensor * K, const ggml_tensor * V, const int cc, const bool indexed_bias);",
    "ggml_cuda_fattn_kv_pair_native_host":     "bool      ggml_cuda_fattn_kv_pair_native_host(int cc, ggml_type type_k, ggml_type type_v);",
    "ggml_cuda_fattn_band_wmma_ncols1":        "int       ggml_cuda_fattn_band_wmma_ncols1(const ggml_tensor * dst);",
    "ggml_cuda_fattn_band_wmma_split":         "int       ggml_cuda_fattn_band_wmma_split(const ggml_tensor * dst, const int tiles, const int nwarps);",
    "ggml_cuda_fattn_band_fetch_ahead_enabled":"bool      ggml_cuda_fattn_band_fetch_ahead_enabled();",
    "ggml_cuda_fattn_band_wmma_applies":       "bool      ggml_cuda_fattn_band_wmma_applies(const int cc, const ggml_tensor * dst);",
}
DECL_ORDER = ["ggml_cuda_fattn_kv_native_type", "ggml_cuda_fattn_tile_kv_native_type",
              "ggml_cuda_fattn_type_pair_compiled", "ggml_cuda_fattn_tile_type",
              "ggml_cuda_fattn_tile_type_op", "ggml_cuda_fattn_kv_pair_native_host",
              "ggml_cuda_fattn_band_wmma_ncols1", "ggml_cuda_fattn_band_wmma_split",
              "ggml_cuda_fattn_band_fetch_ahead_enabled", "ggml_cuda_fattn_band_wmma_applies"]

# Regexes, not substrings: `enum fattn_kv_native_type` is a PREFIX of `enum fattn_kv_native_policy`, and a
# substring match puts the whole staging-policy block in the kernel file (found by --self-test).
KERNEL_MARKERS = (r"\bGGML_CUDA_FA_Q8_CHUNK\s*=[^=]",
                  r"enum\s+fattn_kv_native_type\s*:",
                  r"\bFATTN_KV_NATIVE_PER_OPERAND\s*=",
                  r"\bggml_cuda_fattn_native_type_from_kernel\s*\(\s*\)\s*\{")


def strip_code(line):
    """The line with its `//` comment removed -- brace counting must not see braces in prose."""
    i = line.find("//")
    return line if i < 0 else line[:i]


def segment(lines):
    """Split into [preamble], then one unit per top-level construct, each with the comment block above it.

    A state machine, because the heuristics that look obvious are wrong here and the self-test says so:
    `static constexpr int X = 8; // note` does NOT end with `;` (the comment is part of the line), an
    `enum ... { ... };` ends with `};` and not `}`, and a `#define ... \\` continues across lines.  So a
    construct is complete when the brace depth is back to 0 AND its last line ends with `;` or `}` once the
    line's own `//` comment is stripped.
    """
    preamble, units = [], []
    i, n = 0, len(lines)
    while i < n and (not lines[i].strip() or lines[i].startswith("//")
                     or lines[i].lstrip().startswith(("#pragma", "#include"))):
        preamble.append(lines[i])
        i += 1

    comments = []
    while i < n:
        ln = lines[i]
        # `strip_code` empties a pure-comment line, so the comment test MUST come first or every comment
        # block is eaten as a blank line (found by --self-test: 180 body lines lost).
        if ln.startswith("//"):                       # a comment block, attached to the next construct
            comments.append(ln)
            i += 1
            continue
        if not strip_code(ln).strip():                # blank line between constructs
            if comments:
                comments.append(ln)
            i += 1
            continue

        unit, depth = list(comments), 0
        comments = []
        while i < n:
            ln = lines[i]
            code = strip_code(ln)
            depth += code.count("{") - code.count("}")
            unit.append(ln)
            i += 1
            c = code.strip()
            cont = c.endswith("\\") or c.endswith(",") or c.endswith("(") or c.endswith("=") or c.endswith("&&") \
                or c.endswith("||")
            if depth == 0 and not cont and (c.endswith(";") or c.endswith("}") or c.endswith(")")):
                while i < n and not lines[i].strip():      # the construct carries its own trailing blanks
                    unit.append(lines[i])
                    i += 1
                break
        units.append(unit)

    if comments:                                      # a trailing standalone comment block
        units.append(comments)
    return preamble, [u for u in units if u]


def classifier(markers=KERNEL_MARKERS):
    pats = [re.compile(m) for m in markers]
    def classify(unit):
        text = "\n".join(unit)
        for p in pats:
            if p.search(text):
                return "kernel"
        return "policy"
    return classify


def exported_in(unit):
    """The EXPORTED name this unit DEFINES, or None.

    A definition, not a call: the name must start a line (optionally after `static inline` and a return type).
    Matching any occurrence returns the wrong name -- `ggml_cuda_fattn_tile_kv_native_type`'s body calls
    `ggml_cuda_fattn_kv_native_type`, which is earlier in DECL_ORDER (found by --self-test).
    """
    for name in DECL_ORDER:
        if is_definition(unit, name):
            return name
    return None


def is_definition(unit, name):
    """A definition (not a call site): the name appears at the start of a line, followed by `(`."""
    for ln in unit:
        if re.match(r"\s*(?:static\s+inline\s+)?[A-Za-z_][\w\s*]*\b" + re.escape(name) + r"\s*\(",
                    strip_code(ln)):
            return True
    return False


# Prose in the kernel file's preamble that the split makes WRONG and that must therefore be corrected as part
# of the move (they are the only two edits in the whole split that are not a verbatim line move; the
# `--self-test` requires the output to match the prototype exactly, so they are listed rather than done by hand).
KERNEL_TEXT_FIXES = (
    ("// ggml_cuda_flash_attn_ext_get_alloc_size agree, and both ask the predicates below, so they cannot\n"
     "// disagree.  Everything else (other quantized types, mixed K/V types, tile layouts the kernels\n"
     "// cannot chunk, builds without fast FP16) keeps the existing conversion.",
     "// ggml_cuda_flash_attn_ext_get_alloc_size agree, and both ask the predicates in fattn-rdna-policy.cu,\n"
     "// so they cannot disagree.  Everything else (other quantized types, mixed K/V types, tile layouts the\n"
     "// kernels cannot chunk, builds without fast FP16) keeps the existing conversion."),
)

KERNEL_HDR = """// RDNA/ROCm flash-attention predicates: the native-KV staging policy and selectors, and
// the RDNA4 decode/verify band (WMMA) helpers.  Split out of fattn-common.cuh (an upstream
// hub) so an upstream re-base collides with the predicate call points, not their bodies.
//
// This file is the KERNEL-SHAPE half: only what an INSTANCE translation unit needs at compile
// time -- the staged-chunk width, the native-type codes the device loaders compare against, and
// the constexpr per-instantiation mapping.  The RUNTIME POLICY half (the staging policy and its
// per-type predicates, the tile K/V pair selection, the band gates) is declared in
// fattn-rdna-policy.cuh and defined in fattn-rdna-policy.cu, deliberately OUTSIDE this header's
// include cone: every one of the 171 flash-attention instance TUs includes this file, so a body
// living here would be recompiled by every policy edit (see wip/fa-tu-decoupling/).
#pragma once

#include "common.cuh"
#include "fattn-rdna-policy.cuh"
"""

API_HDR = """// RDNA/ROCm flash-attention POLICY: the runtime decision layer -- the native-KV staging policy and
// its per-type predicates, the tile K/V pair selection, and the RDNA4 decode/verify band (WMMA) gates.
//
// DECLARATIONS ONLY, and that is the point.  These predicates are asked by the launcher
// (`launch_fattn` in fattn-common.cuh, the per-family `_case` functions in fattn-tile.cuh /
// fattn-mma-f16.cuh) and by the dispatcher (fattn.cu) -- all of which every flash-attention INSTANCE
// translation unit compiles.  While the bodies sat in that include cone, editing one band threshold
// (a single integer) recompiled all 171 instance TUs plus the family TUs: 178 objects, ~5 min of wall
// at -j24, and ccache could not help because the preprocessed stream really had changed.  With the
// bodies in fattn-rdna-policy.cu a policy edit recompiles ONE object, and only an API change here (a
// new predicate, a new signature) still costs the set.  Numbers: wip/fa-tu-decoupling/MEASUREMENTS.md.
//
// What must NOT move here: GGML_CUDA_FA_Q8_CHUNK, `enum fattn_kv_native_type` and
// `ggml_cuda_fattn_native_type_from_kernel<>` stay in fattn-rdna.cuh -- the kernels read them at
// compile time (a `constexpr` in the tile/mma body), so they are kernel shape, not policy.
#pragma once

#include "common.cuh"
"""

BODY_HDR = """// RDNA/ROCm flash-attention policy layer -- the BODIES.  See fattn-rdna-policy.cuh for why they live in
// a translation unit of their own (a policy edit must not recompile the 171 flash-attention instance
// translation units) and wip/fa-tu-decoupling/ for the campaign and its measurements.
//
// This TU is the only one that compiles the policy, and therefore the only one that needs what the
// bodies use but the declarations do not: `FATTN_KQ_STRIDE` and
// `ggml_cuda_flash_attn_ext_has_mask` (both fattn-common.cuh).
#include "fattn-common.cuh"
#include "fattn-rdna-policy.cuh"

#include <algorithm>
#include <cstdint>
"""


def split(text):
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    preamble, units = segment(lines)
    c = classifier()
    kernel, policy = [], []
    for u in units:
        (kernel if c(u) == "kernel" else policy).append(u)

    # the policy API: a declaration per EXPORTED definition that is present
    decls, seen = [], []
    for u in policy:
        name = exported_in(u)
        if name and name not in seen and is_definition(u, name):
            seen.append(name)
    for name in DECL_ORDER:
        if name in seen:
            decls.append(EXPORTED[name])

    # the bodies: exported definitions lose `static inline`; helpers keep it.  One blank line between
    # top-level constructs -- collapsing or doubling it is what a byte-exact diff notices first.
    body = []
    for u in policy:
        name = exported_in(u)
        out = []
        for ln in u:
            if name in seen and re.match(r"\s*static\s+inline\s+", ln) and is_definition([ln], name):
                ln = re.sub(r"^(\s*)static\s+inline\s+", r"\1", ln, count=1)
            out.append(ln)
        body.extend(out)

    # The preamble: the file's own prose is kept (it documents the mechanism, not the placement), the
    # `#pragma once` / `#include` lines are replaced by the fixed headers above, and the OLD header comment
    # (the comment lines before `#pragma once`) is replaced too.
    seen_pragma = False
    pre_keep = []
    for ln in preamble:
        if ln.lstrip().startswith("#pragma"):
            seen_pragma = True
            continue
        if ln.lstrip().startswith("#include"):
            continue
        if not seen_pragma:
            continue          # the old header comment: replaced by KERNEL_HDR
        pre_keep.append(ln)
    while pre_keep and not pre_keep[0].strip():
        pre_keep.pop(0)
    while pre_keep and not pre_keep[-1].strip():
        pre_keep.pop()
    # no trailing blank line at EOF (the r495 discipline: `git am` reports it as a whitespace error), and no
    # separators for an empty part -- an intermediate rung can hold only policy, or only the preamble
    _pre = "\n".join(pre_keep).rstrip("\n")
    _body = "\n".join([l for u in kernel for l in u]).rstrip("\n")
    kernel_txt = (KERNEL_HDR + (("\n" + _pre) if _pre else "")
                  + (("\n\n" + _body) if _body else ""))
    if not kernel_txt.endswith("\n"):
        kernel_txt += "\n"      # KERNEL_HDR already ends with one, so an empty rung file stops there
    for old, new in KERNEL_TEXT_FIXES:
        kernel_txt = kernel_txt.replace(old, new)
    api_txt = API_HDR + ("\n" + "\n".join(decls) + "\n" if decls else "")
    body_txt = BODY_HDR + ("\n\n" + "\n".join(body).rstrip("\n") + "\n" if body else "")
    return kernel_txt, api_txt, body_txt


def norm(path_or_text, is_text=False):
    t = path_or_text if is_text else open(path_or_text).read()
    out = []
    for ln in t.split("\n"):
        s = ln.strip()
        if not s:
            continue
        out.append(re.sub(r"^static\s+inline\s+", "", s))
    return out


def self_test():
    repo = os.path.expanduser("~/llama.cpp")
    here = os.path.dirname(os.path.abspath(__file__))
    proto = os.path.join(os.path.dirname(here), "prototype")
    base = subprocess.run(["git", "-C", repo, "show", "8ab18c02b:ggml/src/ggml-cuda/fattn-rdna.cuh"],
                          capture_output=True, text=True)
    if base.returncode != 0:
        print("self-test: cannot read the release file from " + repo, file=sys.stderr)
        return 2
    k, a, b = split(base.stdout)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["git", "init", "-q", d], check=True)
        os.makedirs(os.path.join(d, "ggml/src/ggml-cuda"))
        open(os.path.join(d, "ggml/src/ggml-cuda/fattn-rdna.cuh"), "w").write(base.stdout)
        subprocess.run(["git", "-C", d, "apply", "-p1",
                        os.path.join(proto, "S1-policy-tu-split.patch")], check=True)
        want = {}
        for f in ("fattn-rdna.cuh", "fattn-rdna-policy.cuh", "fattn-rdna-policy.cu"):
            want[f] = open(os.path.join(d, "ggml/src/ggml-cuda", f)).read()
    got = {"fattn-rdna.cuh": k, "fattn-rdna-policy.cuh": a, "fattn-rdna-policy.cu": b}
    rc = 0
    for f in ("fattn-rdna.cuh", "fattn-rdna-policy.cuh", "fattn-rdna-policy.cu"):
        g, w = got[f], want[f]
        if g == w:
            print(f"ok   {f}: {len(g.splitlines())} lines, BYTE-identical to the prototype")
        else:
            rc = 1
            import difflib as dl
            print(f"FAIL {f}: not byte-equal to the prototype")
            for l in list(dl.unified_diff(w.split("\n"), g.split("\n"), "prototype", "split", n=1,
                                          lineterm=""))[:14]:
                print("       " + l[:110])
    return rc


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.file or not args.out:
        ap.error("FILE.cuh and --out DIR are required (or --self-test)")
    k, a, b = split(open(args.file).read())
    os.makedirs(args.out, exist_ok=True)
    for name, txt in (("fattn-rdna.cuh", k), ("fattn-rdna-policy.cuh", a), ("fattn-rdna-policy.cu", b)):
        open(os.path.join(args.out, name), "w").write(txt)
        print(f"{os.path.join(args.out, name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
