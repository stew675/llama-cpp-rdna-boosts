#!/usr/bin/env python3
"""
check-block-closure.py -- the "no block depends on a later block" check (patch-restructure campaign, T6).

THE RULE
    No block may reference a symbol, header, struct field, #define, CLI option or environment variable that a
    LATER block introduces.  This is the property that makes each block independently applicable and
    independently testable; without it a rung's gate ladder is partly vacuous by construction.

WHAT IT CHECKS (four classes; four because each class actually bit the r383 re-base)
    1. HEADER   block N `#include`s a header that a later block creates.
    2. DEFINE   block N uses a `#define` that a later block introduces.        (GGML_SCHED_STAGE_SLOTS)
    3. SYMBOL   block N uses a function/variable that a later block defines.   (arena_bytes_delta, pipe_k)
    4. FIELD    block N touches a struct field that a later block adds to a shared header.
                                                                               (moe_cache_in_place, pipe_*)
    5. ENV      block N reads an environment variable that a later block introduces.
    6. OPTION   block N handles a CLI option that a later block adds.

STATUS: prototype (T6 finishes it).  It is intentionally conservative: it reports and exits 1 on any
violation; a violation is either fixed or given a decision row in
`patches/FILE-SET-RETIREMENTS.tsv`-style allowlist (this script reads `patches/BLOCK-CLOSURE-ALLOW.tsv`,
which the campaign creates: block<TAB>what<TAB>reason).

PERFORMANCE (measured)
    The indexed version completes in ~2 s on the 19-patch r382 set (49 violations).  If it runs longer than
    a few seconds, the per-block index pass has regressed into a per-line symbol scan -- kill it and fix that,
    do not wait.  (The first prototype did exactly that and burned a core for 9 minutes: O(lines x symbols)
    over ~65k added lines.)

USAGE
    ./check-block-closure.py [--patches patches/] [--allow patches/BLOCK-CLOSURE-ALLOW.tsv] [-v]
                             [--max-violations N | --strict]
    exit 0 = closed OR within the ratchet, exit 1 = ABOVE the ratchet (a NEW inversion), exit 2 = usage/parse

THE RATCHET (T6, 2026-11-29)
    The r382 set carries 49 inversions and the re-cut (T7) must drive them to 0.  A hard gate from day one
    would redden every push in between -- and a red gate is one people skip -- while destroying T7's signal for
    "this inversion is mine".  So the default fails only when the count GROWS (`RATCHET_VIOLATIONS` = 49) and
    `--strict` (= `--max-violations 0`) is the acceptance form.  `validate-set.sh` runs the ratchet by default
    and `BLOCK_CLOSURE_STRICT=1` runs `--strict`.
"""

import argparse, glob, os, re, sys, collections

# ----------------------------------------------------------------------------- patch parsing
def parse_patch(path):
    """-> (block_id, [(path, is_new, added_lines)])"""
    block = os.path.basename(path)[:4]
    txt = open(path, encoding="utf-8", errors="replace").read()
    # split on the diff header, keeping the two paths
    parts = re.split(r'^diff --git a/(\S+) b/(\S+)\s*$', txt, flags=re.M)
    out = []
    for i in range(1, len(parts), 3):
        bpath, body = parts[i + 1], parts[i + 2]
        head = body[:400]
        is_new = "new file mode" in head
        added = [l[1:] for l in body.split("\n") if l.startswith("+") and not l.startswith("+++")]
        out.append((bpath, is_new, added))
    return block, out


# --- a name is "delivery-looking" if it is snake_case with at least one underscore and is not a language
#     type/keyword.  Without this the checker reports 1900 upstream type references as violations (measured).
TOKEN_PRE = re.compile(r'[A-Za-z_]\w{3,}')
upstream_names = set()   # populated from patch context lines in main()
NOT_DELIVERY = {
    "size_t","uint32_t","uint64_t","int32_t","int64_t","int8_t","uint8_t","int16_t","uint16_t","bool","char",
    "float","double","void","unsigned","signed","long","short","auto","const","static","inline","struct",
    "class","union","enum","namespace","template","typename","constexpr","nullptr_t","ptrdiff_t","ssize_t",
    "ggml_type","ggml_tensor","ggml_cgraph","ggml_backend_t","ggml_backend_buffer_t","ggml_backend_dev_t",
}
def delivery_name(nm):
    return (("_" in nm) and len(nm) >= 6 and nm not in NOT_DELIVERY and not nm.isupper()
            and not nm.endswith("_t") and nm not in upstream_names)

DEF_RE = re.compile(
    r'^(?:static\s+|inline\s+|constexpr\s+|extern\s+|__device__\s+|__host__\s+|__global__\s+|'
    r'__forceinline__\s+)*[A-Za-z_][\w:<>,\s\*&]*?\b([A-Za-z_]\w{4,})\s*\([^;]*\)\s*[{;]')
DEFINE_RE = re.compile(r'^\s*#\s*define\s+([A-Za-z_]\w{4,})')
FIELD_RE  = re.compile(r'^\s*(?:[A-Za-z_][\w:<>,\*&\s]*?)\b([A-Za-z_]\w{3,})\s*(?:\[[^\]]*\])?\s*(?:=[^;]*)?;')
ENV_RE    = re.compile(r'(?:getenv|GGML_ENV_STR|GGML_ENV_I32)\s*\(\s*"([A-Za-z_]\w{3,})"')
OPT_RE    = re.compile(r'"(--[a-z0-9][a-z0-9-]{2,})"')
INCLUDE_RE= re.compile(r'^\s*#\s*include\s+"([^"]+)"')

# The r382 baseline: the number of inversions the pre-restructure set carries, i.e. what the T7 re-cut must
# drive to zero.  It may only ever go DOWN; lowering it is part of the commit that removes an inversion.
RATCHET_VIOLATIONS = 49

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="patches")
    ap.add_argument("--allow", default="patches/BLOCK-CLOSURE-ALLOW.tsv")
    ap.add_argument("-v", "--verbose", action="store_true")
    # THE RATCHET (T6, the maintainer's `middle path` of 2026-11-29): the count may not GROW.  The r382 set
    # reads 49, and every one of them is a real inversion the re-cut must remove -- but a gate that is red from
    # the day it is wired is a gate people learn to skip, and T7 then has no signal for "I introduced this one".
    # So the baseline is a number, `--strict` is zero, and a NEW inversion fails immediately.
    ap.add_argument("--max-violations", type=int, default=RATCHET_VIOLATIONS,
                    help=f"fail only above this many violations (default {RATCHET_VIOLATIONS}, the r382 baseline)")
    ap.add_argument("--strict", action="store_true", help="fail on ANY violation (== --max-violations 0)")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.patches, "0*.patch")))
    if not files:
        print(f"error: no patches under {a.patches}", file=sys.stderr); return 2
    order = {os.path.basename(f)[:4]: i for i, f in enumerate(files)}

    chunks = []                      # (block, path, is_new, added)
    for f in files:
        block, items = parse_patch(f)
        for p, is_new, added in items:
            chunks.append((block, p, is_new, added))

    # a name that upstream already knows is not a delivery symbol: collect every identifier that appears in a
    # *context* line (patch lines prefixed with a space, i.e. unmodified upstream text) and subtract it.
    global upstream_names
    upstream_names = set()
    for f in files:
        for line in open(f, encoding="utf-8", errors="replace"):
            if line.startswith(" ") and not line.startswith("+++ "):
                upstream_names.update(TOKEN_PRE.findall(line))

    created   = {}                   # header path -> block
    defines   = {}                   # NAME -> block
    symbols   = {}                   # name -> block
    fields    = {}                   # field -> block   (added inside a shared header)
    envs      = {}                   # VAR -> block
    opts      = {}                   # --opt -> block
    for block, p, is_new, added in chunks:
        if is_new and p.endswith((".h", ".cuh", ".hpp")):
            created.setdefault(p, block)
        for l in added:
            m = DEFINE_RE.match(l)
            if m: defines.setdefault(m.group(1), block)
            m = DEF_RE.match(l)
            if m and delivery_name(m.group(1)) and m.group(1) not in ("static_assert",):
                symbols.setdefault(m.group(1), block)
            m = FIELD_RE.match(l)
            if m and delivery_name(m.group(1)) and not is_new and p.endswith((".h", ".cuh")):
                fields.setdefault(m.group(1), block)
            m = ENV_RE.search(l)
            if m and delivery_name(m.group(1)): envs.setdefault(m.group(1), block)
            m = OPT_RE.search(l)
            if m: opts.setdefault(m.group(1), block)

    allow = set()
    if os.path.exists(a.allow):
        for line in open(a.allow, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                allow.add(tuple(x.strip() for x in line.split("\t")[:2]))

    # --- index pass: for each block, the names a LATER block introduces (so one set lookup per token)
    TOKEN = re.compile(r'[A-Za-z_]\w{3,}')
    later_names = collections.defaultdict(dict)   # block -> name -> (cls, later_block)
    for table, cls in ((defines, "DEFINE"), (symbols, "SYMBOL"), (fields, "FIELD"),
                       (envs, "ENV"), (opts, "OPTION")):
        for name, intro in table.items():
            for blk, n in order.items():
                if n < order[intro]:
                    later_names[blk].setdefault(name, (cls, intro))
    later_headers = collections.defaultdict(dict)  # block -> basename -> (path, later_block)
    for cf, cb in created.items():
        for blk, n in order.items():
            if n < order[cb]:
                later_headers[blk][os.path.basename(cf)] = (cf, cb)

    # --- scan pass: linear in the number of added lines
    viol = collections.defaultdict(list)
    for block, p, is_new, added in chunks:
        ln = later_names.get(block, {})
        lh = later_headers.get(block, {})
        for l in added:
            m = INCLUDE_RE.match(l)
            if m:
                base = os.path.basename(m.group(1))
                if base in lh:
                    cf, cb = lh[base]
                    viol["HEADER"].append((block, p, m.group(1), cb))
            if not ln:
                continue
            for tok in set(TOKEN.findall(l)):
                hit = ln.get(tok)
                if hit:
                    viol[hit[0]].append((block, p, tok, hit[1]))

    total = 0
    for cls in sorted(viol):
        rows = sorted(set(viol[cls]))
        rows = [r for r in rows if (r[0], r[2]) not in allow]
        if not rows: continue
        print(f"\n=== {cls}: {len(rows)} violation(s) ===")
        for block, p, what, later in rows:
            total += 1
            print(f"  block {block}  {p:48s}  {what:38s}  <- introduced by {later}")

    limit = 0 if a.strict else a.max_violations
    if total == 0:
        print("\n0 violation(s) -- CLOSED")
        return 0
    if total <= limit:
        print(f"\n{total} violation(s) -- within the ratchet ({limit}); the re-cut must drive this to 0")
        return 0
    print(f"\n{total} violation(s) -- ABOVE the ratchet ({limit}): {total - limit} NEW inversion(s) in this set")
    return 1

if __name__ == "__main__":
    sys.exit(main())
