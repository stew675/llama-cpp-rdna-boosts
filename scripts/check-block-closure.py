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

STATUS: shipped (T6), and CORRECTED 2026-11-29 (T7, decision 0b).  It is intentionally conservative: it reports
and exits 1 on any violation; a violation is either fixed or given a decision row in
`patches/FILE-SET-RETIREMENTS.tsv`-style allowlist (this script reads `patches/BLOCK-CLOSURE-ALLOW.tsv`:
block<TAB>what<TAB>reason).

WHAT THE 2026-11-29 CORRECTION FOUND (the delivered 49 was wrong in BOTH directions: 26 false rows, 9 real
    ones it hid -- 49 -> 32)
    REMOVED, and why: a name in a COMMENT is not a use (park_move x2, qsa_op_supported,
    lightning_indexer_op_supported, ggml_cuda_lightning_indexer_generic_supported, hc_mul_rn, ggml_cuda_slab_arm,
    ggml_cuda_graph_trace, GGML_MMVQ_RDNA4_DECODE_GRID, moe_cache_host_pool_requested, pool_rerank_from_heat_locked,
    moe_cache_serves_in_place, MMVF_MAX_BATCH_SIZE_FLAT-in-ggml-cuda.cu, MOE_HOST_POOL_RAM_PCT x2,
    MOE_EXPERT_SEED); a name the PRE-IMAGE already defined is upstream or an earlier block's, even when a block
    rewrites it (ubatch_reserve x2, ggml_cuda_should_fuse_mul_mat, i0_diff); a name inside a STRING is not a
    dependency, which is LAYER-MAP §5.3's own rule for the late-bound plugin lookups
    (ggml_backend_cuda_{fattn,h2d}_stage_* x4); a FIELD row whose two spellings are LOCALS or a name upstream
    also uses is a collision, not a dependency (q8_1_size x3, slot_bytes, stage_ok, stream_no, expert_bounds x2 --
    FIELD now registers only a plain declaration of a name nothing else uses, see `field_shaped`).
    ADDED (9 real rows the old filter hid, because it subtracted every name that appeared on ANY patch's context
    line -- so a block that MOVED a delivery definition made it look like upstream): vmm_granularity x2,
    arena_bytes_delta, ggml_cuda_moe_transport_decide, ggml_cuda_check_fusion_memory_ranges,
    vec_dot_q4_K_q8_1_vdr4_dense, ggml_backend_dev_slab_stage_set x2, llama_get_ctx_other.
    WHAT THIS MEANS FOR THE CLASSES: HEADER / DEFINE / SYMBOL / FIELD are the four that bite and all four are
    exercised by the synthetic self-test (`test-self` in the script's history: one added line per class, each
    caught).  ENV is INERT BY CONSTRUCTION -- an environment variable has no declaration point, so its first
    reader IS its introducer and an earlier block's read always registers first.  Its real layering check is the
    catalogue (`ENVIRONMENT.md`/`DIAGNOSTIC.md` are F7, re-cut as their own block) plus review, and it is kept
    here so the class list matches the documented four-plus-two rather than being silently absent.  OPTION fires
    only when an earlier block's handler names a `--option` a later block registers in `common/arg.cpp`.

PERFORMANCE (measured)
    The indexed version completes in ~2 s on the 19-patch r382 set (39 violations).  If it runs longer than
    a few seconds, the per-block index pass has regressed into a per-line symbol scan -- kill it and fix that,
    do not wait.  (The first prototype did exactly that and burned a core for 9 minutes: O(lines x symbols)
    over ~65k added lines.)

USAGE
    ./check-block-closure.py [--patches patches/] [--allow patches/BLOCK-CLOSURE-ALLOW.tsv] [-v]
                             [--max-violations N | --strict]
    exit 0 = closed OR within the ratchet, exit 1 = ABOVE the ratchet (a NEW inversion), exit 2 = usage/parse

THE RATCHET (T6, 2026-11-29)
    The r382 set carries 32 inversions (31 since the 2026-11-30 PARAM_RE second scope; 49 until the 2026-11-29
    correction) and the re-cut (T7) must drive them
    to 0.  A hard gate from day one would redden every push in between -- and a red gate is one people skip --
    while destroying T7's signal for "this inversion is mine".  So the default fails only when the count GROWS (`RATCHET_VIOLATIONS` = 31) and
    `--strict` (= `--max-violations 0`) is the acceptance form.  `validate-set.sh` runs the ratchet by default
    and `BLOCK_CLOSURE_STRICT=1` runs `--strict`.
"""

import argparse, glob, os, re, sys, collections

def strip_strings(l):
    """Remove the CONTENTS of string literals.  A name inside a message is not a use: measured 2026-11-29, the two
    remaining ENV rows were `MOE_HOST_POOL_RAM_PCT` / `MOE_EXPERT_SEED` inside a GGML_LOG_INFO format string, while
    the real reader lived in another block.  The ENV/OPTION classes search the UNstripped line (there the name IS
    the string), and only through their own accessor shape."""
    out, i, q = [], 0, False
    while i < len(l):
        c = l[i]
        if q:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                q = False; out.append(c)
            i += 1
            continue
        if c == '"':
            q = True; out.append(c); i += 1; continue
        out.append(c); i += 1
    return "".join(out)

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
param_names = set()      # names that appear in a PARAMETER position (a FIELD row on one is a name reuse)
preexisting = set()      # names seen on a patch's context/removed lines before any `+` definition
upstream_names = set()   # kept for the legacy report only (no longer gates `delivery_name`)
NOT_DELIVERY = {
    "size_t","uint32_t","uint64_t","int32_t","int64_t","int8_t","uint8_t","int16_t","uint16_t","bool","char",
    "float","double","void","unsigned","signed","long","short","auto","const","static","inline","struct",
    "class","union","enum","namespace","template","typename","constexpr","nullptr_t","ptrdiff_t","ssize_t",
    "ggml_type","ggml_tensor","ggml_cgraph","ggml_backend_t","ggml_backend_buffer_t","ggml_backend_dev_t",
}
# Names that are never a delivery symbol however they are spelled: C/C++ pseudo-macros that a column-0
# `name(...)` shape matches, and any compiler-reserved `__name`.
PSEUDO = {"__attribute__", "static_assert", "decltype", "alignas", "sizeof", "offsetof", "defined"}
PLATFORM_NOISE = {"WIN32_LEAN_AND_MEAN", "NOMINMAX", "GGML_COMMON_IMPL_CPP", "_GNU_SOURCE", "_CRT_SECURE_NO_WARNINGS"}

def delivery_shape(nm):
    """Structural only: does `nm` look like something the delivery could own?"""
    return (("_" in nm) and len(nm) >= 6 and nm not in NOT_DELIVERY and not nm.isupper()
            and not nm.endswith("_t") and nm not in PSEUDO and not nm.startswith("__"))

def env_shaped(nm):
    """An environment variable the delivery introduces: ALL-CAPS, underscore-separated, never compiler-reserved."""
    return (len(nm) >= 6 and "_" in nm and nm not in PLATFORM_NOISE and not nm.startswith("__"))

def delivery_name(nm):
    # `preexisting` is filled while the patches are read (see classify_definitions): a name that an earlier
    # patch already showed us on a CONTEXT or REMOVED line existed before the patch that `+`-adds it, so that
    # `+` is a MOVE of pre-existing code, not an introduction -- it is upstream's (or an earlier block's, and
    # then it already has an owner).
    return delivery_shape(nm) and nm not in preexisting

# A FIELD is a name added to a SHARED HEADER: a plain declaration, optionally of a pointer, optionally with a
# literal default.  A name-space collision with a LOCAL is the one thing a token-level check cannot resolve
# (`use_bf16`, `n_blocks`, `q8_1_size`, `slot_bytes` are all locals inside kernel bodies in two different TUs
# that happen to share a spelling -- measured 2026-11-29), and a false row in a zero-target gate is worse than a
# missing one, so the local shapes are excluded here and adjudicated properly by tree mode (`--tree`, scope-aware).
FIELD_LEAD_KW = ("const ", "constexpr ", "static ", "mutable ", "auto ", "register ", "inline ")
def field_shaped(l):
    t = l.lstrip()
    if t.startswith(FIELD_LEAD_KW) and "*" not in t:
        return False
    if "=" in t:
        init = t.split("=", 1)[1].strip().rstrip(";").strip()
        # a literal default only: no calls, no other identifiers
        if not re.fullmatch(r"[{~\-0-9a-fA-FxXuUlLf.,\s]*|true|false|nullptr|\{\s*\}", init):
            return False
    return True

# ----------------------------------------------------------------------------- comment stripping
# A name in a COMMENT is not a use, and not a definition either (measured 2026-11-29: three of the SYMBOL rows
# were `llama_kv_cache::park_move` inside prose in patch 0009's comments).  Quotes are honoured, so a `//` inside
# a string literal -- a URL in a log line -- does not truncate the line.
class Strip:
    def __init__(self):
        self.block = False
    def __call__(self, l):
        out, i, q = [], 0, False
        while i < len(l):
            if self.block:
                j = l.find("*/", i)
                if j < 0:
                    return "".join(out)
                i, self.block = j + 2, False
                continue
            c = l[i]
            if q:
                out.append(c)
                if c == "\\":
                    if i + 1 < len(l):
                        out.append(l[i + 1]); i += 2; continue
                elif c == '"':
                    q = False
                i += 1
                continue
            if c == '"':
                q = True; out.append(c); i += 1; continue
            if l.startswith("//", i):
                return "".join(out)
            if l.startswith("/*", i):
                self.block = True; i += 2; continue
            out.append(c); i += 1
        return "".join(out)

DEF_RE = re.compile(
    r'^(?:static\s+|inline\s+|constexpr\s+|extern\s+|__device__\s+|__host__\s+|__global__\s+|'
    r'__forceinline__\s+)*[A-Za-z_][\w:<>,\s\*&]*?\b([A-Za-z_]\w{4,})\s*\([^;]*\)\s*[{;]')
DEFINE_RE = re.compile(r'^\s*#\s*define\s+([A-Za-z_]\w{4,})')
FIELD_RE  = re.compile(r'^\s*(?:[A-Za-z_][\w:<>,\*&\s]*?)\b([A-Za-z_]\w{3,})\s*(?:\[[^\]]*\])?\s*(?:=[^;]*)?;')
# every way the delivery reads an environment variable (measured on the dev tree: `env_int(` is the common one,
# `getenv(`/`GGML_ENV_STR(` the others).  Missing `env_int` is what made block 0009's real read of
# MOE_HOST_POOL_DIO look like block 0012's introduction.
# A name that also appears in a PARAMETER position is a name REUSE candidate, not a field dependency: `pool_k` is
# a delivery struct field in one header and a *parameter* in `ggml.h`/`kv-pool.cu` prototypes (measured on the T7
# cut: 10 of 17 FIELD rows).  Same class as the local-variable collisions `field_shaped` already excludes, one scope
# out -- so the FIELD class ignores such names (a FIELD row that survives this is a real one).
#
# SECOND SCOPE (2026-11-30, T7 tail): a prototype's parameter list is usually ONE PER LINE in this tree, so the
# delimiter before the type is the LINE START, not a `(` or `,` (`struct ggml_tensor  * pool_k,` is a line of its
# own).  `\A` is that delimiter, and a multi-word type needs its FIRST word (`struct`/`class`/`enum`/`union`/
# `typename`) allowed ahead of the type token.  Without these two, `pool_k`/`pool_v` registered as 0012's struct
# fields and six rows survived that are a name collision, not a dependency (measured: 18 -> 12, no r382 change).
PARAM_RE  = re.compile(r'(?:[({,]|\A)\s*(?:(?:struct|class|enum|union|typename)\s+)?(?:const\s+)?'
                       r'[A-Za-z_][\w:<>]*\s*[\*&]*\s*([A-Za-z_]\w{2,})\s*(?=[,)])')
ENV_RE    = re.compile(r'(?:getenv|env_int|env_str|GGML_ENV_STR|GGML_ENV_I32)\s*\(\s*"([A-Za-z_]\w{3,})"')
OPT_RE    = re.compile(r'"(--[a-z0-9][a-z0-9-]{2,})"')
INCLUDE_RE= re.compile(r'^\s*#\s*include\s+"([^"]+)"')

# The r382 baseline, CORRECTED 2026-11-29 (see the docstring: 49 was wrong in both directions).  This is the
# number of inversions the pre-restructure set really carries, i.e. what the T7 re-cut must drive to zero.  It
# may only ever go DOWN; lowering it is part of the commit that removes an inversion.
RATCHET_VIOLATIONS = 32

# NOTE ON THE --owners / --tree / --export-owners MODES (2026-11-29): they are the instrument the re-cut will be
# accepted with, and they are NOT yet equivalent to the patch mode -- measured on ~/llama-r382-ref, the reverse
# export reads 14 rows against the patch mode's 32, for three identified reasons: (a) 33 454 added lines live in
# 24 paths the set ultimately DELETES and so have no owner row, (b) there is no pre-image in a cut, so
# `preexisting` is empty and a name's introducer is decided purely by who owns the line (which is the right
# question for a CUT and is what step 2 authors directly), and (c) with no pre-image the FIELD class cannot use
# its "used nowhere else" test.  Do not treat a 0 here as a pass until the attribution is the authored one and
# the rung tree is compared byte for byte.  Left in the script because the mode is small and the alternative
# (writing it from scratch mid-cut) is worse.
def read_owners(path):
    """`<block>\t<path>\t<line>\t<new>` -> [(block, path, is_new, [line text])], in block order."""
    rows = collections.defaultdict(list)
    for n, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 3:
            print(f"error: {path}:{n}: expected block<TAB>path<TAB>line[<TAB>new]", file=sys.stderr)
            raise SystemExit(2)
        rows[f[0]].append((f[1], int(f[2]), len(f) > 3 and f[3] == "1"))
    chunks, cache = [], {}
    for block in sorted(rows):
        per_file = collections.defaultdict(list)
        for p, ln, is_new in rows[block]:
            per_file[(p, is_new)].append(ln)
        for (p, is_new), lns in per_file.items():
            if p not in cache:
                cache[p] = open(os.path.join(TREE, p), encoding="utf-8", errors="replace").read().split("\n")
            text = cache[p]
            chunks.append((block, p, is_new, [text[ln - 1] if 0 < ln <= len(text) else "" for ln in sorted(lns)]))
    return chunks


def export_owners(tree):
    """For each patch in order, locate each added line in `tree` (a forward greedy match per file) and print
    `<block>\t<path>\t<line>\t<new>`.  Used once, to prove --owners agrees with the patch mode."""
    files = sorted(glob.glob(os.path.join(PATCHES, "0*.patch")))
    missing, skipped_files, cache, claimed = 0, 0, {}, set()
    for f in files:
        block = os.path.basename(f)[:4]
        _, items = parse_patch(f)
        for p, is_new, added in items:
            if p not in cache:
                try:
                    cache[p] = open(os.path.join(tree, p), encoding="utf-8", errors="replace").read().split("\n")
                except OSError:
                    # a file the set ultimately DELETES (a rewritten instance list, a retired TU): its added
                    # lines are not in the tip, so there is nothing to attribute
                    cache[p] = None
                    skipped_files += 1
            if cache[p] is None:
                missing += len(added)
                continue
            text = cache[p]
            # per UNIT (one patch's one file), scan forward from the start of the file; a line already claimed by
            # an EARLIER patch is not this patch's (it re-added an existing line, e.g. a move within the file)
            start = 0
            for l in added:
                j = next((k for k in range(start, len(text)) if text[k] == l and (p, k) not in claimed), None)
                if j is None:
                    missing += 1
                    continue
                claimed.add((p, j))
                print(f"{block}\t{p}\t{j + 1}\t{1 if is_new else 0}")
                start = j + 1
    if missing or skipped_files:
        print(f"note: {missing} added line(s) in {skipped_files} path(s) are absent from {tree} (files the set "
              f"ultimately deletes); they carry no owner", file=sys.stderr)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="patches")
    ap.add_argument("--allow", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "patches", "BLOCK-CLOSURE-ALLOW.tsv"))
    ap.add_argument("-v", "--verbose", action="store_true")
    # THE RATCHET (T6, the maintainer's `middle path` of 2026-11-29): the count may not GROW.  The r382 set
    # reads 32, and every one of them is a real inversion the re-cut must remove -- but a gate that is red from
    # the day it is wired is a gate people learn to skip, and T7 then has no signal for "I introduced this one".
    # So the baseline is a number, `--strict` is zero, and a NEW inversion fails immediately.
    ap.add_argument("--max-violations", type=int, default=RATCHET_VIOLATIONS,
                    help=f"fail only above this many violations (default {RATCHET_VIOLATIONS}, the r382 baseline)")
    ap.add_argument("--strict", action="store_true", help="fail on ANY violation (== --max-violations 0)")
    ap.add_argument("--owners", metavar="TSV",
                    help="EXPERIMENTAL (T7 step 2 owns it; NOT wired into validate-set.sh) -- measure an ATTRIBUTED "
                         "CUT instead of patches/: one row per delivery line, "
                         "`<block>\\t<path>\\t<line>\\t<new 0|1>` (1-based tree line numbers).  The re-cut's "
                         "instrument: it checks what the cut really assigns to each block, which is the property "
                         "that has to hold, not the patch text that produced it.")
    ap.add_argument("--tree", metavar="DIR", help="the tree the --owners line numbers refer to")
    ap.add_argument("--export-owners", metavar="DIR",
                    help="derive an owners TSV from patches/ against DIR (the applied tree) and print it -- the "
                         "self-test that proves --owners measures the same set as the patch mode")
    a = ap.parse_args()

    global TREE, PATCHES
    PATCHES = a.patches
    if a.export_owners:
        TREE = a.export_owners
        return export_owners(a.export_owners)

    files = sorted(glob.glob(os.path.join(a.patches, "0*.patch")))
    if not files:
        print(f"error: no patches under {a.patches}", file=sys.stderr); return 2
    order = {os.path.basename(f)[:4]: i for i, f in enumerate(files)}

    chunks = []                      # (block, path, is_new, added)
    pres = {}                        # patch mode only: (block, path) -> pre-image lines, for the filter below
    if a.owners:
        # A CUT: every line the delivery adds, with the block the cut assigns it to.  There is no patch text and
        # therefore no pre-image -- the attribution itself says who introduced what, which is exactly the
        # property a cut has to have (and the reason this mode is the re-cut's acceptance instrument).
        if not a.tree:
            print("error: --owners needs --tree (the line numbers refer to a checkout)", file=sys.stderr)
            return 2
        TREE = a.tree
        chunks = read_owners(a.owners)
        order = {b: i for i, b in enumerate(sorted({c[0] for c in chunks}))}
    else:
        for f in files:
            block, items = parse_patch(f)
            for p, is_new, added in items:
                chunks.append((block, p, is_new, added))

    # THE FILTER (rewritten 2026-11-29, test-baseline correction 0b).
    #
    # The old filter subtracted every identifier that appeared on ANY patch's *context* line.  That is wrong in
    # one direction and it hid a whole class of inversion: a later block that MOVES a delivery definition shows
    # the name on its own context lines, so the name was declared "upstream" and every earlier block that used
    # it became invisible (measured: `host_experts_available_bytes`, 0009's, read by 0000;
    # `plan_gtt_expert_store`, 0015's, called from 0009).
    #
    # The right test is directional and needs no checkout: process the patches IN ORDER and, for each one, look
    # at its PRE-IMAGE first -- the context (` `) and removed (`-`) lines, i.e. text that existed before this
    # patch.  A column-0 definition seen there pre-exists; a `+` definition of a name that pre-exists is a MOVE
    # (of upstream's code, or of an earlier block's -- and then the earlier block already owns it), never an
    # introduction.  A `+` definition of a name nothing has shown before IS the introduction, and that block
    # owns it.
    global upstream_names, preexisting
    upstream_names = set()
    preexisting = set()

    global param_names
    param_names = set()
    for f in files:
        for line in open(f, encoding="utf-8", errors="replace"):
            if line.startswith("+") and not line.startswith("+++"):
                param_names.update(PARAM_RE.findall(Strip()(line[1:])))
    param_names -= set(PLATFORM_NOISE)

    created   = {}                   # header path -> block
    defines   = {}                   # NAME -> block
    symbols   = {}                   # name -> block
    fields    = {}                   # field -> block   (added inside a shared header)
    envs      = {}                   # VAR -> block
    opts      = {}                   # --opt -> block
    units = []                       # (block, path, is_new, pre_lines, post_lines)
    for f in files:
        block = os.path.basename(f)[:4]
        pre, post = [], []           # (path, line, is_new) for the pre-image / the added text
        cur = None
        for line in open(f, encoding="utf-8", errors="replace"):
            if line.startswith("+++ b/"):
                cur = line[6:].rstrip("\n")
                continue
            if line.startswith("--- a/"):
                continue
            if line.startswith("diff --git"):
                cur = None
                continue
            if cur is None:
                continue
            if line.startswith("+") and not line.startswith("+++"):
                post.append((cur, line[1:]))
            elif line.startswith("-") and not line.startswith("---"):
                pre.append(line[1:])
            elif line.startswith(" "):
                pre.append(line[1:])
                # unmodified upstream text only: the FIELD class asks "is this name used anywhere else in
                # the tree?", because a struct field shares its namespace with locals (measured: a delivery
                # field `n_slots` collided with an upstream local of the same name in three files)
                upstream_names.update(TOKEN_PRE.findall(line[1:]))
        units.append((block, None, None, pre, post))
    if a.owners:
        units = [(b, p, is_new, [], [(p, x) for x in post]) for b, p, is_new, post in chunks]

    for block, _, _, pre, post in units:
        # 1. the pre-image: every column-0 definition here existed BEFORE this patch
        for l in (Strip()(x) for x in pre):
            for rx in (DEFINE_RE, DEF_RE, FIELD_RE):
                m = rx.match(l)
                if m:
                    preexisting.add(m.group(1))
        # 2. the added text: the first block to add a definition of a name that never pre-existed OWNS it
        for cur, l in ((c, Strip()(x)) for c, x in post):
            m = DEFINE_RE.match(l)
            # a #define is a macro: upper-case by convention, so the SYMBOL classes' `isupper()` exclusion
            # does not apply.  Only the platform noise and the compiler-reserved `__` names are skipped --
            # registering these is what catches `GGML_SCHED_STAGE_SLOTS` and `PF_PASS_REPORT`.
            if m and m.group(1) not in PLATFORM_NOISE and not m.group(1).startswith("__"):
                defines.setdefault(m.group(1), block)
            m = DEF_RE.match(l)
            if m and delivery_name(m.group(1)):
                symbols.setdefault(m.group(1), block)
            m = FIELD_RE.match(l)
            if (m and delivery_name(m.group(1)) and m.group(1) not in upstream_names
                    and m.group(1) not in param_names
                    and cur.endswith((".h", ".cuh")) and field_shaped(l)):
                fields.setdefault(m.group(1), block)
            m = ENV_RE.search(l)
            # an ENV name is ALL-CAPS by convention, so the SYMBOL classes' `isupper()` exclusion (meant for
            # types) must not apply here -- with it the class registered NOTHING (measured 2026-11-29).
            if m and env_shaped(m.group(1)) and m.group(1) not in preexisting:
                envs.setdefault(m.group(1), block)
            m = OPT_RE.search(l)
            if m: opts.setdefault(m.group(1), block)
    for block, p, is_new, added in chunks:
        if is_new and p.endswith((".h", ".cuh", ".hpp")):
            created.setdefault(p, block)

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
        strip = Strip()          # comments are not uses (one state machine per patch, in line order)
        for l in added:
            raw = strip(l)
            l = raw
            m = INCLUDE_RE.match(l)
            if m:
                base = os.path.basename(m.group(1))
                if base in lh:
                    cf, cb = lh[base]
                    viol["HEADER"].append((block, p, m.group(1), cb))
            if not ln:
                continue
            # class-aware: a plain identifier use is a DEFINE/SYMBOL/FIELD use; an environment variable is only
            # used where an env accessor reads it, and an option only where its `--name` string appears.
            hits = []
            for tok in set(TOKEN.findall(strip_strings(raw))):
                hits.append(tok)
            hits.extend(ENV_RE.findall(raw))
            hits.extend(OPT_RE.findall(raw))
            for tok in set(hits):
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
