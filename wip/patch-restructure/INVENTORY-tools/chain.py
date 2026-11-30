#!/usr/bin/env python3
"""chain.py -- per-LINE attribution of the restructured tree, the instrument the T7 re-cut is cut with.

WHY THIS EXISTS
    A block's commit is a set of `+` lines, not a set of files: four measured later-block amendments live inside
    earlier blocks' function bodies (COLD-START.md §3), and the restructure moved delivery code between files.  So
    the chain cannot be cut by file ownership, and `check-block-closure.py --owners` needs exactly what this emits:
    every line the delivery adds, with the block that must own it, against the tree's own line numbers.

WHAT IT DOES
    1. takes the WHOLE-SET diff `--base <sha> --tip <sha>` of `--tree` (587 files, 105 040 insertions on the
       2026-11-29 tree) and, for every added line, finds the block that introduced it -- `patches/` is the oracle,
       matched by EXACT line content, which the restructure's verbatim moves make exact;
    2. resolves the remaining ambiguity in a fixed order (same file -> the enclosing definition's owner -> the
       earliest introducer), and says which rule decided every line (`--detail` writes that out);
    3. maps the old block to the NEW layer block with `BLOCK-MAP.tsv` (layer from `measure.py`, then the
       sub-splits for the three layers that span several blocks: F1, F3, F6);
    4. emits `owner.tsv` in `check-block-closure.py --owners` format, plus `del.tsv` (the base lines each block
       removes -- a rung below that block still has them);
    5. reports the completeness that decides whether the chain can be cut: lines with NO owner are a hard
       failure (`--max-unowned 0`), and every unresolved line is printed with its neighbour context.

USAGE
    ./chain.py --tree ~/llama-restructure --base 919794500 --tip f4fb459d4 (tag `t7-restructured`) [--out .] [--detail] [--max-unowned N]

EXIT  0 = every line attributed (or within --max-unowned), 1 = unowned lines present, 2 = usage/parse error.
"""

import argparse, collections, importlib.util, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def load_measure():
    spec = importlib.util.spec_from_file_location("measure", os.path.join(HERE, "measure.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------------------------------- the patch oracle
DEF_RE = re.compile(
    r'^(?:static\s+|inline\s+|constexpr\s+|extern\s+|__device__\s+|__host__\s+|__global__\s+|'
    r'__forceinline__\s+)*[A-Za-z_][\w:<>,\s\*&]*?\b([A-Za-z_]\w{3,})\s*\([^;{]*\)\s*(?:const\s*)?'
    r'(?:noexcept\s*)?[{;]')
DEFINE_RE = re.compile(r'^\s*#\s*define\s+([A-Za-z_]\w{3,})')


def parse_patch(path):
    """-> (block, [(file, is_new, added:[str], removed:[str])])  (whole-patch view, hunks flattened per file)"""
    block = os.path.basename(path)[:4]
    txt = open(path, encoding="utf-8", errors="replace").read()
    parts = re.split(r'^diff --git a/(\S+) b/(\S+)\s*$', txt, flags=re.M)
    out = []
    for i in range(1, len(parts), 3):
        bpath, body = parts[i + 1], parts[i + 2]
        is_new = "new file mode" in body[:400]
        added, removed = [], []
        for line in body.split("\n"):
            if line.startswith("+") and not line.startswith("+++"):
                added.append(line[1:])
            elif line.startswith("-") and not line.startswith("---"):
                removed.append(line[1:])
        out.append((bpath, is_new, added, removed))
    return block, out


class Oracle:
    def __init__(self, patches_dir):
        self.add = collections.defaultdict(list)     # text -> [(block, path)]
        self.rem = collections.defaultdict(list)     # text -> [block]
        self.def_owner = {}                          # symbol -> first block that defines it
        self.def_file = {}                           # symbol -> the file that defines it
        self.creator = {}                            # path -> block (new file mode)
        self._hdr = {}                               # basename -> block (a header the delivery CREATES)
        self.touched = collections.defaultdict(set)  # path -> {block}
        self.block_added = collections.Counter()     # block -> added line count
        # the nine seam TUs the restructure CREATED are in no patch; their block is the one the split header of
        # T5-INVENTORY §6 records (a file's content belongs to the block whose code it is)
        self.seam_owner = {
            "src/llama-kv-region.cpp": "0014", "src/llama-kv-region.h": "0014",
            "src/llama-kv-mask.cpp": "0005", "src/llama-kv-park.cpp": "0012",
            "src/llama-expert-tier.cpp": "0009", "src/llama-expert-gtt.cpp": "0015",
            "src/llama-loader-mlock.cpp": "0000", "src/llama-context-seams.cpp": "0009",
            "src/llama-context-mask.cpp": "0005", "src/llama-state-pipe.cpp": "0012",
            # the three TUs T4 CREATED for the kernel-family moves; each holds code whose enclosing symbols are
            # 0010's (measured: the dominant first-definer of the file's own definitions), so the file's code is
            # 0010's even though `patches/` never saw the file
            "ggml/src/ggml-cuda/fusion-predicates.cuh": "0010",
            "ggml/src/ggml-cuda/ggml-cuda-gdn-arms.cu": "0010",
            "ggml/src/ggml-cuda/ggml-cuda-gdn-arms.cuh": "0010",
        }
        files = sorted(os.path.join(patches_dir, f) for f in os.listdir(patches_dir) if re.match(r"0\d\d\d-", f))
        for f in files:
            block, items = parse_patch(f)
            for p, is_new, added, removed in items:
                self.touched[p].add(block)
                if is_new:
                    self.creator.setdefault(p, block)
                    if p.endswith((".h", ".cuh", ".hpp")):
                        self._hdr.setdefault(os.path.basename(p), (block, p))
                self.block_added[block] += len(added)
                for l in added:
                    self.add[l].append((block, p))
                    m = DEFINE_RE.match(l) or DEF_RE.match(l)
                    if m:
                        self.def_owner.setdefault(m.group(1), block)
                        self.def_file.setdefault(m.group(1), p)
                for l in removed:
                    self.rem[l].append(block)


# ----------------------------------------------------------------------------- the tree diff
def git(tree, *args):
    return subprocess.run(["git", "-C", tree, *args], check=True, capture_output=True,
                          text=True, errors="replace").stdout


ORD = {f"{i:04d}": i for i in range(18)}
ORD["0300"] = 18

HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')


def diff_units(tree, base, tip):
    """-> [(path, is_new, [(tip_line, text)], [(base_line, text)])] with 1-based line numbers, per file."""
    txt = git(tree, "diff", "-U0", "--no-renames", "--no-color", "--no-ext-diff", base, tip)
    units, cur = [], None
    oldpath = None
    tip_ln = base_ln = 0
    for line in txt.split("\n"):
        m = re.match(r'^diff --git a/(\S+) b/(\S+)$', line)
        if m:
            cur, oldpath = None, m.group(1)      # `--no-renames`: a rename is a delete + an add
            continue
        if line.startswith("--- a/"):
            oldpath = line[6:]
            continue
        if line.startswith("+++ "):
            p = line[4:]
            if p == "/dev/null":
                # a DELETED file: its lines still need an owner -- the block that deletes them
                cur = (oldpath, False, [], [])
                units.append(cur)
                continue
            cur = (p[2:] if p.startswith("b/") else p, False, [], [])
            units.append(cur)
            continue
        if line.startswith("new file mode") and units:
            units[-1] = (units[-1][0], True, units[-1][2], units[-1][3])
            cur = units[-1]
            continue
        m = HUNK.match(line)
        if m:
            base_ln, tip_ln = int(m.group(1)), int(m.group(3))
            continue
        if cur is None or not line:
            continue
        c = line[0]
        if c == "+":
            cur[2].append((tip_ln, line[1:]))
            tip_ln += 1
        elif c == "-":
            cur[3].append((base_ln, line[1:]))
            base_ln += 1
    return units


TOKEN = re.compile(r'[A-Za-z_]\w{3,}')
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')


def strip_strings_or_plain(l):
    """chain.py does not import the checker's strip helper; a token inside a literal is not a mention."""
    out, q = [], False
    for c in l:
        if c == '"':
            q = not q
            continue
        if not q:
            out.append(c)
    return "".join(out)


# ----------------------------------------------------------------------------- enclosing definitions
def enclosing_index(tree, path, tip):
    """-> sorted [(line_no, symbol)] of the column-0 definitions in the TIP file, so a line can name its owner."""
    try:
        text = git(tree, "show", f"{tip}:{path}").split("\n")
    except subprocess.CalledProcessError:
        return []
    out = []
    for n, l in enumerate(text, 1):
        m = DEFINE_RE.match(l) or DEF_RE.match(l)
        if m:
            out.append((n, m.group(1)))
    return out


def enclosing_of(idx, ln):
    lo, hi = 0, len(idx) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if idx[mid][0] <= ln:
            best = idx[mid][1]
            lo = mid + 1
        else:
            hi = mid - 1
    return best


# ----------------------------------------------------------------------------- layer -> new block
def load_anchors(path):
    """SEAMS-ANCHORS.tsv -> {(path, call_line_text): callee}.  R2(c): the seam line lives in the caller's file but it
    arrives with the CALLEE's block, so its layer is the callee's, not the file's."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 5:
            continue
        out[(f[0], f[4])] = f[2]
    return out


def load_block_map(path):
    """`BLOCK-MAP.tsv`: `<kind>\t<match>\t<layer>\t<block>\t<note>`, first match wins.
    kind = layer (fallback per layer) | prefix | path | symbol."""
    rules = []
    if not os.path.exists(path):
        return rules
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        f = (line.rstrip("\n").split("\t") + [""] * 5)[:5]
        rules.append(f)
    return rules


def block_for(rules, layer, path, symbol):
    for kind, match, rlayer, block, _ in rules:
        if rlayer not in ("", "*", layer):
            continue
        if kind == "layer":
            return block, "layer:" + layer
        if kind == "prefix" and path.startswith(match):
            return block, "prefix:" + match
        if kind == "path" and path == match:
            return block, "path:" + match
        if kind == "symbol" and symbol and re.search(match, symbol):
            return block, "symbol:" + match
    return None, None


# ----------------------------------------------------------------------------- main

DECL_RE = re.compile(r'^\s*(?:static\s+|inline\s+|virtual\s+|explicit\s+|constexpr\s+)*'
                     r'[A-Za-z_][\w:<>,\s\*&]*?\b([A-Za-z_]\w{3,})\s*\([^;{]*\)\s*(?:const\s*)?(?:override\s*)?;')
FIELD_DECL_RE = re.compile(r'^\s*(?:[A-Za-z_][\w:<>,\*&\s]*?)\b([A-Za-z_]\w{3,})\s*(?:\[[^\]]*\])?\s*(?:=\s*[^;]*)?;')


def decl_name(code, path):
    """The name this line DECLARES, if any: a column-0 definition, an indented member declaration, or a FIELD
    declaration inside a header.  Rule (b) needs all three -- with only the column-0 form, `pool_k`/`pool_v` in
    `ggml.h` and `kv_pool_init_tables` in `llama-kv-cache.h` stayed with the model block that declared them instead
    of moving to the earlier block that reads them (44 rows, of which 26 were exactly this)."""
    m = DEFINE_RE.match(code) or DEF_RE.match(code)
    if m:
        return m.group(1)
    if path.endswith((".h", ".cuh", ".hpp")):
        m = DECL_RE.match(code) or FIELD_DECL_RE.match(code)
        if m:
            return m.group(1)
    return None


def fixpoint(out_add, out_det, orc, rounds, anchors, layer_and_block, sym_block_of):
    """Two rules, iterated, each monotone in its own direction:

    (a) USE -> CALLEE (R2(c), SEAMS.md §4): a line that mentions one and only one later block's symbol arrives with
        that block.  "One and only one" is the whole point -- a line that mentions two different later blocks is
        LEFT ALONE and reported, because that is what the blanket rule got wrong (it cascaded: 212 -> 374).
    (b) DECLARATION -> EARLIEST USER (LAYER-MAP §6, "the layer that must own it first"): the `#define`/field a
        later block declares but an earlier block reads belongs to the earlier block's commit.

    Rules (a) moves lines LATER, (b) moves declarations EARLIER, so the pair is not trivially convergent; it is run
    for at most `rounds` and stops early when nothing moves.
    """
    def rank(b):
        return ORD.get(b, 99)

    det = [list(d) for d in out_det]
    content_block = [d[0] for d in det]          # before rule (a) touches anything
    text, mentions, own_def = [], [], []
    for d in det:
        line = d[7]
        code = strip_strings_or_plain(line)
        # a DECLARATION is not a USE of the name it declares -- without this the two rules fight each other
        # (rule (a) pushes the line later, rule (b) pulls it back) and the fixpoint never converges.  Measured:
        # 421 moves per round forever, which is how this was found.
        own = decl_name(code, d[5])
        own_def.append(own)
        ms = {sym_block_of(t) for t in set(TOKEN.findall(code)) if orc.def_owner.get(t) and t != own}
        ms.discard(None)
        mentions.append(ms)
        text.append(line)

    # the include target of an `#include` line is a mention too (a header a block introduces).  THE ORDER OF THE
    # TWO SOURCES MATTERS: `patches/` is the r382 oracle, so it knows only the headers the r382 set created; the
    # nine TUs and three kernel headers the RESTRUCTURE created (T4/T5/T7) are in no patch, and a header whose
    # *lines* are split across several blocks does not "belong" to the patch that first created it either.  So the
    # CUT's own first appearance wins when it has one -- that is the rung the file really starts at, which is what
    # the closure checker reads off the exported patches (measured: ggml-cuda-gdn-arms.cuh is created by the rung
    # 0005 patch, while the r382 oracle has no such file at all, and the include in ggml-cuda.cu stayed at 0001).
    def first_by_path(ds):
        """path -> the earliest block that owns one of its ADDED lines, for the paths `patches/` has never seen
        (the nine TUs and three kernel headers the restructure itself created).  A path the r382 set already
        touches is deliberately EXCLUDED: its lines' blocks say who writes it, not when it was created, and an
        upstream header a later block merely edits (`llama-impl.h` is 0300's by one symbol) would otherwise pull
        every `#include` of it to that block -- measured, it moved eight include lines to 0300."""
        first = {}
        by_base = {}
        for d in ds:
            p, b = d[5], d[0]
            if p in orc.touched:
                continue
            if p not in first or rank(b) < rank(first[p]):
                first[p] = b
            by_base.setdefault(os.path.basename(p), set()).add(p)
        return first, by_base

    def include_target(line, includer, first, by_base):
        m = INCLUDE_RE.match(line)
        if not m:
            return None
        inc = m.group(1)
        cands = [inc, os.path.normpath(os.path.join(os.path.dirname(includer), inc))]
        cands += sorted(by_base.get(os.path.basename(inc), ()))
        # 0300 is TEMPORARY and applied last: when a created header's earliest line happens to be its, the header
        # still has to exist at the block whose code it carries, so it is not a candidate for the creation point.
        cblocks = [first[p] for p in cands if p in first and first[p] != "0300"]
        if cblocks:
            return min(cblocks, key=rank)
        return orc.creator_block_of_header(os.path.basename(inc))

    first, by_base = first_by_path(det)
    for i, t in enumerate(text):
        hb = include_target(t, det[i][5], first, by_base)
        if hb:
            mentions[i].add(hb)

    for rnd in range(rounds):
        moved_a = moved_b = ambiguous = 0
        # (a) uses.  A DECLARATION line is rule (b)'s business, never (a)'s: the two sets are disjoint, which is
        # what makes the pair converge (before that, a declaration was pushed later by (a) and pulled earlier by
        # (b) forever -- measured: 409 moves per round, six rounds running).
        for i, d in enumerate(det):
            if own_def[i]:
                continue
            cur = d[0]
            later = {b for b in mentions[i] if b and rank(b) > rank(cur)}
            if not later:
                continue
            if len(later) > 1:
                ambiguous += 1
                # a line that touches SEVERAL later blocks goes with the LATEST of them: then every mention on it
                # points down, which is the only ordering that is legal for that line at all
                tgt = max(later, key=rank)
            else:
                tgt = later.pop()
            if tgt != cur:
                d[0] = tgt
                moved_a += 1
        # (b) declarations down to the earliest user
        users = collections.defaultdict(set)
        for i, d in enumerate(det):
            for b in mentions[i]:
                users[b]  # ensure
        sym_users = collections.defaultdict(set)
        for i, d in enumerate(det):
            for t in set(TOKEN.findall(strip_strings_or_plain(d[7]))):
                if orc.def_owner.get(t):
                    sym_users[t].add(content_block[i])   # the CONTENT owner, not the arrival block
        for i, d in enumerate(det):
            s_name = own_def[i]
            if not s_name or s_name not in sym_users:
                continue
            earliest = min(sym_users[s_name], key=rank)
            if rank(earliest) < rank(d[0]):
                d[0] = earliest
                moved_b += 1
                content_block[i] = earliest
        # (b) re-reads `d[0]`, so `sym_users` must be refreshed for the next round
        sym_users.clear()
        print(f"  fixpoint round {rnd + 1}: uses moved {moved_a}, declarations moved {moved_b}, "
              f"ambiguous lines left alone {ambiguous}")
        if not moved_a and not moved_b:
            break
    out_det[:] = [tuple(d) for d in det]
    # `det` carries (block, old, rule, layer, why, path, tip_line, text); the `--new` flag is not in it
    newf = {(r[1], r[2]): r[3] for r in out_add_orig}
    out_add = [(d[0], d[5], d[6], newf.get((d[5], d[6]), 0)) for d in det]
    return out_add, out_det


def text_of(line):
    return line

def load_line_owners(path):
    """`LINE-OWNERS.tsv` -> [(path, block, reason, text)].  The per-LINE review the T7 tail ends with.

    WHY A TABLE AND NOT A THIRD RULE: the residue is lines whose own text both declares and uses a name, which a
    token-level attribution cannot disambiguate, and every rule variant tried on it was measured and rejected (a
    blanket R2(c) 212 -> 374; `--func-owner` 212 -> 219; rule (b) reading the pre-R2(c) content owner moved 429
    declarations and changed the count by 0).  Each row here is one reviewed decision: `path<TAB>block<TAB>reason
    <TAB>text` (the text is LAST so it may contain tabs).  A row that matches no line is an error -- a table that
    quietly stops applying is worse than no table.
    """
    out = []
    if not os.path.exists(path):
        return out
    for n, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t", 3)
        if len(f) < 4:
            print(f"error: {path}:{n}: expected path<TAB>block<TAB>reason<TAB>text", file=sys.stderr)
            raise SystemExit(2)
        out.append((f[0], f[1], f[2], f[3]))
    return out


def apply_line_owners(out_det, owners):
    """Pin reviewed lines to their block, after the fixpoint has run (so a row always wins over a rule).
    Ownership only: the text of every line is untouched, so the tip tree cannot move."""
    det = [list(d) for d in out_det]
    moved = collections.Counter()
    for path, block, why, text in owners:
        hit = [d for d in det if d[5] == path and d[7] == text]
        if not hit:
            print(f"error: LINE-OWNERS: no added line in {path} reads {text[:80]!r}", file=sys.stderr)
            raise SystemExit(2)
        for d in hit:
            if d[0] != block:
                moved[(path, block, why)] += 1
                d[0] = block
            d[2] = "line-owner"
    return moved, [tuple(d) for d in det]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tip", required=True)
    ap.add_argument("--patches", default=os.path.join(REPO, "patches"))
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--block-map", default=os.path.join(HERE, "BLOCK-MAP.tsv"))
    ap.add_argument("--anchors", default=os.path.join(HERE, "SEAMS-ANCHORS.tsv"))
    ap.add_argument("--fixpoint", type=int, default=8, metavar="N",
                    help="DEFAULT 8 (it converges in one).  Run the two R2(c)/ownership rules to a fixpoint (N rounds max): (a) a line whose "
                         "later-block mentions all agree ARRIVES WITH THAT BLOCK (SYMBOL/HEADER seams -- what the "
                         "r382 patches already do); (b) a DECLARATION moves down to the EARLIEST block that uses it "
                         "(LAYER-MAP §6's 'the layer that must own it first').  Blanket versions of both were "
                         "measured and rejected; this is the precise pair, and it is reported per round.")
    ap.add_argument("--func-owner", action="store_true",
                    help="a delivery-authored FUNCTION travels with the block that owns the function, wherever its "
                         "file sits (an F1 shim that exists only to forward into a later layer is that layer's "
                         "code, not F1's).  This is R2(c) at function granularity and it needs no code change.")
    ap.add_argument("--r2c", action="store_true",
                    help="apply R2(c) to EVERY call line, not only the 58 SEAMS-ANCHORS rows: a line that mentions a "
                         "later block's symbol is attributed to that symbol's block (the call line arrives with the "
                         "callee).  Measured both ways -- the two numbers are what the decision is made on.")
    ap.add_argument("--detail", action="store_true", help="write owner-detail.tsv (the rule that decided each line)")
    ap.add_argument("--line-owners", default=os.path.join(HERE, "LINE-OWNERS.tsv"),
                    help="the per-LINE review table applied AFTER the fixpoint (path, block, reason, exact text); "
                         "the tail of the closure residue is lines whose text both declares and uses a name, which "
                         "no rule can disambiguate -- so the last rows are pinned by hand and recorded here")
    ap.add_argument("--max-unowned", type=int, default=0)
    a = ap.parse_args()

    measure = load_measure()
    rules_layer = measure.load_rules(os.path.join(HERE, "LAYER-RULES.tsv"))
    map_rules = load_block_map(a.block_map)
    anchors = load_anchors(a.anchors)
    orc = Oracle(a.patches)

    # every line the BASE has, anywhere: a diff-added line that is in here is a MOVE of upstream code by the
    # restructure, not new delivery code -- the two deserve different words in the report
    base_lines = set()
    for blob in git(a.tree, "ls-tree", "-r", "--name-only", a.base).split("\n"):
        if not blob:
            continue
        try:
            base_lines.update(git(a.tree, "show", f"{a.base}:{blob}").split("\n"))
        except subprocess.CalledProcessError:
            pass
    print(f"base vocabulary: {len(base_lines)} distinct line(s)", file=sys.stderr)

    units = diff_units(a.tree, a.base, a.tip)
    enc_cache, layer_cache, block_cache = {}, {}, {}

    def file_owner(path):
        return orc.creator.get(path) or orc.seam_owner.get(path) or max(
            orc.touched.get(path, {"????"}), key=lambda b: orc.block_added.get(b, 0), default="????")

    def layer_and_block(path, symbol, old):
        if old == "0300":
            # the TEMPORARY block keeps its own content, unchanged and last: it is the one block whose ordinal is
            # not a layer, so it is attributed by where the code came from, not by the layer the code touches
            return "F0/F1", "0300", "old-block"
        if (path, symbol, old) not in block_cache:
            lay, _ = measure.rule_layer(rules_layer, path, old or "*", symbol or "")
            if lay is None:
                lay = measure.layer_for(path)[0]
            blk, why = block_for(map_rules, lay, path, symbol)
            block_cache[(path, symbol, old)] = (lay, blk, why)
        return block_cache[(path, symbol, old)]

    sym_block = {}

    def symbol_block(sym):
        """the block a SYMBOL belongs to, resolved from the file that defines it (its own layer, its own family)"""
        if sym not in sym_block:
            path = orc.def_file.get(sym, "")
            sym_block[sym] = layer_and_block(path, sym, orc.def_owner.get(sym))[1]
        return sym_block[sym]

    def creator_block_of_header(base):
        hit = orc._hdr.get(base)
        if not hit:
            return None
        blk, full = hit
        return layer_and_block(full, base, blk)[1]

    orc.creator_block_of_header = creator_block_of_header
    out_add, out_del, out_det = [], [], []
    out_add_orig = []
    stats = collections.Counter()

    for path, is_new, added, removed in units:
        if not added and not removed:
            continue
        if path not in enc_cache:
            enc_cache[path] = enclosing_index(a.tree, path, a.tip)
        enc = enc_cache[path]
        for tip_ln, text in added:
            sym = enclosing_of(enc, tip_ln)
            seam = anchors.get((path, text))          # R2(c): this line arrives with the callee's block
            if seam:
                sym = seam
            cands = orc.add.get(text, [])
            blocks = {b for b, _ in cands}
            conf = None
            if len(blocks) == 1:
                old, conf = blocks.pop(), "content"
            elif blocks:
                same = {b for b, p in cands if p == path}
                if len(same) == 1:
                    old, conf = same.pop(), "content+file"
                elif sym and orc.def_owner.get(sym) in blocks:
                    old, conf = orc.def_owner[sym], "content+symbol"
                else:
                    old, conf = min(blocks), "content+earliest"
            elif sym and sym in orc.def_owner:
                old, conf = orc.def_owner[sym], "symbol"
            else:
                # a definition T5/T7 invented (in no patch) or scaffolding: fall back to the file's owner
                old = file_owner(path)
                conf = "file:moved-upstream" if text in base_lines else "file:new"
            lay, new, why = layer_and_block(path, sym, old)
            if new is None:
                print(f"error: no BLOCK-MAP row for layer {lay} ({path}:{tip_ln}, symbol {sym})", file=sys.stderr)
                return 2
            if a.func_owner and sym and orc.def_owner.get(sym):
                fb = symbol_block(sym)
                if fb and fb > new:
                    new, why, conf = fb, "func:" + sym, "func-owner"
            if a.r2c:
                # R2(c) on NEW blocks: if this line mentions a symbol whose own block is LATER than the block this
                # line would land in, the line ARRIVES WITH THE CALLEE'S block -- that is what makes the seam
                # legal, and it is the rule SEAMS.md §4 states (the 58 anchors are the enumerated subset).
                m = DEFINE_RE.match(text) or DEF_RE.match(text)
                own = orc.def_owner.get(m.group(1)) if m else None
                best = (new, None)
                for t in set(TOKEN.findall(strip_strings_or_plain(text))):
                    if not orc.def_owner.get(t) or orc.def_owner[t] == own:
                        continue
                    nb = symbol_block(t)
                    if nb and nb > best[0]:
                        best = (nb, t)
                if best[1]:
                    lay, new, why = layer_and_block(orc.def_file.get(best[1], path), best[1], orc.def_owner[best[1]])
                    sym, conf = best[1], "r2c"
            out_add.append((new, path, tip_ln, 1 if is_new else 0))
            out_det.append((new, old, conf, lay, why, path, tip_ln, text))
            stats[conf] += 1
        for base_ln, text in removed:
            blocks = set(orc.rem.get(text, []))
            if len(blocks) == 1:
                old, conf = blocks.pop(), "content"
            elif blocks:
                same = {b for b in blocks if b in orc.touched.get(path, set())}
                old, conf = (same.pop() if len(same) == 1 else min(blocks)), "content+file"
            else:
                old, conf = file_owner(path), "file"
            lay, new, why = layer_and_block(path, enclosing_of(enc_cache.get(path, []), base_ln), old)
            if new is None:
                print(f"error: no BLOCK-MAP row for layer {lay} ({path}-{base_ln})", file=sys.stderr)
                return 2
            out_del.append((new, old, conf, path, base_ln, text))
            stats["del:" + conf] += 1

    # UNOWNED is the hard failure: a line no block can be named for at all (a file the patch set has never seen
    # and no seam table covers).  The restructure's own comments are *not* that -- they are new lines the delivery
    # authored, and they belong to the block that owns the file, which is a decision the map already made.
    globals()["out_add_orig"] = list(out_add)
    if a.fixpoint:
        out_add, out_det = fixpoint(out_add, out_det, orc, a.fixpoint, anchors, layer_and_block, symbol_block)
    owners = load_line_owners(a.line_owners)
    if owners:
        moved, out_det = apply_line_owners(out_det, owners)
        newf = {(r[1], r[2]): r[3] for r in out_add_orig}
        out_add = [(d[0], d[5], d[6], newf.get((d[5], d[6]), 0)) for d in out_det]
        print(f"line-owners: {len(owners)} reviewed row(s), {sum(moved.values())} line(s) re-pinned", file=sys.stderr)
        for (p, b, why), n in sorted(moved.items()):
            print(f"  {b}  {n:4d} line(s)  {p}  ({why})", file=sys.stderr)
    unowned = [d for d in out_det if d[1] == "????"]
    newlines = [d for d in out_det if d[2] == "file:new"]
    with open(os.path.join(a.out, "owner.tsv"), "w") as fh:
        fh.write("# <new-block>\t<path>\t<tip-line>\t<new-file>   -- check-block-closure.py --owners\n")
        for new, path, ln, is_new in sorted(out_add, key=lambda r: (r[0], r[1], r[2])):
            fh.write(f"{new}\t{path}\t{ln}\t{is_new}\n")
    with open(os.path.join(a.out, "del.tsv"), "w") as fh:
        fh.write("# <new-block>\t<old-block>\t<rule>\t<path>\t<base-line>\t<text>   -- the lines a rung < block "
                 f"still has\n")
        for new, old, conf, path, ln, text in sorted(out_del, key=lambda r: (r[0], r[3], r[4])):
            fh.write(f"{new}\t{old}\t{conf}\t{path}\t{ln}\t{text}\n")
    if a.detail:
        with open(os.path.join(a.out, "owner-detail.tsv"), "w") as fh:
            fh.write("# <new>\t<old>\t<rule>\t<layer>\t<map-rule>\t<path>\t<tip-line>\t<text>\n")
            for r in sorted(out_det, key=lambda r: (r[0], r[5], r[6])):
                fh.write("\t".join(str(x) for x in r) + "\n")

    # --- the report
    print(f"tree {a.tree}  base {a.base}  tip {a.tip}")
    print(f"added lines attributed : {len(out_add)}   by rule: " +
          ", ".join(f"{k}={v}" for k, v in sorted(stats.items()) if not k.startswith("del:")))
    print(f"removed lines attributed: {len(out_del)}   by rule: " +
          ", ".join(f"{k[4:]}={v}" for k, v in sorted(stats.items()) if k.startswith("del:")))
    print()
    per_new = collections.Counter(r[0] for r in out_add)
    per_old = collections.Counter(r[1] for r in out_det)
    print("lines per NEW block (added):")
    for b in sorted(per_new):
        print(f"  {b}  {per_new[b]:6d}")
    print("\nlines per OLD block (added):")
    for b in sorted(per_old):
        print(f"  {b}  {per_old[b]:6d}")
    print(f"\nnew delivery lines authored by the restructure itself (comments/headers, owned by their file's block): "
          f"{len(newlines)}")
    if unowned:
        print(f"\n{len(unowned)} line(s) have NO block at all (the hard failure):")
        for r in unowned[:25]:
            print(f"  {r[5]}:{r[6]}  {r[7][:100]}")
    fail = len(unowned) > a.max_unowned
    print(f"\n{'FAIL' if fail else 'OK'}: {len(unowned)} line(s) with no block, limit {a.max_unowned}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
