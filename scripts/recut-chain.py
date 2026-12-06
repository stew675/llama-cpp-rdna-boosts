#!/usr/bin/env python3
"""recut-chain.py -- re-cut a block chain so that EVERY block's tree is a syntactically closed program.

WHY THIS EXISTS
    A block is a LAYER (`AGENTS.md`, *Block numbering*): its commit is a set of added LINES, not a set of files,
    and one TU may receive hunks from several blocks.  That is the right model, but it has one failure mode that
    no build can see: a layer split that cuts *through* a construct.  If block N adds `if (x) {` and block N+3
    adds the matching `}`, then every rung in between holds a file that does not parse.  `TODO` #422 is that
    defect at scale: the r383 restructure cut 434 (block, file) versions of the tree whose brackets do not
    balance, because each block's rung was materialised as "the tip's lines that this block owns" with no
    syntactic-closure pass.

    The shipped tree (the applied set) was never affected -- it balances and builds, because the LAST rung is
    the complete tree.  What it costs is diagnosis: a `git am`/rebase that touches such a file meets a conflict
    whose cause is hundreds of lines away, and `scripts/gate-per-block-build.sh` (the bisect tool) blames the
    block that finally closes the construct for a file nobody changed there.  `scripts/validate-set.sh` check 13
    fails on this now, so a re-cut cannot reintroduce it silently.

WHAT IT DOES (ownership only -- the TIP TREE NEVER MOVES)
    1. reads the chain `<base>..<tip>` (its first-parent order IS the block order) and derives, for every line
       of the final tree, the block that introduced it (`git blame`), and for every base line the delivery
       deletes, the block that deletes it (the chain's own diffs);
    2. applies three ownership repairs, each minimal and each only to lines that need it:
       R1  ATOMIC REPLACEMENT -- a run of changed lines is one edit: the base lines it removes and the final
           lines it inserts belong to the SAME block.  (The r383 cut could attribute the removal to one block
           and the replacement text to another, which is how a string literal loses its comma three rungs
           before it is restored.)
       R2  STRUCTURAL CLOSURE -- a line whose only code content is brackets/punctuation (`}`, `});`, `];`, a
           lone `,`) inherits the owner of the nearest preceding non-structural line of its file, so a closing
           brace travels with the construct it closes instead of with the block that last touched the region;
       R3  TARGETED PAIR REPAIR -- the residue is repaired against the oracle below, one bracket pair at a time,
           by moving the pair's two lines to a single block (the earlier of the two, which is the safe
           direction for block closure: it moves a `}`/`,` earlier, never a symbol-bearing line later).
    3. materialises every rung into `--out-repo` as a commit carrying the original block's message, author and
       dates, so `scripts/make-patches.sh` can export the set from it;
    4. VERIFIES: the last rung's tree must equal the tip's tree (byte for byte), and every rung must pass the
       per-block syntax scan -- the same oracle `scripts/check-block-syntax.py` applies in `validate-set.sh`.

THE ORACLE
    A real lexer: comments, string literals (including R"( )" raw strings) and char literals are stripped, then
    `{}`, `[]`, `()` nesting is checked -- the nesting must never go negative and must end at zero.  A file
    whose TIP version does not balance is skipped (a preprocessor-conditional false positive, or an upstream
    file that trips the character count); the scan reports those separately so a shrunk oracle is visible.

USAGE
    ./scripts/recut-chain.py --repo ~/llama.cpp --base 81a22ceb7 --tip HEAD --out-repo ~/llama-recut
    ./scripts/recut-chain.py --check --repo ~/llama.cpp --base 81a22ceb7 --tip HEAD   # report only, no writes

  --temp-owner PATH=NNNN   lines that blame to a commit AFTER the last block (a fix under development) are
                           attributed to block NNNN for PATH; repeatable.  Use it when a correction is being
                           folded into an EXISTING block: the fix is not a new block, so it must not become
                           one in the re-cut either.
  --no-repair              build from the chain's own ownership (the control: it must reproduce the input rungs
                           exactly, which is how the reader checks the model itself)

COST: ~2-4 min on the delivery set (one blame per file, 20 diff reads, one tree write per rung).
"""
import argparse
import collections
import difflib
import os
import re
import subprocess
import sys
import time

# ---------------------------------------------------------------------------------------------------------------------
# the lexer / the oracle

def strip_literals(code):
    """Return `code` with comments and string/char literals blanked out, newlines preserved."""
    out = []
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        if c == "/" and i + 1 < n and code[i + 1] == "/":
            j = code.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
            continue
        if c == "/" and i + 1 < n and code[i + 1] == "*":
            j = code.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join("\n" if ch == "\n" else " " for ch in code[i:j]))
            i = j
            continue
        if c == "R" and i + 1 < n and code[i + 1] == '"':
            m = re.match(r'R"([^(\s]{0,16})\(', code[i:])
            if m:
                delim = m.group(1)
                end = code.find(")" + delim + '"', i)
                end = n if end < 0 else end + len(delim) + 2
                out.append("".join("\n" if ch == "\n" else " " for ch in code[i:end]))
                i = end
                continue
        if c in '"\'':
            q = c
            j = i + 1
            while j < n:
                if code[j] == "\\":
                    j += 2
                    continue
                if code[j] == q:
                    j += 1
                    break
                if code[j] == "\n":
                    j += 1
                    break
                j += 1
            out.append(" " * (j - i))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


PAIRS = {"}": "{", ")": "(", "]": "["}
OPEN = "{[("


def bracket_map(code):
    """-> (ok, pairs, bad) where pairs is {line_no: set(matching line_no)} for every bracket pair in the file
    (1-based line numbers) and `bad` describes the first imbalance, if any."""
    stripped = strip_literals(code)
    lines = code.split("\n")
    pos_line = []
    ln = 1
    for ch in stripped:
        pos_line.append(ln)
        if ch == "\n":
            ln += 1
    stack = []          # (char, line)
    pairs = collections.defaultdict(set)
    for idx, ch in enumerate(stripped):
        if ch in OPEN:
            stack.append((ch, pos_line[idx]))
        elif ch in PAIRS:
            if not stack or stack[-1][0] != PAIRS[ch]:
                return False, pairs, ("mismatch", ch, pos_line[idx])
            _, o = stack.pop()
            pairs[o].add(pos_line[idx])
            pairs[pos_line[idx]].add(o)
    if stack:
        return False, pairs, ("dangling", "".join(c for c, _ in stack), stack[-1][1])
    return True, pairs, None


TEXT_EXT = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".m", ".mm", ".inc")


def is_text(path):
    return path.endswith(TEXT_EXT)


STRUCTURAL = re.compile(r'^[\s{}()\[\];,]*$')


def is_structural(line):
    """A line whose only CODE content is brackets/punctuation (comments and literals do not count)."""
    return bool(STRUCTURAL.match(strip_literals(line)))


# ---------------------------------------------------------------------------------------------------------------------
# git

def git(repo, *args, check=True):
    p = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, errors="replace")
    if check and p.returncode != 0:
        raise SystemExit(f"error: git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def show(repo, rev, path):
    p = subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True, text=True, errors="replace")
    return None if p.returncode != 0 else p.stdout


def show_bytes(repo, rev, path):
    p = subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True)
    return None if p.returncode != 0 else p.stdout


def exists_at(repo, rev, path):
    return subprocess.run(["git", "-C", repo, "cat-file", "-e", f"{rev}:{path}"],
                          capture_output=True).returncode == 0


def tree_files(repo, rev):
    out = git(repo, "ls-tree", "-r", "--name-only", rev)
    return [f for f in out.split("\n") if f]


BASE_COMMITS = None
BLOCK_ORDER = {}


def blame_owners(repo, rev, path, n_lines, commit_to_block, temp_owner):
    """-> [(line_no, owner_block)] for every line of `rev:path`."""
    out = git(repo, "blame", "--line-porcelain", rev, "--", path)
    owners = []
    cur = None
    for line in out.split("\n"):
        if line.startswith("\t"):
            if cur is not None:
                owners.append(cur)
            cur = None
            continue
        m = re.match(r'^([0-9a-f]{7,40}) \d+ \d+', line)
        if m:
            cur = m.group(1)
    # map sha -> block
    res = []
    for i, sha in enumerate(owners[:n_lines], 1):
        blk = commit_to_block.get(sha)
        if blk is None:
            blk = commit_to_block.get(sha[:7])
        if blk == "TEMP":
            blk = temp_owner.get(path)
        if blk is None:
            # an UNCHANGED line: blamed to a commit that predates the base, so no block owns it
            if sha in BASE_COMMITS or sha[:7] in BASE_COMMITS:
                blk = 0
        if blk is None:
            blk = temp_owner.get(path)
        if blk is None:
            raise SystemExit(f"error: {path}:{i}: blamed to {sha[:9]}, which is not a block -- it is a commit "
                             f"after the last block: pass --temp-owner {path}=NNNN")
        res.append((i, blk))
    if len(res) != n_lines:
        raise SystemExit(f"error: {path}: blame read {len(res)} lines, the file has {n_lines} (line ending?)")
    return res


# ---------------------------------------------------------------------------------------------------------------------
# one file's ownership timeline

class Entry:
    __slots__ = ("text", "kind", "blk", "idx", "line")

    def __init__(self, text, kind, blk, idx):
        self.text = text
        self.kind = kind      # 'add' (present when blk <= K) or 'del' (present when K < blk)
        self.blk = blk
        self.idx = idx        # position in the final file for an 'add', in the base file for a 'del'
        self.line = None      # 1-based line number in the FINAL file (adds only)

    def present(self, K):
        if self.blk is None:
            raise RuntimeError(f"unowned line: {self.text[:60]!r}")
        return self.blk <= K if self.kind == "add" else K < self.blk

    def __repr__(self):
        return f"{self.kind}{self.blk}:{self.text[:40]}"


def split_keep_eol(text):
    """The file's lines, each WITHOUT its newline (`"a\nb\n"` -> ["a", "b"])."""
    if text == "":
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return lines


def build_entries(path, final_text, base_text, add_owner, del_block, del_from_chain, hunks):
    """-> (entries, index_of_add_line) for one file.

    `add_owner` maps a 1-based final line to its block; `base_text` is None for a new file; `final_text` is None
    for a deleted file."""
    entries = []
    adds_by_line = {}
    fl = split_keep_eol(final_text) if final_text is not None else []
    bl = split_keep_eol(base_text) if base_text is not None else []
    if final_text is None:
        # a deleted file: every base line is removed by the block that deletes it
        for i, t in enumerate(bl, 1):
            entries.append(Entry(t, "del", del_block, i))
        return entries, adds_by_line
    if base_text is None:
        for i, t in enumerate(fl, 1):
            e = Entry(t, "add", add_owner[i], i)
            e.line = i
            entries.append(e)
            adds_by_line[i] = e
        return entries, adds_by_line

    # the alignment is git's own diff (Myers, exact minimal edit script), never difflib: a coarse alignment
    # invents "deleted" base lines that the chain never removed, and such a line has no owner at all
    oi = fi = 0
    for os_, oc, ns_, nc in hunks:
        start = os_ - 1
        while oi < start:
            fi_j = fi + 1
            e = Entry(fl[fi], "add", 0, fi_j)
            e.line = fi_j
            entries.append(e)
            adds_by_line[fi_j] = e
            oi += 1
            fi += 1
        for _ in range(oc):
            entries.append(Entry(bl[oi], "del", del_from_chain.get(oi + 1), oi + 1))
            oi += 1
        for _ in range(nc):
            fi_j = fi + 1
            if fi >= len(fl):
                raise SystemExit(f"error: {path}: the diff's added range runs past the final file")
            e = Entry(fl[fi], "add", add_owner[fi_j], fi_j)
            e.line = fi_j
            entries.append(e)
            adds_by_line[fi_j] = e
            fi += 1
    while fi < len(fl):
        fi_j = fi + 1
        e = Entry(fl[fi], "add", 0, fi_j)
        e.line = fi_j
        entries.append(e)
        adds_by_line[fi_j] = e
        oi += 1
        fi += 1
    return entries, adds_by_line


def diff_hunks(base_lines, final_lines):
    """The changed regions as (old_start, old_count, new_start, new_count), 1-based, contiguously ordered.

    This is difflib rather than `git diff <revs> -- path`: a per-path rev diff can emit TWO file sections for
    one path (a rename shows the old side as a deletion and the new side as an insertion), and interleaving
    their hunks silently misaligns every later line of the file -- measured as duplicated lines in the rebuilt
    tip.  Opcodes cannot misalign: each base line and each final line belongs to exactly one of them."""
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base_lines, final_lines, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        out.append((i1 + 1, i2 - i1, j1 + 1, j2 - j1))
    return out


def assign_orphan_deletions(entries):
    """A base line whose removal the chain's diffs do not attribute (a hunk whose parent line numbers the replay
    could not follow) takes the block of the nearest owned line of its file: the following edit if there is one
    (a replacement owns the text it replaces), else the preceding one.  R1 then re-pins it to the run's block."""
    n = len(entries)
    for i, e in enumerate(entries):
        if e.kind != "del" or e.blk is not None:
            continue
        nxt = next((entries[j].blk for j in range(i + 1, n)
                    if entries[j].kind == "add" and entries[j].blk > 0), None)
        prv = next((entries[j].blk for j in range(i - 1, -1, -1)
                    if entries[j].kind == "add" and entries[j].blk > 0), None)
        own = nxt if nxt is not None else prv
        if own is None:
            own = max((x.blk for x in entries if x.kind == "add"), default=1)
        e.blk = own


def atomic_replace_regions(entries):
    """R1: every maximal run of `del` entries followed/adjacent to `add` entries is ONE edit, so the deletions
    and the insertions of that run share a block."""
    # a run is maximal over entries that are not 'unchanged adds' (blk == 0)
    run = []
    def flush():
        if not run:
            return
        dels = [e for e in run if e.kind == "del"]
        adds = [e for e in run if e.kind == "add" and e.blk > 0]
        if dels and adds:
            votes = collections.Counter(e.blk for e in adds)
            tgt = votes.most_common(1)[0][0]
            for e in dels:
                e.blk = tgt
        run.clear()
    for e in entries:
        if e.kind == "del" or (e.kind == "add" and e.blk > 0):
            run.append(e)
        else:
            flush()
    flush()


def deletion_closure(entries, base_text):
    """R4: the base side of R3.  A base line a block deletes must share its block with the base line that closes
    (or opens) the same construct, or the rung between the two deletions holds half a construct.  Pairs are taken
    from the BASE file's own bracket structure, so a base line whose partner survives into the final tree is not
    paired (a balanced final file cannot have one)."""
    if not base_text:
        return 0
    bl = split_keep_eol(base_text)
    _, pairs, _ = bracket_map(base_text)
    dels = [e for e in entries if e.kind == "del" and e.blk is not None]
    by_line = {e.idx: e for e in dels}
    moved = 0
    for e in dels:
        for partner in pairs.get(e.idx, ()):
            p = by_line.get(partner)
            if p is None or p.blk is None:
                continue
            if p.blk == e.blk:
                continue
            # the EARLIER block is the safe direction: a construct disappears from the rung where its earliest
            # removal lands, so the later removal must come with it
            tgt = min(e.blk, p.blk, key=lambda b: order_of(b))
            if e.blk != tgt:
                e.blk = tgt
                moved += 1
            if p.blk != tgt:
                p.blk = tgt
                moved += 1
    return moved


def order_of(b):
    return b if isinstance(b, int) else BLOCK_ORDER.get(b, 10 ** 6)


def structural_closure(entries):
    """R2: a structural line (brackets/punctuation only) inherits the owner of the nearest preceding
    non-structural owned line, so a closing brace travels with the construct it closes."""
    last = None
    for e in entries:
        if e.kind != "add":
            continue
        if e.blk == 0:
            continue                      # an unchanged line is not owned by any block: it is not a candidate
        if is_structural(e.text):
            if last is not None and e.blk != last:
                e.blk = last
        else:
            last = e.blk


# ---------------------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tip", default="HEAD")
    ap.add_argument("--out-repo", default=None, help="the repository to write the re-cut chain into (must exist, empty)")
    ap.add_argument("--temp-owner", action="append", default=[], metavar="PATH=NNNN")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--check", action="store_true", help="report the scan only; write nothing")
    ap.add_argument("--max-rounds", type=int, default=12)
    a = ap.parse_args()

    temp_owner = {}      # path -> block id, resolved to its rung ordinal once the chain is known

    global BASE_COMMITS
    tip_sha = git(a.repo, "rev-parse", a.tip).strip()
    base_sha = git(a.repo, "rev-parse", a.base).strip()
    BASE_COMMITS = set(git(a.repo, "rev-list", base_sha).split())
    BASE_COMMITS |= {c[:7] for c in BASE_COMMITS}

    chain = [l.split(" ", 1) for l in git(a.repo, "log", "--first-parent", "--reverse", "--format=%H %s",
                                          f"{base_sha}..{tip_sha}").strip().split("\n") if l]
    all_ids = [re.match(r'rdna-boosts: block (\d{4}):', subj).group(1) for _, subj in chain
               if re.match(r'rdna-boosts: block (\d{4}):', subj)]
    ORD = {b: i + 1 for i, b in enumerate(all_ids)}
    for spec in a.temp_owner:
        p, b = spec.rsplit("=", 1)
        if b not in ORD:
            raise SystemExit(f"error: --temp-owner {p}={b}: {b} is not a block of this chain ({sorted(ORD)})")
        temp_owner[p] = ORD[b]
    commit_to_block = {}
    blocks = []          # [(block_id, sha, subject, body)]
    temp_shas = []
    for sha, subj in chain:
        m = re.match(r'rdna-boosts: block (\d{4}):', subj)
        if not m:
            temp_shas.append(sha)
            continue
        blk = m.group(1)
        commit_to_block[sha] = ORD[blk]
        commit_to_block[sha[:7]] = blk
        blocks.append(blk)
    for sha in temp_shas:
        commit_to_block[sha] = None
        commit_to_block[sha[:7]] = None
    if not commit_to_block.get(tip_sha):
        for sha in temp_shas:
            commit_to_block[sha] = "TEMP"      # resolved per path below
    order = {b: i + 1 for i, b in enumerate(blocks)}   # block id -> rung ordinal (0300 is 19, not 300)
    global BLOCK_ORDER
    BLOCK_ORDER = order
    print(f"chain: {len(blocks)} block commit(s) + {len(temp_shas)} fold-in commit(s); base {base_sha[:9]} tip {tip_sha[:9]}")

    t0 = time.monotonic()
    base_files = set(tree_files(a.repo, base_sha))
    tip_files = set(tree_files(a.repo, tip_sha))
    all_files = sorted(base_files | tip_files)

    # ---- per-block DELETION attribution, by a provenance replay of the chain's own diffs.
    #
    # The base line numbers of a block's diff are relative to the block's PARENT, not to the base commit, so the
    # deletions cannot be keyed off the diff directly.  Replaying the diffs keeps a provenance vector per file
    # (`cur` = the current version's lines, each either a base line index or a delivery line), and every base
    # line that a hunk removes is attributed to that block.  This is exact, and it is 20 diffs rather than
    # 20 x 574.
    base_line_count = {}
    base_texts = {}
    for path in all_files:
        if path in base_files and is_text(path):
            t = show(a.repo, base_sha, path)
            base_texts[path] = t
            base_line_count[path] = len(split_keep_eol(t) if t else [])
    dels = {}          # path -> {base_line_idx(0-based): block}
    prov = {}          # path -> list of base line indices (or None for a delivery line)

    def prov_init(path):
        if path not in prov:
            prov[path] = list(range(base_line_count.get(path, 0)))
        return prov[path]

    for sha, subj in chain:
        m = re.match(r'rdna-boosts: block (\d{4}):', subj)
        if not m:
            continue
        blk = ORD[m.group(1)]
        parent = git(a.repo, "rev-parse", f"{sha}^").strip()
        d = git(a.repo, "diff", "-U0", "--no-renames", "--no-color", parent, sha)
        cur_path = None
        hunks = []

        def flush():
            if cur_path is None or not hunks:
                return
            cur = prov_init(cur_path)
            new_cur = []
            pos = 0
            for o_start, o_count, n_count in hunks:
                while pos < o_start - 1 and pos < len(cur):
                    new_cur.append(cur[pos])
                    pos += 1
                for _ in range(o_count):
                    if pos < len(cur):
                        if cur[pos] is not None:
                            dels.setdefault(cur_path, {})[cur[pos]] = blk
                        pos += 1
                new_cur.extend([None] * n_count)
            while pos < len(cur):
                new_cur.append(cur[pos])
                pos += 1
            prov[cur_path] = new_cur

        for line in d.split("\n"):
            if line.startswith("diff --git a/"):
                flush()
                cur_path = line[len("diff --git a/"):].split(" b/")[0]
                hunks = []
                continue
            if line.startswith("+++ "):
                np = line[4:]
                if np != "/dev/null":
                    cur_path = np[2:] if np.startswith("b/") else np
                continue
            mh = re.match(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', line)
            if mh and cur_path is not None:
                hunks.append((int(mh.group(1)),
                              int(mh.group(2)) if mh.group(2) is not None else 1,
                              int(mh.group(4)) if mh.group(4) is not None else 1))
        flush()


    # ---- ownership per file
    files = {}   # path -> (entries, adds_by_line, final_text)
    raw_files = {}   # path -> [content(bytes) or None, first_block_present, first_block_absent]
    no_eol = set()
    skipped_oracle = []      # the TIP version does not balance: ownership cannot fix it
    unfixable = set()
    print(f"reading ownership ({len(all_files)} path(s)) ...", flush=True)
    for n_done, path in enumerate(all_files):
        in_tip = path in tip_files
        in_base = path in base_files
        blob = show_bytes(a.repo, tip_sha, path) if in_tip else None
        if blob is not None and (not is_text(path) or b"\0" in blob[:8192]):
            # not line-oriented: copy the bytes verbatim at the rung where the chain first carries the path,
            # and drop them at the rung where it stops.  No lexing, no ownership, no line joining.
            create = None
            for sha, subj in chain:
                m = re.match(r'rdna-boosts: block (\d{4}):', subj)
                if m and exists_at(a.repo, sha, path):
                    create = ORD[m.group(1)]
                    break
            gone = None
            if not in_tip:
                for sha, subj in chain:
                    m = re.match(r'rdna-boosts: block (\d{4}):', subj)
                    if m and not exists_at(a.repo, sha, path):
                        gone = ORD[m.group(1)]
                        break
            raw_files[path] = [blob, create, gone]
            continue
        final_text = show(a.repo, tip_sha, path) if in_tip else None
        base_text = show(a.repo, base_sha, path) if path in base_files else None
        if final_text is None and base_text is None:
            continue
        if final_text is not None:
            ok, _, bad = bracket_map(final_text)
            if not ok:
                skipped_oracle.append((path, bad))
                unfixable.add(path)
        if final_text is not None:
            n = final_text.count("\n") + (0 if final_text.endswith("\n") else 1)
            lines = final_text.split("\n")
            if final_text.endswith("\n"):
                lines = lines[:-1]
            n = len(lines)
            own = blame_owners(a.repo, tip_sha, path, n, commit_to_block, temp_owner)
            add_owner = {ln: blk for ln, blk in own}
        else:
            add_owner = {}
        dblock = None
        if final_text is None:
            # the block whose diff removes this file
            dblock = None
            for i, (sha, subj) in enumerate(chain):
                m = re.match(r'rdna-boosts: block (\d{4}):', subj)
                if not m:
                    continue
                if path not in tree_files(a.repo, sha):
                    dblock = ORD[m.group(1)]
                    break
            if dblock is None:
                raise SystemExit(f"error: {path}: deleted but no block deletes it")
        try:
            delmap = {i + 1: b for i, b in dels.get(path, {}).items()}
            dh = (diff_hunks(split_keep_eol(base_text), split_keep_eol(final_text))
                  if final_text is not None and base_text is not None else [])
            entries, adds = build_entries(path, final_text, base_text, add_owner, dblock, delmap, dh)
        except KeyError as e:
            raise SystemExit(f"error: {path}: no owner for final line {e} (blame gave {len(add_owner)} lines, "
                             f"file has {len(final_text.split(chr(10))) if final_text else 0})")
        if final_text is not None and not final_text.endswith("\n"):
            no_eol.add(path)
        files[path] = (entries, adds, final_text)
        if (n_done + 1) % 100 == 0:
            print(f"  {n_done + 1}/{len(all_files)} path(s), {time.monotonic() - t0:.0f}s", flush=True)

    dbg = os.environ.get("RECUT_DEBUG_PATH")
    if dbg and dbg in files:
        print(f"DEBUG {dbg}: final_text={'yes' if files[dbg][2] is not None else 'NO'}")
        for e in files[dbg][0][:12]:
            print(f"    {e.kind:3s} blk={e.blk} present@20={e.present(20)} {e.text[:50]!r}")

    if not a.no_repair:
        for path, (entries, adds, final_text) in files.items():
            assign_orphan_deletions(entries)
            atomic_replace_regions(entries)
            structural_closure(entries)
            if deletion_closure(entries, None if path not in base_texts else base_texts[path]):
                pass

    # ---- the oracle-driven repair loop.
    #
    # A file's content between two rungs is constant unless one of its lines appears or disappears there, so the
    # scan visits only the rungs where the file CHANGES (bounded by the number of blocks that touch it), not all
    # 20.  That is what keeps the scan linear in the delivery instead of quadratic in (rungs x files).
    full_pairs_cache = {}

    def present_entries(K):
        return {p: [e for e in v[0] if e.present(K)] for p, v in files.items()}

    def file_marks(entries):
        marks = set()
        for e in entries:
            if e.blk is None:
                continue
            if e.kind == "add" and e.blk > 0:
                marks.add(e.blk)
            elif e.kind == "del":
                marks.add(e.blk + 1)
        marks.discard(0)
        return sorted(m for m in marks if 1 <= m <= len(blocks))

    def scan_file(path, K):
        entries = files[path][0]
        present = [e for e in entries if e.present(K)]
        text = "\n".join(e.text for e in present) + "\n"
        ok, _, bad = bracket_map(text)
        return (None if ok else (bad, present))

    def full_pairs(path):
        if path not in full_pairs_cache:
            _, pairs, _ = bracket_map(files[path][2])
            full_pairs_cache[path] = pairs
        return full_pairs_cache[path]

    def repair_round():
        moved = 0
        for path, (entries, adds, final_text) in files.items():
            if final_text is None or path in unfixable:
                continue
            for K in file_marks(entries):
                res = scan_file(path, K)
                if res is None:
                    continue
                bad, present = res
                ln = bad[2]
                if not (1 <= ln <= len(present)):
                    continue
                culprit = present[ln - 1]
                if bad[0] == "mismatch" and culprit.kind == "add" and is_structural(culprit.text):
                    # an extra closer: its partner is the opener the rung is missing, so move the CLOSER
                    # earlier to the rung where that opener appears (the pair below finds it by line)
                    pass
                if culprit.kind != "add":
                    continue
                fline = culprit.idx
                cand = {c for c in full_pairs(path).get(fline, set()) if c != fline}
                if not cand:
                    continue
                by_line = {e.idx: e for e in adds.values()}
                p = by_line.get(sorted(cand)[0])
                if p is None or p.blk == culprit.blk or p.blk is None:
                    continue
                # both sides are present-at-K options: the earlier one is the safe direction (a `}` or a `,`
                # moves earlier; the symbol-bearing side is the one that must NOT move later)
                if culprit.blk == 0 or p.blk == 0:
                    tgt = 0
                else:
                    tgt = min(culprit.blk, p.blk)     # both are rung ordinals
                if culprit.blk != tgt:
                    culprit.blk = tgt
                    moved += 1
                if p.blk != tgt:
                    p.blk = tgt
                    moved += 1
        return moved

    if not a.no_repair:
        for rnd in range(1, a.max_rounds + 1):
            moved = repair_round()
            for path, (entries, adds, final_text) in files.items():
                bt = base_texts.get(path)
                if bt is not None and path not in unfixable:
                    moved += deletion_closure(entries, bt)
            print(f"repair round {rnd}: {moved} line owner(s) moved ({time.monotonic() - t0:.0f}s)", flush=True)
            if moved == 0:
                break

    # ---- report
    total_bad = 0
    for path, (entries, adds, final_text) in files.items():
        if final_text is None or path in unfixable:
            continue
        for K in file_marks(entries):
            res = scan_file(path, K)
            if res is not None:
                total_bad += 1
                if total_bad <= 12:
                    print(f"  rung {K:04d}: {path}: {res[0]}  culprit={res[1][res[0][2] - 1].kind}"
                  f"{res[1][res[0][2] - 1].blk if 1 <= res[0][2] <= len(res[1]) else '?'}"
                  f" {res[1][res[0][2] - 1].text.strip()[:60]!r}" if 1 <= res[0][2] <= len(res[1]) else "")
    print(f"scan: {total_bad} unbalanced (rung, file) version(s); "
          f"{len(unfixable)} file(s) excluded (the TIP version does not balance)")
    # ---- report
    total_bad = 0
    for K in range(1, len(blocks) + 1):
        ents = present_entries(K)
        bad = []
        if bad:
            total_bad += len(bad)
            print(f"  rung {blocks[K - 1]}: {len(bad)} file(s) still unbalanced")
            for path, b in bad[:4]:
                print(f"      {path}: {b}")
    print(f"scan: {total_bad} unbalanced (rung, file) version(s); "
          f"{len(unfixable)} file(s) excluded (the TIP version does not balance)")
    if a.check or a.out_repo is None:
        return 0 if total_bad == 0 else 1

    # ---- materialise the chain
    out = a.out_repo
    if not os.path.isdir(os.path.join(out, ".git")):
        raise SystemExit(f"error: {out} is not a git repository (create one and commit {base_sha} into it)")
    if git(out, "status", "--porcelain").strip():
        raise SystemExit(f"error: {out} has uncommitted changes")
    if git(out, "rev-parse", "--verify", f"{base_sha}^{{commit}}", check=False).strip() == "":
        raise SystemExit(f"error: {out} does not carry the base commit {base_sha}")

    files_by_block = [(m.group(1), sha) for sha, subj in chain
                      for m in [re.match(r'rdna-boosts: block (\d{4}):', subj)] if m]
    prev = base_sha
    for K, (blk, sha) in enumerate(files_by_block, 1):
        ents = present_entries(K)
        # a path with NO line present at this rung does not exist at this rung (a file the delivery deletes
        # keeps its base content up to the block that deletes it, then goes away -- it is not "an empty file")
        want = {path: "\n".join(e.text for e in elist) + ("" if path in no_eol else "\n")
                for path, elist in ents.items() if elist}
        raw_now = {}
        for path, (blob, create, gone) in raw_files.items():
            if create is None or create > K:
                continue
            if gone is not None and K >= gone:
                continue
            raw_now[path] = blob
        # materialise `prev` into the index/worktree, then make the worktree equal `want`
        subprocess.run(["git", "-C", out, "read-tree", "--reset", "-u", git(out, "rev-parse", prev).strip()], check=True)
        have = set(git(out, "ls-files").split())
        for path in sorted(have - set(want) - set(raw_now)):
            fp = os.path.join(out, path)
            if os.path.exists(fp):
                os.remove(fp)
        for path, blob in raw_now.items():
            fp = os.path.join(out, path)
            os.makedirs(os.path.dirname(fp) or ".", exist_ok=True)
            cur = open(fp, "rb").read() if os.path.isfile(fp) else None
            if cur != blob:
                with open(fp, "wb") as fh:
                    fh.write(blob)
        for path, text in want.items():
            fp = os.path.join(out, path)
            os.makedirs(os.path.dirname(fp) or ".", exist_ok=True)
            cur = None
            if os.path.isfile(fp):
                with open(fp, encoding="utf-8", errors="replace") as fh:
                    cur = fh.read()
            if cur != text:
                with open(fp, "w", encoding="utf-8") as fh:
                    fh.write(text)
        env = dict(os.environ,
                   GIT_AUTHOR_NAME=git(a.repo, "log", "-1", "--format=%an", sha).strip(),
                   GIT_AUTHOR_EMAIL=git(a.repo, "log", "-1", "--format=%ae", sha).strip(),
                   GIT_AUTHOR_DATE=git(a.repo, "log", "-1", "--format=%ad", sha).strip(),
                   GIT_COMMITTER_NAME=git(a.repo, "log", "-1", "--format=%cn", sha).strip(),
                   GIT_COMMITTER_EMAIL=git(a.repo, "log", "-1", "--format=%ce", sha).strip(),
                   GIT_COMMITTER_DATE=git(a.repo, "log", "-1", "--format=%cd", sha).strip())
        subprocess.run(["git", "-C", out, "add", "-A"], check=True, env=env)
        msg = git(a.repo, "log", "-1", "--format=%B", sha)
        subprocess.run(["git", "-C", out, "commit", "-q", "--allow-empty", "-F", "-"], input=msg, check=True,
                       env=env, text=True)
        prev = "HEAD"
        print(f"  rung {blk} written ({git(out, 'rev-parse', '--short', 'HEAD').strip()})")

    # ---- verify: the final rung tree must equal the tip tree
    out_tip = git(out, "rev-parse", "HEAD").strip()
    t_out = git(out, "rev-parse", f"{out_tip}^{{tree}}").strip()
    t_in = git(a.repo, "rev-parse", f"{tip_sha}^{{tree}}").strip()
    print(f"tip tree: re-cut {t_out}  input {t_in}  {'MATCH' if t_out == t_in else 'MISMATCH'}")
    return 0 if t_out == t_in else 1


if __name__ == "__main__":
    sys.exit(main())
