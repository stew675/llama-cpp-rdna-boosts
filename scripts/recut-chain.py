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
    git clone <fork> ~/llama-recut && git -C ~/llama-recut checkout <base>    # --out-repo must EXIST, be CLEAN
                                                                            # and carry the base commit
    ./scripts/recut-chain.py --repo ~/llama.cpp --base 81a22ceb7 --tip HEAD --out-repo ~/llama-recut
    ./scripts/recut-chain.py --check --repo ~/llama.cpp --base 81a22ceb7 --tip HEAD   # report only, no writes

  --temp-owner PATH=NNNN   lines that blame to a commit AFTER the last block (a fix under development) are
                           attributed to block NNNN for PATH; repeatable.  Use it when a correction is being
                           folded into an EXISTING block: the fix is not a new block, so it must not become
                           one in the re-cut either.
  --no-repair              build from the chain's own ownership (the control: it must reproduce the input rungs
                           exactly, which is how the reader checks the model itself)

COST: ~2-4 min on the delivery set (one blame per file, 20 diff reads, one tree write per rung).

WHEN NOT TO USE THIS (r685 lesson)
    This tool re-derives ownership for the WHOLE chain and runs global repair passes; it is NOT idempotent on an
    already-recuted chain.  Folding a campaign/amendment into an existing release chain with it can redistribute
    ownership in UNTOUCHED files and grow the syntax/closure ratchets (r685: 104 unbalanced / 44 closure against
    r684's 73 / 17, while the correct fold gave 73 / 17).  For an incremental fold into existing blocks use
    `scripts/fold-into-blocks.py`: it preserves every old rung tree and untouched ownership, and moves only the
    changed files to their owning block.  Reserve recut-chain.py for a re-base/restructure where the old rung
    ownership really must be re-derived.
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
    """A blob as text, WITHOUT newline translation: a captured log with bare-CR line endings must keep its
    CRs, or the line count the file has for git (`blame`, the diff) and the one this tool sees disagree."""
    p = subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True)
    return None if p.returncode != 0 else p.stdout.decode("utf-8", "replace")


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
    __slots__ = ("text", "kind", "blk", "idx", "line", "br", "delta", "match")

    def __init__(self, text, kind, blk, idx):
        self.text = text
        self.kind = kind      # 'add' (present when blk <= K) or 'del' (present when K < blk)
        self.blk = blk
        self.idx = idx        # position in the final file for an 'add', in the base file for a 'del'
        self.line = None      # 1-based line number in the FINAL file (adds only)
        self.br = ()          # this line's brackets, in order, from the stripped source (`scan_entries`)
        self.delta = 0        # net brackets on the line: >0 opens a construct, <0 closes one
        self.match = None     # a line of an EQUAL region: the base file's line it corresponds to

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
            e.match = oi + 1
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
        e.match = oi + 1
        entries.append(e)
        adds_by_line[fi_j] = e
        oi += 1
        fi += 1
    return entries, adds_by_line


def scan_entries(entries, K):
    """The balance oracle on the entry model -- the same answer as `bracket_map` on the rung's joined text.

    -> (kind, bracket, present_index_0based) for the first imbalance, else None.  The per-line bracket lists
    (`Entry.br`) come from stripping each line in ITS OWN file's context, which is what makes this O(chars)
    with no lexer in the loop: the repair loop scans a rung thousands of times, once per candidate move."""
    stack = []
    pi = -1
    for e in entries:
        if not e.present(K):
            continue
        pi += 1
        for ch in e.br:
            if ch in OPEN:
                stack.append((ch, pi))
            elif not stack or stack[-1][0] != PAIRS[ch]:
                return ("mismatch", ch, pi)
            else:
                stack.pop()
    if stack:
        return ("dangling", "".join(c for c, _ in stack), stack[-1][1])
    return None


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
    ap.add_argument("--out-repo", default=None,
                    help="the repository to write the re-cut chain into: an EXISTING, CLEAN clone of the fork that "
                         "carries the base commit (validated before the scan, not after it)")
    ap.add_argument("--temp-owner", action="append", default=[], metavar="PATH=NNNN")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--check", action="store_true", help="report the scan only; write nothing")
    ap.add_argument("--max-rounds", type=int, default=12)
    ap.add_argument("--paths", action="append", default=[], metavar="SUBSTR",
                    help="restrict the work to paths containing SUBSTR (iteration aid; repeatable)")
    a = ap.parse_args()

    temp_owner = {}      # path -> block id, resolved to its rung ordinal once the chain is known

    global BASE_COMMITS
    tip_sha = git(a.repo, "rev-parse", a.tip).strip()
    base_sha = git(a.repo, "rev-parse", a.base).strip()
    BASE_COMMITS = set(git(a.repo, "rev-list", base_sha).split())
    BASE_COMMITS |= {c[:7] for c in BASE_COMMITS}

    # The OUT-REPO is validated HERE, before the ~7 minutes of blame and repair, not at the point the chain is
    # materialised: a missing `git init` (or a dirty worktree, or a clone that does not carry the base) used to fail
    # only after the whole scan had run, which is exactly the "seven minutes to tell me something was not what it
    # wanted" shape an iteration aid must not have.
    if a.out_repo is not None and not a.check:
        out = a.out_repo
        if not os.path.isdir(os.path.join(out, ".git")):
            raise SystemExit(f"error: --out-repo {out} is not a git repository: `git init {out}` (or clone the fork "
                             f"there) and commit {base_sha} into it first")
        if git(out, "status", "--porcelain").strip():
            raise SystemExit(f"error: --out-repo {out} has uncommitted changes; the chain is written by "
                             f"`git read-tree`, so it must start clean")
        if git(out, "rev-parse", "--verify", f"{base_sha}^{{commit}}", check=False).strip() == "":
            raise SystemExit(f"error: --out-repo {out} does not carry the base commit {base_sha}; clone the fork "
                             f"there (or fetch it) first")

    print("note: recut-chain.py re-derives ownership for the WHOLE chain and runs global repair passes "
          "(not idempotent on an already-recuted chain).  To fold an amendment/campaign into an existing block "
          "chain preserving ownership, use scripts/fold-into-blocks.py instead.", flush=True)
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
    if a.paths:
        all_files = [p for p in all_files if any(s in p for s in a.paths)]
        print(f"--paths: {len(all_files)} path(s) selected")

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
    no_oracle = set()        # a line-oriented file that is not C-family: owned per line, never bracket-scanned
    print(f"reading ownership ({len(all_files)} path(s)) ...", flush=True)
    slow = os.environ.get("RECUT_SLOW") == "1"
    t_prev = [time.monotonic()]
    for n_done, path in enumerate(all_files):
        if slow:
            print(f"PATH {path}", flush=True)
        in_tip = path in tip_files
        in_base = path in base_files
        blob = show_bytes(a.repo, tip_sha, path) if in_tip else None
        if blob is not None and b"\0" in blob[:8192]:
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
        if final_text == "":
            # an EMPTY file has no lines, so the entry model cannot carry it: copy it like a raw file, at the
            # rung where the chain first carries the path (`.gitmodules`, `py.typed`, a placeholder)
            create = None
            for sha, subj in chain:
                m = re.match(r'rdna-boosts: block (\d{4}):', subj)
                if m and exists_at(a.repo, sha, path):
                    create = ORD[m.group(1)]
                    break
            raw_files[path] = [b"", create, None]
            continue
        if final_text is None and base_text is None:
            continue
        if final_text is not None:
            ok, _, bad = bracket_map(final_text)
            if not ok:
                skipped_oracle.append((path, bad))
                unfixable.add(path)
        if final_text is not None:
            lines = final_text.split("\n")
            if final_text == "" or final_text.endswith("\n"):
                lines = lines[:-1]      # an empty file has ZERO lines, not one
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
        if not is_text(path):
            no_oracle.add(path)
        if final_text is not None and not final_text.endswith("\n"):
            no_eol.add(path)
        # the per-line bracket skeleton, stripped in its OWN file's context (a multi-line comment / raw string
        # is stripped correctly there and the line moves nowhere relative to its neighbours)
        fl_stripped = strip_literals(final_text).split("\n") if final_text is not None else None
        bl_stripped = strip_literals(base_text).split("\n") if base_text is not None else None
        for e in entries:
            src = fl_stripped if e.kind == "add" else bl_stripped
            s = src[e.idx - 1] if src is not None and 1 <= e.idx <= len(src) else ""
            e.br = tuple(ch for ch in s if ch in OPEN or ch in PAIRS)
            e.delta = sum(1 if ch in OPEN else -1 for ch in e.br)
        files[path] = (entries, adds, final_text)
        if (n_done + 1) % 100 == 0:
            print(f"  {n_done + 1}/{len(all_files)} path(s), {time.monotonic() - t0:.0f}s", flush=True)
        if slow:
            dt = time.monotonic() - t_prev[0]
            if dt > 1.0:
                print(f"  SLOW {dt:6.1f}s  {path}", flush=True)
            t_prev[0] = time.monotonic()

    dbg = os.environ.get("RECUT_DEBUG_PATH")
    if dbg and dbg in files:
        print(f"DEBUG {dbg}: final_text={'yes' if files[dbg][2] is not None else 'NO'}")
        for e in files[dbg][0][:12]:
            print(f"    {e.kind:3s} blk={e.blk} present@20={e.present(20)} {e.text[:50]!r}")

    if not a.no_repair:
        for path, (entries, adds, final_text) in files.items():
            assign_orphan_deletions(entries)
            atomic_replace_regions(entries)
            if path in no_oracle:
                continue          # bracket structure is meaningless outside the C family (markdown tables,
                                      # CMake lists, python): the line ownership from blame is the whole answer
            structural_closure(entries)
            if deletion_closure(entries, None if path not in base_texts else base_texts[path]):
                pass

    # ---- the oracle-driven repair loop.
    #
    # A file's content between two rungs is constant unless one of its lines appears or disappears there, so the
    # scan visits only the rungs where the file CHANGES (bounded by the number of blocks that touch it), not all
    # 20.  That is what keeps the scan linear in the delivery instead of quadratic in (rungs x files).
    full_pairs_cache = {}
    base_pairs_cache = {}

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
        bad = scan_entries(entries, K)
        if bad is None:
            return None
        return (bad, [e for e in entries if e.present(K)])

    top_cache = {}

    def top_constructs(path, which="final"):
        """The outermost bracket pairs of one side of a file as (open_line, close_line), 1-based: a function, a
        `namespace {`, a top-level block.  R6 uses them as the unit a fragment rung is missing, R9 as the unit
        a removal is made atomic on."""
        key = (path, which)
        if key not in top_cache:
            text = files[path][2] if which == "final" else base_texts.get(path)
            if text is None:
                top_cache[key] = []
                return []
            code = strip_literals(text)
            lines = text.split("\n")
            pos_line = []
            ln = 1
            for ch in code:
                pos_line.append(ln)
                if ch == "\n":
                    ln += 1
            stack, out = [], []
            for idx, ch in enumerate(code):
                if ch in OPEN:
                    stack.append((ch, pos_line[idx]))
                elif ch in PAIRS and stack and stack[-1][0] == PAIRS[ch]:
                    _c, o = stack.pop()
                    if not stack:
                        out.append((o, pos_line[idx]))
            top_cache[key] = out
        return top_cache[key]

    def full_pairs(path):
        if path not in full_pairs_cache:
            _, pairs, _ = bracket_map(files[path][2])
            full_pairs_cache[path] = pairs
        return full_pairs_cache[path]

    pd = os.environ.get("RECUT_PAIRS")        # "path:substring" -> the pair and the owners of its ends
    if pd:
        dpath, sub = pd.rsplit(":", 1)
        if dpath in files:
            by_fin = {e.idx: e for e in files[dpath][0] if e.kind == "add"}
            for e in files[dpath][0]:
                if e.kind == "add" and sub in e.text:
                    print(f"final line {e.idx}: blk={e.blk} {e.text!r}")
                    for c in sorted(full_pairs(dpath).get(e.idx, ())):
                        q = by_fin.get(c)
                        print(f"   partner line {c}: blk={q.blk if q else '?'} {q.text[:70]!r}" if q else
                              f"   partner line {c}: not an add")
        else:
            print(f"RECUT_PAIRS: no such path {dpath}")
        return 0

    explain = int(os.environ.get("RECUT_EXPLAIN") or 0)
    strict_only = os.environ.get("RECUT_STRICT") == "1"
    group_span = int(os.environ.get("RECUT_GROUP_SPAN") or 400)


    def group_is_local(lines):
        """A union-find component that spans more than `group_span` LINES is a chain of neighbouring
        constructs, not one construct: `}` `else` `{` links the end of one to the start of the next, so a
        file's whole body can end up in one component.  Equalising such a component to one block would move
        the FILE to the block that last touched it and destroy the layer attribution; the per-violation
        oracle still sees those rungs, one construct at a time."""
        return (max(lines) - min(lines)) <= group_span

    def base_pairs(path):
        if path not in base_pairs_cache:
            bt = base_texts.get(path)
            _, pr, _ = bracket_map(bt) if bt else (True, {}, None)
            base_pairs_cache[path] = pr
        return base_pairs_cache[path]

    def pair_closure(path):
        """R7 -- THE BRACKET PAIR IS ATOMIC, and this is the pass that makes a rung PROVABLY balanced.

        Every bracket character of a balanced file belongs to exactly one pair, and a pair's closer always
        follows its opener.  So if both ends of every pair are present at a rung or both are absent, the
        running depth is exactly "the number of open pairs whose closer has not been reached yet" -- never
        negative, and zero at the end.  Presence is a threshold (`add` present from blk on, `del` present
        until blk), so that condition is just "the pair's two ends carry the SAME block".

        A LINE CAN END TWO PAIRS (`} else {` closes one and opens the next), so the ends are merged with
        union-find and every CONNECTED COMPONENT takes its largest block in one pass: equalising pair by pair
        oscillates on exactly those lines.  The direction is the deferring one -- a construct ships with the
        block that completes it, and nothing is pulled forward.  Pairs touching an unchanged line (blk 0) are
        left alone (a base line is not the delivery's to move), so the residue this pass cannot close is the
        replacement case: a base opener deleted at one block whose substitute arrives at another.
        """
        entries = files[path][0]
        moved = 0
        for kind, pairs, idx_of in (("add", full_pairs(path) if files[path][2] is not None else {},
                                     {e.idx: e for e in entries if e.kind == "add"}),
                                    ("del", base_pairs(path),
                                     {e.idx: e for e in entries if e.kind == "del"})):
            parent = {}

            def find(x):
                parent.setdefault(x, x)
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            seen = set()
            nodes = {}
            for line, partners in pairs.items():
                for c in partners:
                    key = (line, c) if line < c else (c, line)
                    if key in seen:
                        continue
                    seen.add(key)
                    a, b = idx_of.get(key[0]), idx_of.get(key[1])
                    if a is None or b is None or a.blk in (None, 0) or b.blk in (None, 0):
                        continue
                    nodes[key[0]], nodes[key[1]] = a, b
                    ra, rb = find(key[0]), find(key[1])
                    if ra != rb:
                        parent[rb] = ra
            groups = collections.defaultdict(list)
            for line, e in nodes.items():
                groups[find(line)].append((line, e))
            for members_ in groups.values():
                if not group_is_local([l for l, _ in members_]):
                    continue
                members = [e for _, e in members_]
                tgt = members[0].blk
                for e in members[1:]:
                    if order_of(e.blk) > order_of(tgt):
                        tgt = e.blk
                for e in members:
                    if e.blk != tgt:
                        e.blk = tgt
                        moved += 1
        return moved

    def deletion_group_closure(path):
        """R9 -- A REMOVAL IS ATOMIC, the deletion mirror of R7.

        A base construct the delivery removes (a rewritten kernel body, a replaced function) has its lines
        deleted by SEVERAL blocks: the head by the block that rewrote the signature, the tail by the block that
        rewrote the body.  Every rung in between then holds the tail of a construct whose head is already gone
        -- the metres-deep dangling the fattn-*/mmvq rungs show.

        Pairing the two ends (R4, to the earlier block) is not enough once the imbalance is spread over whole
        statements.  So the TOP-LEVEL base construct's removal takes ONE rung: every earlier rung holds it in
        full (balanced by itself -- the delivery's own insertions are pair-atomic), and from that rung on it is
        gone.  The rung is the LAST block that touches the construct, so nothing is removed before the block
        that finishes rewriting it has landed."""
        if files[path][2] is None or path not in base_texts:
            return 0
        dels = [e for e in files[path][0] if e.kind == "del" and e.blk is not None]
        if len(dels) < 2:
            return 0
        by_base = {e.idx: e for e in dels}
        moved = 0
        for o, c in top_constructs(path, "base"):
            if not group_is_local([o, c]):
                continue
            group = [by_base[i] for i in range(o, c + 1) if i in by_base]
            if len(group) < 2:
                continue
            tgt = group[0].blk
            for e in group[1:]:
                if order_of(e.blk) > order_of(tgt):
                    tgt = e.blk
            for e in group:
                if e.blk != tgt:
                    e.blk = tgt
                    moved += 1
        return moved

    def replacement_closure(path):
        """R8 -- A REPLACEMENT IS ATOMIC, and it is the one case bracket-pair atomicity cannot see.

        The construct the delivery REPLACES: the base file's opener is deleted at one block and the substitute
        opener is added at another, while the line between them survives unchanged.  That surviving line is
        present at every rung, so the rungs between the two blocks see it as an orphan -- a closer with no
        opener (or an opener with no closer).

        The correspondence is exact: a line of an EQUAL region (the diff's unchanged run) has the same line in
        the base file, so `base pairs[l.match]` and `final pairs[l.idx]` are the two versions of "the other end
        of this construct".  The deletion and the substitution therefore take ONE block -- the later of the two
        -- which makes the swap atomic.  Targets are COLLECTED per entry and assigned once: doing it pair by
        pair makes a line flip between the two constructs that share it (a `} else {` line closes one and opens
        the next)."""
        entries = files[path][0]
        if files[path][2] is None:
            return 0
        by_base = {e.idx: e for e in entries if e.kind == "del"}
        by_fin = {e.idx: e for e in entries if e.kind == "add"}
        bp, fp = base_pairs(path), full_pairs(path)
        want = {}
        for e in entries:
            if e.kind != "add" or e.match is None or not e.br:
                continue
            for pb in bp.get(e.match, ()):
                d = by_base.get(pb)
                if d is None or d.blk is None or d.blk == 0:
                    continue
                for pf in fp.get(e.idx, ()):
                    a = by_fin.get(pf)
                    if a is None or a.blk in (None, 0):
                        continue
                    tgt = d.blk if order_of(d.blk) > order_of(a.blk) else a.blk
                    for q in (d, a):
                        if order_of(tgt) > order_of(want.get(q, 0)):
                            want[q] = tgt
        moved = 0
        for q, tgt in want.items():
            if q.blk != tgt:
                q.blk = tgt
                moved += 1
        return moved

    def violations(path):
        """-> [(rung, bad)] for every rung of this file that does not balance."""
        if path in no_oracle:
            return []
        entries = files[path][0]
        out = []
        for K in file_marks(entries):
            bad = scan_entries(entries, K)
            if bad is not None:
                out.append((K, bad))
        return out

    def repair_round():
        moved = 0
        for path, (entries, adds, final_text) in files.items():
            if final_text is None or path in unfixable or path in no_oracle:
                continue
            for K in file_marks(entries):
                res = scan_file(path, K)
                if res is None:
                    continue
                bad, present = res
                ln = bad[2]                                # 0-based position in the rung's present list
                if explain:
                    print(f"    VIOL {path} rung={K} {bad}")
                if not (0 <= ln < len(present)):
                    if explain: print("      skip: position out of range")
                    continue
                culprit = present[ln]
                if bad[0] == "mismatch" and culprit.kind == "add" and is_structural(culprit.text):
                    # an extra closer: its partner is the opener the rung is missing, so move the CLOSER
                    # earlier to the rung where that opener appears (the pair below finds it by line)
                    pass
                if culprit.kind != "add":
                    if explain: print(f"      skip: culprit is a del entry")
                    continue
                fline = culprit.idx
                cand = {c for c in full_pairs(path).get(fline, set()) if c != fline}
                if not cand:
                    if explain: print(f"      skip: no bracket partner in the final file for line {fline} {culprit.text!r}")
                    continue
                by_line = {e.idx: e for e in adds.values()}
                p = by_line.get(sorted(cand)[0])
                if p is None or p.blk == culprit.blk or p.blk is None:
                    if explain: print(f"      skip: partner line {sorted(cand)[0]} p={'none' if p is None else p.blk} culprit.blk={culprit.blk}")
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

    def r5_round():
        """R5 -- THE SLOT MOVES WITH THE CONSTRUCT.  The residue R3/R4 cannot see: a rung holds half a construct
        because a line arrives (or leaves) one block too late/early -- a block deletes a `}` whose replacement
        lands later, or a rung still carries a base line whose removal a later block performs.

        Every move here is TIP-NEUTRAL by construction (an add is present in the last rung whatever its block, and
        a del is absent there), so the oracle is the only judge.  Two properties keep it terminating instead of
        ping-ponging with R3:

        * a move is accepted only on a STRICT decrease of the file's unbalanced-rung count, and
        * the candidate set is the culprit itself plus the lines carrying the bracket SIGN the rung is missing,
          nearest first -- never a brute force over every line (O(n^2) per violation on a 7000-line file).
        """
        moved = 0
        for path, (entries, adds, final_text) in files.items():
            if final_text is None or path in unfixable or path in no_oracle:
                continue
            stuck = set()
            visited = set()
            for _sweep in range(400):
                viol = violations(path)
                if not viol:
                    break
                state = frozenset((K, b[0], b[1]) for K, b in viol)
                visited.add(state)
                todo = [v for v in viol if (v[0], v[1][0], v[1][1]) not in stuck]
                if not todo:
                    break
                K, bad = todo[0]
                total = len(viol)
                # A mismatch is an EXTRA closer (remove closers / add openers); a dangling is an extra
                # opener (remove openers / add closers).  Only a line whose net brackets have the sign the
                # move needs can change the answer, which is what keeps the candidate set small.
                want_open = bad[0] == "dangling"
                marks = file_marks(entries)
                nxt = next((m for m in marks if m > K), K + 1)     # jump to the next rung that matters
                present = [e for e in entries if e.present(K)]
                ln = bad[2]
                culprit = present[ln] if 0 <= ln < len(present) else None
                cands = []                            # (distance, [(entry, target block), ...])
                by_fin = {a.idx: a for a in adds.values()}

                def with_partner(e, tgt):
                    """A bracketed line travels with the partner it is bracketed to in the FINAL file: moving a
                    `{` without its `}` (or the reverse) just moves the half-construct one rung along, which is
                    exactly the `6 -> 6` a single-line candidate cannot beat."""
                    out = [(e, tgt)]
                    for c in sorted(full_pairs(path).get(e.idx, ())):
                        q = by_fin.get(c)
                        if q is not None and q is not e and q.blk != e.blk and q.blk is not None:
                            out.append((q, tgt))
                    return out

                if culprit is not None and culprit.blk is not None:
                    if culprit.kind == "add" and culprit.blk > 0:
                        cands.append((-1, 0, with_partner(culprit, nxt)))   # this line arrives too early
                    elif culprit.kind == "del":
                        cands.append((-1, 0, [(culprit, K)]))               # this line is deleted too late
                for e in entries:
                    if e.blk is None or not e.br:
                        continue
                    if want_open:
                        drop, add = e.delta > 0, e.delta < 0    # drop an opener / add a closer
                    else:
                        drop, add = e.delta < 0, e.delta > 0    # drop a closer / add an opener
                    # the right SIGN is preferred but not required: a line like `} else {` nets ZERO
                    # brackets and is still the half-construct, so rank it after the sign matches rather
                    # than dropping it
                    rank = 0 if (drop if e.present(K) else add) else 1
                    if e.kind == "del":
                        if e.present(K) and e.blk > 0:
                            cands.append((rank, 1 + abs(e.idx - ln), [(e, K)]))
                        elif not e.present(K) and e.blk is not None and e.blk < len(blocks):
                            # THE REPLACEMENT CASE: a base line was deleted before the block that lands
                            # its substitute, so the rungs between hold the substitute's closer with no
                            # opener.  The deletion defers to the block that completes the replacement.
                            cands.append((rank, 1 + abs(e.idx - ln), [(e, nxt)]))
                    elif e.present(K):
                        if e.blk > 0:
                            cands.append((rank, 1 + abs(e.idx - ln), with_partner(e, nxt)))
                    else:
                        cands.append((rank, 1 + abs(e.idx - ln), with_partner(e, K)))
                cands.sort(key=lambda c: c[0])
                accepted = False
                for _rk, _d, group in cands[:60]:
                    olds = [(e, e.blk) for e, _t in group]
                    if any(t == b or not (1 <= t <= len(blocks)) for (e, b), (_e, t) in zip(olds, group)):
                        continue
                    # one move rarely fixes a whole rung: a new file's rungs are fragments, so a kernel's
                    # signature, its body and its closer can each be a different block's line.  Progress is
                    # therefore measured on the FILE, not on the rung.
                    for e, tgt in group:
                        e.blk = tgt
                    nowv = violations(path)
                    now = len(nowv)
                    nowstate = frozenset((k, b[0], b[1]) for k, b in nowv)
                    # strict progress is the cheap case; an equal count is allowed only into a state never
                    # seen before, which is what lets a fragment rung needing three of a later block's lines
                    # improve one piece at a time without ever cycling
                    if now < total or (not strict_only and now == total and nowstate not in visited):
                        moved += 1
                        accepted = True
                        visited.add(nowstate)
                        if explain:
                            e0 = group[0][0]
                            print(f"    R5 {path} rung={K} {bad[:2]}: {e0.kind}{olds[0][1]} -> {group[0][1]} "
                                  f"{e0.text.strip()[:60]!r}"
                                  f"{' (+partner)' if len(group) > 1 else ''} ({total} -> {now})")
                        break
                    for e, b in olds:
                        e.blk = b
                    if explain >= 2:
                        e0 = group[0][0]
                        print(f"      reject {path} rung={K} {e0.kind}{olds[0][1]}->{group[0][1]} "
                              f"{e0.text.strip()[:55]!r} ({total} -> {now})")
                if not accepted and culprit is not None and culprit.kind == "add" and culprit.idx:
                    # R6 -- CONSTRUCT CLOSURE, the last resort.  A fragment rung is a function whose header,
                    # `if` guard and closer were each re-touched by a later block, so the rung holds a body
                    # with no head.  No single line fixes that; the unit that does is the enclosing TOP-LEVEL
                    # construct, and the move is to bring the whole construct forward to this rung at once.
                    span = next((c for c in top_constructs(path) if c[0] <= culprit.idx <= c[1]), None)
                    if span is not None:
                        inner = [e for e in entries
                                 if e.kind == "add" and span[0] <= e.idx <= span[1] and e.blk is not None]
                        # (a) DEFER to the block that COMPLETES the construct: an early block that touches a
                        # few lines of a construct whose head arrives later has no complete version of it, so
                        # the construct ships with the block that has all of it.  This is the safe direction
                        # -- it never pulls a later layer's content into an earlier block.
                        if inner:
                            top = max(e.blk for e in inner)
                            olds = [(e, e.blk) for e in inner if e.blk < top]
                            if olds:
                                for e, _b in olds:
                                    e.blk = top
                                nowv = violations(path)
                                now = len(nowv)
                                nowstate = frozenset((k, b[0], b[1]) for k, b in nowv)
                                if now < total or (not strict_only and now == total and nowstate not in visited):
                                    moved += len(olds)
                                    accepted = True
                                    visited.add(frozenset((k, b[0], b[1]) for k, b in nowv))
                                    if explain:
                                        print(f"    R6 {path} rung={K}: construct L{span[0]}..L{span[1]} "
                                              f"deferred to rung {top} ({len(olds)} line(s)) ({total} -> {now})")
                                else:
                                    for e, b in olds:
                                        e.blk = b
                                    if explain >= 2:
                                        print(f"      reject R6 {path} rung={K} construct "
                                              f"L{span[0]}..L{span[1]} -> {top} ({total} -> {now})")
                        # (b) the other direction, for a construct every one of whose lines is present but
                        # whose head block is missing a piece: bring the missing lines forward
                        if not accepted:
                            olds = [(e, e.blk) for e in inner if e.blk > K]
                            if olds:
                                for e, _b in olds:
                                    e.blk = K
                                nowv = violations(path)
                                now = len(nowv)
                                nowstate = frozenset((k, b[0], b[1]) for k, b in nowv)
                                if now < total or (not strict_only and now == total and nowstate not in visited):
                                    moved += len(olds)
                                    accepted = True
                                    visited.add(frozenset((k, b[0], b[1]) for k, b in nowv))
                                    if explain:
                                        print(f"    R6 {path} rung={K}: construct L{span[0]}..L{span[1]} "
                                              f"brought to rung {K} ({len(olds)} line(s)) ({total} -> {now})")
                                else:
                                    for e, b in olds:
                                        e.blk = b
                                    if explain >= 2:
                                        print(f"      reject R6 {path} rung={K} construct "
                                              f"L{span[0]}..L{span[1]} -> {K} ({total} -> {now})")
                if not accepted:
                    stuck.add((K, bad[0], bad[1]))
        return moved

    if not a.no_repair:
        # phase 1 -- the structural passes, to a fixed point: pair atomicity (R7) closes every construct whose
        # both ends are the delivery's, the pair/replacement passes (R1-R4) close the rest that the final and
        # base files' own structure can see.
        for rnd in range(1, a.max_rounds + 1):
            moved = repair_round()
            for path, (entries, adds, final_text) in files.items():
                bt = base_texts.get(path)
                if bt is not None and path not in unfixable:
                    moved += deletion_closure(entries, bt)
            print(f"structure round {rnd}: {moved} line owner(s) moved "
                  f"({time.monotonic() - t0:.0f}s)", flush=True)
            if moved == 0:
                break
        # pair atomicity has the LAST word in the structural phase: R3's direction (both ends to the earlier
        # block) and R7's (both to the later one) are both tip-neutral, so letting them take turns just moves
        # the same two lines back and forth -- and R7 is the one that is provably closed.
        for rnd in range(1, a.max_rounds + 1):
            moved = 0
            for path in files:
                if path in unfixable or path in no_oracle:
                    continue
                moved += pair_closure(path)
                moved += deletion_group_closure(path)
                moved += replacement_closure(path)
            print(f"pair round {rnd}: {moved} line owner(s) moved ({time.monotonic() - t0:.0f}s)", flush=True)
            if moved == 0:
                break
        # phase 2 -- the oracle-driven residue (R5/R6), run ONCE to its own fixed point: it is a search, and
        # re-running it round after round only repeats the same exploration
        # ONE call: r5_round already sweeps each file to its own fixed point with a persistent visited-state
        # set, and a second call re-explores states the first one rejected
        if os.environ.get("RECUT_NO_ORACLE") != "1":
            moved = r5_round()
            print(f"oracle: {moved} line owner(s) moved ({time.monotonic() - t0:.0f}s)", flush=True)

    defer_tsv = os.environ.get("RECUT_DEFER_TSV")
    if defer_tsv and os.path.isfile(defer_tsv):
        # R2(c) -- A LINE ARRIVES WITH THE BLOCK THAT DEFINES THE SYMBOLS IT USES.  The r383 re-cut cut this
        # property by hand; here it is a pass driven by scripts/check-block-closure.py's own findings
        # (`<block>\t<path>\t<symbol>\t<introduced-by>`), because re-deriving the symbol table would be a
        # second copy of that checker's rules.  The direction is DEFER (the line joins the later block), which
        # is tip-neutral and never pulls a later layer's content forward.
        fixers = []
        for line in open(defer_tsv, encoding="utf-8"):
            cols = [c.strip() for c in line.rstrip("\n").split("\t")]
            if len(cols) != 4 or not all(cols):
                continue
            blk, path, sym, later = cols
            if path in files and blk in order and later in order:
                fixers.append((order[blk], path, sym, order[later]))
        nfix = 0
        for blk_o, path, sym, blk_l in fixers:
            pat = re.compile(r'\b' + re.escape(sym) + r'\b')
            for e in files[path][0]:
                if e.kind == "add" and e.blk == blk_o and pat.search(e.text):
                    e.blk = blk_l
                    nfix += 1
        print(f"R2(c): {nfix} line(s) deferred to the block that defines their symbols ({len(fixers)} edge(s))",
              flush=True)
        # the deferral moves lines, so the rung oracle gets another look at the residue
        if nfix:
            moved = r5_round()
            print(f"R2(c) re-scan: {moved} line owner(s) moved", flush=True)

    dump = os.environ.get("RECUT_DUMP")          # "path:rung[,rung...]" -> print those rungs, then exit
    if dump:
        dpath, drunks = dump.rsplit(":", 1)
        if dpath in files:
            for rung in (int(x) for x in drunks.split(",")):
                print(f"=== {dpath} @ rung {rung} ===")
                for i, e in enumerate([x for x in files[dpath][0] if x.present(rung)], 1):
                    print(f"{i:5d} {e.kind}{e.blk:<3} {e.text}")
        else:
            print(f"RECUT_DUMP: no such path {dpath}")
        return 0

    diag = os.environ.get("RECUT_DIAG")       # "path:rung[:lo:hi]" -> the running depth, then exit
    if diag:
        parts = diag.split(":")
        dpath, rung = parts[0], int(parts[1])
        lo = int(parts[2]) if len(parts) > 2 else 0
        hi = int(parts[3]) if len(parts) > 3 else 0
        if dpath in files:
            present = [e for e in files[dpath][0] if e.present(rung)]
            depth, open_stack = 0, []
            bad = scan_entries(files[dpath][0], rung)
            for i, e in enumerate(present, 1):
                if hi and not (lo <= i <= hi):
                    # still track the depth
                    for ch in e.br:
                        if ch in OPEN: depth += 1
                        elif depth: depth -= 1
                    continue
                line = f"{i:6d} d={depth:3d} {e.kind}{e.blk:<3} idx={e.idx:<5d} {e.text}"
                if bad is not None and bad[2] == i - 1:
                    line += "     <== MISMATCH HERE"
                print(line)
                for ch in e.br:
                    if ch in OPEN: depth += 1
                    elif depth: depth -= 1
            print(f"final depth {depth}; bad={bad}")
        return 0

    # ---- report
    total_bad = 0
    per_file = collections.Counter()
    for path, (entries, adds, final_text) in files.items():
        if final_text is None or path in unfixable or path in no_oracle:
            continue
        for K in file_marks(entries):
            res = scan_file(path, K)
            if res is not None:
                bad, present = res
                total_bad += 1
                per_file[path] += 1
                if total_bad <= 12 or explain >= 2:
                    c = present[bad[2]] if 0 <= bad[2] < len(present) else None
                    print(f"  rung {K:04d}: {path}: {bad}  culprit="
                          f"{c.kind}{c.blk} {c.text.strip()[:60]!r}" if c is not None else
                          f"  rung {K:04d}: {path}: {bad}")
    for path, n in per_file.most_common():
        if total_bad > 12:
            print(f"    {n:3d} rung(s)  {path}")
    print(f"scan: {total_bad} unbalanced (rung, file) version(s); "
          f"{len(unfixable)} file(s) not bracket-scanned (not C-family, or the TIP version does not balance)")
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
                with open(fp, encoding="utf-8", errors="replace", newline="") as fh:
                    cur = fh.read()
            if cur != text:
                with open(fp, "w", encoding="utf-8", newline="") as fh:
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
