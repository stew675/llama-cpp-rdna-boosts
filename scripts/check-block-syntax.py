#!/usr/bin/env python3
"""check-block-syntax.py -- does every block rung's tree PARSE?  (TODO #422, validate-set.sh check 13)

WHY THIS EXISTS
    A block is a LAYER (`AGENTS.md`, *Block numbering*): one TU may receive hunks from several blocks, and a block
    tree is never built (r332).  That model has one failure mode nothing else can see: a layer split that cuts
    *through* a construct.  If block N adds `if (x) {` and block N+3 adds the matching `}`, then every rung in
    between holds a file that does not parse -- while the SHIPPED set (the last rung) balances and builds, so no
    compile, gate or release check notices.

    r383 shipped 434 such (rung, file) versions (TODO #422): a `git am`/rebase that touches one of those files
    meets a conflict whose cause is hundreds of lines away, and `scripts/gate-per-block-build.sh` (the bisect
    tool) blames the block that finally closes the construct for a file nobody changed there.

WHAT IT CHECKS
    For every block commit of the applied chain (HEAD~n_default..HEAD), every text file that commit CHANGES is
    lexed -- comments, string literals (raw strings included) and char literals are stripped, then `{}`, `[]`,
    `()` nesting must never go negative and must end at zero.  A file whose TIP version does not balance is
    reported as EXCLUDED, never as a pass: that is a preprocessor-conditional false positive (a `#if`/`#else`
    pair with different bracket counts) or an upstream file, and the scan cannot judge it.  The exclusion count
    is printed so a shrinking oracle is visible.

    A rung is only scanned for the files it changes, so the cost is the delivery's own size, not (rungs x tree).

THE RATCHET
    The default is the ratchet, exactly like `check-block-closure.py`: fail only when the count GROWS above
    `RATCHET_BAD` (the count the current set reads), so a NEW split construct fails immediately and the
    pre-existing residue does not redden every push.  `--strict` / `BLOCK_SYNTAX_STRICT=1` requires zero, which
    is the acceptance form for the re-cut that repairs the residue.  Lowering `RATCHET_BAD` belongs in the
    commit that repairs a file, and `scripts/recut-chain.py` is the tool that does the repair (ownership only:
    the tip tree never moves).

USAGE
    ./scripts/check-block-syntax.py --repo ~/llama.cpp --base 81a22ceb7            # ratchet
    ./scripts/check-block-syntax.py --repo ~/llama.cpp --base 81a22ceb7 --strict   # zero
    ./scripts/check-block-syntax.py --repo ~/llama.cpp --base 81a22ceb7 --list     # print every row
Exit: 0 = at/below the ratchet, 1 = above it (or any row under --strict), 2 = usage error.
"""
import argparse
import os
import re
import subprocess
import sys




def strip_literals(code):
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


def bracket_error(code):
    """-> None when the file's brackets nest and close, else a one-line description."""
    stripped = strip_literals(code)
    stack = []
    ln = 1
    for ch in stripped:
        if ch == "\n":
            ln += 1
            continue
        if ch in "{[(":
            stack.append((ch, ln))
        elif ch in PAIRS:
            if not stack or stack[-1][0] != PAIRS[ch]:
                return f"line {ln}: unmatched {ch!r}"
            stack.pop()
    if stack:
        ch, l = stack[-1]
        return f"line {l}: unclosed {ch!r} ({len(stack)} open at EOF)"
    return None


TEXT_EXT = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".m", ".mm", ".inc")

# The ratchet: the count the r383 re-cut's residue reads today (TODO #422).  Lowering it belongs in the commit
# that repairs a file; `scripts/recut-chain.py` is the repair tool.
RATCHET_BAD = 422


def git(repo, *args, check=True):
    p = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, errors="replace")
    if check and p.returncode != 0:
        raise SystemExit(f"error: git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def show(repo, rev, path):
    p = subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True, text=True, errors="replace")
    return None if p.returncode != 0 else p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tip", default="HEAD")
    ap.add_argument("--strict", action="store_true", default=os.environ.get("BLOCK_SYNTAX_STRICT") == "1")
    ap.add_argument("--ratchet", type=int, default=RATCHET_BAD)
    ap.add_argument("--list", action="store_true", help="print every row (default: the first 25)")
    a = ap.parse_args()

    tip = git(a.repo, "rev-parse", a.tip).strip()
    base = git(a.repo, "rev-parse", a.base).strip()
    chain = [l.split(" ", 1) for l in git(a.repo, "log", "--first-parent", "--reverse", "--format=%H %s",
                                          f"{base}..{tip}").strip().split("\n") if l]
    if not chain:
        print("error: no block commits between the base and the tip", file=sys.stderr)
        return 2

    rows = []
    excluded = {}
    for sha, subj in chain:
        m = re.match(r'rdna-boosts: block (\d{4}):', subj)
        label = m.group(1) if m else sha[:9]
        files = git(a.repo, "diff", "--name-only", "--no-renames", f"{sha}^", sha).split()
        for path in files:
            if not path.endswith(TEXT_EXT):
                continue
            text = show(a.repo, sha, path)
            if text is None:
                continue
            err = bracket_error(text)
            if err is None:
                continue
            tip_text = show(a.repo, tip, path)
            if tip_text is not None and bracket_error(tip_text) is not None:
                excluded[path] = bracket_error(tip_text)
                continue
            rows.append((label, path, err))

    shown = rows if a.list else rows[:25]
    for label, path, err in shown:
        print(f"  rung {label}  {path}: {err}")
    if len(rows) > len(shown):
        print(f"  ... {len(rows) - len(shown)} more row(s), --list prints every one")

    print(f"BLOCK_SYNTAX: {len(rows)} unbalanced (rung, file) version(s); "
          f"{len(excluded)} file(s) EXCLUDED (the tip version does not balance: preprocessor conditionals)")
    for path, err in list(excluded.items())[:6]:
        print(f"    excluded {path}: {err}")

    if a.strict:
        if rows:
            print("FAIL (strict: a block rung's tree must parse)", file=sys.stderr)
            return 1
        return 0
    if len(rows) > a.ratchet:
        print(f"FAIL: {len(rows)} > ratchet {a.ratchet} -- this re-cut introduced a construct split across blocks. "
              f"Re-cut with scripts/recut-chain.py (ownership only; the tip tree cannot move).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
