#!/usr/bin/env python3
"""chain_build.py -- materialise the T7 rung trees from an attribution, and prove the two ends.

The cut is a sequence of commits, one per layer block: rung k = the base tree plus every delivery line whose owner
is at or below k.  This script builds those trees from `owner.tsv` (the added lines) and `del.tsv` (the removed
ones), which `chain.py` produces, and it checks the only two things that can be checked without trusting anybody:

    rung "all owners"  ==  the tip tree      (the attribution lost nothing)
    rung "no owners"   ==  the base tree     (nothing was invented)

Both are byte-for-byte over every touched file.  Renames are treated as delete+add (`--no-renames`): the tree is
content-addressed, so a delete+add at the same rung produces exactly the tree a rename would, and it keeps the
reconstruction a pure per-file walk.

USAGE
    ./chain_build.py --tree ~/llama-restructure --base 919794500 --tip f4fb459d4 (tag `t7-restructured`) \\
                     --owners owner.tsv --del del.tsv --out ~/llama-recut [--verify-only]

EXIT  0 = both ends proved, 1 = a mismatch (the file and the first differing line are printed), 2 = usage.
"""

import argparse, collections, os, re, subprocess, sys

HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')


def _persistent(path):
    """False when `path` (or its nearest existing parent) is on tmpfs."""
    p = os.path.abspath(path)
    while not os.path.isdir(p):
        p = os.path.dirname(p)
    try:
        return subprocess.run(["findmnt", "-no", "FSTYPE", "--target", p], capture_output=True,
                              text=True).stdout.strip() != "tmpfs"
    except FileNotFoundError:
        return not os.path.abspath(path).startswith("/tmp/")


def git(tree, *args):
    return subprocess.run(["git", "-C", tree, *args], check=True, capture_output=True,
                          text=True, errors="replace").stdout


def hunks_of(tree, base, tip):
    """-> {path: (is_created, is_deleted, [(base_start, base_n, tip_start, tip_n)])}  (1-based, -U0)."""
    txt = git(tree, "diff", "-U0", "--no-renames", "--no-color", "--no-ext-diff", base, tip)
    files, cur = {}, None
    for line in txt.split("\n"):
        m = re.match(r'^diff --git a/(\S+) b/(\S+)$', line)
        if m:
            cur = m.group(2)                 # the flags (`new file mode`) come BEFORE the +++ line
            files.setdefault(cur, [False, False, []])
            continue
        m = re.match(r'^\+\+\+ b/(.*)$', line)
        if m:
            cur = m.group(1)
            files.setdefault(cur, [False, False, []])
            continue
        if line.startswith("new file mode") and cur:
            files[cur][0] = True
        if line.startswith("deleted file mode") and cur:
            files[cur][1] = True
        m = HUNK.match(line)
        if m and cur:
            # keep git's own convention: `@@ -a,0 +b,c @@` inserts AFTER base line a, `@@ -a,b +c,0 @@` removes
            # base lines a..a+b-1.  build_file() applies it; nothing is adjusted here (an off-by-one here is
            # exactly the bug the k=0300 end proof caught: 152 files, one line displaced).
            files[cur][2].append((int(m.group(1)), int(m.group(2) or 1), int(m.group(3)), int(m.group(4) or 1)))
    return files


def load_tsv(path, path_col, line_col):
    out = collections.defaultdict(dict)
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) <= line_col:
            continue
        out[f[path_col]][int(f[line_col])] = f[0]
    return out


ARITY = {"0000": 0, "0001": 1, "0002": 2, "0003": 3, "0004": 4, "0005": 5, "0006": 6, "0007": 7, "0008": 8,
         "0009": 9, "0010": 10, "0011": 11, "0012": 12, "0013": 13, "0014": 14, "0015": 15, "0016": 16,
         "0017": 17, "0300": 18}


def build_file(base_text, tip_lines, add_owner, del_owner, hs, k):
    """the file's content at rung k.  Lines keep their terminators (`splitlines(True)`), so the reconstruction is
    byte-exact: a file whose last line has no trailing newline stays that way, and one that does keeps it."""

    def owner_add(ln):
        return ARITY.get(add_owner.get(ln, "0017"), 18)

    out = []
    base = base_text.splitlines(True) if base_text is not None else []
    pos = 0                                     # 0-based index into base
    for bs, bn, ts, tn in hs:
        start = bs - 1 if bn else bs            # a pure insertion sits AFTER base line bs
        out.extend(base[pos:start])
        pos = start
        for i in range(ts, ts + tn):            # the added lines, in file order
            if owner_add(i) <= k:
                out.append(tip_lines[i - 1])
        for i in range(bs, bs + bn):            # the removed lines, still present below their block
            if ARITY.get(del_owner.get(i, "0017"), 18) > k:
                out.append(base[i - 1])
            else:
                pos = i
        if bn:
            pos = bs - 1 + bn
    out.extend(base[pos:])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--tip", required=True)
    ap.add_argument("--owners", required=True)
    ap.add_argument("--dels", required=True)
    ap.add_argument("--out", default=os.path.join(os.environ.get("XDG_CACHE_HOME",
                    os.path.expanduser("~/.cache")), "rdna-boosts", "t7", "rungs"),
                    help="where the rung trees go.  DEFAULT IS A PERSISTENT PATH, not $TMPDIR: the rungs are ~350 MB "
                         "and /tmp is tmpfs on these boxes (RAM, taken from the page cache the models need, and gone "
                         "on the next reboot).  Set ALLOW_TMPFS_OUT=1 to override.")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    # a file's MODE is part of the tree, and a mode-only change has no hunks at all: take it from the tip's index
    # (measured: one file, `generate_cu_files.py`, 100755 throughout, and a reconstructed copy loses the bit)
    modes = {}
    for l in git(a.tree, "ls-tree", "-r", a.tip).split("\n"):
        if not l:
            continue
        meta, path = l.split("\t", 1)
        modes[path] = 0o755 if meta.split()[0] == "100755" else 0o644

    # never write the rungs onto tmpfs unless the caller insists (AGENTS.md: no large artifact in /tmp)
    if not _persistent(a.out):
        if os.environ.get("ALLOW_TMPFS_OUT") != "1":
            print(f"error: --out {a.out} resolves onto tmpfs.  The rung trees are ~350 MB of RAM and vanish on "
                  f"reboot; use a persistent path (the default is ~/.cache/rdna-boosts/t7/rungs) or set "
                  f"ALLOW_TMPFS_OUT=1 to override.", file=sys.stderr)
            return 2
        print(f"note: writing the rungs onto tmpfs at {a.out} (ALLOW_TMPFS_OUT=1)", file=sys.stderr)

    add_owner = load_tsv(a.owners, 1, 2)      # <block> <path> <tip-line> <new>
    del_owner = load_tsv(a.dels, 3, 4)        # <block> <old> <rule> <path> <base-line> <text>
    files = hunks_of(a.tree, a.base, a.tip)

    def show(rev, path):
        try:
            return git(a.tree, "show", f"{rev}:{path}")
        except subprocess.CalledProcessError:
            return None

    # ---- the two end proofs
    bad = 0
    for path, (created, deleted, hs) in sorted(files.items()):
        base = None if created else show(a.base, path)
        tip = None if deleted else show(a.tip, path)
        tip_lines = tip.splitlines(True) if tip is not None else []
        for k, want, label in ((ARITY["0300"], tip, "all owners = tip"), (-1, base, "no owners = base")):
            got = build_file(base, tip_lines, add_owner[path], del_owner[path], hs, k)
            if got is None and want is None:
                continue
            if (got or "") != (want or ""):
                bad += 1
                g = (got or "").splitlines()
                w = (want or "").splitlines()
                i = next((i for i in range(min(len(g), len(w))) if g[i] != w[i]), min(len(g), len(w)))
                print(f"MISMATCH [{label}] {path}: {len(g)} vs {len(w)} line(s), first diff at {i + 1}")
                if i < min(len(g), len(w)):
                    print(f"  got : {g[i][:110]}\n  want: {w[i][:110]}")
    print(f"\n{'FAIL' if bad else 'OK'}: {len(files)} file(s); {bad} end-proof mismatch(es)")
    if bad or a.verify_only:
        return 1 if bad else 0

    # ---- the rungs.  base/tip contents are read ONCE (a `git show` per path per rung is ~24 000 subprocesses)
    cache = {}
    for path, (created, deleted, hs) in files.items():
        cache[path] = (None if created else show(a.base, path),
                       None if deleted else show(a.tip, path))

    for name, k in [("r00-base", -1)] + [(f"r{b}", ARITY[b]) for b in sorted(ARITY, key=ARITY.get)]:
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        n_files = n_del = 0
        missing = []
        for path, (created, deleted, hs) in files.items():
            base, tip = cache[path]
            tip_lines = tip.splitlines(True) if tip is not None else []
            got = build_file(base, tip_lines, add_owner[path], del_owner[path], hs, k)
            if got == "" and (created or deleted):
                got = None            # not created yet / already deleted at this rung
            dst = os.path.join(d, path)
            if got is None:
                n_del += 1
                missing.append(path)
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "w").write(got)
            os.chmod(dst, modes.get(path, 0o644))
            n_files += 1
        # the files a rung DELETES relative to the base are not written; record them for the commit step
        with open(os.path.join(d, ".deleted"), "w") as fh:
            fh.write("\n".join(sorted(missing)) + ("\n" if missing else ""))
        with open(os.path.join(d, ".rung"), "w") as fh:
            fh.write(f"rung={name} block_max={k} files_written={n_files} files_absent={n_del}\n")
        print(f"  {name}: {n_files} written, {n_del} absent")
    print(f"\nwrote {len(ARITY) + 1} rung(s) under {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
