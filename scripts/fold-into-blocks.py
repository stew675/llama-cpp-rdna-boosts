#!/usr/bin/env python3
"""fold-into-blocks.py -- fold an amendment/campaign TIP into an EXISTING block chain without re-owning it.

WHEN TO USE THIS INSTEAD OF scripts/recut-chain.py
    recut-chain.py answers "the whole chain's rung ownership is wrong / a restructure moved lines; re-derive it
    from blame and repair every rung".  Its repair passes are global and are NOT idempotent on an already-recuted
    chain, so running it on an old release chain + a small fold-in branch re-owns UNTOUCHED files and can blow
    the syntax/closure ratchets up (measured at r685: 104 unbalanced / 44 closure against r684's 73 / 17, while a
    minimal fold gives 73 / 17 exactly).

    This tool is the INCREMENTAL operation: keep every old rung tree byte-for-byte, preserve the old rung
    ownership of all untouched lines/files, and apply the new tip's per-file changes at ONE existing block --
    by default the LAST old block that touches that file.  Nothing is re-derived, no repair pass runs, and the
    result is deterministic.  Use recut-chain.py only for a re-base/restructure where old rung ownership really
    must change.

MODEL
    old chain: `<base>..<old-tip>` first-parent commits, every commit subject `rdna-boosts: block NNNN: ...`.
    new tip: any tree-ish whose tree is the desired final applied tree (usually the local campaign/review tip, or
    just its tree sha).
    For each path changed between <old-tip> and <new-tip>:
      * default owner = the LAST old block whose commit touches that path (so no later old block can overwrite
        the fold; the file's old-tip content is already present at that rung and later rungs);
      * a path NO old block touches (e.g. an upstream file the campaign adds lines to) has no default owner and
        needs `--owner PATH=NNNN` (or an `--owner-file` row);
      * an explicit owner may move the change LATER (closure/ordering) but may never precede the last old block
        that touches the file -- this tool deliberately refuses to merge through later old edits; choose a later
        block or use recut-chain.py for a full re-cut.
    Each rung is materialised from the EXACT old block tree, then the active campaign blobs (owner <= rung) are
    written over it; original messages/authors/committer dates are preserved.  The tool refuses to finish unless
    the last rung's tree equals the new tip tree.

USAGE
    git clone --shared <fork> ~/llama-fold && git -C ~/llama-fold checkout <base>
    scripts/fold-into-blocks.py --repo <fork> --base <base> --old-tip <old release tip> \\
        --new-tip <campaign tip or tree> --out-repo ~/llama-fold \\
        [--owner PATH=NNNN ...] [--owner-file FILE] [--fix-whitespace]

    --out-repo omitted = plan only (prints the owner map and validates it, writes nothing).
    --fix-whitespace strips trailing spaces/tabs ONLY on lines the fold adds/changes relative to old-tip (the
    class check-patch-whitespace.sh/make-patches.sh refuse); use it when the campaign patch still carries a
    whitespace-only line.  Re-run check-patch-whitespace.sh / check-block-syntax.py / check-block-closure.py /
    check-rung-file-sets.py / validate-set.sh on the resulting chain and exported patches.

LESSONS (r685, where the fold was 38 files from 13 campaign patches: `bf16-activation-perf`)
    * Do not use recut-chain.py for a fold into existing blocks: it produced 104/44 and redistributed untouched
      files; this last-touch fold produced the same tree with 73/17 (r684's own ratchet values) in seconds.
    * Keep the old rung trees; only replace the files the campaign changed, at their owner block.
    * Use --owner for a file the old chain never touched, and to defer a consumer of a symbol introduced later
      (r685: two `mwr_fold_bf16_add_fused` users moved to `0014`; closure stayed 17 instead of 19).
    * Check whitespace before/with the fold (`--fix-whitespace`); a single trailing-space line would otherwise
      fail make-patches.sh/output whitespace check.
    * Run check-rung-file-sets.py against the previous release; a preserving fold gives 0 unexplained / 0 moved
      and needs NO FILE-SET-RETIREMENTS.tsv rows for churn that never happened.
"""
import argparse
import collections
import difflib
import os
import re
import subprocess
import sys
import tempfile

BLOCK_RE = re.compile(r'rdna-boosts: block (\d{4}):')


def run(repo, *args, check=True, input_text=None, env=None, binary=False):
    p = subprocess.run(["git", "-C", repo, *args], input=input_text, capture_output=True,
                       text=not binary, env=env)
    if check and p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace") if binary else p.stderr
        raise SystemExit(f"error: git {' '.join(args)}: {err.strip()}")
    return p


def out_text(repo, *args):
    return run(repo, *args).stdout


def show_blob(repo, treeish, path):
    p = run(repo, "show", f"{treeish}:{path}", check=False, binary=True)
    return p.stdout if p.returncode == 0 else None


def exists_at(repo, treeish, path):
    return run(repo, "cat-file", "-e", f"{treeish}:{path}", check=False).returncode == 0


def diff_name_status(repo, old, new):
    out = out_text(repo, "diff", "--name-status", "--no-renames", old, new)
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        status, path = line.split("\t", 1)
        rows.append((status, path))
    return rows


def strip_added_line_whitespace(old_bytes, new_bytes):
    """Strip trailing spaces/tabs on lines inserted/replaced by the fold; leave untouched old lines alone."""
    old_text = old_bytes.decode("utf-8", "surrogateescape") if old_bytes is not None else ""
    new_text = new_bytes.decode("utf-8", "surrogateescape")
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)

    def clean(line):
        if line.endswith("\r\n"):
            return line[:-2].rstrip(" \t") + "\r\n"
        if line.endswith("\n"):
            return line[:-1].rstrip(" \t") + "\n"
        return line.rstrip(" \t")

    if old_bytes is None:
        return "".join(clean(l) for l in new_lines).encode("utf-8", "surrogateescape")

    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    changed = set()
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            changed.update(range(j1, j2))
    new_lines = [clean(l) if i in changed else l for i, l in enumerate(new_lines)]
    return "".join(new_lines).encode("utf-8", "surrogateescape")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="fork checkout carrying base + old-tip + new-tip")
    ap.add_argument("--base", required=True, help="base commit of the old chain")
    ap.add_argument("--old-tip", required=True, help="tip commit of the existing (previous release) block chain")
    ap.add_argument("--new-tip", required=True, help="campaign/review tip commit or tree to fold in")
    ap.add_argument("--out-repo", help="existing clean repo carrying --base; omitted = plan only")
    ap.add_argument("--owner", action="append", default=[], metavar="PATH=NNNN",
                    help="explicit owner block for PATH (repeatable); default is the last old block touching PATH")
    ap.add_argument("--owner-file", action="append", default=[], metavar="FILE",
                    help="file with PATH=NNNN lines (comments/# and blank lines ignored); repeatable")
    ap.add_argument("--fix-whitespace", action="store_true",
                    help="strip trailing spaces/tabs on lines the fold inserts/replaces")
    a = ap.parse_args()

    repo = os.path.abspath(a.repo)
    base = out_text(repo, "rev-parse", f"{a.base}^{{commit}}").strip()
    old_tip = out_text(repo, "rev-parse", f"{a.old_tip}^{{commit}}").strip()
    new_tree = out_text(repo, "rev-parse", f"{a.new_tip}^{{tree}}").strip()

    chain = [l.split(" ", 1) for l in out_text(
        repo, "log", "--first-parent", "--reverse", "--format=%H %s", f"{base}..{old_tip}").strip().split("\n") if l]
    if not chain:
        raise SystemExit("error: no commits between --base and --old-tip")
    blocks = []   # [(block_id, sha)]
    for sha, subj in chain:
        m = BLOCK_RE.match(subj)
        if not m:
            raise SystemExit(f"error: --old-tip chain contains a non-block commit {sha[:9]} ({subj}); "
                             f"this tool folds into a clean block chain only (use recut-chain.py for a restructured chain)")
        blocks.append((m.group(1), sha))
    order = {blk: i for i, (blk, _sha) in enumerate(blocks, 1)}

    explicit = {}
    specs = list(a.owner)
    for fn in a.owner_file:
        with open(fn, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                specs.append(line)
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"error: owner spec wants PATH=NNNN, got {spec!r}")
        path, blk = spec.rsplit("=", 1)
        path, blk = path.strip(), blk.strip()
        if blk not in order:
            raise SystemExit(f"error: owner {path}={blk}: {blk} is not a block of this old chain "
                             f"({', '.join(blk for blk, _ in blocks)})")
        explicit[path] = blk

    changes = diff_name_status(repo, old_tip, new_tree)
    if not changes:
        raise SystemExit("error: --old-tip and --new-tip have identical trees; nothing to fold")
    changed_paths = [p for _st, p in changes]
    deleted = [p for st, p in changes if st.startswith("D")]
    if deleted:
        raise SystemExit("error: the new tip deletes path(s) this tool does not fold: " + ", ".join(deleted) +
                         " (use recut-chain.py or fold deletions explicitly)")

    owner_of = {}
    last_of = {}
    group = collections.defaultdict(list)
    for path in sorted(changed_paths):
        touches = []
        for blk, sha in blocks:
            if run(repo, "diff", "--quiet", f"{sha}^", sha, "--", path, check=False).returncode != 0:
                touches.append(blk)
        last = touches[-1] if touches else None
        last_of[path] = last
        if path in explicit:
            owner = explicit[path]
        elif last is not None:
            owner = last
        else:
            raise SystemExit(f"error: {path} is changed by the new tip but NO old block touches it; "
                             f"pass --owner {path}=NNNN to choose its owning block")
        if last is not None and order[owner] < order[last]:
            raise SystemExit(
                f"error: --owner {path}={owner} precedes the last old block {last} that touches the file.  "
                f"This tool preserves rung ownership and cannot merge the fold through later old edits; "
                f"choose an owner >= {last} (default {last}) or use recut-chain.py for a full re-cut.")
        owner_of[path] = owner
        group[owner].append(path)

    print(f"fold plan: {len(changed_paths)} path(s) from {len(blocks)} old block rung(s); "
          f"old tip {old_tip[:9]} -> new tree {new_tree[:13]}")
    for blk, _sha in blocks:
        if group[blk]:
            print(f"  {blk}: {len(group[blk])} file(s)")
            for path in group[blk]:
                note = ""
                if path in explicit:
                    note = f" (explicit; last old touch {last_of[path] or 'none'})"
                print(f"    {path}{note}")

    if not a.out_repo:
        print("plan only (no --out-repo); nothing written")
        return 0

    out = os.path.abspath(a.out_repo)
    if out == repo:
        raise SystemExit("error: --out-repo must be a separate checkout from --repo")
    if not os.path.isdir(os.path.join(out, ".git")):
        raise SystemExit(f"error: --out-repo {out} is not a git repository; clone the fork there and checkout --base")
    if out_text(out, "status", "--porcelain").strip():
        raise SystemExit(f"error: --out-repo {out} has uncommitted changes; it must start clean")
    if run(out, "rev-parse", "--verify", f"{base}^{{commit}}", check=False).returncode != 0:
        raise SystemExit(f"error: --out-repo {out} does not carry --base {base[:9]}; clone/fetch the fork there")

    blobs = {}
    for path in changed_paths:
        old_blob = show_blob(repo, old_tip, path) if exists_at(repo, old_tip, path) else None
        new_blob = show_blob(repo, new_tree, path)
        if new_blob is None:
            raise SystemExit(f"error: {path} exists in the new tree diff but cannot be read from {new_tree}")
        if a.fix_whitespace:
            new_blob = strip_added_line_whitespace(old_blob, new_blob)
        blobs[path] = new_blob

    prev = base
    for idx, (blk, orig) in enumerate(blocks, 1):
        run(out, "read-tree", "--reset", "-u", orig)
        active = [p for b, _ in blocks[:idx] for p in group[b]]
        for path in active:
            fp = os.path.join(out, path)
            os.makedirs(os.path.dirname(fp) or ".", exist_ok=True)
            with open(fp, "wb") as fh:
                fh.write(blobs[path])
        run(out, "add", "-A")
        def meta(fmt, sha=orig):
            return out_text(repo, "log", "-1", f"--format={fmt}", sha).strip()
        env = dict(os.environ,
                   GIT_AUTHOR_NAME=meta("%an"),
                   GIT_AUTHOR_EMAIL=meta("%ae"),
                   GIT_AUTHOR_DATE=meta("%ad"),
                   GIT_COMMITTER_NAME=meta("%cn"),
                   GIT_COMMITTER_EMAIL=meta("%ce"),
                   GIT_COMMITTER_DATE=meta("%cd"))
        msg = out_text(repo, "log", "-1", "--format=%B", orig)
        p = run(out, "commit", "-q", "--allow-empty", "-F", "-", input_text=msg, env=env, check=False)
        if p.returncode != 0:
            raise SystemExit(f"error: commit for rung {blk} failed: {(p.stderr or '').strip()}")
        prev = out_text(out, "rev-parse", "HEAD").strip()
        print(f"  rung {blk} written ({prev[:9]})", flush=True)

    out_tree = out_text(out, "rev-parse", "HEAD^{tree}").strip()
    if a.fix_whitespace:
        if out_tree == new_tree:
            print(f"final tree: {out_tree}  (identical to new tip tree {new_tree})")
        else:
            print(f"final tree: {out_tree}  differs from new tip tree {new_tree[:13]} ONLY through --fix-whitespace "
                  f"(trailing spaces/tabs stripped on folded lines; expected)")
    else:
        print(f"final tree: {out_tree}  expected: {new_tree}  {'MATCH' if out_tree == new_tree else 'MISMATCH'}")
        if out_tree != new_tree:
            raise SystemExit(1)
    print("next: check-patch-whitespace.sh, check-block-syntax.py, check-block-closure.py, "
          "check-rung-file-sets.py, then make-patches.sh / make-release.sh / validate-set.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
