#!/usr/bin/env python3
"""recut-s1.py -- re-cut `patches/` for the S1 policy/TU split, block by block.

WHY THIS EXISTS.  S1 moves the FA runtime policy out of `fattn-rdna.cuh` into
`fattn-rdna-policy.{cuh,cu}`.  Five blocks add lines to that header today (0000 creates it; 0001, 0004, 0012
and 0016 edit it), and a block is a LAYER: its commit must carry ITS OWN lines, so the move has to be replayed
at every rung, not applied once at the tip.  `AGENTS.md` puts no build requirement on an intermediate rung
(r332), so a rung only has to APPLY -- which is what makes this a mechanical, scriptable re-cut.

HOW.  For each of the five rungs it
  1. materialises the rung's `fattn-rdna.cuh` by applying the patches' own hunks in order,
  2. runs `tools/split-policy.py` on it -- the same self-tested transformation as the tip,
  3. replaces that patch's `fattn-rdna.cuh` section with a diff of the three files between rung N-1 and rung N.
Every other section of every patch is copied through untouched.

VERIFIED BY.  `scripts/apply-all.sh` on a fresh checkout at `release.json.base`: the applied tip's three files
must equal the prototype's.  `--proto DIR` does that check here (cheaper); `--out` alone does not.

USAGE
    split-policy.py --self-test                     # first: is the transformation trustworthy?
    recut-s1.py --repo ~/llama-cpp-rdna-boosts --out DIR [--proto DIR]

EXIT: 0 ok, 1 a rung failed or the tip is wrong, 2 setup error.
"""

import argparse
import difflib
import os
import shutil
import subprocess
import sys
import tempfile

HDR = "ggml/src/ggml-cuda/"
FILES = ("fattn-rdna.cuh", "fattn-rdna-policy.cuh", "fattn-rdna-policy.cu")
TARGET = HDR + "fattn-rdna.cuh"


def section(text, path):
    """The `diff --git` section for `path`, or None."""
    out, inf = [], False
    for ln in text.split("\n"):
        if ln.startswith("diff --git "):
            inf = ln.split(" b/", 1)[-1] == path
            if inf:
                out = [ln]
            continue
        if inf:
            out.append(ln)
    return "\n".join(out) if out else None


def strip_section(text, path):
    out, inf = [], False
    for ln in text.split("\n"):
        if ln.startswith("diff --git "):
            inf = ln.split(" b/", 1)[-1] == path
        if not inf:
            out.append(ln)
    return "\n".join(out)


def unified(old, new, path):
    """A `git diff` section taking `path` from `old` (None = absent) to `new`."""
    a = [] if old is None else old.split("\n")
    b = new.split("\n")
    if a and a[-1] == "":
        a = a[:-1]
    if b and b[-1] == "":
        b = b[:-1]
    body = list(difflib.unified_diff(a, b, fromfile="/dev/null" if old is None else "a/" + path,
                                     tofile="b/" + path, n=3, lineterm=""))
    if not body:
        return None
    head = ["diff --git a/%s b/%s" % (path, path)]
    if old is None:
        body[0] = "--- /dev/null"
        head.append("new file mode 100644")
    head += body
    return "\n".join(head) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--proto", help="a directory holding the prototype's three files, for the tip check")
    args = ap.parse_args()

    repo = os.path.abspath(os.path.expanduser(args.repo))
    here = os.path.dirname(os.path.abspath(__file__))
    splitter = os.path.join(here, "split-policy.py")
    pat = os.path.join(repo, "patches")
    if not os.path.isdir(pat):
        print("recut: no patches/ under " + repo, file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)
    names = sorted(f for f in os.listdir(pat) if f.endswith(".patch"))
    # REFUSE an already-re-cut set: this tool replays the pre-split header, so feeding it its own output makes
    # every rung meaningless (it produced an empty tip).
    for f in names:
        if "fattn-rdna-policy" in open(os.path.join(pat, f), errors="replace").read():
            raise SystemExit("recut-s1: patches/ already carries the S1 split (%s) -- restore the original set "
                             "first (`git show <r507-commit>:patches/<file>`)" % f)

    tmp = tempfile.mkdtemp(prefix="recut-s1.")
    try:
        work = os.path.join(tmp, "work")
        os.makedirs(os.path.join(work, HDR))
        subprocess.run(["git", "init", "-q", work], check=True)
        cur = os.path.join(work, TARGET)

        state = {f: None for f in FILES}   # the SPLIT state (the three files)
        orig = None                        # the rung's UNSPLIT fattn-rdna.cuh -- what the next patch applies to
        for p in names:
            text = open(os.path.join(pat, p), errors="replace").read()
            if section(text, TARGET) is None:
                shutil.copy2(os.path.join(pat, p), os.path.join(args.out, p))
                continue

            # 1. the rung's fattn-rdna.cuh: this patch applied to the previous rung
            if os.path.exists(cur):
                os.unlink(cur)
            if orig is not None:
                open(cur, "w").write(orig)
            r = subprocess.run(["git", "-C", work, "apply", "-p1", "--include=" + TARGET,
                                os.path.join(pat, p)], capture_output=True, text=True)
            if r.returncode != 0:
                print("recut: %s: git apply failed: %s" % (p, r.stderr.strip()), file=sys.stderr)
                return 1
            rung = open(cur).read()
            orig = rung
            if not rung.strip():
                print("recut: %s left %s empty" % (p, TARGET), file=sys.stderr)
                return 1

            # 2. split it
            outd = os.path.join(tmp, "rung")
            shutil.rmtree(outd, ignore_errors=True)
            subprocess.run([sys.executable, splitter, cur, "--out", outd], check=True,
                           stdout=subprocess.DEVNULL)
            new = {f: open(os.path.join(outd, f)).read() for f in FILES}

            # 3. the patch, with its fattn-rdna.cuh section replaced by the three-file diff
            secs = []
            for f in FILES:
                d = unified(state[f], new[f], HDR + f)
                if d:
                    secs.append(d)
            spliced = strip_section(text, TARGET).rstrip("\n") + "\n"
            if spliced.strip():
                spliced += "\n"
            spliced += "\n".join(secs)
            if not spliced.endswith("\n"):
                spliced += "\n"
            open(os.path.join(args.out, p), "w").write(spliced)
            state = new

        print("recut: %d patches -> %s" % (len(names), args.out))
        if args.proto:
            want = {f: open(os.path.join(args.proto, f)).read() for f in FILES}
            bad = [f for f in FILES if want[f] != state[f]]
            if bad:
                print("recut: TIP MISMATCH against %s: %s" % (args.proto, ", ".join(bad)), file=sys.stderr)
                import difflib as dl
                for f in bad:
                    print("".join(list(dl.unified_diff(want[f].split("\n"), state[f].split("\n"),
                                                       "prototype", "recut", n=2, lineterm=""))[:40]))
                return 1
            print("recut: tip matches the prototype (%d files, byte-equal)" % len(FILES))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
