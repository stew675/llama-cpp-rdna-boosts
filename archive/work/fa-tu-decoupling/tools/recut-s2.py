#!/usr/bin/env python3
"""recut-s2.py -- re-cut `patches/` for the S2 `common.cuh` split, block by block.

Same problem as `recut-s1.py`, one file wider: S2 moves 14 delivery functions out of `common.cuh` into
`common-rdna-host.cuh` / `common-rdna-dev.cuh` **and** adds one `#include` line to 19 call sites.  A block is a
LAYER (`AGENTS.md`), so each block must keep carrying ITS OWN lines: the move is replayed at every rung that
contributes to it, and each include line is added by the earliest block that touches its file.

Rungs touched: the 4 that add one of the 14 definitions (`0000`, `0001`, `0003`, `0011`) and the ones that must
carry an include line (`0000`, `0001`, `0006`, `0007`).  Everything else is copied through unchanged.

The transform per rung is `tools/split-common.py --tolerant` (the same self-tested extraction as the tip) plus
the tip's include plan, so the result is reproducible and the applied tip is verified byte-equal to the
transformed tree.

USAGE
    recut-s2.py --repo ~/llama-cpp-rdna-boosts --out DIR [--proto DIR]

EXIT: 0 ok, 1 a rung failed or the tip differs, 2 setup error.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CDCUDA = "ggml/src/ggml-cuda/"
NEW = ("common-rdna-host.cuh", "common-rdna-dev.cuh")
CALLERS = """dsv4-hc.cu gated_delta_net.cu gdn-conv.cu ggml-cuda-slab.cu ggml-cuda-try-fuse.cu ggml-cuda.cu
hc-mix.cu hyperconn.cu mmb.cu mmq.cu mmvq.cu moe-expert-cache.cu norm.cu ssm-scan.cu unary.cu
fattn-tile.cuh fattn-tile-gqa6-fold.cuh""".split()


def include_plan(cuda):
    """{file: [header, ...]} for the TIP -- the rung-independent plan (an early include of a header that is
    still small is harmless, and it keeps every rung's include set identical to the shipped one)."""
    out = subprocess.run([sys.executable, os.path.join(HERE, "split-common.py"), "--includes", cuda],
                         capture_output=True, text=True)
    plan = {}
    for line in out.stdout.strip().split("\n"):
        if not line.strip():
            continue
        f, hdrs = line.split("\t")
        plan[f] = hdrs.split(",")
    return plan


def anchor(lines):
    """The last `#include` of the file's PROLOGUE at preprocessor depth 0 (see split-common.py's docstring)."""
    depth = 0
    last = None
    for i, l in enumerate(lines):
        st = l.strip()
        if re.match(r"#\s*if", st):
            depth += 1
            continue
        if re.match(r"#\s*endif", st):
            depth -= 1
            continue
        if depth:
            continue
        if re.match(r"#include\b", st):
            if re.match(r'#include\s+"(ggml-cuda/)?common\.cuh"', st):
                return i
            last = i
            continue
        if not st or st.startswith(("//", "/*", "*")) or st.startswith("#"):
            continue
        break
    return last


def transform(workdir, plan):
    """Rewrite `workdir` into its S2 state: split common.cuh, then add the includes (idempotent)."""
    cur = os.path.join(workdir, CDCUDA)
    out = os.path.join(workdir, ".split")
    shutil.rmtree(out, ignore_errors=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "split-common.py"),
                        os.path.join(cur, "common.cuh"), "--out", out, "--tolerant"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("recut-s2: split-common failed: " + r.stderr.strip())
    for f in ("common.cuh",) + NEW:
        shutil.copy(os.path.join(out, f), os.path.join(cur, f))
    shutil.rmtree(out, ignore_errors=True)
    for f, hdrs in plan.items():
        p = os.path.join(cur, f)
        if not os.path.exists(p):
            continue
        s = open(p).read()
        for h in hdrs:
            inc = '#include "%s"' % h
            if inc in s:
                continue
            lines = s.split("\n")
            a = anchor(lines)
            if a is None:
                continue
            lines.insert(a + 1, inc)
            s = "\n".join(lines)
        open(p, "w").write(s)


def section(text, path):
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
    import difflib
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
    ap.add_argument("--proto", help="directory holding the transformed tip, for the byte-equal check")
    ap.add_argument("--base", help="the fork point (default: release.json base) in the fork checkout")
    args = ap.parse_args()

    repo = os.path.abspath(os.path.expanduser(args.repo))
    pat = os.path.join(repo, "patches")
    os.makedirs(args.out, exist_ok=True)
    plan = include_plan(os.path.expanduser("~/llama.cpp"))
    watched = [CDCUDA + "common.cuh"] + [CDCUDA + f for f in NEW] + \
              [CDCUDA + f for f in CALLERS if f in plan]
    names = sorted(f for f in os.listdir(pat) if f.endswith(".patch"))
    # REFUSE an already-re-cut set: the tool must read the ORIGINAL patches (it replays the move at every rung),
    # and feeding it its own output produces include hunks that cannot apply (found the hard way).
    for f in names:
        if "common-rdna-host.cuh" in open(os.path.join(pat, f), errors="replace").read():
            raise SystemExit("recut-s2: patches/ already carries the S2 split (%s) -- restore the original set "
                             "first (`git checkout -- patches/`)" % f)

    import json
    fork = os.path.expanduser("~/llama.cpp")
    base = args.base or json.load(open(os.path.join(repo, "release.json")))["base"]

    tmp = tempfile.mkdtemp(prefix="recut-s2.")
    try:
        work = os.path.join(tmp, "work")
        os.makedirs(os.path.join(work, CDCUDA))
        subprocess.run(["git", "init", "-q", work], check=True)
        # the rung-0 state is the UPSTREAM content at the fork point: most watched files already exist there,
        # so a patch that modifies one cannot apply to an empty directory (`git apply: No such file or directory`)
        orig = {}
        for p in watched:
            r = subprocess.run(["git", "-C", fork, "show", base + ":" + p], capture_output=True, text=True)
            orig[p] = r.stdout if r.returncode == 0 else None

        # TWO trees, because the patches are cut against the UNTRANSFORMED text and must keep applying there:
        #   orig/  the rung chain as it is today (patches apply here, in order)
        #   xf/    the same rung, transformed (what the new patch has to produce)
        # The new patch for a rung is diff(xf_{i-1}, xf_i) over the watched paths.
        origdir = os.path.join(tmp, "orig")
        xfdir = os.path.join(tmp, "xf")
        xf_state = {}
        for p in watched:
            fp = os.path.join(origdir, p)
            if orig[p] is not None:
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                open(fp, "w").write(orig[p])
        subprocess.run(["git", "-C", origdir, "init", "-q"], check=True)
        # The state BEFORE the first patch is the UNTRANSFORMED fork point: the applied chain accumulates the
        # transformation, so patch 1 must carry transform(base) as well as its own changes.  (Initialising this
        # to transform(base) instead makes every include line disappear from the chain -- found by apply-all
        # failing at `mmvq.cu:6`.)
        xf_state = dict(orig)

        for name in names:
            text = open(os.path.join(pat, name), errors="replace").read()
            touched = [p for p in watched if section(text, p)]
            if touched:
                cmd = ["git", "-C", origdir, "apply", "-p1"]
                for p in touched:
                    cmd.append("--include=" + p)
                cmd.append(os.path.join(pat, name))
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode != 0:
                    print("recut-s2: %s: git apply failed (%s):\n%s"
                          % (name, " ".join(cmd), r.stderr.strip()), file=sys.stderr)
                    return 1
                for p in touched:
                    fp = os.path.join(origdir, p)
                    orig[p] = open(fp).read() if os.path.exists(fp) else None

            shutil.rmtree(xfdir, ignore_errors=True)
            shutil.copytree(origdir, xfdir)
            transform(xfdir, plan)
            before = xf_state
            after = {}
            for p in watched:
                fp = os.path.join(xfdir, p)
                after[p] = open(fp).read() if os.path.exists(fp) else None
            xf_state = after

            secs = []
            for p in watched:
                if before[p] is None and after[p] is None:
                    continue                       # the file does not exist at this rung yet
                d = unified(before[p], after[p], p)
                if d:
                    secs.append(d)
            spliced = text
            for p in watched:
                if section(spliced, p):
                    spliced = strip_section(spliced, p)
            spliced = spliced.rstrip("\n") + "\n"
            if secs:
                spliced += "\n" + "\n".join(secs)
                if not spliced.endswith("\n"):
                    spliced += "\n"
            open(os.path.join(args.out, name), "w").write(spliced)

        print("recut-s2: %d patches -> %s  (%d watched paths, %d include targets)"
              % (len(names), args.out, len(watched), len(plan)))
        state = xf_state
        if args.proto:
            bad = []
            for p in watched:
                want = os.path.join(args.proto, os.path.basename(p))
                if not os.path.exists(want):
                    continue
                got = state[p] or ""
                exp = open(want).read()
                if got != exp:
                    bad.append(os.path.basename(p))
                    import difflib as dl
                    for ln in list(dl.unified_diff(exp.split("\n"), got.split("\n"),
                                                   "prototype", "recut", n=1, lineterm=""))[:12]:
                        print("       " + ln[:120], file=sys.stderr)
            if bad:
                print("recut-s2: TIP MISMATCH: " + ", ".join(bad), file=sys.stderr)
                return 1
            print("recut-s2: tip matches the transformed tree (%d files byte-equal)" % len(watched))
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
