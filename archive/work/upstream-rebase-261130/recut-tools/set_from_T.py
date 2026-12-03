#!/usr/bin/env python3
"""Write FILE as it stood after BLOCK in the new chain, using the oracle tree as the source.

The state after block N is  T  minus the lines blocks N+1..last ADD  (plus the lines they REMOVE,
re-inserted).  For every file in this set the later blocks only add lines, so this is exact.
usage: set_from_T.py FILE BLOCK [ORACLE]
"""
import sys, glob, os, subprocess, re

f, block = sys.argv[1], sys.argv[2]
oracle = sys.argv[3] if len(sys.argv) > 3 else "3f8f8aa25"
T = subprocess.run(["git", "show", f"{oracle}:{f}"], capture_output=True, text=True, check=True).stdout
lines = T.split("\n")
if lines and lines[-1] == "":
    lines.pop()

ALL = [os.path.basename(p)[:4] for p in sorted(glob.glob(os.path.expanduser("~/llama-cpp-rdna-boosts/patches/0*.patch")))]
later = ALL[ALL.index(block) + 1:]

def hunks_of(patch, path):
    cur, out = None, []
    hunk = None
    for line in open(patch, errors="replace"):
        if line.startswith("diff --git "):
            cur = None
        elif line.startswith("+++ b/"):
            cur = line[6:].strip()
        elif cur == path and line.startswith("@@"):
            hunk = []
            out.append(hunk)
        elif hunk is not None and cur == path:
            if line[:1] in ("+", "-", " ") or line.strip() == "":
                hunk.append(line.rstrip("\n") if line.strip() else "")
    return out

def strip_hunk(lines, hunk):
    """Reverse-apply one hunk: locate its post-image run and swap in the pre-image run."""
    pre  = [l[1:] for l in hunk if l[:1] in ("-", " ")]
    post = [l[1:] for l in hunk if l[:1] in ("+", " ")]
    pre  = [l[1:] if False else l for l in pre]
    # runs of changed lines, with growing context, tried widest first
    for width in (3, 2, 1, 0):
        i = 0
        while i < len(hunk):
            if hunk[i][:1] == "+":
                j = i
                while j < len(hunk) and hunk[j][:1] == "+":
                    j += 1
                added = [l[1:] for l in hunk[i:j]]
                # context available inside the hunk
                cpre  = [l[1:] for l in hunk[max(0, i - width):i] if l[:1] == " "]
                cpost = [l[1:] for l in hunk[j:j + width] if l[:1] == " "]
                needle = cpre + added + cpost
                hits = [k for k in range(len(lines) - len(needle) + 1) if lines[k:k + len(needle)] == needle]
                if len(hits) == 1:
                    k = hits[0] + len(cpre)
                    del lines[k:k + len(added)]
                    return True
                i = j
            else:
                i += 1
    return False

failed = []
for blk in reversed(later):
    for p in glob.glob(os.path.expanduser(f"~/llama-cpp-rdna-boosts/patches/{blk}-*.patch")):
        for hunk in reversed(hunks_of(p, f)):
            if not any(l[:1] == "+" for l in hunk):
                continue
            if not strip_hunk(lines, hunk):
                failed.append((blk, [l for l in hunk if l[:1] == "+"][:2]))

out = "\n".join(lines) + "\n"
open(f, "w").write(out)
print(f"{f}: written as after block {block} ({len(lines)} lines); dropped lines from {','.join(later)}")
if failed:
    print(f"  WARNING: {len(failed)} hunk(s) could not be reverse-applied:")
    for blk, ls in failed[:6]:
        print(f"    [{blk}] {ls}")
