#!/usr/bin/env python3
"""Splice the oracle into conflict region IDX of FILE, anchored on the WORKING FILE's surrounding
context (widened until unique in the oracle), then drop the lines later blocks contribute.

usage: splice2.py FILE IDX [LATERBLOCKS]
"""
import sys, glob, os, subprocess
f, idx = sys.argv[1], int(sys.argv[2])
later = [b for b in (sys.argv[3].split(",") if len(sys.argv) > 3 else []) if b]
T = subprocess.run(["git","show","3f8f8aa25:"+f],capture_output=True,text=True).stdout
Tlines = T.split("\n")
s = open(f).read()

# locate the region
pos, n = 0, 0
while True:
    j = s.find("<<<<<<<", pos)
    if j < 0: sys.exit(f"{f}: no region {idx}")
    b = s.find("|||||||", j); m = s.find("=======", b); e = s.find(">>>>>>>", m)
    e_end = s.find("\n", e) + 1
    n += 1
    if n == idx: break
    pos = e_end

def ctx_before(text, at, k):
    lines, p = [], at
    while len(lines) < k:
        p2 = text.rfind("\n", 0, max(p - 1, 0))
        if p2 < 0: break
        line = text[p2 + 1:p]
        p = p2 + 1
        if line.strip(): lines.insert(0, line)
        else: lines.insert(0, line)   # keep blanks: they are part of the run
    return lines

def ctx_after(text, at, k):
    lines, p = [], at
    while len(lines) < k:
        p2 = text.find("\n", p)
        if p2 < 0: break
        line = text[p:p2]
        p = p2 + 1
        if line.strip(): lines.append(line)
        else: lines.append(line)
    return lines

def unique_run(lines, Tlines):
    for w in range(len(lines), 0, -1):
        for start in range(0, len(lines) - w + 1):
            run = lines[start:start + w]
            if not any(l.strip() for l in run):
                continue
            hits = [i for i in range(len(Tlines) - w + 1) if Tlines[i:i + w] == run]
            if len(hits) == 1:
                return hits[0], w
    return None, 0

pre_lines = ctx_before(s, j, 6)
post_lines = ctx_after(s, e_end, 6)
pre_at, pre_w = unique_run(pre_lines, Tlines)
post_at, post_w = unique_run(post_lines, Tlines)
if pre_at is None or post_at is None:
    sys.exit(f"{f}[{idx}]: no unique anchor (pre={pre_at} post={post_at})")
st = pre_at + pre_w
en = post_at
if en <= st:
    sys.exit(f"{f}[{idx}]: anchors do not order (pre ends at {st}, post starts at {en})")
slice_lines = Tlines[st:en]

dropped = []
for blk in later:
    for p in glob.glob(os.path.expanduser(f"~/llama-cpp-rdna-boosts/patches/{blk}-*.patch")):
        curf = None
        for line in open(p, errors="replace"):
            if line.startswith("diff --git "):
                curf = line.split(" b/")[-1].strip()
            elif line.startswith("+++ b/"):
                curf = line[6:].strip()
            elif curf == f and line.startswith("+") and not line.startswith("+++"):
                lit = line[1:].rstrip("\n")
                if lit.strip() and lit in slice_lines:
                    slice_lines.remove(lit); dropped.append((blk, lit))

s2 = s[:j] + "\n".join(slice_lines) + "\n" + s[e_end:]
open(f, "w").write(s2)
print(f"{f}[{idx}]: {len(slice_lines)} line(s) spliced (pre w={pre_w}, post w={post_w}), {len(dropped)} later-line(s) dropped")
for blk, lit in dropped[:5]:
    print(f"    dropped [{blk}] {lit[:88]}")
