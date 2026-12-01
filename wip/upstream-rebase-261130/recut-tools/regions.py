#!/usr/bin/env python3
"""Compact report of a file's diff3 conflict regions: what the patch ADDS in each one, and whether
the oracle tree (T) still carries those lines."""
import sys, subprocess, difflib
f = sys.argv[1]
T = subprocess.run(["git","show","3f8f8aa25:"+f],capture_output=True,text=True).stdout
s = open(f).read()
pos, n = 0, 0
while True:
    j = s.find("<<<<<<<", pos)
    if j < 0: break
    b = s.find("|||||||", j); m = s.find("=======", b); e = s.find(">>>>>>>", m)
    n += 1
    cur  = s[s.find("\n", j)+1:b].split("\n")[:-1]
    base = s[s.find("\n", b)+1:m].split("\n")[:-1]
    post = s[s.find("\n", m)+1:e].split("\n")[:-1]
    added, removed = [], []
    for tag,i1,i2,j1,j2 in difflib.SequenceMatcher(None, base, post, autojunk=False).get_opcodes():
        if tag == "equal": continue
        added += post[j1:j2]; removed += base[i1:i2]
    inT = [l for l in added if l.strip() and l in T]
    print(f"[{n}] cur={len(cur)} base={len(base)} post={len(post)}  +{len(added)} -{len(removed)}   added-in-T: {len(inT)}/{len([l for l in added if l.strip()])}")
    for l in added[:8]:
        mark = "T" if (l.strip() and l in T) else " "
        print(f"    {mark}| {l[:96]}")
    if len(added) > 8: print(f"      ... {len(added)-8} more added lines")
    if removed:
        for l in removed[:3]: print(f"    -| {l[:96]}")
    pos = s.find("\n", e)+1
