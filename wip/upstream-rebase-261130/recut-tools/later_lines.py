#!/usr/bin/env python3
"""Print the lines a set of blocks ADDS to FILE (from their patches), so a region can be checked for
later-block content."""
import sys, glob, os
f, blocks = sys.argv[1], sys.argv[2].split(",")
for b in blocks:
    for p in glob.glob(os.path.expanduser(f"~/llama-cpp-rdna-boosts/patches/{b}-*.patch")):
        cur = None; adds = []
        for line in open(p, errors="replace"):
            if line.startswith("diff --git "):
                cur = line.split(" b/")[-1].strip()
            elif line.startswith("+++ b/"):
                cur = line[6:].strip()
            elif cur == f and line.startswith("+") and not line.startswith("+++"):
                adds.append(line[1:].rstrip("\n"))
        if adds:
            print(f"--- block {b}: {len(adds)} added line(s) to {f}")
            for a in adds[:200]:
                print("   ", a[:100])
