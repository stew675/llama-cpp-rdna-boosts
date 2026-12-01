#!/usr/bin/env python3
"""Replay a patch's own (base -> post) delta onto the current side of a diff3 conflict.

Insertions are anchored on the nearest preceding base context line (or the following one when the
insert sits at the region start); replacements/deletions are matched on their base lines, widest
context first.  A region is only rewritten when every op is placed unambiguously -- anything else
stays a conflict for a human, and the script says so.
"""
import sys, difflib

def parse(text):
    regions, pos = [], 0
    while True:
        j = text.find("<<<<<<<", pos)
        if j < 0:
            break
        b = text.find("|||||||", j)
        m = text.find("=======", b)
        e = text.find(">>>>>>>", m)
        e_end = text.find("\n", e) + 1
        assert -1 not in (b, m, e), "no base section: conflictStyle must be diff3"
        cur  = text[text.find("\n", j) + 1:b].split("\n")[:-1]
        base = text[text.find("\n", b) + 1:m].split("\n")[:-1]
        post = text[text.find("\n", m) + 1:e].split("\n")[:-1]
        regions.append((j, e_end, cur, base, post))
        pos = e_end
    return regions

def find_all(hay, needle):
    n, out = len(needle), []
    if n == 0:
        return out
    for i in range(len(hay) - n + 1):
        if hay[i:i + n] == needle:
            out.append(i)
    return out

def run_at(hay, needle, start=0):
    if not needle:
        return None
    n = len(needle)
    for i in range(start, len(hay) - n + 1):
        if hay[i:i + n] == needle:
            return i
    return None

def replay(cur, base, post):
    ops = [o for o in difflib.SequenceMatcher(None, base, post, autojunk=False).get_opcodes() if o[0] != "equal"]
    out = list(cur)
    for tag, i1, i2, j1, j2 in ops:
        old, new = base[i1:i2], post[j1:j2]
        if tag == "insert" or not old:
            # anchor on the preceding base line, else on the following one
            placed = False
            for width in (4, 3, 2, 1):
                pre = base[max(0, i1 - width):i1]
                if pre and pre[0].strip():
                    hits = find_all(out, pre)
                    if len(hits) == 1:
                        at = hits[0] + len(pre)
                        out[at:at] = new
                        placed = True
                        break
            if not placed:
                for width in (4, 3, 2, 1):
                    nxt = base[i2:i2 + width]
                    if nxt and nxt[-1].strip():
                        hits = find_all(out, nxt)
                        if len(hits) == 1:
                            out[hits[0]:hits[0]] = new
                            placed = True
                            break
            if not placed:
                return None
            continue
        # replace / delete: match with growing context, then swap the middle
        placed = False
        for width in (4, 3, 2, 1, 0):
            pre  = base[max(0, i1 - width):i1] if width else []
            postc = base[i2:i2 + width] if width else []
            needle = pre + old + postc
            hits = find_all(out, needle)
            if len(hits) == 1:
                at = hits[0] + len(pre)
                out[at:at + len(old)] = new
                placed = True
                break
        if not placed:
            return None
    return out

def main():
    f = sys.argv[1]
    text = open(f).read()
    regs = parse(text)
    if not regs:
        print(f"{f}: no conflicts")
        return 0
    out, pos, bad = [], 0, 0
    for (j, e_end, cur, base, post) in regs:
        out.append(text[pos:j])
        res = replay(cur, base, post)
        if res is None:
            bad += 1
            out.append(text[j:e_end])
        else:
            out.append("\n".join(res) + "\n")
        pos = e_end
    out.append(text[pos:])
    new = "".join(out)
    if bad:
        print(f"{f}: {len(regs)} region(s), {bad} NEED A HUMAN")
    else:
        print(f"{f}: {len(regs)} region(s) resolved")
    open(f, "w").write(new)
    return 1 if bad else 0

sys.exit(main())
