#!/usr/bin/env python3
"""Compare the measured tokens of INVARIANTS.md records before/after the condense.

Usage: check-facts.py ORIGINAL.md REWRITTEN.md [--all]

Splits each file on lines beginning ``## r`` (one section per heading, in file
order) and pairs the sections by index.  For every pair it reports the numeric
and hash tokens present in the original but absent from the rewrite.  A token is
a hex hash (>= 8 chars) or a number (integer/decimal, optional %).  Tokens on
the heading line itself are ignored (a heading may be shortened).

Exit 0 when nothing is missing, 1 otherwise.
"""
import re
import sys

NUM = re.compile(r"\b(?:[0-9a-f]{8,}|[0-9]+(?:\.[0-9]+)?%?)\b", re.I)


def sections(path):
    out = []
    head = None
    body = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("## r"):
            if head is not None:
                out.append((head, "".join(body)))
            head, body = line, []
        else:
            body.append(line)
    if head is not None:
        out.append((head, "".join(body)))
    return out


def toks(text):
    return {t.lower() for t in NUM.findall(text)}


def main():
    orig, new = sys.argv[1], sys.argv[2]
    show_all = "--all" in sys.argv
    a, b = sections(orig), sections(new)
    bad = 0
    if "--whole" in sys.argv:
        missing = sorted(toks("".join(x[1] for x in a)) - toks("".join(x[1] for x in b)),
                         key=lambda x: (len(x), x))
        if missing:
            print("WHOLE-FILE missing: " + " ".join(missing))
            bad = 1
        print(f"sections={len(a)}/{len(b)} whole=yes")
        return 1 if bad else 0
    if len(a) != len(b):
        print(f"SECTION COUNT MISMATCH: original {len(a)} vs rewrite {len(b)}")
        bad = 1
    for i, ((ha, ba), (hb, bb)) in enumerate(zip(a, b), 1):
        ta, tb = toks(ba), toks(bb)
        missing = sorted(ta - tb, key=lambda x: (len(x), x))
        if missing:
            bad = 1
            print(f"{i}: {ha.strip()[:70]}")
            print("   missing: " + " ".join(missing))
        elif show_all:
            print(f"{i}: OK {ha.strip()[:70]}")
    print(f"sections={len(a)}/{len(b)} missing-sections={'yes' if len(a) != len(b) else 'no'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
