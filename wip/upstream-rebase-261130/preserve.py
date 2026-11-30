#!/usr/bin/env python3
"""preserve.py — prove a hop did not REPLACE a delivery feature with upstream's.

The campaign's direction rule (`README.md` §1): a hop may ADD upstream's new capability
and may UNION it with a delivery arm.  It may not silently drop a delivery arm, knob,
file, option or instance because upstream now does "the same thing".  That is the exact
mistake the abandoned campaign made, and it is invisible to a green build and to every
text/KLD gate.

This computes the delivery's OWNED SURFACE as a *set of names*, twice, and diffs it:

    surface(at a point) == extract( git diff <upstream commit> <carry tree> )

because at any hop `carry` is exactly "upstream at that commit + the delivery", so the
diff IS the delivery's delta.  Nothing is remembered, nothing is hard-coded.

Extracted: environment variables the delivery reads, `#define` names it adds, files it
adds, `--options` it adds to common/arg.cpp, and FA quant instances it instantiates.
These are the names a replacement loses; a *line* moving is not a loss, and is not
reported.  `ENVIRONMENT.md` / `DIAGNOSTIC.md` coverage is the delivery repo's own
review at the release step (the knob name is in the env set).

Usage
    ./preserve.py --before <up> <deliv> --after <up> <deliv>
    ./preserve.py --before 919794500 rebase-261130/carry --after 81a22ceb7 rebase-261130/carry

Exit status
    0   every owned name is still present (or the losses were accepted with --accept)
    1   at least one owned name disappeared  -> STOP, that is a replacement, ask

`--report` prints the whole extraction instead of just the diff.
"""

import argparse
import re
import subprocess
import sys

# ---------------------------------------------------------------- git plumbing

def git(*args):
    r = subprocess.run(("git",) + args, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"preserve.py: git {' '.join(args)} failed:\n{r.stderr}")
    return r.stdout


def added_lines(up, deliv):
    """Every line the delivery adds on top of `up`, per file, empty context omitted."""
    out = git("diff", "--unified=0", "--no-color", up, deliv)
    cur, have, keep = None, set(), set()
    for line in out.splitlines():
        if line.startswith("+++ b/"):
            cur = line[6:]
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+") and not line.startswith("+++"):
            keep.add((cur, line[1:]))
    return keep


def added_files(up, deliv):
    files = set()
    for line in git("diff", "--name-status", "--diff-filter=A", up, deliv).splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            files.add(parts[1])
    return files


# ---------------------------------------------------------------- extraction

RE_ENV = re.compile(r'\b(?:getenv|secure_getenv)\(\s*"([A-Z][A-Z0-9_]{2,})"\s*\)')
RE_DEFINE = re.compile(r'^#define\s+([A-Z][A-Z0-9_]{2,})')
RE_OPTION = re.compile(r'"(--[a-z][a-z0-9-]{2,})"')
RE_INSTANCE = re.compile(r'template-instances/fattn-(tile|mma-f16)-instance-([a-z0-9_-]+)\.cu$')


def extract(up, deliv):
    lines = added_lines(up, deliv)
    surface = {
        "env": set(),
        "define": set(),
        "option": set(),
        "instance": set(),
        "file": added_files(up, deliv),
    }
    for path, text in lines:
        if path is None:
            continue
        for m in RE_ENV.finditer(text):
            surface["env"].add(m.group(1))
        m = RE_DEFINE.match(text)
        if m:
            surface["define"].add(m.group(1))
        if path == "common/arg.cpp":
            for m in RE_OPTION.finditer(text):
                surface["option"].add(m.group(1))
        m = RE_INSTANCE.search(path)
        if m:
            surface["instance"].add(f"{m.group(1)}:{m.group(2)}")
    return surface


# ---------------------------------------------------------------- reporting

ORDER = ["instance", "file", "option", "define", "env"]
LABEL = {
    "instance": "FA quant instances",
    "file":     "files the delivery adds",
    "option":   "CLI options",
    "define":   "#define names",
    "env":      "environment variables",
}


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--before", nargs=2, metavar=("UPSTREAM", "DELIVERY"), required=True,
                    help="the old point: an upstream commit and the delivery tree carrying it")
    ap.add_argument("--after", nargs=2, metavar=("UPSTREAM", "DELIVERY"), required=True,
                    help="the new point")
    ap.add_argument("--report", action="store_true", help="print the full extraction, not just the diff")
    ap.add_argument("--accept", action="append", default=[], metavar="NAME",
                    help="a lost name the maintainer has accepted (repeatable); a decision row is still owed")
    a = ap.parse_args()

    before = extract(*a.before)
    after = extract(*a.after)

    if a.report:
        for k in ORDER:
            print(f"--- {LABEL[k]} ({len(after[k])}) ---")
            for n in sorted(after[k]):
                print(f"    {n}")
        return 0

    print(f"delivery surface: before {a.before[0][:9]}->{a.before[1]}  after {a.after[0][:9]}->{a.after[1]}")
    print(f"{'':22} {'before':>7} {'after':>7} {'added':>7} {'LOST':>6}")
    lost = {}
    for k in ORDER:
        b, n = before[k], after[k]
        added, gone = n - b, b - n
        lost[k] = sorted(gone)
        print(f"{LABEL[k]:22} {len(b):>7} {len(n):>7} {len(added):>7} {len(gone):>6}")

    bad = 0
    for k in ORDER:
        for name in lost[k]:
            if name in a.accept:
                print(f"  ACCEPTED  {LABEL[k]}: {name}   (decision row owed in DECISIONS.md)")
                continue
            bad += 1
            print(f"  LOST      {LABEL[k]}: {name}")

    if bad:
        print(f"\nFAIL — {bad} owned name(s) disappeared.  A hop ADDS upstream; it does not replace the\n"
              f"delivery.  Either restore the name (union it) or take it to the maintainer as a decision\n"
              f"(`README.md` §1 rule 3, `DECISIONS.md`).  Do NOT re-run with --accept without a decision.")
        return 1

    print("\nPASS — every owned name the previous point carried is still present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
