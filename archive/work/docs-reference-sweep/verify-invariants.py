#!/usr/bin/env python3
"""The six-assertion verifier for INVARIANTS.md (wip/docs-reference-sweep §4).

Usage: verify-invariants.py [INVARIANTS.md]

Counts, printed one per class, all expected to read 0 (a non-zero record-shape
count is printed with the offending headings):
  1. GREEDY-PURITY.md section pointers that do not resolve
  2. ENVIRONMENT.md / DIAGNOSTIC.md section pointers that do not resolve
  3. `gate N` ids that name no release gate, per-block row or gate script
  4. `patches/README.md` block pointers that are neither a current layer nor an
     explicit r382 mapping
  5. rNNN pointer phrases with no heading and no WORKLOG/archive attribution
  6. repo paths (archive/benchmarks/scripts/wip/optional/...) that do not exist
  7. record-shape violations (heading, >=1 numbered fact, exactly one Record:)
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(ROOT, "release.json")):
    ROOT = os.path.dirname(ROOT)
NUM_PREFIX = re.compile(r"^(?:#{2,4} )?(\d+[a-z]?)\.?")
SEC = re.compile(r"§{1,2}\s*(\d+[a-z]?)")
GATE = re.compile(r"\bgates?\s+(\d+[a-z]?)\b")
RNNN = re.compile(r"\br(\d{3})(-wip)?\b")
POINTER = re.compile(r"`?INVARIANTS\.md`?\s*r\d{3}|r\d{3}(?:-wip)?\s+(?:record|note|entry|review|row|item|fact)\b")
PATH = re.compile(r"(?:archive|benchmarks|scripts|wip|optional|third_party|upstream|utilities|prompts)/[A-Za-z0-9._*/-]+")


def headings(path):
    out = set()
    for line in open(os.path.join(ROOT, path), encoding="utf-8"):
        m = NUM_PREFIX.match(line.strip())
        if m and line.lstrip().startswith("#"):
            out.add(m.group(1))
    return out


def gp_sections():
    out = headings("GREEDY-PURITY.md")
    for line in open(os.path.join(ROOT, "GREEDY-PURITY.md"), encoding="utf-8"):
        m = re.match(r"\|\s*\*\*§(\d+[a-z]?)\*\*", line)
        if m:
            out.add(m.group(1))
    return out


def gate_ids():
    out = set()
    for line in open(os.path.join(ROOT, "MANIFESTS.md"), encoding="utf-8"):
        m = re.match(r"^\s*(?:\*\*)?(\d+[a-z]?)\.\s+", line)
        if m:
            out.add(m.group(1))
        m = re.match(r"^\*{0,2}Gate (\d+[a-z]?)", line)
        if m:
            out.add(m.group(1))
        m = re.match(r"^\|\s*(\d+[a-z]?)\s*\|", line)
        if m:
            out.add(m.group(1))
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "INVARIANTS.md"
    full = os.path.join(ROOT, path)
    text = open(full, encoding="utf-8").read()
    lines = text.split("\n")
    gp, env, diag, gates = gp_sections(), headings("ENVIRONMENT.md"), headings("DIAGNOSTIC.md"), gate_ids()

    c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0
    r_heads = set(re.findall(r"(?m)^## (r\d+(?:-wip)?)", text))
    layer = {"0000", "0001", "0002", "0003", "0004", "0005", "0006", "0007", "0008", "0009",
             "0010", "0011", "0012", "0013", "0014", "0015", "0016", "0017", "0300", "0100", "0101"}

    for line in lines:
        doc_re = re.compile(r"(GREEDY-PURITY\.md|ENVIRONMENT\.md|DIAGNOSTIC\.md|[A-Za-z0-9_.-]+\.md|README|ACCEPTANCE|HANDOVER|LEDGER)")
        docs = [(m.start(), m.group(1)) for m in doc_re.finditer(line)]
        for sm in SEC.finditer(line):
            num = sm.group(1)
            if "." in num:
                continue
            prior = [d for pos, d in docs if pos < sm.start()]
            doc = prior[-1] if prior else ""
            if doc and doc.endswith(".md") and doc not in ("GREEDY-PURITY.md", "ENVIRONMENT.md", "DIAGNOSTIC.md"):
                continue
            if doc in ("README", "ACCEPTANCE", "HANDOVER", "LEDGER"):
                continue
            target = env if doc == "ENVIRONMENT.md" else diag if doc == "DIAGNOSTIC.md" else gp
            label = "ENVIRONMENT/DIAGNOSTIC" if doc in ("ENVIRONMENT.md", "DIAGNOSTIC.md") else "GREEDY-PURITY"
            if num not in target:
                print(f"[{label}] unresolved §{num}: {line.strip()[:120]}")
                if label == "GREEDY-PURITY":
                    c1 += 1
                else:
                    c2 += 1
        for gid in GATE.findall(line):
            if gid.isdigit() and int(gid) > 60:
                continue
            if gid not in gates:
                print(f"[gate] unresolved gate {gid}: {line.strip()[:120]}")
                c3 += 1
        if "patches/README.md" in line:
            for bid in re.findall(r"blocks?\s+`?([0-9]{1,4})`?", line):
                if bid not in layer and f"r382 block {bid}" not in line:
                    print(f"[block] unresolved patches/README block {bid}: {line.strip()[:120]}")
                    c4 += 1
        for pm in POINTER.finditer(line):
            rm = RNNN.search(pm.group(0))
            if not rm:
                continue
            tag = f"r{rm.group(1)}{rm.group(2) or ''}"
            if tag not in r_heads and "WORKLOG.md" not in line and "archive/" not in line and "wip/" not in line:
                print(f"[rNNN] unresolved pointer {tag}: {line.strip()[:120]}")
                c5 += 1
        for p in PATH.findall(line):
            p = re.split(r"[*),;]", p)[0].rstrip(".")
            if not p or p.endswith("/") or p.endswith("-"):
                continue
            if not os.path.exists(os.path.join(ROOT, p)):
                print(f"[path] missing {p}")
                c6 += 1

    secs = re.split(r"(?m)^## ", text)[1:]
    for s in secs:
        head, _, body = s.partition("\n")
        tag = head.split()[0]
        problems = []
        if not re.match(r"r\d+(?:-wip)?$", tag):
            problems.append("heading is not rNNN")
        if not re.search(r"(?m)^\d+\.\s", body):
            problems.append("no numbered fact")
        if len(re.findall(r"(?m)^Record:", body)) != 1:
            problems.append("Record: count != 1")
        if problems:
            c7 += 1
            print(f"[shape] {head[:70]}: {', '.join(problems)}")

    print(f"§ GREEDY-PURITY unresolved: {c1}")
    print(f"§ ENVIRONMENT/DIAGNOSTIC unresolved: {c2}")
    print(f"gate ids unresolved: {c3}")
    print(f"patches/README block pointers unresolved: {c4}")
    print(f"rNNN pointer phrases unresolved: {c5}")
    print(f"missing repo paths: {c6}")
    print(f"record-shape violations: {c7}")
    print(f"records: {len(secs)}  lines: {len(lines)}")
    return 0 if not (c1 or c2 or c3 or c4 or c5 or c6 or c7) else 1


if __name__ == "__main__":
    sys.exit(main())
