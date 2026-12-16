#!/usr/bin/env python3
"""
check-macro-brace-init.py -- fail on an unparenthesized braced initializer list with a comma passed to a
macro invocation.

WHY THIS EXISTS (GitHub issue #544, r542)
    `tests/test-arg-parser.cpp` gained
        assert(p.speculative.types == std::vector<common_speculative_type>{A, B});
    in the r540 issue-#538 fold (block `0014`).  C/C++ macro argument splitting counts only parentheses, not
    braces: the comma inside `{A, B}` splits `assert`'s argument in two.  The reporter's host defines
    `assert(expr)` non-variadically and Clang 24 rejects the line ("too many arguments provided to
    function-like macro invocation").  This box's glibc defines `assert(...)` variadically, so the same line
    compiled here and `check-offline-tests.sh` passed -- the defect reached a release and was found only by a
    reporter's build log.

    The class is not `assert`-specific: any single-argument macro with a braced initializer list containing a
    top-level comma is rejected on a preprocessor that parses its argument count strictly.  The fix is always
    the same shape: parenthesize the initializer list (`std::vector<T>({A, B})` or `(std::vector<T>{A, B})`).

WHAT IT CHECKS
    Each macro invocation (a name that is `assert`/`assert_perror` or an ALL-CAPS identifier, followed by
    `(`) whose argument list contains `{ ... }` at the top level of the argument list, with a comma inside
    the braces that is not inside an inner pair of parentheses.  Comments, string/char/raw-string literals and
    preprocessor lines are stripped/ignored first, so a documented macro in prose or a macro definition is
    not a finding.  A braced list inside another call's parentheses (`assert(init_throws({A, B}))`) is safe
    and is not flagged; a single-element list without a comma is also not flagged (it compiles today, though
    the parenthesized form is still the portable idiom).

    SCOPE: the files the delivery adds are judged whole; a file it merely edits is judged on the lines it
    inserts (`git diff -U0`, the same scope as `check-windows-portability.sh` and
    `check-system-headers.py`).  Paths: `ggml/ src/ common/ tools/ tests/`.

Usage:
    ./check-macro-brace-init.py [options]

Options:
    --root DIR       tree to scan (default: this repo's ../llama.cpp, the fork checkout)
    --diff-from REV  window (`git diff --diff-filter=AMRT REV..HEAD`).  Default: release.json's `.base`
                     when that commit exists in ROOT, else every tracked file whole.
    --all            every tracked source file, judged whole (a review sweep)
    --path SPEC      path prefix filter (repeatable; default: ggml/ src/ common/ tools/ tests/)
    --self-test      prove the rule is not vacuous on a pre-fix fixture and clean on the fixed shapes
    -v, --verbose    print every file scanned with the number of findings
    -h, --help

Exit: 0 = clean, 1 = findings, 2 = usage/prerequisite error.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

DEFAULT_PATHS = ("ggml/", "src/", "common/", "tools/", "tests/")
TEXT_EXT = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inl", ".inc")

# Macro names that can be invoked with a braced initializer: the C assertion macros are lowercase, and
# project macros are conventionally ALL-CAPS.  A qualified call (`foo::BAR(`), a member (`obj.BAR(`) and a
# pointer member (`p->BAR(`) are excluded by the lookbehind because those are function calls, not macros.
MACRO_RE = re.compile(r"(?<![.>:~\w])(assert(?:_perror)?|_?[A-Z][A-Z0-9_]*)\s*\(")


def strip_literals(code):
    """Blank comments and string/char/raw-string literals, preserving newlines and line numbers."""
    out = []
    i, n = 0, len(code)
    while i < n:
        c = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            j = code.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
            continue
        if c == "/" and nxt == "*":
            j = code.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join("\n" if ch == "\n" else " " for ch in code[i:j]))
            i = j
            continue
        if c == "R" and nxt == '"':
            m = re.match(r'R"([^(\s]{0,16})\(', code[i:])
            if m:
                delim = m.group(1)
                end = code.find(")" + delim + '"', i)
                end = n if end < 0 else end + len(delim) + 2
                out.append("".join("\n" if ch == "\n" else " " for ch in code[i:end]))
                i = end
                continue
        if c in '"\'':
            q = c
            j = i + 1
            while j < n:
                if code[j] == "\\":
                    j += 2
                    continue
                if code[j] == q:
                    j += 1
                    break
                if code[j] == "\n":
                    j += 1
                    break
                j += 1
            out.append(" " * (j - i))
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def preprocessor_lines(stripped):
    """Line numbers belonging to preprocessor directives (including backslash continuations)."""
    skip = set()
    cont = False
    for lineno, line in enumerate(stripped.splitlines(), 1):
        if cont or line.lstrip().startswith("#"):
            skip.add(lineno)
            cont = line.rstrip().endswith("\\")
        else:
            cont = False
    return skip


def scan_text(text):
    """Return [(line_no, macro_name)] for every top-level brace list with a comma in a macro argument."""
    stripped = strip_literals(text)
    skip = preprocessor_lines(stripped)
    findings = []
    for m in MACRO_RE.finditer(stripped):
        lineno = stripped.count("\n", 0, m.start()) + 1
        if lineno in skip:
            continue
        j = m.end()
        depth = 1
        brace = 0
        seen_brace = False
        top_comma = False
        while j < len(stripped) and depth > 0:
            c = stripped[j]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            elif depth == 1:
                if c == "{":
                    brace += 1
                    seen_brace = True
                elif c == "}":
                    if brace > 0:
                        brace -= 1
                elif c == "," and brace > 0:
                    top_comma = True
            j += 1
        if seen_brace and top_comma:
            findings.append((lineno, m.group(1)))
    return findings


def git(root, *args):
    p = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, errors="replace")
    return p.returncode, p.stdout


def self_test():
    fixture_bad = """#include <cassert>
#include <vector>
enum T { A, B };
struct P { std::vector<T> types; };
static bool init_throws(std::vector<T> t) { (void) t; return false; }
static void test(P p) {
    assert(p.types == std::vector<T>{A, B});
    assert(p.types == std::vector<T>({A, B}));
    assert(init_throws({A, B}));
    assert(p.types == std::vector<T>{A});
    GGML_ASSERT(p.types == std::vector<T>{A, B});
}
"""
    fixture_fixed = """#include <cassert>
#include <vector>
enum T { A, B };
struct P { std::vector<T> types; };
static bool init_throws(std::vector<T> t) { (void) t; return false; }
static void test(P p) {
    assert(p.types == std::vector<T>({A, B}));
    assert((p.types == std::vector<T>{A, B}));
    assert(init_throws({A, B}));
    assert(p.types == std::vector<T>({A}));
    GGML_ASSERT(p.types == std::vector<T>({A, B}));
}
"""
    with tempfile.TemporaryDirectory(prefix="macro-brace-selftest.") as tmp:
        subprocess.run(["git", "-C", tmp, "init", "-q"], check=True)
        os.makedirs(os.path.join(tmp, "tests"))
        path = os.path.join(tmp, "tests", "test.cpp")
        with open(path, "w") as f:
            f.write(fixture_bad)
        subprocess.run(["git", "-C", tmp, "add", "-A"], check=True)
        subprocess.run(["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t",
                        "commit", "-q", "-m", "fixture"], check=True)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--root", tmp, "--all"],
                           capture_output=True, text=True)
        if p.returncode != 1:
            print("SELF-TEST FAIL: the pre-fix fixture was not reported", file=sys.stderr)
            print(p.stdout + p.stderr, file=sys.stderr)
            return 1
        if "tests/test.cpp:7: macro 'assert'" not in p.stdout or \
                "tests/test.cpp:11: macro 'GGML_ASSERT'" not in p.stdout:
            print("SELF-TEST FAIL: the fixture's two bad lines were not identified precisely", file=sys.stderr)
            print(p.stdout + p.stderr, file=sys.stderr)
            return 1
        with open(path, "w") as f:
            f.write(fixture_fixed)
        subprocess.run(["git", "-C", tmp, "add", "-A"], check=True)
        subprocess.run(["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t",
                        "commit", "-q", "-m", "fixed"], check=True)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--root", tmp, "--all"],
                           capture_output=True, text=True)
        if p.returncode != 0:
            print("SELF-TEST FAIL: the fixed fixture was reported (a false positive)", file=sys.stderr)
            print(p.stdout + p.stderr, file=sys.stderr)
            return 1
    print("SELF-TEST PASS: 2 pre-fix shapes reported, the fixed/nested/single-element shapes clean")
    return 0


def main():
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--root", default=os.path.join(repo_dir, "..", "llama.cpp"))
    ap.add_argument("--diff-from", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--path", action="append", default=[])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("-h", "--help", action="store_true")
    args = ap.parse_args()

    if args.help:
        print(__doc__.strip())
        return 0

    if args.self_test:
        return self_test()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"ERROR: --root {root} is not a directory", file=sys.stderr)
        return 2
    if git(root, "rev-parse", "--git-dir")[0] != 0:
        print(f"ERROR: --root {root} is not a git checkout", file=sys.stderr)
        return 2

    paths = tuple(args.path) if args.path else DEFAULT_PATHS
    diff_from = args.diff_from
    if not diff_from and not args.all:
        man = os.path.join(repo_dir, "release.json")
        if os.path.isfile(man):
            try:
                with open(man) as f:
                    base = json.load(f).get("base", "")
            except Exception:
                base = ""
            if base and git(root, "cat-file", "-e", f"{base}^{{commit}}")[0] == 0:
                diff_from = base

    if diff_from:
        if git(root, "cat-file", "-e", f"{diff_from}^{{commit}}")[0] != 0:
            print(f"ERROR: --diff-from {diff_from} not in {root}", file=sys.stderr)
            return 2
        rc, out = git(root, "diff", "--name-only", "--diff-filter=AMRT", f"{diff_from}..HEAD")
        if rc != 0:
            print(f"ERROR: git diff failed in {root}", file=sys.stderr)
            return 2
        files = [x for x in out.splitlines() if x]
        window = f"added since {diff_from}, plus lines inserted into edited files"
    else:
        rc, out = git(root, "ls-files")
        if rc != 0:
            print(f"ERROR: git ls-files failed in {root}", file=sys.stderr)
            return 2
        files = [x for x in out.splitlines() if x]
        window = "tracked files"

    selected = []
    for f in files:
        if not f.endswith(TEXT_EXT):
            continue
        if not any(f.startswith(p) for p in paths):
            continue
        if not os.path.isfile(os.path.join(root, f)):
            continue
        selected.append(f)

    if not selected:
        print(f"==> macro brace-init scan: no C/C++ file selected ({window}) -- clean")
        return 0

    # Reportable-line masks for edited files; added files are judged whole.
    masks = {}
    if diff_from:
        rc, added = git(root, "diff", "--name-only", "--diff-filter=AC", f"{diff_from}..HEAD")
        added_set = set(added.splitlines())
        for f in selected:
            if f in added_set:
                continue
            rc, d = git(root, "diff", "--no-color", "-U0", f"{diff_from}..HEAD", "--", f)
            reportable = set()
            for line in d.splitlines():
                m = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
                if not m:
                    continue
                start = int(m.group(1))
                count = 1 if m.group(2) is None else int(m.group(2))
                reportable.update(range(start, start + count))
            masks[f] = reportable

    total = 0
    scanned = 0
    for f in selected:
        with open(os.path.join(root, f), errors="replace") as fh:
            text = fh.read()
        scanned += 1
        findings = scan_text(text)
        mask = masks.get(f)
        shown = [(ln, name) for ln, name in findings if mask is None or ln in mask]
        if args.verbose:
            print(f"    {f}: {len(shown)} finding(s) ({len(findings)} total)")
        for ln, name in shown:
            print(f"{f}:{ln}: macro '{name}' argument has a braced initializer list with a comma at the top "
                  f"level (parenthesize the list, e.g. std::vector<T>({{...}}))")
            total += 1

    if total:
        print(f"FAIL: {total} macro brace-initializer finding(s) in {scanned} {window} file(s)", file=sys.stderr)
        return 1
    print(f"==> macro brace-init scan: {scanned} {window} C/C++ file(s) in {root} -- clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
