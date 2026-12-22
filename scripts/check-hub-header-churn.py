#!/usr/bin/env python3
"""
check-hub-header-churn.py -- catch COSMETIC changes to hub headers at a re-cut.

WHY THIS EXISTS
    A hub header (ggml.h, ggml-backend.h, llama.h, common.cuh, mm.cuh, ...) is included by most of
    the build.  ccache hashes every dependency's contents, so a comment-only or whitespace-only edit
    to one of them invalidates every dependent object just as a code edit does.  Issue #571 measured
    a full-tree rebuild from a recut whose only ggml.h changes were a removed declaration and
    comment/doc edits; INVARIANTS.md r508/r509 fixed the same class inside the CUDA headers by
    placement.  Issue #604 extended the list to the high-fan-out headers the r589 consumer build
    exposed (fattn-mma-f16.cuh, common/common.h and the llama model/graph headers).

WHAT IT CHECKS
    The hub header's final content is reconstructed from the previous release tag's patch set and
    from the working patch set, both applied to the SAME base (release.json.base).  For every hub
    header that changed:
      * if the comment-stripped, whitespace-normalized token stream is equal, the change is
        COSMETIC -> FAIL: it buys no behaviour and costs a rebuild.
      * otherwise it is a CODE change -> reported (lines added/removed, and the header's last
        known object fan-out) and allowed, because enum/struct/API changes are sometimes unavoidable.
    A predicted dirty-object sum (the sum of the individual cone counts for the changed headers,
    an upper bound because cones overlap) is printed for the re-cut review.
    The check is cheap: only the hub header files are materialised, and patches are filtered with
    `git apply --include=<path>`.

USAGE
    scripts/check-hub-header-churn.py                    # working patches/ vs newest v* tag
    scripts/check-hub-header-churn.py --old <tag>        # explicit previous release
    scripts/check-hub-header-churn.py --strict           # fail on ANY hub-header change
    scripts/check-hub-header-churn.py --allow-skip       # exit 0 when no previous tag resolves
    scripts/check-hub-header-churn.py --self-test        # classifier unit test

    The base headers are read from the llama.cpp checkout at ../llama.cpp (release.json.base).
    A checkout with another name needs LLAMA_FORK=../llama.cpp-rdna (or an absolute path).

EXIT
    0 = no cosmetic churn (or --allow-skip with no previous release), 1 = cosmetic churn (or
    --strict with any change), 2 = usage/setup error.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

# Hub headers: the include-cone roots measured by archive/work/fa-tu-decoupling/tools/rebuild-matrix.sh.
# The original counts are for ggml-hip on the r569 gfx1201 tree; the issue #604 additions are the
# fan-out measured by the reporter's r589 consumer build (Windows, gfx1100, 485 compiled objects).
# The matrix is a live measurement; these are informative only and do not gate.
HUB_HEADERS = {
    "ggml/include/ggml.h":             "259 objects (100 FA instances)",
    "ggml/include/ggml-backend.h":     "257 objects (100 FA instances)",
    "include/llama.h":                 "wide (all llama/src + tools)",
    "ggml/src/ggml-cuda/common.cuh":   "250 objects (100 FA instances)",
    "ggml/src/ggml-cuda/common-context.cuh": "249 objects (100 FA instances)",
    "ggml/src/ggml-cuda/fattn-common.cuh":   "178 objects",
    "ggml/src/ggml-cuda/fattn-rdna.cuh":     "178 objects",
    "ggml/src/ggml-cuda/vecdotq.cuh":        "207 objects",
    "ggml/src/ggml-cuda/mm.cuh":             "57 objects",
    "ggml/src/ggml-cuda/mmq-vec-dot.cuh":    "28 objects",
    "ggml/src/ggml-cuda/fattn-mma-f16.cuh":  "136 objects (126 mma instances + fattn.cu + band TUs)",
    "ggml/src/ggml-cuda/quantize.cuh":       "6 objects",
    "common/common.h":                       "86 objects",
    "src/llama-graph.h":                     "39 objects",
    "src/llama-model.h":                     "38 objects",
    "src/llama-mmap.h":                      "27 objects",
    "src/llama-model-loader.h":              "20 objects",
    "src/llama-lazy-reader.h":               "15 objects",
    "src/models/models.h":                   "14 objects",
}


def object_count(desc: str) -> int | None:
    """Leading object count in a HUB_HEADERS description, or None for a wide/unmeasured header."""
    m = re.match(r'\s*(\d+)\s+objects?\b', desc)
    return int(m.group(1)) if m else None


def die(msg: str) -> None:
    print(f"check-hub-header-churn: {msg}", file=sys.stderr)
    raise SystemExit(2)


def git(repo: str, *args: str, input_text: str | None = None) -> str:
    p = subprocess.run(["git", "-C", repo, *args], input=input_text,
                       capture_output=True, text=True, errors="replace")
    if p.returncode != 0:
        die(f"git {' '.join(args)} failed in {repo}: {p.stderr.strip()}")
    return p.stdout


def strip_comments_and_space(src: str) -> str:
    """Remove C/C++ comments and normalize all whitespace.

    String and character literals are kept verbatim (a changed message is a code change, not a
    cosmetic one).  Line continuations are joined before whitespace collapses so a reflowed comment
    or wrapped declaration with identical tokens compares equal.
    """
    out: list[str] = []
    i, n = 0, len(src)
    state = None  # None | 'line' | 'block' | 'str' | 'char'
    while i < n:
        c = src[i]
        if state == 'line':
            if c == '\n':
                state = None
                out.append(' ')
            i += 1
            continue
        if state == 'block':
            if src.startswith('*/', i):
                state = None
                out.append(' ')
                i += 2
                continue
            i += 1
            continue
        if state in ('str', 'char'):
            out.append(c)
            if c == '\\' and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if (state == 'str' and c == '"') or (state == 'char' and c == "'"):
                state = None
            i += 1
            continue
        if c == '"':
            state = 'str'; out.append(c); i += 1; continue
        if c == "'":
            state = 'char'; out.append(c); i += 1; continue
        if src.startswith('//', i):
            state = 'line'; i += 2; continue
        if src.startswith('/*', i):
            state = 'block'; i += 2; continue
        out.append(c)
        i += 1
    text = ''.join(out)
    # line continuations are whitespace for C/C++ preprocessing
    text = text.replace('\\\n', ' ')
    # collapse all whitespace to a single space, trimming ends
    text = re.sub(r'\s+', ' ', text).strip()
    # a trailing comma or spacing token normalisation is NOT done: real token differences stay visible
    return text


def tokens(src: str) -> list[str]:
    """Whitespace-normalized code split into identifier/number/punctuation tokens for a diff."""
    s = strip_comments_and_space(src)
    return re.findall(r'[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\s]', s)


def diff_counts(old: str, new: str) -> tuple[int, int]:
    import difflib
    a = tokens(old)
    b = tokens(new)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    add = dele = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ('replace', 'delete'):
            dele += i2 - i1
        if tag in ('replace', 'insert'):
            add += j2 - j1
    return add, dele


def apply_patch_set(base_files: dict[str, str | None], patches: list[tuple[str, str]]) -> dict[str, str]:
    """Apply filtered patches to base_files in a temp repo; return resulting hub-file contents.

    A None base value means the file does not exist at the base (a delivery-created header); the
    patch chain creates it and the empty string is returned if no patch touches it.
    """
    tmp = tempfile.mkdtemp(prefix="hub-churn-")
    try:
        git(tmp, 'init', '-q')
        for rel, content in base_files.items():
            if content is None:
                continue
            p = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'w', encoding='utf-8', newline='') as f:
                f.write(content)
        # `git add` makes the base files tracked, so a patch replacing an existing path applies
        # cleanly and a patch creating a new one is recognised as an add.
        git(tmp, 'add', '-A')
        includes = [f'--include={p}' for p in base_files]
        for _name, body in patches:
            if not any((f'diff --git a/{p} ' in body or f'diff --git "a/{p}" ' in body) for p in base_files):
                continue
            p = subprocess.run(['git', '-C', tmp, 'apply', '--whitespace=nowarn', *includes],
                               input=body, capture_output=True, text=True, errors='replace')
            if p.returncode != 0:
                die(f"cannot apply {_name} to base hub headers: {p.stderr.strip()}")
        out: dict[str, str] = {}
        for rel in base_files:
            path = os.path.join(tmp, rel)
            if os.path.exists(path):
                with open(path, encoding='utf-8', newline='') as f:
                    out[rel] = f.read()
            else:
                out[rel] = ''
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_tag_patches(repo: str, ref: str) -> list[tuple[str, str]]:
    names = git(repo, 'ls-tree', '-r', '--name-only', ref, '--', 'patches').splitlines()
    patches = []
    for path in sorted(names):
        if path.startswith('patches/') and path.endswith('.patch'):
            patches.append((os.path.basename(path), git(repo, 'show', f'{ref}:{path}')))
    return patches


def load_work_patches(repo: str) -> list[tuple[str, str]]:
    pdir = os.path.join(repo, 'patches')
    patches = []
    for name in sorted(os.listdir(pdir)):
        if name.endswith('.patch') and re.match(r'^\d{4}-', name):
            with open(os.path.join(pdir, name), encoding='utf-8', errors='replace') as f:
                patches.append((name, f.read()))
    return patches


def base_hub_files(repo: str, base_rev: str) -> dict[str, str | None]:
    # Resolve the base commit in the llama.cpp checkout that release.json names.
    import json
    with open(os.path.join(repo, 'release.json'), encoding='utf-8') as f:
        manifest = json.load(f)
    base_sha = base_rev or manifest['base']
    fork = os.environ.get('LLAMA_FORK', os.path.join(os.path.dirname(os.path.abspath(repo)), 'llama.cpp'))
    if not os.path.isdir(os.path.join(fork, '.git')):
        die(f"no llama.cpp checkout at {fork} to read base {base_sha} "
            f"(set LLAMA_FORK, e.g. LLAMA_FORK=../llama.cpp-rdna)")
    files: dict[str, str | None] = {}
    for rel in HUB_HEADERS:
        p = subprocess.run(['git', '-C', fork, 'show', f'{base_sha}:{rel}'],
                           capture_output=True, text=True, errors='replace')
        files[rel] = p.stdout if p.returncode == 0 else None
    return files


def previous_tag(repo: str) -> str | None:
    tags = git(repo, 'tag', '--list', 'v*-r*').split()
    # newest by numeric revision suffix, matching AGENTS.md's rule (never sort -V on the whole tag)
    best = None
    best_rev = -1
    for t in tags:
        m = re.search(r'-r(\d+)$', t)
        if not m:
            continue
        try:
            full = git(repo, 'rev-parse', f'{t}^{{commit}}').strip()
        except SystemExit:
            continue
        # reachable from HEAD^? tags after the working commit should not be the 'previous' release
        r = subprocess.run(['git', '-C', repo, 'merge-base', '--is-ancestor', full, 'HEAD^'],
                           capture_output=True)
        if r.returncode != 0:
            continue
        rev = int(m.group(1))
        if rev > best_rev:
            best_rev, best = rev, t
    return best


def self_test() -> int:
    a = "int x; // one\n"
    b = "/* comment */\nint   x;\n"
    if strip_comments_and_space(a) != strip_comments_and_space(b):
        print("self-test FAIL: comment/whitespace normalisation differs", file=sys.stderr)
        return 1
    c = "int x = 1; // changed\n"
    if strip_comments_and_space(a) == strip_comments_and_space(c):
        print("self-test FAIL: code change masked as cosmetic", file=sys.stderr)
        return 1
    d = 'static_assert(a < b, "message");\n'
    e = 'static_assert(a < b, "other message");\n'
    if strip_comments_and_space(d) == strip_comments_and_space(e):
        print("self-test FAIL: string literal change masked as cosmetic", file=sys.stderr)
        return 1
    if diff_counts(a, c) == (0, 0):
        print("self-test FAIL: token diff counted zero", file=sys.stderr)
        return 1
    if object_count("136 objects (126 mma instances + fattn.cu + band TUs)") != 136:
        print("self-test FAIL: object_count did not parse a leading count", file=sys.stderr)
        return 1
    if object_count("wide (all llama/src + tools)") is not None:
        print("self-test FAIL: object_count parsed a wide description", file=sys.stderr)
        return 1
    for rel in ("ggml/src/ggml-cuda/fattn-mma-f16.cuh", "common/common.h",
                "src/llama-graph.h", "src/llama-model.h", "src/llama-mmap.h",
                "src/llama-model-loader.h", "src/llama-lazy-reader.h",
                "src/models/models.h", "ggml/src/ggml-cuda/quantize.cuh"):
        if rel not in HUB_HEADERS:
            print(f"self-test FAIL: issue #604 hub header missing: {rel}", file=sys.stderr)
            return 1
    print("self-test OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        epilog="Base headers come from ../llama.cpp; for a checkout with another name set "
               "LLAMA_FORK=../llama.cpp-rdna (or an absolute path).")
    ap.add_argument('--repo', default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument('--old', default=None, help='previous release tag/ref')
    ap.add_argument('--base-rev', default=None, help='sha whose hub headers are the common base (default release.json.base)')
    ap.add_argument('--strict', action='store_true', help='fail on any hub-header change, even a code change')
    ap.add_argument('--allow-skip', action='store_true', help='skip (exit 0) if no previous release is resolvable')
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args()

    if a.self_test:
        return self_test()

    repo = os.path.abspath(a.repo)
    old = a.old or previous_tag(repo)
    if not old:
        if a.allow_skip:
            print("HUB_HEADER_CHURN: SKIP (no previous release tag resolvable -- shallow clone?)")
            return 0
        die("no previous release tag resolvable; pass --old <tag> or --allow-skip")

    subprocess.run(['git', '-C', repo, 'rev-parse', '--verify', f'{old}^{{commit}}'],
                   capture_output=True, check=True)
    old_base_rev = a.base_rev
    if old_base_rev is None:
        # A re-base moves release.json.base: the previous tag's patches are cut against ITS base, so apply
        # the old tag to its own recorded base rather than the new base (the old patches do not apply to a
        # drifted new base; comparing in the same base is only meaningful when the base did not move).
        p = subprocess.run(['git', '-C', repo, 'show', f'{old}:release.json'], capture_output=True, text=True)
        if p.returncode == 0:
            try:
                import json
                old_base_rev = json.loads(p.stdout).get('base')
            except Exception:
                old_base_rev = None
    old_base = base_hub_files(repo, old_base_rev)
    new_base = base_hub_files(repo, a.base_rev)
    old_files = apply_patch_set(old_base, load_tag_patches(repo, old))
    new_files = apply_patch_set(new_base, load_work_patches(repo))

    bad = 0
    changed = 0
    dirty_objects = 0
    wide_changed = 0
    for rel in sorted(HUB_HEADERS):
        o, n = old_files[rel], new_files[rel]
        if o == n:
            continue
        changed += 1
        n_obj = object_count(HUB_HEADERS[rel])
        if n_obj is None:
            wide_changed += 1
        else:
            dirty_objects += n_obj
        if strip_comments_and_space(o) == strip_comments_and_space(n):
            add, dele = diff_counts(o, n)
            print(f"  COSMETIC {rel}: {add} token(s) added, {dele} removed -- only comments/whitespace "
                  f"changed ({HUB_HEADERS[rel]}).  Restore the header bytes (issue #571/#604).")
            bad += 1
        else:
            add, dele = diff_counts(o, n)
            print(f"  code     {rel}: {add} token(s) added, {dele} removed ({HUB_HEADERS[rel]})")

    if changed:
        note = f" (plus {wide_changed} wide header(s) with no numeric count)" if wide_changed else ""
        print(f"  predicted dirty-object sum: {dirty_objects}{note} -- sum of the changed headers' "
              f"individual cones, an upper bound because cones overlap")

    if bad:
        print(f"HUB_HEADER_CHURN: FAIL -- {bad} hub header(s) changed cosmetically vs {old}")
        return 1
    if changed and a.strict:
        print(f"HUB_HEADER_CHURN: FAIL (--strict) -- {changed} hub header(s) changed vs {old}")
        return 1
    print(f"HUB_HEADER_CHURN: OK -- {changed} hub header(s) changed vs {old} (no cosmetic churn)")
    return 0


if __name__ == '__main__':
    sys.exit(main())
