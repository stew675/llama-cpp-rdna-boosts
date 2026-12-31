#!/usr/bin/env python3
"""Fail when a raw host allocation / registration primitive appears outside the unified allocator.

Campaign wip/host-memory-unification (U6): the delivery allocates host-side memory the device copies
to/from through ONE API -- `ggml/src/ggml-host-alloc.{h,cpp}` (scopes PAGEABLE / LOCKED / DEVICE /
DEVICE_RO, with the CUDA/HIP hooks in `ggml/src/ggml-cuda/ggml-cuda.cu`).  This lint keeps that true:
it scans the RDNA/CUDA backend and the llama host paths for a raw primitive and fails unless the line
carries an explicit allow marker (`host-alloc-allow`) or the file is a documented, reasoned exclusion.

Primitives checked (call syntax only; comments and string literals are stripped first):
  cudaMallocHost / hipHostMalloc / hipMallocHost / cudaHostAlloc / hipHostAlloc
  cudaHostRegister / hipHostRegister / cudaHostUnregister / hipHostUnregister
  cudaFreeHost / hipHostFree
  anonymous mmap( and mlock( (file-backed mappings and the model-mapping pin policy are allowlisted)

Allowlist (explicit, with a reason):
  * ggml/src/ggml-host-alloc.{h,cpp}  -- the unified allocator itself (the only implementation)
  * ggml/src/ggml-cuda/batch-copy.cu  -- upstream non-HIP (CUDA only) guard-copy helper, not compiled on AMD
  * src/llama-mmap.cpp                -- the file-backed model mapping + its -lm mlock pin policy (not an owned allocation)
  * src/llama-kv-cache.cpp            -- the file-backed KV cache file mapping (same hazard class)
  * ggml/src/ggml-cuda/ggml-cuda-vmm-region.cu -- VMM host spill (cuMemCreate(HOST)): not CPU addressable, excluded
  * any line carrying `host-alloc-allow` -- the CUDA hook implementation and the file-backed mapping lines above
A file-backed `cudaHostRegister` is NOT allowlisted: the mapped-weights pin is a real mlock/VirtualLock
through the unified allocator's range helper, and `ggml_backend_cuda_register_host_buffer` refuses.

Usage:
  scripts/check-host-alloc.py [--root DIR] [--quiet]

Exit: 0 = clean, 1 = findings, 2 = usage/setup error.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

SCAN_ROOTS = [
    "ggml/src/ggml-cuda",
    "src",
]

ALLOW_FILES = {
    "ggml/src/ggml-host-alloc.cpp": "the unified host allocator implementation (the one place raw primitives live)",
    "ggml/src/ggml-host-alloc.h": "the unified host allocator API header",
    "ggml/src/ggml-cuda/batch-copy.cu": "upstream non-HIP guard-copy helper (CUDA-only, not compiled on AMD)",
    "src/llama-mmap.cpp": "file-backed model mapping and the explicit -lm mmap+mlock pin policy (not an owned allocation)",
    "src/llama-kv-cache.cpp": "file-backed KV cache file mapping (same file-backed hazard class)",
    "ggml/src/ggml-cuda/ggml-cuda-vmm-region.cu": "VMM host spill (cuMemCreate(HOST)): not CPU addressable, excluded from the unified scope",
}

MARKER = "host-alloc-allow"

PRIMITIVES = [
    r"\b(?:cudaMallocHost|hipHostMalloc|hipMallocHost|cudaHostAlloc|hipHostAlloc)\s*\(",
    r"\b(?:cudaHostRegister|hipHostRegister|cudaHostUnregister|hipHostUnregister)\s*\(",
    r"\b(?:cudaFreeHost|hipHostFree)\s*\(",
    r"\bmmap\s*\(",
    r"\bmlock\s*\(",
]
PRIM_RE = re.compile("|".join(PRIMITIVES))


def strip_comments_and_strings(src: str) -> str:
    """Replace comments and string/char literal contents with spaces, keeping newlines."""
    out = []
    i, n = 0, len(src)
    state = None
    while i < n:
        c = src[i]
        if state is None:
            if src.startswith("//", i):
                state = "line"
                out.append("  ")
                i += 2
                continue
            if src.startswith("/*", i):
                state = "block"
                out.append("  ")
                i += 2
                continue
            if c == '"':
                state = "str"
                out.append(" ")
                i += 1
                continue
            if c == "'":
                state = "char"
                out.append(" ")
                i += 1
                continue
            out.append(c)
            i += 1
        elif state == "line":
            if c == "\n":
                state = None
                out.append("\n")
            else:
                out.append(" ")
            i += 1
        elif state == "block":
            if src.startswith("*/", i):
                state = None
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif state in ("str", "char"):
            quote = '"' if state == "str" else "'"
            if c == "\\":
                out.append(" ")
                if i + 1 < n:
                    out.append("\n" if src[i + 1] == "\n" else " ")
                i += 2
                continue
            if c == quote:
                state = None
                out.append(" ")
            else:
                out.append("\n" if c == "\n" else " ")
            i += 1
    return "".join(out)


def scan_file(path: str, rel: str):
    try:
        raw = open(path, encoding="utf-8", errors="replace").read()
    except OSError as e:
        print(f"check-host-alloc: cannot read {path}: {e}", file=sys.stderr)
        return []
    cooked = strip_comments_and_strings(raw)
    raw_lines = raw.splitlines()
    cooked_lines = cooked.splitlines()
    findings = []
    for ln, line in enumerate(cooked_lines, 1):
        m = PRIM_RE.search(line)
        if not m:
            continue
        raw_line = raw_lines[ln - 1] if ln - 1 < len(raw_lines) else ""
        if MARKER in raw_line:
            continue
        findings.append((rel, ln, m.group(0).strip(), raw_line.strip()))
    return findings


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "llama.cpp"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"check-host-alloc: no such directory: {root}", file=sys.stderr)
        return 2

    findings = []
    scanned = 0
    for rel_root in SCAN_ROOTS:
        base = os.path.join(root, rel_root)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in ("vendors", "template-instances")]
            for fn in sorted(filenames):
                if not fn.endswith((".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp")):
                    continue
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                if rel in ALLOW_FILES:
                    continue
                scanned += 1
                findings.extend(scan_file(full, rel))

    if findings:
        for rel, ln, prim, line in findings:
            print(f"{rel}:{ln}: raw host primitive `{prim}` outside the unified allocator: {line}")
        print(f"check-host-alloc: FAIL ({len(findings)} finding(s))")
        return 1
    if not args.quiet:
        print(f"check-host-alloc: OK ({scanned} file(s) scanned, no raw host allocation/registration primitive "
              f"outside ggml_host_alloc)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
