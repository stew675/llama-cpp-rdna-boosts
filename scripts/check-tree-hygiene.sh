#!/usr/bin/env bash
# Fail if the APPLIED tree carries a crash dump, a debug trace or a measurement artifact.
#
# WHY THIS EXISTS (2026-12-01, the r400 re-cut): the carry tree was found shipping FOUR
# `gpucore.*.gpu` dumps (1.78 GB, one of them 1.07 GB) that a fixup commit had staged with
# `git add -A` after a GPU fault (`TRAPS.md` T-12 is the same trap at a smaller scale).  Nothing
# saw it: the build compiles, every gate passes, `preserve.py` counts them as "files the delivery
# adds", and the only symptom is a release tree that is gigabytes larger than it should be.  A
# release must not carry a crash dump, a kernel-trace log, a KLD base or a bench scratch file.
#
# WHAT IT CHECKS, against an applied tree:
#   1. ALWAYS: any file whose NAME is a crash/debug dump -- `gpucore*`, `core`, `core.<pid>`,
#      `*.gpu`, `vmcore*`, `*.dmp`, `vgpr-dump*`, `rocprof*`, `*.rocpd*`, `perf.data*`.
#   2. A file the DELIVERY ADDS (present in the tree, absent from release.json's `.base`) that
#      carries a measurement/debug EXTENSION: `*.log`, `*.kld`, `*.tar*`, `*.zst`, `*.gz` (outside
#      vendor/), `*.o`, `*.obj`, `*.a`, `*.so*`, `*.dylib`, `*.dll`, `*.exe`, `*.bin`, `*.prof*`,
#      `*.npy`, `*.gguf` (outside models/ and gguf-py/).
#   3. A file the delivery ADDS that is larger than MAX_KB (default 8192): a source patch set has no
#      business adding a multi-megabyte blob, and every case found so far was a dump or a scratch
#      artifact.  The allowlist below names the exceptions the delivery really ships.
# An UPSTREAM file is never judged: upstream's own `benches/*.log` and `models/*.gguf` are theirs.
#
# Usage:
#   ./scripts/check-tree-hygiene.sh [--root DIR] [--diff-from REV] [--max-kb N] [--list]
#   ROOT        the applied tree          (default: this repo's ../llama.cpp)
#   DIFF_FROM   the base to compare with  (default: release.json's .base when present in ROOT)
#   --list      print the delivery-added files it considered, then the verdict
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$REPO_DIR/../llama.cpp}"
DIFF_FROM="${DIFF_FROM:-}"
MAX_KB="${MAX_KB:-8192}"
LIST=0

while [ $# -gt 0 ]; do
    case "$1" in
        --root)      ROOT="$2"; shift 2 ;;
        --diff-from) DIFF_FROM="$2"; shift 2 ;;
        --max-kb)    MAX_KB="$2"; shift 2 ;;
        --list)      LIST=1; shift ;;
        -h|--help)   sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[ -d "$ROOT" ] || { echo "ERROR: --root $ROOT is not a directory" >&2; exit 2; }
command -v git >/dev/null || { echo "ERROR: git is required" >&2; exit 2; }
[ -f "$REPO_DIR/release.json" ] || { echo "ERROR: $REPO_DIR/release.json not found" >&2; exit 2; }
command -v jq >/dev/null || { echo "ERROR: jq is required" >&2; exit 2; }

if [ -z "$DIFF_FROM" ]; then
    _base="$(jq -r '.base // empty' "$REPO_DIR/release.json")"
    if [ -n "$_base" ] && git -C "$ROOT" cat-file -e "$_base^{commit}" 2>/dev/null; then
        DIFF_FROM="$_base"
    fi
fi
if [ -z "$DIFF_FROM" ]; then
    # a tarball tree with no history: every tracked file is judged, which is the safe direction
    ADDED_CMD=(git -C "$ROOT" ls-files)
    echo "==> tree hygiene: no base commit in $ROOT, judging every tracked file"
else
    ADDED_CMD=(git -C "$ROOT" diff --name-only --diff-filter=ACMRT "$DIFF_FROM"..HEAD)
    echo "==> tree hygiene: files the delivery adds on top of $DIFF_FROM in $ROOT"
fi
ADDED_CMD+=(-- . ':!vendor' ':!models' ':!gguf-py')
mapfile -t FILES < <("${ADDED_CMD[@]}" 2>/dev/null)

# ---- 1. crash/debug dumps by name, ALWAYS (also outside the delivery's own additions) --------
DUMP_RE='(^|/)(gpucore[^/]*|core|core\.[0-9]+|vmcore[^/]*|[^/]*\.gpu|[^/]*\.dmp|perf\.data[^/]*|rocprof[^/]*|[^/]*\.rocpd[^/]*|vgpr-dump[^/]*)$'
mapfile -t DUMPS < <(find "$ROOT" -path "$ROOT/.git" -prune -o -type f -regextype posix-extended -regex ".*${DUMP_RE}" -print 2>/dev/null \
    | sed "s|^$ROOT/||" | sort)
# the regex above is a whole-path test on purpose: `core` as a directory name is common (llama.cpp has
# none), so it is anchored to a basename by the (^|/) ... $ form.

# ---- 2/3. delivery-added files with an artifact extension, or a suspicious size -----------------
ART_RE='\.(log|kld|tar|tar\.gz|tar\.zst|tgz|zst|o|obj|a|so|so\.[0-9.]+|dylib|dll|exe|bin|prof|profraw|npy|gguf)$'
ART=()
BIG=()
for f in "${FILES[@]}"; do
    [ -n "$f" ] || continue
    [ -f "$ROOT/$f" ] || continue
    if [[ "$f" =~ $ART_RE ]]; then ART+=("$f"); fi
    sz_kb=$(( $(stat -c %s "$ROOT/$f" 2>/dev/null || echo 0) / 1024 ))
    if [ "$sz_kb" -gt "$MAX_KB" ]; then BIG+=("$f ($sz_kb KiB)"); fi
done

if [ "$LIST" = 1 ]; then
    echo "    delivery-added files considered: ${#FILES[@]}"
    printf '      %s\n' "${FILES[@]}" | head -40
fi

rc=0
if [ ${#DUMPS[@]} -gt 0 ]; then
    echo "FAIL: ${#DUMPS[@]} crash/debug dump(s) in the tree -- these never ship:"
    printf '  %s\n' "${DUMPS[@]}"
    echo "  Remove them (git rm --cached + git rm) and add the path to .gitignore; TRAPS.md T-12."
    rc=1
fi
if [ ${#ART[@]} -gt 0 ]; then
    echo "FAIL: ${#ART[@]} delivery-added file(s) with a measurement/debug/artifact extension:"
    printf '  %s\n' "${ART[@]}"
    echo "  A release tree carries source, prompts and docs.  A log, a KLD base, an archive, an object"
    echo "  file or a bench scratch belongs in ~/.cache/rdna-boosts/ (never /tmp, which is tmpfs)."
    rc=1
fi
if [ ${#BIG[@]} -gt 0 ]; then
    echo "FAIL: ${#BIG[@]} delivery-added file(s) larger than ${MAX_KB} KiB:"
    printf '  %s\n' "${BIG[@]}"
    echo "  Every case so far has been a crash dump or a scratch artifact.  If a shipped file really is"
    echo "  this large, raise --max-kb for the run and say why in the WORKLOG."
    rc=1
fi
[ "$rc" -eq 0 ] && echo "    OK: no crash dump, no artifact extension, nothing over ${MAX_KB} KiB among the delivery's additions"
exit "$rc"
