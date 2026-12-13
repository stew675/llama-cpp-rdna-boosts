#!/usr/bin/env bash
# rebuild-matrix.sh -- how many objects does touching THIS header rebuild?
#
# The instrument behind wip/fa-tu-decoupling/MEASUREMENTS.md §M1.  It is both the design's oracle and the
# re-base drift detector: a hop that moves a policy header back into a kernel instantiation's include cone
# shows up here as one number, before any gate can see it.
#
# Method: save the file's mtime, `touch` it, ask the build system what it WOULD do (a dry run -- nothing is
# compiled), count the unique `-o <name>.o` targets, restore the mtime.  A `trap` restores on interrupt too,
# so an aborted run cannot leave a bogus timestamp behind.
#
# Counts are exact modulo ccache: a dry run lists every rebuild the build system would issue, and ccache
# decides at compile time whether each is a hit.  For the *cone* that is what matters.
#
# USAGE
#   tools/rebuild-matrix.sh [-B BUILD_DIR] [-T TARGET] FILE...
#     -B  build dir (default: $HOME/llama.cpp/build-rocm)
#     -T  cmake target (default: ggml-hip)
#   FILE...  header or source files to probe (absolute, or relative to the build's source dir)
#
# Output: TSV `file <TAB> objects <TAB> fa_instance_objects`, plus '#' comment lines on stderr/stdout.
# Exit: 0 on a complete run; 2 on a usage/setup error.
#
# NOTE: this is a BUILD probe, not a benchmark -- it asks the build system questions and compiles nothing.
# Even so, do not run it beside a timing arm (`AGENTS.md`): it walks the whole build graph.

set -u

BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
TARGET="${TARGET:-ggml-hip}"

usage() { awk 'NR>=3 && /^#/ {sub(/^# ?/,""); print} NR>=3 && !/^#/ {exit}' "${BASH_SOURCE[0]}"; exit 2; }

while getopts "B:T:h" opt; do
    case "$opt" in
        B) BUILD_DIR="$OPTARG" ;;
        T) TARGET="$OPTARG" ;;
        h|*) usage ;;
    esac
done
shift $((OPTIND - 1))
[ "$#" -ge 1 ] || usage
[ -f "$BUILD_DIR/CMakeCache.txt" ] || { echo "rebuild-matrix: no CMakeCache.txt in $BUILD_DIR" >&2; exit 2; }

SRC_DIR=$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$BUILD_DIR/CMakeCache.txt")
GEN=$(sed -n 's/^CMAKE_GENERATOR:INTERNAL=//p' "$BUILD_DIR/CMakeCache.txt")
echo "# build=$BUILD_DIR generator=$GEN target=$TARGET" >&2
echo "# file	objects	fa_instance_objects"

PEND_PATH=""
PEND_STAMP=""
cleanup() {
    if [ -n "$PEND_PATH" ] && [ -n "$PEND_STAMP" ]; then
        touch -r "$PEND_STAMP" "$PEND_PATH" 2>/dev/null || true
        rm -f "$PEND_STAMP"
    fi
}
trap cleanup EXIT INT TERM

for h in "$@"; do
    path="$h"
    [ -f "$path" ] || path="$SRC_DIR/$h"
    if [ ! -f "$path" ]; then
        echo "rebuild-matrix: no such file: $h" >&2
        continue
    fi

    # mtime round-trip: stamp, touch, dry-run, restore.
    PEND_STAMP=$(mktemp "${TMPDIR:-/tmp}/fatumt.XXXXXX")
    PEND_PATH="$path"
    touch -r "$path" "$PEND_STAMP"
    touch "$path"

    out=$(cmake --build "$BUILD_DIR" --target "$TARGET" -- -n 2>/dev/null)
    objs=$(printf '%s\n' "$out" | grep -o -- '-o [^ ]*\.o' | sed 's/^-o //' | sort -u)
    total=$(printf '%s\n' "$objs" | sed '/^$/d' | wc -l)
    fa=$(printf '%s\n' "$objs" | grep -c 'template-instances/fattn-')

    touch -r "$PEND_STAMP" "$path"
    rm -f "$PEND_STAMP"
    PEND_PATH=""
    PEND_STAMP=""

    printf '%s\t%d\t%d\n' "${path#"$SRC_DIR"/}" "$total" "$fa"
done
