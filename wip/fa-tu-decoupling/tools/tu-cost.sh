#!/usr/bin/env bash
# tu-cost.sh -- what does ONE translation unit cost to compile (wall, peak RSS, object size)?
#
# The instrument behind wip/fa-tu-decoupling/MEASUREMENTS.md §M2.  It replays the exact command the build
# recorded in compile_commands.json for a matching TU, with its `-o` redirected to a scratch path, so:
#   * nothing in the build tree is touched or invalidated,
#   * a compiler-cache launcher in the command line (ccache) is stripped, so the number is a COLD compile,
#   * the measurement is repeatable on any box and any arch.
#
# USAGE
#   tools/tu-cost.sh [-B BUILD_DIR] PATTERN
#     -B       build dir holding compile_commands.json (default: $HOME/llama.cpp/build-rocm)
#     PATTERN  a substring of a TU's path, e.g. fattn-tile-instance-q8_0-q8_0.cu
#
# Output: `# tu <path>` then `wall=<s> maxrss=<kB> object=<bytes>`; the scratch object is removed.
# Exit: 2 on a usage/setup error or no match; 0 on success.
#
# NOTE: a cold FA TU is 5-120 s of pure CPU (`-j1`).  Do not run this beside a timing arm.

set -u

BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"

usage() { awk 'NR>=3 && /^#/ {sub(/^# ?/,""); print} NR>=3 && !/^#/ {exit}' "${BASH_SOURCE[0]}"; exit 2; }

while getopts "B:h" opt; do
    case "$opt" in
        B) BUILD_DIR="$OPTARG" ;;
        h|*) usage ;;
    esac
done
shift $((OPTIND - 1))
[ "$#" -eq 1 ] || usage
PATTERN="$1"
CC_JSON="$BUILD_DIR/compile_commands.json"
[ -f "$CC_JSON" ] || { echo "tu-cost: no compile_commands.json in $BUILD_DIR" >&2; exit 2; }

out_obj=$(mktemp "${TMPDIR:-/tmp}/tucost.XXXXXX.o")
rm -f "$out_obj"
cmd=$(python3 - "$CC_JSON" "$PATTERN" "$out_obj" <<'PY'
import json, re, sys
cc_json, pattern, out_obj = sys.argv[1], sys.argv[2], sys.argv[3]
entries = json.load(open(cc_json))
hits = [e for e in entries if pattern in e["file"]]
if not hits:
    sys.exit(3)
cmd = hits[0]["command"]
# redirect the object output, and drop a compiler-cache launcher so the compile is cold
cmd = re.sub(r'-o\s+\S+\.o', '-o ' + out_obj, cmd, count=1)
cmd = re.sub(r'^\s*ccache\s+', '', cmd)
print(hits[0]["file"])
print(cmd)
PY
) || { rc=$?; [ "$rc" -eq 3 ] && echo "tu-cost: no TU matching '$PATTERN'" >&2 || echo "tu-cost: failed to read $CC_JSON" >&2; rm -f "$out_obj"; exit 2; }

tu=$(printf '%s\n' "$cmd" | head -1)
line=$(printf '%s\n' "$cmd" | tail -n +2)
echo "# tu $tu"
# shellcheck disable=SC2086
/usr/bin/time -f "wall=%es maxrss=%MkB" bash -c "$line"
if [ -f "$out_obj" ]; then
    printf 'object=%s bytes\n' "$(stat -c %s "$out_obj")"
else
    echo "tu-cost: compiler produced no object" >&2
    exit 2
fi
rm -f "$out_obj"
