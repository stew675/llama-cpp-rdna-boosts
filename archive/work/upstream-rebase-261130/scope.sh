#!/bin/bash
# Regenerate the campaign's measured scope files from ~/llama.cpp.
#
#   ./scope.sh [BASE] [TIP] [DELIV-TIP]
#
# BASE      the release base the delivery set is cut against      (default: release.json .base)
# TIP       the upstream snapshot to re-base onto                  (default: origin/master in ~/llama.cpp)
# DELIV-TIP the delivery branch tip = BASE + all default blocks    (default: rebase-261130/carry)
#
# Writes CONFLICT-MAP.tsv and BLOCK-SURFACE.tsv beside this script.  Read-only: it never touches a
# branch, never builds, never runs a GPU.
#
# Why it exists: the ladder's shape (which upstream commits collide, how hard, and with which block)
# is the campaign's scope estimate.  Re-derive it whenever the snapshot moves; never carry an old one.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
DELIV_REPO=$(cd "$HERE/../.." && pwd)
LLAMA=${LLAMA:-$HOME/llama.cpp}

cd "$LLAMA"

BASE=${1:-$(python3 -c "import json;print(json.load(open('$DELIV_REPO/release.json'))['base'])")}
TIP=${2:-origin/master}
DELIV=${3:-rebase-261130/carry}

git rev-parse -q --verify "$BASE"    >/dev/null || { echo "no such BASE: $BASE" >&2; exit 1; }
git rev-parse -q --verify "$TIP"     >/dev/null || { echo "no such TIP: $TIP" >&2; exit 1; }
git rev-parse -q --verify "$DELIV"   >/dev/null || { echo "no such DELIV: $DELIV" >&2; exit 1; }

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

# 1. the three file sets
git diff --name-only "$BASE" "$DELIV" | sort -u          > "$TMP/deliv-files"
git diff --name-only "$BASE" "$TIP"   | sort -u          > "$TMP/up-files"
comm -12 "$TMP/deliv-files" "$TMP/up-files"              > "$TMP/overlap"

# 2. CONFLICT-MAP.tsv — one row per upstream commit that touches a delivery file.
{
  printf 'ord\tsha\tdate\toverlap_files\toverlap_delta\tsubject\n'
  i=0
  for sha in $(git rev-list --reverse "$BASE..$TIP"); do
    i=$((i+1))
    ov=$(git show --name-only --format= "$sha" | grep -Fxf "$TMP/overlap" || true)
    [ -z "$ov" ] && continue
    n=$(printf '%s\n' "$ov" | grep -c .)
    delta=$(git show --numstat --format= "$sha" -- $ov | awk '{a+=$1;d+=$2} END{printf "+%d/-%d",a,d}')
    printf '%03d\t%s\t%s\t%d\t%s\t%s\n' \
      "$i" "$(git rev-parse --short "$sha")" "$(git log -1 --format=%cs "$sha")" \
      "$n" "$delta" "$(git log -1 --format=%s "$sha")"
  done
} > "$HERE/CONFLICT-MAP.tsv"

# 3. BLOCK-SURFACE.tsv — per delivery block, the files it shares with the upstream delta.
{
  printf 'block\toverlap_files\tfiles_in_block\tfile\tup_add\tup_del\n'
  for p in "$DELIV_REPO"/patches/*.patch; do
    blk=$(basename "$p" .patch); blk=${blk%%-*}
    sed -n 's|^diff --git a/||p' "$p" | sed 's| b/.*||' | sort -u > "$TMP/blk"
    ntot=$(grep -c . "$TMP/blk")
    comm -12 "$TMP/blk" "$TMP/overlap" > "$TMP/blkov"
    n=$([ -s "$TMP/blkov" ] && grep -c . "$TMP/blkov" || echo 0)
    while read -r f; do
      read -r a d <<<"$(git diff --numstat "$BASE" "$TIP" -- "$f" | awk '{print $1" "$2}')"
      printf '%s\t%d\t%d\t%s\t%s\t%s\n' "$blk" "$n" "$ntot" "$f" "$a" "$d"
    done < "$TMP/blkov"
  done
} > "$HERE/BLOCK-SURFACE.tsv"

# 4. a one-screen summary for the ledger
echo "scope: base=$BASE tip=$TIP deliv=$DELIV"
echo "  upstream commits   $(git rev-list --count "$BASE..$TIP")"
echo "  delivery files     $(grep -c . "$TMP/deliv-files")"
echo "  upstream files     $(grep -c . "$TMP/up-files")"
echo "  overlapping files  $(grep -c . "$TMP/overlap")"
echo "  colliding commits  $(($(grep -c . "$HERE/CONFLICT-MAP.tsv") - 1))"
echo "  wrote CONFLICT-MAP.tsv BLOCK-SURFACE.tsv"
