#!/usr/bin/env bash
# fa-3way.sh -- produce the 3-way merge of one FlashAttention source for the D104 port, WITHOUT entering
# merge state (so the branch is always recoverable and no half-resolved merge is ever left behind).
#
#   ./fa-3way.sh fattn-tile.cuh
#
# base   = c94333133   (94a1e4b72's parent = the ladder position carry is based on -- NOT master's tip)
# ours   = the working tree's copy on rebase-261130/d104-port
# theirs = 94a1e4b72
#
# Writes /tmp/d104/3way/<file>.{base,ours,theirs,merged}.  `merged` carries --diff3 markers; resolve them
# one region at a time with the delivery's version as the reference for its own code (see D104-PORT.md).
#
# Why the base matters: with the port staged on a branch, `git merge-file` reproduces exactly what
# `git merge 94a1e4b72` would have produced for that file, and it costs nothing to redo.  TRAPS.md T-43's
# lesson applies to `preserve.py`, not here: this base IS the ladder position.
set -euo pipefail
f=${1:?usage: fa-3way.sh <fattn-file.cuh|.cu>}
root=$(git rev-parse --show-toplevel)
d=/tmp/d104/3way
mkdir -p "$d"
b=$(basename "$f")
git -C "$root" show c94333133:ggml/src/ggml-cuda/"$b" > "$d/$b.base"
git -C "$root" show 94a1e4b72:ggml/src/ggml-cuda/"$b" > "$d/$b.theirs"
cp "$root/ggml/src/ggml-cuda/$b" "$d/$b.ours"
git merge-file -p --diff3 --marker-size=7 "$d/$b.ours" "$d/$b.base" "$d/$b.theirs" > "$d/$b.merged" || true
printf '%-20s regions=%s  base=%s ours=%s theirs=%s\n' "$b" \
    "$(grep -c '^<<<<<<<' "$d/$b.merged" || true)" \
    "$(wc -l < "$d/$b.base")" "$(wc -l < "$d/$b.ours")" "$(wc -l < "$d/$b.theirs")"
printf 'merged: %s\n' "$d/$b.merged"
