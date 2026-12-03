#!/usr/bin/env bash
# chain-cut.sh -- build the T7 chain: one commit per LAYER block, in block order, in a clean tree at the base.
#
# This is the commit walk Stage 3 of `wip/patch-restructure` (T7) runs, and the only place the block labels live is
# `BLOCKS.tsv` (so a re-cut cannot drift from the numbering).
#
# WHY IT IS A FILE AND NOT A ONE-OFF SHELL LINE: the chain is the deliverable's shape, the labels are its record, and
# a scratch script in $TMPDIR dies with the next reboot.  `$TMPDIR` is tmpfs on these boxes anyway -- the rung trees
# alone are ~350 MB of RAM taken from the page cache the models need.
#
# USAGE
#   ./chain-cut.sh --repo ~/llama-recut --rungs ~/.cache/rdna-boosts/t7/rungs [--base-ref <sha>]
#
# A block may name an AUTHOR in BLOCKS.tsv's optional fourth column (only block 0009 does: the TQ1_0/TQ2_0 path is
# whole-cloth contributor PR #358, and the credit policy makes them the block's author rather than a trailer).  No
# other block carries a trailer: the r383 layer re-cut drops the per-block Co-authored-by/Reported-by trailers by the
# maintainer's decision (CONTRIBUTORS.md is the register; the layer blocks mix several contributions).
#
#   --repo       a clean git checkout whose HEAD is the base commit (chain_build.py's rung 00 holds the same tree)
#   --rungs      the directory chain_build.py wrote (`r00-base`, `r0000` ... `r0300`)
#   --base-ref   reset the repo to this commit first (default: the current HEAD)
#
# The rungs are applied CUMULATIVELY: for each block, the files the rung lists are copied over the tree and the paths
# in its `.deleted` list are removed.  Then one commit per block, subject `rdna-boosts: block NNNN: <label>`.
#
# EXIT  0 = the chain was built; 1 = a rung is missing or the tree did not move; 2 = usage.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=""
RUNGS=""
BASE_REF=""
while [ $# -gt 0 ]; do
  case "$1" in
    --repo)     REPO=$2; shift 2 ;;
    --rungs)    RUNGS=$2; shift 2 ;;
    --base-ref) BASE_REF=$2; shift 2 ;;
    -h|--help)  sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "chain-cut: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$REPO" ] && [ -n "$RUNGS" ] || { echo "chain-cut: --repo and --rungs are required" >&2; exit 2; }
[ -f "$HERE/BLOCKS.tsv" ] || { echo "chain-cut: BLOCKS.tsv not found next to the script" >&2; exit 2; }
[ -d "$RUNGS/r00-base" ] || { echo "chain-cut: $RUNGS/r00-base is missing -- run chain_build.py first" >&2; exit 2; }

cd "$REPO"
if [ -n "$BASE_REF" ]; then git reset -q --hard "$BASE_REF"; fi

n=0
while IFS=$'\t' read -r blk layer label author; do
  case "$blk" in ''|'#'*) continue ;; esac
  R="$RUNGS/r$blk"
  [ -d "$R" ] || { echo "chain-cut: rung $R is missing" >&2; exit 1; }
  before=$(git rev-parse HEAD)
  if [ -s "$R/.deleted" ]; then
    while IFS= read -r p; do [ -n "$p" ] && rm -f -- "$p"; done < "$R/.deleted"
  fi
  # copy exactly the files this rung lists (never a blanket rsync: a file the rung does not name is untouched)
  ( cd "$R" && find . -type f ! -name '.rung' ! -name '.deleted' -printf '%P\n' | while IFS= read -r p; do
      mkdir -p "$(dirname "$p")"
      cp -a -- "$p" "$REPO/$p"
    done )
  git add -A
  # <author> is empty for every block but the one that IS whole-cloth an external contributor's work (BLOCKS.tsv
  # explains why 0009 carries one): AGENTS.md's credit policy makes that person the block's AUTHOR.  The committer
  # is always the series identity, so `apply-all.sh`'s determinism is unaffected.
  if [ -n "${author:-}" ]; then
    git -c user.name="rdna-boosts recut" -c user.email="recut@local" \
        commit -q --author="$author" -m "rdna-boosts: block $blk: $label"
  else
    git -c user.name="rdna-boosts recut" -c user.email="recut@local" \
        commit -q -m "rdna-boosts: block $blk: $label"
  fi
  after=$(git rev-parse HEAD)
  [ "$before" != "$after" ] || { echo "chain-cut: block $blk committed NOTHING" >&2; exit 1; }
  printf "  %s  %-7s %s\n" "$blk" "$layer" "$(git show --shortstat --oneline HEAD | tail -1 | sed 's/^ *//')"
  n=$((n + 1))
done < <(grep -v '^#' "$HERE/BLOCKS.tsv")

echo "chain-cut: $n block commit(s); tip tree $(git rev-parse HEAD^{tree})"
