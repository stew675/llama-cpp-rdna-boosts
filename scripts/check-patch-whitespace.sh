#!/usr/bin/env bash
# Fail on whitespace errors in the DIFFS of a commit range -- the same classes
# `git am` / `git apply` warn about when a patch series is applied, including a
# "new blank line at EOF" (`git am` prints `warning: N lines add whitespace
# errors`).  A warning during every consumer's apply is a defect in the set, so
# this check is a hard failure in validate-set.sh and make-patches.sh.
#
# Usage: check-patch-whitespace.sh <repo> <rev-range>
#   e.g. check-patch-whitespace.sh /tmp/llama-src "HEAD~21..HEAD"
#        check-patch-whitespace.sh ~/llama.cpp "9c6a37dab..2580f1885"
#
# The whitespace set is explicit so a local core.whitespace setting cannot hide
# a class; it matches git's default (trailing whitespace, space before tab and
# a blank line at EOF).  A commit that exists only as a merge commit is checked
# against its first parent like `git show --check` does.
set -euo pipefail

[ $# -eq 2 ] || { echo "Usage: $0 <repo> <rev-range>" >&2; exit 2; }
repo="$1"
range="$2"
[ -d "$repo/.git" ] || [ -f "$repo/.git" ] || { echo "ERROR: $repo is not a git checkout" >&2; exit 1; }

ws="blank-at-eol,blank-at-eof,space-before-tab"
bad=0
while IFS= read -r c; do
  [ -n "$c" ] || continue
  set +e
  out="$(git -C "$repo" -c core.whitespace="$ws" diff --check "$c^" "$c" 2>&1)"
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "FAIL: whitespace error in $(git -C "$repo" log -1 --format='%h %s' "$c"):" >&2
    printf '%s\n' "$out" >&2
    bad=1
  fi
done < <(git -C "$repo" rev-list --reverse "$range")

if [ "$bad" -ne 0 ]; then
  echo "ERROR: fix the whitespace above in the block commit(s) before cutting the patch set." >&2
  echo "       (git am prints these as 'warning: N lines add whitespace errors' at apply time.)" >&2
  exit 1
fi
echo "whitespace OK: $range"
