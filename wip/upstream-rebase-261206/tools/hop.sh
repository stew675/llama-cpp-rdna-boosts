#!/usr/bin/env bash
# hop.sh -- carry a hop's upstream commits onto the delivery tree, one at a time, stopping at the FIRST
# conflict so each conflict stays attached to the commit that caused it.
#
# WHY one at a time (wip/upstream-rebase-261206/PROCEDURE.md section 3): a single `git merge` throws the
# whole hop's conflict set at you at once, with upstream's intent for each hunk no longer visible.  The
# per-commit carry is what makes the Q1/Q2/Q3 classification (PROCEDURE.md section 0) possible, and it is
# free for the majority of commits, which do not overlap the delivery at all.
#
# Usage:
#   tools/hop.sh 0f72a8695..e89795bf7          # a range from HOP-PLAN.tsv, inclusive
#   tools/hop.sh --dry 0f72a8695..e89795bf7    # only print what would be carried
#   tools/hop.sh --continue                    # resume after resolving a conflict by hand
#
# Environment:
#   CARRY_BRANCH   default rebase-261206/carry
#   UP_BRANCH      default rebase-261206/up
#   REPO           default ~/llama.cpp
#
# Exit: 0 = the whole range carried, 2 = stopped at a conflict (resolve, then --continue),
#       1 = refused (dirty tree, no branch, range not on the upstream branch).
set -uo pipefail

REPO="${REPO:-$HOME/llama.cpp}"
CARRY_BRANCH="${CARRY_BRANCH:-rebase-261206/carry}"
UP_BRANCH="${UP_BRANCH:-rebase-261206/up}"
DRY=0
RESUME=0

while [ $# -gt 0 ]; do
    case "$1" in
        --dry)      DRY=1; shift ;;
        --continue) RESUME=1; shift ;;
        -h|--help)  sed -n '1,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*)         echo "hop.sh: unknown option $1" >&2; exit 1 ;;
        *)          RANGE="$1"; shift ;;
    esac
done

cd "$REPO" || { echo "hop.sh: no repo at $REPO" >&2; exit 1; }
git rev-parse --git-dir >/dev/null 2>&1 || { echo "hop.sh: $REPO is not a git checkout" >&2; exit 1; }

# ---- refuse an unsafe starting state (TRAPS.md T-5: never inherit or leave a half-resolved merge) ------
if [ "$RESUME" = 0 ]; then
    if [ -n "$(git status --porcelain)" ]; then
        echo "hop.sh: REFUSED -- working tree is dirty:" >&2
        git status --short | head -20 >&2
        echo "           commit, stash or reset before carrying a hop." >&2
        exit 1
    fi
    for f in CHERRY_PICK_HEAD MERGE_HEAD REVERT_HEAD rebase-merge rebase-apply; do
        p="$(git rev-parse --git-path "$f" 2>/dev/null)"
        [ -e "$p" ] && { echo "hop.sh: REFUSED -- $f is present; finish or abort that operation first" >&2; exit 1; }
    done
    cur="$(git rev-parse --abbrev-ref HEAD)"
    [ "$cur" = "$CARRY_BRANCH" ] || {
        echo "hop.sh: REFUSED -- on branch '$cur', expected '$CARRY_BRANCH'" >&2
        echo "           git checkout -B $CARRY_BRANCH <previous carry tip>" >&2
        exit 1; }
    git rev-parse --verify --quiet "$UP_BRANCH" >/dev/null || {
        echo "hop.sh: REFUSED -- no '$UP_BRANCH' branch; set it to the hop's upstream point first" >&2
        exit 1; }
fi

# ---- resolve the range ---------------------------------------------------------------------------------
if [ "$RESUME" = 0 ]; then
    [ -n "${RANGE:-}" ] || { echo "hop.sh: need a range, e.g. 0f72a8695..e89795bf7" >&2; exit 1; }
    # every commit in the range must already be on the upstream branch: a hop may not invent history
    missing="$(git rev-list --count "$RANGE" --not "$UP_BRANCH" 2>/dev/null || echo ERR)"
    [ "$missing" = "ERR" ] && { echo "hop.sh: bad range '$RANGE'" >&2; exit 1; }
    [ "$missing" = "0" ] || {
        echo "hop.sh: REFUSED -- $missing commit(s) of '$RANGE' are not on '$UP_BRANCH'" >&2
        echo "           the hop's upstream point has not been moved far enough" >&2
        exit 1; }
    COMMITS="$(git rev-list --reverse "$RANGE")"
    TOTAL="$(printf '%s\n' "$COMMITS" | wc -l)"
    echo "hop.sh: carrying $TOTAL commit(s) onto $CARRY_BRANCH"
else
    TOTAL=0
    echo "hop.sh: resuming the in-progress cherry-pick"
fi

# ---- carry --------------------------------------------------------------------------------------------
n=0
for c in ${COMMITS:-}; do
    n=$((n+1))
    subj="$(git log -1 --format=%s "$c")"
    if [ "$DRY" = 1 ]; then
        printf '  [%d/%d] %s %s\n' "$n" "$TOTAL" "$c" "$subj"
        continue
    fi
    printf '  [%d/%d] %s %s ... ' "$n" "$TOTAL" "$c" "$subj"
    if git cherry-pick -x "$c" >/dev/null 2>&1; then
        echo "ok"
    else
        echo "CONFLICT"
        echo
        echo "  hop.sh: stopped at $c ($subj)"
        echo "  conflicted paths:"
        git diff --name-only --diff-filter=U | sed 's/^/    /'
        echo
        echo "  Resolve per PROCEDURE.md section 3.1 (Q1 union / Q2 delivery mechanism + upstream capability /"
        echo "  Q3 DECISION -> abort and ask).  Read BOTH sides first:"
        echo "    git show :2:<path>   # ours   = the delivery"
        echo "    git show :3:<path>   # theirs = upstream"
        echo
        echo "  Then:  git add <paths> && tools/hop.sh --continue"
        echo "  Or:    git cherry-pick --abort        (safe ONLY before staging a resolution, T-5)"
        exit 2
    fi
done

[ "$DRY" = 1 ] && exit 0

echo
echo "hop.sh: carried -- tree $(git rev-parse HEAD^{tree})"
echo "  next: the guard (PROCEDURE.md section 4)"
echo "    wip/upstream-rebase-261206/tools/preserve.py --before <prev> <prev-carry> --after <this> <this-carry>"
echo "  then: build + coherence (PROCEDURE.md section 5)"
exit 0
