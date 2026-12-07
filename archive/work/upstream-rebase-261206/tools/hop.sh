#!/usr/bin/env bash
# hop.sh -- carry a hop's upstream commits onto the delivery tree, one at a time, stopping at the FIRST
# conflict so each conflict stays attached to the commit that caused it.
#
# WHY one at a time (archive/work/upstream-rebase-261206/PROCEDURE.md section 3): a single `git merge` throws the
# whole hop's conflict set at you at once, with upstream's intent for each hunk no longer visible.  The
# per-commit carry is what makes the Q1/Q2/Q3 classification (PROCEDURE.md section 0) possible, and it is
# free for the majority of commits, which do not overlap the delivery at all.
#
# Usage:
#   tools/hop.sh 0f72a8695..e89795bf7          # a range from HOP-PLAN.tsv, inclusive
#   tools/hop.sh --dry 0f72a8695..e89795bf7    # only print what would be carried
#   tools/hop.sh --continue                    # finish the in-progress pick, then carry the REST of the hop
#
# Environment:
#   CARRY_BRANCH   default rebase-261206/carry
#   UP_BRANCH      default rebase-261206/up
#   REPO           default ~/llama.cpp
#
# Exit: 0 = the whole range carried (VERIFIED, not assumed), 2 = stopped at a conflict (resolve, then
#       --continue) or the range was found NOT fully carried, 1 = refused (dirty tree, no branch, range not on
#       the upstream branch, no recorded hop to resume).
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
# The hop's range and start point are recorded so --continue can finish the in-progress cherry-pick AND
# carry the REST of the hop.  Without this, `--continue` was a no-op that printed the tree and exited 0
# with the cherry-pick still pending (HOP-1, 2026-12-06: 10 of 21 commits silently not carried).
HOP_STATE="$(git rev-parse --git-dir)/hop-range"

if [ "$RESUME" = 0 ]; then
    [ -n "${RANGE:-}" ] || { echo "hop.sh: need a range, e.g. 0f72a8695..e89795bf7" >&2; exit 1; }
    # every commit in the range must already be on the upstream branch: a hop may not invent history
    missing="$(git rev-list --count "$RANGE" --not "$UP_BRANCH" 2>/dev/null || echo ERR)"
    [ "$missing" = "ERR" ] && { echo "hop.sh: bad range '$RANGE'" >&2; exit 1; }
    [ "$missing" = "0" ] || {
        echo "hop.sh: REFUSED -- $missing commit(s) of '$RANGE' are not on '$UP_BRANCH'" >&2
        echo "           the hop's upstream point has not been moved far enough" >&2
        exit 1; }
    START="$(git rev-parse HEAD)"
    printf 'range=%s\nstart=%s\n' "$RANGE" "$START" > "$HOP_STATE"
    [ "$DRY" = 1 ] && rm -f "$HOP_STATE"
    COMMITS="$(git rev-list --reverse "$RANGE")"
    TOTAL="$(printf '%s\n' "$COMMITS" | wc -l)"
    echo "hop.sh: carrying $TOTAL commit(s) onto $CARRY_BRANCH"
else
    [ -f "$HOP_STATE" ] || {
        echo "hop.sh: REFUSED -- no '$HOP_STATE'; cannot tell which hop is being resumed." >&2
        echo "           Re-run with the hop's range instead: tools/hop.sh <first>..<last>" >&2
        exit 1; }
    RANGE="$(sed -n 's/^range=//p' "$HOP_STATE")"
    START="$(sed -n 's/^start=//p' "$HOP_STATE")"
    [ -n "$RANGE" ] && [ -n "$START" ] || { echo "hop.sh: REFUSED -- '$HOP_STATE' is malformed" >&2; exit 1; }
    if [ -e "$(git rev-parse --git-path CHERRY_PICK_HEAD)" ]; then
        printf 'hop.sh: finishing the in-progress cherry-pick ... '
        if GIT_EDITOR=true git cherry-pick --continue >/dev/null 2>&1; then
            echo "ok ($(git log -1 --format='%h %s' | cut -c1-70))"
        else
            echo "STILL BLOCKED"
            echo "  hop.sh: the cherry-pick is not resolved yet.  Unmerged paths:"
            git diff --name-only --diff-filter=U | sed 's/^/    /'
            echo "  Resolve per PROCEDURE.md section 3.1, then: git add <paths> && tools/hop.sh --continue"
            exit 2
        fi
    fi
    # the rest of the hop: every commit of the range that is not yet carried (-x records the source sha)
    carried="$(git log --format=%B "$START"..HEAD | sed -n 's/^(cherry picked from commit \([0-9a-f]\{7,40\}\))$/\1/p' | tr '\n' ' ')"
    skipped="$(sed -n 's/^skipped=//p' "$HOP_STATE" 2>/dev/null | tr '\n' ' ')"
    COMMITS=""
    for c in $(git rev-list --reverse "$RANGE"); do
        case " $carried $skipped " in *" $c "*) continue ;; esac
        COMMITS="$COMMITS $c"
    done
    TOTAL="$(printf '%s\n' ${COMMITS:-} | grep -c . )"
    echo "hop.sh: resuming -- $TOTAL commit(s) of '$RANGE' still to carry"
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
    GITERR="$(mktemp)"
    if git cherry-pick -x "$c" >/dev/null 2>"$GITERR"; then
        echo "ok"
        rm -f "$GITERR"
    elif [ -e "$(git rev-parse --git-path CHERRY_PICK_HEAD)" ] \
            && [ -z "$(git diff --name-only --diff-filter=U)" ] && git diff --cached --quiet; then
        # the pick is genuinely EMPTY (git left CHERRY_PICK_HEAD and an index identical to HEAD): the change
        # is already on this tree.  Skip it, but SAY so and record it in the hop state, because an empty pick
        # leaves no `-x` trailer for the final check.  Requiring CHERRY_PICK_HEAD is what keeps a commit git
        # REFUSED to pick (a merge commit without -m, a bad patch) from being skipped as if it were empty.
        git cherry-pick --skip >/dev/null 2>&1
        printf 'skipped=%s\n' "$c" >> "$HOP_STATE"
        echo "empty -- already on the tree, skipped"
        rm -f "$GITERR"
    else
        echo "FAILED"
        echo
        echo "  hop.sh: stopped at $c ($subj)"
        if [ -s "$GITERR" ]; then sed 's/^/    git: /' "$GITERR"; fi
        rm -f "$GITERR"
        if [ -e "$(git rev-parse --git-path CHERRY_PICK_HEAD)" ]; then
            echo "  conflicted paths:"
            git diff --name-only --diff-filter=U | sed 's/^/    /'
            echo
            echo "  Resolve per PROCEDURE.md section 3.1 (Q1 union / Q2 delivery mechanism + upstream capability /"
            echo "  Q3 DECISION -> abort and ask).  Read BOTH sides first:"
            echo "    git show :2:<path>   # ours   = the delivery"
            echo "    git show :3:<path>   # theirs = upstream"
            echo
            echo "  Then:  git add <paths> && tools/hop.sh --continue   (finishes this pick AND the rest of the hop)"
            echo "  Or:    git cherry-pick --abort && rm -f $(git rev-parse --git-dir)/hop-range"
            echo "         (--abort is safe ONLY before staging a resolution, T-5)"
        else
            echo "  git refused this pick and left no cherry-pick in progress (a merge commit without -m, a bad"
            echo "  patch, a missing object).  Nothing is staged; fix the cause and re-run this range."
        fi
        exit 2
    fi
done
[ "$DRY" = 1 ] && exit 0

# ---- verify the WHOLE range is carried -----------------------------------------------------------------
# T-70: `carried -- tree <sha>` must never be printed for a partial hop.  hop.sh used to exit 0 here with a
# cherry-pick still pending and half the range uncarried (HOP-1, 2026-12-06).  The proof is the `-x` trailer,
# not a sha comparison: cherry-pick rewrites the sha, so `git log <range> --not <carry>` is never empty.
carried="$(git log --format=%B "$START"..HEAD | sed -n 's/^(cherry picked from commit \([0-9a-f]\{7,40\}\))$/\1/p' | tr '\n' ' ')"
skipped="$(sed -n 's/^skipped=//p' "$HOP_STATE" 2>/dev/null | tr '\n' ' ')"
left=""
for c in $(git rev-list --reverse "$RANGE"); do
    case " $carried $skipped " in *" $c "*) ;; *) left="$left $c" ;; esac
done
if [ -n "$left" ]; then
    echo
    echo "hop.sh: ERROR -- '$RANGE' is NOT fully carried; 'carried -- tree' is NOT printed." >&2
    echo "  not on $CARRY_BRANCH (no '(cherry picked from commit <sha>)' trailer):" >&2
    for c in $left; do echo "    $c $(git log -1 --format=%s "$c")" >&2; done
    echo "  An empty or already-applied pick is skipped automatically; anything else here is a lost step." >&2
    echo "  Resolve it, then: tools/hop.sh --continue   (the range is still in '$HOP_STATE')" >&2
    exit 2
fi

rm -f "$HOP_STATE"

hop_n="$(git rev-list --count "$START"..HEAD)"
echo
echo "hop.sh: carried -- tree $(git rev-parse HEAD^{tree})"
echo "hop.sh: $hop_n commit(s) added since $START; every commit of '$RANGE' is on $CARRY_BRANCH"
echo "  next: the guard (PROCEDURE.md section 4)"
echo "    archive/work/upstream-rebase-261206/tools/preserve.py --before <prev> <prev-carry> --after <this> <this-carry>"
echo "  then: build + coherence (PROCEDURE.md section 5)"
exit 0
