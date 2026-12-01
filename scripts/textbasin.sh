#!/usr/bin/env bash
# textbasin.sh -- the spread-aware TEXT comparison, shared by the gates (`TODO` #412, `INVARIANTS.md` r400).
#
# WHY THIS EXISTS
#   The shapes this box validates are not bit-reproducible run to run: two identical fresh processes differ at the
#   last bit (prefill dump: Max KLD 4.9e-5, Mean 0.000000, same-top-p 100.000 %), and EIGHT identical `-n 512` plain
#   runs of the q8_0/reasoning arm landed in FOUR text basins (the first difference at ~word 435 of 512), while
#   `-n 200` read one text eight times out of eight.  So a **single-run** "arm A's text != arm B's text" is not
#   evidence at long generation lengths: it is a near-tie flip that either arm could have produced.
#
#   What the gate must decide is whether the arm under test's text is REACHABLE by the reference arm, i.e. whether
#   it is one of the reference arm's BASINS.  `scripts/gate-spec-purity.sh` was the first gate to implement that
#   (r400, its `--repeats`, its header carries the numbers); this file is the same rule as one function so the next
#   gate adopts it instead of copying the loop.
#
# WHAT IT DOES NOT DO (do not "simplify" a gate to this)
#   * It never turns a KLD/op-level arm basin-aware.  A KLD point reads 0.000000 under the spread and a real change
#     does not, so it is the *stronger* instrument -- an arm that already uses one keeps its arithmetic and its
#     pass criteria exactly (`TODO` #412 says so explicitly).
#   * It does not decide WHICH instrument a gate should use.  A gate whose claim is "these two arms are the same
#     kernel and must be byte-identical" can still want the raw equality: at `-n <= ~200` the anchor is stable
#     (measured), so a spread-aware form there would only hide a real difference.  Adopt this where the generation
#     length is in the spread's band (`>= 256` tokens is measured at risk; `-n 200` is measured stable).
#   * It never re-runs the arm under test to "find a match".  The CANDIDATE gets one run; the REFERENCE gets the
#     repeat budget.  That is what makes the verdict meaningful: the question is whether the reference's own
#     distribution covers the candidate, not whether two distributions overlap.
#
# USAGE (source it, do not execute it)
#   . "$(dirname "${BASH_SOURCE[0]}")/textbasin.sh"
#
#   # 1. the reference arm's first run gives REF_SHA; the arm under test gives CAND_SHA
#   # 2. define a re-run function for the REFERENCE arm that prints ONE sha on stdout and nothing else
#   plain_again() { run_arm ... ; }          # e.g. `extract_generated.py ... | sed -E 's/.*sha=//'`
#   # 3. ask
#   if text_basin_check "manifest A" "$p_sha" "$d_sha" "${REPEATS:-3}" plain_again; then ... ; fi
#
#   `text_basin_check` prints its own lines on stdout (prefixed `  `) and returns:
#     0  identical, or the candidate is one of the reference's basins
#     1  the reference never produced the candidate's text in the repeat budget
#     2  the reference's re-run function failed (an arm that cannot re-run is not a verdict)
#     3  the candidate produced no text at all (an empty run is never a pass)
#   On return, `TEXTBASIN_BASINS` holds the space-separated unique basins and `TEXTBASIN_REPEAT` the repeat index
#   the candidate matched on (empty when it matched the first run), so a caller can report them its own way.  Those
#   two are set in the CALLER's shell, so read them only when the call is not itself the left side of a pipeline
#   (`... | sed ...` runs it in a subshell; the printed lines already carry the same information).
#
# The repeat budget is the caller's (`--repeats N` in gate-spec-purity, default 3): a clean shape costs nothing
# extra, and a genuine difference is reported with the basins it was compared against, which is what makes a FAIL
# readable.

TEXTBASIN_BASINS=""
TEXTBASIN_REPEAT=""

text_basin_check() { # LABEL REF_SHA CAND_SHA REPEATS RERUN_FN
    local label="$1" ref="$2" cand="$3" repeats="$4" rerun="$5"
    local basins s r hit=""
    TEXTBASIN_BASINS=""
    TEXTBASIN_REPEAT=""
    if [ -z "${cand:-}" ]; then
        echo "  FAIL $label: the arm under test produced no text (an empty run is never a pass)"
        return 3
    fi
    if [ -z "${ref:-}" ]; then
        echo "  FAIL $label: the reference arm produced no text"
        return 2
    fi
    if [ "$ref" = "$cand" ]; then
        echo "  PASS $label: identical text (sha=$ref)"
        TEXTBASIN_BASINS="$ref"
        return 0
    fi
    basins="$ref"
    for r in $(seq 1 "$repeats"); do
        if ! s="$("$rerun")"; then
            echo "  FAIL $label: the reference arm could not be re-run (repeat $r of $repeats) -- no verdict"
            TEXTBASIN_BASINS="$(echo $basins | tr ' ' '\n' | sort -u | tr '\n' ' ' | sed 's/ *$//')"
            return 2
        fi
        [ -n "$s" ] || { echo "  FAIL $label: the reference arm produced no text on repeat $r"; return 2; }
        basins="$basins $s"
        if [ "$s" = "$cand" ]; then hit="$r"; break; fi
    done
    TEXTBASIN_BASINS="$(echo $basins | tr ' ' '\n' | sort -u | tr '\n' ' ' | sed 's/ *$//')"
    TEXTBASIN_REPEAT="$hit"
    if [ -n "$hit" ]; then
        echo "  PASS $label: the arm under test's text is a basin the REFERENCE also produces (matched on reference"
        echo "        repeat $hit of $repeats; basins [$TEXTBASIN_BASINS]) -- shape spread, not a difference"
        return 0
    fi
    echo "  FAIL $label: the arm under test reads $cand and the reference never produced it in $repeats repeat(s)"
    echo "        (reference basins [$TEXTBASIN_BASINS]) -- that is a difference, not the shape's spread"
    return 1
}
