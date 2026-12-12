#!/usr/bin/env bash
# gate-evidence.sh -- record gate results against the TREE they were measured on, and ask what a tree still owes.
#
# WHY THIS EXISTS
#   A gate's PASS is not a fact about a host, a day or a session: it is a fact about a TREE.  Until now nothing
#   recorded that binding, so every release re-ran the whole ladder on evidence the review had ALREADY produced --
#   r441's cycle spent more wall clock inside gates the assessment had passed minutes earlier than on the release
#   itself.  That is not review being wasted; it is the absence of a place to put the result.
#
#   This tool is that place: `record` writes one row per (tree, gate) with the box, the date, the verdict, the
#   command and the log hashes; `check` answers "what does THIS tree still owe?"; `list` is the WORKLOG citation.
#
# WHAT IT IS NOT
#   It does not run gates and it never decides that a gate passed -- the caller passes the verdict, having read
#   the gate's own output.  It is a ledger, not an oracle: a wrong verdict recorded here is a wrong record, which
#   is why `record` prints the row back and `--log` hashes what was read.
#
# USAGE
#   ./scripts/gate-evidence.sh record --tree <sha> --gate <name> --verdict PASS|REPORTED [options]
#   ./scripts/gate-evidence.sh check  --tree <sha> --gate <name>[,<name>...] [--gate ...]
#   ./scripts/gate-evidence.sh list   [--tree <sha>] [--gate <name>]
#   ./scripts/gate-evidence.sh show   --tree <sha>
#
#   record options:
#     --tree SHA        the tree the gate was measured on (`git rev-parse <tip>^{tree}`; full or short).
#     --gate NAME       the gate's script name without `.sh` (e.g. gate-hc-fusions, check-shlib-symbols).
#     --verdict V       PASS | REPORTED (a numeric/unmeasured arm) -- never FAIL.
#     --note TEXT       one line of context: the model, the split, the device count, the arm count.
#     --log FILE        a gate log to hash into the row (repeatable).
#     --box NAME        the host (default: `hostname -s`).
#     --dir DIR         the ledger root (default: ~/.cache/rdna-boosts/evidence).
#
# EXIT
#   check: 0 every named gate has PASS evidence on that tree; 1 something is owed (the names are printed).
set -uo pipefail

ROOT="${GATE_EVIDENCE_DIR:-$HOME/.cache/rdna-boosts/evidence}"
BOX="$(hostname -s 2>/dev/null || echo unknown)"
VERDICTS="PASS REPORTED"

usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit "${1:-0}"; }
die()   { echo "gate-evidence: ERROR: $*" >&2; exit 2; }

cmd="${1:-}"; [ $# -gt 0 ] && shift
tree=""; gate=""; verdict=""; note=""; logs=(); gates=()

case "$cmd" in
    record)
        while [ $# -gt 0 ]; do
            case "$1" in
                --tree)    tree="$2"; shift 2 ;;
                --gate)    gate="$2"; shift 2 ;;
                --verdict) verdict="$2"; shift 2 ;;
                --note)    note="$2"; shift 2 ;;
                --log)     logs+=("$2"); shift 2 ;;
                --box)     BOX="$2"; shift 2 ;;
                --dir)     ROOT="$2"; shift 2 ;;
                -h|--help) usage 0 ;;
                *) die "unknown argument: $1" ;;
            esac
        done
        [ -n "$tree" ]    || die "record needs --tree"
        [ -n "$gate" ]    || die "record needs --gate"
        [ -n "$verdict" ] || die "record needs --verdict"
        case " $VERDICTS " in *" $verdict "*) ;; *) die "--verdict must be one of: $VERDICTS" ;; esac
        mkdir -p "$ROOT/$tree" || die "cannot create $ROOT/$tree"
        row="$ROOT/$tree/$gate.json"
        {
            printf '{\n'
            printf '  "tree": "%s",\n'    "$tree"
            printf '  "gate": "%s",\n'    "$gate"
            printf '  "verdict": "%s",\n' "$verdict"
            printf '  "box": "%s",\n'     "$BOX"
            printf '  "date": "%s",\n'    "$(date -Is)"
            printf '  "note": "%s",\n'    "$(printf '%s' "$note" | sed 's/\\/\\\\/g; s/"/\\"/g')"
            printf '  "logs": ['
            first=1
            for f in "${logs[@]:-}"; do
                [ -n "$f" ] || continue
                [ -e "$f" ] || die "no such log: $f"
                h="$(sha256sum "$f" | cut -d' ' -f1)"
                [ "$first" = 1 ] && first=0 || printf ','
                printf '\n    {"path": "%s", "sha256": "%s"}' "$(printf '%s' "$f" | sed 's/"/\\"/g')" "$h"
            done
            [ "$first" = 1 ] && printf ']\n' || printf '\n  ]\n'
            printf '}\n'
        } > "$row" || die "cannot write $row"
        echo "recorded: tree $tree  $gate  $verdict  ($BOX, $(date -I))"
        ;;
    check)
        while [ $# -gt 0 ]; do
            case "$1" in
                --tree) tree="$2"; shift 2 ;;
                # `--gate a,b` is documented in the usage; split it here, because a comma list taken as ONE name
                # reads as "no evidence on this tree" for every gate in it -- i.e. it answers OWED for gates that
                # were recorded, which is the cost this tool exists to remove (found 2026-12-12 answering the
                # r497 runbook: `--gate gate-stage-keepup,gate-host-pool,...` said OWED for four recorded PASSes).
                --gate) IFS=',' read -r -a _gs <<< "$2"; gates+=("${_gs[@]}"); shift 2 ;;
                --dir)  ROOT="$2"; shift 2 ;;
                -h|--help) usage 0 ;;
                *) die "unknown argument: $1" ;;
            esac
        done
        [ -n "$tree" ] || die "check needs --tree"
        [ "${#gates[@]}" -gt 0 ] || die "check needs at least one --gate"
        # A TREE MAY BE NAMED BY A PREFIX.  The ledger stores a tree under whatever it was recorded with (these
        # rows carry the full 40-character id), and `check --tree 4cc3de75` used to answer OWED for six gates that
        # were recorded -- i.e. a caller following the release runbook would buy the whole ladder again, which is
        # the exact cost this tool exists to remove.  Resolve the prefix here: one match wins, several are refused
        # (an ambiguous prefix must not pick), and a tree the ledger has never seen stays OWED rather than dying.
        tree_resolved="$tree"
        if [ ! -d "$ROOT/$tree" ]; then
            matches=()
            for d in "$ROOT"/"$tree"*; do
                [ -d "$d" ] && matches+=( "$(basename "$d")" )
            done
            if [ "${#matches[@]}" -eq 1 ]; then
                tree_resolved="${matches[0]}"
                [ "$tree_resolved" != "$tree" ] && echo "note: $tree resolves to $tree_resolved"
            elif [ "${#matches[@]}" -gt 1 ]; then
                die "--tree $tree matches ${#matches[@]} recorded trees (${matches[*]}); pass a longer prefix"
            fi
        fi
        owed=0
        for g in "${gates[@]}"; do
            row="$ROOT/$tree_resolved/$g.json"
            if [ -f "$row" ] && grep -q '"verdict": "PASS"' "$row"; then
                echo "ok      $g   $tree   $(sed -n 's/.*"box": "\(.*\)",/\1/p' "$row" | head -1)"
            else
                if [ -f "$row" ]; then
                    echo "OWED    $g   $tree   (recorded $(sed -n 's/.*"verdict": "\(.*\)",/\1/p' "$row" | head -1), not PASS)"
                else
                    echo "OWED    $g   $tree   (no evidence on this tree)"
                fi
                owed=$((owed + 1))
            fi
        done
        [ "$owed" -eq 0 ] || { echo; echo "==> $owed gate(s) still owed on tree $tree -- run them, then record"; exit 1; }
        echo; echo "==> every named gate has PASS evidence on tree $tree"
        ;;
    list)
        while [ $# -gt 0 ]; do
            case "$1" in
                --tree) tree="$2"; shift 2 ;;
                --gate) gate="$2"; shift 2 ;;
                --dir)  ROOT="$2"; shift 2 ;;
                -h|--help) usage 0 ;;
                *) die "unknown argument: $1" ;;
            esac
        done
        [ -d "$ROOT" ] || { echo "(no evidence recorded under $ROOT)"; exit 0; }
        printf '%-12s %-30s %-9s %-10s %s\n' tree gate verdict box date
        for d in "$ROOT"/*/; do
            t="$(basename "$d")"
            [ -n "$tree" ] && [ "$t" != "$tree" ] && continue
            for f in "$d"*.json; do
                [ -f "$f" ] || continue
                g="$(basename "$f" .json)"
                [ -n "$gate" ] && [ "$g" != "$gate" ] && continue
                printf '%-12s %-30s %-9s %-10s %s\n' "${t:0:12}" "$g" \
                    "$(sed -n 's/.*"verdict": "\(.*\)",/\1/p' "$f" | head -1)" \
                    "$(sed -n 's/.*"box": "\(.*\)",/\1/p' "$f" | head -1)" \
                    "$(sed -n 's/.*"date": "\(.*\)",/\1/p' "$f" | head -1)"
            done
        done
        ;;
    show)
        while [ $# -gt 0 ]; do
            case "$1" in
                --tree) tree="$2"; shift 2 ;;
                --dir)  ROOT="$2"; shift 2 ;;
                -h|--help) usage 0 ;;
                *) die "unknown argument: $1" ;;
            esac
        done
        [ -n "$tree" ] || die "show needs --tree"
        if [ ! -d "$ROOT/$tree" ]; then
            matches=()
            for d in "$ROOT"/"$tree"*; do
                [ -d "$d" ] && matches+=( "$(basename "$d")" )
            done
            [ "${#matches[@]}" -eq 1 ] && tree="${matches[0]}"
        fi
        [ -d "$ROOT/$tree" ] || die "no evidence for tree $tree under $ROOT"
        echo "evidence for tree $tree ($ROOT/$tree):"
        for f in "$ROOT/$tree"/*.json; do
            [ -f "$f" ] || continue
            printf '  %-30s %s\n' "$(basename "$f" .json)" \
                "$(sed -n 's/.*"verdict": "\(.*\)",/\1/p' "$f" | head -1)  $(sed -n 's/.*"note": "\(.*\)",/\1/p' "$f" | head -1)"
        done
        ;;
    ""|-h|--help) usage 0 ;;
    *) die "unknown subcommand: $cmd (record|check|list|show)" ;;
esac
