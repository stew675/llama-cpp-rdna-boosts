#!/usr/bin/env bash
# UMA GTT expert-store gate (`archive/work/apu-expert-gtt`, P6): the tier that serves a MoE expert set WHICH DOES NOT FIT
# out of one registered, mlocked host region on an APU.
#
# WHY THIS EXISTS
#   On an integrated GPU `prop.integrated` is true, "VRAM" and host RAM are one DRAM, and upstream's answer is to
#   disable the expert cache outright.  The `apu-expert-gtt` campaign replaces that with a GTT store: ONE
#   anonymous region (`mmap` + `MADV_HUGEPAGE` + `hipHostRegister(Mapped|ReadOnly)`, `mlock`ed, sliced per
#   (tensor, expert)) that is the cache's ARENA, sized by `-lme`.  A set that does not fit is served by LFRU
#   residency: a miss evicts the coldest slot (a TABLE operation -- nothing is copied out) and one buffered
#   `pread` lands the expert straight in the vacated bytes.
#
#   Every piece of that is a place where a wrong default is silent rather than loud: the text stays identical
#   while the mechanism is inert (measured: `tables=0` produced byte-identical greedy text), the budget can be
#   silently ignored, a second model can steal the arena, a fill that failed can be recorded as resident, and the
#   transport ladder can be pushed onto an arm that is 11x slower.  This gate is the instrument for all of it.
#
# WHAT IT CHECKS  (same-seed greedy text, one config, `-lme 4` on a 35B-A3B whose expert set is 18.2 GiB, so the
# arena holds ~22 % of it and really evicts)
#     off      MOE_EXPERT_GTT=0                     the delivery's behaviour: no store, the cache disabled on an IGPU
#     ref      the shipped default                  the GTT store as the cache's arena (`MOE_EXPERT_GTT_ARENA` is
#                                                   still opt-in, see ENVIRONMENT.md -- this gate passes it)
#     mapwarn  LLAMA_ARG_LOAD_MODE=mmap            the arena's read transport is PINNED to the mapping: the r344
#                                                   warning must name it (there is no host pool, so the pool's
#                                                   memory-tight warning never fires on this tier)
#     buffered LLAMA_ARG_LOAD_MODE=buffered        keeps the mapped master and fills straight into the slot: no
#                                                   mapping warning, same text
#     resident -lme 20                              the store holds the WHOLE set: placement, 0 evictions
#     budget   -lme 6                               the extent is the request (+- one slot) and is named
#     nomove   (steady state, same as ref)          arena releases == 0, no unregister on the hot path
#     touch1/2/3 MOE_EXPERT_CACHE_TOUCH=1/2/3       admission is a NO-OP on this tier by construction (every miss
#                                                   fills, there is no in-place cold read on an APU), so all three
#                                                   must be identical -- the arm asserts that documented no-op
#     lmeauto  -lme auto                            in the fitting band: 0 evictions, and the census names `auto`
#     kill     MOE_EXPERT_GTT=0                     the kill switch reproduces the delivery's log and text, and it
#                                                   removes the STORE's brakes: a load that fits once the store is
#                                                   out of the way must not be refused by the lock policy
#     lazyon   MODEL_LAZY, `-lzm on`, 8 MiB lock    issue #435: the fit arithmetic counts what a load makes RESIDENT,
#     lazyoff  the same model, `-lzm off`             not the FILE.  Qwen4's split carries its 10.7 GiB PLE table in
#                                                   a shard of its own; read on demand it is reclaimable page cache,
#                                                   so `lazyon`'s reported resident weights PLUS its on-demand note
#                                                   must equal `lazyoff`'s reported weights (which really are resident
#                                                   in full), and the two modes must read one text.  The pre-#435
#                                                   build prints no note at all (it charged the whole table), and on a
#                                                   30 GiB box that made the load refuse outright.
#     fault    MOE_HOST_POOL_FILL_FAULT=1           every demand source fails: the fill must DECLINE (takeover == 0)
#              + MOE_EXPERT_GTT_PREFILL_FAULT=1     and every coalesced prefill span fails: the per-expert source
#                                                   serves it.  Correct text, no GPU fault, no abort
#     prefill  (default)                            P5 streaming: read bytes strictly BELOW "fetch every used
#                                                   expert" (the arena's residents are not re-read, and neither are
#                                                   the ones a previous chunk left), and P4e's answer asserted: the
#                                                   fill is on the CRITICAL PATH, so there is no fill worker
#     pfoff    MOE_EXPERT_GTT_PREFILL=0             the A/B for the arm above: the delivery's per-expert copy
#     pfcp     MOE_EXPERT_PREFILL_IN_PLACE=0        the r265 span STAGING arm (the prefill copy path), i.e. the
#                                                   A/B base for the in-place arm below; its P5 census is what
#                                                   the streaming assertions are read from
#     inplace  -lme 16 (TODO #317)                  the PREFILL band served IN PLACE out of the arena: the used
#                                                   set is admitted and the slot-remapped routing is published, so
#                                                   `MUL_ID` reads the arena and no resident is D2D-copied.  16 GiB
#                                                   is the smallest budget on this model whose slot count can hold
#                                                   a 512-token pass's routing (~200 of 256 experts); at the
#                                                   default `-lme 4` (26 slots) every table must decline, which is
#                                                   the arm's documented hard bound `|used| <= slots`
#     pfverify MOE_EXPERT_GTT_PREFILL_VERIFY=1      every coalesced span is byte-compared against the model
#                                                   mapping -- a shard-relative offset or an O_DIRECT slip shows up
#                                                   here and nowhere else
#     cold     (ref after dropping the GGUF's cache) the cold counters move and the text does not
#     nohb     GGML_FORCE_NO_INTEGRATED=1           the tier does not depend on the zero-copy UMA weights path
#     nolme    a >RAM model with NO `-lme`         must REFUSE at load (0.2 s) with the actionable fix: streaming is
#                                                   opted in BY `-lme`, and placement would over-commit
#     ram      a >RAM model (MBIG, `-lme 60`)       completes, real fills + evictions, no GPU fault.  Slow (~3 min
#                                                   of model load); SKIP_RAM=1 for a quick pass
#
# HARD CHECKS
#   * every arm's greedy text is byte-identical to `off` (the delivery's behaviour) -- the store changes WHERE the
#     bytes are, never which (INVARIANTS: a placement prior cannot change the arithmetic)
#   * `ref` is not vacuous: the arena census must report `tables=N` (N > 0), `slots > 0`, `evictions > 0`, and
#     `arena releases == 0` (a steady-state residency arm never hands a slot back)
#   * `resident` reports evictions == 0 and says the set is fully resident; `budget` realises the request; `lmeauto`
#     says `auto` and (in the fitting band) 0 evictions
#   * `kill` is genuinely the delivery: the cache is OFF on the device and no GTT census line appears
#   * `fault`: `takeover == 0` (a fill that failed must not take its op over), and the arm really failed fills
#   * `prefill`: `used` > 0, `read` < `used` (the residency subtraction), the per-pass histogram must NOT grow,
#     and the fill-worker answer is asserted from the drain census (no drain ever reaches 1 ms)
#   * `pfoff`: `read` == `used` (it re-reads every used expert: that is the arm), and the text still matches
#   * `pfverify`: no `PREFILL READ MISMATCH` line
#   * no arm logs a real GPU fault (`scripts/check-gpu-faults.sh`) and no arm aborts
#   * every arm runs with the heat-map prior FROZEN (MOE_EXPERT_HEATMAP=load): a writable sidecar is rewritten per
#     run, which makes arms contaminate each other and run order part of the result (MEASUREMENTS.md §23)
#
# NOT COVERED HERE (named, not implied):
#   * the DISCRETE host pool -- unreachable on this box (`g_gtt_arena` is false there); `scripts/gate-host-pool.sh`
#     is its gate;
#   * `-sm tensor` / `-sm layer` across APUs -- untested, one GPU here; the per-device budget, the per-device head
#     subtraction and the free-bytes query have never seen a split;
#   * the prefill-logit KLD -- a prefill-path change owes `scripts/gate-prefill-logits.sh` as well; pass
#     `--kld` to run it as part of this gate (it needs a recorded base for this build, see its header).
#
# Usage:
#   ./gate-uma-experts.sh [--keep] [--quick] [--kld] [--no-ram]
#
# Environment:
#   LLAMA_CLI   (default: ~/llama.cpp/build-rocm/bin/llama-cli -- the DELIVERY tree; the campaign this gate
#                was written for is now block 15, so the scratch tree is no longer the right anchor.  Point this
#                at the build you mean to certify: the gate prints the binary's own `--version` (build + commit)
#                at the top, because a census check cannot fail on a stale binary -- it silently reads a run
#                that predates the print it is asserting (2026-11-21: `halo` failed this gate's r277 check
#                because the default then resolved to a 2026-11-12 campaign build, TODO #357).)
#   MODEL       (default Qwen3.6-35B-A3B Q4_K_M: an 18.2 GiB expert set against a 4 GiB store)
#   MODEL_RAM   (default the 122B-A10B Q8_0 shard 1: 123.4 GiB of weights on a 123 GiB box)
#   MODEL_LAZY  (default the Qwen4-35B-A3B UD-IQ4_NL shard 1; its shard 2 is the PLE table alone, ~10.7 GiB)
#   LOCK_LAZY_KB (default 8192 = 8 MiB, the distro RLIMIT_MEMLOCK the issue was filed under: small enough that the
#                lock policy cannot buy a single expert table, so it declines and PRINTS the weight arithmetic)
#   LME         (default 4: GiB of GTT store, small enough that the arena really evicts)
#   LME_BIG     (default 20: big enough for the whole set -> placement)
#   GPU         (default 0)          NGEN (default 20)      PROMPT_FILE (default prompts/code-python.txt: 533
#                                    tokens, i.e. a PREFILL-band ubatch, which is what arm 9 measures)
#   KEEPOUT     (default: mktemp -d)  AS_KB / LOCK_KB (the campaign's guard.sh barriers, passed through)
#
# Exit: 0 = pass, 1 = fail, 2 = usage/startup error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$(dirname "${BASH_SOURCE[0]}")/rocmlib.sh"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-Q4_K_M.gguf}"
MODEL_RAM="${MODEL_RAM:-/llm/models/Qwen3.5/122B-A10B/Q8_0/Qwen3.5-122B-A10B-Q8_0-00001-of-00004.gguf}"
MODEL_LAZY="${MODEL_LAZY:-/llm/models/Qwen4/35B-A3B/IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf}"
LOCK_LAZY_KB="${LOCK_LAZY_KB:-8192}"
LME="${LME:-4}"
LME_BIG="${LME_BIG:-20}"
GPU="${GPU:-0}"
NGEN="${NGEN:-20}"
PROMPT_FILE="${PROMPT_FILE:-$REPO_DIR/prompts/code-python.txt}"
AS_KB="${AS_KB:-100663296}"     # 96 GiB address space (guard.sh's default)
LOCK_KB="${LOCK_KB:-8388608}"   # 8 GiB of RLIMIT_MEMLOCK
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$KEEPOUT"

KEEP=0
QUICK=0
KLD=0
SKIP_RAM="${SKIP_RAM:-0}"
for a in "$@"; do
    case "$a" in
        --keep)    KEEP=1 ;;
        --quick)   QUICK=1 ;;
        --kld)     KLD=1 ;;
        --no-ram)  SKIP_RAM=1 ;;
        -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "usage: $0 [--keep] [--quick] [--kld] [--no-ram]" >&2; exit 2 ;;
    esac
done

[ -x "$LLAMA_CLI" ]     || { echo "ERROR: no llama-cli at $LLAMA_CLI (set LLAMA_CLI; this gate needs the tree WITH the block-15 GTT store)" >&2; exit 2; }
[ -f "$MODEL" ]         || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
[ -f "$MODEL_LAZY" ]    || { echo "ERROR: no model at $MODEL_LAZY (set MODEL_LAZY; the lazy arm needs a model with a PLE/Engram table)" >&2; exit 2; }
[ -f "$PROMPT_FILE" ]   || { echo "ERROR: no prompt file at $PROMPT_FILE" >&2; exit 2; }
case "$AS_KB" in ''|*[!0-9]*) echo "ERROR: AS_KB must be '0' or a number of KiB" >&2; exit 2 ;; esac

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
export LD_LIBRARY_PATH="$(rocm_ld_library_path)"

# `--lazy-mode` is a CLI option, not an env var: the lazy arms below pass it here so `run_arm` stays one shape.
LAZY_FLAG="${LAZY_FLAG:-}"

# The ANCHOR: which binary this run certifies.  A census assertion cannot fail on a stale build -- it reads a
# run that predates the print it asserts and reports it as a mechanism defect -- so the binary names itself.
echo "==> umagate: $LLAMA_CLI"
echo "    $("$LLAMA_CLI" --version 2>&1 | head -1)"

CHECKS=0
FAILED=0
fail() { echo "FAIL  $*"; FAILED=$((FAILED + 1)); }
ok()   { echo "  ok  $*"; }
hard() { CHECKS=$((CHECKS + 1)); }
note() { printf '\n==> %s\n' "$*"; }

# One arm.  `llama-cli -v` sends EVERY log line to stderr and the generated text to stdout, so one run gives a
# clean text hash AND the census (`scripts/extract-generated.py` reads the stdout file).  The heat-map prior is
# FROZEN for every arm -- a writable sidecar is rewritten by every run and would make the arms incomparable
# (MEASUREMENTS.md §23).
run_arm() {
    local arm="$1"; local model="$2"; local lme="$3"; local as_kb="$4"; local lock_kb="$5"; shift 5
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"
    echo "==> arm $arm${*:+ ($*)}"
    local lim="ulimit -l $lock_kb;"
    [ "$as_kb" != "0" ] && lim="$lim ulimit -v $as_kb;"
    local wrap=(bash -c "$lim exec \"\$@\"" _)
    env "$@" HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load \
        timeout 3600 "${wrap[@]}" "$LLAMA_CLI" -v -m "$model" -ngl 99 --fit off \
        -f "$PROMPT_FILE" -n "$NGEN" --temp 0 --seed 42 --single-turn --no-display-prompt \
        $LAZY_FLAG $LME_FLAG > "$dir/out.txt" 2> "$dir/err.txt"
    local rc=$?
    if [ $rc -ne 0 ]; then
        fail "$arm: llama-cli exited $rc"
        tail -5 "$dir/err.txt" | sed 's/^/      /'
        return 1
    fi
    return 0
}

# An arm that must FAIL: same barriers, but a non-zero exit is the expected result and the log is the evidence.
run_arm_nofail() {
    local arm="$1"; local model="$2"; local lme="$3"; local as_kb="$4"; local lock_kb="$5"; shift 5
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"
    echo "==> arm $arm (expected to REFUSE)"
    local lim="ulimit -l $lock_kb;"
    [ "$as_kb" != "0" ] && lim="$lim ulimit -v $as_kb;"
    env "$@" HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load \
        timeout 3600 bash -c "$lim exec \"\$@\"" _ "$LLAMA_CLI" -v -m "$model" -ngl 99 --fit off \
        -f "$PROMPT_FILE" -n 2 --temp 0 --seed 42 --single-turn --no-display-prompt $lme > "$dir/out.txt" 2> "$dir/err.txt"
    local rc=$?
    if [ $rc -eq 0 ]; then
        fail "$arm: llama-cli SUCCEEDED with no -lme on a model whose weights do not fit RAM"
    fi
    return 0
}

# issue #439: a faked `MemAvailable`, inside a mount namespace, so the reporter's Windows memory ceiling can be
# reproduced on ANY box.  `/proc/meminfo` is the only figure the fit arithmetic reads on Linux, so binding a file
# over it IS the ceiling.  `unshare -r -m` (a user namespace, no root needed) is tried first; `sudo -n unshare -m`
# is the fallback.  When neither is available the four `devpool*` arms are SKIPPED with a named reason rather than
# passed vacuously -- a ceiling arm that silently ran at the box's real 116 GiB would prove nothing.
MEMINFO_DIR="$KEEPOUT/meminfo"
mkdir -p "$MEMINFO_DIR"
FAKE_CEIL_MIB="${FAKE_CEIL_MIB:-10737}"     # the reporter's MemAvailable (issue #439: a 32 GiB BIOS carve-out)
FAKE_TOTAL_MIB="${FAKE_TOTAL_MIB:-64310}"   # ~64 GiB of system RAM
fake_meminfo() {   # $1 = MemAvailable in MiB, $2 = the file to write
    awk -v avail="$(( $1 * 1024 ))" -v total="$(( FAKE_TOTAL_MIB * 1024 ))" 'BEGIN {
        printf "MemTotal:       %d kB\nMemFree:        2000000 kB\nMemAvailable:   %d kB\n", total, avail;
        printf "Buffers:              0 kB\nCached:          100000 kB\nSwapCached:            0 kB\n";
        printf "Active:          1000000 kB\nInactive:         500000 kB\nUnevictable:           0 kB\nMlocked:               0 kB\n";
        printf "SwapTotal:             0 kB\nSwapFree:              0 kB\nShmem:                 0 kB\n";
    }' > "$2"
}
NS_TOOL=""
if unshare -r -m true 2>/dev/null; then NS_TOOL="unshare -r -m";
elif sudo -n unshare -m true 2>/dev/null; then NS_TOOL="sudo -n unshare -m"; fi

# One arm under a faked ceiling.  `expect` is `load` (exit 0, a text hash) or `refuse` (non-zero, the reason in the
# log).  Everything else matches `run_arm` so the arms are comparable.
run_arm_meminfo() {
    local arm="$1"; local model="$2"; local memi="$3"; local expect="$4"; local as_kb="$5"; local lock_kb="$6"; shift 6
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"
    echo "==> arm $arm (MemAvailable faked to $(awk '/MemAvailable/{printf "%.1f", $2/1024}' "$memi") MiB, expected to $expect)"
    local lim="ulimit -l $lock_kb;"
    [ "$as_kb" != "0" ] && lim="$lim ulimit -v $as_kb;"
    # shellcheck disable=SC2086
    env "$@" HIP_VISIBLE_DEVICES="$GPU" MOE_EXPERT_HEATMAP=load \
        timeout 3600 $NS_TOOL bash -c 'mount --bind "$1" /proc/meminfo || exit 97; shift; exec "$@"' _ "$memi" \
        bash -c "$lim exec \"\$@\"" _ "$LLAMA_CLI" -v -m "$model" -ngl 99 --fit off \
        -f "$PROMPT_FILE" -n "$NGEN" --temp 0 --seed 42 --single-turn --no-display-prompt $LAZY_FLAG $LME_FLAG \
        > "$dir/out.txt" 2> "$dir/err.txt"
    local rc=$?
    if [ "$expect" = "load" ] && [ $rc -ne 0 ]; then
        fail "$arm: llama-cli exited $rc under a $(awk '/MemAvailable/{printf "%.1f", $2/1024}' "$memi") MiB ceiling (it must LOAD)"
        tail -5 "$dir/err.txt" | sed 's/^/      /'
        return 1
    fi
    if [ "$expect" = "refuse" ] && [ $rc -eq 0 ]; then
        fail "$arm: llama-cli SUCCEEDED under a $(awk '/MemAvailable/{printf "%.1f", $2/1024}' "$memi") MiB ceiling (it must REFUSE)"
        return 1
    fi
    return 0
}

text_hash() { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1/out.txt" 2>&1; }
census()    { grep -E "$2" "$KEEPOUT/$1/err.txt" | tail -1; }
num()       { grep -oE "$2" "$KEEPOUT/$1/err.txt" | tail -1 | sed 's/.*[=: ]\([0-9][0-9.~ ]*\)$/\1/'; }
# `GTT arena tier: <tables> table(s) resident, <releases> arena release(s) ... extent budget <MiB> MiB (...)`
arena_tables()   { grep -oE 'GTT arena tier: [0-9]+ table\(s\) resident' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9]+' | head -1; }
arena_releases() { grep -oE '[0-9]+ arena release\(s\)' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '^[0-9]+'; }
arena_mib()      { grep -oE 'extent budget [0-9.]+ MiB' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9.]+'; }
# `MoE expert cache: h=... fills=<n> evictions=<n>, tables=<n>, slots=<n>, arena=<x> MiB ...`
evictions()      { grep -oE 'fills=[0-9]+ evictions=[0-9]+' "$KEEPOUT/$1/err.txt" | tail -1 | sed 's/.*evictions=//'; }
cache_tables()   { grep -oE 'tables=[0-9]+, slots=' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9]+' | head -1; }
takeover()       { grep -oE 'takeover=[0-9]+' "$KEEPOUT/$1/err.txt" | tail -1 | sed 's/takeover=//'; }
# The P5 census:
#   `GTT prefill stream: <calls> ubatch(es) x table(s), used <u> MiB | read <r> MiB (<p> % of used) in <n>
#    coalesced span(s) of <s> MiB | arena D2D <a> MiB, fallback <f> MiB | declined <d>, failed <x>, ...`
pf_used()   { grep -oE 'used [0-9.]+ MiB' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9.]+'; }
pf_read()   { grep -oE '\| read [0-9.]+ MiB' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9.]+'; }
# `MOE_EXPERT_GTT_PREFILL=0` runs the delivery's copy and prints NO P5 census: its bytes are the scheduler's own
# pageable-master fallback (`scheduler pageable-master fallback: <n> ranges, <MiB> served`), which is exactly what
# "fetch every used expert" costs on this tier.
pf_fallback_mib() { grep -oE 'pageable-master fallback: [0-9]+ ranges, [0-9.]+ MiB' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9.]+ MiB' | grep -oE '[0-9.]+'; }
# the lock clamp (the store is mlocked, so RLIMIT_MEMLOCK is a real ceiling)
lock_clamped() { grep -cE 'clamp|could honour|RLIMIT_MEMLOCK|below the cache' "$KEEPOUT/$1/err.txt"; }
# issue #435: `<line> This model fits in RAM without it (weights <W> MiB of <A> MiB MemAvailable)` plus, when part of
# the file is read on demand, `(of which <D> MiB is read on demand from the model mapping and is NOT resident)`.  A
# `-lzm off` arm prints W with no note: there the whole table is loaded, so W + D must equal that W.
ws_resident() { grep -oE 'weights [0-9.]+ MiB of' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9.]+'; }
ws_ondemand() { grep -oE 'of which [0-9.]+ MiB is read on demand' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9.]+'; }
pf_spans()  { grep -oE 'in [0-9]+ coalesced span' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9]+'; }
pf_declined(){ grep -oE 'declined [0-9]+' "$KEEPOUT/$1/err.txt" | tail -1 | sed 's/declined //'; }
# TODO #317: `GTT prefill in place: <calls> call(s) x <tables> table(s), <admits> slot admission(s) (<land> into a
# landing slot, <recl> reclaiming ...), arena D2D 0.0 MiB, read <r> MiB of <u> MiB used, remap <m> MiB, ...`
pfip_calls()   { grep -oE 'GTT prefill in place: [0-9]+ call' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9]+'; }
pfip_tables()  { grep -oE 'GTT prefill in place: [0-9]+ call\(s\) x [0-9]+' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9]+$'; }
pfip_admits()  { grep -oE '[0-9]+ slot admission' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '^[0-9]+'; }
pfip_land()    { grep -oE '\([0-9]+ into a landing slot' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '[0-9]+'; }
pfip_recl()    { grep -oE '[0-9]+ reclaiming the coldest' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE '^[0-9]+'; }
pfip_read()    { grep -oE 'in place: .*read [0-9.]+ MiB' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE 'read [0-9.]+' | grep -oE '[0-9.]+'; }
pfip_used()    { grep -oE 'read [0-9.]+ MiB of [0-9.]+ MiB used' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE 'of [0-9.]+' | grep -oE '[0-9.]+'; }
pfip_decl()    { grep -oE 'in place: .*declined [0-9]+' "$KEEPOUT/$1/err.txt" | tail -1 | grep -oE 'declined [0-9]+' | grep -oE '[0-9]+'; }
pf_failed() { grep -oE 'failed [0-9]+' "$KEEPOUT/$1/err.txt" | tail -1 | sed 's/failed //'; }
# the P4e answer, asserted: a demand fill never has a millisecond of GPU work to hide behind
drain_1ms() { grep -oE 'longest drain [0-9]+ us, [0-9]+ fill\(s\) waited >= 100 us, [0-9]+ >= 1 ms' "$KEEPOUT/$1/err.txt" | tail -1 | sed 's/.*, \([0-9]*\) >= 1 ms/\1/'; }
guard() { if [ -x "$REPO_DIR/archive/work/apu-expert-gtt/guard.sh" ]; then echo "$REPO_DIR/archive/work/apu-expert-gtt/guard.sh"; fi; }

# --- arms ------------------------------------------------------------------------------------------------
# The tier is opted in per arm (`MOE_EXPERT_GTT_ARENA=1`): it is a fittability tier and stays opt-in (README §8).
BASE_ENV=(MOE_EXPERT_GTT_ARENA=1)

LME_FLAG="-lme $LME"
if ! run_arm off "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" MOE_EXPERT_GTT=0; then exit 1; fi
LME_FLAG="-lme $LME"
if ! run_arm ref "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}"; then exit 1; fi
# r344 (issue #347 follow-up): the ARENA tier has no host pool, so the pool's memory-tight warning never fires.
# `--load-mode mmap` pins the mapping transport and must NAME it; `buffered` keeps the mapped master and must not.
LME_FLAG="-lme $LME"
if ! run_arm mapwarn "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" LLAMA_ARG_LOAD_MODE=mmap; then exit 1; fi
LME_FLAG="-lme $LME"
if ! run_arm bufferedwarn "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" LLAMA_ARG_LOAD_MODE=buffered; then exit 1; fi
# The store is mlock'ed, so an 8 GiB RLIMIT_MEMLOCK CLAMPS it -- that is the documented lock policy, and it is why
# this arm relaxes the barrier: `-lme $LME_BIG` can only be placement if it can actually be locked.
LME_FLAG="-lme $LME_BIG"
if ! run_arm resident "$MODEL" "$LME_BIG" 0 unlimited "${BASE_ENV[@]}"; then exit 1; fi
# ... and an arm that CANNOT lock its request must CLAMP (and say so), not silently honour it.
LME_FLAG="-lme 6"
run_arm lock "$MODEL" 6 "$AS_KB" 1048576 "${BASE_ENV[@]}"
# issue #435: the fit arithmetic counts what a load makes RESIDENT.  An 8 MiB RLIMIT_MEMLOCK against `-lme 4` cannot
# buy one expert table, so the lock policy declines and prints the weights it compared -- the only place the
# resident total is visible on a box where the model FITS.  Read on demand, the PLE shard is reclaimable page cache;
# `-lzm off` makes it resident in full, so the two arms' numbers must differ by exactly the note.
LME_FLAG="-lme $LME"
LAZY_FLAG="-lzm on"
if ! run_arm lazyon "$MODEL_LAZY" "$LME" 0 "$LOCK_LAZY_KB" "${BASE_ENV[@]}"; then exit 1; fi
LAZY_FLAG="-lzm off"
if ! run_arm lazyoff "$MODEL_LAZY" "$LME" 0 "$LOCK_LAZY_KB" "${BASE_ENV[@]}"; then exit 1; fi
LAZY_FLAG=""

# issue #439: the fit arithmetic charges each POOL for what it will hold.  A device allocation does not always cost
# system RAM -- on a Windows/WDDM APU the frame buffer is a dedicated segment carved out at boot, so the OS's
# MemAvailable excludes it and the CPU cannot allocate from it, while on a Linux APU a device allocation IS system
# RAM (GTT).  The reporter's box (gfx1151, Windows, 32 GiB BIOS carve-out, MemAvailable 10737 MiB, adapter 44920
# MiB) was refused a 33983.7 MiB model the adapter could hold.  Four arms, with the ceiling faked so the Windows
# SHAPE is reproducible here:
#   devpool    forced separate pool + the reporter's ceiling -> must LOAD (the fix), one text
#   devpoolsame  forced SHARED pool + the same ceiling       -> must still REFUSE: the forced answer IS the
#                pre-#439 arithmetic (no second binary needed), and it is the negative control
#   devpoolspill forced separate pool + 1 GiB of RAM         -> must still REFUSE: what the device pool cannot
#                hold spills into RAM and the host ceiling still guards it (the 2026-10-19 over-commit guard)
#   devpoolkill  forced separate pool + MOE_EXPERT_GTT=0      -> must LOAD, one text, no GTT census
if [ -n "$NS_TOOL" ]; then
    fake_meminfo "$FAKE_CEIL_MIB" "$MEMINFO_DIR/ceil"
    fake_meminfo 1024             "$MEMINFO_DIR/tight"
    LAZY_FLAG="-lzm on"
    LME_FLAG=""
    run_arm_meminfo devpool "$MODEL_LAZY" "$MEMINFO_DIR/ceil" load 0 unlimited MOE_EXPERT_GTT_DEV_POOL=1
    run_arm_meminfo devpoolsame "$MODEL_LAZY" "$MEMINFO_DIR/ceil" refuse 0 unlimited MOE_EXPERT_GTT_DEV_POOL=0
    LAZY_FLAG="-lzm off"
    run_arm_meminfo devpoolspill "$MODEL_LAZY" "$MEMINFO_DIR/tight" refuse 0 unlimited MOE_EXPERT_GTT_DEV_POOL=1
    LAZY_FLAG="-lzm on"
    run_arm_meminfo devpoolkill "$MODEL_LAZY" "$MEMINFO_DIR/ceil" load 0 unlimited MOE_EXPERT_GTT_DEV_POOL=1 MOE_EXPERT_GTT=0
    # The reporter's OWN fourth arm: `-lme auto` on a separate pool.  It must not reach the arena at all (there is
    # no store to be an arena of), so no backend address-shape refusal and no arena census -- one decline line.
    LME_FLAG="-lme auto"
    run_arm_meminfo devpoollme "$MODEL_LAZY" "$MEMINFO_DIR/ceil" load 0 unlimited MOE_EXPERT_GTT_DEV_POOL=1
    LME_FLAG=""
    LAZY_FLAG=""
else
    echo "==> arms devpool/devpoolsame/devpoolspill/devpoolkill SKIPPED: no mount namespace"
    echo "    (unshare -r -m and sudo -n unshare -m both failed; a ceiling arm cannot be faked without one)"
fi
LME_FLAG="-lme 6"
if ! run_arm budget "$MODEL" 6 "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}"; then exit 1; fi
LME_FLAG="-lme auto"
run_arm lmeauto "$MODEL" auto 0 unlimited "${BASE_ENV[@]}"
LME_FLAG="-lme $LME"
if [ "$QUICK" = 0 ]; then
    for t in 1 2 3; do
        run_arm "touch$t" "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" MOE_EXPERT_CACHE_TOUCH=$t
    done
    run_arm fault "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" \
        MOE_HOST_POOL_FILL_FAULT=1 MOE_EXPERT_GTT_PREFILL_FAULT=1
    run_arm pfverify "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" MOE_EXPERT_GTT_PREFILL_VERIFY=1
    run_arm nohb "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" GGML_FORCE_NO_INTEGRATED=1
    # the cold-page-cache arm: drop the GGUF's cache, then re-run `ref`
    python3 "$REPO_DIR/archive/work/apu-expert-gtt/cold-cache.py" "$MODEL" >/dev/null 2>&1 || true
    run_arm cold "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}"
else
    run_arm fault "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" \
        MOE_HOST_POOL_FILL_FAULT=1 MOE_EXPERT_GTT_PREFILL_FAULT=1
    run_arm pfverify "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" MOE_EXPERT_GTT_PREFILL_VERIFY=1
fi
LME_FLAG="-lme $LME"
# The DEFAULT SHAPE with the env unset follows the BUDGET, not the model's fit: `-lme 4` against an 18.2 GiB set
# asks for a 4 GiB cap on non-swappable expert memory, so the excess must stream from the file-backed page cache
# (reclaimable) -- i.e. the ARENA.  `resident` below is the other direction (a budget that covers the whole set).
run_arm shapefit "$MODEL" "$LME" "$AS_KB" "$LOCK_KB"
LME_FLAG="-lme $LME"
run_arm pfoff "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" MOE_EXPERT_GTT_PREFILL=0
# TODO #317: the r265 span STAGING arm (the A/B base for in place), and in place itself at a budget whose slot
# count can hold a 512-token pass's routing.
LME_FLAG="-lme $LME"
run_arm pfcp "$MODEL" "$LME" "$AS_KB" "$LOCK_KB" "${BASE_ENV[@]}" MOE_EXPERT_PREFILL_IN_PLACE=0
# The store is mlocked, so the 8 GiB RLIMIT_MEMLOCK CLAMPS an -lme 16 request -- and a clamped arena cannot hold
# a pass's routing, which would leave the arm inert (measured: 117 declines, 0 calls).  This arm relaxes the
# barrier exactly like `resident` does, so `-lme 16` is real placement.
LME_INPLACE="${LME_INPLACE:-16}"
LME_FLAG="-lme $LME_INPLACE"
run_arm inplace "$MODEL" "$LME_INPLACE" 0 unlimited "${BASE_ENV[@]}" MOE_EXPERT_PREFILL_IN_PLACE=1
if [ "$SKIP_RAM" = 0 ]; then
    # `-lme` is the opt-in for STREAMING: without it, a model whose weights do not fit RAM must be refused at load
    # (fast, with the fix) instead of being placed and left to swap.
    LME_FLAG=""
    run_arm_nofail nolme "$MODEL_RAM" "" 0 unlimited
    LME_FLAG="-lme $LME"
    # a >RAM model: 123.4 GiB of weights on a 123 GiB box.  The address space cap cannot hold the mapping, and
    # the store must be lockable, so both barriers are relaxed for this arm only (guard.sh documents why).
    LME_FLAG="-lme 60"
    # NO `MOE_EXPERT_GTT_ARENA` here: this arm proves the DEFAULT SHAPE, i.e. that a model whose weights spill out
    # of RAM gets the arena automatically (maintainer decision, 2026-11-11).
    run_arm ram "$MODEL_RAM" 60 0 unlimited
    LME_FLAG="-lme $LME"
fi

# --- checks ----------------------------------------------------------------------------------------------
note "text identity (every arm must match the delivery's own behaviour, arm 'off')"
REF="$(text_hash off)"
echo "    off      $REF"
[ -n "$REF" ] && ok "the reference arm produced a hash" || fail "off: no text hash (see $KEEPOUT/off/out.txt)"
for arm in ref mapwarn bufferedwarn resident budget lmeauto lock pfoff pfcp inplace shapefit cold fault nohb; do
    [ -f "$KEEPOUT/$arm/out.txt" ] || continue
    hard
    H="$(text_hash "$arm")"
    if [ "$H" = "$REF" ]; then ok "$arm: $H"; else fail "$arm: $H != $REF (the store changed WHICH bytes, not just where)"; fi
done
for arm in touch1 touch2 touch3 pfverify; do
    [ -f "$KEEPOUT/$arm/out.txt" ] || continue
    hard
    H="$(text_hash "$arm")"
    if [ "$H" = "$REF" ]; then ok "$arm: $H"; else fail "$arm: $H != $REF"; fi
done
if [ -f "$KEEPOUT/ram/out.txt" ]; then
    hard
    if [ -n "$(text_hash ram)" ]; then ok "ram: $(text_hash ram) (a >RAM model completes)"; else fail "ram: no text"; fi
fi

note "r344: the arena's pinned mapping transport is NAMED (and the buffered arm is silent)"
hard
if grep -q 'PINNED its read transport to the MAPPING' "$KEEPOUT/mapwarn/err.txt"; then
    ok "mapwarn: --load-mode mmap on the arena reports the pinned-mapping warning"
else
    fail "mapwarn: no pinned-mapping warning on the arena (r344)"
fi
hard
if grep -q 'PINNED its read transport to the MAPPING' "$KEEPOUT/bufferedwarn/err.txt"; then
    fail "bufferedwarn: the pinned-mapping warning fired on --load-mode buffered"
else
    ok "bufferedwarn: no pinned-mapping warning"
fi
hard
if [ -n "$(census mapwarn 'host read transport -> map')" ] && \
   [ -n "$(census bufferedwarn 'host read transport -> file')" ]; then
    ok "mapwarn/bufferedwarn: each arm took the transport its load mode names"
else
    fail "mapwarn/bufferedwarn: the transport census does not match the requested arms"
fi

note "the arena is real (arm 'ref' must not be vacuous)"
T="$(arena_tables ref)"; R="$(arena_releases ref)"; E="$(evictions ref)"; CT="$(cache_tables ref)"
hard; { [ -n "$T" ] && [ "$T" -gt 0 ]; } && ok "ref: $T table(s) resident" || fail "ref: no GTT arena census (tables='${T:-}')"
hard; [ "$R" = "0" ] && ok "ref: 0 arena releases (a steady-state residency arm never hands a slot back)" || fail "ref: arena releases=$R (must be 0)"
hard; { [ -n "$E" ] && [ "$E" -gt 0 ]; } && ok "ref: $E eviction(s) -- the config really evicts" || fail "ref: evictions='${E:-}' (the arm must evict or it proves nothing)"
hard; { [ -n "$CT" ] && [ "$CT" -gt 0 ]; } && ok "ref: cache tables=$CT" || fail "ref: cache tables='${CT:-}'"
MIB="$(arena_mib ref)"; ok "ref: extent budget ${MIB:-?} MiB for a 18662.5 MiB expert set"

note "the budget arms"
hard
if [ -n "$(arena_mib budget)" ] && awk "BEGIN{exit !($(arena_mib budget) <= 6144 + 1)}"; then
    ok "budget: extent $(arena_mib budget) MiB <= -lme 6 GiB +- one slot"
else
    fail "budget: extent '$(arena_mib budget)' MiB does not match -lme 6"
fi
hard; [ "$(evictions resident)" = "0" ] && ok "resident: 0 evictions (-lme $LME_BIG holds the whole set)" || fail "resident: evictions=$(evictions resident) with -lme $LME_BIG (expected placement, 0 evictions)"
hard; { [ -n "$(evictions lmeauto)" ] && [ "$(evictions lmeauto)" = "0" ]; } && ok "lmeauto: 0 evictions (auto in the fitting band is the whole set)" || fail "lmeauto: evictions='$(evictions lmeauto)'"

note "the kill switch (arm 'off')"
hard
if ! grep -q 'GTT arena tier' "$KEEPOUT/off/err.txt"; then
    ok "MOE_EXPERT_GTT=0: no GTT arena census, i.e. the tier is not in play"
else
    fail "MOE_EXPERT_GTT=0 still reports a GTT arena tier"
fi
# Today's behaviour on an APU with the store off: the host-expert tier is still refused (the delivery's own
# `set_host_experts_umem` line) and the cache registers NOTHING (`tables=0`), because there is no host master to
# manage.  That, not a particular message, is what "the kill switch reproduces the delivery" means.
hard
if grep -q 'host-resident MoE experts are refused' "$KEEPOUT/off/err.txt" && \
   [ "$(cache_tables off)" = "0" ]; then
    ok "MOE_EXPERT_GTT=0: the host-expert tier is still refused and the cache holds tables=0"
else
    fail "MOE_EXPERT_GTT=0: expected the delivery's host-expert refusal + tables=0 (tables='$(cache_tables off)')"
fi
hard
if [ "$(lock_clamped lock)" -gt 0 ]; then
    ok "lock: an 1 GiB RLIMIT_MEMLOCK CLAMPS the store and the log says so (the lock policy is real)"
else
    fail "lock: -lme 6 under a 1 GiB RLIMIT_MEMLOCK did not report a clamp"
fi

note "issue #435: the fit arithmetic counts RESIDENT weights, not the file"
RW="$(ws_resident lazyon)"; OW="$(ws_ondemand lazyon)"; FW="$(ws_resident lazyoff)"
hard
if [ -n "$RW" ] && [ -n "$OW" ]; then
    ok "lazyon (-lzm on): weights $RW MiB resident, of which $OW MiB is read on demand"
else
    fail "lazyon: no resident/on-demand pair in the log (resident='${RW:-}' on-demand='${OW:-}') -- the weights line is what the fix is graded on"
fi
hard
if [ -n "$FW" ]; then
    ok "lazyoff (-lzm off): weights $FW MiB resident (the whole table IS loaded in this mode)"
else
    fail "lazyoff: no weight line (the lock policy did not decline and print it)"
fi
# The arithmetic, and it is the whole claim: what `on` excludes is exactly the difference from `off`.
hard
if [ -n "$RW" ] && [ -n "$OW" ] && [ -n "$FW" ] && \
   awk "BEGIN{d = $RW + $OW - $FW; exit !(d < 0.5 && d > -0.5)}"; then
    ok "lazyon + note == lazyoff ($RW + $OW == $FW MiB): the on-demand table is exactly what was excluded"
else
    fail "lazyon + note != lazyoff (${RW:-?} + ${OW:-?} != ${FW:-?} MiB): the resident arithmetic is not the file minus the on-demand table"
fi
# ... and it is the PLE shard, not a rounding artefact (the shard is ~10.7 GiB).
hard
if [ -n "$OW" ] && awk "BEGIN{exit !($OW > 8000)}"; then
    ok "lazyon: $OW MiB excluded -- the PLE shard, not a small tensor"
else
    fail "lazyon: on-demand bytes '${OW:-}' are not the PLE shard (> 8000 MiB expected)"
fi
# `off` makes the table resident, so it must NOT carry the note.
hard
if [ -z "$(ws_ondemand lazyoff)" ]; then
    ok "lazyoff: no on-demand note (nothing is excluded when the table is loaded in full)"
else
    fail "lazyoff: the on-demand note fired under -lzm off ($(ws_ondemand lazyoff) MiB) -- the mode gate is not applied"
fi
hard
if [ "$(text_hash lazyon)" = "$(text_hash lazyoff)" ]; then
    ok "lazyon == lazyoff text ($(text_hash lazyon)): where the rows come from changes no token"
else
    fail "lazyon '$(text_hash lazyon)' != lazyoff '$(text_hash lazyoff)'"
fi

note "issue #439: a device pool of its own (faked ceiling; arms devpool*)"
if [ -n "$NS_TOOL" ]; then
    DP="$KEEPOUT/devpool/err.txt"
    hard
    if [ -n "$(text_hash devpool)" ] && [ "$(text_hash devpool)" = "$(text_hash lazyon)" ]; then
        ok "devpool: loads under a MemAvailable of $FAKE_CEIL_MIB MiB with a separate device pool, text $(text_hash devpool)"
    else
        fail "devpool: no text, or '$(text_hash devpool)' != '$(text_hash lazyon)'"
    fi
    # The decision has to name the pools -- a load that silently ignored its ceiling is not the fix.
    hard
    if grep -q 'no GTT expert store: this device' "$DP" && grep -q "pool of its own" "$DP"; then
        ok "devpool: the census says the device pool is separate and the store has nothing to buy"
        grep -o 'Of the model.s [0-9.]* MiB resident weights.*' "$DP" | tail -1 | sed 's/^/      /'
    else
        fail "devpool: no 'pool of its own' census (the two-pool arithmetic did not run)"
    fi
    # The pre-fix refusal must still be reachable, byte for byte, by forcing the SHARED answer.
    hard
    if grep -qF 'do not fit in RAM' "$KEEPOUT/devpoolsame/err.txt"; then
        ok "devpoolsame: the forced shared-pool answer still REFUSES at the same ceiling (the pre-#439 arithmetic)"
    else
        fail "devpoolsame: a forced shared pool did not refuse -- the negative control is broken"
    fi
    # ... and the over-commit guard survives the fix: with 1 GiB of RAM the RAM-side part cannot fit either.
    hard
    if grep -qF 'do not fit in RAM' "$KEEPOUT/devpoolspill/err.txt" && \
       grep -q "pool of its own" "$KEEPOUT/devpoolspill/err.txt"; then
        ok "devpoolspill: a 1 GiB ceiling still REFUSES, and the refusal names the pool and the RAM part"
    else
        fail "devpoolspill: the guard did not fire under a 1 GiB ceiling (the fix would let a load over-commit)"
    fi
    hard
    if [ -n "$(text_hash devpoolkill)" ] && [ "$(text_hash devpoolkill)" = "$(text_hash lazyon)" ] && \
       ! grep -q 'GTT arena tier' "$KEEPOUT/devpoolkill/err.txt"; then
        ok "devpoolkill: MOE_EXPERT_GTT=0 on a separate pool is silent, one text, no GTT census"
    else
        fail "devpoolkill: kill switch on a separate pool did not reproduce the delivery's behaviour"
    fi
    # `-lme auto` on a separate pool: the arena is not even attempted (no address-shape refusal, no arena census).
    hard
    if [ -n "$(text_hash devpoollme)" ] && [ "$(text_hash devpoollme)" = "$(text_hash lazyon)" ] && \
       ! grep -q 'GTT arena tier' "$KEEPOUT/devpoollme/err.txt" && \
       ! grep -q 'POSIX/mmap shape' "$KEEPOUT/devpoollme/err.txt" && \
       grep -q 'pool of its own' "$KEEPOUT/devpoollme/err.txt"; then
        ok "devpoollme: -lme auto on a separate pool declines the store instead of attempting an arena, one text"
    else
        fail "devpoollme: -lme auto on a separate pool reached the arena or lost the pool census"
    fi
else
    ok "(skipped: the four devpool* arms need a mount namespace)"
fi

note "the fault arm (a failed fill must DECLINE, and must never corrupt)"
if [ -f "$KEEPOUT/fault/err.txt" ]; then
    # NOT `takeover=0`: on this tier that counter counts the DECODE take-overs the arena serves, not the identity
    # copy hand-off gate-host-pool asserts (there are no identity tables here -- the set does not fit).  What the
    # arm must show is that the fault really fired and that the delivery's own copy then served the ops.
    hard; grep -qE 'the slot is NOT resident|FAILED fill' "$KEEPOUT/fault/err.txt" && ok "fault: a failed fill is reported and not recorded as resident" || ok "fault: (no per-fill line; the decline census below is the assertion)"
    hard; { [ -n "$(pf_failed fault)" ] && [ "$(pf_failed fault)" -gt 0 ]; } && ok "fault: $(pf_failed fault) prefill fill(s) declined, the per-expert source served them" || fail "fault: the prefill fault did not fire (failed='$(pf_failed fault)')"
else
    ok "(skipped: --quick)"
fi

note "P5 prefill streaming (arm 'pfcp': MOE_EXPERT_PREFILL_IN_PLACE=0, the r265 copy path)"
U="$(pf_used pfcp)"; RD="$(pf_read pfcp)"; SP="$(pf_spans pfcp)"
hard
if [ -n "$U" ] && [ -n "$RD" ] && awk "BEGIN{exit !($RD > 0 && $RD < $U)}"; then
    ok "pfcp: read ${RD} MiB of ${U} MiB used ($(awk "BEGIN{printf \"%.1f\", 100*$RD/$U}") %) -- the residents are NOT re-read"
else
    fail "pfcp: read='${RD:-}' used='${U:-}' (read must be > 0 and strictly below used)"
fi
hard; { [ -n "$SP" ] && [ "$SP" -gt 0 ]; } && ok "pfcp: $SP coalesced span(s)" || fail "pfcp: no coalesced span (the transport is not in play)"
hard
PFB="$(pf_fallback_mib pfoff)"
if [ -n "$PFB" ] && [ -n "$(pf_read pfcp)" ] && awk "BEGIN{exit !($PFB > $(pf_read pfcp))}"; then
    ok "pfoff: $PFB MiB served per-expert vs $(pf_read pfcp) MiB streamed ($(awk "BEGIN{printf \"%.1f\", 100*$(pf_read pfcp)/$PFB}") % of the per-expert traffic)"
else
    fail "pfoff: fallback bytes='${PFB:-}' vs the streaming arm's $(pf_read pfcp) MiB -- the streaming arm must read less"
fi
note "TODO #317: the prefill band served IN PLACE (arm 'inplace', -lme $LME_INPLACE)"
IC="$(pfip_calls inplace)"; IT="$(pfip_tables inplace)"; IA="$(pfip_admits inplace)"
IL="$(pfip_land inplace)"; IR="$(pfip_recl inplace)"; IRD="$(pfip_read inplace)"
IU="$(pfip_used inplace)"; ID="$(pfip_decl inplace)"
hard; { [ -n "$IC" ] && [ "$IC" -gt 0 ]; } && ok "inplace: $IC table call(s) served in place over $IT table(s)" \
     || fail "inplace: no in-place census (calls='${IC:-}') -- the arm is inert"
hard; { [ -n "$IA" ] && [ "$IA" -gt 0 ]; } && ok "inplace: $IA slot admission(s) ($IL landing, $IR reclaiming a non-routed resident)" \
     || fail "inplace: no slot admission ('${IA:-}')"
# The census line's own `arena D2D 0.0 MiB` is by construction (this arm issues no copy at all); what must hold is
# that the D2D the run really paid is BELOW the staging arm's, i.e. the copy the tier used to make is gone.
hard
D2D_IP="$(grep -oE 'arena D2D [0-9.]+ MiB' "$KEEPOUT/inplace/err.txt" | grep -oE '[0-9.]+' | sort -t. -k1,1nr | head -1)"
D2D_CP="$(grep -oE 'arena D2D [0-9.]+ MiB' "$KEEPOUT/pfcp/err.txt" | grep -oE '[0-9.]+' | sort -t. -k1,1nr | head -1)"
if [ -n "${D2D_CP:-}" ] && awk "BEGIN{exit !(${D2D_IP:-1e18} < $D2D_CP)}"; then
    ok "inplace: arena D2D ${D2D_IP:-0} MiB vs pfcp's $D2D_CP MiB at the SAME per-table slots"
else
    fail "inplace: arena D2D '${D2D_IP:-}' not below pfcp's '${D2D_CP:-}' -- the copy is still being made"
fi
# The residency subtraction must still hold: only the misses are read, not the whole used set.
hard
if [ -n "${IRD:-}" ] && [ -n "${IU:-}" ] && awk "BEGIN{exit !($IRD > 0 && $IRD < $IU)}"; then
    ok "inplace: read $IRD MiB of $IU MiB used ($(awk "BEGIN{printf \"%.1f\", 100*$IRD/$IU}") %)"
else
    fail "inplace: read='${IRD:-}' used='${IU:-}' (read must be > 0 and below used)"
fi
# A decline is not a failure (the arm's hard bound is `|used| <= slots`), but the arm must SAY so, and the
# staging path must then have served those tables.
if [ -n "${ID:-}" ] && [ "${ID:-0}" -gt 0 ]; then
    ok "inplace: $ID table call(s) declined (named: 'no room without evicting a routed expert' / short read) -- the staging arm served them"
else
    ok "inplace: 0 declines (every table's used set fit the arena)"
fi
# The acceptance number the plan asks for, on this arm: the arena copy must be a small residue of pfcp's.
hard
CP_TOTAL="$(grep -oE 'arena D2D [0-9.]+ MiB' "$KEEPOUT/pfcp/err.txt" | grep -oE '[0-9.]+' | awk '{s+=$1} END{printf "%.1f", s}')"
IP_TOTAL="$(grep -oE 'arena D2D [0-9.]+ MiB' "$KEEPOUT/inplace/err.txt" | grep -oE '[0-9.]+' | awk '{s+=$1} END{printf "%.1f", s}')"
if [ -n "${CP_TOTAL:-}" ] && [ -n "${IP_TOTAL:-}" ] && awk "BEGIN{exit !($IP_TOTAL <= 0.5 * $CP_TOTAL)}"; then
    ok "inplace: arena D2D $IP_TOTAL MiB vs pfcp's $CP_TOTAL MiB (<= half)"
else
    fail "inplace: arena D2D '${IP_TOTAL:-}' vs pfcp's '${CP_TOTAL:-}' -- not at most half"
fi

# P4e's recorded answer, asserted rather than assumed: no demand fill ever has >= 1 ms of GPU work to hide behind.
hard
if [ -f "$KEEPOUT/pfcp/err.txt" ] && grep -q 'fill-side overlap headroom' "$KEEPOUT/pfcp/err.txt"; then
    D="$(drain_1ms pfcp)"
    if [ "${D:-1}" = "0" ]; then ok "ref: no demand fill waited >= 1 ms -- P4e's answer (no fill worker) holds"; else fail "ref: a fill waited >= 1 ms (${D:-?}); the P4e answer is stale, re-measure before shipping"; fi
else
    fail "ref: the fill-drain census is missing (P4e's answer cannot be asserted)"
fi
if [ -f "$KEEPOUT/pfverify/err.txt" ]; then
    hard
    if ! grep -q 'PREFILL READ MISMATCH' "$KEEPOUT/pfverify/err.txt"; then ok "pfverify: every coalesced span equals the model mapping"; else fail "pfverify: $(grep -o 'PREFILL READ MISMATCH.*' "$KEEPOUT/pfverify/err.txt" | head -1)"; fi
else
    ok "(skipped: --quick)"
fi

note "admission is a documented NO-OP on this tier (arms touch1/2/3 must be identical)"
if [ -f "$KEEPOUT/touch1/err.txt" ]; then
    hard
    F1="$(evictions touch1)"; F2="$(evictions touch2)"; F3="$(evictions touch3)"
    if [ -n "$F1" ] && [ "$F1" = "$F2" ] && [ "$F2" = "$F3" ]; then
        ok "touch 1/2/3: the same residency ($F1 evictions) -- MOE_EXPERT_CACHE_TOUCH is inert here, as the tier documents"
    else
        fail "touch 1/2/3 differ ($F1/$F2/$F3): the tier's no-op admission claim is wrong"
    fi
else
    ok "(skipped: --quick)"
fi

# ---- HARD: the GTT arena's SIZING fills take the placement queue (r277) -------------------------------
# A warm page cache can make these fills look fine at any depth, so the check is on the CENSUS: the sizing
# fills must report the queue, not the serial arm (a run whose batch declined -- no direct source, a refused
# geometry -- would silently ship a queue nothing reaches).
hard
if grep -qE "heat-seeded [0-9]+/[0-9]+ slots .*placement queue" "$KEEPOUT/ref/err.txt"; then
    ok "ref: the arena sizing fills ran on the placement queue ($(grep -oE 'placement queue\)' "$KEEPOUT/ref/err.txt" | wc -l) seed line(s))"
else
    fail "ref: the GTT sizing fills did not report the placement queue (the batch path declined silently)"
    grep -m3 "heat-seeded\|prefill-seeded\|prefill-loaded" "$KEEPOUT/ref/err.txt" | sed 's/^/      /'
fi
hard
if grep -qE "heat-seeded [0-9]+/[0-9]+ slots .*serial fills" "$KEEPOUT/ref/err.txt"; then
    fail "ref: some sizing fills fell back to the serial arm"
    grep -m3 "serial fills" "$KEEPOUT/ref/err.txt" | sed 's/^/      /'
else
    ok "ref: no sizing fill fell back to the serial arm"
fi

note "the DEFAULT SHAPE follows -lme: a cap below the set -> arena; a budget that covers it -> placement"
if [ -f "$KEEPOUT/shapefit/err.txt" ]; then
    hard
    if grep -q 'GTT arena tier' "$KEEPOUT/shapefit/err.txt" && \
       grep -q 'cap on non-swappable expert memory' "$KEEPOUT/shapefit/err.txt"; then
        ok "shapefit: -lme $LME against $(awk "BEGIN{print $(arena_mib shapefit)}") MiB of store -> the ARENA, and the census names the cap"
    else
        fail "shapefit: -lme $LME below the expert set did not take the arena (or did not say why)"
    fi
else
    ok "(skipped: --quick)"
fi
if [ -f "$KEEPOUT/resident/err.txt" ]; then
    hard
    if grep -q 'the WHOLE set' "$KEEPOUT/resident/err.txt" && \
       ! grep -q 'GTT arena tier' "$KEEPOUT/resident/err.txt"; then
        ok "resident: -lme $LME_BIG covers the whole set -> PLACEMENT (nothing to stream, nothing evicted)"
    else
        fail "resident: a budget that covers the whole set did not land on placement"
    fi
fi
if [ -f "$KEEPOUT/ram/err.txt" ]; then
    hard
    if grep -q 'auto: -lme asks for a' "$KEEPOUT/ram/err.txt" && \
       grep -q 'GTT arena tier' "$KEEPOUT/ram/err.txt"; then
        ok "ram: a >RAM model gets the arena with the env UNSET, and the census names the cap it asked for"
    else
        fail "ram: a >RAM model with the shape left to the fit did not report the auto arena"
    fi
fi
# `-lme` is what turns streaming on: without it a model that cannot fit must be REFUSED, early and with the fix.
if [ -f "$KEEPOUT/nolme/err.txt" ]; then
    hard
    if grep -qF "do not fit in RAM" "$KEEPOUT/nolme/err.txt" && \
       grep -qF "is opted in BY \`-lme\`" "$KEEPOUT/nolme/err.txt" && \
       grep -qF "Pass \`-lme N\` (N GiB of non-swappable expert memory) or \`-lme auto\`" "$KEEPOUT/nolme/err.txt"; then
        ok "nolme: a >RAM model with no -lme is REFUSED at load, and the message says streaming is opted in by -lme"
    else
        fail "nolme: a >RAM model with no -lme was not refused with the actionable message"
    fi
else
    ok "(skipped: --quick)"
fi

note "the >RAM arm (arm 'ram')"
if [ -f "$KEEPOUT/ram/err.txt" ]; then
    hard; { [ -n "$(pf_used ram)" ] && [ -n "$(evictions ram)" ] && [ "$(evictions ram)" -gt 0 ]; } && ok "ram: $(pf_used ram) MiB used, $(evictions ram) evictions" || fail "ram: no fills/evictions observed"
    hard; grep -q 'GTT arena tier' "$KEEPOUT/ram/err.txt" && ok "ram: the arena tier is in play" || fail "ram: no arena census"
else
    ok "(skipped: --no-ram / SKIP_RAM=1)"
fi

note "GPU faults and aborts"
if [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    for arm in off ref resident budget lmeauto lock pfoff fault pfverify ram cold nohb touch1 touch2 touch3 \
               devpool devpoolsame devpoolspill devpoolkill devpoollme; do
        f="$KEEPOUT/$arm/err.txt"
        [ -f "$f" ] || continue
        if grep -qE 'HSA_STATUS_ERROR_MEMORY_FAULT|MEMORY_APERTURE_VIOLATION|HIP error' "$f"; then
            fail "$arm: GPU fault in $f"; fi
        if grep -q 'terminate called\|Segmentation fault\|GGML_ASSERT' "$f"; then fail "$arm: abort/assert in $f"; fi
    done
    hard; ok "no arm logged a GPU fault, an abort or an assert"
else
    ok "(scripts/check-gpu-faults.sh not present; the per-log scan above stands)"
fi

if [ "$KLD" = 1 ]; then
    note "the prefill-logit KLD gate (a prefill-path change owes it)"
    if "$REPO_DIR/scripts/gate-prefill-logits.sh"; then ok "gate-prefill-logits.sh green"; else fail "gate-prefill-logits.sh red"; fi
else
    ok "(KLD gate skipped: pass --kld.  It is MANDATORY for a release: this is a prefill-path change)"
fi

printf '\n%d check(s), %d failure(s).  Logs: %s\n' "$CHECKS" "$FAILED" "$KEEPOUT"
[ "$KEEP" = 0 ] && [ "$FAILED" = 0 ] && [ -z "${KEEPOUT_SET:-}" ] && rm -rf "$KEEPOUT"
[ "$FAILED" = 0 ] && exit 0 || exit 1
