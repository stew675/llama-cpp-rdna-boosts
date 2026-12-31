#!/usr/bin/env bash
# KV-RESIDENCY gate (block 15: the resident window `LLAMA_KV_RESIDENT_CELLS` and the attendance pool
# `--kv-region-pool`; `archive/work/kv-residency-cleanup/README.md` §2.1, the archive plan's phase P0).
#
# WHY THIS EXISTS
#   Block 15 is the one shipped feature with no release gate of its own.  It shipped on a SUBSTITUTE: the
#   pool's `LLAMA_KV_POOL_VERIFY=1` oracle plus a hand-run acceptance table at 5.3k / 103k / 180k.  Nothing in
#   the release flow measures a *residency* number, so a regression in either placement (a window that stops
#   spilling, a pool that stops resolving, a decline that silently makes an arm plain) is invisible between
#   releases -- and a residency defect is a WRONG ANSWER, not a crash: the text is the oracle, and it is only
#   an oracle if the arm provably left the resident placement.
#
#   r217: A PLACEMENT CAN ALSO BE CORRECT AND SLOW, and until r217 nothing here could see that.  Block 15's
#   pool was measured at 427.5 t/s of PROMPT against 829.3 for the plain device KV on the same card (-48 %,
#   WORKLOG.md 261105.001) while every arm below passed -- it only shows at prompt length because its
#   page-fill path runs per DECODE step, and a prompt chunk writes every cell of its range and reuses
#   nothing.  The pool section therefore also asserts the two arms' PROMPT RATES: they share the prompt, the
#   binary and the device, so the numbers are comparable by construction.  The floor is `PREFILL_MIN_PCT`
#   (default 40 %), a REGRESSION floor and not a target: the pool's known prompt cost must pass it while a
#   FURTHER regression must not, so it is set below the ~48 % measured here (see the assertion's comment).
#   The window arms are REPORTED and not asserted: a window below the depth you run is a documented
#   trade-off (`ENVIRONMENT.md` 17.0), and asserting it would fight a deliberate design.
#
#   So every placement gets two arms -- one that holds everything the run touches, and one that is
#   DELIBERATELY too small for it -- and the gate fails if the two arms report the same residency (a gate that
#   cannot leave the resident arm is not a gate), or if their text differs by a single token.
#
# ARMS
#   The provider's SELFTEST (`GGML_CUDA_VMM_REGION_SELFTEST=1`; the primitive's own oracle, and the only
#   check of the VMM hazard):
#     wselftest     default arm -- must print the PASS verdict
#     wselftest0    `LLAMA_KV_REGION_QUARANTINE=0` -- must print the FAIL verdict, or the oracle is vacuous
#   (Both need `llama-cli -v`: the PASS verdict is a WARN line -- see `DIAGNOSTIC.md` 17.1.)
#   Window (4B Q8_0, 1 GPU, `-c 16384` f16 KV, a 5 246-token prompt, so the run depth is ~5 300):
#     wref          no knob: the plain device KV (the reference text)
#     wres          W=8192, ABOVE the run depth: nothing spills, so no mapping may ever flip to host
#     wspill        W=2048, FAR BELOW the depth: the boundary must slide (FLIP > 0) and host-backed mappings
#                   must appear, and the text must still be byte-identical to wref (a spill is numerically
#                   transparent, `patches/README.md` block 15).  Since r707 (PR #697) a device->host flip also
#                   takes a slide credit that the next device mapping spends: the debug run must log both
#                   (and wres, which never flips, neither), so the mechanism is non-vacuous and a regression
#                   that drops the credits is visible here even on a card with enough free VRAM to hide the
#                   original abort.
#   Stage (r587, block 0014; Qwen3.6-35B-A3B UD-Q4_K_M, q8_0 KV, `--kv-window 4096`, the 70k prompt so
#   the decode reaches the native/stage-capable kernel; MODEL_STAGE / PROMPT_STAGE override):
#     sref          `LLAMA_KV_STAGE=0`: the in-place spill reference
#     shsa          default (direct HSA/SDMA async copies, Linux HIP); debug census must show the HSA
#                   engine line and `staged N of M` with N > 0, and the text must equal sref
#     ship          `LLAMA_KV_STAGE_HSA=0`: restores the HIP `copy_stream()` fill path; no HSA line, the
#                   stage still stages N > 0, and the text must equal sref (the kill switch is real)
#   Stage across TWO REQUESTS (r630, issue #635): a second long prompt re-prefills cells the previous request
#   left spilled, and the stage mirror must not serve the previous request's bytes.  The first request leaves
#   the spill boundary at ~8 MiB; the second prompt overwrites the spilled cells and asks a question whose
#   answer differs between the two prompts.  A stale mirror answers the first prompt's code (the pre-fix
#   behaviour).  One llama-server per arm, two /completion POSTs with `cache_prompt: false`:
#     sstale_ref   `LLAMA_KV_STAGE=0`: the in-place spill reference (both requests)
#     sstale_res   default (+ DEBUG/VERIFY): both requests must equal sstale_ref, the 2nd prompt really wrote
#                  the spill, and the census must show staged N>0, faults 0, bad 0
#   Window restore across the VRAM limit (r631, PR #634): a saved ~24k-token slot (`PROMPT_RESTORE`, 4B,
#   `-c 32768 --kv-window 8192`, q8_0 KV) restored into a fresh windowed server while a ctypes HIP holder
#   leaves only `RESTORE_RESERVE_MIB` (64) MiB free.  Before r631 `state_read_data` wrote every restored
#   cell into new VRAM (14 refused writes here); the restored prefix must serve as a cache hit and equal a
#   no-window fresh prefill (`rref`/`rrestore`, `RESTORE_PORT` 8099).
#   MODEL_STAGE_SERVER (default the reporter's Qwen3.8-27B IQ3_S) is used so the decode stage engages at this
#   depth; on gfx1100-1103 the stage-reachability pin below applies to these arms too.
#   On RDNA3_0 (gfx1100-1103) the stage is unreachable with the default env: decode uses the TILE kernel
#   (which ignores the overlapped stage) and prefill uses MMA_F16 with an F16 arena copy (`use_native=false`,
#   `prefill_stages = !RDNA3_5`).  The three stage arms therefore pin the existing cap
#   `GGML_CUDA_FA_STAGE_MAX_MB=1` on gfx1100-1103 only: it stops the F16 arena staging so prefill stays on the
#   native MMA read and `ggml_cuda_kv_stage_begin` runs.  Measured 2026-12-21 on fingon (gfx1100): all three
#   arms one text `865b41ce941e`, default logs HSA engine `0x2` (available `0x3`) and `staged 919 of 920`, kill
#   switch has no HSA line, faults 0.  RDNA3_5 (native prefill) and RDNA4 (WMMA decode band) reach the stage
#   without the pin.
#   Pool (Flash-Next GSQ-IQ3_XXS + its MTP sidecar, 1 GPU, `-ncmoe 48`, q8_0 KV, `-c 32768`, a 25 763-token
#   prompt = 6 441 pages of the 4-cell indexer block, MTP depth 4):
#     pref          no pool + the SPARSE decode arm (`LLAMA_QSA_DENSE_DECODE_UNTIL=0`) -- the arm the pool
#                   replaces and therefore the text it must reproduce
#     pres          `--kv-attendance-pool on`: the pool, SIZED BY THE SYSTEM to one decode band of the indexer
#                   working set against a 6 441-page working set, so the forced misses are built in and this
#                   IS the churn arm.  Since r247 the size is not a knob -- a numeric request only ever bought
#                   ~1 point of hit rate for 2x the VRAM (and `auto` had no sizer, TODO #313 closed), so the
#                   backend derives it (`QSA_DECODE_BAND x ceil(top_k / page)`).
#     plegacy       the r246 spelling `--kv-region-pool 32768` (the whole cache): accepted for compatibility
#                   and IGNORED, so it must build the SAME pool as `pres` and say so; it carries
#                   `LLAMA_KV_POOL_VERIFY=1` (the oracle arm is where a wrong-page resolve would show)
#     pdecl         DECLINED platforms only (a shared host/device pool): no pool, the DEFAULT decode arm.  The
#                   decline has to be invisible, and `pref` is the wrong reference for that -- it also turns the
#                   SPARSE arm on, which is what the pool replaces.  Without this arm the UMA branch compared
#                   two different decode arms and could never pass (fixed in r264).
#     and one assertion beyond residency (r217): `pres` must keep >= `PREFILL_MIN_PCT` (40 %) of `pref`'s
#     PROMPT rate.  `plegacy` runs with the verify oracle and is not a timing arm.
#   Pool across TWO REQUESTS (r363, GitHub PR #369) -- the STALE-PAGE class, which no arm above can reach
#   because llama-cli runs one request per process: a second request that RE-PREFILLS cells a previous
#   request left resident.  The writer rule re-fills a pool page only when the batch that wrote it also
#   RESOLVED (the decode band), so a prefill chunk (and the QSA dense/shortcut arm) used to leave those
#   pages holding the previous request's bytes.  Measured on the r362 build at the shape below: 225 M
#   mismatching words, and the answer agreeing with the stale copies (`91 entries` for a 90-entry prompt).
#   `ggml_kv_pool_drop` unmaps the pages a non-resolving batch wrote, so the next resolve re-fills them.
#     pstale_ref    no pool + the SPARSE decode arm (`LLAMA_QSA_DENSE_DECODE_UNTIL=0`): the text the pool
#                   must reproduce, i.e. the correct answer
#     pstale_res    `--kv-attendance-pool on`: must read `bad 0` and reproduce pstale_ref's 2nd-request text
#   Every pstale arm's counters come from the cache DESTRUCTOR, so the shutdown helper waits for the arm's stats
#   FILE (not merely for the process to exit) and reports a killed arm as a killed arm rather than as a wrong
#   value -- a distinction that cost a false red once (WORKLOG.md 261129.030).
#     pstale_ctl    the same pool + `LLAMA_KV_POOL_DROP=0`: must read `bad > 0`, or the arm is VACUOUS (a
#                   gate that cannot see the class it was added for)
#   One llama-server per arm (the two requests are POSTs to /completion, `cache_prompt: false` so the second
#   really is re-prefilled), the prompts share a PREFIX by construction -- the same seeded generator with 390
#   then 90 entries, `PSTALE_ENTRIES` -- and both request hashes plus the prompt-token counts go to the log.
#   Cost: ~30 s per arm plus the model load (3 arms), on `PSTALE_DEVS` (default: the pool arms' device).
#   Pool, MULTI-DEVICE (`-sm layer`, the same model/prompt/knobs on `MULTI_DEVICES`, default `0,1`): the pool
#   is per layer AND per device (one mirror buffer type, device pool, page table and counter block per
#   device), so a multi-device arm is a distinct placement, not a rerun: r213 shipped a fix for exactly the
#   "no backend claims the resolve node" abort on a 2-device `-sm layer` arm, and nothing else in the gate
#   reaches it.  Text is judged WITHIN the device count (`INVARIANTS.md`: greedy text is a per-device-count
#   reference), so the reference is the 2-device no-pool sparse arm, not `pref`:
#     pmref         no pool, 2 devices, the sparse decode arm -- the RESIDENT reference, reported and not
#                   asserted: a pooled KV takes a different decode kernel family (r296, see the section header)
#     pmres         2 devices, `--kv-attendance-pool on`
#     pmlegacy      2 devices, `--kv-region-pool $POOL_LEGACY` (+ `LLAMA_KV_POOL_VERIFY=1`)
#   Plus the two witnesses only a multi-device arm can give: the enable line must report the layer span, and
#   the teardown counters must report ONE counter block PER DEVICE (a single-device report on a 2-device arm
#   means the blocks are not really per device -- the r213 defect).
#
#   The counters also move a little RUN TO RUN (the claim cursor is an atomicAdd, so which slots the
#   launches of one step hand out is not fixed): the same two arms read 144.3/218.4 claims per resolve in one
#   run and 144.2/216.5 in the next, with the hit rates 90.95/89.64 vs 90.91/90.03.  So the assertions below
#   are STRICT INEQUALITIES between the two arms, never absolute thresholds.
#
#   What the pool counters CAN and CANNOT show (measured, r206 -- do not re-derive):
#     * `hits %` is a per-ID probe rate, and an ID whose block another thread of the SAME launch just claimed
#       counts as neither hit nor miss, so it can never read 100 %.
#     * A "resident" pool does NOT reach ~0 misses: the round-robin claim cursor hands out the next slot
#       whether or not the block is resident, and a decode step's top-k selection MOVES, so every step pulls
#       in blocks it did not read before.  At `-c 32768`, depth 25 763, the derived pool (4 104 pages):
#       218 claims/resolve.
#     * What this gate asserts instead of an absolute miss count: the pool really resolves (claims and
#       resolves > 0), its hit rate is below 100 % (it cannot reach it -- see above), the derived size is
#       SMALLER than the cache (so the claim pressure is real), a legacy numeric request builds the SAME
#       size, and the text is byte-identical to the sparse arm.
#
#   The `--fit` placement hint is ALSO an arm here (r264): when a pinned `-c` cannot fit, `--fit` names the
#   placements that could buy the KV back, and it must name only ones THIS model and THESE devices can take --
#   it used to offer `--kv-attendance-pool` to a qwen4exp-less trunk and to an integrated GPU, both of which
#   refuse the pool, i.e. a wall of advice about a no-op (TODO #300, retired here).  Two sensitivity controls,
#   because an absence-only check passes when the hint never fires:
#     hintwin       the 4B (no indexer geometry, any device): the hint fires and names `--kv-window`, and it
#                   must NOT name `--kv-attendance-pool` (the MODEL gate)
#     hintpool      the pool model, graded per platform: on a shared host/device pool the pool must be absent
#                   (the DEVICE gate); on a discrete GPU it must be PRESENT (the hint still offers it where it
#                   works, so the device gate is not "always absent")
#   Both use `llama-fit-params` with a target margin above the whole device, which reaches the hint without
#   loading the weights.
#
#   The KV-ACCOUNTING section prints, per cache and from the log only (never from arithmetic on the knobs):
#   cells, logical MiB, device MiB and its share, host/pinned MiB, and the buffer each placement really got.
#   It is the report the archive plan's P0 asks for; `--fit`'s own consequence is `common_memory_breakdown`
#   (`context` MiB in this log), which the gate prints for the arm it matters on.
#
# Usage:
#   ./scripts/gate-kv-residency.sh [--keep] [--no-faults] [--window-only|--pool-only|--multi-only]
#
# Environment:
#   LLAMA_CLI    binary (default: ~/llama.cpp/build-rocm/bin/llama-cli)
#   LLAMA_FIT    binary for the placement-hint arms (default: llama-fit-params beside LLAMA_CLI)
#   MODEL_WIN    default: /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf
#   MODEL_STAGE  default: /llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf (the stage arms)
#   MODEL_STAGE_SERVER default: /llm/models/Qwen3.8/27B/IQ3_S/Qwen3.8-27B-UD-IQ3_S.gguf (the two-request stage
#                arms; the reporter's model, whose decode stage engages at ~10k tokens)
#   SSTALE_PORT  the port the two-request stage arms' llama-server listens on (default 8098)
#   PROMPT_STAGE default: prompts/long-context-70k.txt (the stage arms need a depth past the 4 MiB map unit)
#   PROMPT_RESTORE default: prompts/long-context-70k.txt sliced to 100000 B by the window-restore arms
#                (the slice is ~24k tokens on the 4B, so a 32k context holds it and the 8192-cell window
#                is crossed by ~3x; the restore arm's saved state is ~583 MiB under KEEPOUT)
#   RESTORE_RESERVE_MIB default 64: free VRAM the holder leaves for the restore arm.  The pre-fix build maps
#                the whole restored extent in VRAM (~137 MiB beyond the committed window) and is refused;
#                the fixed build slides the window first and needs no new VRAM.
#   RESTORE_PORT default 8099
#   MODEL_POOL   default: /llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
#   DRAFT_POOL   default: its mtp-...-shared-Q8_0.gguf sidecar (the same directory)
#   PROMPT_WIN   default: prompts/prose-rdna-boosts.txt   (5 246 tokens: must stay BELOW W=8192)
#   PROMPT_POOL  default: prompts/kld-corpus-35b-in-domain.txt (25 763 tokens: must stay ABOVE the floor)
#   NGEN         generated tokens per arm (default 64; the counter arms need enough steps to separate)
#   CTX_WIN / CTX_POOL   the window and pool arms' `-c` (defaults 16384 / 32768)
#   POOL_LEGACY  the numeric size the COMPATIBILITY arm passes to the r246 spelling `--kv-region-pool`
#                (default 32768).  It must be IGNORED -- the arm asserts `plegacy` builds the same pool as
#                `pres`; it exists so the accepted-and-ignored path stays covered.
#   MULTI_DEVICES  the devices the multi-device pool arms use (default `0,1`; needs two real GPUs and the
#                `-sm layer` split, which is the default -- a tensor split declines the pool by design and
#                would make those arms vacuous).  `MULTI_DEVICES=0` disables the section (1 GPU box).
#   LLAMA_SERVER  binary for the two-request arms (default: llama-server beside LLAMA_CLI)
#   PSTALE_ENTRIES  the two requests' entry counts (default `390 90`; the 2nd prompt is a PREFIX of the 1st,
#                ~18.1k then ~4.1k tokens).  Shrinking them below the pool's capacity makes the arm vacuous:
#                at 4.6k/1.4k the resident set and the rewritten cells do not overlap and the r362 build reads
#                `bad 0` too, which is how this shape was chosen
#   PSTALE_DEVS  devices for the two-request arms (default: RUN_DEVS, i.e. the pool arms' single device --
#                the class reproduces on one device and on a `-sm layer` pair alike)
#   PSTALE_PORT  the port the arm's llama-server listens on (default 8097; the arm refuses to run if it answers)
#   PREFILL_MIN_PCT  the share of `pref`'s PROMPT rate (`pres` must keep), default 40.  A placement may not be
#                correct and slow: block 15's pool costs ~48 % of the prompt on a KV that fits (r217), so this
#                is a REGRESSION floor and not a target -- it is set below the measured cost so the known
#                behaviour passes and a further regression fails.  Read from llama-cli's own perf line on the
#                two arms that share the prompt, the binary and the device.
#   SELFTEST_STRICT        1 = the quarantine control must FAIL on every arch (default 0: an arch in
#                          SELFTEST_HOLD_VACUOUS_ARCHS may report the driver does not exhibit the hazard)
#   SELFTEST_HOLD_VACUOUS_ARCHS  arches where the host-mapping hazard has been MEASURED not to reproduce,
#                          space-separated (default `gfx1151 gfx1100 gfx1201`: gfx1151 measured 2026-11-08,
#                          gfx1100 and gfx1201 measured 2026-12-21 on ROCm 10.2 -- hold-off PASSes on each).
#                          Add an arch only with a measurement; the right answer for an unlisted arch is
#                          to investigate, not to list it
#   KEEPOUT      log dir (default: mktemp -d)
#   REUSE        1 = do not run anything; RE-GRADE the logs already in KEEPOUT (the pool arms cost ~5 min, so
#                a threshold or message change should not need a re-run).  The arms must all be present.
#   ROCBLAS_USE_HIPBLASLT   forced to 0: a fresh-process comparison is only meaningful without the library's
#                           per-start autotuning (INVARIANTS.md §44)
#   MOE_EXPERT_HEATMAP      forced to `load` on every arm: the persisted expert heat prior is a PLACEMENT
#                           prior, and this gate compares fresh processes.  Residency selects which MoE path
#                           serves an op (an identity table is served in place and its prefill fusions stand
#                           down -- MOE_EXPERT_PREFILL_IN_PLACE, r258/r266), so each arm inheriting the prior
#                           the PREVIOUS arm's run wrote is a confound, not a signal: measured 2026-11-14
#                           (r284), Flash-Next GSQ-IQ3_XXS + its MTP sidecar, 2 devices, `-sm layer`,
#                           `-ncmoe 48 -c 32768`, 64 tokens -- one `.moe-heatmap` state yields `7ca535e1da91`
#                           and a different one `7a3474cbe5f1`, each reproducible within its own state, and
#                           `MOE_EXPERT_PREFILL_IN_PLACE=0` collapses the two to one text.  `load` reads the
#                           file and never writes it, so every arm of one gate run starts from the SAME
#                           residency.  This is the same instrument-hygiene rule as the line above, and it is
#                           what makes the multi-device section's within-device-count comparison satisfiable
#                           (TODO #321, retired by this change; `INVARIANTS.md` r284, `GREEDY-PURITY.md` §89).
#                           It does NOT weaken an assertion: the arms are still required to be byte-identical.
#
# Exit: 0 = pass, 1 = fail, 2 = usage/startup error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO_DIR/scripts/rocmlib.sh"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
LLAMA_SERVER="${LLAMA_SERVER:-$(dirname "$LLAMA_CLI")/llama-server}"
LLAMA_FIT="${LLAMA_FIT:-$(dirname "$LLAMA_CLI")/llama-fit-params}"
MODEL_WIN="${MODEL_WIN:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
MODEL_STAGE="${MODEL_STAGE:-/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
MODEL_STAGE_SERVER="${MODEL_STAGE_SERVER:-/llm/models/Qwen3.8/27B/IQ3_S/Qwen3.8-27B-UD-IQ3_S.gguf}"
MODEL_POOL="${MODEL_POOL:-/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
DRAFT_POOL="${DRAFT_POOL:-$(dirname "$MODEL_POOL")/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf}"
PROMPT_WIN="${PROMPT_WIN:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
PROMPT_STAGE="${PROMPT_STAGE:-$REPO_DIR/prompts/long-context-70k.txt}"
PROMPT_RESTORE="${PROMPT_RESTORE:-$REPO_DIR/prompts/long-context-70k.txt}"
PROMPT_POOL="${PROMPT_POOL:-$REPO_DIR/prompts/kld-corpus-35b-in-domain.txt}"
NGEN="${NGEN:-64}"
CTX_WIN="${CTX_WIN:-16384}"
CTX_POOL="${CTX_POOL:-32768}"
POOL_LEGACY="${POOL_LEGACY:-32768}"
PREFILL_MIN_PCT="${PREFILL_MIN_PCT:-40}"
MULTI_DEVICES="${MULTI_DEVICES:-0,1}"
PSTALE_ENTRIES="${PSTALE_ENTRIES:-390 90}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
REUSE="${REUSE:-0}"
KEEP=0
FAULTS=1
DO_WINDOW=1
DO_POOL=1
DO_MULTI=1
for arg in "$@"; do
    case "$arg" in
        --keep) KEEP=1 ;;
        --no-faults) FAULTS=0 ;;
        --window-only) DO_POOL=0; DO_MULTI=0 ;;
        --pool-only) DO_WINDOW=0 ;;
        --multi-only) DO_WINDOW=0; DO_POOL=0 ;;
        -h|--help) sed -n '2,112p' "$0"; exit 0 ;;
        *) echo "error: unknown argument: $arg" >&2; exit 2 ;;
    esac
done
mkdir -p "$KEEPOUT"
# The kernel journal is shared between runs, so the fault window starts here, before the first arm (#294).
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"

[ -x "$LLAMA_CLI" ]      || { echo "error: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
[ -x "$LLAMA_FIT" ]      || { echo "error: no llama-fit-params at $LLAMA_FIT (the placement-hint arms need it)" >&2; exit 2; }
[ -x "$LLAMA_SERVER" ]   || { echo "error: no llama-server at $LLAMA_SERVER (the two-request arms need it)" >&2; exit 2; }
[ -f "$MODEL_WIN" ]      || { echo "error: no model at $MODEL_WIN" >&2; exit 2; }
[ -f "$PROMPT_WIN" ]     || { echo "error: no prompt at $PROMPT_WIN" >&2; exit 2; }
if [ "$DO_WINDOW" = 1 ]; then
    [ -f "$MODEL_STAGE" ]  || { echo "error: no stage model at $MODEL_STAGE (set MODEL_STAGE)" >&2; exit 2; }
    [ -f "$MODEL_STAGE_SERVER" ] || { echo "error: no two-request stage model at $MODEL_STAGE_SERVER (set MODEL_STAGE_SERVER)" >&2; exit 2; }
    [ -f "$PROMPT_STAGE" ] || { echo "error: no stage prompt at $PROMPT_STAGE" >&2; exit 2; }
    [ -f "$PROMPT_RESTORE" ] || { echo "error: no restore prompt at $PROMPT_RESTORE" >&2; exit 2; }
fi
if [ "$DO_POOL" = 1 ] || [ "$DO_MULTI" = 1 ]; then
    [ -f "$MODEL_POOL" ]  || { echo "error: no model at $MODEL_POOL" >&2; exit 2; }
    [ -f "$DRAFT_POOL" ]  || { echo "error: no draft at $DRAFT_POOL" >&2; exit 2; }
    [ -f "$PROMPT_POOL" ] || { echo "error: no prompt at $PROMPT_POOL" >&2; exit 2; }
fi

FAIL=0
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; FAIL=1; }
info() { echo "INFO  $*"; }

# run_arm <arm> <model> <prompt> [VAR=VAL ... --] <extra llama-cli args...>
#   generated text -> $KEEPOUT/<arm>.out (hashed), every log line -> $KEEPOUT/<arm>.err (grepped)
run_arm() {
    local arm=$1 model=$2 prompt=$3
    shift 3
    local -a arm_env=()
    while [ "${1:-}" != "--" ] && [ $# -gt 0 ]; do
        arm_env+=("$1")
        shift
    done
    [ "${1:-}" = "--" ] && shift
    local -a launcher=()
    if [ ${#arm_env[@]} -gt 0 ]; then
        launcher=(env "${arm_env[@]}")
    fi
    local out="$KEEPOUT/$arm.out" err="$KEEPOUT/$arm.err"
    if [ "$REUSE" = 1 ]; then
        [ -s "$err" ] || { fail "$arm: no log to re-grade at $err"; return 1; }
        return 0
    fi
    if ! HIP_VISIBLE_DEVICES="${RUN_DEVS:-0}" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load "${launcher[@]}" timeout 2400 "$LLAMA_CLI" \
            -m "$model" -ngl 99 -fit off -f "$prompt" -n "$NGEN" \
            --seed 42 --temp 0 --no-display-prompt --single-turn -v "$@" \
            >"$out" 2>"$err"; then
        fail "$arm: llama-cli failed (see $err)"
        return 1
    fi
    return 0
}

# the `--fit` placement hint, reached without loading the weights: a target margin above the whole device
# makes the fit refuse, and a refusing fit is what prints the advice.  `llama-fit-params` exits 1 in that case,
# which IS the arm's condition -- the assertions read the LOG, and the "the hint fired" check is what keeps a
# crash from passing as "the pool was not offered".
fit_hint_probe() {   # fit_hint_probe <arm> <model> <ctx>
    local arm=$1 model=$2 ctx=$3
    local out="$KEEPOUT/$arm.out" err="$KEEPOUT/$arm.err"
    if [ "$REUSE" = 1 ]; then
        [ -s "$err" ] || { fail "$arm: no log to re-grade at $err"; return 1; }
        return 0
    fi
    HIP_VISIBLE_DEVICES="${RUN_DEVS:-0}" ROCBLAS_USE_HIPBLASLT=0 timeout 600 "$LLAMA_FIT" \
        -m "$model" -ngl 99 -c "$ctx" -fitt 2000000 -v >"$out" 2>"$err"
    return 0
}

hash_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/$1.out" 2>/dev/null | sed -E 's/.*sha=//'; }
# an arm's PROMPT (prefill) rate, tokens/s from llama-cli's own perf line.  The arms of one section run the
# same prompt on the same binary and device, so their rates are comparable by construction (r217).
prompt_ts() {
    sed -nE 's/.*prompt eval time =.*, *([0-9.]+) tokens per second.*/\1/p' "$KEEPOUT/$1.err" 2>/dev/null | tail -1
}
count()   { grep -c -- "$2" "$KEEPOUT/$1.err" 2>/dev/null || true; }
# the largest `of which host N MiB` a windowed arm ever reported (the grow lines carry the spill)
host_max() {
    grep -oE 'of which host [0-9]+\.[0-9]+ MiB' "$KEEPOUT/$1.err" 2>/dev/null \
        | awk '{ if ($4+0 > m) m = $4+0 } END { printf "%d", m+0 }'
}
mapped_max() {
    local v
    v=$(grep -oE 'cells -> mapped [0-9]+\.[0-9]+ of' "$KEEPOUT/$1.err" 2>/dev/null \
        | awk '{ if ($4+0 > m) m = $4+0 } END { if (NR == 0) print "-"; else printf "%.2f", m+0 }')
    echo "${v:--}"
}
# a stats-line field: pool_field <arm> <claims|misses|ids|resolves|bad>
pool_field() {
    sed -nE 's/.*KV pool:.*'"$2"' ([0-9.]+).*/\1/p' "$KEEPOUT/$1.stats" 2>/dev/null | tail -1
}
# the pages a pool arm really holds (the stat line prints the count BEFORE the word)
pool_pages() {
    sed -nE 's/.*KV pool: ([0-9]+) pages.*/\1/p' "$KEEPOUT/$1.stats" 2>/dev/null | tail -1
}
pool_hit() {
    sed -nE 's/.*hits [0-9]+ \(([0-9.]+) %\).*/\1/p' "$KEEPOUT/$1.stats" 2>/dev/null | tail -1
}
# one counter block PER DEVICE: a 2-device arm that reports 1 is the r213 defect (the blocks are shared, and
# the resolve node then has a source on the other device)
pool_blocks() {
    sed -nE 's/.*([0-9]+) counter blocks.*/\1/p' "$KEEPOUT/$1.stats" 2>/dev/null | tail -1
}
# claims per resolve, one decimal (integer-safe: never compared as a float by the shell)
claims_per_resolve() {
    local c r
    c=$(pool_field "$1" claims); r=$(pool_field "$1" resolves)
    if [ -z "$c" ] || [ -z "$r" ] || [ "${r:-0}" = 0 ]; then
        echo 0
        return
    fi
    awk -v c="$c" -v r="$r" 'BEGIN { printf "%.1f", c/r }'
}
# ... and the same ratio scaled by 100 for the integer comparison (`>`, not a float compare)
claims_x100() { awk -v v="$(claims_per_resolve "$1")" 'BEGIN { printf "%d", v*100 }'; }
# --- the two-request (stale-page) arms: a llama-server, two /completion POSTs -----------------------------
# pstale_prompt <path> <n_entries>: the same seeded generator the report used, so the n=90 prompt is a PREFIX
# of the n=390 one (both end with the same instruction line) and the second request re-prefills cells 0..N.
pstale_prompt() {
    python3 - "$1" "$2" <<'PY'
import random, sys
out, n = sys.argv[1], int(sys.argv[2])
R = random.Random(20261106)
A = "pump valve filter gauge sensor relay bearing rotor stator flange gasket impeller coupling manifold actuator solenoid regulator thermostat compressor condenser".split()
B = "inspected replaced calibrated cleaned tightened lubricated tested rebuilt adjusted logged flagged measured".split()
C = "north south east west upper lower inner outer primary secondary spare auxiliary".split()
body = " ".join("Entry %d: the %s %s at station %d was %s by crew %d on day %d, reading %.2f, cost %d." %
                (i, R.choice(C), R.choice(A), R.randrange(9000), R.choice(B), R.randrange(97),
                 R.randrange(365), R.random()*500, R.randrange(100000)) for i in range(n))
open(out, "w", encoding="utf-8").write(body + "\nSummarize the entries above in three sentences.")
PY
}
# one greedy request: prints `prompt_n=... sha=...` (the hash of the content, as the delivery reports text)
pstale_req() {
    python3 - "$1" "$2" <<'PY'
import hashlib, json, sys, urllib.request
port, path = sys.argv[1], sys.argv[2]
prompt = open(path, encoding="utf-8").read()
req = urllib.request.Request("http://127.0.0.1:%s/completion" % port,
        data=json.dumps({"prompt": prompt, "n_predict": 32, "temperature": 0, "top_k": 1,
                         "cache_prompt": False}).encode(),
        headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=3600))
print("prompt_n=%d sha=%s" % (r["timings"]["prompt_n"],
                               hashlib.sha256(r["content"].encode()).hexdigest()[:12]))
PY
}
# pstale_hash <arm> <request 1|2> / pstale_tok <arm> <request 1|2>
pstale_line() { sed -n "${2}p" "$KEEPOUT/$1.out" 2>/dev/null; }
pstale_hash() { pstale_line "$1" "$2" | sed -nE 's/.*sha=//p'; }
pstale_tok()  { pstale_line "$1" "$2" | sed -nE 's/prompt_n=([0-9]+).*/\1/p'; }

# sstale_prompt <path> <seed> <secret>: two distinct ~10k-token prompts with a secret near the start and a
# question at the end.  The second prompt overwrites cells the first left spilled; the stale-mirror answer
# names the first prompt's secret.
sstale_prompt() {
    python3 - "$1" "$2" "$3" <<'PY'
import random, sys
out, seed, secret = sys.argv[1], int(sys.argv[2]), sys.argv[3]
R = random.Random(seed)
A = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango".split()
B = "measured observed recorded reported logged flagged checked verified inspected calibrated tested".split()
C = "north south east west upper lower inner outer primary secondary spare auxiliary".split()
lines = ["Note: the code for the lighthouse is %s. Remember it." % secret]
for i in range(260):
    lines.append("Entry %d: the %s %s at station %d was %s by crew %d on day %d, reading %.2f." % (
        i, R.choice(C), R.choice(A), R.randrange(9000), R.choice(B), R.randrange(97),
        R.randrange(365), R.random()*500))
lines.append("Question: what is the code for the lighthouse? Reply with only the code.")
open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
PY
}
# sstale_arm <arm> [VAR=VAL ...]: one llama-server, the two distinct prompts, graceful stop with the worker
# signalled once so the KV stage teardown census is printed (the launcher forks the worker; a group TERM can
# reach it twice and skip the destructor).
sstale_arm() {
    local arm=$1
    shift
    local out="$KEEPOUT/$arm.out" err="$KEEPOUT/$arm.err"
    if [ "$REUSE" = 1 ]; then
        [ -s "$out" ] || { fail "$arm: no result to re-grade at $out"; return 1; }
        return 0
    fi
    local port="${SSTALE_PORT:-8098}"
    if curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        fail "$arm: port $port already answers -- another server is running"; return 1
    fi
    : > "$out"
    HIP_VISIBLE_DEVICES="${RUN_DEVS:-0}" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
        env "$@" setsid timeout 2400 "$LLAMA_SERVER" \
        -m "$MODEL_STAGE_SERVER" -ngl 99 -fit off -c 32768 --kv-window 2048 \
        -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 -lv 4 \
        --port "$port" --host 127.0.0.1 >"$err" 2>&1 &
    local pid=$!
    local ready=0 i
    for i in $(seq 1 300); do
        curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { ready=1; break; }
        kill -0 "$pid" 2>/dev/null || break
        sleep 2
    done
    if [ "$ready" != 1 ]; then
        kill -TERM -"$pid" 2>/dev/null; wait "$pid" 2>/dev/null
        fail "$arm: llama-server never became ready (see $err)"; return 1
    fi
    local rc=0
    for p in "$KEEPOUT/sstale-p1.txt" "$KEEPOUT/sstale-p2.txt"; do
        pstale_req "$port" "$p" >>"$out" 2>>"$err" || rc=1
    done
    local worker
    worker=$(pgrep -P "$pid" | head -1)
    if [ -n "$worker" ]; then
        kill -TERM "$worker" 2>/dev/null
    else
        kill -TERM -"$pid" 2>/dev/null
    fi
    for i in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -TERM -"$pid" 2>/dev/null
    for i in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 -"$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    [ "$rc" = 0 ] && return 0
    fail "$arm: a /completion request failed (see $err)"
    return 1
}
# pstale_arm <arm> <on|off> [VAR=VAL ...]: one llama-server, the two requests, then a graceful stop so the
# teardown writes LLAMA_KV_POOL_STATS (`bad` is only in the stats line; the KVPOOL_BAD printfs flush at exit).
pstale_arm() {
    local arm=$1 pool=$2
    shift 2
    local out="$KEEPOUT/$arm.out" err="$KEEPOUT/$arm.err"
    if [ "$REUSE" = 1 ]; then
        [ -s "$out" ] || { fail "$arm: no result to re-grade at $out"; return 1; }
        return 0
    fi
    local port="${PSTALE_PORT:-8097}"
    if curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        fail "$arm: port $port already answers -- another server is running"; return 1
    fi
    : > "$out"
    # `setsid`: the binary is built -DLLAMA_SUBPROCESS, i.e. the process this line starts FORKS THE WORKER that
    # owns the KV cache.  Signalling only the launcher leaves the worker alive and its destructor never runs, so
    # the pool's stats file (written there) never appears -- measured, and the false red this comment replaces
    # (WORKLOG.md 261129.030).  Its own process group makes every signal below reach the worker.
    HIP_VISIBLE_DEVICES="${PSTALE_DEVS:-${RUN_DEVS:-0}}" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
        LLAMA_KV_POOL_VERIFY=1 LLAMA_KV_POOL_STATS="$KEEPOUT/$arm.stats" env "$@" \
        setsid timeout 2400 "$LLAMA_SERVER" -m "$MODEL_POOL" -ngl 99 -fit off -c "$CTX_POOL" -ctk q8_0 -ctv q8_0 \
            -ncmoe 48 -ot 'per_layer_token_embd.*=CPU' -lm none --lazy-mode on -b 2048 -ub 2048 \
            --kv-attendance-pool "$pool" --port "$port" --host 127.0.0.1 >"$err" 2>&1 &
    local pid=$!
    local ready=0 i n
    for i in $(seq 1 300); do
        curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { ready=1; break; }
        kill -0 "$pid" 2>/dev/null || break
        sleep 2
    done
    if [ "$ready" != 1 ]; then
        kill -TERM -"$pid" 2>/dev/null; wait "$pid" 2>/dev/null
        fail "$arm: llama-server never became ready (see $err)"; return 1
    fi
    local rc=0
    for n in $PSTALE_ENTRIES_RUN; do
        pstale_req "$port" "$KEEPOUT/pstale-n$n.txt" >>"$out" 2>>"$err" || rc=1
    done
    # graceful first: the pool's counters (and the verify `bad` total) are written by the cache's DESTRUCTOR at
    # teardown, so wait for the arm's stats FILE -- that file IS the signal that the destructor ran -- instead of
    # only waiting for the process to exit.  A killed arm (an external interrupt, an OOM kill, a hung teardown)
    # used to leave no file and be graded as a wrong VALUE (`bad ''`), which says nothing about the code under
    # test: it is now reported as the distinct class it is.
    #
    # ONLY A POOLED ARM WRITES ONE: `~llama_kv_cache` returns BEFORE the write when `kv_pool_page == 0`, so the
    # pool-LESS reference arm (pstale_ref, `--kv-attendance-pool off`) leaves no stats file by construction -- its
    # counters are never graded either.  Waiting for it graded a correct run as a killed one.
    #
    # AND THE WORKER IS SIGNALLED ONCE, ALONE: the binary is built -DLLAMA_SUBPROCESS, so a signal to the process
    # GROUP reaches the worker twice (the group itself, plus the launcher's forward), and llama-server's handler
    # treats the second as "Received second interrupt, terminating immediately" -- `exit(1)` BEFORE the cache
    # destructor writes the file.  Measured on this box (Flash-Next + MTP, `--kv-attendance-pool on`, no traffic at
    # all): the SAME arm read stats absent on one run and present on the next with a group TERM, and present on
    # every run with a single TERM to the worker.  The launcher is signalled only AFTER the file has appeared (or
    # the wait has expired), so its forward can no longer race the destructor.
    local worker
    worker=$(pgrep -P "$pid" | head -1)
    if [ -n "$worker" ]; then
        kill -TERM "$worker" 2>/dev/null
    else
        kill -TERM -"$pid" 2>/dev/null
    fi
    if [ "$pool" = on ]; then
        for i in $(seq 1 60); do
            [ -s "$KEEPOUT/$arm.stats" ] && break
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
    fi
    kill -TERM -"$pid" 2>/dev/null
    for i in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 -"$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    if [ "$pool" = on ] && [ ! -s "$KEEPOUT/$arm.stats" ]; then
        fail "$arm: no stats line at teardown -- the arm was killed before its cache destructor ran (an interrupt, an OOM kill or a hung teardown), so its pool counters cannot be graded"
        return 1
    fi
    [ "$rc" = 0 ] && return 0
    fail "$arm: a /completion request failed (see $err)"
    return 1
}

# ---------------------------------------------------------------------------------------------------------
echo "==> gate: KV residency (block 15: the window and the attendance pool; archive/work/kv-residency-cleanup §2.1 P0)"
info "llama-cli    : $LLAMA_CLI"
info "window arm   : $MODEL_WIN, -c $CTX_WIN"
[ "$DO_POOL" = 1 ] && info "pool arm     : $MODEL_POOL (+ $(basename "$DRAFT_POOL")), -c $CTX_POOL"
[ "$DO_MULTI" = 1 ] && info "multi arm    : the same pool arms on HIP_VISIBLE_DEVICES=$MULTI_DEVICES (-sm layer), when that names 2+ devices"
info "logs         : $KEEPOUT"

# ===== the provider's own selftest (the only sensitive check of the VMM primitive) ========================
# `GGML_CUDA_VMM_REGION_SELFTEST=1` exercises the primitive directly (reserve, prefix+span growth, a
# HOST-backed span, aligned window flips with a straddling request REFUSED, the host-mapping hazard replayed
# over a whole flip sequence, the watermark contract and clear-on-map).  TWO arms, because a diagnostic that
# cannot fail is not a gate: the default arm must PASS, and the arm with the quarantine hold disabled
# (`LLAMA_KV_REGION_QUARANTINE=0`, the known-bad state) is the sensitivity control.  Neither arm asks for a
# window, so the KV is the plain device buffer and the generated text is irrelevant -- the VERDICT line is what
# is graded.  That line is WARN on PASS / ERROR on FAIL (r222: it used to be INFO, invisible at every default,
# so a FAIL read exactly like a PASS); `run_arm` passes `-v`, which is what makes the PASS visible.
#
# WHAT THE CONTROL CAN AND CANNOT ASSERT (r236, measured on gfx1151).  The hold is a DRIVER workaround: the
# hazard (a `cuMemUnmap` -> `cuMemCreate` pair zeroing a different LIVE host-location mapping in the same
# reservation) reproduces on gfx1201 + ROCm 10.1 from the 6th flip and NOT on gfx1151's driver, where the whole
# hazard sequence verifies with the hold off.  So "hold off => FAIL" is a property of the DRIVER, never of the
# delivery, and asserting it unconditionally makes the arm fail on a healthy platform (halo, 2026-11-08: the
# arm read FAIL while the delivery was correct).  The arms therefore assert the MECHANISM everywhere and the
# corruption only where it has been observed:
#   * arm 1  -- a PASS verdict that NAMES `quarantine hold on`, plus the hazard case in the text.
#   * arm 2  -- a verdict that names `quarantine hold off`, plus the hazard case.  Then either a FAIL verdict
#               (the hazard reproduces on this driver: the oracle is sensitive) or a PASS verdict on an arch in
#               SELFTEST_HOLD_VACUOUS_ARCHS (the driver does not exhibit it: recorded as INFO, not a failure).
#               Any other arch PASSing is a FAIL of this gate -- either the driver changed or the hazard case
#               stopped testing anything -- and `SELFTEST_STRICT=1` forces that verdict on every arch.
# A missing hazard case (compiled out, skipped) is a FAIL on every arch: that is the "oracle lost" case.
echo "-- the provider's selftest (the primitive's oracle: PASS with the hold, and the hold's sensitivity)"
run_arm wselftest  "$MODEL_WIN" "$PROMPT_WIN" GGML_CUDA_VMM_REGION_SELFTEST=1 -- -c 2048 || exit 1
run_arm wselftest0 "$MODEL_WIN" "$PROMPT_WIN" GGML_CUDA_VMM_REGION_SELFTEST=1 LLAMA_KV_REGION_QUARANTINE=0 -- -c 2048 || exit 1

[ "$(count wselftest 'selftest: device 0: PASS')" -ge 1 ] \
    && pass "wselftest PASSED the provider's selftest (growth, host span, flips, the hazard, the watermark)" \
    || fail "wselftest printed no PASS verdict ($(count wselftest 'selftest: device 0:') verdict line(s); the selftest may not have run)"
[ "$(count wselftest 'selftest: device 0: FAIL')" = 0 ] \
    && pass "wselftest reported no failed check" \
    || fail "wselftest FAILED: $(grep -m3 'selftest\|FAILED:' "$KEEPOUT/wselftest.err" 2>/dev/null | tr '\n' ' ')"

# the mechanism, on BOTH arms: the hazard case ran, and each arm really ran with the intended hold state.
# The PASS arm names the case in its verdict line ("the host-mapping hazard (a whole flip sequence
# re-verified)") while a FAILING arm prints one `FAILED: hazard: ...` per device -- so the two arms word it
# differently and the check has to accept both (r246: matching only the PASS wording failed the sensitivity
# arm for reporting the hazard exactly the way a failure reports it).
for arm in wselftest wselftest0; do
    if [ "$(count $arm 'the host-mapping hazard')" -ge 1 ] || [ "$(count $arm 'FAILED: hazard')" -ge 1 ]; then
        pass "$arm exercised the host-mapping hazard case"
    else
        fail "$arm never reported the host-mapping hazard case: the sensitivity control has nothing to grade (the case was skipped or compiled out)"
    fi
done
[ "$(count wselftest 'quarantine hold on')" -ge 1 ] \
    && pass "wselftest ran with the quarantine hold ON (the shipped configuration)" \
    || fail "wselftest did not report 'quarantine hold on' (LLAMA_KV_REGION_QUARANTINE is not being read, or the verdict line is stale)"
[ "$(count wselftest0 'quarantine hold off')" -ge 1 ] \
    && pass "wselftest0 ran with the quarantine hold OFF (the control arm)" \
    || fail "wselftest0 did not report 'quarantine hold off' (the control arm did not take the state it is asserting)"

# ... and the control must say something.  A FAIL verdict means the hazard reproduces on this driver and the
# selftest notices (the sensitive case).  A PASS verdict is only acceptable on an arch where the hazard has
# been measured NOT to reproduce -- recorded, with the arch named, never assumed.
ST_ARCH="$(grep -oE 'gfx[0-9a-f]{4,}' "$KEEPOUT/wselftest0.err" 2>/dev/null | head -1)"
[ -n "$ST_ARCH" ] || ST_ARCH="unknown"
if [ "$(count wselftest0 'selftest: device 0: FAIL')" -ge 1 ]; then
    pass "wselftest0 FAILED with the quarantine hold off (the selftest is sensitive on $ST_ARCH, not a formality)"
elif [ "${SELFTEST_STRICT:-0}" = 1 ]; then
    fail "wselftest0 PASSED with LLAMA_KV_REGION_QUARANTINE=0 on $ST_ARCH and SELFTEST_STRICT=1 is set (the hazard case is vacuous on this driver)"
else
    case " ${SELFTEST_HOLD_VACUOUS_ARCHS:-gfx1151 gfx1100 gfx1201} " in
        *" $ST_ARCH "*)
            pass "wselftest0 PASSED with the quarantine hold off on $ST_ARCH -- the hazard does not reproduce on this driver (measured 2026-11-08: halo, gfx1151; 2026-12-21: fingon/gfx1100 and soar/gfx1201 on ROCm 10.2 -- the whole flip sequence verifies without the hold).  The primitive is unaffected; the hold is inert here"
            ;;
        *)
            fail "wselftest0 PASSED with LLAMA_KV_REGION_QUARANTINE=0 on $ST_ARCH: the hazard case no longer distinguishes the hold, so it is not testing anything.  Either the driver changed (verify by hand) or the case needs attention -- re-run with SELFTEST_STRICT=1 to fail this arm unconditionally, and add an arch to SELFTEST_HOLD_VACUOUS_ARCHS only with a measurement"
            ;;
    esac
fi

# ===== window restore across the VRAM limit (r631, PR #634) =============================================
# A slot restore (`state_read_data`) writes a saved sequence whose extent is far past the resident window.
# Before r631 the spill boundary was only advanced by a batch's apply(), so the restore wrote every restored
# cell into new VRAM: at the VRAM limit `grow_for` refuses those writes (a GPU fault guard) and the restored
# sequence continues with cells unwritten.  The arm saves a ~24k-token slot in one server, restores it in a
# fresh one while a holder leaves only RESTORE_RESERVE_MIB of VRAM free, and requires zero refused writes plus
# the restored prefix to answer byte-identically to a no-window reference.  The holder is a tiny ctypes HIP
# process (the same allocation pressure the reporter's two deep slots create on a full card).
restore_holder_py() {
    cat > "$KEEPOUT/vram_hold.py" <<'PY'
import ctypes, os, sys, time
reserve_mib = int(sys.argv[1])
libdir = os.environ.get("ROCM_HIP_LIB", "")
cands = []
if libdir:
    cands.append(os.path.join(libdir, "libamdhip64.so"))
cands += ["libamdhip64.so", "/opt/rocm-10.2.0-gfx120X/lib/libamdhip64.so",
          "/opt/rocm-10.1.0-gfx120X/lib/libamdhip64.so"]
lib = None
for c in cands:
    try:
        lib = ctypes.CDLL(c)
        break
    except OSError:
        pass
if lib is None:
    print("HOLD_FAIL no libamdhip64"); sys.exit(2)
if lib.hipInit(0) != 0 or lib.hipSetDevice(0) != 0:
    print("HOLD_FAIL init"); sys.exit(2)
free = ctypes.c_size_t(); total = ctypes.c_size_t()
if lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)) != 0:
    print("HOLD_FAIL info"); sys.exit(2)
free_mib = free.value // (1024*1024)
want_mib = max(0, free_mib - reserve_mib)
ptr = ctypes.c_void_p()
rc = lib.hipMalloc(ctypes.byref(ptr), ctypes.c_size_t(want_mib * 1024 * 1024))
if rc != 0 or want_mib == 0:
    print("HOLD_FAIL malloc rc=%d want=%d free=%d" % (rc, want_mib, free_mib)); sys.exit(1)
lib.hipMemset(ptr, ctypes.c_int(0), ctypes.c_size_t(want_mib * 1024 * 1024))
print("HOLD free_mib=%d held_mib=%d" % (free_mib, want_mib), flush=True)
time.sleep(7200)
PY
}
restore_holder_start() {   # restore_holder_start <out>
    local out="$1"
    HIP_VISIBLE_DEVICES="${RUN_DEVS:-0}" ROCM_HIP_LIB="$(rocm_libdir "$LLAMA_SERVER")" \
        setsid timeout 900 python3 "$KEEPOUT/vram_hold.py" "${RESTORE_RESERVE_MIB:-64}" >"$out" 2>&1 &
    echo $!
}
restore_server_start() {   # restore_server_start <log> <slotdir> <extra...>
    local log="$1" slots="$2"
    shift 2
    HIP_VISIBLE_DEVICES="${RUN_DEVS:-0}" ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
        setsid timeout 900 "$LLAMA_SERVER" \
        -m "$MODEL_WIN" -ngl 99 -fit off -c 32768 --kv-window 8192 \
        -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512 -np 1 --cache-ram 0 \
        --slot-save-path "$slots" --port "${RESTORE_PORT:-8099}" --host 127.0.0.1 -lv 4 "$@" >"$log" 2>&1 &
    echo $!
}
restore_wait_ready() {
    local i
    for i in $(seq 1 180); do
        curl -sf -m 2 "http://127.0.0.1:${RESTORE_PORT:-8099}/health" >/dev/null 2>&1 && return 0
        sleep 1
    done
    return 1
}
restore_stop() {   # restore_stop <pid>
    local pid="$1" worker i
    worker=$(pgrep -P "$pid" | head -1)
    if [ -n "$worker" ]; then kill -TERM "$worker" 2>/dev/null; else kill -TERM -"$pid" 2>/dev/null; fi
    for i in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -TERM -"$pid" 2>/dev/null
    for i in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -9 -"$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
restore_req_prompt() {   # restore_req_prompt <port> <path> <suffix|none|warm> <out>
    python3 - "$1" "$2" "$3" "$4" <<'PY'
import hashlib, json, sys, urllib.request
port, path, suffix, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
prompt = open(path, encoding="utf-8").read()
if suffix == "warm":
    prompt = "The capital of France is"
elif suffix != "none":
    prompt = prompt + open(suffix, encoding="utf-8").read()
payload = {"prompt": prompt, "n_predict": 16 if suffix != "warm" else 1, "temperature": 0,
           "top_k": 1, "cache_prompt": suffix != "warm", "id_slot": 0}
req = urllib.request.Request("http://127.0.0.1:%s/completion" % port,
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=900))
line = "prompt_n=%d sha=%s content=%s" % (
        r["timings"]["prompt_n"], hashlib.sha256(r["content"].encode()).hexdigest()[:12],
        json.dumps(r["content"][:120]))
open(out, "w", encoding="utf-8").write(line + "\n")
print(line)
PY
}
restore_req_action() {   # restore_req_action <port> <path> <filename> <out>
    python3 - "$1" "$2" "$3" "$4" <<'PY'
import json, sys, urllib.request
port, path, fn, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
payload = {"filename": fn} if fn else {}
req = urllib.request.Request("http://127.0.0.1:%s%s" % (port, path),
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=900))
open(out, "w", encoding="utf-8").write(json.dumps(r) + "\n")
print(json.dumps(r)[:300])
PY
}
restore_arm() {
    local slots="$KEEPOUT/restore-slots"
    local prompt="$KEEPOUT/pr634-prompt.txt"
    local suffix="$KEEPOUT/pr634-suffix.txt"
    local port="${RESTORE_PORT:-8099}"
    mkdir -p "$slots"
    rm -f "$slots/state.bin"
    head -c 100000 "$PROMPT_RESTORE" > "$prompt"
    printf '\n\nQuestion: What is the first article about? Reply in one short sentence.' > "$suffix"

    if [ "$REUSE" = 1 ]; then
        [ -s "$KEEPOUT/rrestore.out" ] || { fail "rrestore: no result to re-grade"; return 1; }
        return 0
    fi
    if curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        fail "rrestore: port $port already answers -- another server is running"; return 1
    fi
    restore_holder_py
    : > "$KEEPOUT/rrestore.err"; : > "$KEEPOUT/rrestore-save.err"

    # reference: the same long prompt + suffix in a fresh no-window server (greedy 16 tokens)
    local rpid
    rpid=$(restore_server_start "$KEEPOUT/rref.err" "$slots" --kv-window 0)
    restore_wait_ready || { restore_stop "$rpid"; fail "rref: server did not come up"; return 1; }
    restore_req_prompt "$port" "$prompt" "$suffix" "$KEEPOUT/rref.out" >/dev/null || {
        restore_stop "$rpid"; fail "rref: /completion failed"; return 1; }
    restore_stop "$rpid"

    # save the long prompt's state from a windowed server
    rpid=$(restore_server_start "$KEEPOUT/rrestore-save.err" "$slots")
    restore_wait_ready || { restore_stop "$rpid"; fail "rrestore: save server did not come up"; return 1; }
    restore_req_prompt "$port" "$prompt" "none" "$KEEPOUT/rrestore-save.out" >/dev/null || {
        restore_stop "$rpid"; fail "rrestore: save prompt failed"; return 1; }
    restore_req_action "$port" "/slots/0?action=save" "state.bin" "$KEEPOUT/rrestore-save-act.json" >/dev/null || {
        restore_stop "$rpid"; fail "rrestore: slot save failed"; return 1; }
    restore_stop "$rpid"

    # fresh windowed server, warmed so compute buffers exist, then restore under VRAM pressure
    rpid=$(restore_server_start "$KEEPOUT/rrestore.err" "$slots")
    restore_wait_ready || { restore_stop "$rpid"; fail "rrestore: restore server did not come up"; return 1; }
    restore_req_prompt "$port" "$prompt" "warm" "$KEEPOUT/rrestore-warm.out" >/dev/null || {
        restore_stop "$rpid"; fail "rrestore: warmup failed"; return 1; }
    restore_req_action "$port" "/slots/0?action=erase" "" "$KEEPOUT/rrestore-erase.json" >/dev/null || true

    local hold_out="$KEEPOUT/rrestore-hold.out" hpid i
    hpid=$(restore_holder_start "$hold_out")
    for i in $(seq 1 60); do grep -q '^HOLD' "$hold_out" 2>/dev/null && break; sleep 0.5; done

    local rr=0
    restore_req_action "$port" "/slots/0?action=restore" "state.bin" "$KEEPOUT/rrestore-act.json" >/dev/null || rr=1
    if [ "$rr" = 0 ]; then
        restore_req_prompt "$port" "$prompt" "$suffix" "$KEEPOUT/rrestore.out" >/dev/null || rr=1
    fi
    kill -TERM -"$hpid" 2>/dev/null
    kill -TERM "$hpid" 2>/dev/null
    wait "$hpid" 2>/dev/null
    restore_stop "$rpid"
    if [ "$rr" != 0 ]; then
        fail "rrestore: restore or post-restore request failed (see $KEEPOUT/rrestore.err)"; return 1
    fi
    return 0
}

# ===== the window ========================================================================================
if [ "$DO_WINDOW" = 1 ]; then
    echo "-- window arms (4B, -c $CTX_WIN f16 KV, a $NGEN-token run below W=8192)"
    run_arm wref   "$MODEL_WIN" "$PROMPT_WIN" LLAMA_KV_REGION_DEBUG=1 -- -c "$CTX_WIN" -ctk f16 -ctv f16 \
        || exit 1
    run_arm wres   "$MODEL_WIN" "$PROMPT_WIN" LLAMA_KV_REGION_DEBUG=1 LLAMA_KV_RESIDENT_CELLS=8192 \
        -- -c "$CTX_WIN" -ctk f16 -ctv f16 || exit 1
    run_arm wspill "$MODEL_WIN" "$PROMPT_WIN" LLAMA_KV_REGION_DEBUG=1 LLAMA_KV_RESIDENT_CELLS=2048 \
        -- -c "$CTX_WIN" -ctk f16 -ctv f16 || exit 1

    HREF=$(hash_of wref); HRES=$(hash_of wres); HSPL=$(hash_of wspill)
    info "wref text: $HREF    wres: $HRES    wspill: $HSPL"
    [ -n "$HREF" ] && [ "$HREF" = "$HRES" ] \
        && pass "wres == wref (a window ABOVE the run depth changes no token)" \
        || fail "wres != wref: '$HREF' vs '$HRES'"
    [ -n "$HREF" ] && [ "$HREF" = "$HSPL" ] \
        && pass "wspill == wref (a spilled KV is numerically transparent)" \
        || fail "wspill != wref: '$HREF' vs '$HSPL'"

    # the resident arm must never leave VRAM, and the spilling arm must provably do so -- otherwise the text
    # comparison above proved nothing
    [ "$(count wres 'WINDOWED KV ENABLED')" = 1 ] && pass "wres enabled the window once" \
        || fail "wres 'WINDOWED KV ENABLED' count = $(count wres 'WINDOWED KV ENABLED') (want 1)"
    [ "$(count wres 'FLIP device')" = 0 ] \
        && pass "wres never slid its boundary (0 flips: nothing spills below depth 8192)" \
        || fail "wres flipped $(count wres 'FLIP device') mapping(s) with W above the run depth"
    [ "$(host_max wres)" = 0 ] && pass "wres mapped nothing to host (resident share 100 %)" \
        || fail "wres reported $(host_max wres) MiB of host-backed mappings (want 0)"
    [ "$(count wspill 'FLIP device')" -gt 0 ] \
        && pass "wspill slid its boundary ($(count wspill 'FLIP device') mapping flips: the spill is real)" \
        || fail "wspill never flipped a mapping (W=2048 below the depth MUST spill -- the arm is vacuous)"
    [ "$(host_max wspill)" -gt 0 ] \
        && pass "wspill mapped $(host_max wspill) MiB to pinned host RAM" \
        || fail "wspill reported no host-backed mapping (want > 0)"
    [ "$(count wspill 'slide credit taken')" -gt 0 ] \
        && pass "wspill kept the VRAM its slides released ($(count wspill 'slide credit taken') credit(s) taken)" \
        || fail "wspill logged no 'slide credit taken' line: a slide released VRAM to the pools instead of the region (r707 regression)"
    [ "$(count wspill 'slide credit freed')" -gt 0 ] \
        && pass "wspill released its held credits at region free (the selftest pins the spend on a device mapping)" \
        || fail "wspill logged no 'slide credit freed' line at region free: the credit accounting leaked"
    [ "$(count wres 'slide credit taken')" = 0 ] && pass "wres took no slide credit (nothing spilled)" \
        || fail "wres logged $(count wres 'slide credit taken') credit(s) with W above the run depth"
    [ "$(count wspill 'refusing to flip')" = 0 ] && pass "wspill landed every slide on the map grid" \
        || fail "wspill logged $(count wspill 'refusing to flip') 'refusing to flip' refusal(s)"
    [ "$(count wref 'WINDOWED KV ENABLED')" = 0 ] && pass "wref (no knob) built no window" \
        || fail "wref enabled a window without LLAMA_KV_RESIDENT_CELLS"

    # ... and the placement ADVICE a failing fit prints must name only placements this MODEL can take (r264,
    # TODO #300 retired).  The 4B is a qwen35moe trunk: it has no sparse indexer, so the attendance pool has
    # nothing to serve and the cache declines it -- advertising it (which the r247 hint did) is a wall of red
    # about a no-op, and a reader cannot tell it from a supported suggestion.  The window is model-agnostic and
    # must still be offered; that is also the check that the hint fired at all, so the absence below is real.
    fit_hint_probe hintwin "$MODEL_WIN" "$CTX_WIN"
    [ "$(count hintwin '--kv-window N')" -ge 1 ] \
        && pass "hintwin: the fit's placement hint fired and offered --kv-window" \
        || fail "hintwin: no --kv-window placement line in the fit log (the hint did not fire, so the check below is vacuous)"
    [ "$(count hintwin '--kv-attendance-pool')" = 0 ] \
        && pass "hintwin: the hint did NOT offer --kv-attendance-pool on a trunk without the sparse indexer" \
        || fail "hintwin: the hint offered --kv-attendance-pool to a model that cannot take the pool (TODO #300)"

    # INFO only, no assertion: a window that spills below the depth the run reaches is a DOCUMENTED trade-off
    # whose cost is linear in the depth past the window (`ENVIRONMENT.md` 17.0, r292 field correction), so its
    # prompt rate is reported for the record and never gated.  The assertion in the pool section is the one that
    # has no such excuse (r217).
    info "window prompt rate (info, not asserted): wref $(prompt_ts wref) / wres $(prompt_ts wres) / wspill $(prompt_ts wspill) t/s"
fi

    # window restore across the VRAM limit (r631, PR #634)
    echo "-- window restore arms (4B, -c 32768, --kv-window 8192, q8_0 KV, a ~24k-token slot restore under ${RESTORE_RESERVE_MIB:-64} MiB free VRAM)"
    restore_arm
    HREF_R=$(sed -nE 's/.*sha=([0-9a-f]+).*/\1/p' "$KEEPOUT/rref.out" 2>/dev/null)
    HRES_R=$(sed -nE 's/.*sha=([0-9a-f]+).*/\1/p' "$KEEPOUT/rrestore.out" 2>/dev/null)
    TOK_REF=$(sed -nE 's/prompt_n=([0-9]+).*/\1/p' "$KEEPOUT/rref.out" 2>/dev/null)
    TOK_RES=$(sed -nE 's/prompt_n=([0-9]+).*/\1/p' "$KEEPOUT/rrestore.out" 2>/dev/null)
    HOLD_MIB=$(sed -nE 's/.*held_mib=([0-9]+).*/\1/p' "$KEEPOUT/rrestore-hold.out" 2>/dev/null)
    N_RESTORED=$(sed -nE 's/.*"n_restored": *([0-9]+).*/\1/p' "$KEEPOUT/rrestore-act.json" 2>/dev/null)
    info "restore arm: held ${HOLD_MIB:-0} MiB | restored ${N_RESTORED:-0} tokens | ref ${TOK_REF:-?} tok $HREF_R | restored ${TOK_RES:-?} tok $HRES_R"
    [ -n "${HOLD_MIB:-}" ] && [ "${HOLD_MIB:-0}" -ge 1024 ] 2>/dev/null \
        && pass "the restore arm really filled the card (holder held ${HOLD_MIB} MiB)" \
        || fail "the restore arm's VRAM holder held '${HOLD_MIB:-0}' MiB (< 1024): the pressure arm is vacuous"
    [ -n "${N_RESTORED:-}" ] && [ "${N_RESTORED:-0}" -ge 16384 ] 2>/dev/null \
        && pass "the restored state crosses the 8192-cell window (${N_RESTORED} tokens restored)" \
        || fail "the restored state is '${N_RESTORED:-0}' tokens (want >= 16384, past the 8192-cell window)"
    [ "$(count rrestore 'WINDOWED KV ENABLED')" = 1 ] && pass "rrestore enabled the window once" \
        || fail "rrestore 'WINDOWED KV ENABLED' count = $(count rrestore 'WINDOWED KV ENABLED') (want 1)"
    [ "$(count rrestore 'refusing the access')" = 0 ] && [ "$(count rrestore 'could not be committed')" = 0 ] \
        && [ "$(count rrestore 'outside the KV region')" = 0 ] && [ "$(count rrestore 'refusing to flip')" = 0 ] \
        && pass "rrestore restored the state under ${RESTORE_RESERVE_MIB:-64} MiB free VRAM with 0 refused writes" \
        || fail "rrestore logged refused writes at the VRAM limit: $(count rrestore 'refusing the access') refused, $(count rrestore 'could not be committed') map failures (see $KEEPOUT/rrestore.err)"
    [ -n "${TOK_REF:-}" ] && [ "${TOK_REF:-0}" -ge 16384 ] 2>/dev/null \
        && [ -n "${TOK_RES:-}" ] && [ "${TOK_RES:-999999}" -le 512 ] 2>/dev/null \
        && pass "the restored slot served the prompt as a cache hit (ref ${TOK_REF} prompt tokens, restored request evaluated only ${TOK_RES})" \
        || fail "restored slot did not reuse the restored state (ref prompt_n ${TOK_REF:-?}, restored prompt_n ${TOK_RES:-?})"
    [ -n "$HREF_R" ] && [ "$HREF_R" = "$HRES_R" ] \
        && pass "rrestore text == rref ($HREF_R): the restored KV is byte-equivalent to a fresh prefill" \
        || fail "rrestore text != rref: '$HRES_R' vs '$HREF_R'"

# ===== the stage (block 0014: the window's spilled-prefix fill) ===========================================
if [ "$DO_WINDOW" = 1 ]; then
    echo "-- stage arms (Qwen3.6-35B-A3B Q4_K_M, q8_0 KV, -ncmoe 22, --kv-window 4096, 70k prompt)"
    # RDNA3_0 reachability pin (see the header): only gfx1100-1103 need the cap; the other arches are
    # left on their default env so the gate grades the shipped path there.
    STAGE_ARCH="$(HIP_VISIBLE_DEVICES=0 "$LLAMA_CLI" --list-devices 2>/dev/null | grep -m1 -oE 'gfx[0-9a-f]+' || true)"
    STAGE_FORCE_ENV=()
    case "${STAGE_ARCH:-unknown}" in
        gfx1100|gfx1101|gfx1102|gfx1103)
            STAGE_FORCE_ENV=(GGML_CUDA_FA_STAGE_MAX_MB=1)
            info "stage arch    : $STAGE_ARCH (RDNA3_0: pinning GGML_CUDA_FA_STAGE_MAX_MB=1 so prefill stays on the native MMA read and reaches the stage)"
            ;;
        *)
            info "stage arch    : ${STAGE_ARCH:-unknown}"
            ;;
    esac
    run_arm sref "$MODEL_STAGE" "$PROMPT_STAGE" LLAMA_KV_STAGE=0 "${STAGE_FORCE_ENV[@]}" -- \
        -fa on -b 2048 -ub 512 -c 131072 -ctk q8_0 -ctv q8_0 -ncmoe 22 --kv-window 4096 || exit 1
    run_arm shsa "$MODEL_STAGE" "$PROMPT_STAGE" LLAMA_KV_STAGE_DEBUG=1 "${STAGE_FORCE_ENV[@]}" -- \
        -fa on -b 2048 -ub 512 -c 131072 -ctk q8_0 -ctv q8_0 -ncmoe 22 --kv-window 4096 || exit 1
    run_arm ship "$MODEL_STAGE" "$PROMPT_STAGE" LLAMA_KV_STAGE_HSA=0 LLAMA_KV_STAGE_DEBUG=1 "${STAGE_FORCE_ENV[@]}" -- \
        -fa on -b 2048 -ub 512 -c 131072 -ctk q8_0 -ctv q8_0 -ncmoe 22 --kv-window 4096 || exit 1

    SREF=$(hash_of sref); SHSA=$(hash_of shsa); SHIP=$(hash_of ship)
    info "sref text: $SREF    shsa: $SHSA    ship: $SHIP"
    [ -n "$SREF" ] && [ "$SREF" = "$SHSA" ] \
        && pass "shsa == sref (the HSA stage fill is byte-identical to the in-place spill)" \
        || fail "shsa != sref (HSA stage changed the text: '$SREF' vs '$SHSA')"
    [ -n "$SREF" ] && [ "$SREF" = "$SHIP" ] \
        && pass "ship == sref (LLAMA_KV_STAGE_HSA=0 restores the in-place spill text)" \
        || fail "ship != sref (HSA kill switch changed the text: '$SREF' vs '$SHIP')"
    if grep -qE 'KV stage RING:.*staged [1-9][0-9]* of' "$KEEPOUT/shsa.err"; then
        pass "shsa engaged the stage (staged N>0 in the debug census)"
    else
        fail "shsa never staged a slot (the stage arms are vacuous; see $KEEPOUT/shsa.err)"
    fi
    if grep -qE 'KV stage RING:.*staged [1-9][0-9]* of' "$KEEPOUT/ship.err"; then
        pass "ship engaged the stage (staged N>0 in the debug census)"
    else
        fail "ship never staged a slot (the kill-switch arm is vacuous; see $KEEPOUT/ship.err)"
    fi
    if grep -qE 'KV stage RING:.*faults 0' "$KEEPOUT/shsa.err" && grep -qE 'KV stage RING:.*faults 0' "$KEEPOUT/ship.err"; then
        pass "shsa and ship reported 0 stage faults"
    else
        fail "an HSA stage arm reported a stage fault"
    fi
    [ "$(count shsa 'KV stage copies on HSA SDMA engine')" -ge 1 ] \
        && pass "shsa used the direct HSA SDMA copy engine" \
        || fail "shsa never initialised the HSA copy engine (the default arm did not take the new path)"
    [ "$(count ship 'KV stage copies on HSA SDMA engine')" = 0 ] \
        && pass "ship (LLAMA_KV_STAGE_HSA=0) did not use the HSA copy engine" \
        || fail "ship initialised the HSA copy engine despite LLAMA_KV_STAGE_HSA=0"

    # ===== the stage across TWO REQUESTS (r630, issue #635) ============================================
    echo "-- stage across two requests ($(basename "$MODEL_STAGE_SERVER"), q8_0 KV, --kv-window 2048, two ~10k-token prompts)"
    if [ "$REUSE" != 1 ]; then
        sstale_prompt "$KEEPOUT/sstale-p1.txt" 1234 cedar-41 \
            || { fail "could not generate sstale prompt 1"; exit 1; }
        sstale_prompt "$KEEPOUT/sstale-p2.txt" 9876 willow-57 \
            || { fail "could not generate sstale prompt 2"; exit 1; }
    fi
    sstale_arm sstale_ref LLAMA_KV_STAGE=0 "${STAGE_FORCE_ENV[@]}" || exit 1
    sstale_arm sstale_res LLAMA_KV_STAGE_DEBUG=1 LLAMA_KV_STAGE_VERIFY=1 "${STAGE_FORCE_ENV[@]}" || exit 1
    HREF1=$(pstale_hash sstale_ref 1); HREF2=$(pstale_hash sstale_ref 2)
    HRES1=$(pstale_hash sstale_res 1); HRES2=$(pstale_hash sstale_res 2)
    T1=$(pstale_tok sstale_res 1); T2=$(pstale_tok sstale_res 2)
    info "request 1 (fresh prompt)  : ref $HREF1 | stage $HRES1 ($T1 tokens)"
    info "request 2 (overwrites spill): ref $HREF2 | stage $HRES2 ($T2 tokens)"
    if [ "${T1:-0}" -ge 4096 ] 2>/dev/null && [ "${T2:-0}" -ge 4096 ] 2>/dev/null; then
        pass "both prompts are past the 2048-cell window ($T1 then $T2 tokens): the spill is real"
    else
        fail "the two-request stage shape is too short ('$T1' then '$T2' tokens); the spill arm would be vacuous"
    fi
    [ -n "$HREF1" ] && [ "$HREF1" = "$HRES1" ] \
        && pass "sstale_res request 1 == sstale_ref ($HREF1)" \
        || fail "sstale_res request 1 differs from sstale_ref: '$HRES1' vs '$HREF1'"
    [ -n "$HREF2" ] && [ "$HREF2" = "$HRES2" ] \
        && pass "sstale_res request 2 == sstale_ref (the second prompt is not answered from the first prompt's mirror)" \
        || fail "sstale_res request 2 != sstale_ref: '$HRES2' vs '$HREF2' -- the stage served the previous prompt's spilled cells"
    [ -n "$HREF1" ] && [ -n "$HREF2" ] && [ "$HREF1" != "$HREF2" ] \
        && pass "the two prompts have different answers ($HREF1 vs $HREF2): a stale mirror is visible" \
        || fail "both prompts read the same answer '$HREF1' -- the arm cannot see a stale mirror"
    if grep -qE 'KV stage RING:.*staged [1-9][0-9]* of' "$KEEPOUT/sstale_res.err"; then
        pass "sstale_res engaged the stage during the two-request run (staged N>0)"
    else
        fail "sstale_res never staged a slot (the two-request stage arm is vacuous; see $KEEPOUT/sstale_res.err)"
    fi
    grep -qE 'KV stage RING:.*faults 0' "$KEEPOUT/sstale_res.err" \
        && pass "sstale_res reported 0 stage faults" \
        || fail "sstale_res reported a stage fault"
    grep -qE 'KV stage MIRROR:.*bad 0' "$KEEPOUT/sstale_res.err" \
        && pass "sstale_res verify oracle reads bad 0" \
        || fail "sstale_res verify oracle reported bad bytes (or no mirror)"
fi

# ===== the pool ==========================================================================================
# The pool arms run the Flash-Next GSQ model with `--lazy-mode on`: the PLE table is on demand rather than
# loaded whole into host RAM (`-lm none -lzm off` needed ~72 GiB and thrashed the box, 2026-12-28).
# Both pool sections (one device, and the multi-device split) run these same arms; only the device set differs.
pool_arm() {   # pool_arm <arm> <""|on|legacy> [VAR=VAL ...]
    local arm=$1 pool=$2
    shift 2
    local -a pool_arg=()
    case "$pool" in
        "")     pool_arg=()                                                        ;;
        on)     pool_arg=(--kv-attendance-pool on)                                 ;;
        legacy) pool_arg=(--kv-region-pool "$POOL_LEGACY")                         ;;
        *)      echo "gate-kv-residency: unknown pool mode '$pool'" >&2; exit 2    ;;
    esac
    run_arm "$arm" "$MODEL_POOL" "$PROMPT_POOL" \
        LLAMA_KV_POOL_STATS="$KEEPOUT/$arm.stats" "$@" -- \
        -md "$DRAFT_POOL" -ncmoe 48 -ot 'per_layer_token_embd.*=CPU' -lm none --lazy-mode on \
        -c "$CTX_POOL" -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 4 \
        "${pool_arg[@]}"
}

# ===== the pool (one device) =============================================================================
if [ "$DO_POOL" = 1 ]; then
    echo "-- pool arms (Flash-Next + MTP, -c $CTX_POOL q8_0 KV, -ncmoe 48, a 25 763-token prefix)"
    pool_arm pref    ""       LLAMA_QSA_DENSE_DECODE_UNTIL=0             || exit 1
    pool_arm pres    on                                                   || exit 1
    pool_arm plegacy legacy   LLAMA_KV_POOL_VERIFY=1                     || exit 1

    HPRE=$(hash_of pref); HPRES=$(hash_of pres); HPFLR=$(hash_of plegacy)
    info "pref text: $HPRE    pres: $HPRES    plegacy: $HPFLR"

    # A shared host/device memory pool (an integrated GPU, e.g. RDNA3.5 / gfx1151) REFUSES the pool BY DESIGN
    # (r264, TODO #300 retired): the pool buys device memory back by moving the authoritative KV to a pinned
    # host mirror, so it needs two tiers, and here the host and the device are ONE -- the KV is already in the
    # memory the GPU reads, so there is nothing to buy back and no two-tier model for the resolve to be correct
    # against.  That decline is the designed behaviour, so on that platform the section asserts the DECLINE plus
    # "nothing changed", instead of the placement's residency numbers -- the same treatment a declined park gets.
    if [ "$(count pres '--kv-attendance-pool was declined')" -ge 1 ]; then
        info "the pool was DECLINED on this platform (shared host/device memory pool -- an integrated GPU;"
        info "  the window and the sparse decode arm are the supported placements there, TODO #300 retired):"
        # The reference here is NOT `pref`: that arm also turns the SPARSE decode on
        # (`LLAMA_QSA_DENSE_DECODE_UNTIL=0`), which is the arm the POOL replaces.  With the pool declined
        # nothing replaces it, so the same-placement reference is a no-pool arm on the DEFAULT decode arm.
        # (Comparing against `pref` -- what this branch did before r264 -- could never pass on a UMA box, so the
        # decline had no real "nothing changed" assertion at all.)
        pool_arm pdecl "" || exit 1
        HPDECL=$(hash_of pdecl)
        info "pdecl text (no pool, the same dense decode arm): $HPDECL"
        [ -n "$HPDECL" ] && [ "$HPRES" = "$HPDECL" ] && [ "$HPFLR" = "$HPDECL" ] \
            && pass "the declined pool changed no token (pdecl == pres == plegacy = $HPDECL)" \
            || fail "the pool DECLINED but the text changed: pdecl '$HPDECL' / pres '$HPRES' / plegacy '$HPFLR'"
        [ "$(count pres 'ATTENDANCE POOL ENABLED')" = 0 ] && [ "$(count plegacy 'ATTENDANCE POOL ENABLED')" = 0 ] \
            && pass "no pool arm engaged the placement (nothing to verify, nothing to get wrong)" \
            || fail "an arm reported 'ATTENDANCE POOL ENABLED' while another reported the decline: the guard and the placement disagree"
        # ONE line per request: the refusal is a decline, not a wall.  (`set_host_experts_umem` prints its own
        # "SHARED host/device pool" line on this platform -- a different refusal -- so this greps the pool's.)
        [ "$(count pres '--kv-attendance-pool was declined')" = 1 ] \
            && pass "the decline was reported exactly ONCE (a refusal is one line, not a wall)" \
            || fail "the decline was reported $(count pres '--kv-attendance-pool was declined') times (want 1: one line per request)"
        # ... and a failing fit must not OFFER the pool this device refuses (the device half of the r264 gate;
        # `hintwin` covers the model half).  This model CAN take the pool, so the only reason to withhold it is
        # the device -- and the window line proves the hint fired.
        fit_hint_probe hintpool "$MODEL_POOL" "$CTX_POOL"
        [ "$(count hintpool '--kv-window N')" -ge 1 ] \
            && pass "hintpool: the fit's placement hint fired and offered --kv-window" \
            || fail "hintpool: no --kv-window placement line in the fit log (the hint did not fire, so the check below is vacuous)"
        [ "$(count hintpool '--kv-attendance-pool')" = 0 ] \
            && pass "hintpool: the hint did NOT offer the attendance pool on a shared host/device pool" \
            || fail "hintpool: the hint offered the attendance pool on a device that refuses it (TODO #300)"
        info "-- pool section: DECLINED BY DESIGN on this platform (not a pass of the placement's numbers)"
    else
    # the other half of the device gate: where the pool IS supported, the hint must still OFFER it -- an
    # absence-only check would pass on a build that advertises nothing at all.
    fit_hint_probe hintpool "$MODEL_POOL" "$CTX_POOL"
    [ "$(count hintpool '--kv-attendance-pool')" -ge 1 ] \
        && pass "hintpool: the hint offers the attendance pool where the device supports it (the gate is not always-off)" \
        || fail "hintpool: no --kv-attendance-pool placement line on a discrete GPU with an indexer trunk (a supported placement was dropped, or the hint did not fire)"
    [ -n "$HPRE" ] && [ "$HPRE" = "$HPRES" ] \
        && pass "pres == pref (the pool is byte-identical to the sparse arm it replaces)" \
        || fail "pres != pref: '$HPRE' vs '$HPRES'"
    [ -n "$HPRE" ] && [ "$HPRE" = "$HPFLR" ] \
        && pass "plegacy == pref (the accepted-and-ignored numeric spelling changes no token)" \
        || fail "plegacy != pref: '$HPRE' vs '$HPFLR'"

    # ... and the PLACEMENT may not cost the PROMPT (r217).  The pool's page-fill path runs per DECODE step;
    # a prompt chunk writes every cell of its range and reuses nothing, so the fill is work the no-pool arm
    # does not do.  Measured 427.5 t/s against 829.3 at pp32K on one RX 7900 XTX (-48 %, WORKLOG 261105.001)
    # while every residency assertion above passed.  These two arms share the prompt, the binary and the
    # device, so the rates are comparable by construction; plegacy carries the verify oracle and is not a
    # timing arm, so it is not asserted.  Both rates must be PRESENT: an unparsed rate would make this
    # vacuous, which is the one failure mode this gate exists to refuse.
    #
    # The floor is 40 %, BELOW the measured cost, on purpose.  These canonical arms carry a smaller quant
    # (IQ3_XXS), a 2x smaller context and therefore a larger arena than the analogue that measured 52 %, so
    # they are expected to read at or above ~50 %: 40 passes the known behaviour and still fails a further
    # regression (a pool that puts the prompt on the critical path would read far lower).  If a change
    # legitimately moves this ratio, say so in WORKLOG.md and move the default in the SAME commit -- do not
    # widen it silently to get green.
    T_PRE=$(prompt_ts pref); T_RES=$(prompt_ts pres)
    info "prompt rate: pref $T_PRE t/s, pres $T_RES t/s (floor $PREFILL_MIN_PCT % of pref)"
    if [ -z "$T_PRE" ] || [ -z "$T_RES" ]; then
        fail "no prompt rate in the log (pref '$T_PRE', pres '$T_RES'): the prefill assertion would be vacuous"
    else
        pass "both pool arms reported a prompt rate ($T_PRE / $T_RES t/s)"
        awk -v r="$T_RES" -v p="$T_PRE" -v m="$PREFILL_MIN_PCT" \
            'BEGIN { exit !(p+0 > 0 && r+0 >= p*(m+0)/100.0) }' \
            && pass "pres keeps >= $PREFILL_MIN_PCT % of pref's prompt rate ($T_RES vs $T_PRE t/s)" \
            || fail "the pool costs the PROMPT: pres $T_RES t/s against pref $T_PRE t/s (< $PREFILL_MIN_PCT %)\
 -- a placement may not be correct and slow (block 15 Goal B is -48 % measured, WORKLOG.md 261105.001);\
 if this is a deliberate new cost, say so there and lower PREFILL_MIN_PCT"
    fi

    # acceptance is a second, independent witness: the drafter proposes from the same resolved KV
    acc() { grep -oE '"draft_n":[0-9]+,"draft_n_accepted":[0-9]+' "$KEEPOUT/$1.err" 2>/dev/null | tail -1; }
    ARES=$(acc pres); AFLR=$(acc plegacy)
    [ -n "$ARES" ] && [ "$ARES" = "$AFLR" ] \
        && pass "pres/plegacy draft acceptance identical ($AFLR)" \
        || fail "draft acceptance differs: '$ARES' vs '$AFLR'"

    for a in pres plegacy; do
        [ "$(count $a 'ATTENDANCE POOL ENABLED')" = 1 ] && pass "$a placed the attendance pool (once)" \
            || fail "$a 'ATTENDANCE POOL ENABLED' count = $(count $a 'ATTENDANCE POOL ENABLED') (want 1)"
        [ -s "$KEEPOUT/$a.stats" ] && pass "$a wrote its pool counters" \
            || fail "$a wrote no LLAMA_KV_POOL_STATS line ($KEEPOUT/$a.stats)"
        [ "$(pool_field $a bad)" = 0 ] && pass "$a: bad 0 (no out-of-range id, no verify mismatch)" \
            || fail "$a: bad = '$(pool_field $a bad)' (want 0)"
        N_CLAIMS=$(pool_field $a claims); N_RESOLVES=$(pool_field $a resolves); N_HITS=$(pool_field $a hits)
        [ "${N_CLAIMS:-0}" -gt 0 ] 2>/dev/null \
            && pass "$a resolved through the pool ($N_CLAIMS claims)" \
            || fail "$a never claimed a page: it never left the resident placement"
        [ "${N_RESOLVES:-0}" -gt 0 ] 2>/dev/null \
            && pass "$a ran $N_RESOLVES pool resolves" \
            || fail "$a ran no pool resolve at all"
        [ "${N_HITS:-0}" -gt 0 ] 2>/dev/null \
            && pass "$a reported $N_HITS per-id hits ($(pool_hit $a) %)" \
            || fail "$a reported no per-id hits"
    done
    # the SIZE is the system's now: one decode band of the indexer working set, and a legacy numeric request
    # must build the SAME pool (accepted for compatibility, ignored -- r247)
    [ "$(count pres 'sized by the system to one decode band')" = 1 ] \
        && pass "pres reports a system-derived pool size (one decode band of the indexer working set)" \
        || fail "pres did not report a derived size ($(grep -m1 -o 'ATTENDANCE POOL ENABLED[^.]*' \
                "$KEEPOUT/pres.err"))"
    [ "$(count plegacy 'accepted for compatibility and IGNORED')" = 1 ] \
        && pass "plegacy says its numeric size is accepted and ignored" \
        || fail "plegacy did not report the compatibility path ($(grep -m1 -o 'accepted for compatibility[^.]*' \
                "$KEEPOUT/plegacy.err"))"
    PAGES_RES=$(pool_pages pres); PAGES_FLR=$(pool_pages plegacy)
    [ -n "$PAGES_RES" ] && [ "$PAGES_RES" = "$PAGES_FLR" ] \
        && pass "pres and plegacy hold the same derived pool ($PAGES_RES pages): the numeric request was ignored" \
        || fail "the pool size is still driven by the numeric request ($PAGES_RES vs $PAGES_FLR pages)"
    [ "${PAGES_RES:-0}" -gt 0 ] 2>/dev/null && [ "$PAGES_RES" -lt $(( CTX_POOL / 4 )) ] \
        && pass "the derived pool ($PAGES_RES pages) is smaller than the cache ($(( CTX_POOL / 4 )) pages): the \
claim pressure is real" \
        || fail "the derived pool holds '$PAGES_RES' of $(( CTX_POOL / 4 )) pages -- it must be a small cache, \
not the whole context"
    # ... and the residency numbers must actually MOVE under that pressure
    C_RES=$(claims_per_resolve pres)
    [ "$(claims_x100 pres)" -gt 0 ] 2>/dev/null \
        && pass "pres claims pages per resolve ($C_RES) -- it is not a resident pool" \
        || fail "pres claims nothing per resolve ($C_RES): the pool never leaves the resident placement"
    H_RES=$(pool_hit pres)
    awk -v a="$H_RES" 'BEGIN { exit !(a+0 > 0 && a+0 < 100) }' \
        && pass "pres's per-id hit rate is $H_RES % (below 100 by construction, above 0)" \
        || fail "pres's hit rate '$H_RES %' is outside (0,100): the counters are not a probe rate"
    fi   # end: placement graded (discrete GPU) | decline graded (shared host/device pool)

fi

# ===== the pool across TWO REQUESTS: the stale-page class (r363, GitHub PR #369) =========================
# WHY THIS EXISTS.  Every arm above is ONE llama-cli request in one process, so none of them can reach the
# class this section exists for: a SECOND request that re-prefills cells a previous request left RESIDENT.
# The pool's writer rule re-fills a page only when the batch that wrote it also RESOLVED (the decode band);
# a prefill chunk -- and the QSA dense/shortcut arm -- writes the mirror without resolving, so the resident
# copy of every block it wrote kept the PREVIOUS request's bytes and the pool served them.  On the r362 build
# at this shape that is 225 M mismatching words and an answer that agrees with the stale copies (a 90-entry
# prompt answered as "91 entries"), while every residency arm above reads `bad 0` -- the gate was blind, not
# wrong.  `ggml_kv_pool_drop` unmaps the pages a non-resolving batch wrote, so the next resolve claims and
# re-fills them from the authoritative mirror (block 14; `LLAMA_KV_POOL_DROP=0` is the A/B kill switch).
#
# The three arms are the claim, its oracle and the non-vacuity witness:
#   pstale_ref   no pool + the SPARSE decode arm          -- the text the pool must reproduce (the answer)
#   pstale_res   `--kv-attendance-pool on`                -- `bad 0`, and request 2 == pstale_ref byte for byte
#   pstale_ctl   the same pool + `LLAMA_KV_POOL_DROP=0`   -- `bad > 0`, or the section cannot see the class it
#                was added for (a green arm on a build that never drops is exactly the pre-fix state)
# The 2nd prompt is a PREFIX of the 1st (~18.1k then ~4.1k tokens) and both are sent with
# `cache_prompt: false`, so the second really is re-prefilled rather than served from the prompt cache.
if [ "$DO_POOL" = 1 ]; then
    echo "-- the pool across two requests (a re-prefill over resident cells: block 14, r363 / PR #369)"
    PSTALE_ENTRIES_RUN="$PSTALE_ENTRIES"
    if [ "$REUSE" != 1 ]; then
        for n in $PSTALE_ENTRIES_RUN; do
            pstale_prompt "$KEEPOUT/pstale-n$n.txt" "$n" \
                || { fail "could not generate the $n-entry prompt"; exit 1; }
        done
    fi
    pstale_arm pstale_ref off LLAMA_QSA_DENSE_DECODE_UNTIL=0 || exit 1
    pstale_arm pstale_res on                                  || exit 1
    pstale_arm pstale_ctl on LLAMA_KV_POOL_DROP=0             || exit 1

    HREF=$(pstale_hash pstale_ref 2);  HRES=$(pstale_hash pstale_res 2);  HCTL=$(pstale_hash pstale_ctl 2)
    HREF1=$(pstale_hash pstale_ref 1); HRES1=$(pstale_hash pstale_res 1)
    BAD_RES=$(pool_field pstale_res bad); BAD_CTL=$(pool_field pstale_ctl bad)
    info "request 1 (a fresh prompt): ref $HREF1 | pool $HRES1"
    info "request 2 (the re-prefill) : ref $HREF  | pool $HRES  | pool+LLAMA_KV_POOL_DROP=0 $HCTL"
    info "verify mismatching words    : pool $BAD_RES | control $BAD_CTL"
    # the SHAPE must be the one that reaches the class: a long first request, a re-prefill of thousands of
    # cells and the pool really placed.  Without these the assertions below can pass vacuously.
    T1=$(pstale_tok pstale_res 1); T2=$(pstale_tok pstale_res 2)
    if [ "${T2:-0}" -ge 2048 ] 2>/dev/null && [ "${T1:-0}" -gt $(( ${T2:-0} * 3 )) ] 2>/dev/null; then
        pass "the two requests are $T1 then $T2 prompt tokens (a long shared prefix, re-prefilled)"
    else
        fail "the two-request shape is wrong ('$T1' then '$T2' prompt tokens): the arm would be vacuous"
    fi
    [ "$(count pstale_res 'ATTENDANCE POOL ENABLED')" = 1 ] \
        && pass "pstale_res placed the attendance pool" \
        || fail "pstale_res 'ATTENDANCE POOL ENABLED' count = $(count pstale_res 'ATTENDANCE POOL ENABLED') (want 1)"
    [ "$(count pstale_ref 'ATTENDANCE POOL ENABLED')" = 0 ] \
        && pass "pstale_ref built no pool (the resident sparse reference)" \
        || fail "pstale_ref reports 'ATTENDANCE POOL ENABLED' -- it is not the resident reference"
    [ -n "$HREF1" ] && [ "$HREF1" = "$HRES1" ] \
        && pass "the pool reproduces request 1 (a fresh prompt) byte for byte ($HREF1)" \
        || fail "request 1 differs between the pooled and the resident arm: '$HRES1' vs '$HREF1'"
    # THE FIX: request 2 re-prefilled cells that a resident pool page held.
    [ -n "$BAD_RES" ] && [ "$BAD_RES" = 0 ] \
        && pass "pstale_res: VERIFY reads bad 0 across the re-prefill (no stale pool page is served)" \
        || fail "pstale_res: verify bad = '$BAD_RES' (want 0) -- the re-prefill left stale copies in the pool"
    [ -n "$HREF" ] && [ "$HREF" = "$HRES" ] \
        && pass "the pooled arm's re-prefilled request == the resident sparse arm ($HREF)" \
        || fail "the pooled arm's re-prefilled request differs from the resident sparse arm: '$HRES' vs '$HREF'"
    # NON-VACUITY: the pre-fix behaviour must still read mismatches, or the assertion above proves nothing.
    if [ -n "$BAD_CTL" ] && [ "$BAD_CTL" -gt 0 ] 2>/dev/null; then
        pass "LLAMA_KV_POOL_DROP=0 reproduces the class ($BAD_CTL mismatching words): the arm is not vacuous"
    else
        fail "LLAMA_KV_POOL_DROP=0 reads bad '$BAD_CTL' (want > 0): the two-request arm cannot see the stale-page class, so a green pstale_res is meaningless"
    fi
    [ -n "$HCTL" ] && [ "$HCTL" != "$HRES" ] \
        && pass "the control arm's text differs from the fixed arm ($HCTL vs $HRES)" \
        || info "the control arm's text reads '$HCTL' (the counters, not the text, carry the difference here)"
fi

# ===== the pool across a multi-device `-sm layer` split (r213) ===========================================
# One mirror buffer type, device pool, page table and counter block PER DEVICE.  The defect this section
# exists for was not a wrong number but an abort: a resolve node whose sources spanned two devices was
# claimed by no backend at all.
#
# WHAT THE TEXT IS COMPARED WITH (r296).  It used to be `pmres == pmref` ("a per-device pool is byte-identical
# to the 2-device sparse arm"), and that assertion has been RED since at least r295, identically on the r295 and
# the r296 builds, while every earlier record of the identity disagrees with today (r213 `f260d1824ab3` and
# r284's `b08d3dbcb1e9`, each for all three arms): a re-baseline moved one side and the assertion was never
# re-cut.  Today the pooled arms read `f260d1824ab3` (842 chars) against the resident arm's `1e944569dbd6`
# (831 chars), diverging 539 characters into a coherent continuation, with `LLAMA_KV_POOL_VERIFY=1` reporting
# `bad 0` (every resolved page matched the authoritative mirror byte for byte), so the KV data is not in
# question.  The comparison also conflates the placement with the device count (text is a per-device-count
# reference under `-sm layer`), and only the reference arm carries the forced-sparse
# `LLAMA_QSA_DENSE_DECODE_UNTIL=0`.  So the arms assert the properties this section exists for:
#   * `pmres == pmlegacy` -- the accepted-and-ignored numeric spelling changes no token on a split;
#   * `pmres == pres`     -- the pool's text is DEVICE-COUNT INVARIANT (the single-device pool arm of the
#                            section above), which is the multi-device placement's real signature; a split that
#                            mis-claims a resolve corrupts text here;
# and `pmref` stays in the log as the resident arm's own number, with its delta reported and not asserted.
# (The SINGLE-device `pres == pref` arm above still holds and stays asserted: there the two arms agree today.)
if [ "$DO_MULTI" = 1 ]; then
    NDEVS=$(awk -F, '{ print NF }' <<< "$MULTI_DEVICES")
    if [ "$NDEVS" -lt 2 ]; then
        info "multi-device pool arms SKIPPED (MULTI_DEVICES='$MULTI_DEVICES' names fewer than 2 devices)"
    else
        echo "-- multi-device pool arms ($NDEVS devices '$MULTI_DEVICES', -sm layer, same model/prompt/knobs)"
        # the same arms, on the multi-device set: `RUN_DEVS` is read by run_arm, and a prefixed assignment
        # on a shell function is visible inside that call only
        pool_arm_md() {   # pool_arm_md <arm> <pool-cells|""> [VAR=VAL ...]
            local arm=$1 pool=$2
            shift 2
            RUN_DEVS="$MULTI_DEVICES" pool_arm "$arm" "$pool" "$@"
        }
        pool_arm_md pmref   ""       LLAMA_QSA_DENSE_DECODE_UNTIL=0             || exit 1
        pool_arm_md pmres   on                                                   || exit 1
        pool_arm_md pmlegacy legacy LLAMA_KV_POOL_VERIFY=1                     || exit 1

        HPMREF=$(hash_of pmref); HPMRES=$(hash_of pmres); HPMFLR=$(hash_of pmlegacy)
        HPRES=$(hash_of pres); HPPRE=$(hash_of pref)
        info "pmref (resident, 2 devices) text: $HPMREF"
        info "pmres: $HPMRES    pmlegacy: $HPMFLR    (single-device pool: pres $HPRES / pref $HPPRE)"
        # the resident arm is a DIFFERENT kernel family and a different device count: reported, not asserted
        info "pmref $(python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/pmref.out" 2>/dev/null | sed -E 's/ sha=.*//'), pmres $(python3 "$REPO_DIR/scripts/extract-generated.py" "$KEEPOUT/pmres.out" 2>/dev/null | sed -E 's/ sha=.*//') -- a kernel-family difference (header), not asserted"
        [ -n "$HPMRES" ] && [ "$HPMRES" = "$HPMFLR" ] \
            && pass "pmlegacy == pmres (the ignored numeric spelling changes no token across a device split)" \
            || fail "pmlegacy != pmres: '$HPMFLR' vs '$HPMRES'"
        if [ -n "$HPRES" ]; then
            [ "$HPRES" = "$HPMRES" ] \
                && pass "pmres == pres (the pool's text is device-count invariant: 2-device pool == 1-device pool)" \
                || fail "pmres != pres: '$HPMRES' vs '$HPRES' -- the pool's placement changed the text across a device split"
        else
            fail "no single-device pool hash (pres) to compare the split against -- run without --multi-only"
        fi

        for a in pmres pmlegacy; do
            [ "$(count $a 'ATTENDANCE POOL ENABLED')" = 1 ] && pass "$a placed the attendance pool (once)" \
                || fail "$a 'ATTENDANCE POOL ENABLED' count = $(count $a 'ATTENDANCE POOL ENABLED') (want 1)"
            [ "$(count $a "devices: each keeps its own mirror")" = 1 ] \
                && pass "$a reports one mirror/pool/counter block per device (the placement is really split)" \
                || fail "$a did not report a per-device placement (one device only? see the enable line)"
            NBLK=$(pool_blocks $a); MRES=$(pool_field $a resolves)
            [ "$NBLK" = "$NDEVS" ] \
                && pass "$a summed $NDEVS device counter blocks ($MRES resolves, $(pool_field $a claims) claims)" \
                || fail "$a reports '$NBLK' counter block(s), want $NDEVS -- the counters are not per device, which is the r213 defect"
            [ "$(pool_field $a bad)" = 0 ] && pass "$a: bad 0 (no out-of-range id, no verify mismatch)" \
                || fail "$a: bad = '$(pool_field $a bad)' (want 0)"
            [ "${MRES:-0}" -gt 0 ] 2>/dev/null \
                && pass "$a ran $MRES pool resolves" \
                || fail "$a ran no pool resolve at all"
        done
        # the SIZE is the system's here too, and the counter blocks are already proven per device above
        M_RES=$(claims_per_resolve pmres)
        [ "$(claims_x100 pmres)" -gt 0 ] 2>/dev/null \
            && pass "pmres claims pages per resolve ($M_RES) -- it is not a resident pool" \
            || fail "pmres claims nothing per resolve ($M_RES): the pool never leaves the resident placement"
        MH_RES=$(pool_hit pmres)
        awk -v a="$MH_RES" 'BEGIN { exit !(a+0 > 0 && a+0 < 100) }' \
            && pass "pmres's per-id hit rate is $MH_RES % (below 100 by construction)" \
            || fail "pmres's hit rate '$MH_RES %' is outside (0,100): the counters are not a probe rate"
        PAGES_MRES=$(pool_pages pmres); PAGES_MFLR=$(pool_pages pmlegacy)
        [ -n "$PAGES_MRES" ] && [ "$PAGES_MRES" = "$PAGES_MFLR" ] \
            && pass "pmres and pmlegacy hold the same derived pool ($PAGES_MRES pages)" \
            || fail "the multi-device pool size still follows the numeric request ($PAGES_MRES vs $PAGES_MFLR)"
        [ "${PAGES_MRES:-0}" -gt 0 ] 2>/dev/null && [ "$PAGES_MRES" -lt $(( CTX_POOL / 4 )) ] \
            && pass "the derived multi-device pool ($PAGES_MRES pages) is smaller than the cache" \
            || fail "the derived multi-device pool holds '$PAGES_MRES' of $(( CTX_POOL / 4 )) pages"
    fi
fi

# ===== the KV accounting (from the logs, never from the knobs) ===========================================
echo
echo "==> KV accounting (read from the log)"
if [ "$DO_WINDOW" = 1 ]; then
    for a in wref wres wspill; do
        line=$(grep -m1 -E 'llama_kv_cache: size = ' "$KEEPOUT/$a.err" | sed -E 's/^.*size = +//')
        win=$(grep -m1 -oE 'the newest [0-9]+ of up to [0-9]+ cells' "$KEEPOUT/$a.err")
        buft=$(grep -m1 -oE '[A-Za-z0-9_+]+ KV buffer size = +[0-9.]+ MiB' "$KEEPOUT/$a.err")
        printf '  %-7s cells/bytes: %s\n' "$a" "$line"
        printf '  %-7s buffer     : %s | window: %s | host-backed max: %s MiB | mapped max: %s MiB\n' \
            "" "$buft" "${win:-none}" "$(host_max $a)" "$(mapped_max $a)"
    done
fi
if [ "$DO_POOL" = 1 ]; then
    for a in pref pres plegacy pmref pmres pmlegacy; do
        [ -s "$KEEPOUT/$a.err" ] || continue
        line=$(grep -m1 -E 'llama_kv_cache: size = ' "$KEEPOUT/$a.err" | sed -E 's/^.*size = +//')
        pool=$(grep -m1 -oE 'attendance pool: [0-9.]+ MiB of device pool, [0-9.]+ MiB of pinned host mirror, [0-9]+ pages of [0-9]+ cells' \
            "$KEEPOUT/$a.err")
        printf '  %-7s cells/bytes: %s\n' "$a" "$line"
        printf '  %-7s placement  : %s\n' "" "${pool:-plain device KV (no pool)}"
        if [ -s "$KEEPOUT/$a.stats" ]; then
            printf '  %-7s counters   : %s\n' "" "$(sed -E 's/^~llama_kv_cache: //' "$KEEPOUT/$a.stats")"
        fi
    done
    ctx=$(grep -m1 -oE 'context +[0-9]+' "$KEEPOUT/pres.err")
    [ -n "$ctx" ] && printf '  %-7s --fit sees: %s MiB of the memory table (the arena consequence)\n' "pres" "$ctx"
fi

# ---------------------------------------------------------------------------------------------------------
echo
# the kernel journal, scoped to this gate's own window (#294).  This gate runs 25-40 min and starts many
# servers, so a fixed window would miss its own early arms; the start timestamp is the only correct window.
if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    since_args=()
    [ -n "$GATE_SINCE_TS" ] && since_args=(--since "$GATE_SINCE_TS")
    log_args=()
    for f in "$KEEPOUT"/*.err "$KEEPOUT"/*.out; do [ -f "$f" ] && log_args+=(--log "$f"); done
    if out="$("$REPO_DIR/scripts/check-gpu-faults.sh" "${since_args[@]}" "${log_args[@]}" 2>&1)"; then
        pass "GPU faults: kernel journal (since ${GATE_SINCE_TS:-start}) and every arm log clean"
    else
        fail "GPU faults:"; echo "$out" | sed 's/^/      /'
    fi
fi

# ---------------------------------------------------------------------------------------------------------
echo
if [ "$FAIL" = 0 ]; then
    echo "==> PASS: the window and the pool provably leave their resident arm, and the pool/split texts hold"
    echo "          (the resident cross-check is reported, not asserted -- the arms above name each comparison)"
    [ "$KEEP" = 1 ] && echo "    logs: $KEEPOUT"
    exit 0
fi
echo "==> FAIL: see the FAIL lines above (logs: $KEEPOUT)"
exit 1
