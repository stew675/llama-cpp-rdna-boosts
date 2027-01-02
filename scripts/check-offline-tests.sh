#!/usr/bin/env bash
# Offline-ctest check -- the r374 lesson (GitHub issue #382).
#
# WHY THIS EXISTS
#   The delivery changes llama.cpp's RUNTIME policy in places (block 12 refuses a mixed K/V pair outside the
#   model, with its own diagnostic; blocks add options to `common/arg.cpp`; block 12/14 change internal
#   contracts), and upstream's own offline ctests encode the rules that were replaced.  Nothing in the release
#   flow could see that: a build compiles, the ROCm gates run models, and `validate-set.sh` checks patch
#   integrity -- none of them runs `ctest`.  So r368 shipped with `test-kv-cache` and `test-fp8-kv` failing on
#   every CPU-only tree while upstream b12597 was green, and the sweep that fixed it (#382) found two MORE:
#   `test-arg-parser` (an abbreviation pair ordered longest-first) and `test-llama-context` (a device-state
#   restore copying a zero-length piece).  Four failures, three blocks, one release -- all of them visible to a
#   single command.
#
# WHAT IT CHECKS
#   The default block set applied at `release.json.base`, configured CPU-only with the test suite enabled
#   (`-DLLAMA_BUILD_TESTS=ON -DGGML_HIP=OFF -DGGML_CUDA=OFF`), built once, then `ctest` over every test.
#   It FAILS on any test failure except the ones below, which need something this check cannot require of a
#   box (and which are not the delivery's):
#       test-tokenizers-ggml-vocabs   clones ggml-vocabs and needs git-lfs (a pointer file is not a GGUF)
#       test-jinja-py                 needs the python `jinja2` module
#       test-conversion-fp8           needs `torch`
#       test-kv-cache-scales          needs `torch`
#   A skipped-by-environment test is REPORTED, never silently dropped, and `--strict` requires them to pass too
#   (use it on a box that has git-lfs + jinja2 + torch).  The delivery's own sixteen tests -- `test-kv-cache`,
#   `test-fp8-kv`, `test-arg-parser`, `test-llama-context`, (since r379) `test-backend-meta-plan`, (since r611)
#   `test-sched-nosplit`, (since r714, PR #703) `test-sched-step3-gather`, (since r716, PR #704)
#   `test-qsa-multistream-strip`, (since r718, PR #708) `test-moe-event-lifetime`, (since r727, PR #711)
#   `test-moe-cpu-ids-init`, (since r729, PR #713) `test-server-utf8-token-obs`, (since r731, PR #716)
#   `test-moe-cpu-pool-oracle`, (since r737, PR #718) `test-moe-cpu-pool-v8`, (since r743, PR #724)
#   `test-ple-prefetch-plan`, (since r744, PR #726) `test-moe-wddm-remap-plan` and (since r746, PR #725)
#   `test-server-prefill-ttft` -- are never exempt: they are the reason the check exists.
#
# USAGE
#   ./scripts/check-offline-tests.sh [--build-dir DIR] [--fork PATH] [--jobs N] [--keep] [--strict]
#   --build-dir DIR   reuse an existing CPU-only test build (configured from the release tree) and only run
#                     ctest.  The fast path once you have a build; DIR must contain `CTestTestfile.cmake`.
#   --fork PATH       the llama.cpp checkout to clone the base from (default: ~/llama.cpp)
#   --jobs N          build parallelism (default: nproc)
#   --keep            keep the temporary tree and its build (printed), for a repro
#   --strict          no environment exemptions (fail on any test)
#
#   A FETCH-BASED test (`FETCH_TESTS`: a test that downloads model metadata) that fails is re-run once
#   against a fresh metadata cache, because the local one is never revalidated and a model re-uploaded
#   upstream then compares an old model against a new snapshot (`TODO` #414).  A pass there is reported as a
#   STALE CACHE refresh, not as a delivery pass -- and a failure there is a real mismatch.
#
# COST: ~6-10 min cold (one CPU-only build of the whole tree with tests), ~1 min with --build-dir.
# Exit: 0 = every test the delivery can run here passes; 1 = a failure; 2 = usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORK="${HOME}/llama.cpp"
BUILD_DIR=""
JOBS="$(nproc 2>/dev/null || echo 8)"
KEEP=0
STRICT=0

# tests that need a package / a git extension this check cannot require a box to have; they are NOT the
# delivery's, and the six tests that ARE the delivery's must never appear here
ALLOW=(
    test-tokenizers-ggml-vocabs   # git-lfs
    test-jinja-py                 # python jinja2
    test-conversion-fp8           # python torch
    test-kv-cache-scales          # python torch
)
# tests that DOWNLOAD model metadata over HTTP and cache it in $LLAMA_CACHE/gguf-headers, where a cached
# header is reused for ever with no revalidation (upstream's `tests/gguf-model-data.cpp` ->
# `fetch_or_cached()`).  When a model is re-uploaded upstream (Qwen3.6-27B gained fused
# `attn_qkv_gate`/`ssm_beta_alpha` weights on 2026-11-23) and its snapshot is regenerated, a box with a
# stale header compares the OLD model against the NEW snapshot and reports a selection mismatch that is
# not the delivery's.  That is `TODO` #414: it looked like block 0003 over-applying an override for seven
# days, and the model file is the only thing that had changed.  These tests are re-run once against a
# FRESH cache before any of their failures is reported -- see `stale_cache_rerun()` below.
FETCH_TESTS=(
    test-quant-type-selection     # llama_quant_compute_types vs upstream's snapshot files
    test-gguf-model-data          # the fetch/parse layer itself
    test-export-graph-ops         # builds a graph from a downloaded model's metadata
)
REQUIRED=(
    test-kv-cache
    test-fp8-kv
    test-arg-parser
    test-llama-context
    test-backend-meta-plan     # r379: the split plan's only oracle (the state path's geometry)
    test-sched-nosplit         # r611: the scheduler identity no-split collapse / fallback / kill switch
    test-sched-step3-gather    # r714 (PR #703): the STEP3 tail-gather honors sched_input_gatherable at the decode band
    test-qsa-multistream-strip # r716 (PR #704): QSA multi-stream query-strip policy + real CPU strided-view oracle
    test-moe-event-lifetime    # r718 (PR #708): MoE cross-context event lifetime/retirement mock contract
    test-moe-cpu-ids-init      # r727 (PR #711): MoE cpu_ids_dev init order/rollback state-machine contract
    test-server-utf8-token-obs # r729 (PR #713): server UTF-8/stop-word token observation state-machine contract
    test-moe-cpu-pool-oracle  # r731 (PR #716): CPU-miss pool pre-gate/oracle/worker-pool contract
    test-moe-cpu-pool-v8      # r737 (PR #718): CPU-miss pool v8 L3 in-place/watchdog/rescue/promote policy contract
    test-ple-prefetch-plan    # r743 (PR #724): host PLE prefetch page-dedup/coalescing planner + epoch-checked bitmap contract
    test-moe-wddm-remap-plan  # r744 (PR #726): Windows WDDM event kick / AR-dirty epoch skip / opt-in async 1-tok plan contract
    test-server-prefill-ttft  # r746 (PR #725): completion-first (SRTF) server prefill planner contract (opt-in)
)

usage() { sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --build-dir) [ $# -ge 2 ] || { echo "ERROR: --build-dir needs a path" >&2; exit 2; }; BUILD_DIR="$2"; shift 2 ;;
        --fork)      [ $# -ge 2 ] || { echo "ERROR: --fork needs a path" >&2; exit 2; };      FORK="$2"; shift 2 ;;
        --jobs)      [ $# -ge 2 ] || { echo "ERROR: --jobs needs a number" >&2; exit 2; };    JOBS="$2"; shift 2 ;;
        --keep)      KEEP=1; shift ;;
        --strict)    STRICT=1; shift ;;
        *) echo "ERROR: unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
done

[ -f "$REPO_DIR/release.json" ] || { echo "ERROR: $REPO_DIR/release.json is missing" >&2; exit 2; }
BASE="$(jq -r '.base' "$REPO_DIR/release.json" 2>/dev/null || true)"
[ -n "$BASE" ] && [ "$BASE" != "null" ] || { echo "ERROR: release.json has no .base" >&2; exit 2; }

WORK=""
cleanup() {
    if [ -n "$WORK" ] && [ "$KEEP" -eq 0 ]; then
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT

if [ -n "$BUILD_DIR" ]; then
    [ -f "$BUILD_DIR/CTestTestfile.cmake" ] || {
        echo "ERROR: --build-dir $BUILD_DIR is not a configured test build (no CTestTestfile.cmake)" >&2
        echo "ERROR: configure one with -DLLAMA_BUILD_TESTS=ON -DGGML_HIP=OFF -DGGML_CUDA=OFF" >&2
        exit 2
    }
    BUILD="$BUILD_DIR"
    echo "==> ctest in $BUILD (the tree it was built from is not re-checked here)"
else
    [ -e "$FORK/.git" ] || { echo "ERROR: no llama.cpp checkout at $FORK (pass --fork)" >&2; exit 2; }
    git -C "$FORK" rev-parse --verify "$BASE^{commit}" >/dev/null 2>&1 || {
        echo "ERROR: base $BASE is not in $FORK" >&2; exit 2; }

    WORK="$(mktemp -d "${TMPDIR:-/tmp}/rdna-offline-tests.XXXXXX")" || exit 2
    echo "==> materialising the default set at $BASE in $WORK/llama.cpp"
    # a shared clone of the fork carries the base commit without a network fetch; the patches are applied with
    # the tested flow (scripts/apply-all.sh, strict git am), never by hand
    git clone -q --shared --no-hardlinks "$FORK" "$WORK/llama.cpp" || { echo "ERROR: clone failed" >&2; exit 2; }
    (
        cd "$WORK/llama.cpp" || exit 1
        git checkout -q "$BASE" || exit 1
        git branch -D rdna-boosts >/dev/null 2>&1 || true
        # the tree check inside apply-all.sh compares against release.json, which is the record we are
        # checking -- so a stale record fails HERE, at apply time, with apply-all's own message
        bash "$REPO_DIR/scripts/apply-all.sh" . > "$WORK/apply.log" 2>&1
    ) || { echo "ERROR: applying the set at $BASE failed -- see $WORK/apply.log" >&2; cat "$WORK/apply.log" >&2; exit 1; }
    grep -E "^All [0-9]+ patches applied cleanly" "$WORK/apply.log" | sed 's/^/    /'

    BUILD="$WORK/build-tests-cpu"
    echo "==> configuring a CPU-only test build ($BUILD)"
    cmake -S "$WORK/llama.cpp" -B "$BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_TESTS=ON -DGGML_HIP=OFF -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
        > "$WORK/configure.log" 2>&1 || {
        echo "ERROR: configure failed -- see $WORK/configure.log" >&2; tail -20 "$WORK/configure.log" >&2; exit 1; }

    echo "==> building (this is the slow part: one CPU build with the test suite)"
    cmake --build "$BUILD" -j "$JOBS" > "$WORK/build.log" 2>&1 || {
        echo "ERROR: the CPU-only test build FAILED -- see $WORK/build.log" >&2
        grep -E "error:|FAILED" "$WORK/build.log" | head -20 >&2
        exit 1; }
    echo "    built"
fi

LOG="$(mktemp "${TMPDIR:-/tmp}/rdna-offline-ctest.XXXXXX")"
echo "==> ctest --output-on-failure"
( cd "$BUILD" && ctest --output-on-failure --timeout 900 ) > "$LOG" 2>&1
CTEST_RC=$?

mapfile -t failed < <(grep -E "^[[:space:]]+[0-9]+ - " "$LOG" | sed -E 's/^[[:space:]]+[0-9]+ - ([^ ]+).*/\1/' | sort -u)

# A fetch-based test that fails is re-run ONCE against an empty metadata cache before it is reported: the
# verdict then rests on what upstream's model and snapshot say TODAY, not on what this box downloaded months
# ago.  `LLAMA_CACHE` is the cache root (`common.cpp` -> `fs_get_cache_directory()`), so pointing it at a
# fresh tmpdir is the whole change -- nothing of the caller's cache is deleted.  This is why the retry is
# only for FETCH_TESTS: every other test's failure is the delivery's or the environment's, not a download's.
refreshed=()
is_fetch_test() { local x; for x in "${FETCH_TESTS[@]}"; do [ "$1" = "$x" ] && return 0; done; return 1; }
stale_cache_rerun() { # $1 = test name; 0 = passes on a fresh cache
    local t="$1" cache log2
    cache="$(mktemp -d "${TMPDIR:-/tmp}/rdna-fresh-cache.XXXXXX")" || return 1
    log2="$cache/retry.log"
    echo "INFO  $t failed -- re-running it against a FRESH model-metadata cache (the local one is never revalidated)"
    ( cd "$BUILD" && LLAMA_CACHE="$cache" ctest -R "^${t}$" --output-on-failure --timeout 900 ) > "$log2" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        refreshed+=("$t")
        echo "INFO  $t passes on a fresh cache -- the failure was a STALE metadata cache, not the delivery"
        echo "      (refresh it with: rm -rf \"\${XDG_CACHE_HOME:-\$HOME/.cache}/llama.cpp/gguf-headers\")"
        rm -rf "$cache"
        return 0
    fi
    echo "INFO  $t still fails on a fresh cache -- this IS a delivery/test mismatch"
    echo "      retry log: $log2"
    return 1
}

if [ ${#failed[@]} -gt 0 ]; then
    still=()
    for t in "${failed[@]}"; do
        if is_fetch_test "$t" && stale_cache_rerun "$t"; then
            continue
        fi
        still+=("$t")
    done
    failed=("${still[@]}")
fi

if [ ${#failed[@]} -eq 0 ]; then
    grep -E "tests passed" "$LOG" | sed 's/^/    /'
    if [ ${#refreshed[@]} -gt 0 ]; then
        printf '    refreshed from a stale metadata cache: %s\n' "${refreshed[*]}"
        echo "OFFLINE_TESTS=PASS (${#refreshed[@]} stale-cache refresh(es))"
    else
        echo "OFFLINE_TESTS=PASS"
    fi
    rm -f "$LOG"
    exit 0
fi

exempt=()
blocking=()
for t in "${failed[@]}"; do
    hit=0
    for a in "${ALLOW[@]}"; do
        [ "$t" = "$a" ] && hit=1
    done
    if [ "$hit" -eq 1 ] && [ "$STRICT" -eq 0 ]; then
        exempt+=("$t")
    else
        blocking+=("$t")
    fi
done

if [ ${#exempt[@]} -gt 0 ]; then
    echo "INFO  exempt (a package / git-lfs this box lacks; --strict requires them too):"
    printf '        %s\n' "${exempt[@]}"
fi

if [ ${#blocking[@]} -eq 0 ]; then
    echo "OFFLINE_TESTS=PASS (${#exempt[@]} environment-exempt test(s)${refreshed[0]:+; ${#refreshed[@]} stale-cache refresh(es)})"
    rm -f "$LOG"
    exit 0
fi

echo "FAIL  ${#blocking[@]} offline test(s) fail on the delivery tree:" >&2
printf '        %s\n' "${blocking[@]}" >&2
echo "      these are upstream's own tests over the delivery's policy: fix the TEST or the policy" >&2
echo "      (a policy change owes the test alignment in the same block; see AGENTS.md, 'Report findings')," >&2
echo "      then re-run.  Full ctest log:" >&2
echo "        $LOG" >&2
timeout 5 tail -60 "$LOG" >&2 || true
exit 1
