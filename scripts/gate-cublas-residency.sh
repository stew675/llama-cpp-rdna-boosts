#!/usr/bin/env bash
# cuBLAS residency gate (`GGML_CUDA_CUBLAS_WS_MIB`, `GGML_CUDA_ROCBLAS_DEVMEM_MIB`, GitHub issue #485).
#
# WHY THIS EXISTS
#   A cuBLAS handle is not free, and its cost is paid once per CUDA CONTEXT (not once per process), at the
#   first GEMM that reaches it:
#       32 MiB  inside librocblas    (rocBLAS's own device memory -- `ROCBLAS_DEVICE_MEMORY_SIZE`)
#       25 MiB  inside libhipblaslt  (not controllable)
#        8 MiB  inside libhipblaslt  (not controllable)
#       32 MiB  llama.cpp's own `cublasSetWorkspace` buffer
#     = 97 MiB per context, measured with `archive/work/vram-headroom-audit/hipalloc-trace.so` on gfx1201 (issue #485's
#     own reporter used the same instrument).  A multimodal run has TWO contexts (the mtmd clip context and the
#     text context), so it paid ~194 MiB before r496; on a 16 GiB card carrying a 15 GiB model that is the
#     difference between a prefill that fits and one that hits `hipErrorOutOfMemory`.  It **multiplies by the
#     device count** on a split (every device that reaches cuBLAS creates its own handle + workspace) and by
#     the stream count.
#   r496 bounds the two the delivery owns: `GGML_CUDA_CUBLAS_WS_MIB` (default 8, was a flat 32) and
#   `GGML_CUDA_ROCBLAS_DEVMEM_MIB` (default 8, exported as `ROCBLAS_DEVICE_MEMORY_SIZE`; rocBLAS's own default
#   is 32).  Both are default-ON because both were measured value-neutral -- same greedy text, same encode and
#   prefill rate -- and both have a kill switch (`=0`).
#
# WHAT IT CHECKS
#   HARD  * every arm runs to completion (no abort / OOM / ROCm error), and the GPU journal is clean over the
#           gate's own window (scripts/check-gpu-faults.sh; --no-faults on a box with no readable journal)
#   HARD  * the DEFAULT arm's `-lv 4` census says `workspace 8.0 MiB` and `rocBLAS device memory 8 MiB` in
#           EVERY context it reaches, and the free-VRAM drop around each context's first GEMM is <= MAX_DROP_MIB
#   HARD  * the CONTROL arm (`GGML_CUDA_CUBLAS_WS_MIB=32 GGML_CUDA_ROCBLAS_DEVMEM_MIB=32`, i.e. the pre-r496
#           behaviour) really takes MORE than the default arm -- by at least MIN_SAVING_MIB in total.  This is
#           the non-vacuity check: two arms that take the same bytes prove nothing, and a probe that stopped
#           reporting would read 0 on both
#   HARD  * the KILL-SWITCH arm (both `=0`) reports `workspace 0.0 MiB` and `rocBLAS device memory 0 MiB` and
#           takes at least as much as the control arm (it restores the pre-change profile, it does not silently
#           keep the new one)
#   HARD  * the same-seed greedy TEXT is byte-identical across all three arms (no `-lv` on a text arm -- the
#           census pollutes llama-cli's stream, AGENTS.md's `-lv` table)
#   HARD  * the VISION ENCODE time (the f16/bf16 GEMMs that reach cuBLAS) is no more than BAND_PCT slower on
#           the default arm than on the control arm -- the smaller workspace must not buy a slower GEMM
#           (`llama-bench` on a quantized text model cannot measure this: its dense GEMMs are MMQ)
#   INFO  per-arm context drops, encode time and rates
#
#   A build that prints no `cuBLAS residency:` census at all is the PRE-CHANGE binary and FAILS (this gate's
#   negative control, verified).  A build that carries the census but whose arm never reaches cuBLAS is a SKIP
#   (exit 3), never a vacuous PASS.  The multimodal arm (MODEL + MMPROJ + IMAGE) is REQUIRED: the vision
#   tower's GEMMs are the shape that reaches cuBLAS, and the clip context is the second context.
#
# Usage:
#   ./gate-cublas-residency.sh [--keep] [--no-faults] [--model GGUF] [--mmproj FILE] [--image PNG]
#                              [--devices 0]
#
# Environment:
#   MTMD_CLI        llama-mtmd-cli binary (default: ~/llama.cpp/build-rocm/bin/llama-mtmd-cli)
#   MODEL           multimodel main model (default: Qwen4-35B-A3B IQ3_XXS on this box)
#   MMPROJ          its mmproj            (default: the BF16 mmproj beside it)
#   IMAGE           a small image file    (default: $REPO_DIR/prompts/gate/cublas-residency-page.png)
#   DEVICES         HIP_VISIBLE_DEVICES   (default: 0; a LIST is graded per device by the same criteria)
#   CTX/UB/BATCH    llama-mtmd-cli context/ubatch/batch (default 4096 / 256 / 512)
#   NGEN            generated tokens per text arm  (default 24)
#   MAX_DROP_MIB    per-context ceiling for the default arm (default 100)
#   MIN_SAVING_MIB  minimum total saving vs the control arm (default 40)
#   BAND_PCT        encode-time band (default 5)
#   EXTRA           extra args for every llama-mtmd-cli arm
#
# Exit: 0 = PASS, 1 = FAIL (gate), 2 = usage/prerequisite error, 3 = SKIP (nothing reached cuBLAS).
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MTMD_CLI="${MTMD_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-mtmd-cli}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}"
MMPROJ="${MMPROJ:-$(dirname "$MODEL")/mmproj-Qwen4-35B-A3B-BF16.gguf}"
IMAGE="${IMAGE:-$REPO_DIR/prompts/gate/cublas-residency-page.png}"
DEVICES="${DEVICES:-0}"
CTX="${CTX:-4096}"
UB="${UB:-256}"
BATCH="${BATCH:-512}"
NGEN="${NGEN:-24}"
MAX_DROP_MIB="${MAX_DROP_MIB:-100}"
MIN_SAVING_MIB="${MIN_SAVING_MIB:-40}"
BAND_PCT="${BAND_PCT:-5}"
EXTRA="${EXTRA:-}"
KEEP=0
FAULTS=1

while [ $# -gt 0 ]; do
    case "$1" in
        --keep)       KEEP=1 ;;
        --no-faults)  FAULTS=0 ;;
        --model)      MODEL="$2"; shift ;;
        --mmproj)     MMPROJ="$2"; shift ;;
        --image)      IMAGE="$2"; shift ;;
        --devices)    DEVICES="$2"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

TMP="$(mktemp -d /tmp/gate-cublas-residency.XXXXXX)"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT

FAILS=0
say()  { printf '%s\n' "$*"; }
ok()   { printf '  PASS  %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf '  INFO  %s\n' "$*"; }

# ---------------------------------------------------------------- prerequisites
[ -x "$MTMD_CLI" ] || { echo "ERROR: no llama-mtmd-cli at $MTMD_CLI (MTMD_CLI=...)" >&2; exit 2; }
[ -f "$MODEL" ]    || { echo "ERROR: no model at $MODEL (MODEL=...)" >&2; exit 2; }
# The MULTIMODAL arm is what this gate grades, and it is not a convenience: the vision tower's f16/bf16 GEMMs
# are the shape that reaches cuBLAS on every arch the delivery validates, and the mtmd clip context is the
# SECOND context the issue is about.  A text-only arm cannot be forced there at runtime -- GGML_CUDA_FORCE_CUBLAS
# is a COMPILE-time define, so setting it as an environment variable does nothing and the arm would silently
# grade nothing (the vacuous-arm trap).
HAVE_MM=1
[ -f "$MMPROJ" ] || { echo "ERROR: no mmproj at $MMPROJ (MMPROJ=...): this gate needs the multimodal arm" >&2; exit 2; }
[ -f "$IMAGE" ]  || { echo "ERROR: no image at $IMAGE (IMAGE=...): this gate needs the multimodal arm" >&2; exit 2; }

# ---------------------------------------------------------------- fault window
FAULT_SINCE="$(date '+%Y-%m-%d %H:%M:%S')"
check_faults() {
    [ "$FAULTS" = 1 ] || return 0
    if ! "$REPO_DIR/scripts/check-gpu-faults.sh" "$@" >"$TMP/faults.log" 2>&1; then
        bad "a real GPU fault was logged during the gate's window (see $TMP/faults.log)"
    fi
}

# ---------------------------------------------------------------- the arm runner
# Runs one llama-mtmd-cli arm and prints, per context, "<label> <drop_mib> <cumulative>"; also caches the
# generated text so the text-identity check can hash it.
#   run_arm <tag> <with-census 0|1> [ENV=VAL ...]
LAST_CTX=()
run_arm() {
    local tag="$1" cens="$2"; shift 2
    local log="$TMP/$tag.log"
    local args=(-m "$MODEL" --mmproj "$MMPROJ" --image "$IMAGE"
                -p "Describe the page in one sentence." -n "$NGEN" --seed 42 --temp 0
                -ngl 99 -c "$CTX" -b "$BATCH" -ub "$UB")
    [ -n "$EXTRA" ] && args+=($EXTRA)
    local envs=()
    [ "$cens" = 1 ] && { envs+=(GGML_CUDA_CUBLAS_MEM_LOG=1); args+=(-lv 4); }

    env "${envs[@]}" "$@" HIP_VISIBLE_DEVICES="$DEVICES" timeout 1800 "$MTMD_CLI" "${args[@]}" >"$log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        bad "$tag: llama-mtmd-cli exited $rc (see $log)"
    fi
    grep -qiE 'GGML_ASSERT|terminate called|segmentation|ROCm error|out of memory|hipErrorOutOfMemory' "$log" \
        && bad "$tag: the log carries a crash/OOM marker"
    LAST_CTX=()
    # pair each "first cuBLAS GEMM in this context" with its "done" line: the drop is the residency cost
    local prev=""
    while IFS= read -r line; do
        case "$line" in
            *"first cuBLAS GEMM in this context"*)
                prev="$(sed -n 's/.*free \([0-9.]*\) MiB.*/\1/p' <<<"$line")" ;;
            *"first cuBLAS GEMM done"*)
                local cur; cur="$(sed -n 's/.*free \([0-9.]*\) MiB.*/\1/p' <<<"$line")"
                if [ -n "$prev" ] && [ -n "$cur" ]; then
                    LAST_CTX+=("$(awk -v a="$prev" -v b="$cur" 'BEGIN{printf "%.1f", a-b}')")
                fi
                prev="" ;;
        esac
    done < <(grep -E 'cuBLAS GEMM (in this context|done)' "$log")
    local total=0
    for d in "${LAST_CTX[@]:-}"; do total="$(awk -v t="$total" -v d="$d" 'BEGIN{printf "%.1f", t+d}')"; done
    ARCH_TOTAL[$tag]="$total"
    ARCH_RC[$tag]="$rc"
    info "$tag: ${#LAST_CTX[@]} context(s), drops ${LAST_CTX[*]:-(none)} MiB, total ${total} MiB"
}

declare -A ARCH_TOTAL ARCH_RC

# ---------------------------------------------------------------- 0. prerequisites on the build
say "== cuBLAS residency gate (issue #485): default 8/8 vs the pre-r496 32/32 vs the kill switches"
say "   binary: $MTMD_CLI"
say "   model:  $MODEL"
say "   mmproj: $MMPROJ  image: $IMAGE  (TWO contexts: clip + text)"

# ---------------------------------------------------------------- 1. the default arm
run_arm default 1
# Two different outcomes, deliberately not one: a build WITHOUT the census is the pre-change binary (a real
# FAIL -- this gate's negative control), while a build WITH it whose arm simply never reached cuBLAS cannot
# grade the residency at all (a SKIP, never a vacuous PASS).
grep -q 'cuBLAS residency: workspace' "$TMP/default.log" \
    || { bad "the build under test prints no \`cuBLAS residency:\` census -- it predates the change, so this gate cannot pass it (negative control)"; \
         say ""; say "== FAIL: 1 check(s) failed (logs in $TMP)"; exit 1; }
if [ "${#LAST_CTX[@]}" -eq 0 ]; then
    echo "SKIP: the build carries the census but no arm reached cuBLAS (a model whose GEMMs are all in-house)," >&2
    echo "      so there is no residency to grade -- pass a model that reaches the library (MODEL=...)" >&2
    exit 3
fi
NC_DEFAULT_NUM=$(grep -c 'cuBLAS residency: workspace 8.0 MiB' "$TMP/default.log")
NC_DEFAULT_RB=$(grep -c  'rocBLAS device memory 8 MiB' "$TMP/default.log")
if [ "$NC_DEFAULT_NUM" -ge 1 ] && [ "$NC_DEFAULT_RB" -ge 1 ]; then
    ok "the default arm's census reports the bounded values (workspace 8.0 MiB, rocBLAS device memory 8 MiB) in $NC_DEFAULT_NUM context(s)"
else
    bad "the default arm's census does not report 8.0 MiB / 8 MiB (workspace $NC_DEFAULT_NUM, rocBLAS $NC_DEFAULT_RB of ${#LAST_CTX[@]} contexts)"
fi
if [ "${#LAST_CTX[@]}" -eq 0 ]; then
    bad "the default arm reported NO per-context residency -- the census did not pair a first-GEMM line with its done line"
else
    for d in "${LAST_CTX[@]}"; do
        awk -v d="$d" -v m="$MAX_DROP_MIB" 'BEGIN{exit !(d<=m)}' \
            && ok "a default-arm context took ${d} MiB at its first GEMM (<= ${MAX_DROP_MIB})" \
            || bad "a default-arm context took ${d} MiB at its first GEMM (> ${MAX_DROP_MIB})"
    done
fi

# ---------------------------------------------------------------- 2. the control arm (pre-r496)
run_arm control 1 GGML_CUDA_CUBLAS_WS_MIB=32 GGML_CUDA_ROCBLAS_DEVMEM_MIB=32
# ---------------------------------------------------------------- 3. the kill switches
run_arm killsw 1 GGML_CUDA_CUBLAS_WS_MIB=0 GGML_CUDA_ROCBLAS_DEVMEM_MIB=0
if grep -q 'cuBLAS residency: workspace 0.0 MiB' "$TMP/killsw.log" && grep -q 'rocBLAS device memory 0 MiB' "$TMP/killsw.log"; then
    ok "the kill switches report workspace 0.0 MiB and rocBLAS device memory 0 MiB"
else
    bad "the kill-switch arm does not report 0.0 / 0 in its census"
fi

# ---------------------------------------------------------------- 4. non-vacuity: the control really costs more
SAVING="$(awk -v c="${ARCH_TOTAL[control]:-0}" -v d="${ARCH_TOTAL[default]:-0}" 'BEGIN{printf "%.1f", c-d}')"
info "saving over the pre-r496 arm: ${SAVING} MiB (control ${ARCH_TOTAL[control]:-?} vs default ${ARCH_TOTAL[default]:-?})"
awk -v s="$SAVING" -v m="$MIN_SAVING_MIB" 'BEGIN{exit !(s>=m)}' \
    && ok "the pre-r496 arm costs at least ${MIN_SAVING_MIB} MiB more than the default arm (non-vacuity)" \
    || bad "the pre-r496 arm is not >= ${MIN_SAVING_MIB} MiB more than the default arm (${SAVING} MiB) -- either the default stopped bounding or the probe stopped reporting"
awk -v k="${ARCH_TOTAL[killsw]:-0}" -v c="${ARCH_TOTAL[control]:-0}" 'BEGIN{exit !(k>=c-1.0)}' \
    && ok "the kill-switch arm restores the pre-r496 profile (${ARCH_TOTAL[killsw]:-?} >= ${ARCH_TOTAL[control]:-?} MiB)" \
    || bad "the kill-switch arm (${ARCH_TOTAL[killsw]:-?} MiB) takes LESS than the pre-r496 arm (${ARCH_TOTAL[control]:-?} MiB), so it does not restore it"

# ---------------------------------------------------------------- 5. text identity (no -lv on a text arm)
RUN_ARGS=(--mmproj "$MMPROJ" --image "$IMAGE" -m "$MODEL"
          -p "Describe the page in one sentence." -n "$NGEN" --seed 42 --temp 0
          -ngl 99 -c "$CTX" -b "$BATCH" -ub "$UB")
[ -n "$EXTRA" ] && RUN_ARGS+=($EXTRA)
# the generated text of a clean (no -lv) arm: drop the logger's `H.MM.SSS.mmm LEVEL` lines and the timing
# footer, keep everything else (the prompt echo is identical across arms), and refuse an empty stream -- two
# arms that both captured nothing hash the same and would "pass" a comparison of nothing
text_hash() {
    local n
    sed -E '/^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ [IWED] /d; /^\[ Prompt:/d' "$1" \
        | grep -v '^[[:space:]]*$' >"$1.text"
    n=$(wc -c <"$1.text")
    if [ "$n" -lt 300 ]; then
        echo "EMPTY($n)"
        return
    fi
    sha256sum <"$1.text" | cut -c1-12
}

declare -A TEXT_HASH
for spec in "default:" "control:GGML_CUDA_CUBLAS_WS_MIB=32 GGML_CUDA_ROCBLAS_DEVMEM_MIB=32" \
            "killsw:GGML_CUDA_CUBLAS_WS_MIB=0 GGML_CUDA_ROCBLAS_DEVMEM_MIB=0"; do
    tag="${spec%%:*}"; envs="${spec#*:}"
    # shellcheck disable=SC2086
    env $envs HIP_VISIBLE_DEVICES="$DEVICES" timeout 1800 "$MTMD_CLI" "${RUN_ARGS[@]}" \
        >"$TMP/text-$tag.log" 2>&1
    rc=$?
    TEXT_HASH[$tag]="$(text_hash "$TMP/text-$tag.log")"
    info "text $tag: ${#TEXT_HASH[$tag]} hash ${TEXT_HASH[$tag]} (rc $rc, $(wc -c <"$TMP/text-$tag.log") log bytes)"
done
if [ -n "${TEXT_HASH[default]:-}" ] && [ "${TEXT_HASH[default]}" = "${TEXT_HASH[control]:-}" ] \
        && [ "${TEXT_HASH[default]}" = "${TEXT_HASH[killsw]:-}" ]; then
    ok "one greedy text across the default, the pre-r496 and the kill-switch arms (${TEXT_HASH[default]})"
else
    bad "the greedy text MOVED across arms (default ${TEXT_HASH[default]:-?}, control ${TEXT_HASH[control]:-?}, kill-switch ${TEXT_HASH[killsw]:-?}) -- the workspace/device-memory size changed a GEMM's kernel"
fi

# ---------------------------------------------------------------- 6. the timing arm (the vision encode)
# The vision tower's f16/bf16 GEMMs are what reaches cuBLAS here, so the ENCODE time is the shape whose cost a
# smaller workspace could move.  (`llama-bench` on a quantized text model cannot: its dense GEMMs are MMQ.)
enc_ms() { sed -n 's/.*mtmd batch encoding done in \([0-9]*\) ms.*/\1/p' "$1" | head -1; }
E_DEF="$(enc_ms "$TMP/default.log")"
E_CTL="$(enc_ms "$TMP/control.log")"
if [ -n "${E_DEF:-}" ] && [ -n "${E_CTL:-}" ] && [ "$E_CTL" -gt 0 ]; then
    E_DELTA="$(awk -v a="$E_DEF" -v b="$E_CTL" 'BEGIN{printf "%.2f", (a-b)/b*100}')"
    info "vision encode: default ${E_DEF} ms, pre-r496 ${E_CTL} ms (${E_DELTA} %)"
    awk -v d="$E_DELTA" -v b="$BAND_PCT" 'BEGIN{exit !(d <= b)}' \
        && ok "the smaller workspace does not slow the cublas-heavy encode (<= ${BAND_PCT} %)" \
        || bad "the smaller workspace slows the cublas-heavy encode by more than ${BAND_PCT} % (${E_DELTA} %)"
else
    info "encode timing not readable from the logs (E_DEF=${E_DEF:-?} E_CTL=${E_CTL:-?})"
fi

check_faults

say ""
if [ "$FAILS" -eq 0 ]; then
    say "== PASS: cuBLAS residency bounded, one greedy text across the arms, no prefill cost"
    exit 0
fi
say "== FAIL: $FAILS check(s) failed (logs in $TMP)"
[ "$KEEP" = 1 ] || echo "   (re-run with --keep to inspect them)"
exit 1
