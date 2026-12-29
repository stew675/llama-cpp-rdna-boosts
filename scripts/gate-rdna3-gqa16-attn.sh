#!/usr/bin/env bash
# RDNA3_0 head-128 GQA-16 q8_0 attention + DFlash-2 conv fusion gate (gate 84; contributor PR #646, r638).
#
# WHY THIS EXISTS
#   Block `0016` adds a RDNA3_0 GQA-16 WMMA attention kernel for head 128 / q8_0 K/V (prefill Q >= 192,
#   decode/verify and short-read Q <= 48; `GGML_CUDA_PP_ATTN_RDNA3=0` / `GGML_CUDA_DEC_ATTN_RDNA3=0`) and a one-launch
#   DFlash-2 dynamic-convolution fusion (`GGML_CUDA_FUSE_DFLASH_CONV`, default RDNA3_0, `=1` every device).
#   The attention kernel is a numeric family switch (KLD points in `scripts/numeric-defaults.tsv`), so the
#   oracles here are: the op matrix (including finite packed-mask biases, derived masks and prefill widths),
#   width purity (the decode key partition must not move with the padded KV extent or the query width), and
#   greedy plain == draft-dflash2 text.  The conv fusion is bit-identical: its trace census must fire, its
#   kill switch must silence it, and default == kill-switch text.
#
# WHAT IT CHECKS
#   arch detection   `-lv 4` smoke on `MODEL` names the device
#   gfx1100:
#     conv census    `GGML_CUDA_FUSE_TRACE=1` default logs `FUSE_TRACE DFLASH_CONV`; `GGML_CUDA_FUSE_DFLASH_CONV=0` logs none
#     greedy text    plain == draft-dflash2 default == draft-dflash2 `GGML_CUDA_FUSE_DFLASH_CONV=0` (one hash)
#     width probe    test-logits-width-probe KV=q8_0 P=4096 ub=512 PASS (flat + boundary; width purity)
#     iq4_nl opt-in  `GGML_CUDA_ATTN_RDNA3_IQ4NL` defaults OFF: the width probe KV=iq4_nl passes on both
#                    the off and the opt-in arm, and the opt-in arm's hashes differ (proves it reached the
#                    kernel); `test-backend-ops -o FLASH_ATTN_EXT -p iq4_nl` passes with the opt-in on;
#                    the default iq4_nl greedy text equals `GGML_CUDA_PP_ATTN_RDNA3=0`.
#     op matrix      test-backend-ops -o FLASH_ATTN_EXT passes (includes the finite-mask-bias, derived and
#                    multi-stream cases added in r638, the iq4_nl cases added in r650, and the short-read
#                    Q=9..48 cases added in r687; the width probe stays the unchanged W=1..8 band)
#     switches       `GGML_CUDA_PP_ATTN_RDNA3=0` and `GGML_CUDA_DEC_ATTN_RDNA3=0` exits 0
#   other arch:
#     inert          default == `GGML_CUDA_PP_ATTN_RDNA3=0` == `GGML_CUDA_DEC_ATTN_RDNA3=0` greedy text,
#                    and the iq4_nl greedy text is untouched by `GGML_CUDA_ATTN_RDNA3_IQ4NL=1`
#     conv opt-in    default trace logs no conv line; `GGML_CUDA_FUSE_DFLASH_CONV=1` logs one and reads the same text
#   every arm exits 0 and the GPU journal is clean (`--no-faults` skips)
#
# Usage: ./gate-rdna3-gqa16-attn.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI (default ~/llama.cpp/build-rocm/bin/llama-cli), BIN, MODEL, DRAFTER, PROMPT,
#        GPU (default 0), NGEN (32), PROMPT_TEXT
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
BIN="${BIN:-$(dirname "$LLAMA_CLI")}"
MODEL="${MODEL:-/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
DRAFTER="${DRAFTER-/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
PROMPT_TEXT="${PROMPT_TEXT:-The capital of France is}"
GPU="${GPU:-0}"
NGEN="${NGEN:-32}"
FAULTS=1
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        --keep) KEEP=1; shift ;;
        -h|--help) sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -x "$BIN/test-backend-ops" ] || die "no test-backend-ops in $BIN"
[ -x "$BIN/test-logits-width-probe" ] || die "no test-logits-width-probe in $BIN"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$DRAFTER" ] || die "no drafter at $DRAFTER"
[ -f "$PROMPT" ] || die "no prompt at $PROMPT"
command -v python3 >/dev/null || die "python3 is required"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
need() { grep -Eq "$1" "$2" && pass "$3" || fail "$3"; }
forbid() { grep -Eq "$1" "$2" && fail "$3" || pass "$3"; }

plain_arm() { # out [env...]
    local out="$1"; shift
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 "$@" timeout 300 "$LLAMA_CLI" \
        -m "$MODEL" -ngl 99 -c 2048 -b 512 -ub 256 -fa on -ctk q8_0 -ctv q8_0 \
        -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn > "$out" 2>&1
}
iq4_arm() { # out [env...]
    local out="$1"; shift
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 "$@" timeout 300 "$LLAMA_CLI" \
        -m "$MODEL" -ngl 99 -c 2048 -b 512 -ub 256 -fa on -ctk iq4_nl -ctv iq4_nl \
        -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn > "$out" 2>&1
}
draft_arm() { # out [env...]
    local out="$1"; shift
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 "$@" timeout 300 "$LLAMA_CLI" \
        -m "$MODEL" -md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-n-max 3 \
        -ngl 99 -c 2048 -b 512 -ub 256 -fa on -ctk q8_0 -ctv q8_0 \
        -p "$PROMPT_TEXT" -n "$NGEN" --seed 42 --temp 0 --no-display-prompt --single-turn > "$out" 2>&1
}
trace_arm() { # out [env...]
    local out="$1"; shift
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 GGML_CUDA_FUSE_TRACE=1 "$@" timeout 300 "$LLAMA_CLI" \
        -m "$MODEL" -md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-n-max 3 \
        -ngl 99 -c 2048 -b 512 -ub 256 -fa on -ctk q8_0 -ctv q8_0 \
        -p "$PROMPT_TEXT" -n 8 --seed 42 --temp 0 --no-display-prompt --single-turn -lv 4 > "$out" 2>&1
}
hash_of() { python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p'; }

echo "==> RDNA3_0 GQA-16 attention + DFlash conv gate (gate 84)"
echo "    cli=$LLAMA_CLI model=$MODEL drafter=$DRAFTER gpu=$GPU logs=$TMP"

trace_arm "$TMP/trace-default.log" || fail "default trace arm exit"
ARCH="$(grep -oE 'gfx[0-9]{4}' "$TMP/trace-default.log" | head -1)"
echo "    arch=${ARCH:-unknown}"

if [ "$ARCH" = "gfx1100" ]; then
    need 'FUSE_TRACE DFLASH_CONV' "$TMP/trace-default.log" "default logs DFLASH_CONV conv trace"
    trace_arm "$TMP/trace-off.log" GGML_CUDA_FUSE_DFLASH_CONV=0 || fail "conv-off trace arm exit"
    forbid 'FUSE_TRACE DFLASH_CONV' "$TMP/trace-off.log" "conv kill switch logs no DFLASH_CONV trace"

    draft_arm "$TMP/draft-default.log" || fail "draft default arm exit"
    draft_arm "$TMP/draft-conv-off.log" GGML_CUDA_FUSE_DFLASH_CONV=0 || fail "draft conv-off arm exit"
    plain_arm "$TMP/plain.log" || fail "plain arm exit"
    H_P="$(hash_of "$TMP/plain.log")"
    H_D="$(hash_of "$TMP/draft-default.log")"
    H_C="$(hash_of "$TMP/draft-conv-off.log")"
    echo "    text hashes: plain=$H_P draft=$H_D conv-off=$H_C"
    if [ -n "$H_D" ] && [ "$H_P" = "$H_D" ] && [ "$H_D" = "$H_C" ]; then
        pass "greedy plain == draft == conv-off ($H_D)"
    else
        fail "greedy plain/draft/conv-off text differs or is empty"
    fi

    echo "-- width probe (P=4096, ub=512, KV=q8_0)"
    if env HIP_VISIBLE_DEVICES="$GPU" KV=q8_0 timeout 600 "$BIN/test-logits-width-probe" "$MODEL" "$PROMPT" 4096 512 > "$TMP/probe.log" 2>&1 \
            && grep -q '^width_purity=PASS' "$TMP/probe.log"; then
        pass "width probe PASS (decode key partition is width/padded-extent invariant)"
    else
        fail "width probe FAIL"
    fi

    echo "-- iq4_nl opt-in (GGML_CUDA_ATTN_RDNA3_IQ4NL, default OFF)"
    if env HIP_VISIBLE_DEVICES="$GPU" KV=iq4_nl timeout 600 "$BIN/test-logits-width-probe" "$MODEL" "$PROMPT" 4096 512 > "$TMP/probe-iq4-off.log" 2>&1 \
            && grep -q '^width_purity=PASS' "$TMP/probe-iq4-off.log"; then
        pass "iq4_nl width probe PASS with the opt-in off (default)"
    else
        fail "iq4_nl width probe FAIL with the opt-in off"
    fi
    if env HIP_VISIBLE_DEVICES="$GPU" KV=iq4_nl GGML_CUDA_ATTN_RDNA3_IQ4NL=1 timeout 600 "$BIN/test-logits-width-probe" "$MODEL" "$PROMPT" 4096 512 > "$TMP/probe-iq4-on.log" 2>&1 \
            && grep -q '^width_purity=PASS' "$TMP/probe-iq4-on.log"; then
        pass "iq4_nl width probe PASS with GGML_CUDA_ATTN_RDNA3_IQ4NL=1"
    else
        fail "iq4_nl width probe FAIL with GGML_CUDA_ATTN_RDNA3_IQ4NL=1"
    fi
    if ! cmp -s <(grep '^arm=.*hash=' "$TMP/probe-iq4-off.log") <(grep '^arm=.*hash=' "$TMP/probe-iq4-on.log"); then
        pass "iq4_nl opt-in reaches the kernel (width-probe arm hashes move)"
    else
        fail "iq4_nl opt-in arm hashes are identical to the off arm (vacuous)"
    fi
    iq4_arm "$TMP/iq4-off.log" || fail "iq4_nl default arm exit"
    iq4_arm "$TMP/iq4-pp-off.log" GGML_CUDA_PP_ATTN_RDNA3=0 || fail "iq4_nl PP_ATTN_RDNA3=0 arm exit"
    iq4_arm "$TMP/iq4-on.log" GGML_CUDA_ATTN_RDNA3_IQ4NL=1 || fail "iq4_nl opt-in arm exit"
    H_I0="$(hash_of "$TMP/iq4-off.log")"
    H_IK="$(hash_of "$TMP/iq4-pp-off.log")"
    H_I1="$(hash_of "$TMP/iq4-on.log")"
    echo "    iq4_nl text hashes: default=$H_I0 pp-off=$H_IK opt-in=$H_I1"
    if [ -n "$H_I0" ] && [ "$H_I0" = "$H_IK" ]; then
        pass "iq4_nl default is inert (equals GGML_CUDA_PP_ATTN_RDNA3=0)"
    else
        fail "iq4_nl default differs from GGML_CUDA_PP_ATTN_RDNA3=0"
    fi
    if [ -n "$H_I1" ]; then
        pass "iq4_nl opt-in arm exits 0 with generated text ($H_I1)"
    else
        fail "iq4_nl opt-in arm produced no text"
    fi
    if env HIP_VISIBLE_DEVICES="$GPU" GGML_CUDA_ATTN_RDNA3_IQ4NL=1 timeout 1200 "$BIN/test-backend-ops" test -o FLASH_ATTN_EXT -p iq4_nl > "$TMP/op-iq4-on.log" 2>&1 \
            && grep -q 'tests passed' "$TMP/op-iq4-on.log" && ! grep -q 'ERR =' "$TMP/op-iq4-on.log"; then
        pass "FLASH_ATTN_EXT iq4_nl op matrix with the opt-in on"
    else
        fail "FLASH_ATTN_EXT iq4_nl op matrix with the opt-in on"
    fi

    echo "-- FLASH_ATTN_EXT op matrix"
    if env HIP_VISIBLE_DEVICES="$GPU" timeout 1200 "$BIN/test-backend-ops" test -o FLASH_ATTN_EXT > "$TMP/op.log" 2>&1 \
            && grep -q 'tests passed' "$TMP/op.log" && ! grep -q 'ERR =' "$TMP/op.log"; then
        pass "FLASH_ATTN_EXT op matrix"
    else
        fail "FLASH_ATTN_EXT op matrix"
    fi

    draft_arm "$TMP/pp-off.log" GGML_CUDA_PP_ATTN_RDNA3=0 || fail "PP_ATTN_RDNA3=0 arm exit"
    draft_arm "$TMP/dec-off.log" GGML_CUDA_DEC_ATTN_RDNA3=0 || fail "DEC_ATTN_RDNA3=0 arm exit"
    pass "attention kill switches exit 0"
else
    forbid 'FUSE_TRACE DFLASH_CONV' "$TMP/trace-default.log" "conv fusion is off by default on $ARCH"
    trace_arm "$TMP/trace-on.log" GGML_CUDA_FUSE_DFLASH_CONV=1 || fail "conv opt-in trace arm exit"
    need 'FUSE_TRACE DFLASH_CONV' "$TMP/trace-on.log" "GGML_CUDA_FUSE_DFLASH_CONV=1 logs the conv trace"
    plain_arm "$TMP/plain.log" || fail "plain arm exit"
    draft_arm "$TMP/draft-conv-on.log" GGML_CUDA_FUSE_DFLASH_CONV=1 || fail "draft conv-on arm exit"
    draft_arm "$TMP/draft-pp-off.log" GGML_CUDA_PP_ATTN_RDNA3=0 GGML_CUDA_DEC_ATTN_RDNA3=0 || fail "attention-off arm exit"
    iq4_arm "$TMP/iq4-off.log" || fail "other-arch iq4_nl default arm exit"
    iq4_arm "$TMP/iq4-on.log" GGML_CUDA_ATTN_RDNA3_IQ4NL=1 || fail "other-arch iq4_nl opt-in arm exit"
    H_P="$(hash_of "$TMP/plain.log")"
    H_D="$(hash_of "$TMP/draft-conv-on.log")"
    H_O="$(hash_of "$TMP/draft-pp-off.log")"
    H_I0="$(hash_of "$TMP/iq4-off.log")"
    H_I1="$(hash_of "$TMP/iq4-on.log")"
    echo "    text hashes: plain=$H_P conv-on=$H_D attn-off=$H_O iq4-off=$H_I0 iq4-on=$H_I1"
    if [ -n "$H_D" ] && [ "$H_P" = "$H_D" ] && [ "$H_D" = "$H_O" ]; then
        pass "non-RDNA3_0: attention switches inert and conv=1 bit-identical ($H_D)"
    else
        fail "non-RDNA3_0 neutrality differs or is empty"
    fi
    if [ -n "$H_I0" ] && [ "$H_I0" = "$H_I1" ]; then
        pass "non-RDNA3_0: iq4_nl opt-in is inert ($H_I0)"
    else
        fail "non-RDNA3_0: iq4_nl opt-in moved the text or is empty"
    fi
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU faults in the run window"
    fi
fi

if [ "$FAILED" = 0 ]; then
    echo "PASS (gate 84)"
    exit 0
else
    echo "FAIL (gate 84)"
    exit 1
fi
