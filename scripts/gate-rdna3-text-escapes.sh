#!/usr/bin/env bash
# The RDNA3_0 build-time escape gate (blocks 00/01/03/04, r405, GitHub issues #401 / #403; PR #619 r613).
#
# WHY THIS EXISTS
#   Three default-on RDNA3_0 kernel choices are measured wins that are NOT bit-identical to the kernel they
#   replaced, so each moves that arch's greedy text once:
#     * the dense Q5_K 32-element (VDR 4) `mmvq` dot product (r368; `-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2` restores
#       the 16-element form, i.e. every gfx1100 build before r368),
#     * the head-256 upstream-#31746 attention config row (`nbatch_fa` 64 -> 32; `-DGGML_HIP_FA_RDNA3_Q256_REG`
#       restores the generic Q-in-registers row, i.e. every gfx1100 build before r372), and
#     * the iq4_nl KV dequant in-register loader (`-DGGML_HIP_RDNA3_IQ4NL_SCALAR` restores the scalar codebook
#       loader, i.e. the pre-r613 arithmetic, PR #619).
#   All three decisions are compile-time on BOTH sides (the device dispatch and the host K-split read one macro), so
#   there is no env var and no census: the ONLY evidence that an escape arm ran is (a) the define on the HIP
#   compile line and (b) its generated text.  That makes two failure modes worth a gate:
#     * a RELEASE build silently carrying a cached `-D...=ON` (cmake caches options, so a build directory that
#       was once configured for an A/B keeps the escape for ever -- the release would ship the slow arithmetic
#       and no text arm would notice, because the text is deterministic either way), and
#     * a VACUOUS arm ("the escape changed nothing") where the define never reached the compiler, which reads
#       exactly like "the escape is inert on this prompt".
#
# WHAT IT CHECKS
#   A. CONFIGURATION (`--build-dir`, always).  Reads the HIP backend's own `flags.make` and reports which escapes
#      are compiled in, then asserts the requested arm:
#          --arm default   no escape may be defined (the shipped configuration)
#          --arm q5k       GGML_HIP_RDNA3_Q5K_DENSE_VDR2 defined
#          --arm fa        GGML_HIP_FA_RDNA3_Q256_REG defined
#          --arm iq4nl     GGML_HIP_RDNA3_IQ4NL_SCALAR defined
#          --arm both      q5k + fa defined
#          --arm all       all three defined
#      A request that the build does not satisfy FAILS: that is the non-vacuity check, because every later
#      assertion would otherwise pass on the wrong binary.
#   B. THE OPS (always, one device).  `test-backend-ops test -o MUL_MAT -p type_a=q5_K`,
#      `test-backend-ops test -o FLASH_ATTN_EXT -p hsk=256` and `-o FLASH_ATTN_EXT -p type_K=iq4_nl` must pass in
#      the arm under test -- the escape compiles an older kernel and must still be correct, and the escape arm of
#      one flag keeps the OTHER kernels, so the op points are run in every arm.
#   C. THE TEXT (`--ab OTHER_BUILD --model M [--prompt-file F] [--kv TYPE] [--ctx N] [--anchor SHA]`).  Runs one
#      same-seed greedy arm with THIS build and one with OTHER_BUILD and asserts (1) this build's hash equals
#      `--anchor` when given, i.e. the default arm is the recorded reference, and (2) the two hashes DIFFER -- an
#      escape that moves no token on the arm's own documented prompt is not reproducing the pre-change arithmetic.
#      The anchor belongs to the caller because it is a per-release, per-model value (`WORKLOG.md`), never a
#      constant in a script.  `--kv` selects the cache type (default f16); `iq4nl` needs a long prompt (the
#      loader's occupancy change moves the KV split from depth ~8K) and `--kv iq4_nl`.  When the escape is a
#      reordering whose greedy text may not flip on a prompt, `--probe-width P` runs `test-logits-width-probe` on
#      both builds (same prompt, `KV=$KV`) and requires both width-purity PASS and a DIFFERENT flat row-0 hash.
#   D. `--self-test`.  Runs A against a synthetic `flags.make` fixture in seven states and requires the verdicts
#      the checks above claim (a `--arm fa` request against a default fixture must FAIL, etc.), so the gate cannot
#      silently degrade into "print the flags and exit 0".
#
# Usage:
#   ./scripts/gate-rdna3-text-escapes.sh [--build-dir DIR] [--arm default|q5k|fa|iq4nl|both|all]
#                                        [--ab DIR --model GGUF [--prompt-file F] [--kv TYPE] [--ctx N] [--probe-width P] [--anchor SHA]]
#                                        [--self-test]
#   --build-dir   the HIP build to inspect (default: ../llama.cpp/build-rocm)
#   --ab          a SECOND build to compare text against (its flags are reported, not asserted)
#   --prompt-file the text arm's prompt (default: prompts/code-reasoning-mixed.txt, 296 tokens).  It must be LONG
#                 ENOUGH to reach the kernel under test: the q5k/fa points need n_q > 32/ncols2 (a prompt over
#                 -ub 128's first chunk) and a KV extent that is a multiple of 256; the iq4nl loader needs a deep
#                 cache (~8K+ tokens) with `--kv iq4_nl`.  A short prompt never fires it, and the A/B would then
#                 "pass" as an inert arm.
#   --kv          K/V cache type for the text arm (default f16; use iq4_nl for --arm iq4nl)
#   --ctx         context size for the text arm (default 4096; raise for a deep iq4_nl prompt)
#   --probe-width P  compare the width-probe flat row-0 hash of the two builds (P = prefix tokens)
#
# Exit: 0 PASS, 1 FAIL, 2 usage/prerequisite.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$REPO_DIR/../llama.cpp/build-rocm"
ARM="default"
AB_DIR=""
MODEL=""
PROMPT=""
PROMPT_FILE="$REPO_DIR/prompts/code-reasoning-mixed.txt"
KV="f16"
CTX="4096"
PROBE_WIDTH=""
ANCHOR=""
SELF_TEST=0

while [ $# -gt 0 ]; do
    case "$1" in
        --build-dir) BUILD_DIR="$2"; shift 2 ;;
        --arm)       ARM="$2"; shift 2 ;;
        --ab)        AB_DIR="$2"; shift 2 ;;
        --model)     MODEL="$2"; shift 2 ;;
        --prompt)    PROMPT="$2"; shift 2 ;;
        --prompt-file) PROMPT_FILE="$2"; shift 2 ;;
        --kv)        KV="$2"; shift 2 ;;
        --ctx)       CTX="$2"; shift 2 ;;
        --probe-width) PROBE_WIDTH="$2"; shift 2 ;;
        --anchor)    ANCHOR="$2"; shift 2 ;;
        --self-test) SELF_TEST=1; shift ;;
        -h|--help) sed -n '2,50p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "ERROR: unknown argument: $1 (try --help)" >&2; exit 2 ;;
    esac
done

FAILS=0
ok()   { echo "  ok: $*"; }
bad()  { echo "  FAIL: $*" >&2; FAILS=$((FAILS + 1)); }
note() { echo "  $*"; }

# ---- the flag reader (also used by --self-test on a fixture) -----------------------------------------------
# Prints two lines: the escape state as "Q5K=" / "FA=" booleans, from a flags.make.
flags_state() {
    local f="$1"
    local q5k=0 fa=0 iq4=0
    [ -f "$f" ] || { echo "MISSING"; return 0; }
    grep -q 'GGML_HIP_RDNA3_Q5K_DENSE_VDR2' "$f" && q5k=1
    grep -q 'GGML_HIP_FA_RDNA3_Q256_REG'    "$f" && fa=1
    grep -q 'GGML_HIP_RDNA3_IQ4NL_SCALAR'   "$f" && iq4=1
    echo "Q5K=$q5k FA=$fa IQ4=$iq4"
}

# The verdict for a requested arm against a state line.  Echoes "" when satisfied, else a reason.
arm_verdict() { # <state> <arm>
    local state="$1" arm="$2" q5k fa iq4
    case "$state" in
        MISSING) echo "no flags.make (not a configured HIP build)"; return 0 ;;
    esac
    q5k=$(printf '%s' "$state" | sed -n 's/.*Q5K=\([01]\).*/\1/p')
    fa=$(printf  '%s' "$state" | sed -n 's/.*FA=\([01]\).*/\1/p')
    iq4=$(printf '%s' "$state" | sed -n 's/.*IQ4=\([01]\).*/\1/p')
    case "$arm" in
        default) [ "$q5k" = 0 ] && [ "$fa" = 0 ] && [ "$iq4" = 0 ] || echo "the shipped default must define NO escape (found Q5K=$q5k FA=$fa IQ4=$iq4)" ;;
        q5k)     [ "$q5k" = 1 ] || echo "--arm q5k, but GGML_HIP_RDNA3_Q5K_DENSE_VDR2 is not on the compile line" ;;
        fa)      [ "$fa"  = 1 ] || echo "--arm fa, but GGML_HIP_FA_RDNA3_Q256_REG is not on the compile line" ;;
        iq4nl)   [ "$iq4" = 1 ] || echo "--arm iq4nl, but GGML_HIP_RDNA3_IQ4NL_SCALAR is not on the compile line" ;;
        both)    { [ "$q5k" = 1 ] && [ "$fa" = 1 ]; } || echo "--arm both, but the compile line reads Q5K=$q5k FA=$fa" ;;
        all)     { [ "$q5k" = 1 ] && [ "$fa" = 1 ] && [ "$iq4" = 1 ]; } || echo "--arm all, but the compile line reads Q5K=$q5k FA=$fa IQ4=$iq4" ;;
        *)       echo "unknown arm '$arm'" ;;
    esac
    return 0
}

if [ "$SELF_TEST" = 1 ]; then
    echo "== self-test: the arm verdicts (a gate that cannot fail a wrong arm is not a gate)"
    d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
    : > "$d/none.make"
    echo 'HIP_DEFINES = -DGGML_HIP_GRAPHS' > "$d/none.make"
    echo 'HIP_DEFINES = -DGGML_HIP_RDNA3_Q5K_DENSE_VDR2' > "$d/q5k.make"
    echo 'HIP_DEFINES = -DGGML_HIP_FA_RDNA3_Q256_REG'    > "$d/fa.make"
    echo 'HIP_DEFINES = -DGGML_HIP_RDNA3_IQ4NL_SCALAR'   > "$d/iq4nl.make"
    echo 'HIP_DEFINES = -DGGML_HIP_RDNA3_Q5K_DENSE_VDR2 -DGGML_HIP_FA_RDNA3_Q256_REG' > "$d/both.make"
    echo 'HIP_DEFINES = -DGGML_HIP_RDNA3_Q5K_DENSE_VDR2 -DGGML_HIP_FA_RDNA3_Q256_REG -DGGML_HIP_RDNA3_IQ4NL_SCALAR' > "$d/all.make"
    expect() { # <fixture> <arm> <should-fail:0|1>
        local v; v=$(arm_verdict "$(flags_state "$1")" "$2")
        if [ "$3" = 0 ]; then
            [ -z "$v" ] && ok "$(basename "$1") vs --arm $2 accepted" || bad "$(basename "$1") vs --arm $2 rejected: $v"
        else
            [ -n "$v" ] && ok "$(basename "$1") vs --arm $2 rejected ($v)" || bad "$(basename "$1") vs --arm $2 WRONGLY accepted"
        fi
    }
    expect "$d/none.make"  default 0
    expect "$d/none.make"  fa      1
    expect "$d/none.make"  q5k     1
    expect "$d/none.make"  iq4nl   1
    expect "$d/q5k.make"   q5k     0
    expect "$d/q5k.make"   default 1
    expect "$d/q5k.make"   fa      1
    expect "$d/q5k.make"   iq4nl   1
    expect "$d/fa.make"    fa      0
    expect "$d/fa.make"    q5k     1
    expect "$d/fa.make"    iq4nl   1
    expect "$d/iq4nl.make" iq4nl   0
    expect "$d/iq4nl.make" default 1
    expect "$d/iq4nl.make" q5k     1
    expect "$d/both.make"  both    0
    expect "$d/both.make"  fa      0
    expect "$d/both.make"  q5k     0
    expect "$d/both.make"  iq4nl   1
    expect "$d/both.make"  all     1
    expect "$d/all.make"   all     0
    expect "$d/all.make"   default 1
    expect "$d/all.make"   both    0
    expect "$d/all.make"   iq4nl   0
    expect "$d/nonexistent.make" default 1
    [ "$FAILS" -eq 0 ] && { echo "PASS (self-test)"; exit 0; } || { echo "FAIL (self-test)"; exit 1; }
fi

FLAGS="$BUILD_DIR/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/flags.make"
STATE="$(flags_state "$FLAGS")"
echo "== $BUILD_DIR"
note "escapes on the HIP compile line: $STATE"
v=$(arm_verdict "$STATE" "$ARM"); [ -z "$v" ] && ok "--arm $ARM satisfied" || bad "$v"

# ---- B. the op points, in this arm -------------------------------------------------------------------
BIN="$BUILD_DIR/bin"
if [ ! -x "$BIN/test-backend-ops" ]; then
    note "no test-backend-ops in $BIN: op checks skipped (pass --build-dir)" 
else
    for spec in "MUL_MAT:type_a=q5_K" "FLASH_ATTN_EXT:hsk=256" "FLASH_ATTN_EXT:type_K=iq4_nl"; do
        op=${spec%%:*}; p=${spec#*:}
        if HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0} "$BIN/test-backend-ops" test -o "$op" -p "$p" >/tmp/gate-rdna3-esc."$op".log 2>&1; then
            ok "test-backend-ops -o $op -p $p"
        else
            bad "test-backend-ops -o $op -p $p (log: /tmp/gate-rdna3-esc.$op.log)"
        fi
    done
fi

# ---- C. the text A/B --------------------------------------------------------------------------------------
text_hash() { # <build-dir> -> the 12-hex GENERATED-text hash scripts/extract-generated.py prints
    local dir="$1" out log
    log=$(mktemp); out=$(mktemp)
    local prompt_args
    if [ -n "$PROMPT" ]; then prompt_args=(-p "$PROMPT"); else prompt_args=(-f "$PROMPT_FILE"); fi
    HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0} "$dir/bin/llama-cli" \
        -m "$MODEL" -ngl 99 -sm layer -c "$CTX" -b 128 -ub 128 -t 8 -ctk "$KV" -ctv "$KV" --seed 42 --temp 0 \
        --no-display-prompt --single-turn "${prompt_args[@]}" -n 96 > "$log" 2>&1 \
        || { rm -f "$log" "$out"; echo "ERR"; return 0; }
    python3 "$REPO_DIR/scripts/extract-generated.py" "$log" > "$out" 2>/dev/null || true
    # "<N> chars sha=<12 hex>": print the hash, and refuse an empty text (it would hash "identically" for ever)
    if grep -qE '^0 chars' "$out"; then echo "EMPTY"; else sed -n 's/.*sha=\([0-9a-f]*\).*/\1/p' "$out" | head -1; fi
    rm -f "$log" "$out"
}

probe_hash() { # <build-dir> <P> -> arm=flat row-0 hash, or ERR if width purity fails
    local dir="$1" P="$2" out=()
    mapfile -t out < <(HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0} KV="$KV" FA=1 "$dir/bin/test-logits-width-probe" "$MODEL" "$PROMPT_FILE" "$P" 512 2>&1)
    if ! printf '%s\n' "${out[@]}" | grep -q '^width_purity=PASS'; then echo ERR; return 0; fi
    printf '%s\n' "${out[@]}" | sed -n "s/^arm=flat P=$P row0_row1_hashes: 1:\([0-9a-f]*\)\/.*/\1/p" | head -1
}

if [ -n "$AB_DIR" ]; then
    [ -n "$MODEL" ] || { echo "ERROR: --ab needs --model" >&2; exit 2; }
    abs="$AB_DIR/ggml/src/ggml-hip/CMakeFiles/ggml-hip.dir/flags.make"
    echo "== A/B against $AB_DIR"
    note "other build's escapes: $(flags_state "$abs")"
    if [ -n "$PROBE_WIDTH" ]; then
        a=$(probe_hash "$BUILD_DIR" "$PROBE_WIDTH"); b=$(probe_hash "$AB_DIR" "$PROBE_WIDTH")
    else
        a=$(text_hash "$BUILD_DIR"); b=$(text_hash "$AB_DIR")
    fi
    note "this build: $a   other build: $b"
    if [ "$a" = "ERR" ] || [ "$b" = "ERR" ]; then
        bad "a llama-cli text arm failed (model path, or one build is not runnable)"
    elif [ "$a" = "EMPTY" ] || [ "$b" = "EMPTY" ] || [ -z "$a" ] || [ -z "$b" ]; then
        bad "a text arm generated nothing (the extraction found no generated span)"
    else
        if [ -n "$ANCHOR" ]; then
            [ "$a" = "$ANCHOR" ] && ok "this build reproduces the recorded anchor $ANCHOR" \
                                 || bad "this build reads $a, not the recorded anchor $ANCHOR"
        fi
        [ "$a" != "$b" ] && ok "the escape moves the oracle ($a -> $b)" \
                         || bad "the escape moved NO oracle: either the define never reached the compiler, or the prompt has no near-tie -- try the prompt the release record names"
    fi
fi

if [ "$FAILS" -eq 0 ]; then echo "PASS"; exit 0; else echo "FAIL ($FAILS)"; exit 1; fi
