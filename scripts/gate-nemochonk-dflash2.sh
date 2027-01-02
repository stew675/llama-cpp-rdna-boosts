#!/usr/bin/env bash
# NemoChonk DFlash/DFlash2 target-feature extraction gate (gate 101, r735, block 0012).
#
# WHY THIS EXISTS
#   A DFlash/DFlash2 draft reads the target's per-layer hidden inputs via
#   llama_set_embeddings_layer_inp(ctx_tgt, lid) (the draft's dflash.target_layers, e.g.
#   [33, 34, 35, 37, 38]).  The generic extraction path requires the target model's graph to
#   populate res->t_layer_inp[il] with shape {n_embd, n_tokens}, for both the host copy path and
#   the in-graph device buffer (build_layer_inp_dev).  NemoChonk's wide-residual trunk never did:
#   its l_out is the 3-stream residual, not the n_embd-wide pre-norm read the draft was trained
#   on.  A DFlash2 draft on a NemoChonk target therefore aborted during graph setup with
#   `GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null")` (llama-graph.cpp)
#   before any draft token was produced.
#
#   The reference extractor (RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2,
#   runtime/nemochonk-vllm.patch) takes:
#     * tap 0          = the unmodified embedding;
#     * tap il > 0     = layer.attention_wide_residual.read(residual_streams) before RMS norm;
#     * tap il == end  = the final wide-residual readout before output_norm.
#   NemoChonk's graph exports exactly those tensors only when cparams.embeddings_layer_inp[il] is
#   enabled, so the default no-draft graph and its node sequence are untouched.
#
# WHAT IT CHECKS  (every criterion HARD; 0 = PASS)
#   * draft device arm: `llama-cli -md <dflash2> --spec-type draft-dflash2 --spec-draft-n-max 7`
#     exits 0 with no abort/assert, and the `-lv 4` census logs
#       `DFlash extract_layers = [33, 34, 35, 37, 38]`,
#       `layer input buffer size = ... (5 layers)`,
#       `DFlash target features via device buffer`, and
#       draft acceptance > 0 (`#acc tokens` > 0).
#   * draft host arm (`LLAMA_DFLASH_DEV=0`): exits 0 with no abort/assert, the `-lv 4` census logs
#     `DFlash target features via host copies` and draft acceptance > 0.
#   * purity: same-seed temp-0 greedy text (no `-lv` on text arms) is byte-identical across
#     plain target, DFlash2 device, and DFlash2 host (a speculator may not move the model's text).
#   * pre-fix control (`PREFIX_BIN`, optional): the pre-fix binary's draft arm must FAIL (non-zero
#     or the layer-input assert), and its plain no-draft text must equal the candidate's plain text
#     (so the gated capture did not move the default no-draft path).  This is what makes the gate
#     non-vacuous against the pre-fix tree.
#   * GPU journal clean over the gate window (`--no-faults` skips).
#
# Usage: ./scripts/gate-nemochonk-dflash2.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI  (default ~/llama.cpp/build-rocm/bin/llama-cli)
#        MODEL      (default NemoChonk Nano-95B-A7B-Preview UD-Q4_K_XL shard 1)
#        DRAFTER    (default NemoChonk Nano-95B-A7B-Preview DFlash2 Q8_0 gguf)
#        PROMPT     (default a short ocean prompt)
#        GPU        (default 0)
#        CTX        (default 4096)
#        NGEN       (default 64)
#        TIMEOUT    (default 600)
#        PREFIX_BIN optional llama-cli binary from the pre-fix build (negative control)
#        KEEPOUT    optional output directory (with --keep)
#        FAULTS     set 0 to skip the GPU journal check (default 1)
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite error.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO_DIR/scripts/rocmlib.sh"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
MODEL="${MODEL:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
DRAFTER="${DRAFTER:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/dflash2/NemoChonk-Nano-95B-A7B-Preview-DFlash2-Q8_0.gguf}"
PROMPT="${PROMPT:-Write three short sentences about the ocean.}"
GPU="${GPU:-0}"
CTX="${CTX:-4096}"
NGEN="${NGEN:-64}"
TIMEOUT="${TIMEOUT:-600}"
PREFIX_BIN="${PREFIX_BIN:-}"
KEEPOUT="${KEEPOUT:-}"
FAULTS="${FAULTS:-1}"
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --no-faults) FAULTS=0; shift ;;
        --keep)      KEEP=1; shift ;;
        -h|--help)   sed -n '2,/^set -uo pipefail/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
die() { echo "ERROR: $*" >&2; exit 2; }
[ -x "$LLAMA_CLI" ] || die "no llama-cli at $LLAMA_CLI"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$DRAFTER" ] || die "no drafter at $DRAFTER"
[ -x "$REPO_DIR/scripts/extract-generated.py" ] || die "missing scripts/extract-generated.py"
if [ -n "$PREFIX_BIN" ]; then
    [ -x "$PREFIX_BIN" ] || die "PREFIX_BIN is not executable: $PREFIX_BIN"
fi
WORK="${KEEPOUT:-$(mktemp -d "${TMPDIR:-/tmp}/gate-nemochonk-dflash2.XXXXXX")}"
mkdir -p "$WORK"
cleanup() { if [ "$KEEP" = 1 ]; then echo "kept: $WORK"; else rm -rf "$WORK"; fi; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
LD_PATH="$(rocm_ld_library_path "$LLAMA_CLI")"
FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf '      %s\n' "$*"; }

run_arm() { # name bin envs lv extra args...
    local name="$1" bin="$2" envs="$3" lv="$4"; shift 4
    local log="$WORK/$name.log"
    local -a lv_args=()
    [ "$lv" = 4 ] && lv_args=(-lv 4)
    # shellcheck disable=SC2086
    env LD_LIBRARY_PATH="$LD_PATH" HIP_VISIBLE_DEVICES="$GPU" \
        MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
        HSA_DISABLE_COREDUMP_ON_EXCEPTION=1 $envs \
        timeout "$TIMEOUT" "$bin" -m "$MODEL" \
        -ngl 99 -ncmoe 40 -lme mirror -fa on -ctk q8_0 -ctv q8_0 \
        -b 512 -ub 512 -c "$CTX" -t 16 --seed 42 --temp 0 \
        -n "$NGEN" -p "$PROMPT" --jinja --single-turn --no-display-prompt \
        "${lv_args[@]}" "$@" >"$log" 2>&1
    printf '%s' "$?" > "$WORK/$name.rc"
    return 0
}
rc_of() { cat "$WORK/$1.rc"; }
log_of() { cat "$WORK/$1.log"; }
hash_of() {
    python3 "$REPO_DIR/scripts/extract-generated.py" "$WORK/$1.log" 2>/dev/null \
        | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p'
}
scan_log() { # arm
    if grep -qE "GGML_ASSERT|terminate called|Segmentation fault|Aborted|ROCm error|invalid kernel file|page fault" "$WORK/$1.log"; then
        fail "$1 log carries an abort/assert/fault line"
    else
        pass "$1 log clean"
    fi
}
acc_tokens() { # arm  -> last "statistics ... #acc tokens = N"
    grep -oE '#acc tokens = *[0-9]+' "$WORK/$1.log" 2>/dev/null | tail -1 | grep -oE '[0-9]+$' || true
}

DRAFT_ARGS=(-md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-n-max 7)

echo "==> NemoChonk DFlash2 target-feature gate (gate 101)"
echo "    cli=$LLAMA_CLI model=$(basename "$MODEL") drafter=$(basename "$DRAFTER") gpu=$GPU logs=$WORK"

# ---- 1. text arms (no -lv): plain == DFlash2 device == DFlash2 host ---------------------------
run_arm plain "$LLAMA_CLI" "" ""
run_arm dev   "$LLAMA_CLI" "" "" "${DRAFT_ARGS[@]}"
run_arm host  "$LLAMA_CLI" "LLAMA_DFLASH_DEV=0" "" "${DRAFT_ARGS[@]}"
for arm in plain dev host; do
    [ "$(rc_of "$arm")" = 0 ] && pass "$arm exit 0" || fail "$arm exit $(rc_of "$arm")"
    scan_log "$arm"
done
H_PLAIN="$(hash_of plain)"
H_DEV="$(hash_of dev)"
H_HOST="$(hash_of host)"
info "greedy hashes: plain=${H_PLAIN:-?} dev=${H_DEV:-?} host=${H_HOST:-?}"
if [ -n "$H_PLAIN" ] && [ "$H_PLAIN" = "$H_DEV" ]; then
    pass "plain == DFlash2 device greedy text ($H_PLAIN)"
else
    fail "plain greedy text ($H_PLAIN) != DFlash2 device ($H_DEV) (purity violation)"
fi
if [ -n "$H_PLAIN" ] && [ "$H_PLAIN" = "$H_HOST" ]; then
    pass "plain == DFlash2 host greedy text ($H_PLAIN)"
else
    fail "plain greedy text ($H_PLAIN) != DFlash2 host ($H_HOST) (purity violation)"
fi

# ---- 2. device buffer + host extractor censuses and draft acceptance --------------------------
run_arm dev_census  "$LLAMA_CLI" "" 4 "${DRAFT_ARGS[@]}"
run_arm host_census "$LLAMA_CLI" "LLAMA_DFLASH_DEV=0" 4 "${DRAFT_ARGS[@]}"
for arm in dev_census host_census; do
    [ "$(rc_of "$arm")" = 0 ] && pass "$arm exit 0" || fail "$arm exit $(rc_of "$arm")"
    scan_log "$arm"
done

DLOG="$WORK/dev_census.log"
HLOG="$WORK/host_census.log"
if grep -qF 'DFlash extract_layers = [33, 34, 35, 37, 38]' "$DLOG"; then
    pass "draft logs extract_layers [33, 34, 35, 37, 38]"
else
    fail "draft did not log the expected extract_layers"
fi
if grep -qE 'layer input buffer size = .*\(5 layers\)' "$DLOG"; then
    pass "target layer-input device buffer allocated for 5 layers"
else
    fail "target layer-input device buffer line missing or wrong layer count"
fi
if grep -qF 'DFlash target features via device buffer' "$DLOG"; then
    pass "device-buffer feature path selected by default"
else
    fail "device-buffer feature path was not selected"
fi
if grep -qF 'DFlash target features via host copies' "$HLOG"; then
    pass "LLAMA_DFLASH_DEV=0 selects the host-copy feature path"
else
    fail "LLAMA_DFLASH_DEV=0 did not select the host-copy feature path"
fi
if grep -qE 'draft acceptance = [0-9.]+' "$DLOG"; then
    pass "device arm logged draft acceptance ($(grep -oE 'draft acceptance = [0-9.]+' "$DLOG" | tail -1))"
else
    fail "device arm logged no draft acceptance line"
fi
if grep -qE 'draft acceptance = [0-9.]+' "$HLOG"; then
    pass "host arm logged draft acceptance ($(grep -oE 'draft acceptance = [0-9.]+' "$HLOG" | tail -1))"
else
    fail "host arm logged no draft acceptance line"
fi
D_ACC="$(acc_tokens dev_census)"
H_ACC="$(acc_tokens host_census)"
if [ -n "$D_ACC" ] && [ "$D_ACC" -gt 0 ]; then
    pass "device arm accepted $D_ACC draft token(s) (> 0)"
else
    fail "device arm accepted no draft tokens (acceptance=0)"
fi
if [ -n "$H_ACC" ] && [ "$H_ACC" -gt 0 ]; then
    pass "host arm accepted $H_ACC draft token(s) (> 0)"
else
    fail "host arm accepted no draft tokens (acceptance=0)"
fi

# ---- 3. pre-fix negative control (optional) ---------------------------------------------------
if [ -n "$PREFIX_BIN" ]; then
    info "prefix control: $PREFIX_BIN"
    run_arm prefix_plain "$PREFIX_BIN" "" ""
    P_PLAIN_RC="$(rc_of prefix_plain)"
    P_PLAIN="$(hash_of prefix_plain)"
    if [ "$P_PLAIN_RC" = 0 ] && [ -n "$P_PLAIN" ] && [ "$P_PLAIN" = "$H_PLAIN" ]; then
        pass "pre-fix plain no-draft text == fixed plain text ($P_PLAIN): default graph unchanged"
    else
        fail "pre-fix plain text/exit differs (rc=$P_PLAIN_RC hash=$P_PLAIN vs $H_PLAIN)"
    fi
    run_arm prefix_draft "$PREFIX_BIN" "" 4 "${DRAFT_ARGS[@]}"
    P_DRAFT_RC="$(rc_of prefix_draft)"
    if [ "$P_DRAFT_RC" != 0 ] || grep -qF 'layer input tensor is null' "$WORK/prefix_draft.log"; then
        pass "pre-fix draft arm FAILS as expected (rc=$P_DRAFT_RC, negative control)"
    else
        fail "pre-fix draft arm unexpectedly passed (rc=$P_DRAFT_RC)"
    fi
fi

# ---- 4. GPU journal -------------------------------------------------------------------------
if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    logs=()
    for f in "$WORK"/*.log; do logs+=(--log "$f"); done
    if "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" "${logs[@]}" >/dev/null 2>&1; then
        pass "GPU journal clean"
    else
        fail "GPU faults (run scripts/check-gpu-faults.sh for detail)"
    fi
fi

if [ "$FAILS" = 0 ]; then echo "GATE 101 PASS"; exit 0; else echo "GATE 101 FAIL ($FAILS failure(s))"; exit 1; fi
