#!/usr/bin/env bash
# The NemoChonk -sm tensor + RDNA4 decode folds gate (gate 74, contributor PR #601, register @briansp2020).
#
# WHY THIS EXISTS
#   NemoChonk's true -sm tensor split (GDN heads segmented across devices, shared-expert split, MTP
#   replay rollback with the window clamped to 4) plus fourteen RDNA4 decode folds.  The folds are
#   bit-identical, so only a census proves they fire, a kill switch proves it is not vacuous, and one
#   clean-text hash across default/all-off proves the arithmetic did not move.  The split also needs
#   the 3-device load and the MTP draft cap checked on the delivery's UD-Q8_K_XL (the folds need the
#   quantized UD-Q4_K_XL, where the MMVQ/Q8_1 matchers actually match).
#
# WHAT IT CHECKS
#   HARD (3 x gfx1201, UD-Q8_K_XL): -sm tensor loads on 3 devices; plain == MTP-3 greedy text (pinned
#         ROCBLAS_USE_HIPBLASLT=0, MOE_EXPERT_HEATMAP=load); a --spec-draft-n-max 6 -lv 4 run logs
#         "NemoChonk under tensor split: recurrent rollback window 6 -> 4" and does not abort;
#         test-llama-archs -a nemochonk and test-backend-meta-plan are green.
#   HARD (2 x gfx1201, UD-Q4_K_XL): the default GGML_CUDA_GDN_EPI_LOG=1 census must report every fold
#         (gdn_epi: decode, row_concat_cat:, nc_gdn_front:, nc_gdn_tail:, ffn_act_q8_1:,
#         hc_read_norm_q8_1:, hc_write_read_norm_q8_1:, ggml_cuda_tiny_k:, ggml_cuda_hc_write:);
#         GGML_CUDA_NC_GDN_VERIFY=0 drops the verify-width (2..4 token) front/tail lines;
#         default == all-switches-off greedy text; the default (no GDN_EPI_LOG) log has NO
#         ggml_cuda_tiny_k:/ggml_cuda_hc_write: exit lines (the stderr-clean invariant: a log-based
#         hash must not move with a counter).
#   HARD (2 x gfx1201, UD-Q4_K_XL, MTP-3 -> PR #607 verify-width extensions): the default
#         GDN_EPI_LOG=1 census must report row_concat_verify: q8_0, gdn_epi: verify concat q8_0 and
#         row_concat_cat ... tokens 2..4; GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8=0 drops the Q8_0
#         verify row concat + its epilogue/elision, GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS=0 keeps
#         row_concat_verify but drops the epilogue/elision lines, and GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0
#         drops all verify-width lines; MTP text default == all-switches-off (now includes the four).
#   HARD (r712, PR #700): the 5..8-token verify folds.  With MTP-5 on 2 x gfx1201 UD-Q4_K_XL the
#         default census (GGML_CUDA_GDN_EPI_LOG=1, now one line per token width) must report 5-token
#         row_concat_verify / row_concat_cat / gdn_epi verify concat / nc_gdn_tail lines, and
#         GGML_CUDA_VERIFY_FOLDS_WIDE=0 must stop at 4 tokens; the two texts must match.  With two
#         concurrent chat slots (llama-server -np 2, MTP-3) the default must reach the 8-token band
#         on all four folds, wide=0 must not, and both runs must return the same two replies.
#   OPTIONAL (1 x gfx1201, Qwen3.8-27B Q6_K, MTP-3): qkvz_reorder: and row_concat_verify: q6_K must
#         fire, GDN_QKVZ_REORDER=0 drops qkvz_reorder:, ROW_CONCAT_VERIFY=0 drops row_concat_verify:,
#         and default == all-switches-off greedy text; skipped if the Q6_K file is absent.
#   HARD: check-gpu-faults.sh clean over the gate's window (--no-faults skips).
#
# Usage: ./gate-nemochonk-tensor-split.sh [--no-faults]
# Env: BUILD_DIR, LLAMA_CLI, LLAMA_SERVER, TLA, TMP, MODEL_Q8, MTP_Q8, MODEL_Q4, MTP_Q4, MODEL_Q6, GPU3, GPU2, GPU1,
#      NGEN, NGEN_MTP, NGEN_WIDE, KEEPOUT, TIME_LIMIT
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_CLI="${LLAMA_CLI:-$BUILD_DIR/bin/llama-cli}"
LLAMA_SERVER="${LLAMA_SERVER:-$BUILD_DIR/bin/llama-server}"
TLA="${TLA:-$BUILD_DIR/bin/test-llama-archs}"
TMP="${TMP:-$BUILD_DIR/bin/test-backend-meta-plan}"
MODEL_Q8="${MODEL_Q8:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf}"
MTP_Q8="${MTP_Q8:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
MODEL_Q4="${MODEL_Q4:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
MTP_Q4="${MTP_Q4:-/llm/models/NemoChonk/Nano-95B-A7B-Preview/UD-Q4_K_XL/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
MODEL_Q6="${MODEL_Q6:-/llm/models/Qwen3.8/27B/Q6_K/Qwen3.8-27B-Q6_K.gguf}"
GPU3="${GPU3:-0,1,2}"
GPU2="${GPU2:-0,1}"
GPU1="${GPU1:-0}"
NGEN="${NGEN:-16}"
NGEN_MTP="${NGEN_MTP:-24}"
NGEN_WIDE="${NGEN_WIDE:-32}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
TIME_LIMIT="${TIME_LIMIT:-600}"
PROMPT="Write a short paragraph explaining why the sky is blue and why sunsets are red."
PROMPT_MTP="Repeat after me: alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta."
OFF_SW="GGML_CUDA_TINY_K_MM=0 GGML_CUDA_HC_WRITE_FUSE=0 GGML_CUDA_GDN_EPI_DIRECT=0 GGML_CUDA_MMVQ_ROW_CONCAT_CAT=0 GGML_CUDA_NC_GDN_FRONT=0 GGML_CUDA_NC_GDN_TAIL=0 LLAMA_NC_GDN_ORDER=0 GGML_CUDA_FFN_ACT_Q8_1=0 GGML_CUDA_HC_READ_NORM=0 GGML_CUDA_MMVF_STALL_PAD=0 GGML_CUDA_HC_WRITE_READ_NORM=0 GGML_CUDA_MOE_RED_RPB=0 GGML_CUDA_NC_GDN_VERIFY=0 GGML_CUDA_FUSE_GDN_CONV_DECODE=0 GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0 GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8=0 GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS=0 GGML_CUDA_GDN_QKVZ_REORDER=0 GGML_CUDA_VERIFY_FOLDS_WIDE=0"

FAULTS=1
for a in "$@"; do case "$a" in --no-faults) FAULTS=0;; -h|--help) sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0;; *) echo "unknown option: $a" >&2; exit 2;; esac; done
GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
mkdir -p "$KEEPOUT"
fails=0
skips=0
fail(){ echo "FAIL: $*"; fails=$((fails+1)); }
ok(){ echo "ok    $*"; }
skip(){ echo "SKIP  $*"; skips=$((skips+1)); }
sha(){ python3 "$REPO_DIR/scripts/extract-generated.py" "$1" 2>/dev/null | awk '{print $3}'; }

[ -x "$LLAMA_CLI" ] || { echo "ERROR: no llama-cli at $LLAMA_CLI" >&2; exit 2; }
for f in "$MODEL_Q8" "$MTP_Q8" "$MODEL_Q4" "$MTP_Q4"; do
    [ -f "$f" ] || { echo "ERROR: missing model $f" >&2; exit 2; }
done

echo "==> NemoChonk -sm tensor + RDNA4 decode folds gate (PR #601)"
echo "    build=$BUILD_DIR logs=$KEEPOUT"
PIN="ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load"

if [ -x "$TLA" ]; then
    if HIP_VISIBLE_DEVICES="$GPU3" timeout "$TIME_LIMIT" "$TLA" -a nemochonk > "$KEEPOUT/archs.log" 2>&1; then
        grep -q 'Summary: all 5 test(s) passed' "$KEEPOUT/archs.log" && ok "test-llama-archs -a nemochonk 5/5" || fail "test-llama-archs did not pass 5/5"
    else
        fail "test-llama-archs -a nemochonk failed (see $KEEPOUT/archs.log)"
    fi
else
    fail "missing $TLA"
fi
if [ -x "$TMP" ]; then
    if timeout "$TIME_LIMIT" "$TMP" > "$KEEPOUT/metaplan.log" 2>&1; then
        ok "test-backend-meta-plan 32/32"
    else
        fail "test-backend-meta-plan failed (see $KEEPOUT/metaplan.log)"
    fi
else
    fail "missing $TMP"
fi

echo "-- 3-device UD-Q8_K_XL tensor split"
run_q8(){ # tag n extra-args... env...
    local tag=$1 n=$2; shift 2
    local extra="$1"; shift
    # shellcheck disable=SC2086
    HIP_VISIBLE_DEVICES="$GPU3" timeout "$TIME_LIMIT" env $PIN "$@" "$LLAMA_CLI" -m "$MODEL_Q8" -ngl 99 -sm tensor -mg 0 -fa on -c 4096 \
        -p "$PROMPT" -n "$n" --seed 42 --temp 0 --no-display-prompt --single-turn $extra > "$KEEPOUT/$tag.log" 2>&1
    echo "$KEEPOUT/$tag.log"
}
l_plain=$(run_q8 q8-plain "$NGEN" "")
l_mtp=$(run_q8 q8-mtp "$NGEN" "--spec-type draft-mtp -md $MTP_Q8 -ngld 99 --spec-draft-n-max 3")
h_plain=$(sha "$l_plain"); h_mtp=$(sha "$l_mtp")
if [ -n "$h_plain" ] && [ "$h_plain" = "$h_mtp" ]; then ok "3-device UD-Q8_K_XL plain == MTP-3 text ($h_plain)"; else fail "3-device UD-Q8_K_XL text differs plain=$h_plain mtp=$h_mtp"; fi
HIP_VISIBLE_DEVICES="$GPU3" timeout "$TIME_LIMIT" env $PIN "$LLAMA_CLI" -m "$MODEL_Q8" -ngl 99 -sm tensor -mg 0 -fa on -c 4096 \
    -p "$PROMPT" -n 4 --seed 42 --temp 0 --no-display-prompt --single-turn \
    --spec-type draft-mtp -md "$MTP_Q8" -ngld 99 --spec-draft-n-max 6 -lv 4 > "$KEEPOUT/q8-mtp6.log" 2>&1
rc=$?
if [ $rc -eq 0 ] && grep -q 'NemoChonk under tensor split: recurrent rollback window 6 -> 4' "$KEEPOUT/q8-mtp6.log"; then
    ok "MTP n-max 6 clamps the rollback window 6 -> 4"
else
    fail "MTP n-max 6 clamp warning missing/rc=$rc (see $KEEPOUT/q8-mtp6.log)"
fi

echo "-- 2-device UD-Q4_K_XL folds"
run_q4(){ # tag n extra-args... env...
    local tag=$1 n=$2; shift 2
    local extra="$1"; shift
    # shellcheck disable=SC2086
    HIP_VISIBLE_DEVICES="$GPU2" timeout "$TIME_LIMIT" env $PIN "$@" "$LLAMA_CLI" -m "$MODEL_Q4" -ngl 99 -sm tensor -mg 0 -fa on -c 4096 \
        -p "$PROMPT" -n "$n" --seed 42 --temp 0 --no-display-prompt --single-turn $extra > "$KEEPOUT/$tag.log" 2>&1
    echo "$KEEPOUT/$tag.log"
}
l_cen=$(run_q4 q4-census "$NGEN" "" GGML_CUDA_GDN_EPI_LOG=1)
for pat in 'gdn_epi: decode' 'row_concat_cat:' 'nc_gdn_front:' 'nc_gdn_tail:' 'ffn_act_q8_1:' \
           'hc_read_norm_q8_1:' 'hc_write_read_norm_q8_1:' 'ggml_cuda_tiny_k:' 'ggml_cuda_hc_write:'; do
    grep -q "$pat" "$l_cen" && ok "census has '$pat'" || fail "census missing '$pat' ($l_cen)"
done
l_def=$(run_q4 q4-default "$NGEN" "")
l_off=$(run_q4 q4-alloff "$NGEN" "" $OFF_SW)
h_def=$(sha "$l_def"); h_off=$(sha "$l_off")
if [ -n "$h_def" ] && [ "$h_def" = "$h_off" ]; then ok "2-device UD-Q4_K_XL default == all-switches-off text ($h_def)"; else fail "2-device UD-Q4_K_XL text differs default=$h_def alloff=$h_off"; fi
if grep -qE '^(ggml_cuda_tiny_k|ggml_cuda_hc_write):' "$l_def"; then
    fail "default run printed an exit census line (stderr must be clean)"
else
    ok "default run stderr has no ggml_cuda_tiny_k / ggml_cuda_hc_write exit line"
fi
l_v0=$(run_q4 q4-verify0 "$NGEN" "" GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_NC_GDN_VERIFY=0)
if grep -qE 'nc_gdn_(front|tail):.* 2 tokens' "$l_v0"; then
    fail "NC_GDN_VERIFY=0 still fired a verify-width front/tail fold ($l_v0)"
else
    ok "GGML_CUDA_NC_GDN_VERIFY=0 stands the verify-width front/tail folds down"
fi
l_mtp4=$(run_q4 q4-mtp "$NGEN_MTP" "--spec-type draft-mtp -md $MTP_Q4 -ngld 99 --spec-draft-n-max 3")
l_mtp4off=$(run_q4 q4-mtp-alloff "$NGEN_MTP" "--spec-type draft-mtp -md $MTP_Q4 -ngld 99 --spec-draft-n-max 3" $OFF_SW)
h_m4=$(sha "$l_mtp4"); h_m4o=$(sha "$l_mtp4off")
if [ -n "$h_m4" ] && [ "$h_m4" = "$h_m4o" ]; then ok "2-device UD-Q4_K_XL MTP-3 default == all-off text ($h_m4)"; else fail "MTP-3 text differs default=$h_m4 off=$h_m4o"; fi

echo "-- 2-device UD-Q4_K_XL verify-width row concat / GDN folds (PR #607)"
MT4="--spec-type draft-mtp -md $MTP_Q4 -ngld 99 --spec-draft-n-max 3"
l_vcen=$(run_q4 q4-verify-cen "$NGEN_MTP" "$MT4" GGML_CUDA_GDN_EPI_LOG=1)
grep -q 'gdn_epi: verify concat q8_0' "$l_vcen" && ok "verify census has 'gdn_epi: verify concat q8_0'" || fail "verify census missing 'gdn_epi: verify concat q8_0' ($l_vcen)"
grep -q 'row_concat_verify: q8_0' "$l_vcen" && ok "verify census has 'row_concat_verify: q8_0'" || fail "verify census missing 'row_concat_verify: q8_0' ($l_vcen)"
grep -qE 'row_concat_cat: rows .* tokens [2-4]' "$l_vcen" && ok "verify census has verify-width 'row_concat_cat:' (tokens 2..4)" || fail "verify census missing verify-width row_concat_cat ($l_vcen)"
l_vq8=$(run_q4 q4-verify-q80 "$NGEN_MTP" "$MT4" GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8=0)
if grep -q 'gdn_epi: verify concat q8_0' "$l_vq8" || grep -q 'row_concat_verify: q8_0' "$l_vq8" || grep -qE 'row_concat_cat: rows .* tokens [2-4]' "$l_vq8"; then
    fail "VERIFY_Q8=0 still fired a Q8_0 verify row concat / epilogue / elision ($l_vq8)"
else ok "GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8=0 stands the Q8_0 verify concat down"; fi
l_vf0=$(run_q4 q4-verify-folds0 "$NGEN_MTP" "$MT4" GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS=0)
grep -q 'row_concat_verify: q8_0' "$l_vf0" && ok "VERIFY_FOLDS=0 keeps the Q8_0 verify row concat" || fail "VERIFY_FOLDS=0 also dropped row_concat_verify ($l_vf0)"
if grep -q 'gdn_epi: verify concat' "$l_vf0" || grep -qE 'row_concat_cat: rows .* tokens [2-4]' "$l_vf0"; then
    fail "VERIFY_FOLDS=0 still fired the verify epilogue or concat elision ($l_vf0)"
else ok "GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS=0 stands the epilogue and concat elision down"; fi
l_v0b=$(run_q4 q4-verify-off "$NGEN_MTP" "$MT4" GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0)
if grep -q 'row_concat_verify:' "$l_v0b" || grep -q 'gdn_epi: verify concat' "$l_v0b" || grep -qE 'row_concat_cat: rows .* tokens [2-4]' "$l_v0b"; then
    fail "VERIFY=0 still fired verify-width row concat lines ($l_v0b)"
else ok "GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0 stands all verify-width concat lines down"; fi

echo "-- 2-device UD-Q4_K_XL 5..8-token verify folds (PR #700)"
MT5="--spec-type draft-mtp -md $MTP_Q4 -ngld 99 --spec-draft-n-max 5"
l_wcen=$(run_q4 q4-verify-wide "$NGEN_WIDE" "$MT5" GGML_CUDA_GDN_EPI_LOG=1)
for pat in 'gdn_epi: verify concat q8_0 .* tokens 5' 'row_concat_verify: q8_0 .* tokens 5' \
           'row_concat_cat: rows .* tokens 5' 'nc_gdn_tail: .* 5 tokens'; do
    grep -qE "$pat" "$l_wcen" && ok "wide verify census has '$pat'" || fail "wide verify census missing '$pat' ($l_wcen)"
done
l_woff=$(run_q4 q4-verify-wide-off "$NGEN_WIDE" "$MT5" GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_VERIFY_FOLDS_WIDE=0)
if grep -qE '(gdn_epi: verify concat .* tokens 5|row_concat_verify: .* tokens 5|row_concat_cat: .* tokens 5|nc_gdn_tail: .* 5 tokens)' "$l_woff"; then
    fail "VERIFY_FOLDS_WIDE=0 still fired a 5-token fold ($l_woff)"
else ok "GGML_CUDA_VERIFY_FOLDS_WIDE=0 stops the 5-token folds at 4"; fi
l_wdef=$(run_q4 q4-verify-wide-text "$NGEN_WIDE" "$MT5")
l_wtextoff=$(run_q4 q4-verify-wide-textoff "$NGEN_WIDE" "$MT5" GGML_CUDA_VERIFY_FOLDS_WIDE=0)
h_w1=$(sha "$l_wdef"); h_w0=$(sha "$l_wtextoff")
if [ -n "$h_w1" ] && [ "$h_w1" = "$h_w0" ]; then ok "2-device UD-Q4_K_XL MTP-5 wide default == wide-off text ($h_w1)"; else fail "MTP-5 wide text differs default=$h_w1 off=$h_w0"; fi

if [ -x "$LLAMA_SERVER" ]; then
    run_wide_server(){ # <tag> <wide 0|1> -> echoes the server log path (python response file is KEEPOUT/<tag>.resp)
        local tag=$1 wide=$2
        local srvlog="$KEEPOUT/$tag.srv.log" resp="$KEEPOUT/$tag.resp"
        local port=$((18000 + (RANDOM % 1000)))
        HIP_VISIBLE_DEVICES="$GPU2" timeout "$TIME_LIMIT" env $PIN GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_VERIFY_FOLDS_WIDE="$wide" \
            "$LLAMA_SERVER" --host 127.0.0.1 --port "$port" -ngl 99 -sm tensor -fa on -fit off -np 2 -c 8192 -ub 512 -b 1024 --jinja \
            -m "$MODEL_Q4" --spec-type draft-mtp -md "$MTP_Q4" -ngld 99 --spec-draft-n-max 3 > "$srvlog" 2>&1 &
        local pid=$! up=0
        for _ in $(seq 180); do
            curl -sf "http://127.0.0.1:$port/health" >/dev/null && { up=1; break; }
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        if [ "$up" = 1 ]; then
            timeout 200 python3 - "$port" > "$resp" 2>&1 <<'PYEOF'
import hashlib, json, sys, threading, urllib.request
port = sys.argv[1]
T = ["Repeat after me: alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta. Write a short paragraph about the sky being blue.",
     "Repeat after me: one two three four five six seven eight nine ten. Write a short paragraph about autumn leaves."]
out = [None, None]
def ask(i):
    req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port,
        data=json.dumps({"messages":[{"role":"user","content":T[i]}],"max_tokens":40,"temperature":0}).encode(),
        headers={"Content-Type":"application/json"})
    out[i] = json.load(urllib.request.urlopen(req, timeout=180))
ths = [threading.Thread(target=ask, args=(i,)) for i in (0,1)]
for t in ths: t.start()
for t in ths: t.join()
for i in (0,1):
    msg = out[i]["choices"][0]["message"]
    body = (msg.get("reasoning_content") or "") + "|" + (msg.get("content") or "")
    print("resp %d sha %s len %d" % (i, hashlib.sha256(body.encode()).hexdigest()[:12], len(body)))
PYEOF
        fi
        kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
        [ "$up" = 1 ] || { fail "wide server arm $tag did not become healthy ($srvlog)"; return 1; }
        echo "$srvlog"
    }
    echo "-- 2-device UD-Q4_K_XL two concurrent slots (llama-server -np 2, MTP-3, 8-token verify)"
    s_w1=$(run_wide_server q4-wide-srv1 1) || s_w1=""
    if [ -n "$s_w1" ]; then
        for pat in 'gdn_epi: verify concat q8_0 .* tokens 8' 'row_concat_verify: q8_0 .* tokens 8' \
                   'row_concat_cat: rows .* tokens 8' 'nc_gdn_tail: .* 8 tokens'; do
            grep -qE "$pat" "$s_w1" && ok "two-slot 8-token census has '$pat'" || fail "two-slot 8-token census missing '$pat' ($s_w1)"
        done
    fi
    s_w0=$(run_wide_server q4-wide-srv0 0) || s_w0=""
    if [ -n "$s_w0" ]; then
        if grep -qE '(gdn_epi: verify concat .* tokens (5|6|7|8)|row_concat_verify: .* tokens (5|6|7|8)|row_concat_cat: .* tokens (5|6|7|8)|nc_gdn_tail: .* (5|6|7|8) tokens)' "$s_w0"; then
            fail "two-slot VERIFY_FOLDS_WIDE=0 still fired a 5..8-token fold ($s_w0)"
        else ok "two-slot GGML_CUDA_VERIFY_FOLDS_WIDE=0 stops at 4 tokens"; fi
    fi
    r1="$KEEPOUT/q4-wide-srv1.resp"; r0="$KEEPOUT/q4-wide-srv0.resp"
    if [ -n "$s_w1" ] && [ -n "$s_w0" ] && grep -q '^resp 0 sha ' "$r1" && grep -q '^resp 1 sha ' "$r1" && cmp -s "$r1" "$r0"; then
        ok "two-slot wide default == wide-off replies ($(head -1 "$r1" | awk '{print $4}'))"
    else
        fail "two-slot wide replies empty or differ ($r1 / $r0)"
    fi
else
    skip "two-slot wide server arm: no llama-server at $LLAMA_SERVER"
fi

if [ -f "$MODEL_Q6" ]; then
    echo "-- Qwen3.8-27B Q6_K verify row concat + GDN qkv/z reorder (1 GPU)"
    run_q6(){ # tag n extra-args... env...
        local tag=$1 n=$2; shift 2
        local extra="$1"; shift
        # shellcheck disable=SC2086
        HIP_VISIBLE_DEVICES="$GPU1" timeout "$TIME_LIMIT" env $PIN "$@" "$LLAMA_CLI" -m "$MODEL_Q6" -ngl 99 -sm layer -fa on -c 4096 \
            -p "$PROMPT_MTP" -n "$n" --seed 42 --temp 0 --no-display-prompt --single-turn $extra > "$KEEPOUT/$tag.log" 2>&1
        echo "$KEEPOUT/$tag.log"
    }
    Q6MTP="--spec-type draft-mtp --spec-draft-n-max 3"
    l_q6c=$(run_q6 q6-census "$NGEN_MTP" "$Q6MTP" GGML_CUDA_GDN_EPI_LOG=1)
    grep -q 'qkvz_reorder: attn_qkv rows' "$l_q6c" && ok "Q6_K census has 'qkvz_reorder:'" || fail "Q6_K census missing 'qkvz_reorder:' ($l_q6c)"
    grep -q 'row_concat_verify: q6_K' "$l_q6c" && ok "Q6_K census has 'row_concat_verify: q6_K'" || fail "Q6_K census missing 'row_concat_verify: q6_K' ($l_q6c)"
    l_q6r=$(run_q6 q6-reorder-off "$NGEN_MTP" "$Q6MTP" GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_GDN_QKVZ_REORDER=0)
    grep -q 'qkvz_reorder:' "$l_q6r" && fail "GDN_QKVZ_REORDER=0 still fired qkvz_reorder ($l_q6r)" || ok "GGML_CUDA_GDN_QKVZ_REORDER=0 stands the Q6_K reorder down"
    l_q6v=$(run_q6 q6-verify-off "$NGEN_MTP" "$Q6MTP" GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0)
    grep -q 'row_concat_verify:' "$l_q6v" && fail "ROW_CONCAT_VERIFY=0 still fired a Q6_K verify row concat ($l_q6v)" || ok "GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY=0 stands the Q6_K verify row concat down"
    l_q6d=$(run_q6 q6-default "$NGEN_MTP" "$Q6MTP")
    l_q6o=$(run_q6 q6-alloff "$NGEN_MTP" "$Q6MTP" $OFF_SW)
    h_q6d=$(sha "$l_q6d"); h_q6o=$(sha "$l_q6o")
    if [ -n "$h_q6d" ] && [ "$h_q6d" = "$h_q6o" ]; then ok "1-GPU Qwen3.8 Q6_K MTP-3 default == all-off text ($h_q6d)"; else fail "Q6_K MTP-3 text differs default=$h_q6d off=$h_q6o"; fi
else
    skip "Qwen3.8 Q6_K arm: model not present ($MODEL_Q6)"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if timeout 120 bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" >/dev/null 2>&1; then
        ok "no GPU fault in gate window"
    else
        fail "GPU fault in gate window"
    fi
fi
echo
if [ "$fails" -ne 0 ]; then echo "RESULT: FAIL ($fails failure(s); logs in $KEEPOUT)"; exit 1; fi
if [ "$skips" -ne 0 ]; then echo "RESULT: PASS (INCOMPLETE: $skips skip(s); logs in $KEEPOUT)"; exit 0; fi
echo "RESULT: PASS (logs in $KEEPOUT)"
