#!/usr/bin/env bash
# DFlash2 adaptive draft-depth gate (gate 81; contributor PR #639, r635).
#
# WHY THIS EXISTS
#   Probabilistic DFlash2 sampling (`--spec-draft-sampling probabilistic`, finite temp > 0) may choose a short
#   draft depth (3) or the configured n_max (7) per sequence from recent acceptance.  The feature is draft-side:
#   it cannot move a GREEDY token (the guard excludes greedy drafting), so the oracle for the feature itself is
#   the adaptive census plus a sampled throughput A/B; greedy text equality proves the default path is untouched.
#   All sequences drafted in one call share one width (the DFlash2 graph reshapes the batch into equal blocks),
#   and the default is OFF under a Meta tensor split (two widths still re-plan the graph there), matching
#   LLAMA_DFLASH2_P_CUM.  The kill switch is LLAMA_DFLASH2_ADAPTIVE=0; an explicit value overrides the Meta split.
#
# WHAT IT CHECKS
#   census default   -lv 4 sampled code-python on 1 GPU (no env) logs both `DFlash2 adaptive: using draft depth 3`
#                    and `... 7`; LLAMA_DFLASH2_ADAPTIVE=0 logs neither
#   greedy neutrality same-seed greedy DFlash2 n_max 7 text is byte-identical between default and =0
#   sampled A/B      code-reasoning-mixed, 512 sampled tokens: default Generation t/s >= MIN_GAIN (1.05) x =0
#   Meta split       default on 3-GPU -sm tensor logs no adaptive line; LLAMA_DFLASH2_ADAPTIVE=1 logs depth 3/7
#   two-slot smoke   a 2-slot unified server with concurrent code+prose sampled requests completes both full
#                    requests with draft acceptance > 0 and no abort (the mixed-depth multi-sequence path)
#   GPU journal      check-gpu-faults.sh clean over the run window (--no-faults skips)
#
# Usage: ./gate-dflash2-adaptive.sh [--no-faults] [--keep]
# Env:   LLAMA_CLI (default ~/llama.cpp/build-rocm/bin/llama-cli), LLAMA_SERVER (default beside it), MODEL,
#        DRAFTER, PROMPT_CENSUS, PROMPT_AB, PROMPT_A, PROMPT_B, GPU (0), DEV_TENSOR (0,1,2), NGEN_AB (512),
#        NGEN_GREEDY (64), PORT, MIN_GAIN (1.05)
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_CLI="${LLAMA_CLI:-$HOME/llama.cpp/build-rocm/bin/llama-cli}"
BIN="$(dirname "$LLAMA_CLI")"
LLAMA_SERVER="${LLAMA_SERVER:-$BIN/llama-server}"
MODEL="${MODEL:-/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}"
DRAFTER="${DRAFTER-/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf}"
PROMPT_CENSUS="${PROMPT_CENSUS:-$REPO_DIR/prompts/code-python.txt}"
PROMPT_AB="${PROMPT_AB:-$REPO_DIR/prompts/code-reasoning-mixed.txt}"
PROMPT_A="${PROMPT_A:-$REPO_DIR/prompts/code-python.txt}"
PROMPT_B="${PROMPT_B:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
GPU="${GPU:-0}"
DEV_TENSOR="${DEV_TENSOR-0,1,2}"
NGEN_AB="${NGEN_AB:-512}"
NGEN_GREEDY="${NGEN_GREEDY:-64}"
PORT="${PORT:-18139}"
MIN_GAIN="${MIN_GAIN:-1.05}"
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
[ -x "$LLAMA_SERVER" ] || die "no llama-server at $LLAMA_SERVER"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$DRAFTER" ] || die "no drafter at $DRAFTER"
for p in "$PROMPT_CENSUS" "$PROMPT_AB" "$PROMPT_A" "$PROMPT_B"; do
    [ -f "$p" ] || die "no prompt at $p"
done
command -v python3 >/dev/null || die "python3 is required"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() {
    [ -n "${SRV_PID:-}" ] && kill "$SRV_PID" >/dev/null 2>&1 || true
    [ "$KEEP" = 1 ] || rm -rf "$TMP"
}
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
need() { grep -Eq "$1" "$2" && pass "$3" || fail "$3"; }
forbid() { grep -Eq "$1" "$2" && fail "$3" || pass "$3"; }
gen_tps() { sed -n 's/.*Generation: \([0-9.]*\) t\/s.*/\1/p' "$1" | tail -1; }

echo "==> DFlash2 adaptive gate (gate 81)"
echo "    cli=$LLAMA_CLI model=$MODEL drafter=$DRAFTER gpu=$GPU logs=$TMP"

# ---- sampled census + kill switch (1 GPU, -lv 4) ------------------------------------------------
sampled_arm() { # tag env...
    local tag="$1"; shift
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 "$@" timeout 300 "$LLAMA_CLI" \
        -m "$MODEL" -md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-sampling probabilistic \
        --spec-draft-n-max 7 -ngl 99 -t 16 -c 8192 -b 512 -ub 512 -fa on -ctk q8_0 -ctv q8_0 \
        --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --seed 42 -n 64 \
        -f "$PROMPT_CENSUS" --no-display-prompt --single-turn -lv 4 > "$TMP/$tag.log" 2>&1
}
sampled_arm census
[ $? -eq 0 ] || fail "sampled census default arm exit"
need 'DFlash2 adaptive: using draft depth 3' "$TMP/census.log" "default logs adaptive depth 3"
need 'DFlash2 adaptive: using draft depth 7' "$TMP/census.log" "default logs adaptive depth 7"
sampled_arm census_off LLAMA_DFLASH2_ADAPTIVE=0
[ $? -eq 0 ] || fail "sampled census kill-switch arm exit"
forbid 'DFlash2 adaptive:' "$TMP/census_off.log" "kill switch logs no adaptive census"

# ---- greedy neutrality (the guard excludes greedy drafting) -------------------------------------
for arm in on off; do
    local_env=""
    [ "$arm" = off ] && local_env="LLAMA_DFLASH2_ADAPTIVE=0"
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 $local_env timeout 300 "$LLAMA_CLI" \
        -m "$MODEL" -md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-n-max 7 \
        -ngl 99 -t 16 -c 4096 -b 512 -ub 512 -fa on -ctk q8_0 -ctv q8_0 \
        --temp 0 --seed 42 -n "$NGEN_GREEDY" -f "$PROMPT_CENSUS" --no-display-prompt --single-turn \
        > "$TMP/greedy-$arm.log" 2>&1 || fail "greedy $arm exit"
done
H_ON="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/greedy-on.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p')"
H_OFF="$(python3 "$REPO_DIR/scripts/extract-generated.py" "$TMP/greedy-off.log" 2>/dev/null | sed -nE 's/.*sha=([0-9a-f]+).*/\1/p')"
echo "    greedy hashes: on=$H_ON off=$H_OFF"
if [ -n "$H_ON" ] && [ "$H_ON" = "$H_OFF" ]; then
    pass "greedy DFlash2 text identical default vs kill switch ($H_ON)"
else
    fail "greedy DFlash2 text differs or is empty"
fi

# ---- sampled throughput A/B (default on vs kill switch) ----------------------------------------
ab_arm() { # tag env
    local tag="$1" envs="$2"
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 $envs timeout 400 "$LLAMA_CLI" \
        -m "$MODEL" -md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-sampling probabilistic \
        --spec-draft-n-max 7 -ngl 99 -t 16 -c 16384 -b 512 -ub 512 -fa on -ctk q8_0 -ctv q8_0 \
        --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --seed 42 -n "$NGEN_AB" \
        -f "$PROMPT_AB" --no-display-prompt --single-turn > "$TMP/$tag.log" 2>&1
}
BEST_ON=0; BEST_OFF=0
for r in 1 2; do
    ab_arm "ab_on_$r" "" || { fail "sampled A/B default arm $r exit"; continue; }
    ab_arm "ab_off_$r" "LLAMA_DFLASH2_ADAPTIVE=0" || { fail "sampled A/B kill-switch arm $r exit"; continue; }
    ON=$(gen_tps "$TMP/ab_on_$r.log"); OFF=$(gen_tps "$TMP/ab_off_$r.log")
    echo "    round $r: default=${ON:-?} t/s  kill-switch=${OFF:-?} t/s"
    awk -v a="$ON" -v b="$BEST_ON" 'BEGIN{exit !(a+0>b+0)}' && BEST_ON="$ON"
    awk -v a="$OFF" -v b="$BEST_OFF" 'BEGIN{exit !(a+0>b+0)}' && BEST_OFF="$OFF"
done
if [ -n "$BEST_ON" ] && [ -n "$BEST_OFF" ] && [ "$BEST_ON" != 0 ] && [ "$BEST_OFF" != 0 ]; then
    GAIN=$(awk -v a="$BEST_ON" -v b="$BEST_OFF" 'BEGIN{printf "%.4f", a/b}')
    echo "    best default=$BEST_ON t/s kill-switch=$BEST_OFF t/s gain=$GAIN (min $MIN_GAIN)"
    awk -v g="$GAIN" -v m="$MIN_GAIN" 'BEGIN{exit !(g+0 >= m+0)}' \
        && pass "adaptive sampled decode gain >= ${MIN_GAIN}x" \
        || fail "adaptive sampled decode gain $GAIN < ${MIN_GAIN}x"
else
    fail "sampled A/B did not produce both rates"
fi

# ---- Meta tensor split: default off, explicit override on --------------------------------------
if [ -n "$DEV_TENSOR" ]; then
    tensor_arm() { # tag env...
        local tag="$1"; shift
        env HIP_VISIBLE_DEVICES="$DEV_TENSOR" ROCBLAS_USE_HIPBLASLT=0 "$@" timeout 300 "$LLAMA_CLI" \
            -m "$MODEL" -md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-sampling probabilistic \
            --spec-draft-n-max 7 -ngl 99 -t 16 -c 4096 -b 512 -ub 512 -fa on -ctk q8_0 -ctv q8_0 \
            -sm tensor -mg 0 --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --seed 42 -n 32 \
            -f "$PROMPT_CENSUS" --no-display-prompt --single-turn -lv 4 > "$TMP/$tag.log" 2>&1
    }
    tensor_arm tensor_off
    [ $? -eq 0 ] || fail "tensor-split default arm exit"
    forbid 'DFlash2 adaptive:' "$TMP/tensor_off.log" "Meta tensor split default leaves adaptive off"
    tensor_arm tensor_on LLAMA_DFLASH2_ADAPTIVE=1
    [ $? -eq 0 ] || fail "tensor-split override arm exit"
    need 'DFlash2 adaptive: using draft depth (3|7)' "$TMP/tensor_on.log" "explicit LLAMA_DFLASH2_ADAPTIVE=1 re-enables on tensor split"
else
    echo "SKIP: Meta tensor-split arm (DEV_TENSOR empty)"
fi

# ---- two-slot server smoke (concurrent code+prose, sampled, adaptive default on) ----------------
if [ -n "$PORT" ]; then
    env HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 timeout 300 "$LLAMA_SERVER" \
        -m "$MODEL" -md "$DRAFTER" --spec-type draft-dflash2 --spec-draft-sampling probabilistic \
        --spec-draft-n-max 7 -ngl 99 -t 16 -c 16384 -np 2 --kv-unified -fa on -ctk q8_0 -ctv q8_0 \
        --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --seed 42 --host 127.0.0.1 --port "$PORT" -lv 4 \
        > "$TMP/server.log" 2>&1 &
    SRV_PID=$!
    READY=0
    for _ in $(seq 1 120); do
        kill -0 "$SRV_PID" 2>/dev/null || break
        if python3 - "$PORT" <<'PY' >/dev/null 2>&1
import sys, urllib.request
urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=2).read()
PY
        then READY=1; break; fi
        sleep 1
    done
    if [ "$READY" = 1 ]; then
        python3 - "$PORT" "$PROMPT_A" "$PROMPT_B" <<'PY' > "$TMP/slots.txt" 2>&1
import json, sys, threading, urllib.request
port, pa, pb = sys.argv[1], sys.argv[2], sys.argv[3]
res = {}
def req(name, path):
    prompt = open(path, encoding="utf-8").read()
    data = json.dumps({"prompt": prompt, "n_predict": 64, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
                       "min_p": 0.0, "seed": 42, "cache_prompt": False}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=data,
                               headers={"Content-Type": "application/json"})
    try:
        j = json.loads(urllib.request.urlopen(r, timeout=240).read())
        res[name] = (len(j.get("content", "")), j.get("timings", {}).get("predicted_n", 0),
                     j.get("timings", {}).get("draft_n_accepted", 0))
    except Exception as e:
        res[name] = ("ERR", str(e), 0)
ts = [threading.Thread(target=req, args=(n, p)) for n, p in (("code", pa), ("prose", pb))]
for t in ts: t.start()
for t in ts: t.join()
for k in ("code", "prose"):
    print(k, *res[k])
PY
        cat "$TMP/slots.txt"
        if grep -q '^code [0-9]' "$TMP/slots.txt" && grep -q '^prose [0-9]' "$TMP/slots.txt" && \
           ! grep -q ' ERR ' "$TMP/slots.txt"; then
            pass "two-slot concurrent sampled requests completed"
        else
            fail "two-slot concurrent sampled requests failed"
        fi
        if awk '$1!="ERR" && $3==64 && $4>0 {ok++} END{exit !(ok==2)}' "$TMP/slots.txt"; then
            pass "two-slot requests each predicted 64 tokens with draft acceptance > 0"
        else
            fail "two-slot request token budget or draft acceptance missing"
        fi
        need 'DFlash2 adaptive: using draft depth' "$TMP/server.log" "two-slot server ran the adaptive census"
        forbid 'abort|GGML_ASSERT|failed to process speculative' "$TMP/server.log" "two-slot server log has no abort/assert"
    else
        fail "two-slot server did not become ready"
    fi
    kill "$SRV_PID" >/dev/null 2>&1 || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
else
    echo "SKIP: two-slot server smoke (PORT empty)"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU faults in the run window"
    fi
fi

if [ "$FAILED" = 0 ]; then
    echo "PASS (gate 81)"
    exit 0
else
    echo "FAIL (gate 81)"
    exit 1
fi
