#!/usr/bin/env bash
# qwen4exp sparse-MTP draft KV window gate (gate 77, contributor PR #632, block 0014).
#
# WHY THIS EXISTS
#   The qwen4exp MTP draft attends sparsely (QSA) by default (`LLAMA_MTP_SPARSE`, on): its
#   `create_memory` branch builds a `llama_memory_hybrid_idx` (attention + indexer cache), and
#   `graph_mtp` follows that memory type.  That memory has NO draft KV window -- the indexer cache
#   cannot be a ring, and before this fix `--spec-draft-kv-window auto|N` was silently ignored on
#   the default sparse path (no granted INFO, no declined WARN, draft cache stayed -c cells).
#   Since r626 a granted window routes the MTP context to the plain KV cache with dense draft
#   attention (the same memory and graph as `LLAMA_MTP_SPARSE=0` + window), logged in an INFO
#   naming the reroute plus the ordinary window-geometry INFO; a declined window keeps the sparse
#   hybrid-idx cache at full `-c` cells and logs the same WARN the plain path prints.
#
# WHAT IT CHECKS
#   HARD  * no arm aborts, and scripts/check-gpu-faults.sh reads the kernel journal clean over the
#           gate's window (skipped with --no-faults)
#   HARD  * default arm (LLAMA_MTP_SPARSE on, window 0): the sparse hybrid-idx memory is built, NO
#           `MTP draft KV window` line appears (default unchanged and silent), and the draft reserve
#           reads `kv cells <CTX>` (full cache)
#   HARD  * granted arm (default sparse + `--spec-draft-kv-window WIN`): the reroute INFO AND the
#           geometry INFO (`draft cache 1536 of <CTX> cells`) are present, the hybrid-idx memory
#           line is absent, only the target's indexer cache is created (one `creating indexer KV
#           cache` line, not two), the reserve reads `kv cells 1536, MTP draft window`, and the
#           target's greedy text equals the default arm's
#   HARD  * reference arm (`LLAMA_MTP_SPARSE=0` + same window): same text AND the exact same draft
#           acceptance counts as the granted arm -- the reroute really produces the same memory
#           and graph as sparse-off, not merely a same-looking text
#   HARD  * declined arm (default sparse + `--spec-draft-kv-window CTX`): the declined WARN is
#           logged, the sparse hybrid-idx memory stays (two indexer caches, full `-c` cells), no
#           granted/geometry INFO appears, and the text/acceptance equal the default arm's
#   HARD  * auto-decline arm (`--spec-draft-kv-window auto`, CTX 67584, 2 slots unified): the
#           auto WARN names the 65536-cell cap, the sparse hybrid-idx memory stays, and no window
#           INFO appears
#   INFO  draft cache/VRAM geometry and draft acceptance per arm
#
# Usage: ./gate-qwen4exp-mtp-window.sh [--keep] [--no-faults]
# Env:  BUILD_DIR, LLAMA_SERVER, MODEL, PROMPT, GPU, CTX, WIN, NGEN, NMAX, PORT, KEEPOUT
#
# Exit: 0 = PASS, 1 = FAIL, 2 = usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$REPO_DIR/scripts/rocmlib.sh"

BUILD_DIR="${BUILD_DIR:-$HOME/llama.cpp/build-rocm}"
LLAMA_SERVER="${LLAMA_SERVER:-$BUILD_DIR/bin/llama-server}"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
GPU="${GPU:-0}"
CTX="${CTX:-8192}"
WIN="${WIN:-1024}"
NGEN="${NGEN:-64}"
NMAX="${NMAX:-2}"
PORT="${PORT:-18177}"
KEEPOUT="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$KEEPOUT"
KEEP=0
FAULTS=1
for a in "$@"; do case "$a" in
    --keep) KEEP=1 ;;
    --no-faults) FAULTS=0 ;;
    -h|--help) sed -n '2,/^set -uo pipefail/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo pipefail/d'; exit 0 ;;
    *) echo "usage: $0 [--keep] [--no-faults]" >&2; exit 2 ;;
esac; done

[ -x "$LLAMA_SERVER" ] || { echo "ERROR: no llama-server at $LLAMA_SERVER" >&2; exit 2; }
[ -f "$MODEL" ]        || { echo "ERROR: no model at $MODEL" >&2; exit 2; }
[ -f "$PROMPT" ]       || { echo "ERROR: no prompt at $PROMPT" >&2; exit 2; }
command -v python3 >/dev/null || { echo "ERROR: python3 is required" >&2; exit 2; }
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "ERROR: something is already listening on port $PORT (set PORT=...)" >&2
    exit 2
fi

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
cleanup() {
    [ -n "${SRV_PID:-}" ] && kill "$SRV_PID" 2>/dev/null && wait "$SRV_PID" 2>/dev/null
    if [ "$KEEP" = 1 ]; then echo "kept: $KEEPOUT"; else rm -rf "$KEEPOUT"; fi
}
trap cleanup EXIT

FAILS=0
fail() { echo "  FAIL  $*"; FAILS=$((FAILS + 1)); }
pass() { echo "  ok    $*"; }
info() { echo "  info  $*"; }

# arm state: ARM_CTX / ARM_NPAR / ARM_EXTRA_ENV / ARM_ENV
ARM_CTX=""
ARM_NPAR=1

stop_server() {
    if [ -n "${SRV_PID:-}" ]; then
        kill "$SRV_PID" 2>/dev/null
        wait "$SRV_PID" 2>/dev/null
        SRV_PID=""
    fi
}

# run_arm <tag> <env-assignments> <extra args...>
# Starts one server arm, sends one greedy completion, hashes the HTTP content, stops it.
run_arm() {
    local tag="$1" arm_env="$2"; shift 2
    local dir="$KEEPOUT/$tag"; mkdir -p "$dir"
    local ctx="${ARM_CTX:-$CTX}" npar="${ARM_NPAR:-1}"
    env LD_LIBRARY_PATH="$(rocm_ld_library_path)" HIP_VISIBLE_DEVICES="$GPU" MTP_DRAFT_N_UBATCH=512 $arm_env \
        "$LLAMA_SERVER" -m "$MODEL" -ngl 999 -fa on -c "$ctx" -ctk q8_0 -ctv q8_0 \
        -np "$npar" --kv-unified --spec-type draft-mtp --spec-draft-n-max "$NMAX" \
        -t 8 --poll 0 -lv 4 --host 127.0.0.1 --port "$PORT" "$@" > "$dir/log.txt" 2>&1 &
    SRV_PID=$!
    local up=0
    for _ in $(seq 1 600); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then up=1; break; fi
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 1
    done
    if [ "$up" -ne 1 ]; then
        fail "$tag: server did not come up (see $dir/log.txt)"
        tail -5 "$dir/log.txt" | sed 's/^/      /'
        stop_server
        return 1
    fi
    python3 - "$PORT" "$PROMPT" "$NGEN" "$tag" "$dir/content.sha" <<'PY'
import hashlib, json, sys, urllib.request
port, prompt, ngen, tag, out = sys.argv[1], open(sys.argv[2], encoding="utf-8").read(), int(sys.argv[3]), sys.argv[4], sys.argv[5]
body = json.dumps({"prompt": prompt, "n_predict": ngen, "temperature": 0, "seed": 42,
                   "cache_prompt": True}).encode()
req = urllib.request.Request("http://127.0.0.1:%s/completion" % port, data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.load(r)
text = d.get("content") or ""
open(out, "w").write("%s %d" % (hashlib.sha256(text.encode()).hexdigest()[:12], len(text)))
print("  info  %s: reply %d chars sha=%s" % (tag, len(text), hashlib.sha256(text.encode()).hexdigest()[:12]))
PY
    stop_server
}

sha_of() { awk '{print $1}' "$KEEPOUT/$1/content.sha" 2>/dev/null; }
acc_of() { grep -oE 'draft acceptance = [0-9.]+ \([^)]*\)' "$KEEPOUT/$1/log.txt" 2>/dev/null | tail -1; }
abort_in() { grep -qiE 'GGML_ASSERT|terminate called|Segmentation fault|ROCm error|HIP error' "$KEEPOUT/$1/log.txt"; }
idx_count() { local tag="$1" cells="$2"; grep -c "creating indexer KV cache, size = $cells cells" "$KEEPOUT/$tag/log.txt" || true; }

echo "==> qwen4exp sparse-MTP draft KV window gate (gate 77)"
echo "    server=$LLAMA_SERVER  model=$(basename "$MODEL")  gpu=$GPU  ctx=$CTX  win=$WIN  ngen=$NGEN  nmax=$NMAX"

ARM_CTX="$CTX"; ARM_NPAR=1
run_arm def "" || true
run_arm win "" --spec-draft-kv-window "$WIN" || true
run_arm off_win "LLAMA_MTP_SPARSE=0" --spec-draft-kv-window "$WIN" || true
run_arm decl "" --spec-draft-kv-window "$CTX" || true

ARM_CTX=67584; ARM_NPAR=2
run_arm auto_decl "" --spec-draft-kv-window auto || true
ARM_CTX="$CTX"; ARM_NPAR=1

for tag in def win off_win decl auto_decl; do
    if [ -f "$KEEPOUT/$tag/log.txt" ] && abort_in "$tag"; then
        fail "$tag: an arm aborted"
    fi
done

h_def=$(sha_of def)
h_win=$(sha_of win)
h_off=$(sha_of off_win)
h_decl=$(sha_of decl)
h_auto=$(sha_of auto_decl)
acc_def=$(acc_of def)
acc_win=$(acc_of win)
acc_off=$(acc_of off_win)
acc_decl=$(acc_of decl)
info "def=$h_def  win=$h_win  off_win=$h_off  decl=$h_decl  auto_decl=$h_auto"

# default: sparse hybrid-idx, window silent, full-cache reserve
if grep -q 'MTP context uses a hybrid-idx memory (sparse draft attention)' "$KEEPOUT/def/log.txt"; then
    pass "default: sparse hybrid-idx memory built"
else
    fail "default: sparse hybrid-idx memory line missing"
fi
if grep -qE 'MTP draft KV window' "$KEEPOUT/def/log.txt"; then
    fail "default: printed a window INFO/WARN at --spec-draft-kv-window 0"
else
    pass "default: no window line at default 0"
fi
if grep -q "kv cells $CTX" "$KEEPOUT/def/log.txt"; then
    pass "default: draft reserve charges the full $CTX cells"
else
    fail "default: draft reserve did not read kv cells $CTX"
fi

# granted: reroutes to plain KV with dense draft attention, window geometry line, one indexer cache
cells="$(python3 -c 'print(((int(__import__("sys").argv[1]) + 512 + 255)//256)*256)' "$WIN")"
if grep -q 'create_memory: MTP draft KV window granted -> plain KV cache + dense draft attention' "$KEEPOUT/win/log.txt"; then
    pass "win: reroute INFO printed"
else
    fail "win: reroute INFO missing"
fi
if grep -q "MTP draft KV window = $WIN cells per sequence (draft cache $cells of $CTX cells" "$KEEPOUT/win/log.txt"; then
    pass "win: window geometry INFO reads $WIN / $cells / $CTX cells"
else
    fail "win: window geometry INFO missing or wrong (expected $WIN / $cells / $CTX)"
fi
if grep -q 'MTP context uses a hybrid-idx memory' "$KEEPOUT/win/log.txt"; then
    fail "win: sparse hybrid-idx memory was still built"
else
    pass "win: hybrid-idx memory not built"
fi
n_idx=$(idx_count win "$CTX")
if [ "$n_idx" = 1 ]; then
    pass "win: only the target's indexer cache was created (no draft indexer cache)"
else
    fail "win: expected 1 indexer cache creation, found $n_idx"
fi
if grep -q "kv cells $cells, MTP draft window" "$KEEPOUT/win/log.txt"; then
    pass "win: draft reserve follows the window ($cells cells)"
else
    fail "win: draft reserve did not read kv cells $cells, MTP draft window"
fi
if [ -n "$h_def" ] && [ "$h_def" = "$h_win" ]; then
    pass "win: greedy text identical to default ($h_win)"
else
    fail "win: text differs default=$h_def win=$h_win"
fi

# reference sparse-off+window: same text and identical acceptance counts
if grep -q "create_memory_attn: MTP draft KV window = $WIN cells per sequence (draft cache $cells of $CTX cells" "$KEEPOUT/off_win/log.txt"; then
    pass "off_win: plain cache window geometry matches, reference armed"
else
    fail "off_win: reference window line missing or wrong"
fi
if grep -q 'MTP context uses a hybrid-idx memory' "$KEEPOUT/off_win/log.txt"; then
    fail "off_win: hybrid-idx memory built with LLAMA_MTP_SPARSE=0"
else
    pass "off_win: plain cache (no hybrid-idx)"
fi
if [ -n "$h_def" ] && [ "$h_def" = "$h_off" ]; then
    pass "off_win: greedy text identical to default ($h_off)"
else
    fail "off_win: text differs default=$h_def off_win=$h_off"
fi
if [ -n "$acc_win" ] && [ "$acc_win" = "$acc_off" ]; then
    pass "win == off_win draft acceptance ($acc_win)"
else
    fail "win draft acceptance differs from sparse-off+window: win='$acc_win' off_win='$acc_off'"
fi

# declined explicit N: WARN logged, sparse stays, full cache, text/acceptance equal default
if grep -q 'create_memory: MTP draft KV window: declined for' "$KEEPOUT/decl/log.txt" && \
   grep -q 'spec-draft-kv-window N: N would not fit' "$KEEPOUT/decl/log.txt"; then
    pass "decl: declined WARN names the explicit N"
else
    fail "decl: declined WARN missing"
fi
if grep -q 'MTP context uses a hybrid-idx memory (sparse draft attention)' "$KEEPOUT/decl/log.txt"; then
    pass "decl: sparse hybrid-idx memory stays"
else
    fail "decl: sparse hybrid-idx memory line missing"
fi
if grep -qE 'MTP draft KV window granted|create_memory_attn: MTP draft KV window =' "$KEEPOUT/decl/log.txt"; then
    fail "decl: granted/window INFO printed on a declined window"
else
    pass "decl: no granted/geometry INFO on decline"
fi
n_idx=$(idx_count decl "$CTX")
if [ "$n_idx" = 2 ]; then
    pass "decl: draft indexer cache kept (2 indexer caches, full $CTX cells)"
else
    fail "decl: expected 2 indexer cache creations (target + sparse draft), found $n_idx"
fi
if [ -n "$h_def" ] && [ "$h_def" = "$h_decl" ]; then
    pass "decl: greedy text identical to default ($h_decl)"
else
    fail "decl: text differs default=$h_def decl=$h_decl"
fi
if [ -n "$acc_def" ] && [ "$acc_def" = "$acc_decl" ]; then
    pass "decl draft acceptance identical to default ($acc_decl)"
else
    fail "decl draft acceptance differs from default: def='$acc_def' decl='$acc_decl'"
fi

# auto declined at 2 slots x CTX 67584: WARN names the cap, sparse stays, no window INFO
if grep -q 'create_memory: MTP draft KV window: declined for' "$KEEPOUT/auto_decl/log.txt" && \
   grep -q 'spec-draft-kv-window auto: 65536 cells would not fit' "$KEEPOUT/auto_decl/log.txt"; then
    pass "auto_decl: declined WARN names the auto cap"
else
    fail "auto_decl: declined AUTO WARN missing"
fi
if grep -q 'MTP context uses a hybrid-idx memory (sparse draft attention)' "$KEEPOUT/auto_decl/log.txt"; then
    pass "auto_decl: sparse hybrid-idx memory stays"
else
    fail "auto_decl: sparse hybrid-idx memory line missing"
fi
if grep -qE 'MTP draft KV window granted|create_memory_attn: MTP draft KV window =' "$KEEPOUT/auto_decl/log.txt"; then
    fail "auto_decl: granted/window INFO printed on a declined auto window"
else
    pass "auto_decl: no granted/geometry INFO on auto decline"
fi
if [ -n "$h_def" ] && [ "$h_def" = "$h_auto" ]; then
    pass "auto_decl: greedy text identical to default ($h_auto)"
else
    fail "auto_decl: text differs default=$h_def auto_decl=$h_auto"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if timeout 120 bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$GATE_SINCE_TS" >/dev/null 2>&1; then
        pass "no GPU fault in gate window"
    else
        fail "GPU fault in gate window"
    fi
fi

echo
if [ "$FAILS" -ne 0 ]; then
    echo "RESULT: FAIL ($FAILS failure(s); logs in $KEEPOUT)"
    KEEP=1
    exit 1
fi
echo "RESULT: PASS (logs in $KEEPOUT)"
