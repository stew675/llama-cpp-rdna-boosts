#!/usr/bin/env bash
# V3 derived KQ mask for multi-stream KV caches (gate 89; contributor PR #648, r644).
#
# WHY THIS EXISTS
#   Non-unified multi-stream KV caches (`-np > 1` without `--kv-unified`) used to force the V3
#   derived kq mask off (`n_stream == 1` gate), so the compute reserve carried the dense F16
#   kq mask (hundreds of MiB at depth).  The delivery now derives a per-stream compact mask
#   behind `LLAMA_KQ_MASK_DERIVED_MULTISTREAM` (default ON, `=0` kill switch restoring the
#   old gate everywhere).  It is exact bit-for-bit (same visibility predicate, per-stream
#   descriptors), so a path that stopped being selected reads the same text: the census and
#   the compute-buffer delta are the non-vacuity oracles.
#
# WHAT IT CHECKS
#   * the standalone host predicate/bitmap oracle (`test-kq-derived-multistream`) PASSES and
#     its `--falsify` negative check exits non-zero;
#   * `llama-server -np 2 --no-kv-unified -lv 4`:
#       default   logs `derived kq mask flash attention enabled`;
#       switch=0  logs `derived kq mask disabled (multi-stream KV cache)`;
#       default's ROCm compute buffer is SMALLER than the kill-switch arm (the dense mask
#       was dropped from the reserve);
#   * two concurrent same-seed greedy `/completion` requests read byte-identical text in the
#     default and `LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0` arms (and complete with non-empty text);
#   * every arm exits 0 and the GPU journal is clean (`--no-faults` skips).
#
# Usage: ./gate-kq-mask-derived-multistream.sh [--no-faults] [--keep]
# Env:   LLAMA_SERVER, BIN, MODEL, PROMPT, GPU, PORT, CTX, UB, NGEN
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}"
BIN="${BIN:-$(dirname "$LLAMA_SERVER")}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
PROMPT="${PROMPT:-$REPO_DIR/prompts/prose-rdna-boosts.txt}"
GPU="${GPU:-0}"
PORT="${PORT:-18189}"
CTX="${CTX:-4096}"
UB="${UB:-512}"
NGEN="${NGEN:-24}"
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
[ -x "$LLAMA_SERVER" ] || die "no llama-server at $LLAMA_SERVER"
[ -x "$BIN/test-kq-derived-multistream" ] || die "no test-kq-derived-multistream in $BIN"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$PROMPT" ] || die "no prompt at $PROMPT"
TMP="${KEEPOUT:-$(mktemp -d)}"
mkdir -p "$TMP"
cleanup() { [ "$KEEP" = 1 ] || rm -rf "$TMP"; }
trap cleanup EXIT
SINCE="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILED=0
fail() { echo "FAIL: $*" >&2; FAILED=1; }
pass() { echo "PASS: $*"; }
need() { grep -Eq "$1" "$2" && pass "$3" || fail "$3"; }

echo "==> derived KQ mask multi-stream gate (gate 89)"
echo "    server=$LLAMA_SERVER model=$MODEL gpu=$GPU port=$PORT logs=$TMP"

echo "-- host predicate/bitmap oracle"
if env HIP_VISIBLE_DEVICES="$GPU" timeout 60 "$BIN/test-kq-derived-multistream" > "$TMP/host.log" 2>&1; then
    pass "host oracle PASS"
else
    fail "host oracle exit"
fi
if env HIP_VISIBLE_DEVICES="$GPU" timeout 60 "$BIN/test-kq-derived-multistream" --falsify > "$TMP/falsify.log" 2>&1; then
    fail "host oracle --falsify must fail"
else
    pass "host oracle --falsify rejected the broken predicate"
fi

run_arm() { # tag env-string
    local tag="$1"; local e="$2"
    local pid log="$TMP/server-$tag.log"
    # shellcheck disable=SC2086
    env HIP_VISIBLE_DEVICES="$GPU" $e "$LLAMA_SERVER" \
        -m "$MODEL" -ngl 99 -fa on -np 2 --no-kv-unified -c "$CTX" -b "$UB" -ub "$UB" \
        --host 127.0.0.1 --port "$PORT" -t 8 -lv 4 > "$log" 2>&1 &
    pid=$!
    local up=0
    for _ in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then up=1; break; fi
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    if [ "$up" -ne 1 ]; then
        fail "$tag: server did not come up"
        tail -5 "$log" | sed 's/^/      /' >&2
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        return 1
    fi
    python3 - "$PORT" "$NGEN" "$PROMPT" "$TMP/resp-$tag.json" <<'PY'
import concurrent.futures, json, sys, threading, urllib.request
port, ngen, prompt_file, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
prose = open(prompt_file, encoding="utf-8").read().strip()
# two equal-length prompts so the two slots can co-batch into one multi-stream ubatch
prompt = (prose[:1200] + "\n") if len(prose) >= 200 else (prose * 20)[:1200]
barrier = threading.Barrier(2)
def req(i):
    barrier.wait()
    data = json.dumps({"prompt": prompt, "n_predict": ngen, "temperature": 0.0,
                       "seed": 42, "cache_prompt": False}).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=data,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as f:
        return json.load(f)["content"]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    res = [f.result() for f in [ex.submit(req, 0), ex.submit(req, 1)]]
json.dump(res, open(out, "w"))
if not all(isinstance(x, str) and x.strip() for x in res):
    raise SystemExit("empty completion")
PY
    local rc=$?
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    [ "$rc" -eq 0 ] || fail "$tag: completion requests failed"
    return 0
}

echo "-- server arms (-np 2 --no-kv-unified)"
run_arm on ""
run_arm off "LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0"
need 'derived kq mask flash attention enabled' "$TMP/server-on.log" "default resolves the derived kq mask for multi-stream"
need 'derived kq mask disabled \(multi-stream KV cache\)' "$TMP/server-off.log" "kill switch restores the n_stream == 1 gate"
ON_MB="$(sed -nE 's/.*ROCm0 compute buffer size = *([0-9.]+) MiB.*/\1/p' "$TMP/server-on.log" | head -1)"
OFF_MB="$(sed -nE 's/.*ROCm0 compute buffer size = *([0-9.]+) MiB.*/\1/p' "$TMP/server-off.log" | head -1)"
echo "    ROCm0 compute buffer: on=${ON_MB:-?} MiB off=${OFF_MB:-?} MiB"
if [ -n "$ON_MB" ] && [ -n "$OFF_MB" ] && awk -v a="$ON_MB" -v b="$OFF_MB" 'BEGIN{exit !(a+0 < b+0)}'; then
    pass "default compute reserve drops the dense kq mask ($ON_MB < $OFF_MB MiB)"
else
    fail "default compute buffer not smaller than the kill-switch arm"
fi
if python3 - "$TMP/resp-on.json" "$TMP/resp-off.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
sys.exit(0 if a == b else 1)
PY
then
    pass "two concurrent greedy completions byte-identical default vs kill switch"
else
    fail "concurrent completion text differs default vs kill switch"
fi

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    if bash "$REPO_DIR/scripts/check-gpu-faults.sh" --since "$SINCE" --quiet; then
        pass "GPU journal clean"
    else
        fail "GPU journal has faults since $SINCE"
    fi
else
    echo "SKIP: GPU journal fault check (--no-faults)"
fi

if [ "$FAILED" -eq 0 ]; then
    echo "GATE 89: PASS"
    exit 0
else
    echo "GATE 89: FAIL"
    exit 1
fi
