#!/usr/bin/env bash
# Context-checkpoint short-tail gate: LLAMA_SERVER_CKPT_SHORT_TAIL (opt-in, default OFF).
#
# WHY THIS EXISTS (contributor PR #707, r720)
#   On a hybrid/recurrent (or SWA) model with context checkpoints enabled, the server stops 4 tokens before the
#   end of every prompt to create a checkpoint, so those last 4 tokens run as a forward pass of their own (plus
#   the state copy).  For a short prompt that is about half of the prompt time.  With
#   LLAMA_SERVER_CKPT_SHORT_TAIL=K (opt-in; default 0 = off, the pre-change behaviour), when a prompt batch starts
#   with at most K tokens left the break is skipped: the tokens run in one pass, no checkpoint is created for that
#   fresh short prompt, and a prompt with a cached prefix + short tail creates one at the start of the tail.  A
#   short prompt's output then equals `--ctx-checkpoints 0`; for a prompt starting with more than K tokens left
#   the split, the checkpoint at n_tokens - 4 and the text are unchanged.
#
# WHAT THIS GATE PROVES (gate 97)
#   HARD  * every arm exits cleanly (no GGML_ASSERT / abort / GPU fault) and the GPU journal is clean.
#   HARD  * default (variable unset) and the kill switch (LLAMA_SERVER_CKPT_SHORT_TAIL=0) are identical: same
#           short-prompt text and the same checkpoint at n_tokens - 4 for each short prompt -- the default is
#           OFF and the opt-in really is opt-in.
#   HARD  * the opt-in arm (=64) skips the checkpoint for every fresh short prompt (no `created context
#           checkpoint ... n_tokens = <prompt_n - 4>` line) and its short-prompt greedy text is byte-identical to
#           the stock `--ctx-checkpoints 0` arm -- the single-pass chunking is the only difference.
#   HARD  * a prompt starting with more than 64 tokens left is STEADY: text identical across default / =0 / =64
#           / --ctx-checkpoints 0, and the checkpoint at <prompt_n - 4> is created in default / =0 / =64 and
#           absent under --ctx-checkpoints 0.
#   HARD  * timing: median fresh short-prompt prompt_ms on =64 is at least 1.3x faster than default (the win the
#           opt-in exists for; measured ~2x on the delivery's boxes).
#   INFO  * per-arm prompt_n / prompt_ms / text hash and the short prompt's stock-vs-opt-in text relation (the
#           text may differ on a given model -- it is a chunking change, the same class as a different -ub; the
#           ORACLE is the byte-identity with `--ctx-checkpoints 0`).
#
# USAGE
#   ./scripts/gate-ckpt-short-tail.sh [--no-faults] [--keep]
# Env: LLAMA_SERVER (default ~/llama.cpp/build-rocm/bin/llama-server),
#      MODEL (default /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf, a hybrid/recurrent target),
#      GPU (default 0), SM (default layer), CTX (default 8192), PORT (default 18107),
#      TIMEOUT (default 600), KEEPOUT (default mktemp -d)
# Exit: 0 PASS (or SKIP: this config never makes context checkpoints), 1 FAIL, 2 usage/prerequisite error.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$(dirname "${BASH_SOURCE[0]}")/rocmlib.sh"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build-rocm/bin/llama-server}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
GPU="${GPU:-0}"
SM="${SM:-layer}"
CTX="${CTX:-8192}"
PORT="${PORT:-18107}"
TIMEOUT="${TIMEOUT:-600}"
KEEPOUT="${KEEPOUT:-}"
FAULTS=1
KEEP=0

for arg in "$@"; do
    case "$arg" in
        --no-faults) FAULTS=0 ;;
        --keep)      KEEP=1 ;;
        -h|--help)   sed -n '2,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//; /^set -uo/d'; exit 0 ;;
        *) echo "gate-ckpt-short-tail: unknown argument: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "gate-ckpt-short-tail: $*" >&2; exit 2; }
[ -x "$LLAMA_SERVER" ] || die "no llama-server at $LLAMA_SERVER"
[ -f "$MODEL" ]        || die "no model at $MODEL"
command -v python3 >/dev/null 2>&1 || die "python3 is required"
[ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ] || die "missing scripts/check-gpu-faults.sh"

if [ -n "$KEEPOUT" ]; then mkdir -p "$KEEPOUT" || die "cannot create $KEEPOUT"; else KEEPOUT="$(mktemp -d)"; fi
cleanup() { [ "$KEEP" -eq 1 ] || rm -rf "$KEEPOUT"; }
trap cleanup EXIT

if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    die "something is already listening on port $PORT (set PORT=...)"
fi

GATE_SINCE_TS="$(date -d '-1 second' '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() { printf 'FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
info() { printf 'INFO  %s\n' "$*"; }
skip() { printf 'SKIP  %s\n' "$*"; }

SRV_PID=""
stop_arm() {
    if [ -n "${SRV_PID:-}" ]; then
        kill "$SRV_PID" 2>/dev/null
        for _ in $(seq 1 60); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 0.5; done
        kill -9 "$SRV_PID" 2>/dev/null
        wait "$SRV_PID" 2>/dev/null
        SRV_PID=""
    fi
}

# drive one arm: start the server, run the probe, stop it.
# args: <arm> <env:unset|0|64> <extra server args>
run_arm() {
    local arm="$1" tail="$2" extra="${3:-}"
    local dir="$KEEPOUT/$arm"
    mkdir -p "$dir"
    local -a envs=(HIP_VISIBLE_DEVICES="$GPU" ROCBLAS_USE_HIPBLASLT=0 HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
                   LD_LIBRARY_PATH="$(rocm_ld_library_path)")
    [ "$tail" != unset ] && envs+=(LLAMA_SERVER_CKPT_SHORT_TAIL="$tail")
    # shellcheck disable=SC2086
    env "${envs[@]}" timeout "$TIMEOUT" "$LLAMA_SERVER" \
        -m "$MODEL" -ngl 99 -sm "$SM" -c "$CTX" -b 2048 -ub 2048 -fa on -ctk q8_0 -ctv q8_0 \
        -t 8 -lv 4 --host 127.0.0.1 --port "$PORT" $extra > "$dir/log.txt" 2>&1 &
    SRV_PID=$!
    local up=0
    for _ in $(seq 1 900); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then up=1; break; fi
        kill -0 "$SRV_PID" 2>/dev/null || break
        sleep 0.5
    done
    if [ "$up" -ne 1 ]; then
        echo "FAIL  $arm: the server did not come up (see $dir/log.txt)"
        tail -5 "$dir/log.txt" | sed 's/^/      /'
        stop_arm
        return 1
    fi
    python3 - "$PORT" "$dir/probe.json" <<'PY'
import hashlib, json, statistics, sys, urllib.request

port, out_file = sys.argv[1], sys.argv[2]
words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa".split()

def mk(n, k=0):
    return " ".join(words[(i * 7 + k * 3 + n) % len(words)] for i in range(n))

# three short prompts (<= 64 tokens) and one over-threshold prompt (> 64 tokens)
short_prompts = [
    "The capital of France is",
    "In a small village near the mountains, an old clockmaker repaired every clock brought to him. One winter morning a stranger arrived carrying",
    mk(19) + "\nExplain the pattern above in two sentences.",
]
long_prompt = mk(190, 1) + "\nWrite a detailed technical explanation of how a hash table handles collisions, with examples in C."
NP_SENTINEL = None

def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:%s%s" % (port, path),
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))

def gen(text, n):
    d = post("/completion", {"prompt": text, "n_predict": n, "temperature": 0, "top_k": 1,
                             "cache_prompt": False})
    t = d.get("timings", {}) or {}
    c = d.get("content") or ""
    return {"content": c, "sha": hashlib.sha256(c.encode()).hexdigest()[:16],
            "chars": len(c), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms")}

res = {"short": [], "long": None, "timing": {}}

# warm up (cold kernel load), then measure fresh short-prompt prompt_ms (median of 7)
gen(short_prompts[0], 1)
times = []
for i in range(7):
    r = gen(short_prompts[0], 1)
    times.append(r["prompt_ms"])
res["timing"]["short_ms"] = statistics.median(times)
res["timing"]["short_samples"] = times

# text arms: greedy 48 tokens for each short prompt and the long prompt
for p in short_prompts:
    res["short"].append(gen(p, 48))
res["long"] = gen(long_prompt, 48)

json.dump(res, open(out_file, "w"), indent=1)
PY
    local rc=$?
    stop_arm
    sleep 2
    return $rc
}

echo "==> context-checkpoint short-tail gate (PR #707, r720, gate 97)"
echo "    server=$LLAMA_SERVER  model=$(basename "$MODEL")  gpu=$GPU sm=$SM ctx=$CTX  logs=$KEEPOUT"

run_arm default unset "" || { echo "==> FAIL: the default arm did not run"; exit 1; }
run_arm zero    0     "" || { echo "==> FAIL: the kill-switch arm did not run"; exit 1; }
run_arm tail    64    "" || { echo "==> FAIL: the opt-in arm did not run"; exit 1; }
run_arm ck0     unset "--ctx-checkpoints 0" || { echo "==> FAIL: the --ctx-checkpoints 0 arm did not run"; exit 1; }

# a config whose checkpoints are disabled by the build (dense model, --ctx-checkpoints 0 default) would make
# the comparison vacuous: the default arm must really create a checkpoint at <prompt_n - 4> for a short prompt.
if ! grep -q "created context checkpoint" "$KEEPOUT/default/log.txt"; then
    skip "this config made no context checkpoints (need a hybrid/recurrent or SWA target; checkpoints are on by default)"
    echo "      logs kept in $KEEPOUT"
    exit 0
fi

python3 - "$KEEPOUT" <<'PY'
import json, re, sys

root = sys.argv[1]
fails = 0

def check(cond, msg):
    global fails
    if cond:
        print("PASS  " + msg)
    else:
        print("FAIL  " + msg)
        fails += 1

arms = {}
logs = {}
for a in ("default", "zero", "tail", "ck0"):
    arms[a] = json.load(open("%s/%s/probe.json" % (root, a)))
    logs[a] = open("%s/%s/log.txt" % (root, a), encoding="utf-8", errors="replace").read()

def ckpt_tokens(log):
    return [int(x) for x in re.findall(r"created context checkpoint \d+ of \d+ \(pos_min = -?\d+, pos_max = -?\d+, n_tokens = (\d+)", log)]

for a in ("default", "zero", "tail", "ck0"):
    log_abort = any(x in logs[a] for x in ("GGML_ASSERT", "terminate called", "Segmentation fault"))
    check(not log_abort, "%s: no abort/assert in log" % a)
    for name, r in [("short%d" % (i + 1), s) for i, s in enumerate(arms[a]["short"])] + [("long", arms[a]["long"])]:
        check(bool(r["content"]) and r["prompt_n"] is not None and r["prompt_ms"] is not None,
              "%s: %s completed (prompt_n=%s, %.1f ms, %d chars)" % (a, name, r["prompt_n"], r["prompt_ms"] or -1, r["chars"]))

# the short prompts really are short (<= 64 tokens); the long prompt really is over the threshold
short_ns = [s["prompt_n"] for s in arms["default"]["short"]]
long_n = arms["default"]["long"]["prompt_n"]
check(all(0 < n <= 64 for n in short_ns), "short prompts are <= 64 tokens (prompt_n=%s)" % short_ns)
check(long_n > 64, "over-threshold prompt is > 64 tokens (prompt_n=%d)" % long_n)

for a in ("default", "zero", "tail", "ck0"):
    toks = ckpt_tokens(logs[a])
    if a == "ck0":
        check(len(toks) == 0, "ck0 (--ctx-checkpoints 0): no context checkpoints created (got %d)" % len(toks))
        continue
    # every fresh short prompt must create a checkpoint at n_tokens = prompt_n - 4, except in the opt-in arm
    for i, n in enumerate(short_ns):
        want = n - 4
        found = want in toks
        if a == "tail":
            check(not found, "tail (=64): short%d skipped the n-4 checkpoint (n_tokens=%d absent)" % (i + 1, want))
        else:
            check(found, "%s: short%d created the n-4 checkpoint (n_tokens=%d present)" % (a, i + 1, want))
    # the long prompt must keep the split+checkpoint in every checkpoint-enabled arm
    check((long_n - 4) in toks, "%s: long prompt created the n-4 checkpoint (n_tokens=%d present)" % (a, long_n - 4))

# text oracles
for i in range(len(short_ns)):
    hs = {a: arms[a]["short"][i]["sha"] for a in ("default", "zero", "tail", "ck0")}
    check(hs["default"] == hs["zero"], "short%d: default == kill switch (=0) text (%s)" % (i + 1, hs["default"]))
    check(hs["tail"] == hs["ck0"], "short%d: opt-in (=64) == --ctx-checkpoints 0 text (%s)" % (i + 1, hs["tail"]))
    print("INFO  short%d text hashes: default=%s zero=%s tail=%s ck0=%s%s" % (
        i + 1, hs["default"], hs["zero"], hs["tail"], hs["ck0"],
        "" if hs["default"] == hs["tail"] else "  (stock text moved; opt-in matches ck0)"))

hl = {a: arms[a]["long"]["sha"] for a in ("default", "zero", "tail", "ck0")}
check(hl["default"] == hl["zero"] and hl["default"] == hl["tail"],
      "long prompt text identical across default/zero/tail (%s)" % hl["default"])
print("INFO  long prompt text hashes: default=%s zero=%s tail=%s ck0=%s (ck0 disables every break, so it need not match)" % (
    hl["default"], hl["zero"], hl["tail"], hl["ck0"]))

# timing: the opt-in must be at least 1.3x faster on the fresh short prompt (median of 7)
td = arms["default"]["timing"]["short_ms"]
t0 = arms["zero"]["timing"]["short_ms"]
tt = arms["tail"]["timing"]["short_ms"]
tc = arms["ck0"]["timing"]["short_ms"]
ratio = td / tt if tt and tt > 0 else 0
print("INFO  short-prompt median prompt_ms: default=%.1f zero=%.1f tail=%.1f ck0=%.1f (%.2fx)" % (td, t0, tt, tc, ratio))
check(abs(td - t0) <= max(3.0, 0.15 * td), "default and kill switch timing agree (%.1f vs %.1f ms)" % (td, t0))
check(ratio >= 1.3, "opt-in is at least 1.3x faster than default on a short prompt (%.2fx)" % ratio)

sys.exit(1 if fails else 0)
PY
rc=$?
[ "$rc" -ne 0 ] && FAILS=$((FAILS + 1))

if [ "$FAULTS" -eq 1 ]; then
    if [ -n "$GATE_SINCE_TS" ]; then
        fault_args=(--since "$GATE_SINCE_TS")
    else
        fault_args=()
    fi
    if "$REPO_DIR/scripts/check-gpu-faults.sh" "${fault_args[@]}" --quiet; then
        pass "GPU kernel journal clean over the gate window"
    else
        fail "GPU kernel journal reported faults over the gate window"
    fi
else
    info "GPU journal check skipped (--no-faults)"
fi

echo "==> gate-ckpt-short-tail: $([ "$FAILS" -eq 0 ] && echo PASS || echo "FAIL ($FAILS)")"
[ "$FAILS" -eq 0 ]
