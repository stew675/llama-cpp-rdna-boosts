#!/usr/bin/env bash
# Multimodal-projector host weights gate (gate 86; contributor PR #647, r641).
#
# WHY THIS EXISTS
#   `--mmproj-host-weights` (LLAMA_ARG_MMPROJ_HOST_WEIGHTS) keeps the large projector weight tensors
#   (>= 256 KiB) in the device's pinned host buffer type (`ggml_backend_dev_host_buffer_type`) while the
#   encoder still runs on the GPU: the scheduler uploads them through its staging pipeline.  Norms and
#   biases stay on the device so layer norms remain fused, and the encoder scheduler runs every op with
#   host weights on the device (`ggml_backend_sched_set_offload_all`) so a small batch never mixes CPU
#   and GPU rounding.  Off by default; `--no-mmproj-host-weights` / `=0` is the explicit off form.
#
#   The feature is an exact relocation (same GPU kernels, same uploaded bytes), so the greedy text and
#   compute are identical to a full GPU offload; what proves it is the load-tensor census line naming the
#   host buffer and the MiB it holds, the scheduler's host-weight staging line, the text identity across
#   the flag / explicit off / env spelling, the CPU no-op pair, and the server arm that exercises the
#   server-context plumbing.
#
# WHAT IT CHECKS
#   text            same-seed greedy `llama-mtmd-cli` text (stdout, no `-lv`) is byte-identical across
#                   default, `--mmproj-host-weights`, `--no-mmproj-host-weights` and
#                   `LLAMA_ARG_MMPROJ_HOST_WEIGHTS=1`; and `--no-mmproj-offload` == `--no-mmproj-offload
#                   --mmproj-host-weights` (the flag is inert without GPU offload)
#   census          `-lv 4` host arm prints `load_tensors: ... <N> MiB in <K> large weight tensors kept in
#                   <...Host> (uploaded by the scheduler)` with N >= 50 % of the mmproj file, and
#                   `pipeline staging: <S> host-weight split(s)` with S > 0; default and explicit-off arms
#                   print no host-weights line; the CPU arm stays on the CPU backend with no host line
#   server          `llama-server --mmproj-host-weights -lv 4` reaches `/health` and logs the host-weights
#                   load line plus the mtmd encoder backend (server-context plumbing)
#   every arm exits 0 and the GPU journal is clean (`--no-faults` skips)
#
# Usage: ./gate-mmproj-host-weights.sh [--no-faults] [--keep]
# Env:   MTMD_CLI, LLAMA_SERVER, MODEL, MMPROJ, IMAGE, PROMPT, GPU (default 0), CTX (4096), NGEN (32),
#        TIMEOUT (240), PORT (18089)
# Exit:  0 = PASS, 1 = FAIL, 2 = prerequisite.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_BIN="${BIN:-$HOME/llama.cpp/build-rocm/bin}"
MTMD_CLI="${MTMD_CLI:-$LLAMA_BIN/llama-mtmd-cli}"
LLAMA_SERVER="${LLAMA_SERVER:-$LLAMA_BIN/llama-server}"
MODEL="${MODEL:-/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf}"
MMPROJ="${MMPROJ:-$(dirname "$MODEL")/mmproj-F16.gguf}"
IMAGE="${IMAGE:-$REPO_DIR/prompts/gate/cublas-residency-page.png}"
PROMPT="${PROMPT:-Describe the image in one sentence.}"
GPU="${GPU:-0}"
CTX="${CTX:-4096}"
NGEN="${NGEN:-32}"
TIMEOUT="${TIMEOUT:-240}"
PORT="${PORT:-18089}"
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
[ -x "$MTMD_CLI" ] || die "no llama-mtmd-cli at $MTMD_CLI"
[ -x "$LLAMA_SERVER" ] || die "no llama-server at $LLAMA_SERVER"
[ -f "$MODEL" ] || die "no model at $MODEL"
[ -f "$MMPROJ" ] || die "no mmproj at $MMPROJ"
[ -f "$IMAGE" ] || die "no image at $IMAGE"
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

echo "==> multimodal-projector host weights gate (gate 86)"
echo "    cli=$MTMD_CLI server=$LLAMA_SERVER model=$MODEL mmproj=$MMPROJ image=$IMAGE gpu=$GPU logs=$TMP"

MMPROJ_MIB="$(awk -v b="$(stat -c%s "$MMPROJ")" 'BEGIN { printf "%.1f", b / 1048576.0 }')"
echo "    mmproj file size: ${MMPROJ_MIB} MiB"

# run_text <tag> <extra flags...> [-- ENV=VAL ...]
run_text() {
    local tag="$1"; shift
    local -a flags=()
    local -a envs=()
    local saw_sep=0
    for a in "$@"; do
        if [ "$saw_sep" = 0 ] && [ "$a" = "--" ]; then saw_sep=1; continue; fi
        if [ "$saw_sep" = 0 ]; then flags+=("$a"); else envs+=("$a"); fi
    done
    local rc=0
    local -a base=(-m "$MODEL" --mmproj "$MMPROJ" --image "$IMAGE" -p "$PROMPT"
                  -n "$NGEN" --seed 42 --temp 0 -ngl 99 -c "$CTX")
    if [ "${#envs[@]}" -gt 0 ]; then
        env HIP_VISIBLE_DEVICES="$GPU" "${envs[@]}" timeout "$TIMEOUT" "$MTMD_CLI" \
            "${base[@]}" "${flags[@]}" > "$TMP/$tag.out" 2> "$TMP/$tag.log" || rc=$?
    else
        env HIP_VISIBLE_DEVICES="$GPU" timeout "$TIMEOUT" "$MTMD_CLI" \
            "${base[@]}" "${flags[@]}" > "$TMP/$tag.out" 2> "$TMP/$tag.log" || rc=$?
    fi
    if [ "$rc" -ne 0 ]; then fail "text arm $tag exit $rc"; fi
}

# run_census <tag> <extra flags...> [-- ENV=VAL ...]
run_census() {
    local tag="$1"; shift
    local -a flags=()
    local -a envs=()
    local saw_sep=0
    for a in "$@"; do
        if [ "$saw_sep" = 0 ] && [ "$a" = "--" ]; then saw_sep=1; continue; fi
        if [ "$saw_sep" = 0 ]; then flags+=("$a"); else envs+=("$a"); fi
    done
    local rc=0
    local -a base=(-m "$MODEL" --mmproj "$MMPROJ" --image "$IMAGE" -p "$PROMPT"
                  -n 4 --seed 42 --temp 0 -ngl 99 -c "$CTX" -lv 4)
    if [ "${#envs[@]}" -gt 0 ]; then
        env HIP_VISIBLE_DEVICES="$GPU" "${envs[@]}" timeout "$TIMEOUT" "$MTMD_CLI" \
            "${base[@]}" "${flags[@]}" > "$TMP/$tag.log" 2>&1 || rc=$?
    else
        env HIP_VISIBLE_DEVICES="$GPU" timeout "$TIMEOUT" "$MTMD_CLI" \
            "${base[@]}" "${flags[@]}" > "$TMP/$tag.log" 2>&1 || rc=$?
    fi
    if [ "$rc" -ne 0 ]; then fail "census arm $tag exit $rc"; fi
}

text_hash() {
    sed -E 's/[[:space:]]+$//' "$1" | grep -v '^[[:space:]]*$' > "$1.norm"
    local n
    n=$(wc -c < "$1.norm")
    if [ "$n" -lt 40 ]; then echo "EMPTY($n)"; return; fi
    sha256sum "$1.norm" | awk '{print $1}'
}

echo "-- greedy text identity (no -lv; stdout captured separately)"
run_text default
run_text host --mmproj-host-weights
run_text nohost --no-mmproj-host-weights
run_text envhost -- LLAMA_ARG_MMPROJ_HOST_WEIGHTS=1
run_text cpu --no-mmproj-offload
run_text cpuhost --no-mmproj-offload --mmproj-host-weights

H_DEFAULT="$(text_hash "$TMP/default.out")"
H_HOST="$(text_hash "$TMP/host.out")"
H_NOHOST="$(text_hash "$TMP/nohost.out")"
H_ENVHOST="$(text_hash "$TMP/envhost.out")"
H_CPU="$(text_hash "$TMP/cpu.out")"
H_CPUHOST="$(text_hash "$TMP/cpuhost.out")"
echo "    hashes: default=$H_DEFAULT host=$H_HOST nohost=$H_NOHOST envhost=$H_ENVHOST cpu=$H_CPU cpuhost=$H_CPUHOST"
if [ "$H_DEFAULT" != EMPTY* ] && [ -n "$H_DEFAULT" ] && [ "$H_HOST" = "$H_DEFAULT" ] && \
   [ "$H_NOHOST" = "$H_DEFAULT" ] && [ "$H_ENVHOST" = "$H_DEFAULT" ]; then
    pass "default == --mmproj-host-weights == --no-mmproj-host-weights == LLAMA_ARG_MMPROJ_HOST_WEIGHTS=1 text ($H_DEFAULT)"
else
    fail "host-weights text moved or was empty (default=$H_DEFAULT host=$H_HOST nohost=$H_NOHOST envhost=$H_ENVHOST)"
fi
if [ "$H_CPU" != EMPTY* ] && [ -n "$H_CPU" ] && [ "$H_CPUHOST" = "$H_CPU" ]; then
    pass "the flag is inert with --no-mmproj-offload ($H_CPU)"
else
    fail "the flag changed the CPU-offload arm (cpu=$H_CPU cpuhost=$H_CPUHOST)"
fi

echo "-- -lv 4 census (host buffer allocation, staging, explicit off, CPU inertness)"
run_census default
run_census host --mmproj-host-weights
run_census nohost --no-mmproj-host-weights
run_census envhost -- LLAMA_ARG_MMPROJ_HOST_WEIGHTS=1
run_census cpu --no-mmproj-offload --mmproj-host-weights

need 'load_tensors: .*large weight tensors kept in .*Host.* \(uploaded by the scheduler\)' "$TMP/host.log" \
    "host arm prints the host-weight load census"
HOST_MIB="$(sed -nE 's/.*: ([0-9]+\.[0-9]+) MiB in [0-9]+ large weight tensors kept in .*/\1/p' "$TMP/host.log" | head -1)"
HOST_N="$(sed -nE 's/.*: [0-9]+\.[0-9]+ MiB in ([0-9]+) large weight tensors kept in .*/\1/p' "$TMP/host.log" | head -1)"
echo "    host census: ${HOST_MIB:-<none>} MiB in ${HOST_N:-<none>} large tensors (file ${MMPROJ_MIB} MiB)"
if awk -v h="${HOST_MIB:-0}" -v f="$MMPROJ_MIB" 'BEGIN { exit !(h > 0 && h >= 0.5 * f) }'; then
    pass "host buffer holds >= 50 % of the mmproj file (${HOST_MIB} / ${MMPROJ_MIB} MiB)"
else
    fail "host buffer holds too little: '${HOST_MIB}' MiB vs file ${MMPROJ_MIB} MiB"
fi
need 'mtmd_backends: using ROCm' "$TMP/host.log" "host arm runs the encoder on the GPU backend"
need 'host weights enabled on .* \((integrated|discrete)\)' "$TMP/host.log" \
    "host arm logs the device class and host-weight path"
if grep -Eq 'host weights enabled on .* \(integrated\)' "$TMP/host.log"; then
    pass "integrated device reads the host buffer directly (no split upload needed below)"
else
    need 'pipeline staging: [1-9][0-9]* host-weight split\(s\)' "$TMP/host.log" \
        "discrete host arm stages host-weight splits through the scheduler pipeline"
fi
need 'load_tensors: .*large weight tensors kept in .*Host' "$TMP/envhost.log" \
    "LLAMA_ARG_MMPROJ_HOST_WEIGHTS=1 reaches the host-weight path"
for a in default nohost; do
    forbid 'large weight tensors kept in' "$TMP/$a.log" \
        "$a arm does not allocate the host-weight buffer"
    forbid 'host-weight split\(s\)' "$TMP/$a.log" \
        "$a arm stages no host-weight split"
done
forbid 'large weight tensors kept in' "$TMP/cpu.log" \
    "CPU arm ignores the host-weights flag"
need 'mtmd_backends: using CPU backend' "$TMP/cpu.log" \
    "CPU arm keeps the projector on the CPU backend"

echo "-- server arm (llama-server --mmproj-host-weights reaches /health and loads host weights)"
SRV_LOG="$TMP/server.log"
env HIP_VISIBLE_DEVICES="$GPU" timeout 120 "$LLAMA_SERVER" \
    -m "$MODEL" --mmproj "$MMPROJ" --mmproj-host-weights \
    -ngl 99 -c "$CTX" --host 127.0.0.1 --port "$PORT" -lv 4 > "$SRV_LOG" 2>&1 &
SRV_PID=$!
SRV_OK=0
for _ in $(seq 1 60); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then SRV_OK=1; break; fi
    sleep 1
done
if [ "$SRV_OK" = 1 ]; then pass "llama-server healthy with --mmproj-host-weights"; else fail "llama-server did not reach /health with --mmproj-host-weights"; fi
kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
need 'load_tensors: .*large weight tensors kept in .*Host' "$SRV_LOG" \
    "llama-server passes host_weights to mtmd (load census)"
need 'mtmd_context: .*ROCm.* compute buffer size' "$SRV_LOG" \
    "llama-server builds the mtmd encoder GPU context"
need '\[mtmd\] estimated worst-case memory usage of mmproj' "$SRV_LOG" \
    "llama-server measures the mmproj memory usage"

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
    echo "GATE 86: PASS"
    exit 0
else
    echo "GATE 86: FAIL"
    exit 1
fi
