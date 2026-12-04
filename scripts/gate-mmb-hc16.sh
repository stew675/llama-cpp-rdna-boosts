#!/usr/bin/env bash
# The MMB HC16 continuation-chunk gate (GitHub issue #431, r425).
#
# WHY THIS EXISTS
#   qwen4exp's hyper-connection "gate" is a dense MUL_MAT [K=320, M=10240].  On gfx1151 the delivery's
#   MMB HC16 path lets that producer write a BF16 side copy into a pinned producer slot and skip its
#   F32 output, and the fused `DSV4_HC_PRE` consumer reads the BF16 slot instead.  The optimisation is
#   correct for a short prompt.  It is NOT correct for a LONG PREFILL: the canonical 5.3K-token prose
#   chat, the reporter's ~71K prompt, and a chat continuation chunk at or above `mmb_min_t` (512) all
#   reach it -- the first decoded token is a run of ONE character (the reporter saw `/`, this box reads
#   `3`), from the first token.  A ~600-token prefill (in either shape) does not.
#
#   This is the third member of a known family: a BF16-only activation mark must not be elided while a
#   consumer that needs the F32 tensor can still run (GREEDY-PURITY.md §69, r171/TODO #115).  The
#   HC16 marking passes are RDNA3_5-only, so gfx1201 never reaches it; gfx1100 has no qwen4exp file
#   that fits.  The fix for r425 is therefore to make HC16's per-device policy actually the switch
#   (the marking passes used a separate hardcoded default) and to ship it OFF on RDNA3_5 until the
#   slot/mark lifetime is fixed.  `GGML_CUDA_MMB_HC16=1` restores the old arm as the A/B control.
#
# WHAT IT CHECKS (one seed-42 greedy chat request per arm; no -lv on any arm)
#   default  the shipped configuration.  MUST be coherent: non-empty text and no run of 8 identical
#            characters.  A pre-fix build (HC16 on by default) fails here.
#   on       `GGML_CUDA_MMB_HC16=1` (the pre-fix arm).  MUST reproduce the corruption: a run of >= 32
#            identical characters.  This is the non-vacuity control -- an arm that cannot be made to
#            fail proves nothing, and it needs no pre-fix binary.
#   short    a raw `/completion` of the first ~1200 bytes of the same prompt with
#            `GGML_CUDA_MMB_HC16=1`.  MUST be coherent: it is below `mmb_min_t`, so the HC16 path is not
#            reached, and it proves the server, model and sampler are fine -- the control arm's defect
#            is the long prefill, not the text or the harness.
#   Every arm's log is also scanned for an abort/assert line.
#
# THE MODEL AND DEVICE
#   The arm is RDNA3_5-only.  The gate refuses (exit 2) when the served device is not gfx1151 or the
#   model is not qwen4exp, rather than pass vacuously.  The prompt is the delivery's canonical
#   `prompts/prose-rdna-boosts.txt` (5246 tokens; ~5252 as the chat user message), chosen because a
#   and a chat continuation chunk >= mmb_min_t (512) also reaches it; a short prompt below that floor
#   does not, which is the `short` arm.  The first corrupted token is the thinking path's first token.
#   A future real HC16 fix must re-cut the control.
#
# Usage: ./gate-mmb-hc16.sh [--model FILE] [--prompt FILE] [--build DIR] [--devices 0] [--port N] [--n N]
#                           [--keep DIR] [--no-fault-check]
# Environment: MODEL, BUILD, DEVICES, PORT, NGEN, KEEPOUT (the options override).
# Exit: 0 PASS, 1 FAIL, 2 usage/setup error (missing model/binary/device/prompt, or not gfx1151).
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf}"
BUILD="${BUILD:-}"
DEVICES="${DEVICES:-0}"
PORT="${PORT:-18116}"
NGEN="${NGEN:-64}"
KEEPOUT="${KEEPOUT:-}"
FAULTS=1
PROMPT="$REPO_DIR/prompts/prose-rdna-boosts.txt"

while [ $# -gt 0 ]; do
    case "$1" in
        --model)   MODEL="$2"; shift 2 ;;
        --prompt)  PROMPT="$2"; shift 2 ;;
        --build)   BUILD="$2"; shift 2 ;;
        --devices) DEVICES="$2"; shift 2 ;;
        --port)    PORT="$2"; shift 2 ;;
        --n)       NGEN="$2"; shift 2 ;;
        --keep)    KEEPOUT="$2"; shift 2 ;;
        --no-fault-check) FAULTS=0; shift ;;
        -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ -z "$BUILD" ]; then
    for d in "$REPO_DIR/../llama.cpp" "$HOME/llama.cpp"; do
        [ -x "$d/build-rocm/bin/llama-server" ] && { BUILD="$d"; break; }
    done
fi
SERVER="$BUILD/build-rocm/bin/llama-server"
CLI="$BUILD/build-rocm/bin/llama-cli"
[ -x "$SERVER" ] || { echo "no llama-server at '$SERVER' (--build DIR)" >&2; exit 2; }
[ -x "$CLI" ]    || { echo "no llama-cli at '$CLI' (--build DIR)" >&2; exit 2; }
[ -f "$MODEL" ]  || { echo "no model at '$MODEL' (--model FILE)" >&2; exit 2; }
[ -f "$PROMPT" ] || { echo "no prompt at '$PROMPT'" >&2; exit 2; }
command -v python3 >/dev/null || { echo "python3 required" >&2; exit 2; }

# The arm is RDNA3_5-only: on gfx1201 the HC16 marking passes never run, so the control cannot fire.
arch="$(HIP_VISIBLE_DEVICES="$DEVICES" "$CLI" --list-devices 2>/dev/null | grep -o 'gfx[0-9]*' | head -1)"
if [ "$arch" != "gfx1151" ]; then
    echo "REFUSED: served device is '${arch:-unknown}', not gfx1151.  The HC16 marking passes are RDNA3_5-only," >&2
    echo "         so this gate would pass vacuously on another arch." >&2
    exit 2
fi
if ! LC_ALL=C grep -q "qwen4exp" "$MODEL" 2>/dev/null; then
    echo "REFUSED: '$MODEL' is not a qwen4exp (hyper-connection) GGUF; the gate would be vacuous." >&2
    exit 2
fi

if [ -z "$KEEPOUT" ]; then
    KEEPOUT="$HOME/.cache/rdna-boosts/gates/mmb-hc16-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$KEEPOUT"

# the gate owns both arms; a caller's GGML_CUDA_MMB_HC16 must not leak into the default/raw arms
unset GGML_CUDA_MMB_HC16

echo "==> MMB HC16 continuation gate"
echo "    server=$SERVER"
echo "    model=$MODEL"
echo "    prompt=$PROMPT  sha256=$(sha256sum "$PROMPT" | awk '{print $1}')"
echo "    arch=$arch devices=$DEVICES port=$PORT n=$NGEN"
echo "    logs: $KEEPOUT"

spid=""
cleanup() {
    if [ -n "$spid" ] && kill -0 "$spid" 2>/dev/null; then
        kill "$spid" 2>/dev/null
        for _ in $(seq 1 60); do kill -0 "$spid" 2>/dev/null || break; sleep 1; done
        kill -9 "$spid" 2>/dev/null
    fi
}
trap cleanup EXIT

start_server() { # tag, hc16 (0|1)
    local tag=$1 hc16=$2
    cleanup
    spid=""
    if [ "$hc16" = 1 ]; then export GGML_CUDA_MMB_HC16=1; else unset GGML_CUDA_MMB_HC16; fi
    env HIP_VISIBLE_DEVICES="$DEVICES" ROCBLAS_USE_HIPBLASLT=0 LLAMA_FUSED_HC_MIX=0 \
        "$SERVER" \
        --alias Qwen4-35B-A3B-Q8_0 --model "$MODEL" \
        --fit off --top-k 20 --port "$PORT" --threads 15 --parallel 1 \
        --top-p 0.95 --min-p 0.001 --verbosity 3 --host 127.0.0.1 --cpu-strict 1 --predict 98304 \
        --cpu-range 1-15 --threads-http 4 --load-mode mmap --cache-ram 8192 --ctx-size 262144 \
        --flash-attn auto --temperature 1.0 --batch-size 2048 --ubatch-size 2048 --n-gpu-layers all \
        --no-kv-unified --cache-type-k f16 --cache-type-v f16 --ctx-checkpoints 64 --cache-idle-slots \
        --reasoning-preserve --checkpoint-min-step 4096 --reasoning-budget 32768 --lazy-mode mlock \
        --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-mtp-vocab 65535 \
        > "$KEEPOUT/$tag.log" 2>&1 &
    spid=$!
    for _ in $(seq 1 180); do
        kill -0 "$spid" 2>/dev/null || { echo "FAIL: server died for arm '$tag'" >&2; tail -8 "$KEEPOUT/$tag.log" >&2; return 1; }
        curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
        sleep 1
    done
    echo "FAIL: health timeout for arm '$tag'" >&2
    return 1
}

run_arm() { # tag, mode=chat|raw, hc16 (0|1), [prompt]
    local tag=$1 mode=$2 hc16=$3 prompt=${4:-$PROMPT}; shift 3
    start_server "$tag" "$hc16" || return 1
    python3 - "$tag" "$mode" "$prompt" "$PORT" "$NGEN" > "$KEEPOUT/$tag.out" <<'PY'
import json,sys,urllib.request,re
tag,mode,prompt,port,ngen=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
text=open(prompt).read()
base=f'http://127.0.0.1:{port}'
def post(url,obj):
    return json.loads(urllib.request.urlopen(urllib.request.Request(base+url,data=json.dumps(obj).encode(),
        headers={'Content-Type':'application/json'}),timeout=1800).read())
common={"temperature":0,"top_k":20,"top_p":0.95,"min_p":0.001,"seed":42,"cache_prompt":False,"stream":False}
if mode=='chat':
    j=post('/v1/chat/completions',dict(common,messages=[{"role":"user","content":text}],max_tokens=ngen))
    m=j['choices'][0].get('message',{})
    out=(m.get('content') or '')+('\n[REASONING]\n'+(m.get('reasoning_content') or '') if m.get('reasoning_content') else '')
    pt=j.get('usage',{}).get('prompt_tokens')
else:
    t=post('/apply-template',{"messages":[{"role":"user","content":text}]})['prompt']
    j=post('/completion',dict(common,prompt=t,n_predict=ngen))
    out=j.get('content') or ''
    pt=j.get('tokens_evaluated')
runs=[len(m.group(0)) for m in re.finditer(r'(.)\1{7,}',out)]
mr=max(runs, default=1)
import hashlib
print(f"arm={tag} mode={mode} prompt_tokens={pt} chars={len(out)} max_run={mr} sha={hashlib.sha256(out.encode()).hexdigest()[:12]}")
print("text="+repr(out[:240]))
PY
    local rc=$?
    cleanup
    return $rc
}

fails=0
fail() { echo "FAIL: $*" >&2; fails=$((fails+1)); }

head -c 1200 "$PROMPT" > "$KEEPOUT/short.txt"
run_arm default chat 0 || fail "default arm did not run"
run_arm on      chat 1 || fail "hc16=1 arm did not run"
run_arm short   raw  1 "$KEEPOUT/short.txt" || fail "short control arm did not run"

# parse the one-line summaries
get() { sed -n "s/.*$2=\([^ ]*\).*/\1/p" "$KEEPOUT/$1.out" 2>/dev/null; }
d_mr=$(get default max_run); d_ch=$(get default chars)
o_mr=$(get on max_run);      o_ch=$(get on chars)
s_mr=$(get short max_run);   s_ch=$(get short chars)
d_pt=$(get default prompt_tokens); o_pt=$(get on prompt_tokens); s_pt=$(get short prompt_tokens)

echo
echo "arm       prompt_tokens  chars  max_run  verdict"
for a in default on short; do
    case $a in default) mr=$d_mr; ch=$d_ch; pt=$d_pt ;;
                on)      mr=$o_mr; ch=$o_ch; pt=$o_pt ;;
                short)   mr=$s_mr; ch=$s_ch; pt=$s_pt ;; esac
    if [ -z "$mr" ]; then v="NO RESULT"; else
        if [ "$a" = on ]; then [ "$mr" -ge 32 ] && v="corrupt (control)" || v="NOT CORRUPT"; else
            [ "$mr" -lt 8 ] && [ "${ch:-0}" -gt 0 ] && v="coherent" || v="CORRUPT"; fi
    fi
    printf "%-9s %14s %6s %8s  %s\n" "$a" "${pt:-?}" "${ch:-?}" "${mr:-?}" "$v"
done
echo

[ -n "$d_ch" ] && [ "${d_ch:-0}" -gt 0 ] && [ "${d_mr:-999}" -lt 8 ] || fail "default arm is not coherent"
[ -n "$o_ch" ] && [ "${o_mr:-0}" -ge 32 ] || fail "the hc16=1 control did not reproduce the corruption (arm is vacuous)"
[ -n "$s_ch" ] && [ "${s_ch:-0}" -gt 0 ] && [ "${s_mr:-999}" -lt 8 ] || fail "the short control is not coherent"

# any abort in any arm's log is a failure
for a in default on short; do
    if grep -Eq 'GGML_ASSERT|abort|HSA_STATUS_ERROR|Memory access fault|GPU hang' "$KEEPOUT/$a.log" 2>/dev/null; then
        fail "arm '$a' log reports an abort/fault"
    fi
done

if [ "$FAULTS" = 1 ] && [ -x "$REPO_DIR/scripts/check-gpu-faults.sh" ]; then
    "$REPO_DIR/scripts/check-gpu-faults.sh" --since "30 min ago" \
        >"$KEEPOUT/faults.txt" 2>&1 || fail "check-gpu-faults.sh reported a GPU fault (see $KEEPOUT/faults.txt)"
fi

if [ "$fails" -ne 0 ]; then
    echo "RESULT: FAIL ($fails)"
    exit 1
fi
echo "RESULT: PASS -- the shipped default is coherent; GGML_CUDA_MMB_HC16=1 still reproduces the long-prefill corruption"
exit 0
