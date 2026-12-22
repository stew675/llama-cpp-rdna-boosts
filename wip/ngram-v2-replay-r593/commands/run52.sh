#!/bin/bash
# run52 (2026-12-20): #576 text matrix: replay on/off, with and without drafts, before (r573 stack) and after the verify-only keep fix (prs, r578)
set -uo pipefail
W=$HOME/ml/runs/r555-2026-12-18; S=$W/spec-bench; BIN=$HOME/ml/llama.cpp-rdna-boosts-kvstream-dual-build-qwen4/build/bin
M=$HOME/models/gguf/qwen3.8-27b-gsq-rco/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
D=$HOME/models/gguf/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
MMP=$HOME/models/gguf/qwen3.8-27b/mmproj-F16.gguf
Q4=$HOME/models/gguf/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf
TPL=$HOME/models/llama-models/qwen38-stable-b.jinja
PORT=8099; LOG=$S/logs52; mkdir -p $LOG
OUT=$S/results52.jsonl; LAD=$S/ladder26.jsonl; DEP=$S/depth38.jsonl; R555=$W/bin-base
PARTS="${*:-X}"
# the router's own environment (llama-server.service.d/kn-port.conf): VRAM switches plus the MoE host-expert switches
export LLAMA_SERVER_SPEC_CKPT_DEVICE=0 GGML_CUDA_FA_STAGE_MAX_MB=1 GGML_CUDA_MMB_CACHE=0 LLAMA_RS_REPLAY=1 \
       GGML_MOE_HOST_OFFLOAD=0 MOE_HOST_TIER=tensor MOE_EXPERT_CACHE_MIB=0
VRAM_TOTAL=$(cat /sys/class/drm/card*/device/mem_info_vram_total | head -1)
vram_used_mib() { echo $(( $(cat /sys/class/drm/card*/device/mem_info_vram_used | head -1) / 1048576 )); }
vram_free_mib() { echo $(( VRAM_TOTAL / 1048576 - $(vram_used_mib) )); }

used0=$(vram_used_mib)
if [ $used0 -gt 2048 ]; then echo "card already has $used0 MiB in use by others; not starting"; exit 1; fi
took_lock=0
if ! gpu-night status | grep -q '^held'; then gpu-night on && took_lock=1; fi
SRV=
stop() { [ -n "$SRV" ] && { kill $SRV 2>/dev/null; wait $SRV 2>/dev/null; }; SRV=; }
cleanup() { stop; [ $took_lock = 1 ] && gpu-night off; }
trap cleanup EXIT

# start NAME ENV... -- ARGS... : server with the given args only (no defaults), health wait 600 s (Qwen4 maps 57 GB)
start() {
  local name=$1; shift; local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" ${SBIN:-$BIN}/llama-server --host 127.0.0.1 --port $PORT --no-webui -np 1 -ngl 99 -fa on "$@" > $LOG/$name.log 2>&1 &
  SRV=$!
  for i in $(seq 1 300); do
    kill -0 $SRV 2>/dev/null || break
    curl -sf -m 2 http://127.0.0.1:$PORT/health >/dev/null && return 0
    sleep 2
  done
  echo "   $name did not start (see $LOG/$name.log)"; stop; return 1
}
# run NAME CLIENT [CLIENT ARGS...] ENV... -- ARGS... : start, check VRAM (skip below 1536 MiB), run the client, stop
run() {
  local name=$1 client=$2; shift 2; local cargs=()
  while [[ "$1" != *=* && "$1" != "--" ]]; do cargs+=("$1"); shift; done
  echo "== $name $(date +%T)"
  start $name "$@" || return 1
  local free=$(vram_free_mib); echo "   free after load: $free MiB"
  echo "{\"arm\":\"$name\",\"vram_free_mib\":$free,\"desktop_mib\":$used0}" >> $OUT
  if [ $free -lt 1536 ]; then echo "   $name skipped: only $free MiB free"; stop; return 1; fi
  timeout 7200 python3 -I $S/$client $PORT $name "${cargs[@]}"
  stop
}




PB=$HOME/ml/runs/pr-builds-2026-12-19
M=$HOME/models/gguf/qwen3.8-27b-gsq-rco/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
PR=$HOME/store/code/katalystnord/llama-cpp-rdna-boosts/prompts/reasoning.txt; TX=$S/text52.jsonl
B=(-m $M --chat-template-file $HOME/models/llama-models/qwen38-stable-b.jinja --jinja -c 8192 -lv 4); RT=(GPU_MAX_HW_QUEUES=2 HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0)
NM=(--spec-type ngram-v2 --spec-ngram-v2-n-match 256)
for bld in ${BLDS:-prs stack-next}; do
  export SBIN=$PB/$bld/build/bin; t=${bld%%-*}
  run $t-plain        client_text.py $PR 128,256 $TX "${RT[@]}" -- "${B[@]}"
  run $t-nomatch-off  client_text.py $PR 128,256 $TX "${RT[@]}" -- "${B[@]}" "${NM[@]}"
  run $t-nomatch-on   client_text.py $PR 128,256 $TX "${RT[@]}" LLAMA_NGRAM_V2_REPLAY=1 -- "${B[@]}" "${NM[@]}"
  run $t-nv2-off      client_text.py $PR 128,256 $TX "${RT[@]}" -- "${B[@]}" --spec-type ngram-v2
  run $t-nv2-on       client_text.py $PR 128,256 $TX "${RT[@]}" LLAMA_NGRAM_V2_REPLAY=1 -- "${B[@]}" --spec-type ngram-v2
  run $t-nv2-on-n7    client_text.py $PR 128,256 $TX "${RT[@]}" LLAMA_NGRAM_V2_REPLAY=1 -- "${B[@]}" --spec-type ngram-v2 --spec-ngram-v2-n-max 7
  run $t-nmod-off     client_text.py $PR 128,256 $TX "${RT[@]}" -- "${B[@]}" --spec-type ngram-mod
  run $t-nmod-on      client_text.py $PR 128,256 $TX "${RT[@]}" LLAMA_NGRAM_V2_REPLAY=1 -- "${B[@]}" --spec-type ngram-mod
done
echo "== done $(date +%T)"
