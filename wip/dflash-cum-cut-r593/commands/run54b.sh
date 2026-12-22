#!/bin/bash
# run54b (2026-12-20, -ncmoe 22: at 21 the n15 arms left 1401 MiB, NEEDS A QUIET CPU: -ncmoe): #575 re-measure on r578, plain DFlash cut on Qwen3.6-35B-A3B, interleaved arms, 3 rounds, n_max labeled
set -uo pipefail
W=$HOME/ml/runs/r555-2026-12-18; S=$W/spec-bench; BIN=$HOME/ml/llama.cpp-rdna-boosts-kvstream-dual-build-qwen4/build/bin
M=$HOME/models/gguf/qwen3.8-27b-gsq-rco/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
D=$HOME/models/gguf/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf
MMP=$HOME/models/gguf/qwen3.8-27b/mmproj-F16.gguf
Q4=$HOME/models/gguf/qwen4-35b-a3b-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf
TPL=$HOME/models/llama-models/qwen38-stable-b.jinja
PORT=8099; LOG=$S/logs54b; mkdir -p $LOG
OUT=$S/results54.jsonl; LAD=$S/ladder26.jsonl; DEP=$S/depth38.jsonl; R555=$W/bin-base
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




export SBIN=$HOME/ml/runs/pr-builds-2026-12-19/prs/build/bin
Q36=$HOME/models/gguf/qwen3.6-35b-a3b-unsloth/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
D36=$HOME/models/gguf/qwen3.6-35b-a3b-dflash/Qwen3.6-35B-A3B-DFlash-Q4_K_M.gguf
P=($S/prompts/code-python.txt $S/prompts/code-reasoning-mixed.txt $S/prompts/edit-script.txt $S/prompts/reasoning.txt)
B=(-m $Q36 --jinja -c 131072 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12)
DF=(-md $D36 -ngld 99 --spec-type draft-dflash)
RT=(GPU_MAX_HW_QUEUES=2 HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0)
R54=$S/speed54.jsonl
for round in 1 2 3; do
  run none-r$round      client.py $R54 "${P[@]}" "${RT[@]}"                        -- "${B[@]}"
  run n7-off-r$round    client.py $R54 "${P[@]}" "${RT[@]}" LLAMA_DFLASH_P_CUM=0   -- "${B[@]}" "${DF[@]}" --spec-draft-n-max 7
  run n7-def-r$round    client.py $R54 "${P[@]}" "${RT[@]}"                        -- "${B[@]}" "${DF[@]}" --spec-draft-n-max 7
  run n15-off-r$round   client.py $R54 "${P[@]}" "${RT[@]}" LLAMA_DFLASH_P_CUM=0   -- "${B[@]}" "${DF[@]}" --spec-draft-n-max 15
  run n15-def-r$round   client.py $R54 "${P[@]}" "${RT[@]}"                        -- "${B[@]}" "${DF[@]}" --spec-draft-n-max 15
  run n15-p05-r$round   client.py $R54 "${P[@]}" "${RT[@]}" LLAMA_DFLASH_P_CUM=0.5 -- "${B[@]}" "${DF[@]}" --spec-draft-n-max 15
done
echo "== done $(date +%T)"
