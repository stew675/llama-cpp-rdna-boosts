#!/bin/bash
# eval-kit/lib.sh: sourced by every protocol script. The caller sets NAME (results go to results/NAME.jsonl, server
# logs to logs/NAME/). Holds the card under the gpu-night lock, starts one llama-server at a time, keeps >= 1536 MiB
# VRAM for the desktop, and stops its own server on exit.
set -uo pipefail
K=$HOME/ml/runs/eval-kit
source $K/models.env
OUT=$K/results/$NAME.jsonl; LOG=$K/logs/$NAME; mkdir -p $LOG $K/results
PORT=${PORT:-8099}
# the router's own environment (llama-server.service.d/kn-port.conf)
export LLAMA_SERVER_SPEC_CKPT_DEVICE=0 GGML_CUDA_FA_STAGE_MAX_MB=1 GGML_CUDA_MMB_CACHE=0 LLAMA_RS_REPLAY=1 \
       GGML_MOE_HOST_OFFLOAD=0 MOE_HOST_TIER=tensor MOE_EXPERT_CACHE_MIB=0
# runtime switches every arm gets (stew's two HSA switches, two HW queues, no ngram-mod band clamp)
RT=(GPU_MAX_HW_QUEUES=2 HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0 LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0)
VRAM_FLOOR=1536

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
echo "# $NAME $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)" >> $K/results/$NAME.log

# start ARM BUILD ENV... -- ARGS... : server from builds/BUILD with only the given args; health wait 600 s
start() {
  local name=$1 bin=${BUILDS[$2]}; shift 2; local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" $bin/llama-server --host 127.0.0.1 --port $PORT --no-webui -np 1 -ngl 99 -fa on "$@" > $LOG/$name.log 2>&1 &
  SRV=$!
  for i in $(seq 1 300); do
    kill -0 $SRV 2>/dev/null || break
    curl -sf -m 2 http://127.0.0.1:$PORT/health >/dev/null && return 0
    sleep 2
  done
  echo "   $name did not start (see $LOG/$name.log)"; stop; return 1
}
# run ARM BUILD CLIENT [CLIENT ARGS...] ENV... -- ARGS... : start, check the VRAM floor, run the client, stop.
# Client args are everything up to the first VAR=value or --; the client gets PORT ARM then those args.
run() {
  local name=$1 build=$2 client=$3; shift 3; local cargs=()
  while [[ "$1" != *=* && "$1" != "--" ]]; do cargs+=("$1"); shift; done
  echo "== $name $(date +%T)"
  start $name $build "$@" || return 1
  local free=$(vram_free_mib); echo "   free after load: $free MiB"
  echo "{\"arm\":\"$name\",\"build\":\"$build\",\"src\":\"$(cat ${BUILDS[$build]}/../../src.ref 2>/dev/null)\",\"vram_free_mib\":$free,\"load\":\"$(cut -d' ' -f1 /proc/loadavg)\"}" >> $OUT
  if [ $free -lt $VRAM_FLOOR ]; then echo "   $name skipped: only $free MiB free"; stop; return 1; fi
  timeout 7200 python3 -I $K/clients/$client $PORT $name "${cargs[@]}"
  stop
}
