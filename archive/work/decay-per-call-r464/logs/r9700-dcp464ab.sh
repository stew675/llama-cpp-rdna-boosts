#!/bin/bash
# dcp464ab.sh: Stew's asks on PR #443 (per-call LFRU decay clock), on stock r464 (r464) vs r464 + patch (dcp464),
# 2 x R9700 -sm tensor, Flash-Next GSQ IQ3_S, one run per arm.
#  A  the delivery's pool config (as the r443 PR), heat map pinned: MOE_EXPERT_HEATMAP=load + the same seed file per
#     arm.  MTP-3: greedy, pdecs, midpf, the four MTP axes at -n 3000 (text + acceptance); no MTP: greedy, pdecs, midpf.
#  B  a NOT-covering arena (MOE_EXPERT_CACHE_MIB=$CMIB per device), same config otherwise: T = 1 (no MTP) and
#     T = 4 (MTP-3), stock vs patch: decode t/s + the exit expert-access report (hits, fills, evictions).
#  C  scripts/gate-host-pool.sh (r464 release copy) on the patched build, not-covering arena, GGML_MOE_DEVREMAP=1 and 0.
#  D  scripts/check-gpu-faults.sh over the whole window (host kernel journal + every arm log).
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }; cd ~/w1100
docker ps -q -f name=^llama.cpp\$ | grep -q . && { echo "prod running, abort"; exit 1; }
T0="$(date -d "-1 second" "+%Y-%m-%d %H:%M:%S")"
echo "### dcp464ab $(t)"
for T in r464 dcp464; do echo "   $T $(git -C ~/w1100/$T log -1 --format=%h) tree $(git -C ~/w1100/$T rev-parse --short=12 HEAD^{tree}) lib md5 $(md5sum ~/w1100/$T/build102/bin/libggml-hip.so | cut -c1-8)"; done
export IMG=rocm/dev-ubuntu-24.04:10.2.0-full ROCMLIB=/opt/rocm/lib
export MODEL=/pwd/Downloads/flashnext-gsq/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
HMF=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.moe-heatmap; SEED=~/hm/dcp464-seed.moe-heatmap
CMIB=${CMIB:-12288}
MTP3="--spec-type draft-mtp -md /pwd/Downloads/flashnext-q2/mtp-head-expQ4K.gguf -ngld 99 --spec-draft-n-max 3 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0"
POOL="-e MOE_HOST_POOL_RAM_PCT=0 -e LLAMA_KV_REGION_POOL=0 -e GGML_CUDA_SLAB_HEADROOM_MIB=1536 -e GGML_CUDA_ALLREDUCE=ce -e MOE_EXPERT_HEATMAP=load"
up() { local L=$1 E=$2; rm -rf ~/hm/$L; mkdir -p ~/hm/$L; cp $SEED ~/hm/$L/$HMF
  sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
  cd ~; ./dgx.sh $L "-sm tensor --n-cpu-moe 47 -lme 47 -ub 6144 -b 6144 --load-mode dio --lazy-mode auto --cache-ram 1024" \
    "--ulimit core=0 --memory=56g $POOL $E -e MOE_EXPERT_HEATMAP_DIR=/pwd/hm/$L" hold > /tmp/$L.out 2>&1 &
  ok=0; for k in $(seq 1 1200); do [ "$(curl -s -o /dev/null -w %{http_code} --max-time 3 http://127.0.0.1:8099/health)" = 200 ] && { ok=1; break; }; [ $k -gt 30 ] && ! docker ps -q -f name=^dg$ | grep -q . && break; sleep 0.5; done
  [ $ok = 1 ] && { python3 ~/Downloads/llama-warmup.py 8099 >/dev/null 2>&1; sleep 2; }; cd ~/w1100; [ $ok = 1 ]; }
down() { docker stop -t 120 dg >/dev/null 2>&1; wait; docker rm -f dg >/dev/null 2>&1; cd ~/w1100
  grep -E "MoE arena" ~/dg-$1.log | tail -3 | sed -E "s/^.*MoE arena/   MoE arena/" | cut -c1-170
  grep -E "expert access:" ~/dg-$1.log | tail -1 | sed -E "s/^.*expert access/   expert access/" | cut -c1-220
  cmp -s $SEED ~/hm/$1/$HMF && echo "   heat map unchanged (load)" || echo "   HEAT MAP CHANGED"
  echo "   faults $(grep -cE "Memory access fault|ROCm error|GGML_ASSERT|GGML_ABORT|out of memory" ~/dg-$1.log)"; }
arm() { local N=$1 T=$2 E=$3 M=$4 AX=$5; export BIN=/pwd/w1100/$T/build102/bin; export MTP="$M"
  L=dcp464-$N; echo "=== $N ($T ${E:-default}${M:+ MTP-3}) $(t)"
  if up $L "$E"; then
    python3 ~/mtpshort.py 8099 2>&1 | head -1 | sed "s/^/   /"
    python3 ~/w1100/pdecs.py 8099 190 512 fresh | sed "s/^/   /"
    python3 ~/midpf.py 8099 2>&1 | tail -1 | sed "s/^ */   /" | cut -c1-130
    [ -n "$AX" ] && python3 ~/w1100/ax4.py 8099 3000 2>&1 | sed "s/^/   /"
  else echo "   FAILED"; grep -iE "error|abort" ~/dg-$L.log | tail -2 | cut -c1-160; fi; down $L; }
echo "== A: pool config, heat map pinned (load), one run per arm"
arm S3 r464   "" "$MTP3" ax
arm P3 dcp464 "" "$MTP3" ax
arm S0 r464   "" ""
arm P0 dcp464 "" ""
echo "== B: not-covering arena MOE_EXPERT_CACHE_MIB=$CMIB"
arm SC0 r464   "-e MOE_EXPERT_CACHE_MIB=$CMIB" ""
arm PC0 dcp464 "-e MOE_EXPERT_CACHE_MIB=$CMIB" ""
arm SC3 r464   "-e MOE_EXPERT_CACHE_MIB=$CMIB" "$MTP3"
arm PC3 dcp464 "-e MOE_EXPERT_CACHE_MIB=$CMIB" "$MTP3"
echo "== E: routing traces for scripts/moe-trace-replay.py calibration (not-covering arena, MTP-3; timing not used)"
trarm() { local N=$1 T=$2; export BIN=/pwd/w1100/$T/build102/bin; export MTP="$MTP3"; L=dcp464-$N; rm -f ~/w1100/$L.trace
  echo "=== $N ($T trace) $(t)"
  if up $L "-e MOE_EXPERT_CACHE_MIB=$CMIB -e MOE_EXPERT_TRACE=/pwd/w1100/$L.trace"; then
    python3 ~/w1100/pdecs.py 8099 190 512 fresh | sed "s/^/   /"
  else echo "   FAILED"; fi; down $L
  grep -E "MoE expert cache: h=" ~/dg-$L.log | tail -1 | sed -E "s/^.*MoE expert cache/   MoE expert cache/" | cut -c1-200
  echo "   trace $(wc -l < ~/w1100/$L.trace 2>/dev/null) lines"; }
trarm SCT r464
trarm PCT dcp464
echo "== C: gate-host-pool.sh (r464 copy) on dcp464, MOE_EXPERT_CACHE_MIB=${GMIB:-8192}"
for DR in 1 0; do
  K=gdcp464-dr$DR; rm -rf ~/w1100/$K; mkdir -p ~/w1100/$K; echo "--- GGML_MOE_DEVREMAP=$DR $(t)"
  docker run --rm --name gatehp --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --memory=56g \
    -v $HOME:/pwd -w /pwd/w1100/rel464 -e HOME=/pwd -e LD_LIBRARY_PATH=/pwd/w1100/dcp464/build102/bin:/opt/rocm/lib \
    -e LLAMA_CLI=/pwd/w1100/dcp464/build102/bin/llama-cli -e MODEL=$MODEL -e CORPUS=/pwd/Downloads/wikitext-2-raw/wiki.test.raw \
    -e GPU=0 -e GPU2=0,1 -e KEEPOUT=/pwd/w1100/$K -e MOE_EXPERT_CACHE_MIB=${GMIB:-8192} -e GGML_MOE_DEVREMAP=$DR \
    --entrypoint bash $IMG scripts/gate-host-pool.sh --keep > ~/w1100/$K.log 2>&1
  echo "   rc=$? $(grep -E "checks passed|GATE FAILED|^FAIL" ~/w1100/$K.log | head -6 | tr "\n" " " | cut -c1-300)"
done
echo "== D: check-gpu-faults.sh since $T0"
LA=(); for f in ~/dg-dcp464-*.log ~/w1100/gdcp464-dr*/*/err.txt; do [ -f "$f" ] && LA+=(--log "$f"); done
~/w1100/rel464/scripts/check-gpu-faults.sh --since "$T0" "${LA[@]}" 2>&1 | tail -4 | sed "s/^/   /"; echo "   rc=${PIPESTATUS[0]}"
echo "### dcp464ab DONE $(t)"
