#!/bin/bash
# pr434ab.sh: R9700 (2 x gfx1201, -sm tensor) checks for rdna3's Stew r434 PRs: stock r434 (61acd3b95e) vs PR1 (2b8f1bbb89) vs PR2 (47cc3ce459).
#  A. Qwen4-35B-A3B Q4_K_M llama-cli greedy texts (q4exact.sh: short, ~22K, short + MTP-3, ~22K + MTP-3)
#  B. Qwen4 server (prod env, MTP-3): mtpshort greedy + acceptance, pdecs fresh, depth2 ~2K / ~30K
#  C. Qwen4 llama-bench tg128
#  D. Flash-Next GSQ IQ3_S in Stew's pool config (stock cannot run our --host-experts mmap; prod IQ4_XS does not fit his pool):
#     mtpshort greedy, pdecs fresh, midpf
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }; cd ~/w1100
echo $$ > ~/w1100/cmpmc.pid
docker ps -q -f name=^llama.cpp\$ | grep -q . && { echo "prod running, abort"; exit 1; }
echo "### pr434ab $(t)"
for T in r434 pr1-r434 pr2-r434; do echo "   $T $(git -C ~/w1100/$T log -1 --format=%h) tree $(git -C ~/w1100/$T rev-parse --short=12 HEAD^{tree})"; done
echo "== A. Qwen4 llama-cli greedy $(t)"
for T in r434 pr1-r434 pr2-r434; do echo "-- $T"; ARMS="short long mtp longmtp" ./q4exact.sh /pwd/w1100/$T/build102/bin 2>&1 | tail -4 | sed "s/^/   /"; done
echo "== C. Qwen4 llama-bench tg128 $(t)"
for T in r434 pr1-r434 pr2-r434; do B=/pwd/w1100/$T/build102/bin
  docker run --rm --name q4b --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --memory=56g \
    -e ROCR_VISIBLE_DEVICES=0,1 -e HIP_VISIBLE_DEVICES=0,1 -e LD_LIBRARY_PATH=$B:/opt/rocm/lib -v $HOME:/pwd -w /pwd --entrypoint $B/llama-bench \
    rocm/dev-ubuntu-24.04:10.2.0-full -m /pwd/models/qwen4-35b/Qwen4-35B-A3B-Q4_K_M.gguf -ngl 99 -sm tensor -fa 1 -p 0 -n 128 -r 3 2>&1 \
    | grep -E "tg128" | sed "s/^/   $T /"
done
export IMG=rocm/dev-ubuntu-24.04:10.2.0-full ROCMLIB=/opt/rocm/lib
PE=$(sed -n "/^  llama-cpp:/,/^  [a-z]/p" ~/Downloads/docker-compose.yaml | sed -n "/environment:/,/^    [a-z]/p" | grep -E "^ +- [A-Z0-9_]+=" | sed -E "s/^ +- //; s/ +#.*//; s/ +$//" | grep -vE "^(MODEL_PATH|CONTEXT_LENGTH|ROCR_VISIBLE_DEVICES|HIP_VISIBLE_DEVICES|HSA_OVERRIDE_GFX_VERSION)=" | sed "s/^/-e /" | tr "\n" " ")
up() { local L=$1 X=$2 E=$3; rm -rf ~/hm/$L; mkdir -p ~/hm/$L
  cd ~; ./dgx.sh $L "$X" "--ulimit core=0 --memory=56g $E -e MOE_EXPERT_HEATMAP_DIR=/pwd/hm/$L" hold > /tmp/$L.out 2>&1 &
  ok=0; for k in $(seq 1 1200); do [ "$(curl -s -o /dev/null -w %{http_code} --max-time 3 http://127.0.0.1:8099/health)" = 200 ] && { ok=1; break; }; [ $k -gt 30 ] && ! docker ps -q -f name=^dg$ | grep -q . && break; sleep 0.5; done
  [ $ok = 1 ] && { python3 ~/Downloads/llama-warmup.py 8099 >/dev/null 2>&1; sleep 2; }; [ $ok = 1 ]; }
down() { docker stop -t 120 dg >/dev/null 2>&1; wait; docker rm -f dg >/dev/null 2>&1; cd ~/w1100
  echo "   faults $(grep -cE "Memory access fault|ROCm error|GGML_ASSERT" ~/dg-$1.log)"; }
echo "== B. Qwen4 server (prod env, MTP-3) $(t)"
for T in r434 pr1-r434 pr2-r434; do export BIN=/pwd/w1100/$T/build102/bin
  export MODEL=/pwd/models/qwen4-35b/Qwen4-35B-A3B-Q4_K_M.gguf
  export MTP="--spec-type draft-mtp -md /pwd/models/qwen4-35b/mtp-Qwen4-35B-A3B-Q4_K_M.gguf -ngld 99 --spec-draft-n-max 3 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0"
  L=pr434-q4-$T; echo "-- $T $(t)"
  if up $L "-sm tensor -ub 4096 -b 4096 -cram 10240 --n-predict 32768" "$PE"; then
    python3 ~/mtpshort.py 8099 2>&1 | head -1 | sed "s/^/   /"
    python3 ~/w1100/pdecs.py 8099 190 512 fresh | sed "s/^/   /"
    python3 ~/w1100/depth2.py 8099 pr434-$T-2k 65 2>&1 | tail -1 | sed "s/^/   /"
    python3 ~/w1100/depth2.py 8099 pr434-$T-30k 1000 2>&1 | tail -1 | sed "s/^/   /"
  else echo "   FAILED"; fi; down $L
done
echo "== D. Flash-Next GSQ IQ3_S, Stew pool config, MTP-3 $(t)"
for T in r434 pr1-r434 pr2-r434; do export BIN=/pwd/w1100/$T/build102/bin
  export MODEL=/pwd/Downloads/flashnext-gsq/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  export MTP="--spec-type draft-mtp -md /pwd/Downloads/flashnext-q2/mtp-head-expQ4K.gguf -ngld 99 --spec-draft-n-max 3 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0"
  L=pr434-fn-$T; echo "-- $T $(t)"
  sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null
  if up $L "-sm tensor --n-cpu-moe 47 -lme 47 -ub 6144 -b 6144 --load-mode dio --lazy-mode auto --cache-ram 1024" \
        "-e MOE_HOST_POOL_RAM_PCT=0 -e LLAMA_KV_REGION_POOL=0 -e GGML_CUDA_SLAB_HEADROOM_MIB=1536 -e GGML_CUDA_ALLREDUCE=ce"; then
    python3 ~/mtpshort.py 8099 2>&1 | head -1 | sed "s/^/   /"
    python3 ~/w1100/pdecs.py 8099 190 512 fresh | sed "s/^/   /"
    python3 ~/midpf.py 8099 2>&1 | tail -1 | sed "s/^ */   /" | cut -c1-130
  else echo "   FAILED"; grep -iE "error|abort" ~/dg-$L.log | tail -2 | cut -c1-160; fi; down $L
done
echo "### pr434ab DONE $(t)"; : > ~/w1100/cmpmc.pid
