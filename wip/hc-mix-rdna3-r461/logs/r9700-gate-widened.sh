#!/bin/bash
# hcr4ud.sh: rdna3 ask (2026-12-08): 0036 hc mixer pipelining with the gate widened to RDNA4 (scratch ~/w1100/hcr4 =
# cand-r459a + gate RDNA3_0||RDNA4 + one-time HCR4TRACE sub-gate prints). On = default, off = GGML_CUDA_HC_MIX_RDNA3=0.
# Exactness on the on arm; speed: ax4 four-axis decode, one run per arm. Prod stopped by the user's OK (stays down).
echo $(ps -o pgid= $$ | tr -d " ") > ~/w1100/cmpmc.pid
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }; cd ~
export IMG=rocm/dev-ubuntu-24.04:10.2.0-full ROCMLIB=/opt/rocm/lib BIN=/pwd/w1100/hcr4/build102/bin
PE=$(sed -n "/^  llama-cpp:/,/^  [a-z]/p" ~/Downloads/docker-compose.yaml.r459a | sed -n "/environment:/,/^    [a-z]/p" | grep -E "^ +- [A-Z0-9_]+=" | sed -E "s/^ +- //; s/ +#.*//; s/ +$//" | grep -vE "^(MODEL_PATH|CONTEXT_LENGTH|PORT)=" | sed "s/^/-e /" | tr "\n" " ")
up() { local L=$1; rm -rf ~/hm/$L; mkdir -p ~/hm/$L; [ -n "$HMF" ] && cp ~/hm/fab-seed.moe-heatmap ~/hm/$L/$HMF
  Q=hold ~/dgx.sh $L "$X" "--ulimit core=0 --memory=56g $PE $2 -e MOE_EXPERT_HEATMAP_DIR=/pwd/hm/$L" hold > /tmp/$L.out 2>&1 &
  ok=0; for k in $(seq 1 900); do [ "$(curl -s -o /dev/null -w %{http_code} --max-time 3 http://127.0.0.1:8099/health)" = 200 ] && { ok=1; break; }; [ $k -gt 30 ] && ! docker ps -q -f name=^dg$ | grep -q . && break; sleep 1; done
  [ $ok = 1 ] && { python3 ~/Downloads/llama-warmup.py 8099 >/dev/null 2>&1; sleep 2; }; [ $ok = 1 ]; }
down() { docker stop -t 120 dg >/dev/null 2>&1; wait; docker rm -f dg >/dev/null 2>&1
  grep -h HCR4TRACE ~/dg-$1.log | sort -u | sed "s/^.*HCR4TRACE/   trace/"
  echo "   faults $(grep -cE "Memory access fault|ROCm error|GGML_ASSERT|GGML_ABORT|out of memory" ~/dg-$1.log)"; }
ax() { local L=$1 e=$2; echo "=== $L $(t)"; if up $L "$e"; then AX_EFFORT_OFF=${AX_EFFORT_OFF:-} python3 ~/w1100/ax4.py 8099 3000 2>&1 | sed "s/^/   /"; else echo "   FAILED"; tail -2 ~/dg-$L.log | cut -c1-150; fi; down $L; }
echo "### hcr4ud $(t) $(git -C ~/w1100/hcr4 log -1 --format=%h) + gate widened: Qwen4 UD-Q4_K_XL (hc Q8_0) on/off"
export MODEL=/pwd/models/qwen4-35b/ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
X="-sm tensor -ub 4096 -b 4096 -cram 10240 --n-predict 32768 --lazy-mode mlockr"; HMF=
export MTP="--spec-type draft-mtp -md /pwd/models/qwen4-35b/unsloth-mtp-1207/mtp-Qwen4-35B-A3B-Q4_K.gguf -ngld 99 --spec-draft-n-max 3 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0"
export AX_EFFORT_OFF=1
ax h4ud-on "-e GGML_SCHED_UPFRONT_INPUTS=1"
ax h4ud-off "-e GGML_SCHED_UPFRONT_INPUTS=1 -e GGML_CUDA_HC_MIX_RDNA3=0"
echo "### hcr4ud DONE $(t)"; : > ~/w1100/cmpmc.pid
