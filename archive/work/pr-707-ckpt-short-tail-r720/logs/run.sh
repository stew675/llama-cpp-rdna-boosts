#!/bin/bash
# W = the directory with the stock and patched trees, each built in build102; models under $HOME/models
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }; cd $W; mkdir -p offer713; O=$W/offer713
docker ps --format '{{.Names}}' | grep -qE '^(dg|ncl|prt|gv|llama.cpp)$' && { echo "### offer713 DONE FAILED busy"; exit 1; }
IMG=rocm/dev-ubuntu-24.04:10.2.0-full; N=/pwd/models/nemochonk; Q=/pwd/models/qwen4-35b
echo "### offer713 start $(t)"; for x in stock patch1 patch2 patch3; do echo "   $x $(git -C $x log -1 --format='%h %T')"; done
ops() { local B=/pwd/w1100/$1/build102/bin; docker run --rm --name prt --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --memory=48g -e LD_LIBRARY_PATH=$B:/opt/rocm/lib -e HIP_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd --entrypoint $B/test-backend-ops $IMG test -b ROCm0 -o $2 > $O/ops-$1-$2.log 2>&1; echo "$1 $2: $(grep -aE 'tests passed' $O/ops-$1-$2.log) $(t)"; }
up() { # LABEL TREE MODEL CTX ARGS ENV
  L=$1; local B=/pwd/w1100/$2/build102/bin M; echo "=== $L | $2 $3 -c $4 $5 $6 | $(t)"
  case $3 in nano) M="-m $N/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf -md $N/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";;
             q4)   M="-m $Q/Qwen4-35B-A3B-Q4_K_M.gguf -md $Q/mtp-Qwen4-35B-A3B-Q4_K_M.gguf";; esac
  docker run -d --name ncl --network host --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --ulimit core=0 --memory=48g \
    $6 -e HIP_VISIBLE_DEVICES=0,1 -e ROCR_VISIBLE_DEVICES=0,1 -e GGML_CUDA_AR_SPIN_TIMEOUT_MS=20000 -e LD_LIBRARY_PATH=$B:/opt/rocm/lib -v $HOME:/pwd -w /pwd --entrypoint $B/llama-server $IMG \
    --host 127.0.0.1 --port 8099 $M -ngl 99 -sm tensor -np 4 -fa on -fit off -c $4 -kvu -ctk q8_0 -ctv q8_0 -ub 2048 -b 4096 -cram 10240 --jinja --reasoning-effort low \
    --spec-type draft-mtp -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 3 $5 > /dev/null
  for k in $(seq 600); do curl -sf localhost:8099/health > /dev/null && return 0; docker ps -q -f name='^ncl$' | grep -q . || break; sleep 1; done; echo "   FAILED to load"; return 1; }
down() { docker stop -t 120 ncl > /dev/null; docker logs ncl > $O/$L.srv.log 2>&1; docker rm -f ncl > /dev/null; echo "   faults $(grep -cE 'Memory access fault|ROCm error|GGML_ASSERT|GGML_ABORT|out of memory|failed to alloc' $O/$L.srv.log)"; }
pd() { python3 -I pdecs.py 8099 $1 $2 fresh | sed "s/^/   pdecs$1 /"; }
sizes() { python3 -I q4sizes.py 8099 /tmp/offer.marks | awk '{print $2,$6,$8}' | awk '{s[$1]+=$3;n[$1]++;p[$1]=$2} END {for (k in s) printf "   words %5d tokens %5d prompt_ms %7.1f\n",k,p[k],s[k]/n[k]}' | sort -k2 -n; }
echo "##### 1 bitmap lists"
ops stock FLASH_ATTN_QSA; ops patch1 FLASH_ATTN_QSA
for x in stock patch1; do up bm-$x $x nano 393216 "" "" && { pd 4300 256; python3 -I cxctx.py 8099 254144 379000 | grep -E "prompt|VRAM|FAILED" | cut -c1-200; }; down; done
echo "##### 2 short tail"
st() { up $1 $2 $3 131072 "$4" "$5" && { sizes; python3 -I ~/mtpshort.py 8099 | head -1 | sed 's/^/   /'; pd 190 512; python3 -I aturn.py 8099 3 | tail -1 | sed 's/^/   aturn /'; }; down; }
for m in q4 nano; do st st-$m-stock stock $m "" ""; st st-$m-new patch2 $m "" ""; done
st st-q4-off patch2 q4 "" "-e LLAMA_CKPT_SHORT_TAIL=0"; st st-q4-ck0 stock q4 "--ctx-checkpoints 0" ""; st st-nano-ck0 stock nano "--ctx-checkpoints 0" ""
echo "##### 3 concat stall + QK rotate"
ops patch3 CONCAT
for m in q4 nano; do n=0; for x in stock patch3 patch3 stock; do n=$((n+1)); up sm-$m-$n-$x $x $m 131072 "" "" && { pd 190 1024; pd 4300 512; }; down; done
up sm-$m-5-qkoff patch3 $m 131072 "" "-e GGML_CUDA_QK_ROTATE_VERIFY=0" && { pd 190 1024; pd 4300 512; }; down; done
echo "### offer713 DONE $(t)"
