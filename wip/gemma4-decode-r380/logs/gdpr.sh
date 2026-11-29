#!/bin/bash
# gdpr.sh: gemma4 decode PR numbers on the 7900 XTX, stock r380 vs r380 + 0001-0004.
# Part 1: gemma cumulative (each patch's own switch): off -> +0001 -> +0002 -> +0003 -> +0004 (= default), plus stock; 3 rounds, arms alternated.
# Part 2: other models, stock / off / on (pad change reaches every model on non-RDNA4).
# Part 3: depth2 greedy shas, stock / off / on.
D0="docker run --rm --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
P=/pwd/w1100/gdpr/build101/bin; S=/pwd/w1100/st380/build101/bin
S1="-e GGML_CUDA_MWR_SCALE_IDS=0"; S2="-e GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0"; S3="-e GGML_CUDA_GRID_STALL_PAD=1"; S4="-e GGML_CUDA_FUSE_NORM3=0"
arm() { B=$P; case $1 in stock) B=$S; X="";; off) X="$S1 $S2 $S3 $S4";; p1) X="$S2 $S3 $S4";; p2) X="$S3 $S4";; p3) X="$S4";; on) X="";; esac; }
bench() { # model arm args
  arm $2; docker rm -f gdpr >/dev/null 2>&1
  $D0 --name gdpr $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$1 -ngl 99 -fa 1 -r 3 $3 -o md 2>/dev/null \
   | grep -E "\| *(pp|tg)[0-9]" | awk -F"|" -v a="$R ${1%.gguf} $2" '{print a, $(NF-2), $(NF-1)}'; }
G=gemma-4-26B-A4B-it-MXFP4_MOE.gguf
echo "== part 1"
for R in r1 r2 r3; do for a in stock off p1 p2 p3 on; do bench $G $a "-p 512 -n 128 -ub 512"; done; done
echo "== part 2"
for R in r1 r2; do for m in Llama-3.2-1B-Instruct-UD-Q4_K_XL.gguf Qwen3-30B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.8-27B-NVFP4-MTP-HIGH.gguf Qwen3.8-27B-MXFP4.gguf; do for a in stock off on; do bench $m $a "-p 512 -n 128 -ub 512"; done; done; done
echo "== part 3"
for m in $G Qwen3-30B-A3B-Q4_K_M.gguf Qwen3.8-27B-MXFP4.gguf; do for a in stock off on; do arm $a
  docker rm -f gdpr >/dev/null 2>&1
  $D0 -d --name gdpr --network host $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$m -ngl 99 -fa on -c 32768 -np 1 --port 8094 --host 127.0.0.1 >/dev/null
  ok=0; for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && { ok=1; break; }; docker ps -q -f name=^gdpr$ | grep -q . || break; sleep 2; done
  [ $ok = 1 ] || { echo "$m $a server FAILED"; docker logs gdpr 2>&1 | tail -3; docker rm -f gdpr >/dev/null; continue; }
  for n in 60 650; do echo "${m%.gguf} $a $(python3 ~/w1100/depth2.py 8094 gd-$a-$n $n)"; done
  docker logs gdpr 2>&1 | grep -ciE "memory access fault|illegal|GPU fault" | sed "s/^/${m%.gguf} $a faults /"
  docker rm -f gdpr >/dev/null
done; done
echo done $(TZ=America/Los_Angeles date +"%-I:%M %p")
