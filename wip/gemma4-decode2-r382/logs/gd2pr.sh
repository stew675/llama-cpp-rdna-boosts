#!/bin/bash
# gd2pr.sh: gemma4 decode PR 2 (stacked on #396) on the 7900 XTX: stock r382, r382 + #396 (this PR switched off), r382 + #396 + this PR.
# Part 1: gemma tg128 / pp512, 3 rounds, rotated order: stock, p396 (the three switches off), on; then cumulative per patch.
# Part 2: other models, stock / p396 / on.
# Part 3: depth2 greedy shas, stock / p396 / on (+ gemma with a q8_0 KV cache).
D0="docker run --rm --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
P=/pwd/w1100/gd382/build101/bin; S=/pwd/w1100/st382/build101/bin
OFF1="-e GGML_CUDA_FUSE_NORM_HUB=0"; OFF2="-e GGML_CUDA_QK_DEFER_PLAIN=0 -e GGML_CUDA_QK_PAIR_VNORM=0"; OFF3="-e GGML_CUDA_FUSE_NORM4=0"
arm() { B=$P; case $1 in stock) B=$S; X="";; p396) X="$OFF1 $OFF2 $OFF3";; hub) X="$OFF2 $OFF3";; vpath) X="$OFF3";; on) X="";; esac; }
bench() { # model arm args
  arm $2; docker rm -f gd2pr >/dev/null 2>&1
  $D0 --name gd2pr $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$1 -ngl 99 -fa 1 -r 3 $3 -o md 2>/dev/null \
   | grep -E "\| *(pp|tg)[0-9]" | awk -F"|" -v a="$R ${1%.gguf} $2" '{print a, $(NF-2), $(NF-1)}'; }
G=gemma-4-26B-A4B-it-MXFP4_MOE.gguf
echo "== part 1a: rotated"
O1="stock p396 on"; O2="p396 on stock"; O3="on stock p396"
for R in r1 r2 r3; do eval O=\$O${R#r}; for a in $O; do bench $G $a "-p 512 -n 128 -ub 512"; done; done
echo "== part 1b: cumulative per patch"
for R in r1 r2 r3; do for a in p396 hub vpath on; do bench $G $a "-p 0 -n 128"; done; done
echo "== part 2"
for R in r1 r2; do for m in Llama-3.2-1B-Instruct-UD-Q4_K_XL.gguf Qwen3-30B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.8-27B-MXFP4.gguf; do for a in stock p396 on; do bench $m $a "-p 512 -n 128 -ub 512"; done; done; done
echo "== part 3"
for mk in "$G:" "$G:-ctk q8_0 -ctv q8_0" "Qwen3-30B-A3B-Q4_K_M.gguf:" "Qwen3.8-27B-MXFP4.gguf:" "Llama-3.2-1B-Instruct-UD-Q4_K_XL.gguf:"; do m=${mk%%:*}; K=${mk#*:}; for a in stock p396 on; do arm $a
  docker rm -f gd2pr >/dev/null 2>&1
  $D0 -d --name gd2pr --network host $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$m -ngl 99 -fa on -c 32768 -np 1 $K --port 8094 --host 127.0.0.1 >/dev/null
  ok=0; for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && { ok=1; break; }; docker ps -q -f name=^gd2pr$ | grep -q . || break; sleep 2; done
  [ $ok = 1 ] || { echo "$m $a server FAILED"; docker logs gd2pr 2>&1 | tail -3; docker rm -f gd2pr >/dev/null; continue; }
  for n in 60 650; do echo "${m%.gguf}${K:+ q8kv} $a $(python3 ~/w1100/depth2.py 8094 gd2-$a-$n $n)"; done
  docker logs gd2pr 2>&1 | grep -ciE "memory access fault|illegal|GPU fault" | sed "s/^/${m%.gguf} $a faults /"
  docker rm -f gd2pr >/dev/null
done; done
echo done $(TZ=America/Los_Angeles date +"%-I:%M %p")
