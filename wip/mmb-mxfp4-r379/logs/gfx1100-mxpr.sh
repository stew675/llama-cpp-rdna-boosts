#!/bin/bash
# mxpr.sh: MXFP4 PR numbers on the 7900 XTX. Arms: new = r379 + #379 + MXFP4 (default), old = same build GGML_CUDA_MMB_FP4_PERM=0, stock = r379.
D0="docker run --rm --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
arm() { case $1 in new) B=/pwd/w1100/mxpr/build101/bin; X="";; old) B=/pwd/w1100/mxpr/build101/bin; X="-e GGML_CUDA_MMB_FP4_PERM=0";; stock) B=/pwd/w1100/st379/build101/bin; X="";; esac; }
MODELS="gemma-4-26B-A4B-it-MXFP4_MOE.gguf Qwen3.8-27B-MXFP4.gguf"
for r in 1 2; do for m in $MODELS; do for a in stock old new; do arm $a
  docker rm -f mxpr >/dev/null 2>&1
  $D0 --name mxpr $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$m -ngl 99 -fa 1 -r 3 -p 512,2048 -n 0 -ub 512 -ctk q8_0 -ctv q8_0 -o md 2>/dev/null \
   | grep -E "\| *pp[0-9]" | awk -F"|" -v a="r$r ${m%.gguf} $a" '{print a, $(NF-2), $(NF-1)}'
done; done; done
for m in $MODELS; do for a in stock old new; do arm $a
  docker rm -f mxpr >/dev/null 2>&1
  $D0 -d --name mxpr --network host $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$m -ngl 99 -fa on -c 32768 -np 1 --port 8094 --host 127.0.0.1 >/dev/null
  ok=0; for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && { ok=1; break; }; docker ps -q -f name=^mxpr$ | grep -q . || break; sleep 2; done
  [ $ok = 1 ] || { echo "$m $a server FAILED"; docker logs mxpr 2>&1 | tail -3; docker rm -f mxpr >/dev/null; continue; }
  for n in 60 650; do echo "${m%.gguf} $a $(python3 ~/w1100/depth2.py 8094 mxpr-$a-$n $n)"; done
  docker logs mxpr 2>&1 | grep -ciE "memory access fault|illegal|GPU fault" | sed "s/^/${m%.gguf} $a faults /"
  docker rm -f mxpr >/dev/null
done; done
echo done $(TZ=America/Los_Angeles date +"%-I:%M %p")
