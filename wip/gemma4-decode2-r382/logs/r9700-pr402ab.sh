#!/bin/bash
# pr402ab.sh: stew675/llama-cpp-rdna-boosts PR #402 on the R9700 (gfx1201), 1 GPU, stock r382 builds:
#   S   = stock r382 (tree c1d8dbbb4386)
#   B   = r382 + 0001-0006 with the PR's switches off = r382 + #396
#   P   = r382 + 0001-0006 (tree 4dd37f6f1ae6), defaults
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }; cd ~
echo $(ps -o pgid= $$ | tr -d " ") > ~/w1100/soak235.pid
L=~/w1100/pr402logs; rm -rf $L; mkdir -p $L; IMG=rocm/dev-ubuntu-24.04:10.2.0-full
SB=/pwd/w1100/r382/build102/bin; PB=/pwd/w1100/gd2/build102/bin; CB=/pwd/w1100/gd2bc/build102/bin
OFF4="-e GGML_CUDA_FUSE_NORM_HUB=0 -e GGML_CUDA_QK_DEFER_PLAIN=0 -e GGML_CUDA_QK_PAIR_VNORM=0 -e GGML_CUDA_FUSE_NORM4=0"
G=gemma-4-26B-A4B-it-MXFP4_MOE.gguf; Q=Qwen3.8-27B-MXFP4.gguf
{ echo "host: 2 x AMD Radeon AI PRO R9700 (gfx1201), runs on GPU 0 only; ROCm 10.2 (image $IMG)"
  echo "stock r382: $(git -C ~/w1100/r382 log -1 --format='%h %s' | cut -c1-80), tree $(git -C ~/w1100/r382 rev-parse --short=12 HEAD^{tree})"
  echo "PR: $(git -C ~/w1100/gd2 log -1 --format=%h), tree $(git -C ~/w1100/gd2 rev-parse --short=12 HEAD^{tree})"
  echo "cmake: -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_GRAPHS=ON -DGGML_NATIVE=ON -DGGML_HIP_RCCL=1 -DGGML_CUDA_NCCL=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON"
  echo "arm B (= r382 + #396) is the PR build with: $OFF4"; } > $L/README.txt
echo "### pr402ab $(t)"; cat $L/README.txt
dr() { local e=$1 b=$2 x=$3; shift 3
  docker run --rm --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=48g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd $e -e LD_LIBRARY_PATH=$b:/opt/rocm/lib --entrypoint $b/$x $IMG "$@"; }
arm() { case $1 in S) echo "$SB|";; B) echo "$PB|$OFF4";; P) echo "$PB|";; esac; }
echo "######## 1. gemma llama-bench, 3 arms rotated x 3 rounds $(t)"
for r in 1 2 3; do for a in S B P; do x=$(arm $a); b=${x%%|*}; e=${x#*|}
  echo "# arm $a round $r: HIP_VISIBLE_DEVICES=0 $e $b/llama-bench -m $G -fa 1 -ub 512 -r 3 -p 512 -n 128" >> $L/bench-gemma.log
  dr "$e" $b llama-bench -m /pwd/Downloads/$G -fa 1 -ub 512 -r 3 -p 512 -n 128 >> $L/bench-gemma.log 2>&1
  echo "   gemma $a r$r $(grep -E "pp512|tg128" $L/bench-gemma.log | tail -2 | awk -F'|' '{gsub(/ /,"",$(NF-2)); gsub(/^ +| +$/,"",$(NF-1)); printf "%s %s  ", $(NF-2), $(NF-1)}')"
done; done
echo "######## 2a. gemma depth2 greedy hashes $(t)"
for a in S B P; do x=$(arm $a); b=${x%%|*}; e=${x#*|}; docker rm -f hub >/dev/null 2>&1
  echo "# arm $a: HIP_VISIBLE_DEVICES=0 $e $b/llama-server -m $G -ngl 99 -fa on -c 32768 -np 1; depth2.py n=60, n=650 (greedy, 256 tokens)" >> $L/depth2-gemma.log
  docker run -d --name hub --network host --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=48g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd $e -e LD_LIBRARY_PATH=$b:/opt/rocm/lib --entrypoint $b/llama-server $IMG -m /pwd/Downloads/$G -ngl 99 -fa on -c 32768 -np 1 --port 8094 --host 127.0.0.1 >/dev/null
  for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && break; sleep 2; done
  for n in 60 650; do r=$(python3 ~/w1100/depth2.py 8094 pr402-$a-$n $n); echo "$a $r" >> $L/depth2-gemma.log; echo "   $a $r"; done
  docker stop -t 60 hub >/dev/null 2>&1; f=$(docker logs hub 2>&1 | grep -cE "Memory access fault|ROCm error|GGML_ASSERT"); docker rm -f hub >/dev/null 2>&1; echo "$a faults $f" >> $L/depth2-gemma.log; echo "   $a faults $f"
done
echo "######## 2b. Qwen3.8-27B MXFP4 tg128, 3 arms rotated x 3 rounds $(t)"
for r in 1 2 3; do for a in S B P; do x=$(arm $a); b=${x%%|*}; e=${x#*|}
  echo "# arm $a round $r: HIP_VISIBLE_DEVICES=0 $e $b/llama-bench -m $Q -fa 1 -p 0 -n 128 -r 3" >> $L/bench-qwen38-27b.log
  dr "$e" $b llama-bench -m /pwd/Downloads/$Q -fa 1 -p 0 -n 128 -r 3 >> $L/bench-qwen38-27b.log 2>&1
  echo "   qwen38-27b $a r$r $(grep -E "tg128" $L/bench-qwen38-27b.log | tail -1 | awk -F'|' '{print $(NF-1)}')"
done; done
echo "######## 3. bitchk-gd2, no switches set, graphs off $(t)"
docker rm -f hub >/dev/null 2>&1
echo "# HIP_VISIBLE_DEVICES=0 GGML_CUDA_BITCHK=1 GGML_CUDA_DISABLE_GRAPHS=1 $CB/llama-server (PR + bitchk-gd2.patch) -m $G -ngl 99 -fa on -c 32768 -np 1; depth2.py n=60, n=650" > $L/bitchk-gemma.log
docker run -d --name hub --network host --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=48g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd -e GGML_CUDA_BITCHK=1 -e GGML_CUDA_DISABLE_GRAPHS=1 -e LD_LIBRARY_PATH=$CB:/opt/rocm/lib --entrypoint $CB/llama-server $IMG -m /pwd/Downloads/$G -ngl 99 -fa on -c 32768 -np 1 --port 8094 --host 127.0.0.1 >/dev/null
for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && break; sleep 2; done
for n in 60 650; do r=$(python3 ~/w1100/depth2.py 8094 pr402-bitchk-$n $n); echo "$r" >> $L/bitchk-gemma.log; echo "   $r"; done
docker stop -t 60 hub >/dev/null 2>&1; docker logs hub 2>&1 | grep BITCHK >> $L/bitchk-gemma.log; docker rm -f hub >/dev/null 2>&1
echo "   MISMATCH lines: $(grep -c MISMATCH $L/bitchk-gemma.log)"
for k in hub norm4 vfold; do grep "BITCHK $k compared" $L/bitchk-gemma.log | tail -1 | sed "s/^/   /"; done
: > ~/w1100/soak235.pid
echo "### pr402ab DONE $(t)"
