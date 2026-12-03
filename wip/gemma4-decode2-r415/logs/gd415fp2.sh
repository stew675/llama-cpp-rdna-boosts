#!/bin/bash
# gd415fp2.sh: PR #402 on r415 + vnorm template fix, part 2 only (other models), 3 rounds with the arm order rotated as in part 1a.
# Part 2: other models, stock / off / on.
D0="docker run --rm --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
P=/pwd/w1100/g415f/build101/bin; S=/pwd/w1100/st415/build101/bin
OFF1="-e GGML_CUDA_FUSE_NORM_HUB=0"; OFF2="-e GGML_CUDA_QK_DEFER_PLAIN=0 -e GGML_CUDA_QK_PAIR_VNORM=0"; OFF3="-e GGML_CUDA_FUSE_NORM4=0"
arm() { B=$P; case $1 in stock) B=$S; X="";; off) X="$OFF1 $OFF2 $OFF3";; hub) X="$OFF2 $OFF3";; vpath) X="$OFF3";; on) X="";; esac; }
bench() { # model arm args
  arm $2; docker rm -f gd415 >/dev/null 2>&1
  $D0 --name gd415 $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$1 -ngl 99 -fa 1 -r 3 $3 -o md 2>/dev/null \
   | grep -E "\| *(pp|tg)[0-9]" | awk -F"|" -v a="$R ${1%.gguf} $2" '{print a, $(NF-2), $(NF-1)}'; }
G=gemma-4-26B-A4B-it-MXFP4_MOE.gguf
O1="stock off on"; O2="off on stock"; O3="on stock off"
echo "== part 2 rotated"
for R in r1 r2 r3; do eval O=\$O${R#r}; for m in Llama-3.2-1B-Instruct-UD-Q4_K_XL.gguf Qwen3-30B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.8-27B-MXFP4.gguf; do for a in $O; do bench $m $a "-p 512 -n 128 -ub 512"; done; done; done
echo done $(TZ=America/Los_Angeles date +"%-I:%M %p")
