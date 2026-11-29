#!/bin/bash
# gdpr3.sh: gemma, tg128 + pp512, rotated order: stock, A = 0001-0003 alone (old pad: GGML_CUDA_GRID_STALL_PAD=1), B = pad alone (fusions off), on = both.
# arms: stock = r380; on = r380 + 0001-0004; nopad = on + GGML_CUDA_GRID_STALL_PAD=1 (old pad); noqk = on + GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0
D0="docker run --rm --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
P=/pwd/w1100/gdpr/build101/bin; S=/pwd/w1100/st380/build101/bin
arm() { B=$P; case $1 in stock) B=$S; X="";; on) X="";; A) X="-e GGML_CUDA_GRID_STALL_PAD=1";; B) X="-e GGML_CUDA_MWR_SCALE_IDS=0 -e GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0 -e GGML_CUDA_FUSE_NORM3=0";; esac; }
O1="stock A B on"; O2="A B on stock"; O3="B on stock A"
for m in gemma-4-26B-A4B-it-MXFP4_MOE.gguf; do
 for R in 1 2 3; do eval O=\$O$R; for a in $O; do arm $a; docker rm -f gdpr >/dev/null 2>&1
  $D0 --name gdpr $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$m -ngl 99 -fa 1 -r 3 -p 512 -n 128 -ub 512 -o md 2>/dev/null \
   | grep -E "\| *(pp|tg)[0-9]" | awk -F"|" -v a="r$R ${m%.gguf} $a" '{print a, $(NF-2), $(NF-1)}'
 done; done; done
echo done $(TZ=America/Los_Angeles date +"%-I:%M %p")
