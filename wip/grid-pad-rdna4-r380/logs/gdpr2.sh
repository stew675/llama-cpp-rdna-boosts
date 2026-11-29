#!/bin/bash
# gdpr2.sh: attribution on the non-gemma models, tg128 only, arm order rotated per round.
# arms: stock = r380; on = r380 + 0001-0004; nopad = on + GGML_CUDA_GRID_STALL_PAD=1 (old pad); noqk = on + GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0
D0="docker run --rm --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
P=/pwd/w1100/gdpr/build101/bin; S=/pwd/w1100/st380/build101/bin
arm() { B=$P; case $1 in stock) B=$S; X="";; on) X="";; nopad) X="-e GGML_CUDA_GRID_STALL_PAD=1";; noqk) X="-e GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0";; esac; }
O1="stock on nopad noqk"; O2="on nopad noqk stock"; O3="nopad noqk stock on"
for m in Llama-3.2-1B-Instruct-UD-Q4_K_XL.gguf Qwen3-30B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.8-27B-NVFP4-MTP-HIGH.gguf Qwen3.8-27B-MXFP4.gguf; do
 for R in 1 2 3; do eval O=\$O$R; for a in $O; do arm $a; docker rm -f gdpr >/dev/null 2>&1
  $D0 --name gdpr $X -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$m -ngl 99 -fa 1 -r 3 -p 0 -n 128 -o md 2>/dev/null \
   | grep -E "\| *tg[0-9]" | awk -F"|" -v a="r$R ${m%.gguf} $a" '{print a, $(NF-2), $(NF-1)}'
 done; done; done
echo done $(TZ=America/Los_Angeles date +"%-I:%M %p")
