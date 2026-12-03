#!/bin/bash
# s411.sh: Inkling tg128 alone, four rounds with the arm order rotated; base = r411 + 0001, new = base + 0002 + 0003 (bins from v411.sh).
cd ~/w1100
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
I=/pwd/models/inkling2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
for order in "base new" "new base" "base new" "new base"; do for a in $order; do
  case $a in base) B=/pwd/w1100/r411fp-bin;; new) B=/pwd/w1100/r411new-bin;; esac
  docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench $IMG -m $I -ngl 99 -fa 1 -r 3 -p 0 -n 128 -o md 2>/dev/null | grep -E "\| *tg" | awk -F"|" -v a="$a" "{print a, \$(NF-1)}"; done; done
