#!/bin/bash
# k409.sh: Inkling KLD controls on r409: base vs base, new (switches) vs base.
cd ~/w1100
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
I=/pwd/models/inkling2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf
PX="-m $I -f /pwd/Downloads/wikitext-2-raw/wiki.test.raw -c 2048 --chunks 6 -b 2048 -ub 2048 -ngl 99 -fa on"
run() { local B=$1; shift; docker run --rm $DR "$@" -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-perplexity $IMG $PX $KA; }
R=/pwd/w1100/r409base-bin; N=/pwd/w1100/r409newb-bin
KA="--kl-divergence-base /pwd/w1100/k409.kld"; run $R > k409-base.log 2>&1
KA="--kl-divergence-base /pwd/w1100/k409.kld --kl-divergence"
for arm in "base|$R|" "new|$N|" "new-scalefold0|$N|-e GGML_CUDA_MMVQ_SCALE_FOLD=0" "new-clipkv0|$N|-e GGML_CUDA_L2_CLIP_KV=0" "new-both0|$N|-e GGML_CUDA_MMVQ_SCALE_FOLD=0 -e GGML_CUDA_L2_CLIP_KV=0"; do
  n=${arm%%|*}; r=${arm#*|}; B=${r%%|*}; E=${r#*|}
  run $B $E > k409-$n.log 2>&1; echo "$n: $(grep -aE "Mean    KLD|Maximum KLD|Same top p" k409-$n.log | tr -s " " | tr "\n" " ")"; done
rm -f k409.kld; echo done
