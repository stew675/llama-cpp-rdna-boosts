#!/bin/bash
# r583-check.sh (2026-12-21; GPU, about 15 min, no quiet machine needed): the kv-stream PR's correctness on r583
# (kvs583 = r583 + the six patches) against plain r583 (stew583): switch off = plain stew on 4 prompts (Qwen3.8,
# Qwen3.6), kv-stream's text = stock with the paged decode kernel on a normal cache (Qwen3.8), and the kernel tests.
NAME=r583-check; source $HOME/ml/runs/eval-kit/lib.sh
P=($K/prompts/ours/*.txt); PR=$K/prompts/ours/reasoning.txt
Q8=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 8192 -ctk q4_0 -ctv q4_0)
B36=(-m $Q36 --jinja --fit off -c 16384 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12)
X38=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 32768 -ctk q4_0 -ctv q4_0)
for b in stew583 kvs583; do
  run p38-$b-none $b client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}"
  run p36-$b-none $b client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}"
done
run x38-dense-583     kvs583 client_text.py $PR 512 $OUT "${RT[@]}" -- "${X38[@]}"
run x38-dense-pdk-583 kvs583 client_text.py $PR 512 $OUT "${RT[@]}" GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1 GGML_CUDA_RDNA4_K_Q4_0=1 -- "${X38[@]}"
run x38-kvs-583       kvs583 client_text.py $PR 512 $OUT "${RT[@]}" -- "${X38[@]}" --kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1600
cd ${BUILDS[kvs583]}
timeout 900 ./test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT -p 'nr=8' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $LOG/tbo-gqa8.txt
timeout 900 ./test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT -p 'hs=256,nh=4,nr=6' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $LOG/tbo-gqa6.txt
timeout 900 ./test-fa-lse > $LOG/test-fa-lse.txt 2>&1; echo "   test-fa-lse rc $?"
grep -h "tests passed" $LOG/tbo-gqa8.txt $LOG/tbo-gqa6.txt | sed 's/^/   tbo /'
echo "== done $(date +%T)"
