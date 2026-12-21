#!/bin/bash
# r580-kvspr-check.sh (2026-12-21; supervised): the clean kv-stream PR build (kvspr = r580 + the 68 kv-stream commits +
# docs) against plain stew with the switch off, and its kernel tests. Plain stew here = rstest (r579 + test-only #589;
# r580 changes only DFlash image ingest, which these text-only arms do not reach).
NAME=r580-kvspr-check; source $HOME/ml/runs/eval-kit/lib.sh
P=($K/prompts/ours/*.txt)
Q8=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 8192 -ctk q4_0 -ctv q4_0)
B36=(-m $Q36 --jinja --fit off -c 16384 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12)
run p38-kvspr-none kvspr client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}"
run p36-kvspr-none kvspr client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}"
cd ${BUILDS[kvspr]}
timeout 900 ./test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT -p 'nr=8' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $LOG/tbo-gqa8.txt
timeout 900 ./test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT -p 'hs=256,nh=4,nr=6' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $LOG/tbo-gqa6.txt
grep -h "tests passed" $LOG/tbo-gqa8.txt $LOG/tbo-gqa6.txt | sed 's/^/   tbo /'
echo "== done $(date +%T)"
