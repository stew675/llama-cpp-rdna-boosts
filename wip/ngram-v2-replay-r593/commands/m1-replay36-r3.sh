#!/bin/bash
# m1-replay36-r3.sh (2026-12-20): 3-round repeat of the Qwen3.6 ngram-v2 off/rep pair from m1-replay36 (one round there),
# alternating arms so drift hits both alike. Confirms replay's gain before it goes into the #576 README.
NAME=m1-replay36-r3; source $HOME/ml/runs/eval-kit/lib.sh
E=($K/prompts/edits/*.txt); TD=$LOG/texts
B36=(-m $Q36 --jinja -c 16384 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12)
REP=LLAMA_NGRAM_V2_REPLAY=1
for r in 1 2 3; do
run q36-off-r$r prs client_save.py $OUT $TD "${E[@]}" "${RT[@]}" -- "${B36[@]}" --spec-type ngram-v2
run q36-rep-r$r prs client_save.py $OUT $TD "${E[@]}" "${RT[@]}" $REP -- "${B36[@]}" --spec-type ngram-v2
done
echo "== done $(date +%T)"
