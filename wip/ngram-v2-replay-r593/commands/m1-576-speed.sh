#!/bin/bash
# m1-576-speed.sh: #576 on Qwen3.8 27B (GPU-only): ngram-v2 and ngram-mod, replay off and on, against no drafting.
# Arms interleaved, 3 rounds, a fresh server per arm and round; our four prompts, 512 tokens, greedy.
NAME=m1-576-speed; source $HOME/ml/runs/eval-kit/lib.sh
Q8=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 8192 -ctk q4_0 -ctv q4_0)
P=($K/prompts/ours/*.txt)
for r in 1 2 3; do
  run none-r$r     prs client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}"
  run nv2-off-r$r  prs client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" --spec-type ngram-v2
  run nv2-rep-r$r  prs client.py $OUT "${P[@]}" "${RT[@]}" LLAMA_NGRAM_V2_REPLAY=1 -- "${Q8[@]}" --spec-type ngram-v2
  run nmod-off-r$r prs client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" --spec-type ngram-mod
  run nmod-rep-r$r prs client.py $OUT "${P[@]}" "${RT[@]}" LLAMA_NGRAM_V2_REPLAY=1 -- "${Q8[@]}" --spec-type ngram-mod
done
echo "== done $(date +%T)"
