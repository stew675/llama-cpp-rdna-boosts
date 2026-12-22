#!/bin/bash
# r579-stewmod.sh (2026-12-21): does stew's own r579 (rstest build, none of #576/#590 in the server) move the greedy text
# with n-gram drafting, as the PR arms do? Qwen3.8, same arms as r579-a's t38 rows.
NAME=r579-stewmod; source $HOME/ml/runs/eval-kit/lib.sh
P=($K/prompts/ours/*.txt)
Q8=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 8192 -ctk q4_0 -ctv q4_0)
run t38-stew-none2 rstest client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}"
run t38-stew-nmod  rstest client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" --spec-type ngram-mod
run t38-pr-nmod-off prs   client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" --spec-type ngram-mod
echo "== done $(date +%T)"
