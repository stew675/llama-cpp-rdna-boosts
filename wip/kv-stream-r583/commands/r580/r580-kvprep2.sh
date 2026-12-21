#!/bin/bash
# r580-kvprep2.sh (2026-12-21; supervised): (1) the exactness arm again with the paged decode kernel really engaged on
# contiguous q4_0 K/V (GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1 and GGML_CUDA_RDNA4_K_Q4_0=1); (2) --kv-window sizes set by
# hand (--fit off), since --fit's auto window left 267-489 MiB free: a short 16K arm per size, to pick the largest
# window that keeps the 2 GB desktop margin for r580-kvw.sh.
NAME=r580-kvprep2; source $HOME/ml/runs/eval-kit/lib.sh
PR=$K/prompts/ours/reasoning.txt; L=$K/prompts/longtext.txt
TX=$K/results/r580-kvprep-text.jsonl; DEP=$K/results/r580-kvprep-depth.jsonl
X38=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 32768 -ctk q4_0 -ctv q4_0)
run x38-dense-pdk2 kvspr client_text.py $PR 512 $TX "${RT[@]}" GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1 GGML_CUDA_RDNA4_K_Q4_0=1 -- "${X38[@]}"
grep -ci "paged" $LOG/x38-dense-pdk2.log | sed 's/^/   paged lines in log: /'
MTPS=(--spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 32 --spec-ngram-mod-n-match 24 -ctkd q4_0 -ctvd q4_0)
R38L=(-m $Q38 --chat-template-file $Q38_TPL --jinja --fit off -b 2048 -ub 512 -c 262144 -ctk q4_0 -ctv q4_0)
R38A=(-m $Q38 --chat-template-file $Q38_TPL --jinja -b 2048 -ub 512 -c 262144 -ctk q4_0 -ctv q4_0)
run w38-auto3584 kvspr client_depth.py $DEP $L 16384 "${RT[@]}" -- "${R38A[@]}" --fit on -fitt 3584 --kv-window auto "${MTPS[@]}"
for w in 90112 65536; do
  run w38-$w kvspr client_depth.py $DEP $L 16384 "${RT[@]}" -- "${R38L[@]}" --kv-window $w "${MTPS[@]}"
done
DF36=(--spec-type draft-dflash -md $Q36_DF -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 7)
R36L=(-m $Q36 --jinja --fit off -c 262144 -t 12 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ncmoe 22)
R36A=(-m $Q36 --jinja -c 262144 -t 12 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ncmoe 22)
run w36-auto3584 kvspr client_depth.py $DEP $L 16384 "${RT[@]}" -- "${R36A[@]}" --fit on -fitt 3584 --kv-window auto "${DF36[@]}"
for w in 131072 90112; do
  run w36-$w kvspr client_depth.py $DEP $L 16384 "${RT[@]}" -- "${R36L[@]}" --kv-window $w "${DF36[@]}"
done
echo "== done $(date +%T)"
