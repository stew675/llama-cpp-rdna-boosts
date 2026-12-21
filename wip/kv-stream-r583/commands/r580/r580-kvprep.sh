#!/bin/bash
# r580-kvprep.sh (2026-12-21, no quiet needed; supervised: nothing stops on its own): the R2 evidence that does not need a
# quiet machine, on the r579 kv-stream build (moe = kn/moe-kvs-r579; r580 changes only DFlash image ingest).
#  1. switch-off purity: moe without --kv-stream against the PR tree (prs), Qwen3.8 and Qwen3.6, same arms as r579-a
#  2. exactness dig, Qwen3.8, reasoning prompt 512 tokens with logprobs: dense, kv-stream with the decode-size trade,
#     kv-stream with one fixed resident size, and dense with the paged decode kernel on contiguous K/V
#     (GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1): kernel arithmetic against paging
#  3. the --kv-window probe at 16K (does the window turn on, how much VRAM stays free) for r579-kvw.sh
#  4. quality: agreement at 90K and needles at 98K / 246K, Qwen3.8 and Qwen3.6 with kv-stream
NAME=r580-kvprep; source $HOME/ml/runs/eval-kit/lib.sh
P=($K/prompts/ours/*.txt); PR=$K/prompts/ours/reasoning.txt; L=$K/prompts/longtext.txt
TX=$K/results/r580-kvprep-text.jsonl; DEP=$K/results/r580-kvprep-depth.jsonl
AG=$K/results/r580-kvprep-agree.jsonl; NE=$K/results/r580-kvprep-needle.jsonl
N35=$HOME/ml/runs/r555-2026-12-18/spec-bench/needle35.jsonl; N36=$K/results/m3-needle-q36ref.jsonl
Q8=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 8192 -ctk q4_0 -ctv q4_0)
B36=(-m $Q36 --jinja --fit off -c 16384 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12)
echo "#### 1 purity $(date +%T)"
run p38-moe-none moe client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}"
run p36-moe-none moe client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}"
echo "#### 2 exactness $(date +%T)"
X38=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 32768 -ctk q4_0 -ctv q4_0)
run x38-dense      moe client_text.py $PR 512 $TX "${RT[@]}" -- "${X38[@]}"
run x38-kvs-trade  moe client_text.py $PR 512 $TX "${RT[@]}" -- "${X38[@]}" --kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1600
run x38-kvs-fixed  moe client_text.py $PR 512 $TX "${RT[@]}" -- "${X38[@]}" --kv-stream --kv-resident-mib 1600
run x38-dense-pdk  moe client_text.py $PR 512 $TX "${RT[@]}" GGML_CUDA_PAGED_DECODE_CONTIGUOUS=1 -- "${X38[@]}"
echo "#### 3 kv-window probe $(date +%T)"
MTPS=(--spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 32 --spec-ngram-mod-n-match 24 -ctkd q4_0 -ctvd q4_0)
R38L=(-m $Q38 --chat-template-file $Q38_TPL --jinja -b 2048 -ub 512 -c 262144 -ctk q4_0 -ctv q4_0)
KVW=(--fit on -fitt 2048 --kv-window auto)
DF36=(--spec-type draft-dflash -md $Q36_DF -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 7)
R36L=(-m $Q36 --jinja -c 262144 -t 12 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ncmoe 22)
run w38-probe moe client_depth.py $DEP $L 16384 "${RT[@]}" -- "${R38L[@]}" "${KVW[@]}" "${MTPS[@]}"
grep -ih "window\|resident\|spill\|fit" $LOG/w38-probe.log | grep -v "^.*D " | head -12 | cut -c1-200 | sed 's/^/   /'
run w36-probe moe client_depth.py $DEP $L 16384 "${RT[@]}" -- "${R36L[@]}" "${KVW[@]}" "${DF36[@]}"
grep -ih "window\|resident\|spill\|fit" $LOG/w36-probe.log | head -12 | cut -c1-200 | sed 's/^/   /'
echo "#### 4 quality $(date +%T)"
R38Q=(-m $Q38 --chat-template-file $Q38_TPL --jinja --fit off -b 2048 -ub 512 -c 262144 -ctk q4_0 -ctv q4_0)
KVS38=(--kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1600)
run a38-kvs moe client_agree.py  $AG $L $N35 90112 "${RT[@]}" -- "${R38Q[@]}" "${KVS38[@]}"
run n38-kvs moe client_needle.py $NE $L 98304 245760 "${RT[@]}" -- "${R38Q[@]}" "${KVS38[@]}"
R36Q=(-m $Q36 --jinja --fit off -c 262144 -t 12 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ncmoe 22)
run a36-kvs moe client_agree.py  $AG $L $N36 90112 "${RT[@]}" -- "${R36Q[@]}" --kv-stream --kv-resident-mib 1600
run n36-kvs moe client_needle.py $NE $L 98304 245760 "${RT[@]}" -- "${R36Q[@]}" --kv-stream --kv-resident-mib 1600
echo "== done $(date +%T)"
