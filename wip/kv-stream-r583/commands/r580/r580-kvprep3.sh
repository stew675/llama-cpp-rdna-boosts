#!/bin/bash
# r580-kvprep3.sh (2026-12-21; supervised): the Qwen3.6 --kv-window auto arm at -fitt 5120 (16K, free VRAM check for
# r580-kvw.sh), then the clean PR build's switch-off purity and kernel tests (r580-kvspr-check.sh).
NAME=r580-kvprep3; source $HOME/ml/runs/eval-kit/lib.sh
L=$K/prompts/longtext.txt; DEP=$K/results/r580-kvprep-depth.jsonl
DF36=(--spec-type draft-dflash -md $Q36_DF -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 7)
R36A=(-m $Q36 --jinja -c 262144 -t 12 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ncmoe 22)
run w36-auto5120 kvspr client_depth.py $DEP $L 16384 "${RT[@]}" -- "${R36A[@]}" --fit on -fitt 5120 --kv-window auto "${DF36[@]}"
grep -h "WINDOWED KV ENABLED" $LOG/w36-auto5120.log | head -1 | cut -c1-140 | sed 's/^/   /'
$K/r580-kvspr-check.sh
echo "== done $(date +%T)"
