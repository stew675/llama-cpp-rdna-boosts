#!/bin/bash
# r580-kvw36.sh (2026-12-21): the Qwen3.6 kv-stream arm of r580-kvw.sh again with --kv-resident-mib 1024: at 1600 with
# the DFlash drafter loaded only 1168 MiB stayed free and the floor skipped it. 2 rounds, same depths and results file.
NAME=r580-kvw36; source $HOME/ml/runs/eval-kit/lib.sh
L=$K/prompts/longtext.txt; DEP=$K/results/r580-kvw.jsonl; D=(16384 98304 163840 245760)
DF36=(--spec-type draft-dflash -md $Q36_DF -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 7)
R36L=(-m $Q36 --jinja -c 262144 -t 12 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ncmoe 22)
for k in 1 2; do
  run q36-kvs1024-$k kvspr client_depth.py $DEP $L "${D[@]}" "${RT[@]}" -- "${R36L[@]}" --fit off --kv-stream --kv-resident-mib 1024 "${DF36[@]}"
done
echo "== done $(date +%T)"
