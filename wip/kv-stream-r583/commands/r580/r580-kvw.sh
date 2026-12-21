#!/bin/bash
# r580-kvw.sh (2026-12-21, needs a quiet machine; supervised: nothing stops on its own): kv-stream against stew's own long-context path, --kv-window, for the
# kv-stream PR. Decode t/s by depth (16K/96K/160K/240K), 2 rounds interleaved, both arms on ONE binary, the PR build (kvspr =
# kn/kvs-pr-r580), plus --kv-window on plain r579 (rstest = r579 + the test-only #589) in round 1 as a check that our
# stack leaves his path alone. --kv-window auto is sized by --fit; -fitt is set per model from the 16K probe (r580-kvprep2) so about 2 GB stays free.
# Qwen3.8: MTP + ngram-mod as in m4-c. Qwen3.6: plain DFlash n7, -ncmoe 22, as in m4-kvs36d.
NAME=r580-kvw; source $HOME/ml/runs/eval-kit/lib.sh
L=$K/prompts/longtext.txt; DEP=$K/results/r580-kvw.jsonl; D=(16384 98304 163840 245760)
Q8=(-m $Q38 --chat-template-file $Q38_TPL --jinja)
MTPS=(--spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 32 --spec-ngram-mod-n-match 24 -ctkd q4_0 -ctvd q4_0)
R38L=("${Q8[@]}" -b 2048 -ub 512 -c 262144 -ctk q4_0 -ctv q4_0)
KVS38=(--fit off --kv-stream --kv-resident-mib 450 --kv-resident-mib-decode 1600)
KVW38=(--fit on -fitt 3584 --kv-window auto)   # probe: 2106 MiB free after load (-fitt 2048 left 489)
KVW36=(--fit on -fitt 5120 --kv-window auto)   # probe: --fit undercounts Qwen3.6 + DFlash by ~2.9 GB (-fitt 3584 left 646)
DF36=(--spec-type draft-dflash -md $Q36_DF -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 7)
R36L=(-m $Q36 --jinja -c 262144 -t 12 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ncmoe 22)
for k in 1 2; do
  run s38-kvs-$k kvspr client_depth.py $DEP $L "${D[@]}" "${RT[@]}" -- "${R38L[@]}" "${KVS38[@]}" "${MTPS[@]}"
  run s38-kvw-$k kvspr client_depth.py $DEP $L "${D[@]}" "${RT[@]}" -- "${R38L[@]}" "${KVW38[@]}" "${MTPS[@]}"
  [ $k = 1 ] && run s38-kvw-stew-$k rstest client_depth.py $DEP $L "${D[@]}" "${RT[@]}" -- "${R38L[@]}" "${KVW38[@]}" "${MTPS[@]}"
  run q36-kvs-$k kvspr client_depth.py $DEP $L "${D[@]}" "${RT[@]}" -- "${R36L[@]}" --fit off --kv-stream --kv-resident-mib 1600 "${DF36[@]}"
  run q36-kvw-$k kvspr client_depth.py $DEP $L "${D[@]}" "${RT[@]}" -- "${R36L[@]}" "${KVW36[@]}" "${DF36[@]}"
  [ $k = 1 ] && run q36-kvw-stew-$k rstest client_depth.py $DEP $L "${D[@]}" "${RT[@]}" -- "${R36L[@]}" "${KVW36[@]}" "${DF36[@]}"
  [ $k = 1 ] && run q36-kvw90k-$k kvspr client_depth.py $DEP $L "${D[@]}" "${RT[@]}" -- "${R36L[@]}" --fit off --kv-window 90112 "${DF36[@]}"   # hand-set: 1682 MiB free in the probe
done
echo "== done $(date +%T)"
