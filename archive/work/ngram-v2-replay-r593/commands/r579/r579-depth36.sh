#!/bin/bash
# r579-depth36.sh (2026-12-21; supervised: the watchdog only alerts, David decides any stop): the Qwen3.6 depth test on the r579 PR builds (rstest and prs), default and all, with the watchdog of m1-depth36-r578.sh.
# the fully plain environment let the MoE expert cache fill the card to ~130 MiB free and sat in Phase A for 7 min; it
# was stopped. Here the router's MoE settings stay (expert cache off, MOE_EXPERT_CACHE_MIB=0); the replay and VRAM
# switches are unset as stew runs the test. A watchdog stops a run below 1536 MiB free or after 10 min without output.
NAME=r579-depth36; source $HOME/ml/runs/eval-kit/lib.sh
for B in rstest prs; do
T=${BUILDS[$B]}/test-recurrent-state-depth
for c in "default X=1" "all LLAMA_TEST_RS_EXACT_BAND=all" ; do
  set -- $c; f=$LOG/q36-depth-$B-$1.log; echo "== q36-depth-$1 $(date +%T)"
  t0=$(date +%s)
  env -u LLAMA_SERVER_SPEC_CKPT_DEVICE -u GGML_CUDA_FA_STAGE_MAX_MB -u GGML_CUDA_MMB_CACHE -u LLAMA_RS_REPLAY "$2" \
    $T -m $Q36 -ngl 99 -ncmoe 22 -c 512 > $f 2>&1 & pid=$!
  last=0; quiet=0; minfree=99999; why=
  while kill -0 $pid 2>/dev/null; do
    sleep 5; fr=$(vram_free_mib); [ $fr -lt $minfree ] && minfree=$fr
    if [ $fr -lt $VRAM_FLOOR ] && [ -z "$why" ]; then why="vram $fr MiB"; echo "ALERT $B $1: only $fr MiB free (not stopped; ask David)"; fi
    s=$(stat -c %s $f); if [ $s = $last ]; then quiet=$((quiet+5)); else quiet=0; last=$s; fi
    if [ $quiet -eq 600 ]; then echo "ALERT $B $1: no output for 10 min (not stopped; ask David)"; fi
    if [ $(( $(date +%s) - t0 )) -ge 5400 ] && [ "$why" != "90 min" ]; then why="90 min"; echo "ALERT $B $1: 90 min (not stopped; ask David)"; fi
  done
  wait $pid; rc=$?
  echo "q36-depth-$B-$1 src $(cat ${BUILDS[$B]}/../../src.ref) rc $rc ${why:+ALERTED: $why }min_free $minfree $(grep "total failures" $f | tail -1) $(( $(date +%s) - t0 ))s" | tee -a $K/results/r579-depth36.log
done
done
echo "== done $(date +%T)"
