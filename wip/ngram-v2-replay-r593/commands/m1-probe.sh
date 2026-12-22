#!/bin/bash
# m1-probe.sh (2026-12-20): does a row's output depend on the other rows of its batch? diag-rstest (r578 plus the test
# fix plus print-only diagnostics), LLAMA_TEST_RS_PROBE=1, no rollback involved. Arms: Qwen3.8 (dense, all GPU);
# Qwen3.6 -ncmoe 22 (as the depth test); Qwen3.6 -ncmoe 22 with one CPU thread (threading); Qwen3.6 -cmoe (all experts
# on the CPU). Plain environment as stew runs the test, expert cache off (MOE_EXPERT_CACHE_MIB=0 from lib.sh).
NAME=m1-probe; source $HOME/ml/runs/eval-kit/lib.sh
T=$HOME/ml/runs/pr-builds-2026-12-19/diag-rstest/build/bin/test-recurrent-state-depth
arm() {  # arm NAME ARGS...
  local name=$1; shift; local f=$LOG/$name.log; echo "== $name $(date +%T)"; local t0=$(date +%s)
  env -u LLAMA_SERVER_SPEC_CKPT_DEVICE -u GGML_CUDA_FA_STAGE_MAX_MB -u GGML_CUDA_MMB_CACHE -u LLAMA_RS_REPLAY \
    LLAMA_TEST_RS_PROBE=1 $T "$@" > $f 2>&1 & local pid=$! last=0 quiet=0 why=
  while kill -0 $pid 2>/dev/null; do
    sleep 5; local fr=$(vram_free_mib)
    if [ $fr -lt $VRAM_FLOOR ]; then why="vram $fr MiB"; kill $pid; break; fi
    local s=$(stat -c %s $f); if [ $s = $last ]; then quiet=$((quiet+5)); else quiet=0; last=$s; fi
    if [ $quiet -ge 600 ]; then why="no output for 10 min"; kill $pid; break; fi
  done
  wait $pid; echo "   rc $? ${why:+STOPPED: $why} $(( $(date +%s) - t0 ))s"; grep '^PROBE' $f | sed "s/^/   $name /" | tee -a $K/results/m1-probe.txt
}
arm q38-gpu      -m $Q38 -ngl 99 -c 512
arm q36-ncmoe22  -m $Q36 -ngl 99 -ncmoe 22 -c 512
arm q36-ncmoe22-t1 -m $Q36 -ngl 99 -ncmoe 22 -c 512 -t 1 -tb 1
arm q36-cmoe     -m $Q36 -ngl 99 -cmoe -c 512
echo "== done $(date +%T)"
