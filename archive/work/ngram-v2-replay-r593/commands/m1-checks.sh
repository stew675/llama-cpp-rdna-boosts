#!/bin/bash
# m1-checks.sh (2026-12-20): the GPU half of the five pre-review checks David asked for, on the exact PR code (prs =
# 6fb1993fd = kn/prs2-r578; rstest = r578 plus the test fix only, i.e. r578's own server and library code).
#   A  slot save and restore under ngram-v2, replay on and off (Qwen3.8, two prompts)
#   B  two sequences at once: -np 2 --no-kv-unified, both slots drafting, against -np 1 (Qwen3.8)
#   C  llama-batched-bench -npl 1,4,8: r578 against the PR, replay switch on and off (Qwen3.8)
#   D  #576 on Qwen3.6-35B-A3B: none, ngram-v2, ngram-mod, replay off and on, 3 interleaved rounds (-ncmoe 22)
#   E  test-recurrent-state-depth on Qwen3.6: default, EXACT_BAND=all, depth 63 (plain environment, as stew runs it)
NAME=m1-checks; source $HOME/ml/runs/eval-kit/lib.sh
Q8=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 8192 -ctk q4_0 -ctv q4_0)
P=($K/prompts/ours/*.txt); PR=$K/prompts/ours
REP=LLAMA_NGRAM_V2_REPLAY=1
PLAIN=(-u LLAMA_SERVER_SPEC_CKPT_DEVICE -u GGML_CUDA_FA_STAGE_MAX_MB -u GGML_CUDA_MMB_CACHE -u LLAMA_RS_REPLAY -u GGML_MOE_HOST_OFFLOAD -u MOE_HOST_TIER -u MOE_EXPERT_CACHE_MIB)
mkdir -p $LOG/slots

echo "#### A save/restore $(date +%T)"
for p in edit-script code-reasoning-mixed; do
  for a in rep off; do
    e=X=1; [ $a = rep ] && e=$REP
    run sr-$a-$p prs client_slots.py $OUT $PR/$p.txt $PR/reasoning.txt "${RT[@]}" $e -- "${Q8[@]}" --spec-type ngram-v2 --slot-save-path $LOG/slots
  done
done

echo "#### B two sequences $(date +%T)"
NP2=(-c 16384 -np 2 --no-kv-unified)
run np1-none prs client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}"
run np1-rep  prs client.py $OUT "${P[@]}" "${RT[@]}" $REP -- "${Q8[@]}" --spec-type ngram-v2
run np2-none prs client_np2.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" "${NP2[@]}"
run np2-off  prs client_np2.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" "${NP2[@]}" --spec-type ngram-v2
run np2-rep  prs client_np2.py $OUT "${P[@]}" "${RT[@]}" $REP -- "${Q8[@]}" "${NP2[@]}" --spec-type ngram-v2

echo "#### C batched-bench $(date +%T)"
BB=(-m $Q38 -ngl 99 -fa on -c 8192 -ctk q4_0 -ctv q4_0 -npp 512 -ntg 128 -npl 1,4,8 --output-format jsonl)
bb() {  # bb ARM BUILD ENV...
  local arm=$1 bin=${BUILDS[$2]}; shift 2; echo "== $arm $(date +%T)"
  env "$@" timeout 1800 $bin/llama-batched-bench "${BB[@]}" > $LOG/$arm.log 2>&1 & local pid=$! minfree=99999
  while kill -0 $pid 2>/dev/null; do f=$(vram_free_mib); [ $f -lt $minfree ] && minfree=$f
    if [ $f -lt 1024 ]; then echo "   $arm: only $f MiB free, stopping it"; kill $pid; fi; sleep 2; done
  wait $pid; local rc=$?
  grep '^{' $LOG/$arm.log | sed "s/^{/{\"arm\":\"$arm\",\"build\":\"$2\",\"rc\":$rc,\"min_free_mib\":$minfree,/" >> $OUT
  echo "   rc $rc, min free $minfree MiB"
}
for r in 1 2; do
  bb bb-r578-r$r      rstest "${RT[@]}"
  bb bb-pr-r$r        prs    "${RT[@]}"
  bb bb-pr-norep-r$r  prs    -u LLAMA_RS_REPLAY "${RT[@]}"
done

echo "#### D #576 on Qwen3.6 $(date +%T)"
B36=(-m $Q36 --jinja -c 16384 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12)
for r in 1 2 3; do
  run q36-none-r$r     prs client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}"
  run q36-nv2-off-r$r  prs client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}" --spec-type ngram-v2
  run q36-nv2-rep-r$r  prs client.py $OUT "${P[@]}" "${RT[@]}" $REP -- "${B36[@]}" --spec-type ngram-v2
  run q36-nmod-off-r$r prs client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}" --spec-type ngram-mod
  run q36-nmod-rep-r$r prs client.py $OUT "${P[@]}" "${RT[@]}" $REP -- "${B36[@]}" --spec-type ngram-mod
done

echo "#### E depth test on Qwen3.6 $(date +%T)"
T=${BUILDS[prs]}/test-recurrent-state-depth
for c in "default X=1" "all LLAMA_TEST_RS_EXACT_BAND=all" "d63 LLAMA_TEST_RS_DEPTHS=63"; do
  set -- $c; echo "== q36-depth-$1 $(date +%T)"
  t0=$(date +%s); env "${PLAIN[@]}" "$2" timeout 5400 $T -m $Q36 -ngl 99 -ncmoe 22 -c 512 > $LOG/q36-depth-$1.log 2>&1; rc=$?
  echo "q36-depth-$1 src $(cat ${BUILDS[prs]}/../../src.ref) rc $rc $(grep "total failures" $LOG/q36-depth-$1.log | tail -1) $(( $(date +%s) - t0 ))s" | tee -a $K/results/m1-checks-depth.log
done
echo "== done $(date +%T)"
