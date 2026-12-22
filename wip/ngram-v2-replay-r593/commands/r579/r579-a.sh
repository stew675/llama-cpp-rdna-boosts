#!/bin/bash
# r579-a.sh (2026-12-21): the PR checks again after the rebase onto stew r579 (correctness; no quiet machine needed).
# Builds: rstest = r579 + #589 (so llama-server is r579's own), prs = r579 + #589 #576 #590, moe = r579 + our kv-stream
# stack (kn/moe-kvs-r579). Results: results/r579-a.jsonl (texts), results/r579-depth.log (depth tests), tbo-*.txt.
NAME=r579-a; source $HOME/ml/runs/eval-kit/lib.sh
P=($K/prompts/ours/*.txt)
PLAIN=(-u LLAMA_SERVER_SPEC_CKPT_DEVICE -u GGML_CUDA_FA_STAGE_MAX_MB -u GGML_CUDA_MMB_CACHE -u LLAMA_RS_REPLAY -u GGML_MOE_HOST_OFFLOAD -u MOE_HOST_TIER -u MOE_EXPERT_CACHE_MIB)
Q8=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 8192 -ctk q4_0 -ctv q4_0)
DF2=(--spec-type draft-dflash2 -md $Q38_DF2 --spec-draft-n-max 7 -ngld 99 -ctkd q4_0 -ctvd q4_0)
B36=(-m $Q36 --jinja --fit off -c 16384 -ctk q8_0 -ctv q8_0 -ncmoe 22 -t 12)
DF36=(--spec-type draft-dflash -md $Q36_DF -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max 7)
REP=LLAMA_NGRAM_V2_REPLAY=1

depth() {  # depth TAG BUILD MODEL-ARGS... : default, band 0 (old test), all, depth 63
  local tag=$1 b=$2; shift 2; local T=${BUILDS[$b]}/test-recurrent-state-depth
  for c in "default X=1" "band0 LLAMA_TEST_RS_EXACT_BAND=0" "all LLAMA_TEST_RS_EXACT_BAND=all" "d63 LLAMA_TEST_RS_DEPTHS=63"; do
    set -- $c "$@"; local cn=$1 ce=$2; shift 2
    [ $tag = q36 ] && [ $cn != default ] && [ $cn != all ] && continue
    echo "== $tag-$b-$cn $(date +%T)"; local f=$LOG/depth-$tag-$b-$cn.log t0=$(date +%s)
    env "${PLAIN[@]}" "$ce" timeout 5400 $T "$@" > $f 2>&1; local rc=$?
    echo "$tag $b $cn src $(cut -c1-9 ${BUILDS[$b]}/../../src.ref) rc $rc $(grep -i "failures" $f | tail -1 | cut -c1-120) $(( $(date +%s) - t0 ))s" | tee -a $K/results/r579-depth.log
  done
}

echo "#### depth tests $(date +%T)"
depth q38 rstest -m $Q38 -ngl 99 -c 512
depth q38 prs    -m $Q38 -ngl 99 -c 512
depth q36 prs    -m $Q36 -ngl 99 -ncmoe 22 -c 512

echo "#### text matrix, Qwen3.8 $(date +%T)"
run t38-stew-none   rstest client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}"
run t38-stew-df2    rstest client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" "${DF2[@]}"
run t38-pr-none     prs    client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}"
run t38-pr-nv2-off  prs    client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" --spec-type ngram-v2
run t38-pr-nv2-rep  prs    client.py $OUT "${P[@]}" "${RT[@]}" $REP -- "${Q8[@]}" --spec-type ngram-v2
run t38-pr-nmod-rep prs    client.py $OUT "${P[@]}" "${RT[@]}" $REP -- "${Q8[@]}" --spec-type ngram-mod
run t38-pr-df2-cut0 prs    client.py $OUT "${P[@]}" "${RT[@]}" LLAMA_DFLASH2_P_CUM=0 -- "${Q8[@]}" "${DF2[@]}"
run t38-pr-df2-def  prs    client.py $OUT "${P[@]}" "${RT[@]}" -- "${Q8[@]}" "${DF2[@]}"

echo "#### text matrix, Qwen3.6 $(date +%T)"
run t36-stew-none  rstest client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}"
run t36-pr-none    prs    client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}"
run t36-pr-df-cut0 prs    client.py $OUT "${P[@]}" "${RT[@]}" LLAMA_DFLASH_P_CUM=0 -- "${B36[@]}" "${DF36[@]}"
run t36-pr-df-def  prs    client.py $OUT "${P[@]}" "${RT[@]}" -- "${B36[@]}" "${DF36[@]}"

echo "#### kv-stream stack (moe) $(date +%T)"
cd ${BUILDS[moe]}
timeout 900 ./test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT -p 'nr=8' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $LOG/tbo-gqa8.txt
timeout 900 ./test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT -p 'hs=256,nh=4,nr=6' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > $LOG/tbo-gqa6.txt
grep -h "tests passed" $LOG/tbo-gqa8.txt $LOG/tbo-gqa6.txt | sed 's/^/   tbo /'
cd $K
R36L=(-m $Q36 --jinja --fit off -c 262144 -t 12 -b 2048 -ub 512 -ctk q8_0 -ctv q8_0 -ncmoe 22)
run k36-moe-kvs moe client_text.py $K/prompts/ours/reasoning.txt 512 $OUT "${RT[@]}" -- "${R36L[@]}" --kv-stream --kv-resident-mib 1600
R38L=(-m $Q38 --chat-template-file $Q38_TPL --jinja -c 32768 -ctk q8_0 -ctv q4_0)
run k38-moe-dense moe client.py $OUT "${P[@]}" "${RT[@]}" -- "${R38L[@]}"
run k38-moe-kvs   moe client.py $OUT "${P[@]}" "${RT[@]}" -- "${R38L[@]}" --kv-stream --kv-resident-mib 1600
echo "== done $(date +%T)"
