#!/bin/bash
# v411.sh: r411 + FP8 fix (fp411) vs fp411 + #405 fold + K/V fold (ink411); + QAD PPL stock r411 vs fp411 on gfx1100. Builds, identity, KLD, speed, launch census.
cd ~/w1100
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
T() { TZ=America/Los_Angeles date +"%-I:%M %p"; }
echo "start $(T)"
CFG="-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_NO_VMM=ON -DGGML_CUDA_FA=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=ON -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/lib/llvm/bin/clang++"
bld() { git -C ~/w1100/r409 checkout -q $1 && docker exec devpf101 bash -c "cd /pwd/w1100/r409 && cmake -S . -B build101 $CFG > /dev/null 2>&1; CCACHE_DISABLE=1 cmake --build build101 -j 24 --target llama-server llama-bench llama-perplexity test-backend-ops > build101-$1.log 2>&1"; }
bld stew-r411; rc=$?; echo "build stock rc=$rc $(T)"; [ $rc = 0 ] || exit 1
rm -rf r411stock-bin && cp -a r409/build101/bin r411stock-bin
bld fp411; rc=$?; echo "build base rc=$rc $(T)"; [ $rc = 0 ] || { tail -20 r409/build101-fp411.log; exit 1; }
rm -rf r411fp-bin && cp -a r409/build101/bin r411fp-bin && echo "snapshot base ok"
bld ink411; rc=$?; echo "build new rc=$rc $(T)"; [ $rc = 0 ] || { tail -20 r409/build101-ink411.log; exit 1; }
rm -rf r411new-bin && cp -a r409/build101/bin r411new-bin && echo "snapshot new ok"
bin() { case $1 in base) echo /pwd/w1100/r411fp-bin;; new) echo /pwd/w1100/r411new-bin;; esac; }
echo "== 1. test-backend-ops MUL_MAT / MUL_MAT_ID / L2_NORM (new)"
B=$(bin new)
for o in MUL_MAT MUL_MAT_ID L2_NORM; do
  docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/test-backend-ops $IMG test -o $o -b ROCm0 > tbo409-$o.log 2>&1; rc=$?
  echo "$o rc=$rc $(grep -aE "tests passed" tbo409-$o.log | head -1) FAIL=$(grep -c FAIL tbo409-$o.log)"; done
srv() { local a=$1 m=$2 e=$3; shift 3; local B=$(bin $a); docker rm -f vb >/dev/null 2>&1
  docker run -d --name vb --network host $DR $e -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server $IMG -m $m -fa on -np 1 --port 8094 --host 127.0.0.1 "$@" >/dev/null
  for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && return 0; docker ps -q -f name=^vb$ | grep -q . || break; sleep 2; done
  docker logs vb 2>&1 | tail -3; docker rm -f vb >/dev/null; return 1; }
fin() { echo "$1 faults $(docker logs vb 2>&1 | grep -ciE "memory access fault|illegal instr|GPU fault")"; docker rm -f vb >/dev/null; }
G=/pwd/Downloads/gemma-4-26B-A4B-it-MXFP4_MOE.gguf; I=/pwd/models/inkling2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf; Q=/pwd/Downloads/Qwen3.8-27B-NVFP4-QAD.gguf
echo "== 2. identity base vs new"
for cfg in "ink|$I|-ngl 99" "ink-cache8|$I|-ngl 99 -ncmoe 8" "ink-cacheS|$I|-ngl 99 -ncmoe 24" "gemma|$G|-ngl 99" "gemma-q8kv|$G|-ngl 99 -ctk q8_0 -ctv q8_0" "q30|/pwd/Downloads/Qwen3-30B-A3B-Q4_K_M.gguf|-ngl 99" "q38|/pwd/Downloads/Qwen3.8-27B-MXFP4.gguf|-ngl 99" "l1|/pwd/Downloads/Llama-3.2-1B-Instruct-UD-Q4_K_XL.gguf|-ngl 99" "qad|$Q|-ngl 99"; do
  name=${cfg%%|*}; r=${cfg#*|}; m=${r%%|*}; A=${r#*|}; E=""
  [ $name = ink-cache8 ] && E="-e MOE_EXPERT_CACHE_MIB=3000"; [ $name = ink-cacheS ] && E="-e MOE_EXPERT_CACHE_MIB=2048"
  for a in base new; do
    srv $a $m "$E" $A -c 32768 || { echo "$name $a LOAD FAILED"; continue; }
    for n in 60 650; do echo "$name $a $(timeout 1800 python3 ~/w1100/depth2.py 8094 v411-$name-$a-$n $n)"; done
    echo "$name $a mturn $(timeout 1800 python3 ~/w1100/mturn.py 8094 2>/dev/null | sha256sum | cut -c1-12)"; fin "$name $a"; done; done
echo "== 3. KLD c2048 x6 new vs base"
for m in $I $Q; do R=$(bin base); B=$(bin new)
  docker run --rm $DR -e LD_LIBRARY_PATH=$R:/opt/rocm/lib --entrypoint $R/llama-perplexity $IMG -m $m -f /pwd/Downloads/wikitext-2-raw/wiki.test.raw -c 2048 --chunks 6 -b 2048 -ub 2048 -ngl 99 -fa on --kl-divergence-base /pwd/w1100/v411.kld > v411-kld-base.log 2>&1
  docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-perplexity $IMG -m $m -f /pwd/Downloads/wikitext-2-raw/wiki.test.raw -c 2048 --chunks 6 -b 2048 -ub 2048 -ngl 99 -fa on --kl-divergence-base /pwd/w1100/v411.kld --kl-divergence > v411-kld-test.log 2>&1
  echo "-- $(basename $m)"; grep -aE "Mean PPL\(Q\)  |Mean PPL\(base\)|Mean    KLD|Maximum KLD|Same top p" v411-kld-test.log; rm -f v411.kld; done
echo "== 3b. QAD PPL c2048 x6: stock r411 vs r411 + FP8 fix"
for B in /pwd/w1100/r411stock-bin $(bin base); do docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-perplexity $IMG -m $Q -f /pwd/Downloads/wikitext-2-raw/wiki.test.raw -c 2048 --chunks 6 -b 2048 -ub 2048 -ngl 99 -fa on > v411-qadppl.log 2>&1; echo "$B $(grep -aE "Final estimate" v411-qadppl.log)"; done
echo "== 4. speed tg128 -r 3, three rounds, arm order rotated; arms: base, new, new-off (all three switches off)"
arm() { case $1 in base) echo "$(bin base)|";; new) echo "$(bin new)|";; new-off) echo "$(bin new)|-e GGML_CUDA_MMVQ_SCALE_FOLD=0 -e GGML_CUDA_L2_CLIP_KV=0";; esac; }
for m in $I $Q $G; do
  for order in "base new new-off" "new new-off base" "new-off base new"; do for a in $order; do x=$(arm $a); B=${x%%|*}; E=${x#*|}
    docker run --rm $DR $E -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench $IMG -m $m -ngl 99 -fa 1 -r 3 -p 0 -n 128 -o md 2>/dev/null | grep -E "\| *tg" | awk -F"|" -v a="$a" -v m="$(basename $m)" "{print m, a, \$(NF-1)}"; done; done; done
echo "== 5. Inkling pp2048 @0/16K base vs new"
for a in base new; do B=$(bin $a)
  docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench $IMG -m $I -ngl 99 -fa 1 -r 3 -p 2048 -n 0 -ub 2048 -b 2048 -d 0,16384 -o md 2>/dev/null | grep -E "\| *pp" | awk -F"|" -v a="$a" "{print a, \$(NF-2), \$(NF-1)}"; done
echo "== 6. launches per token (rocprofv3 tg32)"
for m in $I $Q; do for a in base new; do B=$(bin $a); P=v411-$(basename $m .gguf)-$a; rm -rf ~/prof/$P; mkdir -p ~/prof/$P
  docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint /opt/rocm/bin/rocprofv3 $IMG --kernel-trace --stats -d /pwd/prof/$P -o run --output-format csv -- $B/llama-bench -m $m -ngl 99 -fa 1 -r 1 -p 0 -n 32 -o md > ~/prof/$P/bench.txt 2>&1
  f=$(find ~/prof/$P -name "*kernel_stats.csv" | head -1); echo "$P launches=$(python3 -c "import csv,sys;print(sum(int(r['Calls']) for r in csv.DictReader(open(sys.argv[1]))))" $f)"; done; done
echo done $(T)
