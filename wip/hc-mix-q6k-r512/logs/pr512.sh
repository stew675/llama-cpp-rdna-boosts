#!/bin/bash
# pr512.sh: PR check on stock Stew r512 (9f4224a6b3, tree bc285e2d) vs r512 + 0001 (Q6_K short-K mmvq) + 0002 (fused hc Q6_K up), gfx1100.
#   arms: stock = r512; fix = r512 + 0001 + 0002; k1 = fix build, LLAMA_HC_MIX_Q6K=0 (0001 only);
#         off = fix build, LLAMA_HC_MIX_Q6K=0 GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0
#   1. identity / consistency: width probe (UD-IQ4_XS, UD-Q4_K_XL, Q4_K_M), greedy plain + MTP-3 (UD-IQ4_XS), plain (UD-Q4_K_XL, Q4_K_M), depth2 MTP-3
#   2. KLD (wikitext-2 test, -c 512 -b 512 -ub 8, 64 chunks): UD-IQ4_XS fix vs stock; calibration UD-Q4_K_XL stock fused vs chain
#   3. speed: llama-bench tg128/pp512 (stock fix fix stock), server MTP-3 + plain (loads stock fix k1 fix stock fix k1 stock), CPU clock fixed
cd ~/w1100/pr512; rm -f probe-*.txt
H=/pwd/hl/ws-hc/.home
declare -A BIN=([stock]=$H/wt-s512/build/bin [fix]=$H/wt-q512/build/bin [k1]=$H/wt-q512/build/bin [off]=$H/wt-q512/build/bin)
declare -A ENV=([stock]="" [fix]="" [k1]="-e LLAMA_HC_MIX_Q6K=0" [off]="-e LLAMA_HC_MIX_Q6K=0 -e GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0")
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
T() { TZ=America/Los_Angeles date +"%-I:%M %p"; }
tc() { echo $(( $(cat /sys/class/hwmon/hwmon3/temp1_input)/1000 )); }
IQ=/pwd/models/qwen4-35b/ud-iq4xs/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
UD=/pwd/models/qwen4-35b/ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
QM=/pwd/models/qwen4-35b/Qwen4-35B-A3B-Q4_K_M.gguf
WT=/pwd/Downloads/wikitext-2-raw/wiki.test.raw
P="Write a short paragraph explaining why the sky is blue."
P2="List five uses of a hash table, with one sentence each."
for a in stock fix; do echo "$a $(git -C ${HOME}${BIN[$a]#/pwd}/../.. log -1 --format="%h tree %T" | cut -c1-30) hip md5 $(md5sum ${HOME}${BIN[$a]#/pwd}/libggml-hip.so.1 | cut -c1-8)"; done; echo "start $(T)"
up() { for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && return 0; docker ps -q -f name=^vb$ | grep -q . || break; sleep 2; done; echo "server failed"; docker logs vb 2>&1 | tail -3; return 1; }
srv() { local a=$1 m=$2; shift 2; local B=${BIN[$a]}; docker rm -f vb >/dev/null 2>&1
  docker run -d --name vb --network host $DR ${ENV[$a]} -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server $IMG -m $m -fa on -np 1 --port 8094 --host 127.0.0.1 -ngl 99 -c 4096 -lzm on "$@" >/dev/null; up; }
gen() { curl -s localhost:8094/completion -d "{\"prompt\":\"$1\",\"n_predict\":${NP:-256},\"temperature\":0}" | python3 -c "
import json,sys,hashlib; d=json.load(sys.stdin); t=d[\"timings\"]; print(\"sha\", hashlib.sha256(d[\"content\"].encode()).hexdigest()[:12], \"%.1f\" % t[\"predicted_per_second\"], \"acc %s/%s\" % (t.get(\"draft_n_accepted\",\"-\"), t.get(\"draft_n\",\"-\")))"; }
faults() { echo "faults $(docker logs vb 2>&1 | grep -ciE "memory access fault|GPU fault|GGML_ASSERT|GGML_ABORT|ROCm error|fatal error")"; }
done_() { docker rm -f vb >/dev/null; }

echo "== 1. identity / consistency $(T)"
for a in stock fix k1 off; do B=${BIN[$a]}
  for M in $IQ $UD $QM; do docker run --rm $DR ${ENV[$a]} -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/test-logits-width-probe $IMG $M /pwd/hl/ws-q4d/prompt.txt 2048 512 2>/dev/null | grep "hash=" > probe-$a-$(basename $M .gguf).txt; done
  echo "probe $a: nonzero maxdiff $(cat probe-$a-*.txt | grep -vc "maxdiff_vs_W8=0$"); md5 IQ4_XS $(md5sum < probe-$a-Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.txt | cut -c1-12) Q4_K_XL $(md5sum < probe-$a-Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.txt | cut -c1-12) Q4_K_M $(md5sum < probe-$a-Qwen4-35B-A3B-Q4_K_M.txt | cut -c1-12)"
  srv $a $IQ && { echo "$a iq4xs plain $(gen "$P") | $(gen "$P2") $(faults)"; done_; }
  srv $a $IQ --spec-type draft-mtp --spec-draft-n-max 3 && { echo "$a iq4xs mtp3 $(gen "$P") | $(gen "$P2") $(faults)"; done_; }
  srv $a $IQ --spec-type draft-mtp --spec-draft-n-max 3 && { echo "$a iq4xs mtp3 depth2 $(timeout 1800 python3 ~/w1100/depth2.py 8094 pr512-$a-60 60) $(faults)"; done_; }
  srv $a $UD && { echo "$a q4kxl plain $(gen "$P") | $(gen "$P2") $(faults)"; done_; }
  srv $a $QM && { echo "$a q4km plain $(gen "$P") | $(gen "$P2") $(faults)"; done_; }
done

echo "== 2. KLD $(T)"
kld() { local a=$1 m=$2 tag=$3; shift 3; local B=${BIN[$a]}
  docker run --rm $DR ${ENV[$a]} "$@" -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-perplexity $IMG -m $m -f $WT -c 512 -b 512 -ub 8 --chunks 64 -ngl 99 -fa on -lzm on $KA > kld-$tag.txt 2>&1
  grep -E "Final estimate|Mean PPL\(Q\)|Mean PPL\(base\)|Mean +KLD|Same top p|RMS Δp" kld-$tag.txt | sed -E "s/^[0-9.]+ [A-Z] //" | sed "s/^/   $tag: /"; }
KA="--kl-divergence-base /pwd/w1100/pr512/iq-stock.kld" kld stock $IQ iq4xs-stock-base
KA="--kl-divergence-base /pwd/w1100/pr512/iq-stock.kld --kl-divergence" kld fix $IQ iq4xs-fix-vs-stock
KA="--kl-divergence-base /pwd/w1100/pr512/iq-stock.kld --kl-divergence" kld k1 $IQ iq4xs-k1-vs-stock
KA="--kl-divergence-base /pwd/w1100/pr512/ud-chain.kld" kld stock $UD q4kxl-chain-base -e LLAMA_FUSED_HC_MIX=0
KA="--kl-divergence-base /pwd/w1100/pr512/ud-chain.kld --kl-divergence" kld stock $UD q4kxl-fused-vs-chain

cpu_fix() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance | sudo tee $c/scaling_governor >/dev/null; echo 4200000 | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu fixed: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
cpu_restore() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo powersave | sudo tee $c/scaling_governor >/dev/null; echo balance_performance | sudo tee $c/energy_performance_preference >/dev/null; cat $c/cpuinfo_max_freq | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu restored: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
trap cpu_restore EXIT
cpu_fix
echo "== 3a. llama-bench UD-IQ4_XS $(T) Tctl $(tc)"
for a in stock fix fix stock; do B=${BIN[$a]}; echo "$a $(docker run --rm $DR ${ENV[$a]} -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench $IMG -m $IQ -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 3 -o csv 2>/dev/null | python3 -I -c "
import csv,sys
print(' '.join(('pp%s'%r['n_prompt'] if int(r['n_prompt']) else 'tg%s'%r['n_gen'])+' %.1f'%float(r['avg_ts']) for r in csv.DictReader(sys.stdin)))") Tctl $(tc)"; done
echo "== 3b. server UD-IQ4_XS $(T)"
r=0; for a in stock fix k1 fix stock fix k1 stock; do r=$((r+1))
  srv $a $IQ --spec-type draft-mtp --spec-draft-n-max 3 && { for pr in "$P" "$P2"; do gen "$pr" >/dev/null; gen "$pr" >/dev/null; s=""; for k in 1 2 3 4; do s="$s $(gen "$pr" | awk "{print \$3}")"; done; echo "L$r $a mtp3$s Tctl $(tc)"; done; done_; }
  srv $a $IQ && { gen "$P" >/dev/null; s=""; for k in 1 2 3; do s="$s $(gen "$P" | awk "{print \$3}")"; done; echo "L$r $a plain$s"; done_; }
done
echo "done $(T)"
