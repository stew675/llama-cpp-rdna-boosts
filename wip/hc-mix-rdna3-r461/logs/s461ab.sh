#!/bin/bash
# s461ab.sh: hc mixer pipelining PR check: stock Stew r461 d2eda26791 (tree 8a8e6e9d) (base) vs r461 + patch 2cdbebc9b4 (fix); off = fix build, GGML_CUDA_HC_MIX_RDNA3=0
#   1. exactness per build: width probe UD + Q4_K_M; server MTP-3 / MTP-2 1K greedy sha + acc (2 prompts); depth2 (MTP-3);
#      Q4_K_M and Qwen3.6 plain
#   2. A/B: server MTP-3, loads base fix off fix base fix off base, 2 warm-up + 6 replies of 256 tokens per prompt, CPU clock fixed
cd ~/w1100; rm -f s461-probe-*.txt
declare -A BIN=([base]=/pwd/hl/ws-hc/.home/wt-s461/build/bin [fix]=/pwd/hl/ws-hc/.home/wt-s461p/build/bin [off]=/pwd/hl/ws-hc/.home/wt-s461p/build/bin)
declare -A ENV=([base]="" [fix]="" [off]="-e GGML_CUDA_HC_MIX_RDNA3=0")
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
T() { TZ=America/Los_Angeles date +"%-I:%M %p"; }
tc() { echo $(( $(cat /sys/class/hwmon/hwmon3/temp1_input)/1000 )); }
Q4=/pwd/models/qwen4-35b/Qwen4-35B-A3B-Q4_K_M.gguf
Q36=/pwd/Downloads/Qwen3.6-35B-A3B-Q4_K_M.gguf
UD=/pwd/models/qwen4-35b/ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
P="Write a short paragraph explaining why the sky is blue."
P2="List five uses of a hash table, with one sentence each."
for a in base fix off; do echo "$a md5 $(md5sum ${HOME}${BIN[$a]#/pwd}/libggml-hip.so.1 | cut -c1-8)"; done; echo "start $(T)"
up() { for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && return 0; docker ps -q -f name=^vb$ | grep -q . || break; sleep 2; done; echo "server failed"; docker logs vb 2>&1 | tail -3; return 1; }
srv() { local a=$1 m=$2; shift 2; local B=${BIN[$a]}; docker rm -f vb >/dev/null 2>&1
  docker run -d --name vb --network host $DR ${ENV[$a]} -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server $IMG -m $m -fa on -np 1 --port 8094 --host 127.0.0.1 -ngl 99 -c 4096 -lzm on "$@" >/dev/null; up; }
gen() { curl -s localhost:8094/completion -d "{\"prompt\":\"$1\",\"n_predict\":${NP:-256},\"temperature\":0}" | python3 -c "
import json,sys,hashlib; d=json.load(sys.stdin); t=d[\"timings\"]; print(\"sha\", hashlib.sha256(d[\"content\"].encode()).hexdigest()[:12], \"%.1f\" % t[\"predicted_per_second\"], \"acc %s/%s\" % (t.get(\"draft_n_accepted\",\"-\"), t.get(\"draft_n\",\"-\")))"; }
faults() { echo "faults $(docker logs vb 2>&1 | grep -ciE "memory access fault|GPU fault|GGML_ASSERT|fatal error")"; }
done_() { docker rm -f vb >/dev/null; }

echo "== 1. exactness $(T)"
for a in base fix off; do B=${BIN[$a]}
  for M in $UD $Q4; do docker run --rm $DR ${ENV[$a]} -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/test-logits-width-probe $IMG $M /pwd/hl/ws-q4d/prompt.txt 2048 512 2>/dev/null | grep "hash=" >> s461-probe-$a.txt; done
  echo "probe $a $(wc -l < s461-probe-$a.txt) lines md5 $(md5sum < s461-probe-$a.txt | cut -c1-12)"
  srv $a $UD --spec-type draft-mtp --spec-draft-n-max 3 && { echo "$a mtp3 1k $(NP=1024 gen "$P") | $(NP=1024 gen "$P2") $(faults)"; done_; }
  srv $a $UD --spec-type draft-mtp --spec-draft-n-max 3 && { echo "$a mtp3 depth2 $(timeout 1800 python3 ~/w1100/depth2.py 8094 s461-$a-60 60) $(faults)"; done_; }
  srv $a $UD --spec-type draft-mtp --spec-draft-n-max 2 && { echo "$a mtp2 1k $(NP=1024 gen "$P") | $(NP=1024 gen "$P2") $(faults)"; done_; }
  srv $a $Q4 && { echo "$a q4km plain $(gen "$P") | $(gen "$P2") $(faults)"; done_; }
  srv $a $Q36 && { echo "$a q36 plain $(gen "$P") | $(gen "$P2") $(faults)"; done_; }
done
for a in fix off; do cmp -s s461-probe-base.txt s461-probe-$a.txt && echo "probe $a = base" || echo "probe $a DIFFERS"; done

cpu_fix() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance | sudo tee $c/scaling_governor >/dev/null; echo 4200000 | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu fixed: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
cpu_restore() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo powersave | sudo tee $c/scaling_governor >/dev/null; echo balance_performance | sudo tee $c/energy_performance_preference >/dev/null; cat $c/cpuinfo_max_freq | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu restored: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
trap cpu_restore EXIT
cpu_fix
echo "== 2. A/B MTP-3, loads base fix off fix base fix off base $(T) Tctl $(tc)"
r=0; for a in base fix off fix base fix off base; do r=$((r+1))
  srv $a $UD --spec-type draft-mtp --spec-draft-n-max 3 && { for pr in "$P" "$P2"; do gen "$pr" >/dev/null; gen "$pr" >/dev/null; s=""; for k in 1 2 3 4 5 6; do s="$s $(gen "$pr" | awk "{print \$3}")"; done; echo "L$r $a$s Tctl $(tc)"; done; done_; }
done
echo "done $(T)"
