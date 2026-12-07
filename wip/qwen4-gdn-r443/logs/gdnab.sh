#!/bin/bash
# gdnab.sh: GDN decode/verify folds PR, gfx1100 (7900 XTX). Stock r443 (S, stk-bin, 836516d52a) vs r443 + the 5 commits (O, gdn-bin, gdn-r443)
#   1. firing: patched server, GDN_EPI_LOG / GDN_NG_LOG lines
#   2. exactness S vs O: width probe P2048/ub512 W1..8 (Q4_K_M, UD-Q4_K_XL); server greedy sha: Q4_K_M plain decode (2 prompts),
#      UD-Q4_K_XL MTP-2 (2 prompts), Qwen3.6-35B-A3B Q4_K_M (another GDN model, 2 prompts)
#   3. speed: llama-bench Q4_K_M tg128 -r 5, S O O S x2; server UD-Q4_K_XL MTP-2 loads S O O S x2 (2 warm-up + 6 replies, 2 prompts); CPU clock fixed
cd ~/w1100
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
T() { TZ=America/Los_Angeles date +"%-I:%M %p"; }
tc() { echo $(( $(cat /sys/class/hwmon/hwmon3/temp1_input)/1000 )); }
Q4=/pwd/models/qwen4-35b/Qwen4-35B-A3B-Q4_K_M.gguf
UD=/pwd/models/qwen4-35b/ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
Q36=/pwd/Downloads/Qwen3.6-35B-A3B-Q4_K_M.gguf
P="Write a short paragraph explaining why the sky is blue."
P2="List five uses of a hash table, with one sentence each."
bin() { [ $1 = S ] && echo /pwd/w1100/stk-bin || echo /pwd/w1100/gdn-bin; }
for a in S O; do echo "$a $(bin $a) md5 $(md5sum ${HOME}$(bin $a | sed s,/pwd,,)/libggml-hip.so.1.1.1 | cut -c1-8)"; done
echo "start $(T)"
up() { for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && return 0; docker ps -q -f name=^vb$ | grep -q . || break; sleep 2; done; echo "server failed"; docker logs vb 2>&1 | tail -3; return 1; }
srv() { local a=$1 m=$2; shift 2; local B=$(bin $a); docker rm -f vb >/dev/null 2>&1
  docker run -d --name vb --network host $DR $XE -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server $IMG -m $m -fa on -np 1 --port 8094 --host 127.0.0.1 -ngl 99 -c 4096 "$@" >/dev/null; up; }
gen() { curl -s localhost:8094/completion -d "{\"prompt\":\"$1\",\"n_predict\":256,\"temperature\":0}" | python3 -c "
import json,sys,hashlib; d=json.load(sys.stdin); t=d['timings']; print('sha', hashlib.sha256(d['content'].encode()).hexdigest()[:12], '%.1f' % t['predicted_per_second'], 'acc %s/%s' % (t.get('draft_n_accepted','-'), t.get('draft_n','-')))"; }
faults() { echo "faults $(docker logs vb 2>&1 | grep -ciE "memory access fault|GPU fault|GGML_ASSERT|fatal error")"; }

echo "== 1. firing (O) $(T)"
XE="-e GGML_CUDA_GDN_EPI_LOG=1 -e GGML_CUDA_GDN_NG_LOG=1"
srv O $Q4 && { gen "$P" >/dev/null; echo "Q4 plain: $(docker logs vb 2>&1 | grep -iE "gate.?beta|gdn.?ng|epi" | sort | uniq -c | head -6 | tr '\n' ';')"; docker rm -f vb >/dev/null; }
srv O $UD --spec-type draft-mtp --spec-draft-n-max 2 && { gen "$P" >/dev/null; echo "UD mtp2: $(docker logs vb 2>&1 | grep -iE "gate.?beta|gdn.?ng|epi" | sort | uniq -c | head -6 | tr '\n' ';')"; docker rm -f vb >/dev/null; }
XE=""

echo "== 2. exactness $(T)"
for m in Q4 UD; do eval mp=\$$m; for a in S O; do
  B=$(bin $a); docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/test-logits-width-probe $IMG $mp /pwd/hl/ws-q4d/prompt.txt 2048 512 2>/dev/null | grep "hash=" > gdnab-probe-$m-$a.txt
  echo "probe $m $a $(wc -l < gdnab-probe-$m-$a.txt) lines md5 $(md5sum < gdnab-probe-$m-$a.txt | cut -c1-12)"
done; cmp -s gdnab-probe-$m-S.txt gdnab-probe-$m-O.txt && echo "probe $m IDENTICAL" || echo "probe $m DIFFER"; done
for a in S O; do
  srv $a $Q4 && { echo "$a Q4 plain $(gen "$P") | $(gen "$P2") $(faults)"; docker rm -f vb >/dev/null; }
  srv $a $UD --spec-type draft-mtp --spec-draft-n-max 2 && { echo "$a UD mtp2 $(gen "$P") | $(gen "$P2") $(faults)"; docker rm -f vb >/dev/null; }
  srv $a $Q36 && { echo "$a Q36 plain $(gen "$P") | $(gen "$P2") $(faults)"; docker rm -f vb >/dev/null; }
done

cpu_fix() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance | sudo tee $c/scaling_governor >/dev/null; echo 4200000 | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu fixed: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
cpu_restore() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo powersave | sudo tee $c/scaling_governor >/dev/null; echo balance_performance | sudo tee $c/energy_performance_preference >/dev/null; cat $c/cpuinfo_max_freq | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu restored: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
trap cpu_restore EXIT
cpu_fix
echo "== 3a. llama-bench Q4_K_M tg128 -r 5, S O O S x2 $(T) Tctl $(tc)"
r=0; for a in S O O S S O O S; do r=$((r+1)); B=$(bin $a)
  v=$(docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench $IMG -m $Q4 -ngl 99 -fa 1 -p 0 -n 128 -r 5 -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1)}' | tr -d '"')
  echo "B$r $a tg128 $v Tctl $(tc)"
done
echo "== 3b. server UD-Q4_K_XL MTP-2, loads S O O S x2 $(T) Tctl $(tc)"
r=0; for a in S O O S S O O S; do r=$((r+1))
  srv $a $UD --spec-type draft-mtp --spec-draft-n-max 2 && { for pr in "$P" "$P2"; do gen "$pr" >/dev/null; gen "$pr" >/dev/null; s=""; for k in 1 2 3 4 5 6; do s="$s $(gen "$pr" | awk '{print $3}')"; done; echo "L$r $a$s Tctl $(tc)"; done; docker rm -f vb >/dev/null; }
done
echo "done $(T)"
