#!/bin/bash
# q4fb.sh BIN: draft-vocab full-head fallback (dvoc-r441, LLAMA_MTP_VOCAB_FALLBACK) A/B on Qwen4 UD-Q4_K_XL, MTP-2, rdna3 gfx1100.
# Arms: full vocab | 98304 fallback off | 98304 fallback on | 65535 fallback on.  Prompts: English x2, code, Chinese, Russian,
# mixed (Chinese question asking for C++).  Per load and prompt: 2 warm-up + 4 replies of 256 tokens; text sha + acceptance;
# fallback transitions from the server log (-lv 4 = LOG_LEVEL_TRACE for SPC_TRC).  CPU clock fixed (restored on exit).
cd ~/w1100
N=${1:-dv1-bin}; B=/pwd/w1100/$N
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
T() { TZ=America/Los_Angeles date +"%-I:%M %p"; }
tc() { echo $(( $(cat /sys/class/hwmon/hwmon3/temp1_input)/1000 )); }
UD=/pwd/models/qwen4-35b/ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
echo "$N md5 $(md5sum $N/libllama.so.1.1.0 | cut -c1-8) $(md5sum $N/libllama-common.so.1.1.0 | cut -c1-8); start $(T)"
srv() { local E=$1; shift; docker rm -f vb >/dev/null 2>&1
  docker run -d --name vb --network host $DR $E -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server $IMG -m $UD -fa on -np 1 --port 8094 --host 127.0.0.1 -ngl 99 -c 4096 -lzm on -lv 4 --spec-type draft-mtp --spec-draft-n-max 2 "$@" >/dev/null
  for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && return 0; docker ps -q -f name=^vb$ | grep -q . || break; sleep 2; done
  echo "server failed"; docker logs vb 2>&1 | tail -5; docker rm -f vb >/dev/null; return 1; }
gen() { python3 -c "
import json,sys,hashlib,urllib.request
r=urllib.request.Request('http://127.0.0.1:8094/completion',data=json.dumps({'prompt':sys.argv[1],'n_predict':256,'temperature':0}).encode(),headers={'Content-Type':'application/json'})
d=json.loads(urllib.request.urlopen(r).read()); t=d['timings']
print('sha', hashlib.sha256(d['content'].encode()).hexdigest()[:12], '%.1f' % t['predicted_per_second'], 'acc %s/%s' % (t.get('draft_n_accepted','-'), t.get('draft_n','-')))" "$1"; }
PR=("Write a short paragraph explaining why the sky is blue."
    "List five uses of a hash table, with one sentence each."
    "Write a Python function that parses one CSV line with quoted fields and escaped quotes, with a docstring and two doctests."
    "用中文写一段话，解释为什么天空是蓝色的。"
    "Напиши короткий абзац о том, почему небо голубое."
    "请用中文解释一下，然后写一个C++函数，计算一个整数数组的中位数。")
TAG=(sky hash code zh ru mix)
arm_args() { case $1 in
  full) echo "|";;
  v98off) echo "-e LLAMA_MTP_VOCAB_FALLBACK=0|--spec-draft-mtp-vocab 98304";;
  v98on) echo "|--spec-draft-mtp-vocab 98304";;
  v65on) echo "|--spec-draft-mtp-vocab 65535";;
esac; }
cpu_fix() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance | sudo tee $c/scaling_governor >/dev/null; echo 4200000 | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu fixed: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
cpu_restore() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo powersave | sudo tee $c/scaling_governor >/dev/null; echo balance_performance | sudo tee $c/energy_performance_preference >/dev/null; cat $c/cpuinfo_max_freq | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu restored: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
trap cpu_restore EXIT
cpu_fix
for r in 1 2 3 4; do for a in $( [ $((r % 2)) = 1 ] && echo v98off v98on || echo v98on v98off ); do
  IFS='|' read -r E A <<< "$(arm_args $a)"
  srv "$E" $A || continue
  for p in 2 0; do
    gen "${PR[$p]}" >/dev/null; gen "${PR[$p]}" >/dev/null
    v=""; for k in 1 2 3 4; do o=$(gen "${PR[$p]}"); v="$v $(echo $o | awk '{print $3}')"; done
    echo "r$r $a ${TAG[$p]}$v | $(echo $o | sed 's/ [0-9.]* acc/ acc/') Tctl $(tc)"
  done
  echo "r$r $a transitions: $(docker logs vb 2>&1 | grep -c 'mtp draft vocab seq') [$(docker logs vb 2>&1 | grep -o 'mtp draft vocab seq.*' | sed 's/mtp draft vocab seq 0: //' | cut -c1-40 | tr '\n' ';' | cut -c1-300)] faults $(docker logs vb 2>&1 | grep -ciE 'memory access fault|GPU fault|GGML_ASSERT|fatal error')"
  docker rm -f vb >/dev/null
done; done
echo "done $(T)"
