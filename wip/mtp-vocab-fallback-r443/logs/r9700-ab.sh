#!/bin/bash
# q4fbr.sh (rocm): rdna3 draft-vocab fallback (dvoc-r443 = stock r443 + 0001, FINDINGS 1377) on 2x R9700 -sm tensor, Qwen4-35B-A3B
# Q4_K_M, MTP-2 (q4nab config, .r435b env minus MoE vars + UPFRONT_INPUTS), -lv 4.  Arms full | 98304 FALLBACK=0 | 98304 on, 2 rounds;
# prompts as rdna3 q4fb-rdna3.sh (2 warm-up + 4 x 256 tokens each); transitions from the server log.  CPU clock fixed, restored on exit.
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }; cd ~
echo $(ps -o pgid= $$ | tr -d " ") > ~/w1100/cmpmc.pid
export IMG=rocm/dev-ubuntu-24.04:10.2.0-full ROCMLIB=/opt/rocm/lib BIN=/pwd/w1100/dv443/build102/bin
export MODEL=/pwd/models/qwen4-35b/Qwen4-35B-A3B-Q4_K_M.gguf
PE=$(sed -n "/^  llama-cpp:/,/^  [a-z]/p" ~/Downloads/docker-compose.yaml.r435b | sed -n "/environment:/,/^    [a-z]/p" | grep -E "^ +- [A-Z0-9_]+=" | sed -E "s/^ +- //; s/ +#.*//; s/ +$//" | grep -vE "^(MODEL_PATH|CONTEXT_LENGTH|PORT|MOE_[A-Z0-9_]+|GGML_MOE_[A-Z0-9_]+)=" | sed "s/^/-e /" | tr "\n" " ")
up() { local L=$1 E=$2 V=$3
  export MTP="--spec-type draft-mtp -md /pwd/models/qwen4-35b/mtp-Qwen4-35B-A3B-Q4_K_M.gguf -ngld 99 --spec-draft-n-max 2 --spec-draft-p-min 0 -ctkd q8_0 -ctvd q8_0 $V"
  Q=hold ./dgx.sh $L "-sm tensor -ub 4096 -b 4096 -cram 10240 --n-predict 32768 --lazy-mode mlockr -lv 4" "--ulimit core=0 --memory=56g $PE -e GGML_SCHED_UPFRONT_INPUTS=1 $E" hold > /tmp/$L.out 2>&1 &
  ok=0; for k in $(seq 1 900); do [ "$(curl -s -o /dev/null -w %{http_code} --max-time 3 http://127.0.0.1:8099/health)" = 200 ] && { ok=1; break; }; [ $k -gt 30 ] && ! docker ps -q -f name=^dg$ | grep -q . && break; sleep 1; done
  [ $ok = 1 ]; }
down() { docker stop -t 120 dg >/dev/null 2>&1; wait; docker rm -f dg >/dev/null 2>&1; }
cat > /tmp/q4fbgen.py <<'PY'
import json, sys, hashlib, urllib.request
PR = [("sky", "Write a short paragraph explaining why the sky is blue."),
      ("hash", "List five uses of a hash table, with one sentence each."),
      ("code", "Write a Python function that parses one CSV line with quoted fields and escaped quotes, with a docstring and two doctests."),
      ("zh", "用中文写一段话，解释为什么天空是蓝色的。"),
      ("ru", "Напиши короткий абзац о том, почему небо голубое."),
      ("mix", "请用中文解释一下，然后写一个C++函数，计算一个整数数组的中位数。")]
def gen(p):
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/completion", data=json.dumps(
        {"prompt": p, "n_predict": 256, "temperature": 0}).encode(), headers={"Content-Type": "application/json"}), timeout=600))
    t = r["timings"]; return t["predicted_per_second"], t.get("draft_n_accepted", "-"), t.get("draft_n", "-"), hashlib.sha256(r["content"].encode()).hexdigest()[:12]
for tag, p in PR:
    gen(p); gen(p); v = [gen(p) for _ in range(4)]
    print("%-4s %s = %.1f t/s | acc %s/%s sha %s" % (tag, " ".join("%.1f" % x[0] for x in v), sum(x[0] for x in v) / 4, v[-1][1], v[-1][2], v[-1][3]))
PY
cpu_fix() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance | sudo -n tee $c/scaling_governor >/dev/null; echo 4200000 | sudo -n tee $c/scaling_max_freq >/dev/null; done; }
cpu_restore() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo powersave | sudo -n tee $c/scaling_governor >/dev/null; cat $c/cpuinfo_max_freq | sudo -n tee $c/scaling_max_freq >/dev/null; done; echo "   cpu restored"; }
trap cpu_restore EXIT
echo "### q4fbr $(t) dv443 $(git -C ~/w1100/dv443 log -1 --format=%h) libllama md5 $(md5sum ~/w1100/dv443/build102/bin/libllama.so* 2>/dev/null | head -1 | cut -c1-8)"
cpu_fix; echo "   cpu: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)"
for r in 1 2; do for a in full v98off v98on; do
  case $a in full) E=""; V="";; v98off) E="-e LLAMA_MTP_VOCAB_FALLBACK=0"; V="--spec-draft-mtp-vocab 98304";; v98on) E=""; V="--spec-draft-mtp-vocab 98304";; esac
  L=q4fbr-$a-$r; echo "=== r$r $a $(t)"
  if up $L "$E" "$V"; then python3 /tmp/q4fbgen.py | sed "s/^/   /"; else echo "   FAILED"; fi; down
  echo "   transitions $(grep -c "mtp draft vocab seq" ~/dg-$L.log) [$(grep -o "mtp draft vocab seq.*" ~/dg-$L.log | cut -c1-60 | tr "\n" ";" | cut -c1-300)] faults $(grep -cE "Memory access fault|ROCm error|GGML_ASSERT" ~/dg-$L.log)"
done; done
echo "### q4fbr DONE $(t)"; : > ~/w1100/cmpmc.pid
