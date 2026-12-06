#!/bin/bash
# pr434ab.sh: 7900 XTX, stock stew-r434 (s) vs PR1 GDN replay (r) vs PR2 Qwen4 set (q): greedy shas (server, depth2 2K / 30K,
# short plain + MTP-2 with acceptance) on Qwen4 UD-Q4_K_XL, Qwen4 Q4_K_M, Qwen3.8-27B; launches/token; then CPU-cool tg128
# and server decode (plain / MTP-2) on Qwen4 UD in alternating triples
cd ~/w1100
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
T() { TZ=America/Los_Angeles date +"%-I:%M %p"; }
tc() { echo $(( $(cat /sys/class/hwmon/hwmon3/temp1_input)/1000 )); }
cool() { while [ $(tc) -ge 45 ]; do sleep 20; done; }
bin() { case $1 in s) echo /pwd/w1100/pr434s-bin;; r) echo /pwd/w1100/pr434r-bin;; q) echo /pwd/w1100/pr434q-bin;; esac; }
UD=/pwd/models/qwen4-35b/ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
KM=/pwd/models/qwen4-35b/Qwen4-35B-A3B-Q4_K_M.gguf
Q38=/pwd/Downloads/Qwen3.8-27B-MXFP4.gguf
for a in s r q; do d=pr434$a; echo "$a = $(git -C $d log --oneline -1 | cut -c1-60) tree $(git -C $d rev-parse HEAD^{tree} | cut -c1-10) md5 $(md5sum $d-bin/libggml-hip.so.1.1.1 | cut -c1-8)"; done
echo "start $(T)"
srv() { local B=$1 M=$2 C=$3; shift 3; docker rm -f vb >/dev/null 2>&1
  docker run -d --name vb --network host $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server $IMG -m $M -fa on -np 1 --port 8094 --host 127.0.0.1 -ngl 99 -c $C "$@" >/dev/null
  for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && return 0; docker ps -q -f name=^vb$ | grep -q . || break; sleep 2; done
  docker logs vb 2>&1 | grep " E " | tail -3; docker rm -f vb >/dev/null; return 1; }
gen() { curl -s localhost:8094/completion -d "{\"prompt\":\"$1\",\"n_predict\":256,\"temperature\":0}" | python3 -c "
import json,sys,hashlib; d=json.load(sys.stdin); t=d['timings']
print('sha', hashlib.sha256(d['content'].encode()).hexdigest()[:12], '%.1f t/s' % t['predicted_per_second'], 'acc %s/%s' % (t.get('draft_n_accepted','-'), t.get('draft_n','-')))"; }
P="Write a short paragraph explaining why the sky is blue."
fault() { echo "faults $(docker logs vb 2>&1 | grep -ciE "memory access fault|illegal instr|GPU fault")"; }
for a in s r q; do B=$(bin $a)
  srv $B $UD 32768 -lzm on && { for n in 60 650; do echo "ud $a $(timeout 1800 python3 ~/w1100/depth2.py 8094 p434-ud-$a-$n $n)"; done; echo "ud $a $(fault)"; docker rm -f vb >/dev/null; }
  srv $B $UD 8192 -lzm on && { echo "ud $a short plain $(gen "$P")"; docker rm -f vb >/dev/null; }
  srv $B $UD 8192 -lzm on --spec-type draft-mtp --spec-draft-n-max 2 && { echo "ud $a short mtp2 $(gen "$P") $(fault)"; docker rm -f vb >/dev/null; }
  srv $B $KM 32768 -lzm on && { for n in 60 650; do echo "km $a $(timeout 1800 python3 ~/w1100/depth2.py 8094 p434-km-$a-$n $n)"; done; echo "km $a short plain $(gen "$P") $(fault)"; docker rm -f vb >/dev/null; }
  srv $B $Q38 32768 && { for n in 60 650; do echo "q38 $a $(timeout 1800 python3 ~/w1100/depth2.py 8094 p434-q38-$a-$n $n)"; done; echo "q38 $a $(fault)"; docker rm -f vb >/dev/null; }
done
echo "== launches per token (rocprofv3, tg32, Qwen4 UD)"
for a in s r q; do B=$(bin $a); P2=p434-$a; rm -rf ~/prof/$P2 2>/dev/null; mkdir -p ~/prof/$P2
  docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint /opt/rocm/bin/rocprofv3 $IMG --kernel-trace --stats -d /pwd/prof/$P2 -o run --output-format csv -- $B/llama-bench -m $UD -ngl 99 -fa 1 -lzm on -r 1 -p 0 -n 32 -o md >/dev/null 2>&1
  f=$(find ~/prof/$P2 -name "*kernel_stats.csv" | head -1)
  python3 -c "import csv,sys; rs=list(csv.DictReader(open(sys.argv[1]))); print(\"$a launches/token %.0f  kernel ms/token %.2f\"%(sum(int(r[\"Calls\"]) for r in rs)/33, sum(float(r[\"TotalDurationNs\"]) for r in rs)/33/1e6))" $f; done
cool; echo "== tg128 UD (-r 5), alternating s r q x3 $(T) Tctl $(tc)"
for a in w s r q s r q s r q; do B=$(bin ${a/w/s})
  echo "$a $(docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench $IMG -m $UD -ngl 99 -fa 1 -lzm on -r 5 -p 0 -n 128 -o md 2>/dev/null | grep -E "\| *tg" | awk -F"|" "{print \$(NF-1)}") Tctl $(tc)"; done
cool; echo "== tg128 Q4_K_M (BF16 hc, -r 5), alternating s r q x3 $(T) Tctl $(tc)"
for a in w s r q s r q s r q; do B=$(bin ${a/w/s})
  echo "$a $(docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench $IMG -m $KM -ngl 99 -fa 1 -lzm on -r 5 -p 0 -n 128 -o md 2>/dev/null | grep -E "\| *tg" | awk -F"|" "{print \$(NF-1)}") Tctl $(tc)"; done
cool; echo "== server decode UD, 256 tokens, plain and MTP-2, alternating s r q x2 $(T) Tctl $(tc)"
for r in 1 2; do for a in s r q; do B=$(bin $a)
  srv $B $UD 8192 -lzm on && { gen "$P" >/dev/null; echo "r$r $a plain $(gen "$P")"; docker rm -f vb >/dev/null; }
  srv $B $UD 8192 -lzm on --spec-type draft-mtp --spec-draft-n-max 2 && { gen "$P" >/dev/null; echo "r$r $a mtp2  $(gen "$P") Tctl $(tc)"; docker rm -f vb >/dev/null; }
done; done
echo "== test-backend-ops (PR2 build): HC_MIX, HC_COMBINE_MIX, HC_COMBINE $(T)"
B=$(bin q); for op in HC_MIX HC_COMBINE_MIX HC_COMBINE; do
  echo "$op $(docker run --rm $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/test-backend-ops $IMG -o $op -b ROCm0 2>&1 | grep -E "tests passed" | tail -1)"; done
echo "done $(T)"
