#!/bin/bash
set -u
MODEL=/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
BIN=/home/stew675/llama.cpp/build-rocm-alt/bin/llama-server
BALLAST=/home/stew675/llama-cpp-rdna-boosts/utilities/ballast/gpu-ballast
PORT=18084
rm -f /tmp/pr709/oomlegmtp_srv.log /tmp/pr709/oomlegmtp_req.json /tmp/pr709/oomlegmtp_resp.json /tmp/pr709/oomlegmtp_warm.json
export ${EXTRA_ENV:-} HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load
(timeout 240 "$BIN" -m "$MODEL" --host 127.0.0.1 --port $PORT \
  -ngl 99 -sm layer -t 8 --parallel 1 \
  -md /llm/models/Qwen4/35B-A3B/Q4_K_M/mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 \
  -c 131072 -b 4096 -ub 4096 -fa on -ctk q8_0 -ctv q8_0 \
  --fit on --fit-target 1024 \
  --no-warmup > /tmp/pr709/oomlegmtp_srv.log 2>&1) &
SRV=$!
for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1; then echo "server ready at ${i}s"; break; fi
  if ! kill -0 $SRV 2>/dev/null; then echo "server died during startup"; tail -30 /tmp/pr709/oomlegmtp_srv.log; exit 1; fi
  sleep 1
done
python3 - <<'PY'
import json
small = ("The quick brown fox jumps over the lazy dog. " * 120)
big   = ("The quick brown fox jumps over the lazy dog. " * 4000)
json.dump({"prompt": small, "n_predict": 1, "temperature": 0, "cache_prompt": False}, open('/tmp/pr709/oomlegmtp_warm.json','w'))
json.dump({"prompt": big,   "n_predict": 1, "temperature": 0, "cache_prompt": False}, open('/tmp/pr709/oomlegmtp_req.json','w'))
print("warm chars", len(small), "big chars", len(big))
PY
curl -s --max-time 120 -H 'Content-Type: application/json' --data-binary @/tmp/pr709/oomlegmtp_warm.json http://127.0.0.1:$PORT/completion > /tmp/pr709/oomlegmtp_warm_resp.json
echo "warm rc=$? resp=$(head -c 220 /tmp/pr709/oomlegmtp_warm_resp.json)"
"$BALLAST" --leave-free 0.10 > /tmp/pr709/oomlegmtp_ballast.log 2>&1 &
BAL=$!
sleep 2
cat /tmp/pr709/oomlegmtp_ballast.log
START=$(date +%s)
curl -s --max-time 160 -H 'Content-Type: application/json' --data-binary @/tmp/pr709/oomlegmtp_req.json http://127.0.0.1:$PORT/completion > /tmp/pr709/oomlegmtp_resp.json
RC=$?
END=$(date +%s)
echo "big curl rc=$RC elapsed=$((END-START))s resp=$(head -c 300 /tmp/pr709/oomlegmtp_resp.json)"
kill $BAL 2>/dev/null; wait $BAL 2>/dev/null
sleep 1
if kill -0 $SRV 2>/dev/null; then echo "server still alive"; else echo "server exited"; fi
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo "--- server lines of interest ---"
grep -E "no memory for the scratch|using the slower|out of memory|abort|CUDA|HipVMM|prompt eval time|error|Error|released" /tmp/pr709/oomlegmtp_srv.log | head -80
echo "--- tail ---"
tail -20 /tmp/pr709/oomlegmtp_srv.log
