#!/bin/bash
# pr1cen.sh: kernel census, Qwen4 UD server MTP-2 (rs_replay on), stock (s) vs PR1 (r): does the replay direct conv fire?
cd ~/w1100
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
UD=/pwd/models/qwen4-35b/ud-q4kxl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
P="Write a short paragraph explaining why the sky is blue."
for a in s r; do B=/pwd/w1100/pr434$a-bin; rm -rf prof/cen434-$a; docker rm -f vb >/dev/null 2>&1
  docker run -d --name vb --network host $DR -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint /opt/rocm/bin/rocprofv3 $IMG --kernel-trace --stats -d /pwd/w1100/prof/cen434-$a -o run --output-format csv -- $B/llama-server -m $UD -fa on -np 1 --port 8094 --host 127.0.0.1 -ngl 99 -c 8192 -lzm on --spec-type draft-mtp --spec-draft-n-max 2 >/dev/null
  for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && break; sleep 2; done
  curl -s localhost:8094/completion -d "{\"prompt\":\"$P\",\"n_predict\":256,\"temperature\":0}" | python3 -c "import json,sys,hashlib; d=json.load(sys.stdin); t=d['timings']; print('$a sha', hashlib.sha256(d['content'].encode()).hexdigest()[:12], 'acc', t.get('draft_n_accepted'), t.get('draft_n'))"
  docker stop -t 60 vb >/dev/null; docker rm -f vb >/dev/null
  f=$(find prof/cen434-$a -name "*kernel_stats.csv" | head -1)
  python3 - "$f" "$a" <<'PY'
import csv,sys
rs=list(csv.DictReader(open(sys.argv[1])))
for r in rs:
    n=r["Name"]
    if any(k in n for k in ("gdn_conv","ssm_conv","concat","get_rows","gdn_concat")):
        print(sys.argv[2], r["Calls"], n[:110])
print(sys.argv[2], "total calls", sum(int(r["Calls"]) for r in rs))
PY
done
