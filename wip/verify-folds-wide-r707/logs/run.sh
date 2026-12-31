#!/bin/bash
# wf707.sh build|run: verify folds to 8 tokens on stock r707 (PR package).  S = s707 stock, W = s707w patched
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }; cd ~/w1100
F="-DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_GRAPHS=ON -DGGML_NATIVE=ON -DGGML_CCACHE=OFF -DGGML_HIP_RCCL=1 -DGGML_CUDA_NCCL=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON -DLLAMA_OPENSSL=ON -DLLAMA_TESTS_INSTALL=OFF"
echo "### wf707 $1 start $(t) stock $(git -C s707 rev-parse HEAD^{tree} | cut -c1-12) patched $(git -C s707w rev-parse HEAD^{tree} | cut -c1-12)"
if [ "$1" = build ]; then
  docker exec -e CCACHE_DISABLE=1 dev102 nice -n 19 bash -c "cd /pwd/w1100/s707w && cmake -S . -B build102 $F -DAMDGPU_TARGETS=gfx1201 > build102.cfg.log 2>&1 && cmake --build build102 -j 20 --target llama-server test-backend-ops > build102.log 2>&1" || { grep -E " error:" s707w/build102.log | head; echo "### wf707 DONE FAILED build"; exit 1; }
  echo "### wf707 DONE build $(t)"; exit 0
fi
docker ps -q -f name='^(dg|ncl|prt|nc|llama.cpp)$' | grep -q . && { echo "### wf707 DONE FAILED busy"; exit 1; }
IMG=rocm/dev-ubuntu-24.04:10.2.0-full; N=/pwd/models/nemochonk
for o in MUL_MAT TOPK_MOE; do B=/pwd/w1100/s707w/build102/bin
  docker run --rm --name prt --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --memory=48g -e LD_LIBRARY_PATH=$B:/opt/rocm/lib -e HIP_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd --entrypoint $B/test-backend-ops $IMG test -b ROCm0 -o $o > wf707-ops-$o.log 2>&1; echo "$o: $(grep -E 'tests passed' wf707-ops-$o.log) $(t)"; done
arm() { # LABEL TREE WIDE CLIENT CTX NMAX
  local L=$1 T=$2 B=/pwd/w1100/$2/build102/bin; echo "### $L $T wide=$3 $(t)"
  docker run -d --name ncl --network host --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --ulimit core=0 --memory=48g \
    -e GGML_CUDA_VERIFY_FOLDS_WIDE=$3 -e HIP_VISIBLE_DEVICES=0,1 -e ROCR_VISIBLE_DEVICES=0,1 -e GGML_CUDA_AR_SPIN_TIMEOUT_MS=20000 -e LD_LIBRARY_PATH=$B:/opt/rocm/lib -v $HOME:/pwd -w /pwd --entrypoint $B/llama-server $IMG \
    --host 127.0.0.1 --port 8099 -ngl 99 -sm tensor -np 4 -fa on -fit off -c $5 -kvu -ctk q8_0 -ctv q8_0 -ub 2048 -b 4096 -cram 10240 --jinja --reasoning-effort low \
    -m $N/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --spec-type draft-mtp -md $N/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf -ngld 99 -ctkd q8_0 -ctvd q8_0 --spec-draft-n-max $6 > /dev/null
  for k in $(seq 600); do curl -sf localhost:8099/health > /dev/null && break; docker ps -q -f name=^ncl$ | grep -q . || break; sleep 1; done
  python3 -I $4 /tmp/npw.marks 2>&1 | tail -6 | sed 's/^/   /'
  docker stop -t 120 ncl > /dev/null; docker logs ncl > wf707-$L-$T.srv.log 2>&1; docker rm -f ncl > /dev/null
  echo "   faults $(grep -cE 'Memory access fault|ROCm error|GGML_ASSERT|GGML_ABORT|out of memory' wf707-$L-$T.srv.log)"; }
arm a1 s707 1 npw.py 131072 3; arm a2 s707w 1 npw.py 131072 3; arm a3 s707w 1 npw.py 131072 3; arm a4 s707 1 npw.py 131072 3
arm off s707w 0 npw.py 131072 3
arm m5 s707 1 npw.py 131072 5; arm m5 s707w 1 npw.py 131072 5
arm deep s707 1 npdeep.py 393216 3; arm deep s707w 1 npdeep.py 393216 3
echo "### wf707 DONE $(t)"
