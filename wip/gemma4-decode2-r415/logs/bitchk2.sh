#!/bin/bash
# bitchk.sh [extra env]: gemma depth2 (n=60 and n=650) with GGML_CUDA_BITCHK=1, graphs off; prints the BITCHK lines.
D0="docker run --rm --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
B=${B:-/pwd/w1100/pr381/build101/bin}; m=${M:-gemma-4-26B-A4B-it-MXFP4_MOE.gguf}
docker rm -f hub >/dev/null 2>&1
$D0 -d --name hub --network host -e GGML_CUDA_BITCHK=1 -e GGML_CUDA_DISABLE_GRAPHS=1 $1 -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-server rocm/dev-ubuntu-24.04:10.1.0-full -m /pwd/Downloads/$m -ngl 99 -fa on -c 32768 -np 1 $2 --port 8094 --host 127.0.0.1 >/dev/null
for i in $(seq 1 300); do curl -sf localhost:8094/health >/dev/null && break; sleep 2; done
for n in 60 650; do echo "bitchk $(python3 ~/w1100/depth2.py 8094 bitchk-$n $n)"; done
docker logs hub 2>&1 | grep BITCHK | tail -40; docker rm -f hub >/dev/null
