#!/bin/bash
# ink4b.sh "TAG:BINDIR[:ENV] ..." : Inkling-2-Mini llama-bench on one R9700 (GPU1), IQ4_XS + Q8_K_XL, pp2048 / tg128 at depth 0 / 16K / 32K
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }
for a in $ARMS; do IFS=: read tag B XE <<< "$a"; XE=${XE//+/ }
  for m in ${MODS:-Inkling-2-Mini-UD-IQ4_XS Inkling-2-Mini-UD-Q8_K_XL}; do
    echo "=== $tag $m $XE $(t)"
    docker run --rm --name ink4b --network host --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --memory=40g \
      -e ROCR_VISIBLE_DEVICES=${G:-1} -e HIP_VISIBLE_DEVICES=0 -e LD_LIBRARY_PATH=$B:/opt/rocm/lib $XE -v $HOME:/pwd -w /pwd \
      --entrypoint $B/llama-bench rocm/dev-ubuntu-24.04:10.2.0-full -m /pwd/models/inkling2-mini/$m.gguf -ngl 99 -fa 1 $BX -ub 2048 -b 2048 \
      -p 2048 -n 128 -d 0,16384,32768 -r ${R:-2} 2>&1 | grep -E "^\| .*(pp|tg)[0-9]" | sed -E "s/ +/ /g"
  done
done
echo "### ink4b DONE $(t)"
