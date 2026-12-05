#!/bin/sh
# ink5k.sh (inside the container): KLD of BIN arms vs the base build (Inkling IQ4_XS, F16 KV, 16K x 2). Args: NAME=ENV1,ENV2 ("-" = none)
BASE=${BASE:-/pwd/w1100/cl400/build102/bin}; B=${BIN:-/pwd/w1100/ink4/build102/bin}
F="-m /pwd/models/inkling2-mini/Inkling-2-Mini-UD-IQ4_XS.gguf -f /pwd/Downloads/wikitext-2-raw/wiki.test.raw -c 16384 --chunks 2 -b 2048 -ub 2048 -ngl 99 -fa on"
LD_LIBRARY_PATH=$BASE:/opt/rocm/lib $BASE/llama-perplexity $F --kl-divergence-base /tmp/base.kld > /tmp/a.log 2>&1
echo "base: $(grep -E "Final estimate" /tmp/a.log | sed "s/.*Final/Final/")"
for arm in "$@"; do
  n=${arm%%=*}; e=$(echo "${arm#*=}" | tr "," " "); [ "$e" = "-" ] && e=""
  env $e LD_LIBRARY_PATH=$B:/opt/rocm/lib $B/llama-perplexity $F --kl-divergence-base /tmp/base.kld --kl-divergence > /pwd/w1100/ink5k-$n.log 2>&1
  echo "$n: $(grep -E "Mean +KLD|Same top" /pwd/w1100/ink5k-$n.log | tr -s " " | tr "\n" " ") $(grep -cE "error|Memory access" /pwd/w1100/ink5k-$n.log) err"
done
