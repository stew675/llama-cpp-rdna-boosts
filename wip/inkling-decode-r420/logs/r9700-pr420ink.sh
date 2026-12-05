#!/bin/bash
# pr420ink.sh: this PR (0001-0005, tree 8fa329ef50) on one R9700: stock r420 vs r420 + series
t() { TZ=America/Los_Angeles date "+%-I:%M %p"; }; cd ~/w1100
grep -q . inkpr420/build102/bin/llama-server || { echo BUILD MISSING; exit 1; }
S=/pwd/w1100/r420/build102/bin; P=/pwd/w1100/inkpr420/build102/bin
echo "### pr420ink $(t)"
echo "== mturn hashes, stock then series"
MODELS="l1 g26 qad ink" ./mtq2.sh $S 1 2>&1 | grep -v "unary operator" | sed "s/ DIFF\| MATCH//"
MODELS="l1 g26 qad ink" ./mtq2.sh $P 1 2>&1 | grep -v "unary operator" | sed "s/ DIFF\| MATCH//"
echo "== Inkling KLD series vs stock $(t)"
docker run --rm --name v3g --network host --device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --memory=40g \
  -e ROCR_VISIBLE_DEVICES=1 -e HIP_VISIBLE_DEVICES=0 -e BASE=$S -e BIN=$P -v $HOME:/pwd -w /pwd --entrypoint sh rocm/dev-ubuntu-24.04:10.2.0-full /pwd/w1100/ink5k.sh series=- 2>&1 | grep -E "Mean KLD|Same top|err" | tail -3
echo "== llama-bench ABBA, IQ4_XS + Q8_K_XL $(t)"
ARMS="stock:$S series:$P series:$P stock:$S" R=3 ./ink4b.sh
echo "### pr420ink DONE $(t)"
