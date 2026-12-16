# BETA-TESTING — `beta/qsa-verify-fused`

About 30 minutes plus the build.  Needs a qwen4exp model with the QSA indexer (Qwen3.8-Flash-Next) and its MTP
draft head.  Send back the block in §4.

```bash
DELIVERY=~/llama-cpp-rdna-boosts          # this repo
LLAMA=~/llama.cpp                          # the checkout you apply to
BIN=$LLAMA/build/bin
MODEL=/path/to/Qwen3.8-Flash-Next.gguf
DRAFT=/path/to/mtp-Qwen3.8-Flash-Next.gguf # the MTP draft head
NC=32                                      # -ncmoe: what fits your card (1x 32 GiB R9700: 32)
```

## 1. Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp "$LLAMA" && cd "$LLAMA"
git checkout 8e821c729
bash "$DELIVERY/scripts/apply-all.sh" --include-beta .     # applied tree 30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=<arch> -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

## 2. Exactness (KLD), verify width 4, sparse decode arm

`--kv-attendance-pool on` is what puts decode on the QSA sparse arm; `-c 8192` makes the context deeper than the
indexer's top-k so the score matters; `-ub 4` is an MTP verify batch.

```bash
F=$DELIVERY/prompts/kld-corpus-35b-in-domain.txt     # ~23K tokens: enough for one 8192 chunk
A="-m $MODEL -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ncmoe $NC -nr --kv-attendance-pool on -f $F -c 8192 -b 4 -ub 4 --chunks 1"
kld() { $BIN/llama-perplexity $A --kl-divergence-base /var/tmp/qsa-$1.bin "${@:2}" 2>&1 | grep -E "Mean    KLD|Maximum KLD|Same top"; }

# (a) the warp-row kernel against the 256-thread kernel: must be 0
GGML_CUDA_QSA_SCORE_WARP=0 kld warp0 > /dev/null
kld warp0 --kl-divergence
# (b) the derived cache on vs off: must be 0
GGML_CUDA_QSA_INDEXER_CACHE=0 kld nocache > /dev/null
kld nocache --kl-divergence
# (c) against the per-op chain this replaces (expected small, not 0: see README)
GGML_CUDA_QSA_INDEXER_SCORE=0 kld chain > /dev/null
kld chain --kl-divergence
```

Pass: (a) and (b) mean KLD 0.000000 (a max around 1e-4 is the run-to-run floor); (c) small, not 0 (reference box:
0.000015 in this config, 0.0018 in a CPU-expert config; README "Measured").  Each arm takes ~2.5 min on the reference box.

## 3. Decode speed at depth (MTP on, pool on)

```bash
P=/var/tmp/qsa-prompt.txt
cat $LLAMA/src/*.cpp $LLAMA/ggml/src/ggml-cuda/*.cu | head -c 330000 > $P     # ~96K tokens of code
run() {   # $1 = label, env before the call
  $BIN/llama-server -m $MODEL -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ncmoe $NC -c 131072 -np 1 --kv-attendance-pool on \
    --model-draft $DRAFT -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --port 8099 > /var/tmp/qsa-$1.log 2>&1 &
  until curl -sf localhost:8099/health > /dev/null; do sleep 2; done
  jq -Rs '{prompt: ., n_predict: 1, cache_prompt: true}' $P | curl -s localhost:8099/completion -d @- > /dev/null
  jq -Rs '{prompt: ., n_predict: 2048, ignore_eos: true, cache_prompt: true, temperature: 0}' $P \
    | curl -s localhost:8099/completion -d @- | jq -r --arg l $1 '"\($l): decode \(.timings.predicted_per_second) t/s"'
  kill %1; wait
}
GGML_CUDA_QSA_INDEXER_SCORE=0 run chain
run fused
```

Report both lines.  On the reference box this config is bound elsewhere (~170 ms per verify step) and the two
lines are within run-to-run noise; in a CPU-expert config the fused arm was +9 % at 96K (README "Measured").

## 4. Report

```
GPU / arch / ROCm:
model, draft, -ncmoe:
1. applied tree:
2. (a) / (b) / (c) mean KLD, max, same top:
3. decode chain / fused (t/s):
anything odd:
```
