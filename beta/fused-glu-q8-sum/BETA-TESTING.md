# BETA-TESTING — `beta/fused-glu-q8-sum`

About 10 minutes plus the build.  Send back the block in §3.

```bash
DELIVERY=~/llama-cpp-rdna-boosts          # this repo
LLAMA=~/llama.cpp                          # the checkout you apply to
BIN=$LLAMA/build/bin
MODEL=/path/to/moe.gguf                    # an MoE whose ffn_down is Q5_0/Q4_0 in some layers (gguf-dump shows it)
```

## 1. Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp "$LLAMA" && cd "$LLAMA"
git checkout 8e821c729
bash "$DELIVERY/scripts/apply-all.sh" --include-beta .     # applied tree 30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=<arch> -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

`--include-beta` also applies the five other candidates (all touch other files; the doorbell is off by default).
To test this patch alone, `git am` it on the r513 tip instead: tree `bc08fe83aad50d28c2f60ef013721ea7d110ad08`.

## 2. KLD, fused vs unfused, at width 1

```bash
F=$DELIVERY/prompts/prose-rdna-boosts.txt
# CPU-expert config: in the fork's default arena config (no env below) an unpatched build also reads ~0 on QFN, so it shows nothing
export MOE_EXPERT_CACHE_MIB=0 MOE_HOST_POOL_MIB=0 LLAMA_TENSOR_HOST_BUFT=0 GGML_OP_OFFLOAD_MIN_BATCH=512
A="-m $MODEL -ngl 99 -ncmoe $NC -nr --no-host -f $F -c 512 -b 1 -ub 1 --chunks 2"   # NC: what fits (QFN: 32)
GGML_CUDA_MOE_GLU_Q8=0 $BIN/llama-perplexity $A --kl-divergence-base /var/tmp/glu-base.bin > /dev/null 2>&1
$BIN/llama-perplexity $A --kl-divergence-base /var/tmp/glu-base.bin --kl-divergence \
  2>&1 | grep -E "Mean    KLD|Maximum KLD|Same top"
```

Pass: mean KLD 0.000000 (a max around 1e-4 is fine).  On the reference box, exactly this command (Qwen3.8-Flash-Next
UD-IQ4_XS, `NC=32`, 2026-12-04): pure r419 **0.014080** (max 0.317, same top 94.1%), this build **0.000000** (max
0.00005, 100%).  A model whose down weights are all K/IQ types gives ~0 on both builds (not
affected; still worth reporting).

## 3. Report

```
GPU / arch / ROCm:
model (+ -ncmoe), down types:
1. applied tree:
2. mean KLD / max / same top (this build; pure r513 too if you ran it):
anything odd:
```
