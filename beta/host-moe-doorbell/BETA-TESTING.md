# BETA-TESTING: `beta/host-moe-doorbell`

> **Steps 5, 5b and 6 are new in the r473 cut and have not been run as written** (the measurements behind them used
> the dev scripts named in the README).  Report anything that doesn't work as described.

Run the steps **in order**, one GPU job at a time.  You need a MoE model you can run with `-ncmoe N` (experts in
RAM) on one AMD GPU.  Expect about 45 minutes plus the build.  Send back the block in §7.

```bash
DELIVERY=~/llama-cpp-rdna-boosts          # this repo
LLAMA=~/llama.cpp                          # the checkout you apply to
BIN=$LLAMA/build/bin
MODEL=/path/to/a/moe-model.gguf            # e.g. Qwen3.6-35B-A3B Q4_K_*, or a larger MoE
NC=20                                      # -ncmoe value: enough host layers that the model fits
NEXP=128                                   # experts per layer (gguf: <arch>.expert_count)
L=48                                       # layer count (gguf: <arch>.block_count)
ARCH=gfx1201                               # your GPU arch
```

`GGML_CUDA_HOST_MOE=1` now sets its companion variables itself (README, *Variables*).  The log shows them in one
`host-moe: defaults set (unset by the user): ...` line.  Don't export `MOE_EXPERT_CACHE_MIB` and friends by hand
unless a step says so.  **Do export `ROCBLAS_USE_HIPBLASLT=0`** for every step (recommended for this path, not a
default since the r509 cut; README, *Variables*), so your numbers compare with the reference box's.

## 0. Does the doorbell work on this box? (2 min, no llama.cpp needed)

```bash
hipcc -O2 --offload-arch=$ARCH -o /tmp/doorbell_test $DELIVERY/beta/host-moe-doorbell/doorbell_test.hip
/tmp/doorbell_test            # 108 round trips inside one replayed HIP graph, 200 reps
```

It must print `OK: ...` (reference box: ~9.4 µs per round trip).  A `FAIL` line or a hang means coherent host
memory or system-scope atomics don't work here: stop and report that line.

## 1. Apply

```bash
git clone https://github.com/ggml-org/llama.cpp "$LLAMA" && cd "$LLAMA"
git checkout 8e821c729
bash "$DELIVERY/scripts/apply-all.sh" --include-beta .
```

It must report **applied tree `cdbacd92c5c02d85fb8801de40c218d109317389`** (r473 + all seven candidates).  If the tree
is different, stop and report it.  To test this candidate alone, `git am` its two files on the r513 tip instead:
tree `1b25b59a14c633541547b9ca8eefbd2422d83867`.

## 2. Build (all targets)

```bash
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=$ARCH -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## 3. Switch off = r513 (purity)

Same-seed greedy text in **your usual config** must equal an r513 build's, with the switch unset:

```bash
GGML_CUDA_HOST_MOE=0 $BIN/llama-cli -m $MODEL -ngl 99 -ncmoe $NC -c 4096 \
  -p "The history of lighthouses begins" -n 64 --seed 42 --temp 0 --single-turn --no-display-prompt 2>/dev/null \
  | grep -v "t/s\|Loading\|Exiting\|^build " | sha256sum
```

The `--include-beta` tree also carries `../fused-glu-q8-sum/` (changes 1-token decode numerics when the expert down
weights are Q4_0/Q5_0-family) and `../qsa-verify-fused/` (qwen4exp's sparse decode arm only).  Compare with a model
that neither touches (A3B Q4_K_S, for example), or against this candidate alone (tree in §1).

## 4. Doorbell speed A/B (experts in RAM, no placement)

```bash
CPUX="MOE_EXPERT_CACHE_MIB=0 MOE_HOST_POOL_MIB=0 LLAMA_TENSOR_HOST_BUFT=0 GGML_OP_OFFLOAD_MIN_BATCH=512"
for sw in 0 1 0 1; do X=; [ $sw = 0 ] && X=$CPUX; env $X GGML_CUDA_HOST_MOE=$sw GGML_CUDA_HOST_MOE_STATS=1 $BIN/llama-completion \
  -m $MODEL -ngl 99 -ncmoe $NC -nr --no-host -c 4096 -p "The history of lighthouses begins" -n 128 \
  --seed 42 --temp 0 -no-cnv 2>&1 | grep -E "defaults set|eval time|host-moe:"; done
```

(`CPUX` goes only to the switch-off runs, which get no defaults; the switch-on runs set it themselves.)  The switch-on runs print the defaults line and, at
exit, `host-moe: N round trips, ...`.  **No such line means nothing qualified.**  Report decode t/s (the `eval time`
line, not `prompt eval`) for all four runs.  Reference box: A3B 68 -> 77.  Discard a first run after loading
another model (cold page cache).

## 5. Placement (dynamic, the configuration the agentic numbers come from)

A map that lists every expert in index order is a valid start; dynamic placement learns from there:

```bash
MAP=/var/tmp/hm-map.resident
for l in $(seq 0 $((L-1))); do echo "$l $(seq -s' ' 0 $((NEXP-1)))"; done > $MAP   # lines for GPU layers are ignored
export GGML_CUDA_HOST_MOE=1 GGML_CUDA_HOST_MOE_RESIDENT=$MAP GGML_CUDA_HOST_MOE_RESIDENT_SAVE=$MAP \
       GPU_PINNED_MIN_XFER_SIZE=4096 GGML_CUDA_HOST_MOE_STATS=1
```

Raise `-ncmoe` to (nearly) all layers, since placement fills the VRAM that is left (reference QFN: 48 of 48), and add
`--no-host --no-repack` (the defaults cannot set server flags).  Run your server as usual for a real session, then
report:

* the `hm_place: N expert banks, k of M experts each in VRAM ...` line and the `defaults set` line;
* the `ADAPT_LOG` lines (windowed VRAM hit rate), first and last;
* decode t/s against step 4's switch-on number, and prompt-read t/s at a few sizes;
* free VRAM after start (`GGML_CUDA_HOST_MOE_FREE_GIB`, default 2.15: raise it if a long session runs out).

## 5b. KLD (placement itself is exact)

Placing **all** experts of some host layers must give exactly the run where those layers sit on the GPU.  This
fork's `-ncmoe N` keeps the experts of the **last** N layers on the CPU (check the load log).  With L layers:

```bash
F=$DELIVERY/prompts/prose-rdna-boosts.txt
M=4                                        # extra host layers to place fully
A="-m $MODEL -ngl 99 -nr --no-host -f $F -c 512 -b 4 -ub 4 --chunks 8"
FULL=/var/tmp/hm-full.resident
for l in $(seq $((L-NC-M)) $((L-NC-1))); do echo "$l $(seq -s' ' 0 $((NEXP-1)))"; done > $FULL
# reference: -ncmoe NC, doorbell, nothing placed
GGML_CUDA_HOST_MOE=1 $BIN/llama-perplexity $A -ncmoe $NC --kl-divergence-base /var/tmp/hm-base.bin > /dev/null 2>&1
# -ncmoe NC+M with those M layers placed whole (needs VRAM for them; FREE_GIB low enough): must be 0.000000
GGML_CUDA_HOST_MOE=1 GGML_CUDA_HOST_MOE_RESIDENT=$FULL GGML_CUDA_HOST_MOE_ADAPT=0 GPU_PINNED_MIN_XFER_SIZE=4096 \
  $BIN/llama-perplexity $A -ncmoe $((NC+M)) --kl-divergence-base /var/tmp/hm-base.bin --kl-divergence \
  2>&1 | grep -E "place|Mean    KLD|Same top"
```

Pass: the place line shows all `NEXP` experts of `M` banks, and mean KLD is 0.000000.  Partial placement (step 5's
map) against the same base sits in the CPU/GPU rounding band (reference box ~0.005); report it too.

## 6. Defaults = explicit (the gate this cut still owes)

Repeat 5b's placed run once more with every companion variable exported explicitly (`MAX_TOK=511`,
`GGML_OP_OFFLOAD_MIN_BATCH=512`, `GGML_SCHED_STAGE=0`, `DEFER_WAIT=1`, `POLL1=1`, `LLAMA_SHEXP_IN_WAIT=511`,
the three `CPUX` ones).  The KLD and the "Same top" must equal the defaults run.  Set `ROCBLAS_USE_HIPBLASLT=0` in
**both** runs (recommended for this path, no longer a default; see the README's variable table).

## 7. Report

```
GPU / arch / ROCm:
CPU (cores/threads), RAM:
model + -ncmoe:
0. doorbell_test line:
1. applied tree:
3. purity hash (r513 / switch off):
4. decode t/s off,on,off,on + the host-moe: stats line:
5. place line, defaults line, first/last ADAPT_LOG hit rate, decode + read t/s, free VRAM:
5b. full-layer KLD (must be 0) / partial-map KLD:
6. explicit = defaults (yes/no):
anything odd (aborts, "host-moe" errors, hangs):
```
