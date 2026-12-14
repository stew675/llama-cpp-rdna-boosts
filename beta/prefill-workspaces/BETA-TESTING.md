# BETA-TESTING: `beta/prefill-workspaces`

About 15 minutes plus the build.  You need a qwen4exp model (QSA3 attention, e.g. Qwen3.8-Flash-Next) and a context
of 64K or more.  Send back the block in §4.

## 1. Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp "$LLAMA" && cd "$LLAMA"
git checkout 8e821c729
bash "$DELIVERY/scripts/apply-all.sh" --include-beta .     # applied tree 30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=<arch> -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

To test this patch alone, `git am` it on the r513 tip: tree `915b917b56ede252a604c496decb6389feda9230`.

## 2. Same output, on and off

Run your usual server with and without `GGML_CUDA_QSA3_WS=0`.  Send each a greedy request whose prompt is a long
document (tens of thousands of tokens), then a second, longer one.  The replies must be identical.  The log shows
`QSA3 workspace sized for N cells` when the workspace is on.

## 3. VRAM

Sample VRAM in use once a second during both requests (`rocm-smi --showmeminfo vram`) and report the peak of each
arm.  Expect a lower peak with the workspace on, and no `OOM`/pool-flush warnings.

## 4. Report

```
GPU / arch / ROCm, model, -c, KV type:
1. applied tree:
2. replies identical (yes/no):
3. VRAM peak off / on; any OOM or flush lines:
anything odd:
```
