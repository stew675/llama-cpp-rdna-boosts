# BETA-TESTING: `beta/graph-width-slots`

About 15 minutes plus the build.  You need a model with an MTP head (or any draft setup with `--spec-draft-n-max`
>= 2) on one GPU.  Send back the block in §4.

## 1. Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp "$LLAMA" && cd "$LLAMA"
git checkout 8e821c729
bash "$DELIVERY/scripts/apply-all.sh" --include-beta .     # applied tree cdbacd92c5c02d85fb8801de40c218d109317389
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=<arch> -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

To test this patch alone, `git am` it on the r513 tip: tree `209477bb9ba264d2f53f8ef8d29a65174dc19773`.

## 2. Same text, on and off

Start your usual MTP server twice, with `LLAMA_GRAPH_WIDTH_SLOTS=0` and without it, and send each the same greedy
request (two rounds; the first warms up):

```bash
ARM=on    # or off, for the server started with LLAMA_GRAPH_WIDTH_SLOTS=0
curl -s localhost:8080/completion -d '{"prompt":"Write a long story about a lighthouse keeper.","n_predict":1500,"temperature":0,"seed":42}' \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["timings"]["predicted_per_second"]); open(sys.argv[1],"w").write(r["content"])' /tmp/slots-$ARM.txt
```

`cmp /tmp/slots-on.txt /tmp/slots-off.txt` must be silent.  Report the second-round `predicted_per_second` of both arms.

## 3. VRAM

Report the VRAM in use (e.g. `rocm-smi --showmeminfo vram`) after the second round, on and off.

## 4. Report

```
GPU / arch / ROCm, model + draft setup:
1. applied tree:
2. text identical (yes/no); t/s off / on:
3. VRAM off / on:
anything odd:
```
