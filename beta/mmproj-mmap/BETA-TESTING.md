# BETA-TESTING: `beta/mmproj-mmap`

About 10 minutes plus the build.  You need a vision model with an mmproj file, run with the projector on the CPU
(`--no-mmproj-offload`), and one image.  Send back the block in §4.

## 1. Apply and build

```bash
git clone https://github.com/ggml-org/llama.cpp "$LLAMA" && cd "$LLAMA"
git checkout 8e821c729
bash "$DELIVERY/scripts/apply-all.sh" --include-beta .     # applied tree 30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=<arch> -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

To test this patch alone, `git am` it on the r513 tip: tree `e3712d6a2ea9eeb434d63b0ae3a5f22d4d743871`.

## 2. Same output, mapped and read

Start your usual server with `--mmproj <file> --no-mmproj-offload`, once as is and once with `MTMD_MMAP=0`.  Send
each the same greedy request with one image (`temperature 0`, `top_k 1`, `cache_prompt false`, ~48 tokens).  The
replies must be identical.

## 3. Memory

After the image request, read the server's `RssAnon` and `RssFile` (`grep -E 'RssAnon|RssFile' /proc/<pid>/status`).
Expect `RssAnon` lower by about the mmproj file's size with the mapping on, and `RssFile` higher by the same amount.

## 4. Report

```
GPU / arch / ROCm, OS, model + mmproj (type, size):
1. applied tree:
2. replies identical (yes/no):
3. RssAnon / RssFile, mapped vs MTMD_MMAP=0:
anything odd:
```
