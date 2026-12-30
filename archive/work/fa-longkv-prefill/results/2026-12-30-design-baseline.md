# 2026-12-30 — design-phase baseline measurements (radix, 1× R9700)

Model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`
ROCm: `~/llama.cpp/build-rocm` (r697, `1dce914f4`), `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`.
Vulkan: `~/vanilla/llama.cpp/build-vulkan` (upstream `96585a55b`), `GGML_VK_VISIBLE_DEVICES=1`.
All runs sequential on an otherwise idle box.  Logs/profiles under `~/.cache/fa-longkv/` on `radix`.

## End-to-end llama-bench

```bash
llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  -d 0,16384,65536 -p 512,8192 -n 128 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 1
```

| point | ROCm r697 | Vulkan | delta |
|---|---:|---:|---:|
| pp512 @ d0 | 5304.20 | 5733.25 | -7.48 % |
| pp8192 @ d0 | 5476.02 | 6142.36 | -10.85 % |
| tg128 @ d0 | 151.36 | 176.21 | -14.10 % |
| pp512 @ d16384 | 2886.87 | 3868.35 | -25.37 % |
| pp8192 @ d16384 | 3096.42 | 4423.03 | -30.00 % |
| tg128 @ d16384 | 137.49 | 153.84 | -10.63 % |
| pp512 @ d65536 | 1245.94 | 2385.79 | -47.78 % |
| pp8192 @ d65536 | 1318.71 | 2486.71 | -47.02 % |
| tg128 @ d65536 | 119.47 | 127.60 | -6.37 % |

## Native q8_0 prefill read (exact) — Gemma4

`GGML_CUDA_FA_STAGE_MAX_MB=1` forces `use_native_K/V` (KLD vs default base: Mean KLD -0.000000,
Same top p 100.000 %):

| point | staged F16 (default) | native q8_0 | gain |
|---|---:|---:|---:|
| pp512 @ d16384 | 2884.12 | 3109.99 | +7.83 % |
| pp2048 @ d16384 | 3408.26 | 3679.37 | +7.95 % |
| pp512 @ d65536 | 1246.70 | 1398.30 | +12.16 % |
| pp2048 @ d65536 | 1371.97 | 1557.26 | +13.51 % |

## d0 toggles (p512/p8192/n128/r1)

| arm | pp512 | pp8192 | tg128 |
|---|---:|---:|---:|
| Vulkan default | 5733.25 | 6142.36 | 176.21 |
| Vulkan `GGML_VK_DISABLE_FUSION=1` | 4839.60 | 5302.92 | 147.60 |
| Vulkan `GGML_VK_DISABLE_CODEGEN=1` | 5427.44 | 6014.47 | 166.80 |
| Vulkan `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` | 5781.66 | 6153.68 | 163.96 |
| Vulkan `GGML_VK_DISABLE_STREAM_K=1` | 5783.78 | 6065.96 | 175.08 |
| Vulkan `GGML_VK_DISABLE_GRAPHS=1` | 5904.72 | 6131.24 | 175.85 |
| ROCm r697 default | 5304.20 | 5476.02 | 151.36 |
| ROCm `GGML_CUDA_DISABLE_FUSION=1` | 4495.93 | 4619.72 | 95.05 |
| ROCm `GGML_CUDA_DISABLE_GRAPHS=1` | 5305.01 | 5460.58 | 144.98 |

## Numeric checks

Prompt: `/home/stew675/llama-cpp-rdna-boosts/prompts/fa-family-switch-gemma4-26B-A4B.txt`.

- `llama-perplexity -c 1024 --chunks 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -t 8 -ub 2048 -b 2048`:
  ROCm base PPL 2.3481; Vulkan default PPL 2.4269; Vulkan fusion-off PPL 2.5089.
- Vulkan default vs ROCm base: Mean KLD 0.010847, same top p 98.043 %.
- Vulkan fusion-off vs Vulkan base: Mean KLD 0.012684, same top p 97.065 %.
- Vulkan codegen-off vs Vulkan base: Mean KLD 0.013473, same top p 97.847 %.
- Vulkan graphopt-off vs Vulkan base: Mean KLD -0.000001, same top p 100.000 %.
- CPU reference (256-token chunk, ctx 256): ROCm KLD 0.024115 / 95.276 %; Vulkan default 0.019723 /
  94.488 %; Vulkan fusion-off 0.024520 / 93.701 %.
- `test-fusion --model <model> --device Vulkan0` (no baseline): fusion labels/counts in DESIGN §2.3;
  fused-vs-unfused NMSE 2.09e-2 decode / 4.55e-2 prefill.

## Kernel profiles (rocprofv3 --kernel-trace --output-format csv)

- `prof-pp512` (`-d 0 -p 512 -n 0 -r 1 --no-warmup`): 120.6 ms kernel sum (real pass 512/5304 = 96.5 ms
  — profile inflation on small kernels; use counts/relative shares cautiously).
- `prof-decode` (`-p 0 -n 16 -r 1 --no-warmup`): 102.9 ms / 16 = 6.43 ms/token (real 6.60 ms/token).
- `prof-pp512-d16k` (`-d 16384 -p 512 -n 0`): 3612.0 ms kernel time; head-512 FA 1270.0 ms (35.2 %),
  head-256 FA 208.6 ms (5.8 %), Q4_0 `mul_mat_q` 1278.7 ms (35.4 %), `mul_mat_scale_id` 198.4 ms (5.5 %),
  `moe_weighted_reduction` 69.6 ms (1.9 %), etc.

## Op-level spot checks

- `test-backend-ops perf -o MUL_MAT -p 'type_a=q4_0,type_b=f32,m=4096,n=512,k=14336'`:
  ROCm 95.92 TFLOPS vs Vulkan 82.17 TFLOPS.
