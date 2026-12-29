# Qwen3.8-Flash-Next GSQ-RCO-IQ3_XXS — QSA3 A/B on halo (gfx1151, RDNA3_5)

Date: 2026-12-29.  Box: `halo` (gfx1151, 123 GiB unified, ROCm 10.2), r690 build `62296b893`.
Model: `/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
(`qwen4exp`, 48 blocks, 24 q heads / 2 KV = GQA 12, head 256, 512 experts / 10 used, BF16 router,
70.62 GiB reported; `per_layer_token_embd.*=CPU` as in the pack's runme).

Command (one fresh process per arm, sequential, `-r 1`):

```
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 \
  [GGML_CUDA_QSA3=0] ~/llama.cpp/build-rocm/bin/llama-bench \
  -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -ngl 99 -ot "per_layer_token_embd.*=CPU" -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 2048 -p 4096 -n 0 -r 1 -o md
```

| arm | pp4096 (t/s) |
|---|---:|
| default on gfx1151 (QSA3 on) | 791.07 / 794.59 |
| `GGML_CUDA_QSA3=0` | 682.72 / 699.86 |

Delta: **+16.0 % / +13.5 %** with QSA3 on (already the gfx1151 default; this is the GQA-12
coverage check for the RDNA3_0 flip, not a gfx1100 measurement).  The gfx1100 arm of this
model is owed: the pack is 70.62 GiB and `fingon` has 64 GiB host RAM, so it needs a host-pool
streaming shape or a larger box.
