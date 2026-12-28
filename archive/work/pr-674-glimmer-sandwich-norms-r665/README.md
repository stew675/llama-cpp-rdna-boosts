Thanks for folding the gemma4 norm fusions from #402. This is the same idea for Muse Glimmer's sandwich norms.

**What happens.** Glimmer's post-attention and post-FFN norms (`RMS_NORM MUL ADD`) are each followed by the next input norm (`RMS_NORM MUL`), whose output feeds a quantized GEMV. Today that takes two launches: the fused `RMS_NORM MUL ADD`, then `rms_norm_q8_1_f32`.

**The patch** adds `rms_norm_post_pre_f32`, which does both in one launch for up to 8 rows (decode and verify widths). Each half repeats the code of the launch it replaces, in the same column order.
- The matcher runs inside the existing `RMS_NORM MUL ADD` arm. It only fires when the second norm has a quantized GEMV consumer.
- `GGML_CUDA_FUSE_NORM_PP`: unset = on for RDNA3_0 and RDNA4, `0` = off, `1` = every architecture.
- `GGML_CUDA_FUSE_NORM_PP_CENSUS=1` logs each fused or refused chain once.

**Measured on stock r665 vs r665 + this patch:** Muse-Glimmer-1.5-30B UD-Q4_K_XL, one R9700, `llama-bench -p 0 -n 128 -fa 1 -r 5`, in the order stock, patch, patch, stock:

| | run 1 | run 2 |
|---|---|---|
| r665 | 36.34 t/s | 36.47 t/s |
| + patch | 37.15 t/s | 37.18 t/s |

On gfx1100 an earlier version of our tree gained +1.4 to +2.3 %. I haven't repeated that on r665.

**Purity: bit-identical in our checks.** The `llama-perplexity --kl-divergence-base` logits files (2 chunks of 512 tokens) have the same sha256 for stock and patched builds, at `-ub 1` and at `-ub 8`.

**Checks**
- `RMS_NORM` 121/121 and `MUL_MAT` 3796/3796 on gfx1201.
- The census shows 103 fused chains in single-token decode.
- On our own tree, Qwen4-35B-A3B, gemma-4-26B and Qwen3.8-Flash-Next never matched, and their output was unchanged.

**Worth knowing:** it is a fair amount of code for 2 %, so I'd understand if you'd rather leave it out. The matcher also assumes that no earlier fusion arm takes the second norm. A comment at that spot lists the arms I checked.

Diff: 3 files, +206. Logs are in `logs/`. Nothing urgent on our side.
