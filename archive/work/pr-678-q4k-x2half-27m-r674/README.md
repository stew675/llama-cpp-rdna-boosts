Thanks for `mul_mat_vec_q_ksplit_x2_half`, it has been a clear win on our 7900 XTX. This small follow-up lets it run on somewhat smaller matrices.

**The change.** `mmvq_use_x2_half` currently needs at least 48M weights. The attention projections of Muse Glimmer 1.5 30B (6656 x 4096 and 4096 x 6656, 27.3M weights) fall below that and stay on `mul_mat_vec_q_ksplit_wide`. The patch lowers the limit to 27M for this kernel only. `mmvq_q4k_wide_large` and its other users are unchanged.

One commit on stock r674 (release `v20-9c6a37dab-r674`, tree `3a418d240bc8`; applied tree `9071173eb071`), +3/-2 including the comment.

**Decode.** r674, 7900 XTX, Linux, ROCm 10.1. Muse-Glimmer-1.5-30B UD-Q4_K_XL with the DFlash-2 drafter (Q4_K_M), n-max 7, probabilistic sampling, q8_0 KV. Six fixed replies of 400 tokens, ms per token, run in the order stock, patch, patch, stock:

| | run 1 | run 2 |
|---|---|---|
| r674 | 10.589 | 10.634 |
| + patch | 10.474 | 10.472 |

**Per kernel.** Time per matrix multiply in µs, repacking included, mean of two runs that agreed within 0.3 µs. The weights cycle through more than 256 MB, so they don't sit in the 96 MB cache.

| K x rows | weights | 8 tokens | | 7 tokens | |
|---|---|---|---|---|---|
| 4096 x 4096 | 16.8M | 24.2 -> 25.3 | +4 % | 23.2 -> 24.7 | +6 % |
| 5120 x 5120 | 26.2M | 34.0 -> 33.5 | -1 % | 31.2 -> 32.2 | +3 % |
| **6656 x 4096** | 27.3M | 37.1 -> 35.9 | -3 % | 33.7 -> 33.6 | 0 % |
| **4096 x 6656** | 27.3M | 34.8 -> 32.3 | -7 % | 32.1 -> 31.5 | -2 % |
| **6144 x 6144** | 37.7M | 45.8 -> 40.8 | -11 % | 41.5 -> 39.8 | -4 % |
| **8192 x 5120** | 41.9M | 51.1 -> 50.3 | -2 % | 46.6 -> 49.1 | **+6 %** |

Bold rows are the ones the patch moves to the x2_half kernel. The first two rows show why the limit isn't lower.

**Checks**
- The text and the accepted/drafted counts of all six replies are identical between stock and patched.
- `test-logits-width-probe` (q8_0 KV, 256 and 4096 tokens) passes, with the same hashes as stock at every width from 1 to 8.
- `test-backend-ops -o MUL_MAT`: 3796/3796 on gfx1100.
- In a kernel trace of one reply, the x2_half launches go from 13746 to 26860, and none of the 8-token Q4_K launches of the `wide` kernel are left.

**Worth knowing**
- 8192 x 5120 gets slower at 7 tokens. I don't know of a model with that shape. If you'd rather avoid it, the lower limit could apply at 8 tokens only; the traced reply had no 7-token Q4_K steps, so I'd expect the Glimmer gain to stay about the same.
- Only the 7900 XTX was measured. The gate covers all of `RDNA3_0`, and other cards may cross over at a different size.

The logs and the small benchmark are in `logs/`. Nothing urgent on our side, and I'm happy to run other shapes if that would help.
