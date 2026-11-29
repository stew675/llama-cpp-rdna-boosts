# wip/grid-pad-rdna4-r380: cuda -- grid stall pad on RDNA4 only by default

Thank you for `ggml_cuda_grid_stall_pad`, and for keeping its call sites greppable and its debug line in place. That made it quick to confirm which launch was padding when we looked at a gfx1100 decode trace. We're sharing one small patch and the data in case it's useful. Nothing is urgent on our side; we run it in our own build in the meantime.

**What we saw.** The pad works around the gfx1201 dispatch stall at block counts that are multiples of 256, and today it applies on every HIP arch. On gfx1100 that stall doesn't show, and the extra block can cost a whole tail round instead. On gemma-4-26B-A4B decode, the Q + V row-concat mmvq is 6144 single-warp blocks: exactly 64 per CU on the 96-CU 7900 XTX. In a kernel trace on our r368 branch it ran 23.5 us unpadded and 32.0 us with the 6145th block.

**0001** (`common.cuh`, +8/-3): with `GGML_CUDA_GRID_STALL_PAD` unset, the pad now applies on RDNA4 only. `=1` pads on every arch (today's default) and `=0` nowhere, as before. The arch check runs after the existing modulus test, so launches that never pad pay nothing extra. Only launch shapes change, and the kernels' row guards already handle the extra block, so output is bit-identical: greedy replies from `logs/depth2.py` (a ~2.7K and a ~30K prompt, 256 tokens) match stock r380 on gemma-4-26B-A4B MXFP4_MOE, Qwen3-30B-A3B Q4_K_M and Qwen3.8-27B MXFP4. There were no GPU faults.

**Results.** RX 7900 XTX (gfx1100), r380, tg128, `llama-bench -fa 1 -r 3`, three rounds with the arm order rotated (`logs/gfx1100-gdpr2.log`, `logs/gfx1100-gdpr3.log`). "Old pad" and "new (0001)" are one build (r380 + the gemma4 PR #396 + 0001) run with `GGML_CUDA_GRID_STALL_PAD=1` and unset; "stock" is plain r380. We haven't traced which launch gives the Qwen3.8-27B MXFP4 +0.8 %; it may be another multiple-of-256 shape. The other rows are flat.

| model | stock r380 | old pad | new (0001) |
|---|---|---|---|
| Qwen3.8-27B MXFP4 | 44.67 / 44.70 / 44.66 | 44.65 / 44.69 / 44.73 | 45.08 / 45.04 / 45.01 (+0.8 %) |
| Qwen3.8-27B NVFP4 | 42.56 / 42.55 / 42.61 | 42.48 / 42.54 / 42.64 | 42.60 / 42.60 / 42.59 |
| Qwen3-30B-A3B Q4_K_M | 202.3 / 202.8 / 203.0 | 202.8 / 203.1 / 203.3 | 202.2 / 202.5 / 202.9 |
| Qwen3.6-35B-A3B Q4_K_M | 187.6 / 188.3 / 187.6 | 187.9 / 188.5 / 188.0 | 188.1 / 187.2 / 188.5 |
| Llama-3.2-1B UD-Q4_K_XL | 521.7 / 521.7 / 522.4 | 523.2 / 524.5 / 523.7 | 525.0 / 524.7 / 524.7 (+-13 per read) |

- **gemma.** On stock r380 gemma has no 6144-block launch, so 0001 alone is flat (117.11 / 117.14 / 117.14 vs stock 117.24 / 117.14 / 117.23). The launch appears with our gemma4 decode PR (#396, three fusions), whose Q / K pairing lets V row-concat with Q. There, 0001 takes tg128 from 123.98 / 124.01 / 123.81 to 126.56 / 126.66 / 126.71 (+2.2 %), i.e. #396 alone vs #396 + 0001.
- **The gemma4 patches don't change these models.** With their Q / K pairing switched off, Qwen3.8-27B MXFP4 reads 44.99 / 45.05 / 45.05, the same as "new".
- **RDNA4.** The default there is unchanged by construction: unset still pads on RDNA4.
- **gfx1151, not measured.** We don't have an RDNA3.5 part, and this also turns the pad off there by default. If the stall shows on gfx1151, the gate could exclude only RDNA3_0 instead (`GGML_CUDA_CC_IS_RDNA3_0(cc)`); we're glad to send that version, or anything else that suits you.

The patch applies cleanly to r380 `8bb415c39`. We're happy to re-run any of this on a build or settings you'd like, or to test any change you make to the patch.

**Logs.** `logs/gfx1100-gdpr2.log` (+ `gdpr2.sh`): the table, rotated order. `logs/gfx1100-gdpr3.log` (+ `gdpr3.sh`): gemma, stock / gemma4 PR / this PR / both. `logs/gfx1100-gdpr.log` (+ `gdpr.sh`, `depth2.py`): greedy hashes.
