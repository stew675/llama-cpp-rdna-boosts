I was looking for ways to speed up Muse Glimmer 1.5 at long context on a 7900 XTX, and the iq4_nl KV read turned out to be a good part of the cost: `ggml_cuda_fattn_dequantize_iq4_nl_chunk` does one codebook load from memory per value. This patch does the lookup in registers on RDNA3 instead, 8 values at a time. The IQ4_NL weight paths in `mmb.cu` already unpack the codebook with `v_perm_b32`; this is the same idea for the KV loader.

One commit on stock r611 (release `v20-6a72ead81-r611`, `rdna-boosts-all.patch` sha256 `daa93a06`, tree `9b4f11ac`; applied tree `c4d12191`). It applies with `git am`.

| | commit | files, +/- | switch |
|---|---|---|---|
| 0001 | decode iq4_nl K/V 8 values at a time on RDNA3 | 1 (`fattn-common.cuh`), +28/-0 | none, see "Not done" |

It is guarded with `RDNA3_0`, since a 7900 XTX is all I can test. Every other architecture keeps the current code.

**Where it helps.**
- Default settings: decode gains 1.5-6 %, because it reads the iq4_nl cache natively. Prefill does not change, because it reads the F16 staging copy instead.
- Staging turned off with `GGML_CUDA_FA_STAGE_MAX_MB=1` (which saves the VRAM of the copy): prefill reads natively too, and gains 3 % at 32K and 7-12 % at 128K. **The larger numbers below need this setting.**

**Results.** 7900 XTX (gfx1100), Windows 11, ROCm 10.3.0a nightly, `llama-bench -ngl 99 -fa 1 -b 2048 -ub 512 -ctk iq4_nl -ctv iq4_nl`, t/s. Each number is one run in its own process, with stock and patched runs interleaved.

| | model | base | stock | patched | |
|---|---|---|---|---|---|
| tg128 at depth 32768, default | Glimmer 1.5 30B Q4_K | r610 | 43.3 / 43.3 | 44.0 / 43.9 | **+1.5 %** |
| tg128 at depth 32768, default | Qwen3.8-27B IQ4_XS | r610 | 39.1 / 40.0 | 41.9 / 41.9 | **+6 %** |
| pp32768, staging off | Glimmer | r607 | 876 / 872 | 909 / 891 | **+3 %** |
| pp32768, staging off | Qwen3.8-27B | r607 | 939 / 941 | 965 / 966 | **+3 %** |
| pp131072, staging off | Glimmer | r610 | 720 | 803 | **+12 %** |
| pp131072, staging off | Glimmer | r607 | 680 / 691 | 751 / 762 | **+10 %** |
| pp131072, staging off | Qwen3.8-27B | r607 | 627 / 626 | 663 / 672 | **+7 %** |
| pp131072, default (staging on) | Glimmer | r607 | 750 | 762 / 757 | flat |
| pp131072, default (staging on) | Qwen3.8-27B | r607 | 707 | 702 | flat |

Staging is still the faster prefill on Qwen, so I am not suggesting a different default.

**Exactness** (r610, `logs/checks-r610.log`).
- The dequantized values are the same: old and new loader compared on the GPU over all 65536 scale bit patterns and all 16 codes, 8,388,608 values, 0 mismatches.
- `test-backend-ops -o FLASH_ATTN_EXT`, staging on and off: iq4_nl 387/387, q8_0 765/765, q5_1 411/411.
- Widths 2..8 against width 1, Glimmer at depth 6144 / 16384 / 30720: 0 of 24 rows differ at every width, stock and patched.
- Prefill logits, your gate's metric (Glimmer, 32K context, staging off, base PPL 2.32): mean KLD 0.000000, max 0.000065, same-top-p 100.000 %. Control, stock at `-ub 256` against stock at `-ub 512`: 0.014136 / 96.356 %.

**Greedy text can still change on gfx1100 with an iq4_nl cache.** The new kernels use a different number of registers, so the occupancy query in `launch_fattn` returns 9 instead of 10 at widths 1 and 8. From about 8K tokens on that gives a different KV split, and so a different summation order. On a Glimmer run mixing prefill and widths 1 / 8 / 16:
- same split forced in both builds: 460 of 460 logit rows bit-identical;
- normal split: 116 of 460 identical, the others at mean KLD 0.0141, top-1 the same in 448 of 460;
- control, stock against stock with another split: 0 of 460 identical, mean KLD 0.0134, top-1 the same in 441 of 460.

So the change is the size of a plain reordering, but a recorded gfx1100 iq4_nl hash may need a new baseline.

**Base.** Everything was measured on r607 and r610, as marked. r611 does not change any `fattn` file; on r611 I only checked that the patch applies and gives the tree above.

**Not done.**
- No kill switch: a runtime one would need a second copy of the kernels. I can add a compile-time define if you want one for A/B testing.
- RDNA3.5, RDNA4 and Linux: not built or run.
- q4_0, q5_1 and the other KV loaders: not touched.

Happy to change or rerun anything. Thank you for the work you put into this repo.
