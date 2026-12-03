Thank you for closing the scaled-matmul class at the dispatcher in r402 (TODO #405 / issue #408). That made it easy to see which fused path could safely apply the scale again. These three patches are on r411 (`86aa6c7d`); everything below was measured there unless marked r409. Nothing is urgent on our side; we run them in our own build in the meantime.

**0001** (1 file, +6) makes cuBLAS compute in BF16 instead of F16 for FP8 weights that have no native FP8 GEMM. An F8_E4M3 MUL_MAT that misses MMVF (any prefill longer than the MMVF band) goes to the cuBLAS GEMM. Without the cuBLASLt FP8 path (all of HIP, pre-Ada NVIDIA), the dispatcher picks F16 compute, and the per-tensor weight scale is applied after the GEMM. The unscaled E4M3 values (up to 448) times the activations then overflow F16. Qwen3.8-27B-NVFP4-QAD (prithivMLmods; attention in E4M3, sha256 `c5b85066...`) gives NaN logits on gfx1100 for every prompt: on stock r411 every perplexity chunk is `nan` (`logs/qad-ppl-stock-r411.log`), and on r409 every greedy reply was a string of `!`. E4M3 converts to BF16 exactly, and BF16 keeps the F32 exponent range. Where BF16 is not fast on the device, F32 is used instead. `GGML_CUDA_CUBLAS_COMPUTE_TYPE` still overrides. With the patch, wikitext-2 PPL (6 chunks of 2048 tokens) is 5.4280. On an earlier tree we also compared the GPU and CPU backends on one 128-token chunk: PPL 4.5132 GPU, 4.5193 CPU.

The same model also showed the dense SWIGLU -> down MMQ fold dropping the weight scale. Your r402 change, which makes that fold decline scaled matmuls, already fixes it, so there is no patch for it here.

**0002** (3 files, +16/-8): the NVFP4 weight scale back in the MMVQ epilogue. `ggml_cuda_should_fuse_mul_mat_vec_q` declines every scaled MUL_MAT / MUL_MAT_ID, because the other fused paths (MUL, gate, GLU, bias) do not apply the weight scale. That also turns off the plain scale fold in `ggml_cuda_mul_mat` and `ggml_cuda_mul_mat_id`, whose MMVQ epilogue does apply it: `result *= x_scale[channel_x]` on the reduced row, the same multiply as the separate `ggml_cuda_op_mul_mat_scale` pass. So every one-token NVFP4 matmul currently runs one extra launch. Those two callers now ask with a new `scale_arm` argument; every other fused path keeps the decline. Two places keep the separate pass:
- the expert cache's redirected re-entry (`src0->buffer == nullptr`, src0 is the arena copy): its ids can be cache slots while the kernels index the scale by the ids they read, so the outer call's scale pass applies it with the raw ids. The same skip applies to the MMQ fold in that re-entry.
- a down node set up for the MoE weighted-reduction fold (`ctx.mwr_fold_experts == dst`), whose down + weighted-reduction fold declines an x_scale.

Off switch: `GGML_CUDA_MMVQ_SCALE_FOLD=0`.

**0003** (3 files, +125/-4): Inkling 2 K/V cache rows written by the K clip. Inkling 2 attention clips K (L2_NORM -> SCALE, fused as `l2_clip`), stores it with VIEW -> SET_ROWS, then stores the already normalized V the same way. When the two row writes follow the clip directly (an optional RESHAPE of a multi-stream cache before each), `l2_clip_f32` also writes both F16 cache rows with `k_set_rows`' cast, and `ggml_cuda_try_fuse_l2_clip` skips the two set_rows nodes. The K row is cast from the value read back from dst. Our first version cast the register value instead, and the cache changed (KLD 1e-3): clang contracted the stored value into an FMA but rounded the second use of the same expression separately. Off switch: `GGML_CUDA_L2_CLIP_KV=0`.

**Exactness.** RX 7900 XTX (gfx1100), ROCm 10.1. Base is r411 + 0001 (so the QAD model runs), new is base + 0002 + 0003 (`logs/v411.log`, `logs/v411.sh`).
- **Greedy replies** (`logs/depth2.py` at 2-3K and 22-30K tokens, 256 generated, plus `logs/mturn.py`, a multi-turn chat): byte-identical between base and new on Inkling-2-Mini UD-IQ4_XS (plain, and with the expert cache at `-ncmoe 8` / 3000 MiB and `-ncmoe 24` / 2048 MiB), Qwen3.8-27B-NVFP4-QAD, gemma-4-26B-A4B MXFP4_MOE (f16 and q8_0 KV), Qwen3-30B-A3B Q4_K_M, Qwen3.8-27B MXFP4 and Llama-3.2-1B. No GPU faults.
- **0001 on the other models.** On r409 (0001 is the same change there), their replies with 0001 equalled stock's (same hashes, `logs/v409b.log`).
- **KLD** (wikitext-2, 6 chunks of 2048), new vs base: mean 0 on Inkling and on QAD. The maximum, 5.7e-5, is the noise floor of the saved baseline logits rather than a difference between arms: on r409, stock compared with itself gave the same 5.7e-5, and so did new with `GGML_CUDA_MMVQ_SCALE_FOLD=0` and `GGML_CUDA_L2_CLIP_KV=0` (`logs/k409.log`).
- **test-backend-ops** MUL_MAT 2876/2876, MUL_MAT_ID 1097/1097, L2_NORM 21/21.

**Launches** (rocprofv3, `llama-bench -n 32`: totals divided by the 33 graph evaluations, 32 tokens plus the warm-up; `logs/gfx1100-launches.log`):

| per decode token | base | new |
|---|---|---|
| QAD, all kernels | 1699 | 1392 |
| QAD, `mul_mat_scale_dense` | 401 | 94 |
| Inkling, all kernels | 3310 | 3170 |
| Inkling, `k_set_rows` | 96 | 0 |
| Inkling, `mul_mat_scale_id` | 88 | 44 |

**Results.** RX 7900 XTX, `llama-bench -fa 1 -n 128 -r 3`, rounds with the arm order rotated.

| tg128 (t/s) | base | new | new, both switches off |
|---|---|---|---|
| Qwen3.8-27B-NVFP4-QAD (`logs/v411.log` part 4) | 29.01 / 29.04 | 29.68 / 29.79 (+2.4 %) | 29.01 / 28.97 / 28.97 |
| Inkling-2-Mini UD-IQ4_XS (`logs/s411.log`) | 53.43 / 53.41 / 53.45 / 53.40 | 54.54 / 54.51 / 54.56 / 54.48 (+2.1 %) | |
| gemma-4-26B-A4B MXFP4_MOE (`logs/v411.log` part 4, flat) | 121.51 / 121.89 / 121.86 | 121.72 / 121.80 / 121.81 | 121.73 / 121.74 / 121.87 |

- We left the first QAD round out of the table: base 25.72 +- 0.49 and new 28.29 +- 1.24 (llama-bench's spread over its 3 repetitions; every other QAD read is within +-0.03). They were the first QAD runs after the Inkling runs, and they are still in `logs/v411.log`. The card was running in a slow mode during parts of that run, which also made the Inkling arms there swing between 42 and 47 t/s, so Inkling was re-run on its own with four rotated rounds (`logs/s411.log`, same binaries).
- Inkling prefill is unchanged: pp2048 1866 -> 1878, @16K 1211 -> 1204 (within noise, `logs/v411.log` part 5).
- **Defaults.** None of the three is arch-gated, and all are on by default (0002 and 0003 have the off switches above). We have not run this set on RDNA4 or NVIDIA. On our own r403-based tree, where 0002 went in together with three Inkling-only changes, the R9700 (gfx1201) gave identical replies and QAD tg128 26.00 -> 26.63 (+2.4 %); we're happy to repeat that for this set on r411.

We're glad to rebase onto whatever you're on, to re-run any of this on a build or settings you'd like, or to test any change you make to the patches.

**Logs.**
- `logs/v411.log` (+ `v411.sh`, `depth2.py`, `mturn.py`): unit tests, greedy hashes, KLD, QAD PPL with 0001, speed, prefill, launch totals. Its stock-r411 PPL line is empty because that run never prints a final estimate; the re-run's chunks are in `logs/qad-ppl-stock-r411.log`.
- `logs/s411.log` (+ `s411.sh`): Inkling tg128, four rotated rounds.
- `logs/gfx1100-launches.log`: launches per decode token, by kernel, for the kernels whose count differs between the arms.
- `logs/k409.log` (+ `k409.sh`, r409): the KLD floor control.
- `logs/v409b.log` (r409): stock vs + 0002 + 0003 (no 0001), for the stock hashes of the other models.
