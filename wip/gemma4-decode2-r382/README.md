# wip/gemma4-decode2-r382: cuda -- three more gemma4 decode fusions on top of #396: the attention-tail norms in one launch, the V norm in the Q / K pair launch, the next layer's input norm in the FFN-tail launch

Thank you for taking #379 into r382. These three patches continue the gemma4 decode work in #396 and stack on it: apply #396's `0001`-`0003` first, then these. Both sets apply cleanly to r382 `e41e20a5`. Nothing is urgent on our side; we run them in our own build in the meantime.

**What we saw.** With #396, gemma-4-26B-A4B MXFP4_MOE decode on gfx1100 runs 668 kernels per token. About a quarter of each token is idle time between launches: a span of 9.1 ms with 6.8 ms of kernel time (`logs/gfx1100-launches.log`). With the patches below it is 476 launches, from fusing more of the norm chains around each layer.

**0001** (4 files, +340/-11): the attention tail in one launch. For one-token graphs, `rms_norm_hub_f32` runs five launches as one:
- the post-attention norm plus the residual, h = rms(a) * w0 + r;
- the router input (rms(h) * scale) * s;
- the two FFN input norms, rms(h) * w1 and rms(h) * w2, with the Q8_1 rows for the expert and shared matmuls.

Each piece is the code of the launch it replaces: the scalar wide `rms_norm_f32` at block 1024, the `k_bin_bcast` product, and the `rms_norm_q8_1_f32` quantize.

The two FFN input norms sit past the router and the expert chain, so `graph_optimize` moves them directly behind the router MUL. It moves a pair only when every consumer sat within the 32 nodes behind its old place. To keep the result unchanged, a moved pair keeps a 128-node consumer window when deciding on Q8_1. The matmul then reads the same quantizer's bytes as before the move, even when the hub declines. For that, the consumer check of `ggml_cuda_norm_q8_1_try_fuse` is split out unchanged as `norm_q8_1_match`, with the window as a parameter. Kernels per token: 668 -> 555. Off switch: `GGML_CUDA_FUSE_NORM_HUB=0` (no reorder, no hub).

**0002** (5 files, +141/-6): the V path. gemma4 normalizes V with a plain RMS_NORM between the V and K projections. That keeps V out of the row concat and costs the norm its own launch. Two changes:
- In the QK rotate pass of `graph_optimize` (one-token graphs), the plain norm and anything reading it now move behind the Q chain, as the Hadamard rotations already do. The V, K and Q GEMVs then run as one row-concat launch. Off switch: `GGML_CUDA_QK_DEFER_PLAIN=0`.
- When that norm sits between the Q chain and the K chain whose pair launch writes the V cache row, the pair kernel's K blocks normalize the raw V row per head. They use the scalar wide code of `rms_norm_f32<256>` and write both the norm's output and the cache row. This applies only to heads of at most 256 columns (one column per thread), where the partial square sum is a single product however the compiler contracts it. The 512-wide global heads moved in the last bit, so they keep the standalone launch. The value passes an empty asm before the cache cast. Without it, the compiler folds the product into the F16 conversion, which rounds once where the standalone path rounds twice, and the cache row changed. If the pair ends up not writing V, the norm runs on its own first. Off switch: `GGML_CUDA_QK_PAIR_VNORM=0`.

Kernels per token: 555 -> 505.

**0003** (1 file, +100/-3): the next layer's input norm in #396's FFN-tail launch. Behind `rms_norm3_f32`'s output, the next layer starts with RMS_NORM(out) MUL(attn_norm), and its `rms_norm_q8_1` launch feeds the V / K / Q GEMV. For one row, `rms_norm3_f32` now also runs that norm after one more reduction. It is the square sum of the same values in the same order (the output passes an empty asm), then `rms_norm_q8_1_f32<1024>`'s per-column quantize. The Q8_1 rows are written only where `ggml_cuda_norm_q8_1_try_fuse` would write them. The norm's output is written after every read of a, b and r, so the only aliasing to avoid is with the layer output, the weights and the scale. Kernels per token: 505 -> 476. Off switch: `GGML_CUDA_FUSE_NORM4=0`.

**Defaults.** Whether the compiler contracts a square into the accumulation or into the first shuffle add is decided per kernel and per device pass. So `GGML_CUDA_FUSE_NORM_HUB`, `GGML_CUDA_QK_PAIR_VNORM` and `GGML_CUDA_FUSE_NORM4` are on by default only on the two archs where we compared every fused launch bit for bit (RDNA3_0 and RDNA4). Setting one to `1` turns it on for every arch, and `0` turns it off. `GGML_CUDA_QK_DEFER_PLAIN` only reorders, so it is on for every arch.

**Exactness.**
- **Per-call compare.** `logs/bitchk-gd2.patch` is a test-only patch. After each fused launch it runs the separate launches the fusion replaces, on scratch copies of the inputs, then compares every output and Q8_1 row byte for byte. The hub may write over its inputs, so they are snapshotted before it runs. On gfx1100, gemma-4-26B-A4B with the `logs/depth2.py` prompts (2.7K and 30K tokens, 256 generated, graphs off), 0 mismatches:
  - f16 KV: hub 14000, norm4 14000 and V fold 12000 calls compared;
  - q8_0 KV: hub and norm4 10000 calls each (`logs/gfx1100-bitchk.log`).

  On the R9700 (stock r382 + #396 + this PR, default switches) the same check found 0 mismatches: hub 9976, norm4 9976 and V fold 8600 calls (`logs/r9700-bitchk-gemma.log`).
- **Greedy replies.** Byte-identical between stock r382, r382 + #396, and r382 + #396 + this PR on:
  - gemma-4-26B-A4B MXFP4_MOE, with f16 and with q8_0 KV;
  - Qwen3-30B-A3B Q4_K_M;
  - Qwen3.8-27B MXFP4;
  - Llama-3.2-1B.

  There were no GPU faults (`logs/gfx1100-gd2pr.log` part 3).

**Results.** RX 7900 XTX (gfx1100), `llama-bench -fa 1 -ub 512 -r 3`, three rounds with the arm order rotated (`logs/gfx1100-gd2pr.log` part 1a). The "#396" arm is the full build with this PR's switches off.

| gemma-4-26B-A4B MXFP4_MOE | tg128 | pp512 |
|---|---|---|
| stock r382 | 117.53 / 117.49 / 117.36 | 4338 / 4344 / 4326 |
| + #396 | 123.82 / 123.99 / 123.77 | 4416 / 4363 / 4372 |
| + #396 + this PR | 138.21 / 138.18 / 138.22 (+11.6 % over #396, +17.7 % over stock) | 4393 / 4374 / 4363 (within noise: llama-bench reports +-100-160 on each read) |

Per patch, cumulative, tg128, three rounds (part 1b): #396 123.8 -> 0001 129.9 (+4.9 %) -> 0002 136.5 (+5.1 %) -> 0003 138.3 (+1.4 %).

- **R9700 (gfx1201).** Stock r382 on one R9700 (ROCm 10.2), the same three arms over three rotated rounds (`logs/r9700-bench-gemma.log`; build flags and arm definitions in `logs/r9700-README.txt`): tg128 stock 97.70 / 97.63 / 97.54, + #396 104.41 / 104.40 / 104.38, + #396 + this PR 112.25 / 112.27 / 112.12 (+7.5 % over #396, +14.9 % over stock). pp512 is flat within noise. Greedy replies are identical across the three arms on gemma (`logs/r9700-depth2-gemma.log`), and Qwen3.8-27B MXFP4 tg128 is unchanged (`logs/r9700-bench-qwen38-27b.log`).
- **Other models.** tg128 for Llama-3.2-1B, Qwen3-30B-A3B, Qwen3.6-35B-A3B and Qwen3.8-27B MXFP4 is within noise of stock and of #396 (part 2). In the part 2 pp512 column, round 1 runs stock first after each model load, which reads low; round 2 is the fair comparison.
- **Prefill.** All three fusions are one-token only, so prefill is unchanged (gemma pp512 above).

We're glad to rebase onto whatever you're on, to re-run any of this on a build or settings you'd like, or to test any change you make to the patches.

**Logs.**
- `logs/gfx1100-gd2pr.log` (+ `gd2pr.sh`, `depth2.py`): arms, per-patch steps, other models, greedy hashes.
- `logs/gfx1100-launches.log` (+ `trcnt101.sh`): kernels per token.
- `logs/gfx1100-bitchk.log` (+ `bitchk-gd2.patch`, `bitchk2.sh`): the per-call compare.
