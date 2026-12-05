<!-- Archived: the campaign was PROMOTED into block 0011 at r428 (PR #402), so the wip/ copy is gone.  The
     record is here: the contributor's README, the three patches as submitted, and the logs behind the 0-mismatch
     per-call compare.  The delivery's own numbers and the promotion's changes (censuses, gate arms, the RDNA3_5
     default) are `benchmarks/2026-12-04-gemma4-decode2-fusions.md`, `WORKLOG.md` 261204.014 and `INVARIANTS.md`
     r428. -->

# wip/gemma4-decode2-r415: cuda -- three more gemma4 decode fusions on top of #396: the attention-tail norms in one launch, the V norm in the Q / K pair launch, the next layer's input norm in the FFN-tail launch

Thank you for taking #396 into r411, #397 into r413 and #417 into r415. This is #402 rebased onto r415 `edeeb9b`, as you asked: the three patches now apply straight to the release, with #396 already in it. On r415, 0002 and 0003 are the same diffs as on r382. 0001 differs only where it meets #396's FFN-tail block in `ggml-cuda-try-fuse.cu`: its hub call sits just in front of your `rms_norm3` arm, and your comment is unchanged. Every result below was re-measured on stock r415. Nothing is urgent on our side; we run these in our own build in the meantime.

**What we saw.** On r415, gemma-4-26B-A4B MXFP4_MOE decode on gfx1100 runs 698 kernels per token. About a quarter of each token is idle time between launches: a span of 9.1 ms holds 6.6 ms of kernel time (`logs/gfx1100-gd415f.log`, "launches stock"). With the patches below it is 504 launches and an 8.1 ms span, from fusing more of the norm chains around each layer.

**0001** (4 files, +338/-9): the attention tail in one launch. For one-token graphs, `rms_norm_hub_f32` runs five launches as one:
- the post-attention norm plus the residual, h = rms(a) * w0 + r;
- the router input (rms(h) * scale) * s;
- the two FFN input norms, rms(h) * w1 and rms(h) * w2, with the Q8_1 rows for the expert and shared matmuls.

Each piece is the code of the launch it replaces: the scalar wide `rms_norm_f32` at block 1024, the `k_bin_bcast` product, and the `rms_norm_q8_1_f32` quantize.

The two FFN input norms sit past the router and the expert chain, so `graph_optimize` moves them directly behind the router MUL. It moves a pair only when every consumer sat within the 32 nodes behind its old place. To keep the result unchanged, a moved pair keeps a 128-node consumer window when deciding on Q8_1. The matmul then reads the same quantizer's bytes as before the move, even when the hub declines. For that, the consumer check of `ggml_cuda_norm_q8_1_try_fuse` is split out unchanged as `norm_q8_1_match`, with the window as a parameter. Off switch: `GGML_CUDA_FUSE_NORM_HUB=0` (no reorder, no hub).

**0002** (5 files, +155/-10): the V path. gemma4 normalizes V with a plain RMS_NORM between the V and K projections. That keeps V out of the row concat and costs the norm its own launch. Two changes:
- In the QK rotate pass of `graph_optimize` (one-token graphs), the plain norm and anything reading it now move behind the Q chain, as the Hadamard rotations already do. The V, K and Q GEMVs then run as one row-concat launch. Off switch: `GGML_CUDA_QK_DEFER_PLAIN=0`.
- When that norm sits between the Q chain and the K chain whose pair launch writes the V cache row, the pair kernel's K blocks normalize the raw V row per head. They use the scalar wide code of `rms_norm_f32<256>` and write both the norm's output and the cache row. This applies only to heads of at most 256 columns (one column per thread), where the partial square sum is a single product however the compiler contracts it. The 512-wide global heads moved in the last bit, so they keep the standalone launch. The value passes an empty asm before the cache cast. Without it, the compiler folds the product into the F16 conversion, which rounds once where the standalone path rounds twice, and the cache row changed. If the pair ends up not writing V, the norm runs on its own first. The fold is a template value of the pair kernel, so every other pair launch keeps the instructions it had (checked in the gfx1100 ISA). Off switch: `GGML_CUDA_QK_PAIR_VNORM=0`.

**0003** (1 file, +100/-3): the next layer's input norm in #396's FFN-tail launch. Behind `rms_norm3_f32`'s output, the next layer starts with RMS_NORM(out) MUL(attn_norm), and its `rms_norm_q8_1` launch feeds the V / K / Q GEMV. For one row, `rms_norm3_f32` now also runs that norm after one more reduction. It is the square sum of the same values in the same order (the output passes an empty asm), then `rms_norm_q8_1_f32<1024>`'s per-column quantize. The Q8_1 rows are written only where `ggml_cuda_norm_q8_1_try_fuse` would write them. The norm's output is written after every read of a, b and r, so the only aliasing to avoid is with the layer output, the weights and the scale. Off switch: `GGML_CUDA_FUSE_NORM4=0`.

**Defaults.** Whether the compiler contracts a square into the accumulation or into the first shuffle add is decided per kernel and per device pass. So `GGML_CUDA_FUSE_NORM_HUB`, `GGML_CUDA_QK_PAIR_VNORM` and `GGML_CUDA_FUSE_NORM4` are on by default only on the two archs where we compared every fused launch bit for bit (RDNA3_0 and RDNA4). Setting one to `1` turns it on for every arch, and `0` turns it off. `GGML_CUDA_QK_DEFER_PLAIN` only reorders, so it is on for every arch.

**Exactness.**
- **Per-call compare.** `logs/bitchk-gd2.patch` is a test-only patch (it applies unchanged on top of this PR at r415). After each fused launch it runs the separate launches the fusion replaces, on scratch copies of the inputs, then compares every output and Q8_1 row byte for byte. The hub may write over its inputs, so they are snapshotted before it runs. gemma-4-26B-A4B with the `logs/depth2.py` prompts (2.7K and 30K tokens, 256 generated, graphs off), default switches, 0 mismatches:
  - gfx1100, f16 KV: hub 14000, norm4 14000 and V fold 12000 calls compared; q8_0 KV: hub and norm4 10000 calls each (`logs/gfx1100-gd415f.log`, "bitchk").
  - R9700: hub 9976, norm4 9976 and V fold 8600 calls (`logs/r9700-bitchk-gemma.log`).
- **Greedy replies.** Byte-identical between stock r415, the PR with its switches off, and the PR, on gfx1100 (`logs/gfx1100-gd415f.log`, part 3):
  - gemma-4-26B-A4B MXFP4_MOE, with f16 and with q8_0 KV;
  - Qwen3-30B-A3B Q4_K_M;
  - Qwen3.8-27B MXFP4;
  - Llama-3.2-1B.

  The same holds for gemma on the R9700 (`logs/r9700-depth2-gemma.log`). There were no GPU faults.

**Results.** RX 7900 XTX (gfx1100), `llama-bench -fa 1 -ub 512 -r 3`, three rounds with the arm order rotated (`logs/gfx1100-gd415f.log` part 1a). The "off" arm is the PR build with its four switches set to `0`.

| gemma-4-26B-A4B MXFP4_MOE | tg128 | pp512 |
|---|---|---|
| stock r415 | 125.55 / 125.23 / 125.14 | 4275 / 4285 / 4253 |
| PR, switches off | 125.60 / 125.53 / 125.09 | 4276 / 4244 / 4273 |
| PR | 136.57 / 136.45 / 136.41 (+9.0 %) | 4247 / 4233 / 4246 (within noise: llama-bench reports +-70-140 on each read) |

Per patch, cumulative, tg128, means of three rounds (part 1b): off 125.0 -> 0001 131.4 (+5.1 %) -> 0002 134.5 (+2.4 %) -> 0003 136.2 (+1.3 %).

On r382 the same PR gave +11.6 %. The difference is 0002, and it comes from #397 rather than from the PR. Since r413 stock gfx1100 no longer pads the grid, so the separate V, K and Q GEMVs that 0002 replaces got cheaper: `mul_mat_vec_q_ksplit` 16.6 -> 15.3 us per launch. 0002's row-concat launch is unchanged, so it now saves less (r411: 150 x 16.57 us -> 125 x 17.78 us, -263 us per token; r415: 150 x 15.31 us -> the same 125 x 17.78 us, -74 us per token).

- **R9700 (gfx1201).** Stock r415 on one R9700 (ROCm 10.2), the same three arms over three rotated rounds (`logs/r9700-bench-gemma.log`; build flags and arm definitions in `logs/r9700-README.txt`): tg128 stock 103.34 / 103.35 / 103.24, off 103.30 / 103.22 / 103.20, PR 111.00 / 110.94 / 110.94 (+7.4 %). pp512 is flat within noise, and Qwen3.8-27B MXFP4 tg128 is unchanged (`logs/r9700-bench-qwen38-27b.log`).
- **Other models** (gfx1100, three rounds, rotated arm order, `logs/gfx1100-gd415f.log` "part 2 rotated"). tg128 means, stock / off / PR: Llama-3.2-1B 522.7 / 523.6 / 523.7; Qwen3.6-35B-A3B 186.1 / 186.9 / 187.2; Qwen3.8-27B MXFP4 44.73 / 44.80 / 44.88; Qwen3-30B-A3B 196.8 / 201.0 / 201.0, where stock read low once in this run (an earlier rotated run had it at 203.3 against the PR's 202.0), so that model is noise at this resolution. pp512 is flat across the arms in rounds 2-3; round 1 has low first-after-load reads.
- **An earlier 0002 cost other models.** Its V-norm fold was a runtime branch in the shared Q / K pair kernel, which made every pair launch slower, also where the fold never fires: Qwen3-30B-A3B 4.04 -> 4.56 us per launch, 48 per token (`logs/gfx1100-gd415-q30census.log`). The fold is now a template value; the pair kernel without it is instruction-for-instruction stock's, and the launch reads 4.02 / 4.54 / 4.20 us stock / earlier / now. The 0.17 us left is the run, not the kernel: two kernels the PR does not touch read higher by the same amount in those runs (`logs/gfx1100-gd415f-q30ab.log`).
- **Prefill.** All three fusions are one-token only, so prefill is unchanged (gemma pp512 above).

We're glad to rebase onto whatever you're on, to re-run any of this on a build or settings you'd like, or to test any change you make to the patches.

**Logs.**
- `logs/gfx1100-gd415f.log` (+ `run415f.sh`, `gd415f.sh`, `gd415fp2.sh`, `depth2.py`, `bitchk2.sh`, `trcnt101.sh`): arms, per-patch steps, other models (rotated), greedy hashes, the per-call compare and kernels per token.
- `logs/gfx1100-gd415-q30census.log`, `logs/gfx1100-gd415f-q30ab.log`: Qwen3-30B-A3B kernels per token, before and after the template change.
- `logs/r9700-*` (+ `r9700-pr402r415v.sh`): the R9700 run.
