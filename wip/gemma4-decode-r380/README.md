# wip/gemma4-decode-r380: cuda -- three gemma4 decode fusions: per-expert down scale in the MoE fold, Q / K pair past a plain RMS_NORM, the FFN-tail norm chain in one launch

Thank you for the decode fusion framework. Because `ggml_cuda_try_fuse` hands each matcher the graph and lets it say how many nodes it consumed, these three gemma4 cases each came out as a small matcher next to the existing ones. We found them while profiling gemma-4-26B-A4B decode and are sharing the data and three patches in case they're useful. Nothing is urgent on our side; we run them in our own build in the meantime.

**What we saw.** On gemma-4-26B-A4B MXFP4_MOE decode, three gemma4 graph shapes miss fusions that the same ops get on other models. A gfx1100 trace counted 903 kernels per token.

**0001** (6 files, +83/-9): MoE down fold with a per-expert scale. gemma4's `ffn_down_exps_s` reaches the weighted reduction as RESHAPE -> REPEAT over the tokens -> GET_ROWS(ids), so `ggml_cuda_mwr_fold_mark` (which wants the MUL right after the MUL_MAT_ID) never armed. Each MoE layer then ran REPEAT, GET_ROWS and the standalone reduction. At one token that chain is `scale[ids[e]]`, so the matcher now accepts it and mmvq-moe reads the scale through the ids. The REPEAT and GET_ROWS are skipped only once the fold has actually run. Kernels per token: 903 -> 813. Off switch: `GGML_CUDA_MWR_SCALE_IDS=0`.

**0002** (2 files, +14/-2): Q / K norm+rope pair past a plain RMS_NORM. gemma4 normalizes V with a plain RMS_NORM (no weight MUL) between the Q chain and the K chain. `ggml_cuda_qk_pair_k_at` took that norm for the K chain, and the QK rotation in `graph_optimize` stopped at it, so the pair never formed on the 25 sliding-window layers. The matcher now skips a plain RMS_NORM, and the rotation moves it along with the projections. Kernels per token: 813 -> 758. On gfx1100 this is flat on its own: the rotation also lets V row-concat with Q, a 6144-block launch that the grid stall pad turns into an extra tail round there (see the companion grid-stall-pad PR, #397). On RDNA4 the pad applies as intended. Off switch: `GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN=0`.

**0003** (3 files, +189): the FFN-tail norm chain in one launch. Each gemma4 layer ends with RMS_NORM+MUL (mlp), RMS_NORM+MUL+ADD (moe + mlp), RMS_NORM+MUL+ADD (+ residual) and the layer-scale MUL: four launches. `rms_norm3_f32` runs the three norms in one 1024-thread block per row: the scalar wide form of `rms_norm_f32` three times (same block size, per-thread column order, `block_reduce` and expressions), with y1 / y2 behind an empty asm so the compiler contracts exactly as the separate launches do. The matcher has its own aliasing rule: dst may equal r exactly, and with more than one row a / b may overlap dst only if they are exactly dst. It also stands aside when `ggml_cuda_rms_norm_vec()` is on, when an operand is one of the fused nodes, or when the residual is strided. Kernels per token: 758 -> 668. Off switch: `GGML_CUDA_FUSE_NORM3=0`.

**Exactness.** Each patch launches the same arithmetic in fewer kernels. Greedy replies from `logs/depth2.py` (a ~2.7K and a ~30K prompt, 256 tokens) are byte-identical between stock r380, all three off and all three on, on gemma-4-26B-A4B MXFP4_MOE, Qwen3-30B-A3B Q4_K_M and Qwen3.8-27B MXFP4. On the R9700 they are identical on vs off on gemma and Qwen3.8-27B MXFP4. On our r368 branch we also ran `llama-perplexity --kl-divergence` for 0003 at `-ub 1` and `-ub 512`: the on vs off KLD was no larger than an off vs off control (the tool's own floor; it stores the base log-probs at reduced precision). There were no GPU faults.

**Results.** RX 7900 XTX (gfx1100), stock r380 vs r380 + 0001-0003, `llama-bench -fa 1 -ub 512 -r 3`, three rounds with the arm order rotated (`logs/gfx1100-gdpr3.log`; its arms are stock, this PR ("A"), the pad PR #397 ("B"), and both ("on")):

| gemma-4-26B-A4B MXFP4_MOE | tg128 | pp512 |
|---|---|---|
| stock r380 | 117.24 / 117.14 / 117.23 | 4312 / 4290 / 4297 |
| + 0001-0003 | 123.98 / 124.01 / 123.81 (+5.7 %) | 4314 / 4368 / 4329 (+0.9 %, within noise: +-50-120 per read) |
| + 0001-0003 + the pad PR #397 | 126.56 / 126.66 / 126.71 (+8.0 %) | 4356 / 4352 / 4378 (+1.5 %) |

Per patch, cumulative, on the same build with each patch's switch (`logs/gfx1100-gdpr.log` part 1, three rounds, tg128; an earlier session than the table, so absolute values differ by about 0.5 t/s; read the steps within the line): all off 117.8 (= stock 117.7) -> 0001 120.1 (+2.0 %) -> 0002 120.1 -> the pad PR 122.7 -> 0003 127.2.

R9700 (gfx1201), one GPU, our own r375-based branch, not stock (`logs/r9700-gemx.log`, one run per arm). The "off" arm sets the off switches of these three patches and of two others on that branch: MXFP4 MMB (#395) and the pad PR (#397). Neither of those two changes anything on RDNA4 here: MXFP4 isn't on MMB unless opted in (and wasn't), and the pad still applies on RDNA4. So the difference is these three patches, on that base:

| model | tg128 off -> on | pp512 off -> on | pp2048 off -> on |
|---|---|---|---|
| gemma-4-26B-A4B MXFP4_MOE | 97.64 -> 104.82 (+7.4 %) | 5041 -> 5190 (+3.0 %) | 4789 -> 4917 (+2.7 %) |
| Qwen3.8-27B MXFP4 | 33.68 -> 33.62 | 1658 -> 1602 * | 1663 -> 1659 |

\* A first-run artifact: a repeat with `-r 5` read on 1619 / 1686 vs off 1677 / 1684, and each switch off alone 1680-1685.

- **Other models.** We saw no effect outside gemma4 in what we ran. On gfx1100, tg128 for Llama-3.2-1B, Qwen3-30B-A3B, Qwen3.6-35B-A3B and Qwen3.8-27B NVFP4 is within noise of stock (`logs/gfx1100-gdpr.log` part 2; the pp512 column there ran stock first each time and isn't a fair comparison).
- **Prefill.** The norm-chain matcher also accepts more than one row, but the pp512 change is small and close to the run-to-run noise (gfx1100 +0.9 %, R9700 +3.0 % from one run).

The patches apply cleanly to r380 `8bb415c39`, and we're glad to rebase onto whatever you're on. We're happy to re-run any of this on a build or settings you'd like, or to test any change you make to the patches.

**Logs.** `logs/gfx1100-gdpr.log` (+ `gdpr.sh`, `depth2.py`): per-patch steps, other models, greedy hashes. `logs/gfx1100-gdpr3.log` (+ `gdpr3.sh`): gemma stock / this PR / the pad PR / both, rotated order. `logs/r9700-gemx.log`: the R9700 rows.
