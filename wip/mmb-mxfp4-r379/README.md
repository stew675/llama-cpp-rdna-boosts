# wip/mmb-mxfp4-r379: cuda MMB -- MXFP4 dequant with the E2M1 table in registers

Thank you for MMB, and for the gfx1100 routed sweep in the r376 notes. The detail there on #385 about routed MMB versus MMQ made it easy to see which of our numbers fall on which side of the routed-MMB default. This is the MXFP4 follow-up to #379: the same E2M1 recipe, applied to WTYPE 14. We're sharing the data and the patch in case they're useful. Nothing is urgent on our side; we run it in our own build in the meantime.

**What it does.** `mmb_dq_row_mxfp4` reads each E2M1 value with one `kvalues_mxfp4` table load and packs with `mmb_pack2`. **0001** (`mmb.cu`, +40/-13) gives MXFP4 a `mmb_dq_row_mxfp4_perm` that takes the values from the register table #379 added (`mmb_fp4_lut4`, byte permutes) and packs with `mmb_pack2_exact`. `GGML_CUDA_MMB_FP4_PERM=0`, the switch #379 added, selects the old code at all seven MXFP4 dispatch sites (dense 128x128 and 128x256, the dense launch table, routed big and small, routed GLU big and small). The old code is kept under a separate template value (WTYPE 20); it is not a new weight format.

**Depends on #379.** 0001 uses `mmb_fp4_lut4`, `mmb_s8`, `mmb_pack2_exact` and `mmb_fp4_perm` from #379, so it applies on r379 `f81cca2c6` + #379's two patches (both apply cleanly to r379). All three also apply cleanly to r380 `8bb415c39`, which doesn't change `mmb.cu`, so the numbers below carry over. If #379 isn't wanted, we're glad to make this one stand alone.

**Exactness.** The scale is `ggml_cuda_e8m0_to_fp32(e) * 0.5`, a power of two (e = 0 gives 2^-128, e = 255 gives inf), and an E2M1 value has at most 2 significant bits. So every product, inf * 0 = NaN included, has its low 16 bits zero, and `mmb_pack2`'s rounding adds nothing. We checked `mmb_pack2_exact` against `mmb_pack2` on all 256 x 16 products on the host. Greedy replies from `logs/depth2.py` (a ~2.7K and a ~30K prompt, 256 tokens) are byte-identical between old and new in every row below, and match stock r379 where stock runs the same kernel. There were no GPU faults.

**Results.** "Old" and "new" are the same build with `GGML_CUDA_MMB_FP4_PERM=0` and with the default. Setup: one GPU, `llama-bench -fa 1 -ub 512 -r 3` (gfx1100 also `-ctk q8_0 -ctv q8_0`). Each cell shows both rounds (gfx1100: two rounds, arms alternated; R9700: two runs, arm order reversed in the second); a single value means both rounds read the same, or, for gfx1100 Qwen pp512, that the first round is left out (see below).

RX 7900 XTX (gfx1100), r379 + #379 + 0001, `GGML_CUDA_MMB_FP4_PERM=0` (old) vs default (new) (`logs/gfx1100-mxpr.log`, `logs/gfx1100-mxpr-routed.log`):

| model | path | pp512 old -> new | pp2048 old -> new |
|---|---|---|---|
| Qwen3.8-27B MXFP4 | dense, default | 1172 -> 1223 / 1225 (+4.4 %) | 1155 / 1159 -> 1213 / 1212 (+4.8 %) |
| gemma-4-26B-A4B MXFP4_MOE | routed, `MMB_ROUTED=1` | 4426 / 4410 -> 5121 / 5098 (+15.6 %) | 4229 / 4230 -> 4920 / 4914 (+16.3 %) |

R9700 (gfx1201), the same patch on our r368 branch (`logs/r9700-mxab.log`, `logs/r9700-mxab-rev.log`):

| model | path | pp2048 old -> new |
|---|---|---|
| Qwen3.8-27B MXFP4 | dense, `MMB_TYPES=mxfp4 MMB_DENSE_TYPES=mxfp4` | 1131 / 1131 -> 1505 / 1508 (+33 %) |
| gemma-4-26B-A4B MXFP4_MOE | routed, `MMB_TYPES=mxfp4 MMB_ROUTED=1` | 4632 / 4661 -> 5033 / 5133 (+8.7 / +10 %) |

- **Stock vs old.** On gfx1100, stock r379 reads the same as the old path: Qwen pp2048 1132 / 1158 vs 1155 / 1159, gemma routed pp2048 4234 / 4234 vs 4229 / 4230. The first-round pp512 reads for stock and old Qwen (941, 1114) were low and noisy (+-17); we don't know the cause, so we left them out of the table. The second round reads 1171 / 1172, and new read 1223 / 1225 in both rounds.
- **Defaults.** On gfx1100 the default gain is the dense one. Since r376 the routed path is off by default there, so gemma's experts run on MMQ and the patch doesn't touch them. On RDNA4 the patch changes nothing by default: MXFP4 isn't in the RDNA4 MMB type mask. Decode isn't touched (MMB runs for prefill ubatches of 512 or more).
- **Routed MMB vs MMQ for MXFP4 on gfx1100 (data for #385, not part of this PR).** Your #385 note found the routed loss on the IQ4_XS shape and neutral on IQ4_NL. On this MXFP4 MoE it goes the other way: pp2048 MMQ (the r379 default) 4088 / 4096, stock routed MMB 4234 / 4234 (+3.5 %), routed with 0001 4920 / 4914 (+20 %). As your note says, it's a kernel-family switch, so the greedy text moves (MMQ `4927148bc1aa` / `390c75b8fdc3`, routed MMB `18a9ad24723c` / `07e744e5c0fc`). We haven't measured KLD between the two; we're happy to run it the way your GREEDY-PURITY calibration does if a per-type rule is of interest.
- **R9700, MMB vs MMQ.** With 0001, routed MMB is faster than MMQ on gemma: pp2048 MMQ 4809 / 4843 vs 5033 / 5133 (+4.7 % / +6.0 %). Dense MMQ is still faster on Qwen (1709 / 1680 vs 1505 / 1508), so the patch narrows the dense gap but doesn't close it.
- **R9700 base.** Those rows are from our r368 branch with the same 0001 on #379. We're glad to re-run them on r379 if you'd like the numbers on the release.

We're happy to re-run any of this on a build or settings you'd like, or to test any change you make to the patch.

**Logs.** `logs/gfx1100-mxpr.log` (+ `gfx1100-mxpr.sh`, `depth2.py`): the gfx1100 Qwen row, stock and old/new. `logs/gfx1100-mxpr-routed.log` (+ `gfx1100-mxpr-routed.sh`): the gfx1100 gemma row and the MMQ / stock routed arms. `logs/r9700-mxab.log` / `r9700-mxab-rev.log`: the R9700 rows and their MMQ arms.
