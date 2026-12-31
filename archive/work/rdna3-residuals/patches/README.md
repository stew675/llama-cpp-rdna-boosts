# rdna3-residuals — backed-up campaign patches

Not delivery patches.  Nothing here is in `patches/` or applied by any release.  Each row names the source tree
and the sha256 of the file.

| file | what | status |
|---|---|---|
| `2026-12-31-r1-kquant-cublas-gfx1151-shape.diff` | R1 candidate: extends `ggml_cuda_should_use_mmq()` with `(ne0, ne1)` and adds `ggml_cuda_rdna3_5_kquant_cublas_shape()` (`ne11 >= 1536 && ne0 % 1024 == 512`), scoping the dense k-quant hipBLASLt route to **RDNA3_5 only** and that K residue (Glimmer K=6656/19968 +15 %, Flash-Next K=2560 +1 %, Qwen4 K=2048/4096 and Glimmer K=4096 excluded); `mm.cu` BF16 compute type on the same predicate; `mmb.cu` passes K/M so dense exact INT8-WMMA and the route agree; no new env.  sha256 `01c0e8f283d53f7933c5487fbe106166bf0ba733dd65cc412a3103601cdaec02` | **VALIDATED candidate, NOT folded** (block `0006`/`0012` fold decision; halo record `results/r1-kquant-cublas-gfx1151-shape.md`): halo prefill A/B Glimmer +15.4 % pp2048 / +14.4 % pp4096, Flash-Next +0.6/+1.1 %, Qwen4 neutral; KLD family-switch 0.000453/99.055 % PASS, control 0.000000/100.000; text identical all packs; width probe PASS maxdiff 0; MUL_MAT 4132/4132; gfx1100 route unchanged |
| `2026-12-31-r2b-shexp-q8-small-m-co-launch.diff` | R2b candidate: 2-line `mmvq.cu` admit of `small_m` Q8_0 in the router+shared-expert-down co-launch (`(!small_m || type == Q8_0)` and pass `small_m` to `mul_mat_vec_q_ksplit_router_topk`), so the gfx1100 MTP draft `blk.48.ffn_down_shexp` Q8_0 T=1 packs into the co-launch (was 4/4 declined via `small_m=1`).  sha256 `e7176406d0931dfbbd83281e80e5882769e5a70f13b6be69c0041f33e05713e4` | **VALIDATED reach candidate, NOT folded** (record `results/r2-moe-reach-residuals.md`): clean r707 event census shows main IQ4_NL co-launch `81 co-launched, 0 declined`, draft `blk.48` Q8_0 T=1 `4 declined`; candidate makes it `0 declined` (6/6 co-launched), `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` 0 mismatched words, greedy text `82 chars sha=7a8734a9f1a6` default == `SHEXP_DOWN=0`; timing below host-stream noise (53.8/59.9 vs 59.4/59.2 t/s) so no default-win claim |
| `2026-12-30-r4b-kquant-routed-gfx1151-tmin.diff` | R4b candidate: `ggml_cuda_mmb_supported_mmid()` declines the routed `Q4_K`/`Q5_K`/`Q6_K` exact INT8-WMMA path on **RDNA3_5** (gfx1151) when `T < 1024`, so that band keeps stock routed-compact MMQ (the fused routed GLU inherits the same predicate through `ggml_cuda_mmb_supported_glu`); gfx1100 keeps its T>=512 win; no new env var.  sha256 `d84f774274e60f815ac752fff97b02043f6dfccaab10d66ac8fa246d9443510b` | **VALIDATED candidate, NOT folded** (fold is a maintainer decision; block `0016` owns `mmb.cu`): halo `ub512` pp512/2048/4096 -0.01/+0.22/-0.14 % (was -0.86/-0.81/-0.32 %), `ub2048` pp2048 +1.13 % / pp4096 +1.22 % retained; op matrix q4_K 181/181, q5_K 24/24, q6_K 24/24, fusion q4_K 170/170; greedy text on/off `141 chars sha=fcd324065c6d`; KLD `--ub 2048` **0.000000 / 100.000 %** (base PPL 6.9681); batched-bench rc 0; fingon census unchanged (q4k glu 31 / q5k gemm 39 at T~650); shlib 16/16 + faults clean both boxes; record `../results/r4b-routed-q4k-gfx1151-tuning.md` |

sha256:

```
d84f774274e60f815ac752fff97b02043f6dfccaab10d66ac8fa246d9443510b  2026-12-30-r4b-kquant-routed-gfx1151-tmin.diff
01c0e8f283d53f7933c5487fbe106166bf0ba733dd65cc412a3103601cdaec02  2026-12-31-r1-kquant-cublas-gfx1151-shape.diff
e7176406d0931dfbbd83281e80e5882769e5a70f13b6be69c0041f33e05713e4  2026-12-31-r2b-shexp-q8-small-m-co-launch.diff
```
