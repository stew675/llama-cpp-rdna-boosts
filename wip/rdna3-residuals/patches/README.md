# rdna3-residuals — backed-up campaign patches

Not delivery patches.  Nothing here is in `patches/` or applied by any release.  Each row names the source tree
and the sha256 of the file.

| file | what | status |
|---|---|---|
| `2026-12-30-r4b-kquant-routed-gfx1151-tmin.diff` | R4b candidate: `ggml_cuda_mmb_supported_mmid()` declines the routed `Q4_K`/`Q5_K`/`Q6_K` exact INT8-WMMA path on **RDNA3_5** (gfx1151) when `T < 1024`, so that band keeps stock routed-compact MMQ (the fused routed GLU inherits the same predicate through `ggml_cuda_mmb_supported_glu`); gfx1100 keeps its T>=512 win; no new env var.  sha256 `d84f774274e60f815ac752fff97b02043f6dfccaab10d66ac8fa246d9443510b` | **VALIDATED candidate, NOT folded** (fold is a maintainer decision; block `0016` owns `mmb.cu`): halo `ub512` pp512/2048/4096 -0.01/+0.22/-0.14 % (was -0.86/-0.81/-0.32 %), `ub2048` pp2048 +1.13 % / pp4096 +1.22 % retained; op matrix q4_K 181/181, q5_K 24/24, q6_K 24/24, fusion q4_K 170/170; greedy text on/off `141 chars sha=fcd324065c6d`; KLD `--ub 2048` **0.000000 / 100.000 %** (base PPL 6.9681); batched-bench rc 0; fingon census unchanged (q4k glu 31 / q5k gemm 39 at T~650); shlib 16/16 + faults clean both boxes; record `../results/r4b-routed-q4k-gfx1151-tuning.md` |

sha256:

```
d84f774274e60f815ac752fff97b02043f6dfccaab10d66ac8fa246d9443510b  2026-12-30-r4b-kquant-routed-gfx1151-tmin.diff
```
