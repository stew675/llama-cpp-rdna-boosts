# PR #529 — resolved: PROMOTED into block `0006` at r532, **RDNA4-scoped**

The submission (`wip/fix-mmb-bf16-q50-exact-i8-r527/` in PR #529, `@zhq445078388`) was assessed,
**accepted** and folded at release `v19-8e821c729-r532` (`base 8e821c729`, default tree
`32f296b87f2671b52f68353abeb079e78be9d174`, optional tree `489c4b3de768a7cf6b3e89e176f426342736cb05`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261215.009 amendment + block `0006` |
| the switches / census | `DIAGNOSTIC.md` §10.8 (`GGML_CUDA_MMB_Q50_I8[_GLU|_MIN_T]`) |
| the catalogue row | `ENVIRONMENT.md` §10.7 |
| the measured record | `benchmarks/2026-12-15-pr529-q50-i8-dense.md` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #529, `register`) |
| the engineering facts | `INVARIANTS.md` r532 |
| the deferred RDNA3/3.5 work | `wip/rdna3-mmb-bf16-precision/README.md` |

## What was submitted

A one-commit patch (`ggml/src/ggml-cuda/mmb.cu` `+575/-2`, `tests/test-backend-ops.cpp` `+1`) against the r527
tree (`11718c9d8415`), adding RDNA4 exact per-32 `Q8_1 x Q5_0` INT8-WMMA dense GEMM
(`mmb_q50_exact_gemm_kernel<128,128>` / `<64,64>`) and fused `gate+up+SwiGLU` (`mmb_q50_exact_glu_kernel`),
reusing PR #501's exact per-32 `Q8_1` activation quantizer/cache; kill switches `GGML_CUDA_MMB_Q50_I8` (default
1), `_Q50_I8_GLU` (default 1), `_Q50_I8_MIN_T` (default 128); census `MMB_Q50_CENSUS` under
`GGML_CUDA_MMB_LOG=1`.

## Assessment

The code needed **no functional correction** and its core claims reproduce on gfx1201 / ROCm 10.2 at the
contributor's own point (`ctx 2048 / chunks 8 / -ub 2048`, corpus `prompts/kld-corpus-35b-in-domain.txt`, 18.08
GiB Q5_0 requant = 505 Q5_0 tensors + Q6_K `output.weight`):

- **Premise**: r531 default vs `GGML_CUDA_MMB=0` = **mean KLD 0.016190 / same-top-p 97.654 %** (base PPL 2.4852,
  base sha256 `648fcb27...`) — exactly the submitted numbers; FAIL against 0.005 / 98.0 %.
- **Fix**: r532 default vs the same base **-0.000000 / 100.000 %**; fused-vs-unfused (`Q50_I8_GLU=0`, chunks 4)
  **-0.000000 / 100.000 %**; canonical Q8_0 point 0.000000 / 100.000 %.
- **Op oracle**: `MUL_MAT q5_0` **67/67** default (`gemms=4 dense_128=1 dense_64=3`) and **67/67** at
  `MIN_T=16` (`gemms=9`), `MUL_MAT_FUSION q5_0` 1/1 (`glu_pairs=1`), `MUL_MAT q8_0` 127/127, `iq4_nl` 97/97,
  `MUL_MAT_ID` 1527/1527.
- **Speed** (2 interleaved rounds, pp512/2048/4096, `-ub 2048`): r531 BF16 1147/1235/1212, MMQ 1449/1460/1435,
  r532 exact **1568/1584/1541 t/s** = **+36.7 / +28.3 / +27.1 %** vs r531 and +8.2 / +8.5 / +7.4 % vs MMQ.
  The vs-BF16 claim reproduces; the vs-MMQ row is smaller than the submission's +30 % because local ROCm 10.2
  MMQ is faster than their ROCm 10.0 baseline, not because the kernel is slower.

## What the fold changed (the RDNA4 scoping decision)

The submission only **intercepted ahead of** the old path: it left `Q5_0` in the RDNA4 `mmb_dense_tmask()` /
`mmb_wtype_mask()`, so the known-failing 7-bit BF16 tile stayed reachable (`GGML_CUDA_MMB_Q50_I8=0`, the opt-in
`MMB_I8`/`MMB_FP8` arms, `M < 16`, a raised `MIN_T`, alignment declines).  The fold therefore **removes `Q5_0`
from the RDNA4 generic MMB weight-type and dense sets** and adds a `mmb_dense_type_ok()` RDNA4 guard:
`GGML_CUDA_MMB_Q50_I8=0` now restores stock MMQ, not the BF16 tile, and every declined shape falls to MMQ.
The submission's one test case (`MUL_MAT_FUSION q5_0`) was kept, and four `MUL_MAT type_a=q5_0` cases were added
(its 63/63 `MUL_MAT q5_0` default was below `min_t=128` and never reached the new kernels).

**RDNA3/RDNA3_5 were measured and deliberately left unchanged.**  The same defect reproduces on gfx1100
(`fingon`) and gfx1151 (`halo`) — 0.015982 / 96.848 % vs `MMB=0` on both (base PPL 2.5097) — and the generic
BF16 dense path there also covers every other quant type (Q6_K `output.weight` alone leaves 0.002015 / 97.923 %
on this file; excluding Q5_0 and Q6_K reads -0.000005 / 100.000 %).  Routing Q5_0 to MMQ would cost -0.9 / -3.5
/ -3.4 % on gfx1100 and -19.8 / -8.7 / -8.9 % on gfx1151.  The maintainer's decision (2026-12-15) is that r532
is **RDNA4-scoped** and both gfx11 findings are carried in the new campaign `wip/rdna3-mmb-bf16-precision/` for a
follow-up session on those architectures directly.

## What was verified

gfx1201 / ROCm 10.2 on the r532 tree (`32f296b87...`): `validate-set.sh` OK; whole-set `all` build clean;
`check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` ok;
`check-windows-paths.sh` safe; `gate-optional-build.sh` gate 47 PASS on optional tree `489c4b3de...`;
coherence `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits` 0.000000 / 100.000 %; Q5_0 point
-0.000000 / 100.000 % (default and `Q50_I8=0`); `gate-mmb-fp8.sh --skip-kld` and `gate-mmb-i8.sh --skip-kld`
PASS; GPU-fault scan clean.  The contributor's Windows/gfx1201 arms remain theirs.
