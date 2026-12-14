# PR #501 — resolved: PROMOTED into block `0006` at r517

The submission (`wip/rdna4-q80-exact-i8-dense-r511/` in PR #501, `@zhq445078388`) was assessed and **accepted**
(the submitted `mmb.cu` diff needed no code correction); it is folded into block `0006` as the **default-on**
RDNA4 exact per-32 `Q8_1 x Q8_0` INT8-WMMA dense prefill path at release `v19-8e821c729-r517`
(`tree 8447a0230d2f99b8237ead959406c9b6977eec86`, `tip 73cf3bf6e`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.007 amendment + block `0006` |
| the switches / census | `DIAGNOSTIC.md` §10.6 (`GGML_CUDA_MMB_Q80_I8[_GLU|_MIN_T]`) |
| the catalogue row | `ENVIRONMENT.md` §10.5 |
| the measured record | `benchmarks/2026-12-14-pr501-q80-i8-dense.md` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #501, `register`) |
| the engineering facts | `INVARIANTS.md` r517 |

## What was submitted

One file, `ggml/src/ggml-cuda/mmb.cu` (+648 / −5), against the r511/r516 blob `971085507` (the file blob was
unchanged since r511).  A native RDNA4 exact per-32 `Q8_1 x Q8_0` INT8-WMMA dense GEMM and fused dense
`gate+up+SwiGLU` tile: direct native 68-byte `block_q8_0` pair loader (zero rotation, zero weight-staging
buffer), bank-conflict-free `LD = 72` LDS, `J_MAJOR` scale reuse, per-graph cached exact MMQ D4 per-32
activation quantizer, exact per-32 integer products.  Default ON on RDNA4 behind
`GGML_CUDA_MMB_Q80_I8=0` / `GGML_CUDA_MMB_Q80_I8_GLU=0` / `GGML_CUDA_MMB_Q80_I8_MIN_T=128`, subordinate to
`GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_I8=1` and `GGML_CUDA_MMB_FP8=1`.

## What the delivery re-measured (gfx1201, 3x R9700, ROCm 10.2)

* Canonical prefill-logit gate on `Qwen3.8-27B Q8_0` against the recorded r516 base: **mean KLD 0.000000 /
  same-top-p 100.000 %**.
* Greedy hash `153 chars sha=d03d0bc727a8` (5,298-token prose, `-n 32`, `-ub 2048`) spans default /
  `Q80_I8=0` / `Q80_I8_GLU=0` / `MMB=0`; coherence `111 chars sha=7e6229b260f6` matches r516 exactly.
* `test-backend-ops -o MUL_MAT -p type_a=q8_0` **127/127**; the fold adds three cases that reach the arm
  (including partial M/T/K `m=193,n=257,k=320`), because the submission carried no op cases and the existing
  default cases could not reach it (census `gemms=3` on the new cases).
* Census non-vacuous and subordinate (`MMB_Q80_CENSUS gemms=397 dense=271 glu_pairs=63`; `MMB=0` reads
  `gemms=0 mmb_off=304`; `GLU=0` reads `glu=0 glu_pairs=0 dense=397`; `Q80_I8=0` silent; `I8=1` / `FP8=1`
  emit their own lines and win).
* Speed (`llama-bench -fa 1 -b 2048 -ub 2048 -r 3`, `ROCBLAS_USE_HIPBLASLT=0`): pp2048/pp4096 **+7.9 % /
  +7.7 %** (1 device), **+9.5 % / +9.0 %** (2 devices `-sm tensor`), **+8.1 % / +7.5 %** (3 devices); pp128 /
  pp256 **+28 % / +13 %**, decode flat.  The contributor's Windows absolute rates are theirs; the relative
  wins reproduce.
* gfx1100 / gfx1151 single-TU cross-compiles clean, 0 warnings; on `halo` (gfx1151) and `fingon` (gfx1100)
  the default text equals `GGML_CUDA_MMB_Q80_I8=0` and no `MMB_Q80_CENSUS` line is emitted (the generic
  non-RDNA4 MMB dense path still handles Q8_0 there).

The contributor's baseline claim (stock RDNA4 Q8_0 MMQ already runs `v_wmma_i32_16x16x16_iu8`) and their
per-32 vs per-256 silicon-floor ablation were read, not independently profiled; the delivery's oracles are
the purity, text, op and rate arms above.
