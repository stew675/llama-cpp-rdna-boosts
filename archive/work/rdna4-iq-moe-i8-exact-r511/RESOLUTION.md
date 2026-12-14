# PR #499 — resolved: PROMOTED into block `0006` at r516

The submission (`wip/rdna4-iq-moe-i8-exact-r511/` in PR #499, `@zhq445078388`) was assessed and **accepted as
submitted** (no code correction was needed); it is folded into block `0006` as the default routed-expert IQ / Q2_0
path at release `v19-8e821c729-r516` (`tree c15d44534190f2fa29e979a7a703a8178c8df771`, `tip 3ff0c4859`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.005 amendment + block `0006` |
| the switch and census | `DIAGNOSTIC.md` §53 (`GGML_CUDA_MOE_KQ_I8_IQ`) |
| the pointer | `ENVIRONMENT.md` §53 |
| the measured record | `benchmarks/2026-12-14-pr499-iq-moe-i8.md` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #499, `register`) |
| the engineering facts | `INVARIANTS.md` r516 |

## What was submitted

One file, `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` (+1339 / −73), against r511 (the file blob `738948269` is unchanged
through r515).  An exact-integer `Q8_1 x {IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_0}` routed-expert INT8-WMMA path
on RDNA4: MMQ's Q8_1 quantization, exact integer grid/table codes, MMQ's accumulation order
`acc += ((float) iacc * ws) * yda`, fused gate+up+SwiGLU, J=32/J=64 tiles, default ON with
`GGML_CUDA_MOE_KQ_I8_IQ=0` as the A/B and `GGML_CUDA_MOE_KQ_F16_IQ=1` still selecting the r505 opt-in FP16 arm.

## What the delivery re-measured (gfx1201, 3x R9700, ROCm 10.2)

* Prefill-logit KLD against `GGML_CUDA_MOE_KQ_I8_IQ=0`: **0.000000 / 100.000 %** at J=32 and **-0.000000 / 100.000 %**
  at J=64 (max KLD `0.000049` at J=32, matching the submission's `0.000048`).
* One greedy hash across default / `I8_IQ=0` / `F16_J64=0` / `F16_GLU=0` / `F16=0`: `169 chars sha=f92f706b58d8`.
* `test-backend-ops -o MUL_MAT_ID -p 'type_a=(iq|q2_0)'`: 255/255.
* Census non-vacuous (`f16=94 f16_glu=47` across 3 devices vs `f16=0 f16_declined=94` with `I8_IQ=0`).
* `llama-bench` pp4096 **+24.6 %** at `-ub 512` and **+9.7 %** at `-ub 2048`, decode flat.
* gfx1100 / gfx1151 single-TU cross-compile clean, 0 warnings (new kernels are `RDNA4`-guarded and not selected there).

The submission's own 2x R9700 Windows arms (including the per-layer `max_abs=0` probe, which was not supplied as a
tool and not re-run here) are recorded as theirs in `README.md` and `CONTRIBUTORS.md`.
