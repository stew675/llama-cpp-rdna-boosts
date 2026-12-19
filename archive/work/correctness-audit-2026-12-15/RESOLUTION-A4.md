# A4 resolution — `GGML_CUDA_MOE_KQ_F16` reverts to opt-in (r555, 2026-12-18)

> **Superseded at r565 by [`RESOLUTION-A4-EXACT.md`](RESOLUTION-A4-EXACT.md):** the r555 opt-in revert was a
> holding action; the exact INT8-WMMA k-quant default-on path now replaces it and keeps the old divergent f16 arm
> available behind `GGML_CUDA_MOE_KQ_F16=1`.  This file is kept as the r555 record.

**Item:** A4 of `AUDIT.md` / `AUDIT-r542.md` (default-on routed-expert f16 GEMM, accepted at r494 on an
unconfident flip point + direction argument; the audit asked for a confident-point KLD A/B or an explicit
decision).

**Finding.**  At confident in-domain points the exact-fallback A/B fails the 0.005 / 98.0 % limits:
* Qwen4-35B-A3B UD-Q4_K_XL (`prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x 8 chunks, ub 2048, 2 devices
  `-sm layer`, `ROCBLAS_USE_HIPBLASLT=0`, base PPL 2.0085): mean KLD **0.007674** / same-top-p **97.434 %**
  (same-kernel ubatch control 0.007690 / 97.067 %);
* all-Q6_K Qwen3.6-35B-A3B UD-Q6_K: **0.020436** / **97.886 %** (base PPL 1.4920);
* per-type sweep: Q4_K-only 0.007947 / 97.226 %, Q5_K-only 0.007760 / 97.397 %, Q6_K-only 0.002803 / 98.448 % on
  the Qwen4 file (down-only Q6_K) but the all-Q6_K point fails — no safe subset.

The r494 direction is confirmed against a BF16 reference of Qwen4-35B-A3B: int8 KLD 0.016493 / 96.029 % vs f16
0.015559 / 96.053 % (f16 is 0.00093 KLD closer to BF16; BF16 PPL 2.0061 vs 2.0085 / 2.0089).  The direction is
preserved on the opt-in arm; the delivery rule (a path over the exact-fallback limits is never a default)
requires the default to be the exact chain.

**Decision (per the session brief: revert the default when disabling restores passing numerics).**
`GGML_CUDA_MOE_KQ_F16` now defaults **off** (`=1` opts in; the exact int8 kernel for Q4_K/Q5_K + routed MMQ for
Q6_K is the default again, 0.000000 / 100.000 % against the fallback base).  The exact INT8-WMMA IQ/Q2_0 path
(`GGML_CUDA_MOE_KQ_I8_IQ`, default ON since r516) was decoupled from the f16 switch so the revert does not disable
it; verified 0.000000 / 100.000 % same-tree vs `I8_IQ=0`, census `f16=68/64/60 f16_glu=34/32/30` on Flash-Next
GSQ-RCO-IQ3_S.  The opt-in f16 arm keeps +8.8 % pp512 / +8.6 % pp2048 (`--lazy-mode off`, 2 devices; decode flat)
and its fused gate+up+SwiGLU, with the confident-point cost recorded.

Full measurements, reproduce commands and the r494 hunk-purity-vs-flip reconciliation:
`benchmarks/2026-12-18-moe-kq-f16-default-revert.md`; `INVARIANTS.md` r555; `DIAGNOSTIC.md` §53;
`ENVIRONMENT.md` §53; `patches/README.md` 261218.006; `WORKLOG.md` 261218.006.

**A1-A3, A5-A7 remain open** under `TODO` #474; this resolves A4 only.
