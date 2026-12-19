# A4 resolution — exact INT8-WMMA k-quant routed-expert path default ON (r565, 2026-12-18)

**Item:** A4 of `AUDIT.md` / `AUDIT-r542.md` (`GGML_CUDA_MOE_KQ_F16`, the routed-expert f16 GEMM for Q4_K / Q5_K / Q6_K).
The r555 holding action reverted the divergent f16 kernel to opt-in (`=1`) because its confident-point
exact-fallback A/B failed the 0.005 / 98.0 % limits (0.007674 / 97.434 % on Qwen4-35B-A3B UD-Q4_K_XL;
0.020436 / 97.886 % on all-Q6_K Qwen3.6-35B-A3B).  A4 is now superseded by an exact default-on path in the
same spirit as the r564 A1 resolution.

**Fix (blocks `0006` + `0012`).**  `mmq-moe-kq-f16.cu` gains an exact-integer `mkqk_*` INT8-WMMA family for the
routed-expert Q4_K / Q5_K / Q6_K experts, modelled on the exact IQ/Q2_0 `mkqi_*` family already there:
* exact 32-element `quantize_mmq_q8_1` activation quantization, with the reference DS4 half2 `(d, sum)` pair
  stored for Q4_K/Q5_K and the D4 float `d` for Q6_K (same reduction order for `sum_q`);
* register-resident weight codes and scale pairs; Q4_K/Q5_K use `mkqf_q4k_scales`'s exact half2 scale pair and
  the `sum += dmA.x*dsB.x*float(C); sum += dmA.y*dsB.y;` order, Q6_K uses signed `(q-32)` int8 codes and
  `sum += (float(C) * (float(sc) * float(d))) * d_y`, both via `v_wmma_i32_16x16x16_iu8`;
* J=32/J=64 non-GLU tiles and a fused gate+up+SwiGLU kernel (the exact k-quant GLU uses J=32 and 8 gate + 8 up
  waves at 128 rows/WG; `GGML_CUDA_MOE_KQ_F16_GLU=0` remains its A/B arm).

The exact k-quant path is default ON on RDNA4.  `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` disables it (and the in-mmq int8
kernel) and restores stock routed MMQ for all three types; `GGML_CUDA_MOE_KQ_GEMM_CHECK=1` also keeps the old
Q4_K/Q5_K bit-for-bit check arm (new path off, old checker runs).  `GGML_CUDA_MOE_KQ_F16=1` still selects the old
divergent f16 k-quant arm ahead of the exact path; unset/`=0` now means the exact fast path, not the old chain.
`GGML_CUDA_MOE_KQ_I8_IQ=0`, `GGML_CUDA_MOE_KQ_F16_IQ=1` and `GGML_CUDA_MOE_KQ_F16_J64=0` keep their meanings
(the last also gates the exact k-quant non-GLU J=64 tile).  No new environment variable and no block change were
introduced; block `0012` only carries the three updated `mmq.cu` comments.

**Verification (folded tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, derived tip `b547ebf67`).**
* Confident Qwen4-35B-A3B UD-Q4_K_XL point (`prompts/kld-corpus-35b-in-domain.txt`, `-c 2048 --chunks 8 -ub 2048`,
  `--device 0,1 -sm layer`, `ROCBLAS_USE_HIPBLASLT=0`): default vs exact-chain base **0.000000 / 100.000 % PASS**;
  `GGML_CUDA_MOE_KQ_F16=1` still reproduces **0.007674 / 97.434 % FAIL**.
* all-Q6_K Qwen3.6-35B-A3B UD-Q6_K point: default vs base **0.000000 / 100.000 % PASS**.
* Qwen3.8-Flash-Next GSQ-RCO-IQ3_S exact IQ control (`-c 2048 --chunks 2 -ub 2048 --device 0,1,2 -sm layer`):
  default vs `GGML_CUDA_MOE_KQ_I8_IQ=0` **0.000000 / 100.000 % PASS**.
* `test-backend-ops -o MUL_MAT_ID`: **1617/1617**; `test-logits-width-probe` Qwen4 UD-Q4_K_XL P=1024 ub=512:
  flat and boundary **PASS, worst maxdiff 0**.
* Greedy 256 tokens: Qwen4 default == `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` == `GGML_CUDA_MOE_KQ_F16_GLU=0`
  (`1070 chars sha=20aff136f206`); Qwen3.6 all-Q6_K default == disabled (`859 chars sha=0e1e59e500e8`);
  MTP plain == `draft-mtp` n64 (`251 chars sha=c3edb08344b5`).
* Census (`Qwen4`, 5246-token prefill): default `f16=126/108 f16_declined=0 f16_glu=63/54 int8=0`; `GLU=0`
  `f16_glu=0`; disabled `f16=0 f16_declined=126/108 mmq_j=63/54 mmq_other=126/108`.  `GEMM_CHECK=1` logged
  Q4_K/Q5_K calls with 0 differing values (the existing checker).
* Canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**; whole-set `all` build rc 0;
  `validate-set.sh` PASS; `check-rung-file-sets.py --old v20-c4b6890f8-r564` 0 unexplained / 0 moved;
  `check-block-closure.py` 0; `check-block-syntax.py` 66 == ratchet; `check-shlib-symbols.sh` 16/16;
  `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean.  `mmq-moe-kq-f16.cu` also compiles clean for gfx1100 and
  gfx1151 (the new path is RDNA4-gated; no non-RDNA4 runtime change).
* Performance (`llama-bench -p 512,2048 -n 64 -r 5 -t 8 --lazy-mode off`, 2 devices `-sm layer -fa 1`, Qwen4
  UD-Q4_K_XL): r564 exact chain **4263.20 / 4295.32 t/s**, new exact default **4489.48 / 4506.67 t/s**
  (**+5.3 % / +4.9 %**), old opt-in `GGML_CUDA_MOE_KQ_F16=1` **4651.99 / 4683.83 t/s** (current exact default is
  **-3.5 % / -3.8 %** below the old divergent arm, the cost of exactness; decode flat 77.4-77.7 t/s).
  `llama-batched-bench -npp 512 -ntg 128 -npl 1,4,8`: new default PP 3897/4084/4092 vs disabled 3053/3720/3776
  and old f16 3978/4225/4310 t/s, TG flat/within noise at every batch.

Full record: `benchmarks/2026-12-18-moe-kq-f16-exact-default.md`; `INVARIANTS.md` r565; `DIAGNOSTIC.md` §53;
`ENVIRONMENT.md` §53; `patches/README.md` 261218.029; `WORKLOG.md` 261218.029.

**A2-A3 and A5-A6 remain open** under `TODO` #474; this resolves A4 only.
