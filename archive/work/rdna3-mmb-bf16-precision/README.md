# RDNA3 / RDNA3.5 MMB generic-dense BF16 precision debt

**Status: RESOLVED at r556 (2026-12-18) — archived 2026-12-18.**  The non-RDNA4 generic BF16 MMB dense path
is now **opt-in** (`GGML_CUDA_MMB_DENSE=1` restores the pre-S10 path; `GGML_CUDA_MMB_DENSE_TYPES=<csv>` selects
individual types).  `mmb_dense_flag()` defaults false on every arch and `mmb_dense_tmask()` returns 0 on
non-RDNA4 instead of `~0ull`; the default on gfx1100/gfx1151 is the exact MMQ/BLAS chain.  Confident-point
verification on both boxes: default vs same-tree `GGML_CUDA_MMB=0` **-0.000005 / 100.000 % PASS**, opt-in
`GGML_CUDA_MMB_DENSE=1` preserves the recorded cost **0.015982 / 96.848 %** (the failure below); the cost is
pp512/2048/4096 -1.9 / -3.6 / -3.5 % on gfx1100 and -23.1 / -7.4 / -8.0 % on gfx1151 (`--lazy-mode off`).
Recorded in `benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`, `archive/work/correctness-audit-2026-12-15/RESOLUTION-A8.md`,
`INVARIANTS.md` r556, `DIAGNOSTIC.md` §10.2/§10.3 and `ENVIRONMENT.md` §10.2/§10.7/§10.8; raw logs in
`logs/` here.  This campaign existed because the r532 Q5_0 precision fix (contributor PR #529) was deliberately
**scoped to RDNA4**; the measurements below are the original debt record.

**Follow-up resolved at r557:** Option B landed as the default-on exact per-32 `Q8_1 x INT8-WMMA` dense path
on gfx1100/gfx1151 (Q5_0/Q8_0/IQ4_NL/IQ3_S, gfx11 16-byte WMMA fragment); see
[`../rdna3-mmb-exact-dense/`](../rdna3-mmb-exact-dense/README.md) and `INVARIANTS.md` r557.

## What happened (2026-12-15, r532)

PR #529 replaced RDNA4's default 7-bit-BF16 Q5_0 dense tile with an exact per-32 `Q8_1 x Q5_0` INT8-WMMA path
(`mmb_q50_i8_supported_mm` + `mmb_q50_exact_gemm_kernel` / `mmb_q50_exact_glu_kernel`) and removed Q5_0 from the
RDNA4 `mmb_wtype_mask()` / `mmb_dense_tmask()` sets (with a `mmb_dense_type_ok` RDNA4 guard), so every Q5_0
dense shape RDNA4 declines falls back to stock MMQ.  On RDNA3/RDNA3_5 the pre-existing path is unchanged:
`mmb_dense_flag()` defaults **on** for non-RDNA4 and `mmb_dense_tmask()` returns `~0ull` there, so the generic
`mmb_dense_kernel` WTYPE 13 (`mmb_dq_row_q5_0`, weights and activations dequantized to BF16) still serves Q5_0
(and every other quantized type).  That path is **wrong** on both gfx11 architectures too.

## Finding 1 — Q5_0 BF16 dense (measured on both gfx11 boxes)

Model: `Qwen3.8-27B-Q5_0.gguf` (requantized from `Qwen3.8-27B-Q8_0.gguf` with
`llama-quantize --allow-requantize ... Q5_0`: 18 971 682 784 bytes = 18 082.32 MiB = 5.5520 BPW; 505 tensors
Q5_0, `output.weight` Q6_K, the rest F32 — the same 18.08 GiB composition the contributor used).

Point: `-c 2048 --chunks 8 -ub 2048`, corpus `prompts/kld-corpus-35b-in-domain.txt`, `ROCBLAS_USE_HIPBLASLT=0`,
1 device, base arm `GGML_CUDA_MMB=0` (stock MMQ).  Base PPL **2.5097**, base sha256
`1a152bba60004ceb19c602d676b2e0fa2c37f045219ec314436645385bee3b81` (identical on gfx1100 and gfx1151).

| box | r531 default vs `MMB=0` | limit |
|---|---|---|
| gfx1100 (`fingon`, RX 7900 XTX) | mean KLD **0.015982**, same-top-p **96.848 %** | 0.005 / 98.0 % — **FAIL** |
| gfx1151 (`halo`, Strix Halo) | mean KLD **0.015982**, same-top-p **96.848 %** | 0.005 / 98.0 % — **FAIL** |

The failure is the same magnitude as RDNA4's (0.016190 / 97.654 % on the same point with the gfx1201 base,
PPL 2.4852; the RDNA4 and gfx11 MMQ bases differ slightly, as expected from the per-arch MMQ kernels).

**Fix that proved Q5_0 exact on both (measured, then reverted from the delivery):** removing Q5_0 from the MMB
weight-type set on those boxes makes Q5_0 GEMMs fall to stock MMQ.  With Q5_0 **and** Q6_K excluded from
`GGML_CUDA_MMB_TYPES` the same point reads mean KLD **-0.000005 / 100.000 % PASS** on both boxes; the Q5_0 part
of the divergence is gone.

### Measured cost of that fix (and why it was not shipped here)

Routing Q5_0 dense to MMQ on gfx11 costs prefill rate on this 27B Q5_0 model (2 interleaved rounds,
`llama-bench -ngl 99 -fa 1 -p 512,2048,4096 -n 0 -b 2048 -ub 2048 -r 3 -t 8`, `ROCBLAS_USE_HIPBLASLT=0`):

| box | r531 (BF16 MMB Q5_0) pp512 / 2048 / 4096 | MMQ fallback | delta |
|---|---:|---:|---:|
| gfx1100 `fingon` | 1237 / 1317 / 1300 t/s | 1226 / 1270 / 1256 | -0.9 / -3.5 / -3.4 % |
| gfx1151 `halo` | 501 / 493 / 487 t/s | 402 / 450 / 444 | **-19.8 / -8.7 / -8.9 %** |

That regression plus the fact that the properly validated fix should be driven on those boxes is why r532 left
them unchanged.  For reference, on RDNA4 the exact path is **+36.7 / +28.3 / +27.1 %** over r531's BF16 Q5_0
path and +8.2 / +8.5 / +7.4 % over MMQ on one R9700.

## Finding 2 — the generic BF16 MMB dense path is wider than Q5_0 on RDNA3/3.5 (pre-existing, separate)

`mmb_dense_flag()` is true by default on non-RDNA4, so `mmb_dense_kernel`'s BF16 dequant path serves **every**
quantized type there (Q8_0, Q6_K, Q5_K, Q4_K, Q4_1, Q5_1, Q3_K, IQ*, MXFP4, NVFP4, ...).  On the same mixed
Q5_0 file above, with Q5_0 already routed to MMQ, the **`Q6_K output.weight`** GEMM alone leaves a residual
against `GGML_CUDA_MMB=0`: mean KLD **0.002015** (under the 0.005 mean limit) and same-top-p **97.923 %**
(**under** the 98.0 % floor by 0.077) on both gfx1100 and gfx1151.  Excluding Q6_K as well removes it
(`-0.000005 / 100.000 %`, see above).  This is pre-existing and outside PR #529; it must be decided on its own
(a per-type audit of every RDNA3/3.5 generic dense type, or an exact kernel per type, or a documented
acceptance with a re-calibrated limit — the maintainer's call).

## Finding 3 — IQ3_S dense is the same class, and the RDNA4 exact kernel already exists (r533)

PR #530 (r533) landed the RDNA4 exact per-32 `Q8_1 x IQ3_S` INT8-WMMA dense path
(`mmb_iq3s_i8_supported_mm` + `mmb_iq3s_exact_gemm_kernel<128,128>/<64,64>` + `mmb_iq3s_exact_glu_kernel`,
`GGML_CUDA_MMB_IQ3S_I8[_GLU|_MIN_T]`, `MMB_IQ3S_CENSUS`).  On RDNA4 the failing BF16 dense IQ3_S path
(0.031992 / 96.579 % vs MMQ on a 27B IQ3_S requant; 0.011106 on UD-IQ3_S) is replaced and `IQ3_S` is removed
from the RDNA4 `mmb_dense_tmask()` with a `mmb_dense_type_ok()` guard.  **Non-RDNA4 is unchanged**: there
`mmb_dense_flag()` defaults true and `mmb_dense_tmask()` is `~0ull`, so the generic BF16 dense tile still
serves IQ3_S (and the rest of the quantized types) -- the same class as Finding 1/2.  The RDNA4 kernel is not
directly reusable on gfx11 for the same reason as Q5_0 Option B (the gfx11 WMMA fragment layout differs); a
follow-up on these boxes should decide IQ3_S together with Q5_0 and Q6_K.  Measured on gfx1100/gfx1151 at
r533: the change **compiles and is inert** (`MUL_MAT type_a=iq3_s` 60/60, census `gemms=0 non_rdna4=3`).

## What a fix touches

All in `ggml/src/ggml-cuda/mmb.cu` (block `0006`) unless an exact kernel is added:
- `mmb_wtype_mask()` / `mmb_dense_type_ok()` / `mmb_dense_tmask()`: the non-RDNA4 mask currently includes
  `Q5_0` via `Q4Q5` and every type via `dense_flag()`; a RDNA3/3.5 Q5_0 fix needs either the non-RDNA4 set
  trimmed per-type (and the routed `mmb_routed_kernel_dispatch` / `mmb_routed_glu_kernel_dispatch` Q5_0
  branches considered too) or a new exact path.
- **Option A (cheap, loses perf):** route Q5_0 (and decide Q6_K/every other type) to MMQ on non-RDNA4; costs
  the table above.
- **Option B (exact, new kernel):** a gfx11 exact per-32 `Q8_1 x Q5_0` INT8-WMMA kernel.  gfx11 has the
  non-`gfx12` builtin `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` (see `mma.cuh` `AMD_WMMA_256B_AVAILABLE`),
  but its fragment layout is the 16-byte/gfx11 one rather than the 8-byte gfx12 `mmb_fp8_v2i` layout the
  RDNA4 kernel uses, so the LDS packing/loader in `mmb_q50_exact_gemm_kernel` must be re-derived against the
  gfx11 WMMA fragment map (and a fused `gate+up+SwiGLU` lane, if wanted).  It can reuse PR #501's exact per-32
  `Q8_1` activation quantizer/cache (`mmb_q80_i8_activation`).  Needs validation on gfx1100 and gfx1151:
  `gate-prefill-logits` vs `MMB=0`, one greedy hash, `test-backend-ops` Q5_0 both tile geometries, and
  `llama-bench` vs the r531 BF16 path.
- The exact Q5_0 predicate/knobs/census already exist in the tree (`mmb_q50_i8_supported_mm`,
  `GGML_CUDA_MMB_Q50_I8[_GLU|_MIN_T]`, `MMB_Q50_CENSUS`); only the arch gate/CC check, fragment layout and
  policy are gfx11 work.

## Reproducing

Both boxes were used remotely on 2026-12-15; source trees were restored clean afterwards.  The Q5_0 model and
the gate scripts may still be present at `~/models/Qwen3.8-27B-Q5_0.gguf` and `~/gate529/` on each box (remove
or re-copy if not; the model is 18 971 682 784 bytes).

1. Build the r531 tree (or the r532 tree for the unchanged non-RDNA4 behaviour) in `~/llama-scratch`
   (`build-rocm`, ccache warm, `GPU_TARGETS=gfx1100` on fingon / `gfx1151` on halo).  **If you sync files with
   `rsync -a`/`git archive`, touch the changed sources before `cmake --build`** — archive mtimes go backwards
   and make skips the rebuild.
2. Record the MMQ base and compare: on the r531 tree,
   `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 gate-prefill-logits.sh --base-dir ~/gate529/base \
    --model ~/models/Qwen3.8-27B-Q5_0.gguf --ppl ~/llama-scratch/build-rocm/bin/llama-perplexity \
    --corpus ~/gate529/prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 2048 --ab "GGML_CUDA_MMB=0"`
   reads 0.015982 / 96.848 % FAIL on both.
3. To separate the Q6_K residual: the same compare with
   `--candidate-env "GGML_CUDA_MMB_TYPES=iq4_nl,iq3_s,iq4_xs,iq3_xxs,q8_0,q5_1,q3_k,q4_k,q5_k,q4_0,q4_1,mxfp4,nvfp4,iq2_s,iq2_xs,iq2_xxs"`
   reads -0.000005 / 100.000 % PASS.
4. `test-backend-ops -o MUL_MAT -p 'type_a=q5_0'` is 67/67 both ways; `MUL_MAT_FUSION -p 'type=q5_0'` 1/1.

Record: `WORKLOG.md` 261215.009; `benchmarks/2026-12-15-pr529-q50-i8-dense.md`;
`INVARIANTS.md` r532; `patches/README.md` block `0006` and its 261215.009 amendment.
