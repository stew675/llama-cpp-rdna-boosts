# Mixed-architecture q8 all-reduce wire (TODO #495, r663)

**Date** 2026-12-27.  **Tree** `0e481ed60689f90ed7303c5452b7f9ab5f9da32a` (release `v20-9c6a37dab-r663`,
derived tip `fe4ddc0af`).  **Hardware** gfx1201 (3 x R9700) and the gfx1036 iGPU, ROCm 10.2; mixed pair
gfx1036 + gfx1201 (`HIP_VISIBLE_DEVICES=3,0`, `LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1`).

## What landed

`GGML_CUDA_ALLREDUCE=q8ce` now works on a mixed-architecture `-sm tensor` split through the collective module
`libggml-multi-ar.so` (ABI **3**).  The q8_0/Hadamard kernels moved out of `ggml-cuda.cu` into the shared
`ggml/src/ggml-cuda/allreduce-q8.cuh`; the two q8 copy-engine forms (2-rank single exchange and N-rank
reduce-scatter + all-gather) are shared raw entries in `allreduce-hip.cu`.  The delivery's homogeneous q8ce chain and
the module both call the same implementation, so they cannot drift.  ABI 3 adds
`ggml_multi_ar_set_wire(handle, 0|1)`; `GGML_CUDA_ALLREDUCE=q8ce` selects the module's q8 wire for its large-tensor
forms, while decode-sized tensors stay on the module's bf16 pipeline (the same boundary the homogeneous chain's
copy-engine arm uses: `ggml_cuda_ar_ce_q8_min_bytes`).  `mixedce` has no cross-backend q8_0 add, so without the
module a mixed split prints one WARN and uses its bf16 wire (a downgrade, never a failure).  The module's q8 shape
fallback (`ne % 32 != 0` or too many ranks) also logs once and downgrades to bf16.

## Validation (tree `0e481ed60689f90ed7303c5452b7f9ab5f9da32a`, derived tip `fe4ddc0af`)

- `scripts/validate-set.sh` PASS: strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within
  ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 5 new (4 defines in the new header +
  1 env reading), hub-header churn 0, credit 0 debt, numeric policy 63 rows.
- Whole-set `all` build rc 0 at the release tree on gfx1201 (and gfx1100/gfx1151/gfx1036 module cross-compile
  verified: `llvm-objdump --offloading` reads `gfx1036 gfx1100 gfx1151 gfx1201`).
- `scripts/gate-mixed-q8-wire.sh` (gate **90**) PASS 34/34:
  - homogeneous module oracle (2 x gfx1201): delivery `q8ce` == module `q8ce` exactness KLD **-0.000000 /
    100.000 %** at 2 ranks (single exchange) and **-0.000001 / 100.000 %** at 3 ranks (N-rank form; the 1e-6
    run-to-run self-noise is also present on the pre-change build and on same-env self-tests, so the gate uses
    |KLD| <= 0.000002 / top-p 100 %); census q8 single and N-rank form lines, teardown `the 8-bit wire ran: 62
    call(s)` / bf16 control silent, both at exit 0;
  - mixed pair gfx1036 + gfx1201: `transport=multi-ar (libggml-multi-ar.so, ABI 3, q8ce 8-bit (LOSSY, opt-in)
    wire)`, `all-reduce: q8ce 2-rank single-exchange arm`, `the 8-bit wire ran: N call(s)` N > 0, no decline or
    downgrade WARN; bf16 control names `ABI 3, bf16 wire` and prints no q8 line; `AR_CE_SINGLE=0` logs the
    N-rank q8 form; `GGML_CUDA_AR_MODULE=0` logs the q8-unavailable WARN, `transport=mixedce`, bf16 census,
    exit 0;
  - `scripts/gate-module-bytes.sh --wire q8` on the mixed pair: 1,048,576 elements of the q8 single-exchange
    form, `ranks-identical differing=0`, `matched 1048576, neither 0 (worst |err| 0.000e+00)` against the exact CPU
    q8_0/Hadamard expectation; bf16 control also PASS (65536 pipeline elements, neither 0).  The probe now drains
    each device before its device-to-host readback (the module leaves its kernel queued on its own stream; the old
    read raced the 4 MB q8 kernel and returned the input partial for unwritten blocks).
  - GPU journal clean over the gate window.
- Mixed-pair prefill-logit cost (Qwen3.5-4B Q8_0, `ctx 512 x 1`, `-sm tensor`, pin `ROCBLAS_USE_HIPBLASLT=0`,
  base arm bf16 module vs candidate `GGML_CUDA_ALLREDUCE=q8ce`): mean KLD **0.000640**, same-top-p **98.824 %**
  (base PPL 5.9856) -- inside the 0.005 / 98.0 % limits.
- Canonical homogeneous `gate-prefill-logits.sh` against the recorded r662 base: **0.000000 / 100.000 %** PASS.
- Coherence Qwen3.5-4B Q8_0 3-GPU tensor `111 chars sha=7e6229b260f6`; `check-gen-docs.sh` OK;
  `check-shlib-symbols.sh` 16/16 on build-rocm and 33/33 on the dynamic-loading build-dl;
  `check-offline-tests.sh` PASS (4 environment-exempt); GPU journal clean.

## Rate (llama-bench, 3 interleaved rounds, pinned `ROCBLAS_USE_HIPBLASLT=0`)

Homogeneous dynamic-loading build (build-dl, 2 x R9700, Qwen3.8-27B Q8_0, `-sm tensor -ts 1/1`,
`-p 2048 -n 64 -r 3`):

| arm | pp2048 t/s | tg64 t/s |
|---|---:|---:|
| default (`auto`) | 2665.32 ± 24.28 | 36.07 ± 0.10 |
| `GGML_CUDA_ALLREDUCE=ce` | 2658.35 ± 13.85 | 35.96 ± 0.11 |
| `GGML_CUDA_ALLREDUCE=q8ce` (delivery) | **2724.09 ± 17.61** | 35.93 ± 0.11 |
| `GGML_CUDA_AR_MODULE=force` (bf16) | 2641.76 ± 37.76 | 36.02 ± 0.15 |
| `GGML_CUDA_AR_MODULE=force GGML_CUDA_ALLREDUCE=q8ce` | **2741.23 ± 19.68** | 35.99 ± 0.10 |

The wire works in homogeneous dynamic-loading mode and is faster on prefill: **+2.2 %** vs default and **+2.5 %**
vs `ce` on the delivery chain, **+3.8 %** on the module oracle; decode is flat within noise.

Mixed pair (gfx1036 + gfx1201, Qwen3.5-4B Q8_0, `-sm tensor -dev ROCm0/ROCm1 -ts 1/1`,
`-p 512,2048 -n 64 -r 3`):

| arm | pp512 t/s | pp2048 t/s | tg64 t/s |
|---|---:|---:|---:|
| bf16 module (default wire) | 210.00 ± 0.93 | 204.18 ± 1.00 | 10.12 ± 0.03 |
| `GGML_CUDA_ALLREDUCE=q8ce` | 209.03 ± 0.30 | 203.48 ± 0.26 | 10.14 ± 0.01 |

The gfx1036 iGPU dominates this mixed pair (compute-bound), so the smaller wire does not move the end-to-end rate
there; the arm remains an opt-in lossy choice, and the mixed path's benefit is the same wire byte saving on links
where the collective is the limit.

Record: `TODO.md` #495 retired; `WORKLOG.md` 261227.009; `INVARIANTS.md` r663; `patches/README.md` 261227.009;
`MANIFESTS.md` gate 90; `scripts/gate-mixed-q8-wire.sh`; `scripts/module-bytes-probe.cpp`;
`DIAGNOSTIC.md` §46; `ENVIRONMENT.md` §6; `HIGH-SPEED.md`; `BUILDING.md`; `CONTAINERS.md`.
