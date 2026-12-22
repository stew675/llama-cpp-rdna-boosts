# Mixed-architecture all-reduce wire assessment (discussion #600, TODO #495)

**Date** 2026-12-22.  **Tree** `~/llama.cpp` `rdna-boosts` @ `7ff751287` (release tree `95406a8c`, r593), built
gfx1201-only with `build-rocm`.  **Status:** assessment only, no delivery code change; no mixed-architecture
pair is available in the current build (the box's gfx1036 iGPU is not served by this build, and the build has no
`libggml-multi-ar.so`).

## Question

Discussion #600 noted that `GGML_CUDA_ALLREDUCE=q8ce` is a no-op on a mixed-architecture `-sm tensor` split and
asked whether to enable a q8 wire for mixed-architecture all-reduce, or document the gap.  TODO #495 is that
decision: prototype/measure a q8 wire for `mixedce`/`multi-ar`, or record the mixed path as exact-wire.

## What runs today

* `GGML_CUDA_ALLREDUCE` (`ce`/`q8ce`/`internal`) is refused on a mixed set because its kernels exist only for
  the hosting library's architecture; the mixed domain runs `libggml-multi-ar.so` when present, else `mixedce`.
* `mixedce` ships a **bf16 default wire** and `GGML_CUDA_AR_MIXED_CE_WIRE=fp32` as the exact-fallback control
  (`DIAGNOSTIC.md` §46).  The wire is a per-collective conversion, not an env-selected algorithm.
* `q8ce` is a homogeneous copy-engine-chain algorithm: its Hadamard/q8_0 kernels (`ggml_cuda_ce_q8_quant`,
  `ggml_cuda_ce_q8_sum_requant`, `ggml_cuda_ce_q8_dequant`, `ggml_cuda_ce_q8_single_add_dequant`) are static
  device functions in `ggml/src/ggml-cuda/ggml-cuda.cu`, reachable only through
  `ggml_backend_cuda_comm_init_ce_chain(ret, true)`.

## Fresh sanity on the homogeneous diagnostic path

Two gfx1201 R9700s, `Qwen3.8-27B Q8_0`, `-ngl 99 -sm tensor -p 2048 -n 64 -b 2048 -ub 2048 -r 3 -t 8`,
`HIP_VISIBLE_DEVICES=0,2`.  `mixedce` is forced on the homogeneous pair with the documented diagnostic
`GGML_CUDA_AR_COMM_STREAM=1 GGML_CUDA_AR_MODULE=0` (only the algorithm/wire is graded this way; the
foreign-rank public-API path and the module still require a real mixed pair):

| arm | pp2048 t/s | tg64 t/s |
|---|---:|---:|
| default homogeneous chain | 2749.12 ± 7.86 | 36.17 ± 0.16 |
| `mixedce` bf16 wire (forced) | 2721.96 ± 5.80 | 29.33 ± 0.10 |
| `mixedce` fp32 wire (forced) | 2367.14 ± 7.33 | 29.32 ± 0.03 |

The bf16 wire is **+15.0 %** prefill over fp32 on this point (the archived mixed-ce record measured +17 % on
its arm-9 shape) and decode-neutral; the mixedce decode gap is structural (per-rank public-API graph dispatches
and serial exchange, which is why the module is the default transport in images), not wire bytes.

## Feasibility

1. **`mixedce` fallback cannot carry q8 without new cross-backend ops.**  For a rank owned by another library it
   stages and sums through the public backend API: `ggml_cpy` f32↔bf16 for conversion and `ggml_add` bf16 for the
   chunk sum (with `GGML_OP_FILL`/F16 zero fill).  A q8 wire needs f32→q8_0 quantization with the Hadamard
   rotation, a q8-domain sum/re-quantization and a q8→f32 rotate-back.  Generic ggml has no q8_0 add or
   Hadamard op shared by all backends, and creating one would be a cross-backend contract change outside the
   AMD/RDNA scope of this repo.
2. **A q8 mixed wire is module-only.**  `libggml-multi-ar.so` compiles `ggml/src/ggml-hip/multi-ar.cu` +
   `allreduce-hip.cu` for every architecture in the image, so it *could* host per-arch q8 kernels, but that
   requires moving/porting the q8ce kernels out of `ggml-cuda.cu` into the module source (or a shared header),
   adding a wire selector to the module path (`ggml_multi_ar_allreduce` currently carries no wire parameter;
   ABI 2 would need an extension or a carefully named env), covering the 2-rank single-exchange, N-rank
   copy-engine and pipeline forms, and carrying q8ce's `ne % 32 != 0` / rank / small-size fallbacks.  It would be
   a new opt-in lossy arm, requiring a cost-record gate.
3. **No validation pair is available here.**  A mixed-architecture wire must be validated on a real mixed pair
   (census names the wire, rank-identical verify hook, no latch/fallback, KLD against the bf16/fp32 arms on a
   stable oracle, GPU fault scan) and the module's architecture list must cover the pair.  This box has three
   gfx1201 dR9700s and an unserved gfx1036 iGPU; the current build is gfx1201-only and has no multi-ar module.
   Homogeneous forcing exercises `mixedce`'s algorithm/wire only, not the foreign-rank API path or a mixed
   module load.
4. **Cost/quality baseline.**  `q8ce` is a deliberately lossy opt-in even on homogeneous sets; mixedce's bf16
   wire is already the same rounding class as the homogeneous bf16 wire (`0.000460` mean KLD vs fp32 on the
   arm-9 shape, against `0.000474` for homogeneous `ce`-bf16 vs fp32), well inside the 0.005 limit, and
   bf16-against-fp32 already buys ~13-15 % prefill.  A q8 wire would save another half of the wire bytes on
   large collectives only, with another lossy rounding and a much more complex cross-arch validation story.

## Recommendation

Keep the mixed-architecture all-reduce path **exact-wire**: bf16 default (matching the homogeneous `ce` bf16
wire's rounding class) with `GGML_CUDA_AR_MIXED_CE_WIRE=fp32` as the exact control; `GGML_CUDA_ALLREDUCE=q8ce`
remains homogeneous-only and `HIGH-SPEED.md` documents that (TODO #492).  Record a q8 mixed wire as an accepted
limitation / deferred feature until a mixed-architecture validation pair is available, or a validated contributor
patch supplies the module-side wire plus its cost record and gate.  No delivery patch is changed by this
assessment.

## Future work

**Maintainer plan (2026-12-22):** at a later date the 7900 XTX (gfx1100) card will be moved back into the
single-R9700 box, giving a real gfx1201 + gfx1100 mixed pair.  The module-side q8 wire can then be developed and
validated there (verify hook, rank-identical checks, KLD cost record, prefill rate), not before.  Not now.

Record: `TODO.md` #495 (assessment; deferred on mixed-pair hardware); `DIAGNOSTIC.md` §46; `ENVIRONMENT.md` §6;
`patches/0016`; `WORKLOG.md` 261222.017 / 261222.018; discussion #600
(#discussioncomment-20628333).
