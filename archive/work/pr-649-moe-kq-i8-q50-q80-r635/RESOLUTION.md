# PR #649 resolution -- exact INT8-WMMA routed Q5_0 and Q8_0 MUL_MAT_ID kernels (r645, 2026-12-25)

**Outcome:** integrated into existing blocks `0006`, `0012` and `0013` (no block added, renumbered
or retired).  Default ON on RDNA4 with kill switch `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0`.

## What shipped

- `mmq-moe-kq-f16.cu` (block `0006`): the existing 128-K exact-integer `mkqi_iq128_*` kernels gained
  `Q5_0` (`QT=9`, 22 B/block, signed 5-bit code + `qh`, 2-byte aligned odd/even loads) and `Q8_0`
  (`QT=10`, 34 B/block) for standalone `MUL_MAT_ID` and the fused gate+up+SwiGLU triple at J=32/J=64.
  `mkqi_q50_blk`, `mkqi_q80_blk`, `mkqi_q50_i4`, templated `mkqi_iq128_load_blk` /
  `mkqi_iq128_scale_f32` / `mkqi_iq128_dequant_i8`, `mkqf_weight_aligned` requiring `nb[1]`/`nb[2]`
  to be multiples of `ggml_type_size`, `mkqf_type_uses_128` including the two types, and the
  `GGML_CUDA_MOE_KQ_I8_Q50_Q80` enable switch (default ON) with type predicates.
- `tests/test-backend-ops/gemm.cpp` and `fusion.cpp` (block `0006`): routed Q5_0/Q8_0
  `MUL_MAT_ID` and fused SwiGLU cases at 8 experts / 4 used, both broadcast and per-slot `src1`,
  skipped slots, `m = 32 / 64 / 128`, `K = 128 / 256 / 640`.
- `tests/test-moe-kq-i8-q50-q80.cpp` (block `0006`): standalone CPU host oracle for the 22 B / 34 B
  block layouts, odd/even block offsets, Q5_0 nibble/qh unpack, Q8_0 signed load, per-32 Q8_1 D4
  dot and SwiGLU equivalence, with `--falsify`; registered in `tests/CMakeLists.txt` (block `0013`,
  where the PR placed the entry beside `test-mtp-helpers`).
- `ggml/src/ggml-cuda/mmq.cu` comment updates (block `0012`) naming the Q5_0/Q8_0 exact path.

## Validation on Linux / ROCm 10.2 (gfx1201)

- Host oracle `test-moe-kq-i8-q50-q80`: PASS; `--falsify` exits 1.
- `test-backend-ops -b ROCm0 -o MUL_MAT_ID`: **1805/1805 PASS**; `-o MUL_MAT_FUSION`:
  **2113/2113 PASS**.
- Prefill-logit A/B (`GGML_CUDA_MOE_KQ_I8_Q50_Q80=0`, `ROCBLAS_USE_HIPBLASLT=0`, ctx 512 /
  4 chunks / ub 512): Qwen3.6-35B-A3B Q8_0 (3 devices `-sm layer`, base PPL 5.1403) **0.000000 /
  100.000 %** against both the pre-change r644 base and the same-binary `=0` arm; Q5_0-quantised
  Ling 3.0 tiny (1 device, base PPL 13.1209) **0.000000 / 100.000 %** the same way.  Canonical
  `gate-prefill-logits.sh` (Qwen3.8-27B Q8_0) 0.000000 / 100.000 %.
- `MOE_KQ_CENSUS`: Qwen3.6 Q8_0 prefill default `f16=28/28/22 f16_declined=0 f16_glu=14/14/11`
  across 3 devices, `=0` `f16=0 f16_declined=28/28/22 f16_glu=0`; Ling Q5_0 prefill default
  `f16=44 f16_declined=0 f16_glu=22`, `=0` `f16=0 f16_declined=44`, `F16_GLU=0` `f16_glu=0`.
- Coherence (same prompt `The capital of France is`, `-n 100 --temp 0 --seed 42`): Qwen3.6 Q8_0
  3-GPU layer `399 chars sha=d589ad909b67` (= pre-change r644); Ling Q5_0 1 GPU `526 chars
  sha=a033fe7a03f7` (= r644).  MTP text purity Qwen3.6 Q8_0 3-GPU layer prose `-n 256`:
  `none == draft-mtp == off` `1000 chars sha=84b2eff89485`; acceptance 0.71233 (52/73), mean len 5.73.
- `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`: TG neutral (default 66.18 / 203.97 / 264.47 vs
  `=0` 66.38 / 204.75 / 265.77 t/s).
- `llama-bench -p 2048 -n 0 -r 3 -ub 512`: Ling Q5_0 1 GPU 11065.38 vs 10171.04 t/s (**+8.8 %**);
  Qwen3.6-35B-A3B Q8_0 3-GPU `-sm layer` 4915.15 vs 4593.51 t/s (**+7.0 %**).

## Notes

- The PR's end-to-end model (`Qwen3.8-Flash-Next Q4_K_M` with 24 Q5_0 + 24 Q8_0 `ffn_down_exps`)
  is not local; the delivery used Qwen3.6-35B-A3B Q8_0 (all routed experts Q8_0) and a Q5_0
  requant of Ling 3.0 tiny (`llama-quantize --allow-requantize --pure ... Q5_0`, sha256
  `d7b36ee4d365f82be2682b96d8e1a9a0110e7d3b15fce4be771885748b1ec291`) as reaching points.
- The contributor's Windows/2x R9700 arms remain theirs.
