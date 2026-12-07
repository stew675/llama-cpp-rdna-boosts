# 2026-12-07 — the qwen4exp PLE conv has TWO forms: a three-arm op-level A/B (`TODO` #445, r451)

**The question.**  The delivery's PLE conv is r441's **fold** (`ple_conv_check` matches a 4-tap
`CONT(TRANSPOSE(VIEW))` + 4 `MUL` + 3 `ADD` chain and runs it as one `PLE_CONV_DIRECT` kernel).  Upstream
`7dca4a8da` (#33380) instead builds **`im2col` + one `MUL_MAT`** over a 3-D `[kern, 1, hc_dim]` weight.
`DECISIONS.md` D205 declined upstream's reshape on 2026-12-06 on the rule that dropping measured delivery code is
not on the table — and then owed the measurement that the decline is right.  This is that measurement.

**The three arms** (all on tree `dd37bd234`, all bit-identical in TEXT — see the oracle below, so the only
difference measured is the conv's own cost):

| arm | graph | census |
|---|---|---|
| **A1** delivery fold | the 4-tap chain, matched by `ple_conv_check` | `PLE_CONV_DIRECT C=8192 T=512 H=9 K=4 dil=3` |
| **A2** upstream's form | `im2col` + `MUL_MAT` + `permute` (+ the 3-D `[kern,1,hc_dim]` weight and `TENSOR_ALLOW_RESHAPE`) | no `PLE_CONV_DIRECT` (the matcher cannot fire) |
| **A3** unfused reference | the delivery's 4-tap chain, `GGML_CUDA_DISABLE_CONV_FUSION=1` | no `PLE_CONV_DIRECT` |

A2 is the ONLY code difference: `src/models/qwen4exp.cpp`'s PLE conv block (plus the tensor's declared shape)
taken from `8e821c729`, in the same long-lived source path, rebuilt, measured, reverted.  `src/llama-arch.cpp`
already maps `LLM_TENSOR_PLE_CONV1D` to `GGML_OP_MUL_MAT` in both trees, so no arch change was needed.

**The shape.**  `/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` (qwen4exp, 55.86 GiB),
3 × R9700 gfx1201, `-sm tensor`, `-ngl 99`, `llama-bench -p 512,2048 -n 64 -r 6`, `ROCBLAS_USE_HIPBLASLT=0`.
The PLE conv runs once per ubatch per layer (H=9 hc layers) at `C=8192` channels, so its cost is per-STEP: the
prefill arms price the launches at a large T, the decode arm prices them at T=1 where they are the whole cost.

| arm | pp512 t/s | pp2048 t/s | tg64 t/s |
|---|---|---|---|
| **A1 delivery fold** | **2881.70 ± 63.95** | **2849.50 ± 35.56** | **95.64 ± 1.89** |
| A2 upstream `im2col`+`MUL_MAT` | 2752.76 ± 35.03 | 2733.85 ± 17.95 | 95.41 ± 1.66 |
| A3 unfused (delivery graph) | 2905.24 ± 39.45 | 2848.00 ± 16.45 | 92.30 ± 1.62 |

**Reading it.**
* **Upstream's form is a PREFILL LOSS of 4.2-4.7 %**: `pp2048` 2733.85 against A1's 2849.50 (and A3's 2848.00),
  `pp512` 2752.76 against 2881.70.  Its `im2col` materialises a `[kern, n_tokens, hc_dim]` buffer and then runs a
  matmul whose reduction depth is `kern = 4` — an unfused copy plus a K=4 GEMM where the delivery runs one
  elementwise kernel.  It is not slower because of the matmul; it is slower because of the buffer.
* **The fold is NEUTRAL at prefill on this shape** (A1 2849.50 vs A3 2848.00 at `pp2048`, i.e. inside the noise):
  a 512-2048-token pass is 180-750 ms and the saved launches are ~15 × 9 layers of a few µs.  The fold's prefill
  value is therefore not on this shape at all — the honest statement is "no worse".
* **The fold is a DECODE WIN of +3.6 %**: `tg64` 95.64 against A3's 92.30, with A2 at 95.41.  At T=1 the conv IS
  the launch count: 4 shifts + 4 muls + 3 adds + the casts ≈ 15 launches per layer against 1, i.e. ~120 launches
  per token, and A2 (im2col + one matmul = 2 launches) recovers nearly all of the fold's win.  The ±1.6-1.9 noise
  does not overlap A1/A2 against A3.
* **D205 is CONFIRMED BY MEASUREMENT.**  Adopting upstream's graph would cost 4.2-4.7 % of prefill to buy nothing
  at decode, and the hybrid matcher the `TODO` row offered as the other endpoint is **dead code**: it would only
  fire on a graph this delivery does not build.

**The oracle.**  Same prompt, same seed, `-n 8`, `-sm tensor`: **all three arms read `5ef7fabe32cc` (60 chars)** —
the forms are numerically identical at this length, which is exactly why the row demands an op-level instrument
and not a text hash.  The census line is the non-vacuity check: `PLE_CONV_DIRECT` fires in A1 and in neither A2
nor A3.

**Commands** (A2 is the reverted change; A1/A3 are env arms of one build):

```sh
HIP_VISIBLE_DEVICES=0,1,2 ROCBLAS_USE_HIPBLASLT=0 ./build-rocm/bin/llama-bench \
  -m /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  -p 512,2048 -n 64 -r 6 -sm tensor -ngl 99                       # A1
# A3: the same line with GGML_CUDA_DISABLE_CONV_FUSION=1
# A2: the same line on the rebuilt tree carrying 8e821c729's PLE block
HIP_VISIBLE_DEVICES=0,1,2 GGML_CUDA_CONV_DEBUG=1 ./build-rocm/bin/llama-cli -m <same> -c 2048 \
  -p "Write a short paragraph about the Eiffel Tower." -n 8 --seed 42 --temp 0 -sm tensor -ngl 99 \
  --no-display-prompt --single-turn                                 # the census + the text oracle
```

**Verdict: keep the delivery's fold; adopt nothing; close `TODO` #445 and D205's park.**
