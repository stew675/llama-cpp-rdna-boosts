# r505 — the routed-expert f16 GEMM's IQ / Q2_0 coverage: what it buys, what it costs, and why it is OPT-IN

Contributor PR #495 (`@zhq445078388`), reviewed and folded at r505 into blocks `0006` (`mmq-moe-kq-f16.*`) and
`0012` (`mmq.cu`, `hyperconn.cu`, `tests/test-backend-ops.cpp`).  Two changes came in the one PR and they are
different kinds of change, so they are recorded separately.

**Box.**  gfx1201 (3 × R9700), ROCm 10.2, Linux, `ROCBLAS_USE_HIPBLASLT=0` on every fresh-process comparison
(`GREEDY-PURITY.md` §44), no other work on the GPU during the timing arms.
**File.**  `/llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/…-00001-of-00002.gguf` — `qwen4exp`, 512 experts / 10
used, 48 layers, 77.86 GiB, and it carries **all six** layouts this arm serves (IQ2_S 40, IQ3_XXS 34, IQ3_S 20,
IQ4_XS 45, IQ4_NL 87, Q2_0 9 tensors) beside the k-quant ones.

## 1. Purity (the claims that must be value-neutral)

One greedy text, `prompts/prose-rdna-boosts.txt` (5246 tokens), `-n 32 --temp 0 --seed 42`, 3 devices `-sm layer`:

| arm | sha256 (first 12) |
|---|---|
| r504 (pre-PR) build | `8975ff65a33c` |
| r505 default (`_IQ` unset) | `8975ff65a33c` ← the fold changes nothing by default |
| r505 `GGML_CUDA_MOE_KQ_F16_IQ=1` | `e82e1992943a` (the value change, as expected) |
| r505 `GGML_CUDA_MOE_KQ_F16_J64=0` | `e82e1992943a` ← the J=64 tiling is bit-identical |
| r505 `GGML_CUDA_MOE_KQ_F16_GLU=0` | `e82e1992943a` ← the triple fusion is bit-identical |
| r505 `GGML_CUDA_HC_NT_STORE=1` | `8975ff65a33c` ← the hc store policy is bit-identical |

Mechanism (non-vacuity), `MOE_KQ_CENSUS=1` at `-lv 4` on the 5246-token prefill: `f16=408/384/336`,
`f16_declined=0`, `f16_glu=204/192/168` per device.  The IQ arm's own counter is `f16`; there is **no** census for
the `J = 64` width (it reorders nothing — see §4).

## 2. The cost — this is why the arm is opt-in

`scripts/gate-prefill-logits.sh --ab "GGML_CUDA_MOE_KQ_F16_IQ=0"` (base arm = int8 MMQ, candidate = the f16 IQ
arm), IQ3_S, `--device 0,1,2 --sm layer --ctx 512 --chunks 10`, `--pin ROCBLAS_USE_HIPBLASLT=0`:

| | mean KLD | same top-p |
|---|---:|---:|
| **candidate (f16 IQ arm)** | **0.022948** | **96.235 %** |
| delivery limit | 0.005 | 98.0 % |

The contributor's own point read 0.012965 / 94.886 %; the magnitude is point-dependent, the verdict is not.

**Direction (the r494 argument, re-measured for these layouts).**  `llama-perplexity`, wikitext-2 test,
`-c 512 --chunks 40` (20 480 tokens), 3 devices:

| `GGML_CUDA_MOE_KQ_F16_IQ` | PPL |
|---|---|
| unset (int8 MMQ, the default) | **2.7238 ± 0.05250** |
| `1` (f16 IQ arm) | **2.7355 ± 0.05292** |

Inside the stderr, and *not* in the up direction — where the k-quant f16 kernel read 6.4835 against 6.5028.  By
construction the difference is real: MMQ resolves the IQ grid/sign codes exactly and applies only the sub-block
scale, while this kernel rounds the dequantized weight **and** the activation to f16.  So the r494 justification
does not transfer, and a path over the KLD limit is opt-in (`GGML_CUDA_MMB_FP8` is the same rule).

## 3. The win

`llama-bench`, `-fa on -ngl 99 -sm layer -p 4096 -n 128 -r 3`, interleaved arms:

| arm | ubatch | pp4096 t/s | tg128 t/s |
|---|---:|---:|---:|
| `_IQ` unset (default) | default (512) | 1617.13 ± 6.44 | 54.99 ± 0.58 |
| `_IQ=1` | default (512) | **2027.35 ± 9.76** → 2072.38 / 2078.51 (two repeats) | 54.97 → 55.05 (flat) |
| `_IQ` unset | 2048 | 2376.00 ± 5.75 | 55.11 ± 0.30 |
| `_IQ=1` | 2048 | **2682.71 ± 8.82** (+12.9 %) | 55.21 ± 0.33 |

Decode is flat, as the kernel only serves prefill-width routed GEMMs on this file.  The contributor's 2 × R9700
Windows `pp15461` +14.3 % is the same effect at a different point.

## 4. `J = 64` — bit-identical, and its oracle is the rate

| arm | ubatch | pp4096 |
|---|---:|---:|
| `_IQ=1` (J=64 on) | 2048 | 2682.71 ± 8.82 |
| `_IQ=1 J64=0` | 2048 | 2625.03 ± 3.26 (+2.2 % for J=64) |
| `_IQ=1` (J=64 on) | 512 | ~2033 — *the threshold is never crossed* (5120 tokens / 512 experts = 10 < 24), so this arm is vacuous |

The lesson is in `INVARIANTS.md` r505 item 3: a width/tile knob's record must name the ubatch that reaches it.

## 5. The hc store policy (`hyperconn.cu`) — accepted, default OFF

| arm | pp4096 (ub default) | tg128 |
|---|---:|---:|
| `GGML_CUDA_HC_NT_STORE` unset | 2063.94 ± 2.47 / 2064.46 ± 3.59 | 54.80 ± 0.41 |
| `=1` | 2072.38 ± 6.78 / 2078.51 ± 5.61 | 55.04 ± 0.29 |

Neutral (+0.5 % at best, two runs a side), bit-identical, and the contribution's −4.8 % on the kernel's own time is
from Windows / 2 cards.  Accepted **default off**, documented in `ENVIRONMENT.md` §7, no gate claims it, no `TODO`
tracks it (`INVARIANTS.md` r505 item 5).

## 6. Op matrix

`test-backend-ops -b ROCm0 -o MUL_MAT_ID`, default arm (NMSE limit 5e-4):

| type | cases | result |
|---|---:|---|
| IQ3_S | 23 | 23/23, `f16=10` taken |
| IQ4_XS | 25 | 25/25, `f16=19` |
| IQ4_NL | 14 | 14/14, `f16=6` |
| Q2_0 | 75 | 75/75, `f16=18` |
| **IQ2_S / IQ3_XXS** | 4 each | **`f16=0`, all declined** — every case those layouts had used 4 experts, which `mmq_rdna3_5_id_n_experts_ok()` (≥ 8) declines.  r505 **added 12 cases** (`8` mats, `4` used, `k = 768`, `m = 96`, `n ∈ {1, 8, 32}`, with and without skipped slots): with `_IQ=1` they read `f16=4` and 20/20 pass; with the switch off, `f16=0 / declined=6` |

## 7. What the delivery changed at the fold

* `GGML_CUDA_MOE_KQ_F16_IQ` default **inverted to opt-in**; the default tree is bit-identical to r504 (hash above).
* The `J = 64` neutrality arm (their `GLU` arm proved the fusion only).
* The 8-expert op cases for IQ2_S / IQ3_XXS (§6).
* `GGML_CUDA_HC_NT_STORE` (default off) and the `float4` load alignment predicate (`block_out` / `res`) — the
  submission's fast path opened on `vec4`, which checks `dst` / `xn` / `gamma` and must not be tightened because it
  also selects the reduction grouping.
* The block split by last-toucher (`0006`: the two kernel files; `0012`: `mmq.cu`, `hyperconn.cu`, the tests).
