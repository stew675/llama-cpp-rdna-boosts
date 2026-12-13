# rdna4-fp8-dense (contributor PR #488, landed at r503 as an OPT-IN arm of block `0006`)

**Status: PROMOTED, opt-in and default-OFF, at r503 — not a `wip/` campaign any more.**  The arm is inside
`patches/0006-...` (plus one glue hunk each in `0007`, `0011`, `0012`, `0016`); the delivery record is the
`patches/README.md` **261212.019** amendment and `WORKLOG.md`.  This file is the measurement record behind it.

Contributor: [@zhq445078388](https://github.com/zhq445078388) (`yikuaier <445078388@qq.com>`), PR #488 — the
`wip/rdna4-fp8-dense-r496/` cut that the review accepted in principle and split into PR A (this) and PR B (the
all-reduce wire, since refuted: `fp8ce` without a rotation loses to the shipped `q8ce` by 2.4x KLD for 5 % of
bytes, `WORKLOG.md` 261212.009).

## What it is

A native RDNA4 (`gfx1200`/`gfx1201`) 16×16×16 **FP8 E4M3** WMMA dense GEMM, and a fused dense
`gate+up+SwiGLU` tile, for `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_XS` / `IQ4_NL` weights (the last three added
by the follow-up PR #492, same contributor).  Per-row static weight scales (`448 / amax`,
`inv_sw`) plus single-pass per-token dynamic activation scales (`sx`, `inv_sx`).  Admission:
`K >= 256 && K % 256 == 0 && M >= 128 && T >= GGML_CUDA_MMB_FP8_MIN_T (128)`, dense (`ne[2] == ne[3] == 1`),
contiguous, a real (non-compute) weight buffer, and an RDNA4 device resolved from the **calling context**.
`GGML_CUDA_MMB_FP8_GLU` (default 1) governs the fused lane.  Everything is `#if defined(GGML_USE_HIP)` +
`#if defined(RDNA4)`, so a CUDA pass compiles a stand-down.

## The purity verdict: it can never be default-on

`llama-perplexity --kl-divergence` against the same build with the switch off, ctx 512 / 10 chunks, 1 device,
`ROCBLAS_USE_HIPBLASLT=0`:

| model | weight type | mean KLD | same top p | delivery limit |
|---|---|---:|---:|---|
| `Qwen3.8-27B` (this box, `UD-Q4_K_M`, after PR #492) | mixed (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL) | **0.010258** | **93.41 %** | 0.005 / 98.0 % — **fails** |
| `Qwen3.8-27B` (`UD-Q4_K_M`, before #492, `Q5_K`/`IQ4_XS` declined) | mixed | 0.006269 | 94.08 % | fails |
| `Qwen3.8-27B` (review, r496) | `Q8_0` | 0.007256 | 94.47 % | fails |
| `Qwen3.8-27B` (review, r496) | `Q4_K_M` | 0.005306 | 95.77 % | fails |
| `Qwen3.5-4B` | `Q8_0` | **0.018511** | **92.04 %** | fails, by more (small model) |

So this is a *documented lossy* arm, on the same footing as `GGML_CUDA_ALLREDUCE=q8ce`, and the instrument is a
**cost-record** gate (`scripts/gate-mmb-fp8.sh`): the default arm stays bit-identical and the enabled arm records
what it costs.  The cost is model-size dependent — do not quote one number without its model.

## The Q4_K_M row: a FILE difference, not a measurement one

The review measured **+7.7 %** where the submission measured **+55 %**.  Both are right.  The primary box's
`Qwen3.8-27B-UD-Q4_K_M.gguf` is a dynamic quant and its `Q5_K` / `IQ4_NL` / `IQ4_XS` layers are declined by
`mmb_fp8_wtype_ok()`; the submission's file is pure `Q4_K` + `Q6_K` and routes every dense GEMM.  The census now
says so (measured here at ctx 512 / 10 chunks, 1 device):

```
dense=360(q4k=264,q6k=72,q80=24) glu_pairs=15(q4k=15) fallback=708(mmb_off=0,non_rdna4=0,
type=420(q5_K,iq4_nl,iq4_xs),shape=288(m_lt_128=288,k_not_mult=0,noncontig=0,rows=0),short_t=398)
```

`shape=m_lt_128` is the GDN per-head `ssm_alpha`/`ssm_beta` pair at `M=32` (2 per GDN layer, always declined —
correctly: `BM=128` over `M=32` is 4x waste).  `short_t` is the decode/verify band, which is the non-vacuity
evidence that decode was left alone.

## What was verified here (gfx1201, r502 tree + the payload, 1 device unless noted)

| check | result |
|---|---|
| default arm vs `MMB_FP8=0` vs a pre-patch build | identical greedy text, **0** census lines |
| `MMB_FP8=1` engages | 591 launches (405 dense + 93 fused pairs), 197 scale tables, 4B `Q8_0` |
| fused lane vs unfused FP8 chain | `mean KLD -0.000000 ± 0.000000`, `same top p 100.000 ± 0.000 %` |
| 2-device `-sm tensor` | one census line per rank, per-device scale tables, kernel journal clean |
| sub-128-token prompt | inert, byte-identical text, no census line |
| 4B `Q8_0` cost | 0.018511 / 92.04 % (the table above) |
| `Q5_K` / `IQ4_NL` / `IQ4_XS` cost (PR #492) | 0.009683 / 93.80 %, 0.009282 / 92.59 %, 0.006584 / 94.55 % |
| the same `UD-Q4_K_M` row, once its `Q5_K`/`IQ4_XS` layers are served | **0.010258 / 93.41 %** (was 0.006269 / 94.08 %), and **+36.7 %** pp2048 instead of +10.2 % |
| fused lane vs unfused chain, new types | `Q5_K` -0.000000 / 100.000 %, `IQ4_NL` 0.000000 / 100.000 % |
| default path vs the r502 base | **mean KLD 0.000000 / same-top-p 100.000 %** (prefill-logit gate, switch off) |
| gfx1151 / gfx1100 | inert, `gemms=0`, identical text on each (`b2db551df1f9` / `fa04ca1a9853`) |

**Both non-RDNA4 arms PASS** on builds of this tree: gfx1151 (`halo`, `gemms=0`, text `b2db551df1f9`) and
gfx1100 (`fingon`, `gemms=0`, text `fa04ca1a9853`), no census line, clean kernel journal.  On an RDNA4 box the
gate prints `OWED` rather than passing by absence, which is what sent us to those boxes.  Throughput numbers are the maintainer's on an idle box; the submission's own Windows arms
are theirs (2× R9700, `ROCm 10.0`, `pp2048 -b 2048 -ub 2048`: Q8_0 +36 %, Q6_K +25 %, pure-Q4_K +55 %, and
+13-21 % when stacked with `GGML_CUDA_ALLREDUCE=q8ce`).

## Known limits

* **RDNA4 only.**  CDNA4 has FP8 WMMA with different intrinsics; nothing here targets it.  `gfx1100` /
  `gfx1150` / `gfx1151` compile the stand-down and refuse on the host.
* **Lossy, by construction.**  E4M3's 3 mantissa bits, a per-row static weight scale and a per-token activation
  scale; the E4M3 subnormal floor flushes the smallest weights to zero (there is no "zero clipping, zero
  underflow" claim to make).
* **No capture.**  The arm allocates lazily (weight scales, per-graph activation buffer), so it stands down while
  `ggml_backend_cuda_context::capturing` is set.  The default `min_t=128` already keeps it out of the `<= 16`-row
  captured graphs.
* **`M >= 128`.**  Small-M projections (the GDN per-head gate/beta pair at `M=32`) stay on the pre-existing
  kernels by design, not by omission.
* **A MoE is a poor target.**  The path is dense `MUL_MAT` only, so on `Qwen4-35B-A3B` (256 experts, top-8) it
  converts attention and the shared expert and never the routed bank: 134 launches per device, +5-6 % prefill,
  but mean KLD 0.047-0.049 / same top p ~88 % (measured under both a 3-device layer split and a 2-device tensor
  split).  Six to eight times the dense cost for a sixth of the dense gain, because the slice it gets on a MoE is
  the attention one.  The routed bank's lever is `MOE_KQ_F16` (r480/r494), not this.
