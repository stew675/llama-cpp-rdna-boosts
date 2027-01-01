# HIGH-SPEED.md — the fastest (lossy) prefill and decode configurations

**This repository exists to bring RDNA performance work to `llama.cpp` without silently changing what the model
computes.**  Its defaults are **numeric fidelity over speed**: every block is enabled out of the box with exact
(or the closest known-rounding) arithmetic, no environment variables are required, and the driving rule is
*"Any change that trades speed for correctness must never be enabled by default."*  Every lossy path is therefore
an explicit, documented opt-in (`ENVIRONMENT.md`, `DIAGNOSTIC.md`).

This file is for the opposite trade: people who just want to benchmark or run for the **highest possible
numbers** and do not care about logit fidelity, greedy-text reproducibility, or the delivery's prefill-logit
limits (mean KLD <= 0.005, same-top-p >= 98.0 %).  **These switches change the model's numerics and can flip
greedy tokens;** they are not the supported default configuration, and any correctness result obtained with
them is a property of the lossy arm, not of the delivery.  Read `ENVIRONMENT.md` and `DIAGNOSTIC.md` before
using them in production.

## Copy-paste one-liner

```bash
export GGML_CUDA_ALLREDUCE=q8ce LLAMA_SEQPAR_GATHER_BF16=1 GGML_CUDA_MMB_BF16_LEGACY=1 GGML_CUDA_MMB_FP8=1 GGML_CUDA_MOE_KQ_F16=1 GGML_CUDA_MOE_KQ_F16_IQ=1 GGML_CUDA_MMB_HC16=1 GGML_CUDA_ATTN_RDNA3_IQ4NL=1
```

Every variable is architecture- and model-gated, so the same line is safe on every supported box: the RDNA4-only
arms are inert elsewhere, the RDNA3_5-only arm is inert elsewhere, and the multi-GPU arm is inert on a single
device.  `GGML_CUDA_MMB_BF16_LEGACY=1` only takes effect on RDNA4 while `ROCBLAS_USE_HIPBLASLT=0` is pinned; on
Windows, sequence parallelism is off by default, so also set `LLAMA_SEQPAR=1` if you want its qwen4exp prefill
split (and its bf16 gather wire) there.

**Mixed-architecture `-sm tensor` note:** `GGML_CUDA_ALLREDUCE=q8ce` now applies to a mixed-architecture split
too, through the `multi-ar` collective module (ABI 3): the module carries the same shared q8_0/Hadamard copy-engine
wire for every architecture in its build, and the census names the q8ce wire.  Without the module, or for a shape
q8 cannot represent (`ne % 32 != 0`, or more ranks than one launch's peer slots), it downgrades to the bf16 wire:
`mixedce` has no cross-backend q8_0 add, so the run prints a WARN and uses the bf16 wire (never fails).  The other
per-library arms (`ce`/`internal`/`nccl`) remain unavailable on a mixed split.  See `ENVIRONMENT.md` §6,
`DIAGNOSTIC.md` §46 and `BUILDING.md`.  The single-device and layer-split arms are unaffected.

**RDNA4 dense note (ubatch choice):** `GGML_CUDA_MMB_I8=1` is deliberately **omitted** from the one-liner.  Its
default admission floor is 128 tokens, but on a single gfx1201 its FWHT quantisation overhead makes it a large
loss at small ubatches (`pp2048 -ub 256/512`: `-34.5 %` / `-14.7 %` on `Q8_0` vs the exact default) and it only
beats the exact default from about `-ub 1024`; FP8 is faster than I8 at `-ub <= 1024` on every weight type
measured and stays a win at every ubatch.  Add I8 explicitly only for a `Q6_K` model at `-ub 2048` (where it wins
by ~8 % over FP8), e.g. `GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_MIN_T=1024 GGML_CUDA_MMB_FP8=0`; remember I8 takes
precedence over `GGML_CUDA_MMB_FP8=1` whenever both are set, so clear FP8 if you want I8.  FP8 is the
recommended dense arm for `Q8_0`, `Q4_K` and `Q6_K` at `-ub 256` through `-ub 2048`.  Measurements:
`benchmarks/2026-12-22-high-speed-ubatch.md`.

**Ubatch note:** the one-liner is tuned for `-ub 512` and above (with the current FP8 arm rather than I8 it is
also a win at `-ub 256` on the measured dense models: `+19.8 %` `Q8_0`, `+29.4 %` `UD-Q4_K_XL`, `+48.4 %`
`Q6_K` vs the exact default); the dense lossy arms' gain grows with ubatch, and I8 must not be enabled below
`-ub 1024`.

## What each option does

| Option | What it does |
|---|---|
| `GGML_CUDA_ALLREDUCE=q8ce` | Lossy 8-bit wire for multi-GPU large all-reduce: faster tensor-split prefill, decode unchanged. Homogeneous and mixed-architecture tensor splits (the mixed path needs the `multi-ar` module ABI 3; `mixedce` falls back to bf16 with a WARN). |
| `LLAMA_SEQPAR_GATHER_BF16=1` | Lossy bf16 wire for sequence-parallel gathers: about 4% faster qwen4exp prefill on non-Windows. |
| `GGML_CUDA_MMB_BF16_LEGACY=1` | Legacy WMMA BF16 dense path: faster on RDNA4 with `ROCBLAS_USE_HIPBLASLT=0`, lossy. |
| `GGML_CUDA_MMB_FP8=1` | RDNA4 FP8 E4M3 dense prefill GEMMs: large prefill speedup, lossy; faster on Q8_0/Q4_K_M. |
| `GGML_CUDA_MMB_I8=1` | RDNA4 FWHT int8 dense prefill GEMMs: large speedup, lossy, better accuracy; faster on Q6_K at `-ub 2048`. Not in the one-liner: loses at small ubatches below `-ub 1024` (see the RDNA4 dense note). |
| `GGML_CUDA_MOE_KQ_F16=1` | Legacy f16 WMMA for routed Q4_K/Q5_K/Q6_K experts: faster prefill, lossy. |
| `GGML_CUDA_MOE_KQ_F16_IQ=1` | Legacy f16 WMMA for routed IQ experts: much faster prefill, lossy. |
| `GGML_CUDA_MMB_HC16=1` | RDNA3_5 hyper-connection BF16 side copies: faster long-prompt prefill, lossy, inert elsewhere. |
| `GGML_CUDA_ATTN_RDNA3_IQ4NL=1` | RDNA3_0 head-128 GQA-16 attention over `iq4_nl` K/V: ~+7-16 % prefill and less time per 4-token step at depth on Muse Glimmer 1.5 30B Q4_K with an `iq4_nl` cache (7900 XTX, contributor measurement), **lossy** (mean KLD ~0.011 / same-top-p ~95 % vs the generic kernel; decoded text can move), inert on other arches and on other cache types. Only relevant with `-ctk iq4_nl -ctv iq4_nl`. |

The lossy switches above mainly buy **prefill** speed; the delivery's default-on decode paths are already at full
speed (the routed-expert f16 kernels also serve decode where their shapes match).  Decode is not traded by the
dense MMB arms, which only activate above their token-count floors (128 or 512 tokens).  Typical accuracy cost of
the one-liner versus the exact default is `0.92x-2.39x` plain KLD; the upper end is a single-card RDNA4 `Q8_0`
run with the dense lossy arms active (minicpm-2b in discussion #600), so judge correctness on the model you use.

## Other lossy switches that are NOT in the one-liner

These exist and are lossy, but are omitted because on the current tree they are slower than the exact default,
only help a specific weight type or architecture, or are A/B/diagnostic arms rather than general speed options:

* `GGML_CUDA_MMB_DENSE=1` — the legacy generic BF16 dense tile turned on for every quantized type.  On
  RDNA3/RDNA3.5 it is slower than the current exact per-32 INT8-WMMA defaults for the types that have an exact
  path (`Q5_0`/`Q8_0`/`IQ4_NL`/`IQ3_S`), and on RDNA4 its dense set and exact paths are unaffected.  For a gfx11
  `Q4_K` dense model use the per-type arm below instead.
* `GGML_CUDA_MMB_DENSE_TYPES=q4_k` (gfx11 `Q4_K` dense models) — the same legacy BF16 dense tile limited to
  `Q4_K` weights.  On RDNA3/RDNA3.5 dense `Q4_K` has no exact per-32 INT8-WMMA MMB path and otherwise runs stock
  MMQ, so this is a real prefill opt-in: issue #606 measured **+27 % / +38 % / +37 %** at pp512/pp2048/pp4096 on
  an all-Q4_K 30B dense model and **+15 % / +20 % / +19 %** on a Q4_K_M 4B model, decode unchanged, with mean KLD
  vs MMQ 0.00043 to 0.00177 (same-top-p not reported).  The reporter's fp64 reference and MMQ's own `-ub 256`
  reordering control put that inside the same accumulation-order band, but it still moves logits relative to
  MMQ, so greedy text is not guaranteed bit-identical and the arm stays opt-in.  Unset
  `GGML_CUDA_MMB_DENSE_TYPES` to return to the exact default.  The performance and KLD numbers are the reporter's
  gfx1100 (RX 7900 XTX, Windows, TheRock ROCm 10.3, r595) measurements, not reproduced in this repo.
* `GGML_CUDA_Q4KW=1` — Q4KW dense `Q4_K` prefill on **gfx11** (RDNA3/RDNA3.5; FP16-WMMA over the original
  `block_q4_K` layout, prefill-only, Q4_K weights only).  **Opt-in, default OFF on gfx11** — the RDNA4
  layout-preserving Q4_K/Q5_K/Q6_K arm is default ON since r695 and uses `GGML_CUDA_Q4KW=0` as its kill
  switch.  On Muse Glimmer 1.5 30B Q4_K_XL the gfx11 arm measured **+14.7..15.6 %** pp512/pp2048/pp4096 on
  gfx1100 (RX 7900 XTX) and **+15.3..16.5 %** on gfx1151 (Radeon 8060S), with **decode unchanged** (tg128
  parity on both boxes); prefill-logit family-switch mean KLD **0.000396 / 99.022 %** (gfx1100) and
  **0.000391 / 98.794 %** (gfx1151) in the campaign, re-measured **0.000389 / 99.153 %** (gfx1100) and
  **0.000400 / 98.892 %** (gfx1151) on the r696 tree, and the decode-width `--ub 1` point is exact
  (`0.000001 / 100.000 %` gfx1100, `-0.000001 / 100.000 %` gfx1151).  It is still a numeric family switch:
  on Qwen4 35B-A3B GSQ (12 dense `Q4_K` weights eligible) the campaign measured 0.020691 / 94.412 % vs a
  same-kernel control 0.024325 / 93.824 % (control-pass, over the absolute limits) and greedy text can move;
  `GGML_CUDA_Q4KW_GLU=0` / `GGML_CUDA_Q4KW_MULTI=0` are the A/B kills and `GGML_CUDA_Q4KW_CENSUS=1` is the
  census (the old `_CACHE` name is gone: the Path B arm has no weight/activation cache).  Credit: kernels
  adapted from ruuts' MIT `muse-glimmer-1.5-r9700` `q4kw-rdna4.cuh`.
* `GGML_CUDA_Q4K_STRIPS=1` — opt-in RDNA3_0 (gfx1100/gfx1101/gfx1102, one GPU) 16-row strips repack of large
  uniform-scale dense Q4_K weights: `sudot4` at 1..8 tokens, INT8 WMMA at 9..127, exact INT8 tile from 128.
  Measured on Glimmer 1.5 30B UD-Q4_K_XL gfx1100 r729: pp64 +9.9 %, pp512 +4.8 %, pp2048 +3.8 %, tg128 +0.1 %;
  KLD exact at ub1024/256 and 0.000478 / 98.824 % at ub8.  **It does not combine with Q4KW** (pick one); it is
  default OFF because the <128-token path is not bit-identical to stock.  See `ENVIRONMENT.md` §89 and
  `scripts/gate-q4k-strips.sh` (gate 99).
* `GGML_CUDA_MMB_ROUTED=1` — the legacy BF16 routed path (RDNA4's opt-in row); not a measured win over the
  default on RDNA4, and RDNA3/RDNA3.5 already default to the exact routed path.
* `LLAMA_HC_GATEMIX=2` — a numeric opt-in arm (BF16 hyper-connection gate mix on RDNA4), not a general speed
  switch.
* `GGML_CUDA_MMB_BF16_DENSE=1` — forces the exact-order BF16 dense path even with hipBLASLt on (A/B only; it
  moves the output there without being a general speed option).

For the full catalogue see [`ENVIRONMENT.md`](ENVIRONMENT.md) and [`DIAGNOSTIC.md`](DIAGNOSTIC.md); the
correctness-divergence record that motivated keeping all of these strictly opt-in is in
[`archive/work/correctness-audit-2026-12-15/`](archive/work/correctness-audit-2026-12-15/README.md) and
GitHub issue #558.
