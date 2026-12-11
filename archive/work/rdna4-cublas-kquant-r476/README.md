# `rdna4-cublas-kquant-r476` — the RDNA4 dense K-quant large-batch route to hipBLASLt BF16

**PROMOTED (r483, 2026-12-11): contributor PR #476 (`@zhq445078388`) became an amendment to block `0003`.**  Closed
campaign; the record is here and the facts are `INVARIANTS.md` r483 / `GREEDY-PURITY.md` §121.  The submission was a
`wip/` artifact (`wip/rdna4-cublas-bf16-large-batch-kquant-r476/`) cut on r476 and filed against this repo; it was
never merged as a `wip/` directory — the content was folded into the block and the PR closed, the r480/#477 pattern.

## What the submission is

`ggml_cuda_should_use_mmq()` returned `true` unconditionally on RDNA4 (upstream #18537 was measured at ub 512), so a
dense `Q4_K` / `Q6_K` prefill GEMM ran MMQ's per-32-element 6-bit subblock unpack.  The patch routes those GEMMs, from
`ne11 >= 1536`, to a one-shot BF16 dequantize followed by a hipBLASLt GEMM, and selects `compute_type = BF16` (instead
of the default F16) so the BF16 arm also fills `ctx.bf16_src1_cache` for a shared RMSNorm src1.  Kill switch
`GGML_CUDA_RDNA4_CUBLAS_KQUANT=0`; `ROCBLAS_USE_HIPBLASLT=0` keeps MMQ rather than dropping to rocBLAS Tensile.

## The assessment (this box: gfx1201, Linux, ROCm 10.2, 1×/2×/3× R9700, interleaved rounds, `-fa 1`)

**Applied** to the r482 tip with offsets (+11/+16 lines; the submission's "zero offset" holds at its own r476 base).
Both hunk sites exist verbatim as early as block `0003`'s tree, so the fold point was clean.

**Reproduced.**  Q6_K is a large, deterministic win and the 2- and 3-device arms reproduce: **+21 % pp1536, +29 %
pp2048, +30 % pp3072/4096, +29.6 % / +20.3 % at 2 / 3 devices `-sm tensor` pp2048**.  The "untouched" set holds by
code and by measurement (Q8_0, `ub <= 1024`, `T <= 16`, routed `n_experts > 0`, `ROCBLAS_USE_HIPBLASLT=0`).  The BF16
compute type alone is **+4.0 %** over F16 (submission: +5-7 %).  Decode is flat everywhere (tg64 within ±0.1 %).

**Did not reproduce.**  (1) The headline **Q4_K +17.1 %** is **+2.4 %** here (pp2048), +2.2 % at pp4096 and **+0.4 % at
pp1536**: the Q4_K_M MMQ baseline on this box is the ~1400 t/s the submitter also measured, but hipBLASLt's BF16 GEMM
tops out at ~1435-1455 t/s on this line (the Q6_K arm reaches exactly that ceiling), where their Windows / ROCm 10.0
arm reached 1686 t/s.  The Q6_K claim itself reproduced slightly low (+21..30 % against their +30.1..40.5 %) and the
2-GPU claim slightly high (+29.6 % against +19.5 %).  (2) The **"numerics are better than the same-kernel control"**
framing does not hold as a general property: at a point that reaches the route the candidate reads **0.000486 /
99.022 %** against the same-kernel ubatch control's **0.000392 / 99.316 %** — the same class, slightly worse, and 10×
inside the gate's limits.  (3) Their KLD comparison also mixed two different prompt sets.

## Amendments folded in (all in block `0003`'s commit)

1. **One predicate for both sites.**  The submission gated the routing decision on the kill switch and
   `ROCBLAS_USE_HIPBLASLT` but changed the cuBLAS compute type unconditionally, so `GGML_CUDA_RDNA4_CUBLAS_KQUANT=0`
   left BF16 selected for a `Q4_K`/`Q6_K` GEMM that reached cuBLAS by another door (`bad_padding_clear`, a non-F32
   src1/dst).  Both now call `ggml_cuda_rdna4_kquant_cublas()` (`mmq.cuh`), so the kill switch and the §44
   determinism pin restore the pre-r483 arithmetic at both sites.
2. The comment's numbers are this line's, platform-tagged, instead of the submitter's Windows figures.
3. `GGML_CUDA_RDNA4_CUBLAS_KQUANT` documented (`DIAGNOSTIC.md` §54 + the `ENVIRONMENT.md` §54 pointer).

## Gates (all on the shipped tree `87c926bc0`)

| gate | result |
|---|---|
| `gate-prefill-logits.sh --family-switch --ab GGML_CUDA_RDNA4_CUBLAS_KQUANT=0`, 27B Q6_K, `--ctx 2048 --chunks 3 --ub 2048` | **PASS** 0.000486 / 99.022 % (control 0.000392 / 99.316 %); digit-identical over 3 fresh processes |
| coherence, greedy text route-on vs off, `-ub 512` **and** `-ub 2048` | identical (193 chars, `b98cbc2b089e`) |
| `test-logits-width-probe RS=0`, P = 1024 / 4096, `ub 2048` (route engaged) | **PASS**, worst maxdiff **0** |
| `test-backend-ops -o MUL_MAT -p type_a=q4_K` / `q6_K` | **159/159** / **86/86** |
| `validate-set.sh` | green (applied tree `87c926bc01739de9533107eab4a5379424718b3e`, closure 10 ≤ ratchet 32, 0 debt) |
| `gate-optional-build.sh` (47) on the re-cut optional tree `0f4a43410` | **PASS** (all target, 16 shlibs resolve) |
| `check-shlib-symbols.sh` / `check-gpu-faults.sh` | green / clean |

## The crossover probe (floor lowered to 128 for the probe, NOT shipped)

| ne11 | 128 | 256 | 512 | 1024 | 1536 |
|---|---|---|---|---|---|
| Q4_K (27B UD-Q4_K_M) | −24 % | −15 % | −9 % | −5 % | ±0 |
| Q6_K (27B Q6_K) | — | — | −7 % | +4.5 % | +21 % |

A shared floor of **1536** is therefore the conservative choice; a per-type 1024 for Q6_K would buy ~4.5 % at one width
only, which does not justify a second threshold.

## Throughput of record (route on / MMQ), 3 reps

| model | arm | t/s |
|---|---|---|
| 27B Q6_K 1 GPU | pp1536 / pp2048 / pp4096 | 1367.7 / 1416.3 / 1404.3 vs 1123.0 / 1093.9 / 1058.1 |
| 27B Q6_K 2 GPU `-sm tensor` | pp2048 (tg64) | 2273.1 (40.43) vs 1754.6 (41.10) |
| 27B Q6_K 3 GPU `-sm tensor` | pp2048 (tg64) | 2475.3 (50.97) vs 2058.1 (50.89) |
| 27B UD-Q4_K_M 1 GPU | pp1536 / pp2048 / pp4096 (tg64) | 1424.5 / 1426.3 / 1351.6 (33.85) vs 1419.5 / 1393.4 / 1322.5 (33.86) |
| 35B-A3B UD-Q4_K_M 1 GPU | pp2048 / pp8192 (tg64) | 7613.2 / 7146.3 (116.21) vs 7649.1 / 7164.4 (116.09) |
| Gemma4-12B Q4_K_XL 1 GPU | pp2048 / pp4096 (tg64) | 2775.5 / 2350.1 (66.73) vs 2769.6 / 2347.0 (66.68) |

Decode is inside the noise band on every split; the MoE and 12B models are neutral because most of their weights are
either routed experts (which the route excludes) or IQ types MMB already takes.
