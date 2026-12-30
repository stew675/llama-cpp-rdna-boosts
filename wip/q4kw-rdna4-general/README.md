# wip/q4kw-rdna4-general — Q4KW breadth, decode parity and promotion-readiness

**Status:** OPEN, seeded 2026-12-29 from
[`archive/work/glimmer-30b-rdna4-opt/`](../../archive/work/glimmer-30b-rdna4-opt/README.md) session 3.  Session 5
(2026-12-29) evaluated Path A (close T=1 decode parity on the repacked layout) versus Path B (layout-preserving
prefill reading the original block layout directly) and selected **Path B**; the same session's continuation added
**Q5_K and Q6_K breadth** to Path B.  Session 6 (2026-12-29) implemented and correctness-validated **Q8_0 and
IQ4_XS** breadth, measured them, **and then dropped them** (maintainer decision 2026-12-29, same session): at
RDNA4 prefill widths stock Q8_0 exact MMB i8 and IQ4_XS MMQ are both ~98 TFLOPS while this FP16-WMMA family is
~80-85 TFLOPS there, so the Q4KW arm loses 15-21 % on those types (Qwen3.8 Q8_0 pp512 1804 -> 1491 t/s, -17 %;
enabling them on UD-M/UD-XL cuts the default +8-11 % prefill gain to +0.7-5.6 %).  The loaders are removed from
the header with a comment recording why; the session-6 extra-types snapshot is kept only as the refuted record.
The same session closed the weighted op-matrix fixture (Q4_K/Q5_K/Q6_K), `q8_0`/`bf16` KV KLD arms and the
4-slot server concurrency smoke.  The enabled arm is **Q4_K / Q5_K / Q6_K** only.  Still a **campaign only** —
nothing here is in `patches/`, no delivery block is proposed, and no `TODO` handle is taken.  The Q4KW arm stays
**opt-in and default OFF** (`GGML_CUDA_Q4KW=1`).  Current maintainer disposition (2026-12-29): keep the arm
opt-in default OFF so consumers can choose prefill speed versus stock decode; promotion is not requested while
the trade is open.  Path B removes the trade on decode (it is the stock path, bit-identical) and narrows the numeric
claim to the prefill FP16-WMMA family switch.

Current snapshot:
[`patches/2026-12-29-q4kw-r693-q5q6-prefill-clean.patch`](patches/2026-12-29-q4kw-r693-q5q6-prefill-clean.patch)
(sha256 `83b9dd431579e1a84637f34d312808aff264f4c0b50ffc25f4682d21f6380e41`, against `~/llama.cpp`
`rdna-boosts` @ r693 `2596623e1`; Q4_K/Q5_K/Q6_K only, Q8_0/IQ4_XS loaders dropped).  Earlier snapshots are
kept: session 6's refuted extra-types
[`patches/2026-12-29-q4kw-r693-q5q6-q8iq4xs-prefill.patch`](patches/2026-12-29-q4kw-r693-q5q6-q8iq4xs-prefill.patch)
(sha256 `a996a34e...`, the Q8_0/IQ4_XS loaders now dropped — historical record only), session 5's Q5_K/Q6_K
[`patches/2026-12-29-q4kw-r693-q5q6-prefill.patch`](patches/2026-12-29-q4kw-r693-q5q6-prefill.patch)
(sha256 `94ca76c4e60a526816c060fda5098f046320b272126f3f45b3229ff4749e87fa`), Path B Q4_K-only
[`patches/2026-12-29-q4kw-r693-layout-preserving.patch`](patches/2026-12-29-q4kw-r693-layout-preserving.patch),
session 4's in-place repack + INT32-WMMA decode
[`patches/2026-12-29-q4kw-r693-breadth-decode.patch`](patches/2026-12-29-q4kw-r693-breadth-decode.patch)
(sha256 `eb23ecfd75130d55619681a3bd948d0b7330d6f30090fe8642fb72d5f531d776`) and the original r686 handover
[`patches/2026-12-29-q4kw-prefill-optin.patch`](patches/2026-12-29-q4kw-prefill-optin.patch).  Q4KW is derived
from ruuts' `github.com/ruuts/muse-glimmer-1.5-r9700` (MIT) `q4kw-rdna4.cuh`; credit is owed before any
promotion (`CONTRIBUTORS.md`, and a `third_party/` attribution record if shipped).

`~/llama.cpp` branch `wip-q4kw-rdna4` @ `5722391e7` carries the current source; `build-rocm` is built from it.

## Mechanism (Path B, current snapshot)

Eligible dense **Q4_K, Q5_K or Q6_K** `MUL_MAT` weights above decode width (`T > 32`, F32 activations/output,
contiguous, weights buffer, not `token_embd`, no weight scale) are served by FP16-WMMA prefill kernels that read
the **original block layout directly** and dequantise into WMMA fragments on the fly.  Q8_0 and IQ4_XS are NOT
served (session 6 measured their stock RDNA4 paths faster; loaders dropped, see Session 6).  There is no weight
rewrite, no repack pass and no persistent activation buffer:

- `T <= 32` (decode/verify band) is untouched stock MMVQ/MMQ/few-row arithmetic and stock fusion dispatch;
- `T > 32`: `k_q4kw_prefill_f16` (Q4_K/Q5_K, T=33..64) / `k_q4kw_prefill_f16_coop` (Q4_K/Q5_K, T>64) and the
  K-family `k_qkw_prefill_f16_coop` (Q6_K, all widths) driven by `qkw_traits<2>` (phase block pointer, phase
  scale, 16-value fragment loader); plus fused `_coop_multi` for adjacent same-`src1`, same-type projections
  (Q/K/V; `GGML_CUDA_Q4KW_MULTI=0` kill) and `_swiglu` / `_coop_swiglu` for gate+up+SwiGLU
  (`GGML_CUDA_Q4KW_GLU=0` kill);
- Q4_K/Q5_K share the 8x32 sub-block layout: Q5_K adds the 5th bit from `qh[32]` to each nibble (same scale/min
  packing as Q4_K); Q6_K uses 16x16 sub-blocks (`ql[128]`, 2-bit `qh[64]`, int8 `scales[16]`, half `d`) with a
  per-16-chunk scale;
- activation tile `f16_tile` is converted once per launch (`k_f32_to_f16_tile`) into pool scratch; the
  `rms_norm_post_pre` norm-pair fusion still recognises a Q4KW prefill consumer (`y == nullptr`);
- fusion guards are width-aware: at `T > 32` the Q4KW prefill/multi/GLU paths decline the stock dense pair /
  SwiGLU-MMQ / gate+up / Q8_1 producer fusions for eligible weights; at `T <= 32` every stock fusion is unchanged.
- the opt-in mechanism census `GGML_CUDA_Q4KW_CENSUS=1` prints one INFO line per `(op, weight type)` at first
  launch (`Q4KW CENSUS ...`) and is how the weighted op-matrix fixture proves the path fires.

Session 4's in-place 16-row repack (`sizeof(q4kw_tile) == 16 * sizeof(block_q4_K)`), INT32 WMMA decode with
Q8_G256 per-32 activation scales, persistent 4 MiB activation cache and its `GGML_CUDA_Q4KW_CACHE` /
`GGML_CUDA_Q4KW_LOG` hooks are removed from the snapshot.

## Cross-session coordination

The parallel `rdna4-to-rdna3` session independently reached the same design for gfx1100/gfx1151 (prefill-only over
the original `block_q4_K` layout, `T <= 32` stock decode): its first repacked gfx11 port regressed `tg128`
-13.0 % on gfx1100 / -3.3 % on gfx1151, and its final prefill-only patch measured +14.7..16.5 % prefill with
decode parity and KLD PASS on both boxes (`origin/rdna4-to-rdna3` @ `562ab0ec3`, record
`wip/rdna4-to-rdna3/results/r692-q4kw-gfx11-port.md`).  That branch is based on r692, so its patch leaves the
RDNA4 repacked arm unchanged; **this campaign is the driver** (r693 Path B is the canonical RDNA4 design) and the
follow-on session will rebase its gfx11 prefill-only work onto this Path B header.  The gfx11 results below are
quoted from that session, not re-measured here.

## Session 5 changes (2026-12-29)

### Path A evaluation (not selected)

The session-4 repacked layout was measured at baseline on Glimmer INT4-Q4_K: stock pp512 1457.28 / tg128 37.28
t/s; Q4KW pp512 **1827.90 (+25.4 %)** / tg128 36.23 (-2.8 %).

Path A work done on that layout:

- specialized T=1 decode kernels (`k_q4kw_decode_t1` / `_glu_t1` / `_multi_t1`): only output token 0's `v=0`
  dot is scaled per sub-block instead of the full 8-token loop; token-0 arithmetic is unchanged (greedy hash
  `dfd9a851fc53` identical);
- a T=1 32-thread activation quantizer (`k_quant_f32_to_q8_g256_t1`, one warp per 256-value block, 4 lanes per
  32-value sub-block, token-0 slots only; bit-identical per-32 scales/quants);
- NWARPS scan for the T=1 kernels on Glimmer INT4 tg128: `4` 36.80, `8` 36.96, `16` 37.00, `32` 36.95 t/s.
  With NWARPS=16 + the T=1 quantizer: **37.05 t/s (-0.6 % vs stock 37.28)**.  The remaining ~0.18 ms/token is
  the standalone `k_quant_f32_to_q8_g256` launch chain (4 launches/layer = ~0.3 ms/token): closing it needs
  quantisation fused into the norm/GLU producers, which was not implemented because Path B reached exact stock
  decode parity without it and removes the in-place size constraint for Item 2.

### Path B implementation (selected)

- Rewrote the Q4KW prefill kernels to take `const block_q4_K *` and load each lane's `qs` bytes directly from
  the original row-major block (`hdr` = first 16 bytes of the block; `q4kw_load_qs` reproduces the exact byte
  arrangement the repack produced, so dequantisation is bit-identical to session 4's prefill arithmetic).
- Host dispatch is prefill-only (`src1->ne[1] > 32`); decode widths never enter Q4KW code.
- Removed the repack kernel/mutex/sets, `q4kw_tile`/`q8_g256_tile`, decode kernels, activation cache fields in
  `common-context.cuh`, and the `ggml-cuda.cu` buffer-free / graph-prepare / invalidate hooks.
- Width-aware guards in `ggml-cuda-try-fuse.cu` (gate+up Q4KW GLU, Q4KW multi, unary->Q8_1 producer),
  `mmq.cu` (dense pair, SwiGLU->MMQ down), `norm.cu` (post-pre Q4KW consumer), and `mm.cu` dispatch.

### Quant breadth — Q5_K and Q6_K (session 5 continuation)

- Generalized the Q4_K prefill/SwiGLU/multi kernels with a `QT` weight-type template (`q4kw_block_t<0/1/2>`):
  Q5_K loads the same `qs` group plus the `qh[32]` high-bit group and reconstructs 5-bit values into the existing
  WMMA dequant; Q6_K has dedicated cooperative kernels reading `ql/qh/scales/d` per 16-value sub-block.
- Extended eligibility to Q4_K/Q5_K/Q6_K and required same weight type for fused multi/GLU pairs (heterogeneous
  pairs fall back to the individual Q4KW prefill matmuls).
- Numeric family switch verified on the new types: Qwen3.8 Q6_K prefill KLD PASS 0.000127/99.479 %, Qwen3.8
  UD-Q4_K_M (mixed Q4_K/Q5_K/Q6_K) PASS 0.000288/99.218 %, Swift Q4_K_S PASS 0.000114/99.479 %; widths 32..8192
  and ub48/64 paths covered by the width probe/KLD matrix.

## Session 6 changes (2026-12-29)

### Q8_0 and IQ4_XS breadth (implemented, measured, DROPPED)

- Generalized the Q6_K cooperative kernels into a K-family template
  (`k_qkw_prefill_f16_coop`, `_coop_swiglu`, `_coop_multi`) over `qkw_traits<2>` = Q6_K (the refactor is
  bit-identical: the Q6_K KLD point matches the recorded session-5 base hash).
- Implemented and validated Q8_0 (raw `block_q8_0` int8 loads, per-block `d`, same-type guards inherited from the
  existing fused multi/GLU machinery) and IQ4_XS (raw `block_iq4_xs` nibbles with the `kvalues_iq4nl` v_perm
  codebook; the first scalar-table version was ~20 % slower still, the v_perm version is the recorded one).
- **Then dropped the loaders** (maintainer decision 2026-12-29, after the measurements below): on RDNA4 the stock
  paths for these two types are already fast — Q8_0 exact MMB i8 (~98 TFLOPS) and IQ4_XS MMQ (~98 TFLOPS) at the
  27B FFN prefill shape — while this FP16-WMMA family tops out around 80-96 TFLOPS there.  Enabling them dropped
  UD-Q4_K_M pp512 from +8-9 % to +0-2 % and UD-Q4_K_XL from +9-10 % to +4 % and made the pure Q8_0 model 15-17 %
  slower, while Q8_0's stock path is also exact (KLD 0.000000/100 %) and this arm is a lossy family switch.  The
  header now carries a comment recording why; the session-6 extra-types snapshot
  (`2026-12-29-q4kw-r693-q5q6-q8iq4xs-prefill.patch`) is kept only as the refuted record.  Do not re-add them
  without measuring the stock per-type throughput first; beating it would need an INT8-WMMA/exact family.
- Op-level `test-backend-ops perf` on the 27B FFN shape (single `MUL_MAT` `m=17408,n=512,k=5120`, identical
  `m=5120,n=512,k=17408` result in parentheses; `GGML_CUDA_Q4KW_MULTI=0` so perf's duplicated-node graph does not
  time the multi fusion; TFLOPS stock -> Q4KW):

  | weight type | stock | `GGML_CUDA_Q4KW=1` | delta |
  |---|---:|---:|---:|
  | Q4_K | 83.3 (80.0) | 95.7 (90.0) | +14.9 % (+12.6 %) |
  | Q5_K | 80.5 (78.1) | 92.3 (87.1) | +14.6 % (+11.5 %) |
  | Q6_K | 64.6 (63.9) | 67.1 (64.7) | +3.8 % (+1.3 %) |
  | Q8_0 | 98.4 (99.2) | 83.8 (78.4) | **-14.8 % (-21.0 %)** |
  | IQ4_XS | 97.8 (96.3) | 81.2 (76.4) | **-17.0 % (-20.7 %)** |

  At narrow widths `n=48/64` the K-family cooperative path is also behind stock for Q8_0/IQ4_XS (29-40 vs 45-71
  TFLOPS), so there is no width band where enabling them helps on RDNA4.  Q4_K/Q5_K remain the clear wins; Q6_K
  is a smaller win that still shows up as ~+7 % model-level pp512 through the fused SwiGLU/multi paths.

### Validation cleanup (item 3)

- **Weighted `MUL_MAT` op-matrix fixture** added to `~/llama.cpp` (`tests/test-backend-ops/gemm.cpp`, WIP only):
  `weights=true` so `src0` is a real WEIGHTS-buffer tensor, `ne[1]` a multiple of 16 and `T > 32`:
  eval cases `m=256,n=48,k=512` and `m=512,n=64,k=256` for Q4_K/Q5_K/Q6_K (the dropped Q8_0/IQ4_XS were removed
  from the fixture too), plus perf-shape cases at the 27B FFN shape (`m=17408/5120`, `n=48/64/512`).  With
  `GGML_CUDA_Q4KW=1 GGML_CUDA_Q4KW_CENSUS=1` the census reports `Q4KW CENSUS mul_mat type=...` for Q4_K/Q5_K/Q6_K
  and the 3 fixture cases pass 3/3 (and with Q4KW off).  To record the refuted arm, the same fixture with
  Q8_0/IQ4_XS included reached all five types and the five-type `type_a` regex ran **830/830 tests passed**; the
  cleaned snapshot's Q4_K/Q5_K/Q6_K fixture re-checked 3/3.
- **`q8_0` and `bf16` KV arms**: UD-Q4_K_M prefill KLD points recorded for both `--kv q8_0` and `--kv bf16`
  (family-switch base + same-kernel control), and both the default and EXTRA arms PASS (numbers under gates).
- **Server / multi-slot concurrency smoke**: `llama-server -np 4` on UD-Q4_K_M, 4 concurrent `/completion`
  requests (same 1.5k-char prose prompt, `n_predict=32`, temp 0, seed 42) with Q4KW default and with EXTRA on:
  all 4 responses per arm returned 118 chars, byte-identical across slots and across arms; no GPU fault/crash.
- **Multi-device arms**: this box has one GPU (1x R9700), so 2+ device `-sm tensor` / `-sm layer` prefill KLD,
  text and server concurrency are **not validated here** and are delegated to the gfx11/multi-device follower.
  Also unvalidated: gfx1100/gfx1151 compilation/execution (the kernels remain `GGML_CUDA_CC_IS_RDNA4`-gated), and
  cross-backend behaviour (out of scope by policy).

## Measured on RDNA4 gfx1201 (idle 1x R9700, f16 KV, FA on, sequential)

`llama-bench` (r=2-3) Path B vs stock:

| model | test | stock | `GGML_CUDA_Q4KW=1` | delta |
|---|---|---:|---:|---:|
| Muse-Glimmer 1.5 30B **INT4-Q4_K** (official) | `pp512` | 1462.12 t/s | **1772.61 t/s** | **+21.2 %** |
| | `pp2048` | 1397.63 t/s | **1708.58 t/s** | **+22.2 %** |
| | `pp8192` | 1388.61 t/s | **1672.62 t/s** | **+20.4 %** |
| | `tg128` d0 | 37.26 t/s | 37.23 t/s | parity (noise) |
| | `tg128` d4096 | 36.64 t/s | 36.63 t/s | parity |
| | `tg128` d16384 | 36.17 t/s | 36.18 t/s | parity |
| | `tg128` d65536 | 34.65 t/s | 34.64 t/s | parity |
| Glimmer UD-Q4_K_XL | `pp512` | 1371.13 t/s | **1659.21 t/s** | **+21.0 %** |
| Qwen3.8 27B Swift Q4_K_S | `pp512` | 1488.41 t/s | **1761.86 t/s** | **+18.4 %** |
| | `pp2048` | 1478.05 t/s | **1724.13 t/s** | **+16.6 %** |
| | `tg128` d0 | 34.55 t/s | 34.52 t/s | parity (noise) |
| Qwen3.8 27B Swift Q5_K_M | `pp512` | 1406.03 t/s | **1635.11 t/s** | **+16.3 %** |
| Qwen3.8 27B Q6_K | `pp512` | 1215.42 t/s | **1332.82 t/s** | **+9.7 %** |
| | `pp2048` | 1217.25 t/s | **1284.13 t/s** | **+5.5 %** |
| Qwen3.8 27B UD-Q4_K_M | `pp512` | 1570.73 t/s | **1717.75 t/s** | **+9.4 %** |
| | `pp2048` | 1554.08 t/s | **1672.50 t/s** | **+7.6 %** |
| | `pp8192` | 1414.25 t/s | **1537.17 t/s** | **+8.7 %** |
| Qwen3.8 27B UD-Q4_K_XL | `pp512` | 1506.26 t/s | **1688.94 t/s** | **+12.1 %** |
| | `pp2048` | 1496.47 t/s | **1635.48 t/s** | **+9.3 %** |
| | `pp8192` | 1372.65 t/s | **1523.11 t/s** | **+11.0 %** |
| Qwen4 35B-A3B UD-Q4_K_M | `pp512` / `tg128` | 4369.22 / 107.87 | 4343.68 / 107.64 | flat (noise; routed) |

4.8k quick prompt (DFlash2, `--spec-draft-n-max 15 --draft-p-min 0`, `-c 8192 -b 2048 -ub 1024`, f16 KV, seed 42,
`prose-rdna-boosts.txt`): the clean oracle is **prompt eval**, because the prefill family switch can change draft
proposals/acceptance so generation eval time is not apples-to-apples.

| model | prompt tokens | stock prompt eval | `GGML_CUDA_Q4KW=1` | delta |
|---|---:|---:|---:|---:|
| Glimmer INT4-Q4_K | 4867 | 3486.22 ms / 1396.07 t/s | **2992.55 ms / 1626.37 t/s** | **+16.5 %** |
| Qwen3.8 UD-Q4_K_M (Q4/Q5/Q6 breadth) | 5298 | 3868.33 ms / 1369.58 t/s | **3582.10 ms / 1479.02 t/s** | **+8.0 %** |

Path B prefill retains ~85 % of Path A's Q4_K prefill gain (Glimmer INT4 pp512 +21.2 % vs +25.4 %; Swift Q4_K_S
+18.4 % with Q5/Q6 breadth) while making decode exactly stock.  The gfx11 follower's prefill-only design measured
+14.7..15.6 % (fingon gfx1100) and +15.3..16.5 % (halo gfx1151) with `tg128` parity.

### Session 6 measurements (2026-12-29, same box, `r=2`)

`stock` = `GGML_CUDA_Q4KW=0`; `default` = `GGML_CUDA_Q4KW=1` (Q4_K/Q5_K/Q6_K); `extra` = the now-dropped
extra-types snapshot (`GGML_CUDA_Q4KW=1` + `GGML_CUDA_Q4KW_EXTRA_TYPES=1`, adds Q8_0/IQ4_XS — kept here as the
measurement record behind dropping those loaders).

| model | test | stock | default | delta | extra | delta |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.8 27B UD-Q4_K_M | `pp512` | 1548.00 | **1671.29** | **+8.0 %** | 1558.64 | +0.7 % |
| | `pp2048` | 1475.99 | **1606.78** | **+8.9 %** | 1509.76 | +2.3 % |
| | `pp8192` | 1492.08 | **1607.45** | **+7.7 %** | 1503.53 | +0.8 % |
| | `tg128` d0 | 34.19 | 34.22 | parity | 34.20 | parity |
| Qwen3.8 27B UD-Q4_K_XL | `pp512` | 1499.12 | **1640.43** | **+9.4 %** | 1563.87 | +4.3 % |
| | `pp2048` | 1432.47 | **1588.57** | **+10.9 %** | 1513.09 | +5.6 % |
| | `pp8192` | 1445.32 | **1576.63** | **+9.1 %** | 1505.58 | +4.2 % |
| | `tg128` d0 | 32.23 | 32.23 | parity | 32.23 | parity |
| Qwen3.8 27B Q8_0 | `pp512` | 1804.53 | 1804.5 (stock path) | 0 % | 1491.11 | **-17.4 %** |
| | `pp2048` | 1766.21 | 1766.2 | 0 % | 1459.17 | **-17.4 %** |
| | `pp8192` | 1725.25 | 1725.3 | 0 % | 1438.34 | **-16.6 %** |
| | `tg128` d0 | 20.62 | 20.62 | parity | 20.61 | parity |

The Q8_0 "default" arm is the stock path because Q8_0 is only admitted when EXTRA is on; the UD-M/UD-XL `extra`
rows show why the extra types are opt-in: IQ4_XS is 70-117 tensors of the big FFN weight set there and its Q4KW
prefill is slower than stock MMQ, so it eats most of the gain.  The earlier session-5 numbers (Glimmer INT4
+21.2/+22.2/+20.4 %, Swift Q4_K_S +18.4 %, Swift Q5_K_M +16.3 %, Q6_K +9.7 %, UD-M +9.4/+7.6/+8.7 %, UD-XL
+12.1/+9.3/+11.0 %) remain the reference for the default Q4_K/Q5_K/Q6_K arm; on this session's refactored header
UD-M default re-measured +8.0/+8.9/+7.7 % and Q6_K +6.9 % pp512 (run-to-run noise; KLD is bit-identical).

4.8k quick prompt prompt-eval (same DFlash2 flags, 5298 tokens, temp 1.0 seed 42, `-lv 4` timing line):

| model | stock | default | delta | extra | delta |
|---|---:|---:|---:|---:|---:|
| Qwen3.8 27B UD-Q4_K_M | 1367.32 t/s | **1472.52 t/s** | **+7.7 %** | 1388.96 t/s | +1.6 % |
| Qwen3.8 27B UD-Q4_K_XL | 1327.92 t/s | **1444.96 t/s** | **+8.8 %** | 1393.70 t/s | +5.0 % |
| Qwen3.8 27B Q8_0 | 1587.26 t/s | 1593.52 t/s (stock) | parity | 1345.29 t/s | **-15.2 %** |

## Numeric and correctness gates (final snapshot)

- **Prefill-logit family-switch KLD** (`--ub 2048 --ctx 2048 --chunks 3`, base `GGML_CUDA_Q4KW=0` vs
  candidate `GGML_CUDA_Q4KW=1`):
  - Glimmer UD-Q4_K_XL: **PASS** 0.000044 / 99.609 % (control 0.000340 / 99.251 %);
  - Swift Qwen3.8 Q4_K_S: **PASS** 0.000114 / 99.479 % (control 0.000388 / 98.827 %);
  - Qwen3.8 Q6_K: **PASS** 0.000127 / 99.479 % (control 0.000473 / 99.511 %);
  - Qwen3.8 UD-Q4_K_M (mixed Q4_K/Q5_K/Q6_K): **PASS** 0.000288 / 99.218 % (control 0.000433 / 99.088 %).
- **Decode-width KLD** (`--ub 4 --ctx 512 --chunks 2`; Path B decode is stock, so bit-identical):
  - Glimmer UD-Q4_K_XL: **PASS** 0.000000 / 100.000 % (control 0.000396 / 99.216 %);
  - Swift Qwen3.8 Q4_K_S: **PASS** 0.000000 / 100.000 % (control 0.000439 / 98.627 %);
  - Qwen3.8 UD-Q4_K_M: **PASS** 0.000000 / 100.000 % (control 0.000409 / 98.627 %).
  GPU fault journal clean on every run.
- **Width purity:** `test-logits-width-probe` P=4096 ub=512 PASS worst maxdiff 0 (flat + boundary) on Glimmer
  INT4, Swift Qwen3.8, Qwen3.8 Q6_K and Qwen3.8 UD-Q4_K_M.
- **Greedy / spec text:** plain greedy on the 4096-token context is identical stock vs Q4KW on Glimmer INT4
  (`dfd9a851fc53`), Swift (`db556809f0e6`) and Qwen3.8 UD-Q4_K_M (`db556809f0e6`); full 4867-token prompt plain
  greedy is identical on Swift Q4_K_S (`48f4f25c975b`) and Glimmer INT4 (`15e83e079e74` spec), but Qwen3.8 UD-Q4_K_M
  (153 -> 157 chars, `d765fa744575` -> `773b30717b91`) and Qwen3.8 Q6_K (`d03d0bc727a8` -> `6c847ce06d5e`) flip a
  greedy near-tie once Q5_K/Q6_K weights join the lossy prefill family switch (KLD remains better than the
  same-kernel control); the temp-0 DFlash2 spec text matches its plain full-prompt arm in both cases.
- **Session 6 additions** (`--family-switch`, base `GGML_CUDA_Q4KW=0`, candidate as named; UD-M/Q6_K bases above
  were re-run with the refactored header and read the same values).  The default-arm points below are the
  **current** snapshot; the "extra" points were measured on the refuted extra-types snapshot before its loaders
  were dropped and are kept as the record of that arm:
  - Qwen3.8 UD-Q4_K_M prefill, default: **PASS** 0.000288 / 99.218 % (control 0.000433 / 99.088 %, unchanged and
    bit-identical); extra (refuted snapshot): 0.000284 / 99.022 %;
  - Qwen3.8 UD-Q4_K_XL prefill (new base PPL 6.1922, control 0.000482 / 98.827 %): default **PASS** 0.000292 /
    99.055 %; extra **PASS** 0.000330 / 99.185 %;
  - Qwen3.8 Q8_0 prefill (new base PPL 6.2161, control 0.000394 / 98.990 %): default **PASS** 0.000000 /
    100.000 % (stock path — Q8_0 not admitted); extra **PASS** 0.000361 / 99.218 %;
  - decode-width ub4: UD-Q4_K_M extra **PASS** 0.000000 / 100.000 %; UD-Q4_K_XL default and extra **PASS**
    0.000000 / 100.000 %; Q8_0 extra **PASS** 0.000000 / 100.000 % (controls 0.000409 / 98.627 %, 0.000392 /
    98.824 % and 0.000343 / 99.020 %);
  - `q8_0` KV prefill UD-Q4_K_M (new base, control 0.000451 / 98.794 %): default **PASS** 0.000329 / 99.153 %;
    extra **PASS** 0.000322 / 99.153 %;
  - `bf16` KV prefill UD-Q4_K_M (new base, control 0.000435 / 98.762 %): default **PASS** 0.000313 / 98.860 %;
    extra **PASS** 0.000300 / 99.153 %;
  - Glimmer UD (0.000044/99.609 %), Swift Q4_K_S (0.000114/99.479 %) and Qwen3.8 Q6_K (0.000127/99.479 %) KLD
    re-verified unchanged after the Q6_K/K-family refactor; GPU fault journal clean on every run;
  - width purity with the final header: UD-Q4_K_M extra **PASS**, UD-Q4_K_XL extra **PASS**, Qwen3.8 Q8_0 extra
    **PASS**, Qwen3.8 Q6_K default **PASS** (all worst maxdiff 0, flat + boundary);
  - plain + temp-0 DFlash2 spec greedy text, full 4.8k prompt `-n 128` temp 0 seed 42 (each spec arm matches its
    plain arm): UD-Q4_K_M stock == extra `601 chars sha=e1b97a9dc517`, default `565 chars sha=c38818d6110c`
    (near-tie flip); UD-Q4_K_XL stock `602 chars sha=93c1c4708e98`, default `534 chars sha=412b732545a5`,
    extra `534 chars sha=7b54a1ae72b3` (near-tie flips); Qwen3.8 Q8_0 stock == default `535 chars
    sha=2eb597253646`, extra `536 chars sha=efad2aa9a83e` (one-char near-tie flip).  These are recorded as
    near-tie divergences of the lossy family switch; KLD is better than the same-kernel control in every arm.
- `test-backend-ops MUL_MAT` (session 6): the weighted fixture (`m=256,n=48,k=512` and `m=512,n=64,k=256`,
  `weights=true`) reaches Q4KW for Q4_K/Q5_K/Q6_K and passes 3/3 on the cleaned snapshot (census confirms the
  three types).  While the refuted extra-types snapshot existed the same fixture covered Q8_0/IQ4_XS too (5/5,
  census for all five) and the five-type `type_a` regex ran **830/830 tests passed**.  The earlier "Q4KW not
  reached by the op matrix" caveat (weighted cases had `m=6170`/`1000`, not multiples of 16) is closed by the
  fixture.  Note perf mode duplicates the op node so multi-projection fusion fires unless
  `GGML_CUDA_Q4KW_MULTI=0` is set.
- **Server smoke:** UD-Q4_K_M `llama-server -np 4`, 4 concurrent `/completion` requests (temp 0 seed 42) returned
  118 chars each, identical across slots and across the default/extra arms; no errors/faults.

## Memory and load cost (Path B)

- No weight repack and no persistent activation cache: **zero** steady-state weight/VRAM cost and **zero** repack
  time (session 4 spent ~86 ms once and kept a 4 MiB cache).  Model load path is identical to stock.
- Prefill scratch is the transient `f16_tile` pool allocation per launch (same layout for Q4_K/Q5_K/Q6_K):
  ~21 MiB at `ub=512`, ~82 MiB at `ub=2048` on Glimmer's 19 968-wide FFN; released with the pool.

## What is still open

1. **Path B prefill gap — deferred to `TODO` #511.**  The ~3-4 % gap is **only relative to the old repacked
   Path A** (Glimmer INT4-Q4_K pp512 1772.61 vs 1827.90 t/s), not to stock: Path B remains +16-22 % prefill over
   stock and is the selected design.  Maintainer decision 2026-12-29: not required for this campaign; track the
   optional shared-staged/coalesced original-layout read optimization in `TODO` #511.
2. **Quant breadth (Item 2 residual) — Q8_0/IQ4_XS dropped (refuted), Q4_K/Q5_K/Q6_K only.**  Q8_0 and IQ4_XS
   were implemented and correctness-validated, then dropped after measurement (15-21 % slower than stock on
   RDNA4; loaders removed, refuted snapshot kept).  Remaining untried types are IQ4_NL (7/6 tensors on UD-M/XL),
   Q3_K (7/3), IQ3_S (4/1), and Q4_0/Q5_0 on other packs — IQ4_NL is served by an exact default-on RDNA4 MMB i8
   path (~98 TFLOPS class), so measure stock per-type throughput with `test-backend-ops perf` before writing a
   loader: the FP16-WMMA family has to beat ~98 TFLOPS there to be worth carrying.
3. **Validation cleanup — closed on this box except multi-device.**  Weighted multiple-of-16 `MUL_MAT` fixture
   added for Q4_K/Q5_K/Q6_K and Q4KW-reached (census, 3/3); `q8_0` and `bf16` KV prefill KLD arms recorded and
   PASS; 4-slot server concurrency smoke passed.  **Still open/delegated:** 2+ device `-sm tensor` / `-sm layer`
   prefill KLD, text and server arms cannot be run on this 1-GPU box — delegate to the gfx11/multi-device
   follower; gfx1100/gfx1151 kernel execution and cross-arch validation likewise.
4. **Architecture breadth (gfx11):** the follower session measured the prefill-only design on gfx1100 and gfx1151
   (+14.7..16.5 % prefill, decode parity, KLD PASS); it will rebase its gfx11 prefill-only work onto this Path B
   header (which carries the `qkw_traits<2>` Q6_K K-family, the census, the clean Q4_K/Q5_K/Q6_K-only dispatch and
   the weighted op-matrix fixture in the WIP test tree).  RDNA4 kernels remain gated
   `GGML_CUDA_CC_IS_RDNA4` until that rebase lands.
5. **MoE / routed `MUL_MAT_ID`:** Qwen4 35B-A3B Q4_K_M/X_L stays flat; routed experts are not served by Q4KW.
6. **Promotion/credit/licensing:** MIT attribution (`third_party/ruuts/`, `CONTRIBUTORS.md`), the extended
   `NOTICE`/`third_party/ruuts/README.md` scope for Q4KW (same upstream `ruuts/muse-glimmer-1.5-r9700`, pinned
   `2ed2860f10df725c62417565d2d5531d8effba7b`; existing directory covers block 0016 only), `ENVIRONMENT.md`/
   `DIAGNOSTIC.md` rows for `GGML_CUDA_Q4KW` / `_GLU` / `_MULTI`, and the maintainer's numeric-family /
   block-placement decision are owed before anything moves into `patches/`.

## Reproduce

- Enable: `GGML_CUDA_Q4KW=1`; A/B kills: `GGML_CUDA_Q4KW_GLU=0`, `GGML_CUDA_Q4KW_MULTI=0`; mechanism census:
  `GGML_CUDA_Q4KW_CENSUS=1`.  (Session 4's `GGML_CUDA_Q4KW_CACHE` and `GGML_CUDA_Q4KW_LOG` switches are removed
  with the repack/cache machinery; Q8_0/IQ4_XS are not served.)
- Apply current snapshot to a fresh `rdna-boosts` @ `2596623e1` tree:
  `git apply wip/q4kw-rdna4-general/patches/2026-12-29-q4kw-r693-q5q6-prefill-clean.patch`.
- Current `~/llama.cpp` working tree (branch `wip-q4kw-rdna4` @ `5722391e7`, built at `build-rocm`) carries the
  same source diff; run `HIP_VISIBLE_DEVICES=0` and never run benchmarks in parallel.
- Glimmer quick arm: `CTK=f16 CTV=f16 ./scripts/quick.sh name GGML_CUDA_Q4KW=1` (script is the UD-Q4_K_XL path;
  point `MODEL`/`DRAFT` at the INT4-Q4_K pair for the official model).
- KLD: `scripts/gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_Q4KW=0"
  --candidate-env "GGML_CUDA_Q4KW=1" --model <model> --ctx 2048 --chunks 3 --ub 2048` (prefill path); use
  `--ctx 512 --chunks 2 --ub 4` for the decode-width point, and `--kv q8_0` / `--kv bf16` for the KV-cache arms.
- Weighted op-matrix / census: `GGML_CUDA_Q4KW=1 GGML_CUDA_Q4KW_CENSUS=1
  ./build-rocm/bin/test-backend-ops test -o MUL_MAT -p 'm=256,n=48,k=512.*weights=1'` (perf:
  `... perf -o MUL_MAT -p 'm=17408,n=512,k=5120.*weights=1'`; set `GGML_CUDA_Q4KW_MULTI=0` for single-op timing).

## Rules / handoff

- Experimental only: never apply anything from `wip/` or `archive/work/` to the delivery without the
  maintainer's promotion instruction; no TODO item without explicit approval.
- Keep every hypothesis measurement-first: same-seed greedy text + width purity + KLD at both prefill and
  decode width; an op-benchmark or end-to-end number alone cannot claim a numeric family.
- Close-out: promote the validated Q4KW work into existing blocks (or a new block only with maintainer
  approval), add credit/attribution, record the gates, and move this campaign to `archive/work/` with no stub.
