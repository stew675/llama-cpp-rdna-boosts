# wip/q4kw-rdna4-general — Q4KW breadth, decode parity and promotion-readiness

**Status:** OPEN, seeded 2026-12-29 from
[`archive/work/glimmer-30b-rdna4-opt/`](../../archive/work/glimmer-30b-rdna4-opt/README.md) session 3; session 4
(2026-12-29) wired the multi-projection path, persisted the activation cache, moved the Q8_G256 decode
activation scales to per-32, restored the Glimmer norm-pair fusion for Q4KW consumers, and ran the breadth /
decode-width numeric gates below.  Still a **campaign only** — nothing here is in `patches/`, no delivery block
is proposed, and no `TODO` handle is taken.  The Q4KW arm stays **opt-in and default OFF**
(`GGML_CUDA_Q4KW=1`) until the remaining items land and the maintainer makes a promotion decision.
Current disposition (maintainer, 2026-12-29): keep the arm opt-in default OFF so consumers can choose the
prefill-focused arm (Q4KW) versus stock decode; promotion is not requested while the T=1 decode loss stands.

Current snapshot: [`patches/2026-12-29-q4kw-r693-breadth-decode.patch`](patches/2026-12-29-q4kw-r693-breadth-decode.patch)
(sha256 `eb23ecfd75130d55619681a3bd948d0b7330d6f30090fe8642fb72d5f531d776`, against `~/llama.cpp`
`rdna-boosts` @ r693 `2596623e1`).  The earlier cumulative r686 snapshot
[`patches/2026-12-29-q4kw-prefill-optin.patch`](patches/2026-12-29-q4kw-prefill-optin.patch) is kept as the
original handover.  Q4KW is derived from ruuts'
`github.com/ruuts/muse-glimmer-1.5-r9700` (MIT) `q4kw-rdna4.cuh`; credit is owed before any
promotion (`CONTRIBUTORS.md`, and a `third_party/` attribution record if shipped).

## Mechanism

Any eligible dense Q4_K `MUL_MAT` weight is rewritten in place into a 16-row tile layout
(`sizeof(q4kw_tile) == 16 * sizeof(block_q4_K)`), then dispatched purely by batch width:

- `T <= 32` (`k_q4kw_decode` / `k_q4kw_decode_multi`): pure-INT32 WMMA over Q8_G256 activations with
  **per-32 activation scales** (`d[8][16]`), and a per-graph activation cache across consecutive matmuls
  sharing `src1` (Q/K/V, gate/up), now kept while no written output overlaps the cached source buffer;
- `T > 32` (`k_q4kw_prefill_f16` / `_coop` / `_coop_multi`): 128x128 FP16-WMMA prefill, plus a fused
  gate+up+SwiGLU kernel;
- Q/K/V (or any adjacent same-`src1` dense Q4_K MUL_MATs not taken by the gate+up+SwiGLU arm) are fused by
  `ggml_cuda_q4kw_multi_try_fuse` into one launch at decode width and one cooperative grid at `T > 64`;
  `GGML_CUDA_Q4KW_MULTI=0` is the A/B kill;
- lazy repack once per weight buffer before graph capture, serialized with a repack mutex, guarded so stock
  fusions never read a repacked weight.  `GGML_CUDA_Q4KW_LOG=1` prints the repacked tensor count/bytes.

## Session 4 changes (current snapshot, 2026-12-29)

1. **Multi-projection fusion wired.**  The WIP header already contained `k_q4kw_decode_multi`,
   `k_q4kw_prefill_f16_coop_multi` and `ggml_cuda_q4kw_mul_mat_multi`, but nothing called them.  A dense
   Q4KW matcher now fuses adjacent repacked MUL_MATs sharing `src1` (Q/K/V on Glimmer); gate/up stays with
   the existing fused SwiGLU arm.  pp512 +3.4 % on Glimmer alone from this path.
2. **Activation cache persistence.**  `mmq_few_y_invalidate_if_overlaps()` is now used for non-fused nodes
   and fused groups, so the Q8_G256 cache survives nodes that do not overwrite its source.  On Glimmer
   quant launches fell 2358 -> 1890 over 9 decode tokens (one fewer per layer/token; the `intra`/gate
   source is reused).
3. **Per-32 activation scales.**  The Q8_G256 decode layout now carries one scale per 32-value block
   instead of one per 256.  Decode-width KLD improved from 0.001678 / 97.451 % to 0.000355-0.000403 /
   99.0-99.6 % on the two models, beating the same-kernel ubatch control.  A per-64 variant was measured as
   a speed alternative (mat ~1 % faster) but read 0.000664 / 98.431 % on Swift (worse than its 0.000439 /
   98.627 % control), so it was not kept.  Decode-glu was made a two-pass up/gate reduction and the WMMA
   dot pair combined so `decode_glu` stays at 208 VGPR with no scratch.
4. **Norm-pair fusion restored for Q4KW consumers.**  `rms_norm_post_pre` previously declined whenever the
   next matmul was not MMVQ; it now fuses the sandwich norms for a repacked Q4KW consumer with `y == nullptr`
   (no Q8_1 output), recovering the 2 extra norm launches/layer without changing arithmetic.
5. **Fusion guards audited.**  Added repacked-weight declines in `ggml_cuda_should_fuse_mul_mat_vec_q`
   (closes the matmul+bias fusion path) and `ggml_cuda_mul_mat_vec_q_group_candidate`; the existing guards
   cover dense pair, few-row multi, row-concat, dual-output, `GLU -> MMQ down`, `gate+up`, and
   `unary(sigmoid) -> MUL -> matmul` Q8_1.  `prepare_graph` now checks the repacked/blocked sets before the
   shape predicates so steady-state graph scans are cheap, and repack itself is serialized across contexts.

## Measured on RDNA4 gfx1201 (idle 1x R9700, f16 KV, FA on, sequential)

`llama-bench` (r=3-4) and the DFlash2 quick arm (`--spec-draft-n-max 15 --draft-p-min 0`, 4867-token prose,
n=128, temp 1.0, seed 42):

| model | arm | stock | `GGML_CUDA_Q4KW=1` | delta |
|---|---|---:|---:|---:|
| Muse-Glimmer 1.5 30B **INT4-Q4_K** (official) | `pp512` | 1442.0 t/s | **1802.3 t/s** | **+25.0 %** |
| | `tg128` | 37.21 t/s | 36.18 t/s | **-2.8 %** |
| | quick DFlash2 eval | 1329.5 ms / 95.5 t/s | **1254.9 ms / 101.2 t/s** | **+5.9 % t/s** |
| Muse-Glimmer 1.5 30B UD-Q4_K_XL | `pp512` | 1364.6 t/s | **1691.1 t/s** | **+23.9 %** |
| | `tg128` | 36.67 t/s | 35.49 t/s | -3.2 % |
| Qwen3.8 27B Swift Q4_K_S | `pp512` | 1474.7 t/s | **1772.8 t/s** | **+20.2 %** |
| | `tg128` | 34.53 t/s | 33.51 t/s | -3.0 % |
| Qwen3.8 27B UD-Q4_K_M | `pp512` | 1545.7 t/s | **1620.7 t/s** | **+4.9 %** |
| | `tg128` | 34.22 t/s | 33.85 t/s | -1.1 % |
| | quick DFlash2 eval | 2260.5 ms / 56.2 t/s | **2058.6 ms / 61.7 t/s** | **+9.8 % t/s** |
| Qwen3.8 27B UD-Q4_K_XL | `pp512` | 1493.8 t/s | **1539.9 t/s** | **+3.1 %** |
| | `tg128` | 32.25 t/s | 32.02 t/s | -0.7 % |
| Qwen4 35B-A3B UD-Q4_K_M / _XL | `pp512` / `tg128` | flat | flat | 0 (see limits) |

Repack cost (Glimmer INT4, 417 repacked Q4_K weights of 418 — `token_embd` is blocked — 14.6 GiB; census `GGML_CUDA_Q4KW_LOG=1`): 751 `k_repack_q4k_to_q4kw` launches 61.9 ms + 751 D2D
copy chunks 24.2 ms = **~86 ms once** per process at first graph compute; temporary slab <= 32 MiB; steady
extra is the 4 MiB activation-cache buffer plus pool scratch (Glimmer f16 prefill tile scratch is ~21 MiB at
`ub=512`, ~82 MiB at `ub=2048`).  No persistent extra weight VRAM.

## Numeric and correctness gates (session 4, current snapshot)

- **Prefill-logit family-switch KLD** (`--ub 2048 --ctx 2048 --chunks 3`, base `GGML_CUDA_Q4KW=0` vs
  candidate `GGML_CUDA_Q4KW=1`):
  - Glimmer UD-Q4_K_XL: **PASS** mean KLD 0.000044 / same-top-p 99.609 % (control 0.000340 / 99.251 %);
  - Swift Qwen3.8 Q4_K_S: **PASS** mean KLD 0.000120 / same-top-p 99.185 % (control 0.000388 / 98.827 %).
- **Decode-width KLD** (`--ub 4 --ctx 512 --chunks 2`; reaches the Q8_G256 decode path):
  - Glimmer UD-Q4_K_XL: **PASS** 0.000355 / 99.608 % (control 0.000396 / 99.216 %);
  - Swift Qwen3.8 Q4_K_S: **PASS** 0.000403 / 99.020 % (control 0.000439 / 98.627 %).
  Both beat the same-kernel ubatch control on both metrics; GPU fault journal clean.
- **Width purity:** `test-logits-width-probe` P=4096 ub=512 PASS worst maxdiff 0 (flat + boundary) on
  Glimmer INT4 and Swift Qwen3.8; Q4KW vs stock hashes differ as expected for a numeric family, while
  `GGML_CUDA_Q4KW_MULTI=0/1` hashes are identical.
- **Greedy text:** identical stock vs Q4KW on Glimmer UD (`3b9d36a3e49e`), Glimmer INT4 (`3b9d36a3e49e`),
  Swift Qwen3.8 (`1acb04bd9104`), Qwen3.8 UD-Q4_K_M (`46998cb4f72b`), and the DFlash2 spec arm at temp 0 on
  Glimmer INT4 (`15e83e079e74`) and Qwen3.8 Q4_K_M (`d765fa744575`).
- `test-backend-ops MUL_MAT -p type_a=q4_K`: 229/229 PASS with `GGML_CUDA_Q4KW=1`.

## What is still open

1. **Decode T=1 parity (~2.5-3 % plain `tg128` loss remains).**  The 0.26-0.28 ms/token gap is roughly half
   Q4KW mat throughput + per-32 scale math and half the standalone `k_quant_f32_to_q8_g256` launch per unique
   activation (2.7 ms / 9 tokens on Glimmer).  Fusing the activation quant into the norm producer or removing
   the remaining scale overhead would close it; per-64 scales are not an acceptable trade (see above).
   Alternative studied 2026-12-29: a **layout-preserving prefill kernel** that reads the original
   `block_q4_K` layout and dequantizes into WMMA fragments on the fly (no in-place repack), leaving decode
   entirely stock; this trades rewrite effort for an exact/stock decode path and would drop the repack,
   per-graph cache and Q4KW decode machinery if it retains the prefill win.
2. **Quant breadth:** Q5_K / Q6_K / Q8_0 / IQ4_NL / Q4_0 variants (each needs its own repack layout/kernels;
   Q5_K/Q6_K blocks are larger than `block_q4_K`, so their in-place size invariant does not transfer).
3. **Architecture breadth:** gfx11 (RDNA3/RDNA3_5) WMMA variants; all kernels here are under `RDNA4` and the
   dispatch is gated `GGML_CUDA_CC_IS_RDNA4`.
4. **MoE / routed `MUL_MAT_ID`:** Qwen4 35B-A3B Q4_K_M/X_L is flat because its 48 Q4_K tensors are all
   routed `ffn_gate_exps`/`ffn_up_exps` (blocked by the MUL_MAT_ID guard; `GGML_CUDA_Q4KW_LOG=1` confirms 0 repacked); leaving routed experts on the
   existing compact MMQ is the current decision (separate campaign if ever attempted).
5. **Multi-device / cross-arch validation:** this box has one RDNA4 GPU; 2+ device tensor/layer arms and
   gfx1100/gfx1151 builds/coherence are unmeasured here.
6. **Promotion/credit/licensing:** MIT attribution (`third_party/ruuts/`, `CONTRIBUTORS.md`),
   `ENVIRONMENT.md`/`DIAGNOSTIC.md` rows for `GGML_CUDA_Q4KW*`, and the maintainer's numeric-family /
   block-placement decision are still owed before anything moves into `patches/`.

## Reproduce

- Enable: `GGML_CUDA_Q4KW=1`; A/B kills: `GGML_CUDA_Q4KW_GLU=0`, `GGML_CUDA_Q4KW_CACHE=0`,
  `GGML_CUDA_Q4KW_MULTI=0`; census `GGML_CUDA_Q4KW_LOG=1`.
- Apply current snapshot to a fresh `rdna-boosts` @ `2596623e1` tree:
  `git apply wip/q4kw-rdna4-general/patches/2026-12-29-q4kw-r693-breadth-decode.patch`.
- Current `~/llama.cpp` working tree (branch `wip-q4kw-rdna4`, built at `build-rocm`) carries the same
  source diff; run `HIP_VISIBLE_DEVICES=0` and never run benchmarks in parallel.
- Glimmer quick arm: `CTK=f16 CTV=f16 ./scripts/quick.sh name GGML_CUDA_Q4KW=1` (script is the r686
  UD-Q4_K_XL path; point `MODEL`/`DRAFT` at the INT4-Q4_K pair for the official model).
- KLD: `scripts/gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_Q4KW=0"
  --candidate-env "GGML_CUDA_Q4KW=1" --model <Q4_K model> --ctx 2048 --chunks 3 --ub 2048` (prefill path);
  use `--ctx 512 --chunks 2 --ub 4` for the decode-width point.

## Rules / handoff

- Experimental only: never apply anything from `wip/` or `archive/work/` to the delivery without the
  maintainer's promotion instruction; no TODO item without explicit approval.
- Keep every hypothesis measurement-first: same-seed greedy text + width purity + KLD at both prefill and
  decode width; an op-benchmark or end-to-end number alone cannot claim a numeric family.
- Close-out: promote the validated Q4KW work into existing blocks (or a new block only with maintainer
  approval), add credit/attribution, record the gates, and move this campaign to `archive/work/` with no stub.
