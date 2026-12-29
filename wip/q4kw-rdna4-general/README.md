# wip/q4kw-rdna4-general — Q4KW breadth, decode parity and promotion-readiness

**Status:** OPEN, seeded 2026-12-29 from
[`archive/work/glimmer-30b-rdna4-opt/`](../../archive/work/glimmer-30b-rdna4-opt/README.md) session 3.  This is a
**scoping/handover campaign for later work** — nothing here is in `patches/`, no delivery block is
proposed, and no `TODO` handle is taken.  The Q4KW arm stays **opt-in and default OFF**
(`GGML_CUDA_Q4KW=1`) until the follow-up work below lands and the maintainer makes a promotion
decision.

A self-contained copy of the current WIP snapshot is in
[`patches/2026-12-29-q4kw-prefill-optin.patch`](patches/2026-12-29-q4kw-prefill-optin.patch)
(cumulative against r686 + `0001` + `0002`); the Glimmer quick harness is copied to
[`scripts/quick.sh`](scripts/quick.sh).  Q4KW is derived from ruuts'
`github.com/ruuts/muse-glimmer-1.5-r9700` (MIT) `q4kw-rdna4.cuh`; credit is owed before any
promotion (`CONTRIBUTORS.md`, and a `third_party/` attribution record if shipped).

## What was proven on Muse-Glimmer 1.5 30B (RDNA4 gfx1201, f16 KV, idle 1x R9700)

The mechanism is generic in shape: it rewrites any eligible dense Q4_K `MUL_MAT` weight in place
into a 16-row tile layout (`sizeof(q4kw_tile) == 16 * sizeof(block_q4_K)`), then dispatches purely
by batch width:

- `T <= 32` (`k_q4kw_decode`): pure-INT32 WMMA over Q8_G256 activations, with a per-graph activation
  cache across consecutive matmuls sharing `src1` (Q/K/V, gate/up);
- `T > 32` (`k_q4kw_prefill_f16` / `k_q4kw_prefill_f16_coop`): 128x128 FP16-WMMA prefill, plus a
  fused gate+up+SwiGLU kernel;
- lazy repack once per weight buffer before graph capture, guarded so stock fusions never read a
  repacked weight.

Measured on Glimmer (r686 + `0001` + `0002`):

| arm | stock | `GGML_CUDA_Q4KW=1` |
|---|---:|---:|
| `llama-bench pp512` | 1438-1453 t/s | **1752.8-1753.2 t/s (+21 %)** |
| `llama-bench pp2048` | 1409.6 t/s | **1702.8 t/s (+20.8 %)** |
| quick 4867-token prompt | 1387-1398 t/s | **1624-1650 t/s (-15 % prompt time)** |
| quick default total prompt+eval | ~4790 ms | **~4212 ms (-11.5 %)** |
| plain `llama-bench tg128` | 37.31 t/s | 36.13 t/s (**-3.2 %**; cache recovered from -6.3 %) |

Numeric checks already run on Glimmer: prefill-logit family-switch KLD **PASS** (mean KLD
0.000044, same-top-p 99.609 %, control `-ub 256` 0.000340 / 99.251 %), same-seed greedy f16 text
identical (`02b981f1f8ed`), `test-logits-width-probe` PASS worst maxdiff 0, cache on/off
width-probe hash identical (`4c05a2d148849102`), `test-backend-ops MUL_MAT type_a=q4_K` 229/229 OK
for this mechanism.

## Current limits (why this is a follow-up campaign)

1. **RDNA4 only.** gfx12 WMMA intrinsics and `GGML_CUDA_CC_IS_RDNA4` gates; gfx1100 / gfx1151 are
   untested and currently declined.
2. **Q4_K only.** No Q5_K / Q6_K / Q8_0 / IQ4_NL / Q4_0 variants.
3. **Dense `MUL_MAT` only.** `MUL_MAT_ID` / routed MoE expert banks are blocked; MoE models would
   only get their dense attention/FFN layers (if eligible).
4. **Decode T=1 regression** (~3.2 % on Glimmer plain tg128).  Decode is not yet at parity; ruuts'
   multi-projection decode fusion and decode-width tuning were not ported.
5. **Numeric family switch.** Prefill FP16-WMMA and decode Q8_G256 differ from the stock int8
   MMQ/MMVQ arithmetic; prefill KLD is recorded, but decode-width KLD/gates and the default-on
   numeric policy decision are still owed.
6. **Promotion/credit/licensing.** The code is MIT-derived and must carry proper attribution
   (`CONTRIBUTORS.md`, include/licence notice); the default-on policy and any block placement are
   maintainer decisions.

## Breadth / follow-up items (ranked; no TODO filed without approval)

1. **Decode T=1..8 parity and multi-projection.**
   - Profile `k_q4kw_decode` against stock RDNA4 MMVQ; tune NWARPS/NCG and occupancy;
   - port the QKV+gate multi-projection decode/prefill kernel (`k_q4kw_decode_multi`,
     `k_q4kw_prefill_f16_coop_multi`) and hook it into the dense multi matcher (the existing
     `GGML_CUDA_MMQ_FEW_MULTI` / pair paths must stand down for repacked weights);
   - target: no plain `tg128` regression, and a decode-width greedy/KLD gate.
2. **Model breadth (dense Q4_K).**  Measure on other local dense Q4_K models (e.g. Qwen3.6/27B /
   Qwen3.8/27B Q4_K variants) and shapes (pp512/2048/8192, spec/verify, f16 and q8_0 KV,
   1/2+ devices).  Record which model shapes win or lose; do not assume the Glimmer +21 % transfers.
3. **Fusions and layout guards.**  Audit every stock fusion that can consume dense Q4_K: dense pair
   (`mul_mat_q_pair`), `mmq_few_multi`, row-concat, dual-output, `GLU -> MMQ down`,
   `unary(sigmoid) -> MUL -> matmul` Q8_1 (F32-elision), plus any new fusions after a rebase.
   Support/decline bias, GEGLU/ReGLU, scaled weights, non-SwiGLU GLU, views, multiple contexts.
   Keep the activation cache correct across graph capture/replay and in-place/reused buffers.
4. **Quant breadth.**  Add Q5_K / Q6_K / Q8_0 / IQ4_NL repack + kernels where profitable; each type
   needs its own repack layout, support predicate and numeric/gate records (do not assume Q4_K
   kernels generalise).
5. **Architecture breadth.**  Port the WMMA paths to gfx11 (RDNA3/RDNA3_5) with their intrinsics
   and per-arch tuning; keep RDNA4 default scoped until cross-arch builds/coherence pass
   (`fingon` gfx1100, `halo` gfx1151).
6. **MoE / routed experts (larger item).**  Decide whether `MUL_MAT_ID` Q4_K expert banks deserve
   a Q4KW path or stay on the existing routed compact MMQ; if attempted, treat it as a separate
   campaign with its own oracle (expert-table layout, cache/arena interaction, take-over promises).
7. **Robustness / integration.**  Repack cost and memory on load (measure cold repack time, server
   model switch, multiple weight buffers, buffer-free invalidation), thread-safety of the repack
   set, `token_embd`/tied-output rules, `GGML_CUDA_Q4KW` default-off and kill-switch docs
   (`ENVIRONMENT.md` / `DIAGNOSTIC.md` only at promotion), and a clean `--fit`/VRAM-accounting check
   (the only steady extra is the 4 MiB activation-cache buffer plus pool scratch).
8. **Numeric policy and promotion gate set.**  Prefill KLD is recorded on Glimmer; add a
   decode-width KLD/greedy/width-purity point (and the exact per-family rule for a numeric exception
   or family switch), `test-backend-ops MUL_MAT` for every added type, coherence/acceptance on a
   spec arm, and cross-arch builds.  Only then ask the maintainer for a block/promotion decision;
   do not create a block or default-on switch without approval.

## Reproduce (current snapshot; adjust paths if the Glimmer campaign has moved to `archive/work/`)

- Enable: `GGML_CUDA_Q4KW=1`; A/B kills: `GGML_CUDA_Q4KW_GLU=0`, `GGML_CUDA_Q4KW_CACHE=0`.
- `~/llama.cpp` `rdna-boosts` @ `8ae973615` with the cumulative patch applied; built at
  `build-rocm` (run `HIP_VISIBLE_DEVICES=0`; never run benchmarks in parallel; `llama-cli` gets
  `--single-turn`).
- Quick arm: `CTK=f16 CTV=f16 ./scripts/quick.sh name GGML_CUDA_Q4KW=1` (written for the Glimmer
  files; copy/adapt for another model).
- KLD: `scripts/gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_Q4KW=0"
  --candidate-env "GGML_CUDA_Q4KW=1" --model <Q4_K model> --ctx 2048 --chunks 3 --ub 2048`.

## Rules / handoff

- Experimental only: never apply anything from `wip/` or `archive/work/` to the delivery without the
  maintainer's promotion instruction; no TODO item without explicit approval.
- Keep every hypothesis measurement-first: compare same-seed greedy text + width purity + KLD /
  decode-width logits; an op-benchmark or end-to-end number alone cannot claim a numeric family.
- When the Glimmer campaign is archived, this directory remains the live entry point for Q4KW; its
  snapshot copy here is intentional so the work does not depend on the archived path.
- Close-out: promote the validated Q4KW work into existing blocks (or a new block only with
  maintainer approval), add credit/attribution, record the gates, and move this campaign to
  `archive/work/` with no stub.
