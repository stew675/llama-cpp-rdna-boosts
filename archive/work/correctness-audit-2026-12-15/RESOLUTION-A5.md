# A5 resolution — the exact F32 seqpar gather wire is default ON (bit-identical to seqpar off), r569

**Item:** A5 of `AUDIT.md` / `AUDIT-r542.md` (`LLAMA_SEQPAR`, sequence-parallel prefill for the qwen4exp
hyper-connections).  The r568 baseline (`A5-CHECKPOINT.md`, `A5-baseline-261219.log`) showed the shipped BF16
gather wire was the only over-limit arm on the r568 exact-default chain (0.012732 / 96.461 % on the 2-device
Flash-Next gate point) while the F32 wire was **-0.000000 / 100.000 %** (bit-identical to `LLAMA_SEQPAR=0`).

**Resolution in the campaign's preferred shape: the exact F32 gather wire ships default ON and keeps the
sequence-parallel speed-up; it is bit-identical to `LLAMA_SEQPAR=0` across the verified matrix.**  The old BF16
wire stays an explicit opt-in lossy A/B arm (`LLAMA_SEQPAR_GATHER_BF16=1`) with its own round-only control
(`LLAMA_SEQPAR_GATHER_BF16=1 GGML_SEQPAR_GATHER_ROUND=1`).  `LLAMA_SEQPAR`'s platform default (ON on
non-Windows, OFF on `_WIN32`) and the floor of 17 are untouched; decode/verify graphs never split (unchanged).

## What changed (blocks `0000`, `0006`, `0012`; no block added or renumbered)

* **Block `0012` (`src/models/qwen4exp.cpp`).** `sp_wire` default flipped to **0** (exact F32 gather wire for the
  per-layer `hc_mixed` gathers); `LLAMA_SEQPAR_GATHER_BF16=1` selects the opt-in lossy bf16 wire.  The
  shared-expert gate (`ffn_gate_inp_shexp`, an F32 weight) marks its MUL_MAT with the full token count
  (`ggml_mul_mat_set_full_tokens`) when seqpar splits (`cur_full != nullptr`).
* **Block `0000` (`ggml/include/ggml.h`, `ggml/src/ggml.c`).** New `ggml_mul_mat_set_full_tokens(t, n)` API:
  stores the full batch token count in `op_params[2]` for a MUL_MAT whose activation is a token-split slice.
  Unmarked nodes (including every `LLAMA_SEQPAR=0` graph) are unchanged.
* **Block `0006` (`ggml/src/ggml-cuda/mmb.cu`).** `ggml_cuda_mmb_supported_mm()` reads that hint for its
  token-count floors (`mmb_min_t` / `bf16_min_t` / the GSU3 admission boundary and the tall-shape test) while
  shape/grid checks keep the actual local token count.

**Why the hint was needed (the Qwen4 divergence found by the matrix).**  On Flash-Next the F32 wire was already
bit-identical at ub512..4096, but the Qwen4-35B-A3B family (UD-Q4_K_XL, UD-IQ4_XS, Q8_0) read 0.020393 / 94.608 %,
0.023367 / 94.902 % and 0.021819 / 93.971 % at ub512 with F32 wire.  Ablation isolated it: the local-token **F32
shared-expert gate** (`ffn_gate_inp_shexp` is F32 in Qwen4 files; BF16 in Flash-Next) takes the MMB tiny-M path at
`T >= mmb_min_t` (512) in the OFF graph, while the seqpar local slice (T/n = 256 on 2 devices, 171 on 3) fell
below the floor to a different kernel.  `GGML_CUDA_MMB_MIN_T=256` (2 devices) / `GGML_CUDA_MMB_FUSED...` no:
`GGML_CUDA_MMB_TINY_M=0` showed the tiny-M vs non-tiny-M paths differ; neutralising the threshold across the
matrix with `GGML_CUDA_MMB_MIN_T=256` restored **0.000000 / 100.000 %**; Q8_0's own exact `q80_i8` path is
bit-identical to stock (`GGML_CUDA_MMB_Q80_I8=0` OFF reads -0.000000), so the only crossing was the F32 gate.
The full-token hint makes the dispatch read the OFF graph's token count for that floor without changing the
local shape/grid; Qwen4 UD-Q4_K_XL, UD-IQ4_XS and Q8_0 all read **0.000000 / 100.000 %** after it.

## Exactness matrix (all against bases recorded from the pre-change r568 `LLAMA_SEQPAR=0` arm; default wire)

Flash-Next GSQ-RCO-IQ3_XXS, 2 x R9700 (gfx1201), ROCm 10.2, `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`,
`-ncmoe 47 -ot per_layer_token_embd.*=CPU` unless noted:

| point | result vs OFF base |
|---|---|
| gate point, 2 dev `-sm tensor`, ub512, ctx512 ch40 | **-0.000000 / 100.000 %** |
| ub1024 / ub2048 / ub4096, ctx512 ch10 | **-0.000000 / 100.000 %** each |
| ub2048, ctx2048 ch10 (A5 checkpoint base, sha256 `826b56e7…`) | **0.000000 / 99.990 %** (base top-tie) |
| 3 devices `-sm tensor`, ub1024 | **-0.000000 / 100.000 %** |
| `LLAMA_SEQPAR_RS=0`, ub1024 | **-0.000000 / 100.000 %** |
| `-sm relaxed-tensor`, ub1024 | **-0.000000 / 100.000 %** |
| `GGML_CUDA_ALLREDUCE=ce`, ub1024 | **-0.000000 / 100.000 %** |
| GSQ-RCO-IQ3_S, IQ4_NL (PROJFIX), STEW675-IQ4_NL, ub1024 | **-0.000000 / 100.000 %**, 100.000 %, 99.961 % (base top-tie) |
| Qwen4-35B-A3B UD-Q4_K_XL ub512 / ub1024 / ub2048 | **-0.000000 / 100.000 %** (all) |
| Qwen4-35B-A3B UD-IQ4_XS ub512, 2 dev | **0.000000 / 100.000 %** |
| Qwen4-35B-A3B Q8_0 ub512, 3 dev `-sm tensor` | **-0.000001 / 100.000 %** |

Greedy text (`-n 64`, prose prompt, `-ub 1024`, seed 42): Flash-Next `LLAMA_SEQPAR=0` = default F32 =
`91ef8940d66e`; opt-in BF16 = `80e0fa129344` (differs, as expected).  Qwen4 UD-Q4_K_XL OFF = default F32 =
`f6dca7b22ebd`.  `LLAMA_SEQPAR=0` remains bit-identical to r568 (gate arm 2 -0.000000 / 100.000 % against the
recorded OFF base).

## Exploration of the "higher precision only where it makes sense" idea (declined, with evidence)

Per-site BF16 wire was tried on the Flash-Next gate point (temporary working-tree knob; removed before the
release): **attention-site gathers only** BF16 = 0.012924 KLD, **FFN-site gathers only** = 0.012326, **both** =
0.012732 (vs OFF; both over the 0.005 / 98.0 % limits).  Neither site is rounding-neutral on these files: every
gathered `hc_mixed` feeds at least one quantized-weight GEMM whose src1 quantization is not bf16-equivalent (the
only BF16 weights are hc/router/shared-gate, and the same gather feeds quantized attention/routed/shared-expert
GEMMs).  A per-site or per-model BF16 wire would only pay on a model whose consumers all convert src1 to bf16;
no shipped qwen4exp quant file is one, so the exact F32 wire stays the only default.  (The other follow-up
items: PEER/direct-copy trade declined because r165 records its decode host-submission cost; structural byte
reduction and compute overlap are documented in the new campaign `archive/work/seqpar-gather-overlap/`; no xGMI/NVLink
transport exists on these consumer cards.)

## Performance (final tree, interleaved rounds, never parallel; `llama-bench -n 0 -b 4096 -ub 4096 -r 2`)

Flash-Next GSQ-IQ3_XXS, pins as above, `ROCBLAS_USE_HIPBLASLT=0`, per arm two rounds:

| arm | p8192 2dev auto | p31500 2dev auto | p31500 2dev ce | p8192 3dev auto | p31500 3dev auto |
|---|---:|---:|---:|---:|---:|
| OFF (`LLAMA_SEQPAR=0`) | 2585.63 / 2592.45 | 2416.09 / 2426.84 | 2431.33 / 2424.47 | 2670.44 / 2643.60 | 2585.60 / 2585.87 |
| **F32 (default)** | **2812.36 / 2822.11** | **2635.32 / 2644.92** | **2634.17 / 2641.12** | **2778.37 / 2762.23** | **2727.73 / 2721.50** |
| BF16 opt-in | 2958.35 / 2961.57 | 2757.49 / 2750.41 | 2758.68 / 2752.79 | 2989.77 / 2989.58 | 2936.91 / 2929.74 |

F32 default is **+8.8-9.0 % over OFF** on 2 devices (auto and ce), **+4.3-5.4 %** on 3 devices, and **4.1-4.8 %**
(2 devices) / **7.1-7.3 %** (3 devices) below the lossy BF16 arm.  `llama-batched-bench` (`-c 8192 -b 2048
-ub 2048 -npp 512 -ntg 64 -npl 1,4,8`, 2 devices): prefill t/s OFF 589.0 / 2439.4 / 2478.4, F32 **621.0 / 2708.9 /
2761.2**, BF16 627.9 / 2835.5 / 2893.0; decode t/s flat across arms (F32 53.85 / 173.64 / 260.62 vs OFF 54.37 /
174.38 / 260.41).  The remaining ~4 % gap is link bytes (96 gathers/ubatch x `[2560,T]` F32; ~2.0 GiB/rank at
ub4096; raw peer copy ~14 GB/s one-way / ~27 GB/s bidirectional on this box) — tracked for a compute-overlap
campaign in `archive/work/seqpar-gather-overlap/`; exactness is not traded back for it.

## Gates on the final tree (tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`, derived tip `617e05cec`)

* `scripts/gate-seqpar.sh` (re-cut): **PASS** — arm 2 OFF identity -0.000000 / 100.000 %; arm 3 default exact
  F32 wire vs OFF base -0.000000 / 100.000 %; arm 3b opt-in BF16 wire 0.012732 / 96.461 % == its round-only
  control 0.012732 / 96.461 %; arm 4 default ON text == OFF `91ef8940d66e` + census non-vacuous; inertness arms
  identical; MIN clamp to 17; `-sm relaxed-tensor` engages with the `-sm tensor` text; GPU faults clean.  Log:
  `A5-final-261219.log`.
* `scripts/gate-prefill-logits.sh` canonical point: **0.000017 / 99.922 % PASS**; A5 matrix points in the table
  above; raw summary `A5-matrix-261219.txt`.
* Whole-set `all` build rc 0; `scripts/validate-set.sh` PASS (21 default blocks, tree
  `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`); `check-rung-file-sets.py --old v20-c4b6890f8-r568` 0 unexplained;
  `check-block-closure.py` 0; `check-block-syntax.py` 66 == ratchet; `check-shlib-symbols.sh` 16/16;
  `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean.
* Comm/meta gather code was not changed (only `ggml_mul_mat_set_full_tokens` + the CUDA MMB floor read), so
  `gate-q8ce-single.sh` / module checks are not owed.

## State / sign-off

Source and records are final locally at release **`v20-c4b6890f8-r569`** (`release.json`: base `c4b6890f8`,
derived tip `617e05cec`, tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`; local working chain tip `08065618b`,
same tree).  **No delivery commit, tag, push, fork refresh, container publish or GitHub issue #558 comment has
been made** — maintainer sign-off is required first (AGENTS.md).  Issue #558 stays open until A5 is released.

Records updated: `benchmarks/2026-12-19-seqpar-f32-exact.md`, `MANIFESTS.md` gate 12, `ENVIRONMENT.md` §21,
`DIAGNOSTIC.md` §21, `GREEDY-PURITY.md` §92/§125, `INVARIANTS.md` r569, `patches/README.md` 261219.008,
`TODO.md` #474, `README.md`, `WORKLOG.md` 261219.008, `wip/CAMPAIGNS.md`, campaign `README.md`/`HANDOVER.md`/
`A5-CHECKPOINT.md`, `patches/` + `release.json` re-cut, `archive/work/seqpar-gather-overlap/README.md` (new campaign).
