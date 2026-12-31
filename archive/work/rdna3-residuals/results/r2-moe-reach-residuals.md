# R2 — MoE reach + co-launch residuals (2026-12-31)

Release tree `1174918da9fd52e1664c9b64548d4e37985e3d44` (`v20-96585a55b-r707`); clean r707 builds on
both boxes (`fingon` gfx1100 build `b13762-41c967993`, `halo` gfx1151 build `b13762-41c967993`).  Pins:
`HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`; census arms also use
`GGML_CUDA_ROUTER_TOPK_LOG=1 GGML_CUDA_GDN_EPI_LOG=1 GGML_CUDA_MMB_LOG=1 LLAMA_NEMOCHONK_STEP6_CENSUS=1
GGML_CUDA_DISABLE_GRAPHS=1` (graph capture would hide per-graph-build counts; every arm runs `-fa on
-ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p "The capital of France is" -n 8 --seed 42 --temp 0 --no-display-prompt
--single-turn -lv 4`).  All delivery code is unchanged; the one candidate is backed up under `patches/`.

## R2a — NemoChonk router + shared-expert-down co-launch graph order — CLOSED (unreachable without a graph reorder)

Clean r707 census on both NemoChonk packs:

* fingon NemoChonk MXFP4 (`-ncmoe 40 --host-experts auto -lm dio`): router topk-moe folds
  (`router_topk_moe census: device 0 n_experts 512 T 1/2/4 f32: folded x ...`, bias path), **no
  `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` event** (not even a decline) — the matcher's `down MUL_MAT` → `router
  MUL_MAT` adjacency requirement is not met.
* halo NemoChonk GSQ-RCO-IQ3_S (GPU-resident): same `router_topk_moe census ... T 1/2/4 f32: folded`, same
  **zero `SHEXP_DOWN` events**; `hc_write_read_norm_q8_1: rows 2 x 3072`, `ggml_cuda_hc_write: device 0:
  82 fused writes, 82 with the read`, `row_concat_cat: rows 3072 9216 4608 into one concat, tokens 1`.

The matcher/arch/bias gates are already admitted for RDNA3/RDNA3.5; the shared down is not adjacent to the
router in NemoChonk's graph (the parent session-2 debug trace confirmed the intervening norm/`latent_up`
chain).  Reaching it needs a graph reorder, not a gate port — closed as unreachable without new design
evidence, no code change.

## R2b — MTP draft Q8_0 shared-expert down at T=1 on gfx1100 (`small_m=1`) — CLOSED, reach candidate valid, no measurable win

Flash-Next GSQ-IQ3_XXS + `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (`blk.48`, F32 router, Q8_0 down
`[640, 2560]`), `--spec-type draft-mtp --spec-draft-n-max 3`, fingon load shape (`-ncmoe 48 -ot
per_layer_token_embd.*=CPU --load-mode dio --lazy-mode on`):

* **Clean r707 baseline** (temporary event-name print, reverted): main model's
  `blk.0..47.ffn_down_shexp` IQ4_NL T=1..4 co-launches (`SHEXP_DOWN: 81 co-launched, 0 declined ...`), while
  the draft's `blk.48.ffn_down_shexp` Q8_0 T=1 declines 4/4 times
  (`SHEXP_DOWN: 81 co-launched, 4 declined ... name=blk.48.ffn_down_shexp.weight type=q8_0 tok=1`) — the
  `!small_m` guard in `mmvq.cu` excludes the gfx1100 Q8_0 small-M row-block policy (`M=2560`, nwarps=1).
* **Candidate** (`patches/2026-12-31-r2b-shexp-q8-small-m-co-launch.diff`, sha256
  `e7176406d0931dfbbd83281e80e5882769e5a70f13b6be69c0041f33e05713e4`): allow `Q8_0` with `small_m` into the
  co-launch branch and pass the existing `small_m` template parameter through to
  `mul_mat_vec_q_ksplit_router_topk` (the template already supports it; the condition was the only blocker).
  Census becomes `blk.48.ffn_down_shexp.weight type=q8_0 tok=1` **0 declined** (6/6 co-launched);
  `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` (with `GGML_CUDA_DISABLE_GRAPHS=1`) reports
  `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK dev 0: 1 calls, mismatched words: down 0, router 0` and no further
  mismatch line (all calls exact); greedy text with the draft model is identical to the disabled arm
  `82 chars sha=7a8734a9f1a6` (`GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0`).
* **Timing** (fingon host-expert shape is load/host-stream dominated; `-n 128` MTP-3, two interleaved
  rounds): candidate `53.8 / 59.9` vs off `59.4 / 59.2` t/s — no measurable win (a single Q8_0 640×2560
  draft down launch per draft step is below the host-stream noise; the exactness check and text identity are
  the real result).

Decision: reach gap is closed by a 2-line admit candidate with exact outputs; **no measured performance win,
so not recommended for a default flip** and not folded (maintainer fold/drop decision; nothing folded).  The
candidate patch is kept under `patches/` with its sha256.

## R2c — gfx1151 Q8_0 down co-launch packing (`nwarps=2`) — CLOSED (still conditional, unreached on gfx1151)

On halo Flash-Next GSQ-IQ3_XXS (plain and `--spec-draft-model` MTP-3, `-ot per_layer_token_embd.*=CPU`,
`GGML_CUDA_DISABLE_GRAPHS=1`, `GGML_CUDA_ROUTER_TOPK_LOG=1`): **zero `SHEXP_DOWN` events** (neither
co-launched nor declined — the co-launch matcher does not arm on this gfx1151 configuration, matching the
parent r696 observation).  The gfx1151 Q8_0 down `nwarps=2` packing question therefore remains conditional
on co-launch arming on a gfx1151 config; no measurable arm exists on the campaign models.  Closed as
unreached/conditional, no code change.

## R2d — row-concat / qkvz / HC reach gaps — CLOSED with census evidence

* **cat2 mixed row concat (`row_concat_cat2`)** — **reached on Flash-Next halo** (plain and MTP-3,
  `GGML_CUDA_GDN_EPI_LOG=1`): `row_concat_cat2: iq4_xs + q6_K tokens 1` (also
  `glu_q8_1_mark: mm iq4_nl tokens 2`).  Not reached on Qwen4 GSQ halo/fingon (`glu_q8_1_mark: mm q8_0
  tokens 2`, `row_concat_verify: q8_0 rows 512 512 tokens 2` only) or NemoChonk GSQ halo
  (`row_concat_cat: rows 3072 9216 4608 into one concat, tokens 1` only); RDNA3_0 is arch-excluded by the
  Q6_K 8-warp vs K-quant 1-warp launch-config constraint.  Parent reach finding reproduced on r707.
* **qkvz Q6_K reorder (`qkvz_reorder`)** — **now reached on Flash-Next fingon** (new vs parent record):
  clean r707 prints `qkvz_reorder: attn_qkv rows 10240 attn_gate rows 6144 tokens 4` with the MTP-3 draft
  model and `tokens 2` on the plain path.  Halo Flash-Next short MTP/plain arms did not print it (keep as
  gfx1100-reached; the parent "unreached on tested packs" note is superseded by this reach evidence).
* **`glu_q8_1_mark: mmid`** — not reached on any tested pack in these short census arms (dense shared /
  routed shared types do not hit the GLU→MUL_MAT_ID mark; same as parent session-2).  Closed as unreached on
  the campaign packs; no new code.
* **HC write / write+read fold** — **F32-mix packs**: halo NemoChonk GSQ fires
  `hc_write_read_norm_q8_1: rows 2 x 3072` and `ggml_cuda_hc_write: device 0: 82 fused writes, 82 with the
  read`; fingon NemoChonk MXFP4 shows only `hc_read_norm_q8_1: rows 2 x 3072` with no `ggml_cuda_hc_write`
  fused line (BF16 `hc_*_mix` is outside tiny-K's F32 contract, parent root cause).  Closed with the pack
  split (fold fires on F32 mix, inert on MXFP4 BF16 mix; extending tiny-K to BF16 is a new arithmetic path,
  not opened without new evidence).

## R2e — MMB MXFP4 tail/compact/up-act — CLOSED (not justified, no new reach)

Already closed in the parent campaign (`archive/work/rdna4-to-rdna3/README.md` §5): the mode bits are dead on
RDNA4 too and the reach is mostly <32-row experts; no new measured reach or arithmetic argument was found.
Recorded, not re-opened; no code.

## Patches / files

* `patches/2026-12-31-r1-kquant-cublas-gfx1151-shape.diff` — R1 candidate (sha256 `01c0e8f2…`, record
  `results/r1-kquant-cublas-gfx1151-shape.md`).
* `patches/2026-12-31-r2b-shexp-q8-small-m-co-launch.diff` — R2b candidate (sha256 `e7176406…`).
* All census text is from clean r707 builds; temporary event-name instrumentation was reverted before the
  candidates were saved and both checkouts were restored clean/rebuilt.
