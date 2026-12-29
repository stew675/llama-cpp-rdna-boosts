# Correctness-divergence audit campaign

**ARCHIVED 2026-12-19 (r569):** all Tier A items A1-A8 are resolved and released (A5 at
`v20-c4b6890f8-r569`, tag `v20-c4b6890f8-r569` on `f7469e21`, derived tip `617e05cec`, tree
`416d7fddd6d26a52b2faab1138f8a5f9c68ac614`); this campaign record moved whole from `wip/` to
`archive/work/`.  Remaining `TODO.md` #474 items are record/policy work (default-on numeric policy, record
contradictions, instrumentation), not Tier A findings.  The follow-up exact-wire overlap campaign is
`archive/work/seqpar-gather-overlap/`.

**Status: OPEN (`TODO` #474) for the remaining policy/record items; A1, A2, A3, A4, A5, A6, A7 and A8 are resolved (A1 at r564; A2 at r567; A3 at r566; A4 exact default-on at r565; A5 at r569 — exact F32 seqpar gather wire default ON, local tree ready for maintainer sign-off; A6 exact + load-time hint at r568; A7 at r558; A8 Option B at r557).**  The campaign records here are `wip/`-only and are
never applied to a checkout; the fixes an item drives ship in `patches/` as ordinary delivery blocks when
they are resolved (A4 exact path at r565 after the r555 opt-in holding action, A8 at r556, A8 Option B exact gfx11 dense at r557, A7 at r558).  `AUDIT.md` and `AUDIT-r542.md` are dated snapshots and are not
rewritten; this `README.md` carries the current item status and the active list.

This campaign holds the correctness-divergence audits of the delivery. The scope is **documented
numeric/correctness divergences** against the delivery's own prefill-logit limits (mean KLD <= 0.005,
same-top-p >= 98.0 %) and the default-on policy.  The audits themselves are documentation-only; the
session that resolves an item applies its fix, gates and release record through the normal flow.

## Resolution approach — high-fidelity replacement, not disable-by-default

**When an item is reopened or triaged, the preferred resolution is a performant, high-fidelity replacement of
the divergent mechanism: implement an exact (bit-identical, or rounding-level exact with a recorded reason)
default-ON path that keeps the mechanism's performance, rather than reverting it to default-off or accepting a
compromise.**  A revert-to-opt-in is a holding action only.  The templates are A1 (r564, exact fused Q6_K hc
mixer default ON), A4 (r565, exact INT8-WMMA k-quant routed-expert path default ON: 0.000000 / 100.000 % vs
the chain, +5.3 % / +4.9 % pp512/pp2048 over the r564 exact chain and within ~3.5 % of the old divergent f16
arm), A7 (r558/r559, exact gfx11 routed MMB default ON) and A8 Option B (r557, exact gfx11 dense paths default
ON).  Reuse the delivery's existing exact arithmetic, quantizers, fragment shims and censuses; keep the old
divergent arm behind its documented opt-in switch when it is still useful for A/B/direction evidence, keep an
exact fallback switch, and report the exactness delta and cost of exactness honestly.  A default over the
0.005 / 98.0 % limits is never acceptable; if an exact replacement is infeasible on the available hardware,
stop and ask the maintainer before choosing a fallback.

## Files

* [`AUDIT.md`](AUDIT.md) -- the original audit, base `4c391996` (`v19-8e821c729-r527`).  It identified
  seven default-on items over the absolute limits (A1-A7), a set of correctly default-off lossy arms, and
  a list of documentation contradictions and policy recommendations.
* [`AUDIT-r542.md`](AUDIT-r542.md) -- the re-audit at `v20-8e821c729-r542` (tree `a345d810…`,
  `r528`-`r542`).  It records the correctness fixes that landed in the period, the unchanged status of
  A1-A7, the new **A8** non-RDNA4 generic BF16 MMB dense divergence (measured FAIL on gfx1100 and
  gfx1151, deferred in `wip/rdna3-mmb-bf16-precision/`), the still-open documentation contradictions, and
  the still-outstanding §6 recommendations.
* [`RESOLUTION-A1.md`](RESOLUTION-A1.md) -- the r564 resolution of A1 (the fused Q6_K hc mixer made bit-identical to the chain and kept default ON; record `benchmarks/2026-12-18-hc-mix-q6k-exact.md`).
* [`RESOLUTION-A3.md`](RESOLUTION-A3.md) -- the r566 resolution of A3 (DSV4_HC_PRE/_POST and the post+rms kernel made bit-identical to the chain; both ops HARD in `gate-hc-fusions.sh`; record `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`).
* [`RESOLUTION-A4.md`](RESOLUTION-A4.md) -- the r555 holding resolution of A4 (`GGML_CUDA_MOE_KQ_F16` reverted to
  opt-in, exact INT8-WMMA IQ path decoupled; record `benchmarks/2026-12-18-moe-kq-f16-default-revert.md`).
* [`RESOLUTION-A4-EXACT.md`](RESOLUTION-A4-EXACT.md) -- the r565 resolution of A4 (exact INT8-WMMA k-quant
  routed-expert path default ON, old divergent f16 arm kept opt-in; record
  `benchmarks/2026-12-18-moe-kq-f16-exact-default.md`).
* [`RESOLUTION-A8.md`](RESOLUTION-A8.md) -- the r556 resolution of A8 (non-RDNA4 generic BF16 MMB dense
  reverted to opt-in `GGML_CUDA_MMB_DENSE=1`; record
  `benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`).
* [`A6-CHECKPOINT.md`](A6-CHECKPOINT.md) -- the r567 baseline, the redirected A6 approach and its final 2026-12-19
  checkpoint: exact-order GSU1 (64x128 8x8 / 64x64 4x4) + GSU3 kernels in block `0006`, measured selection
  boundaries, bit-identical pinned result, performance table and full gate record.
* [`A5-CHECKPOINT.md`](A5-CHECKPOINT.md) -- the r568 `LLAMA_SEQPAR` baseline (2026-12-19): gate PASS, F32 gather wire bit-identical to `LLAMA_SEQPAR=0` on the gate point (`-0.000000 / 100.000 %`), BF16 wire 0.012732 / 96.461 %, throughput table, likely resolution path (F32 default + matrix verification + wire-gap recovery) and raw log `A5-baseline-261219.log`.
* [`RESOLUTION-A5.md`](RESOLUTION-A5.md) -- the r569 resolution of A5 (the exact F32 seqpar gather wire default ON,
  bit-identical to `LLAMA_SEQPAR=0` across the matrix; the Qwen4 shared-expert gate full-batch MMB dispatch hint;
  the per-site BF16 wire exploration declined; performance + new `archive/work/seqpar-gather-overlap/` campaign; gate and
  record list).  Raw gate log [`A5-final-261219.log`](A5-final-261219.log), matrix summary
  [`A5-matrix-261219.txt`](A5-matrix-261219.txt), benchmark
  [`benchmarks/2026-12-19-seqpar-f32-exact.md`](../../../benchmarks/2026-12-19-seqpar-f32-exact.md).
* [`RESOLUTION-A6.md`](RESOLUTION-A6.md) -- the r568 resolution of A6 (exact-order BF16 dense MMB default ON,
  bit-identical to the pinned chain; legacy divergent WMMA/tiny arm kept A/B-only behind
  `GGML_CUDA_MMB_BF16_LEGACY=1`; record `benchmarks/2026-12-19-mmb-bf16-exact-order.md`).
* [`HANDOVER.md`](HANDOVER.md) -- the next-session cold-start prompt and current checkpoint.

## Item status

| ID | Mechanism | Status |
|---|---|---|
| A1 | `LLAMA_HC_MIX_Q6K` | **RESOLVED at r564** -- exact fused Q6_K mixer (bit-identical to the unfused chain) kept default ON; default vs chain and `LLAMA_HC_MIX_Q6K=0` vs chain both 0.000000 / 100.000 % on gfx1201/gfx1100/gfx1151, greedy text identical, width probe maxdiff 0, `gate-hc-fusions.sh` PASS with non-vacuous census, tg128 +44.8/+28.8/+5.8 % vs `=0`; `=0` remains the chain kill-switch (`RESOLUTION-A1.md`) |
| A2 | `LLAMA_FUSED_HC_MIX` | **RESOLVED at r567** -- Q8_0-up fused hc mixer made bit-identical to the chain (exact down/inject ksplit dots, BPR 8/10 up butterfly, lowrank-320 BPR=320 unroll + `y_v` finisher), default ON; Qwen4 UD-Q4_K_XL in-domain ub8 layer/tensor and STEW675 lowrank320 0.000000 / 100.000 %, remote gfx1100/gfx1151 0.000000 / 100.000 %, greedy text identical, width probe maxdiff 0, `gate-hc-fusions.sh` STEW675 both splits PASS with `mix_op` HARD, census `band320-rows-exact`, cost -1.0 % (Qwen4) / +1.2 % (STEW675) / -4.4 % (gfx1151), `LLAMA_FUSED_HC_MIX=0` chain fallback (`RESOLUTION-A2.md`) |
| A3 | `LLAMA_FUSED_DSV4_HC_PRE` / `_POST` | **RESOLVED at r566** -- explicit RN mul/add in the PRE/POST ops and post+rms kernel, non-contracted mixer collapse, retired `ggml_hc_mix_set_dsv4_pre`, post+rms matcher priority fixed; Qwen4 UD-Q4_K_XL/UD-IQ4_XS layer+tensor default/pre/post/rms0 all 0.000000 / 100.000 % PASS, Flash-Next IQ4_NL PROJFIX 10-/40-chunk and BF16-hc GSQ-IQ3_XXS 10-chunk 0.000000 / 100.000 %, `dsv4_pre_op`/`dsv4_post_op` HARD in `gate-hc-fusions.sh` PASS both splits, post+rms census non-vacuous, exactness cost within noise; opt-in HC16 producer arm remains separate (`RESOLUTION-A3.md`) |
| A4 | `GGML_CUDA_MOE_KQ_F16` | **RESOLVED at r565** -- exact INT8-WMMA k-quant routed-expert path default ON (Q4_K / Q5_K / Q6_K), confident-point default vs chain 0.000000 / 100.000 % on Qwen4 and all-Q6_K Qwen3.6; old divergent f16 arm still opt-in (`=1`) and reproduces 0.007674 / 97.434 %; +5.3 % / +4.9 % pp512/pp2048 over r564 exact chain, -3.5 % / -3.8 % vs old f16 opt-in. The r555 holding revert to opt-in is superseded (`RESOLUTION-A4-EXACT.md`, `RESOLUTION-A4.md`) |
| A5 | `LLAMA_SEQPAR` | **RESOLVED at r569 (2026-12-19; local release tree ready for maintainer sign-off)** -- the shipped gather wire is the **exact F32 wire**, bit-identical to `LLAMA_SEQPAR=0` (0.000000 / 99.990-100.000 % across the 2/3-device Flash-Next ub512..4096, RS=0, relaxed-tensor, ce, model matrix and Qwen4-35B-A3B UD-Q4_K_XL/UD-IQ4_XS/Q8_0; greedy text identical), keeping the seqpar speed-up (+8.8-9.0 % over OFF on 2 devices, +4.3-5.4 % on 3); the Qwen4 divergence found in the matrix was the F32 shared-expert gate crossing the MMB `min_t` 512 floor on the token-split slice, fixed by `ggml_mul_mat_set_full_tokens` (blocks 0000/0006/0012); BF16 wire kept as opt-in lossy A/B arm (`LLAMA_SEQPAR_GATHER_BF16=1`, round-only control `GGML_SEQPAR_GATHER_ROUND=1`); per-site BF16 wire explored and declined (attention 0.012924 / FFN 0.012326 / both 0.012732 KLD); `gate-seqpar.sh` re-cut PASS, canonical 0.000017 / 99.922 %, `validate-set.sh` PASS tree `416d7fdd…`, derived tip `617e05cec`, release `v20-c4b6890f8-r569` local (`RESOLUTION-A5.md`, `benchmarks/2026-12-19-seqpar-f32-exact.md`, `INVARIANTS.md` r569); remaining ~4 % link gap opened as `archive/work/seqpar-gather-overlap/` |
| A6 | `GGML_CUDA_MMB_TINY_BF16_XH` / `MMB_BF16_DENSE` | **RESOLVED at r568** -- the RDNA4 pinned-mode BF16 dense MMB path is exact-order FP32-FMA GSU1 (`MT64x32x8_SE_AMAS2`, 64x128 8x8 / 64x64 4x4) + GSU3 (`MT128x32x16_SE_AMAS0` + `PostGSU3`), with measured admission (`M>64`, `M==64&&T<128`, `K<768` -> GSU1; `M<=64&&K>=768` -> GSU3; `T<=64` declined); default ON while `ROCBLAS_USE_HIPBLASLT=0`; pinned default vs pinned stock **0.000000 / 99.992 % PASS** with candidate `.kld` byte-identical to base (stock-vs-stock identical; 99.992 % is the base uint16 top-tie artifact), hipBLASLt-on **0.000000 / 100.000 %**, legacy arm reproduces 0.011824 / 96.638 % behind `GGML_CUDA_MMB_BF16_LEGACY=1`, census 0/160/0, greedy all arms `638 chars sha=9bd5ee1fc23e`, width probe PASS maxdiff 0 with stock hashes, canonical 0.000017 / 99.922 %, remotes A8 -0.000005 / 100.000 % and greedy unchanged, exact prefill 2537.4 t/s vs stock 2145.1 (+18.3 %) / old WMMA 3109.6 (-18.4 %); near-exact WMMA/dot2 fail ~0.013 and were removed; **r568 follow-up** adds a load-time stderr `warn:` hint (block `0000`) announcing the `GGML_CUDA_MMB_BF16_LEGACY=1` trade-off when the pinned exact default is active on RDNA4 with >= 8 MiB eligible BF16 dense weights (silent on every negative arm and gfx11; no arithmetic change); final tree `22c63e23...` / tip `2601c33a0` / `release.json` `v20-c4b6890f8-r568` (`RESOLUTION-A6.md`) |
| A7 | `GGML_CUDA_MMB_ROUTED` | **RESOLVED at r558/r559** -- exact gfx11 routed MMB for IQ4_NL/IQ4_XS, other routed types stand down to stock MMQ; default on gfx1100/gfx1151, PASS -0.000004 / 100.000 % vs `MMB_ROUTED=0`, `MUL_MAT_ID` 1617/1617, +12.7/+12.9/+13.1 % vs fallback on gfx1151 and +7.2/+7.5 % vs stock on gfx1100 (r558/r559 record: `archive/work/rdna3-mmb-exact-routed/`, `RESOLUTION-A7.md`, `INVARIANTS.md` r558/r559) |
| A8 | non-RDNA4 generic BF16 MMB dense | **RESOLVED at r556** -- reverted to opt-in (`GGML_CUDA_MMB_DENSE=1`); **Option B at r557** makes the exact per-32 Q8_1 x INT8-WMMA dense paths default ON on gfx11 (`Q5_0`/`Q8_0`/`IQ4_NL`/`IQ3_S`), -0.000005 / 100.000 % vs `MMB=0` on both gfx1100/gfx1151, faster than both r556 default and the old BF16 opt-in; `MMB_DENSE=1` still restores the 0.015982 / 96.848 % trade (r557 record: `archive/work/rdna3-mmb-exact-dense/`, `benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`, `INVARIANTS.md` r557) |

## What remains (active)

Tracked as `TODO` **#474**:

1. **A5 resolved at r569 (2026-12-19; local release tree ready for maintainer sign-off)** — exact F32 seqpar
   gather wire default ON, bit-identical to `LLAMA_SEQPAR=0` across the matrix (Flash-Next and Qwen4, 2/3 devices,
   ub512..4096, RS=0, relaxed-tensor, ce; greedy text identical), BF16 wire opt-in only, Qwen4 shared-expert MMB
   floor fixed with `ggml_mul_mat_set_full_tokens`, gate re-cut PASS, canonical 0.000017 / 99.922 %, validate-set
   PASS (`RESOLUTION-A5.md`, `benchmarks/2026-12-19-seqpar-f32-exact.md`, `A5-final-261219.log`).  The ~4 % exact
   link-cost gap is a new campaign `archive/work/seqpar-gather-overlap/`; maintainer sign-off is the next gate before
   delivery commit/tag/push, fork refresh, container verification and the issue #558 comment.
2. Write the default-on numeric policy and resolve the `BF16 never default-on` arch scoping from r536.
3. Reconcile the remaining record contradictions (the DSV4 pre/post table is reconciled by r566 in
   `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md` §2; the Q8_0/BF16-hc mixer row is reconciled by r567 in
   `benchmarks/2026-12-19-hc-mix-q8-exact.md` §1; `q8ce` floor wording,
   `MMB_TINY_BF16_XH` vs `MMB_HC16`, `MOE_KQ_F16` reach; the `MOE_KQ_F16` purity-vs-flip contradiction is
   resolved by r555).
4. Add the gate/evidence instrumentation check (recommendation 4).
5. Decide the documented issue-#538 `--kv-unified` prefix residual and close the r541/r542 cross-arch
   validation gaps.
6. **Follow-up cleanup requested 2026-12-18 (after A7):** the old divergent BF16 routed MMB path
   (`mmb_routed_kernel` / `mmb_routed_glu_kernel` and their dispatchers) is now superseded on gfx11 by the
   exact routed path (and was already default off/lossy on RDNA3_0/RDNA4).  Drop the dead code in a later
   block `0006` amendment without tombstones once the r558 release is cut.

**A6 resolution 2026-12-19 (final r568 tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip
`2601c33a0`):** exact-order GSU1 FP32-FMA (`mmb_bf16_exact_kernel`,
64x128 8x8 128-thread tile with 203 VGPR/no spills for large grids, 64x64 4x4 256-thread below `3*nsm`) and
reverse-engineered exact GSU3 small-M (`mmb_bf16_exact_gsu3_kernel`) kernels in block `0006`; selection boundaries
measured (`M>64`/`M==64&&T<128`/`K<768` -> GSU1, `M<=64&&K>=768` -> GSU3, `T<=64` declined).  Pinned default vs
pinned stock **0.000000 / 99.992 % PASS** with candidate `.kld` byte-identical to base (`sha256 9c06af09...`;
stock-vs-stock identical; 99.992 % is the base uint16 top-tie artifact), hipBLASLt-on **0.000000 / 100.000 %**,
legacy arm reproduces 0.011824 / 96.638 % behind `BF16_LEGACY=1`, census 0/160/0, greedy all arms `638 chars
sha=9bd5ee1fc23e`, width probe PASS maxdiff 0 with stock hashes, `MUL_MAT` 3070/3071, canonical 0.000017 /
99.922 %, remotes gfx1100/gfx1151 A8 -0.000005 / 100.000 % and greedy unchanged; whole-set build/validate-set/
rung/closure/syntax/shlib/gen-docs all PASS.  Near-exact WMMA (0.013540) and dot2 (0.012987) fail KLD and were
removed; the old WMMA arm is only 1.23x faster end-to-end than exact (3109.6 vs 2537.4 t/s), so a 16x-waste exact
WMMA emulation is ~13x slower than scalar FMA.  Exact prefill 2537.4 t/s vs stock 2145.1 (+18.3 %; +2.8 % over
the checkpoint exact 2467.1) / legacy 3109.6 (-18.4 %).  Final r568 tree `22c63e23...` (the block-`0000` load-time stderr hint of
261219.005 was added on the same release; exact-order arithmetic unchanged, pinned/canonical KLD re-verified,
all hint positive/negative arms and both gfx11 remotes tested; `release.json` `v20-c4b6890f8-r568`).  The r567 container verify at 03:52 was MISSING 3/6; **A5 was resolved at
r569 (2026-12-19, local tree ready for maintainer sign-off)** — see `RESOLUTION-A5.md` and
`benchmarks/2026-12-19-seqpar-f32-exact.md`.  See `RESOLUTION-A6.md`,
`benchmarks/2026-12-19-mmb-bf16-exact-order.md`, `A6-CHECKPOINT.md`.

Record: `TODO.md` #474; `wip/CAMPAIGNS.md`; releases `v20-c4b6890f8-r555` (A4 opt-in holding action), `v20-c4b6890f8-r556` (A8), `v20-c4b6890f8-r557` (A8 Option B), `v20-c4b6890f8-r558` (A7), `v20-c4b6890f8-r564` (A1), `v20-c4b6890f8-r565` (A4 exact default), `v20-c4b6890f8-r566` (A3 exact DSV4 pre/post), `v20-c4b6890f8-r567` (A2 exact Q8_0-up mixer; tag published, fork refreshed to tip `a4a57ac91`, issue #558 comment posted; r567 container verify at 03:52 still MISSING the r567 tags, worker inspection/retry needed).; **r569 local tree ready for maintainer sign-off** (A5 exact F32 seqpar default, Qwen4 full-token MMB dispatch hint, tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`, derived tip `617e05cec`; no commit/tag/push/fork/container/#558 yet)
