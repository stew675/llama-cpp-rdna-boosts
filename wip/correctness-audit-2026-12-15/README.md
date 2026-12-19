# Correctness-divergence audit campaign

**Status: OPEN (`TODO` #474), A1, A2, A3, A4, A7 and A8 resolved (A1 at r564; A2 at r567; A3 at r566; A4 exact default-on at r565; A7 at r558; A8 Option B at r557).**  The campaign records here are `wip/`-only and are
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
* [`A6-CHECKPOINT.md`](A6-CHECKPOINT.md) -- the r567 baseline and the **redirected A6 approach**: fix the BF16 dense
  MMB path to reproduce the pinned chain's measured summation order (Exact-order FP32-FMA kernel for the
  `MT64x32x8_SE_AMAS2_GSU1` StaggerU shapes; small-M GSU3 shapes declined to stock rocBLAS first), rather than
  reverting it to default-off.
* [`HANDOVER.md`](HANDOVER.md) -- the next-session cold-start prompt and current checkpoint.

## Item status

| ID | Mechanism | Status |
|---|---|---|
| A1 | `LLAMA_HC_MIX_Q6K` | **RESOLVED at r564** -- exact fused Q6_K mixer (bit-identical to the unfused chain) kept default ON; default vs chain and `LLAMA_HC_MIX_Q6K=0` vs chain both 0.000000 / 100.000 % on gfx1201/gfx1100/gfx1151, greedy text identical, width probe maxdiff 0, `gate-hc-fusions.sh` PASS with non-vacuous census, tg128 +44.8/+28.8/+5.8 % vs `=0`; `=0` remains the chain kill-switch (`RESOLUTION-A1.md`) |
| A2 | `LLAMA_FUSED_HC_MIX` | **RESOLVED at r567** -- Q8_0-up fused hc mixer made bit-identical to the chain (exact down/inject ksplit dots, BPR 8/10 up butterfly, lowrank-320 BPR=320 unroll + `y_v` finisher), default ON; Qwen4 UD-Q4_K_XL in-domain ub8 layer/tensor and STEW675 lowrank320 0.000000 / 100.000 %, remote gfx1100/gfx1151 0.000000 / 100.000 %, greedy text identical, width probe maxdiff 0, `gate-hc-fusions.sh` STEW675 both splits PASS with `mix_op` HARD, census `band320-rows-exact`, cost -1.0 % (Qwen4) / +1.2 % (STEW675) / -4.4 % (gfx1151), `LLAMA_FUSED_HC_MIX=0` chain fallback (`RESOLUTION-A2.md`) |
| A3 | `LLAMA_FUSED_DSV4_HC_PRE` / `_POST` | **RESOLVED at r566** -- explicit RN mul/add in the PRE/POST ops and post+rms kernel, non-contracted mixer collapse, retired `ggml_hc_mix_set_dsv4_pre`, post+rms matcher priority fixed; Qwen4 UD-Q4_K_XL/UD-IQ4_XS layer+tensor default/pre/post/rms0 all 0.000000 / 100.000 % PASS, Flash-Next IQ4_NL PROJFIX 10-/40-chunk and BF16-hc GSQ-IQ3_XXS 10-chunk 0.000000 / 100.000 %, `dsv4_pre_op`/`dsv4_post_op` HARD in `gate-hc-fusions.sh` PASS both splits, post+rms census non-vacuous, exactness cost within noise; opt-in HC16 producer arm remains separate (`RESOLUTION-A3.md`) |
| A4 | `GGML_CUDA_MOE_KQ_F16` | **RESOLVED at r565** -- exact INT8-WMMA k-quant routed-expert path default ON (Q4_K / Q5_K / Q6_K), confident-point default vs chain 0.000000 / 100.000 % on Qwen4 and all-Q6_K Qwen3.6; old divergent f16 arm still opt-in (`=1`) and reproduces 0.007674 / 97.434 %; +5.3 % / +4.9 % pp512/pp2048 over r564 exact chain, -3.5 % / -3.8 % vs old f16 opt-in. The r555 holding revert to opt-in is superseded (`RESOLUTION-A4-EXACT.md`, `RESOLUTION-A4.md`) |
| A5 | `LLAMA_SEQPAR` | **OPEN** |
| A6 | `GGML_CUDA_MMB_TINY_BF16_XH` / `MMB_BF16_DENSE` | **OPEN — REDIRECTED at r567+** -- fix the RDNA4 pinned-mode BF16 dense MMB path, not a fallback: replace the WMMA/tiny BF16 dense arithmetic with an exact-order FP32-FMA kernel reproducing the pinned chain's measured `MT64x32x8_SE_AMAS2_GSU1` order (cyclic DepthU=8 blocks with StaggerU offset `(tile & (P/16-1))*16`, sequential FMA within each block; widen BF16 operands; F32 accumulation) for the large-M shapes, declining small-M GSU3 shapes to stock rocBLAS first (or emulating GSU3 later). Dual goal: bit-identical/rounding-level exact and sustain as much of the r336 pinned prefill gain as possible. Baseline at r567: default vs pinned stock 0.011824 / 96.638 %; census 0/80/0; greedy text identical; see `A6-CHECKPOINT.md` |
| A7 | `GGML_CUDA_MMB_ROUTED` | **RESOLVED at r558/r559** -- exact gfx11 routed MMB for IQ4_NL/IQ4_XS, other routed types stand down to stock MMQ; default on gfx1100/gfx1151, PASS -0.000004 / 100.000 % vs `MMB_ROUTED=0`, `MUL_MAT_ID` 1617/1617, +12.7/+12.9/+13.1 % vs fallback on gfx1151 and +7.2/+7.5 % vs stock on gfx1100 (r558/r559 record: `archive/work/rdna3-mmb-exact-routed/`, `RESOLUTION-A7.md`, `INVARIANTS.md` r558/r559) |
| A8 | non-RDNA4 generic BF16 MMB dense | **RESOLVED at r556** -- reverted to opt-in (`GGML_CUDA_MMB_DENSE=1`); **Option B at r557** makes the exact per-32 Q8_1 x INT8-WMMA dense paths default ON on gfx11 (`Q5_0`/`Q8_0`/`IQ4_NL`/`IQ3_S`), -0.000005 / 100.000 % vs `MMB=0` on both gfx1100/gfx1151, faster than both r556 default and the old BF16 opt-in; `MMB_DENSE=1` still restores the 0.015982 / 96.848 % trade (r557 record: `archive/work/rdna3-mmb-exact-dense/`, `benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`, `INVARIANTS.md` r557) |

## What remains (active)

Tracked as `TODO` **#474**:

1. Resolve A5 (default-off opt-in or a recorded exception with a confident-point KLD/PPL table and a visible
   switch) and **A6 (redirected: exact-order BF16 dense MMB fix, not a fallback)**.  A6 has a reproduced baseline
   and a concrete fixed-order design in `A6-CHECKPOINT.md`; implement it in block 0006 (amend block 0003 only for
   dispatch if needed), gate it, and record the exactness/performance table.  (A1 resolved at r564 -- exact fused
   Q6_K mixer default ON, `RESOLUTION-A1.md`; A2 resolved at r567 -- exact Q8_0-up mixer default ON,
   `RESOLUTION-A2.md`; A3 resolved at r566 -- DSV4 pre/post exact, `RESOLUTION-A3.md`; A4 resolved at r565 --
   `RESOLUTION-A4-EXACT.md`; A8 resolved at r556 and its Option B exact gfx11 dense path landed at r557 -- see
   the item status table, `RESOLUTION-A1.md`, `RESOLUTION-A3.md`, `RESOLUTION-A4-EXACT.md`, `RESOLUTION-A8.md`,
   and `archive/work/rdna3-mmb-exact-dense/`.)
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

**A6 progress checkpoint 2026-12-19 (still OPEN, handoff at 60% context):** exact-order GSU1 FP32-FMA +
reverse-engineered exact GSU3 small-M kernels are implemented in the `~/llama.cpp` working tree
(`A6-exact-opt-wip.patch`), pinned KLD 0.000000 / 99.992 % PASS (99.992 % base-quantization artifact,
stock-vs-stock same), prefill 2467 t/s vs stock 2139 (+15.3 %) / old WMMA 3109 (-20.7 %); near-exact
rotated-WMMA (0.013540 / 96.565 %) and `v_dot2_f32_bf16` pair-dot (0.012987 / 96.597 %) arms both FAIL
KLD, so exact is required.  See `A6-CHECKPOINT.md` -> Progress checkpoint for measurements, gates already
run and next actions.  Delivery `patches/` and `release.json` remain at r567 (no delivery commit yet).

Record: `TODO.md` #474; `wip/CAMPAIGNS.md`; releases `v20-c4b6890f8-r555` (A4 opt-in holding action), `v20-c4b6890f8-r556` (A8), `v20-c4b6890f8-r557` (A8 Option B), `v20-c4b6890f8-r558` (A7), `v20-c4b6890f8-r564` (A1), `v20-c4b6890f8-r565` (A4 exact default), `v20-c4b6890f8-r566` (A3 exact DSV4 pre/post), `v20-c4b6890f8-r567` (A2 exact Q8_0-up mixer; tag published, fork refreshed to tip `a4a57ac91`, issue #558 comment posted; r567 container verify at 03:52 still MISSING the r567 tags, worker inspection/retry needed).
