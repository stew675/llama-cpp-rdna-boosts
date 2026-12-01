# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.

## 261130.040 (no release) — `A240`/`A241` carried clean, `A242` (D107) carried as a NON-promoted reduction arm, and the ladder stopped short of `D109`

Session 11 of the `wip/upstream-rebase-261130` climb.  Three hops, no release artifact touched: `patches/` and
`release.json` are still `v18-d35dc4d9e-r385` (they move only at the next `B`, D110).

**`A240` = `3cadf644b` and `A241` = `16f090f92`: both CLEAN**, as `CONFLICT-MAP.tsv` predicted (neither has an overlap
file).  `A240` is upstream's own `AGENTS.md`/`CONTRIBUTING.md`/`SKILL.md` rework — a different repo's policy file, not
this one — and `A241` is Python test fixtures (`tools/server/tests/unit/*.py`).  One ledger block, `preserve.py` PASS on
each hop, whole-set build green (`build 13010`), both H0 arms byte-identical, `check-shlib-symbols.sh` 29/29.

**`A242` = `ec3dac264` (`#32215`) is CARRIED as `2fc11715e`, tree `cc967b1b2` — a PORT, and the promotion criterion came
back empty.**  `D107` had already corrected its own premise: the commit is the **warp-level** sum reduction
(`warp_reduce_sum`, DPP + `ds_swizzle`) in `common.cuh` plus twelve call sites, **not** the inter-GPU collective of block
`0002`.  The delivery already owned that function as an HIP DPP butterfly, so the hop is the T-1 archetype and the ruling
maps onto it unchanged: one templated body (`warp_reduce_sum_impl<T, width, only_lane0_is_used>`) with exactly one
implementation compiled per build — the delivery's butterfly the default, upstream's ddp/`ds_swizzle` arm behind
`-DGGML_HIP_WARP_REDUCE_UPSTREAM`, and `__shfl_xor` still reachable and still winning over the arm via
`-DGGML_HIP_NO_DPP_XOR` — so no kernel can mix two reduction orders.  Upstream's *capabilities* are added to all three
(the lane-0 parameter, width 64, the `float2` form, the twelve lane-0 call sites, `vendors/hip.h`'s primitives).
Three conflicts: `common.cuh`, `mmvf.cu` (the delivery's batched cross-warp exchange keeps upstream's lane-0 flag and
one-write-per-warp guard), and `mmvq.cu`, where `git` misaligned the delivery's `lf` helpers against upstream's
`mul_mat_vec_q_moe` body because the delivery had **moved** that kernel to `mmvq-moe.cu` — both hunks were applied where
the split put the code.  Two deviations from upstream's literal hunks, both recorded in the ledger: upstream's own
one-write-per-warp rule is applied at the two `mmvq` sites it left unguarded (on a wave64 device a lane-0-only reduction
makes those writes a data race — `TRAPS.md` T-49), and upstream's extra reduce inside `mul_mat_vec_q` is **not taken**
because the delivery butterflies each warp before the cross-warp combine, so it would reduce an already-reduced value.

**The measurement is the decision, and it said no.**  `D107` promotes only on a measured win, measured per device count.
Op level (`test-backend-ops perf`, post/pre median): the seven reduction-heavy ops 0.9985-1.0021 at 2 and 3 GPUs,
`MUL_MAT` q4_K 0.9982, `MUL_MAT_ID` q4_K 0.9881, the FA vec path 1.0001 — everything inside ±2 %, i.e. noise.  End to end
(27B UD-Q4_K_XL, `-sm tensor`, `ROCBLAS_USE_HIPBLASLT=0` both arms, `-t 8`, `r 3`): pp512 1892.48 → 1891.92 (2 GPUs) and
2085.45 → 2090.46 (3 GPUs); **`tg128` 48.67 → 48.25 t/s at 2 GPUs (−0.86 %)** and 59.56 → 59.61 at 3.  So upstream's arm
is neutral at best and slightly worse at two devices: **the delivery's order stays the default and nothing was traded
away.**  The arm is kept reachable and off, which is what `D107` asked for.

**The instrument finding is the reusable part** (`INVARIANTS.md` `r387-wip`): the arm reproduced `1c5d32ac537d`,
`627b2ebd7792` and `9d322259ff60` **byte-identically** at 1, 2 and 3 devices while its prefill KLD read **0.000643 /
98.980 %** against a base taken on the delivery's order.  A reduction-order change is *text-blind*, so the KLD point is
both the oracle and the cheap proof that a device-side macro arm is really compiled in.  The arm's own selector was a
temporary 1-bit source edit (the `A239` instrument), reverted; the reverted build was re-gated to `-0.000000` /
100.000 % / `1c5d32ac537d` so the CLI on the box is the delivery default.

**Gate ladder for the hop** (on the default arm): whole-set build green (`build 13012`), `MUL_MAT` 2876/2876,
`MUL_MAT_ID` 1097/1097, `FLASH_ATTN_EXT` 7681/7681, the seven touched ops OK on 4 backends, `gate-prefill-logits.sh`
−0.000000 / 100.000 %, H0 both arms plus the 3-GPU `-sm tensor` arms and 27B UD-Q4_K_XL `9d322259ff60`, `preserve.py`
PASS (one `#define` added), `check-shlib-symbols.sh` 29/29, `check-gpu-faults.sh` clean.

**Where the ladder stopped.** The next stop is `D109` = `bb5aacd61` (ord 255, GCN sparse FA on the delivery's dispatch),
which is **OPEN**, so the climb stops and asks rather than deciding a structural port at the end of a session.  After it
the queue is `115deee8e`, `cbb7652cd`, `a43d06ef9`, `918fe468d`, `db1165480`, … and the last hop owes `D108`'s refresh of
`0300` (it stays TEMPORARY; upstream's placement refusals take `llm_split_mode_is_tensor_like()`, per `A182`).

**Docs:** `ENVIRONMENT.md` §14 gains the `-DGGML_HIP_WARP_REDUCE_UPSTREAM` row (a build-time gate, deliberately — a
device-side runtime gate for these reductions wedged the FA prefill once) and `DIAGNOSTIC.md` §14 the pointer to both
reduction arms, since a reduction arm is judged by KLD and op-level perf, never by a text hash.

---

## 261130.039 (no release) — `D107` DECIDED (upstream's ddp sum becomes a selectable all-reduce algorithm), and the `A239` arm survives the band check

Two things closed at the end of session 10 of the re-base campaign.

**`D107` (ord 242) is DECIDED** (the maintainer's ruling, recorded in substance in `DECISIONS.md`): upstream's HIP ddp
sum-reduction path lands as **one more selectable all-reduce algorithm** beside the delivery's arms — not a
replacement, and not a second reduction layer racing the first for the same graph — and **the delivery's current
all-reduce default stays the default**.  Promotion is conditional on a **measured** win, and the measurement is owed
**per device count**, because 2 GPUs and 3 GPUs can differ (`HIP_VISIBLE_DEVICES=0,1` and `0,1,2`, `-sm tensor`;
a single device has no comm layer and proves nothing).  The hop's checklist — the union, the 2- and 3-device text, the
prefill-logit gate, `check-shlib-symbols.sh`, and a decode **and** prefill rate A/B per device count — is in the entry.

**The `A239` arm survived its purity check, and the check itself was the surprise.**  `DIAGNOSTIC.md` §34 has carried
upstream's few-row MMQ WMMA arm as "off inside the decode/verify band" since the abandoned campaign (it splits the
band: W=1-2 keep MMVQ, W>=3 take the WMMA kernel, which `GREEDY-PURITY.md` invariant 1 forbids).  The re-base landed
the arm for RDNA3_5 only (`D112`), so that question had to be re-asked on the arch that now ships it:
`test-logits-width-probe` on gfx1151 (27B Q6_K, `P=4096`, `ubatch=512`, `GGML_CUDA_MMB=0`) reads **FAIL with the arm
on (0.190838) and FAIL with it off (0.206625)**.  So the arm is neither the cause nor a worsening of the band
impurity — that is the **pre-existing, unattributed** item §34 already records for the re-based tree, and it is the
owed half of `TODO` #398.  Recorded in `DIAGNOSTIC.md` §34.1, and the catalogue was reconciled in the same change:
`GGML_CUDA_MMQ_FEW_WMMA` had two policy sections (the r383 §34 and a new §37 I had added) with contradictory defaults,
so there is now **one policy section per variable** and §37 is a pointer in both catalogues.

## 261130.038 (no release) — `A239` landed as a PORT on D112 option 1: the few-row WMMA arm is RDNA3_5 only, and the same hop hid a dropped definition that broke 18 of 29 shared libraries

The maintainer took the safest option on `D112` (recorded there in substance): keep upstream's WMMA few-row MMQ
kernel for the architecture it was tuned and validated on (RDNA3_5), leave RDNA3_0 and RDNA4 on the pre-hop selection,
and follow the RDNA4 layout up as `TODO` #406.

**What landed.**  `carry` = **`b64d45120`** = the `A239` merge (`c8d13d576`) + two fixups.

* `1910c84b8` — `mmq_few_use_wmma()` is **RDNA3_5 only**.  With it false, `ggml_cuda_mmq_few_min_ncols()` falls
  through to its NVIDIA-only branch and returns 0, so RDNA3_0/RDNA4 get exactly what they had before the hop; the
  diagnostic `GGML_CUDA_MMQ_FEW_WMMA` overrides the policy in both directions for the #406 work (`DIAGNOSTIC.md` §37,
  `ENVIRONMENT.md` §37 pointer).  On gfx1201 the 27B UD-Q4_K_XL short prompt is **`9d322259ff60`** (the `A135`
  reference) and the long prompt **`7868344f4cec`** — the pre-hop build was rebuilt and measured in the same session
  and is *identical* on both, so RDNA4 is restored, not merely made coherent.  On gfx1151 the kernel still fires and
  keeps its win (n=4..8 at k=14336: 103.5-106.7 µs, the same as the unrestricted build, against the pre-hop
  130-234 µs); text `aa6691ba9089` unchanged.
* `b64d45120` — **a second, independent defect in that merge, and it was invisible to everything except
  `scripts/check-shlib-symbols.sh`**: git kept upstream's `static quantize_mmq_few_id_q8_1_cuda<src_t>` and dropped the
  public wrapper that selects `src_t`, so `mmq-few.cu`'s call had no definition and `libggml-hip.so.1.1.1` carried an
  undefined symbol — **18 of 29 libraries failed**, with a green build, green H0 arms, a green `MUL_MAT` (2876/2876)
  and a green `MUL_MAT_ID` (1097/1097).  lld permits an undefined symbol in a `.so`; only a consumer's `ld.bfd` link
  would have broken (issue #353's class, `TRAPS.md` T-2 and T-47's postscript).  Wrapper restored; **29/29** here and
  **16/16** on `halo`'s own tree.  A T-2 sweep of `quantize.cu` (every upstream function name present in the merged
  file) found nothing else missing.

**Final gate on the landed tree** (`build 13006`, gfx1201): H0 **`1c5d32ac537d`** / **`627b2ebd7792`**, 27B
UD-Q4_K_XL `9d322259ff60`, `MUL_MAT` 2876/2876, `MUL_MAT_ID` 1097/1097, `check-shlib-symbols.sh` 29/29, GPU faults
clean.  gfx1151: the kernel fires (a launch census proved it earlier), text unchanged, 16/16 libraries resolve.

**The two lessons, both recorded where they belong.**  `INVARIANTS.md` `r386-wip`: a 2876-case op matrix does not cover
the shapes a real model builds, so for a newly-reachable kernel the greedy text arm on a K-quant model, on the box
that ships, is the oracle.  And `TRAPS.md` T-47's postscript earns its place a second time: a green build is not a
green link — run `check-shlib-symbols.sh` on every hop, not when a signature changes.

## 261130.037 (no release) — `A223`-`A238` carried (7 clean + the `A230` and `A238` ports), and `A239` STOPS: upstream's WMMA few-row MMQ is a 2.4x win on RDNA3_5 and wrong on RDNA4, with `MUL_MAT` reading 2876/2876 green

Session 10 of the re-base campaign (`wip/upstream-rebase-261130/`).  `carry` moved from `2070f5b84` (`A222`) to
**`d1d25ba48`** (`A238`), rebuilt green, both H0 arms reproducing (`1c5d32ac537d` / `627b2ebd7792`) and the 3-GPU
`-sm tensor` arms of a 4B and a 35B-A3B at the same hashes.

**The hops.**  `A223`-`A229` merged clean (ggml-zdnn accounting, two Vulkan commits, the CUDA `ADD_ID` launch fix,
an Inkling-2 converter, two UI commits) -- `preserve.py` PASS on each, whole-set build + both H0 arms green at the
batch tip.  `A230` = `786da8594` (mma FA `ncols2` consistency) is a **DISPATCH PORT**, not a merge: the delivery owns
the dispatch, the band arms and the split-aware RDNA rule, so upstream's extraction is re-expressed on the delivery's
chain (`ggml_cuda_flash_attn_ext_mma_f16_get_ncols2`) with the split-aware rule as a branch inside it, and upstream's
second half -- substituting that value for `gqa_ratio_eff` in the four mma-vs-tile thresholds -- is **not taken**
(T-31: measured neutral; the deviation is now commented at the variable).  It came out behaviour-neutral: prefill
KLD **-0.000000 / 100.000 %** against a base recorded at the pre-port build, and the delivery's own divide branch is
non-vacuous (`GGML_CUDA_FA_RDNA4_GQA_STOCK=0` reads 0.000529 / 98.922 % against a same-kernel `-ub 256` control at
0.000580 / 98.863 %).  `A231`-`A237` clean (a tolerance row, s390x, the CONCAT backward, webgpu, a CUDA-13 log
hint).  `A238` = `dc8e7ebf5` (TP: assign data to single device) is the interesting port: upstream makes
`SPLIT_AXIS_NONE` a real *placement*, while this tree has always used a `NONE` with no device named as its "not split"
sentinel for a non-meta source (the issue-#170 CPU-offloaded layer).  Six regions were resolved by hand in
`ggml-backend-meta.cpp` -- the sentinel is filtered out of the new inference, the plan walker learns the `NONE` window
as one tight piece (so `set_tensor` keeps its single walker), the split-state cache keeps its machinery and loses only
the `!= NONE` assertion.  Measured: 4B 1 GPU **and** 3-GPU `-sm tensor` `1c5d32ac537d`, the 35B-A3B pair
`627b2ebd7792`, KLD **-0.000000 / 100.000 %**, `check-shlib-symbols.sh` 29/29, `preserve.py` PASS.

**`A239` is the stop, and it is why the cross-arch check was worth doing.**  The commit looked like a K-quant addition
but it *moves a guard*: the few-row MMQ path was compiled out on HIP, and A239 narrows that to MUSA, so on RDNA the
path becomes live through a new 16x16x16 int8 WMMA kernel.  On the arch it was tuned for -- the RDNA3_5 worker
(`ssh halo`, Ryzen AI MAX+ 395, gfx1151, ROCm 10.2.0) -- it is **correct and up to 2.4x faster**: `MUL_MAT` 2876/2876,
a temporary launch probe proving it really runs for Q4_K/Q5_K/Q6_K/IQ4_NL (24/12/10/11 launches at `ne11` 3..16, then
removed), `test-backend-ops perf` post/pre 0.42-0.83 at n=4..8, neutral outside, greedy text identical.  On the
delivery's **primary** arch (gfx1201) it turns the 27B UD-Q4_K_XL greedy text from `9d322259ff60` (the `A135`
reference) into **degenerate** output -- and `MUL_MAT` reads **2876/2876, 0 FAIL** on that box, the 144 q4_K cases
included.  A one-line isolation arm (`mmq_few_use_wmma` forced `false`) restores the reference exactly.  So the hop is
**un-carried**: `carry` is back at `d1d25ba48`, the attempt is preserved on `rebase-261130/a239-try` = `c8d13d576`, and
`DECISIONS.md` **D112** is OPEN with the three options (restrict the WMMA arm to RDNA3_5 / drop the hop / fix
upstream's RDNA4 layout).  The gate finding outlives the choice: **the op matrix cannot see this class** -- a
same-seed greedy text arm on a K-quant model, on the box that ships, is the oracle (recorded as `INVARIANTS.md`
`r386-wip`).

**Also settled this session:** `D108` is **DECIDED** -- `0300` (`-sm relaxed-tensor`) is **not retired**; it stays the
temporary block, refreshed as upstream's split rules move (option 1).  `A238`'s upstream `NONE` placement is a
different state from `0300`'s `PER_DEVICE` replicated scalar, and `flint` was measured byte-identical to `-sm layer`
on 2 devices, so nothing upstream subsumes the relaxation.  `patches/` and `release.json` are untouched (the next
re-cut is the next `B`, D110).

## 261130.036 (no release) — `A222` carried (the cached device type follows the delivery's forced-integrated rule)

`rebase-261130/carry` = **`2070f5b84`**, tree `62af27888`, whole-set build green (`build 12970`): the `A222` merge
(`002019745`, *CUDA: cache the device type at init* #33142) resolved in one place — upstream caches
`devices[id].type` at init and reads it from `ggml_backend_cuda_device_get_type()`, the delivery ends its
`#if defined(GGML_USE_HIP)/#else` block there and forces `integrated = false` off-HIP, so the cached type is derived
from the delivery's own forced value (a `GGML_FORCE_NO_INTEGRATED` run must not still report an IGPU).  Behaviour
neutral on this box.  H0 arms reproduce (`627b2ebd7792` / `1c5d32ac537d`), `MUL_MAT_FUSION` 1614/1614,
`check-shlib-symbols.sh` 29/29, `preserve.py` PASS, no GPU fault.  Ledger row `PORT`.

**Next: `A223`..`A229` (small), then `A230` = `786da8594` (*CUDA: consistent ncols2 selection for mma FA* #32626) —
a dispatch PORT on the delivery's `switch_ncols2`/band rule, i.e. the `gate-prefill-logits.sh --family-switch`
regime — then `D107` = `ec3dac264` (ord 242), which is OPEN.**

## 261130.035 (no release) — `A221`/D106 landed: upstream's scale is a post-pass, so no kernel learns new arithmetic, and the fused arms decline a scaled matmul

**carry = `e1e307c98`**, tree `9234af422`, built green (`build 12968`).  Last upstream commit carried is `a38695013`
(*ggml: support quant scales for fp8 and nvfp4* #28898); next hop `A222` = `002019745`.

**How the maintainer's ruling read against the commit.**  Correctness first, then performance; the delivery's mechanism
where it exists, else upstream's.  `a38695013` moves the weight scale from a `MUL` node after a matmul to an **operand**
(`ggml_mul_mat_ext`; `ggml_get_src_scale()` = `src[2+i]` dense / `src[3+i]` id), adds activation scales,
`TENSOR_NO_SCALE`/`needs_scale`, the meta split and an fp8 GEMM — and applies the scale as a **post-pass on the output**
(`mul_mat_scale_dense/_id`, skipped when the NVFP4 epilogue folded it).  So no matmul kernel learns new arithmetic, and
since **no model this repo validates carries scales**, "nothing moves" is structural rather than a hope.

**The port** (12 paths, 18 conflict regions — the full seam table is `DECISIONS.md` D106): `fusion.cu`/`.cuh` `git rm`
(T-45); the loader flags unioned (both sides had taken `1<<6` — `TENSOR_SKIP_MANAGED` keeps it, `TENSOR_NO_SCALE` takes
`1<<7`); the delivery's host-expert **tier block verbatim** around upstream's new `scale_meta` argument; the `W.scale`
name scan replaced by upstream's `create_tensor` hook (same map, plus input scales, view resolution, and the scale
tensor gets a buft the normal way); the ~50 explicit `layer.*_s` members replaced by `ggml_mul_mat_ext` operands, with
`build_hadamard_input`, `prec_policy`, the NVFP4 accumulator precision, the LoRA arm and the MoE-cache slots dispatch
kept; `ggml_cuda_mul_mat` → `bool` with the `MMB_T` timing wrappers and dense-band order intact; the two
`MUL_MAT + MUL(scale)` matchers deleted in the dispatcher **and** `graph_optimize` (the producer is gone, and the
epilogue fold moved to where upstream put it).

**Two seams the decision did not predict, both measured rather than guessed.**  (1) `src[2]` changed *meaning* on a
dense `MUL_MAT` — it is the weight scale now, not ids — so every `src[2]`-as-ids site is `op`-guarded (9 sites across
`ggml-cuda-try-fuse.cu`/`mmvq.cu`/`mmq.cu`); the symptom was an `ids->type == I32` abort in upstream's own new
`MUL_MAT_FUSION` rows.  (2) None of the delivery's fused arms applies the scale, so **`ggml_cuda_mm_scaled()` declines
the fusion for a scaled matmul** — the plain chain plus upstream's scale post-pass is exact.  Threading it into the
fused kernels is the fast path and stays open as `TODO` #405; it cannot move a single number on an unscaled model.

**Measured.**  Whole set builds (0 errors); `check-shlib-symbols.sh` **29/29** (it caught a stale
`ggml_cuda_should_fuse_mul_mat_q` signature the build could not — issue #353's class, second time this campaign);
`test-backend-ops` **MUL_MAT 2876/2876, MUL_MAT_ID 1097/1097, MUL_MAT_FUSION 1614/1614** (including the
`with_lane_scale=1` rows), **GATED_DELTA_NET 112/112, GATED_DELTA_NET_CACHE_FUSION 17/17**; H0 arms byte-identical
**`627b2ebd7792` / `1c5d32ac537d`**; `gate-prefill-logits.sh` **mean KLD -0.000000 / same-top-p 100.000 %** (35B-A3B,
3 devices, `-sm tensor`); `preserve.py` **PASS** (0 lost, 0 renamed); `check-gpu-faults.sh` clean.  No patch block moves
(an `A`-only section); the re-cut is still the next `B` (D110).

## 261130.034 (no release) — `A220` carried clean; the ladder stops at `D106` (ord 221), which is OPEN

`rebase-261130/carry` = **`41807503c`**, tree `e81739dc8`, rebuilt green (`build 12966`): the `A220` merge
(`15fcfc735`, *convert : preserve pooler for BertForSequenceClassification* #33122, one file `conversion/bert.py`
+25/-1 — a converter script the delivery carries no variant of, so there is nothing to reconcile).  Both H0 arms
reproduce (`1c5d32ac537d` / `627b2ebd7792`), `preserve.py` **PASS** (0 lost, 0 renamed), `check-gpu-faults.sh` clean.
Ledger row `CLEAN`.

**Stopped at `D106` = `a38695013` (ord 221, *ggml: support quant scales for fp8 and nvfp4* #28898, 42 shared
files) — OPEN, so it is asked rather than resolved** (`AGENTS.md` → *Report findings before shipping*).  The ladder
does not touch it; the next session starts from `41807503c` with the maintainer's answer.

## 261130.033 (no release) — `A219` landed: the in-place recurrent-state read is correct, and what broke it was a HALF-FOLDED GDN conv (a fold's eligibility, not a kernel)

**What landed.**  `rebase-261130/carry` = **`c62cbb381`**, tree `a0a9e4ae2`, built green (`build 12964`): the `A219`
merge (`7b74cb92d`, #28841/#30139 — the in-place recurrent-state read) plus the two-predicate fix in the delivery's GDN
conv fold.  Last upstream commit carried is now `7b74cb92d`; the next hop is `A220` = `15fcfc735` and the next stop is
`D106` = `a38695013` (ord 221), which is OPEN.  `patches/` and `release.json` are untouched (an `A`-only session takes
no revision, D110).

**D111's false negative, and the arm that replaced it.**  The previous session's "restoring the pre-hop reader still
moves the text" was measured with `state_copy = inp->s_copy_rows` still in place — zero-length while `rs_in_place` is
true — so its restore read a 0-row gather and the arm could not have passed.  This session put a 1-bit selector on
`build_rs` (0 = the pre-hop gathered reader, 1 = `from_cache` + move cpy, 2 = the `A219` default) and got the clean
answer: mode 0 `627b2ebd7792`, mode 2 `4299d0132d2d`, mode 1 the ABORT the previous session saw (an empty gather plus
a move cpy of `n_seqs` rows, i.e. a path that exists only in the probe).  **That selector is the whole instrument**:
no kernel switch reaches this class.

**The mechanism, by tensor and then by fusion.**  In place for the conv state (`cache_r_l*`) only reproduces the
regression; in place for the ssm state (`cache_s_l*`) only is clean — so it is `build_conv_state`'s read, not
`build_recurrent_attn`.  `GGML_CUDA_DISABLE_CONV_FUSION=1` and `GGML_CUDA_FUSE_GDN_CONV_VERIFY=0` both restore the
reference text; the prescan, the conv-in epilogue and the cpy-batch fusions do not.  `GGML_CUDA_CONV_DEBUG=1` then
shows *why*: the fold was already declining **only its snapshot leg** in the in-place case (`snap=0`, against
`snap=1` before the hop, with the same 178 fusions), because `gdn_conv_snap_safe` refuses a snapshot destination that
overlaps the state — and in place the destination *is* the state row.  Half-folded is a configuration nobody measured:
the `CONCAT` was folded (so the state columns never materialize) while the snapshot `CPY` stayed in the graph, and that
`CPY` writes the row the conv reads, **between** the read and the conv.

**The fix** (`ggml/src/ggml-cuda/gdn-conv.cu`, block 03's conv fold; no kernel is touched, so the owed instrument is
the fold's own bit-identity claim, already measured): `gdn_conv_snap_safe` now **accepts** the destination that IS the
state row (same `data`, same `nbytes`, both contiguous) and still refuses every other overlap — the kernel reads each
channel's three taps into `sr[3]` *before* it writes the write-back, which its own comment states; and `gdn_conv_check`
declines the **whole** match when the fold cannot be taken and a destination is the state row, so
`GGML_CUDA_DISABLE_GDN_CONV_SNAP=1` and any refused shape fall back to the chain, which materializes the `CONCAT`
before the store — the order upstream's new `build_rs` contract names.

**Measured.**  H0 **`627b2ebd7792`** (35B-A3B Q8_0, `-ncmoe 24`, both `-sm layer` 2 GPU and `-sm tensor` 3 GPU) and
**`1c5d32ac537d`** (4B Q8_0, 1 GPU and 3 GPU); the four fold arms (default, snapshot fold off, norm fold off, conv
fusion off) all read `627b2ebd7792` where three of them read degenerate text before the fix; the census proves the fold
really fires in place (`snap=1`, `dst == state`, `ne` 24576 both); `test-backend-ops -o GATED_DELTA_NET` **112/112** and
`-o GATED_DELTA_NET_CACHE_FUSION` **17/17** on ROCm0; `scripts/gate-prefill-logits.sh` (35B-A3B, `--device 0,1,2
--sm tensor`) **mean KLD -0.000000 / same-top-p 100.000 %** against the recorded base; `check-shlib-symbols.sh`
**29/29**; `check-gpu-faults.sh` clean (the box's only kernel faults are the three pre-existing 16:27-16:28 clusters
from the aborted pre-fixup FA runs); `preserve.py --before 2a8bf0f59 0ff50c854 --after 7b74cb92d c62cbb381` **PASS**
(0 lost, 0 renamed — the 876 unreachable tile instances are the pre-existing dead weight `TODO` #403 owns).

**Recorded.**  `LEDGER.md` `A219` row + a session-8 follow-up (the probe table), a `fixups` row for `c62cbb381`, and
the hop-3 state table; `DECISIONS.md` `D111` **DECIDED** (option (b), landed) with the mechanism and the false negative;
`INVARIANTS.md` `r385` (hop 3) — a fold that removes a materialization turns "read the cache" into a read-after-write,
and *that* has to be decided in the fold's eligibility; `TRAPS.md` T-46 gains the corollary in that entry;
`DIAGNOSTIC.md`'s `GGML_CUDA_DISABLE_GDN_CONV_SNAP` row now names the state-row exception.

## 261130.032 (no release) — D111 option (b) taken but the mechanism is not a kernel: four candidate causes excluded by measurement, and an `A217` hardening

**The decision, and what it cost to act on it.**  The maintainer chose option (b) for `D111` ("fix it properly", i.e.
make upstream's in-place recurrent-state read correct rather than guarding it off).  The session that took it measured
the candidates instead of assuming one, and **all of them are excluded**: `GGML_CUDA_GDN_CHUNKED=0`,
`GGML_CUDA_GDN_CHUNKED_BF16=0` and `LLAMA_RS_REPLAY=1` still read the degenerate text (so an RWKV-style
read-then-write guard in the chunked-GDN kernel would fix nothing), `GGML_CUDA_DISABLE_GDN_CPY=1` was excluded first,
forcing `in_place = false` does not restore it either -- it **aborts**, because `from_cache && !in_place` is a path
that never existed before the hop -- restoring the pre-hop reader under `!in_place` still moves the text, and
default-initialising `rs_in_place`/`s_copy_rows` with a null-safe `state_copy` fallback also still moves it (so it is
not an uninitialised-field defect).

**What that leaves, and why the session stopped there.**  `A219`'s delta for a hybrid GDN model is its **graph-reuse
integration** (the five `can_reuse` conditions that now compare `inp->rs_in_place` against a live
`get_rs_in_place()`) plus `build_rs_inp_impl`/`build_rs`'s `from_cache`/`in_place` split meeting the delivery's hybrid
builder and snapshot engine.  That is a focused port that must read five `can_reuse` bodies, both `build_rs`,
`build_recurrent_attn` and the `s_copy`/`s_copy_extra`/`get_s_l` consumers **together** -- not something to start with
the session's remaining budget.  `D111` now records the four exclusions plus that scope, and `TRAPS.md` gains **T-46**
(a graph/state hop's regression is invisible to every kernel switch: bisect by rebuilding the previous carry, and
never drop a measured exclusion).  The ladder stays stopped; the attempt stays on `rebase-261130/a219-try`.

**One delivery change did land.**  `A217`'s upstream relaxation (`src/llama-moe-cache.cpp`) took `n_used` from
`build_lookup` and dropped the `sel->op == GGML_OP_RESHAPE` assertion, losing two guarantees: the ids' layout pin
(`[n_used, n_tokens]`) and the pairing of a build-time per-layer record with the tensor the callback reads at
execution.  `668a8aee6` cross-checks both whenever the tensor still is the `build_lookup` RESHAPE (upstream's
scheduler-copy case is untouched, an assert is the only new code), and both H0 arms reproduce.  `carry` is therefore
`668a8aee6` = the `A218` merge + that one commit.

## 261130.031 (no release) — hop 3 Phase A: `A196`-`A218` carried (2 large ports, 20 clean), the ladder stops at `A219` on an OPEN decision (D111)

**Where the ladder is.**  `rebase-261130/carry` = **`0ff50c854`** (`A218`) at the end of this entry, tree green, both
H0 arms reproduce (the entry above, `261130.032`, adds one delivery commit on top: `668a8aee6`); the next hop is
`A219` = `7b74cb92d`, which is **stopped** (D111), so the ladder's last carried upstream commit is `2a8bf0f59`
(`A218`) -- that is the `--after` upstream for the next `preserve.py` run once `A219` is decided.
`release.json` and `patches/` are untouched: this was an `A`-only session (the next `B` is D110's re-cut).

**Two ports and 20 clean hops.**  `A196` (`0e4e925e8`, the Inkling 2 chain fusions) was a port by construction --
608 lines of fusion arms land in upstream's `fusion.cu`, which this tree does not carry (T-45), so they were
re-homed byte-identically into block 10's dispatcher (`ggml-cuda-try-fuse.cu`) behind the delivery's four
ordering-critical early-outs, with the new `inkling2.cu`/`.cuh` and the `l2_clip` kernel landing as upstream wrote
them.  A temporary probe proved each of the five new arms **fires** (16/4/70/22/4 launches, one per registered case)
before it was removed, because `test-backend-ops`' `OK` alone is the shape of a vacuous result.  `A204`
(`2a335259c`, FA with indexed bias) was the harder one: upstream's bias mechanism was re-expressed inside the
delivery's FA stack -- every delivery operand appended after upstream's, the mask+bias term applied once at the
delivery's own site, `fattn_normalize` inside the delivery's KV-chunk partial structure, the native K/V arm and the
padded GQA-6 fold kept -- and both defects it exposed were found by the FA matrix (see below).

**The finding of the session (also `D111`, `TODO` #404).**  The indexed-bias FA matrix read **NaN** for a biased op
over the delivery's *native* q8_0/q4_0 tile instance; the bias term was excluded first (ignoring it kept the NaN)
and `GGML_CUDA_FA_KV_NATIVE=0` -- which selects the f16 pair -- read the CPU result.  The resolution takes upstream's
own configuration for a biased op (the **F16-staged tile pair**, `ggml_cuda_fattn_tile_type_op`, used by the
dispatcher *and* the node's scratch sizing so the pair, `need_f16` and the reserved scratch cannot disagree), which
leaves the native read's win untouched on every non-biased shape and owes the biased-op native read to `TODO` #404.
The first cut of that fix (forcing staging without the matching scratch predicate) was itself a fault: it wrote past
a scratch the allocator had not reserved, the same class the delivery's own comment records for the 7581-case matrix.

**Why the ladder stops at `A219`.**  Upstream's in-place recurrent-state read merges cleanly and builds, but the
35B-A3B GDN hybrid H0 arm regresses from `627b2ebd7792` to degenerate text (`4299d0132d2d`, "Here" repeated) while
the 4B dense arm is unchanged.  The delivery's GDN cache fusion is excluded by its kill switch, so the suspect is the
delivery's own chunked-GDN state read (upstream carries the equivalent RWKV fix; the delivery has no such guard) --
a delivery-predicate-or-kernel decision the maintainer owns (`DECISIONS.md` D111, three options).  The attempt is
preserved on `rebase-261130/a219-try`; nothing is half-merged and no delivery file is left dirty.

**Instruments spent, for the next session.**  `test-backend-ops -o FLASH_ATTN_EXT` **7666 OK / 0 FAIL** (the
biased-op matrix is the new part; 2392 "not supported" are the kv_rows+bias cases the chooser refuses and the shapes
no pair compiles); `-o GATED_DELTA_NET`, `-o GATED_DELTA_NET_CACHE_FUSION`, `-o L2_NORM`/`L2_CLIP`/`SITU`/
`SHORT_CONV`/`DEPTH_MIX`/`LOOP_CTRL`, `-o MUL_MAT_FUSION`; `gate-prefill-logits.sh` **mean KLD -0.000000 /
top-p 100.000 %**; `check-shlib-symbols.sh` 29/29; `preserve.py` **PASS** at both ports (0 lost, 0 renamed); the whole
set builds green after every union (`~/bin/build-llama-rocm`).

## 261130.030 (no release) — hop 2 Phase A continues: `A184`-`A195` carried (3 ports, 9 clean), and the `fusion.cu` move creates a standing port obligation

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `LEDGER.md` `A184`-`A195` rows,
`TRAPS.md` **T-44** and **T-45**, `COLD-START.md`.  **No `patches/` or `release.json` change** (the re-cut is the
next `B`, D110).  `carry` = **`1d60b5681`** (`A195`, tree `b4d88d65d`), clean, one build of it green; the last
upstream commit carried is `6aad4c7ef`.

**`A185` is the session's structural find.**  Upstream moved its whole fusion dispatcher out of `ggml-cuda.cu`
into a new `fusion.cu` — the thing this delivery did in block 10.  The resolution is a **re-home collapse**:
upstream's `fusion.cu`/`fusion.cuh` are **not carried** (two dispatchers cannot coexist), after verifying the
commit really is a pure move (the moved region equals the pre-move text except the two differences its message
names: `static` dropped, `GGML_CUDA_DISABLE_FUSION` moved to the callers, which the delivery's own `try_fuse`
still performs).  A name-set comparison of the 53 moved symbols against the whole `ggml-cuda` tree found exactly
one with no delivery counterpart — `ggml_cuda_match_moe_weighted_reduction` — and it is the delivery's own
`moe_weighted_reduction_try_fuse` arm (the measured MWR fold), not a loss.  The compiler found three delivery
includes that rode in the deleted block (`snake.cuh`, `softcap.cuh`, `topk-moe.cuh`).

**The obligation that follows (`TRAPS.md` T-45).**  Every later upstream commit that edits `fusion.cu` is now a
**port into `ggml-cuda-try-fuse.cu`**, and a merge that looks clean while adding `fusion.cu` back is the failure
mode to check for (`git status` on that path, every hop).  The first instance is the very next hop, `A196`.

**`A189` is the same shape on a script.**  Upstream deleted `scripts/hip/gcn-cdna-vgpr-check.py` into
`gcn-cdna-metrics.py`; the delivery's delta on the deleted file was the D104 FA-instance **mangled names** (22 of
24 ignore entries), so the deletion was kept and the names ported into the replacement — a missed name would flag
every FA kernel this tree compiles as a VGPR-spill regression.

**Tooling finding (`TRAPS.md` T-44).**  Under the exact pairing, `preserve.py` reported
`GGML_CUDA_ALLREDUCE` and `GGML_CUDA_GRAPH_CHUNK_SIZE` LOST after `A185`, while the tree still has both `getenv`
lines at the same line numbers: upstream's move made git pair them as diff *context* instead of an addition, so
they left the extracted surface on both sides (env count 485 -> 483, 0 lost).  The previous-position control
reads PASS 485/485; the over-the-batch pairing reads PASS 483/483.  Recorded so the next session greps the tree
before believing a LOST line after a big move.

**Instruments.**  `all` build green after every union and at the tip; `check-shlib-symbols.sh` **29/29** at
`A185` (the file-drop check); `test-backend-ops -o MUL_MAT_FUSION` OK; `check-gen-docs.sh` **ok** at `A193`
(a GENERATED doc commit: the merge kept the delivery's option sections, so the regeneration obligation is
satisfied rather than deferred); H0 text arms **`1c5d32ac537d`** / **`627b2ebd7792`** unchanged; `preserve.py`
PASS; `check-gpu-faults.sh` clean.

## 261130.029 (no release) — `A183` = **D105 landed (option 1)**: upstream's BF16 `src1` mechanism whole, the delivery's F32-only arms refusing it; `A182` landed first on the maintainer's word

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `DECISIONS.md` **D105 DECIDED** (+ the
landed section) and **D108**'s landing answer + precedent, `LEDGER.md` `A182`/`A183` rows, `COLD-START.md`.
**No `patches/` or `release.json` change** — the re-cut is the next `B` (D110), so no revision.
`carry` = **`d1cfc0a46`** (`A183`), tree **`30d48203d`**, clean, one build of it green.

**`A182`** (*refuse `SPLIT_MODE_TENSOR` for Hadamard-folded models*) was the first hop in the delta to add a
split-validation rule, so it was asked, not decided.  The maintainer's answer: land it now, with the delivery's
predicate, and revisit the gate when the new split-mode's own block decision (D108) is taken.  Landed as
`71c3ab1ec` with `llm_split_mode_is_tensor_like()` — `-sm relaxed-tensor` places the weights exactly as
`-sm tensor`, so upstream's strict equality would have let it reach the very meta-backend assert the gate exists
to prevent.  D108 itself stays OPEN for its own question.

**`A183`** is the campaign's planned D105 stop, answered "option 1".  Upstream's typed-src1 mechanism lands whole
(the quantizers templated on `src_t` with `quantize_load4`/`load8` and `quantize_launch_typed()`, `mul_mat_vec_f`'s
`T_y`, `ggml_cuda_should_use_mmvf(type_src1, ..., mul_mat_id)`, the cublas/MMF gates), and the delivery's
F32-only arms **refuse** a BF16 src1 instead of reading it as floats (`TRAPS.md` T-33): an assert at
`ggml_cuda_mul_mat_q` above upstream's own, both MMVF/MMVQ **fusion** predicates, and `mul_mat_vec_f_vb` — a BF16
src1 takes the plain kernel upstream just taught to read it.  Everything the delivery owns survives: the chunked
`gfx1151` halo-box quantize grid, the GLU/swiglu quantizers and their swiglu entry, block 10's re-homed
dispatcher, the Q8_1 per-graph cache, the shared-expert gate/beta arms.  `T_y` was appended after the delivery's
`gate_beta`/`sig_mul_add` flags so every existing instantiation keeps its argument positions, and the new
`mmvf_src1_ok()` is the single rule the `mul_mat_id` dispatch and `mul_mat_id_needs_sync` share, so the
CUDA-graph no-sync predicate still agrees with the dispatch exactly.

**Measured.**  `all` build green; `test-backend-ops` on ROCm0 — `MUL_MAT -p type_b=bf16` **35/35**,
`MUL_MAT_ID -p type_b=bf16` **10/10**, `MUL_MAT_FUSION -p type_b=bf16` **OK** (upstream's new cases, including the
BF16-src1 fusion shapes this hop deliberately declines); `gate-prefill-logits.sh` **mean KLD 0.000000 /
same-top-p 100.000 %**; H0 text arms **`1c5d32ac537d`** / **`627b2ebd7792`** unchanged; `check-shlib-symbols.sh`
**29/29** (the guard for the new template instantiations); `preserve.py` **PASS** (0 lost, 0 renamed);
`check-gpu-faults.sh` clean.

**Also paid.**  `LLAMA_MOE_AMAX_SKIP` is catalogued in `DIAGNOSTIC.md` 36 (with the `ENVIRONMENT.md` pointer): what
it switches (`ffn_down_exps` src1 precision to BF16, so `use_amax` builds no amax passthrough), why it is a
numerics diagnostic rather than an option, and what it does to the `-sm` rules — the amax op cannot be split,
which is why the amax architectures are denied `-sm tensor` and why `0300` exists.

## 261130.028 (no release) — hop 2 Phase A climbs `A160`-`A182` (5 ports, 18 clean); `A182` was the split-validation stop, answered later the same session (261130.029)

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `LEDGER.md` `A160`-`A182` rows,
`DECISIONS.md` **D108** (the evidence, and the maintainer's landing answer), `COLD-START.md` (position + next action), `preserve.py`.
**No `patches/` or `release.json` change** — the re-cut is the next `B` (D110), so no revision.

**State.**  `rebase-261130/carry` = **`71c3ab1ec`** (`A182`), tree **`a89f28d81`**, clean, one build of it green;
the last upstream commit carried is `28148b5f0`.  `A160` landed as `7d7198dd2`; `A161`-`A182` are the run after it.
Five hops needed a resolution, eighteen were clean.

**The ports, one line each.**  `A160` (*indexed bias in the Inkling 2 graph*): only the
`mem_hybrid_iswa_rel` `build_attn()` overload and the model file move, as scoped; the one resolution is a guard the
delivery needs — `build_attn_mha()` now consults the **derived-kq-mask** registration keyed on the mask it was
handed, and an indexed bias is summed into that mask, so the lookup declines when `bias_table != nullptr`
(pre-port behaviour, and the alternative crashes on a mask-less node).  D101 holds: the bias keeps `src[6..7]`, the
derived mask `src[8..10]`.  `A169` (*SYCL conv-window fusion*): the backend interface initialiser is the delivery's
eight `stage_*` slots **plus** upstream's `graph_optimize`.  `A173` (*Hexagon 2.0*, 111 files): the whole backend
half auto-merged; the six hunks in `tests/test-backend-ops.cpp` are upstream's **backend-aware**
`max_nmse_err(ggml_backend_t)` arriving at the delivery's two GDN test classes — both overloads kept (the HTP
tolerances fall through to the delivery's no-arg bf16-chunked gate), `kda`/`n_slots` added **after** the delivery's
`K` (whose slot-6 position every delivery call site depends on; upstream's two new call sites were re-expressed, not
left to bind `false` to K).  `A181` (*top-k MoE norm bias*): a **re-home** port — the delivery moved that dispatcher
to `ggml-cuda-try-fuse.cu` (block 10), so upstream's `SCALE(sum, 1, bias)` divisor arm lands there, with the
delivery's bit-exact norm reduction kept (lane-j sum, `w / wt_sum`, not a reciprocal multiply) and only the
denominator widened to `max(wt_sum, clamp_val) + norm_bias` — `+ 0.0f` on the CLAMP arm.

**`A179` is a fix the delivery needed as much as upstream did.**  The DKQ = 576 tile dispatch takes `ncols2` 16 or 4
and has no variant for a GQA ratio not divisible by 4, so the old selection ABORTED (`GGML_ABORT("fatal error")`)
where upstream's new guard now reports "unsupported".  `FLASH_ATTN_EXT -p hsk=576` reads **169/169 OK** and
`support` mode shows the new ratio-2 rows as `NOT SUPPORTED`.  No shape the delivery reaches moves: every 576 ratio
it takes is a multiple of 4.

**Instruments.**  The whole-set build after every union; `test-backend-ops -o GATED_DELTA_NET` and
`-o GATED_DELTA_NET_CACHE_FUSION` (the `A173` union — the delivery's snapshot form serves upstream's new
`GET_ROWS(n_slots)` state); `-o TOPK_MOE`; the 576 FA subset; the H0 text arms **`1c5d32ac537d`** and
**`627b2ebd7792`** re-read at the end (the MoE arm is the one that runs the `A181` fusion); `preserve.py` **PASS**
at `A160` and over the run (0 lost, 0 renamed, instances 13697, files 1949, `#define`s 162, options 13, env 485);
`check-gpu-faults.sh` clean.

**`A182` = `28148b5f0`** (*refuse `SPLIT_MODE_TENSOR` for Hadamard-folded models*) is the first hop in the delta that
adds a **split-validation** rule — D108's territory — so it was asked, not decided.  **The maintainer's answer
(2026-11-30): land it now**, with the delivery's predicate; the gate is revisited when the new split-mode's own block
decision (D108) is taken, and either removed or kept then.  Landed as `71c3ab1ec`: upstream's refusal with
`llm_split_mode_is_tensor_like(split_mode())` instead of the strict `== LLAMA_SPLIT_MODE_TENSOR`, because `0300`'s
`-sm relaxed-tensor` places the weights exactly as `-sm tensor` and the strict form would let it reach the very
meta-backend `GGML_ASSERT(split_state.ne[j] % div == 0)` abort the gate exists to prevent (`src/llama-impl.h`'s rule).
No delivery model takes the `prism.hadamard` path, so the blacklist is inert on every validated shape; the H0 arms
reproduce and `check-gpu-faults.sh` is clean.  `D108` itself stays OPEN for its own question (refresh / retire /
promote `0300`).

**Where it stopped.**  `A183` = `09c141064` (BF16 `src1` into the delivery's F32-only GLU/swiglu quantizers and `vb`
kernel, ord 183) is `D105`, OPEN — a stop point in the campaign's own plan.  Both stops were answered the same
session; the landing is `261130.029` above.

## 261130.027 (no release) — D104 LANDED: `A159` = `f233a3137`, the FA family on upstream's typed-instance mechanism, `carry` moved; two rulings recorded and one follow-up campaign opened (`TODO` #403)

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `DECISIONS.md` **D104 LANDED** (+ the two
rulings it produced), `LEDGER.md` `A159` row, [`D104-PORT.md`](wip/upstream-rebase-261130/D104-PORT.md) (the S9 read
and the per-mechanism checklist), `preserve.py`.  **No `patches/` or `release.json` change** — the re-cut is the next
`B` (D110), so no revision.

**The hop.**  `94a1e4b72` (*CUDA: refactor & deduplicate FA data loading*, 34 files) is a rewrite of the shared FA
headers, so it is not a per-region union: it is the port staged on `rebase-261130/d104-port` (S1-S8, six commits),
and the ladder step is `git merge --no-ff` with **the port's verified tree as the resolution** — `f233a3137`, tree
`a460fb0eb`, `94a1e4b72` as the second parent, `carry` re-pointed at it.  Upstream's typed-instance MECHANISM is
taken; the delivery's behaviour is re-expressed inside it.  Every measured mechanism survives: **T-30** (the mma
row-list loader is still a separate `__noinline__` instantiation, the dense arm still inlines select-free), **T-32**
(native BF16 K/V and BF16 arithmetic are matrix specialisations), **T-34/D101** (the derived mask keeps `src[8..10]`),
**T-35** (the GQA-6 fold keeps its own instantiation, `force_split` pinned), plus the RDNA2 tile clamp, the V4 native
quantized arm and the band.  The instance set is regenerated typed (one TU per pair / per (pair, ncols) with every
head size inside), never hand-merged (T-8).

**Instruments, one build of that tree.**  `all` build green; `check-shlib-symbols.sh` 24/24 (it caught the real
defect of the day: a stale CMake glob left the **whole tile family undefined**, 96 symbols, invisible at link time
and fatal at load); **`FLASH_ATTN_EXT` 7583 OK / 0 FAIL** — the same count the `2ab780e9b` baseline records — which
found **three real defects** on the way, all the "two places must agree" class: one native-read override for two
operands, the node's scratch sizing drifting from the launcher (a mixed `f16-q8_0` pair wrote its converted V past
the allocation: `sentinel mismatch: sent_6` at nb 35), and K/V strides that must be **bytes** (a q4_0 row of head 96
is 54 B, which tripped `GGML_ASSERT(nb11 % sizeof(T_K_stride))` in three launches).  All three are fixed in
`3e234b35a`.  `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %**; the H0 text arms
**`1c5d32ac537d`** (4B Q8_0 1-GPU `-sm layer`) and **`627b2ebd7792`** (35B-A3B Q8_0 `-ncmoe 24` 2-GPU, both splits);
`check-gpu-faults.sh` clean over every arm log and the kernel journal.

**Finding 1 — the 134-shape FA A/B is not neutral, and the maintainer accepted it as measured (option C).**  Median
of three port runs: **58 shapes faster**, 69 within ±2 %, **6 slower**.  The wins are f16 prefill at hsk 256/128
(best **0.801x**, which is what removing the dead native arms from the f16 instance should buy).  The two coherent
losses are both **q8_0 prefill, hsk 256, GQA 8, kv 32768: nb=2048 26.71 → 29.45 ms (1.10x)** and **nb=1024 13.90 →
15.02 ms (1.08x)**, identical in all three runs; `GGML_CUDA_FA_KV_NATIVE=0` reads 37.0/19.5 ms there, so the native
arm is still worth its keep and the loss is inside the typed (q8_0,q8_0) instance's path.  There is no same-day
control build, so the honest state is "unexplained": it is recorded with its numbers and opened as a follow-up
campaign, **`TODO` #403**, whose first step is to record that control.

**Finding 2 — `preserve.py` had to learn what a loss is, and the answer found two dead-weight sets.**  The
maintainer's ruling: a RENAME is not a loss *because the function is still there*, and a renamed thing nothing calls
is a loss; some items were never reachable before either, and those are to be **removed**, not preserved.  So the
tool now reads the FA instance surface from the TUs' `DECL_*_CASE(...)` **content** (`kind:shape[:type_K:type_V]`),
judges reachability as the **intersection of what the dispatch names and what its host selector can RETURN**, at
**both** points, and proves every rename it tolerates (a renamed declaration macro only passes when its successor is
really in use).  The port reads **PASS: 0 lost, 265 renames proved reachable** (env 485/485, CLI 13/13, instances
261 → 1782).  Four controls: the real comparison passes; deleting one pair TU loses its 12 kernels; deleting
`FATTN_TILE_CASE(Q8_0)` from the dispatcher (TUs present, nothing can select them) loses the same 12; and deleting
the never-reachable `f8_e4m3` tile TU passes as a cleanup.  Mechanically proved as a result: **12** `f8_e4m3` tile
instances (dead at both points — the selector never returns `GGML_TYPE_F8_E4M3`; one wasted TU at the shipped
default) and **864** mixed tile pairs the typed generator emits but the one-type tile select can never choose (free
at the default, ~80 min single-core at `=all`).  Both are recorded in `TODO` #403 for removal — a generator + CMake
change, asked before it is cut.

**Owed (not by this hop).**  `patches/FILE-SET-RETIREMENTS.tsv`: the four declaration-macro rows are in place; the
**261 old instance-file** rows are mechanical but bulk and are emitted at the re-cut, together with a row for
upstream's 21 typed f16-f16 mma instance files (which this tree does not carry).  The next `B` also still owes the
`GGML_SCHED_EVENTS` row (D103) and the 512-head build-order hoist row.

## 261130.025 (no release) — D104 port handed over at S3b: `carry` green at `A158`, the port staged on `rebase-261130/d104-port`, instruments and helper tools in place

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `DECISIONS.md` **D104 DECIDED (option 1)**,
[`D104-PORT.md`](wip/upstream-rebase-261130/D104-PORT.md) (stage table, per-mechanism checklist, measured build
cost), `LEDGER.md` `P1`-`P4`, `COLD-START.md` (the position paragraph).  **No `patches/` or `release.json` change**,
so no revision (D110).

**State.**  `carry` = **`2ab780e9b`**, tree `a45c998f1`, green, clean — the ladder's next step is `A159`
(`94a1e4b72`), i.e. D104 itself, which cannot be merged until the port is finished.  The port is staged on
**`rebase-261130/d104-port`**: S1 build plumbing, S2 instance set, S3a `fattn-vec.cuh` + `fattn.cu`, S3b
`fattn-common.cuh` — the last two verified by *compiling the headers on their own*, which is what caught a
duplicate launch block a 3-way merge had left behind (**`INVARIANTS.md` r385 item 1**).

**Baselines recorded before anything moved** (`~/.cache/rdna-boosts/gates/a159/`): the **134-line**
`test-backend-ops perf -o FLASH_ATTN_EXT` matrix and the **7581/7581** correctness matrix, both on `2ab780e9b` —
the r383 FA structure, i.e. the reference the port must not regress.

**Three helper tools** now live in the campaign directory, so the next session does not re-derive them:
`fa-3way.sh` (the 3-way of one FA file against the **ladder position** `c94333133`, without entering merge state),
`fa-header-probe.sh` (compile one FA header with the build's own flags — the per-file check while the set cannot
build), `fa134-ab.py` (the shape-by-shape A/B of two perf matrices, the T-30 instrument).

**The port's shape, in one line.**  Tile takes upstream's typed instances cheaply (**81** TUs, fewer than the 120
before); the mma family is converted to typed instances too, on the maintainer's priority — its runtime K/V dispatch
is given up in exchange for convergence, with T-30's two-instantiation loader preserved inside the typed form and the
runtime-dispatch variant kept as the documented revert point if the A/B reads against.  Measured cost of the whole
conversion: **+1.6 min cold / +1.8 min per mma-header edit on 24 cores**.

**Next:** S5 (`fattn-tile.cu` 2 regions, `fattn-tile.cuh` 28), then S6 (`fattn-mma-f16.cuh` 26 — the largest piece),
then S8 regenerate + whole-set build, S9 the instruments, S10 the merge and the move of `carry`.

---

## 261130.022 (no release) — docs convention: the maintainer's decisions are recorded in SUBSTANCE, never quoted

`AGENTS.md` → *Editing the docs* gains the rule, and the live records are rewritten to it: **never quote the
maintainer's decisions word for word.**  A decision is recorded as its substance, who made it and the date
(`DECISIONS.md` D103 now reads "the maintainer's ruling, 2026-11-30: with no measured benefit, retire the arm",
not a quotation); no "verbatim" blocks and no `*"…"*` renderings of an instruction, in a record, a commit message or
a `TODO` row.  Quoting *upstream's code*, a prompt, a log or a third party's own published text is unaffected.

Why: a quotation pins wording that a later session then treats as a specification, and freezing the maintainer's
wording in a document is not the maintainer's intent.

Rewritten sites: `AGENTS.md` (the rule), `wip/upstream-rebase-261130/README.md` §0 (the directive and the ladder
procedure, now paraphrased), `DECISIONS.md` D100/D101/D102/D103/D104/D110, `COLD-START.md`, `TODO.md` #401,
`WORKLOG.md` (the D103 ruling line), and the parked campaigns' maintainer notes that were still quoted
(`wip/upstream-rebase-261129/DECISIONS.md`, `RUNGS.md`), plus `wip/patch-restructure/TASKS.md`,
`wip/bimodal-slab/README.md` and `wip/adaptive-kv-stream-comparison/README.md`.  `archive/` is history and is left
as it was written.  No code, `patches/`, `release.json` or gate is touched, so no revision (D110).

---

## 261130.016 (no release) — hop 2 Phase A climbs `A136`-`A158` (2 unions, 20 clean) and stops at `A159`, where **D104** is the campaign's largest port and is now characterised and **OPEN**

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `LEDGER.md` `A136`-`A159`,
`DECISIONS.md` **D104** ("the STOP, characterised"), `TRAPS.md` **T-43**.  **No `patches/` or `release.json`
change**: Phase A only, so no revision is taken (D110).

**The climb.**  `rebase-261130/carry` = **`2ab780e9b`**, tree **`a45c998f1`**, clean, no `MERGE_HEAD`.  23 upstream
commits: **20 clean** (`A136`-`A155` — ui/metal/docs/quant-macro/webgpu/ci/openvino, `ggml` 1.1.0 and its sync,
the two vocab metaspace commits, and `A138`'s CPU-backend indexed-bias acceptance, which the delivery's D101 slot
policy is what makes reachable) and **2 hand unions**:

* `A156` (`679d8677b`, seq-state restore with `ON_DEVICE`): upstream rewrites `state_seq_set_data` into one host io
  + the ON_DEVICE switch inside the `try` + a `throw` where the base had a `GGML_ASSERT` and a second map lookup —
  that *is* the fix, so upstream's shape lands whole, and the delivery's `llama_context *` argument (its
  state-staging hook) is kept on both io ctors.
* `A158` (`c94333133`, hy_v4_flash): one region — upstream's "the Hy4 flash pools gather their members from a single
  KV stream" constructor block beside the delivery's `cparams.moe_cache_size` line.  The new model's
  `llama_layer`/`llama_model` fields are all default-initialised, so **r385 item 3's positional-initialiser check
  found nothing to fix** — checked, not assumed.

**Green at the stop:** whole-set `all` build; H0 text arms identical to the pre-`A136` values (`1c5d32ac537d` 4B
1-GPU `-sm layer`, `627b2ebd7792` 35B-A3B `-ncmoe 24` 2-GPU `-sm tensor`); `preserve.py` **PASS** (0 lost).

**The stop — `A159` = `94a1e4b72` (*CUDA: refactor & deduplicate FA data loading*, D104), probed and aborted
cleanly.**  27 conflicted paths: 10 content files with **70 regions** (`fattn-tile.cuh` 28, `fattn-mma-f16.cuh` 26,
`fattn-common.cuh` 4, `fattn-vec.cuh` 3, `generate_cu_files.py` 3, `fattn-tile.cu` 2, four files at 1) **plus 17
path-level** conflicts on the instance files themselves (4 rename/rename tile, 5 modify/delete + 4 add/unmerged on
the mma typed names, 4 delete/delete).  It is **T-36 at the file system**: upstream's typed per-(`type_K`,`type_V`)
instances (12 tile + 21 mma files) against the delivery's 120 + 179 with a runtime K/V switch, and inside the two
big files **T-30**'s two-instantiation `kv_rows` loader (the measured 8× at op level).  Option 1 (take upstream's
typed mechanism and re-express the delivery's behaviour inside it) is the direction the rule recommends and is
**not** mechanical: it renames/regenerates 299 instance files and owes the 134-shape
`test-backend-ops perf -o FLASH_ATTN_EXT` A/B against the r383 structure whatever is chosen.  **So the ladder
stops here and the maintainer answers before the merge is attempted** — that is the campaign's rule, not a gate
outcome.

**One process trap found and recorded (`TRAPS.md` T-43).**  `preserve.py --after <upstream>` must be the **ladder
position** (`c94333133`), not `master`'s tip: with `81a22ceb7` the diff pairs the delivery's instance files with
upstream's not-yet-carried typed ones, git calls them renames, and the script reports **6 phantom losses on a clean
hop** (measured here; 0 lost with the correct pair).

---

## 261130.015 (no release) — hop 2 Phase A resumes past D103: `A135` (upstream's graph-input async copies) landed as the union, and the ladder climbs again from `A136`

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `DECISIONS.md` **D103 DECIDED** (the ruling,
the per-region resolution and now the evidence), `LEDGER.md` `A135`.  **No `patches/` or `release.json` change**:
Phase A only, so no revision is taken (D110).

**The merge.**  `62d6c8cb3` (*ggml: allow input async copies*, #30685) → `d8a5933b9`, tree `1f6ff5e80`.  One
conflicted file (`ggml/src/ggml-backend.cpp`, 5 regions, all inside `ggml_backend_sched_copy_input`, the delivery's
most loaded function); 20 of 21 files auto-merged, the whole mechanical half included.  The resolution is the union
D103 wrote down: `bool ... (…, ggml_backend_sched_copy_state & st)`; upstream's fast host-input path as an early
`return true` **before** the delivery's input branch; the delivery's **entire** `else { … }` block kept whole
(pipeline in-place consume, Meta `stage_input` ring, the five `moe_cache_*` hooks, the pruned `copy_experts`, the
`set_tensor_async` tail) with all ten `return;` → `return false;` and the `bool` contract stated inline — its host
sources are the **read-only** expert master / model weights, never a per-ubatch host buffer; `host_read_pending |=
…(sched, split, input, st)` in the caller; upstream's props query beside the kept `GGML_SCHED_EVENTS` retirement
comment.  The `pipeline_parallel` synchronize upstream deletes is **re-added** in `src/llama-context.cpp` with a
comment naming the decision.  One auto-merged hunk was reviewed rather than assumed: upstream's dst-stream
read-order wait in the CUDA backend's `cpy_tensor_async_impl` is the same hazard the delivery's r220 per-copy-event
path covers, and it runs ahead of the `ev_nowait` branch, which still touches neither the shared `copy_event` nor
the destination stream.

**The evidence** (D103's own criterion).  `all` build green; the four **pre-merge text shas reproduce exactly** —
`1c5d32ac537d` (4B, 1 GPU `-sm layer`), `1c5d32ac537d` (4B, 3 GPU `-sm tensor`), `9d322259ff60` (27B UD-Q4_K_XL,
2 devices, the **pipeline-parallel** shape, whose `-lv 4` census still reads `pipeline parallelism enabled` +
`sched copies = 4`), `627b2ebd7792` (35B-A3B `-ncmoe 24`).  **The snapshot guarantee holds**: 4B,
`prompts/reasoning.txt`, `-ub 1` and `-ub 8`, 3 repeats × {default, `GGML_CUDA_ASYNC_INPUT=0`} → **12/12 runs, one
sha `d6159be46d2e`**.  **Decode t/s** with `GGML_CUDA_ASYNC_INPUT_BATCH=0` as the control (tg128, `-t 8`,
`ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load` on the MoE arm): 4B 1-GPU **103.62 ± 0.36** vs 102.90 ± 0.09;
27B 2-device **25.84 ± 0.39** vs 26.29 ± 0.30 (CIs overlap); 35B-A3B `-ncmoe 24` **75.83 ± 0.49** vs 73.31 ± 0.35 —
the batched upload the delivery's ring exists for is neutral-to-positive everywhere, so the ring stays the default.
`gate-prefill-logits.sh` against a base recorded on the **pre-merge** build reads **mean KLD −0.000000 / same-top-p
100.000 %** (3-device `-sm tensor`); `preserve.py` **PASS** (0 lost); `check-gpu-faults.sh` clean.

**Next:** the climb resumes at `A136`, one merge per step, `preserve.py` at the hop and the whole-set build after any
union that touches a delivery-owned function.  The next **OPEN** decision is **D104** (ord `159`, `94a1e4b72`, the
FA data-loading refactor), so the ladder stops around `A158` — and a stop there is **STOP AND ASK** with the
collision characterised.  Carried forward: the next re-cut owes the `FILE-SET-RETIREMENTS.tsv` row for the retired
`GGML_SCHED_EVENTS` (block `0000`).

---

## 261130.014 (no release) — hop 2 Phase A resumes: `A080`-`A134` carried (4 unions, 2 fixups the build earned) and the ladder stops at `A134`, where **D103 is still OPEN** and the collision is characterised

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `LEDGER.md` rows `A080`-`A135` + "the
climb's three findings", `DECISIONS.md` D103 "the STOP, characterised", `INVARIANTS.md` `r385`.  **No revision, no
tag, no push, no image**: `release.json` and `patches/` are untouched (an `A`-only session takes no revision, D110).

**What landed.**  30 colliding upstream commits carried onto the re-cut chain: **25 clean, 4 unions, 1 port+guard**,
then a `STOP`.  `preserve.py` **PASS** across the whole climb (`--before d35dc4d9e 038d01533 --after 5bd90fa0e
rebase-261130/carry`: 261 FA instances / 365 files / 13 options / 158 `#define`s / **485** env names, **0 lost**).
**H0: the same-seed greedy text is byte-identical to the re-cut tree's**, on both a 1-GPU `-sm layer` arm and a
3-GPU `-sm tensor` arm — `100 chars sha=1c5d32ac537d` on all four runs (the re-cut build and the climb's tip build),
with the `all` target green at both and `check-gpu-faults.sh` clean.

**The four unions** (no second, and none a choice — detail per row in the ledger): **A089** the prompt-cache lookup
(upstream's `find_better(…, int & lcp) const` + const `has_better` + the lookup moved into
`server_slot_sched::select`, over the delivery's *mutable* `find()`, which survives as a thin wrapper because the
residency policy holds the chosen entry out of its own save's eviction); **A102** upstream's extracted
`cache_idle_slots(id_slot_keep)` retry beside the delivery's lazy-idle-slot `prompt_load_with_room`; **A106**
MROPE/IMROPE in the fused norm+mul+rope path — the *kernel* half was already the delivery's, so what landed is
upstream's `rope_mrope_pos_idx` helper (one copy, delivery's single-`powf` kept) and a **degenerate-sections guard**
the delivery's predicate lacked (a section list summing to `<= 0` divides by zero), while upstream's block-size
ladder is **owed**, not taken; **A131** `graph_optimize` scratch reservation (`add_scratch` + the dep nodes) over
the delivery's two-pass params.  **A107** is the one port+guard: upstream's Vulkan chunked-GDN replay landed clean
and the review caught a **pre-existing** r383 gap — Vulkan claimed **any** `K` while writing one final state, so a
`K > 1` rollback would have restored unwritten slots; gated (`K != 1 → CPU`), validation owed.

**Two auto-merge defects were caught and fixed by hand** (the T-3 class, invisible to any build): A089 left the
delivery's `server_slot_plan::why` at `no_slot` on a path that HAD chosen a slot (upstream's `{ ret->id, false }`
against a 3-member aggregate whose default is `no_slot`), and A131's `mark_params` in the Meta backend shifted by
one when `add_scratch` was inserted mid-struct (T-6).  **And three of my own resolutions were wrong** — A106's
`rope.cu` kept upstream's body after a hunk resolved to `ours`, A131's `test-alloc.cpp` left `test_glu_inplace`
unclosed — both found only by the **whole-set build at the end of the climb**, fixed in one `fixups` commit, and
generalised into `INVARIANTS.md` `r385` (read a `ours` region to its closing brace; build the set after a union of a
delivery-owned function).  One cosmetic defect is recorded, not fixed: the A114 merge commit carries the A106
subject (an `amend` on the wrong HEAD; the tree is right).

**Where it stops, and why it asks.**  `A135` = `62d6c8cb3` (*ggml: allow input async copies*) — **D103 is OPEN**.
Probed and aborted cleanly (`carry` = `5ca4e8640`, tree `94b73781f`, no `MERGE_HEAD`, no branch created): 20 of the
21 files auto-merge, **including the whole mechanical half** (`fast_async_host_input` in `ggml-backend.h`, the CUDA
device setting it true, the sched's per-backend array + props query, `tests/test-backend-sched.cpp`) **and**
`llama-context.cpp`'s deletion of the `pipeline_parallel` synchronize; the 5 conflicted regions are all in
`ggml_backend_sched_copy_input`, where the delivery put the pipeline in-place consume, the Meta `stage_input` ring,
five `moe_cache_*` hooks, the pruned expert upload (**which is itself an async HOST read and so must report it**),
and the `GGML_SCHED_EVENTS` arm.  The two sub-questions the maintainer owns — keep `GGML_SCHED_EVENTS` or take
upstream's `n_copies > 1`; and whether the auto-merged `llama-context.cpp` removal is safe with the delivery's ring
underneath — are written out in D103, with the A/B that settles either way (`GGML_CUDA_ASYNC_INPUT_BATCH=0` control,
3 shapes, the `set_tensor_async` snapshot-guarantee check at `-ub 1`/`-ub 8`, one `pipeline_parallel` text arm).

**D103's two sub-questions, answered (the maintainer's direction + a measurement).**  Q1 — "*I would need to see a
performance comparison before deciding to retire* `GGML_SCHED_EVENTS`": the comparison says there is nothing to
gain, so the arm is **kept**.  On the climb's tip, `GGML_SCHED_EVENTS=0` *is* the retirement (it forces the full
device synchronize for every split input): `35B-A3B Q8_0 -ncmoe 48` 1 device pp2048 **1707.06 ± 2.83** (on) vs
**1703.81 ± 3.02** (off), and `-ncmoe 24 -sm tensor` 2 devices pp512 **4740.92 ± 131.05 / 4754.13 ± 175.14 /
4706.10 ± 250.66** (on / off / on) — every arm inside the others' CI.  The arm is also **inert** on the `-sm layer`
host-expert shape it was originally measured on (861 → 1072 t/s, r26), because `n_copies > 1` now creates the events
regardless; its live domain is `n_copies == 1`.  Q2 — "*was the delivery reliant on* the `pipeline_parallel`
synchronize?": **yes, and the bracket stays.**  It is the destination-side guard for `set_inputs` on a *reused*
graph, and the delivery's CUDA `set_tensor_async` is the **async-input ring**, which orders uploads against the
*next* graph, never against the previous compute's reads of the destination (its `done_ev` frees ring bytes, it does
not fence the destination).  Upstream can drop the synchronize because its async path is used only *without*
pipeline parallelism; the source side is the delivery's own pinned-ring snapshot, this is the destination side.
Both answers are written out in `DECISIONS.md` D103, with the measurement that would retire either one.

**The ruling, and what it changed (`8b9a7f94c` in `~/llama.cpp`).**  On Q1 the maintainer ruled that an arm with
no measured performance benefit is to be retired — so **`GGML_SCHED_EVENTS` is retired**: the scheduler
now creates its per-backend events only when it has more than one graph copy (upstream's own condition), and a
single-copy configuration takes the `ggml_backend_synchronize()` fallback.  Three consequences worth recording:
the fallback is **stronger** ordering than the event wait, so the direction cannot break the pre-r12 `-sm layer` +
host-expert ordering the switch was introduced for; it **deletes a fork-only delta** (the next re-base inherits one
hunk less); and it is a *delivery* change outside a merge, so it owes a `patches/FILE-SET-RETIREMENTS.tsv` row at the
next re-cut (block `0000`'s region — the scheduler's per-copy event plumbing).  Verified after the change: whole set
builds, same-seed text unchanged (`1c5d32ac537d` on the 1-GPU `-sm layer` and the 3-GPU `-sm tensor` arms), and the
retired default re-measured at **1704.62 ± 2.81 t/s** on the 1-device pp2048 shape (the old "off" arm's 1703.81 ±
3.02).  `DIAGNOSTIC.md` §2's row is marked **retired (r385)** with the numbers and the reason.

**Handoff (the session ends here, cleanly).**  D103's merge is **decided but not applied**: `carry` is `8b9a7f94c`
(tree `6b49c8aec`), `git status` clean, **no `MERGE_HEAD`**, no branch created, nothing half-resolved — the probe was
aborted each time.  Everything a continuation needs is written down rather than left in a session's head:
`DECISIONS.md` §"D103 — THE RESOLUTION" carries the per-region resolution, the **`bool` contract** (only a path whose
host source is a *per-ubatch host buffer* reports an async read — so upstream's fast path is `true` and the
delivery's staging/expert paths, whose source is the read-only host expert master, are `false`), and the **four
pre-merge reference shas** already captured, including the one shape where pipeline parallelism is ON
(27B UD-Q4_K_XL, 2 devices, `-sm layer`: `91 chars sha=9d322259ff60`, `-lv 4` showing `pipeline parallelism enabled`,
`sched copies = 4` — the 35B-A3B `-ncmoe 24 -sm layer` arm is **not** pipeline-parallel, `sched copies = 1`, 89 chars
`sha=627b2ebd7792`, which is why both are recorded).  The paste-able opening prompt for the next session is
[`wip/upstream-rebase-261130/HANDOFF-D103.md`](wip/upstream-rebase-261130/HANDOFF-D103.md), and `COLD-START.md`'s
position paragraph names the next action.

**Also this session:** gate 47 (`gate-optional-build.sh`) run on the hop-2 optional tree — **PASS** (367 s, the
cumulative tree `513dde306` builds), closing the r370-class obligation that a re-cut of `optional/` otherwise leaves
to the consumer.

---

## 261130.013 (no release) — hop 2 B2+C2: the re-cut reproduces the `A079` union BYTE-FOR-BYTE on the first pass and `patches/` is re-cut at `d35dc4d9e` (`v18-d35dc4d9e-r385`)

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `LEDGER.md` §"Hop 2 — B2/C2" (the stops
and every resolution), `COLD-START.md` (position paragraph rewritten), `INVARIANTS.md` `r384-wip` (the reversal
method, corrected below), `DECISIONS.md` D102 (settled at `A079`) and D110 (the revision advances per hop).  **No
tag, no push, no image: a hop is not a release.**  (The probe that preceded this session is commit `a982627d`,
labelled `261130.013` in its message; its record is `COLD-START.md` + the commit, so this entry carries that id.)

**What landed.**  `rebase-261130/recut` applies the 19 blocks in order on `P` = `d35dc4d9e` and its tree is
`2026bee3d…` — **identical to `rebase-261130/carry`'s tree `T`**, i.e. the patch set reproduces the `A079` union
exactly at the new base.  `check-block-closure.py` **0**; 19 commits, none empty; and **every block's file set is
byte-identical to the r383 chain's** (74/90/3/51/312/18/18/137/18/4/16/17/162/9/25/3/97/7/11) — the direct evidence
that the attribution did not shift a file across a block boundary.

**What it cost.**  13 files in 6 of the 19 blocks, and every resolution was `T` with the **later** blocks' deltas
reversed out — never a choice, and never `A079`'s own resolution (the ledger lists all six).  The `A079` union now
has a home in the layer that owns each region: block `0000` the op (`ggml_gated_delta_net_impl` behind **both**
wrappers, `n_rs_batch` at op param **[3]**), `0005` the GDN replay machinery beside the delivery's snapshot kernel
(`gdn_replay_args`, `if (chunked_on && src_pend == nullptr)`, the `KDA × keep_rs × replay` matrix, upstream's
41-line input-cpy capture in the TU block `0010` moved), `0007` the restored `test-backend-ops` GDN classes plus
upstream's six `K == 1` shapes, `0012` the `n_rs_batch`/`rs_replay` threading, `s_copy_extra` beside
`rep_n`/`rep_cols`, the `rs_max` swap and the `LLAMA_RS_REPLAY` arm (`DIAGNOSTIC.md` §35), `0016` its server file.
Per-block diffstat moved only where the union's content landed (`0000` +68, `0005` +57, `0007` +79, `0012` +118,
`0016` +3 insertions) — no block's file count moved at all.

**One method correction, measured (it can silently delete code).**  The reverse-delta must be
**`git apply -R --3way`**, not `patch -R`: on `gated_delta_net.cu` a fuzzy `patch -R` applied hunks up to **155
lines** from their context and deleted delivery lines with no marker left (half a two-line function signature, a
`const bool` its `return 0` read).  The 3-way form leaves a conflict block only where `T` genuinely diverged, and
"keep ours" there *is* the carry resolution — hop 2 had exactly two such conflicts, both `A079`'s.  Recorded in
`INVARIANTS.md` `r384-wip`; the residue (the r383 chain's own multi-line split across blocks) is the documented
status quo (`r332`, no per-block build contract), not a defect.

**Artifacts + metadata (C2).**  Both `optional/` artifacts re-cut onto the **new** default tree (each on its own
branch off the recut tip; all three applies clean — `0100` alone `5f75ff0c4`, `0101` alone `07735b9c7`, cumulative
`513dde306`), `make-patches.sh` (18 official + 1 temporary + both optional), `make-release.sh` →
`release.json` = **`v18-d35dc4d9e-r385`**, base `d35dc4d9e` / base tree `9b25f1aaa`, **tip `7f4b20cca`** (the
`apply-all.sh` product on a throw-away clone, **reproduced twice** — *not* the recut chain's own `aa463c85b`, which
carries the same tree; `AGENTS.md` trap (a)), tree `2026bee3d`, optional trees `5f75ff0c4`/`07735b9c7` and
cumulative `513dde306`.  `validate-set.sh` **green** (fresh tarball, strict apply, both optional artifacts alone
**and** in numeric order, Windows lint, credit register 43 rows / 0 debt, closure 0, system-header closure);
`preserve.py` **PASS**, 0 lost — 261 FA instances / 365 files / 13 CLI options / `#define`s **154 → 158** (+4,
D101's slot defines) / env names **484 → 485** (+1, `LLAMA_RS_REPLAY`);
`check-rung-file-sets.py` **0 unexplained, 0 lost, 0 shrunk**, 1 decision row (hop 1's `llama-quant.cpp`
retirement) and **5 new** (this hop's own additions, the expected reading inside a hop).

**H0.**  The `all` build (`~/bin/build-llama-rocm`) is green from the applied set.  **No gate is owed or re-run**:
the re-cut changed no tree content, so the ladder established on `T` at `A079` still describes it (same-seed text
identical pre/post merge `50f9531775ec`; `GATED_DELTA_NET` 111/111 + `GATED_DELTA_NET_CACHE_FUSION` OK;
`gate-spec-gdn-split.sh`, `gate-ckpt-reuse.sh`, `gate-prefill-logits.sh` KLD 0.000000, `check-gpu-faults.sh` — all
PASS).  This hop's claim is "the set reproduces `T` exactly at the new base", and that is what was measured.
`patches/README.md` was updated where a block's content moved (`0000`, `0005`, `0007`, `0012` notes + the size
headers).

**Where it goes next.**  `carry` was re-pointed at `recut` (same tree, new ancestry), so **Phase A resumes at
`A080`** (`38b9cad71` *quantize : make local const static for MSVC*).  The next decision stop is **D103 (ord 135,
`62d6c8cb3` *ggml: allow input async copies*), still `OPEN`** — probe, abort, characterise and ask; D102's
port-to-replay stays out of scope (`TODO` #401) and **no hop may flip `rs_replay`'s default**.

---

## 261130.012 (no release) — hop 2 Phase A closes: D102 decided as the union, `A079` (upstream's GDN replay) resolved with the delivery's snapshot engine kept live, and the port filed as its own campaign (`TODO` #401)

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `DECISIONS.md` **D102** (decided, and what
landed), `LEDGER.md` `A079` + "what the union cost", `TODO.md` **#401**, `DIAGNOSTIC.md` §35.  **No `patches/` or
`release.json` change**: Phase A only, so no revision is taken (D110).

**The decision (the maintainer, 2026-11-30).**  Option 1: union, both engines compiled; **the delivery keeps its
snapshot rollback as the live path** (`rs_replay` off by default), upstream's replay sits behind a new **A/B arm**
`LLAMA_RS_REPLAY=1`, and **porting the delivery onto replay is out of scope for this re-base** — its own campaign,
`TODO` #401, because replay is the cleaner mechanism but its side effects on the delivery's MTP/draft rollback,
chunked prefill, `n_rs_batch` and extra-state snapshots are unmeasured.

**What the union cost.**  20 conflicted files, every one a union (detail in the ledger): the op grows one
`_impl` with **both** public wrappers and `n_rs_batch` moves to **op param [3]** (upstream took [1] = `n_pend`,
[2] = `keep`); `rs_replay` is appended beside `n_rs_batch` through `cparams`, five memory-context constructors and
four call sites; `llama-graph`'s rs input carries the delivery's `s_copy_extra` **and** upstream's
`rep_n`/`rep_cols`; `delta-net-base.cpp` branches to upstream's `build_recurrent_attn_replay()` and keeps the
delivery's snapshot body verbatim otherwise; the CUDA GDN kernel keeps its `beta_sigmoid`/`s_ids`/`s_row_stride`
arms beside `gdn_replay_args`, skips the chunked path for a replay op and runs the full
`KDA x keep_rs x replay` launch matrix; upstream's 41-line replay input-cpy capture is ported into the TU that
block 10 moved it to.  **Two auto-merge defects were caught and fixed** (`INVARIANTS.md` T-3 class): the GDN test
classes had silently lost `K`/`op_desc`/`run_whole_graph`/`max_nmse_err` — which then bound a `bool` to `K` and
aborted in `ggml_gated_delta_net_impl` — and the fused-cache `in_dst` fields would have been dead.

**The evidence.**  Same-seed greedy text is **byte-identical pre-merge vs post-merge** on a GDN + `draft-mtp`
2-GPU shape (`50f9531775ec` both, `rs_replay` off) — that is the proof the re-base preserved the delivery's
behaviour.  `test-backend-ops -o GATED_DELTA_NET` **111/111** and `-o GATED_DELTA_NET_CACHE_FUSION` OK (both
engines' cases), `gate-spec-gdn-split.sh` **PASS** (one 16-token prefill tail for all four speculator sets while
`n_rs_batch` reads 0/5/16/65, text identical, the n-gram arm non-vacuous at 53.33 vs 16.00), `gate-ckpt-reuse.sh`
**PASS**, `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %**, H0 arms `b065f37593b3` /
`4ac3a523160f`, `check-gpu-faults.sh` clean.  The replay arm is **non-vacuous**: `LLAMA_RS_REPLAY=1` at `-lv 4`
prints `rs_replay = true` and `rs_seq replay` from the memory module.

**Next:** `B2`/`C2` — the re-cut at `P` = `d35dc4d9e` with `carry`'s tree as the oracle, then `release.json`
=`r385` and the two `optional/` artifacts re-cut again (settled policy).  `COLD-START.md` carries the recipe and
the expected per-block attribution.

---

## 261130.010 (no release) — hop 2: A074-A078 carried (4 clean, 1 union port) and the ladder stops at A079, where upstream replaces the GDN rollback engine

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `LEDGER.md` hop-2 rows, `DECISIONS.md`
**D102** (the stop, now characterised).  Nothing in `patches/`/`release.json` changed: a carry hop that stops
before `B`/`C` is not a re-cut (D110).

**Carried.**  `A074`-`A077` merged clean (`ab789a246` metal concat rows, `51831d47d` metal NVFP4, `8355b8862` the
ui theme removal, `fd24ee26a` the opencl Adreno library).  `A078` (`c212d25ad`, *preserve a prompt-cache entry until
restores succeed*) is a **union port** in `tools/server/server-slot-sched.cpp`: upstream stops releasing the cache
entry's state inside `load()` because a failed restore must leave the entry usable, while the delivery's
spare-buffer pool released it there too — so upstream's `const auto &` and its no-mid-`load()`-release rule are
kept, and the delivery's `recycle()` pair moves to where the entry itself leaves the cache (beside
`states.erase()`), the shape every other erase site in that TU already has.  `llama-cli`, `llama-bench` and
`test-backend-ops` build at `A078`.

**Stopped at `A079`** = `d35dc4d9e` (*GDN: use replay instead of rollback*, 52 files, 34 of them shared with the
delivery).  The merge was probed and **aborted cleanly** (`carry` = `7edb54fa2` = `A078`, nothing staged): 20
conflicted files, 44 hunks.  `D102` now carries the characterisation — 15 of the 20 files are pure signature
threading (`n_rs_batch` and `rs_replay` are the *same slot* in a chain the delivery added one member to, and
upstream only **deprecated** the snapshot entry point, it did not delete the mechanism), upstream's CUDA replay
kernel preamble auto-merged clean so the kernel side is a dispatch matrix, and four places need reasoning rather
than pattern-matching (`delta-net-base.cpp`'s graph choice, `llama-graph`'s `s_copy_extra` vs the rep buffers,
the cell move's `rs_max`, and a 1854-line `ggml-cuda.cu` region the delivery moved to another TU).  **The ladder
waits on the maintainer's D102 answer; option 1 (union while climbing) is the recommendation and does not delete a
delivery mechanism.**

---

## 261130.008 (no release) — hop 1 B1+C1: the re-cut reproduces the carried tree BYTE-FOR-BYTE on the first pass, and `patches/` is re-cut at `239242322`

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) — `LEDGER.md` rows `B1`/`C1` (the stops and
each resolution), `DECISIONS.md` D110 (the hop's identity) and the B1 findings, `INVARIANTS.md` `r384-wip` (the
attribution rule).  **No tag, no push, no image: a hop is not a release.**

**What landed.**  `rebase-261130/recut` applies the 19 blocks in order on `P` = `239242322` and its tree is
`ebe249334…` — **identical to `rebase-261130/carry`'s tree `T`**, so the patch set now reproduces the delivered
tree exactly at the new base.  `check-block-closure.py` **0**; every block's diffstat is within 4 lines of the old
chain's, and no block applied as an empty commit.

**What it cost.**  17 conflicted files across 8 of the 19 blocks — and **every resolution was a union or a D101
renumber, never a choice**: `ggml-rpc.h`/`tests/CMakeLists.txt` taken whole/union; `ggml.h`/`ggml.c`/`ops.cpp`/
`mmvq.cu`/`the six 0012 files`/`server-context.cpp`/`ggml-backend-meta.cpp` resolved as "`T` with the **later**
blocks' deltas reversed out", which is what makes the attribution mechanical instead of a judgement call (the
method and the four facts are in `INVARIANTS.md` `r384-wip`).

**Three pieces of content existed in no patch at all** — they arrived on `carry` as merge resolutions — and each
was re-homed into the block that owns its region: D101's `src[]` slot policy plus `GGML_MAX_SRC` **12** and
`GGML_OP_COUNT` **110** / RPC patch **12** (block `0000`), upstream's `MMVQ_PARAMETERS_RDNA1` row in the
delivery's own table (block `0003`, upstream `e3c3f666a`, `TRAPS.md` T-1), and the D101 named-slot readers in
`fattn-common.cuh`/`fattn.cu` (block `0004`).  Two of the three were done with `git rebase -i` on the 19-commit
chain, never by editing a patch.

**Artifacts.**  `make-patches.sh` (19 default + both optional artifacts re-cut onto the new tree),
`make-release.sh` → `release.json` = `v18-239242322-r384`, base tree `f0a11c5cf`, **tip `8cf9a98df`** (the
`apply-all.sh` product on a clean checkout at `.base`, reproduced twice — *not* the working chain's `ef88d187c`,
which carries the same tree but a re-cut's wall-clock committer dates), tree
`ebe249334…`, optional trees `33e392754`/`e2bfcdc3c` and cumulative `913c51773`; `validate-set.sh` **green**
(fresh tarball, strict apply, 2 optional artifacts alone **and** in numeric order, Windows lint, credit, closure);
`preserve.py` **PASS** — 261 FA instances / 365 files / 13 options / **158** `#define`s / 484 env names, **0
lost** (+4: the D101 slot defines); `check-rung-file-sets.py` **0 unexplained** with **one** decision row — the
`src/llama-quant.cpp` block-`0012` delta shrank 6 → 2 lines because upstream's `layer_info` reflow (A072) absorbed
the delivery's `name` → `name_l` shadowing fix (`tname`), which is a retirement, not a loss.

**H0.**  The `all` build is green from the applied set; same-seed greedy text is clean on the dense 4B
(`HIP_VISIBLE_DEVICES=0`, sha `b065f37593b3`) and the MoE 35B-A3B (`0,1`, `-sm tensor`, sha `4ac3a523160f`);
`check-gpu-faults.sh` clean.  No gate is owed: the tree is `T` byte-for-byte, so the ladder established at `A073`
(FA matrix 7581/7581, derived arm 34/34, KLD 0.000000) still describes it, and this hop's claim — "the set
reproduces `T` exactly" — is what was measured.

**Where it goes next.**  `carry` was re-pointed at `recut` (same tree, new ancestry), so **Phase A resumes at ord
`A074`**; the next expected decision stop is ord `079` (D102, GDN replay vs the delivery's snapshot rollback,
still `OPEN` — read it before that merge).  **Settled by the maintainer (2026-11-30), recorded as D110:** the delivery revision **advances per hop**
(`r384` at hop 1, `r385` at hop 2, …) — `release.json` is rewritten at each hop, so its base component and its
revision move together; nothing is tagged until `H2`.  Also confirmed as policy: **`optional/0100`+`0101` are
re-cut at every hop**, because `validate-set.sh` check 8 applies them strictly on the default tree.

---

## 261130.004 (no release) — hop 1 of the re-base: A001-A072 carried (10 hand ports, 0 delivery names lost) and the ladder stopped at the first structural conflict, A073

Campaign: [`wip/upstream-rebase-261130/`](wip/upstream-rebase-261130/) (`LEDGER.md` has the 72 rows and the
checkpoints, `DECISIONS.md` D101 the stop).  Nothing in `patches/`/`release.json` changed and no release is cut: a
carry hop is not a release.

**What was carried.**  72 upstream commits merged into `rebase-261130/carry` (`f584ff670` → `c9d368c26`, ord
`A001`-`A072` of [`CONFLICT-MAP.tsv`](wip/upstream-rebase-261130/CONFLICT-MAP.tsv)), one at a time.  **62 were
clean; 10 needed a hand resolution and every one of them is a union** — the archetype (T-1: upstream's RDNA1 MMVQ
row added to the delivery's own moved table in `mmvq.cuh`, not upstream's table), the Lightning Indexer gate
*kept* against upstream's removal of it, `build_attn_inp_kq_mask` taking upstream's `force_f16` as an appended
parameter beside the delivery's `allow_derived`, the GDN test's `g_min` made the default of upstream's per-case
knob, `absorb_muls()` taking the delivery's `PER_DEVICE` arm, the server's prompt cap as
`min(n_batch_fill, n_batch_max)`, `SIGMOID_BACK` appended with `GGML_OP_COUNT` 110 / RPC patch version 11,
`sched_copy_experts` keeping the delivery's moe_cache-only body, the GDN snapshot-slot view beside the delivery's
`n_rs_batch`, and one test-registration union.  Nothing was dropped: `preserve.py` reads **PASS** (261 FA
instances / 365 files / 13 options / 154 `#define`s / 484 env names, **0 lost**), and a new per-merge line-level
check — *a carry merge may only drop lines upstream itself dropped* — reads **72/72 clean**.  `llama-cli` and
`llama-bench` build at A072.

**Where it stopped, and why.**  `A073` = `239242322` (*ggml: compact bias on the existing `FLASH_ATTN_EXT`*) is
the expected structural stop: it collides on the **`src[]` slot table** of the op the delivery re-implemented —
the delivery's derived kq mask owns `src[6..8]` and upstream's indexed bias wants `src[6..7]` (`op_params[5]` and
`src[9..10]` are free).  The commit was probed and **aborted** (nothing staged, `carry` back at `A072`), and the
finding is written up in `DECISIONS.md` D101: 3 of its 4 conflicted files are pure unions, and **upstream's own
HIP path declines the fused kernel for a bias-carrying node** (`has_indexed_bias → BEST_FATTN_KERNEL_NONE`) with
only the CPU implementing the bias — so the union is a **slot relocation (~8 files, no kernel signature, no
instance change)**, *not* the 261-instance rework D101 option 1 assumed.  **D101 is OPEN and the ladder waits on
the maintainer's A or B answer.**

**Two findings owed, neither blocking:** `87f816e87` (A071) brings upstream's opt-in `LLAMA_MOE_AMAX_SKIP` /
`prec_src1 = BF16` policy into the tree, which no `ENVIRONMENT.md`/`DIAGNOSTIC.md` section catalogues yet (owed at
the re-cut, and it belongs with D105 at ord 183); and after `e412c6f46` (A009) the delivery's `cparams.fused_lid`
is read at three sites but can no longer be set false anywhere, so that arm is unreachable (no defect, an
instrument gone inert).

---

## 261130.003 (no release) — the re-base campaign is set up: the maintainer's PING-PONG ladder, a mechanically-guarded direction rule, and the collision surface measured

The maintainer asked for a new `wip/` campaign **before** any climbing, using the procedure from their brief and
**not** the abandoned campaign's method: carry upstream commits into the pristine delivery tree one at a time, and
re-cut the block set only where a *structural* conflict forces a re-decision.  Nothing is applied, built or
committed to `patches/` by this entry; no release is cut.

**The failure being designed out.**  The first re-base attempt kept re-expressing the delivery's mechanisms in
upstream's idiom until upstream's code stood where the delivery's had been.  One such "cleaner" substitution (the
FA row-list loader, `INVARIANTS.md` r383) cost up to **8×** on attention-heavy prefill while every text hash, the
FA op matrix, the prefill-KLD gate and the whole gate ladder stayed **green**.  So the campaign's direction rule is
not advice, it is an instrument: `wip/upstream-rebase-261130/preserve.py` extracts the delivery's owned names from
`git diff <upstream> <carry>` and **fails the hop** if one disappears — **484 env vars, 365 added files, 154
`#define`s, 13 CLI options, 261 FA quant instances** at the start.  Negative-controlled the same day (a deleted
`mmvq-rdna.cuh` is reported as 3 losses, exit 1), because a check that cannot fail is not a check.

**Scope, measured (`wip/upstream-rebase-261130/scope.sh`, ~5 min, read-only):**

| | |
|---|---|
| old base → new snapshot | `919794500` → **`81a22ceb7`** (2026-11-30; 269 commits, 1 285 files, +124 502/−44 349) |
| delivery files / upstream files / **shared** | 587 / 1 285 / **146** |
| **upstream commits that collide** | **148 of 269** (121 are clean merges; 25 of the shared files are generated FA instances) |
| structural hot spots | **9** — FA bias ×3 (`239242322`+`2a335259c`+`aa631e031`), GDN replay (`d35dc4d9e`), input async copies (`62d6c8cb3`), the FA data-loading refactor (`94a1e4b72`), BF16 `src1` (`09c141064`), fp8/nvfp4 scales (`a38695013`, 42 files), HIP ddp sum (`ec3dac264`), `0300`'s split rule |
| expectation | **6-9 hops**, not 148 and not 1 |

The per-block surface is `BLOCK-SURFACE.tsv` (widest: `0012` 68 shared files, `0007` 40, `0016` 39, `0000` 38;
`0002` **0**, because upstream's ddp sum-reduction is not the all-reduce seam the delivery replaces).

**State left behind in `~/llama.cpp`** — nothing half-resolved, nothing built:

| ref | value | role |
|---|---|---|
| `master` | **`81a22ceb7`** (ff'd from `db1165480`; the maintainer's snapshot) | pristine upstream, never carries delivery code |
| `rebase-261130/carry` | `f584ff670`, tree **`585cce84e` == `release.json.tree`** | the delivery tree the ladder carries; the tree oracle |
| `rebase-261130/recut` | *not created yet* | created at the first structural stop (expected at ord **073**) |

A smoke probe of the mechanics was run and reverted: upstream #1 (``b2e659ec2``) merges **clean**; #2
(``e3c3f666a``, the RDNA1 MMVQ parameter table) conflicts in **one file** (`mmvq.cu`) and is the campaign's
archetype port — upstream adds an enum value and a table the delivery replaced with `mmvq-rdna.cuh`, so the
resolution is **add upstream's RDNA1 row to the delivery's table**, never "take upstream's table".

**Findings, reported before any commit that depends on them:**

1. **Nine decision points are `OPEN`** (`DECISIONS.md` D101-D109).  The ladder stops at whichever it reaches first;
none is answerable from a gate, and D108 (`0300`'s disposition) is a **block-structure** decision, not a hop's.
2. **`wip/patch-restructure/README.md` still reads "IN PROGRESS — T4 is the next task"** and its `CAMPAIGNS.md`
row agrees, but the restructure **shipped** as r383 (`AGENTS.md` cites its approved layer map, `check-block-closure.py`
reads **0**, `patches/README.md` carries the layer sections).  Its status banner is stale; **not corrected here**
— it is another campaign's charter and the correction is the maintainer's call (archive it, or re-banner it).
3. **`wip/upstream-rebase-261129/` is 22 commits stale as evidence.**  It laddered at `db1165480`; the snapshot is
`81a22ceb7`.  Three of those 22 are real collisions (`aa631e031` alone is 23 files).  Its rung numbers are therefore
not a valid comparison — it is cited for its **traps** only (`TRAPS.md` T-42).
4. **`~/llama.cpp` carries 20+ stale exploratory branches** (`opt-*`, `r362-chain`, `cum377`, `promote-*`, …).  Not
touched; they do not interfere with the ladder, but a session that lists branches will see them.

**The campaign's own docs:** `README.md` (the directive in substance, direction rule, structural-stop definition, done
criteria), `PROCEDURE.md` (three conflict questions, hop loop, re-cut recipe + tree oracle, validation tiers
H0/H1/H2, recovery), `SCOPE.md`, `CONFLICT-MAP.tsv`, `BLOCK-SURFACE.tsv`, `scope.sh`, `preserve.py`, `TRAPS.md`,
`DECISIONS.md`, `LEDGER.md`, `COLD-START.md`.  `wip/CAMPAIGNS.md` updated; both earlier re-base campaigns are marked
**superseded as a procedure** and kept for their directives and their traps.

## 261130.002 (r383) — r383 IS LIVE: the delivery repo, the tag and the GitHub Release are published, and the fork's `rdna-boosts` is refreshed to `.tip`

The maintainer's go-ahead ("we're good to go live with r383").  Every publish step in `AGENTS.md`'s Pushing policy,
in order, with what each one proved:

| step | result |
|---|---|
| `git push origin main` | `db1aedad..ca4796c0` (45 commits — the whole campaign) to `github.com:stew675/llama-cpp-rdna-boosts`; the `main` **Validate delivery set** run: **success** |
| `git push origin v18-919794500-r383` | new tag; **Validate delivery set** on the tag: **success** (1 m 4 s); **Release patch set**: **success** (15 s) |
| GitHub Release assets | `patches.tar.gz` (2 403 830 B), `rdna-boosts-all.patch` (7 325 295 B), `release.json` (3 606 B), `SHA256SUMS` (3 013 B) — all uploaded |
| `scripts/fork-refresh.sh --gates --push` | re-cut from `919794500`, applied tree **`585cce84…`** == `release.json.tree`, `check-shlib-symbols` green, `gate-prefill-logits.sh` **0.000000 / 100.000 %**, then `force-with-lease` **`a3ca9de0a…f584ff670`** to `git@github.com:stew675/llama.cpp.git` |
| the `.tip` contract | `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` → **`f584ff670…`** == `release.json.tip` |
| container images | **OWED — the worker has not run yet.** `scripts/build-containers.sh --verify-only` reads **8 missing, 15/23 present**: the moving `rocm-*` tags still carry r382 and every `*-v18-919794500-r383` tag is `manifest unknown`. The off-host watcher (`cron` every 10 min on `radiance`, `~/.cache/rdna-containers/watch.log`) last polled at **07:00** with "up to date (r382)"; the tag landed at **07:06**, so the next poll starts the build. Re-run `--verify-only` after it reports, and do **not** infer publication from the worker's exit status (issue #364) |

**MTP adaptive Protocol A: RUN, and PASS on every rule** (asked by the maintainer afterwards — the first version of
this entry said it was skipped, which read as a defect; nothing was broken and `Qwen3.8-27B-UD-Q4_K_XL` was never
removed).  Canonical `benchmarks/mtp-adaptive-methodology.md` §Protocol A command, `--predict 3000`, seed 42, temp 0,
1 GPU `-sm layer`, bf16 KV, `ROCBLAS_USE_HIPBLASLT=0`; r383 = `~/llama.cpp/build-rocm/bin/llama-cli` (`f584ff670`),
r382 = `~/llama-r382-ref/build-rocm/bin-r382-ref/llama-cli`:

| rule | measured |
|---|---|
| 0 length | `--predict 3000` (floor 2 000) ✓ |
| 1 acceptance (`-lv 4`) | **draft acceptance 0.52801** (1 838 accepted / 3 481 generated), `acc per pos = (0.721, 0.506, 0.357)` — pos-1 0.721 ≫ 0.45 ✓ (a collapse to 0.0 would be verify/logit divergence) |
| 2 MTP must not lose to plain | **`draft-mtp` 53.4 t/s vs `none` 31.0 t/s = 1.72×**, same prompt/prompt-t/s (1 212 vs 1 275) ✓ |
| 3 same-seed determinism vs the previous release | `12331 chars sha=eace21fc3399` on **both** builds, both spec types ✓ |
| 4 purity `none == draft-mtp` (n_max <= 7) | **byte-identical**: the same `12331 chars sha=eace21fc3399` in all four arms (r382 none / r382 draft-mtp / r383 none / r383 draft-mtp) ✓ |

Logs: `~/.cache/rdna-boosts/t7/mtp/` (`A1-none-lv4.log`, `A2-draft-lv4.log`, `r38{2,3}-text-{none,draft-mtp}.log`).

**One honest note on the rest of the ledger.**  The re-cut's `--gates` ran the shared-library symbol check and the
prefill-logit KLD point; the ladder's heavier gates (`gate-host-pool.sh`, `gate-kv-residency.sh`,
`gate-park-idle-slots.sh`, `gate-host-read-transport.sh`) were run on **this exact tree** at 261129.035 (59/59,
PASS/PASS, PASS, 30/30) and the re-cut moved no byte of it, so they are cited, not re-run.

## 261130.001 (r383) — the user-level check: `~/llama.cpp` is a consumer's r383 checkout and its `build-rocm` serves; the parked re-base ladder is deleted

The maintainer asked to see the delivery the way a consumer does: `~/llama.cpp` at the reference base with the r383
set applied, built with `~/bin/build-llama-rocm`, and `build-rocm/bin/llama-server` present for their own server
checks.  Done, and it reproduces the record exactly:

| step | result |
|---|---|
| checkout | `919794500`, base tree `91694166…` ✓ |
| apply | `scripts/apply-all.sh .` → all 19 strict, **tip `f584ff670`**, **tree `585cce84…`** — both `release.json`'s |
| build | `UI=1 ~/bin/build-llama-rocm clean` → **exit 0**, 940 MB build tree, 317 CXX objects (see the FOLLOW-UP below: the first attempt omitted `UI=1`) |
| stamp | `llama-server --version` → `build 12616, commit f584ff670` (the r383 tip) |
| server | starts, `GET /health` → `{"status":"ok"}` in 3 s, `POST /completion` → **HTTP 200** |
| cli arm | 4B 1-GPU `-sm layer`, no `-lv` → **`100 chars sha=1c5d32ac537d`** (the r382 reference hash) |

**FOLLOW-UP (same session) — the web UI: `UI=1` is mandatory for THIS box's build, and a missing UI is not a delivery
defect.**  The first build used the script's default (`UI=0`: `LLAMA_USE_PREBUILT_UI=OFF`, `LLAMA_BUILD_UI=OFF` — no
embedded UI, chosen so every gate build is network-free and 13.5 MB lighter), so the maintainer's Flash-Next `runme`
(the server on `:8133`, browsed at `/`) answered **`{"error":{"message":"File Not Found","type":"not_found_error"}}`
(HTTP 404)** on `/` while `/health`, `/props`, `/v1/models` were all 200.  Diagnosed from the cache variable and
reproduced on a spare port; nothing in the patch set is involved.  Rebuilt in place with **`UI=1`**
(`LLAMA_USE_PREBUILT_UI=ON`, the prebuilt bundle fetched from `ggml-org/llama-ui` at `b12616`): `GET /` now returns
**200 `text/html`**, the gzip static bundle (13 700 B → 1 514 B), and `curl` without `Accept-Encoding: gzip` gets the
server's explanatory **415 "gzip is not supported by this browser"**, which is the UI's own answer, not an error.
The inference side is untouched (`--version` still `build 12616, commit f584ff670`), so no gate number moves.

**Seven real warnings, all pre-existing delivery nits** (not regressions; fixing any changes the tree, so they are
owed to a future block amendment, not this release): 4 × `duplicate 'static' declaration specifier` at
`ggml/src/ggml-cuda/fusion-predicates.cuh:16`, 1 × `-Wreorder-ctor` at `tests/test-backend-ops.cpp:9500`
(`mask_hole` initialised after `mask_heads`), 2 × unused `const GiB` in `src/llama-expert-gtt.cpp:31` and
`src/llama-expert-tier.cpp:36`.  The 9 712 `loop not unrolled` lines are a ROCm warning class, not our code.

**The parked re-base ladder was found wedged and is now DELETED (the maintainer's instruction: "utterly broken, and
I do not want it to interfere with the rebase that will occur later today based upon the restructured patch set").**
`~/llama.cpp` was on `rebase-r383` (`7a4213350`) with 77 index/worktree entries — 10 of them **unmerged** conflicting
paths — an **empty `.git/MERGE_HEAD`** and a cherry-pick in progress: a conflict resolution abandoned mid-flight.
The exact bytes of all 77 paths and the full git bookkeeping were captured to a salvage directory first
(`~/.cache/rdna-boosts/salvage/rebase-r383-conflict-*`, 8.6 MB of sources) so that nothing was lost before I touched
the tree; once the maintainer confirmed the ladder was worthless, that salvage was **removed too**, together with the
branches: `rebase-r383` (`7a4213350`) and `wip-r05-port` (`cc2536fc4`) are gone, five dead
`/tmp` worktree registrations pruned, and no `MERGE_HEAD`/`CHERRY_PICK_HEAD`/`rebase-*` state remains.  What is left
in that checkout is the consumer state above (branch `rdna-boosts` at `f584ff670`) and `master` (upstream
`db1165480`); the historical `opt*`/`recut*`/`promote*` branches and the `~/llama-pristine-r383`,
`~/llama-optional-r382`, `~/llama-scratch` and `~/pr362-scratch` worktrees were **not** touched (they are other
campaigns' references, and the rebase can ignore them).

Two records updated with it: this entry, and `wip/upstream-rebase-261129/PARKED.md` (its ladder's branches no longer
exist, which is what makes the restructured set the only starting point for the rebase).

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |

**Follow-up the same day (261128.002, docs/CI).**  The release note's block range was hardcoded `0000-0015` in
`.github/workflows/release.yml` and had been wrong since r356 (blocks `0016`/`0017` shipped while every release note
said otherwise); it is DERIVED from `n_blocks` now, and this tag's published body was corrected by hand to
`0000-0017`.  Found while reading the r375 release page.

**And one wording nit in r375's own code comment, for the next cut** (not worth a revision on its own):
`ggml-backend.cpp`'s measured-rule note says "a ratio near 1 on RDMA-class links and on the x8 box, against ~9 on
the reporter's PCIe 3.0 x16 box".  "RDMA-class" is the wrong term for a PCIe link and the ~9 is INFERRED from his
gather being 38 % faster, not measured; the honest form is "a ratio near 1 on our PCIe5 links ... against a value
well above 2 (his gather wins by 38 %, so the fill must move several times what it reads)".  `INVARIANTS.md` and
`ENVIRONMENT.md` already say it that way.
