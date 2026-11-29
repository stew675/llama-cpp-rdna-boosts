# Critical decision points — 2026-11-29 re-base

Every entry is a place where **upstream now implements, or is refactoring, something the delivery owns**.  The
policy is `AGENTS.md` → *Report findings before shipping*: the delivery's code is never dropped because
upstream's "looked newer".  A rung that reaches an `OPEN` entry **stops and asks**.

- **A — subsumption.**  Upstream landed a feature the delivery also ships.  Dropping ours is a code deletion
  and needs the maintainer's word, even when the answer is obvious.
- **B — structural collision.**  Upstream refactored the surface a feature sits on.  Resolving it in-rung is
  the ladder's job; it becomes a decision only if the refactor leaves the feature no home (or a better one).

Entry numbers are **campaign-local** (`D1`…).  Status: `OPEN` = waiting on the maintainer · `DECIDED` =
answered · `MERGE` = resolved inside the rung (recorded in `RUNGS.md`, not a question).

---

## D4 — upstream's GDN replay replaces the snapshot rollback block 03 bounds  ·  **DECIDED 2026-11-29: keep the union; the final A/B decides**

**Claim.**  Block 03's chunked GDN prefill carries a K-snapshot rollback: `ggml_gated_delta_net(ctx, ..., K,
n_rs_batch)` writes up to K per-token state snapshots, and the chunked kernel may skip them when the batch is
above `n_rs_batch` (a batch that long is never a rollback target).  Upstream `d35dc4d9e` (*GDN: use replay
instead of rollback*, 2026-11-27, 52 files) **removed the snapshot model for delta-net**: the op now takes the
previous ubatch's pending inputs and replays them, `ggml_gated_delta_net_ext(..., keep)` is K == 1, the K form
is deprecated, and `llama-context.cpp` turns `rs_replay` on automatically for every delta-net/KDA arch when
`n_rs_seq > 0`.

**Evidence (measured on the R03 build, `-lv 4`).**

| item | value |
|---|---|
| Qwen3.5-4B, `--spec-type draft-mtp` | `n_rs_seq=3`, **`rs_replay=true`**, `n_rs_batch=4` |
| where replay is chosen | `llama-context.cpp`: `cparams.rs_replay = n_rs_seq > 0 && arch in {QWEN35, QWEN35MOE, QWEN4EXP, CLOVER_MOE, KIMI_K3, KIMI_K31, GLM5_NEXT, BAILINGMOE3, RAON1_MINI}` |
| where the delivery's snapshot path is chosen | `build_recurrent_attn`'s `keep = n_rs_seq > 0` branch, **only after** the `rs_replay` early return |
| consequence | the delivery's K-snapshot path is a **fallback** and `n_rs_batch` is inert under replay (K == 1, no snapshots to skip) |
| the chunked kernel | **unaffected** — it dispatches on `K == 1`, prefill > 16 for both modes (`RUNGS.md` §R03.3) |

**Options.**

1. **Adopt upstream's replay and retire the delivery's snapshot rollback** (recommended).  Delete the
   `n_rs_batch` plumbing (`ggml.h`, `ggml.c` op param 3, `delta-net-base.cpp`'s K branch, the cparams field and
   the ctor parameter), keep block 03's **chunked kernels** and their dispatch, and drop the now-unreachable
   `if (!keep)`/K-snapshot branch in `build_recurrent_attn`.  The delivery keeps the win it actually ships
   (chunked GDN prefill) on upstream's state model, and the ladder stops carrying a second rollback engine.
2. Keep both as unioned at R03.  Cost: a second rollback model, `n_rs_batch` in the public-ish API, and a
   fallback path that no supported arch reaches — but no code is deleted and the decision can wait.
3. Keep ours as primary (force `rs_replay=false` for the delivery's arches).  Rejected on sight: it would
   undo an upstream correctness/design change to preserve a mechanism upstream deliberately replaced, and the
   replay model uses **one** state plane (less memory) instead of K+1.

**DECISION (maintainer, 2026-11-29, amended the same day): option 2 for now — keep the union exactly as R03
landed it.**  The snapshot path stays in the tree through the climb.  At the **final rung**, run the A/B
(replay vs the snapshot fallback on the delivery's own MTP/rollback shapes, plus the chunked-prefill arms) and
apply this rule **verbatim**:

- **snapshot wins** -> **keep the union** (both paths compiled) and **make the snapshot the default** — i.e. the
  delivery's own `rs_replay` selection must prefer the snapshot path for the shapes the A/B covers (upstream's
  auto-selection is what currently makes replay win by default), with replay still reachable.
- **replay wins** -> **drop the snapshot path from the code entirely, zero tombstones** (no `#if 0`, no
  "removed" comments, no stub hooks) — the `n_rs_batch` plumbing, the K-snapshot branch and the now-unused
  cparams/ctor/op-param surface all go.

Record the A/B and the verdict in `RUNGS.md` (§R18) and `WORKLOG.md`; if snapshot wins, the default flip is part
of the same change (block 03's amendment), not a follow-up.  Nothing in this entry asks to drop code now.

**Open question for option 1:** do `gate-spec-*`/`gate-kv-*` arms still non-vacuously reach a *rollback* (they
must, via replay), and does `n_rs_batch`'s meaning move to upstream's `rs_max`?  A short gate sweep is owed
before the final cut either way.

---

## D1 — upstream parameterises the tile/mma FA instances by K/V type  ·  **DONE 2026-11-29 (R04): re-port on upstream's loader; the native bf16 math path measured and not carried**

`94a1e4b72` (*CUDA: refactor & deduplicate FA data loading*, 75 files) makes the tile and mma template
instances K/V-typed (`fattn-tile-instance-<tk>-<tv>-dkq..-dv..`) and instantiates **only `f16-f16`**
(`generate_cu_files.py`: `TYPES_KV_TILE_MMA = ["GGML_TYPE_F16"]`); the vec kernel keeps its pre-existing full
type matrix (bf16 vec predates the base).  The delivery's block 04 adds a **native-BF16 tile/MMA** path and
block 05 a **native quantized K/V tile** path.  It is **not subsumed**: upstream built the mechanism but
implements only F16.

The collision is that the mechanism is new and the delivery's loaders are the old hand-rolled ones:

| upstream | delivery |
|---|---|
| `flash_attn_load_tile_impl<..., T_src, T_dst>` (`fattn-common.cuh:705-936`), specialisations `(half2, half2)` and `(half2, float)` only | `flash_attn_tile_load_tile` overloads: half2, BF16→F16 converting, quantized (block 05) |
| `ggml_cuda_fattn_kv_dtype<type>()` (`fattn-common.cuh:941`) — **only the F16 arm** | `type_KV` switch in the tile kernel |
| `flash_attn_tile_iter_KQ` / `flash_attn_tile_iter` templated on `T_vec_dot, T_K, T_V` | single `type_KV` parameter |
| tile/mma instances `{tk}-{tv}`; F16 only | `DECL_FATTN_TILE_CASE(DKQ, DV)` |

**Recommended resolution (MERGE, no delivery feature dropped):** extend `ggml_cuda_fattn_kv_dtype` and add the
`flash_attn_load_tile_impl` specialisations for BF16 and block 05's quantized K/V; make the 2-byte bf16
`T_vec_dot` follow the `half2` stride/branch logic; re-express the delivery's tile kernel as `type_K`/`type_V`
instances and add the `bf16-bf16` (and quantized) rows to `generate_cu_files.py`.  Keep upstream's
`indexed_bias` and `use_kv_rows` parameters — the delivery's old kernel has neither, so taking "ours" would
delete two upstream features.

**DECISION (maintainer, 2026-11-29): confirm the re-port.**  It landed at R04 (`511b7a360`): the BF16 tile is
now a `bf16-bf16` instance on upstream's `flash_attn_load_tile_impl` plus two loader specialisations, the
launcher's hardcoded `need_f16` is type-derived, and upstream's new fused `rms_norm_mul_rope` got a BF16
destination arm.  The delivery's native `v_dot2_f32_bf16` math variant of the tile kernel is **carried too**
(`D1a`): with `T_vec_dot = nv_bfloat162` the KQ and PV phases keep BF16 registers and use the BF16 dot2
instruction, so the cache's 8-bit exponent is never narrowed to F16.

## D1a — the native-BF16 math variant of the tile kernel  ·  **DECIDED 2026-11-29 and LANDED at R04: BF16 arithmetic is a correctness requirement**

The delivery's block-04 tile kernel kept K/Q in BF16 and used `v_dot2_f32_bf16` for both phases (with
`v_perm_b32` row pairing, `T_KQ = nv_bfloat16`, a bf16 KQ conversion for the PV phase).  R04 re-expresses BF16
KV as `T_K/T_V = nv_bfloat162` + a `(bf16, half2)` converting loader, so the arithmetic runs in the existing
**F16** path (bf16 loads, f16 multiply, f32 accumulate) — i.e. "BF16 K/V read natively, F16 math".

Measured (Qwen3.5-4B Q8_0, 1 GPU, `-r 3`, pp2048/tg128): R04 BF16 **7564.8 / 92.28** vs R04 F16 **7567.1 /
92.26** — identical within noise.  r382's native BF16 was **7974.2 / 103.04** against its own F16 **8075.1 /
104.41**, i.e. ~1 % *slower*.  One shape only; the arithmetic path is not bit-identical to r382's native path
(the coherence text and the bf16 op matrix match/pass, but no bit-identity is claimed).

**The caveat that matters more than the perf:** BF16 has FP32's **8-bit exponent**; F16 has **5** (max 65504,
min normal ~6.1e-5).  Converting BF16 K/V to F16 therefore narrows the cache's dynamic range — a value above
65504 clamps and a very small one denormalises — which the native BF16 path does not do.  The op matrix and the
coherence text do not show it at these magnitudes, but it is a **semantic** difference, not only a speed one.
If "native-BF16 flash attention" in block 04's title means BF16 *arithmetic* (not just a BF16 cache), option 2
is the faithful choice and the perf cost measured so far is ≤ 1 % on one shape.

**Dead-code note:** `ggml_cuda_mad(float &, nv_bfloat162, nv_bfloat162)`, `ggml_cuda_bf16_perm_ll/hh` and
`V_DOT2_F32_BF16_AVAILABLE` in `common.cuh` currently have **no users** in the ladder tree (verified with
`git grep`); the converting path does not need them.  They stay until the maintainer's D1a call: used again if
the native path is ported, removed at the final cut (zero tombstones) if it is not.

**DECISION (maintainer, 2026-11-29): port the native BF16 path (option 2) — LANDED in R04 `511b7a360`.**  The BF16 arithmetic was added
for **correctness** — BF16's 8-bit exponent holds logit/K–V outliers that F16 clamps or denormalises — so the
converting path re-introduces exactly the limitation native BF16 exists to remove.  Matching greedy text and a
passing op matrix at ordinary magnitudes are **not** evidence that the range is safe (the same class as "a
uniform prefill shift is invisible to text").  The perf table above is therefore irrelevant to the choice.

Implementation: make upstream's typed kernel generic over the *math* type as well — `T_vec_dot = nv_bfloat162`
for a BF16/BF16 tile instance — and graft the delivery's BF16 branch bodies (bf16 `K_k`/`Q_k` in the KQ phase,
bf16 KQ conversion + `v_perm_b32` row pairing + `v_dot2_f32_bf16` in the PV phase) into upstream's
`flash_attn_tile_iter_KQ`/`flash_attn_tile_iter`.  It stays **one** FA path (a type instantiation of upstream's
kernel), which is what D1 is for.  The `common.cuh` helpers become live again.  Quantized K/V (block 05)
follows the same pattern at R05.

## D2 — the fusion dispatcher moved out of `ggml-cuda.cu`  ·  **DECIDED 2026-11-29 (maintainer): ONE dispatcher, in upstream's `fusion.cu`**

`b671865c7` (*move the fusion code out of ggml-cuda.cu*, +2460/−2434) puts upstream's fusions in
`fusion.cu`/`fusion.cuh`.  The delivery's dispatcher and fusions live in `ggml-cuda.cu` (block 10 moves them
to `ggml-cuda-try-fuse.cu`).  Structural; the resolution is to follow upstream's file layout (relocate, no
feature change).

**The evidence that decided it (measured at R08 prep, not estimated).**  Neither dispatcher is a superset of
the other.  At the fork point `919794500` there is no `fusion.cu`; the dispatcher is `static int
ggml_cuda_try_fuse` at `ggml-cuda.cu:4469` (~1012-line region), and **both sides independently moved that same
function to a new file** — so this is a 3-way merge with a shared ancestor, not "adopt upstream's".

| | upstream `fusion.cu` | delivery `ggml-cuda-try-fuse.cu` (final: blocks 10+11+12+17) |
|---|---|---|
| size | 2601 lines, 25 functions | **3754 lines, 41 distinct `*_try_fuse` arms** |
| the inherited base: 17 `ggml_cuda_can_fuse` op-sequences | 17/17 | 17/17 (identical set; 0 unique either way) |
| **Q8_1 activation band** (`should_fuse_mul_q8_1`, norm/add_rms/cont_gate/fwht_q8_1) — the width-probe mechanism | **0** | **25** |
| Inkling-2 (short_conv, loop_ctrl, depth_mix, l2_clip, situ) | 5 arms, 608 matcher lines + `inkling2.cu` | **0** |
| GDN gate/beta family + the `cuda_ctx->gdn_norm_pending` state machine | 0 | 8 arms + state |
| L2-norm pair / shexp_down_gate / shexp_gate_sigmoid | 0 (its `l2_clip` is a different op) | 3 |
| ple_conv, cpy_batch, indexer_relu_sum, fwht/fa_had, TQ | 0 | 5 |
| hc family (block 11) | 0 | 4 |
| mul_mat_dual_output / q_pair / row_concat / id_weighted_down | 0 | 4 |
| a fusion **pre-pass** (`cache_blocks_fusion`) | 0 | 1 |
| `should_fuse_mul_mat` (bias union), `mm_weight_scale_fusable`, `mul_mat_q_fusion_matches`, `tensors_overlap`, `can_bcast_to` | 5 | 0 |

Only **8 names collide**: `can_fuse`, `check_fusion_memory_ranges`, `should_fuse_mul_mat_vec_f`,
`should_fuse_rms_norm_mul_rope`, `should_fuse_rope_set_rows`, `topk_moe_fusion`, `topk_moe_group_fusion`,
`try_fuse`.

**Two pre-flight corrections this measurement produced** (HANDOVER-R08 §7.3/§7.4 and the earlier text of this
entry were wrong):

1. **D10's premise is false.**  The delivery's `ggml_cuda_should_fuse_rms_norm_mul_rope` is **not** "the
   pre-MROPE version (NORMAL/NEOX only)" — it already accepts `MROPE`/`IMROPE` behind
   `GGML_CUDA_DISABLE_ROPE_MROPE_FUSE` (and has `GGML_CUDA_DISABLE_RMS_NORM_MUL_ROPE`).  So D10 is not "take
   upstream's superset"; it is a line-level 3-way merge whose real upstream-only items are the `sections[]`
   validation and the ncols<=256 block tuning.
2. **`ggml_cuda_should_fuse_mul_mat_vec_f`: the delivery's is NARROWER, not different** — upstream has since
   added `F8_E4M3` src0, a `BF16` src1 and a `mul_mat_id_rule`.  Taking upstream's predicate without
   confirming the delivery's `mmvf` kernel has those arms is exactly R07's `T_y` trap in predicate form.

**DECISION (maintainer, 2026-11-29, verbatim intent):** *"I would like 1 dispatcher onto which future
upstream updates can be mapped onto, which includes all of our delivery repo's expectations.  I want it to not
break existing functionality or correctness, and I don't want it to introduce any performance regressions."*

So: **`ggml_cuda_try_fuse` lives in `fusion.cu`, and the delivery's arms are re-expressed inside it using
upstream's own idiom** — `static int ggml_cuda_try_fuse_<name>(...)` helpers, one `if (int n = ...) return n;`
line per arm in the dispatcher, matchers built on the shared `ggml_cuda_can_fuse` +
`ggml_cuda_check_fusion_memory_ranges`.  `ggml-cuda-try-fuse.cu`/`.cuh` are **never created** (block 10's
`patches/README.md` row changes to "reconciled into `fusion.cu`").  This is a relocation within blocks, **not**
a new block and not a renumbering: block 08's arms stay block 08's (authored in `fusion.cu` rather than
`ggml-cuda.cu`), block 10 still delivers its arms and its pre-pass.

Why this layout and not the delivery TU: *mappable* means the arms must sit in the file upstream edits and
look like the arms upstream writes.  Then an upstream addition lands on upstream's code and ours lands on our
named insert lines — a short greppable conflict list instead of a 2301-line region.  Keeping our own TU can
never satisfy that: every upstream `fusion.cu` change would be a delete/modify conflict against our stub.

Accepted costs, stated: (a) `fusion.cu` grows to ~6000 lines (no functional consequence, one more TU);
(b) the delivery's **dispatch order** and the `gdn_norm_pending` state machine must survive verbatim, and the
order is a **numerics decision** — the same-seed text (4B + 35B-A3B) and `gate-prefill-logits.sh` decide it,
not review; (c) every arm is a **verbatim relocation, never a rewrite** (rule 13 / R05); where one of the 8
names collides, the side chosen is the one the measurement prefers and it is recorded here.

`ggml/src/ggml-cuda/CMakeLists.txt:118` is `file(GLOB GGML_SOURCES_CUDA "*.cu")`, so no CMake bookkeeping is
involved either way, and upstream already defines `ggml_cuda_fusion_disabled()` (`ggml-cuda.cu:181`), so the
master kill switch is upstream's.

Sequencing: **R08** relocates block 08's arms into `fusion.cu` (this rung); **R10** relocates the remaining
arms, `cache_blocks_fusion` and the state machine from block 10's own delta, minus the TU.

## D2a — per-function verdicts for the 8 colliding names  ·  **filled in as the rungs land**

| name | delivery | upstream | verdict |
|---|---|---|---|
| `ggml_cuda_check_fusion_memory_ranges` | upstream + **issue #287 `ggml_cuda_leaf_is_immutable`** + `fusion_alias_trace` | narrower: skips every `GGML_OP_NONE` src | **take the delivery's** (the leaf rule is a fix; `gate-fusion-alias-copy.sh` is its oracle) |
| `ggml_cuda_should_fuse_mul_mat_vec_f` | narrower (no F8_E4M3 src0, no BF16 src1, no `mul_mat_id_rule`) | wider | **decide at R08 by kernel capability** — must confirm `mmvf` really has the BF16-src1/F8 arms before widening (rule 13) |
| `ggml_cuda_should_fuse_rms_norm_mul_rope` | upstream's + 2 kill switches, **has MROPE/IMROPE** | upstream's + `sections[]` test + ncols<=256 tuning | **3-way merge**: upstream's validation + the delivery's 2 kill switches |
| `ggml_cuda_topk_moe_fusion` / `_group_fusion` | delivery + `GGML_CUDA_TOPK_SORTED` | delivery's + norm-bias/SCALE | **take upstream's**, port the kill switch (D9) |
| `ggml_cuda_should_fuse_rope_set_rows` | upstream's + BF16-pair comment + kill switch | upstream's | **take the delivery's** (block 04's BF16 requirement, D1a) |
| `ggml_cuda_can_fuse` | 25-line forward decl + definition | 255-line definition | **diff the definitions at R08**; expected identical modulo the delivery's extra op-sequence arms |
| `ggml_cuda_try_fuse` | 41 delivery arms + base | base + 6 upstream arms | **the merge itself** (D2) — LANDED at R08: upstream's spine + block 08's 391 net lines, via a `git merge-file` 3-way (`RUNGS.md` §R08.3) |
| `ggml_cuda_rdna3_5_dense_glu_disabled` | the RDNA3_5 band-uniformity guard | absent | **the delivery's** — re-applied to all four gate/up/GLU dispatch sites (the no-bias `mul_mat_vec_q` site was restored in rung repair `7a4213350`) |
| `ggml_cuda_fusion_add_alloc_deps` | upstream's 2 rule groups + **5 delivery rules** | 2 groups only | **union**: the 3 delivery-arm rules (`ple_conv`/`gdn_conv` concat, `norm_gated`) moved IN; the 2 NVFP4 explicit-scale rules judged superseded by upstream's `ggml_get_src_scale` + the `scaled_mm` early return |

## D3 — upstream's Flash-Attention **indexed bias**  ·  **OPEN (at R11)**

`2a335259c` (*Flash Attention with indexed bias*, 11 files) and `c94333133` (hy_v4 DSA iSWA) touch the QSA /
indexer / mask surface block 11 owns.  The r328 decision (D3 there) was "keep the delivery's qwen4exp —
bit-identical on Flash-Next, +31 % decode".  This campaign must check whether upstream's indexed bias is the
same mechanism or an additional one before re-affirming.

## D5 — recurrent states read in place  ·  **MERGE at R03**

`7b74cb92d` adds `in_place`/`from_cache` to `build_rs` and `get_rs_snapshots()`.  Unioned: the delivery's
`s_copy_extra` moved-cell gather runs after upstream's new call; no feature lost (`RUNGS.md` §R03.1).

## D6 — TP "assign data to single device" changes the split-state default  ·  **RECORDED at R00**

`dc8e7ebf5` makes `SPLIT_AXIS_UNKNOWN` the no-info default and `NONE` a *positive* "all data on one device"
state (and removes the `NONE` assert).  R00 adopted upstream's `UNKNOWN` at the three "not in a meta buffer"
sites while keeping the delivery's cold-helper/alias-chain structure.  **This is also the change to re-examine
against `0300`** (the temporary `-sm relaxed-tensor` block) at R18: if upstream's single-device assignment
fixes the case `0300` works around, the temporary block may finally be droppable.  Not a decision until
measured.

## D7 — `moe-cache` cross-backend experts / host-weight copy  ·  **OPEN (at R09/R15)**

`e7ec6361d` (*moe-cache: support experts selected on another backend*) and `5bacb7c86` (*copy all experts of a
host weight shared by several nodes*) touch the surface blocks 09/15 own.  Rung-level unless upstream's
handling makes a delivery path redundant.

## D8 — HIP few-row MMQ with WMMA for RDNA3.5  ·  **DECIDED 2026-11-29 (maintainer): the AMD arm is OFF inside the band — landed at R06 as `9fab4961e`; the R07 half follows from it**

`8d19519d4` (+514/−17) and `46f4da217` (zero blocks) touch `mmq-few.cu`/`quantize.cu`.  The entry was
written as "RDNA3.5-gated, so gfx1201 numerics are untouched"; **that premise is false** and the measurement
at R06 says so (below).

**Part 1 — versus block 06's MMB: complementary, nothing is dropped.**  On RDNA the new arm is
`ggml_cuda_mul_mat_q_few_wmma`, DENSE `MUL_MAT` only (`ggml_cuda_mmq_few_min_ncols()` returns 0 whenever
`has_ids`, so `MUL_MAT_ID` never takes it on AMD) with a per-type column window
(`mmq_few_wmma_ncols_range`: Q4_K/Q5_K 3..16, Q6_K 5..16, IQ4_NL 6..16 — tuned on gfx1201, gfx1100 and
gfx1151).  Block 06's MMB is prefill-only (`T >= mmb_min_t()`, 512) and the routed MMB needs ids.  The two
predicates are therefore **disjoint by shape**, not by backend: block 06's stale "`mmq-few.cu` is compiled out
under HIP" comment was corrected in-rung, and no delivery kernel/loader/dispatcher is replaced (so rule 13's
op-level A/B is not owed for this part).

**Part 2 — versus the delivery's own decode/verify band: a real collision, measured.**
`test-logits-width-probe` on 27B UD-Q4_K_M (Q4_K + IQ3_S), `P=4096`, `ubatch=512`, `GGML_CUDA_MMB=0`:

| build | `width_purity` | worst maxdiff vs W8 |
|---|---|---|
| bin-r382 (delivery) | **PASS** (flat and boundary arms) | 0 |
| R06 ladder (upstream base `db1165480`) | **FAIL** | **0.189196** (W=1..5 differ, W=6..8 share) |

The mechanism is the min column count: at W=1..2 a quantized dense `MUL_MAT` keeps MMVQ, from W=3 (Q4_K/Q5_K)
/ W=5 (Q6_K) / W=6 (IQ4_NL) it takes `mmq_few_wmma`.  That is a **width-dependent arm inside the
decode/verify band**, i.e. `GREEDY-PURITY.md` invariant 1 ("one arm — chosen from the `n_tokens` band and
`n_kv`, never from the exact width").  It arrived **with the base**, so R00-R05 carry it too and r383 would
ship it; it is not an artefact of any delivery block.  At the delivery's base the predicate required
`ampere_mma_available(cc)` (NVIDIA only), which is why r382 is pure.

**DECISION (maintainer, 2026-11-29): option 1 — "if upstream's solution breaks the greedy purity invariant,
then it's invalid … keep what the delivery campaign does since that's correct."**  Landed at R06 as
`9fab4961e`: `mmq_few_wmma_arm_enabled()` gates the **whole AMD arm** off at the two *selection* sites
(`ggml_cuda_mmq_few_min_ncols()`, `ggml_cuda_should_use_mmq_few()`), the launch dispatch still keys on
`mmq_few_use_wmma()`, and `GGML_CUDA_MMQ_FEW_WMMA=1` remains as an A/B/bisect arm (`DIAGNOSTIC.md` §34,
`INVARIANTS.md` r383 (R06), `ENVIRONMENT.md` §34 pointer).  NVIDIA keeps upstream's behaviour.  The hunk belongs
to **block 07** in the re-cut (no delivery block touches `mmq-few.cu` today).

Of the three options presented, **option 1 was the faithful one and options 2 and 3 were not**: option 2 takes
upstream's *mechanism* and changes what a W=1 decode computes (the band would agree with itself but no longer
with the delivery, and every decode-band number in `benchmarks/` would be re-based), while option 3 relaxes the
rule itself.  Option 1 is "the delivery's band, and nothing else in it" — the only one that leaves the shipped
behaviour intact.  Its cost is real and now measured: the arm is worth **2-3x** at n = 4..8
(`test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'`: n=8 164.4 -> 56.2 µs; n=1..2 and n=17 unchanged because the
window is 3..16).  That cost is not written off — it is `TODO` #398, which asks whether the arm can become the
band's **single** arm (selected from W=1, so decode and verify share it and invariant 1 is satisfied by the
uniform choice); if that measures well it is a band win rather than a purity violation, and the delivery's opt-in
`--wmma-verify` is in the same conversation.

**A second, unattributed width dependence remains at R06** (`width_purity` FAIL 0.176501 with the arm off,
0.189196 with it on, `bin-r382` PASS 0): the rung tree is not band-pure for another reason, most plausibly the
delivery's own band-uniformity work (block 07+, not applied yet).  It is a **per-rung probe** from here on
(`RUNGS.md` §R06.6) — a rung that restores it names the owning block; if none does before R18, it is a
delivery-code loss in the port and rule 13 applies.

**Part 3 — R07's own overlap: settled by the same decision.**  The delivery's `mmvq-wmma.cu` (r290, contributor
burnoutIA, PR #317; `--wmma-verify off|auto|N`, default **OFF**, width-split by design) is the *same mechanism* —
int8 `wmma_i32_16x16x16_iu8` on q8_1 activations, each weight dequantized once for all verified columns — for
Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0 at N ≤ 8.  With upstream's arm gated off, the delivery's opt-in is kept **exactly as
it is** (a deliberate width-split opt-in with its own documented purity cost, `ENVIRONMENT.md` §17) and R07's
port is a straight re-port with nothing to delete.  Both families then sit in the same place: available,
measured, and not in the default band.  If `TODO` #398 ever lands a band-pure single-arm selection, the two are
one decision, not two.

## D16 — the delivery's block layers are not dependency-closed  ·  **RECORDED at R06; maintainer's decision: leave it, hoist in a follow-up campaign (`TODO` #397)**

Block 06's files use two symbols block 10 defines (`MMVF_MAX_BATCH_SIZE_FLAT` in `mmvf.cuh`, `bf16_src1_cache`
+ `ggml_cuda_bf16_src1_cache_on()` in `common.cuh`) — hoisted in R06's rung repair, owned by block 10 in the
re-cut.  The consequence is bigger than a build: **block 06's `mmb.cu` is the pre-block-10 MMB activation
cache, and it aborts on the VMM pool's LIFO free assert** on a default-on path (IQ3_S dense prefill, 27B
UD-Q4_K_M, gfx1201; bin-r382 is clean, 29 `MMB_DENSE` launches), because block 10 replaces that cache with a
per-context `mmb_ctx_state` whose evictions go through `pool_stack_kill()`.  The routed MMB arm aborts the
same way.  So the delivery's block-06 *layer* is only valid together with block 10 — consistent with r332
("a block is a layer, there is no per-block build requirement"), but it means the ladder cannot validate the
MMB dense/routed prefill before R10.

**DECISION (maintainer, 2026-11-29): option (a) — "leave it.  Create a TODO.  We'll do the hoist in a followup
campaign.  We have enough to worry about without doing that today."**  So: `TODO` **#397** carries the hoist
(move block 10's `pool_stack` + the per-context `mmb_ctx_state` cache ahead of block 06, or split block 10 into an
MMB/pool half and the rest, then re-run the IQ3_S dense arm, the routed arm and gate 50's MMB surfaces on the
re-ordered ladder — and decide whether "no block references a later block" should become a rule the tooling can
check, since `check-rung-file-sets.py` only sees a shrunk file *set*).  For the ladder: R06-R09 use
`GGML_CUDA_MMB=0` on a UD-quant model, the MMB dense/routed validation is owed at **R10** (where block 10 lands
the fix), and the two hoisted symbols stay an R06 rung repair owned by block 10 in the re-cut.  Nothing in
`patches/` changes either way.


## D9 — upstream fuses top-k MoE weight norm + sum bias  ·  **LANDED at R08: upstream's matcher + the delivery's kill switch**

`51ab45e3c` (+43/−23, 3 files) overlaps the delivery's `topk-moe` fusions.  **Measured at R08 prep (body diff of
`ggml_cuda_topk_moe_fusion`: block 08's version vs `fusion.cu`'s): upstream's is the delivery's function PLUS a
norm-bias extension** — `args.norm_bias`, and the `SCALE`-with-scale-1 alternative to the `CLAMP` denominator
("DeepSeek-V4.1, Inkling 2").  Same arms, same order, nothing of the delivery's superseded.  **Recommended
resolution (pending the R08 rung): take upstream's matcher wholesale, port the delivery's
`ggml_cuda_topk_moe_fusion_disabled` kill-switch and block 08's `topk-moe.cu` additions (+234 lines: the
`GGML_CUDA_TOPK_SORTED` deterministic tie-break and the score/weight kernels) on top.**  `HANDOVER-R08.md` §7.3.

## D10 — upstream fuses RMS_NORM + MUL + MROPE/IMROPE  ·  **LANDED at R08 as a 3-way merge (the entry's premise was wrong — see the correction below)**

> **CORRECTION (R08, 2026-11-29 — the paragraph below was written from the pre-flight map and is WRONG on one
> point).**  The delivery's `ggml_cuda_should_fuse_rms_norm_mul_rope` is **not** the pre-MROPE version: it
> already accepts `GGML_ROPE_TYPE_MROPE`/`IMROPE` behind `GGML_CUDA_DISABLE_ROPE_MROPE_FUSE`, and carries
> `GGML_CUDA_DISABLE_RMS_NORM_MUL_ROPE`.  So this is **not** "take upstream's superset" — it is a line-level
> 3-way merge whose genuine upstream-only items are the `sections[]` validation and the ncols<=256 block
> tuning.  The delivery's `GGML_CUDA_DISABLE_ROPE_SET_ROWS` arm is unaffected (a different fusion, and it
> keeps block 04's BF16-pair requirement — D1a).  Do not "take upstream's" on the strength of the paragraph
> below; run the diff.  Record: `RUNGS.md` §R08.4 item 1.

`922cff91e` (+116/−66, 3 files) overlaps the delivery's narrow-row norm fusion / rope-fusion work.  **Measured at
R08 prep: upstream's `ggml_cuda_should_fuse_rms_norm_mul_rope` is a SUPERSET of the delivery's** — it accepts
`GGML_ROPE_TYPE_MROPE`/`IMROPE` and validates the `sections[]` array, and `rope.cu` got a block-size tuning for
multi-token ncols <= 256; the delivery's matcher is the pre-MROPE version (NORMAL/NEOX only) sitting in
`fusion.cu`.  The kernel already supports MROPE here (block 04 took upstream's `rope.cu` and added the BF16
destination arm — D1a).  **Recommended: take upstream's matcher**; the delivery's own ROPE->SET_ROWS arm
(`ggml_cuda_should_fuse_rope_set_rows`, r328) is a different fusion and is part of the D2 relocation, not a merge.
`HANDOVER-R08.md` §7.4.

---

## D11 — the mma instance structure: one untyped TU per shape with a runtime pair dispatch  ·  **DECIDED 2026-11-29: keep the delivery's structure; the model question is a post-r383 campaign (`TODO` #396)**

Upstream's `94a1e4b72` made the **mma** template instances K/V-typed too (it instantiates F16 only).  The
delivery's block 05 mma is a *single* untyped case function per (head, ncols1, ncols2) that dispatches on the
runtime K/V type inside, because its native arms (Q8_0/BF16/Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL) would otherwise
multiply the ~158 mma translation units by the number of pairs — and the mma TUs are the dominant cost of the
backend build (R04: 158 mma TUs at one pair).

**Resolution taken (no delivery feature dropped):** the file-level structure stays the delivery's — one TU per
(head, ncols1, ncols2) — and the *kernel* stays upstream's typed one: `ggml_cuda_flash_attn_ext_mma_f16_case`
becomes a thin runtime dispatch over the K/V pair that calls a renamed `..._case_typed<..., type_K, type_V>`.
`DECL_FATTN_MMA_F16_CASE` instantiates the dispatcher (7-9 kernel instantiations per TU, the delivery's own cost).

**DECISION (maintainer, 2026-11-29): "Ugh, horrible choice.  Keep the delivery file structure. ... I think
you've made the right call there, but this is something that we'll need to address in its own campaign.  I
don't want to make that call in the middle of a rebase, so what you did is good for now."**  So R05 keeps the
untyped TU + runtime pair dispatch, and the *model* question — typed instances (close to mainline) vs the
delivery's untyped dispatch, and with it whether the GQA-6 fold stays a self-contained copy — is `TODO` #396,
a campaign after r383.  #396 also owns the two measurements the answer needs (backend cold build at 1 vs 9
pairs; the tile kernel's VGPR/LDS/occupancy with a compile-time fold instantiation in its own TU).

## D12 — the derived kq mask and upstream's indexed bias both want `src[6..8]`  ·  **DECIDED 2026-11-29: bump `GGML_MAX_SRC` to 11; the derived form gets `src[8..10]` (implemented in R05)**

`GGML_MAX_SRC` is 10 and upstream's `FLASH_ATTN_EXT` already uses `src[0..5]` (Q,K,V,mask,sinks,kv_rows) plus
`src[6]`/`src[7]` for the indexed bias (`2a335259c`).  The delivery's derived form needs three tensors
(`cell_pos`, `tok_lo`, `tok_hi`) and block 05 had already moved it off `src[5]` when `kv_rows` took that slot.
The first cut of this rung **shared** the slots, disambiguated by the op's indexed-bias flag.

**DECISION (maintainer, 2026-11-29): "Sharing slots makes me uncomfortable and leads to confusion.  I would
prefer bumping `GGML_MAX_SRC` as the cleaner solution unless that comes with a detrimental overhead, such as
amplifying memory use or reducing performance."**  Measured cost: **none that matters.**  `sizeof(ggml_tensor)`
goes **336 -> 352 bytes** (+16: one 8-byte `src[]` pointer and 8 more bytes of the existing tail `padding[]`,
which must grow to keep `static_assert(sizeof % GGML_MEM_ALIGN == 0)` — 344 is 8 mod 16).  A large graph holds
tens of thousands of tensors, so the amplification is tens of KB to ~1 MB against GiB-scale allocations; the
copies that touch the struct (CUDA/SYCL graph capture, `ggml-backend` split buffers) move 16 bytes more per
node.  Two things DO need care and were done: the hexagon backend's hardcoded `HTP_OP_MAX_INPUTS 10` mirror
(bumped to 11), and `ggml.h` is a public header, so `sizeof(ggml_tensor)` is ABI — every consumer must be built
against the same value (in-tree builds and the RPC/virtgpu wire format are both same-build by construction;
a prebuilt `libggml` paired with a different header is not, exactly as for any other struct change).

**Implemented in R05:** `GGML_MAX_SRC 10 -> 11`, `padding[8] -> padding[16]`, and the derived form moved to
**`src[8]`/`src[9]`/`src[10]`** (`ggml.c`, `ggml-cpu/ops.cpp`, `fattn-common.cuh`; the indexed bias keeps
`src[6]`/`src[7]`).

**A trap the sharing would have set, found while doing this:** upstream's
`ggml_validate_flash_attn_ext_indexed_bias()` requires `!src[6] && !src[7]` for every op that is *not* biased,
and **`ggml-cpu`'s `supports_op` calls it** (`ggml-cpu.cpp:445`).  A derived op with `cell_pos` in `src[6]`
would therefore have been *refused by the CPU backend* — the function post-dates the delivery's base, so the
delivery never hit it.  Separate slots remove the class of problem rather than documenting around it.

## D13 — the `q_global` tile prefill path and a BF16 cache  ·  **VERIFIED 2026-11-29: a non-issue, unreachable by construction; the guard is kept as an invariant**

`flash_attn_q_to_half2()` always converts Q to `half2`, and `flash_attn_tile_iter_KQ`'s `q_global` branch read
`Qg_base` as `half2` unconditionally — while a BF16 cache's tile in the same kernel holds `nv_bfloat162`
(`use_bf16`, D1a).  On the wide prefill kernels (`DKQ <= 256 && ncols >= 64`) with a BF16 cache that
reinterprets BF16 tile bits as F16.  It is reachable only where `GGML_CUDA_FATTN_TILE_Q_GLOBAL` is 1, i.e. `GGML_USE_HIP && RDNA2`.

**Maintainer: "I didn't think RDNA2 had native support for BF16? Please verify, and if it doesn't then does
this become a non-issue if RDNA2 just uses the f16 path instead by being architecture gated?"** — Correct, and
yes.  Verified in the tree:

| gate | value on RDNA2 |
|---|---|
| `V_DOT2_F32_BF16_AVAILABLE` (`common.cuh`) | defined only for `__gfx1100/1101/1102/1103__`, `__gfx115x__`, `__gfx120x__` — **RDNA2 is not in the list**, so no `v_dot2_f32_bf16` there |
| `bf16_mma_hardware_available(cc)` | `cc >= GGML_CUDA_CC_RDNA3` for AMD (plus CDNA / Ampere+) — **false on gfx103x** |
| `ggml_cuda_fattn_tile_type()`'s BF16 arm | requires `bf16_mma_hardware_available(cc)` → **returns F16 on RDNA2**, so the instance is `f16-f16` |
| `use_bf16` in the kernel (`ggml_cuda_fattn_tile_use_bf16<T_K>()`) | `T_K = half2` for that instance → **always false where `q_global` is enabled** |

So on the only arch where the wide-Q path is compiled, a BF16 cache is **already** on the F16 path, and the
delivery's unconditional `half2` read is correct there.  **Non-issue; no block-05 amendment is owed.**  The R05
port keeps `&& !use_bf16` anyway as a *local invariant guard* (the global buffer is `half2`, the BF16 tile is
`nv_bfloat162`) so that enabling the pair later on another arch cannot silently run F16 arithmetic on BF16 bit
patterns — the comment in `fattn-tile.cuh` says exactly that, and cites this entry.

---

## D14 — the mma's `KV_indirection` on AMD: the delivery's two-instantiation row-list loader  ·  **RESOLVED IN R05: the delivery's structure restored (measured, up to 8x)**

**Claim.**  `kv_rows` (upstream `#29510`, `src[5]` = a per-mask-column compacted cell list) is dispatched to
the **mma** kernel by this delivery's own chooser block (`fattn.cu`, "only the MMA kernel reads K/V through
kv_rows"), whose `mma_rows` gate accepts AMD WMMA.  The kernel reads that list only when the compile-time
`KV_indirection` is true, and upstream sets it from `use_sparse` on everything but Turing, with a `FIXME`
that the indirect row fetch costs a little on AMD/V100.  The delivery did not depend on that flag: it had
its own `flash_attn_ext_f16_load_tile_rows` (instantiated with `use_indices = true`), which the R05 port
deleted with the rest of the loader family.

**Evidence.**  At R05 the whole `FLASH_ATTN_EXT` op matrix failed on exactly the rows form: 42 FAIL, all
`type_KV=f16`, all `n_cells`/`n_slices` (`test_flash_attn_ext_kv_rows`), NMSE ≈ 1.5-1.8, i.e. wrong rows
rather than rounding.  bin-r04 (no `kv_rows` chooser block, so the op took another path) passed.  Every case
went green with `KV_indirection = true`.

**First cut (worse, and wrong to keep):** `KV_indirection = true` unconditionally.  Correct, and it priced
out as "one uniform select per row, null on the dense forms" — pp2048/tg128 against bin-r04 were inside the
noise.  **That measurement was blind**: the select is not the cost, the *loss of affine addressing* is.  With
a data-dependent row index the compiler gives up the unrolled/prefetched load ladder, and an op-level A/B over
the 134-shape FA matrix (`test-backend-ops perf`) reads **1581 → 196 ms (8.0x)** on hsk 128 / GQA 4 / kv 65536
/ nb 4096 f16, **2.15x** on q8_0 deep prefill, **1.33x** on f16 pp4096, with every decode shape unchanged.

**DECISION (R05, `6d2965dff`): restore the delivery's structure exactly.**  Two loader instantiations, the
dense arm inline and select-free, the row-list arm `__noinline__` — the delivery's own engineering, including
its reason (*"letting the compiler inline BOTH specialisations into one loop costs 16 B/thread of scratch and
25 % of the kernel"*, `TODO` #302).  `flash_attn_ext_f16_load_tile` is the wrapper, `…_load_tile_rows` the
`__noinline__` arm.  Residual: 6 of 134 shapes are 2.6-6.7 % slower than the (wrong) unconditional-indirect
version, which is the call-site cost of the row-list arm existing in the same kernel — the trade r382 shipped.

**What is left open, and where:** zeroing those six needs the rows form to be its own kernel *instantiation*
(a `use_kv_rows` template parameter), which doubles the mma instantiations and is `TODO` #396's question, not
a re-base one.  The rows form itself stays **opt-in and a measured loss on RDNA** (`LLAMA_KV_ROWS_DISABLE=0`,
r359): it exists to be correct, and it must not be paid for by the dense path — which is precisely what the
two-instantiation structure guarantees and the single-implementation version did not.

**Process outcome (`AGENTS.md` rule 13, `INVARIANTS.md` r383):** a re-base must not drop or re-express
delivery code without a measured A/B of *that code*, using an op-level instrument on the shapes it serves.
An end-to-end benchmark is blind to a kernel that is a fraction of the step, and a green gate ladder measures
values, not speed.

## D15 — the padded GQA-6 fold: instantiation, not copy  ·  **DONE (R05), answers half of `TODO` #396**

The fold is now `flash_attn_tile<DKQ 256, DV 256, ncols1 1, ncols2 8, …, Q8_0, Q8_0, use_kv_rows false,
gqa6_fold true>`, one TU, 256 threads, with the unfolded ncols2 = 2 split pinned through `launch_fattn`'s
`forced_parallel_blocks`.  The 1233-line copy is gone.  The copy's `fold_defer_rescale` (round the PV product
first, then one FMA, to match the *unfolded* F16 rounding order) was **not** carried: the ported kernel runs
the ordinary rescale.  **That is unverified, not validated**: the fold only compiles into an RDNA3_0 launch,
and this box is a lone gfx1201, so gate 50's identical "both arms" numbers are the *unfolded* kernel
compared to itself (the gate's own RDNA4 branch says so).  An RDNA3_0 run must confirm the fold-vs-kill-switch
text and the decode-width KLD point before the artifact is called shippable.

`TODO` #396's VGPR question is therefore answered for the fold (its own TU ⇒ the ordinary instantiations'
register allocation cannot move); the *tile count* also dropped from 108 to 96 TUs because the unreachable
`f8_e4m3-f8_e4m3` tile instances were dropped (see `RUNGS.md` §R05.6 item 7).

## D17 — upstream's Inkling-2 chain fusions landed on the delivery's norm/L2 territory  ·  **LANDED at R08: plain union, no collision**

`0e4e925e8` (*CUDA: fuse the Inkling 2 short conv, depth mix, loop controller, L2 clip and situ chains*, #33060)
adds `l2_clip_f32` + `ggml_cuda_op_l2_clip` to `norm.cu/.cuh`, a new `inkling2.cu` (396 lines), **608 lines of
matchers in `fusion.cu`**, and 332 lines of `test-backend-ops` coverage — i.e. the same file and the same
dispatcher region block 08's arms occupy, next to the delivery's `l2_norm_pair` / `norm_l2_gate` /
`ssm_conv_l2_gatebeta` work.  It was not in the original D1-D15 register because the pre-flight overlap map only
counted *delivery*-side churn.

These are different ops and different chains, so the expected resolution is a **plain union** (both kernel sets,
both matcher families).  One thing to check before accepting it: whether any `ggml_cuda_can_fuse(...)`
op-sequence **collides** with a delivery arm — the first match wins, so the matcher order would become a numerics
decision.  If a collision exists, stop and ask.  Either way the answer is recorded here and in `RUNGS.md` §R08.
`HANDOVER-R08.md` §7.5.
