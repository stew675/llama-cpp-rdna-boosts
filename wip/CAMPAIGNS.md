# Open WIP campaigns (index)

> **Promoted (r369, 2026-11-27):** `flash-next-prefill` became a **cross-cutting layer over blocks 09/10/12/15**
> — the H2D staging transport is a 1-3 buffer PIPELINE in a DERIVED slab region, with the stage-vs-gather
> decision taken from measured host exposure (the selector), the Meta (`-sm tensor`) `stage_input` transport made
> eligible, and the VMM pool's fail-soft growth.  It was the campaign's own "why is our Flash-Next prefill
> 2108-2262 t/s where other engines read 2900-3500" question, answered in two halves: the op set (~2725 t/s
> ceiling) and the transport (~10-14 %) — the transport half is what ships.  Its record moved to
> [`../archive/work/flash-next-prefill/`](../archive/work/flash-next-prefill/README.md) with the promotion's
> attribution rule, the fold's measurements and the ladder named there, and its harnesses' relative paths fixed
> for the deeper location.  Gates: the prefill-logit KLD on three points, `gate-host-pool`, `gate-kv-residency`,
> `gate-fused-probe-splits`, `gate-moe-promise`, the MTP four-axis protocol on f16 and q8_0, and the text identity
> on gfx1100/gfx1151; knobs `ENVIRONMENT.md` §31 / `DIAGNOSTIC.md` §31.  It is not an open campaign and it is not
> kept here as a stub.  Its follow-ups are `TODO` #385-#388, and the tensor split's fill-ahead/in-place work is
> named there as `wip/tensor-split-stage-overlap/` (not yet started).
>
> **Promoted (r365, 2026-11-26):** `kv-admit` became a **block-16 amendment** (the server's KV admission:
> `server_slot_sched::admit`, a reply reserve of `min(n_ctx / n_parallel, n_ctx_slot())` cells, `LLAMA_SERVER_KV_ADMIT`
> as the kill switch).  It was submitted as `wip/kv-admit-r362/` by contributor PR #370 (`@briansp2020`) and never had
> a row in this index; its record moved to [`../archive/work/kv-admit/`](../archive/work/kv-admit/README.md) with the
> integration changes named there (the decision moved from a post-selection veto in `process_single_task` to the
> scheduler's injected oracle, so a refusal travels the stock defer path; the per-sequence reserve; the answer for a
> never-launched task at `terminate()`, which fixed a pre-existing SIGTERM hang; and the audio-wait slot skipped in the
> accounting and in the wake, which is what makes the wake provably spin-free) and the submitted patch kept as the
> reproduction.  Gate: `scripts/gate-kv-admit.sh` (`MANIFESTS.md` gate 46); knobs `ENVIRONMENT.md` §29 /
> `DIAGNOSTIC.md` §29.  It is not an open campaign and it is not kept here as a stub.  The Gemma4 two-sequence abort
> found while stress-testing it is `TODO` #384 (upstream's, not this delivery's).
>
> **Promoted (r363, 2026-11-26):** `kv-pool-drop` became a **block-14 amendment** (`LLAMA_KV_POOL_DROP` kill
> switch; the attendance pool drops the pool pages a batch wrote without resolving through it, so a re-prefill over
> resident cells no longer reads the previous request's K/V).  It was submitted as `wip/kv-pool-drop-r361/` by
> contributor PR #369 (`@briansp2020`) and never had a row in this index; its record moved to
> [`../archive/work/kv-pool-drop/`](../archive/work/kv-pool-drop/README.md) with the integration work named there
> (the `gate-kv-residency.sh` two-request section, because every existing arm was ONE `llama-cli` request and the
> gate was blind to the class; the sparse reference the comparison needs; the docs) and the submitted patch kept as
> the reproduction.  Gate: `scripts/gate-kv-residency.sh` (`MANIFESTS.md` gate 19); knob `DIAGNOSTIC.md` §17.1.  It
> is not an open campaign and it is not kept here as a stub.  `TODO` #378 (the two-arm server's corruption) now
> names the pool as suspect 1 for the same reason, with the closing run recorded there.
>
> **Promoted (r357, 2026-11-24):** `tool-text` became a **block-12 amendment** (`LLAMA_SERVER_TOOL_TEXT` kill switch,
> default-on; the server keeps a tool result's, a tool call's arguments' and an assistant text's special-token
> strings as TEXT).  It was submitted as `wip/tool-text/` by contributor PR #360 (`@overdoingism`) and never had a row
> in this index; its record moved to [`../archive/work/tool-text/`](../archive/work/tool-text/README.md) with the
> three integration fixes named there (the space fallback keyed on the request's media rather than the server's mmproj
> capability, the mark strip armed with the feature so the kill switch restores stock, and a detokenize-and-compare
> check on the piecewise re-tokenization), the submitted patch kept as the reproduction, and the measurements.
> Gate: `scripts/gate-tool-text.sh` (`MANIFESTS.md` gate 43); knobs `DIAGNOSTIC.md` §26; the parked redesign (tokenize
> the prompt's `is_input` parts instead of the mark scheme) is `TODO.md` #383.  It is not an open campaign and it is
> not kept here as a stub.
>
> **Promoted (r356, 2026-11-24):** `tq-hip` became **official block 17**, now block `0009` after the r383 layer
> restructure (`GGML_CUDA_TQ` kill switch, the ternary
> types on the GPU, default-on).  Its record moved to [`../archive/work/tq-hip/`](../archive/work/tq-hip/README.md)
> with the three integration changes named there (the unfused accumulation that restores the bit-identity the patch
> claimed, the TQ1_0 contiguity decline, and the restated claims), the submitted pre-fix patch kept as the
> reproduction, and the campaign's own measurements.  It is not an open campaign and it is not kept here as a stub.
> Its gate is `scripts/gate-tq.sh` (`MANIFESTS.md` gate 42); the CUDA/nvcc build it left open is `TODO` #380,
> CLOSED at r400 as out of scope for an AMD-only delivery, and the accepted limitations (`MUL_MAT_ID`, draft decoding, a non-AVX2 CPU
> reference) are in `TODO.md` and `patches/README.md` block 17.
>
> **Retired (2026-11-23):** `prefill-decode-arms-followups` is **closed** and its record moved to
> [`archive/work/prefill-decode-arms-followups/`](../archive/work/prefill-decode-arms-followups/README.md).  Its plan
> was replaced by a **clean-slate redesign** (`prefill-decode-arms-v2/`, the first row below), because the design it
> was repairing — a second context that *views* and *co-owns* the first context's cells, with the recurrent state
> copied between two memory modules — is the defect, not the platform.  Every `TODO.md` row that pointed at it
> (`#364`-`#372`, `#374`) was **retracted** on the same date, and `wip/prefill-decode-arms/` is **frozen** (kept as a
> reproduction of the r346-r351 code, never a development target and never a design reference).  **It moved back
> here from `beta/` at r383 (2026-11-29)** by the maintainer's decision, with a re-port owed in a later session: its
> r382 cut no longer applies to the layer tree (six files conflict, the six the restructure moved code out of), so it
> is not an applicable candidate any more — read its `README.md` STATUS block first.  The new campaign is
> deliberately self-contained: its `README.md` §0 forbids reading the archived material, because an agent that
> reads it reproduces the assumptions v2 exists to delete.  It is not an open campaign and it is not kept here as a
> stub.
>
> **Retired (2026-11-20):** `prefill-transfer-overlap` **answered its question** and is closed: the window
> is real on a residency-deficient host-expert arena, and the mechanism that spends it is **two independent
> contexts on two threads**, not any host-side interleave (a rate gate, a per-gather yield and a stream
> priority were all measured neutral or worse).  The result is a Pareto win over both shipping rows (decoder
> p95 50 ms against 519-568 ms, for 11 % of the prefill the duty cycle charges 30 % for).  Its record moved to
> [`archive/work/prefill-transfer-overlap/`](../archive/work/prefill-transfer-overlap/README.md), and the
> **product work it identified is now the open campaign `prefill-decode-arms/`** (the row below), which took
> its enabling patch.  It is not an open campaign and it is not kept here as a stub.
>
> **Promoted (r346, 2026-11-22):** `prefill-decode-arms` became **official block 17** (`--prefill-decode-arms`,
> `--prefill-decode-arms-mode off|on|auto`, **default OFF / opt-in only**, the maintainer's decision).  Its record
> moved to [`archive/work/prefill-decode-arms/`](../archive/work/prefill-decode-arms/README.md): the campaign
> `README.md`, the technical `HANDOVER.md`, the promotion ticket, both results files (passes 1-18) and the `arms/`
> and `runs/` instruments.  The two measured losers (`3f2768131`, `540d442a8`) are **not** in the block and are
> kept in that record only.  What ships: `patches/README.md` → block 17, `ENVIRONMENT.md` §23,
> `INVARIANTS.md` r346, `GREEDY-PURITY.md` §105, `MANIFESTS.md`'s block-17 row, `TODO` #364-#368 for the work that
> deliberately did not ship (spec decoding with the arms, the meta-aware device copy, a derived decode reserve,
> GLM5-Next, a recurrent-only memory).  It is not an open campaign and it is not kept here as a stub.
>
> **Promoted (r306, 2026-11-17):** `prefill-chunk-adaptive` is folded into **block 16** (the maintainer's decision
> at r306).  Its record moved to [`archive/work/prefill-chunk-adaptive/`](../archive/work/prefill-chunk-adaptive/README.md),
> the knob is `-ib` / `--interactive-batch-size` (`ENVIRONMENT.md` §22), the gates are 30/31, and the one open
> coverage gap it left (`TODO` #344, the host-expert shape's text) was **closed at r310**: the shape has an oracle
> again with `MOE_EXPERT_HEATMAP=load` + `ROCBLAS_USE_HIPBLASLT=0` and its altered `-b 2048 -ub 512` case reads
> identical text on the r305 and r309 builds (`INVARIANTS.md` r310,
> `benchmarks/2026-11-18-host-expert-prefill-oracle.md`).  It is not an open campaign and it is not kept here as a
> stub.
>
> **Promoted (r300, 2026-11-16):** `session-scheduling` is folded into **block 12** (the maintainer's decision:
> a new block was declined "for now"; block 12 is the campaign-remainder block and already owns the server
> prompt/idle-slot code).  Its record moved to [`archive/work/session-scheduling/`](../archive/work/session-scheduling/README.md),
> the gate is `scripts/gate-prefill-fairness.sh`, and the knobs are `ENVIRONMENT.md` §22.  Two items stay open
> in `TODO` **#338** (the fairness ratio is shape-dependent) and **#339** (block 12 now carries two features
> and should be split).  It is not an open campaign and it is not kept here as a stub.
>
> **Promoted:** `apu-expert-gtt` is now **block 16** of the delivery (r263, `v17-a691b2345-r263`); its record moved to [`archive/work/apu-expert-gtt/`](../archive/work/apu-expert-gtt/README.md) and its gate is `scripts/gate-uma-experts.sh`.  It is no longer an open campaign.
>
> **Closed (r298, 2026-11-16):** the in-place-prefill-read campaign (`TODO` #335 + #336) is **finished**: the read was
> never the carrier — a stale expert-cache ALIAS resolved a sibling ROLE's arena — and the fix is folded into blocks
> 09/10/15.  Its record moved to [`archive/work/prefill-in-place-read/`](../archive/work/prefill-in-place-read/README.md)
> (`benchmarks/2026-11-16-in-place-read-alias-role.md`, `WORKLOG.md` 261116.005, `INVARIANTS.md` r298); it is not an
> open campaign and it is not kept here as a stub.
>
> **Archived (2026-11-13):** the `4f9dfa0e3` re-base campaign (`upstream-rebase-261113`) is **complete** — the delivery is re-cut at `v17-4f9dfa0e3-r278` and has moved on since (r279/#307+#308, r280/#310, r281/#311); the campaign record's own tree values are historical and its record moved to [`archive/work/upstream-rebase-261113/`](../archive/work/upstream-rebase-261113/README.md).  It is not an open campaign and it is not kept here as a stub; what it left open is `TODO` #322-#326.

This is the index `AGENTS.md` refers to.  `wip/` holds **active exploration only** — nothing here is part
of the delivery, and nothing here may be applied to the fork without the maintainer's explicit go-ahead
(see the WIP and promotion rules in `AGENTS.md`).  Each campaign is a self-contained handover under its own
`README.md` (there is no `wip/README.md`).

**A closed or promoted campaign does not live here — not even as a redirect stub.**  Its record moves to
`archive/work/<campaign>/` and `WORKLOG.md`; the history in dated records refers to the path that was
correct at the time.  Keeping finished work under `wip/` (or leaving a "MOVED — see archive" placeholder)
makes the directory lie about what is in flight, so the stub habit is retired.  See
`archive/work/lightning-indexer-fusion/README.md` for the resolution pattern
(investigate -> fold into the owning block -> regenerate + validate -> record -> archive -> ship).

An entry below is one of exactly two things: a campaign with **work in flight**, or a **scoping note for
work not yet started** (a plan, not a result).  Both stay.  The distinction matters when tidying: a
"MOVED — archived/closed/promoted" redirect is finished work and is deleted, while an unstarted scoping
note is open work and stays.  When in doubt, look for the word MOVED at the top of the `README.md` — that
is the signature of a stub, not of a campaign.

> **Promoted (r417, 2026-12-03):** `gdn-arming-boundary` became a **block-`0012` amendment** — the GDN replay conv
> path read the recurrent cache row it stored into in the same pass, so arming a rollback depth moved the model's own
> row-0 logits (`n_rs_seq 0 -> 1`, worst maxdiff 6.40) and `gate-spec-gdn-split.sh` failed.  The fix is one line of
> policy and 11 lines of code: read the history as a copy (`build_rs(..., gathered=true)`), never the live cache view
> its declaration warns about.  Its record moved to
> [`../archive/work/gdn-arming-boundary/`](../archive/work/gdn-arming-boundary/README.md) (with the fix kept as
> `gdn-conv-history-read-isolation.patch`), it is not an open campaign and it is not kept here as a stub.  Rule:
> `GREEDY-PURITY.md` §117; facts: `INVARIANTS.md` r417 (cont.); `TODO` #423 closed.  Two findings it uncovered are
> open as `TODO` #424 (gfx1151, the campaign below) and #425 (a flaky REQUIRED offline test).

> **Closed (r418, 2026-12-03):** `gfx1151-width-purity` is **fixed, not promoted** — nothing new was cut.  The
> width dependence the campaign was opened for was not in a kernel at all: `ggml_cuda_should_use_mmvq()` carried
> upstream's RDNA3_5 row (`c7518dbec`, PR #32308) capping **Q8_0** MMVQ at `ne11 <= 6`, so on gfx1151 a dense Q8_0
> weight ran `mul_mat_vec_q` at 1..6 columns and `mul_mat_q` from 7 and a row's own logits moved with the batch width
> (worst maxdiff **1.01122** at P=1024; **2.5443** on the dense 27B, **0.796055** on the MoE 35B-A3B).  That broke
> invariant 1 at the base configuration: a `draft-mtp n_max 7` verify batch could not reproduce plain decode's text,
> and `test-recurrent-state-depth` Phase A's pass band stopped at `n_rs_seq = 5`.  The band is now uniform for RDNA3_5
> (block `0003`), which also removed a **-5.7 %** op-level / **+6.3 %** batched-throughput pessimisation at 8 columns.
> Its record moved to [`../archive/work/gfx1151-width-purity/`](../archive/work/gfx1151-width-purity/README.md) with
> the fix as `mmvq-rdna35-dense-band.patch`; it is not an open campaign and it is not kept here as a stub.  Rule:
> `GREEDY-PURITY.md` §118; facts: `INVARIANTS.md` r418; `TODO` #424 closed.  One follower is owed: the
> gfx1201/gfx1100 no-movement run (both boxes were off-limits; the branch is RDNA3_5-guarded, so it is zero by
> construction).

| directory | what | status |
|---|---|---|
| [`upstream-rebase-261130/`](upstream-rebase-261130/README.md) | **IN PROGRESS — `carry` green at `A262` (`1acb17eb1`, tree `a9d4c44da`): `A196`-`A262` carried, seven hops left to the snapshot tip (`81a22ceb7`), no OPEN decision in the way.  Ports: `A196`, `A204`, `A219`, `A221`, `A230`, `A238`, `A239`, `A242`, `A255`, `A262`.  Read `COLD-START.md` first, then `TRAPS.md` T-51 (the two rename-hop traps).**  **the r383 → 2026-11-30 snapshot re-base, by PING-PONG LADDER** — the maintainer's procedure (2026-11-30), replacing the abandoned campaign's rung-per-block climb: **(A) CARRY** upstream commits into the pristine delivery tree *one at a time* (`rebase-261130/carry`) until a **structural conflict**; **(B) RE-CUT** the 19 blocks onto that upstream commit (`rebase-261130/recut`) with the carry tree as a **tree oracle** (the re-cut is finished when it is byte-identical), rather than re-deriving the union a second time; **(C)** re-cut the artifacts, then resume (A) from the next commit.  The direction rule is the campaign's spine and is **mechanically guarded**: *we are ADDING upstream's new features, not replacing the delivery's* — `preserve.py` fails a hop that loses an owned delivery name (484 env vars / 365 files / 154 `#define`s / 13 CLI options / 261 FA instances at the start), because a replacement is invisible to a green build, an identical text hash and the whole gate ladder.  Scope measured, not guessed: **269 upstream commits, 148 collide, 146 shared files**, 9 structural hot spots (FA bias ×3, GDN replay, async input copies, FA loader refactor, BF16 src1, fp8/nvfp4 scales, HIP ddp sum, `0300`'s split rule) → an expected **6-9 hops**, not 148 and not 1.  Files: `README.md` (directive verbatim, structural-stop definition, done criteria), `PROCEDURE.md` (the three conflict questions, hop loop, re-cut recipe, validation tiers H0/H1/H2), `SCOPE.md` + generated `CONFLICT-MAP.tsv` / `BLOCK-SURFACE.tsv` (+ `scope.sh`), `TRAPS.md` (the traps only, carried from the abandoned campaign, plus the measured mechanism facts — the 8× FA row-list loader, native BF16, `gqa_ratio_eff`), `DECISIONS.md` (`D100`+), `LEDGER.md`, `COLD-START.md`, `preserve.py` | **OPEN — 2026-12-01 (session 11 cont.): `A196`-`A262` carried and green (`1acb17eb1`, `build 13052`), no re-cut yet; SEVEN hops to the tip.**  `~/llama.cpp`: `master` pinned to `81a22ceb7` (the target), `rebase-261130/carry` clean and green.  `release.json`/`patches/` **UNCHANGED** (`v18-d35dc4d9e-r385`, D110).  Last hop `A262` = `aa631e031` (the FA bias API rename, a PORT: the delivery's CUDA files taken whole plus upstream's rename in one scripted pass, 33 markers to 4 hand edits; the delivery's `ggml_validate_flash_attn_ext_indexed_bias` is gone, subsumed by upstream's `set_bias_validate`).  **Next `9fde456d3` and six more**, two predicted collisions (ord 263 Metal soft_max, ord 268 `get_yarn_attn_factor`), then `D108`'s refresh of `0300` and the `B` re-cut.  **A hop is not a release**: `rdna-boosts`, the tag, the images and the release entry wait for the final hop |
| [`patch-restructure/`](patch-restructure/README.md) | **IN PROGRESS 2026-11-29: T1-T3 accepted (reference frozen, layer map approved, seam scaffolding shipped); T4 is the next task -- read [`COLD-START.md`](patch-restructure/COLD-START.md) first.**  Was: **the restructure: turn the patch set from a web of blocks into a stack of FOUNDATIONS**, so that **no block references a symbol, struct field, header, `#define`, CLI option or env var introduced by a LATER block**.  Run against the **unchanged** r382 base (`919794500`), where "no behaviour change" is a *bit-identity* test — which is the whole reason it is a separate campaign that runs **first**.  Motive, measured: block 09's `moe-expert-cache.cu` is byte-identical to r382 and uses `arena_bytes_delta` (block 15), `ggml_cuda_moe_transport_decide` (12), `ggml_cuda_device_h2d_gbps` (10's header, absent from the ladder tree) and defines none of them — so block 09 does not compile alone; `check-block-closure.py` reports **49** such violations on r382 in ~2 s, and 15 of 19 blocks touch `ggml-cuda.cu` (134 of 574 files are multi-block).  Design: `FOUNDATIONS.md` (F0 ggml plumbing → F1 CUDA scaffolding incl. the **slab/arena** → F2 quantize/dispatch API → F3 kernel families → F4 the ONE fusion extension → F5 model/loader/graph → F6 runtime features → F7 docs), `SEAMS.md` (the `mmvq-rdna.cuh` contract generalised: policy in delivery TUs, one anchored call line, "not ours" expressible), `ACCEPTANCE.md` (bit-identity + a **symbol-set equality** check so nothing is silently dropped), `INVENTORY.md` (the measurements) | **OPEN — not started. Start at `README.md`, then `TASKS.md` — T1 is MANDATORY FIRST: reproduce and freeze the pristine r382 reference (`~/llama-r382-ref`, tree `c1d8dbbb…`, tip `a3ca9de0a`, snapshot `bin-r382-ref`) and fill `ACCEPTANCE.md` §1 from that build; nothing else may start until it exists.  T2 = the layer map + the maintainer's block-numbering approval (rule 14)** |
| [`upstream-rebase-r383-restructured/`](upstream-rebase-r383-restructured/README.md) | **the re-base of the RESTRUCTURED set** onto the new upstream, after the restructure.  Its directives: the standing one (delivery overrides are presumed load-bearing; drop only what is functionally **and performance-wise** identical; BF16 on RDNA3/3.5/4 is a primary feature) plus the **port-don't-drop** rule — *make the delivery patches apply to upstream and port the delivery changes as necessary, never drop them and replace with upstream*; the **slab/arena system is the canonical example** (upstream has no equivalent, so it is never a candidate for replacement).  Where the restructure pays off: upstream touches become **re-placed anchor lines**, not content conflicts | **SUPERSEDED 2026-11-30 as a PROCEDURE — never started, and it is not climbed.**  Its **directives and its trap list (its §4) are carried verbatim into [`upstream-rebase-261130/`](upstream-rebase-261130/README.md)**, which replaces its *method* (a per-layer anchor re-placement pass) with the maintainer's ping-pong ladder.  Kept for its directive text only |
| [`upstream-rebase-261129/`](upstream-rebase-261129/README.md) | **the r383 re-base**: replay the 19 default blocks from `919794500` onto upstream `db1165480` (247 commits, 1270 files, +122 762/−44 021) as a **ladder**, one cherry-pick per block, each built and coherence-checked before the next.  The campaign record is `README.md` (method), `RUNGS.md` (per-rung ledger + every resolution), `DECISIONS.md` (the critical-decision register) and `COLD-START.md` (resume point); the two conflict probes are copied from the r328 campaign | **PARKED 2026-11-29 after R08 — read [`PARKED.md`](upstream-rebase-261129/PARKED.md) first, and read it for its TRAPS ONLY: it is SUPERSEDED as a procedure by [`upstream-rebase-261130/`](upstream-rebase-261130/README.md) (2026-11-30), whose `TRAPS.md` is the distilled trap list.**  **Its ladder is DELETED (2026-11-30): `rebase-r383` and `wip-r05-port` are gone, the wedged conflict state in
`~/llama.cpp` was salvaged then removed, and the re-base restarts from the restructured patch set — do not
climb or cite this ladder's branches.**  Was: in progress: R00-R08 landed on `rebase-r383` (tip `6f80f82f9`, snapshots `bin-r03`..`bin-r07`), R08 next — read `HANDOVER-R08.md` (self-contained; §7 is a measured R08 playbook: 21 conflict regions / 8 files, the 12 delivery fusion symbols with no home after upstream's `fusion.cu` move, and D2/D9/D10/D17 with recommendations).**  R06 (block 06, the MMB) ported cleanly in substance (1 file / 4 conflict regions; default path green on gfx1201: 4B `1c5d32ac537d`, 35B-A3B 2-GPU tensor `923e256a18a4`, `MUL_MAT_ID` 1097/1097, prefill KLD `0.000000/100.000 %` vs a bin-r05 base, MMB census live, MMB worth +0.7..1.2 % prefill), but it surfaced two things that are not a rung's to decide: **B1 (D16)** the delivery's block layers are not dependency-closed — block 06's files use block 10's `MMVF_MAX_BATCH_SIZE_FLAT` and `bf16_src1_cache` (hoisted, and the hoist belongs to block 10 in the re-cut), and block 06's `mmb.cu` *is* the pre-block-10 activation cache, whose eviction aborts on the VMM pool's LIFO free assert on a default-on path (IQ3_S dense prefill, 27B UD-Q4_K_M, where bin-r382 is clean; routed MMB too) until block 10's per-context cache + `pool_stack_kill` arrives — maintainer's decision 2026-11-29: leave it, hoist in a follow-up campaign (`TODO` #397), so the MMB dense/routed validation is owed at R10 and `GGML_CUDA_MMB=0` is the R06-R09 workaround; **B2 (D8) FIXED at R06 (`9fab4961e`)** — upstream's `8d19519d4` enables the AMD few-row MMQ WMMA for dense `MUL_MAT` at 3..16 columns (Q4_K/Q5_K/Q6_K/IQ4_NL), a *width-dependent arm inside the decode/verify band*: `test-logits-width-probe` read `FAIL 0.189196` against bin-r382's `PASS 0`, i.e. `GREEDY-PURITY.md` invariant 1 broken by the new base from R00 on.  Maintainer's ruling: an upstream default that breaks the invariant is invalid, keep the delivery's behaviour — so the whole AMD arm is gated off at its two selection sites and kept as the A/B arm `GGML_CUDA_MMQ_FEW_WMMA=1` (`DIAGNOSTIC.md` §34), because it is worth 2-3x at n = 4..8 and `TODO` #398 asks whether it can be made the band's *single* arm.  R07's opt-in `mmvq-wmma` (the same mechanism) therefore stays as it is.  Still owed: the **residual width impurity** (FAIL 0.176501 with the arm off, unattributed — a per-rung probe now).  Historical detail for the earlier rungs: R03 met upstream's **GDN replay rewrite** (`d35dc4d9e`), which is now the automatic rollback model for every delta-net/KDA arch and makes the delivery's snapshot rollback a fallback (`DECISIONS.md` **D4**, awaiting the maintainer at R18).  R04/R05 were a re-port of the delivery's native-BF16/quantized **tile** FA onto upstream's new K/V-typed loader (`94a1e4b72` instantiates only F16/F16 — `DECISIONS.md` **D1**), and R05 is where the campaign earned its rule (a "correct and looks free" loader replacement was up to 8x slower on attention-heavy prefill and invisible to every gate: `AGENTS.md` rule 13, `INVARIANTS.md` r383).  Nothing in `patches/`, `release.json`, the fork or `optional/` is touched until the final rung.  Also recorded here: a pristine `db1165480` GPU build **hangs** (the VMM base blocker; block 00's revert is what makes any rung run), so rung perf deltas are taken against the previous rung's `bin-rNN`, not a pristine build |
outstanding, a fresh review whose extra rule is "no tombstones for dead code anywhere -- code, `ENVIRONMENT.md`,
`DIAGNOSTIC.md`", the quick tests, then STOP for the maintainer's user-level test; promotion (a block decision) only
on their explicit all-clear.  **AND IT IS NOW SQUASHED AND REVIEWED:** the 21 campaign commits are one commit/patch (`wip/flash-next-prefill/SQUASHED-campaign-r368.patch`, tree of `a6ede394b` on `af7a57ba8`, branch `wip/prefill-slot-pingpong-squashed`) because five sessions of churn are not reviewable as a chain, and [`REVIEW-squashed.md`](flash-next-prefill/REVIEW-squashed.md) is the review: two format-string bugs (a dropped argument in the transport-decision line; a `%zu` fed an `int` in the transport-exhaustion WARN), a Meta iface member default-initialised instead of declared, a **behavioural regression restored** (the ping-pong asked the width gate -- which cudaMallocs the H2D calibration probe that Windows strands, issue #97 -- before checking whether the split had anything to stage), the dead free-VRAM start-up sizing and the ring-era per-split width sizing deleted, a stale Meta slot default, a duplicated comment block, and five comments/log lines that described the deleted decision or predicted a number the code did not set.  `GGML_SCHED_PIPELINE_BUFS` (review J4's name; `GGML_SCHED_PINGPONG_BUFS` was a campaign-internal alias and is DROPPED as of session 6 -- `GGML_SCHED_STAGE_SLOTS` is the one that survives, because the released `ENVIRONMENT.md` documents it) is clamped to the pipeline's own 1..3.  Re-verified after the fixes: `43d0b1f4629e`, and the field sequence reproduces to the MiB.  **SESSION 5 ALSO TOOK THE BUFFER-COUNT CHANGE REQUEST:** the number of ping-pong buffers is now chosen from the expert-cache RESIDENCY once the arena settles (the `MoE expert cache (auto)` line), not from free VRAM at startup -- arena left after 2 buffers < 20 % -> 1, after 3 < 40 % -> 2, else 3 -- because the buffers are a carve inside the slab and the third one's set (~1.1 GiB) comes out of the DECODE arena (~2 % prefill for a decode loss where the arena cannot hold a good hot set).  The old startup decision was DELETED rather than shadowed: `llama_context` publishes ONE BUFFER's bytes (new `slab_set_ring_unit` hook), the backend derives `unit x depth`, the depth has one owner (`ggml_backend_cuda_transport_bufs`, frozen after its first decision) and the scheduler + Meta ring read it through the existing `slab_ring_slots` hook.  Field GSQ: `3 -> 2`, region 3412 -> 2275 MiB, +1.2 GiB of residency during the prefill, decode arena +80/+250 MiB after the drops, prefill unchanged (2209 -> 2225 t/s); the campaign shape still decides 3 and still reads `43d0b1f4629e`.  `wip/flash-next-prefill/RESULTS-session5.md` §1b; `experiments/0023`.  The promotion gate ladder (prefill-logit KLD first -- the one that can still say no -- then host-pool/kv-residency/probe-splits/moe-promise, the `NO_VMM` build and the MTP four-axis) is owed and listed in `RESULTS-session5.md` §4; the block decision was ASKED and not taken.   **SESSION 2 (2026-11-26) REVERSED THE PREMISE AND PRODUCED A CANDIDATE REWRITE — read [`HANDOVER-COLD-START.md`](flash-next-prefill/HANDOVER-COLD-START.md) and [`RESULTS-session2.md`](flash-next-prefill/RESULTS-session2.md), not the README's §1-§4, for what is now known.**  At `-ub 8192` the link is *not* the cap: the op set alone is 32.75 s (~2725 t/s ceiling) and the transport is ~10-14 %.  The deficit was the *engine and the stream*: the device gather is byte-optimal but runs on the COMPUTE stream (2117 t/s), the cache's two-tier kernel fill reads the `cudaHostAlloc` pool at ~10 GB/s (1831), and a copy-engine DMA reaches ~28 GB/s (2232 whole-table, 2301-2361 coalesced-run hybrid, **2305-2471 with the ring slot consumed in place** — text byte-identical, +14 % over the gather baseline).  The ring was never a pipeline: the issue and the drain were in the same iteration and the drain copied on the compute stream; both are fixed in the prototype (`experiments/0000-COMBINED-prefill-transport.patch`, branch `wip/prefill-transport-pingpong`).  The GPU is **100 % busy** during prefill (median), so more pipeline depth buys nothing — the remaining 12-14 % is the op set (`ffn_moe_weighted` REPEAT+MUL = 839 MB of F32 twice per layer per ubatch, 3.9 s = 12 % of ops; ~29 TFLOPS aggregate against radiance's implied ~68 on the same x8 link).  The handover names the dead transports to retire and the `wip/` campaigns that may be obsoleted by it (`expert-transfer-engine` first). Everything is measured on one box, mostly single runs: the ABBA matrix and the correctness gates are the open work.   **SESSION 3 (2026-11-26) DID THAT — read [`RESULTS-session3.md`](flash-next-prefill/RESULTS-session3.md).**  5 cycles x 6 arms, rotated (x8): the copy-engine fill is +24.6 % over the kernel fill with disjoint ranges, but `bulk1` / hybrid+copy / hybrid+in-place / AHEAD=0 all sit within 4 % of each other inside a 5-9 % run-to-run spread, so the redirect is +2-4 % (not +6 %) and `GGML_SCHED_STAGE_AHEAD` is neutral-to-negative (retire the knob); the staged arms carry that variance while `gather` reads +-0.2 %, so it is the CE path and not the box phase.  x16 (`radix`): gather 2343 / in-place 2458 / **bulk1 2522** — the win shrinks to +5-8 % AND the ranking flips (one whole-table DMA beats the hybrid), i.e. the transport choice is link-dependent.  **A 122B-A10B Q4_K_XL on one card (no PLE, 17 % arena coverage, 585 GB staged) reads 963 -> 1346 t/s = +39.7 % with byte-identical text** — the shape that should lead the pitch.  Correctness: 128-token text identical on three transports at two models, prefill-logit KLD -0.000000 / 100.000 % top-p (base = gather), 512-token decode -2.4 %, a capture-safety guard added (`experiments/0005`, `GGML_SCHED_STAGE_MIN_TOKENS=0` now DECLINES the redirect and the text is unchanged), dense model inert, pinned master +10.4 %, `check-shlib-symbols` OK — and a **2-device tensor split loses 12 %** because the hybrid's geometry gate declines and the two-tier kernel runs, so the rewrite is single-copy-geometry only until the hybrid learns per-slice runs.  Prompt content is NOT Dano's carrier (prose vs a 290 KB code prompt: h= 0.7507 vs 0.7511, byte-identical staged volume); with an adaptive prior h= 0.63 -> 0.88 and 31 % less transport move the rate by nothing, so the transport is hidden at this shape and `wall - ops` (~5 s, 13 %) is not its volume.  The gather is NOT retirable (it is also the decode-width path: with it off the 2061-range bounce appears, byte-identical across prompts, -2.4 % decode), and the stand-down gate is load-bearing at +25 %.  Nothing removed, no block cut: the retirement table and the geometry-aware default rule are in §9 for the maintainer.   **SESSION 6 (2026-11-27) DID THE PRE-PROMOTION PASS AND STOPPED FOR THE MAINTAINER'S USER TEST -- read [`RESULTS-session6.md`](flash-next-prefill/RESULTS-session6.md) and [`REVIEW-squashed.md`](flash-next-prefill/REVIEW-squashed.md) §7.**  Tombstone purge (the rule: no comment explaining what something used to be): the two D1 probes are DELETED (`GGML_CUDA_REPEAT_VEC` + its `k_repeat_f32_vec` dispatch, `GGML_CUDA_FUSE_MOE_WEIGHT` + the broadcast kernel, the fusor, its `try_fuse` hook and `.cuh` declaration) -- both were default-OFF and their measured negatives live in `RESULTS-session3.md`, not in a kernel -- and every `session N` / `Review JN` / `handover §N` / `RESULTS-sessionN.md` / `experiments/00NN` reference is out of shipped source.  **Four defects the review found and fixed:** the prefill -> decode release and the fill's free-event wait assumed ONE backend (a `-sm layer` split keeps its stage slots per backend and need not fill a buffer with the split that consumes it -- the release now runs on every backend, the wait names the buffer's previous owner); `pipe_n_ent` was not cleared per graph, so a graph that staged nothing could match a stale entry against a copy tensor allocated from the reused context buffer; `h2d_stage_release` called `arena_free` on a transport slot, which at a drop hands arena VA inside the region; and the `transport buffer:` line printed depth and MiB in the wrong order.  `GGML_SCHED_STAGE=0` had also stopped reaching the scheduler.  Tip **`60559e971`**, patch **4062 lines / 18 files** (was 4113 / 22 -- the four files the D1 probes touched are back to the base tree).  All four handover tests pass: 89k arm `43d0b1f4629e` on every cycle, 2503.6 / 2485.6 t/s; the field three-request sequence decision `3 -> 2`, region 3412.5 -> 2275.0 MiB, base 2048 = 1536 + a 512 cushion, band 1536 -> 1792 -> 2048 inside it, `band_raise[absorbed=2 overrun=0]`, no drift/grow/refusal, 2176.1 t/s; short prompts 263.5 t/s (581 tok) and 339.2 t/s (239 tok); `GGML_SCHED_PIPELINE_BUFS=1` pins 1 buffer, 2045.3 t/s against 2494.6, **text unchanged**.  The pass is behaviour-neutral, proved by rebuilding the pre-review commit and re-running two arms to the MiB.  Nothing promoted: the block decision is asked first and the gate ladder (prefill-logit KLD first) is owed after the maintainer's own user test.   **THE USER TEST CAME BACK CLEAN AND THE REWORK IS IN (2026-11-27) -- read [`RESULTS-session6.md`](flash-next-prefill/RESULTS-session6.md) §8.**  Tip **`dfdb8296d`**, patch **4947 lines / 18 files**.  (1) `slab_ring_*` -> `slab_stage_*` throughout, so the internal names match the vocabulary every log line and doc entry already used.  (2) The buffer-count table is re-cut with a **0 = GATHER** branch (one buffer would take the arena below `GGML_CUDA_SLAB_MIN_ARENA_MIB`, 2 GiB default; else two -> 1, three leaving < 40 % -> 2, else 3) and every branch is measured: 122B 3 GiB-capped arena -> 0 (933 t/s), 4 GiB -> 1 (1029), own arena -> 2 (**1199**), 35B-A3B Q8_0 -> 3 (**3214**), Flash-Next IQ4_NL 2-GPU `-sm tensor` -> 3 (2607).  (3) **The 122B '23 % regression' was two things:** the rule deciding **1 buffer** on a 15 %-coverage shape (a one-buffer pipeline cannot overlap -- staged 1031 vs the gather's 1030), and a real latent defect underneath it -- the region's UNIT was the per-LAYER sum of a layer's host tables while a split stages **one routed role**, so it over-carved by **1.3-2.1 GiB on every shape** (122B 1686 vs 630 MiB/buffer, 35B 816 vs 272, Flash-Next 1137 vs 450; that is also why the wide boundary read 8832 = band 1536 + cushion 512 + region 3456 + wide 3328).  The unit is now the largest host expert **tensor** and `max_host_expert_layer_bytes()` is deleted; the cost of over-carving is EVICTION during the prefill and the arena's REFILL after the drop (not the final arena size), recorded in the rule's comment -- measured, staging evicts less than the gather and decode is flat.  (4) `GGML_CUDA_GRAPH_MAX_TOKENS` is capped at 32, paired with `SCHED_STAGE_CAPTURE_SAFE_TOKENS` = 32.  Verified: `43d0b1f4629e` x3 (2495.4 t/s median), the field sequence identical line for line, 35B +3.5 %.  Nothing promoted: the block decision is still the next step and is asked first.  **A NEW SESSION STARTS AT [`HANDOVER-session7.md`](flash-next-prefill/HANDOVER-session7.md)**: one final code-review pass on the current tree (tip `dc335794b`, patch 5055 lines), starting at the one open finding -- the Meta backend's per-device ring cannot be reached on a 2+ device `-sm tensor` split (1 GPU is the pipeline and works; the decision is delete it or finish it, `REVIEW-squashed.md` §9) -- then STOP for the block decision.  **SESSION 7 (2026-11-27) DID THAT PASS AND STOPPED WHERE IT WAS ASKED TO -- [`REVIEW-squashed.md`](flash-next-prefill/REVIEW-squashed.md) §10 is the review, [`RESULTS-session7.md`](flash-next-prefill/RESULTS-session7.md) is the re-measurement, tip **`79d48465e`**, patch **5119 lines / 18 files**.**  Seven defects, all fixed in the same single commit: (1) the new `moe_cache_residency` hook was inserted in the MIDDLE of the backend interface, whose members are the positional ABI -- `ggml_backend_cpu_i` and `ggml_backend_rpc_interface` do not list it, so every row after it shifted by one in both (invisible only because every shifted row is NULL today); (2) the rework had dropped BOTH released staging gates and left their hooks with no caller -- `moe_cache_in_place` (TODO #133: a fully resident identity table is served from the ARENA, so the pipeline's fill is a whole-table re-copy nothing reads -- 61 GiB per 3049-token prompt) is RESTORED in `sched_pipe_split_set`, while `moe_cache_stage_ready` is deliberately not re-wired (a pipeline fill lands IN PLACE, so its D2D-era trade is gone, and honouring it would refuse staging for a whole first prefill) and its dead `MOE_HOST_POOL_STAGE_STANDDOWN` branch was deleted -- whether the now-callerless hook is retired is part of the block decision; (3) the new 'release the carve at the narrow placement' block was a latent path back to the serial upload -- it zeroed the very value `llama_context` gates its narrow->wide drop on, and it returned no VRAM (the region is inside the work band, so the boundary has already shrunk below it: `context-exit work=2048 transport=960 arena_region=18368`) -- REMOVED, while the BUFFERS are still released at every transition; (4) a `return` in the `llama_context` CONSTRUCTOR body; (5) `GGML_SCHED_STAGE_MIN_TOKENS=0` could never reach the selector (`pipe_wide_prev` was only marked when the gate was > 0), i.e. the knob's opposite; (6) the zero-carve test read `GGML_SCHED_DEVGATHER` as `== 1`, so the FORCE arm carved a region it never fills; (7) the hybrid fill double-counted its arena census when a host DMA failed.  Re-measured on the fixed tree: 89k `2492.4 / 2478.8` (median 2485.6), `43d0b1f4629e` on both cycles; the census arm stages `138 x 3 buffers of 450 MiB` with 0 refusals and `124720` bulk DMAs; the field sequence reproduces session 6 in pattern (`3 -> 2`, `144 x 2 x 450 MiB`, band 1536 -> 1792 -> 2048 all absorbed, `overrun_deferred=0`, no drift/grow/refusal); 2-device `-sm tensor` gathers at 3429.3 t/s with only the pipeline's decline line; and **all four buffer branches are reached** (3: 35B 3210.4; 2: 122B 1196.8/1201.6; 1: 1028.4; **0: 930.8, request 1890 -> 0 MiB, zero refusal lines** -- the caps need to be smaller than the handover's labels assumed, because the arena settles ~500-900 MiB higher; the throughput tracks the buffer count, not the label).  **Nothing was promoted and the ladder was NOT started:** the block decision (09 for the selector + the re-keyed zero-carve rule, 10 for the pipeline / region / cushion / depth authority and the VMM pool's fail-soft growth) and the §9 Meta transport decision (delete it or finish it) are the maintainer's, and their own user-side check comes first.  **TWO FOLLOW-UPS THE SAME DAY (2026-11-27).**  (1) `moe_cache_stage_ready` is **RETIRED** on the maintainer's instruction, zero tombstones: the interface member, the CUDA wrapper + `.cuh` declaration + iface row, the Meta forwarder + row, the CPU/RPC rows and `moe-expert-cache.{h,cu}`'s function are gone (it had had no scheduler caller since the pipeline replaced `sched_stage_issue`).  The retirement also left the positional initializers COMPLETE -- CPU/RPC now list the trailing `stage_release`/`moe_cache_residency` rows and both device interfaces the trailing `.gtt_store_arena_min` row they had been missing -- so the build is free of `-Wmissing-field-initializers` (only upstream `tests/test-backend-ops.cpp`'s `-Wreorder-ctor` is left, in a file neither the delivery nor the campaign touches).  Verified 2427.9 (box low phase) / 2494.1 t/s, `43d0b1f4629e` both; tip `76b7a2a31`, patch 5287 lines.  (2) **A CORRECTION the maintainer's challenge forced, and the record had it wrong** (`REVIEW-squashed.md` **§11**): the `-sm tensor` arms labelled "the split's ring" (3028.7 / 2798.8 / 3144.2, and the field shape's 370-385 vs 2682) measured the **SERIAL whole-split upload**, not the ring -- `855f2c55c` replaced the Meta branch's reachable `stage_split_ok` gate with `pp_on && sched_pp_entry_off(...) != -1`, which is always false on a Meta split, so from that commit on `GGML_SCHED_DEVGATHER=0` there was the serial path.  The staging path the maintainer was told about four sessions ago **did exist and has a measured win**: `archive/work/moe-expert-cache/item3-findings-session20.md` (r28, 2-GPU `-sm tensor`, Q4_K_M, `-ub 8192`) reads staging **5283** vs gather 4035 (+31 %), ub2048 a tie.  So the campaign deleted the scheduler ring and never restored the Meta gate -- a regression it introduced and then recorded as if the feature had never worked.  **The §9 'delete it' argument is void** (no arm here has ever measured the ring); the recommendation is now **finish it**, then measure 60-80 % coverage on a 2-card tensor split.  On the core question, residency is not the predicate: the tie is ~1.07 MB/token of exposed host bytes ~ 38 us/token at 28.7 GB/s (~45 % coverage for the 16.3 GB 35B set, **~78 %** for the 40 GB Flash-Next set at `-ub 8192`; staging wins below it, and the boundary falls as the link gets faster), and per-device exposure is the same physics on a tensor split -- **and it is no longer unmeasured.  THE MAINTAINER THEN WIRED IT IN (2026-11-27, `REVIEW-squashed.md` §12, `RESULTS-session7.md` §6, tip `a666f8637`, patch 5327 lines):** `sched_stage_exposure_decides` no longer refuses staging for a backend without backend slots, so the Meta backend's own `stage_input` (per-device slots at the pipeline's DEPTH and REGION authority) is an eligible transport and the exposure test decides.  Measured on 2 cards `-sm tensor` with the maintainer's reproducible flags (`-lme mirror --lazy-mode off`; per-arm spread 0.1-0.5 %, against up to 25 % on the pool tier + lazy on, which is what the earlier erratic tensor-split numbers were): **40 % coverage staged 2869.8 vs gather 2655.3 = +8.1 %; 60 % staged 3009.6 vs 2910.9 = +3.4 %; 80 % gather 3164.7 vs 3100.0 = +2.1 %; ~100 % a tie** -- crossover ~70 % coverage, one arm from the rule's own ~78 % prediction, so the tensor split obeys the same physics and the staged transport is worth 8 % where the model does not fit the cards.  The default arm now follows the rule there too.  It does NOT yet get fill-ahead (the Meta drain consumes every pending entry per graph_compute -- a prefetch would be drained early and serialize) or the in-place consume (the redirect is measurably wrong for an offloaded expert table); those are the next step, recorded.  **The support stays whatever the policy is** (the maintainer's instruction): both staging forms stay eligible, `GGML_SCHED_DEVGATHER=0|2` are the two controls, and a future structural refusal is a maintainer decision.  `arm.sh` gained `HOSTEXP`/`LME`/`LAZY` so the reproducible configuration is first-class.  **THE PROMOTION LADDER IS GREEN AND THE RELEASE IS STOPPED AT THE BLOCK FOLD (2026-11-27, `WORKLOG.md` 261127.017):** prefill-logits on three points, host-pool 59/59, kv-residency, fused-probe-splits (with `SPLITS_MAX` derived for a `-ncmoe` arm -- its default bound is inapplicable and the tip reads the same 144 splits), moe-promise 3/4 (one non-reproduced abort on a fault-injection hook, accepted and recorded), and `check-shlib-symbols` on both the VMM and `NO_VMM` builds.  The fold is measured, not guessed: un-applying the later blocks conflicts in 16/20/3/4/7 files (11/12/13/14/15) because the campaign spans five blocks' territory.  The maintainer chose the **C fold** (distribute by territory: scheduler/pipeline/selector + Meta transport -> 09, slab/region/cushion/depth/VMM fail-soft -> 10, CPU/RPC rows + hooks -> 12), **in a fresh session**, with the promoted tree required to equal `a666f8637` byte for byte.  The MTP four-axis runs and the `fingon`/`halo` sanity builds were left chained in the background; **start at [`flash-next-prefill/HANDOVER-session8.md`](flash-next-prefill/HANDOVER-session8.md)**. |
| [`prefill-decode-arms/`](prefill-decode-arms/README.md) | **the withdrawn two-arm server (was delivery block 17 until r352), FROZEN** — kept as a code reproduction only, and (since r383) back in `wip/` from `beta/` because its r382 cut no longer applies to the layer tree.  **Do not apply it and do not read it as a design reference**: `prefill-decode-arms-v2/` replaces it (the row below), and a re-port of the *validated* pieces is a later session's work | **FROZEN as a reproduction (2026-11-23); moved back to `wip/` at r383.  Never applied, never a source** |
| [`prefill-decode-arms-v2/`](prefill-decode-arms-v2/README.md) | **the two-arm server (`--prefill-decode-arms`), rebuilt from the delivery tree.**  The design is one sentence: **one `llama_memory_i`, two `llama_context`s — the prefill arm owns the memory, the decode arm borrows it, and nothing is copied between them, ever.**  It carries the piece that makes that possible and that upstream already has on its own TODO: `llama_memory_recurrent`'s per-batch placement (`head`/`n`/`rs_z` and the rollback-index reset that today happens *inside a graph-time getter*) extracted out of the module and into `llama_memory_recurrent_context`, so two contexts can build graphs against one recurrent memory.  It replaces the withdrawn block 17 design, whose second context held its own *view* of the first's cells and so had to keep two cell maps, two search cursors, two allocators, a reservation protocol and two recurrent modules in agreement (`DESIGN.md` §2 is the side-by-side, §5 is the defect register V1-V11) | **OPEN — in progress: STEPs 0-9 landed and green (plus 7e/7f/7g); start a session at `HANDOVER.md`** (the host-tier `-ncmoe` chapter is closed: 7a root-caused the fault as a **slab work-base alias** -- two contexts' compute buffers were the same memory -- and gave each extra context its own pinned region; 7d found and removed the remaining **intermittency** (the prefill->decode drop races the decode arm's graph capture); 7c charges the aux region to the slab reserve and makes the slab log the measured size + the reserve to set for the next run; **7e** fixed the campaign's own STEP 4 defect on a shape no gate reached -- the `thread_local` Meta view slot was bound only after a no-op early return, so on `-sm tensor` a second context's graph resolved under the first's view containers).  **STEP 8 is closed**: the five-gate set is complete and green, each printing its non-vacuity line, with the default-inert anchors in `baseline/inert-anchors.tsv` + `baseline/inert-shapes/`.  **STEP 9 is closed** too (`baseline/shape-matrix.sh`): 7/7 shapes text-identical with 3 repeats per arm, the pair costs +53..+154 MiB of VRAM, and it buys ITL −22.8 % at `-ub 2048` with prefill **+24.1 %**; the matrix found **STEP 7f** (a borrowing context carried an uninitialized `cparams.type_k`, which aborted qwen4exp + the pair 2 of 3 runs) and corrected the ITL gate's text check.  On a **tensor split** the pair's ITL win is the chunk wait it removes: Flash-Next 3 devices `-sm tensor` reads **53.83 -> 22.89 ms/token (−57.5 %)** with the pair's graph capture off, 27B reads −6.4 % (+35.6 % prefill) -- and measuring that found **STEP 7g** (the Meta backend's split-state cache was per buffer, not per view slot, so two arms computing at once raced it) plus one **blocking decision**: with hipBLASLt and capture both on, a tensor-split pair arm aborts, so the pair must pin capture-off or hipBLASLt-off until a capture barrier exists (`HANDOVER.md` §7.7).  **STEP 10 is CLOSED** (2026-11-24): the decode arm drives the whole draft/verify/accept round, one recursive speculator lock covers both arms, a slot's speculative state is reset at every handover, and the pair admits `draft-simple`/`draft-mtp`/`-adaptive`/the n-gram family while refusing the layer-input families and a gemma4 assistant.  The oracle (`gates/gate-arms-spec.sh`) is green: `pair+draft == pair+none == single+draft == single+none` on 3 devices f16 / 3 devices q8_0 / 2 devices f16, and the four axes on the pair.  Re-admitting it exposed six memory defects that only a second context, a third layout or a live drafter can reach, four of them fixed in the same landing (`INVARIANTS.md` r375..r379-wip).  The maintainer's review decisions the same day: the arena reserve is a **per-aux-context count**, the soak's drafter arm runs 20 rounds, and this work **replaces `wip/prefill-decode-arms/` in its entirety as ONE block that becomes delivery block 17 on promotion** (a modification to the lower-numbered blocks; promotion still asked).  **STEPs 11-15 are CLOSED**: the delivery regression sweep and the candidate patch landed (STEP 12), then three beta-tester crashes were fixed on top of it -- STEP 13 (a slot teardown must quiesce the arm that may be mid-round on it), STEP 14 (ONE RCCL comm layer per process: an auxiliary context must never add another, the FD_SETSIZE abort) and STEP 15 (the CUDA backend no longer issues a 2-D device->host copy into host memory: the '2-D read of result_output' abort was the peer grant a 2-D D2H needs on a pinned buffer another device owns, not the Meta backend's split arithmetic -- `WORKLOG.md` 261124.007, `INVARIANTS.md` r384-wip). **STEP 16** then closed the pair's last measured regression: it had disabled the prefill->decode compute-buffer drop to keep its process-wide mutation away from the other arm's capture, which kept the slab's wide band armed and so cost ALL CUDA graph capture -- uncontested pair decode ran at HALF the single-context rate (45.9 vs 83.2 t/s; the same server with only `LLAMA_DROP_COMPUTE_BUFFERS=0` reads 46.5).  The drop now runs, fenced by the other arm's step window (`llama_context_set_drop_boundary()`): 88.4 t/s, capture restored (`WORKLOG.md` 261124.009, `INVARIANTS.md` r385-wip).  **What is left: the promotion ask** -- block 17 is the maintainer's decision, and the two delivery-level fixes (STEP 15, STEP 16) are cut into the delivery on their own at that point as block-09 amendments (`TODO` #376).  Original entry point: `PLAN.md` STEP 0.**  Self-contained by construction: `README.md` (scope, the reading rules, the definition of done, the box's hygiene), `DESIGN.md` (the target, the ownership boundary, invariants I1-I8, the defects, the recurrent refactor, the server's two arms, the risk register), `PLAN.md` (STEP 0-12: each step's files, edits, do-not list, oracle and exit criteria, plus the gate set and the failure handling).  There is **no `TODO.md` row** for this feature: every block-17 row was retracted on 2026-11-23 (`WORKLOG.md` 261123.005) and the forward-looking work lives in `PLAN.md` |

| [`issue-388-389/`](issue-388-389/README.md) | **GitHub issues #388 / #389** (@DanoPTT): a staged fill's advantage is the copy engine's overlap, and the policy priced it with the 512 MiB link CEILING while a fill issues one ~2 MiB DMA per host run of experts and serializes them.  Measured: two boxes 8 % apart on the ceiling fill 1.5x apart (19.4 / 11.6 GB/s here against his ~7.9), so on his link staging costs 10-38 % of prefill AND the region it carves costs a gather-only prefill a 3 456 MiB pyramid (region 1 408 + cushion 256 + the 1 792 narrow floor the prefill view is placed above) with 3 642 against 316 MiB of prefill eviction.  The prefill compute view is byte-identical in both layouts, so his "~2 GiB of extra wide work" was the pyramid, not a wider buffer | **CLOSED at r381 (2026-11-29)** — the fill's own rate is measured at load and below `GGML_SCHED_STAGE_FILL_GBPS` no transport region is carved (`scripts/gate-stage-keepup.sh`, `INVARIANTS.md` r381, `benchmarks/2026-11-29-stage-fill-keepup.md`); the selector's decision is INFO at `-lv 4` and its gather sample is the minimum at the widest width.  The harness and the five visit arms stay here; the per-start bimodality's own cause is upstream of the transport and is recorded as not reproduced |
| [`batch-composition-determinism/`](batch-composition-determinism/README.md) | **when the same tokens may produce the same values** — two assessments done on `v18-919794500-r378`: contributor **PR #383** (block 16's fair-share rotation restarting at slot 0 when no prompt is left to place, `LLAMA_SERVER_PREFILL_FAIR_RESTART`) and **issue #384** (two slots verifying in one 9..16-row ubatch get other numbers than each slot alone).  The PR's diagnosis is correct for **r368** and superseded: **r373** (PR #376) made a share pass divide `budget_before`, so two prompting slots read **1024/1024 on every step** and `slot_next` has no reachable input left at the default `LLAMA_SERVER_PREFILL_SKEW=1` — the PR's period-2 table is the pre-r373 `1365/682` alternation.  The issue is the delivery's documented trade (`GREEDY-PURITY.md` §11's `W = 1..8` one class / `9..16` another, §63's single-slot determinism, `LLAMA_SPEC_ALIGN_WIDTH_BAND` aligning two sequences by design); its per-type claim is corrected by measurement | **OPEN — a study; nothing in `patches/`, no block, no knob, no gate change.**  The PR is rejected (r378 reproduces its own three replies bit for bit, and **r378 + the PR's patch reads the same two text hashes as unmodified r378** — inert; the patch applies, offset 26 lines).  Issue #384 probe: 12 quantized types x `M x K` = 512x4096 / 512x2560 / 5120x2560 / 13824x5120 read **N = 1..8 bit-identical to N = 1, first difference at N = 9**, and **q4_1 / q5_1 are in-band pure** on r378 / ROCm 10.2 (the report says they are not); and on a weight whose output-row count is not a multiple of 128 the default-on dense MMVQ band keeps `N = 1..16` one class (`M x K` = 100x4096 and 32x4096; `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND=1` restores the `N = 9` boundary), so the pure verify width is 8 rows *on the shapes that leave MMVQ at 9* and up to 16 on the dense-band shapes.  Both harnesses (`fair-share-repeat.py`, `mulmat-width-probe.cpp`) are in the directory; what would make either actionable is named there |
| [`tensor-split-stage-overlap/`](tensor-split-stage-overlap/README.md) | **the Meta (tensor-split) staged transport's drain**: overlap the slot->split-input device-to-device copy (or remove it by consuming the slot in place), which the landed transport pays at every split.  Opened 2026-11-27 on the maintainer's instruction, after an attempted overlap was **reverted for corrupting output** | **OPEN -- follow-up, nothing in `patches/`.**  The prize is measured: the drain alone is worth **+6.9 %** (the `GGML_STAGE_META_REDIRECT=1` rate probe: 3066.4 vs 2868.6 t/s), and the reverted overlap read +18.6 % (3379) -- with `3333…` text.  Root causes established: (a) the in-place redirect is wrong because the consumer of a host-offloaded expert table resolves through the cache's arena/remap, not `simple_tensor->data` -- in-place is a CACHE-side feature; (b) the overlap broke because `iface.event_record` records on the MAIN stream, so the consumer was ordered against nothing -- the copy-stream record exists inside `stage_upload` and must be exposed.  The plan is gated: copy-stream event record -> correct overlap -> coherence + near-tie (NOT hash equality: a Meta split is not bit-identical to a non-Meta gather) at 40/60/80/100 % on 2 cards, 3 cycles -> cache-side in-place -> re-calibrate the crossover (the 38 us rule stages at 80 % where the gather wins 2.1 %).  Landed numbers of record and the harness recipe are in its `README.md` |
| [`kv-residency-cleanup/`](kv-residency-cleanup/README.md) | the **residue** of the KV-residency campaign (`TODO` **#118**, archived as [`archive/work/kv-residency/`](../archive/work/kv-residency/CLOSEOUT.md)): the residency gate (`P0` — **BUILT 2026-11-01**, `scripts/gate-kv-residency.sh`), O1's go/no-go, a window for a *separate* draft model, a pool-size policy above ~200k, and the close-outs those imply | **OPEN — decisions, no new mechanism.**  Goals A (window), B (attendance pool) and C (MTP draft window) all ship in block 15 (r178/r190/r193, +r196/r197); `TODO` #121-#125, #129 and #122 are closed; #124 (the `-sm tensor` window) shipped in r204 and the missing residency gate (P0) landed in r206 as repo tooling, so what is left here is O1, the separate-draft window, the pool-size policy and the close-outs |
| [`moe-cpu-overlap/`](moe-cpu-overlap/README.md) | CPU/GPU expert-pool overlap in the Strata shape (`TODO` **#36**, retired r144) | **RETAINED DELIBERATELY — do not delete.**  The campaign closed on 2026-10-26 with a measured refutation (the MoE miss traffic is 0.1-0.4 % of a decode token at the delivered arena, 7 % at the 2 048 MiB/device floor), and this directory is kept *in `wip/`* on the maintainer's instruction (2026-10-29) as the record that the investigation happened and was rejected, so it is not repeated.  It is a byte-identical copy of the archived record's `README.md`; the full evidence and `RESOLUTION.md` are in [`archive/work/moe-cpu-overlap/`](../archive/work/moe-cpu-overlap/) |
| [`fp8-support/`](fp8-support/README.md) | native FP8 E4M3 for RDNA4 (`TODO` **#116**) | PARKED (2026-09-26) — rebased and building, fully RDNA4-gated, but **gate 2 failed** (the fp8 4B is 0.69x Q8_0 where cllm had 1.16x, because the delivery's MMB/GEMM work made Q8_0 +32 % and the fp8 WMMA path did not follow).  Resume actions are in `PLAN.md`.  Not closed — paused behind the delivery work |
| [`moe-static-hot-tier/`](moe-static-hot-tier/README.md) | a **static VRAM expert tier filled by heat** instead of by layer, and **frozen outside the movable boundary**: `-ncmoe 44` on 48 layers spends 1/12 of the expert bytes for exactly 1/12 of the routed mass (mass is uniform per layer by construction), while the same bytes spent on the hottest pairs buy ~40-45 % (measured curve: 10 % of pairs = 48.5 % of mass).  Pinning exists for a reason the campaign must preserve: residents give the GPU **work to hide the ring's streaming prefill I/O behind** (a small-ubatch win that amortises at large ubatch), and they are **immune to the ubatch VRAM pressure that evicts arena tables wholesale** (`evicted 5132 MiB … re-armed 30 stood-down` on the 1-GPU host).  Freeze only the robust core (r74: a static set loses +1.8 pts to the adaptive arena at equal residency).  | **OPEN — SCOPING NOTE (2026-11-02): plan + arithmetic + protocol, nothing implemented.**  Heat prior (`MHT2`) and top-`slots` seeding already exist (`apply_heat_seed_locked`) but those slots are ordinary, evictable arena slots; there is **no freeze partition** anywhere in the cache, and the movable-boundary slab is the whole difficulty (a frozen slot inside a lendable chunk is not frozen — if that cannot be solved without gutting the slab's lending, the honest outcome is "not viable").  First step is a simulation (`scripts/moe-trace-replay.py --churn on --seed sidecar:<map>` sized to the layer tier's bytes); if it does not separate static from adaptive, stop.  Gates when it becomes code: MTP four-axis, prefill-logits, batched-bench, the eviction-count fingerprint (the logit gate cannot see a residency defect).  Orthogonal to `host-pool-speed` (host tier) and it would retire the layer tier's *content policy*, leaving `-ncmoe` a pure host-capacity bound.  **2026-11-15 update (after r292):** block 09 now takes the band where the decode set is short of it; the remaining target is the saturated 2-device split (tensor 0.44 pp, layer 0.14 pp), where the whole-table eviction costs the prefill. The campaign's next step is a **placement, not a freeze**: the hot core above the widest prefill boundary (safe by construction, no frozen flag), the cold band below it lazy/sacrificial, and the real blocker is the **two-segment slot addressing** (`arena + slot*stride` -> hot/cold bases or an indirection). The 0.44 pp then becomes a free win; heat-targeted growth and preserve-on-grow are the contained steps first. See the 2026-11-15 revision in the campaign README.  **2026-11-15, later the same day — the multi-GPU half is MEASURED** ([`moe-static-hot-tier/RESULTS-2026-11-15-2gpu-3gpu.md`](moe-static-hot-tier/RESULTS-2026-11-15-2gpu-3gpu.md), harness `band-ab.sh`): on a 2-device `-sm tensor` split the drop region is 24.4 % of the arena and buys 0.08-0.42 pp of routed mass (only 0.75 % of decode reaches miss at 85.6 % residency — a *shape* ceiling, not the idea's), while taking it **with the code in the tree** costs **-41 % of a 5.2 k prompt's prefill** (-4.6 % of an 84 k one) and 3-6 % of decode. That cost is the mechanism: the settle grows every table eagerly at the drop, and `moe_cache_evict_slab_range()` stands a table down **whole**, so the band destroys *hot* residency and the bytes come back through the 4 GB/s demand transport instead of the 17-33 GB/s batched seed — a lazily-retained band would not owe them. The lazy half already exists (`MOE_EXPERT_SEED`, TODO #318) and shows *deferring* a fill costs 12x the prefill (1 455 -> 115 t/s) while *retaining* one that was already scheduled is free, so the missing piece is exactly the campaign's: **reclaim granularity** (two-segment indirection, or a band-resident retention store dropped wholesale and hit by a D2D copy — no kernel change). On 3 GPUs the whole 46.9 GiB expert set is resident at every ubatch (`evictions=0`), so there is no region at all. `-ub 4096` reproduces the entire decode win with no band and no bill when the workload allows it. Still open: the 1-GPU/24 GiB tier and a short-arena multi-GPU shape (residency <= 60 %). Two defects found in the same session are recorded there, not fixed: the 3-GPU default `GGML_CUDA_SLAB_RESERVE_MIB` abort at a wide prefill (`HipVMM Failure: out of memory`, rc 134; 2048+ works) and the `-ub 8192` (99.6 % residency) `MOE_EXPERT_CACHE_IDENTITY_PREF` cliff (-8.5 % decode against the uniform placement). |
| [`bimodal-slab/`](bimodal-slab/README.md) | a **strictly bimodal slab** for `--parallel 1` — evict the expert arena completely while prefill is active, spend the bytes on the widest ubatch the card can take, then reload the evicted experts in one modal burst from the pinned host mirror. **The assessment re-scoped it.** The modality machinery already exists and is already engaged (the boundary move evicts whole tables; `moe_cache_rearm` re-arms and bulk-fills them at 17-33 GB/s; at `-ub 32768` the code already leaves the arena 1 024 MiB of a 24.3 GiB slab), and the reload is *mostly hidden behind compute* (44.6 t/s over a 128-token decode vs 27.7 t/s over an 8-token one, same 15.1 GiB of fills) — so a *mode* is worth ~0 on 24-32 GiB. **But the underlying symptom — "the arena shrinks when `-ub` grows" — is a real, cheap, high-value defect (§3.5): the arena is sized ONCE, against the slab's BIRTH boundary, which is the widest `--fit` probe layout and therefore ubatch-proportional; the band the prefill→decode drop hands back is never given to the tables. Measured loss: 4.9 of 23.4 GiB (21 %) at `-ub 16384`, 11.2 of 22.8 GiB (49 %) at 32768.** The early 128-token value estimate (+1.8 %/+4 %) was superseded by the 2 000-token measurement: **+8.2 % at `-ub 16384`, +31.9 % at 32768, +36.8 % on a partial pool, +19.5 % on the 24 GiB card**, miss traffic -39 %/-70 %.  **S was promoted into block 09 at r292** (candidate record `archive/work/arena-steady-sizing/`) (one file, one commit, kill-switch `MOE_EXPERT_CACHE_STEADY_REARM=0`): the settle is **demand-gated at the first drop on the marginal prior mass the growth buys** (default 1.0 pp), so a 2-device `-sm tensor`/`-sm layer` split and a small `-ub 2048` are byte-identical to base (taking the 2-device band cost -44 % prefill for 0.44 pp), and the settled count is **sticky per layer with the capacity it was achieved at**, so a two-slot decode/prefill transition is stable (coherent, no non-uniform layer, no stand-down). Text byte-identical everywhere; MTP four-axis acceptance identical; `gate-host-pool.sh` 54/54; prefill KLD 0.000000. It was folded into **block 09** at r292 (maintainer decision; no new `0301`). Bimodality itself (`B`/`C`/`A` in the README §9) is downstream and only worth re-asking on a 16 GiB card — where the arithmetic (`wide` alone is 12.6 GiB at `-ub 32768`) means the goal is one ub doubling, not 32 k. Biggest unmeasured risk before any code: the **graph-recapture** cost of a bigger eviction (13-16 % decode measured for losing the replay benefit) | **OPEN — assessment + measurements; S is a beta candidate, nothing in `patches/`.**  Bimodality itself is not implemented. The promotion path is in the candidate's README §6; the block decision is the maintainer's. |
| [`vram-resident-slots/`](vram-resident-slots/README.md) | VRAM-resident slot snapshots for `llama-server` (`TODO` **#112**, moved here 2026-10-28) | PARKED (2026-10-28) — **scoping note only, nothing implemented**, and not scheduled.  r157 made the `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` arm usable (2.23 s -> **14.7 / 17.2 ms** for a 213.6 MiB state on 2 GPUs, faster than the host path's 21.9 / 38.9 ms), so keeping a slot snapshot in VRAM is a *memory-placement* decision now, not a performance one.  Nothing outside `tests/test-llama-context` calls it, and §4 of the README lists what a server would still need: an explicit snapshot handle (the arm allows one per seq id and keeps it until the context dies), a budget/erase path and a `--fit` term, a refusal policy so the expert arena is not the OOM chain's sacrifice, multi-range support in `llama_memory_recurrent` (a hybrid model's interleaved slot aborts), and invalidation on context recreation (a device snapshot is not portable the way a host blob is) |
| [`expert-transfer-engine/`](expert-transfer-engine/README.md) | **one prefill transport instead of three** (`TODO` #273): the gather, the staged fill and the scheduler's bulk upload each win somewhere, with two switches and a tier test between them.  Measured on r234: bulk wins at ≤ 67 % arena residency (+16 % at 44 %, +6 % at 67 %, 1 **and** 2 devices, in both of the box's run-to-run phases), staging wins at ≥ 83 % (up to +10 %) because at high residency it sends `1 − residency` of the bytes over PCIe (0.0 % at 99 %), and on the pool tier the staged fill is mandatory (the bulk alternative is the per-expert pinned bounce, 5-10x slower).  The two are the same trade seen from both ends: bytes saved vs transactions issued, and the resident set is scattered so the complement cannot be coalesced into one DMA | **OPEN — decision: consolidate on BULK, with its high-residency hole closed by a *sizing* decision (a decode-sized arena) rather than a new copy path.**  The r235-shaped experiment (pinned never staged, kernel + PRS snapshot + `MOE_HOST_POOL_STAGE_BATCH` deleted, −328/+129) is parked as `0001-no-pinned-staging.patch`: gated 41/41, text byte-identical, +6..16 % at 1 GPU/2 dev low residency, **−4.6 %** on a 2-device 99 %-residency tensor split — which is the hole step 1 must close before it ships.  A binary of it is kept as `build-rocm/bin-nostage`.  **2026-11-07 (after r235, `WORKLOG.md` 261107.014): the transport question is bounded, and the answer is not an engine.**  Re-measured on a **gen5 x16** host (55.8 GB/s against the 28.6/x8 the numbers above were taken on), so that crossover needs re-deriving here.  Copy-engine mechanics: host allocation kind is irrelevant to an async copy, run-coalescing the complement is a free **1.17x** (its runs average 2.3 experts, not 1.3), a **second copy stream takes per-expert fills 41.1 -> 54.8 GB/s (+33 %)** and is worth **+32 % end-to-end** on a 35B pool mirror at 43 % arena, but **costs -4 % on the field Flash-Next shape** in every arm (its fills are link-bound) -- because extra streams delay the FIRST completion (6.26 -> 10.94 ms for eight 343 MiB copies) without adding bandwidth.  Rule: one stream per consumer chain (`INVARIANTS.md`).  The parked stream experiment is `0002-stage-copy-streams.patch` (not promotable as a global knob).  Also measured: the three VRAM copies live in three budget pools, so shrinking the ring strands VRAM instead of growing the arena (ring 6.00 -> 2.50 GiB = arena unchanged, prefill -11 %, decode +2.7 %); representing all 70 656 experts costs ~1.5 MiB, so the unified store was a design direction, not a byte saving — and it is **DECLINED** as of r252 (`TODO` #285 retired: see `INVARIANTS.md` r252 and the campaign's §7.6).  Next: the arena-sizing policy (§6.1).  The `#284` step (ring redirect restore -> removes `input_cpy`, ~1 GiB) is **gone**: `GGML_SCHED_STAGE_MODE` was retired in r250, because the redirect's whole benefit was one D2D (+0.2-0.3 %, measured) and its correctness depended on the consuming graph being uncaptured, which the staging width gate only happens to guarantee (`INVARIANTS.md` r250) |
| [`host-expert-coverage/`](host-expert-coverage/README.md) | the host-expert tier's **policy and visibility**: on a 59 GiB box `-lme auto` tops out at **97.7 %** (80 % of 57 GiB against a 46.84 GiB set), `MemAvailable` is not cgroup-aware in either call site (`src/llama-model-loader.cpp`, `ggml/src/ggml-cuda/moe-expert-cache.cu`), and `MOE_HOST_POOL_RAM_PCT` silently shaves an explicit `-lme` budget (92.4 % coverage = **2x first-pass prefill**, measured).  Wanted: one cgroup-aware figure, an authoritative explicit budget, and one verdict line naming MIRROR / PARTIAL / NONE **without `-lv 4`** | **OPEN - scoping note + a measured reproduction (2026-11-05).**  Nothing implemented, nothing in `patches/`.  r209 fixed this class for Windows (`GlobalMemoryStatusEx`); a memory cgroup is the Linux counterpart and is unhandled.  The tier's own campaign is archived (`archive/work/host-expert-eager-push/`), so this is policy residue, not a transport question |
| [`bench-56gb/`](bench-56gb/README.md) | the **rig** those three measure on, and its matrix: a 56 GiB cgroup plus an mlocked ballast OUTSIDE it, which recreates a 59 GiB box on a 93 GiB one (31 GiB of ballast puts `MemAvailable` at 57.3 GiB).  `RESULTS.md`, the client, the prompt generator, the field config | **OPEN - the rig works, the matrix is incomplete** (no `-sm tensor` row, no cold-cache row, no 93 GiB control, no split sweep).  Not a release gate |
| [`ple-residency/`](ple-residency/README.md) | **how much of the 26.8 GiB PLE table a conversation uses, and whether a heat-mapped hot tier is worth building.**  A 190k-token prefill touches **0.199 %** of the 320 001 536 rows (54.6 MiB), a 237k-token mixed session **0.298 %** (81.8 MiB), the three.js prompt 0.0033 % (0.9 MiB).  The cost is *granularity*: 90 B rows behind a 4 KiB page is **43x amplification** (2.34 GiB of pages for 54.6 MiB of rows), and at equal RAM a row-granular store beats a page cache (36.5 % held-out coverage at 256 MiB of rows vs 33.7 % at 1 GiB of pages); cross-document coverage is the ceiling (48.7 % same-corpus, 14-36 % cross-domain), so 32-128 MiB is the sweet spot and "top 1 GiB hot" is ~10x the whole measured working set.  **The rows are exactly predictable** from the token ids (15 ms per 190k tokens, 189 806/189 809 reproduced), which is what makes a staging buffer possible.  **Decode is a different problem and is settled by measurement**: a step is an isolated cold burst and the drive charges **4.7 ms** for the first cold read after idle (500 us/read in a burst, 7 us warm, 4.4 us/read at depth 16), so no fetch mechanism helps -- only residency, and the stream is ~90 % first touch.  The delivered `madvise(WILLNEED)` loop is **load-bearing** (removing it costs 40 % of prefill: 1708 -> 1046 t/s).  Built and measured: the row-granular store (`0002`) and the Phase-2 predictor + async prefetch (`0003`) -- correct (text byte-identical, prefill-logit KLD 0.000000 / top-p 100.000 %) and, with the jobs delivered in token order, **1736.1 t/s against 1691.9 for the delivered path** at `-b 24576 -ub 6144`, PLE fetch 4.9 s (1.7 us/row) from 8.6 s | **PARKED (2026-11-06) -- complete to its Phase 2 first cut, deliberately parked (not retired); nothing in `patches/`.**  Apply `wip/ple-residency/000{1,2,3}-*.patch` in order to the r229 tree `5c3ef0354` (README §0): verified to produce tree `12b0cc0f3`.  Resume from README §8 -- the one open decision is the **lookahead runway**: the win scales with `n_batch/n_ubatch`, and the delivered `runme` arm runs `-b 6144 -ub 6144` (one ubatch per decode call, hides nothing), so either raise `-b` on the prefill path or predict one chunk ahead from the server/CLI.  Then store sizing from the predicted row count, `O_DIRECT` sub-page reads (~6x less traffic), and for decode either prefetch the MTP verify batch during drafting or accept the 4.7 ms.  No `TODO` opened, no `patches/` change of this campaign's own (it is still parked).  **2026-11-07 (r230): the delivery now carries the *opposite* mechanism** -- `--lazy-mode mlock` keeps the lazy data path and pins the **whole** 27,465 MiB table in the page cache with no copy (`VmLck` 26.82 GiB, `RssAnon` 1.3 GB, same text and throughput at parity; warm restart **8.26 s**, 70K prefill **4500 -> 3000 t/s**, both records on the maintainer's box).  That is README §9 and it re-scopes the campaign: the pin beats a bounded hot tier whenever the table fits, so the row store's value narrows to the RAM-constrained tier, its baseline is now a *pinned* page cache rather than a thrashed one, and the open lookahead-runway decision is tier-1-only |
| [`slab-draft-aux-reserve/`](slab-draft-aux-reserve/README.md) | **a 2.4 GiB VRAM accounting error in the movable-boundary slab's draft reserve**: `ggml_cuda_slab_set_aux_reserve()` is written by *every* preflight that returns "cache on", so the slab's `aux` is whatever the **last** call carried.  A draft model with host-resident experts (`--spec-draft-cpu-moe`, `-otd exps=CPU`) runs its own preflight **last** and passes the flat, weights-inclusive `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` (3 584 MiB) instead of the target's derived draft-**context** reserve (1 223 MiB) — double-charging the draft's weights, which were loaded before the slab.  Measured on the one-card QFN `runme` (6 991-token prefill + 2 000 greedy tokens, heat prior pinned, interleaved): arena **12 365.3 → 11 803.3 MiB**, i.e. *below* the arm that moved nothing, although 2 326 MiB of draft weights left the device (2 888 MiB absorbed by the reserve); `MOE_EXPERT_CACHE_AUX_RESERVE_MIB=1223` recovers **+2 436 MiB** (29.7 % residency, hit 0.773 → 0.820), text identical in all 21 runs.  Side measurements kept with it: MTP is **+37 %** decode (61.44 vs 44.80 t/s) for 3 466 MiB of arena, and the arena's own decode slope here is **+6.3 % for +7.2 pp** residency (≈0.87 %/pp — *not* r144's flat 2-GPU curve); drafting from host costs +1.7-2.0 s/2 000 tokens, so moving the draft's experts host-side is a net loss even with the reserve fixed.  Harness + raw rows in the directory | **OPEN — bug found and measured 2026-11-14, NOT fixed; nothing in `patches/`, no `TODO` handle yet.**  The code is spread over blocks **09** (the preflight), **10** (the slab) and **14** (`common_draft_reserve_derive`), so the fix is a block amendment and needs the maintainer's go-ahead (§7).  Four fix options costed in the README (§6): writer identity, min-of-derived, a per-model context-only estimate for the draft's own preflight, or document-only.  The latch that allows a later smaller aux is deliberate (`--spec-draft-kv-window`) and must survive any fix |
| [`adaptive-kv-stream-comparison/`](adaptive-kv-stream-comparison/README.md) | **what RaymondHuang210129's "adaptive KV streaming" (and achyudh's RDNA4/ROCm port of it) can teach block 14's streamed KV** — a study opened 2026-11-28 on the maintainer's question, with the delivery's own clumsy configuration surface (`--kv-window` in CELLS, the qwen4exp-only attendance pool, and the Qwen3.8-Flash-Next "pool vs window" choice) named as the thing to fix.  Their design is ONE mechanism: a per-layer resident PREFIX + one shared RING of 256-cell pages, a page table read inside the attention kernel, and the streamed pages COPIED on a separate SDMA engine by a copier thread, published through mapped ready/consumed flags and PREFETCHED one layer ahead; prefill reads the page table too.  Ours is a positional WINDOW whose spilled tail the attention kernel reads IN PLACE over PCIe (no copy, no overlap), plus a qwen4exp-only attendance POOL whose fills run on the compute stream | **OPEN — a study; nothing implemented, nothing in `patches/`, no block proposed, no `TODO` handle taken.**  Measured head to head on one R9700 (PCIe 5.0 x16), 27B Q4_K_XL, same prompts, resident baselines matching within 1 %: at 63 k depth with ~80-87 % of the attended KV streamed the delivery reads **28.16 -> 15.30 t/s (−45.7 %)** and their build **28.07 -> 26.15 (−6.8 %)**, because theirs pays `max(0, spill/copy_rate − step_compute)` and ours pays the whole read; at 136 k it narrows to **−64.0 % vs −36.0 %** as both become bandwidth-bound.  The delivery is NOT slow per byte — 62-69 GB/s effective marginal rate, i.e. at the DMA rate — it is simply unhidden, so **the pipe is the whole gap**.  Their paged prefill costs −0.6…−0.9 % where our pool's bypass costs **−30.4 %**; our window is text-identical (253 chars, same sha) and **their streaming arm is not** (diverges at char 1319 even at 8 k), so a paged read path owes a KLD gate rather than a text gate.  Side finding, independent of all of it: the in-place-read constant every window cost message divides by is a single COLD 128 MiB pass at backend init and reads **15-16 GB/s** where the same run costs **62-69** (a warm 512 MiB probe: 55.6), so the shipped advice is ~4x pessimistic.  **The scoped conclusion (for a later decision, not taken here):** three items and no more — (1) a **MiB-denominated** `--kv-window-mib` + a decode-phase budget + one rule that picks window-vs-pool from it, (2) a **staging ring on the existing `copy_stream()`** (block 09/10 already own the copy stream, the events and the ring depth, so no ROCr SDMA work is needed — their kernels poll the queue, ours can be event-fenced) with prefix-resident placement and <= 16 MiB coalesced runs, and (3) prefill through the same ring; because the window's spill is ONE contiguous suffix per tensor, the attention needs two contiguous spans, not a page table.  Estimated: 15.30 -> ~30 t/s at 63 k, ~14 t/s (vs 9.00) at 136 k.  Also in the record: the ring costs `2 x per-layer streamed bytes` of VRAM (~0.23 GiB at 63 k, ~0.55 GiB at 136 k here), which must come out of the same budget.  **SESSION 1 (2026-12-03): the mechanism is DESIGNED, not yet built** (no `TODO` handle -- the campaign is tracked here, and a delivery handle is only taken once the maintainer decides on the block `0014` amendment) — [`DESIGN-overlapped-kv.md`](adaptive-kv-stream-comparison/DESIGN-overlapped-kv.md) + [`HANDOVER.md`](adaptive-kv-stream-comparison/HANDOVER.md) + four working probes in [`probes/`](adaptive-kv-stream-comparison/probes/).**  It adds the one thing the study could not know: **the spill's host backing is the only host object on this box that cannot be prefetched concurrently.**  A `hipMemCreate(CU_MEM_LOCATION_TYPE_HOST)` mapping — what the KV region's spill actually is — copies at 55.6 GB/s alone but **30.3 GB/s while a compute kernel runs** (and an in-place read at 40.6 vs 55.6), whereas `mmap`+THP+`hipHostRegister` and `hipHostAlloc(Portable\|Mapped)` hold **55.7-55.8 concurrently, i.e. fully overlapped**; so the fill MUST source from a `thp`-shaped pinned buffer, not from the region (`DESIGN` §1.2, `D2`).  A per-layer VA retarget is measured dead (12.7 us idle but it **synchronises the device**, and it is not content-preserving: 20 retargets behind a 305 ms kernel cost 290.6 ms; `D4`).  Decode on this box **is** the MMA band kernel (forcing the tile family: prefill 1072.5 -> 592.1 t/s, decode 28.1 -> 26.3), so the whole kernel surface is **five** row-fetch sites in `fattn-mma-f16.cuh`; the read becomes two contiguous spans (staged prefix + region), which keeps the bytes identical, so the gate is **KLD 0.000000 exact-fallback**, not a text hash.  Baseline re-confirmed on r412: **28.2 -> 15.3 t/s** at 63 k.  The phases are S0 plumbing (`n_stage = 0`), S1 the `thp` mirror, S2 the ring + prefetch, S3 prefill, S4 (separate decision) the authority moved out of the VA — which is where the *knob cleanup* actually comes from: ~8 diagnostics and the whole flip/quarantine/canary apparatus become dead code, because the spill no longer lives inside the KV's own VA (`DESIGN` §8.3).  **SESSION 2 (2026-12-03): S1 + S2 built and measured on the fork's `wip/adaptive-kv-stage`** — the `thp` pinned mirror plus a 2-slot device ring filled one KV layer ahead by the copy engine: 63 k decode **15.3 -> 24.7 t/s** (+61 %, 88 % of resident), 136 k 9.0 -> 12.5, MTP 42.1 -> 63.0, KLD `0.000000` exact; the arm is link-bound (fills 55.3 GB/s against a ~2.2 ms gap), so neither more slots nor `_AHEAD` helps, and a staged KV **declines graph capture** (20.0 captured vs 24.7 direct, measured).  **SESSION 3 (2026-12-03): S3's premise is REFUTED, and by measurement, before any code** — the claimed "30-33 % prefill penalty with a KV window" on the Flash-Next host-expert shape is **block 09's scheduler transport decision**, not the KV: `sched_stage_exposure_decides` flips `gather` -> `STAGE` because the ratio sits at 2.00-2.01x against its 2.0x threshold, and the two transports differ by **22-43 %** of prefill on this box.  Held equal, a KV window costs **0 to −3 %** of prefill (usually *faster*: the freed VRAM grows the expert arena).  So prefill-through-the-ring has no target here (its ceiling is the ~2 % the dense 27B's deep spill actually costs), and the real finding — that the selector misjudges in the small-ubatch corner (at `-ub 512` it stages where the gather is 22-43 % faster), while at the delivery's own `runme` ubatch (8192) it stages and that IS the faster transport — belongs to a block-09 decision with its own gate, not to this campaign.  The ubatch sweep also showed the shape's prefill is **2.5x** what every earlier table recorded: all Flash-Next prefill numbers in this campaign (S2's and `HANDOVER-S3`'s) ran at the `llama-cli` default `-ub 512`, 938 t/s at 21 k where `-ub 8192` reads 2 321 and 63 k reads 2 518.  Record: `PROGRESS.md` §S3; harness `s3/run.sh`; the whole feature still travels as `overlapped-kv-stage.patch` (`f8b349f4…`, fork tip `19ad910d6`).  **S3-b WAS BUILT AND MEASURED ON THE 27B AND IT IS A WASH** — the whole-prefix F16 convert now reads rows [0,n_stage) from the device ring instead of the spill, and with `LLAMA_KV_STAGE_PREFILL` as the only difference it reads −0.05 % at 63 k and −0.1 % at 136 k (exact: KLD 0.000000, top-p 100 %, text `sha=5236c0257ca3`).  The reason retires S3's cost model: the in-place host read at prefill runs at/above the copy engine's 54.6 GB/s (measured in-run), not the 22 GB/s cold calibration, so the staged convert is traffic-neutral.  Two findings follow: Flash-Next's prefill attention is `ggml_flash_attn_qsa` (its own kernel, reads `K->data`), so S3 has no mechanism on that model; and S2's recorded 24.7 t/s does not reproduce on this box today (16.6 with a byte-identical census and fill rate while the no-stage control reproduces 15.3 exactly) — both carry to `HANDOVER-3GPU.md`, which also carries the 3-device testing checklist and the pool-removal assessment.  **A SEPARATE, BLOCKING SESSION IS OPENED ON THE LOAD MODE** (`HANDOVER-LOADMODE.md`): the staged decode win (24.7 vs 15.3 t/s) is destroyed by `--load-mode dio`/`none`/`mlock` (16.5) while `auto`/`mmap`/`mmap+mlock` keep it — deterministic, 4 runs each way, with the fill rate (55.3/54.3 GB/s), the wait exposure (0.009/0.007 ms), the launch census, graph capture, the FA kernel family and the mirror's 2.1 GiB of THP all identical, and an explicit `mlock()` of the mirror changing nothing.  The maintainer's ruling: a load mode must be orthogonal to H2D pinning, and this must be solved before the 3-GPU handoff; the preferred fix is to ADAPT (non-mmap modes read into anonymous `mmap`+THP+`mlock` buffers we own), and overriding `dio` with a WARN is the explicit last resort.  **THE MEASUREMENT RECIPE IS NOW PART OF THE RECORD** (`s3/README.md`, `PROGRESS.md` §S3.4): on this shape a rate arm needs `-ub 4096`, the expert prior PINNED (`MOE_EXPERT_HEATMAP=load` **and** the `.moe-heatmap` sidecar `chmod 444` — the family rewrites it every run, so unpinned arms seed different expert sets), `-lm dio -lzm mlockr` (without them an expert miss comes from a page cache evicting a 71 GB model: measured bimodal 45.0 vs 50.6 t/s with **identical** work counters), and `-n 2000` twice (the same 1 M arm reads 37.6 at `-n 8` and 61.9 at `-n 2000`).  Under that recipe, 2 runs each: 63 k window −4.3 % prefill / −5.9 % decode, 136 k −6.3 % / −2.4 %, and at a **1 M-cell ceiling the window is +18.8 % decode** (61.9 vs 52.1 t/s — the freed VRAM is a 19.1 GiB expert arena instead of 4.6).  **AND THE VALUE AXIS IS THE CONTEXT CEILING, NOT THE t/s** (the maintainer's framing, 2026-12-03, recorded as `DESIGN` §7.4b and measured in `PROGRESS.md` §S3.3): a **1 M-cell** context runs for **~118 MiB** of KV VRAM at `--kv-window 8192` — expert arena 19.1 GiB, 46.7 % residency, decode **37.6 t/s** — where the *resident* configuration is refused its memory request and collapses to a 4.6 GiB arena / 11.3 % residency / **17.6 t/s**, and would not load at all on a 16 GB card.  Cell arithmetic (the delivery's own): 12.8 KiB attention + 1.6 KiB indexer = **14.4 KiB per cell**, so the window's VRAM is `W x 14.4 KiB` however deep the context runs, and the freed VRAM goes to the arena 1:1 (14.5 GiB here).  So a model whose staged window holds rate to a few percent at a **small** window is this campaign's *best* case, not its weakest: a window is ~118 MiB where the shipped guidance is to set a LARGE window/pool so that spilling does not hurt.  The axis is nil on a UMA/GTT deployment (one memory tier, nothing to win back — and the pool is already refused there by design).  **SESSION 4 (2026-12-03, the `--load-mode` session): the first pass is done and PAUSED pending r417 (`TODO` #401) — see `PROGRESS.md` §S3.7.**  It refutes the two cheapest candidates with instruments: the model-buffer placement (`LLAMA_DEVICE_INPUT=1` leaves NO host model buffer in either mode and the split survives, 24.3 vs 15.9) and the whole process page fingerprint (RSS / `VmLck` / `VmPin` / THP / GTT / VRAM sampled through a run, equal to the kilobyte); a **corrected** poison arm (the hook now takes `atoi`) proves the kernel consumes the stage in both modes, with byte-identical poisoned text; and a `rocprofv3` decode-window trace localises the loss — the attention/GEMM kernels are within ±6 % while the **recurrent-layer kernels are 1.5-6.6x slower** (`quantize_q8_1` 1.4 -> 8.5 ms, `rms_norm_q8_1` 5.3 -> 15.5, `gdn_conv_direct` 1.4 -> 7.2, `ssm_gate_beta_fused` 2.7 -> 7.0, `gated_delta_net` 4.5 -> 6.8) with equal dispatch counts, plus ~19 ms/step of non-kernel gaps over an identical copy-engine volume (1 938 vs 1 940 ms).  `LLAMA_RS_REPLAY=1` reads the same split but is vacuous here (`rs_replay = false`, `n_rs_seq = 0`).  Since the loss sits in exactly the code r417 rewrites (the recurrent GDN engine moves from the snapshot to upstream's replay), the measurement stops until that rebase: then re-run the five-minute reproduction, and the campaign either closes the load-mode question or goes to the maintainer's loader adapter.  Harness: `lm/`.  **SPLIT-OFF (2026-12-03, the maintainer's decision):** the wider question this campaign uncovered — one unified host-side allocation policy for weight-side memory, with only the disk->RAM transport varying — is its own campaign, [`host-memory-unification/`](host-memory-unification/README.md), seeded by this campaign's `LLAMA_LOAD_ANON_MLOCK` arm.  And **`PROGRESS.md` §S3.9 CLOSED the load-mode blocker**: with that arm every `--load-mode` (`auto`/`mmap`/`mmap+mlock`/`buffered`/`mlock`/`none`/`dio`) reads **24.7 t/s** on the staged 63 k arm with one text (`sha=d9abefe5f103`, equal to the pre-arm tree) and the copy overlap back at **86.5 %** (from 62.7 %), because the whole `--load-mode` x stage interaction was the LOADER's host staging allocation, not the ring.  So the 3-GPU handoff no longer owes "why does 24.7 not reproduce here": it reproduces as soon as the load mode is healthy, and the handoff carries that as a precondition.
| [`host-memory-unification/`](host-memory-unification/README.md) | **the unified host-side buffer/memory policy** (H2D/D2H + weight loading): the delivery allocates host memory four different ways — the driver's pinned pool (`hipHostMalloc`), a `malloc`'d CPU-buft staging block, an anon `mmap` + `MADV_HUGEPAGE` + `mlock` + `hipHostRegister` range, and a VMM `cuMemCreate(HOST)` mapping — and the *shape* alone was measured to move staged decode by 50 % on a path that never touches those buffers ([`adaptive-kv-stream-comparison/PROGRESS.md`](adaptive-kv-stream-comparison/PROGRESS.md) §S3.9: every `--load-mode` 24.7 t/s and 86.5 % copy overlap with the seed arm, against 16.5 t/s and 62.7 % without it).  The pattern already exists four times in-tree under three names (the KV pool mirror, the stage mirror, the host-expert pool, and now the loader arm), so the campaign is to name it once: one allocator API (`owned`/`device-accessible`/`locked`/`page-aligned`/`growable`), every site migrated, the loader's async-upload overlap KEPT, and the census of remaining `hipHostMalloc` users driven to zero or given a written reason (the KV spill's VMM host mapping is not CPU addressable, so it keeps its own shape) | **OPEN — nothing implemented, nothing in `patches/`, no block proposed, no `TODO` handle taken (its own `-wip` revision track).**  Seeded by the maintainer's own proposal and by `LLAMA_LOAD_ANON_MLOCK` on the fork's `wip/adaptive-kv-stage`; its first item is the deciding experiment (own the pages AND keep the async upload, via `hipHostRegister`), because the seed arm currently drops the ring and that is what decides whether "one allocator" is real or whether the driver's pool is unusable in some process states.  Read the `README.md` §3 for the rung list (U1-U6) and §6 for the hazards already paid for (`hipHostRegister` is not a pin per rocm #14771; `hipHostMalloc` costs 2.2 s + 1.1 s of a ~10 s load; the *cause* below the identical API/ioctl call counts is still unnamed) |

**Shipped (2026-11-29, r379) — `state-stage-per-device/` is no longer a campaign: it is blocks `0009` / `0012` /
`0014`.**  The split plan and the appended iface member are block 09, the per-device packed pinned state stage and
its census are block 12, and the `d2h:` census is block 14; the record moved to
[`../archive/work/state-stage-per-device/`](../archive/work/state-stage-per-device/README.md).  It came out of
contributor PR #375 (a `reported` row in `CONTRIBUTORS.md`), and the review round that shipped it found a real
latent bug in the bargain (a mid-row window wrote the wrong rows — `INVARIANTS.md` r379).

**Closed (2026-11-09 — issue #281 resolved and the campaign archived; superseded in r262, artifact archived in
r285).**  Its two halves are both delivered: `A` (the *buffered* coalesced prefill read,
`MOE_HOST_POOL_STAGE_SPAN` no longer gated on `MOE_HOST_POOL_DIO`) shipped as a **block-12 amendment in r232**,
and `B` (the fill source) was staged as an **optional artifact** — +38 % *on top of* `A` and −41 % on its own, a
page-cache-headroom bet that could not be a default.  **`B` is no longer an artifact:** r262 promoted the wider
question into the delivery as `MOE_HOST_POOL_TRANSPORT` / `--load-mode buffered|auto` (`TODO` #306 retired), so
the artifact lost its premise and was archived at r285 (`TODO` #324) —
[`archive/work/host-pool-fill-src/`](../archive/work/host-pool-fill-src/README.md) keeps its cut and the r241
numbers.  The campaign record is
[`archive/work/host-pool-fill-transport/`](../archive/work/host-pool-fill-transport/README.md).

**Closed (2026-11-07, r234 — `TODO` #271 resolved and #272 closed; one visibility line ships).**  The
prefill expert transport's two questions, measured on 1 x R9700 (gpu0, a Gen5 **x8** slot) with the
Flash-Next mirror/pinned configs:
[`archive/work/host-expert-transport/RESOLUTION.md`](../archive/work/host-expert-transport/RESOLUTION.md).
**#271**: the 50 declined tables are a *transient, designed* state (the prefill's compute layout takes the
slab chunks their arenas lived in; the drop re-arms them before decode) and the fallback is **free** —
1826 t/s declined against 1824 t/s staged, because the scheduler's own upload is one bulk copy on the
same copy stream.  Both "fixes" are worse (staging them through the pinned tier's kernel: **-10 %**;
one bulk copy each: ±0 %), so what shipped is the decision line + the census split.  **#272**: the
archived band's **upper edge does not exist** on the current tree (the copy-engine arm beat the gather in
4/4 runs at `-ub 8192` and ties at 16384; the gather still wins by 20 % at 2048), and the "8192 stall" is
the box's **period-2 bimodality** (identical runs 1873/2177/1865/2180 t/s, amplitude 16 %, cause
unidentified; `GGML_SCHED_STAGE_SLOTS=16` changes nothing).  On the **pinned** tier the shipped staging
kernel is the slowest engine (+12.8 % for not staging at all, -16 % for forcing the gather) — recorded,
**not defaulted**: the winning arms are bimodal, the 2048-5120 crossover is unmeasured, and the ranking is
tier-shaped.  Every arm is now documented with its prefill effect in `ENVIRONMENT.md`.

**Closed (2026-11-06, `soar`, second pass — `TODO` #276, #277 and #278; nothing ships, no stub created).**  On the
3 × R9700 box (three PCIe 5.0 x16 links, the **canonical** prior `6195152358e1…`, tree `622d017f…` = r229) the three
transport handles closed together:
[`archive/work/host-expert-parity/RESULTS-2026-11-06-soar.md`](../archive/work/host-expert-parity/RESULTS-2026-11-06-soar.md).

* **#276 (the demote's copy submission) — unreachable by construction.**  PR #267's hazard needs a small pinned copy
  *and* a paired all-reduce; the delivery never has both.  On `-sm tensor` — the only layout with an intra-token
  all-reduce (`all-reduce: … RCCL ring` in the log) — the demote declines **100 %** of offers, `0 demoted /
  14 480 geometry (structural)`, because a split table has no contiguous pool image (`t.n_slices != 0`); on
  `-sm layer`, where it does fire (**7 862** copies, 4 771.4 MiB), there is no all-reduce to poison.  Re-entry: only
  if the demote is ever extended to a split table (a strided 2-D D2H — r113 measured that class as a 2× decode loss).
* **#277 (precopy) — retired with it**, by its own condition ("only if #276 leaves a residual on a multi-device arm").
* **#278 (the arena across a decode→prefill transition) — measured, not worth a code change.**  The drop is real:
  Flash-Next, one GPU, `-c 204800 -ub 6144` gives 3 `moe_cache_evict_slab_range` events (1 062 MiB) and one
  `re-armed 12 stood-down expert-cache tables`.  The cost is bounded by the evicted bytes — 37-56 ms, i.e.
  **≤0.2-1.2 % of the prompt** — and invisible where it matters: three identical 4 096-token rows measure the
  post-transition one **+15.8 %** over its predecessor.  On the 3-GPU `-sm tensor` field shape there are **zero**
  events.  The cheap reproduction is **Q8_0** 35B-A3B (2 events, 380 MiB, `re-armed 3 stood-down` twice, the
  post-transition row **+2.0 %**) — `Q4_K_M` cannot show it, because its whole set is 18 662 MiB, the arena clamps
  at `n_experts` and its priming pass reserves the work region at the width the real prefills need; that clamp is
  the trap to know.  Re-entry: an arena *exactly* slab-full with short (≤4k) prompts, or the 56 GiB rig measured
  directly.

**The closes correct the r228 frame** (`PR-267-REMAINDER.md` §3.0/§3): 0003b is not "the field prefill's main
residual" — that residual at `auto` is the near-mirror **miss path**, which `SINK=0` already takes.  What remains of
the PR is `#279` (narrow-2, an A/B), `#280` (the crossover table + P0.2/P0.3's DIO-buffered and span-reach pairs) and
the handle-less touch sweep.  No delivery change, `release.json` and `patches/` untouched.

**Closed (2026-11-07, `radix` + `soar` — `TODO` #280 and #279; nothing ships, no stub created).**
[`archive/work/host-expert-parity/RESULTS-2026-11-07-radix.md`](../archive/work/host-expert-parity/RESULTS-2026-11-07-radix.md) is the
crossover table (mirror 83.8 t/s / 1 895 prefill at 46.8 GiB pinned, `auto` 97.9 % 75.6 / 1 431, `-lme 44`
93.8 % 76.2 / 735, `-lme 36` 76.8 % 76.1 / 1 037 — **decode-parity down to 77 %, prefill-parity nowhere**) and
it shipped its own defect (the band-transition tail: the pool's re-layout fill order, r231).
[`archive/work/host-expert-parity/RESULTS-2026-11-07-narrow2.md`](../archive/work/host-expert-parity/RESULTS-2026-11-07-narrow2.md) closes the
last PR #267 mechanism: **#279 (0003a, the narrow-2 `cudaMalloc` preference) is a measured "do not implement"**.
The pin's eviction branch is **unreachable on every shipping shape** — the pin's VA spare *is* the draft context's
own reserve (kv + compute + slack) minus the headroom, because the MoE preflight skips `slab_extend` at the
priming sizing, so it exceeds the compute region by construction (four probes on two boxes, all `unmapped VA
spare`); forced with `GGML_CUDA_SLAB_RESERVE_MIB`, the eviction is bounded by the region and **re-absorbed**
(identical final arena MiB, identical decode hit rate, decode/prefill within noise across six interleaved arms);
and the preference cannot avoid it — its fallback eats the free VRAM its own guard checks, so the pin is retried
13 ms later with the same eviction, while a latched version would spend the evicted bytes of cushion permanently
to save one ~20 ms re-fill.  The reference implementation is kept as a diff beside the record and is **not** an
`optional/` artifact (it is inert by arithmetic on any hardware, not merely unvalidated here).  What remains of
PR #267 is the handle-less `MOE_EXPERT_CACHE_TOUCH` sweep and the policy half in `host-expert-coverage/`.
`release.json`, `patches/` and the fork branch are untouched (still r231).

**The same day's fifth pass closed the campaign's LAST open item — PLAN P1.3** — and with it the PR's 0002
([`archive/work/host-expert-parity/RESULTS-2026-11-07-touch.md`](../archive/work/host-expert-parity/RESULTS-2026-11-07-touch.md)).
`MOE_EXPERT_CACHE_TOUCH=3` damps churn exactly as PR 0008 claimed (**-17.3 %/-18.3 %** demotions, **-27 %** sink
uses) and buys nothing measurable: decode **+1.3 to +2.2 %** at 93.8 % coverage over six interleaved reps (inside
this box's spread), prefill flat, for **0.78/0.81 pt** of arena hit rate and **+35 %** cold-served misses, so the
**default stays 2** and the knob is documented with its trade.  **Sparse registration (0002) closes as not needed**:
the cold path it would have registered for is live in the tier itself and served **3.27-4.58 %** of all reaches
(15 147-21 206 misses) with **zero** declines.  Text identical across the knob (`0e3ed3d279f6`).  **The campaign
therefore has no open measurement left** — every mechanism in PR #267 now has a verdict, and the only outstanding
thing is the external close of the PR itself (posted as *integrated rather than merged*).

**ARCHIVED (2026-11-07) — `wip/host-expert-parity/` moved to
[`archive/work/host-expert-parity/`](../archive/work/host-expert-parity/README.md), and PR #267 is CLOSED as
*integrated rather than merged*.**  The five measurement passes, the per-patch verdicts and the arm harnesses went
with it; there is no stub here and nothing of the campaign is in flight.  Every patch of the PR has a verdict
(0001/0005/0010 absorbed, superseded or rejected with a number; 0002 closed as not needed; 0003a/0003b/0004/0006/0007
closed by measurement or construction; 0008 measured with its default unchanged; 0009's policy half lives in
`host-expert-coverage/`).  The status reply is
[PR #267 comment 6707697957](https://github.com/stew675/llama-cpp-rdna-boosts/pull/267#issuecomment-6707697957).

**Opened (2026-11-06, r224 tree) — `host-expert-parity/` (now `archive/work/host-expert-parity/`)**, the two questions the r224 promotion left.  (1) **Parity on a fast host link:** r224's demote economics were measured on a box whose link its own calibration puts at ~26 GB/s; `radix` (Ryzen 7 9800X3D, 93 GiB, one R9700) negotiates **PCIe 5.0 x16** (`32.0 GT/s`, width 16) and is much closer to `briansp2020`'s rig, so the exchange rate, the break-even reuse and the mirror-vs-partial gap are re-measured rather than inherited — and on this box (86 GiB available) `-lme auto` mirrors, so every parity question lives inside the `wip/bench-56gb/` 56 GiB rig, which *is* the "middle band" the r224 fill-mode code's own comment calls unmeasured.  (2) **PR #267's remainder:** the per-patch re-assessment is in its `PR-267-REMAINDER.md` — 0001/0005 absorbed, 0010 rejected with a number (a bounce-ring cap costs 8-25 % of prefill, and r224's span coalescing addresses its premise instead), 0009's registration half moot and its policy half owned by `host-expert-coverage/`, and four mechanisms still open as `TODO` #276-#278/#279 with #280 as the measurement.  Two reproducibility gaps found while opening it: the frozen heat prior the record quotes (`sha256 6195152358e1…`) is **not on this box** (the model-dir sidecar is mode 644 and hashes `a07822d3…`), and no prefill-logit base here matches the r224 tip (they are r191-era, `50d9e90ee` / `561696677`), so both must be re-frozen/re-recorded before any number is comparable.  No delivery change.

**Opened (2026-11-05, block 15 tip `790686b53`) - three host-expert campaigns and one rig, from reproducing
`briansp2020`'s 56 GB-container numbers**
([PR #267 comment](https://github.com/stew675/llama-cpp-rdna-boosts/pull/267#issuecomment-6644149816); the config
handed back is `wip/bench-56gb/runme-56gb-mirror.sh`; **one of the three has since closed**
([`archive/work/host-expert-mirror/`](../archive/work/host-expert-mirror/RESOLUTION.md), 2026-11-05 -- the
transport question was measured and capped, `WORKLOG.md` 261105.008)).  The measured base is
[`bench-56gb/RESULTS.md`](bench-56gb/RESULTS.md): host expert set 46.84 GiB, so the budget that buys a mirror is
`-lme 47`; a mirror gives 78.5 t/s decode and 1802 t/s prefill with **0 MiB of drive reads**, against his 82.7 /
1949, and every partial tier measured is a cliff (97.7 % coverage costs 25 % of the first prefill, 92.4 % costs
half of it).  The tier's own campaign is archived and its shape questions are answered, so what came back is
policy (`host-expert-coverage/`) and the split
(`host-expert-split/`).  The KV pool's share of the same session went into
[`kv-residency-cleanup/` §2.4](kv-residency-cleanup/README.md) (a **4.27 %** hit rate at `-c 204800`, to be
reconciled with A17's 86.0 % at 102 800 before any default moves) rather than a new campaign, because that one
already owns the pool-size policy.  Cross-arm numbers land in `ENVIRONMENT.md` and `INVARIANTS.md` when the code
lands, not before.

**Retired (2026-11-04, r213 audit) — two campaigns left `wip/` for `archive/work/`, and four `TODO` items retired with
them.**  `host-pool-speed/` is
[`archive/work/host-pool-speed/`](../archive/work/host-pool-speed/RESOLUTION.md): its results shipped in r207 and its
remaining tier question was answered by its own successor, so `archive/work/host-expert-eager-push/` **subsumed and
obsoleted** it — which also killed the two items that existed only to make its `push` transport viable (`TODO` #137,
#138), while #139 (closed by r211) and #140 (the read-ahead, **built and measured as a loss in both bands**) went with
it.  `no-xnack-and-avalon/` (never in the table above — an analysis note, not a campaign) is
[`archive/work/no-xnack-and-avalon/`](../archive/work/no-xnack-and-avalon/RESOLUTION.md): the question is answered, the
techniques it recommended are shipped or superseded, and the mode it was written against (`--host-experts window`)
never shipped.  Both archived directories carry a `RESOLUTION.md`; no stub was left here.  `TODO` #131/#132/#133/#136
stay open (they describe the **shipped** modes) with their record paths repointed at the archive.  See `WORKLOG.md`
261104.005.

**Promoted (r224, 2026-11-06, block 12) — `host-expert-split/`**, now
[`archive/work/host-expert-split/`](../archive/work/host-expert-split/HANDOVER.md).  Three things shipped from it: the
pool's content is ranked by the **DECODE** counter (`MOE_HOST_POOL_RANK=decode`, `combined` = the parallel-slot
workaround, `TODO` #275), an admitted miss **demotes** its arena victim into in-budget pool headroom
(`MOE_HOST_POOL_SINK=1`), and the prefill's per-expert `O_DIRECT` reads are **coalesced** into one read per run of
missing experts (`MOE_HOST_POOL_STAGE_SPAN=1`, prefill **+81 % at `-lme` 12, +14 % at 36`).  Two findings went with it
as `INVARIANTS.md` facts: the heat prior is an **adaptive measurement input** (a writable map learns the benchmark
prompt, so the frozen real-world map is the reference and the campaign's original "+21.7 %" was prior leakage), and
every ggml `INFO` counter line needs **`-lv 4`**.  A third outcome was a bug fix, not a feature: the exit-time heat
flush ran after the tables were dropped, so a run shorter than the 60 s debounce rewrote a curated map as a 32-byte
stub.  No stub was left in `wip/`; the record moved whole.  See `WORKLOG.md` 261106.012 and the r224 entry.

**Promoted (r209, 2026-11-03, blocks 09/11/12/15).**  PR #269 (`@overdoingism`, `wip/windows-host-memory/`) was
folded into the blocks that own each concern and shipped as **`v16-6050b467c-r209`**: the WDDM free-VRAM figure
behind `cudaMemGetInfo` (`GGML_CUDA_WDDM_FREE`, block 09, with the new `ggml-cuda/wddm-mem.cu`), the Windows
working-set release in `llama_mmap::unmap_fragment` (block 09, so `LLAMA_LOAD_RELEASE_MMAP` stops being a no-op
there), `GlobalMemoryStatusEx` as the available-RAM figure for the host pool's fill mode and both RAM ceilings
(blocks 12 and 15), and the qwen4exp PLE prefetch through `llama_prefetch_rows` (block 11).  It is **Windows-only
and provably inert on Linux**: the four changed TUs preprocess to identical token streams apart from
`__FILE__`/`__LINE__`, the one header edit is inside `#if defined(_WIN32)`, and the new `.cu` is an empty TU
elsewhere -- which is why it could ship with coherence text byte-identical to r208 (1 GPU `897 a77fa8c1107a`, 3 GPU
`964 eab86065e67e`), prefill-logit KLD 0.000000 / 100.000 %, per-block 4/4 and no GPU faults.  **The Windows arms
are the submitter's numbers** (one R9700, one model, one run per arm; the exact four-commit combination was never
built by them either, commits 3+4 were measured together, and commit 1 is ~2 t/s *slower* on their headless card);
the re-entry conditions are in [`../archive/work/windows-host-memory/RESOLUTION.md`](../archive/work/windows-host-memory/RESOLUTION.md).
The campaign directory moved there with a `RESOLUTION.md` and no stub was left.  See `WORKLOG.md` 261103.014.

**Promoted (r301, 2026-11-17, block 16).**  `prefill-duty-cycle/` left `wip/` for
[`archive/work/prefill-duty-cycle/`](../archive/work/prefill-duty-cycle/README.md) and ships as the **new
official block `0016`**, together with the r300 fair-share prompt admission that block 12 had been carrying as an
amendment (`TODO` #339: the maintainer deferred that structure call to this session, which chose `0016` over a
`03xx` because the policy is settled and gated).  `LLAMA_SERVER_PREFILL_DUTY` is **default 16**: up to `K-1`
decode-only steps before a prefill step, and the burst is capped in TIME by the last prefill step's own measured
duration, which is what makes one number safe across shapes whose per-step fixed cost spans 2 ms to 196 ms.  The
same session closed `TODO` #338 (the fairness gate's ratio bound is now derived from the short prompt's own
measured step count and per-step cost, and the attendance-pool arm's "2.6x against a 5.7x ceiling" was shown to
be the pool's 1.30x per-step read with the short prompt admitted on its first step, not a scheduler defect).
`v17-4f9dfa0e3-r301`; record `WORKLOG.md` 261117.001.

**Shipped (2026-10-26, r149, block 09 — `TODO #107` closed).**  `graph-replay-placement/` left `wip/` for
[`archive/work/graph-replay-placement/`](../archive/work/graph-replay-placement/README.md) and its fix
shipped: the graph-cache key now carries the subgraph's weight identity, so a split graph's per-layer
subgraphs stop sharing one entry and decode replays.  **+13.5 %** on 2x R9700 x8 Flash-Next IQ4_NL
`-sm tensor -ncmoe 48` (37.7 -> 42.8 t/s), +12.0 % on the same shape at 3 devices, +1.4-2.0 % with a
`draft-mtp` draft, flat on 1/2/3-device dense, `-sm layer` and `llama-bench tg128`; a 3-device
tensor-split **dense plain** decode still loses 6-9 % (carried as `TODO #109`, with the
`GGML_CUDA_ALLREDUCE=internal` lead).  The campaign record — including the assessment of
`briansp2020`'s PR #230, which found the diagnosis, and the reasoning for dropping its identity-free
compare half — is [`archive/work/graph-replay-keys/`](../archive/work/graph-replay-keys/README.md).
  **r158** then removed that compare's *cost* without touching what it compares (in-place compare over a
  source-packed store; the graph key built once per call), and declined the identity-free compare a second
  time when the submitter re-offered it as an opt-in: `archive/work/graph-replay-keys/README.md` §6,
  `benchmarks/2026-10-27-graph-replay-props.md`.

**Retired (2026-10-26, r144 — `TODO #36`, no delivery feature).**  `moe-cpu-overlap/` left `wip/` for
[`archive/work/moe-cpu-overlap/`](../archive/work/moe-cpu-overlap/RESOLUTION.md) at the maintainer's call:
O0 (the campaign's own gate, "< 20 % of the token, park it") measured the MoE miss traffic at **0.1-0.4 %
of a decode token** at the delivered arena (2x R9700 x8 + Flash-Next IQ4_NL, `-ncmoe 48`, 85 % residency,
2000-token decode) and **7 %** at the 2 048 MiB/device floor — 3.3 vs 55 MiB/token of H2D, i.e. 0.12 ms to
2.0 ms of a 28.4 ms token — so a CPU worker computing the cold experts beside the GPU would recover ~1 %,
for a change that must break graph capture at every `MUL_MAT_ID` and mix CPU numerics into the layer.  The
item was **retired outright, not parked**, and the CPU/GPU overlap was not implemented.  The profile's own
findings became `TODO #107` (above) and shipped as two r144 diagnostics (the cache's traffic-report
denominator and the `GGML_CUDA_GRAPH_TRACE` graph-call census).  Evidence:
[`archive/work/moe-cpu-overlap/FINDINGS-2026-10-26.md`](../archive/work/moe-cpu-overlap/FINDINGS-2026-10-26.md).
**Addendum (2026-10-29):** a copy of that campaign's `README.md` is kept back **in `wip/moe-cpu-overlap/`**
on the maintainer's instruction — it is there as the record that this was investigated and rejected, so it is
not re-investigated.  It is listed in the table above as RETAINED; it is the one intentional exception to the
"no finished campaign in `wip/`, not even a stub" rule, and a future `wip/` audit must not delete it.

**Shipped (r138, 2026-10-25, no block renumbered — the whole set re-based).**  The campaign record (it never
needed a `wip/` staging area: it ran as one session against the released chain) is
[`archive/work/rebase-2026-10b/`](../archive/work/rebase-2026-10b/README.md): the 15-block set was
replayed from `3f03b1772` (2026-10-24) onto **`6050b467c`** (2026-10-25, 21 upstream commits) and shipped as
**`v15-6050b467c-r138`**.  It is small but semantic: upstream #29948's fused FFN gate/up+GLU MMQ duplicates
block 08's RDNA fused gate path (both now ship, arch-disjoint, on one dispatch) and #31028's merged-tensor
qwen4exp HC layout subsumes block 11's two-GEMM down/inject pair.  Prefill-logit KLD 0.000531 / top-p
98.863 %, per-block build gate 15/15, `plain == draft-mtp` byte-identical on the dense/MoE/Flash-Next arms.
The per-collision table and the two process lessons are in that directory's `README.md` / `DECISIONS.md`;
see `WORKLOG.md` 261025.008.

**Shipped (r127, 2026-10-24, no block renumbered — the whole set re-based).**  `rebase-2026-10/` left
`wip/` for [`archive/work/rebase-2026-10/`](../archive/work/rebase-2026-10/README.md): the 14-block set was
replayed from `097cf33d9` (2026-10-12) onto **`3f03b1772`** (2026-10-24, 261 upstream commits) and shipped as
**`v14-3f03b1772-r127`**.  Every block kept its number; the chain is 14 commits with no fixup commits
(the four rung fixups were folded into the blocks that own them), `scripts/gate-per-block-build.sh` is
**14/14**, and `validate-set.sh` is green on a fresh tarball.  Conflicts were resolved semantically, not
mechanically: upstream's chunked GDN kernel stays *behind* ours (gfx1151 A/B: ours +3.2 %, KLD 0.000074),
upstream's fused QSA mask op exists but qwen4exp keeps the delivery's derived-visibility selection
(CORDON, twice — #30640 and #30965), upstream's `hc_stream_mean()` subsumed our `build_hc_mean()`, the
chunked CUDA graphs moved our AR-stage hook to the last chunk's capture, and the op count was recomputed
(109 at the tip).  RDNA3.5 was validated on `halo` for the first time (GDN A/B, QSA sparse-vs-dense PPL
2.2399/2.2429, Flash-Next `plain == draft-mtp`, DFlash2 `plain == draft-dflash`, op tests).  The campaign
record (`README.md`, `STATE.md`, `DECISIONS.md`, `GOTCHAS.md`, the surveys) is preserved under
`archive/work/rebase-2026-10/`; see `WORKLOG.md` 261024.008.

**Promoted (r136, 2026-10-25, block 12).**  PR #225 (`@overdoingism`, `wip/server-park-idle-slots/`) left
`wip/` for [`archive/work/server-park-idle-slots/`](../archive/work/server-park-idle-slots/RESOLUTION.md):
`llama_memory_seq_park()` parks the resident idle slots at the top of a unified KV cache and moves the
running slot to the low cells, so a request that runs alone sees the same `n_kv` and cell indices as with
`LLAMA_SERVER_LAZY_IDLE_SLOTS=0` (27B + DFlash2, 4 slots, `cache_prompt: false`: 16/16 rounds and 32/32
equal to lazy-off, against 13/16 and 13/32 for #210).  `LLAMA_SERVER_PARK_IDLE_SLOTS` is on unless `0`;
a cache that cannot park keeps #210.  The delivery added the `--no-cache-idle-slots` fallback (leave the
slot resident instead of clearing it).  `GREEDY-PURITY.md` §57, `WORKLOG.md` 261025.006.

**Promoted (r133, 2026-10-25, block 05).**  PR #223 (`@overdoingism`, `wip/fa-band-skip/`) left `wip/` for
[`archive/work/fa-band-skip/`](../archive/work/fa-band-skip/README.md): the fully-masked KV-group skip now
reaches the **decode/verify band** as well as prefill, so a resident idle conversation no longer taxes the
active one's decode (`GGML_CUDA_FA_BAND_SKIP`, default on, band predicate only).  Measured on the r130
`--kv-unified` shape: 50.8 -> 41.7 ms/step (-18 %, token ids identical; -20 % with a DFlash2 draft), and
-0.6 % (not a tax) with nothing to skip.  The band's skip loops existed but had never been reached, so the
delivery added the decode-width packed-hole op cases that are its oracle.  See `GREEDY-PURITY.md` §37,
`WORKLOG.md` 261025.003.

**Promoted (r123, 2026-10-24, block 09).**  `ngram-mod-host-experts/` left `wip/` for
[`archive/work/ngram-mod-host-experts/`](../archive/work/ngram-mod-host-experts/EVIDENCE-2026-10-24.md):
the "`ngram-mod` halves decode with host-resident experts" report (TODO #59) is the **expert-cache verify
band** — the draftless n-gram speculators default to a 48-64 token draft, so every verify batch was wider
than the 16-token RDNA4 band and the routed experts streamed from host memory on every step.  `common` now
clamps an enabled n-gram speculator to `band - 1` (block 09, kill switch
`LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0`); the documented combo went 73.9 -> 168.3 t/s on the measured cell.

**Promoted (r121, 2026-10-23, blocks 11 + 10).**  `qwen4exp-dflash2/` left `wip/` for
[`archive/work/qwen4exp-dflash2/`](../archive/work/qwen4exp-dflash2/RESOLUTION.md): the qwen4exp graph now
exports the **HC-averaged** layer input that a DFlash2 drafter taps (`build_hc_mean()`, gated on
`cparams.embeddings_layer_inp[il]`, no new knob), so `--spec-type draft-dflash` attaches to
Qwen3.8-Flash-Next: +40 % (code) / +91 % (recall) decode over plain at 3 GPU tensor + `-ncmoe 48`, six
`plain == draft-dflash` text-identical arm pairs, prefill logits unchanged.  **TODO #94 is retired.**  The
validation also found and fixed a slab defect (a peer copy into an ungranted slab range aborted
`-sm layer` + `-ncmoe` at warm-up; block 10).  See `WORKLOG.md` 261023.006.

**Promoted (r119, 2026-10-23, block 12).**  `state-restore-batch/` left `wip/` for
[`archive/work/state-restore-batch/`](../archive/work/state-restore-batch/RESOLUTION.md): PR #209
(briansp2020) batches the device writes of a context state restore through the save path's pinned
`state_stage`; `LLAMA_STATE_ASYNC_READ` is the A/B kill-switch.  On 2 GPU `-sm tensor` a 1571-token
restore measured 35B-A3B 49 -> 40 ms, Flash-Next 89 -> 75 ms and the DFlash2 draft arm 68 -> 58 ms;
one GPU is about 2 ms slower, accepted for the multi-device win.  Restored 48-token text equals a
fresh run, and the four-axis MTP text/acceptance and the prefill-logit KLD are unchanged.  See
`WORKLOG.md` 261023.004.

**Closed (2026-10-23, r116/r117).**  `three-gpu-performance/` left `wip/` for
[`archive/work/three-gpu-performance/`](../archive/work/three-gpu-performance/RESOLUTION.md) with a
`RESOLUTION.md`, and **`TODO #51` is retired** (its remaining plain-decode residual is an accepted
limitation in `TODO.md`): the 2026-10-16 field/MoE headline (2 GPU
84.4 vs 3 GPU 56.9 t/s) does not reproduce — the same config measures **2 GPU 93.4 vs 3 GPU 131.2 t/s
(+40.5 %)** on r116, and every speculative arm of the 24-cell `{2,3} x {none,mtp,adaptive} x
{partial,resident} x {tensor,layer}` matrix is at least as fast at 3 devices once the expert arena is
100 % resident (+14 % / +23 % tensor, flat `-sm layer`).  The dominant residual is the **identity cliff**:
an arena one arena unit per table short of 100 % drops *every* table off the identity fast path
(40845 vs 40925 MiB = 46.7 vs 65.0 t/s), **fixed in r117** (block 09, `MOE_EXPERT_CACHE_IDENTITY_PREF`,
`TODO #93` closed: 46.7 -> 59.5 t/s, shipped in **r117**); the all-reduce is retired for throughput
(2.9 % of decode at 3 devices, `nccl` is 9 % worse); the remaining `-sm layer` loss is a pipeline-stage
property (reproduced on dense 27B at depth, −6.1 %).  Cross-device-count greedy text is **not** a valid
purity gate on the MoE tensor split (PPL is 0.16 % apart; dense and `-sm layer` are text-identical).  See
`WORKLOG.md` 261023.001.

**Closed (2026-10-22, no delivery change).**  `decode-warmup-stall/` left `wip/` for
[`archive/work/decode-warmup-stall/`](../archive/work/decode-warmup-stall/README.md) and **TODO #89 is
retired**: the "residual ~70 ms per-device decode stall" is a **one-time** lazy HIP code-object load per
(module, device), paid inside `common_init_from_params`'s existing warm-up (~300 ms of *cold start* at 3
devices, 0 % of decode, identical count at 300 / 1000 / 1500 tokens).  The same passes resolved the two old
leads: `hipFuncGetAttributes` at ~1.5 ms/call is **librccl** (NCCL init), and the `hipHostMalloc` churn is
the loader's per-tensor pinned staging (`set_tensor_2d`), not decode — that one is a real win (**27B Q8_0
3-GPU load 12.7 -> 9.5 s**) and shipped in **r116** as the block-08 amendment (TODO #90 closed).
See `WORKLOG.md` 261022.011 and 261022.012.

**Closed (r114, 2026-10-22, block 12).**  Two campaigns left `wip/` for `archive/work/` with a
`RESOLUTION.md` each, and both TODO items are retired.  **`#87`** (`host-pool-swap-and-prefill/`):
`MOE_HOST_POOL_DIO` is now **`auto`** (per-box, from `MemAvailable` at the first pool build), the
pool-backed prefill staging fills both tiers with **one kernel launch** (+34 % prefill; the pool now stages
within 0.3 % of `pinned`), and long-session adaptation was **measured and declined** (the oracle-layout
ceiling is ~6 % of the L3 traffic per topic shift; every churning policy costs several times that).
**`#86`** (`moe-admission-quality/`): the 11-pt gap to a static oracle is **foreknowledge**, not admission
and not churn — with the heat map on (the default) the delivered policy measures `h=0.8718` against the
oracle's 0.8765 at the same slot count, and the campaign's number came from an `MOE_EXPERT_HEATMAP=0` run.
The remaining lever was the persisted prior's *band mixing*, which the same release then implemented (`#88`,
band-split heat prior: `h` 0.8747 -> 0.8862 and 0.8698 -> 0.8948 on two prompts, and 48.1 -> 17.6 MiB of L3
per token on the long one, i.e. ~26 -> ~9.5 ms/token at the SSD's 1.8 GB/s).  The same
release fixes two replayer defects that had produced published numbers (the sidecar role-name mismatch, which made
`--pool-init sidecar` silently measure the oracle, and `--mass-band` not reaching the pass loop).  See
`WORKLOG.md` 261022.009.

**Closed (r113, 2026-10-22, block 12).**  The ad-hoc reproduction campaign for TODO #65/#87's disk-I/O half
(`wip/iq4nl-field-pool-decode/`, a harness + logs, never listed in the table above) left `wip/` for
`archive/work/host-pool-layout/` with a `README.md` and a `RESOLUTION.md`: the host pool is now a **layout**
(the arena's complement, ranked by the persisted heat prior), the demand path never evicts or copies the
arena victim into it, the prefill staging reads the pool, and `MOE_HOST_POOL_RAM_PCT` (80 % of
`MemAvailable`) bounds the pinned total.  `MOE_HOST_POOL_BGFETCH` (and the background worker whose SIGSEGV
was #87(a)) was removed.  **TODO #65 is retired** (it did not reproduce) and **#87 is re-scoped** to the three
follow-ups in `archive/work/host-pool-swap-and-prefill/` §7, which r114 then closed.  See `WORKLOG.md` 261022.008.

**Promoted (r111, 2026-10-22, block 12).**  `host-expert-master-drop/` left `wip/` for
`archive/work/host-expert-master-drop/` (with a `RESOLUTION.md`) and **TODO #55 is closed**.  `--host-experts
pool` no longer keeps a full pinned `ROCm_Host` master: the host expert tensors live in the read-only model
mapping (a new device-carrying `ROCm_HostMap` host buft) and every GPU read of them is staged through the
bounded pinned pool -- or a per-table pinned bounce ring when the pool declines -- so the non-swappable
footprint is `MOE_HOST_POOL_FRAC` of the host expert set (18.6 GiB -> **6.8 GiB** at 25 % on 35B-A3B
`-ncmoe 40`; 40.8 -> 11.2 GiB on the 100 GB Flash-Next), the rest being reclaimable page cache / disk.
**A 12 GiB or 8 GiB cgroup that OOM-kills the `pinned` arm runs this one at ~93 t/s**, which is the
larger-than-RAM case the item existed for.  Text identical to `pinned` on 1/2/3-GPU tensor, gemma4 (fused),
Flash-Next and MTP; prefill-logit KLD -0.000000 / same-top-p 100.000 %; `MUL_MAT_ID` 947/947; decode parity,
prefill -1..-6 % (one extra host memcpy per staged byte; a single-ubatch `pp512` on 2-GPU tensor -34 %,
accepted as a known trade of the mode).  Three pre-existing pool bugs were fixed with it: the DIO bounce
race, the worker-vs-static-map use-after-free at exit, and the 3x/order-dependent AUTO budget.  Folded into
**block 12** rather than 09 (the fold needs block 11's fused-slice geometry; blocks 00-11 are byte-identical
to r110).  `patches/` + `release.json` regenerated, `validate-set.sh` and a clean per-block build gate green.
See `WORKLOG.md` 261022.006.

**Closed (r110, 2026-10-22).**  `moe-cache-coverage/` left `wip/` for
`archive/work/moe-cache-coverage/` (with a `RESOLUTION.md`).  **TODO #61** shipped P1 (the offline
routing-trace replayer: `MOE_EXPERT_TRACE` + `scripts/moe-trace-replay.py`) and P3 (metric parity:
covered mass + the global-top-f static bound beside `h` and expert MiB/token), and **closed P2
unshipped**: the per-layer capacity quota measures **+0.0025 h / −1.6 % traffic** on a real 35B-A3B
trace, because per-layer routed mass is flat in the decode band — the campaign's own 0.3-0.5 pt
prediction, for a sizing change that would have to preserve the layer-uniform re-size, the re-arm slot
table and the `slots >= n_used*n_tok` decline bound.  **TODO #64** closed in the same block-09
amendment (host-pool warm order from the device prefill tally, sampled identity decode tally, dead
`moe_cache_observe` removed).  The replayer also quantifies the *real* gap: the shipped policy is
~11 pts of hit rate below an oracle static placement, which is an admission-quality question, not a
slot-allocation one.  See `archive/work/moe-cache-coverage/RESOLUTION.md` and `WORKLOG.md` 261022.005.

**Promoted (r107, 2026-10-22, block 12).**  `spec-draft-mtp-vocab/` left `wip/` for
`archive/work/spec-draft-mtp-vocab/` (with a `RESOLUTION.md`) and ships as **block 12**:
`--spec-draft-mtp-vocab N` (opt-in, default off) makes the MTP draft score a row subset of the LM head.  Four-axis
`-n 3000` on Qwen3.8-27B Q8_0 / 2 GPU `-sm tensor` at `--spec-draft-n-max 7 --spec-draft-mtp-vocab 98304`:
R +1.3 %, P +1.7 %, C +2.4 %, K +0.8 %; greedy purity inside `n_max <= 7` verified with the trim on; the
`-sm tensor` blocker was a `ggml` limitation (a 2-D vocabulary-split tensor could only be read whole) and its fix
is in the block; gemma4 is supported but not beneficial.  PR #205 (martino2k6) is archived verbatim in
`archive/work/pr205-spec-draft-mtp-vocab/`; record `WORKLOG.md` 261022.001.

**Promoted (r106, 2026-10-21).**  `dflash-meta-split-impl/` left `wip/` for
`archive/work/dflash-meta-split-impl/` with a `RESOLUTION.md`; **TODO #78 is closed**.  `-sm tensor` +
DFlash2 now works: the selector's logits are all-gathered on the Meta backend by a new general ggml
collective `GGML_OP_ALL_GATHER`, so its `ggml_top_k`/`ggml_get_rows` over the target's vocabulary-split
`output.weight` projection run locally instead of aborting, and the r54 clean rejection is gone.  Folded
into **block 11** (blocks 00-10 are byte-identical to r105; `ggml-cuda-slab.cu` does not exist before block
10, so re-cutting the chain for an additive last-block change would have rebuilt it for no delivery
difference — recorded in `patches/README.md`).  The same fold fixes the slab's narrow-2 pin (a tensor-split
draft's 1280 MiB compute buffer could not use the unmapped VA spare, so `-sm tensor` + draft + `-ncmoe`
aborted in `graph_reserve`; the pin now yields from the arena) and the pre-existing
`extract_layer_inputs` aborts for any DFlash drafter under `-sm tensor`.  Measured: 2-GPU 27B + DFlash2
`-sm tensor` **84.5 t/s vs 63.4** for the old `-sm layer` config (+33 %), acceptance identical to
`-sm layer`, 3-GPU 61.1, `--parallel 2` green, `test-backend-ops` 3/3, prefill-logit KLD 0.000000 /
100.000 %, dense greedy text byte-identical to r105.  No new environment variable.  See `WORKLOG.md`
261021.016.

**Closed (2026-10-21, r105).**  `async-input-per-origin` (`TODO` #84, issue #201) shipped in
**v12-097cf33d9-r105** as two block amendments: **block 10** keys the ring's ordering state on the host thread
(`std::this_thread::get_id()`) instead of the `cudaStreamPerThread` sentinel — which is `2` in every thread, so
r101's "per-origin" state held exactly one origin — and, with it, owner-only state consumption, the
`has_flush` wait before the empty-queue early-out, and a wrap that issues every origin's queue before the head
is reused (a fourth gap only a correct key exposes).  **Block 06** extends `mmf32`'s default to **RDNA3_5**
(validated on `halo`: 2444/2444, 12/12 deterministic, +1.24 %/+1.42 % prefill, family-switch PASS);
RDNA3 stays opt-in.  The campaign also **withdrew** the r101 credit to this ring for the gemma4 MTP 0 -> 8/10
step: that step is the hipBLASLt solution lottery, pinned by `ROCBLAS_USE_HIPBLASLT=0` at r101 and removed by
r104's `mmf32` (`WORKLOG.md` 261021.014).  Record: `archive/work/async-input-per-origin/` (`RESOLUTION.md`,
`repro/` with the two-thread origin proof); `GGML_CUDA_ASYNC_INPUT_DEBUG` is the new instrument.

**Closed (2026-10-21, r104).**  `hipblaslt-bypass` (`TODO` #82) shipped as **block 06's `mmf32`**: our own
F32 SIMT prefill GEMM for the shapes that used to reach hipBLASLt, so the 35B-A3B/gemma4 F32 prefill is
deterministic by construction instead of by a per-start library lottery — **one logits class in 12/12 fresh
starts** (4/4 at 2 GPU on the release build) and **+5.2 % pp512 / +4.6 % pp2048** with decode flat, because the heuristic's
solution was the slowest in the pool.  The campaign also measured and refuted the two cheap alternatives
(pinning via `TENSILE_SOLUTION_INDEX`/`HIPBLASLT_TUNING_OVERRIDE_FILE`, raising `mmf`'s 16-column cap) and one
in-code prototype that was *better but not worth shipping* (a direct `hipblasLtMatmul` with a pinned solution:
+5.2 % but owes a per-ROCm solution index table).  The false lead worth remembering: the prefill-logit gate's
**self-KLD control is not exact** — the base file stores uint16-quantised log-probs (step ≈ 2.4e-4 nats), so
99.951 % same-top-p is the instrument's floor, not a kernel; judge determinism on the dump hash.  Record:
`archive/work/hipblaslt-bypass/` (`README.md`, `evidence/p0`..`p4`, the standalone kernel oracle);
`GREEDY-PURITY.md` §47.

**Closed (2026-10-21).**  `fa-rdna3-head512-purity` (the r102 gfx1100 head-512 WMMA FA purity question,
`TODO` #81) closed with a *measurement* result: at a point inside the prefill-logit gate's calibrated domain
the promoted rows measure mean KLD **0.001778 / same-top-p 98.967 %** (inside the absolute limits) and are
8x more faithful than a same-kernel ubatch control, while at the wikitext point even that control measures
0.105 / 85.0 % — the point, not the kernel, was the problem.  No row parameter, accumulator precision or
block size moves the number (an fp32 PV accumulator costs -32 % for nothing; `Q_in_reg=true` is
bit-identical at -29 %).  The gate gained a `--family-switch` mode (calibrated point + same-kernel control +
the `FA_DBG_NMSE` op-level accuracy reference); `patches/` and `release.json` are unchanged.  Record:
`archive/work/fa-rdna3-head512-purity/` (`RESOLUTION.md`, `MEASUREMENTS-2026-10-21.md`); see
`WORKLOG.md` 261021.005.

**Promoted (r99, 2026-10-20).**  PR #198 (`@slavap`, `rdna2-fa-followups-todo71-72`) was promoted into
**block 05**: one shared tile K/V type selection (the instantiation and the F16 scratch sizing can no longer
disagree, TODO 71) and an RDNA2-gated checked tail for the last unchecked tile (TODO 72).  Folded rather
than accepted as the PR's proposed `patches-rdma2/` add-on channel, which `release.json`, `apply-all.sh`, CI
and the container images would none of them see.  The non-RDNA2 reach was proven inert before folding (the
checked tail is inside `#if defined(RDNA2)`, the comment hunk is comment-only, the host selection is 1:1 with
the previous order, the tile instantiation set is unchanged and four tile TUs compile to identical gfx1201
ISA).  Record: `archive/work/rdna2-fa-followups-todo71-72/`.  See `WORKLOG.md` 261020.011.

**Promoted (r99, 2026-10-20).**  `todo-56-moe-cache-callback/` left `wip/` and is archived at
`archive/work/todo-56-moe-cache-callback/` with a `RESOLUTION.md`; **TODO #56 is closed**.  The delivery's
rewritten `ggml_backend_sched_copy_input` never called `sched->callback_copy`, the only driver of the
upstream `llama_moe_cache` (`--moe-cache-mib`), so its slot map stayed -1 and the cached layer's
`MUL_MAT_ID` indexed the bank one expert below it (silent wrong values on gfx1201, an HSA fault on gfx1151).
Folded into **block 09**: base's callback call restored in the no-`MUL_MAT_ID`-consumer branch, and the
dead duplicate pruning in `sched_copy_experts` deleted.  `test-llama-archs -s 42` **375/375** (was 373/375),
host-expert greedy text byte-identical, prefill-logit unchanged.  The PR #198 review for the same release is
recorded below.  See `WORKLOG.md` 261020.011.
**Promoted (r98, 2026-10-20).**  PR #195 (`@overdoingism`, `rdna4-band-fetch-ahead`) was promoted into
**block 05**: with q8_0 K and V read in place (decode/verify, head 256) the RDNA4 band runs a kernel
variant that fetches the next K/V batches into registers ahead of use and orders only shared memory at
its barriers.  Default-on (`GGML_HIP_FA_BAND_FETCH_AHEAD=0` is the kill switch), bit-identical everywhere
it fires, two generated translation units of its own so the non-variant kernels keep their compiled code.
Measured +0.7 % decode at 8K and +2.4 % at 110K context, prefill unchanged.  The PR arrived as a branch
under its own `wip/rdna4-band-fetch-ahead/`, and that branch is now merged onto `main` for authorship
(commit `b950be14f`) with the directory moved to `archive/work/rdna4-band-fetch-ahead/` (its
`RESOLUTION.md` records the promotion), so nothing was ever listed here and no stub was created or
removed.  See `WORKLOG.md` 261020.010.

**Closed as not planned (2026-10-31, r186 re-assessment).**  PR #194 (`@briansp2020`,
`set-tensor-async-ring`) was **not** promoted, and the submitter never replied to the r98 review (no
comment, no new commit).  Re-cut on the r186 tree it is still **-1.5 %** (Flash-Next 2 GPU tensor
`-ncmoe 10`, MTP n3, 101.12 -> 99.65 t/s) and -0.3 % (35B-A3B `-ncmoe 10`, MTP n3), neutral on dense 27B;
correctness is intact (greedy text byte-identical on all three cells).  **The r98 attribution is corrected
here: the drain is the trigger, not the cost.**  The r98 re-entry condition was implemented (drain scoped to
a destination overlap, with the copy fenced on the issued batch) and does **not** recover it (99.27, and
196.95 on the 35B-A3B cell, i.e. worse than the unconditional drain): the cost is that these uploads leave
the graph-input ring's batched path (r89 / PR #182) and become one `cudaMemcpyAsync` per upload.  Isolated
with `GGML_CUDA_ASYNC_INPUT_BATCH=0` on the Flash-Next cell: base 101.12, PR 99.65, **base per-copy path
96.96**, PR + `BATCH=0` 98.91 — so the submitter's +2.7 % is real against a *drained* queue, which no
delivery config has.  Also found in the patch: the pinned ring can be freed under an in-flight copy (the
current half's event is only recorded when the ring *leaves* it), and the per-context ring takes no lock.
Record: `archive/work/set-tensor-async-ring/` (`RESOLUTION.md`, "Final assessment").

**Declined (r98, 2026-10-20).**  PR #194 (`@briansp2020`, `set-tensor-async-ring`) was reviewed and **not**
promoted.  It keeps r90's `set_tensor_async` snapshot guarantee (verified: 100.000 % on the FINDINGS-2026-10-
19b self-KLD control at `-ub 8` and `-ub 1`), but its per-context ring drains the graph-input upload queue
(`ggml_cuda_async_input_drain`) before every direct copy, which turns the batched upload kernel
(`GGML_CUDA_ASYNC_INPUT_BATCH`, PR #182) back into per-copy uploads.  On this tree that is **-1.2 %**
(Flash-Next 2 GPU tensor `-ncmoe 10`, MTP n3) and **-2.3 %** (35B-A3B 2 GPU tensor `-ncmoe 10`, MTP n3),
neutral on dense 27B; with `GGML_CUDA_ASYNC_INPUT_BATCH=0` both builds measure identically, which
confirms the mechanism.  The reply on the PR asks for the drain to be scoped to the destination-overlap
case (as `ggml_cuda_async_input_set` already does); re-measure on resubmission.  Record:
`archive/work/set-tensor-async-ring/`.

**Closed (2026-10-19, no delivery change).**  `kv-cell-offset-nondeterminism/` left `wip/` and is
archived at `archive/work/kv-cell-offset-nondeterminism/` with a `RESOLUTION.md`; **TODO #52 part C is
CLOSED** and no stub remains here.  The mechanism is now exact: a sequence's FA result depends on its
cells' KV-tile indices **modulo the per-launch KV-split period** (`pb × nbatch_fa`; a shift by one period
is bit-identical, any smaller shift can flip a near-tie), and under `--kv-unified` every new **decode**
token takes the shared head, so that residue follows the co-resident session's history.  The proposed
band-boundary chunking fix is refuted (the quantum is the period, not the tile, and prompt-start
alignment cannot pin the decode head).  A sufficient fix — period-granular per-sequence cell *ownership* —
was identified and costed (~one period of reserved cells per live session: 960 cells = 30 MiB on the 4B,
1920 = 37.5 MiB on the 35B-A3B) but deliberately not implemented: an upstream allocator redesign with no
throughput win.  Workaround stands: `--no-kv-unified`.  Issue #134 stays upstream-inherent.

**Promoted (r95, 2026-10-20).**  `rdna3-verify-fusions/` left `wip/` for `archive/work/rdna3-verify-fusions/`
with a `RESOLUTION.md`.  PR #192 + PR #193 (`@briansp2020`) grant **RDNA3_0 (gfx1100-1102)** the
verify-band fusions that were RDNA4-only: the 2..8-token Q8_1 pre-quantize fusions and the direct GDN
conv verify path go to **block 10**, the batched f32 `GGML_OP_CPY` run to **block 09**.  Default-on; the
three existing kill switches (`GGML_CUDA_FUSE_Q8_1_VERIFY`, `_GDN_CONV_VERIFY`, `_CPY_BATCH`) turn them
off and no new variable was added.  Measured on gfx1100 against the r94 path: `W = 1..8` probe maxdiff 0
on six model/prefix cells with the same-binary kill-switch identity, `none == draft-mtp n3` text
identical, 4-axis adaptive MTP at `-n 3000` **R +3.6 % / P +3.3 % / C +3.8 % / K +3.7 % / phase-switching
+3.9 %**, batched B=1 flat with B=4 +3.2 % / B=8 +2.2 %, prefill-logit KLD -0.000000 / 100.000 %,
`test-backend-ops` 3130/3130.  gfx1201 is byte-identical to r94 and gfx1151 is inert (verified).  Two
accepted gaps ship with it: RDNA3_0 **multi-device** is unmeasured (the batched CPY is not
single-device restricted and fires ~450/1350 times per MTP run under `-sm layer`/`-sm tensor` on RDNA4),
and **gfx1101-gfx1102 are inside the arch predicate but not explicitly validated** — `TODO.md` #79.
That campaign was the only `wip/` entry added by the review branch, so the open set here is otherwise
unchanged (no stub was created or removed).  See `WORKLOG.md` 261020.006.

**Promoted (r79, 2026-10-17).**  PR #167 (`rdna3-mmvq-moe-q4k-vdr4`) was promoted into **blocks
07/10**: the MoE expert kernel takes `vec_dot_q4_K_q8_1_vdr4_dense`, **default on RDNA3_0**
(+0.83 % tg256, +1.4/+1.9/+2.7 % batched B=1/4/8, 4-axis MTP R/C/K/phase-switching
+1.2-3.0 %; the P axis is -2.7 % acceptance-driven content drift, plain decode on the same prompt
+0.7 %) and an **RDNA4 build-time opt-in** (`-DGGML_HIP_RDNA4_Q4K_MOE_VDR4`, default off: 2-GPU
tg flat, +0.5-1.5 % at the verify widths, mixed MTP).  The same release flips the PR #168 KV prefill
pad to **default-on (8192) on a multi-device split** and inactive on one GPU (3-GPU tensor +2.5 % MoE
/ +0.8 % dense, 3-GPU layer +42 % / +49 %, 1-GPU unchanged).  The PR was never a `wip/` entry on
`main` (it arrived as a PR branch), so the open set was not touched; the record is
`archive/work/rdna3-mmvq-moe-q4k-vdr4/` with a `RESOLUTION.md`.  The P-axis finding is cross-referenced
in `archive/work/three-gpu-performance/README.md` §0.1 (it is not 3-GPU-specific).  See `WORKLOG.md` 261017.002.

**Promoted and rejected (r78, 2026-10-17).**  Three contributor PRs were reviewed; **none of them was
ever a `wip/` entry on `main`** (they arrived as PR branches under their own `wip/<name>/`, so the open
set here was not touched and no stub was created or removed).  **#172 `kv-rot-fwht-fusion`** promoted
into **block 10** (the KV rotation's FWHT runs in the fused rope kernel, and the attention-output FWHT
also fills the projection's Q8_1 cache -- both bit-identical; +1.5 % Gemma4 12B decode).  **#174
`add-rms-norm-q8-decode`** promoted into **block 10** (the residual ADD + `rms_norm_q8_1` fusion now
covers one token, +1.7 % dense 27B decode; bit-identical).  Both are reachable only where the graph
matches: #172 needs NORMAL/NEOX rope, so it is **inert on every Qwen3.x model here** (`rope_multi`), and
#174 is inert where the shared-expert epilogue already eats the residual add.  **#173
`kv-cache-q8-write` rejected**: it folds the q8_0 K/V cache `SET_ROWS` into the #172 kernel, but its
matcher cannot fire on this tree (the ISWA builder interposes the V block between the K rotation and the
K write, and every other model here is `rope_multi`), so it would ship unmeasurable -- re-entry
conditions in `archive/work/kv-cache-q8-write/RESOLUTION.md`.  All three records are under
`archive/work/` with a `RESOLUTION.md`; see `WORKLOG.md` 261017.001 (r78).

**Promoted and rejected (r77, 2026-10-16).**  Three contributor PRs were reviewed; **none of them was ever
a `wip/` entry on `main`** (they arrived as PR branches under their own `wip/<name>/`, so the open set
here was not touched and no stub was created or removed).  **#171 `q8-decode-small-kernels`** promoted
into **block 08** (q8_0 `SET_ROWS` one 32-lane group per block; `rms_norm_q8_1` quantizes from
registers -- bit-identical, MTP decode +0.6-0.7 %, no regression at the verify widths).  **#168
`kv-pad-prefill`** promoted into **block 10** as an **opt-in** tuning value (`LLAMA_KV_N_PAD_PREFILL`,
default off: +2.0 % prefill on 35B-A3B at 2 GPUs and +1.0 % on the dense 27B at 3 GPUs, but -0.35 % at
1 GPU, so it is not default-on).  **#169 `spec-batch-budget` rejected** (its cap-to-1 arm is -16 % on the
MoE at 3 GPUs, -2.7 % in the reporter's own 2-GPU topology, -12 % on the dense 27B; plus the adaptive
controller is fed the uncapped depth, so a burst drains it).  All three records are under
`archive/work/` with a `RESOLUTION.md`; see `WORKLOG.md` 261016.012 (r77).

**Promoted (r75, 2026-10-16).**  `first-prefill-latency/` left `wip/`: the MoE arena is now sized at the
warmup (the priming pass), with the arena sized to the **full** region and the seed capped at the prefill
reclaim boundary (`narrow_floor + ring + wide`) via the shared `ggml_cuda_slab_ring_layout` helper.  Folded
into **blocks 09/10/11** and default-on (`MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` is the kill switch); measured
on the maintainer's GSQ command (1 GPU, 13.8K prompt): arena 15666.6 MiB at load, 97/144 tables seeded,
first-prefill eviction ~6.1 GiB (the band, reclaimed cheaply and re-armed to full), decode 75.0 t/s.  An
earlier persistent-reservation draft (eviction 84 MiB) shrank the arena permanently and was reverted.  r75
then fixed a placement regression this work exposed (the wide compute view aliasing the carved H2D ring;
blocks 10/11).  The `keep-survivors` prototype was inert in this config and stays un-promoted.  Record
moved to `archive/work/first-prefill-latency/` (with a `RESOLUTION.md`).  The 3-GPU decode deficit it
surfaced is revived as `archive/work/three-gpu-performance/`.  See `WORKLOG.md` 261016.009 (r74) and 261016.010 (r75).

**Promoted (r69, 2026-10-16).**  Two contributor PRs from `@briansp2020` (#162, #163) were merged and
folded into their owner blocks (07/08/10; the delivery stays a 12-block set), then archived with a
`RESOLUTION.md` each under `archive/work/`: `rdna3-mmvq-q4k-vdr4/` (gfx1100 dense Q4_K VDR-4 plus the
Q6_K/Q4_K verify row rules; +2.1 % MTP on the 7900 XTX; the RDNA4 arm is a build-time opt-in
`-DGGML_HIP_RDNA4_Q4K_DENSE_VDR4`, default off) and `q8-quantize-fusion/` (fewer `quantize_q8_1`
launches in `-sm tensor` decode; output bit-identical, accepted as a no-regression cleanup).  The same
release reverts `GGML_CUDA_ASYNC_INPUT` to opt-in (`=1`, default off) after a `-ub 8` perplexity
self-comparison exposed r68 run-to-run logits divergence.  See `WORKLOG.md` 261016.001.

**Promoted (r68, 2026-10-15).**  `issue-151-host-path-regression/` left `wip/`: both candidate patches
plus a log-hygiene change shipped in `v12-097cf33d9-r68` (canonical tip `fc6dcad9f`, net tree
`ffe832696698786865f4adf18216a019b61b160e`).  `GGML_CUDA_ASYNC_INPUT` is now **default-on** (`=0`
restores the synchronous path; the reporter measured +1.4 % decode on their slow host), the `O(gathers x
nodes)` GDN state-gather walk is replaced by a per-graph index built lazily on the first candidate
(`GGML_CUDA_GDN_GATHER_INDEX`; local **-0.63 ms host/graph, -13 %**, +0.23 % tg128, reporter +0.3 %), and
the two per-table arena seed notices (`apply_prefill_seed_locked`, `apply_heat_seed_locked`) moved from
`WARN` to the `-lv 4`-only `INFO` level.  Folded into **blocks 09/10**; the record moved to
`archive/work/issue-151-host-path-regression/` (with a `RESOLUTION.md`).  See `WORKLOG.md` 261015.006.

**Promoted (r67, 2026-10-15).**  `block09-cache-ring-arming/` left `wip/`: all three r63..r66 host-expert
regressions (the cache completeness gate on an uneven split, the pageable `-lm none` weight source, and
the carved-but-unarmed H2D ring) are fixed and folded into blocks 09/10/11, together with a fourth,
larger regression the ring work surfaced -- the r66 MUL_MAT_ID helper had regressed the prefill by
~20-23 % (fixed in block 10 `mmid.cu`).  Released as `v12-097cf33d9-r67`; the record moved to
`archive/work/block09-cache-ring-arming/` (with a `RESOLUTION.md`).  The one residual (IQ4_NL field
`--host-experts pool` decode) is parked as TODO #65.  See `WORKLOG.md` 261015.005.

**Closed as refuted (2026-10-15).**  `moe-layer-stagger/` (TODO #63) — with the page-cache confound removed, four disjoint host-layer sets (`0..23`, even, odd, `24..47`) are identical to 0.1 % at `-ncmoe 24`; partial-offload prefill is H2D-bound, so the upload schedule cannot matter.  The wished-for speedup is already the delivery's tail-set host residency (r63 rear-fill: `-ncmoe N` hosts the last N trunk layers).  The record moved to `archive/work/moe-layer-stagger/` (with a `RESOLUTION.md`); the `wip/` entry is deleted with no stub.  Nothing was promoted; no release change.

**Promoted (r65, 2026-10-15).**  Five contributor PRs from `@briansp2020` (#154, #155, #156, #157,
#159) were merged and folded into their owner blocks (06/07/08/09/10; the delivery stays a 12-block
set), then archived with a
`RESOLUTION.md` each under `archive/work/`: `draft-sched2/` (second scheduler for the MTP draft's output
graphs, `LLAMA_DRAFT_SCHED2=0`), `output-pinned/` (pinned output buffer under `-sm tensor`,
`LLAMA_OUTPUT_PINNED=0`), `rdna3-mmvq-vecdot-alu/` (Q4_K/Q6_K mmvq vecdot instruction reductions),
`rdna3-mmb-tile-spill/` (Q4_K-only 128x256 MMB dense tile on gfx1100) and `rdna3-mmvq-q4k-rpb/` (4 rows
per block for a Q4_K verify batch on gfx1100).  None was ever listed in this index (they arrived as
PRs, not as `wip/` seeds).  See `WORKLOG.md` 261015.002 (r65).

**Promoted (r63, 2026-10-14).**  `moe-upload-overlap/` left `wip/`: the campaign's premise (make the
host-expert H2D upload overlap compute) was refuted, but the pivot finding — `-ncmoe N` should host the
**last N** trunk layers, not the first N — is folded into **blocks 09 and 10** and shipped as
`v12-097cf33d9-r63` (real `llama_model_params.n_cpu_moe_from_end`; `LLAMA_HOST_EXPERTS_FROM_END=0` kill
switch).  The same release carries the block-09 cache/preflight fixes (universal preflight, robust
deferred arena sizing, whole-tensor Meta upload for `-lm none`) that fixed the tail-placement decode
collapse.  The record moved to `archive/work/moe-upload-overlap/` (with a `RESOLUTION.md`); the two
residuals (Gemma4 front/tail near-tie drift, the `ggml_backend_meta_set_tensor_async` segmented mid-row
fast path) were investigated and resolved in r64 (see below).

**Promoted / closed (r64, 2026-10-15).**  `gemma4-drift-and-meta-async/` (the r63 residuals) is moved
to `archive/work/gemma4-drift-and-meta-async/` (`FINDINGS-2026-10-15.md`): the Gemma4 front/tail drift
is a proven logits near-tie (accepted as MoE drift, no code), the segmented `set_tensor_async` write is
folded into **block 09**, and the CUDA splice-gather ring ownership bug into **block 10**.  The external
`qwen4exp-mtmd-mtp-assert` candidate (PR #160) is folded into **block 10** (the PR was merged to
`main` for authorship) and its record archived at `archive/work/qwen4exp-mtmd-mtp-assert/`.  Released as
`v12-097cf33d9-r64`.

**Promoted (r62, 2026-10-14).**  `meta-split-copy-splice-race/` (seeded and fixed the same day) was
folded into **block 10** and released as `v12-097cf33d9-r62`: the CUDA compact splice-gather issued its
1-D H2D on `copy_stream()`, but the scheduler's `wait_before_overwrite()` (which guards the graph
allocator's reuse of the split-input buffer across splits) is on the **main** stream, so the H2D raced
the previous split's read and corrupted the `-sm tensor` + `-ncmoe` below-gate path (garbage/NaN on
35B-A3B, gemma4 26B-A4B, Flash-Next GSQ).  One line: gather H2D on the main stream.  The record moved to
`archive/work/meta-split-copy-splice-race/` (with a `RESOLUTION.md`); the residual is the pre-existing
upstream `MUL_MAT_ID` `f16 dup=1` fails/spin already tracked in `MANIFESTS.md`.

**Promoted (r60, 2026-10-14).**  `moe-heatmap-persistence/` left `wip/`: the persistent cross-run expert
heat map (device-side routing tally + on-disk sidecar + seed-at-sizing + heat-ordered layer placement)
was folded into **block 09** and is **default-on** (`MOE_EXPERT_HEATMAP=0` is the kill switch).  Measured
on `MOE_EXPERT_CACHE_MIB=4096`: **+34 % decode over a 48-token turn** (38.15 -> 51.30 t/s, hit 0.767 ->
0.940, fills 11748 -> 2976) and **+10.3 % over 256 tokens** (48.53 -> 53.55 t/s); prefill unchanged.
Gates: same-seed coherence byte-identical, prefill-logit KLD 0.000707 / 98.755 %, MTP `none == n3`,
`MUL_MAT_ID` no regression, `validate-set.sh` green.  The record moved to
`archive/work/moe-heatmap-persistence/` (with a `RESOLUTION.md`); the residuals
(`MOE_EXPERT_CACHE_PREFILL_SEED` repair, the decode-identity tally gap, the dead `moe_cache_observe`)
are in `TODO.md`.  See `WORKLOG.md` 261014.005.

**Resolved (r59, 2026-10-14).**  Issue #139 (`@briansp2020`, the internal all-reduce spin timeout) was
fixed in **block 01**: the spin budget is now wall-clock time (`wall_clock64()` sized by
`hipDeviceAttributeWallClockRate`, because the `clock64()` counter steps backwards on gfx1201 while a
queue is stopped), `GGML_CUDA_AR_SPIN_TIMEOUT_MS` (default 2000 ms) is a soft deadline that reports a
late peer and keeps waiting, and `GGML_CUDA_AR_SPIN_HARD_MS` (default 20000 ms) alone poisons and falls
back to the butterfly.  A same-call butterfly re-run was measured at -20-25 % decode and rejected.  The
record moved to `archive/work/issue-139-ar-spin-timeout/` with a `RESOLUTION.md`; the memory-pressure
half stayed in `wip/host-expert-master-drop/` (promoted in r111: `archive/work/host-expert-master-drop/`).  See `WORKLOG.md` 261014.004.

**Resolved (r58, 2026-10-14).**  Contributor PR #150 (`@overdoingism`, `dflash-layer-inp-preset`) was
merged and folded into the blocks that own each concern, then archived with a `RESOLUTION.md` under
`archive/work/dflash-layer-inp-preset/`: the draft-setup half reads the draft GGUF's
`<arch>.target_layers` and presets them before the target context exists (**block 02**), and the
context half adds the preset API/storage, applies it before the first reserve and skips a no-op
`set_embeddings_layer_inp()` reserve (**block 11**).  A DFlash draft no longer frees and reallocates the
target's compute buffers at the first request (5 -> 4 reserves).  See `WORKLOG.md` 261014.003.

**Resolved (r56, 2026-10-13).**  Four contributor PRs (#146-#149) were merged and folded into the
blocks that own each concern, then archived with a `RESOLUTION.md` each under `archive/work/`:
`rdna4-mmq-select-j/` (block 08), `pageable-bounce/` (block 09), `hc-mix-bf16-16/` (block 10) and
`state-save-merged-reads/` (block 11).  None was ever listed in the table below (they arrived as PRs, not as `wip/`
seeds).  See `WORKLOG.md` 261013.007.

**Resolved (2026-10-13, no code change).**  `moe-topk-fusion/` (TODO item 5(a)) was investigated and
closed: the fused `topk_moe` router already fires at every prefill width on r55 — on gfx1201 (3x R9700)
**and** gfx1151 (Strix Halo, the discovery's own device) — so the campaign's ~188 MB logits-pin unlock
is a no-op and the ~0.5-1.2 % prefill is already in the tree.  Nothing was promoted and no release was
cut.  The record moved to `archive/work/moe-topk-fusion/` with a `RESOLUTION.md`; TODO #5(a) is removed.
See `WORKLOG.md` 261013.006.

**Resolved (r55, 2026-10-13).**  Three campaigns left `wip/`, none of them as a new block -- the
changes were folded into the blocks that own the code (see `WORKLOG.md` 261013.005):
`wshadow-cleanup/` (all 139 `src/` `-Wshadow` sites fixed and `-Wshadow` enabled on the `llama` C++
target; 138 upstream sites -> block 00, the one feature-introduced site -> block 05; two real upstream
bugs found) and `mmvq-rpb-retune/` (`q5_1` rows-per-block now width-dependent -> block 08; `iq4_xs`
closed as a no-win) moved to `archive/work/` with a `RESOLUTION.md` each; `mtp-3gpu-decode/` was
**closed with no code change** (the r38 3-GPU MTP deficit is gone on r54: MTP 74.3 vs plain 55.2 t/s),
its record also moved to `archive/work/`.  TODO #15, #28 and #51 are closed.

> **Reopened (2026-10-16).**  `mtp-3gpu-decode/` was **revived** from `archive/work/` as
> [`archive/work/three-gpu-performance/`](../archive/work/three-gpu-performance/README.md) after a fresh measurement found 3-GPU
> decode *slower* than 2-GPU (56.9 vs 84.4 t/s) at 100 % residency.  The r55 closure is kept as
> `archive/work/three-gpu-performance/RESOLUTION-2026-10-13-closed.md`; TODO #51 is live again.


**Resolved (r54, 2026-10-13).**  Three campaigns left `wip/`, all with a `RESOLUTION.md` under
`archive/work/`: `dflash-meta-split/` (root-caused; a clean `-sm layer` rejection folded into **block
11**, the real fix re-seeded as `wip/dflash-meta-split-impl/`), `meta-segmented-expert-upload/`
(fixed and folded into **block 09**; rejection lifted; perf follow-up re-seeded as
`wip/meta-segmented-upload-async/`, later absorbed into the gemma4 umbrella and promoted in r101 —
`archive/work/fix-gemma-4/RESOLUTION.md`) and `ssm-alpha-beta-fusion/` (re-measured and **closed below the
adoption bar**).  The four-campaign cleanup handover moved to
`archive/docs/HANDOVER-2026-10-13-wip-cleanup.md`.  See `WORKLOG.md` 261013.004 (r54).

**TODO #29 is closed and needs no campaign.** The address-selected `ROPE -> VIEW -> SET_ROWS` fusion was made
bit-transparent in **r25** (`#pragma clang fp contract(off)` in `ggml/src/ggml-cuda/rope.cu`): the W=1 hash is now
the same with and without `GGML_CUDA_DISABLE_ROPE_SET_ROWS`, and issue #67's residual cross-start flip was
localized to hipBLASLt solution selection (external, ROCm/rocm-libraries#12126). The stale `TODO.md` #29 entry was
removed 2026-10-11 (see `GREEDY-PURITY.md` §41 and `WORKLOG.md` 261011.015).

**Promoted (r49, 2026-10-11).**  Three campaigns were folded into the delivery and their records moved to
`archive/work/`: `gdn-conv-device-idiom/` and `q1-0-byte-perm/` into **block 15**, and
`host-memory-reclaim/` into **block 06** (TODO #32 and #54 closed).  The reclaim's fix differs from its
plan: the loader now unmaps each tensor's mapping right after its device upload instead of the moot
steady-state `madvise` (measured: 122.5 -> 55.4 GiB peak on the 100 GB Flash-Next IQ4_NL).  Its
remaining `--host-experts pool` half is re-seeded as the new
[`host-expert-master-drop/`](../archive/work/host-expert-master-drop/README.md) (promoted in r111).  Record: `WORKLOG.md` 261011.017 (r49).

**Closed on seeding (2026-10-11).** Two campaigns seeded earlier the same day were closed at the maintainer's
call and removed from `wip/`: `sched-cross-backend-events/` (TODO #33 — dropped; the reporter files PRs often and
would have raised it if it still mattered) and `lfru-host-weight-migration/` (delivered/integrated in a different
form) plus `rdna-boosts-all-patch-hygiene/` (already resolved). The last two have a resolution record under
`archive/work/<name>/`; the first was dropped outright. `TODO.md` #33 and the parked LFRU / patch-hygiene entries
are removed.

**Note on the `PARKED` rows.** These are open TODO items that the maintainer has explicitly marked "not planned
now". They are seeded here as scoping notes (per the `TODO.md` header, which counts parked ideas as still open)
so a cold session can pick one up without re-deriving it — they are **not** active work.  `vram-resident-slots/`
(**`TODO` #112**) joined them on 2026-10-28 and left `TODO.md` at the same time: the handle stays permanent, the
scoping body lives in that directory's `README.md`.

**Recently archived (2026-10-11 wip audit).**  `mmvq-verify-rows/` (integrated in r21 as PR #57 —
block-10 + block-13; only the `q5_1`/`iq4_xs` retune remains, now `mmvq-rpb-retune/`),
`cache-split-admission/` (superseded — r35 folded the pool-aware device policy and r40 removed the whole
`-sm tensor` device-policy/remap family, so `MOE_EXPERT_CACHE_DEVPOLICY_SPLIT` no longer exists), and
`host-memory-footprint/` (partially overtaken by r33/r35; remainder re-seeded as `host-memory-reclaim/`, promoted in r49 -- record now `archive/work/host-memory-reclaim/`).
All three now live under `archive/work/`.

**Closed as refuted (2026-10-11).**  `strata-amd-kernels/` (TODO #35) — K0 (six-candidate source diff +
K1 measurement) found nothing to port: `#262` is already delivered, the router / carveout /
IQ-grid-staging / verify items are no-deltas, and the one survivor (arena THP) was measured and refuted.
The record moved to `archive/work/strata-amd-kernels/` (with a resolution banner) and the `wip/` entry was
deleted with no stub; its lone residual was re-seeded as `q1-0-byte-perm/` (promoted in r49 -- record now
`archive/work/q1-0-byte-perm/`).

**Promoted (r53, 2026-10-13).** Three campaigns left `wip/`/`beta/`:
`dflash-multiseq/` (PR #144) was folded into the delivery (blocks 00/10/11) and `fa-stage-prealloc/`
(issue #138, from `beta/`) into blocks 09/10; their records now live under
`archive/work/dflash-multiseq/` and `archive/work/fa-stage-prealloc/`. The upstream `MUL_MAT_ID`
duplicate-ids fix was completed and published as `upstream/mul-mat-id-dup/`
(the delivery ships pure on it), with its record under `archive/work/upstream-mul-mat-id-dup/`.
See `WORKLOG.md` 261013.003 (r53).

**Promoted (r159, 2026-10-27).** Two campaigns left `wip/`/`beta/` as **opt-in** bounds on the FA prefill
staging arena (`GGML_CUDA_FA_STAGE_CHUNK=<rows>` and `GGML_CUDA_FA_STAGE_PREALLOC=2`, both folded into block
10): `fa-stage-chunking/` (issues #138/#237, `TODO` #114) and `fa-stage-peak/` (the issue #237 follow-up,
`TODO` #113).  Their records now live under `archive/work/fa-stage-chunking/` and
`archive/work/fa-stage-peak/`; the one piece of the beta that did not survive (`DRAFT_MB`, which was not a
cap) was dropped rather than shipped.  See `WORKLOG.md` 261027.011 (r159).
**Closed (r329, 2026-11-21).**  `r328-followups/` — the r328 release's six follow-up rows (`TODO` #352, #354,
#356, #357, R06.2's routed half and the phi-4 gate) — is done: `gate-uma-experts` **49/49** on gfx1151 after the
stale-binary anchor was found, the `>RAM` two-slot arm **3/0** at `-lme 85`, per-box prefill-logit bases recorded
on both gfx11 boxes, `gate-spec-align` PASS on gfx1100, `gate-node-budget` PASS on a freshly fetched phi-4, and
the routed-MMB A/B reads the control hash.  The record moved to `archive/work/r328-followups/` (its `HANDOVER.md`
carries a closure banner per row); the `wip/` entry was deleted with no stub.  See `WORKLOG.md` 261121.007.

**Closed (r328/r329, 2026-11-21).**  `upstream-rebase-261120/` — the r328 re-base — released as
**`v17-919794500-r328`** and left `wip/`: all 18 rungs landed, R11.2 was refuted (stale gate anchors), R06.2's
routed arm closed, block 15's APU gates passed on `halo`, both gfx11 arches were validated, `gate-node-budget` passed
on a freshly fetched phi-4, and the two arch follow-ups (`TODO` #352/#354/#356/#357) closed in the r329 session.  Its
record — `README.md` with a per-obligation closure banner, `RUNGS.md`, `DECISIONS.md`, `COLD-START.md`,
`CONFLICT-MAP.md`, `REMOTE-VALIDATION.md`, the probe scripts — moved to `archive/work/upstream-rebase-261120/`.  The
one obligation it did NOT close (regenerate the generated docs) and one item it named but never gave a handle (two
test TUs on the deprecated batch API) became `TODO` #358/#359; the docs fold is still `#358`, and the batch-API
TUs closed at r329 (as did the later `#359` the table carried, the fusion-alias gate oracle, at r340).  See
`WORKLOG.md` 261121.005, 261121.007 and 261121.020.

