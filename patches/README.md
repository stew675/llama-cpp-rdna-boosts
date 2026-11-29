# The delivery patches — what each block is and what it does

> **r360: `--fit` stops reserving the FA staging arena for a K/V pair the kernels never stage (GitHub issue #367), an
> amendment to blocks 09 and 10.**  The arena is a raw device allocation outside the compute-graph reserve, so
> `llama_context::memory_breakdown()`'s no_alloc (`--fit`) path charges a compute reserve for it, and the backend's
> bound was a FLAT `2 * GGML_CUDA_FA_STAGE_MAX_MB` (1024 MiB at the 512 MiB default) for every device except
> RDNA3_5 — gated only on `-fa` plus a non-F16 K cache.  That included the delivery's own default
> `-ctk q8_0 -ctv q8_0`, where `ggml_cuda_fattn_tile_type` resolves the q8_0 pair natively, the launcher's
> `need_f16_K/V` are false and the arena never grows: the reserve bought nothing and `--fit` paid for it in LAYERS
> (at an ~11 GiB budget a 27B UD-IQ3_S read 1539 MiB of compute and `-ngl 55` against 515 MiB and `-ngl 62`, a
> same-tree upstream build read 541 MiB / 59 — on the reporter's 12 GiB gfx1031 that is 4.0 t/s against 15.5).
> The bound now takes the context's K/V types and answers with the launcher's own predicate
> (`ggml_cuda_fattn_kv_pair_native_host` = `ggml_cuda_fattn_tile_type` on a probe tensor, both in block 10's
> `fattn-rdna.cuh`), so a policy switch (`GGML_CUDA_FA_KV_NATIVE=0`) turns the conversion and the reserve on
> together and they cannot drift; a pair that really stages (mixed, bf16 without bf16 MMA, the staged arm, an
> unbounded cap) reserves exactly as before.  Blocks: the CUDA side is block 10 (`fattn-rdna.cuh`,
> `ggml-cuda-moe-cache-hooks.{cu,cuh}`), the `--fit` accounting is block 09 (`src/llama-context.cpp`).  Gates:
> `scripts/gate-fit-staging.sh` (new, `MANIFESTS.md` gate 46; the r359 build FAILS its A1/A2/B1 arms),
> `gate-prefill-logits.sh` 0.000000 / 100.000 %, byte-identical greedy text on 1 GPU, 3-GPU `-sm tensor` and a
> 16K-context q8_0 prefill, `validate-set.sh` green, the optional `0100`/`0101` re-cut onto the new tree.

> **r356: a new official block 17 — TQ1_0 / TQ2_0 (ternary) weights on the GPU (contributor PR #358, `@overdoingism`).**
> A ternary model (`BitNet` b1.58 and its conversions) had no CUDA/HIP path at all: `supports_op` refused the two
> types, the weights stayed in host memory and the CPU backend ran every matmul, so `-ngl 99` decoded a TQ model at
> CPU speed.  Block 17 adds `MUL_MAT` (not `MUL_MAT_ID`), `GET_ROWS` and the fp16/fp32/bf16 conversions, designed so
> that the result is **bit-identical to the CPU backend's x86 AVX2 path** — `test-backend-ops` with
> `LLAMA_TEST_OP_NMSE=1` reads **exactly 0 on all 305 `MUL_MAT` and all 84 `GET_ROWS` values**.  That identity is
> an ACCUMULATION property: ggml-cpu's `_mm256_add_ps(_mm256_mul_ps(..), sumf)` is **not** contracted (vmulps +
> vaddps, no vfmadd in either `ggml_vec_dot_tq*_0_q8_K`), so the kernels' per-Q8_K-block accumulation is an unfused
> mul and add via `TQ_FMUL`/`TQ_FADD`.  The submitted patch used `fmaf` there and its "every reported error is
> exactly 0" did **not** reproduce: 25 of 61 `MUL_MAT` cases read ~1e-14 and the split was diagnostic (all 36
> `k=256` cases 0, all 25 `k>256` cases not) — the integration carries the fix, and `scripts/gate-tq.sh` is the
> instrument (`GREEDY-PURITY.md` §109).  Two further integration adjustments: a strided TQ1_0 weight keeps the
> small-batch kernel (the MMA path converts the weight flat and asserted on contiguity — a decline, not an abort),
> and the commit's claims are restated to what reproduces here.  Block 17 is default-on (`GGML_CUDA_TQ=0` refuses
> the types again) and inert for every non-TQ model (text and throughput identical, 1 GPU and 3-GPU `-sm tensor`).
> The number 17 was the two-arm server's until r352 (it stays in `beta/prefill-decode-arms/`); the ordinal is
> positional again, exactly as `0101`'s was after r288.

> **r334: three RDNA2 (`gfx1030`) items from contributor PR #338, folded into the blocks that own the code —
> blocks 05, 08 and 10 — each compile-gated to the RDNA2 device pass and armed at run time from the device's
> `cc`, so gfx1201/gfx1151/gfx1100 keep their numerics (verified: byte-identical greedy text on three models,
> `gate-prefill-logits.sh` 0.000000 / 100.000 %, and the op suites `RMS_NORM*`+`GATED_DELTA_NET` 75/75,
> `MUL_MAT_ID` 1077/1077, `FLASH_ATTN_EXT` 7429/7429).**
> **Block 05 — the RDNA2 caps are gone.**  The r76-era `cols_per_block` caps (D=512 <= 8, D=128 <= 8, D=576 <= 16,
> D=256 MHA <= 8) and the `ncols2 <= 2` cap for D=128 existed because some wide-column kernels' occupancy query
> returned 0 on RDNA2 and `launch_fattn`'s `GGML_ASSERT(max_blocks_per_sm > 0)` aborted.  That assert is now
> unreachable on RDNA2: `launch_fattn` computes the RDNA2 occupancy itself from the kernel's VGPRs and LDS against
> a WGP (the `regsPerMultiprocessor = 32768` quirk) and the manual figure only replaces HIP's when it is larger.
> So RDNA2 takes the same 32/64-column prefill tiles and the same `ncols2` every other arch takes (contributor:
> D=128 f16 prefill 1.88x, D=512 2.15x, D=576 1.33x, and a GQA-8 D=128 decode no longer re-reads the KV cache 4x;
> `FLASH_ATTN_EXT` 7405/7405 with the caps gone).  **This is the one piece with no run-time gate to hide behind —
> it is an RDNA2-only deletion — so a stale cap would have been a silent RDNA2 perf loss, and a still-live abort
> would be a hard failure; the contributor's full FA suite is the only evidence, and no RDNA2 device is in the
> maintainer's fleet.**
> **Block 08 — a one-warp narrow `RMS_NORM`.**  For `ncols <= 128`, RDNA2 launches one warp per row
> (`rms_norm_f32<.., 32, 4, ..>`) whose lane keeps its four strided columns in registers, and the per-warp sums are
> added in the order `block_reduce`'s cross-warp butterfly adds them (only xor 2 and xor 1 carry a non-zero term,
> i.e. `(s0+s2)+(s1+s3)`), so the row is read once and the result is bit-identical to the 128- and 256-thread
> launches.  A `has_dst16 = false` specialization drops the `dst16` branch for the plain path.  The narrow kernel
> branch is inside `#if defined(RDNA2)`, so it is compiled in the RDNA2 device pass and nowhere else;
> `GGML_CUDA_RMS_NORM_NARROW=0` is the A/B arm back to the 128-thread launch.  Contributor: `RMS_NORM`
> `[128,16384]` 79.3 -> 25.5 us f32 / 77.8 -> 16.6 us bf16 on a V620.
> **Block 10 — the GDN chunked gate and the MoE rows-abreast K walk.**  With `GGML_CUDA_GDN_CHUNKED` unset, RDNA2
> (no BF16 WMMA) takes the FP32 chunked GDN prefill only for `H * n_seqs <= 4 && n_tokens > 256` and the sequential
> kernel otherwise (`=0`/`=1` still force either); this does not reintroduce the issue-#309 impurity, because
> `n_seqs` is a property of the batch and `n_rs_batch` is still not a kernel-selection input.  And
> `mul_mat_vec_q_moe` walks the K-blocks once with the rows of a block side by side — each thread group takes the
> same items in the same per-row order, so the output is bit-identical; the new loop is compiled only in the RDNA2
> device pass and armed per launch, `GGML_CUDA_MOE_ROWS_ABREAST=0` restores the item loop.  Contributor: quantized
> `MUL_MAT_ID` 1.26-1.32x at `n = 1..8` (0.83x -> 1.07x against upstream at `n = 4`), 175 byte-compared cases with
> 0 differences.
> Both RDNA2 switches are catalogued in `ENVIRONMENT.md` §7.4; the engineering facts are `INVARIANTS.md` r334;
> the record is `WORKLOG.md` 261121.013.

> **r331: the r328 re-base had silently dropped block 00's `ggml-alloc.c` content (and two block-10 port details); both are restored — an amendment to blocks 00 and 10 (GitHub issue #345, `@briansp2020`).**
> Block 00 has always carried `ggml/src/ggml-alloc.c` (+121/−2): `GGML_GLU_INPLACE` with the `n_src_inplace`
> gate-only rule, the W4 unused-view release in `ggml_gallocr_alloc_graph_impl()`, and the `layout_fp` graph
> fingerprint `ggml_gallocr_needs_realloc()` requires (the issue-#183 guard).  The R00 rung's cherry-pick resolved
> 4 conflict files and **landed 34 of the old block's 37 files**; two of the three dropped files were D1's
> intended retirement (`mmf.cu`/`mmf.cuh`) and the third — `ggml-alloc.c` — was accounted for by no decision, so
> r328 and r329 shipped without it while the block's text, `ENVIRONMENT.md` and this file still described it, and
> **r329's `test-alloc` aborts** at `test-alloc.cpp:704`.  The 18/18 `--all` ladder cannot see it: a missing file's
> hunks inside other files compile fine, and only `test-alloc` runs the rule.  Restored byte-for-byte from the
> r325 chain (every rung's file compares equal), so the numbers in the block-00 section below hold again.
> Block 10's two port misses: `mmvq-ksplit-body.inc`'s GB10 prefetch guard still said
> `GGML_CUDA_CC_DGX_SPARK`, which upstream renamed to `GGML_CUDA_CC_GB10` at this base (an undefined name in
> `#if __CUDA_ARCH__ ==` reads as 0, so the block compiled out silently — inert on HIP, wrong on GB10), and
> `ggml_cuda_should_fuse_rope_set_rows()` had lost its documented `GGML_CUDA_DISABLE_ROPE_SET_ROWS` bisect switch.
> Gates: `scripts/gate-glu-inplace.sh` PASS (unit leg + its negative control, compute buffer
> **624.97 → 475.37 MiB**, text identical ON/OFF on both shapes), `scripts/gate-fusion-alias-copy.sh` PASS,
> `scripts/gate-prefill-logits.sh` **0.000000 / 100.000 %**, coherence byte-identical, 18/18 rungs build.
> Record: `WORKLOG.md` 261121.010, `INVARIANTS.md` r331, `TODO` #358 (the reconciliation check this exposed).
>
> **r362: the slab's whole-table H2D staging hole is NOT reserved on a POOL-backed host-expert tier -- it holds
> nothing there, and its extent came out of the expert arena (GitHub issue #368), an amendment to block 10.**
> `sched_input_gatherable`'s mode 1 (the default `GGML_SCHED_DEVGATHER`) gathers a pool-backed routed table at every
> prefill width, so the 6656 MiB hole a `-ub 8192` reserve carves (`h2d_stage_region_bytes`, above the narrow floor)
> is never read by anything: the wide prefill view can only be placed behind it, the work boundary moves 3264 ->
> 11776 MiB, and **8500 MiB / 51 whole tables stand down at every prefill** plus a 54-table re-arm at the drop.
> `slab_ring_region_bytes()` (ggml-cuda.cu) now returns 0 when the loader's tier is the pool
> (`moe_cache_host_pool_requested()`, a new read-only query in block 09's cache) -- unless `GGML_CUDA_SLAB_RING_MIB`
> names a size or `GGML_SCHED_DEVGATHER=0` asks for staging, both of which keep the hole.  Measured (1x R9700,
> Flash-Next GSQ-RCO-IQ3_XXS, `-ncmoe 47 --host-experts pool -c 131072 -ub 8192`, 89199-token prompt): 1895 t/s
> prefill / 34.18 t/s decode -> **1958 / 34.94**, the conversation's cache-hit revisit **728 -> 902 t/s**, no
> stand-down and no re-arm in the run, text byte-identical (`98c4f67d6ed9`).  Gates: `gate-prefill-logits.sh`
> **0.000000 / 100.000 %**, `gate-host-expert-text.sh --quick` 2/2 identical, `check-shlib-symbols.sh` 16/16,
> no GPU faults.  Same block: `MOE_EXPERT_CACHE_TABLES=1` prints the per-layer residency map and this run's
> per-layer stand-down / re-arm tally.  Record: `WORKLOG.md` 261125.008,
> `benchmarks/2026-11-25-issue-368-pool-tier-ring-hole.md`, `DIAGNOSTIC.md` §28.
>
> **r366: the WIDE (prefill) band is armed by the prefill PASS, not by the carved ring hole -- r362's hole removal
> silently disabled it, an amendment to block 10 (GitHub issue #368, the reporter's r365 follow-up).**
> `ring_armed` -- which `ggml_cuda_slab_wide_available()` and the wide-aux allocator gate on -- was
> `ring_region > 0 && ...`, so declining the hole on a pool tier made the band structurally impossible: the FA
> staging arena, the CUDA pool's large prefill allocations, the MMB activation cache and the chunked-GDN/QSA3
> `wide_scratch` all fell outside the slab onto the ~1536 MiB cushion (**924 `SLAB_WIDE_AUX` refusals in one 90k
> prefill**), and the prefill view was then classified *narrow* (the same test required a carved region), so it
> learned `narrow_floor` as its own size (`work=3328 MiB (narrow=3328)` at the drop, against 1792) and the band
> could never come back -- the reporter's "compute buffer 1536 -> 2875 MiB".  Now `wide_armed` (armed by
> `ring_requested` + the boundary covering the LIVE view) and `ggml_cuda_slab_wide_place()` is the one placement
> rule (above a carved ring, the narrow base when none is), which `ggml_cuda_slab_seed_floor` also uses; the ring
> itself is unchanged (`ring_slot_capacity()` / `arena_alloc_transient()` still need `ring_region > 0`, so a pool
> tier stages nothing).  Measured on the reporter's shape (1x R9700 x8, Flash-Next GSQ-RCO-IQ3_XXS, `-ncmoe 47
> --host-experts pool -c 131072 -b 8192 -ub 8192`, an 89182-token L1): r365 default 2073.3/2076.8 t/s prefill and
> 30.8/30.7 decode -> **2106.6/2107.4** and **32.2/32.8**; the hole layout 1983.2/1981.5 and 27.5/27.1.  Server
> visits: L1 **1959.5 t/s / 34.37 tg**, S2 46.33, L2 34.61, stand-downs `L47x2`, arena 20 352 MiB against the
> hole's 1888.9 / 33.74 / 40.15 / 35.02 and `L31..L47x3` = 51 tables at 12 416 MiB.  Text identical at every visit
> point in both layouts.  Gates: `validate-set.sh` (`0 unexplained`), `gate-host-pool.sh` 59/59,
> `gate-kv-residency.sh` PASS, `gate-prefill-logits.sh` **0.000000 / 100.000 %**, `gate-host-expert-text.sh` 3/3,
> `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` ok.  Record: `WORKLOG.md` 261126.001,
> `benchmarks/2026-11-26-issue-368-wide-band-coupling.md`, `INVARIANTS.md` r366.
>
> **r326: the graph-replay width band is `GGML_CUDA_GRAPH_MAX_TOKENS` (default 16, was 8) -- a repeating 9..16-row verify or pre-fill ubatch is replayed (+3.5 % on a 4-slot server, +1.2 % at `llama-batched-bench -npl 16`), a moving width pays a capture per new width, and the FA staging arena is no longer grown from inside a capture (contributor PR #336, `@overdoingism`), an amendment to block 10.**
>
> **r321: a fused MoE launch's STAGED answer is a PLACEMENT, not a stand-down -- and it owns the broken-promise repair (GitHub issue #332), an amendment to block 10.**
> `moe_cache_fusion_serve()` is asked per lane, and five call sites pass `gate == nullptr` (the decode
> `MUL_MAT_ID` + weighted-`MUL` down fold, the three single-lane routed bias/scale folds, the RDNA3_5 MMQ
> `swiglu -> down` fold).  Written as `gate == nullptr || lane_serves(gate)` that term is vacuously true, so a
> fully **staged** single-lane caller answered `MOE_CACHE_SERVE_MIXED` -- "one lane served, one not" -- and every
> gate-less fusion stood itself down for as long as its table was staged: its kernel set was a function of
> residency again, the impurity `TODO` #327 removed for the gated sites.  A single-lane caller is now served
> exactly when its one lane is (`gate == nullptr ? up_ok : ...`), so a staged table answers NONE and the fused
> launch runs on the scheduler's copies.  The STAGED answer also re-fills every staged lane whose take-over
> promise a mid-pass eviction broke (`moe_cache_repair_copy`) -- a fused launch never passes the per-op dispatch
> that repairs, so the repair now lives in the one query every fused site asks, the three site-local calls are
> removed, and the five sites that had none (the MMQ shared-quantize pair, the MMB routed triple, the two MMQ
> triples) are covered by construction.  Reach is "neither served in place nor slot-remapped": 35B-A3B UD-Q3_K_M,
> 1 GPU, `-ncmoe 24` reads `mmvq_glu=166/0 mixed_lanes=112` on r320 against `166/112 mixed_lanes=0` here (a flat
> staged config and the reporter's Flash-Next `-sm tensor` shape read `mixed_lanes=0` on both builds -- the
> census, not the text, is the instrument).  Gates: byte-identical greedy text on six arms (including 2-device
> `-sm tensor` `plain` == `draft-mtp`), MTP acceptance identical to the digit on all four Protocol A axes,
> `gate-moe-promise.sh` PASS (`broken=216 repaired=216`, text unchanged), `gate-prefill-logits.sh` 0.000000 /
> 100.000 % (and its `MOE_EXPERT_PREFILL_IN_PLACE=0` A/B), `gate-lora-fusion.sh` PASS.  Record: `WORKLOG.md`
> 261119.005, `INVARIANTS.md` r321, `GREEDY-PURITY.md` §101.
>
> **r320: the conv + q/k norm fold's overlap test follows the buffer the kernel READS, so a deferred conv-state gather no longer refuses it (contributor PR #316, `burnoutIA`), an amendment to block 10.**
> `gdn_conv_norm_match()` writes the GDN q/k norm outputs while the direct conv still streams `x`, the state and
> `w`, so it refuses a layout where a SCALE output overlaps them -- including `m.state`.  With a **deferred**
> conv-state gather (`ctx.gdn_deferred_gathers`) that test names the wrong buffer: `ggml_cuda_gdn_conv_direct`
> reads the cache row through the gather's row id and never dereferences `m.state->data`, so the allocator
> legitimately places the q output over that dead `GET_ROWS` output, and the two spans are `128*nk*T` against
> `3*C` floats (they collide from `T = 6`).  The matcher now takes the context and, exactly then, tests the
> **cache tensor** (`root->src[0]`) instead of the dead node -- stricter than the contributor's form, which
> simply dropped the check.  Reach: the CPY-snapshot verify shape only (`T <= 16`, one sequence), i.e.
> `--spec-type ngram-mod` at `--spec-ngram-mod-n-max 7/15`, `ngram-cache`, `ngram-map-k` and `draft-simple`; the
> rollback `SET_ROWS` store owns the DFlash2/MTP verify band and never enters this matcher, so the PR's own
> arm (`draft-dflash --spec-draft-n-max 7`, "every T=8 verify refused") is **inert** on r244 and later.  Worth
> **0.02 %** of decode on the one delivery arm that reaches it (38 692.4 -> 38 685.6 ms over 2048 tokens, 5
> interleaved pairs, against 39 262.4 ms fold-off), so it ships as a matcher correctness fix, not a decode win.
> Gates: byte-identical greedy text (five arms), the width probe's `W=1..8` hashes identical r319 vs r320 on the
> dense 27B and MoE 35B-A3B at `P=3584`/`P=4096` and against every fold kill switch, the matcher census as the
> non-vacuity proof (`deferred=1 base=overlap_state` -> `folded`), `test-backend-ops -o
> SSM_CONV,GATED_DELTA_NET,RMS_NORM` 236/236, prefill KLD 0.000000 / 100.000 %.  Record: `WORKLOG.md`
> 261119.004, `INVARIANTS.md` r320, `GREEDY-PURITY.md` §100, `benchmarks/2026-11-19-gdn-norm-deferred-gather.md`.
>
> **r319: a speculator must not change the greedy text, and the tile FA KV split was keyed on the padded KV extent (GitHub issue #330), an amendment to block 05 (+ the block-10 probe).**
> `--spec-type none` and `--spec-type draft-mtp` emitted different greedy text on a 3-device `-sm tensor` split (q8_0
> prose `120c74935967` / `c1f9d0b3f5b6`; bf16 reasoning `7dca501eeb0e` / `759c1a4515c6`).  Not the speculator: at the FA
> op `K->ne[1]` is the KV cache's **padded used extent** (`GGML_PAD(used, 256)`), computed *after* the batch is
> applied, so a W-row verify batch sees `pad(p+W)` against the plain decode's `pad(p+1)`; the tile launcher's KV split
> `parallel_blocks` (which **is** the reduction's association: block b owns iterations b, b+P, ... and the combine sums
> the P partials in block order) was picked by an efficiency search over `ntiles_KV`, so at a 256-cell multiple the
> verify took a different split than the decode of the same row (176 against 175 at `nkv` 5632) and the logits moved by
> up to **0.232868** -- enough to flip a greedy near-tie.  For `Q->ne[1] <= 8` the split is now a run constant
> (`min(P_const, ntiles_KV)`, `P_const` = the search's one-full-wave value), which is exact by construction; only the
> 3-device tensor layout's text moves, 4B 1 GPU / 27B 2 GPU tensor / 27B 3 GPU `-sm layer` are
> unchanged, and decode is flat to 131k.  `GGML_CUDA_FA_SPLIT_CONST=0` restores the old search.  The width probe gained
> a 256-cell-boundary prefix arm (that is why it read PASS through r318), and the new gate is
> `scripts/gate-spec-purity.sh`.  Record: `WORKLOG.md` 261119.003, `INVARIANTS.md` r319, `GREEDY-PURITY.md` 99,
> `benchmarks/2026-11-19-fa-split-boundary-purity.md`.
>
> **r318: the Q8_1 MUL fusion counts readers THROUGH VIEWS, so a LoRA's delta is not dropped (GitHub issue #331, `Nyshone`), an amendment to block 10.**
> `ggml_cuda_find_mul_q8_1_matmul()` guards the `UNARY(silu/sigmoid/softplus) -> MUL -> MUL_MAT` decode fusion by
> requiring the MUL to have exactly one consumer, because the fused kernel writes only the matmul's Q8_1 activation
> and never the F32 tensor the MUL was declared to produce.  It counted **direct** `src == mul` readers only, so a
> reader that reaches the MUL through a **reshape** -- which the matmul itself does, since mmvq wants a 2-D
> activation -- was invisible.  `build_lora_mm()` appends a LoRA `MUL_MAT` on the same activation, so a LoRA on
> `ssm_out` (its input is the GDN `norm * silu(z)` MUL) computed its delta from a buffer nobody wrote: the adapter
> loaded, `/lora-adapters` reported the scale, and the model behaved as if it were absent -- exactly the report
> ("silently ignored unless `GGML_CUDA_DISABLE_FUSION=1`").  The count is now the view-aware
> `ggml_cuda_count_uses()` (the helper the neighbouring matchers already use), with the expected value `1` for the
> direct chain and `2` for the reshape chain, i.e. the fused chain must own **every** reader.  A LoRA-free graph
> reads exactly that, so no LoRA-free decision moved (five coherence arms byte-identical to r317, and the new
> `FUSE_TRACE MUL_Q8_1 DECLINE` census reads 0 declines without an adapter); a LoRA graph reads more and the fusion
> stands down onto the unfused chain, which writes the F32 activation and lets the matmul quantize it.  Reported by
> @Nyshone with the guard analysis and a one-hunk patch; the shipped form is the shared helper plus the census line.
> Gate: `scripts/gate-lora-fusion.sh` (release gate 1b, MANIFESTS.md gate 10 row), `scripts/make-test-lora.py` (a
> deterministic synthetic adapter, so the gate needs no published LoRA).  Record: `WORKLOG.md` 261119.002,
> `INVARIANTS.md` r318, `ENVIRONMENT.md` `GGML_CUDA_FUSE_TRACE`.
>
> **r313: the Q8_0 hyper-connection mixer runs the BF16 mixer's launch count (contributor PR #326, `briansp2020`), an amendment to block 11.**
> The fused Q8_0 `GGML_OP_HC_MIX` -- the op **every unsloth UD qwen4exp file** takes, because a BF16-hc model takes
> `hc_mix_bf16_*` instead -- went from ~8 launches per hc site to 3-4: persistent `down_dots` counters
> (`GGML_CUDA_HC_DONE_PERSIST`), a planar output so the verify band needs no `ggml_cont` (`LLAMA_HC_MIX_PLANAR`,
> which now covers **both** ops), a Q8_1 epilogue in the collapse (`GGML_CUDA_HC_Q8_EPI`), the
> combine+norm+Q8_1 kernel `hc_mix_combine_rms_gamma_q8` for the `HC_COMBINE -> HC_MIX` pattern
> (`GGML_CUDA_FUSE_HC_COMBINE_MIX`, also both classes now), an up band that preloads its weights before the
> prologue barrier (`GGML_CUDA_HC_UP_PRELOAD`), the up+collapse fused into `hc_mix_up_collapse_q8`
> (`GGML_CUDA_HC_UP_FUSE`, default `1`) and the F32 inject rows as the first blocks of the down grid
> (`GGML_CUDA_HC_INJECT_DOWN`).  **Output is byte-identical**: on `UD-Q4_K_XL` (Q8_0 hc + F32 inject, a file the
> contributor did not have) every one of `scripts/gate-hc-fusions.sh`'s ten arms reads the hash the r312 build
> reads in the same arm, the MTP verify band reproduces its draft acceptance exactly (0.68548, 85/124), and each
> of the seven switches is text-inert alone.  **Decode +7.1 %** (45.1 -> 48.3 t/s, interleaved median of 3; the
> same binary with all seven switches at `0` reads 45.1) and +4.9 % after a 5246-token prompt; prompt rate
> unchanged; prefill logits **0.000000 / 100.000 %**.  `test-backend-ops -o HC_COMBINE_MIX` gained **Q8_0 arms**
> (the case was BF16-only, so the new kernel had no unit oracle); `HC_MIX` 30/30, `HC_COMBINE` 20/20,
> `HC_COMBINE_MIX` 13/13.  Two accepted limits, both recorded rather than implied: a **merged-layout**
> (`hc_*_down_inject`) GGUF with Q8_0 hc weights is untested (no such file here, and the synthetic merged fixture
> is F32/`hc_lr 8`), and NVIDIA/gfx1151/Windows are untested.  Record: `WORKLOG.md` 261118.007,
> `INVARIANTS.md` r313, `ENVIRONMENT.md` §7.7, `benchmarks/2026-11-18-hc-mix-q8-decode.md`,
> `archive/work/hc-mix-q8/` (the submission, kept verbatim).
>
> **r339: the Q8_0 hc mixer's DECODE BAND is served from one weight read, and its emulated reference butterfly becomes a fixed expression (contributor PR #344, `briansp2020`), a second amendment to block 11.**
> `hc_mix_down_dots` ran one block per `(row, token)`, so the whole 3.5 MB `w_down` was read once per token of the
> band; `hc_mix_up_collapse_q8` emulated eight reference blocks per fused block (16 KB of LDS partials, a butterfly
> per `(warp, token, row)`) for a sum that has only two non-zero terms.  Now: `hc_mix_down_dots_mt<NT>` runs **one
> block per weight row for the whole band** (grid `rows x 1`), with the per-token item order, dp4a dot, warp
> butterfly and fixed-order 8-warp sum of the per-token kernel kept verbatim, the F32 inject rows still one block per
> `(row, token)` (they read a whole `hc_dim` row and would set the tail), and the `v = silu(lo/hc)` quantize counted
> **per q8_1 group** instead of per `(token, group)` (every block writes `lo` for all NT tokens before it increments,
> so the 32nd increment means all NT groups are complete — `y_v` unchanged).  And `hc_mix_up_collapse_q8_rows<NT>`:
> in the reference (rpb 16, vdr 2, lane `4*g + p`, items `8*warp + g + 64*m`) a row's 10 items fall in exactly two
> 8-item chunks, one warp's partial each, every other lane holding only its initial `+0.0` — so the gate is the
> xor-16/8/4 tree over `g`, then the xor 2/1 tree over `p`, per chunk, then their sum; one thread per `(row, p)`
> preloads the row's 10 weight items, dots them per token from a `0.0f` start and does the `g`-levels in registers,
> with only the `4x32` gates going through LDS (the collapse and its Q8_1 epilogue are unchanged).
> **Default-on** with `GGML_CUDA_HC_DOWN_MT=0` / `GGML_CUDA_HC_UP_ROWS=0`; note that with the rows kernel on (the
> default) `GGML_CUDA_HC_UP_FUSE` no longer selects the sub-block count (`HC_UP_FUSE=0`, the two launches, is
> unaffected).  **Output is bit-identical** on every arm that reaches the op: plain greedy, the MTP verify band (its
> draft acceptance is identical to the digit on all four axes and with equal totals), a 5246-token prompt,
> **Q4_K_M's Q8_0 inject rows** (which `test-backend-ops` never covers), `HC_MIX_PREQ=0`, `HC_UP_FUSE=3`, both kill
> switches, and all ten `gate-hc-fusions.sh` arms (same sha on the base and the patched build).  `HC_MIX`
> **33.1 -> 21.6 us/run at `nt 4`** (20.2/22.4/27.0/37.7/51.3 -> 16.7/18.8/19.6/24.3/32.7 at 1/2/3/5/8); bf16
> untouched; `HC_MIX` 30/30.  `tg128` +2.3 % on the (host-expert dominated) 3-device shape, +3.7..+6.3 % generation
> on the four-axis `draft-mtp` arms.  **The submission did not build**: five `__shfl*_sync(0xFFFFFFFF, …)` calls pass
> a 32-bit mask, which HIP's `amd_warp_sync_functions.h` rejects (`sizeof(MaskT) == 8`) on ROCm 10.1, 10.2 **and**
> 7.14 — the fold uses `ggml_cuda_shfl()`/`ggml_cuda_shfl_xor()`, the same lane moves.  Accepted limits as at r313:
> NVIDIA/Windows/gfx1151/gfx1100 untested, the merged `hc_*_down_inject` layout has no file here, and the BF16 path
> is untouched.  Record: `WORKLOG.md` 261121.018, `INVARIANTS.md` r339, `ENVIRONMENT.md` §7.7,
> `benchmarks/2026-11-21-hc-mix-band-kernels.md`, `archive/work/hc-mix-q8/pr344/` (the submission verbatim plus
> `FOLD-NOTES.md`).
>
> **r307: the MoE take-over PROMISE is scoped to its staging pass (GitHub issue #327, `DanoPTT`), an amendment to block 10.**
> A take-over hook tells the scheduler "do not fill this `input_cpy`, the consumer reads the table out of the arena",
> and the promise was recorded as a bare **address**.  The scheduler recycles those addresses across graphs and across
> the decode and prefill layouts, and a promise is not always consumed — a **captured** decode graph replays its
> launches without dispatching, so `moe_cache_get_table` never runs and the promise is never cleared — so a later
> **wide** pass whose `pf_in_place_locked` declined matched a recycled address, the width guard refused the table, and
> `moe_cache_repair_copy` re-filled the WHOLE table from the host master: **138** tables (46 layers x 3 roles,
> 206-450 MiB each, ~27.8 GiB) on every 30-34 token prompt, i.e. ~10.5 s of the reporter's 12.6 s prefill, with
> bit-identical output.  It is the second-order cost of r305 (`#323`), which stopped running a 17..31-token ubatch's
> routed MoE on the **CPU** and so made the GPU cache's hooks reachable at that width.  A promise is now valid for
> **one staging pass**: the CUDA backend clears every outstanding promise at the END of each `graph_compute`
> (`moe_cache_pass_end`, a scope guard), which is ONE place rather than a rule each promise site has to remember, and
> the promises dropped that way are reported as `stale=` next to `broken=`/`repaired=`.  **Measured** (one R9700, the
> reporter's shape: Flash-Next IQ3_XXS, `-ncmoe 47 --host-experts pool -b/-ub 2048`, partial arena): repairs
> **276 -> 0** over the sequence, census `broken=276 repaired=276` -> `broken=0 repaired=0 stale=6486`, the 30-token
> prompt's prefill **2176 -> 252 ms** (8.6x) and the 34-token one **2070 -> 167 ms** (12.4x), text byte-identical in
> all six requests; the genuine repair is untouched — `MOE_EXPERT_TAKEOVER_FAULT=1` still reads
> `broken=285 repaired=285 stale=0` with the r298 text `595 chars sha=c0e7e91d84c4`.  New gate
> `scripts/gate-moe-promise.sh` (MANIFESTS gate **34**), negative-tested on the r306 build (3 checks fail).
> The same release repaired a **delivery** defect the ladder surfaced: r305's `#323` predicate in block 09 named
> `ggml_backend_cuda_host_map_buffer_type_name`, which **block 12** defines, so blocks 09-11 had been uncompilable
> since r305 (`--changed-from` never rebuilt them).  The predicate is now the pinned tier in block 09 and the
> pageable tier's arm in block 12, and the ladder is run over the whole chain.  Record: `WORKLOG.md` 261117.006,
> `INVARIANTS.md` r307.

> **r306: block 16's per-step prompt-admission cap becomes a CONTENDED bound and a first-class option, `-ib` / `--interactive-batch-size`.**
> The cap exists to bound a **decoding** slot's inter-token latency and a newcomer's wait for admission; r300/r301
> applied it to **every** step, including one that carries no decode work, where it bounds nothing and a chunk
> below `-ub` only re-pays the step's fixed cost.  Measured on the field shape that cost **1454 vs 3036 t/s** for
> the same 65536 tokens with nothing decoding.  A step with **no slot in `SLOT_STATE_GENERATING`** now takes the
> whole `-b` window (shared max-min fairly, so the number of concurrent **prompts** is irrelevant); a step with a
> decoder waiting is capped exactly as before.  A wide step can never carry a decode token (it is added before the
> budget is computed), so a decoder's first contended step is already capped.  The variable is now
> `-ib N` / `--interactive-batch-size N` (env `LLAMA_ARG_INTERACTIVE_BATCH_SIZE`; `-1` = one `n_ubatch`, `0` = no
> bound), and `LLAMA_SERVER_PREFILL_CHUNK` keeps working as its deprecated alias with one WARN.  **Measured** (one
> R9700): a lone 8401-token prompt on the 4B goes 18 x 512 -> 6 x 2048 steps with the text **byte-identical**
> (`332/07a82d55e623` in all four arms, including the r305 binary); with a decoder already generating, the
> prefilling slot's step list is **identical to r301's** (`511 x 9, 486, 511, 1, 4`) at the same wall time, while
> the decoder gets **137** tokens per 2.18 s at `-ib 512` against **69** per 1.48 s at `-ib 2048` (worst gap 89 vs
> 276 ms); four concurrent ~7k prompts with nothing decoding go 177 slot-steps / 4.89 s -> **46 / 3.40 s**; and on
> Flash-Next with host-resident experts at `-b/-ub 16384` a small cap is **683.7 vs 1885.8 t/s** (2.76x) while at
> `-b/-ub 512` it is free -- the carrier is the **ubatch width**, not the step count.  Gates 30/31 PASS (31 gained
> two `-lv 5` width passes: an uncontended step must be wider than the chunk, a step carrying decode tokens must
> not exceed it), prefill-logit KLD **0.000000 / 100.000 %**.  Record: `WORKLOG.md` 261117.005, `INVARIANTS.md`
> r306, `ENVIRONMENT.md` §22.  The host-expert shape that had no text oracle **has one since r310** (pin
> `MOE_EXPERT_HEATMAP=load` + `ROCBLAS_USE_HIPBLASLT=0`; its altered case, `-b 2048 -ub 512`, reads identical text
> on the r305 and r309 builds, and the shape is now a recorded KLD point too -- `INVARIANTS.md` r310,
> `benchmarks/2026-11-18-host-expert-prefill-oracle.md`, `TODO` #344 retired).

> **r305: a host-expert routed `MUL_MAT_ID` is offloaded at EVERY ubatch width (GitHub issue #323, `briansp2020`), an amendment to block 09.**
> Block **09** owns `ggml_backend_cuda_device_offload_op()` and the scheduler that consults it, so the fix lives there
> and the block count is unchanged (17 official + `0300`).  The hook relaxed a *cache-managed* routed MoE into the
> device's decode band (16 tokens on RDNA4) and left everything wider to `GGML_OP_OFFLOAD_MIN_BATCH` (upstream's,
> default **32**) — so a **17..31-token** ubatch ran its routed MoE on the **CPU**, which is the width a chat server
> lives at (a short prompt chunk, a follow-up turn's new tokens, one slot's prefill step while another decodes).
> The generic threshold's premise — a host weight is uploaded whole, so a small batch is cheaper on the CPU — is false
> twice over in this tier: the GPU arm uploads no whole table (the cache serves the routed set from the arena/pool, or
> streams only the non-resident experts through the pool's own coalesced read engine), and the CPU arm reads the **same
> bytes** out of the pageable model mapping through a page fault per 4 KiB (the reporter's own `perf` profile: 38 %
> kernel, `do_sync_mmap_readahead`, every OpenMP thread on one page-cache lock).  The rule is now width-independent:
> a `MUL_MAT_ID` whose expert bank is in the delivery's host tier (`ROCm_Host` pinned master or `ROCm_HostMap` pageable
> master) is offloaded, whatever the width.  `GGML_MOE_HOST_OFFLOAD=0` restores the pre-r305 decision (A/B and
> bisection only).  **Measured** (Flash-Next GSQ-RCO IQ3_S, 2 x R9700, `-ncmoe 47 -lme 47`, cold page cache, a
> 19-token prompt, prompt eval): `-sm tensor` pool tier **2.4 -> 76.2 t/s (31x)**, `-sm layer` **2.5 -> 80.5**,
> `--host-experts pinned` — the cheapest CPU arm there is, the experts already in RAM — **58.7 -> 70.7 (+20 %) on a
> 9950X3D**, `MOE_EXPERT_CACHE_MIB=0` (a whole-table upload is the GPU arm) **1.1 -> 7.9**; a 436-token prompt is
> unchanged in both arms (442.2 / 435.2), so the rule closes exactly that window.  Greedy text at the affected width is
> byte-identical across both arms and to the all-VRAM build (`105 chars sha=c16075337035` on 35B-A3B UD-Q4_K_M), and
> `gate-host-pool.sh` reads its recorded anchors unchanged (59/59, `a99ccbd97ecb`).  A plain CPU-buffer expert bank
> (`--override-tensor 'exps=CPU'`, the tier bypassed) keeps the generic threshold; the APU GTT store is a device
> buffer type that never reaches the decision.  New gate: `scripts/gate-moe-host-offload.sh` (the scheduler dump must
> place **zero** `MUL_MAT_ID` nodes on the CPU at 19 tokens, the kill switch must place **some** — non-vacuity — and a
> `>=` 64-token control must be identical in both arms).  Record: `WORKLOG.md` 261117.004, `INVARIANTS.md` r305,
> `ENVIRONMENT.md` §2, `benchmarks/2026-11-17-issue-323-host-expert-offload.md`.

> **r304: the GDN gate/beta chain fused for F32 and K-quant projections (contributor PR #322, `briansp2020`), folded into block 10.**
> Block **10** owns both chain fusions this extends (`GGML_CUDA_FUSE_GATE_BETA_BF16` in `mmvf.cu`,
> `GGML_CUDA_FUSE_GATE_BETA_VERIFY` in `mmvq.cu`), the ksplit body (`mmvq-ksplit-body.inc`), the row concat and the
> concat reorder that carries it — so it is an amendment, not a new block, and the block count is unchanged (17
> official + `0300`).  A GDN layer's `ssm_alpha`/`ssm_beta` projections feed `ADD(dt) -> SOFTPLUS -> MUL(ssm_a)` and
> `SIGMOID`, and until now only BF16 (qwen4exp) and Q8_0 projections had it fused; the other types every published
> Qwen3.5/3.6/3.8 GGUF uses ran each step as its own launch.  Two pieces, one kill switch each:
> **`GGML_CUDA_FUSE_GATE_BETA_F32`** — the mmvf launch with `T = float` (unsloth's UD quants keep `ssm_alpha`/`ssm_beta`
> F32: the UD-Q4_K_* files, Flash-Next UD-IQ*), each row the plain F32 `mul_mat_vec_f` instantiation and the epilogue
> `add_softplus_mul_bcast_f32`'s arithmetic; **`GGML_CUDA_FUSE_GDN_EPI`** — the ksplit body's epilogue for
> `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`MXFP4` projections, per row-concat segment: decode folds the chain into the existing
> alpha/beta/`attn_gate` row concat (3 launches -> 1 per GDN layer) and the 2..8-token verify band runs alpha + beta as
> one row-concat launch (5 -> 2), with the concat reorder putting the larger `attn_gate` projection in front so the pair
> stays adjacent.  Every row keeps its own ksplit dot product (`nwarps`/`long_k`/`small_m` per shape, and the segments
> are 32-48 rows so `launch_ksplit`'s one-row fallback means no block straddles a segment), so both outputs are
> bit-identical.  **Three adjustments were made on acceptance.**  (1) Both fusions are now provable: `GGML_CUDA_GDN_EPI_LOG=1`
> prints a `gdn_epi:` line the first time each band of *either* family fires (the submission instrumented only the
> mmvq half, so the F32 arm could not be gated).  (2) The ksplit epilogue's memory rule — which replaces the generic
> window check, since that check declines ~29 of 30 layers over allocator artefacts the fused launch never reads —
> gained the case the submission left open: when the activation is **already `Q8_1`** there is no quantize copy, the
> kernel reads it in place, and no written tensor may overlap it (with an F32 activation the writes do land inside
> `attn_norm-N` on every layer, and that is harmless precisely because the matvec reads the copy).  (3) The submission
> shipped no test or gate, so `tests/test-fusion-gate-beta-multiseq.cpp` grew **F32 and Q4_K arms** (77 cases, all
> bit-identical, with the F32 case **negative-tested**: dropping the F32 branch's `gb_x2 ? 2*ne01 : ne01` row count
> fails all 11 F32 shapes at maxdiff 0.7-1.4) and `scripts/gate-gdn-epi.sh` was added.  Bit-identical: prefill-logit
> KLD **-0.000001 / 100.000 %** (F32 arm) and **0.000000 / 100.000 %** (Q4_K arm) at `-ub 1/4/8` against a base
> recorded from the previous build, same-seed greedy text identical on both arms, `none == draft-mtp`, and the
> reorder-only Flash-Next IQ4_NL arm (`df389355f5e8`) unchanged given that its projection type takes neither epilogue.
> Worth **+1.9 %** tg128 (Qwen3.6-35B-A3B UD-Q4_K_M, F32 arm) and **+1.0 %** (LMStudio Q4_K_M, Q4_K arm), MTP
> +1.0/+0.8 %, `llama-batched-bench -npl 1,4,8` TG +2.1/+1.3/+0.9 % and +0.9/+2.8/+1.8 % with pp512 and the
> Q8_0-alpha 27B control flat.  Record: `WORKLOG.md` 261117.003, `INVARIANTS.md` r304, `DIAGNOSTIC.md` §7.1,
> `MANIFESTS.md` (block 10 row).

> **r299: a mid-run pinned-tier latch's MIXTURE is gated on the LOGITS (`TODO` #282 retired).**  Block **12** (the
> `MOE_HOST_POOL_PIN_FAULT` diagnostic and its `late` latch).  `late` used to fire on the first bounce-ring grow after
> `g_sized`; when sizing moved to REGISTRATION (r254/r292) that fired while the pool tier was still being built, so the
> `pinlate` arm had degenerated to **1 pool of 141** and **2** cache-served ops (of 5 069) and no longer reached the
> shape it exists for (issue #278: the pools are built, the run is live, then a grow is refused).  It now also waits
> for the first ROUTED op (`g_routed_op_seen`), which restores a real mixture on the gate's config (141 pools /
> 30 791 MiB, 6 342 pre-latch fills, 151 rolled-back fills, `get_ok` 660 / `decline_all` 1 082).  The mixture is a
> ~1e-5 fp32 association difference, **not** corruption (mean KLD 0.000001 / max 0.000051 / same-top-p 100.000 % at
> the field-shape latch, against a 0.005 / 98 % limit; the wholesale arms stay byte-identical to `ref`), so
> `scripts/gate-host-pool.sh` gates that arm on the KLD (base recorded in-run from its own `ref` config) instead of on
> the generated text.  Record: `benchmarks/2026-11-16-pinlate-mixture-logits.md`, `INVARIANTS.md` r299,
> `GREEDY-PURITY.md` §95.

**18 official blocks (`0000`-`0017`) + the temporary block `0300` = 19 default patches** against
`release.json.base` (**`4f9dfa0e3`**; the base is the 2026-11-13 r278 re-base, which replaced the
2026-11-08 r236 `a691b2345` base), one `git am` commit each, applied in filename order (`0000`-`0016`
then `0300`).  The optional artifacts (`optional/*/01xx-*.patch`: `0100` two-lane prefill, `0101` mixed
K/V) are **not** in this set and never in the default apply.  The base is a `release.json` field — this
line only states which re-base it is.

> **r298: the expert cache's alias guard owes the ROLE, and a take-over's promise owes a repair (`TODO` #335/#336
> retired).**  Blocks **09** (`table_t.sem`, the role-aware `alias_find_checked` + its in-place `sem_role_matches`
> comparer, the `taken_cpy` promise and its writes in `moe_cache_take_over`/`moe_cache_update_host`/
> `moe_cache_remap_dev`), **10** (`moe_cache_repair_copy`, the `take-over promises broken=/repaired=` census line,
> `MOE_EXPERT_TAKEOVER_FAULT`, and the redirect's served/declined split with its repair call) and **15** (the promise
> in the GTT prefill in-place path).  The consumer resolved a table from the scheduler's `input_cpy` address guarded by
> device + layer only, so a buffer recycled for a **sibling role of the same layer** served the neighbour's arena in
> place: `blk.43.ffn_up_exps` computed out of `blk.43.ffn_down_exps` (`nan`, then `-2.1e7`; Flash-Next + MTP, 2 devices
> `-sm layer`, `-c 32768`), which was r297's `f40ae789f219`-vs-`7a3474cbe5f1` pair and, with a capture baking the
> wrong pointer, its degenerate pressure arm.  The in-place prefill read itself is a base-pointer swap: **KLD
> 0.000000 / same-top-p 100.000 %** against the staged arm.  A promise broken by an eviction between the hook and the
> consumer's launch is now re-filled from the host master instead of read.  Knobs: `MOE_EXPERT_ALIAS_ROLE_CHECK`
> (default 1, A/B), `MOE_EXPERT_TAKEOVER_FAULT` (diagnostic).  Record:
> `benchmarks/2026-11-16-in-place-read-alias-role.md`, `INVARIANTS.md` r298, `GREEDY-PURITY.md` §89 (corrected) + §94.

> **r294: the MTP target h-rows path is opt-in (GitHub issue #318).**  Upstream `#31927`'s device-side `h_nextn`
> rows came in with the r278 base and r281 turned them on for every single-head MTP model, because the call site is
> upstream's.  A Windows/HIP user measured that arm as a **-1.3 to -1.6 % decode loss** (identical text, identical
> draft acceptance, bisected to the arm); here it is neutral.  Block 02 now ships the **pre-`#31927` host readback**
> and keeps the device path behind `LLAMA_MTP_DEV_ROWS=1`.  One file (`common/speculative.cpp`); blocks 03-`0300`
> were re-cut (their `From` id only).  Gate: `scripts/gate-mtp-dev-rows.sh`; record: `WORKLOG.md` r294,
> `archive/work/mtp-dev-rows/` (which also holds the on-device-carry rewrite that measured -0.5 % and was dropped).

> **r288: the block-number re-org.**  The old block 14 (`-sm relaxed-tensor`, temporary) became **`0300`**
> and moved to the end of the apply; the old 15 (streamed KV) and 16 (UMA GTT) became **14** and **15**; the
> old 17 (mixed K/V) became **optional `0101`** and left the default set; the unnumbered two-lane-prefill
> optional artifact became **optional `0100`**.  The re-org changes no code: the new default tree is
> byte-identical to r287's with block 17 removed, and default + `0101` reproduces r287's release tree
> (`89b25552…`) byte for byte — both proved in `WORKLOG.md` r288.  Historical entries below keep the block
> numbers they were written with; the mapping is in `WORKLOG.md` (r288).

> **r287: block 17 — mixed K/V cache types (PR #312, @mjohanning99) — now optional block `0101`.**  K `q8_0`
> with V `q4_0` / `q5_0` / `q5_1` on a model whose attention layers are all 256-wide is read natively instead of staged through the
> whole-cache F16 scratch: the tile kernel takes a second type parameter for V, the three pairs have head-256
> instances, and the RDNA4 band accepts them.  `GGML_CUDA_FA_KV_MIXED=0` restores the staged path; every other
> mixed pair (and qwen4exp, whose QSA op asserts K->type == V->type) is still refused.  The default path is
> unchanged (prefill-logit 0.000697 / 98.784 % f16 and 0.000580 / 98.882 % q8_0, same as r286).  Block 17 is
> a new block, not an amendment: the context-gate hunk lives in block 10's file and the width-probe hunk in
> block 06's, so folding it into block 05 would have had to split it across three blocks.  Gate:
> `scripts/gate-mixed-kv.sh`; record: `WORKLOG.md` r287.  The original artifact, measurements and review are
> preserved in `archive/work/mixed-kv/`.  **r288 moved it out of the default set** as optional `0101` — the
> section below (and `optional/mixed-kv/README.md`) is the current location.

> **r283: the n-gram family gets the greedy-purity notice the draft family already had.**  A draftless
> (n-gram) speculator's width is a verify-batch width like `--spec-draft-n-max` is, but it had no
> clamp into the guaranteed band and its default (ngram-mod 64, the ngram-map family 48) is already
> outside it, so a user who only asked for `--spec-type ngram-mod` was in the relaxed band silently.
> `common_init_from_params` now prints the same W-level trade there, once, naming
> `--spec-ngram-mod-n-max 7`.  No default moved, no computation changed: a notice only.  Blocks 10-16
> are re-cut (`From` id only); `benchmarks/2026-11-14-spec-gdn-split.md`,
> `GREEDY-PURITY.md` §11.
>
> **r282: GitHub issue #309 -- the SPECULATOR SET chose the chunked-GDN prefill split.**  The chunked
> `/ sequential GDN threshold is now the snapshot set, `max(K > 16 ? K : 16)`, not floored at
> `n_rs_batch`: the draftless n-gram family is unbounded (`--spec-ngram-mod-n-max` defaults to 64), so
> adding `ngram-mod` to `--spec-type` moved the prefill tail 16 -> 65 and changed the model's own
> greedy text, on the Bartowski AND the Unsloth Q8_0 of qwen35 27B, with no quant difference involved.
> The wide draft is kept (verbatim-copy decode 528.2 t/s, pure); no new environment variable.  One
> file moved (`ggml/src/ggml-cuda/gated_delta_net.cu`, **block 10**, which owns the fixed-D tail);
> blocks 00-09 are byte-identical -- `benchmarks/2026-11-14-spec-gdn-split.md`, `GREEDY-PURITY.md` §88,
> `INVARIANTS.md` r282, gate `scripts/gate-spec-gdn-split.sh`.
>
> **r281: GitHub issue #311 -- upstream #30285's padded-head clamp cost the head-256 prefill 13 % of its kernel,
> and block 05 spells it so an unpadded head does not pay.**  `min(k0_stop, DKQ/2) - k0_start` in
> `fattn-mma-f16.cuh`'s K/V tile loader exists so a **padded** head (40/72) never reads past its real head size; for
> `DKQ % 16 == 0` it cannot bind, yet it changes codegen for the whole instantiation: the RDNA4 head-256 prefill
> kernel went **4543.7 -> 5108.2 ms (+12.4 %)** over the same 992 dispatches (identical launch geometry and
> resources, identical text/PPL/acceptance) and `pp4096 @ d32768` on the reporter's dense 27B arm went
> **875.6 -> 839.4 t/s**.  The unpadded arm is now a constant-folded plain subtraction, which restores r250's ISA
> exactly (107 342 instructions in the kernel, 4 594 in `load_tile_rows<132,...>`) and the arm to **876.0**.  One
> file in block 05; blocks 06-16 were re-cut (their `From` id only).  Gates: `FLASH_ATTN_EXT` 6997/6997,
> prefill-logit 0.000697 / 98.784 % (f16) and 0.000580 / 98.882 % (q8_0), width probe PASS, dense coherence
> identical -- `benchmarks/2026-11-14-fa-prefill-min-codegen.md`, `INVARIANTS.md` r281.
>
> **r280: block 11's test-only `LLAMA_LAZY_BUF_MB` export is portable (PR #310), and the portability lint now
> judges the lines the delivery inserts into an upstream file.**  One file moved — `tests/test-llama-archs.cpp` —
> so nothing in a model, kernel or loader path changed; r279's tree `d6372d47a` becomes `b83424ef5` and the gates
> whose code did not move were not re-run.  The BLOCK 11 note below carries the detail; the detector change
> (`tests/` in scope, `setenv`/`unsetenv`/`putenv` listed, added-line reporting for edited files) is in
> `scripts/README.md` and `INVARIANTS.md` (r280), and the campaign record is `archive/work/win-setenv-shim/`.
>
> **r279: two contributor-reported correctness fixes, folded into the blocks that own the code.**  Cut, validated
> and gated *before* r278 was ever tagged or pushed — r278's tree is `69161d3b0`, r279's is `d6372d47a`, base and
> block structure unchanged.
>
> 1. **Block 10 — `-sm tensor --load-mode none` could load different weights on different loads (GitHub issue
>    #308).**  The meta backend's segmented (fused) `set_tensor_async()` row-aligned ASYNC arm queues a zero guard of
>    up to 512 bytes **past** the requested range (the scheduler's `copy_experts` MMQ pad).  The loader's chunked
>    upload reaches that arm for row-aligned chunks, and the next chunk usually starts mid-row — the SYNCHRONOUS
>    splice — which is not ordered against copies already queued on a device stream, so a late guard zeroed the next
>    chunk's real weight bytes.  Symptom: each load internally deterministic, the fingerprint changing **between**
>    loads (2/6 on stock r273, 1/24 on r277 per the report; a needle answer can flip).  The backend context now
>    records a pending async segmented upload on a model/weights buffer and the synchronous arm drains it first
>    (`GGML_META_SEG_DRAIN=0` = A/B, `GGML_META_SEG_DRAIN_LOG=1` = census).  Measured on this box: **90
>    async->sync transitions in ONE 35B-A3B `-sm tensor --load-mode none` load**, and 12 loads produced one text.
>    Gate: `scripts/gate-meta-seg-drain.sh`.  **Not Windows-specific** — nothing in the mechanism is.
> 2. **Block 12 — Windows `pool_pread()` waited on the shared HANDLE, not on its own read (GitHub issue #307).**
>    `hEvent == NULL` makes the handle the completion object, and a handle is signalled when *any* I/O on it
>    completes, while the placement read queue hands the same fd to `qd` readers at once: a reader returns while its
>    own read is in flight (wrong expert bytes — a run that degenerates to one token) and the late completion writes
>    into a dead stack frame (the silent prewarm exit).  Each reading thread now owns a manual-reset event, reset
>    before every `ReadFile`; a failed `CreateEventW` fails the fill.  **Windows-only by construction:** the POSIX
>    arm is one synchronous `pread`, and the queue arms here are byte-identical at the default QD 8 — the fix rests
>    on review + the reporter's Windows runs, and is re-linted by `validate-set.sh`, not measured on Linux.

> **r278: the `4f9dfa0e3` re-base.**  No contributor patch.  The whole set was replayed from `a691b2345` onto
> upstream `master` at `4f9dfa0e3` (164 commits, 751 files, +40 612 / −24 226) as a ladder climb — one rung per
> block, each rung resolved, built and coherent — then re-cut here.  The campaign's ledger, conflict map and 20
> decisions are in `archive/work/upstream-rebase-261113/`; the release record is `WORKLOG.md` 261113.015.
>
> 1. **The series is still exactly 17 commits, and BOTH rung-repairs are squashed into the block that owns
>    them** (they were separate commits on the climb because a rung had already shipped them):
>    * **block 05** now carries the FA instance-set repair — upstream's `#31959`-era switch to head-agnostic
>      instance files folded its two new heads into it, which left the delivery's unconditional dispatch with
>      **32 undefined** `ggml_cuda_flash_attn_ext_mma_f16_case<40|72,…>` symbols and hid **14 FP8-KV**
>      instances.  The set is the delivery's **typed** `…-dkqN-dvN.cu` layout again (one declaration per file,
>      one file per (head, ncols1, ncols2)); head 72 is the `DKQp`/`DVp = GGML_PAD(head, 16)` form upstream
>      introduced, and the `f8_e4m3` tile/vec column the same switch dropped is back.  `generate_cu_files.py`
>      emits that typed layout again (as merged it would `os.remove` the delivery's typed files on a re-run):
>      **invariant — running it in `ggml/src/ggml-cuda/template-instances/` leaves `git status` clean.**
>      Oracle: `test-backend-ops -o FLASH_ATTN_EXT` **6997/6997** at this tip.
>    * **block 11** now carries the folded hyper-connection `h_nextn` export fix.  Upstream `a8fad21e9`
>      (`#31927`) asserts `src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens` in
>      `build_h_nextn_dev()`; a qwen4exp graph exports the **contiguous** `build_hc_combine()` result
>      `[n_embd, hc, n_tokens]` (a pure view gets no backend assignment and the host readback looks one up),
>      whose memory layout *is* `[n_embd_out, n_tokens]`.  The invariant is re-keyed on the **folded row**
>      (`ggml_nelements(src) == n_embd_out*n_tokens`, the original checks kept for the 2-D layout, the
>      discriminator `ne[0] == n_embd_out` because a one-token graph is `[n_embd, hc, 1]`).  r277 never reaches
>      it (`#31927` is not in the r236 base); `gate-kv-residency.sh`'s pool section is what found it.
> 2. **Merged-count facts of this base** (they supersede the `108`/`109` note under block 11, which was a
>    statement about the r127 tree): `GGML_OP_COUNT` is **106** after block 12 (`ALL_GATHER`), and
>    `RPC_PROTO_PATCH_VERSION` is **8**, with all 24 `RPC_CMD` messages still paired.  Re-derive these from the
>    merged enum at every re-base; never trust either side's literal.
> 3. **`graph_max_nodes()` models the KV rotation normally on this base** — the r267 amendment's mechanism (the
>    per-layer device rotation constants that upstream `#31073` introduced) is what the merged budget counts, and
>    `gate-node-budget.sh` passes **4/4 with a 440-entry margin** on every arm, so no rescue path is needed here.
> 4. **Upstream pruned its own GDN graph builders/tags**, so `LLM_FUSED_OP_GDN_AR/CH` do not exist any more: the
>    delivery's `n_rs_batch` argument and the `gated_delta_net_chunked*.cu` kernels are the **surviving**
>    implementation (block 03), not an addition beside upstream's.
> 5. **Block 00 still carries the `ac931b5bc` (`#30542`) revert** (`D17`): the HIP VMM pool hangs this box on
>    ROCm 10.1/gfx1201 with the `GGML_HIP_NO_VMM=OFF` build the host-expert tier needs.  Block `0300` is still
>    **TEMPORARY** (`-sm relaxed-tensor`): upstream's deny is verbatim at `4f9dfa0e3` and nothing in the range
>    touches `llm_arch_supports_sm_tensor`.
> 6. **Gates at the re-cut** (full numbers in `WORKLOG.md` 261113.015): 17/17 per-block builds, dense-4B
>    coherence `1c5d32ac537d`, prefill-logit KLD 0.000697 / 98.784 % (base recorded from the unpatched
>    `4f9dfa0e3`, `VMM=ON`) plus the `q8_0`, `f8_e4m3` and `--sm tensor 0,1,2` arms, `gate-host-pool` **54/54**,
>    node-budget 4/4, every other block gate PASS, and `gate-kv-residency`'s **multi-device** pool section red on a
>    pre-existing 2-device MTP nondeterminism (`D20`, `TODO` #321 — it reproduces on the shipped r277 build).

> **r251: where this release's two handles closed.**  No contributor patch.  One block change and one
> docs-only close.
>
> 1. **`TODO` #283, the `GGML_CUDA_GRAPH_OPT` branch streams get their own range (block 10).**  The fork/join
>    scheduler mapped a concurrent branch to `stream(device, branch_idx + 1)`, so **branch 0 ran on
>    `copy_stream()`** -- the stream every staging fill, `stage_gather` and pool fill uses, and where a second copy
>    stream (the parked `wip/expert-transfer-engine/0002`) would have landed at index 2.  `common.cuh` now
>    reserves **1..4 for copy streams** (`copy_stream()` stays index 1; 2..4 are that parked second-stream
>    reservation) and bases the branch streams at **5**, with `static_assert(1 + 4 + 3 <= GGML_CUDA_MAX_STREAMS)`
>    and `ggml_cuda_is_copy_stream_index()` asserted at the mapping and at the `curr_stream_no` selection site; a
>    `-lv 4` census prints both ranges.  `ggml_cuda_concurrent_event::is_valid()` also indexed
>    `write_ranges[stream - 1]` against an `n_streams` vector -- an out-of-bounds read for any base other than 1 --
>    and is base-relative now.  **Default-off and text-neutral** (4B `1c5d32ac537d` at 1 and 3 GPU, option on ==
>    unset; prefill-logit **0.000000 / 100.000 %**); the measured timing effect is **inside noise** (+0.4 %
>    decode, -0.1 % MTP verify on 35B-A3B `-ncmoe 40` with ~10.4 k fills per run), because staging is issued at
>    MoE nodes, outside the Q/K/V fork window -- the deliverable is the layout contract.
>    `scripts/gate-graph-opt-streams.sh` is its gate (and it fails rather than passing when the census is empty:
>    the arm needs `--fit off`, and Flash-Next never creates a concurrent event at all).
> 2. **`TODO` #270, closed as VERIFIED-OBSOLETE -- no code (no block touched).**  `llama-batched-bench -c 16384`
>    on Flash-Next GSQ-RCO IQ3_S at `-ncmoe 48` does **not** segfault on r250/r251 in any reported arm (17 arms:
>    1/2/3 devices, `-c` 8192..1048576, `-npp` 16/64/512/16384, `-npl` 1/8, `--fit off`, cache off, headroom
>    256/12000 MiB, `-ncmoe` 44/46/48, the r214 pool path).  The census names the mechanism that removed it: the
>    slab yields the arena to the compute buffer and re-takes it (`evicted 5.3-5.5 GiB ... re-armed 30-54
>    tables`), and at a genuine over-subscription it **refuses in one line** naming the work buffer / cache floor
>    / ring hole (then streams).  A silent SIGSEGV with no output at all is the archive's stale-`llama-batched-bench`
>    trap; `INVARIANTS.md` r251 carries the measurement.
>
> **r250: where this release's four follow-ups folded.**  No contributor patch this time — four `TODO`
> items closed by the delivery itself (`#135`, `#284`, `#315`, `#311`).
>
> 1. **`TODO` #284, `GGML_SCHED_STAGE_MODE` RETIRED (block 09).**  The ring's *redirect* form (point the split
>    input at the ring slot instead of copying it in with `stage_d2d`) is deleted, together with
>    `sched_stage_restore()`, the `orig` field, the mode-1 free-event record and the redirect tripwire, plus the
>    two remaining reads of the variable (in `ggml-cuda.cu`'s `stage_upload` and, after the r240/r249 file split,
>    in `ggml-cuda-moe-cache-hooks.cu`).  It bought one D2D (**+0.2-0.3 %** prefill, measured) and its
>    correctness rested on the consuming graph being uncaptured — true only above the staging width gate, because
>    capture here is decode-only (`ggml_cuda_graph_is_multi_token()` skips every multi-token graph).  The recorded
>    "-sm layer: mode 1 aborts / mode 0 corrupts" does **not** reproduce on r249/r250 (4 arms, byte-identical text
>    in both modes), and the VMEM it was meant to buy needs an arena-sizing policy that does not exist, so it is
>    retired rather than re-timed.  The retirement is a no-op on the default path: text identical to r249 in every
>    host-expert arm and prefill-logit KLD **-0.000000 / 100.000 %**.
> 2. **`TODO` #135, a degenerate `-sm tensor` share is REFUSED (block 09).**
>    `llama_model::check_host_expert_split_shares()` throws at load when 2+ devices, a **host-resident** expert
>    table and a granularity-rounded per-device share of **zero** coincide — measured 35B-A3B UD-Q4_K_M
>    `-ncmoe 40`: decode **20.5 t/s at 3 devices against 109.7 at 2** (Q3_K_M 23.0/105.0; Q8_0 95.7/90.2, whose
>    32-element blocks leave every device a share; the same 3-device arm all-VRAM is 130.9).  The criterion is the
>    loader's own rule (FFN granularity `lcm(blck_size,128)`), never a model list, and it is conditioned on host
>    placement because the same zero share is healthy all-VRAM.  `GGML_TENSOR_SPLIT_ALLOW_DEGENERATE=1` is the
>    escape hatch; every 3-device arm the delivery validates keeps loading.
> 3. **`TODO` #315, the `n_rs_seq` diagnostic refuses a narrow ubatch (block 10).**  `GGML_FORCE_N_RS_SEQ=N` now
>    needs `--ub >= N + 2` (the rollback tracker keeps `n_rs_seq + 1` tail tokens in one ubatch) and says so in
>    one line instead of aborting in upstream's `llama_batch_allocr::split_equal()`.  The plain (`n_rs_seq == 0`)
>    path is untouched, and the r244/r249 rows keep `--ub 8`: `--ub 4`/`--ub 1` are impossible at depth 3 by
>    construction.
> 4. **`TODO` #311, the fused `hc_post_rms` non-temporal hints: measured NEUTRAL, no code added (block 11
>    untouched).**  Two builds, interleaved A/B — gfx1201 2x R9700 host-expert arms (1657.9 vs 1685.3 t/s, +1.7 %
>    inside a 4 % spread; the delivery-style arm 1489.1 vs 1499.4, +0.7 %) and gfx1151 all-VRAM
>    (`LLAMA_FUSED_DSV4_HC_POST=1`, 558 `fused=1`): 926.1 vs 920.3 t/s over **6** reps (**-0.6 %**).  The
>    measurement is the record; `ENVIRONMENT.md`/`INVARIANTS.md` r250 carry it.
>
> **r249: where this release's one change folded.**  Contributor PR #295 (`overdoingism`): r244's one-kernel GDN
> conv step (`GGML_CUDA_FUSE_GDN_CONV_STORE`, block 10) took **one** sequence, so a `--kv-unified` server whose
> verify ubatch carries `S > 1` (two or more slots verifying together) ran the whole chain on every GDN layer.
> The step now takes **1..8 sequences, one block row a sequence** (`grid = dim3(C/256, S)`), with `T`/`C`/`S`
> read from the transposed view (its root is the in-projection's 2-D `[C, T*S]`), the per-sequence strides
> checked, and the state left as the `GET_ROWS` **copy** when `S > 1` (the gather is deferred for one sequence
> only — one sequence's cache rows may be another's source, so `ggml_cuda_gdn_store_gather_deferrable()`
> refuses `m.S != 1`).  `GGML_CUDA_CONV_DEBUG=1` prints the `GDN_CONV_STORE` line **once per sequence count**
> and it now carries `S=`.  Kill switches unchanged.  **No code adjustment was needed** (the rare contributor
> patch that matched its claims exactly); the submitted patch's sha256 is reproduced in
> `archive/work/gdn-conv-store-multiseq/`.  Bit-identical: both texts *and* every per-token logprob against r248
> on a 2-slot unified server (and with `GGML_CUDA_FUSE_GDN_CONV_STORE=0` / `GGML_CUDA_DISABLE_CONV_FUSION=1`,
> which is kernel == chain on the path itself), plus `-np 4` (S=4), 35B-A3B, `GGML_CUDA_DISABLE_GRAPHS=1`,
> `-sm tensor` 2 devices and `draft-mtp`; prefill-logit KLD **-0.000000 / 99.990 %** under `GGML_FORCE_N_RS_SEQ=3`
> and **0.000000 / 100.000 %** at the plain point; the width-probe anchors are r244's exactly; Protocol A
> acceptance identical (dense 0.89545, MoE 0.92920).  Worth **~1.0-1.2 %** per verify step on a 2-slot dense 27B
> arm (the submitter: 1.6-1.8 %), VRAM unchanged.  `INVARIANTS.md` r249; `WORKLOG.md` (newest entry).
>
> **r243: where this release's one change folded.**  Contributor PR #289 (`bsp2020`): the qwen4exp **host PLE gather**
> (`llm_graph_input_ple::set_input`, the path that replaced the CPU `get_rows` node) now writes the dequantized
> `per_layer_token_embd` rows **straight into the graph input** when that input lives in a host buffer (the
> scratch + `ggml_backend_tensor_set` copy is gone) and splits the row gather over **one thread per 4096 rows**,
> capped by `cparams.n_threads_batch` (i.e. `--threads`/`-tb`) and by the hardware.  Folded into **block 11**.
> Kill switches `LLAMA_PLE_DIRECT=0`, `LLAMA_PLE_THREADS=1`, census `LLAMA_PLE_DEBUG=1` (INFO: `ple gather: <rows>
> rows, <threads> threads, direct=1`); gates: coherence + `scripts/gate-prefill-logits.sh --sm tensor --device 0,2`
> (`INVARIANTS.md` r243; `WORKLOG.md` 261109.008; `archive/work/ple-gather/`).  Bit-identical: greedy text on every
> arm and prefill-logit KLD **-0.000000 / 100.000 %**.  Worth **+1.3 %** prefill on the delivery-style `-ub 4096`
> arm (2 R9700 `-sm tensor`, 31.5k prompt) and **+1.2 %** at `-ub 4096` without the attendance pool, but **neutral**
> at the contributor's own `-ub 6144` field shape (+0.06 %, +0.32 % on a 101k prompt): the win is ubatch-boundary
> shaped.  Decode untouched (below 8192 rows it is one thread, and it always was).
>
> **r242: where this release's one change folded.**  Contributor PR #288 (`bsp2020`): the qwen4exp prefill chain
`DSV4_HC_POST -> RMS_NORM -> MUL(gamma)` becomes one kernel, and the two qwen4exp prefill producers of BF16 GEMM
activations (`hc_post_rms`'s `xn`, `dsv4_hc_pre`'s mixed stream) leave their RNE BF16 copy in `bf16_src1_cache` so
the rocBLAS BF16 hc GEMMs skip their conversion pass.  Folded into **block 11** (qwen4exp / hyper-connections).
Kill switches `GGML_CUDA_HC_POST_RMS=0` and `GGML_CUDA_BF16_PRODUCER=0|2`, census `GGML_CUDA_HC_POST_RMS_DEBUG=1`;
gates `scripts/gate-prefill-logits.sh --sm tensor --device 0,2` + `scripts/gate-hc-fusions.sh` (`INVARIANTS.md`
r242; `WORKLOG.md` 261109.007; `archive/work/hc-post-rms-bf16/`).  Bit-identical: greedy text on every arm,
prefill-logit KLD **-0.000000 / 100.000 %**.  Worth **+6.0 %** prefill on a 31.5k prompt and **+8.1 %** on a 101k one
(2 R9700 `-sm tensor`), **+6.8 %** on the delivery-style arm; 1 device neutral (no Meta device -> no chain to fuse); gfx1100 bit-identical
and neutral, gfx1151 bit-identical and **+6.7 %**, 372 `fused=1` / 0 declined on both.
>
> **r244: where this release's changes folded (contributor PR #292).**  Three commits, each with its own kill
switch, all bit-identical to the chain: the GDN conv takes upstream #31660's rollback store again (**block 10**,
`gdn-conv.cu`), the same conv step runs as one kernel on that store (**block 10**, new
`gdn-conv-store.cu`/`.cuh` + the dispatcher entry), and the DFlash layer-input copies move next to each layer
instead of after the whole graph (**block 12**, `src/llama-graph.cpp`'s upstream `build_layer_inp_dev()`,
`LLAMA_LAYER_INP_EARLY`).  Two adjustments were made on acceptance: `GGML_CUDA_FUSE_GDN_CONV_STORE` now stands
down with `GGML_CUDA_DISABLE_CONV_FUSION` (with only the direct conv disabled, the "chain" arm still ran the new
kernel and the W=1 logits diverged from W=8 by 5.88 -- width probe `P=3584`), and `GGML_CUDA_CONV_DEBUG` prints a
`GDN_CONV_STORE` census so the path can be proven to fire.  `INVARIANTS.md` r244 also **corrects** the r241 entry
that said the direct conv declined on a multi-sequence ubatch: it declined on every `#31660`-store graph, single
sequence included.  Worth ~+1 % prefill (the conv restore) and ~+1 % decode (the one-kernel step), and -176 MiB
with DFlash2 (the layer-input order).  Gates: prefill logits KLD -0.000000 / 99.990 % in the store path, width
probe `P=2048/3584/4096` on 27B + 35B-A3B at 1 and 3 GPUs identical to r243, MTP Protocol A acceptance identical
(dense 0.50588, MoE 0.73899), per-block build 4/4 (`--fast --changed-from 72f7753fd`).  `WORKLOG.md` 261109.009;
`archive/work/gdn-conv-store/`.
>
> **r241: where this release's one change folded.**  GitHub issue #291 (the conv-state store's rollback index was
built per conv layer, per graph: `arange` + `scale_bias` + `cast` for the same K <= 8 int32 values, 144 of the
1268 nodes of the dense-27B MTP verify graph, every speculative round).  It is now built once per (graph,
device) and each layer takes a view, `LLAMA_SHARE_SLOT_REV=0` the kill switch.  Folded into **block 03** (the
rollback tracker, `build_conv_state_store`).  Gate `scripts/gate-slot-rev-share.sh`; `INVARIANTS.md` r241;
`WORKLOG.md` 261109.005; `benchmarks/2026-11-09-issue-291-slot-rev-share.md`.  Bit-identical: coherence
`1c5d32ac537d`, prefill-logit KLD 0.000697 / 98.784 % (both unchanged), MTP decode +1.03 % at 10.5k depth and
+4.0 % on a decode-dominated prompt.
>
> **r240: where this release's changes folded.**  GitHub issue #290 (an hc base copy per layer held to the end
> of a `-sm layer` prefill graph, plus the two per-graph activation caches leapfrogging) -> **block 12** for the
> base-copy ordering in `hyperconn.cu`, and **block 10** for everything else: `GGML_CUDA_POOL_STACK_CENSUS`
> (live vs dead-but-blocked entries, per kind) in `common.cuh` + the graph-end hook in `ggml-cuda.cu`, the BF16
> src1 cache's block reuse in `common.cuh`, and the MMB activation cache's evicted-block re-key in `mmb.cu`.
> That fold is what `scripts/gate-per-block-build.sh` verifies block by block, the gate is
> `scripts/gate-hc-base-copy.sh`, and the tree is the one the release numbers were measured on (`WORKLOG.md`
> 261109.004).
>
> **r239: where this release's one change folded.**  GitHub issue #287 (a fused gate+up+GLU MoE overwrote the
> host-expert scheduler copy it was still reading) -> **block 10**, which owns
> `ggml_cuda_check_fusion_memory_ranges()` in `ggml-cuda-try-fuse.cu`: a leaf `src` (`GGML_OP_NONE`) is skipped
> only when its buffer is not a COMPUTE buffer, so a scheduler copy of a host expert table is compared against
> the fusion's out nodes like any other src.  The same rule is applied at the rope-fwht matcher's own leaf skip
> in the same file, and `GGML_CUDA_FUSE_TRACE=1` now reports every declined alias class.  That fold is what
> `scripts/gate-per-block-build.sh` verifies block by block, and the tree is the one the release numbers were
> measured on (`WORKLOG.md` 261109.003).
>
> **r238: where this release's one change folded.**  GitHub issue #285 (a plain norm-rows match inheriting the
> gated match's gate index) -> **block 10**, whose `ggml_cuda_norm_rows_try_fuse()` is the only caller of the two
> matchers: `pre` is now a local in the gated matcher and is written to the struct only on success, the plain
> matcher clears it, and the struct's fields are default-initialised.  That is what
> `scripts/gate-per-block-build.sh` verifies block by block, and the tree is the one the release numbers were
> measured on (`WORKLOG.md` 261109.002).
>
> **r237: where this release's two changes folded.**  `--lazy-mode mlockr` (populate the lazy table with mlock,
> then **munlock** it: the pages stay hot in the page cache and become reclaimable again) -> **block 00**, which
> owns `include/llama.h`'s `llama_lazy_mode`, the `-lzm/--lazy-mode` option in `common/arg.cpp`, `llama_mlock`, and
> `lazy_read::mlock_ranges`.  The prefill-arena fix (`moe_cache_pending` / `moe_cache_register` /
> `moe_cache_stage_ready`, the registration pre-pass in the scheduler, and the arena arming on the first complete
> table set) -> **block 12**, which owns the backend iface, the scheduler's host-weight staging, the CUDA hooks and
> the expert cache.  Both folds are what `scripts/gate-per-block-build.sh` verifies block by block, and the tree is
> the one the release numbers were measured on (`WORKLOG.md` 261108.018).
>
> **r236: where the re-base's amendment commits folded.**  The re-base produced eleven amendment commits on top
> of the 16 blocks (the `TODO` fixes `#296`/`#297`/`#298`/`#301`/`#302`/`#304`, the pool-order and
> shared-host-pool refusals, and the MMB slot-order fix).  The delivery is a 16-patch set, so each folded into
> the block whose file state matches its preimage: `#302` (FA tile loader) -> **block 05**; `#304` (MMF compact
> tile width) -> **block 08**; the per-graph MMB/BF16 LIFO fix and `#298` (BF16 src1 pool order) -> **block 10**;
> `#297` (indexer census) -> **block 11**; `#296` (the two dead CPU hunks) -> **block 12**; the attendance-pool
> refusal, the shared-host-pool expert refusal, the MMB pool slot order, `#301` (ids compaction) and the VMM
> pool-order assert -> **block 14**.  The final tree is bit-identical to the campaign's working chain
> (`a4093f9da`), and the folded placement is what `scripts/gate-per-block-build.sh` verifies builds block by
> block.  Block `0300` is **temporary** (see its section): it is a local relaxation of an upstream
rule, kept separate on purpose so it can be dropped without touching any other block.  This file
is the per-block reference: what a block contains, what it changes, the knobs its code reads and the
purity notes that constrain it.  It is **not** a changelog — the release-by-release record is
[`../WORKLOG.md`](../WORKLOG.md), the apply order and verification contract is
[`../MANIFESTS.md`](../MANIFESTS.md), provenance and drift policy is [`../BASELINE.md`](../BASELINE.md),
and every environment variable is catalogued in [`../ENVIRONMENT.md`](../ENVIRONMENT.md).

> **Dated notes.**  This file used to be the running record of block amendments (16-block numbering,
> `r1`..`r93`).  That history is preserved verbatim in
> [`../archive/docs/patch-notes-history.md`](../archive/docs/patch-notes-history.md) and is what
> `WORKLOG.md` entries and `archive/work/<campaign>/` records cite.  Everything below describes the
> **current** blocks in **V2.0** numbering.

## Apply

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout "$(jq -r .base /path/to/rdna-boosts/release.json)"
bash /path/to/rdna-boosts/scripts/apply-all.sh .          # creates branch rdna-boosts, 16 commits
bash /path/to/rdna-boosts/scripts/apply-all.sh --include-beta .   # + beta/*/*.patch (NOT the release tree)
```

All blocks with **`git am`**, in order.  `git apply` on the concatenated series silently drops hunks; the
manual equivalent is `git am patches/00[0-9][0-9]-*.patch patches/03[0-9][0-9]-*.patch` (official
`0000`-`0016`, then the temporary `0300`).  `apply-all.sh` asserts the applied tree equals
`release.json.tree` on the strict path.

## The r328 re-base (2026-11-21) — same delivery, new base

The set was re-based from `4f9dfa0e3` (r327) onto **`919794500`** — 228 upstream commits, 1944 files,
+147 k / −41 k — as a ladder climb: one `git cherry-pick` per block, each rung resolved, built and
coherence-checked before the next.  **No block's feature set changed**; the rung repairs are squashed into
their owning blocks (00's `top_k_gather_rows`, 05's `nb32` → `int64_t`, 16's `-Wsign-compare`), and block 03
now carries its Apache-2.0 attribution in the two chunked-GDN headers (see the block's *Provenance / licence*
paragraph).  What moved, per block, that a reader would notice:

| block | the re-base's shape |
|---|---|
| 00 | upstream took `#32505`; the `mm_ids_helper_512_10` top-k gather is re-ported and lives here (D15); `#30542`'s revert is carried |
| 01 | clean apply + the 64-bit warp mask |
| 02 | the DFlash spec refactor resolved as a MERGE (five conflicts, all unions); the adaptive arm reads 29.3 → 65.2 t/s on identical text |
| 03 | test-file union (upstream's `padded_q`/`permuted_k` layouts + `n_rs_batch`), +8.8 % chunked prefill |
| 04 | seven rope arms unioned, upstream's blanket guard dropped (the delivery's kernels invalidate it) |
| 05 | **D16**: the delivery's FA iteration model wins over upstream's `#32407` rotation; `nb32` widened as `#32217` does; FA matrix 7453/0 |
| 06 | unions only; MMB follows upstream's few-row MMQ precedence (compiled out under HIP) |
| 07 | both `mmvq.cu` conflicts unioned; the RDNA3_5 `ne11` gate is adopted as a dispatch threshold |
| 08 | **D4** additive; four forced fixes, incl. a silent `force_tiling` → `has_gate` template artifact |
| 09 | `seq_rm` adopted; the offload relaxation is block 09's own (issue #294's rule); r338 adds the **opt-in** `-of tp-ffn-even` FFN split + the `-of` tag layer |
| 10 | the fusion dispatcher reconciled into `ggml-cuda-try-fuse.cu` — upstream's `#32454` `{NORM,MUL}` pair were the only missing arms, and they are D4's |
| 11 | **D13** carried (upstream's FP8 PLE scale + the delivery's lazy reader coexist); the five merge sites |
| 12 | the speculator class merged onto upstream's `dflash_options`/`init(opt)` seam — **D17: the delivery's DFlash feature set stays**, measured |
| 13 | clean apply + the meta device iface's trailing initializers |
| 14 | `GGML_OP_COUNT` recounted to **109** (every `static_assert` was merge context) |
| 15 | R10.3 closed at this rung: arena decode 49.9 t/s median against r327's 49.7, text unchanged |
| 16 | upstream's `tools/server/` moved 32 times; the fair share, `-ib`, the skew and the duty cycle resolved against it |
| 0300 | **`TODO` #351 answered: it cannot be dropped** — flint still refuses `-sm tensor` at this base |

The per-rung record (conflict tables, exit criteria, findings) is `wip/upstream-rebase-261120/RUNGS.md`; the
numbered decisions are its `DECISIONS.md`.

## Block index

Sizes are `git diff` line counts against the block's parent (i.e. what that one commit adds), and matter
only as a rough shape.

| # | patch | subject | +/− | files |
|---|---|---|---|---|
| 00 | `0000-…-block-00-foundation-band-uniformity-Meta` | foundation: band uniformity, Meta wrapper, allocator (+ r323: a GLU may take its gate's memory, `GGML_GLU_INPLACE`; + r237: `--lazy-mode mlockr`, i.e. populate then **release** the lazy table's pin — see the block section) | +1068 / −263 | 36 |
| 01 | `0001-…-block-01-hybrid-HIP-all-reduce-RDNA4-gat` | hybrid HIP all-reduce (+ r259: `GGML_CUDA_ALLREDUCE=q8ce` — the copy-engine chain with a **lossy, opt-in** 8-bit wire: q8_0 blocks of Walsh-Hadamard-rotated values, any rank count, +8-13 % prefill on the delivery's own 3-device box; the concept is contributor PR #298) | +2901 / −49 | 4 |
| 02 | `0002-…-block-02-adaptive-MTP-draft-depth` | adaptive MTP draft depth (+ r218: `spec_draft_align_cache()` realigns the drafter's KV with the batch it ingests, issue #272) | +1445 / −113 | 24 |
| 03 | `0003-…-block-03-chunked-gated-delta-net-prefill` | chunked GDN prefill + rollback tracker (+ r241: the conv-state store's rollback index is built once per graph per device instead of once per conv layer, `LLAMA_SHARE_SLOT_REV=0` the kill switch — GitHub issue #291) | +3373 / −31 | 25 |
| 04 | `0004-…-block-04-BF16-KV-cache-and-native-BF16-f` | BF16 KV cache + native-BF16 FA | +606 / −195 | 8 |
| 05 | `0005-…-block-05-flash-attention-band-native-qua` | FA band / native quantized K-V / derived kq mask (+ the three kq-mask fills that lacked their sibling's buffer guard, r131; + the band's fully-masked group skip, r133; + r160: the packed kq mask is only **reserved** where a batch needing it is reachable, issue #238; + r164: the derived input is reusable on hybrid models, PR #242; + r172: the derived mask covers batches of several sequences — 1.03 GiB device + 0.94 GiB host back on a 2-slot unified server, PR #247; + r208: RDNA2 (gfx1030) prefill — the `q_global` threshold 16 → 64 and the D=256 `ncols2` cap lift, and the clamped in-bounds tail — PR #270/#271; + r254: `resolve_fused_ops`' `multi_stream` names `LLM_ARCH_DEEPSEEK41`, so the derived-kq-mask probe is skipped on V4.1's always-per-sequence cache (`llama-server -np 4 --kv-unified` aborted at `deepseek41.cpp:552` before this) — GitHub issue #300; + r268: the launchers' GQA choice asks the one mask predicate; + **r314 (contributor PR #329, @overdoingism): the band also takes 128-dim heads whose GQA ratio is not a multiple of 8** (5, 6, 7, 9..12 -- outside the band an odd ratio folds nothing, so a GQA 7 decode reads each K/V head once per query head), in the band's existing 128-dim `ncols1 <= 4` instances and its 32-column block for every query width (no new config rows, no new instances, no 64-column row and no fetch-ahead for this head size).  It is **on where it pays, not unconditionally**: `ggml_cuda_fattn_band_wmma_h128_applies()` takes a 128-dim layer only when `K->ne[1] * passes_saved >= 20000`, where `passes_saved` is the tile's pass count minus the band's (`ceil(ratio/ncols2_tile) - ceil(ratio/8)`) -- the measured crossover of the class, since the band's fixed per-layer cost (the packed-mask prepass, the `P = nsm` fixup combine) is not amortized over a short cache (band/tile at the decode width: 1.26 at 2048 / 0.94 at 4096 for ratio 5, 1.05 / 0.72 for ratio 7, 1.24 / 0.96 for 10 at 4096/8192, 1.45 / 0.91 for 12 at 4096/32768).  `K->ne[1]` is the layer's KV cache size and the test is **never** the used length (a verify batch moves that by `W-1` rows, and a decode step and its verify must take one kernel -- `GREEDY-PURITY.md` 36); this is what keeps a sliding-window layer, whose cache holds `n_swa + n_ubatch` cells for the whole run, on the tile kernel: unconditional, the band cost ricursive 65B (64 of 80 layers windowed at 1024) **4.5-5.8 %** of decode at d0..d32K, and 0 % at d0/d4K plus -0.5..-0.9 % at d16K/d32K with the gate.  `GGML_HIP_FA_BAND_WMMA_H128` = `auto` (default) / `0` (kill switch) / `1` (forced, the measurement arm); `GGML_HIP_FA_BAND_H128_MIN_WORK` is the constant.  The 2-D launch is additionally guarded on the compiled instance (`Q->ne[0] == 256 || ncols1 <= 4`), so a 128-dim op cannot be launched with `gridDim.y = P` against an instance whose band path is compiled out. `test-backend-ops` gains 384 cases (ratios 5/6/7/12, 8 and 4 K/V heads, widths 1..16, q8_0/f16 at kv 512/1024/4096 with a 256-cell masked group, plus q8_0/f16/**bf16** at kv 32768 for the band itself); the band's oracle is that suite run with `GGML_HIP_FA_BAND_WMMA_H128=1`, because the auto gate sends the short-cache cases to the tile kernel (`MANIFESTS.md` gate 05); + **r315 (`TODO` #345): the 256-dim head class gets the same work gate** -- `ggml_cuda_fattn_band_wmma_h256_applies()`, `K->ne[1] * max(passes_tile - passes_band, 1) >= 20000` (`GGML_HIP_FA_BAND_WMMA_H256` = `auto`/`0`/`1`, `GGML_HIP_FA_BAND_H256_MIN_WORK`), i.e. band from 10000 cells for GQA 6 and 20000 for GQA 8 and GQA 12.  The 256-dim band is a **verify-width** kernel: at the decode width it loses 2.64 (q8_0) / 1.96 (f16) at 512 cells, 1.26 / 1.48 at 4096 and is at best 0.96 / 1.09 at 8192, while at verify width 8 it wins 0.76 / 0.71 at 1024 and 0.18 / 0.25 at 32768; the class's published-default losses were **-4.6 % (27B d0), -9.8 % (35B-A3B d0), -4.0 % (Flash-Next d0)** of tg64 and -4.7 % on the 27B's `draft-mtp n3` arm, and with the gate they read **+4.4/+1.8/+1.8/0.0/0.0 %** (27B d0/4K/8K/16K/32K), **+7.4/+3.1 %** (35B-A3B), **+3.1/+2.3 %** (Flash-Next) and **+2.0 %** (35B-A3B MTP n3), at **-1.1 %** on the 27B MTP n3 arm at a 5.2K cache, with the deep `draft-mtp n7` arm kept where the band is worth **+6.4 %** (20.5K prompt).  The `max(..., 1)` floor is what gates GQA 8 (which folds whole outside the band, so the band saves no passes there but still measures 2.46x worse at the decode width and 0.45 better at a deep verify width) by cells instead of disabling it.  Two corrections are carried here: `K->ne[1]` at the FA op is the **padded used length**, not the cache size (`INVARIANTS.md` r315 corrects r314 item 1; the 8192/16384 readings are the graph-reservation pass), so the gate can flip exactly once per run and a verify batch straddling that 256-cell boundary takes the other family for one step -- measured 0.327 maxdiff at P=9980, 0 in every constant-family arm (`GREEDY-PURITY.md` 96/97); and `TODO` #345 route (b) (adaptive `P = min(nsm, ceil(cells/nbatch_fa))`) is refuted by measurement -- at depth there are no idle blocks, and at a short cache the idle blocks are free while a smaller `P` serialises the KV iterations (512 cells: P8 52.6 us vs P16 31.1).  Gate: `MANIFESTS.md` gate 05; record: `benchmarks/2026-11-18-fa-band-h256.md`
`ggml_cuda_flash_attn_ext_has_mask()` (moved to `fattn-common.cuh`), so a derived op takes the same `ncols2` as the
packed one on a tile-selected layout, +0.6-1.3 % pp512 there and one abort class closed — contributor PR #303) | +6394 / −754 | 341 |
| 06 | `0006-…-block-06-MMB-quantized-prefill-GEMM` | MMB quantized prefill GEMM (+ r132: the per-arch dispatch keys on the running device, not the primary; + r245: the policy accessors are per DEVICE too) | +3001 / −17 | 11 |
| 07 | `0007-…-block-07-k-quant-boosts-mmvq-VDR-Q6_K-MM` | k-quant boosts (VDR, Q6_K MMQ, Q1_0, grid pad) (+ r368: the dense Q5_K VDR-4 dot product and the opt-in `GGML_CUDA_Q6K_MMQ` band — issue #374; + r378: the dense **Q6_K** VDR-4 dot product, the third RDNA4 build-time opt-in — contributor PR #386) | +1628 / −141 | 14 |
| 08 | `0008-…-block-08-fused-kernels-old-08-fusions-ol` | fused kernels + fused MoE (+ r132: the Q8_1 cache's view-offset keying and source-range guard; + r145: the rms_norm reduction-order selector — strided by default, `GGML_CUDA_RMS_NORM_VEC=1` opts into upstream #29720's float4 grouping; + r161: the dense arm's `!ids` assert no longer gates the routed fused gate arm — issue #241; + r368: Q5_K and IQ4_XS take 2 rows per block at the RDNA3 verify widths — issue #374) | +5834 / −461 | 38 |
| 09 | `0009-…-block-09-host-resident-MoE-iface-schedul` | host-resident MoE: iface, scheduler, cache, slab hooks (+ r120: the second draft scheduler's slot is per arch, DFlash2 fix; + r132: the split-state cache hit returns instead of copying; + r144: the traffic report's decode-band census + the `GGML_CUDA_GRAPH_TRACE` graph-call counters; + r149: the graph-cache key carries the subgraph's weight identity, so a split graph's per-layer subgraphs replay — TODO #107; + r203: PR #266's sync-free decode-band device remap and the in-place pool read, `GGML_MOE_DEVREMAP`/`MOE_HOST_POOL_COLD`; + r221: the remap is **tensor-split and covering-pool aware** (the Meta backend forwards it per device, and a host pool that covers its tensor is a cold source) — TODO #269; + r209: **Windows** — the WDDM free-VRAM figure behind `cudaMemGetInfo` (`GGML_CUDA_WDDM_FREE`) and the working-set release of an uploaded tensor's mapping — PR #269; + r250: the staging **redirect** form is RETIRED (`GGML_SCHED_STAGE_MODE` deleted — `TODO` #284) and a degenerate `-sm tensor` spread of host-resident expert tables is REFUSED at load (`check_host_expert_split_shares()`, `TODO` #135); + r253: the demand fill OWNS its device (`moe_cache_update_host` switches to the table's device and names a caller that did not, issue #294) and a bounce entry whose drain event cannot be queried is reported instead of being silently reused; + r269: the Meta split copy zeroes each device's unwritten next-expert guard, so a Q8_0 `ffn_down_exps` table on `-sm tensor -ncmoe` no longer emits repeated `/`); + r292: the arena is settled against the capacity a prefill -> decode drop returns (demand-gated; see the r292 note below); + r297: the prefill MoE fusions' **in-place contract** (`moe_cache_fusion_serve()` — NONE / IN_PLACE / MIXED-stand-down, per lane via `moe_cache_get_table`) plus the `-lv 4` prefill-fusion census, and the fusion guard's above-band stand-down is REMOVED because it was dead code (a routed host-weight op is its own single-node split, so the fusions cannot fire for a cache-managed table — `INVARIANTS.md` r297, `TODO` #327 retired); + r317: the DECODE band gets the same contract and its own census (`mmvf_glu`/`mmvq_glu` in_place/staged + `mixed_lanes`, issue #294) | +18265 / −547 | 70 |
| 10 | `0010-…-block-10-slab-fusion-dispatcher-async-in` | slab + fusion dispatcher + async input ring (infrastructure) (+ r199: PR #262's `q4_0` KV cache write fold, `GGML_CUDA_KV_FOLD_Q4_0`; + **r343: the slab headroom default is `1408 + 128 x n_gpu` MiB (1536 / 1664 / 1792)**, it was `1152 + 128 x n_gpu` (1280 / 1408 / 1536) at r206 -- the +256 MiB base buys the allocation a SECOND context's graph makes after the slab has extended (the two-arm server's 2-row decode graph asks 741.48 MiB in one allocation, `INVARIANTS.md` r343), and it costs no arena on a budgeted shape; + r206: the slab headroom default was `1152 + 128 x n_gpu` MiB (1280 / 1408 / 1536), it was `640 + 128 x n_gpu`; + r132: its two gated-q8_1 launch arms take the same guard; graph_optimize selects its own device; + r139: the compute-buffer chunk follows a live slab, issue #214; + r158: the replay guard compares the live tensors in place with a source-packed store, the graph key is built once per call; + r159: the FA prefill staging arena gains a **KV-chunked ring** (`GGML_CUDA_FA_STAGE_CHUNK`) and an **eager allocation mode** (`GGML_CUDA_FA_STAGE_PREALLOC=2`), both opt-in; + r160: the reserve-reason note records that the M-RoPE term is a declared/reachable 2-D capability, not "any M-RoPE model" — see the block section; + r174: the M-RoPE section power is computed once, PR #249; + r183: PR #256's three GDN decode folds, its shared-expert gate fold and the 2-D copy guard; + r186: the conv fusion's single-device gate is gone, so the fusion and the r183 folds now run on `-sm tensor`/`-sm layer` too; + r187: PR #258's five quantized-KV decode folds; + r188: PR #259's shared-expert lane Q8_1 publish; + r189: the r183 2-D copy guard gets a vectorised fallback for the copies it refuses; + r198: PR #260's mixed K-quant x Q6_K row concat, its `.inc` ksplit body and the codegen fix for the r192 MTP hold; + r202: the fusion-gate oracle's 33-case matrix, tests only; + r203: PR #266's `moe_cache_remap` hook wrapper, relocated here with the other iface wrappers; + r205: the `q5_0` and `iq4_nl` KV cache write folds, `GGML_CUDA_KV_FOLD_Q5_0` / `GGML_CUDA_KV_FOLD_IQ4_NL`, and the shared `RMR_FWHT_LAUNCH` dispatch — `TODO` #120 closed; + r225: the norm-rows fusion's gate `MUL_MAT` pre-dispatch checks the byte ranges of what it reads at launch and declines on an overlap, so the alloc dep that makes it safe on the scheduler path is no longer the only guard — issue #276; + r238: the plain norm-rows match clears `m.pre` and the gated match writes it only on success, so a DECLINED SILU-gated match no longer hands a gate `MUL_MAT` to the plain path — GitHub issue #285; + r240: `GGML_CUDA_POOL_STACK_CENSUS` reports what a graph still holds on the device pool stack at its end (live vs dead-but-blocked), and both per-graph activation caches (BF16 src1, MMB) reuse their block instead of replacing it per layer — GitHub issue #290; + r244: PR #292's GDN conv on the `#31660` rollback store (`gdn_conv_check` takes the 4-D window view and its `SET_ROWS`) and that conv step as one kernel (`gdn-conv-store.cu`, `GGML_CUDA_FUSE_GDN_CONV_STORE`), which also stands down with `GGML_CUDA_DISABLE_CONV_FUSION`; + r249: PR #295's one-kernel step also takes a **multi-sequence** ubatch, 1..8 sequences one block row each, with the state left as the `GET_ROWS` copy when `S > 1` and the census printing `S=` once per sequence count; + r250: `GGML_FORCE_N_RS_SEQ` refuses a ubatch narrower than `n_rs_seq + 2` with one line instead of aborting in `split_equal` — `TODO` #315; + r251: the `GGML_CUDA_GRAPH_OPT` branch streams move to a reserved range above the copy streams (branches 5..7, copy streams 1..4, `copy_stream()` unchanged), `is_valid()`'s range indexing is base-relative, and a `-lv 4` census prints both ranges -- `TODO` #283; + r253: `moe_cache_update`, `moe_cache_gather` and `moe_cache_remap` set the backend's device before they touch the arena, which every other hook in the same file already did -- issue #294; + r254: `dsv4_cache` names `LLM_ARCH_DEEPSEEK41`, the two synthetic reserve probes in `process_ubatch` take a **full-cache** memory context and `cparams.n_seq_max` for a dsv4 cache (`probe_mctx()`/`probe_n_rs_seqs()`; the live context's write ubatch made `cpy_k` assert), and `top_k_argsort_cuda` gathers the sorted indices with a kernel (`top_k_gather_rows`) instead of `cudaMemcpy2DAsync`, which the driver refuses into a movable-boundary-slab view — GitHub issue #300; + r269: the segmented async tail guard gets the same per-device zero fill; + r297: the fusion SITES take the in-place contract — the MMB routed gate+up+GLU triple, both MMQ gate+up+GLU triples, `ggml_cuda_mul_mat_q_pair` (optional `src0`/`ids` overrides, so both lanes and the one shared quantize reach the arena) and the MMQ `swiglu->down` fold — each standing down on `MOE_CACHE_SERVE_MIXED`; inert on every config measured, byte-identical to r296 on the staged arms (`TODO` #327, `benchmarks/2026-11-16-prefill-in-place-fusion-contract.md`)) + r317: every routed fused launch resolves the expert cache first (`moe_cache_fusion_serve()`: IN_PLACE arena copies, NONE + `moe_cache_repair_copy`, MIXED stands down) -- issue #294; + r324: the expert weighted sum is computed without fma contraction on BOTH paths behind one knob (`GGML_CUDA_MWR_EXACT`) and the reduction fold takes precedence over the MUL-only down fold (`GGML_CUDA_MWR_FOLD_FIRST`), with the fold's serve conditions enforced at the arming site -- contributor PR #335; + r321: the serve query's placement contract is corrected and completed (GitHub issue #332) -- a **single-lane** caller (`gate == nullptr`: the decode down fold, the single-lane routed bias/scale folds, the RDNA3_5 MMQ `swiglu -> down` fold) was read as "the gate lane is satisfied" and therefore answered **MIXED** for a STAGED table, so every gate-less fusion stood down whenever its table was staged and its kernel set was a function of residency again; it now answers **NONE** (launch on the scheduler's copies), and the STAGED answer itself re-fills every staged lane whose take-over promise a mid-pass eviction broke, so the three site-local `moe_cache_repair_copy` calls are removed and the five fused sites that had none (the MMQ shared-quantize pair, the MMB routed triple, the two MMQ triples) are covered by construction.  Census: 35B-A3B 1 GPU `-ncmoe 24` `mmvq_glu=166/0 mixed_lanes=112` -> `166/112 mixed_lanes=0`; text byte-identical in every arm, MTP acceptance identical to the digit, prefill KLD 0.000000 -- `INVARIANTS.md` r321; + **r326 (contributor PR #336, `@overdoingism`): the graph-replay width band is `GGML_CUDA_GRAPH_MAX_TOKENS` (default 16, was `MMVQ_MAX_BATCH_SIZE` = 8)**, so a *repeating* 9..16-row graph is replayed like the <= 8-row band -- the 4-slot server under `LLAMA_SPEC_ALIGN` (a fixed 16-row verify every step) measured **178.1 -> 184.3 t/s (+3.5 %)** on 27B UD-Q4_K_XL and +1.8 % on 4B, `llama-batched-bench -npl 16` +1.2 % on both, `-npl 1/4/8` and the delivery default (`--spec-draft-n-max 7`, at most an 8-row verify) census-identical and byte-identical.  A width that MOVES pays a capture per new width (3-device `-sm tensor` at `n_max 15`: captures 150-240 -> 1350-1430, and that shape's rate is bimodal in BOTH arms, `GREEDY-PURITY.md` 11 -- an accepted limitation, `ENVIRONMENT.md` 7.4), and 9..16-row PRE-FILL ubatches (short prompt, prefill tail, small `-ub`) are captured too.  Because a 9..16-row op above the 8-row band STAGES its FA scratch, the staging arena may no longer be grown from inside a capture (`ggml_backend_cuda_context::capturing`, one WARN the first time; the call reads the K/V cache natively instead) -- the old "a multi-token graph is never captured" argument is retired in `fattn-common.cuh`.  `GGML_CUDA_GRAPH_MAX_TOKENS=8` restores r325 bit for bit.  Gate: `scripts/gate-graph-replay-width.sh`; record: `benchmarks/2026-11-20-graph-replay-16-tokens.md` -- `INVARIANTS.md` r326; + r368: the host VDR + dispatch case of the dense Q5_K kernel (issue #374); + r374: the two offline ctests that encoded upstream's mixed-K/V rule follow this block's same-type policy (issue #382); + r378: the host VDR + dispatch case of the dense Q6_K kernel (contributor PR #386) | +19312 / −5847 | 91 |
| 11 | `0011-…-block-11-qwen4exp-model-hyper-connection` | qwen4exp model/QSA/HC/lazy reader/indexer cache (+ r140/r141: the combine+norm fusion reads the pinned inject, reduces like the chain it replaces, and reaches merged-tensor GGUFs — issue #226; + r142: the separate-tensor mixer emits its inject GEMM beside the down GEMM, restoring the BF16 src1 reuse, +3.4 % prefill; + r148: the HC inject logit is the chain's 1/hc-**scaled** scatter logit in the fused mixer too, so the fused pair agrees with the model's own chain — issue #228; + r190: the fused indexer scorer and the derived indexer pool read **quantized** indexer keys (q8_0 + the q4/q5 family + iq4_nl), so `-ctk q8_0` takes the fast path, TODO #118; + r209: **Windows** — the host-resident PLE gather prefetches a ubatch's rows through `llama_prefetch_rows`, as gemma4 and deepseek41 already did — PR #269; + r242: the prefill chain **`DSV4_HC_POST -> RMS_NORM -> MUL(gamma)`** is one kernel (`dsv4_hc_post_rms_f32`), and the two BF16-GEMM activation producers write their RNE BF16 copy in the same pass (`bf16_src1_cache`), so the rocBLAS BF16 hc GEMMs skip their conversion -- contributor PR #288, `GGML_CUDA_HC_POST_RMS` / `GGML_CUDA_BF16_PRODUCER`, +6.0-8.1 % prefill on a 2-device `-sm tensor` qwen4exp arm; + r243: the **host PLE gather** writes the rows straight into the graph input and fans out over `--threads` (one thread per 4096 rows) -- contributor PR #289, `LLAMA_PLE_DIRECT` / `LLAMA_PLE_THREADS`, +1.3 % prefill on the `-ub 4096` delivery arm) | +13556 / −508 | 52 |
| 12 | `0012-…-block-12-campaign-remainder-CPU-wins-bac` | campaign remainder (+ r227: the host pool's disk tier is real on Windows (`ReadFile`/`FILE_FLAG_NO_BUFFERING`), a refused pool allocation reports and latches, and the exit census prints from the model teardown with the pinned tier's realized bytes and, on Windows, the adapter's aperture budget; + r224: the host-expert pool campaign — a DECODE-ranked pool, an eviction demote with in-budget headroom, coalesced prefill reads, and the heat-save truncation fix; + r221: a host pool that covers its tensor has nothing to re-rank, so `pool_rerank_from_heat_locked` returns before any bookkeeping — the write-once layout the decode remap's cold map needs, TODO #269; + r106: Meta `ALL_GATHER`, DFlash2 `-sm tensor`, slab narrow-2; + r111/r112: `--host-experts pool` drops the pinned master; FRAC 80 + O_DIRECT defaults; + r119: batched state restore; + r130: DFlash ingest tail, server prompt-cache residency; + r143: the expert cache drops a model's tables at `llama_model_free`; + r146: parking moves a mirroring indexer cache with the attention cache, issue #227; + r147: the host pool's fifth portability helper, issue #231; + r155: a restored context checkpoint is not saved again and dropped checkpoints' buffers are recycled, PR #236; + r162: a DFlash draft reserves its KV injection at `-ub` and its noise block at `n_seq × block`, not the lm_head over `n_ubatch`; + r163: the DFlash target writes its extracted layer inputs into F1's device store from inside the graph, so they are no longer graph outputs, and the host rows are reserved only when the host path runs — issue #240; + r173: a new prompt-cache state buffer is faulted in with huge pages, PR #248; + r203: PR #266's `g_dr_key_to_id` reindex in `moe_cache_forget_all` and the `heat_dec` tally in the lag policy; + r209: **Windows** — the host pool and the KV spill ceiling read `GlobalMemoryStatusEx` as their available-RAM figure — PR #269; + r218: the DFlash/DSpark drafter's KV is realigned with the batch it ingests so a partially reused prompt cannot invalidate it, issue #272) (+ r237: the prefill-arena fix — the arena arms on the first complete table set, and the scheduler registers every split's host-expert tables before the first one computes, so `-sm tensor` arms too; pp512 438 -> 1209 on `-ncmoe 48`; + r240: the `hc_combine_norm` base copy is the last pool allocation of its window and is killed right after the launch, so a `-sm layer` prefill graph no longer holds one copy per layer — GitHub issue #290; + r244: PR #292's DFlash layer-input copies move to just after each layer (`build_layer_inp_dev()`, `LLAMA_LAYER_INP_EARLY`) — the target's compute buffer 756.97 → 624.99 MiB / 580.99 MiB on dense 27B + DFlash2; + r253: `moe_cache_register` sets the backend's device first, like the other cache hooks -- issue #294; + r254: the early narrow-floor probe uses the same full-cache context (`probe_mctx()`), and `tests/test-llama-archs.cpp` runs the dsv4 arches' `Host experts` row (`DEEPSEEK4`/`DEEPSEEK41` in `host_experts_test()`, which is the regression arm for the `cpy_k` assert) with a `moe_cache_test()` split so the tiny device-cache rows stay DEEPSEEK2-only — GitHub issue #300; + r258: an identity expert table is served IN PLACE in the prefill band (`moe_cache_in_place`, the take-over's band gate lifted for identity tables only) -- `TODO` #133; + r294: the DEMAND TRANSPORT is `--load-mode` alone — `MOE_HOST_POOL_DIO` and `MOE_HOST_POOL_TRANSPORT` are REMOVED, `--load-mode none` fills through a buffered `pread` like the load it names, and `-lme mirror` states a covering pool instead of inferring one; and a PINNED `dio` transport now asks the platform question `pool_transport_apply_locked` used to skip; **r295: `parse_env()`'s own diagnostics are no longer swallowed** — a `--fit` run parses the environment inside the FIT PROBE, whose `common_fit_log_scope` demotes every level below its own to `GGML_LOG_LEVEL_DEBUG`, which `common_log_add` drops at every default verbosity, so the lines are buffered (`env_logf`) and flushed by the first caller that cannot be inside a quiet probe (a routed op, the first pool build, or the exit census) -- `TODO` #332; + r299: the `MOE_HOST_POOL_PIN_FAULT=late` latch waits for the first ROUTED op as well as `g_sized`, so the `pinlate` arm reproduces issue #278's field shape again (the sizing-at-registration move had degenerated it to 1 pool of 141); its MIXTURE is gated on the KLD, not the text -- `TODO` #282 retired, `INVARIANTS.md` r299; + r374: a zero-length device-state piece is skipped instead of copied, so a scattered sequence restore no longer aborts the offline `test-llama-context` -- issue #382; **r375: the stage-vs-gather transport is decided from a MEASURED gather read** (`GGML_SCHED_STAGE_FILL_RATIO`, the count in the gather kernel and its pinned mirror) instead of from coverage against a fixed 38 µs, and the three switches that lied are fixed: `GGML_SCHED_PIPELINE_BUFS=0` (GATHER) parsed as unset, r362's zero-carve rule undone by the late region requests, and `GGML_SCHED_STAGE=0` taking the serial upload -- issue #368) | +11382 / −1402 | 69 |
| 13 | `0013-…-block-13-MTP-draft-vocabulary-subset-spe` | MTP draft vocabulary subset (`--spec-draft-mtp-vocab N`, opt-in) | +588 / −8 | 19 |
| 14 | `0014-…-block-14-the-streamed-KV-a-fixed-VRAM-re` | **streamed KV** (opt-in, `--kv-window N\|auto`; the attendance pool `--kv-attendance-pool on\|off`; the MTP draft window `--spec-draft-kv-window N\|auto`, default `0`) (+ r248: the MTP draft window is a true ring for batches whose positions do not advance, a drafter failure can no longer fail a request, and the reserve reads the draft context's own ubatch — issue #297; + r264: the attendance pool is NOT SUPPORTED on a shared host/device pool (refused by design, one WARN — `TODO` #300 retired), `--fit` offers a placement only where this model+device can take it and prints the advice at WARN, and `gate-kv-residency.sh` grades the refusal, the hint and its own UMA reference arm; + r286: a region-backed buffer's 2-D state directions are **1-D only in both interfaces** (a 2-D device copy on the window's VMM region is refused by the driver on some stacks, which aborted a mixed gfx1100+gfx1201 `-sm tensor` server's prompt-cache save — issue #313), the block is gathered/scattered on the device (`ggml_cuda_cpy_2d_rows`) so a slot save+load went 4 686 → 24.5 ms on a windowed split, `--kv-window`/`--kv-attendance-pool` are common options (they were missing from `llama-bench` and every other non-server tool), `llama-bench` accepts `--kv-window`, and the spill's per-token cost is modelled on the **calibrated in-place read rate** (16-29 GB/s on gfx1201, its own measurement rather than the copy engine's, which is the number that diverges on a card reading its aperture slowly) — `ENVIRONMENT.md` §17.0, `benchmarks/2026-11-14-kv-window-313.md`); **r294: this is the block that makes a hole MAPPING-BACKED, so it carries the storage/transport split** — `host_expert_master_mapped()` (a hole set exists and `llama_mmap::SUPPORTED`) replaces five `use_mmap` tests, in `host_expert_buft`, both pool gates, `init_mappings` and the per-tensor mapped-or-read decision, so NO load mode can turn `-lme` into "pin the whole set" (measured: `-lme 30` under `--load-mode dio` pinned 48 284.6 MiB with no pool before, 31 363.7 MiB with the pool after, 0 mapping memcpys in both); **r295: the shipped text loses the superseded `11-26 %` spill cost** — `common/arg.cpp`'s `--kv-window` help line and `common/fit.cpp`'s placement hint now say the cost is linear in the depth past the window (nothing at or above the run depth), which is what the docs have said since r292 -- `TODO` #331, no computed number moves ; **r363: a batch that writes the mirror WITHOUT resolving through the pool — a prefill chunk, the QSA dense/shortcut arm — now DROPS the pages it wrote** (`ggml_kv_pool_drop`, the same `GGML_OP_KV_POOL` op with param 1 = 1; `LLAMA_KV_POOL_DROP=0` is the A/B arm), because the writer rule re-filled a resident page only when the batch that wrote it also resolved: a second request over a shared prefix read the first request's stale pool copies (225 M mismatching words under `LLAMA_KV_POOL_VERIFY=1`, a 90-entry prompt answered as "91 entries"; GitHub PR #369, `WORKLOG.md` 261125.010), and `gate-kv-residency.sh` gained the two-request arm that catches the class; **r364: a row-block device->host read is never a 2-D copy** (`ggml_cuda_rows_to_host()`): on ROCm a 2-D D2H into host memory needs a peer grant of the destination's pinned allocation, which is refused on a box whose slabs leave the driver no room, and llama.cpp's output/state buffers are ONE device's allocation read by every device of a `-sm tensor` split -- the abort `TODO` #124 recorded ("2-D read of 'result_output' failed (invalid argument)") and the delivery- level half of the two-arm campaign's STEP 15 (`TODO` #376 closed); the async form also selected no device before it issued its copy; **r374: the window plan and the pool mirror read the model's device plan only when they are ENGAGED** (a windowless, poolless cache used to ask `dev_layer(0)` for nothing and abort a model built without one -- `test-kv-cache`'s synthetic models), and the option's argument pair is ordered shortest-first for `test-arg-parser` -- issue #382 | +8205 / −991 | 51 |
| 15 | `0015-…-block-15-the-UMA-GTT-expert-store-an-APU` | **the UMA GTT expert store** (an APU's MoE expert set in one registered, mlocked region; `-lme` sizes it and is the streaming opt-in) | new in r263: the arena tier per `-lme`, the MTP head pinned outside that budget, the direct fill, the RDNA3_5 transport start arm and prefill streaming.  A model whose weights do not fit RAM is refused at load with the fix; the store/arena is inert on a discrete GPU (measured); **r294: the PLACEMENT transport is the one decision that must NOT follow `--load-mode`,** so `MOE_HOST_POOL_BULK_DIO` is renamed `MOE_HOST_POOL_PLACEMENT_MODE=dio|buffered` and is reported once per load (`+1 675 MiB` of page cache on `dio` against `+31 796 MiB` on `buffered` for a 47.9 GiB placement, measured cold), and `-lme mirror` reaches the GTT store's budget too; **r295: the pool exchange's inertness is NAMED** — the exit census reports `sink no-demote tables (...)`, the sub-mirror pools whose demote cannot be expressed (`n_slices != 0` or `host_bytes != expert_bytes`), so a `-sm tensor` split's `0 demoted / 0 declines / 0 retirements` carries its reason -- `TODO` #334; **r337: the ARENA arm declares its hole set, so its master is the read-only model mapping** (issue #347).  The arena makes no `-lme` plan by construction, so `host_expert_master_mapped()` said "not mapped" and the loader allocated a pageable copy of the WHOLE expert set on every `--load-mode` (18 662.0 MiB / 23 649 MiB peak `RssAnon` on 35B-A3B; 46 800 MiB in the reporter's Flash-Next).  `plan_gtt_expert_store()` now records its tables in `host_experts_holes`, and the predicate accepts the arena as a hole source; the two census lines that named the discrete pool on this tier were corrected; **r375: the iface member this block appends gains `gather_read`** (the gather's cumulative host bytes, issue #368) | +4949 / −368 | 16 |
| 16 | `0016-…-block-16-the-server-s-prompt-admission-p` | **the server's prompt admission policy**: the max-min fair share of the step, the per-step `CHUNK`, the shortest-remaining `SKEW` and the prefill/decode `DUTY` cycle (moved OUT of block 12 at r301 -- `TODO` #339; `ENVIRONMENT.md` §22) **and, since r365, the KV admission of a whole task** (`server_slot_sched::admit`, the reply reserve `LLAMA_SERVER_KV_ADMIT_RESERVE`, the `LLAMA_SERVER_KV_ADMIT` kill switch; `ENVIRONMENT.md` §29, PR #370; **r373: the share divides the pass's budget**, so a two-prompt window is split 1024/1024 instead of 1365/682 -- PR #376; **r374: the generated docs are regenerated** for block 14's reordered `--kv-region-pool, --kv-attendance-pool` pair -- issue #382; **r377: the KV full stop**, `kv_full_check()` at the top of `pre_decode()` plus the `n_batch_fill` cap in the prompt pass, default ON with `LLAMA_SERVER_KV_FULL_STOP=0` as the kill switch -- a reply that outgrows its reserve ends with a length stop instead of an HTTP 500, contributor PR #372, `DIAGNOSTIC.md` §29) | +687 / −23 | 10 |
| 17 | `0017-…-block-17-TQ1_0-TQ2_0-ternary-weights-on-` | **TQ1_0 / TQ2_0 (ternary) weights on the GPU**: `MUL_MAT` + `GET_ROWS` + the fp16/fp32/bf16 conversions, bit-identical to the CPU's AVX2 path (default-on, `GGML_CUDA_TQ=0` refuses the types again) — contributor PR #358, r356 | +974 / −2 | 9 |
| — | *(withdrawn)* | **the two-arm server — was block 17 until r352, withdrawn from the delivery**; it lives in [`../beta/prefill-decode-arms/`](../beta/prefill-decode-arms/README.md) (apply with `--include-beta`), it is not counted in `v<N>`, and its gates are beta-only | — | — |
| 0300 | `0300-…-block-0300-relaxed-tensor-split-mode-TEM` | **TEMPORARY**: `-sm relaxed-tensor` — tensor split with a per-device MoE amax scalar for `flint`/`mellum`/`mistral4` (in the default apply, but NOT an official block: it is not counted in `v<N>`) | +130 / −17 | 12 |

Block 05's file count is `template-instances/*.cu` (the FA kernel instantiations); block 10 is the
infrastructure split out of `ggml-cuda.cu` (slab/arena/try-fuse TUs) and block 11 is the qwen4exp
architecture (model, QSA/indexer/HC kernels, lazy reader) that used to share block 10 with it — the r109
split, tree-identical.

---

## Block 00 — foundation: band uniformity, the Meta wrapper, the allocator

> **r331 restore: this block's `ggml-alloc.c` half is present again.**  It was dropped by the r328 re-base (see the
> r331 note at the top of this file); the file is byte-identical to the r325 chain's per rung, so the r323
> amendment below, W4 (the unused-view release) and the issue-#183 `layout_fp` guard are the shipped behaviour
> again.  `test-alloc`'s `test_glu_inplace` passes and still fails with `GGML_GLU_INPLACE=0`.
>
> **r323 amendment (contributor PR #334, item 1 of 3): a GLU may take the memory of its gate**
> (`GGML_GLU_INPLACE`, on unless `0`).  `GGML_OP_GLU` joins `ggml_op_can_inplace()`, so an FFN's gate, up and
> GLU output are not all live at once.  The allocator's own preconditions do the gating (same layout — the
> two-input form; the one-input/split form halves `ne[0]` and never qualifies — and one reader with no views),
> and **only `src[0]` is offered**: the streaming GLU kernels read both operands before writing (CPU
> `ggml_vec_*glu_*` without `restrict`, CUDA/HIP `unary_gated_op_kernel` where `i == j0 == j1`, Metal
> `kernel_*glu`, Vulkan/SYCL/WebGPU/OpenCL one element per invocation), but **CANN**'s gated GLU is a chain
> (`aclnn Silu` into dst, then `aclnnInplaceMul(dst, src1)`), which would square a destroyed up operand and
> lose the gate; `dst == src0` there is the in-place `GGML_OP_UNARY` path every backend already runs.  The gate
> and the up are symmetric in an FFN, so the restriction costs nothing.  Measured: ROCm0 compute buffer
> **624.97 → 475.37 MiB** (27B UD-Q4_K_XL, 1 GPU, `-ub 2048`) and **+7.0 %** greedy decode on the 35B-A3B
> host-expert shape (121.6 → 130.5 t/s, three pairs); dense 27B MTP neutral.  No token moves: text
> byte-identical on/off on 4B / 27B (1 GPU and 3-device `-sm tensor` + MTP) / 35B-A3B host-expert / CPU, equal
> to the previous release's build, and prefill logits bit-identical (KLD 0.000000, top-p 100.000 %) at 1 and 3
> devices.  Gate: `scripts/gate-glu-inplace.sh` (`tests/test-alloc.cpp`'s `test_glu_inplace` is its unit leg and
> is negative-tested against the switch).  `scripts/gate-fusion-alias-copy.sh` now pins `GGML_GLU_INPLACE=0`
> for its two trace arms, because the fused window's output can no longer land on the dead host-expert
> scheduler copy — the protection is still needed wherever the rule does not apply, and the pinned arm proves
> it still declines.  Record: `benchmarks/2026-11-19-glu-inplace.md`, `DIAGNOSTIC.md` §1.1b.

> **r275 amendment (issue #306 cleanup):** the `-Wshadow` arm is now scoped on clang.  Plain clang `-Wshadow` also
> reports upstream's "local/parameter named after the field" idiom (102 sites, deliberately not renamed -- TODO #101),
> so clang gets `-Wno-shadow` for the `llama` target with `-Wshadow` re-enabled on the file this delivery adds
> (`llama-lazy-reader.cpp`); GCC keeps `-Wshadow=local` over the whole target.  The cold split-state helper also marks
> its unused `assume_sync` (`GGML_UNUSED`).  No codegen change.

> **r237 amendment: `--lazy-mode mlockr` — use mlock as a POPULATE, not as a residency guarantee.**  The
> existing `mlock` mode pulls every row of a marked table (the 26.8 GiB PLE table on Qwen3.8-Flash-Next) into
> the page cache and **pins** it for the process lifetime.  On a box where the expert arena auto-sizes into
> every free byte that is a memory-budget trap: the unevictable table leaves the *model mapping* as the only
> memory the kernel can reclaim, so the host-expert misses intermittently come from disk.  Measured
> (Flash-Next GSQ-RCO-IQ3_S, 2 devices `-sm tensor -ncmoe 48`, `-p 512`): `MemAvailable` bottomed at
> **1.0 GiB** with 76.1 GiB resident and one prefill rep read **13 t/s** against 1278 for its neighbours; the
> 1-device real-text prefill read **492-505 t/s**.  `mlockr` runs the same populate (so the tables are hot and
> everything else was squeezed out on the way in) and then **munlocks**: `munlock` only clears `VM_LOCKED`, so
> nothing is dropped and the pages are simply reclaimable again.  Same arms: **1250-1286 t/s** flat on the
> 2-device one (every rep), and **747-781 t/s** on the 1-device real-text prefill (**+54 %** over `mlock`,
> and +3.5x `--lazy-mode off`, which keeps the table in anonymous RAM instead).  The mode is a **mode value**
> (`-lzm mlockr`, `LLAMA_LAZY_MODE_MLOCKR`), not an environment variable, so it needs no `ENVIRONMENT.md`
> row; `mlock` is unchanged and remains the "never reclaim this" choice.

**What it is.**  The rules and the plumbing every later block assumes: *decode and verify must take the
same arithmetic*, the tensor-split wrapper must never abort on a legal graph, and the allocator must not
make output a function of the layout.  If a later block's purity claim is "one arm across `W = 1..8`", the
band rule it satisfies starts here.

**Contents.**

* **FA small-batch KV-split width invariance** (issue #25) — `launch_fattn`'s `parallel_blocks` heuristic
  maximised wave efficiency over `ntiles_dst`, a function of `Q->ne[1]`, so single-token decode and a
  verify batch grouped the online-softmax/PV partials differently.  It is evaluated as if `n_q == 1` for
  every `n_q <= 8` (`ntiles_dst_eff`); prefill (`n_q > 8`) is untouched.
* **CPU decode/verify band** — the llamafile `sgemm` path is gated to prefill (`n <= 8` takes `vec_dot`),
  because llamafile rejected `n < 2`, i.e. decode and verify accumulated differently on CPU.
* **Vulkan masked-V / freed-cell fixes** — `flash_attn.comp` / `flash_attn_cm1.comp` never read V for
  dead columns (baseline shaders, hence this block).
* **`-Wshadow` for the `llama` target** (GCC `-Wshadow=local`, clang plain) plus the sweep that makes it
  clean — the class of bug behind the 2026-09-11 dead-mask-chain finding (`GREEDY-PURITY.md` §23).  The
  sweep **keeps upstream's identifiers**: since r128 the loader parameter is `ml` again (the delivery had
  renamed it `ml_l` here, which re-skinned every re-base conflict in `src/llama-model.cpp` for no
  correctness gain — TODO #101), so clang reports that file's `ml` member vs `ml` parameter idiom and
  `build_amax_src1_f16()`'s `n_embd` local in `llama-graph.cpp`: **9 standing warnings, all benign and
  expected**, documented in `src/CMakeLists.txt`.  A `-Wshadow` hit anywhere else is the class the flag
  exists for.
* **`ggml-backend-meta`**: resolve a split-state through the view chain when the alias was never
  initialised (issue #170), return NULL from a failed per-device allocation instead of asserting (a
  clean OOM exit), and keep the split-state hot path at its pre-#170 shape with the #170 resolution in a
  `noinline, cold` helper.
* **The loader honours `--lazy-mode off` under a mapped load, and the Meta split uses the chunked async
  upload ring** (r122): an explicit `off` makes a `TENSOR_READ_LAZY` tensor (the PLE/engram tables) load
  into its own host buffer instead of being served from the `--load-mode mmap` mapping, so mmap keeps its
  fast mapped load for the bulk while the table is really resident (`auto` below 4 GiB and `none` are
  unchanged).  The stale `ggml_backend_dev_is_meta(dev) -> nullptr` bail is gone: the Meta async setter
  serves a mid-row chunk with `write_partial_row` (and falls back to the sync setter for a
  segmented/PARTIAL table), and the event proxy fans the staging-ring backpressure out to the simple
  devices.  Staging slots are 4 MiB (`LLAMA_LOAD_STAGE_MB`), the non-DIO default.  Cold Flash-Next 3-GPU
  `-sm tensor` load: `--load-mode none --lazy-mode off` **32.2 s -> 13.6 s**, and
  `--load-mode mmap --lazy-mode off` keeps the 27 GiB PLE resident at 23.8 s (vs `mmap` + `auto` 18.9 s
  with the PLE lazy); same-seed greedy text is byte-identical on Gemma4-E4B and Flash-Next.
* **`--lazy-mode mlock`: the PLE tables pinned in the page cache, with no copy** (r230): the `on` data
  path (rows read from the mapping on demand) plus **one populate + `mlock`** of every `TENSOR_READ_LAZY`
  table at load, so the bytes are never duplicated and can never be reclaimed or swapped.  The range is
  deliberately NOT put in the lazy `ranges` set -- that set gets `POSIX_MADV_RANDOM`, and readahead is
  exactly what the one bulk populate needs -- and there is no 4 GiB threshold (the mode pins the whole
  marked set).  Flash-Next GSQ-IQ3_S, 3 GPU `-sm tensor`: `VmLck` **26.82 GiB = the whole 27,465 MiB
  table**, `RssAnon` 1.3 GB where the `off` arm holds a 27 GiB anonymous copy; same-seed greedy text
  identical to `auto` and `off` (125 chars, `7d898d3d3e58`), and `llama-bench` pp2048/tg32 at parity
  (2570.4 / 77.41 vs `auto` 2549.1 / 77.55 and `off` 2574.8 / 76.27).  A warm page cache makes the pin a
  page-table walk (**0.19 s** for 27 GiB); a cold populate costs ~7 s (the kernel's `__mm_populate` rate,
  not I/O).  The pin is per process -- `Mlocked`/`Unevictable` return to 0 at exit and the pages are
  ordinary reclaimable page cache again -- and a refused `mlock` (`RLIMIT_MEMLOCK`) warns and leaves the
  table on the evictable page-cache path.
* **`ggml-alloc`**: release view sources whose views are never consumed (a real leak), and fingerprint the
  graph layout by node order + output marking so a *different* graph cannot reuse a layout computed for
  another (issue #183).  Since **r323** a **GLU may take the memory of its gate** (`GGML_GLU_INPLACE`, on
  unless `0`, `ggml_op_can_inplace(GGML_OP_GLU)`; only `src[0]` is offered, for CANN's chained gated GLU) —
  624.97 → 475.37 MiB of compute buffer on the 27B at `-ub 2048` and +7.0 % on the host-expert MoE decode,
  with no token moved.
* **`MUL_MAT_ID` repeated ids** — emit every `(token, iex)` occurrence as its own compact row and size the
  column grids for the expanded expert list (upstream bug; the delivery was the reproducer).
* **Shared-NextN MTP heads keep their own KV** — the draft driver inferred KV sharing from `ctx_other`
  alone, which is wrong for a `gemma4-assistant` head (upstream bug `04eb4c446`).
* **Multi-ubatch logits readback ordering** — the pinned async D2H copy is completed before the next
  ubatch runs, so a `llama-perplexity` `n_seq >= 4` run cannot read a torn readback.

**Files.**  `ggml/src/ggml-cuda/fattn-common.cuh`, `ggml-cuda/mmid.cu`/`mmf.cu`/`mmq.cu`,
`ggml-backend-meta.cpp`, `ggml-alloc.c`, `ggml-cpu/llamafile/sgemm.cpp`,
`ggml-vulkan/vulkan-shaders/flash_attn*.comp`, `src/llama-{graph,context,model,kv-cache,model-loader}.cpp`,
`src/llama-model-loader.h`, `include/llama.h`, `common/arg.cpp`, `tools/*/README.md`, `src/CMakeLists.txt`,
`src/models/*` (the shadow rename), `src/llama-grammar.cpp`, `common/speculative.cpp`.

**Knobs.**  `GGML_READBACK_SYNC` (diagnostic), `LLAMA_LOAD_STAGE_MB` (tuning, default `4`),
`GGML_GLU_INPLACE` (kill switch, default on).  The rest are behaviour, not switches.

**Notes.**  Block 00 is the *only* block whose changes are not gated on RDNA: it fixes code paths every
backend shares.  A re-base conflict here is usually an upstream fix arriving for the same bug — keep
upstream's version and drop the local hunk.

---

## Block 01 — hybrid HIP all-reduce

**What it is.**  A device-side all-reduce for the small tensors `-sm tensor` reduces on every decode step,
plus a per-size dispatch: small tensors take the internal pipeline, and the large ones go to an arm chosen
per model -- RCCL's ring when the model offloads experts to host memory, the copy-engine (SDMA) path
otherwise, with **peer access never enabled** (r165; the choice itself is wired in block 10, which owns the
slab state it reads).  Four files, ~2.4k lines, all in `allreduce-hip.cu` + `ggml-cuda.cu`.

**Contents.**  Internal host-staged pipeline and butterfly kernels; a wall-clock soft/hard spin budget so a
lagging rank fails soft instead of hanging (issue #139); eager `ncclCommInitAll` (a lazy mid-run init
perturbed the split compute and broke `-sm tensor -ncmoe` MTP purity); a first-runtime-failure fallback
that warns once, disables NCCL and re-routes to the internal path; an opt-in P2P/large path and the
copy-engine (SDMA) large-tensor path; and the `AR_PROFILE` device-list initialisation fix.

**r165 -- the large-tensor arm, and `TODO #109` closed.**  The Linux/HIP default is now `auto`: the internal
pipeline for decode/verify-sized tensors and a **large-tensor arm chosen once, at the first large
all-reduce** -- RCCL's ring when the model offloads experts to host memory (`g_comm_host_experts`, set by
`ggml_cuda_slab_arm()` in block 10), the copy-engine arm otherwise -- and **peer access is never enabled**.
Why: `hipDeviceEnablePeerAccess` alone (the AR path held constant) costs a replayed dense decode
42.25 -> 38.77 t/s on 3x R9700; the GPU critical path is unchanged (a per-token sync makes the arms equal:
41.1 vs 41.4), and the cost is not reversible after RCCL has made its mappings (every
`cudaDeviceDisablePeerAccess` returns `no error` and the arm stays at 37.9), so it has to be prevented at
init.  The two arms are good at different shapes, which is what sets the routing rule: the copy engine wins
every dense shape (27B `pp2048` 2178 vs 2018, Gemma4 31B 1998 vs 1944, Flash-Next all-VRAM decode 67.2 vs
59.9) while RCCL wins a PCIe-saturated host-expert prefill at **every** offload depth (Flash-Next IQ4_NL
2 GPU `-ncmoe 20` 809 vs 604, `-ncmoe 32` 555 vs 414, `-b/-ub 4096` `pp4096` 2901 vs 2344) -- disabling
RCCL's P2P globally instead costs 8 % on that shape (731-747 t/s), so the routing is what keeps both.
The copy-engine arm no longer enables peer access either (`GGML_CUDA_AR_CE_PEER=1` opts in; staged and
direct peer copies measure the same, so the default is off).  `GGML_CUDA_ALLREDUCE=hybrid` keeps the
pre-r165 P2P chain, `ce` pins the copy-engine half.  Purity: the decode/verify band's small/large
crossover is unchanged, so those paths are bit-identical to r164; the large arm is a prefill-numeric change,
gated at **mean KLD 0.001448 / same-top-p 98.676 %** against the RCCL arm on 3 devices `-sm tensor`
(`scripts/gate-prefill-logits.sh --sm tensor --device 0,1,2`, `GREEDY-PURITY.md` §67).  Numbers and the
isolation: `benchmarks/2026-10-28-allreduce-peer-access.md`; `WORKLOG.md` 261028.007.

**r259 -- `GGML_CUDA_ALLREDUCE=q8ce`: the copy-engine chain with an 8-bit wire (PR #298's concept).**  On a
bandwidth-constrained inter-GPU link the large-tensor exchange is what a prefill waits on, so this arm sends
34 B per 32 values instead of 64: each rank stages its contribution as **q8_0 blocks of
Walsh-Hadamard-rotated values** (H/sqrt(32); orthogonal, linear and its own inverse, so the ranks add in the
rotated domain and the receiving rank rotates back).  The rotation is what makes the format usable -- a single
outlier sets the whole block's scale otherwise, and LLM activations are full of them.  Phases, scratch,
events and ordering are the bf16 path unchanged; phase 1b reduces the rank's own chunk in fp32 against the
dequantized peer slices and re-quantizes, and phase 2b dequantizes **both** halves of the reduced data so
every rank still holds bit-identical values.  Two things had to be fixed relative to the contributed cut:
the chunk boundaries are **whole q8_0 blocks** (a block straddling two chunks would be rotated over
different data on the two sides and the sum would be meaningless), and the reduce is **n ranks**, not
exactly 2 (the contributor's gate required `n == 2`, which is unreachable on this delivery's 3-device box --
that restriction was worth the whole feature).  **It is lossy, so it is an algorithm of its own and not a
knob on `ce`:** nothing else -- not `auto` -- ever sets the wire, which is why the default arm stays
bit-identical (mean KLD **0.000000** against the previous release on 2 and 3 devices).  Selected, it reads
mean KLD **0.000697 / same-top-p 98.667 %** (27B Q8_0, f16 KV, 2 devices) and **0.000781 / 98.824 %** (3
devices), i.e. it *passes* the gate but is an approximation; the contributor's own run read 0.003321 /
97.706 % at a different point (a q8_0 KV on a heterogeneous pair).  Worth **+12.9 % prefill** on 3x R9700
(27B Q8_0 `pp4096` 2127.9/2132.6 -> 2393.1/2415.6 t/s, two rounds), **+9.5 %** on 35B-A3B Q8_0
(4321.6/4477.7 -> 4836.7/4801.4), **+2.5 %** on the 2-device x8 pair, and +17-21 % on a bandwidth-starved pair;
decode is flat on 3 devices and -0.4/-0.9 % `tg128` on the 2-device pair (a 64-token all-reduce there is above
the CE crossover, so the wire's extra quantize/dequantize runs).  It declines -- one WARN, then the bf16 wire, never an abort -- on a tensor whose element count
is not a multiple of 32 and on a split of more than 17 ranks.
MTP is **neutral**: Protocol A's four axes at `-sm tensor` 2 GPUs read acceptance 0.992 / 0.89967 / 0.82982 /
0.59333 and `draft-mtp n3` 99.8 / 92.6 / 87.1 / 69.7 t/s against `ce`'s 0.992 / 0.91041 / 0.82635 / 0.59628
and 100.1 / 93.4 / 86.5 / 69.9 (the code axis's acceptance moves -1.2 %, a near-tie flipping one draft token,
because the wire shifts the verify logits); `llama-batched-bench -npl 1,4,8` is within noise at B=1 and no
worse at B=4/B=8; and `none` == `draft-mtp n3` == `n7` byte-identically on every wire, because the
draft/verify band is not on the wire at all.
`benchmarks/2026-11-11-allreduce-q8ce-wire.md`; `WORKLOG.md` 261111.001.

**r272 -- the copy-engine 2-rank arm exchanges ONCE (contributor PR #304).**  For two ranks the bf16 large-tensor
arm no longer runs a reduce-scatter and then an all-gather: each rank ships its whole bf16 partial to the peer
once, and one kernel forms `fp32(bf16(fp32(own) + fp32(peer)))` straight into the output.  That is the rounding
of `ce_add_bf16` on the owner followed by the all-gather and `to_fp32` (fp32 addition is commutative, and the
kernel's cast is the same `__float2bfloat16`), so **the output bits cannot move** -- measured as a **byte-identical
5 GB log-prob dump** of a 40x512 prefill across the two arms, mean KLD **-0.000000 / 100.000 %** on the 2-device
`-sm tensor` arm, and identical same-seed greedy text on 2 and 3 devices.  Same bytes on the link in each
direction; one cross-device dependency instead of two, one kernel instead of an add pass plus a separate
`to_fp32` pass.  Worth **+1.0-1.4 %** prefill on the delivery's 2-device pair (27B Q8_0, pp512/2048/4096, two
interleaved rounds), decode flat.  Reach: `n == 2` only -- 3+ ranks keep the two-phase form untouched (a
3-device arm against a base recorded from the previous build reads 0.000000 / 99.990 %, the same numbers the
previous build reads against itself), and the `q8ce` 8-bit wire returns before this branch, so it keeps the
two-phase form.  Two delivery corrections to the contributed cut: `-lv 4` now prints one line when the form
fires (the arm had no census surface at all, and the policy is that a new arm must be nameable from a log), and
`GGML_CUDA_ALLREDUCE=auto` -- **the name this default is documented under** -- is now an accepted value.  Before
r272 it fell through the unknown-value branch and selected the butterfly: a run asking for the default lost the
whole comm layer, measured **-5 %** on a 2-device host-expert prefill (2046.8 -> 2158.4 t/s, two rounds each;
the arm-choice question there is NOT resolvable -- `ce` measured 2083.6 and 2241.8 on the same arm -- so the
finding is "the delivery's comm layer is worth 5 % here", not "the CE arm beats RCCL").  Gate:
`benchmarks/2026-11-12-allreduce-ce-single-exchange.md`; `WORKLOG.md` 261112.008.

**Knobs.**  `GGML_CUDA_ALLREDUCE` (unset = the dual-arm default on Linux/HIP since r165; `auto` is the same
chain by name since r272, then `hybrid`, `nccl`, `internal`, `ce`, `q8ce`, `none` / `meta` = the butterfly),
`GGML_CUDA_AR_CE_PEER`, `GGML_CUDA_AR_CE_SINGLE`, `GGML_CUDA_AR_P2P*`,
`GGML_CUDA_AR_CE_SCRATCH_MIB`, `GGML_CUDA_AR_SPIN_TIMEOUT_MS` / `_HARD_MS`,
`GGML_CUDA_AR_SMALL_BLOCKS` / `_SMALL_BYTES`, `GGML_CUDA_AR_KER_EVENTS`, `GGML_CUDA_AR_PROFILE`.

**Purity.**  `GGML_CUDA_ALLREDUCE=nccl` is **not** bit-identical under `-sm tensor` (the internal pipeline
BF16-round-trips), so it is a smoke comparison, never a purity reference.  The hybrid dispatch's
small/large crossover must not move with batch width — the 2-device crossover was raised to the 3-device
value (131072 elements) for exactly that reason (`GREEDY-PURITY.md` §11, cause A).

**Arch gate.**  The internal AR is RDNA4-only; on other arches it falls back to RCCL.  Cross-backend
consistency: the HIP split lives in `allreduce-hip.cu`, upstream's CUDA file is untouched.

---

## Block 02 — adaptive MTP draft depth

**What it is.**  The `draft-mtp-adaptive` speculator: a controller that sets the MTP draft depth from the
observed acceptance, instead of a fixed `--spec-draft-n-max`.  The tuned bucketed controller is the
shipped one (`delta = n_accepted - depth`, `climb_budget(d) = 20 + 6*(d-1)`,
`drop_pressure(d) = max(60, 10*d)`, cold start `max(floor, cap-3)`, `--spec-draft-n-start N`).

**Contents.**  `common/speculative-adaptive.h` + `.cpp` and the CLI plumbing
(`--spec-type draft-mtp-adaptive`, `--spec-draft-n-start`); the draft-depth clamp raised from 7 to 15
(`LLAMA_SPEC_DRAFT_N_MAX_CLAMP=0` escapes it; purity is promised only to 7 — see
`GREEDY-PURITY.md` §11); an opt-in MTP prompt-tail ingest and a last-row prompt copy (r52); the
target-side half of that tail (r118, PR #206): `llama_set_embeddings_nextn_from()` in `src/llama-ext.h`
plus a skip in `llama_context::decode` of the nextn readback and the end-of-ubatch readback wait for a
prompt ubatch that lies entirely below the installed tail (the `embd_batch_idxs` bookkeeping is still
appended, so `output_reorder()`'s nextn permutation stays aligned with the dense unmasked host rows);
a `--fit` SIGSEGV fix with `draft-mtp-adaptive` (issue #38); `tests/test-speculative-adaptive.cpp`,
`tests/test-spec-type-exclusion.cpp` and `tests/test-recurrent-state-depth.cpp`; and the **embeddings-layer-input
preset API**
(`llama_model_set_embeddings_layer_inp_preset`) that the draft setup calls before the target context
reserves its compute buffers (r94 moved it here, the block that calls it).

**Knobs.**  `--spec-draft-n-max`, `--spec-draft-n-start`, `--spec-draft-p-min`,
`LLAMA_SPEC_DRAFT_N_MAX_CLAMP`, `LLAMA_MTP_INGEST_TAIL`, `LLAMA_MTP_TAIL_READBACK` (r118: kill-switch
for the readback skip, on by default; `0` restores the pre-r118 behaviour with the tail still set),
`LLAMA_MTP_DRAFT_OP_OFFLOAD`, `LLAMA_SPEC_ALIGN` (r153: verify-batch alignment, on),
`LLAMA_SPEC_ALIGN_WIDTH_BAND` (r185: the verify width the aligned depth is bounded by on a band-0 config,
default 16, `0` = off), `LLAMA_MTP_DEV_ROWS` (r294: opt-in, default **off**).

**`draft-mtp` and `draft-mtp-adaptive` together are REJECTED (r342, issue #348).**  Both are one
implementation class (`common_speculative_impl_draft_mtp`) over ONE `ctx_dft`, so enabling both builds two
impls that each run `process()` on every batch and advance the same draft context twice; `common_speculative_init`
throws instead.  That check shipped with this block and was **lost in the r328 re-base** (it lived inside a hunk
the re-expression no longer carried; it is not a file, a `#define`, an env var or an option, so the file-set
reconciliation could not see it, and a build cannot see a missing `throw`), so `--spec-type
draft-mtp,draft-mtp-adaptive` silently built the pair for twelve releases.  Restored at the same place in the same
form as the neighbouring DFlash-family rule, and pinned by `tests/test-spec-type-exclusion.cpp` -- the instrument
that would have failed: it asserts the pair throws, each type alone does not, and the DFlash pair still throws
(no model and no draft context needed; the rejection precedes every context use).

**The target's MTP hidden rows are read back to the host (r294, GitHub issue #318).**  The r278 re-base brought
upstream `#31927` in, which keeps the target's `h_nextn` rows in a device buffer (`llama_set_embeddings_nextn_dev` +
`llama_set_ctx_state_src`) and lets the drafter read them in place, and because the call site is upstream's, r281
turned it on for every single-head MTP model without anybody deciding to.  A Windows/HIP user then measured it as a
**-1.3 to -1.6 % decode loss** at 63k / 69k / 101k with byte-identical text and identical draft acceptance, bisected
to exactly that arm (issue #318).  Here it is **neutral** (two prompt depths, one and three interleaved reps: 47.9 /
48.0 / 47.9 t/s device rows vs 47.9 / 47.9 / 48.0 host rows at 61.5k tokens, 49.2 vs 49.2 on a 5.2k prompt with
`-n 512`), so the delivery now ships upstream's **pre-`#31927` host readback** and keeps the device path behind
`LLAMA_MTP_DEV_ROWS=1`.  A rewrite that keeps the drafter's carry row on the device and orders the drafter with a
stream wait (the reporter's own suggestion) was implemented and measured at **-0.5 %** here, so it was not taken; it
is preserved with its numbers in `archive/work/mtp-dev-rows/`.  Gate: `scripts/gate-mtp-dev-rows.sh` (the default arm
must not even allocate the `h_nextn` buffer; both arms must produce the same text and the same acceptance counts).

**The drafter's cache is realigned with the batch it ingests (r218, issue #272).**  The `LLAMA_MTP_INGEST_TAIL`
skip is only exact while the draft's cache stays contiguous with the rows it ingests: the batch check wants the
first ingested position to be the cache's `seq_pos_max + 1`, and a **partially reused** prompt breaks that (the
slot keeps a prefix from an earlier task, so a turn that adds more than the tail's length leaves the draft's rows
ending below its first ingested row).  A strict (non-M-RoPE) target then answers the request with
`inconsistent sequence positions` -> `HTTP 500`, exactly the failure issue #272 reported on the DFlash/DSpark
side.  `process()` now calls the shared `spec_draft_align_cache()` (`common/speculative.cpp`, added here and
reused by block 12's DFlash/DSpark drafter): a stale prefix is dropped - every row of it is older than the
window of the prompt's end, so no later row can attend to it, and the batch that would have carried those
positions is gone - and the draft starts a fresh run at the first ingested row, exactly as it does for a
first-ever prompt.  A draft found AHEAD of the target is trimmed unconditionally (both batch-check branches
reject that), and a `gemma4`-style cache shared with the target is never touched.  No new knob: the realign is a
no-op unless the cache would otherwise be invalid.  **Not reached by any model held here** - every MTP-head model
on this box is M-RoPE (a forward jump is legal there), so the arm is documented, not measured; the DFlash/DSpark
half is gated end to end by `scripts/gate-spec-reuse-window.sh`.

**The verify batch is aligned across the sequences of one step (r153, issue #234).**
`llama_memory_hybrid::init_batch()` splits a decode with `llama_batch_allocr::split_equal()`, which takes one
token per sequence set per round and **stops when the shortest set runs out**, so two slots verifying different
draft lengths put the longer one's tail into a SECOND ubatch and the target runs a full extra pass for that
step.  A fixed `--spec-draft-n-max` never produced a difference (every slot drafts `n_max`), which is why this
survived; the adaptive controller's **per-sequence** depth makes it the normal case on a multi-slot server.
`draft-mtp-adaptive` gives every drafting sequence the deepest cap in the same `draft()` call, bounded by the
smallest **hard** cap in the call (`--spec-draft-n-max`, the MTP layer cap and the caller's per-slot
`n_draft_max`) and by the expert cache's band, so no sequence is ever asked for more than it would draft when it
runs alone.  The alignment lives **inside that drafter** and never touches another implementation's draft: r153
also shipped a generic cut of the finished drafts to the shortest, and measured on the n-gram-first chain it is a
loss (it truncates the other drafter's good draft: 65.6 -> 61.7 t/s, -6 %), so r154 removed it and a chain of
different drafters is inert again (64.6 vs 64.4 t/s, identical draft counts).  Measured (27B UD-Q4_K_XL, greedy `-n 400`, concurrent `recall` + `reasoning`): pair
aggregate **104.8-108.3 -> 140.1-140.6 t/s at 2 GPU (+30..34 %)**, **86.5-87.0 -> 133.1-133.7 at 3 GPU
(+54 %)**, 35B-A3B `-ncmoe 40` **116.2 -> 149.0 (+28 %)**; split decode steps 58 -> 0 at each; equal-length arm
-0.4..-2.1 %; single-sequence text byte-identical.  The low-acceptance slot of a mixed pair verifies at its
neighbour's width, which is a new numerics reference for that config rather than a defect: each config is
deterministic run to run -- a **single-slot** statement: a two-slot aligned pair is not reliably stable across
runs, because the alignment couples the slots (`GREEDY-PURITY.md` §63) -- and `LLAMA_SPEC_ALIGN=0` vs `=1` differ
just as `--spec-draft-n-max 4` vs `5` do.  **A slot that cannot draft at all** (its last token, or a full
context) still splits that one step, deliberately: that ubatch carries the neighbour's genuine draft rows, and
both alternatives measured neutral (`TODO.md` #111, analysed and declined).  Record:
`archive/work/spec-align-234/`.

**The aligned depth is bounded by a verify WIDTH where there is no arena (r185, `LLAMA_SPEC_ALIGN_WIDTH_BAND`).**
r153's bound was the expert-cache band (`band / n_drafting - 1` rows per sequence), and r176 made `band` answer
only for a config with host-resident experts -- so on a band-0 config (all-in-VRAM, `-sm layer`, a model with no
routed expert) a multi-slot draft was **unbounded**: four slots at `--spec-draft-n-max 7` present ~28-32 rows and
the batch leaves the decode kernels' small-batch families (MMVQ/MMVF -> MMQ, an FA family switch above 8 rows).
The bound is now `width / n_drafting - 1`, `width` being the arena band when one is active (unchanged) and
`LLAMA_SPEC_ALIGN_WIDTH_BAND` (default **16**, `0`/`1` = off) otherwise.  **16 and not 8:** at the two widths the
fixed-depth arms measure 16 rows AHEAD on 3 of 4 shapes (35B-A3B 3 GPU 432.7 vs 389.8 t/s, 2 GPU 387.2 vs
359.6; dense 27B 3 GPU 240.1 vs 211.2; qwen4exp Flash-Next GSQ-IQ3_XXS 2 GPU + a resident PLE table is the
exception, 204.6 vs 220.8), which is why PR #169's "above ~8 rows each extra draft token costs more than it
gains" is not the rule: the *unbounded* width was the defect.  Measured with 4 concurrent 300-token greedy
requests on one binary, band on vs off: **35B-A3B 3 GPU 330.8 -> 434.7 t/s (+31.4 %)**, qwen4exp 2 GPU + PLE
**175.5 -> 208.9 (+19.0 %)**, dense 27B 3 GPU **218.5 -> 249.6 (+14.2 %)**, a fixed `draft-mtp n_max 7` arm
310.9 -> 362.8 (+16.7 %); 3 slots +16.9 %; **1 and 2 slots inert** (16 / 2 - 1 = 7 = the default `n_max`, and the
2-slot text stays byte-identical), so every single-sequence gate is untouched.  A host-expert config keeps the
arena band (`width band 16` is what the log prints there too, so the path is unchanged).  Gate:
`scripts/gate-spec-width-band.sh`; record: `benchmarks/2026-10-31-multislot-verify-width.md`.

**The draft's KV cache type follows the main `-ctk` / `-ctv` (r125, issue #216).**  Upstream gives the
speculative draft context its own KV type pair (`--spec-draft-type-k` / `-ctvd`, defaulting to **f16**)
and applies it unconditionally, so `-ctk q4_0 -ctv q4_0` still built the draft context an f16 cache.
For an MTP draft that is invisible waste: it is the *same* model, its context only carries the nextn
layer, and at `-c 131072` on a dense 27B the single draft layer held **512 MiB** of f16 KV against
**144 MiB** at q4_0.  `common_base_params_to_speculative()` (`common/speculative.cpp`) now takes the
main model's type unless the draft's own type was set explicitly, so lowering the main KV type for VRAM
takes the draft with it; `-ctkd` / `-ctvd` (and `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K` / `_V`) still pin
the draft to whatever is asked for, f16 included (the parser records the explicit set in
`common_params_speculative_draft::cache_type_k_set` / `_v_set`).  The change cannot alter a generated
token: the draft only proposes and the target verifies, and the same-seed greedy text is byte-identical
between the two draft KV types (and to plain decode) on the dense 27B, on all four protocol-A axes.
Decode is unchanged within noise where the delivery is tuned: three alternating reps per arm gave
56.4-56.6 (f16) vs 56.4-56.5 t/s (q4_0) at `-c 8192 -n 400`, and 80.8-80.9 vs 80.6-80.7 t/s at
`-c 102400 -n 3000` (protocol A scale), with `ROCBLAS_USE_HIPBLASLT=0`; the MoE arm is 190.4 vs 190.8 t/s.
The quantized draft cache simply takes the native quantized-KV FA arm (block 05) instead of the f16 one.
A **fast small model under `-sm tensor`** does pay for it: 4B Q8_0, 3 GPU tensor, `-ctk q8_0 -ctv q8_0`,
MTP n3 = 237.7/236.1/240.0 t/s (f16 draft KV) vs 232.0/237.2/233.7 (q8_0 draft KV), **1.5-3 % (mean ~2 %)**,
with identical text.  It is not kernel work -- a rocprofv3 trace of both arms is identical (-0.04 %) --
but graph composition: a quantized KV row needs an F32 `src0` for `SET_ROWS`, so ~4 `MUL_MAT` node
evaluations replace 1 `SET_ROWS` per draft KV write, which is per-step host time.  1 GPU and `-sm layer`
are neutral, and `-ctkd f16 -ctvd f16` restores the f16 draft there.  A `-ctk`
left at f16 changes nothing.  Measured with `llama-cli -c 8192 -ub 1024` and with
the draft KV size read back from the loader (`llama_kv_cache: size = ... 1 layers ... K (q4_0)`) on both
the dense 27B and the 35B-A3B host-expert arm.

**Tail-readback purity (r118).**  Skipping the readback cannot change what the draft reads: an ingested row `p` reads `h(p - 1)`, and any ubatch holding a row at `pos >= ingest_from - 1` is never skipped, so that source row is always fresh.  A batch is skipped only when every row is below `ingest_from - 1`, which is why the threshold is `ingest_from - 1` and not `ingest_from`.  Vision rows are always read (M-RoPE jumps the text position after an image).  With the tail unset every threshold is `0`, so the skip cannot trigger and no existing path changes.  The gain has two halves: the MTP hook's early return, which stops `llama_get_embeddings_nextn()`'s `ctx->synchronize()` from draining both backends after every prompt ubatch (about +0.6 %), and the target's nextn readback skip (about +0.1 %); `LLAMA_MTP_TAIL_READBACK=0` disables both.  Verified: identical greedy text and identical draft counts (177/364, acc/pos 0.754/0.426/0.270) after a 31.5k prompt in every arm, prefill-logit gate mean KLD 0.000000 / same-top-p 100.000 %, and prefill 1488.6 -> 1509.8 t/s (+1.4 %, 95 % CI +0.9..+1.9) on 2x R9700.  Records: `archive/work/mtp-tail-readback/`,
`benchmarks/2026-10-23-pr206-mtp-tail-readback-promotion.md`.

**Gate.**  Judge any controller change on the four axes (reasoning / prose / code / recall) **and** the
phase-switching prompt (`prompts/code-reasoning-mixed.txt`), at `-n 3000` (`-n 2000` floor),
`--reasoning on` for R and `off` for P/C/K.  Short runs are a correctness smoke test only
(`benchmarks/mtp-adaptive-methodology.md` rule 0).  Records:
`benchmarks/2026-09-15-adaptive-mtp-tuning.md`, `archive/work/adaptive-mtp-ceiling-scaling/`.

---

## Block 03 — chunked gated-delta-net prefill + the recurrent rollback tracker

**What it is.**  The fused chunked GDN prefill kernel (bf16/WMMA), shipped as **two arch-segregated
files**: the RDNA4 kernel (`gated_delta_net_chunked_bf16.cu`) and a first-gen-WMMA port for gfx11
(`gated_delta_net_chunked_bf16_gfx11.cu`), selected at runtime by device `cc`, with no-op stubs so the
host launchers link on either pass.  Plus the per-sequence rollback tracker, which is what makes a
speculative rewind into a prefill safe.

**Contents.**

* Chunked prefill threshold is the **snapshot set only**: `max(K > 16 ? K : 16)` (r282, issue #309).  It used to
  be floored at `n_rs_batch = common_speculative_n_max() + 1`, which follows the DRAFTLESS n-gram width too,
  so `--spec-ngram-mod-n-max`'s default 64 moved the prefill tail to 65 and the model's own greedy text
  depended on whether `ngram-mod` was in `--spec-type`.  `n_rs_batch` stays the `seq_rm` guard and the
  slab's verify-band width, and is reported in the chunked-prefill census; it is not a selection input.
* **Rollback snapshots**: only the sequential kernel writes the `K = n_rs_seq + 1` snapshot planes, and a
  whole-batch rollback also needs a pre-batch plane (copied into slot `n_tokens` when
  `0 < n_tokens < K`).
* `prepare()` folds in **every** ubatch of a prepare list (r91) — recording only `ubatches.back()` made a
  sequence that ran in a non-final ubatch keep an earlier prefill chunk as its "last batch", which is what
  the issue-#131 warning was reporting.
* `LLAMA_RS_ROLLBACK_DEBUG` (`RSPREP`/`RSROLL`) is the instrument that proved both.
* **A cell that `find_slot` moves keeps its rollback snapshot planes** (r195, contributor PR #261).
  `build_rs` relocates the "extra states" — the cells inside `[head, head + n_rs)` that no sequence of
  this ubatch uses — and used to copy **plane 0 only**, so from 3 cells on a moved cell's planes
  `1..n_rs_seq` stayed at the old index, where the cells that took their place overwrite them.  That
  sequence's next rollback then read another sequence's snapshot (or zeroed rows): silent wrong text on a
  multi-slot server, no log line.  `build_rs` now also copies planes `1..n_rs_seq` of the extra states
  through the new input `s_copy_extra`, gathered **before** this ubatch writes its snapshots (node order
  is the only ordering guarantee), with the source ids from `s_src()` rather than `s_copy()` because
  `s_copy()` consumes the sequence's pending rollback index.  Where `n_rs == n_seqs` (every
  single-sequence batch and a 2-cell cache) the graph does not change.  The defect is upstream's, so the
  same change is an upstream candidate (`upstream/recurrent-moved-cell-snapshots/`).

**Knobs.**  `GGML_CUDA_GDN_CHUNKED=0` forces the sequential kernel (bit-identical, slow),
`GGML_CUDA_GDN_CHUNKED_BF16=0` forces the F32 chunked path, `LLAMA_RS_ROLLBACK_DEBUG` (diagnostic),
`GDN_DBG_*` (kernel-debug only).  The sequential-tail knob (`GGML_CUDA_GDN_TAIL`) is read by block 10's
copy of the launch site.

**Purity.**  The pure `none == draft-mtp` range is `n_max <= 7`; `n_rs_batch` is derived from the widest
enabled speculator (`common_speculative_n_max() + 1`, every draft *and* ngram type), so a verify batch can
never take the chunked path (`GREEDY-PURITY.md` §27).  The BF16 chunked path was the issue-#113 prefill-logit
regression: **run `scripts/gate-prefill-logits.sh` on any change here.**

**Provenance / licence.**  Both kernel files are **ports of libr4d kernels** — their own headers say so: the
RDNA4 file from `r4d_gdn_kkt_solve_k128_c64` and `r4d_gdn_chunk_scan_k128_v128_c64`, with the WMMA fragment
helpers of `r4d_gdn_wmma.h`; the gfx11 file is the same two kernels re-validated on the first-gen fragment
layouts.  libr4d now ships inside [radiance](https://codeberg.org/StillDeadcode/radiance) under
**Apache-2.0**, so those parts are Apache-2.0 and the rest of the delivery stays MIT.  radiance's `LICENSE`
and `NOTICE` are reproduced unchanged in the delivery repo's `third_party/radiance/` (pinned at radiance
`04247d1125`), and the repo-root `NOTICE` states the scope — Apache-2.0 §4(d) requires the NOTICE to travel
with a redistribution of the applied tree.  Do not "clean up" those two files' provenance comments: they are
the attribution.  Block 01's all-reduce only **cites** radiance's fence discipline (an idea, not copied
code) and needs no licence file.

**Gates.**  `test-backend-ops -o GATED_DELTA_NET`, `test-recurrent-state-depth` (**Phase C since r195**
is the moved-cell gate: 15/15 arms differ by 2.94-9.64 logits before the fold and by 0 after, on one GPU
and with `-sm tensor` on three), `test-recurrent-state-rollback` (compare the per-arm FAIL/PASS *set*,
never the count — it is per box, and a pre-r195 baseline has 15 extra Phase-C FAIL lines).

**This is the only chunked GDN kernel the delivery dispatches (r127, gfx1151 A/B).**  Upstream's
`gated_delta_net_mma` kernel (in the re-base window, `62df1815b`) is *eligible* on RDNA3.5 at
`n_tokens >= 2048` — qwen35's GDN layers have `H_k = ssm.group_count = 16`, which satisfies its
`H_k == 16` / `H in {16,32,48,64}` gate — but our chunked branch returns first, so it only runs where
our path stands down (`kda`, `S_v` outside `{16,32,64,128}`, or `GGML_CUDA_GDN_CHUNKED=0`).  Measured on
gfx1151 (halo, r127 chain, qwen35 4B Q8_0, pp2048, interleaved): **ours 3232 t/s vs upstream's MMA
3131 t/s (+3.2 %)**; prefill-logit A/B (qwen35 9B Q8_0, ctx512 x 40) **mean KLD 0.000074 / same-top-p
99.637 %**.  Keep exactly one chunked kernel per device class: do not add a second.

---

## Block 04 — BF16 KV cache + native-BF16 flash attention

**What it is.**  Makes bf16 a first-class K/V cache type with a **native** FA path instead of an F16
conversion, and fixes the gfx11 masked-V signed-zero leak that a bf16 cache exposes.

**Contents.**  `V_DOT2_F32_BF16_AVAILABLE` for the RDNA3/3.5/4 targets (`common.cuh`); native-BF16 tile
instantiations for every head size plus a BF16→F16 converting load for the F16-math fallback
(`fattn-tile.cuh`); the tile case-type chooser and `launch_fattn`'s `need_f16_K/V` decision
(`fattn-tile.cu`, `fattn.cu`); the gfx11 signed-zero masked-V guard in `fattn-mma-f16.cuh` (a fully masked
KV row fed its `x + (-0.0)` products to the WMMA and leaked stale/freed content); `rope.cu` bf16 support;
`-Wshadow`/warning cleanup; the `FLASH_ATTN_EXT` head-size matrix in `tests/test-backend-ops.cpp`.

**Knobs.**  None — bf16 is a cache type (`-ctk bf16 -ctv bf16`).  The staging/native *policy* switch
(`GGML_CUDA_FA_KV_NATIVE`) is block 05's.

**Purity.**  `-ctk`/`-ctv` must **match**: mixed K/V types are hard-rejected at context creation (every
mixed pair measured 1.7-3.6x slower and never smaller).

---

## Block 05 — the FA band, native quantized K-V, the derived kq mask

**What it is.**  The RDNA flash-attention work: a family of band kernels that serve the whole
decode/verify band with one reduction order, native (non-staging) reads of quantized K/V, and the derived
kq mask that removes the packed `n_kv × n_q` F16 mask from both compute and host memory.  287 files —
almost all of them `template-instances/*.cu`.

**Contents.**

* **The padded GQA-6 tile fold, DEFAULT ON (r376, contributor PR #362, `@kapojko`; kill switch
  `GGML_HIP_FA_TILE_GQA6_FOLD=0`, gate 50 `scripts/gate-gqa6-fold.sh`).**  For head 256/256, a GQA ratio of 6, a
  symmetric NATIVE q8_0 K/V pair and a query width of 1..8 on `RDNA3_0`, the launcher's `ncols2 = 2` needs three
  logical K/V traversals per query row; the fold pins **`ncols1 1, ncols2 8`** and places all six real query heads
  in ONE padded eight-column block — one traversal.  Columns 6/7 get zero Q and are never stored, and a
  padding-only warp still joins the cooperative K/V loads and barriers (it only skips KQ/softmax/VKQ).  It is a
  **self-contained kernel copy** (`fattn-tile-gqa6-fold.cuh` + one generated TU in `template-instances/`, driven by
  `generate_cu_files.py`) rather than a template parameter on `flash_attn_tile`: the runtime-branch form compiled
  the fold into every instantiation and moved their register allocation, which on gfx1201 moved the occupancy the
  decode/verify KV split is derived from (VGPR 140 -> 94, mean KLD 0.000391 / same-top-p 98.97 %, tile 1.4-5.7 %
  slower with the fold **unreachable**).  The only shared change is `launch_fattn`'s `force_split` template
  parameter, compiled out unless the fold's launcher sets it (it pins P to what the UNFOLDED `ncols2 = 2` kernel
  reaches for the shape).  The dispatch tests the **operands** (`K->type == V->type == Q8_0`), so the optional
  `0101` mixed pair can never take a kernel that has one K/V type.  Value (gfx1100, 27B IQ3_S, q8_0 K/V, tg64):
  **+0.5 / +0.9 / +2.6 / +4.3 / +5.7 % at d2048/8192/32768/65536/98304**, and the kill-switch arm is inert against
  the previous release (decode-width `--kv q8_0 --ub 1` mean KLD 0.000000 / 100.000 %, raw log-prob files
  byte-identical).  NOT bit-identical by construction (the reduction grouping differs from the unfolded kernel, so
  a near-tie can move) — measured identical at that u16 resolution and in every text cell on gfx1100 and gfx1201.
  **It is a copy: re-sync it whenever `flash_attn_tile`/`flash_attn_tile_iter` change** (`INVARIANTS.md` r376).
  On RDNA4 the arch gate refuses it (no census even with the env set, text and `tg64` unmoved).

* **Prefill attention under a tensor split pads no GQA lane, and RDNA3_0's head-256 prefill streams Q from LDS
  (r372, GitHub issue #381; the RDNA3 half is upstream PR ggml-org/llama.cpp#31746 by `@ravel7524`).**  Two
  independent fixes to head-256 prefill attention, each useless alone on the reporter's mixed
  RX 9070 + RX 7900 GRE pair because the faster card waited for the slower one after every layer.
  (1) **RDNA4 keeps the stock AMD `ncols2` rule when the GQA group divides.**  The split-aware rule (r285) is
  blind to the GQA ratio: with `gqa_ratio` 6 it picks `ncols2 = 8` and **pads the group of 6 to 8**, so a
  quarter of the prefill KQ/VKQ work is padding (at `-ub 1024`, 256 blocks of 64 columns per launch instead of
  192).  The stock AMD rule divides the group (`ncols2 = 2`) and pads nothing.  PP4096 on this 27B head-256
  GQA-6 model: 2 x R9700 `-sm tensor` q8_0 **+1.1 / +5.7 / +7.0 %** at depth 0 / 32768 / 81920, 3 x R9700 f16
  (the split-aware rule's own tuning configuration) **+1.7 / +6.2 / +6.6 %**, and **+9.0 %** at the r285
  `pp150000` point itself (1086.5 vs 996.7 t/s) — the September measurement that introduced the rule is now
  inverted, so the rule is kept only as the A/B arm.  Neutral where the group already divides (4B head-256
  gqa 4, 35B-A3B head-128 gqa 4, Gemma4-31B head-512 gqa 2), neutral for decode (the band owns it), and inert
  on a single device (no tensor-parallel hint, so the switch is never consulted).
  (2) **RDNA3_0 (gfx1100/gfx1101/gfx1102) head 256 with 2-4 Q heads per KV head** takes upstream #31746: Q
  streamed from shared memory, one K batch and one V batch per iteration, and a `__builtin_amdgcn_sched_barrier`
  after each WMMA (otherwise the compiler hoists the next batch's operand loads and the kernel spills — 720
  VGPRs / 1312 B scratch, the call 10.16 ms; with Q in LDS, 30 / 128 B and 6.98 ms).  RDNA3_5 keeps its own
  Strix Halo row: it was tuned separately and the PR does not measure it.  gfx1100 (RX 7900 XTX, 27B Q4_K_M,
  q8_0 KV, ABBA): **neutral at depth 0, +6.3 % at 32768, +11.3 % at 81920**; `FLASH_ATTN_EXT` `hsk=256`
  906/906.  Both halves are purity-checked with the instrument that fits: the RDNA4 switch moves the Q-row
  blocking and (through `ntiles_x` → `blocks_per_wave` → `pick_parallel_blocks`) the number of partial KV
  blocks, so its prefill-logit point reads **0.000542 / 98.81 %** (q8_0) and **0.000529 / 98.92 %** (f16)
  against a same-kernel `-ub 256` control of **0.000581 / 98.83 %** and **0.000580 / 98.86 %** on the spot —
  the model's ordinary summation-order sensitivity — with same-seed greedy text identical on both KV types;
  the RDNA3_0 row reads **0.000051 / 99.71 %** on gfx1100 against a **0.005210 / 95.9 %** same-kernel control
  (100x tighter), which moves that box's f16 greedy text at a 1818-token prompt (a near-tie inside 5e-5, not
  a different arithmetic).  Kill switch: `GGML_CUDA_FA_RDNA4_GQA_STOCK=0` (`DIAGNOSTIC.md` §33).

* **The RDNA2 caps are LIFTED (r334, contributor PR #338).**  `launch_fattn_tile_switch_ncols1()`'s four
  `cols_per_block` caps (D=512 <= 8, D=128 <= 8, D=576 <= 16, D=256 MHA <= 8) and
  `switch_ncols2()`'s `rdna_cap_ncols2` (D=128 <= 2) were r76 workarounds for wide-column kernels whose
  occupancy query returned 0 on gfx1030, aborting at `launch_fattn`'s `GGML_ASSERT(max_blocks_per_sm > 0)`.
  `launch_fattn` now computes the RDNA2 occupancy from the kernel's VGPRs and LDS against a WGP itself, and
  only replaces HIP's figure when its own is larger, so the assert is unreachable on RDNA2 and the caps were
  pure loss: RDNA2 took 8-column prefill tiles where every other arch took 32/64, and a GQA-8 D=128 decode
  re-read the KV cache 4x.  Deleted outright (not kept as `false` constants) — they were `false` on every
  non-RDNA2 arch anyway, so the deletion cannot change any other arch's selection.  Contributor, gfx1030:
  D=128 f16 prefill 1.88x, D=512 f16 2.15x, D=576 f16 1.33x, D=128 f16 decode 1.21x, `FLASH_ATTN_EXT`
  7405/7405 with the caps gone and no FA case below 0.95x.  **The residual risk is the abort the caps were
  there for**: the manual RDNA2 figure is `0` for a kernel so wide that `4 * waves_per_simd <
  waves_per_block`, in which case the assert still fires — the contributor's full FA suite is the only
  evidence, and there is no RDNA2 device in the maintainer's fleet.

* **The decode/verify KV split is a RUN CONSTANT, not a function of the padded KV extent (r319, GitHub issue
  #330).**  The **tile** launcher's `parallel_blocks` (`gridDim.y`) is the reduction's association: block b owns
  KV iterations b, b+P, b+2P, … and `flash_attn_combine_results` adds the P partials in block order.  It was chosen
  by an efficiency search over `ntiles_KV = ceil(K->ne[1] / nbatch_fa)`, and `K->ne[1]` is the KV cache's
  **padded used extent** (`GGML_PAD(used, 256)`, computed *after* the batch is applied), so a W-row verify batch at
  position p sees `pad(p+W)` against the plain decode's `pad(p+1)`.  At a 256-cell multiple the two took different
  splits (measured 3 GPU `-sm tensor`, 27B Q8_0: `nkv` 5632 → `ntiles_KV` 176, old P 175, new 176), which put
  iteration 175 into block 0 and moved the logits by up to **0.232868** — a greedy near-tie flipped, so
  `--spec-type none` and `--spec-type draft-mtp` emitted different text (the q8_0 prose pair
  `120c74935967` / `c1f9d0b3f5b6` and the bf16 reasoning pair `7dca501eeb0e` / `759c1a4515c6`).  For
  `Q->ne[1] <= 8` the split is now `min(P_const, ntiles_KV)` with `P_const` = the search's one-full-wave value
  (`nsm * max_blocks_per_sm`): deep KV appends only fully-masked no-ops and combines in one fixed order, shallow KV
  is one iteration per block (ascending), and the `ntiles_KV = P_const` crossing is exact.  Only the 3-device tensor
  layout's text moves (in A the plain arm onto the draft's text, in B both arms; 4B 1 GPU `be6407e421c8`, 27B
  2 GPU tensor `b1c84ba23a2c` and 27B 3 GPU `-sm layer` `f59aa0be6536` are unchanged) and decode is flat at
  every depth to 131k.  `GGML_CUDA_FA_SPLIT_CONST=0` restores
  the old search (A/B and the gate's negative control).  Gate: `MANIFESTS.md` gate 36
  (`scripts/gate-spec-purity.sh`) — `benchmarks/2026-11-19-fa-split-boundary-purity.md`, `INVARIANTS.md` r319,
  `GREEDY-PURITY.md` 99, `ENVIRONMENT.md` 8.
* **The band's fixup period `P` is "enough blocks to fill the machine", not one constant (r322, issue #333).**
  `ggml_cuda_fattn_band_wmma_split()` takes the number of **output tiles this device's slice gets**
  (`ntiles_z_gqa x K/V heads x Q streams`) and the launcher's block width, and returns
  `max(nsm/2, ceil(nsm * blocks_per_sm / tiles))` with `blocks_per_sm = max(1, 16 / nwarps)`: ~16 warps in
  flight per SM, i.e. 2 blocks/SM for the 256-dim row (8 warps) and 4 for the 128-dim one (4 warps).  `nsm/2`
  stays the floor, so a device with 4 or more tiles keeps r316's value exactly and the change can only *raise*
  `P`.  The reason is structural: the band's grid is `tiles x P`, and a **tensor split cuts `K->ne[2]`**, so
  adding devices lowers `tiles` — 2 K/V heads (qwen4exp, GQA 12) are 4 tiles on one GPU but **2 on two**, and
  4 K/V heads (27B, GQA 6) are 2/1/1 on three.  At 2 tiles r316's `P` 16 launches 32 blocks on 32 SMs (one block
  per SM out of a 3-block limit) and at 1 tile it idles half the SMs, so the op measures **5-26 % slower** there
  and the reporter's 2-device qwen4exp decode lost 4-9 %.  `P` is still numeric order and still width- and
  extent-independent (the tile count is constant for `n_q` 1..8, so a decode and its own verify reduce
  identically): the width probe is `PASS` worst maxdiff 0 on q8_0 and bf16 and `plain == draft-mtp` holds on
  both the 3-device 27B split (`P` 32/64/64) and the 2-device qwen4exp one.  Measured: the default now lands on
  the per-tile-count optimum at 1/2/4/8/16 tiles, 2-device qwen4exp plain decode **+2.8 % / +5.4 %** at 65k /
  105k (server `draft-mtp n3` +7.5 % / +10.2 %), and the 3-device 27B arm flat (plain +0.4 %, 31.5 ms/step both
  with a draft).  Gate: `MANIFESTS.md` gate 36 (`scripts/gate-spec-purity.sh`, the band's own P is its
  summation order) plus `test-backend-ops -o FLASH_ATTN_EXT` with the band forced on.  Record:
  `benchmarks/2026-11-19-band-split-blocks-per-sm.md`, `INVARIANTS.md` r322, `GREEDY-PURITY.md` 98,
  `ENVIRONMENT.md` 8.
* **The band's fixup period `P` is one constant, `nsm/2`, for every K/V type (r316, `TODO` #346).**
  `ggml_cuda_fattn_band_wmma_split()` returns `max(2, nsm/2)` (`P` 16 on gfx1201, `nsm` 32) instead of `nsm` for
  the native-quantized types and `nsm/2` for f16/bf16; `ggml_cuda_fattn_band_wmma_two_byte()` and the launcher's
  `P` fallback are gone (`GGML_HIP_FA_BAND_WMMA_SPLIT` still overrides, and the helper is now the only source of
  the value).  `P` is numeric order — it moves the text of every banded model on both head classes and every
  native K/V type — and its optimum is *width* dependent (decode width 16, verify widths 8, medians of 3 on
  q8_0), so one constant is necessarily a compromise; the old quantized default measured **5-14 % slower** at
  every shape the band actually runs (kv 16384-102400, both widths) and end to end it costs the attention-bound
  arm **~4.5 % per step** (27B `draft-mtp n7`: +5.8 % and +17.1 % token rate on a 10.5K and a 20.5K prompt, the
  rest of the larger number being the acceptance re-roll a numeric-order change carries), while plain decode and
  the 128-dim class are noise.  `P` 8 was measured and rejected on every end-to-end arm.  Both band gates'
  boundaries were re-checked against the new value and are unchanged.  Gate: `MANIFESTS.md` gate 05 (r316 row) —
  `benchmarks/2026-11-18-band-fixup-period.md`, `INVARIANTS.md` r316, `GREEDY-PURITY.md` 98,
  `ENVIRONMENT.md` 8.
* **The tile loader's padded-head clamp is constant-folded for an unpadded head (r281, issue #311).**
  `flash_attn_ext_f16_load_tile_impl`'s K/V bounds carry upstream #30285's `min(k0_stop, DKQ/2)` (and the twin
  `min(i0_stop, DV)`) so a padded head (40/72, `DKQp > DKQ`) loads only its real head size.  For an unpadded head
  the clamp cannot bind, but as a bare `min()` against a constant it is **not** free: it changes the optimizer's
  handling of the tile-load loop and costs the RDNA4 head-256 prefill instance **12.4 %** of its kernel time
  (4543.7 -> 5108.2 ms, 992 dispatches, `pp512 @ d30720`) with identical launch geometry, resources, text, PPL and
  acceptance.  Both bounds are now spelled `DKQp == DKQ ? k0_stop - k0_start : min(k0_stop, DKQ/2) - k0_start`
  (the padded arm is upstream's expression verbatim), which puts the instance ISA back on r250's exact counts.
  Gate: `FLASH_ATTN_EXT` (the padded instances are the reason the clamp exists), the prefill-logit pair, and a
  `rocprofv3` census of the prefill instantiation -- `benchmarks/2026-11-14-fa-prefill-min-codegen.md`.
* **The kv_rows probe must OBSERVE its node (r308, field report on gfx1151).**  Upstream #29510's
  `ggml_flash_attn_ext_rows` ("attend to this sequence's K/V rows only") is probed only under `--kv-unified`
  (`cparams.auto_fkvr = cparams.kv_unified`), and `resolve_fused_ops()` accepts it on where the probe graph's
  node landed.  The reserve/probe context carries `n_kv = kv->get_size()` -- the whole **padded** cache extent --
  and qwen4exp's QSA decode arm is dense only while `n_kv < qsa_dense_decode_until` (**32768** on gfx1151), so at
  `-c >= 32768` the probe built the SPARSE arm, contained no rows node, and still reported `enabled`
  (`require_observed` was false).  No AMD arch had a kv_rows kernel at the time (`ggml_cuda_get_best_fattn_kernel`
  returned NONE), so every joint attention layer then ran on the CPU: `splits = 25` in the decode graph, plain decode
  **32.5 -> 11.0 t/s** and MTP `draft-mtp n3` **62-65 -> 18.7 t/s** at 15.5K depth (prefill and text unchanged;
  the verify band takes the same dense arm, and the drafter's own unified context was in the same state).  The
  descriptor now sets `require_observed` and lists every field in struct order -- the initializers here are
  positional and the `/*.field =*/` designators are comments.  gfx1100/gfx1201 decline by placement (their
  `qsa_dense_decode_until` is unbounded) and non-QSA models never reach it; both re-verified.  Gate:
  `scripts/gate-fused-probe-splits.sh` (6 arms incl. the MTP pair; `splits == 1`, the two decline mechanisms
  graded separately).  Knob: `LLAMA_KV_ROWS_DISABLE=1` is the A/B arm (upstream's).  `WORKLOG.md` 261117.007,
  `INVARIANTS.md` r308.

  **Since r358 (GitHub issue #363) the rows form RUNS ON THE GPU on AMD.**  The kv_rows branch of
  `ggml_cuda_get_best_fattn_kernel` offered the MMA kernel to NVIDIA Turing+ only, so on RDNA every joint
  attention layer of a `--kv-unified` server fell back to the CPU backend -- silent, correct, and ~3x decode loss
  (`INVARIANTS.md` r308 item 3).  It now offers it to `amd_mfma_available(cc) || amd_wmma_available(cc)` as well,
  **gated on `gqa_opt_applies`** because every AMD instance of that kernel is compiled out unless the GQA-optimised
  layout is chosen (`ncols2 >= 2`, `ncols >= 16`; the WMMA instances have no `ncols2 == 1` arm at all, so a launch
  there would set `NO_DEVICE_CODE` and leave the output untouched).  Three holes had to be closed with it, each a
  silent wrong-answer or an abort on a shape only reachable once AMD could be selected:
  * **the batch-wide packed fully-masked-group bitmap assumed `mask->ne[0] == K->ne[1]`** (fattn-common.cuh).  The
    rows form's mask is compacted to `n_kv_cols` = `kv_rows->ne[0]` while `K->ne[1]` is the padded cache extent
    (`LLAMA_KV_N_PAD_PREFILL` widens it, and another slot's cells widen it too), so the assert fired and the word
    count was for the wrong group count.  Both now follow `n_kv_cols` (a no-op without the rows form);
  * **the native K/V loaders ignored the row list** (fattn-mma-f16.cuh): the q8_0/q4_0/q4_1/q5_0/q5_1/iq4_nl and
    bf16 arms read `k_VKQ_0 + i` unless `use_sparse`, i.e. a quantized or bf16 KV cache would have attended the
    wrong cells at the <= 8-row widths.  They now take `use_indices` and read through `indices` exactly like the
    half2 loader (negative entry = padding, staged as row 0, killed by the -inf mask);
  * **the RDNA4 band and its q8_0 fetch-ahead arm have no index path** (their `process_tile` calls pass a null
    index list, and the fetch-ahead ring is addressed by row index), so `ggml_cuda_fattn_band_wmma_applies()` and
    the fetch-ahead predicate now decline the rows form -- it falls through to the ordinary stream-k MMA path,
    which is also what upstream runs with it on NVIDIA.
  Measured on gfx1201 (3 GPUs `-sm layer`, Flash-Next GSQ-IQ3_XXS, bf16 KV, `--kv-unified -c 32768 -np 2`, 5246-token
  prefill + 48 greedy tokens): every arm of `scripts/gate-fused-probe-splits.sh` reads `splits = 4` (the layout
  bound) and text **`f6f0a8fd998b`** -- the sha r311 pinned for the same-regime arms, so the GPU rows path is
  bit-identical to the validated dense form.  On 4B Q8_0 3 GPUs `-sm tensor` a slot's answer is unchanged by a
  second slot holding a 5246-token context (T(alone) == T(foreign slot resident)), and the native and staged
  read arms of a q8_0 and a bf16 cache read one text.  Gate: `scripts/gate-fused-probe-splits.sh` (updated: the
  rows form must not be PLACED ON THE CPU and `splits` stays bounded -- `enabled` itself is now the correct
  verdict, `KVROWS_EXPECT=enable|obs|place` pins the box) + `scripts/gate-prefill-logits.sh` (inert: 0.000000).
  `WORKLOG.md` r358 entry, `INVARIANTS.md` r358.

  **Since r359 (GitHub issue #365) that form is OPT-IN: `LLAMA_KV_ROWS_DISABLE=0`.**  Making the rows form run on
  the GPU exposed what it costs there, because it is the ONE attention form that only the MMA kernel reads, and the
  reporter measured it as a 17 % decode loss at 90k on a single R9700.  Measured here (gfx1201, ONE R9700,
  `--kv-unified -np 2`, `-ctk/-ctv q8_0`, 94428-token prompt, same-seed text identical in every arm -- so this is a
  form/placement decision, not a numerics one): 27B UD-Q5_K_XL `-c 131072`, one resident slot -> rows on
  pp 833.6 / tg 14.74 against rows off pp 847.1 / **tg 23.41**; the same server with a 5246-token prompt on the
  second slot (a row list 18x shorter) -> 1219.3 / 25.96 against 1223.2 / **27.23**; Flash-Next GSQ-RCO-IQ3_XXS
  (host experts, and over **2000** generated tokens: a host-expert decode is not measurable on a 32-token tail, which
  reads ~2x low while the expert arena settles) -> 1992.7 / 28.40 against 1998.0 / **39.24**, and 1689.0 / 44.65
  against 1687.1 / **48.15** on the compacted shape.  With the band disabled, i.e. inside the MMA family alone, the row list costs **~32 %** at equal
  work (per-row `use_indices` gather vs contiguous tile rows).  An 18x compaction therefore does not pay for the
  kernel-family switch.  The second half is a coupling that is invisible in a text gate: a rows graph builds
  `flash_attn_ext_rows` and no plain `flash_attn_ext` node, so the **derived kq mask probe cannot observe its op and
  the derived (materialised-mask-free) form is DISABLED** -- a rows graph then host-fills `n_kv_rows x n_tokens` f16
  of mask per ubatch where the dense graph allocates none.  That is also what made the reporter's
  `LLAMA_KV_ROWS_DISABLE=1` arm lose ~7 GiB of expert arena on Flash-Next: the switch changes the mask form, not just
  the kernel.  The switch keeps upstream's meaning on both sides of the flip (`0` = do not disable = opt in,
  unset/`1` = off), r358's three correctness fixes stay (they are what makes the opt-in arm usable), and the dense
  default is byte-identical to a pre-r358 build (`-kvu` 27B Q8_0 20 greedy tokens: `42 chars sha=bdebe52...` on 1 and
  3 GPUs, equal to an r356 build).  `scripts/gate-fused-probe-splits.sh` gained a `default` arm that pins the flip
  (no env = `K/V rows attention: dense form`, no rows claim, text == the `rows-off` control) and every arm that
  exercises the form now asks for it.  `WORKLOG.md` 261125.002, `INVARIANTS.md` r359, `DIAGNOSTIC.md` §8.
* **The other fused-op probes say HOW they verified (r311, `TODO` #345).**  r308's fix was one flag on one
  probe; the class is wider.  `llm_fused_op_probe` gained `query_supports_op`: when the probe graph does not
  CONTAIN the audited node, `resolve_fused_ops()` asks the acting DEVICE instead
  (`ggml_backend_dev_supports_op`, one query per distinct `model.dev_layer(il)`, so a Meta device's `all_of()`
  is the `-sm tensor` safety condition), and every `enabled` line for the three `DSV4 HC` probes and the top-k
  mask now carries its verdict -- either `(the probe graph contained the node and its placement was checked)` or
  `(the probe graph built no such node; ... verified by ggml_backend_dev_supports_op)`.  A bare `enabled` is the
  r308 defect and the gate rejects it.  Measured reachability (fixture ladder + the real Flash-Next GGUF, gfx1201):
  on `qwen4exp` the HC pre/comb/post ops are **prefill-only** (`HC_FUSED_MAX_TOKENS`), so the 1-token probe graph
  builds none of them, and `top-k mask` is not built by the model at all (it still arms the probe, because its
  GGUF carries `indexer_top_k = 2048`); `deepseek41`'s top-k mask is absent from ITS 1-token graph too although the
  compressed-attention path builds it at runtime -- so `require_observed` would have DISABLED working features
  (a numeric regression for `DSV4_HC_POST` under a Meta split, r309).  The Lightning Indexer probe stays INERT
  (`auto_flid = false`) because its predicate is SHAPE-dependent and every backend has a generic fallback; the
  models that read `fused_lid` gate on their own geometry.  Gate: `scripts/gate-fused-probe-splits.sh` (its fixture
  ladder is the class-wide instrument).  `WORKLOG.md` 261118.003, `INVARIANTS.md` r311.
* **The band kernels** (`fattn-rdna.cuh`): the RDNA4 head-256 GQA-6 band (the GQA group folded into
  `ncols2 = 8`, a round-robin KV split over a fixed `P`), extended to the 2-byte (f16/bf16) arm and capped
  by `GGML_HIP_FA_BAND_WMMA_GQA_MAX` (default 12) for GQA-12 models.  Since r92 the 2-byte arm uses the
  same 32-column block as the quantized arm with a `nsm/2` band split.
* **The FA chooser band rule (F1)**: a quantized K/V cache took VEC for `n_q <= 2` and TILE from `n_q = 3`;
  both VEC conditions sit inside the band, so the branch is deleted and the band is TILE
  (`GREEDY-PURITY.md` §14).
* **The RDNA4 MMA band row is prefill-free (r126, TODO #98 closed).**  `ggml_cuda_fattn_mma_get_config_rdna`
  (`fattn-mma-f16.cuh`) used to carry two RDNA4 GQA-8/head-256 band rows selected on `ncols` alone.  The
  64-column row was reached by **both** the W=5..8 verify band and every wide prefill (`ncols1 = 8,
  ncols2 = 8`), and since `nthreads`/`occupancy` feed `__launch_bounds__` the band geometry (16 warps,
  occupancy 1, `nbatch_K2/V2` 64, combine 32) was compiled into the prefill kernel instead of upstream's
  256-thread / occupancy-2 row: the FA kernel took 28.74 s vs upstream's 19.63 s for the same 980 dispatches
  at `pp512 @ d98304` (\-10 % end to end).  The 64-column band row is **deleted** (prefill falls through to
  `(256, 2, 64, 128, 128, 64, 1, true)`), which measured **+36 % at d98304, +19 % at d32768, +3 % at d0** and
  puts the delivery 20 % above upstream at depth.  The 32-column band row stays; its dispatch (`n_q <=
  32/ncols2`) can never be prefill, and the comment says so.  The W=5..8 band arm measured unchanged within
  noise (`-ncmoe 40`, 32k, q8_0 KV, n_max 7: 248.8/239.6 vs 241.2/249.7 t/s).  Gates: `FLASH_ATTN_EXT`
  6391/6391, prefill-logit PASS at the standard point, and the head-256 shape PASS in `--family-switch` mode
  against a same-kernel `-ub` control (candidate 0.005073/97.118 vs control 0.007251/96.912).
  `WORKLOG.md` 261024.007.  **RDNA4 only:** the reporter's gfx1031 card takes the RDNA2 tile kernel, so
  this row never applied to him; his depth crossover is still open as `TODO.md` #106.
* **The band's 64-column block has its own geometry and instantiation (r134, issue #224).**  The deletion
  above left query widths 5..8 on *prefill's* 8-warp row, and that row splits a tile's KV rows **2** ways
  per Q column where the 32-column block splits them **4** (`np = nwarps*cols_per_warp/ncols`).  A different
  split is a different reduction, so widths 5..8 were no longer bit-identical to widths 1..4: dense
  head-256 GQA-6 (Qwen3.8-27B UD-Q4_K_XL + DFlash2 `n_max 5`, 512 greedy tokens) differed from plain decode
  at token 325 (8K prompt) and 142 (110K), and was identical with `GGML_HIP_FA_BAND_WIDE=0`.  The row
  `fattn_mma_config(512, 1, 64, 64, 64, 32, 1, true)` is back but **band-only**, selected by a new
  compile-time `band_wide` flag threaded through the config getters, the case function and the kernel:
  prefill keeps `(256, 2, 64, 128, 128, 64, 1, true)` and its deep-prefill win, and widths 5..8 keep one
  pass over the KV cache (`nbatch_combine` 32 stays inside the 64 KiB LDS limit at 16 warps).  The band's
  64-column case + its q8_0 fetch-ahead variant are their own translation units
  (`template-instances/fattn-mma-f16-band-wide-*.cu`, emitted by `generate_cu_files.py`).  A `static_assert`
  on the two band rows (same `np`, same `nbatch_fa/K2/V2`, same `nstages_target`, same `Q_in_reg`) makes a
  repeat a build error rather than a gate failure.  Gates: `test-logits-width-probe` with **`P=4096`** (see
  block 06 — the historical `P=256` run never reached the block) on `KV=q8_0/f16/bf16` (PASS, maxdiff 0;
  the r126 geometry fails it at 0.199764), `plain == draft-dflash` at `-n 512` for `n_max` 3/5/7 x
  `KV=f16/bf16/q8_0` and at `-c 131072`, `FLASH_ATTN_EXT` 6414/6414, `pp512` 4764 t/s and
  `pp512 @ d98304` 1641 t/s (r126: 4624 / 1632, i.e. the prefill row is untouched), and the wide launch
  measured at parity with `GGML_HIP_FA_BAND_WIDE=0` end to end (75.2/74.6 vs 75.0/74.9 t/s at 8K;
  61.0/60.6 vs 60.9/60.8 at a 131072-cell FA range; 164.5/166.6 vs 166.3/164.9 on the W=8 MoE arm) and
  within +-2.5 % at the kernel level (`kv 16384`, q8_0, `n_q` 5: 163.3 vs 167.3 us; `n_q` 8: 174.0 vs
  170.0 us).  **The ratio axis is measured at 6, 8 and 12 since r166:** head-256 **GQA-8** is
  `Qwen3.6-35B-A3B` (16 q / 2 kv, `n_embd_head_k` 256) — the *exact* whole-group fold, the one ratio the
  `ncols2 = 8` tile does not have to mask — and it passes every arm of the r134 gate (maxdiff 0 on
  `KV=q8_0/f16`, `-sm layer`/`-sm tensor`, `RS=0`/`RS=from_w`, on `prompts/prose-rdna-boosts.txt` and on the
  model's own 25.8k-token corpus) plus a `rocprofv3` census that shows the 64-column **band** instantiation
  (not the prefill row) dispatching at widths 5..8.  A gemma4 model is not an arm for this axis: its SWA
  layers are head 256 at ratio 2 and its full-attention layers ratio 8 at head 512, so neither enters the
  predicate.  `GREEDY-PURITY.md` §51, `WORKLOG.md` 261025.004 / 261028.008,
  `benchmarks/2026-10-25-fa-band-width-purity.md`, `benchmarks/2026-10-28-fa-band-gqa8-arm.md`.
* **Native quantized K/V (V4/V5)**: the sub-F16 quant types (`q8_0`/`q4_0`/`q4_1`/`q5_0`/`q5_1`/`iq4_nl`)
  read the cache natively instead of a whole-cache F16 conversion per decode step — a decode-*depth* win,
  and the margin that lets a high-context MTP config load (`GREEDY-PURITY.md` §34).
* **`q4_1`/`q5_0`/`q5_1`/`iq4_nl` as FA cache types** (previously reachable only via
  `GGML_CUDA_FA_ALL_QUANTS`, which also permits mixed K/V), each with its own band sweep and oracle
  (`GREEDY-PURITY.md` §20-22).
* **The derived kq mask (V3)**: per-token bounds + one per-cell position replace the packed mask; the FA
  kernel computes visibility on the fly.  Implemented in **both** the MMA and the tile kernels, and only
  for batches of more than 8 tokens (`n_tokens > 8`) — **not** "prefill-shaped batches": a single-sequence
  verify step reaches that predicate as soon as a draft is 8 tokens deep (a long n-gram draft, or MTP at
  `--spec-draft-n-max >= 8`), which is what made the r164 reuse bug below expensive.  The mask tensor is still
  created; a graph that never consumes it leaves it **unallocated**, so every fill site is guarded on
  `tensor && tensor->buffer` (r131 closed the last three — the hybrid-K one aborted `-np 1` on
  `bailingmoe3`; see Purity below).
* **The derived form takes the same kernel variants as the packed mask — one predicate (r268, contributor PR
  #303).**  `ggml_cuda_flash_attn_ext_has_mask()` was a `static` in `fattn.cu`, so the two `.cuh` launchers kept
  hand-copies of an older form of it (`mask != nullptr || src[5] != nullptr`) and asked upstream's `kv_rows` slot
  alone — which is `nullptr` on a derived op.  The tile `ncols2` dispatch therefore took `ncols2 = 1` where the same
  op with a packed mask took `ncols2 = 4`/`8`, on every layout whose chooser picks the **tile** kernel (RDNA3_5/
  RDNA3_0 heads above their `GGML_CUDA_FA_WMMA_MAX_HEAD` cap, RDNA2, `GGML_CUDA_FA_WMMA_256=0`); on gfx1201 an
  aligned derived op with `n_q > 8` is MMA, which already asked the predicate — so the divergence is invisible there.
  `has_mask()` now lives in `fattn-common.cuh` and all four sites ask it.  The **band** hunk is inert by construction
  (a derived batch is always `n_tokens > 8`, the band requires `Q->ne[1] <= 8`) and is carried so the sites cannot
  drift.  Numerics unchanged (all-logits byte-identical, head 256/gqa 4 and head 128/gqa 8); pp512 +0.6-1.0 % and
  +1.3 % on the forced-launcher arms; and it closes the `GGML_ABORT` that a derived op reaching the DKQ 320/576 tile
  instances (no non-GQA arm) would have hit.  `tests/test-backend-ops.cpp` gains the aligned head-512 derived case,
  the one shape that reaches the tile GQA dispatch on a cap <= 320 layout
  (`benchmarks/2026-11-12-fa-derived-tile-gqa.md`, `INVARIANTS.md` r268).
* **The derived input is reusable through a hybrid memory context (r164, PR #242).** `can_reuse()` compares
  `params.mctx` — but a hybrid model's context is a `llama_memory_hybrid_context`, never the
  `llama_kv_cache_context` this input was built from, so the pre-r164 code rejected the reuse for *every*
  single-sequence batch of more than 8 tokens and each such step rebuilt its whole graph.  It now looks
  through `get_attn()` (exactly the cache `build_inp_mem_hybrid()` used) and then runs the existing checks
  unchanged.  Measured: reuse returns to parity with the packed path on every arm (n-gram `n_max 15` 1 GPU
  58 → 77; MTP depth 15: 0 → 97 at 3 GPU and 0 → 76 at 2 GPU), which is **+7.6 % / +5.7 %** decode for the
  MTP cases, with greedy text and draft acceptance byte-identical.  `LLAMA_KQ_MASK_DERIVED_REUSE=0` restores
  the rejection.  iSWA still rejects **necessarily**: `build_inp_mem_hybrid_iswa()` registers two derived
  inputs (one bound to the base cache, one to the SWA cache), so there is no single cache to look through —
  do not "fix" that without giving the input a record of which of the two it belongs to.  `WORKLOG.md`
  261028.006.
* **The packed mask is only reserved where it is reachable (r160, issue #238).**  The derived form is a
  *per-batch* decision, so `sched_reserve()` has to cover the packed mask for a batch it cannot serve
  (issue #42).  For an M-RoPE model that used to mean **every** M-RoPE context, because `n_pos_per_embd()
  > 1` was read as "2-D positions can arrive" — but Qwen3.x is IMROPE **even for text**, where every
  position is degenerate (`x == y == pos`) and `kq_mask_derivable()` accepts every batch.  The reserve
  therefore carried `n_kv × n_ubatch × 2` bytes (plus the device copy of it) that no text-only run ever
  allocated: **860 MiB of VRAM and 860 MiB of pinned host memory at `-c 220160 -ub 2048`** on a 27B, which
  is what issue #238 is about.  The M-RoPE term is now **`cparams.kq_mask_pos_2d`** (a new
  `llama_context_params.pos_2d`, which `common` sets from `--mmproj`) **or** a latch that `decode()` sets
  on the first batch that actually carries a non-degenerate 2-D position; the latch forces one
  **re-reserve** with the packed mask before that batch is split, so an undeclared 2-D caller (a library
  that submits M-RoPE image chunks itself) is repaired once instead of relying on a per-graph growth.
  Multi-sequence batches were unchanged by r160 (they kept the packed reserve; r172 extends them, see below),
  as are alibi and the `allow_derived == false` builders.  No kernel, no logit and no runtime path changes: the derived form still serves every
  derivable batch.  `LLAMA_KQ_MASK_PACKED_RESERVE=1` restores the pre-r160 worst-case reserve for every
  M-RoPE context (the A/B arm); `=0` forces the derived one and disables the latch.  Measured (see
  `WORKLOG.md` 261028.001): a text-only 27B at `-c 220160 -ub 2048` reserves **569.20 / 161.21 MiB**
  (device / host) instead of **1428.34 / 1020.36**; a `--mmproj` context reserves exactly what it did
  before; and an undeclared 2-D batch re-reserves to exactly that layout with byte-identical text.
* **The derived kq mask covers batches of several sequences (r172, PR #247).**  A `--parallel > 1
  --kv-unified` server (two slots prefilling or verifying together, one slot's prefill next to another's
  decode) used to keep the packed mask for every multi-sequence ubatch, and because the reserve measures
  with `n_seq_max` sequences it reserved it even when no batch ever held two — `n_kv × n_ubatch × 2` bytes
  on each device **and again pinned on the host** (**1.03 GiB + 0.94 GiB** at `-c 245760 -ub 2048
  --parallel 2`, dense 27B).  Sequence `k` of the ubatch now has its cells and its tokens' `[lo, hi]`
  shifted by `k * 2^23` (`KQ_DERIVED_SEQ_STRIDE`; the ranges are provably disjoint for `pos < 2^23`, and
  `static_assert((int64_t) KQ_DERIVED_SEQ_STRIDE*LLAMA_MAX_SEQ - 1 <= INT32_MAX)` makes an upstream
  `LLAMA_MAX_SEQ` bump a build error), so the one predicate `tok_lo <= cell_pos <= tok_hi` keeps every
  token inside its own sequence's range and **no kernel changes**.  Taken only when one KV stream holds the
  batch, every token is in exactly one sequence, no cell carries two of the batch's sequences (`llama_kv_cells`
  keeps an O(1) shared-cell counter; 0 unless `llama_memory_seq_cp` was used, in which case one O(used
  cells) scan decides) and every position is below the stride; a multi-sequence batch of at most
  **32 tokens** (the multi-slot verify steps, i.e. exactly the `gate-spec-align` boundary) and every other
  refused shape keep the packed mask.  `kq_mask_packed_reachable()` loses its `n_seq_max > 1` term and
  `decode()` latches `kq_mask_multiseq_seen` on the first pre-split batch the form cannot serve, then
  **re-reserves once** with the packed mask (the r160 2-D latch pattern, so no later batch grows the
  compute buffer — issue #42).  A memory `kq_mask_kvs()` does not cover (any other `llama_memory_i`) keeps
  the packed reserve untouched, and a graph that also holds an `allow_derived == false` builder
  (qwen4exp/QSA, MLA) creates and fills its packed mask anyway — measured identical VRAM and RSS on
  Flash-Next, so the win is a dense/plain-cache one.  Purity: the derived predicate *is* the packed one —
  the author's host oracle compares the two fills cell by cell (0 mismatches over llama-perplexity at 4
  sequences per ubatch and the 2-slot server shape, re-run on gfx1201 for dense 27B at 1 and 2 GPU
  tensor, Qwen3.5-4B hybrid, Gemma4-12B and gpt-oss-20b iSWA), and `gate-prefill-logits.sh --ub 2048 --ab
  "LLAMA_KQ_MASK_DERIVED_MULTISEQ=0"` reads **0.000000 / 100.000 %** at f16 and q8_0 KV.  Prefill time is
  unchanged (2 × 16K concurrent: 26.96 vs 27.23 s at 1 GPU, 17.07 vs 17.09 s at 2 GPU `-sm tensor`), single
  -sequence greedy text is byte-identical and `plain == draft-mtp` still holds.  `LLAMA_KQ_MASK_DERIVED_MULTISEQ=0`
  restores the single-sequence rule and the packed reserve.  A server that shares a prefix through
  `llama_memory_seq_cp` pays the one re-reserve and then keeps the packed mask — that is the documented
  trade, not a defect.  `GREEDY-PURITY.md` §70, `WORKLOG.md` 261029.003.
* **q8_0 fetch-ahead variant (r98, PR #195)**: with q8_0 K and V read in place (decode/verify, `n_q <= 8`,
  head 256) the band launches a second kernel, `flash_attn_ext_f16<..., band_fetch_ahead = true>`, that
  fetches the raw q8_0 bytes of the next K/V batches into registers ahead of use and converts each batch
  into shared memory only when it is due; its barriers order shared memory only, because `__syncthreads()`
  also waits for every outstanding global load and would drain the fetches.  Two generated translation
  units of its own (so the kernels without it compile to the same gfx1201 ISA), default on.  The
  instantiation rule the two generated files follow is in **Facts that span blocks**, below.
* **One tile K/V type selection + an RDNA2 checked tail (r99, PR #198)**: `ggml_cuda_fattn_tile_type(K, V, cc)`
  is the single source for both the tile instantiation and the F16 scratch sizing (they had drifted three
  times: the missing q4_0 arm, the mixed-K/V NaNs, the missing RDNA2 bf16 scratch).  On RDNA2 the last tile
  of the unchecked `ncols2 > 1` branch takes the already-compiled `oob_check = true` form, so an exact-size
  operand (test-backend-ops) cannot read into the neighbouring allocation; every other target compiles the
  branch unchanged.  The 511-row guard tail stays with its derivation documented.
* **RDNA2 (gfx1030) prefill: the `q_global` threshold and the D=256 `ncols2` cap (r208, PR #270/#271)**: the tile
  kernel was ~15-19 % below the stock kernel at depth on gfx1030 (issue #214's report), and the gap was the
  launch config plus the checked tail's register pressure, not the host side.  Three RDNA2-only changes:
  the global-half2 Q path (`GGML_CUDA_FATTN_TILE_Q_GLOBAL`) now needs **64** columns instead of 16, so at the
  prefill shape (32 columns) Q comes back from LDS; `rdna_cap_ncols2` is **lifted for `DKQ == 256`** (D=128
  keeps it), which lets D=256 take the GQA fold the cap was blocking; and the checked tail **clamps its
  out-of-range rows to the last in-bounds row** instead of branching to a local zero array.  The tail values
  are discarded by the `k_VKQ_sup` guards before the softmax, every read stays inside the KV cache, and the
  pointer-select the branch existed to avoid (the kv=113 flat-scratch fault of r76/r88) goes with it.  All
  seven launcher `q_h2` arguments move with the kernel condition (one that lags is the r88 null-`Q_h2`
  fault), and `i_sup - 1` is allowed to be `-1` on purpose: a V chunk wholly past the KV end reads the last
  valid row, and "fixing" that to `max(i_sup - 1, 0)` would read one row past the cache.

  **Why the cap was stale, and what makes it safe to lift:** it dated from r76, when HIP's RDNA2 occupancy
  query (which assumes a quarter of the WGP register file) returned 0 blocks for the wide D=256 variants and
  the launch asserted.  `launch_fattn` computes RDNA2 occupancy itself now, so the guard is `blocks >= 1`
  from `4*waves_per_simd/waves_per_block` (LDS-capped at `128K/lds`) instead.  Measured on the patched gfx1030
  HSACO: every D=256 shape the launcher can now pick reports **>= 2 blocks** (4x8: 235 VGPR, 29 696 B LDS,
  4 blocks), so the assert is unreachable, and the family's largest static LDS stays 63 488 B of gfx1030's
  65 536 B.  The checked tail's scratch goes **480/500 B -> 0** on D=256 4x8/16x2 (the submitter's 488/520
  on their toolchain).

  **Blast radius is RDNA2 only, and that is checked, not argued:** both changes are `#if defined(RDNA2)` or
  `GGML_CUDA_CC_IS_RDNA2`, so for gfx1201 every tile kernel's machine code and resource usage are
  bit-identical before and after (88/88 and 106/106 kernels compared per kernel on the build objects;
  two compiles of the *same* source differ in symbol-table order, so object hashes are not the oracle).
  RDNA3_0/RDNA3_5/NVIDIA/MUSA/SYCL are unchanged by the same preprocessor structure.  Timings are the
  submitter's (pp2048 @ d32768 1041.0 -> 1259.8 t/s, tg256 @ d131072 50.9 -> 62.4, V620 gfx1030); RDNA2 is
  best-effort per `CONTAINERS.md` and carries no gate in this repo.  `WORKLOG.md` 261103.013.
* **RDNA3_0 head-512 WMMA rows (r102, PR #199)**: the RDNA head-512 rows of
  `ggml_cuda_fattn_mma_get_config_rdna` were tuned on gfx1201 and keep Q in registers, so on gfx1100 every
  head-512 kernel sat at the 256-VGPR limit and spilled ~1.0-1.4k VGPRs per lane — which is why head 512 was
  capped back to the tile kernel on RDNA3_0 in r5 (issue #30).  RDNA3_0 now has its own rows for
  `DKQ == DV == 512` (Q in shared memory, 128 threads, 64-wide K/V/combine batches, 16/32/64 columns) and
  head 512 takes WMMA prefill again on top of the 256 cap.  Other heads above 256 keep the tile kernel,
  RDNA4/RDNA3_5 rows are untouched, and the decode/verify band stays on the tile kernel.  +34 % deep prefill
  at d32768 / +45 % at d65536 on gfx1100 (gemma-4-26B-A4B QAT, q8_0 K/V), decode unchanged.  This is a
  tile→WMMA **family switch**; judged with the gate's `--family-switch` mode (calibrated point + a
  same-kernel ubatch control, `GREEDY-PURITY.md` §46) it measures **0.001778 / 98.967 %**, inside the
  absolute limits.  The r102 ledger's `0.0293` was the *marginal* pair (default vs the delivery without these
  rows): against fully tile the same build is 0.0462, and a benign same-kernel `-ub` change is 0.105 at that
  point, so the wikitext point never could decide it — `WORKLOG.md` 261021.007,
  `archive/work/fa-rdna3-head512-purity/`.
  **r103:** the fp32 `VKQ_C` array is now sized by the C tile's column span (`T_C_VKQ::J` vs
  `2*T_C_VKQ::J`), so an fp32 accumulator at `DV % 32 == 0` no longer indexes out of bounds.  Every
  instantiated row is fp16 C, for which the expression — and the generated code — is unchanged.
* **Fully-masked KV group skip** (`GGML_CUDA_FA_MASK_SKIP`, master switch) — exact zeros, bit-identical.
  It classifies 256-cell KV groups from the derived per-cell state (single-sequence) or from the packed
  mask (per stream and query tile), then the kernel skips a group only when it is `-INF` for every query
  row of the tile.  **r133 (PR #223, block 05): the decode/verify band gets it too**
  (`GGML_CUDA_FA_BAND_SKIP`, on unless `0`; needs the master switch as well).  The band keeps its tuned
  round-robin KV split — block i still owns the iterations i, i+P, ... and only leaves out the fully
  masked ones, so its accumulation order over the rest is unchanged and each skipped iteration is the
  exact no-op an own-no-iteration block already had to represent (the neutral `-FLT_MAX/2` partial).  The
  gate is the band's own predicate, so it is RDNA4 + head 256 + the folded GQA group + `n_q <= 8`, i.e. the
  tile-kernel decode every other model uses is untouched.  This is the cost `LLAMA_SERVER_LAZY_IDLE_SLOTS`
  (r130) made common: with a ~100K conversation resident in a unified cache, an 8.6K conversation's decode
  goes 50.8 → 41.7 ms/step (**-18 %**, token ids identical; with a DFlash2 draft at `n_max 5`: 18.6 →
  14.8).  With nothing to skip it is a small win, not a tax (-0.6 % at 9.8K, neutral at 105K single-slot),
  because the padded tail group is skipped as well.
* **Hygiene**: the `(512, 512, 32)` RDNA MMA row retuned to a 4-warp shape (issue #188, Gemma-4 head-512
  prefill), the RDNA2 (gfx1030) gate fixes of PR #181, the masked-V HIP fixes, and the FA staging arena
  (prealloc + graceful degradation instead of abort).

**Knobs.**  `LLAMA_KQ_MASK_DERIVED`, `LLAMA_KQ_MASK_PACKED_RESERVE` (r160: `1` = reserve the packed kq
mask for every M-RoPE context, `0` = never/derived-only; unset = reserve it only where a 2-D batch is
reachable), `GGML_CUDA_FA_KV_NATIVE` (auto / force on / force staging),
`GGML_CUDA_FA_MASK_SKIP`, `GGML_CUDA_FA_BAND_SKIP` (r133; the master switch must be on too),
`GGML_HIP_FA_BAND_WMMA*` (`_SPLIT`, `_GQA_MAX`, `_WIDE`),
`GGML_HIP_FA_BAND_FETCH_AHEAD` (r98; `=0` runs the q8_0 band kernel without the fetch-ahead variant),
`GGML_CUDA_FA_WMMA_256` / `_MAX_HEAD`, `GGML_CUDA_FA_RDNA3_WMMA_512` (r102; `=0` sends gfx1100 head 512
back to the tile kernel), `GGML_CUDA_FA_ALL_QUANTS` (build), `GGML_CUDA_OP_TIMING` (diagnostic).

**Purity.**  One arm across `W = 1..8` is the contract; the guarantee is per KV type
(`GREEDY-PURITY.md` §§11-14, 36).  **Any change to an FA kernel or the derived mask must pass
`scripts/gate-prefill-logits.sh`** — decode-side coherence and MTP are blind to a uniform prefill shift.
A **family switch** (the r102 RDNA3_0 head-512 row set, §46) is judged with
`scripts/gate-prefill-logits.sh --family-switch`: it passes the same absolute limits at a point inside the
gate's calibrated domain (0.001778 / 98.967 % at base PPL 2.65) and is reported against a same-kernel
ubatch control measured on the spot.

**The three kq-mask fills that lacked the guard (r131, PR #222 / issue #221).**  Reported, root-caused and
validated by @RikshaDriver (RX 7600 `gfx1102`, ROCm 10.1, `bailingmoe3` / `Ling-3.0-tiny-IQ4_NL`, on
`v14-3f03b1772-r128`).  Only a **single-sequence** context enables the derived form
(`multi_stream = n_seqs > 1 && (!kv_unified || arch == DEEPSEEK4)` disables it at 2+ slots), so at `-np 1`
the packed mask in `llm_graph_input_mem_hybrid_k` has no consumer; the allocator gives an unconsumed input
no buffer, and the unguarded fill hit `llama_kv_cache::set_input_kq_mask`'s `GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer))`
— a startup abort before the first token, at every ctx size.  **Ten of the thirteen** fill sites in
`src/llama-graph.cpp` already carried the guard (`if (mask && mask->buffer)`, the idiom
[`attn-k-null-mask-guard`](../upstream/attn-k-null-mask-guard/README.md) introduced); three did not:
`llm_graph_input_mem_hybrid_k` (the one a `bailingmoe3` graph reaches — its sibling
`llm_graph_input_mem_hybrid` guards the identical call) and `llm_graph_input_attn_k_dsa` (`mla` and `lid`
mask).  All three now carry it.  `can_reuse` needs nothing: `can_reuse_kq_mask()` reads `ne[]`, never
`buffer`.  The `attn_k_dsa` pair is **hardening** — that builder passes `allow_derived = false`
(`build_attn_inp_kq_mask(mctx_cur->get_mla(), …, false)`), so no delivery path leaves those two masks
unallocated today; `mem_hybrid_k` builds `attn_k` through `build_attn_inp_k_impl()`, which passes `true`,
which is why it was reachable.  Reproduced here on gfx1201 (r130 tree, `-np 1`, `-c 32768`):
`GGML_ASSERT(buffer)` at `ggml-backend.cpp:579` with the reported stack
(`llm_graph_input_mem_hybrid_k::set_input` -> `llama_kv_cache::set_input_kq_mask` -> `ggml_backend_buffer_is_host`),
rc 134; `-np 2` and `-np 4` unaffected in both builds.  Measured after the guard: `-np 1/2/4` greedy text
byte-identical (same md5), `test-llama-archs -a bailingmoe3` 2/2, the same-seed text identical to
`LLAMA_KQ_MASK_DERIVED=0`, `gate-prefill-logits.sh` on the Ling model **0.000000 / 100.000 %** derived vs
packed (40 chunks), and every previously-working arm of the r130 build byte-identical
(dense 4B 1 GPU + 3 GPU tensor, 27B UD-Q4_K_XL, 35B-A3B `-ncmoe 40`).  Without the guard
`LLAMA_KQ_MASK_DERIVED=0` is the work-around.  Rule: `GREEDY-PURITY.md` §54.  The remaining unguarded fills of the same class
(`set_input_k_idxs`, the pointer-only `s_copy`/`k_rot` checks) are **upstream's own** and unreachable, since
a `k_idxs`/`s_copy`/`k_rot` tensor is always consumed by the node that needed it — left as upstream.

**Upstream candidates.**  `fa-kv-split-width` (block 00), `fa-decode-verify-kernel-family`,
`fa-512-rdna-head-cap`, `attn-k-null-mask-guard` — see [`../upstream/`](../upstream/README.md).

---

## Block 06 — MMB and mmf32: the quantized and the F32 prefill GEMM

> **r382 amendment (contributor PR #379, `@briansp2020`): the NVFP4 dequant reads its E2M1 table from registers,
> and WTYPE 15 prefetches its block in `load_regs`.**  The NVFP4 path (`mmb_dq_row_nvfp4`) dequantized inside
> `store_lds_a`, between the barriers around the LDS write: one `kvalues_fp4` table load per value, and
> `mmb_pack2`'s round-to-nearest adds on a product that is already exact.  Two changes, both inside `mmb.cu`:
> the E2M1 values come from a table held in four registers (`mmb_fp4_lut4`, `v_perm_b32` byte permutes, not one
> table load per value) and the pack drops the rounding adds (`mmb_pack2_exact`); and WTYPE 15 fetches its 36-byte
> block in `load_regs` like WTYPE 0 (two `uint4` loads and one `uint32`), so the load overlaps the previous K
> step's WMMA instead of serializing behind the A single-buffer barrier, with the UE4M3 scale converted
> branchlessly.  **`GGML_CUDA_MMB_FP4_PERM=0` restores the old code**, which is kept under template value **WTYPE
> 19** (the same weight format, not a new one: its VGPR counts equal the pre-r382 kernel's exactly).
>
> **Bit-identical, and here is the argument, not only the hash.**  An UE4M3 scale has at most 4 significant bits
> and a (doubled) E2M1 value at most 2, so `d * e2m1` has at most 6 and bf16 holds 8 — the low 16 bits of the fp32
> product are zero, which makes `mmb_pack2`'s `+0x7fff+RNE` a no-op and `mmb_pack2_exact`'s truncation its exact
> equal.  That was then checked rather than trusted: the E2M1 register table against `kvalues_fp4` over all 16^4
> nibble combinations, `mmb_pack2_exact` against `mmb_pack2` over all 256 scale codes x 256 value pairs, the
> branchless UE4M3 against `ggml_cuda_ue4m3_to_fp32`'s software branch **bit for bit** over all 256 codes
> (including zero, the subnormals, `0x7F` -> 0, the ignored sign bit and the 0.5 factor), and a whole 36-byte
> block register-form-vs-pointer-form over 1 M random-and-edge blocks — on **gfx1201, gfx1100 and gfx1151**, 0 bad
> in every arm.  End to end: the prefill-logit gate on the two arms reads **mean KLD -0.000000 / same-top-p
> 100.000 %**, and the same-seed greedy text is byte-identical (3 repeats per side, no spread) in the default and
> the forced arm.
>
> **Where it is reachable, and what it pays.**  RDNA4's weight-type mask excludes `nvfp4`, so on gfx1201 the
> default path is untouched (pp512 1139.8 -> 1135.6, pp2048 1127.3 -> 1123.0, i.e. noise, and the text is
> unchanged); MMB forced (`MMB_TYPES=nvfp4 MMB_DENSE_TYPES=nvfp4`) makes the 27B NVFP4 FFN take the tile:
>
> | platform (1 GPU, `-fa 1 -ub 512 -ctk/-ctv q8_0`, r3) | default takes MMB? | pp512 | pp2048 |
> |---|---|---:|---:|
> | gfx1201 (R9700), **forced** | no | 1150.6 -> **1348.3 (+17.2 %)** | 1144.9 -> **1336.8 (+16.8 %)** |
> | gfx1100 (7900 XTX) | **yes** | 1117.4 -> **1266.2 (+13.3 %)** | 1052.3 -> **1180.3 (+12.2 %)** |
> | gfx1151 (Strix Halo) | **yes** | 474.0 -> **559.6 (+18.1 %)** | 477.1 -> **544.5 (+14.1 %)** |
>
> The kill-switch arm reproduces the old code's rate on gfx1201 (pp512 1145.6, pp2048 1135.0, inside the stock
> arm's own spread), so the restructuring costs nothing when it is off.  **Decode never reaches MMB**
> (`mmb_min_t` = 512), so this is prefill-only: tg128 is unchanged on both arch rows.  Registers: the only NVFP4
> kernel whose allocation moves on gfx1201 is the RDNA4 256x128 dense tile (241 -> 247 VGPRs); every other tile
> and both WTYPE 19 instantiations are unchanged, and **there are no new spills** (every NVFP4 kernel's
> private-segment size is identical to its pre-r382 value).
>
> **The trap this patch class carries.**  Its `uint4` loads sit on a **4-byte**-aligned base (a 36-byte block
> stride cannot be 16-byte aligned), which is the same idiom WTYPE 0 has always used here and is checked on all
> three arch rows; do not "fix" it by copying through a struct, because that is what makes it a scalar load.  And
> `mmb_pack2_exact` is only equal to `mmb_pack2` **because** an NVFP4 product is exact in bf16 — a future weight
> type whose product is not (anything with a wider scale significand, or MXFP4's E8M0 x E2M1 if it were ever
> packed this way) must keep the rounding pack (`INVARIANTS.md` r382).
>
> **r376 amendment (GitHub issue #385, `@noctrex`): the RDNA3_0 row stands the routed MoE (`MUL_MAT_ID`) prefill
> down** — `c.routed = 0` in `mmb_arch_defaults`' RDNA3_0 branch, the same decision and the same reason the RDNA4
> row already carried: the delivery's block-13 `mul_mat_q_routed_compact` is already a good fused expert kernel
> there, so the routed path only adds an `mm_ids_helper` launch and costs prefill.  Dense MMB is untouched (the
> reporter's Q4_K_XL +17-20 % and Q8_0 parity are the dense tile's).  `GGML_CUDA_MMB_ROUTED=1` restores the routed
> arm (`DIAGNOSTIC.md` 8), so the A/B needs no rebuild.
>
> **Reproduced on the reporter's own model** (gfx1100, 7900 XTX, Ornith-1.5-35B-A3B **IQ4_XS**, pp2048 r3): routed
> ON -> OFF **4854/4070/3553 -> 5060/4256/3671 t/s at d0/d8192/d16384 (+4.2 / +4.6 / +3.3 %)**, matching his
> +3.2/+3.9/+3.3 % (Windows, first-party).  **The same A/B on IQ4_NL is neutral** (5117/4267/3692 ->
> 5104/4246/3683): a routed row names the weight class it was measured on.  The arm is not vacuous --
> `GGML_CUDA_MMB_LOG=1` prints `MMB_GLU fused` twice with the routed path and never without it (the `MMB_CFG`
> dump prints the arch table, not the env override).
>
> **Purity: it is a kernel-FAMILY switch and it moves the prefill logits.**  On the IQ4_XS MoE the canonical
> point reads mean KLD **0.007396 / same-top-p 96.667 %** (0.000001 / 100.000 % with `MMB_ROUTED=1`, so the
> rest of r376 is inert), i.e. over the absolute 0.005 / 98 % limits but **no worse than the same-kernel
> `-ub 256` control measured on the spot (0.010867 / 93.333 %)** -- the `GREEDY-PURITY.md` 46 calibration that
> r372's RDNA3_0 head-256 prefill row was also taken on (`gate-prefill-logits.sh --family-switch ...
> --allow-control-pass`).  The same-seed greedy text on that model moves at the near-tie (**443 chars sha
> `7a5911eefc77` -> 428 chars sha `8d25aa669cfd`**), and the 9B/27B dense arms are unchanged.  On the IQ4_NL arm
> the point is 0.001836 / 99.216 % (inside the limits) with the text unchanged.  Decode never reaches MMB
> (`mmb_min_t`), so this is prefill-only.

> **r217 amendment (issue #273 item 4, `getenv` audit):** `mmf32.cu`'s `GGML_CUDA_MMF32_LOG` latch read its
> variable twice (`getenv("X") ? atoi(getenv("X")) : 0`); it now reads it once into the stored pointer.  No
> behaviour change, no default moved.
>
> **r245 amendment (GitHub issue #294, mixed-arch hardening): the policy accessors are per DEVICE, not
> per process.**  r132 keyed `mmb_cfg()` on the running device, but the 23 accessors around it
> (`mmb_cache_max`, `mmb_shadow_mode/cap`, `mmb_min_t`, `mmb_f32split_mode/min_k/min_m`, `mmb_tiny_m_f32_ok/tt`,
> `mmb_bf16w`, `mmb_hc16`, `mmb_tall_mode`, `mmb_gatemix_flag`, `mmb_down16_flag`, `mmb_glu`,
> `mmb_routed_flag`, `mmb_glu_thresh`, `mmb_routed_thresh`, `mmb_iq3xxs_glu`, `ggml_cuda_mmb_blk16/res16`)
> still cached their value in a **process-wide** `static const`, so the FIRST device to touch one decided it
> for every later device — the same defect class r132 fixed one level up.  On a mixed-arch pair the leaked
> rows are the ones that actually differ: `f32split_mode` 0 vs 1, `gatemix` 0 vs 1, `tiny_m` (RDNA4 only),
> `routed` (0 on RDNA4) and `dense_geom` (`R4_256x128` vs the gfx1151 128x256 tile that spills to scratch on
> gfx1100), and which device won depended on graph order.  They now resolve through `mmb_cfg_for_device()`
> (resolved with that device current) into a one-slot-per-device cache (`mmb_policy<T>()`, one instantiation
> per call site), and `mmb_cfg_dump_once()` prints **once per device** with a `device=` field so a mixed box's
> two rows are both visible.  A homogeneous box is unaffected by construction (every device resolves the same
> row): same-seed greedy text `1c5d32ac537d` (4B Q8_0, 1 GPU and 3-GPU `-sm tensor`) and prefill-logit KLD
> **0.000000** against a base recorded from the r244 build.
>
> **r336 amendment (contributor PR #340, `@briansp2020`): BF16 dense weights take MMB while hipBLASLt is
> off.**  With `ROCBLAS_USE_HIPBLASLT=0` — §44's determinism control, never pinned by the delivery — a
> qwen4exp model's BF16 dense GEMMs (the hc mixer, the BF16 router, the shared-expert gate) fall back to
> rocBLAS's own Tensile kernels and cost it 13-23 % of the prefill.  They now take the bf16-WMMA tile from 33
> tokens (`mmb_bf16_dense`, gated on `mmb_hipblaslt_off()`), with the tiny-M warp-per-token kernel for `M <= 8`
> reading the activation's bf16 copy and the producer-written RNE copy in `bf16_src1_cache`, and a 128x64 /
> 64x32 tile when the 256x128 grid is thin.  RDNA4 also stops writing the hc gate's BF16 side copy
> (`hc16` off): its readers only take it where a graph marks the output BF16-only, and those marking passes are
> **RDNA3_5-gated**, so on RDNA4 it was written and never read — the one part of the amendment that is a
> **default-path** win (+0.4 % prefill, output bit-identical).  Everything else is unreachable with hipBLASLt
> on: census 0 BF16 launches, prefill-logit `-0.000000 / 100.000 %`, identical greedy text.  Measured
> (gfx1201, ROCm 10.1, 2-GPU `-sm tensor`, Flash-Next GSQ IQ3_S, 5.2k-token prompt, 3 reps): pinned prefill
> **1691 -> 2196 t/s (+29.9 %)**, i.e. above the default arm's 2027; decode flat; the W=1..8 width probe
> bit-identical to the base on the same model (prefill-only, proven).  The pinned mode is a deliberate
> **kernel-family switch** — mean KLD **0.013781 / 96.427 %** against the r334 pinned base — which is smaller
> than the library gap r334's own default-vs-pinned pair already is (default vs pinned: **0.015033 / 96.24 %**
> on r334, **0.014772 / 96.41 %** with this), so the pinned arm moves *towards* the default's numerics rather
> than away: `GREEDY-PURITY.md` §44, `INVARIANTS.md` r336, `ENVIRONMENT.md` §10.2.  **Placement note:** the
> tiny-M `XBF16` activation plumbing that block 10 used to add moved into this block with the shared
> launcher, so block 10's patch is smaller by those hunks and the applied tree is unchanged; block 06 is a
> layer, not a standalone build.

**What it is.**  The prefill-GEMM block: `mmb.cu` (~2.4k lines) dequantizes quantized weights into bf16
WMMA fragments on the fly (dense, routed/compact MoE, GLU, F32-split, tall/narrow, tiny-M, IQ3_XXS, HC16,
plus a shadow cache; adapted from `pwilkin`'s `strix-halo` fork), and `mmf32.cu` (**r104**) serves the F32
shapes `mmb` cannot take.

**`mmf32` (r104).**  A non-quantized (F32) weight with more than 16 token columns cannot take `mmf` — there
is no F32 MMA form on RDNA (`amd_mfma_available` is CDNA-only, `amd_wmma_available` is f16/bf16) — so it fell
through `ggml_cuda_mul_mat_cublas()` to rocBLAS, i.e. to hipBLASLt.  That cost twice: hipBLASLt picks its
solution **per process start** from a heap-ordered container, so the prefill arithmetic (and the logits)
changed between runs (`GREEDY-PURITY.md` §44: 3 logit classes in 8 starts on 35B-A3B), and the solution the
heuristic lands on is the *slowest* in the pool for these shapes.  `mmf32` is a plain SIMT tiled GEMM for
exactly those shapes — 32 output rows per block, a 4×8 thread sub-tile, `BN=256` for `m <= 64` (the GDN
`ssm_alpha`/`ssm_beta` projections) and 64 above it (the MoE routers), the k range split into contiguous
chunks summed in increasing z, i.e. a **fixed reduction tree with no atomics**: the same bits on every run by
construction, and an exact F32 FMA accumulation (no approximation).  Measured on gfx1201: 12/12 fresh starts
one logits class (6/6 at 2 GPU `-sm tensor`), `+4.2 % pp512 / +4.1 % pp2048` with decode flat, kernel
0.032 ms vs 0.046 ms for the best hipBLASLt class on `32×512×2048`; `GREEDY-PURITY.md` §47 has the purity
judgement.

*Scope/limitation:* F32 only, `m <= 256`, `17 <= n <= 65536`, `256 <= k <= 8192`, `ldc == m`; everything else
keeps the rocBLAS call.  BF16/f16 prefill (Flash-Next) is untouched, so hipBLASLt keeps its large advantage
there (and its per-start lottery — the BF16 counterpart is not claimed).  A **full-F32 model's FFN GEMMs
(`m` ≫ 256) stay on rocBLAS**: the kernel would need a different tile to be competitive at wide `m`, and no
such model is validated.  Default-on for RDNA4 **and RDNA3_5**, opt-in on RDNA3 (`DIAGNOSTIC.md` §10.1; RDNA3
measured −1.3…−2.2 % at `pp2048` on gfx1100, so the lever there would be a per-arch tile, not the gate).

**Contents.**  The `mmb` kernel family and its dispatch (`ggml-cuda.cu`); a per-quant type list
(`GGML_CUDA_MMB_TYPES`); per-arch RDNA3/RDNA4 tuning knobs; `mmf32.cu`/`mmf32.cuh` and its dispatch; and
`tests/test-logits-width-probe.cpp` — the **width probe** that every purity claim in the delivery is
measured with.  Since r166 the probe sizes its token buffer from the tokenizer
(`llama_tokenize(..., nullptr, 0, ...)` returns `-n`) instead of a fixed 8192, so a model's own multi-10k-token
in-domain corpus can be the probe prompt rather than failing with `tokenize failed (need N)`.

**Knobs.**  `GGML_CUDA_MMB` (master switch), `_TYPES`, `_DENSE`, `_ROUTED`/`_ROUTED_THRESH`, `_GLU`/`_GLU_THRESH`,
`_F32SPLIT`(+`_MIN_K`/`_MIN_M`), `_TALL`(+`_MIN_M`), `_TINY_M`/`_TINY_TT`, `_DOWN16`, `_HC16`, `_IQ3XXS`,
`_RDNA3`, `_CFG`, `_CACHE`/`_SHADOW*`, `_MIN_T`, `_TILE`, `_BF16W`, `_LOG`; `LLAMA_MMB_CVT_LOG`;
`GGML_CUDA_MMF32` (kill switch, `=0`), `GGML_CUDA_MMF32_LOG` (diagnostic); since r336 `_BF16_DENSE`
(+`_BF16_MIN_T`), `_TINY_M_BF16`, `_TINY_BF16_XH`, `_PRODUCER_BF16`, `_SMALL_TILE` (+`_SMALL_GRID`).
Everything is default-on and documented in `ENVIRONMENT.md` §§10/10.1/10.2.

**Per-device arch dispatch (r132).**  Every per-arch decision in `mmb.cu` (`mmb_enabled`, `mmb_cfg`,
`mmb_cfg_dump_once`, `mmb_dense_flag`, `mmb_wtype_mask`, `mmb_dense_tmask`) keys on
`ggml_cuda_info().devices[ggml_cuda_get_device()].cc` — the device the kernel runs on — not on `devices[0]`.MMB is designed off on RDNA2 (no WMMA), so on a mixed-arch box (gfx1100 primary + gfx1030 secondary) the old
primary-keyed policy let the RDNA2 card run RDNA3-tuned MMB kernels: byte-exact zero output-projection
logits (PPL == vocab) or garbled tail layers, depending on where the output projection sat.
`ggml_backend_cuda_graph_optimize()` selects its own context's device first, because the MMB marking half
consults the same predicates and under the Meta backend the pass is forwarded per child from meta
`graph_compute` (where the current device is still the previously computed one).  On a single-arch box this
is bit-for-bit the previous behaviour; `GREEDY-PURITY.md` §56.

**Purity.**  Both kernels change prefill arithmetic, not decode: run the **prefill-logit gate** on any tuning
change, and the width probe when a fusion/dispatch predicate moves.  For `mmf32` the gate is the
*`--family-switch`* mode at a confident point (`prompts/kld-corpus-35b-in-domain.txt`), with the same-kernel
control as the arbiter — see `GREEDY-PURITY.md` §47.

**The BF16-activation mark may not be preempted, and the stand-down predicates are the dispatch ones (r171,
`TODO` #115).**  The HC16 arm marks an activation **BF16-only** (its producer skips the F32 store) when every
consumer in the split is a bf16 reader, and a fusion that preempts one of those readers reads the buffer the mark
declared dead.  Two rules follow, and they live in this block because the predicates and the marking pass do:
(a) a fusion standing down for MMB asks `ggml_cuda_mmb_supported_mm()` / `_supported_mmid()` — the predicates
`ggml_cuda_mul_mat()`/`_mul_mat_id()` dispatch on — never a weight-type test (the type answer is a superset and
stands down for shapes MMB does not claim); (b) `classify_consumers()` no longer elides a F32 output when a
**routed** `MUL_MAT_ID` reads the activation — it marks the bf16 *copy* instead, so the MMB reader still finds it
and a preempting mmq fusion still reads live data.  Both predicates are null-safe, and a matcher probing an
arbitrary node pair must check every source slot first (the r171 first cut segfaulted on gfx1151).  Applied in
block 10's pair/dispatcher; `GREEDY-PURITY.md` §69.

---

## Block 07 — k-quant boosts: `mmvq` VDR, Q6_K MMQ, Q1_0, grid pad

**What it is.**  The decode-numerics block.  `VDR` (vectors-per-thread reduction) for `Q4_K`/`Q5_K`/`Q8_0`
(2→4) and `Q6_K` (1→2), the RDNA3_5 `mmvq` parameter table split out of the RDNA2 fallback, a Q6_K MMQ
prefill path, the Q1_0 `__byte_perm` → `v_perm_b32` port, and a grid-stall pad.

**Contents.**  `vecdotq.cuh` (VDR constants + the `ggml_cuda_byte_perm` helper), `mmvf.cu` (the Q6_K
decode path), `mmvq.cu` (the VDR-aware K-split loop and the RDNA3_5 table), `mmq-vec-dot.cuh` /
`mmq-load-tiles.cuh` / `mmq.cu` (Q6_K MMQ), `common.cuh` (grid pad), and the Q1_0/Q6_K cases in
`tests/test-backend-ops.cpp`.

**Knobs.**  `GGML_CUDA_GRID_STALL_PAD`, `GGML_CUDA_MMQ_J_MAX`, `GGML_CUDA_OP_TIMING` (diagnostic); build-time `-DGGML_HIP_Q6K_DENSE_VDR1` (r170, the dense Q6_K VDR=1 reproducibility escape — see `ENVIRONMENT.md` §14) and `-DGGML_HIP_RDNA4_Q6K_DENSE_VDR4` (r378, the dense Q6_K VDR=4 RDNA4 opt-in, default off — block 10 owns its host half).

> **r226 amendment (issue #277): the pad helper gains a site tag and a REFUSAL, and this block's own call site
> names itself.**  `ggml_cuda_grid_stall_pad(grid, block, site, pad_blocks)`: `site` is printed by
> `GGML_CUDA_GRID_STALL_PAD_DEBUG=1` (a new diagnostic), and `pad_blocks` is how many blocks the caller's
> one-step pad ADDS — the mmvf/mmvq/norm/FA sites add one, but a `get_rows` grid's x is its gathered-row count,
> so one extra y row adds that many (block 08's sites pass `block_nums.x`).  The helper now returns **false**
> when the padded count would land on another multiple of 256: a grid whose x is itself a multiple of 256 (the
> MoE expert-cache remap gathers at `grid.x = 16384`) cannot be padded off the stall, and spending an empty
> block row on it is pure waste.  Arithmetic unchanged everywhere, i.e. bit-identical; a site with the default
> `pad_blocks = 1` behaves exactly as before.  `mmvf.cu`'s call site passes `"mul_mat_vec_f"`.  (Block 10
> relocates this function later in `common.cuh` and carries the final form; blocks 07 and 10 are both amended,
> and the tip tree is what ships.)  Gate: `scripts/gate-grid-stall-pad.sh`, `INVARIANTS.md` r226,
> `WORKLOG.md` 261106.015.

> **r290 amendment (PR #317, @burnoutIA): the VERIFY band's WMMA `iu8` matvec family, opt-in and OFF by
> default.**  `mmvq-wmma.cu/.cuh` (new) plus a fall-through in `ggml_cuda_mul_mat_vec_q`: for a dense,
> unfused `MUL_MAT` at N..8 columns on RDNA4, the product is computed with `wmma_i32_16x16x16_iu8`,
> dequantizing each weight **once for all the verified columns** instead of once per column -- the K-split
> kernel is instruction bound at 7-8 columns (matvec time 25.9 -> 34.3 ms per pass at 1 -> 8 verified
> tokens, 27B UD-Q4_K_M).  Q4_K, Q5_K, Q6_K, IQ4_XS in their GGUF layout on the existing q8_1 activations,
> plus **Q8_0** (r290, ours: no dequantization, no min term, no table -- and its own per-format stride unit,
> because a Q8_0 block is 32 elements where a K-quant's is 256).  Numerics against the K-split kernel:
> 3.2e-7 relative at widths 2..8 (Q8_0 1.7e-7).  **It is width-split by design** -- 1 column always keeps
> the K-split kernel -- so *while the option is on* the block's byte-identical greedy contract does not hold
> (`GREEDY-PURITY.md` §91); **off is the default, and with it off nothing of this amendment is reached**,
> which is why this note does not change the block's own purity statement below (which is about VDR).
> Knobs: `--wmma-verify off|auto|N` (`auto` = the measured **per-type** floor since r312: 5 for Q4_K/Q5_K, 8
> for Q6_K/IQ4_XS/Q8_0) and the deprecated alias `GGML_CUDA_WMMA_MMVQ`, `ENVIRONMENT.md`
> §7.6.  The win is width-shaped and the shipped floor follows it: content-fixed TG t/s by verify width,
> ON vs OFF, **1 GPU Q4_K_M** `-8.5 / -4.8 / -3.4 / -1.6 / +1.9 / +5.8 / +9.4` % at widths 2..8, **2-GPU
> `tensor` Q4_K_M** `-5.7 / -4.7 / -5.3 / -4.7 / -4.4 / +7.1 / +10.6` %, **Q8_0 (2-GPU)** `-1.0 / -0.2 /
> -0.7 / -0.5 / +1.4 / +2.0 / +3.7` %; end to end 27B Q4_K_M + DFlash2 n7 recall **205.6 -> 221.5 t/s**
> (cycle -7.2 %, acceptance identical), 27B Q8_0 170.1 -> 177.3, and the adaptive-MTP four-axis at `-n 3000`
> `+0.7 / +4.5 / +6.7 / +3.7 %`.  Widths 9..16 are **unreachable** on a dense model (the delivery dispatches
> `ne11 > 8` to MMQ and the RDNA4 dense-band promotion needs `src0->ne[1] % 128 != 0`), so an adaptive
> `n_max 12` arm is neutral and the feature's footprint is a fixed deep draft (`n_max 5..7`).  Blocks 07 and
> 08 both carry this feature (08 moves the call to the `void *` the q8_1 cache hands it, as with the r226
> grid-pad site); the tip tree is what ships.  Gate: coherence on the **OFF** arm against the previous
> release (byte-identical: spec `sha ce6f9a37494b`, plain `sha 75baf55d43c0`), `gate-prefill-logits.sh`
> (0.000697 / 98.784 %), the four-axis and `llama-batched-bench -npl 1,4,8` with it on.  `WORKLOG.md`
> 261115.002.
>
> **r312 amendment: `auto` is PER TYPE, and the low band is refuted rather than optimised.**  The r290 note
> above shipped a single floor of 7 for every type.  A DRAM-cold sweep (one dense `MUL_MAT`, `m=88064`
> `k=5120`, one R9700) shows the crossover is type-shaped -- Q4_K/Q5_K win from **5** columns (+6.7 % /
> +12.9 %), Q6_K/IQ4_XS/Q8_0 only at **8** (+5.4 / +0.3 / +4.3 %) and *lose* 7-8 % (Q6_K) below it -- so
> `auto` resolves `wmmv_auto_floor(type)` and an explicit `N` stays the uniform floor (`=7` reproduces the
> r290 behaviour).  The same sweep **refutes `TODO` #329**: at 2..4 columns the K-split kernel is already at
> **92-98 % of the box's 644 GB/s DRAM roof**, so there is no headroom for a narrower tile or a dot-product
> form, and the family's fixed 16-column tile (an `iu8` WMMA cannot be narrowed) lands 2-8 % behind it.  The
> floor cannot go to 2 and the family cannot become default-on -- what keeps it opt-in is the **width split**
> (1 column is decode), not the low band.  End to end `auto` vs the old floor: +2.9 % at 6 columns on 1 GPU
> (+1.5 % on a 2-GPU `tensor` split) and neutral elsewhere at TG t/s 147.28 -> **151.62** / 231.33 -> **234.11**.
> Numerics untouched: an explicit floor 7 reads the same text on the r311 and r312 builds.  Record:
> `archive/work/rdna4-wmma-verify/LOW-BAND-2026-11-18.md`, `INVARIANTS.md` r312, `WORKLOG.md` 261118.005.

> **r368 amendment (issue #374, @mjohanning99): the dense Q5_K VDR-4 dot product, and an opt-in Q6_K MMQ
> band.**  Q4_K had a 32-element dense kernel (`vec_dot_q4_K_q8_1_vdr4_dense`, `VDR=4`) on RDNA3_0 while Q5_K
> stayed on the generic 16-element form, so one k-quant was 30-45 % slower than its neighbours at the decode and
> verify widths (the reporter: a 7900 GRE at `m 4096 k 14336`, Q5_K 36.5 µs at n = 1 against Q4_K's 22.6).
> **`vec_dot_q5_K_q8_1_vdr4_dense`** is that kernel plus the `qh` fifth bit (Q5_K shares Q4_K's scale/min layout):
> the two 16-element chunks of a call belong to the same two sub-blocks, so each sub-block's 16 products go
> through ONE integer chain before its single scale/convert/fma (pure reordering of the MoE `VDR=4` kernel's two
> half-chains — identical scale, identical `d8`, `|dot1| <= 16*31*127` times a 6-bit scale < 2^22, exact).  It is
> the default on RDNA3_0; RDNA4 can opt in with `-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4` (`ENVIRONMENT.md` §14), exactly
> as Q4_K's.  Host side (`get_vdr_mmvq_dense`, the dispatch case) is block 10; the row count is block 08.  Measured
> on this box's gfx1100 (7900 XTX) 27B UD-Q4_K_M: Q5_K **33.01 / 44.57 / 81.15 / 115.09 -> 22.23 / 27.20 / 51.08 /
> 70.21 µs** at n = 1 / 2 / 5 / 8 (-33..-40 %), the model's own Q5_K shapes -29 % at n = 1, Q4_K and Q6_K
> (controls) inside 0.5 %.  **Greedy text moves once on RDNA3_0** (the K partition; `GREEDY-PURITY.md` §111, 2 of 6
> prompt arms unchanged, a Q8_0 model byte-identical) — `gfx1201`/`gfx1151` untouched.  Width purity holds
> (`test-logits-width-probe` PASS on f16/q8_0/bf16 at P = 512 and 3584) and `gate-prefill-logits.sh` reads
> 0.000000 / 100.000 % (it is not a prefill kernel).  End to end: tg128 **+0.85 %**, `llama-batched-bench -npl
> 1,4,8` **+0.9 / +3.4 / +14.7 %** at B = 1 / 4 / 8, MTP decode neutral — a batched/verify win, because at one
> column a 27B model is DRAM bound while the µs/call figure is measured cache-resident.
>
> **r378 follow-up: the RDNA4 half of that flag is measured now** (this repo's box is gfx1201; the entry above used
> to read "unmeasured on RDNA4"). `m 4096 k 14336` µs/call, VDR 2 -> VDR 4: **41.7 -> 27.9 at n=1 (-33.2 %),
> 48.6 -> 32.9 at n=2 (-32.4 %), 57.9 -> 36.9 at n=3 (-36.3 %), 76.4 -> 48.5 at n=5 (-36.6 %), 94.9 -> 66.1 at
> n=8 (-30.5 %)**, the k=5120 decode shapes -24..-29 %, k=2560 -19..-23 %, every n >= 128 inert; `tg128` **+0.6 %**
> and `llama-batched-bench -npp 512 -ntg 128` **+0.7 / +2.5 / +6.4 %** at B = 1/4/8 on 27B UD-Q5_K_XL; op oracle
> 92/92 in both arms with the same max error and the greedy text identical on the prompt probed.  It stays opt-in.
> The shape `m 640 n 512 k 2560` is **bimodal in both arms** (~45/~56 µs), so a single A/B there reads a false
> +-25 % — `ENVIRONMENT.md` §14 carries the warning.
>
> **`GGML_CUDA_Q6K_MMQ=1` (opt-in)** extends RDNA3_0's MMQ ceiling for Q6_K from upstream's 128 to block 06's MMB
> floor (512), where upstream dequantises and calls rocBLAS.  Not the default: on this box the swap is a wash
> (+-0.2 % pp4096 at `-ub 256/384`) and its prefill KLD against the rocBLAS arm is 0.005112 / 96.01 % — outside the
> gate's absolute limits — while the reporter's GRE measures it at 297 -> 161 ms of Q6_K GEMMs (+6.2 % prefill).
> Above 512 tokens the switch is inert (block 06's MMB tile takes Q6_K first, `GGML_CUDA_GCDBG=1` shows 0 cublas
> GEMMs at `-ub 512/1024`).  `ENVIRONMENT.md` §30; record `archive/work/issue-374-kquant/`.

> **r378 amendment (issue #374, contributor PR #386 / `@DanoPTT`): the dense Q6_K VDR-4 dot product.**  The Q6_K
> counterpart of r368's Q5_K form, and the third member of the same family (`-DGGML_HIP_RDNA4_Q6K_DENSE_VDR4`,
> default **off**, next to `-DGGML_HIP_RDNA4_Q4K_DENSE_VDR4` and `-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4`).
> `vec_dot_q6_K_q8_1_vdr4_dense` takes 32 elements per call: the four `ql` ints a call reads are 16 consecutive
> bytes, so their low nibbles are one 16-value sub-block and their high nibbles another (same `bq8_offset`,
> `scale_offset`, `vh_shift` and q8_1 int group), and each sub-block's 16 products go through ONE integer dp4a
> chain before its single scale multiply and float fma (`|dot| <= 16*32*127 = 65024`, times `|scale| <= 128`,
> < 2^24 — exact).  The -32 offset reuses `vec_dot_q6_K_q8_1_impl_mmvq_vdr2`'s one-byte-table
> `__builtin_amdgcn_perm` lookup.  `GGML_HIP_Q6K_DENSE_VDR1` still wins over it and the MoE entry keeps
> `VDR_Q6_K_Q8_1_MMVQ_MOE` = 2, so the flag changes the dense kernel alone; the host VDR and the dispatch case are
> block 10.  **This is the verify band the 2026-09-12 dense VDR=4 revert was about, and this kernel does not lose
> it** — it is not the formulation that was reverted.  Measured on gfx1201/Linux/ROCm 10.2 at the 27B shapes
> (`m 4096 k 14336` µs/call): **41.99 -> 33.86 at n = 1 (-19.4 %), 38.9 -> 33.9 at n = 2 (-13.1 %), 47.0 -> 33.8
> at n = 3 (-28.0 %), 61.4 -> 42.2 at n = 5 (-31.3 %), 84.4 -> 53.9 at n = 8 (-36.2 %)**, the k = 5120 decode
> shapes -10.8..-15.2 %, and the lm_head shape plus every n >= 512 inert (DRAM-bound).  That last point is the
> honest end-to-end: `tg128` **flat** (a Q6_K 27B decodes at ~584 GB/s, i.e. at the card's roof), MTP `draft-mtp`
> **+1.6 %**, `llama-batched-bench -npp 512 -ntg 128` **+0.2 / +0.3 / +6.9 %** at B = 1 / 4 / 8 — which is why it
> ships opt-in and the default text does not move.  Oracle: `test-backend-ops -o MUL_MAT -p type_a=q6_K` 71/71
> with the **same** max error as the VDR-2 arm, PPL identical to 4 dp chunk for chunk, MTP acceptance 0.49755 ->
> 0.50825.  Record: `archive/work/rdna4-q6k-dense-vdr4/`.

**Dense Q6_K VDR is upstream's now, on every arch (r170).**  The block's own per-arch gate
(`#if defined(RDNA4) || defined(RDNA3_0)` → VDR=2, upstream's VDR=1 elsewhere) went away with the
`6050b467c` re-base: upstream #30517 (`2744e48d1`, "faster MMVQ for low-bit types") made
`VDR_Q6_K_Q8_1_MMVQ` 2 unconditionally, so the macro arrives as *context* and RDNA3_5 (gfx1151) moved
1 → 2 as a side effect.  That is measured and kept: gfx1151 Qwen3.8 Flash-Next Q5_K (13 dense Q6_K
tensors incl. the lm_head) is within noise of VDR=1 at B=1/B=4 and at `tg128 @ d16384`, and **+1.2 % at
batched B=8**; width purity is unchanged (`plain == draft-mtp`, `n_max` 3 and 7 byte-identical).  Greedy
text *does* move against a pre-#30517 build — that is the documented association-order class, not a
defect.  `-DGGML_HIP_Q6K_DENSE_VDR1` restores the VDR=1 order for a consumer that owns an
output-identity gate across that base bump (see `ENVIRONMENT.md` §14 and `GREEDY-PURITY.md` §68).  The
MoE-expert VDR is per kernel (`GGML_CUDA_MMVQ_MOE_DENSE` collapses it to the dense VDR off
RDNA4/RDNA3_0) and is untouched.

**Purity.**  **This block changes decode numerics on every backend** — same real-number result, different
fp32 addition order.  Read `GREEDY-PURITY.md` §§1-9 before touching a VDR value: stock bits then require
re-cutting the set without this block (it is no longer the last patch, so it cannot be dropped with a
one-line edit).  A PPL run before/after is the gate: it must be **unchanged**.

---

## Block 08 — fused kernels (including the fused MoE gate+up+GLU)

**What it is.**  The CUDA fusion layer: matchers in `ggml_cuda_try_fuse` plus the kernels they dispatch to,
each one replacing a small chain of standalone launches, all constrained by the rule that a fused path
must be **bit-identical** to what it replaces at the widths it serves.

**Contents.**

* **A one-warp narrow `RMS_NORM` for RDNA2 (r334, contributor PR #338).**  `norm.cu`: for `ncols <= 128` the
  plain (non-`vec`) path launches **one warp per row** (`rms_norm_f32<.., 32, 4, ..>`) instead of 128/256
  threads; lane `tid` owns the columns `tid + k*WARP_SIZE` (k = 0..3), keeps them in registers so the row is
  read once, and adds the four warp sums in the order `block_reduce`'s cross-warp butterfly adds them (the
  5-step warp butterfly over lanes 0..31, of which only xor 2 and xor 1 carry a non-zero term, i.e.
  `(s0+s2)+(s1+s3)`; with a 256-thread launch warps 4..7 are exactly `+0` at these widths) — so the result is
  bit-identical to both wide launches and the default grouping is unchanged.  The narrow branch lives inside
  `#if defined(RDNA2)` (compiled in the RDNA2 device pass only) and the dispatch asks
  `GGML_CUDA_CC_IS_RDNA2(cc)`, so no other arch can reach it; `GGML_CUDA_RMS_NORM_NARROW=0` is the A/B arm.
  A `has_dst16 = false` specialization also drops the `dst16` branch for the plain `(dst16 == nullptr &&
  store_f32)` launch.  Contributor, Radeon Pro V620: `RMS_NORM` `[128,16384]` 79.3 -> 25.5 us f32,
  77.8 -> 16.6 us bf16; `test-backend-ops RMS_NORM*` 234/234 in the default, `NARROW=0` and `VEC=1` arms.
  The identity relies on the compiler contracting `x*x` into the first butterfly add exactly as it does in
  the wide form (writing the square as `fmaf(x, x, 0.0f)` changes the bits) — re-check the bytes after
  touching those loops or the toolchain.  `ENVIRONMENT.md` §7.4.
* `mmvq.cu`: the dense `ncols == 1` K-split alignment, the fused dense gate+up+GLU, and (r93) the
  **RDNA3_0 per-shape `nwarps`** (`Q4_0/Q4_1/Q5_0/Q5_1` narrow at every row count, `Q8_0` narrow for
  `2048 <= M <= 8192`), forwarded to every fusion that reproduces a dense weight launch
  (`GREEDY-PURITY.md` §19 addendum).
* `mmvq-rdna-params.cuh` (r368, issue #374): **the RDNA3_0 verify-band row count for Q5_K and IQ4_XS.**
  Both sat at 1 row per block while Q4_K and Q6_K took 2 (`calc_rows_per_block_weight`); with block 07's
  dense Q5_K dot product landed, two rows pay for both.  27B UD-Q4_K_M, `m 4096 k 14336`, µs/call:
  Q5_K `33.01 / 44.57 / 69.10 / 81.15 / 115.09 -> 22.23 / 27.20 / 41.61 / 51.08 / 70.21` and IQ4_XS
  `18.39 / 24.95 / 37.73 / 43.39 / 63.84 -> 18.40 / 22.06 / 30.51 / 34.84 / 47.37` at n = 1 / 2 / 4 / 5 / 8
  (IQ4_XS is flat at n = 1, as it must be: one row is one row either way).  **Bit-identical** — rows are a
  row-block decomposition, each row keeps its own accumulation — so this half moves no text on any arch.
  `GGML_MMVQ_RDNA3_Q5K_WEIGHT_RPB` / `GGML_MMVQ_RDNA3_IQ4XS_WEIGHT_RPB` override the count.
* `mmq.cuh` / `mmq.cu`: the fused MoE gate+up+GLU MMQ prefill (**`has_gate`**, the RDNA arm — upstream
  #29948's interleaved **`has_fusion`** arm ships beside it, NVIDIA-only, and `static_assert(!(has_fusion &&
  has_gate))` keeps them from ever being on together; r138), the routed-compact dispatch, `mul_mat_q_pair`,
  the FP4/gate precision contract, and the Q6_K compact-J path.
* **A fusion that stands down for one of the delivery's own fused paths must ask that path's DISPATCH
  predicate, never a weight-type test (r171, `TODO` #115).**  `mul_mat_q_pair` is the fallback owner of a
  gate+up pair: it must stand down on `ggml_cuda_mmb_supported_mmid()` / `_supported_mm()` (the predicates
  `ggml_cuda_mul_mat()`/`_mul_mat_id()` dispatch on, a strict superset of the fused-GLU one) and on nothing
  weaker.  The type-only helpers this block carried (`ggml_cuda_mmb_dense_will_take` / `_routed_will_take`)
  are gone: they stood the pair down for shapes MMB never claims (`T < mmb_min_t()`, `n_used > 64`, a `K`
  that is not a whole super-block count) and, worse, disagreed with block 10's BF16-only activation marking,
  whose whole point is that a preempted reader's F32 buffer was never written.  With the exact claim the
  priority chain is well defined: **MMB's fused GLU -> the mmq/mmvq triple -> `mul_mat_q_pair` (the
  fallback) -> the two plain muls**.  Measured neutral (gfx1151 pair == triple within noise and
  byte-identical text; gfx1201 inert), and the matcher now null-checks both nodes' source slots because it
  runs on every graph node — the first cut segfaulted on gfx1151 loading Flash-Next at `-ub 256`.
  `GGML_PAIR_ROUTED_OFF` is the routed half's A/B arm.  **Chain hygiene (r172):** this block's
  `ggml_cuda_graph_optimize` also called `_routed_will_take` at one site, and r171 removed the helper from block
  06 — so blocks 08 and 09 no longer compiled as intermediate trees (the call site was only deleted later, by
  block 10's dispatcher move; found by walking the ladder instead of `--changed-from`).  That call site now asks
  `ggml_cuda_mmb_supported_mmid()` (its four arguments are the following `MUL_MAT_ID`'s), so every block builds
  again; the **tip tree is unchanged**, because block 10 deletes the whole region.  `GREEDY-PURITY.md` §69,
  [`../benchmarks/2026-10-29-mmb-pair-ownership.md`](../benchmarks/2026-10-29-mmb-pair-ownership.md).
* **The routed fused-gate arm takes `ids`; the dense arm's `!ids` assert must not gate it (r161, issue #241).**
  `ggml_cuda_mul_mat_q`'s `if (fusion)` preamble carried upstream #29948's dense precondition
  (`gate && !ids && !bias && !scale`) after the r138 re-base, but the same function serves this block's routed
  arm (`ids != nullptr`, `ggml_cuda_mul_mat_q_switch_type_gate`, no bias/scale) — so the MoE gate/up+GLU
  prefill fusion aborted on every config that reached it (`lfm2moe` server prefill on gfx1151; on gfx1201 the
  same triple is normally consumed earlier by `mul_mat_q_pair`, so `GGML_PAIR_OFF=1` is the repro).  The
  assert no longer names `ids`; bias/scale stay dense-only and a routed call can never reach upstream's dense
  interleaved kernel.  `GGML_CUDA_DISABLE_MOE_MMQ_FUSION=1` is the A/B arm: fused == unfused, byte-identical
  greedy text and prefill-logit KLD -0.000000 / 100.000 % top-p.  `GREEDY-PURITY.md` §65.
* **A leaf `src` is not automatically a weight (r239, GitHub issue #287).**  `ggml_cuda_check_fusion_memory_ranges()`
  (this block's file) skipped every `src->op == GGML_OP_NONE`, but a scheduler copy of a **host-resident expert
  table** is a leaf in the COMPUTE buffer, and the allocator's last-use rule is computed on the unfused graph —
  so the fused gate+up+GLU could write the GLU output into the gate-weight copy it was still reading (NaN
  logits).  The leaf predicate is now
  `t->buffer == nullptr || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE`,
  applied here and at the rope-fwht matcher's leaf skip; it can only decline a fusion.  On the CLI repro arm the
  fused gate+up+GLU is bit-identical to the unfused chain, so the chain is the oracle
  (`193 chars 3fab4da87774` vs the pre-fix `58 chars 793107d73635`), and the production text/speed do not move
  (+0.7 % `pp512`, -0.06 % `tg128`).  `GGML_CUDA_FUSE_TRACE=1` (WARN, so `-lv 2`) prints
  `FUSE_TRACE ALIAS <dst><-<src>/<copy|node>@<n>` per declined class.
  [`../benchmarks/2026-11-09-issue-287-fusion-leaf-copy.md`](../benchmarks/2026-11-09-issue-287-fusion-leaf-copy.md),
  `scripts/gate-fusion-alias-copy.sh`, `INVARIANTS.md` r239,
  [`../upstream/fusion-range-leaf-copy/`](../upstream/fusion-range-leaf-copy/README.md).
* `moe-weighted-reduction.cu`: the MoE weighted-down reduction (+ column-blocked band epilogue).
* `norm-gated.cu`: the narrow-row RMS norm (`ncols <= 256`, `rows >= 4096`, 8 rows per 256-thread block)
  and its sigmoid-gated form (`RMS_NORM -> MUL(w) -> MUL_MAT -> SIGMOID -> MUL`, the qwen4exp /
  bailingmoe3 per-head gate); the entry point that dispatches it lives in block 10, together with the
  r225 aliasing guard the pre-dispatch owes (`GGML_CUDA_DISABLE_NORM_ROWS=1` is the A/B switch,
  `GGML_CUDA_NORM_ROWS_DEBUG=1` the diagnostic).  The plain matcher clears the match struct's `pre` field and the
  gated matcher writes it only on success (r238, GitHub issue #285 -- a declined SILU-gated match used to leave a
  gate index behind for the plain match); the file's r225 and r238 amendments are recorded under block 10.
  `scripts/gate-norm-rows-alias.sh` is its gate.
* `norm.cu` / `quantize.cu` / `unary.cu`: `rms_norm`→Q8_1 folds, the verify-band q8_1 cache, scale-unary,
  norm-rows, the conv1d/PLE fusions and the shared-expert down gate.
* **The shared-expert down epilogue ROUNDS on its own, and the ISA is the only instrument that sees it (r371,
  GitHub issue #377).**  `shexp_down_gated_q8_0` replaces `MUL` (down·gate) → `ADD` (moe_out) → `ADD` (residual)
  with one epilogue, so it owes **three** roundings.  It wrote `__fmul_rn(sum_down, gate_sig) + moe_out +
  ffn_residual`, and HIP contracts that into `v_fma_f32` / `v_fmac_f32` — `__fmul_rn` is not a barrier
  (`GREEDY-PURITY.md` §102.2) — i.e. one rounding where the chain has two, with a comment above it claiming
  the opposite.  The fix uses the file's own exact helpers (`mmvq_mul_rn` / `mmvq_add_rn`, inline-asm
  `v_mul_f32_e32` / `v_add_f32_e32` on HIP, `__fmul_rn`/`__fadd_rn` elsewhere — the terms CUDA already had),
  hoisted out of the hyper-connection kernels that carried them, so `mul`, `add`, `add` each round.  **Every one
  of the 32 instantiations (4 nwarps × 8 ncols) contracted the same way, so decode == verify was never at
  risk**; the comment's claim was what did not hold.  Nothing usual can see the defect: same-seed greedy text
  is byte-identical (`2f79e37ca208` short / `a2cdef23588f` prose, on a 3-GPU `-sm tensor` arm and a 1-GPU
  host-expert arm) and the canonical prefill-logit point reads **0.000000 KLD / 100.000 %**, because the
  fusion only arms at ≤ `MMVQ_MAX_BATCH_SIZE` tokens and a batched prefill therefore runs the epilogue only on
  its small tail ubatch.  At `-ub 1`, where every token takes it and 512 sequential steps amplify a 1e-7 shift,
  the same pair reads mean KLD **0.001354 / 98.431 %** — real, and rounding-level.  So the gate is the emitted
  ISA (`scripts/gate-shexp-down-gate.sh`: all 32 instantiations, store-anchored), plus the census it needed
  anyway: **`GGML_CUDA_SHEXP_GATE_DEBUG=1`** prints one `SHEXP DOWN GATE <out> ncols=N exact=1` line per fused
  launch (600 on a 4-token 35B-A3B Q8_0 run, **0** with `GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1`).  Rate is flat
  (pp512 1663.7 vs 1651.2 t/s, tg128 63.2 vs 64.3, inside this box's ±2 % band).  **A verify-band arm is not
  blind**: `gate-server-arms.sh`'s two-slot DFlash arm on 35B-A3B Q8_0 moved once with this change (r370
  `50f29e574939 a56117e02dcf` / 0.60741 0.69106 → r371 `10050d7d1b2f df3deb00c56b` / 0.59559 0.60000,
  deterministic on each build), so its anchors are re-recorded — the K-partition precedent (§111.2), a reference
  move and not a defect.  `DIAGNOSTIC.md` §32;
  `MANIFESTS.md` gate 48; `benchmarks/2026-11-27-shexp-down-epilogue-rounding.md`.
* **The rms_norm reduction order is a numerics selector, not a knob (r145, issue #229).**
  `ggml_cuda_rms_norm_vec()` (`common.cuh`) is the single selector; `rms_norm_f32`'s dispatch and every
  kernel documented bit-identical to it consult it (`hc_combine_norm_f32`, block 11, takes it as a launch
  argument).  The **default is the pre-#29720 strided scalar reduction** — the reference every recorded
  MTP/acceptance number and the decode-band fusions were built on; upstream #29720's **float4** grouping
  (which the r127 re-base made unconditional) is `GGML_CUDA_RMS_NORM_VEC=1`.  The float4 path is worth
  **+1.0-2.7 % prefill and ~0 % decode**, but it moves MTP draft acceptance by a payload-dependent amount
  (issue #229: −7..−9 % tg on the reporter's box; +0.7..+1.3 points here on the default arm, and
  0.611 vs 0.792 acceptance, −18 % t/s, with the SSM decode fusions disabled) and it makes the fused norm
  kernels *approximate* (0.0005 mean KLD at `-ub 1`, where the contract says 0; exact on the default).
  Rule and evidence: `GREEDY-PURITY.md` §60,
  [`../benchmarks/2026-10-26-rms-norm-float4-ab.md`](../benchmarks/2026-10-26-rms-norm-float4-ab.md),
  `ENVIRONMENT.md` §7.5.
* **The Q8_1 quantize cache's identity and its source guard (r132).**  The cache is keyed by the **root**
  tensor's identity but the arena is filled from the (possibly offset) **view** pointer, so an offset view
  stored its rows under the root identity and a later op with the same root and the same canonical row
  layout could take them.  Every key walk that reaches the cache now stops at the **first pointer change**
  (this block: the four `mmvq` sites and the unary `mul_q8_1` site; block 10 adds its own GLU site), so
  offset-free views keep the shared root entry and an offset view gets its own entry.  `q8_1_src_range_ok()`
  (block 08's `common.cuh`) validates the source read range against the root buffer's allocation before
  every `quantize_row_q8_1_cuda` / fused gated-Q8_1 launch: a compute buffer reallocated under a
  still-matching cache entry used to fault (`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`) or silently read
  reused memory, and now aborts loudly with the layout logged.  No knob; `GREEDY-PURITY.md` §55.  Not
  reachable on the maintainer's model set (0 offset-view keys in 14336-60416 key walks per config across
  seven configs on gfx1201), so it is a correctness fix for configurations the delivery does not run.
* `topk_moe`: the fused MoE router, made bit-identical to the softmax→argsort→get_rows→norm chain
  (`GREEDY-PURITY.md` §31) with a sorted-key argmax and a stable tie-break.
* The **RDNA3_5 single-token-only fusion skip** (the dense GLU and the weighted-down tail are not
  decode/verify bit-identical), `GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS=1` as the A/B.
* `ggml_backend_cuda_buffer_set_tensor_2d`'s **model-load staging** (r116, TODO #90): a `-sm tensor`
  load uploads one tensor at a time through a pinned gather buffer, and it used to
  `cudaMallocHost`+`cudaFreeHost` that buffer on **every tensor**.  A 27B Q8_0 at 3 devices does it 678
  times — measured in one `rocprofv3 --hip-trace` pass as 2.2 s of `hipHostMalloc` + 1.1 s of
  `hipHostFree` of a ~10.7 s load — so the staging buffer is now **one grow-only buffer per device**
  (bounded at 64 MiB retained; a larger tensor keeps the one-shot allocation) and the load drops from
  **12.7 s to 9.5 s** on that model (678 -> 5 allocations).  It is a byte-for-byte move of the same
  bytes on the same stream with a stream sync before reuse, so greedy text is unchanged; measured at
  2 and 3 devices on the dense 27B and Flash-Next GSQ `-ncmoe 48`.  `GGML_CUDA_STAGE_PIN=0` restores
  the per-call allocation.

**r201 (issue #265): the SSM gate/beta fusion computes the chain's softplus, verbatim.**  `ssm_op_softplus`
is now `(x > 20) ? x : log1pf(expf(x))` -- the same expression as `unary.cu`'s `op_softplus`, the node the
fusion replaces.  It was `logf(1.0f + expf(x))`, a different rounding, so the fused path was not the chain at
the widths an MTP verify batch runs (0.000562 KLD at `-ub 4`, and it moved the target's greedy text); the
r183 gate's `--ub 1` arm could not see it because at one token the SSM pre-scan fusion owns those nodes on
qwen3.5/3.6/3.8.  `GREEDY-PURITY.md` §81.

**r202 (issue #263, TODO #130 closed): the switch has two arms, so the fused value is the reference.**
`GGML_CUDA_FUSE_GATE_BETA_VERIFY` gates **only the verify band** — `mmvq.cu`'s predicate is
`ne[1] == 1 || (fuse_gate_beta_verify && ne[1] <= MMVQ_MAX_BATCH_SIZE)`, so the decode arm at one token is
unconditional.  A `=0` arm therefore compares the fused kernel (W=1) against the chain (W>=2): on gfx1100
that read `maxdiff 0.138` (`7def98c5` fused vs `5e1cbbb4` chain) before the softplus fix and reads 0 now, on
the same build, with `--ub 4` at `-0.000000 / 100.000 %`.  The pre-fix **default** build was the same fused
kernel at *every* width, i.e. width-uniform and wrong — which is why the defect looked like a kill-switch
artifact and why the default arm's own MTP acceptance moved with the fix (r202: pre-fix 977/710
`sha=eca29f334d6a`, post-fix 988/704 `sha=152af1d9feb7`, both arms identical).  Record:
`benchmarks/2026-11-01-kill-switch-arm-130.md`.

> **r226 amendment (issue #277): the four `get_rows` launches ask the grid-stall pad, and the `GET_ROWS` op
> oracle gains the shapes that reach them.**  `getrows.cu` was the one kernel family in the tree with a
> grid-stall shape and no pad call (`mul_mat_vec_f`/`mul_mat_vec_q_ksplit`/`mul_mat_vec_q_moe` in block 07/08,
> the FA stream-K fixup and the GDN q/k norm pair since r217 all ask it).  All four launches — the vec float
> copy, the plain float copy, the sub-block dequantizing path and the super-block k-quant path — are a
> grid-stride over y, so an extra block row either copies nothing (`i00`/`i` starts at or past the row bound)
> or merely re-partitions the same super-blocks between blocks (`ib += gridDim.y`): every element is still
> computed exactly once, by the same arithmetic.  The pad is taken on **y** because x is the gathered-row index
> (`i10 = blockIdx.x` reads `src1`), and it is guarded by the y clamp and by the helper's new refusal: one extra
> y row adds `grid.x` blocks, so a row count that is itself a multiple of 256 (the `getrows` site sees
> `grid=(16384,1,1)` in a MoE expert-cache remap) is declined instead of padded for nothing.  **No performance
> claim**: the reporter measured no stall at their 768-block shape, which matches `INVARIANTS.md` r217 fact 1
> (the stall is a fixed ~10 us, hidden above ~2048 blocks) — this is coverage of the launch site, not a win.
> `tests/test-backend-ops.cpp` gains four `GET_ROWS` cases so the padded launches are checked against the **CPU**
> reference on every run: `F32 512/8/1/be1=256` (`(1,1,256)`, the vec branch — only an F32 src0 reaches it,
> because `ggml_get_rows` always returns F32 and the vec copy needs `src0_t == dst_t`), `F32 1002/8/1/be1=64`
> (`(1,4,64)`, the plain float branch) and `Q4_0 2048` / `IQ4_NL 1024` with `be1=64` (`(1,4,64)`, the two
> dequantizing branches).  `scripts/gate-grid-stall-pad.sh`, `INVARIANTS.md` r226, `WORKLOG.md` 261106.015.

**Knobs.**  `GGML_CUDA_DISABLE_FUSION` (master), `_DISABLE_MOE_MMQ_FUSION`, `_DISABLE_MMQ_ROUTED`,
`_DISABLE_TOPK_MOE_FUSION`, `_DISABLE_CONV_FUSION`, `_DISABLE_NORM_ROWS`, `GGML_CUDA_TOPK_SORTED`,
`GGML_CUDA_FUSE_GDN_GATE`, `GGML_CUDA_FUSE_Q8_1_VERIFY`, `GGML_CUDA_MMVQ_RDNA3_SMALL_M`,
`GGML_CUDA_SCALE_UNARY`, `GGML_PAIR_OFF` / `GGML_PAIR_DENSE_OFF` / `GGML_PAIR_ROUTED_OFF` / `GGML_PAIR_2X`,
`GGML_CUDA_Q8_1_ARENA_FREE_OLD`,
`GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS`, `GGML_CUDA_STAGE_PIN`.  Block 10 adds the rest of the `_DISABLE_*` / `_FUSE_*`
family (the qwen4exp/GDN fusions); the full catalogue is `ENVIRONMENT.md` §7.

**Purity.**  Every fusion carries the same requirement: one arm across `W = 1..8`, and — because some
matchers fire only at one width — the fused kernel must reproduce the standalone launch at that width
(`GREEDY-PURITY.md` §§39, 42, 25).  The `nwarps`/VDR choice is part of the reduction order: a
shape-scoped value must be forwarded to *every* kernel that reproduces that launch.

**Gates.**  `test-backend-ops -o MUL_MAT`/`MUL_MAT_ID`, the width probe on a MoE model, and the
stock-relative `llama-batched-bench -npl 1,4,8` arm.

---

## Block 09 — host-resident MoE: iface, scheduler, expert cache, staging rings

> **r379 amendment (promotion of `archive/work/state-stage-per-device/`): the SPLIT PLAN — one description of a meta
> buffer's geometry, and a NULL-defaulted iface member that lets a caller give every copy a destination it owns.**
> A batched state copy used to read into ONE device's pinned allocation at that allocation's row pitch; the pitch is
> what makes a device's slice of a row a strided copy.  The frontend cannot compute the packing that removes it (the
> geometry is this block's), so this block exposes it and then consumes its own description:
>
> * `ggml_backend_split_piece` + `ggml_backend_buffer_get_tensor_split_plan()` are **appended** to the buffer iface
>   (`NULL` = one whole-window piece, so no backend had to learn about it and every existing backend keeps its
>   behaviour).  The struct is **direction-agnostic**: `dst_*` is the CALLER's contiguous blob, `src_*` the DEVICE's
>   slice, plus `device`, `n_rows` and the `mirrored` flag.  **A piece's `dst_off` is relative to the window the CALL
>   named, never to a caller's outer offset** — a consumer that composes several plans (a ragged write asks for a head
>   row, whole rows and a tail row) must re-base each by `plan_offset - caller_offset` (`INVARIANTS.md` r379).
> * `ggml_backend_meta_split_plan()` is the ONLY walk of `axis` / `n_segments` / `nr[]` / `ne[s*n_bufs+j]`: the read
>   (`get_tensor_impl`) and the write (`set_tensor`) consume it through one helper, so the direction is stated once
>   (`mirrored`: a read takes the named device, a write fans out to EVERY device — writing only `device` left the
>   other copies stale, measured as torn text on a hybrid model whose recurrent state is mirrored).  ~341 lines of
>   duplicated walk became ~120.  The ragged ends of a write are the plan's geometry too (one one-row plan per ragged
>   row, clipped), and `ggml_backend_meta_split_reader()` exposes one device's slice + simple backend.
> * **Kept and named as NOT geometry**: `SPLIT_AXIS_PARTIAL` (every device holds the same numbers and the caller's are
>   their SUM, so a write divides by the contributor count — the plan distributes bytes, it does not scale them) and a
>   fused tensor's tail zero-fill (a write *policy* that zeroes bytes the caller did not ask for, inside the first 512
>   bytes of each device chunk, restricted to the shape that relies on it).
> * **The oracle**, `tests/test-backend-meta-plan.cpp` (ctest): 26 CPU-only cases over 2 and 3 devices ×
>   column/row/deep splits × segments+repeats × `Q8_0` × sub-windows × MIRRORED, each in **both** directions — the
>   pieces must tile the window exactly once (full coverage AND no byte written twice), stay inside the reading
>   device's slice, and reproduce the bytes the buffer's own `get` AND `set` produce, driven by a device-dependent
>   pattern.  It is a byte oracle, not an arithmetic one, which is what makes the plan the reference.  It found that a
>   windowed write to a row-split 2-D tensor was impossible (fixed), and — in review — a whole-row sub-window that used
>   the plan's window-relative `dst_off` as an offset into the caller's blob, so a window starting mid-row wrote the
>   wrong rows (fixed; no state window is mid-row, so nothing else could see it).
> * The appended member is **explicit in all 19 `ggml_backend_buffer_i` initializers in the tree** (15 files) rather
>   than left to C++ zero-init, so no backend gains a `-Wmissing-field-initializers` warning.
>
> Verified: `test-backend-meta-plan` 26/26; `gate-meta-seg-drain` PASS (90 drains, one text over 4 loads); the
> prefill-logit gate KLD **0.000000** / same-top-p 100 %; `validate-set.sh` green.  Records: `WORKLOG.md` 261129.001,
> `INVARIANTS.md` r379, the campaign's `README.md`/`HANDOVER…md` §11.

> **Amendment 2026-11-28 (`common/common.h`): `uses_dft()` names EVERY model-drafting speculative type —
> `draft-dflash2` and `draft-lilicorr` were missing.**  `uses_dft()`/`has_aux()` (this block, 2026-10-21) gate the
> draft model's load, its context and the draft reserve; upstream **#32016** (`32bdc3a89`, 2026-11-14, re-based at
> r328) introduced both *types*, and the re-base extended `need_n_rs_seq()` — twenty lines below in the same struct —
> but not `uses_dft()`.  Consequence, measured: `--spec-type draft-dflash2 -md <head>` loaded **no drafter at all**
> (only a WRN, "no enabled speculative type drafts with a model"), so such an arm silently measures `--spec-type none`;
> `wip/prefill-decode-arms-v2` recorded exactly that on 2026-11-24 ("`none` == `draft-dflash2`") and the finding was made
> in `archive/work/state-stage-per-device` (r378) while building a speculator arm.  The fix adds both types and a comment that
> the list and `need_n_rs_seq()` must move together (a new model-drafting type goes in both, one change).
> **Verified at the tip**: `--spec-type draft-dflash2 -md <DFlash2 head>` now loads the drafter and reads
> `draft acceptance = 0.95833 (23 accepted / 24 generated)` — identical to the `-md`-alone auto-detect arm, same greedy
> text (`sha c79283fa2303` on both) and the same text as the plain no-drafter arm; `--spec-type none -md <head>` still
> ignores the drafter with its one WRN, and a run with no `-md` is unchanged.  `draft-lilicorr` takes the same path but
> has **no arm on this box** (no LiliCorr head to load — `TODO`) .  No gate moved: this is a predicate over
> already-shipped implementations, and `validate-set.sh` (checksums, fresh-tarball strict apply, optional artifacts,
> the file-set reconciliation) is green on the amended set.

> **r381 amendment (GitHub issues #388 / #389): the staged fill is priced by its OWN rate, and a link that cannot
> keep up carves nothing.**  The transport policy priced a fill with the 512 MiB H2D bandwidth calibration, which is
> the link's ceiling; a fill moves one ~2 MiB DMA per host run of experts and serializes them, so two boxes 8 % apart
> on the ceiling fill 1.5x apart (19.4 / 11.6 GB/s here against the reporter's ~7.9) and that decides the transport.
> This block now carries the probe (`ggml_cuda_device_h2d_fill_gbps`, 5 pinned 2 MiB copies, median, its own line at
> load) and the zero-carve verdict it feeds (`slab_transport_fill_keepup`), together with the region's release for a
> gather-only run; block 10 owns the layout the verdict produces, block 12 the selector lines.  Knobs
> `GGML_SCHED_STAGE_FILL_GBPS` / `_MIB`, kill switch `GGML_SCHED_STAGE_FILL_KEEPUP=0`; gate
> `scripts/gate-stage-keepup.sh` (MANIFESTS gate 10, r381); record `benchmarks/2026-11-29-stage-fill-keepup.md`.
>
> **r369 amendment (promotion of `archive/work/flash-next-prefill/`): the H2D staging transport is a PIPELINE, and the
> scheduler now chooses between it and the gather by MEASUREMENT.**  Folded in from the campaign as one layer over
> the blocks whose territory it touches (09 gets the scheduler, the cache engine and the iface; 10 the slab/region;
> 12 the rest of the scheduler sweep and the CPU/RPC rows; 15 the iface row lists and the GTT prefill comments —
> each of which is noted at its own block).  What this block now carries:
>
> * **The pipeline replaces the slot ring.**  One to three buffers, each sized once from the graph's largest
>   host-weight set; buffer *k* is filled on the copy stream while split *k-1* computes, the split consumes it
>   **in place**, and the buffer is released the moment its compute is enqueued (the event fires when the kernels
>   have actually read it), so the fill for *k+3* goes into the same buffer.  `GGML_SCHED_PIPELINE` (=0 disables),
>   `GGML_SCHED_PIPELINE_BUFS` 0-3 (`GGML_SCHED_STAGE_SLOTS` is the alias the released block documents; 0 =
>   GATHER), and the depth is otherwise the expert cache's residency rule (below).  Names follow the mechanism
>   throughout: `sched_pipe_*`/`pipe_*`, `stage_region`/`stage_used`/`stage_slots`/`stage_requested`, the
>   `slab_stage_*` device hooks and `ggml_cuda_transport_bufs` (`staging ring` and `slab_ring_*` are gone from the
>   code; the comments that still say "ring" are upstream/P4 history).
> * **The stage-vs-gather SELECTOR** (`GGML_SCHED_STAGE_SELECT`, `GGML_SCHED_STAGE_EXPOSE_US`): above the cache's
>   decode/verify band the transport is decided by the host EXPOSURE — the bytes the gather would pull over the
>   link per token, against a calibrated 38 µs/token crossover (per device, from the measured H2D bandwidth) —
>   rather than by a percentage of residency, which is not the discriminator (Flash-Next stages at 51 % while the
>   35B gathers at 56 %).  `GGML_SCHED_DEVGATHER=0` (never gather) and `1`/`force` (the historical arm) stay as
>   the two controls, and they act on **both** tiers.
> * **The Meta (tensor-split) transport is reachable and selectable.**  The selector no longer refuses a backend
>   without backend slots: a backend with `stage_input` is an eligible transport at the same depth/region
>   authority.  Measured 2 cards `-sm tensor` (GSQ-IQ3_XXS 89k, `-ub 8192`, `-lme mirror --lazy-mode off`):
>   **staged +8.1 % at 40 % coverage, +3.4 % at 60 %, −2.1 % at 80 %, tie at ~100 %**, crossover ≈70 % (the rule
>   predicts ~78 %).  What that tier does NOT get yet is fill-ahead and the in-place consume — both structural
>   (the Meta drain consumes every pending entry per `graph_compute`, and the in-place redirect is measurably
>   wrong for an offloaded expert table) — and that is `wip/tensor-split-stage-overlap/`.  **The transport is
>   selectable whatever the policy is: a future change that reintroduces "the gather owns that tier" is a
>   maintainer decision, not a tuning edit.**
> * **The cache's residency mirrors** (`moe_cache_resident_bytes`, `moe_cache_residency`, the `moe_cache_residency`
>   iface member and the Meta sum over its children) are O(1) atomics maintained beside `g_arena_bytes`, because the
>   selector needs a lock-free read (the cache calls INTO the slab with `g_mutex` held).  The one path that cleared
>   `t.slots` without the accounting now calls it, and the exit census re-derives both mirrors and WARNs on drift.
> * **`moe_cache_stage_ready` is RETIRED** (no tombstone): the pipeline's fill lands in place, so the D2D-era
>   trade it encoded does not exist, and it had had no scheduler caller since the pipeline replaced
>   `sched_stage_issue`.  `moe_cache_in_place` is RESTORED in the pipeline's split plan (all-or-nothing per split,
>   like the gather) — without it a fully resident identity table re-copied 61 GiB per 3049-token prompt.
> * **The fill's engine** (`MOE_HOST_POOL_STAGE_BULK`, `_MERGE_FLOOR`, both link-derived by default): a whole-table
>   fill becomes merged host runs by copy-engine DMA plus one kernel launch for the arena-resident experts (the
>   HYBRID), instead of a kernel walking 512 experts or the per-expert bounce.  Measured x8 28.7 GB/s hybrid
>   2440-2509 vs bulk 2343-2346; x16 51-55 GB/s hybrid 2458 vs bulk 2522 (+2.6 %).
>
> Verified (session 7/8 of the campaign): `gate-prefill-logits` KLD 0.000000 / top-p 100 % on the dense canonical
> and both host-expert shapes, `gate-host-pool` 59/59, `gate-kv-residency`, `gate-fused-probe-splits`,
> `gate-moe-promise`, `check-shlib-symbols` (VMM and `GGML_HIP_NO_VMM=ON`), the four-axis MTP protocol on f16 and
> q8_0 (8/8 pairs byte-identical, MTP 1.9-4.4x plain), and the remote text identity on gfx1100 and gfx1151.
> `ENVIRONMENT.md` §31, `DIAGNOSTIC.md` §31, `INVARIANTS.md` r369.
>
> **r338 amendment: OPT-IN `-of tp-ffn-even` — an even FFN / shared-expert `-sm tensor` split — and the
> `--optional-features` tag layer it is the first entry of** (contributor PR #342, `@briansp2020`).  The meta split
> floors an FFN tensor's per-device share to granularity `lcm(blck_size,128)`, so a 640-wide expert set at **two**
> devices splits **256 / 384** and the light GPU waits in every MoE layer's all-reduce.  With the feature on (and
> no `-ts`, or an equal one, and a size that divides by the device count) the granularity drops toward
> `lcm(blck_size,64)` and the same shape splits **320 / 320**: **+7 % `draft-mtp` decode, +4 % prefill** on
> 2-device Flash-Next, +9 % prefill on the IQ4_NL shape, ~1 % at 3 devices (`gpt-oss-20B` 2880-wide:
> 896/1024/960 -> 960x3).  The floor of 64 is MMB's (`K % 64`, else MMB declines the down); gate, up and down
> take `blck_size` from the down, so their split-axis boundaries stay identical and only the grouping changes; the
> host-expert slices follow, because the split state is the single source.
>
> **Why it is opt-in.**  The granularity IS the reduction's grouping, so enabling it moves the logits of every
> shape it reaches: on the delivery's own 2-device Flash-Next point mean KLD **0.0140** / same-top-p 96.47 %
> against the recorded base — 2.8x the prefill-logit limit, and *below* that point's own `-ub 4096` vs `-ub 3840`
> reordering control (**0.0152** / 96.52 %, base PPL +1.21 % against the change's +0.59 %).  A reordering and not
> a defect, but far above "rounding level", so the **default path is bit-identical** (`-0.000000 / 100.000 %`,
> text `c420dfe04c42` unchanged) and the feature is reached only by name: `-of tp-ffn-even`, or
> `LLAMA_TP_FFN_EVEN=1`, which is the same switch.  Inert below 2 devices, with an uneven `-ts`, and wherever no
> even split at 64 exists (Flash-Next at 3 and 4 devices; every 3-GPU shape the delivery validates).
>
> **`-of` / `--optional-features`** is the new, generic spelling for an opt-in switch that would otherwise be
> environment-only: a comma-separated tag list, `-of list` to print the tags, an unknown tag refused with the
> list, and `LLAMA_ARG_OPTIONAL_FEATURES` as the arg's own env form.  A tag ENABLES only (drop it to disable) and
> wins over a switch given at the same time; the table in `common/common.cpp` is the single place a tag exists,
> so a later first-class option deletes its row.  `ENVIRONMENT.md` §4 / §4.1; `GREEDY-PURITY.md` §104;
> `INVARIANTS.md` r338; gate `scripts/gate-ffn-even-split.sh` (`MANIFESTS.md` 37);
> `benchmarks/2026-11-21-ffn-even-split.md`; `WORKLOG.md` 261121.017.
> **r325 amendment: the MoE device gather's launch shape is sized for the PREFILL band (`MOE_GATHER_NSPLIT`).**
> `moe_cache_gather_host` launched `moe_cache_gather_kernel<<<n_experts * n_split, ...>>>` with `n_split = 8`, a
> constant chosen for the **decode** band's shape ("~64 concurrent blocks for the usual 8 routed experts").  A
> prefill ubatch routes essentially every expert of the table, so 8 left only 8 blocks per expert, each
> carrying a 0.6-1 MiB copy, and the copy was pipeline-limited rather than link-limited wherever the per-call
> volume is small.  `n_split` is now **32**, with `MOE_GATHER_NSPLIT` (1..256) as the A/B and bisect knob.
> Measured on the r325 tree (1 x R9700, gfx1201, `-b 2048 -ub 2048`, a 4932-token prompt, interleaved reps):
> Q8_0 at 84 % residency **2307.9/2307.2 -> 2480.8/2480.8 t/s (+7.5 %)**, Q4_K_M at an 8000 MiB arena
> **2414.6 -> 2470.4 (+2.3 %)**, and **neutral on a 3-device `-sm tensor` split (4125.8 -> 4141.4, +0.4 %)** --
> so it is a 1-GPU host-expert-tier win and never measured worse.  Greedy text is byte-identical
> (`572 chars sha=40e29c2b46b6`) and `gate-prefill-logits.sh --ab "MOE_GATHER_NSPLIT=8"` reads mean KLD
> **-0.000000 / 99.990 % top-p**: the gather only partitions the same bytes across more blocks, it does not
> reorder them.  `ENVIRONMENT.md` §2; `WORKLOG.md` 261120.002.
> **r345 amendment (GitHub issue #350): the gather's per-block routing SCAN is replaced by one used-expert
> BITMAP (`MOE_GATHER_MASK`), and `n_split` stays 32.**  `moe_cache_gather_kernel` is `n_experts * n_split`
> blocks and each one scanned the whole routing (`n_used * n_tok` ids) to learn whether its expert is routed, so
> a call paid up to `n_experts * n_split` redundant scans.  The copies shrink with `n_split`; the scans do not,
> which is why the r325 constant LOST at low residency: on the reporter's shape (Flash-Next IQ3_XXS, arena
> 21881.8 MiB of 40012.5 MiB host experts = 54.7 % residency) `n_split` 32 reads 1671.7 t/s against 1719.3 at 4
> and 1727.0 at 8, while r325 measured +7.5 % for 32 at 84 %.  `moe_cache_gather_mask_kernel` builds the bitmap
> in ONE pass (per-block shared-memory bitmap, one atomic per WORD) and every block reads one word, engaged when
> the scan volume it replaces (`n_experts * n_split * n_used * n_tok` ids) is at least `1e8` -- below that the
> pass is critical-path latency (-1.2..-2.3 % measured), so `n_split` 4-8 are exactly the pre-r345 path and the
> decode/verify band never adds a launch.  Measured on the released tree: **+3.6 to +4.4 %** prefill at 54.7 % residency
> (1676.5 -> 1748.5/1751.3, and 1669.4/1668.3/1674.5 -> 1740.8/1730.4/1720.2) and **+0.8 %** at 84 % (3732.5 -> 3737.2/3787.8), decode unchanged, greedy text
> byte-identical (`172 chars sha=de61b9b1bed7` / `206 chars sha=cf7f8b23f404`) and
> `gate-prefill-logits.sh --ab "MOE_GATHER_MASK=0"` reads mean KLD -0.000000 / 100.000 % top-p.  `n_split` 64 at
> 84 % residency goes from -8 % to +12 %, which localises the cost to the scan.  The bitmap buffer is allocated
> on first use and falls back to the scan if that allocation fails (so it is safe inside a capture).
> `ENVIRONMENT.md` §2; `INVARIANTS.md` r345; `GREEDY-PURITY.md` §104;
> `benchmarks/2026-11-22-gather-bitmap.md`; `WORKLOG.md` 261122.005.

> **r317 amendment (GitHub issue #294 closed): the decode band gets its own MoE-fusion census, and the
> fused-launch contract is `MIXED`-aware.**  `moe_cache_fusion_launched()` gained kinds **4 = mmvf** and
> **5 = mmvq**, counted in a new `g_dec_fuse[2][2]` / `g_dec_fuse_mixed` pair, and the exit report prints
> `decode MoE fusions: mmvf_glu=…/… mmvq_glu=…/… (in_place/staged) mixed_lanes=…` next to the prefill line.
> The prefill census could not say whether a DECODE fusion read the scheduler's copy or the arena, which is
> exactly the question issue #294 is about.  `moe_cache_repair_copy()`'s callers now include the fused
> readers (block 10's sites), so a promise a mid-graph eviction broke is re-filled for a fused launch too.
> `INVARIANTS.md` r317; the reporter's root cause and the shipped contract are in `WORKLOG.md` 261119.001.

> **r305 amendment (GitHub issue #323): a host-expert routed `MUL_MAT_ID` is offloaded at EVERY ubatch width.**
> `ggml_backend_cuda_device_offload_op()` relaxed the op into the decode band and left everything wider to the
> generic `GGML_OP_OFFLOAD_MIN_BATCH` (default **32**), so a **17..31-token** ubatch ran its routed MoE on the
> **CPU**: above the band (16 on RDNA4) the cache take-over did not apply, below 32 the generic threshold
> refused the offload.  In this tier the generic threshold's premise is false twice over -- the GPU arm uploads
> no whole table (the cache serves the routed set from the arena/pool or streams only the non-resident experts
> through the pool's coalesced read engine) and the CPU arm reads the **same bytes** out of the pageable model
> mapping, one page fault per 4 KiB.  The rule is now: `op == MUL_MAT_ID` and the expert bank is in the
> delivery's host tier (`ROCm_Host` pinned master or `ROCm_HostMap` pageable master) -> offload, whatever the
> width (`GGML_MOE_HOST_OFFLOAD=0` restores the old decision, A/B and bisection only).  Measured (Flash-Next
> GSQ-RCO IQ3_S, 2 x R9700, `-ncmoe 47 -lme 47`, cold page cache, a 19-token prompt, prompt eval): `-sm tensor`
> pool tier **2.4 -> 76.2 t/s** (31x), `-sm layer` **2.5 -> 80.5**, `--host-experts pinned` -- the cheapest CPU
> arm there is, the experts are already in RAM -- **58.7 -> 70.7 (+20 %) on a 9950X3D**, `MOE_EXPERT_CACHE_MIB=0`
> (a whole-table upload is the GPU arm) **1.1 -> 7.9**.  A 436-token prompt is unchanged in both arms
> (442.2 / 435.2), so the rule closes exactly that window; greedy text at the affected width is byte-identical
> across both arms and to the all-VRAM build.  A plain CPU-buffer expert bank ("--override-tensor 'exps=CPU'",
> the tier bypassed) keeps the generic threshold, and the APU GTT store is a device buffer type that never
> reaches this decision.  Numbers, reproduction and the shapes that are *not* affected:
> `benchmarks/2026-11-17-issue-323-host-expert-offload.md`; `ENVIRONMENT.md` §2 (`GGML_MOE_HOST_OFFLOAD`),
> `INVARIANTS.md` r305 items 1-3.

> **r296 amendment (`TODO` #330): the split-state cache's pre-warm walk can no longer be stranded by a version
> switch.**  The walk fills the cache version that is current when it starts, and a nested lookup of a tensor
> whose cached bytes had changed SWITCHED the version -- every entry the walk had already filled became
> invisible, and when the switch landed on the root's own lookup (after the walk) the whole walk was stranded
> and `calculate_split_state` descended the `src` chain (~10 frames per layer; the r291 stack overflow at a
> token-split ubatch below 128 tokens).  A version is only a performance mechanism (an entry is valid iff its
> key is present and the tensor's raw bytes are identical), so the fix makes one walk fill one version: the
> tensor's own resolution runs **before** the walk, and while the walk runs a nested lookup **erases its own
> stale entry and computes into the current version** (`ss_pin`) instead of switching.  Measured: recursion
> depth **1** on every arm (temporary probe, including the multi-shape `-p 24,48,64,80,112,160,256,512` sweep in
> one process), `GGML_META_SS_VERIFY=1` clean, and every shape r291 recorded as a crash runs clean.  `-sm tensor`
> text is unchanged (qwen4exp 2 devices `97a8c2a4929b`, 27B 3 devices `db556809f0e6`, 4B `6541eadb9041`).
> `scripts/gate-host-pool.sh` 56/56, `gate-prefill-logits.sh` 0.000697 / 98.784 % (the r295 values).  Record:
> `benchmarks/2026-11-16-split-state-walk-and-mlock.md`, `INVARIANTS.md` r296 items 1-2.

> **r292 amendment (`wip/arena-steady-sizing`, promoted): the expert arena is settled against the capacity a
> prefill -> decode drop returns.**  The cache sized itself once from `ggml_cuda_slab_arena_total()` while the
> wide (prefill) compute view was live, so its fill was `mapped - (narrow + ring + wide)` and shrank as `-ub`
> grew; the count was then latched and a deficit layer deliberately never revisited, so the band the drop
> returned was never given to the tables.  Measured loss: 4.9 of 23.4 GiB at `-ub 16384`, 11.2 of 22.8 GiB at
> 32768.  At each drop the per-layer count is scaled by the capacity ratio (growth only, no table scan, capped
> at each layer's expert count), **demand-gated at the FIRST drop** on the marginal persisted decode-band prior
> mass the offered growth buys (`MOE_EXPERT_CACHE_STEADY_MIN_GAIN_PP`, default 1.0 pp).  A saturated split or a
> tiny growth leaves the band and is byte-identical to the old behaviour (2-device `-sm tensor` 0.44 pp,
> `-sm layer` 0.14 pp, `-ub 2048` 0.50 pp); a short arena takes it (1 x R9700 **+8.2 %** at `-ub 16384`,
> **+31.9 %** at 32768, partial pool **+36.8 %**; 24 GiB `gfx1100` **+19.5 %**), miss traffic -39 / -70 %.  The
> achieved count is sticky per layer with the capacity it was achieved at, so a two-slot decode/prefill
> transition re-arms at the achieved count and only a capacity that GROWS re-derives it (no ratchet, no
> oscillation; coherent, no non-uniform layer).  Kill switch `MOE_EXPERT_CACHE_STEADY_REARM=0` is bit-for-bit
> the old behaviour; the threshold is the tuning knob above.  Text and MTP acceptance byte-identical;
> `scripts/gate-host-pool.sh` 54/54; `scripts/gate-prefill-logits.sh --ab "MOE_EXPERT_CACHE_STEADY_REARM=0"`
> KLD 0.000000 / top-p 99.990 %; `llama-batched-bench -npl 1,4,8` neutral.  `ENVIRONMENT.md` (both knobs),
> `INVARIANTS.md` r292 items 8-10, `WORKLOG.md` 261115.005/.006.  The staged candidate moved to
> `archive/work/arena-steady-sizing/`.

> **r285 amendment (`TODO` #326 closed): the loader's staging ring note states the LIFETIME it relies on.**  The
> `upload_backend()` note about a Meta device (this block's) said only that the event proxy "fans a record out to
> every simple device, so the staging ring below still gets its backpressure".  It now also says why that makes
> the ring slot SAFE to reuse: each of the `n_buffers = 4` slots has one event, the chunk loop synchronises slot
> N's event **before** reading into slot N, and the Meta backend's `event_record` records on **every** simple
> device's stream (its `event_wait`/`synchronize` waits on all of them) -- so the async `set_tensor_async` arm's
> "the caller's source outlives the queued copies" precondition holds by construction for this caller.  Comments
> only (+6 lines); `INVARIANTS.md` r285 carries the finding.  The r285 tree delta is this note plus block 10's.

> **r275 amendment:** `tests/test-backend-tensor.cpp`'s buffer-type mock lists the appended
> `get_compute_margin_pct`/`alloc_buffer_usage`/`get_compute_chunk_bytes` entries (`NULL`, i.e. the value they already
> had) -- the `-Wmissing-field-initializers` cleanup for the field this block adds.

> **r273 amendment: a released upload's pages are DROPPED, not merely unmapped.**  `LLAMA_LOAD_RELEASE_MMAP`
> already unmapped a device-bound tensor's range after its H2D; it now also issues
> `posix_fadvise(POSIX_FADV_DONTNEED)` on that range (POSIX half, in `llama_mmap::impl::unmap_fragment`).  The
> unmap is what makes the drop legal -- `fadvise` skips pages that are mapped into any process, which is why the
> pages were previously left to reclaim -- and the tensor is read exactly once and never again, so those pages are
> pure overhead next to the device copy.  Measured on a 4.3 GiB model: peak `Cached` during load **5.15 GiB with the
> release off against 1.99 GiB with it**.  It changes no read transport (a mapped upload stays mapped and fast) and
> never touches a host-expert tensor (those are not released).  `WORKLOG.md` 261112.009, `INVARIANTS.md` r273 §2.

> **r245 amendment (GitHub issue #294, hardening): `moe_cache_shrink_arena()` syncs the devices before it
> frees, and a stand-down clears `identity`.**  The MoE kernels receive the ARENA ADDRESS AS A KERNEL
> ARGUMENT (the fused redirect repoints `data` at the arena) and the compute is asynchronous, so freeing a
> table arena while a kernel still reads it is a device use-after-free — `stand_down_table_locked()` and
> `moe_cache_release_arena()` both pay `moe_cache_sync_devices_locked()` for exactly that reason (measured,
> in this file's own comment: `mul_mat_vec_q_moe` faulting on an address inside a just-freed arena).
> `moe_cache_shrink_arena()` was the third release path and did not, so it now does.  It has no callers
> today, which is why it must not be the one that forgets: a future caller would inherit the fault.  Both
> bulk paths also set `t.identity = false` for every table they stand down, so a released table cannot
> advertise the fully-resident fast path through a stale flag (every consumer already re-checks
> `t.arena != nullptr && t.slots > 0`, so this is defence in depth, not a behaviour change).

> **r235 amendment (PR #283, `overdoingism`): a host split input above the pinned ring's snapshot limit is
> copied synchronously.**  `ggml_backend_sched_copy_input`'s `host_src && dev_dst` branch hands the split backend
> the caller's **live** host pointer via `set_tensor_async`; the CUDA backend snapshots that through its pinned
> ring only up to `GGML_BACKEND_ASYNC_SNAPSHOT_MAX` (**1 MiB**, r90/block 10), and above it the `cudaMemcpyAsync`
> reads the source when the stream reaches it.  The buffer that bites is a CPU split's output written **in place**
> — the token embeddings when `token_embd` is on the CPU (`CPU_Mapped`: `model.input_embed` / `node_1`,
> **41,943,040 B** per 2048-token ubatch, 10,485,760 B at `-ub 512`), rewritten by the next ubatch's CPU split —
> so a queued copy could read the next ubatch's bytes, or a torn mix, and corrupt the prefill from layer 0 on.
> The branch now takes the existing **synchronous fallback** for a non-weight host input above the limit, which is
> what upstream ggml does for every host input; ≤1 MiB keeps the ring snapshot and a host **weight** (partial
> offload, host expert master — never rewritten in place; where the delivery does rewrite one its own staging ring
> owns the ordering) keeps the asynchronous copy at any size.  The limit is now one `#define` in
> `ggml-backend-impl.h` (`GGML_BACKEND_ASYNC_SNAPSHOT_MAX`) used by the scheduler, with this block's
> `GGML_CUDA_ASYNC_INPUT_MAX` (block 10) defined from it so the two cannot drift.  `GGML_SCHED_ASYNC_LARGE_HOST_INPUT=1`
> is the kill-switch (A/B and bisection only).  **Cost, measured here** (same binary, kill-switch A/B, 27B
> `pp2048`, 4 alternating starts/arm): 1 GPU `-ub 2048` **−0.17 %**, `-ub 512` **−0.30 %**, 3 GPU `-sm layer`
> **+0.08 %** — inside the arm spread.  **No shipped CLI config was corrupting**: r234 and r235 prefill logits are
> byte-identical (0 of 1,013,178,324 B at `-ub 512`), and so are the default and an `AMD_SERIALIZE_COPY=2` arm —
> this closes a **latent** hole (the third instance of the r35/#87 / r90 bug class) that needs something queueing
> large device-to-host work between prefill ubatches.  Records: [`../WORKLOG.md`](../WORKLOG.md) 261107.013,
> `INVARIANTS.md` r235, `ENVIRONMENT.md` `GGML_SCHED_ASYNC_LARGE_HOST_INPUT`.
>
> **r215 amendment: the host pool's MIRROR fill and its pinned BACKING.**  Two costs in the pinned L2 pool
> that only a **mapped** load pays, both found by asking why `--load-mode mmap` reaches `listening` 1.6x later than
> `--load-mode none` on the same model (Flash-Next IQ3_S, `-ncmoe 48`, cold page cache, 1 device: 26.3 s against
> 16.7 s).  Neither arm does more *work* — both move the same 48 GiB of host-expert weights into RAM.
> **(1) The fill.**  A pool that covers a whole tensor is a **mirror**: its memory is one contiguous
> `n_experts * host_bytes` allocation and the GGUF expert layout is expert-major at the same stride, so the whole
> mirror is **one sequential read of the tensor** (slot `e` == file offset `file_offs + e*host_bytes`) instead of one
> `host_bytes` `memcpy` per heat-ranked slot out of the demand-faulted model mapping.  48 GiB went **10.8 s -> 7.4 s**
> (4.5 -> 6.5 GB/s, the rate the direct load gets) and it stops faulting a second 48 GiB into the page cache that
> cannot be kept beside the pinned mirror.  The order is content-free here (every expert is resident either way); a
> partial pool keeps the heat-ranked path.  `MOE_HOST_POOL_BULK=0` is the A/B arm.
> **(2) The backing.**  `cudaHostAlloc(Portable|Mapped)` pins page by page, so pinning the 48 GiB mirror cost **5.4 s**
> — and pinned a zero page for every 4 KiB page that the fill then overwrote.  The pool is now an anonymous
> `mmap` + `MADV_HUGEPAGE` region pinned with `cudaHostRegister(Portable|Mapped)` **after** the fill (~1 ms plus a pin
> folded into the fill's own page allocation), released with `cudaHostUnregister` + `munmap` in block 12's
> `pool_free_locked`.  `Mapped` is required: `Portable` alone leaves the region unreachable by an in-place cold read
> (a GPU page fault), which is why the two vendor headers gained the `cudaHostRegisterMapped` mapping.  The
> release pairing is not optional — `cudaHostUnregister` alone does **not** return the pages on this stack (the pin
> is tied to the VMA: `archive/work/host-expert-eager-push/` P4 §5), and a pool SLOT is index bookkeeping inside that
> one allocation, so recycling never pins or unpins (144 register / 144 unregister over a run with 35 559 slot
> fills; `AnonHugePages` 48.97 GiB -> 0 at teardown).  `MOE_HOST_POOL_ALLOC=portable` restores the r214 shape.
> **Gates** (r215, `gate-prefill-logits.sh --ab` on the host-expert arm): mean KLD **0.000000**, same-top-p
> **100.000 %** — the two arms are bit-identical at the logits; same-seed greedy text identical at 1 and 2 devices;
> `-npl 4/8` batched within noise (B=8 tg 121 vs 118 t/s, no sign of the r210 multi-slot collapse); MTP prose
> `-n 2000` acceptance **0.64545 (1318/2042) / mean len 2.94** in both arms with prefill 999.7 vs 984.0 t/s (the
> archived 1-device registered-source prefill regression, P4 §5d, is **not** reproduced); `llama-batched-bench`
> at `-c 16384` segfaults on this model in both arms (pre-existing, workload/model limit, not this change).
> Records: [`../WORKLOG.md`](../WORKLOG.md) 261104.008, `INVARIANTS.md` r215, `ENVIRONMENT.md`
> `MOE_HOST_POOL_ALLOC` / `MOE_HOST_POOL_BULK`.
>
> **r214 amendment: the draft reserve's `compute` term is a measured FLOOR, not a flat tier.**
> `common_draft_reserve_estimate()` charges `weights + kv + compute + slack` to the slab's `aux` reserve, and its
> `compute` term was a 512/768 MiB tier measured at `-c 16384`.  The draft context's compute buffer is not a constant:
> it is read back MEASURED (`sched_reserve`'s per-backend size) and grows with the draft's **context** in 256 MiB lumps
> — 0.75 GiB at `<= -c 65536` up to 1.75 GiB at `-c 262144` on the field config (1.25 on one device at 204800) — so
> the estimate was 2-3.5x short at any context that config is run at, which is what put the slab's narrow-2 region
> across its mapped extent (`TODO` #143).  It is now the measured minimum (768 MiB, +256 above a 4096 ubatch) and
> deliberately stays a floor: an over-estimate cannot be reclaimed by `slab_extend` on a full box, and a shortfall now
> costs only a bounded arena yield that block 12's pin maps.  Records: [`../WORKLOG.md`](../WORKLOG.md) 261104.007,
> `INVARIANTS.md` r214.
>
> **r210 amendment: the tier is one pinned per-expert pool, laid out as the arena's complement and then
> mirrored residents.**  `-lme auto|N` is the budget (`--host-experts pinned|pool` are deprecated shorthands):
> `auto` spends the whole host expert set on the pool when it fits `MOE_HOST_LIMIT_FRAC` (80 %) of `MemAvailable`
> — the pool is then a **mirror** of it and the tier behaves as `pinned` while prefilling faster — and keeps the
> historical `MOE_HOST_POOL_FRAC` layout otherwise (the not-fitting band: page cache / `O_DIRECT`, nothing hard
> pinned).  `-lme N` spends N GiB on the pool: complement first, then the arena-resident experts in heat order
> while capacity lasts.  A pool-resident expert is read in place by any device's kernel
> (`MOE_HOST_POOL_COLD_MULTIDEV`).  Measured at 2 devices, byte-identical text: prefill **1318** against a pinned
> master's 1105 (+19 %), decode 69.8 vs 71.9 (n=300) and 82.5 vs 82.9 (n=2000) for the same 18 662 MiB pinned.
> Records: [`../WORKLOG.md`](../WORKLOG.md) 261104.001, `INVARIANTS.md` r210,
> `wip/host-expert-eager-push/{P5-RESULTS,P6-POOL-REGION}.md`.
>
> **r211 repair + amendment: a covering pool is a complete cold source, and this block's tree builds on its
> own.**  Two things.  (1) The eager take-over's completeness guard bounded a pool-backed table by the
> **arena** (`t.slots < n_used * n_tok`), because `table_cold_ok()` is false for a pageable master — so at
> `llama-batched-bench -npl 8` (8x8 = 64 routed ids against 56 slots) **every routed op declined** and the run
> read the pageable mapping: tg **49.2 against 270.5** for a pinned master.  `pool_covers_table()` now exempts a
> pool that covers the tensor (every expert is pool-resident, so `id = n_res_slots + slot` is valid for all of
> them — the pinned master's own property) and the guard is
> `!table_cold_ok(t) && !pool_covers_table(t) && t.slots < n_used * n_tok`.  Measured at 2 devices: `-npl 8`
> **1829.5 pp / 270.3 tg** (pinned 1262.8 / 276.5; the pre-r210 tree 1266.4 / 273.0), `-npl 4` 1759.0 / 193.6,
> and the whole-coverage pool arm (`-lme 64`) 1820.1 / 271.4.  A **sub-complement** budget keeps the bound
> (`-lme 8` at `-npl 8`: 50.4 tg — `TODO` #141).  (2) The r210 fold had put this block's r210 **uses** ahead of
> the definitions blocks 10/12/15 own, so **blocks 09, 10 and 11 did not build** (a spliced
> `pool_rerank_from_tally_locked` body, `t.n_slices`, `heat_prior_t`, a block-12 iface entry, and the loader's
> `plan_host_expert_placement`/`llama_host_experts_mode_apply`/1-arg `host_expert_buft`).  Each early tree now
> carries the pre-fold body or a **hoisted definition**, and where the hoist would need a block-12-only backend
> API (`ggml_backend_dev_moe_host_master_buft`) the pinned host buft is the one answer until that API lands —
> honest for an intermediate tree, and the **tip tree is byte-identical** (`e2089b13`) before and after.
> `gate-per-block-build.sh --changed-from 27271aa91`: 5/5.  Records: [`../WORKLOG.md`](../WORKLOG.md) 261104.002,
> `INVARIANTS.md` r211, `archive/work/host-expert-eager-push/`.

**What it is.**  Everything that makes `-ncmoe`/`-cmoe` (and `--host-experts`) fast and safe without
fitting the whole model on the device: a pinned host master, a per-op H2D staging ring, a scheduler that
can hand an op to a host-resident table, and the MoE expert cache that keeps the hottest experts in
whatever VRAM is left.

**The decode band no longer reads the routing back to the host (r203, PR #266, `briansp2020`).**  The
eager hook pays a device synchronize per routed op to get the routing onto the host (`input_backend`'s sync
plus the ids readback's own sync), runs the residency policy and uploads the slot remap.  A new iface member
(`moe_cache_remap`, appended **last**; NULL in the meta, cpu and rpc backends, so `-sm tensor` keeps the
eager path) is offered the split input *first*: a kernel maps the device routing through a per-table
expert -> slot map into that table's `remap_dev` (`slots + e` = cold, read in place from the pinned master)
and writes the routing into mapped pinned memory; the policy consumes that routing at the **next** call and
re-uploads the map only after a residency change.  One launch serves a layer's tables (gate / up / down)
when they were served the same routing tensor on the same stream.  Every expert is read from the same bytes
as before -- an arena slot, or the same pinned master the cold read already used -- so the output does not
change: byte-identical greedy text (35B-A3B `-ncmoe 40` and gpt-oss-20b MXFP4 at 128 and 1000 tokens,
including a 2048 MiB arena under eviction pressure; pinned and `--host-experts pool`; a 2-slot server over
slot switching), MTP acceptance identical to five decimals (0.76089 = 1397/1836, `acc per pos` identical,
`-n 3000`; R axis 0.83340 = 2141/2569) and prefill KLD **0.000000 / 100.000 %**.  Worth **+8.4 % TG**
(60.6 -> 65.7 t/s), +2.4 % on the MTP arm, +14.1 % / +9.2 % at `-npl 4` / `-npl 8`.  `GGML_MOE_DEVREMAP=0`
restores the eager path.

**r221 (`TODO` #269): the remap reaches a tensor split and a covering host pool.**  Two scope changes, each
with its own measurement on this box (35B-A3B Q8_0 `-ncmoe 40`, byte-identical text throughout):

1. **The Meta backend forwards `moe_cache_remap`** to each simple device with that device's simple tensors
   (`check_only` answers for ALL devices, then one committing pass), exactly as it already forwards
   `moe_cache_update`/`take_over`/`gather`.  Nothing is shared: each device holds its own arena, slot count,
   map and lag buffer, and the cold half of the map is expressed with *that* device's slot count.  This is
   where the win is biggest, because the eager path it replaces synchronizes the WHOLE meta backend once per
   routed op: **+9.9 %** at 1 GPU (57.6 -> 63.3 t/s, `-sm tensor` == `-sm layer`), **+16.1 %** at 2 GPUs
   (64.0 -> 74.3) and **+28.4 %** at 3 (59.4 -> 76.3) at `MOE_EXPERT_CACHE_MIB=8000`; +5.0..6.0 % on
   `llama-batched-bench -npp 64 -ntg 128` at `-npl 1/4/8`, and +5.3 % under `--spec-type draft-mtp` with a
   bit-identical acceptance (0.75655 = 693/916, mean len 3.26).  Before this the member was NULL, so
   `-sm tensor` was inert by construction.
2. **A host pool that COVERS its tensor is a cold source**, so the cold id is `slots + pool slot` instead
   of `slots + e`.  That is the default `-lme auto` layout on a mapped load ("a pinned per-EXPERT pool of
   the whole host expert set (a MIRROR)"), which previously took the eager path for want of a cold encoding
   even though every expert was pool-resident: **+9.9 %** (57.6 -> 63.3 t/s) on that config.  A
   **sub-complement** pool (`-lme N` below the set, any `MOE_HOST_POOL_FRAC` below 100) still declines every
   offer (`0 of 3840 served`), because a device-side map cannot express a miss whose expert is neither in
   the arena nor in the pool; so does a covering pool with `MOE_HOST_POOL_COLD=0`.

The freshness invariant #269 named is now structural: `dr_pool_ok` is latched ONCE at sizing (a captured
graph needs a per-shape-constant take-over), and a covering pool's expert -> slot map is **write-once after
sizing** -- the demand path never evicts a resident, and `pool_rerank_from_heat_locked` now returns before
any bookkeeping for a covering pool (its `want` list is every expert, so it was already a no-op; saying so is
what makes the invariant checkable).  `keep_all` in `expert_host_src` additionally never retires a slot for a
mirror, so a resident expert cannot lose its slot.  `devremap_prep_locked` re-counts the LIVE slots
(`slot_state == 1`, so a retiring slot does not count as coverage) on every map rebuild and declines rather
than emit an id it cannot resolve.

Gates for the r221 scope: prefill-logit KLD **0.000000 / same-top-p 100.000 %** (data movement only), MTP
acceptance bit-identical, `test-backend-ops -o MUL_MAT_ID` 931/931, `scripts/gate-host-pool.sh` 18/18,
`check-gpu-faults.sh` clean.

Scope by construction (`devremap_ok_locked`): a cold source for EVERY expert (a pinned master via
`table_cold_ok`, or a covering host pool via `dr_pool_ok`), one unsplit table (`n_slices == 0`), no identity
table, `t.device == device`, the decode/verify band (`ne[2] <= band`) and only after `g_sized` (the eager
path primes, sizes and re-primes).  **The invariant to keep is that the map is rebuilt from `slot_dirty` on
every slot mutation** -- fill, eviction, stand-down, slab eviction, shrink, device migration and re-arm all
set it, and `devremap_free_locked` runs with `free_table_buffers_locked`.
A stale map reads the wrong arena slot, and the `slots + e` cold encoding additionally depends on the slot
COUNT, so a slot-count change without a rebuild would read past the master.  `devremap_free_locked` bumps
`ggml_cuda_graph_mem_freed` (the map and lag buffers are kernel arguments of a captured graph).  The lag
buffer is guarded by a system-scope atomic flag (one block per job) or a per-table event (wider batches),
and the `dr_lag_n` counter is zeroed whenever the buffers are freed, so a stale lag can only perturb the
*policy*, never a read address.  `DIAGNOSTIC.md` §1.2 carries the r40 "removed, do not reintroduce" note
for the old device-*policy* family and why this is not it.

**`--host-experts pool` reads a pool-resident miss in place (r203, same fold).**  A pool-backed table has a
pageable master, so the in-place cold read stood down and every decode miss was an arena fill even when the
expert was already in the pinned pool (`colds=0` measured).  `MOE_HOST_POOL_COLD` makes such a miss cold from
its pool slot through the pool's device alias (cold id `n_res + pool slot`; `moe_cache_get_cold` returns the
pool base with the pool's channel stride and the table's row pitch), i.e. the same bytes the fill would have
copied.  Safe because the demand path never evicts a pool resident, a retiring slot (`slot_state == 2`) is
excluded, and the eager path it rides synchronizes the backend before the hook -- that sync is the guard, so
a change that removes it from the eager path must gate this path too.  Single visible device, single slice.
Measured: fills 21747 -> 15270, 8445 misses served in place, **+4.8 % TG** (57.6 -> 60.4 t/s), text
identical.  `MOE_HOST_POOL_COLD=0` restores the fill-every-miss arm.

Known scope limits (accepted, `TODO.md`): the pool-cold arm keys on `ggml_cuda_info().device_count == 1`
unless `MOE_HOST_POOL_COLD_MULTIDEV` (default on since r210) widens it, which is what a tensor split needs
-- and that switch is also the predicate the r221 remap's pool cold source rides.  `slot_state == 1` (LIVE)
is what counts as pool coverage everywhere: a slot retiring into the arena still has an index but cannot
serve a cold read.

**A host expert table's routing must be computed before the split that prunes its upload (r197, `TODO`
#129).**  `ggml_backend_sched_copy_input` prunes a host master's per-op upload to the experts the routing
selects, and that readback happens when the split's INPUTS are copied -- i.e. before the split computes.
This block looks for **any** `MUL_MAT_ID` consumer of the input inside the split (upstream only considers the
split's *first* node, and that generalisation is what lets one merged split hook the gate, up and down
tables), while the split pass only starts a new split for a host weight once the split already has an input
to reuse.  A config whose attention runs on the host (`-nkvo`) defeats that: the GPU split begins at the
attention output with no input yet, swallows the router chain and the routed op, and the readback then
returns the previous split's leftover memory -- `GGML_ASSERT(id >= 0 && id < n_expert)`, or, when a stale
word happens to land in `[0, n_expert)`, a **silent wrong-expert selection**.  Two parts, both here: when
the ids root (the `view_src` chain of `node->src[2]`) is a node of the split being copied, every
routing-dependent shortcut stands down (the pruned upload, the device gather and `moe_cache_update`) and the
general input path copies the whole table -- which is upstream's behaviour for that shape; and the split
pass starts the split AT such a routed op, after the router chain (`next_moe_layer` keeps one layer's routed
ops in the split that starts there), so the pruning and the expert cache keep working.  Measured on one
R9700, a 24-layer 128-expert MoE at `-ncmoe 24 -nkvo`: abort -> **24.6 t/s** (stand-down alone) -> **82.7
t/s** (both), against **176** with the KV on the GPU.  Text is byte-identical between the `-nkvo` and
default arms on bailingmoe3, 35B-A3B (also under `draft-mtp`), gpt-oss-20b, Flash-Next/qwen4exp and a dense
4B, and identical to the pre-r197 default arms.  The stand-down is also the invariant for the existing
multi-consumer case, whose in-range garbage ids would otherwise be silent.

**The verify batch of a multi-slot step is bounded by the band as a WHOLE (r153, issue #234).**
`LLAMA_SPEC_ALIGN` (block 02) makes every sequence that verifies in one step present the same row count, so a
batch is `n_drafting * (n_draft + 1)` rows.  The aligned depth is therefore bounded by
`band / n_drafting - 1` rows per sequence, read once from `llama_model_moe_cache_band()` after the target
context exists: two slots at depth 7 already fill the RDNA4 band (16), so a two-slot verify aligns to 7 each
rather than 15 each.  A sequence already deeper than that keeps its own cap -- the bound may only WIDEN a
shallow draft, never shorten a deep one, which is what keeps a single-sequence run bit-identical.  Measured
with the bound on 35B-A3B `-ncmoe 40`, 2 GPU: 116.2 -> 149.0 t/s (+28 %), split decode steps 58 -> 0.  The
value lives in block 09 because that is where the band API is (a block may not use a later block's symbol,
which the per-block build gate enforces).

**A band is answered only for a model with HOST-RESIDENT experts (r176, TODO #117).**
`llama_model_moe_cache_band()` used to consider `moe_host_expert_bytes` and then **fall back to
`model->devices`**; because the CUDA device hook is `moe_cache_enabled() ? moe_cache_max_tok_dev(dev) : 0`
and `g_enabled` is **true by default** (unset `MOE_EXPERT_CACHE_MIB` = AUTO), a **dense** model on a single
GPU — or any `-sm layer` run — answered **16** with no routed expert anywhere, against this function's own
"0 when the cache is not active" contract (a `-sm tensor` model was already 0, because the Meta device has no
band).  Two consumers then acted on a band that does not exist: `common`'s n-gram clamp cut a 64-token draft
to 15, and `align_draft_caps()` (block 12) bounded a multi-slot adaptive verify width to
`band / n_drafting - 1`.  The function now considers `model->moe_host_expert_bytes` alone, so it is empty
exactly when no routed expert is streamed from a host master (r97: a pageable CPU-only placement is
deliberately not accounted).  The device hook's `moe_cache_enabled()` gate is kept, so a slab-declined or
arena-released host-expert config still reports 0 (the r129 / TODO #96 case); `moe_cache_has_tables()` is
deliberately **not** used here, because tables register during the first compute, after
`llama_init_from_model`, which is exactly the r129 bug.  Measured (dense 27B UD-Q4_K_XL, 1 GPU,
`ngram-mod --spec-ngram-mod-n-max 64`, `prompts/recall.txt`, `-n 200`): **142.1 -> 186.8 t/s (+31 %)** with
the text byte-identical, and the pre-fix build's `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0` control reads 187.9, so
the whole delta is the clamp.  `-ncmoe` / `-cmoe` configs still clamp (verified incl. `-sm tensor`), and
`MOE_EXPERT_CACHE_MIB=0` still reports no band.  `WORKLOG.md` 261029.008.

**Contents.**

* **A device allocation budget, and an over-budget `--fit` that says so (r135, issue #219).**  Two things,
  both at the *decision* layer rather than in a kernel:
  * `GGML_CUDA_MIN_FREE_MIB` (opt-in, default `0` = off) is a device-wide free-VRAM floor inside
    `ggml_cuda_device_malloc`, the single choke point every device allocation shares: an allocation that
    would leave less than the budget free returns `cudaErrorMemoryAllocation` exactly like a driver OOM, so
    the existing fail-soft chain (arena shrink/release, pool flush + retry, FA staging stand-down) runs
    unchanged and the run ends with a message instead of consuming the last bytes.  It exists because a
    **Windows/WDDM** allocation that over-commits is *not* refused: it is paged into shared system memory and
    the loss surfaces later as `unspecified launch failure` or a bugcheck inside `dxgkrnl` (issue #219: a
    16 GiB 9070 XT, the 11.29 GiB GSQ-RCO-IQ3_S 27B + mmproj + MTP at `-c 65536`).  `cudaMemGetInfo` still
    reports the real budget there, so a floor below the card's usable VRAM keeps the process off that path.
    **Inert while the movable-boundary slab is armed** (the slab parks nearly all free VRAM by design), so an
    `-ncmoe` MoE run is unchanged; it is a *budget*, never a reservation.
  * `common/fit.cpp`'s failure path now prints an ERROR block with the arithmetic (projected vs. free vs.
    target margin, the shortfall, the context's MiB and MiB/1024 tokens) and the ways out, instead of the one
    `W common_fit_params: failed to fit params ...: n_gpu_layers already set by user to 99, abort` line that
    read as harmless.  It also distinguishes "lower `-c` by about N tokens" from "even the smallest context
    cannot make this fit, lower `-ngl`".  Nothing is changed automatically and nothing is refused: the
    numbers are the fit's own, and `--fit` still only adjusts arguments the user did not pin.
* `moe_cache_release_arena()` only reports a release when it actually freed bytes (r135): on a dense model
  it logged `released the MoE expert cache arena (0.0 MiB) ... (experts come from the host)` and returned
  true, which sent a reporter looking for an arena that does not exist (same class as r125's gated flat
  draft reserve, issue #216).
* `moe-expert-cache.cu` (~5.1k lines) + `.h`: the cache engine — arena sizing, per-layer uniform slots,
  the slot remap, the routed-MMVQ decode/verify band (`moe_cache_band`), admission/heat policy, the
  persistent cross-run heat map (`MOE_EXPERT_HEATMAP`) and prefill cache staging.
* **A re-arm is layer-uniform or the layer is stood down, and a returned arena range is never kept (r168,
  TODO #70).**  `moe_cache_rearm()` re-allocates what a slab boundary move evicted, to the slot count the
  sizing pass settled on.  Its retry loop could exit with a **mixed-slot layer** (it set
  `target = min(achieved)` on the last attempt and the loop ended, leaving freshly allocated tables at their
  own counts); the sizing pass forbids that -- the gate+up fused kernel seeds the gate lane from the **up**
  table's remap -- and answers it by disabling the cache, which a re-arm must not do (the graphs already
  reference the tables, and a late `g_enabled = false` desynchronises the MTP draft from the target).
  `moe_cache_rearm_layer_locked()` now converges a layer on ONE count (retrying at the largest count any table
  reached, halving when one cannot hold a slot) and, if the retries run out, stands the **whole layer** down
  -- never a mixed layer; a smaller-but-uniform count is accepted with a warning, and a final sweep re-checks
  the touched layers (the sizing safety net, made local).  Two invariants it relies on: a stand-down must
  clear `t.arena`/`t.arena_reserved` once the range goes back (a slab range lands on the slab's free list,
  where the work pool or another table can take it, while `alloc_table_locked()` reads a non-null `t.arena`
  as *already allocated* -- `stand_down_table_locked()` used to keep it, so a re-arm of an
  allocation-OOM-dropped table claimed slots in a range it no longer owned), and any path that frees a
  table's device buffer bumps `ggml_cuda_graph_mem_freed` (`moe_cache_evict_slab_range()` hands ranges to the
  slab directly, so it bumps for itself).  `MOE_EXPERT_CACHE_VALIDATE=1` reports both states
  (`MIXED-LAYER` = a role stood down and the served tables still agree; `NONUNIFORM-LAYER` = two different
  non-zero counts).  Record: `archive/work/todo70-rearm-wideaux/`.
* **The cache has an offline policy instrument, and two host-tally gaps are closed** (r110, TODO #61 P1/P3
  + TODO #64.1/.2/.3).  `MOE_EXPERT_TRACE=<path>` dumps the raw routing of every `mul_mat_id` for
  `scripts/moe-trace-replay.py`, which scores the shipped F-LRU, an oracle static top-f, a per-layer
  capacity quota and pass-start pre-admission against a real trace — the instrument the coverage campaign
  lacked (it had only an aggregate heat vector).  DECODE records come from the scheduler hook (ids
  already on the host); PREFILL records come from the device entry and pay one readback per op, which is
  legal because a prefill ubatch is never captured.  `pool_rank_from_prefill_locked` gives the
  `--host-experts pool` warm order the *device* prefill tally (the eager `prefill_count` never runs under
  the staged prefill, so the pool was warmed in expert-id order and `pool_rerank_from_tally_locked` was
  dead); and a fully-resident (identity) table's decode routing — invisible to every host tally — is now
  tallied device-side, **sampled and weighted** (`MOE_EXPERT_HEATMAP_DECODE_SAMPLE`, default 64).  The
  heat mirror is pre-allocated at sizing because the decode band is a captured graph and a `cudaMalloc`
  there aborts the capture.  The report gains **metric parity**: the resident set's covered mass of this
  session's routed mass, the global-top-f static bound at the same slot count, and (already there)
  expert MiB/token.  `moe_cache_observe` (dead, superseded by `moe_cache_heat_observe`) is removed.  No
  numerics change: same-seed text is byte-identical.  `WORKLOG.md` 261022.005.
* **The verify-width band clamp (r123, TODO #59).**  The arena serves a routed `MUL_MAT_ID` from VRAM only
  up to its decode/verify band (`moe_cache_max_tok_dev()`; 16 tokens on RDNA4, 8 on RDNA3/NVIDIA); above it
  `moe_cache_update_host()` returns false and the routed experts are streamed from the pinned host master on
  every step.  A speculative verify batch is `n_draft + 1` rows, and while `--spec-draft-n-max` is bounded to
  15 (a 16-row verify) by `LLAMA_SPEC_DRAFT_N_MAX_CLAMP`, the **draftless** n-gram speculators had no width
  bound at all (`ngram_mod.n_max` 64 / `n_min` 48 by default, the ngram-map family's `size_m` 48) — so the
  README's own `draft-mtp-adaptive,ngram-mod` pick put every ngram step outside the band on a host-expert
  config and lost 2.3x decode.  This block adds the `moe_cache_band` device query (appended to
  `ggml_backend_device_i`; CUDA answers `moe_cache_enabled() ? moe_cache_max_tok_dev(device) : 0`),
  `llama_model_moe_cache_band()` (the smallest band over the host-expert devices), and
  `common_speculative_clamp_ngram_n_max()`: `common_init_from_params` clamps an **enabled** n-gram
  speculator to `band - 1`, lowering `n_min` with it.  Clamped vs
  unclamped, 2x R9700 Flash-Next IQ4_NL `-sm tensor -ncmoe 36`, `prompts/recall.txt`, `-n 2000`: 168.3 vs
  73.9 t/s (`draft-mtp-adaptive,ngram-mod`), 160.2 vs 74.1 (`draft-mtp,ngram-mod`); the cliff is one row
  wide (159.2 t/s at a 16-row verify, 55.0 at 17).  **Not** applied to a device-resident model or the CPU
  expert path (band 0): there the wide draft is the win (378.7 vs 144.7 t/s).  `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0`
  restores the uncapped draft; a `draft.n_max` above the band warns instead of clamping (the 15 bound is a
  correctness one).  **Since r129 the clamp runs after `llama_init_from_model`, on the arena's real state
  (TODO #96, block 09 + block 10).**  the slab is only *armed* at model load — it is created or declines at the first compute-buffer allocation,
  which is inside the context's widest reserve.  Clamping on the model-load answer clamped a slab-declined
  config that runs the stock streaming path with no arena at all (issue #214's reporter class) and cost it
  the wide draft (2x R9700 control: 67.6 vs 52.2 capped t/s).  The deferral is free (the speculator is built
  from `params.speculative` much later) but it means the clamp can no longer refresh `cparams.n_rs_batch`:
  that field stays the **unclamped** safety bound, because it is the widest batch a partial rollback can
  land in (and floors the chunked-GDN threshold), while the slab's narrow verify reserve takes the
  band-limited width instead (`llama_context::verify_batch_width()`), so a live arena reserves exactly what
  it did before (measured: narrow floor 1024/1280 MiB and `identity fast path ON` 142/142, with and without
  the speculator; the arena arm still clamps `64 -> 15`).  A decline that happens *after* the context exists
  (an OOM-yield arena release) still leaves the draft clamped — `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0` is the
  escape.  The slab's decline messages now name every knob that can make it fit (`MOE_EXPERT_CACHE_MIB` /
  `GGML_CUDA_SLAB_MIN_ARENA_MIB` for the floor, `GGML_CUDA_SLAB_RING_MIB` for the H2D-ring hole,
  `GGML_CUDA_SLAB_RESERVE_MIB` for the reserve) and print the ring term it previously only mentioned.
  `GREEDY-PURITY.md` §50, `ENVIRONMENT.md` §3, `WORKLOG.md` 261024.002 / 261024.006 / 261024.010.
* **A band only exists where host experts do (r176, TODO #117).**  The clamp above, and the multi-slot
  alignment in `align_draft_caps()`, now see `0` for any model with no host-resident experts: see block 09's
  entry for the predicate, the measurements and the traps (`moe_cache_enabled()` is true by default with no
  table; `moe_cache_has_tables()` is the r129 bug and must not be used; the slab/arena state still gates it).
  `WORKLOG.md` 261029.008.
* **int64_t min/max in this file use local helpers, not `std::min`/`std::max` (r124, issue #217).**  With
  HIP on Windows (clang + the MSVC STL) clang's force-included `cuda_wrappers/algorithm` and the MSVC STL
  `<utility>` each define an inline `std::min<long long>`; `int64_t` is `__int64` there, the `enable_if`
  that makes clang's version win overload resolution is not part of the mangled name, and a translation
  unit that instantiates both fails to codegen with *"definition with same mangled name"* (r123 failed the
  reporter's Windows build in this file's host pass; r92 was clean, r112 introduced the first such call).
  `moe_cache_min_i64()` / `moe_cache_max_i64()` replace all three int64_t sites (the auto-arena floor and
  the heat-coverage bound here, and block 10's tables-registration slack guard).  Behaviour is unchanged —
  greedy text is byte-identical on the dense and host-expert arms, prefill-logit KLD 0.000000, MTP
  acceptance 0.73881 — so any NEW int64_t min/max in this file must use the helpers, and a rebuild of a
  HIP TU that adds one would reintroduce the Windows failure.  `WORKLOG.md` 261024.004.
* **Whole-table identity placement (r117, TODO #93).**  A table takes the decode band's identity fast
  path only at its FULL slot count (`t.slots == t.n_experts`); one slot short is not "almost" — it takes
  the remap path and pays the per-token routing readback like a table with no arena at all.  Each table's
  arena is rounded up to the slab arena unit, so a budget that is "just enough" in aggregate lands one unit
  per table short and **every** table drops off the path: measured on the field config (GSQ `-ncmoe 48
  -sm tensor`, 3 devices, plain decode) `MOE_EXPERT_CACHE_MIB=13800` → arena 40845.1 of 40925.0 MiB,
  0/432 identity, **46.7 t/s**, vs `15000` → 432/432, **65.0 t/s**.  `alloc_all_locked` now prefers
  whole-table identity: when at least 96 % of the layers can hold their full slot count, those layers get
  full residency and the coldest few are dropped to 0 slots (an existing, supported state: they run through
  the scheduler's host copy) instead of spreading the shortfall.  The drop is capped at ~4 % of the layers
  (a dropped layer is not free — 1 of 48 is +27.6 %, 6 of 48 is −30 %), placement never exceeds
  `MOE_EXPERT_CACHE_MIB`, and it is bit-identical: same text and bit-identical MTP acceptance
  (`MOE_EXPERT_CACHE_IDENTITY_PREF=0` restores the uniform placement).  `WORKLOG.md` 261023.002.
* `ggml-cuda.cu`: the **op-offload H2D staging ring** (three invariants: prefill is never graph-captured,
  the width gate is floored at 64 tokens, the arena lives outside the compute-graph reserve), the pinned
  `ROCm_Host` master, the per-device host buffer types, and the base of the async graph-input ring.
* **The Meta split uses the loader's chunked async ring** (r122, with block 00): the
  `ggml_backend_dev_is_meta(dev) -> nullptr` bail is gone; the Meta async setter serves a mid-row chunk
  with `write_partial_row` (and falls back to the sync setter for a segmented/PARTIAL table), and the
  event proxy fans the staging-ring backpressure out to the simple devices, so `--load-mode none` under
  `-sm tensor` streams through the 4 MiB pinned slots instead of the whole-tensor pageable `read_buf`
  (cold Flash-Next load 32.2 s -> 13.6 s).
* `ggml-backend.cpp`: the scheduler's staged cross-backend upload (including the cross-device
  `wait_before_overwrite` ordering that fixed issue #103), routed-expert rebalancing and env-read caching.
* **A second consumer of a staged expert table gets its own split** (r96, PR #186): a cache-managed
  `MUL_MAT_ID` whose weights are already an input of the current split now starts a new split, so the
  existing re-registration path stages them again for that consumer's own routing.  qwen4exp's gathered
  logits tail and its full-row MTP export tail are the motivating pair: merged, neither consumer could be
  served by the expert cache and the scheduler's guarded fast paths declined, so the last layer's whole
  table was copied for every prompt chunk on `-sm tensor` (-30 %/-47 % TTFT on follow-up turns,
  bit-identical text) and on `-sm layer` the second consumer read the arena slots staged for the first
  routing, which silently produced non-greedy-pure text with 0.00000 draft acceptance.  `GGML_SCHED_MOE_DUP_SPLIT=0`
  restores the merged split.  Invariant and evidence: `GREEDY-PURITY.md` §43.
* `ggml-backend-meta.cpp`: `MIRRORED` tensors serving arbitrary byte ranges and the per-device split of a
  host expert table.
* **The meta `get_tensor_async` reads an arbitrary row range** (r96, PR #189): it shares the synchronous
  read's split arithmetic instead of asserting `offset == 0` and one segment, so a caller can batch many
  per-device reads behind one `synchronize`.  Calls that worked before issue the same copies as before.
  The caller is block 11's batched state save.
* **The split-state pre-warm walk allocates no heap nodes** (r100, issue #184).  On a cache miss the
  per-buffer-context split-state cache walks the not-yet-cached ancestors on an explicit stack (the
  recursive form overflowed the thread stack on a 1200-node chain); its `wstack`/`wseen` containers
  allocated one heap node per visited tensor on **every graph re-allocation** — a 4-stream server
  re-allocates ~230 times per run, and the reporter's profile put 94 % of the `malloc` calls under
  `ggml_gallocr_alloc_graph` in that set, ~4.7k split states and ~150k tensors per re-allocation.
  Both containers now use a reused per-thread `monotonic_buffer_resource` (1 MiB, released per walk).
  Only the outermost call walks, so the resource is never re-entered; the walk visits the same tensors
  in the same order and computes the same states (proven with `GGML_META_SS_VERIFY=1`, which recomputes
  every outer hit), and an exhausted arena falls back to the upstream allocator, so nothing is capped.
  `GGML_META_SS_SCRATCH=0` restores the heap containers (A/B and bisection only).
* **Views created between graph evals get a caller-owned scratch container** (r150, issue #232, the
  reporter's patch).  `llama_kv_cache::park_move` moves a run in chunks no larger than the gap to its
  destination and creates 2 views per (layer, K/V) per chunk, so a nearly-full unified cache (two
  ~258k-token prompts in 524288 cells) parks in dozens of tiny chunks — and parking runs *between*
  graphs, so those views landed in the per-generation compute container and nothing reclaimed them.
  `ggml_backend_meta_set_scratch_views(true)` routes views that are not static tensors into
  `stc_scratch`, and `ggml_backend_meta_reset_scratch_views(buffer)` drops them once the chunk's copies
  are done (`park_move` does this per chunk, then disables it); the copies are synchronous — a meta
  buffer has no `.cpy_tensor`, so `ggml_backend_tensor_copy` stages through the host — so no scratch view
  outlives its reset.  Static tensors still resolve to `stc_static`, so nested-view lookup is unchanged.
  `gate-park-idle-slots.sh` PASS (park == lazy-off byte for byte on all four requests).  `TODO` #110:
  `llama_io_read_device`'s state-restore views still take the per-generation container.
* **A simply-tensor container grows; it is not a fixed budget** (r150, issue #232).  Every Meta buffer
  keeps a "compute" container of per-device *simple tensors* for the tensors a generation registers — a
  graph's own views plus the views an out-of-graph operation creates (`llama_io_read_device` registers one
  per KV cache chunk per layer on a state restore, `llama_kv_cache::park_move` one per move chunk).  The
  container used to be one context sized `128 * n_static_tensors` views, so one generation could exhaust
  it: the 48-tensor attention KV buffer budgeted **6144** views (a 2,260,992 B ggml context) and the
  server aborted in `ggml_new_object` with `not enough space in the context's memory pool (needed
  2261360, available 2260992)` — exactly one tensor short of the pool.  The reported generation was a
  `park_move` (above); a long-context state restore (~0.012 views/token: 432 for a 35k-token checkpoint)
  is the other contributor, and any new out-of-graph view source is covered by the growth.  A full context is now followed by another one (allocation is
  `ctx_for_new_tensor()`), and a rebuild resets and **releases** every context in the list, so the budget
  is a first-context size rather than a cliff.  `GGML_META_COMPUTE_HEADROOM` (default 128) overrides that
  size — a diagnostic/testing knob: a smaller value only makes the container grow sooner and never
  changes an output.  `ggml_new_object`'s overflow warning now also logs the context, its `mem_size`,
  its object count and the bytes used, so a report of this class is diagnosable from the log alone.
  Verified on 3x R9700 + Flash-Next GSQ-RCO IQ3_XXS (`-sm tensor`): the park trigger aborts r149 at the
  default budget and completes here (zero growth with the scratch scoping in place, 6144 -> 12288 without
  it); `GGML_META_COMPUTE_HEADROOM=1` aborts the r149 build at `sched_reserve` and runs to completion on
  this build (105 growth events), with byte-identical greedy text in every arm.
* **The split-state cache hit returns the entry's state instead of copying it** (r132, PR #213).  The hit
  path used to build the state in a named local (`split_state_entry::get()`) and copy it into the return
  slot, which is a ~2 KiB copy in a function that runs for every tensor of every graph allocation under
  `-sm tensor`.  It now returns `entry.get()`, a prvalue of the return type, so the state is built once in
  the caller's object.  Same values and the same assertions.  On this tree it is codegen-neutral — clang 24
  and clang 23 at `-O3` already build the entry directly in the return slot (identical function size, one
  instruction's worth of difference in the whole function) — so it is taken as an explicit-intent change,
  not for the speedup the PR measured on its own build.
* **The HIP graph cache key is the first node's `data` pointer, not its tensor object** (r115, TODO
  #51).  `ggml_cuda_graph_get_key()` was `{ nodes[0], n_tokens }`, and under the Meta backend every
  per-device subgraph is built from *simple tensors* that `ggml_backend_meta_graph_compute` re-creates
  on each rebuild — so the object address changed on every reallocation even when the graph was
  structurally identical and pointed at the same device buffer, and the graph cache **never warmed**
  (measured 3x R9700, 27B Q8_0, `-sm tensor`, 300-token decode: 3954 keys / 1206 captures / 484 ms of
  `hipGraphInstantiate`, against 67 keys / 9 ms with `-sm layer`; the host-side bursts were the
  user-visible 200-450 ms 3-GPU stutter).  Keyed on `data`: 144 keys / 45 captures / 15 ms, **+41 %**
  decode at 3 devices (+6 % at 2, unchanged at 1), byte-identical text and bit-identical MTP
  acceptance at every verify width.  Safety: `ggml_cuda_graph_update_required()` still re-checks every
  node's op/type/shape/`data`/`src` pointers before a replay (a meta rebuild assigns a fresh
  `cgraph_uid`, which forces the check), so a key collision costs a recapture, never a mismatched
  replay.  `GGML_CUDA_GRAPH_KEY_DATA=0` restores the object-address key.  This is *not* the dropped r25
  PR #106 patch 0002, which **added** data pointers to the object key and fragmented a warm cache.
  Record: `../archive/work/graph-key-churn/`.  The key gained a **weight identity + structural signature**
  in r149 (above): the first-node `data` pointer alone still collides across the per-layer subgraphs of a
  split graph, which is the defect that PR #106's key could not fix.  A key that does not name every
  dimension a subgraph varies in is not a fix — that is the lesson both halves of this story teach.
* **The copy callback is invoked again, so the upstream MoE cache works** (r99, TODO #56).  This block's
  rewrite of `ggml_backend_sched_copy_input` kept no `sched->callback_copy` call, and that call is the only
  driver of `llama_moe_cache::copy()`: with `--moe-cache-mib` set the slot map stayed `-1` while the graph had
  already swapped the routed op's `src0` for the cache bank, so `MUL_MAT_ID` indexed one expert below the bank
  (wrong values on gfx1201, an HSA fault on gfx1151).  Base's call is restored at base's position and in the
  branch with no `MUL_MAT_ID` consumer (where the slot map lands); the delivery's own expert branch is
  unchanged.  `sched_copy_experts` answers only for the upstream cache now.  Inert unless
  `--moe-cache-mib` is set; the upstream engine is correct but slower than `MOE_EXPERT_CACHE_MIB`.
* **The host-expert account keys a real device only** (r97): `moe_host_expert_account` skips a host
  buffer type that carries no device.  `ggml_backend_cpu_buffer_type()` is the plain **pageable** CPU
  buffer and has `.device = NULL` upstream (the FIXME in `ggml-backend.cpp`), so a CPU-only run, or
  `--override-tensor exps=CPU`, used to insert a null key and abort in `ggml_backend_dev_memory()` when
  the context auto-sized the staging ring — a CPU-only model could not create a context at all, and
  `test-llama-archs -a deepseek4` aborted on its first row.  A pageable master is not served by this
  block's machinery (the slab arena, the ring and the cache read the master in place from a device
  kernel, which needs a pinned buffer): it is copied by the upstream `llama_moe_cache` engine instead,
  so it must not be accounted.  Only a pinned host buft — which always carries its device — is
  accounted, and the per-device distribution is unchanged.
* **The `--fit` draft reserve charges only the KV a draft OWNS** (r101, campaign 0007).
  `common_draft_reserve_estimate()` charged the speculative draft a full `n_ctx` KV — 18022 of the
  19152 MiB it asked for per device — for a drafter that allocates **none**: `gemma4-assistant` declares
  `attention.shared_kv_layers = 4` and `llama_kv_cache`'s `layer_share_cb` reuses the target's tensors.
  It now reads `attention.shared_kv_layers` and charges `kv_layers - shared` (0 for
  `gemma4-assistant`); the indexer-cache term follows the same count and the log line reports the owned
  layers.  At the default 262144 context, gemma4 26B-A4B `-ncmoe 40 -sm layer` MTP n3: reserve
  19152 -> **1129 MiB**, arena 13752 -> **23141 MiB**, slots 4564 -> **7680**, `h` 0.897 -> **0.0000**,
  gen **41.0 -> 93.2 t/s** (plain 74.6).  Non-shared drafts are arithmetically unchanged (qwen4exp
  sidecar: `weights 2647 + kv 563 + compute 512 + slack 192`); an embedded MTP head never reaches the
  estimator.  (`common/draft-reserve.cpp`)
* **A loaded-but-unused draft model is not loaded, and gets no context** (r101, campaign 0011).
  `has_dft()` only means "`-md` was given", so `-md <gemma4-assistant> --spec-type none` used to load the
  model, create and warm up its context — which aborted, because the drafter's graph always needs the
  target's hidden state (`GGML_ASSERT(ubatch->embd_state)`).  `common_params_speculative::uses_dft()` /
  `has_aux()` (`common/common.h`) now gate the model load, the context creation, the MoE draft reserve
  and the preload on *an enabled type that actually drafts with a model*; `common_init_from_params`
  prints one WRN.  `-md X --spec-type none` is a working "plain baseline with the drafter loaded" and an
  unused drafter costs no VRAM.
* `common/fit.cpp`: `--fit` reserves the arena and the slab headroom per device.
* **The draft reserve is only computed, and only logged, for a model that has host-resident experts**
  (r125, issue #216).  The reserve is the `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` input to
  `llama_model_moe_cache_preflight()`, and that preflight walks `model->moe_host_expert_bytes` — which is
  empty for a dense model (no `-ncmoe` / `-cmoe`), so the call is a no-op there.  It was still derived
  and printed on every speculator run, and the line
  `common_init_result: keeping the flat 3584 MiB draft reserve (...)` then read as evidence that the
  slab or the expert-cache arena was involved in a **dense** model's VRAM failure (it was not: nothing
  consumed the value).  `common_init_result` now gates the whole block on
  `llama_model_moe_host_expert_dev_count(model) > 0`.  No behaviour change where the reserve is used:
  the derived value, the flat fallback and the `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` override are identical.
* **The draft reserve charges the draft CONTEXT at the main model's KV types** (r125, block 02's draft
  KV change).  `common_draft_reserve_estimate()` is called with the main `-ctk` / `-ctv`, which is now
  what the draft context allocates too, so `--fit`'s fallback reserve and the slab reserve match the
  actual allocation by construction.  An explicitly pinned draft type (`-ctkd` / `-ctvd`) is the one case
  the estimate does not see: it always assumes the main pair.
* Host-side: mmap reclaim (`LLAMA_LOAD_RELEASE_MMAP`), rear-fill host layers
  (`LLAMA_HOST_EXPERTS_FROM_END`), `--host-experts pool` (`MOE_HOST_POOL_MIB`), a second draft scheduler
  (`LLAMA_DRAFT_SCHED2`), compute-buffer drop/re-reserve, and the CPU MoE-offload thread cap.
* **The second draft scheduler's slot is per arch: `n_outputs` for MTP, the batch kind for DFlash**
  (r120, issue #208).  `sched_alt_select(n_outputs > 0)` fits MTP (a no-output ingest graph and a
  draft step with an output) but **not** a DFlash2 draft block, which also has no outputs -- its lattice
  is read from the nextn embeddings, not from logits (`output = !is_dflash2`).  The KV injection and the
  noise-block draft step then shared one scheduler **and** one `gf_res_prev` slot, so they overwrote each
  other's graph and the draft context rebuilt and re-allocated both on every verify step: measured **0 of
  362** draft ubatches reused, 0.27-0.30 ms of build + allocate per draft decode.  `sched_alt_for()`
  (`src/llama-context.cpp`) now returns, for `LLM_ARCH_DFLASH`, "the batch carries no target features"
  (`ubatch.embd == nullptr && !cparams.lf_dev_inject`) so the *draft step* takes the second scheduler and
  the injection (host feature rows or the F1 device injection) stays on the main one; every other arch
  keeps `n_outputs`, where the batch kind would merge MTP's ingest and step graphs instead of separating
  them.  `get_gf_res_prev()` takes the same decision, so the scheduler and the graph-reuse slot cannot
  disagree.  Measured (gfx1201): reuse 0 -> **97.8 %** (dense 27B UD-Q4_K_XL 2 GPU tensor) / **97.9 %**
  (35B-A3B Q4_K_M `-ncmoe 40`), decode **+1.4 %** / **+1.8 %** (27B 3 GPU) / **+4.0 %** (35B-A3B host
  experts) / +1.3 % (host injection) / +0.5 % (`-sm layer`) / +0.2 % (1 GPU) / +1.0-1.9 % (2-slot
  unified server, two concurrent requests), byte-identical text and acceptance everywhere, dense 4B
  coherence hash unchanged, adaptive-MTP four-axis gate identical, `LLAMA_DRAFT_SCHED2=0` reproduces the
  old behaviour.  Record: `archive/work/dflash2-draft-sched2/`.
* **The batched f32 CPY run** (`cpy-batch.cu` / `.cuh`, r95): a run of up to 16 consecutive same-layout
  f32 `GGML_OP_CPY` nodes (the per-position DeltaNet conv-state snapshots of a speculative verify batch
  are the motivating shape) as **one launch**, element copies in `ggml_cpy`'s flat order, so
  bit-identical.  Admitted on **RDNA4 and RDNA3_0 (gfx1100-1102; gfx1101-gfx1102 not explicitly
  validated)**, `GGML_CUDA_FUSE_CPY_BATCH=0` disables it, and the marker `GGML_CUDA_FUSE_CPY_BATCH_DEBUG=1`
  prints every run.  `ggml_cuda_cpy_batch_try_fuse` (block 10) is the caller; the fusion is skipped while
  a split's concurrent events are live, but it still fires heavily on a multi-device graph (measured
  ~450 runs under `-sm layer` / ~1350 under `-sm tensor` per 60-token MTP run on 3x gfx1201).
  RDNA3_0 multi-device is an **open, accepted gap** (no RDNA3_0 multi-GPU box).
* **The appended device-iface fills.**  Every `ggml_backend_device_i` / `ggml_backend_i` entry this set adds
  (`stage_gather`, `slab_ring_set`, `slab_narrow_floor`, `slab_reserve_wide`, `slab_narrow2_floor`,
  `slab_compute_narrow2`, `slab_compute_plain`, the slab-ring hooks, `moe_cache_*`) is wired here as a real
  hook (CUDA/Meta) or NULL/no-op (CPU, RPC, every other backend).  The list is **positional**: the block
  that declares a field must also fill it in every backend, or the initializer silently shifts (r94
  block-boundary repair; previously deferred to block 11, which does not build on its own).
* **The Meta split state accepts what a per-row / whole-row layout actually means** (r101,
  campaign 0008/0009/0010).  Three related additions to `ggml-backend-meta.cpp`, each "the split does not
  straddle the reduction, so the op is local":
  * `handle_per_row` (RMS/NORM/GROUP/L2 norm, `SUM_ROWS`, `ARGSORT`/`TOP_K`) accepts an **axis-0** split
    whose every per-device extent is either empty or the **whole row**.  gemma4's full-attention layers
    have one KV head, so the 512-wide K/V row lands whole on one device (`ne_per_dev=[0,512]`); a
    straddling split still aborts.  `handle_bin_bcast` gains the elementwise case for a split tensor
    against a **MIRRORED same-shape** operand (the per-head norm weight).
  * `handle_mul_mat` accepts (MIRRORED `src0`, axis-0 `src1`) when the contraction is empty-or-whole per
    device and `out->ne[0] == src1->ne[0]` — the **rotated KV cache** path (`-ctk q8_0` =>
    `n_rot_k = 512`), where the Hadamard rotation `rot[512,512] (MIRRORED) x Kcur[512, rows]` has its
    contraction on axis 0.  The owning device computes the whole dot product; nothing is summed across
    devices.  A straddling contraction still aborts, with a message saying it needs a cross-device
    reduction.
  * `handle_flash_attn_ext` accepts a K/V slice that is **empty-or-whole on every device** (with the
    query empty-or-whole on the same devices).  Needed when one ubatch carries several sequences
    (`n_stream > 1`: `llama-server -np > 1`, `llama-batched-bench -npl > 1`,
    `llama-perplexity --kl-divergence`), where the FA K/V cache view spans the cache's stream dimension
    and the state arrives on the cache's embd axis instead of the kv-head axis.
  Net effect: gemma4 dense + `-sm tensor` works, byte-identically to `-sm layer` (`c740be0e131a` at 2
  and 3 GPU) in f16 **and** rotated q8_0, including multi-sequence batches.  `GREEDY-PURITY.md` §45.
* **The expert cache sizes on gemma4, and a fused table is cacheable under `-sm tensor`** (r101, campaign
  0002/0003/0004a/0004b — TODO #77 A/B/C):
  * `moe_host_expert_account()` counts only routed expert **banks** (`ne[2] >= 2`).  gemma4 has a
    per-layer `ffn_down_exps.scale` (512 B x 30 layers = 15360 B), which made the cache's completeness
    check unsatisfiable: no arena was ever allocated, so every per-op expert upload was a miss
    (`-sm layer` 7.9 t/s, `-sm tensor` 5.5).  The completeness slack stays `min(max(1 MiB,
    expected/4096), 16 MiB)` — deliberately much smaller than one table (35B-A3B's is 36.4 MiB), because
    a wider slack silently accepts a sizing pass with one table unregistered (-3.6 % tg128).
  * A cache table's device slot may be assembled from up to **8 ordered host ranges** (gemma4's fused
    `ffn_gate_up_exps` is `[gate_slice | up_slice]` under `-sm tensor`), and one shared
    `fill_slot_from_host()` serves both the eager fill and the identity fill so the two cannot disagree.
    `ggml_backend_moe_slice` + the extended `moe_cache_update` in `ggml-backend-impl.h`; the scheduler
    call site passes `nullptr, 0`.
  * A **row-aligned segmented `set_tensor_async`** splice (per-device `set_async`/`set_2d_async` plus the
    MMQ tail pad); mid-row ranges keep the synchronous setter (the loader's chunked upload owns a staging
    ring that may be reused on return).  `GGML_META_SEG_ASYNC=0` disables it.
  Result: gemma4 26B-A4B `-ncmoe 40` `-sm layer` **79.0** / `-sm tensor` **74.7** t/s (was 7.9 / 5.0).
  The trap this fix invites is recorded in `GREEDY-PURITY.md` §45.
* **The async graph-input ring is keyed per ORIGIN** (r101, campaign 0005): its ordering state
  (`pending`/`ev`/`q`/`flush_ev`/`done_ev`) was per **device**, but a stream is a `llama_context`, so
  MTP's draft and target contexts consumed each other's queued uploads and a context could replay a graph
  without waiting for its own copy.  A genuine cross-context bug (the MTP run-to-run nondeterminism that
  looked like its symptom was ROCm's hipBLASLt per-start solution pick, issue #67 — see
  `GREEDY-PURITY.md` §44).
* **The iSWA KV builder expands `q, v, k`** (r101, campaign 0001 — TODO #76): the r81 rope + FWHT fusion
  folds the two q8_0 K/V cache `SET_ROWS` launches into the fused rope kernel, but
  `build_attn(llm_graph_input_attn_kv_iswa*)` expanded `q, k, v`, so the V block sat between the K
  rotation and the K cache write and the matcher declined — **inert on every iSWA arch**.  Now mirrors
  the non-iSWA builder.  Measured on gemma4 12B q8_0: `k_set_rows_q8_0_group` 1152 -> 192 launches,
  `rms_norm_mul_rope_f32<...,kv=true>` 0 -> 480, total 13500 -> 12540; greedy text and
  `test-logits-width-probe` identical, `llama-bench` tg128 +0.6 %.  Known gap: gemma4's 512-wide
  full-attention layers stay outside the fused kernel (its `fwht_n` set is `{64,128,256}` and the V-row
  write assumes `ncols <= 256`).
* **A speculative verify batch never exceeds `n_batch`** (r101, campaign 0006): a verify batch carries
  `n_max + 1` tokens in one `common_batch::get()`, capped by `llama_n_batch()`, so `-b 1` aborted in a
  server worker after the model had loaded.  `common_init_from_params` raises `n_batch` to `n_max + 1`
  with a WRN (a logical-batch hint; `-ub` still bounds the per-launch memory).
* **The pre-loaded draft-model handoff** (r86; ownership completed in r94):
  `common_speculative_load_model`, the 4-argument `common_speculative_init_result` / `init_from_params`,
  and `common_init_result::take_draft_model` live in this block together, so the draft model is resident
  before the target context sizes the slab.  A caller and its definition must not be split across blocks.

**Knobs.**  `GGML_CUDA_GRAPH_KEY_WEIGHT` (r149, kill-switch: `0` restores the first-node-only key),
`MOE_EXPERT_CACHE_MIB` (auto default; `0` disables), `_MIN_MIB`, `_MIN_RES_PCT`,
`_RESERVE_MIB`, `_AUX_RESERVE_MIB`, `_UNIFIED` (APU opt-in), `_VALIDATE*`, `MOE_EXPERT_HEATMAP[+_DIR]`,
`MOE_HOST_POOL_MIB` / `MOE_HOST_POOL_FRAC`, `GGML_MOE_CACHE_MAX_TOK`, `GGML_MOE_GATHER_ONCE`,
`GGML_CUDA_SLAB`/`_RESERVE_MIB`/`_HEADROOM_MIB`/`_MIN_ARENA_MIB`/`_RING_MIB`/`_CHUNK_MIB`,
`GGML_COMPUTE_BUFFER_MARGIN_PCT`/`_CHUNK_MIB`, `GGML_CUDA_ASYNC_INPUT`, `GGML_SCHED_STAGE*`,
`GGML_STAGE_*`, `LLAMA_LOAD_RELEASE_MMAP`, `LLAMA_DROP_COMPUTE_BUFFERS`, `LLAMA_DROP_EXTRA_RESERVE_MIB`,
`GGML_CPU_MOE_OFFLOAD_THREADS`, `GGML_CPU_DISABLE_TINY_GRAPH_SINGLE_THREAD`, `LLAMA_TENSOR_HOST_BUFT`,
`GGML_HIP_GRAPH_FORCE_UPDATE`, `GGML_META_SS_VERIFY`, `GGML_META_SS_SCRATCH`, `GGML_SCHED_MOE_DUP_SPLIT`,
`LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP`.

**Invariants.**  Host experts are always pinned; a partially failed cache **falls back wholesale**; no
arena is freed while a kernel carrying its address is in flight; the slab is **MoE-only** (armed solely by
the MoE preflight — never enable it for a dense model); a `-ncmoe` host table is split per device, not
mirrored (`GGML_META_SPLIT_COPY=1`); a staged expert table gets **one consumer per split** (a second
`MUL_MAT_ID` consumer of the same weights starts its own split, because the cache arena can only hold one
routing's slots — `GREEDY-PURITY.md` §43); a verify batch must stay inside the arena band when the arena
serves the host experts (`GREEDY-PURITY.md` §50).

**Gates.**  Host-expert coherence (`-ncmoe`/`-cmoe`, and `cache-on == cache-off` text), `test-llama-archs`,
`MOE_EXPERT_CACHE_VALIDATE=1`, `scripts/check-gpu-faults.sh` on the run's journal + log.

**Diagnostics (r144).**  The exit report's `expert H2D traffic … MiB/token` divides a **decode-band op
census** (`g_band_ops`, counted at the one place every routed MoE op passes through, whatever path it
then takes) by a table count snapshotted **at sizing** (`g_band_n_tables`).  Both matter: the previous
`g_takeover / n_tables` read 0 on the identity fast path (and after the r143 teardown dropped the
tables), so every run printed `over ~0 tokens = 0.00 MiB/token`.  Do not "simplify" it back to a live
`g_tables` walk at report time.  A *short* run's MiB/token is mostly warmup (25.4 vs 3.3 MiB/token for
the same config at 200 vs 2000 tokens) — quote the 2000-token number.  `GGML_CUDA_GRAPH_TRACE=1` also
reports how every `graph_compute` call was served (`direct` / `replay` / `capture` /
`properties_changed`); a large `direct` with a matching `properties_changed` means the replay identity is
churning — it is not the same as "graphs are on".  Since r149 that churn is fixed for decode (see the
next item) and the census to expect is `direct` ~= 0 with `properties_changed` in the tens.

* **The graph-cache key carries the subgraph's weight identity, so a split graph's per-layer subgraphs
  replay (r149, TODO #107 closed).**  `ggml_cuda_graph_key` is (first node `data`, `n_tokens`) **plus
  `first_weight_ptr` and `shape_sig`**.  Under `-sm tensor` every layer's subgraph can begin on the *same*
  activation buffer (the subgraphs are structurally identical and their inputs do not overlap in
  lifetime), so one cache entry served all of them: each layer was compared against the **previous
  layer's** properties, the first differing member was a source `data` pointer that had "moved" by one
  layer's worth of weights, and the graph was run directly or recaptured on nearly every call.  Measured
  2x R9700 x8, Flash-Next IQ4_NL `-sm tensor -ncmoe 48`, 2000-token decode: `direct=549499 replay=31696
  capture=149 properties_changed=452439` (37.7 t/s, and `GGML_CUDA_DISABLE_GRAPHS=1` the same 37.3, i.e.
  the captures were worth nothing) -> `direct=3882 replay=574826 capture=2636 properties_changed=28`
  (**42.8 t/s, +13.5 %**).  `GGML_CUDA_GRAPH_KEY_WEIGHT=0` restores the old key.
  **The key is still only a key**: a replay requires `ggml_cuda_graph_update_required` to find every node
  unchanged, so a collision costs a recapture and never a mismatched replay.  Do **not** add a fingerprint
  that moves across a rebuild (an object address, an allocation pointer, a generation counter) to it —
  that is the r115 trap from the other direction, and a `.size()`-unbounded key set is bounded now only by
  the context's 10 s unused-graph sweep.
  **Deliberately not shipped:** the upstream PR's second half, an identity-free property compare (blank
  `src[]`/`view_src`/`buffer` before the memcmp).  It is worth **0.2-0.3 %** on top of the key
  (`42.6/112.8` vs `42.8/113.1` t/s; `properties_changed` 340/2054 vs 28/1588), and on a 3-device dense
  split it only moves the capture count (1161 -> 915) without changing the outcome, so it is not worth
  weakening the replay's only safety check.  The *cost* of that compare was instead removed without
  touching what it compares — see the r158 item in block 10.
* **Freeing any of a table's device buffers invalidates the captured graphs on that device (r149).**  The
  expert cache hands the MoE kernels **raw device pointers** as launch parameters — the arena slot table,
  the remap staging, the prefill routing staging, and the two heat mirrors — and none of them is a tensor
  source, so `ggml_cuda_graph_update_required` cannot see a change in them.  `ggml_cuda_graph_mem_freed()`
  is therefore bumped in `free_arena_backing`, `free_heat_dev_locked`, `free_table_buffers_locked`,
  `stand_down_table_locked` and `moe_cache_update_host`'s device move.  Before r149 this was masked (a
  decode graph on this shape never replayed); now that it does, a new free site must bump too, and the
  right place is the **helper** that returns the memory, not the caller.

* **Windows host memory: the free-VRAM figure counts every process, and a released mapping leaves the
  working set (r209, PR #269).**  Two Windows-only gaps, both in upstream code paths:
  **`cudaMemGetInfo`** maps to `ggml_hip_mem_get_info` (`vendors/hip.h`), which returns the smaller of
  HIP's figure and the adapter's own **WDDM** figure — `D3DKMTQueryStatistics` over the non-aperture
  segments, `CommitLimit - BytesResident`, i.e. every process on the card, adapter found by the LUID HIP
  reports, resolved from `gdi32.dll` at run time so nothing new is linked (`ggml-cuda/wddm-mem.cu`,
  Windows only: the file is an empty TU elsewhere).  On Windows `hipMemGetInfo` counts only this process,
  so the slab, the expert-cache sizing, `--fit` and `GGML_CUDA_MIN_FREE_MIB` all believed memory another
  process held was free; past that point WDDM pages to system RAM instead of failing (issue #216).
  `GGML_CUDA_WDDM_FREE=0` keeps HIP's figures.  It makes the *figure* honest — it does **not** make an
  overcommit fail, so `TODO` #216's accepted limitation stands.
  **`llama_mmap::unmap_fragment`** was `GGML_UNUSED(first); GGML_UNUSED(last);` on Windows, so the r49
  per-tensor release (`LLAMA_LOAD_RELEASE_MMAP`) and the end-of-load release freed nothing: every range
  copied to VRAM or to a pinned host buffer stayed resident next to its copy.  A view cannot be unmapped in
  part, so the range is now dropped from the working set (`VirtualUnlock` on unlocked pages, which reports
  `ERROR_NOT_LOCKED` and moves the clean pages to the standby list).  As on POSIX it is skipped under
  `--mlock`/`--check-tensors`/lazy tensors, and it unlocks any locked page inside a released range exactly
  as `munmap` would.  Reporter's numbers (Windows 10, 1 x R9700, Flash-Next GSQ-RCO-IQ3_XXS `--fit`): the
  working set after load **67.4 -> 21.2 GiB**, free RAM 5.3 -> 48.9 GiB, 8K prefill 275.5 -> 511.1 t/s,
  32K 326.5 -> 539.7 t/s, identical token output; the 21.2 GiB figure moves with the mapping release, the
  prefill figure needs the PLE prefetch as well (measured together, block 11).

---

## Block 10 — the slab, the fusion dispatcher, the async input ring (infrastructure)

> **r378 amendment (issue #374, contributor PR #386 / `@DanoPTT`): the host VDR and the dispatch case of block 07's
> dense Q6_K kernel.**  `get_vdr_mmvq_dense()` returns 4 for `Q6_K` on the RDNA4 parameter table when
> `-DGGML_HIP_RDNA4_Q6K_DENSE_VDR4` is defined, and never under `GGML_HIP_Q6K_DENSE_VDR1`; it is keyed on the
> **runtime** `table_id` exactly like the Q4_K/Q5_K arms, because the host side must not read a device arch macro
> (the two halves of the K partition would then disagree in the host pass).  `get_vec_dot_q_cuda()` takes
> `vec_dot_q6_K_q8_1_vdr4_dense` for the dense path, its Q6_K case is tested before the `RDNA4 || RDNA3_0` branch,
> and the MoE entry keeps `vec_dot_q6_K_q8_1_vdr2` / `VDR_Q6_K_Q8_1_MMVQ_MOE` = 2, so the flag cannot move the
> routed kernel and the two sides cannot disagree.  Default **off**: with the macro absent nothing is selected and
> the r377 numerics are reproduced byte for byte (verified: `gate-prefill-logits.sh` 0.000000 / 100.000 %, the
> same greedy text on 4B/27B-Q6_K/35B-A3B and on the 27B MTP arm).  Record:
> `archive/work/rdna4-q6k-dense-vdr4/`.

> **r374 amendment (GitHub issue #382, `@autopeasant`): the offline tests follow this block's same-type K/V rule.**
> This block refuses a mixed K/V pair for every model, with its own diagnostic, before the per-architecture FP8
> check; upstream's two offline ctests still encoded the rule they replaced, so a plain CPU-only tree
> (`-DLLAMA_BUILD_TESTS=ON -DGGML_HIP=OFF -DGGML_CUDA=OFF`) failed `ctest -R '^(test-kv-cache|test-fp8-kv)$'`
> while upstream `b12597` was green.  `tests/test-kv-cache.cpp` now expects the general message ("models require the
> same K and V cache types") for EVERY mixed pair and the per-architecture FP8 message for the same-type pair only;
> `tests/test-fp8.cpp`'s attention numerics keep the both-FP8 arm alone, because a mixed pair can no longer reach
> `llama_init_from_model` (the per-side scaling of a mixed pair stays covered at the cache level by
> `test-kv-cache`'s shared-cache block).  Test-only: no runtime policy moved.  The rest of the issue's evidence was
> two more delivery defects, fixed in their own blocks (`0012` zero-length state piece, `0014` device lookup);
> `INVARIANTS.md` r374.

> **r381 amendment (issues #388 / #389): what a GATHER-only run must not pay for.**  A carved transport region is not
> free even when nothing fills it: it sits above the decode/verify band, so the prefill view is placed above the band
> AND the region, and the prefill's work boundary carries 1 408 (region) + 256 (cushion) + 1 792 (the narrow floor it
> no longer overlaps) = **3 456 MiB** more than the zero-carve layout — measured on the field shape as `work=` 7 104
> against 3 648 MiB and 3 642 against 316 MiB of prefill eviction, with the prefill compute view byte-identical
> (3 328 MiB) in both.  That is the whole of the reporter's "r369 r378 costs 21 % of a short decode": there is no
> wider compute buffer to find.  The zero-carve path is therefore reachable from a measurement (block 09's fill
> probe), not only from `GGML_SCHED_STAGE_SELECT=0`, and this block is where the layout answer it produces lives.
>
> **r369 amendment (promotion of `archive/work/flash-next-prefill/`): the slab's TRANSPORT REGION, its cushion and its depth
> authority.**  The staging region is no longer a ring hole sized by a MiB cap: it is DERIVED as one transport
> buffer × the pipeline depth, capped at 1/4 of the smallest staging device's VRAM, and it is CARVED per wide pass
> and released at every prefill → decode transition.  This block now carries:
>
> * `ggml_cuda_slab.cu`: the region becomes a cushion-anchored carve (`GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS`,
>   default 2 compute chunks above the decode/verify band), the base is FIXED for the run and a band raise inside
>   the cushion moves nothing (`absorbed_by_cushion` / `overrun_deferred` in the stats line are the reading), the
>   unit (`slab_set_stage_unit`) and the depth (`slab_stage_slots`) come from the context/backend rather than from
>   a cap, `stage_candidate`/`transport_reset` own the carve and the bump cursor, and `GGML_CUDA_SLAB_RING_MIB` is
>   RETIRED (it named no resizable quantity and could only cap the region below one buffer's need).
> * `ggml-cuda-vmm.h`: the region's API (`arena_alloc_transient`, `stage_slot_capacity`, `transport_reset`,
>   `stage_request`/`stage_region_bytes`).
> * `common.cuh` / `ggml-cuda.cu`: the `h2d_stage_*` members and their hooks, the transport authority
>   (`ggml_backend_cuda_transport_bufs[_set]`, the ONE environment parser), the residency rule
>   (`ggml_cuda_moe_transport_decide`: 0 = GATHER when one buffer would take the arena below
>   `GGML_CUDA_SLAB_MIN_ARENA_MIB`, 1 when two would, 2 when three would leave < 40 % of the host set, else 3 —
>   decided ONCE), the refusal instead of an out-of-region `cudaMalloc`
>   (`GGML_CUDA_SLAB_TRANSPORT_FALLBACK=1` is the A/B arm), and the **VMM pool's fail-soft growth** (a
>   workspace-pool growth the driver refuses is an OOM that the fail-soft paths above it can handle, not a bare
>   `CU_CHECK` abort) plus the wide-band block bookkeeping in the same pool (`free` must recognise a wide block
>   BEFORE `pool_used` moves, the rule `ggml_cuda_pool_leg::free` already followed).
> * `ggml/include/ggml-cuda.h`: `ggml_backend_cuda_transport_bufs[_set]` — the one number the scheduler's depth,
>   this backend's slots and the region all read.
>
> The measured trade the depth table encodes is prefill overlap against eviction-during-prefill plus
> refill-after-drop, not the final arena size (the region is a carve inside the work band).  122B-A10B at 15 %
> coverage: gather 1030 t/s, forced 1 buffer 1031 (no overlap), 2 buffers 1186, 3 buffers 1274; the fourth branch
> (35B-A3B Q8_0, 1 GPU) settles at 3 and reads 3210.  `ENVIRONMENT.md` §1.3/§31, `DIAGNOSTIC.md` §31,
> `INVARIANTS.md` r369.
>
> **r368 amendment (issue #374): the host half of the dense Q5_K VDR-4 kernel.**  `mmvq-vecdot.cuh`'s
> `get_vec_dot_q_cuda` case and `mmvq.cu`'s `get_vdr_mmvq_dense` give Q5_K the same dense treatment Q4_K had: the
> VDR is `VDR_Q5_K_Q8_1_MMVQ_RDNA3_0` (4) and the dot product is `vec_dot_q5_K_q8_1_vdr4_dense` (block 07 has the
> kernel) on RDNA3_0, or on RDNA4 behind `-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4`.  **Both sides read the same
> source**: the host's K-split arithmetic and the device's dispatch must agree on the partition, so a VDR change
> that moved only one of them would be a silent mis-compute rather than a slower kernel -- the reason this lives
> here and not in block 07.  The MoE path keeps the 16-element `vec_dot_q5_K_q8_1_vdr4` (already `VDR=4`), so a
> routed expert kernel is untouched.  Measured: `archive/work/issue-374-kquant/README.md`;
> `GREEDY-PURITY.md` §111.

> **r334 amendments (contributor PR #338): the RDNA2 GDN chunked gate and the rows-abreast MoE K walk.**
> Both are RDNA2-only, both are compiled out of every other device pass, and both are armed at run time from
> the device's `cc`, so gfx1201/gfx1151/gfx1100 keep the kernel set they had.
> (a) **GDN.**  With `GGML_CUDA_GDN_CHUNKED` unset, `gated_delta_net.cu` now takes the FP32 chunked prefill on
> RDNA2 only for `H * n_seqs <= 4 && n_tokens > 256` (gfx1030 has no BF16 WMMA, so chunked only wins on a
> low-head long prefill: measured H=4 n=256 126/150, n=512 299/240, n=1024 589/462 us; H=8, H=12, H=32 and
> Qwen3.8-27B's H=48 all lose).  `=0`/`=1` still force either kernel and `H * n_seqs` of 5..7 takes the
> sequential one.  It does not reintroduce the issue-#309 impurity: `n_seqs` is a batch property (a draft/verify
> batch on one sequence stays at 1) and `n_rs_batch` is still not a kernel-selection input; what it does add is
> a batch-composition split, which `n_seqs > 1` already had.
> (b) **MoE GEMV.**  `mul_mat_vec_q_moe` takes one `(row, K-block)` item at a time (a divide and a modulo per
> item).  On RDNA2 it walks the K-blocks once with the rows of a block side by side: group `g` takes the items
> `it == g (mod n_groups)`, so in row `i` it takes `kbx == g - i*blocks_per_row (mod n_groups)` in rising order —
> the same K-blocks in the same order, so every partial sum is built identically and the output is
> **bit-identical** (175 byte-compared cases / 0 differences, contributor).  `blocks_per_row % n_groups == 0`
> lets one K-block serve every row; otherwise each row starts at its own offset and IQ2_XS keeps the item loop.
> The new loop is inside `#if defined(RDNA2)`; `GGML_CUDA_MOE_ROWS_ABREAST=0` restores the item loop.
> Contributor, V620: quantized `MUL_MAT_ID` geomean 1.26-1.32x at `n = 1..8`, 1.00x at `n >= 32` (that width does
> not run this kernel); 0.83x -> 1.07x against upstream at `n = 4`.  `ENVIRONMENT.md` §7.4.
>
> **r331 port repairs (r328 re-base): the GB10 prefetch guard's constant and one lost kill switch.**
> `mmvq-ksplit-body.inc` tested `#if __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK`; upstream renamed that constant to
> `GGML_CUDA_CC_GB10` (`common.cuh`, 1210) at this base, so the name was undefined and the preprocessor read it as
> 0 — the early weight-load prefetch block was compiled out on GB10 with no warning (inert on HIP; found by
> `@briansp2020` reviewing the re-base).  `ggml_cuda_should_fuse_rope_set_rows()` also had its documented
> `GGML_CUDA_DISABLE_ROPE_SET_ROWS` bisect switch removed by a conflict resolution; it is back, so
> `DIAGNOSTIC.md` §7.3 names a switch that exists again.  No default and no token moved (the switch is unset by
> default, and the GB10 arm is NVIDIA-only).  Record: `WORKLOG.md` 261121.010.
>
> **r329 amendment (housekeeping, no behaviour change): `tests/test-logits-width-probe.cpp` moved off the
> deprecated batch API.**  The probe (block 06 introduced it, this block last touched it) still built batches with
> `llama_batch_init` / `llama_decode` / `llama_batch_free`, i.e. four `-Wdeprecated-declarations` warnings per
> build.  It now uses the ext builder — `llama_batch_ext_init` + `llama_batch_ext_add_token` /
> `_set_pos` / `_set_output_logits` (the prefill arm asks for no logits, the width arm for every row) and
> `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, …)`, with `llama_batch_ext_clear` between the two arms.
> **Verified numerically identical**: the probe's 16 per-arm hashes reproduce the pre-migration build byte for
> byte on 27B Q8_0 (`P=4096` flat W=8 `1f009059617b555a`, `P=4348` boundary W=8 `ffe25542c6f2a557`,
> `width_purity=PASS` both arms), and it is the probe `gate-spec-purity.sh` calls.

> **r327 amendment (contributor PR #337, `TODO` #348 retired): one packed FA KV-group bitmap per graph
> evaluation, opt-in.**  `GGML_CUDA_FA_KQ_BLOCKS_REUSE=1` makes the FIRST attention layer of a graph evaluation
> build the packed bitmap (`flash_attn_mask_to_KV_blocks`) into a 64 KiB buffer the CUDA context owns, and the
> other layers of that evaluation read it instead of repeating the memset + prepass: on a dense 27B with 16
> attention layers, 16 memset + prepass pairs per step become one.  The producer is block 05's, and the code lands
> here because this block owns what the change *is*: a per-graph-evaluation cache (the `q8_1_cache_clear()` /
> `bf16_src1_cache_clear()` / `mwr_done_graph` family) plus the `ggml_backend_cuda_graph_compute()` hook and
> `ggml_backend_cuda_context`'s per-context small buffers.  The key is the producer's **argument list**
> (`n_kv`, `n_tps`, `s31`, `s33`, `n_tiles`, `n_streams`, `n_mask_streams`) plus its template parameter `ncols1`,
> besides the mask tensor and its `data` pointer -- so a band tile/KV-split change that reaches the producer through
> those arguments moves the key with it, and a change to what it *computes* from them must extend the key
> (`INVARIANTS.md` r327).  **Bit-identical** (the reused bitmap is the same words, so the attention arithmetic
> cannot see it) and **off by default**: the measured shape reads 31.89 t/s with it against 31.85 without (release
> build 31.87), so the 15 launches/step it removes are free on this box and its case is Windows/WDDM launch cost,
> which the delivery does not validate.  A site the shared buffer cannot serve -- another stream of the same
> evaluation, a bitmap over 16384 words, an allocation that would happen inside a capture, or a 64 KiB allocation
> that fails -- declines and builds into the pool exactly as before; all four are censused
> (`GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1`, `calls`/`declined` counts that are non-vacuous with the switch OFF too).
> Gate: `MANIFESTS.md` gate 10's r327 row.  Record: `WORKLOG.md` 261120.004, `ENVIRONMENT.md` §7.4.

> **r321 amendment (GitHub issue #332): the fused MoE serve query's placement contract.**  `moe_cache_fusion_serve()`
> is written by block 09, but the fused sites it governs and the `moe_cache_repair_copy()` it now owns are block
> 10's -- and that is not a style choice: the first cut of this fix amended block 09 and the per-block ladder
> rejected it with `error: use of undeclared identifier 'moe_cache_repair_copy'` (`INVARIANTS.md` r321 fact 5).
> Two changes, one contract: a gate-less caller (`gate == nullptr`) is served exactly when its ONE lane is, so a
> staged table answers NONE instead of MIXED (before, the vacuous "the gate lane is satisfied" term made every
> single-lane fusion stand down while its table was staged); and the STAGED answer itself re-fills each staged
> lane a broken take-over promise left empty, so the repair is asked once by every fused site rather than
> remembered per site (the three duplicated calls are gone and the five sites that had none are covered).  Census,
> `-lv 4`, 35B-A3B UD-Q3_K_M 1 GPU `-ncmoe 24 -c 8192`: `mmvq_glu=166/0 mixed_lanes=112` -> `166/112
> mixed_lanes=0` with the text unchanged (`ba65a38cf871`); with `MOE_EXPERT_TAKEOVER_FAULT=1` the 5 246-token
> prose arm goes `mixed_lanes=200` -> `0` at `broken=216 repaired=216`.  The newly fused launches are bit-identical
> to the per-op chain they replace: MTP acceptance identical to the digit on all four Protocol A axes and prefill
> KLD 0.000000 / 100.000 %.  Record: `WORKLOG.md` 261119.005, `INVARIANTS.md` r321, `GREEDY-PURITY.md` §101,
> `MANIFESTS.md` gate 28.
>
> **r320 amendment (contributor PR #316): the conv + q/k norm fold's overlap test follows what the kernel
> READS.**  Block 10 owns the norm matcher and the deferred-gather machinery (`gdn_conv_norm_match()`,
> `ctx.gdn_deferred_gathers`, `ggml_cuda_gdn_conv_gather_deferrable`), so the fix lands here even though the
> file (`gdn-conv.cu`) is created by block 08.  The fold writes both normalized outputs while the conv streams
> `x`/state/`w`, so the matcher refuses a layout where a SCALE output overlaps them -- including `m.state`.
> For a **deferred** gather that test is wrong: `ggml_cuda_gdn_conv_direct` reads the cache row through the
> gather's row id and never dereferences `m.state->data`, and the allocator puts the q output over that dead
> `GET_ROWS` output for a 6..16-token verify batch (the two spans are `128*nk*T` and `3*C` floats, so they
> collide from `T=6`).  The matcher now takes the context and, exactly in that case, tests the **cache tensor**
> (`root->src[0]`) instead of the dead node -- stricter than the contributor's form, which simply dropped the
> check.  It reaches the CPY-snapshot verify shape only; the rollback `SET_ROWS` store owns the
> DFlash2/MTP verify band and never enters this matcher.  Measured on 1 GPU gfx1201: the fold now fires at
> `T=8/11/16` under `--spec-type ngram-mod` (and `T=6,7,8` under `draft-simple`) and is worth **0.02 %** of
> decode on the one delivery arm that reaches it; text is byte-identical everywhere and the width probe's
> `W=1..8` hashes are unchanged.  No kernel arithmetic, no default, no environment variable.
> `INVARIANTS.md` r320, `GREEDY-PURITY.md` §100, `WORKLOG.md` 261119.004, PR #316.

> **r319 amendment (GitHub issue #330): the width probe gained a 256-cell KV-padding-boundary arm.**  This block
> owns the last change to `tests/test-logits-width-probe.cpp` (it added the `SPLIT` / `NCMOE` / `CACHE` arms), so
> the probe's new arm lands here.  The probe compared widths 1..8 at ONE prefix length, and a prefix on a
> 256-cell multiple puts every width in the same `GGML_PAD(used, 256)` KV extent — which is why it read PASS on the
> FA split defect that block 05 fixes at r319.  It now runs `P` and a second arm at
> `P_b = 256*(P/256 + 1) - NW/2`, the prefix where W=1 lands below the multiple and W=8 above it, and requires
> both to pass (`arm=flat` / `arm=boundary`, then one `width_purity=` verdict and exit 2 on a failure).  No
> delivery code, kernel, default or environment variable changed; `GGML_CUDA_FA_SPLIT_CONST=0` is the pre-fix
> control and reads **0.232868** (q8_0) / **0.196008** (bf16) on the boundary arm where the shipped arm reads
> **0**.  Record: `benchmarks/2026-11-19-fa-split-boundary-purity.md`, `MANIFESTS.md` gate 36 + the block-10 row.

> **r324 amendment (contributor PR #335): the weighted reduction is exact, and its fold outranks the MUL-only fold.**
> Block 10 owns both implementations of the expert weighted sum — the standalone
> `moe_weighted_reduction_f32_vec4`/`_f32` kernels and `mul_mat_vec_q_moe`'s `fusion.red_dst` fold — and the
> precedence between the fold and `ggml_cuda_moe_down_fold_try_fuse`.  Three changes, no kernel arithmetic
> beyond the rounding:
> 1. **No fma contraction, both paths, ONE knob.**  HIP clang contracts `sum + (x * scale) * w` into a
>    `v_fmac_f32`; no unfused graph does, so *both* differed from the graph's `MUL`/`VIEW`/`ADD` chain and the
>    r323 build's **MoE decode text was not the chain's text** on qwen35moe, qwen3moe and gemma4.  Both
>    accumulations now run under `#pragma clang fp contract(off)` behind `GGML_CUDA_MWR_EXACT` (`=0` restores
>    the contracted pair).  One knob, not two: the fold and the kernel replace each other at the same node, so
>    an arm where only one is exact compares two arithmetics and blames the wrong one.  `__fmul_rn`/`__fadd_rn`
>    do not work — HIP lowers them to plain ops and contracts them anyway.
> 2. **Precedence.**  The MUL-only down fold folded the weighted `MUL` into the down through `x_scale`, which
>    *disqualified* the larger fold `ggml_cuda_mwr_fold_mark` had already armed for the same `MUL_MAT_ID`, so
>    the reduction fell back to a second launch per MoE layer.  It now stands aside for an armed node
>    (`GGML_CUDA_MWR_FOLD_FIRST=0` restores the old precedence; default off outside `GGML_USE_HIP` because
>    nvcc ignores the pragma, so there the fold would be the *less* exact of the two candidates).
> 3. **Soundness.**  The fold's node conditions moved into `ggml_cuda_mwr_fold_serve_ok()` and are enforced at
>    the **arming** site, so "armed implies servable" is a property of the code: a warp-64 device (CDNA),
>    `n_embd > 2*GGML_CUDA_MOE_RED_CNT-2`, a non-contiguous down output or `ne[3] != 1` can no longer make the
>    MUL fold step aside for a fold that declines.
> `GGML_CUDA_MWR_DEBUG` gains the census this is graded on (`MWR EXACT`, `MWR FOLD`, `MWR FOLD ASIDE`,
> `MWR FOLD DECLINE`, plus the existing `MWR FUSED`).  Measured (gfx1201, 1 x R9700): KLD against the fully
> unfused graph at `-ub 512` **0.006613 / 96.627 % -> 0.000000 / 100.000 %** (the unfused base logits are
> byte-identical on both builds), same-seed greedy text now *equals* the unfused chain on all three MoE
> families, tg128 **+3.3 %** / **+2.2 %** / flat, and `GGML_CUDA_MWR_EXACT=0 GGML_CUDA_MWR_FOLD_FIRST=0`
> reproduces r323 bit for bit.  Gate `scripts/gate-mwr-exact.sh` (MANIFESTS gate 37); record
> `benchmarks/2026-11-19-mwr-exact.md`, `INVARIANTS.md` r324, `WORKLOG.md` 261119.008.

> **r317 amendment (GitHub issue #294 closed): every routed fused launch resolves the expert cache first.**
> A cache take-over makes the scheduler skip the split input's `input_cpy` copy, so a fused MoE that does not
> pass the per-op redirect reads a buffer the scheduler deliberately never wrote (the reporter's tiny model:
> routed `up` all zero, one `gate` expert valid per device, first bad tensor `ffn_moe_down-1`).  Every routed
> site in `ggml-cuda-try-fuse.cu` and `mmvq.cu` now answers with `moe_cache_fusion_serve()`:
> `IN_PLACE` launches on the arena/remap copies, `NONE` launches on the graph's tensors after
> `moe_cache_repair_copy()` for each lane, and `MIXED` **stands the fusion down** (the take-over is per TABLE,
> so one lane may be unfilled and only the per-op chain may resolve that state).  Sites: the 5/7- and
> 11/13-node `mmvq` subgraphs, the scale/bias `mmvf`+`mmvq` pairs, the 3-node `mmvf` gate+up+GLU, the NVFP4
> scale fold, both bias-only arms, the shared-expert routed pair and the MoE down fold.  No kernel
> arithmetic, no default and no env var changed; the base and patched builds read byte-identical text on all
> six A/B arms, and the 3-GPU full-residency arm exercises the new path (`mmvq_glu=3/0`).  `INVARIANTS.md`
> r317, `WORKLOG.md` 261119.001, issue #294.

> **r307 amendment (GitHub issue #327): the take-over promise is scoped to its staging pass.**  Block 10 owns the
> promise's *consumption* (`moe_cache_repair_copy`) and its `broken`/`repaired` census, so the lifetime lives here
> too: `int64_t moe_cache_pass_end(int device)` (declared in `moe-expert-cache.h`, defined outside the anonymous
> namespace) **clears** every promise a table holds on that device and counts it as `stale`, and
> `ggml_backend_cuda_graph_compute` calls it from a scope guard so every return path does it.  The scheduler stages a
> split's inputs and then computes that split, so a promise and the op that honours it are always inside ONE
> `graph_compute`; the next call's staging — or a captured replay, which never dispatches and so never consumes its
> promise — is a different pass, and a promise left over from it can no longer match a recycled `input_cpy` address.
> Four promise sites exist (identity take-over, the prefill in-place branch, the eager host-routing branch, the
> device remap) and the enforcement is deliberately NOT at any of them: a fifth site cannot forget it, and a pass that
> stages the copy through the gather/stage paths without promising cannot inherit an old one.  The repair's premise
> ("this pass skipped the copy") is therefore exact, `broken == repaired` keeps its meaning, and the arms that
> exercise it (`MOE_EXPERT_TAKEOVER_FAULT=1`, and `gate-moe-promise.sh`'s `seq` arm for the stale side) are in
> MANIFESTS gate 34.  Measured and recorded in `WORKLOG.md` 261117.006 / `INVARIANTS.md` r307.

> **r285 amendment (`TODO` #326 closed): the segmented async arm names BOTH callers that satisfy its contract.**
> The Meta `set_tensor_async` comment required "(a) `offset` on a row boundary and (b) a caller whose source
> outlives the queued copies -- which the scheduler guarantees", while the loader's row-aligned chunk had also been
> reaching the arm since r279 (90 async -> synchronous transitions in one `-sm tensor --load-mode none` load).  The
> comment now names the loader and the mechanism that makes it safe (its 4-slot pinned ring waits on its own
> slot's event, recorded behind the per-device copies), and says a future caller with neither property must use the
> synchronous setter.  Comments only (+11/-4); no code, no default, no branch.  `INVARIANTS.md` r285.

> **r240 amendment (GitHub issue #290): the device pool stack gains a live/dead census, and both per-graph
> activation caches stop replacing their block per layer.**  Three changes, all instruments of the same defect
> (an hc base copy per layer held to the end of a `-sm layer` prefill graph, block 12's note):
> 1. **`GGML_CUDA_POOL_STACK_CENSUS`** — every `pool_stack` entry now carries its byte size and a kind tag
>    (`mmb` / `bf16` / `hc`), and the graph-end hook prints, once per graph per device, what the stack still
>    holds: `POOL_STACK_CENSUS dev=N live=… dead=…/…MiB bytes=… | hc=<live>/<MiB> made=<copies made> mmb=…
>    bf16=…`.  The per-kind counts are LIVE entries, `dead` is the killed-but-blocked pile (the LIFO class
>    itself) and `bytes` is what the graph really still holds.  A block that only has to live for one statement
>    must be `hc=0` there, `made` proves the matcher really produced copies (so `hc=0` is not a vacuous arm),
>    and `bf16`/`mmb` must not exceed the caches' own working set.  `scripts/gate-hc-base-copy.sh` is the gate;
>    `ENVIRONMENT.md` carries the variable.
> 2. **The BF16 src1 cache REUSES its block** (`bf16_src1_cache_put`) while `cap >= n` on the same stream —
>    `cap` is a capacity field independent of the key's `n`, because the converted tensors of a graph are a
>    handful of sizes repeated per layer (`hc_mixed-N`, the fused `xn`).
> 3. **The MMB activation cache RE-KEYS its evicted block** (`mmb_cache_insert`) instead of killing it: the
>    oldest entry is dead the moment its key goes, so when it is big enough for the new entry it becomes the
>    newest one (rotated to the back, so the LRU order is unchanged), and it is killed only when the new request
>    does not fit.
>
> Points 2 and 3 are one mechanism.  The two caches leapfrog: each replaced its block only *after* the other had
> pushed a newer one above it, so a killed LIFO block never reached the top and both chains were freed only at
> `pool_stack_release_all` — the reporter's follow-up snapshot (`abababab…A`, 41 dead / 1 live) and their
> "remaining ~1.5 GiB" after their own one-line fix.  Reusing the block is what its free + reallocate would have
> produced on the same stream, minus the churn.
> ```
> # Flash-Next GSQ-RCO-IQ3_XXS, 3 devices, -sm layer -ts 60,20,20 -c 8192 -ub 2048 -fa on -lv 2
> #                                                (worst graph by retained bytes)
> pre-fix  dev0  live=36 dead=59/521.8  bytes=1205.8 | hc=31/620.0  made=31  mmb=4/54.0  bf16=1/10.0
> r240     dev0  live= 5 dead= 1/ 24.0  bytes= 132.0 | hc= 0/  0.0  made=31  mmb=4/68.0  bf16=1/40.0
> TOTAL retained at graph end: 1854.6 -> 292.0 MiB;  VRAM peak on the tightest card -1074 MiB
> (31600 -> 30526 MiB at -c 262144 q8_0, +1074 MiB of headroom), prefill flat.
> ```
> Greedy text `8447c7032117` with the defaults, with `GGML_CUDA_BF16_SRC1_CACHE=0` and with
> `GGML_CUDA_MMB_CACHE=0`.  `INVARIANTS.md` r240, `WORKLOG.md` 261109.004,
> `benchmarks/2026-11-09-issue-290-hc-base-copy.md`.

> **r238 amendment (GitHub issue #285): the plain norm-rows match no longer inherits the gated match's gate
> index.**  `ggml_cuda_norm_rows_try_fuse()` runs the GATED matcher first and reuses the same struct for the
> plain one, and the gated matcher wrote `m.pre` (the gate `MUL_MAT`'s node index) while it scanned -- a value it
> could still return 0 with, because Qwen3.x's delta-net output norm is **SILU**-gated and the scan's `SIGMOID`
> test fails there.  The plain matcher then set `x`/`w`/`z`/`dst`/`eps` and left `pre` alone, so the shared tail
> treated a plain match as the gated form: with the gate output aliasing `x` it DECLINED as `gate-out` on every
> delta-net output norm, and with a non-overlapping allocation it dispatched that `MUL_MAT` early and computed it
> again later in graph order.  `pre` is now a local in the gated matcher (written to the struct only when the
> match succeeds), the plain matcher clears it, and the struct's fields are default-initialised.  Measured
> (Qwen3.8-27B UD-Q4_K_XL, `-ub 2048 -b 2048 -fa on`, one R9700, the 5256-token prose prompt): **144
> `declined=gate-out` + 96 plain fusions -> 240 plain fusions, 0 declined** (Qwen3.5-4B Q8_0: 72 -> 0), prefill
> prompt-eval **+0.57 %** at 5.2 K and **+0.63 %** at 31.5 K (interleaved), same-seed greedy text identical in
> all four arms (`6a4f4535a2d7`), and the fused launches remain bit-identical to the unfused chain.  The
> SIGMOID-gated Ling arm of `scripts/gate-norm-rows-alias.sh` is blind to it (its gated match succeeds: 180/180,
> 0 declined before and after), so that gate gains a **section C** on a SILU-gated hybrid which fails on the
> pre-fix build with 264 declines.  `INVARIANTS.md` r238, `WORKLOG.md` 261109.002.

> **r225 amendment (issue #276): the dispersion of the norm-rows fusion's `MUL_MAT` pre-dispatch is checked at
> launch, not only through the scheduler's alloc deps.**  `ggml_cuda_norm_rows_try_fuse()` (this block's
> dispatcher) launches the sigmoid-gated form by first computing the gate `MUL_MAT` -- a node that in graph
> order comes *after* the `RMS_NORM`, which is the only consumer keeping `x` alive.  Because the gate output
> has exactly `x`'s shape, the allocator's best fit for it is `x`'s own block, so the pre-dispatch can write
> over the activation the fused kernel has not read yet.  `ggml_backend_cuda_graph_optimize`'s `x`/`w`/`z ->
> nm.dst` alloc deps prevent that on the scheduler path (they were registered as a buffer-size trade; they are
> a **correctness** requirement), but the fusion must not depend on a pass it cannot see: with the
> `x -> nm.dst` dep skipped, Ling-3.0-tiny's 32-token greedy text collapses from 172 chars (`f476efaac086`,
> identical to the unfused chain) to 52.  `norm_rows_alias_conflict()` now compares the byte ranges of the gate
> output and of `dst` against `x`, `w` and each other and **declines** the fusion on any overlap except an
> exact dense alias of `x` with `dst` (a read-then-write of the same address by the same thread), so the
> unfused chain's identical text is the fallback for a caller that runs this graph with no scheduler (and for
> a future fusion that copies the dispatch order without copying the deps).  Ranges use
> `sum((ne[d]-1)*nb[d]) + type_size`, never `ggml_nbytes()`, which is dense and understates a padded view.
> Bit-identical on both the delivery path (180/180 gated nodes fused, 0 declined, text == `GGML_CUDA_DISABLE_
> NORM_ROWS=1`) and the driver's forced-alias arms; prefill-logit KLD 0.000000 / 100.000 %.
> `scripts/gate-norm-rows-alias.sh`, `INVARIANTS.md` r225, `WORKLOG.md` 261106.014.

> **r217 amendment (issue #273 items 1 and 4): the FA stream-K fixup grid and the GDN q/k l2-norm-pair grid go
> off the gfx1201 dispatch stall, and this block's `getenv` reads are latched.**  `launch_fattn`'s
> `flash_attn_stream_k_fixup_uniform` launch (one block per output tile) and
> `ggml_cuda_op_rms_norm_scale_pair_fused`'s `2*nrows*nchannels` launch now ask
> `ggml_cuda_grid_stall_pad()` and add one returning block, with a guard at the top of each kernel
> (`tile_idx * blocks_per_tile >= nblocks_stream_k`, `blockIdx.x >= 2*nrows`).  Arithmetic unchanged, i.e.
> bit-identical; `GGML_CUDA_GRID_STALL_PAD=0` still turns the whole pad off.  Worth it where the grid is short
> (the reporter's model launches these at 256 blocks: 15.48 -> 10.08 us and 15.8 -> 2.4 us per launch);
> neutral on a 16384-block grid, where the stall's fixed ~10 us is hidden by the kernel's own runtime
> (`INVARIANTS.md` r217 fact 1, `benchmarks/2026-11-05-issue-273.md`).  **r226 (issue #277)** names every call
> site in the `GGML_CUDA_GRID_STALL_PAD_DEBUG=1` line (`"mul_mat_vec_q_moe"`, `"rms_norm_scale_pair"`,
> `"fa_stream_k_fixup"`, plus block 07's `"mul_mat_vec_f"` and block 08's `"get_rows_*"`), which is what lets a
> gate assert that a site really padded instead of assuming it; this block also relocates the helper in
> `common.cuh` and carries the pad refusal described in block 07's r226 note (every site that pads by one block
> is unchanged).  The same change latches every
> `getenv` in this block's files (`common.cuh`, `mmb.cu`, `mmvq.cu`, `norm.cu`, `fattn*.cu/.cuh`, `mmvf.cu`,
> `gdn-conv.cu`, `gated_delta_net.cu`, `ple-conv.cu`, `topk-moe.cu`, `unary.cu`, `norm-gated.cu`,
> `moe-weighted-reduction.cu`, `mmq.cu`, `concat.cu`, `cpy-batch.cu`): one read per variable, stored.  Two
> per-op reads this block owned are gone: `GGML_CUDA_MMB_TYPES` (per matmul, up to 22 913 calls per run) and
> `GGML_CUDA_FA_STAGE_CHUNK_DEBUG` (per FA launch, up to 431).  Greedy text identical on every gate arm;
> prefill-logit KLD 0.000000 / 100.000 %.

**What it is.**  The infrastructure half of the pre-r109 block 10: it owns the translation units split out
of `ggml-cuda.cu` (the movable-boundary **slab**, its arena, and the `ggml_cuda_try_fuse` dispatcher), the
async graph-input ring, and the GDN/MMB/rope decode fusions.  The **qwen4exp architecture it used to carry
is block 11** (r109 split; the tree is unchanged by the split).  Rule of thumb: a qwen4exp-only piece that
is implemented inside a general kernel TU (the GDN gate/beta fusion, the HC16 MMB BF16 streams, the
weighted-down reduction, the PLE conv fusion) stays here with the TU that owns it; a piece that needs this
block's own symbols (QSA/HC matchers, the indexer relu-sum, the HC_BLK16/RES16 marking pass) is block 11.

**Contents.**
* **The BF16 gate/beta epilogue computes the chain's softplus (r201, issue #265).**  `mmvf.cu`'s `gate_beta`
  epilogue (`GGML_CUDA_FUSE_GATE_BETA_BF16`) had the same `logf(1.0f + expf(x))` vs `op_softplus`'s
  `log1pf(expf(x))` rounding as the Q8_0 sibling in block 08; it now calls `log1pf` too.
  `tests/test-fusion-gate-beta-multiseq.cpp` (owned here) covers **both** weight types and the delivered
  models' real contraction length -- `{BF16, 1024}`, `{Q8_0, 1024}`, `{Q8_0, 5120}`, 11 `(T,S)` shapes, 33
  cases -- because BF16-at-1024 was the only arm the unit oracle had, and no GDN model in the delivery runs
  that.  **The extension landed in r202**, not r201: r201's entry recorded it as shipped while the tree still
  carried the 11-case BF16-only matrix, which is the exact blindness that let the softplus difference live
  (gfx1100 `33/33 shapes fused, 0 failed`; `test-logits-width-probe P=4096` would not have caught it either
  -- a width probe passes a value that is uniformly wrong).  `GREEDY-PURITY.md` §81.
* **The slab** (`ggml-cuda-slab.cu`, `ggml-cuda-arena.cu`): one VMM reserve per device split by a movable
  boundary — compute below, MoE arena above, no HIP call at runtime.  Plus the narrow-band learning, the
  wide-phase auxiliary region, pool-wide routing, and the slab transient absorption.
* **The headroom default is `1152 + 128 x n_gpu` MiB (r206; it was `640 + 128 x n_gpu`, i.e. 768 / 896 / 1024
  MiB, from r86).**  `GGML_CUDA_SLAB_HEADROOM_MIB` is the steady-state free VRAM the slab leaves outside itself,
  and one GPU now gets **1280** MiB.  The 640 base was sized on the field GSQ / `-ub 4096` shape (~300 MiB of
  outside transient per device); block 14's `-c 262144` host-expert runme needed 1536 there to stop
  `hipBLASLt out of memory` on the first prefill (r194), so the shipped default was one workspace short on a
  documented config.  **This is margin, not a demonstrated fix**: the r194 cliff is order-dependent and r206 did
  not reproduce it (5 246 / 25 763 / 51 475-token prefixes at `-c 262144`, 768 and 1280, all clean, text
  identical).  Cost, measured on the field shape (Flash-Next GSQ-IQ3_XXS, 1 GPU, `-ncmoe 48`, `-c 32768` q8_0,
  5 246-token prompt, `-n 2000`, interleaved): arena 24 691.7 -> **24 576.4 MiB**, `h` 0.9603 -> **0.9602**,
  decode 47.95 -> 47.98 t/s, text byte-identical.  An explicit value is still taken verbatim.  `ENVIRONMENT.md`
  §1.3.
* **The wide-aux growth is decided ONCE per wide pass (r168, TODO #70).**  `ggml_cuda_slab_wide_aux_alloc()`
  (the FA prefill staging arena's home) is called on **every** FA op of a prefill, and a refusal used to be
  returned per allocation: a starved region became hundreds of decisions, each able to evict a band of arena
  tables -- or evict one and then refuse on a boundary move that raced the MTP draft context -- while a
  queued graph still held the previous placement (the r86 fault shape).  A **VA-limit** refusal (the pinned
  narrow-2 region, the top of the mapping) is structural and latched in `wide_aux_denied_want` -- cleared by a
  `ring_set()` pass transition, by a boundary **shrink** in `work_alloc`, and on slab (re-)init -- so a request
  at least as large as the refused one returns immediately while a smaller one may still fit (a grow only
  ever raises the extent); a **snapshot-race** refusal (the boundary moved while the lock was dropped for the
  eviction) is recoverable and is retried, bounded to `GGML_CUDA_SLAB_WIDE_AUX_RACE_MAX` (4) attempts per
  pass because each attempt costs another arena-band eviction.  One `SLAB_WIDE_AUX ... refused for this wide pass` WARN per
  pass (not gated on `GGML_CUDA_SLAB_STATS`), and the per-pass count is the `aux_refused=` field of the
  `SLAB_STATS` line; the per-growth `SLAB_WIDE_AUX` diagnostic is unchanged (it is the sizing tool).  The
  shape is unreachable since r87 forces the prefill -> decode drop, so it is validated by code review plus a
  healthy-run no-op.  Record: `archive/work/todo70-rearm-wideaux/`.
* **The compute-buffer chunk follows a LIVE slab** (r139, issue #214): `GGML_COMPUTE_BUFFER_CHUNK_MIB`
  used to key on `ggml_cuda_slab_enabled()` (armed), which stays true after the slab declines at the
  first compute allocation.  A 12 GiB card that streams its host experts therefore had a 510 MiB
  layout rounded to 768 MiB (2 x 256 + one spare), 258 MiB the run cannot use.  The chunk is now gated
  on `ggml_cuda_slab_active(device)` via `ggml_backend_cuda_buffer_type_device()`: the allocation that
  creates the slab and every allocation on a declined device keep the percentage margin (561 MiB), and
  a live slab uses the chunk from the first allocation after it exists.  Text byte-identical on the
  streamed and arena arms, decode/prefill at parity.  `WORKLOG.md` 261025.012.
* **The FA prefill staging arena's size hint is a CEILING, not a target** (r156, issue #237).
  `launch_fattn` passes the F16 size of the K/V view **roots** (per-operand capped by
  `GGML_CUDA_FA_STAGE_MAX_MB`) so a growth step can jump towards the eventual size instead of climbing the
  1.25x ladder -- on Windows/WDDM a freed allocation stays committed, so the ladder strands ~5x the final
  arena (issue #138).  But the first FA call of a large-context prefill requests almost nothing (2 MiB at
  `-ub 512` on a 262144-token cache), and allocating the hint there commits the whole arena up front: 1 GiB
  **per context**, which since r125 includes the MTP draft context (its KV follows `-ctk`), so a `q8_0` draft
  KV cost more than the f16 default it exists to save.  `fattn_stage_try_get()` therefore takes
  `min(hint, 4x the request that just arrived)` (never below the 16 MiB floor), which right-sizes a short
  prompt and still reaches the hint in <= 3 steps for a deep one.  Do not "simplify" it back to
  `max(16 MiB, hint)`: the WDDM stranding it would fix is bounded either way, and the overshoot is not.
  `GGML_CUDA_FA_STAGE_PREALLOC=0` is the ladder A/B arm; `GGML_CUDA_SLAB_STATS=1` prints the per-growth
  `request=/cached=/alloc=` line.  `WORKLOG.md` 261027.007.
* **The VRAM limit now reports itself, and the "silent over-commit" reading is retired (r167, TODO #103).**  The run's free-VRAM **low-water mark** is sampled at every `>= 16 MiB` device allocation on
  *every* config — until r167 it existed only while the movable-boundary slab was active and printed only
  under `GGML_CUDA_SLAB_STATS`, so a dense/plain run (the shape #103 was found on) recorded nothing — and
  `GGML_CUDA_LOW_FREE_MIB` (default **512**, `0` = off, skipped while the slab is armed) warns **once per
  device** when an allocation leaves less than that free, naming the knobs (`-c` / `-ub` / `-ngl`,
  `GGML_CUDA_MIN_FREE_MIB`).  A refused allocation now reports free/total plus the low-water mark instead of
  only `cudaMalloc failed: out of memory`.  Nothing is refused and no default path changes; measured neutral
  in an interleaved A/B (a 15.8k-token 27B prefill).
  *Why the diagnosis moved:* #103's r135 cell ("1 GiB less free VRAM turns 13 s into 384 s") is **not** a
  llama.cpp path.  On this box HIP **refuses** an allocation that does not fit and never demotes a resident
  working set (a 30 GiB resident set reads at 505-513 GB/s with 1.7 GiB free), the at-the-limit cliff is
  ~50 MiB wide (15 754 MiB free: full speed; 15 704 MiB free: clean `ROCm error: out of memory`), and the
  only degradation a squeeze produces is **page migration of the *other* client's buffers** — 0-48 % of
  prefill, tracking GTT volume: one 16.4 GB holder BO is migrated whole (GTT 16.7 GB, 577 t/s at the same
  free VRAM where the same hold split into 64 MiB BOs migrates nothing and measures 1074-1077 t/s).  The
  FA staging stand-down, graph churn and clocks were each ruled out by measurement.  Record:
  `archive/work/vram-limit-103/`.  (It also replaces the "30x because the driver evicts resident weight pages"
  sentence in block 09's `GGML_CUDA_MIN_FREE_MIB` comment, since this block owns the tail of the same function.)
* **The block-10 arms of the Q8_1 cache fix** (r132, with block 08): the fused GLU -> Q8_1 site's key walk
  stops at the first pointer change (the fused write is keyed by the matmul's `src1`), and both of this
  block's gated-q8_1 launch arms — the fused norm+gate kernel and the GLU write — validate their sources
  with `q8_1_src_range_ok()` before launching.  `GREEDY-PURITY.md` §55.
* **`ggml_backend_cuda_graph_optimize` selects its own context's device** (r132): the MMB predicates the
  marking pass consults (`mmb_enabled()`/`mmb_cfg()`, per-device since block 06's r132 amendment) read the
  *current* HIP device, and under the Meta backend the pass is forwarded per child from meta
  `graph_compute`, where the current device is still the previously computed one.  `ggml_cuda_set_device()`
  is a no-op when the device already matches, so a single-device run is unchanged.
* **The slab's peer-access grants are per device and best effort, and a cross-device copy must ask before it**
  (r121, found validating TODO #94).  `ggml_cuda_vmm_map_phys` used to grant READWRITE for the owner and every peer in ONE
  `cuMemSetAccess` call and, on failure, silently retried with the owner only.  With three ~29 GiB slabs that
  call fails on the second and third device — the peers have no free VRAM left for the driver to build a
  29 GiB peer mapping — so devices 1/2 ended up owner-only, and the scheduler's layer-boundary
  `hipMemcpyPeerAsync` into their compute buffers was issued into an ungranted range: host-side
  `ROCm error: invalid argument` without `GGML_CUDA_P2P`, and a **GPU fault** (`HSA_STATUS_ERROR_MEMORY_FAULT`
  in `__amd_rocclr_copyBuffer`, "Page not present") with it.  That is what made `-sm layer` + `-ncmoe`
  abort at warm-up on Flash-Next (reproduced on the r120 base with no drafter attached).
  Now: own grant first, then **each peer individually**, the granted set kept in `ggml_cuda_slab.peer_mask`
  (a refused pair warns once), and `ggml_cuda_slab_peer_copy_ok(dst, nbytes)` decides the copy path — a
  destination **outside** every slab keeps the raw peer copy (plain memory stages inside the driver), a
  destination **inside** a slab needs the grants of *every* live slab, because a copy between two fully
  granted devices still fails while a third slab's grants are incomplete (measured: three 28 GiB slabs
  {0,1,2}/{0,1}/{0} fail 0→1, three 20 GiB slabs {0,1,2} succeed).  When it says no, both copy sites
  (`ggml_backend_cuda_cpy_tensor_async`, `ggml_backend_cuda_buffer_cpy_tensor`) use
  `ggml_cuda_peer_copy_staged`: a grow-only pinned buffer per (src, dst) pair, D2H on the source stream, H2D
  on the destination stream, and a `done` event guarding the reuse.  No env knob.  Cost: none where the
  grants complete (peer copies unchanged; tensor-split DFlash2 97.19 → 97.2 t/s, text identical); a host
  bounce on the refused pairs, which is what makes `-sm layer` + `-ncmoe 48` work at all (Flash-Next GSQ:
  265 t/s prefill, 48.4 t/s decode, greedy text identical to the `GGML_CUDA_SLAB=0` arm).
* **The fusion dispatcher** (`ggml-cuda-try-fuse.cu`): the matcher arms moved out of `ggml-cuda.cu`.
* **Rope/FWHT fusions** (M-RoPE and NEOX, with the q8_0 K/V cache `SET_ROWS` folded in), the paired GDN
  q/k norms, and the `ADD + rms_norm_q8_1` one-token fusion (`GREEDY-PURITY.md` §42).
* **The quantized-KV decode fusions (r187, PR #258, `GREEDY-PURITY.md` §74).**  With `-ctk/-ctv q8_0`
  `build_attn` rotates Q/K after their ROPE and V before the cache write, and for V the attention output
  before the projection — which turned every fusion above off on that arm: 726 kernel launches per token
  against 510 with an f16 cache (Qwen3-30B-A3B).  Five default-on terms put them back, all bit-identical and
  each with its own kill switch:
  * `GGML_CUDA_QK_ROTATE_HADAMARD` — the `GGML_CUDA_QK_ROTATE` pass also takes Q's rotation
    (`RESHAPE`, Hadamard `MUL_MAT`, `RESHAPE`, so `q_end = i + 7`) and **defers V's rotation** (the Hadamards
    between the chains, the `RESHAPE`/`VIEW`s they read and everything downstream of them) behind the Q chain,
    leaving the projections in front.  1-token graphs only (prefill keeps the stock order), and the whole
    rotate is skipped if a node left in front would read a deferred one.
  * `GGML_CUDA_FUSE_V_FWHT` — the fused K kernel (norm+rope+FWHT+q8_0 K/V `SET_ROWS`) rotates the V row
    itself with `ggml_cuda_fwht_warp<64, 32>` and the same lane->element quantize map, so the V FWHT launch
    goes away.  Single-use rotated V, not a graph output, 32-lane wave, source disjoint from the cache rows.
  * `GGML_CUDA_FA_COMBINE_FWHT` — at a 1-token FA whose **combine kernel** runs (`parallel_blocks > 1`) and
    whose output feeds the 64-wide rotation + an mmvq projection, `flash_attn_combine_results<D, true>` stages
    each row in shared memory, applies the same FWHT, stores it and publishes the projection's Q8_1 (the
    `GGML_CUDA_FA_COMBINE_Q8` mechanism, so `GGML_CUDA_FA_Q8_1`-style cache accounting is unchanged).  If the
    combine does not run the rotation runs as before and **no** cache entry is created; the plain `<D>`
    instantiation is untouched.  This is the one term whose kernel lives in block 05's TU — it is an
    extension of the combine-q8 code block 10 already owns (`fattn-common.cuh`), not a change to block 05's
    arithmetic.
  * `GGML_CUDA_QK_PAIR_FWHT` — `GGML_CUDA_ROPE_QK_PAIR`'s quantized form: Q's norm+rope+rotation is deferred
    to the V-rotation + K site seven nodes later and both run as one `rms_norm_mul_rope_f32_qk_pair<..,
    fwht_n, true>` launch (each block runs the single launch's body).  Q's rotation output is checked against
    everything the K half reads and the K/V cache rows against everything the Q half reads; an orphaned Q
    falls back to the single launch (with the FWHT when that is what was deferred).
  * `GGML_CUDA_FUSE_ROPE_FWHT` — a ROPE with **no** norm in front (Llama-style) runs as one
    `rms_norm_mul_rope_f32<.., no_norm = true>` launch, taking the K `RESHAPE`/`VIEW`/q8_0 `SET_ROWS` (and the
    V row when allowed).  **Any token count, so prefill takes it too** — it is the only term of the five that
    does, so it carries the prefill-logit obligation (`gate-prefill-logits.sh --ab
    "GGML_CUDA_FUSE_ROPE_FWHT=0"`, plus the `--ub 1` arm).  Fires on gpt-oss on our models, not on
    qwen/gemma (their ROPE follows a norm).
  All five key on the cache `SET_ROWS` being **`GGML_TYPE_Q8_0`**, and since **r199**/**r205** also
  **`GGML_TYPE_Q4_0`** / **`GGML_TYPE_Q5_0`** / **`GGML_TYPE_IQ4_NL`** on a wave32 device (PR #262, r205); a
  **non-quantized** cache (`f16`/`bf16`/`f32`) carries no rotation at all, so there is nothing to fold (see the
  r205 note below).
  Measured on gfx1201 1 GPU, Qwen3-30B-A3B Q4_K_M q8_0 KV: tg128 **141.2 -> 160.1 t/s (+13.4 %)**,
  @4096 **127.3 -> 140.1 (+10.1 %)**, launches/token **726 -> 510**; F16 KV unchanged (162.7 vs 163.1);
  gpt-oss-20b q8_0 **+4.0 % / +6.1 %**.  Records: `WORKLOG.md` 261031.005,
  `benchmarks/2026-10-31-kv-rotation-decode.md`, `archive/work/kv-rotation-decode/`.
* **The `q4_0` KV cache write fold (r199, PR #262).**  `-ctk/-ctv q4_0` is the cache type for the 16 GiB cards, and
  on r187 it kept the whole per-layer cache write: K and V each ran their own q4_0 `k_set_rows_quant`, V's
  rotation ran as `fwht_cuda<64>`, and Q and K took two norm+rope launches instead of the pair (702 launches per
  token on Qwen3-30B-A3B against 510 for the q8_0 arm).  `ggml_cuda_quantize_q4_0_group` quantizes one block from
  the 32 lanes of a wave, **bit-identical** to `quantize_f32_q4_0_block` (the sequential scan's **first** element
  of largest |v| via an `fmaxf` butterfly plus a ballot for its lowest lane, a NaN never winning, `vmax = +0` for
  an all-zero group, the reference's two rounding statements, lane `j` packing element `j` with `j + 16`), and the
  rope + FWHT kernels take the cache type as a **template value** (`kv`: 0 = no write, 1 = q8_0, 2 = q4_0) so the
  q8_0 instantiations are untouched — a runtime select cost the q8_0 kernel 12.8 -> 15.1 us on a 256-wide
  rotation.  Wave32 only (the group quantizer is one 32-lane wave; the matcher gates it on the **running device's**
  `warp_size` and the launch sites assert it).  `GGML_CUDA_KV_FOLD_Q4_0=0` is the kill switch.  Census (gfx1201,
  graphs off): **8547 -> 6915**, i.e. the q8_0 arm's count — the q4_0 `k_set_rows_quant` (960) and two thirds of the
  `fwht_cuda` launches (528 -> 192) are gone, replaced by `rms_norm_mul_rope_f32_qk_pair<..,128,2>` x336 and
  `rms_norm_mul_rope_f32<..,128,2>` x144.  Measured with `llama-bench -fa 1 -p 0 -n 128 -d 0,4096 -r 5`, 3
  interleaved rounds, one idle box per arch: **gfx1201 +10.7 % tg128 / +9.5 % @4096** (145.9 -> 161.6 / 129.5 ->
  141.7), **gfx1100 +12.0 % / +11.2 %** (176.4 -> 197.5 / 161.6 -> 179.7), **gfx1151 +2.5 % / +2.6 %** (53.9 -> 55.3
  / 51.5 -> 52.9); `f16` and `q8_0` KV are unchanged and the kill-switch arm reads stock on all three.  Purity:
  `--kv q4_0 --ub 1` prefill-logit A/B **-0.000000 / 100.000 %**, the same at the default ubatch on gpt-oss (the
  rope-only form, the one prefill path), `test-logits-width-probe` identical at `P=3584`/`P>=4096` for both models,
  greedy text byte-identical on six arms (1 GPU, 3 GPU `-sm tensor`, gpt-oss head 64, 35B `-ncmoe 40`, dense 27B,
  q8_0 KV) and on gfx1100/gfx1151, `test-backend-ops -o ROPE,SET_ROWS,FLASH_ATTN_EXT` 7059/7059.  MTP is flat
  (the r191 hold's gfx1201 cost does not reproduce at r198: 1 GPU bf16 76.5 vs 76.4 t/s, q4_0 74.6 vs 74.5, 3 GPU
  tensor q4_0 130.9 vs 130.1), Protocol A passes on dense and MoE, and the band gate is flat.  Record:
  `benchmarks/2026-11-01-kv-fold-q4_0-promotion.md`, `WORKLOG.md` 261101.005.
* **The `q5_0` and `iq4_nl` KV cache write folds (r205, `TODO` #120 closed).**  The same five folds now serve a
  **`q5_0`** or **`iq4_nl`** cache, so the last two quantized KV types stop keeping their per-layer write.
  `ggml_cuda_quantize_q5_0_group` reproduces `quantize_f32_q5_0_block` from one 32-lane wave (q4_0's first-of-largest
  seed, the reference's `-16` divisor and `min(31, (int8_t)(x + 16.5f))`, lane `j` packing `j` with `j + 16`, and
  `qh` — the one 32-bit word of 5th bits — written whole by lane 0 from a **ballot over the 32 lanes**);
  `ggml_cuda_quantize_iq4_nl_group` reproduces `quantize_f32_iq4_nl_block` (`kvalues_iq4nl[0]`'s seed,
  `best_index_int8` per element, and the reference's **16-term scale search**, which is order-sensitive: lane `j`
  computes term `j` and the terms are broadcast **in `j` order** and added one at a time, because a butterfly
  rounds differently).  The cache quantizer stays the kernels' compile-time `kv` value (now 0..4), the launcher's
  3-width x 2-`has_ff` x 2-`no_norm` matrix is written once by `RMR_FWHT_LAUNCH(NORM, KV)`, both types are
  wave32-only, and `GGML_CUDA_KV_FOLD_Q5_0=0` / `GGML_CUDA_KV_FOLD_IQ4_NL=0` are the kill switches.  Census
  (gfx1201, graphs off, 12-token decode): **8547 -> 6915** on Qwen3-Coder-30B-A3B (the q8_0 arm's count;
  `rms_norm_mul_rope_f32_qk_pair<..,128,3|4>` x336 + `rms_norm_mul_rope_f32<..,128,3|4>` x144 replace the 960
  `k_set_rows_quant` and 960 plain rope launches) and **9831 -> 9063** on gpt-oss-20b (its rope-only
  `FUSE_ROPE_FWHT` form).  Measured with `llama-bench -fa 1 -p 0 -n 128 -d 0,4096 -r 5`, 3 interleaved rounds:
  **gfx1201 `q5_0` +10.2 % tg128 / +8.8 % @4096** (155.9 -> 171.8 / 139.3 -> 151.5) and **`iq4_nl` +24.8 % /
  +22.1 %** (130.4 -> 162.7 / 120.1 -> 146.6); **gfx1100 +12.2 %/+11.1 %** and **+23.4 %/+22.8 %**; **gfx1151 flat
  (-0.1 %) and +0.5 %** (a 35B-A3B whose decode is not launch-bound, and where the fold does fire: 16139 -> 15839
  launches).  `f16`, `q8_0` and `q4_0` KV are unchanged against a pristine r204 build.  Purity: `--kv q5_0` /
  `--kv iq4_nl` `--ub 1` prefill-logit A/B **0.000000 / -0.000000 / 100.000 %**, the gpt-oss default-ubatch
  rope-only arm `0.000000 / 99.990 %` and `/ 100.000 %`, `test-logits-width-probe` identical at `P=3584`/`P>=4096`,
  greedy text byte-identical on 25 arms across gfx1201/gfx1100/gfx1151 (r204 == patched == switch-off, `q8_0`/
  `q4_0`/`f16` controls included), `test-backend-ops -o ROPE,SET_ROWS,FLASH_ATTN_EXT` 7059/7059, MTP Protocol A
  flat (67.0 vs 67.1 t/s, drafts 2816 / accepted 2059 both), the band gate flat.  **`bf16` is deliberately not
  shipped**: `attn_rot_k`/`attn_rot_v` require `ggml_is_quantized(type_k/type_v)`, so a bf16 cache has
  `n_rot_k = 0` and no fold pattern (`k_set_rows<float,int64_t,nv_bfloat16>` x960 + a plain rope x960, zero folded
  launches); the arm was written, measured and removed, and its `--ub 1` A/B read the same `-0.000001` as the
  noise-floor arm built from the identical code.  Records:
  `benchmarks/2026-11-01-kv-fold-q5_0-iq4_nl-promotion.md`, `WORKLOG.md` 261101.017, `GREEDY-PURITY.md` §74,
  `INVARIANTS.md`.
* **bf16 RoPE destinations (r103, `TODO` #83, filed and closed in r103)**: `rope.cu` instantiated float/f16 destinations for the NORMAL
  and NEOX modes but not bf16, and since r101 the iSWA `k_cur`/`v_cur` reorder lets the ROPE → VIEW →
  SET_ROWS fusion fire for Gemma's K — so `-ctk bf16 -ctv bf16` prefill aborted at `rope.cu:672`.  The four
  missing instantiations are in; the fused store is one `ggml_cuda_cast<D>`, exactly like the `SET_ROWS` it
  replaces, so it is **bit-identical** to the `GGML_CUDA_DISABLE_ROPE_SET_ROWS=1` chain (verified: KLD
  −0.000000 / 100.000 % at bf16 K/V) and faster than it (pp512 5136.70 vs 4973.06 t/s).
* **The FA accuracy instrument (r103, `tests/test-backend-ops.cpp`)**: `LLAMA_TEST_OP_NMSE=1` prints the error
  magnitude every case already computes, and `LLAMA_TEST_SEED=<n>` pins the random input so two arms are
  comparable (unseeded, an NMSE moves by up to 13x).  Plus the gemma-4 head-512 prefill-shape cases
  (kv 32768, nb 512, GQA 8, f16 and q8_0) that the family-switch criterion reads.
* **The GDN / attention-gate decode fusions** (r102, PR #200): four bit-identical fusions with their own
  switches — the qwen4exp alpha/beta BF16 projections plus `softplus(alpha + dt) * a` in one
  `mul_mat_vec_f` launch (`GGML_CUDA_FUSE_GATE_BETA_BF16`), the q/k l2 norm pair folded into the direct conv
  kernel (`GGML_CUDA_FUSE_GDN_CONV_NORM`), the attention gate's row-strided view read in place by the
  gate → Q8_1 kernel so its `CONT` copies nothing (`GGML_CUDA_FUSE_CONT_GATE_Q8_1`), and qwen4exp's GDN
  output `RMS_NORM * w` computed inside the gate kernel (`GGML_CUDA_FUSE_GDN_NORM_GATE`).  **Multi-sequence
  fix (r108, issue #204):** `GGML_CUDA_FUSE_GATE_BETA_BF16` launched the gate chain's `MUL` as the `mmvf`
  dst, so with more than one sequence in a ubatch the launch geometry was the consumer's
  `[nr, n_seq_tokens, n_seqs]` view against a flat one-channel `y`: every sequence but the first got
  sequence 0's alpha/beta gates (text stayed coherent; only multi-sequence serving saw it).  It now launches
  with the projection's own shape, which is the same memory written flat, so single-sequence launches are
  byte-identical and multi-sequence matches the unfused chain exactly.  `tests/test-fusion-gate-beta-multiseq.cpp`
  (also r108) is the regression gate: it needs no model, compares fused vs forced-unfused for a matrix of
  `(n_seq_tokens, n_seqs)` shapes and fails if the fusion stops firing (`GREEDY-PURITY.md` §49).  Two correctness
  rules came with them: the conv-norm fold is taken only when both SCALE outputs are disjoint from the
  conv's `x`/state/weight/output (the allocator may place them over the state or `x`, which the direct
  kernel still reads — without the check 35B-A3B varied run to run), and the GDN-norm fold has its skip and
  its emit at two different nodes, so **while a norm is pending no other fusion may start before its gate
  node** and the pending norm's own (dead) `MUL` is skipped.  With that guard the two abort tripwires the
  submitted form carried are unreachable rather than merely unlikely.
* **The verify-band arch extension** (r95, PR #192 + PR #193):
  `ggml_cuda_should_fuse_mul_mat_vec_q(..., verify_band = true)` admits **RDNA3_0** as well as RDNA4 via
  one `verify_band_arch` term.  That predicate is the single gate the three 2..8-token Q8_1
  pre-quantize fusions share — residual `ADD` + `rms_norm` → Q8_1, plain `rms_norm` → Q8_1, and gated
  unary → Q8_1 (plus the `GLU` → Q8_1 mark) — so one change admits all of them; their kernels are
  row-generic and write the values `quantize_q8_1` writes, so `W = 1..8` stay bit-identical.
  `gdn-conv.cu`'s `verify_ok` takes the same `(RDNA4 || RDNA3_0)` form, so the direct GDN conv covers
  the 2..255-token verify batches too and keeps its pre-existing single-device restriction.
  `GGML_CUDA_FUSE_Q8_1_VERIFY=0` / `GGML_CUDA_FUSE_GDN_CONV_VERIFY=0` still disable them; RDNA3_5 is
  excluded by the macro (`0x1100 <= cc < 0x1150`).
  **Restored at r367 (GitHub issue #373).**  The r353 re-cut rebuilt this block from a working chain that
  had lost the `verify_band_arch` term — `gdn-conv.cu` and `cpy-batch.cu` kept their RDNA3_0 halves, only
  this predicate was reduced to `GGML_CUDA_CC_IS_RDNA4(cc)`, and the function's own doc comment was even
  reflowed to claim "RDNA4 and RDNA3_0" (the r360 block-10 reflow), so the code and the prose disagreed and
  nothing failed.  Since the predicate is the single gate, every consumer lost the verify band on gfx1100:
  the five Q8_1 pre-quantize fusions *and* the two newer verify paths that ask it — `GGML_CUDA_FUSE_GATE_BETA_VERIFY`
  and r304's GDN gate/beta epilogue.  The amendment puts the r325 expression back in the block that
  INTRODUCES the predicate (block 08's `ggml-cuda.cu`); block 09's extraction carries it into `mmvq.cu`,
  where the delivered line lives.  Measured on gfx1100 (RX 7900 XTX, 27B Q4_K_M, MTP `draft-mtp`, prose
  prompt, `-n 700`, 3 interleaved rounds): **77.4 / 77.4 / 77.3 t/s with the band vs 74.7 / 74.9 / 74.9
  with `GGML_CUDA_FUSE_Q8_1_VERIFY=0` (+3.4 %)**, identical text (`2cbc569a7a76`), width probe `W=1..8`
  identical hashes and `maxdiff 0`, and the GDN epi's `gdn_epi: verify q4_K tokens 2` line present with the
  band and absent without it (r367 record: `../../benchmarks/2026-11-26-issue-373-rdna3-verify-band.md`).
* **The DSV4_HC_POST arm is chosen by the split mode** (r97).  The `hc_combine_norm` chain spelled out
  (scale → sigmoid → scale → repeat → mul → add → rms → mul) is faster than the op on **one** device
  (+0.9..+1.8 % prefill on qwen4exp IQ4_NL, gfx1151) and stays the default there, but the chain's
  broadcasts are split-state sensitive and it is **not correct under the Meta (tensor-split) device**:
  `test-llama-archs -a deepseek4` on 3× gfx1201 read NMSE 1.74e-01 vs the CPU reference through the
  chain and 6.5e-06 through the op.  `cparams.fused_dsv4_hc_post` therefore defaults to *on* whenever a
  Meta device is in play and to *off* otherwise; `LLAMA_FUSED_DSV4_HC_POST` still forces either arm.
* **The ring's teardown flush is unconditional** (r97): `ggml_cuda_async_input_flush_done` early-returned on
  `!g_async_input_on`, but since r90 the ring also carries the `set_tensor_async` snapshots *unconditionally*,
  so `GGML_CUDA_ASYNC_INPUT=0` left a pending done-event naming the stream the context destructor destroys
  and the next context on that device recorded on the dead handle (`invalid resource handle`).  A no-op when
  nothing is pending; both arms now give the same results.
* **The GDN output-norm fold takes a SILU gate too** (r353, contributor PR #357).  `ggml_cuda_gdn_norm_gate_match`
  accepted `GGML_UNARY_OP_SIGMOID` only (qwen4exp), but the qwen35 / qwen35moe / qwen3next / clover-moe gate is
  `ggml_silu` (`build_norm_gated()`), so on the delivery's own GDN families the fold never fired: the `RMS_NORM` +
  `MUL` of the layer's output ran as two kernels per decode step (48 GDN layers on the 27B).  The `gate -> Q8_1`
  kernel (`unary_gated_q8_1_norm_kernel`) was already templated on the gate op and
  `ggml_cuda_op_unary_mul_q8_1` already dispatched `SILU -> op_silu`, so the change is the matcher, the skip and
  the `ggml_cuda_can_fuse` unary-op argument -- the SIGMOID path is byte-for-byte the predicate it was.  The
  in-kernel norm reduces like `rms_norm_f32`'s strided path, so the fold is **bit-identical**: prefill-logit
  `--ab` at `--ub 1` / `--ub 4` / the canonical point reads −0.000000 / 100.000 %, greedy text unchanged on 27B
  and 35B-A3B (1 GPU and 3-GPU `-sm tensor`, plus a two-slot `--kv-unified` server), and the census
  (`GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS=1`) proves the arm is not vacuous: `fused silu=240` against
  `fused sigmoid=0` at default, `declined silu=240` with `GGML_CUDA_FUSE_GDN_NORM_GATE_SILU=0`.  Worth **+0.5 %**
  tg128 at depth 8192 on the 27B and **+0.9 %** on 35B-A3B (nothing at depth 0 beyond noise; `-npl 1,4,8`
  +1.1 / +0.1 / +0.05 %).  Gate: `scripts/gate-gdn-norm-gate.sh`; knobs: `DIAGNOSTIC.md` §7.1.
  The `xn->ne[3] != 1` shape guard is unchanged, so a multi-sequence ubatch still never matches this fold
  (the r108 / `GREEDY-PURITY.md` §49 class); `tests/test-fusion-gate-beta-multiseq` re-run 77/77 after the change.
* **The fold's gate node takes the skip's decision** (r355, contributor PR #361).  Widening the matcher at r353
  made it run on Qwen3.x too, and it ends with three whole-graph reader counts (`ggml_cuda_count_uses` for the
  `RMS_NORM`, for its `MUL`, and the gate `MUL`'s inside `ggml_cuda_find_mul_q8_1_matmul`) — and it ran **twice
  per GDN layer**, at the norm (the skip) and again at the gate, which then counted the gate `MUL` once more:
  **seven graph walks per GDN layer** wherever the node loop runs, against one for the unfused gate.  The gate
  node now takes the skip's decision (`gdn_norm_gate_at`; the pending norm has exactly one reader, the gate's
  `MUL`, so no other node can match it) and the three counts are one walk (`ggml_cuda_count_uses3`, with an
  already-counted value passed to `ggml_cuda_find_mul_q8_1_matmul` through a defaulted parameter).  Bit-identical
  — same kernels, launch for launch: census unchanged (`silu=96`/`528` on the 27B, OFF `declined=528`; 35B-A3B
  `60`/`300`), text identical on 1 GPU (graphs on and off), 3-GPU `-sm tensor` (both), 35B-A3B and a two-slot
  `--kv-unified` server, prefill-logit `--ab` at `--ub 1`/`--ub 4` −0.000000 / 100.000 %, and a re-run of the
  PRE-change matcher at every gate node (7 354 decisions, 0 mismatches, qwen35 / qwen35moe / qwen4exp).
  Worth **+2.1 %** graphs-off tg128 on the 27B (`fuse` 5.13 -> 2.91 ms per `graph_compute`, 1323 -> 752 ms over
  the same 234 158 calls); **flat with graphs on**, which is the default, because a replayed graph pays no host
  time — this is the cost #359's reporter measured as −1.8 % in a graphs-off harness, and the r353 fold's own
  defect, not a new feature.  Gate: `scripts/gate-gdn-norm-gate.sh` (+ `gate-lora-fusion.sh`, whose counted
  reader is the one this shortcut relies on); record: `archive/work/gdn-norm-gate-once/`.
* **Async graph-input ring**: batched uploads + lazy done event (PR #182), and the r90 fix that snapshots
  the source through the pinned ring — the scheduler uses `set_tensor_async` for a *CPU split's* output,
  which the next ubatch rewrites, so a direct copy from the caller's live pointer could read the next
  ubatch's bytes.  Default-on; `GGML_CUDA_ASYNC_INPUT=0` disables.  **The ordering state is per origin
  host thread** (r105, issue #201): r101-r104 keyed the per-origin map on `cudaStreamPerThread`, which is
  the sentinel `((hipStream_t)2)` — the same value in every thread — so there was exactly one origin per
  device and r101's per-origin ordering did not exist.  It is now keyed on `std::this_thread::get_id()`
  (uploads are still *issued* on `cudaStreamPerThread`; ordering is carried by the per-copy `ev` / batched
  `flush_ev`, never by a stream handle), only the owning thread may consume an origin's ordering state (a
  foreign wait may still *issue* its queue — the loader legitimately uploads from another thread — but must
  leave the owner's wait intact), the `has_flush` event is consumed even when the queue is empty, and the
  ring head wraps only after every origin's queue is issued and the device has drained (a foreign origin's
  *queued* uploads would otherwise be overwritten before they were ever issued).  `GGML_CUDA_ASYNC_INPUT_DEBUG`
  logs the origin count/thread id; the two-thread reproducer is in `archive/work/async-input-per-origin/`.
* **`GGML_CUDA_GDN_TAIL`**: the fixed-`D` sequential tail that makes a chunked-GDN prefill batch write its
  rollback snapshots (r91; `GREEDY-PURITY.md` §27).
* Graph-memory generations (`GGML_CUDA_GRAPH_MEM_GEN`) so a graph is recaptured when the pool / FA staging /
  H2D ring memory it captured is freed, **and when `ggml_cuda_slab_work_alloc` shrinks the work boundary**
  (the post-prefill drop hands the wide region back to the arena; a captured graph baked its addresses).
  Issue #187: without that invalidation a 4-stream MTP decode replayed a stale `set_rows` source and
  faulted with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`.
* **The replay guard compares the live tensors in place, over a source-packed store (r158).**  The guard
  (`ggml_cuda_graph_update_required`) runs on **every** `graph_compute`, not only after a rebuild: the
  scheduler mints a fresh `cgraph->uid` per split per compute (upstream #21764,
  `ggml_backend_sched_split_graph`), and the Meta rebuild mints fresh child uids, so the `uid` early-out
  cannot fire (verified with `GGML_CUDA_GRAPH_DEBUG=1`: zero "reused" lines on a decode).  Its old form
  therefore paid, per node per call, a 1048 B `node_properties prop = {}` zero-fill, a
  `sizeof(ggml_tensor)` (328 B) copy and a 1048 B `memcmp` — measured `__memcmp_evex_movbe` at **1.41 %**
  of a decode-only profile window (2x R9700, 35B-A3B `-ncmoe 40`).  Now `ggml_cuda_graph_props_match()`
  compares `cgraph->nodes[i]` **in place** (the same full node header, `src[]`/`view_src`/`buffer` object
  identity included) and then only the **non-null** sources' `data`/`ne`/`nb`, from a store packed to the
  sources a node has (`prop_nodes` / `prop_src_off` / `prop_srcs`) — measured: 1.4 sources per node, and
  70,752 -> 29,840 B per graph entry (**−58 %**, i.e. ~100 MB less host state at the 4526 keys a
  6000-token session reaches).  `memcmp` 1.41 % -> 0.58 % of the window.  The guard is *not* weakened: the
  node-header compare is byte-identical to the old one (which is also what makes the packed source run
  equivalent — a null/non-null layout change already fails it), and with the per-layer keys (r149) the
  old `src[]`/name churn it used to clean up no longer exists.  Together with it: the graph key is built
  **once** per call (it was built 2-3×, and `ggml_backend_cuda_graph_optimize` built and discarded one on
  every call while `GGML_CUDA_GRAPH_OPT` is off — `ggml_cuda_graph_get_key` 0.26 % -> 0.15 %), and
  `ggml_cuda_graph_check_compability` reads the arch **once** instead of a `cudaGetDevice()` runtime call
  per `MUL_MAT_ID` node.  **No throughput claim**: on this box the work was hidden behind the GPU (35B-A3B
  2 GPU +0.15 %, Flash-Next 2 GPU +0.75 % within noise over 6 pairs, 3-device dense and 1-GPU dense flat,
  even pinned to 2 CPU cores +0.7 %); it is worth what it saves on a host-limited box — CPU time, bus
  traffic and RAM.  The census is unchanged (`replay` identical in every pair) and greedy text is
  byte-identical in every arm; prefill-logit KLD 0.000000 / 100.000 %.
* **The M-RoPE section power is computed once** (r174, PR #249, briansp2020): in `rope_multi` and in the
  M-RoPE arm of the fused `rms_norm_mul_rope_f32`, every section arm multiplied its position index by the
  *same* `powf(theta_scale, iw/2)`, and adjacent lanes take different arms (`sector % 3`), so the divergent
  arms were serialized and `powf` executed once per arm taken.  It is hoisted once before the branch: same
  input, same value, i.e. **bit-identical** (the non-M-RoPE path and the "no arm matched, `theta_base`
  stays 0" case are untouched).  Kernel level on gfx1201: `rms_norm_mul_rope_f32` **3.20 -> 2.85 µs**
  (`__half` dst) and **3.06 -> 2.70 µs** (f32 dst) per launch, which is inside the wall-clock noise on
  RDNA4 (8 launches/token on a 4B) and **+0.25 to +0.65 % tg** on gfx1100 (7900 XTX: 35B-A3B Q4_K_M
  137.6 -> 138.6, 27B Q4_K_M +0.25 %, 9B Q8_0 +0.25 %).  Greedy text byte-identical on 4B Q8_0 / 27B
  UD-Q4_K_XL / 35B-A3B Q4_K_M, and the prefill-logit gate reads 0.000000 KLD / 100.000 % top-p at the
  default ubatch and at `-ub 1`; `test-backend-ops -o ROPE` 450/450.  **The submission's other half is
  deliberately NOT taken**: a GDN direct conv for 1-token decode (`gdn_conv_check`'s `T >= 2` gate dropped,
  with `ggml_cuda_ssm_conv_in_try_fuse` standing down so the two fusions cannot both claim the concat).  It
  only repays where the direct kernel also elides the q/k norm pair: there the launch count is equal and it
  measures **0 %** (its own author's gfx1100 35B-A3B Q4_K_M arm: 138.6 both arms, `GGML_CUDA_FUSE_GDN_CONV_VERIFY=0`
  control 138.7); where `gdn_conv_norm_match()` is refused (dense Qwen3.5 4B/9B/27B Q8_0) the `ssm_conv_in`
  epilogue was writing the whole CONCAT inside the mmvq for free, so the decode path gains a launch per GDN
  layer (`gdn_concat_tail`, 1.44 µs) and loses **-1.1 %** tg256 on gfx1201 — a fix would have to make the
  decode case conditional on the norm fold, and it would still need a measured win.  It also preempts the
  decode-only `ssm_prescan` 15-node fusion unconditionally, which no model here reaches but a Q8_0 GDN
  model with matching wiring could (`ssm_conv_l2_gatebeta` appears in no trace taken so far).  Record:
  `benchmarks/2026-10-29-gdn-direct-conv-decode.md`.

**Knobs.**  The slab/cache set listed under block 09, plus `GGML_CUDA_POOL_WIDE[_MIN_MIB]`,
`GGML_CUDA_SLAB_STATS` / `_GRAPH_TRACE`, `GGML_CUDA_ASYNC_INPUT_BATCH` / `_LAZY_DONE` / `_DEBUG`,
`GGML_CUDA_GDN_TAIL`, `GGML_CUDA_GRAPH_MEM_GEN`, `GGML_META_SPLIT_COPY`, `GGML_META_SEG_ASYNC`,
`GGML_CUDA_FUSE_GATE_BETA_BF16` / `GGML_CUDA_FUSE_GDN_CONV_NORM` / `GGML_CUDA_FUSE_CONT_GATE_Q8_1` /
`GGML_CUDA_FUSE_GDN_NORM_GATE` (r102, all default-on kill-switches; the first is multi-sequence-clean since
r108 and has a shipped regression test) and its r353 SILU widening
`GGML_CUDA_FUSE_GDN_NORM_GATE_SILU` + the `GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS` diagnostic,
`GGML_CUDA_DISABLE_ROPE_FWHT_SET_ROWS` (now live on iSWA archs, not only on the non-iSWA builder),
`LLAMA_KV_N_PAD_PREFILL`(+`_FROM`/`_MIN`).

**Split-state rule (r101).**  The Meta handlers may only accept a split the op can serve **locally**:
empty-or-whole per device for a per-row op, for a rotated-K `mul_mat`, and for the FA K/V of a
multi-sequence ubatch; a split that straddles the reduction is rejected, never approximated.  Every new
acceptance must come with the same-shape refusal for the straddling case (`GREEDY-PURITY.md` §45).

**Gate.**  The GDN output-norm fold (r102, SILU since r353): `scripts/gate-gdn-norm-gate.sh` (the census
mechanism on both GDN families at `-ub 1` and `-ub 8`, the switch's own non-vacuity, and byte-identical text
at `-ub 2/4/8/512`; `--kld` adds the `--ub 1`/`--ub 4` exact-fallback logit points).
Debugging the slab or the arena: `GGML_CUDA_SLAB_STATS=1` (arm/drop/destructor accounting,
`hole=0` and `outside_failed=0` are the acceptance signals).

---


### The FA prefill staging arena: two opt-in bounds (r159)

**What it is.**  `launch_fattn` dequantizes the K/V rows an op reads into a per-stream F16 arena
(`fattn_stage[]`) before launching, because reading the quantized cache once per *output* tile is slower
(worth +1.5 / +2.7 / +5.1 % pp at 8k/16k/32k on gfx1201, M0a).  The arena is transient (created and dropped
inside one op, per layer) but its **request** is O(`n_past + n_q`), which is what issues #138 (the growth
ladder strands ~5x its size on WDDM) and #237 (an eager ceiling commits up to 1 GiB at `-c 262144`) are
about.  r159 adds two **opt-in** bounds; the default arm is unchanged and bit-identical.

* **`GGML_CUDA_FA_STAGE_CHUNK=<rows>`** — the structural bound.  The op is launched **once per KV chunk**:
  convert that chunk into a one-slot ring, launch the same stream-K grid over it, fold, merge into the
  running accumulator with an online softmax, then normalize once at the end.  That needs a **per-row
  partial contract** in the prefill kernel: every block publishes `(unnormalized numerator, max, rowsum)`
  for its own rows — the no-seam (whole-tile-in-one-block) case included, which used to publish a
  normalized value and no meta at all — and the two stream-K fixup kernels hand the merged, still
  unnormalized value back instead of dividing (`float2 * kv_partial_meta`, nullptr = the shipping
  behaviour).  One `kv_start` int lets the chunk keep the two absolute-KV optimizations: the fully-masked
  group bitmap indexes `(kv_start + kb0*nbatch_fa)/FATTN_KQ_STRIDE` and the `KV_max` bound becomes
  `max(0, KV_max - kv_start)/nbatch_fa`; both are exact because chunks are `lcm(nbatch_fa,
  FATTN_KQ_STRIDE)`-aligned.  Arena: **64 MiB flat** at `=16384` (27B), vs 160 MiB at 33k / 1024 MiB at
  `-c 262144`.  Cost: +0.0 % at 32k, -4.1 % at 64k, ~1.5 % per chunk beyond the second (and the same shape
  in prefill-logit drift: KLD 0.001 at 2 chunks vs 0.0053 at 4).  **Facts a future edit must keep:**
  attention **sinks** belong to chunk 0 only (they add `exp(sink - max)` to the rowsum, so passing them to
  every chunk counts them `n_chunks` times); the no-seam publish must be gated on `k == 0`, not on a
  particular `stride_k` pass (a small `nbatch_combine`, e.g. 16, leaves the `warp_size` pass empty); the
  **packed** fully-masked-group bitmap cannot be sliced by a chunk start (its per-tile word count is derived
  from the launched KV length) so a chunked launch disables it — the **derived** (batch-wide) layout, which
  is what a single-sequence prefill uses, slices exactly; and a chunked launch runs `>= 2` chunks only (one
  chunk is the whole-prefix arena).  On a slab config the arena is served by the slab's wide-aux region and
  released at the prefill->decode drop, so this buys nothing there: leave it off.  Gate set: `gate-prefill-logits.sh
  --kv q8_0` (the chunked arm is a re-baseline, 2 chunks pass), `FLASH_ATTN_EXT` 6450/6450 **with chunking
  on**, `FLASH_ATTN_QSA` 26/26, the `W=1..8` probe (band untouched) and the pp matrix.  Records:
  `archive/work/fa-stage-chunking/` (`FINDINGS-2026-10-27-m3.md` = the numbers).
* **`GGML_CUDA_FA_STAGE_PREALLOC=2`** — the policy bound: one allocation of the root-based hint at the first
  request (r149 behaviour) instead of the r156 ceiling's ladder.  Allocation only, so numerics are
  bit-identical (the reporter's re-test: identical greedy text hash and PPL across every arm).  On WDDM it
  restores r149 (pp 592 -> 781 against r149's 791); the trade is the r149 **peak**, 1 GiB per context at
  `-c 262144`.  `0` = the pre-r53 1.25x ladder, `1` = the default ceiling.  A draft-context cap
  (`GGML_CUDA_FA_STAGE_DRAFT_MB`) was prototyped and **dropped**: it only lowered the draft arena's
  starting size and the context kept laddering (64 -> 417.5 MiB, late steps at 2:08), so it did not do what
  its name promised; `GGML_CUDA_FA_STAGE_MAX_MB` is the knob that actually bounds a draft.

### The RDNA3 decode fusions (r175, PR #250)

**What they are.**  Seven decode fusions contributed by `@briansp2020`, folded here because this block owns
the fusion dispatcher, the rope matcher and the MoE multi-token kernel (`mmvq-moe`) — no earlier block can
carry them.  Every one is **default-on with a `=0` kill switch**, bit-identical to the launch(es) it
replaces, and validated on the launch it removes:

| patch | what | knob | cost when off (30B-A3B, gfx1100/gfx1201) |
|---|---|---|---|
| FA combine publishes its output's Q8_1 | the attention output projection skips `quantize_q8_1` | `GGML_CUDA_FA_COMBINE_Q8` | 2.5 / 2.2 % |
| MoE gate/up+GLU publishes the down projection's Q8_1 | the down `MUL_MAT_ID` skips `quantize_q8_1` | `GGML_CUDA_MOE_GLU_Q8` | 2.1 / 1.0 % |
| the fused K norm+rope+SET_ROWS also writes the V row | the V `set_rows` launch goes away | `GGML_CUDA_ROPE_SET_ROWS_V` | 2.2 / — |
| MoE GEMV takes 4 rows per block (RDNA3_0) | half the y loads and warp reductions per wave | `GGML_CUDA_MOE_RPB_WIDE` | 3.6 / inert |
| MoE down + weighted reduction in one launch | the reduction node launches nothing | `GGML_CUDA_MWR_FOLD` | 1.0 / — |
| Q and K norm+rope in one launch | one launch per layer instead of two | `GGML_CUDA_ROPE_QK_PAIR` | 3.7 / 3.0 % |
| dense V/K/Q projections in one launch (RDNA3_0) | one ksplit launch instead of 2-3 | `GGML_CUDA_MMVQ_ROW_CONCAT` | 2.8 / inert |

**Facts a future edit must keep.**

* **The Q8_1 publishes write exactly what `quantize_q8_1` writes, including the padding.**  Both the FA
  combine and the GLU publish use its 32-lane `warp_reduce_max/sum` + `roundf` arithmetic verbatim; the GLU
  publish's row length is generally **not** a multiple of `MATRIX_ROW_PADDING` (768 on Qwen3-30B), so the
  block that completes a row's **last** group also zeroes that row's padding blocks — the arena is reused
  across graphs, so anything that walks a padded row later must not find stale blocks.  The FA publish takes
  only an unpadded row (`ne10 % MATRIX_ROW_PADDING == 0`), where the two layouts coincide.
* **The combine publish is indexed by the combine kernel's own unrolling,** `j_dst_unrolled*D + tid` where
  `j_dst_unrolled = (sequence*n_head + head)*n_tokens + token`, i.e. the flat element offset of the
  contiguous `[D*n_head, n_tokens*n_seqs]` row layout — correct for any token/sequence count because the
  q8 rows are in `(i13, i12, i11)` order.  Do not "simplify" it to a per-row index: that is the same value
  only at one token.
* **Neither publish checks that its consumer takes the mmvq path** (the `fwht_q8_1` matcher does, because it
  runs in the dispatcher; these run in the kernel).  That is harmless — an unused entry costs arena space for
  one graph — and at prefill the FA combine is not reached (`parallel_blocks == 1`), so measured peak VRAM is
  unchanged (27B, `pp8192`: 20.17 GiB both).  Re-check that if the combine ever runs at prefill widths.
* **A publish needs a self-resetting counter, and its `cudaMalloc` must not land in a captured graph.**  The
  counters (`GGML_CUDA_MOE_GLU_Q8_CNT`/`GGML_CUDA_MOE_RED_CNT`) follow block 10's existing `hc_q8_cnt`
  pattern: allocated on first use and zeroed once on the stream, then each kernel resets the counters it
  completes.  Both fire first on a 1-token decode step, i.e. after the prefill that has already sized the
  decode graphs' memory — do not move an allocation into a 1-token-only path that can run inside a capture.
* **The MoE down fold writes the reduction from the last expert lane of a row block,** in
  `moe_weighted_reduction`'s own order and expression (`sum = (e*scale)*w`, experts in order), and therefore
  also takes `8` rows per block to quarter the counter atomics.  It steps aside when the reduction output
  overlaps the expert-id tensor (later blocks of the same launch still read the ids).  Both fold paths are
  gated on `dst->ne[2] == dst->ne[3] == 1`, i.e. **one token**: a verify batch never takes them.
* **The row concat runs ahead of the dual-output fusion** (the submitter's order).  It preempts the
  dual-output on a pair of *equal-height* matmuls over one src1 — the dense FFN gate/up pair — which the
  dual-output is the older owner of.  Measured **neutral** on a dense 27B (row-concat off 43.05 vs on 43.13
t/s, gfx1100) and, once the submitter's `qwen3moe` model reorder is dropped, **identical either way**
  (30B: 192.8-193.6 vs 192.5-193.6 t/s, three alternating rounds), so it is kept as submitted and recorded
  here rather than reordered.  A `row_cat` template instance keeps the plain ksplit kernels byte-unchanged
  (an in-kernel segment check cost Qwen3.6 2 % with the feature off).
* **The submitter's `qwen3moe.cpp` graph reorder is NOT taken** (`LLAMA_QK_ADJACENT` does not exist here).
  It expands V and the raw K projection before the Q norm so the two norm+rope chains are adjacent, which is
  worth ~6.7 % of the 30B on top on gfx1100 (~3.3 % on gfx1201), i.e. the whole difference between +12.2 %
  and +19.7 % -- but it edits **upstream
  model code for all backends** to enable a CUDA fusion, on an arch family that is retired.  Without it the
  Q/K pair fires where the graph is already adjacent (Qwen3.6) and qwen3moe pairs rarely; the row concat
  still takes V/K/Q when the heights differ.
* **`GGML_CUDA_MOE_RPB_WIDE` and `GGML_CUDA_MMVQ_ROW_CONCAT` are RDNA3_0-gated** (`ggml_cuda_get_arch()` /
  the mmvq table id) because their launch geometry is row-count-only through `small_m` and the rows per
  block.  RDNA4's config depends on the row count twice more, so neither is armed there — do not widen the
  gate without that model.  Everything else is arch-free and fires on RDNA4 too (measured: 30B-A3B
  +6.9 %, 35B-A3B +2.9 %, dense 27B +0.4 % on gfx1201).

**Gates.**  Greedy text byte-identical to the previous release on 30B-A3B (both arches), 35B-A3B and dense
27B; `plain == draft-mtp` (width purity) on 27B dense and 35B-A3B at 1500 tokens, on 1 GPU and 2-GPU
`-sm tensor`, and 35B-A3B `-sm tensor -ncmoe 40`; prefill-logit KLD **-0.000000 / 100.000 %**; MTP Protocol A
unchanged (27B 3 GPU layer 51.6, tensor 100.5 -> 100.8); rule-5 `llama-batched-bench -npl 1,4,8` flat; the
per-patch switch-off deltas above; `test-backend-ops -o ROPE,MUL_MAT_ID` OK; no GPU faults.  Numbers:
`benchmarks/2026-10-29-rdna3-decode-fusions.md`.

#### r177 — the Q/K/V projection reorder and the dense row concat on RDNA4 (PR #252)

**What it is.**  Two of that PR's three graph-ordering patches, from `@briansp2020`, folded here for the
same reason (block 10 owns `ggml_backend_cuda_graph_optimize`'s fusion passes and `mmvq.cu`).

| patch | what | knob | worth (30B-A3B, gfx1100/gfx1201) |
|---|---|---|---|
| V/K projections move in front of the Q projection | Q can join the row concat and the Q/K norm+rope pair fires | `GGML_CUDA_QK_ROTATE` | 5.9 / 3.2 % |
| the dense row concat also runs on RDNA4 | one ksplit launch instead of 2-3 on RDNA4 too | `GGML_CUDA_MMVQ_ROW_CONCAT_RDNA4` | inert / 2.6 % |

**Why the reorder is needed.**  The model graph runs Q MUL_MAT, RESHAPE, RMS_NORM, MUL, ROPE and *then* the
V and K projections, so (a) the row concat's scan from the Q matmul stops at the Q norm (only V+K fuse) and
(b) the allocator hands the Q chain's freed buffers to V/K, so `ggml_cuda_qk_pair_k_at`'s overlap test
refuses the Q/K pair.  The pass matches the Q chain structurally, requires the nodes in between to be only
`MUL_MAT`/`RESHAPE`/`VIEW` and to read none of the Q nodes (resolving `view_src`), matches the K chain's
`RMS_NORM`/`MUL`/`ROPE` by identical rope parameters **and** position tensors, and then `std::rotate`s the
V/K block in front of the Q matmul — the same trick as the r175 shared-expert rotate, same nodes, one
stream, so it is bit-identical.  It is structural only (no data pointers), runs at every ubatch size, and is
idempotent (`j == i + 5` is the rotated shape, so a second pass declines).

**Facts a future edit must keep.**

* **The rotate sits in the alloc-deps half of the pass, i.e. it runs for the meta backend's `allocs_only`
  forward and NOT for `marks_only`.**  That is deliberate — the marks are per tensor and the fusion deps must
  be registered before allocation — but it means the two halves of a `-sm tensor` optimize see different
  node **orders**, so no matcher added to the marking half may depend on adjacency that this rotate changes.
  Verified byte-identical on 2-GPU `-sm tensor` (30B-A3B, text and prefill logits), which is the arm that
  exercises both forwards.
* **The pass is not arch-gated, and must not be**: it only re-enables fusions that are themselves gated
  (the row concat's own table-id gate, the Q/K pair's own matcher).  On both RDNA generations the reorder
  alone carries the whole win; the RDNA4 row concat is the increment on top.
* **The RDNA4 row concat needs every segment to have an even row count.**  RDNA4's single-token launch may
  take two rows per block and a 2-row block must not straddle a segment boundary; the check is `ne[0] % 2`
  on *every* segment including the main one.  RDNA3_0 keeps its own `small_m` + rows-per-block agreement
  rule.  **Do not widen the RDNA4 gate further**: the argument is that `ncols_dst == 1` makes
  `calc_nwarps_weight` row-independent, and that `two_rows` / `GGML_MMVQ_RDNA4_DECODE_GRID` / the
  `grid_stall_pad` block only change *which* block computes a row — a future row-count-dependent nwarps or
  VDR would break it silently, so re-check that predicate before touching it.
* **The submitter's third patch ships since r180** (`GGML_CUDA_MMVQ_CONCAT_REORDER`, PR #252 0003; see the
  r180 subsection below).  It needs a **quantized** `<= 256`-row weight and skips `Q8_0`, so it cannot fire
  in the UD quants (F32 `ssm_alpha`/`ssm_beta`) or in the Q8_0 quant; the measurement that took it is on the
  submitter's llama.cpp-quantized Qwen3.6-35B-A3B Q4_K_M (whose GDN small projections are Q4_K), and it is
  inert on every other GGUF we hold.

**Gates.**  Greedy text byte-identical to r176 on 30B-A3B (1 GPU and 2-GPU `-sm tensor`), 35B-A3B, dense
27B, Gemma4-31B and Flash-Next (`-ncmoe 48`, 2 GPU tensor); prefill-logit KLD **0.000000 / 100.000 %** at the
default ubatch and at `-ub 1`; MTP Protocol A on the dense 27B at 3 devices unchanged (layer 25.0 -> 51.7
t/s, acceptance 0.621; tensor 50.8 -> 101.2, acceptance 0.608; `plain == draft-mtp` text identical in both
split modes); rule-5 `llama-batched-bench -npl 1,4,8` flat (31.91/102.11/156.90 -> 31.94/102.20/157.18);
2-GPU `-sm tensor` 30B-A3B +4.7 % (d0) / +3.9 % (d4096); per-block build 2/2; `validate-set.sh` green;
no GPU faults.  Numbers: `benchmarks/2026-10-30-graph-order-r176.md`.

#### r180 — the GDN small-projection gather (PR #252's third patch)

**What it is.**  A second structural pass in `ggml_backend_cuda_graph_optimize`, placed right after the V/K
rotate and gated on RDNA3_0/RDNA4.  The Qwen3.5/3.6 GDN layers read the same normed input with
`ssm_beta` (32 rows), `ssm_alpha` (32 rows) and the `attn_gate` z projection (4096 rows), but sigmoid /
softplus / reshape nodes sit between them, so each ran as its own GEMV launch.  From the first
**quantized** `MUL_MAT` of `<= 256` rows (`a`), the pass scans up to 24 nodes ahead for `MUL_MAT`s with the
same `src1`, the same weight type, the same `K` and the same row stride (at most one of them larger than
256 rows), and `std::rotate`s up to 2 of them directly after `a`, so a group is at most 3 `MUL_MAT`s (the row
concat's cap) and `ggml_cuda_mul_mat_row_concat_try_fuse` runs them as one launch.

**Worth (gfx1201, 1 GPU, 3 interleaved rounds, `-fa 1 -p 0 -n 128 -d 0,4096 -r 10`).**  On the submitter's
file (lmstudio-community `Qwen3.6-35B-A3B-Q4_K_M`, sha256 `4ac6a06b…a410d`, 40 blocks with
`full_attention_interval = 4` → 30 GDN layers): tg128 **129.35 -> 132.93 (+2.8 %)**, d4096 **126.16 ->
129.65 (+2.8 %)**; `=0` returns 129.45 (≡ base).  With `GGML_CUDA_MMVQ_ROW_CONCAT=0` (gather on, concat off)
it is 130.7, i.e. the gain is the concat the gather enables.  Kernel census (`rocprofv3`, 44 decode steps):
44 808 -> 42 231 dispatches = **60 fewer launches per token** (30 layers x 2).  The submitter's +3.0 / +2.9 %
reproduce; their gfx1100 +3.5 % is their box.

**Facts a future edit must keep.**

* **Both skip guards are load-bearing, and neither is a tuning choice.**  A `MUL_MAT` whose output feeds a
  `CONCAT` within 8 nodes is never moved, because `ggml_cuda_ssm_conv_in_try_fuse` returns `j - i` and the
  nodes in between are never executed — so a node moved into that window would silently never run.  A
  `Q8_0` weight is never moved, because `ggml_cuda_ssm_prescan_try_fuse` matches the 16-node SSM chain **by
  position** (`alpha_w` at `i + 7`, `beta_w` at `i + 13`) and only fires when both small weights are `Q8_0`;
  moving one out of the window would silently drop the whole conv + l2-norm + gate/beta fusion.
* **The pass only reorders; it never fuses or elides.**  It moves a node earlier across nodes that a valid
  topological order guarantees cannot read it (its sources are the anchor's activation and its own leaf
  weight), so no reader is skipped and no buffer lifetime shortens.  Anything it enables is enabled by a
  fusion's own predicate at compute time.
* **It is arch-gated (unlike the V/K rotate) because it is a tuning pass, not a correctness enabler** — the
  fusion it feeds carries its own RDNA3_0/RDNA4 gate.  A new arch that wants it needs its own row-concat
  proof, not a wider arch list.
* **Purity is a decode-width property and was measured as one**: prefill-logit KLD **0.000000 / 100.000 %**
  at the default ubatch, at `-ub 1` and at `-ub 8` (the gather runs at every ubatch size; the row concat is
  `ne[1] == 1` only), greedy text byte-identical on 1 / 2 / 3 devices, in both MTP split modes (layer and
  tensor) and on the DFlash2 draft arm, whose `selector_hidden` is the only other `<= 256`-row quantized
  weight we hold (Q4_K, 256 rows) and which the gather does not match.

**Gates.**  The above plus MTP Protocol A unchanged (layer acceptance 0.62134 = 1951/3140, 51.6 t/s; tensor
0.60816 = 1937/3185, 101.5 t/s; `plain == draft-mtp` byte-identical in both split modes), rule-5
`llama-batched-bench -npl 1,4,8` flat (124.3 -> 127.2 / 322.5 -> 319.5 / 414.7 -> 417.3), the canonical
27B Q8_0 prefill-logit gate **0.000000 / 100.000 %**, per-block build 2/2, `validate-set.sh` green, no GPU
faults.  Numbers: `benchmarks/2026-10-30-graph-order-0003-r180.md`.

#### r198 — the dense row concat across a K-quant x Q6_K pair (PR #260)

**What it is.**  The r177 RDNA4 row concat required all three Q/K/V weights to share a type, but in the
K-quant "M" mixes `attn_v` is `Q6_K` in about half the layers while Q/K are `Q4_K`, `Q5_K` or `IQ4_XS`
(Qwen3-Coder-30B-A3B Q4_K_M: 12 of 48 attention layers; Qwen3.6-35B-A3B: 6 of 10), so V kept its own
launch.  `mul_mat_vec_q_ksplit_cat2<type, Q6_K>` runs the `Q6_K` body (with that segment's own row stride)
for V's row blocks and the launch type's body for the rest; both types must take the same nwarps (a
`static_assert`), every segment's row count must be even (a 2-row block must not straddle a boundary), and
the launch tensor must be the largest segment (its row count sizes the row guards).  The matcher takes
either graph order (the r180 rotate puts V first) and, in the mixed case, requires every segment that runs
the **launch** type's body to share the launch tensor's `nb[1]` as well as its type — the kernel passes one
row stride for those blocks, so a padded view would otherwise be read at the wrong offset.  Kill switch
`GGML_CUDA_MMVQ_ROW_CONCAT_MIXED=0` (it restores exactly the same-type-only matcher).

**The codegen lesson (this is why the first cut cost 7 % of MTP).**  The first submission turned
`mul_mat_vec_q_ksplit` into an inlined `__device__` body called by the kernel.  That compiled the
**multi-column verify kernels** differently on gfx1201 (Q4_K ncols 5: 118 -> 97 VGPRs, 864 -> 1029
instructions), and cost **6-7 % of MTP decode** (dense 27B, `draft-mtp`, 1 GPU 76.2 -> 70.7 t/s, 3 GPU
`-sm tensor` 133.4 -> 126.4) with an identical kernel/graph census, compute buffers, text and acceptance.
The re-cut moves the body verbatim into `mmvq-ksplit-body.inc` and `#include`s it into the unchanged kernel
and into the cat2 launch, so the pre-existing kernel's source tokens (and its compiled code) are unchanged —
verified with a per-kernel VGPR census of the MTP profile (the only new kernels are the two cat2
instantiations).  This is `GREEDY-PURITY.md` §80 and closed `TODO` #128.

**Reach and worth.**  Fires only on a GGUF whose attention mixes a K-quant with `Q6_K` (the UD files carry
`Q8_0` attention and are inert).  Qwen3-Coder-30B-A3B Q4_K_M, f16 KV, 3 interleaved rounds: tg128
**161.54 -> 162.57 t/s (+0.6 %)**, @4096 **137.69 -> 139.14 (+1.05 %)**, 3 GPU `-sm tensor` tg128
**171.62 -> 173.53 (+1.1 %)**.  Census: 168 `cat2` launches replace 168 standalone `Q6_K` launches over the
8-step run.  The MTP arm is fully restored: 1 GPU **76.4/76.4/76.3/76.5/76.3 -> 76.3/76.2/76.3/76.4/76.3**
and 3 GPU tensor **133.0/134.1/133.9 -> 133.8/134.2/133.8**, drafts 417/360 and 670/575 identical.

**Purity.**  Every row still computes its own one-warp dot product, so the concat is bit-identical: 30B-A3B
greedy text `1065 chars sha=000d77b327e9` (f16), `1131 chars sha=9fb5b1832d34` (q8_0 KV) and
`1019 chars sha=bbdb61ea2adb` (3 GPU tensor) identical base vs patch; 27B `draft-mtp n3`
`1270 chars sha=5dbf95984c65` identical.  `gate-prefill-logits.sh --ub 1 --ab
"GGML_CUDA_MMVQ_ROW_CONCAT_MIXED=0"` on the 30B (the model that reaches the cat2 path) reads **0.000000 KLD
/ 100.000 %**, and the canonical 27B Q8_0 gate **0.000000 / 100.000 %**.

**Cross-arch.**  The cat2 body is compiled out off RDNA4 (`if constexpr (table_id == RDNA4)`, else
`NO_DEVICE_CODE`): gfx1100 and gfx1151 build clean, run **0** cat2 launches, read byte-identical text
(`30B-A3B 1263 chars sha=8392d4044a0e` gfx1100, `35B-A3B 1177 chars sha=21eee00556dd` gfx1151) and decode
flat (gfx1100 208.99/211.03 -> 211.30/211.30 t/s, gfx1151 63.31/63.13 -> 63.03/63.03).

**Gates.**  The four-axis adaptive gate at `-n 3000` (27B, 1 GPU) is identical on every axis, including
acceptance: R 58.5/58.4 t/s (3303/1897 both), P 72.0/72.0 (2160/1730), C 80.0/80.1 (2408/2196), K 85.5/85.8
(375/372).  Rule-5 `llama-batched-bench -npl 1,4,8` (27B, q8_0 KV, 3 GPU tensor) **48.96/159.88/267.24 ->
49.91/162.90/270.66**.  `test-backend-ops -o MUL_MAT` 2445/2445; per-block build 2/2; no GPU faults.
Numbers: `benchmarks/2026-11-01-row-concat-mixed-r198.md`.

#### r182 — the 1-token router fold (PR #253)

**What it is.**  A 1-token MoE decode runs the router (`ffn_gate_inp`) as `mul_mat_vec_f<float,float,1,256>`
and then the fused topk-moe as a second launch.  `topk_moe_cuda` gains a `router` mode: block `b` computes
logit `b` with the same thread map, `float2` loads, `#pragma unroll 4`, `ggml_cuda_mad` calls and warp +
cross-warp butterfly as `mul_mat_vec_f`, writes it to the (still written, still allocated) logits tensor, and
the block that finishes last — a `__threadfence()`, then one atomic on a self-resetting counter in the last
`moe_red_counters()` slot — runs the **unchanged** selection.  One launch replaces two; the dispatcher arm
lives in `ggml_cuda_topk_moe_match_at` + `ggml_cuda_router_topk_moe_ok` (r176's topk-moe matcher refactored
out so the router path can reuse it).

**Worth (1 GPU, `llama-bench -r 5`, two interleaved rounds, on vs off).**  gfx1100 Qwen3-30B-A3B Q4_K_M
(128 experts) tg128 **205.1 -> 212.0 (+3.1 %)**, d4096 **180.2 -> 183.1 (+1.7 %)**; Qwen3.6-35B-A3B
(256 experts) tg128 **141.1 -> 142.8 (+1.2 %)**, d4096 **+1.1 %**; gfx1201 the 128-expert model **+1.7 %**
(noisy) and the 256-expert model flat, because it **steps aside on RDNA4 above 128 experts** (`0002`), where
the one launch measured -0.3..-0.5 % on our R9700 and -0.8..-1.0 % on the submitter's.  Kernel census: the
per-layer router GEMV is gone; the `mul_mat_vec_f<...,1,256>` that remains is the **shared-expert** gate.

**Facts a future edit must keep.**

* **It is a 1-token shape; the width is the gate.**  `ggml_nrows(logits) == 1` in the dispatcher and
  `n_rows = 1` in the launch.  A verify batch (`n_tokens > 1`) must not fold: `mul_mat_vec_f` accumulates in
  a different order at `ncols_dst > 1` and the selection's row map is per-row blocks.  With a speculator the
  fold is therefore inert (a verify batch is wider than one token); it is a plain-decode win.
* **The election is a device-wide barrier inside one launch, and it needs the logits write.**  The fold
  elides the *launch*, never the tensor or its write, so another consumer of `logits` still works (any
  consumer is later in node order).  Do not replace the write with a private scratch buffer.
* **The counter is the last `moe_red_counters()` slot** (`GGML_CUDA_MOE_RED_CNT - 1`), which the MoE down fold
  cannot reach (`mmvq-moe.cu` indexes `red_cnt + blockIdx.x` under `dst->ne[0] <= 2*CNT - 2`).  Per (device,
  stream), zeroed at allocation, reset before return; a launch aborted mid-kernel leaves it non-zero (the same
  caveat the down fold carries).
* **The predicate mirrors the dispatcher's chain, in its own order** — F32 weight/activation/output,
  contiguous, `x->ne[1]` in 64/128/256, wave32, `!mmb_supported_mm`, `should_use_mmvf`, the same block-size
  choice, plus a refusal of a bias, a delayed softmax, a Hadamard-hinted router and a padded compute-buffer
  `src0`.  Keep it in sync with `ggml_cuda_mul_mat` (the `ggml_cuda_mul_mat_takes_mmq` discipline).
* **`0002` is a per-device tuning step-aside, not a correctness rule**; a new arch needs its own measurement.
  `GGML_CUDA_ROUTER_TOPK=0` is the A/B arm and the kill switch.

**Gates.**  Greedy text byte-identical on/off (30B-A3B on gfx1201 + gfx1100, 35B-A3B on gfx1100); the
**decode-band** prefill-logit probe `gate-prefill-logits.sh --ab "GGML_CUDA_ROUTER_TOPK=0" --ub 1` (every
token a 1-token graph, the fold firing) **0.000000 / 100.000 %** on 30B-A3B (gfx1201) and 35B-A3B (gfx1100);
canonical 27B Q8_0 gate **0.000000 / 100.000 %**; `test-backend-ops -o TOPK_MOE` **608/608**; MTP Protocol A
unchanged (51.53 t/s, acceptance 0.62134); rule-5 batched bench inert at npl>1; per-block build 2/2;
`validate-set.sh` green; no GPU faults.  Numbers: `benchmarks/2026-10-30-router-topk-fold.md`, record
`archive/work/router-topk-fold/PROMOTED.md`.

#### r183 — the GDN decode folds (PR #256) and the 2-D copy guard

**What it is.**  PR #256's four patches, all of them the follow-up the #249 review asked for, plus a load-abort
fix found while setting up its Flash-Next arm.

* **The direct conv also writes the recurrent snapshot tails** (`GGML_CUDA_DISABLE_GDN_CONV_SNAP=1` off), so
  where the direct conv runs the `CONCAT` and the snapshot `CPY`s launch nothing.  Taken only when a runtime
  byte-span check shows nothing between the CONCAT and the conv writes over `state`/`x` or touches a snapshot
  destination and the destinations are disjoint; the batched-copy run stops at a folded snapshot `CPY` so
  `cpy_batch` cannot swallow one.
* **The conv-state gather fold** (`GGML_CUDA_FUSE_GDN_CONV_GATHER=0` off): `build_rs`'s `GET_ROWS` of the conv
  cache, feeding a CONCAT the direct conv takes, is deferred like the GDN state gather, and the direct kernel
  reads the cache row itself (row id = the gather's `src[1]`) with each channel's three state values held in
  registers before the snapshot writes, one of which is the write-back to that row.  One sequence, at most 16
  tokens, the CONCAT the gather's only reader, only folded snapshot `CPY`s writing the cache before the conv.
  A CONCAT over a deferred gather the direct conv does not take **aborts** rather than reading an unwritten
  `GET_ROWS` (the tripwire is asserted in `write_tail` and at the CONCAT).
* **The 1-token direct conv** (`GGML_CUDA_FUSE_GDN_CONV_DECODE=0` off): the #249 re-submission, now gated on
  `gdn_conv_norm_match() > 0` **and** on the decode-only `ssm_prescan` not taking the conv first, with the
  `ssm_conv_in` stand-down using `continue` instead of `return 0`.  The gate is data-pointer dependent, so it
  lives in the compute-time matchers (`match_at_concat` / `match_at_conv`, which every compute-time site calls);
  `graph_optimize` uses the structural `ggml_cuda_gdn_conv_pattern_at_concat`, a superset, so its alloc deps
  cover every case the compute-time matchers take.
* **The norm pair's overlap test follows what the kernel READS (r320).**  The fold writes both normalized
  outputs while the conv still streams from memory, so `gdn_conv_norm_match()` refuses a layout where a SCALE
  output overlaps `x`, `w` or the conv output -- and the conv state, **unless that state's `GET_ROWS` is a
  deferred gather** (`ctx.gdn_deferred_gathers`): then the direct kernel reads the cache row through the
  gather's row id (`state_ids`) and never dereferences `m.state->data`, so the dead `GET_ROWS` output may
  carry the q output.  The cache tensor (`root->src[0]`, the row the kernel really reads) takes its place in
  the test.  This is the CPY-snapshot verify shape only (one sequence, `T <= 16`); the rollback `SET_ROWS`
  store has its own kernel (`gdn-conv-store.cu`, block 10's store) and never enters this matcher, which is
  why the `draft-dflash` and `draft-mtp-adaptive` verify bands are untouched.  What it fixes: a verify batch
  whose q output spans the state buffer (`128*nk*T` floats against `3*C`, i.e. `T >= 6`) used to run the two
  norms as a separate kernel per GDN layer; measured **0.02 %** of decode on the one delivery arm that reaches
  it (`--spec-type ngram-mod --spec-ngram-mod-n-max 15`), and inert on the DFlash2/MTP/ngram-mod-at-7 arms.
* **The shared-expert gate fold** (`GGML_CUDA_FUSE_SHEXP_GATE_SIGMOID=0` off): `MUL_MAT`(one gate row) ->
  `SIGMOID` -> `MUL` -> `ADD` runs in the `mul_mat_vec_f` launch the gate would take anyway; every block
  recomputes the one gate row and applies `sigmoid_mul_add_f32`'s own `op_sigmoid` and its
  `#pragma clang fp contract(off)` expression to its slice.  BF16/F32 gate weights only, decode/verify band,
  and the gate, the sigmoid and the product may have no other reader.
* **The 2-D copy guard**: `ggml_cuda_cpy_as_memcpy_2d` keeps upstream's `cudaMemcpy2DAsync` fast path only
  while the padded span (`height*pitch`) fits the tensor's own allocation.  A 2-D copy of a view of a
  *mirrored model weight* is refused with `invalid argument` when the weight sits in the slab region, which
  made `Flash-Next GSQ-IQ3_XXS -sm tensor -ncmoe 48` abort at load on r182 and earlier (device 1,
  `blk.1.ple_conv1d.weight`'s column view, qwen4exp's PLE conv; `GGML_CUDA_SLAB=0` and `-sm layer` both
  loaded).  The scalar kernels are the bit-identical fallback, and no other model we hold reaches the path
  (0 2-D copies in an instrumented decode+prefill run of 35B-A3B, 4B Q8_0, 27B and gpt-oss).

**Worth (1 GPU, `llama-bench -r 5`, two interleaved rounds, all four on vs all four off).**  gfx1100
Qwen3.6-35B-A3B Q4_K_M tg128 **142.3 -> 150.6 (+5.9 %)**, d4096 **139.0 -> 146.9 (+5.6 %)**; gfx1201 the
same model **105.0 -> 108.4 (+3.3 %)**, d4096 **+3.4 %**; dense 27B UD-Q4_K_XL **+1.7 %**; Qwen3.5-4B Q8_0
neutral.  Decomposed on gfx1201: `0003` alone **+0.3 %** (it is the enabler, not the win — exactly what #249
measured), the snapshot fold **+2.2 %**, the gather fold **+1.0 %**.  The shared-expert gate fold is inert on
every quantized model we hold (its gate weight must be BF16/F32) and measures **+0.6 %** on Flash-Next
GSQ-IQ3_XXS tg128.  The submitter's +7.2 % (7900 XTX) / +5.6 % (R9700) against r176 reproduce in direction;
against r182 they measure +5.9 % / +3.3 % here.

**Facts a future edit must keep.**

* **The folds were inert on a multi-device graph until r186** (the pre-existing `gdn_conv_enabled()` required
  one device unless `GGML_CUDA_CONV_FUSION_MULTI=1`).  **r186 removed that gate** — see the section below — so
  the recommended `-sm tensor -ncmoe` server shape now gets all of them.  The sentence in the r183 release note
  that said otherwise is historical.
* **`0003` must keep the `gdn_conv_norm_match() > 0` gate.**  Relaxing it re-opens the #249 loss: where the
  norm fold is refused the `ssm_conv_in` epilogue's free CONCAT write is replaced by a separate launch.
* **The overlap test tests the buffers the kernel reads, not the nodes it was handed** (r320).  `m.state` is
  dead only when the gather feeding it is deferred; a future fold here must make the same distinction rather
  than drop the state test (the contributor form of this patch simply skipped it) or keep refusing a layout
  the kernel never reads.
* **The compute-time matchers and `graph_optimize` must keep deciding the same way** — the decode gate reads
  data pointers, so a new compute-time caller goes through `ggml_cuda_gdn_conv_match_at_concat` /
  `_at_conv`; only `graph_optimize` may use the structural `_pattern_at_concat` (a superset).
* **The gather fold's tripwire is deliberate** (an abort, not a wrong read), and the direct kernel's
  "read the state row, then write it back" order (preload into registers first) is load-bearing.
* **`0004` elides stores, never tensor identities**: it needs BF16/F32 gate weights and needs the gate,
  sigmoid and product to have no other reader.

**Gates.**  Greedy text byte-identical on/off (35B-A3B 1 GPU, 4B Q8_0, 2-GPU `-sm tensor -ncmoe 40`, Flash-Next
`-sm layer`); `gate-prefill-logits.sh --ab "<all four off>" --ub 1` **0.000000 / 100.000 %** on 27B Q8_0;
canonical 27B Q8_0 gate **0.000000 / 100.000 %** against the r182 base; MTP on 35B-A3B `n_max 7` identical
(362/203); `--parallel 2 --kv-unified` server clean; Flash-Next `-sm tensor -ncmoe 48` now loads (and matches
the `GGML_CUDA_SLAB=0` arm's text); per-block build 3/3 `--fast`; `validate-set.sh` green; no GPU faults.
Numbers: `benchmarks/2026-10-30-gdn-decode-folds.md`; records `archive/work/gdn-decode-folds/PROMOTED.md`
and `archive/work/cpy-2d-memcpy-guard/README.md`.

**r320's arm for the norm-pair overlap test** adds one instrument to that list: `test-logits-width-probe`
with `KV=q8_0` reads `W=6,7,8` as **deferred-gather refusals** on the pre-r320 build (a census in the matcher
shows `deferred=1 base=overlap_state`) and folds them afterwards, with the probe's `W=1..8` and
row0/row1 hashes byte-identical across r319 and r320 on the dense 27B and the MoE 35B-A3B at `P=3584` and
`P=4096` (and against `GGML_CUDA_DISABLE_CONV_FUSION=1` and each fold kill switch).  Without that census the
probe arm is vacuous for this class: the fusion-decision change moves no hash.

#### r186 — the conv fusion (and all four r183 folds) run on every device count

**What it is.**  `gdn_conv_enabled()` / `ple_conv_enabled()` no longer test
`ggml_backend_cuda_get_device_count() <= 1`.  On 2026-09-23 (r13) the depthwise conv1d fusion was found to
produce a different greedy continuation under a 3x R9700 `-sm tensor` split while the raw ops and the upstream
`SSM_CONV+SILU` fusion agreed byte for byte, and it was gated to single-device graphs until root-caused
(`archive/work/closing-the-gap/2026-09-23-gfx1201-conv-fusion-tensor-split.md`).  **That divergence no longer
reproduces**, so the gate is gone: the fusion (and the r183 snapshot / gather / 1-token folds that ride it)
now run on `-sm tensor` and `-sm layer` as well, which is the recommended multi-GPU server shape.

**Evidence (gfx1201, r186 tree).**  `test-logits-width-probe` at `P=4096`, fused default vs
`GGML_CUDA_DISABLE_CONV_FUSION=1` — bit-identical `W8` and row-0 hashes on eight arms: 27B IQ3_S on 1 GPU,
2 GPU (`0,2`) tensor, 3 GPU tensor and 3 GPU layer; 35B-A3B Q3_K_M 3 GPU tensor and 3 GPU layer; 35B-A3B
Q4_K_M 3 GPU tensor with `-ncmoe 40`, with and without the expert-cache arena — with the direct conv
confirmed running on the shard (`C=2560` for 3 devices, `C=5120` for 2) and the snapshot fold active
(`snap=1`).  Greedy text identical on 4B Q8_0 (1 GPU, 3 GPU tensor), 27B Q4_K_XL (3 GPU tensor + layer) and
35B-A3B Q4_K_M (3 GPU tensor, and `-ncmoe 40`).  MTP Protocol A identical text **and** acceptance on both
split modes (3 GPU tensor: acc 0.63244 = 2445/3866; 3 GPU layer: 0.58861 = 1850/3143).  A DFlash2 draft arm
(35B-A3B + `draft-dflash n_max 5`) identical text and acceptance (0.52806 = 1449/2744).  The prefill-logit
gate on 3 GPU tensor reads mean KLD **0.000000** / same-top-p **99.990 %** for the fused arm against the
unfused one.  `test-backend-ops` SSM_CONV 60/60, CONCAT 183/183, CPY 251/251, 3/3 backends; per-block build
2/2 `--fast`; no GPU faults.

**Worth (3 GPU `-sm tensor`, `llama-bench -r 5`, three interleaved rounds, fused vs disabled).**
27B IQ3_S tg128 **58.52/58.54/58.72 -> 61.85/61.90/62.01 (+5.7 %)** and pp2048 **1938.9 -> 1965**ish
(+1.1 %); 35B-A3B Q4_K_M tg128 **118.7 -> 122.1 (+3.0 %)** with prefill flat.  Rule-5
`llama-batched-bench -npl 1,4,8` total t/s flat (+0.4 / -0.2 / -0.1 %).  Numbers:
`benchmarks/2026-10-31-conv-fusion-multi-device.md`.

**Facts a future edit must keep.**

* **The divergence was never root-caused** — the reach is *empirical*, not proven.  The likely fix is r183's
  rework of exactly the suspect area (the snapshot write moved into the conv kernel and the conv-state gather
  was deferred into it), but nothing establishes that.  A config outside the matrix above is unproven, which
  is why release gate 14 carries a multi-device arm.
* **`GGML_CUDA_CONV_FUSION_MULTI` is retired, not renamed.**  It only ever countermanded the gate; forcing the
  fusion on is now the default.  `GGML_CUDA_DISABLE_CONV_FUSION` (§7.3, presence-only) is the off switch and
  the A/B arm everywhere.
* **Do not re-add a device-count test to "restore purity".**  If a divergence is ever found again, gate it on
  the *config* that shows it with a witness, not on a device count that also disables the bit-identical
  `-sm layer` arms.

#### r188 — the shared-expert lane's Q8_1 publish (PR #259)

**What it is.**  The r175 GLU Q8_1 publish covers the **routed** lanes only: the 1-token fused MoE gate/up+GLU
kernel (`mul_mat_vec_q_moe`) writes each routed expert's GLU row into the quantize cache, so the routed down
`MUL_MAT_ID` skips its `quantize_q8_1`.  A model with a **shared expert** writes one more lane (the last
`blockIdx.y`, into `fusion.shared_dst`) and the shared down `MUL_MAT` then ran its own quantize.  The shared
lane now publishes too, into its own cache entry keyed on the **shared GLU node** (`fusion.shared_dst`, the
key that down looks up), with its counters in the lane **after** the routed ones
(`lane = gridDim.y - 1 = nchannels_dst`) and the same 32-lane `warp_reduce_max/sum` + `roundf` arithmetic and
zeroed padding blocks as `quantize_q8_1`.  `GGML_CUDA_MOE_SHARED_GLU_Q8=0` is the kill switch; it is nested
inside the routed arming block, so `GGML_CUDA_MOE_GLU_Q8=0` (and every condition that stands the routed
publish down: not a 32-lane wave, not one token, `n_ff % QK8_1 != 0`, non-contiguous `dst`, the counter
budget) stands both down.  That nesting is the invariant, not an accident — it is what guarantees the host
arms exactly the predicate the kernel implements, so a cache entry cannot exist that nothing filled.

**Reach is a quant property (the one fact that decides whether a claim about this is meaningful).**  Block
08's `shexp_down_gate` fusion (`shexp_down_gated_q8_0`) already consumes the shared GLU + shared down when
`ffn_down_shexp` is **Q8_0**, and every Unsloth **UD** quant keeps that tensor at Q8_0.  On those files the
shared down node does not exist, so this publish is inert — measured **839 launches/token before and after**
(`UD-Q4_K_M`), with `shexp_down_gated_q8_0` in the census.  It fires where the shared down is its own node
(conventional quants: the LMStudio `Q4_K_M` with Q6_K shared tensors, `UD-IQ3_S`), which is the file class
the submitter measured.  **Quote the GGUF with any number.**

**Worth.**  One launch per layer: Qwen3.6-35B-A3B launches/token **748 -> 708** (gfx1201) and **688 -> 648**
(gfx1100).  LMStudio `Q4_K_M`, 1 GPU, three interleaved rounds: gfx1201 tg128 **139.54 -> 141.10 (+1.1 %)**,
@4096 **136.47 -> 137.53 (+0.8 %)**; gfx1100 (7900 XTX) tg128 **177.90 -> 182.56 (+2.6 %)**, @4096
**178.16 -> 182.28 (+2.3 %)**.  Rule-5 `llama-batched-bench -npl 1,4,8`: +1.1 % at 1 slot, flat at 4/8 (a
multi-token batch never publishes).

**Gates.**  `gate-prefill-logits.sh --ab "GGML_CUDA_MOE_SHARED_GLU_Q8=0" --ub 1` **0.000000 / 100.000 %** (the
published blocks are `quantize_q8_1`'s, bit for bit); default-ub prefill logits unchanged; greedy text
byte-identical at 1 GPU, 2 GPU `-sm tensor` (both x8 pairs), 3 GPU `-sm tensor`, 3 GPU `-sm layer`, a
`-ncmoe 20` arm and on gfx1100; MTP identical text **and** acceptance on a dense 27B in both split modes
(inert) and on a firing MoE arm (35B-A3B `UD-Q4_K_M` with `GGML_CUDA_DISABLE_SHEXP_DOWN_GATE=1`);
`test-backend-ops -o MUL_MAT_ID` 931/931; no GPU faults.  Rule: `GREEDY-PURITY.md` §75.  Numbers:
`benchmarks/2026-10-31-shared-glu-q8.md`; record `archive/work/shared-glu-q8/README.md`.

#### r189 — the r183 2-D copy guard gets a vectorised fallback (`cpy_2d_vec16`)

**What it is.**  r183's guard (above, `ggml_cuda_cpy_as_memcpy_2d`) keeps `cudaMemcpy2DAsync` only while a copy's
**padded** span fits the tensor, and sends everything else to `cpy_scalar<cpy_1_scalar<float,float>>` — three
integer divisions and three modulos per element.  That fallback is reached in the delivery: qwen4exp with a
quantized indexer key cache (`-ctk q8_0`; the fused `INDEXER_SCORE`/`INDEXER_FILL` path is F32/BF16/F16 only)
takes the per-op chain and makes **one refused copy per layer per prefill chunk** (`w=512 sp=2048 dp=512`,
`h` = the QSA index-block count).  r189 adds `cpy_2d_vec16`: when the guard refuses a 2-D copy of two **F32**
tensors whose width and pitches are multiples of 16 B (both pointers 16-B aligned), copy the same block with one
16-byte unit per thread and the row index from the grid — bit-identical, no division.  Every other type, every
unaligned geometry and every copy the guard allows is unchanged, and **the guard itself is untouched**.

**The refusal is signalled, not inferred.**  `ggml_cuda_cpy_as_memcpy_2d` writes `width` before its
`spitch < width || dpitch < width` rejection as well, and that rejection is a *different* case (self-overlapping
rows, which need the flat element mapping), so the caller gets an explicit `guard_refused` out-parameter.  A
"non-zero width means the guard refused" test would send such a geometry to a row-per-row copy.  Rule:
`GREEDY-PURITY.md` §76.

**Worth — a regression fix, not a perf win, and it must be recorded as one.**  Refused-copy kernel time on a
105k-token prefill (gfx1201): **1010 -> 637 ms** (`cpy_scalar<float,float>` 1433.75 ms / 12428 calls ->
423.91 ms / 2732 + `cpy_2d_vec16` 636.77 ms / 9696); wall time **flat** — `pp16384` 339.3 vs 339.3, `tg64 @
d49152` 26.7 vs 26.7, deep-arm generation 30.9 vs 30.4 t/s — because on the delivery's arms the copies are
prefill-phase and ~0.3 % of the prefill's kernel time.  The campaign that found it measures 5.20 -> 1.83
ms/token on its sparse/pool **decode** shape; the delivery's refused copies stay prefill-phase even with
`LLAMA_KV_RESIDENT_CELLS` set (no per-step refused copy appears), so that decode delta is the campaign's arm,
not ours.

**Gates.**  Greedy text byte-identical at 4k (`905 6b9e214d3b59`) and **105k depth** (`94 fe7775042f82`), 3-GPU
`-sm tensor -ncmoe 48` qwen4exp q8_0 (`611 15561552e5d1`) and dense 27B 3-GPU (`678 692c3f7ca639`);
prefill-logit **0.000000 / 100.000 %** on qwen4exp q8_0 and **-0.000000 / 100.000 %** on the canonical dense
27B; `test-backend-ops -o CPY` 251/251; the r183 load arm (Flash-Next GSQ-IQ3_XXS, 3 GPUs, `-sm tensor
-ncmoe 48`) loads and generates; no GPU faults.  One trap: a fresh-process text run without
`ROCBLAS_USE_HIPBLASLT=0` read a different hash — the per-start hipBLASLt pick of issue #67 (§44), not a change.
Numbers: `benchmarks/2026-10-31-cpy-2d-vec16.md`; record `archive/work/cpy-2d-vec16/README.md` (the promoted
`archive/work/host-experts-window-beta` (beta 0016, withdrawn 2026-11-02), from the KV campaign's `f8e47e392`).

## Block 11 — qwen4exp: model, hyper-connections, lazy reader, QSA/indexer

> **r280 amendment (contributor PR #310, DanoPTT): the test's `LLAMA_LAZY_BUF_MB` export is portable.**
> `tests/test-llama-archs.cpp` exports the managed PLE reader budget around `llama_model_load` with the POSIX
> `setenv`/`unsetenv`, and the MSVC CRT that clang-cl uses under the Windows HIP SDK has neither (only
> `_putenv_s`), so a Windows build that **includes the tests** stopped in that file from r236 on — the libraries
> and `llama-server` were unaffected, which is why no Linux gate saw it.  The export is now a call-site
> platform split (`#if defined(_WIN32)` → `_putenv_s(name, value)` / `_putenv_s(name, "")`, which removes the
> variable exactly like `unsetenv`; `#else` → `setenv`/`unsetenv`), the same idiom block 01 already uses for
> `NCCL_P2P_DISABLE` in `ggml-cuda.cu`.  No behaviour change on Linux and no change to any model path: the
> parameter is a test-only override of `LAZY_MODE_AUTO`.  It also closed the detector gap that let it happen
> (see `INVARIANTS.md` r280): `scripts/check-windows-portability.sh` now scans `tests/`, lists
> `setenv`/`unsetenv`/`putenv`, and judges the lines the delivery **inserts into an upstream file** — the only
> thing that could see a call added to a file it does not own.

> **r243 amendment (contributor PR #289): the host PLE gather writes the graph input in place and fans out over
> `--threads`.**  `llm_graph_input_ple::set_input` gathers `ple_n_heads` hashed rows per token out of the host
> `per_layer_token_embd` table (dim 160, IQ4_NL: 65 536 rows / 41.9 MB per ubatch at `-ub 4096`, 98 304 / 62.9 MB at
> `-ub 6144`).  It now (a) dequantizes each row **straight into `emb->data`** when the input tensor lives in a host
> buffer -- the buffer is resolved the way `ggml_backend_tensor_set()` resolves it (`view_src` first), so a device,
> split or RPC buffer keeps the scratch path, and the whole-input host memcpy per prompt ubatch disappears
> (`LLAMA_PLE_DIRECT=0` restores it); and (b) splits the row range over **one thread per 4096 rows**, so fewer than
> 8192 rows (decode) stays on the calling thread, with the width capped by `std::thread::hardware_concurrency()` and by
> `cparams.n_threads_batch` (`--threads` / `-tb`, which is what decides it) -- `LLAMA_PLE_THREADS=1` is the A/B arm.
> ggml's threadpool cannot serve this: it only ever executes a `ggml_graph_compute` and has no getter, and it is idle
> here anyway (the GPUs run the prefill), so the fan-out spawns its own threads exactly as
> `llama_lazy_reader::gather()` and `llama_state_copy_jobs` already do.  A worker that fails to start leaves its rows
> to the caller, so every row is written either way.  **Census** `LLAMA_PLE_DEBUG=1` (INFO, so `-lv 4`):
> `ple gather: <rows> rows, <threads> threads, direct=<0|1>` -- a silent optimisation makes a later arm vacuous
> (`INVARIANTS.md` r225/r238).  **Worth** (2 R9700 `0,2`, `-sm tensor`, Flash-Next GSQ-RCO IQ3_S, 31.5k prompt,
> `-ncmoe 47 -lme 47`, `--load-mode mmap`): the delivery-style `-ub 4096` arm (+attendance pool) **2338.5 -> 2369.2
> t/s (+1.31 %)**, 6 runs per side with no overlap between the arms; `-ub 4096` without the pool 2286.8 -> 2313.3
> (+1.16 %); the contributor's `-ub 6144` field shape 2384.3 -> 2385.7 (**+0.06 %**, neutral) and its 101k prompt
> 2444.1 -> 2451.9 (+0.32 %) -- the win is **ubatch-boundary shaped**, not a field-shape one.  **Purity:** greedy text
> identical in every arm, prefill-logit KLD **-0.000000 / 100.000 %** (`--sm tensor --device 0,2`, base recorded from
> the r242 build), no GPU faults.  The full record is `archive/work/ple-gather/`.
>
> **r217 amendment (issue #273 item 4, `getenv` audit):** this block's switches (`ggml-cuda-try-fuse.cu`,
> `hc-mix.cu`, `indexer-score.cu`) and the recurrent rollback debug flag in `llama-memory-recurrent.cpp` are
> read once per process (the reporter's item 4: `LLAMA_RS_ROLLBACK_DEBUG` was a `getenv()` on every
> speculative rollback and on every recurrent `prepare()`).  No behaviour change: every value is a constant
> for the life of the process either way, and the arms are bit-identical.

**What it is.**  The qwen4exp (Qwen3.8-Flash-Next) architecture support, split out of block 10 in r109 so
the model graph, the sparse-attention op and the hyper-connections no longer share a commit with the slab,
the fusion dispatcher and the async input ring.  QSA moves with the model by the maintainer's decision
(it was added along with qwen4exp).  **The infrastructure it builds on is block 10** — this block adds no
slab/dispatcher/ring code of its own beyond the arms implemented in its own TUs.

**Contents.**

* **The QSA combine launch passes the FA combine's new `q8` argument as `nullptr` (r175), and its `had_dst`
  as `nullptr` (r187).**  Block 10's FA-combine Q8_1 publish added a `block_q8_1 * q8` parameter to
  `flash_attn_combine_results`; QSA's own combine (`fattn-qsa.cu`, created by this block) publishes nothing
  because its output is not fed to a quantized matmul.  r187's rotation fold (block 10,
  `GGML_CUDA_FA_COMBINE_FWHT`) added a trailing `float * had_dst` for the same reason — the apply has no
  quantized-KV output rotation either — so this block's call site carries `(float *) nullptr` for it.  A new
  combine call site owes both decisions explicitly.

* **The HC down/inject pairs are one tensor (r138, upstream #31028).**  `create_merged(
  LLM_TENSOR_HC_{ATTN,FFN}_DOWN_INJECT, …)` accepts the converter's merged weight and `build_hc_mix(…,
  w_down_inject, …)` does **one** GEMM for both products (the delivery's earlier form emitted two and
  relied on `bf16_src1_cache`).  The separate tensors are still accepted — the loader falls back when the
  merged tensor is absent — and the **MTP branch stays the delivery's own** attention (QSA top-k +
  derived visibility), not upstream's `build_layer_attn(...)`/fused-mask path.
* **The merged layout is a second graph shape, and it is gated (r303, contributor PR #321).**  With
  `hc_*_down_inject` present `w_down` is null, so `build_hc_mix` resolves the fused mixer's two weights as
  row views of that one tensor (`w_down_f` / `w_inject_f`) and the decode/verify band stays fused — worth
  +11.4 % tg128 against the chain — instead of dropping a merged GGUF to the unfused chain.  The gate is
  `scripts/gate-hc-fusions.sh MODEL.gguf` on a merged file plus the `test-llama-archs -a qwen4exp` "merged
  HC" arm (graph builds, finite logits, save→reload bit-identical); the fixture comes from
  `scripts/make-merged-hc-gguf.py`, because the fleet's own GGUFs are all separate-tensor.  Do not expect
  `merged == separate` on a prefill oracle: the pair is one 324-row GEMM there (KLD 0.017579 / 96.863 %
  against the 320+4-row form), while decode is bit-identical.  `LLAMA_FUSED_HC_MIX=0` remains the kill
  switch for both layouts.
* **qwen4exp** (`src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.cpp`): QSA sparse attention and the
  fused indexer top-k/score (`indexer-topk.cu`, `lightning-indexer`), hyper-connections (`hc-mix.cu`,
  `hyperconn.cu`), the managed lazy reader, PLE n-gram loading, the MTP draft head, and the **keys-only
  indexer cache** (`LLAMA_QSA_KEYS_ONLY`; no V tensor at all — `llama_kv_cache` gains `v_enabled`).  The
  indexer cache is a cell-for-cell mirror of the attention cache, so anything that **moves** attention cells
  must move it too — the idle-slot parking of block 12 does (r146, issue #227).
* **The DFlash/DSpark layer-input tap exports the HC-averaged state** (r121, TODO #94 / issue #211): the
  graph used to publish `t_layer_inp[il] = res_hc`, the **wide** hyper-connection residual (`hc * n_embd` =
  10240 on Flash-Next), while `llama_context::extract_layer_inp()` requires exactly `n_embd` floats per row
  — so attaching any DFlash2 head to a qwen4exp target aborted at
  `GGML_ASSERT(row_floats == model.hparams.n_embd)` (llama-context.cpp:3437), and the F1 device path hit its
  `t->ne[1] == n_tokens` assert instead.  `graph::build_hc_mean()` (same 8 lines as deepseek4/glm5-next)
  now collapses the streams, and the export is **gated on `cparams.embeddings_layer_inp[il]`** like
  deepseek4's, so a graph that taps nothing (plain decode, MTP, QSA) gains no node at all — plain decode is
  byte-identical, and Flash-Next GSQ prefill logits are unchanged (PPL 1.9404, mean KLD −0.000000,
  same-top-p 100.000 %).  The convention is settled by the head author's own sglang capture patch
  (`hidden_states.unflatten(-1, (hc, hidden)).mean(dim=-2)`, captured **after** the layer call, so
  `completed i` = llama.cpp's `t_layer_inp[i+1]` = the GGUF's `target_layers`).  Mean vs stream-0 measured
  on recall: acceptance length 4.32 vs 2.41.  Known limit: index `n_layer` (the "output of the last layer",
  which deepseek4 also supports) is not exported — after the loop `res_hc` may be row-gathered, so it needs
  the pre-gather residual; no DFlash2 head taps the final layer ([6,16,26,36,46]/48, [6,20,34,48,62]/64).
* **The QSA/indexer ops**: `fattn-qsa.{cu,cuh}` (VEC and the attached packed-block views),
  `fattn-qsa3.cu` (the packed-block WMMA prefill kernel, which takes its wide-phase workspace from the
  block-10 slab), `indexer-score.{cu,cuh}` (the fused score / fill plus the prefill relu-sum fusion),
  `indexer-topk.{cu,cuh}`, the 4-head WMMA scorer in `lightning-indexer.cu` (RDNA3_5 default, RDNA3_0
  opt-in, RDNA4 default), the dispatch (`GGML_OP_FLASH_ATTN_QSA` / `INDEXER_TOPK` / `INDEXER_SCORE` /
  `INDEXER_FILL`), the CPU references, the scheduler op allowlists and the Meta split states.
* **HC ops** `GGML_OP_HC_MIX` / `HC_COMBINE`: the ops and CPU references, the Meta split states, the
  `hc_combine_mix` / `hc_mix` / `hc_combine_norm` / `hc_gate_mix` fusion arms, the HC16 planar layout, and
  the graph-optimizer passes they need (the `LLAMA_HC_BLK16` / `LLAMA_HC_RES16` BF16-stream marks and
  their alloc deps — default OFF; the MMB side that consumes the marks is block 10).
  **The `hc_combine_norm` matcher reads the tensor the model pins (r140, issue #226).**  The repeat-anchored
  window starts at the `REPEAT`, so `scale1 -> sigmoid -> scale2` run standalone before it; the matcher
  therefore takes `inject = scale1` — the node `build_hc_combine` pins with `ggml_set_output(inject)` — with
  identity op params (`s1 = 1`, `b1 = 0`) and **requires** `GGML_TENSOR_FLAG_OUTPUT`.  It must not descend
  to `scale1->src[0]`: that tensor's last graph use is `scale1`, so the allocator hands its buffer to the
  chain's own SIGMOID, and r138's #31028 merge (which made `inject` a `SCALE`) did exactly that on a
  pre-#31028 separate-tensor GGUF — PPL 2690 instead of 2.45.  The separate **scale1-anchored A-chain**
  matcher keeps `scale1->src[0]` on purpose (its window starts *at* `scale1`, which is elided, so the read
  is live and `add`/`mulg` are already alias-checked).  Two r141 additions make the fusion faithful *and*
  reachable: the kernel owns the same columns in the RMS sum as `rms_norm_f32`'s vec4 path (its divergence
  from its own unfused chain was 0.0185 KLD / 95.6 % same-top-p and is now 0.000000 / 100.000 %, greedy text
  byte-identical to `GGML_CUDA_DISABLE_HC_COMB=1`), and `build_hc_mix`'s **merged-tensor** branch
  materialises the inject slice with `ggml_cont` so a post-#31028 GGUF is fusable too — the matcher accepts
  any F32, contiguous, `hc*n_tok`-element, **pinned** `inject` with `view_src == nullptr` (a pin on a view
  does not keep the root alive) and no longer requires a `SCALE`.  `GREEDY-PURITY.md` §59.
  **The separate-tensor mixer's inject GEMM is emitted next to the down GEMM (r142, issue #226
  follow-up).**  Both are BF16 GEMMs over the same F32 `xn` (the combine+norm output), and the CUDA BF16
  GEMM path holds **one** converted src1 (`bf16_src1_cache`, block 10) — so the reuse only happens if
  nothing converts in between.  #31028's shape emits the inject product *after* the gate product, whose
  src1 is the silu output and therefore evicts the entry, which converted the whole
  `[hc*n_embd, n_tok]` tensor twice per mixer: measured on Flash-Next GSQ-IQ3_XXS (3 GPU `-sm tensor`,
  all-VRAM, pp8192) as 4560 vs 2280 `convert_unary_cont_vec4<float, bf16>` launches (274 vs 85 ms in one
  pp2048 pass) and **pp8192 2205 -> 2282 t/s (+3.5 %), pp31500 2154 -> 2229 (+3.4 %)**.  The fix emits
  `lo` and the inject product back to back in the `else` (separate-tensor) branch and expands **both**
  there — `ggml_build_forward_expand` order, not node creation order, is what lands a node in the graph.
  The merged path is untouched (it is one GEMM).  Bit-identical: PPL 2.4392 / 2.4370 (both HC_POST arms)
  and all 24 chunks of the reporter's `--chunks 24` command unchanged, 6/6 same-seed greedy cells
  byte-identical, fused-vs-chain KLD still 0.000000 / 100.000 %.
  **The inject tensor carries the 1/hc-scaled scatter logit, in BOTH halves (r148, issue #228).**  The
  chain's contract is upstream's: `build_hc_mix` emits `inject = w_inject^T xn / hc` and
  `build_hc_combine` applies only `2*sigmoid(inject)`.  Through r147 the **fused** mixer published the RAW
  dot product and the **fused** combine divided it by `hc` again, i.e. the two fused ops encoded the *v14*
  convention (`inject` raw, the SCALE in the combine) and the `6050b467c` re-base inverted it under them.
  That pair is self-consistent, so the Q8_0/BF16-hc models (which take both fused halves) stayed right —
  but each half can be selected independently (`LLAMA_FUSED_HC_MIX` / `LLAMA_FUSED_HC_COMBINE`), and the
  other two arms double-scaled (chain mixer + fused combine: every hc-down quant that is not Q8_0/BF16, so
  Flash-Next Q5_K/IQ4_NL/Q4_K collapse with a greedy repetition loop) or did not scale at all (fused mixer
  + chain combine: an **empty** generation on a BF16-hc model).  r148 folds the `1/hc` into the fused
  mixer's inject tail (Q8_0-inject, F32-inject/planar and BF16 kernels) and drops it from the fused combine
  (CUDA kernel, fused combine+norm kernel, CPU reference), so all four arms reproduce the chain bit for
  bit — the BF16-hc default is **unchanged** (`246463129328`) and the chain arms are unchanged.  The oracle
  is `scripts/gate-hc-fusions.sh` (the four arms on a real GGUF); `test-backend-ops` cannot see this class
  because its CPU reference encoded the same convention.  `GREEDY-PURITY.md` §61.
* **The managed lazy reader** (`src/llama-lazy-reader.{cpp,h}`) and the loader's `managed_budget`
  (`LLAMA_LAZY_BUF_MB`, `TENSOR_SKIP_MANAGED`, `lazy_read::add_range`): a fixed-size host arena over the
  PLE n-gram table, clock-LRU, read on demand.  **Off by default** (it measured slower than both the mmap
  and the resident path on gfx1151); `LAZY_MODE_AUTO` without the env behaves as upstream auto.
* **Model/context plumbing**: the qwen4exp MTP draft context gets a hybrid-idx memory instead of a plain KV
  cache (`LLAMA_MTP_SPARSE=0` restores the dense draft), the recurrent memory stops warning about the
  speculative verify positions for a context whose recurrent filter matches nothing, the qwen4exp
  tensor-split arch gate in `llama-arch.cpp` (HIP-only; `ggml-hip/CMakeLists.txt` publishes `GGML_USE_HIP`
  to the main libraries so the dynamic-backend build reads it), and the prefetch exclusion of a
  managed-reader tensor.
* **The host-resident PLE gather prefetches its ubatch on Windows too (r209, PR #269).**  The Linux/macOS
  arm queues each distinct page with `MADV_WILLNEED` before reading the rows; the `_WIN32` arm of the same
  block now calls `llama_prefetch_rows`, which merges the rows and issues one `PrefetchVirtualMemory` — the
  helper gemma4 and deepseek41 already use (`llama_prefetch` resolves the entry point from `kernel32.dll`
  at run time, `_WIN32_WINNT >= 0x602`).  Ungated on both platforms (the Linux arm is too); the helper
  itself no-ops on a null/non-host buffer, so a device-placed table is untouched.  Reporter's arm: the
  Windows prefill figures in block 09's r209 note (measured together with the mapping release, no separate
  number — recorded in `archive/work/windows-host-memory/`).
* **Tests**: `test-backend-ops -o FLASH_ATTN_QSA` (the QSA CPU oracle), the `test_hc_mix` cases and the
  `test_hc_combine` / `test_hc_combine_mix` cases, `tests/test-lazy-reader.cpp`, and the lazy-reader
  handover in `test-llama-archs`.  **`HC_COMBINE` had no test case at all before r128** —
  `test-backend-ops -o HC_COMBINE` ran 0/0, so neither the op nor the default-on combine→mixer-norm fusion
  that consumes it had an oracle (TODO #100).  `test_hc_combine` compares the op against its CPU reference
  (the unfused `SCALE/SIGMOID/SCALE/REPEAT/MUL/ADD` chain) over both broadcast shapes, `hc` 2/4/8 and
  `nt` up to the CUDA band bound; `test_hc_combine_mix` is a whole graph, so it reaches
  `ggml_cuda_hc_combine_mix_try_fuse` (`GGML_CUDA_FUSE_HC_COMBINE_MIX=0` for the unfused control).

**Knobs.**  `LLAMA_QSA_*`, `GGML_QSA_*`, `LLAMA_HC_*` / `GGML_HC_*` (incl. `LLAMA_HC_BLK16` /
`LLAMA_HC_RES16` / `LLAMA_HC_GATEMIX`), `LLAMA_MTP_SPARSE`, `LLAMA_LAZY_BUF_MB` /
`LLAMA_LAZY_READER_STATS`, `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` / `_GFX1201`.  `LLAMA_FUSED_HC_MIX` and
`LLAMA_FUSED_HC_COMBINE` are **two independent arms**, not one switch: every one of the four combinations
must reproduce the unfused chain (`scripts/gate-hc-fusions.sh`, once per hc-down weight class —
`GREEDY-PURITY.md` §61).

**Purity.**  qwen4exp's decode/verify band is `HC_FUSED_MAX_TOKENS = 8` and the QSA decode arm band is
`max(8, n_rs_batch)`; the arm must be chosen from the band and `n_kv`, never `n_tokens == 1`
(`GREEDY-PURITY.md` §§13, 16, 26, 32, 38).  The HC fused ops are the model chain's accelerators, not a
second definition of it: the inject *scatter logit* they publish is the chain's already-`1/hc`-scaled one,
so both halves reproduce `build_hc_mix`/`build_hc_combine` bit for bit in all four arm combinations (§61).
The QSA op has a CPU oracle — run
`test-backend-ops -o FLASH_ATTN_QSA` (18/18 minimum) and the sparse-vs-dense perplexity ratio, because the
`W = 1..8` matrix cannot see a width-uniform bug (§21).  Also run `scripts/gate-qwen4exp-quant-coherence.sh`
before changing the device gather or the head zero.  The HC ops have their own oracles now:
`test-backend-ops -o HC_COMBINE` (20 cases, the CPU reference for the fused residual combine) and
`-o HC_COMBINE_MIX` (6 cases, the default-on combine + BF16 mixer norm fusion) — §52; run both before
changing `hc_combine`, `hc-mix.cu`'s fusion arms, or the `HC_FUSED_MAX_TOKENS` / `HC_BF16_MAX_TOKENS` bands.

---

**Notes for the 3f03b1772 re-base (r127).**  Upstream's fused QSA-mask op (`GGML_OP_TOP_K_MASK`, #30640)
exists in the op tables next to this block's six ops (`FLASH_ATTN_QSA`, `INDEXER_TOPK/SCORE/FILL`,
`HC_MIX`, `HC_COMBINE`) and `GGML_OP_COUNT` is **108** after this block (109 after block 12's
`ALL_GATHER`).  qwen4exp does **not** use it: the QSA selection is still built in-kernel from the
derived-visibility keys (`additive` + `run_top_k`, no mask tensor), which is why the -800 MiB win
survives upstream's #30640/#30965 reworks.  The DFlash layer-input tap is upstream's
`hc_stream_mean()` (v148 `d9ee007a0`) — it is the same collapse this block used to carry as
`graph::build_hc_mean()` (TODO #94), so the delivery dropped its own copy; deepseek4 and glm5-next
keep their `build_hc_mean`.

#### r190 — the fused indexer scorer (and the derived indexer pool) accept QUANTIZED keys (TODO #118)

**What it is.**  The fused indexer path — `GGML_OP_INDEXER_SCORE`, which replaces `get_rows -> pool -> scale ->
rms_norm -> rope_multi -> score mul_mat -> relu -> head-sum -> bias add` — and the derived incremental indexer
cache (`GGML_OP_INDEXER_FILL`, `GGML_CUDA_QSA_INDEXER_CACHE`) both read raw cache rows natively and supported
**F32/BF16/F16 only**, so a quantized indexer key cache took the per-op chain and `pool_create` logged
*"derived indexer cache pool skipped (q8_0 keys)"*.  Since `-ctk` drives the indexer cache, that is
`-ctk q8_0` — the delivery's large-context KV type, and the type block 14's window and this block's pool takes by
construction (r189's copy fix above is what made the *chain* affordable there; this makes it unnecessary).
`indexer_score_ld_chan(row, c, nb0K, ktype)` replaces the element-address loader: a quantized row is addressed
in `nb0K`-byte blocks and dequantized with **ggml's own** `dequantize_q8_0/q4_0/q4_1/q5_0/q5_1/q4_nl` — the
same values `get_rows` gives the chain, which is what keeps the two paths byte-identical.  Two packings matter:
q8_0 holds one element per byte, while a 4/5-bit type puts a byte's low nibble at channel `b` and its high
nibble at `b + 16`.

Supported: **q8_0, the q4/q5 family and iq4_nl** — every quantized type whose 32-element block divides
`idx_dim` = 128.  **k-quants stay on the chain** (a 256-element superblock does not divide 128, so a row is not
a whole number of blocks) and that is an accepted limitation, not a TODO.  One predicate,
`ggml_indexer_key_type_supported()` (`ggml.h`/`ggml.c`), is what the two constructors, the CUDA kernels and the
memory layer all ask; `qwen4exp.cpp`'s `idx_key_float` became `idx_key_fused`, and
`llama-memory-hybrid-idx.cpp`'s `pool_create` builds the derived pool for the same set.  The A/B arm is the
per-op chain (`GGML_CUDA_QSA_INDEXER_SCORE=0`, pre-existing; `GGML_CUDA_QSA_INDEXER_CACHE=0` drops just the
derived pool).

**Worth** (Flash-Next GSQ-IQ3_XXS, 1 GPU, `-ncmoe 48`, q8_0, 103k): plain decode decode-GPU-kernel time
**23.68 -> 17.73 ms/token** (**29.3 -> 36.3 t/s, +24 %**), the indexer bucket **5.31 -> 2.01 ms/token** — the
whole prize the bf16-key proxy arm had (17.83) with no KV-type change.  Under MTP-4 the chain is amortised over
~2.84 tokens/step, so the same change is **+0.8 %** there (sparse 54.26 -> 54.70, pool 54.52 -> 54.65, dense
58.63 -> 59.10).  The log now reads *"derived indexer cache (pool) = 12 layers x 128 dims x 1 streams,
ENABLED"* for q8_0.

**Gates.**  Greedy text **fused == chain on all eight key types at 5.3k** (q8_0 `296 91ef8940d66e` dense /
`332 dd1981213373` sparse — the pre-change hashes; f16 `333 c42a586a6d13`, bf16 `296 91ef8940d66e`, q4_0 and
q4_1 `307 097ff06194d6`, q5_0 `336 b82b7ed544c`, q5_1 `296 3205db133b1d`, iq4_nl `323 d7aba1c58e0c`), and q8_0
with `GGML_CUDA_QSA_INDEXER_CACHE=0` (fused, no derived pool) is the same hash, so the raw-pooling branch is
covered too; 51 475 depth q8_0 `854 43b30de151b9` (== pre-change) and q4_0 `841 65097e7c8630`;
`gate-prefill-logits.sh --ab "GGML_CUDA_QSA_INDEXER_SCORE=0" --ub 1` (the decode graph, chain as the base)
**0.000000 KLD / 100.000 % top-p**; `test-backend-ops -o FLASH_ATTN_QSA` pass.  Numbers and the census:
`../archive/work/kv-residency/BA-POOL-DESIGN.md` §9.3-§10.

#### r196 — plain decode takes the indexer top-k's BLOCK radix path (TODO #125)

The fused top-k (`GGML_OP_INDEXER_TOPK`, `indexer-topk.cu`) was already a radix select: four 8-bit passes over
the ordered F32 keys plus a deterministic ascending-cell gather, and a block key-shared path that does three of
the four passes at block granularity.  The gap was that **plain decode could not use the block path**: at
`n_tokens == 1` the graph passed the uploaded attention mask as the op's per-cell additive, and a per-cell
additive breaks the "every cell of a block shares one key" premise, so the op fell back to the cell-level radix
and re-read the `[n_kv]` F16 mask on every pass.  (The verify/MTP width already used the block path — derived
bias + derived visibility — so its 0.9 ms/step is unchanged by this.)

The per-cell half is now derived at ANY width: `build_qsa_top_k` hands the top-k `cell_vis`/`q_vis` instead of
the mask while the per-block bias stays the uploaded tensor (the fused decode score op applies it), so at
`n_tokens == 1` the block key is the score itself and `blk_idx`/`blk_tail` may be null.  The attention still
reads the mask (`qwen4exp_want_derived_vis` keeps its own `n_tokens > 1` gate), so this changes the top-k only.
`llm_graph_input_qsa::can_reuse` compares the same predicate through a stored `vis_supported` flag (the device
query needs the layer), and `indexer_topk_histogram_blocks` guards its incomplete-block skip on a non-null
`blk_idx`.  A new `test-backend-ops` case covers the null-`blk_idx` form against the CPU reference.

**Worth** (Flash-Next GSQ-IQ3_XXS, 1 GPU, `-ncmoe 48`, q8_0, pool, plain decode, 103k, rocprofv3
short/long): the top-k bucket **2.062 -> 1.143 ms/token**, total decode kernel time **17.520 -> 16.363
ms/token**; wall A/B `-n 512`, interleaved, **40.48/40.48 -> 42.11/42.11 t/s (+4.0 %, -0.95 ms/token)**.
**Purity:** greedy text byte-identical to r194 at 5.3k (`332 dd1981213373`) and 103k
(`834 263da53898a3`), to `LLAMA_INDEXER_NOBLOCK=1` (block vs grouped-cell), and on the MTP `draft-mtp` depth-4
`-n 512` arm (`2259 f3553fb82f82`).  `INDEXER_TOPK` 4/4, `FLASH_ATTN_QSA` 26/26, prefill-logit 0.000000 /
100.000 % (decode-only), no GPU faults.  `GGML_QSA_DERIVED_VIS=0` is the kill switch for the derived per-cell
form (it also changes prefill policy, so it is not a no-op A/B; `LLAMA_INDEXER_NOBLOCK=1` is the isolation arm).

### r302 (block 11 amendment, contributor PR #320): the indexer top-k's regular-layout fast path

`ggml/src/ggml-cuda/indexer-topk.cu`.  With ONE stream and derived visibility the indexer cache is usually
laid out in position order: every visible cell j holds position j (`cell_pos[j] == j`), sits in block `j/r`
(`cell_blk[j] == j/r`), and the visible cells are a prefix of the cell range.  A query at position q then sees
exactly the cells `[0, min(q, n_used - 1)]`, so block b's visible cells are its leading
`w(b) = clamp(min(q, n_used-1) - b*r + 1, 0, n_in)` cells and every per-cell quantity of the radix passes follows
from the BLOCK: pass 1 and the block passes compute `w(b)` instead of reading `cell_blk`/`cell_pos` per cell,
`wvis` is not written, `count_cells_grouped` returns early (there is no cell/block partition mismatch to
recount), and the gather walks whole blocks in ascending cell order (visible cells carry the block key, the rest
`-inf`), so every cell lands where the cell-level gather puts it.

`indexer_topk_regular_check()` validates the layout on the DEVICE on every call (one workgroup, 30 us/launch)
and writes an ok flag plus `n_used`; it is part of the captured graph, so a replay re-validates.  Anything else
(a second stream, no derived visibility, a pool/window/foreign cell, an offset cache) fails the check and the
op runs exactly as before.  Kill switch `GGML_QSA_TOPK_REGULAR=0`; census `GGML_QSA_TOPK_REGULAR_LOG=1`
(`ENVIRONMENT.md` §8).

**Worth** (r302, gfx1201, Flash-Next GSQ-IQ3_XXS): 3-GPU `-sm tensor` all-VRAM (`-ncmoe 0`, PLE on the host,
`-ub 4096 -b 4096`, 16 copies of `prompts/prose-rdna-boosts.txt`): prompt **1975.9 vs 1933.0 t/s (+2.22 %)**,
2 interleaved pairs, no overlap (the contributor measured the same direction and shape: +1.7-1.9 % at 31.5k and
+3.8-3.9 % at 101k on 2 GPUs); 1-GPU `-sm layer -ncmoe 48` streamed shape **494.87 vs 494.10 t/s (+0.16 %)**,
where the prefill is host-expert bound.  Decode unchanged, kernel time of the whole top-k bucket roughly halves
on the contributor's rocprofv3 trace (8.5 % -> 4.3 % of kernel time at 101k).  **Purity:** greedy text
byte-identical to r301 in every arm (`1c5d32ac537d` dense 4B 3-GPU; `b3de97c70c88` qwen4exp 1-GPU `-sm layer`
at 24k; `5120581a3300` qwen4exp 3-GPU `-sm tensor` at 84k; `2cf39d00172c` qwen4exp + `draft-mtp n4` at
`-n 600`), prefill-logit KLD **0.000000 / 100.000 %** at the canonical point, **0.000000 / 99.990 %** on the
3-device `-sm tensor` point and **0.000000 / 100.000 %** on a qwen4exp (Flash-Next) point recorded from the r301
build (the same 0.019670 / 96.627 % appears on the *pre-change* build when only one arm is run with
`ROCBLAS_USE_HIPBLASLT=0`, i.e. the pin is part of the comparison, `INVARIANTS.md` §44).  `INDEXER_TOPK`
**12/12 on both arms** (8 new cases cover the fast path's reachable state: partial visibility, a single visible
block, a partial tail block, visibility across that tail, a trimmed cell range, `k == n_kv`, `k` above the visible
count, `blk_idx == -1` blocks) and `FLASH_ATTN_QSA` green; `llama-batched-bench -npl 1,4,8` flat; the
quant-coherence gate's sparse QSA section byte-identical to its chain; per-block build 2/2; no GPU faults.
Gate: `scripts/gate-qsa-topk-regular.sh` (it asserts a measured delta AND the census, because a text oracle
cannot tell the two arms apart).  Record: `archive/work/qsa-topk-regular/`.

## Block 12 — campaign remainder

### r381 amendment — the transport decision is readable, and one sample cannot flip a prefill

* `ggml/src/ggml-backend.cpp`: the selector's decision line is **INFO at `-lv 4`** (`transport: fill ... = <r>x vs
  <t>x -> STAGE|gather`) instead of being gated on `GGML_SCHED_STAGE_SELECT_DEBUG` (issue #388: the reporter's first
  run could not read it), and a run with no carved region prints its own reason.  `pipe_wide_cur` is set BEFORE the
  no-region test, so a zero-carve run still measures and logs.
* The gather's per-token sample is kept as the **minimum at the widest width**: the reporter's first visit read
  1.49 MB/tok against 0.14-0.18 on the other fifteen, i.e. one cold sample sat 1 % from the 2.0x threshold and a
  whole prefill staged on it.  A genuinely heavy start still reads its own value.

> **r380 amendment (contributor PR #380, `briansp2020`): with the lazy idle slots OFF, the idle slots are saved to the
> prompt cache and cleared BEFORE the launching slot restores its prompt, not after the launch.**  The eager pass ran
> after the launch, so a restore found the other idle slots' cells in the way and two things followed: a restore that
> NEEDED them failed (`state_read_meta: failed to find N available cells in kv cache` -> `failed to load prompt from
> cache`) and the whole prompt was processed again — the room-making retry (`prompt_load_with_room`) runs only with the
> lazy idle slots on; and a restore that DID fit was placed ABOVE their cells, which were cleared a moment later, so the
> sequence kept that cell offset for its whole life and the QSA indexer top-k regular path (cell j at position j)
> declined on every ubatch of it.  The entry this task will restore is held out of the cache while the others are saved
> (the same idiom `update_prompt_cache()` uses on the lazy path), so their saving cannot evict it; the after-launch pass
> still runs and finds these slots empty, and child slots of an `n > 1` task (whose prefix cells are shared through
> `seq_cp`) are left alone.  Unconditional on that path, **inert in the default configuration** — with the lazy idle
> slots on (a unified cache's default) the code is not reached — so no knob is carried.  Measured (r379 + this change,
> one R9700, Qwen3.5-4B-Q8_0, `-c 65536 -np 2 -kvu -cram 8192`, `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`, two agents taking
> turns — A 40.5 k tokens, B 30.3 k, then A's next turn): A's second turn re-prefilled **42 397 tokens in 7.45 s ->
> 1 944 in 0.48 s**, with the failed-restore pair gone; the both-fit arm (32.3 k + 32.3 k) restores at cell 0 instead of
> above the idle slot's cells; the default configuration's eight greedy API responses hash identically.  Gate:
> `tools/server/tests/unit/test_kv_keep_only_active.py` 3/3 plus those two arms; record:
> `archive/work/idle-clear-first/`, `benchmarks/2026-11-29-idle-clear-first.md`.

> **r379 amendment (promotion of `archive/work/state-stage-per-device/`): the batched state copy's destination is ONE PACKED
> PINNED REGION PER SIMPLE DEVICE, so every state read is a tight 1-D copy onto the device that owns it.**
> `state_stage()` and both `flush_async()` paths used to read every device of a `-sm tensor` split into *simple device
> 0's* pinned allocation at that allocation's row pitch.  That pitch is what forced a strided read — one queued 1-D
> copy per token row, **207 408** of them on a 226.5 MiB Flash-Next state, 99 % of the save's enqueue — and a strided
> device→host copy is the shape that must never become a 2-D copy on ROCm (`INVARIANTS.md` r364).  Measured on the x8
> pair: save **428.7 → 79.9 ms** (enqueue 313.3 → 1.70 ms), restore turn **1 092.9 → 670.1 ms** (623.9 ms on 3
> devices), `gate-state-pipe` **1.53x → 0.36x** and `KV_WINDOW=4096` 0.55x → **0.43x**, **144 tight** copies and
> **0 per-row**, restored text byte-identical to the synchronous arm cycle by cycle on every arm.
>
> * `state_stage_dev_on()` needs a REAL split (a meta output device with >1 simple device), so `-sm layer`, `-nkvo`
>   and one GPU take the single region exactly.  `state_stage_dev_begin()` resolves every slice's reader and each
>   device's need **before anything is pinned** (a shape that declines — a CPU-buffer KV window under `-nkvo` — pays
>   nothing), and requires `sum(needs) == the flush`, so `LLAMA_STATE_ASYNC_MAX_MIB` stays a **TOTAL** cap and the
>   pinned footprint does not multiply by the device count.  A plan that does not add up declines.
> * The save queues one tight 1-D copy per piece onto the device that owns its destination (destination pitch =
>   piece size), one event per (simple backend, group) recorded after the group's copies; the restore is the mirror
>   and **fans a `mirrored` piece out to every device**.  The interleave becomes ordinary host work in the existing
>   `llama_state_copy_pieces` list (`LLAMA_STATE_COPY_THREADS`).
> * `LLAMA_STATE_STAGE_PER_DEVICE=0` is the **kill switch** and restores the single region exactly (measured: 1.56x
>   the synchronous arm, 1 760 per-row reads against this path's 0.37x and 144 tight).  **Both the switch and the
>   single-region path are deleted one release after the flip** — `TODO` #395.
> * The census (`LLAMA_STATE_TIMING=1`, `DIAGNOSTIC.md` §4) names the classes on both directions — `tight` /
>   `one-row` / `strided`, `per-row copies expected N` (copies, not pieces), `restore`/`replicated`, a VACUOUS-arm
>   warning — and its counts are the BACKEND's arms: the Flash-Next KV flush's `tight 48` reads 144 `arm=tight`
>   (48 × 3 flushes), the gate shape's `tight 40` reads 440.
>
> **What it does NOT do, measured and recorded**: the output and layer-input destinations keep one pinned allocation
> owned by device 0 (a per-device set there adds a host splice of the same bytes — 12 µs saved against 52 µs added per
> 4-row verify step — and the pinned destination is itself 5.5 % faster than a pageable one); above
> `LLAMA_STATE_ASYNC_MAX_MIB` the synchronous path already takes the fast `staged` arm; on **3 devices** the
> synchronous save still beats the converted batched save (a policy question, recorded not fixed).  `-sm relaxed-tensor`
> engages the per-device stage with the same class profile and a restore-consistent text.
>
> Verified: `gate-state-pipe` both modes + the kill switch, `gate-ckpt-reuse` (`SM=tensor NGPU=2`, non-vacuous),
> `gate-spec-reuse-window`, `gate-spec-ckpt-device`, `gate-meta-seg-drain`, `gate-prefill-logits` (KLD 0.000000),
> and the four text oracles.  Records: `WORKLOG.md` 261129.001-004, `INVARIANTS.md` r379.

> **r375 amendment (GitHub issue #368, `@DanoPTT`): the stage-vs-gather transport is decided from a MEASUREMENT,
> and three switches that lied are fixed.**  The selector's final form lives in this block, so the change to it
> does too; the mechanism is documented at blocks 09/10 and the facts are `INVARIANTS.md` r375.
>
> * The exposure rule priced the fill against `(host - covered)`, i.e. arena CAPACITY, as if that were what the
>   device gather reads.  It is not: on the reporter's box the arena hit rate is 0.95-0.97 at 51 % coverage against
>   0.59-0.66 here, and dividing by the link made a SLOWER link more eager to stage (the same bytes over less
>   bandwidth crosses the same fixed threshold sooner), which is the direction his prefill regression has.  Once a
>   wide graph has let the gather take an offloaded table, the selector now compares the fill's volume against the
>   gather's **counted** read: `moe_cache_gather` could not see that read on the host (the gather KERNEL takes the
>   expert from the pool), so the kernel adds one `expert_bytes` per host-sourced expert into a device counter, the
>   host mirrors it into pinned memory behind an event and reads it a graph later.  No synchronize, and a byte count
>   cannot be biased by a cold first ubatch.  Threshold: `GGML_SCHED_STAGE_FILL_RATIO` (default 2.0, the physical
>   break-even at the delivery's measured 50 % overlap).  The exposure test remains only for the graphs before the
>   first measurement.  Ratios measured on the 89k Flash-Next shape: 0.80x (PCIe5 x8), 1.13x (PCIe5 x16), 1.14x (our
>   slowest card) -- all STAGE, i.e. the delivery's own decisions are unchanged, and the x16 arm measured 2575.1 ->
>   2590.0 t/s with flat decode between the r374 and r375 builds.
> * `GGML_SCHED_PIPELINE_BUFS=0` was documented as GATHER and parsed as "unset" (`if (v < 1) v = -1;`), so it
>   silently became the residency rule's 3.
> * r362's zero-carve rule was asked once, at the model-load preflight, while every late caller of the region
>   request re-derived `unit x depth` and re-carved it, so a gather arm paid the carve's eviction for nothing and
>   `GGML_SCHED_STAGE=0` took the scheduler's serial upload instead of the gather.  The answer is latched and every
>   late request reads it.

> **r374 amendment (the offline-test sweep of GitHub issue #382): a zero-length state piece is not a copy.**
> `llama_io_read_device`'s chunking walk emits one copy job per piece, and a cache tensor that holds nothing (an
> empty recurrent state -- `minimax-01-moe`'s `cache_r_l0` has no width on the test's shape) yields a piece of 0
> bytes on both sides.  The read side expresses a piece as `dst_root` (the tensor its 1-D view came from), so an
> empty pair carries two different EMPTY layouts -- a 1-D staging view against a 2-D root -- and the direct-copy
> branch's `ggml_are_same_layout` check aborted on a copy of nothing (`test-llama-context`'s `cp_h_s`/`cp_d_s`,
> `case_seq_cp_scatter`).  The piece is skipped and the byte cursor still advances past it, so the chunking walk
> and every non-empty piece are unchanged.  Inert on every state a model actually carries.

> **r369 note (promotion of `archive/work/flash-next-prefill/`):** the parts of the campaign whose preimage is *this* block's
> text — the scheduler's exposure-selector sweep over `sched_input_gatherable`/`sched_stage_*`, the `llama_context`
> transport sizing (unit = the largest host-expert TENSOR per device, with the constructor's `return` folded into a
> skip), the `ggml-cpu.cpp`/`ggml-rpc.cpp` positional rows, and the cache's census wording.  The mechanism itself is
> documented at block 09/10; nothing here is a separate feature.
>
> **r361 amendment (GitHub issue #366, `@mjohanning99`): THE S2 EXACT TOP-K FAST PATH NOW REPRODUCES A PENALTY
> instead of standing down for one.**  `common_sampler_fast_topk_k()` returned 0 for any non-trivial penalties
> sampler, so every profile with a presence / frequency / repeat penalty sampled from a FULL-vocabulary candidate
> array — an array build plus a `token_count` hash lookup per candidate, for every sampled token, and with MTP
> several per step.  It cost the reporter **5.7 %** of decode (a gfx1201 + gfx1100 pair, `-sm tensor`, MTP n5:
> 69.7 → 73.7 t/s, acceptance unchanged) and this box **4.3 %** (3× R9700, `-sm tensor`, MTP, `top-k 20`, 300
> tokens, `--presence-penalty 0.15`: **78.26 → 75.00 t/s** mean of 5 alternating rounds, text identical).
>
> * A penalty moves only the tokens in its last-n window, so it has the **logit bias's shape**: the affected set is
>   the bias set plus that window (≤ **256** distinct tokens), the raw top `k + 1 + |affected|` still holds the top
>   `k + 1` of the untouched tokens, and each affected token's adjusted logit is recomputed from its RAW logit with
>   `llama_sampler_penalties_apply()`'s own arithmetic, in the chain's order (the bias sampler runs first, so the
>   penalty applies to the biased value).  The k tokens handed to the chain still carry their raw logits — the chain
>   re-applies the bias and the penalty itself — so the values are **bit-identical** and only the candidate array is
>   smaller.  Everything else that moves a logit ahead of top-k still stands the path down (DRY, top-n-sigma, an
>   unknown sampler, two penalties samplers in one chain), and a penalty that runs *after* top-k is not reproduced.
> * Two **read-only** accessors, `llama_sampler_penalties_get_params()` and `llama_sampler_penalties_get_window()`,
>   expose the sampler's parameters and its (token, count) window, so the fast path reads the chain's own state
>   instead of keeping a second copy of the map.  The window is re-read once per sample (it moves as tokens are
>   accepted); a window **past 256 distinct tokens** (a very large `--repeat-last-n`) falls back per sample and
>   moves no token — the one configuration where a penalty still costs decode, and measured on a 700-token run
>   (472 fast / 228 full, text identical to the full-path arm).
> * Host-side C++ only (`common/sampling.cpp`, two accessors in `src/llama-sampler.cpp` and their declarations), so
>   no ggml, kernel or backend file is touched and every backend runs it.  Gate:
>   `scripts/gate-fast-topk-penalties.sh` (`MANIFESTS.md` gate 46) — the full-vocabulary arm is the oracle, the
>   census is the non-vacuity check, and the self-check's rank-swap control proves the text arms are sensitive.
>   Knobs: `DIAGNOSTIC.md` §27.  Record: `archive/work/fast-topk-penalties/`.

> **r357 amendment (contributor PR #360, `@overdoingism`): the server keeps a tool result's special-token strings as
> TEXT.**  A tool result (role `tool` / `function`), the arguments of an assistant's tool call and an assistant's own
> content/reasoning are DATA — text that came from a file, a web page, a database row, or that the model copied out of
> one.  The server rendered the chat template and tokenized the whole string with `parse_special`, so a `<|im_end|>` in
> that data became the real token and could forge a turn, a tool call or a tool result.  `parse_special = false` would
> not close it: `llama_vocab`'s `tokenizer_st_partition` still matches USER_DEFINED tokens (`<think>`, `<tool_call>`,
> `<tool_response>`) when it is false.  The amendment lists the protected strings once at model load (every CONTROL /
> UNKNOWN token's text, plus the USER_DEFINED ones the chat template itself uses — 33 for Qwen3.8, 256 for a Llama-3
> vocab, 24 for Gemma4), wraps each occurrence in two noncharacter marks (U+FDD0 / U+FDD1) **before** the template is
> applied — chosen by message ROLE, never by searching the rendered prompt, so a forged closing tag cannot end the
> protected region — and then tokenizes the prompt as before EXCEPT that each marked string is ordinary text, cut after
> its first character so no piece can hold a whole one.  Assistant content and reasoning take the CONTROL / UNKNOWN
> strings only (a turn boundary; `--special` empties that list), and user / system text is not touched.  A request
> without such strings is tokenized exactly as before (same text, same prompt token count, measured), and the strings
> come from the vocab and the template at load, so nothing is set per model.
>
> **Three integration fixes against the submission**, each a class the gate now catches (`scripts/gate-tool-text.sh`,
> `MANIFESTS.md` gate 43; the record is `archive/work/tool-text/`, and the submitted patch is kept there as the
> reproduction — on it the gate reads 29 passed / 3 failed):
>
> 1. **the space fallback is per REQUEST, not per server** — it was gated on `opt.allow_image/audio/video`, the mmproj
>    *capability*, so every vision-capable server mutated the tool data the model reads on a TEXT-ONLY request
>    (`< /tool_response>`, five inserted spaces, measured on Qwen3.6-35B-A3B + mmproj).  It is now gated on the
>    request's own media, and the two mtmd routing sites (`handle_completions_impl`, `handle_count_tokens`) accept the
>    token array a protected prompt becomes; a text-only request on a vision server keeps the marks path and its tool
>    data reaches the model byte-identical.
> 2. **the kill switch restores the previous behaviour** — the submission stripped a client's own copy of the marks
>    unconditionally, so `LLAMA_SERVER_TOOL_TEXT=0` still altered text holding U+FDD0/U+FDD1 (stock 1654 bytes, the
>    submission's OFF arm 1652).  The strip is armed with the feature; the OFF arm's prompt is byte-identical to stock
>    on every probe.
> 3. **the piecewise re-tokenization is verified, not assumed** — `tool_text_tokenize_ok()`, the check
>    `common_chat_input_tokenize()` makes: the tokens must detokenize to the marked prompt, and a vocab whose
>    pre-tokenizer adds a prefix or normalizes a fragment (`metaspace_prepend_scheme "first"`, the SOPRANO /
>    NEMOTRON_3_5_EMBD / MMBERT pre-types, a `<mask>` LSTRIP) falls back to the space mode instead of moving the text.
>
> **Not covered, by design** (`TODO` #383): user and system text (a client that returns tool output in a `user`
> message is unprotected — measured: a forged turn there still returns `PWNED`), meaning-level injection, USER_DEFINED
> strings in *assistant* text (a `<think>` there can be a token the model really generated), the realtime endpoint, a
> request that carries media and a non-BPE vocab (the space fallback, which breaks the strings with a space).  Knobs:
> `DIAGNOSTIC.md` §26 — `LLAMA_SERVER_TOOL_TEXT` (kill switch, default on) and `LLAMA_SERVER_TOOL_TEXT_CENSUS` (one
> line per request).  The cleaner design — tokenize the prompt's `common_chat_prompt_part::is_input` parts instead,
> with one tokenizer flag that skips USER_DEFINED matching too — is parked in `TODO` #382.  Server code only: no ggml,
> kernel or backend file is touched, so every backend runs it.  It is a correctness/security change, **not** a
> performance claim.

> **r301: THE ADMISSION POLICY IS NO LONGER IN THIS BLOCK — it is block 16** (`TODO` #339; the maintainer
> deferred the structure call to the r301 session, which chose a new official `0016` over a `03xx` because the
> policy is settled and gated).  The note below is kept as the r300 record of **why** the policy exists; the code
> it describes now lives in `0016`, and this block is the campaign remainder again (r301 removes exactly the
> admission hunks: −205 lines of `tools/server/server-context.cpp`, tree-identical after `0016` is applied).
>
> **r300 promotion: FAIR-SHARE SERVER PROMPT ADMISSION (the maintainer's call at the time: no new block; this
> block already owns the server's prompt/idle-slot code).**  `update_slots()` used to add the decode tokens and
> then walk the
> prompt slots in **slot-index order**, each filling `n_batch`: the lowest slot took the whole window and every
> other prompt waited for that slot's *entire* prompt.  Measured: a 7-token prompt behind a 13204-token one
> waited **1.91 s** (and reported a nonsense 24 tok/s because it was a 7-token prompt inside someone else's
> batch), while a *decoding* slot's inter-token latency went **10 ms → 266-331 ms** for six consecutive tokens
> whenever the other slot prefilled.  `-b` does not help — it changes the grab size, not the order.
> The window is now shared **max-min fairly** (`share_prompt_budget()`, water-filling: every active prompt is
> admitted to every step, and a slot that needs less returns the difference to the pool).  Three variables, all
> catalogued in `ENVIRONMENT.md` §22: `LLAMA_SERVER_PREFILL_FAIR` (kill-switch, **on**), `SKEW` (**1** = the
> equal share; `N` weights the shortest-remaining slot N:1 — measured mean TTFT 1.401 → 1.082 s at 5, with the
> *longest* prompt improving too because short slots retire), and the per-step cap (**r306: `-ib`, the prompt
> tokens admitted per step while a decoder waits**; below `n_ubatch` is dominated because the step re-pays its
> fixed cost for no fewer launches — `b ≈ 196 ms` on the Flash-Next field shape against `b ≈ 2 ms` on a dense
> 4B).  A one-token floor per active prompt makes
> starvation impossible in every mode.  Gate: `scripts/gate-prefill-fairness.sh` (two arms, 8 checks,
> `--self-test` verified to reject the r299 build).  Measured on the promoted tree: short-prompt TTFT
> **1.90 → 0.28 s (6.8x)**, decoder ITL **334 → 107 ms**, lone prefill **−0.8 %**, one request's greedy text
> byte-identical; green on nine layouts (1/2/3-GPU tensor, MTP n3, host-expert arena resident and streaming,
> gfx1151, gfx1100, `--kv-unified`, `--kv-window 2048`).  **This block now carries two unrelated features** —
> the campaign remainder and server prompt admission — and should be split (`TODO` #339).  Record:
> `archive/work/session-scheduling/` (design, all arms, `TODO` #338 open on a shape-dependent gate ratio).
> **r296 amendment (`TODO` #330, `TODO` #333): the seqpar floor is the fused-HC band's 17, and `--load-mode`'s
> help says what `mlock` is.**  A token-split ubatch at or below the fused hyper-connection band cannot be served:
> `GGML_OP_HC_MIX`/`HC_COMBINE` assert mirrored inputs and have no token-split form, and they are selected for
> `nt <= 16` (BF16 mixer) / `nt <= 8` (Q8_0) -- measured: 8 and 16 abort, 17 and up run clean, so r291's "2-token
> token-scatter assertion" was this same assert (mislabelled).  `LLAMA_SEQPAR_MIN` is therefore clamped to
> **17** (`HC_BF16_MAX_TOKENS + 1`, one floor for both mixer families) with one WARN instead of 128; the shipped
> default stays **512** (the band below it does not pay: -1.0 % at 128, -0.8 % at 256).  `scripts/gate-seqpar.sh`
> arm 6 asserts the clamp, the 16-token refusal, a clean 17-token split and a sub-floor tail chunk.  The
> `--load-mode` help now says `mlock`/`mmap+mlock` is a RESIDENCY request for the tensors the CPU reads (and the
> load itself), that a fully offloaded model has nothing left for it to keep, and that host-resident experts are
> pinned by the tier whatever the flag says.  Record: `ENVIRONMENT.md` §21/§19, `INVARIANTS.md` r296 item 2.

> **r291 amendment (contributor PR #315, @briansp2020): sequence parallelism for the qwen4exp hyper-connection
> work, DEFAULT ON (`LLAMA_SEQPAR=0` off).**  Under `-sm tensor` every device used to run the whole
> hyper-connection chain (mixers, combine, gated norms, the shared expert and the GEMMs over them) for every token
> of a ubatch.  A prefill ubatch of at least `LLAMA_SEQPAR_MIN` (512) tokens on a 2+-device `-sm tensor` layout now
> keeps the residual streams token-split from layer 0 to the last layer: each block gathers its `hc_mixed` input
> (token-axis all-gather), the shared expert runs on local tokens, and the attention and MoE partial sums are
> reduce-scattered by token instead of all-reduced.  PLE layers and the last layer run on the gathered streams, so
> the logits/MTP tails keep their shape.  **This block carries the mechanism** -- a new `GGML_OP_TOKEN_SCATTER`, the
> Meta token-axis split state and the scatter/gather subgraph handling, the generic gather extended to the token
> axis, and two comm hooks (copy-engine reduce-scatter + token all-gather) on **block 01's** scratch and event
> protocol, each following the selected all-reduce arm and declining to all-reduce + local slice / generic copies
> when it cannot -- because block 12 owns the `ALL_GATHER` collective and the op-table plumbing it extends; the
> qwen4exp graph changes are here too, so the feature lands as one block.  **Worth** (2 x R9700, Flash-Next GSQ-RCO
> IQ3_XXS `-ncmoe 47 -ot per_layer_token_embd.*=CPU`, `-ub 4096`, 2 interleaved rounds): pp31500 copy-engine chain
> **+7.3 / +7.0 %**, default (RCCL-ring) chain **+2.2 / +2.1 %**; MTP prefill **+15.3 %** with decode flat;
> `-npl 1,4,8` flat/+3.2 %.  **Wire:** the bf16 gather wire ships (`LLAMA_SEQPAR_GATHER_BF16=0` = F32); the F32 wire
> is better on both logit metrics but **-2.1 %** on the default chain, so it is the kill-switch, not the default.
> **Purity:** not bit-identical -- the per-token chain runs at `T/n` (a batch-width change, the same class as `-ub`,
> **not** the reduce-scattered sums: `RS=0` reads the identical KLD), 0.014184 / 96.373 % against a same-kernel
> `-ub 256` control of 0.013587 / 96.225 %, exactly its own round-only control; OFF is inert (KLD 0.000000 and
> byte-identical text at 2 devices, 3 devices and `-sm layer`).  **Gate:** `scripts/gate-seqpar.sh`.
> **Floor guard (`TODO` #330, superseded by r296):** r291 clamped `LLAMA_SEQPAR_MIN` to 128 because a token-split
> ubatch below it was believed to overflow the Meta split-state recursion.  r296 fixed that cache (block 09) and
> found the band's real limit: the **fused hyper-connection** decode band, which has no token-split form, so the
> clamp is now **17** (`HC_BF16_MAX_TOKENS + 1`) and the shipped 512 is untouched -- see the r296 amendment above.
> `GREEDY-PURITY.md` §92, `INVARIANTS.md` r291/r296, `ENVIRONMENT.md` §21, `benchmarks/2026-11-15-seqpar.md`.

> **r275 amendment:** the transport-coupling WARN in `moe-expert-cache.cu` escapes its literal percent (`-41 %%`); it
> printed `invalid conversion specifier ')'`.  Diagnostic text only.

> **r258 amendment (`TODO` #133, closed): an identity expert table is served IN PLACE in the prefill band.**
> `moe_cache_get_table`'s identity fast path and `moe_cache_take_over` were both gated on `ne[2] <= band`, so
> above the band the scheduler staged the whole expert table into a ring slot (pinned master) or gathered it
> into the split input (host pool) on **every ubatch**.  At a 100 %-resident arena that is the table read back
> out of VRAM: 63 648 MiB re-copied for a 5246-token prompt on three RDNA4 GPUs, serialised against the
> compute, which left 3-GPU prefill **slower than 1-GPU**.  The band gate is now lifted for identity tables
> (only): a new side-effect-free iface query `moe_cache_in_place` lets `sched_stage_issue` skip the staging for
> such an input (the same all-or-nothing early-out the device gather uses), the input loop's take-over has no
> band restriction, the slot-remapped path stays band-only, and `ggml_cuda_cache_blocks_fusion` stands down the
> prefill MoE fusions that read the expert table directly (MMB GLU, the fused MMQ gate+up, the MMQ
> swiglu→down fold) for a table served in place, because they bypass the dispatch's redirect.  Worth **+171 %**
> prefill on the pinned tier (1489.6 -> 4033.9 t/s) and **+13.5 %** on the default pool mirror (3588.8 ->
> 4072.4), inert on a non-identity arena; byte-identical greedy text, prefill KLD 0.000000, identical MTP
> acceptance (0.67258), `gate-host-pool.sh` 42/42.  `ggml_backend_buffer_get_usage(NULL)` now answers
> `GGML_BACKEND_BUFFER_USAGE_ANY` (MMQ/MMB take the buffer-less arena tensor above the band).
> `MOE_EXPERT_PREFILL_IN_PLACE=0` is the kill switch.  `INVARIANTS.md` r258,
> `benchmarks/2026-11-10-prefill-in-place.md`.

> **r240 amendment (GitHub issue #290): the `hc_combine_norm` base copy is released per statement.**  The
> [repeat]-anchored combine+norm matcher reads `block_out` from a **pool copy** when `add` or `mulg` reuses the
> base's buffer.  r236 registered that copy on the device `pool_stack` *before* the window's `set_bf16*()`
> calls, which push an mmb activation block and the BF16 src1 block; the pool is LIFO, so killing the copy
> could not free it and it stayed live until the **end of the graph** — one copy per layer, i.e. ~2.2 GiB on a
> 26-layer device under `-sm layer`, which is what ran device 0 out of memory on a 259.6k-token prompt
> (reporter: 26 live entries on device 0, equal to the layers per device).  The copy is now made as the **last**
> pool allocation of the window and killed right after the launch: `set_bf16*()` only *read* `block_out`, so
> the copy is still taken from the same, intact base, and `blk_in_bf16` is re-pointed at it so an armed
> `LLAMA_HC_BLK16` read follows the same bytes.  This is the reporter's own one-line fix, made to actually
> free: measured `hc=31/620.0` -> `hc=0` on device 0 (3 devices `-sm layer -ts 60,20,20`, `-ub 2048`), per-graph
> retention 1854.6 -> 292.0 MiB (with the two cache reuses, block 10's note), VRAM peak -1074 MiB on the card
> that runs out first (`-c 262144`: 31600 -> 30526 MiB of 32624, i.e. 1024 -> 2098 MiB of headroom), prefill
> flat, greedy text byte-identical (`8447c7032117`).  Inert under `-sm tensor` (that
> path emits `DSV4_HC_POST` instead of the repeat chain).  Gate: `scripts/gate-hc-base-copy.sh`.
> `INVARIANTS.md` r240, `benchmarks/2026-11-09-issue-290-hc-base-copy.md`.

> **r237 amendment: the expert arena now arms before the first ubatch, and a prefill-only run is no longer
> uncached (`TODO` #305, closed).**  Two independent gates kept the arena out of exactly the runs that needed
> it: the deferred sizing waited for a `<=8`-token pass (only a warmup provides one), and the H2D **staging
> ring** staged a host-weight split *before* the input loop, so `moe_cache_update` — the only place a table
> registered, primed and sized — never ran at all.  A `-ncmoe` prefill-only run therefore reported `tables=0`,
> `arena 0.0 MiB`, `prefill cache staging: nomatch=<N>` and streamed the **whole host expert set** over the
> link on every ubatch (32 640 MiB at 28.7 GB/s = 1.11 s/ubatch, which is exactly the 438 t/s it read as a
> "delivery regression" against upstream's 529).  Three pieces:
> 1. **`moe_cache_register`** (new iface hook, geometry-only, no routing): the scheduler walks EVERY split's
>    routed host-expert inputs once at the top of `ggml_backend_sched_compute_splits` (gated on
>    `moe_cache_pending`) and registers them, so the table set is known before the first split computes.  The
>    Meta backend forwards it per device with that device's slice geometry (the same derivation its update hook
>    uses), which is what makes `-sm tensor` work at all — its update hook declines every prefill width.
> 2. **Arm at registration**: the moment the expected table set is complete the arena sizes (`g_alloc_priming`,
>    so it never extends the reserve a live wide prefill needs), and the FIRST ubatch is already staged
>    `1 - residency` of the bytes.  This replaces the `n_tok <= 8` gate on the priming-time sizing.
> 3. **`moe_cache_stage_ready`** (second iface hook): stage a routed host-expert table only when the cache can
>    actually fill it from the arena — a ring round-trip that gains nothing still pays a slot plus the
>    slot->input D2D (measured 3446 vs 2658 t/s on a small mid-prefill arena at `-ub 4096`).  It answers
>    "true/no opinion" when the cache is off or the device expects no host experts, so `MOE_EXPERT_CACHE_MIB=0`
>    stays byte-identical to r236 (437.5 vs 438.5 t/s).
>
> Measured (35B-A3B Q8_0, `-ncmoe 48`, `-ub 512`, 1 GPU unless stated): pp512 **438.5 -> 1209** (+173 % over
> the delivery, +129 % over unpatched upstream), `-p 4096` ub sweep +171/+112/+52/+52 %, 2-device `-sm layer`
> +217 %, **2-device `-sm tensor` 799 -> 2457 (+208 %)** (new capability), decode `tg128` 82.94 vs 82.98,
> real-text prefill 1414-1428 vs 1423, 35B greedy text identical (`139 chars e2dde701fc04`), 4B anchor
> `1c5d32ac537d`.  Deliberately NOT forwarded through the Meta backend: `pending` (that is what the
> registration pre-pass exists to make unnecessary — a forwarded "pending" that never cleared disabled the ring
> for a whole run, measured 356 vs 799 t/s).  Kill switches: `MOE_EXPERT_CACHE_MIB=0`, `GGML_SCHED_STAGE=0`.
> No new environment variable; the residual (the staged fill still assembles the whole table out of the arena
> per ubatch) was `TODO` #133 -- closed in r258 by the in-place identity read (the block's own r258 amendment
> above).

> **r229 amendment: a latched pinned tier keeps what it owns, and an arena it cannot fill is not armed
> (issue #278).**  Two fixes in `moe-expert-cache.cu`, both only reachable on a box whose pinned tier has
> **latched off** (the first refused `cudaHostAlloc`, which is Windows-at-the-aperture-ceiling in the field and
> is emulated on Linux by the new diagnostic `MOE_HOST_POOL_PIN_FAULT`):
> 1. **`table_pool_locked` looks for an existing pool BEFORE the latch guard.**  The guard is now about the tier
>    no longer GROWING, not about discarding ~9 GiB of pinned memory the run already owns.  `bounce_acquire` always
>    drew that line (it reuses a drained ring entry before its own latch check); this lookup did not, so one late
>    refusal made every pool built during the load unreachable and every expert copy after it pageable — the
>    driver-staged path the pool exists to avoid, on the box where pin budget is the scarce resource.  Measured on
>    `gate-host-pool.sh`'s new `pinlate` arm: **7 060 fills served from pre-latch pools with 110 failed fills**
>    against **0 and 1 587** for the guard-first order, with identical text.  The census names it:
>    `N expert fills were served from a host pool built BEFORE the refusal`.
> 2. **`moe_cache_rearm` no longer arms a layer that cannot fill** (`table_has_fill_source_locked`, layer-uniform
>    because a mixed-slot layer reads the wrong expert).  Arming such a layer costs the arena, a
>    `cudaDeviceSynchronize` per table and one doomed seed fill per slot, and changes no downstream decision: the
>    ops decline either way.  A source-less layer is stood down wholesale, named once
>    (`left N stood-down expert-cache tables in M layer(s) DISARMED ...`) and its `g_rearm_slots` entry zeroed so
>    the caller's second re-arm pass does not repeat it.  Measured on the reporter's config with the latch
>    forced: the arena stays at **13 645 MiB instead of growing back to 19 225**, text byte-identical.
>
> Both are inert unless the tier latches (the shipped default path never does), so no default and no gate
> criterion changed.  Gates: `gate-host-pool.sh` **37/37** (8 arms, all byte-identical `a99ccbd97ecb`, the new
> `pinlate` arm included), coherence `1c5d32ac537d` at 1 GPU and 3 GPU `-sm tensor`, MTP four-axis at `-n 3000`
> on the dense 27B, `validate-set.sh` green, per-block build 2/2.  Record: `WORKLOG.md` 261106.020.

> **r261 amendment (`TODO` #132 retired): a `-sm tensor` fill reads only THIS device's slice.**
> Each device owns a slice of every host expert, and for `ffn_gate_exps`/`ffn_up_exps` that slice is
> **contiguous** inside the expert (`CACHE_GEOM`: `expert_bytes 884736 host_bytes 1769472 src_off 0 host_pitch 0
> split_axis 1`), while the consumer copies exactly that run (`copy_slot_from_src` -> `base + src_off`, 1-D).
> `expert_host_src`'s fallback fill read the **whole** expert anyway, so every cold expert was read from storage
> at double size on a multi-device split.  `MOE_HOST_POOL_SLICE_READ` (default on) now reads `expert_bytes` at
> `file_off + expert*host_bytes + src_off` into the pinned entry **at `src_off`**, which leaves
> `copy_slot_from_src` and its four consumers (the bounce, `fill_slot_from_host`, the prefill gather, the staging
> fill) untouched; a **strided** slice (`host_pitch > 0`, an axis-0 `down_exps` split) or a **fused** table
> (`n_slices > 0`) keeps the whole-expert read, because its slice is not one run and one sequential read beats
> `rows` strided ones.  Measured (122B-A10B UD-Q4_K_XL, `-ncmoe 48 -lme 54`, `MOE_HOST_POOL_DIO=1`, `-n 1000`,
> same binary, `MOE_HOST_POOL_SLICE_READ=0` is the A/B arm): 2-GPU x8 pair **18.98 -> 20.12 t/s decode (+6.0 %),
> 844.9 -> 917.8 prefill (+8.6 %), 193 221 -> 173 354 MiB of disk (-10 %)**; 3 GPUs **+0.8 % decode, 1126.9 ->
> 1406.8 prefill (+24.8 %), -16 % disk**; **inert at 1 GPU**, which is what the geometry predicts (there
> `expert_bytes == host_bytes`).  Gates: greedy text byte-identical across the arms *and* against the pre-r261
> binary (pair host-expert `fa20f8883726`, dense 4B `51daef9ef546`), `gate-prefill-logits.sh --record
> --ab "MOE_HOST_POOL_SLICE_READ=0"` mean KLD **-0.000000 / 100.000 %**, `gate-host-pool.sh` **42/42**,
> `validate-set.sh` green, per-block build 2/2.
>
> **The item's own mechanism was refuted, and it is worth knowing why** (`benchmarks/2026-11-11-host-pool-slice-read.md`
> §1): a decode graph is one split per layer, and the scheduler copies a split's host-weight inputs — beginning
> with a full meta-backend **synchronize** for the routing ids — *before* dispatching it, so when a miss is
> discovered the device has nothing in flight.  Measured on that arm (58.6 ms/step): the readback is 24.0
> ms/token and *is* the device's compute, and `moe_cache_update_host` adds 33.2 ms/token of strict device idle,
> of which the demand source is 31.7 ms.  A demand-fill "overlap worker" therefore has nothing to overlap with;
> a shared per-host-tensor ring across the two devices (built, 4 entries, 1 188 MiB) hit **0.5 %** and was
> dropped.  The residue is a *coverage* question (`TODO` #141) and the devremap's cold source, not a pool knob.

> **r231 amendment: the pool's re-layout fills are issued in FILE order, not heat order.**
> `TODO` #280's crossover pass (`archive/work/host-expert-parity/RESULTS-2026-11-07-radix.md`) found that the biggest
> single term in a non-mirror tier's field prefill is not bandwidth but the **band-transition tail**:
> `pool_rerank_from_heat_locked` runs after the last prefill ubatch (the arena's slot count changed 179 -> 79, so
> the pool's "arena complement + mirrored residents" layout is re-derived), it frees and re-fills 1 500-6 400
> pool slots one 0.65 MiB expert copy at a time, and the client pays all of it before its first token (measured:
> 13.5-18.6 s of a 50k first pass at `-lme 44`, 7.2 s at `auto`, 0.6 s on a mirror, which returns early).  The
> loop walked `want` in **heat order**, i.e. random offsets in the GGUF, although one table's experts are
> contiguous (`src_offs + e*host_bytes`).  It now collects the to-fill set and sorts it ascending when
> `MOE_HOST_POOL_FILL_ORDER` is not `rank`.  The fill **set** is unchanged (a slot is interchangeable by
> construction), so no decision moves: measured **tail 13.5-18.6 s -> 9.4-9.7 s**, prefill 769/780 -> 874/779 t/s,
> fills 8 315 -> 7 352, `DIO` arm unchanged (1.6 -> 1.2 s), decode unchanged, greedy text byte-identical
> (`sha=cf7f8b23f404`, five arms) and `gate-host-pool.sh` 37/37.  The rest of the tail is page-cache/reclaim
> pressure under the memory cap -- the fill *source*'s business: `MOE_HOST_POOL_DIO=1` removes ~90 % of it
> (`ENVIRONMENT.md`, the `MOE_HOST_POOL_DIO` row).

> **r232 amendment (issue #281): the coalesced prefill read runs in BOTH fill modes.**
> `scripts/gate-host-pool.sh`'s lineage aside, this was a one-predicate defect with a 2x cost.  `stage_span_fill()`
> serves a run of >= 2 experts that are in NEITHER tier with one file read per 16-expert chunk (r224), but both
> call sites' `span_geom` required `g_pool_dio` — so the arm r212 made the field default (`MOE_HOST_POOL_DIO=auto`
> mirrors `--load-mode`, and `mmap` is buffered) could not coalesce at all and read each missing expert out of the
> model MAPPING, one ~0.65 MiB demand fault at a time.  The change drops the two `g_pool_dio` terms and lets the
> span read the file with the mode's own open: O_DIRECT when the disk tier is on, a plain buffered `pread`
> otherwise (same page-cache pages as the mapping, so the fill *source* is unchanged — only the granularity, and on
> Windows the fault behaviour: a mapped fill there is a demand fault per 4 KiB page at 715 MiB/s).  Measured on the
> 56 GiB rig, Flash-Next + MTP, `-c 204800 -ub 6144`, cold cache, 50k prefill x2, two interleaved reps: `-lme 12`
> (26 % coverage, the issue's shape) **513-545 -> 821-875 t/s** and 220-330 GiB -> 95 GiB of storage reads;
> `-lme 36` (77 %) **985-1235 -> 1307-1446**; a near-mirror pool **inert** (1889 vs 1890); decode unchanged
> (9.31 s vs 9.28 s for 600 tokens).  It also beats the issue's workaround (`MOE_HOST_POOL_DIO=1` + span:
> 631-663 t/s) by 30 % with 2.4x better decode.  Gates: greedy text byte-identical to r231 on a dense and a
> pool-engaged arm, `gate-prefill-logits.sh` mean KLD 0.000000 / same-top-p 100.000 %, `gate-host-pool.sh` 37/37.
> The fill-source half of the investigation (`MOE_HOST_POOL_FILL_SRC`, reading the pool fill from the file too) is
> **not** in this release: +38 % on top of this change but -41 % on its own, and exactly neutral when the pages are
> cacheable, so it is a headroom bet — recorded in `archive/work/host-pool-fill-transport/` and `WORKLOG.md`
> 261107.006, and from 2026-11-09 staged as the optional artifact `optional/host-pool-fill-src/` (`TODO` #306 —
> **superseded in r262** by the delivery's own `MOE_HOST_POOL_TRANSPORT` / `--load-mode buffered|auto`, which is why
> that artifact was archived to `archive/work/host-pool-fill-src/` at r285, `TODO` #324).

> **r234 amendment (`TODO` #271/#272): name the prefill staging decline, and split the priming pass out of
> the census.**  Two additions in `moe-expert-cache.cu`, both log/accounting only (no data path changes):
> 1. **`stage_decline_note()` records, once per table, which predicate declined the prefill staging copy**, and
>    `report_locked` prints **one WARN per run** with the count, the reason and up to 12 tables (the rest at
>    INFO).  Before this, a pinned master's `ok=819 unusable=450` named nothing at any verbosity.  The reason
>    it names is `arena == nullptr && slots == 0` — a table **stood down for the prefill only**, because the
>    prefill's compute layout took the slab chunks its arena lived in (`moe_cache_evict_slab_range`, mostly
>    `--cache-ram`'s context checkpoints); `moe_cache_rearm()` rebuilds it at the compute-buffer drop.  The
>    eviction line now names the table count too, so the two halves of the story are in one place.
> 2. **The census splits `unsized=` (the priming pass, which declines by design because the arena does not
>    exist yet) from `unusable=`**, so `unusable` keeps meaning "a table that will never be staged".
>
> **Nothing else was changed, deliberately.**  Measured (1 GPU, locked config, balanced `A B B A`): declining
> those 50 tables costs **nothing** (1826 t/s declined against 1824 t/s staged, ±0.1 %) because the scheduler's
> own upload is one bulk async copy on the same copy stream; relaxing the predicate so they stage through this
> block's one-launch kernel is **-10 %**, and staging them with one bulk copy each is ±0 %.  The transport
> ranking itself (`TODO` #272) was re-measured and documented in `ENVIRONMENT.md` rather than defaulted: on one
> GPU the gather wins at `-ub 2048` (+20 %), the copy-engine arm wins from 5120 up (+10-18 %, including 8192,
> which the archived record said it lost) and ties at 16384, while on a **pinned** master
> `GGML_MOE_CACHE_STAGE=0` is **+12.8 %** over this block's staging kernel.  Both winning arms are bimodal on
> this box (identical runs 1873/2177/1865/2180 t/s), so no default was moved.  Gates: `gate-host-pool.sh`
> **41/41**, coherence `d3d554954cba` across 4 host-expert arms, prefill-logit KLD **0.000000 / 100.000 %**,
> `validate-set.sh` green, per-block build 2/2.  Records: `WORKLOG.md` 261107.011,
> `archive/work/host-expert-transport/`, `INVARIANTS.md` (r234), `ENVIRONMENT.md` (the transport note).

> **r233 amendment (issue #278): name the Windows HIP runtime, and make the pinned tier closable.**
> The ~9.3 GiB pinned ceiling that r223/r227 recorded as "Windows/WDDM" is the **driver-shipped HIP runtime**,
> not Windows.  Issue #278's box had `amdhip64_7.dll` from the Adrenalin driver in `System32`; with the
> official TheRock ROCm 10.1 runtime beside the same r229 binary the tier pinned **16 004 / 40 078 MiB** with
> **141/141** host tensors and 0 failed fills (and no hang), where the driver runtime latched at ~9.3 GiB.
> Two additions, both inert on a box that does not hit the condition:
> 1. **`wddm-mem.cu`: `ggml_hip_runtime_module_info()`** resolves the loaded `amdhip64_7.dll`, returns its
>    path, whether it is the `GetSystemDirectoryA()` copy, and `hipRuntimeGetVersion()`.  `moe_cache_init`
>    logs one INFO line (`HIP runtime 7.16.26385 from <path>`), and when the module is the system-directory
>    driver copy it logs one WARN naming the measured ceiling/hang, the remedy (put the TheRock runtime DLLs
>    beside the executable) and the kill switch below.
> 2. **`MOE_HOST_POOL_PIN`** (default `1`, kill-switch): `0` closes the pinned tier from the start on ANY
>    platform (`g_pinned_off` with a named reason), so no host pool is built and the bounce/coalesced-span
>    rings never allocate; every fill takes the pageable model-mapping fallback (correct, slower).  The exit
>    census names the switch instead of reporting a fictitious refused `cudaHostAlloc`.
>
> The r229 latch and re-arm rules are unchanged (the r229 report's remaining state is "pools exist, tier
> latched"; with the TheRock runtime that state no longer occurs, and on the driver runtime the switch avoids
> it).  Gates: `gate-host-pool.sh` **41/41** (9 arms: the new `pin0` arm proves no pool + the census line +
> byte-identical `a99ccbd97ecb` text), coherence `1c5d32ac537d` at 1 GPU, `validate-set.sh` green.  Records:
> `WORKLOG.md` 261107.008, `INVARIANTS.md` (r233), `ENVIRONMENT.md` (`MOE_HOST_POOL_PIN`).

> **r228 amendment: the eviction demote is a DECODE-CLASS notion.**  `TODO` #281, found by measuring the r224
> demote on a 59 GiB field box (56 GiB cgroup + ballast, one R9700, `auto` = 97.7 % coverage): the exchange
> headroom (`K = 4 %` of a table's slots, ≈20) was larger than the pool's coverage gap (12 experts per
> 512-expert table), so the reserve held free the very slots the complement needed, every prefill fill was
> refused, and each ubatch re-read the missing experts through the bounce ring — first-pass 50k prefill
> **1 837 t/s with `MOE_HOST_POOL_SINK=0` against 867 with it**, decode flat, the gather's "neither tier" volume
> 10.8 k → 46 k experts.  Three rules now hold, all in `moe-expert-cache.cu`:
> 1. **`K` is capped by the coverage gap** (`n_experts - slots`), so a near-mirror pool cannot reserve slots it
>    could never refill;
> 2. **a PREFILL fill ignores the headroom** (`expert_host_src(..., prefill=true)` from the gather and the
>    staging path, and `stage_span_fill`): it is the coverage path, and leaving slots free for a demote is
>    meaningless while a ubatch stages the whole host table.  A new census line reports
>    `sink headroom: N prefill fills took the exchange slots` so the override is visible, not inferred;
> 3. **a NEAR-MIRROR pool disengages the exchange** (coverage gap < 4 % of the set).  At 97.7 % the demote
>    measured **no decode gain** (75.6 vs 76.2) and cost 43-53 % of the first prefill, because the decode-band
>    churn moves the pool's content away from the complement the next prefill must read; with the disengagement
>    that cell is byte-for-byte the `SINK=0` path (census `sink near-mirror tables ... 144`, 0 demoted, 0
>    headroom fills) and the prefill returns to 1 907-1 938 t/s.
>
> **Unchanged, and re-measured on the fixed tree:** `-lme 44` (93.7 %, gap 32) **+19 % generation / +48 %
> prompt**, `-lme 36` (76.9 %) **+8-9 %**, a full mirror inert (0 demoted, 144 mirror tables).  Gates:
> same-seed greedy text `sha=880c932888f8` identical on both `SINK` arms, `gate-host-pool.sh` **31/31**
> (including `sink` / `sinkfail`), per-block build 2/2, `validate-set.sh` green.  Record:
> `archive/work/host-expert-parity/RESULTS-2026-11-06.md`, `WORKLOG.md` 261106.019.

> **r224 amendment (the `host-expert-split` campaign): the pool LEARNS from evictions, is ranked by the
> DECODE counter, and its prefill reads are coalesced — plus the heat-save truncation fix.**  Four things landed
> together, all in `moe-expert-cache.cu` (the cache-side hooks they use — `host_pool_t`, the pool prepopulate, the
> gather/staging read paths — live in block 09; this block owns `pool_rank_experts_locked`,
> `moe_cache_forget_all` and the pool's policy):
> 1. **`MOE_HOST_POOL_RANK` (default `decode`)** ranks the arena's complement by the counter the arena itself seeds
>    from; `combined` is the pre-r224 ranking and the documented workaround for a parallel-slot deployment (the
>    ranking's sign inverts in a prefill-dominated `-npl 4` mix, `TODO` #275), `floor` keeps the prefill-hot
>    percentage ahead of it.
> 2. **`MOE_HOST_POOL_SINK` (default on) is an eviction DEMOTE**: an admitted miss copies its arena victim into a
>    pool slot the layout already holds as **headroom** (`MOE_HOST_POOL_SINK_SPARE_PCT`, 4 % of a table's slots,
>    below the budget, so the pool never grows), one D2H, before the incoming fill overwrites the arena slot.  It
>    **declines** — dropping the victim as before — when no headroom slot is free, when the geometry is a strided
>    `-sm tensor` slice, or when the copy fails; a failed demote is never published (`gate-host-pool.sh`'s
>    `sinkfail` arm).  It is inert against a full mirror (`slots >= n_experts`), where there is nothing to win.
>    Measured at `-lme 36` on a frozen real-world prior: **+5.3 % alone, +7.8 % with the ranking**; 6-8 % of
>    demoted slots are used again against a ~3 % break-even on this box's NVMe.  This **corrects the r113
>    "no write-back" conclusion in place** — what r113 measured was a swap into a resident's slot on a covering
>    pool (`INVARIANTS.md`, r224).
> 3. **`MOE_HOST_POOL_STAGE_SPAN` (default on) coalesces the prefill reads**: a run of >= 2 consecutive experts
>    in neither tier is ONE aligned `O_DIRECT` read per 16-expert chunk into a pinned ring buffer instead of one
>    ~0.65 MiB read per expert.  Prefill **+81 % at `-lme` 12, +57 % at 18, +14 % at 36**, generation unchanged,
>    text byte-identical, 0 fallbacks (`archive/work/host-expert-split/W4-SPAN-READS.md`).
> 4. **The exit-time heat flush ran after the tables were dropped**, so a run shorter than the 60 s debounce
>    rewrote a curated heat map as a header-only 32-byte stub.  The flush now happens in `moe_cache_forget_all`
>    before the tables go.  Also removed: `MOE_HOST_POOL_SINK_TAX` (W1's instrument, its measurement recorded) and
>    the `invert` ranking probe.
>
> Gates: `gate-host-pool.sh` **28/28** with two new demote arms; same-seed text `880c932888f8`;
> `gate-per-block-build.sh`, `gate-prefill-logits.sh` and the MTP four-axis as recorded in `WORKLOG.md`'s r224
> entry.

> **r220 amendment (PR #268, @slavap): the cross-backend input copy is ordered on a PER-COPY event.**  The general
> D2D split-input copy used the backend's shared per-device `copy_event` -- issue on the source stream, re-record
> that event, wait the destination stream on it.  A queued HIP stream wait resolves against the **latest** record at
> execution, so a copy still in flight re-records the event and re-binds the consumers already queued on it, and
> independent cross-backend copies then serialize against each other (the submitter measured ~0 % overlap in a
> two-lane prefill; it is reachable here wherever two copies overlap, which the pipelined layer split does).
> `cpy_tensor_async`'s body is now `cpy_tensor_async_impl(..., ev_nowait)` and the new optional iface member
> `cpy_tensor_async_nowait` takes a **caller-owned** event, recorded on the source stream right behind the copy and
> waited on by the consumer, so no wait is ever re-bound; the scheduler keeps a ring of those events per source
> backend (a slot is re-recorded only after its previous record completed) and restarts the rings at every full
> synchronize.  `GGML_SCHED_COPY_EVENT=shared` restores the old path (kill switch, A/B and bisection).  The iface
> member is APPENDED at the end of `ggml_backend_i` (it is initialized positionally).  Bit-exact: same-seed text
> identical on `-sm tensor`, `-sm layer` and `-sm layer -ncmoe`; throughput-neutral (pp8192 3-GPU `-sm layer`
> 6311 vs 6317 t/s) -- the repair decouples copies, it is not a speedup where they were not contending.  Records:
> `WORKLOG.md` 261105.006, `INVARIANTS.md` r220.

> **r217 amendment (issue #273 items 2, 3 and 4): `seq_rm` stops at the parked bound, the drafter's prompt is
> no longer copied per step, and this block's `getenv` reads are latched.**  (a) `llama_kv_cache::seq_rm()`
> scanned to `used_max_p1()`, which with `--kv-unified --parallel 2` is the whole cache because the parked idle
> slot sits at the top; a sequence that is not parked now stops at `used_max_p1_below(park_bound())` (a parked
> sequence holds only cells at or above the bound, and no other sequence has a cell there).  Measured on a
> 131 072-cell unified cache with a 64-cell parked sequence: **42.127 -> 1.358 us per removal** (31x), the
> parked cells and a full removal of the live sequence unchanged; `scripts/gate-park-idle-slots.sh` green.
> (b) `server-context.cpp` only fills `slot.spec_prompt` when `prompt.tokens.has_mtmd` -- without media the
> slot's own vector IS the prompt the drafters read inside `common_speculative_draft()` -- removing a
> **28.8 us/step** copy at 110K tokens.  (c) `ggml-cuda-slab.cu`, `ggml-cuda-moe-cache-hooks.cu` and this
> block's `getenv` lines are latched (the `GGML_CUDA_SLAB_STATS` 7 681-15 552 per-op reads are gone;
> `ggml_cuda_slab_stats_on()` is the shared accessor).  Same-seed text identical on all four parking-gate
> requests and on the reporter's server shape.  Records: `INVARIANTS.md` r217 facts 2 and 4,
> `benchmarks/2026-11-05-issue-273.md`.

> **r214 amendment: the slab's narrow-2 region is MAPPED for its whole extent.**
> `ggml_cuda_slab_narrow2_commit_locked()` pinned the MTP draft's compute region at the top of the slab's reserved VA
> and mapped it **only when the whole region lay above `mapped`**.  In the shortfall case -- the region **straddles**
> `mapped`, which is what the r106 arena-yield branch exists for -- it mapped *nothing*, so the top of the draft's
> compute buffer was reserved-but-absent VA: on a no-XNACK part the first device access past `mapped` is an
> unrecoverable `HSA_STATUS_ERROR_MEMORY_FAULT`.  Measured on a 2-device `-sm layer` Flash-Next at `-c 204800`
> (`-ncmoe 48`, q8_0 KV): 1.37 / 1.31 GiB of the draft's 1.50 GiB compute region unmapped, the fault in
> `rms_norm_f32` over the MTP head's `mtp_h_state`, while `-c 131072` (2 devices) and `-c 204800` (1 device) fit the
> spare and stayed clean.  The commit now maps whichever part of `[off, off+nf2)` has no physical behind it and
> advances `s.mapped`, so `ggml_cuda_slab_arena_top()`'s `min(mapped, ceiling)` clamp is load-bearing.  Every arm is
> byte-identical in text to r213 (`3ba9d426b43bc6b7` Flash-Next, `25678ef8d1fc4cfa` the 35B-A3B + DFlash2 narrow-2
> arm, `f9f1f58c296e`/`b065f37593b3`/`4ac3a523160f` the coherence arms); prefill-logit KLD 0.000000 / 100.000 %.
> Records: [`../WORKLOG.md`](../WORKLOG.md) 261104.007, `INVARIANTS.md` r214.
>
> **r212 amendment: the host pool's fill mode mirrors `--load-mode`.**  `MOE_HOST_POOL_DIO=auto` no longer guesses from
> `MemAvailable` ("the set does not fit beside the pool -> O_DIRECT"), which on a tight box always said O_DIRECT and silently
> overrode the operator's `--load-mode mmap`.  A mapped load is a request for the page cache, so the pool fills through it; an
> O_DIRECT fill is an explicit `MOE_HOST_POOL_DIO=1`.  A pool only exists on a mapped load (its master *is* the model mapping), so
> in practice auto = buffered.  Measured on a 113 GB Flash-Next, 2 devices, `-ncmoe 48 -lme 60`: the population drops from **95.20
> GiB of storage reads at 2 785 MiB/s (35.8 s)** to **95.20 GiB of mapping memcpys at 4 062 MiB/s (24.8 s)** with zero drive traffic.
> New iface entry `moe_cache_set_host_fill_mode`, APPENDED at the end of `ggml_backend_device_i` (it is initialized positionally);
> the loader reports its resolved `use_direct_io` once, from its constructor.  Value-identical: the buffered-vs-O_DIRECT
> prefill-logit A/B measures KLD -0.000000 / 100.000 %.  Records: `WORKLOG.md` 261104.003, `INVARIANTS.md` r212.

**What it is.**  The tail of the campaigns: CPU wins, the backend-iface fills that every non-CUDA backend
needs for the new hooks, DFlash, the FA instance build grouping, and the small allocator/model fixes that
had no other home.

**Contents.**

* **CPU wins**: an AVX2 block prefilter in the sampler (block max + NaN detection over 64 logits, with the
  scalar fallback preserved), and an AVX2 Q2_0 dot product that reproduces the generic two-rounding
  arithmetic bit-for-bit.  **Measured at r236 (`TODO` #296 / `D8`), and the list is now exact**: the prefilter
  is the win (**+0.54 %** decode, 103.93 vs 103.37 t/s, 3/3 rounds, 4B Q8_0 `--temp 0.8 --top-k 40`, text
  byte-identical `7f950c7d0f76` — it is a filter, so it cannot move the distribution); the Q2_0 dot is **purity,
  not speed** — `test-backend-ops -b CPU -o MUL_MAT -p type_a=q2_0` 85/85, but 0.66-0.69 TFLOPS against upstream
  `#30447`'s non-pure body's 1.23-1.34 (n=1: 177.74 vs 95.10 µs), on a type no delivery model uses.  The three
  non-perf hunks stay for stated reasons: `ggml-cpu.c`'s `GGML_OP_ALL_GATHER` → `dup` and its `get_n_tasks` entry
  are the cross-backend consistency fill, `repack.cpp`'s three `nullptr`s are what silence
  `-Wmissing-field-initializers`, and the sampler's scalar fallback preserves non-AVX2 hosts.  **Two dead hunks
  were dropped at r236** (a one-line `// quants.c` comment in `arch-fallback.h`, and a `static` on the
  `GGML_CPU_MOE_OFFLOAD_THREADS` `getenv` inside the already-memoised `ggml_backend_cpu_moe_offload_cap()`;
  records: `WORKLOG.md` 261108.011, `benchmarks/2026-11-08-host-expert-prefill-transport.md`).
* **DFlash**: the F1 device-resident layer-input path made default-on with a warn-once fallback
  (`GGML_LF_DFLASH_DEV=0` disables), `GGML_LF_FAST_TOPK`, and — since **r106** — DFlash2 under
  `-sm tensor` (see the fold below; the r54 clean rejection is gone).
* **The DFlash draft's compute reserve measures both of its graphs at their real widths (r162, issue #239).**
  A DFlash/DFlash2 draft context alternates a KV-injection graph (target-feature rows, up to `n_ubatch`, on
  the main scheduler) and a noise-block decoder graph (at most `n_seq × block` tokens, on the alt scheduler).
  `sched_reserve()` measured both shapes from the generic token ubatch at `n_ubatch`, and the decoder applies
  the lm_head to every row, so `result_output` reserved `[n_vocab, n_ubatch]` f32 — **1940 MiB** of the draft
  context's **2444.41 MiB** device compute buffer at `-ub 2048` on a 248k vocabulary, for a width no graph
  ever uses (runtime decoder rows are `n_seq × (n_max + 1)`).  `graph_reserve()` takes `reserve_injection`,
  which builds the measure ubatch with a non-null embd marker (`llama_batch_allocr::ubatch_reserve(...,
  with_embd)`), and a DFlash draft now reserves the injection at `n_ubatch` plus the decoder at
  `n_seq_max × max(block, n_outputs_max_per_seq)` (the block covers lilicorr and DSpark).  The buffer keeps
  the larger of the two, so neither shape can grow it mid-run (issue #42), and the final layout stays at the
  injection graph, which is the one the main scheduler runs.  Measured (27B UD-Q5_K_M + DFlash2-Q4_K_M, 1×
  gfx1201, `-ub 2048`, q8_0 KV): draft device compute **2444.41 → 264.15 MiB (−2.18 GiB)**, free VRAM
  8622 → 10802 MiB; host compute 40.18 → 200.14 MiB (the injection's F32 feature input, which the host
  injection path needs and the F1 gather's output matches).  Greedy text byte-identical in every arm (1 GPU,
  2 GPU `-sm tensor`, F1 on/off, `LLAMA_DRAFT_SCHED2=0`, and a deterministic 1-slot server with
  `ngram-mod,draft-dflash`); draft counts and acceptance identical.  No knob: nothing is disabled, the
  reserve is simply smaller (`WORKLOG.md` 261028.004).
* **The backend-sampling compute buffers are reserved once per sequence, and again only for a WIDER
  chain (r169, contributor PR #245).**  `llama_context::set_sampler()` set `sched_need_reserve = true` on
  every set of an offloadable chain **and** on every removal; `sched_reserve()` re-creates the scheduler, so
  `llama-server --backend-sampling` — which sets a chain per request and clears it on release, and for a
  grammar request — freed and re-allocated every compute buffer, at the same size, before each first token.
  `sampling.reserved` now records what the buffers were reserved with and `set_sampler()` reserves only when
  the record does not cover the chain it is given; a chain set again, a narrower one, or a removal needs
  none (the graph is rebuilt anyway — `samplers_equal()` is part of the reuse check — the output buffers are
  sized per decode, and the allocator grows a buffer that needs more).  **The key is the chain's node count
  (`llama_sampler_backend_n_nodes()`), not the sequence id**, because `graph_max_nodes()` is recomputed only
  by a reserve and it sizes the graph's node capacity (`llm_graph_result::max_nodes` ->
  `ggml_new_graph_custom`, which `ggml_build_forward` asserts on), the scheduler's arrays and the
  compute-metadata arena — the allocator's growth covers buffer *sizes*, not node capacity.  The seq-id-only
  key the contributor shipped missed exactly one case, and it is the one
  `tests/test-backend-sampler.cpp`'s `test_set_sampler` performs: a 1-node `dist` chain replaced by
  `top_k + dist` on the same sequence (1 reserve with the seq-id key, 2 with the node count; PASS either
  way — the margin on a 27B is `max_nodes` 81920 against a 4076-node decode graph).  `LLAMA_BACKEND_SAMPLER_RESERVE_ONCE=0`
  restores the per-set reserve.  Numerics-neutral — no kernel, dispatch row or arithmetic touched.  Measured
  (27B UD-Q4_K_XL, 1x gfx1201, `--backend-sampling -c 65536 -ub 2048 --parallel 2 --kv-unified`, a
  2396-token prompt, seven requests, two interleaved starts): median prompt time **1963.9 -> 1895.2 ms
  (-3.5 %)** per sampled request, `sched_reserve` lines over three requests **4 -> 2**, request text
  byte-identical; dense 4B/27B coherence identical to r168 and prefill-logit KLD **0.000000 / 100.000 %**
  (`WORKLOG.md` 261028.011; upstream copy: `../upstream/backend-sampler-reserve-once/`).
* **The DFlash target writes its layer inputs into F1's store from inside the graph (r163, issue #240).**
  F1 kept the extracted layer inputs on the device, but `extract_layer_inputs()` copied them *after* the
  graph ran, so `llm_graph_result::set_outputs()` had to mark them as graph **outputs** — and an output
  cannot be reused by the allocator, so by the last layer every extracted input was still live: 5 ×
  `n_embd × n_ubatch` f32 = **188.8 MiB** of compute buffer at `-ub 2048` on a 27B (757.26 MiB with the
  extraction vs 568.42 with none, measured on the reporter's config).  `set_outputs()` now emits a
  `GGML_OP_SET_ROWS` into the persistent store instead, and `llm_graph_result::set_layer_inp()` (which every
  arch graph now calls instead of assigning `t_layer_inp[il]` directly) closes each layer's extraction
  window: at the next layer's recording it expands that layer's nodes and *then* emits the copy, so the copy
  lands right after the input's last consumer.  The row offsets are a graph **input** (`I32 [n_tokens]`,
  filled per ubatch by `llama_context::process_ubatch`), not a baked view offset: a graph with the same
  shape stays reusable across ubatches at different offsets, and a captured HIP graph replays with the right
  rows.  The store is created in `lf_layer_inp_dev_arm()` at the top of `decode()`, before the first graph
  that writes it, and the context drops and re-reserves its compute buffers once so the smaller layout is
  what the run settles on; the wait for the draft's read of the previous batch moves before that graph.
  The store lives on the device that owns the first extracted layer; a layer input on another device (a
  `-sm layer` split boundary — layers 48/62 on the second card in the 2-GPU arm) is copied across by the
  scheduler, exactly as the post-graph device copy used to be.  **Two side effects are part of the fix:**
  the pinned host rows the *host* path reads are now reserved lazily (`layer_inp_host_reserve()`) — F1 never
  read them, and they cost **200 MiB** of pinned host memory per context at `-b 2048` (the one exception is an
  embedding ubatch: it has no token ids, so the draft reads the host rows and `extract_layer_inputs()` fills
  them on demand) — and the per-ubatch
  `sync_readback()` of the layer inputs is skipped when there is no host readback to order (it was a device
  synchronize per ubatch of a multi-ubatch prefill).  `GGML_LF_DFLASH_DEV_GRAPH=0` restores the pre-r163
  shape (outputs + post-graph copy) for A/B and bisect.  Measured (27B UD-Q4_K_XL + DFlash2-Q4_K_M,
  `-ub 2048 -b 2048`, q8_0 KV): target compute buffer **757.26 → 625.27 MiB**, target output buffer
  **200.95 → 0.95 MiB**, host layer-input rows released after the arm; greedy text and draft acceptance
  **byte-identical** in every arm (1 GPU, 2 GPU `-sm layer`, 2 GPU `-sm tensor` host fallback, 35B-A3B
  `-ncmoe 20`, and a 2-slot `--kv-unified` server: identical text, acceptance 0.74163 in all three arms);
  decode flat within noise (106.2-106.7 t/s at `-n 1000`, four alternating arms) (`WORKLOG.md` 261028.005).
* **DFlash2 under `-sm tensor`** (r106, TODO #78): the selector builds `ggml_top_k` over the draft logits and
  `ggml_get_rows` to read the candidate values back, and those logits are the *target's* `output.weight`
  projection — placed vocabulary-split by the target's policy — so both ops reduce along the split axis and
  the Meta backend aborted on the straddling row.  `build_dflash2_selector()` now pushes the logits through a
  new **`GGML_OP_ALL_GATHER`** collective (this block; §"Facts that span blocks") when the draft is a
  ≥ 2-device tensor split, so every device holds the whole row and the selector runs locally.
  `extract_layer_inputs()` also takes its host path when the layer inputs live in a Meta buffer: the F1
  "device" copy is one pointer range, which a Meta buffer cannot express, and it aborted in
  `ggml_backend_meta_buffer_set_tensor` — **pre-existing for any** DFlash drafter that requests
  `dflash.target_layers` (the r54 guard only covered selector models).  Measured (27B-Q4_K_XL + its DFlash2,
  `-c 16384`, q8_0 KV, 5258-token prompt): **84.5 t/s vs 63.4 for the `-sm layer` config that used to be the
  only one supported** (+33 %), draft acceptance identical to `-sm layer` (0.67742, same per-position
  rates), 3-GPU 61.1 vs 60.8, `--parallel 2` green, `test-backend-ops` 3/3, prefill-logit KLD 0.000000 /
  same-top-p 100.000 %.  `Qwen3.6-35B-A3B-Q8_0` + its DFlash2: 191.0 t/s vs 161.9 (+18 %).  No new knob:
  `-sm layer` remains the escape hatch.  A true Meta *distributed* top-k (gathering `top_k × n_devices`
  candidates instead of the whole row) was the alternative; it needs the same cross-device primitive plus a
  merge, and the gather measured inside the draft step's noise, so the simpler shape shipped.
* **The slab's narrow-2 region yields from the arena** (r106): the draft context's compute buffer is pinned
  into the slab's narrow-2 region at the top of the reserved VA, and that placement only accepted the VA the
  creation reservation left unmapped — i.e. the *draft-context estimate* (`reserve − headroom`), whose
  `compute` term is a measured 512 MiB tier.  A **tensor-split** drafter runs the whole draft graph on every
  device, so its per-device compute buffer measured 1280 MiB, larger than the whole spare: the pin refused,
  the draft fell back to `cudaMalloc`, and with the slab holding the VRAM that failed
  (`graph_reserve: failed to allocate compute buffers`) for `-sm tensor` + a draft + `-ncmoe`.  The pin is
  now two-phase: decide under the lock, evict the arena tables in `[off, mapped)` via
  `moe_cache_evict_slab_range` outside it (the callback re-enters through `arena_free`), then commit —
  mapping the region when it lies above `mapped`, else capping the arena at `off` (`arena_limit` already
  returns `narrow2_off`) and dropping every free run at or above the new top so no later table can land on
  the draft's view.  The unmapped-spare placement is still preferred and unchanged when it fits (1 GPU
  `-ncmoe 40`: "… 0.75 GiB, unmapped VA spare"); plain `-ncmoe` never arms narrow-2.  Measured (35B-A3B-Q8_0
  + DFlash2, `-ncmoe 20 -c 8192`, no override env): 2 GPU **abort → 138.6 t/s**, 3 GPU **abort → 87.4 t/s**,
  acceptance 0.849 both.  `GGML_CUDA_SLAB_RESERVE_MIB` is no longer needed as a workaround.
* **Allocator/model**: `ggml_gallocr_drop_buffers` (free compute buffers and invalidate the layout so the
  next reserve sizes from the current graph), the per-device `max_host_expert_slice_bytes` split rule, the
  application of the embeddings-layer-input preset, and the `-sm tensor` H2D-ring auto-size + narrow-band
  pin.
* **DFlash prompt-ingest tail** (r130, PR #212): a DFlash/DFlash2 draft whose **every** layer attends over a
  sliding window has a window-sized KV cache, but `process()` used to feed it every prompt row — a 110K
  prompt encoded 110K rows, all but the last ~2048 dropped again without ever being read, and each prompt
  batch waited on the target before the draft could start, which also broke the queue of the target's
  prompt ubatches.  `common_speculative_impl_draft_dflash` now takes the prompt end from the block-02 hook
  (`set_prompt_end()`) and skips the prompt rows before the last `n_swa` positions; a batch left with no rows
  returns before the target wait, and the first generation row resets the threshold as the MTP impl does.
  Exact because DFlash sets `LLAMA_SWA_TYPE_STANDARD` unconditionally (`src/models/dflash.cpp`), so the mask
  is `p1 - p0 >= n_swa`: a draft query can attend exactly a prompt's last `n_swa` positions
  (`GREEDY-PURITY.md` §53).  A draft with any full-attention layer keeps feeding every row.  The
  window test needs the per-layer pattern, which `llama_model_meta_val_str()` cannot return (it skips array
  values), so a new staging query `llama_model_n_layer_swa()` sits in `src/llama-ext.h` next to
  `llama_model_dflash_selector_top_k()` and upstream's `llama_model_n_swa()`.  `LLAMA_DFLASH_INGEST_TAIL=0`
  feeds every row.
  **The tail's rows must also be dropped when a partially reused prompt puts the window past them (r218, issue
  #272):** skipping the ingest is only exact while the draft's cache stays contiguous with the rows it does
  ingest, and a slot that keeps a prefix from an earlier task breaks that as soon as a turn adds more than
  `n_swa` new tokens - a strict (non-M-RoPE) draft then has its injection batch REJECTED
  (`inconsistent sequence positions`, `decode() failed: failed to process speculative batch`, HTTP 500), and an
  M-RoPE draft silently ingests a batch that attends to nothing.  `process()` now realigns the cache with
  `spec_draft_align_cache()` (block 02) before injecting: the stale prefix is dropped, which is exact (every row
  of it is older than the window of the prompt's end, and the batch that would have carried it is gone) and
  leaves the draft starting a fresh window at the first ingested row, exactly as for a first-ever prompt.  Gate:
  `scripts/gate-spec-reuse-window.sh` - a derived non-M-RoPE copy of a DFlash2 draft (the reporter's shape),
  three turns adding a full 5246-token prose chunk each, tail on vs `LLAMA_DFLASH_INGEST_TAIL=0`, on one model
  pair; pre-fix the strict arm answers turn 2 with a HTTP 500 (`X = 5241, Y = 8445`), and post-fix all 12
  requests answer with the tail and no-tail text byte-identical.
  Measured (3x gfx1201, `-sm tensor -mg 0`, 27B UD-Q4_K_XL + DFlash2-Q4_K_M, `-fa on -ctk/ctv q8_0`):
  prefill **+8-12 %** at 6K/26K/88K tokens (88.6K: 1271 -> 1395 t/s; no-draft 1415 t/s, so the draft's share
  of the prefill goes 10.2 % -> 1.4 %), 35B-A3B Q4_K_M + its DFlash2 **+14.6 %** at 6.1K (our A3B draft
  reports all six layers windowed, so this arm engages the tail rather than staying off); greedy text and
  draft counts byte-identical in every arm (1 and 2 slots, `-ub 512` and `-ub 2048`).  Record:
  `archive/work/dflash-ingest-tail/`.
* **Server prompt-cache residency** (r130, PR #210): with a unified KV cache and `--cache-idle-slots`
  (default on) every new task saved each idle slot to the prompt cache and cleared it, so two conversations
  taking turns on two slots copied their whole state out and back on every switch (27B: 1.6-2.7 s per switch
  at 110K in the report).  An idle slot now keeps its context; the KV-full path saves the least recently
  used idle slot to the cache before clearing it; a restore that fails for want of cells held by another
  idle slot moves idle slots out one at a time with the entry being restored held out of that eviction and
  retries; and the slot-selection save holds the entry the task is about to restore out of its own
  eviction (`server_prompt_cache::find()` split out of `load()`).  Buffers of restored/evicted states are
  reused for the next save, counted against `--cache-ram` with the cached states.
  `LLAMA_SERVER_LAZY_IDLE_SLOTS=0` / `LLAMA_SERVER_CACHE_REUSE=0` restore the eager behaviour.  The
  delivery's fix on top of the PR: `find()` skips an entry whose main state buffer was already consumed
  (a restore that failed on the draft buffer leaves one behind, and re-matching it compared against zero
  bytes and reported success).  `tools/server/tests/unit/test_kv_keep_only_active.py` is updated for the new
  default and covers both arms.  Measured on gfx1201: conversation switch at 11.5K tokens 0.5 -> 0.2-0.3 s
  (same text), the overflow case 8.3 s recompute -> 0.5 s restore with 4 tokens evaluated, 4-slot concurrent
  storm 13/13 requests green.  Record: `archive/work/server-prompt-cache-lazy/`.
* **Huge-page prompt-cache buffers** (r173, PR #248, overdoingism): a **new** prompt-cache state buffer of
  64 MiB or more (`server_prompt_cache::take()`) is reserved, its 2 MiB-aligned part is advised
  `MADV_HUGEPAGE`, and only then is it zero-filled, so a multi-GiB slot state is faulted in 2 MiB pages
  instead of 4 KiB ones (Linux; THP in `madvise` mode — `LLAMA_SERVER_CACHE_HUGEPAGE=0` restores 4 KiB
  pages; a recycled spare keeps its pages).  The zero fill, not the copy, is the dominant term of a
  whole-slot save on a 4 KiB-paged host: **3.47 GiB alloc+zero 470 -> 125 ms**, and the server's
  `prompt cache update took` for a 100K-token slot saving into a new 3.4 GiB buffer **828.1 -> 497.0 ms**
  (-40 %; the recycled-buffer case is unchanged at 292.6 -> 291.0, as is everything copied, so no text or
  logit can move).  **r342 (issue #348): the branch had been compiled out since r328.**  When `take()` moved
  to `tools/server/server-slot-sched.cpp` the re-base left `#include <sys/mman.h>` behind in
  `server-task.cpp`, and the guard was `#if defined(__linux__) && defined(MADV_HUGEPAGE)`, so an undefined
  macro removed the branch from every Linux build with no diagnostic -- the switch was documented and inert.
  The file now includes the header itself and the guard is the **OS** (`#if defined(__linux__)`), so a lost
  include is a compile error; `scripts/check-system-headers.py` (check 10 of `validate-set.sh`) is the
  instrument.  Re-measured on gfx1201, dense 4B at `-c 32768 -np 2` (a ~0.9 GiB slot state forced out by five
  ~11K-token prompts): `AnonHugePages` **1 142 784 kB** with the default and **0 kB** with
  `LLAMA_SERVER_CACHE_HUGEPAGE=0`, whole-slot saves **20.7/20.8/21.5 ms** against **54.2/52.8/49.7 ms**.  **The submission's other half is deliberately NOT taken**: taking the batched state
  path for states above `LLAMA_STATE_ASYNC_MAX_MIB` by *cutting* a piece at a byte offset.  A state piece
  is a window handed to the backend that owns the tensor — under `-sm tensor` that is the meta backend,
  which only serves a window aligned to the tensor's own layout, so a cut trips
  `GGML_ASSERT(size % chunk_size_full == 0)` (2-device tensor split, 27B, `-c 266240`, 250K-token slot:
  the save aborts, where `LLAMA_STATE_ASYNC_BANDS=0` completes with identical logits).  Any future banding
  must therefore be a run of **whole** pieces, an oversized piece taking a band of its own — the rule
  `llama_state_copy_staged()` already follows for the device-state class.  It is also not a win here: a
  whole-slot state's pieces are 1-27 MiB, so the per-tensor path already runs at 8-14 GiB/s and the batched
  path's extra host copy costs more than the syncs it removes (324 MiB state, 1 GPU: save 32.0 -> 51.9 ms,
  restore 23.1 -> 53.9 ms; 3.47 GiB: save 304 -> 278, restore 242 -> 281).  Record:
  `benchmarks/2026-10-29-prompt-cache-hugepage.md`, `archive/work/prompt-cache-save-bands/`.
* **Idle-slot parking** (r136, PR #225, `archive/work/server-park-idle-slots/`): #210's resident idle slots
  change a request's `n_kv` and cell indices, so a sequence that runs alone no longer sees the empty-cache
  attention layout and near-ties can flip (the reporter's 4/16 repeat test; our same-slot schedule measured
  13/32 against lazy-off).  `llama_memory_seq_park(mem, seq_id, park)` (`llama-ext.h`, implemented in
  `llama-kv-cache.cpp` + `llama-memory.cpp`) moves a sequence's cells to the top of a unified cache, below
  the previously parked sequences, with a device copy of the K/V rows and the cell state
  (`llama_kv_cells::mv`, including `seq_pos` and the extension); `seq_unpark` moves one back to the lowest
  free run and `park_compact` keeps the stack together.  New cells are only taken below the lowest parked
  cell (`find_slot`) and `get_n_kv()` stops there, so a running sequence attends over the same range at the
  same indices as with the idle slots saved and cleared.  `llama_memory_can_park()` requires one stream,
  cells no other cache shares, V not transposed and no sliding window.  The server parks idle slots at task
  start and unparks the processing ones (`LLAMA_SERVER_PARK_IDLE_SLOTS`, on unless `0`, with the lazy idle
  slots and `--kv-unified`); a cache that cannot park keeps #210 and logs once.  A slot whose cells are not
  one run of its own (shared through `seq_cp`, e.g. a cached prefix restore) is saved and cleared, which
  is the lazy-off output.  **The delivery fix on top of the PR:** with `--no-cache-idle-slots` it is left
  resident instead (there is no saved copy to restore, and that flag means the lazy slots stay resident).
  Measured (gfx1201, 27B UD-Q4_K_XL + DFlash2, 4 slots, `--kv-unified`, q8_0 KV, 16 prompts two rounds,
  `cache_prompt: false`): parking **16/16** and **32/32** equal to `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`, while
  `LLAMA_SERVER_PARK_IDLE_SLOTS=0` is 13/16 and 13/32.  `-fa off`, a sliding-window model and a cache that
  cannot park are text-identical with the switch on/off; hybrid attention/recurrent is 16/16 equal to
  lazy-off; 2 GPU `-sm tensor` works.  `GREEDY-PURITY.md` §57.  The reporter did not cover MoE with the
  expert cache, vision, more than 4 slots or Windows, and we did not re-measure the switch-time table.
* **A memory whose second cache mirrors the attention cells parks both or neither (r146, issue #227).**
  `llama_memory_hybrid_idx` (qwen4exp and glm5-next) carries the QSA indexer cache beside the attention
  cache **cell for cell** — cell `j` is one token in both — and r136's `llama_memory_attn_caches()` matched
  the memory through its `llama_memory_hybrid` base and parked **only** the attention half.  qwen4exp then
  aborted on its own guard (`qwen4exp.cpp` `the indexer cache must track the attention cache cell for cell`)
  the moment a second slot launched on a server with an idle slot parked (2x R9700, issue #227: a 9.9k
  prompt on slot 0, a short prompt on another slot; `-sm tensor` **and** `-sm layer`).  The memory now
  answers `llama_memory_can_park()` / `llama_memory_seq_park()` itself: `can_park()` requires both caches,
  and `seq_park()` moves the attention cache then the indexer (undoing the first if the second refuses),
  refusing up front — with a warning, which the server turns into its save-and-clear fallback — when the two
  no longer mirror each other (`attn_idx_in_step()`, compared over the stream's whole `seq_pos` sets, since
  `park_compact()` also moves the sequences parked beside this one).  A successful move stales the pool
  layout for every sequence and drops the derived indexer pool's watermarks: the layout caches each
  sequence's `(position, cell)` pairs, and the derived rows are indexed by the block ordinal of the cells
  in the **decode window**, which a park changes (`pool_invalidate_all()`), so both are recomputed on the
  next ubatch.  `llama_memory_attn_caches()` is unchanged for every other memory type; `llama_kv_cache_dsa`
  / `_iswa` derive from `llama_memory_i` directly, so their indexer was never half-parked (they report
  "parking not supported" and keep #210).  Measured (Flash-Next GSQ-RCO IQ3_XXS + MTP, 4 slots, 10.6k-token
  prompt, `-sm tensor` 3 GPU all-VRAM, `-sm layer` 3 GPU, and 2 GPU with `-ncmoe 44` in both split modes):
  park **==** `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`
  byte for byte on all four requests (A parked, B on the freed low cells, C unparking A, D with two slots
  parked), `LLAMA_SERVER_PARK_IDLE_SLOTS=0` differs on two of them, both caches log every move, no GPU
  fault.  Gate: `scripts/gate-park-idle-slots.sh` (it fails on the r145 build with exactly the reported
  assert).  `GREEDY-PURITY.md` §57.
* **The batched state save and restore** (r96, PR #189; restore r119, PR #209): `llama_io_write_host`
  queues its deferred reads as `ggml_backend_tensor_get_async` into one pinned staging buffer kept by the
  context, synchronizes each backend once, then copies to the caller's buffer.  A recurrent model's
  checkpoint is about 75 small ranges, and under `-sm tensor` each was one synchronous read per device, so
  a checkpoint paid about 150 device syncs before every prompt chunk of a follow-up turn (Flash-Next + MTP:
  -55 ms/-59 ms TTFT, isolated by the same-binary `LLAMA_STATE_ASYNC=0` arm).  The restore side writes the
  same pieces the same way: `llama_io_read_host` packs them into the same `state_stage`, queues each with
  `ggml_backend_tensor_set_async` on the backend that owns it, and synchronizes each backend once.
  `LLAMA_STATE_ASYNC_READ=0` keeps the per-tensor synchronous restore.  States above
  `LLAMA_STATE_ASYNC_MAX_MIB` and any state with a tensor no context backend owns keep the synchronous
  path in both directions.  The stage is one buffer per context, so saves and restores on one context must
  not run concurrently.  Measured on r118 (2 GPU `-sm tensor`, 1571-token checkpoint, q8_0 KV): 35B-A3B
  restore 49 -> 40 ms, Flash-Next GSQ 89 -> 75 ms, the DFlash2 draft arm 68 -> 58 ms; one GPU is about
  2 ms slower because the extra staging copy has no multi-device sync to save, which is accepted for the
  multi-device win.  The file also gains `#include <algorithm>` (the PR #189 patch as submitted does not
  compile without it).
* **The batched copy is pipelined** (r151, PR #233): the pieces are cut into up to
  `LLAMA_STATE_PIPE_GROUPS` (default **8**; `1` = the unpipelined copy) size-balanced groups, so the host
  memcpy into/out of the pinned stage overlaps the device copies of another group.  A restore packs a group
  and queues its async sets before packing the next (the groups own disjoint stage ranges, so a queued copy
  is never overwritten); a save records one event per `(backend, group)` after that group's copies are queued
  and copies the group out as soon as its event completes.  A backend with no events (the CPU backend) falls
  back to the single `llama_state_sync_all` path, which is also what `LLAMA_STATE_PIPE_GROUPS=1` selects.
  Measured (gfx1201, prompt-cache restore of a 5246-token hybrid state, medians of 5 cycles): Flash-Next GSQ
  + MTP head 2 GPU `-sm tensor -ncmoe 40` **134.5 -> 129.7 ms** (-3.6 %), 35B-A3B Q4_K_M 1 GPU
  **69.4 -> 67.4 ms** (-2.9 %, below the pre-r119 synchronous path's 71.3 ms), 35B-A3B 2 GPU tensor within
  noise; the server's own save+load trace moves 81.7 -> 78.4 ms and 44.9 -> 39.9 ms.  The restored greedy text
  is byte-identical to `LLAMA_STATE_ASYNC=0` in every cycle of every arm (the save side isolated by
  `LLAMA_STATE_ASYNC_READ=0`), with no GPU faults.  Gate: `scripts/gate-state-pipe.sh` (it is the only gate
  that reaches this code: the file-based slot save/restore goes through `llama_io_write_file` /
  `read_file`, which call `ggml_backend_tensor_get`/`set` per tensor and never touch the stage).
* **The host side of that copy is streamed on two threads** (r152, PR #235): each piece of a group is copied
  with non-temporal (SSE2) stores over 64-byte-aligned runs, split over `LLAMA_STATE_COPY_THREADS` (default
  **2**; `1` = one thread but still streamed, `0` = the pre-r152 plain `memcpy` per piece, the A/B arm)
  threads.  A plain store reads the destination line into the cache first (read-for-ownership) and a
  streaming store writes straight to memory: that is the whole win on a box whose L3 cannot hold the
  checkpoint (the submitter's 3900X + DDR4: 150 MiB 19.4 -> 11.8 ms on one thread) and about 0 on this box
  (9950X3D, 192 MiB of L3, a 164 MiB checkpoint mostly resident), where the **threads** are the win (164 MiB
  in a 35B-A3B checkpoint's real piece sizes: 6.4 ms plain, 6.4 streamed on one thread, 3.0 on two, 3.3-3.7 on
  three or four - two is the knee on a dual-channel DDR5 controller).  A worker never crosses a group
  boundary: a group's stage range may only be read after its event, so a worker in the next group would read
  a range whose device copy is still in flight (a torn state, not a crash).  States below 16 MiB keep the
  plain copy, pieces below 64 KiB are copied with `memcpy`, and the streaming store is x86-only
  (`__SSE2__` / `_M_X64`), so other targets gain only the threads; every streamed run ends with
  `_mm_sfence()` before its bytes reach the caller (save) or the device (restore).  Measured (gfx1201,
  prompt-cache restore of a 5246-token hybrid state): the copy itself -12 / -21 / -29 % for a 62.8 / 73.2 /
  165.3 MiB save and -26 / -30 % for the restore's pack (35B-A3B 2 GPU tensor `-ncmoe 10`), -21 / -22 / -29 %
  for a 112.6 / 126.6 / 250.9 MiB save (Flash-Next GSQ + MTP 2 GPU `-ncmoe 40`); the server's save+load trace
  39.9 -> 33.4 ms (35B-A3B 1 GPU), 44.2 -> 40.5 ms (2 GPU tensor) and 79.3 -> 74.9 ms (Flash-Next + MTP).
  `LLAMA_STATE_TIMING=1` logs the enqueue/copy split of each batched read and write.  Gate:
  `scripts/gate-state-pipe.sh`, whose `copy0` arm is the plain-`memcpy` A/B, gated byte-for-byte like every
  other arm.
* **The device-state path (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`) is staged, not bounced per piece** (r157, TODO #110).
  `llama_io_write_device`/`read_device` keep a sequence's memory in a *device* buffer (that is the whole point
  of the flag), and under a tensor split both ends are meta buffers, so every piece went through
  `ggml_backend_tensor_copy`'s fallback: a pageable `malloc` + a synchronous device read + a synchronous
  device write **per piece**.  The state path copies one piece per (layer, K/V) per cell range, so a
  1024-token 2-slot state is ~128 pieces (49 152 when two slots interleave their cells), and it measured
  **2.23 s to save / 2.28 s to restore** 213.6 MiB — **58x slower than the host path** it is supposed to
  beat (21.9/38.9 ms) and 700x slower than the same state on one GPU, where the copy is a real
  device-to-device `cpy_tensor` (3.0/3.2 ms).  `llama_state_copy_staged()` now copies a list of pieces in
  **bands** through the context's pinned `state_stage`: every piece of a band is queued with
  `ggml_backend_tensor_get_async` on the backend that owns it, each backend is synchronized once, then every
  piece is queued with `set_async` and synchronized once.  Two details decide the result: a piece is never
  cut (the meta backend serves a window only when it is aligned to the tensor's own layout, so a band is a
  run of whole pieces and a piece larger than the band gets a band of its own), and a piece is handed to the
  backend as **the tensor plus an offset**, never as a fresh `ggml_view_1d` of it (the view's inherited split
  state makes the reader splice it row by row: 4.5 ms for 2 MiB against 0.15 ms).  The arm is chosen per
  buffer type (the destination is a meta device), so a single device keeps its device-to-device copy
  untouched (3.02/3.22 ms before and after).  Measured: **14.7 ms / 17.2 ms** (150x), i.e. faster than the
  host path; the fragmented 49 152-piece shape 2.24 s -> 14.7 ms.  `LLAMA_STATE_STAGE_MIB` (default 64,
  `0` = the old path) sets the band; 8 MiB already reaches the plateau.  Oracle: `tests/test-llama-context`'s
  `cp_d`/`cp_d_s` (the restored KV blob is compared byte for byte) — nothing in the server or `llama-cli`
  uses this io class, which is why it went unnoticed.  `benchmarks/2026-10-27-state-device-path.md`.
* **The target's speculative checkpoint goes to device memory when it fits** (r184, PR #254,
  `archive/work/spec-ckpt-device/`).  On a recurrent or hybrid target the server saves a checkpoint of the
  target's recurrent state before a verify whose draft is longer than `n_rs_seq` and restores it when only part
  of the draft is accepted; with an n-gram drafter that is the long-draft steps of any copy-heavy request.  It
  went to host memory: 149.6 MiB of Qwen3.8-27B state, ~4 ms per save on this box and ~16 ms on a slower CPU.
  The server now passes `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` for it, so a save and a restore are device copies
  into one staging buffer per slot that the context keeps and reuses.  Decided once per slot at its first
  checkpoint and logged: device memory when the target is on exactly one GPU, its state is offloaded and that
  GPU has the state's size plus 512 MiB free (the staging buffer is allocated lazily, after an expert-cache
  arena or other caches took the GPU, and a failed allocation inside the io class aborts).  Otherwise host
  memory as before.  `LLAMA_SERVER_SPEC_CKPT_DEVICE=0` keeps host memory always.  Context checkpoints (the
  prompt cache) are not touched.  **The device arm is not a byte image**: `data_tgt` carries only the metadata
  (the io header, the cell ranges) while the payload lives in the context's per-seq staging buffer
  (`llama_context::mem_storage`), which the next save overwrites and the restore copies back into the live
  cells, so a save must be restored before the next save for the same sequence (the speculative path does
  exactly that: a draft round saves once and only ever restores that save, and the replay rounds save nothing)
  and one of these must never be written to anything persistent.  A host-flagged save (a context checkpoint)
  does not touch the stage, so those interleave freely.  Single GPU only, by design: under `-sm tensor` or a
  layer split the state is spread over the devices (and the r157 device io class would bounce through the host
  anyway), so the multi-GPU arms stay on the host path.  Measured 1 GPU (gfx1201, one binary, kill switch vs
  default, greedy, `ROCBLAS_USE_HIPBLASLT=0`): 27B UD-Q4_K_XL + DFlash2 + `ngram-mod` rewrite request **310.2
  -> 316.8 t/s (+2.1 %)**; 27B with `ngram-mod` alone **202.1 -> 205.4 (+1.6 %)**; 35B-A3B UD-Q4_K_M
  `-ncmoe 40` with the arena (850 MiB free) + DFlash2 **422.1 -> 440.4 (+4.3 %, 63 MiB state, +70 MiB VRAM)**;
  the zh-short-story and continuation requests **0 %** (they rarely take a checkpoint at all); 2 slots
  `--kv-unified` **+2.6 %**.  Text, drafted and accepted tokens identical in every arm; +150 MiB VRAM per used
  slot on the 27B (-150 MiB RSS).  **The submitter's +10.0 %/+15.8 % is host-CPU dependent, and so is this**:
  the win is exactly (host save cost) x (checkpoints taken), 47 saves in a 3039-token rewrite here at 4.5 ms
  each (the r96/r151/r152 state-copy folds already took the rest) against their 16 ms on a slower host.  Not in
  the `--fit` estimate (allocated lazily, at the first checkpoint).  Gate:
  `scripts/gate-spec-ckpt-device.sh` (text/draft identity across the arms, the kill switch, and the `-nkvo`
  fallback with its own reason - nothing else in the repo reaches this code);
  `benchmarks/2026-10-30-spec-ckpt-device.md`.
* **A restored context checkpoint is not saved again, and dropped checkpoints' buffers are recycled** (r155,
  PR #236, `archive/work/server-ckpt-reuse/`).  On a hybrid/recurrent (or SWA) model the memory cannot roll
  back, so the server saves a **context checkpoint** (`common_prompt_checkpoint`: the recurrent state plus the
  draft context's state and the drafter's stashed spec state) and a prompt that resumes from a cached prefix
  restores one.  It used to restore the checkpoint and then write the identical state straight back at the
  same position before its first batch (log: `superseding context checkpoint`), and again near the end of the
  prompt; each save allocated, zero-filled and faulted in a fresh host buffer of the recurrent state's size
  (150 MiB on 27B, 174 MiB with its DFlash2 draft).  A slot now remembers the `n_tokens` of the checkpoint its
  task restored; when a checkpoint lands at that same position nothing has been decoded since the restore, so
  that checkpoint already holds the current state - it is moved to the back of the list (exactly the ordering a
  re-save produces) and kept, with the spec state the restore re-applied, instead of being written again.  The
  buffers of erased, superseded and invalidated checkpoints are kept (4 in total, the largest kept) and an
  exact-size one is taken by the next checkpoint, so a save is only the copy.  `LLAMA_SERVER_CKPT_REUSE=0`
  restores the eager behaviour.  No arithmetic and no KV cell moves.  **The keep path only fires on a
  hybrid/recurrent target**: for a dense (or SWA) memory `seq_pos_min()` is the sequence's oldest cell, so a
  restore lands at `pos_max` = `n_tokens - 1` and the first checkpoint of the task is one token short of the
  restored one; a hybrid/recurrent memory reports `pos_min == pos_max` (its single recurrent cell carries the
  last position), which is what makes the re-save land at the same `n_tokens`.
  **The delivery's hardening on top of the PR:** `n_tokens_ckpt_restored` is also cleared in
  `server_slot::reset()` (so the invariant does not depend on every task entering the `SLOT_STATE_STARTED`
  branch), and the keep path refuses a checkpoint whose `data_tgt` is empty (`load_tgt` is a no-op for such a
  checkpoint, so it can never stand in for the live state).
  Measured (gfx1201, every arm's greedy text byte-identical between the switch's two settings): prompt time of a
  request that resumes from a checkpoint - 4B 1 GPU 45.1 -> 31.4 / 40.0 -> 28.7 / 46.4 -> 32.4 ms, the same at
  2 slots `--kv-unified` with idle-slot parking 43.4/42.2/44.6/42.2/43.9 -> 29.3/28.7/28.3/27.3/27.7 ms, 27B +
  DFlash2 2 GPU 197.1 -> 163.2 / 186.9 -> 161.9 / 144.1 -> 112.0 / 187.6 -> 126.7 ms and 3 GPU `-sm tensor`
  407.9 -> 373.6 / 291.2 -> 236.2 / 182.4 -> 142.0 / 251.7 -> 150.6 ms; the log reads `superseding` 3 times off
  against `keeping` 3 times on and creates 9 checkpoints off against 6 on; RSS +0.15 GiB (4B) / +0.45 GiB (27B)
  for the spares.  Text also unchanged across a slot save/restore endpoint round trip, which the PR lists as
  uncovered.  Gate: `scripts/gate-ckpt-reuse.sh` (it is the only gate that reaches the keep path: no other
  gate restores a context checkpoint, and the property it protects - a wrong `n_tokens_ckpt_restored` keeping a
  state the live context does not match - is a wrong answer on the *next* resume, not a crash).
* **Build time**: one FA template instantiation TU per `(ncols1, ncols2, head size)` instead of per
  `(ncols1, ncols2)` — same instantiations, grouped so the backend build is no longer one-file-bound.
* **The expected `--fit` probe failure logs as a warning** (r101, campaign 0012): `--fit` builds the extra
  (draft) model's context before the target context exists, so an arch that needs `ctx_other` fails there
  by design and fit falls back to the derived reserve.  `E llama_init_from_model: failed to initialize the
  context: … requires ctx_other to be set` is now a **W**; any other init failure stays an **E**.
* **The draft-context creation is gated on an enabled type that uses it** (r101, campaign 0011, the
  `common/speculative.cpp` half — see block 09 for the predicate in `common/`): with `--spec-type none`
  the extra model is neither loaded nor given a context, so the gemma4 drafter's warm-up decode no longer
  aborts on the missing state embedding.
* **`--host-experts pool` drops the full pinned master** (r111, TODO #55; this block, not 09/10 — see
  "A block owns its code" below).  The host expert tensors are placed in the read-only **model mapping**
  through a new per-device host buffer type `ROCm_HostMap` (`ggml_backend_dev_moe_host_master_buft` +
  `ggml_backend_host_buffer_from_ptr`), which still carries its device so the scheduler keeps the
  `MUL_MAT_ID` on the owning GPU, and **every** host read of a pooled table is staged through pinned
  memory: the bounded host pool (`pool_fill_slot_locked`: a `memcpy` out of the page cache, or a `pread`
  with `MOE_HOST_POOL_DIO=1`), a per-table pinned **bounce ring** when the pool declines (`expert_host_src`
  / `expert_src_done`, grown on demand, never reused until its event drains), and `moe_cache_upload_pageable`
  for the scheduler's used-expert copies (`set_tensor_async` / `stage_upload` / `stage_gather`).  A pageable
  `cudaMemcpyAsync` is never used for a pooled master: ROCm stages a pageable upload through a shared
  internal bounce and back-to-back copies tear (that is what made the first cut nondeterministic).  Staging
  serves the pre-sizing prefill too (`moe_cache_stage_table` no longer needs a built arena), it bypasses the
  pool (a whole-table staging reads every expert anyway, and the misses were evicting the decode band), and
  the cold-UVA serve / device gather stand down for a pageable master (issue #116).  Measured: `RssShmem`
  **18.6 → 6.8 GiB** on 35B-A3B `-ncmoe 40` (FRAC 25; the rest is reclaimable page cache), 40.8 → 11.2 GiB
  on the 100 GB Flash-Next; **a 12 GiB / 8 GiB cgroup OOM-kills the `pinned` arm and runs this one at
  ~93 t/s**; text identical to `pinned` on 1/2/3-GPU tensor, gemma4 (fused tables), Flash-Next and MTP;
  prefill-logit KLD -0.000000 / same-top-p 100.000 %; `MUL_MAT_ID` 947/947; decode parity everywhere, prefill
  -1..-6 % (one extra host memcpy per staged byte; a single-ubatch `pp512` on the 2-GPU tensor config -34 %).
  Three pre-existing pool bugs were fixed with it: the `pool_dio_read` shared static bounce raced by the
  background worker (now `thread_local`), `g_host_pools` destroyed under the detached worker at exit (now
  leaked, like the worker's mutex/cv/queue), and an AUTO budget that was both a 3x running sum and
  registration-order dependent (now the per-device max and a per-tensor share).  `MOE_HOST_POOL_VERIFY` and
  `LLAMA_HOST_MASTER_PINNED` are the new diagnostic / A/B knobs.  **r112** then tuned the defaults for the
  case the mode exists for (a set that does not fit in RAM): `MOE_HOST_POOL_FRAC` **25 → 80 %** and
  `MOE_HOST_POOL_DIO` **0 → 1** (O_DIRECT fills, no page-cache copy competing for RAM).  Measured on the
  field case (gfx1100, 30 GiB RAM, 35B-A3B Q8_0, `-ncmoe 40` = 31.9 GiB of host experts, 2000-token runs):
  **78.3 t/s decode / 0.3 GiB swap / 26.0 GiB pinned**, versus 48.6 t/s for the r111 defaults and 2-3 t/s
  (16 GiB of swap) for `pinned`.  80 % is the knee (90 % → 71.8 t/s *and* swapping).  The fill mode is no
  longer a fixed `DIO=1`: r114 decides it per box (see below).
* **The host pool is a LAYOUT, not a churning cache (r113, TODO #87).**  Two changes to POOL mode, both in
  `moe-expert-cache.cu`:
  1. **Content: the pool holds the arena's complement, ranked by the persisted heat prior**
     (`pool_rank_experts_locked` / `pool_rerank_from_heat_locked`).  It is laid out in bulk at sizing
     (after `apply_heat_seed_locked`/`apply_prefill_seed_locked`) and again at the first decode-band pass,
     replacing the old flat prompt-tally re-rank (which ranked by prefill routing — nearly uniform, because
     a prefill routes every expert).  Measured offline on a real 10.5K-prompt trace with the model's own
     `.moe-heatmap` (`scripts/moe-trace-replay.py --pool-frac`, new two-tier model), arena 369/pool 409
     slots per table: expert-id pool content = 3571 MiB of L3 reads over 451 decode tokens, heat-ranked
     complement = **237 MiB**; every eviction/hand-over policy measured within 0–246 MiB of that.
  2. **The demand path never evicts and never copies the arena victim into the pool.**  A resident expert
     is the source, a miss takes an EMPTY slot (`pool_peek_locked` / `pool_fill_empty_locked`), otherwise
     the per-table pinned bounce serves it.  The whole-table prefill staging (`moe_cache_stage_table`) now
     reads the pool too — it used to bypass it and re-read the entire host expert set from the file on
     every ubatch — and it fills empty slots, so a later ubatch finds them.  The background
     eviction-prefetch worker and its `MOE_HOST_POOL_BGFETCH` knob are gone with the eviction they served;
     `MOE_HOST_POOL_RAM_PCT` (default 80) caps the whole pinned pool at that % of `MemAvailable`.
     Measured on the gfx1201 field config (IQ4_NL Flash-Next, 2 GPU tensor, `-ncmoe 48`, MTP n7, 70K
     prompt, 128-token decode): pool hit **0.7999 → 0.9183**, evictions **4600 → 0**; 581→733 t/s prefill
     and 30.6→53.7 t/s decode at `DIO=0`, and a prefill that could not finish in 27 min (39 t/s) → 287 t/s
     at `DIO=1` (decode 23.1), against `pinned` 836 / 57.5.  Greedy text byte-identical old vs new.
     The measured-and-dropped candidates (a bounce-staged swap with the incoming's slot: 2x decode cost for
     0 MiB of L3; write-over-the-weakest-candidate: 105 MiB for 1 copy/eviction) are recorded in
     `archive/work/host-pool-layout/`.
* **POOL mode's fill mode is chosen per box, and its prefill staging is one launch (r114, TODO #87).**  The
  two remaining `#87` items, both in `moe-expert-cache.cu`:
  1. **`MOE_HOST_POOL_DIO` defaults to `auto`**: decided once, at the first pool build, from `MemAvailable`
     vs the host expert set — buffered (page cache as L3) when `planned pool + the whole set` fits in
     `MemAvailable`, O_DIRECT when it does not (`pool_decide_dio_locked`; `0`/`1` still force either arm).
     This closes the r113 "inverted optimum": the right arm was a hand-set guess that had to be
     re-measured on every box, and the shipped `DIO=1` cost a RAM-rich box 287/23.1 t/s (prefill/decode)
     against 733/53.7 at `DIO=0`.
  2. **The pool-backed prefill staging fills both tiers with ONE kernel launch.**  `moe_cache_stage_kernel`
     gained a pool source: its per-expert snapshot now encodes `>= 0` = arena slot, `<= -2` = pool slot
     `-v-2`, `-1` = in neither tier (the host already copied those, since each one is a separate read from
     the mapping/disk), so the ~200 `cudaMemcpyAsync` per table per ubatch that used to stage the
     tier-resident experts are one launch.  That per-copy issue cost was the rest of the gap to the
     pinned-master path, which has always staged with a single launch.
     Measured, 2x R9700 / 35B-A3B Q4_K_M `-ncmoe 40 --host-experts pool`, 70K prompt, `-ub 2048`: prefill
     **2103 t/s** vs **1564** with `MOE_HOST_POOL_STAGE_BATCH=0` (+34 %), decode 46.4 vs 46.2, against
     `pinned` 2099/49.3; `DIO=1` forced 2088/**22.7**.  Greedy text is byte-identical across every arm
     (`pinned`/pool/`DIO` 0 and 1/staging on and off) and `MOE_HOST_POOL_VERIFY=1` is clean.
  3. **Long-session adaptation: measured and deliberately not implemented.**  On a long, topic-shifting
     trace (a 1024-token code decode followed by a different-topic decode, through the two-tier model) the
     ceiling for *any* adaptation is the oracle layout: **7.45 MiB/token** of L3 reads vs **8.05** for a
     layout built from the previous topic and **7.55** for one built from the new topic — i.e. ~6 % of the
     L3 traffic per shift.  Every policy that adapts by churning costs several times that
     (`pool-retire` 24.6 MiB/token; re-admitting the arena victim into the pool trades 32.8 GiB of copies
     for 8.7 GiB of L3, the 2x-decode result r113 already dropped).  The one candidate left is a periodic
     bulk re-rank of the existing layout, bounded by that ~6 %.  Record:
     `archive/work/host-pool-swap-and-prefill/`.

* **The heat prior is split by band, and the arena seed ranks by the decode one (r114, TODO #88).**  `t.heat`
  is one counter fed by both bands (`moe_cache_heat_observe` for the prefill, `moe_cache_update_host` for
  the decode) and its consumers want opposite things: the **arena** serves the decode/verify band, while the
  **host pool** stages whole tables for a prefill.  A prefill ubatch routes ~`n_tok` experts, so on a
  long prompt the prefill outweighed the decode **41x** and the arena's seed was ranked by a nearly uniform
  distribution — the prior's top-112/table covered 80.3 % of the decode mass where its decode component
  covers **95.3 %** (the oracle's).  So: a second counter (`heat_dec`, fed by the decode host tally and by
  the *sampled identity* decode device tally through its own mirror `heat_dec_dev`), `heat_rank_vec()`
  for every HEAT-DRIVEN ARENA decision (the seed and the heat-ordered layer placement), and the combined
  vector kept for the pool's bulk layout and its `prefill_count` fallback.  The sidecar is **MHT2**
  (`all` then `dec` per table); **MHT1 still loads** with `dec = all`, i.e. the pre-r114 behaviour, so no
  map is invalidated.  Measured with the SAME map in both arms (35B-A3B Q4_K_M, 2 GPU tensor, `-ncmoe 40`,
  `MOE_EXPERT_CACHE_MIB=4096` = 43.8 % residency): `h` 0.8747 → **0.8862** (284-token prompt) and
  0.8698 → **0.8948** (5256-token prompt), evictions 18798 → 12402 on the long one; offline (decode band)
  0.9047 → **0.9400** and 0.8347 → **0.9397**.  Greedy text byte-identical (the prior only chooses which
  byte-identical copy is resident) and `gate-prefill-logits.sh` KLD 0.000000 / 100.000 %.

* **The expert cache's tables must not outlive the model that registered them (r143).**  `g_tables` is
  process-global state keyed by host-master pointers the MODEL owns, and nothing told it when a model went
  away: `llama_model_free` freed the host masters, and the deferred arena sizing (`alloc_all_locked`, which
  fills **every** registered table from its master) then read a freed pointer -- a host memcpy **SIGSEGV in
  `fill_slot_from_host`** from a table whose model no longer existed.  Reproduced on Flash-Next
  GSQ-IQ3_XXS, 2 GPU `-sm layer -ts 59,41 -ncmoe 24`: llama-bench runs one test per `-ts` value and frees the
  model between them, so the second test's first band pass died filling the first model's tables (gdb: a
  `memmove` faulting on a source address that is in **no** `/proc/self/maps` VMA).  `--host-experts pool`
  crashed the same way -- its master is the read-only model mapping, so a host-buffer-free hook could not
  have covered it.  `llama_model_free` now calls `llama_model_moe_cache_forget()` -> the new device iface
  entry `moe_cache_forget` -> `moe_cache_forget_all(device)`, which drops that device's tables (freeing each
  one's arena slot range, remap staging, heat mirror, bounce ring and **host pool**), re-points every id map
  so a reused `ggml_tensor*` registers a fresh table instead of inheriting a dead model's geometry, forgets
  the per-model preflight accounting (`g_preflight_device_bytes`/`_seen`, the unregisterable set, the
  latched floor) and un-sizes the cache.  Un-sizing is half the fix: a second model used to inherit
  `g_sized` and therefore stayed **uncached for its whole run**.  Single-model runs are unchanged (the
  teardown only adds the drop log lines) -- it is a lifecycle rule, not a policy.

* **The host pool's file I/O goes through five portability helpers, and a new call site must too (issue
  #231).**  The bounded host pool is a POSIX feature; every file call goes through `pool_open_file`,
  `pool_fd_align`, `pool_pread`, `pool_aligned_alloc` and (r147) `pool_close_file`, whose `_WIN32` versions
  are no-ops -- the pool never opens a file on Windows, marks itself failed, and a miss is served from the
  pinned master exactly as if it were disabled.  r143's teardown called `close()` directly in
  `pool_free_locked` and in `moe_cache_forget_all`'s table drop, which is a hard compile error with HIP on
  Windows (`close` undeclared; `<unistd.h>` is included only under `#if !defined(_WIN32)`), and r131 and
  earlier did not have them.  Behaviour on Linux is unchanged (`pool_close_file` is `close`).  No gate on
  this box can compile it -- there is no Windows runner -- so `scripts/check-windows-portability.sh` lints
  for it (tier-1 CI, via `validate-set.sh`): a new host-side file call in a file the delivery adds is
  either guarded on `_WIN32` or gets a sixth helper beside these five.

* **The host pool's available-RAM figure on Windows is `GlobalMemoryStatusEx` (r209, PR #269).**  The
  zero-copy lookups (`pool_available_ram_bytes`) and the windowed KV spill ceiling
  (`ggml_cuda_kv_available_ram_bytes`, block 14) read `MemAvailable` from `/proc/meminfo` and returned
  `-1` off Linux, so on Windows the pool always took the box for **memory-tight**: `MOE_HOST_POOL_DIO`
  resolved to `O_DIRECT` ("no MemAvailable") and neither `MOE_HOST_POOL_RAM_PCT` nor
  `LLAMA_KV_SPILL_RAM_PCT` applied a ceiling.  Windows now returns `ullAvailPhys` (free plus standby, the
  `MemAvailable` counterpart), so the existing policy decides from a real figure and `MOE_HOST_POOL_DIO`
  can resolve to `buffered`; forcing either fill mode still works.  Reporter's log lines (92 GiB box,
  `MOE_HOST_POOL_FRAC` 80 vs 50) land on the two arms the rule predicts.

**Knobs.**  `LLAMA_OUTPUT_PINNED`, `MTP_DRAFT_N_UBATCH`, `LLAMA_DFLASH_DEV`, `GGML_LF_FAST_TOPK`
(and, r361, `GGML_LF_FAST_TOPK_CENSUS` / `GGML_LF_FAST_TOPK_SELFCHECK`),
`LLAMA_DFLASH_INGEST_TAIL` (r130), `LLAMA_STATE_GET_MERGE_GAP`, `LLAMA_STATE_ASYNC`, `LLAMA_STATE_ASYNC_MAX_MIB`,
`LLAMA_STATE_ASYNC_READ`, `LLAMA_STATE_PIPE_GROUPS` (r151), `LLAMA_STATE_COPY_THREADS` and
`LLAMA_STATE_TIMING` (r152), `LLAMA_STATE_STAGE_MIB` (r157),
`GGML_CPU_MOE_OFFLOAD_THREADS`, `GGML_CUDA_SLAB_RING_MIB`, and (r111+, POOL mode) `MOE_HOST_POOL_MIB` /
`MOE_HOST_POOL_FRAC` / `MOE_HOST_POOL_DIO` / `MOE_HOST_POOL_VERIFY` / `LLAMA_HOST_MASTER_PINNED`
(r219) `MOE_HOST_POOL_DIO_FAULT` / `MOE_HOST_POOL_FILL_FAULT` (diagnostics: the
platform-without-a-disk-tier arm -- now portable, Windows has a real tier since r227 -- and the
forced-fill-failure arm of `gate-host-pool.sh`), plus
(r113) `MOE_HOST_POOL_RAM_PCT` (default **85** since r114), (r114) `MOE_HOST_POOL_STAGE_BATCH` and
(r130, server) `LLAMA_SERVER_LAZY_IDLE_SLOTS` / `LLAMA_SERVER_CACHE_REUSE`, (r155, server)
`LLAMA_SERVER_CKPT_REUSE`;
the heat prior's MHT2 sidecar is not a knob (an `MHT1` file is read as `dec = all`).
`MOE_HOST_POOL_BGFETCH` was removed in r113.

**Notes.**  A backend-iface entry is a compile-time contract: adding one to the struct means adding it to
**every** backend's initializer, or the build breaks for that backend.  Keep the difference documented when
a hook is CUDA-only (the non-CUDA entries stay NULL and the feature is simply inactive).

* **The pool's disk tier is best-effort, and a failed fill is rolled back (r219, issue #274).**  Two defects,
  one report (Windows, `--load-mode mmap -ncmoe 47 --host-experts pool`, a host expert set larger than RAM):
  (a) `pool_file_io_available()` is a compile-time stub on Windows (`pool_open_file` -> -1), so a requested
  `MOE_HOST_POOL_DIO=1` failed **every** pool fill, which marked **every pool failed** (`table_pool_locked()`
  -> null, so the pool "never appeared"), and the bounce fallback asked for the same missing tier and returned
  false -- the reporter's `no pinned host source ... (pool and bounce both unavailable)`.  Fixed: the disk tier
  only decides whether the page cache is populated, `pool_fill_slot_locked`/`expert_host_src` fall back to the
  model mapping, and `pool_dio_effective()` refuses a disk tier the platform does not have with one WARN.
  (b) `access_locked()` registered the slot as **resident** before the copy, so a fill that failed served stale
  arena bytes (`async fill failed ...: no error` -- `cudaGetLastError()` is empty for a host-side failure) --
  20 t/s prefill and a one-token answer.  Fixed: the admission rolls back, `t.fill_failed` stands the table
  down wholesale (`moe_cache_update_host` / `moe_cache_get_table`, the same policy as `alloc_failed`), and the
  exit census reports `FAILED fills: N`.  The tier census (`report_host_expert_placement`) is **WARN** and
  carries the pool-source count: at the default verbosity INFO does not exist, so the reporter saw every
  failure and none of the decisions.  The whole thing is gated by `scripts/gate-host-pool.sh`, whose
  `MOE_HOST_POOL_DIO_FAULT` / `MOE_HOST_POOL_FILL_FAULT` arms reproduce the Windows shape and a hard source
  failure on Linux (the only way to reach them from this box).  Measured: 7281 pre-fix `async fill failed`
  lines and garbled text against 0 and byte-identical text post-fix.

* **A call that fails a fill must DECLINE, and the pinned tier latches off on a refused allocation (r223,
  issue #274 follow-up).**  (a) @briansp2020: when fills start failing after earlier ones succeeded, the call
  that fails can still take its op over.  `access_locked` rolls the failed admission back and sets
  `t.fill_failed`, pass 2 then finds a valid cold/pool id for that expert (a pool HIT is rolled back the same
  way but is still resident in the pool), `all` stays true, and `moe_cache_update_host` returns TRUE -- so the
  scheduler skips its `input_cpy` copy, while `moe_cache_get_table`, which the consuming op calls a few lines
  later, sees the same `fill_failed` and returns false.  The op then reads an `input_cpy` nobody filled
  (the reporter's `This!!!!!!` reply, and a pool-heavy 5 t/s run).  The hook now re-checks `t.fill_failed`
  right after pass 1, before anything is remapped, and `devremap_ok_locked` refuses a failed table too.
  (b) @DanoPTT: a fill failure named a synthesized `cudaErrorInvalidDeviceFunction` (`invalid device function`)
  although the cause was a host-side refusal -- the sentinel is now named `k_no_host_source`, never printed via
  `cudaGetErrorString`, and each failure reports its real reason ("no pinned host source (<why>)").  A refused
  bounce-ring `cudaHostAlloc` now logs once with the driver's error string and **latches the pinned tier off**
  for the rest of the run: on Windows a `hipHostMalloc` refusal surfaces as `hipErrorLaunchFailure`, which
  latches process-wide (ROCM-33542 / rocm-systems#14578), so retrying it turns one refusal into a cascade.
  (c) The window's pinned ceiling is NOT `MemAvailable` (WDDM charges pinned pages against the adapter's
  shared segment once per visible adapter: ~`(RAM/2)/GPUs`, ROCm/TheRock#9339), which is why a 26.6 GiB pool
  plan on a 47 GiB box was refused at the tail.  A ceiling derived from that model was **deliberately not
  shipped** (a heuristic cannot be measured here and would cap a healthy box); the guards are the latch above
  and the exit census, and the real figure to query is the aperture segment's `CommitLimit`.  Gated by
  `gate-host-pool.sh`'s new `late` arm and its `takeover=0` check (pre-fix: `takeover=128/129`, `get_ok=0`;
  post-fix: `0`), 23/23.

* **A real pool disk tier on Windows, the census at the model teardown, and the pinned ceiling reported not
  guessed (r227, issue #274 follow-up).**  Four changes, all in block 12:
  (a) `pool_open_file`/`pool_fd_align`/`pool_pread`/`pool_aligned_alloc`/`pool_close_file` now have a
  **Windows** implementation (`CreateFileA` + positional `ReadFile` + `_aligned_malloc`, `FILE_FLAG_NO_BUFFERING`
  for the DIO mode, `FILE_FLAG_OVERLAPPED` always) instead of a stub returning -1, and `pool_fd_t` is
  pointer-sized because a HANDLE does not fit in an `int` on Win64.  In the **memory-tight band**
  (`pool + host expert set > MemAvailable`) Windows now takes the direct tier even under `--load-mode mmap`:
  there a mapped fill is a demand fault per page (the reporter measured ~250 MiB/s, ~65 k pages-input/s and
  the GPU at ~2 % through a 4,180-token prefill, with the whole set re-faulted per pass).  `MOE_HOST_POOL_DIO=0`
  forces the page cache back, and this is the one claim in the change that is **not measured on this box**.
  (b) A refused pool `cudaHostAlloc` is no longer silent (it printed nothing, which is the "the pool never
  appeared" shape): it reports the real `cudaGetErrorString` and the size once, and on Windows it latches the
  pinned tier off instead of asking another 140 tables for memory the driver has already refused.
  (c) The exit census is printed from the **first `moe_cache_forget_all`**, before anything is un-sized, and
  exactly once.  `moe_cache_report` is an `atexit` hook inside ggml-hip.dll, so on Windows it runs after `main`
  has returned and llama-server's async log is gone -- the reporter's clean Ctrl+C showed every teardown line
  except the census.  (This also fixed a latent ordering bug: the heat delta was folded into the persisted
  prior before the report, so the "this session" coverage line read `0.00 %`.)
  (d) The pinned tier's realized bytes are in the census, and on Windows so are the adapter's aperture
  `CommitLimit`/`BytesResident` (all processes), from the same `D3DKMTQueryStatistics` call the WDDM
  free-memory path uses.  The `(RAM/2)/visible GPUs` model is **refuted as a predictor** by the reporter's
  9.32-9.35 GiB on both a 47 and a 64 GiB box, so no ceiling is derived from it; the numbers are there for the
  model to be replaced by a measurement.  `gate-host-pool.sh` gained an arm asserting the census prints once
  and before the teardown line (31/31).

**r267 amendment to block 12 -- the node budget pays for the KV rotation, and a graph over it is refused by
name (GitHub issue #302).**  `graph_max_nodes()` sizes the scheduler's hash table AND its node/leaf id arrays, and
both are indexed over nodes **and** leafs, but its default branch (`max(1024, 8 * n_tensors)`) is a per-tensor
heuristic.  Upstream **#31073** (between r235's base `6050b467c` and r244's `a691b2345`) made the KV Hadamard
rotation constants **per layer on the device** (one shared host tensor per graph before), so every layer of a
**quantized** K/V cache now adds 2 graph leafs plus the 12 nodes of its four `llama_mul_mat_hadamard` chains
(cont/reshape + mul_mat + reshape, twice per rotated tensor: rows into the cache, attention result out).
phi-4 (`phi3`, 40 layers, 243 tensors, `q8_0`/`q8_0`, `-fa on`) therefore builds a 2064-entry graph (1649 nodes +
415 leafs) against a 1944-entry budget, and the delivery reached the overflow in `ggml_backend_sched_split_graph`
through the derived-kq-mask **probe** (64 tokens; the `split_only` path has no size assert, so it is a bare
`GGML_ABORT("visited all hash table entries")` at `ggml-impl.h:337`).  **Upstream mainline `a691b2345` aborts on
the same model, with the same bare message** -- in its own `kv_rows` probe (1 token, `split_only`, 1649 nodes + 413
leafs against the same 2053-entry table; the `split_only` path bypasses the reserve/alloc size asserts, so there is
never an assert to read) -- so this is upstream's regression, not a delivery one; the delivery's job was to stop
crashing opaquely first.  The budget now
asks the memory module: `llama_memory_i::graph_extra_entries()` returns **7 entries per rotated tensor per layer**
(6 nodes + 1 leaf), counted from the rotation tensors the cache really created (so the ctor's predicate -- quantized
type, head dim % 64, `LLAMA_ATTN_ROT_DISABLE` -- is not duplicated), and `llama_kv_cache_iswa` /
`llama_memory_hybrid` / `llama_memory_hybrid_iswa` sum their attention caches.  phi-4 goes 1944 -> **2504**
(hash table 2053 -> 4099), gemma-4-12B (iSWA, two sub-caches) 6016.  Two failure paths no longer abort:
`graph_reserve()` refuses a graph that does not fit and names both numbers, and `resolve_fused_ops()` treats an
unreservable probe graph as "cannot verify -> disable" instead of throwing.  Numerics-neutral: phi-4 f16
`a1b7eb2ee7a6`, Qwen3.5-4B `1c5d32ac537d`, Qwen3.8-27B `d45e2221805a`, gemma-4-12B `cd85935d5fee` are all
byte-identical to r266, phi-4 `q8_0` now loads and reads the same `a1b7eb2ee7a6`, and the prefill-logit gate reads
**0.000000 / 100.000 %** on both the f16 and the `--kv q8_0` base (`WORKLOG.md` 261112.003).  The gate is
`scripts/gate-node-budget.sh` (four seeded arms on phi-4: q8_0 at `-ub 2048` and `-ub 512`, f16, and q8_0 with
`LLAMA_ATTN_ROT_DISABLE=1`, plus the "no refusal" line), negative-tested against the unpatched `a691b2345` build.

---

## Facts that span blocks

* **The band rule.**  Decode and every speculative verify width must take the same kernels, chosen from the
  `n_tokens` band and `n_kv` — never from the exact width.  Blocks 00/03/05/06/08/10 each contribute a piece
  of it; `GREEDY-PURITY.md` is the rulebook.
* **A block owns its code.**  A fix goes into the block whose surface it changes (even an early block); the
  per-block build gate (`scripts/gate-per-block-build.sh`) exists because appending fixes to the last block
  once broke blocks 06-14 silently.  **Four exceptions are deliberate and documented**: r106's
  `GGML_OP_ALL_GATHER` collective and the slab narrow-2 fix both landed in **block 12** rather than blocks
  09/10, because `ggml-cuda-slab.cu` does not exist before block 10 and re-cutting blocks 09/10's history for
  an additive, last-block-applied change would have rebuilt the whole chain for no delivery difference
  (blocks 00-10 are byte-identical to r105; only what is now block 12 changed — it was block 11 at r106);
  **r111's host-expert master drop** landed in block 12 rather than 09 for the same reason plus one of
  its own: its code depends on block 11's fused/`-sm tensor` slice geometry (`table_t::n_slices`), so a
  block-09 fold would have needed a second, pre-fused version of the pool path that block 11 then had to
  re-amend (blocks 00-11 are byte-identical to r110); and **r114's band-split heat prior** (a block-09
  surface) landed in block 12 because blocks 12's r111/r113 amendments already rewrote the same functions
  (`apply_heat_seed_locked`, the pool ranking) — a block-09 edit would have to be replayed through that
  rewrite, and the block-12 delta is where the reviewers' diff already is.
* **The Meta backend's only cross-device primitive was a sum-reduce (`PARTIAL`)** until r106 added
  `GGML_OP_ALL_GATHER` (block 12): the result is `MIRRORED`, it is its own subgraph boundary, it is dropped
  from every per-device child graph, and the collective copies each device's slice into every device's copy
  **one row (of every dim above the split axis) at a time** — the slice is contiguous in its own copy but
  strided in the full tensor, and the destination offsets are the canonical cumulative extents from
  `ggml_backend_meta_get_tensor_impl` (device order = tensor order; `rotation` only rotates which fraction a
  device gets).  Only a plain axis-0 split is implemented; anything else aborts by design.
* **Cross-backend consistency.**  The set is AMD-targeted but generic code: a new predicate, KV type or
  iface entry must stay consistent on every backend (an inconsistent set is a crash on whichever backend
  reaches it).  Behaviour/perf on non-AMD is out of scope — see AGENTS.md.
* **RDNA4 is the reference arch.**  The WMMA FA path, the chunked-GDN kernel and the VDR work were built
  and validated there first; RDNA3.0/3.5 get back-ports (their own kernel files, tuned head caps, their own
  `mmvq` parameter table) and RDNA2 is best-effort.
* **The arch gate is runtime** everywhere in the set, so one multi-arch binary picks the right path.
* **`ggml-cuda.cu` is shared by blocks 00/07/08/09/10/11** and is the usual re-base conflict site; the
  `template-instances/*.cu` files are block 05's and are generated (`generate_cu_files.py`).  A new FA
  kernel variant also goes into its own generated instance file, never implicitly into the dispatch TU:
  `nm -C` shows the kernel `W` in the instance TU and `U` in the `...-case-...` TU that selects it (the
  r98 q8_0 fetch-ahead variant is `fattn-mma-f16-band-fetch-ahead-ncols1_{4,8}-ncols2_8-dkq256-dv256.cu`).
  Give it its own TU whenever the two arms would otherwise change each other's compiled code.
* **A knob's `getenv` call site may land in a later block than the feature it controls** (the series is
  linear and `ggml-cuda.cu` accumulates): `ENVIRONMENT.md` is authoritative for what a variable does and
  its default, and `git grep` on the applied branch for its call sites.  A block's "knobs" list here is the
  set its own hunks read/write, not a claim of exclusive ownership.


### r207 (2026-11-03) -- the host-pool-speed campaign folded in

`archive/work/host-pool-speed/` was promoted here rather than as a new block (it is this block's pool code), and the campaign then retired there once its successor obsoleted the rest.
Everything below is `--host-experts pool` only; the default `pinned` mode is byte-for-byte unchanged.  The measured
record is `archive/work/host-pool-speed/README.md` §18 and `WORKLOG.md` 261103.009-012.

* **A POOL-backed table is served by the device gather in the prefill band by default.**  Its whole-table staging
  is the slow path at every width (the source is the pageable model mapping plus the pool's host alias, degrading
  as coverage rises): 122B-A10B, `-ncmoe 48`, 5258-token prompt, `-ub 2048`, three R9700s — pool FRAC 95 prefill
  **1507.7-1631.3 t/s** with the gather against `pinned`'s 634-638, and **16.9** with the gather off; decode at
  parity (67.2-67.7); prefill logits **bit-identical** (KLD -0.000000 / top-p 100.000 %).  A new optional iface
  query `moe_cache_pool_backed(backend, weight)` (CUDA: "this table's master is the read-only mapping"; forwarded
  by the Meta backend) plus a **band** gate in `sched_input_gatherable` (`n_tokens > moe_cache_band`) — the decode
  band keeps the arena's slot-remap read, because the gather there costs 1.2-4.1 t/s.  `GGML_SCHED_DEVGATHER` is
  three-valued: unset = pool-backed only (shipped), `0` = kill switch, `1`/`force` = the old A/B arm (not the
  default: it costs a pinned master ~47 % prefill at two devices).  The gather also resolves the arena first and
  the pool second, which subsumes `MOE_HOST_POOL_COLD` (`COLD=0` 19.57 vs 19.25-19.86 with it, 15.54 without).
* **`MOE_HOST_POOL_RAM_PCT` scales every table** instead of shaving the registration-order tail to the one-slot
  floor (`RAM_PCT=70` on the 122B: 10.94 -> **17.44 t/s** at identical pinned bytes, +73 % with `SIZING=1`;
  `RAM_PCT=85`: 19.52 -> 20.97), and `MOE_HOST_POOL_SIZING=1` fits its concentration plan *to* the ceiling.
* **`MOE_HOST_POOL_SIZING` / `_COV_PCT`** (opt-in): per-table slots from routing concentration — +7.5 % decode at
  FRAC 80, +16.4 % at FRAC 60 at identical pinned bytes, for -13/-15 % prefill.
* **Diagnostics**: `moe_cache_report` reports the run (it used to print an emptied cache in every mode — the
  artefact behind the "the pool never activated" false alarm), a forced `MOE_HOST_POOL_DIO` logs its mode,
  `bounce_acquire` owns the pinned bounce ring (2209-3108 MiB on the 122B, uncapped on purpose: a cap costs
  8-25 % of prefill at FRAC 80), pool fills are timed by source, and the gather reports its calls.
* **`MOE_HOST_POOL_PREFETCH` removed** (parsed, never read — `TODO` #268 closed).
* **Held back:** `MOE_HOST_POOL_FRAC=100` as the default (better on one GPU, 9 % worse on a split while the ceiling
  does not reserve the model's pageable footprint; over-committed a 91 GiB box once).  The default stays 80.

Gates: greedy text byte-identical on 1/2/3 GPUs (5835 `dc178c29fe89`, 6079 `01607c16b483`, 5917 `5421cf18bed5`;
257 `5531ae33f0f7` on the 64-token oracle); prefill logits KLD -0.000000 / top-p 100 %; MTP four-axis acceptance
identical to 5 decimals (0.81370 / 0.75408 / 0.89175 / 0.98148) with `none` == `draft-mtp`; `llama-batched-bench
-npl 4,8` pool 338.5/835.8 vs pinned 81.8/136.0; faults clean.

Open follow-ups (`../TODO.md`): #131 (the pool staging path's own root cause — now kill-switch-only), #132 (the
pair's remaining -21.7 % decode is one synchronous demand read per token).  (#133 — a fully-resident table
re-copied out of the arena per prefill ubatch — closed in r258: an identity table is served in place at any width,
2.6-3.6x on the pinned tier; `benchmarks/2026-11-10-prefill-in-place.md`.)

## Block 13 — MTP draft vocabulary subset (`--spec-draft-mtp-vocab N`, opt-in)

> **r329 amendment (housekeeping, no behaviour change): `tests/test-mtp-draft-vocab.cpp` moved off the deprecated
> batch API.**  Three warnings (`llama_batch_init` / `llama_decode` / `llama_batch_free`) are gone; the batch is
> now `llama_batch_ext_init` + `add_token` + `_set_embd_state` + `_set_pos` + `_set_output_logits` and
> `llama_process(…, LLAMA_PROCESS_TYPE_DECODE, …)`.  **The embedding is the MTP *state*, not a token embedding**:
> the legacy API carried it as `batch.embd` next to `batch.token`, and `llama_batch_compat::init` maps exactly that
> case to `set_embd_state` — using `llama_batch_ext_set_embd_token` instead aborts in
> `llm_graph_result::set_inputs` ("this graph requires a state embedding").  The test PASSES on 27B IQ4_NL
> (`-ngl 99`): six context-pair scenarios, `0 mismatches` against the full-vocabulary logits, same argmax values.

> **r217 amendment (issue #273 item 4, `getenv` audit):** `llama-graph.cpp`'s `LLAMA_GRAPH_RESULT_DEBUG` was
> read on every graph result (9 per run in the audit trace); it is latched now.  No behaviour change.

**What.**  The MTP draft head can score a **row subset of the LM head**: with `--spec-draft-mtp-vocab N` the
draft context copies the LM-head rows for token ids `< N` plus every control/user-defined id into its own
head (a **verbatim copy in the LM head's own quant type**), scores the draft matmul over that subset, and
scatters the result into a **full-vocabulary row of `-inf`**.  The speculator still receives a full-vocab
logit row; the target's verification is untouched, so the trim can only lose proposals, never change an
accepted token.  Default `0` = off: no subset is built and no graph node is added (measured byte-identical to
r106 on plain decode and on `draft-mtp` at n-max 1 / 9 / adaptive-9).

**Where.**  `common/arg.cpp` (+ `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB`) -> `llama_context_params::mtp_draft_vocab`
for the MTP draft context only (`common/common.cpp` for an `-md` sidecar, `common/speculative.cpp` for the
in-tree speculator) -> `llama_model::mtp_draft_vocab_get()` (`src/llama-model.cpp`) -> the graph hook in
`qwen35.cpp`, `qwen35moe.cpp`, `qwen4exp.cpp` and `gemma4-assistant.cpp`.  Ownership is per context
(`shared_ptr`, model-side weak-ref cache keyed by `(N, buffer type)`, compared on graph reuse).

**Guards.**  Arch must be one the hook knows; the block must score with the model LM head (a shared-NextN
sidecar borrows the target's, resolved through `cparams.ctx_other`); probe/`--fit` contexts (unallocated
weights) return `nullptr`; and the tokenizer must be BPE with ids in **near-merge order** (the check compares
each merge-produced id with the previous one and tolerates <= 1 % inverted pairs: qwen35 0, gemma4 30/236339).
A rejected combination logs `mtp_draft_vocab = N ignored: <why>` and drafts over the full vocabulary — the
activation line (`mtp_draft_vocab = N: MTP draft head uses R of V rows`) is `LLAMA_LOG_INFO`, so pass `-v`.

**The `ggml` half.**  Under `-sm tensor` the LM head is vocabulary-split, and a 2-D axis-1-split tensor used
to be readable only **whole** (`nb[axis + 1]` is the whole tensor for a 2-D tensor), so the subset build
aborted with `GGML_ASSERT(size % chunk_size_full == 0)`.  `ggml_backend_meta_get_tensor_impl` now splices an
arbitrary **row range** block by block (segment -> repeat -> device, with the per-device byte offsets advanced
exactly as the setter does).  Whole-tensor reads and every other split axis keep their old paths.

**Knobs.**  `--spec-draft-mtp-vocab N` / `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB` (`ENVIRONMENT.md` §3).  **N is
payload-specific**: 98304 on Qwen3.8-27B Q8_0 (acceptance unchanged, all four gate axes improve), 64000 is
the reporter's gfx1151 value and is a **loss** on our 27B (prose -3.6 % at adaptive n-max 9), gemma4's only
lossless cut is 245760 of 262144 (a no-op).  Cost: a second copy of `N/n_vocab` of the LM head in VRAM
(510 MiB at 98304 on the 27B), per device under `-sm tensor`, not seen by `--fit`.  Leave `--spec-draft-n-start`
at its default 3 — it is the *initial* adaptive depth, not a ceiling, and setting it to n-max pins the
controller there (2-GPU prose 94.3 -> 87.6 t/s with a different acceptance).

**Device count — enable it only when `N * n_devices < n_vocab`.**  The subset head is allocated from the LM
head's buffer type, so under `-sm tensor` it is **mirrored on every device** while the untrimmed head is
**split**: the per-device draft matmul is `N` columns versus `n_vocab / n_devices`, plus a per-step
`fill` (a full-vocab `-inf` row) and `set_rows`.  On the 27B (vocab 248320), four axes at `-n 3000`:

| devices | per-device share | trim 0 | +98304 | Δ |
|---|---:|---:|---:|---:|
| 2 | 124160 | 109.4 | 110.9 | **+1.4 %** |
| 3 | 82773 | 113.1 | 110.6 | **-2.2 %** |

The width sweep is the control (98304 and 131072 have *identical* acceptance, so only the matmul width
differs): 2 GPU 94.3 / **95.8** / 93.1, 3 GPU **98.3** / 96.0 / 93.3 (prose axis).  At 3 GPU the width rule
(`N < 82773`) sits below the acceptance floor — 64000 measures 89.1 t/s (-9.4 %) — so **no N pays there**;
the 3-GPU advice is leave the trim off.  Depth-16384 decode is flat (2 GPU +0.1 %, 3 GPU -1.4 %).  The
gemma4 corollary (unmeasured): its only lossless cut is >= 245760, i.e. above the 2-device share, so even
the "no-op" cut would be a width loss.  Record:
`../archive/work/spec-draft-mtp-vocab/VALIDATION-2026-10-22.md`; mechanism + numbers also in
`../archive/work/three-gpu-performance/FINDING-2026-10-22-dense-27b-and-mirrored-draft-subset.md`.

**Purity.**  `GREEDY-PURITY.md` §48: a draft-side restriction cannot change an accepted token, and inside the
`n_max <= 7` band the trim is *text*-identical to plain decode (verified on prose and code at `-n 3000`).
Above the band the trim shifts acceptance, the adaptive controller shifts depth, and verify-width numerics can
flip a near-tie — the same property the untrimmed build already shows between any two depths.  Gate it at
`n_max <= 7`, or on acceptance + MTP-vs-plain above it.

**Known interactions.**  adaptive controller (acceptance/depth, §48), `ngram-mod` (unaffected; shrinks the
trim's share), `-sm tensor` (subset head is Meta-mirrored — **the draft matmul is duplicated per device, so the
trim only pays when `N * n_devices < n_vocab`**; see "Device count" above), `--fit` (subset not estimated), the
purity band (above).  Detail and numbers: `../archive/work/spec-draft-mtp-vocab/README.md` §5.

## Block 14 — the streamed KV: the resident WINDOW (`--kv-window`), the attendance POOL (`--kv-attendance-pool`) and the MTP draft WINDOW (`--spec-draft-kv-window`, **default `0`**)

> **r379 amendment (promotion of `archive/work/state-stage-per-device/`): the device→host row-block census names the TENSOR
> and the CLASS, and nothing else moves.**  `ggml_cuda_rows_to_host` gained a `const char * name` parameter and a
> `ggml_cuda_d2h_census()` call — a parameter plus a format, no copy path, no kernel and no numerics:
> `d2h: dev N '<tensor>' arm=<tight|staged|per-row> …`.  It lives here because this block owns that function (it is
> shared by the 2-D getters, the KV region and the async whole-tensor read), and the campaign that needed it is block
> 12's.  The name matters because one entry point serves the state stage's windows, the output/logits read and the
> layer-input extraction, and the verify-batch logits read and a batch-embeddings read are the same row shape.  Gated
> by `LLAMA_STATE_TIMING=1`; unset prints nothing and changes nothing.

> **r374 amendment (GitHub issue #382): the window plan and the pool mirror read the model's device plan only when
> they are ENGAGED.**  `llama_model::dev_layer()` is populated by a real weight load, so a DEFAULT cache (no
> window, no pool, out of the box) used to ask for `dev_layer(0)` for nothing and abort a model built without one
> -- which is what `tests/test-kv-cache.cpp` constructs, and it was the second finding behind the reporter's
> failing ctest.  Three sites follow the request now: the window's device/region lookups (`w != 0`), the pinned
> spill budget and its reserve (only when there is a tail to spill -- `spill_reserve(dev, 0)` was a no-op on every
> windowless cache), and the per-layer pool `dev_layer` (pool mode only).  Inert on every real run: a windowless
> cache has no spill to budget, and an engaged window or pool always has a loaded model's device plan.  The same
> amendment orders the option's argument pair shortest-first (`--kv-region-pool, --kv-attendance-pool`), which is
> what `test-arg-parser` requires of an abbreviation pair (and what the help printer assumes), and corrects the
> pool's "a numeric size is IGNORED" WARN, which named `--no-kv-attendance-pool`, an option that never existed.
> `INVARIANTS.md` r374.

> **r296 amendment (`TODO` #333): `mlock` composes with the `-lme` budget instead of outranking it.**  `grow_to()`
> is a contiguous sweep from the mapping base, and with an `-lme` budget the mapping-backed tensors ARE the holes,
> so an mlock load mode pinned across the whole hole set (measured `-ncmoe 48 -lme 30 --load-mode mmap+mlock`:
> **43.5 GiB** VmLck, against **260 MiB** after this change, on a 40 925 MiB hole set; the pool's own
> `30 693.8 MiB` pinned in both arms).  Two changes: a hole is **exempt** from the load-mode pin (one WARN, and a
> new `mlock: N MiB of the model mapping pinned (the -lme host-expert holes, M MiB left pageable)` census makes the
> composition visible), and when a hole set exists the loader pins each non-hole tensor's **own range** through a
> new `llama_mlock::lock_range(offset, len)` (the contiguous `grow_to` sweep would cross the holes).  The tier
> itself is unchanged and now says once, at INFO, that it is **pinned by necessity whatever `--load-mode` says**
> (no XNACK: a device read of a host-resident expert must come from a resident page -- the pinned master, or the
> bounded pool in front of a pageable hole).  `scripts/gate-host-read-transport.sh` gains `mlock-hole` /
> `mlock-nohole` arms (30/30).  Record: `benchmarks/2026-11-16-split-state-walk-and-mlock.md`, `ENVIRONMENT.md`
> §19, `INVARIANTS.md` r296 items 3-4.

> **r275 amendment:** `GGML_OP_KV_POOL` joins the GPU-only abort group in `ggml-cpu.c`'s compute dispatch (its
> `supports_op` already refuses it), and `llama_kv_cache_context::is_streaming`'s parameter is `n_kv_asked` (it shadowed
> the field; the one delivery-owned `-Wshadow` hit).  No behaviour change.
> **r248 amendment (issue #297): the MTP draft window is a TRUE ring, a drafter failure no longer fails a request,
> and the two sizing paths agree on the draft ubatch.**  The window reclaims a cell by its POSITION
> (`find_slot`'s `n_swa` test), which only works while positions advance one per token.  An M-RoPE multimodal
> chunk does not: every row of an image shares ONE temporal position, so nothing becomes reclaimable, the
> `win + one batch` spare room is exhausted mid-chunk, and the whole request died with
> `failed to find a memory slot for batch of size N` → `spec process: llama_process(ctx_dft) … failed rc=1` →
> HTTP 500 `failed to process mtmd chunk` (reproduced on the stock 27B + its projector at `-c 8192` with a
> 1024-token image past a 2048-cell window; the reporter hit it at ~51 k tokens / 1014-token image).  Three
> parts, all inside the drafter:
> 1. **The ring.**  `find_slot` gets a second pass for a TRUNCATING window cache only (`swa_ring`, set by
>    `create_memory`'s MTP branch and by nothing else — a model's own sliding-window attention must never
>    reuse a cell inside its window): when the position scan cannot place the batch, it evicts the
>    sequence's OLDEST cells, exactly as many as the batch needs (`nth_element` on their positions, no
>    sort, no allocation beyond the failure path).  Only cells holding a position STRICTLY BELOW every
>    position the batch writes are eligible, so `apply_ubatch`'s purge of the overwritten range can never
>    reach a cell the batch just wrote — which also makes it safe on a re-decode.  Text never reaches this
>    pass (measured: zero occurrences on a 42 k-token run past an 8192-cell window); one INFO line per run
>    (`draft window ring eviction is active`) explains the first eviction, then DEBUG.
> 2. **The safety net.**  A draft-only failure used to return `false`, and the server turned that into HTTP
>    500.  Now a failed draft decode drops the draft KV of the batch's sequences (a batch is always
>    placeable in an empty cache) and retries once; a retry that still fails only disables drafting for
>    those sequences until the next request (`dft_skip`, cleared in `begin()`).  The target decodes the
>    tokens itself, so the text is unchanged — verified by disabling the ring and re-running the multimodal
>    shape: the request answers 200 with the byte-identical text instead of 500.
> 3. **The sizing disagreement.**  `common_draft_reserve_derive()` read the TARGET's `-ub` while the draft
>    context caps its own with `MTP_DRAFT_N_UBATCH` (512), so the reserve charged 52224 cells for a
>    51712-cell cache (the reporter's two log lines) and `--fit` inherited the error.  Both now go through
>    `common_speculative_draft_n_ubatch()`, the one place the cap is defined.
>
> Gate: `scripts/gate-spec-draft-window.sh` gains **multimodal arms** (`mtmd_win`/`mtmd_win0`, skipping only
> when a projector/image is missing) and a check that the reserve estimate and the allocated cache agree.
> Its arms now run at `-lv 4` (the text comes over HTTP, so verbosity only pollutes the log) — without it
> the `create_memory`, `decoding image batch` and ring lines are invisible and three checks would grade an
> empty log.  Defaults unchanged: `--spec-draft-kv-window` stays `0` (r247's measurement stands; the ring
> makes a window *placeable*, not cheaper), and no environment variable is added.

> **r247 amendment (issue #293 follow-up): all three placements default OFF, and the pool stops being a size knob.**
> The MTP draft window shipped from r246 with `auto` as its default and that cost MTP decode whenever the request
> was deeper than the window: **−9.7 %** on a `-sm tensor` split at ~105 k tokens (65 536-cell `auto` window
> 72.7 t/s against 80.5 off, text byte-identical), through both a lower draft acceptance (0.500 → 0.453) and a
> per-step cost past the ring wrap that grows with the window.  `--spec-draft-kv-window` now defaults to `0` in
> both `common_params` and `llama_context_params`; `auto` (cap or nothing) and `N` are unchanged, as a conscious
> opt-in.  The three now read the same way — **default off / `auto` = the system picks / `N` = explicit**:
> `--spec-draft-kv-window` (truncates the DRAFTER's cache), `--kv-window` (the LOSSLESS resident window, promoted
> from `LLAMA_KV_RESIDENT_CELLS`, which stays as its deprecated alias and now warns), and `--kv-attendance-pool`
> (renamed from `--kv-region-pool`, kept as an alias) whose SIZE is now derived from the model — one decode band
> of the indexer working set — because a numeric request only ever bought ~1 point of hit rate for 2x the VRAM
> and `auto` had nothing to size it (`TODO` #313, closed).  `auto`/a legacy number is accepted and IGNORED, with a
> WARN.  Measurements and arms: `benchmarks/2026-11-10-mtp-draft-window-depth.md`.

> **r246 amendment (issue #293): both of this block's own knobs are now first-class options.**  `LLAMA_KV_REGION_POOL`
> became `--kv-region-pool [auto|N]` and `LLAMA_SPEC_DRAFT_WINDOW` became `--spec-draft-kv-window [auto|N]`, both
> defaulting to `auto`, and the two env vars are **gone** (they live on as the options' `LLAMA_ARG_*` forms).  Two
> reasons: a KV placement that can cost 8-13 % of decode must be visible in `--help` and settable per run, and the
> old `auto` sizers were not defensible -- the window's quarter-of-the-context policy picked 32768 at `-c 131072`,
> i.e. a window below the depth a 62k request reaches, and cost 8 % of decode.  `auto` is now **the cap or
> nothing** (65536 cells, or no window).  See `ENVIRONMENT.md` §17, `INVARIANTS.md` (r246).

> **r222 amendment (issue #275, Windows 2-GPU `-sm tensor` access violation):** the provider used to inherit the
> calling thread's driver context.  `ggml_backend_cuda_kv_region_buffer_type_split` -- i.e. the capability
> question `llama_kv_cache` init asks once per child of a Meta (tensor-split) device -- ran a full VMM round trip
> (`cuMemAddressReserve` -> create/map/set-access -> unmap -> address-free, plus the quarantine
> `cudaMalloc`) in whatever context model load last left current.  Measured on Linux with a `cudaGetDevice()`
> print at the probe: `VMMPROBE device=0 current_context=1 cross=1`.  Windows/HCC does not tolerate that traffic
> and the FIRST kernel launch dies (access violation in `hipHccModuleLaunchKernel`) -- and because the window is
> opt-in, it was a plain 2-GPU run that broke.  So: **every provider entry point that can reach the driver now
> binds the region's device** (`vmm_bind_device`, in `create`/`free`/`map_span`/`ensure_span`/`clear`/`dump`/
> `available`/`selftest` and the granularity query -- `free` had the same latent defect from a context
> destructor), **a buffer type answers capability from the init-time flags only** (new
> `ggml_cuda_vmm_region_capable`, no driver traffic), and the real one-unit probe happens at ALLOC time in
> `alloc_buffer` with the same fallback to the plain device buffer.  The plain `-sm tensor` path therefore
> performs **no VMM driver call at all**; same-seed text is unchanged on 1/2/3 GPUs (`1c5d32ac537d`).
> The provider's selftest verdict was also an INFO line, invisible at every default (a FAIL as quiet as a
> PASS): it is WARN/ERROR now, and `scripts/gate-kv-residency.sh` runs both of its arms.

> **r217 amendment (issue #273 item 4, `getenv` audit):** the region path's diagnostics
> (`LLAMA_KV_REGION_TRACE`, `_DEBUG`, `_CANARY`) were read inside `vmm_map` / `vmm_unmap` / `vmm_remap`, i.e.
> once per mapping when a KV window is active; they are latched behind `vmm_trace_on()` / `vmm_debug_on()` /
> `vmm_canary_on()` now.  This block's other files (`ggml-cuda.cu`, `ggml-backend-meta.cpp`,
> `moe-expert-cache.cu`, `llama-context.cpp`, `llama-model-loader.cpp`, `llama-memory-hybrid-idx.cpp`,
> `models/qwen4exp.cpp`) are latched as well -- including `GGML_STAGE_TRACE`, which the loader read **per
> tensor** (144-240 calls per run).  No behaviour change; the windowed/pooled arms are unchanged.

> **REJECTED on gfx1151 (RDNA3.5, measured 2026-11-08, `TODO` #300 -- RETIRED in r264 as "not supported on a
> shared host/device pool", by design):** the **attendance pool** (`--kv-region-pool`, Goal B) is not a sensible
> placement on an integrated GPU.  A *fully resident* pool (every block of the cache has a page) reports ~93 M byte
> mismatches against its own mirror under `LLAMA_KV_POOL_VERIFY=1` and produces a text that differs from the sparse
> reference and moves run to run — which is what a two-tier design applied to a ONE-tier memory model looks like:
> the pool buys device memory back by keeping the authoritative KV in a pinned host mirror, and on UMA the mirror
> and the weights are the same physical pool, so there is nothing to buy back and no second memory kind for the
> resolve to be correct against.  The **window** (Goal A) and the sparse decode arm are unaffected and validated
> there (`wref == wres == wspill` `be904e86f248`), and the window is the UMA answer.  Since r236 (`2aac85e78`) the
> knob **declines** on any integrated GPU with one WARN, so nothing can reach the pool there; r264 also stops
> `--fit` from OFFERING it (on a shared pool, and on any trunk without the sparse indexer), and `scripts/gate-kv-
> residency.sh` grades both directions (`hintwin`/`hintpool`) plus "one WARN, not a wall".  `INVARIANTS.md` r264.

> **r236 re-base amendment (`D12`/`D13`, tree `7d6e24c12`):** the rung collided with every surface the streamed
> KV binds to (`#31141` `no_alloc`, `#31200` `n_pad` gone, `#30541` state copy sizes, `#31073` rotation constants
> moved into `attn_rot_bufs`, `#31570` `kv_rows`, `#31447` the Meta device).  Re-derived, not carried: the provider
> still binds at the **buffer type**, and the rotation constants are per-cache/per-layer (not cell-indexed), so they
> are outside the region; `hparams.no_alloc` reads become the cache's `no_alloc`; the pool's cell count rounds to
> whole **pages** (it used to round to `n_pad`); `memory_breakdown()` walks `ctxs_bufs.bufs` itself so the pool's
> mirror-to-host-bucket and the window's resident/spill split stay reported now that upstream moved the accounting
> into `llama_memory_bufs`.  The MTP-window `llama_kv_cache` construction drops the removed `n_pad` argument, and
> Goal C's draft reserve is preserved by folding its `mtp_shared` branch into `common_draft_reserve_derive()`
> (measured 35B-A3B `-ncmoe 48 -c 262144`: derived 1102 MiB → arena 20 527.5 MiB / 62.9 % vs the flat 3584 MiB →
> 17 977.5 MiB / 55.1 %).  Gates: `gate-kv-residency.sh`, `gate-kv-window-split.sh` (38/38) and
> `gate-spec-draft-window.sh` all PASS; `gate-kv-residency.sh`'s `pref` arm is also what exposed a latent R12 defect
> in the qwen4exp fused indexer-score kernel (`GREEDY-PURITY.md` §85).

This block is the delivery's "the KV does not have to be `O(-c)` of VRAM" work: **two** opt-in placements of the same cache, plus the third variant that is **default on** because it measures non-negative (the MTP draft window, r193).  The **window** (Goal A of `TODO` #118, r178) keeps the newest `W` cells in VRAM and spills the tail to pinned system RAM in the same VA reservation.  The **pool** (Goal B, r190) keeps the authoritative copy of the *whole* context in a pinned host mirror and only the pages a decode step attends to in VRAM, resolved through a page table.  They answer the same question from opposite ends (newest cells vs attended cells), they are mutually exclusive by construction (the pool declines while a window is active), and each is byte-identical to a build without it when its knob is unset.  Both report `is_streaming()`, so a streamed cache takes the sparse QSA decode arm (also this block: B2).

### The window (Goal A, r178)

Promoted from the `archive/work/kv-residency` campaign in **r178**.  Opt-in: with
`LLAMA_KV_RESIDENT_CELLS` unset (or `0`) the KV takes the **plain device buffer** and the run is
byte-identical to a build without this block, including its OOM.

* `LLAMA_KV_RESIDENT_CELLS=<cells>` — keep the newest `<cells>` cells of the KV in VRAM; everything older
  goes to pinned system RAM.  `=auto` lets `--fit` size it, and only for a context the user pinned with `-c`
  (the fit then reports the resident/spill split, the per-token read cost and the depth below which nothing
  spills).  `LLAMA_KV_SPILL_RAM_PCT` (default 85 % of `MemAvailable`) caps the pinned spill and **widens the
  window** rather than letting the run be OOM-killed.
  On Windows `MemAvailable` comes from `GlobalMemoryStatusEx` (r209, PR #269, the helper block 12 owns), so
  the ceiling applies there instead of being skipped.
* **`--fit` interaction:** the fit identifies the KV by the region buffer type, and its measurement context is
  a `no_alloc` probe that declines a window — so the probe takes the region buffer explicitly
  (`llama_kv_region_set_probe`, internal).  Without that (r178) the fit could not see the KV, reported an
  over-budget config and aborted instead of sizing the window (fixed in r179).
* **A tensor split (`-sm tensor`) carries the same window since r204 (`TODO` #124).**  The window is still one
  VMM region **per device**: the Meta (tensor-split) device gets a Meta buffer type whose children are the
  per-device region buffer types (`ggml_backend_meta_kv_region_buft`; all of them, or it declines), every child
  commits the same `W` cells of **its own slice** at its own cell stride, and the cell watermark's grow fans out
  to every child (`ggml_backend_meta_kv_region_grow`; a child it cannot reach is a refusal, never the silent 0
  the CUDA hook returns for "not a region buffer" -- that 0 is a batch that faults the GPU).  `--fit` sizes it
  for the split: the window is charged at its **physical** `W x cell_bytes` (the sum over devices), the per-device
  check is the ratio-scaled `min_i(target_i / ratio_i)` the branch already fits against, and the Meta entry's
  margin is the **sum** of the children's (it used to be child 0's, which omitted `(n_devices - 1) x -fitt`).
  A MIRRORED cache (dsv4 / HRM, where every device holds the whole cache) is **declined**: `n_devices x W` cells
  for one window, and the pinned-spill plan is per logical cache, so it would under-book by the device count.
  Before r204 the Meta device had no backend reg, so the region proc addresses were unreachable through it and
  the window was declined with one message (the r181 crash fix; see the block-15 note in `WORKLOG.md`
  261030.005).
* **Two paths a split exposed, fixed in the same block (r204).**  (a) The window's **init-time commit** was
  rounded up to a whole map unit past the tensor's own extent; on a split every child region is its own VA
  reservation, so the last tensor's inflated window ran past the end of a child reservation and its commit was
  refused (`the KV window (4.00 MiB) could not be committed in VRAM on device 1`).  It is now clamped to the
  region's end, in whole units.  (b) The **batched state save** issued one 2-D D2H per device
  (`ggml_backend_cuda_get_tensor_2d_async`), and a 2-D copy needs a device-resident source: a windowed region's
  spilled cells are pinned **host** memory mapped into its VA, so the checkpoint save failed
  (`ROCm error: invalid argument`, `cache_k_l64 (view)`) and a restore wrote into the region's VA without mapping
  the destination cells first (`grow_for` is what maps the right kind).  Both directions now go through the
  region buffer's own copy for a region-backed tensor (contiguous rows in one copy), ordered behind the compute
  stream like the pool mirror, and the projection (`set_tensor_2d`) is kept to a tight block only when **both**
  pitches equal the width -- a caller's destination pitch is the split's full row, wider than one device's slice.
  `scripts/gate-state-pipe.sh` with `LLAMA_KV_RESIDENT_CELLS` set is the arm that covers this.  (c) The slide
  itself now flips **several whole mappings** in one `ensure_span` call: one batch can advance the boundary by
  more than one unit, and a region whose unit is floored to the driver's granularity has smaller mappings than
  the unit it was asked for (r204 measured it at a 1 MiB request on a 2 MiB granularity).  A request that covers
  a mapping only in part is still refused.
* **`-nkvo` declines the window, and the streamed arm keys on the PLACEMENT (r197).**  A window is one VMM
  region per device plus a pinned host tail, and the per-layer buffer type is chosen inside `if (offload)`:
  with `-nkvo` the cache is pageable host RAM end to end, so there is nothing to window.  The plan block's
  guard did not test `offload`, so it still logged "WINDOWED KV ENABLED" (measured: a plain `CPU KV buffer`
  holding the whole context while announcing a 64-cell VRAM window), reserved pinned spill budget and left
  `kv_resident_cells` set -- which `is_streaming()` turned into qwen4exp's sparse decode arm for a KV with
  no region at all.  The window now declines once, with the reason (the pool already declined on
  `!offload`), and `is_streaming()` tests `kv_region`, the placement actually taken, which also covers a
  device cache whose region buft the backend refused.  Text is unchanged in every arm: the decline is a
  no-op, since `-nkvo` + window already read as `-nkvo` alone.
* **`auto` is a decision, not a guess (r181).**  The fit hands down three distinct states — a window, "the KV
  fits fully resident, keep it" (silent), and "nobody decided" (which still warns) — and it only takes the
  pinned-RAM clamp while the widened window still meets the VRAM target.  If the `MemAvailable` ceiling would
  need a window wider than VRAM allows, the fit says so and drops the window (then fits the context by
  shrinking `-c`), instead of planning a pinned spill larger than the machine.
* `LLAMA_KV_REGION=0` disables the provider; `LLAMA_KV_REGION_QUARANTINE=0` is the diagnosis switch that
  reproduces the driver hazard (never ship it), and `LLAMA_KV_REGION_DEBUG/TRACE/CANARY/DUMP` are the
  instruments.  `GGML_CUDA_VMM_REGION_SELFTEST=1` runs the provider's own selftest (it must PASS, and must
  FAIL with the hold disabled -- its verdict is a WARN/ERROR line, so a `llama-cli` arm needs `-v` for the
  PASS; `scripts/gate-kv-residency.sh` runs both arms itself).
* **Cost:** the spill is read over the link on every step — `(used − W) × cell_bytes / 55.7 GB/s` on the
  validation box — so `W` belongs at or above the depth you actually run.  Measured at `-c 262144`, a `W` at
  the run's depth is free (+2.2…+2.9 GiB of arena, 122B-A10B +3.8 % decode / +4.7 % prefill); a `W` 35 k
  cells below it costs 11-26 % *on this model*.  The penalty is **linear in the depth past the window**, not a
  fixed percentage: -42 % at 31 000 cells at `W=8192` on one R9700, and about -95 % at 65 536 on a mixed two-card
  field report (r286/r292, `TODO` #331).
* **Purity:** a spilled KV is numerically transparent — prefill-logit KLD −0.000000 / 100.000 % on a spilling
  27B, −0.000000 / 99.994 % on a spilling Flash-Next (two KV caches), and every text arm byte-identical to
  its plain reference.  The state, context-checkpoint and MTP verify-width gates all pass on arms that
  provably spill (`FLIP > 0`).
* **Not in the window's own part:** Goal C (the MTP drafter ring, `--spec-draft-kv-window`) and the
  superseded A1 two-base FA read (Goal B is the pool below).

> **r289 amendment (issue #314): the spill boundary is per tensor, taken from the USED extent.**  A tensor
> split shards the KV row by the `-ts` ratio and rounds each shard to its own head grid, so an **uneven** ratio
> gives two tensors of one cache different cell strides in the same region (measured on a 27B at `-ts 24/16`:
> 1024 B and 1536 B on device 0).  The window kept ONE byte boundary per region, derived from the first
> tensor's `nb1`; that is wrong in both directions, and both happened in the field: for the shorter tensors the
> shared VRAM watermark (a max over the region) already sat past their whole extent, so their resident tail was
> never mapped and the first ubatch that wrote it **faulted the GPU** in `rms_norm_mul_rope_f32`
> (`HSA_STATUS_ERROR_MEMORY_FAULT`, "Page not present", 2 devices `-ts 24/16`, reproduced on three identical
> R9700 — an *even* split does not fault, which is why every gate arm missed it); and on the last tensor it
> asked for a host span past the end of the reservation (the field "region 868 MiB, wanted 864..868 MiB"
> refusal, reported as `cap 0 MiB`).  So: the boundary is a **cell count** (`used - W`), turned into bytes and
> floored to the map unit **per tensor**, with per-tensor `lead`/`dev` watermarks (the write path picks the
> owning tensor's boundary too); the region-end clamp on the grow is defensive and reports itself; and
> `grow_regions(n_kv, n_used)` takes the used extent, because the padded one (`LLAMA_KV_N_PAD_PREFILL`, 8192 on
> a multi-device split) used to decide what spilled — spilling cells that do not exist and pushing real used
> cells out of the window, so fewer than `W` used cells stayed in VRAM.  The padded extent is still what is
> **mapped** (the graph's views read it), so a windowed split's VRAM is `W + (padded - used)` cells at most.
> Alongside: the refusal log names the reason that failed (the map cap only when it is configured — it is 0
> when unset, which made a pin failure read as a knob that was already unlimited), the pinned-budget refusal is
> no longer silent, the `WINDOWED KV ENABLED` per-cell figure is the **whole** cell (every K/V tensor — it
> printed one tensor's row, 32x low on a 27B), the cost model calibrates **every** child and quotes
> `max_i(share_i x bytes / rate_i)` (the children read in parallel), `--kv-window auto` on a non-tensor split
> says it cannot be sized there instead of "left as configured", `LLAMA_KV_REGION_DEBUG`'s exhaustive host
> verify runs only on a grow that CHANGED the mapping (it ran on every batch, turning a 22 t/s debug arm into
> 1.3 t/s), and the split gate gains an uneven-`-ts 6,4` arm that must show two distinct cell strides and no
> fault.  Text and logits unchanged: `gate-kv-window-split.sh` PASS including the new arm, `win2 == ref2 ==
> 7a7430617465` as recorded in r204, `gate-kv-residency.sh` PASS, no GPU fault in the journal.

### The attendance pool (Goal B, r190)

Promoted from the `archive/work/kv-residency` campaign in **r190** (the window above is Goal A of the same campaign;
this is Goal B).  Where the window keeps a positional tail of the KV in VRAM, the pool keeps the **whole**
context in pinned host RAM and only the pages a decode step actually attends to in VRAM.  Opt-in: with `--kv-region-pool` left at `auto` (or
`0`) the attention KV takes the plain device buffer and the run is byte-identical to a build without this
block, including its OOM.

**Measured cost when the KV already fits (r216).**  The page-fill path below is per *decode* step, so at
**prompt** time it is pure overhead: on one RX 7900 XTX at `-c 204800` with Qwen3.8-Flash-Next IQ3_S
(`-ncmoe 48`, q8_0 KV), `LLAMA_KV_REGION_POOL=16384` read **427.5 t/s at pp32K against 829.3** with the plain
device KV (-48 %; 409.2 against 808.2 at pp113K), and bought **+12 % decode** (59.4 against 52.8 t/s over 192
tokens) -- which is exactly the 2.3 GiB of expert arena it frees (12 084 against 9 742 MiB).  The KV of this
model is ~13 KiB per token (`2.6 GiB` at `-c 204800`), so on a 24 GiB card the pool's fittability case does not
arise.  **Do not enable it on a prompt-heavy server**; for the arena, prefer Goal A's window, which costs no
kernel change.  `WORKLOG.md` 261105.001, `INVARIANTS.md` r216.

**What it is.**

* The attention cache's **cell-indexed tensors become the pinned host MIRROR** and stay **authoritative**, so
  every existing path — the `set_rows` writers, `state_write`/`state_read`, the rope shift behind
  `defrag`/`seq_add`, `seq_park`, `get_k`/`get_v`, the kq mask — works on it **unchanged**.  That is the
  writer rule, and it is why the state, context-checkpoint and parking gates need no pool-specific code.
* A compact **DEVICE POOL** holds `--kv-attendance-pool` cells per layer as pages of **one indexer block**
  (`compress_ratio` cells), with a page table `tbl[block] -> slot`, its inverse, a per-slot epoch mark and one
  shared counter block.  At the measured shape that is **204 MiB** against the resident KV's 816 MiB
  (`-c 65536`) / 1 632 MiB (131 072) / 2 448 MiB (196 608).
* **`GGML_OP_KV_POOL`** resolves a decode step in three launches per layer: **MARK** (`use[slot] = epoch` for
  every page this launch reads and every page the batch just wrote, queueing the written ones for re-fill),
  **CLAIM** (one slot per *distinct* missing block, never one MARK protected), **MAP+FILL** (write each
  selected cell's pool position into the reader's id list and copy the claimed and dirty pages from the mirror;
  K and V share slots).
* The QSA reader takes a **second id list** (`ggml_flash_attn_qsa_set_kv_idx`), so the K/V gather follows the
  page table while the mask and visibility keys stay indexed by the **cell** number.

**Invariants (each one cost real time; the greedy text caught all three defects).**

1. **MARK then CLAIM** — a claim must never evict a page the same launch reads.  Without MARK the round-robin
   victim could be a page another row still needed (text diverged ~400 chars in; a pool larger than the whole
   cache hid it completely).
2. **Claim attempts are not distinct blocks** — a slot per *id* attempt wrapped the cursor within one 4-row
   batch, so two blocks shared a slot and a just-resolved block went unresident.  The table CAS dedupes first;
   `kv_pool_serves()` bounds the distinct count, and the pool is floored at one decode band's worth of blocks.
3. **No transient scratch in a captured graph** — the fill list lived in a `ggml_cuda_pool_alloc` freed at the
   end of the op, and a captured graph bakes the pointer, so a replay wrote into whatever op had been handed
   that block ("values verify clean, text differs run to run").  It lives in the counters tensor now.
4. **The mirror is authoritative** — an eviction costs nothing and nothing is invalidated, *except* by a path
   that rewrites cells in place without going through the writers (the K-shift, a state restore), which calls
   `kv_pool_invalidate()`.  **(r363, GitHub PR #369)** the WRITERS themselves were the hole: the rule re-filled a resident page only when the
   batch that wrote it also RESOLVED (the decode band), so a **prefill chunk** — and the QSA dense/shortcut arm, which
   covers the first ~2051 cells of every request — wrote the mirror and left the resident copy of every block it
   touched holding the PREVIOUS request's bytes. A second request over a shared prefix then read them:
   `LLAMA_KV_POOL_VERIFY=1` counted ~225 M mismatching words and a 90-entry prompt was answered as "91 entries", while
   every arm of `gate-kv-residency.sh` read `bad 0` (each arm is ONE llama-cli request, so none of them ever re-
   prefilled over a resident page — the gate was blind, not wrong). A non-resolving batch now **drops** the pages it
   wrote (`ggml_kv_pool_drop`: the same `GGML_OP_KV_POOL`, op param 1 = 1), so the next resolve claims and re-fills
   them from the mirror; `LLAMA_KV_POOL_DROP=0` is the A/B arm. The gate gained the two-request section that catches
   the class (`pstale_ref`/`pstale_res`/`pstale_ctl`), and its control arm reads the mismatches, so a build that never
   drops cannot pass. `INVARIANTS.md` r363.
5. **Eligibility is narrow on purpose** — one stream, non-MLA, K and V both present, `!v_trans`, a uniform
   `compress_ratio` and cell geometry, **no window active**, a device-offloaded cache, a mirror buffer type from
   **every** device the cache's layers are on (a `-sm layer` split qualifies since r213, a tensor split does not),
   and only the **trunk** context of a qwen4exp model (the MTP draft's cache is read densely: pooling it would
   only make its reads leave VRAM).  Anything else declines with one message and the KV is unchanged.

**Knobs.**  `--kv-attendance-pool [on|off]` (alias `--kv-region-pool`; env form `LLAMA_KV_REGION_POOL`; **off** by default, and its SIZE is derived from the model — one decode band of the indexer working set — so `auto`/a legacy numeric value is accepted and ignored, r247), `LLAMA_KV_POOL_VERIFY=1` (the oracle: every
selected page compared byte-for-byte with the mirror at read time, 0 mismatches expected),
`LLAMA_KV_POOL_STATS=<path>` (a **path**, appended at teardown: a line on stderr would sit inside the generated
text).  `ENVIRONMENT.md` §18.

**`--fit` (r190).**  The mirror is a *device* buffer type over a pinned host allocation, so `--fit` would
otherwise book its bytes as VRAM — at 103k-180k that reserves 1.6-2.4 GiB for memory that is really host RAM,
i.e. it hands back the very arena the pool exists to free.  `llama_kv_cache::memory_breakdown()` charges the
mirror to the **host** bucket (the same treatment block 14's spill gets), so the device tier is the compact
pool alone; `llama_get_kv_pool_bytes()` reports the split for the fit's report; and the fit **skips the
context-reduction interpolation** while the pool is active, because this KV's VRAM is fixed — reducing `-c`
frees nothing there and the interpolation would divide by a near-zero bytes-per-context delta and hand back a
nonsense (huge) context whose pinned mirror could OOM the host.

**What it is worth** (Flash-Next GSQ-IQ3_XXS, 1 GPU, `-ncmoe 48`, q8_0, the PLE flags, arms interleaved,
`-n 512`, MTP depth 4):

| depth (ctx) | dense | sparse | **pool (204 MiB)** | text (`-n 64`) |
|---|---|---|---|---|
| 5 298 (16 384) | 72.09 | 71.58 | **71.27** | pool == sparse `332 dd1981213373` |
| 102 899 (131 072) | 59.10 | 54.70 | **54.65** | dense differs (a regime change) |
| 180 035 (196 608) | 48.94 | 43.16 | **43.41** | pool == sparse `861 263c7f2be4d9` |

The pool lands **on the sparse ceiling** at every depth (+0.5 / +0.6 / +0.6 %, i.e. noise), so its placement is
free and what remains against a resident KV (−1 % at 5.3k, −7 % at 103k, −11 % at 180k) is the **sparse decode
arm's own indexer cost** (block 11), not the KV's storage.  The freed VRAM goes to the expert arena: 103k plain
decode, `-n 2000`, 23 579.8 -> **25 018.6 MiB** (+1 438.8 MiB, +18 slots/table), expert hit **96.26 -> 97.02 %**,
cold reads **42.0 -> 31.6 GiB**.  The pool's own cost is **0.10-0.11 ms/token** (mark/claim/map+fill) with fills
0.03-0.05 ms/step at 92-99 % hits — which is why a better page policy (LRU / F-LRU / a heat prior) is **dead**
at this shape: the measured ceiling was 90.2 % vs 90.05 % observed.  At 51 475 depth a `-c 65536` run reports
**0 mismatches** and 91.5 % hits; at 5.3k, 96.0-99.3 %.

**Default OFF — do not "fix" that.**  It is a **fittability** feature like the window above, not a speed one: on a
config whose KV fits, the pool costs the sparse-vs-dense gap (−7 % at 103k, −11 % at 180k) and buys nothing.
It is worth it only where the resident KV does not fit — then the 204 MiB pool *is* the run (a Flash-Next arm
at `-c 262144 -ncmoe 16` aborts with `cudaMalloc failed: out of memory` / `failed to allocate buffer for kv
cache` with the knob unset and **runs** with it), and the arena it frees is worth +1.44 GiB.

**Multi-device (r213).**  The pool is **per layer and per device**: on a `-sm layer` split with N devices the cache
gets one pinned host mirror **buffer type per device**, one device pool and page table per layer, and **one counter
block per device** (`kvpool_ctr_<device>`); a layer's resolve node therefore has every source on its own device.
Two defects had to be fixed for that to hold, and both are "do not do that again": (1) the mirror buft's **name must
be device-unique** — `llama_kv_cache` keys its buft -> context map by name (`strcmp`), so a device-invariant name
collapsed the per-device mirrors into device 0's (the windowed KV's region buft is unique for the same reason);
(2) the counter block must not be shared — created once in the first pool layer's device it put device-0 memory in
every other device's resolve node.  Either defect alone makes the `KV_POOL` node unclaimable (the CUDA backend
rejects an op whose sources live on another device, the CPU backend has no `KV_POOL`) and the scheduler aborts with
`GGML_ASSERT(*cur_backend_id != -1)` at load.  `LLAMA_KV_POOL_STATS` **sums** the per-device counters and prints the
block count.  A **tensor split** still declines (its Meta device has no per-device mirror), one message, KV unchanged.

**Not in this block:** the pool declines a tensor split (one page table per device would need a per-device pool
and a split-aware resolve — block 14's window has the same limitation), the *mirror* grows on demand (r196) and
is bounded by the pinned-RAM ceiling `LLAMA_KV_SPILL_RAM_PCT`, which declines the pool loudly rather than being
OOM-killed, and k-quant indexer keys stay on the chain (block 11's loader needs a 32-element block that
divides `idx_dim`).

**Gates (r213).**  `gate-kv-residency.sh` PASS on tree `2125cfab7`, now including a **multi-device section**
(`pmref`/`pmres`/`pmfloor` on `MULTI_DEVICES=0,1`, `-sm layer`): text `f260d1824ab3` identical across the three 2-device
arms (`pmres == pmfloor == pmref`), the enable line reporting the 2-device span, **2 counter blocks summed**, `bad 0`,
and on the same 252 resolves `pmfloor` claiming 267.2 vs 118.0 per resolve with a lower hit rate (89.19 % vs 91.22 %).
Single-device arms unchanged (`pres` 145.3 / 90.83 %, `pfloor` 222.7 / 89.67 %); same-seed text byte-identical to r212 on
the 4B coherence arm (`1c5d32ac537d`) and on the 1-GPU pool arm (`f260d1824ab3`); `validate-set.sh` GREEN.

**Gates (r190, on the final base).**  Greedy text pool == the resident sparse arm at 5.3k
(`332 dd1981213373`), 51 475 depth (`854 43b30de151b9`) and 180k (`861 263c7f2be4d9`), with the dense arm
differing as documented; `LLAMA_KV_POOL_VERIFY=1` **0 mismatches** on every arm; `gate-prefill-logits.sh --ab
"LLAMA_KV_REGION_POOL=16416"` **0.000000 KLD / 100.000 % top-p** (base PPL 2.9225 — bit-identical to the
campaign's own recorded base, sha256 `acfb4145…`); `gate-park-idle-slots.sh` **PASS** (6 park + 2 unpark moves
traced, `park == lazyoff` on all four requests); `gate-ckpt-reuse.sh` **PASS** (keep 3, 5 checkpoints created vs
8, every request's text identical); `gate-state-pipe.sh` **PASS** (all five arms); `test-backend-ops -o
FLASH_ATTN_QSA` pass; `check-gpu-faults.sh` clean; the standard 27B Q8_0 prefill-logit point 0.000000 /
100.000 % against a base recorded on the shipped r189 build; `--fit` accepts the arms that only fit with the
pool (`-ncmoe 21`/`22` at `-c 262144`: refused without it, accepted with it) and reports both numbers
(`-fitp`: device context 3 784 -> 728 MiB, Host context 0 -> 3 264 MiB).  Numbers and the full campaign record:
[`../archive/work/kv-residency/BA-POOL-DESIGN.md`](../archive/work/kv-residency/BA-POOL-DESIGN.md) §7-§10.


#### r190 — a STREAMED cache takes the sparse decode arm

**What it is.**  A window below the depth the run actually reaches makes the tail of every KV read a PCIe read
instead of a VRAM read, so the *dense* QSA decode arm — which reads the whole used extent every step — becomes
the wrong arm there, while on a resident KV it is the right one (VRAM is ~10x the link).  The arch policy only
knew **depth** (`qsa_dense_decode_until`), never the cache's placement.  `llama_kv_cache::is_streaming(n_kv)`
(and the context accessor) answers "a window is active and the used extent has passed it" — or "this cache is
pooled" (this block's pool) — and `qwen4exp_kv_streams()` skips the dense decode arm when it holds.
`LLAMA_QSA_DENSE_DECODE_STREAM=0` restores the pre-r190 behaviour.

**Worth** (Flash-Next GSQ-IQ3_XXS, `-ncmoe 48`, q8_0, 1 GPU, `-n 400`, 2 reps, ±0.2 %): with a windowed KV a
streamed cache decodes **+34.3 %** at 102 899 depth (23.42 -> 31.43 t/s) and **+47.3 %** at 180 035
(16.51 -> 24.31); a resident KV is unchanged (`853 77a40bf40be1` with the switch on and off), and the arena on
the streamed arms was 25 338.3 / 22 701 MiB.

**Purity.**  This is a decode-ARM choice, i.e. a different attention regime: a *streamed* cache's greedy text
differs from the old dense-arm text by construction (`GREEDY-PURITY.md` §45/§63), while a **resident** cache is
byte-identical (`853 77a40bf40be1`).  Prefill is untouched (always QSA), so the prefill-logit gate is
unaffected.  Gate it with the text identity of the two resident arms plus a streamed arm's sparse-vs-default
identity.

#### r193 — Goal C: the MTP draft window, and the reserve that makes it pay

The MTP draft context's KV is a sliding window instead of `-c` cells.  r193 made it **the one knob in this block
that was on by default**, on the premise that it "measures non-negative where it is granted".  **r247 refuted
that premise and turned it off by default** (see the r247 amendment at the top of this block): it measures
non-negative only *below the window's depth*, and −9.7 % on a `-sm tensor` split past it.

* `--spec-draft-kv-window` (r246; the `LLAMA_SPEC_DRAFT_WINDOW` env var before it): **`0` is the default since
  r247** (a full `-c` draft cache, byte-identical to a build without the feature) — a window the request
  outgrows costs MTP decode: **−9.7 %** measured on a `-sm tensor` split at ~105 k tokens
  (`benchmarks/2026-11-10-mtp-draft-window-depth.md`).  `auto` = **the cap or nothing** -- `min(65536, ctx)`
  cells, and where that would not leave one batch of room below every sequence's own context the window is
  **declined** (logged) rather than lowered; `N` = that many cells **per sequence** (floored at one ubatch,
  declined when it cannot fit).  `auto` and `N` are a conscious opt-in.  The r193 sizer (a quarter of the
  context clamped to `[32768, 65536]`) is what r246 replaced.
* **The ring is the shipped reclaim**, not a new allocator: `llama_kv_cache::find_slot` already reclaims a
  cell more than `n_swa` behind, and `set_input_kq_mask` reads *this cache's* `n_swa`, so `hparams` (shared
  with the target) is untouched.  The derived kq mask stays valid as well — its predicate compares each
  cell's **position**, not its index, so a recycled cell reports its new one.  (The `wip` design note listed
  that as a hazard; it is not one.)  **Since r248 it is a true ring** as well: reclaim by position frees
  nothing when a batch's positions do not advance (an M-RoPE image chunk), so a truncating window cache may
  also evict the sequence's oldest cells — issue #297, and see the r248 amendment at the top of this block.
* **MTP only, and only an embedded MTP head** (qwen3.5/3.6/3.8).  A separate MTP draft GGUF (qwen4exp /
  Flash-Next) keeps its full cache and its flat reserve — its draft model's path is not known where the
  reserve is derived, so that case is deliberately left alone.
* **The reserve is what makes it worth shipping.**  An embedded MTP head has no GGUF of its own, so the slab's
  draft reserve was the flat 3584 MiB and the freed VRAM never reached the arena.  With the window active the
  reserve is now derived from the model's own metadata with the weights zeroed (they are the target's) and
  the KV sized by the window: **aux 3.50 -> 0.76 GiB, arena +2.8 GiB**.  An un-windowed run keeps the flat
  constant exactly, and a *declined* arena preflight now re-evaluates when the smaller real value arrives
  instead of latching on the load-time estimate.
* **`--fit`:** the draft part of the fit's margin is the derived reserve (`common_draft_reserve_estimate`), so
  a windowed MTP head is budgeted at its real size; the load-time arena preflight still books the flat
  constant (the model metadata is all it has), which is the conservative direction and is why the preflight
  re-evaluates.
* **The window is per SEQUENCE, and a UNIFIED cache is sized per sequence (r200, issue #264).**  With
  `--kv-unified` the one draft cache holds every sequence, so its cell count is
  `(win + one batch) x n_seq_max`, capped at the context; a `win + n_ubatch` cache was shared by all of them
  and a second sequence had no cell left to place a batch in once the first had filled the window.  A
  per-stream cache (`--no-kv-unified`) already sized each stream separately and is unchanged, and
  `n_seq_max == 1` (every `llama-cli`/`llama-bench` run) sizes exactly what it did before.
  `llama_spec_draft_kv_cells()` is the one geometry function — the cache, the slab's draft reserve and
  `common`'s "is a window active" test all call it, so a reserve can never under-charge an allocation.  The
  window is **declined**, not lowered, when `win` per sequence does not fit the context (a smaller window
  would save one batch of cells per sequence and mask the drafter's newest cells to do it).  Gate:
  `scripts/gate-spec-draft-window.sh`.

**Measured (1 GPU, one R9700, `-n 2000`/`-n 3000`, static depth 3, interleaved).**

| arm | arena | residency | decode | drafts |
|---|---|---|---|---|
| 35B-A3B Q8_0 `-ncmoe 48 -c 262144` q8_0 KV, 51 433-token prompt, window 0 | 20 910 MiB | 64.1 % | 111.2 t/s | 1995/3011 |
| the same, `auto` (65536) | **23 715** | **72.7 %** | **113.7** (+2.2 %; +2.8-4.9 % at `-n 2000`) | 1995/3011 (**identical**) |
| the same, `W=32768` (truncating) | 23 715 | 72.7 % | 110.3 at `-n 2000` (+1.7 %) | 1308/2071 |
| dense 27B UD-Q4_K_XL `-c 102400`, Protocol A `-n 3000` | — | — | layer 71.9 -> 72.1, tensor 72.6 -> 72.5 (neutral) | 2083/2747 all four |

Prefill +3.4 % on the arena arm.  **Purity:** target greedy text byte-identical across off/auto/4096, and
plain == draft-mtp == draft-mtp(W=512) at `-c 16384` with a 5256-token prompt and 3000 generated tokens
(10 158 chars, `sha=99b267e8dc3e`) — constant cell reuse moves no token.  The standard 27B Q8_0 prefill-logit
point reads 0.000000 / 100.000 % on the shipped tree (the change is decode-only by construction: every path
is gated on `ctx_type == MTP`).

**Gates on a windowed draft:** `gate-park-idle-slots.sh` (35B, `-ncmoe 48`, `-c 65536`: 3 park moves, park ==
lazyoff on A-D), `gate-ckpt-reuse.sh` (4B, `-c 131072`: draft cache 33 280 of 131 072, keep/eager arms
differ as required), `gate-state-pipe.sh` (35B, `-c 65536`: all five arms) — all PASS with `MTP draft KV
window = 32768 cells` in the logs.  Release gates: `validate-set.sh` 16/16 + tree equality, per-block build,
and the MTP Protocol A arm above.

**r194 — three corners the r193 release hit in practice.**  Found by running the released build against
Flash-Next (qwen4exp, `-ncmoe 48`, `-c 262144`, the pool) in a configuration battery:

* **The pool is now capped at the cache.**  `LLAMA_KV_REGION_POOL=1000000` used to allocate a 12.4 GiB device
  pool of 250 000 pages on a 262 144-cell context (65 536 blocks).  Pages past the cache's last block are never
  claimed, so the request is clamped to the cache's cell count: the same arm now takes 3264 MiB / 65 536 pages,
  which is the most it can use.  A small context is clamped the same way (`-c 8192` -> 2048 pages, the whole
  cache).  Requested sizes below one decode band are still floored to the band, and a non-page-multiple is
  still padded.
* **The draft KV window no longer sizes a SEPARATE draft's reserve.**  Flash-Next's MTP head is a `-md` GGUF
  whose draft context keeps its full `-c` cache, but the reserve estimate applied the window to it anyway:
  921 MiB derived where the honest number is 1566 (kv 217 instead of 862) at `-c 262144`.  That is the
  under-charge direction the reserve header warns about.  The window now enters the estimate only for a
  `shares_model` draft, i.e. the embedded-head cache `create_memory` actually windows (35B stays at 776 MiB).
* **The VRAM cliff needs a bigger outside cushion, and that is a config fact, not a code change.**  At
  `-c 262144` on a 32 GiB card with experts on the host, the then-default slab headroom (768 MiB on one GPU) is
  one hipBLASLt workspace short: the first *prefill* fails with a hard `hipBLASLt out of memory` while the
  server stays healthy.  `GGML_CUDA_SLAB_HEADROOM_MIB=1536` is 3/3 requests clean (arena 19.12 instead of
  19.88 GiB), and `ROCBLAS_USE_HIPBLASLT=0` is the other way out at up to -15 % decode.  **r206 raised the slab
  headroom default to 1280 MiB on one GPU** (block 10), so a fresh install no longer needs the env var here.
  Documented in `ENVIRONMENT.md` §1.3.

**The battery's other verdicts (all as designed, no code change):** pool + `LLAMA_KV_RESIDENT_CELLS` declines
("the windowed KV is already active"); `LLAMA_KV_SPILL_RAM_PCT=1` declines loudly ("no room for the mirror")
while `=0` (no cap) enables; `-np 2` without `--kv-unified` declines (single stream required) and **with**
`--kv-unified` it is eligible and text-identical to the pool-off arm on both a short and a 4 194-token prompt
(0 verify mismatches, two concurrent requests); `--fit on` with `-c 0` sizes and runs; q4_0 and bf16 KV both
work (108 / 385 MiB pools); `-c 8192` pools the whole cache; and a run without MTP is unaffected.  One
pre-existing failure is *not* ours: `-nkvo` with host experts (`-ncmoe 48`) aborts in
`ggml_backend_sched_copy_input` (`GGML_ASSERT(id >= 0 && id < n_expert)`) with the pool off, with no
speculation, and on the released r191 binary too.  Filed as `TODO` #129.

**Goal A's `auto` policy is P1 — the recommendation (maintainer, 2026-10-31, `TODO` #122; the arena keeps
winning the VRAM, and the arena half of Goal A needs a numeric `W`).**  P2 (unconditional arena-first) was
rejected — a fit cannot know the run's depth and a `W` 35k cells below it costs 11-26 % — and P3 (an explicit
per-token spill budget) is parked until measured.  Decision record:
[`../archive/work/kv-residency/A2-MIXED-BACKING.md`](../archive/work/kv-residency/A2-MIXED-BACKING.md) §3.7.14.

**r196 — the attendance pool's mirror grows on demand (`TODO` #123).**  The mirror used to be one
`cudaMallocHost` of the cache's whole cell-indexed size at creation (3264 MiB at `-c 262144` q8_0, 1632 at
131072), so a short run in a big `-c` pinned the whole context in non-swappable RAM.  The buffer type now
reserves one page-aligned `mmap` range and pins 1 MiB units with `cudaHostRegister` as the cell watermark
reaches them (host and device see the same UVA pointer, so every host path still works on `tensor->data`); a
unit is never unmapped, every write grows first (a state restore included), and a read above the pinned extent
is refused loudly.  `grow_regions()` drives it through the same padded `n_kv` the window uses.  Windows keeps
the one-shot pinned allocation.  `LLAMA_KV_POOL_MIRROR_UNIT_MIB` (default 1) is the grow unit.  **Parking on a
pooled cache declines to the server's save-and-clear fallback**: a park packs to the top of the cache, so
growing the mirror to its destination would pin the whole context again (the park gate reports a declined park
as a legitimate PASS and `park == lazyoff` still holds).  Measured: **72 MiB pinned of 3264** at `-c 262144`
and a 5 298-token prompt, **1296 of 1632** at 103k (used extent 1281).  Text is byte-identical to r194 on the
grown 103k arm (`834 263da53898a3`) and 5.3k (`332 dd1981213373`); `LLAMA_KV_POOL_VERIFY=1` 0 mismatches; a
fresh-process slot-file restore (525 MB state) restores 5313 tokens and prefills 4 with the same text;
park/ckpt/state gates PASS; `LLAMA_KV_SPILL_RAM_PCT=1` declines and pins 0; `--fit` still charges the full
mirror to the host bucket (it cannot know the run's depth).

**r200 — the draft window is granted per sequence (issue #264).**  See the per-sequence bullet above.
Reported on `--kv-unified -np 2` (dense 27B, `-c 262144`, `-ctk/-ctv q8_0`): after slot 0 held ~100 k tokens,
every request on slot 1 answered HTTP 500 `decode() failed: failed to process speculative batch` with
`W decode: failed to find a memory slot for batch of size 1024` in the log; `--spec-draft-kv-window 0`
(then `LLAMA_SPEC_DRAFT_WINDOW=0`) passed.  Cause: 66 048 cells = 65 536 (sequence 0's window) + 512, and that 512-cell tail is where sequence
0's own ring writes, so sequence 1's first batch had no contiguous run — `find_slot`'s SWA reclaim frees a
cell by its OWNER's position, so an idle sequence's cells are not reclaimable by another.  The cache is now
132 096 cells for that config (`(65536 + 512) x 2`), still 130 048 cells short of the full `-c` mirror.
The reserve estimate (§r193) now also charges `n_seq_max` streams for a **per-stream** (`--no-kv-unified`)
draft cache — it charged one stream, under-charging by `(n_seq_max - 1) x (win + n_ubatch)` cells
(35B-A3B `-ncmoe 40 -np 2 -c 8192`, window 1024: 3 072 cells reported on both arms now, 1 536 on the
per-stream arm before).
Reproduced and gated here with a forced 8192-cell window (before the fix: HTTP 500 on slot 1, draft cache
8 704 cells) and with a 1 024-cell window in the new gate: 6 requests over 2 slots (both rings wrapping,
prompts re-prefilled by swapping them between slots, then re-used from cache) are **byte-identical to
`--spec-draft-kv-window 0` on every step** with identical draft acceptance (17/36, 23/23 per prompt).
`plain == draft-mtp == draft-mtp(W=1024) == draft-mtp(W=0)` at `-c 16384` (876 chars, `sha=8c8fd395402f`).
Concurrent 2-slot decode with the window active also passes (2 x 64 tokens), and `-np 6` at `-c 8192`
**declines** the window (per sequence it cannot hold a batch) and runs both slots with no window.
`validate-set.sh` 16/16 (tree `c6c2f03d`), the re-cut tip is `2ed3997f5`, prefill-logit **0.000000 / 100.000 %**
(build `2ed3997f5`); record `benchmarks/2026-11-01-spec-draft-window-264.md`.

## Block 15 — the UMA GTT expert store: an APU's MoE expert set served from ONE registered region (`-lme` sizes it)

> **r375 note (GitHub issue #368):** the iface member this block appends (`moe_cache_residency`) gains its third
> out-parameter, `gather_read`, the cumulative host bytes the device gather has moved.  The row lives here because
> this block writes those positional lists last; the why is `INVARIANTS.md` r375 and the selector is block 12's.

> **r369 note (promotion of `archive/work/flash-next-prefill/`):** four things from the campaign land here because their
> preimage is this block's text — the GTT preflight/`report_locked` comments that named the retired
> `moe_cache_stage_ready` query, the residency-mirror drift check beside the GTT census, and the **positional
> initializer row lists** (`.gtt_store_arena_min`, the `slab_stage_*` rows and the trailing `stage_release` /
> `moe_cache_residency` rows in the CPU, RPC, Meta and CUDA ifaces).  The rows belong to the LAST block that writes
> those lists, which is this one: appending a row earlier would reorder the list against the rows blocks 12-15 add,
> and the final tree would differ from the validated one.  The mechanisms are block 09/10's.
>
> **r275 amendment (issue #306):** the RESOLVED-layout census's local was named `near`, which `<windows.h>` defines as
> an empty macro -- a hard Windows HIP compile error at `moe-expert-cache.cu:2716/2718/2721`.  Renamed `near_mirror`
> (no-op elsewhere).  The GTT prefill-stream debug line's `used_experts` is now `%lld` with an `int64_t` cast, and the
> meta/CPU/RPC backend and device initializers list the fields appended through this block (all `nullptr`/`NULL`).

> **r273 amendment: the DISCRETE host pool's placement, exchange guard and budget provenance live here too**, because
> `moe-expert-cache.cu` is the one file both tiers share (so this is also where the per-block note belongs).
> Four changes, all measured (`WORKLOG.md` 261112.009):
> 1. **The one-shot PLACEMENT read is O_DIRECT whatever `--load-mode` says** (`pool_mirror_bulk_fill_locked`,
>    `MOE_HOST_POOL_BULK_DIO=0` = the buffered A/B).  A buffered `pread` materialises the file's pages in the page
>    cache and then copies them into the pool, so filling a covering pool doubled the footprint: page-cache
>    high-water **+33.7 GiB buffered against +3.9 GiB direct** on a 32 640 MiB mirror, for 4.9 s against 6.8 s.  The
>    expert tensors stay MAPPED (they are the pool-backed master), so the second copy cannot be `fadvise`d away.
>    r215 built the path for O_DIRECT; r262's transport mirror silently made it follow `--load-mode`.  `--load-mode`
>    still owns the DEMAND-read transport.
> 2. **`host_pool_t::demote_ok` gates the arena exchange.**  The demote is one contiguous D2H of a whole expert, so a
>    `-sm tensor` split (each device owns a slice) can never express it -- 766 758 declines out of 766 758 attempts --
>    yet the exchange was "engaged" and **retired the pool's copy of every expert it promoted** with nothing to refill
>    the vacancy: 792 321 retirements against 52 704 slots, 701 706 refills, h=0.3473, 0 evictions, and a 1-1.2 GB/s
>    disk stream during decode.  `g_sink_need_slot` (declared to make this demand-driven) was written 3x and read 0x.
> 3. **Budget provenance**: an explicit absolute budget (`-lme N`, `MOE_HOST_POOL_MIB`) is honoured in full and is not
>    scaled by `MOE_HOST_POOL_RAM_PCT`; a derived one (`-lme auto`'s resolution, FRAC/COV) is.  The mirror/near-mirror
>    classification now runs AFTER the clamp (it used to report "MIRROR / exchange INERT" for a pool clamped to
>    95.3 %), and one RESOLVED-layout WARN reports coverage, shape, exchange state and budget class.
> 4. **Irreversible pins are headroom-gated**: `MOE_HOST_POOL_PREWARM_RESERVE_MIB` (defer a pool that cannot be placed)
>    and `LLAMA_LAZY_MLOCK_RESERVE_MIB` (decline an `mlock`/`mlockr` populate that would not fit, leaving the table on
>    the on-demand path = `--lazy-mode auto`).  `-lme`'s CLI refusal is now at 100 % of MemAvailable, not 90 %, with
>    the numbers in the units the operator typed.
> Gate: `scripts/gate-host-pool.sh` grows `tsplit`/`tsplitnosink` (2 devices, `-sm tensor`) -- the single-GPU arms
> could never reach the geometry -- and passes **48/48**.

**What it is.**  On an integrated GPU there is no host-expert tier (r236 refuses `-ncmoe`/`--host-experts` there)
and upstream disables the expert cache outright, so a MoE model whose expert set exceeds RAM cannot run.  Block 15
adds the tier that can: ONE anonymous region (`mmap` + `MADV_HUGEPAGE`, `hipHostRegister(Mapped|ReadOnly)` once,
`mlock`'ed, sliced per `(tensor, expert)`) that the GPU reads in place at 230-233 GB/s.  **`-lme N|auto` sizes it** --
the same flag, units and heat ranking as the discrete host-expert budget, i.e. the one command line that carries
across -- and the **shape follows the budget**: a budget that covers the whole expert set **places** it (static, no
eviction); a budget below it takes the **arena** (the store is the cache's slot storage, the expert tensors stay as
holes in the read-only model mapping, LFRU residency serves every read, a miss is one buffered `pread` into the
vacated slot).  `-lme` is also the opt-in for **streaming**: a >RAM model runs on whatever `RLIMIT_MEMLOCK` allows,
and one whose weights do not fit RAM is **refused at load** (0.2 s, with the fix) rather than left to swap.

**What it contains, in order:** the region + its device buffer type + the load-time fill (`gtt-store.cuh`-backed
`gtt_store_*` in `moe-expert-cache.cu`); `plan_gtt_expert_store()` in `src/llama-model-loader.cpp` (size from `-lme`,
the lock policy, the shape decision, the MTP head pinned outside the budget, the one-store-many-loads rule); the
arena seam (`try_arena()`, `alloc_table_locked`, `free_arena_backing`) with the expert tensors as mapping holes and a
forced mapped load; the fills on block 12's adaptive host-read transport, with the buffered arm reading straight into
the arena slot (`fill_slot_from_host`); the RDNA3_5 UMA transport start arm; and the prefill stream
(`moe_cache_prefill_stream` + the `ggml_backend_i` hook + the scheduler call site) that fills only what is not
resident, coalesced and read in parallel.

**Knobs and defaults:** `-lme` is the size and the streaming opt-in.  Kill switches: `MOE_EXPERT_GTT` (`0` = no store,
the previous behaviour byte for byte), `MOE_EXPERT_GTT_RO`, `MOE_EXPERT_GTT_MLOCK`, `MOE_EXPERT_GTT_PREFILL`,
`MOE_EXPERT_GTT_FILL_DIRECT`; override: `MOE_EXPERT_GTT_ARENA` (tri-state, unset = the budget decides); tuning:
`MOE_EXPERT_GTT_PREFILL_READERS` (8); diagnostics: `_GTT_PREFILL_VERIFY`, `_GTT_PREFILL_FAULT`, `_GTT_PREFILL_DEBUG`.
`ENVIRONMENT.md` §20 is the catalogue.  **`MOE_EXPERT_CACHE_TOUCH` is a documented no-op on this tier** (every miss
fills -- the pageable mapping is not a GPU-readable cold source), asserted by the gate rather than assumed.

**Purity / correctness.**  The store changes *where* the bytes are, never *which*: same-seed greedy text is identical
in every arm across six models (`627b2ebd7792`, `f586785d7183`, `9ccf62ed39c3`, `ee95c45231c3`, `347f9f6f715f`,
`9b259759672f`), the prefill-logit gate reads mean KLD **-0.000000** / same-top-p **99.990 %**, and the coalesced
spans are byte-compared against the model mapping (`MOE_EXPERT_GTT_PREFILL_VERIFY=1`) on both models.  The MTP/nextn
head is pinned at full residency and never evicted (the census asserts 0 head evictions), for the embedded head and a
separate drafter.

**Measured (r263, `halo` gfx1151 unless stated):** a **123.45 GiB model runs on a 123 GiB box**; registration
26 ms/GiB at a 19 GiB extent with 100 % huge pages; `-lme 6` == 6 144.0 MiB and `auto` == the whole set (0 evictions);
the buffered fill straight into the slot **+15.6 % decode warm** and the RDNA3_5 UMA start arm **+13.7 % warm /
+56-67 % on a >RAM model**; prefill streaming **+63-67 %** on a >RAM model (41.3 % of the used bytes read, 58.7 %
served from the store) and neutral on a fitting one.  **Discrete side (3x R9700 gfx1201): inert by measurement** --
zero GTT census lines with the envs forced on, `-lme` still the host-expert budget, `scripts/gate-host-pool.sh`
**42/42**, pool throughput within noise.

**Gates.**  `scripts/gate-uma-experts.sh` (16 arms, 40 checks: text identity across the arena/placement/fault/lock/
cold/no-host-buffer arms, the arena non-vacuity census, both shape directions, the `-lme`-absent refusal, the
prefill read-byte fall and the "no fill worker" answer), `scripts/gate-prefill-logits.sh` (a prefill-path change),
`scripts/gate-host-pool.sh` on a discrete box, `scripts/check-gpu-faults.sh`, `scripts/gate-per-block-build.sh`,
`scripts/validate-set.sh`.

**Scope and limits (recorded, not implied).**  Linux only, integrated GPUs; on a discrete GPU the code is
unreachable by `prop.integrated` (measured).  **Multi-device is untested** on both sides (the APU box has one GPU;
the discrete check is `GPU=0`), and the **MTP four-axis protocol** is still owed for the decode-affecting stages.
The store's sizing for a *separate* drafter's head is parked (a `common`/`--fit` term, `TODO` #104's area, not a
loader change).  The lock policy still refuses a >RAM model on a clamp that covers the RAM shortfall but cannot fund
one slot per table -- relaxing that is a separate change with its own arms.

**r265 amendment to block 15 -- the prefill span plan is the USED set, and its census counts what it reads.**
`moe_cache_prefill_stream()` planned its coalesced reads from "`map[e] < 0`", but `map[]` holds a slot only for an
expert that is **both routed by this ubatch and resident**, so a "missing run" was really a run of *not (used and
resident)* -- it fetched every expert the ubatch does not use, and those bytes were counted only when they happened
to be used, so the census reported a span average *below* one expert (1.02 MiB against a 2.06 MiB floor: the tell).
The run set is now `used[e] && missing(e)`, and `g_pf_span_bytes` is accumulated from each span's real length
instead of the used bytes it served.  Measured on `halo` (122B-A10B Q5_K_XL, `-lme 75`, arena 241/256 slots/table):
a **38-token** prompt plans **684** spans / 61 ms of reads instead of **8550** / 10 031 ms (**prompt eval 3.2 ->
26.6-29.7 t/s**), and a **24 576-token** prefill plans 10 353 instead of 23 985 (**+9.6 % prefill, 499.9 -> 547.7
t/s**), with the used/read/arena-D2D census byte-identical in both arms (`read 24 486.7 MiB` = 4.7 % of used).  Text
is unchanged (`58fba7e8b027`, streaming vs `MOE_EXPERT_GTT_PREFILL=0`), `gate-uma-experts.sh --quick --no-ram`
**29/29**, prefill-logit **-0.000000 / 99.990 %**.  A *wide* prefill cannot validate this class (used ~= all makes
the wrong set nearly the right one) -- the exposing arm is a short prompt.  The **discrete host-pool tier does not
have it** (its `prs_host`/`gprs_host` are complete two-tier maps; measured on `soar`, staged reads track the
per-table complement, not the prompt width), so nothing changed there.  The per-pass D2D copy of the resident used
set that remains is `TODO` #317 / [`archive/work/prefill-in-place-arena/`](../archive/work/prefill-in-place-arena/README.md).
Record: `benchmarks/2026-11-11-gtt-prefill-span-set.md`, `WORKLOG.md` 261111.036.

**r266 amendment to block 15 -- the prefill band is served IN PLACE out of the arena (`TODO` #317).**  The arena
tier is only partly resident, so above the decode/verify band it staged the used set into the scheduler's split-input
copy, D2D-copying every *resident* used expert out of the store on every pass: `O(used)`, not `O(missing)` --
measured 30 060.5 MiB of copy against 1 578.6 MiB read for a 38-token prompt.  The prefill band now takes the same
slot-remap path the identity tier got in r258: admit the used-and-missing experts, publish the slot-remapped ids for
the whole `n_used x n_tok` routing, and let `MUL_MAT_ID` read the arena -- **0 copies + the miss fills**.  Admission
follows a three-rung ladder, in policy order: an **empty** slot; one of this table's **landing** slots (the coldest
`slots/16` seeded slots, a SOFT reserve -- seeded like any other, so a cold start pays no extra read and decode may
use them); then a resident **this pass does not route**, coldest by the decode heat prior.  A slot the pass ROUTES is
never reclaimed, which is the arm's hard bound (`|used| <= slots`); a table that cannot be served in place is
declined WHOLE and keeps the scheduler's copy, i.e. the wide band at `-ub 4096` on a 78 %-resident arena is exactly
inert (3 paired runs, 0 difference).  Measured on `halo`, text identical in every arm: **Q8_0 122B `-lme 90`** (the
>RAM model, 200/256 slots) 250-token prompt **50.8 -> 54.0 t/s prompt eval (+6.3 %)**, decode +5 %, MTP acceptance
identical, `arena D2D 40 535 -> 0 MiB`; **Q5_K_XL `-lme 75`** (241/256) **25.0 -> 32.9 t/s (+32 %)** small and
**123.2 -> 158.3 (+28.5 %)** at 250 tokens, wide 24 576 tok **+4.5 %**.  The arena is byte-identical with and
without it (`arena=78239.3`/`94248.0` MiB in both arms); the cost is the remap staging `n_used x -ub` per table
(**+34 MiB** at `-ub 4096`) plus 1 byte per slot.  The coalesced read engine it fills through also fixes the
`O_DIRECT` span-alignment defect (P2a) for both prefill arms.  Gates: `gate-uma-experts.sh` **36/0** with a new
`inplace` arm, prefill-logit **-0.000000 / 99.990 %** (the first cut failed it at 0.1157 / 87.3 % -- rung 2 could
recycle a *routed* landing slot; the rule now holds on every rung), a NEW `gate-prefill-server-slots.sh` (two slots,
one decoding while the other prefills: text identical, decode not slower) and MTP acceptance identical.  Record:
`benchmarks/2026-11-12-prefill-in-place-arena.md`, `WORKLOG.md` 261112.001.

**Record:** `archive/work/apu-expert-gtt/` (README §0 the shape, §5 sizing, §6 the trap list, IMPLEMENTATION P0-P6,
MEASUREMENTS §13-§27, the probes, and the campaign's own gate).

**r270 amendment to block 15 — ONE front-loading policy for both expert tiers (`TODO` #318), and the prewarm's fill
order.**  Both tiers began with a bulk fill at sizing (the arena from the persisted heat prior + the prompt tally,
`apply_heat_seed_locked`/`apply_prefill_seed_locked`; the discrete host pool from `pool_prepopulate_locked` and
then `pool_rerank_from_heat_locked`), and r266's in-place prefill band raised the question of whether that fill can
be LAZY now that a prompt's own used set is admitted on the pass that needs it.  It is now ONE knob,
`MOE_EXPERT_SEED`, because the question is shared — and the measured answer is **`eager`** (the default, = the
pre-r270 behaviour): the fill is not a fixed cost, it is the *prefetch* the demand path would otherwise pay inline.
`auto` (defer a tier that holds a SUBSET, place a tier that covers its tensor — the APU policy ported verbatim) and
`lazy` (defer everything) ship as measured arms.  Numbers (`benchmarks/2026-11-12-expert-seed-policy.md`), all
arms text-identical: **discrete pool 32 GiB / 40 GiB set** (`soar`) prompt eval **0.88 s -> 7.24 s** with decode
flat and the same 45-46 GiB of storage reads in both arms; **discrete MIRROR pool** `lazy` TTFT 13.6 -> 18.7 s, prompt
eval 0.68 -> 8.01 s and decode **49.2 -> 40.0 t/s** (a covering pool with holes stands the device remap's cold
source down; `auto` is inert there at 13.30 s / 49.44 t/s / remap served); **APU GTT arena** (`halo`, `-lme 70` of a 79 GiB set) TTFT 47.8 -> 29.0 s but decode **11.7 -> 4.8
t/s** and +70 GiB read over a 250-token answer (a 32-token answer is 12 % cheaper, which is the whole window).
The second half is the item's real cost: the bounded pool's prewarm issued its fills in RANK order — a random walk
over a 40 GiB GGUF — and `MOE_HOST_POOL_FILL_ORDER` (r231's rule, `offset` = file order) now governs the prewarm as
well: **12 546 -> 7 774 ms** for the same 42.7 GiB and the same set (3.67 -> 6.25 GB/s), **TTFT -20 %**, whole run
-13 %, decode unchanged, text byte-identical.  Gates: `gate-host-pool.sh` **42/42**, `gate-prefill-logits.sh`
**0.000000 / 100.000 %**, `gate-uma-experts.sh --quick --no-ram` on `halo` **36/0** (and the r269 binary vs
`MOE_EXPERT_SEED=eager` on this build is byte-identical text / identical hit rate / 1.1 % decode, i.e. the shipped
default moves nothing on gfx1151).  Record: `benchmarks/2026-11-12-expert-seed-policy.md`, `archive/work/expert-seed-policy/`,
`WORKLOG.md` 261112.006.

**r277 amendment to block 15 -- the PLACEMENT READ QUEUE (and the pool-base alignment shift it exposed).**  Every
placement fill is a work queue drained by the reader pool block 15 already had: the host pool's load-time prewarm
(`pool_prepopulate_locked`), its one-shot band re-layout (`pool_rerank_from_heat_locked`), a covering mirror
(`pool_mirror_bulk_fill_locked`) and this block's own GTT arena SIZING seeds (`apply_heat_seed_locked`,
`apply_prefill_seed_locked`).  A placement fill has no decode latency to lose and its whole work list is known
before the first read, so it runs at depth; a DEMAND miss cannot (its next read is not known until the routing
arrives), and that stays the scheduler item in `archive/work/host-pool-demand-overlap/`.  r273's transport rule is
extended with it: **the placement read is O_DIRECT whatever `--load-mode` says, and `--load-mode` /
`MOE_HOST_POOL_DIO` decide only the DEMAND transport** -- the prewarm had been left on the demand transport, i.e.
filling through the model mapping, measured **1 183 MiB/s** cold against **6 103** for the same bytes read from
the file.  Numbers (cold, same-seed text byte-identical in every arm): O_DIRECT depth 1 -> 8 on a 576 KiB read
**2 219 -> 6 937 MiB/s** (the drives plateau at ~6.8 GiB/s SN7100 / ~14 GB/s SN8100), host-pool prewarm
**2 694 -> 6 103** and mirror **4 471 -> 6 640** on the 91 GiB box, mirror **5 674 -> 13 555** and prewarm
**3 296 -> 11 185** on the PCIe-5 box (whole run -29 % / -40 %), GTT arena seeds on `halo` **17 152 -> 33 189**
MiB/s (page-cache-served there, so a latency/fault-parallelism win).  The block also carries the pool-base
alignment shift that makes the mirror ONE aligned window instead of an aligned-bounce plus a full memcpy
(`base_alloc`/`POOL_PLACE_ALIGN`: `base` is congruent to the GGUF tensor offset; 8 751 vs 5 674 MiB/s at depth 1),
and a dead-code/warning cleanup of block 09/12/16 leftovers (6 unused functions, 6 write-only census counters, one
sign-compare; no behaviour change -- the slot-map occupancy invariant moved onto `pool_slot_assign_locked` and the
"nothing evicts, so no per-slot drain" rationale onto the `TODO` #87 note).  One new env var, `MOE_EXPERT_FILL_QD`
(tuning, default `8`; `1` is the depth-1 A/B).  Gates: `gate-host-pool.sh` **54/54** with a new `qd1` arm
(`MOE_EXPERT_FILL_QD=1`) and a new `bulkbuf` arm (`MOE_HOST_POOL_BULK_DIO=0`), plus census checks that the queue
really ran (the mechanism must be LIVE, not merely benign -- the text is identical either way), `gate-uma-experts.sh`
**38/0** with the seed-queue census asserted, prefill-logit **0.000000 / 100.000 %**.  Record: `WORKLOG.md`
261113.003, `INVARIANTS.md` (r277).

**r284 amendment to block 15 -- the lock policy tests the number the CACHE accepts (`TODO` #319).**  The `-lme`
lock policy decided "can this clamp still stream, so can this model run" against `arena_min` (one slot per expert
table) -- but `moe_cache_preflight_store()` declines any store below its own **floor** (2048 MiB), so a clamp in
`[arena_min, floor)` passed the loader's test, was declined by the cache, and the load was then refused as *"the
arena is unavailable on this device"* with the advice to pass `-lme`, which the operator had already done.  The
floor is now a backend answer (`ggml_backend_dev_gtt_store_arena_min` → `moe_cache_gtt_arena_floor()`, one
definition), the streaming test is `max(arena_min, floor)`, and the refusal names the constraint that binds with
the number to raise.  No new environment variable, no default moved, and it is inert on a discrete device (no
IGPU answers, so `arena_need == arena_min`).  Measured on `halo` (gfx1151): `Qwen3.5-122B-A10B Q8_0`, weights
126 403.0 MiB against a 101 669.6 MiB fit cap, one slot per table 459.6 MiB, floor 2048 MiB -- `-lme 1` refuses
naming the floor and the 2048 MiB to raise to (r283 said "the arena is unavailable on this device"), `-lme auto`
under a 1 GiB `ulimit -l` refuses naming the 21 741.3 MiB shortfall, and **`-lme 3` runs**: arena 3072.0 MiB,
144 tables / 864 slots, 864 direct buffered fills at 4158 MiB/s, text produced.  Gates: `fork-refresh.sh` re-cut
(tree `39ad82e0e`), `validate-set.sh` green, `gate-per-block-build.sh --fast --changed-from 6a4af82e2` (block 15,
18 s), coherence identical on this box (4B 1 GPU `a77fa8c1107a`, 3 GPU tensor `eab86065e67e`).  Record:
`WORKLOG.md` 261114.005, `INVARIANTS.md` (r284).

**r337 amendment to block 15 -- the ARENA arm's master is the model mapping (GitHub issue #347).**  Since
r294 a tier with holes keeps its host-expert master in the read-only model mapping, whatever `--load-mode` says.
The APU ARENA arm set `host_experts_store_arena` and cleared `host_experts_plan_done` (it has no pinned tier to
balance), so `host_expert_master_mapped()` -- which required a plan -- read false and `llama-model.cpp` allocated
a **pageable copy of the whole expert set** instead: `ROCm_HostMap model buffer size = 18662.00 MiB` against an
18 662.5 MiB set on `-lme 4` (35B-A3B), peak `RssAnon` 23 649 MiB, and the WARN "host expert master is not
file-mapped (load mode without mmap)" printed even with `--load-mode mmap`.  The arena's forced mapping was
necessary but never sufficient: since r294 `use_mmap` only decides how bytes are READ.  The arm now records every
expert table (trunk + MTP/nextn head) in `host_experts_holes`, and `host_expert_master_mapped()` /
`host_expert_is_hole()` accept `host_experts_store_arena` as a hole source, so one predicate still decides and
the `mlock` exemption (TODO #333) follows.  Measured after: per-range host-pointer buffers over the mapping
(176/144 MiB), peak `RssAnon` **4 987 MiB**, text identical (`627b2ebd7792`); the reporter's shape (Flash-Next
GSQ IQ3_XXS, 40 925.6 MiB set, `-lme 28 --load-mode mmap --lazy-mode on --fit off`) loads at 29 542 MiB and
produces `ffed60de47ae`.  Two census lines that named the discrete pool on this tier (the pageable-master line
and `host pool PLACEMENT reads`) now say the arena / stay silent.  Blocks 00-14 are byte-identical, `MOE_EXPERT_GTT=0`
/ a declined arena / whole-tensor placement are untouched.  Gates: `gate-uma-experts.sh` 49/0,
`gate-prefill-server-slots.sh` 3/3, prefill-logit -0.000000 / 100.000 % (arena arm) and 0.000000 / 99.990 %
(default point).  Record: `WORKLOG.md` 261121.016, `INVARIANTS.md` (r337).

**r344 amendment to block 15 -- the arena's PINNED mapping transport is NAMED (issue #347 follow-up).**  The
arena's read transport is `--load-mode`'s decision like any other (`ENVIRONMENT.md` §19): `mmap` / `mmap+mlock` /
`mlock` **pin** it to the model mapping, so every arena miss is a `memcpy` out of the pageable mapping and the
expert pages enter the page cache as **MAPPED** pages.  The tier's own memory-tight warning required
`planned_pool > 0`, and the arena has no host pool, so the one shape it exists for ran silently.  It now also
fires for `g_gtt_arena && transport == map`, names the arena budget and the set, and says `--load-mode buffered`
keeps the mapped master and fills straight into the slot (`auto` falls to it on a stall).  Measured on `halo`
(gfx1151, 44 GiB `MemoryMax`, no swap, the 40 925.6 MiB GSQ-IQ3_XXS expert set, `-lme 24`, a 5 298-token prompt +
64 greedy tokens, cold page cache): `mmap` **216.7 t/s prefill / 9.7 t/s decode**, 17.4 GiB of MAPPED GGUF and
16.54 M refaults; `buffered` **265.4 / 18.6**, 0.7 GiB and 4.04 M; `auto` **255.4 / 18.0** (1 switch, 3.4 GiB
mapped); `dio` **205.6 / 15.7**, 3.3 GiB of cache and **0 refaults**.  `-lme 28`: `buffered` **314.6 / 21.5**,
`dio` **291.8 / 20.4**.  The direct slot fill reads at 4 668 MiB/s where the mapping arm's bounce reads at 1 482
MiB/s; `dio` uses the bounce/staging path at 1.9 GiB/s and its prefill spans read 3.65 GiB/s O_DIRECT against 6.9
GiB/s buffered, which is why the zero churn does not make it the fastest on this drive.  **`dio` is valid on the
ARENA arm** -- the arena force-maps the model as its fill master, so `--lazy-mode on` stays active -- and its edge
is the drive's O_DIRECT latency (an SN850X-class controller is cheaper than this box's Crucial T500), so the
choice between it and `buffered` is a measured crossover, not a rule.  The same transports all read 614 chars
`sha=96533be7cb80`.  Log-only: no default moved, no byte of a read changed.  Gates: `gate-uma-experts.sh`
**54/0** (the new `mapwarn` / `bufferedwarn` arms: the warning must fire for `mmap` and must not for `buffered`,
and each arm must take the transport its load mode names; every text arm still `4f29f1e4a4d6`), `validate-set.sh`
green.  Record: `WORKLOG.md` 261122.004, `INVARIANTS.md` (r344).

## Block 16 — the server's prompt admission policy (the fair share, `-ib`, the skew, the duty cycle)

> **r380 amendment 1: a request that PINS `id_slot` onto an EMPTY slot now asks the prompt cache for its prompt.**
> `server_slot_sched::select()` took the pinned slot and left `update_cache = false` (upstream's shape), so the prompt
> cache was never consulted — and an empty slot has no cells of its own to reuse, so its whole prompt was reprocessed.
> It is reachable in the DEFAULT configuration: a unified cache that runs out of room saves the least recently used idle
> slot and clears it (`try_clear_idle_slots`), and the agent that comes back to its own slot then prefills from zero
> (measured on r379: **42 397 tokens in 7.47 s**, where a restore reads 1 944 in 0.48 s).  A pinned slot that HOLDS a
> prompt keeps `update_cache = false` on purpose — its cells are reused by the common-prefix path, and
> `update_prompt_cache()`'s save would be a multi-gigabyte host copy per request — and an empty slot's save is a no-op,
> so the arm costs nothing.  Found while re-verifying PR #380 (block 12's r380 amendment); the same reproduced arm is
> in `archive/work/idle-clear-first/logs/r379-r380/`.
>
> **r380 amendment 2 (a defect this release's server suite found): the `WAIT_OTHER` child check runs BEFORE the
> prompt-budget gate.**  `share_prompt_budget()` deliberately leaves a waiting child out of the share (it adds no
> tokens until its parent's shared prefix exists), so the child's budget IS 0 and the gate swallowed the very wait it
> exists to report — upstream's own `tools/server/tests/unit/test_systemone.py::test_systemone_shared_prompt` counted
> **0** waits where it expects 2 per request.  The arm was already red on stock r379 (same 0), which is how it was
> found: it is invisible to `check-offline-tests.sh` (C++ ctest only).  No tokens moved — a waiting child returns
> either way — so this is ordering, not arithmetic.  With it: `unit/test_systemone.py` + `unit/test_rerank.py` +
> `unit/test_kv_keep_only_active.py` **103/103** green.

> **r377 amendment (contributor PR #372, `briansp2020`): the reserve's own limit — a reply that outgrows it now ends
> with a LENGTH STOP instead of an HTTP 500, and it is DEFAULT ON (`LLAMA_SERVER_KV_FULL_STOP=0` is the kill switch).**
> r365's admission is a PRE-LAUNCH veto, so it cannot bound a reply; the limit was written down (`MANIFESTS.md`'s
> block-16 row) and the reporter filed the follow-up that closes it.  `kv_full_check()` runs at the top of
> `pre_decode()`, before the batch is built: the generating slots' next tokens (1, plus `common_speculative_n_max()` for
> a slot that speculates) must fit in `llama_n_ctx()` minus every slot's `prompt.n_tokens()`.  Idle slots are saved to
> the prompt cache and cleared first (the same `try_clear_idle_slots()` the decode retry calls); if that is not enough,
> the GENERATING slot that has generated the most ends with `truncated = true` and `STOP_TYPE_LIMIT` — `stop_type`
> `"limit"`, `finish_reason` `"length"` on the OpenAI endpoints, and in a stream every delta has already been sent,
> because the token it produced was streamed when it was sampled.  The step's prompt tokens are then bounded by a
> SEPARATE fill limit (`n_batch_fill` = the decode tokens plus the cells left, idle slots' cells counting as room) so
> the batch always fits and is never split — `n_batch` keeps its meaning for the checks that reject a request, and the
> split below the MTP verify width is what raised `speculative batch index N is not inside the current sub-batch`.
> Off while an `n_cmpl` parent or child is processing (they share prefix cells through `seq_cp`, which the per-slot sum
> would double), inert without a unified KV cache, and a prompt still prefilling keeps the cells it holds.  Measured
> (r377, `-c 8192 -np 4 -kvu`, one R9700, Qwen3.5-4B-Q8_0, reserve 512, two ~3.4 k-token prompts with 3000-token
> replies): both **500** -> one `200 trunc(ated)` after 708 tokens and one `200` with all 3000; with `--spec-type
> draft-mtp --spec-draft-n-max 3` the stock failure is `speculative batch index 4 is not inside the current sub-batch
> [0, 4)` and the amendment reads the same two 200s; the kill switch reads the two 500s again; with
> `LLAMA_SERVER_KV_ADMIT=0` a pair whose prompts together exceed the context answers one truncated reply (very short —
> 17 tokens in one arm, because the prompt that keeps prefilling holds the cells) plus one complete reply instead of
> two 500s.  The cut moves no token: at the same `-c`, the same pinned slots and the same two prompts, the truncated
> reply was a **byte-exact prefix** of the same pair decoded 64 tokens short (9395/9395 chars) and the reply that
> survived was byte-identical to it (9047/9047).  Gate: `scripts/gate-kv-admit.sh`'s `full`/`full0`/`fullfit`/
> `fullstream` arms (`MANIFESTS.md` gate 46).  Variables: `DIAGNOSTIC.md` §29.

> **r374 amendment (GitHub issue #382): the generated docs are regenerated.**  Block 14's
> `--kv-attendance-pool` argument list had to be reordered for `test-arg-parser` (the shorter legacy spelling
> first, the order the help printer assumes), and the three generated files print that list, so
> `tools/{cli,completion,server}/README.md` read `--kv-region-pool, --kv-attendance-pool`.  This is the last
> OFFICIAL block that touches `common/arg.cpp`, which is where a regeneration is folded (never the temporary
> `0300`); no other line of the three files moves and `scripts/check-gen-docs.sh` is green at the tip.

> **r365 amendment (contributor PR #370, `briansp2020`): the SAME policy now also decides whether a task is
> admitted at all — and the decision is the scheduler's, not a new defer site.**
> The block's fair share divides the *step*; it never asked whether the whole request fit the cache.  With a
> unified KV cache (the **default** server: `-np -1` = 4 slots, `kv_unified = true`) the server launched every
> request that found a free slot, so two prompts whose sum exceeds the context both prefilled until the cache was
> full and then **decode** failed: the retry loop can only clear *idle* slots (`try_clear_idle_slots` skips a
> processing one), so it halved `n_batch` to 1 and answered **HTTP 500 "Context size has been exceeded."** (with a
> speculator, "speculative batch index N is not inside the current sub-batch").  Measured on r364 in **0.8 s** at
> `-c 8192 -np 4 --kv-unified` with two ~4.8 k-token prompts (Qwen3.5-4B, 1 x R9700): both 500, versus both 200
> with the same two texts as when each runs alone.
> **Where the decision lives.**  `server_slot_sched` gains an injected `admit` oracle (`std::function<bool(const
> server_task &)>`) and `server_slot_plan` gains a `why` (`none` / `no_slot` / `no_capacity`).  `select()` asks the
> oracle **once, before a candidate is chosen**, so the predicate is a whole-request go/no-go and the scheduler
> learns nothing about cells, reserves or margins; a refusal travels the existing `plan.id_slot == -1 → defer`
> path, so there is **no second defer site**, `pop_deferred_task()` and `/metrics`' `n_tasks_deferred` cover it for
> free, and a prompt pinned to an idle `id_slot` is refused by the same path.  The server context owns the
> accounting (`kv_admit_ok()`): each running slot is charged `max(its prompt, its task's tokens)` plus a reply
> reserve, and **idle slots are not counted** (the launch path parks and then clears them for want of room, so an
> idle slot never has to be waited for) nor is a realtime slot waiting for audio (it is `is_processing()` but holds
> no batch work — counting it would refuse a task no release could make room for).  With nothing running a task is
> always admitted, so a prompt that fits the context on its own is never starved.
> **The reserve** is `min(n_ctx / n_parallel, n_ctx_slot())` cells — the per-sequence share a *non-unified* cache
> would have given each slot — capped further by the request's own `n_predict`; `LLAMA_SERVER_KV_ADMIT_RESERVE`
> overrides it.  `LLAMA_SERVER_KV_ADMIT=0` restores the pre-r365 server exactly.  The startup line states both
> (`KV admission: on, reserve = 2048 cells/request, unified = true`) and each refusal is one INFO line with its
> numbers, which is the non-vacuity reading for an A/B.  Inert without `--kv-unified`, and for a parent task
> (`n > 1` completions) and a prompt that alone exceeds the context — documented limitations, not bugs.
> **A wake, and a defect it exposed.**  A release wakes exactly one deferred task, so a task that is re-offered and
> refused again would wait for an unrelated request: `update_slots()` now re-offers one deferred task when **no**
> slot is processing (that condition is what makes it provably spin-free: with nothing processing the popped task
> is always admitted, so the loop makes progress).  That made a **pre-existing** shutdown hole ordinary: a task in
> the deferred queue was never launched, so nothing ever answered it and `server_http_context::join()` waited on
> its HTTP worker — a SIGTERM with 3 deferred tasks never returned (stuck in HIP's teardown; the stock "no free
> slot" deferral escaped it only because the release path launches the task and then aborts it).  `server_context::
> terminate()` now answers every deferred task (`take_deferred_tasks()`) and aborts the running slots, so the
> process exits in 0.1 s.
> **Gate:** `scripts/gate-kv-admit.sh` (`MANIFESTS.md` gate 46) — fit (no deferral, text == the kill switch),
> overlap (both 200, deferred, serialised, and each answer **byte-identical to the same prompt run alone**, the
> deferred request re-prefilling all 5246 tokens), the `LLAMA_SERVER_KV_ADMIT=0` control (**both 500** — the gate
> fails on the pre-amendment server, verified with `--self-test`: 12 failing checks), four-way drain, the reserve
> census (`n_ctx/n_parallel` and both overrides), non-unified inertness, SIGTERM with a pending deferred queue, and
> the no-spin/log-storm arm.

> **r329 amendment (docs, no behaviour change): the generated help documents are regenerated.**  Block 16 is the
> last OFFICIAL block that touches `common/arg.cpp`, so it owns the regeneration of the three files
> `llama-gen-docs` writes: `tools/cli/README.md`, `tools/completion/README.md`, `tools/server/README.md`.  They
> had been stale since **block 02** — every option the delivery adds afterwards was missing from the delivered
> docs (`--kv-window`, `--kv-attendance-pool`, `-lme`/`--host-experts` and the APU GTT wording, `--wmma-verify`,
> `-ib`, `--spec-draft-mtp-vocab`, the `-ncmoe`/`-ncmoed` LAST-N wording and `LLAMA_HOST_EXPERTS_FROM_END`,
> `--load-mode buffered`, the `mlock`-is-residency text, `relaxed-tensor`, `LLAMA_LAZY_BUF_MB`), i.e. a consumer
> reading the shipped `tools/cli/README.md` could not see the delivery's own flags.  `scripts/check-gen-docs.sh`
> is the check that makes a repeat loud: run it on the tree you are about to cut.

New block at **r301** (`TODO` #339): the code was folded into block 12 at r300 and moved out here when the
maintainer's deferred structure decision was taken.  **Why an official `0016` and not a `03xx`:** the policy is
settled and gated (two gates, one with a `--self-test`), it is now a *default-on* product behaviour rather than a
moving experiment, and `03xx` means "expect to drop it".  Nothing else moved: blocks 00-11 and 13-15 are
byte-identical to r300, block 12 loses exactly these hunks, and the applied tree is identical once `0016` lands.

**What it owns.**  `update_slots()`' batch assembly, and nothing else: `share_prompt_budget()` (water-filling
max-min share of `n_batch - (decode tokens)`, a one-token floor so starvation is impossible at any
`n_parallel`), `LLAMA_SERVER_PREFILL_FAIR` (kill-switch, **on**), `-ib N` / `--interactive-batch-size` (the
per-step cap, **`-1` = one `n_ubatch`**, `0` = off; env `LLAMA_ARG_INTERACTIVE_BATCH_SIZE`, with
`LLAMA_SERVER_PREFILL_CHUNK` as the deprecated alias -- see the r306 amendment below), `LLAMA_SERVER_PREFILL_SKEW`
(**1**, a shortest-remaining weighting) and `LLAMA_SERVER_PREFILL_DUTY` (**16**, up to `K-1` decode-only steps
before a prefill step, capped in TIME by the last prefill step's own duration).  The `-lv 4` census prints all of
them at startup.  `ENVIRONMENT.md` §22 is the variable catalogue; `archive/work/session-scheduling/` is the r300
design record and `archive/work/prefill-duty-cycle/` is the r301 duty-cycle record; `archive/work/prefill-chunk-adaptive/`
is the r306 amendment's record (§7 there is the promotion; the host-expert coverage gap it left open,
`TODO` #344, was closed at r310 -- `INVARIANTS.md` r310).

**r306 amendment — the cap is a CONTENDED bound, and it is an option.**  r300/r301 applied the chunk to **every**
step, including a step that carries no decode work, where it bounds nothing: on the field shape that cost
**1454 vs 3036 t/s** for the same 65536 tokens (nothing decoding), i.e. half of uncontended prefill for a bound
nobody was waiting on.  The cap now applies only while some slot is in `SLOT_STATE_GENERATING` (the slot state,
not `batch.size() == 0`: slots that cannot batch together still serialise, so a generating slot can be left out
of a step while a decoder is in fact waiting); with nothing decoding the step takes the whole `-b` window,
shared max-min fairly, so **the number of concurrent prompts is irrelevant**.  A wide step can never carry a
decode token -- the decode token is added before the budget is computed -- so a decoder's first contended step is
already chunk-bounded.  Promoted from the env variable to `-ib` / `--interactive-batch-size` in the same change
(`LLAMA_SERVER_PREFILL_CHUNK` keeps working as the deprecated alias, one WARN; the option wins if both are
given).  Measured (one R9700, 4B Q8_0): the default and `-ib 512` both prefill a lone 8401-token prompt in
2048-wide steps (18 x 512 -> 6 x 2048), the same text byte for byte; with a decoder generating, the prefilling
slot's step list is **identical to r301** (511 x 9, 486, 511, 1, 4) at the same wall time; four concurrent ~7k
prompts with nothing decoding go 177 slot-steps / 4.89 s -> **46 / 3.40 s**; and on Flash-Next with host-resident
experts at `-b/-ub 16384` a small cap costs **683.7 vs 1885.8 t/s** (2.76x) while at `-b/-ub 512` it is free --
the carrier is the ubatch width, not the step count.  Gates: `gate-prefill-fairness.sh` (its lone-prefill arm
went from -2 % to -0.4 %) and `gate-prefill-duty.sh` (the r301 numbers reproduced: 16 -> 137 tokens, 2.17x
stretch), both PASS on the promoted tree.

**The two measurements that decide it.**  The fair share fixes *prompt versus prompt* (a 7-token prompt behind a
13.2 k one: **1.94 -> 0.31 s**, decoder ITL **334 -> 79 ms**), and the duty cycle fixes *prompt versus decode*
(a decoder sharing a server with a prefill: **16 -> 137** decode tokens on the dense 4B, **46 -> 200** under
`draft-mtp n3`, **9 -> 109** on a streamed host-expert shape), each with a bounded prefill stretch.  Both gates
are in `MANIFESTS.md` (30 and 31).  **What the duty cycle is not:** it is not a throughput win on a shape whose
per-step cost is dominated by a fixed term (a pooled/streamed KV), where the time cap collapses the burst to one
or two steps and the prefill stretch is what is left; the gate reports that shape as "no room to improve"
instead of pretending.

**r373 amendment — the share is of the PASS's budget (contributor PR #376, `@briansp2020`).**  Each pass of
`share_prompt_budget()` took a slot's share out of `budget`, the budget the earlier slots of the *same pass* had
already spent, instead of out of `budget_before` -- the pass's own budget that the loop already keeps for its stop
check.  So the first slot of the rotated order got `2/3` of a two-prompt window: with a 2048-token budget the
one-token-each phase leaves 2046, the first slot took 1023, the second 511, and the pass closed at **1365 + 682**
(a simulated four-slot window reads 748 / 560 / 421 / 316).  The `slot_next` rotation still alternates which slot
leads, so the **cumulative** split and every end-to-end number were already even: measured 2026-11-27 on one
R9700, 4B Qwen3.5 Q8_0, `-np 2 -b 2048 -ub 2048`, two fresh 22797-token prompts, the default tree finishes both at
7.15 s (3278 / 3234 t/s) and the amended tree at 7.01 s (3309 / 3309 t/s), i.e. no throughput to recover.  What the
amendment buys is the split the block documents (`INVARIANTS.md` r373): the `-lv 5` census reads `1024` / `1024`
on every pass instead of alternating `1365` / `682`, which is also what makes `LLAMA_SERVER_PREFILL_SKEW` mean what
it says -- a 4:1:1 weight on a 2048 window is 1365 / 341 / 341, where the running budget read 1777 / 147 / 123
whenever the skewed slot came first.  The sums are unchanged (a pass's shares add up to `budget_before` exactly),
one prefilling prompt is unchanged (`budget_before == budget`), and a slot that needs less than its share still
returns the difference to the pool for the next pass.  **Gate:** `scripts/gate-prefill-fairness.sh` grew a HARD
`share split` check -- the per-step census on its own fresh `-lv 5` server, requiring >= 80 % of >= 4 co-batched
steps to divide the pass's budget evenly *and* place tokens in both slots.  Measured: **15/15** on the dense 4B arm
and **15/15** on the streamed host-expert arm (Flash-Next IQ3_XXS, 2 GPU `-sm tensor -ncmoe 47`,
`MOE_EXPERT_CACHE_MIB=8192`, single-request text identical), **3/15** (median ratio 2.00) on the same binary with
the fix reverted -- the control that proves the check rejects the defect -- and **0 %** on the `FAIR=0` slot-order
fill; `--self-test` still rejects the unfixed build.  Record: `archive/work/share-budget-r366/`.

## Block 17 — TQ1_0 / TQ2_0 (ternary) weights on the GPU (new at r356, contributor PR #358)

TQ1_0 (1.69 bpw) and TQ2_0 (2.06 bpw) are the ternary types a `BitNet` b1.58 model and its conversions use.
`ggml-cuda` had no path for either: `supports_op` refused them, so with `-ngl 99` the weights stayed in host memory
and the **CPU backend ran every matmul** — a TQ model decoded at ~11 t/s on a box with three R9700s.

**What it owns.**  `tq.cu` + `tq.cuh` (new), `common.cuh` (the TQ1_0 trit decode and the `tq_census`), `convert.cu`
(+ `dequantize.cuh`: the fp16/fp32/bf16 dequantise rows), `getrows.cu`, `mmvq.cu` (one predicate: TQ never takes
mmvq), `ggml-cuda.cu` (`supports_op`, the `MUL_MAT` dispatch, the census at teardown, and the decode-width
`graph_optimize` reorder) and one fusor in `ggml-cuda-try-fuse.cu`.  Nothing outside `ggml/src/ggml-cuda/` is
touched, so the other backends keep refusing the types exactly as before.

**The contract: bit-identical to the CPU backend's AVX2 path.**  This is the block's whole design, not a nice-to-have:
a 2-bit weight multiplied by a Q8_K activation has no dynamic range to spare, so a "close enough" GPU result is a
different model.  `ggml_vec_dot_tq{1,2}_0_q8_K` is reproduced exactly — src1 is quantised to Q8_K as
`quantize_row_q8_K_ref` does (the float `+12582912.f` rounding trick, no contraction), each 256-value block's integer
dot is split into the CPU's **eight 32-bit lanes** (lane L takes the values whose index mod 32 is `4L..4L+3`, minus
the Q8_K `bsums` of values `32L..32L+31`), each lane is accumulated over the blocks with **one unfused mul and add**
by `y.d*x.d`, and the eight lanes are summed in `hsum_float_8`'s order.  The disassembly is the evidence for the last
point: a Release clang/GCC `ggml-cpu` emits `vmulps` + `vaddps` for the CPU's `_mm256_add_ps(_mm256_mul_ps(...))`
and **no `vfmadd`** in either function, so `fmaf` in a kernel is a 1-ULP-per-block difference — invisible to every
hash and every greedy text, visible only as a nonzero NMSE on every `k > 256` (`GREEDY-PURITY.md` §109; the
submitted patch shipped it, and this block carries the fix).

**The kernels.**  Decode (one src1 column) is a vec kernel where every thread block quantises src1 into shared memory
itself (no separate quantise launch), eight threads per weight row, one per CPU lane; with `GGML_CUDA_TQ_FUSE`
(default on) one launch also takes the Q, K and V projections (and `graph_optimize` moves V/K directly behind Q so
they are adjacent — same nodes, one stream, so the values are those of the separate ops), gate + up + SWIGLU
(computed as the GLU kernel computes it), or a matmul + its residual ADD.  2..16 columns take a small-batch `dp4a`
kernel; larger batches on **RDNA4** take an int8 WMMA kernel (one K = 32 MMA per block and CPU lane, the accumulator
starting at minus the lane's Q8_K sum, 16x16 output tiles read straight from global memory into the WMMA registers),
with TQ1_0 converted to TQ2_0 first (the same trits, the same `d`); every other arch, and a TQ1_0 weight that is not
contiguous, stays on the small-batch kernel, which takes any batch.  `GET_ROWS` dequantises 4 values a thread through
the shared dequantise helpers, so the same code serves f16/f32/bf16.

**Knobs** (`DIAGNOSTIC.md` §25): `GGML_CUDA_TQ=0` is the kill switch — the types are refused again and the pre-block
behaviour returns (the CPU backend runs them); `GGML_CUDA_TQ_FUSE=0` takes the decode fusions and the `graph_optimize`
reorder away; `GGML_CUDA_TQ_CENSUS=1` prints, once per device at teardown,
`TQ_CENSUS dev= mul_mat small= mma= get_rows= vec= vec_fused=`.

**Measured** (one R9700, gfx1201, ROCm 10.2, `llama-bench -fa 1 -p 512 -n 128 -r 3`, mean t/s, against
`GGML_CUDA_TQ=0` = the CPU backend, i.e. r355's behaviour): Llama3-8B-1.58 TQ2_0 pp512 **4177 vs 258**, tg128
**181.5 vs 21.8**; TQ1_0 pp512 **3693 vs 99.5**, tg128 **198.2 vs 16.1**.  The same-seed greedy text is identical in
all three arms (default / `TQ_FUSE=0` / `TQ=0`) on both models, at a 64-token and a 200-token generation, on 1 GPU
and on a 3-GPU `-sm layer`/`-sm tensor` split.  A non-TQ model is untouched: Qwen3.5-4B Q8_0 pp512 8306 → 8325,
tg128 105.04 → 104.97 (noise) and byte-identical text on 1 GPU and 3-GPU `-sm tensor`; the 35B-A3B Q8_0 host-expert
shape byte-identical on 3 GPUs.

**Gates.**  `scripts/gate-tq.sh` (MANIFESTS gate 42): the op oracle **with NMSE** (61/61 `MUL_MAT`, 16/16
`GET_ROWS`, and every one of the 305/84 reported errors exactly 0, with the fused-accumulation failure diagnosed from
its `k=256`-vs-`k>256` split), the three-arm text identity on both models, the census (the path ran, the fusions
fired, and `TQ=0` leaves all five counters at 0), and the default-path neutrality hash.  A release also owes the
ordinary ladder — block 17 touches block 10's dispatcher, so `gate-lora-fusion.sh` and `gate-prefill-logits.sh` are
in the release's gate set.

**Provenance.**  Contributor PR #358 (`@overdoingism`), one `git am` file cut against r353, integrated as a block at
r356 with the accumulation fix, the contiguity decline and the restated claims; its campaign record (what was
measured and what was refused) is [`../archive/work/tq-hip/`](../archive/work/tq-hip/README.md).

**The gfx1100 arm (r372, `TODO` #381 closed).**  The r356 cross-arch matrix was gfx1201 + gfx1151; `fingon`
(gfx1100, RX 7900 XTX) went down mid-session and came back for r372, so the owed arm ran on the release tree
(tip `5e844cbc6`) with the gate's own command: **12 passed / 0 failed**.  `MUL_MAT` **61/61** and `GET_ROWS`
**16/16**, every one of the 305/84 reported NMSE values **exactly 0** (so the bit-identity to the CPU's AVX2 path
holds on a second arch, not just gfx1201); one text per arm on both models at the shallow and the 200-token
generation; the census non-vacuous (`small=2652 vec=262 vec_fused=324`, and `0/0/0/0/0` under `GGML_CUDA_TQ=0`);
`mma=0` by design (gfx1100 has no RDNA4 int8-WMMA kernel, so the small-batch kernel takes every batch).  Rate,
`llama-bench -fa 1 -p 512 -n 128 -r 3`: pp512 **1510.4 vs 195.6** and tg128 **230.2 vs 12.3** t/s against the
CPU-backend arm.  The neutrality arm was skipped (`--dense-ref ''`, as the row said): gfx1100 has no recorded
dense reference, and the gfx1201 + gfx1151 arms already cover it.

**Not covered:** `MUL_MAT_ID` (a TQ MoE keeps its experts on the CPU backend, so a ternary MoE half-runs on the GPU —
the model's own output layer may also stay on the host, as `models/bitnet.cpp`'s `tok_embd` FIXME does), draft/MTP
decoding with a TQ model, the **CUDA (nvcc) build** of `tq.cu` (only HIP is compiled here; the `#pragma clang fp
contract(off)` is clang-guarded and `TQ_FMUL`/`TQ_FADD` fall back to `__fmul_rn`/`__fadd_rn`, and `-use_fast_math`
flushes subnormals, so a CUDA build's bit-identity is unverified), and a CPU reference other than x86 AVX2 (the
oracle *is* the AVX2 path; an ARM build accumulates in another order).  A TQ1_0 prefill also converts the weight it
is about to read, which costs one extra TQ2_0 copy of it per distinct layer size in the pool (~16 MB on an 8B
model) — measured inert at the rates above.

## The two-arm server — WITHDRAWN FROM THE DELIVERY AT r352 (it was block `0017` from r346 to r351; the official
## number 17 is REUSED by the TQ block above from r356, exactly as `0101`'s was reused after r288)

The two-arm server is **not in `patches/`** and is **not part of the delivery** as of **r352**.  It is
releaseable, and its open issues (a GPU page fault on the cache-disabled host tier that reproduced with
the pair OFF, an abort at a request boundary on a qwen4exp shape, and the two-arm features themselves)
have not been settled, so it was withdrawn rather than shipped.

* It lives in [`../beta/prefill-decode-arms/`](../beta/prefill-decode-arms/README.md) as one optional
  candidate; apply it with `scripts/apply-all.sh --include-beta` (never by default).
* `release.json` recorded **17 official blocks** (`n_blocks`, prefix `v17-`) from r352 until r355; from r356 it
  is 18 (`v18-`) because a different block 17 — the TQ block above — took the number.
* The block's full per-block reference (what it contains, its knobs, its measured numbers and its gate
  ladder) moved verbatim into `beta/prefill-decode-arms/README.md` at r352 — this set no longer carries it.
* Its gates (`gate-arms-spec.sh`, `gate-draft-ctx.sh`, `gate-arms-soak.sh`, and the block-17 rows of
  `MANIFESTS.md`) are **beta-only** from r352: they are not release gates and nothing in `patches/` needs
  them to be green.
## Block 0300 — `-sm relaxed-tensor` for the MoE amax arches (**TEMPORARY**, expect removal)

> **Status: temporary, local, and NOT a supported feature of the delivery.**  This block exists so `flint`,
> `mellum` and `mistral4` can run `-sm tensor` today.  It relaxes a split-state rule upstream deliberately
tightened (PR #31081) and is expected to be **replaced or dropped** when upstream lands a real fix — the
> delivery is not committing to this mode.  Nothing else in the set depends on it: deleting patch `0300`
> restores exactly the r136 tree, and `-sm tensor` keeps upstream's strict behaviour either way.
> Read the limitations before using it; treat it as a stop-gap, not as a feature.

**Why upstream refuses.**  `llm_graph_context::build_amax_src1_f16()` (`src/llama-graph.cpp`) gives the MoE
down projection a per-`[expert, token]` rescale: it takes the max of the whole matmul row
(`ggml_pool_1d(abs(cur), POOL_MAX, k = s = n_ff_exp)`), divides `cur` by a power of two derived from it, and
multiplies the down-projection result back by the same value to restore f16/Q8 headroom.  Under
`--split-mode tensor` the MoE intermediate is split on axis 0 (`n_ff_exp`), so **no device holds a complete
row** and each one can only compute the max of its own slice.  #30861 handled `POOL_1D` by reporting the
result `MIRRORED`; that claim is false (the values differ), so #31081 removed the case and denied
`-sm tensor` for the three arches.

**What this block does instead of a blanket deny.**  A new split state,
`GGML_BACKEND_SPLIT_AXIS_PER_DEVICE`: same shape and element positions on every device, **its own values**
on each.  `handle_pool_1d` produces it for a whole-row `POOL_MAX` over an axis-0 split (anything else keeps
the old reject), `handle_bin_bcast` lets it be consumed elementwise and broadcast, and every path that would
copy, gather, reconcile or read it back **aborts with a message** instead of silently returning one device's
value.  `-sm relaxed-tensor` (`LLAMA_SPLIT_MODE_RELAXED_TENSOR`, `relaxed-tensor` in `--help`) is that
permission; every "is this the tensor path?" site goes through `llm_split_mode_is_tensor_like()`.

**Why it is exact, and the one piece that is easy to get wrong.**  The reduce point must stay **after** the
per-device undo, i.e. each device applies its own `e` to its own partial and only then is the cross-device
sum taken.  That is the delayed-reduce MUL-chain in `ggml_backend_meta_graph_compute`, and it only works
because it accepts `PER_DEVICE` next to `MIRRORED`; if it stops matching, the all-reduce lands on the
`mul_mat_id` output and **one device's `e` is applied to the summed result**— wrong, and invisible whenever
every `e` happens to be 1 (which is the common case: the shipped divisor is 1024, so `e > 1` needs a row max
above 1024).  Given the ordering, `e` is a power of two and `e_local <= e_global` (a local max cannot exceed
the global one), so the scaling commutes with the sum and each device keeps at least the reference's f16
headroom.

**Cost.**  Zero VRAM: the weights are placed exactly as `-sm tensor` places them (Flint Q8_0, 39.39 GiB:
95.1 % is the expert tables, which stay split — 20.66 GiB/device at 2 GPUs, 14.42 GiB at 3).  The only
per-device tensor is the rescale factor, `[1, n_expert_used, n_tokens]` per MoE layer, in the existing
compute buffer.

**Limitations — do not read this block as general `-sm tensor` support.**

| limitation | detail |
|---|---|
| not bit-identical everywhere | exact on RDNA/HIP (Q8_1's block scale is `max/127`, so a power-of-two factor passes through). A backend whose in-kernel `src1` rescale is **non-linear** (Vulkan's clamp-into-fp16-range, #30656) sees genuinely different values. Not validated outside ROCm |
| no `-ncmoe`/expert-cache arm | the MoE expert arena still refuses tensor-like modes, so `relaxed-tensor` inherits that (as `tensor` does) |
| `mellum`/`mistral4` unvalidated | enabled by the same change, no model on hand. `mistral4` was denied *before* the amax rescale, so it may still hit an unrelated unsupported path |
| no MTP/draft coverage | no draft was run against these arches under this mode |
| it is not a purity claim | the mode is *permitted*, not *promised*: `PER_DEVICE` is an assertion that the graph consumes the tensor only in the sound way, and any other consumer aborts |

**Validation (r137).**  Flint Q8_0, 2× R9700: `-sm relaxed-tensor` runs at 77.9 t/s generation vs 59.5 for
`-sm layer` (short decode-only run, not a depth-16384 measurement), greedy text **byte-identical** to
`-sm layer` and to itself at 3 GPUs.  With the amax divisor forced to 1 (so `e != 1`), an instrumented pool
kernel confirms each device pools its own 256-wide slice and the per-device maxima differ on ~half of the
~185 calls per run, and the text still matches `-sm layer` exactly.  A non-amax arch (Qwen3.5-4B) is
byte-identical under `tensor` and `relaxed-tensor`, so the mode is a no-op without the amax node;
`ggml_pool_1d` has exactly one producer in the graph, so the state is unreachable from any other arch.
Purity notes: `GREEDY-PURITY.md` §58.

## Optional block 0101 — mixed K/V cache types (NOT in the default delivery)

The mixed K/V cache types (K `q8_0` with V `q4_0` / `q5_0` / `q5_1`, head 256 only) were **block 17** in
r287 and were moved OUT of the default set by the **r288 block-number re-org**, which gave them optional block
number **`0101`**.  They are no longer part of `patches/` and a default `scripts/apply-all.sh` checkout does not
contain them.

* the artifact, its sha256 / produced tree, the layouts it reaches and its measurements:
  [`../optional/mixed-kv/README.md`](../optional/mixed-kv/README.md)
* its gate (run on the OPTIONAL-applied build, not a default release gate):
  [`../scripts/gate-mixed-kv.sh`](../scripts/gate-mixed-kv.sh)
* the submission, the review and the original measurements: [`../archive/work/mixed-kv/`](../archive/work/mixed-kv/)

## Dated history

[`../archive/docs/patch-notes-history.md`](../archive/docs/patch-notes-history.md) — every amendment note
from `r1` to `r93`, including the pre-V2.0 block-by-block notes, kept verbatim because `WORKLOG.md` and the
campaign records cite it.

**r262 amendment to block 12 -- the host-read transport (`TODO` #306).**  A third per-expert read transport
(`--load-mode buffered`: a *mapped* master whose host reads are buffered `pread`s) and an adaptive `--load-mode
auto` that starts on the mapping and falls `map -> file -> dio` on a stall or a probe-fill A/B, one way by
decision.  `pool_available_ram_bytes()` became cgroup-aware (the pinned-pool ceiling was sizing against host RAM
inside a container), and the coalesced-span coupling is enforced: with `MOE_HOST_POOL_STAGE_SPAN=0` the buffered
arm is refused.  All three transports read the same bytes (greedy text `de81b28cab7d`; MTP acceptance identical to
five decimal places across arms).  Gate: `scripts/gate-host-read-transport.sh`; record:
`archive/work/host-read-transport/` + `benchmarks/2026-11-11-mtp-four-axis-host-read-transport.md`.
