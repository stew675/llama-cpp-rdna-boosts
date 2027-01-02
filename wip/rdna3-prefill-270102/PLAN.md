# PLAN — closing the RDNA3 (gfx1100) long-prefill gap

Read [`README.md`](README.md) and [`MEASUREMENTS.md`](MEASUREMENTS.md) first.  Every stage ends in a number, a
declared oracle and either a kept improvement or a recorded refutation.  Work on a campaign branch in
`~/llama.cpp` cut from `rdna-boosts`; never change delivery `patches/` or `main` code from this campaign without
the maintainer's explicit approval.  Re-read `AGENTS.md` (especially *Report findings before shipping*,
*ALWAYS ask before creating a new delivery patch block*, *TODO items need approval*, and the verification/
device-pin/`-lv` rules) before each session.

| stage | what | primary oracle |
|---|---|---|
| 0 | reproduce seed baseline, save instrumentation and profile summaries | numbers reproduce, both profiles comparable |
| 1 | existing-knob sweep + staging/overlap analysis on gfx1100 | per-chunk and staging timelines; exact text hashes with heatmap pinned |
| 2 | bit-identical micro-fixes: FWHT DPP, GDN tail row grouping, Q8_0 incremental gfx11 changes, routed MXFP4 tail tiling, RDNA4-only env hygiene | op test / KLD exact + 32K profile delta + greedy text |
| 3 | sparse attention partial-mask path (issue #719 residual) | `test-fa-causal` + sparse FA op perf + model KLD/text + 32K profile |
| 4 | gfx11 GDN KKT/scan parity | `test-recurrent-state-depth`, GDN/prefill KLD, 32K profile |
| 5 | indexer (`qsa_indexer`) gfx11 parity | `LIGHTNING_INDEXER` op matrix + `gate-nemochonk-prefill.sh` + KLD |
| 6 | host-expert staging bytes/overlap (PCIe-sensitive term) | `-lv 4` fill census, staging timeline, text/KLD/host-pool gates |
| 7 | combined validation, maintainer report, optional fold/archive | full delivery ladder on folded tree if approved |

Estimated profile budgets are in `MEASUREMENTS.md` §6.  The target is **not** to match every RDNA4 kernel (some
gaps are hardware/fragment-layout and RDNA3 is faster elsewhere); it is to recover enough of the 1.9 s matched
kernel gap (and, separately, the staging term) to bring the 32K prompt from ~2,470 t/s to ~2,800+ t/s.

---

## Stage 0 — baseline, harness and branch setup (FIRST SESSION)

**Goal:** make every later measurement comparable to the seed, with no code change.

1. **Check state.**  `git -C ~/llama-cpp-rdna-boosts status --short --branch`; `git -C ~/llama.cpp status
   --short --branch`; confirm delivery release from `release.json` and `~/llama.cpp` tip/tree.  Record if the
   release has moved since r745 (`v20-2836c22f3-r745`, tree
   `41253b24fa0e30aa77cf01f96af8065b3056202e`); if it has, rebase the campaign baseline onto the current release
   and note it.
2. **Create code branch only when code is needed.**  For a measurement-only session leave `~/llama.cpp` on
   `rdna-boosts`; for the first coding session cut `wip/rdna3-prefill-270102` from `rdna-boosts` and rebuild.
   Keep campaign docs/measurement scripts in this repo (commit/push them as campaign records).  Back up any
   code commits as `git format-patch <base>..HEAD` under `wip/rdna3-prefill-270102/patches/` (create the
   directory on first code session) and record the base/tip/tree in `HANDOVER.md`.
3. **Record hardware/link facts** in `MEASUREMENTS.md` §1: `lspci -vv` for the GPU link speed/width, ROCm
   version, free VRAM, RAM/CPU, H2D calibration line from `-lv 4`.  On `fingon` record whether the link is
   PCIe4 x16 vs the R9700's PCIe5 x16/x8 arms, because the host-expert staging term scales with it.
4. **Freeze anchors before changing anything:**
   * Text: NemoChonk MXFP4 short/8K greedy hash with `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, no
     `-lv`, extracted with `scripts/extract-generated.py`; record the exact prompt, `-n`, seed and hash.
   * Prefill-logit: record/verify a gfx1100 base for the NemoChonk MXFP4 point the gate supports
     (`scripts/gate-prefill-logits.sh`, `--kv q8_0 --ncmoe 32` or the canonical point; check
     `~/.cache/rdna-boosts/gates/` for the existing gfx1100 MXFP4 base and its `.meta` ROCm line).  If the base
     is stale, record a fresh one from the clean r745 gfx1100 build and note it; never use another ROCm line's
     base.
   * Profile baseline: rerun the 32K prompt on `fingon` (and a comparison R9700 arm if available and idle) with
     the seed command; save trace under `~/.cache/rdna-boosts/profiles/` and run
     `tools/profile_kernel_summary.py` into `results/`.
   * Per-chunk timing: capture the four 8192-token ubatch durations/timestamps (e.g. from `-lv 4` sparse FA
     census timestamps or a timeline profiler) so the cold first chunk is separated from steady-state chunks.
5. **Sanity-check the measurement environment.**  One GPU job at a time; pin `HIP_VISIBLE_DEVICES=0`; verify the
   remote box is idle before any comparison (a live server or another GPU process changes both VRAM arena sizing
   and PCIe contention); use `timeout`; keep all large outputs under `~/.cache/rdna-boosts/`.

**Exit:** `MEASUREMENTS.md` has a reproducible r745 baseline block with commands, hashes, prefill-logit base path
and seed/profiled 32K numbers; `HANDOVER.md` points to Stage 1.

---

## Stage 1 — existing knobs and staging/overlap analysis (no code change)

**Goal:** find free wins already exposed by knobs and understand the staging timeline before writing kernels.

1. **Prefill width / host-expert sweep on gfx1100 (idle box, 32K prompt):**
   * `-ub` / `-b`: 2048, 4096, 8192 (and `-ub 16384` only if memory allows; record arena size and warnings).
   * `-ncmoe`: 32, 36, 40; confirm which shapes fit 24 GiB and keep the arena above its floor.
   * `-lme mirror` vs `--host-experts pinned`; `--bimodal on/off`; record the `bimodal prefill arena: pinned N
     complete layer(s) ...` line for each.
   * `--load-mode dio` (runme default) vs `buffered`/`mmap` only as a read-transport sanity check; do not mix
     transport changes with kernel timing claims.
2. **Existing prefill-staging switches (text/KLD exact, measure only):**
   * `MOE_PREFILL_STAGE_USED`, `MOE_PREFILL_ZERO_COPY_L1`, `MOE_PREFILL_GATHER_STAGE_USED`,
     `MOE_HOST_POOL_STAGE_SPAN_PARALLEL`, `MOE_HOST_POOL_STAGE_BULK`, `GGML_SCHED_STAGE`, `GGML_SCHED_PIPELINE`,
     `GGML_SCHED_STAGE_SELECT`, `GGML_SCHED_SPLIT_AFTER_DOWN`, `MOE_HOST_POOL_STAGE_SPAN` as applicable.
   * Capture the `-lv 4` `prefill fills` line (`host_copies`, `BULK calls`, `host DMAs`,
     `prefill_zero_copy_l1` counters) and the stage/transport decision lines for every arm.  This is the
     measurement that tells whether Stage 6 should target bytes or overlap.
3. **Chunk/overlap analysis:** run one `rocprofv3 --runtime-trace` or `--hip-trace` on the 32K prompt and inspect
   whether host copies (`__amd_rocclr_copyBuffer` / `moe_cache_stage_kernel` / SDMA) run on the compute stream
   or a separate copy stream and whether they overlap the dense/routed kernels.  Record timeline gaps and the
   per-chunk `moe_cache_stage_kernel` share.
4. **Record the exact `I8` env effect on RDNA3** (`GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_MIN_T=1024` vs unset,
   same wrapper flags) so the "runme is slower on gfx1100" observation is reproducible and separate from any
   real change.

**Exit:** a table of knob effects (32K prompt t/s, staging bytes/time, exact text hash for text arms) plus a
go/no-go note for Stage 6 and a recommendation on the runme/default flags for RDNA3.

---

## Stage 2 — low-risk bit-identical micro-fixes

Each item is an independent commit on the campaign branch with its own A/B.  If text/KLD is not bit-identical,
stop and treat it as a Stage 3/4 family-switch candidate requiring the KLD record and maintainer decision.

### 2.1 FWHT warp shuffle via DPP XOR (`ggml/src/ggml-cuda/fwht.cuh`, maybe `fwht.cu`)

**Finding:** `fwht_cuda<64,float,false>` is 224.7 ms on gfx1100 vs 33.3 ms on gfx1201 (112 calls); overall FWHT
row is 233.7 vs 49.5 ms.  `ggml_cuda_fwht_warp` calls `ggml_cuda_shfl_xor` directly for every butterfly offset
(1,2,4,8,16) while the delivery already has `ggml_cuda_xor_lane<offset>` under `GGML_CUDA_DPP_XOR` for RDNA
wave32; the common-reduce comment guarantees the same partner, offset and order.

**Plan:**
* Replace only the in-warp butterfly lane exchange in `ggml_cuda_fwht_warp` with the DPP helper when
  `GGML_CUDA_DPP_XOR` is defined and the offset is one of 1/2/4/8/16 (keeping the fallback for other/short
  widths and non-RDNA arches).
* Keep the order of stages/offsets and all arithmetic expressions unchanged.
* Verify bit identity on an op-level point: `test-backend-ops` relevant `MUL_MAT` Hadamard/QK-rotate cases (or
  run `gate-prefill-logits.sh --ab`/same-base KLD as a model arm), plus NemoChonk 32K greedy text with heatmap
  pinned.  Profile the single kernel (`fwht_cuda<64>`/`<256>`) and the 32K total.
**Expected:** ~180 ms off the gfx1100 profile (about +1-1.5 % prompt); low risk.  If the compiler already used
DPP or the win is not real on gfx1100, record the refutation and keep the existing path.

### 2.2 `nc_gdn_tail_prefill_kernel` row grouping (`ggml/src/ggml-cuda/norm.cu`)

**Finding:** identical source and grid `(768,8192,1)` with block `(32,1,1)` takes 220.4 ms on gfx1100 vs 51.0 ms on
gfx1201 (128 calls): 6.3 M tiny one-warp blocks.  Each block computes one `(head, token)` row: load `o`, `z`, `w`,
SiLU multiply, 4 partial squares + warp reduce, normalize, write F32/BF16.

**Plan:**
* Try grouping 2/4 rows per CTA (e.g. block `(32,4,1)` / 128 threads, grid.y divided by 4; each warp handles one
  row and keeps its own `warp_reduce_sum` and per-row write path).  Keep the per-row expression and reduction
  order exactly as today; this should be bit-identical.
* Check occupancy/register count and compare `gfx1100`/`gfx1201` kernel time; ensure the last grid y handles
  `n_tokens` not divisible by the group size.
* Validate against the unfused tail chain (`test-recurrent-state-depth` or a focused NemoChonk run), prefill-logit
  KLD exact (`0.000000 / 100.000 %` on the matched base) and 32K profile.
**Expected:** ~170 ms profile saving if the tiny-block scheduling is the cause; if it is memory-latency bound
and grouping does not move it, record that and move on.

### 2.3 `mmb_q80_exact_gemm_kernel` gfx11 incremental tests

**Finding:** 2,840.5 ms gfx1100 vs 1,703.4 ms gfx1201; the PR #722 RDNA4 rewrite ported wholesale regressed to
3,043.0 ms on gfx1100 (failed experiment in `MEASUREMENTS.md` §5).  Keep the existing gfx11 `LD = BK + 8 = 72`
layout and test one change at a time:
1. **Integer-bias / scale-exponent trick only** (same LDS layout, same loop, same writeback): start WMMA from
   `0x3E22F983`, stage weight scales as `d * 2^26`, replace the int-to-float convert arithmetic.  Verify exact
   bit identity (`test-backend-ops -o MUL_MAT -p type_a=q8_0` 189/189 and a same-base KLD/text arm) and profile.
2. **Double-buffer the existing `LD=72` layout** (`As2[2][BM*LD]`, `Bs2[2][BN*LD]`, one barrier per 64-K step,
   next-step global loads overlapped).  Watch LDS/occupancy: old layout ~20.5 KiB, doubled ~41 KiB, still under
   the 64 KiB block limit; check VGPR/spills and actual occupancy.
3. **Write-back / bounds:** hoist `m < M` and `m0+BM <= M` paths; on gfx11 the accumulator rows are interleaved
   (`m = 2*e + hi`) so the RDNA4 contiguous 16-byte write-back does not directly apply; measure any grouped or
   predicated store variant instead of assuming.
4. **Launch geometry / occupancy:** only after 1-3; try block/warp counts or M/N tile sweeps if register/LDS
   occupancy is the limiter.  Do not enable the grouped-row LDS layout on gfx11 (already refuted).
**Oracles per sub-change:** `test-backend-ops -o MUL_MAT -p type_a=q8_0`; a model Q8_0 point with same-base KLD
(`-0.000000 / 100.000 %` if algebraically exact) and greedy hash; 32K NemoChonk profile/total.
**Expected:** moderate; this kernel has a large apparent gap but most of it is architectural.  Take only
measured wins; record refuted sub-items.

### 2.4 Routed MXFP4 tail-aware descriptors on gfx11 (`ggml/src/ggml-cuda/mmb.cu`)

**Finding:** `mmb_routed_exact_gemm_kernel` 1,915.8 vs 1,506.0 ms; gfx1201 uses `mmb_build_desc_tail` +
BN 128/96/64/32 kernels, gfx1100 uses `mmb_build_desc2` + BN 128/32.  The kernel itself already accepts
`BN = 128/96/64/32` for MXFP4 and supports `off_unit = 32`.

**Plan:**
* In `ggml_cuda_mul_mat_id_mmb`, allow `tail_tiles` for the gfx11 `exact_gfx11` MXFP4 path as well as
  `nmx_rdna4` (keep descriptor allocation sizes `desc96/desc64/desc_small` consistent; verify
  `mmb_routed_exact_gemm_launch`'s tail branch is selected for MXFP4).
* Check whether launching all four descriptor kernels when 96/64 lists are empty costs overhead; if needed,
  skip an empty-class launch based on a host count or descriptor sentinel (only after measuring the simple
  enable first).
* Also investigate the `mm_ids_helper_512_10` launch-count difference (280 local vs 224 soar) with a per-graph
  census/trace; confirm whether the 56 extra calls are the one-token decode tail or a prefill graph difference.
* Oracles: `test-backend-ops -o MUL_MAT_ID -p type_a=mxfp4` on gfx1100 (all cases), NemoChonk MXFP4 greedy
  text + KLD exact (`0.000000 / 100.000 %` vs the pre-change arm if arithmetic identical), 32K profile.
**Expected:** contain/measure; tail tiling is a modest direct win, while the per-op RDNA4 INT8-WMMA throughput
gap may remain architectural.

### 2.5 RDNA4-only opt-in env hygiene (`mmb.cu` predicates)

**Finding:** `GGML_CUDA_MMB_I8=1`/`GGML_CUDA_MMB_FP8=1` are RDNA4-only arms, but `mmb_q80_i8_supported_mm` and
its IQ/Q5_0/IQ3_S/k-quant siblings check `mmb_i8_enabled()`/`mmb_fp8_enabled()` before architecture
support, so inheriting the RDNA4 runme on gfx1100 disables exact dense INT8-WMMA paths (~2-4 % observed).  This
is not the main gap; fold it in as a small hygiene fix only if it passes the gates (or leave it documented as a
recommended env cleanup).
**Plan:** make the precedence check arch-aware (return false early when the arm is not supported on the
current device, or gate the disable only on RDNA4).  Verify exact same output with/without the env on RDNA3 and
RDNA4; text/KLD/purity unchanged.  No new default-on numeric path.

**Stage 2 exit:** each micro-item has a measured before/after 32K profile line, op/KLD/text oracle result, and
either a kept commit or a refuted note; total measurable improvement recorded in `MEASUREMENTS.md`.

---

## Stage 3 — sparse attention partial-mask path (issue #719 residual)

**Goal:** reduce the 1,112.7 ms gfx1100 sparse `flash_attn_ext_f16<256,256,8,8,... use_sparse=true>` cost toward
the 581.6 ms RDNA4 / WMMA-only class while preserving r588 causality.

**Baseline oracles:**
* `tests/test-fa-causal` must pass on gfx1100/gfx1151/gfx1201; the pre-r588/check-off build must fail the
  sparse mixed-pair case, and any new variant must keep the earlier row bit-identical when a masked cell's V sign
  flips.
* `test-backend-ops perf -o FLASH_ATTN_EXT` sparse head-256 prefill case (`hsk=256,hsv=256,nh=2,nr23=[12,1],
  kv=16384,nb=64,n_kv_max=2048`, f16) and full `test-backend-ops -o FLASH_ATTN_EXT` matrix.
* NemoChonk MXFP4 32K prompt throughput + heatmap-pinned greedy text + prefill-logit KLD (0.000000 / 100.000 %
  for a bit-identical scalar-path optimization).

**Work order:**
1. **Instrument the scalar path.**  Measure how often `vkq_partial` is true on the 32K sparse arm and how many
   output VKQ tiles are processed per iteration; add a campaign-only census/debug line if needed (documented in
   `DIAGNOSTICS` only if promoted later; WIP-only until then).  Confirm the hypothesis that the scalar helper is
   called once per `t` output tile (each call reloads/broadcasts every key's probability), while WMMA processes
   all tiles with shared A/B fragments.
2. **Bit-identical tile-loop inversion / probability reuse.**  Refactor the scalar VKQ loop so the key loop is
   outer and all output tiles of the lane are updated inside it, or process 2-4 tiles per key loop with the same
   key order and `__hfma2` operations.  Keep each accumulator's operation order identical to the current
   `flash_attn_ext_f16_vkq_scalar_tile_h2`; watch register pressure/spills and LDS bank conflicts on gfx11.
   Measure the sparse perf case and 32K profile; target the 1,112 ms term, not just the isolated op.
3. **Scalar helper codegen / layout.**  If loop inversion is not enough, inspect gfx11 ISA and LDS access
   patterns for `prob` and `tile_V`; try loading probability once per group, aligning tile_V access, reducing
   address arithmetic, and avoiding redundant broadcasts.  Keep arithmetic bit-identical.
4. **Only if the residual is still large: consider a structural partial-mask split** (uniform-visible /
   uniform-dead / mixed key classification, WMMA for uniform groups and scalar only for visible columns of mixed
   keys).  This changes accumulation mixing/order relative to the scalar path, so it is a **family-switch**
   candidate: require `gate-prefill-logits.sh --family-switch` with same-kernel control, `test-fa-causal`, text
   anchors, and the maintainer's numeric-policy decision before any default-on.  Do not start here.
5. **Keep as a last resort / explicitly re-evaluate:** shifted-V WMMA with a constant offset and rowsum
   correction.  It risks cancellation/accuracy and is an arithmetic change; record why it was rejected if not
   needed.

**Exit:** either a bit-identical scalar-path improvement (kept commit + profile/op/text/KLD record) or a
documented refutation plus the structural next step if approved.

---

## Stage 4 — gfx11 GDN KKT / scan parity

**Goal:** close the 499.8 vs 179.5 ms `gdn_bf16_kkt_cuda` and 425.7 vs 317.4 ms `gdn_bf16_scan_cuda` gaps on
gfx1100.

**Plan:**
1. Compare `ggml/src/ggml-cuda/gated_delta_net_chunked_bf16_gfx11.cu` with the RDNA4 file
   `gated_delta_net_chunked_bf16.cu`: tile sizes (`GDN_BF16_BT/KD/VD/BV/KP/AP`), `NW` / `KKT_NW`, `STAGE_K`,
   shared-memory footprint, occupancy, number of waves per block, and WMMA fragment layout/handling.  Inspect
   per-kernel occupancy (VGPR/LDS) and launch grid for the NemoChonk shapes at 32K.
2. Target the KKT kernel first (2.78x gap): try geometry/occupancy changes that keep the same arithmetic and
   reduction order (e.g. tune `KKT_NW` / staging / block layout for gfx1100's 96 CUs; note the gfx11 file was
   tuned on gfx1151 and comments flag gfx1100 launch fitness).  Then tune scan (BV/NW/staging) if measurable.
3. Any change that reorders a reduction or changes bf16 operand staging is not automatically exact: validate
   against the unfused/FP32 reference via `test-recurrent-state-depth` (Phase A/C as applicable), the GDN
   prefill-logit KLD point (`--family-switch` if not bit-identical), NemoChonk text and 32K profile.
4. Record refuted geometry sweeps so the next session does not repeat them.

**Exit:** measured gfx1100 KKT/scan profile reduction (bit-identical or gated with a KLD row), relevant tests
green, or a documented refutation with occupancy/ISA evidence.

---

## Stage 5 — indexer / QSA gfx11 parity

**Goal:** `qsa_indexer_wmma16_keyreg` (224.2 ms on gfx11, 528 calls) vs `qsa_indexer_gfx12_batch` (108.5 ms on
gfx12) — lower priority (~1 % of profile).

**Plan:** compare the gfx11 WMMA4 key-register kernel with the gfx12 batched kernel's work decomposition and
launch geometry; port only the scheduling/batching structure (not gfx12 WMMA intrinsics) that preserves the
exact score/top-k arithmetic.  Oracles: `test-backend-ops -o LIGHTNING_INDEXER` (374/374), NemoChonk prefill
gate 93, `gate-qsa-multiseq-purity.sh`, prefill-logit KLD/text; profile the indexer kernel on the 32K arm.
If the gap is hardware WMMA throughput or the port is not exact, record and stop.

---

## Stage 6 — host-expert staging: bytes, transport and overlap

**Goal:** reduce or overlap the `moe_cache_stage_kernel` / host-fill term (2,628 ms gfx1100, ~18 % of profile;
156,672 MiB host copies / 192 fills on the 32K run) and keep the improvement for any PCIe link, including the
7900 XTX's typical PCIe4 x16.  This is the term that made the old R9700 x16 reading look 30 % faster than the
x8 apples-to-apples arm; optimizing it also helps the low-bandwidth case.

**Plan:**
1. Use Stage 1's timeline/census to separate bytes moved from exposed time: which fills are repeated across the
   4 ubatches, which complete layers are pinned by `--bimodal`, and whether `moe_cache_stage_kernel` copies are
   overlapping compute or serialized (compute stream vs copy stream, `prefill_zero_copy_l1`,
   `MOE_PREFILL_STAGE_USED`, bulk/span parallel flags).
2. **Copy throughput:** inspect `moe_cache_policy_copy` (currently 8-byte `uint64_t` copies in a kernel); test
   16-byte/vectorized loads/stores or wider unrolling, and check whether the stage kernel is bandwidth-bound or
   instruction-bound on gfx1100.  Bit-neutral: exact byte copy only; verify with same text/KLD and fill census.
3. **Avoid repeated fills:** test complete-layer residency/packing policies through existing knobs first
   (`--bimodal on`, `-lme` / `-ncmoe` / arena sizing; `MOE_PREFILL_STAGE_USED` etc.) and identify whether
   layer-major reuse across the 4 ubatches can avoid re-staging the same expert tables.  If a code change is
   needed, keep it scheduling/residency-only, preserve the existing text/KLD contract and heatmap pinning, and
   gate with `gate-host-pool.sh`, `gate-moe-residency-repro.sh`, `gate-moe-promise.sh`, `gate-prefill-logits.sh`,
   `gate-prefill-server-slots.sh` where relevant.
4. If overlap needs a new async copy/stream path, verify there is no cross-stream lifetime/race hazard (the
   existing staging code has events and `moe_cache_stream_destroyed` handling; do not bypass it casually).
5. Measure on an idle box at both 24 GiB (local gfx1100) and, where available, an x8/x16 link or with a
   controlled host bandwidth pressure arm; record staging bytes/time and full 32K prompt rate.

**Exit:** measured reduction in staging bytes or exposed staging time with exact text/KLD and host-expert gates
green, or a documented result that staging is bandwidth-bound on this box and only link bandwidth/arena size
moves it.

---

## Stage 7 — integration, validation and close-out

**Default path rules for whichever items are kept:**
* Exact/bit-identical changes: default ON with a `FEATURE=0` kill switch only if a runtime choice exists; add a
  non-vacuity census/debug line where a matcher/dispatch could silently stop firing.  Update `ENVIRONMENT.md` /
  `DIAGNOSTIC.md` in the same section numbering if promoted, `INVARIANTS.md`, `patches/README.md`, `WORKLOG.md`.
* Arithmetic/family changes: do not make default ON without a recorded KLD point (mean KLD <= 0.005 and
  same-top-p >= 98 % on the recorded point, plus a same-kernel control where applicable), a numeric register row
  (`scripts/numeric-defaults.tsv`), and the maintainer's decision.  Otherwise keep opt-in behind a switch.
* No new block/re-numbering/TODO without explicit maintainer approval; folds use
  `scripts/fold-into-blocks.py --fix-whitespace` (never `recut-chain.py`) on the current release tree.

**Validation matrix for the combined kept changes:**
* Whole-set `all` build on gfx1100, plus gfx1201 and gfx1151 builds/coherence (or record owed hardware);
  `scripts/check-shlib-symbols.sh`.
* Relevant op matrices: `test-backend-ops -o MUL_MAT -p type_a=q8_0` (189/189), `MUL_MAT_ID` MXFP4 cases,
  `FLASH_ATTN_EXT` full matrix, `LIGHTNING_INDEXER` 374/374, `test-fa-causal`, `test-recurrent-state-depth`.
* NemoChonk MXFP4: prefill-logit gate with our recorded base (exact or labeled family-switch), heatmap-pinned
  greedy text (8K/32K, no `-lv`), MTP Protocol A if decode/MoE staging changes, `llama-batched-bench -npl 1,4,8`.
* Delivery checks if folded: `scripts/validate-set.sh`, `check-credit.sh`, `check-gen-docs.sh`,
  `check-offline-tests.sh`, `gate-optional-build.sh`, `gate-evidence.sh` recorded for the release tree, GPU
  journal clean (`scripts/check-gpu-faults.sh`).
* Report all findings and the measured table to the maintainer **before** any delivery commit/tag/fold.  If
  approved and shipped, move the campaign record to `archive/work/rdna3-prefill-270102/` with a `RESOLUTION.md`
  and delete this `wip/` entry (no redirect stub), per `wip/CAMPAIGNS.md`.
