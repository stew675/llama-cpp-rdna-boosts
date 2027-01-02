# PLAN — expert-bundles (GGUF-compatible runtime expert bundles)

Read [`README.md`](README.md) first.  This plan is ordered so that every stage ends in a measurable state,
every default-path change is bit-exact, and every session has a backup/push exit.  Stages may take more than
one session; record which step you landed in `HANDOVER.md` and `MEASUREMENTS.md`.

| stage | what | branch state | primary oracle |
|---|---|---|---|
| 0 | baseline (prefill, decode, text, KLD, censuses) + measurement harness | code branch cut from release tree, no code change | baseline numbers reproduce on a second run |
| 1 | cheap policy experiments and trace analysis with existing knobs | no/optional docs-only code branch | `MEASUREMENTS.md` table: dedup, sizing, CPU pool, trace stats |
| 2 | logical expert bundles: sibling registry, shared wave/bundle scheduling | code branch commits | text identical, KLD 0.000000, bundle census fires, relevant MoE gates |
| 3 | runtime host-tier bundle layout (pinned/GTT/pool) | code branch commits | all load modes + host/gtt gates, text/KLD unchanged |
| 4 | paired VRAM arena slots + shared residency/remap/eviction | code branch commits | sizing/residency/promise/host-pool gates + MTP/batched |
| 5 | row-aware and whole-expert CPU/GPU partitioning | code branch commits | CPU-pool gate + bundle census + numeric record |
| 6 | optional next-layer router prediction prefetch (opt-in) | code branch commits | prediction census + A/B on pool/disk shape; text/KLD unchanged |
| 7 | full validation, rebase, fold-into-blocks, promotion ask, archive | delivery branch `main` via maintainer approval | delivery ladder + `validate-set.sh` + maintainer decision |

---

## Stage 0 — baseline, instruments and workspace (FIRST SESSION)

**Goal:** a clean campaign branch, a reproducible baseline on the primary box and model, and a harness
(`wip/expert-bundles/tools/` if scripts are needed) that every later stage re-runs.  No delivery code changes
are required in this stage unless a log line is missing for the census list below (then add a *measurement-only*
commit to the campaign branch with a kill switch/diagnostic name).

### 0.1 Workspace and branch check

* Delivery repo: on branch `wip/expert-bundles`; `git status` clean before and after.
* Code repo: `cd ~/llama.cpp && git status --short --branch`; ensure branch `wip/expert-bundles` exists
  (seeded at the campaign base `rdna-boosts`, tree from `release.json`), and is checked out.  Do not modify
  `rdna-boosts` or `main`.
* Record in `MEASUREMENTS.md` §1: `release.json` release/base/base_tree/tree/tip, `git -C ~/llama.cpp
  rev-parse HEAD`, `git -C ~/llama.cpp rev-parse HEAD^{tree}`, GPU/ROCm/driver versions, RAM, CPU, model file
  names and sha256 (or `ls -l` + metadata), and the exact command line(s) used.

### 0.2 Build

```bash
cd ~/llama.cpp
~/bin/build-llama-rocm
```
Record the build rc and the `build-rocm` binary timestamps.  If the box is not the primary gfx1201 box,
record which box (`hostname`, `rocm-smi`) and which arches are validated/owed.

### 0.3 Model geometry facts (record, do not re-derive each session)

For `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4`:
* GGUF tensor layout: 28 MoE layers (`blk.3`..`blk.37`), 56 expert tables (`ffn_up_exps` + `ffn_down_exps`),
  512 experts/table, top-10 routed per token, 1,671,168 bytes (1.59375 MiB) per expert slice, 44.625 GiB
  expert set; no `ffn_gate_exps`; `ffn_latent_down/up` and shared expert are separate dense tensors.
* `ffn_up_exps` and `ffn_down_exps` of a layer are separate tensors, ~855 MiB apart in the GGUF; the router
  `ffn_gate_inp` is shared, so both tables route the same 10 expert IDs per token.
* No-hit bytes per token across all 56 tables = 56 * 10 * 1.59375 MiB = 892.5 MiB; for a 4-token verify
  window, expected unique experts per table ≈ 38.84 (≈ 3.39 GiB if all miss).  These are geometry facts, not a
  performance claim.

### 0.4 Baseline performance arms (both prefill and decode)

Use the runme-equivalent settings on the model (`-ngl 99 -ncmoe 40 -lme mirror --load-mode dio -c ... -b ...
-ub ... -fa auto --cache-type-k q8_0 --cache-type-v q8_0 --threads ... --cpu-range ...`, pin
`HIP_VISIBLE_DEVICES`; do not carry the stale comment about not using `-ncmoe`).  Record every arm's exact
command in `MEASUREMENTS.md`.  Timing arms on an idle box, never in parallel; use the same-seed greedy text
hash for correctness.  Run each timing arm at least 3 interleaved repetitions (or A-B-B-A for comparisons).

| id | arm | what to record |
|---|---|---|
| B1 | prefill, plain target, no draft | `llama-bench` / `llama-batched-bench` pp512, pp2048, pp8192 (or the largest context-safe sizes); tok/s and run-to-run spread |
| B2 | decode, plain target (`-n 128`) | tg tok/s (bench or timing footer), 3 reps |
| B3 | decode + MTP-3 (`--spec-type draft-mtp --spec-draft-n-max 3`, draft model from runme) | tok/s, draft acceptance, generated text hash, 3 reps |
| B4 | server-shaped arm if using the full runme server | prompt tok/s, generation tok/s, hit rate, expert cache census, memory lines |
| B5 | greedy text anchors | same-seed `llama-cli --single-turn --no-display-prompt`, hashes via `scripts/extract-generated.py`: plain, MTP-3, and with `MOE_EXPERT_HEATMAP=load` pinned |
| B6 | prefill-logit KLD base | record from the known-good pre-change build on the current ROCm line (`scripts/gate-prefill-logits.sh --record` per its contract); if the campaign's default model is not in the gate's config, record the canonical point and note it |
| B7 | census baseline (`-lv 4`, separate from text arms) | expert cache sizing/hit/miss/fill lines, host pool verdict, GTT store lines (if gfx1151 arm), coalesced span read/write counts and bytes, parallel decode wave counts, `decode_dedup`, `split-after-down`, CPU pool lines if tested |
| B8 | routing trace baseline | capture `MOE_EXPERT_TRACE=/tmp/nemochonk.trace` (configured so tables are not identity: e.g. a partial arena/host-pool arm; record shape) and run `scripts/moe-trace-replay.py` or a small analysis for per-table unique experts per token/window and miss statistics |

Baseline must be repeatable: re-run at least B2/B3 once more later in the session and confirm the same text
hash and within-noise timing.  Record which arms are owed on gfx1100/gfx1151/Windows.

### 0.5 Measurement protocol and records

* Text/hash arms: no `-lv` at all; census arms: `-lv 4` separately; never mix (see `AGENTS.md` *Verify*).
* Fresh-process timing comparisons: pin `ROCBLAS_USE_HIPBLASLT=0` on both arms; never put another ROCm in
  `LD_LIBRARY_PATH`.
* MoE arms: pin `MOE_EXPERT_HEATMAP=load` so the prior is deterministic, and label the heatmap file/hash.
* Multi-device: pin `HIP_VISIBLE_DEVICES`; note device count (greedy text is a per-device-count reference).
* Save raw logs under `/tmp` or a local scratch directory; save the extracted numbers, commands, hashes and
  dates into `MEASUREMENTS.md` (committed).
* A docs-only baseline session still backs up via `backup-session.sh` (empty patch series is allowed) and
  pushes.

**Exit:** `MEASUREMENTS.md` filled for B0–B8, the tree/branch/model/command record is complete, baseline
hashes saved, and `HANDOVER.md` points at Stage 1.  No campaign code has been committed unless required for
measurement.

---

## Stage 1 — cheap policy experiments and trace analysis (no layout change)

**Goal:** find out how much of the Caldera win is already reachable with existing knobs and what the real
bottleneck is on NemoChonk before writing layout code.

1. Re-run B1–B3 with existing knobs (separate arms, idle box):
   * `MOE_EXPERT_CACHE_DEDUP=1` vs default 0 (especially MTP-3/verify width);
   * `MOE_HOST_POOL_SIZING=1` vs default 0 where the host pool is active;
   * `MOE_EXPERT_CACHE_SIZING=0` vs default 1 (confirm per-layer sizing effect);
   * `MOE_CPU_MISS_POOL=auto` (measurement only; note its arithmetic caveat and do not propose default-on);
   * arena-size / `-lme` sweep defining the spill regimes (full fit vs partial vs disk-backed pool).
2. Analyze the Stage 0 trace (and add a small analyzer under `wip/expert-bundles/tools/` if useful, stdlib
   only) for:
   * unique experts per table per token/verify window (dedup gain);
   * per-expert row counts (what row-aware priority would fetch first);
   * adjacent-ID run lengths among misses (whether span grouping could ever help decode);
   * residency/miss ratio vs arena slots (does per-layer sizing already cover the skew?);
   * how often up and down tables diverge in residency under the current independent policies.
3. Record a clear recommendation in `MEASUREMENTS.md`: which stages below are worth implementing, in what
   order, and which can be dropped if the baseline shows no headroom.  The campaign's default order is Stage 2
   → 3 → 4 → 5, then 6 only if disk/pool misses dominate.

**Exit:** a measured table of existing-knob effects and a go/no-go note for Stages 2–6.  Commit any analyzer
and docs on the delivery branch; code branch unchanged unless a small measurement-only change was needed.

---

## Stage 2 — logical expert bundles: registry, shared wave, row-aware scheduling

**Goal:** make a routed expert a **logical unit** across sibling tables without changing memory layout yet.

### 2.1 Bundle registry

* In `ggml/src/ggml-cuda/moe-expert-cache.cu` (and its header), add a bundle descriptor keyed by
  `(layer, router family)` that joins the sibling `table_t`s of a layer whose routed ID set is identical.
  Determine membership conservatively from the model's registered tensors/roles (`sem` / `role` /
  `n_experts` / `w_experts` / registration order): `ffn_up_exps` + `ffn_down_exps`, plus `ffn_gate_exps`
  where present.  Exclude fused tables (`n_slices != 0`), split-axis tables unless the campaign later proves
  the geometry matches, and any table with a different `n_experts` or `wtype`/geometry anomaly that blocks a
  shared decision.
* Add a `bundle_id` on `table_t`, a per-bundle registry with sibling table IDs, and a fallback path: if a
  table has no bundle, every existing code path behaves exactly as today.
* Add a diagnostic/kill switch (name planned, e.g. `MOE_EXPERT_BUNDLE=0` restores per-table behaviour) and a
  one-line census at `-lv 4` naming the bundled layers/tables and declined reasons.

### 2.2 Bundle-aware access and scheduling

* `moe_cache_update_host` runs per op today and takes the registered `weight` -> `table`.  Keep that entry
  point, but when one sibling is accessed, use the bundle to:
  * compute the unique routed IDs across the window's tokens with row counts (`used`/`n_used`/`n_tok`);
  * deduplicate once per bundle (respecting `MOE_EXPERT_CACHE_DEDUP` but consider making bundle dedup always
    on if the A/B is exact and beneficial; document the choice);
  * fetch all sibling slices for the highest-value experts first, with a single logical wave and one event
    where possible (`decode_run_access_waves` already accepts multiple targets: extend it to a bundle);
  * when `MOE_CPU_MISS_POOL` is active, make one whole-expert CPU/GPU decision per bundle expert instead of
    independent table decisions (no half-expert on CPU and half on GPU);
  * record fill/wave counts and bytes per bundle, proving non-vacuity.
* Keep per-table `expert_slot`/remap for now; the shared residency map is Stage 4.  This stage's win is fewer
  redundant waves/locks/events and row-ordered fetching.

### 2.3 Oracles and gates (Stage 2 exit)

* Build `~/bin/build-llama-rocm`; run text anchors B5 and prefill-logit B6:
  same-seed greedy text identical to baseline (plain and MTP-3), KLD **0.000000 / 100.000 %** vs baseline on
  the recorded point.
* `scripts/gate-host-pool.sh`, `scripts/gate-moe-promise.sh`, `scripts/gate-moe-residency-repro.sh`,
  `scripts/gate-moe-cache-cli.sh`, `scripts/gate-moe-sizing.sh`.
* Bundle/kill-switch census: bundled layers > 0, waves/fills show the expected reduction, `MOE_EXPERT_BUNDLE=0`
  restores baseline text/census.
* Measure B1/B2/B3 on NemoChonk plus the spill arm selected in Stage 1; record in `MEASUREMENTS.md`.
* If greedy text or KLD moves, stop: the schedule changed numeric order or residency in a way that must be
  explained before proceeding.

---

## Stage 3 — runtime host-tier bundle layout (GGUF on disk unchanged)

**Goal:** the host copy is laid out per expert as `[up | down]` (plus gate if present), so real contiguous
transfers and one-unit bookkeeping are possible.

### 3.1 Layout and registration

* For host-tier tables (pinned master `ROCm_Host`, bounded host pool, UMA GTT store), add a bundle layout:
  per layer `n_expert` bundles of `bundle_bytes = sum(slice_bytes)` with each table's slice at a fixed offset
  (`up` offset 0, `down` offset `up_bytes`, ...), alignment satisfied (256-byte align each slice; include the
  pad in `bundle_bytes`).
* Extend `table_t` with bundle geometry (`bundle_stride`, `bundle_off` / `host_bundle` or reuse the existing
  `src_off`/`slice[]` machinery) so `expert_host_src`, `host_bytes`, span reads, `src_offs` and the fill paths
  address the right slice inside a bundle.
* Loader/registration (`src/llama-model-loader.cpp`, `ggml-cuda-moe-cache-hooks.cu`, registration in
  `moe_cache_register_host`/`moe_cache_set_host_source`, GTT store allocation in `gtt-expert-store.cuh`):
  * pinned/GTT: place each expert's slices into the bundle buffer while loading (same total bytes, no extra
    peak copy if streamed into the bundle destination); record that this is a runtime layout, not a GGUF
    change;
  * mapped/pool: keep GGUF mapping as source; one logical bundle job may issue two underlying preads/spans
    for up/down (record this), or read into a pinned bundle staging slot when a pool slot is reserved.
* Span/prefill path (`stage_span_fill` / `MOE_HOST_POOL_STAGE_SPAN`): with bundled host layout, group both
  sibling slices in the same span wave; record request count, bytes and effective span size in the `-lv 4`
  census.  On mapped GGUF sources, honestly report that two source offsets are still read.

### 3.2 Oracles and gates (Stage 3 exit)

* All load modes exercised: pinned master (`-lme mirror`), host pool (`--host-experts pool` with a partial
  `-lme`), GTT store (`-lme` on gfx1151 if available), and `--load-mode` `dio`/`buffered`/`mmap`.
* Text/KLD: same-seed greedy text identical to baseline; `gate-prefill-logits.sh` 0.000000 / 100.000 %.
* Gates: `gate-host-pool.sh`, `gate-host-read-transport.sh`, `gate-uma-experts.sh` (gfx1151 or record owed),
  `gate-prefill-logits.sh`, `check-shlib-symbols.sh` (and a `GGML_HIP_NO_VMM=ON` build if host allocation code
  is touched), `gate-moe-promise.sh`.
* Memory/accounting: total host tier bytes unchanged (bundle padding recorded), no extra copy/OOM on the
  runme shape; `-lv 4` placement/fill census proves bundle layout used; `MOE_EXPERT_BUNDLE=0` restores the old
  layout.
* Measure B1/B2/B3 + spill/pool arms; update `MEASUREMENTS.md`.

---

## Stage 4 — paired VRAM arena slots and shared residency

**Goal:** one slot identity per expert bundle in VRAM: shared `expert_slot`/logical map, shared
admission/eviction/LRU, shared devremap, one fill/one event, paired slot bytes in the arena.

### 4.1 Arena and slab changes

* Change arena allocation for bundled sibling tables: either one paired slot region per bundle
  (`slots * bundle_bytes`, with per-table slice offset) or interleaved per-table slot arrays with a shared
  slot index.  Keep `slot_stride`/`slot_off` metadata in `table_t` rather than assuming
  `arena + slot * expert_bytes`.
* Report the bundle stride/offset to the routed-op slot pointer computation (`slot_ptr` / devremap map /
  kernel arguments) without changing arithmetic.  Audit every consumer of `expert_slot`/`slot_expert`:
  sizing (`alloc_all_locked`, `moe-arena-fit-plan.h`, `MOE_EXPERT_CACHE_SIZING`), heat seeding, prefill
  seeding/real, demote/sink, slab boundary move/evict, GTT arena allocator, CPU-miss pool partition, devremap
  sub-mirror repair, and `table_cold_ok`/representability floors.
* Keep per-table fallback for split/fused tables; when sibling tables decline bundling, they use the old
  independent slots/maps.
* Update `MOE_HOST_POOL_SIZING`/pool rank and capacity accounting to count bundles where applicable; ensure
  one eviction decision does not free one slice while the other stays resident.
* Add a new diagnostic/measurement row only if needed; record defaults and kill switches in the campaign
  docs first (final env docs only at promotion).

### 4.2 Oracles and gates (Stage 4 exit)

* Text/KLD unchanged (same-seed hashes, prefill-logit 0.000000 / 100.000 %).
* Gate ladder on the campaign tree: `gate-moe-sizing.sh`, `gate-moe-promise.sh`,
  `gate-moe-residency-repro.sh`, `gate-host-pool.sh`, `gate-moe-cache-cli.sh`, `gate-prefill-logits.sh`,
  `gate-spec-purity.sh`, MTP four-axis protocol, `llama-batched-bench -npl 1,4,8`.
* Multi-device/arch checks: local 3-device `-sm tensor` / `-sm layer` text arm if available; gfx1100/gfx1151
  build or notes on what is owed.
* Census: bundle slots/evictions/fills, `MOE_EXPERT_BUNDLE=0` restores baseline; no up/down residency
  mismatch under the bundle path.
* Measure B1/B2/B3, cold/warm, and pool/disk spill arms; record.

---

## Stage 5 — row-aware / whole-expert CPU-GPU partitioning

**Goal:** when misses exceed what the card can fetch, spend the PCIe budget on whole experts that serve the
most rows, and let the CPU-miss pool compute the rest concurrently.

* Integrate bundle/row priority from Stage 2 with `MOE_CPU_MISS_POOL` (`cpu_pool_partition_table_locked` and
  the devremap path): one decision per bundle expert; prioritise experts shared across tokens/rows; prefer
  permanent-slot earners; do not split a bundle between GPU and CPU.
* Decide whether `MOE_EXPERT_CACHE_DEDUP` should be default-on for bundles; the dedup is arithmetic-neutral
  (unique IDs only), so if it is exact and wins on MTP/verify shapes, record the evidence and propose the
  default flip separately with the maintainer's decision.
* Remember `MOE_CPU_MISS_POOL` is opt-in and non-exact (`GREEDY-PURITY.md` §130, `r662`); keep it off by
  default unless the maintainer approves a numeric exception, and record the exact arm/default in
  `MEASUREMENTS.md`.
* Oracles: `gate-moe-cpu-pool.sh` (with the opt-in arm), bundle census, text/KLD for the pure scheduling
  changes (CPU off), and an A/B table for the CPU pool arm with the numeric caveat.  Update `MEASUREMENTS.md`.

---

## Stage 6 — optional next-layer router prediction prefetch (only if Stage 1 justifies it)

**Goal:** hide host/disk miss latency during decode on overflow shapes, mirroring Caldera's `CpuWarm` /
Strata's `RouterLookahead` in a safe, opt-in form.

* During layer `l`'s MoE/attention tail, predict layer `l+1`'s routed experts by running the next layer's
  router (`ffn_gate_inp`) on the current layer's MoE input (one token row for decode; same routing semantics,
  prediction only).  A tiny copy to host + CPU router dot or an async GPU router matmul with a D2H readback
  are both candidates; do not synchronize the main stream on it.
* Prefetch predicted experts into the host pool / page cache / arena on a low-priority path (reuse
  `pf_read_pool` / `madvise(WILLNEED)` / idle arena fills), respecting cache budget and not evicting hotter
  residents; never change the router's actual decision.
* Gate as opt-in/diagnostic first (new variable name documented in campaign docs; final `DIAGNOSTIC.md` at
  promotion if kept).  Measure prediction precision/recall, bytes read ahead, latency saved and end-to-end
  prefill/decode on the selected spill arm.  If it is neutral or regresses, record and close the stage.

---

## Stage 7 — validation matrix, records, promotion and archive

* Rebase the code branch onto the current release tree (record `release.json` base/tree); resolve changes
  using the campaign's own invariants, not stale copies.
* Run the full relevant delivery ladder: `validate-set.sh` (only when folding patches), `check-shlib-symbols.sh`,
  `gate-host-pool.sh`, `gate-host-read-transport.sh`, `gate-moe-promise.sh`,
  `gate-moe-residency-repro.sh`, `gate-moe-cache-cli.sh`, `gate-uma-experts.sh` (gfx1151 if available),
  `gate-prefill-logits.sh`, `gate-spec-purity.sh`, MTP four-axis, `llama-batched-bench -npl 1,4,8`,
  coherence arms, and `scripts/check-gpu-faults.sh`; record evidence with `scripts/gate-evidence.sh` where
  applicable.
* Numeric/default-on policy: classify every mechanism in `scripts/numeric-defaults.tsv` if it moves numerics;
  layout-only default-on needs the exact/family-switch evidence; CPU-pool stays opt-in unless approved.
* Fold the campaign changes into the owning blocks with `scripts/fold-into-blocks.py --fix-whitespace` (or an
  explicit owner map), regenerate patches with `scripts/make-patches.sh` / `scripts/make-release.sh`, re-run
  `validate-set.sh`, and update `ENVIRONMENT.md`/`DIAGNOSTIC.md`, `INVARIANTS.md`, `patches/README.md`,
  `WORKLOG.md` per the delivery rules.  New blocks/renumbering/etc. require the maintainer's explicit approval.
* Merge into `main` only after approval; move this whole record to `archive/work/expert-bundles/` with a
  `RESOLUTION.md` and delete the `wip/` entry (no stub).  If the campaign is refuted, write the refutation in
  `RESOLUTION.md` and archive it the same way.

---

## Risks and open questions (resolve in-queue)

1. **Sibling geometry:** which MoE architectures share one routed ID set across all their expert tables?
   Audit a representative set (NemoChonk/qwen4exp, DeepSeek, Gemma4 `ffn_gate_up_exps`, Hy4, Inkling, ERNIE,
   GLM) before enabling bundles broadly.  Fused gate_up tables may bundle at the fused-table level instead.
2. **Split tables:** `-sm tensor` splits each table by a geometry-specific axis (`src_off`, `slice[]`,
   `host_pitch`).  Two sibling tables can have different split axes; bundle only when the resulting per-device
   slice layout is compatible, otherwise fall back per table.
3. **Slot count/size mismatch:** bundle slots require all sibling tables in a bundle to share the same slot
   count and compatible per-expert byte counts; if one table is `need_full` or has per-expert sizes (v8-style
   mixed formats), decline bundling for that layer.
4. **Load-time cost:** runtime bundle host copies must not add a second full copy of a 45+ GiB expert set.
   Prefer streaming into the bundle destination where the loader already copies; for mapped pool mode keep
   GGUF as source and accept two underlying reads.
5. **Purity:** a layout/schedule change must not change arithmetic; verify text hashes and KLD after every
   stage.  Any change that alters which backend (GPU vs CPU pool) computes a row is a numeric arm and follows
   the default-on/numeric policy.
6. **Baseline box mismatch:** the model's runme was tuned for gfx1151; measure on the box at hand and record
   the hardware.  Do not quote another box's numbers as a result without saying whose box it is.
7. **Do not overfit to NemoChonk:** the campaign's mechanisms must fall back safely on every other MoE model
   and compile on CUDA/MUSA/SYCL/CPU paths (non-AMD performance out of scope, consistency required).
