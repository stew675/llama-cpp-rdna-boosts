# HANDOVER — expert-bundles

**Current state (2027-01-01, session-05-stage4):** Stage 0 baseline, Stage 1 knob A/Bs + trace analysis,
Stage 2 logical expert bundles, Stage 3 runtime host-tier bundle layout and **Stage 4 paired VRAM arena slots
and shared residency** are complete and recorded in [`MEASUREMENTS.md`](MEASUREMENTS.md) (§2, §3, §3b, §3c,
§3d).  Code is on `wip/expert-bundles` in `~/llama.cpp` at **`2ed1a4339`** (tree
`33e9e865e33f3bf1716ff45449f565242a308c99`); `patches/` holds the campaign backup only (no delivery block
work).  The campaign branch's bundle path is **default ON** with `MOE_EXPERT_BUNDLE=0` as the kill switch.

## What landed in Stage 4 (`moe-expert-cache.cu`/`.h`, `mm.cu`, `mmb.cu`)

* **Paired VRAM arena layout:** an arena-eligible bundle allocates ONE shared region of `slots * bundle_stride`
  (`bundle_t.arena_paired`; `table_t.slot_bundled/slot_owner/slot_stride/slot_off`).  Each sibling slice is at
  `arena + slot_off + s * slot_stride` (`table_slot_ptr` / `table_slot_stride` helpers; all cache-side slot
  addressing audited).  Owner allocates/frees the shared backing (slab/GTT/cudaMalloc); siblings join it.
* **Consumer stride:** `moe_cache_get_table` returns `slot_stride`; `mm.cu` writes it into the redirected
  tensor's `nb[2]`/`nb[3]` (all routed kernels already use nb[2] as the expert stride), and
  `moe_cache_redirect_fused` does the same for both lanes.  `mmb.cu` accepts a strided expert dimension when
  rows stay contiguous (the paired geometry) and its prefill-L1 kernels take the L1 arena stride separately
  from the staged table stride (`moe_cache_get_prefill_l1`).
* **Shared residency:** leader table's `slot_expert`/`expert_slot`/`slot_prov`/`slot_land` and counts are
  canonical and mirrored to siblings; one shared admission/eviction/LRU policy (`access_bundle_locked`); a
  miss fills every sibling slice into the paired slot (contiguous bundle-pool record D2D fast path; per-sibling
  bounce/source handling records each drain marker before acquiring the next source).  Shared devremap and
  sub-mirror repair (leader lag policy drives the pair; siblings build identical maps); seeded ranks use the
  summed sibling heat/tally.
* **Paired pool sink exchange:** a `bundle_layout` pool record demotes with one contiguous `bundle_stride` D2H;
  skips victims already resident in the pool (no duplicate leak/D2H), reuses free slots or reclaims duplicates,
  and is active only when the pool covers >50 % of the tensor (`slots*2 > n_experts`) and
  `pool.slots + arena.slots > n_experts`; deep-spill pools (`-lme 8`) leave it inert (forcing churn there
  measured −14 % MTP).  No per-table promote-slot retirement for paired records.
* **Fallbacks / limits:** declined/fused/split/`need_full` tables (e.g. layer 37 on NemoChonk) and incremental
  `g_slots_hint` allocations stay per-table; `MOE_EXPERT_BUNDLE=0` restores the old layout/census; GTT
  prefill-in-place declines paired tables; pinned-master/GTT host layout stays Stage 3 per-table (GTT gate
  still owed on gfx1151).  `MOE_EXPERT_CACHE_VALIDATE=3` reports 0 slot-content mismatches on `-lme 32`.
* **`-lv 4` census additions:** per-bundle `vram_layout=paired([up|down|gate] slots)` or per-table fallback,
  and `expert bundles vram slots: paired_bundles paired_slots paired_fills shared_evictions sink_demotes
  sink_MiB` (`paired_slots` is record slots).

**Stage 4 numbers of record (radix, 1×R9700 gfx1201, NemoChonk MXFP4):**
* Text hash **`4423 chars sha=8bfdf91d3633`** in every arm/rep: plain and MTP-3 at `-lme mirror`, `-lme 32`,
  `-lme 8`, and `MOE_EXPERT_BUNDLE=0` mirror plain.  Prefill-logit vs recorded base: **mean KLD `-0.000000` /
  same-top-p `100.000 %`** — PASS.
* Census: mirror 27 paired bundles / 5804 record slots / `paired_fills=13584 shared_evictions=11414
  sink_demotes=0`, cache h=0.9587; `-lme 32` `paired_fills=7789 shared_evictions=5619 sink_demotes=2701
  sink_MiB=8609.4`, cache h=0.9593, pool L2 h=0.5967; `-lme 8` `paired_fills=13407 shared_evictions=11237
  sink_demotes=0` (adaptive inert), cache h=0.9700; draft acceptance `0.68594` everywhere.
* Timing (3 fresh reps): mirror prefill **4233.3 / 4041.2 / 4039.8**, plain **64.5–64.6**, MTP-3
  **104.9–105.2**; `-lme 32` prefill **3175.1 / 2893.3 / 2888.8**, plain **61.0–61.1**, MTP-3 **96.3–96.4**
  (Stage 3 was 92.6–92.8: paired sink exchange recovered the spill MTP delta; Stage 2 was 96.8–96.9);
  `-lme 8` prefill **2695.6 / 2449.7 / 2463.2**, plain **55.7–55.8**, MTP-3 **71.4** (Stage 3 72.6–72.7).
* Gates: **PASS** `gate-prefill-logits.sh`, `gate-host-pool.sh` (64/64), `gate-host-read-transport.sh`
  (33/33), `gate-moe-residency-repro.sh` (8/8 `5b864cccc2a1`, rows-host 4/4, pressure/trigger agree),
  `check-shlib-symbols.sh` (16/16), MTP four-axis on Qwen3.6-35B-A3B Q4_K_M (plain == draft-mtp R/P/C/K),
  batched-bench `-npl 1,4,8` recorded.  **Environmental / owed:** `gate-moe-sizing.sh` expects 2 GPUs (1
  usable R9700; all four hashes `894070e522f7`); `gate-moe-promise.sh` seq PASS `stale=2598`, fault arm needs
  `FAULT_DEVS=0,1,2`; `gate-moe-cache-cli.sh` single-device PASS, C1/D1 3/2-device shares env-fail, F skipped
  no pre-fix binary; `gate-spec-purity.sh` q8_0 + width probe PASS, bf16 arms failed to launch on 1 GPU at
  `-c 102400` (owes the 3-device arm); `gate-uma-experts.sh` owed on gfx1151.

## Next step

**Stage 5 — row-aware and whole-expert CPU/GPU partitioning** per [`PLAN.md`](PLAN.md) §5.  Integrate the
Stage 2 bundle/row priority with `MOE_CPU_MISS_POOL` (`cpu_pool_partition_table_locked` and the devremap
path): one whole-expert decision per bundle, prioritise multi-row / permanent-slot earners, never split a
bundle between GPU and CPU.  Remember `MOE_CPU_MISS_POOL` is opt-in non-exact (`r662`) and **inert on
NemoChonk MXFP4** (`moe_cpu_pool_qtype_from_ggml` accepts only Q4_K/Q6_K/Q8_0/IQ3_S/IQ2_S); test on a
supported-quant MoE model (e.g. Qwen3.6-35B-A3B Q4_K or similar) with the CPU-pool gate `gate-moe-cpu-pool.sh`
and an A/B numeric record.  Keep the `MOE_EXPERT_BUNDLE=0` fallback and per-table fallback for declined split/
fused tables.  Premise from Stage 4: the paired arena slot offset/stride path is transparent to the CPU pool
descriptor (`moe_cache_get_cpu_pool_table` matches the paired slice base; kernels derive slot stride from
nb[2]); CPU-pool partition/fallback still uses per-table `cpu_ids_dev` and `expert_slot`, so a shared bundle
decision needs `cpu_pool_partition_table_locked` to plan the leader's bundle slot map and both siblings'
fallback descriptors; verify GPU fallback with paired stride and test the opt-in arm on a supported quant.

## Cold-start prompt for the next session

Paste this to start a new session:

> Continue the `expert-bundles` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo, branch
> `wip/expert-bundles`) and `/home/stew675/llama.cpp` (code repo, branch `wip/expert-bundles`). Read
> `wip/expert-bundles/README.md`, `wip/expert-bundles/PLAN.md`, `wip/expert-bundles/MEASUREMENTS.md` and
> `wip/expert-bundles/HANDOVER.md` first, then follow `AGENTS.md` (including the `-lv`, timeout,
> `llama-cli --single-turn`, device-pin and benchmark rules). Stage 0 baseline, Stage 1 knob/trace analysis,
> Stage 2 logical bundles, Stage 3 runtime host-tier bundle layout and **Stage 4 paired VRAM arena slots and
> shared residency** are complete and committed in `~/llama.cpp` at `2ed1a4339` (tree
> `33e9e865e33f3bf1716ff45449f565242a308c99`; paired arena region, shared residency/devremap/sink,
> `MOE_EXPERT_BUNDLE=0` kill switch, Stage 4 census, text/KLD exact; see `MEASUREMENTS.md` §3d). This
> session's task is **Stage 5: row-aware and whole-expert CPU/GPU partitioning** per `PLAN.md` §5: integrate
> bundle/row priority with `MOE_CPU_MISS_POOL` (`cpu_pool_partition_table_locked` and the devremap path),
> one whole-expert bundle decision, never split a bundle between GPU and CPU, keep `MOE_CPU_MISS_POOL` opt-in
> and numeric caveat recorded, and test on a supported-quant MoE model because NemoChonk MXFP4 is inert for the
> CPU pool. Verify the Stage 4 text/KLD anchors and the Stage 5 CPU-pool/bundle censuses, update
> `MEASUREMENTS.md` and `HANDOVER.md`, and run `wip/expert-bundles/backup-session.sh session-06-stage5`. Do not
> create/modify delivery blocks or `patches/`.
