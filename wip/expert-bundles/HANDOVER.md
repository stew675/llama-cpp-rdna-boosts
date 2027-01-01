# HANDOVER — expert-bundles

**Current state (2027-01-01, session-06-stage5):** Stage 0 baseline, Stage 1 knob A/Bs + trace analysis,
Stage 2 logical expert bundles, Stage 3 runtime host-tier bundle layout, Stage 4 paired VRAM arena slots and
shared residency, and **Stage 5 row-aware / whole-expert CPU/GPU partitioning** are complete and recorded in
[`MEASUREMENTS.md`](MEASUREMENTS.md) (§2, §3, §3b, §3c, §3d, §3e).  Code is on `wip/expert-bundles` in
`~/llama.cpp` at **`5dbf49d8c`** (tree `1c4e644d2fa299d2b430681f1d5de730d5ec3f7d`), rebased onto the current
delivery/fork base **`v20-2836c22f3-r731`** (`rdna-boosts` @ `7ce444991`, tree
`0015cd45800e8d654cc7e7110953f2c743310b8f`; upstream base `2836c22f3` unchanged).  `patches/` holds the
campaign backup only (no delivery block work).  The campaign branch's bundle path is **default ON** with
`MOE_EXPERT_BUNDLE=0` as the kill switch; `MOE_CPU_MISS_POOL` remains **opt-in default OFF** and non-exact
(`r662`, `r728`, `GREEDY-PURITY.md` §130).

## Rebase synced in session-06 (delivery + code)

* Delivery `origin/main` advanced r726 -> r731 (PRs #711-#713, #715, #716).  Delivery branch `wip/expert-bundles`
  rebased onto `ffc4faca`; the only conflict was `WORKLOG.md` (campaign seed `270101.013` vs main's r727 entry),
  resolved by keeping main's r727-r731 entries and renumbering the seed entry to `270101.023`.
* Code branch `wip/expert-bundles` rebased `--onto origin/rdna-boosts` `7ce444991` from old r726 fork tip
  `d4d3a0e23`; Stage 2-4 auto-merged (commits now `1e7a0e9ba`, `ead461a73`, `680f1b1df`) and Stage 5 sits on top
  at `5dbf49d8c`.  Build rc 0; post-rebase anchors matched: NemoChonk text plain/MTP-3 **`4423 chars
  sha=8bfdf91d3633`**, prefill-logit KLD **`-0.000000 / 100.000 %`**.  The new base's CPU-miss pool `auto`
  pre-gate (PR #716) is untouched: explicit `MOE_CPU_MISS_POOL_PCIE_FRAC=<frac>` still arms immediately.
  `patches/` previous session-05 series was verified intact before the rebase; session-06 backup re-exports the
  rebased series against `rdna-boosts` `7ce444991`.

## What landed in Stage 5 (`moe-expert-cache.cu` only)

* **One whole-expert bundle CPU/GPU decision, never split.**  `cpu_pool_partition_bundle_locked` (dispatched
  from `cpu_pool_partition_table_locked` for bundled tables) plans at expert-id granularity across **every**
  sibling table and every row of the window: a plan requires all siblings CPU-eligible/consistent (same
  device/geometry, CPU-pool active, stream ready, supported qtype, GPU cold source ready, same cold/L2 policy,
  same VRAM residency per expert), uses the **minimum** sibling `cpu_pool_table_max_jobs_locked` as the shared
  cap, and moves all rows of a chosen expert on all siblings together.  Any ineligible/mixed sibling declines
  the whole bundle to GPU-only (`fallbacks` census).
* **Row-aware / permanent-slot-earner priority.**  VRAM hits always stay on GPU.  When L2-only is off,
  non-cold misses go to CPU first; cold-capable misses (the "permanent-slot earners") are kept on GPU in
  multi-row order, so CPU takes the excess lowest-row whole experts (fewest rows first, stable expert-id
  tiebreak) up to the bundle-min cap / PCIe share.
* **All three paths integrated:** eager `moe_cache_update_host` (via the shared helper), devremap sub-mirror
  `devremap_submirror_repair_batch` (all sibling jobs must have the same routing and identical plan; otherwise
  CPU is dropped for the whole bundle and `split_guard` increments), and the non-sub-mirror devremap kernel
  (`jobs.bundle_cpu` + bundle-min `cpu_max_jobs` + host checks that all siblings are present, eligible, same
  slots/pool tier; kernel runs the same deterministic whole-expert selection on identical inputs).  Missing or
  inconsistent siblings suppress `cpu_ids` for the whole bundle (`g_bundle_cpu_fallbacks`).
* **Fallbacks retained:** declined/fused/split/`need_full` tables and `MOE_EXPERT_BUNDLE=0` keep the old per-table
  CPU pool path unchanged.
* **Census (`-lv 4`):** `expert bundles cpu pool: decisions=... whole_experts=... rows=... multirow=...
  perm_earners_gpu=... fallbacks=... split_guard=...` printed after the Stage 4 vram-slots line (zeros on
  default/off).
* **Dedup decision:** `MOE_EXPERT_CACHE_DEDUP` remains default OFF; Stage 1's flat/-0.4 % result is not
  overturned and any flip needs a maintainer numeric-policy decision.

**Stage 5 numbers of record (radix, 1×R9700 gfx1201):**
* **Gate model Qwen3.6-35B-A3B UD-Q4_K_M** (40 gate+up Q4_K bundles / 80 of 120 tables, 40 down declined):
  opt-in CPU pool (`MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2`) census `decisions=2734
  whole_experts=7166 rows=7170 multirow=4 perm_earners_gpu=2904 fallbacks=0 split_guard=0`; cache h=0.7534
  fills 4830 evictions 3147; `moe_cpu_pool: batches=1429 jobs=3835 weight_read=4219.9 MiB l2_ram=7312/7360
  (99.3%) gpu_timeouts=0 gpu_overflows=0`; exit 0.  Default/off: no `moe_cpu_pool:` lines, bundle cpu counts 0.
* **Three-sibling bundle model Qwen3.6-35B-A3B Q8_0** (uniform Q8_0 gate+up+down, 40 bundles / 119 of 120
  tables, each `[up,down,gate]` paired): `decisions=240 whole_experts=961 rows=961 perm_earners_gpu=1281
  fallbacks=0 split_guard=0`; `moe_cpu_pool: batches=160 jobs=639 l2_ram=959/960 (99.9%)`; hash
  `580 chars sha=f15b4aadf56d`; exit 0.
* **`MOE_EXPERT_BUNDLE=0` on UD-Q4_K_M opt-in CPU pool:** registry OFF 0/120 tables, per-table CPU path
  `batches=1440 jobs=5564 l2_ram=10437/10769 (96.9%)`, hash `797 chars sha=f2b9d2d57bbc`, exit 0.
* **Numeric A/B (opt-in, non-exact expected):** default/off `e378db26a5fb` == explicit off; opt-in bundled plan
  `8924643df1ea` (differs, expected); fault-injection timeout/invalid/overflow all == off `e378db26a5fb`
  (0-ULP GPU fallback).  Pre-Stage5 opt-in arm (per-table) read `54dad706700c` — whole-expert planning changes
  the opt-in split only; the CPU-off default path is unchanged.
* **Anchors / gates (final tree `1c4e644d2fa2…`):** NemoChonk plain/MTP-3 `4423 chars sha=8bfdf91d3633`;
  `gate-prefill-logits.sh` KLD `-0.000000 / 100.000 %` PASS; `gate-moe-cpu-pool.sh` **PASS** (all arms; default/off
  silent, opt-in/fault/pregate/legacy arms clean, journal clean); `gate-moe-residency-repro.sh --quick` **PASS**
  (claim 4/4 `5b864cccc2a1`, rows-host 4/4, pressure/trigger agree, h=0.9567 fills 12745 evictions 5035,
  acceptance 0.67568); `gate-host-pool.sh` **PASS 64/64** (`83d058e8af9c`); `check-shlib-symbols.sh` **PASS**
  16/16.  **Owed / environmental:** `gate-uma-experts.sh` on gfx1151 (same as Stage 2-4); multi-device gates
  remain blocked by this box's 1 usable R9700 (iGPU filtered); no gfx1100/gfx1151 run for Stage 5.

## Next step

**Stage 6 — optional next-layer router prediction prefetch** per [`PLAN.md`](PLAN.md) §6, **only if** spill /
disk-backed shapes are a target (Stage 1 marked it conditional/deferred: mirror has no disk demand misses, only
`-lme 32` / `-lme 8` show miss pressure).  Keep it opt-in/diagnostic first, prediction census + A/B on the
pool/disk shape, text/KLD unchanged on the default path, and record prediction precision/recall, bytes read
ahead and latency saved.  If it is neutral or regresses on the spill shape, record and close Stage 6, then move
to **Stage 7** (full validation matrix, rebase onto current release, fold-into-blocks with maintainer approval,
archive to `archive/work/expert-bundles/` with `RESOLUTION.md`, delete the `wip/` entry).  Do not create or
modify delivery blocks or `patches/` without the maintainer's explicit approval.

## Cold-start prompt for the next session

Paste this to start a new session:

> Continue the `expert-bundles` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo, branch
> `wip/expert-bundles`) and `/home/stew675/llama.cpp` (code repo, branch `wip/expert-bundles`). Read
> `wip/expert-bundles/README.md`, `wip/expert-bundles/PLAN.md`, `wip/expert-bundles/MEASUREMENTS.md` and
> `wip/expert-bundles/HANDOVER.md` first, then follow `AGENTS.md` (including the `-lv`, timeout,
> `llama-cli --single-turn`, device-pin and benchmark rules). Stage 0 baseline, Stage 1 knob/trace analysis,
> Stage 2 logical bundles, Stage 3 runtime host-tier bundle layout, Stage 4 paired VRAM arena slots and shared
> residency, and **Stage 5 row-aware whole-expert bundle CPU/GPU partitioning** are complete and committed in
> `~/llama.cpp` at `5dbf49d8c` (tree `1c4e644d2fa299d2b430681f1d5de730d5ec3f7d`), rebased onto delivery/fork
> r731 (`rdna-boosts` @ `7ce444991`, tree `0015cd45800e8d654cc7e7110953f2c743310b8f`; see `MEASUREMENTS.md`
> §3e). The campaign bundle path is default ON with `MOE_EXPERT_BUNDLE=0`; `MOE_CPU_MISS_POOL` stays opt-in
> default OFF with its non-exact caveat (`r662`/`r728`), and `MOE_EXPERT_CACHE_DEDUP` stays default OFF.
> This session's task is **Stage 6: optional next-layer router prediction prefetch** per `PLAN.md` §6 — opt-in
> diagnostic only, on a spill/pool/disk shape (`-lme 32`/`-lme 8` on NemoChonk or a supported-quant MoE shape),
> with prediction/precision/recall census, bytes read ahead, latency saved, text/KLD unchanged on the default
> path, and an A/B on the spill shape; if neutral/regressing, record and close Stage 6 and prepare Stage 7.
> Do not create/modify delivery blocks or `patches/`; run
> `wip/expert-bundles/backup-session.sh session-07-stage6` at the end.
