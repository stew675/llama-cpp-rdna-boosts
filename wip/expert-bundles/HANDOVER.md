# HANDOVER — expert-bundles

**Current state (2027-01-01, session-03-stage2):** Stage 0 baseline, Stage 1 knob A/Bs + trace analysis, and
**Stage 2 logical expert bundles** are complete and recorded in [`MEASUREMENTS.md`](MEASUREMENTS.md) (§2, §3,
§3b).  Code is on `wip/expert-bundles` in `~/llama.cpp` at **`d01ed3e0d`** (tree
`421aa5c2ba8f63ee18f5061526207bb96f15c770`); `patches/` holds the campaign backup only (no delivery block
work).  The campaign branch's bundle path is **default ON** with `MOE_EXPERT_BUNDLE=0` as the kill switch.

## What landed in Stage 2 (`moe-expert-cache.cu` + header)

* Conservative sibling bundle registry: `table_t.bundle_id` + `g_bundles` keyed by `(layer, device)`,
  joining `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps` when `n_experts`, `expert_bytes`, `host_bytes`,
  `wtype` and split/fused geometry are compatible (transposed `ne0` is expected/allowed).  Fused
  (`n_slices != 0`), split-axis/strided/slice-offset, `need_full`, unsupported `_exps` roles, duplicate roles
  and geometry/n_experts mismatches decline with recorded reasons and keep the per-table path.
* `MOE_EXPERT_BUNDLE=0` disables the registry, sibling joins, expansion and row ordering, restoring the
  exact per-table behaviour and zeroed census counters.
* Access/scheduling: `decode_run_access_waves` wraps the existing wave engine with stable row-aware id
  ordering (rows served descending) for bundled targets, plus **eager-path-only** sibling-target expansion
  guarded off when a sibling has a published remap/promise (`remap_n_used != 0 || taken_cpy != nullptr ||
  dr_last_ids != nullptr`).  The default device-remap path batches bundle siblings explicitly in
  `moe_cache_remap_dev` into one remap kernel launch and one `devremap_submirror_repair_batch` wave, so each
  sibling's remap is rebuilt after fills.  Per-table arena/slots/residency maps are unchanged (paired shared
  slots remain Stage 4).
* `-lv 4` bundle census names every bundle (layer/dev/n_experts/geometry/roles/table ids) and every decline
  with its reason, plus activity counters `sibling_targets`, `row_order`, `serial_accesses`,
  `remap_siblings`, `bundle_waves`/experts/MiB.
* **Fixed-in-session finding (do not regress):** expanding a sibling *inside*
  `devremap_submirror_repair_batch` can mutate a sibling after its per-pass remap was already uploaded
  (retiring a cold pool id can make the uploaded map stale).  On Qwen3.6-35B-A3B Q8_0 at 12288 MiB this
  changed the MTP text (`d20fb487c150` vs baseline `5b864cccc2a1`); keeping the repair batch explicit-job-only
  and expansion eager-path-only with the published-remap guard restored it, and
  `gate-moe-residency-repro.sh` passes with the bundle on.

## Stage 2 numbers of record (radix, 1×R9700 gfx1201, NemoChonk MXFP4)

Text anchors: hash **`4423 chars sha=8bfdf91d3633`** (plain == MTP-3) on every arm and every rep, with
`MOE_EXPERT_BUNDLE=0` restoring the same hash.  Prefill-logit compare against
`~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-NemoChonk-MXFP4-campaign-baseline-r726.kld`:
**mean KLD `-0.000000` / same-top-p `100.000 %`**.

* NemoChonk MXFP4 census: **27 bundles / 54 of 56 tables** (all `ffn_up_exps` + `ffn_down_exps` pairs,
  `n=512`, `1671168 B`, `mxfp4`); layer 37 declines (up `mxfp4` vs down `wtype=NONE`); mirror default
  `h=0.9571`, fills `40678`, H2D `38.39 MiB/tok` vs `BUNDLE=0` `h=0.9570`, fills `40680`, `38.40 MiB/tok`;
  draft acceptance `0.68594` in both.
* Spill censuses prove the bundle wave path: `-lme 32` `bundle_waves=692` / 1907 experts / 3039.3 MiB;
  `-lme 8` `bundle_waves=3114` / 10506 experts / 16743.9 MiB.
* Timing (3 fresh reps, no `-lv`):
  * mirror: prefill pp8192 `4113.5 / 3962.2 / 4015.0` t/s, plain `62.4`, MTP-3 `104.7–104.8` (bundle-off
    control `4092.3 / 3960.9 / 3956.6`, `62.4`, `104.5–104.8`) — neutral vs Stage 1 baseline
    `3986.9–4115.4 / 62.4–62.5 / 104.8–104.9`.
  * `-lme 32`: prefill `3102.6 / 2819.3 / 2856.5`, plain `60.3`, MTP-3 `96.8–96.9` vs Stage 1
    `2827.7–3108.3 / 60.3 / 97.0–97.1` — within noise.
  * `-lme 8`: prefill `2720.4 / 2437.0 / 2432.9`, plain `55.4–55.3`, MTP-3 `73.0–73.8` vs Stage 1
    `2442.7–2740.4 / 55.4–55.5 / 71.6–74.1` — within noise.
* Gate set (`PLAN.md` §2.3):
  * **PASS**: `gate-prefill-logits.sh` (recorded base), `gate-host-pool.sh` (64/64),
    `gate-moe-residency-repro.sh` (claim 8/8, rows-host 4/4, pressure 2/2, trigger 2/2, draft acceptance
    0.67568; also PASS with `MOE_EXPERT_BUNDLE=0`).
  * **Environmental limits on this 1×R9700 box** (single usable GPU; iGPU filtered): `gate-moe-promise.sh`
    seq arm PASS (`broken=0 repaired=0`, `stale=2544`), fault arm needs `FAULT_DEVS=0,1,2` identity arena so
    `broken=0` (repair not exercised; text still identical `c16ca3874bc2`); `gate-moe-cache-cli.sh`
    single-device arms PASS, C1/D1 3-/2-device share arms FAIL because only 1 device is visible, F SKIP (no
    pre-fix binary); `gate-moe-sizing.sh` expects its 2-GPU near-full shape and fails promotion/drop-to-0 on
    one GPU while all four text hashes are equal.  These are recorded in `MEASUREMENTS.md` §3b, not delivery
    defects; re-run on a multi-GPU box if the campaign needs those arms closed.

## Next step

**Stage 3 — runtime host-tier bundle layout (GGUF on disk unchanged)** per [`PLAN.md`](PLAN.md) §3: lay out
host-tier tables (pinned master / bounded pool / UMA GTT store) per expert as `[up | down]` (plus gate where
present) with alignment and `bundle_stride`/`bundle_off`, keeping GGUF mapping on disk and the per-table
fallback.  Stage 1 selected mirror + `-lme 32` + `-lme 8` as the target shapes; Stage 2's registry/census is
the membership source (use `g_bundles`/`table_t.bundle_id`, do not re-derive roles).  Keep `MOE_EXPERT_BUNDLE`
as the campaign kill switch and extend the census (host span/request counts, two underlying source offsets on
mapped/pool layouts).  Oracles: all load modes (`-lme mirror`, `--host-experts pool` with partial `-lme`,
`-lme <n>` GTT on gfx1151 if available; `dio`/`buffered`/`mmap`), text hash `8bfdf91d3633` (plain+MTP-3),
prefill-logit `0.000000 / 100.000 %`, `gate-host-pool.sh`, `gate-host-read-transport.sh`,
`gate-uma-experts.sh` (owed/recorded if no gfx1151), `gate-moe-promise.sh`, `check-shlib-symbols.sh`,
`MOE_EXPERT_BUNDLE=0` restoring baseline census/text, and B1/B2/B3 on mirror + `-lme 32` + `-lme 8`.

## Cold-start prompt for the next session

Paste this to start a new session:

> Continue the `expert-bundles` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo, branch
> `wip/expert-bundles`) and `/home/stew675/llama.cpp` (code repo, branch `wip/expert-bundles`). Read
> `wip/expert-bundles/README.md`, `wip/expert-bundles/PLAN.md`, `wip/expert-bundles/MEASUREMENTS.md` and
> `wip/expert-bundles/HANDOVER.md` first, then follow `AGENTS.md` (including the `-lv`, timeout,
> `llama-cli --single-turn`, device-pin and benchmark rules). Stage 0 baseline, Stage 1 knob/trace analysis
> and **Stage 2 logical expert bundles** are complete and committed in `~/llama.cpp` at `d01ed3e0d`
> (`MOE_EXPERT_BUNDLE=0` kill switch, `-lv 4` census, textual/KLD exact; see `MEASUREMENTS.md` §3b).
> This session's task is **Stage 3: runtime host-tier bundle layout (GGUF on disk unchanged)** — extend the
> bundle registry into the host tier (pinned master / bounded host pool / GTT store), laying out each host
> expert as `[up | down]` (plus gate) with per-slice offsets/alignment (`bundle_stride`/`bundle_off` or reuse
> `src_off`/`slice[]`) and keeping the per-table fallback; update `expert_host_src`, span reads, `src_offs`
> and host/source registration accordingly; keep `MOE_EXPERT_BUNDLE=0` restoring the old layout and extend
> the `-lv 4` census with host span/read counts (honestly reporting two source offsets on mapped/pool
> layouts). Verify same-seed greedy hash `8bfdf91d3633` (plain and MTP-3), prefill-logit
> `0.000000/100.000 %` against the recorded base, the Stage 3 gates in `PLAN.md` §3.2 (including
> `gate-host-pool.sh`, `gate-host-read-transport.sh`, `gate-moe-promise.sh`, `check-shlib-symbols.sh`, and
> `gate-uma-experts.sh` recorded owed if no gfx1151), and measure mirror + `-lme 32` + `-lme 8` spill arms;
> keep prefills 8192 tokens and generations 1024 tokens (`prompt-8192.txt`, `--ignore-eos`), pin
> `HIP_VISIBLE_DEVICES`, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, and keep text arms free of
> `-lv 4`. Do not create/modify delivery blocks or `patches/`; record in `MEASUREMENTS.md` and `HANDOVER.md`,
> then run `wip/expert-bundles/backup-session.sh session-04-stage3`.
