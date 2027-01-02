# expert-bundles — GGUF-compatible runtime expert bundling and row-aware MoE offload (Caldera-inspired)

**Status: PARKED (2027-01-01, maintainer decision) — the campaign record is merged into `main` and NOT promoted/folded into the delivery (no block, patch, env, option or release change; the campaign `patches/` directory is a backup only).  Stages 0–5 are complete and recorded 2027-01-01 (baseline; knob A/Bs + trace analysis; logical expert bundles; runtime host-tier bundle layout; paired VRAM arena slots + shared residency; row-aware whole-expert bundle CPU/GPU partitioning).  Stage 6 next-layer router prediction lookahead was implemented as a default-OFF diagnostic and CLOSED as neutral/vacuous to regressive on the spill arms (`MEASUREMENTS.md` §3f).  The concept needs a rethink before any promotion; Stage 7 close-out (validation matrix, fold/promotion, archive) is deferred and must be approved by the maintainer first.**  This is a multi-session campaign.  Nothing here is in
`patches/`, nothing is applied by `scripts/apply-all.sh`, and nothing is part of a release gate.  Promotion into
the delivery is a block decision and belongs to the maintainer.  The record of this campaign is this directory.

| what | value |
|---|---|
| delivery branch | `wip/expert-bundles` in this repo (created from `main` at `39d89f57`; rebased onto `main` r731 `ffc4faca` in session-06), pushed to `origin` |
| code branch | `wip/expert-bundles` in `~/llama.cpp` (rebased onto release branch `rdna-boosts` @ `7ce444991`, tree `0015cd45800e8d654cc7e7110953f2c743310b8f`; current Stage 6 tip `d4ea115b7`, tree `6e9e6740d129a60daf711012b29180dedae0a7d0`), pushed to the personal fork |
| base release | `v20-2836c22f3-r731` (current release; seeded at r726) |
| model / box | primary target `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/runme`; validate on gfx1201 first, record gfx1100/gfx1151 arms separately |
| first step | [`PLAN.md`](PLAN.md) Stages 0–5 complete; Stage 6 closed as a negative result (default-OFF diagnostic, see `MEASUREMENTS.md` §3f) — next is Stage 7 close-out (validation matrix, maintainer approval before any fold/promotion, archive to `archive/work/expert-bundles/` with `RESOLUTION.md`, delete this `wip/` entry) |
| session backup | [`backup-session.sh`](backup-session.sh) → `patches/` |
| measurements | [`MEASUREMENTS.md`](MEASUREMENTS.md) |
| cold-start brief | [`HANDOVER.md`](HANDOVER.md) |

---

## 0. Why this campaign exists

Caldera ships a pack whose routed experts are one contiguous `[gate | up | down]` blob per expert.  Its decode
path therefore treats a routed expert as **one unit**: one slot, one residency decision, one file read, one host
to device copy and one miss, and its dynamic scheduler prioritises experts that serve the most rows in a verify
window.  The user's question was what of that we can adopt while keeping llama.cpp's **GGUF-only** compatibility.

The answer is: the useful part is **runtime layout and policy**, not the pack format.  GGUF stays exactly as it
is on disk.  We can:

1. bind sibling expert tables of a layer (`ffn_up_exps` + `ffn_down_exps`, and gate where present) into a
   runtime **expert bundle** with shared residency/slots/fill/eviction/remap;
2. lay out the runtime host tier (pinned master, host pool, GTT store) and optionally the VRAM arena per expert
   as `[up | down]`, so one expert is one contiguous unit after load and one fill/copy where the source is
   contiguous;
3. make decode scheduling **bundle-aware and row-aware**: deduplicate the routed set across tokens, order by
   rows served, fetch the high-value whole experts first, and never split one expert between CPU and GPU when
   the opt-in CPU-miss pool is active;
4. optionally add a dynamic next-layer router prediction prefetch for disk/host-pool-bound shapes, as an
   opt-in diagnostic first.  **Stage 6 result:** implemented behind `MOE_EXPERT_PREDICT=1` (default OFF,
   `MOE_EXPERT_PREDICT_MODE=temporal|heat`, `MOE_EXPERT_PREDICT_RING`, `MOE_EXPERT_PREDICT_MAX`; campaign-only
   diagnostic switches, no delivery docs).  Both predictors are negative on the spill arms (`-lme 32`/
   `-lme 8` NemoChonk): temporal predicts previous-token experts that are already arena/pool resident
   (0–1 entries issued over 256 tokens, ~1 % overhead), heat reads 13–14 GiB ahead for 3–6 ms ideal saved
   I/O at 0.001–0.002 precision/recall and regresses decode −3…−6 %; text/KLD exact everywhere.  Stage 6 is
   closed as a negative result and the code is a drop/no-fold candidate for Stage 7 (`MEASUREMENTS.md` §3f).

Static co-activation clustering/reordering of experts and a new pack format are deliberately **out of scope**
(see `PLAN.md` §1).

---

## 1. Constraints and non-goals (read before touching code)

* **GGUF-only on disk.**  No new required pack format, no converter change, no `.caldera` reader.  Runtime
  host/arena copies may be rearranged in memory, but every model still loads from its GGUF exactly as today.
* **The model's bytes and arithmetic do not change.**  Bundling is a layout and scheduling change.  On the
  default GPU path it must be greedy-text-identical and prefill-logit KLD 0.000000.  Existing CPU-miss pool
  arithmetic remains opt-in (`MOE_CPU_MISS_POOL` is default OFF and non-exact per `r662`); this campaign does
  not flip it without the numeric-policy process.
* **Keep the per-table fallback.**  Split (`-sm tensor`) slices, fused tables (`n_slices`), per-expert
  formats (`experts.layout` v8 style / mixed types), different sibling geometries, or any architecture whose
  expert tables do not share the same routed ID set must decline bundling and run exactly as before.
* **No delivery block work here.**  All code lives on the campaign branch in `~/llama.cpp`; patches are backed
  up under this directory each session.  Promotion/folding into `patches/` happens only after the campaign
  closes and with the maintainer's explicit approval.
* **RDNA first.**  Default-on only after gating; non-AMD backends stay consistent (shared CMake/dispatch
  predicates must still compile and behave).

---

## 2. What the delivery already has (do not rebuild it)

Read `ENVIRONMENT.md` §1.2 / §1.2.1 / §19 / §20, `DIAGNOSTIC.md` §1.2 / §1.2.1 and `INVARIANTS.md` r273/r325/
r345/r382/r648/r662 before designing a piece.  In short:

* per-table expert cache with slab arena, heat sidecar (`.moe-heatmap`), per-layer marginal-mass arena sizing
  (`MOE_EXPERT_CACHE_SIZING` default on), F-LRU/decay, lazy prefill seeding, eviction/demote pool sink;
* host tier: pinned master (`ROCm_Host`), bounded host pool (`--host-experts pool`), UMA GTT store
  (`-lme` on gfx1151), disk reads through `--load-mode` (mmap/buffered/dio/auto), coalesced prefill spans
  (`MOE_HOST_POOL_STAGE_SPAN`, 16 experts per read), placement read queue (`MOE_EXPERT_FILL_QD=8`);
* decode parallel miss wave (`MOE_DECODE_MISS_PARALLEL=1`, `MOE_DECODE_MISS_QD=12`) for pageable/disk-backed
  misses, split-table peer handoff/reuse, sub-mirror layer-batched repair (`MOE_DEVREMAP_MAX_JOBS=4`);
* cross-token routing dedup (`MOE_EXPERT_CACHE_DEDUP`, opt-in default 0);
* CPU-miss MoE pool (`MOE_CPU_MISS_POOL`, opt-in default off) with an adaptive PCIe-vs-CPU share oracle;
* scheduler prefetch and `GGML_SCHED_SPLIT_AFTER_DOWN` prefill overlap.

Caldera/Strata mechanisms we already match in some form: grouped expert kernels, dynamic per-window unique
expert plans, heat/profile placement, adaptive swap/evict policy, per-expert async copies, and prefill span
grouping.  The genuine gaps are (a) **one logical expert unit across sibling tables**, (b) **runtime contiguous
per-expert host/arena layout**, (c) **row-count ordering and whole-expert CPU/GPU partitioning**, and (d)
**next-layer router prediction** (optional).

---

## 3. Working method and session backup (MANDATORY every session)

1. **Stay on the campaign branches.**  Delivery docs/records/patches: branch `wip/expert-bundles` in this
   repo.  Code: branch `wip/expert-bundles` in `~/llama.cpp` (cut from `rdna-boosts` or the current release
   tree named in `release.json` when the campaign is rebased).  Never commit campaign code to `main` or to the
   release branch, never push to upstream llama.cpp.
2. **One measurable step per session.**  Implement only the stage step named by `HANDOVER.md`/`PLAN.md`.
   Build, run the named anchors/gates, and write numbers (tree, command, arm, result) into
   `MEASUREMENTS.md`.  A step without an oracle is not done.
3. **Commit code in `~/llama.cpp` first.**  Keep the campaign commits clean and bisectable.
4. **Back up and push the campaign patch set every session**:
   ```bash
   cd /home/stew675/llama-cpp-rdna-boosts
   wip/expert-bundles/backup-session.sh <session-id>
   ```
   The script exports `git format-patch` from the campaign base to `patches/`, writes `patches/MANIFEST.md`,
   appends to `patches/SNAPSHOTS.tsv`, commits the campaign docs/patches on the delivery branch and pushes
   both the delivery branch and the `~/llama.cpp` campaign branch (personal fork only; it refuses an
   unexpected remote).  If the session touched files outside `wip/expert-bundles`, pass `--also <path>...` or
   commit them first.  Never leave a session with uncommitted campaign code.
5. **Update `HANDOVER.md` and the status table** at the end of the session so the next session can start cold.
6. **Close-out only at the end**: rebase onto the current release tree, fold the campaign changes into the
   owning blocks with `scripts/fold-into-blocks.py` (not `recut-chain.py`), run the delivery ladder and
   `validate-set.sh`, obtain maintainer approval for any block/environment/numeric change, move the record to
   `archive/work/expert-bundles/`, and delete the `wip/` entry (no stub).

---

## 4. Gate / oracle summary

| stage | oracle |
|---|---|
| baseline | prefill/decode throughput + greedy hashes + prefill-logit base + `-lv 4` MoE census; all recorded in `MEASUREMENTS.md` |
| bundle logical unit / scheduling | greedy text identical to baseline, `gate-prefill-logits.sh` 0.000000 / 100.000 %, `gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-moe-residency-repro.sh`, `gate-moe-cache-cli.sh`, `gate-moe-sizing.sh`; census proves bundles/waves fired |
| runtime host bundle layout | all load modes (pinned/pool/gtt; dio/buffered/mmap), `gate-host-read-transport.sh`, `gate-host-pool.sh`, `gate-uma-experts.sh` (on gfx1151 if available), `check-shlib-symbols.sh`, text/KLD unchanged |
| paired VRAM slots | `gate-moe-sizing.sh`, `gate-moe-promise.sh`, `gate-moe-residency-repro.sh`, `gate-host-pool.sh`, `gate-prefill-logits.sh`, `gate-spec-purity.sh`, MTP four-axis, `llama-batched-bench -npl 1,4,8` |
| row-aware / CPU-pool integration | bundle/row censuses; `gate-moe-cpu-pool.sh`; numeric classification recorded; no default flip without maintainer decision |
| predictive prefetch (opt-in) | hit/prediction censuses; text/KLD identical; A/B on disk/pool shape; all existing host-pool gates |

---

## 5. Files in this campaign

| file | purpose |
|---|---|
| `README.md` | this overview, constraints, rules, backup protocol |
| `PLAN.md` | the detailed staged implementation plan, stages 0–7, with files, steps, oracles and exits |
| `MEASUREMENTS.md` | baseline and per-session scoreboard (the numbers of record for this campaign) |
| `HANDOVER.md` | current state and the cold-start prompt for the next session |
| `backup-session.sh` | exports the campaign patch set, records manifest/snapshots, commits and pushes |
| `patches/` | the latest cumulative campaign patch set (`git format-patch` relative to the campaign base) + manifest + snapshot history |

**Reference material read at seeding:** `~/caldera/` (`include/basalt/core/expert_tier.hpp`,
`src/core/expert_tier.cpp`, `src/core/expert_source.cpp`, `docs/model-file*.md`, `docs/changelog/`), `~/Strata/`
(`docs/BATCHED_DMA.md`, `docs/DETAILS.md`, `engine/src/core/expert_source.cpp`, `engine/src/core/verify.cpp`).
Those are reading references for mechanism questions only; no code, format or number is adopted from them
without re-earning it on our tree.
