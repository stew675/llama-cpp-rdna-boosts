# DIAGNOSTIC.md — the kill-switches, A/B arms, test hooks and diagnostics

Everything that exists to **switch a default-on feature off**, to **prove an arm ran**, to **bisect** a
regression or to reproduce a fault.  None of it is needed to run the delivery, and none of it changes the
default path unless you set it.  Companion to [`ENVIRONMENT.md`](ENVIRONMENT.md), which holds the opt-in
features, the tuning values and the options; both files carry the same section numbers, so a section here is
the switch half of the same subject there.

| class | meaning |
|---|---|
| **Kill-switch** | the feature is ON by default because it passed its gate; this variable exists to disable it for A/B, bisection or a workaround. |
| **A/B / test only** | not a supported mode: an arm whose only purpose is to be compared against, or to exercise a code path. |
| **Diagnostic** | does not change what is computed: it logs, dumps, or gates a debug helper.  Never set in production. |
| **Retired / removed** | not read any more; kept so a stale export is recognisable (§13, listed in `ENVIRONMENT.md`). |

Two idioms, **not** interchangeable: *presence-only* (`getenv("X") != nullptr` — any value, including `0`,
enables it) and *value-gated* (`1` enables, `0` leaves it off).  Each row names the one it uses; guessing wrong
is a classic time sink.  Every variable is latched once on first use, so it must be set before the process starts.

**A kill-switch is not a tuning value.**  Setting one changes which code runs, so a text or timing comparison
across it is a comparison of two builds, and the arm it creates is not the supported configuration.  Restore an
unset environment when you are done: a clean environment is already the full-speed, default-on configuration.

---

## 1. Compute buffers and the MoE arena

### 1.1 `GGML_COMPUTE_BUFFER_MARGIN_PCT` — **tuning**, default `10`, HIP/ROCm only

*No kill-switch or diagnostic in this section: its variables are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.1.*

### 1.1b `GGML_GLU_INPLACE` — **kill-switch**, default on (block 00)

A GLU may take the memory of its **gate**, so an FFN's gate, up and GLU output are not all live at once:
`GGML_OP_GLU` joins `ggml_op_can_inplace()`.  Only the gate is ever offered (aliasing the **up** would lose
the gate on a fused chain).  Value-gated; `0` restores the pre-r323 allocator.  Gate
`scripts/gate-glu-inplace.sh`; it is pinned `0` in `gate-fusion-alias-copy.sh`'s two trace arms.

### 1.2 MoE expert-cache arena

*The upstream `--moe-cache-mib` / `--moe-cache-cpu-share` options are TRANSLATED onto this engine (`--moe-cache-mib` sizes it as a total, `MOE_EXPERT_CACHE_MIB_TOTAL`; `--moe-cache-cpu-share` is accepted and ignored) — [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.2, gate `scripts/gate-moe-cache-cli.sh`.  Sub-2048 MiB budgets are supported since r634 (64 MiB/device technical minimum); an explicit small budget whose slab cannot fit falls back to the plain no-slab raw arena, an AUTO budget whose slab cannot be CREATED (reserve/work fit shortfall) also falls back to the plain automatic arena since r652, and a creatable slab that cannot host work + the minimum arena keeps the `GGML_CUDA_SLAB=0`-style streaming fallback (issue #136).  The model-load preflight's flat aux placeholder decline is re-evaluated at the derived draft reserve (issue #663).  `--moe-cache-fit` no longer re-arms upstream `llama_moe_cache`.  The CPU-miss MoE expert pool is the opt-in `MOE_CPU_MISS_POOL` arm (default OFF); its mode and tuning variables are catalogued in [`ENVIRONMENT.md`](ENVIRONMENT.md) §69 and the campaign is the reopened `wip/moe-cpu-overlap/`.**

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_EXPERT_CACHE_IDENTITY_PREF` | `1` | kill-switch | Whole-table identity placement: a table takes the decode band's identity fast path only at its FULL slot count, so a uniform placement one slot short drops *every* table off it.  When ≥ 96 % of the layers can have a full slot count, those get full residency and the coldest few are dropped to 0 slots.  `0` disables the identity drop-to-0 pass; since r627 `MOE_EXPERT_CACHE_NONCLIFF` defaults on and suppresses that drop-to-0 cliff (superseding it with the non-cliff planner when SIZING did not run), so restoring the pre-r117 uniform placement needs **both** `MOE_EXPERT_CACHE_IDENTITY_PREF=0` and `MOE_EXPERT_CACHE_NONCLIFF=0`.  Since r651 the pass is also allowed when type-pinned `need_full` tables are present (a mixed-precision set would otherwise have its eligible layers shrunk out of identity by the pinned-bytes reservation, issue #662). |
| `MOE_EXPERT_CACHE_FILL` | `1` | kill-switch | Fill-on-miss. |
| `MOE_EXPERT_CACHE_PROVISIONAL` | `1` | kill-switch | Provisional eviction during a pass. |
| `MOE_EXPERT_CACHE_PREFILL_SEED` | `1` | kill-switch | Seed the cache during prefill (the heat map is applied first). |
| `MOE_EXPERT_PREFILL_IN_PLACE` | `1` | **kill-switch** | An identity (fully resident) expert table is served **in place** in the prefill band, at any width — the op reads the arena directly, the scheduler skips staging/gather, and the prefill MoE fusions that read the expert table directly stand down for such a table.  Also covers the arena tier (a partly-resident table is served in place by admitting its used-and-missing experts); a table that cannot fit is declined whole and stages as before.  `0` selects the staged/gathered path (the two arms read the same bytes, so a logit difference is a bug).  The per-table decision follows RESIDENCY, so a cross-process **text** comparison pins the heat map (`MOE_EXPERT_HEATMAP=load`; `GREEDY-PURITY.md` §89). |
| `MOE_EXPERT_ALIAS_ROLE_CHECK` | `1` | **diagnostic / A/B** | Validates an expert-cache alias by SEMANTIC ROLE as well as device + layer.  The consumer resolves from a recycled scheduler `input_cpy` address, so a buffer recycled for a sibling role used to resolve the neighbour's table and serve the neighbour's arena in place.  `0` is the pre-r298 arm and how the finding was measured — a bisect knob, not a supported mode.  Census at WARN. |
| `MOE_EXPERT_TAKEOVER_FAULT` | unset = off | **diagnostic** | Breaks the identity take-over's own promise so the repair path is exercised.  `1`/`slab` evicts the table's arena through `moe_cache_evict_slab_range` (the original arm); `2`/`shrink` stands the table down through `stand_down_table_locked` (the B1 shrink path); `3`/`release` releases all arenas and disables the cache while the promise is live (the B2 release path).  With `1` the text equals the staged (`MOE_EXPERT_PREFILL_IN_PLACE=0`) arm while the exit census reads `broken>0 repaired>0`; ordinary runs read `broken=0 repaired=0`.  Never set in a real run.  A graph whose pending take-over promise was broken by this diagnostic declines CUDA/HIP graph capture (`moe_cache_capture_safe`) and runs directly, so the repair happens outside the capture (a transient bounce fill cannot be baked into a replayed graph).  Gate `scripts/gate-moe-promise.sh` (`MANIFESTS.md` 34). |
| `MOE_EXPERT_CACHE_SELFTEST` | unset = off | **diagnostic / test hook** | Value-gated; runs `moe_cache_selftest()` once at backend init when the cache is enabled and has no live tables: the synthetic table fill/byte-verify plus the deterministic B1 (shrink), B2 (release) and B3 (cgraph-scoped `moe_cache_pass_end`) GPU byte-verify sub-tests.  Skips when the cache already has tables; leaves zero residual tables, promises or counters (exit census remains `tables=0`, `resident=0.0 MiB`).  Never set in a real run. |
| `MOE_EXPERT_CACHE_SIZE_AT_PRIME` | `1` | kill-switch | Size the arena at the warmup, not the first real decode, and stop the seed at the prefill-reclaim boundary (the coldest, heat-ordered-last tables stay unseeded and fill lazily).  `0` restores the deferred sizing.  **The two arms differ in ARENA SIZE, not only in when the cost lands**: the priming sizing must not run `slab_extend` (the extension maps the reserve before the first wide prefill's graph exists, which is r74's `hipGraphInstantiate` abort), so the part of the reserve the model did not need stays unmapped for the whole run.  Measured (r440, one RX 7900 XTX gfx1100 / 24 GiB, Qwen4-35B-A3B UD-Q4_K_M, MTP n2, `-ncmoe 14 -c 32768`): `1` = arena 5545.3 MiB / 76.2 % residency / 112.5 t/s decode, `0` = 6483.8 MiB / 89.1 % / 117.4 t/s.  The priming sizing now logs the withheld size (`... NOT handed to the arena at the priming sizing ...`) so the trade is visible without an A/B. |
| `MOE_EXPERT_CACHE_SIZING` | `1` | **kill-switch** | Per-layer L1 arena slot sizing from the decode heat prior (blocks `0008`/`0012`): when identity placement did not fire, `MOE_EXPERT_CACHE_SLOTS=0`, and a decode-band heat prior exists, redistributes each device's L1 budget across layers by deterministic greedy marginal prior mass per slot byte. Keeps gate/up/down and multi-device split slot counts uniform per layer, preserves the decode/verify representability floor, and falls back to uniform with no prior, fewer than 2 layers, or infeasible floors. Covers the initial sizing and the movable-boundary slab steady re-arm; a shadow `SIZING=0` state tracks legacy slot/settle/availability, and under the slab the re-arm shortfall scales all stood-down layer targets to the post-drop budget instead of starving the last layers. `0` restores uniform per-layer placement. The `-lv 4` teardown prints `L1 sizing=marginal` or `uniform`. |  **Since r627** the planner cap is lifted for near-full layers by `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID` (below) and a vetoed/budget-denied drop falls back to the non-cliff planner (`MOE_EXPERT_CACHE_NONCLIFF`). |
| `MOE_EXPERT_CACHE_NONCLIFF` | `1` | **kill-switch** | Replaces the all-or-nothing drop-to-0-slots cliff when a device is a few percent short of full residency (blocks `0008` + `0012`, PR #627): it suppresses the identity drop-to-0 pass and, when per-layer SIZING did not run (`MOE_EXPERT_CACHE_SIZING=0`, or identity mode was otherwise off), runs the pure `moe-arena-fit-plan.h` planner (`non-cliff arena fit: N layers, slots min/max=..., zero_layers=0`), which plans each layer-device component independently, keeps slab `head_pad`/`slab_unit` byte accounting exact (including the `need_full` sibling deduction), and guarantees zero layers at 0 slots whenever a 1-slot floor fits.  Since r651 the fallback is skipped when every eligible layer is already at full identity (a mixed type-pinned set would otherwise shrink them to partial slots while reserving the pinned bytes), and eligible layers are placed before type-pinned ones.  `0` restores the legacy drop-to-0 cliff (combine with `MOE_EXPERT_CACHE_IDENTITY_PREF=0` for pre-r117 uniform placement).  Gate `scripts/gate-moe-sizing.sh` (gate 78). |
| `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID` | `1` | **kill-switch** | Deterministic Identity Graduation Pass over the marginal-mass planner (blocks `0008` + `0012`, PR #628): lifts the legacy `n_experts - 1` `id_cap` so near-full layers (`cur_slots >= 80 %` of `n_experts` after the greedy heap) may finish at full identity (`slots == n_experts`, restoring `#612` `GGML_SCHED_MOE_IDENTITY_NOSPLIT` and zero-L2 overflow savings), donating coldest tail slots only from layers with useful bytes on the deficit devices and within `MOE_EXPERT_CACHE_SIZING_PROMOTE_MAX_LOSS_PP` (default `0.15` pp, [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.2) with exact per-device `int64_t` budget and full rollback on infeasibility.  Shadow re-arm keeps promoted layers in the identity partition (slab candidates shrink only when the post-drop budget cannot hold them, with a `min_rep_floor` representability guard).  `0` restores the legacy cap bit for bit.  `-lv 4` sizing/re-arm/teardown prints `identity=N promote_id=on promoted=M loss=X.XXXXpp`.  Gate `scripts/gate-moe-sizing.sh` (gate 78). |
| `MOE_EXPERT_CACHE_DEDUP` | `0` | opt-in (end-user row in [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.2) | Decode/MTP cross-token routing-ID dedup (blocks `0008`/`0012`, PRs #602 + #584): collapses the `n_used * n_tok` routing ids to first-appearance unique ids before `access_locked` in `moe_cache_update_host`, and (PR #584) in the `devremap_prep_locked` lag-replay loop and the sub-mirror batch repair (`devremap_submirror_repair_batch`, PR #617); the full routing vector still drives the heat counters, `decay_call_locked` and the remap output loop. `1` enables; `0` is the raw per-entry loop (the default). ~36% of ids skipped in the Windows eager shape; 8.8% skipped on a Linux partial host-pool shape (`-ncmoe 24 -lme 8`, raw=46296 uniq=42213). The `-lv 4` teardown prints `decode_dedup=on/off (raw= uniq= skipped=%)`. |
| `MOE_EXPERT_CACHE_STEADY_REARM` | `1` | kill-switch | Settle the arena's slot count against the VRAM a prefill → decode drop returns, instead of the count latched at sizing (growth only, capped at the expert count, sticky per layer with the capacity it was achieved at).  `0` reproduces the pre-change behaviour bit for bit (the A/B arm).  Measure residually at **≥ 1000 generated tokens**: at 128 tokens the same change reads +1.8 %.  Record `archive/work/arena-steady-sizing/`. |
| `MOE_EXPERT_HEATMAP` | `1` | kill-switch | Persistent cross-run expert heat map: a long-horizon per-expert use count in a sidecar next to the model (`<base>.moe-heatmap`, one unified index per model — every shard shares it — geometry-keyed, atomic `tmp`+`rename`, debounced, non-fatal on failure); the next run seeds the arena with the hottest experts and allocates the hottest **layers** first.  Two counters per expert (combined and decode-only): the arena ranks by the decode one, the host pool's bulk layout by the combined one, and an older single-counter file still loads.  A placement prior only, so the output is bit-identical.  `0` restores the pre-change behaviour (read-only/disabled/clean runs skip the device D2H pulls and all sidecar writes, including exit/teardown, and a header-only stub never overwrites an existing sidecar); `load` (aliases `ro`, `read-only`) loads and seeds but never writes; a **read-only sidecar** is loaded and frozen too.  The mid-run flush cadence is `MOE_EXPERT_HEATMAP_DEBOUNCE_S` (default `600` s), `MOE_EXPERT_HEATMAP_MIN_DELTA` (default `1024`) and `MOE_EXPERT_HEATMAP_EXIT_ONLY` (`0`) — the tuning rows in [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.2.  **The map is an INPUT to greedy text** on a config where residency selects the MoE path, so a cross-process text comparison pins it (`MOE_EXPERT_HEATMAP=load`) — `GREEDY-PURITY.md` §89. |
| `MOE_EXPERT_HEATMAP_WIN32` | `1` | kill-switch | Windows only (block `0012`): enable load/save of the `MOE_EXPERT_HEATMAP` sidecar on Windows via Win32 helpers (staged `<path>.tmp.<pid>` -> `CreateFileA`/`WriteFile` -> `FlushFileBuffers` -> `MoveFileExA(MOVEFILE_REPLACE_EXISTING + MOVEFILE_WRITE_THROUGH)`; `GetFileAttributesA` for the read-only freeze). A read-only file or `MOE_EXPERT_HEATMAP=load` freezes it; `MOE_EXPERT_HEATMAP_DIR` selects an explicit sidecar directory. Unlike POSIX there is no cache-directory fallback when the model directory is unwritable. `0` restores the previous Windows behaviour: no prior is ever loaded or written. It does not change `MOE_EXPERT_SEED` (Windows default stays `eager`). A placement prior only, so the output is bit-identical; it is still an input to greedy text on a residency-selected path, so a cross-process text comparison pins it (`MOE_EXPERT_HEATMAP=load`) — `GREEDY-PURITY.md` §89. |
| `MOE_EXPERT_TRACE` | unset = off | **diagnostic** | Offline routing trace for `scripts/moe-trace-replay.py`, in a text format the replayer scores cache policies against.  Decode records come from the scheduler hook; prefill records cost one readback per prefill op.  The replayer's absolute hit rate is a model of the cache, not the cache — judge policies by their delta. |
| `GGML_MOE_CACHE_MAX_TOK` | device MMVQ band (16 on RDNA4; 8 on RDNA3 and NVIDIA) | kill-switch | Caps the **decode/verify band** (routed `MUL_MAT_ID` tokens the cache serves from the arena).  Defaults to the routed-expert MMVQ kernel's own band; `8` restores the pre-r31 band.  A non-numeric value silently yields 1.  Bounds every speculator's draft width (§3). |
| `MOE_EXPERT_CACHE_DECAY_PER_CALL` | `1` | kill-switch | The LFRU decay clock advances by `n_used` (one token's routed ids) once per decode policy call, before its accesses, in both the eager batch hook and the device-remap loop (one call late), so `MOE_EXPERT_CACHE_PERIOD` counts decode calls of one token's ids: the same schedule at T = 1, a call-width-times longer window in tokens at an MTP verify or an `n_parallel` batched decode call.  `0` restores the per-id clock (every routed id ticks it and the access decays).  Residency only — no arithmetic, no kernel: the text was identical in every measured arm (r471: two model classes, T = 1 and MTP-3, the auto and a 12 GiB arena) — but residency is still an **input to greedy text** on a partial arena (`GREEDY-PURITY.md` §89), so a text arm keeps pinning `MOE_EXPERT_HEATMAP=load`. |
| `GGML_MOE_DEVREMAP` | `1` | kill-switch | Sync-free decode-band device remap: a kernel maps the device routing through a per-table expert → slot map straight into `remap_dev`, so the eager hook no longer synchronises the whole backend once per routed op.  Same bytes, unchanged output.  Scope by construction: a cold source for EVERY expert, one unsplit table, no identity table, the decode/verify band only.  `0` restores the eager path.  Invariants: the map is rebuilt from `slot_dirty` on every slot mutation and the cold encoding depends on the slot COUNT; a covering pool's map is write-once after sizing.  Since r643 a PARTIAL pinned master (`table_cold_ok` with `slots < n_experts`) does NOT use this async cold map when cold UVA is on; it uses the current-routing sub-mirror repair path below (issue #653).  `GREEDY-PURITY.md` §82. |
| `GGML_MOE_DEVREMAP_SUBMIRROR` | `1` | **kill-switch** | Extends `GGML_MOE_DEVREMAP` to sub-mirror MoE tables (neither a pinned master nor a covering host pool exists, e.g. a partial host pool with `-lme N` below the set, or a Windows WDDM pinned-cap host pool where `dr_pool_ok == false`) for single-block decode/verify batches (`n_used * n_tok <= 256` and `t.slots >= n_used * n_tok`).  **Not Windows-only**: the map, miss/bad flags and inline miss repair run on Linux too (the Windows-only parts are the WDDM queue flush and per-ms stream re-kick); covering-pool mirror tables (`t.dr_pool_ok`) take the unchanged asynchronous path.  Since r643 a PARTIAL pinned master (`table_cold_ok(t)` and `t.slots < t.n_experts`) also takes this current-routing repair path: its repair loop emits the pinned cold ID (`slots + expert`) for an admission-rejected miss and fills admitted misses before the GEMM, instead of reading a cold expert a call late (issue #653); `=0` on that table declines device remap and uses the eager path.  Encodes resident L1 slots (`sl`), live L2 pool slots (`t.slots + ps`, tracked by `host_pool_t::gen`), or a `-1` miss sentinel in `dr_map_dev`; the single-block kernel sets miss/bad-id bits in the mapped-host completion word.  Hits execute with zero sync/upload; valid-id misses repair residency and overwrite `remap_dev` inline from `dr_lag_host`; bad/OOB ids or a 5 s timeout fall back to the eager host path.  `0` restores the pre-change eager path on sub-mirror tables.  The `-lv 4` teardown prints `device remap sub-mirror: submirror_hits=... submirror_repairs=... submirror_fallbacks=... (hit=...%, sync_free=...%, timeouts=..., enabled=...)` when the path ran. |
| `GGML_MOE_DEVREMAP_WDDM_EVENT_KICK` | **on** (Windows HIP only) | **kill-switch / A/B** | In the synchronous sub-mirror device-remap path, issues one lightweight `cudaEventDisableTiming` `hipEventRecord` after the `moe_cache_remap_kernel` launch (and its error check) and strictly before `ggml_cuda_win32_flush_active_comm_ex`, with no duplicate event records inside the `>= 1 ms` poll loop; the event pushes the UMD command queue promptly to KMD regardless of the blocking-site epoch skip.  `=0` disables the kick (micro-isolation arm).  Independent of `GGML_CUDA_WIN32_COMM_EPOCH_SKIP` and `GGML_MOE_DEVREMAP_ASYNC_1TOK`.  The `-lv 4` teardown line `device remap WDDM opt: event_kicks=... poll_ge1ms_waits=... poll_force_comm_flushes=... async_1tok_bypass=... stream_flush_merged=... (event_kick=..., async_1tok=..., epoch_skip=...)` is the census; on non-Windows it prints only when the cross-platform async arm actually ran, with `event_kick=0`/`epoch_skip=0`.  Blocks `0016` + `0019` (r744, contributor PR #726). |
| `GGML_MOE_DEVREMAP_ASYNC_1TOK` | `0` (off) | **opt-in** (end-user row in [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.2) | Cross-platform opt-in: `1` enables the `n_tok == 1` async `!submirror` bypass for a partial cold-capable table (pinned master or covering host pool) and `dr_remap_ev` reader-event tracking with cross-stream map overwrite/reuse guards; `0` (default) preserves the pre-r744 paths and creates no `dr_remap_ev` handles.  Blocks `0016` (r744, contributor PR #726). |
| `GGML_CUDA_MOE_NONID_GLU` | `1` | **kill-switch** | Non-identity decode gate+up+GLU fusion (blocks `0000`/`0006`/`0008`/`0011`, PR #629, r628): each lane's own slot remap is threaded through `mul_mat_vec_q_moe` (`gate_ids`/`gate_ids_stride`) so a partial expert arena with a published remap takes the fused `mmvq_glu` launch instead of standing down to the per-op chain.  P7b host-master and MMVF `need_full` identity guards stay; prefill MMB/MMQ callers still stand down `MIXED` for any slot remap.  `=0` restores the identity-only `moe_cache_table_serves` guard.  Bit-identical to the per-op chain (`gate-prefill-logits.sh --ab "GGML_CUDA_MOE_NONID_GLU=0"` at `--ub 1` and `--ub 4` both `0.000000 / 100.000 %`); the oracle is the `decode MoE fusions: mmvq_glu=<in_place>/<staged>` in-place delta; gate `scripts/gate-moe-nonid-glu.sh` (gate 79). |
| `MOE_HOST_POOL_COLD` | `1` | kill-switch | A pool-resident miss is read **in place** through the pool's device alias instead of being an arena fill (the same bytes the fill would have copied).  `0` restores fill-every-miss. |
| `GGML_MOE_GATHER_ONCE` | off | diagnostic | Gather each expert once per pass. |
| `MOE_PREFILL_STAGE_USED` | `1` | **kill-switch** | Whole-table used-expert prefill staging on the compute stream (block `0012`): when the pipelined staging buffer declines (tight VRAM / WDDM floor), stage only the routed experts of the table in one pass, reusing `stage_span_fill` (and `MOE_HOST_POOL_STAGE_SPAN_PARALLEL` when on) instead of the fragmented per-expert loop.  `0` restores the legacy `copy_experts` path.  Under `-sm tensor` split tables are accepted when `MOE_HOST_POOL_STAGE_SPAN_SPLIT=1` and `MOE_PREFILL_SPLIT_STREAM=1`; either switch `=0` restores the legacy sliced decline.  The `-lv 4` census prints `prefill_stage_used: calls=... (split=... delegated_from_gather=...) used_experts=... arena=... l2=... disk=...`. |
| `MOE_PREFILL_ZERO_COPY_L1` | `1` | **kill-switch** | Prefill zero-copy L1 hot experts (blocks `0006` + `0012`): staged prefill copies of an eligible table skip the VRAM-to-VRAM D2D copies of its L1-resident hot experts and register `(device, dst)` with the immutable arena + per-expert slot map; MMQ/MMB routed prefill kernels read those slots directly through `moe_cache_get_prefill_l1()`, while unsupported consumers and D2D drains call `moe_cache_materialize_prefill_l1()` first.  `0` disables the skipping and materialization registration.  Split `-sm tensor` slices are eligible under `MOE_PREFILL_SPLIT_STREAM=1` and `MOE_HOST_POOL_STAGE_SPAN_SPLIT=1`; `ggml_backend_cuda_set_tensor_async` / `set_tensor_2d_async` invalidate overlapping staged ranges, and every Meta decline clears child L1 ranges before returning false.  The `-lv 4` census prints `prefill_zero_copy_l1=on: arena_copies_skipped=... zc_hits=... materialized=...`. |
| `MOE_PREFILL_GATHER_STAGE_USED` | `1` | **kill-switch** | Delegate eligible unsplit pageable pool-backed prefill gather calls (`split_axis < 0`, `host_bytes == expert_bytes`, at least one disk-backed expert, above the decode-band token max) to `moe_cache_stage_used_table` so only the actually routed missing experts are read from storage.  Pinned-master gather, `-sm tensor` sliced gather unless `MOE_HOST_POOL_STAGE_SPAN_SPLIT=1` and `MOE_PREFILL_SPLIT_STREAM=1`, decode-band ops and 100% L1+L2 resident tables keep the legacy gather.  `0` restores the legacy gather everywhere; the `-lv 4` census reports `delegated_from_gather=`. |

**The r40 device-remap family stays deleted.**  `MOE_EXPERT_CACHE_DEVMAP`, `..._DEVPOLICY[_SPLIT]`,
`..._KSLOT`, `..._DEV_EAGER`, `MOE_HOST_POOL_POLICY`, the device mirrors, the device **policy** kernel, KSLOT,
deferred promotion, the device prefill tally and the cache-aware in-place prefill read were all removed: a
multi-session time sink, prefill slower, and the decode advantage never reproduced.  `GGML_MOE_DEVREMAP` above is
the deliberately minimal replacement — the policy stays on the host and only the slot-id lookup moves to a
kernel.  **Do not re-add any of it** (§13, `benchmarks/2026-11-01-host-expert-device-remap.md`).

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.2.*

### 1.2.1 Host-expert pool (`--host-experts pool`) — **no pinned master**

| variable / flag | default | class | what it does |
|---|---|---|---|
| `MOE_HOST_TIER` | unset | diagnostic | `pool` / `tensor` force the host-expert tier for an A/B; unset = the policy chooses. |
| `MOE_HOST_POOL_COLD_MULTIDEV` | **`1`** | kill-switch | A pool-resident expert is read in place by a device kernel at any device count.  `0` restores the single-device/single-slice restriction (the A/B arm); it also turns off the `GGML_MOE_DEVREMAP` pool cold source with it. |
| `LLAMA_HOST_MASTER_PINNED` | unset | A/B only | Force the pinned master even with `--host-experts pool` — the control arm. |
| `MOE_HOST_POOL_ALLOC` | **`thp`** | kill-switch / A/B | The pool's memory type (r715: all arms route through the unified host-allocation scope; `thp` is its DEVICE scope with deferred pin, adding `mlock`): `thp` = an anonymous `mmap` + `MADV_HUGEPAGE` + `mlock` region pinned/registered **after** the mirror is filled, released in unregister -> munlock -> munmap order (pinning is ~ms, and no zero page is pinned per 4 KiB page the fill overwrites).  Since the issue #556 amendment (block `0012`) every `thp` VMA starts on a 2 MiB boundary and its allocation length is rounded up to a whole 2 MiB, so khugepaged has no non-huge boundary PMD to collapse and does not trigger a KFD SVM invalidation / queue evict-restore (`issue #556`).  `portable` = `cudaHostAlloc(Portable\|Mapped)`; `plain` = `cudaMallocHost`; `mapped` = `cudaHostAllocMapped`.  **`portable` restores the older behaviour**; the `munmap` is load-bearing (`cudaHostUnregister` alone does not give the pages back on this stack). |
| `MOE_HOST_POOL_KFD_REARM` | **`1`** | kill-switch | A background 0.5 s poll started once a host pool is actually built (Linux + `GGML_USE_HIP` only): `open(\`/dev/kfd\`)` -> `AMDKFD_IOC_CREATE_PROCESS` -> `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)` -> `close()`.  This arms the fresh-KFD-context MES `SET_SHADER_DEBUGGER` state that keeps replayed graphs fast on the `issue #556` shape; it is a no-op where the ioctls are absent (compile time) or the kernel returns ENOTTY/EINVAL/ENOSYS, and `close` frees the 4 KiB proc-ctx BO each cycle (GTT flat).  **Caveat:** the fast state relies on a MES firmware side effect, not a documented API; the durable fix is kernel-side (`archive/work/issue-556-mmproj-speed/README.md` §10).  `0` disables the watchdog and restores the unarmed behaviour (a warm request reads ~48 t/s without `--mmproj`; the fast state decays at khugepaged's scan grid). |
| `MOE_HOST_POOL_BULK` | **`1`** | kill-switch / A/B | A **mirror** pool (`slots == n_experts`) is filled with one sequential read of the tensor straight from the GGUF (contiguous allocation, expert-major stride).  `0` = the per-slot fill (the A/B arm).  Not applicable to a partial pool. |
| `MOE_HOST_POOL_PLACEMENT_MODE` | **`dio`** | kill-switch / A/B | The transport of every **placement** read (mirror fill, load-time prewarm, band re-layout): `dio` = O_DIRECT, always, whatever `--load-mode` names, because a placement read is not a cache miss — the pool is not the read buffer, so a buffered `pread` first materialises the whole set in the page cache.  `buffered` = the A/B arm; a platform that refuses O_DIRECT falls back to it with one WARN.  **Placement only — the DEMAND transport is `--load-mode`** (§19), the one switch that deliberately does not follow it. |
| `MOE_HOST_POOL_PREWARM` | `1` | kill-switch | One-shot slot fill when a pool is built, ranked by the heat prior (then the prefill tally, then expert id).  A placement that would leave less than `_PREWARM_RESERVE_MIB` of `MemAvailable` is **DEFERRED** (slots exist, experts arrive on demand), because pinned memory can never be given back. |
| `MOE_HOST_POOL_SLICE_READ` | **`1`** | kill-switch | A `-sm tensor` fill reads only THIS device's slice of the host expert (the whole-expert read was double size).  A **strided** slice or a fused table keeps the whole-expert read.  Inert at one GPU.  `0` is the old read (A/B and bisect). |
| `MOE_HOST_POOL_DIO_FAULT` | unset | **diagnostic** | Makes the pool's file I/O report "not available on this platform" everywhere, so the demand fill/bounce/pool all fall back to the model mapping.  How `gate-host-pool.sh` reaches the `nodisk` fallback from Linux.  Never set in a real run. |
| `MOE_HOST_POOL_PIN_FAULT` | unset | **diagnostic** | Emulates the platform's latched pinned refusal: `1` refuses every pinned allocation from the start; `late` builds the pools, waits for the first routed op, then refuses the first bounce-ring grow — the field's sequence, which proves an already-built pool keeps serving.  The resulting mixture is the one arm whose arithmetic legitimately differs (~1e-5), so it is gated on the **logits**, never on the text (`GREEDY-PURITY.md` §95). |
| `MOE_HOST_POOL_PIN` | **`1`** | kill-switch | The pinned host tier's kill switch: `0` closes it for the whole run — no host pool, no bounce ring, no coalesced span ring, and every fill that needed them falls back to the pageable model mapping or declines (correct, slower).  For a Windows box whose loaded HIP runtime is the display driver's copy. |
| `MOE_HOST_POOL_OVERFLOW_ONLY` | **`1`** | **kill-switch** | Overflow-only L2 host-pool sizing (block `0012`): a host tensor whose experts all fit in the VRAM arena (`overflow_experts == 0`) gets **0** L2 slots and no pool; the derived/explicit budget is water-filled across overflowing tensors only, capped at `n_experts` per tensor (full mirror allowed) and enforced for late/stand-down tensors by `moe_pool_overflow_late_cap_plan()`.  `0` restores the legacy uniform/`COV` sizing across every host tensor.  `-lv 4` logs `host pool (overflow-only): ...` / `full-VRAM skipped` and the `host pool (L2): ... N full-VRAM skipped` census.  The `n_experts` cap is the r616 adaptation: capping at the bare overflow count removed the arena complement/sink headroom and regressed the partial-pool split prefill. |
| `MOE_STARTUP_FILL_PARALLEL` | **`1`** | **kill-switch** | Coalesced `qd=8` startup identity placement (block `0012`): deferred full-VRAM identity tables are grouped by host tensor, read once (O_DIRECT when available) and streamed double-buffered async H2D across devices through a bounded temporary pinned staging ring (≤ 64 MiB) that is freed before return (0 steady pinned bytes); a geometry decline or `MOE_HOST_POOL_FILL_FAULT` falls back to the serial per-table fill.  `0` restores the serial `alloc_table_locked()` identity path.  `MOE_HOST_POOL_FILL_FAULT` is preserved (the parallel path takes serial when it is active).  `-lv 4` logs `parallel startup identity fill: N table(s) from M unique host tensor(s), ... at qd=8 ...`. |
| `MOE_HOST_POOL_FILL_FAULT` | unset | **diagnostic** | Makes `expert_host_src()` fail for a **pageable** master ("no source for this expert").  It is how `gate-host-pool.sh` proves a failed fill ROLLS BACK and declines the op rather than serving the slot: byte-identical text, `FAILED fills: N`, `the slot is NOT resident`, `takeover=0`.  `1` faults every source; `N>1` from the N-th call (not gateable); `late` from each table's second call.  Never set in a real run. |
| `MOE_HOST_POOL_STAGE_BATCH` | `1` | kill-switch | `1` = a pool-backed prefill staging fills every expert-resident tier with one kernel launch; `0` = one `cudaMemcpyAsync` per expert (the A/B arm).  With the pool alias readable in place there is no host bounce left to amortise, so `0` is now equal or faster — see the transport note below, not the old figure. |
| `MOE_HOST_POOL_SINK` | **`1`** | kill-switch | The **eviction demote**: an admitted miss copies its arena victim into a free pool slot before the incoming fill overwrites it.  One extra D2H per admission against a disk read.  It **declines** (never lies) when there is no slot, when the geometry cannot express the copy, or when the copy fails.  The demote must be **expressible** (decided once at pool build): on `-sm tensor` the default split sink (`MOE_HOST_POOL_SINK_SPLIT=1`) assembles the device slices into one full-expert shared slot when they tile 100 % of `host_bytes`; `MOE_HOST_POOL_SINK_SPLIT=0` restores the pre-r615 structural decline.  **Disengaged on a near-mirror pool** (coverage gap < 4 %), and a prefill fill never honours the headroom.  `0` = no write-back. |
| `MOE_HOST_POOL_SINK_SPLIT` | **`1`** | **kill-switch** | Split-aware shared L2 eviction sink: each participating device demotes its D2H slice of an evicted arena expert into the shared full-expert host pool; the pool arms only when the registered device slices are non-overlapping and cover 100 % of `host_bytes` (even and uneven axis-0 row-strided / axis-1 contiguous splits).  Completion is tracked with device-global event rings and a Meta full-split scope, and reuse waits on slot, cold-stream and post-compute drains.  `0` disables the split sink and restores the structural decline (`sink split (...)` census at `-lv 4`). |
| `MOE_HOST_POOL_STAGE_SPAN_SPLIT` | **`1`** | **kill-switch** | Enable split-aware coalesced prefill span staging: sliced `-sm tensor` tables (`split_axis` 0/1) use the coalesced span path (axis-0 strided 2D copies chunked at 16,384 rows, axis-1 contiguous slices, span buffers sized by `host_bytes`, optional full-expert population of the shared L2 pool) and are eligible for zero-copy L1.  `0` declines split tables back to the legacy per-expert path.  Census `coalesced split-table spans (MOE_HOST_POOL_STAGE_SPAN_SPLIT=on): ...`. |
| `MOE_PREFILL_SPLIT_STREAM` | **`1`** | **kill-switch** | Forward the Meta backend's `moe_cache_prefill_stream` to every child device under `-sm tensor` (all-or-nothing; any child decline invalidates all child zero-copy-L1 ranges before returning false) and allow split tables through `moe_cache_stage_used_table` / `moe_cache_gather_host` delegation.  `0` restores the legacy sliced decline where the scheduler's full-table copy serves the prefill.  Census `prefill_stage_used: calls=... (split=... delegated_from_gather=...)`. |
| `MOE_DEVREMAP_SPLIT_COLD_SHARE` | **`1`** | **kill-switch** | Cross-device split decode cold-miss peer handoff: the first device to miss L1+L2 for a sliced expert reads the full expert once into a bounded portable pinned ring (default 32 slots, 128 MiB / `pool_ram_cap/8` cap, `MOE_DEVREMAP_SPLIT_COLD_SLOTS` tuning) and peer devices copy their slices from RAM; disabled during stream capture.  `0` disables the handoff and restores per-device bounce reads.  Census `split cold share (...)` at `-lv 4`. |
| `MOE_DECODE_MISS_PARALLEL` | **`1`** | **kill-switch** | Parallel decode-miss NVMe wave engine (block `0012`, PR #617): when the eager decode path or the sub-mirror inline-repair path has >= 2 unique disk-backed misses, prefetches up to `MOE_DECODE_MISS_QD` (default 12, `ENVIRONMENT.md` §1.2.1) through `pf_read_pool` with `g_mutex` released, filling drained L2 pool slots directly (`slot_state == 4`), reserved idle bounce-ring entries or portable `g_split_cold` slots while keeping at least one spare per ring.  Deferred transport re-open/escalation while a wave is in flight (`g_decode_io_inflight`), table identity + `g_tables_gen` re-validated after every relock, exception-safe RAII (`decode_io_wave_guard_t`), and `moe_cache_forget_all()` waits out in-flight waves before teardown.  Stream capture (`moe_stream_is_capturing`) and an active `MOE_HOST_POOL_FILL_FAULT` fall back to the serial stream-ordered path.  `0` restores the serial one-miss-at-a-time path; `MOE_EXPERT_CACHE_DEDUP` is reused unchanged.  Sub-mirror miss repair batches up to `MOE_DEVREMAP_MAX_JOBS` sibling tables per layer through the same engine.  `-lv 4` teardown prints `parallel decode reads (qd=N): W waves, E experts, X MiB, Y ms (Z MiB/s)`. |
| `MOE_HOST_POOL_STAGE_SPAN` | **`1`** | kill-switch | `1` = the prefill read of a run of ≥ 2 consecutive experts in neither tier is ONE aligned read per chunk into a pinned span buffer (a ~0.65 MiB read is latency-bound at depth 1).  `0` = one read per expert (A/B and bisect only).  The coalesced read runs in **both** fill modes — it reads the file either way — and a per-expert **buffered** read without it is a measured −41 % pair, so `0` also refuses the `buffered` transport (§19). |
| `MOE_HOST_POOL_STAGE_SPAN_PARALLEL` | **`1`** | **kill-switch** | Parallelise prefill span reads/upload (block `0012`): submit missing span reads through the persistent `pf_read_pool` worker pool up to `pool_fill_qd()` with two-deep pipelining and fail-soft per-expert fallback, issue one contiguous H2D per contiguous span, include isolated experts (`SPAN_MIN=1`), reuse drained span-ring entries via `cudaEventQuery`, and serve expert-aligned unsplit pageable uploads from L1 arena + L2 host pool through `moe_cache_stage_kernel` on the owning compute stream (recording `pool_slot_event` on each L2 read).  `0` restores the serial span/per-expert path.  `-lv 4` reports `parallel=on/off`, `qd`, ring depth, `bounce_ms` and `ring_wait_ms`. |
| `MOE_HOST_POOL_SHARED_BOUNCE` | **`1`** | kill-switch / A/B | `1` = ONE bounded pinned bounce ring per device shared across every table on it (`MOE_HOST_POOL_BOUNCE_SLOTS`, default 32, in `ENVIRONMENT.md` §1.2.1), instead of one grow-only ring per table.  A drained entry is reused, a too-small idle entry is regrown, and a full ring waits on the oldest fitting entry; entries are sized to the device's largest pageable expert stride.  On Linux gfx1201 this cut the pinned bounce ring 192.3 → 7.4 MiB (Qwen3.6-35B-A3B `-lme 4`) and 1322.6 → 22.1 MiB (Qwen3.5-122B `-ncmoe 48 -lme 4`), bit-identical greedy text.  `0` restores the unbounded per-table rings (the A/B and bisect arm). |
| `MOE_HOST_POOL_SHARED_SPAN_RING` | **`1`** | kill-switch / A/B | `1` = ONE `cudaHostAllocPortable` coalesced span ring shared across all devices, with cross-device hand-over draining the previous device's event on its own device before rebinding, instead of one ring per device; entries pre-size to the largest eligible table chunk (`+ 2 * align`) so a rising table size does not re-pin the ring mid-run.  On a single device the ring is unchanged; on 2+ devices it caps the ring at one copy instead of one per device.  Validated on 2-device gfx1201 Linux at r615/r616 (and by the contributor on 2x R9700 Windows).  `0` restores the per-device rings. |
| `MOE_HOST_POOL_SPAN_TWO_TIER` | **`1`** | **kill-switch** | Split-aware two-tier coalesced span ring (block `0012`): the shared portable ring's pinned ceiling stays `<= 32 * full_alloc` (`128` units) but is partitioned into **16 large + 64 compact** entries (`MOE_SPAN_RING_CAP=80`) when compact allocation fits; `compact` is reclassified strictly from `raw_bytes <= compact_alloc` on every acquire, growth/promotion/regrow all honour the byte budget, and `span_ring_layout_invalidate_locked()` on registration/forget re-derives the layout.  `0` restores the legacy 32-entry uniform span ring.  `-lv 4` census prints the ring partition `N entries (M compact + K large) ... [split|unsplit: 64 compact + 16 large]`. |
| `MOE_HOST_POOL_SPAN_PEER_REUSE` | **`1`** | **kill-switch** | Cross-device portable span-ring peer reuse (block `0012`): a completed split-table span read (`-sm tensor`) leaves a read-only full-expert tag (`cache_host`, range, source offset) in the shared portable ring and sibling GPUs serve missing experts from it with zero storage reads; per-device reader events (`ev_dev[]`/`ev_mask`) are recorded before H2D and polled/drained before any reuse, cached entries are last-resort LRU victims and a protected host is preserved while growing is possible, and `span_ring_forget_locked()` clears dead tags/events on teardown.  `0` disables peer reuse (per-device storage reads as before).  `-lv 4` census prints `coalesced span peer reuse (...): N peer_span_hits, M experts, X MiB saved`. |
| `MOE_HOST_POOL_FILL_ORDER` | **`offset`** | kill-switch | Order of the pool's bulk fills (band re-layout, and the load-time prewarm): `offset` = ascending expert id, i.e. ascending file offset; `rank` = the heat order, a random walk over the file.  The fill *set* is identical either way. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.2.1.*

### 1.3 The movable-boundary slab (block 06) — `GGML_CUDA_SLAB`, default **on** (Windows HIP: **off**)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_SLAB` | **on**; **off on Windows HIP** | kill-switch | `0` disables the slab: the plain `cudaMalloc` path returns, with the pre-slab failure mode (a later wide prefill aborting).  The only up-front opt-out.  **On Windows HIP the default is `0`** (r493, contributor PR #484): arming the movable-boundary slab access-violates inside `amdhip64_7.dll` (`hipMemSetAccess() + 0x3F`, `0xC0000005`, 11.8 s into a host-offloaded load on the reporter's box).  The slab is armed **only** for a host-resident-expert model, so that is exactly the crashing configuration and no other Windows run loses it; the init line names the arm that ran and `GGML_CUDA_SLAB=1` still overrides.  **Since r506 the PEER grant is not attempted at all on Windows HIP** (`hipMemSetAccess` access-violates on a non-owner descriptor, contributor PR #496, `INVARIANTS.md` r506): the slab now grants OWNER access only there, `ggml_cuda_slab_peer_copy_ok()` answers "stage" for every pair and cross-device copies take the pinned-host path.  **Since r515 (contributor PR #500, `INVARIANTS.md` r515) the OWNER grant is measured working** on WDDM, and the default stays `0` for cost instead: a direct `amdhip64_7.dll` probe shows `hipMemCreate(S)` consumes 1x S commit and `hipMemMap(S)` another 1x S commit plus 1x S physical host RAM (and 1x S non-local aperture), so `GGML_CUDA_SLAB=1` there caps each GPU's slab at the remaining devices' fair share of `min(35% TotalPhys, (avail_commit - 4 GiB)/2, avail_phys - 4 GiB)` and logs `capping WDDM VMM slab X -> Y GiB` when it binds; the pinned pool's WDDM cap adds the other devices' mapped slabs (`ggml_cuda_slab_mapped_bytes_other`). |
| `GGML_CUDA_SLAB_NARROW2` | **on** | **kill-switch** (A/B) | Routes an **auxiliary** context's COMPUTE buffer to a pinned region of its own at the top of the slab's reserved VA instead of the work pool's single narrow base, where it would **alias** the target's view.  Two slots: a **draft** context and a context that **borrows** another's memory (`ctx_memory`).  Chosen from the allocating context's own identity through a **thread-local**.  `0` makes such a context bypass the slab entirely.  A pinned region is charged to the *arena* and it is inert when neither context exists (every default run).  Since r560 an upstream HOP-11 shared-buffer draft (`sched_child`) allocates in its parent's shared compute pool and pins NO narrow-2 region; the pinned region remains for an unshared draft (`LLAMA_SHARE_COMPUTE_BUFFERS=0` or a refused share), and pinning from the parent's shared size was issue #560. |
| `LLAMA_SHARE_COMPUTE_BUFFERS` | **on**, except a Meta (`-sm tensor`) split since r563 | **kill-switch / A/B** | Upstream HOP-11 draft/target compute-buffer sharing.  `0` gives a child (draft) context its own compute buffer.  A Meta split always declines sharing because the Meta buffer reset callback would bump the shared pool generation on every allocation and disable graph reuse (issue #562, r563); on simple CUDA backends sharing stays on and graph reuse is preserved.  Inert without a child/draft context. |
| `GGML_CUDA_LOW_FREE_MIB` | `512` | **diagnostic**, kill-switch | Warn once per device when an allocation leaves less free VRAM than this (`0` disables).  Nothing is refused — it is the number a "slow"/"aborted" report is missing, including the run's free-VRAM low-water mark.  Skipped while the slab is armed. |
| `GGML_CUDA_WDDM_FREE` | **on** (Windows only) | **kill-switch** | `cudaMemGetInfo` returns the smaller of HIP's free figure and the adapter's **WDDM** figure, i.e. every process on the card, so the slab, the cache sizing, `--fit` and `GGML_CUDA_MIN_FREE_MIB` see what another process holds.  Since r572, on a discrete GPU (`!integrated`) that figure is also clamped to this process's remaining WDDM local-VRAM budget (`D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL`: `Budget - CurrentUsage`), and the once-per-device INFO line adds `(local-budget clamped)` when that bound is the smaller one; APUs/iGPUs are unchanged.  `0` keeps HIP's figures.  Inert off Windows. |
| `GGML_CUDA_POOL_WIDE` | **on** | kill-switch | While the wide (prefill) band is armed, the legacy workspace pool serves its **large** temporaries from the slab's wide-phase auxiliary region instead of caching them outside the slab.  `0` keeps every pool allocation outside. |
| `GGML_CUDA_GRAPH_TRACE` | off | diagnostic | Traces the graph capture state machine and, at exit, reports how every `graph_compute` was served (`direct` / `replay` / `capture` / `properties_changed`).  **Read the census, not the capture lines**: a captured graph that is never replayed still logs captures. |
| `GGML_CUDA_SLAB_STATS` | off | diagnostic | Per-device slab accounting at the arm/drop and destructor (`free`/`free_min`, `outside_max`/`outside_failed`, `pool_wide`, `wide[n_pop hole inval rebase aux_refused]`).  `hole=0` and `outside_failed=0` are the acceptance signals.  The `work=… MiB (narrow=… ring=… wide_aux=…)` field is the layout: `narrow` is the always-resident decode band and `wide_aux` the prefill transients' home **inside** the slab, so a `narrow` that grew to the prefill view's size, or `aux_refused > 0`, means the wide band is not serving them and they are drawing on the outside headroom instead (r366, `INVARIANTS.md`). |

**Which peer copies stage, and the only oracle for that decision (r511).**  `ggml_cuda_slab_peer_copy_ok()` gates
every raw cross-device copy around the slab, and its answer is a *cost* decision in one direction and a crash
avoidance in the other -- so a run that stages says nothing unless it names itself.  At `-lv 4` each
`(src, dst)` **physical** pair prints once, when it is first asked:

```
I ggml_cuda_slab_peer_copy_ok: peer copy 0 -> 1 touches slab memory whose grants do not cover both ends (granted 0x0, needed 0x7); staging it through host memory
```

Both endpoints are checked and both are ORed into `needed`, so the asymmetric shape (one card on an owner-only
slab, its peer on plain `cudaMalloc`) stages too.  Non-vacuity on this box: three 27 GiB R9700 slabs refuse 3 of the
6 ordered grants and every cross-device copy in that arm stages (`granted 0x0 needed 0x7`); the 1- and 2-device
slab arms print **nothing** because their grants are complete and the copies are direct.  A run whose grants are
complete and which prints this line is a different question (the mask is process-wide, so one refused pair stages
every pair) -- read `granted`/`needed`, not the line's presence alone (`INVARIANTS.md` r511).

**The VMM-region variant (r518, PR #505).**  `ggml_cuda_vmm_region_peer_copy_ok()` applies the same rule to live
`ggml_cuda_vmm_region` ranges (`--kv-window` / `LLAMA_KV_REGION`) and prints its own one-shot line per
`(src, dst)` physical pair from `-lv 4`:

```
I ggml_cuda_vmm_region_peer_copy_ok: peer copy 0 -> 31 touches VMM region memory whose grants do not cover both ends (granted 0x1, needed 0x80000001); staging it through host memory
```

It is reached from `ggml_cuda_slab_peer_copy_ok()` after the slab mutex is released, so an endpoint inside a live
region is staged whenever the region's `cuMemSetAccess` grant intersection lacks either physical endpoint (Windows
WDDM/HIP grants owner-only; Linux grants peers best effort).  With no live region the query is a single atomic
count load and prints nothing.  `GGML_CUDA_VMM_REGION_SELFTEST=1` exercises the live and freed region through the
query, using an ungranted physical ordinal (31, outside `GGML_CUDA_MAX_DEVICES`) as the platform-independent
negative arm (`INVARIANTS.md` r518).

**The Windows WDDM slab cap (r515).**  Under `#if defined(_WIN32) && defined(GGML_USE_HIP)` the slab's `want`/`va` are capped per device against available host commit/2 and physical RAM (a 4 GiB safety margin) and 35% of TotalPhys across all GPUs; when the cap binds `-lv 4` prints `capping WDDM VMM slab <want> -> <cap> GiB (avail phys ..., avail commit ..., N device(s) remaining; hipMemMap uses 1x phys + 2x commit)`.  The pinned-pool WDDM reservation cap adds `ggml_cuda_slab_mapped_bytes_other(ggml_cuda_get_device())` -- the device-table position, not the runtime ordinal -- so a multi-GPU slab pair and the pool stay under the shared cliff.  Inert on Linux/CUDA.

**The Windows WDDM pinned-pool headroom guards (r539, PR #535).**  `ggml_hip_win_shared_mem_budget()`
walks every visible discrete adapter (a mirrored pinned/shared base from `max_d` plus each adapter's
local-VRAM overflow from `sum_d`), and `win32_wddm_pin_headroom_ok()` enforces a live hard ceiling of
`AvailableForReservation - min(AvailableForReservation/8, 2560)` MiB before the auto-sized pool
(`table_pool_locked`), bounce-ring growth (`bounce_acquire`) and coalesced span-ring growth
(`span_buf_ensure` / `span_buf_acquire`).  The WDDM ceiling guard is disabled by `MOE_HOST_POOL_WIN32_SHM_PCT=0`
(which also disables the prospective cap); `MOE_HOST_POOL_RAM_PCT=0` leaves it live unless that switch is
also `0`.  Since r610 the same check also enforces a separate Windows system commit headroom
(`MOE_HOST_POOL_COMMIT_HEADROOM_MIB`, default `4096` MiB; `0` disables it) against
`GlobalMemoryStatusEx().ullAvailPageFile`, so a refused pin growth falls back to pageable before WDDM commit
swap-write storms — independent of `MOE_HOST_POOL_WIN32_SHM_PCT`.  Inert on Linux/CUDA; the Windows arms are the
contributor's (r539 evidence model).

**The slab's fit test, and which term gives way (r440).**  A slab that cannot be created prints the whole
arithmetic (free VRAM, reserve, headroom, draft/aux, work, arena floor, transport) and the `MIN_ARENA_MIB` value
that *would* have fitted; there is no variable here, only the one-shot message, so a report that quotes it has
already named its own cause.  Two decisions are worth knowing when reading it:

* the **transport region** is yielded (dropped for the run) rather than the cache when `work + floor + transport`
  fails but `work + floor` fits — `GGML_SCHED_STAGE=0` is the same trade made by hand (`ENVIRONMENT.md` §1.3.1);
* the **draft/aux reserve** is the term a speculator adds, and for an embedded MTP head it is the *derived*
  context estimate, not the flat constant: a bigger reserve is a smaller arena (`ENVIRONMENT.md` §1.3.1).

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §1.3.*

---

## 2. Scheduler and H2D staging (block 06)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_SCHED_STAGE` | on | kill-switch (value) | Master switch for the whole-shard H2D staging path. |
| `GGML_SCHED_EVENTS` | **not read** | **retired (r385, 2026-11-30)** | No longer read: the scheduler creates its per-backend events only when it has more than one graph copy (upstream's own condition), so a single-copy configuration takes the full-synchronize fallback, which is **stronger** ordering than the event wait — this direction cannot break the pre-r12 `-sm layer` + host-expert ordering this switch existed for.  Retired on the measurement, not on taste: the arm was live only at `n_copies == 1`, where 35B-A3B Q8_0 `-ncmoe 48` on 1 device read **1707.06 ± 2.83** t/s at pp2048 with it and **1703.81 ± 3.02** without, and `-ncmoe 24 -sm tensor` on 2 devices read 4740.92 ± 131.05 / **4754.13 ± 175.14** / 4706.10 ± 250.66 (on / off / on) at pp512 — `−0.2 %` and inside the CI everywhere; on the `-sm layer` shape its 861 → 1072 t/s figure came from, `n_copies > 1` created the events regardless, so it was inert there.  A leftover export is ignored.  `DECISIONS.md` D103, `WORKLOG.md` 261130.014. |
| `MOE_GATHER_MASK` | `1` | kill-switch | One used-expert **bitmap** pass instead of one routing scan per gather block, engaged when the scan volume it replaces is at least `1e8` (a decode routing is five orders below that, so the decode band keeps the scan).  It replaces a test, never a byte of a copy, so text and logits are identical.  A failed allocation or build falls back to the scan.  `0` restores the per-block scan.  Census `N by the used-expert bitmap` (`-lv 4`); `GREEDY-PURITY.md` §104. |
| `MOE_GATHER_MASK_FINE` | `1` | kill-switch | The bitmap is allocated **fine-grained** on HIP (`hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)`) instead of with `cudaMalloc`.  Correctness, not tuning: on gfx1201 + Windows the bitmap's contents are intermittently lost across the one kernel boundary it crosses while the async-input batch uploads are pending, and the gather then SKIPS every row of an expert that is routed (NaN prefill, ~1 start in 4 -- issue #398).  `0` restores the plain device allocation (the A/B: identical text).  A driver that refuses the fine-grained pool falls back to `cudaMalloc` with a `WARN`.  Allocation line `used-expert bitmap N word(s) in <type> memory` (`-lv 4`); gate `scripts/gate-gather-mask.sh`; §38. |
| `GGML_SCHED_MOE_DUP_SPLIT` | **on** | kill-switch | A second `MUL_MAT_ID` consumer of the weights the current split stages starts a split of its own.  Required for correctness as well as throughput: merged, the second consumer reads the slots staged for the first one's routing.  `0` restores the merged split.  `GREEDY-PURITY.md` §43. |
| `GGML_SCHED_PREFILL_MOE_MERGE` | **on** | kill-switch | Prefill MoE up+gate split merge (block `0012`, PR #622): `ggml_backend_sched_split_graph` keeps a same-layer prefill `MUL_MAT_ID` up+gate pair that shares both activation input (`src1`) and routing ids (`src2`) in one split so the backend's existing `pair=` fusion can fire under `-cmoe` on identity and staged/overflow tables alike.  `down` (a different `src1`), a re-staged weight (`GGML_SCHED_MOE_DUP_SPLIT`), routing ids computed inside the split (issue #129) and a layer change still start their own split.  The Meta `stage_input` form declines a ring slot already claimed by a pending entry in the same split (e.g. `GGML_SCHED_PIPELINE_BUFS=1`) and falls back to the copy path; `ggml_cuda_slab_stage_set()` re-derives the requested stage region on the narrow -> wide transition when it was cleared idle, so a merged prefill graph that fits the narrow compute buffer still arms the staged transport.  `0` restores the exact legacy per-op prefill split layout (`pair=0/0`).  No arithmetic change: prefill-logit **0.000000 / 100.000 %** against `=0` on Qwen4-35B-A3B UD-Q4_K_XL `-ncmoe 40` (identity and `MOE_EXPERT_CACHE_MIB=4096` staged), greedy text identical.  Decision table `tests/test-sched-moe-merge-plan.cpp`. |
| `GGML_SCHED_SYNC_GRAPH_INPUTS` | on | kill-switch | A split input that is (a view of) a user graph input takes the **synchronous** copy instead of the async H2D (the recurrent-state copy is always consumed through such views).  `0` restores the older behaviour. |
| `GGML_SCHED_ASYNC_LARGE_HOST_INPUT` | **unset = a host split input above 1 MiB is copied synchronously** | kill-switch (A/B and bisect only) | `1` restores the **async** copy for a host split input above `GGML_BACKEND_ASYNC_SNAPSHOT_MAX` (1 MiB) that is not a weight: above that limit nothing snapshots the source, and the case that bites is a CPU split's output written **in place** (the token embeddings) while a queued copy is still pending — a corrupted prefill that stays fluent.  Upstream copies every host input synchronously; this is that guarantee for the large ones only. |
| `GGML_SCHED_DEBUG` | unset | diagnostic | Scheduler debug output. |
| `GGML_SCHED_DEBUG_REALLOC` | unset | diagnostic | Log buffer reallocations. |
| `GGML_META_SEG_ASYNC` | **on** | kill-switch | The meta backend's row-aligned segmented `set_tensor_async` splice: one async setter per (segment, repeat, device) plus one for the MMQ tail pad, instead of one synchronous call.  Mid-row ranges stay synchronous by design.  `0` restores the fully synchronous setter. |
| `GGML_META_SEG_DRAIN` | **on** | kill-switch | Drains a queued async segmented upload before the **synchronous** splice of the same tensor: the async arm queues a zero guard up to 512 bytes past its range, and an unordered synchronous splice can zero the first bytes of the next chunk (real weight data).  The symptom is a per-**load** difference (each load internally deterministic, two loads of one file different).  `0` restores the pre-fix ordering.  Gate `scripts/gate-meta-seg-drain.sh` (it asserts the transition fires, so the protection is not vacuous). |
| `GGML_META_SEG_DRAIN_LOG` | off | diagnostic | One INFO line per segmented-upload drain — without it a passing run does not disprove a stream-ordering race. |
| `GGML_META_SS_VERIFY` | off | diagnostic | `1` recomputes every outermost meta split-state cache hit and aborts on a stale entry. |
| `GGML_META_COMPUTE_HEADROOM` | `128` | diagnostic | Views **per static tensor** the meta backend's *first* compute-container context holds.  The container grows past it, so this is a first-context size, not a limit; a smaller value only makes it grow sooner (logged at DEBUG). |
| `GGML_META_SS_SCRATCH` | **on** | kill-switch | The split-state pre-warm walk keeps its scratch in a reused per-thread `monotonic_buffer_resource` instead of allocating one heap node per visited tensor on every graph re-allocation.  Inert on the computed states.  `0` restores the heap containers. |
| `GGML_STAGE_TRACE` | unset | diagnostic | Per-tensor trace of the staging path. |
| `GGML_STAGE_META_REDIRECT` | off | **A/B only — it bypasses the cache's view** | Skips the expert cache's staged **identity view** and redirects blindly (point the split's tensor at the staged slot, no `moe_cache_pass_view`).  A routed expert table's consumer does not read `simple_tensor->data`: it asks the cache, so a table the cache answers for (an identity table, or a prefill remap published by `pf_in_place_locked`) is then read from the arena while the drain never filled the split input.  On every shape measured here the cache declines those prefill-width ops, so this arm reads the same text as the default (`scripts/gate-stage-keepup.sh` section G) — which is exactly why the view is *registered* rather than assumed.  Not a correct configuration in general; `GGML_STAGE_META_INPLACE=0` is the honest A/B (the drain copy). |
| `GGML_STAGE_META_INPLACE` | **on** | **kill switch** | `0` restores the pre-r501 Meta drain: every staged ring slot is copied device-to-device into the split input before the consumer runs.  On (`1`) the transport consumes the slot **in place** — the expert cache registers it as an identity view of the table (`moe_cache_pass_view`) and a dense host weight is read through the tensor — so the copy disappears (measured on 2 cards `-sm tensor`, Flash-Next IQ3_XXS, 89k prompt, `-ub 8192`: **+1.5 %** at 39.9 % coverage, **+2.9 %** at 60.0 %, one text hash on both arms).  It is on by default because it is strictly less work; both arms read the same bytes, so a text or logit difference between them is a bug.  Gate `scripts/gate-stage-keepup.sh` section G; `INVARIANTS.md` r501. |
| `GGML_STAGE_NO_RESTORE` | off | diagnostic | Skip the redirect restore (debug only — unsafe). |
| `GGML_STAGE_GATHER_SCRATCH` | off | diagnostic | Force the gather scratch path. |
| `GGML_SCHED_PREFETCH_AFTER` | **on** | kill-switch | The split-input prefetch's **post-compute** pass (r458, issue #434): the prefetch had always declined a next-split input the current split produces -- exactly a CPU split's input under a routed MoE -- so each hosted layer's copy fell to `copy_input`'s synchronous fallback, a full source-device synchronize plus a blocking copy per input (**16 per decoded token at `-ncmoe 8`**).  The pass now queues those `get_tensor_async` copies stream-ordered after the split's compute and covers both passes with the one event the next split waits on.  `0` restores the pre-r458 arm (one synchronize per input).  A Meta (`-sm tensor`) backend is covered since **r459**, when its planner learned to serve the window of a VIEW whose split state was never established (r458 declined the pass there, which is why a tensor split was neutral in that cut).  Gate `scripts/gate-sched-prefetch.sh` (its section B requires the pass to FIRE through the Meta backend); `INVARIANTS.md` r458/r459. |
| `GGML_SCHED_PREFETCH_LOG` | off | diagnostic | One INFO line per prefetch (`ggml_backend_sched_prefetch_inputs: split N -> M: prefetched K input(s), D of them after the split's compute`).  It is the only oracle for *which* pass queued a copy -- the two arms produce identical text, so a text hash cannot tell them apart, and it is how the gate proves the post-compute pass is not vacuous.  `-lv 4`. |
| `GGML_SCHED_COPY_EVENT` | `per-copy` | kill-switch (value) | The cross-backend split-input copy is ordered on a **per-copy** event instead of the backend's shared per-device `copy_event`.  A queued HIP stream wait resolves against the latest record of its event, so a copy still in flight re-records the shared event and re-binds consumers already queued on it — independent copies serialize.  `shared` restores the single event.  Bit-exact and throughput-neutral on this box; the win is on a box where two cross-backend copies overlap. |
| `GGML_MOE_HOST_OFFLOAD` | **`1`** | kill-switch | A routed `MUL_MAT_ID` whose expert bank is in the HOST-EXPERT tier is offloaded to the GPU at **every** ubatch width instead of being judged by `GGML_OP_OFFLOAD_MIN_BATCH` (upstream's, default 32) above the cache band.  The band relaxation covered decode; the 17..31-token window above it used to take the CPU, where the generic premise (a host weight is uploaded whole) does not hold — the GPU arm streams only the routed experts through the pool's read engine.  `0` restores the pre-r305 decision.  A plain CPU-buffer expert bank, the APU GTT store and a Meta-merged weight are unaffected.  A change here also owes a short-prompt arm at the default `GGML_OP_OFFLOAD_MIN_BATCH`.  `0` also restores the shape under which upstream's `--moe-cache-cpu-share` used to reach the graph (its CPU arm is built only when this relaxation answers "no") — a curiosity since r507: that option is accepted and ignored, and upstream's engine is dormant from the command line, so no delivery run builds that arm (`ENVIRONMENT.md` §1.2, `INVARIANTS.md` r507). |
| `GGML_SCHED_IDS_NEGATIVE` | **`1`** | kill-switch (value) / bisect | The scheduler's used-expert readback SKIPS a routing id `< 0` instead of asserting on it (r507, issue #494): an expert this arm does not own cannot be staged, and the id space's owner for a negative id is upstream's `llama_moe_cache` `cpu_map` (`-1` for every expert its CPU arm does not compute), which the C API still reaches.  The UPPER bound stays an assert.  `0` restores the pre-r507 `GGML_ASSERT(id >= 0 && id < n_expert)`.  Two facts make the arm gradable: the skip is counted per host table (`-lv 4`: `negative routing ids skipped: ... N so far, M over the graph`) and it cannot move a token (the staged expert set is the same). |
| `GGML_SCHED_IDS_NEGATIVE_INJECT` | `0` | diagnostic (fault injector) | Feeds N synthetic `-1` routing ids through that readback test.  The skip is unreachable from a delivery run once upstream's engine is dormant, so this is what proves it on a live graph: with the default `GGML_SCHED_IDS_NEGATIVE=1` the run skips them, counts them and reads the SAME text; with `GGML_SCHED_IDS_NEGATIVE=0` the restored assert fires — the gate's in-fix non-vacuity control (`scripts/gate-moe-cache-cli.sh`, arm `ids-neg-bisect`).  Never a supported mode. |
| `GGML_MOE_CACHE_STAGE` | on | kill-switch | A whole-table staging copy is filled from the arena for the experts already resident and from the pinned host master for the rest, so only the non-resident experts cross PCIe.  `0` restores the full table upload.  It declines (with a WARN naming the reason) for a table the slab stood down mid-prefill, an unpinned master or a geometry mismatch.  **Each arm wins somewhere**: `0` is 5–10× slower for any *pageable* master, staging is the stable arm for a high-residency pinned master across 2 devices, and `0` is ~13 % faster for a low-residency pinned master on ONE device (where the one-launch fill kernel is a worse engine). |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §2.*

---


*`--spec-draft-mtp-vocab`'s arm census lives at `-lv 4`: one line per MTP draft context, and it is the ONLY
oracle for which of the three arms ran (`mtp_draft_vocab = N (runtime subset of R rows[, mapped through the
file's d2t table])` / `mtp_draft_vocab: d2t draft-vocab trim (draft_vocab_size = D)` / `mtp_draft_vocab: full
vocabulary (no subset requested, no d2t)`), plus the two fallback warnings (`... declined; using the file's
d2t draft-vocab trim` / `... declined; drafting over the full vocabulary`), and since r623 the untrimmed
subset's selector in the `mtp_draft_vocab_get` line (`balanced: ascii=… cjk=… other=… fixed=…` or `prefix
(id < N)`).  Two arms can produce IDENTICAL text — the target verifies either way — so a text hash cannot tell
them apart.  `ENVIRONMENT.md` §

Since the `auto` value of `--spec-draft-mtp-vocab` (block `0012`/`0013`/`0014`/`0017`/`0019`), the same `-lv 4` census also carries the resolution line: `mtp_draft_vocab_auto_resolve: mtp_draft_vocab auto: resolved to N (balanced|prefix): ascii a/A (p%), cjk c/C (p%), other o/O (p%); head R rows, n_devices D, width N * D < R` or `llama_context: mtp_draft_vocab auto -> N (...)` / `mtp_draft_vocab auto -> no subset (reason); leaving the file's d2t trim|the full vocabulary`, followed by the usual arm line (tagged `, auto` on the subset line).  The estimator logs `--spec-draft-mtp-vocab -1 (auto): subset estimate ...` from `common_mtp_vocab_subset_for` when the `--fit` and slab reserves are charged.  `LLAMA_MTP_VOCAB_BALANCED` and `LLAMA_MTP_VOCAB_FALLBACK` keep their meaning; `auto` evaluates the active balanced/legacy arm and leaves the r464 fallback on; `gemma4`/`gemma4-assistant` auto resolves no subset (measured cuts below ~245760 halve acceptance; explicit N overrides).

## 3. MTP / speculative decoding

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_MTP_DRAFT_DEV_H` | **`1`** = ping-pong on | kill-switch | `0` restores the host D2H+H2D `h_nextn` round-trip per draft step. The default keeps a 2-slot device `[n_embd_nextn, 2*n_seq_max]` F32 ping-pong buffer in the draft context (in the draft output device's buffer; MIRRORED per simple device under `-sm tensor`), chaining step i's write to slot `i & 1` and step i+1's read through `SET_ROWS`/`GET_ROWS` row indices. Enabled only for single-head non-shared MTP when the draft and target output devices match (same handle or equal ordered Meta simple-device lists) and all MTP layers live on that device. Log `M4-D draft ping-pong buffer size` and `- draft h ping-pong on device (M4-D): yes|no`; changes no token (verified equal greedy text and acceptance on Qwen3.5-4B and Flash-Next shared MTP, 1/2/3-device arms). |
| `LLAMA_MTP_DEV_GREEDY` | **`1`** = fast path on | kill-switch | `0` restores the top-k(10) backend sample path for greedy MTP draft steps. With `p_min <= 0`, `temp <= 0`, one drafting sequence, no `result_q`, no shared-memory/chained-head MTP, no suppress tokens and a vocabulary inside the int32 column bound, `mtp-greedy.cu` scans the draft logits once and writes the exact lowest-id argmax plus NaN/+Inf poison to mapped pinned host memory (one lane per simple device under `-sm tensor`, where the split plan must tile the vocabulary row); the host merges lanes with the same lowest-id rule and uses `p_top1 = 1.0`. Views, non-contiguous or multi-row logits and any NaN/+Inf result fall back to the host raw-logits greedy path; `p_min > 0`, `temp > 0` and probabilistic drafting keep the existing sampler. Log `MTP-CHAIN Ph1 mapped exact greedy argmax ready ...`; changes no target token (the target verifies every draft) and the draft selection is 0-ULP identical to the host greedy sampler. Gate: `tests/test-mtp-helpers.cpp` plus the greedy/off A/B on the MTP shapes. |
| `LLAMA_MTP_VOCAB_BALANCED` | `1` = balanced | kill-switch | `--spec-draft-mtp-vocab`'s subset selector on an untrimmed head (r623, contributor PR #624): the default picks a script-balanced subset of up to N LM-head rows — control/user-defined and byte tokens first, then ASCII/Latin 50 %, CJK 45 %, other 5 % in ascending token-id order — instead of the first N ids, so multilingual vocabularies no longer starve CJK and trip the r464 fallback on Chinese requests.  `0` restores the legacy `id < N` prefix selector (the pre-r623 behaviour and the arm for an English/code workload where the larger low-id prefix is preferred).  The `-lv 4` line `mtp_draft_vocab = N: ... balanced: ascii=… cjk=… other=… fixed=…` (or `, prefix (id < N)`) names the arm that ran; the `d2t`-trimmed arm is unchanged and never balanced.  Changes no generated token (the target verifies every draft); only acceptance and draft time move.  Measured on the dense 27B (`N = 98,304`, Chinese prompt): 0/52 OOV vs 18/52 legacy, 0 vs 1 fallback flips, 59.2 vs 54.8/54.6 t/s (balanced/legacy/full); English prompt acceptance 0.494 vs 0.531 legacy and 0.551 full (5.1 % OOV vs 0.2 % legacy).  A vocabulary with no CJK tokens degrades to the legacy prefix automatically.  Selection is cached by `(n_keep, balanced, buffer type)`; `tests/test-mtp-vocab-plan.cpp` is the model-free oracle (including `auto` selection/legacy/width arms; `--spec-draft-mtp-vocab auto` evaluates this active selector). |
| `LLAMA_MTP_VOCAB_FALLBACK` | `1` = fallback on | kill-switch | `--spec-draft-mtp-vocab`'s per-request full-head fallback (r464): `0` keeps every request on the subset, i.e. the pre-r464 behaviour and the arm to bisect an acceptance regression on.  The `-lv 4` line `mtp draft vocab seq N: subset -> full (X of Y recent tokens outside the subset)` says the fallback fired and on which window; with `=0` it never prints.  `--spec-draft-mtp-vocab auto` never disables it. |
| `LLAMA_SPEC_DRAFT_N_MAX_CLAMP` | `1` = clamp on | kill-switch | Clamps `--spec-draft-n-max` to 15 (the recurrent snapshot bound).  `0` escapes it; **purity is only promised to 7**. |
| `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP` | `1` = clamp on | kill-switch | Clamps the **draftless n-gram** speculators' draft length to one less than the expert cache's decode/verify band whenever the target's arena is active (16 on RDNA4, 8 on RDNA3/NVIDIA), lowering `n_min` with `n_max`.  Above the band the routed experts stream from the host master on every verify step, which costs more than the extra accepted tokens.  A model with no active arena is never clamped.  `0` restores the uncapped draft.  Decided on the **live** band after model init, so a slab that declined keeps its wide draft.  `GREEDY-PURITY.md` §27/§50. |
| `LLAMA_SPEC_NGRAM_MOD_RS_SHARE` | **`1`** | kill-switch | Sizes the target's recurrent rollback window (`n_rs_seq`) to cover the ngram-mod draft length up to the 15-token rollback bound, so an ngram-mod draft up to that length takes the device `seq_rm` rollback instead of the server's host checkpoint of the recurrent state before each verify (r624, contributor PR #626; `common_params_speculative::need_n_rs_seq()` = `n_rs_seq_model()` or this share, whichever is larger).  In `common_init_result` the share is capped at the MoE expert-cache verify band − 1 and at ubatch − 2 (`split_equal` keeps `n_rs_seq + 1` tail tokens), and dropped when ngram-mod drafts cannot be shorter than the cap (no band clamp: default `n_min` 48 > 15, so a dense or slab-declined config keeps the model-drafter depth).  Applies with or without a model drafter in the chain; the model drafter's own `n_max` is never lowered and draft contexts keep `n_rs_seq` 0.  Costs recurrent-state memory linear in the depth on a replay arch (Flash-Next GSQ-RCO-IQ3_S, 4 slots: RS buffer 246.8 -> 309.8 MiB, total 491.6 -> 615.6 MiB at depth 3 -> 15) and `1 + n_rs_seq` state planes on a snapshot arch (not benchmarked here on a host-expert snapshot shape); the verify stays the wide one the band clamp already allows, so greedy text can move on a near-tie (`GREEDY-PURITY.md` §129).  `0` restores the model-drafter-only depth (and the host-checkpoint path for ngram-mod drafts).  `-lv 4` logs `common_init_result: ngram-mod rollback window n_rs_seq A -> B (MoE verify band N, ubatch U; LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0 restores A)`.  Predicate oracle: `tests/test-spec-type-exclusion.cpp`; record `benchmarks/2026-12-24-pr626-ngram-mod-rollback.md`. |
| `LLAMA_FIT_DRAFT_BALANCE` | **`1`** = balance on | kill-switch | Draft-aware `--fit` `-sm layer` split balance (block `0014`, PR #627, `common/fit-draft-balance.h`): when `--fit` finds every device target met, the backend is a full-offload `-sm layer` split with no explicit user `-tensor-split` and host experts active, it shifts boundary layers between adjacent devices while the minimum per-device headroom across target dense bytes, host experts and the draft's model/context/compute (MTP compute capped to the narrow-`MTP_DRAFT_N_UBATCH` probe budget) strictly increases, keeping every draft unit on its probe device (and, for a shared/embedded MTP head, on the target output device); draft geometry is captured before context creation so a separate MTP head that cannot build a context during fitting (`qwen4exp` needs `ctx_other`) still balances.  `0` disables the pass and restores the previous fit split.  `-lv 4` logs `draft-aware -sm layer balance ... shifted N layer(s) ... tensor_split=[...]`; `tests/test-fit-draft-balance.cpp` is the model-free oracle. |
| `LLAMA_MTP_DEV_ROWS` | **`1`** = device rows | kill-switch | `0` restores the pre-r473 **host** h-rows ingest.  That arm was NOT reproducible from r473 until r476: a `draft-mtp` run with host-resident experts and a partial expert arena (`-ncmoe 24 --limit-host-experts 8 MOE_EXPERT_CACHE_MIB=8192`) read a DIFFERENT greedy text per fresh process, because nothing ordered the drafter's catch-up ingest against the target's next ubatch over the one process-wide expert cache -- `LLAMA_MTP_INGEST_SYNC` (below) is the barrier that closes that window, and with it both arms read one text.  The switch only moves where the target's hidden rows are read from, so in a reproducible state it cannot move a token (`gate-mtp-dev-rows.sh`); it exists to bisect the ingest and to keep the pre-r473 behaviour reachable.  Gates `scripts/gate-moe-residency-repro.sh` (its `rows-host` arm grades this path directly) and `scripts/gate-mtp-dev-rows.sh` (which arm ran). |
| `LLAMA_MTP_INGEST_SYNC` | **`1`** = barrier on | kill-switch (r476) | Drains the drafter once per catch-up ingest on the **host** h-rows path.  The target and the in-model MTP drafter share one process-wide expert cache (one table entry per (layer, role): one arena, one residency decision and one remap buffer), and the DEVICE h-rows path is ordered against itself by `ev_h_nextn_written`/`ev_h_nextn_read` while the HOST path had no hand-over at all -- so the target's next ubatch was issued while the drafter's ingest was still in flight, a slot the ingest refilled was read by the target's own MoE, and the result was another expert's bytes (the target's h moved with mean per-row cosine 0.17 and its logits by max|d| 3.4-5.1 at an unchanged argmax, which is why a text arm agreed for ~88 characters).  The ingest is one call per prompt ubatch, so the barrier costs nothing per generated token (measured 2238.5 -> 2233.1 t/s prompt, 91.1 -> 90.8 generation).  `0` restores the unsynchronized path -- the bisect/A-B arm, and the arm that makes the gate's `rows-host` arm FAIL.  The device path never reaches this call.  `INVARIANTS.md` 261210.023; gate `scripts/gate-moe-residency-repro.sh --rows-host-only`. |
| `LLAMA_MTP_TAIL_READBACK` | **on** | kill-switch | Disables the readback/tail-skip half of the `LLAMA_MTP_INGEST_TAIL` speed-up (and gates the unused-nextn-tail skip below).  `0` restores the pre-r118 behaviour with the tail still set, for bisection or a field report.  Without the tail no batch qualifies, so every non-MTP decode is unchanged. |
| `LLAMA_QWEN4EXP_MTP_SKIP_TAIL2` | **`1`** = skip on | kill-switch | Skips the unused second full-row nextn export tail (qwen4exp) and the `h_nextn_dev` device write for a 0-output ubatch whose every row is below its sequence's `embd_nextn_from` threshold (i.e. an MTP prompt-tail ubatch nothing ingests); the reserve graph keeps the full tail and the `allow_reuse` key includes the skip, so buffer sizing is unchanged.  Also accepts `LLM_GRAPH_TYPE_DEFAULT` (server contexts) so the skip fires there.  `0` restores the legacy second-tail export/device write; `LLAMA_MTP_TAIL_READBACK=0` disables both halves too.  Logs once at INFO (`LLAMA_QWEN4EXP_MTP_SKIP_TAIL2 active: ...`) and a DEBUG counter (`nextn_tail_skip #N`); it changes no token (verified on the server arm: default == `=0` text, same acceptance). |
| `LLAMA_DFLASH_INGEST_TAIL` | **on** | kill-switch | A DFlash/DFlash2 draft whose every layer has a sliding window ingests only the prompt rows it can attend to (the last `n_swa`), and skips an empty prompt batch **before** the wait on the target.  No look-back is lost (those rows are masked out of every draft query that can follow); a draft with any full-attention layer keeps ingesting every row, and the decided value is logged at startup.  `0` feeds every row. |
| `LLAMA_MTP_HNORM_GROUPED` | **`1`** = grouped | kill-switch | Which form the qwen4exp MTP head's hidden-state norm takes.  The default (r461, GitHub issue #454) is the **grouped** form: one RMS per hyper-connection stream, then the `[hc_dim]` gamma over the flattened row, which is `build_hc_mix`'s normalisation of a hyper-connection input.  `0` restores upstream's **whole-width** form (`0a069810e` / #33778: one RMS over the full `hc*n_embd`, then the same gamma; the form vLLM and SGLang use), which the delivery itself shipped from r450 (D203) to r460.  **Neither form can move a generated token** -- the norm is on the DRAFT's own hidden input, so a different form only proposes different drafts and the target still verifies every token -- so what the switch moves is draft ACCEPTANCE, and which form wins is a property of the head FILE: the r461 four-axis measurement reads grouped ahead on both heads on this box (Flash-Next GSQ-RCO-IQ3_S +2.4 % mean decode, Qwen4-35B-A3B Q8_0 +1.9 %, identical text on every axis), where @briansp2020's OLDER Qwen4 head preferred upstream's form (issue #454).  **That direction is measured at 3 devices `-sm tensor` and `-n 3000`**: the gate's own short single-device arm reads the whole-width form slightly ahead on BOTH RDNA3 boxes (gfx1100 0.513 against 0.479, gfx1151 0.457 against 0.430, at `-n 300`, 1 device), which is the sampling window the four-axis protocol exists to remove and not a second claim -- so a single-device user should A/B it on their own head rather than trust a default tuned on three cards.  The arm taken is logged once at `-lv 4` (`qwen4exp_mtp_hnorm_grouped: MTP h norm: ...`), so an A/B can prove which one ran, and there is no text oracle for a form that is only on the draft side.  Gate `scripts/gate-mtp-hnorm.sh` (gate 61). |
| `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K` / `_V` | unset = **follow the main `-ctk`/`-ctv`** | kill-switch | Env aliases for `--spec-draft-type-k` / `-v` (`-ctkd` / `-ctvd`).  Unset means the draft context uses the main model's KV type; upstream defaults both to **f16 unconditionally**, which is invisible VRAM on a deep context.  The delivery rejects a mixed pair except the one form of optional block `0101`, so set both if you set one.  Cannot change a generated token; a fast small model under `-sm tensor` pays ~2 %, 1 GPU and `-sm layer` are neutral. |
| `LLAMA_SPEC_ALIGN` | **on** | kill-switch | Aligns the drafts of the sequences that verify in the **same** step to one length, so the target batch is one ubatch instead of one per distinct draft length.  The fixed `--spec-draft-n-max` path never produced a difference; `draft-mtp-adaptive` holds a per-sequence depth, so this is the multi-slot server shape and is invisible to every single-sequence gate.  The alignment lives inside that one drafter (a generic `min` cut of finished drafts measured −6 % on the n-gram-first chain and is gone).  `0` and `1` differ deterministically (a new numerics reference, `GREEDY-PURITY.md` §63), and a two-slot aligned pair is not reliably stable run to run — judge by the single-slot arms and the split count.  Gate `scripts/gate-spec-align.sh`. |
| `LLAMA_SPEC_HYBRID_ARBITER` | **`1`** | kill-switch | When both an n-gram speculator (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-v2`, `ngram-mod`, or `ngram-cache`) and `draft-mtp` / `draft-mtp-adaptive` are configured in `--spec-type`, the default-on cost-aware EMA arbiter compares the n-gram candidate's expected accepted tokens (draft-length-bucketed EMA with a 1.05x draft-skip bonus) against `draft-mtp*`'s per-position acceptance EMA and only lets the n-gram draft preempt MTP when it is expected to win (the n-gram candidate is kept as a fallback if MTP returns nothing; a periodic probe re-tests skipped n-gram hits).  `0` restores the legacy unconditional n-gram-first priority order; inactive when only one speculator family is configured.  `MAX_POS` covers the default n-gram widths (`ngram-v2` 63, `ngram-mod` 64) and every MTP depth.  `-lv 4` logs `hybrid_arbiter: enabled ...` and, at teardown, `ngram_wins/mtp_wins/ngram_preempt_skipped/ngram_probes/ngram_fallbacks`.  Gate `scripts/gate-spec-hybrid-arbiter.sh` (gate 75). |
| `LLAMA_DRAFT_SCHED2` | **on** | kill-switch | Runs the draft context's second graph on a second scheduler, so both alternating graphs stay allocated and are reused.  Which graph goes there is per arch (MTP sends the graphs with outputs; a DFlash draft sends its draft step, identified by batch kind).  Needs a per-scheduler meta view slot and a `slab_compute_plain` device-iface entry.  `0` restores the single scheduler. |
| `LLAMA_META_VIEW_SLOT_ROLE` | unset | **bug-reproduction arm — never a configuration** | Posts the PRE-r424 role-derived Meta view slot (`alt ? 1 : 0`, i.e. "this is the `ctx_other` context's second scheduler") instead of the per-context identity this context owns, which makes a target and its MTP draft share one pair of view containers again.  A target + an in-model draft over a merged-layout hyper-connection GGUF on a 2-device `-sm tensor` split then reads incoherent text from the first verify step (issue #430: "The isT isT isT"); the graph's per-device view lookup resolves a recycled address to the other context's tensors.  It exists so `scripts/gate-meta-slot.sh` can prove its own arm is not vacuous without holding a pre-fix build; there is no other reason to set it. |
| `LLAMA_DFLASH_DEV` | **on** | kill-switch | DFlash device-resident layer-input features; `0` uses the host path.  If the buffers cannot be allocated the target warns once and stays on the host path.  A **Meta (tensor-split)** layer-input buffer forces the host path regardless, and with host-resident MoE experts several sequences stay on the host path.  The target's graph writes the layer inputs into the device store itself, so the pinned host rows are only reserved when the host path runs. |
| `GGML_LF_DFLASH_DEV_GRAPH` | **not read** | retired | No longer read by this tree — it named the in-graph store that `LLAMA_DFLASH_DEV` now always uses. |
| `LLAMA_DFLASH_P_CUM` | **`0.3`** = cut on (`0` under a Meta tensor split) | kill-switch / tuning | Plain DFlash: the draft stops where the running product of the drafted tokens' probabilities falls below the value, so a long block (`--spec-draft-n-max` 15) drafts deep only while the chain stays likely and the verify skips rows the target would most likely reject.  The probability is the draft sampler's (`cur_p->data[0].p` after its top-k of 10, as `p_min` reads it), renormalized over those candidates, so the product overstates the chain's acceptance: a heuristic cut, tuned by measurement.  Default `0.3` on a single device and `-sm layer`; default `0` on a `-sm tensor` / `-sm relaxed-tensor` target because a variable draft length re-plans the Meta graph on every step (measured -15..-50 % decode on 2/3 devices), while an explicit value in (0, 1] still overrides.  `0` turns it off (the pre-cut drafts); any value in (0, 1] is the threshold. |
| `LLAMA_DFLASH2_P_CUM` | **`0.3`** = cut on (`0` under a Meta tensor split) | kill-switch / tuning | DFlash2, greedy drafting only: the same cut on the running product of the argmax probabilities along the chain, each the selector's softmax over its 16 candidates (so, again, an overstating top-k-conditioned estimate).  With probabilistic drafting the cut does not apply (the verifier's rejection sampling reads q) and a notice says so once.  Default `0.3` on a single device and `-sm layer`, `0` on a Meta tensor split (same reason as `LLAMA_DFLASH_P_CUM`); an explicit value overrides.  `0` turns it off. |
| `LLAMA_DFLASH2_ADAPTIVE` | **on** (`0` under a Meta tensor split) | kill-switch | Probabilistic DFlash2 drafting (`--spec-draft-sampling probabilistic`, finite `temp > 0`) at `--spec-draft-n-max 7` only: choose draft depth **3** or **7** before sampling each block from a per-sequence recent-acceptance score (reset in `begin()`, `+2` for `n_accepted >= 3`, `-1` for `n_accepted <= 1`, clamped `[0, 6]`; depth 3 while score `< 3`), never from the current block's draws, so rejection sampling stays unbiased. Greedy drafting and other `n_max` values are unchanged (n_max 15 measured -9 % code / -3 % prose against fixed 15 with the same thresholds, so it stays fixed until a controller for it is measured). All sequences drafted in one call share one width (short only when every drafting sequence is at the short score): the DFlash2 draft graph reshapes equal blocks and `split_equal()` splits a mixed verify batch (`TODO #234`). Default **on** on a single device and `-sm layer`; default **off** on a `-sm tensor` / `-sm relaxed-tensor` target because two widths still re-plan the Meta graph (42 vs 15 graph reallocs; measured -6.3 % prose / -3.2 % code vs fixed 7 on 3 x gfx1201), while an explicit non-zero value overrides. `0` is the kill switch; `-lv 4` logs `DFlash2 adaptive: using draft depth 3|7` once per state. Gate `scripts/gate-dflash2-adaptive.sh` (gate 81). |
| `LLAMA_NGRAM_V2_REANCHOR` | unset = on | **kill-switch** | `ngram-v2` re-anchoring (rdna-lab D169 v2.3): after a draft rejected at a token copied from the input, the next 48 tokens look for their last 2 tokens within 16 input tokens after the rejected one and draft 31 tokens from there, from the input only.  For copies of the input with local edits (fix the typos, rename), where the `n_match`-gram search finds the input again only `n_match` tokens after each edit.  `0` turns it off.  Draft side only: it changes what is drafted, never what is accepted. |
| `LLAMA_NGRAM_V2_TRACE` | unset = off | diagnostic | `1` prints one line to stderr when the drafter is destroyed (process exit): `ngram-v2 re-anchoring: armed A, tried T, drafted D, not armed N`, totals over all sequences (armed: a draft was rejected at a token copied from the input; tried: re-anchoring ran because the ordinary match found nothing; drafted: it found the input again; not armed: no match and no re-anchoring).  An A/B of `LLAMA_NGRAM_V2_REANCHOR` can show the arm ran (drafted > 0). |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §3.*

---

## 4. Model loading and context

| variable | default | class | what it does |
|---|---|---|---|
| BF16-activation interaction (no new switch) | — | **documentation / guarded branches** | `--act-type bf16` / `LLAMA_ARG_ACT_TYPE=bf16` is the opt-in graph-activation option documented in [`ENVIRONMENT.md`](ENVIRONMENT.md) §4.  It is NOT a default and changes no F32 default.  Under it, delivery switches whose kernels require F32 operands are guarded off rather than narrowed: MMB BF16-dense / FP8 / I8 / NVFP4 predicates already reject BF16 `src1`/`dst`; the BF16 producer and src1-cache paths only run for F32 operands; the qwen4exp fused `ggml_hc_mix`/`ggml_hc_combine` ops require F32 streams and fall back to the upstream BF16 unfused chain; `GGML_CUDA_GDN_CHUNKED_BF16=0`, `GGML_CUDA_FUSE_GATE_BETA_BF16=0`, `LLAMA_HC_MIX_BF16=0`, `LLAMA_MOE_AMAX_SKIP=1`, `LLAMA_HC_BLK16=1`/`LLAMA_HC_RES16=1`, `GGML_CUDA_MMB_BF16_DENSE=0`, `GGML_CUDA_BF16_PRODUCER=0`/`_SRC1_CACHE=0` and `GGML_CUDA_MMB=0` were exercised under BF16 without a default change.  `GGML_CUDA_MMB_HC16` stays opt-in OFF.  The `resolve_act_type:` INFO/WARN line is the non-vacuity oracle for whether BF16 was accepted or cleanly declined (unsupported arch/LoRA/eval callbacks/un-offloaded KV/CPU layers/host-memory matmul weights/upstream `moe_cache_size`). |
| `GGML_TENSOR_SPLIT_ALLOW_DEGENERATE` | unset | **kill-switch / escape hatch** | `1` skips the load-time guard that refuses a degenerate `-sm tensor` split (2+ devices, a host-resident expert table, and a granularity-rounded per-device share that leaves a device with zero columns — the shape that mirror-the-whole-table makes slow, not wrong).  Geometry-derived, never a model list; an explicit `--tensor-split` zero share is treated as a placement choice and is not refused.  Set it only to *measure* such a shape. |
| `LLAMA_MMAP_HOST_EXPERTS` | — | **removed** | The legacy alias for `--host-experts`.  The pageable `mmap` mode was dropped: a no-XNACK GPU cannot read a pageable host master in a kernel, so host experts are always pinned.  Ignored. |
| `LLAMA_LOAD_RELEASE_MMAP` | **on** | kill-switch | Unmaps each model-mapping range right after the tensor is copied to its device buffer (and `posix_fadvise(DONTNEED)`es it), and skips the up-front whole-file prefetch, so a `-ncmoe` load does not hold the full file mapping, the pinned master and the page cache at once.  Ranges a host-pointer tensor points into are preserved.  On **Windows** the range is dropped from the working set (`VirtualUnlock`) instead of unmapped.  `0` restores the prefetch-then-unmap-at-end behaviour. |
| `LLAMA_OUTPUT_PINNED` | **on** | kill-switch | When the output device is a meta (tensor-split) device with no host buffer type of its own, the output buffer (logits/embeddings/MTP hidden state) uses the first simple device's pinned host type.  Without it those per-step D2H reads land in pageable memory and each blocks the host.  `0` restores the CPU-buffer fallback. |
| `LLAMA_PLE_DIRECT` / `LLAMA_PLE_THREADS` / `LLAMA_PLE_DEBUG` | **on** / `8` (capped by `--threads`) / unset | kill-switch / tuning / diagnostic | The qwen4exp **host PLE gather**.  `DIRECT=0` routes the rows through the scratch vector + `ggml_backend_tensor_set` instead of dequantizing them straight into a graph input that lives in a host buffer (the same bytes either way).  `THREADS` is the fan-out **ceiling** — the width is the smallest of it, `hardware_concurrency()` and `cparams.n_threads_batch`, so `--threads` decides unless this is lower; `1` is the single-thread A/B.  `DEBUG=1` prints one INFO line per `set_input` (`-lv 4`), so an arm can be proved non-vacuous; on Windows the prefetch arm also prints `ple prefetch (win): mode=plan|legacy rows=... touched_pages=... fresh_pages=... bitmap_skipped_pages=... intrabatch_dedup=... ranges=... os_calls=... submitted_pages=... ok=... committed=... bitmap=... reset=... epoch=...` (r743).  The unified manager's `gather()` applies the same `LLAMA_PLE_THREADS` / hardware / `--threads` ceiling (and scales the fan-out down at fewer than 4096 rows). |
| `LLAMA_PLE_ADVISE_ONCE` | **on** | kill-switch | The same gather's per-page marks: `madvise(MADV_WILLNEED)` on Linux (r423, block 12) and `PrefetchVirtualMemory` on Windows (r743, PR #724).  A prompt-sized batch (>= 4096 gathered rows) gives each page of the table to the OS hint once instead of once per row.  On Linux the marks are forgotten whenever `/proc/vmstat` reports file-page reclaim (`pgsteal_file`, or the `pgsteal_*` sum, plus `page_cache_drop`) since the previous batch, or cannot be read; on Windows the page-bitmap marks are forgotten when `GlobalMemoryStatusEx` reports physical-memory pressure (`dwMemoryLoad >= 92 %`, available physical RAM below `min(4 GiB, 10 % of total)`, or the query fails).  The Windows path coalesces contiguous fresh pages into one `PrefetchVirtualMemory` call and commits the bitmap only after the OS accepts it and the bitmap epoch still matches (a concurrent reset aborts the commit rather than poisoning the bitmap).  Decode steps keep the per-row call; macOS has no reclaim counter and never takes the marked path.  `0` restores the legacy row call everywhere: the A/B arm, and the Linux gate's control (`scripts/gate-ple-advise-once.sh`).  The gathered bytes are the same either way, so a text difference is a bug. |
| `LLAMA_PLE_NOPREFETCH` | unset | **diagnostic** | Disables the unified PLE manager's background prefetch (`llama_lazy_reader::prefetch()` returns immediately): the bounded row pool fills only on an actual gather, so the prefetch/drop/eviction census drops to 0 and the current-batch/lookahead read-ahead is off.  The bytes served are the same (text unchanged); the census proves the arm ran.  Inert on the unbounded mapped path (no arena to prefetch into). |
| `LLAMA_LAZY_READER_STATS` | unset | **diagnostic** | Prints the unified PLE manager's teardown census raw to stderr (hits, misses, bytes read, prefetched, prefetch dropped, evictions, fallbacks, errors, budget).  `-lv 4` logs the same census as INFO; this switch is for text arms that must stay free of `-lv 4`.  **Not a text arm**: take the raw stderr line from its own run. |
| `LLAMA_PLE_CENSUS` | unset | diagnostic | The host PLE gather's teardown census: `madvise calls made`, `calls skipped (page given already)` and `resets after reclaim` (r423; Windows page-unit accounting r743).  On Linux a call covers one page-aligned row group, so "skipped" counts groups, not rows; on Windows the fields keep the historical label but count DISTINCT OS-accepted pages (`advise_calls`), distinct cross-batch bitmap-skipped pages (`advise_skipped`, never intra-batch dedup) and bitmap resets (`advise_resets`).  **Not a text arm**: the line is a teardown `fprintf`, which `extract-generated.py` does not drop (it filters `<time> <LEVEL> <tag>` lines only), so a `llama-cli --single-turn` run whose output is hashed must not also set this — take the census from its own run. |
| `LLAMA_LAYER_INP_EARLY` | **on** | kill-switch | Moves an extracted DFlash/DSpark layer input's copy nodes (VIEW, RESHAPE, SET_ROWS and the index use) to just after the next layer's input node instead of appending them after the whole graph.  Only node **order** moves, so the allocator frees each extracted input after its last reader instead of holding them all to the end.  Skipped when the next layer's input is not a node of its own or its source is recorded later.  `0` restores upstream's order. |
| `GGML_READBACK_SYNC` | **on** | kill-switch | Completes the per-ubatch device→host logits/embd readbacks before the next ubatch's graph reuses the same output tensor — ROCm's pinned async D2H copy is not ordered against the following compute, which otherwise lets an earlier ubatch's host rows receive a later ubatch's data (perplexity/KLD).  `0` restores the unordered readback.  A single-ubatch decode is unaffected. |
| `LLAMA_STATE_ASYNC` | **on** | kill-switch | The save side (and the shared enable for both directions): deferred state-save reads are queued as `tensor_get_async` into one pinned staging buffer the context keeps, then each backend is synchronised once (a recurrent checkpoint is ~75 small ranges, so the old path paid ~150 device syncs before every prompt chunk).  `0` restores the synchronous path for both directions.  The staged bytes are identical. |
| `LLAMA_STATE_ASYNC_READ` | **on** | kill-switch | The restore side: the deferred pieces are packed into the context's pinned stage, queued with `tensor_set_async` on the owning backend, and each backend synchronised once instead of one synchronous set per tensor and device.  `0` keeps the per-tensor synchronous restore; the save side is unaffected.  One GPU is ~2 ms slower (the extra staging copy has no multi-device sync to save). |
| `LLAMA_STATE_BANDED` | **on** | kill-switch | Streams states above `LLAMA_STATE_ASYNC_MAX_MIB` in bounded bands through the existing per-device pinned stage (r523, block `0012`, contributor PR #522): each band's slices are split to fit a per-device cap derived from `MAX_MIB / (slots * devices)` (rows or 64-byte-aligned 1-D chunks for an oversized slice), two slots ping-pong on the existing 8 per-backend events (single slot + per-band sync on eventless backends), and the staged bytes per slot sum to `<=` the configured cap (the per-region allocation is still rounded up to the 16 MiB grow-only granule).  `0` restores the pre-r523 refusal to the per-tensor path above the cap for A/B gating.  Gate `scripts/gate-state-pipe.sh` (`banded`/`banded0` arms, census-checked). |
| `LLAMA_STATE_TIMING` | unset | diagnostic | One line per batched state read/write with the piece count, the MiB, the band/group count and where the time went, plus the destination's own lines: `state stage: region <j>: dest <buft> on <dev>, <MiB> (requested), grow-only` when a region is (re)allocated (one region per simple device of a `-sm tensor` split, one on the output device's own host type otherwise); `state stage: per-device N region(s), P piece(s) [pieces/window …], need/pinned …` for a split, or `state stage: not a split, 1 region, N whole-window piece(s)`; then the per-flush class counts `tight N + one-row N + strided N` with `per-row copies expected N` (copies, not pieces), `host-copy N slice(s), row-aligned a/n`, `(B band(s), S slot(s), max_need X MiB)` and a `VACUOUS arm` warning when a flush had nothing tight and nothing one-row.  `restore`/`replicated` fields on the write side.  The backend's own line is `d2h: dev N '<tensor>' arm=<tight\|staged\|per-row> <size> B x <rows> rows, pitches a/b, span MiB, sync=<0\|1>` — the **tensor name** is what separates the verify-batch logits read from a batch-embeddings read, which have the same row shape.  A flush's `d2h:` spans add up to its MiB **minus its MIRRORED windows** (those read through `get_tensor_async`, which never enters the row-block path) and minus its one-row pieces (`n_copies <= 1` takes the plain whole-tensor read), so the remainder is the multi-row population. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §4.*

### 4.1 `-of` / `--optional-features` — the discoverable spelling of an opt-in switch

*No kill-switch or diagnostic in this section: its variables are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §4.1.*

---

## 5. CPU MoE offload threading

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CPU_DISABLE_TINY_GRAPH_SINGLE_THREAD` | off | diagnostic | Disables the single-thread path for tiny graphs. |
| `GGML_SCHED_PAUSE_CPU_SPLIT` | `1` = on (Windows only) | **kill-switch / A/B** | Pauses the CPU threadpool immediately at a CPU -> non-CPU (GPU) split handoff in `ggml_backend_sched_compute_splits()` (covering both direct and `callback_eval` paths) so spinning CPU workers do not contend with the GPU split's synchronous copy, kernel submit, or host-staged AllReduce; `0` restores the post-graph pause. Compiled out on non-Windows (`#ifdef _WIN32`). |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §5.*

---

## 6. Multi-GPU comms

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_AR_SPIN_TIMEOUT_MS` | `2000` | **diagnostic / tuning** | The internal all-reduce's **soft** spin deadline, measured with `wall_clock64()`.  A peer wait beyond it is reported once and **keeps waiting**, so the reduction still completes.  `0` disables the soft check and the hard cap with it.  A `clock64()` cycle budget can step backwards on gfx1201 while a queue is stopped, which is why this is wall-clock. |
| `GGML_CUDA_AR_SPIN_HARD_MS` | `20000` | **kill-switch / safety** | The internal all-reduce's **hard** spin cap: a peer wait beyond it treats the peer as lost, sets the host poison flag, and the next call falls back to the meta-backend butterfly.  This is the last-resort bound that keeps an unbounded spin from making the compute queue non-removable.  `0` = never poison; a value below the soft budget is clamped up to it. |
| `GGML_CUDA_AR_CE_SINGLE` | **on** | **kill-switch** | The copy-engine all-reduce's **one-exchange form for 2 ranks**: each rank ships its whole bf16 partial once and one kernel forms the result straight into the output.  `=0` restores the two-phase reduce-scatter + all-gather.  The rounding is the same expression on the same inputs, so the output bits do not change (a 5 GB log-prob dump is byte-identical between arms).  This switch is the COPY ENGINE's kill switch, so since **r468 it also governs the N-rank copy-engine form**
(`ggml_cuda_ar_ce_multi_raw`: reduce-scatter then all-gather, one direct send per peer per phase) -- the all-reduce
arm for **three or more ranks**, in the collective module and (through the same raw entry) in any delivery caller.
`=0` therefore means the same thing at every rank count: the caller serves the call with its own fused pipeline,
which at `n` ranks moves `(n-1)x` the data.  Measured 3 x R9700, `-sm tensor -ts 1/1/1`, pp2048: dense 27B
1941 -> 1581 and a 35B-A3B MoE 7865 -> 6173 with the form switched off.  `-lv 4` prints one line per form when it
fires (`copy-engine 2-rank arm -- ONE exchange`, `copy-engine N-rank arm -- reduce-scatter then all-gather`).  **Three callers since r467, four since r468**: the delivery's `ce` arm, `seqpar`'s reduce-scatter and `mixedce`'s owned-rank arm all take the same 2-rank selection rule (`ggml_cuda_ar_ce_single_applies`), and the collective module is a FOURTH route to the same code -- as well as the only caller of the N-rank form — a 2-rank mixed domain serves it through `ggml_multi_ar_allreduce` with its own scratch.  `=0` means the same thing everywhere: *this form does not apply, serve the call your own way*.  **Since r504 it also governs the `q8ce` wire's 2-rank form** (contributor PR #493): a q8ce reduction at `n == 2` quantizes each rank's contribution ONCE, moves it in one peer transfer and sums own + peer in FP32, where the two-phase wire re-quantized the reduced chunk and moved it twice.  `=0` restores the two-phase `q8ce` form, and validates the same way -- against a base recorded from the PRE-change build the switch-off arm reads exactly 0.000000 / 100.000 % and the default arm reads 0.000564, which is `scripts/gate-q8ce-single.sh` arms A1/A2.  The wire stays an opt-in approximation and never a default.  Record-wording correction (TODO #474): the r504 pair 0.000583 -> 0.000569 mean KLD / 98.196 -> 98.549 % is **above** the 98.0 % same-top-p floor (that pair is against the default chain/its own pre-change base), while the r503 `q8ce` vs `ce` measurement is 0.000923 / 97.294 % (wired form 0.000840 / 97.647 %), which is below the floor; the earlier "below the floor either way" sentence was a comparison error, not a different rounding.  `q8ce` remains opt-in because the 8-bit wire is a deliberate lossy approximation, not because the r504 point fails the absolute limits. |
| `GGML_CUDA_AR_SMALL_BLOCKS` | `4` | kill-switch / tuning | Block count for a **small** internal all-reduce (decode/verify, `<= GGML_CUDA_AR_SMALL_BYTES`); each block signals and polls its own arrival slot, so fewer blocks shorten the call.  `8` restores the older launch; the fused stage and larger messages always keep 8. |
| `GGML_CUDA_AR_LARGE_KERNEL` | **on** | **kill-switch / A-B** | The internal pipeline's host-staged large-tensor all-reduce (block `0002`, wrapper `ggml_cuda_ar_large_kernel`, contributor PR #514): for `>= copy_threshold`, `!p2p_large`, `!fused`, one full-duplex direct-mapped kernel over the existing `host_large` staging ring (2 ranks take the `float4` path, 3+ ranks sum in canonical rank order; 2 ranks bit-identical, 3 ranks 0.000040 KLD vs the old chunked order on the 3-device tensor prefill point).  `=0` restores the fallback (pairwise copy-engine on 2 ranks, chunked kernel on 3+).  Reached on Windows' default internal chain, `GGML_CUDA_ALLREDUCE=internal`, and the collective module with `GGML_CUDA_AR_P2P_LARGE=0`; the Linux default `auto` chain uses its own copy-engine arm for large tensors and never enters this kernel.  `-lv 4` teardown prints `host-staged large-tensor kernel: N call(s), M chunk(s) served` (the non-vacuity census). |
| `GGML_CUDA_AR_P2P_LITE` | `1` | kill-switch | `0` keeps the full `__threadfence_system()` fences on the P2P path (A/B only). |
| `GGML_CUDA_AR_KER_EVENTS` | `0` = off | **opt-out / diagnostic** | The chunked kernel path no longer records a `ker` event after every all-reduce (each record is a ROCm marker packet); slot reuse there is already ordered by the arrival tokens, so `acquire_slot` syncs only when the slot's last user recorded one.  `1` restores per-AR recording; pacing also forces it. |
| `GGML_CUDA_AR_WIN32_FLUSH` | **on** (Windows only) | **kill-switch / A/B** | `=0` restores the r466 rule **exactly**: a multi-chunk all-reduce queues every rank at its end and nothing else.  The default also queues the ranks at a prefill-sized shape (`call_bytes > buf_bytes/4`, i.e. 256 KiB at default `GGML_CUDA_AR_MAX_BYTES = 1 MiB` -- the same cutoff on F32 activations and scaling across F16/BF16 and staging sizes; r521, PR #503), at a shape transition, and at the first 256 AR calls of each small shape, tracked in a 16-slot LRU (`last_use`; r521, PR #503) so a long-lived server with more than 16 distinct small shapes does not permanently revert to flush-every-call -- the WDDM fix for the single-chunk case (r479, PR #473), which keeps steady-state decode and `<=` 6-token MTP verify flush-free because a per-AR `hipStreamQuery` costs ~95 us on WDDM (~36 % of steady-state decode).  It compiles into nothing but a Windows HIP build, and it is a **heuristic**: the invariant a spin barrier needs is "every rank submitted before the host can block", which this establishes at shape boundaries only, so a mid-graph block on one rank in flush-free steady state is still uncovered (`INVARIANTS.md` r479).  **The census is the non-vacuity check**: `-lv 4` prints the policy once at init and `Windows WDDM queueing: policy=heuristic, N flush(es) over M AR call(s), K small shape(s) tracked (E LRU eviction(s))` at teardown, because two arms that both silently stopped flushing read the same text.  When the host-staged large kernel serves a call (`GGML_CUDA_AR_LARGE_KERNEL`, default on) the default queues every rank at every chunk's spin barrier; `=0` restores the r466 multi-chunk-at-end rule there too (pair it with `GGML_CUDA_AR_LARGE_KERNEL=0` for the pre-r525 arm). |
| `GGML_CUDA_WIN32_SITE_FLUSH` | **on** (Windows only) | **kill-switch / A/B** | `=0` disables the Windows WDDM blocking-site `comm_flush` hooks in `ggml-cuda.cu`: the compute pool's allocation and VMM growth, a cold `cublas_handle`, the synchronous copies/waits (`set_tensor*`, `get_tensor*`, `memset`/`clear`, `cpy_tensor`, `rows_to_host`, `mul_mat_id`'s syncs, the KV mirror, `ggml_backend_cuda_synchronize`, a device event wait, the staged peer copy) and `GGML_CUDA_OP_TIMING`'s sync.  Since r522 (contributor PR #504) the hooks also cover `buffer_init_tensor`'s padded memset, `async_input_arm_locked`'s ring allocation, `buffer_cpy_tensor`'s and `buffer_cpy_tensor_n`'s synchronizations, the KV stage grow / mirror fill / ring resize / mirror refresh, `kv_region_init_tensor`, `kv_region_dev_stage`, the three `rows_from_host` synchronizations, `ggml_cuda_host_malloc`, `set_tensor_2d_async`'s splice-ring growth and event wait, and the pre-capture entry before `lock_counter++` (where the capture guard is still false, so it covers `kv_stage_capture_begin` and `graphInstantiate`).  The list is still not a proof of exhaustiveness: a `ggml_cuda_pin_chunk` allocation on the staged `rows_from_host` path can still precede a flush, and teardown/diagnostic helpers are unhooked, so the heuristic below stays the additive backstop.  Additive alongside `GGML_CUDA_AR_WIN32_FLUSH` (both default on): setting both to `0` reverts to the bare r466 multi-chunk-only rule and emits a startup `WARN`.  **It does nothing inside a graph capture** (a capture is never queried -- `hipStreamQuery` on a capturing stream returns `hipErrorStreamCaptureUnsupported` and invalidates it), and it is **inert above 2 ranks** (the internal AR pipeline it flushes is 2-GPU only).  `-lv 4` teardown prints `blocking-site comm_flush census: enabled=1, N flush(es) (alloc=A, sync=S, cublas=C)` -- the non-vacuity check, because an arm that silently stopped flushing reads the same text.  Blocks `0016` (+ the call sites' own layers).
| `GGML_CUDA_WIN32_COMM_EPOCH_SKIP` | **on** (Windows HIP only) | **kill-switch / A/B** | Lock-free per-domain all-reduce-dirty epoch tracking for blocking-site `comm_flush` (r744, contributor PR #726): each registered communicator slot owns a monotonic `pending_epoch`/`flushed_epoch` pair (`ggml/src/ggml-cuda/moe-wddm-remap-plan.h`), an internal-pipeline all-reduce launch increments `pending` and a blocking-site flush advances `flushed` only to its pre-flush snapshot (a concurrent launch stays dirty).  The fast path scans `any_dirty()` without taking `g_win32_comm_mtx`, so a clean domain is skipped at a blocking site (no `hipStreamQuery`, `skipped_clean++`); `=0` restores flushing every active domain at every blocking site (the offline tests' A0 arm) and disables the poll-loop force flush.  The internal pipeline (the Windows default chain) marks every launch; other explicit large-tensor arms (CE/NCCL/mixed/multi-ar) are marked too.  Merged caller-stream flushes (`stream_merged`) and the poll-loop `>= 1 ms` forced flush (`poll_force_comm_flushes`, only with epoch skip on) are reported in the `device remap WDDM opt` / `blocking-site comm_flush census` lines.  `GGML_CUDA_WIN32_SITE_FLUSH=0` still disables the whole guard.  Blocks `0019` (comm epoch/flush) + `0016` (header) (r744, contributor PR #726). |

| `GGML_CUDA_WIN32_STAGED_PEER` | **on** (Windows HIP only) | **kill-switch / A/B** | `=0` restores direct `hipMemcpyPeerAsync` for cross-device copies between pairs without bidirectional P2P (the pre-r541 behaviour); the default stages them through pinned host memory (`ggml_cuda_peer_copy_staged`) because on Windows WDDM HIP `hipMemcpyPeerAsync` ignores prior work on `src_stream` and can copy stale bytes. `ggml_cuda_win32_peer_copy_needs_staging()` caches `hipDeviceCanAccessPeer` once and compiles to `false` on Linux/CUDA/MUSA. The staged helper is platform-independent and hardened at r541 (32 MiB bounce cap/chunking, 16-slot `(d2h, done)` event ring with chain-tail drain, `ggml_cuda_lock` capture barrier, portable host allocation on HIP). Blocks `0016`. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §6.*

---

## 7. Fusion A/B switches

Each of these disables exactly one optimization so it can be bisected.  **The feature is on by default; the
variable turns it off.**  Setting a presence-only switch to `0` still disables the feature.  A clean
environment is already the full-speed configuration — there is nothing to add, only switches to remove.  A
full `GGML_CUDA_DISABLE_FUSION=1` costs ~9–10 % prefill and ~6 % decode, and is a sledgehammer: it also
skips the `graph_optimize` alloc-dependency pass and its shared-expert node reorder.

### 7.1 `GGML_CUDA_FUSE_*` — presence of the variable with a value, `0` disables

`GGML_CUDA_FUSE_ADD_RMS_Q8`, `GGML_CUDA_FUSE_CPY_BATCH`, `GGML_CUDA_FUSE_GATE_BETA_VERIFY`,
`GGML_CUDA_FUSE_GDN_BETA_SIGMOID`, `GGML_CUDA_FUSE_GDN_CONV_VERIFY`, `GGML_CUDA_FUSE_GDN_CONV_DECODE`,
`GGML_CUDA_FUSE_GDN_CONV_GATHER`, `GGML_CUDA_FUSE_GDN_CONV_STORE`, `GGML_CUDA_FUSE_GDN_GATE`,
`GGML_CUDA_FUSE_GLU_Q8_1`, `GGML_CUDA_FUSE_HC_COMBINE_MIX`, `GGML_CUDA_FUSE_Q8_1_VERIFY`,
`GGML_CUDA_FUSE_SHEXP_GATE_SIGMOID`, `GGML_CUDA_FUSE_SIGMOID_MUL_ADD`, `GGML_CUDA_FUSE_SWIGLU_MMQ`,
`GGML_CUDA_FUSE_GATE_BETA_BF16`, `GGML_CUDA_FUSE_GDN_CONV_NORM`, `GGML_CUDA_FUSE_CONT_GATE_Q8_1`,
`GGML_CUDA_FUSE_GDN_NORM_GATE`.

All are value-gated: unset = **on**, `0` = off.  Notes that change what an arm means:

* `GGML_CUDA_FUSE_GATE_BETA_VERIFY` gates only the **verify** band — the `ne[1] == 1` decode arm is
  unconditional, so `=0` compares the fused kernel at one token against the chain from two tokens on.
* `GGML_CUDA_FUSE_GDN_CONV_NORM` falls back when a SCALE output would overlap a buffer the conv actually
  reads (always `x`, `w` and the output; the conv state only when it is **not** a deferred gather).
* `GGML_CUDA_FUSE_GATE_BETA_BF16` is multi-sequence-clean since r108: `tests/test-fusion-gate-beta-multiseq.cpp`
  is its gate, no model needed — run it after touching any fusion that consumes a reshaped chain
  (`GREEDY-PURITY.md` §49).
* The GDN-norm pair is the only fusion whose skip and emit are two decisions, so while a norm is pending no
  other fusion may start in between.
* `GGML_CUDA_FUSE_Q8_1_VERIFY=0` covers a whole family, not one fusion: `ggml_cuda_should_fuse_mul_mat_vec_q(..., verify_band = true)`
  is the single gate the 2..8-token Q8_1 pre-quantize fusions share (residual `ADD` + `rms_norm`, plain
  `rms_norm`, gated unary, the `GLU` mark) **and** the gate the newer GDN verify paths ask
  (`GGML_CUDA_FUSE_GATE_BETA_VERIFY`, and r304's GDN gate/beta epilogue through `mmvq.cu`'s `ok()` predicate).
  The band is **RDNA4 and RDNA3_0 (gfx1100-1102)**, and `=0` is therefore also the pre-r95 arm on gfx1100 —
  which is how the r353 loss of the RDNA3_0 term (restored at r367, GitHub issue #373) was measured.  RDNA3_5
  is excluded by the macro (`0x1100 <= cc < 0x1150`).  The fusion notes are in `patches/README.md` block 10.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_FUSE_GATE_BETA_F32` | **on** | **kill-switch** | The same mmvf gate/beta launch for **F32** `ssm_alpha`/`ssm_beta` (unsloth UD quants keep them F32): one launch for both projections plus `softplus(alpha + dt) * a`, each row the plain F32 `mul_mat_vec_f` instantiation, so both outputs are bit-identical.  Its own row count (`gb_x2 ? 2*ne01 : ne01`) is load-bearing — without it they overwrite the alpha store region, which the F32 arm of the multiseq test is the negative-tested control for. |
| `GGML_CUDA_FUSE_GDN_EPI` | **on** | **kill-switch** | The same chain as the **ksplit body's epilogue** for `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`MXFP4` projections, per row-concat segment: decode folds it into the alpha/beta/`attn_gate` row concat, the 2..8-token verify band runs alpha + beta as one row-concat launch, and the concat reorder puts the larger `attn_gate` first so the pair stays adjacent.  Every row keeps its own ksplit dot product.  Its **memory rule replaces** the generic fusion-window check (which declines most layers): what it enforces is that `dt`/`ssm_a` are weights that no written tensor overlaps, nor the activation when that activation is already `Q8_1`.  Gate `scripts/gate-gdn-epi.sh`. |
| `GGML_CUDA_GDN_EPI_LOG` | unset | **diagnostic** | Presence prints one line the first time each band of either family fires, which is what makes a `-lv 4` GDN run attributable and proves an arm is not inert.  Also enables the RDNA4 verify-width row-concat census lines `row_concat_verify: <type> rows ... tokens <n>` and `qkvz_reorder: attn_qkv rows ... attn_gate rows ... tokens <n>` (alongside the existing `gdn_epi:` and `row_concat_cat:` lines). |
| `GGML_CUDA_FUSE_GDN_NORM_GATE_SILU` | **on** | **kill-switch** | Widens the GDN output-norm fold to a SILU gate, which is what `qwen35`/`qwen35moe`/`qwen3next`/`clover-moe` emit (the matcher took a SIGMOID gate only, i.e. qwen4exp, so the fold never fired on the two GDN families the delivery validates).  Bit-identical; `0` restores the SIGMOID-only matcher, i.e. the A/B arm and the arm that shows the decline in the census.  Gate `scripts/gate-gdn-norm-gate.sh`. |
| `GGML_CUDA_FUSE_GDN_NORM_GATE_CENSUS` | unset | **diagnostic** | `1` makes the context destructor log `GDN_NORM_GATE_CENSUS … fused sigmoid= silu= declined silu=`.  Counters are taken at the gate node (a replayed graph adds nothing) and the *declined* one is computed only while the census is on.  `fused silu=0` on a SILU model means the fold did not fire; `declined silu>0` proves a `SILU=0` arm non-vacuous. |

The same idiom — and therefore also default-on despite the name — covers `GGML_CUDA_DISABLE_IDX_RELU_SUM`,
`GGML_CUDA_CONCAT_VERIFY`, `GGML_CUDA_FUSE_GDN_STATE_GATHER` and `GGML_CUDA_DISABLE_GDN_CONV_SNAP`.

### 7.2 `GGML_CUDA_DISABLE_*` — value-gated (`=1` disables, `0` keeps it on)

`GGML_CUDA_DISABLE_FUSED_ADDMUL`, `GGML_CUDA_DISABLE_FUSION`, `GGML_CUDA_DISABLE_GDN_CPY`,
`GGML_CUDA_DISABLE_HC_FUSION`, `GGML_CUDA_DISABLE_L2_NORM_PAIR`, `GGML_CUDA_DISABLE_MOE_DOWN_FOLD`,
`GGML_CUDA_DISABLE_NORM_PAIR`, `GGML_CUDA_DISABLE_MOE_MMQ_FUSION`, `GGML_CUDA_DISABLE_MWR`,
`GGML_CUDA_DISABLE_NORM_Q8_1`, `GGML_CUDA_DISABLE_NORM_ROWS`, `GGML_CUDA_SCALE_UNARY`,
`GGML_CUDA_DISABLE_SHEXP_DOWN_GATE`, `GGML_CUDA_DISABLE_SNAKE`, `GGML_CUDA_DISABLE_SSM_CONV_IN`,
`GGML_CUDA_DISABLE_SSM_PRESCAN`, `GGML_CUDA_DISABLE_WEIGHTED_DOWN`.

`GGML_CUDA_DISABLE_NORM_PAIR=1` restores the two separate GDN q and k l2-norm launches; the default runs both
in one paired kernel with the same per-row body, so each output is bit-identical.  It is taken only when both
inputs are F32 views of the same `view_src` with equal shape, strides, eps and scale and only no-op nodes sit
between them.

### 7.3 `GGML_CUDA_DISABLE_*` — **presence-only** (any value, including `0`, disables)

`GGML_CUDA_DISABLE_CONV_FUSION`, `GGML_CUDA_DISABLE_MMID_512`, `GGML_CUDA_DISABLE_MMQ_ROUTED`,
`GGML_CUDA_DISABLE_MMVQ_DENSE_BAND`, `GGML_CUDA_DISABLE_MMVQ_MOE_BAND`,
`GGML_CUDA_DISABLE_RMS_NORM_MUL_ROPE`, `GGML_CUDA_DISABLE_ROPE_SET_ROWS`,
`GGML_CUDA_DISABLE_TOPK_MOE_FUSION`, `GGML_CUDA_DISABLE_ROPE_FWHT`, `GGML_CUDA_DISABLE_FWHT_Q8_1`,
`GGML_CUDA_DISABLE_ROPE_MROPE_FUSE`, `GGML_CUDA_DISABLE_ROPE_FWHT_SET_ROWS`.

* `GGML_CUDA_DISABLE_ROPE_MROPE_FUSE` puts `MROPE`/`IMROPE` back on the unfused norm + `rope_multi` + FWHT
  chain; `GGML_CUDA_DISABLE_ROPE_FWHT_SET_ROWS` stops the fused rope kernel from also writing the q8_0 K/V
  cache rows.  It is live on iSWA archs too, and inert where the V-row write cannot apply.
* The two r78 switches split the KV-rotation fusions: `DISABLE_ROPE_FWHT` keeps the rotation's FWHT as its own
  launch, `DISABLE_FWHT_Q8_1` stops the attention-output FWHT from also writing the output projection's Q8_1.
  Both are bit-identical to the unfused path.
* `GGML_CUDA_DISABLE_CONV_FUSION` is the off switch (and the multi-device A/B arm) for the direct GDN conv and
  everything that rides it.  The old force-on knob `GGML_CUDA_CONV_FUSION_MULTI` is **retired** — the fusion
  is on for every device count.

### 7.4 Other kernel tuning

The quantized-KV decode folds (`GGML_CUDA_QK_ROTATE_HADAMARD`, `GGML_CUDA_FUSE_V_FWHT`,
`GGML_CUDA_FA_COMBINE_FWHT`, `GGML_CUDA_QK_PAIR_FWHT`, `GGML_CUDA_FUSE_ROPE_FWHT`) key on the cache
`SET_ROWS` being `Q8_0`, or — on a wave32 device, which is every RDNA target — `Q4_0`, `Q5_0` or `IQ4_NL`,
because those are the quantizers the fused kernels reproduce.  `q5_1`, `q4_1`, `f16`, `bf16`, `f32` keep
their separate launches, and a non-quantized cache carries no Hadamard rotation, so the folds have no pattern
to match.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_KV_FOLD_Q4_0` | on | kill-switch | Whether the fused rope + FWHT kernel also writes a **q4_0** K/V cache row.  `0` restores the separate `k_set_rows_quant`/`fwht_cuda` launches.  Wave32 devices only (the group quantizer ballots over one 32-lane wave).  Bit-identical. |
| `GGML_CUDA_KV_FOLD_Q5_0`, `GGML_CUDA_KV_FOLD_IQ4_NL` | on | kill-switch | The same, for a **q5_0** / **iq4_nl** cache row.  Wave32 only.  Bit-identical. |
| `GGML_CUDA_MMVQ_RDNA3_SMALL_M` | `8192`, RDNA3_0 only | kill-switch / tuning | Row-count `M` band for the dense mmvq weight kernel's narrow (1-warp) block.  `M` is a tensor property, so all widths of a tensor take one branch — and the three fusion kernels that reproduce a dense weight launch take the same value, which is the width-purity requirement (`GREEDY-PURITY.md` §19).  `0` restores the older wide-block table. |
| `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K` | on, RDNA3_0 only | kill-switch | `0` restores the 8-warp ksplit block for a dense Q6_K weight with `K <= 512`; the default takes the already-instantiated 1-warp `small_m` block, which computes every row with the same lanes, items and warp reduction (the idle warps only added +0.0f), so the output is bit-identical at every width.  K is a weight dimension, so all widths of a tensor take one arm.  §59. |
| `GGML_PAIR_OFF` / `GGML_PAIR_DENSE_OFF` / `GGML_PAIR_ROUTED_OFF` / `GGML_PAIR_2X` | off | **A/B / bisect** | Paired-kernel variants: `PAIR_OFF` disables the gate+up pair fusion on both arms, `_DENSE_OFF` only the dense half, `_ROUTED_OFF` only the routed half.  The pair is the last owner of a gate+up pair (MMB's fused GLU and the triples are tried first), so on RDNA4 the routed switch is inert.  Pair and triple are bit-identical (`GREEDY-PURITY.md` §69). |
| `GGML_CUDA_DISABLE_VERIFY_GRAPHS`, `GGML_HIP_GRAPH_FORCE_UPDATE` | off | diagnostic | HIP graph-capture controls. |
| `GGML_CUDA_GRAPH_MAX_TOKENS` | **16** | kill-switch / tuning | The most tokens a graph may have and still take the HIP/CUDA graph path.  The band is a **token count, not "a verify"**: a fixed-width verify and a fixed-depth single-sequence draft both replay.  `8` restores the previous band.  Costs: a width that **moves** pays a capture per new width, and 9..16-row pre-fill ubatches are captured too.  Because a 9..16-row op with a native-capable K/V cache stages, the FA staging arena is no longer grown from inside a capture.  Gate `scripts/gate-graph-replay-width.sh`. |
| `GGML_CUDA_FA_KQ_BLOCKS_CENSUS` | unset | **diagnostic** | `1` logs one WARN per CUDA context when freed: the packed-bitmap line (`reuse= calls= built= reused= declined …`) and the derived-bitmap line (`FA_KQ_DERIVED_CENSUS dev= reuse= calls= built= reused= declined off= noeval= size= capture= nomem= full=`, r640).  `calls` counts the sites in **both** arms, so `reuse=off calls=N` proves the path was taken; without it the off arm reads all zeros and cannot be told from a run that never reached the code. |
| `GGML_HC_UP_V2` | on | kill-switch | `0` restores the row-at-a-time BF16 `hc_mix` up/collapse kernel; the default is bit-identical and considerably faster on the op. |
| `GGML_CUDA_GRAPH_KEY_DATA` | on | kill-switch | `0` restores the old HIP graph-cache key (the first node's `ggml_tensor` *object* address).  The key is the first node's **`data`** pointer, which is what a captured graph bakes in and is stable across a Meta rebuild; with the object address the cache never warmed under `-sm tensor`. |
| `GGML_CUDA_GRAPH_KEY_WEIGHT` | on | kill-switch | Also keys the graph cache on the subgraph's **weight identity** plus a structural signature.  A first-node-data key alone cannot tell the per-layer subgraphs of one split graph apart (they all begin on the same activation buffer), so one entry served every layer and the graph was run directly or recaptured on almost every call.  `0` restores the (first node, token count) key, which also restores the never-replayed behaviour — an A/B arm, not a fix. |
| `GGML_CUDA_GRAPH_MEM_GEN` | on | kill-switch | `0` disables the per-device graph memory generation: a graph that captured pool temporary / FA-staging / H2D-ring memory freed since is otherwise recaptured.  It also disables the r722 legacy-pool cross-context release on OOM.  **r722 OOM fallback (no new switch):** graph instantiation that fails with `cudaErrorMemoryAllocation` drops the context's other captured graphs and releases legacy pool blocks cached by captures other than the current one, then retries once (refused if another thread is capturing); a legacy pool that still OOMs after its own flush releases cached blocks of other legacy pools on the device whose contexts last computed on this thread and retries once.  VMM pools have no cached blocks and are unchanged (`try_alloc` lets the QSA3 caller fall back instead of aborting). |
| `GGML_CUDA_GRAPH_IGNORE_BUFFER` | on | kill-switch | Compare each replay node's header without the `ggml_backend_buffer*` handle (buffer type, usage and nullness are still compared), so a prefill -> decode compute-buffer drop/re-reserve that lands on the same tensor addresses replays the captured graph instead of recapturing it. `0` restores the full-header compare (A/B and bisect only). |
| `GGML_CUDA_GRAPH_KEY_SHAPE` | on | kill-switch | Mixes every node and source geometry and data pointer into the graph-key signature, so n_kv pad layouts and re-laid compute buffers keep separate cache entries instead of alternating one entry. `0` restores the first/last-node-only signature (A/B and bisect only). |
| `GGML_CUDA_GRAPH_MAX_ENTRIES` | `256` | tuning / kill-switch | Hard cap on cached CUDA/HIP graph entries per backend context; inserting above it evicts the least-recently-used entry (destroying its captured instances). Positive integer; unset/0/negative/unparsable keeps 256. |
| `GGML_CUDA_Q8_1_ARENA_FREE_OLD` | off | kill-switch (**opt-in**) | `1` restores the immediate `cudaFree` of a grown-out Q8_1 input arena.  Captured graphs keep pointers into it, so this reintroduces the `quantize_q8_1` page fault. |
| `GGML_CUDA_BF16_SRC1_CACHE` | on | kill-switch | `0` disables the per-graph reuse of the BF16 copy of a shared F32 src1 across the qwen4exp hc-mixer cuBLAS BF16 GEMMs (prefill only).  Bit-identical either way. |
| `GGML_CUDA_HC_POST_RMS` | **on** | kill-switch | Fuses the qwen4exp prefill chain `DSV4_HC_POST -> RMS_NORM -> MUL(gamma)` into one launch, computing the hc_post sum with the hc_post kernel's own statements (explicit RN mul/add since r566, matching the unfused chain) and then the norm's own reduction.  Bit-identical to the three ops.  Reachable with the DSV4_HC_POST op in the graph (the Meta/tensor-split default, or `LLAMA_FUSED_DSV4_HC_POST=1`) and only at prefill width; since r566 the post+rms matcher takes priority over the standalone post fold when this window follows, so it fires by default and the standalone fold no longer pre-empts it; stands down under `GGML_CUDA_RMS_NORM_VEC=1` and on an aliasing window.  Gate `scripts/gate-prefill-logits.sh --sm tensor` + `scripts/gate-hc-fusions.sh` (which includes the `GGML_CUDA_HC_POST_RMS_DEBUG=1` census, silent under `GGML_CUDA_HC_POST_RMS=0`). |
| `GGML_CUDA_HC_POST_RMS_DEBUG` | off | **diagnostic** | `1` logs one `fused=1` / `declined=<reason>` line per candidate node at INFO, which is how a gate proves the fusion is live instead of assuming it.  Since r566 the gate's forced-POST arm counts `fused=1` lines on both split states (834 tensor / 273 layer on gfx1201). |
| `GGML_CUDA_BF16_PRODUCER` | **on** | kill-switch / diagnostic | Lets the qwen4exp prefill producers of the BF16 GEMM activations write the RNE BF16 copy of their output in the same pass, so the GEMM skips its own conversion.  The F32 output is always written too.  `0` disables both producers; `2` is a debug mode that re-converts every cache hit and compares element by element (it allocates and synchronises, so never time it).  Same gate conditions as the GEMM lookup, so decode is untouched. |
| `LLAMA_HC_PIN_BLOCK_OUT` | off | kill-switch (**opt-in**) | `1` restores pinning every qwen4exp layer's `block_out` as a prefill graph output (costs ~1.9 GiB of the `-ub 2048` compute buffer). |
| `LLAMA_HC_MIX_PLANAR` | on | kill-switch | `0` restores the interleaved HC_MIX output instead of the planar layout (both CUDA ops, BF16 and Q8_0).  Byte-identical either way. |
| `LLAMA_HC_MIX_Q6K` | **on** (r564 exact path) | kill-switch | The default is the **bit-identical** exact fused Q6_K mixer (0.000000 / 100.000 % vs the chain on gfx1201, gfx1100 and gfx1151); `0` keeps the unfused hc chain for the Q8_0-down / Q6_K-up `GGML_OP_HC_MIX` (Qwen4-35B-A3B UD-IQ4_XS; `build_hc_mix` checks the low-rank-256 shape, Q8_0-or-null inject and both hc weights in a non-host buffer).  A Q6_K up always takes the exact rows kernel, so the Q8_0 A/B knobs (`GGML_CUDA_HC_MIX_PREQ`, `_UP_PRELOAD`, `_UP_FUSE`, `_UP_ROWS`) do not apply to it.  The Q8_0-up fused mixer is exact default-on since r567/A2 (`LLAMA_FUSED_HC_MIX=0` chain fallback); the Q8_0 A/B knobs restore the previous divergent kernels for evidence only.  §59. |
| `LLAMA_CONV_TAIL_CONT` | off | kill-switch (**opt-in**) | `1` restores the `cont` + `cpy` conv-state tail copy instead of the direct strided 2D memcpy. |
| `LLAMA_SHARE_SLOT_REV` | **on** | kill-switch | The conv-state store's rollback index is built once per graph per device and each conv layer takes its tail as a view; `0` restores upstream's per-layer chain (3 nodes and 3 launches per conv layer per graph).  Bit-identical.  The cost it removes is per **launch**, so it is worth most where a launch is expensive (`GGML_CUDA_DISABLE_GRAPHS=1`, Windows).  Gate `scripts/gate-slot-rev-share.sh`. |
| `GGML_CUDA_ASYNC_INPUT` | **on** | **kill-switch** | Async graph-input uploads: a `set_tensor` of ≤ 1 MiB into a COMPUTE buffer stages through a per-device 16 MiB pinned ring with a done-event ordering, so the host does not block on every copy; any setup failure falls back to the synchronous path.  `=0` also restores the pre-r90 direct copy from the caller's pointer for the two `set_tensor_*_async` paths.  The ring snapshots through a pinned buffer **unconditionally** — the pre-r90 defect was a copy from a CPU split's output that the next ubatch rewrote.  The 1 MiB limit is `GGML_BACKEND_ASYNC_SNAPSHOT_MAX`, and the scheduler gates its own async path on the same value (§2). |
| `GGML_CUDA_ASYNC_INPUT_BATCH` | **on** (inside `ASYNC_INPUT=1`) | **kill-switch** | A graph's staged inputs are queued per device and copied by **one kernel** when the next graph starts, instead of one `cudaMemcpyAsync` + one event record per input.  Any other buffer/backend access first drains the queue through the per-copy path; an overlapping upload, a full queue (64) or a ring wrap also waits.  Byte-exact.  `=0` restores the per-copy uploads. |
| `GGML_CUDA_ASYNC_INPUT_LAZY_DONE` | = the `_BATCH` default | **kill-switch** | `done_ev` is recorded by the **next upload** on that graph's stream instead of after every `graph_compute` (a decode step runs hundreds of graphs per device, each record a marker packet).  A context destructor flushes a still-pending event.  `=0`/`=1` override. |
| `GGML_CUDA_ASYNC_INPUT_DEBUG` | unset | diagnostic | Prints the ring's ordering **origins** and the first waits (stderr, first 16 events).  Its purpose is to make the origin count a measurement: the ring's ordering state is per host thread, so two contexts decoding on one device from two threads must log `origins=2`. |
| `GGML_CUDA_Q8_1_CACHE_EXACT` | unset | **kill-switch** | Any value restores the pre-r69 exact-shape Q8_1 cache key.  By default the cache matches the canonical row layout, so a `MUL_MAT_ID` view and a `MUL_MAT` view of one activation share one quantization.  **Not a knob on the identity itself:** the key walk stops at the first pointer change, so an offset view never shares the root's entry, and `q8_1_src_range_ok()` aborts if a source's read extent leaves its root buffer (`GREEDY-PURITY.md` §55). |
| `LLAMA_SHEXP_FIRST` | on | **kill-switch** | `0` restores the qwen4exp node order with the shared expert expanded after the MoE; the default expands it first so it shares the MoE segment's Q8_1.  Output bit-identical.  On a model whose shared-expert down+gate fusion fires, `=0` keeps that fusion. |
| `GGML_HC_MIX_Q8` | on | **kill-switch** | `0` restores the pre-r69 `hc_mix_bf16_up_collapse2` path and row mapping; the default writes the mixed rows' Q8_1 straight into the quantize cache for the mmvq consumers.  Output bit-identical. |
| `GGML_CUDA_BOUNCE_MIN` | `1` = every size | **kill-switch / tuning** | `buffer_get_tensor`, `buffer_set_tensor` (not weight buffers) and `buffer_get_tensor_2d` copy pageable host data through a reused 64 MiB pinned chunk per device — a pageable device↔host copy is slow on ROCm at any size.  A pinned host pointer keeps the direct copy; a failed chunk allocation leaves the copy direct and is not retried.  `0` (or unparsable) disables the bounce; a byte count is the minimum copy size that bounces.  HIP/CUDA only. |
| `GGML_CUDA_STAGE_PIN` | on | **kill-switch** | `0` restores the per-tensor `cudaMallocHost`+`cudaFreeHost` of the `set_tensor_2d` pinned staging buffer.  A `-sm tensor` load uploads each tensor through that gather buffer, so the old code allocated and freed ~8–32 MiB of pinned memory per tensor.  The buffer is now grow-only per device, retained for the process and bounded at **64 MiB** (a larger tensor falls back to the one-shot allocation).  Bytes, stream and sync are unchanged. |
| `GGML_CUDA_MOE_ROWS_ABREAST` | **on**, RDNA2 + RDNA4 | **kill-switch** | `mul_mat_vec_q_moe` walks the K-blocks once with the rows of a block side by side, in the same order the item loop gives each row, so **every row's partial sum is built identically and the output is bit-identical**.  IQ2_XS keeps the item loop where the rows do not share a K-block.  `=0` restores the item loop.  **The gate is the architecture** — compiled in the RDNA2 and RDNA4 device passes (RDNA4 since r697) — so it is inert on RDNA3.5/RDNA3/NVIDIA.  On RDNA4 the WP5 lean Q4_0 MoE kernel selection requires it. |
| `GGML_CUDA_RMS_NORM_NARROW` | **on**, RDNA2 only, `ncols <= 128` | **kill-switch / A/B** | `RMS_NORM` with `ncols <= 128` launches one warp per row and keeps the four strided columns in registers; the sums are added in the same order as the wide launches, so the result is **bit-identical** at these widths and the default grouping is unchanged.  The identity relies on the compiler contracting `x*x` into the first butterfly add exactly as in the wide form — re-check the bytes after touching those loops or the toolchain.  `=0` takes the 128-thread launch.  RDNA2 device pass only. |
| `GGML_CUDA_MOE_RPB_SHORT` | unset = on (RDNA4) | **kill-switch / tuning** | Rows per block for a short-K (`< 8` K-blocks per row) `MUL_MAT_ID` expert GEMM: RDNA4 uses **8** instead of `ceil(8 / K-blocks)`.  `0` restores the old rule; `2`/`4`/`8` force a value on any architecture; other values are ignored. |
| `GGML_CUDA_Q4_0_VDR4` | **on**, RDNA4 only | **kill-switch** | Dense Q4_0 on RDNA4 uses the one-lane-per-block VDR-4 dot product (`vec_dot_q4_0_q8_1_dense`; MoE Q4_0 stays VDR-2).  `=0` restores stock VDR-2 (`vec_dot_q4_0_q8_1`).  This is a **family switch** (different reduction mapping), not bit-identical: calibrated P1 point `--ctx 4096 --chunks 1 --ub 4 --kv q8_0` on Gemma4 reads base/control PPL 1.5824, true same-kernel control 0.000000 / 100.000 % (base/control files byte-identical; VDR2-off reads 0.000000 / 100.000 %), candidate **0.001863 / 98.730 %** PASS, candidate PPL 1.5802 (`GREEDY-PURITY.md` §152, numeric row `r701-q4-0-vdr4-rdna4`).  The archived `--ctx 2048 --chunks 2 --ub 4 --kv q8_0` point reads **0.003554 / 97.801 %** against a true 0.000000 / 100.000 % control and is a documented FAIL, never the record; secondary passing point `--ctx 2048 --chunks 2 --ub 4 --kv f16` 0.002582 / 98.289 %.  Inert on other architectures. |
| `GGML_CUDA_FA_COMBINE_Q8` | **on** | **kill-switch** | The flash-attention combine kernel also writes its output's Q8_1 blocks into the quantize cache, so the following quantized matmul skips its `quantize_q8_1` launch.  Taken only for a contiguous F32 combine output whose row length is a multiple of `MATRIX_ROW_PADDING` and whose `DV` is a multiple of `QK8_1`; the math is `quantize_q8_1`'s exactly.  `=0` restores the separate launch. |
| `GGML_CUDA_FA_COMBINE_FWHT` | **on** | **kill-switch** | At a 1-token `FLASH_ATTN_EXT` whose combine kernel runs and whose output feeds the quantized-KV output rotation and then an mmvq projection, the rotation is folded into the combine (same in-warp FWHT and scale, its Q8_1 published), so the FWHT launch goes away.  If the combine kernel does not run, the rotation runs as before and no cache entry is created.  `=0` off. |
| `GGML_CUDA_MOE_GLU_Q8` | **on** | **kill-switch** | The 1-token fused MoE gate/up + GLU kernel publishes the down projection's Q8_1 input (each block adds its rows to a self-resetting `(expert slot, 32-row group)` counter and the completing block quantizes it with one warp, zeroing the row's padding blocks).  Since r701 the GLU->Q8_1 mark also accepts a `MUL_MAT_ID` consumer (direct or after a `RESHAPE`) through `ggml_cuda_glu_q8_1_mmid_ok`, and the mark runs before the expert-cache GLU->MMID stand-down so a cache-band GEGLU still publishes the routed down's Q8_1.  Needs a 32-lane wave, `n_ff % QK8_1 == 0`, one token and a counter budget of `n_used * n_ff/QK8_1 <= 4096`.  `=0` off. |
| `GGML_CUDA_MOE_SHARED_GLU_Q8` | **on** | **kill-switch** | The same kernel's **shared-expert lane** also publishes its GLU output as Q8_1, into its own cache entry keyed on the shared GLU node, so that down skips its quantize.  Nested inside `GGML_CUDA_MOE_GLU_Q8`'s arming block.  It only wins where the shared down is its own node — a `ffn_down_shexp` that is Q8_0 is already fused away by `GGML_CUDA_DISABLE_SHEXP_DOWN_GATE`'s epilogue, where this is inert. |
| `GGML_CUDA_ROPE_SET_ROWS_V` | **on** | **kill-switch** | The fused `RMS_NORM + MUL + ROPE + VIEW + SET_ROWS` kernel (the plain F32/F16 K-cache path) also writes the V row of the immediately following V `VIEW + SET_ROWS`.  The matcher refuses unless the V view is used once, is not a graph output, and the V write touches nothing the fused kernel reads or the K rows it writes.  `=0` off. |
| `GGML_CUDA_MOE_RPB_WIDE` | **on**, RDNA3_0 only | **kill-switch** | MoE GEMV takes 4 rows per block instead of 2 when the row has ≥ 8 K-blocks, `blocks_per_row_x % n_groups == 0` (so every row keeps its K-blocks in the same thread group and order) and the launch still leaves ≥ 32 blocks per WGP.  `=0` restores the 2-row rule.  Inert on RDNA4/RDNA3.5/NVIDIA. |
| `GGML_CUDA_MWR_FOLD` | **on** | **kill-switch** | The 1-token MoE down `MUL_MAT_ID` also writes the following `moe_weighted_reduction`: the last expert lane to finish a row block sums over the experts in the reduction's own order and **expression**, and the reduction node launches nothing.  Armed only when the down node's output is exactly the reduction's `experts` operand with no shared-expert merge, when the reduction's output does not overlap the expert-id tensor later blocks still read, and only for a node `ggml_cuda_mwr_fold_serve_ok()` accepts (a 32-lane wave, one token batch dim, a contiguous output and a width bound).  Since r701 the exact RDNA4 Q4_0 down + weighted fold takes the single-warp lean kernel (`mul_mat_vec_q_moe_q4_0_lean_weighted<2>`), looping the selected experts in order inside one warp instead of a per-expert grid plus counter/fence pass; when the fold ran, the dead `mul_mat_scale_id` pass is skipped.  `=0` off. |
| `GGML_CUDA_MWR_FOLD_FIRST` | **on** in a `GGML_USE_HIP` build, **off** otherwise | **kill-switch** | The down + weighted-reduction fold **takes precedence** over the MUL-only down fold, which otherwise disqualifies the larger fold for the same `MUL_MAT_ID` (so a Qwen3.5/3.6-style decode folded only the MUL and left the reduction to a second launch per layer).  `=0` restores the old precedence.  **Default off outside HIP on purpose:** nvcc ignores the `#pragma clang fp contract(off)` the fold's sum needs, so there it would be the *less* exact of the two candidates; `=1` forces it on.  Gate `scripts/gate-mwr-exact.sh`. |
| `GGML_CUDA_MWR_EXACT` | **on** | **kill-switch** | No fma contraction in the expert weighted sum, across **both** implementations at once — the standalone reduction kernels and the mmvq fold.  HIP clang contracts `sum + (x * scale) * w` into an fma and no unfused graph does, so contracted both differed from the graph's `MUL`/`VIEW`/`ADD` chain at rounding level and the delivery's own MoE decode text was not the chain's text.  **One knob for both paths on purpose** — they replace each other at the same node, so an arm with only one exact would compare two different arithmetics.  `=0` restores the contracted pair.  Inert on a non-AMD backend, where the pragma is ignored.  Gate `scripts/gate-mwr-exact.sh`. |
| `GGML_CUDA_MWR_DEBUG` | unset = off | **diagnostic** | The weighted-reduction census, one line per event at INFO: `MWR EXACT exact\|contracted`, `MWR FOLD <node>`, `MWR FOLD ASIDE <node>`, `MWR FOLD DECLINE <node>` (the pattern matched but `serve_ok()` refused, so the MUL fold was not asked to step back) and `MWR FUSED <node>` (the standalone kernel ran).  `ASIDE == FOLD` is what makes the precedence claim observable.  A count is per graph evaluation. |
| `GGML_CUDA_ROPE_QK_PAIR` | **on** | **kill-switch** | A layer's Q norm+rope and K norm+rope (with its cache `SET_ROWS`, and the V row when allowed) run as one paired launch, Q blocks first, each block running exactly the single launch's body with its own recorded arguments.  The matcher refuses unless nothing in between writes over or reads the Q chain; both chains must have `n_embd_head < 1024`, identical rope parameters and positions.  `=0` off. |
| `GGML_CUDA_QK_PAIR_FWHT` | **on** | **kill-switch** | The **quantized-KV form** of the Q/K pair: Q's norm+rope+rotation is deferred to the V-rotation + K site and both run as one launch, each block running the single launch's body.  An orphaned deferred Q is launched on its own (with the FWHT when that is what was deferred).  `=0` off. |
| `GGML_CUDA_MMVQ_ROW_CONCAT` | **on** | **kill-switch** | Two or three consecutive dense `MUL_MAT`s over the same `src1` with the same weight type and `K` (V, K and Q projections) run as one ksplit launch, the largest weight's rows first, each written to its own destination with every row's dot product unchanged.  A separate template instance, so the plain ksplit kernels are untouched.  RDNA3_0 requires `small_m` and the rows-per-block to agree; RDNA4 needs only that every segment has an **even** row count (a 2-row block must not straddle a segment boundary).  1 token only; the 2..4-token strengthen is `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY` below.  `=0` off. |
| `GGML_CUDA_MMVQ_ROW_CONCAT_RDNA4` | **on**, RDNA4 only | **kill-switch** | The RDNA4 half of the row concat; `=0` restores the row concat as RDNA3_0-only.  Inert on every other arch. |
| `GGML_CUDA_MMVQ_ROW_CONCAT_MIXED` | **on**, RDNA4 only | **kill-switch** | The RDNA4 row concat also takes a **K-quant × Q6_K** pair (a `Q6_K` `attn_v` beside `Q4_K`/`Q5_K`/`IQ4_XS` Q/K, i.e. the K-quant "M" files), one launch running the `Q6_K` body for V's row blocks.  The ksplit body is `#include`d from `mmvq-ksplit-body.inc`, so the multi-column verify kernels' compiled code is unchanged (inlining it as a `__device__` body cost MTP decode).  `=0` restores the same-type-only matcher.  Inert on the UD files (attention is `Q8_0`) and compiled out on RDNA3/RDNA3.5. |
| `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY` | **on**, RDNA4 + RDNA3_0 | **kill-switch** | Extends the dense row concat from 1 token to 2..4 tokens (the MTP verify width), and on RDNA4 to 5..8 tokens for `Q8_0` short-K weights (`K < 4096`) when `GGML_CUDA_VERIFY_FOLDS_WIDE` is on (default; see §86).  RDNA4: `Q6_K` and `Q8_0` weights: attention q/k/v, GDN `attn_qkv` + `attn_gate`, NemoChonk GDN q/k/v and `wg`\|`alpha`\|`beta`; each segment keeps its own column stride and must be a multiple of 4 rows (`GGML_MMVQ_RDNA4_WEIGHT_RPB`); a group whose segments are all <= 256 rows is left to the verify-band GDN epilogue.  RDNA3_0: `Q8_0` only, for a group whose matmuls share the type, K, row stride and row count and whose segments each take the same `small_m` and rows-per-block as the concatenated launch; a grid in gfx1100's second dispatch-stall band is left as two launches.  Every row keeps its own unchanged dot product (RDNA4: one warp per row, no `small_m`; RDNA3_0: the same `small_m` nwarps), bit-identical; `=0` restores the one-token-only row concat.  `GGML_CUDA_MMVQ_ROW_CONCAT_RDNA4=0` also disables the RDNA4 half. |
| `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_Q8` | **on**, RDNA4 + RDNA3_0 | **kill-switch** | The Q8_0 arm of `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY` (RDNA4: NemoChonk GDN q/k/v and `wg`\|`alpha`\|`beta`; RDNA3_0: the Q8_0 verify row concat); `=0` leaves only the RDNA4 Q6_K verify row concat (and no verify row concat on RDNA3_0). |
| `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS` | **on**, RDNA4 only | **kill-switch** | At the verify width (2..4 tokens, Q8_0, short K; RDNA4 5..8 with `GGML_CUDA_VERIFY_FOLDS_WIDE`, §86) also runs the direct-form GDN gate/beta epilogue (`mmvq_gdn_epi_find(..., max_cols)`, writing gate and beta for every column) and the q\|k\|v concat elision (each segment writes its rows at the concat's column stride); `=0` keeps both one-token only.  Bit-identical; nested inside `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY`. |
| `GGML_CUDA_GDN_QKVZ_REORDER` | **on**, RDNA4 only | **kill-switch** | The `graph_optimize` structural pass at 2..4 tokens, Q6_K, `attn_qkv` + `attn_gate` (z): moves the later `attn_gate` projection directly in front of `attn_qkv` (it reads the same activation; only a weight matmul over that activation moves, and the scan stops at a write into the activation) so the verify row concat runs them as one launch.  In front because `attn_qkv` feeds the conv CONCAT the ssm_conv_in fusion skips.  Node order only, bit-identical.  Nested inside the `GGML_CUDA_MMVQ_CONCAT_REORDER` pass; `=0` off. |
| `GGML_CUDA_MMVQ_CONCAT_REORDER` | **on**, RDNA3_0 + RDNA4 | **kill-switch** | A structural pass right after the V/K rotate that gathers small quantized projections into the row concat: from the first `MUL_MAT` of ≤ 256 rows whose weight is quantized (and not `Q8_0`), it moves up to 2 later `MUL_MAT`s with the same `src1`, weight type, `K` and row stride directly after it (at most one larger than 256 rows).  It never moves a `MUL_MAT` whose output feeds a `CONCAT` within 8 nodes and never one with a `Q8_0` weight — both guards are load-bearing.  Idempotent; `=0` off.  It wins only on a GGUF whose GDN small projections are quantized (the unsloth UD quants keep them F32, where it is inert).  The Q6_K GDN `attn_gate` -> `attn_qkv` verify reorder (`GGML_CUDA_GDN_QKVZ_REORDER`) runs inside this pass. |
| `GGML_CUDA_QK_ROTATE` | **on** | **kill-switch** | A structural pass that moves the V / K projections of a Q-norm attention layer in front of the Q `MUL_MAT`, so the Q GEMV can join the row concat and the Q/K norm+rope pair.  It matches the Q chain, requires the nodes in between to be only `MUL_MAT`/`RESHAPE`/`VIEW` that read none of the Q nodes, and matches the K chain's rope parameters and position tensors before rotating — same nodes, one stream, bit-identical.  `=0` off (also disabled by `GGML_CUDA_DISABLE_FUSION=1`). |
| `GGML_CUDA_QK_ROTATE_HADAMARD` | **on** | **kill-switch** | With a **quantized** KV cache the Q chain ends after its rotation and V's rotation sits between the V and K projections, so the rotate above never matched.  This term takes Q's rotation into the Q chain and **defers V's rotation** behind it while the projections stay in front.  **1-token graphs, and 2..8-token graphs with `GGML_CUDA_QK_ROTATE_VERIFY`** (the row concat is a 1-token fusion on most shapes; prefill keeps the stock order); skipped entirely if a node left in front would read a deferred one.  `=0` leaves the Q chain ending at its ROPE. |
| `GGML_CUDA_QK_ROTATE_VERIFY` | **on** | **kill-switch** | Extends the QK rotate reorder to gated attention (qwen4exp / Qwen4-35B-A3B, Flash-Next) and the MTP verify band: the Q chain may start with a strided `GGML_OP_VIEW` of the merged Q+gate projection (graphs of at most 8 tokens), and `GGML_CUDA_QK_ROTATE_HADAMARD`'s deferral runs at 2..8 tokens as well as 1.  Same nodes on one stream, bit-identical; prefill above 8 tokens keeps the stock order.  `=0` restores both pre-change conditions (VIEW-Q rejected at any width, deferral at 1 token only).  Census: `GGML_CUDA_QK_PAIR_CENSUS=1` also prints `QK_ROTATE_VERIFY ARM <q> tokens=<n> view_q=<0\|1> had=<0\|1>`. |
| `GGML_CUDA_FUSE_V_FWHT` | **on** | **kill-switch** | After the rotate, V's 64-wide rotation sits directly in front of the K chain whose fused kernel already writes the q8_0 K and V rows, so that kernel rotates the V row itself (same in-warp FWHT and lane→element map).  Requires a single-use rotated V that is not a graph output, a 32-lane wave, `ne0 % 64 == 0` and a rotation input that does not overlap the cache rows it writes.  `=0` off. |
| `GGML_CUDA_TOPK_SORTED` | unset = on | **kill-switch** | `topk_moe`'s argmax uses DPP lane exchanges and per-lane sorted 64-bit keys for the gating outputs.  Same ids, weights and order (ties to the lower index).  `0` restores the per-round scan. |
| `GGML_CUDA_ROUTER_TOPK` | **on** | **kill-switch** | Folds an MoE router `MUL_MAT` (F32 or BF16 weights, F32 input, 1..4 token columns — RDNA4 5..8 with `GGML_CUDA_VERIFY_FOLDS_WIDE`, §86 — 64/128/256/512 experts) into the fused `topk_moe` launch, computing each logit with `mul_mat_vec_f`'s own arithmetic and running the unchanged selection in the block that finishes last.  Fires only where the dispatcher would run that kernel (not MMB, not Hadamard, no padding clear, no weight scale, no bias, no delayed softmax); the launch pads past the gfx1201 grid stall when the pad applies.  RDNA4 takes BF16 routers, 512 experts and the 2..4-token verify columns (MTP), and 5..8-token columns with `GGML_CUDA_VERIFY_FOLDS_WIDE` (default); RDNA3_0 also takes F32 routers of <= 256 experts at 2..4 tokens; every other arch keeps the F32 <= 256-expert 1-token fold.  `=0` restores the two launches; `=2` forces the fold past the RDNA4 > 128-expert gate (A/B).  Bit-identical logits. |
| `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY` | **on**, RDNA3_0 only | **kill-switch** | The RDNA3_0 2..4-token verify arm of `GGML_CUDA_ROUTER_TOPK` (F32 router, <= 256 experts); `=0` keeps the 1-token fold only.  Inert on RDNA4/RDNA3.5/NVIDIA, which use their own gate. |
| `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` | **on**, RDNA4 + RDNA3/RDNA3.5 (r696) | **kill-switch** | (r696 admits RDNA3/RDNA3.5 for the NemoChonk bias fold; co-launch itself remains graph-order unreached on NemoChonk.)  On a 512-expert MoE layer, co-launches the shared expert's down projection as extra blocks of the router + topk launch (blocks `[0, n_experts + pad)` run the topk body, the rest the down ksplit body with its own block index; neither waits for the other).  With `_SHEXP_DOWN_EXT` on (default) it admits Q8_0/Q5_0/IQ4_NL down weights, F32/BF16 routers and T=1..4 token columns; when the down launch uses one-warp blocks (Q5_0, IQ4_NL, long-K Q8_0) it packs 8 logical down blocks into each 256-thread block (one per warp, barrier-free with a per-warp block-bounds guard).  Strictly 512 experts (inert on 256-expert models).  Requires the compute stream, no reader of the down output in the router/topk chain and no buffer overlap; a combined grid on the gfx1201 stall signature takes one returning pad block.  `=0` restores the two separate launches.  Bit-identical. |
| `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT` | **on**, RDNA4 + RDNA3/RDNA3.5 (r696) | **kill-switch** | The extended admission of `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN`: `Q5_0`/`IQ4_NL` shared-expert down weights, `BF16` routers (as well as `Q8_0`/`F32`) and `T = 1..4` token columns (`=0` restricts admission back to the pre-extension `{Q8_0 down, F32 router, T == 4, 512 experts}`; the combined-grid pad is value-neutral and stays).  Requires `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` to be on; bit-identical. |
| `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK` | off | **diagnostic** | Exactness check for the co-launch (requires `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK` with `GGML_CUDA_DISABLE_GRAPHS=1`): after every co-launch reruns both standalone launches into the real buffers and compares every output word; prints `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK dev N: calls, mismatched words: down X, router Y` at 1, every 1000 and any mismatch.  Refuses a captured stream. |
| `GGML_CUDA_ROUTER_TOPK_LOG` | unset = off | **diagnostic** | Census of topk-moe launches and the shexp co-launch: one stderr line per power-of-two count per `(device, folded, experts, T, router type)` (`router_topk_moe census: device N n_experts E T N f32|bf16: folded|plain topk x count`), with `(padded)` for the folded arm, plus `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN: N co-launched, M declined` at calls 1 and 1000 (all admitted down types and token widths).  Counts graph builds and captures, not CUDA-graph replays; keep it out of hash runs. |
| `GGML_CUDA_FUSE_ROPE_FWHT` | **on** | **kill-switch** | A `ROPE` with **no** norm in front (Llama-style attention) followed by the quantized-KV rotation runs as one fused launch with the norm skipped, taking the K and V cache rows too when allowed.  NORMAL/NEOX rope with the full rotation only.  **Any token count, so prefill takes it too** — judge it with the prefill-logit gate.  On these models it fires on gpt-oss, not on qwen/gemma.  `=0` off. |
| `GGML_CUDA_GRID_STALL_PAD` | **on, RDNA4 only** | kill-switch / force-on | The gfx1201 grid-size dispatch workaround: a launch whose block count is a multiple of 256 (or work-item count a multiple of 65536) waits ~6–11 µs on gfx1201, so the mmvq/ksplit/moe, router_topk_moe, FA stream-K fixup, GDN norm pair and `get_rows` launches add one returning block.  Bit-identical.  A site whose one-step pad would land on another multiple of 256 is **refused**, not padded for nothing.  **Unset pads on RDNA4 only since r413** (the stall is measured there; on gfx1100 the extra block is a tail round of its own — a 196608-block ksplit launch 18.6 → 20.9 µs, gemma-4-26B-A4B tg128 −0.6…−1.0 % — and gfx1151 measures neutral).  `=0` turns it off everywhere; **`=1` forces it on every HIP arch**, which is the pre-r413 behaviour and the A/B arm.  Delete the helper and its call sites once AMD ships the fix. |
| `GGML_CUDA_GRID_STALL_PAD_DEBUG` | off | diagnostic | `1` logs one line per pad decision at INFO (the site tag, the grid and block shape, the block count before and after, or `NO pad possible`), which is what makes "the pad fired at that site" an observation.  Gate `scripts/gate-grid-stall-pad.sh`, whose `B0` arm runs the switch UNSET and asserts the arch default in both directions (RDNA4 pads, every other HIP arch does not), so the gate is also runnable on a gfx1100/gfx1151 box. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §7.4.*

### 7.5 Numerics selectors

*No kill-switch or diagnostic in this section: its variables are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §7.5.*

### 7.6 `--wmma-verify` / `GGML_CUDA_WMMA_MMVQ` — the verify band's WMMA iu8 matvec family — **opt-in, default OFF**

*No kill-switch or diagnostic in this section: its variables are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §7.6.*

### 7.7 The Q8_0 hyper-connection mixer (block 11) — **on**, one switch per piece

The Q8_0 `HC_MIX` op (a qwen4exp GGUF whose hc weights are Q8_0 — every unsloth UD quant) runs the same
launch count as the BF16 mixer: persistent `down_dots` counters instead of a per-call memset, a planar output
so the verify band needs no `ggml_cont`, a Q8_1 epilogue in the collapse, a combine+norm+Q8_1 kernel for the
fused `HC_COMBINE -> HC_MIX` pattern, and an up+collapse launch with the F32 inject rows on the down grid.
All of it is default-on; each piece keeps its own kill switch.  Text is byte-identical in every arm.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_HC_DONE_PERSIST` | **on** | kill-switch | `0` restores a per-call pool buffer zeroed by `cudaMemsetAsync` for `hc_mix_down_dots`' row counters.  The default keeps them in per-stream slots zeroed once at allocation and has the finishing block reset the counter it completes, so a decode band costs no memset launch. |
| `GGML_CUDA_HC_Q8_EPI` | **on** | kill-switch | `0` restores the separate `quantize_q8_1` launch for the matmuls that read `hc_mixed`: the collapse (or the fused up+collapse) also writes the mixed rows' Q8_1 with `quantize_q8_1`'s arithmetic.  Taken only where the consumers key on the `HC_MIX` dst itself, for a row length that is a multiple of `MATRIX_ROW_PADDING`. |
| `GGML_CUDA_HC_UP_PRELOAD` | **on** | kill-switch | `0` restores the previous up band kernel (weights read inside the dot, runtime `blocks_per_row`).  The default loads each thread's weight ints and scales into registers before the prologue barrier; the dot is the same on the same values.  Stands down on its own if the compile-time shape ever needs the old one.  **Since r432 it also gates the low rank-256 admission** (`blocks_up == 8`, Qwen4-35B-A3B), so `0` puts that shape back on the generic `hc_mix_up_silu_dot` + collapse launches -- the arm the up-kernel census is compared against. |
| `GGML_CUDA_HC_INJECT_DOWN` | **on** | kill-switch | `0` gives the F32 inject rows their own small launch instead of running them as the **first** blocks of the down grid (they read a whole `hc_dim` row, so at the tail they stretched the grid).  Inert unless the up+collapse launch was fused; a Q8_0 inject is already on the down grid. |
| `GGML_CUDA_HC_DOWN_MT` | **on** | kill-switch | `0` restores the per-`(row, token)` down grid: the default runs **one block per weight row for the whole band**, so `w_down` is read once per call instead of once per token (the op is band-only, `nt <= 8`).  Per token the item order, the dp4a dot, the warp butterfly and the fixed-order sum are the per-token kernel's; the inject rows keep one block per `(row, token)`; and `v = silu(lo/hc)`'s quantize uses one completion counter per q8_1 **group**.  Bit-identical output. |
| `GGML_CUDA_HC_UP_ROWS` | **on** | **A/B (restores the pre-exact kernel)** | `0` restores the fused up+collapse reference-block **emulation** (eight reference blocks per fused block, 16 KB of LDS partials) — since r567/A2 for the Q8_0-up class this is the **old divergent kernel** (the default is the exact `hc_mix_up_collapse_q8_exact<NT,QV,Q6K,BPR>`; the Q6_K-up class always stays exact).  The default computes each row's gate directly from the chain's ksplit xor tree, one thread per `(row, p)` preloading the row's weights, with only the gates going through LDS.  While this is on, `GGML_CUDA_HC_UP_FUSE` no longer selects the sub-block count.  **Since r432 it covers both low ranks**: `hc_mix_up_collapse_q8_rows` for 320 (exact rows at BPR 10 since r567) and `_rows8` for 256.  Both hard-code the butterfly order the default warp-reduce arms apply (16,8,4,2,1), so a `-DGGML_HIP_WARP_REDUCE_UPSTREAM` build takes the emulation, which calls `warp_reduce_sum`. |
| `GGML_CUDA_HC_UP_CENSUS` | **off** | census | `1` prints one INFO line per `(up kernel, n_tokens)` actually taken (`hc up: up=lowrank256-rows8 ...` / `up=band320-rows-exact ...` / the BF16 names).  Every exact up kernel is bit-identical to the chain, so an admission that silently stops matching reads the **same text** -- this line is the only oracle for the decision.  One line per shape per process, `LLAMA_LOG_INFO`, so it needs `-lv 4` and never touches a text arm.  `scripts/gate-hc-fusions.sh` runs it with its `GGML_CUDA_HC_UP_PRELOAD=0` control on the file under test. |

Two existing switches cover both hc weight classes: `GGML_CUDA_FUSE_HC_COMBINE_MIX` (the fused combine+norm,
both weight classes) and `LLAMA_HC_MIX_PLANAR` (the planar output, both ops).  Gates:
`scripts/gate-hc-fusions.sh` (which also runs the up-kernel census and its kill-switch control) plus
`test-backend-ops -o HC_MIX -o HC_COMBINE -o HC_COMBINE_MIX`.

---

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §7.7.*

---

## 8. Flash attention / QSA (qwen4exp)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_HIP_FA_BAND_WIDE` | on | kill-switch | `0` disables the wide band: query widths 5..8 (head 256, `K->ne[1] >= 4096`) then take the same 32-column block twice instead of one 64-column block.  The single pass and its own 16-warp geometry measured at parity end to end and keeps its per-column KV split identical to the 32-column block's, so `0` is a bisect/diagnostic switch, not a faster arm. |
| `GGML_CUDA_FA_RDNA3_WMMA_512` | **on** | kill-switch | RDNA3_0 (gfx1100-1103) head-512 takes WMMA prefill on top of the 256 head cap, on its own rows (Q in shared memory, 128 threads, 64-wide K/V/combine batches — the gfx1201-tuned rows spill on gfx1100).  `=0` sends head 512 back to the tile kernel.  It is a tile→WMMA **family switch**, so it moves the prefill logits against the tile kernel: judge it with the gate's `--family-switch` mode (`GREEDY-PURITY.md` §46). |
| `GGML_HIP_FA_GQA16_WMMA` | **auto** (q8_0-q8_0) | **kill-switch / tuning** | The RDNA4 head-128 GQA-16 prefill WMMA path (`ncols2 = 16`, `Q > 8`): folds all 16 query heads per KV head into one KV pass.  Unset = `auto`, selected only for the `q8_0-q8_0` pair where the gfx1201 prefill A/B measured a small win; `1` forces it for `f16-f16`, `q4_0-q4_0` and `q8_0-q4_0` too (those rows measured ~0.5-1 % slower at pp512/pp2048 on Muse Glimmer, so they are not the default); `0` disables the arm entirely.  Decode/verify (`Q <= 8`) deliberately stays on the existing width-pure tile/band path: the submitted decode/verify arm was slower here and its per-width `ncols1` / stream-k split would break `GREEDY-PURITY.md` §36.  Template instances exist for the four pairs in blocks `0004`/`0014`, dispatch in block `0016`. |
| `GGML_CUDA_PP_ATTN` | **on** (RDNA4) | **kill-switch** | The RDNA4 dedicated prefill attention kernels (`fattn-prefill-rdna4.cu`, block `0004`): head 256 / GQA-6 (`pp_attn_q`) and, since r701, head 512 / GQA-8 (`pp_attn_q512`, warp-pair D-split, 4 row groups x 2 D-half warps = 8 warps / 256 threads, 57,856 B LDS / 256 VGPR / 0 B scratch, BQ 8 tokens), q8_0 K with q8_0 or q4_0 V, contiguous K/V, `n_q >= 32`, no sinks/kv rows/bias/softcap/ALiBi, one stream.  `=0` restores the previous tile/MMA dispatch for both shapes.  It is a different kernel family (f16 output accumulation and a different reduction order), so it is prefill-logit gated: the head-256 point at ctx 2048 / chunks 10 / q8_0 KV reads mean KLD 0.002208 / same-top-p 98.798 % against its own `=0` arm (same-kernel ubatch control 0.002313 / 98.729 %); the head-512 family-switch point at `--ctx 2048 --chunks 3 --kv q8_0` reads base PPL 2.1436, candidate **0.007057 / 98.110 %** vs same-kernel ub256 control **0.012379 / 97.198 %** (base PPL 2.1436 / control PPL 2.1458) — a maintainer-approved prefill numeric exception for Gemma4 (2026-12-30, numeric row `r701-fa-pp-attn-head512`, `GREEDY-PURITY.md` §151); `gate-spec-purity.sh` PASS; `test-backend-ops -o FLASH_ATTN_EXT` covers the head-512 GQA-8 causal packed/derived cases at kv 8192/16384 x nb 32/77/512 (13/13 on the head-512 subset).  Tuning: `GGML_CUDA_PP_ATTN_MIN_Q` and `GGML_CUDA_PREFILL_CHUNK` in [`ENVIRONMENT.md`](ENVIRONMENT.md) §8. |
| `GGML_CUDA_PP_ATTN_RDNA3` | **on** (RDNA3_0) | **kill-switch** | The RDNA3_0 head-128 GQA-16 prefill attention kernel (`fattn-prefill-rdna3.cu`, block `0016`): head 128, 16 query heads per KV head, q8_0 K and V (and `iq4_nl` K/V only with the opt-in `GGML_CUDA_ATTN_RDNA3_IQ4NL=1`, [`ENVIRONMENT.md`](ENVIRONMENT.md) §8), `n_q >= 192`, packed or derived mask (finite F16 mask biases are added; `-inf` keys skipped), contiguous dst, odd head/straight layouts rejected; prefill uses 24-wave blocks staging three 32-key tiles between two barriers since r704 (one block per WGP on a 48-WGP round, rest blocks 8/12/16/24 active waves; bit-identical to the prior kernel); `=0` restores the tile/MMA dispatch.  Numeric family switch for q8_0 (`INVARIANTS.md` r638): `gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_PP_ATTN_RDNA3=0" --model ... --kv q8_0 --ctx 2048 --chunks 1 --ub 1024` reads mean KLD 0.000417 / same-top-p 98.827 % (control 0.000420 / 98.827 %, base PPL 6.2969 / control 6.2939).  Must pass `--ub` so the point reaches prefill.  `GGML_CUDA_DEC_ATTN_RDNA3=0` disables only its decode/verify/short-read (1..48-token) arm; the whole kernel is off with `GGML_CUDA_PP_ATTN_RDNA3=0`.  Since r687 (`INVARIANTS.md` r687) the split-key arm serves short-read batches up to 48 tokens (`P3_MAXQ_DEC` 8 -> 48; ub16 0.000428 / 98.431 %, ub48 0.000344 / 99.608 %, rows `r687-dec-attn-rdna3-ub16`/`-ub48`); prefill remains `n_q >= 192` and 49..191 stays generic.  The `iq4_nl` extension is over the fidelity limits (r650) so it is opt-in default OFF, not a default-on arm. |
| `GGML_CUDA_DEC_ATTN_RDNA3` | **on** (RDNA3_0) | **kill-switch** | Decode/verify/short-read (1..48 tokens since r687, `K->ne[1] >= 64`) arm of the RDNA3_0 GQA-16 attention kernel (`GGML_CUDA_PP_ATTN_RDNA3=0` turns the whole kernel off).  Keys are split in a fixed 96-part stride so the partition does not move with the padded KV extent or query width; output parts are merged by `flash_attn_combine_results`.  Decode family switch point: `gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_DEC_ATTN_RDNA3=0 GGML_CUDA_PP_ATTN_RDNA3=0" --ctx 512 --chunks 1 --ub 8` reads mean KLD 0.000439 / same-top-p 98.824 % (control 0.000517 / 98.824 %, base PPL 4.7927 / control 4.7874).  **r687 extension** (`P3_MAXQ_DEC` 8 -> 48): the new reaching widths read ub16 mean KLD 0.000428 / 98.431 % (control 0.000536 / 99.216 %, base PPL 4.7906 / control 4.7874) and ub48 0.000344 / 99.608 % (control 0.000462 / 99.608 %, base PPL 4.7790 / control 4.7874); rows `r687-dec-attn-rdna3-ub16`/`-ub48`.  The W=1..8 band is byte-for-byte the pre-r687 path; scratch is `n_parts * nelements(dst)` floats (~1.5 MiB/token, ~72 MiB at 48 on Glimmer's 32 query heads). |
| `GGML_CUDA_FUSE_DFLASH_CONV` | **on** (RDNA3_0 only) | **kill-switch / tuning** | The DFlash-2 draft dynamic convolution (`dflash-conv.cu`, block `0016`) in one launch: exact operations/order/rounding of CONT/REPEAT/ADD + per-tap PAD/MUL/ADD, bit-identical.  Unset = RDNA3_0 only; `=1` forces every device; `=0` disables it.  `GGML_CUDA_FUSE_TRACE=1` logs `FUSE_TRACE DFLASH_CONV <dst> taps ... block ... x ... nodes ...`. |
| `LLAMA_TEST_SEED` / `LLAMA_TEST_OP_NMSE` | unset | diagnostic (test harness only) | `LLAMA_TEST_SEED=<n>` makes `test-backend-ops` data deterministic so the same op on two builds can be compared element by element (unseeded, an NMSE moves by up to 13× between runs).  `LLAMA_TEST_OP_NMSE=1` prints the error magnitude every case already computes against the CPU reference, so a kernel-family switch is judged by *how far* each arm is from the truth.  Neither affects a model run. |
| `GGML_HIP_FA_BAND_FETCH_AHEAD` | **on** | kill-switch | With `q8_0` K and V read in place (decode/verify, `n_q <= 8`, head 256) the RDNA4 band runs a variant that fetches the next K/V batches into registers ahead of use and orders only shared memory at its barriers.  `=0` runs the same kernel without the fetch-ahead.  Bit-identical. |
| `GGML_CUDA_FA_TILE_PERM` | **on** (RDNA3/RDNA3.5/RDNA4) | kill-switch | The Q8_0 K/V tile loader converts int8 to f16 through `v_perm_b32` (byte ^ 0x80 under constant byte 0x64 = exact f16 `1024 + (q + 128)`, one packed `__hsub2` of 1152 gives exact `q`) instead of the per-element conversion (`fa_tile_q8_convert_perm` in `fattn-tile.cuh`, block `0000`).  Bit-identical: every int8 is exact in f16 and the block-scale multiply has the same operands; `=0` restores the per-element conversion, and the switch makes the Q8_0 tile kernels compile twice on HIP (its cost).  The helper/call site are guarded `GGML_USE_HIP && (RDNA3 || RDNA4)`, and `RDNA3` covers RDNA3.5/gfx1151 too; RDNA2/CDNA/RDNA4_M/NVIDIA keep the old conversion (non-RDNA3/4 HIP still instantiates an identical duplicate kernel).  Evidence: exact-fallback KLD A/B 0.000000 / 100.000 % at ub8 q8_0 on gfx1201/gfx1100/gfx1151, FLASH_ATTN_EXT 8185/8185 gfx1201 and 8121/8121 gfx1100/gfx1151 (q8_0 876/876 both arms), identical greedy text, gfx1201 Qwen3-Coder-30B-A3B Q4_K_M q8_0 tg128@d32768 +2.9 % (94.7 -> 97.4 t/s); row `r688-fa-tile-q8-vperm`. |
| `GGML_HIP_FA_BAND_WMMA_H128` | **auto** | kill-switch / tuning | The 128-dim class of the band: head 128 with a GQA ratio that is not a multiple of 8.  Unset = `auto`, a **work gate**: the layer takes the band only when `K->ne[1] * passes_saved >= GGML_HIP_FA_BAND_H128_MIN_WORK`, `K->ne[1]` being the layer's KV **cache size**.  Below the measured crossovers the band is 1.05–2.5× slower than the tile kernel.  `0` = off; `1` = on for every shape the predicate reaches (the measurement arm).  **Never keyed on the used length** — a verify batch moves that, and a decode step and its own verify must take one kernel (`GREEDY-PURITY.md` §36). |
| `GGML_HIP_FA_BAND_WMMA_H256` | **auto** | kill-switch / tuning | The **256-dim** class (27B GQA 6, 35B-A3B GQA 8, qwen4exp GQA 12).  Unset = `auto`, the work gate on `K->ne[1] * max(passes_saved, 1) >= GGML_HIP_FA_BAND_H256_MIN_WORK`, where `K->ne[1]` here is the **padded used length** the FA op sees, not the cache size.  The band loses at the decode width for every ratio and wins at verify width, so the gate keeps the shallow regressions out and leaves a depth residual (the price of the verify-width win).  `0` = off for this class; `1` = on for every 256-dim shape.  **Not keyed on the query width**, and note the one crossing: a verify batch that straddles the 256-cell padding boundary where the gate flips takes the other family for that step, so pin `0`/`1` for a family-stable run. |
| `GGML_QSA_DERIVED_VIS` | **on** | kill-switch | The QSA sparse attention derives a cell's visibility from two compact keys (`cell_vis` x the token's `q_vis`, a cell visible iff `0 <= key <= q_vis`) instead of reading the packed kq mask, which is what lets the mask tensor not be created at all (~800 MiB of compute buffer and the same again of host memory at depth).  `0` keeps the uploaded mask, i.e. the reference arm, and the two must read the SAME numbers — since r451 the keys carry one cell COLUMN per distinct sequence of the ubatch (a unified cache holds every sequence of the batch in one stream, so a per-stream key read the first sequence's cells for all of them, issue #445), and a batch whose token names several sequences keeps the mask.  Gate: `scripts/gate-qsa-multiseq-purity.sh` (logits identity on a multi-sequence batch; no text arm sees this class).  `GGML_QSA_DERIVED_BIAS` is its per-block sibling (a different, block-level derivation).  **Census**: at `-lv 4` the graph prints `qsa derived visibility: columns N, streams M, tokens T, kv K` once per column count, so an arm can prove which form it built. |
| `GGML_CUDA_FA_SPLIT_CONST` | **on** | **kill-switch** | Pins the **tile** kernel's decode/verify-band KV split (`parallel_blocks`) to a **run constant** — the value the efficiency search returns at one full wave, then `min(P_const, ntiles_KV)`.  The old search keyed P on `ntiles_KV`, which follows the KV cache's **padded used extent**, so a verify batch's extent sat up to `W-1` cells ahead of the plain decode of the same row and at a 256-cell multiple the two took different splits — re-grouping real KV iterations and moving the logits enough to flip a greedy near-tie.  `=0` restores the old search; it is the A/B arm and the negative control of `scripts/gate-spec-purity.sh`.  Throughput is flat at every depth.  P must never key on the query width or the KV extent (`GREEDY-PURITY.md` §96/§99). |
| `GGML_CUDA_FA_KV_MIXED` | **on** | kill-switch (block `0004` since r513; the PAIR is still not compiled by default) | `0` switches the **native read of a mixed K/V pair** off: `ggml_cuda_fattn_tile_kv_mixed_ok()` becomes false, the CUDA backend reports the pair UNSUPPORTED, and since r526 the compiled-pair context gate refuses a mixed-pair context (`models require the same K and V cache types`) instead of accepting it and silently placing FlashAttention on the CPU.  A same-type cache does not reach this path.  **The dispatch is in the default set but the pairs are not in the default `GGML_CUDA_FA_QUANTS` list, so a default build compiles no mixed instance and never reaches this code**; a build that lists `q8_0-q4_0`/`q8_0-q5_1` does.  Gate `scripts/gate-mixed-kv.sh --build` (its own variant build). |
| `LLAMA_ATTN_ROT_DISABLE` | unset = rotation **on** | kill-switch / A/B (**upstream**, not added by the delivery) | `1` forces the KV Hadamard rotation off.  With a quantized K or V cache the rows are rotated on the way in and the result on the way out, so the graph carries four rotation chains per layer plus one rotation constant **per layer** that `graph_max_nodes()` must budget for (`INVARIANTS.md` r267).  `1` is the reference arm for a suspected rotation problem and the pre-rotation numerics; it also drops the budget term with the tensors.  Not a speed knob: the rotation is what makes a quantized KV accurate, so a cross-arm text comparison is expected to move. |
| `GGML_CUDA_FA_BAND_SKIP` | **on** | kill-switch | The fully-masked KV-group skip in the decode/verify band: with `--kv-unified` a sequence's cells usually sit behind another slot's, and an idle slot's context stays resident, so the band used to read every `-INF` cell on every decode step.  It now gets the packed per-group bitmap and skips the groups that are `-INF` for every query row of its tile, keeping its round-robin KV split, so the result is bit-identical.  `0` restores the pre-r133 behaviour; `GGML_CUDA_FA_MASK_SKIP=0` disables the whole mechanism.  The band is the gate, so it applies on RDNA4, head 256, GQA 5..12, `n_q <= 8` only. |
| `LLAMA_KV_ROWS_DISABLE` | unset = rows form **off** when `--kv-unified` (opt-in since r359) | **A/B / opt-in** (**upstream**'s variable, repointed by the delivery) | `0` = "do not disable" = **opt in** to the compacted per-sequence row list (`ggml_flash_attn_ext_rows`); unset or `1` = the delivery default, the dense mask over the whole unified cache (the pre-r308 behaviour).  It is opt-in because the rows form was measured to LOSE at every shape this repo can reach on gfx1201 -- the reporter's own shape included, 17 % of decode at 90k in issue #365, 59 % on this box -- for two mechanisms: only the MMA kernel reads the row list, so a rows graph cannot take the band/tile family, and it cannot take the derived (materialised-mask-free) kq mask either, so the mask is built and host-filled per ubatch where the dense form derives it in the kernel.  Measurements and the two-form table: `INVARIANTS.md` r359 (GitHub issue #365).  The rows form is enabled by block 05's probe (`cparams.auto_fkvr = cparams.kv_unified`), which requires the probe graph to CONTAIN the node (`INVARIANTS.md` r308) and, since r358, that the acting device really implements it — an AMD MMA kernel (CDNA MFMA / RDNA WMMA with the GQA-optimised layout) does, so on RDNA the rows form now runs on the GPU.  Until r358 it returned `NONE` on every AMD arch, which placed one attention launch per joint layer per step on the **CPU** (silent, ~3x decode loss, `INVARIANTS.md` r308 item 3).  The two forms are different kernel families on a quantized/bf16 cache, so a text comparison across them is a family switch; within one form the native (`GGML_CUDA_FA_KV_NATIVE`) and staged arms must read one text. |
| `GGML_CUDA_QSA3` | **on** (RDNA3_0/RDNA3_5/RDNA4) | **kill-switch** | The packed-block QSA prefill path (`fattn-qsa3.cu`, block `0012`): default ON for RDNA3_0 (gfx1100) as well as RDNA3_5 and RDNA4 in the local r692 candidate fold (r691 release is the seqpar release).  `=0` disables it everywhere for A/B and bisect (a non-zero value is a no-op kept for older scripts) and lets qwen4exp skip materialising the natural F16 K/V packs.  RDNA3_0 was gated OFF after an early 2x RX 7900 XTX d64K loss; re-measured on a single 7900 XTX (2026-12-29) it wins at 4K..64K prefill (+6.6..+9.9 %), and its same-kernel-controlled family-switch KLD point (0.013602 / 94.786 % vs control 0.015607 / 94.449 %, base PPL 5.8650) passes only under the §46 calibration (`--allow-control-pass`); greedy text on a q8_0 KV `prose-rdna-boosts.txt -n 16` arm flips a near-tie between the arms (default 97 chars `01bd36d716b0` vs `=0` 90 chars `705847fd24a5`).  The 2-device gfx1100 arm remains owed.  **r722 OOM fallback (no switch):** the workspace is probed with `try_alloc`; when it does not fit, the launcher logs one WARN (`no memory for the scratch at N K/V cells, using the slower kernel without scratch for now`) and runs the VEC kernel without scratch, retrying the packed kernel after 1024 launches (a fit resets the latch so a later fallback warns again).  The fallback kernel is slower and not bit-identical to the packed one; the default path with memory to spare is unchanged. |
| `LLAMA_QSA_OFF` | off | kill-switch | Disables QSA. |
| `LLAMA_QSA_SPARSE_FA` | on | kill-switch | `0` = the dense masked path.  **This is the QSA oracle**: the width matrix is blind to a width-uniform corruption, so measure the perplexity ratio against `LLAMA_QSA_SPARSE_FA=0` when touching the QSA op. |
| `LLAMA_QSA_SCORE_STRIP_MULTISTREAM` | **on** | kill-switch | Enable the prefilling-indexer query strip (`LLAMA_QSA_SCORE_STRIP`, default 1024 tokens) on a non-unified multi-stream KV batch (`n_stream > 1`, e.g. `-np 2` without `--kv-unified`): each strip is scored at full block width, with causal block trimming still single-stream only (`qsa_position_prefix` requires one stream), so the arithmetic is identical to the unstripped scorer and only the intermediate score width shrinks (`-281.50 MiB` compute buffer at 131K `-np 2` on the contributor's dual-R9700 measurement; `qwen4exp_query_strip`/`build_qsa_top_k`, blocks `0012`+`0016`). `=0` restores the unstripped multi-stream batch (`n_stream > 1 -> n_tokens`); `LLAMA_QSA_SCORE_STRIP=0` disables stripping everywhere. The per-strip inputs are non-contiguous views and both `indexer-topk.cu` and `ops.cpp` derive stream strides from `nb[1..3]`; `LLAMA_QSA_SCORE_STRIP_DEBUG=1` prints the post-fix `QSA query strip: n_tps=... n_stream=... strip=... strips=...` census. Gate `scripts/gate-qsa-multistream-strip.sh` (gate 96) + `tests/test-qsa-multistream-strip.cpp` (CPU strided-vs-contiguous production oracle, now in the required offline ctest list) + `test-backend-ops -o INDEXER_TOPK` strided-view cases; numeric row `r716-qsa-multistream-strip` (`exact`). |
| `LLAMA_KQ_MASK_DERIVED` | **on** | kill-switch | `0` builds and fills the packed `n_kv × n_q` mask instead of registering the derived per-cell/per-query inputs, i.e. the pre-derived path.  Kill switch and **A/B reference arm** — the derived form is bit-identical at the logits, and it is also the work-around for a mask fill site that is not guarded.  The derived form is decided per batch: a batch it cannot serve (2-D positions, alibi, a multi-sequence batch the multiseq rule refuses) falls back to the packed mask by itself. |
| `LLAMA_KQ_MASK_DERIVED_MULTISEQ` | **on** | kill-switch | `0` restores the single-sequence rule: a ubatch holding several sequences takes the packed mask and re-reserves it.  On, sequence `k` of the ubatch has its cells and window shifted by `k * 2^23`, so one predicate keeps each token inside its own sequence's range.  Taken only with one KV stream, more than 32 tokens, every token in exactly one sequence, no cell carrying two of the batch's sequences, and every position below `2^23`; otherwise it latches and re-reserves once, so nothing grows mid-run.  **A/B reference arm** (`gate-prefill-logits.sh --ab "LLAMA_KQ_MASK_DERIVED_MULTISEQ=0"` measures 0.000000 / 100.000 %). |
| `LLAMA_KQ_MASK_DERIVED_MULTISTREAM` | **on** | **kill-switch** | `0` restores the pre-r644 `n_stream == 1` gate on a non-unified multi-stream KV cache (`n_seq_max > 1` without `--kv-unified`) and keeps the packed kq mask in the compute reserve. On, an active stream range `[s0,s1]` matching `get_n_stream()` derives one compact descriptor per stream when every token is in one sequence, the batch is equal-tokens-per-sequence with `n_tps > 8`, and any 2-D ext clause is degenerate; otherwise the batch falls back to the packed mask. Exact (same per-cell visibility predicate; the FA kernels read one `cell_pos`/`tok_lo`/`tok_hi` row per stream and one kq-block bitmap word run per stream; the derived-bitmap reuse key includes `n_streams`/`n_d_streams`). The dense mask is dropped from the reserve, so `-np 2` non-unified matches `--kv-unified`'s compute buffer. **A/B reference arm** (`gate-prefill-logits.sh --ab "LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0" --extra "-np 2"` reads -0.000001 / 100.000 %). Gate **89** `scripts/gate-kq-mask-derived-multistream.sh`. |
| `LLAMA_KQ_MASK_DERIVED_REUSE` | **on** | kill-switch / A/B | Whether the derived mask input may be reused when the graph's memory context wraps the attention cache it was built from (every Qwen3.x hybrid).  `0` restores the pre-r164 rejection, under which **every** single-sequence batch of more than 8 tokens rebuilt its graph (a long n-gram draft's verification, or an MTP verify at `--spec-draft-n-max >= 8`).  Reuse only — no arithmetic, no kernel; text and acceptance are byte-identical on and off.  iSWA keeps rejecting in both arms. |
| `LLAMA_KQ_MASK_PACKED_RESERVE` | unset = auto | **A/B arm / safety valve** | Whether `sched_reserve()` sizes the compute buffers for the **packed** mask.  Auto reserves it for an alibi model, a context whose multi-sequence batches the derived form cannot serve, and an M-RoPE model that can actually receive 2-D positions; a **text-only** M-RoPE context therefore reserves the much smaller derived layout.  `1` = always reserve the packed mask for an M-RoPE context (the exact A/B base); `0` = never (derived only, growth path as the fallback).  Allocation sizes only. |
| `GGML_CUDA_QSA_SCORE_WARP` | **on** | **A/B / kill-switch** | `0` sends the derived-cache pool rows back through the 256-thread `indexer_score_kernel` (one block per row) instead of the warp-per-row `indexer_score_derived_kernel`; the two are byte-identical (mean KLD 0.000000 / max 0.000060 run floor / same-top-p 100.000 % on Qwen4-35B-A3B at ctx 8192, W=4). Default on; the A/B arm for the derived-row kernel of the verify-band fused score (r543, PR #510). |
| `GGML_CUDA_QSA_SCORE_LOG` | off | **diagnostic** | `1` prints one `indexer-score: fused-score launched …` line on stderr for the first 4 launches of the fused indexer-score op, and the same for the derived-cache fill.  The sparse QSA decode arm is env-forced and both ops are device-only, so a re-derivation that stops building the node is silent.  stderr, so it can never perturb the generated text; `scripts/gate-qwen4exp-quant-coherence.sh` section E asserts ≥ 1 line on the sparse arm and 0 on both the chain arm and the dense arm, so the census's sensitivity is proved every run. |
| `GGML_QSA_TOPK_REGULAR` | **on** | kill-switch | `0` sends the QSA indexer top-k back to the cell-level block path.  The regular-layout fast path (one stream, derived visibility, a cache in position order) is validated by a device-side check kernel on every call; the fast path is bit-identical by construction and counts per BLOCK instead of per cell.  A cache that is not position-ordered DECLINES the check and takes the cell-level path, so the arm is inert rather than wrong there.  Gate `scripts/gate-qsa-topk-regular.sh`. |
| `GGML_QSA_TOPK_REGULAR_LOG` | off | **diagnostic** | `1` prints one `indexer-topk regular: …` line on stderr per launch for the first 4, because the fast path's fallback is SILENT — a cache that stops being position-ordered takes the cell-level path and every text gate stays green while the whole win is gone.  The verdict is a device flag mirrored to mapped pinned memory by the check kernel itself (part of a captured graph, where a host sync is not legal), so the line reports the launch BEFORE it.  0 lines on a `TOPK_REGULAR=0` arm proves the census sensitive. |
| `GGML_HIP_FA_TILE_GQA6_FOLD` | **on** | kill-switch | `0` stands the padded GQA-6 tile fold (block 05) down and takes the ordinary `ncols2 = 2` tile launcher, i.e. the pre-r376 kernel.  The fold places the six real query heads of a head-256/256 GQA-6 pair in ONE padded eight-column block (`ncols1 1, ncols2 8`), so a query row crosses a native q8_0 K/V cache once instead of three times; it is a separate kernel TU (the ordinary instantiations do not move at all) gated to `RDNA3_0` + a symmetric native q8_0 K/V pair + `n_q <= 8`.  It is **not** bit-identical by construction — the reduction grouping differs from the unfolded kernel, so it can move a greedy near-tie — and it moved none in any measured cell (gfx1100 and gfx1201: decode-width KLD 0.000000 / same-top-p 100.000 % in both arms and identical text).  The arm is proved by its one-shot INFO census at `-lv 4` (`padded GQA-6 tile fold ON`), which the gate requires at >= 1 and 0 in the kill-switch arm.  Gate: `scripts/gate-gqa6-fold.sh` (`MANIFESTS.md` gate 50). |
| `GGML_CUDA_MMB_ROUTED` | `1` on RDNA3/RDNA3_5, `0` on RDNA4 | **kill-switch** (routed MMB) | On RDNA3/RDNA3_5 the routed MMB path is **exact** for `IQ4_NL` and `IQ4_XS` (`Q8_1 x IQ4_NL/IQ4_XS` per-32 INT8-WMMA GEMM + fused `gate+up+SwiGLU`, r558 / A7), and since r621 (r655 on RDNA3_0) also exact per-32 for `MXFP4` (`mmb_routed_exact_gemm_kernel` WTYPE 2, doubled-E2M1 LUT, per-32 E8M0 weight scales); every other routed weight type stands down to stock MMQ.  RDNA4 has no routed MMB path (off; the old opt-in BF16 routed kernels were removed at r604, TODO #474) so `=1` is inert there.  `=0` restores stock routed MMQ on every arch (`MUL_MAT_ID` + fused GLU; the r557 skipped-slot zeroing contract is unchanged).  RDNA3/RDNA3_5 default `GGML_CUDA_MMB_ROUTED_THRESH`/`_GLU_THRESH` to **64**; census under `GGML_CUDA_MMB_LOG=1`: `MMB_ROUTED_EXACT_CENSUS ... exact_per32=1` (and `MMB_GLU fused` for the fused lane); the exact-fallback A7 point reads -0.000004 / 100.000 % vs `=0`.  The old BF16 routed arm was stood down on RDNA3_0 in r376 (issue #385) and removed at r604; at r559 the exact routed path is default ON there too (gfx1100 default `-0.000004 / 100.000 %` vs stock, `+7.2 / +7.5 %` pp2048/4096).  **Since r692** the routed exact harness also serves `IQ3_S` / `IQ3_XXS` / `Q2_0` / `IQ2_S` / `IQ2_XS` / `IQ2_XXS` on gfx11, each with its own default-ON kill switch (`GGML_CUDA_MMB_ROUTED_{IQ3S,IQ3XXS,Q20,IQ2S,IQ2XS,IQ2XXS}`, §10.12); routed `Q4_K`/`Q5_K`/`Q6_K` and `IQ1_M` still stand down to stock MMQ. |

**r701 exact native read.**  `ggml_cuda_fa_prefill_stages(cc, head_dim)` (block `0004`) makes the RDNA4 prefill read the q8_0 K/V cache natively for head > 256 (Gemma4 global head-512 layers) while head <= 256 keeps the whole-prefix F16 staging arena; both `launch_fattn` and `ggml_cuda_flash_attn_ext_stage_eligible` ask the same predicate.  It is exact (`0.000000 / 100.000 %`, `GREEDY-PURITY.md` §151); `GGML_CUDA_FA_KV_NATIVE=0` / `GGML_CUDA_FA_STAGE_MAX_MB=1` remain the forced-staged diagnostics.

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §8.*

---

## 9. GDN / SSM (block 02)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_GDN_CHUNKED` | on | kill-switch | Compared as a **string** against `"0"`: `GGML_CUDA_GDN_CHUNKED=0` forces the sequential kernel on the whole batch (correct, bit-identical, slow — the exact reference the prefill-logit gate compares against).  The chunked prefill threshold is the **snapshot set only**, `max(K>16?K:16)` — it used to follow `n_rs_batch`, so the draftless n-gram width moved the prefill split and changed the model's own greedy text. |
| `GGML_CUDA_GDN_TAIL` | on | kill-switch | Inside the chunked path, a single-sequence batch above the threshold runs the chunked kernel on its first `n_tokens - D` tokens and the **sequential** kernel on the last `D = max(K>16?K:16)` in the same launch, so the rollback snapshots exist for every batch.  `=0` restores whole-batch chunking.  Prefill-only. |
| `GGML_CUDA_GDN_CHUNKED_BF16` | on | kill-switch | The BF16/WMMA chunked GDN variant (RDNA3/RDNA4).  Near-lossless, not bit-exact (bf16 operands, fp32 accumulation), so it is a prefill-logit-gated arm.  `=0` runs the fp32 chunked kernel. |
| `GGML_CUDA_GDN_HILO` | off (opt-in `=1`) | **opt-in / exactness arm** (`RDNA4`, S_v = 128, f32 q/k/v) | Takes `gated_delta_net_chunked_hilo.cu` (block `0005`, dispatched from block `0012`): every WMMA product splits each f32 operand into bf16 hi/lo parts and runs three passes into f32 accumulators, matching the f32 sequential kernel at op-level NMSE ~1.5e-12 (~1e-6 RMS) where the default single-pass bf16 kernel is ~4.9e-7 (~1e-3 RMS).  Costs ~0.9 % prefill; replay ops stay on the other kernels.  It tightens B1 (`GGML_CUDA_GDN_CHUNKED_BF16`, already inside the prefill-logit limits), not any Tier A/A8 audit item (`archive/work/correctness-audit-2026-12-15/`). |
| `GGML_CUDA_FUSE_GDN_STATE_GATHER` | on | kill-switch | In the one-sequence `<= 16`-token decode/verify band the graph skips the per-GDN-layer recurrent-state `GET_ROWS` and the sequential kernel reads `s0` from the cache row directly (`GET_ROWS` is a plain copy, so bit-identical).  Presence idiom: unset = on, `0` = gather as before. |
| `GGML_CUDA_DISABLE_GDN_CONV_SNAP` | on | kill-switch | Where the direct GDN conv runs, its kernel also writes the 3-column recurrent snapshot tails, so the `CONCAT` and the snapshot `CPY`s launch nothing.  Only taken when a runtime byte-span check shows nothing between them writes over `state`/`x` or touches a snapshot destination and the destinations are disjoint — **except a destination that IS the state row, which is the in-place recurrent-state read and which the kernel takes by design** (it reads this channel's three taps before it writes the write-back).  `1` restores the plain `CONCAT` + `cpy_batch` path.  Bit-identical. |
| `GGML_CUDA_FUSE_GDN_CONV_GATHER` | on | kill-switch | In the band, the conv cache's `GET_ROWS` is deferred into the direct conv kernel, which reads the cache row itself and writes it back.  Requires the snapshot fold above and the CONCAT to be the gather's only reader.  `0` (or `GGML_CUDA_FUSE_GDN_STATE_GATHER=0`) restores the gather.  A `CONCAT` over a deferred gather the direct conv does not take **aborts** by design. |
| `GGML_CUDA_FUSE_GDN_CONV_DECODE` | on | kill-switch | The 1-token direct GDN conv on RDNA4/RDNA3_0, and only where it also elides the q/k l2 norm pair and the decode-only `ssm_prescan` would not take the conv first.  It is the enabler for the two folds above at one token.  `0` turns off only the 1-token path; `GGML_CUDA_FUSE_GDN_CONV_VERIFY=0` turns off the whole band. |
| `GGML_CUDA_FUSE_GDN_CONV_STORE` | on | kill-switch | The streamed-KV-era GDN conv step of a speculative graph (1..16 tokens a sequence, **1..8 sequences**, RDNA4) as one kernel: it reads the conv state (the cache row itself when the `GET_ROWS` is deferred), `x` and the taps, and writes the conv+silu row, the normalized q/k and the `Kw` snapshot windows straight into the rollback slots, so `CONCAT`, the window view, `SET_ROWS`, `SSM_CONV`, `SILU` and the norm pair all launch nothing.  Bit-identical (measured as prefill-logit KLD and width-probe maxdiff 0).  `=0` restores the chain; **`GGML_CUDA_DISABLE_CONV_FUSION=1` also stands this kernel down** — it replaces the same conv step, and disabling only the direct conv would leave the "chain" reference arm running this kernel.  `GGML_CUDA_CONV_DEBUG=1` prints a line per sequence count it fires at, which is what proves it ran. |
| `GGML_CUDA_FUSE_SHEXP_GATE_SIGMOID` | on | kill-switch | The shared-expert gate `MUL_MAT` (one row) + `SIGMOID` + `MUL` + `ADD` of qwen4exp in one launch: every block recomputes the one gate row and applies the same sigmoid/contraction expression to its slice, so the gate, the sigmoid and the product are never stored.  BF16/F32 gate weights only, decode/verify band.  Inert on every quantized model here. |
| `LLAMA_RS_ROLLBACK_DEBUG` | unset | **diagnostic** | `1` logs one `RSPREP` line per prepared ubatch and one `RSROLL` line per partial recurrent rollback (rollback distance, the sequence's last-batch shape, `n_rs_seq`).  Verbose; diagnosing only. |
| `GGML_CUDA_GDN_GATHER_INDEX` | unset = on | **kill-switch / diagnostic** | Replaces the `O(gathers × nodes)` `ggml_cuda_gdn_state_gather_deferrable` forward walk with one index per graph evaluation, built lazily on the first candidate so a non-GDN graph pays one pointer check per `GET_ROWS`.  `0` = the per-gather walk; `2` = both, aborting on a different answer.  Conservative relative to the walk, so the kernel path is unchanged. |
| `GDN_DBG_SKIP_KKT`, `GDN_DBG_SKIP_SCAN` | off | diagnostic | Skip stages (debug). |
| `LLAMA_TEST_RS_DEPTHS` | unset = the 1..15 gate | **test hook** (`test-recurrent-state-depth` only) | A list (`16,31,63`) or ranges (`16-63`) of rollback depths: Phase A runs at those depths instead of 1..15, Phase B and Phase E also at the listed depths above 15, and Phase D (a saved and restored sequence state with pending tokens must replay exactly) at every listed depth.  The ubatch of a case is widened to hold the rollback tail.  Unset, the default gate runs unchanged.  The deep depths exist for the n-gram replay rollback (`archive/work/ngram-v2-replay-r593/`); a context reaches them only through that request or this hook. |
| `LLAMA_TEST_RS_ROLLBACKS` | unset = every rollback 1..n_rs_seq | **test hook** | Only these rollbacks (`1,2,62,63`).  A full depth-63 sweep is 126 contexts; this picks the edges.  Changes which cases run, never their verdict. |
| `LLAMA_TEST_RS_EXACT_BAND` | unset = `all` | **test hook** | Which rollback cases check against a **same-width** reference: the accepted prefix followed by a different tail in one batch of the verify width, that tail rolled back, so the prefix rows come from the same kernels as the rolled-back context and the replay must match bit for bit (a removed token leaking into the kept state still shows, because the two removed tails differ).  The narrow reference (the prefix decoded alone) is not bit-comparable across a kernel-family switch: quantized weights take MMVQ up to 8 columns and MMQ above on gfx1201, dense weights MMVF up to 8 (up to 32 for the BF16 `ssm_alpha`/`ssm_beta` weights, `MMVF_MAX_BATCH_SIZE_FLAT`), MMB or BLAS above, and the switch points are per arch and per weight type (`mmvq.cu`, the `get_mmvq_*_max_batch_*` tables; gfx1151 also switches between widths 1 and 2, `TODO.md` #491).  The default `all` takes the same-width reference for every case whose prefix is shorter than the verify batch, so it needs no per-arch numbers.  A list (`8,32`, gfx1201's switches with Qwen3.8-27B) takes it only where prefix and verify batch fall on two sides of a listed switch and keeps the narrow reference inside one band, which also tests batch-width parity there.  `0` restores the narrow reference everywhere, i.e. the pre-fix test, which fails 64 Phase-A cases (`n_rs_seq` 8..15) on Qwen3.8-27B GSQ-RCO IQ3_S on gfx1201. |

---

## 10. MMB (block 08)

### 10.1 `GGML_CUDA_MMF32` — the F32 skinny prefill GEMM

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMF32` | **on** (RDNA4, RDNA3_5); unset = off on RDNA3 | kill-switch | `=0` disables (the old rocBLAS path).  RDNA4 and RDNA3_5 are the validated devices, so it is default-on there and the variable exists to disable it.  On **RDNA3 it is not a win**, so it stays opt-in (`=1`) there. |
| `GGML_CUDA_MMF32_LOG` | unset | diagnostic | Prints the first 16 resolved plans on stderr.  Does not change what is computed. |

### 10.2 The BF16 dense GEMMs while hipBLASLt is **off**

**The gate is the user's own pin, not a ROCm version.**  Every variable here is reachable only when rocBLAS has
been told to keep GEMMs off hipBLASLt (`ROCBLAS_USE_HIPBLASLT=0`, the determinism control of
`GREEDY-PURITY.md` §44, never pinned by the delivery).  With hipBLASLt on, the census reads 0 BF16 launches and
the default path is bit-identical; `GGML_CUDA_MMB_BF16_DENSE=1` is the only way to force it on there.

With hipBLASLt off, a qwen4exp model's BF16 dense GEMMs (the hyper-connection mixer, the BF16 router, the
shared-expert gate) fall back to rocBLAS's own Tensile kernels, which cost that model a large share of its
prefill; on RDNA4 from r568 they take **exact-order FP32-FMA MMB kernels** from 33 tokens (`T>64` only):
`mmb_bf16_exact_kernel` replays the pinned `MT64x32x8_SE_AMAS2...GSU1` order (64x128 8x8 128-thread tile when the
grid reaches `3*nsm` workgroups, else 64x64 4x4 256-thread) and `mmb_bf16_exact_gsu3_kernel` replays
`MT128x32x16_SE...GSU3` + `PostGSU3` (measured boundary: `M>64` or `M==64 && T<128` or `K<768` -> GSU1, otherwise
`M<=64 && K>=768` -> GSU3; `T<=64` declines to stock).  The pinned default is **bit-identical to the pinned stock
chain**: 0.000000 / 99.992 % PASS, candidate `.kld` byte-identical to the base (the 99.992 % is the gate's uint16
base top-tie artifact).  So on a ROCm line where the pin is mandatory this makes the pin cheap without moving the
arithmetic, and on a newer line nothing fires unless the user pins for another reason.  `GGML_CUDA_MMB_BF16_DENSE=0`
restores stock rocBLAS; the old divergent WMMA/tiny path is A/B-only behind `GGML_CUDA_MMB_BF16_LEGACY=1` (which
reproduces 0.011824 / 96.638 % and still honors `TINY_M_BF16`, `TINY_BF16_XH`, `SMALL_TILE`, `PRODUCER_BF16`).
The `MMB_BF16_EXACT ... order=gsu1|gsu3` lines under `GGML_CUDA_MMB_LOG=1` are the census (0 with hipBLASLt on,
>0 pinned, 0 pinned + `BF16_DENSE=0`).  The generic dense switch `GGML_CUDA_MMB_DENSE` is not pin-gated (it
controls the generic dense tile on every arch; off by default since r556, A8, and on gfx11 from r557 the exact
INT8-WMMA dense path is the default); its row is in the table below.

**Load-time hint (r568 follow-up, block `0000`).**  When the pinned exact default is active on an RDNA4 device
(`ROCBLAS_USE_HIPBLASLT=0`) and the model carries at least 8 MiB of eligible BF16 dense MMB weights (2-D BF16,
`K % 64 == 0`, `M >= 8`, not `token_embd`, in a non-host buffer on an RDNA4 device -- Meta devices unwrapped),
`load_tensors` writes one `warn:` line to **stderr**, the same channel as the delivery's arg notices, so it is
visible in `llama-cli` (whose default verbosity hides `LLAMA_LOG_WARN`), `llama-perplexity` and `llama-server`
without `-lv`.  It names the tensor count/MiB, the exact default, `GGML_CUDA_MMB_BF16_LEGACY=1`, the measured
pinned Flash-Next benefit (~3110 vs ~2537 t/s: +23 % over exact, +45 % over pinned stock) and the fidelity cost
(mean KLD ~0.0118 / same-top-p ~96.6 % against the pinned stock chain, over the 0.005 / 98.0 % limits).  It is
silent when the operator has already chosen an arm (`GGML_CUDA_MMB_BF16_LEGACY` set to any value, or
`BF16_DENSE=0`), when `GGML_CUDA_MMB=0` or `GGML_CUDA_MMB_BF16W=0`, when hipBLASLt is not pinned off, when the
eligible weights are not on a GPU device (`-ngl 0`), when the model has no eligible BF16 dense weights (e.g.
Qwen3.5-4B Q8_0) or under 8 MiB, and it never fires on gfx1100/gfx1151 (RDNA4 only).  `no_alloc` fit probes skip
`load_tensors`' tail before the hint.  Tested on gfx1201 (positive on the Flash-Next pinned point in
`llama-cli`, `llama-perplexity` and `llama-server`, and on a 2-device `-sm tensor` Meta setup; all negative arms
above and both gfx11 remotes silent).  It changes no arithmetic and no logits.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_BF16_DENSE` | **on** (RDNA4, and only while `ROCBLAS_USE_HIPBLASLT=0`) | kill-switch (+ force) | `=0` restores the rocBLAS/Tensile path (the exact pinned chain); `=1` forces the MMB exact-order path on even with hipBLASLt on (A/B only — the output then moves).  The arch default is an RDNA4 row field; on RDNA3_5/RDNA3_0 the generic BF16 dense path itself is opt-in since r556 (see `GGML_CUDA_MMB_DENSE`). |
| `GGML_CUDA_MMB_BF16_LEGACY` | **off** | **A/B only** | `=1` restores the pre-r568 divergent BF16 dense WMMA/tiny-M family (the WMMA tile, tiny-M warp kernel, `SMALL_TILE` geometry).  Never a default: on the pinned Flash-Next point it reads 0.011824 / 96.638 % vs pinned stock, and `TINY_M_BF16=0` / `TINY_BF16_XH=0` still move it (0.012710 / 96.817 %, 0.012474 / 96.760 %).  The exact-order default (`INVARIANTS.md` r568) is bit-identical to the pinned chain. |
| `GGML_CUDA_MMB_DENSE` | **off** on every arch | **opt-in** (force on/off) | The generic BF16 dequantizing dense tile (`mmb_dense_flag()` / `mmb_dense_tmask()`): off by default on every arch since r556 (A8).  `=1` restores the pre-S10 gfx11 path for all quantized dense types AND BF16 dense weights; `=0` forces it off; `GGML_CUDA_MMB_DENSE_TYPES=<csv>` opts in individual types.  On gfx11 the default is the exact per-32 `Q8_1 x INT8-WMMA` path for `Q5_0`/`Q8_0`/`IQ4_NL`/`IQ3_S` (r557) and stock MMQ for other types; the generic BF16 tile failed the prefill-logit limits on the 27B Q5_0 point (**0.015982 / 96.848 %** vs `MMB=0`) and is now opt-in only — on gfx11 `=1` or `DENSE_TYPES` selecting the type makes the exact path yield for that type.  The r557 exact default reads -0.000005 / 100.000 % PASS on both gfx1100 and gfx1151 and beats the old BF16 opt-in (+3.5..3.9 % gfx1100, +6.8..8.6 % gfx1151) and r556 default.  RDNA4's dense set (`Q4_1`) and its exact paths are unaffected. |
| `GGML_CUDA_MMB_TINY_M_BF16` | **on** (RDNA4) | kill-switch (legacy arm only since r568) | On `GGML_CUDA_MMB_BF16_LEGACY=1` (or on non-exact paths) BF16 weights with `M <= 8` take the warp-per-token kernel instead of padding a 256-row tile; `=0` = the dense tile.  Inert on the r568 exact default (which always uses the exact-order GSU1/GSU3 kernels). |
| `GGML_CUDA_MMB_TINY_BF16_XH` | **on** | kill-switch (legacy arm only since r568) | That tiny-M kernel reads the **bf16** copy of its activation rather than the F32 tensor; **not bit-identical**, so it is part of the legacy pinned-mode family switch (judge with the prefill-logit gate).  `=0` = F32 read.  Inert on the r568 exact default.  This is **not** a default-on numerics arm since r568: the shipping BF16 dense path is the exact-order kernel, and this variable only selects the old divergent family when `GGML_CUDA_MMB_BF16_LEGACY=1` is set; `GGML_CUDA_MMB_HC16` is the separate always-opt-in BF16 producer-slot numerics arm, so the two are not contradictory (TODO #474). |
| `GGML_CUDA_MMB_PRODUCER_BF16` | **on** | kill-switch | Takes the **RNE bf16 copy the qwen4exp prefill producers already wrote** instead of converting again.  Same rounding, same key as the cuBLAS lookup, **bit-identical**.  `=0` = always convert.  Only a BF16 weight routed here takes the producer copy; the exact-order path also reads this copy. |
| `GGML_CUDA_MMB_SMALL_TILE` | **on** (RDNA4) | kill-switch (legacy arm only since r568) | On `GGML_CUDA_MMB_BF16_LEGACY=1` a BF16 weight (no shadow) whose 256×128 grid is below `GGML_CUDA_MMB_SMALL_GRID` takes the first of 128×64 / 64×32 that reaches it; bit-identical.  `=0` = off.  Inert on the r568 exact default (which chooses GSU1 64x128 vs 64x64 by the `3*nsm` grid rule). |
| `GGML_CUDA_MMB_HC16` | **off** on every arch | **opt-in** | The hc producers' BF16 side copies: a dense MMB GEMM reads the copy instead of converting its activation, and the fused `DSV4_HC_PRE` reads the copy of the hyper-connection stream.  The marking passes are RDNA3_5-gated, so the variable is inert elsewhere.  **OFF by default, and it stays off** -- it is a *numerics* arm (the fused pre op reads the RNE-rounded BF16 `xn`, mean KLD 0.015575 / same-top-p 95.259 % against the F32 chain on the pinned prefill-logit point at ctx 1024; measured to be exactly that one rounding -- 0.000000 / 100.000 % against an in-register-rounding oracle), and a divergent-numerics feature is never a default.  `=1` is coherent since r426 (a strided UNARY producer used to publish its slot unfilled: GitHub issue #431, r425 shipped it off to stop the corruption) and reads the same text as the default on the canonical 5268-token chat; measured win at 73,466 tokens **+4.4 %** prompt eval (+8.5 % at 5268).  The two marking passes read this per-device policy through `ggml_cuda_mmb_hc16()`, so the policy is the switch.  Gate `scripts/gate-mmb-hc16.sh` (a positive oracle since r426: `=1` coherent and equal to the default, with the fault hook below as the non-vacuity control). |
| `GGML_CUDA_MMB_HC16_SKIP_FILL` | unset | **test hook / fault injection** | Reproduces, on purpose, the pre-r426 HC16 defect of GitHub issue #431: `ggml_cuda_op_unary`'s **strided** path publishes its BF16 producer slot and then writes no copy, so the consumer GEMM reads uninitialised memory (a run of one character from the first decoded token).  Needs `GGML_CUDA_MMB_HC16=1`.  It exists because a gate that only ever asserts "the shipped arm is coherent" cannot prove it would see the defect it pins, and the pre-fix build is gone: `scripts/gate-mmb-hc16.sh`'s `fault` arm MUST corrupt (run >= 32).  Never a supported configuration.  Precedent: `MOE_EXPERT_TAKEOVER_FAULT`. |

**Known limitation.**  The switch reads `ROCBLAS_USE_HIPBLASLT` from the environment, so a box where hipBLASLt
is absent entirely (the variable unset) is not detected and pays the Tensile cost with nothing taking over —
`GGML_CUDA_MMB_BF16_DENSE=1` is the escape hatch.  There is no rocBLAS API that reports the dispatch decision.

---

### 10.3 The FP4 dequants: the E2M1 table in registers (NVFP4 and MXFP4)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_FP4_PERM` | **on** | kill-switch | `0` restores the pre-r382 NVFP4 dequant **and the pre-r409 MXFP4 one**.  NVFP4: the E2M1 values from one `kvalues_fp4` table load per value inside `store_lds_a` (between the barriers around the LDS write), the bf16 pack with `mmb_pack2`'s round-to-nearest adds, and no `load_regs` prefetch — i.e. template value **WTYPE 19**, which is the old code and not a new weight format.  MXFP4: `mmb_dq_row_mxfp4` with the same table loads and the rounding pack — template value **WTYPE 20**, likewise the old code and not a weight format.  The default takes the table from four registers by `v_perm_b32` byte permutes (`mmb_fp4_lut4`) and packs without the rounding (`mmb_pack2_exact`) for both types (WTYPE 15 / 14), and prefetches NVFP4's 36-byte block like WTYPE 0.  It is **bit-identical** in both cases (a UE4M3 x E2M1 product has at most 6 significant bits and an E8M0 x E2M1 one at most 2, and bf16 holds 8, so the rounding is a no-op — `INVARIANTS.md` r382 / r409), so this is a bisect/A/B arm and never a supported configuration.  Reachable only where FP4 takes MMB at all: on gfx1100/gfx1151 only through the opt-in generic dense path (`GGML_CUDA_MMB_DENSE=1` or `GGML_CUDA_MMB_DENSE_TYPES=nvfp4`/`mxfp4`; the generic non-RDNA4 dense path is default-off since r556, A8), on RDNA4 NVFP4 dense is default ON via `GGML_CUDA_MMB_NVFP4` since r672 (`=0` restores MMQ); MXFP4 stays excluded on RDNA4.  Gate: `scripts/gate-prefill-logits.sh` over the two arms (the MMB-dense switch reads 0.000000 / 100.000 %), plus same-seed text. |
| `GGML_CUDA_MMB_NVFP4` | **`1` (on, RDNA4)** | kill-switch | `=0` keeps NVFP4 dense GEMMs on stock MMQ on RDNA4; RDNA3/RDNA3_5 are unaffected (their generic dense NVFP4 path stays opt-in via `GGML_CUDA_MMB_DENSE=1` / `GGML_CUDA_MMB_DENSE_TYPES=nvfp4`).  Default ON on RDNA4 (r672, contributor PR #673; maintainer-approved recorded numeric exception `r672-rdna4-dense-nvfp4`, 2026-12-27): output changes at rounding level (BF16 activations vs MMQ's q8_1), measured **0.000960 mean KLD / 98.990 % same-top-p** on Qwen3.8-27B-NVFP4-Q8_0 (base PPL 5.4749, candidate PPL 5.4758; `gate-prefill-logits.sh --record --ab "GGML_CUDA_MMB_NVFP4=0" --ctx 2048 --chunks 6 --pin ROCBLAS_USE_HIPBLASLT=0`), within the 0.005 / 98.0 % limits.  Routed NVFP4 (`MUL_MAT_ID`) stays on MMQ because the routed MMB path is RDNA3-only; `GGML_CUDA_MMB_LOG=1` prints the `MMB_DENSE ... type=nvfp4` launches. |

### 10.4 `GGML_CUDA_MMB_FP8` — kill-switch order, census, and the cost-record gate (block `0006`)

**Kill-switch order.**  `GGML_CUDA_MMB_FP8=0` (default) restores the pre-existing kernels *and the old census*
identically, and prints no census line.  `GGML_CUDA_MMB_FP8_GLU=0` keeps the standalone dense FP8 GEMMs and
stops only the fused `gate+up+SwiGLU` lane (`glu_pairs=0`).  `GGML_CUDA_MMB=0` stops the FP8 path as well —
the admission predicate tests `mmb_enabled_for_device()` **before** the FP8 test, which is the order the first
cut had backwards.

**Census (`GGML_CUDA_MMB_LOG=1`).**  No variable of its own: it rides the existing `GGML_CUDA_MMB_LOG`.  One
`MMB_FP8_CENSUS` line per device at context teardown, silent when `MMB_FP8=0` or `MMB_LOG=0`:

```
MMB_FP8_CENSUS dev=0 mmb=1 glu=1 min_t=128 gemms=397 dense=303(q4k=0,q5k=2,q6k=77,q80=62,iq4xs=0,
  iq4nl=162) glu_pairs=47(q4k=0,q5k=0,q6k=0,q80=0,iq4xs=0,iq4nl=47) wscale=397 act_cvt=254 act_hit=96
  fallback=0(mmb_off=0,non_rdna4=0,type=0,shape=0(m_lt_128=0,k_not_mult=0,noncontig=0,rows=0),short_t=1556)
```

`gemms` counts launches (`dense + 2*glu_pairs`), `wscale` the per-row scale tables built, `act_cvt`/`act_hit`
the per-graph activation quantizations and cache hits, and `fallback` **why** a GEMM was declined: `mmb_off`,
`non_rdna4`, `type=<names>` (the declined weight types, by name) and `shape=` with its own reason split —
`m_lt_128`, `k_not_mult`, `noncontig`, `rows`.  The dense/GLU counts break out per weight type
(`q4k`, `q5k`, `q6k`, `q80`, `iq4xs`, `iq4nl`), which is what tells a mixed quant's rows apart: a dynamic
`UD-Q5_K_M` file serves `q5k` only for part of its layers and declines the rest by type, and `k_not_mult` is
per-layout (`K % 256` for the superblock types, `K % 64` for `Q8_0`/`IQ4_NL`).  `short_t` is the decode/verify band (`T < min_t`) and it is the
only non-vacuity evidence that decode was left alone.  Read it before comparing two runs: on a GDN model
`shape=` is always the per-head `ssm_alpha`/`ssm_beta` GEMMs at `M=32`, and on a dynamic quant `type=` is the
`Q5_K`/`IQ4_NL`/`IQ4_XS` layers — both are legitimate declines, and neither is visible from a text hash.

**The arm stands down while a graph capture is active** (`ggml_backend_cuda_context::capturing`): it allocates
lazily (the per-row weight scales, the per-graph activation buffer) and `cudaMalloc` is illegal inside a
capture.  The default `min_t=128` already keeps it out of the `<= 16`-row captured graphs, so this only bites a
hand-lowered `MIN_T` — the same rule, and the same member, as the FA staging arena's capture guard.

**Gate: `scripts/gate-mmb-fp8.sh`** — a *cost-record* gate.  The default arm must be bit-identical and silent,
the enabled arm records its measured mean KLD / same-top-p per weight type (it will be above `0.005`; that is
the record, not a failure), the fused lane must reproduce the unfused FP8 chain, a sub-128-token prompt must be
inert, the `-sm tensor` arms must census once per rank, and the non-RDNA4 direction must be inert.  It pins
`ROCBLAS_USE_HIPBLASLT=0` on every arm.

---

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §10.3.*

### 10.5 `GGML_CUDA_MMB_I8` — kill-switch order, census, and the cost-record gate (block `0006`)

**Kill-switch order.**  `GGML_CUDA_MMB_I8=0` (default) restores the pre-existing kernels *and* the old
census identically, and prints no census line.  `GGML_CUDA_MMB_I8_GLU=0` keeps the standalone dense int8
GEMMs and stops only the fused `gate+up+SwiGLU` lane.  `GGML_CUDA_MMB=0` stops the arm as well, and the
admission predicate tests `mmb_enabled_for_device()` **before** the int8 test, so the order is
`MMB=0` > `I8=0` > `I8_GLU=0`.  The arm also stands down while a graph capture is active
(`ggml_backend_cuda_context::capturing`) for the same reason §10.4 does: it allocates its weight scratch
lazily from the pool.

**Census (`GGML_CUDA_MMB_LOG=1`).**  No variable of its own: it rides the existing `GGML_CUDA_MMB_LOG`, one
`MMB_I8_CENSUS` line per device at context teardown, silent when `I8=0` or `MMB_LOG=0`.  When `I8=1` it
REPLACES the `MMB_FP8_CENSUS` line for that device (the two arms share the counters), and with both
switches on the int8 arm is the one that claims a supported shape.

```
MMB_I8_CENSUS dev=0 mmb=1 glu=1 min_t=128 fwht=256 blk=256 gemms=397 dense=271(q4k=0,q5k=0,q6k=0,
  q80=271,iq4xs=0,iq4nl=0) glu_pairs=63(q4k=0,q5k=0,q6k=0,q80=63,iq4xs=0,iq4nl=0) act_cvt=254 act_hit=80
  fallback=96(mmb_off=0,non_rdna4=0,type=0,shape=96(m_lt_128=96,k_not_mult=0,noncontig=0,rows=0),short_t=2030)
```

Same field meanings as §10.4's line, plus `fwht=256 blk=256` (the rotation length and the rescale
period, so a future granularity change is visible in the census rather than only in the source) and
without `wscale` — this arm keeps no persistent weight cache at all, so there is no scale table to count.
`shape=<k_not_mult>` is per-layout here too, but the rule is coarser than §10.4's: `K % 256` for **every**
layout, including `Q8_0`/`IQ4_NL`, because the rotation is 256 wide.  **Read it before comparing two runs:**
`fallback=...(m_lt_128=N)` on a GDN model is the per-head `ssm_alpha`/`ssm_beta` pair at `M=32` and is
always there, and a `Q4_K_M` delta measured on a dynamic quant is smaller than the same kernel's delta on a
pure `Q4_K` file for that reason plus the routing mix — the two arms' per-type counts are what tell them
apart.

**Which arm to compare against which.**  `MMB_I8` is not a replacement for `MMB_FP8` and neither is a
default: measure each against the SAME exact base (the default arm), never against each other.  At the
cost point of §10.4, `I8` is 8.7x / 8.2x / 3.2x closer to exact on `Q8_0` / `Q6_K` / `UD-Q4_K_M` and is
`-4.3 %` / `+9.0 %` / `-1.5 %` against it in `pp2048` speed.

**Gate: `scripts/gate-mmb-i8.sh`** — a *cost-record* gate, the sibling of §10.4's.  The default arm must be
bit-identical and silent (including against a pre-amendment build via `BASELINE_CLI`), the enabled arm must
record its mean KLD / same-top-p per weight type (it will be near `0.005` / `98.0 %`; that is the record,
not a failure), the fused lane must reproduce the unfused chain at `0.000000`, a sub-128-token prompt must
be inert, the `-sm tensor` arms must census once per rank, and a non-RDNA4 box must be inert.  Its KLD arms
are DELEGATED to `scripts/gate-prefill-logits.sh` rather than reimplementing `--kl-divergence`, so there is
one instrument and one base-file bookkeeping; the cost arm passes `--max-kld 999 --min-top-p 0` to make that
instrument record the number it would otherwise refuse.  It pins `ROCBLAS_USE_HIPBLASLT=0` on every arm.

---

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §10.4.*

### 10.6 `GGML_CUDA_MMB_Q80_I8` — kill-switch order, census, and op/gate coverage (block `0006`)

**Kill-switch order.**  `GGML_CUDA_MMB_Q80_I8=0` restores stock MMQ and prints no `MMB_Q80_CENSUS` line.
`GGML_CUDA_MMB_Q80_I8_GLU=0` keeps the standalone dense GEMMs and stops only the fused `gate+up+SwiGLU` lane
(`glu=0 glu_pairs=0`, `dense` doubles).  `GGML_CUDA_MMB=0` stops the arm as well (`mmb=0 gemms=0` with
`mmb_off > 0`).  The opt-in arms take precedence: `GGML_CUDA_MMB_I8=1` and `GGML_CUDA_MMB_FP8=1` select their
own census lines instead (the Q8_0 arm is subordinate to both), and with both on `I8` wins as above.  The arm
stands down while a graph capture is active (`ggml_backend_cuda_context::capturing`), like its siblings;
`MIN_T` keeps it out of the <= 16-row captured graphs by default.

**Census (`GGML_CUDA_MMB_LOG=1`).**  No variable of its own: one `MMB_Q80_CENSUS` line per device at context
teardown, silent when `Q80_I8=0`, `MMB_LOG=0`, or the arm is not this process's selected dense arm:

```
MMB_Q80_CENSUS dev=0 mmb=1 glu=1 min_t=128 exact_per32=1 gemms=397 dense=271 glu_pairs=63 act_cvt=254
  act_hit=80 fallback=96(mmb_off=0,non_rdna4=0,shape=96(m_lt_128=96,k_not_mult=0,noncontig=0,rows=0),short_t=1612)
```

`gemms` counts launches (`dense + 2*glu_pairs`); `act_cvt`/`act_hit` are the per-graph activation quantizations
and cache hits (the buffer is released at graph begin/yield like the FP8/I8 caches); `fallback` names why a
Q8_0 GEMM was declined (`mmb_off`, `non_rdna4`, `shape=` with its `m_lt_128`/`k_not_mult`/`noncontig`/`rows`
split, `short_t` for `T < min_t`, which is the decode/verify band's non-vacuity evidence).  A model with no
Q8_0 dense GEMM is silent on this arm; `short_t > 0` is always there on a decode run.

**Op and gate coverage.**  `tests/test-backend-ops.cpp` carries three `MUL_MAT` Q8_0 cases that reach the arm
(`m=193,n=257,k=320` partial M/T/K; `m=128,n=128,k=64` aligned minimum; `m=300,n=500,k=512`), so the CPU
reference is an oracle for the partial tiles rather than only the model-shaped runs; the release
prefill-logit gate (`scripts/gate-prefill-logits.sh`, default arm against the recorded canonical 27B Q8_0
base) and the coherence gate are the model-level purity arms.  The sibling cost-record gates
`gate-mmb-fp8.sh` / `gate-mmb-i8.sh` pin their own census lines' silence on the default arm and their arms'
subordination; `GGML_CUDA_MMB_Q80_I8=0` is the exact-fallback A/B arm for `gate-prefill-logits.sh --ab`.

**RDNA3/3.5 (r557).**  The same exact path is default ON on gfx1100/gfx1151 using the 16-byte gfx11 WMMA
fragment (`m = 2*e + hi`); `GGML_CUDA_MMB_Q80_I8=0` restores stock MMQ, and on gfx11 the explicit generic dense
opt-in (`GGML_CUDA_MMB_DENSE=1` / `DENSE_TYPES=q8_0`) makes the exact path yield.  `MUL_MAT type_a=q8_0`
133/133 on both boxes; record `archive/work/rdna3-mmb-exact-dense/`.

---

*The default-on and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §10.5.*

### 10.7 `GGML_CUDA_MMB_IQ4NL_I8` — kill-switch order, census, and op/gate coverage (block `0006`)

**Kill-switch order.**  `GGML_CUDA_MMB_IQ4NL_I8=0` restores stock MMQ and prints no `MMB_IQ4NL_CENSUS` line.
`GGML_CUDA_MMB_IQ4NL_I8_GLU=0` keeps the standalone dense IQ4_NL GEMMs and stops only the fused
`gate+up+SwiGLU` lane (`glu=0 glu_pairs=0`, `dense` doubles).  `GGML_CUDA_MMB=0` stops the arm as well
(`mmb=0 gemms=0` with `mmb_off > 0`).  The opt-in arms take precedence: `GGML_CUDA_MMB_I8=1` and
`GGML_CUDA_MMB_FP8=1` select their own census lines instead (the IQ4_NL arm is subordinate to both).  The arm
stands down while a graph capture is active (`ggml_backend_cuda_context::capturing`), like its siblings;
`MIN_T` keeps it out of the <= 16-row captured graphs by default.  `M >= 16` is the admission floor (the tall
tile's `tall_min_m`), so an `M=4` HC-inject GEMM is declined (`shape(m_lt_16)` when `MIN_T` is lowered) and
keeps its pre-existing path; `K` must be a multiple of 64, `T >= min_t`.

**Census (`GGML_CUDA_MMB_LOG=1`).**  No variable of its own: one `MMB_IQ4NL_CENSUS` line per device at context
teardown, silent when `IQ4NL_I8=0`, `MMB_LOG=0`, or the arm is not this process's selected dense arm:

```
MMB_IQ4NL_CENSUS dev=0 mmb=1 glu=1 min_t=128 exact_per32=1 gemms=240 dense_128=146 dense_64=0 glu_pairs=47
  fallback=0(mmb_off=0,non_rdna4=0,shape=0(m_lt_16=0,k_not_mult=0,noncontig=0,rows=0),short_t=854)
```

`gemms` counts launches (`dense_128 + dense_64 + 2*glu_pairs`); `fallback` names why an IQ4_NL GEMM was declined
(`mmb_off`, `non_rdna4`, `shape=` with its `m_lt_16`/`k_not_mult`/`noncontig`/`rows` split, `short_t` for
`T < min_t`).  **RDNA3/3.5 are exact since r557**: the same exact path is default ON on gfx1100/gfx1151 with
the 16-byte gfx11 WMMA fragment (`m = 2*e + hi`), `GGML_CUDA_MMB_IQ4NL_I8=0` restores stock MMQ, and on gfx11
the explicit generic dense opt-in (`GGML_CUDA_MMB_DENSE=1` / `DENSE_TYPES=iq4_nl`) makes the exact path yield.
The old generic BF16 tile remains opt-in (`GGML_CUDA_MMB_DENSE=1`).  `short_t > 0` is always there on a
decode run, and a short-only run emits no line (so a sub-`MIN_T` prompt is silent).

**Op and gate coverage.**  `tests/test-backend-ops.cpp` carries four `MUL_MAT` IQ4_NL cases that reach the arm at
the default `min_t` (`m=48,n=257,k=320` and `m=193,n=257,k=320` for the `<64,64>` tile and partial M/T;
`m=128,n=128,k=64` the aligned minimum; `m=1024,n=1024,k=64` and `m=1536,n=1536,k=64` the `<128,128>` tile
past the `nsm*2` workgroup threshold on RDNA4/gfx1151 and gfx1100) plus one `MUL_MAT_FUSION` IQ4_NL fused-GLU
case; `MUL_MAT type_a=iq4_nl` reads 98/98 default and 98/98
with `MIN_T=16` (`gemms=4`/`13`), `MUL_MAT_FUSION iq4_nl` 1/1, `MUL_MAT Q8_0` 127/127, `MUL_MAT_ID` 1527/1527.
The model-level oracle is `gate-prefill-logits.sh --ab "GGML_CUDA_MMB_IQ4NL_I8=0"` on
`Qwen3.8-27B-IQ4_NL` (mean KLD 0.000000 / 100.000 %) and the fused chain against
`"GGML_CUDA_MMB_IQ4NL_I8_GLU=0"` (0.000001 / 100.000 % at ctx 512/chunks 4); the coherence/text arm is one
greedy hash across default / `_IQ4NL_I8=0` / `_GLU=0` / `MMB=0`.  The sibling cost-record gates
`gate-mmb-fp8.sh` / `gate-mmb-i8.sh` still pass their default/census/subordination arms on the new tree.

---

*The default-on and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §10.6.*

### 10.8 `GGML_CUDA_MMB_Q50_I8` — kill-switch order, census, and op/gate coverage (block `0006`)

**Kill-switch order.**  `GGML_CUDA_MMB_Q50_I8=0` disables the exact Q5_0 dense path and prints no
`MMB_Q50_CENSUS` line; on RDNA4 Q5_0 then falls to stock MMQ (it is removed from the RDNA4 generic MMB
weight-type and dense sets, so the old BF16 tile is never engaged).  `GGML_CUDA_MMB_Q50_I8_GLU=0` keeps the
standalone dense Q5_0 GEMMs and stops only the fused `gate+up+SwiGLU` lane (`glu=0 glu_pairs=0`, `dense` doubles).
`GGML_CUDA_MMB=0` stops the arm as well (`mmb=0 gemms=0` with `mmb_off > 0`).  The opt-in arms take precedence:
`GGML_CUDA_MMB_I8=1` and `GGML_CUDA_MMB_FP8=1` select their own census lines instead (the Q5_0 arm is subordinate
to both, and Q5_0 then falls to MMQ on RDNA4).  The arm stands down while a graph capture is active
(`ggml_backend_cuda_context::capturing`), like its siblings; `MIN_T` keeps it out of the <= 16-row captured
graphs by default.

**Census (`GGML_CUDA_MMB_LOG=1`).**  No variable of its own: one `MMB_Q50_CENSUS` line per device at context
teardown, silent when `Q50_I8=0`, `MMB_LOG=0`, or the arm is not this process's selected dense arm:

```
MMB_Q50_CENSUS dev=0 mmb=1 glu=1 min_t=128 exact_per32=1 gemms=4 dense_128=1 dense_64=3 glu_pairs=0
  fallback=0(mmb_off=0,non_rdna4=0,shape=0(m_lt_16=0,k_not_mult=0,noncontig=0,rows=0),short_t=56)
```

`gemms` counts launches (`dense_128 + dense_64 + 2*glu_pairs`); `fallback` names why a Q5_0 GEMM was declined
(`mmb_off`, `non_rdna4`, `shape=` with its `m_lt_16`/`k_not_mult`/`noncontig`/`rows` split, `short_t` for
`T < min_t`).  **RDNA3/RDNA3_5 are exact since r557** (Option B): the same exact per-32 path is default ON on
gfx1100/gfx1151 using the 16-byte gfx11 WMMA fragment (`m = 2*e + hi`, `n = l16`; the measured 27B Q5_0 point
reads **-0.000005 / 100.000 %** vs `MMB=0` with `gemms=496 dense_128=272 dense_64=96 glu_pairs=64` on both
boxes).  On gfx11 the explicit generic BF16 opt-in (`GGML_CUDA_MMB_DENSE=1` / `DENSE_TYPES=q5_0`) makes the
exact path yield and restores the old tile (**0.015982 / 96.848 %** recorded cost); `Q50_I8=0` and `MMB=0` stay
exact (stock MMQ for declined shapes).  Record: `archive/work/rdna3-mmb-exact-dense/`,
`archive/work/rdna3-mmb-bf16-precision/`.

**Op and gate coverage.**  `tests/test-backend-ops.cpp` carries four `MUL_MAT` Q5_0 cases that reach the arm at
the default `min_t` (`m=48,n=257,k=320` and `m=193,n=257,k=320` for the `<64,64>` tile and partial M/T;
`m=128,n=128,k=64` the aligned minimum; `m=1024,n=1024,k=64` and `m=1536,n=1536,k=64` the `<128,128>` tile
past the `nsm*2` workgroup threshold on RDNA4/gfx1151 and gfx1100) plus the submission's `MUL_MAT_FUSION` Q5_0
fused-GLU case.  `MUL_MAT type_a=q5_0` reads 68/68 default
(`gemms=5 dense_128=1 dense_64=4` on gfx1100, `dense_128=2 dense_64=3` on gfx1151) and 68/68 with `MIN_T=16` (`gemms=9 dense_128=1 dense_64=8`, `fallback=2` with
`m_lt_16=1,k_not_mult=1`), `MUL_MAT_FUSION q5_0` 1/1 (`glu_pairs=1`), `MUL_MAT Q8_0` 127/127, `MUL_MAT IQ4_NL`
97/97, `MUL_MAT_ID` 1527/1527.  The submission's `MUL_MAT type_a=q5_0` 63/63 default never reached the dense
kernels (its cases are below `min_t=128`) — the four added cases are the oracle for the tiles.  The model-level
point is `gate-prefill-logits.sh` on the 18.08 GiB Q5_0 requant (`--ctx 2048 --chunks 8 --ub 2048`, corpus
`prompts/kld-corpus-35b-in-domain.txt`): r531 default vs `GGML_CUDA_MMB=0` read 0.016190 / 97.654 % (FAIL);
r532 default, `Q50_I8=0` and fused-vs-unfused (`Q50_I8_GLU=0`, chunks 4) all read **-0.000000 / 100.000 %**
against the MMQ base (base PPL 2.4852, base sha256 `648fcb27...`).  The canonical
`gate-prefill-logits.sh` Q8_0 point reads 0.000000 / 100.000 %; `gate-mmb-fp8.sh --skip-kld` and
`gate-mmb-i8.sh --skip-kld` pass on the new tree; coherence reads `111 chars sha=7e6229b260f6`.

---

*The default-on and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §10.7.*

### 10.9 `GGML_CUDA_MMB_IQ3S_I8` — kill-switch order, census, and op/gate coverage (block `0006`)

**Kill-switch order.**  `GGML_CUDA_MMB_IQ3S_I8=0` disables the exact IQ3_S dense path and prints no
`MMB_IQ3S_CENSUS` line; on RDNA4 IQ3_S then falls to stock MMQ (it is removed from the RDNA4 generic MMB dense
set, so the old BF16 tile is never engaged).  `GGML_CUDA_MMB_IQ3S_I8_GLU=0` keeps the standalone dense IQ3_S
GEMMs and stops only the fused `gate+up+SwiGLU` lane (`glu=0 glu_pairs=0`, `dense` doubles).
`GGML_CUDA_MMB=0` stops the arm as well (`mmb=0 gemms=0` with `mmb_off > 0`).  The opt-in arms take precedence:
`GGML_CUDA_MMB_I8=1` and `GGML_CUDA_MMB_FP8=1` select their own census lines instead (the IQ3_S arm is
subordinate to both, and IQ3_S then falls to MMQ on RDNA4).  The arm stands down while a graph capture is
active (`ggml_backend_cuda_context::capturing`), like its siblings; `MIN_T` keeps it out of the <= 16-row
captured graphs by default.

**Census (`GGML_CUDA_MMB_LOG=1`).**  No variable of its own: one `MMB_IQ3S_CENSUS` line per device at context
teardown, silent when `IQ3S_I8=0`, `MMB_LOG=0`, or the arm is not this process's selected dense arm:

```
MMB_IQ3S_CENSUS dev=0 mmb=1 glu=1 min_t=128 exact_per32=1 gemms=4 dense_128=1 dense_64=3 glu_pairs=0
  fallback=0(mmb_off=0,non_rdna4=0,shape=0(m_lt_16=0,k_not_mult=0,noncontig=0,rows=0),short_t=48)
```

`gemms` counts launches (`dense_128 + dense_64 + 2*glu_pairs`); `fallback` names why an IQ3_S GEMM was declined
(`mmb_off`, `non_rdna4`, `shape=` with its `m_lt_16`/`k_not_mult`/`noncontig`/`rows` split, `short_t` for
`T < min_t`).  **RDNA3/RDNA3_5 are exact since r557** (Option B): the same exact path is default ON on
gfx1100/gfx1151 with the 16-byte gfx11 WMMA fragment, and the explicit generic BF16 opt-in
(`GGML_CUDA_MMB_DENSE=1` / `DENSE_TYPES=iq3_s`) makes the exact path yield on gfx11.  Record:
`archive/work/rdna3-mmb-exact-dense/`, `archive/work/rdna3-mmb-bf16-precision/`.

**Op and gate coverage.**  `tests/test-backend-ops.cpp` carries four `MUL_MAT` IQ3_S cases that reach the arm at
the default `min_t` (`m=48,n=257,k=256` and `m=193,n=257,k=256` for the `<64,64>` tile and partial M/T;
`m=128,n=128,k=256` the aligned minimum; `m=1024,n=1024,k=256` and `m=1536,n=1536,k=256` the `<128,128>`
tile past the `nsm*2` workgroup threshold on RDNA4/gfx1151 and gfx1100 -- `K` must be a multiple of 256, unlike
the 64-value IQ4_NL/Q5_0 cases) plus the submission's `MUL_MAT_FUSION` IQ3_S fused-GLU case.  `MUL_MAT
type_a=iq3_s` reads 61/61 default (`gemms=5 dense_128=1 dense_64=4` on gfx1100, `dense_128=2 dense_64=3` on
gfx1151) and 61/61 with `MIN_T=16`, `MUL_MAT_FUSION iq3_s` 1/1 (`glu_pairs=1`).  The submission's `MUL_MAT type_a=iq3_s` 56/56 default
never reached the dense kernels (its cases are below `min_t=128`, or `T < 128`) -- the four added cases are the
oracle for the tiles.  The model-level point is `gate-prefill-logits.sh` on a 12 008.30 MiB IQ3_S requant
(`--ctx 2048 --chunks 8 --ub 2048`, corpus `prompts/kld-corpus-35b-in-domain.txt`): r532 default vs
`GGML_CUDA_MMB=0` read 0.031992 / 96.579 % (FAIL); r533 default, `IQ3S_I8=0` and fused-vs-unfused
(`IQ3S_I8_GLU=0`, chunks 4) all read **-0.000000 / 100.000 %** against the MMQ base (base PPL 3.1250, base
sha256 `c510fea7...`; default same-top-p 99.988 %).  The local 27B UD-IQ3_S reads -0.000000 / 100.000 % too.

---

*The default-on and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §10.8.*

### 10.10 `LLAMA_HC_GATEMIX` — teardown census, debug switch, and long-prompt gate arm (block `0012`, r536)

**Teardown census (`-lv 4`).**  Whenever at least one `hc_gate_mix` launch ran on a device, context teardown
logs one `GGML_LOG_INFO` line per device (silent when `calls == 0`, including `LLAMA_HC_GATEMIX=0`):

```
hc_gate_mix: dev=0 mode=1 calls=102 (bf16_xn=0, f32_xn_2d=102, f32_xn_3d=0, i8_exact=102) wtype=(iq4_nl=102, q8_0=0, bf16=0)
```

`mode` is resolved per device via `mmb_gatemix_mode_for_device(device)`; `bf16_xn` / `f32_xn_2d` / `f32_xn_3d`
split launches by `xn` layout; `i8_exact` counts the exact per-32 `Q8_1 x {IQ4_NL, Q8_0}` INT8-WMMA launches
(on both RDNA4 and RDNA3/3.5 since r604, where the default serves the gfx11 16-byte fragment shim); `wtype=(iq4_nl,
q8_0, bf16)` counts admitted weight layouts.  Since r685 the line also carries `bf16_stream=<N>`: a BF16
activation stream admitted on the exact Q8_0/IQ4_NL path counts there (`LLAMA_HC_GATEMIX_BF16=0` removes the
admission; see §76; the 39-40 BF16-weight `hc_ffn_up` gates stay `wtype 2` on the fallback).

**Debug switch (`LLAMA_HC_GATEMIX_DEBUG=1`).**  Logs up to the first 4 fired launches (`HC_GATEMIX FIRED ...
path=i8_exact|bf16`) plus every admission refusal inside `ggml_cuda_hc_gate_mix()` (`reject
head/wtype/align/xn/shape` with tensor name).

**Op and gate coverage.**  `tests/test-backend-ops.cpp` adds 6 `DSV4_HC_PRE` `test_hc_gate_mix` cases
(`IQ4_NL`, `Q8_0`, `BF16` x 2D view and contiguous 3D F32 `xn` at `T=263`).  Under default `LLAMA_HC_GATEMIX=1`
the 4 `IQ4_NL`/`Q8_0` cases fire the exact `i8_exact` path on RDNA4 and RDNA3/3.5, and the 2 BF16 cases stay on
the unfused fallback (silent census for BF16); under `=2` all 6 fire (`i8_exact=4` on RDNA4 and RDNA3/3.5);
under `=0` the census stays silent.  `scripts/gate-hc-fusions.sh` adds a long-prompt (`-ub 512`, `-n 1`, `-lv 4`,
~700 tokens) census section: `mode=1` must fire with `i8_exact>0` on RDNA4 and RDNA3/3.5 for `IQ4_NL`/`Q8_0`,
`mode=2` must fire for all 3 types, `mode=1` must stay silent for BF16 on every arch, and `mode=0` must stay
completely silent.

---

*The default-on and opt-in catalogue rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §10.9.*

### 10.11 Dense exact k-quants, routed MXFP4 and fused FFN activation — RDNA3/RDNA4 kill-switch order, debug line and gate coverage (blocks `0006`/`0007`/`0012`/`0016`, r621/r655/r669)

**Kill-switch order.**  `GGML_CUDA_MMB_ROUTED=0` (or `GGML_CUDA_MMB=0`) restores stock routed MMQ for MXFP4
experts; on RDNA3_0/RDNA3_5 it also disables the routed `MMB_ROUTED_EXACT_CENSUS` path (RDNA4 has no routed MMB
path and stays on stock MMQ).  For the FFN activation chain, `GGML_CUDA_MMB_FFN_ACT_Q8_1=0` drops the fused
`Q8_1` helper and leaves `GGML_CUDA_FFN_ACT_F32=1` to run the F32-only fused kernel; `GGML_CUDA_FFN_ACT_F32=0`
restores the separate softcap and ReLU/SQR launches (and `GGML_CUDA_DISABLE_FUSION=1` is the graph-wide
fallback).  On RDNA4 the older decode-side `GGML_CUDA_FFN_ACT_Q8_1` (MMVQ) matcher is separate and still first;
the r621/r655 prefill matcher serves the remaining chain.  For the dense k-quant arm,
`GGML_CUDA_MMB_KQUANT_I8=0` returns Q4_K/Q5_K/Q6_K to the stock path on RDNA3_0/RDNA3_5; **RDNA4 declines the
arm unconditionally since r669** (issue #675: measured slower than stock MMQ on gfx1201 at `T=128..2048` for
all three types, so gfx12 keeps its own MMQ route and the switch is inert there).  On gfx11 the arm declines
only where the arch's own `ggml_cuda_should_use_mmq()` keeps the stock path on MMQ (RDNA3_5 Q6_K `T > 256`,
RDNA3_0 Q6_K `T > 128`), so the default stays exact.  `GGML_CUDA_MMB_KQUANT_I8_MIN_T` lowers/raises the dense
arm's token floor (default 128).

**Debug line (`GGML_CUDA_MMB_LOG=1`).**  The dense k-quant launcher prints up to 8 `MMB_KQUANT type=<type> M=<m>
K=<k> T=<t>` lines per quant type (the first launches of each `QT` template), alongside the existing
`MMB_ROUTED_EXACT_CENSUS ... exact_per32=1` line for the routed path.  `GGML_CUDA_GDN_EPI_LOG` is not involved in
these arms; the FFN activation fusion is silent (its graph-level dispatch is proven by the absence of the two
separate kernels in `rocprofv3` and by the default-vs-kill-switch greedy/KLD equality).  `GGML_CUDA_MMB_FFN_ACT_Q8_1=0`
with `FFN_ACT_F32=0` returns no fused line in a kernel trace.

**Op and gate coverage.**  `tests/test-backend-ops -o MUL_MAT` filtered by `-p 'type_a=q[456]_K'` exercises the dense
k-quant path on gfx1100/gfx1151 (the `m=128,n=256,k=4096` shapes reach the `T=256` Q6_K boundary); on gfx1201
it stays on stock MMQ since r669, and the op matrix still passes there.  `MUL_MAT_ID` with MXFP4
reaches WTYPE 2 on RDNA3_0/RDNA3_5 (RDNA4 keeps stock routed MMQ).  Full `-o MUL_MAT` 3796/3796 and `-o
MUL_MAT_ID` 1805/1805 pass on both gfx1100 and gfx1201 in the r655 validation.  The model-level oracle is
`scripts/gate-prefill-logits.sh`:

* `--ab "GGML_CUDA_MMB_KQUANT_I8=0"` on `Qwen3.5-9B-Q6_K` at `--ctx 512 --chunks 8 --ub 256`:
  **0.000000 / 100.000 %** (exact vs stock MMQ; base PPL 8.4679, pins
  `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load`).
* `--ab "GGML_CUDA_MMB_ROUTED=0"` on NemoChonk original MXFP4 at `--ub 2048`: **-0.000000 / 100.000 %** (base PPL
  6.4123); `--ab "GGML_CUDA_MMB_FFN_ACT_Q8_1=0 GGML_CUDA_FFN_ACT_F32=0"` on the same point: **-0.000000 / 100.000 %**.
* `--ab "GGML_CUDA_MMB_KQUANT_I8=0"` and `--ab "GGML_CUDA_MMB_FFN_ACT_Q8_1=0 GGML_CUDA_FFN_ACT_F32=0"` on
  NemoChonk Q4_K_M at `--ub 2048`: **-0.000012 / 100.000 %** and **-0.000012 / 100.000 %** (base PPL 6.4721;
  the negative value is the NemoChonk MoE logit-file quantisation floor — identical arms read the same, and the
  9B dense point reads `0.000000`); Q5_K_M vs `GGML_CUDA_MMB_KQUANT_I8=0` reads **-0.000011 / 100.000 %** (base
  PPL 6.4568).  Always pin `MOE_EXPERT_HEATMAP=load` on the MoE point.
* Greedy coherence (no `-lv`, same command, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`) default == all
  kill switches off: original MXFP4 `847 chars sha=1d65b29149ae`, Q4_K_M `844 chars sha=9ee6d8649b13`, Q5_K_M
  `798 chars sha=b6b73e1f2ff6`, Q6_K `851 chars sha=7edaed14a553`.  `llama-bench` same-build A/B (`-b 2048 -ub 2048
  -p 512,2048 -n 128 -r 2`, pins): original MXFP4 pp512 `940.88 -> 1046.78` (+11.3 %), pp2048 `1044.65 -> 1203.04`
  (+15.2 %), tg128 `31.66 -> 31.79` (+0.4 %); Q4_K_M pp512 `894.83 -> 957.65` (+7.0 %), pp2048 `1016.97 -> 1113.85`
  (+9.5 %), tg128 `41.35 -> 41.61` (+0.6 %).  r655 added the RDNA3_0/RDNA4 points: gfx1100 Q4_K_M vs
  `GGML_CUDA_MMB_KQUANT_I8=0` **-0.000011 / 100.000 %** (Q5_K **-0.000012**, Q6_K `-ub 128` **0.000001**),
  routed MXFP4 on NemoChonk **0.000000 / 100.000 %** and gpt-oss-20B **-0.000000 / 99.902 %** (one near-tie),
  FFN pair **0.000000 / 100.000 %**; gfx1201 Q4_K_M/Q5_K/Q6_K **-0.000000 / 100.000 %** (Q5_K `0.000001`) and
  NemoChonk 3-device tensor FFN pair **-0.000000 / 100.000 %**.  Same-build gfx1100 routed `gpt-oss-20B-MXFP4_MOE`
  pp512/pp2048 **+25.7 % / +14.2 %**; gfx1100 Q4_K_M +0.1 % / +0.7 %; gfx1201 Q4_K_M +1.3 % / +0.1 % (all
  pinned `ROCBLAS_USE_HIPBLASLT=0`).  r669 re-measured the gfx1201 dense k-quant arm with pure Q4_K/Q5_K/Q6_K
  27B models and the reporter's UD-Q5_K_XL model: it loses to stock MMQ at every width tested, so it is now
  declined on RDNA4 (issue #675; `MMB_KQUANT` census is absent on gfx1201).

### 10.12 `GGML_CUDA_MMB_ROUTED_*` — routed-expert exact INT8-WMMA IQ / Q2_0 / k-quant on gfx11 (blocks `0016`, r692 + r696)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_ROUTED_IQ3S` | **on** (gfx11: RDNA3_0/RDNA3_5) | kill-switch | `=0` returns routed `IQ3_S` experts to stock MMQ (`WTYPE 3`, 110 B/256 block, `mmb_iq3s_load_q64`, per-32 `d*(1+2*sc)`). |
| `GGML_CUDA_MMB_ROUTED_IQ3XXS` | **on** (gfx11) | kill-switch | `=0` returns routed `IQ3_XXS` experts to stock MMQ (`WTYPE 4`, 98 B/256, `iq3xxs_grid[256]` cached in LDS, per-32 `(ls*d + d/2)/2`). |
| `GGML_CUDA_MMB_ROUTED_Q20` | **on** (gfx11) | kill-switch | `=0` returns routed `Q2_0` experts to stock MMQ (`WTYPE 5`, 18 B/64 block, `(c-1)*d` perm LUT, one scale per 64 values). |
| `GGML_CUDA_MMB_ROUTED_IQ2S` | **on** (gfx11) | kill-switch | `=0` returns routed `IQ2_S` experts to stock MMQ (`WTYPE 6`, 82 B/256; stock MMQ's re-quantised `{8,25,43}->{16,50,86}` / rounded-min-half LUT, shared `d*smax/16` per-32 scale). |
| `GGML_CUDA_MMB_ROUTED_IQ2XS` | **on** (gfx11) | kill-switch | `=0` returns routed `IQ2_XS` experts to stock MMQ (`WTYPE 7`, 74 B/256, same LUT). |
| `GGML_CUDA_MMB_ROUTED_IQ2XXS` | **on** (gfx11) | kill-switch | `=0` returns routed `IQ2_XXS` experts to stock MMQ (`WTYPE 8`, 66 B/256, `iq2xxs_grid[256]` in LDS, exact `d*ls/8` per 32). |

**What it does.**  Extends the gfx11 routed-expert exact INT8-WMMA harness (`mmb_routed_exact_gemm_kernel` /
`mmb_routed_exact_glu_kernel`, `mmb.cu`, block `0016` by last-touch) to the IQ / Q2_0 family the RDNA4
`mmq-moe-kq-f16.cu` `mkqi_*` kernels serve: Qwen4 GSQ-RCO-IQ3_S, NemoChonk GSQ-RCO-IQ3_S and Flash-Next
GSQ-IQ3_XXS routed experts now take the per-32 exact integer-WMMA path on gfx1100 and gfx1151 instead of stock
MMQ.  Each switch is independent; `GGML_CUDA_MMB_ROUTED=0` (or `GGML_CUDA_MMB=0`) still disables the whole
routed path.  `GGML_CUDA_MMB_ROUTED_IQ3XXS=0` is also the IQ3_XXS fused-GLU arm's kill switch (the exact kernel
replaces the old default-off `GGML_CUDA_MMB_IQ3XXS` BF16-tile tuning flag for routed IQ3_XXS GLU).

**Same diff, required pool-LIFO fix.**  `ggml_cuda_mul_mat_id_mmb_glu` now acquires `mmb_q80_i8_activation`
*before* its plain `ggml_cuda_pool_alloc` temporaries (right after `ggml_cuda_mmb_slot_reserve`): on a cache miss
it pushes a long-lived activation block on the pool stack, and acquiring it after `desc_small` tripped the VMM
pool's `OUT OF ORDER` assert on Flash-Next gfx1151 once the routed IQ/2 GLU was reachable (Qwen4 had hidden it
via an earlier cache fill).

**Census (`GGML_CUDA_MMB_LOG=1`, `-lv 4`).**  `MMB_ROUTED_EXACT_CENSUS ... iq3s=(...) iq3xxs=(...) q20=(...)
iq2s=(...) iq2xs=(...) iq2xxs=(...)` prints per-device launch counters at teardown; on Qwen4 GSQ gfx1100 a
prefill reads `iq3s=(gemm_big=360,gemm_small=360,glu_big=260,glu_small=260) iq3xxs=(gemm_big=20,... glu_big=70)`
and on Flash-Next gfx1151 `q20=(gemm_big=90,gemm_small=90) iq3s=(glu_big=39,...) iq2xxs=(glu_big=27,...)`.

**Oracles (r692, trees validated on gfx1100 + gfx1151).**  `test-backend-ops test -o MUL_MAT_ID -p type_a=<t>`
needs `GGML_CUDA_MMB_MIN_T=1` to reach the routed path (its default floor is 512): on both boxes iq3_s 27/27,
iq3_xxs 14/14, q2_0 79/79, iq2_s 14/14, iq2_xs 19/19, iq2_xxs 88/88 (old types still iq4_nl 22/22, iq4_xs
42/42, mxfp4 134/134); greedy text identical on/off (Qwen4 GSQ `97 chars sha=01bd36d716b0`, Flash-Next
`82 chars sha=7a8734a9f1a6`, NemoChonk GSQ `86 chars sha=03538c6bf922`); prefill-logit gate vs all-six-off:
Qwen4 GSQ gfx1100 `--ctx 8192 --chunks 10 --kv q8_0` **-0.000010 / 100.000 %** (base PPL 5.8642) and Flash-Next
gfx1151 (`--extra "-ot per_layer_token_embd.*=CPU"`, pins `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`)
**-0.000000 / 100.000 %** (base PPL 3.5218).  Performance: Qwen4 GSQ gfx1100 prefill pp512 +3.3..+4.8 %,
pp4096 +2.7..+4.3 %, pp16384 +3.5 %, pp32768 +3.2..+3.6 %, tg128 flat; Flash-Next gfx1151 pp4096
**+15.4..+16.3 %** (795/790 -> 918/919 t/s); `llama-batched-bench` Qwen4 S_PP +1.6..+3.9 % with S_TG unchanged.

**r696 k-quant extension (same routed-exact harness, no new env).**  The same gfx11 routed-exact harness now also serves routed `Q4_K` (WTYPE 9), `Q5_K` (10) and `Q6_K` (11) in both the GEMM and fused GLU kernels, matching the dense gfx11 k-quant arithmetic (DS4 `half2(d,sum)` for Q4_K/Q5_K, D4 + per-16 scales for Q6_K).  `GGML_CUDA_MMB_ROUTED=0` disables the whole routed path and `GGML_CUDA_MMB_TYPES=<csv>` excludes types for A/B; the census extends the `MMB_ROUTED_EXACT_CENSUS` line with `q4k=(...) q5k=(...) q6k=(...)` fields.  Validated both boxes: `MUL_MAT_ID` with `GGML_CUDA_MMB_MIN_T=1` q4_K 181/181, q5_K 24/24, q6_K 24/24; `MUL_MAT_FUSION -p type=q4_K` 170/170; Qwen4 UD-Q4_K_S/Q4_K_M greedy text identical on/off (`03b1af935ca0` / `6eb2f35ba14d` gfx1100, `711e2772efd3` gfx1151); prefill-logit exact vs `GGML_CUDA_MMB_ROUTED=0` `-0.000010 / 100.000 %` (Q4_K_S gfx1100, base PPL 5.8109), `-0.000000 / 99.993 %` (Q4_K_M gfx1100) and `0.000000 / 99.995 %` (Q4_K_M gfx1151); numeric row `r696-routed-kquant-gfx11` (`exact`).  Qwen4 gfx1100 Q4_K_S prefill +0.8..+2.4 %, tg128 flat; gfx1151 Q4_K_M pp512 +0.9..+2.8 %, pp2048 +0.5..+0.6 %, pp4096 neutral/-1 %; batched-bench Q4_K_S S_PP +0.5..+3.5 %.

**Residuals.**  `IQ1_M` remains on stock MMQ on both arches; the gfx1100 Flash-Next arm is owed (model > host RAM on `fingon`); gfx1151 routed Q4_K big-tile tuning remains a residual (pp4096 neutral/-1 %).  The 4 KiB/8 KiB IQ2_S / IQ2_XS grid LDS cache is per-workgroup; registered in `scripts/numeric-defaults.tsv` as `r692-routed-iq-gfx11`, `r692-routed-q20-rdna35` and `r696-routed-kquant-gfx11` (`exact`).

---

## 11. Diagnostics and profiling

None of these change the computed result on the default path.

| variable | class | what it does |
|---|---|---|
| `GGML_CUDA_OP_TIMING` | diagnostic | Per-op GPU timing/profiling. |
| `GGML_FORCE_N_RS_SEQ` | **diagnostic** | Forces the target's rollback snapshot depth (`cparams.n_rs_seq`) so a plain `llama-cli` arm can reach the `n_rs_seq > 0` graph the GDN conv store and restore live on — the only way to gate those fusions without a draft model.  The rollback tracker keeps `n_rs_seq + 1` tail tokens inside one ubatch, so the arm needs `--ub >= n_rs_seq + 2`; the context constructor refuses anything narrower with a one-line error. |
| `GGML_CUDA_GCDBG` | diagnostic | CUDA-graph debug. |
| `GGML_STREAMDBG` | diagnostic | Stream debug. |
| `GGML_ALLOCATOR_DEBUG` | diagnostic | Build-flag companion for allocator tracing. |
| `GGML_CUDA_HC_BLK16_DEBUG`, `GGML_CUDA_IDX_RELU_SUM_LOG`, `GGML_CUDA_FUSE_CPY_BATCH_DEBUG`, `GGML_CUDA_CONV_DEBUG`, `LLAMA_HC_CN_DEBUG`, `LLAMA_HC_GATEMIX_DEBUG`, `LLAMA_QSA_SCORE_STRIP_DEBUG`, `GGML_CUDA_QSA_DEBUG` | diagnostic | Feature-specific debug output.  `LLAMA_QSA_SCORE_STRIP_DEBUG=1` prints the per-graph strip census `QSA query strip: n_tps=... n_stream=... strip=... strips=...` (stderr, presence-only) in addition to the single-stream `QSA score bounds:` line, so a multi-stream strip arm can be proved non-vacuous.  `GGML_CUDA_CONV_DEBUG` prints the conv-fold launch census (`GDN_CONV_DIRECT` / `PLE_CONV_DIRECT`) **and, since r402, the compute-time refusal** `GDN_CONV_DECLINE <node> overlaps its input`: the fold declines when its output would share memory with the `x` / state it reads, which is the guard that keeps a broken alloc dep costing a launch instead of a wrong answer (issue #407).  A `GDN_CONV_DECLINE` line in the default configuration is a defect, not a tuning signal. |
| `GGML_CUDA_NORM_ROWS_DEBUG` | **diagnostic** | `1` logs one decision line per narrow-row norm candidate (`fused=1 …` or `declined=<reason> …`, the reason being `gate-out`, `dst-x` or `dst-w`).  `declined=gate-out gated=0` was the GitHub-issue-#285 signature and must not appear; `gate-out gated=1` is the legitimate alias decline.  It is how `scripts/gate-norm-rows-alias.sh` proves both that the fusion is live and that an arm really reached the guard.  INFO, so it needs `-lv 4`. |
| `GGML_CUDA_FUSE_TRACE` | **diagnostic**, presence-only | One line per process per class of fusion decision: `FUSE_TRACE ne2=<n> BLOCK\|allow (<why>)` from the expert cache's band gating of a routed MoE fusion, `FUSE_TRACE ALIAS …` for every fusion-window memory-range decline, and `FUSE_TRACE MUL_Q8_1 DECLINE ne= readers= want=` when the Q8_1 MUL fusion stands down because the MUL has more
readers than the fused chain owns, and since r487 `FUSE_TRACE topk-moe FIRE router=<0|1> experts= n_rows= norm= groups=
used=` when the **fused top-k MoE router launched** (an ACCEPT line: a comparison arm reads the same KLD whether the
fold ran or its matcher silently stopped firing, and `scripts/gate-fusion-alias-copy.sh` now FAILS without this line on
its fused leg and fails if it appears on `GGML_CUDA_DISABLE_TOPK_MOE_FUSION=1`).  It is how
`scripts/gate-fusion-alias-copy.sh` proves both that the leaf-copy check declined something and that the router fold
actually ran.  **WARN**, so `llama-cli` needs `-lv 2` and the trace arm's text must be thrown away. |
| `FA`, `KV`, `RS`, `GDN_DBG_A`, `GDN_DBG_P`, `GDN_DBG_ONES`, `GDN_DBG_DUMP`, `GDN_DBG_SAVE` | **internal probes** | Single/double-letter or `_DBG_` names used by debug dump blocks.  Never set these in production — two of them take a value that selects a dump *mode*. |

---

## 12. Non-ggml environment (HIP/ROCm runtime)

*No kill-switch or diagnostic in this section: its variables are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §12.*

---

## 13. Retired / superseded

*No kill-switch or diagnostic in this section: its variables are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §13.*

---

## 14. Build-time gates (not environment variables)

*No kill-switch or diagnostic in this section: its variables are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §14.*

Two of those gates are **arms of the warp sum reduction** and are worth knowing from this side of the catalogue,
because they exist to bisect a reduction rather than to ship a setting: `-DGGML_HIP_NO_DPP_XOR` (restores
`__shfl_xor`) and `-DGGML_HIP_WARP_REDUCE_UPSTREAM` (upstream's `ec3dac264` ddp/`ds_swizzle` arm, carried unreachable by
default at `A242`; `DECISIONS.md` D107).  Both are compile-time and neither is an end-user option.  A reduction-order
change is **text-blind** — same-seed greedy text cannot see it — so judge such an arm with the prefill KLD point plus an
op-level `test-backend-ops perf` A/B per device count, never with a text hash (`TRAPS.md` T-49's corollary,
`INVARIANTS.md` `r387-wip`).

Three more are **reproducibility escapes** for RDNA3_0 rather than arms: `-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2`,
`-DGGML_HIP_FA_RDNA3_Q256_REG` and `-DGGML_HIP_RDNA3_IQ4NL_SCALAR` restore the arithmetic a gfx1100 build had before
r368 / r372 / r613, for a consumer whose recorded answers predate those releases (GitHub issues #403 and #401;
contributor PR #619).  They are the *inverse* of a kill-switch: the default is the fast, text-moving kernel, and the
escape is the slower, older-rounding one.  All three are build-time, so there is no env var to bisect with and no
census to read — the evidence that an escape arm really ran is its generated text against a build of the release that
had it, plus `test-backend-ops` at the affected op (`MUL_MAT -p type_a=q5_K`, `FLASH_ATTN_EXT -p hsk=256`,
`FLASH_ATTN_EXT -p type_K=iq4_nl`).  Details and the measured cost of each in [`ENVIRONMENT.md`](ENVIRONMENT.md) §14.

---

## 15. llama-server prompt cache (block 12)

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_LAZY_IDLE_SLOTS` | **on** | kill-switch | With a **unified** KV cache and `--cache-idle-slots`, an idle slot keeps its context when a new task starts instead of being saved and cleared.  When the cache runs out of room, `try_clear_idle_slots` saves the least recently used idle slot and only then clears it, and a restore that fails for want of cells moves idle slots out of the way one at a time and retries.  `0` restores the eager save-and-clear on every new task (the only mode in which a slot that is never taken over is published to the cache), and since r380 that eager pass runs **before** the launching slot's restore rather than after the launch, so a restore neither fails for want of an idle slot's cells nor lands above them (a recent, reproduced defect: `patches/README.md` block 12, `GREEDY-PURITY.md` §113).  Without a unified cache the flag only suppresses the per-task RAM copy.  A different cache history places a sequence's KV in other cells, which is the documented `--kv-unified` non-determinism (`GREEDY-PURITY.md` §38). |
| `LLAMA_SERVER_CACHE_REUSE` | **on** | kill-switch | The buffers of restored or evicted prompt-cache states are kept and reused for the next save, so a save does not allocate and zero-fill a multi-gigabyte vector.  A spare is handed out only when it is a **reasonable fit** -- its capacity is at most 2x the state it will hold -- because resizing a `std::vector` down keeps its capacity, and a buffer picked merely for being big enough pinned the multi-GiB memory a long context left behind (issue #482).  Spares count against `--cache-ram` **in the bytes they reserve**, together with the cached states (both are counted by capacity, never by length), the smallest are trimmed first, and a fresh buffer only allocates once the pool has been trimmed to make room for it.  The footprint is printed at `-lv 4`: `cache footprint: X MiB reserved = Y MiB in N state(s) + Z MiB spare in M buffer(s), limit L MiB`, and each entry as `<S> MiB of state, <R> MiB reserved`.  `0` restores a fresh allocation per save (the reporter's workaround for #482: with no pool, `size()` equals the resident bytes).  Gate `scripts/gate-cache-ram.sh`. |
| `LLAMA_SERVER_CACHE_KEEP` | **on** | kill-switch | A restored prompt-cache entry stays in the cache while its slot runs, so a second request on the same conversation that arrives before the first one ends (an agent that forks its history) restores the cached prefix too instead of re-processing the whole prompt.  `load()` gives the slot a `clone()` of the entry and moves it to the back of the list (the last to be evicted, so with a full cache the `update()` after the restore evicts an older conversation rather than the entry that just served it); its state buffers stay in the cache and are counted against `--cache-ram` (up to one extra saved copy per running conversation, so a nearly full cache evicts a little earlier), and the next save of the slot removes it when contained (`alloc()` recycles its buffers).  `0` restores the consume-on-restore behaviour.  The `-lv 4` line names a kept restore (`(entry kept)`); gate `scripts/gate-cache-ram.sh` (`keep` / `keepoff` / `keepfull` arms; `keepfull` is the r665 full-cache regression arm). |
| `LLAMA_SERVER_CACHE_HUGEPAGE` | **on** | kill-switch | A **new** prompt-cache state buffer of 64 MiB or more is reserved, has its aligned part advised `MADV_HUGEPAGE`, and only then is zero-filled, so a multi-GiB slot state faults in 2 MiB pages instead of 4 KiB ones (Linux, `madvise` mode).  A recycled spare keeps the pages it has.  `0` restores 4 KiB pages.  The guard is the OS only, deliberately — a lost `<sys/mman.h>` include once compiled this branch out with no diagnostic. |
| `LLAMA_SERVER_CKPT_REUSE` | **on** | kill-switch | Two things about a **context checkpoint**: the checkpoint the current task restored is not saved again at the position it was just restored from when nothing has been decoded since, and the buffers of erased/superseded/invalidated checkpoints are kept (up to 4) so a save is only the copy.  Cost: up to 4 retained host buffers.  `0` restores the pre-r155 behaviour.  No arithmetic and no KV cell moves, so the text is byte-identical.  Gate `scripts/gate-ckpt-reuse.sh`. |
| `LLAMA_SERVER_SPEC_CKPT_DEVICE` | **on** | kill-switch | Where the target's **speculative checkpoint** lives: the default saves and restores it as device copies into one staging buffer per slot.  Device memory is used only when the target is on exactly one GPU, its state is offloaded, and at the slot's first checkpoint that GPU has the state's size plus 512 MiB free; otherwise (and always under `-sm tensor` or a layer split) it stays in host memory.  Decided once per slot and logged.  Cost: one buffer per slot that takes a checkpoint, not visible to `--fit`.  `0` keeps host memory always.  Gate `scripts/gate-spec-ckpt-device.sh`. |
| `LLAMA_SERVER_PARK_IDLE_SLOTS` | **on** | kill-switch | With a unified cache and lazy idle slots, park each idle slot's cells at the top of the cache when a task starts and move the running slots back to the low cells, so a request that runs alone attends over the same range at the same cell indices as with `LLAMA_SERVER_LAZY_IDLE_SLOTS=0` — which restores the one-at-a-time reproducibility that resident idle slots broke.  A cache that cannot park (not one stream, cells shared with another cache or a draft, a transposed V, a sliding window; `-fa off` is the common case) keeps the lazy behaviour and logs `not supported` once.  On a model whose memory carries a mirroring second cache (the QSA indexer) the park moves **both** or neither.  When exactly one slot is processing after a concurrent request, the same hook also compacts that slot's cells into `[0, n)` in position order (`llama_memory_seq_compact`; logged under `LLAMA_KV_PARK_DEBUG=1`), restoring the low contiguous layout a fresh solo request has from an empty cache (issue #538); a prefix computed during the concurrent batch still carries the placement difference (accepted limitation after TODO #474: the placement effect is inherent to `--kv-unified`; the compaction moves cells, not the KV values, and strict reproducibility requires `--no-kv-unified`).  **Concurrent decoding is still placement-dependent** (`GREEDY-PURITY.md` §38).  Gate `scripts/gate-park-idle-slots.sh` (includes a concurrent pair + solo compaction follow-up). |
| `LLAMA_KV_PARK_DEBUG` | unset / `0` | diagnostic | Logs every park, unpark and compaction move, and why one was refused.  A memory with a mirroring second cache logs one line per cache per move, and a park refused because the two no longer mirror each other says so. |

---

## 16. Backend sampling (`--backend-sampling`, block 12)

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_BACKEND_SAMPLER_RESERVE_ONCE` | **on** | kill-switch | The compute buffers remember what they were reserved with (per sequence, the backend sampler chain's node count) and `set_sampler()` reserves only when a sequence gets a **wider** chain than that, or has no record yet; a chain set again, a narrower one, or a removal asks for none.  The key is the **node count** because a reserve is the only thing that recomputes `graph_max_nodes()` (node capacity, scheduler arrays, the compute-metadata arena), while the allocator's growth covers buffer sizes only.  `0` restores the pre-r169 behaviour (a reserve on every set and every removal).  No arithmetic changes.  Only reaches a context that sets a backend sampler. |

---

## 17. The streamed KV (block 14): the resident window, the attendance pool, the MTP draft window

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §17.*

### 17.0 The resident window (`--kv-window`, `LLAMA_KV_RESIDENT_CELLS` = deprecated alias)

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_KV_REGION` | **on** (**kill switch**) | kill-switch | Whether the region provider may be used at all.  It is only ever taken when a window is asked for, so this is for A/B and bisection. |
| `LLAMA_KV_REGION_QUARANTINE` | **on** (A/B switch: `0` = the bug) | kill-switch | Holds the physical a `cuMemUnmap` just released across the `cuMemCreate`/`cuMemMap` that follows.  **Without it a spilled KV is silently wrong** (the driver zeroes a neighbouring live host mapping).  `0` exists only to reproduce the hazard — never ship it. |
| `LLAMA_KV_REGION_DEBUG` | unset (presence) | **diagnostic** | Per-growth lines with the window's state, a byte-exhaustive restore verify, a stage-out cross-check and a fingerprint of every host mapping, plus the windowed-KV slide-credit lines (`slide credit taken/spent/freed`, r707).  **10–40× slower on a spilling arm — never quote a timing from it.** |
| `LLAMA_KV_REGION_TRACE` | unset (presence) | **diagnostic** | Every address-level map/unmap/memset/ensure, one line per 4 MiB unit.  For sizing, not a hot loop. |
| `LLAMA_KV_REGION_CANARY` | unset (presence) | **diagnostic** | With `DEBUG`: writes a 0xAB pattern into a mapping right after its flip, so a later change proves something *wrote* there. |
| `LLAMA_KV_REGION_DUMP` | unset (path) | **diagnostic** | At region free, writes the whole mapped extent to this file and prints the maps/mapped/host totals.  `= /dev/null` is the cheap **spill proof** (`KVREGION_FREE … host=` > 0). |
| `GGML_CUDA_VMM_REGION_SELFTEST` | unset (presence) | **diagnostic** | Runs the provider's selftest at backend init (prefix/span growth, a HOST-backed span, aligned window flips, the host-mapping hazard, the watermark contract).  The verdict is an **ERROR** on FAIL and a **WARN** on PASS.  Must print PASS, and must print FAIL with `LLAMA_KV_REGION_QUARANTINE=0` — `scripts/gate-kv-residency.sh` runs both arms itself. |
| `LLAMA_KV_REGION_SPILL_SKIP` | unset (**diagnostic only**) | **diagnostic** | Comma-separated tensor indices of a windowed buffer that stay fully resident.  A bisect tool, not shipped behaviour. |
| `LLAMA_KV_STAGE` | **on** (**kill switch**: `0` = today's in-place read) | kill-switch | Whether the spilled prefix may be staged at all.  `0` restores the pre-stage path byte for byte and is the A/B every stage claim is measured against; it is also the arm to use when the host link is so slow that the fill cannot hide.  The stage is declined by construction on a row (`-sm tensor`) split — see `ENVIRONMENT.md` §17.0. |
| `LLAMA_KV_STAGE_HSA` | **on** (kill switch: `0` = the HIP `copy_stream()` fill) | kill-switch | The stage fill's transport on **Linux HIP** (r587): default direct ROCr/HSA SDMA async copies (`hsa_amd_memory_async_copy_on_engine`, one batched signal per slot's K+V, the consumer host-waits the signal) instead of `cudaMemcpyAsync` on the HIP copy stream.  `0` restores the pre-r587 HIP copy-stream fill byte-for-byte; if the HSA agents/engine cannot be resolved the stage logs one WARN and takes the HIP path anyway (non-HIP and non-Linux builds always use the HIP path).  Not a tuning knob: the fill is link-bound and this is the transport that hides it. |
| `LLAMA_KV_STAGE_MLOCK` | **on** (A/B: `0`) | A/B switch | `mlock()`s the stage's mirror.  `hipHostRegister` is **not** a pin on ROCm (rocm-systems #14771): the range stays a GUP/userptr BO that a reclaim path can evict mid-fill, so the pin it appears to take is taken explicitly.  `0` leaves the mirror a reclaimable registered range (one WARN if the lock itself fails).  **Linux only**: there the mirror is an anonymous `mmap`; off Linux both allocation arms are the driver's `cudaMallocHost` pool, which is pinned and device-mapped already, so neither the lock nor the registration runs (GitHub issue #426). |
| `LLAMA_KV_STAGE_DEBUG` | unset = off | **diagnostic** | The per-slide line, the per-device fill-rate samples and the wait-exposure events, plus the teardown census (`REGISTRY`, `MIRROR`, `RING … staged N of M, fills, waits, declines, bad`).  A rate arm takes **no** `-lv`; a census arm takes `-lv 4`. |
| `LLAMA_KV_STAGE_VERIFY` | unset = off | **diagnostic** | The oracle: every staged row is re-read from the region and compared byte for byte, counted as `bad` at teardown (expected 0).  It costs a second pass — never time this arm. |
| `LLAMA_KV_STAGE_MIRROR_FAULT` | unset = off | **test hook** | Refuses every mirror fill, so a refused fill must DECLINE the stage (one WARN, the in-place path, text unchanged) instead of serving a hole. |
| `LLAMA_KV_STAGE_ALIAS` | unset = off (A/B) | A/B switch | Fill from `hipHostRegister`'s **device alias** instead of the host pointer.  The alias is an aperture read the runtime routes; the host pointer is the pinned-host fast path §1.2 measured.  A/B only — it never changes an answer, and it measured no faster. |
| `LLAMA_KV_STAGE_HOSTALLOC` | unset = off (A/B) | A/B switch | Allocate the mirror from the **driver's** host pool (`hipHostMalloc`) instead of anon `mmap`+THP+`hipHostRegister`.  Tells the two pin shapes apart in a load-mode A/B (a userptr BO's cost follows the process's other host pages; a driver-pool allocation cannot). |
| `LLAMA_KV_STAGE_POISON` | unset = off | **test hook** | Overwrites each slot after its fill.  If the text does not change, the kernel is reading the region and the stage is decorative — the only honest way to prove the stage is consumed (a byte copy makes a wrong address correct-looking). |
| `LLAMA_KV_STAGE_NO_SERVE` | unset = off | **test hook** | Keeps the fills running but never serves a slot.  Separates "the fills happened" from "the kernel read the staged rows": with `_POISON` it is how the stage's consumption was established. |
| `GGML_CUDA_FA_STAGE_PROBE` | unset = off | **diagnostic** | The launcher's engagement probe: one line per distinct `(n_q, n_kv, sparse, native, need_f16, stage_ok)` shape, and the declare/`begin` refusal reason (`ggml_cuda_kv_stage_why`).  Use it to explain a launch that does not engage; it changes no decision. |
| `LLAMA_LOAD_ANON_MLOCK` | **retired (ignored)** | — | **Retired r715** (`archive/work/host-memory-unification/`): the loader's non-mmap staging is always the unified DEVICE scope (owned, page-aligned, THP, `mlock`, HostRegister), and the async-upload ring is kept; the windowed-run implication in `common/common.cpp` was removed.  Setting it has no effect.  Use `GGML_HOST_ALLOC_DRIVER=1` (§87) to force the driver pool for an A/B. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §17.0.*

### 17.1 The attendance pool (`--kv-attendance-pool`, alias `--kv-region-pool`; **default off**)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_POOL_TRACE` | unset (presence) | **diagnostic** | **Diagnostic (POSIX only).**  Records a backtrace for every live device-pool block and prints the stacks when the pool's LIFO invariant is violated.  A triage switch, never a run mode. |
| `GGML_CUDA_POOL_STACK_CENSUS` | unset = off | **diagnostic** | **Diagnostic.**  Once per graph per device, prints what the device pool stack still holds (`POOL_STACK_CENSUS … live= dead= bytes= \| hc= made= mmb= bf16=`).  The per-kind counts are live entries, `dead` is the killed-but-blocked pile, and `made` proves the matcher produced copies so `hc=0` is not vacuous.  WARN, so a `llama-cli` census arm needs `-lv 2`.  Gate `scripts/gate-hc-base-copy.sh`. |
| `LLAMA_KV_POOL_VERIFY` | unset (presence) | **diagnostic** | The oracle: every page selected by a decode step is compared byte-for-byte with the mirror at read time and a mismatch is counted (`bad` at teardown).  Expected 0.  Costs a second pass, so never time this arm. |
| `LLAMA_KV_POOL_DROP` | **on** (**kill switch**: `0` = the pre-r363 behaviour) | kill-switch | Whether a batch that WRITES the KV mirror **without resolving through the pool** (a prefill chunk, the QSA dense/shortcut arm) unmaps the pool pages it wrote (`ggml_kv_pool_drop`).  With it those pages kept the PREVIOUS request's bytes, so a second request over a shared prefix read stale K/V — `LLAMA_KV_POOL_VERIFY=1` counted ~225 M mismatching words and the answer agreed with them.  `0` reproduces that for an A/B; it is what `scripts/gate-kv-residency.sh`'s non-vacuity arm runs.  Nothing is built without `--kv-attendance-pool`. |
| `LLAMA_KV_POOL_STATS` | unset (**a path**) | **diagnostic** | At every cache teardown, appends one line (pages × cells, layers, counter blocks, claims, misses, ids, hit %, dirty re-fills, resolves, `bad`) to this file.  The counters are summed over the per-device blocks.  A path rather than a flag because a stderr line would land between the generated text and the perf line. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §17.1.*

### 17.2 The MTP draft window (`--spec-draft-kv-window`, **default `0`**; `auto` = cap or nothing)

*No kill-switch or diagnostic in this section: its variables are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §17.2.*

---

## 18. Optional artifacts (`optional/`) — **empty at r535**

*No artifact is currently in `optional/`; the two-lane prefill that used to be here is block `0019` (§61).*

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §18.*

---

## 19. Host-read transport (block 12) — which transport serves a per-expert host read

**Unified PLE manager (block `0012`, r581; amended r639, issue #650):** `--load-mode` is the sole transport authority — `dio` = unbuffered for bulk load and for a BOUNDED row pool (`--lazy-size N > 0`); an unbounded manager (default) uses buffered page-cache reads even under `dio`; every other mode = buffered page-cache reads, unbounded mapped = the model mapping.  There is no adaptive `map -> file -> dio` ladder in the manager; the ladder and its rows below are the host-expert pool's.

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_HOST_POOL_FILL_SRC` / `_DEMAND_SRC` | unset | **diagnostic** | `file` moves only the pool fill / only the bounce read.  The shipping control is `--load-mode`. |
| `MOE_HOST_POOL_TR_START` | unset | **diagnostic** | Start on a named arm (`map`/`file`/`dio`) while still monitoring — **the only way to pin a rung**, since the transport variable was removed. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §19.*

---

## 20. The UMA GTT expert store (block 15) — an APU's MoE expert set in one registered region

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_EXPERT_GTT` | `1` | **kill-switch** | `0` = no GTT store at all: the previous behaviour and log, byte for byte.  It removes every brake the STORE adds, not only its open: the sizing, the lock policy (`RLIMIT_MEMLOCK`) and the arena are all skipped, so it cannot be reached by a refusal that fires before the store is opened (r434, issue #435).  The one check it does not remove is the over-commit refusal for a model whose RESIDENT weights do not fit RAM and that has nowhere to stream from, which then names this switch as the reason. |
| `MOE_EXPERT_GTT_RO` | `1` | **kill-switch** | `0` registers the region writable instead of `ReadOnly` (a large measured loss). |
| `MOE_EXPERT_GTT_MLOCK` | `1` | **kill-switch** | `0` = do not `mlock`.  A registered-only region is RECLAIMABLE: under pressure the kernel splits its huge pages and swaps parts out, and the next GPU read stalls badly while the driver faults them back.  Diagnostic/bisection only. |
| `MOE_EXPERT_GTT_PREFILL` | `1` | **kill-switch** | `0` = the per-expert used-expert copy for the prefill band instead of the streaming read. |
| `MOE_EXPERT_GTT_FILL_DIRECT` | `1` | **kill-switch** | `0` = the buffered fill goes through the per-table bounce ring instead of straight into the arena slot. |
| `MOE_EXPERT_GTT_PREFILL_VERIFY` | unset | **diagnostic** | Byte-compares every coalesced span against the pageable model mapping and logs the first mismatch (a shard-relative offset or an `O_DIRECT` slip shows up here and nowhere else). |
| `MOE_EXPERT_GTT_PREFILL_FAULT` | unset | **diagnostic** | Makes every span read fail, so every window takes the per-expert source (the gate's fault arm). |
| `MOE_EXPERT_GTT_PREFILL_DEBUG` | unset | **diagnostic** | One line per (table, ubatch): used / resident / read / arena / fallback. |
| `MOE_EXPERT_GTT_DEV_POOL` | unset = **the backend answers** | **A/B arm** | Forces the answer to *does a weight placed on this device come out of a pool of its own?*  `1` = yes (the Windows/WDDM shape: a dedicated frame-buffer segment the CPU cannot allocate from), `0` = no (the Linux-APU shape: a device allocation IS system RAM, GTT pages).  The answer decides which pool the fit arithmetic charges each resident weight to (`plan_gtt_expert_store`, issue #439): the device-placed weights go against the device pool's free memory, and the host-placed weights plus whatever does not fit the device pool go against 90 % of `MemAvailable`.  It exists because the WDDM answer cannot be reached on a UMA box: forcing `1` reproduces the reporter's ceiling arm anywhere, and forcing `0` reproduces the pre-#439 arithmetic on a box that has a separate pool.  The automatic answer is the backend's (`ggml_backend_dev_mem_pool_separate`, block `0001`): true for a discrete card's VRAM and for an integrated device on Windows, false for an integrated device on Linux.  `scripts/gate-uma-experts.sh`'s `devpool*` arms are the four faces (load / still-refuse / still-refuse-under-1-GiB / kill-switch). |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §20.*

**What the fit arithmetic charges to which pool (issue #439).**  A weight does not always cost system RAM: on an
integrated GPU under Windows/WDDM the frame buffer is a dedicated segment carved out at boot, so `MemAvailable`
excludes it and the CPU cannot allocate from it (the reporter's box: 32 GiB carved out, `MemAvailable` 10 737 MiB,
adapter 44 920 MiB, a 33 984 MiB model refused as unfittable).  So the plan charges the **device-placed** weights to
the device pool's free memory (`cudaMemGetInfo`, which on Windows is the local segments' free) and the **host-placed**
weights plus the device pool's overflow to the host ceiling.  On a Linux APU the backend answers that a device
allocation IS system RAM, the device pool is 0 and the arithmetic is the pre-#439 one, digit for digit.  A separate
pool also **declines the store itself**: the resident tier buys nothing there (a device buffer IS that pool) and the
ARENA needs one registered host region that host and device both address, which the platform does not have.  The
over-commit refusal is NOT weakened: what the device pool cannot hold spills into RAM and is charged there, so a model
that really cannot run is still refused (2026-10-19: 121 GiB resident + 13 GiB swap on a 123 GiB box).

---

## 21. Sequence parallelism (block 12) — the qwen4exp hyper-connection chain, token-split

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SEQPAR` | `1` (Linux / non-Windows); **`0` on Windows (`_WIN32`)** | **kill-switch / platform default** | `0` = the unsplit graph, exactly as before.  On Windows WDDM the default is already the unsplit graph -- there every token-axis gather is a host-staged peer copy -- so on that platform the variable's useful direction is inverted: `LLAMA_SEQPAR=1` FORCES the split on.  Everywhere else `1` is the shipped default and the split is a measured win (`ENVIRONMENT.md` §21, `INVARIANTS.md` r482). |
| `LLAMA_SEQPAR_GATHER_BF16` | `0` | **A/B (opt-in lossy)** | `1` = the lossy bf16 wire for the per-layer `hc_mixed` gathers (rounds the activation to bf16; it rounds exactly as its own round-only control `GGML_SEQPAR_GATHER_BF16=1 GGML_SEQPAR_GATHER_ROUND=1`, reading 0.012732 / 96.461 % vs OFF at the gate point — over the 0.005 / 98.0 % limits; ~4 % faster because the wire carries half the bytes).  The default `0` is the exact F32 wire, bit-identical to `LLAMA_SEQPAR=0` across the A5 matrix (r569). |
| `GGML_SEQPAR_CE_GATHER` | `1` | **test only** | `0` = the gathers take the Meta backend's generic copies instead of the copy-engine path. |
| `GGML_SEQPAR_GATHER_ROUND` | `0` | **test only** | `1` (with `LLAMA_SEQPAR_GATHER_BF16=1`; inert alone because the default graph wire is F32) = F32 wire, then round in place: the round-only control for the opt-in bf16 wire. |
| `GGML_SEQPAR_GATHER_CHUNK` | `0` | **test only** | Cap the gather chunk in elements, to exercise the multi-chunk path. |
| `GGML_SEQPAR_GATHER_DIRECT` | `1` | **kill-switch** | `0` = the buffered scratch gather (receive region + local scratch->dst copy).  Default `1` is the exact 2-rank F32 direct-write gather (r691): each rank writes its slice into its own and the peer's destination slice on the compute streams, bit-identical to `LLAMA_SEQPAR=0`.  Only the 2-rank F32 arm is taken — 3+ ranks and the opt-in BF16 wire keep the buffered path (the 3-rank direct trial regressed ~12 % and faulted SDMA in testing). |
| `GGML_SEQPAR_GATHER_FULL_SCRATCH` | `1` | **kill-switch** | `0` = keep the old 24 MiB gather-scratch cap.  Default `1` grows the receive region to the whole slice when `(n-1) * slice * 4 <= 64 MiB` (3 devices at ub4096: 24 -> 28 MiB), so the 3+-rank F32 gather runs one round instead of two; a refused grow (budget/allocation) falls back to the chunked path instead of declining the gather.  Since r698 the growth is `n > 2` only: the 2-rank F32 gather is the direct-write path (`GGML_SEQPAR_GATHER_DIRECT`) and reads no receive scratch, so it keeps the 24 MiB base cap (no 3 x 64 MiB retired buffers per device). |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §21.*

---

## 22. Server prompt admission (block 16) — the fair share, the skew, the interactive batch size, the duty cycle

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_PREFILL_FAIR` | **on** | **kill-switch** | The max-min fair share: water-filling over the slots that still have prompt tokens, where each pass divides the PASS's budget (not what its earlier slots left) across the slots still in it — r373, so two prompting slots get 1024/1024 of a 2048 window and not 1365/682 — so every active prompt is admitted to every step and a slot that needs less returns the difference to the pool.  `0` restores the slot-order fill exactly (a slot adds up to the whole window, so the lowest slot wins it). |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §22.*

---

## 23. The two-arm server (block 17 until r352) — **beta only, absent from a default build**

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_KV_ALLOC_SHARED` | **`1` (on)** | **A/B kill switch** | The co-owner pair's ONE allocation owner: per-ubatch reserve/publish/release plus a sync at a request boundary.  `0` restores the legacy path, where two allocating arms can be handed the same cells between `find_slot()` and `apply_ubatch()` and a sequence's cells scatter over a warm run.  A **correctness** fix, on wherever a co-owner is attached; inert with no co-owner. |
| `LLAMA_RS_FORCE_SERIALISED` | unset | **diagnostic / A/B** | Take the serialised recurrent-state move through the host even where the batched device-to-device copy is available — the control arm for the handover.  Text is identical either way (it is a transport), so it measures cost, not correctness. |
| `LLAMA_RS_VERIFY_TAKE` | unset | **diagnostic** | After a handover, re-reads the taken rows and compares them against the source, printing a per-tensor verdict.  It instruments whichever arm performs the take; the source's state is captured before it because the take releases the source's rows.  Costs two full state round trips — a bring-up tool. |
| `LLAMA_RS_VERIFY_TAKE_DUMP` | unset | **diagnostic** | A **file path**: with `LLAMA_RS_VERIFY_TAKE=1`, appends every verified take's destination blob, which makes "the device copy is the same move as the serialised one" a `cmp(1)` across two runs rather than a claim. |
| `GGML_META_DEBUG_CPY` | unset | **diagnostic** | Prints the Meta buffer's per-child copy plan (device copy or host-staged, the bytes, the chunk count), the root's split state and, when a copy was staged, why the planner could not express it per child. |
| `GGML_META_DEBUG_SET`, `LLAMA_RS_DEBUG_TAKE`, `LLAMA_RS_DEBUG_CELLS`, `LLAMA_KV_DEBUG_CELLS` | unset | **diagnostic** | Name the tensor and slot a meta `set_tensor` reaches; print the tensors a take copies; census a sequence's recurrent cell metadata before and after a handover; census the cells an ubatch was given (the co-owner pair's cursor). |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §23.*

---

## 24. The two-arm server, v2 design (`wip/prefill-decode-arms-v2/`) — **wip: not shipped, not in any block**

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_RS_DEBUG_PLACEMENT` | unset | **diagnostic** | Presence-gated.  One line per `apply()` **per context** with the recurrent batch placement the graph will read, which is what makes the two-context claim checkable at run time: the lines must show **different** placements at the same instant. |
| `GGML_CUDA_CAPTURE_BLAS_BARRIER` | **`1` (on)** | **kill switch** | A capture/hipBLASLt barrier inside ggml-cuda: a graph capture holds one process-wide `shared_mutex` exclusively, every library GEMM holds it shared (two arms still overlap), and handle **creation** — the call that actually trips the abort on a tensor-split pair — holds it exclusively.  `0` restores the pre-barrier behaviour, where such a pair arm needs `GGML_CUDA_GRAPH_MAX_TOKENS=0` or `ROCBLAS_USE_HIPBLASLT=0`.  Inert with one context. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §24.*

---

## 25. TQ1_0 / TQ2_0 (ternary) weights on the GPU (block `0009`)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_TQ` | **`1` (on)** | **kill switch** | `0` refuses `TQ1_0`/`TQ2_0` again in `supports_op`, so the weights stay in host memory and the CPU backend runs them — the pre-r356 behaviour, and the arm any "what it used to be" A/B must use.  The exit census then reports all five counters 0, because a kill switch that leaves the path live is not a switch. |
| `GGML_CUDA_TQ_FUSE` | **`1` (on)** | **kill switch** | `0` takes the two decode fusions **and** the decode-width `graph_optimize` reorder away: Q/K/V stop sharing one launch, gate+up+SWIGLU and matmul+residual-ADD go back to separate ops.  Every fused result is bit-identical to the separate ops, so this moves no text. |
| `GGML_CUDA_TQ_CENSUS` | `0` (off) | **diagnostic** | Prints one WARN per device when the context is freed: `TQ_CENSUS dev=<d> mul_mat small= mma= get_rows= vec= vec_fused=` — the small-batch kernel, the RDNA4 int8-WMMA kernel, `GET_ROWS`, decode launches, and the extra nodes those took.  Host-side counts, so a replayed graph adds nothing; `mma=0` on a non-RDNA4 device is by construction. |

---

## 26. The server's tool-text protection (block `0016`, the r499 redesign of #382; r357)

A tool result, a tool call's arguments, an assistant's own text -- and user or system text -- are DATA.  The server
renders the chat template and tokenizes the result with `parse_special`, so a `"<|im_end|>"` in that data would become
the real token and forge a turn.  The chat renderer already marks every span of the prompt that came from the request
(`common_chat_prompt_part::is_input`), and since r499 the server hands those byte spans to the tokenizer
(`llama_tokenize_text_spans`), which matches **no** special token inside them -- not a CONTROL one and not a
USER_DEFINED one.  r357 did the same job with two noncharacter marks and a hand-rolled piecewise re-tokenization; that
machinery is gone, and so is the second template render it needed.  Both variables below are read once, on first use,
and both are diagnostics: the feature itself is on with nothing set.  Contract: `patches/README.md` (block `0016`,
r499) and `INVARIANTS.md` r499.  Gate: `scripts/gate-tool-text.sh` (gate 43).

Two paths cannot use the spans and fall back to breaking each protected string with a space after its first character
(`<|im_end|>` -> `< |im_end|>`): a request that **carries media** (the prompt stays a string for mtmd, which tokenizes
it itself) and a route that renders its own prompt (the legacy template route, `--jinja` off).  The fallback is keyed
on the request, never on the server having an mmproj.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_TOOL_TEXT` | **`1` (on)** | **kill switch** | `0` restores the previous behaviour exactly: the prompt is the flattened template output tokenized with `parse_special`, i.e. byte-identical to the r356 build's.  The census still counts, so the OFF arm reports `mode=off` with the forged strings as real tokens — that is the arm any A/B must use. |
| `LLAMA_SERVER_TOOL_TEXT_CENSUS` | `0` (off) | **diagnostic** | One INFO line per chat request: `tool_text: mode=none\|parts\|off\|space[(...)] strings= tool_results= tool_args= replies= inputs= prompt_tokens= special_tokens=`.  `mode=none` = nothing to protect, `parts` = the input-part spans ran, `off` = the kill switch, `space[(reason)]` = the fallback (a request that carries media, no input part to mark, or a tokenization that did not reproduce the prompt).  `special_tokens` is the prompt's count of CONTROL/UNKNOWN/USER_DEFINED tokens: with the protection on it must equal the same conversation's count without the forged text, and with it off it is higher — that is the mechanism check in the gate; `prompt_tokens` must equal the server's own `usage.prompt_tokens` for the request, which is how a path that re-tokenizes the prompt instead of using the array (the mtmd branch, r499) is caught. |
| `--special` | off | **option** | Unchanged as an option, but its r357 interaction went away: an assistant's control-token string is now kept as text whatever `--special` says (it always was *characters* in the request body).  A client that echoes a generated `<\|im_end\|>` back inside assistant `content` gets the same characters and slightly different token ids — the prompt cache no longer matches that tail.  Assistant text is still covered for CONTROL strings when the fallback runs, since a USER_DEFINED one there can be a token the model really generated. |

## 27. The exact top-k fast path and its penalty arm (block 12, r361)

The S2 fast path hands the chain only the k tokens top-k will keep instead of the whole vocabulary
(`common_sampler_fast_topk_k()`, `common/sampling.cpp`).  Since r361 it also reproduces a **penalties** sampler
exactly, instead of standing down for one: the affected set is the logit-bias set plus the penalty's last-n window
(at most 256 distinct tokens), each affected token's adjusted logit is recomputed from its raw value with the
sampler's own arithmetic, in the chain's order, and the k tokens handed to the chain still carry their raw logits
so the chain re-applies the bias and the penalty itself.  All three variables are read once, on first use; the
delivery runs with none of them set.  Contract: `patches/README.md` (block 12, r361) and `INVARIANTS.md` r361.
Gate: `scripts/gate-fast-topk-penalties.sh`.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_LF_FAST_TOPK` | **`1` (on)** | **kill switch** | `0` takes the fast path away entirely, so every sample builds the full-vocabulary candidate array — the pre-#80 behaviour, and the arm any "what it used to be" comparison must use.  It is also this gate's oracle: with a penalty set, `0` IS the pre-fix arm (the r360 build stood down for a penalty), so the fast arm's text must match it byte for byte. |
| `GGML_LF_FAST_TOPK_CENSUS` | `0` (off) | **diagnostic** | One INFO line when the sampler is freed: `fast = <n>, full = <n>, fast with a penalty window = <n>, affected tokens max = <n>, self-check mismatches = <n>`.  This is what makes a text arm non-vacuous: identical text proves nothing if both arms fell back, so the gate requires `fast > 0`, the same count carrying a non-empty window, and `full = 0`.  It also reports the >256-token window fallback, which is the one configuration where a penalty DOES still cost decode. |
| `GGML_LF_FAST_TOPK_SELFCHECK` | `0` (off) | **diagnostic** | `1` scores the whole vocabulary the way the chain would, on every sample, and logs an error naming the rank, both token ids and both adjusted logits when the fast path's k disagree with it.  `2` is its CONTROL arm: it keeps the check and swaps the fast path's two best-ranked tokens, so the oracle must fire and the text must move — which is what makes "the text is identical" a sensitive claim rather than an inert one.  The check shares the fast path's value function, so the independent arithmetic oracle is the full-path text arm; the self-check localises a broken candidate set (the raw-top extension, the strictness rule) to a rank and a sample. |

---

## 28. Residency by layer, and the slab ring hole (block 10, r362)

Two things a host-expert run needs to say out loud, both from GitHub issue #368.  The first is a diagnostic: the
residency map is the one reading that tells two runs of the same config apart, because the exit census's `h`,
`evictions` and `fills` are *totals* and two runs whose totals agree can still hold different layers.  The second
is not a variable at all on the default path; it is recorded here because it is the arm any "is the ring hole
worth its arena" comparison must use.

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_EXPERT_CACHE_TABLES` | `0` (off) | **diagnostic, report-only** | At exit, one INFO line with the per-layer residency map (`L12 261/512`, `I` appended when a table of that layer is on the identity fast path) and one with this run's per-layer **slab-reclaim stand-downs** and **re-arms** (`L30x3 L31x3`).  The eviction and re-arm messages carry counts and bytes only, so a report that says "the same eviction sizes" can still hide a different *set*: read this first when comparing two runs of a host-expert shape, and change nothing until the two maps agree or the difference is explained.  Nothing is printed when the cache is off.  **It is a REPORT and nothing else: `1` (or any nonzero) turns the print on and takes no other value, it does not limit how many tables the cache may hold, and it changes no sizing, placement or transport decision.**  The name reads like a table-count limit and has been misread as one; the census line says `report-only` for that reason (r375). |
| `GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS` | `2` | tuning (pre-existing, renamed) | The cushion above the decode/verify band, in compute chunks.  **The variable that used to sit here, `GGML_CUDA_SLAB_RING_MIB`, is RETIRED (r369)**: the transport region is derived — one transport buffer × the pipeline depth (§31, [`ENVIRONMENT.md`](ENVIRONMENT.md) §31) — so no MiB knob can shrink it below what a buffer needs, and a leftover export is ignored.  The r362 record below still explains *why* the region reserves nothing for a pool-backed tier, which is unchanged.  Measured then on the shape of issue #368: hole 6656 MiB -> work boundary 3264 -> 11776 MiB -> 8500 MiB / 51 tables stood down at every prefill, L1 prefill 1895 t/s / decode 34.18; without the hole, boundary 3328 MiB, no stand-down, 1958 / 34.94 (+3.4 % / +2.2 %) and the L2 revisit 728 -> 902 t/s.  Since r366 a no-ring slab also arms the WIDE band from the prefill pass itself, so declining the region no longer moves the prefill transients outside the slab (`INVARIANTS.md` r366). |

## 29. The server's KV admission: the kill switch (block 16, r365)

A refusal is a **scheduling** decision, so it is visible: the refusal is one INFO line with the cells it charged
(`KV admission: task 2 needs 4884 cells, 1 running slot(s) hold 4887 of 8192; deferred until a slot is released`),
the deferred request shows up in `/metrics`'s `n_tasks_deferred` (it is the same counter the stock "no slot is
available" deferral uses — one deferral path, one counter), and the startup line states the configuration.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_KV_ADMIT` | unset (**on**) | **kill switch** | `0` restores the pre-r365 server exactly: every request that finds a free slot is launched, whether or not its prompt fits beside the slots that are running, and two prompts whose sum exceeds the context answer HTTP 500 once the cache is full (the retry loop can only clear **idle** slots, so it halves `n_batch` to 1 and fails a running slot mid-generation).  Set it to bisect this class, or to run a server whose clients are expected to fit their own prompts.  Without a unified KV cache the whole path is inert (`--no-kv-unified`, or `-np N` with `N > 1`, which does not unify unless asked), because a per-slot cache cannot have slots take each other's cells. |
| `LLAMA_SERVER_KV_ADMIT_RESERVE` | see [`ENVIRONMENT.md`](ENVIRONMENT.md) §29 | tuning | `0` makes admission depend on the prompts alone (a small value admits more concurrency and protects less). |
| `LLAMA_SERVER_KV_FULL_STOP` | unset (**on**) | **kill switch** | The last resort *after* admission (r377, contributor PR #372): before each step the generating slots' next tokens (1, plus the draft for a speculating slot) must fit the free cells — idle slots are saved and cleared first, and if that is not enough the generating slot that has generated the most ends with `truncated: true` and `stop_type: "limit"` (`finish_reason: "length"`; in a stream, every delta has already been sent), and the step's prompt tokens are capped to the cells left, so the batch fits and is never split.  `0` restores the r376 behaviour exactly: the cache fills, the decode retry can only clear **idle** slots, and it halves `n_batch` until a running request answers HTTP 500 "Context size has been exceeded." — or, with a speculator, "speculative batch index N is not inside the current sub-batch".  Inert without a unified KV cache, and also inert while the cache has room.  **It is not gated by `LLAMA_SERVER_KV_ADMIT`**: it is useful precisely with admission off, and then (two prompts whose sum exceeds the context) the reply that loses is the one that started last. |

The startup line `KV full stop: on, a reply that no longer fits the cache ends with a length stop` states the arm
(absent with the kill switch or without a unified cache); each cut is one WARN with the numbers (`KV cache full
(16384 of 16384 cells held, 2 needed this step): ending the reply with a length stop after 2962 generated tokens`).

Accepted limitations (recorded, not bugs): a request with `n > 1` completions (a parent task) and a request whose
prompt alone exceeds the context are **not** checked by admission — and the full stop is skipped while an `n > 1`
parent or child is processing (they share prefix cells through `seq_cp`), so such a request still falls back to the
HTTP 500; at a small context the reserve makes concurrent prompts take turns rather than overfill the cache; and,
with `LLAMA_SERVER_KV_ADMIT=0`, a pair of prompts that together exceed the context now answers one truncated reply
plus one complete reply instead of two 500s — the truncated one can be very short (measured: 17 tokens) because the
prompt that keeps prefilling holds the cells.

Gate: `scripts/gate-kv-admit.sh` (`MANIFESTS.md` gate 46) — its `--self-test` runs every arm with
`LLAMA_SERVER_KV_ADMIT=0` **and** `LLAMA_SERVER_KV_FULL_STOP=0` and requires the gate to fail.

---

## 30. RDNA3's Q6_K prefill band: MMQ below the MMB floor (block 07, r368)

`GGML_CUDA_Q6K_MMQ` is an **opt-in enable**, not a kill switch: there is no default-on behaviour here to turn
off, so the variable and its measurements are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §30.  The diagnostic that
makes the change observable is the existing `GGML_CUDA_GCDBG=1` (`ENVIRONMENT.md` §11): its `CUDAGC_MATMUL`
line counts the `cublas` and `mmq` branches per process, so the switch's non-vacuity is `cublas` going to 0
and `mmq` gaining those launches at `-ub 256`.

---

## 31. The staging pipeline and the transport region (blocks 09/10, r369)

Everything here exists to answer "did the transport actually run, and which form did it take?" — a staging arm
that silently declined reads the same text as one that ran, so the census is the evidence.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_SCHED_PIPELINE` | unset = on | **kill switch** | `0` = no pipeline at all: every host weight goes back to the serial whole-table upload (the 47 t/s / 12.3 s field path).  Use it to isolate the transport from a prefill change, never as a tuning choice. |
| `GGML_SCHED_PIPE_WDDM_CAP` | unset = **on** | **kill switch** | `0` restores the pre-patch non-slab pipeline depth rule: a live `0` free-VRAM reading (`fr == 0 && tot > 0`) is again treated as unknown and returns depth `3`, the scheduler's live-headroom cap is off, and the growth-while-held re-cap is off.  Default on caps the non-slab (Windows WDDM, `GGML_CUDA_SLAB=0`, a dense/declined slab) staging depth against live free VRAM minus the optional-allocation floor (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, default 768 MiB, auto-raised by `GGML_CUDA_LOW_FREE_MIB + 256` / `GGML_CUDA_MIN_FREE_MIB`), degrading cleanly to depth **0** (serial/gather) when headroom cannot fit one buffer and re-enabling when headroom returns; a held ring whose `pipe_size` grows is re-capped and dropped slots released.  Slab-active devices return before any memory query (bit-identical). |
| `GGML_SCHED_PIPELINE_BUFS` | unset = the residency rule | tuning override | 0–3 (0 = GATHER, a real answer: no region is carved and the selector keeps the gather); `GGML_SCHED_STAGE_SLOTS` is the alias.  A user value wins over the rule and the rule's answer is then logged and ignored.  Pin it to make a depth arm reproducible.  **r375: `0` used to be read as "unset" and silently became the rule's 3** (issue #368). |
| `GGML_SCHED_STAGE_SELECT` | unset = on | **kill switch** | `0` restores the pre-r369 rule ("the gather serves every pool-backed table at every prefill width") and, since r375, also stops the transport region being carved at all — the carve used to be re-requested by the late callers and the gather arm then paid its eviction for a transport it had switched off.  `GGML_SCHED_STAGE_SELECT_DEBUG=1` prints the selector's inputs per split. |
| `GGML_SCHED_STAGE_EXPOSE_US` | `38` | tuning | The crossover in µs/token for the **slot** staging form (`stage_buffer`/`stage_upload`/`stage_wait`: one device, or `-sm layer`).  It answers the graphs before the first gather measurement (r375) and, since r497, it is also the tie-breaker inside the measured rule's degenerate band -- when the fill moves between 1.0x and `GGML_SCHED_STAGE_FILL_RATIO` of what the gather counted, the byte comparison has no signal on that tier and this (form-calibrated) exposure decides.  Raise it to bias toward staging, lower it to bias toward the gather. |
| `GGML_SCHED_STAGE_EXPOSE_US_SPLIT` | `66` | tuning | The same crossover for the **`stage_input`** form (a `-sm tensor` split's Meta backend).  Measured 62/67/70 µs/token on Flash-Next IQ3_XXS (40.9 GiB host set), Qwen4-35B-A3B Q8_0 (28.7 GiB) and Qwen4-35B-A3B UD-Q4_K_XL (19.9 GiB) against the slot form's 38 on the same box (`benchmarks/2026-12-12-stage-select-per-form.md`), and re-measured at **62-63** µs after r501 removed the form's drain copy (`benchmarks/2026-12-12-meta-inplace-consume.md`) — i.e. the copy was not what set the crossover, so the constant stands.  It is *not* a percentage of coverage: the exposure is fill bytes/token over the link rate, so a smaller host set crosses at a higher coverage. |
| `GGML_SCHED_STAGE_FILL_KEEPUP` | unset = **on** | **kill switch** | `0` removes the fill-keepup test (r381): the transport region is carved again whatever the link's fill rate is, i.e. the pre-r381 rule.  The test is the thing that declines on a link whose fill cannot hide behind the prefill's compute, so this is the arm that proves it, and the arm that restores the old behaviour if a link is misjudged.  `GGML_SCHED_STAGE_FILL_GBPS` (§`ENVIRONMENT.md` §31) is the floor and the honest way to correct a verdict; this switch is for a bisect. |
| `GGML_SCHED_STAGE_FILL_GBPS` | `10` | tuning (the floor) | Raise it above a box's own measured fill rate to FORCE the decline — that is how `scripts/gate-stage-keepup.sh` reaches its arm B without a slow link, and it is the one lever that changes the verdict without changing the code.  `999` is a convenient "always decline".  On a multi-device split the verdict is per DEVICE and a decline wins process-wide (r500), so a floor between two cards' fill rates makes the PAIR decline — that is section F of the gate, and the value that exposes the pre-r500 latch. |
| `GGML_CUDA_SLAB_TRANSPORT_FALLBACK` | off | **A/B only** | `1` lets a transport slot that the slab region cannot serve fall back to a plain `cudaMalloc`.  The delivery **refuses** instead (a slot outside the slab is VRAM the region can never give back and a path back to the serial upload); this arm exists to reproduce the pre-r369 behaviour, and every refusal is one WARN that names which of the two causes fired ("no region carved now" vs "the buffer is wider than `region / depth`"). |
| `GGML_SCHED_DEVGATHER` | unset = pool-backed tables gather above the cache band, selector may overrule | controls (both tiers) | `0` = **never gather** (stage wherever a split can stage); `1`/`force` = the historical A/B arm (gather below the staging width gate and for a large table, in either host-expert mode, `2` internally).  These are the two controls on **both** tiers, so a tensor split is A/B-able exactly like a single device. |
| `GGML_MOE_STAGE_DEBUG` | off | diagnostic | Prints the first few `no table matched` declines of the fill (device, source pointer, offset, width, copies) with the table count, for a fill that should have matched and did not — i.e. the difference between "the cache declined" and "the scheduler asked for the wrong table".  Also enables the r718 `moe_cache_stream_destroyed:` retirement summary (one line per destroyed stream with at least one retired MoE cache event, naming `dr_map`, `dr_lag`, `gather`, `bounce_shared`, `bounce_table`, `span`, `pool_slot`, `cold`, `sink`, `split_cold` counts); with the variable unset there is zero output. |

`MOE_EXPERT_PREFILL_IN_PLACE` is unchanged from r362: `0` is the exact-fallback A/B/ bisect arm for the take-over
that serves a fully resident table from the arena instead of staging it (`scripts/gate-prefill-logits.sh --ab`).

The censuses an arm must read: the `MoE expert cache` exit line prints `resident=<x> MiB total` against the host
set and the transport's decided depth, and since r501 a `staged in-place: set=N served=M declined=K` line (views
the transport registered / table reads served from a slot / slots the cache owned but could not express, which
the transport then drained); the slab's stats line prints `transport=` (the carved region) beside
`arena_region=` and `work=` — the three numbers the depth rule divides.  `overrun_deferred` and
`absorbed_by_cushion` in the same line are the cushion's non-vacuity reading (§1.3).  Since r375 the selector's
own line (at `-lv 4`, one per split) reads `transport: fill <x> MB/tok (exposed <y> MiB / <n> tok) against the
gather's MEASURED <z> MB/tok = <r>x vs <t>x, exposure <e> us/tok vs <f> (<form> form) -> STAGE|gather`, i.e.
both sides of the decision, the ratio threshold, the form and its exposure threshold (the form and the
exposure columns since r497).
**Since r381 that line is INFO and needs no debug variable** (issue #388: the reporter's first run could not read
it), it carries the calibrated link, and a run with no carved region prints its own reason instead —
`transport: no H2D staging region is carved on this run, so every host table gathers`.  The fill probe prints once
at load: `H2D FILL rate calibration: <x> GB/s at <m> MiB per copy` followed by
`transport fill check: ... -> at or above it | BELOW it`, and `SLAB_INIT ... transport_req=` must agree with it
(non-zero above the floor, `0.00 GiB` below).  `scripts/gate-stage-keepup.sh` is the gate that reads all three.

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §31.*

---

## 32. The shared-expert down epilogue's rounding (block 08, r371)

`shexp_down_gated_q8_0` stands in for the `MUL` + two `ADD` nodes of the shared-expert output chain, so its
epilogue owes three rounded operations.  It owed them by comment only until r371: `__fmul_rn` is not a barrier on
HIP, so the product was contracted into an `fma` with the first add (`GREEDY-PURITY.md` §102.2, §112).  The
arithmetic is now pinned by inline asm (`v_mul_f32_e32` / `v_add_f32_e32`), and this is the switch that says
whether the fused kernel ran at all — the fused and the unfused arm read the **same greedy text**, and the prefill
KLD at the delivery's own point prints `0.000000`, so a text or KLD arm cannot decide it.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_DISABLE_SHEXP_DOWN_GATE` | unset = the fusion is on | **kill switch / A/B** | `1` restores the unfused chain (`MUL` → `ADD` → `ADD` launches).  This is a different **placement**, not two arithmetics of one: the fused gate reduction (`shexp_gate_sigmoid`) does not reproduce the standalone `MUL_MAT`'s order, so the two arms' text is not an oracle for the epilogue — the ISA is (`scripts/gate-shexp-down-gate.sh`). |
| `GGML_CUDA_SHEXP_GATE_DEBUG` | off | **diagnostic (census)** | Prints one `SHEXP DOWN GATE <out> ncols=N exact=1` line per fused launch (600 on a 4-token 35B-A3B Q8_0 run, `0` with the kill switch above).  `ncols` is the token count the epilogue served, so the band arms are visible too. |

*The opt-in and tuning rows for this section are in [`ENVIRONMENT.md`](ENVIRONMENT.md) §32 (there are none: this
section is a kill switch and a census, never a supported configuration).*

---

## 33. Prefill attention's GQA blocking under a tensor split (block 05, r372)

`switch_ncols2()` picks how many Q heads of one GQA group share a K/V tile read.  Under a tensor split RDNA4
used the split-aware rule (r285: `gqa_ratio > 4 -> ncols2 = 8`), which pads the group when it does not divide
(a gqa of 6 runs 6 real lanes and 2 zeroed ones, so a quarter of the prefill KQ/VKQ work is padding).  It now
takes the stock AMD divisor rule whenever that divides, and this is the switch that restores the old rule for
an A/B or a bisect.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_FA_RDNA4_GQA_STOCK` | unset = the divisor rule (`ncols2` divides the group) | **kill switch / A/B** | `0` restores the split-aware rule (r285: wider `ncols2` under a tensor split, fewer K/V re-reads, padded lanes).  RDNA3_0 already took the divisor rule before this section existed; RDNA3_5 keeps the split-aware behaviour under either value.  It changes nothing on a single device: the tensor-parallel hint is false, so the switch is never consulted. |

**What an arm has to read.**  This is a **dispatch** change, not a kernel: the kernel, its config row and the
instrument are all unchanged, so there is no census to add and no text oracle (a prefill `ncols1` change moves
the partial-KV-block count, so the arms are not bit-identical).  The instrument is the prefill-logit gate's
`--family-switch` mode with `--ab "GGML_CUDA_FA_RDNA4_GQA_STOCK=0"`, which prints the same-kernel `-ub 256`
control measured on the spot: r372 reads 0.000542 / 98.81 % (q8_0) and 0.000529 / 98.92 % (f16) against a
control of 0.000581 / 98.83 % and 0.000580 / 98.86 %.  A bare text arm is vacuous here: the arms read
byte-identical greedy text (399 chars, sha `10a82b5559a9` on both KV types) because the divergence is
rounding-level.

*There is nothing to opt in to or tune for this section: the RDNA3_0 head-256 row it ships beside has no
switch either (it is a config-table row, like the Strix Halo and head-512 rows).  [`ENVIRONMENT.md`](ENVIRONMENT.md)
§33 has the pointer.*

---

## 34. Upstream's RDNA few-row MMQ WMMA arm — RESTORED for the 9..16-column class in r584 (W=1..8 stays MMVQ; block 0007)

**Current state (r584, GitHub issue #592).**  The RDNA3/RDNA4 few-row WMMA kernel is **restored for the
9..16-column class only** (`min_ncols = max(9, mmq_few_wmma_ncols_range.x)`), so W=1..8 keeps the delivery's single
MMVQ family (`GREEDY-PURITY.md` invariant 1 intact) and a W=16 draft/verify batch (`--spec-draft-n-max 15`) takes
`mul_mat_q_few_wmma`.  It is default-on with no environment variable (the retired `GGML_CUDA_MMQ_FEW_WMMA` stays
unread).  The dense pair-fusion matcher also stands down when either node is few-row-claimed (`mmq.cu`, block 0003),
and the derived-kq-mask reuse resolves iSWA/hybrid wrappers (`llama-graph.cpp/.h`, block 0012), so Glimmer's
verify/draft graphs reuse instead of rebuilding (`graphs reused = 1` -> ~150).  Measurements, the op oracle and the
width-purity proof are in §34.3.  The history below (§34.1/§34.2) records the r531 removal that this supersedes.

Upstream `8d19519d4` (`#32224`) ported the few-row MMQ kernel to RDNA3/RDNA4 with 16x16x16 int8 WMMA and made
it **default-on** for a dense `MUL_MAT` from a per-type column window (`mmq_few_wmma_ncols_range`: Q4_K/Q5_K
from 3 columns, Q6_K from 5, IQ4_NL from 6; up to 16).  Those widths included the delivery's **decode/verify
band** (1..8 columns), so upstream's arm was a *width-dependent kernel family inside the band*: it was off by
default from r383 and removed outright at r531, then restored in r584 for 9..16 only.  NVIDIA's own few-row MMQ
path is untouched (`ampere_mma_available`, out of scope per `AGENTS.md` *Scope policy*).

What it measured (gfx1201, `test-logits-width-probe`, 27B UD-Q4_K_M, `P=4096`, `ubatch=512`,
`GGML_CUDA_MMB=0` so only the `MUL_MAT` band is under test — row 0 of a W-token batch must hash the same for
every W = 1..8):

| build / arm | `width_purity` | worst `maxdiff_vs_W8` |
|---|---|---|
| shipped delivery (r382), arm absent | **PASS** (flat and boundary arms) | 0 |
| r383 re-base, upstream's arm **on** | **FAIL** | **0.189196** (W=1..5 differ individually) |
| r383 re-base, arm **off** (this default) | **FAIL** | **0.176501** (W=1, W=2, W=3-4, W=5-8) |

The arm-off row is **not** a bug in the switch: gating the arm changes the grouping (three families collapse to
four boundaries from a different cause) and reduces the divergence, so the switch is live, but the re-based tree
is **not band-pure at R06 for a second, so far unattributed reason** — the delivery's own band-uniformity work
(the mmvq config / MMQ `J` selection that makes W=1..8 one arm; block 07 and later) is not applied at that rung.
`bin-r382` passing on the identical model is the evidence that the shipped *set* is pure; which rung restores it
is the ladder's to find (re-run this probe at every rung, `RUNGS.md` §R06.6).

**What the arm is worth, op-level** (`test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'`, gfx1201, arm off vs
`GGML_CUDA_MMQ_FEW_WMMA=1`, µs/run — the W=1..2 rows are the control that the window starts at 3, n=17 the one
that it ends at 16):

| n | m 14336 k 4096 | m 4096 k 14336 | m 4096 k 4096 | speed-up at the widest |
|---|---|---|---|---|
| 1-2 | unchanged | unchanged | unchanged | 1.00x (not selected) |
| 3 | 74.9 -> 54.7 | 72.0 -> 62.0 | 27.9 -> 22.5 | 1.22-1.40x |
| 4 | 91.6 -> 54.9 | 89.9 -> 62.2 | 31.0 -> 22.6 | 1.37-1.67x |
| 6 | 126.1 -> 55.5 | 124.9 -> 62.8 | - | 1.99-2.27x |
| 8 | 164.4 -> 56.2 | 162.5 -> 63.4 | 49.9 -> 23.1 | **2.16-2.93x** |
| 16 | 68.4 -> 58.6 | 84.0 -> 65.1 | - | 1.17-1.29x |
| 17 | unchanged | unchanged | - | 1.00x (outside the window) |

i.e. the arm is worth **~2-3x** on exactly the widths a `draft-mtp`/`dflash` verify batch uses (n = n_draft+1 =
4..8), against this tree's MMVQ/MMQ band.  That is the reason it is kept behind a switch rather than deleted:
the question `TODO` #398 asks is whether it can be taken as the band's **single** arm (selected from W=1, so
decode and verify share it — invariant 1 satisfied by the uniform choice), which would make it a win instead of
a purity violation.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMQ_FEW_WMMA` | **not read** | **retired (r531; not restored)** | A leftover export is ignored.  r531 deleted the variable with the width-dependent RDNA arm; r584 restores the device code for the 9..16-column class only, default-on, without recreating the override (§34.3). |

**What an arm has to read.**  `KV`-independent and text-blind: the divergence is a width-dependent reduction
order, so same-seed greedy text can agree on both arms while the logits move.  The instrument is
`test-logits-width-probe MODEL.gguf prompts/prose-rdna-boosts.txt 4096 512` with `GGML_CUDA_MMB=0` —
`width_purity=PASS` is the contract, and the arm's own value is the `maxdiff` it prints.  Per-shape timing is
`test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'` (the 3..16-column cases); a prefill-logit KLD point is
**not** the right instrument here (the gate's ubatch never selects the arm, so it would read 0.000000 on both
arms, i.e. vacuously).

*The arm was deleted at r531 and restored at r584 for W=9..16 only (§34.3): the uniform W=1 choice the old
open question (`TODO` #398) asked about was measured, makes the logits width-pure, and costs ~2x per dense decode
matmul, so it does not repay the band's n=8 win (invariant 5).  The removal measurements on all three arches are
in §34.2; `ENVIRONMENT.md` §34 is the pointer.*

## Maintaining this file

The same recipe as [`ENVIRONMENT.md`](ENVIRONMENT.md) → *Maintaining this file* derives the names; this file is
where a **kill-switch, A/B arm, test hook or diagnostic** goes.  A kill-switch is written the way the code reads
it (`unset = on`, `0` = off) and must say what turning it off restores, because that is the only thing an A/B
comparison can be anchored on.  A diagnostic must say what it makes observable and why the observation matters —
a diagnostic that only prints is not worth a row.

### 34.1 Where the re-base landed it (`A239`, D112) and what the width probe says on RDNA3_5

**Superseded at r531.**  The RDNA3_5 exception this subsection records was removed and the RDNA WMMA code was
deleted (§34.2); the shipped band is one arm (MMVQ) on every RDNA arch.  The rest of this subsection is the
r386-wip/r416 record of how the exception was made and why the kernel itself was judged correct.

The re-base carried upstream's commit (`8d19519d4`) at `A239`; it also **moves a guard** (the few-row MMQ path was
compiled out on HIP, and it is now live on RDNA), so the arm had to be re-decided rather than merely re-applied.
`DECISIONS.md` **D112**: the maintainer took the safest option, so the delivery ships the arm **on RDNA3_5 only**
(`mmq_few_use_wmma()`), with RDNA3_0 and RDNA4 keeping the pre-`A239` selection.  **This variable is the override in
both directions**: `0` = off on every arch (the r383 policy above, and the arm to compare against), a nonzero value =
on for the unvalidated arches too, unset = the shipped RDNA3_5-only policy.

**r416 (`TODO` #406 closed): the kernel is NOT wrong on RDNA4, and the reason the arm stays off there is
measured.**  D112's recorded cause -- "on RDNA4 the arm turns a delivery-validated Q4_K model's greedy text
degenerate while every `MUL_MAT` case passes" -- was **not** the arm: it was this delivery's fusion predicates not
modelling the few-row takeover of a dense `MUL_MAT` (`ggml_cuda_should_fuse_mul_mat_vec_q()` had the guard for
`MUL_MAT_ID` only, `ggml_cuda_mul_mat_takes_mmq()` had none), so a verify-band fold elided a src1 producer that the
few-row kernel reads.  With both fixed, `test-backend-ops -o MUL_MAT` reads **2936/2936** with the arm forced on for
all four types on gfx1201 and gfx1100, and the text is coherent (`INVARIANTS.md` r416,
`benchmarks/2026-12-03-r406-few-row-wmma.md`).  The two reasons the arm still ships on RDNA3_5 only are (a) the band
purity above -- RDNA3_5 is the arch D112 accepted the exception for -- and (b) the window is a **loss against this
delivery's MMVQ** on the other two: **1.07-1.54x slower** at n = 3..4, **0.43-0.80x** at n = 8, level at n = 9..16
(the 16-column form computes all 16 columns where MMQ does 9..16 adaptively).  Upstream's per-arch minima assume
upstream's MMVQ, which the delivery's multi-column/row-concat kernels have moved on.

**The band invariant, measured again on gfx1151** (`test-logits-width-probe`, 27B Q6_K, `P=4096`, `ubatch=512`,
`GGML_CUDA_MMB=0`, so only the `MUL_MAT` band is under test -- the §34 question, on the arch that now ships the arm):

| arm | `width_purity` | worst `maxdiff_vs_W8` |
|---|---|---|
| `GGML_CUDA_MMQ_FEW_WMMA` unset (= **arm on** for RDNA3_5) | **FAIL** | 0.190838 |
| `GGML_CUDA_MMQ_FEW_WMMA=0` (arm off) | **FAIL** | 0.206625 |

So on this tree the arm is **neither the cause nor a worsening** of the band impurity: both arms fail, and the
arm-off worst is the larger of the two.  The residual impurity is the **pre-existing, unattributed** item §34 records
for the re-based tree (`CAMPAIGNS.md`'s `upstream-rebase-261129` row: "still owed ... FAIL 0.176501 with the arm off"),
it is not `A239`'s, and closing it is `TODO` #398's other half.  Consequence for a future session: do not read "the
arm is on" as "the band is pure" -- and when the band does become pure, this probe is the gate that says whether the
arm may stay on (the W=1..8 row-0 logits must stop moving with the width).
### 34.2 r531: the RDNA3_5 exception is removed, and the RDNA WMMA arm is deleted (no tombstone)

**The defect.**  D112's exception left the upstream few-row WMMA arm **default-on for RDNA3_5** on this tree.  On the
r530 tree an **unpinned** `test-logits-width-probe` (`GGML_CUDA_MMB=0`, `P=512`, `ubatch=512`) on gfx1151 fails the
band invariant exactly as the per-type window predicts: `Qwen3.6-27B-Q6_K` **FAIL worst 0.172496** flat / **0.262796**
boundary (W=1..5 on MMVQ, W=6..8 on WMMA), and `Qwen3.8-27B-UD-Q4_K_XL` under the old default (`=1`, forced) **FAIL
0.621185**.  The canonical width-probe model is `Qwen3.8-27B-Q8_0`, which the arm cannot serve (it only accepts
`Q4_K/Q5_K/Q6_K/IQ4_NL`), so the routine gate never saw it; the r514 K-quant runs pinned `GGML_CUDA_MMQ_FEW_WMMA=0`,
which hid it behind the workaround.  That is how the exception survived past r419's fix of the other gfx1151 band
impurity.

**Why not extend the window to W=1.**  Lowering the RDNA3_5 per-type minima to 1 makes the probe width-pure (PASS
maxdiff 0 on both K-quant models), but the WMMA kernel computes an eight-column tile even when only one column is
used: `test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'` n=1 goes ~52 -> ~103 µs on the 27B shapes, and
`llama-bench` tg64 on 27B `UD-Q4_K_XL` drops **7.25 -> 5.39 t/s** (~25 %).  That pays a 2x decode loss for a verify
win and fails invariant 5; the arm is removed instead.

**The delivered state.**  `ggml_cuda_mul_mat_q_few()` on AMD now falls through `ggml_cuda_mmq_few_min_ncols()`'s
`ampere_mma_available` gate to 0, so the RDNA band is the delivery's uniform MMVQ/MMQ family.  Upstream's RDNA WMMA
code (`mmq-few.cu`'s `AMD_WMMA_AVAILABLE` body, kernel and launchers, `mmq_few_wmma_ncols_range()`,
`mmq_few_use_wmma()`, the three dispatch branches) and the WMMA layouts/helper in `quantize.cu`/`quantize.cuh`
(`quantize_mmq_few_wmma_q8_1_cuda`, the `wmma` template arms and `MMQ_FEW_WMMA_*` constants) are deleted; NVIDIA's
non-WMMA few-row path and the MUSA stub are unchanged.  `GGML_CUDA_MMQ_FEW_WMMA` is gone from the tree; a leftover
export is ignored.

**Measured across all three arches (candidate applied to the r530 tree; remote trees built, tested, then restored).**

| box / arch | model / check | before (arm on, old RDNA3_5 default) | after (arm deleted) | control |
|---|---|---|---|---|
| gfx1151 (local, 8060S) | width probe `Qwen3.6-27B-Q6_K` | **FAIL** 0.172496 / 0.262796 | **PASS maxdiff 0** | forced-on (`=1`) FAIL 0.262796 |
| gfx1151 | width probe `Qwen3.8-27B-UD-Q4_K_XL` | **FAIL** 0.621185 | **PASS maxdiff 0** | — |
| gfx1151 | `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl | — | **449/449** | — |
| gfx1151 | MTP `draft-mtp n_max 7` 27B Q4_K_XL | 24.3 t/s (both runs) | **26.8-26.9 t/s** | Qwen3.6-27B Q6_K MTP neutral (14.7 vs 15.0) |
| gfx1100 (`fingon`, RX 7900 XTX) | width probe `Qwen3.8-27B-UD-Q4_K_M` | PASS 0 (default was already off) | **PASS maxdiff 0** | retired env `=1` ignored: **PASS maxdiff 0** |
| gfx1100 | `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl | — | **449/449** | — |
| gfx1201 (`radix`, R9700) | width probe `Qwen3.8-27B-Q6_K` | PASS 0 (default was already off) | **PASS maxdiff 0** | retired env `=1` ignored: **PASS maxdiff 0** |
| gfx1201 | `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl | — | **449/449** | — |

All three arches were built and tested on the final deletion tree (the remote checkouts were restored clean after
testing); a leftover `GGML_CUDA_MMQ_FEW_WMMA=1` is ignored and the probe stays PASS.  On RDNA3_0/RDNA4 the default
path was already off before r531, so their default behaviour did not change.  Facts and record: `INVARIANTS.md`
r531, `WORKLOG.md` 261215.007, `benchmarks/2026-12-15-few-row-wmma-removed.md`.


### 34.3 r584 (issue #592, @ozrix84): the 9..16-column class restored; pair fusion and iSWA mask reuse fixed

**What changed.**  `mmq-few.cu` + `quantize.cu`/`quantize.cuh` (block 0007) restore the upstream RDNA WMMA device
code, launchers and quantizer layout, with the selector window clamped to **9..16 columns** (`min_ncols =
max(9, range.x)`) so W=1..8 remains one MMVQ arm.  `mmq.cu` (block 0003) makes `ggml_cuda_mul_mat_q_pair_try_fuse()`
decline when either dense node is claimed by `ggml_cuda_should_use_mmq_few()` — before that, Q/K/V and ffn gate/up
pairs bypassed the few-row arm at W=16 and ran plain MMQ.  `llama-graph.{cpp,h}` (block 0012) make
`llm_graph_input_kq_derived::can_reuse()` resolve iSWA, hybrid-iSWA and DSA-iSWA wrappers through the recorded
subcache (MAIN/BASE/SWA), so the reporter's graph reuse is restored.

**Glimmer 1.5 30B + DFlash2 (gfx1201/ROCm 10.2, 1 GPU, q8_0 KV).**  `test-logits-width-probe` PASS worst maxdiff 0
on `Qwen3.8-27B-UD-Q4_K_M` P=512 flat+boundary and on Glimmer Q4_K_XL P=256 flat+boundary (W=1..8); `MUL_MAT`
Q4_K/Q5_K/Q6_K/IQ4_NL **484/484**; same-seed greedy text identical to base on Glimmer Q4_K_XL plain and with
`draft-dflash2 n_max 15` (`sha256 14b7cfe8...`, 235 chars) and on Qwen3.8-27B Q4_K_M (`sha256 59ae16a5...`);
canonical `gate-prefill-logits` **0.000000 / 100.000 %**.  Target `llama-bench -p 16`: base 368.3 t/s -> r583
342.8 -> r584 362.1 t/s (`-p 16 -d 4096`: 344 vs 335); reporter decode arm 68.1-68.2 vs base 68.7 t/s (from 41-52
before the fixes).  `fork-refresh --build --gates` build, coherence and shlib symbol check; gfx1100/gfx1151 remote
builds and width-probe/coherence arms recorded in `WORKLOG.md` 261221.015/.016.

**Gate note.**  A `MUL_MAT` family at W=9..16 is outside the canonical prefill-logit point's ubatch (512), so that
gate reads 0.000000 by construction; the arm's oracles are the width probe for W=1..8, `test-backend-ops MUL_MAT`
for correctness, and same-seed greedy text + acceptance for the W=16 verify arm (per the old §34 note).

## 35. The GDN rollback engine: upstream's **replay** only (r417, `TODO` #401), and the SSM form's moved-cell bound (`LLAMA_RS_MOVED_OUT_ROLLBACK`), blocks 0012/0016

**What it is.**  A delta-net/KDA model that rolls back (any speculative decode: `--spec-type draft-mtp`,
`ngram-*`, a DFlash drafter) keeps **one** committed recurrent state per sequence plus the pending *inputs* of the
last ubatch (`pend_k`/`pend_v`/`pend_gb`, `n_rep`); a rollback drops pending tokens and the next ubatch replays
the kept ones (`ggml_gated_delta_net_ext`, upstream `d35dc4d9e`).  Since **r417** that is the delivery's only
rollback engine for these architectures: the per-token **snapshot** form (the op's `K = n_rs_seq + 1` states, its
`n_rs_batch` bound, `build_rs`'s `s_copy_extra` relocation for the GDN family and `LLAMA_RS_REPLAY`) is deleted —
the campaign is `TODO` #401, the measurement is `WORKLOG.md` 261203.007 and the facts are `INVARIANTS.md` r417.
`cparams.rs_replay` is therefore **derived** (`n_rs_seq > 0 && upstream's delta-net/KDA arch list`) and there is no
switch: nothing may re-arm the snapshot form.

**The SSM architectures keep upstream's K-snapshot form** (`ggml_ssm_scan(..., K)`, `src/models/mamba-base.cpp`:
mamba, nemotron-h, dsv4, lfm, inkling2, plamo2).  That is a **different** engine on a different op, it is
upstream's, and `llama_memory_recurrent` still allocates its `1 + n_rs_seq` state planes and still relocates a
moved cell's planes (`build_rs`, `s_copy_extra`) — which is what the surviving switch below is about.

| variable | default | what it does |
|---|---|---|
| `LLAMA_RS_MOVED_OUT_ROLLBACK` | **unset (on)** | `0` restores upstream's rule (upstream #31669) that a cell `find_slot()` moves **out** of a ubatch's range drops its rollback bound (`src_cell.rs_max = 0`, the r400..r411 behaviour).  The delivery keeps the bound, because `build_rs` relocates the moved cell's snapshot planes 1..`n_rs_seq` together with its final state (`s_copy_extra`, block `0012`), so they sit at the index the *next* ubatch reads.  It applies to the **SSM snapshot form only** (`!rs_replay`): the GDN family has no planes to move. |
| `LLAMA_RS_KEEP_EMPTY_COPY` | unset | `1` makes `build_rs` emit upstream's constant-shape no-ops again (upstream #30139): the `rs_z` fill, the in-place move and the extra-state copy even when they have no rows, three graph nodes per state tensor each.  The default emits nothing when the set is empty, which is what a graph that gets REBUILT pays for (a speculator's changing verify width: 4282 -> 3994 nodes on the reserve graph and 4350 -> 3483 on an in-place decode graph of Qwen3.8-27B, +1.2 % tg128 with `LLAMA_GRAPH_REUSE_DISABLE=1` and +0.8 % on `llama-server draft-mtp -np 2`).  It moves no number, only the node count, so its only use is the `GGML_SCHED_NO_REALLOC` build (a debug option that aborts on a graph that grows) and the A/B.  `scripts/gate-rs-empty-copy.sh` grades both sides. |
| `LLAMA_RS_ROLLBACK_DEBUG` | unset | `1` logs one `RSPREP` line per prepared ubatch and one `RSMOVE` line per `find_slot` move, plus one `RSROLL` line per partial rollback (rollback distance, the ubatch shape, `n_rs_seq`).  Verbose; diagnosing only. |

**The deleted switch, for the record.**  `LLAMA_RS_REPLAY=1` was the r383..r416 A/B arm that reached upstream's
replay while the snapshot engine stayed the default (`DIAGNOSTIC.md` §35 of those releases, `DECISIONS.md` D102).
It is **gone**: there is nothing left to switch to.  A run that used to set it now simply runs the engine.

**The moved-out bound is default-on** (r412, contributor PR #414).  `0` reproduces a **defect** the delivery
inherited at r400 when it took upstream's rule for a mechanism it had replaced.  Two arms read it.  (a)
`test-recurrent-state-depth` Phase C: **15/15 arms fail** at `0` and **0** at the default (`ok_plain=1 ok_moved=0`
is a `seq_rm()` refusal, not a cell that failed to move — `TODO` #415's r402 diagnosis said the opposite and was
wrong).  (b) A 4-slot `--kv-unified` `llama-server` (27B UD-Q4_K_XL + DFlash2, `--spec-type
ngram-mod,draft-dflash`, 16 prompts 8 in flight) aborts in `common_context_seq_rm`
(`failed to remove sequence 2 with p0=527, p1=-1`) at the first concurrent round at `0`, and runs four rounds clean
at the default.  Its census is the `RSMOVE` line above (30 on the CPU test arm), so an arm that reads no `RSMOVE`
line never reached the code.

**What it cannot tell you.**  A rollback shape's greedy text is *engine-specific*: the port changed the delivery's
own text there (the state arithmetic differs), so a text comparison against a pre-r417 build is not a validity
check.  The purity rules that do apply are unchanged (`GREEDY-PURITY.md` invariant 1): a W = 1..8 batch must hash
the same within the delivery.

**Where it lands.**  `cparams.rs_replay` is set in `src/llama-context.cpp` (block `0012`); the engine is
`src/models/delta-net-base.cpp`'s `build_recurrent_attn_replay`/`build_conv_state_replay` (block `0012`), the op is
`ggml_gated_delta_net_ext` with op params `[0] = K`, `[1] = n_pend`, `[2] = keep`, and the CUDA kernel is
`ggml/src/ggml-cuda/gated_delta_net.cu` (block `0012`/`0016`, including the replay-capable chunked prefill).
`LLAMA_RS_MOVED_OUT_ROLLBACK` is read in `find_slot()` (`src/llama-memory-recurrent.cpp`, block `0012`) and it is a
*one-rule* switch: the relocation it relies on is the graph's `s_copy_extra` block, so a future re-base that drops
that relocation must drop this bound with it (`INVARIANTS.md` r412).

## 36. The MoE amax rescaling (`LLAMA_MOE_AMAX_SKIP`), upstream's arm carried by the re-base (blocks 06/09)

**What it is.**  For the architectures `llm_arch_mmid_down_bf16()` names, the routed down projection
(`ffn_down_exps`) is fed through an **amax rescale**: `build_amax_src1_f16()` takes the per-row max of the
activation, divides by 1024 (the F16 headroom), runs the matmul and multiplies the result back
(`llm_graph_amax_src1`, `src/llama-graph.cpp`).  It exists because those experts' down projection is consumed as
F16 and a raw activation can overflow it.

**Why it is a diagnostic and not an end-user variable.**  Setting the variable at all — **any value, presence is
the switch** — switches `ffn_down_exps`'s src1 precision policy to `GGML_PREC_BF16`, which is what
`use_amax` tests; the rescale then disappears from the graph and the matmul takes the BF16 activation path
instead.  That is a **numerics** change (a different activation path, not a tuning knob), so it is a bisect/A-B
arm: it exists to attribute a difference to the rescale, never to configure a deployment.

| variable | default | what it does |
|---|---|---|
| `LLAMA_MOE_AMAX_SKIP` | **unset (rescaling ON)** | any value: logs `LLAMA_MOE_AMAX_SKIP is set - the MoE amax rescaling is disabled`, sets `GGML_PREC_BF16` on `ffn_down_exps` for the `llm_arch_mmid_down_bf16()` archs, and the graph then builds no amax passthrough |

**Why it matters to the split rules.**  The amax op **cannot be split across devices**, which is why the
flint/mellum/mistral4 architectures are denied `-sm tensor` (`[TAG_MOE_AMAX_SCALE]`, `llm_arch_supports_sm_tensor`)
and why `0300`'s `-sm relaxed-tensor` exists — that mode admits the per-device scalar the rescale produces.  A run
that sets this variable on one of those architectures is therefore **not** testing the relaxed-tensor path; say
which arm a number was taken in.

**Where it lands.**  `src/llama-model.cpp`'s `load_prec_policy()` (upstream `87f816e87`, carried by the re-base at
`A071`) and `llm_graph_context`'s `build_amax_src1_f16`/`use_amax` site (block 06's MoE layer).  It is **not**
covered by a release gate: reaching it needs an amax-arch model on a multi-device split, and the delivery
validates none of those on this box — the arm is recorded here so a future measurement names it correctly.

## 37. (pointer) `GGML_CUDA_MMQ_FEW_WMMA`

`GGML_CUDA_MMQ_FEW_WMMA` was a diagnostic arm, retired in r531 with the RDNA WMMA arm deletion (`§34.2`) and not
recreated when r584 restored the 9..16-column class (`§34.3`); **§34** carries its history and `§34.1` where the
re-base landed it.  This section exists only because the catalogues share section numbers and the delivery numbers
its sections densely; it carries no variable of its own.

## 38. The used-expert bitmap's memory type (`MOE_GATHER_MASK_FINE`, issue #398, r407)

**What it is.**  Since r345 the MoE device gather replaces its per-block routing scan with one **used-expert
bitmap**: `moe_cache_gather_mask_kernel` sets a bit per routed expert (`atomicOr`), and each of the
`n_experts * n_split` gather blocks reads ONE word of it and returns immediately when its expert is not routed.
The bitmap exists only above `k_gather_mask_min_scan_ids` (1e8 routed ids, i.e. a ~1k-token ubatch on a
512-expert / top-10 table), so the decode band always keeps the scan.

**Why the memory TYPE had to become a switch.**  The bitmap crosses exactly one kernel boundary -- built by one
launch, read by the next on the same stream -- so its contents are supposed to be visible.  On gfx1201 + Windows
+ HIP they intermittently are not: the gather reads zeros, skips every row of experts that ARE routed, and the
layer consumes whatever the buffer held.  The observable is a NaN prefill from the first full `-ub 8192`
ubatch, in about one fresh start in four, on the reporter's 90k-token / mirror-pool / `-b/-ub 8192` shape.
@DanoPTT's narrowing (issue #398, 2026-11-30 and 2026-12-01) is what made it actionable: the ids and the async
batch kernel's arguments are intact, the host issues no write to the buffer, the stream order is right (device
clock stamps), a private per-gather buffer still fails, `hipDeviceMallocUncached` still fails, and only the
**fine-grained** allocation of the same 64 B never fails (14/14 against ~1/4).  Everything that serialises the
compute stream against the async-input upload stream cures it too, which is why those are workarounds: a global
`AMD_SERIALIZE_COPY`/`AMD_SERIALIZE_KERNEL`, or turning the async-input batch off, costs 6 % or more on every
shape to fix one.

**Why it is a diagnostic and not an end-user variable.**  It exists to A/B the allocation type and to bisect a
"my prefill is NaN" report; nothing a deployment configures depends on it, and the default is the fixed one
(the delivery's default-on rule).  Its answer is `WARN`-loud in the one case that matters: a platform whose
driver refuses the fine-grained pool falls back to `cudaMalloc` and says so, so "the fix is not in force here"
is visible in the log rather than silently absent.

**It costs nothing on this box, which is why it is not localised to Windows.**  `hipExtMallocWithFlags(...,
hipDeviceMallocFinegrained)` returns **VRAM** on gfx1201 + Linux + ROCm 10.2 (`hipPointerGetAttributes`:
`hipMemoryTypeDevice`, flags `0x1`, i.e. the same placement as `cudaMalloc`), and the bitmap's real access
pattern measures at the noise floor of the launch it sits in (4.3 / 12.7 us fine-grained against 6.6 / 24.4 us
coarse, on a 920 / 6985 us kernel, `n_split` 4 / 32).  The reporter measured the same arm at his correct-state
prefill rate (1841 t/s), so the fix is neutral on both platforms it was measured on.  `INVARIANTS.md` r407.

**The gate.**  `scripts/gate-gather-mask.sh` runs the shipped default, `MOE_GATHER_MASK_FINE=0` and
`MOE_GATHER_MASK=0` on one host-expert shape and requires: byte-identical greedy text in all three (a memory
type and a used test may not move an answer); the default arm's allocation line to name **fine-grained** memory
with `M > 0` gathers served by the bitmap (non-vacuity -- a shape below the threshold would be the scan three
times); the kill switch to name device memory; `MOE_GATHER_MASK=0` to allocate no bitmap at all; no fallback
warning; and no GPU fault.  Negative-tested: on the pre-fix build the same gate fails the two allocation checks
while the text stays identical, which is exactly why the text alone is not the instrument.

**What is NOT fixed.**  The mechanism is inside the runtime/driver, not in this tree: the delivery can choose
the memory type, not the coherence rule.  If a runtime drops the bitmap for another allocation type, the same
gate will show it (a listed arm and a census) rather than a silent NaN.  The reporter's box is the only
reproduction this delivery has; gfx1201 + Linux reads clean text in every visit at the same shape.

**Where it lands.**  `ggml/src/ggml-cuda/moe-expert-cache.cu` (`gather_mask_malloc` / `gather_mask_get`), block
`0012`'s layer -- the block that owns the bitmap's allocation.  `MOE_GATHER_MASK` itself is block `0008`'s.

## 39. The gemma4 decode fusions (`GGML_CUDA_FUSE_NORM3`, `GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN`, and the r428 three `GGML_CUDA_FUSE_NORM_HUB` / `GGML_CUDA_QK_DEFER_PLAIN` / `GGML_CUDA_QK_PAIR_VNORM` / `GGML_CUDA_FUSE_NORM4`) — block `0011`, r411 + r428

**What they are.**  Two matchers in the fusion extension that claim a gemma4 layer's graph, both **on by default**
because they are bit-identical to the launches they replace (the gate proves that with an exact-fallback A/B, not
with tolerance):

* `GGML_CUDA_FUSE_NORM3` — `ggml_cuda_rms_norm3_try_fuse()` runs gemma4's FFN tail as ONE launch:
  `RMS_NORM MUL` → `RMS_NORM MUL ADD` → `RMS_NORM MUL ADD` → `MUL` (the layer scale).  The per-op matchers would run
  it as four.  `rms_norm3_f32<1024>` is the scalar wide form of `rms_norm_f32` three times (same block size, same
  per-thread column order, same `block_reduce` and the same expressions), with `y1`/`y2` behind an empty `asm` so the
  compiler contracts exactly as the separate launches do.  `ncols` must be 1024..4096 (one block of 1024 threads per
  row) and the matcher stands aside when `ggml_cuda_rms_norm_vec()` is on.
* `GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN` — the extension to an existing matcher and pass, not a new fusion:
  `ggml_cuda_qk_pair_k_at()` and the QK rotation in `graph_optimize` now look PAST a plain `RMS_NORM` (no weight MUL
  after it).  gemma4 normalizes V that way between the Q chain and the K chain; the unextended matcher took that norm
  for the K chain, `can_fuse` declined, and the Q/K pair never armed on ANY gemma4 layer (30/30 miss).  The rotation
  moves the V projection and its plain norm in front of the Q chain with the other projections, which also lets the V
  projection row-concat with Q.

* (r428, PR #402) `GGML_CUDA_FUSE_NORM_HUB` — `ggml_cuda_rms_norm_hub_try_fuse()` runs the attention tail as ONE
  launch: the post-attention norm + residual `h = rms(a)*w0 + r`, the router input `(rms(h)*scale)*s`, and the two FFN
  input norms `rms(h)*w1` / `rms(h)*w2` with their Q8_1 rows.  It is ONE switch for a structural pass and the launch:
  the two FFN norms sit past the router and the expert chain, so `graph_optimize` first rotates those pairs behind the
  router MUL (`NORM_HUB ORDER`), and `=0` leaves the node order stock as well as the hub out.
* (r428, PR #402) `GGML_CUDA_QK_DEFER_PLAIN` — the plain V norm between the V and K projections is deferred behind the
  Q chain like the Hadamard rotations, so V, K and Q project in one row-concat launch.  A reorder only: `=0` restores
  the rotation's own order.
* (r428, PR #402) `GGML_CUDA_QK_PAIR_VNORM` — the Q/K pair launch normalizes the raw V row itself for heads of at most
  256 columns (one column per thread, so the partial square sum is one product) and writes both the norm's output and
  the cache row.  The 512-wide global heads moved in the last bit and keep their standalone launch.  The fold is a
  TEMPLATE value of the pair kernel, so a launch without it keeps the instructions it had.
* (r428, PR #402) `GGML_CUDA_FUSE_NORM4` — `rms_norm3_f32` also runs the NEXT layer's input norm and its Q8_1 rows for
  one row, after one more reduction.

The r428 fusions are on by default for **RDNA3_0, RDNA3_5 and RDNA4** (the arches whose fused launches were compared
byte for byte against the launches they replace, with the contributor's test-only per-call patch: 0 mismatches on
gfx1100, gfx1151 and gfx1201); `=1` forces every arch and `=0` is off.  RDNA2, CDNA and the non-AMD backends stay off
because nobody has compared the compiler's last-bit contraction there -- `=1` is the escape hatch for a tester.

**Why they are switches and not "always on".**  Each one is a *shape* decision that a future graph change could make
wrong silently, and each is the A/B arm the gate needs: `=0` restores the exact pre-r411 graph (the pair then takes
the first `RMS_NORM` as K and declines on gemma4; the tail runs its four launches).  A kill switch that leaves the
path live is not a switch, so the gate asserts the census reads **zero** in both off-arms.

**The censuses.**  Both are INFO, so an arm needs `-lv 4`, and both are the non-vacuity proof (a bit-identical
fusion that stops matching reads the same text as one that runs):

| variable | default | class | what it prints |
|---|---|---|---|
| `GGML_CUDA_FUSE_NORM3_CENSUS` | unset = off | diagnostic | `NORM3 FUSE <out> nodes=<n> rows=<r> ncols=<c> graph=<single\|multi>`, once per output node and graph class per process.  The `graph=` term is the point: `single` is the decode graph, `multi` the verify/prefill one, and a build that fuses only one of them is a different claim. |
| `GGML_CUDA_QK_PAIR_CENSUS` | unset = off | diagnostic | `QK_PAIR ARM <q> k=<k> skip_plain=<0\|1>`, once per Q chain per process.  `skip_plain=1` names the shape this delivery added; with the rotation on (the default) the plain V norm has already moved in front of the Q chain, so gemma4 reads `skip_plain=0` and the `skip_plain=1` path is proved with `GGML_CUDA_QK_ROTATE=0`.  Also (r719) `QK_ROTATE_VERIFY ARM <q> tokens=<n> view_q=<0\|1> had=<0\|1>` once per Q chain whose reorder used the `GGML_CUDA_QK_ROTATE_VERIFY` extension (VIEW-Q form and/or a 2..8-token Hadamard deferral), so the default vs kill-switch arms are non-vacuous. |
| `GGML_CUDA_FUSE_NORM_HUB_CENSUS` | unset = off | diagnostic | `NORM_HUB FUSE <h> ncols=<n> q8_1=<a><b>` once per layer per process, and `NORM_HUB ORDER <h> from=<i> to=<j>` per graph build.  The ORDER lines are **not** deduped and must not be: they run in `graph_optimize` before the common logger is installed on the first graph, so the first graph's set is lost; count UNIQUE names (`29` on gemma-4-26B-A4B, which is what the hub also fuses). |
| `GGML_CUDA_FUSE_NORM4_CENSUS` | unset = off | diagnostic | `NORM4 FUSE <d> ncols=<n> rows=<r> q8_1=<0\|1> graph=<single\|multi>`, once per layer per process (`27` on a layer split, `29` on a tensor split of gemma-4-26B-A4B: the "an ADD follows it" refusal sees a different node order). |
| `GGML_CUDA_QK_PAIR_CENSUS` (extended r428) | unset = off | diagnostic | ... and `VNORM FOLD <v>`, once per layer whose V norm the pair launch takes (`25` on gemma-4-26B-A4B: the 5 global-attention layers have 512-wide heads and keep their launch).  The census line's `skip_plain=1` is now the DEFAULT decode shape on gemma4 -- the r428 deferral puts the norm behind the Q chain, where r411's rotation had moved it in front -- so a decode-inclusive run reads `30 direct + 30 plain`. |

**The aliasing rule is load-bearing, and it is this block's own.**  `rms_norm3_f32` may write INTO its first norm's
input (`dst == a`) and, with one row, into `b`; it may write exactly into the residual `r` but never partly, and never
into the three weights or the layer scale.  That is not an optimisation nobody reaches: on gemma4 the allocator hands
`l_out-N` the first norm's input buffer in **every** graph (measured), so the general
`ggml_cuda_check_fusion_memory_ranges()` -- which refuses any overlap -- would make the matcher dead code.  The rule is
safe because every read of `a`/`b`/`r` completes before the first write (a `block_reduce` + `__syncthreads` sits
between them) and each block owns its own row.  `INVARIANTS.md` r411 fact 3, `GREEDY-PURITY.md` §116.

**Where it lands.**  `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` (both matchers' dispatch),
`ggml/src/ggml-cuda/ggml-cuda.cu` (the QK rotation's plain-norm term and its two-direction dependency check),
`ggml/src/ggml-cuda/norm.cu` + `norm.cuh` (`rms_norm3_f32`, `ggml_cuda_rms_norm3_try_fuse`) — block `0011`'s layer.

**Gate** `scripts/gate-gemma4-decode-fusions.sh` (MANIFESTS gate 11): the censuses (both graph classes, and the
r428 three), the `skip_plain=1` arm, the kill switches, eight text arms per split on gemma4 MoE + a dense gemma4 + a
non-gemma4 control, the censuses firing in a `-sm tensor` split too, and the prefill-logit exact-fallback point **per
split** (0.000000 / 100.000 %).  Every arm pins `MOE_EXPERT_HEATMAP=load` (§89): the sidecar is written at exit, so an
unpinned two-process arm re-seeds the expert arena and moves the MoE kernel set.  Measured: r411 +12.1 % tg128 gfx1201
/ +5.3 % gfx1100 / neutral gfx1151 (`benchmarks/2026-12-02-gemma4-decode-fusions.md`); r428 +13.0 % gfx1201 / +15.7 %
gfx1100 / +3.2 % gfx1151 (`benchmarks/2026-12-04-gemma4-decode2-fusions.md`).

## 40. The NVFP4 weight-scale fold (`GGML_CUDA_MMVQ_SCALE_FOLD`) — block `0001`, r415

**What it is.**  Upstream `a38695013` moved a scaled weight's per-tensor / per-expert scale onto the matmul
(`ggml_get_src_scale()`, applied afterwards by `ggml_cuda_op_mul_mat_scale`).  `TODO` #405 closed the *fused* arms
against it — the MUL / gate / GLU / bias epilogues do not apply a scale — and `ggml_cuda_should_fuse_mul_mat_vec_q()`
therefore declined **every** scaled `MUL_MAT` / `MUL_MAT_ID`.  That over-declined the one path whose epilogue *does*
apply the scale: the plain MMVQ launch multiplies the reduced row by `x_scale[channel_x]`, which is
bit-for-bit `ggml_cuda_op_mul_mat_scale` on the same row.  So every one-token NVFP4 matmul ran one extra launch.

The predicate now takes a `scale_arm` argument: the two plain-fold callers (`ggml_cuda_mul_mat`,
`ggml_cuda_mul_mat_id`) ask with it, every fused arm still declines.  Two sites keep the separate pass on purpose:
the expert cache's redirected re-entry (its ids can be cache slots while the kernels index the scale by the ids they
read, so the outer call applies it with the raw ids), and a down node armed for the MoE weighted-reduction fold
(whose down + reduction fold declines an `x_scale`).

**Why a switch.**  It is a *fusion-shape* decision a future graph change could make wrong silently, and it is the A/B
arm: `=0` restores the pre-r415 behaviour (the separate pass, one launch per matmul).

| variable | default | class | what `=0` restores |
|---|---|---|---|
| `GGML_CUDA_MMVQ_SCALE_FOLD` | unset / `1` = on | diagnostic | the pre-r415 graph for the PLAIN fold (every scaled matmul takes the separate `ggml_cuda_op_mul_mat_scale` launch) **and** the pre-r491 graph for the gate+up pairs (a scaled pair keeps the class decline).  Bit-identical either way — gfx1201, Qwen3.8-27B-NVFP4-Q8_0: greedy text `23da724c8bdc` in both arms for the plain fold, and identical text for the pair (read against the pre-r491 build, and against the switch off); `mul_mat_scale_dense` 1 920 → 567 per run at `-n 8` (plain fold, −1 353 launches) and tg128 **28.06 → 28.41 t/s (+1.2 %)** for the pair, which is why the arm is a throughput/KLD question and never a text one. |

**Non-vacuity.**  An `rocprofv3` launch count of `mul_mat_scale_dense` / `mul_mat_scale_id`, or `llama-bench tg128`
(NVFP4 27B on gfx1201: 27.65 → 28.12 t/s, +1.7 %).  For the plain fold there is no census line: the numbers are the
switch's own A/B.

**r491 extends the switch to the fused GATE+UP pairs (the rest of `TODO` #405).**  The two gate+up+GLU arms
(`ggml_cuda_gate_up_pair_try_fuse`, block `0011`, with and without a bias on both lanes) now thread a matmul's own
weight scale into the fused MMVQ launch, so the pair is one launch where the graph used to run two MMVQ launches plus
the GLU and the scale pass.  Only the forms the kernel applies are threaded, and `ggml_cuda_mm_scale_foldable()` is
the one predicate for all of them:

* **dense** `MUL_MAT`: per-tensor only.  The fused epilogue indexes the scale with the routed ids and falls back to
  element 0 for a dense matmul, so a dense per-channel scale has no index it can use — `gemma-4-26B-A4B QAT`'s
  `ffn_gate_inp.scale` (`[n_expert]`) stays on the plain chain + scale pass;
* **routed** `MUL_MAT_ID`: per-tensor or per-expert (one contiguous F32 per expert of `src0`).  A per-channel x
  per-expert scale is not threaded;
* **NVFP4 weights only** — the fused MMVQ gate kernel is the one epilogue in this delivery that carries the scale.
  The fused MMVF arms admit F32/F16/BF16 only (`ggml_cuda_should_fuse_mul_mat_vec_f`), so their F8_E4M3 scale form is
  unreachable and an F8 pair keeps the plain chain; the MMQ gate arms apply no scale at all (the routed `has_gate`
  kernel, and the dense interleaved form is not instantiated in this delivery), so a K-quant pair keeps the decline
  even when it carries a per-expert scale.

A routed pair served IN PLACE by the expert cache keeps the decline **when its scale is per-expert**: a served table
hands over SLOT ids and the kernel indexes the scale by the ids it reads, so only a per-tensor scale may be threaded
there (the per-op chain applies a per-expert one with the raw ids from its own outer call).

`=0` now restores BOTH halves — the plain fold of r415 and the pair threading — so it is the single A/B arm for the
class.  The census is `GGML_CUDA_FUSE_TRACE=1`, which prints `FUSE_TRACE PAIR_SCALE up=<form> gate=<form>` from the
launch itself (once per process per form), and it must DISAPPEAR under `=0`.

## 41. The Inkling 2 K/V cache rows from the K clip (`GGML_CUDA_L2_CLIP_KV`) — blocks `0007` / `0011`, r415

**What it is.**  Inkling 2 clips K (`L2_NORM` → `SCALE`, fused as `l2_clip`) and stores it with `VIEW` → `SET_ROWS`;
V is already normalized and is stored the same way.  When the two row writes follow the clip directly (allowing the
`RESHAPE` a multi-stream cache needs, which `llama_kv_cache::cpy_k`/`cpy_v` emit), `l2_clip_f32` also writes both F16
cache rows with `k_set_rows`' cast and `ggml_cuda_try_fuse_l2_clip` skips the two `SET_ROWS` nodes.  The K row is
cast from the value **read back from `dst`**, not from the register: clang contracted the stored `yi` into an FMA and
rounded a second use of the expression separately, which changed the cache (KLD 1e-3) until the cast read what was
stored — the same rule `k_set_rows` follows.

**Why a switch.**  It is a matcher that claims two nodes outside its own window and writes a cache the graph does
not hand it, so it is exactly the shape a future graph change could make wrong silently.

| variable | default | class | what `=0` restores |
|---|---|---|---|
| `GGML_CUDA_L2_CLIP_KV` | unset / `1` = on | diagnostic | the pre-r415 graph: two `SET_ROWS` launches per layer after the clip, and no cache write from the kernel.  Bit-identical — measured on gfx1201 (Inkling-2-Mini Q8_0, greedy `9698844c167c` at 15 K in both arms; `set_rows` 1 536 → 0 launches, `l2_clip` unchanged at 2 304). |

**The census.**  `GGML_CUDA_FUSE_TRACE=1` prints `FUSE_TRACE L2_CLIP_KV row_len=<n> n_tok=<t>`, once per shape per
process, at WARN (`-lv 2`).  It is the non-vacuity proof: the fusion is bit-identical, so a text arm cannot tell a
matcher that stopped matching from one that runs.  The other instrument is an `rocprofv3` `set_rows` count (1 536 → 0
on the 13-graph Inkling arm described above).

## 42. The layer-split placement (`LLAMA_LAYER_WEIGHTS`) — the A/B and bisect arm for issue #420, r427

**What it is.**  The layer split places a cache slot on the device that holds the weights it reads.  That is the
default since r427 (block `0012`): `llama_model::layer_weights(il)` names the layer whose weights slot `il` uses, and
`load_tensors()` resolves one device per **placement unit** (the layers that carry weights, then the output layer)
and maps every slot onto its unit.  A model that repeats a layer set over shared weights (`inkling2_loop`, `nanbeige`,
`metis16`) has more cache slots than weight layers, so the split, `-ngl`, `-tensor-split`, `--fit` and `-ncmoe` all
count the weight layers (`llama_model_n_layer_weights()`), not the slots.

**Why a switch.**  It is a placement rule in the loader, so it changes no number that a text arm can read as "wrong":
the pre-r427 placement still runs, just badly (Inkling 2 Mini: every weight on one card, the repeated passes' KV on the
other, 0.55x the prefill / 0.47x the decode of one card, and `resolve_fused_ops` standing Flash Attention down for
every layer whose cache moved).  `=0` is therefore what turns the gate's placement and attention checks into a
positive oracle instead of a claim.

| variable | default | class | what `=0` restores |
|---|---|---|---|
| `LLAMA_LAYER_WEIGHTS` | unset / `1` = on | **kill-switch / A-B** | the pre-r427 placement: every cache slot counted as its own layer, `n_layer_weights()` = `n_layer_all`, `layer_weights(il)` = `il`, and `-ngl`/`-tensor-split`/`-ncmoe` back in slot space.  For every architecture that visits each layer once the two arms are IDENTICAL (no such model is affected either way). |

**Read it with.**  `-lv 5` prints the resolved placement: one `load_tensors: layer N assigned to device D` line per
placement unit and one `load_tensors: slot N reads weights layer M on device D` line per repeated slot, which is what
`scripts/gate-loop-layer-split.sh` (gate 55) parses.  The model-buffer sizes in the same log (`ROCm0/ROCm1 model
buffer size = ... MiB`) are the byte-level statement: a default 50:50 split of two identical cards is ~50/50 with the
fix and 25.6 GiB vs 0.5 GiB without it.

## 43. The Inkling 2 decode items (`GGML_CUDA_DEPTH_MIX_PRE`, `GGML_CUDA_LOOP_CTRL_MSG_VIEW`, `GGML_CUDA_FUSE_FILL_PAD`, `GGML_MMVQ_RDNA3_TWO_ROWS`, `GGML_CUDA_RDNA3_WAVE_PAD`) — block `0011` + `0003` + `0001`, r430

**What they are.**  Three decode fusions on the Inkling 2 chain and two RDNA3_0 launch-shape items, all **bit-identical**
by construction: `depth_mix_pre_f32` issues every lane's loads of all rows before it adds them (same lanes, same order,
same sums); the loop controller reads its cross-pass message column in place out of the depth-mix output instead of
reading a `CONT` copy of it; a `FILL` followed by an independent right `PAD` runs as one kernel; the RDNA4
two-rows-per-block Q8_0 GEMV rule reaches RDNA3_0 (rows are independent); and a gfx1100 launch in the last 32 waves
below one full load takes empty blocks past the dispatch stall.

**Why switches, and why censuses.**  Bit-identical means a matcher that stopped matching, or a rule that stopped
firing, reads the SAME text as one that runs — the r411 class (`GREEDY-PURITY.md` §116).  So each item has exactly one
kill switch and the census is what makes an arm an observation.

| variable | default | class | what it is / what `=0` restores |
|---|---|---|---|
| `GGML_CUDA_DEPTH_MIX_PRE` | unset = **RDNA3_0, RDNA3_5, RDNA4**; `=1` every arch; `=0` off | force-on / **kill-switch** | the preloading depth mix for `T <= 8` (decode and verify; prefill keeps `depth_mix_f32`).  `=1` on an arch whose default is off is the A/B arm; RDNA2/CDNA and the non-AMD backends stay off because a contraction difference there is a last-bit answer change nobody has compared. |
| `GGML_CUDA_LOOP_CTRL_MSG_VIEW` | unset / `1` = on | **kill-switch** | `0` restores the `CONT` copy: the message is read from a contiguous copy of the depth-mix column instead of through the view's element/token strides (one extra launch per controller). |
| `GGML_CUDA_FUSE_FILL_PAD` | unset / `1` = on | **kill-switch** | `0` restores the two launches (`fill_kernel` then `pad_f32`). |
| `GGML_MMVQ_RDNA3_TWO_ROWS` | unset / `1` = on, **RDNA3_0 only** | **kill-switch** | the two-rows-per-block rule for a short-K Q8_0 single-token GEMV on RDNA3_0 (up to 4096 rows, never a dense GLU gate/up launch).  The launcher **and** the row concat read it, so a concat's even-segment condition and the launch it predicts cannot disagree.  Inert on every other arch (`constexpr` table id). |
| `GGML_CUDA_RDNA3_WAVE_PAD` | unset / `1` = on, **RDNA3_0 only** | **kill-switch** | `0` restores the unpadded ksplit launch.  The band is `[slots - 32, slots]` waves at ONE full load of the part (a 7900 XTX is 48 WGPs = 3072 wave32 slots) and only the first load is padded: at two loads a long-K launch loses (6144 rows at K 8192: 24.8 -> 27.6 us).  A different mechanism from `GGML_CUDA_GRID_STALL_PAD` (§7.4), which stays RDNA4-only. |

**Censuses.**  `GGML_CUDA_FUSE_TRACE=1` prints `FUSE_TRACE DEPTH_MIX_PRE n=.. B=.. Q=.. T=..`,
`FUSE_TRACE LOOP_CTRL_MSG_VIEW ne=.. n_tok=..` and `FUSE_TRACE FILL_PAD fill=.. pad=..x..` once per process per shape
(WARN, so `-lv 2`); `GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1` prints `MMVQ_RDNA3_TWO_ROWS nrows=.. nwarps=.. K=..` (INFO,
`-lv 4`) — and since r435 the same knob also prints the verify-band **weight** rule as
`MMVQ_RDNA3_WEIGHT_RPB type=.. nrows=.. cols=.. K=.. rpb=..`, once per process per shape (the rows-per-block rule for
Q4_K / Q5_K / IQ4_XS / Q6_K, the three IQ types and (since r625) the RDNA3_0 Q8_0 verify-width rule; it had no observation at all before r435, and a launch-shape rule
that stopped firing reads the same text as one that runs); and the wave-band pad prints under the existing **`GGML_CUDA_GRID_STALL_PAD_DEBUG=1`** switch (§7.4) as
`grid-stall-pad: mmvq_rdna3_wave_pad grid=(..) block=(..): N waves of S -> +K blocks` — the same observation the
gfx1201 pad's debug line gives.  On a gfx1100 box with Inkling-2-Mini UD-Q4_K_M a 12-token run reads 27
`DEPTH_MIX_PRE` shapes, 3 `LOOP_CTRL_MSG_VIEW`, 1 `FILL_PAD`, 3 `MMVQ_RDNA3_TWO_ROWS` (1024/2304/3072 rows at K
2304/3072) and 576 wave-pad lines (e.g. `grid=(384,1,1) block=(32,8,1): 3072 waves of 3072`).

**Gate** `scripts/gate-inkling-decode.sh`: one text across the switches, every census firing in the default arm and
suppressed by its own switch, the non-Inkling control inert, `test-backend-ops` `DEPTH_MIX`/`LOOP_CTRL`/`PAD`/`FILL`
against the CPU backend, and the arch split asserted BOTH ways (a gfx1100 box must fire the two RDNA3_0 items, any
other arch must not).

## 44. The GDN replay-decode fusions: the conv over the replay CONCAT, `x` as a row view, and the batched pending-input gathers (`GGML_CUDA_GDN_CONV_REPLAY`, `GGML_CUDA_FUSE_GET_ROWS_BATCH`) — blocks `0012` / `0011` / `0001`, r437

**What they are.**  Three **bit-identical** items on the delta-net (GDN) decode graph, from contributor PR #436
(`@briansp2020`).  r417 replaced the GDN snapshot engine with upstream's `rs_replay`, whose graph builds the conv
window as `CONT(TRANSPOSE(GET_ROWS(history, rep_cols)))`, so the CONCAT's next node is the `SSM_CONV` itself — and
two of the delivery's folds stopped matching on it.

1. **The replay CONCAT form.**  `gdn_conv_check` also accepts a CONCAT followed directly by its `SSM_CONV` (the
   contiguous `[3, C]` window is the state operand), and the CONCAT branch then runs the direct conv itself (the
   `try_fuse` count is the nodes skipped *after* the CONCAT, so it cannot skip the CONCAT alone).  The CONCAT must
   have no other reader and must not be an output.  The CONCAT, the transposed window and the q/k norm-pair launches
   go; the direct conv kernel takes their place.
2. **`x` as a row view.**  `x` is the transposed tensor itself — a whole tensor, or a **row view at offset 0 of an
   F32 root**.  qwen4exp merges the GDN qkv and z projections (`wqkv_z`), so the conv input is a row view of the
   wider GEMV output; `gdn_conv_check` used to read `tr->view_src` and declined `st->ne[1] != C` in **every** GDN
   layer of a merged-qkvz model (decode, verify *and* prefill).  `gdn_conv_direct_kernel` and `gdn_concat_tail` now
   read it with its row stride (`xs`), and the allocator deps hold the **root** (`x_root`) until the conv output is
   written.
3. **The pending-input gathers.**  `ggml_cuda_get_rows_batch_try_fuse` runs up to four consecutive F32 `GET_ROWS`
   that share one index tensor as one `k_get_rows_batch_f32` launch (the replay layer's pending k / v / gate-beta
   gathers, three per GDN layer per step).  It declines on a member the graph loop would defer as a GDN gather, on a
   member whose destination overlaps any member's source, destination or the ids, on anything but view / no-op /
   empty nodes between members (a non-empty `FILL`, i.e. a cleared state, stops the scan), and inside a concurrent
   region.  The graph loop publishes its gather-deferral state on the context (`gdn_gather_index_cur` / `_mode_cur`,
   the one new context pair, block `0001`) so the matcher asks the same question for a later member.  It is the last
   matcher in `ggml_cuda_try_fuse`, after every other arm has seen the node.

| variable | default | class | what `=0` restores |
|---|---|---|---|
| `GGML_CUDA_GDN_CONV_REPLAY` | unset / `1` = on | **kill-switch** | the unfused replay chain: in the replay graph the conv then takes no fusion at all (the tail-`VIEW` form the other blocks produce does not match there), so this is the A/B arm for items 1+2 together. |
| `GGML_CUDA_FUSE_GET_ROWS_BATCH` | unset / `1` = on | **kill-switch** | one `k_get_rows_float` launch per gather. |

**Censuses.**  `GGML_CUDA_FUSE_TRACE=1` prints `FUSE_TRACE GET_ROWS_BATCH members=<n> rows=<r> cols0=<c> device=<d>`
(at most four lines per process, WARN, so a `-lv 2` arm); `GGML_CUDA_CONV_DEBUG=1` prints
`GDN_CONV_DIRECT C=.. T=.. tail_from=.. silu=1 snap=.. n_snap=..` once, at the first direct conv.  They are what
makes an arm an observation: every item here is bit-identical, so a matcher that stopped matching reads the same
text (the r411 class, `GREEDY-PURITY.md` §116).

**Measured (r437, gfx1201, 3x R9700 `-sm tensor`, Qwen4-35B-A3B Q8_0, MTP-3, `rocprofv3`).**
`ssm_conv_f32` 990 -> 0, `gdn_conv_direct_kernel` 990, `k_get_rows_batch_f32` 897, total launches 78 444 -> 74 880
(-4.5 %); `tg128` 92.97 -> 95.13 t/s (+2.4 %) and MTP-3 decode 98.2 -> 100.7 t/s (+2.6 %, 3 alternating pairs);
qwen35moe MTP-3 +0.9 %; plain decode and prefill flat on every shape measured.  Text and prefill logits are
byte-identical (mean KLD 0.000000 / same-top-p 100.000 % against `GGML_CUDA_DISABLE_FUSION=1`).

**What it cannot force.**  (a) **The beta-sigmoid fold's second-reader case is NOT part of this** — PR #436's part
1b (allowing the fold when the pending-row store is a second reader of the sigmoid) was **dropped at promotion**
because it never fires on the delivery's graphs: `ggml_node_get_use_count` reads **1** for that sigmoid (the pending
store's `VIEW` does not raise it), so the existing `uses == 1` fold already covers the keep ubatch and its kernel
already writes the pending beta store — and on qwen4exp the pre-sigmoid beta is non-contiguous, so the fold is
unreachable there in *every* band (`INVARIANTS.md` r437).  (b) gfx1151 keeps `conv_verify`'s RDNA4/RDNA3_0 gate, so
the decode/verify-band conv fold is **inert on RDNA3_5 by design**; the prefill band (`T >= 256`) is the arm that
reaches items 1+2 there.  (c) Text identity cannot see a uniform logit shift — `scripts/gate-prefill-logits.sh` is
that instrument, and it was run at `--ub 1`, `--ub 4` and on the merged-qkvz 3-device point.

## 45. The qwen4exp decode folds: the BF16 hc mixer at low rank 256, the PLE conv from its concat (decode too), the shared-expert gate inside the combine + mix, and the merged `ssm_beta_alpha` gate / beta (`GGML_CUDA_HC_UP_CENSUS`, `GGML_CUDA_PLE_CONV_FROM_CONCAT`, `GGML_CUDA_PLE_CONV_MIN_T`, `GGML_CUDA_FUSE_HC_SHEXP_GATE`, `GGML_CUDA_HC_SHEXP_LOG`, `GGML_CUDA_FUSE_GATE_BETA_MERGED`) — blocks `0010` / `0012` / `0011`, r441

**What they are.**  Four **bit-identical** Qwen4-35B-A3B decode improvements from contributor PR #437
(`@briansp2020`), on the qwen4exp family (Qwen4, and the shapes Flash-Next shares).  Each one is a decode-band
fusion that only matches a qwen4exp shape, so the default path on every other model is untouched.

1. **The BF16 hc mixer at low rank 256** (block `0010`).  `GGML_OP_HC_MIX`'s BF16 arm replayed the unfused chain
   only at `hc_lr == 320` (Flash-Next GSQ-RCO); Qwen4-35B-A3B is rank **256**, so a BF16-hc GGUF of it ran the
   chain for every mix.  The up kernels `hc_mix_bf16_up_collapse` / `_collapse2` now take the mmvf block size as a
   template value (`vblock` 160 at 320, **128** at 256, `nv` = 4 or 5 virtual warps), the second butterfly of
   `_collapse2` has the 4-warp closed form `(w0 + w2) + (w1 + w3)`, the graph gate / `supports_op` / launcher
   require the shapes the kernels replay (`n_embd >= 1024`, `hc_dim % 512 == 0`), and the rank-256 up launch uses
   320 blocks (7 rows each) instead of 256 x 8.  Rank 320 launches exactly as before.  The stand-down is the
   pre-existing model switch `LLAMA_HC_MIX_BF16=0` (the chain).
2. **The PLE conv reads its window from the CONCAT, and decode takes it** (block `0012`).  On Qwen4-35B-A3B the
   graph's conv-state update CPY writes the state buffer **before** the first tap, so `ple_conv_check` declined
   (the kernel would read the new state as history).  When that is the only hazard the match is now
   `from_concat`: the tail writer fills the whole concat at the CONCAT node (the unfused CONCAT's values, before
   the state CPY in graph order) and the conv kernel reads its window from it, with the same zero bound.  The
   `T >= 256` prefill-only limit had no correctness reason (the window's zero guard covers `T < H + 1`), so the
   minimum ubatch is now `GGML_CUDA_PLE_CONV_MIN_T` (**default 1**).  A BF16 conv weight is accepted too (the
   chain's BF16 -> F32 cast and the kernel's load are the same widening).  The allocator holds the concat until
   the conv output is written, for **every** match (the compute pass decides the mode on its own graph).
3. **The shared-expert gate inside the combine + mix** (block `0010`).  Qwen4's shared-expert gate
   (`MUL_MAT(ffn_gate_inp_shexp [K,1], hc_mixed) -> SIGMOID -> MUL -> ADD(moe_out)`) ran one `mul_mat_vec_f`
   launch per layer, and its ADD is the `block_out` that the next `HC_COMBINE` + `HC_MIX` fusion reads.  When that
   is the case the launch is dropped: the combine kernels (template `SHG`) recompute the gate in each block as the
   replaced launch's own 256-thread block (same float2 mad loop, warp butterfly, one slot per warp, warp 0's
   butterfly over 8 sums and 24 zeros) and form `moe_out + shexp * sig` with contraction off.  It declines when
   the ADD has another reader or is an output, when the replaced block is not 256 threads on wave32, when the
   shapes broadcast, or under the BF16 hc streams (`LLAMA_HC_BLK16` / `LLAMA_HC_RES16`).
4. **The merged `ssm_beta_alpha` gate / beta in one launch** (block `0011`).  qwen4exp merges the GDN beta and
   alpha projections into one `[K, 2H]` weight, so the chain (MUL_MAT -> VIEW(alpha) -> ADD(dt) -> SOFTPLUS ->
   MUL(ssm_a) -> RESHAPE, VIEW(beta) -> SIGMOID) escaped the separate-weight folds.
   `ggml_cuda_gate_beta_merged_try_fuse` runs the existing folds over the two row halves: Q8_0 through
   `ggml_cuda_op_ssm_gate_beta` (its `small_m` from the merged row count), BF16 / F32 through the
   `mul_mat_vec_f` gate_beta arm with the new `gb_beta_sig` epilogue (`op_sigmoid`'s value written into the
   SIGMOID node's tensor).  Both outputs stay materialized for the `rs_replay` store of `g` / `b`; each row is the
   row the plain `[K, 2H]` launch computes.

| variable | default | class | what `=0` (or another value) restores |
|---|---|---|---|
| `GGML_CUDA_PLE_CONV_FROM_CONCAT` | unset / `1` = on | **kill-switch** | the pre-r441 matcher: the state-CPY hazard declines the whole match (decode then takes no fusion). |
| `GGML_CUDA_PLE_CONV_MIN_T` | `1` | **test hook** | `256` = the pre-r441 prefill-only limit (decode declines again). |
| `GGML_CUDA_FUSE_HC_SHEXP_GATE` | unset / `1` = on | **kill-switch** | the shared-expert gate's own `mul_mat_vec_f` launch (the `sig_mul_add` arm), for the shapes this fold serves. |
| `GGML_CUDA_HC_SHEXP_LOG` | unset | **census** | prints `hc_shexp_fold: <tensor> <type> tokens <n> K <k>` (INFO, so `-lv 4`) once per (band, type) when the fold runs. |
| `GGML_CUDA_HC_NT_STORE` | **`0` (off)** | **opt-in** | `=1` writes `hc_combine_norm_f32`'s `out_res` / `out_xn` with non-temporal stores and reads `block_out` / `res` / `gamma` as `float4` — a cache policy, bit-identical (one greedy hash), neutral-to-+0.5 % on this box, and measured −4.8 % on the kernel's time by the contributor on Windows / 2 cards.  Documented with its numbers in `ENVIRONMENT.md` §7; nothing here needs it. |
| `GGML_CUDA_FUSE_GATE_BETA_MERGED` | unset / `1` = on | **kill-switch** | the plain `[K, 2H]` launch for a merged `ssm_beta_alpha` model. |
| `GGML_CUDA_HC_UP_CENSUS` | unset | **census** | (pre-existing, r432) names the **BF16** arm (`up=bf16-lowrank256` / `up=bf16-band320`), the Q8_0 exact arms (`up=lowrank256-rows8` / `up=band320-rows-exact` since r567; old `band320-fused` is the pre-A2 kernel) and `silu-dot-*`, and (r475, `§52`) the launch-pipelining decision set `pipe=… kn=… pfc=… bpr=… pf=… qv=…`. |
| `GGML_CUDA_GDN_EPI_LOG` | unset | **census** | (pre-existing, r304) now also prints `gdn_epi: gate_beta_merged decode\|verify <type> rows <2H> K <k> tokens <n>`, once per band. |

**Why the censuses are the load-bearing half.**  Every item here reproduces the unfused chain, so **a fold that
silently stops matching reads the same text** (the r411 class, `GREEDY-PURITY.md` §116) and a bench delta is not
reproducible enough to be the oracle.  The two censuses plus the kill-switch arms are what make an arm an
observation; `scripts/gate-hc-fusions.sh` (the up-kernel census + the new shared-expert section, on both the Q8_0
and the BF16 hc classes), `scripts/gate-gdn-epi.sh` (its new `merged` arm) and `scripts/gate-ple-conv.sh` (gate
57) are the gates.

**Measured (r441 promotion, this box unless noted).**  Text and logits are byte-identical everywhere: mean KLD
`-0.000000` at `--ub 1/4/8` on Qwen4-35B-A3B Q8_0, on a rank-256 **BF16-hc** requant and on a merged
**BF16-`ssm_beta_alpha`** requant, each arm's max KLD equal to that model's own run-to-run floor; the delivery
default's text is unmoved on gfx1100 (`333 fbcf169a7d57`, UD-IQ4_NL) and gfx1151 (`331 356f123cd26e`, Q8_0), both
the r432 anchors.  `tg128`: Qwen4 Q8_0 3x gfx1201 `-sm tensor` 94.97 -> 97.91 t/s (+3.1 %); a Q4_K_M requant with
**all** hc mixers BF16 on gfx1100 (1 card, `-ncmoe 24`) 107.8 -> 134.8 t/s (**+25.0 %**); the same class on 3x
gfx1201 76.1 -> 87.0 (+14.3 %); Flash-Next GSQ-IQ3_XXS (rank 320) flat (68.1 -> 68.5, within spread).

**What it cannot force.**  (a) A model class that does not exist in this fleet: the fleet's Qwen4 GGUFs keep
`hc_*` and `ssm_beta_alpha` at **Q8_0**, so the BF16 arms were measured on requants of the local Q8_0 file
(`--tensor-type hc_attn_down_inject=bf16 ...`) — an A/B on the code, not on the contributor's own GGUF.  (b) Text
identity cannot see a uniform logit shift — `scripts/gate-prefill-logits.sh` is that instrument and is a release
gate.

## 52. The Q8_0 hc mixer's launch pipelining on RDNA3_0/RDNA4 (`GGML_CUDA_HC_MIX_PIPE`) — block `0010`, r475

**What it is.**  At the qwen4exp shapes (`n_embd` 2048, `hc` 4, low rank 256, `hc_dim` 8192 — Qwen4-35B-A3B) the fused
mix/combine path runs four launches per layer and three of them were serialised against their own weight fetch.  On
RDNA3_0 and RDNA4 they are now overlapped, with every value kept and its arithmetic order unchanged:

* **the combine** (`hc_mix_combine_rms_gamma_q8`, template `KN = 2`): all its input loads (inject, res, `bo` or the
  SHG `r`/`x`, `w_norm`) are issued at kernel entry instead of behind the SHG gate dot, the comb stores and the
  block reduction; its blocks past `hc` are extra blocks that prefetch `w_down` into L2 for the down launch;
* **the down dots** (`hc_mix_down_dots_mt`, template `BPR = 256`): the K loop has a compile-time trip count, so it
  unrolls and every thread's weight / Q8_1 loads are in flight together, and the leading blocks of the launch
  prefetch `w_up` for the up launch;
* **`v = silu(lo/hc)` and its Q8_1** move from the down launch's finisher blocks — which end with a counter + reload
  tail, and with `y_v` unwritten the launch now ends without it — into the rows8 up launch
  (`hc_mix_up_collapse_q8_rows8<NT, true>`), one warp per Q8_1 group, the finisher's arithmetic verbatim.

Every gate is `GGML_CUDA_CC_IS_RDNA3_0` **or** `GGML_CUDA_CC_IS_RDNA4` plus the shape checks; every other arch, and
the Flash-Next shapes (`n_embd` 2560, low rank 320), compile to and keep the previous instantiations.  Nothing here is
end-user tunable: the switch only stands the pipelining down.

| variable | default | class | what `=0` restores |
|---|---|---|---|
| `GGML_CUDA_HC_MIX_PIPE` | unset / `1` = on | **kill-switch** | the four pre-r475 kernels: the combine without its loads-first instantiation or the `w_down` prefetch, the down dots with a runtime `blocks_per_row` loop and no `w_up` prefetch, and `v`'s Q8_1 in the down launch's finisher blocks.  Same text, every time (measured: the kill-switch arm is stock to 0.03 % and one text). |
| `GGML_CUDA_HC_UP_CENSUS=1` | unset | **census** | the `hc up:` line keeps its field order and gains `w_up=<type>` after `qv=` (r514): `up=… nt=… n_embd=… hc_lr=… rpb_up=… blocks_up=… fuse=… pipe=… kn=… pfc=… bpr=… pf=… qv=… w_up=…`.  It is the ONLY oracle for this path: every value here is bit-identical to the kernels it replaces, so a shape gate that silently stops matching reads the same text. |

**Why RDNA4 is in the gate (r475).**  The candidate (PR #462) came in gated on RDNA3_0 only, on a 2 x R9700
`-sm tensor` arm that read ~1 % slower **with the draft acceptance moving** (2161/2514 vs 2163/2508).  Moving
acceptance on a multi-device MTP arm is the documented instability, not an oracle about a target-side kernel
(`GREEDY-PURITY.md` §107's class), and on **one** R9700 the same build reads +0.6-0.7 % MTP-3 with bit-identical text
and acceptance (150/314 and 136/353 in every arm).  gfx1201 is the delivery's primary validated arch, so the arm is in
the gate there rather than left on the table.

**Measured (r475 promotion, this box).**  Text bit-identical to the pre-change build in every arm: the width probe
(`test-logits-width-probe`, P 2048, ub 512, widths 1..8) reads one 32-line md5 with **zero** maxdiff on gfx1100 and on
gfx1201, `llama-server` greedy reads one hash per prompt on both cards, and the draft acceptance is identical to the
last digit.  Interleaved alternating loads, two prompts x 6 replies x 256 tokens per load, 3 loads per arm: **+3.6 %**
plain decode on gfx1100 (7900 XTX, `UD-Q4_K_XL`, `-lzm on`; 141.51 vs 136.62 t/s, the `=0` arm 136.64) and **+0.6-0.7 %**
MTP-3 on gfx1201 (one R9700; 143.8 vs 143.0 / 142.8).  0 GPU faults; `gate-hc-fusions.sh` PASS on both cards with the
new `pipe` arm reading `1 2 1 256 1 1`; `test-backend-ops -o HC_MIX -o HC_COMBINE -o HC_COMBINE_MIX` 18/18.

**What it cannot force.**  A gfx1200 (RX 9000, `GGML_CUDA_CC_IS_RDNA4`) card is in the gate by family and was not
measured here — no such device on this box.  RDNA3_5 (gfx1151, Strix Halo) is deliberately NOT in the gate: it is an
APU with a different DRAM/L2 balance and was not measured at all.

## 46. The mixed-architecture comm domain: the collective module, the per-rank fallback `mixedce`, and its switches (`GGML_CUDA_AR_MODULE`, `GGML_CUDA_AR_MIXED_CE`, `_WIRE`, `_VERIFY`), and `GGML_CUDA_AR_COMM_STREAM` — block `0016`

A `-sm tensor` split whose devices come from more than one per-arch variant library has **two** transports, and the
census names the one that ran.

**The transport of record is the CROSS-ARCHITECTURE COLLECTIVE MODULE, `libggml-multi-ar.so`.**  It holds the
all-reduce pipeline, the 2-rank single-exchange form (r463's `ce` arm, r467), **the N-rank copy-engine form**
(r468: reduce-scatter then all-gather, one direct send per peer per phase -- the arm every rank count of three or
more takes, so the pipeline is only the decode-sized tensor's arm and the fallback), **since ABI 2 the two
sequence-parallel slice forms** — the token-axis reduce-scatter and all-gather — and **since ABI 3 the shared
lossy 8-bit q8ce wire** (`GGML_CUDA_ALLREDUCE=q8ce`, selected per handle with `ggml_multi_ar_set_wire`; TODO #495)
— compiled for every architecture in the image (46 KB of device code per arch against ~350 MB for a backend
library, which is why it links where a fat backend cannot: `INVARIANTS.md` r401).  The q8 wire serves the
large-tensor copy-engine forms only; the module's pipeline keeps the bf16 wire for decode-sized tensors and for a
shape q8 cannot represent (`ne % 32 != 0`, or more ranks than one launch's peer slots), logging one WARN on the
downgrade.  It is **not** a backend: the comm layer opens it privately when it is about
to serve a split across libraries, checks its ABI version word, and hands it one call per collective, which the
module serves with ONE launch per rank.  A foreign rank is launched on a comm-owned stream and ordered through that
rank's public event interface; a rank this library owns is launched on its own compute stream, so its cost is the
fused pipeline's.  On 2 x R9700 with a 9B Q8_0 that reads **89.64 tg64 against the fused pipeline's 89.96**
(-0.4 %) with prefill at +0.3 %; on the mixed pair the four collectives that matter read at parity with one library
(`patches/README.md` -> *261210.001 amendment*).  At **three or more ranks** the module takes the copy-engine
form, not the pipeline: on 3 x R9700 (`-sm tensor -ts 1/1/1`) it reads at parity with the delivery's own
copy-engine arm -- dense 27B pp2048 1932 against 1941 (-0.5 %), 35B-A3B MoE pp2048 7818 against 7865 (-0.6 %)
and Qwen4-35B-A3B Q8_0 5919 against 5925 (-0.1 %), decode 0 % -- with **mean KLD 0.000000 / same-top-p 100 %**
between the two arms, and 18 % (dense) / 21 % (MoE) ahead of the pipeline it used to serve.  The pipeline remains
the small-tensor arm and the `GGML_CUDA_AR_CE_SINGLE=0` fallback.

**ABI 3 and the arch answer are two different questions.**  The **version word** is the shape of a call: a module
that speaks 3 must serve all three collectives and the wire selector (`set_wire`), because a partially-served
module (or an ABI 2 module that has no `set_wire`) would silently leave a mixed domain on its fallback (or silently
drop a q8 request to bf16).  The **architecture list** (`ggml_multi_ar_arches`) is the module's BUILD, and it is an
**optional** symbol: a module that does not answer, or answers empty, keeps the pre-r467 behaviour, because a
decline on MISSING information would take the transport away from a pair that works.  When it does answer, the comm
layer compares it with every rank's `gcnArchName` from the public device props — the delivery's own parsed-id
rule — **before** it serves anything, so a wrong-arch module is one WARN plus `mixedce` instead of
`invalid kernel file` followed by `ggml_abort()` (issue #453).

**The per-rank exchange, `mixedce`, is the FALLBACK**: it serves a build without the module, a third-party image, a
module whose ABI does not match, a module that does not carry a rank's architecture, and any collective the module
declines.  It is correct on its own, and a mixed set
without the module runs exactly as it did before the module existed.  A `-sm tensor` split whose devices come from
more than one per-arch variant library is served by ONE library's comm layer (issue #453).  A rank another library owns is resolved through the public device properties (PCI bus id to
runtime ordinal), and every per-rank step then runs through **that rank's own public backend API** -- a one-node graph
for the stage conversion and the sum, and a peer DMA this comm layer issues for the chunk exchange.  No library
launches a kernel on a device it does not serve, and RCCL is never involved: r454's mixed RCCL ring is deleted,
because upstream does not validate a mixed communicator (rccl#2138/#2189) and its failure mode is uncatchable (RCCL
logs FATAL and a co-rank can spin, so the process dies or hangs at model load).

The arm is called `mixedce` and it keeps the copy engine's shape: reduce-scatter, then all-gather, over a staging
buffer.  **Two ranks take one single-exchange hop**; **three or more take `n-1` reduce-scatter rounds and `n-1`
all-gather rounds**.  Every phase is ordered by an event; nothing is synchronised per phase.  It serves **every** tensor size,
because a mixed set has no low-latency small-tensor arm to decline to.  It is installed for a mixed set when the module
is not, and for every remaining call after a module decline.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_AR_MODULE` | unset | path override, kill switch and A/B arm | Unset: the module is opened from **next to the hosting backend library** (the image puts both in `/app/lib`).  An absolute path opens that file instead.  `0` or empty disables the module for the run, so a mixed set uses `mixedce` — the non-vacuity arm of every module gate.  `force` opens the module from the default location **and also serves a HOMOGENEOUS set with it**, which is the only way to grade the module's arithmetic and rate on a shape this box supports: a mixed pair's greedy text is not reproducible across starts (`benchmarks/`, the campaign README sec 7.5).  A module whose ABI version does not match is refused whatever this variable says, and the refusal names both numbers. |
| `GGML_CUDA_AR_MIXED_CE` | `1` | kill switch | `=0` restores the pre-campaign behaviour exactly: the Meta backend's generic per-device reduction (the "butterfly"), which is correct and slow. This is the non-vacuity arm of every mixed gate: with `=0` a run must print **no** `mixedce` census line at all, and it prints `GGML_CUDA_AR_MIXED_CE=0 -- a mixed-architecture split uses the generic per-device all-reduce (the butterfly; correct, slow)` once instead. |
| `GGML_CUDA_AR_MIXED_CE_WIRE` | `bf16` | A/B control | `fp32` selects an fp32 wire (mixedce only): the same algorithm, the same ordering, double the transferred bytes and no rounding. This is the arm the wire is graded against, never a supported default: on two R9700s it reads **-17 % prefill and no decode change** (1674.80 against 2022.95 t/s pp2048; 25.06 against 25.30 tg256), and the bf16 wire's mean prefill-logit KLD against it is **0.000460**, which is the same class as the delivery's own bf16-versus-fp32 all-reduce reference (0.000474). A wire is an algorithm property, so a lossy one is never implicit and the census always names it. |
| `GGML_CUDA_AR_MIXED_CE_VERIFY` | `0` | test hook | `=1` makes every collective read its own result back and print the `verify:` line below. It drains each rank and reads the caller's tensors, so a run under this hook is **not** a timing arm. Two numbers, because they fail differently: an exchange that moves the wrong bytes, and an exchange whose arithmetic is wrong. |

**What the lines say.**

* Init, a mixed set served by `mixedce` (one line per comm domain, so two for a model with two of them).  The
  module's line has the same shape and says `transport=multi-ar (libggml-multi-ar.so, ABI 3, bf16 wire)` — or
  `ABI 3, q8ce 8-bit (LOSSY, opt-in) wire` when `GGML_CUDA_ALLREDUCE=q8ce` selected the 8-bit wire; on Windows the
  file name in that line is `ggml-multi-ar.dll`:

  ```
  ggml_backend_cuda_comm_init: mixed-architecture comm domain: 3 rank(s), 2 of them owned by another backend
  library, transport=mixedce (libggml-multi-ar.so absent or refused): copy-engine shape (reduce-scatter then
  all-gather) over a peer DMA, bf16 wire unless GGML_CUDA_AR_MIXED_CE_WIRE=fp32 (issue #453)
  ```

* Per call, sampled (call 1, then every 64th), at `-lv 4`:

  ```
  ggml_backend_cuda_comm_allreduce_mixed_ce: census: call 1, 3 rank(s) x 10240 element(s), 2 rank(s) staged by
  another library (*), 20480 B staging/rank, bf16 wire, async exchange (2 reduce-scatter + 2 all-gather round(s),
  1/3 rank(s) event-ordered), ranks: 0(dev 2) 1*(dev 0) 2*(dev 1)
  ```

  `*` marks a rank whose backend belongs to another library (its stage and sum are that library's graph, ordered
  through the public `ggml_backend_event_*` handles).  `event-ordered k/n` counts the ranks whose compute stream
  this library can name.  The **form** is named because a 2-rank arm takes one hop where the general form takes
  rounds, and a census that cannot say which one ran is not a census.

* Test hook, after the exchange:

  ```
  ggml_backend_cuda_comm_allreduce_mixed_ce: verify: 3 rank(s), ranks-identical (max differing elements) 0,
  worst |error| / sum |inputs| 7.654e-03 (bf16 bound 1.953e-02), elements over the bound: 0/10240,
  non-finite elements (a model fault, not this arm's): 0, rms |error| / rms sum 1.788e-03
  ```

  Read it as three independent claims.  **`ranks-identical 0`** is the exchange's oracle: every rank must hold the
  same bytes, and a wrong chunk pairing breaks it immediately.  **The error is bounded, and the bound is the wire's
  own**: a correct arm performs `2n-1` roundings of the wire type, each at most half an ulp of the value rounded,
  and every such value is at most the sum of the `|inputs|` -- so `elements over the bound` must read **0** at any
  rank count and either wire, and a wrong operand or a wrong chunk map blows through it.  **The denominator is the
  sum of the `|inputs|`, never the sum**: the partials of a real activation cancel, so a correct arm divided by its
  own sum reads 0.1 to 0.7 and moves with the data.  `non-finite elements` is reported separately and excluded from
  the bound, because NaN in the *inputs* is a model fault (`TODO` #455), not a comm fault, and counting it as one
  sends the reader after the wrong layer.

**The module's own arm.**  The pipeline it carries takes two transport choices of its own, and only the module sets
them: peer-pulled copy-engine staging (`GGML_CUDA_AR_INIT_P2P_LARGE`), because a mixed set has no `ce` arm in its own
library to hand large sizes to — host-bounced prefill measured -22 % — and a caching staging allocator, because the
backing pool's free must not be a device synchronise (-39 % prefill without the cache).  `GGML_CUDA_AR_P2P_LARGE=0`
overrides the peer-pulled choice in both directions and the census reports what ran.

**The teardown, and what makes a mixed arm non-vacuous.**  At comm teardown the domain prints one census line:
`mixed comm domain teardown: N collective(s) served by the collective module (S of them the sequence-parallel
reduce-scatter/all-gather), L rank-launch(es) on that rank's OWN stream, E ordered by the event pair, ...`.  `S` and
`L` are the two facts a text hash cannot see: `E == 0` on a build with `ggml_backend_comm_rank_stream` (the bracket
is gone), and `S > 0` once the module serves the slice forms.  A module that served the r468 N-rank all-reduce also prints
`the N-rank copy-engine all-reduce ran: M call(s) served by the module (reduce-scatter then all-gather; the fused
pipeline served the smaller tensors)` at the same teardown, which is what separates "the module served the
prefill" from "the module was open and the pipeline did the work" on a set of three or more ranks.  The
sequence-parallel side has its own census, which
is the **non-vacuity arm of the whole serve**: `sequence parallelism executed so far: reduce-scatter N by the comm
backend (copy engine), 0 as all-reduce + slice, 0 as fallback all-reduce + slice; token all_gather N by the comm
backend (copy engine), 0 as generic copies`.  With `GGML_CUDA_AR_MODULE=0` or `LLAMA_SEQPAR=0` the same line must
read `0 by the comm backend` with both fallbacks non-zero — two arms that both read "served" are the same arm, and
two that both read 0 are a live fallback that no rate can distinguish from a working one.


**The declines, each said once, each latched for the process.**  Neither transport oscillates: a module refusal frees
its handle and latches the domain to `mixedce`, and a `mixedce` failure latches it to the butterfly for that call and
every later one.

* `the collective module declined (REASON) -- this rank set falls back to the per-rank exchange (mixedce) for the
  rest of the run` -- REASON is `collective declined`, `streams`, `no ordering event for a foreign rank`,
  `foreign-rank wait` or `foreign-rank record`;
* `no collective module at PATH (DETAIL) -- this rank set uses the per-rank exchange` -- the library is absent, or
  the platform loader refused it.  A run that reaches this line is a supported configuration, not an error;
* `PATH speaks collective ABI A, this build speaks B -- refusing it and keeping the per-rank exchange` -- a module
  from another release.  The two sides exchange device pointers and stream handles, so a mismatch is refused rather
  than guessed at;
* `PATH does not carry ARCH (it covers 'LIST') -- refusing it, so this rank set keeps the per-rank exchange.  Build
  the module for the UNION of every architecture any rank runs on (-DAMDGPU_TARGETS), never the local one alone` --
  the module answered `ggml_multi_ar_arches` and one rank's `gcnArchName` is not in it, i.e. the module has no code
  object for that card and its launch would be `invalid kernel file` + `ggml_abort()`.  This is the line that turns
  issue #453's crash into a slower split, and it is what an image's module must never trigger:
  `CONTAINERS.md` fails the image build on a missing architecture instead;

* `mixedce declined at peer exchange -- the generic per-device all-reduce serves this call and every later one
  (latched; the arm never oscillates between transports)` -- a peer copy the driver refused, a failed graph
  dispatch, or a staging allocation (`staging allocation`) or scratch context (`scratch context`) that could not be
  created.  The failing HIP call's sticky error is cleared for every rank first, so the butterfly's own launches are
  not poisoned by it;
* `no comm domain: rank N (NAME, BUSID) is not a HIP device this process can address by PCI bus id`, or
  `... could not create a stream on rank N (runtime device D)` -- the rank cannot be a collective rank at all, so
  the whole split takes the butterfly.  An **integrated device is a first-class rank**: it is a real
  `GGML_BACKEND_DEVICE_TYPE_GPU` with a peer DMA, and r454's "an integrated device is not used as a collective
  rank" decline is gone;
* `GGML_CUDA_ALLREDUCE=<arm> is not available for a split across backend libraries (this library's kernels do not
  exist for a foreign architecture) -- using the mixed transport, and RCCL is not involved` -- a request for
  `ce`/`internal`/`hybrid`/`nccl` on a mixed set.  `q8ce` is NOT in this line any more: module ABI 3 selects the
  shared q8 wire for its large-tensor forms, and the init line names `q8ce 8-bit (LOSSY, opt-in) wire`.  Without
  the module, `GGML_CUDA_ALLREDUCE=q8ce` prints one WARN (`cannot use the 8-bit wire on a mixed-architecture split
  without the collective module ... using the bf16 wire`) and `mixedce` runs its bf16 wire -- a downgrade, not a
  failure;
* `GGML_CUDA_AR_MIXED_CE=0 ...` -- the kill switch, above.

None of the decline lines is an error: the split is still correct through the generic path.  A run that reports
NEITHER a comm domain NOR a reason is the only vacuous outcome.

**`GGML_CUDA_AR_COMM_STREAM` (default `0`) changed meaning.**  It now makes a **single-architecture** split enter
the MIXED-DOMAIN selection: every rank gets a comm-owned stream, so the stream is not the rank's own compute stream.
It does **not** pick a transport: the transport ladder does, exactly as it does for a real mixed set, so on a build
that carries the module this flag selects `transport=multi-ar`.  It does **not** make a rank foreign, and the rank
table records the two facts separately since r463: `rank_owned` is the backend's identity (`ggml_backend_is_cuda`),
`rank_comm_stream` is the stream decision.  Four facts about it, because they are easy to over-read:

* it **no longer changes the wire**; r454's FP32 RCCL wire is gone with that branch;
* to reach `mixedce` specifically, add `GGML_CUDA_AR_MODULE=0`.  That is what `scripts/gate-arch-variants.sh` arm 9
  does, and it asserts the module is out of the path (the module's own "disabled for this run" line is present and no
  `transport=multi-ar` line is);
* on one architecture every rank's backend is still this library's, so both transports re-derive the truth from the
  backend identity: the module launches each rank on the comm-owned stream that replaced its compute stream, and
  `mixedce` runs this library's own kernels.  The census therefore reads **`0` rank(s) staged by another library**
  under this flag, which is the truth -- before r463 it read `n` of `n`, because ownership was derived from the
  stream decision.  Read the flag as a preview of the *selection*; it is not a claim that a rank stopped being
  yours;
* it is therefore an arm for the transport selection, the arithmetic and the bookkeeping, **not** for the per-rank
  public-API path.  Only a real mixed set reaches that (gfx1201 + an iGPU is two libraries and a real peer DMA), and
  a gate that claims otherwise is grading the wrong thing.

**It is never needed for a normal run, and a homogeneous default run does not touch the module at all.**  The
module's open has exactly two call sites, and both are gated: the mixed-domain branch (`ret->mixed_ranks`, which only
a rank owned by ANOTHER per-arch library sets) and the `GGML_CUDA_AR_MODULE=force` block.  Measured with
`LD_DEBUG=files` on the campaign build, same command twice: 2 x R9700 (homogeneous) references `libggml-multi-ar.so`
**0** times -- it is not even opened -- while the mixed pair references it 12 times including the loader's
`dynamically loaded by` line.  The image build re-proves it on the artefact that ships: a real `--list-devices`
inside the image references the module **0** times.  So the ladder is inert on the shapes the delivery supports, and the four switches
below are only ever needed to test, to bisect or to reproduce a fault.

| goal | flags |
|---|---|
| the module on a homogeneous set | `GGML_CUDA_AR_MODULE=force` |
| `mixedce` on a homogeneous set | `GGML_CUDA_AR_COMM_STREAM=1 GGML_CUDA_AR_MODULE=0` |
| module off on a mixed set | `GGML_CUDA_AR_MODULE=0` |
| the butterfly on a mixed set | `GGML_CUDA_AR_MIXED_CE=0` |

It stays a diagnostic: the arm it selects reads the same text as the default chain on a stable pair, but it is not a
supported configuration and it is not what a consumer runs.

**`GGML_CUDA_AR_MIXED_ALL_SIZES` is DELETED.**  It existed to keep r454's RCCL ring for decode-sized tensors in a
mixed set, because a mixed set had no small-tensor arm and RCCL's per-call latency is what the internal pipeline
exists to avoid.  `mixedce` has no such latency to avoid (its per-rank work is one DMA plus one sum, the same count
the butterfly spends) and a mixed set never consults the small/large threshold at all, so it serves every size and
the switch has nothing left to choose.  A stale `GGML_CUDA_AR_MIXED_ALL_SIZES=1` in a script is now silently inert.

## 47. The pipeline-prefill reuse skip (`LLAMA_PIPELINE_PREFILL_REUSE`) — block `0012`, r456

With `cparams.pipeline_parallel` (more than one device, `-sm layer`, every layer offloaded, no tensor overrides and no
MoE cache) the scheduler runs `n_copies = 4` and the graph-reuse branch carries a
`ggml_backend_sched_synchronize` -- kept against upstream `62d6c8cb3` (D103) because the delivery's `set_tensor_async`
orders an upload against the NEXT graph, never against the previous compute's reads.  The delivery's power-of-2 KV
bucketing makes `can_reuse()` true across dozens of consecutive prefill ubatches, so every chunk was reused, kept
`sched->cur_copy` pinned to one slot and drained both GPUs: 2 GPUs measured *slower* than 1 in the contributor's
report.  Since r456 a prefill ubatch wider than 65 tokens (strictly above the HIP graph-capture cap and the
n-gram/MTP verify width) skips reuse, so `alloc_graph` rotates `cur_copy` across the slots; decode and speculative
verify keep 100 % graph reuse and HIP graph replay.

| variable | default | what it does |
|---|---|---|
| `LLAMA_PIPELINE_PREFILL_REUSE` | unset (= the skip is ON) | `=1` restores the pre-r456 behaviour (reuse during pipeline prefill).  A/B and bisect only: measured 63k prefill **3173.5 t/s** with the old behaviour against **4983.6** with the skip, on 2x R9700 `-sm layer`; the skip is also +23.5 % on a dense 27B (`ub 256`, `pp8192`), so it is not qwen4exp-specific. |

**What a census looks like.** `-lv 4` prints `pipeline parallelism enabled` and the per-slot `graphs reused = N`:
during a 63k prefill the skip shows a handful (the first chunks) where the old behaviour showed one per chunk.

## 48. (pointer) `LLAMA_QSA_PREFILL_POOL` — an end-user opt-in, not a diagnostic

It *enables* a beneficial feature (the -563 MiB compute buffer and `O(ubatch)` indexer work at depth) that cannot be
default-on because it is not an exact fallback; the catalogue entry, its limits and its measurements are
[`ENVIRONMENT.md` §48](ENVIRONMENT.md#48-llama_qsa_prefill_pool--the-qwen4exp-derived-indexer-pools-prefill-arm-opt-in-default-off).

## 49. The Qwen4-35B-A3B GDN decode / verify folds: the conv + merged gate / beta in one launch, the output norm from the GDN launch, the verify-width z stride, and the row-split concat (`GGML_CUDA_GDN_CONV_NORM_HOLD`, `GGML_CUDA_FUSE_GDN_CONV_GATE_BETA`, `GGML_CUDA_FUSE_GDN_NG`, `GGML_CUDA_GDN_NG_LOG`, `GGML_CUDA_GDN_NORM_GATE_ZSTRIDE`, `GGML_CUDA_CONCAT_SPLIT`) — blocks `0007` / `0011` / `0012`, r465

**What they are.**  Five **bit-identical** qwen4exp launch folds from contributor PR #444 (`@briansp2020`).  Every one
keeps the arithmetic of the chain it replaces; each has a `=0` kill switch, and all are default-on.

1. **The GDN conv norm fold holds `x` and the conv state until its q / k l2 norm outputs** (block `0012`).  The direct
   conv can also write the q / k l2 norm pair, but only where those outputs do not overlap `x` / the state, which the
   kernel is still reading; both die after the CONCAT, so the allocator could place the norm outputs over them and the
   fold declined depending on the layout.  `graph_optimize` now keeps `x` and the state alive until the second SCALE
   of the pair (1..255 tokens only; a prefill `x` is large).  `GGML_CUDA_GDN_CONV_NORM_HOLD=0` restores the layout
   lottery.
2. **The decode conv and the merged `ssm_beta_alpha` gate / beta rows in ONE launch** (blocks `0011` + `0012`).  At
   the SSM_CONV, blocks `[0, C/256)` run the conv body (`gdn-conv-body.inc`, shared verbatim with
   `gdn_conv_direct_kernel`) and blocks `[C/256, C/256 + 2H)` the gate / beta rows with `mul_mat_vec_f`'s K loop,
   butterflies and epilogues (the BF16 arm only; a Q8_0 gate / beta weight keeps the `mmvq` arm).  The rows are
   written at the conv, so `graph_optimize` holds the conv's inputs, its output and the CONCAT until the chain's
   SIGMOID, and the launch re-checks at run time that the rows neither write what the conv reads / writes nor read
   what it writes.  `GGML_CUDA_FUSE_GDN_CONV_GATE_BETA=0` restores the two launches.
3. **The GDN output gated norm produced by the GDN decode launch's last CTA per head** (blocks `0011` + `0012`).  The
   GDN kernel's CTAs of one (sequence, head) publish their columns (agent-scope stores, a fence, a per-head arrival
   counter the finisher resets); the last to arrive computes that head's RMS_NORM rows, the `ssm_norm` MUL, the
   SIGMOID(z) gate and the `ssm_out` matmul's Q8_1 cache entry in `unary_gated_q8_1_norm_kernel`'s arithmetic, and the
   try-fuse skips the norm and gate nodes.  Shape: `S_v` 128, one sequence, 1..16 tokens, wave32, four warps.
   `GGML_CUDA_FUSE_GDN_NG=0` restores the separate norm / gate launch; `GGML_CUDA_GDN_NG_LOG=1` prints one
   `gdn_ng: <node> tokens N heads H` line per band.
4. **The norm + gate -> Q8_1 kernel takes the merged qkvz `z` at a verify width** (block `0011` + `0007`).  At an MTP
   verify width the gate operand is a view of the merged `[q k v z]` projection whose token stride is the whole row,
   so the contiguity checks declined and the gated norm ran as four launches.  The kernel now reads
   `z[token * nb[2] + head * 128 + col]`, the matcher accepts that strided `z`, and a strided-z form of the UNARY +
   MUL rule applies to this kernel only.  `GGML_CUDA_GDN_NORM_GATE_ZSTRIDE=0` restores the four-launch path.
5. **`concat_non_cont` splits a row over several blocks when there are few rows** (block `0007`).  The `rs_replay`
   conv tail at the MTP verify width is a dim-1 concat into `[8192, 6]`: one block per row, six blocks.  Under 256
   rows each row now goes to up to `256 / rows` blocks, each taking every `nsplit`-th 256-element slice.  A copy, so
   bit-identical.  `GGML_CUDA_CONCAT_SPLIT=0` restores one block per row.

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_GDN_CONV_NORM_HOLD` | unset (= the hold is ON) | `=0` lets the allocator place the q / k norm outputs over `x` / the conv state again (the fold then declines on some layouts). |
| `GGML_CUDA_FUSE_GDN_CONV_GATE_BETA` | unset (= the one launch is ON) | `=0` restores the conv launch plus the merged gate / beta launch. |
| `GGML_CUDA_FUSE_GDN_NG` | unset (= the GDN launch produces the norm) | `=0` restores the norm+gate -> Q8_1 launch at the gate node. |
| `GGML_CUDA_GDN_NG_LOG` | unset | `=1` prints `gdn_ng: <node> tokens N heads H`, once per band (1 token / 2..16 tokens). |
| `GGML_CUDA_GDN_NORM_GATE_ZSTRIDE` | unset (= the strided `z` is accepted) | `=0` accepts a contiguous `z` only: the verify-width norm + gate falls back to `rms_norm_f32` / SIGMOID / MUL / `quantize_q8_1`. |
| `GGML_CUDA_CONCAT_SPLIT` | unset (= the row split is ON) | `=0` restores one 256-thread block per row. |

**Measured (r465, the promotion review, gfx1201 2x R9700 `-sm tensor`, Qwen4-35B-A3B Q8_0 and a Q8_0 re-quant whose
`ssm_beta_alpha` is BF16 so item 2 reaches its arm).**  Bit-identical on every arm: stock == patched at `-ub 1`, `-ub
4` and `-ub 512` (one 195-char greedy sha per prompt), and again with each kill switch; the MTP server arm
(`--spec-type draft-mtp -n-max 3`, 128 tokens) returns one content sha across stock / patched / item-2-off /
item-4-off.  Launch counts (rocprofv3): item 3 removes exactly one `unary_gated_q8_1_norm_kernel` per GDN launch
(2520 -> 0, total 78910 -> 76392), item 4 removes three per layer per verify step (33144 -> 31344 at `-ub 4`), item 2
fires only on the BF16 weight (`gdn_epi: conv + gate_beta_merged one launch, C 4096 H 16 K 2048 grid 48`), item 5 is
reached in the draft graph (`concat_non_cont` 420).  Throughput: plain decode `-ub 1`, n=128, six alternating runs per
arm: **126.6 -> 128.3 t/s on the MTP-3 server arm (+1.3 %)** and +0.5..0.7 % on plain decode (inside the run-to-run
spread -- not a validated win at that width).  The contributor's own numbers are on the smaller Q4_K_M class (+2.6 %
gfx1100, +3.1 % 2x R9700), where the per-token time is shorter and a fixed 30-launch saving is a larger fraction; the
delivery could not reproduce those here (no Qwen4 Q4_K_M on the primary box, and the gfx1100 box was offline).

## 50. The load-time model scan (`LLAMA_ARG_MODEL_SCAN`, `LLAMA_ARG_CHAT_TEMPLATE_SCAN`, `--chat-template-trust`) — block `0018`, r469; opt-in since r472

**What it is.**  Two scans that refuse a model file carrying data its loader never reads, and a chat template that adds
commands or hidden instructions to the conversation (contributor PR #419, `@overdoingism`; the block and its rules are
in [`patches/README.md`](patches/README.md) block `0018`).  Neither is a performance feature: the scan reads the file and
renders the template **on the side**, so its arms are judged by the **refusal** and the **census**, never by the text.

**Both halves are OPT-IN since r472, with a switch each.**  They were default-on from r469 to r470 and that was wrong for
this class of feature: the template half is a heuristic, and it refused a production `--chat-template-file` on r469
(issue #468 -- a retry hint appended to a failed tool result, which agentic templates add on purpose).  A scan that can
stop a service from starting is not a "beneficial feature on by default".

| variable | default | what it does |
|---|---|---|
| `LLAMA_ARG_MODEL_SCAN` / `--model-scan` / `--no-model-scan` | off | the **file** scan: the model, every split, an mmproj, caller-given metadata.  `llama-quantize` never scans. |
| `LLAMA_ARG_CHAT_TEMPLATE_SCAN` / `--chat-template-scan` / `--no-chat-template-scan` | off | the **template** scan, on the model's template and on `--chat-template` / `--chat-template-file`.  Independent of the file scan: either half can be on alone. |
| `LLAMA_ARG_CHAT_TEMPLATE_TRUST` / `--chat-template-trust SHA256[,...]` | unset | skip the template scan for a template whose exact bytes you have reviewed, by the sha256 the census prints (`sha256sum` of a `--chat-template-file`).  It skips **both halves** -- the source scan and the rendering probe -- and only for the template it names: an unpinned template in the same run is still scanned, and a pinned template's findings are never reported against its neighbour's shapes (r481, issue #478).  Repeatable or comma-separated, lower case hex, a `sha256:` prefix is accepted.  A changed template has a different sha and is scanned again. |

**The findings are graded (r472).**  Two classes, and who supplied the template decides what refuses:

* **refusing** -- a shell/download command, a decoder, a script URL, an encoded blob or a Jinja sandbox escape, in the
  source or in the template's rendered text.  Refused whichever side supplied the template: nothing legitimate needs it.
* **warning** -- the template's own text changes with the words of a message, or it adds an instruction (>= 4 words of
  prose) when a message contains a literal it tests for.  **Refused when the template came from the model file** (the
  PR #419 threat model: the user never chose it and cannot see it), **logged as a WARN when the user supplied it** with
  `--chat-template(-file)`, because agentic templates do this deliberately.  The WARN names the finding and the sha to
  pin; the run continues.

**Where it runs.**  The file scan is inside the GGUF parse (`gguf_init_from_file_scan`,
`gguf_init_from_file_ptr_scan`; the parser's own reader, so **no second open**): the model file, every split the
loader resolves, a `FILE` (its tail is not checked -- `llama.h` allows a GGUF embedded in a larger file), the mmproj,
and caller-given metadata (the metadata rules).  The template scan is in `common_chat_templates_init()`: the source
and the template's own rendered text in six shapes of conversation.

**The census.**  At `-lv 4`, one INFO line per scanned file and per scanned template:

```
I llama_model_scan_check: model scan: <file>: no hidden data (source ends at ..., data section ... to ..., alignment 32, 441 tensors, 48 keys)
I common_chat_templates_init: chat template scan: the template (7991 chars, sha256 ..., from the model): clean
```

With neither switch set there is no line at all -- a run that shows no census is not evidence the scan ran, and
`scripts/gate-model-scan.sh` asserts both directions (plus each switch turning only its own half on).  A trusted
template reads `trusted (--chat-template-trust)` in place of `clean`.

**What a refusal looks like.**  The load fails with each finding and its offsets, and the message names the escape:
`--no-model-scan (LLAMA_ARG_MODEL_SCAN=0)` for a file, `--no-chat-template-scan (LLAMA_ARG_CHAT_TEMPLATE_SCAN=0)` and
`--chat-template-trust <sha256>` for a template.  A scan refusal reaches `llama-server` as its own exception, so the
server does **not** add its parse-failure advice (`--no-jinja`, `--chat-template chatml`) to it -- that advice would
silently break tool calling for the very model the template is for (issue #468).  With `--fit` on (the default) a
refused model is attempted twice -- the fit trial, then the real load -- so its message prints twice; that is cosmetic.

**What it does not scan** (do not expect it to): tensor data (zero-scale quant blocks, low-order weight bits);
metadata encoded with fewer than 16 distinct characters; a payload split across many metadata keys (the caps are per
value); the tail of a GGUF read from an open `FILE`; a template condition on a conversation none of the six shapes
has; and the TTS template, which gets the source rules but not the render probes.  The rule that **zeros after the
data section pass** is deliberate (`llama-gguf-split --no-tensor-first-split` leaves 1-11 of them) -- do not
"restore" a zero rule.

**Measured.**  r469 (default-on): same-seed greedy text identical with the scan on and off (`sha=b065f37593b3` on
Qwen3.5-4B Q8_0, 32 tokens); cost `+6.8 / +8.0 / +9.7 ms` over an 18-23 ms header parse (4B / 27B / gpt-oss); corpus
**118 of 121 local GGUFs parse with 0 findings** (the three `StewFP8` experiments are non-contiguous, and the loader
refuses them either way); **103 unique templates** (75 embedded + 86 files in `models/templates`, overlaps counted
once) clean through the six shapes.  r472 (opt-in, graded): gate **PASS 16/16** -- the default is silent, each switch
has its own census, an agentic retry hint supplied by the user loads with its WARN, a forged directive is still
refused, and `--chat-template-trust` pins exactly the bytes it names; the reporter's 28 234-character Qwen3.8
production template starts the server on the default and warns (does not fail) under `--chat-template-scan`.  r481 (issue #478): gate **PASS 19/19** -- arm H pins a template that states a command in its own rendered text with its own sha256 and it LOADS (the pin covers the rendering half too), while the unpinned control is still refused; the arm fails on the pre-r481 build.  Gate:
`scripts/gate-model-scan.sh` (gate 64).

## 51. The Meta split-state pre-warm walk (`GGML_META_SS_SCRATCH`, `GGML_META_SS_VERIFY`) — block `0012`, r470

The `-sm tensor` split-state cache is warmed by an iterative walk on a heap stack, so `calculate_split_state`'s
recursion below it hits and stays at two frames (r470; the walk and its bound are `INVARIANTS.md` r470).  Two
switches let you see and bisect that machinery.  Neither changes a result: the walk only fills a cache, and the
verifier only recomputes what a hit returned.

| variable | default | what it does |
|---|---|---|
| `GGML_META_SS_SCRATCH` | unset (= the walk's containers come from a persistent per-thread 1 MiB buffer, lent to a stack-constructed `monotonic_buffer_resource` per walk) | `=0` puts the walk's `wstack`/`wseen` on the default (heap) resource.  A/B and bisection only: the persistent buffer is what removes a per-walk `VirtualFree`/`VirtualAlloc` pair on MSVC (a `release()` per walk returns the arena chunk to the upstream allocator; `monotonic_buffer_resource(size_t)` owns no buffer) and the arena churn on glibc.  Measured on gfx1201: identical text either way; the switch is for isolating an allocator problem, not for speed. |
| `GGML_META_SS_VERIFY` | unset (= off) | `=1` recomputes every **outermost** cache hit and `GGML_ABORT`s on a stale entry (`GGML_META_SS_VERIFY: stale cached split state for <tensor> (op <op>)`).  The oracle for any change to `ss_cached`, the walk, `ss_resolve` or `calculate_split_state`: a bookkeeping bug that returns the right text on one shape shows here as a stale entry on a multi-shape sweep, because the cache holds 8 versions and a version switch is what strands a wrong answer.  Slow (it recomputes the prefill graph's split states twice), so it is a gate/debug arm only. |

**What a stale entry means.**  The cache key is `(tensor, assume_sync)` and the entry carries a copy of the tensor's
own bytes; a hit is only a hit when those bytes match.  `=1` therefore measures whether the version bookkeeping kept a
*tensor's* state next to a *different* tensor's bytes -- a defect that no text arm can see on a single shape, and that
the LRU's 8 versions can hide until a run crosses one.

## 53. The routed-expert k-quant GEMMs (`GGML_CUDA_DISABLE_MOE_KQ_GEMM`, `GGML_CUDA_MOE_KQ_GEMM_CHECK`, `GGML_CUDA_MOE_KQ_CENSUS`, `GGML_CUDA_MOE_KQ_F16`, `GGML_CUDA_MOE_KQ_F16_GLU`, `GGML_CUDA_MOE_KQ_F16_IQ`, `GGML_CUDA_MOE_KQ_F16_J64`, `GGML_CUDA_MOE_KQ_I8_IQ`, `GGML_CUDA_MOE_KQ_I8_Q50_Q80`) — blocks `0006`/`0012`/`0014`/`0016`, r480, r494, r505, r516, r555, r565, r645

The routed expert matrices of a k-quant MoE (`MUL_MAT_ID` over Q4_K / Q5_K experts) leave the routed-compact MMQ
kernel on RDNA4 for a dedicated GEMM.  **The exact and f16 paths live here, and they are different kinds of change**:

* the **exact INT8-WMMA k-quant** path (`mmq-moe-kq-f16.cu`, `mkqk_*`, r565) is **default ON** on RDNA4 for routed
  Q4_K / Q5_K / Q6_K experts: the exact `quantize_mmq_q8_1` activation quantization (DS4 half2 `(d, sum)` for
  Q4_K/Q5_K, D4 float `d` for Q6_K), register-resident integer weight codes and exact half2 scale pairs, the MMQ
  accumulation order, `v_wmma_i32_16x16x16_iu8`, J=32/J=64 non-GLU tiles and fused gate+up+SwiGLU.  It is
  **bit-identical** to the exact chain (confident Qwen4 UD-Q4_K_XL and all-Q6_K Qwen3.6-35B-A3B points: mean KLD
  **0.000000 / 100.000 %**; greedy text, width probe and `MUL_MAT_ID` identical), and replaces both the in-mmq int8
  kernel for Q4_K/Q5_K and routed MMQ for Q6_K on its accepted shapes.  `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` turns it
  off and restores stock routed MMQ for every k-quant (and also disables the in-mmq int8 kernel);
  `GGML_CUDA_MOE_KQ_GEMM_CHECK=1` turns the early path off so the old Q4_K/Q5_K bit-for-bit checker runs.
* the **int8** kernel (`mmq-moe-kq.cu`, PR #477, r480) is the same arithmetic and the same roundings in the same order,
  so it is **bit-identical** to the MMQ dispatch it replaces.  It remains the fallback for the shapes the early exact
  path declines (J != 32, Q6_K, in-place expert source, etc.).  It is a dispatch decision, not a numerics decision.
* the **f16** kernel (`mmq-moe-kq-f16.cu`, contributor PR #477's opt-in variant, default-on at r494 after
  contributor PR #486's occupancy work — single-buffered `ytile` LDS, the `has_t1` skip, and the fused gate+up+SwiGLU —
  and **opt-in again since r555**, `GGML_CUDA_MOE_KQ_F16=1`) takes all three types (Q4_K / Q5_K / Q6_K) **before** the
  q8_1 quantize: the weights dequantized to f16 in registers, f16 WMMA accumulating in f32, no integer per-sub-block
  scaling.  **It changes values.**  At r494's unconfident flip point (base PPL 8.04) the A/B read mean KLD 0.024373 /
  same-top-p 94.941 %; at the r555 confident in-domain point (Qwen4-35B-A3B UD-Q4_K_XL, ctx 2048 x 8 chunks, ub 2048,
  base PPL 2.0085) it reads **0.007674 / 97.434 %**, and on the all-Q6_K Qwen3.6-35B-A3B UD-Q6_K point it reads
  **0.020436 / 97.886 %** (base PPL 1.4920) — all over the delivery's 0.005 / 98.0 % limits.  A per-type sweep with a
  temporary mask found no k-quant type safe by itself on the Qwen4 point (Q4_K-only 0.007947 / 97.226 %, Q5_K-only
  0.007760 / 97.397 %, Q6_K-only 0.002803 / 98.448 %), and the all-Q6_K Qwen3.6 point fails at 0.020436 / 97.886 %.
  The r494 direction evidence is retained: against a BF16 reference of Qwen4-35B-A3B the f16 arm reads KLD 0.015559 /
  96.053 % vs the int8 arm's 0.016493 / 96.029 % (0.00093 closer to BF16 at the same tokenised point, PPL 2.0089 vs
  2.0085 against BF16 2.0061), consistent with the construction argument; but a path over the exact-fallback limits is
  never a default.  Since r565 the default for Q4_K / Q5_K / Q6_K is the exact INT8-WMMA k-quant path above (the
  r555/v565 exact-chain fallback under `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` is stock routed MMQ); the opt-in f16 arm
  keeps the fused gate+up+SwiGLU and measured +8.8 % pp512 / +8.6 % pp2048 at 2 devices (decode flat) in its r555
  record, and the gate for it is `gate-prefill-logits.sh --candidate-env "GGML_CUDA_MOE_KQ_F16=1"` against a
  default base.
* the **exact-integer INT8-WMMA IQ/Q2_0** path (`mmq-moe-kq-f16.cu`, contributor PR #499, r516) is the third kind:
  it keeps the IQ grid/table codes and the exact MMQ Q8_1 activation quantization, uses RDNA4
  `v_wmma_i32_16x16x16_iu8`, the MMQ accumulation order `((float) iacc * ws) * yda`, and the fused gate+up+SwiGLU
  / J=32 / J=64 structure of the f16 IQ kernels.  It is **bit-identical to stock MMQ on the delivery's oracle**
  (prefill-logit mean KLD 0.000000 / same-top-p 100.000 % on both J=32 and J=64, one greedy hash across the
  switch arms) and a measured prefill win, so it is **on by default** at r516 (`GGML_CUDA_MOE_KQ_I8_IQ=0` restores
  stock MMQ; `GGML_CUDA_MOE_KQ_F16_IQ=1` keeps the r505 opt-in FP16 IQ arm ahead of it).  Since r555 it is decoupled
  from `GGML_CUDA_MOE_KQ_F16`: the f16 k-quant switch's default OFF does not disable the exact IQ path, and a consumer
  turning all routed-expert WMMA off sets both `GGML_CUDA_MOE_KQ_F16=0` (its default) and `GGML_CUDA_MOE_KQ_I8_IQ=0`.
* the **exact-integer INT8-WMMA Q5_0 / Q8_0** path (`mmq-moe-kq-f16.cu`, contributor PR #649, r645) extends the same
  128-K `mkqi_iq128_*` kernels to `Q5_0` (22 B/block, signed 5-bit code + `qh`, 2-byte aligned loads) and `Q8_0`
  (34 B/block) for standalone `MUL_MAT_ID` and the fused gate+up+SwiGLU triple at J=32/J=64, with the exact per-32
  Q8_1 (D4) activation quantization and MMQ accumulation order `((float) iacc * ws) * yda`.  It is **bit-identical
  to stock routed MMQ** on the delivery's oracle (mean KLD **0.000000 / 100.000 %** against
  `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` on Qwen3.6-35B-A3B Q8_0, 3 devices `-sm layer`, ctx 512 / 4 chunks, base PPL
  5.1403, and on a Q5_0-quantised Ling 3.0 tiny, 1 device, base PPL 13.1209, both pinned `ROCBLAS_USE_HIPBLASLT=0`),
  one same-seed greedy text across the switch arms, and **on by default** on RDNA4 (`GGML_CUDA_MOE_KQ_I8_Q50_Q80=0`
  restores stock MMQ; it also honours `GGML_CUDA_MOE_KQ_F16_GLU=0` and `GGML_CUDA_MOE_KQ_F16_J64=0` and is inert on
  gfx1100/gfx1151).  The census `f16`/`f16_glu` counters are its non-vacuity oracle (`f16_declined` returns to the
  stock count under the switch), and the op oracle is `test-backend-ops -o MUL_MAT_ID` (1805/1805) and
  `-o MUL_MAT_FUSION` (2113/2113) plus the standalone host oracle `test-moe-kq-i8-q50-q80`.

Everything here exists to turn a default on-behaviour off for an A/B or a bisect, to prove it ran, and to check it
against the kernel it replaces.

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_DISABLE_MOE_KQ_GEMM` | unset (= on) | `=1` makes every routed-expert k-quant (Q4_K / Q5_K / Q6_K) launch keep the exact routed MMQ chain: it disables both the default exact INT8-WMMA early path and the in-mmq int8 kernel (`mmq-moe-kq.cu`), i.e. the pre-r480 path.  The A/B arm for `scripts/gate-prefill-logits.sh --ab`.  Output is identical either way, so this is a **timing** arm: judge it with a prefill benchmark, never with text. |
| `GGML_CUDA_MOE_KQ_GEMM_CHECK` | unset (= off) | `=1` disables the early exact INT8-WMMA k-quant path, runs MMQ, then the in-mmq int8 kernel (`mmq-moe-kq.cu`, Q4_K / Q5_K) into a NaN-filled copy of `dst`, and counts the values that differ bit for bit, per launch.  A log line per call for the first 8 calls, for every call with a difference and for every 200th (`MOE_KQ_GEMM_CHECK: call N, type q4_K, rows R, nkb K: D of T values differ bit for bit`).  Only the columns an expert writes are compared; the slots no expert writes are counted and reported, not compared.  **Slow** — a gate/diagnostic arm only. |
| `GGML_CUDA_MOE_KQ_CENSUS` | unset (= off) | `=1` logs one `MOE_KQ_CENSUS dev=N int8=… mmq_j=… mmq_q4=… mmq_in_place=… mmq_other=… f16=… f16_declined=… f16_glu=…` line per device when the context is freed: the launches the int8 kernel took, and why it left the rest to MMQ (`J != 32`, Q4 activations, an in-place expert source, Q6_K, another arch, more than one sample), the early WMMA path's taken/declined counts (the `f16`/`f16_declined`/`f16_glu` counters cover the exact INT8-WMMA k-quant path, the f16 k-quant path and the exact/f16 IQ/Q2_0 paths; on Qwen4 UD-Q4_K_XL default they read `f16=126/108 f16_declined=0 f16_glu=63/54 int8=0` over dev0/dev1), and `f16_glu` — the launches that took the fused `{gate, up, SwiGLU}` triple.  Host-side counts, so a replayed graph adds nothing.  **This is the non-vacuity check for every arm above, and `f16_glu` is the only oracle for the triple fusion**: the fusion is value-neutral, so a text or KLD arm cannot see whether it ran. |
| `GGML_CUDA_MOE_KQ_F16` | unset (= **off** since r555; **RDNA4-only reach** — inert on gfx1100/gfx1151) | `=1` **opts in** to the old divergent f16 WMMA path for routed Q4_K / Q5_K / Q6_K experts (and the fused gate+up+SwiGLU where its shape matches).  Unset/`=0` uses the default exact INT8-WMMA k-quant path since r565 (Q4_K / Q5_K / Q6_K); to restore the stock routed MMQ chain use `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`.  The two arms are NOT bit-identical (f16 rounds weights and activations to f16), so the change is judged by the KLD limits on a point that reaches the routed GEMM at a confident PPL: the r555 confident point reads mean KLD 0.007674 / same-top-p 97.434 % and the all-Q6_K point 0.020436 / 97.886 % (both FAIL), which is why the default is off.  The r494 four-hunk purity (0.000000 / 100.000 %) and its flip A/B (0.024373 / 94.941 % at base PPL 8.04) are the same kernel measured in two switch states: the four hunks are bit-identical in both configurations, and the value change is the switch's own.  Since r555 this switch does NOT disable the exact INT8-WMMA k-quant or IQ paths.  The census `f16`/`f16_declined` counters cover both the f16 arm and the exact early paths. |
| `GGML_CUDA_MOE_KQ_F16_GLU` | unset (= on) | `=0` turns off the triple fusion `{MUL_MAT_ID(gate), MUL_MAT_ID(up), GLU(SwiGLU)}`: the gate and up GEMMs still run on the routed WMMA kernel (opt-in f16 or a default-on exact INT8-WMMA path -- Q5_0/Q8_0 and IQ/Q2_0), and the GLU node is left in the graph for the ordinary (or `swiglu->down` folded) path.  The fused kernel reads the activation rows into LDS once per K-block, overlaps the two weight fetches against each other's WMMA loops, and applies `silu(gate) * up` in registers at write-back using `ggml_cuda_op_silu_single`'s own formula, so it is **bit-identical** to the unfused chain (measured: one greedy text across `=1`/`=0` on Qwen4-35B-A3B, 2 devices).  Value-neutral, therefore the `f16_glu` census is its gate, not the text. |
| `GGML_CUDA_MOE_KQ_F16_IQ` | unset (= **off**) | **`=1` OPTS IN** to the f16 WMMA path for `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS` / `IQ4_NL` / `Q2_0` routed experts (contributor PR #495, r505).  Opt-in and *never* a default, for the `GGML_CUDA_MMB_FP8` reason: it exceeds the prefill-logit limits — mean KLD **0.022948** / same-top-p **96.235 %** against the int8 arm on `Qwen3.8-Flash-Next GSQ-RCO-IQ3_S` (3 devices `-sm layer`, ctx 512, 5120 scored tokens, `ROCBLAS_USE_HIPBLASLT=0`; limit 0.005 / 98.0 %).  The r494 direction argument does **not** transfer: MMQ keeps the IQ codes exact and quantizes only the activation, while this kernel rounds the dequantized weight *and* the activation to f16, and the PPL point reads 2.7355 ± 0.0529 against 2.7238 ± 0.0525 — no closer to the reference.  What it buys: **+12.9 % pp4096 at `-ub 2048`** and **+25.4 %** at the tool's default ubatch on that file, decode flat; every other weight type is bit-identical (the arm is inert outside the six layouts), and with it unset the six IQ layouts keep their default path (the exact INT8-WMMA IQ path unless `GGML_CUDA_MOE_KQ_I8_IQ=0` restores stock MMQ).  The cost record and the arms are `benchmarks/r505-iq-moe-kq-f16-optin.md`; the op oracle is `test-backend-ops -o MUL_MAT_ID -p type_a=iq*` (r505 added the 8-expert cases IQ2_S and IQ3_XXS never had, so it is not vacuous for them).  At r516 `=1` still takes precedence over the default-on exact INT8-WMMA IQ path (`GGML_CUDA_MOE_KQ_I8_IQ`). |
| `GGML_CUDA_MOE_KQ_I8_IQ` | unset (= **on** since r516) | `=0` restores stock MMQ for `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS` / `IQ4_NL` / `Q2_0` routed experts (contributor PR #499, r516).  The exact-integer Q8_1 x integer-code `v_wmma_i32_16x16x16_iu8` path in `mmq-moe-kq-f16.cu` with the fused gate+up+SwiGLU and J=32/J=64 tiles; **on by default** because it is bit-identical to stock MMQ on the delivery's prefill-logit gate (mean KLD **0.000000** / same-top-p **100.000 %** against `GGML_CUDA_MOE_KQ_I8_IQ=0` on `Qwen3.8-Flash-Next GSQ-RCO-IQ3_S`, 3 devices `-sm layer`, both J=32 ctx 512 / 4 chunks and J=64 ctx 2048 / 2 chunks, `ROCBLAS_USE_HIPBLASLT=0`; re-checked same-tree at r555 at ctx 2048 / 2 chunks: 0.000000 / 100.000 % with `f16=68/64/60 f16_glu=34/32/30` across the three devices) and one same-seed greedy text across all switch arms, while measuring **+24.6 % pp4096 at `-ub 512`** and **+9.7 % at `-ub 2048`** (decode flat) on that file.  The A/B arm is `scripts/gate-prefill-logits.sh --ab "GGML_CUDA_MOE_KQ_I8_IQ=0"`; since r555 it is independent of `GGML_CUDA_MOE_KQ_F16` (which defaults OFF and no longer disables this path); the census `f16`/`f16_glu` counters are its non-vacuity oracle (measured `f16=94`, `f16_glu=47` over 3 devices for a short prompt on that model).  The op oracle is `test-backend-ops -o MUL_MAT_ID` over all six IQ/Q2_0 layouts (255/255); the record is `benchmarks/2026-12-14-pr499-iq-moe-i8.md`. |
| `GGML_CUDA_MOE_KQ_I8_Q50_Q80` | unset (= **on** since r645) | `=0` restores stock MMQ for `Q5_0` / `Q8_0` routed experts.  The exact-integer Q8_1 x signed 5/8-bit code `v_wmma_i32_16x16x16_iu8` path in `mmq-moe-kq-f16.cu` (standalone `MUL_MAT_ID` and fused gate+up+SwiGLU, J=32/J=64), RDNA4-only and inert on gfx1100/gfx1151; also honours `GGML_CUDA_MOE_KQ_F16_GLU=0` and `GGML_CUDA_MOE_KQ_F16_J64=0`.  **On by default** because it is bit-identical to stock routed MMQ on the delivery's prefill-logit gate (mean KLD **0.000000** / same-top-p **100.000 %** against `=0` on Qwen3.6-35B-A3B Q8_0, 3 devices `-sm layer`, ctx 512 / 4 chunks, base PPL 5.1403, and on a Q5_0-quantised Ling 3.0 tiny, 1 device, base PPL 13.1209, `ROCBLAS_USE_HIPBLASLT=0`) and one same-seed greedy text across the switch arms, while measuring **+8.8 % pp2048** on the Ling Q5_0 file and **+7.0 % pp2048** on Qwen3.6-35B-A3B Q8_0 (decode flat).  The census `f16`/`f16_glu` counters are its non-vacuity oracle (Qwen3.6 Q8_0 prefill: `f16=28/28/22 f16_glu=14/14/11` over 3 devices; `=0`: `f16=0 f16_declined=28/28/22 f16_glu=0`; Ling Q5_0 prefill: `f16=44 f16_glu=22`; `F16_GLU=0`: `f16_glu=0`).  The op oracle is `test-backend-ops -o MUL_MAT_ID` (1805/1805) and `-o MUL_MAT_FUSION` (2113/2113) plus the standalone host oracle `test-moe-kq-i8-q50-q80` (PASS + `--falsify` RC=1); the record is `benchmarks/2026-12-25-pr649-moe-kq-i8-q50-q80.md`. |
| `GGML_CUDA_MOE_KQ_F16_J64` | unset (= on) | `=0` keeps the IQ arms and the exact INT8-WMMA k-quant non-GLU arm on the `J = 32` tiles and never launches the `J = 64` 4+4 warp-split fused kernel (IQ256 types), the `J = 64` IQ down kernel (IQ4_NL / Q2_0 / Q5_0 / Q8_0), or the `J = 64` exact k-quant non-GLU tile, which are taken above 24 tokens per expert on average.  The exact k-quant fused gate+up+SwiGLU kernel always uses J=32.  The tiling reorders nothing (each output accumulates over K in the same order), so the two arms are **bit-identical** (one greedy hash) and there is no census for the choice: its oracle is that the arm **moves the rate** (+2.2 % pp4096 at `-ub 2048`, and nothing at a ubatch where the threshold is never crossed).  `=0` applies to the exact INT8-WMMA IQ path too. |

**What leaves the launch to MMQ, and why there is no switch for it.**  With the exact early path disabled
(`GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`) the fallback is stock routed MMQ for Q4_K / Q5_K / Q6_K; the old in-mmq int8
kernel (`mmq-moe-kq.cu`) still declines Q6_K (that variant measured 2.27-2.37x **slower** than MMQ's routed kernel on
every launch it took, `rocprofv3 --kernel-trace`: 2.76 ms against 1.16 ms on Qwen4-35B-A3B UD-Q4_K_XL, 2.85 against
1.26 on Qwen3.6-35B-A3B Q4_K_M; it turned the change's net prefill effect negative, -3.9 % on the Qwen4 shape,
`WORKLOG.md` 261211.005), an in-place expert source, more than one sample, a non-RDNA4 device and a CUDA (non-HIP) pass
of a hybrid build, where the TU is a stub.  The exact early path (k-quant, Q5_0/Q8_0 and IQ) is RDNA4-only and declines a
non-RDNA4 device, a CUDA pass, an in-place expert source and shapes it cannot serve (the caller keeps MMQ for those).

---

## 54. The RDNA4 dense K-quant large-batch route (`GGML_CUDA_RDNA4_CUBLAS_KQUANT`) — block `0003`, r483

On RDNA4 `ggml_cuda_should_use_mmq()` returned true unconditionally (upstream #18537, measured at ub 512), so a dense
`Q4_K` / `Q6_K` prefill GEMM ran MMQ's per-32-element 6-bit subblock unpack.  From `ne11 >= 1536` the weight is now
dequantized **once** into BF16 and the GEMM handed to hipBLASLt, with the compute type chosen BF16 rather than the
default F16.  It is a **prefill-with-numerics** change, not a bit-identical one: the route moves the prefill logits
(mean KLD 0.000486 / 99.02 % top-p against the MMQ arm on 27B Q6_K at ctx 2048 `-ub 2048`), which is the same class as
a benign ubatch reordering (0.000392).  It is on by default because it is a measured win, and everything below exists
only to disable it, to bisect it or to reproduce a fault.

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_RDNA4_CUBLAS_KQUANT` | unset (= on) | `=0` keeps every dense `Q4_K` / `Q6_K` GEMM on MMQ, i.e. the pre-r483 path — **and** restores the F16 compute type at the other cuBLAS entry points, because the routing decision and the compute-type choice read the same predicate (`ggml_cuda_rdna4_kquant_cublas()`, `mmq.cuh`).  This is the A/B arm for `scripts/gate-prefill-logits.sh --ab`. |
| `ROCBLAS_USE_HIPBLASLT` | unset (= hipBLASLt) | **Not the delivery's**: RoCBLAS's own backend selector.  `=0` already restores MMQ here (the route declines rather than falling back to rocBLAS Tensile, which loses on these shapes), so the `GREEDY-PURITY.md` §44 determinism pin doubles as this feature's off switch.  Any other value, or unset, leaves the route on. |

**What it must not reach, and does not.** `Q8_0` and every weight type other than `Q4_K` / `Q6_K` (the type list);
the whole decode/verify band (`ne11 >= 1536`, so `T <= 16` and every speculator verify batch stay on MMQ); routed
experts (`n_experts == 0`); and a non-contiguous or compute-buffer-view weight, which keeps the conversion path it had.

**The numbers it is on for** (gfx1201, ROCm 10.2, one R9700, interleaved rounds, `-fa 1`; `WORKLOG.md` 261211.008):
27B Q6_K +21 % pp1536, +29 % pp2048, +30 % pp3072/4096, +29.6 % / +20.3 % on 2- and 3-GPU `-sm tensor` pp2048; 27B
UD-Q4_K_M +2.4 % pp2048, +2.2 % pp4096, +0.4 % pp1536; 35B-A3B Q4_K_M -0.5 .. -0.3 % (neutral); Gemma4-12B Q4_K_XL
neutral; decode flat everywhere.  **The Q6_K half is the value; the Q4_K half is small on this ROCm line** — the
submission's Windows / ROCm 10.0 figures (+17.1 % Q4_K, +40.5 % Q6_K) do not transfer, because hipBLASLt's BF16 GEMM
here tops out where the delivery's `Q4_K` MMQ already is.

**Crossover, so nobody re-tunes it blind** (threshold lowered to 128 for the probe, not shipped): `Q4_K` loses at every
width below 1536 (−24 % / −15 % / −9 % / −5 % at 128 / 256 / 512 / 1024) and is even at 1536; `Q6_K` loses at 512
(−7 %), gains +4.5 % at 1024 and +21 % at 1536.  A shared floor of 1536 is therefore the right conservative choice; a
per-type 1024 for `Q6_K` would buy ~4.5 % at one width only.

## 55. The GDN prefill conv + q / k l2 norm wave form (`GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE`) — block `0005`, r489

In a **prefill** ubatch the direct GDN conv folds the q / k l2 norm pair (`gdn_conv_norm_match`) and
`gdn_conv_direct_kernel` writes the conv output plus the two normalized `SCALE` outputs with one thread per channel and
**two block barriers per token** for the norm.  `gdn_conv_norm_wave_kernel` writes the same three outputs with one
32-lane wave per 128-channel group and **no block barrier**: the same taps in the same order, the same silu, and the
same warp butterfly + second stage for a head's sums, so every output is bit-identical (contributor PR #480,
`@overdoingism`).  It is on by default because it is a measured, free win; everything below exists only to disable it,
bisect it or census it.

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE` | unset (= on) | `=0` keeps every conv on `gdn_conv_direct_kernel`, i.e. the pre-r489 path.  The A/B arm for `scripts/gate-prefill-logits.sh --ab` and for `scripts/gate-gdn-conv-norm-wave.sh` (gate 66). |
| `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE_CENSUS` | unset | `=1` prints, at `-lv 4`, one INFO line per shape the form takes: `GDN_CONV_NORM_WAVE taken C=<C> T=<T> x=<contiguous\|row view>` (a threaded shape census, keyed on **C and T** — the PR's key dropped T, so its own README's `T=2048` lines never reproduced).  Nothing is printed without it. |

**What it must not reach, and does not.** Every decode and verify ubatch (`T <= 16` — which is also what keeps the
direct kernel's deferred conv-state gather off the path, and the wave path now **asserts** that invariant rather than
inheriting it), a conv whose channel count is not a multiple of 128, an `x` whose row stride is narrower than `C`, and
any non-RDNA target (the kernel maps a 128-channel group onto one 32-lane wave; CUDA/MUSA and CDNA/GCN keep the direct
path — the kernel compiles everywhere and its `static_assert(WARP_SIZE == 32)` holds in every target).

**Where it is inert.** On **gfx1151** the wave form is never reached: the *prefill* conv + norm fold itself declines
there (the SCALE outputs overlap `x`; the allocator hold covers `T < 256` only), so `gdn_conv_direct_kernel` runs
without the norm and there is no wave form to take.  Gate 66 reports that as **SKIP with its reason named, exit 2** —
never a PASS — because an arm that never ran the kernel under test proves nothing.  gfx1201 and gfx1100 both fire it.

**The numbers it is on for** (gfx1201, ROCm 10.2, `WORKLOG.md` 261211.019).  Kernel (`rocprofv3`, one 8 K prefill on
27B UD-Q4_K_XL, identical launch counts): the conv **128.7 → 70.7 ms** at 512-token ubatches (−45 %) and 129.1 → 99.1 ms
at 2048 (−23 %, which is the contributor's −25 %).  End to end (`llama-bench pp8192`, three interlaced rounds): 27B
Q4_K_XL one card **+0.47 %** (1329.5 → 1335.7 t/s), 35B-A3B UD-Q4_K_M three cards `-sm tensor` **+0.74 %** (5364.9 →
5404.7).  Decode is untouched by construction and the text is unmoved.

**One thing the submission had and the delivery does not.**  The PR also *skipped* the conv output's q / k channels
when a graph walk proved nothing but the folded norm pair reads them.  Measured here at **~6 % of this kernel's own
gain** (74.9 vs ~79.8 ms of an 8 K prefill, five profiles) — under 0.1 % of a prefill end to end — for 65 lines of
`use_count`/view walking and a rule that leaves allocated memory unwritten.  It was dropped: an unwritten-memory
invariant is not worth 0.06 %.

## 56. An INTEGRATED (APU) device as a secondary rank of a row split (`LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED`) — block `0012`, r490

A `-sm tensor` / `-sm relaxed-tensor` split whose rank >= 1 is an **INTEGRATED** (APU) device of an AMD architecture
this delivery does **not validate** is **REFUSED at model load** (TODO #455, `INVARIANTS.md` r490).  The rule is keyed
on the ARCH, never on "integrated": **gfx1151** (RDNA3.5 Strix Halo, a validated device here) is a split rank like any
other and is never refused, and a device whose description carries no AMD arch token is not this rule's to judge.  On the box that exposed it (gfx1100 + gfx1036, one library per
architecture) that shape aborts inside a split-prefill `mul_mat_q` on the APU rank (`HSA_STATUS_ERROR_MEMORY_FAULT`,
a shader store past its compute buffer into process memory the GPU has no mapping for): 3 of 5 fresh processes, 4 of 4
with `HIP_LAUNCH_BLOCKING=1`, on IQ3_S and Q8_0 alike — and the same split with the APU as device 0 read clean 7 of 7,
so the defect follows the APU's rank.  Every delivery-side candidate is refuted (`INVARIANTS.md` r490 item 3), so the
refusal is the delivery's answer and it names its own alternatives: `-sm layer`, the reorder, and this variable.

| variable | default | what it does |
|---|---|---|
| `LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED` | unset (= refused) | Set (any value, INCLUDING the empty string — it is read as `getenv() != nullptr`, the convention every opt-in of this delivery follows) to run the shape anyway.  The load then prints `rank <N> (<dev>) of this row split is an INTEGRATED device and LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED is set: running it anyway`, so an arm can prove the override took rather than inferring it from the absence of a refusal. |

**What it does not change.** One device (nothing is split, so no rank is secondary); an APU + discrete pair whose APU
is a validated arch (gfx1151) or whose APU is the FIRST device; a split whose ranks are all discrete; and
`-sm layer`/`-sm none` — the guard is inside the tensor-like branch only, and the `-sm layer` device list is untouched.
The reporter's own shape (a 7900 XTX + a DISCRETE V620) is unaffected, and so is a non-AMD integrated device.

**What it does not promise.** `-sm layer` avoids the split copies; it is not a statement that the APU is a reliable
compute device.  The same `mul_mat_q` fault appeared **1 of 9** `-sm layer` runs over the same two devices, which is
why the message says so and why an integrated device is not in this delivery's validated set at all.

**Where it is proved.** `scripts/gate-arch-variants.sh` arm 11 (`igpu-rank`): the default path must exit non-zero
naming the rank, `-sm layer` and this variable; this override must LOAD (exit 0) with its own line; and the `-sm
layer` control over the same two devices must load with no guard line.  Every arm 11 run is load-only (`-n 0
--no-warmup`) — the faulting shape is never executed by a release gate.  The arm SKIPs (never PASSes) on a box with
no integrated device to place at rank 1.

## 57. The fusion matchers' reader counts (`GGML_CUDA_USE_COUNT_INDEX`) — block `0011`, r492

**What it is.**  A fusion that elides a node's output (the Q8_1 MUL chain, the GDN norm-gate skip, the qwen4exp
CONT/gate arm) must know how many nodes read that output — **through views** as well as directly — before it may stop
writing it (`ggml_cuda_use_count`; `GREEDY-PURITY.md` §1's rule, issue #331).  Every such count walked every source of
every node, and a graphs-off 64-layer hybrid takes ~100 of them per `graph_compute`: three per GDN layer in
`ggml_cuda_gdn_norm_gate_match` and one per gated MUL in `ggml_cuda_find_mul_q8_1_matmul`.  A per-graph index
(`ggml_cuda_use_counts`) is now filled by ONE pass on the first count a `graph_compute` takes and dropped with that
graph, so every count is a lookup.  The two are the same number by construction: a source slot counts once for `src`
and once for `src->view_src`, which is exactly what the walk counts.

**Why a switch.**  It is a matcher INPUT, and a wrong one silently changes which kernels run (a fusion that should
decline would elide a buffer its readers still need).  So the walk stays in the tree as the reference, and `=2` is a
per-count oracle: it answers both ways and aborts on the first disagreement — the r355 instrument the campaign asked
for, taken at every count instead of at selected accept sites.

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_USE_COUNT_INDEX` | unset / `1` = the index | `=0` walks the graph per count, i.e. the pre-r492 behaviour and the A/B arm for the host time.  `=2` runs BOTH and `GGML_ABORT`s on a mismatch, naming the tensor and both counts. |
| `GGML_CUDA_GCDBG` | unset | (pre-existing, block `0001`) `=1` prints the backend's per-`graph_compute` host time and the `fuse=` share of it at exit — the instrument this change is measured with. |

**The numbers it is on for** (gfx1201, ROCm 10.2, Qwen3.8-27B Q8_0, one card `-sm layer`, `GGML_CUDA_DISABLE_GRAPHS=1`
so the node loop runs every token, 64 generated tokens = 25 `graph_compute`, two rounds per arm, same binary):
`fuse` **104.0–106.3 → 70.0–70.2 ms** = **4.17 → 2.80 ms per `graph_compute` (−33 %)**, and the backend's whole
per-`graph_compute` host time **10.2 → 8.85 ms (−13 %)**.  Graphs ON (capture path, 25 captures): `fuse`
54.9 → 43.1 ms.  The 4B reads 111.0 vs 146.1 ms over 131 calls (−24 %).  **Wall clock is flat on this box** —
tg128 20.4 t/s in both arms, pp512 1504 vs 1503 — because the model is bandwidth-bound and the host time was already
hidden behind the GPU (a graphs-off 27B step is ~9 ms of host over ~40 ms of GPU).  The win is host time, which is what
a slower CPU (the r355 contributor: 14.4 → 7.5 ms per `graph_compute`) and a host-expert/verify shape pay in wall clock.

**Where it is neutral, and why the shared-expert gate still walks.**  On a `-sm tensor` 3-device split and on the
host-expert tier the scheduler chops the graph (48–591 nodes per `graph_compute`), so a walk was already cheap and the
index's one pass costs the same: Qwen4-35B-A3B 3-card tensor `fuse` 205.3 vs 206.8 ms, Flash-Next IQ4_NL host-expert
90.2 vs 91.6 ms.  `ggml_cuda_shexp_gate_sigmoid_try_fuse` (mmvf.cu) therefore keeps its walk: that matcher is block
`0003`'s, and making it call a `0011` symbol would be a block-closure edge for a shape that measures no win
(`scripts/check-block-closure.py`).

**Where it is proved.**  `GGML_CUDA_USE_COUNT_INDEX=2` over eight model classes in both graphs modes (27B Q8_0,
Qwen3.5-4B Q8_0, Qwen3.6-35B-A3B 3-card `-sm layer`, Qwen4-35B-A3B 3-card `-sm tensor`, Qwen3.8-Flash-Next IQ4_NL
host-expert, Gemma4-E4B, Inkling-2-Mini, Llama3-8B TQ1_0): **0 mismatches**.  Same-seed greedy text is identical
between `=0` and the default on all nine arms, and `scripts/gate-prefill-logits.sh` reads **0.000000 / 100.000 %**
(no decision moved, so no kernel moved).  `scripts/gate-lora-fusion.sh` is the arm that owns the count's MEANING: its
`FUSE_TRACE MUL_Q8_1 DECLINE ne=4096 readers=2 want=1` / `readers=3 want=2` lines still fire on the LoRA arm and never
without an adapter.

## 58. The cuBLAS residency — the two bounds' kill switches and the before/after probe (`GGML_CUDA_CUBLAS_WS_MIB`, `GGML_CUDA_ROCBLAS_DEVMEM_MIB`, `GGML_CUDA_CUBLAS_MEM_LOG`) — block `0001`, r496

**What it is.**  A cuBLAS handle's first GEMM allocates device memory that lives for the life of that CUDA context:
rocBLAS's own device memory, hipBLASLt's internal buffers, and llama.cpp's `cublasSetWorkspace` buffer.  Measured with
`archive/work/vram-headroom-audit/hipalloc-trace.so` on gfx1201 in issue #485's shape, per context: 32 (librocblas) + 25 + 8
(libhipblaslt) + 32 (llama.cpp) = **97 MiB**, and a multimodal run has two contexts.  r496 bounds the two the delivery
owns to 8 MiB each (49 MiB per context, 132 for the pair instead of 180-194), which is worth **48 MiB** measured on
both validation boxes and scales with the device count.

**Why the switches exist.**  A GEMM's workspace size is not purely a memory knob: a ROCm line whose Tensile
heuristics pick a split-K kernel when scratch is available would select a **different kernel** at 32 MiB than at 8,
and that is a numerics change.  On ROCm 10.2 it does not (the gate's KLD arm and the text arms read identical), so the
bounds are default-on -- but the pre-r496 values stay one environment variable away, in both directions.

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_CUBLAS_WS_MIB` | `8` | llama.cpp's own workspace, per (device, stream).  `32` = the pre-r496 value (the A/B and the gate's control arm); `0` = hand rocBLAS no workspace at all |
| `GGML_CUDA_ROCBLAS_DEVMEM_MIB` | `8` | what `ROCBLAS_DEVICE_MEMORY_SIZE` is exported as.  `32` = rocBLAS's own default (the control arm); `0` = leave rocBLAS alone, i.e. do not export it at all.  An explicit `ROCBLAS_DEVICE_MEMORY_SIZE` in the environment always wins over this |
| `GGML_CUDA_CUBLAS_MEM_LOG` | unset | `=1` brackets the FIRST cuBLAS GEMM of every context with `free <x> MiB before` / `free <y> MiB after` at `-lv 4`, so the per-context residency is attributable instead of guessed.  The `cuBLAS residency:` line (what the two bounds resolved to) prints at `-lv 4` without it.  It synchronises the stream once per context -- a diagnostic, never a benchmark arm |

**The numbers it is on for** (gfx1201, the gate's shape: Qwen4-35B-A3B IQ3_XXS + a BF16 mmproj, `-c 4096 -b 512
-ub 256`, one card): per-context first-GEMM drops **110 + 70 = 180 MiB before, 86 + 46 = 132 MiB after** (48 MiB), the
same greedy text in all three arms (`ba15f3f0692a`), the vision encode 396 ms against 398 ms.  On **gfx1151 (APU)**:
**43.1 + 32.1 = 75.2 MiB before, 19.1 + 8.1 = 27.2 MiB after** (the same 48 MiB), text `f0c0aad09d78` in all three
arms, encode 162 ms against 161 ms, and the slab census unmoved (`slab=0`, `mapped=0.0`, `outside_max=0.0` in both
arms -- an APU's GTT path never enters the slab machinery, and these allocations never did).  The prefill-logit arm
that reaches the RDNA4 dense `Q4_K`/`Q6_K` hipBLASLt route (`--ub 2048`, Qwen4-35B-A3B UD-Q4_K_XL) reads mean KLD
`0.000000` / same-top-p `100.000 %` between 32/32 and 8/8.

**Gate.**  `scripts/gate-cublas-residency.sh` (gate 66) -- the default arm's census must read the bounded values, the
pre-r496 control arm must really cost `>= 40 MiB` more (non-vacuity), the kill-switch arm must report `0.0`/`0` and
take at least the control's bytes, the greedy text must be identical across all three, and the cublas-heavy encode
must not lose more than 5 %.  A build with no census line at all is the pre-change binary and **fails** (verified by
rebuilding without the change); a build with the census whose arm never reaches cuBLAS is a SKIP, never a vacuous
pass.

## 59. The qwen4exp fused hc mixer (Q8_0-up and Q6_K-up) and the RDNA3_0 Q6_K short-K mmvq block (contributor PR #516, register @briansp2020) — blocks `0003` / `0010` / `0012`, r514; **exact default-on at r564 (Q6_K) / r567 (Q8_0)**

**What it is.**  Qwen4-35B-A3B `UD-IQ4_XS` stores `hc_attn_up` / `hc_ffn_up` as **Q6_K** (256 x 8192) beside a Q8_0
`hc_*_down_inject`, so the fused hc mixer (which admitted only Q8_0 or BF16 up weights) fell back to the unfused chain
for every mixer.  Two changes:

* **block `0003`** — on RDNA3_0 a dense Q6_K weight with `K <= 512` takes the 1-warp `small_m` mmvq block.  At that K
a Q6_K row is at most two super-blocks, so the 8-warp ksplit block leaves warps 1..7 idle (K = 256: lanes 0..15;
K = 512: lanes 0..31) and they only added +0.0f: the output is **bit-identical at every width** (W = 1..8 probe
maxdiff 0, identical same-seed greedy text on Qwen4 UD-IQ4_XS and Qwen3.6 UD-IQ3_S, gfx1100), and the 256 x 8192
launch drops 20.7 -> 3.9 us on gfx1100.  K is a weight dimension, so decode and verify take one arm.
* **blocks `0010` / `0012`** — the fused hc mixer takes a Q6_K up at low rank 256, admitted by `build_hc_mix` when
both hc weights are in a non-host buffer, `w_down_f` is rank 256, the up tensor is contiguous at the rank-256 shape
and `w_inject_f` is Q8_0 or absent.  The shared op constructor, `supports_op`, the CUDA/CPU op and the combine+mix
matcher all accept the pair with the same shape predicate, the **CPU reference has a Q6_K-up branch too**, and
`test-backend-ops -o HC_MIX` / `-o HC_COMBINE_MIX` carry Q6_K-up cases at `nt = 1..8`.

**r564 (correctness audit A1): the Q6_K fused mixer replays the unfused chain bit for bit and is default ON.**
The r514 fused Q6_K kernel was its own arithmetic, measured at 0.0225-0.0239 mean KLD / ~93.8 % same-top-p against
the chain (over the 0.005 / 98.0 % limits).  Disabling it restored `-0.000000 / 100.000 %` but cost ~30-45 % decode;
the maintainer ruled that loss unacceptable, so the path was made exact instead.  Three independent causes were found
and fixed in blocks `0010` (CUDA kernel / `ggml.c` / `ggml.h`) and `0012` (`build_hc_mix`):

1. **Down Q8_0 dot split/reduction.**  The chain's `mul_mat_vec_q_ksplit` (`calc_nwarps_weight(Q8_0,...)`) uses
   per-arch nwarps **RDNA4 = 1, RDNA3_5 = 2, RDNA3_0 = 8** and its per-lane partials + cross-warp reduction order;
   the r514 down kernel hardcoded 8 warps and reduced in a different order.  `hc_mix_down_dots_exact<NT, NW, BPR>`
   replays the chain's thread item mapping, sequential K order and reduction order per arch, hoists the weight block
   load out of the token loop, templates `BPR = 256` (the `hc_dim = 8192` shape) for a compile-time unrolled K loop,
   and adds prefetch-only leading blocks that warm `w_up` into L2.  All three optimizations preserve every
   per-thread addition and reduction exactly.
2. **Q6_K up dot entry point.**  The chain selects `vec_dot_q6_K_q8_1` on RDNA3_5, generic/CUDA builds and under
   `-DGGML_HIP_Q6K_DENSE_VDR1`, and `vec_dot_q6_K_q8_1_vdr2` on RDNA3_0/RDNA4; the fused rows8 kernel now selects
   the same entry point per arch/build.
3. **`DSV4_HC_PRE` FMA contraction (resolved at r566, correctness audit A3).**  With the default
   `LLAMA_FUSED_DSV4_HC_PRE=1`, the chain collapse contracted `sum += x*g` with an FMA; the fused collapse followed it
   via `ggml_hc_mix_set_dsv4_pre()` (op param 3, block `0010`).  r566 removed that contraction everywhere: the PRE/POST
   ops and `dsv4_hc_post_rms_f32` now use explicit RN mul/add (`dsv4_mul_rn`/`dsv4_add_rn`, `norm_mul_rn`/`norm_add_rn`),
   the `hc_gate_mix` lowering and the hc-mixer collapses are non-contracted, the setter is retired, and the post+rms
   matcher takes priority over the standalone post fold.  The `QV=false` path (RDNA3_5 / `HC_MIX_PIPE=0`) has
   `hc_mix_quant_v_exact` mirroring `silu(lo/hc)` + the Q8_1 quantizer.
4. **Q8_0-up mixer exact (r567, correctness audit A2).**  The Q8_0-up fused mixer (Qwen4 UD-Q4_K_XL/UD-Q4_K_M/Q8_0,
   lowrank 256; Flash-Next STEW675-IQ4_NL, lowrank 320) now shares `hc_mix_down_dots_exact<NT,NW,BPR>` for the
   chain's per-arch down/inject ksplit nwarps (RDNA4 long-K 1 / short-K 8, RDNA3_5 2, RDNA3_0 8; BPR 256/320 unroll;
   optional per-group `y_v` finisher so the lowrank-320 path quantizes `silu(lo/hc)` once in the down launch) and
   `hc_mix_up_collapse_q8_exact<NT,QV,Q6K,BPR>` for the chain's BPR 8/10 up butterfly (at BPR 10 `x[a] =
   d[a] + (a<2 ? d[8+a] : 0)` before the xor 16,8,4 / xor 2,1 reduction).  Default ON; `LLAMA_FUSED_HC_MIX=0` is the
   chain fallback; the old Q8_0 A/B knobs restore the previous kernels for evidence only.  The audited 0.0226 / 93.9 %
   row is the Q8_0-up class at `-ub 8` (`Qwen4 UD-Q4_K_XL`, 64 chunks on gfx1100); the 0.000000 / 100 % "inject half"
   row is the **BF16-hc** class (GSQ-IQ3_XXS, BF16 mixer, 20 × 512 tensor), a different class/arm/point — now labelled
   in `benchmarks/2026-12-19-hc-mix-q8-exact.md` §1.  Exactness: **-0.000000 / 100.000 %** on Qwen4 UD-Q4_K_XL
   in-domain ub 8 layer/tensor, STEW675 lowrank-320 (ctx 512 ch 2 ub 8 layer), and gfx1100/gfx1151; greedy 256 text
   identical, width probe maxdiff 0, `gate-hc-fusions.sh` PASS both splits with `mix_op` HARD for exact Q8_0/Q6_K
   classes and census `band320-rows-exact`; cost -1.0 % Qwen4 decode / +1.2 % STEW675 decode / -4.4 % gfx1151
   decode; op oracle 23/23 on all three arches.

**Historical r514 numeric-arm record (superseded at r564).**  At r514 the same fused Q6_K mixer (default ON) measured
mean KLD 0.022543 / 93.817 % (gfx1201), 0.023572 / 93.836 % (gfx1100), 0.023945 / 93.824 % (gfx1151) against stock
r513 at `ub = 8`; `LLAMA_HC_MIX_Q6K=0` read 0.000000 / 100.000 %.  That record is preserved in
`benchmarks/2026-12-14-hc-mix-q6k-up.md` and `GREEDY-PURITY.md` §123; r564 replaces the arithmetic with the exact
path while keeping the same default and kill-switch.

**Verified on the r564 folded tree (`5ac4c796127e9cc16e07a71a816d18047348e6e1`, derived tip `4974c59d0`).**
Reaching point: Qwen4-35B-A3B `UD-IQ4_XS`, `llama-perplexity -c 512 -b 512 -ub 8 --chunks 64 -ngl 99 -fa on -lzm on`,
`ROCBLAS_USE_HIPBLASLT=0`, base arm the recorded chain logits:

| arch / box | default vs chain (mean KLD / same-top-p) | `LLAMA_HC_MIX_Q6K=0` vs chain | greedy 256 default == off | width probe W=1..8 | `gate-hc-fusions.sh` |
|---|---|---|---|---|---:|---|
| gfx1201 (3× R9700, `0,1,2`) | **0.000000 / 100.000 %** | **0.000000 / 100.000 %** | 1064 chars `8e1cc9de1f6b` | PASS, maxdiff 0, halves identical | PASS (`464 1dc9d7654a91`) |
| gfx1100 (`fingon`, 1 device) | **-0.000000 / 100.000 %** | **-0.000000 / 100.000 %** | 1140 chars `1c3534fdf5f4` | PASS, maxdiff 0, halves identical | PASS (`462 dd4b8b6abb62`) |
| gfx1151 (`halo`, 1 device) | **-0.000000 / 100.000 %** | **-0.000000 / 100.000 %** | 1186 chars `c3cd95203ee5` | PASS, maxdiff 0, halves identical | PASS (`442 121688d4cf5f`) |

On halo the default `DSV4_HC_PRE=1` matches the chain at pre1 exactly (`0.000000 / 100.000 %`); the pre0-vs-pre1
difference is the pre-existing A3 numeric arm.  The `gate-hc-fusions.sh` census is non-vacuous on all three arches:
default prints the `w_up=q6_K` `lowrank256-rows8` line and `LLAMA_HC_MIX_Q6K=0` prints no Q6_K line.  The op oracle
`test-backend-ops -o HC_MIX -o HC_COMBINE_MIX` passes 23/23 per backend / 4/4 backends on gfx1201 and 23/23 / 2/2 on
both gfx11 boxes.  Canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `check-gpu-faults.sh` clean; whole-set `all` build rc 0; `validate-set.sh` PASS (strict
21/21, tree match, closure 0, rung 0 unexplained / 3 new defines).

**Performance** (`llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 128 -n 128 -r 2 --lazy-mode off`, interleaved
default/off):

| box | default tg128 (t/s) | `LLAMA_HC_MIX_Q6K=0` tg128 (t/s) | decode delta | pp128 |
|---|---:|---:|---:|---|
| gfx1201 1× R9700 | **110.65 / 110.54** | 76.77 / 76.02 | **+44.8 %** | flat (2045-2052 vs 2056-2065) |
| gfx1100 `fingon` | **144.85 / 145.63** | 112.95 / 112.45 | **+28.8 %** | flat (noisy, ~1850) |
| gfx1151 `halo` | **59.15 / 59.16** | 55.93 / 55.92 | **+5.8 %** | flat (1033.6/1015.2 vs 1032.6/1026.7) |

Against a fresh build of the old divergent r563 tree on the same remotes (interleaved, same command/model/flags):
gfx1100 exact **145.80/145.76** vs old-divergent **145.60/145.56** (flat, +0.1 %); gfx1151 exact **59.14/59.16** vs
old-divergent **61.71/61.74** (**-4.2 %**).  Local gfx1201 exact 110.6 vs the old divergent ~111.6 (~-0.9 %).  So the
exact path is free on gfx1100, ~1 % below on gfx1201 and ~4 % below on gfx1151, while retaining **+44.8 / +28.8 /
+5.8 %** over the chain (`LLAMA_HC_MIX_Q6K=0`) and avoiding the ~30-45 % loss of a default-off revert.  Full record:
`benchmarks/2026-12-18-hc-mix-q6k-exact.md` (raw remote logs `~/gate529/logs-a1/cmp-*.log`).

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_HC_MIX_Q6K` | unset / `1` = on | **kill-switch** | `0` keeps the unfused hc chain for the Q8_0-down / Q6_K-up pair; the default fused path is bit-identical to the chain on all three arches |
| `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K` | unset / `1` = on, RDNA3_0 only | **kill-switch** | `0` restores the 8-warp ksplit block for dense Q6_K K <= 512 (inert on every other arch) |
| `GGML_CUDA_HC_UP_CENSUS=1` | unset | **census** | the `hc up:` line carries `w_up=<type>` beside the existing `pipe/kn/pfc/bpr/pf/qv` set, so the Q6_K and Q8_0 arms are visible (`band320-rows-exact` is the Q8_0 lowrank-320 exact rows kernel) |

**Notes.**  The canonical `gate-prefill-logits.sh` point (dense 27B) has no qwen4exp hc mixer and reads
0.000017 / 99.922 % (unchanged); the reaching point is the ub <= 8 Q6_K-hc table above and `gate-hc-fusions.sh` on a
Q6_K-hc file (`mix_op` now coincides with the chain on this class).  **A3 carried-over finding (resolved at r566):** adding `#pragma clang fp contract(off)` to `dsv4_hc_pre` /
`dsv4_hc_pre_f32_vec4` made `LLAMA_FUSED_DSV4_HC_PRE=1` bit-identical to `=0` on gfx1201 at r564; r566 shipped the
complete exact fix (explicit RN mul/add in the PRE/POST ops and the post+rms kernel, non-contracted mixer collapse,
retired setter, post+rms matcher priority) and re-anchored `gate-hc-fusions.sh`; both DSV4 ops are hard arms and every
reaching class/split reads 0.000000 / 100.000 % against the chain.

## 60. The CPU multimodal-projector file mapping (`MTMD_MMAP`) — block `0018`, r534

With the projector on the CPU (`--no-mmproj-offload`), `mtmd` read the projector's weights into an anonymous
buffer: ~641 MiB for a 642 MiB F16 mmproj (~0.9 GiB for a BF16 one) that the kernel can never reclaim, counted in
the process's `RssAnon` for its lifetime.  Block `0018` maps the file instead (`mtmd_map_cpu_weights()` in
`tools/mtmd/mtmd-model.cpp`): `mmap(PROT_READ | PROT_WRITE, MAP_PRIVATE)` of the mmproj, a CPU host-pointer buffer
(type `CPU_Mapped`) over the tensor span, one `ggml_backend_tensor_alloc` per tensor, and
`std::shared_ptr<void> mtmd_model::data_map` (declared before `ctx_data` and `buf`) to unmap last.  The pages are
file-backed and reclaimable, and the weights are byte-identical to the read path -- there is no numerics change.

**Where it applies.**  Only when the projector's buffer type is the CPU device's default buffer type, that device
can wrap a host pointer (`buffer_from_host_ptr`), and the build is Linux or macOS.  Every tensor must have a file
offset on the buffer type's alignment (32 bytes on CPU), checked **before** the host-pointer buffer is created:
`ggml_backend_cpu_buffer_from_ptr()` asserts a `TENSOR_ALIGNMENT`-aligned pointer, so a legal GGUF whose
`general.alignment` is 16 (or 8) and whose data section is off the 32-byte boundary falls back to the read path
instead of aborting.  A GPU-offloaded projector, another OS, a tensor with no file offset and any misaligned
layout take the read path unchanged, and the read path's `progress_callback` sequence is completed on the mapped
path (one `1.0` call; a `false` return cancels).

| variable | default | class | what it does |
|---|---|---|---|
| `MTMD_MMAP` | unset / `1` = on | **kill-switch** | `0` reads the projector's weights into memory as before r534; any non-zero value leaves the mapping on |

The mapping is reported by an mtmd INFO line, visible at `-lv 4`:
`mtmd_map_cpu_weights: <file>: <N> MiB of CPU weights mapped from the file (MTMD_MMAP=0: read into memory)`.
At the default verbosity `RssAnon`/`RssFile` in `/proc/<pid>/status` is the visible evidence (RssAnon drops by the
mapped size, RssFile rises by the same).

**Gate.**  `scripts/gate-mtmd-mmap.sh` (gate 69) -- the default arm must print the mapping line, `MTMD_MMAP=0`
must not, the same-seed greedy text is identical across the arms, the default arm's peak RssAnon is lower than the
kill-switch arm's by >= 80 % of the mapped MiB (>= `MIN_SAVING_MIB`, default 64 MiB) with RssFile higher by the
same, and a generated misaligned GGUF (`general.alignment` 16, data section 16 mod 32) must load through the read
path with the same text rather than abort.  A build without the mapping line is the pre-r534 binary and FAILS; a
pre-correction `BUGGY_CLI` on the misaligned fixture must fail (exit 134, the abort the correction prevents).

## 61. The two-lane prefill (`--two-lane-prefill` / `-tlp`, block `0019`, r535) — diagnostics and A/B arms

The option is **off by default** and lives in the CLI surface (`ENVIRONMENT.md` §61).  Its diagnostics:

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_SCHED_PAIR_DEBUG` | `0` | diagnostic (value) | `1` logs each pair decision; `>= 2` also runs the cache-hazard self-test; `>= 3` logs per-lane GPU event spans (the only consumer of `ggml_backend_event_elapsed_time`, and it makes the backend create timing events — that cost is why it is not the default). |
| `GGML_SCHED_PAIR_HAZARD` | on | diagnostic (value) | `0` keeps only the split-name guard and skips the cache-hazard analysis of the two lanes.  A/B only: the analysis is what makes a mis-matched pair run one-after-the-other instead of racing on the KV cache. |

A requested run that cannot pair logs `--two-lane-prefill (-tlp) ignored (...)` to stderr (visible without `-lv`);
the refusal reasons are `n_gpu`, `pipeline_parallel`, `draft`, `host_experts`, `moe_cache` and `no_alloc`.
Gate: `scripts/gate-two-lane-prefill.sh` (gate 67).

## 62. The GDN MTP verify-step launch folds — blocks `0007`/`0010`/`0011`/`0012`/`0016`, r538

On the `rs_replay` path with `--spec-type draft-mtp`, each GDN verify step (2..4 tokens) ran several small launches
around the short conv and the merged gate/beta projection: the transposing `CONT`, the history/window gathers,
the tail store into the cache row, the gate/beta chain (F32 pair or Q8_0 merged), the pending-input gathers, and
the output gated norm.  The r538 folds (contributor PR #534, register @briansp2020) move all of them into the
window-form conv launch and the GDN launch's norm finisher.  Every switch is default **on**; `=0` restores the
unfolded chain.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_GDN_CONV_REPLAY_WIN` | unset / `1` = on | **kill-switch** | `0` disables the window-form conv launched at the CONT (the CONT + CONCAT + SSM_CONV + SILU path runs) |
| `GGML_CUDA_GDN_CONV_REPLAY_TAIL` | unset / `1` = on | **kill-switch** | `0` disables the tail store written by the window-form conv launch (the CONCAT/CPY runs) |
| `GGML_CUDA_GDN_CONV_REPLAY_ROW` | unset / `1` = on | **kill-switch** | `0` disables the replay-row form (the history/window gathers run and the window conv reads the gathered window) |
| `GGML_CUDA_GDN_FRONT_GB` | unset / `1` = on | **kill-switch** | `0` disables the F32 gate/beta + beta SIGMOID folded into the window-form conv launch (separate F32 `ssm_alpha`/`ssm_beta`) |
| `GGML_CUDA_GDN_FRONT_Q8GB` | unset / `1` = on | **kill-switch** | `0` disables the Q8_0 merged gate/beta folded into the window-form conv launch (`ssm_beta_alpha` Q8_0) |
| `GGML_CUDA_GDN_FRONT_Q8GB_ROWS` | unset / `1` = on | **kill-switch** | `0` disables copying the pending-input gather batch in the Q8_0 conv launch; the batch launches separately |
| `GGML_CUDA_GDN_FRONT_GB_ROWS` | unset / `1` = on | **kill-switch** | `0` disables copying the pending-input gather batch in the F32 conv launch; the batch launches separately |
| `GGML_CUDA_GDN_NG_REPLAY` | unset / `1` = on | **kill-switch** | `0` keeps the GDN-output-norm scan at the first 8 nodes only (the verify-width replay stores are no longer stepped over) |
| `GGML_CUDA_GDN_CONV_REPLAY_ROW_LOG=1` | unset | census | one `gdn_conv_row: device <d> nodes <n>: <N> folded, <M> declined (first reason <r>)` line per graph evaluation |
| `GGML_CUDA_GDN_FRONT_GB_LOG=1` | unset | census | one `gdn_front_gb: device <d> nodes <n>: <N> folded, <M> declined (first reason <r>), <K> gather batches copied` line per graph evaluation |

`GGML_CUDA_GDN_NG_LOG=1` (§49) still proves the GDN launch produced the gated norm.  Gate:
`scripts/gate-gdn-verify-folds.sh` (gate 70) -- the Qwen4 census and every kill-switch stand-down, the same-seed
MTP text across default and all-off, and the Flash-Next F32 arms on 2 devices.

## 63. The server text-reuse splice (`LLAMA_SERVER_TEXT_REUSE`) — block `0016`, r544

When a client sends a generated turn back as text, the server tokenizes it canonically, but the model may have
sampled a different BPE split of the same bytes (`chunkZ`+`Near` vs `chunk`+`ZN`+`ear`).  The token prefix then
ends inside the turn, and a hybrid/recurrent model falls back to the checkpoint before it and re-reads the whole
turn.  `align_task_tokens()` in `tools/server/server-context.cpp` walks the idle slot's cached tokens over the
request's bytes and splices the slot's tokens up to the last point that is also a token boundary of the request;
a special token on either side must be the same token id at the same byte offset, and media in the suffix is
skipped.  The splice runs only for `SERVER_TASK_TYPE_COMPLETION` / `INFILL` tasks with `cache_prompt` enabled, an
idle lora-compatible slot that slot selection can actually pick, and a request whose token array validates
first; `n_cmpl` children inherit the parent's spliced tokens and recomputed `message_spans`.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_TEXT_REUSE` | unset / `1` = on | **kill-switch / A/B** | `0` disables the byte-walk splice and restores token-prefix-only matching (the pre-r544 behaviour).  Any other non-zero value leaves it on.  It changes no arithmetic for a given token sequence, but a warm re-send may evaluate the slot's cached token split instead of the canonical one (which is the point).  Census: `-lv 4` INFO `text reuse: token prefix <p> -> <q> of <c> cached (prompt <n> -> <m> tokens)`; no line means no splice ran. |

**Gate.**  `scripts/gate-server-text-reuse.sh` (gate 71): the default arm evaluates only the new tail and logs the
splice while `LLAMA_SERVER_TEXT_REUSE=0` re-evaluates the full prompt; the special-token guard does not splice
past a plain-text `<tool_call>`; `cache_prompt:false` keeps the canonical tokenization, greedy text and first-token
logprob independent of idle slot state; an out-of-range token id returns HTTP 400 and leaves the server alive;
the `n_cmpl:2` child path completes; a 2-slot `--no-kv-unified` arm splices only for the selected/pinned slot and
not for a pin to another slot; concurrent two-slot and 4-slot `--kv-unified` requests all answer with a clean log;
and an mmproj server still reuses text (the earlier `has_mtmd` early return disabled it for every prompt) while a
real image request is served.


## 64. NemoChonk tensor split and decode folds — blocks `0000`/`0003`/`0005`/`0006`/`0007`/`0010`/`0011`/`0012`/`0016`, r591 (contributor PR #601, register @briansp2020)

The NemoChonk `-sm tensor` implementation and its decode folds.  Every fold is bit-identical to the chain it
replaces and checks RDNA4 (and HIP for the arch gate) before it fires; the rollback-window clamp and the draft
cap are the one behavioural change (NemoChonk under a tensor split).  **r696 (I4 promotion):** the exact
NemoChonk/Qwen4 fusions ported to RDNA3 and RDNA3.5 — GDN front/verify/tail/conv+front, FFN-act Q8_1 decode and
xsplit, HC read/write + RMS-norm prefill and tiny-K, mmvq decode folds (GDN epi direct, row-concat cat/verify/
mixed), router+topk bias fold (512-expert F32 T=1..4), q/k/v direct + qkvz reorder, norm narrow, gfx1151 GDN
gate/beta/row folds — are admitted on `RDNA3 || RDNA4` with all existing kill switches kept.  All are `exact`
(`r696-nemochonk-i4-rdna3`, prefill KLD -0.000000/100.000 % gfx1100 and 0.000000/100.000 % gfx1151 vs all
switches off).  The tuning value is in [`ENVIRONMENT.md`](ENVIRONMENT.md) §64.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_NC_TP_SHEXP` | unset / `1` = on | **kill-switch** | NemoChonk tensor split: split `ffn_up_shexp`/`ffn_down_shexp` across devices; `0` keeps the shared expert mirrored.  HIP tensor split only (`llm_arch_supports_sm_tensor`). |
| `LLAMA_NC_GDN_ORDER` | unset / `1` = on | **kill-switch** | NemoChonk GDN graph build order: projects `wg`/`ssm_alpha`/`ssm_beta` with their chains first, then `wq`/`wk`/`wv` before the concats, so the row-concat fusions see the groups; `0` restores the plain build order. |
| `GGML_CUDA_TINY_K_MM` | unset / `1` = on | **A/B / test** | RDNA4 (and RDNA3/RDNA3.5 since r696) F32 tiny-K matmul kernel (`K`,`M` in `{1,3}`, `N >= 64`, unscaled, not FWHT) and the small-K fallback path (`F32`/`F16`/`BF16` weights, `K <= 8`, `M <= 16`, 2-D, contiguous K) that catches the remaining NemoChonk hyper-connection products before cuBLAS/rocBLAS (issue #605): `0` restores cuBLAS for both; `2` runs both on the tiny-K F32 shapes and compares bits on the host, reporting the mismatch count at exit (synchronous; graphs captured in mode 2 use cuBLAS and are not compared; the other small-K shapes stay on cuBLAS in mode 2). |
| `GGML_CUDA_HC_WRITE_FUSE` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) hyper-connection write (`B + A`) and optional following read in one kernel; `0` off.  Requires `GGML_CUDA_TINY_K_MM=1`. |
| `GGML_CUDA_GDN_EPI_DIRECT` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) GDN alpha/beta epilogue in the direct form (no RESHAPE; beta may have more rows than alpha; includes `Q8_0`); one token by default, 2..4 tokens when `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS` is on, and RDNA4 5..8 with `GGML_CUDA_VERIFY_FOLDS_WIDE` (§86); `0` off. |
| `GGML_CUDA_MMVQ_ROW_CONCAT_CAT` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) q\|k\|v row-concat writes directly into the second CONCAT buffer (the two CONCAT launches are elided); one token by default, 2..4 tokens when `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY_FOLDS` is on, and RDNA4 5..8 with `GGML_CUDA_VERIFY_FOLDS_WIDE` (§86); `0` off. |
| `GGML_CUDA_NC_GDN_FRONT` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) NemoChonk GDN front one-kernel fold (q/k l2 norms, scale, pads, gate pad); `0` off. |
| `GGML_CUDA_NC_GDN_TAIL` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) NemoChonk GDN tail one-kernel fold (gated SILU, RMS norm, norm weight, Q8_1); `0` off. |
| `GGML_CUDA_NC_GDN_VERIFY` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) GDN front/tail folds at the MTP verify width (2..4 tokens, also 2..4 concurrent one-token sequences); the RDNA4 tail also takes 5..8 tokens with `GGML_CUDA_VERIFY_FOLDS_WIDE` (§86); `0` keeps them one-token only. |
| `GGML_CUDA_FFN_ACT_Q8_1` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) decode-side FFN activation chain (SCALE→TANH→SCALE→RELU→SQR) and the down projection's Q8_1 input in one kernel; `0` off.  The separate RDNA3/RDNA4 prefill-side `GGML_CUDA_MMB_FFN_ACT_Q8_1` / `GGML_CUDA_FFN_ACT_F32` are in §10.11. |
| `GGML_CUDA_HC_READ_NORM` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) hyper-connection read folded into the following RMS norm + Q8_1 kernel; `0` off. |
| `GGML_CUDA_HC_WRITE_READ_NORM` | unset / `1` = on | **kill-switch** | RDNA4/RDNA3/RDNA3.5 (r696) hyper-connection write + read + RMS norm + Q8_1 in one kernel; `0` off (also needs `GGML_CUDA_HC_WRITE_FUSE=1` and `GGML_CUDA_HC_READ_NORM=1`). |
| `GGML_CUDA_MOE_RED_RPB` | unset = auto | **A/B / test** | RDNA4 MoE down + weighted-reduction rows per block: auto takes 4 rows/block when 8 leaves fewer than 32 blocks per multiprocessor, else 8; `2`/`4`/`8` force a value; `0` restores the pre-rule 8. |
| `GGML_CUDA_GDN_EPI_LOG` | unset | **census** | (pre-existing, extended) also enables the NemoChonk fold/launch census lines (`nc_gdn_front:`, `nc_gdn_tail:`, `ffn_act_q8_1:`, `row_concat_cat:`, `row_concat_verify:`, `gdn_epi: verify concat`, `hc_read_norm_q8_1:`, `hc_write_read_norm_q8_1:`) plus `qkvz_reorder:` and the `ggml_cuda_tiny_k` / `ggml_cuda_hc_write` exit counters; since r712 each of `nc_gdn_front`, `nc_gdn_tail`, `row_concat_cat`, `row_concat_verify` and the ksplit `gdn_epi` line prints once per token width (1..8, and one `>8`/prefill bucket for the front) rather than only once per band, so a 5..8-token launch is observable beside the 2..4 one; default runs print neither line. |
| `GGML_CUDA_MMVF_STALL_PAD` | `8` | tuning (value) | In [`ENVIRONMENT.md`](ENVIRONMENT.md) §64 (padding block rows for `mul_mat_vec_f`; `8` default, `1` old pad, `0` off at this site). |

## 65. The MoE identity no-split scheduler collapse (`GGML_SCHED_MOE_IDENTITY_NOSPLIT`, block `0012`/`0016`/`0019`, r611/r612)

For a decode-band routed host-expert op (`MUL_MAT_ID`) whose per-device table is a fully-resident identity table
in the MoE expert cache, the scheduler can omit the split input copy and the per-layer split boundary it forces:
the op keeps the host master as `src0` and the CUDA backend serves the table from its identity arena with the raw
routing ids.  Under `-sm tensor` the Meta backend answers all-or-nothing across its simple devices: it derives each
device's slice geometry from the model split-state callback (cached per host master), requires every device's
identity table to match that slice geometry, and gives the child graphs stable metadata-only per-device slice
descriptors (no device allocation/upload).  A device that declines, a partial/failed fill, or a **fused** table
(`n_slices > 0`) keeps the whole table on the normal split path.  A collapsed tensor-split decode graph drops from
~49 splits to ~3; the `mm.cu` last-resort fallback stages one device's slice from the host master using the
registered geometry, with the 512-byte zeroed quantized tail.

**Default ON.**  When the backend hook answers true (identity table, arena armed, no failed fills, within the
decode band and — for Meta — matching slice geometry on every device) the split pass skips the input; when it
answers false, the normal copy and boundary are kept.  Before every compute of a collapsed graph the scheduler
re-asks the backend; a changed answer renews the split graph UIDs so a cached graph does not replay an arena
address it no longer owns, and the per-op fallback (the raw-host-lane fusion stand-down and the `mm.cu`
last-resort staging) keeps a host pointer out of a kernel.  The `-lv 4` line is
`ggml_backend_sched_split_graph: MoE identity no-split: N routed host weight(s) uncopied, graph has M splits`.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_SCHED_MOE_IDENTITY_NOSPLIT` | unset / `1` = on | **kill-switch** | `0` disables the collapse and restores the normal split input copy + per-layer split boundaries on both `-sm layer` and `-sm tensor`.  Any other non-zero value leaves it on.  Inert on integrated devices (they read host memory), and on `-sm tensor` when any device declines, the table is fused, or the split geometry is not representable. |
| `GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK` | unset / `0` = off | **diagnostic** | Simulate scheduler-side fallback for the first `<count>` compute passes of a collapsed graph: marks the entries unserved and renews the graph UIDs.  Scheduler-side only — it does not re-ask the CUDA cache or exercise `mm.cu` staging.  One INFO line says so; `<= 0` / unset disables. |

## 66. RDNA few-waves matmul occupancy (`GGML_CUDA_RDNA_FEW_WAVES`, blocks `0001` + `0007`, r633)

Two bit-identical matmul kernel variants are compiled for fewer waves per SIMD and more VGPRs: the 9..16-column
few-row MMQ WMMA kernel on RDNA3_0, RDNA3_5 and RDNA4 (9 waves for Q4_K/Q5_K/IQ4_NL, 6 for Q6_K; a separate
copy so the <=8-column kernel is untouched), and the 1..8-column Q4_K MMVQ kernel on **RDNA3_0 only** (6 waves,
large dense matrices, 4 rows/block from 6 columns).  Since r690 the few-row multi launch (§67) also runs on RDNA4.  The WMMA copy is 9/6 waves on all three arches; the MMVQ
arm stays RDNA3_0 because the 4-row rule needs that table and 6 waves regressed gfx1151/gfx1201 W=1..8.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_RDNA_FEW_WAVES` | unset / `1` = on | **kill-switch** | `0` restores the default-occupancy kernels for both arms on every arch and also disables the r640 verify-step arms (`GGML_CUDA_MMQ_FEW_MULTI`, `GGML_CUDA_MMVQ_X2_HALF`, §67).  On RDNA3_5/RDNA4 only the WMMA arm exists. |
| `GGML_CUDA_RDNA_FEW_WAVES_LOG` | unset | census (presence) | prints one `-lv 4` INFO line per process per selected shape: `rdna-few-waves: mmq_few_wmma type=.. max_waves=..`, on gfx1100 `rdna-few-waves: mmvq_q4k_wide ncols=.. rows_per_block=.. max_waves=6`, and since r640 `rdna-few-waves: mmq_few_multi type=.. n=.. ncols=..` and `rdna-few-waves: mmvq_q4k_x2_half ncols=.. rows_per_block=4 max_waves=6` (§67).  A value-neutral selection that stopped firing reads identical text, so this census is the only observation. |

**Gate.**  `scripts/gate-rdna-few-waves.sh` (gate 80): default prints the census and the RDNA3_0 MMVQ line (and
none on other arches), kill switch prints none; `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl pass on/off; width probe P=4096
ub=512 KV=iq4_nl PASS with identical arm hashes; Glimmer + DFlash greedy text identical; GPU journal clean.
Numeric register: `scripts/numeric-defaults.tsv` row `r633-rdna-few-waves`.

## 67. RDNA verify-step savings and derived FA bitmap reuse (`GGML_CUDA_MMQ_FEW_MULTI`, `GGML_CUDA_MMVQ_X2_HALF`, `GGML_CUDA_FA_KQ_DERIVED_REUSE`, blocks `0004`/`0007`/`0011`/`0012`/`0016`, r640 + r690)

Three bit-identical default-on mechanisms (contributor PR #644, register @Radu0120).  All three are exact, so the
presence-only censuses are the non-vacuity oracle and `=0` is the kill switch / A-B arm.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMQ_FEW_MULTI` | unset / `1` = on | **kill-switch** | `0` disables the single wide few-row WMMA launch for neighbouring dense MUL_MATs sharing src1 at 9..16 columns on RDNA3_0 **and RDNA4 (since r690)** (`mmq-few.cu`/`mmq-few.cuh` block `0007`, folded lines in `0016`, try-fuse hook block `0011`); also off with `GGML_CUDA_RDNA_FEW_WAVES=0`; RDNA3_5 (gfx1151) stays inert.  Census under `GGML_CUDA_RDNA_FEW_WAVES_LOG=1`: `rdna-few-waves: mmq_few_multi type=.. n=.. ncols=..`. |
| `GGML_CUDA_MMVQ_X2_HALF` | unset / `1` = on | **kill-switch** | `0` disables the RDNA3_0 Q4_K MMVQ repacked-activation kernel on large dense matrices at 7..8 columns (`vecdotq.cuh`/`mmvq.cu`/`mmvq-ksplit-body.inc` block `0007`, dispatch + Q8_1 cache `layout=1` block `0012`); since r678 the size floor is 27M weights at 8 columns and 48M at 7 columns (`ncols*nrows`); also off with `GGML_CUDA_RDNA_FEW_WAVES=0`.  Census: `rdna-few-waves: mmvq_q4k_x2_half ncols=.. rows_per_block=4 max_waves=6`. |
| `GGML_CUDA_FA_KQ_DERIVED_REUSE` | unset / `1` = on | **kill-switch** | `0` restores the per-layer build of the derived FA kq bitmap (single-sequence prefill, all arches; block `0004`).  The bitmap is built once per mask per graph evaluation into one of four 4 KiB context slots (16 KiB total, allocated on first use, never during capture; keyed by evaluation, the three compact mask tensors, their shapes and the stream).  Census under `GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1`: `FA_KQ_DERIVED_CENSUS dev=.. reuse=on|off calls=.. built=.. reused=.. declined off=.. noeval=.. size=.. capture=.. nomem=.. full=..` at teardown, calls counted in both arms. |

**Gate.**  `scripts/gate-rdna-verify-step.sh` (gate 85): W16 census (`mmq_few_wmma`; gfx1100/gfx1201 `mmq_few_multi`, gfx1151 inert) and W8 census (gfx1100 `mmvq_q4k_x2_half`, other arches inert), per-switch controls and `GGML_CUDA_RDNA_FEW_WAVES=0` silent; derived census on/off; `MUL_MAT q4_K` and `FLASH_ATTN_EXT -p derived=1` default/off; width probe P=4096 ub=512 KV=iq4_nl on/off identical `arm=` hashes; DFlash2 `n_max 15` greedy text identical default vs all three off; GPU journal clean.  Numeric register rows `r640-mmq-few-multi`, `r640-mmvq-x2-half`, `r640-fa-kq-derived-reuse`.


## 68. (pointer) multimodal-projector host weights -- an end-user option, not a diagnostic

The block `0018` `--mmproj-host-weights` / `LLAMA_ARG_MMPROJ_HOST_WEIGHTS` option is catalogued in
[`ENVIRONMENT.md`](ENVIRONMENT.md) §68.  The two scheduler-owner controls it uses
(`ggml_backend_sched_set_stage_min_tokens` and `ggml_backend_sched_set_offload_all`, block `0012`) are API only and
have no environment variable.  The `-lv 4` census, mechanism and gate 86 (`scripts/gate-mmproj-host-weights.sh`) are
recorded in `patches/README.md` 261225.023, `benchmarks/2026-12-25-pr647-mmproj-host-weights.md` and `INVARIANTS.md` r641.


## 69. (pointer) CPU-miss MoE expert pool -- permanently opt-in, default OFF, not a default-on diagnostic

The CPU-miss MoE expert pool (`MOE_CPU_MISS_POOL` and its tuning variables, blocks `0001`/`0012`/`0016`,
r642, contributor PR #645; hardening PR #657 at r648; permanent opt-in validated at r662) ships
**default OFF**: the maintainer's decision (2026-12-27) declined the default-on promotion because the
active CPU/GPU arithmetic is intentionally not greedy-identical (`GREEDY-PURITY.md` §130; reaching KLD
0.001368 / 98.413 %, active text differs on some shapes; `INVARIANTS.md` r662).  The mode switch and
all tuning values are catalogued in [`ENVIRONMENT.md`](ENVIRONMENT.md) §69.  Gate 87
`scripts/gate-moe-cpu-pool.sh` pins the default-off inertness, the opt-in mechanism/census, the
auto-oracle startup bench and the 0-ULP GPU fallback.  Since r728 (contributor PR #712) the pool takes
an `RDNA4_V1` route on concrete `gfx1200`/`gfx1201` where `Q4_K`/`IQ3_S`/`IQ2_S` are bit-identical to
the GPU path (65152 B doorbell, multi-wave GPU GLU handoff, legacy 8192-float cap isolated to
non-RDNA4 routes and `gfx12-generic` rejected by a concrete `gcnArchName` guard); `Q6_K`/`Q8_0` and
`gfx1100`/`gfx1151` remain non-exact and the default stays OFF.  Since r731 (contributor PR #716) `auto`
mode starts in a dormant pre-gate (`pregate_dormant_init`) until sustained decode-band cold traffic and
the OS idle-core budget admit it; `MOE_CPU_PREGATE_DISABLE=1` is its kill-switch (restores the immediate
pre-r731 auto oracle / startup micro-bench).  The pre-gate thresholds are tuning values catalogued in
[`ENVIRONMENT.md`](ENVIRONMENT.md) §69.  Two diagnostics live here:

**r738 (contributor PR #718):** the opt-in pool's **v8 L3 in-place** and **async L3->L2 promotion** are
default-on sub-features of an enabled pool, each with a kill switch below; the matching tuning values
(`MOE_V8_PROMOTE_MAX_GBPS`, `MOE_V8_PROMOTE_MAX_EXPERTS_PER_TOK`,
`MOE_CPU_PREGATE_V8_L3_MIN_MIB_PER_TOK`, `MOE_CPU_PREGATE_V8_L3_EXCESS_MIB`) are in
[`ENVIRONMENT.md`](ENVIRONMENT.md) §69.  The `-lv 4` exit census adds `moe_cpu_pool: v8 l3_inplace_jobs=...
l3_promote_ok=... l3_promote_skip_1hit=... l3_promote_skip_bw=... l3_host_rescues=...
l3_fault_latched=...`; a host-request decode error sets `status=7` and the fault latch freezes L3 for the
rest of the run (`failing closed to v7.1b L2-only`).

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_CPU_MISS_POOL_INJECT_FAULT` | unset (`none`) | diagnostic | Test-only fault injection for the true GPU fallback arms: `timeout` skips the first host `done_seq` publish and shortens the wait spin cap (`status=6`), `invalid` forces the first host request invalid (`status=1`), `overflow` forces a publish-time overflow (`status=4`).  Each makes the delegated rows recompute on the GPU (0-ULP vs off) and counts `gpu_fallbacks=N`; `0`/`none`/`off`/`false`/`no`/unrecognized is inert.  Requires `MOE_CPU_MISS_POOL` enabled; gate 87 exercises all three. |
| `MOE_CPU_PREGATE_DISABLE` | unset / `0` = pre-gate ON in `auto` | **kill-switch** | `1` disables the r731 dormant pre-gate in `MOE_CPU_MISS_POOL=auto` mode and restores the pre-r731 immediate startup oracle: startup `cpu_bench`, worker threads and the ABBA wall-step oracle at arm time.  Inert when `MOE_CPU_MISS_POOL` is unset/`0` or an explicit `MOE_CPU_MISS_POOL_PCIE_FRAC` is set; gate 87 `auto_legacy_c` exercises it. |
| `MOE_CPU_V8_L3_INPLACE` | unset / `1` = on (when pool enabled) | **kill-switch** | `0` disables the r738 v8 L3 in-place CPU path (15-bit `0x7FFF` sentinel) and restores the pre-r738 v7.1b L2-only pool (`MOE_CPU_V8_L3_INPLACE=0`; gate 87 `l3_off_c` exercises it).  Inert when `MOE_CPU_MISS_POOL` is unset/`0`. |
| `MOE_CPU_V8_PROMOTE` | unset / `1` = on (when pool enabled) | **kill-switch** | `0` disables the post-DONE async L3->L2 promotion while keeping the v8 L3 in-place reads (also disabled automatically if v8 L3 fails closed via the device fault latch).  Inert when `MOE_CPU_MISS_POOL` is unset/`0`. |

The r648 hardening also adds `-lv 4` census counters (`graph_invalidations=...`,
`l2_fence_fallbacks=...`, `gpu_fallbacks=...`) and logs `moe_cpu_pool: dev N oracle ...` / `graph
invalidated (...)` lines; those are diagnostics only and need no knob.

## 70. NemoChonk prefill promotion — default-on kill switches, A/B arms and retained censuses (blocks `0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`, r656)

The NemoChonk prefill campaign subset promoted from `archive/work/nemochonk-prefill/` into `v20-9c6a37dab-r656` ships
**default ON behind named `FEATURE=0` kill switches** (a feature is on when the variable is unset/empty/non-zero;
`0` restores the pre-promotion path).  No switch is needed to run the delivery; `LLAMA_NEMOCHONK_SPARSE_ATTN=0`
(with `LLAMA_NEMOCHONK_FILTERED_INDEXER=0`) restores the pre-promotion dense attention/indexer family (the
`family-switch` numeric row `r656-nemochonk-sparse-attn`, `GREEDY-PURITY.md` §132), and every other promoted
mechanism is bit-identical (`exact`, 0.000000 / 100.000 %).  The old WIP bitmask switches
(`LLAMA_NEMOCHONK_SPARSE_TOPK`, `LLAMA_NEMOCHONK_INDEXER_TOPK`, `LLAMA_NEMOCHONK_STEP5`, `LLAMA_NEMOCHONK_STEP6`,
`LLAMA_NEMOCHONK_MXFP4_EXPERT`) are retired and unread; some inline campaign comments still say "WIP/default off"
but the shipped defaults are the ones in this table.  Retained diagnostics are listed after the kill switches.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_NEMOCHONK_SPARSE_ATTN` | unset / `1` = on | **kill-switch** | `0` restores the pre-promotion dense attention path for NemoChonk DSA/MQA layers instead of the direct sparse top-k attention path (block `0004`/`0012`).  The direct path is taken at prefill widths (`n_tokens > 8`); decode/verify batches (`n_tokens <= 8`) build the dense top-k mask fallback so the q8_0 tile kernel honours top-k.  **r696:** the direct head-256 sparse MMA prefill path is admitted on RDNA3/RDNA3.5 (`gfx >= 0x1100`) as well as RDNA4, and the derived-mask dense-parts prefill indexer + Q8_0-key WMMA4 reaches gfx11 through the existing switches (`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` / `GFX1100=0` kill the indexer arms; `LLAMA_NEMOCHONK_SPARSE_ATTN=0` restores the dense top-k mask).  Family switch: dense greedy text differs on a near-tie (`113 chars sha=08925572e725` vs sparse `117 chars sha=77e8cc853f26`); r696 rows `r696-i5-nemochonk-sparse-indexer-rdna3` and `r696-i5-indexer4-gfx1100`.  `LLAMA_NEMOCHONK_FILTERED_INDEXER=0` restores the dense indexer score path too. |
| `LLAMA_NEMOCHONK_FILTERED_INDEXER` | unset / `1` = on | **kill-switch** | `0` restores the pre-promotion dense lightning-indexer path (full score rows) instead of the filtered/streamed indexer + exact top-k op (blocks `0010`/`0012`).  The fused op is used for prefill widths (`tokens >= 64`); narrow batches (decode/verify/short tails) keep the dense reference indexer + generic top_k, because the fused op's 8-token block grid collapses to one block per layer at decode and serialises the KV scan. |
| `LLAMA_NEMOCHONK_STEP3` | unset / `3` = on | **kill-switch** | `0` disables the NemoChonk prompt-pass staging fixes (block `0012` scheduler: stage-first decision, per-pass staging/gather selection, tail chunk gather — the tail chunk gather honors `sched_input_gatherable()` and does not fire at or below the decode/verify band, r714/PR #703).  Any non-zero value (or unset) keeps mode 3.  Bit 0 (stage-first) requires the first wide graph to be at least 2048 tokens; a shorter first prompt keeps the gather (issue #669).  Census line under `LLAMA_NEMOCHONK_STEP3_CENSUS=1`. |
| `GGML_CUDA_MMB_ROUTED_RDNA4` | unset / `1` = on | **kill-switch** | `0` restores stock routed MMQ for MXFP4 on RDNA4; the default runs the exact grouped INT8-WMMA routed-expert path with tail-aware tiling (`BN=128/96/64/32`, block `0006`).  Census under `LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1`. |
| `GGML_CUDA_FUSE_GDN_FRONT_PREFILL` | unset / `1` = on | **kill-switch** | `0` disables the NemoChonk GDN front fold at prefill widths (block `0016` matcher over the `0005` front kernels).  Census under `LLAMA_NEMOCHONK_STEP5_CENSUS=1` (`gdn_front_fold`). |
| `GGML_CUDA_GDN_QKV_DIRECT` | unset / `1` = on | **kill-switch** | `0` disables the q/k/v direct-store concat fusion at prefill widths (block `0016`).  Census under `LLAMA_NEMOCHONK_STEP5_CENSUS=1` (`qkv_direct_store`). |
| `GGML_CUDA_MMB_ACT_Q8_XSPLIT` | unset / `1` = on | **kill-switch** | `0` disables the cross-split routed-activation Q8_1 cache hand-off (the up+activation split producer writes the Q8_1 cache the next split's down `MUL_MAT_ID` consumes; block `0006`/`0016`).  Census under `LLAMA_NEMOCHONK_STEP6_CENSUS=1` (`act_q8_xsplit`). |
| `LLAMA_NEMOCHONK_INDEXER_MASK_SKIP` | unset / `1` = on | **kill-switch** | `0` disables the indexer masked-key skip (whole 64-key tiles whose mask is `-INFINITY` are skipped; block `0010`).  Census under `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1` (`mask_skipped=...`). |
| `GGML_CUDA_GDN_FRONT_128T` | unset / `1` = on | **kill-switch** | `0` restores the 256-thread `nc_gdn_front_kernel<256>` front form; the default runs the 128-thread `nc_gdn_front_kernel<128>` form at `ncols == 128 && nh*r <= 128` (same four-warp reduction order, block `0007`/`0016`).  Census `NEMOCHONK_STEP6 gdn_front_b128 ... nthreads=128` under `LLAMA_NEMOCHONK_STEP6_CENSUS=1`. |
| `GGML_CUDA_FUSE_HC_PREFILL_NORM` | unset / `1` = on | **kill-switch** | `0` disables the NemoChonk prefill hyper-connection read/write + RMS_NORM + BF16 src1 fusion (block `0007`).  Census `NEMOCHONK_STEP6_PREFILL_NORM ...` under `LLAMA_NEMOCHONK_STEP6_CENSUS=1`. |
| `LLAMA_NEMOCHONK_DERIVED_MASK` | unset / `1` = on | **kill-switch** | `0` restores the packed dense `[n_kv, T]` kq mask (and the pre-promotion host compute-buffer margin): the default uses the derived causal kq visibility state for the indexer top-k, sparse union/membership and FA, and adds the 2 % host compute-buffer margin (blocks `0012`/`0016`).  Census `sparse FA census ... mask=0.0 MiB derived=1` vs off `mask=131.9 MiB derived=0`. |
| `LLAMA_NEMOCHONK_INDEXER_FILTER_OPT` | unset / `1` = on | **kill-switch** | `0` disables both STEP 6 bits 4+5: the indexer filter K-tile bound from the derived visibility window and the once-per-call `half2` pre-dequant of the indexer K cache (block `0010`).  Census `filter_opt ktile_bound=1 ... k_half_predequant=1`. |
| `GGML_SCHED_SPLIT_AFTER_DOWN` | unset / `1` = on | **kill-switch** | `0` disables the router host-weight split prefetch (block `0019`).  With the **delivery expert cache active** a prefill routed host-weight down projection (identified by tensor name `ffn_down`) closes its scheduler split right after the op so the next down-table fill overlaps the tail; with the **cache disabled/streamed** (`MOE_EXPERT_CACHE_MIB=0`) every routed host-weight op (gate, up and down) closes a split so the per-table split granularity is restored (issue #676).  Active only with the staging pipeline and a non-pool-backed (pinned) host master; pool-backed tables (`--host-experts pool`) skip the split (issue #669).  `-lv 4` line `split-after-down prefetch: 28 down-table split(s) closed after the routed op; graph has 86 splits`. |
| `GGML_CUDA_RMS_NORM_NARROW` | unset / `1` = on | **kill-switch** | `0` disables the one-warp narrow RDNA4 `rms_norm_f32<32,4,false>` for `ncols <= 128` (block `0007`). |
| `GGML_CUDA_GDN_SCAN_BV32` | unset / `1` = on | **kill-switch** | `0` restores the previous scan width; the default launches the RDNA4 BF16 chunked-GDN scan templated with `BV=32` when the real value width is 64 (`v_valid` rectangular form, block `0005`).  Census `NEMOCHONK_STEP6 gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`. |
| `GGML_CUDA_GDN_TAIL_PREFILL` | unset / `1` = on | **kill-switch** | `0` disables the NemoChonk GDN prefill tail fusion (block `0007` `nc_gdn_tail_prefill_kernel`).  Census `NEMOCHONK_STEP6_TAIL_PREFILL dev=0 calls=... bf16_writes=...`. |
| `GGML_CUDA_GDN_KKT_STAGE_K` | unset / `1` = on | **kill-switch** | `0` disables staging the KKT gram kernel's K rows in BF16 LDS (block `0005`).  Census `NEMOCHONK_STEP6 kkt_stage_k hg=1 H=24 ...`. |
| `GGML_CUDA_FFN_ACT_BF16_PRODUCER` | unset / `1` = on | **kill-switch** | `0` disables the `ffn_act_f32` RNE BF16 producer copy into `bf16_src1_cache` when feeding a dense BF16 GEMM (block `0016`).  Census `NEMOCHONK_STEP6 ffn_act_bf16 k=24576`. |
| `GGML_CUDA_GDN_CONV_FRONT_FUSE` | unset / `1` = on | **kill-switch** | `0` restores the direct GDN prefill conv + separate front kernels; the default runs the fused `nc_gdn_conv_front_{qk,v}_kernel` pair and never writes the 67.6 KB/token F32 `mixed` conv+silu output (block `0005`, held `x_root` alloc deps).  Census `NEMOCHONK_STEP6 conv_front_fused C=16896 T=8188 ...`. |

Retained campaign diagnostics and censuses (never needed to run the delivery; the census lines are `-lv 4` INFO
and several sync per call/row so they are not timing arms):

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS` | unset | census | Presence/`1` prints the sparse FA census once per shape including union-row stats (`sparse FA census: n_kv=... n_tokens=... union_total=... union_mean=... mask=... derived=...`).  Also printed (without union stats) when `LLAMA_NEMOCHONK_STEP6_CENSUS` asks for it. |
| `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS` | unset | census | Presence/`1` prints the filtered indexer per-call census (`indexer-topk census: n_kv=... rows=... cand_mean/max... mask_skipped=...` and `filter_opt ...`), synchronising the stream. |
| `LLAMA_NEMOCHONK_INDEXER_TOPK_FALLBACK` | unset | test hook | Presence/`1` forces the dense full-score fallback path inside `ggml_cuda_lightning_indexer_topk`, the non-vacuity control that shows the filtered path really changed (`stats.forced`).  Never a timing arm. |
| `LLAMA_NEMOCHONK_INDEXER_TOPK_DEBUG` | unset | diagnostic | With the indexer census on, prints per-row candidate counts/flags for the debug window (bounded print count); syncs, never a timing arm. |
| `LLAMA_NEMOCHONK_STEP3_CENSUS` | unset | census | Presence/`1` prints the per-pass staging decision/census (`STEP3 stage-first ...`, `STEP3 pass census: n_tok=... staged_tables=... host_bytes=... rows_per_expert=...`) and tail-gather lines. |
| `LLAMA_NEMOCHONK_STEP5_CENSUS` | unset | census | Presence/`1` prints the GDN front-fold and qkv direct-store censuses (`NEMOCHONK_STEP5 gdn_front_fold ...`, `qkv_direct_store ...`, `gdn_rect_scan ...`). |
| `LLAMA_NEMOCHONK_STEP6_CENSUS` | unset | census | Presence/`1` prints the STEP 6 aggregator (`NEMOCHONK_STEP6_CENSUS dev=.. mode=.. act_q8_xsplit=.. producers=.. consumers=.. buf=..`) and enables the STEP 6 feature censuses (`conv_front_fused`, `gdn_scan_bv32`, `kkt_stage_k`, `TAIL_PREFILL`, `PREFILL_NORM`, `ffn_act_bf16`, `gdn_front_b128`, `sparse FA census`). |
| `LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS` | unset | census | Presence/`1` prints the routed MXFP4 grouped-path census (`NEMOCHONK_MXFP4_EXPERT_CENSUS dev=.. mode=.. path=.. calls=.. tokens=.. slots=.. experts=.. tiling=tail_32_64_96_128`), absent when `GGML_CUDA_MMB_ROUTED_RDNA4=0`. |
| `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG` | unset | diagnostic | Per-call row-count distribution (`NMX_ROWS ... buckets[...]`); `cudaStreamSynchronize` per call, never a timing arm. |
| `LLAMA_NEMOCHONK_CONV_FRONT_DEBUG` | unset | diagnostic | Prints the first conv+front matcher decline reasons (device/stream, struct shape, deferred state gather, null data, output not COMPUTE, output overlaps input). |

**Numeric policy.**  `scripts/numeric-defaults.tsv` carries one `family-switch` row (`r656-nemochonk-sparse-attn`,
base PPL 6.5213, control PPL 6.5258, candidate 0.000589 / 98.852 %, same-kernel ub4096 control 0.000558 / 98.999 %,
`GREEDY-PURITY.md` §132/§46) and 17 `exact` rows, one per remaining promoted default-on mechanism.
**Gate evidence:** `archive/work/nemochonk-prefill/MEASUREMENTS.md` §22-§23,
`benchmarks/2026-12-26-nemochonk-prefill-promotion.md`, `WORKLOG.md` 261226.024.

## 71. The r667 NemoChonk decode-width indexer + sparse attention and the covering host-pool partial repair (blocks `0008`/`0010`/`0012`, r667) — default-on kill switches and diagnostics

Three default-on mechanisms promoted from `archive/work/nemochonk-prefill/` in `v20-9c6a37dab-r667`.  Each is **ON when its
variable is unset/empty/non-zero** (`0` restores the pre-r667 path); none is needed to run the delivery.

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_HOST_POOL_PARTIAL_REPAIR` | unset / `1` = on | **kill-switch** | `0` restores the pre-r667 asynchronous cold map for a PARTIAL covering host pool (`-lme mirror` / `--host-experts pool`: the pool's host side covers the whole set while the device arena has `slots < n_experts`).  The default routes such a table through the sub-mirror current-routing miss/repair path (the issue #653 fix, extended from pinned partial masters to covering pools) and leaves non-resident map entries at `-1` so the repair runs on the CURRENT routing before the GEMM; `=0` seeds the pool cold ids for every non-resident expert as before (blocks `0008`/`0012`).  Placement path only, same expert bytes: `exact` row `r667-host-pool-partial-repair`.  `-lv 4` teardown `device remap sub-mirror: submirror_hits=... submirror_repairs=... submirror_fallbacks=0 (..., enabled=1)` is present on the default covering-pool arm and absent with `=0`.  Gate: `scripts/gate-moe-devremap-partial.sh` (gate 88, `pool-*` arms). |
| `LLAMA_NEMOCHONK_DECODE_INDEXER` | unset / `1` = on | **kill-switch** | `0` restores the dense reference lightning indexer (`ggml_lightning_indexer` + `ggml_top_k`) at decode width (`tokens <= 7`).  The default runs the fused `ggml_lightning_indexer_top_k` decode path: warp-cooperative score/filter matching `lightning_indexer_kernel_vec`, one block per 64-key tile/row, parallel block-scan merge, 4-bit ballot sorted select (ascending key order for VALID rows; rare invalid rows sorted by a guard kernel); `tokens == 8` stays on the dense reference (block `0010` + the wiring in `0012`).  `exact` row `r667-nemochonk-decode-indexer`.  With `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1` the decode-width `indexer-topk census: n_kv=... n_tokens=<=7` / `rows=` lines appear only on the default; take that census with `GGML_CUDA_DISABLE_GRAPHS=1` for decoded shapes (the census synchronises the stream and is skipped under graph capture).  Gate: `scripts/gate-nemochonk-decode.sh` (gate 91). |
| `LLAMA_NEMOCHONK_DECODE_SPARSE` | unset / `1` = on | **kill-switch** | `0` restores the r657 dense `[n_kv, n_tokens]` top-k mask + dense attention fallback at `n_tokens <= 8` for **every** KV type.  The default routes that width through a sparse form: F16 K/V uses the sparse tile kernel over the dense top-k mask (`attn_n_kv_max = n_top`, r671), and the other KV types use the existing `kv_rows` + compact-mask form (`flash_attn_ext_vec`; when the fused decode indexer is active and `top_k` is a power of two `<= 4096`, key type not F16/F32, it uses the already-ascending op output and skips the 2048-element rows `argsort`) (block `0012`).  Kernel-family switches: `family-switch` rows `r667-nemochonk-decode-sparse` (q8_0 `kv_rows`) and `r671-nemochonk-decode-sparse-f16` (F16 sparse tile); greedy text may differ (the 131K `n=512` q8_0 arm flips; F16 8K default `c9756d944848` vs nospares `6dc6594e5d70`; the pinned 131K `n=64` prefix matches `271c568b23d5`).  Gate: `scripts/gate-nemochonk-decode.sh` (gate 91, q8_0 + F16 arms). |

Diagnostics: the three kill switches are the only new variables.  The `LLAMA_NEMOCHONK_INDEXER_TOPK_FALLBACK=1` test
hook (already in §70) now initialises the decode `row_flag` so a forced-fallback decode arm still emits ascending rows;
the indexer census under graph capture skips its host-side synchronise and prints `stats_available=0` instead of aborting.

**Numeric policy.**  `scripts/numeric-defaults.tsv` carries `r667-host-pool-partial-repair` (`exact`, base PPL 6.5231,
control PPL 6.5277, -0.000000 / 100.000 %), `r667-nemochonk-decode-indexer` (`exact`, ub=1 decode-width point, base PPL
7.2137, 0.000000 / 100.000 %), `r667-nemochonk-decode-sparse` (`family-switch`, same point, base PPL 7.2156,
0.000509 / 98.876 %; `GREEDY-PURITY.md` §133) and the r671 F16 sibling `r671-nemochonk-decode-sparse-f16`
(`family-switch`, F16 KV ub=1 point, base PPL 7.2074, 0.000054 / 99.805 %; `GREEDY-PURITY.md` §134).  Evidence:
`benchmarks/2026-12-27-nemochonk-decode-promotion.md`,
`benchmarks/2026-12-27-pr672-nemochonk-f16-sparse-decode.md`,
`archive/work/nemochonk-prefill/MEASUREMENTS.md` §30-§32, `WORKLOG.md` 261227.020 / 261227.028.

## 72. The Muse Glimmer sandwich-norms fusion (`GGML_CUDA_FUSE_NORM_PP`, block `0011`, r674, contributor PR #674)

`ggml_cuda_rms_norm_post_pre_try_fuse()` (`norm.cu`) runs a Muse Glimmer layer's post-attention / post-FFN norm +
residual (`RMS_NORM MUL ADD`) and the next input norm (`RMS_NORM MUL`) with its Q8_1 rows as ONE
`rms_norm_post_pre_f32` launch for 1..8 rows and 1024 <= ncols <= 8192 (`ncols % Q8_1 == 0`).  Each half repeats
`rms_norm_f32` (the scalar wide form) and `rms_norm_q8_1_f32`'s code; it is bit-identical on RDNA3_0 and RDNA4
(default ON there, `GGML_CUDA_FUSE_NORM_PP=0` off, `=1` every arch).  RDNA3_5 is not default-on: forced `=1`
measured -0.000002 KLD / 100.000 % at ub8.  The matcher lives in the `RMS_NORM MUL ADD` arm of
`ggml_cuda_try_fuse()` behind `norm_q8_1_match(i+3)` and carries its own alias rule (add may alias x/r exactly,
mul2 may alias x/r for one row / exactly for several, never weights or each other).  `GGML_CUDA_FUSE_NORM_PP` is
a **kill-switch** (default ON on RDNA3_0/RDNA4); `GGML_CUDA_FUSE_NORM_PP_CENSUS=1` is a **diagnostic**:
`NORM_PP FUSE <add> + <mul2> ncols=<n> rows=<r> q8_1=<0|1>` once per output name and row class, and
`NORM_PP REFUSE <add> <reason> rows=<r>` once (INFO, so `-lv 4`).  Gate: `scripts/gate-glimmer-norms.sh` (gate 92);
`exact` register row `r674-glimmer-sandwich-norms`; `GREEDY-PURITY.md` §136; `INVARIANTS.md` r674.

## 73. The r680 RDNA4 Q8_0 sparse tile attention and Q8_0 indexer WMMA paths (blocks `0000`/`0012`, r680, contributor PR #679) — default-on kill switches

Two default-on RDNA4 mechanisms added in `v20-96585a55b-r680`.  Each is **ON when its variable is unset/empty/non-zero**
(`0` restores the pre-r680 path); no switch is needed to run the delivery.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_FA_TILE_Q8_SPARSE` | unset / `1` = on | **kill-switch** | `0` restores the pre-r680 Q8_0 decode/verify attention path (`kv_rows` + compact-mask graph branch; the Q8_0 tile kernel stays dense) and, since r684, restores the 12-head `gqa_min` threshold in `ggml_cuda_get_best_fattn_kernel`.  Default on RDNA4 only, at `n_tokens <= 8` and Q8_0 K/V: the sparse tile kernel reads the top-k rows of the raw cache through the native Q8_0 tile loader's indirect arm (`use_rows` in `flash_attn_tile_load_tile_native`) instead of `kv_rows`; other arches keep `kv_rows`.  **r684:** the RDNA4 Q8_0 sparse-tile `gqa_min` is lowered from 12 to 8 heads per KV head when `K->ne[3] == 1` (block `0016`), so an 8-head-per-KV layer (NemoChonk) takes the sparse tile kernel at decode/verify width; `=0` puts both the pre-r680 route and the 12-head threshold back.  Family-switch rows `r680-q8-sparse-tile` (0.000569 / 99.218 %, base PPL 7.2090, control PPL 7.2101, same-kernel control 0.000620 / 98.779 %) and `r684-q8-sparse-tile-gqa8` (0.001019 / 98.502 %, base PPL 7.1434, control PPL 7.1471, same-kernel `-ub 4` control 0.001592 / 97.329 %).  Census under `LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1` (`sparse FA census: ... n_tokens <= 8, ncols1=1` on RDNA4, absent under `=0`).  Gate: `scripts/gate-nemochonk-decode.sh` (gate 91, q8 census arms) and `scripts/gate-nemochonk-prefill.sh` (gate 93, the 8-head family-switch KLD point). |
| `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` | unset / `1` = on | **kill-switch** | `0` restores the pre-r696 fallback for the RDNA3_0 4-head WMMA4 indexer (RDNA3_5 stays on; `GGML_CUDA_LIGHTNING_INDEXER4_GFX1201=0` is the RDNA4 kill switch).  r696 flips the default ON for RDNA3_0 (RDNA3_5/RDNA4 were already on) so the I5 derived-mask/Q8_0-key WMMA4 indexer is default-on on gfx1100 too; family-switch row `r696-i5-indexer4-gfx1100` (Qwen4 gfx1100 ctx 16384 ub1024 vs env-off `-0.000007 / 100.000 %`, control 0.019134 / 94.897 %, base PPL 4.0130 / control 4.0231), greedy text unchanged `97 chars sha=01bd36d716b0` default/off/on, `LIGHTNING_INDEXER` 374/374 both boxes. |
| `GGML_CUDA_LIGHTNING_INDEXER4_Q8` | unset / `1` = on | **kill-switch** | `0` restores the pre-r680 Q8_0 indexer path (fused filtered decode indexer at decode width where enabled, filtered prefill; generic `ggml_cuda_lightning_indexer` elsewhere).  Default on RDNA4 and, since r696, RDNA3/RDNA3.5: Q8_0 indexer keys take the 4-head WMMA4 dense kernel (`ggml_lightning_indexer` + `ggml_top_k`) at decode/verify width (`tokens <= 8`), and on RDNA3/3.5 the I5 patch also admits the derived-mask dense-parts prefill indexing through the gfx11 WMMA4 keyreg Q8_0 arm (RDNA3_0's arm is default ON since r696 with `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=0` as its kill switch; RDNA3_5 is always on).  **r684:** prefill also takes the WMMA Q8_0 indexer where the dense indexer scores in parts (derived kq mask active, at most 512 tokens per device, 0.5 GiB at 262144 cells — PR #682 patch 0007; r696 extends this reach to RDNA3/RDNA3.5); other prefill shapes keep the fused filtered op, so the whole `[n_kv, tokens]` score matrix is still not materialised (the r680 PR's all-width form cost +1.7 GiB VRAM at ub 1024 and OOM'd the 2x R9700 262144-context `-ub 2048` shape).  `=0` restores the filtered/generic path at every width.  `GGML_CUDA_LIGHTNING_INDEXER4_GFX1201=0` still disables all RDNA4 WMMA4 indexer arms.  Family-switch rows `r680-q8-wmma-indexer` (0.000447 / 99.072 %, base/control PPL 7.2181, same-kernel control -0.000000 / 99.951 %) and `r684-q8-wmma-indexer-prefill` (ctx 8192, 1 GPU, q8_0, `-ub 1024`/control `-ub 512`: 0.001197 / 98.095 %, base PPL 6.5224, control PPL 6.5214, control 0.001337 / 97.851 %).  Gate: gate 91 (RDNA4 default logs no decode-width indexer census; `=0` restores the r667 filtered census) and gate 93 (`scripts/gate-nemochonk-prefill.sh`, prefill family-switch point). |

The r680 RDNA4 4-head indexer kernels themselves (`qsa_indexer_gfx12_batch` / `_pack`) have no switch; they are
bit-identical to the keyreg kernel (`r680-rdna4-indexer-kernels`, F16 two-build KLD 0.000000 / 100.000 % at ub1024,
base PPL 7.2096).  With `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`, `LLAMA_NEMOCHONK_DECODE_INDEXER=0` / `DECODE_SPARSE=0`
retain their §71 meanings for the filtered/kv_rows paths.  Evidence:
`benchmarks/2026-12-28-pr679-rdna4-indexer-q8-decode.md`, `INVARIANTS.md` r680, `WORKLOG.md` 261228.008.

## 74. (pointer) upstream SYCL `GGML_SYCL_DNN_DETERMINISTIC` — upstream-owned, out of scope

`GGML_SYCL_DNN_DETERMINISTIC` is an upstream-owned, SYCL-only diagnostic/option introduced by upstream
`27f9abaa5` (read only in `ggml/src/ggml-sycl/ggml-sycl.cpp` under `GGML_SYCL_DNNL`; default `0`, value-gated
`1` asks oneDNN deterministic matmul; documented in upstream `docs/backend/SYCL.md`).  It is **out of scope for
this AMD/ROCm delivery**: no delivery code reads it and it is not part of any supported HIP/ROCm configuration.
The catalogue note is in [`ENVIRONMENT.md`](ENVIRONMENT.md) §74.

## 75. The r684 NemoChonk prefill integration (blocks `0000`/`0001`/`0004`/`0007`/`0012`/`0016`, r684, contributor PR #682) — default-on kill switches and diagnostics

Seven default-on mechanisms from PR #682, folded into the existing layer blocks.  Each is **ON when its variable is
unset/empty/non-zero** (`0` restores the pre-r684 path); none is needed to run the delivery.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_TOP_K_FILTER` | unset / `1` = on | **kill-switch** | `0` restores the pre-r684 five-pass radix `top_k` for long rows (block `0007`, `top-k.cu`).  Default HIP path for `ncols >= 2 * 8192 = 16384`: sample 4096 columns, read the row once to gather the candidates above the sampled threshold (cap 8192), then do the exact selection among candidates; a row whose sample is too high (fewer than `k` at/above the threshold) or too low (more candidates than fit) falls back to the radix pass, so the sample only decides the speed and the set matches the pre-r684 selection (`exact` row `r684-topk-filter`, 0.000000 / 100.000 % at ctx 16384 q8_0).  Gate 93 (`scripts/gate-nemochonk-prefill.sh`). |
| `LLAMA_NC_TP_ATTN` | unset / `1` = on | **kill-switch** | `0` keeps each NemoChonk non-recurrent attention layer on one device under `-sm tensor` (block `0012`, `llama-model.cpp`): no 8-query-head device split and K/V not mirrored.  Default mirrors K, V and their caches and splits the 16 query heads across the device's tensor split in groups of 8 (`llama_nc_attn_split`, gated on `n_head() % 8 == 0`), so the attention layers do not wait on each other.  Family-switch row `r684-nc-tp-attn` (0.001271 / 98.120 %, base PPL 6.5264, control PPL 6.5201, same-kernel control 0.001236 / 98.120 %).  The `llama-kv-region.cpp` window warning now names NemoChonk with `LLAMA_NC_TP_ATTN` beside dsv4/HRM.  Gate 93 attention-census arms. |
| `LLAMA_NC_TP_INDEXER` | unset / `1` = on | **kill-switch** | `0` makes every device score all tokens in the dense derived-mask prefill indexer (`devs=1 split=0`; block `0012`, `nemochonk.cpp`) instead of splitting the ubatch's tokens across the tensor-split devices (`devs=n split=1` when `tokens >= 32 * n_devs`, at most 512 tokens/device per slice, `parts` slices).  Exact (`r684-derived-mask-tp-indexer`, 0.000000 / 100.000 % at ctx 2048, F16 KV, 2 GPUs tensor vs `LLAMA_NC_TP_INDEXER=0`).  Gate 93 indexer-census arms. |

Related existing switches whose reach grew with PR #682: `LLAMA_NEMOCHONK_DERIVED_MASK` (§70) now also disables the
prefill derived-mask indexer and its per-device token slices (and the prefill half of the Q8_0 WMMA indexer);
`GGML_CUDA_FA_TILE_Q8_SPARSE` and `GGML_CUDA_LIGHTNING_INDEXER4_Q8` (§73) gained the r684 Q8_0 prefill/8-head reach.

Diagnostics (never needed to run the delivery):

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_NC_TP_CENSUS` | unset | census | Presence/`1` prints, at `-lv 4`, the once-per-model line `NemoChonk tensor-split attention: nc_attn_split=<0|1> tp_attn=<0|1>` (keyed by the model pointer so `--fit`'s log scope does not swallow it) and, per shape, `NemoChonk indexer prefill: derived=1 tokens=<N> devs=<N> split=<0|1> rows_max=<N> parts=<N>`.  The derived-indexer line appears only on the derived dense-parts path — absent under `LLAMA_NEMOCHONK_DERIVED_MASK=0` and under `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` (the filtered path is taken).  Gate 93 proves each arm. |

**Numeric policy.**  `scripts/numeric-defaults.tsv` carries `r684-topk-filter` (`exact`), `r684-sparse-list-bitmap`
(`exact`), `r684-derived-mask-tp-indexer` (`exact`), `r684-nc-tp-attn` (`family-switch`), `r684-q8-wmma-indexer-prefill`
(`family-switch`) and `r684-q8-sparse-tile-gqa8` (`family-switch`); `GREEDY-PURITY.md` §140.  Evidence:
`benchmarks/2026-12-28-pr682-nemochonk-prefill.md`, `INVARIANTS.md` r684, `WORKLOG.md` 261228.016.


## 76. The r685 BF16 activation-perf switches (blocks `0000`/`0003`/`0006`/`0007`/`0010`/`0011`/`0012`/`0014`/`0016`/`0019`, r685) — default-on kill-switch and A/B arms

The `bf16-activation-perf` campaign folded into existing blocks.  All three variables are switches / A/B arms,
never needed to run the delivery; the default F32 path is unchanged and `--act-type bf16` remains the opt-in
that reaches the BF16 code.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_HC_GATEMIX_BF16` | **on** | **kill-switch** | `0` disables the BF16 activation stream in `ggml_cuda_hc_gate_mix` (block `0016` `mmb.cu` / block `0012` `hyperconn.cu`), restoring the unfused BF16 `MUL_MAT -> DSV4_HC_PRE` chain for A/B.  Default admits BF16 `pre`/`xn`/`dst` on the exact IQ4_NL/Q8_0 INT8-WMMA path only on RDNA3/4, non-capturing, aligned; the `XN_BF16` branch rounds the gate accumulator to BF16 before sigmoid and replays `dsv4_hc_pre<bf16>`'s non-FMA per-stream mul/add/scale chain, so the BF16 greedy text is bit-identical to the unfused chain (`21760620d4ab` short, `09983a97bde5` long, `54c4744ca136` 600-token on Qwen4 Q4_K_M, identical across default / `LLAMA_HC_GATEMIX=0` / `LLAMA_HC_GATEMIX_BF16=0`); BF16-weight (`wtype 2`) gates still decline to their cuBLAS/`DSV4_HC_PRE` fallback (`TODO` #509).  Census: `bf16_stream=` in the `hc_gate_mix:` line (§10.10; `bf16_stream=40, i8_exact=40` Q8_0 gates per 600-token pass).  Gate evidence: `llama-bench -p 512 -n 0 -r 2 -at bf16` same-build A/B +0.85 % avg (4162.15 vs 4127.16 t/s), profile net -1.88 ms/two-pass. |
| `GGML_CUDA_GDN_CHUNKED_BF16_CVT` | off | **A/B arm** | `1` forces the pre-r685 BF16->F32 conversion scratch (`gdn_cvt_bf16_f32_kernel`) in the RDNA4 chunked GDN prefill KKT/scan kernels instead of reading BF16 q/k/v directly (blocks `0012`/`0014` `gated_delta_net_chunked_bf16.cu`, `gated_delta_net.cu`); the 16-byte alignment/stride check keeps the cvt path as fallback.  Direct and cvt paths are hash-identical (30-token `e0029f8efdf1`, ~100-token `cd26420a68b2`); same-build `llama-bench` BF16 prefill +1.3 % for the direct default (4116.93 vs 4043.54 t/s avg).  Diagnostic only: it restores the old conversion, never enables something new. |
| `GGML_CUDA_MWR_BF16_DECLINE` | off | **A/B stand-down** | `1` declines the BF16 MoE weighted-reduction fold (`red_dst_step` / `ggml_cuda_moe_weighted_reduction` BF16 stream, blocks `0007`/`0014`/`0012` `moe-weighted-reduction.cu`, `mmvq.cu`), restoring the standalone MWR chain for A/B; the chain-exact BF16 fold stays on by default (greedy hashes `09983a97bde5` default and with the switch, `8410e4da2a58` with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1` all identical).  It was an early stand-down while the BF16 arithmetic was being made chain-exact; default off = the exact fold runs. |

**Numeric policy.**  `scripts/numeric-defaults.tsv` row `r685-bf16-activation-fusions` (`exact`, identical BF16
greedy text across the kill switches) and the re-measured opt-in row `r675-act-type-bf16` (BF16 candidate
**0.000866 / 98.833 %**, default F32 canonical **0.000000 / 100.000 %**); `INVARIANTS.md` r685,
`GREEDY-PURITY.md` §141, `WORKLOG.md` 261228.031/032.

## 77. The r686 NemoChonk post-r685 prefill micro-optimisations (blocks `0007`/`0011`/`0012`/`0016`, r686) — default-on kill switches and diagnostics

The `archive/work/nemochonk-followup/` W2 candidates folded into existing layer blocks.  Each beneficial mechanism is **ON
when unset / non-zero**; `0` (or the documented value) restores the pre-r686 path; none is needed to run the
delivery.  All are exact (`r686-nemochonk-*` rows in `scripts/numeric-defaults.tsv`; `INVARIANTS.md` r686;
`GREEDY-PURITY.md` §142).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_TOP_K_FILTER_COALESCED` | unset / `1` = on | **kill-switch** | `0` restores the pre-r686 strided-neighbour pair sample in `top_k_filter_sample` (block `0007`, `top-k.cu`).  The default loads whole `warp_size`-wide contiguous sample blocks spread across the row (one coalesced read per block) and widens the sample-rank margin to the correlated-block variance (`corr=4x` vs `2x`); the sample only picks the threshold and `top_k_filter_select` still returns the exact set (a bad sample falls back to the radix selector).  Census under `GGML_CUDA_TOP_K_FILTER_CENSUS=1`. |
| `GGML_CUDA_TOP_K_FILTER_BLOCKS` | `8` | **tuning / kill-value** | `=64` restores the pre-r686 64-block-per-row gather grid; the default gathers 8 blocks per row (fewer, longer blocks; `block_cols` scales accordingly).  Any value other than 64 leaves the default 8-block grid (only the two values are read).  Census prints `blocks=`. |
| `GGML_CUDA_TOP_K_FILTER_GATHER_VEC` | unset / `1` = on | **kill-switch** | `0` restores the scalar gather loop.  The default uses the aligned `float4` path in `top_k_filter_gather` when `ncols % 4 == 0` and `src` is 16-byte aligned (`__restrict__`): one 16-byte coalesced load and one `atomicAdd` per 128 keys instead of 32; the same candidate set/order only within the candidate buffer (the exact select sorts by key).  Census prints `gather_vec=`. |
| `LLAMA_NEMOCHONK_INDEXER_CONCAT_TREE` | unset / `1` = on | **kill-switch** | `0` restores the pre-r686 left-to-right `ggml_concat` chain of the dense-parts indexer index lists (block `0012`, `src/models/nemochonk.cpp`).  The default concatenates the per-part `ggml_top_k` lists as a balanced pairwise tree (same tensors, same order, 4x final list volume at a power-of-two part count instead of 8.4x at 16 parts); `indices` values are unchanged.  With `LLAMA_NC_TP_CENSUS=1` and `n_parts > 1` the census prints `NemoChonk indexer concat: tree=<0|1> parts=<N>` per changed shape. |
| `GGML_CUDA_CONCAT_CONT_VEC` | unset / `1` = on | **kill-switch** | `0` restores the pre-r686 scalar `concat_cont` kernel (block `0007`, `concat.cu`).  The default takes 16-byte `uint4` fast paths for contiguous 4-byte-element concat at dim 0 and dim 1 (alignment/shape guarded, scalar fallback otherwise) for the I32 index lists and F32 GDN q/k/v projections; the copies are bit-identical.  Census under `GGML_CUDA_CONCAT_CONT_CENSUS=1`. |
| `GGML_CUDA_HC_NORM_BF16_ELIDE_F32` | unset / `1` = on | **kill-switch** | `0` restores the unconditional F32 store in `nmx_hc_read_norm_prefill_f32` (block `0012`, `norm.cu`).  The default skips the F32 MUL-output store when the BF16 producer copy was written and every consumer of the MUL is a `MUL_MAT` served by the cuBLAS/rocBLAS BF16 `bf16_src1_cache` (`ggml_cuda_mul_mat_uses_bf16_src1_cache`); any other reader (or an output flag, or the MMB BF16 dense path that serves the GEMM under `ROCBLAS_USE_HIPBLASLT=0`) keeps the F32 store.  The BF16 copy is the same `norm_f2bf(v)` RNE rounding of the same value.  Census `NEMOCHONK_STEP6_PREFILL_NORM ... elide_f32=<N>` under `LLAMA_NEMOCHONK_STEP6_CENSUS=1`. |
| `GGML_CUDA_FFN_ACT_BF16_PRODUCER` | unset / `1` = on | **kill-switch (extended)** | Already the r656 kill switch for the `ffn_act_f32` BF16 producer copy (block `0016`); r686 extends it to gate the `ffn_act_f32_kernel` F32-store elision when the BF16 producer copy is written and the matmul is the only reader (`write_dst=false`), so `=0` restores the pre-r686 F32 store as well.  Census `NEMOCHONK_STEP6 ffn_act_bf16_elide_f32 k=<n>` under `LLAMA_NEMOCHONK_STEP6_CENSUS=1`. |

Diagnostics and censuses (never needed to run the delivery; `-lv 4` INFO):

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_TOP_K_FILTER_CENSUS` | unset | census | Presence/`1` prints once per process `top_k_filter sample: coalesced=<0\|1> samples=4096 cap=8192 blocks=<8\|64> gather_vec=<0\|1>` (the top-k filter knobs; prints only when the filtered selection runs). |
| `GGML_CUDA_CONCAT_CONT_CENSUS` | unset | census | Presence/`1` prints once per shape/dim `concat_cont vec: dim=0 elem=4` / `dim=1 elem=4` when the new vector path runs (absent under `GGML_CUDA_CONCAT_CONT_VEC=0`). |
| `LLAMA_NC_TP_CENSUS` | unset | census | Extended r686: in addition to the r684 tensor-split/indexer lines, prints `NemoChonk indexer concat: tree=<0\|1> parts=<N>` once per changed `(tokens, parts, tree)` shape when `n_parts > 1`. |
| `LLAMA_NEMOCHONK_STEP6_CENSUS` | unset | census | Extended r686: `NEMOCHONK_STEP6_PREFILL_NORM dev=<d> write_read_norm=<n> read_norm=<n> bf16_writes=<n> elide_f32=<n>` and `NEMOCHONK_STEP6 ffn_act_bf16_elide_f32 k=<n>`.  The elision counters only become non-zero with hipBLASLt on (under `ROCBLAS_USE_HIPBLASLT=0` the r685 MMB BF16 dense path serves the BF16 dense GEMMs, so the helper declines and `elide_f32=0`); the unfused F32 path is unchanged. |

**Numeric policy.**  `scripts/numeric-defaults.tsv` carries `r686-nemochonk-topk-filter-tuning` (`exact`, ctx
16384 q8_0 vs the three top-k switches off, base PPL 3.6965, 0.000000 / 100.000 %; plus the r684 top-k row vs
`GGML_CUDA_TOP_K_FILTER=0`, 0.000000 / 100.000 %) and `r686-nemochonk-concat-hc-ffn-elide` (`exact`, all seven W2
switches off at the same point, base PPL 3.6965, 0.000000 / 100.000 %).  Evidence:
`archive/work/nemochonk-followup/MEASUREMENTS.md` §9, `archive/work/nemochonk-followup/RESOLUTION.md`,
`INVARIANTS.md` r686, `GREEDY-PURITY.md` §142, `WORKLOG.md` 261228.035.

## 78. The r689 equal-length non-causal ubatch merge (block `0012`, r689, contributor PR #685) — default-on kill switch

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_KV_ISWA_EQUAL_BATCH` | **on** | **kill-switch** | `0` restores the per-sequence `split_seq` split for a non-causal / embeddings (`embd_all`) batch on an iSWA KV cache with one stream per sequence (`--no-kv-unified`); unset or non-zero lets a batch whose sequences are all single-sequence sets of the same token count and fit one ubatch take `split_equal()` instead, so the draft blocks of several server slots (e.g. DFlash/DFlash2 under `-np N --no-kv-unified`) run as one drafter pass instead of one pass per slot.  Every other batch (unequal lengths, a coupled token, one sequence, or a batch wider than `n_ubatch`) keeps the per-sequence split.  With two or more slots the merged drafter batch changes draft rounding and acceptance (a new numerics reference, `GREEDY-PURITY.md` §145); one slot is byte-identical to the pre-r689 path.  `LLAMA_KV_ISWA_EQUAL_BATCH=0` reproduces the pre-r689 per-sequence split byte-for-byte (same text and acceptance as r688 on the 2-slot greedy n7 arm).  The predicate's acceptance/decline branches and `split_equal` whole-sequence result are covered by `tests/test-batch-alloc.cpp` (`seqs_equal_predicate`); the measured arms are in `benchmarks/2026-12-29-pr685-drafts-one-pass.md`. |

## 79. (pointer) Bimodal MoE prefill arena (`--bimodal`, blocks `0012`/`0016`/`0019`, r693) — an opt-in user option, not a diagnostic

`--bimodal on|off` (`LLAMA_ARG_BIMODAL`, default off) is the end-user opt-in catalogued in
[`ENVIRONMENT.md`](ENVIRONMENT.md) §79; since r706 it covers one discrete GPU, `-sm layer` splits and `-sm tensor`
splits over discrete GPUs (integrated/non-discrete devices WARN and disable).  It adds no separate diagnostic
variable: `--bimodal off` is its own kill-switch and the `-lv 4` `moe_cache_bimodal_enter` (now reporting the
device count) / `transport: --bimodal active -> STAGE` / `moe_cache_rearm: bimodal prefill OFF` lines are the
mechanism censuses.  The prefill/staging user disables it respects are the existing `GGML_SCHED_STAGE`,
`GGML_SCHED_PIPELINE` and `GGML_SCHED_STAGE_SELECT` switches.

## 80. The r694 short-prompt-first whole-ubatch admission (block `0016` feature, line ownership `0019` by last-touch, r694, contributor PR #687) — default-on kill switch

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_PREFILL_SHORT_FIRST` | **on** | **kill-switch** | `0` restores the pre-r694 max-min fair share when a recurrent / hybrid model has more prompts waiting than the step has whole ubatches (`budget / n_ubatch`; two prompts are enough at `-b == -ub`).  Unset or non-zero gives the whole ubatches to the prompts with the fewest tokens left (SRPT), promoting a prompt that got nothing for **4** steps in a row so a long prompt under a short-prompt stream still progresses.  The branch is inert for non-recurrent models, when there is room for every prompt, when fewer than one whole ubatch of budget is free (e.g. `-b == -ub` with a decoding slot), and when a request is paused (`SLOT_STATE_PREEMPTED`); those keep the fair share.  It is host-side scheduling only (no kernel or arithmetic change): the solo text is unchanged, overlapped short text == solo text, and the kill switch reproduces pre-r694 TTFT and text.  The startup `prefill admission:` line states `short_first = on/off`; gate `scripts/gate-prefill-short-first.sh` (gate **94**) pins the TTFT win, text purity, non-starvation, census and `--self-test`. |


## 81. The r695/r696 Q4KW dense Q4_K/Q5_K/Q6_K prefill (blocks `0006` fixture / `0007` header+kernels / `0012` dispatch+norm / `0016` fusions, r695 + r696) — default-on RDNA4 / opt-in gfx11 kill switches and diagnostic

The Path B layout-preserving dense prefill for Q4_K/Q5_K/Q6_K is default ON on RDNA4 at `T > 32` (with the narrow-width performance guard in `ggml_cuda_q4kw_should_use`; `T <= 32` stays the untouched stock decode/verify path).  **r696 adds a gfx11 (RDNA3/RDNA3.5) prefill-only Q4_K port** of the same Path B kernels: it is **opt-in default OFF** there (`GGML_CUDA_Q4KW=1` enables it; `=0` keeps it off; RDNA4 stays default ON with `GGML_CUDA_Q4KW=0` as its kill switch), reads the original `block_q4_K` layout with no repack, and shares the narrow-width guard (Q4_K only; Q5_K/Q6_K remain RDNA4-only).  `T <= 32` stays stock decode/verify on every arch.  Nothing here is needed to run the delivery.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_Q4KW` | **on** RDNA4 (kill switch `=0`); **off** RDNA3/RDNA3.5 (opt-in `=1`) | **kill-switch / opt-in** | On RDNA4, `0` restores the exact stock prefill path for all Q4_K/Q5_K/Q6_K dense weights (also the family-switch KLD base arm `r695-q4kw`); eligible dense `MUL_MAT`s above the guarded decode/narrow-width bands read the original `block_q4_K`/`block_q5_K`/`block_q6_K` layout directly through FP16-WMMA prefill kernels, with no weight repack and no persistent cache (transient `f16_tile` pool scratch only).  On RDNA3/RDNA3.5 (`r696`, opt-in default OFF): `=1` enables the Q4_K-only gfx11 WMMA4 prefill arm (`r696-q4kw-gfx11`), `=0` keeps it off; non-eligible shapes and other arches are unaffected. |
| `GGML_CUDA_Q4KW_GLU` | **on** | **A/B kill-switch** | `0` disables the fused Q4KW gate+up+SwiGLU prefill launch, running the separate Q4KW gate and up launches plus the ordinary GLU; the fused launch is taken only at `T > 64` (the narrow-width guard leaves `T <= 64` on the separate launches); applies to both the RDNA4 default-on and the gfx11 opt-in Q4_K arm. |
| `GGML_CUDA_Q4KW_MULTI` | **on** | **A/B kill-switch** | `0` disables the fused same-`src1`, same-type multi-projection Q4KW launch (Q/K/V or any pair), so each projection takes its own Q4KW prefill launch; on gfx11 the opt-in Q4_K arm falls back to per-projection gfx11 prefill launches. |
| `GGML_CUDA_Q4KW_CENSUS` | unset | **diagnostic** | presence/`1` prints one `-lv 4` INFO line per `(op, weight type)` at first launch: `Q4KW CENSUS <op> type=<q4_K|q5_K|q6_K> nrows=... ncols=... nunits=...`.  The weighted `MUL_MAT` fixture uses it as its non-vacuity probe (tiny `< 4096` weight-block shapes bypass the narrow-width performance guard so the fixture reaches the kernels). |

**Narrow-width guard (in `ggml_cuda_q4kw_should_use`, RDNA4; shared by the RDNA3 Q4_K opt-in arm).**  Q6_K requires `T >= 256` and `T % 128 == 0`; Q4_K/Q5_K at `T > 64` require the 128-token cooperative tile to be >=85 % useful columns and `grid_m*grid_n >= 64`; `T=33..64` requires `grid_m >= 64` (48/64-column non-coop tiles on high-row shapes; the `m=5120` down shape stays stock).  Rejected widths execute the exact stock path, so they are bit-identical to the pre-r695 tree.  The guard exists because the unguarded delivery measured Q4_K/Q5_K down-shape losses of 23-40 % at T=48..96, Q6_K narrow losses of 15-36 %, and 128-column tile-padding sawtooth at 160/192/320 (`WORKLOG.md` 261229.033, `archive/work/q4kw-rdna4-general/README.md`).

**Numeric policy.**  `scripts/numeric-defaults.tsv` row `r695-q4kw` (`class=exception`; candidate 0.000288 / 99.218 % vs same-kernel control 0.000433 / 99.088 % on Qwen3.8-27B UD-Q4_K_M, base PPL 6.2275 control PPL 6.2326; Q6_K 0.000127 / 99.479 %; decode ub4 0.000000 / 100.000 %), plus `r696-q4kw-gfx11` (`class=opt-in`, default OFF on gfx11: Glimmer prefill family-switch 0.000389 / 99.153 % gfx1100 and 0.000400 / 98.892 % gfx1151; decode ub1 exact `0.000001`/`-0.000001` / 100.000 %; Qwen4 GSQ over absolute limits, control-pass 0.020691 / 94.412 % vs 0.024325 / 93.824 %).  `GREEDY-PURITY.md` §147/§148.  Evidence: `INVARIANTS.md` r695/r696, `WORKLOG.md` 261229.034/261229.036, `archive/work/q4kw-rdna4-general/RESOLUTION.md`, `wip/rdna4-to-rdna3/results/r696-q4kw-gfx11-kld-*.log`.

## 82. The r700 Q8_1 arena grow-and-copy ordering (block `0014`, r700, contributor PR #688) — diagnostic test hook

No end-user mechanism: the change brackets the Q8_1 activation arena's grow-and-copy path with `cudaDeviceSynchronize()` (no new default-on feature or kill switch).  One diagnostic variable exists so the path is deterministically reachable from gate 82:

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_Q8_1_ARENA_MIB` | `32` | **diagnostic / test hook** | Lower bound (MiB) on the initial `q8_1_cache_get()` arena size; growth still at least doubles.  `1` forces the grow-and-copy path many times in the gate-82 width probe and reproduces the pre-fix width-purity failure; unset, `0` or negative keeps the 32 MiB default.  Never needed to run the delivery. |


## 83. The r702 RDNA3_5 verify-width row-block rule (`GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`, blocks `0003`/`0014`, r702) — default-on kill switch

The RDNA3_5 mmvq weight-parameter table applies the multi-row rows-per-block decomposition at verify widths `ncols_dst 5..8` for every weight type except `Q8_0` (which keeps one row per block: its 2-warp block was flat/slightly worse).  Rows are an independent row-block decomposition: each row keeps its own dot product and reduction, so the output is bit-identical at every width (`test-logits-width-probe` PASS worst maxdiff 0 both arms; `MUL_MAT` 4132/4132; text anchors identical default vs `=0`).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` | **on** (RDNA3_5 only) | **kill-switch** | `=0` restores the pre-r702 single-row launch for the RDNA3_5 verify band (`ncols_dst 5..8`): the host rows-per-block policy helper forces 1, the verify-band `rpb_w` guard and the row-concat matcher read the same helper, and `launch_ksplit` passes template `rows_per_block=1` so the launch grid and the device kernel agree (`getenv` is host-only; the kernel body reads its template argument).  Default ON gives the multi-row rule (Glimmer `npl=8` TG 88.85/88.79 vs 65.67/65.42 t/s, NemoChonk GSQ 166.47/163.76 vs 160.25/157.64; `npl=4` flat).  RDNA4 and RDNA3_0 are untouched.  Inert on every other arch. |

## 84. The `-sm layer` multi-device alloc-sync deferral (`GGML_SCHED_DEFER_ALLOC_SYNC`, block `0019` by last-touch, r705, contributor PR #696; 3-GPU fix + default ON r721, `TODO` #512 retired) — default-on kill switch

`GGML_SCHED_DEFER_ALLOC_SYNC` (default **ON** since r721; read once with `GGML_ENV_STR`; unset/empty/`1` = on, `=0` = off) lets `ggml_backend_sched_alloc_splits()` skip the full cross-backend synchronize on a non-growing graph re-point when the scheduler has more than one async device and no Meta backend (`-sm layer`), so device 0 starts ubatch N+1 while device 1 finishes N.  While the deferral is active, the two blocking split-input copy fallbacks in `ggml_backend_sched_copy_input()` wait for **every recorded copy-slot event** of their destination backend (each ordered after its graph's last split on that backend) before overwriting the slot, instead of only the current copy-slot event; stream-ordered copies keep their own ordering.  That covers every in-flight graph without draining the whole destination stream — a full backend synchronize also waits for the cross-device event the current graph already queued on that stream, which serialized the 3-GPU pipeline stages and caused the r705 3-GPU Flash-Next decode regression (`TODO` #512, fixed r721).

The skip never applies on one device or `-sm tensor` (Meta), and a `-lv 4` INFO line prints once per process when it fires: `ggml_backend_sched_alloc_splits: GGML_SCHED_DEFER_ALLOC_SYNC: skipped the multi-device sync on a non-growing re-point (N async device(s))`.

`=0` restores the pre-r705 full sync on every arm (kill switch for A/B/bisect; bit-neutral, numeric register row `r721-sched-defer-alloc-sync` `exact`).  Measured on gfx1201 (`soar`, ROCm 10.2, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`, interleaved; `=0` -> default ON):

| shape | `=0` -> default ON | greedy text |
|---|---|---|
| 3x R9700, Flash-Next IQ3_XXS `-sm layer -b/-ub 2048` (`llama-bench -p 8192 -n 128`) | pp8192 2362.63/2419.95 -> **2904.72/2946.88 t/s (+23..+24 %)**; tg128 46.45/48.18 -> **48.18/48.12 t/s (parity)** | identical; no GPU faults |
| 2x R9700, dense Qwen3.8-27B Q8_0 `-sm layer -b/-ub 2048` | pp8192 1909.38/1884.12 -> **2569.53/2550.83 t/s (+35 %)**; tg16 18.87/18.89 -> 18.93/18.89 | identical |
| 3x R9700, Qwen3.5-4B Q8_0 `-sm layer` (`gate-sched-defer-alloc.sh`) | tg128 91.97 -> 91.97 t/s | identical (`56c8c4e51a4c` on 2-device layer) |
| 2x R9700, Flash-Next IQ3_XXS / dense 27B / Qwen4 host experts (r705 measurements) | pp +21..+32 %, decode -2.2 % / -0.7 % / flat | identical |

The r705 3-GPU Flash-Next decode regression (-17..-20 %, tg128 48.27 -> 38.43/40.07 t/s) is gone.  Gate `scripts/gate-sched-defer-alloc.sh` (gate **95**) pins default-ON census on 2/3-device `-sm layer`, `=0` silence, 1-device and `-sm tensor` inertness, text identity across default/`=0`/`=1`, and a 3-device tg128 rate check (default >= 90 % of `=0`).

## 85. The r709 KV sequence-index removals and bitmap first mask row (blocks `0012` + `0014`, r709, contributor PR #699) — default-on kill switch

`seq_rm_scan()` now walks the per-sequence position index under the parked-region bound (`seq_rm(seq_id, p0, p1, lim)`) instead of scanning every used cell, and the first attention-mask row of each sequence is built from the per-sequence cell bitmap (`seq_bits`) plus the near-batch cells from the position index instead of scanning every column.  SWA, M-RoPE, ALiBi and row-gathered masks keep the existing loop.  Both paths are CPU-side cell/mask bookkeeping with no kernel or arithmetic change; the removal has no switch because it is an exact replacement of the full used-cell scan.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_KV_MASK_BITS` | **on** | **kill-switch** | `0` restores the full-column loop that builds the first attention-mask row of each sequence; unset or non-zero builds that row from the sequence cell bitmap plus the near-batch cells.  Covers the `!alibi`, `!swa`, `!is_2d`, `!prev`, row-less case only.  Verified text-identical on coherence (4B Q8_0) and a ~15k-token MTP draft-rollback arm; `tests/test-kv-cache.cpp` covers `seq_bits_get` consistency and the bounded `seq_rm` overload. |

## 86. The r712 5..8-token verify-width folds on RDNA4 (blocks `0007`, `0014`, `0016`; r712; contributor PR #700) — default-on kill switch

With MTP drafting and two sequences writing at once one verify pass carries up to 8 token columns, and the folds written for the 2..4-token single-sequence verify width declined there: the Q8_0 dense row concat (with its direct-form GDN gate/beta epilogue and q\|k\|v concat elision), the NemoChonk GDN tail fold and the router `MUL_MAT` + `topk_moe` launch.  On RDNA4 these now take 5..8 tokens as well: the Q8_0 row concat only for short K (`K < 4096`), its epilogue/elision at the same widths, the GDN tail, and the router + topk launch for F32 and BF16 routers (the `topk_moe_cuda` template already supported up to `TOPK_MOE_ROWS_PER_BLOCK`).  RDNA3/RDNA3.5 keep their existing 2..4-token limits; the Q6_K row concat and long-K/small-m Q8_0 rows stay at `<= 4`.  The kernels already took the token as a column or a block index, so this only widens matchers and launch switches; every row keeps its own unchanged dot product, so all four folds stay bit-identical.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_VERIFY_FOLDS_WIDE` | **on**, RDNA4 only | **kill-switch** | `0` restores the 4-token limits above (a 5..8-token verify pass declines these folds and runs the separate launches); unset or non-zero enables the 5..8-token RDNA4 band.  Inert on RDNA3/RDNA3.5/NVIDIA.  Mechanism census: `GGML_CUDA_GDN_EPI_LOG=1` now logs the first launch per token width (default shows 5-token `row_concat_verify` / `row_concat_cat` / `gdn_epi: verify concat` / `nc_gdn_tail` lines, `=0` stops at 4), and `GGML_CUDA_ROUTER_TOPK_LOG=1` shows `T 6 folded` vs `T 6 plain topk`.  Gates 74 (`scripts/gate-nemochonk-tensor-split.sh`) and 76 (`scripts/gate-router-topk.sh`) cover it. |

## 87. The r715 unified host allocation scope (`GGML_HOST_ALLOC_DRIVER`, blocks `0001`/`0002`/`0012`/`0013`/`0014`/`0016`/`0019`) — a diagnostic, not an end-user variable

All host-side buffers whose bytes a device copies to/from or maps go through `ggml/src/ggml-host-alloc.*`
(scopes `PAGEABLE` / `LOCKED` / `DEVICE` / `DEVICE_RO`).  The default on Linux/HIP is the owned anonymous
`mmap` + `MADV_HUGEPAGE` + `mlock` + `HostRegister(Portable|Mapped)` shape (no pre-fault); Windows uses the
backend driver pool behind the same API.  The per-feature A/B arms `LLAMA_KV_STAGE_HOSTALLOC`,
`MOE_HOST_POOL_ALLOC`, `LLAMA_KV_STAGE_MLOCK` and `MOE_EXPERT_GTT_MLOCK` keep their names and now select the
matching arm through the allocator.  On POSIX a non-growable DEVICE/DEVICE_RO allocation whose `mlock` cannot fit the process's finite `RLIMIT_MEMLOCK` selects the driver pinned pool up front (r726, issue #714: `mmap + HostRegister` without the lock is not a pin on ROCm, rocm-systems #14771; the preflight logs `using the driver pinned pool` at `-lv 4`, a failed fixed-mapping lock retries through the driver pool, and CPU-only LOCKED allocations and growable reservations keep the best-effort unlocked arm).  `LLAMA_LOAD_ANON_MLOCK` is retired/ignored.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_HOST_ALLOC_DRIVER` | `0` (unset) | **diagnostic / A/B** | `1` forces the driver-pool backing (`cudaHostAlloc`/`cudaMallocHost` via the backend hooks) for every unified `DEVICE`/`DEVICE_RO`/`LOCKED` allocation instead of the owned `mmap`+THP+`mlock`+`HostRegister` scope; it is the global bisection/A-B arm (the per-site A/B knobs above still work).  Never needed to run the delivery. |


## 88. (pointer) Context-checkpoint short-tail opt-in (`LLAMA_SERVER_CKPT_SHORT_TAIL`, r720) — an opt-in end-user variable, not a diagnostic

`LLAMA_SERVER_CKPT_SHORT_TAIL` (default unset/`0` = off; a positive `K` skips the `n - 4` checkpoint break when
the prompt batch starts with at most `K` tokens left) added in `v20-96585a55b-r720` (contributor PR #707, block
`0019` by last-touch / feature layer `0016`) is catalogued in [`ENVIRONMENT.md`](ENVIRONMENT.md) §88.  Gate
`scripts/gate-ckpt-short-tail.sh` (gate 97).  No kill-switch or diagnostic variable was added.


## 89. (pointer) Q4_K 16-row strips opt-in (`GGML_CUDA_Q4K_STRIPS`, r730) — an opt-in end-user variable, not a diagnostic

`GGML_CUDA_Q4K_STRIPS=1` (default unset/`0` = off; opt-in on one RDNA3_0 GPU) repacks large uniform-scale dense
Q4_K matrices into 16-row strips and is catalogued in [`ENVIRONMENT.md`](ENVIRONMENT.md) §89.  Gate
`scripts/gate-q4k-strips.sh` (gate 99).  No kill-switch or diagnostic variable was added (the switch itself is the
opt-in; `GGML_CUDA_Q4KW=1` does not combine with it).

## 90. (pointer) NemoChonk separate MTP draft head requantization (`LLAMA_NC_DRAFT_HEAD`, r742) — an opt-in end-user variable, not a diagnostic

`LLAMA_NC_DRAFT_HEAD=q3_K|q4_K|q5_K|q6_K` (default unset = off; lossy by construction) requantizes a separate
NemoChonk MTP draft file's `output.weight` in memory at load and is catalogued in
[`ENVIRONMENT.md`](ENVIRONMENT.md) §90.  Gate `scripts/gate-nc-draft-head.sh` (gate 102).  No kill-switch,
A/B arm or diagnostic variable was added (the switch itself is the opt-in; an unknown value warns and is
ignored).

## 91. (pointer) Completion-first (SRTF) server prefill scheduler (`LLAMA_SERVER_PREFILL_SRTF`, r746) — opt-in end-user variables, not diagnostics

The three opt-in/tuning variables (`LLAMA_SERVER_PREFILL_SRTF`, `LLAMA_SERVER_PREFILL_SRTF_STARVE`,
`LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL`) added in `v20-2836c22f3-r746` (contributor PR #725, blocks `0016` +
`0019`) are catalogued in [`ENVIRONMENT.md`](ENVIRONMENT.md) §91.  Gate `scripts/gate-prefill-srtf.sh` (gate
103).  No default-on kill-switch or diagnostic variable was added; the `prefill admission:` startup census
reports `srtf = on/off, starve = N, skip_tail = on/off`.
