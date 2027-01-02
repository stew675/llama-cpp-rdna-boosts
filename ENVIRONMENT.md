# ENVIRONMENT.md — the user-facing variable catalogue

Everything you set to make this delivery do something: the **opt-in** features, the **tuning** values, the
**options** (with their env spellings) and the one **numerics selector** — one row per variable, with its
default, its class and what it does.  The section numbers are stable and shared with
[`DIAGNOSTIC.md`](DIAGNOSTIC.md), because other docs reference `ENVIRONMENT.md` §7.4 and friends.

**The split.**  A variable whose only job is to *disable* a default-on behaviour, or to observe it, lives in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md): kill-switches, A/B and bisection arms, test-only hooks and every diagnostic.
Nothing there is needed to run anything — it is the toolbox for "something is wrong", "prove this arm ran",
"bisect this".  Each section here names the `DIAGNOSTIC.md` section that holds its switches.

Defaults are the shipped ones (`release.json`).  The measurement behind a default is not recorded here — that is
`WORKLOG.md`, `benchmarks/` and `INVARIANTS.md` (`rNN`).

| class (this file) | meaning |
|---|---|
| **Opt-in** | OFF by default; the feature is not gated or not for production.  Set it to turn the feature on. |
| **Tuning** | takes a number or a mode; the default is the validated value. |
| **Option** | a first-class CLI option's env form (the option itself is in `--help`; the env name is its spelling). |
| **Numerics selector** | picks between two *numerically different* implementations of the same op.  A change moves every layer by ~1 ulp, i.e. it moves greedy text and MTP acceptance.  A/B only. |

Two idioms, **not** interchangeable: *presence-only* (`getenv("X") != nullptr` — any value, including `0`,
enables it) and *value-gated* (`1` enables, `0` leaves it off).  Each row names the one it uses.  Every variable
is latched once on first use, so it must be set before the process starts.

**Nothing here needs to be set.**  Every shipped feature is default-on by policy (`AGENTS.md`, "Default-on
policy"); the variables exist to *choose* or *tune*, and a clean environment is already the recommended
configuration.  The ones worth knowing by heart:

| variable | default | what it is for |
|---|---|---|
| `MOE_EXPERT_CACHE_MIB` | unset = auto | the expert-cache arena, **per device**; `0` disables the cache entirely (CPU expert path) — §1.2 |
| `MOE_EXPERT_CACHE_MIB_TOTAL` | unset | the same arena as a **total** over the devices (`--moe-cache-mib` sets it); divided by the split — §1.2 |
| `GGML_CUDA_SLAB_HEADROOM_MIB` | `1408 + 128 x n_gpu` | VRAM kept outside the slab; raise it at a deep-context `hipBLASLt out of memory` — §1.3 |
| `LLAMA_DROP_COMPUTE_BUFFERS` | **on** | the wide-prefill compute layout at the prefill→decode transition — §4 |
| `GGML_CUDA_ALLREDUCE` | `auto` on Linux/HIP | force a multi-GPU arm for a comparison — §6. On a MIXED-ARCHITECTURE `-sm tensor` split the per-library arms launch the hosting library's kernels, which do not exist for a foreign architecture, so `ce`/`internal` are reported as unavailable there; the mixed domain runs the `multi-ar` module when present, else `mixedce`. `q8ce` IS available on a mixed split through module ABI 3 (the shared q8_0/Hadamard wire on its large-tensor forms); without the module `mixedce` cannot carry q8 and logs one WARN before using the bf16 wire (see `DIAGNOSTIC.md` §46) |
| `--kv-window`, `--kv-attendance-pool` | **off** | the two placements that make a KV that does not fit fit — §17 |
| `MOE_HOST_POOL_FRAC` | `80` | pinned host pool as a % of the model's host expert set — §1.2.1 |
| `LLAMA_SERVER_PREFILL_SKEW`, `-ib` | `1`, `-1` | server prompt admission: the short-prompt preference and the contended cap — §22 |

The switches you may still want as an operating decision — `GGML_CUDA_SLAB=0`, `MOE_HOST_POOL_PIN=0` (a Windows
box whose loaded HIP runtime cannot pin), `LLAMA_SERVER_PREFILL_FAIR=0`, `GGML_CUDA_TQ=0` — are in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md), one section number each.

---

## 1. Compute buffers and the MoE arena

### 1.1 `GGML_COMPUTE_BUFFER_MARGIN_PCT` — **tuning**, default `10`, HIP/ROCm only

Pads every **compute** buffer allocation by that percentage (`ggml-alloc.c`, through the buffer type's
`get_compute_margin_pct`); the allocator sizes from a *measure* graph while a runtime graph can carry a
different live set.  Value-gated, read once per process, RDNA/ROCm only.  `0` reproduces the original abort
(the A/B control).  Compute-only; the chunk halfway is slab-gated (`GGML_COMPUTE_BUFFER_CHUNK_MIB`, §1.3).

### 1.1b `GGML_GLU_INPLACE` — **kill-switch**, default on (block 00)

*Everything in this section is a kill-switch, A/B arm or diagnostic — catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §1.1b.*

### 1.2 MoE expert-cache arena

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_EXPERT_CACHE_MIB` | unset = **auto** | tuning | Per-device arena size; `auto` sizes from free VRAM.  An explicit budget down to the 64 MiB/device technical minimum is supported (issue #640: a 512-640 MiB arena on a tight 8-16 GiB card is useful and runs; the old 2048 MiB refusal is gone).  The slab's default arena floor follows an explicit small budget, and if the slab still cannot host it the explicit budget falls back to the plain no-slab bounded raw-arena path; an AUTO budget also falls back to the plain automatic arena when the slab cannot even be CREATED (reserve/work fit shortfall, r652/issue #663), while a creatable slab that cannot host work + the arena floor keeps the issue #136 streaming fallback.  `--kv-window N` is the recommended way to free VRAM on a tight card.  `0` disables the cache **completely** (CPU expert path) — prefer it over a tiny arena, which stands the cache-aware fusions down.  `auto` is refused on an **integrated GPU** (one WARN, host-expert path).  A cap **below the decode band** makes the eager take-over decline every routed op of a pool-backed table (a cliff, not a slope): the default arena cannot land there, so this needs `-lme N` and a cap at once — use `0`, `-lme auto`, or free VRAM with §17.  Census: `decline_all` in the `takeover=` line (`-lv 4`). |
| `--moe-cache-mib N` (upstream's spelling) | unset | tuning | Sizes **this** cache, not upstream's: it sets `MOE_EXPERT_CACHE_MIB_TOTAL` (a total, divided across the devices, see the row below) and prints a warning at parse time saying so; `0` disables the cache.  Small totals (down to 64 MiB/device; e.g. 576 MiB on a 16 GiB card) are supported, and `--kv-window N` is the recommended lever when the KV residency is what is crowding the card.  `LLAMA_ARG_MOE_CACHE_MIB` is the option's own env spelling and behaves identically.  With the delivery applied, upstream's `llama_moe_cache` is **dormant and has no run-time path from a delivery command line** — it stays compiled and reachable from the C API and `tests/test-llama-archs.cpp`, which is what makes it dormant rather than dead code; `--moe-cache-fit` no longer sets `params.moe_cache_size` / re-arms it, leaving the cache size to this arena's auto or explicit budget.  Gate: `scripts/gate-moe-cache-cli.sh`. |
| `MOE_EXPERT_CACHE_MIB_TOTAL` | unset | tuning | The arena's budget as a **total** over the devices that hold host-resident expert bytes, divided in proportion to each device's bytes (the split's own outcome — layer counts under `-sm layer`, row fractions under `-sm tensor`).  This is what `--moe-cache-mib` sets.  `0` disables the cache.  A share below the 64 MiB/device technical minimum is **refused, never clamped**, with the per-device arithmetic and the minimum total for that split in the message; sub-2048 shares (issue #640) are supported, the slab floor follows an explicit small share, and a slab that still cannot host it falls back to the plain no-slab bounded raw arena (AUTO creation shortfalls fall back to the plain automatic arena since r652, while a creatable-but-unusable slab still streams).  A non-numeric value is reported and reads as `0` (the trap `MOE_EXPERT_CACHE_MIB=auto` used to hide in).  **An explicit `MOE_EXPERT_CACHE_MIB` wins over it, per device.**  `-lv 4` prints the translation (`MOE_EXPERT_CACHE_MIB_TOTAL: 12288 MiB total -> 4277 / 4277 / 3733 MiB on 3 device(s)`) and each device's census line prints the share it was sized against.  On an integrated GPU's GTT store the store's extent IS the budget and a total is replaced by it (one WARN).  Gate: `scripts/gate-moe-cache-cli.sh`. |
| `--moe-cache-cpu-share F` (upstream's spelling) | `0` | accepted and **ignored** | This delivery has no equivalent arm, because a miss is filled or gathered onto the device and the CPU/GPU cut for routed work is by **workload size** (`GGML_OP_OFFLOAD_MIN_BATCH`, §2), per device, never by expert.  Any value above `0` prints a warning that names that variable and its current value, and changes nothing (the value is forced to `0`, so nothing downstream sees it).  It cannot abort the scheduler any more: before r507 the pair with `--moe-cache-mib` built upstream's CPU arm, whose routing ids carry `-1` for the experts that arm does not own, and the used-expert readback (block `0000`) asserted on them — issue #494, reproduced on gfx1201 (`ggml-backend.cpp`, exit 134).  Since r507 the engine that builds that arm is dormant, and the readback additionally tolerates `-1` (with a census) for the C-API path.  Gate: `scripts/gate-moe-cache-cli.sh`. |
| `MOE_EXPERT_CACHE_UNIFIED` | unset = refused | **opt-in, APU only** | On a device whose VRAM is the same pool as host RAM the arena is off by default; this is the only way back in, and it requires an explicit `MOE_EXPERT_CACHE_MIB` **and** an explicit `GGML_CUDA_SLAB_RESERVE_MIB`.  Ignored on a discrete GPU. |
| `MOE_EXPERT_CACHE_RESERVE_MIB` | `1024` | tuning | VRAM held back from the arena for the compute side and the KV cache. |
| `MOE_EXPERT_CACHE_MIN_MIB` | `0` | tuning | Auto-sizing floor; below it the cache declines instead of building a useless arena.  Decided **early** (a late disable would plan the target and the draft with different kernels). |
| `MOE_EXPERT_CACHE_MIN_RES_PCT` | `18` when auto | tuning | Minimum residency worth keeping. |
| `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` | unset = derived | tuning | The **draft/auxiliary context's** reserve (KV + narrow-2 compute + slack); unset/`0` uses the derived value.  An explicit value wins.  The model-load preflight can only charge the flat `3584` MiB placeholder before the embedded MTP head's derived reserve is known; since r652 a decline it reaches is re-evaluated at the derived (smaller) value instead of disabling the cache for the run (issue #663).  Also how the two-arm server declares its decode arm's reserve (§23). |
| `MOE_EXPERT_CACHE_SLOTS` | `0` | tuning | Explicit slot count hint (`0` = derive from the budget). With the default-on `MOE_EXPERT_CACHE_SIZING` (`DIAGNOSTIC.md` §1.2), `0` also lets the per-layer slot allocation be redistributed by marginal prior mass per slot byte; a nonzero hint restores uniform per-layer slot counts. |
| `MOE_EXPERT_CACHE_SIZING_PROMOTE_MAX_LOSS_PP` | `0.15` | tuning | Cumulative average prior-mass loss (percentage points) the default-on identity graduation pass may spend on donor layers to finish near-full layers (`>= 80 %` of `n_experts`) at full identity (`DIAGNOSTIC.md` §1.2).  `0` allows only zero-net-loss promotions; `NaN`/negative values are clamped to `0`.  The `-lv 4` sizing/re-arm/teardown census prints `promote_id=on promoted=N loss=X.XXXXpp`; the kill switch `MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0` restores the legacy `n_experts - 1` cap bit for bit.  Gate `scripts/gate-moe-sizing.sh` (gate 78). |
| `MOE_EXPERT_CACHE_DEDUP` | `0` | opt-in | Decode/MTP cross-token routing-ID dedup (blocks `0008`/`0012`, PRs #602 + #584): collapses the `n_used * n_tok` routing ids to first-appearance unique ids before `access_locked` in `moe_cache_update_host`, in the `devremap_prep_locked` lag-replay loop and in the sub-mirror batch repair (`devremap_submirror_repair_batch`, PR #617) (the full routing vector still drives the heat counters, `decay_call_locked` and the remap output loop). ~36% of ids skipped in the Windows eager shape; 8.8% skipped on a Linux partial host-pool shape (`-ncmoe 24 -lme 8`). `1` enables; `0` is the raw loop (default). The `-lv 4` teardown prints `decode_dedup=on (raw= uniq= skipped=%)`. |
| `GGML_MOE_DEVREMAP_ASYNC_1TOK` | `0` (off) | **opt-in** (blocks `0016`/`0019`, r744, contributor PR #726) | Cross-platform opt-in for a partial cold-capable MoE device-remap table: `1` enables the `n_tok == 1` async `!submirror` bypass (single-token decode does not route through the synchronous sub-mirror miss/repair barrier) and per-table `dr_remap_ev` reader-event tracking for cross-stream map overwrite/reuse safety.  `0` (default) keeps the pre-r744 paths exactly and creates no `dr_remap_ev` handles; the contributor's Windows dual-R9700 runs kept it off because the sub-mirror path served 100 % of offers (`async_1tok_bypass=0`), so it is not a default win.  `-lv 4` teardown prints `async_1tok_bypass=...` in the `device remap WDDM opt` line (on non-Windows only when the arm ran, with `event_kick=0`/`epoch_skip=0`).  Validated here on gfx1201 partial pinned MoE (`-ncmoe 7 --host-experts pinned --moe-cache-mib 576`, MTP n3): default vs `=1` identical greedy text, `async_1tok_bypass=153` with `=1`. |
| `MOE_EXPERT_CACHE_PERIOD` | `32` | tuning | LFRU decay period, in decay-clock ticks: every resident's use count and every ghost halve once per `PERIOD` ticks.  The clock advances by **one token's routed ids** (`n_used`) once per decode policy call, whatever the call's width, so a halving comes every `PERIOD / n_used` calls — about every 4 calls at top-k 8: 4 tokens at T = 1, 16 tokens when an MTP verify call carries T = 4, and likewise for an `n_parallel` batched decode call (the unit is the CALL, so the window in tokens scales with the call's width).  With `MOE_EXPERT_CACHE_DECAY_PER_CALL=0` ([`DIAGNOSTIC.md`](DIAGNOSTIC.md) §1.2) every routed id ticks it instead: a halving every `PERIOD / n_used` tokens at any width, about once per verify call at T = 4. |
| `MOE_EXPERT_CACHE_TOUCH` | `2` | tuning | `admit=touch`: uses since last resident before a fill is allowed.  `3` damps churn and gives up hit rate for nothing measurable — keep the default. |
| `MOE_EXPERT_CACHE_PREFILL_SEED_N` | `0` | tuning | How many prefill seeds (`0` = default). |
| `MOE_EXPERT_SEED` | **`eager`** | **opt-in (measured arm)** | How much of the sizing fill (arena seed and host-pool prewarm) happens up front.  `eager` = the pre-r270 behaviour; `auto`/`lazy` move the same bytes into the request and cost the device remap on a covering pool.  Neither is a default (`benchmarks/2026-11-12-expert-seed-policy.md`). |
| `MOE_EXPERT_CACHE_STEADY_MIN_GAIN_PP` | `1.0` | tuning | The marginal decode-band prior mass (percentage points) that makes taking the prefill band worth its whole-table re-seed.  Decided once, at the first prefill → decode drop.  `0` takes every growth. |
| `MOE_EXPERT_HEATMAP_DIR` | unset | tuning | Sidecar directory when the model directory is not writable.  On Windows (with `MOE_EXPERT_HEATMAP_WIN32`, `DIAGNOSTIC.md` section 1.2) it is the only alternative to the model directory; the cache-directory fallback below is POSIX-only.  Fallback: `$XDG_CACHE_HOME/llama-moe-heatmap`, `$HOME/.cache/llama-moe-heatmap`, `/tmp`. |
| `MOE_EXPERT_HEATMAP_DEBOUNCE_S` | `600` | tuning | Minimum seconds between mid-run heat-map writes (the server flushes at turn end; exit/teardown always flushes once).  A mid-run flush also requires `MOE_EXPERT_HEATMAP_MIN_DELTA` new routed selections unless this is `0`. |
| `MOE_EXPERT_HEATMAP_MIN_DELTA` | `1024` | tuning | Minimum new routed selections accumulated since the last flush before a mid-run heat-map save is eligible; bypassed when `MOE_EXPERT_HEATMAP_DEBOUNCE_S=0` (`0` disables the delta check too). |
| `MOE_EXPERT_HEATMAP_EXIT_ONLY` | `0` | tuning | `1` suppresses all mid-run heat-map saves; a clean exit/teardown still saves the accumulated delta once (when writable and dirty). |
| `MOE_EXPERT_HEATMAP_MAX_FAILS` | `3` | tuning | Consecutive write failures before persistence is disabled for the session (non-fatal throughout). |
| `MOE_EXPERT_HEATMAP_DECODE_SAMPLE` | `64` | tuning | Sampled decode-band heat tally for a fully-resident table, whose routing the identity path never reads back (one op in `N`, weighted by `N`).  `0` disables.  Measurement-side only. |
| `MOE_EXPERT_TRACE_MIB` | `1024` | tuning | Cap on the trace file, in MiB; recording stops at the cap with one warning. |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §1.2.*

### 1.2.1 Host-expert pool (`--host-experts pool`) — **no pinned master**

The default (`--host-experts pinned`, and `auto`) keeps a full pinned `ROCm_Host` master and allocates no
pool.  In POOL mode the host expert tensors sit in the model's read-only mapping (`ROCm_HostMap`, still
carrying its device so the scheduler keeps `MUL_MAT_ID` on the owning GPU) and every host read is served
from a pool slot.  Tiers: L1 the VRAM arena, L2 the bounded pinned pool (the only non-swappable tier), L3
the mapping → page cache → the GGUF.  **POOL mode is only for a host expert set that does NOT fit in RAM**;
when it fits, `pinned` is faster and cheaper on every axis.  Gate `scripts/gate-host-pool.sh`.

| variable / flag | default | class | what it does |
|---|---|---|---|
| `--host-experts pool` | `pinned` | option | Select the bounded host pool and drop the pinned master.  `pinned`/`auto` = full pinned master, no pool. |
| `-lme`, `--limit-host-experts auto|mirror|N` | `auto` | option | The host-expert budget in GiB (also the APU's GTT expert-store budget, §20).  **`N` is authoritative**: honoured in full, and `MOE_HOST_POOL_RAM_PCT` scales only a DERIVED budget; the CLI refuses `N` only at or above 100 % of the memory currently available and warns from 85 %.  An explicit `N` also emits one loader WARN naming the host expert **set size**, the coverage that `N` would buy (%), and the smaller `-lme` value that would cover the whole set (a `MIRROR`).  `auto` applies `MOE_HOST_LIMIT_FRAC` to the cgroup-aware available memory; `mirror` requests the whole set explicitly.  The RESOLVED pool verdict and fill mode are printed once at WARN (`MIRROR n/N` / `NEAR-MIRROR` / `COMPLEMENT` with coverage and `fills:`) and exposed in `GET /props` as `host_experts`. |
| `MOE_HOST_POOL_MIB` | `auto` | tuning | Process-wide pool budget: `auto` = `MOE_HOST_POOL_FRAC` % of the model's MoE host expert bytes, split by tensor size; `N` = explicit MiB; `0` = disable the pool (the master is still dropped and every miss takes the bounce path).  Under the default overflow-only sizing (`MOE_HOST_POOL_OVERFLOW_ONLY=1`, `DIAGNOSTIC.md` §1.2.1) host tensors that fit 100 % in the VRAM arena get 0 L2 slots and the budget water-fills only the overflowing tensors (up to a full mirror of each); the pinned bytes still stay within this budget and the derived/RAM caps. |
| `MOE_HOST_POOL_FRAC` | **`80`** | tuning | The auto percentage (1–100) of the model's host expert set, per table, capped at that table's expert count and by `_RAM_PCT`.  With the default overflow-only sizing it is distributed across overflowing host tensors only (full-VRAM tensors are skipped; `MOE_HOST_POOL_OVERFLOW_ONLY=0` restores uniform sizing across all host tensors).  **Not read in the mirror band** (`-lme auto` fits the set, the pool mirrors it, and 30/50/95 measure identically).  Coverage is the pool's decode lever, but **100 is deliberately not the default**: the ceiling does not yet reserve the model's own pageable footprint. |
| `MOE_HOST_LIMIT_FRAC` | **`80`** | tuning | The `-lme auto` ceiling as a percentage of **cgroup-aware available memory** (not of the host expert bytes — that is `_POOL_FRAC`): `min(MemAvailable, cgroup v2 memory.max - memory.current)`, walking up unlimited cgroup ancestors from the process's own cgroup; a box with no cgroup limit (and every Windows box) uses the pre-existing figure unchanged.  It decides "fits, so mirror (h=1.0000)" vs "does not fit, so bounded".  **Trap:** in the not-fitting band this knob IS the pool budget and it **overrides `MOE_HOST_POOL_MIB`** — force those A/Bs with `-lme 64` / `-lme 8`, not with this. |
| `MOE_HOST_POOL_RAM_PCT` | **`85`** | tuning / kill-switch | Ceiling on the **whole** pinned pool as a percentage of **cgroup-aware available memory** (`min(MemAvailable, cgroup memory.max - memory.current)`; no cgroup limit uses today's `MemAvailable`), measured once at the first pool build.  It applies to a **derived** budget only: an explicit absolute one (`-lme N`, `MOE_HOST_POOL_MIB=N`) is honoured in full and never scaled (the CLI refuses it only at or above 100 %, and warns above 85 %).  `0` disables the upfront proportional ceiling (and the Windows non-local prospective cap), which can silently fail every `cudaHostAlloc` for a table; on Windows HIP the live WDDM hard-ceiling guard (`MOE_HOST_POOL_WIN32_SHM_PCT`) still stops pinned growth unless that switch is also `0`, and a one-shot WARN says so; since r495 the WARN is reachable on **every** path, including with an explicit budget, where the explicit-budget WARN naming the adapter's `AvailableForReservation` is the one that fires.  The pool logs its RESOLVED layout once at WARN as the operator-visible verdict: `MIRROR 512/512` / `NEAR-MIRROR` / `COMPLEMENT` with the coverage and the fill mode (`fills: buffered (page cache as L3)` or `fills: O_DIRECT (page cache bypassed)`), and `NONE` when no pool was built.  The same verdict is in `GET /props` as `host_experts` (`state`, `slots`, `n_experts`, `coverage_pct`, `fill_mode`, `verdict`).  **Windows:** the pinned ceiling there belongs to the **loaded HIP runtime**, not to Windows — a driver `System32` copy latches at ~9.3 GiB of shared usage while the ROCm/TheRock runtime beside the executable pins 16–40 GiB; the loader names the loaded runtime and `MOE_HOST_POOL_PIN=0` closes the tier.  Since r493 a **derived** budget on Windows HIP is additionally capped by `MOE_HOST_POOL_WIN32_SHM_PCT` below, because crossing the adapter's non-local reservation is a TDR there rather than a refused allocation. |
| `MOE_HOST_POOL_WIN32_SHM_PCT` | **`70`** | tuning (**Windows HIP only**) | WDDM non-local (SYSMEM) ceiling control, read with `D3DKMTQueryVideoMemoryInfo` (`ggml_hip_win_shared_mem_budget`, block `0007`), whose resident figure walks every visible discrete adapter (the mirrored pinned/shared base from `max_d`, plus `sum_d` of each adapter's local-VRAM overflow; block `0012` adds the remaining `GGML_CUDA_SLAB=1` mapped slabs as `sum_d - max_d`).  The auto-sized pinned pool is capped at this percentage of `(AvailableForReservation - reserve - resident)`, where `reserve = min(ceiling/5, 4096)` MiB is deducted **before** the percentage so a high external shared load cannot shrink a proportional margin below the cliff; a live hard ceiling `AvailableForReservation - min(AvailableForReservation/8, 2560)` MiB is also enforced before the auto-sized pool (`table_pool_locked`), bounce-ring growth (`bounce_acquire`) and coalesced span-ring growth (`span_buf_ensure` / `span_buf_acquire`, with a 50 ms cache on recent refusals only).  The independent Windows commit-headroom guard below (`MOE_HOST_POOL_COMMIT_HEADROOM_MIB`) still applies when this is `0`.  On WDDM a `hipHostMalloc` past that reservation does **not** fail cleanly for the pinned-off latch to catch — it stalls ~19 s and trips a GPU TDR, poisoning the HIP context — so a budget derived from `MemAvailable` alone is not a safe bound there.  `0` disables the prospective cap, the live hard-ceiling guard and the 30 %-of-`MemAvailable` fallback used when the query is unavailable.  **70 is a measured-margin value, not a tuning optimum:** the reporter's knife edge on a 64 GiB / 2×R9700 box (`AvailableForReservation` 24002 MiB) passed at 22.15 GiB of shared use and TDR'd at 22.26 GiB, with ~1.95 GiB of ROCm pinned-cache/ring overhead beyond the pool itself, so 70 % leaves ~4 GiB below the cliff where 85 % would leave ~0.4 GiB.  An explicit budget (`-lme N`, `MOE_HOST_POOL_MIB=N`) is still honoured in full and only gets one WARN naming the figure to stay under.  Inert off Windows. |
| `MOE_HOST_POOL_SIZING` | `0` | opt-in | `1` = per-table slots from each table's routing **concentration** fitted to the same byte budget instead of a flat `FRAC`.  Measured at identical pinned bytes: decode up, prefill down. |
| `MOE_HOST_POOL_COV_PCT` | `90` | tuning | The mass fraction `cov_t` targets when `MOE_HOST_POOL_SIZING=1`. |
| `MOE_EXPERT_FILL_QD` | **`8`** | tuning | Depth of the **placement** read queue (a placement fill's whole work list is known before the first read; a demand miss's is not).  `1` restores one-read-at-a-time and is the A/B.  **A small complement is the other end**: on a ~10 % coverage pool of few-hundred-KiB tables, depth 1 measured ~1.8× depth 8 — `MOE_EXPERT_FILL_QD=1` is the arm for that shape. |
| `MOE_HOST_POOL_PREWARM_RESERVE_MIB` | **`1024`** | tuning | The `MemAvailable` floor the prewarm keeps for the rest of the process.  `0` disables the gate. |
| `MOE_HOST_POOL_RANK` | **`decode`** | tuning (mode selector) | Which persisted counter ranks the pool's content: `decode` (the one the arena itself seeds from), `combined` (prefill+decode), `floor` (keeps the prefill-hot `_RANK_FLOOR` % ahead of the decode ranking).  **`combined` is the documented workaround for a parallel-slot deployment** — the ranking's sign is workload-dependent. |
| `MOE_HOST_POOL_RANK_FLOOR` | `50` | tuning | The prefill-hot percentage kept ahead of the decode ranking, for `MOE_HOST_POOL_RANK=floor` only. |
| `MOE_HOST_POOL_SINK_SPARE` | `-1` (auto) | tuning | Absolute override for the exchange headroom `K` (slots per table kept free).  `-1` derives it from `_SPARE_PCT`.  The split sink has its own override, `MOE_HOST_POOL_SINK_SPLIT_SPARE`. |
| `MOE_HOST_POOL_SINK_SPARE_PCT` | `4` | tuning | The derived headroom as a % of a table's slots (floor `_SPARE_MIN`, cap slots/8), additionally capped by the table's **coverage gap** — a reserve larger than the gap starves the complement it protects. |
| `MOE_HOST_POOL_SINK_SPARE_MIN` | `2` | tuning | Floor for the derived headroom, in slots. |
| `MOE_HOST_POOL_SINK_SPLIT_SPARE` | `-1` (auto) | tuning | Split-aware sink headroom override, in slots; `-1` derives from `MOE_HOST_POOL_SINK_SPARE` and is capped at slots/4.  Split-sink behaviour is `MOE_HOST_POOL_SINK_SPLIT` (`DIAGNOSTIC.md` §1.2.1). |
| `MOE_DEVREMAP_SPLIT_COLD_SLOTS` | `32` | tuning | Portable pinned handoff-ring slots for the `-sm tensor` split decode cold-miss peer handoff, clamped 2–64; the `=0` kill switch is `MOE_DEVREMAP_SPLIT_COLD_SHARE` (`DIAGNOSTIC.md` §1.2.1). |
| `MOE_DECODE_MISS_QD` | **`12`** | tuning | Wave queue depth of the parallel decode-miss NVMe engine (block `0012`, PR #617; the `=0` kill switch is `MOE_DECODE_MISS_PARALLEL`, `DIAGNOSTIC.md` §1.2.1), clamped 1–16; `MOE_EXPERT_FILL_QD` is honoured when `MOE_DECODE_MISS_QD` is unset.  Default 12 matches the locked submission default; lower it on slow storage or for bisection. |
| `MOE_HOST_POOL_STAGE_SPAN_EXPERTS` | `16` | tuning | Experts per coalesced read; clamped 1–64.  The shortest run worth a span (2) is a code constant, not a knob. |
| `MOE_HOST_POOL_BOUNCE_SLOTS` | **`32`** | tuning | Maximum entries per device in the shared pinned bounce ring (`1`–`4096`; read only when `MOE_HOST_POOL_SHARED_BOUNCE=1`, `DIAGNOSTIC.md` §1.2.1).  Entries are sized to the largest pageable expert stride on the device.  On Linux gfx1201 the default measured a peak of 9 entries (35B-A3B, 7.4 MiB) and 10 entries (122B, 22.1 MiB) with zero waits; lowering it trades pinned RAM for waits on the bounce path (`=1` is the stress arm). |
| `MOE_HOST_POOL_COMMIT_HEADROOM_MIB` | `4096` | tuning (**Windows HIP only**) | Minimum system commit headroom kept free below `CommitLimit` before an implicit pinned growth (auto-sized pool, bounce ring, span ring) is allowed; queried live with `GlobalMemoryStatusEx().ullAvailPageFile`.  A request that would leave less than `need + this` available is refused with one WARN naming the figures and the pinned tier latches off / falls back to pageable (no crash, `status=ok`).  `0` disables the guard; it is independent of `MOE_HOST_POOL_WIN32_SHM_PCT` so setting that to `0` does not silently remove the Windows commit-charge protection.  Inert off Windows HIP. |

**Prefill expert transports.**  Three exist — the **device gather** (`GGML_SCHED_DEVGATHER`, §2), per-expert
copy-engine staging (`MOE_HOST_POOL_STAGE_BATCH=0`), and the one-launch staging kernel (the pinned tier's
default).  On one GPU the gather is the stable default and wins at small ubatches; the one-launch kernel
should not be selected on either tier (it monopolises the CUs).  There is **no width threshold to encode** —
the copy-engine arm's width band does not reproduce and every copy-engine arm is bimodal.  Judge a transport
with `A B B A`: identical consecutive runs of one unchanged arm alternate between two levels, so a plain
`A B A B` reads as a ~6 % win for whichever arm sits in the even positions.

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §1.2.1.*

### 1.3 The movable-boundary slab (block 06) — `GGML_CUDA_SLAB`, default **on**

ONE slab per device, reserved and mapped **exactly once**, split by a movable boundary: the work pool
(compute buffer) below, the MoE arena above.  Growing the work region is a boundary move inside the mapped
slab (the lowest arena chunks change owner and their tables are evicted), so **HIP is not called at
runtime** and the work region's base VA never moves.  The slab is armed whenever the expert cache is
enabled, independent of `--fit`; if it is armed but cannot be created the run logs why: an AUTO creation
fit shortfall (reserve + two chunks, or the work buffer) falls back to the plain no-slab automatic arena
(r652, issue #663), an explicit small budget takes the bounded plain arena (r634), and a creatable slab
that cannot host `work + minimum arena` **streams** the experts from the host (issue #136).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_SLAB_CHUNK_MIB` | `64` | tuning | Boundary-move granularity (a power of two).  Arena *allocations* use the finer VMM granularity, so this does not waste arena. |
| `GGML_CUDA_SLAB_RESERVE_MIB` | `headroom + the draft CONTEXT estimate` (floor `1024`) | tuning | Left OUTSIDE the slab for the weights / KV / draft / workspaces.  A **hard** constraint — ROCm will not unmap a sub-range of the slab's single mapping, so a value too small ENDS THE RUN.  An explicit value is taken **verbatim** (no `+ headroom`), which makes it the only knob that reaches the narrow-2 shortfall branch (a draft compute region that pins over arena tables instead of the spare). |
| `GGML_CUDA_SLAB_MIN_ARENA_MIB` | `2048` | tuning | Hard cache floor: the slab is created only if it fits `work buffer + this`; otherwise it declines, logs the **whole fit arithmetic**, and the cache STREAMS from the host (a creatable slab that cannot host work + the floor keeps the issue #136 streaming fallback).  Since r634 an **explicit** cache budget below this default floors the slab at the budget (with 2x room for the wide work growth) unless this variable is set explicitly; a slab that still cannot fit an explicit small budget falls back to the plain bounded raw arena, while since r652 an AUTO slab that cannot be CREATED at all (reserve + two chunks, or the work buffer after the reserve) falls back to the plain automatic arena instead of disabling the cache (issue #663).  Below the floor a small arena measured slower than the plain host path on some shapes, so lowering it remains a **measure-it-yourself** trade, and the decline message prints the value that would have fitted (r440). |
| `GGML_CUDA_SLAB_HEADROOM_MIB` | `1408 + 128 x n_gpu` (1536 / 1664 / 1792 MiB) | tuning | How much stays free outside the slab when `slab_extend` reclaims the reserve the model did not need.  A **MiB value, not a boolean**; `0` disables the reclaim.  **Not slack**: it must cover every allocation made after that point, including ones that cannot be redirected, and it is also what `slab_extend` maps the arena's physical FROM, so spending it on anything fixed starves arena growth.  Not interchangeable with arena.  The MoE cache asks for at least `6144` when every cache table is unsplit and the tables span more than one device; an explicit value still wins.  **At the VRAM cliff, raise the headroom instead of dropping hipBLASLt.** |
| `GGML_CUDA_POOL_MIN_FREE_MIB` | `512` when the cache holds host-expert tables, else `0` | tuning / kill-switch | The workspace pool's first attempt refuses like an OOM when it would leave less than this free, so its flush + retry runs.  The retry has no floor, so it never aborts.  `0` disables the floor. |
| `GGML_CUDA_MIN_FREE_MIB` | unset / `0` = off | **opt-in budget** | A device-wide free-VRAM floor at the single allocation choke point: an allocation that would leave less free is refused like an OOM, so every fail-soft path above it still runs.  The knob for a card genuinely too small for the requested `-c` / `-ngl`, and the important one on Windows/WDDM, where an over-committing allocation is paged and a later access faults the device.  Inert while the slab is armed. |
| `GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS` | `2` | tuning | The CUSHION above the decode/verify band, in compute chunks: the transport region's base sits this many chunks above the band, so a band raise that stays inside the cushion costs no VA move at all (`0` = no cushion).  A cushion, not a guarantee — a very long prompt can still want more band than it holds, and that case keeps the deferred raise as the correctness fallback; if the census's overrun counter is non-zero, *this* is the number to raise (not the presence of the fallback).  The region itself is DERIVED (one transport buffer × the depth, §31): there is no MiB knob, and the retired `GGML_CUDA_SLAB_RING_MIB` named no resizable quantity (§13). |
| `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT` | `50` | tuning / kill-switch | Caps an **optional** raw allocation at this percentage of free VRAM when the slab is active.  With the H2D ring inside the slab this guards the **FA prefill staging arena** and `h2d_scratch` (since r572).  A refusal is graceful (the staging falls back to the native K/V read / serial upload) and is sometimes *faster*.  `0` restores the unbounded behaviour **and** also disables the HIP slab-inactive floor below.  Inert unless the slab is active or HIP is in the slab-inactive floor path. |
| `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB` | `768` | tuning (**HIP, slab inactive**) | The free-VRAM floor an optional raw allocation must leave when the movable-boundary slab is inactive: Windows WDDM's default-off slab, and on Linux a dense model, a declined slab or `GGML_CUDA_SLAB=0`.  `optional_alloc_within_free_cap()` refuses a request of `req` bytes when `free - min_free < req`, for the FA prefill staging arena, the H2D ring and `h2d_scratch` (a fail-soft refusal; the caller falls back).  Auto-raised to `max(768, GGML_CUDA_LOW_FREE_MIB + 256, GGML_CUDA_MIN_FREE_MIB)` when those are set higher; this variable overrides explicitly, and `0` disables the floor (`GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT=0` disables it too).  Inert on non-HIP backends and whenever the slab is active. |
| `GGML_COMPUTE_BUFFER_CHUNK_MIB` | `256` | tuning | The compute buffer is allocated in whole chunks + one spare, so growth inside the chunk is free; `0` falls back to `GGML_COMPUTE_BUFFER_MARGIN_PCT`.  Applies only when the slab is in use — and since r139 only a ***live*** slab, per device (a declined slab must not keep chunking its streaming compute buffer). |
| `GGML_CUDA_POOL_CACHE_MB` | unset / `0` = unlimited | **opt-in tuning** | Cap on the bytes of FREED buffers the **legacy** pool keeps cached; before a new device allocation, the pool frees them (never during graph capture).  Whole-cache flush, not largest-first eviction. |
| `GGML_CUDA_POOL_WIDE_MIN_MIB` | `1` | tuning | The smallest pool allocation redirected into the wide band. |

### 1.3.1 What the slab subtracts from the arena, in the order it becomes binding (r440)

The slab is created **before** the weights are all resident and before the speculative draft context exists, so it
**reserves** VRAM for what arrives later and maps only the rest.  The terms, largest first, are the **headroom**
(`GGML_CUDA_SLAB_HEADROOM_MIB`, what every later outside-the-slab allocation draws on), the **draft/aux reserve**
(the speculative context's KV + narrow-2 compute + slack, `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` or the derived value),
and the **transport region** (`GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS` / §31 -- the prefill staging ring).  A
failing fit now prints all of them with their sizes and each term's knob, and the `MIN_ARENA_MIB` value that would
have fitted; before r440 it printed the reserve alone, which is why a `-ncmoe` sweep was the only way to find out
that a *speculator* had taken the arena (issue #440).

* **The transport region is the term that YIELDS** (r440).  The expert cache is worth a multiple of the staging
  ring, so when `work + arena floor + transport` does not fit but `work + arena floor` does, the region is dropped
  for the run (the same decision `GGML_SCHED_STAGE=0` makes by hand) instead of declining the cache: measured on
  one RX 7900 XTX (gfx1100, 24 GiB), Qwen4-35B-A3B UD-Q4_K_M `-ncmoe 4` went from **STREAMING** (73.4 t/s decode) to **arena 2212.9 MiB,
  98.4 % residency, 96.7 t/s** (+32 %) with the same greedy text.
* **The priming sizing cannot reclaim the reserve** (`MOE_EXPERT_CACHE_SIZE_AT_PRIME=1`, the default).  The
  extension would map that VRAM before the first wide prefill's graph exists, which is r74's
  `hipGraphInstantiate` abort.  So whatever the reserve did not need stays unmapped for the whole run, and the
  sizing now says so with the size (`... MiB of the slab's reserve is NOT handed to the arena at the priming
  sizing ...`).  `MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` reclaims it and pays the arena sizing + seed on the first
  request: measured on the same box, `-ncmoe 14` + MTP n2 goes 5545.3 -> 6483.8 MiB of arena (76.2 -> 89.1 %
  residency) and 112.5 -> 117.4 t/s decode (+4 %).
* **An embedded MTP head's reserve is DERIVED, not the flat 3584 MiB constant** (r440).  The flat constant is the
  FIELD draft's footprint, 2647 MiB of which is a *separate* draft's weights; an embedded head runs the target's
  weights, so charging them again taxed the arena by ~2.5 GiB on exactly the `-ncmoe` + MTP configuration.  On the
  same box that was **arena 3042.8 -> 5545.3 MiB (41.8 -> 76.2 % residency), 102.9 -> 113.0 t/s decode (+9.8 %)
  and 1231 -> 1383 t/s prefill**, same greedy text.  A `-md` draft GGUF keeps its own estimate (its geometry, its
  weights).

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §1.3.*

---

## 2. Scheduler and H2D staging (block 06)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_SCHED_PIPELINE` | unset = **on** | tuning | The staging transport itself: a 1–3 buffer PIPELINE whose buffers live in the slab's transport region, filled ahead of the compute that consumes them (§31).  `0` = no pipeline at all.  The kill switch's semantics are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §31. |
| `GGML_SCHED_PIPELINE_BUFS` | unset = the expert cache's residency rule (**0–3**; `GGML_SCHED_STAGE_SLOTS` is its alias) | tuning | The pipeline's **buffer count** — one number that the scheduler's depth, this backend's stage slots and the slab's transport region all read (through the `slab_stage_slots` device hook), so the region cannot be carved for fewer buffers than the pipeline uses.  **`0` is a real answer: GATHER** (no carve, no staging) for a shape whose arena cannot afford even one buffer.  Parsed in ONE place (the CUDA backend's transport authority); a user value is clamped to 1–3 and always wins. |
| `GGML_SCHED_STAGE_EXPOSE_US` | `38` | tuning | The selector's crossover on the **slot form** (one device, or `-sm layer`), in µs per token: the host bytes a staged ubatch would have to pull over the link, divided by the device's calibrated H2D bandwidth.  Above it the copy engine's overlap wins and the pipeline stages; below it the used-only gather wins.  It decides outright for the graphs before the first gather measurement and is the tie-breaker in the band where the measured byte ratio cannot discriminate (`GGML_SCHED_STAGE_FILL_RATIO`, §31); a different link moves it. |
| `GGML_SCHED_STAGE_EXPOSE_US_SPLIT` | `66` | tuning | The same crossover for the **`stage_input` form** (a `-sm tensor` split's Meta backend): measured 62/67/70 µs/token across three shapes against the slot form's 38 (`benchmarks/2026-12-12-stage-select-per-form.md`), and 62-63 µs after r501 removed the drain copy that form used to pay (`benchmarks/2026-12-12-meta-inplace-consume.md`) -- the copy was not what set the crossover, so the constant stands.  Read wherever the slot form's value is, and only on a backend whose staged transport is `stage_input`. |
| `GGML_SCHED_STAGE_MIN_TOKENS` | calibrated from the H2D link (`1536` at 14.5 GB/s, floor `64`) | tuning | Width gate floor; below it the copy loop's gather branch serves the input instead (`0` = stage for every batch above the graph-capture-safe width). |
| `GGML_SCHED_STAGE_MAX_MB` | unset | tuning | Hard per-slot budget cap; `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT` (§1.3) also applies to a growth. |
| `GGML_SCHED_DEVGATHER` | **unset = pool-backed tables only** | tuning / A/B | Unset: a `--host-experts pool` table's routed `MUL_MAT_ID` is served by the device gather in the **prefill band**, everything else keeps whole-table staging.  `0` = kill switch.  `1`/`force` = the historical A/B arm for either host-expert mode (it costs a `pinned` master a large share of its prefill).  The decode band keeps the arena slot-remap read on purpose.  Prefill logits are bit-identical to staging. |
| `MOE_GATHER_NSPLIT` | `32` | tuning / A/B | Chunks per expert in the MoE device gather (block count `n_experts * n_split`).  A prefill ubatch routes essentially every expert, so the copy is pipeline-limited at a small per-call volume.  `8` restores the pre-r325 launch; clamped 1–256. |
| `GGML_OP_OFFLOAD_MIN_BATCH` | `32` | tuning | The workload-size cut for a **plain** host weight, in rows: below it the op runs on the CPU.  Resolved once per process and read per device (`ggml-cuda.cu`), so it must be set before the process starts.  It is the delivery's ONLY CPU/GPU split for routed work — there is no per-expert arm, because `--moe-cache-cpu-share` has no equivalent (§1.2) — so this is the knob that chooses how much routed work the CPU takes, and the warning that option prints points here.  A **host-expert** routed `MUL_MAT_ID` is exempt at every width while `GGML_MOE_HOST_OFFLOAD` is on (its GPU arm streams only the routed experts, so the copy-whole-bank premise does not hold): use `GGML_MOE_HOST_OFFLOAD=0` (`DIAGNOSTIC.md` §2) to put that one back on the CPU.  Moving it changes the text of a short-prompt shape it reaches, so re-verify both arms. |
| `GGML_META_SPLIT_COPY` | unset | tuning | Meta-backend split copy handling. |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §2.*

---

## 3. MTP / speculative decoding

The tuned adaptive-MTP controller is `--spec-type draft-mtp-adaptive` (a CLI flag, not a variable).  One behaviour of this section is on by default and needs no
variable to use it: the qwen4exp MTP head's hidden-state norm takes the **grouped** per-stream form (one RMS per
hyper-connection stream, then the `[hc_dim]` gamma), which is a draft-side choice -- it cannot change a generated token and
only moves draft acceptance -- so its switch is the kill-switch `LLAMA_MTP_HNORM_GROUPED=0`, documented in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3 with the measurement behind the default (GitHub issue #454).  The same holds for the
host h-rows path's ingest barrier (r476): it exists so the pre-r473 host arm is reproducible, it has no effect on the
device path that ships by default, and its only switch is the kill-switch `LLAMA_MTP_INGEST_SYNC=0` -- also in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.
The DFlash/DFlash2 cumulative-probability draft cut (`LLAMA_DFLASH_P_CUM` / `LLAMA_DFLASH2_P_CUM`, default `0.3`
on a single device and `-sm layer`, `0` under a Meta tensor split) is also default-on where beneficial; its
rows and the tensor-split default live in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.
The adaptive sampled-DFlash2 draft depth (`LLAMA_DFLASH2_ADAPTIVE`, default on on a single device and `-sm layer`,
depths 3/7 at `--spec-draft-n-max 7`, default off under a Meta tensor split, `=0` kill switch) is the same shape; its row and
the tensor-split default live in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.
The hybrid n-gram + MTP arbiter (`LLAMA_SPEC_HYBRID_ARBITER`, default on when both families are in `--spec-type`,
`=0` kill switch) is also default-on where beneficial; its row lives in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.
The ngram-mod share of the recurrent rollback window (`need_n_rs_seq()` covers ngram-mod drafts up to the
15-token rollback bound; default on when the draft can be that short, `LLAMA_SPEC_NGRAM_MOD_RS_SHARE=0` kill
switch) is the same shape and its row is in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.
The unused MTP nextn-tail export/device-write skip (`LLAMA_QWEN4EXP_MTP_SKIP_TAIL2`, default on, `=0` restores the
legacy second full-row tail) is the same shape and its row is in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.
The `--fit` draft-aware `-sm layer` split balance (`LLAMA_FIT_DRAFT_BALANCE`, default on, `=0` disables) is a kill-switch with its row in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.
The MTP draft device `h_nextn` ping-pong (`LLAMA_MTP_DRAFT_DEV_H`, default on) and the exact greedy device argmax
(`LLAMA_MTP_DEV_GREEDY`, default on) are the same shape: each has a `=0` kill switch and both rows are in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.

| variable | default | class | what it does |
|---|---|---|---|
| `MTP_DRAFT_N_UBATCH` | `512` | tuning | Caps the MTP draft's encoder-injection chunk (the draft only drafts `n_max+1` tokens, so the wide chunk's VRAM goes to the arena).  `0` restores the target's `-ub`; a tiny cap costs prefill speed.  It is also the draft cache's ubatch, so it sizes the draft window's spare room and the draft reserve `--fit` charges; since r627 a single-layer narrow-ubatch MTP draft (`kv_layers == 1`, draft ubatch <= 512) charges a tiered compute reserve of `384/512/768 MiB` at `n_ctx <= 64K / <= 128K / > 128K` instead of the flat `768/1024 MiB`, and a separate `-md` MTP head uses the draft ubatch for that estimate (an explicit `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` still wins). |
| `LLAMA_MTP_DRAFT_OP_OFFLOAD` | unset | tuning | Op-offload behaviour for the draft model. |
| `LLAMA_MTP_SPARSE` / `LLAMA_MTP_SPARSE_DECODE` | unset | tuning | Sparse qwen4exp MTP draft attention (default on; `LLAMA_MTP_SPARSE=0` restores the plain cache + dense draft attention).  Since r626 a granted `--spec-draft-kv-window` also routes the sparse draft to the plain cache (§17.2). |
| `LLAMA_MTP_INGEST_TAIL` | unset/`0` = every row | **opt-in tuning** | Feeds the MTP draft only the last N positions of each prompt (the server reports each prompt end; generation rows are always fed).  Output is unchanged but draft acceptance drops — a speed/look-back trade.  The target side is skipped too: a prompt ubatch below the installed tail no longer copies its nextn hidden state to the host, which removes a whole-path synchronise.  Tools other than the server never report a prompt end. |
| `LLAMA_MTP_DEV_ROWS` | unset/`1` = device rows | **kill-switch** | Keeps the target's MTP hidden rows (`h_nextn`) in a device buffer and lets the drafter read them in place instead of copying them back after every target decode.  **On by default since r473, for correctness:** under host-expert offload (`-ncmoe` + a partial expert arena) a `draft-mtp` run on the host-row ingest is not reproducible run to run — the target's greedy text takes a different near-tie per process — while the device rows read ONE text (`INVARIANTS.md` r471 item 4, `benchmarks/2026-12-10-mtp-host-rows-repro.md`).  `0` restores the host rows (the pre-r473 behaviour and the bisect arm; `scripts/gate-moe-residency-repro.sh` fails on it).  The cost is the ordering handshake (one blocking event wait plus two blocking row copies per round): neutral on this box, and a measured decode **loss** on a Windows/HIP box when it was the opt-in (issue #318) — correctness outranks it.  Gate `scripts/gate-mtp-dev-rows.sh` (which arm ran).  **Inert on the two-arm server** (§23/§24): the device path binds a draft to ONE target context and the pair has one per arm — the server keeps the host readback. |
| `--spec-draft-mtp-vocab N|auto` | `0` (off; unchanged) | **opt-in option** (env alias `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB`; accepts `N`, `0` or `auto`) | MTP drafts only: score the draft with a script-balanced subset of up to `N` LM head rows — control/user-defined and byte tokens first, then ASCII/Latin 50 %, CJK 45 % and other scripts 5 % in ascending token-id (merge) order — or, with `LLAMA_MTP_VOCAB_BALANCED=0`, the legacy rows for token ids `< N` plus the control/user-defined ids; then scatter those logits into a full-vocabulary row of `-inf` (the `d2t`-trimmed arm is unchanged and never balanced).  The **target still verifies the full vocabulary**, so a trim can lose a proposal and never accept a different token.  **Three-way precedence** (`INVARIANTS.md` r447): the flag wins when given (`N` rows of the head the graph scores with — on a file that also carries a `d2t` table that head is already trimmed, and the scatter uses the table's MAPPED token ids); with no flag a file that carries `d2t` keeps upstream's trim; otherwise the full head.  An `N` that cannot be honoured **warns and falls back** in that order (`requested subset -> d2t if present -> full vocabulary`) and the `-lv 4` census line says which arm ran.  **It pays when `N * n_devices < the head's row count`** (measured `+1.4 %` on the dense 27B at 2 devices, `-2.2 %` at 3 — the subset head is mirrored per device while the untrimmed one is split), so the default is off.  **Since r464 a request that leaves the subset drafts with the full head**: when 1/8 or more of its last 64 tokens are outside the subset (`llama_mtp_draft_vocab_contains`, i.e. the ids its rows really scatter to, which on a `d2t` head are the file's MAPPED ids), the request switches and STAYS on the full head for the rest of the request, decided from its own prompt before the first draft.  That removes the non-Latin cost the option used to carry (Qwen4-35B-A3B Q8_0, 2x R9700 `-sm tensor`, MTP-2, `N = 98304`: zh -15 %, ru -28 %, mixed -19 % against the full head, all three back to parity with identical text and identical acceptance).  `LLAMA_MTP_VOCAB_FALLBACK=0` stands it down (`DIAGNOSTIC.md` section 3).  **Since r623 the untrimmed subset is script-balanced by default** (contributor PR #624; `LLAMA_MTP_VOCAB_BALANCED=0` restores the legacy `id < N` prefix, `DIAGNOSTIC.md` section 3): on the Qwen3.8 tokenizer (248,320 rows: 140,071 ASCII / 55,571 CJK / 52,146 other / 33 special + 256 byte) it fixes the CJK starvation of the prefix rule (a Chinese prompt at `N = 98,304`: 0/52 tokens outside the subset against 18/52, so 0 fallback flips against 1; the 27B 1-GPU run reads 59.2 t/s against 54.6 full-head and 54.8 legacy-fallback) at a measured English/code cost (5.1 % / 4.6 % / 3.4 % tokens outside the subset against 0.0 % / 0.2 % / 0.0 % legacy; acceptance 0.494 vs 0.531 on the English prompt, and at `N = 65,536` a `last-64` OOV of 8/64 trips the fallback where legacy does not) — `LLAMA_MTP_VOCAB_BALANCED=0` is the arm for a low-id-prefix workload, and the balanced buckets are ASCII/Latin + Han CJK + other (kana, Hangul, Cyrillic stay in the 5 % other bucket and still fall back).  **`auto` resolves N from the model at MTP-context creation instead of guessing**: the planner counts the tokenizer's r623 script buckets (or the legacy prefix when `LLAMA_MTP_VOCAB_BALANCED=0`), evaluates the candidate grid (multiples of 8192 above 65,536 head rows, else head_rows/32) and recommends the smallest N clearing the calibrated coverage floors (ASCII/Latin >= 30 %, CJK >= 75 % in balanced mode; other-only vocabularies >= 75 %) that also satisfies `N * n_devices < head_rows` and the selected-row row limits, where `n_devices` is the physical device count the model is split across (the Meta child count under `-sm tensor`/`relaxed-tensor`, `model.devices` otherwise, 1 for CPU-only).  Explicit `N` always wins, `0` stays off, and the three-way precedence is unchanged: if `auto` finds no paying candidate (or the architecture/shared-head/merge-order/BPE/d2t mapped-prefix checks decline it) it behaves as no subset request, leaving the file's `d2t` trim or the full vocabulary in charge and saying why in the `-lv 4` census (`mtp_draft_vocab auto: resolved to N ...` or `mtp_draft_vocab auto -> no subset (...)`).  `gemma4`/`gemma4-assistant` is refused by `auto` (measured cuts below ~245760 halve draft acceptance and 245760 saves nothing; explicit `N` still overrides).  On a `d2t`-trimmed head `auto` resolves N as a draft-row count only when the mapped prefix also clears the coverage and mapped-id merge-rank checks.  The resolved subset head bytes (`n_sel * row_bytes` plus the I64 id table, mirrored per device under a tensor split or one copy otherwise) are charged to the `--fit` estimate (`common_fit_extra_model.subset_bytes`) and to the slab's draft reserve, so the subset no longer comes out of the outside cushion.  No default changes: `0` remains the default when the option is omitted. Pair it with `--spec-draft-n-max 7`: above that the purity promise does not hold with or without the trim (`GREEDY-PURITY.md` §48, `benchmarks/mtp-adaptive-methodology.md`). |
| `LLAMA_SPEC_ALIGN_WIDTH_BAND` | **`16`** | tuning (opt-in; `0` = off) | The verify **width** that bounds the aligned draft depth on a config with **no** arena (`band == 0`: all-in-VRAM, `-sm layer`, no routed expert).  The bound is `width / n_drafting - 1` rows per sequence; without it a multi-slot draft on such a config was unbounded and left the decode kernels' small-batch families.  **16 and not 8**: at the two widths the fixed-depth arms measure 16 rows ahead on 3 of 4 shapes, so the *unbounded* width was the defect.  1 and 2 slots are inert.  Gate `scripts/gate-spec-width-band.sh`. |
| `LLAMA_NGRAM_V2_REPLAY` | unset = off | **opt-in tuning** (`=1` on) | Asks the target for a replay rollback as deep as the longest enabled n-gram draft (`ngram-v2` 63, `ngram-mod` 64, the `ngram-map` family's `size_m`) through `llama_context_params::n_rs_seq_replay`, separate from the model drafter's depth (MTP 3, DFlash2 7, clamped to 15).  A partly accepted long n-gram draft is then a device `seq_rm` instead of the server's host checkpoint, restore and second verify.  Granted only for an arch that rolls back by replay (qwen35, qwen35moe, qwen4exp, clover_moe, nemochonk, the KDA family), with `-np 1` and `n_ubatch >= depth + 2`; otherwise a log line says why and nothing changes.  The NemoChonk tensor-split hard window cap is applied **after** the raise, so a replay request cannot lift it (the server caps every draft at the final window).  **What arming it costs**: the recurrent buffer of one sequence grows with the depth (Qwen3.8-27B: 163 MiB at depth 3, 367 MiB at depth 63); a verify batch of 2..depth+1 rows is kept pending and runs on the sequential GDN kernel, so above 16 rows its arithmetic differs from the chunked kernel the same width takes with the switch off, and greedy text can move on a near-tie (the documented wide-verify trade, `GREEDY-PURITY.md`); prefill and draftless decoding are unchanged (only a verify is kept: `llama_rs_replay_keep`).  Because the depth request is made before the MoE arena's post-context band clamp, on an active arena the context can allocate the unclamped depth while the drafts are clamped to the band (memory over-provisioning, not a wrong result).  **Why opt-in** (the maintainer's decision, 2026-12-22: leave default off for now; may flip later): it is a per-setup trade, not a default.  It costs the memory above, needs `-np 1`, and can move greedy text on a wide-verify near-tie; what it buys is small and depends on how much the n-gram drafters draft (measured on gfx1201, r593: +1.8 % (ngram-v2) / +3.9 % (ngram-mod) on Qwen3.8-27B, about +8 % on Qwen3.6-35B-A3B with host experts in replay-on over replay-off, +2.2 % on Qwen4-35B-A3B with MTP).  An earlier "-30 %" (r555, Qwen4 at `-ncmoe 12`) did not reproduce once the replay kept only verify batches.  Saved states above depth 15 carry live-range rows, which a `-sm tensor` (meta buffer) reader refuses: a state saved at that depth by a single-GPU or `-sm layer` context does not load into a `-sm tensor` one.  Short ngram-mod drafts (up to the band clamp's 15) already take the device rollback by default through `need_n_rs_seq()` (`LLAMA_SPEC_NGRAM_MOD_RS_SHARE`, `DIAGNOSTIC.md` §3); this switch remains the deep (long-draft) request. |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §3.*

---

## 4. Model loading and context

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_TENSOR_HOST_BUFT` | unset | tuning | Host buffer type for overridden tensors. |
| `LLAMA_DEVICE_INPUT` | off | **opt-in** | Device-side input handling. |
| `LLAMA_DROP_COMPUTE_BUFFERS` | **on** (every tool) | tuning / kill-switch | Drop the wide-prefill compute layout at the prefill→decode transition so a wide `-ub` and a large arena coexist.  Follows `common_params::drop_compute_buffers`; the env sets `0`/`1` explicitly.  A server drops too (the slab reclaims a later wide layout with a boundary move).  `0` is only needed where the compute layout cannot be reclaimed, i.e. with `GGML_CUDA_SLAB=0`. |
| `LLAMA_DROP_EXTRA_RESERVE_MIB` | `0` | tuning | When the drop fires, VRAM held out of the arena per device for a later compute growth.  A reserve only costs arena; the margin covers the small post-drop growth. |
| `LLAMA_LAZY_SIZE_MIB` (`--lazy-size N`) | `0` = unbounded | tuning / option | Bounded row-pool budget of the unified PLE manager, in MiB (page-rounded; slots + row index + worker scratch, accepted once per model by the fit arithmetic).  The cap limits only the managed host row pool — it does **not** bound the OS page cache; `--load-mode` is the single transport authority for bulk load and for a BOUNDED row pool (`dio` + `--lazy-size N > 0` = unbuffered hard read bound); an unbounded manager (the default, `--lazy-size 0`) stays on buffered page-cache reads even under `--load-mode dio`, because per-row O_DIRECT random reads wreck PLE gathers (issue #650, r639); every other mode = buffered page-cache reads, unbounded mapped = the model mapping.  `0` or unset is unbounded; a negative value is refused.  `--lazy-mode off` bypasses the manager and loads the marked table as an ordinary tensor under `--load-mode`; `auto` uses the manager only for marked tables larger than `--lazy-threshold`; `on` uses it at every size.  Fit arithmetic charges the accepted bounded pool once per model and nothing for unbounded rows; `off` charges the whole table as resident (r434, amended r581). |
| `LLAMA_LAZY_THRESHOLD_MIB` (`--lazy-threshold N`) | `4096` | tuning / option | The `--lazy-mode auto` size cutoff in MiB: a `TENSOR_READ_LAZY` table at or below it bypasses the unified PLE manager and is handled as an ordinary tensor under `--load-mode`; larger tables are owned by the manager.  `on` ignores the cutoff and `off` bypasses the manager at every size.  Negative values are refused. |
| `LLAMA_LAZY_IO_THREADS` | derived (`4..16` from hardware) | tuning | Persistent I/O worker count of the unified PLE manager (clamped `1..64`); the dequant/gather fan-out also obeys `LLAMA_PLE_THREADS` / `--threads` (see `DIAGNOSTIC.md` §4). |
| `--act-type f32|bf16` (`LLAMA_ARG_ACT_TYPE`) | `f32` | **Option / opt-in numeric** | Activation type of the graph: `bf16` is the upstream opt-in BF16-activation path (PR #33975), resolved per reserve by `llama_context::resolve_act_type()` only where the arch (`llama`, `qwen35`, `qwen35moe`, `qwen4exp`), all layer devices and every op of the prompt/token reserve graphs support it; otherwise it logs a WARN naming the reason and uses `f32`.  **Default/off path is F32 and unchanged** (coherence/KLD).  The delivery corner cases are unioned: `-sm tensor` and `-sm relaxed-tensor` are supported through the Meta device's all-child `supports_op` probe; host-resident MoE tiers (`-ncmoe`, `--host-experts`, `-lme`) and the delivery MoE arena (`MOE_EXPERT_CACHE_MIB`, `--moe-cache-mib`) keep host/cached expert matmuls F32 through `llm_graph_f32_act()` (only upstream's dormant C-API `moe_cache_size > 0` declines); two-lane prefill (`-tlp`), KV window/streaming/attendance and MTP/draft contexts carry the resolved type.  Documented clean declines with a WARN: unsupported arch, LoRA, eval callbacks, un-offloaded KV, CPU layers and non-LoRA host-memory matmul weights.  The delivery's F32-activation BF16 machinery stays independently selected, but under `--act-type bf16` the paths that require F32 operands stand down where the operand is already BF16 (MMB BF16-dense/FP8/I8/NVFP4 routes, `GGML_CUDA_BF16_PRODUCER`/`_SRC1_CACHE`/`MMB_PRODUCER_BF16` conversions, and the F32-only fused qwen4exp HC mixer/combine); BF16 K/V, `GGML_PREC_BF16`, `GGML_CUDA_GDN_CHUNKED_BF16`, `GGML_CUDA_FUSE_GATE_BETA_BF16`, `GGML_CUDA_MMB_HC16` (still opt-in OFF), `LLAMA_HC_MIX_BF16` and the lossy opt-ins remain governed by their own switches.  The `-lv 4` `resolve_act_type:` line names the resolved type and the stand-down; `scripts/numeric-defaults.tsv` row `r675-act-type-bf16` records the measured prefill point. |
| `LLAMA_TP_FFN_EVEN` | **off** | **opt-in** (`=1`) | The even FFN / shared-expert `-sm tensor` split: with no `-ts` and a split-axis size divisible by the device count, the FFN granularity drops from `lcm(blck_size,128)` toward `lcm(blck_size,64)`, so an evenly-divisible FFN really splits evenly.  64 is MMB's floor.  **It is the reduction's grouping, so enabling it moves the text of every shape it reaches** — the measured point is below that point's own ubatch-reordering control but 2.8× the prefill-logit limit, hence opt-in.  Inert below 2 devices, with an uneven `-ts`, and where no even split at 64 exists.  Discoverable spelling: `-of tp-ffn-even` (§4.1).  Gate `scripts/gate-ffn-even-split.sh`. |
| `LLAMA_LOAD_STAGE_MB` | `4` | tuning | Size in MiB of each of the 4 pinned staging slots the non-mmap (`--load-mode none`) loader streams a tensor through.  Larger slots scale better on faster disks but cost 4× the pinned footprint; DIO reads keep their own buffer. |
| `LLAMA_KV_N_PAD_MIN` | `256` | tuning (**opt-in**) | Raises the n_kv padding floor, so a larger value keeps the per-device tensor-split graphs constant for longer. |
| `LLAMA_KV_N_PAD_PREFILL` | `8192` on a multi-device split, `0` on a single device | default-on; `0` disables | A coarser n_kv pad for **prompt ubatches only** (rounded up to a power of two), so consecutive prompt chunks share one graph shape instead of rebuilding the split state every ubatch.  Applies only once the decode-padded occupancy is past `_PREFILL_FROM`, so a model's small-context shortcuts still apply; the extra cells are masked exactly as before.  Default-on only when more than one device is in use (the coarse pad only adds masked attention work on one GPU).  Unified KV cache only.  With a windowed KV the pad sets the **mapped** extent only, not what spills. |
| `LLAMA_KV_N_PAD_PREFILL_FROM` | `4096` | tuning | The decode-padded occupancy (cells) above which `LLAMA_KV_N_PAD_PREFILL` starts to apply (compared with `GGML_PAD(used, LLAMA_KV_N_PAD_MIN)`). |
| `LLAMA_STATE_GET_MERGE_GAP` | `262144` (256 KiB) | tuning | In the state/prompt-cache save, consecutive deferred ranges of one tensor whose gaps are at most this many bytes are read as one span and scattered on the host; contiguous ranges are read straight into the output.  Under concurrent decoding a slot save was thousands of short synchronous reads, merged to one get per tensor.  The saved bytes are identical; `0` restores the per-range reads. |
| `LLAMA_STATE_ASYNC_MAX_MIB` | `256` | tuning | The state-copy staging cap in MiB, either direction.  States at or below the cap take the batched path in one band; states above it stream in bounded bands whose staged bytes per slot sum to `<=` the cap (since r523, block `0012`; `LLAMA_STATE_BANDED=0` restores the pre-r523 refusal to the per-tensor path above the cap).  The staging regions are retained by the context (one per simple device of a `-sm tensor` split, one on the output device's own pinned host type when the output is not a split), each rounded up to 16 MiB and only ever grown, so the actual pinned allocation is the cap plus that per-region rounding.  Saves and restores on one context must not run concurrently.  **Since r379 it is a TOTAL, not per device**: under a `-sm tensor` split the stage is one packed region per simple device and their sizes add up to the state by construction (`sum(needs) == the flush`), so the cap bounds the whole set and the staged footprint does not multiply by the device count; a plan that did not add up declines to the per-tensor path rather than over-pinning. |
| `LLAMA_STATE_PIPE_GROUPS` | `8` | tuning (`1` = off) | How many size-balanced groups the batched state copy is cut into, so the host memcpy overlaps another group's device copies (a group's stage range is only reused after its event).  A backend with no events (CPU) falls back to the single sync path, which is also what `1` selects.  Clamped to 8. |
| `LLAMA_STATE_COPY_THREADS` | `2` | tuning (`0` = kill-switch) | How the host side of the batched copy moves bytes: `0` = plain single-threaded `memcpy`; `1` = non-temporal (streaming) stores on one thread; `N` = the same stores split over `N` threads per copy group (since r523 the workers are a scoped pool reused across a flush's bands and groups, and strided 2-D slices are copied row-wise with the same streaming rule).  A plain store reads the destination line into cache first, which is the whole win where the checkpoint does not fit in LLC and about zero where it does.  States below 16 MiB and pieces below 64 KiB keep the plain copy; streaming stores are x86-only, so other targets gain only the threads. |
| `LLAMA_STATE_STAGE_MIB` | `64` | tuning (`0` = kill-switch) | Band size of the **device-state** copy (`llama_state_seq_*` with `ON_DEVICE`): on a tensor split the copy between two meta buffers bounces through the host, so each band of pieces is queued async and synchronised once per band instead of a pageable `malloc` plus two synchronous copies per piece.  A single piece larger than the band gets a band of its own and grows the context's pinned stage (it is never cut).  `0` restores the per-piece path. |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §4.*

### 4.1 `-of` / `--optional-features` — the discoverable spelling of an opt-in switch

`-of TAG[,TAG...]` turns on a delivery feature that is **OFF by default** and has no first-class option yet.
A tag is a *name*, not a second mechanism: it sets the switch the feature already reads, so the environment
variable keeps working on its own.  `-of list` prints the tags, an unknown tag is refused with the list, and
`LLAMA_ARG_OPTIONAL_FEATURES` is the arg's own env form.  Every tag **enables**; there is no "off" form.  If a
tag and its switch are given together, the tag wins.  The table lives in `common/common.cpp`
(`common_optional_features()`) and is the single place a tag exists.

| tag | switch | what |
|---|---|---|
| `tp-ffn-even` | `LLAMA_TP_FFN_EVEN=1` | the even FFN / shared-expert `-sm tensor` split (§4) |
| `ar-p2p` | `GGML_CUDA_AR_P2P=1` | 2-device not-fused P2P push all-reduce (§6); bit-identical, falls back to the host ring by itself.  Census: one `P2P push all-reduce (GGML_CUDA_AR_P2P=1)` WARN at init |
| `rdna35-single-token-fuse` | `GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS=1` | the qwen4exp weighted-down single-token MoE tail, RDNA3.5 only and shape-gated (§7.4).  **Not** decode/verify bit-identical (`GREEDY-PURITY.md` §25), so its oracle is that the greedy text MOVES against the default |
| `fa-kq-blocks-reuse` | `GGML_CUDA_FA_KQ_BLOCKS_REUSE=1` | build the packed FA KV-group bitmap once per graph and share it across the attention layers (§7.4); bit-identical.  Census: `GGML_CUDA_FA_KQ_BLOCKS_CENSUS=1` prints the packed line `reuse=on ... reused=N` and the derived line `FA_KQ_DERIVED_CENSUS ...` (r640) at teardown |

**A tag row is only for a switch that can be GRADED.**  The mechanism (the row sets the variable, nothing else) is
shared and gated by `scripts/gate-ffn-even-split.sh`; what a row still owes is a non-vacuity instrument, because a
bit-identical feature and its off arm read the same text by construction.  So a switch gets a row when it has a
census of its own (`ar-p2p`, `fa-kq-blocks-reuse`) or a documented numeric move it cannot hide
(`rdna35-single-token-fuse`), and **not** when it is silent and exact.  The default-off switches that are
deliberately NOT tags, and why:

| switch | why it is not a tag |
|---|---|
| `GGML_CUDA_AR_P2P_LARGE` | silent and bit-identical, and its arm is the copy-engine TWO-PHASE form (`GGML_CUDA_AR_CE_SINGLE=0`), which no arm on this repo's boxes reached — a tag nothing can certify is worse than no tag.  It stays a documented opt-in (§6) |
| `GGML_CUDA_AR_CE_PEER` | the same: measured to buy nothing, silent, and CE-only |
| `MOE_EXPERT_CACHE_UNIFIED`, `MOE_EXPERT_SEED`, `MOE_HOST_POOL_SIZING` | a **value** switch (an arena policy / a seed policy / a sizing policy), not an on/off feature: a tag would pin one value and hide the others.  Tuning rows |
| `GGML_CUDA_MIN_FREE_MIB`, `GGML_CUDA_POOL_CACHE_MB`, `GGML_CUDA_AR_CE_SCRATCH_MIB`, `LLAMA_KV_N_PAD_MIN`, `GGML_CUDA_FA_STAGE_CHUNK`, `GGML_CUDA_FA_STAGE_PREALLOC`, `LLAMA_KV_SPILL_RAM_PCT`, `LLAMA_MTP_INGEST_TAIL` | a tuning **budget/geometry** whose default is already the useful value; the documented row is the right place |
| `GGML_CUDA_GRAPH_OPT`, `GGML_CUDA_DEVICE_INPUT`, `LLAMA_QSA_PREFILL_POOL` | an experimental/A-B arm rather than a shipped feature: each is graded by its own gate (`gate-graph-opt-streams.sh`) or prefill-logit point, and "off because it is not a product" is not a discovery problem |
| every `GGML_CUDA_DISABLE_*`, `LLAMA_*=0` stand-down, `FEATURE=0` kill switch | a kill switch is never a tag (§7.3): there is nothing to enable |

A tag is only for a feature that is **off by default**; a kill-switch (a `GGML_CUDA_DISABLE_*`, a `LLAMA_*=0`
stand-down, a `FEATURE=0` for a default-on fold) is never a tag, and neither is a tuning value whose default is
already the useful one.

---

## 5. CPU MoE offload threading

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CPU_MOE_OFFLOAD_THREADS` | derived | tuning | Overrides the thread cap for `-ncmoe` offloaded-MoE decode.  The cap only covers that case. |
| `GGML_CPU_GATHER_THREADS` | derived = `min(4, max(1, hw/2))` (Windows only) | tuning | Caps the thread count for Windows pure-gather CPU splits (`GET_ROWS` / empty ops only, > 16 MiB) independently of `GGML_CPU_MOE_OFFLOAD_THREADS` (prevents all-core barrier preemption convoys on Windows/hybrid CPUs); `0` disables the cap.  Compiled out on non-Windows (`#ifdef _WIN32`). |

Thread sizing is **not** a variable and is not optional: size `-t` (or `--cpu-mask` with `-t` inside it) to
leave the GPU IRQ cores free (`AGENTS.md`).

---

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §5.*

---

## 6. Multi-GPU comms

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_ALLREDUCE` | `auto` on Linux/HIP; `hybrid` on CUDA | tuning | `auto`: the **internal pipeline** for decode/verify-sized tensors, plus a large-tensor arm chosen once at the first large all-reduce (RCCL's ring when the model offloads experts to host memory, otherwise the **copy-engine** arm).  Peer access is **never enabled** by this chain — a device with it enabled charges the host submission path on a replaying decode (`TODO` #109).  `hybrid` keeps RCCL with P2P for both arms; `ce` pins the copy-engine half with no RCCL; `q8ce` is the **same chain with a lossy 8-bit wire** (an algorithm of its own, never entered by name only — it passes the prefill-logit gate but is an approximation, and decode is untouched); on a mixed-architecture `-sm tensor` split `q8ce` selects the same wire on the `multi-ar` module (ABI 3), while `mixedce` without the module downgrades to bf16 with a WARN; `internal`; `nccl`; `none`/`meta` (the butterfly).  **`auto` is an accepted value and means the unset default** (before r272 the literal string fell through to the butterfly).  `nccl` is **not bit-identical** under `-sm tensor`, so a smoke comparison only. |
| `GGML_CUDA_AR_CE_PEER` | off | **opt-in** | Let the copy-engine all-reduce `cudaDeviceEnablePeerAccess` on every device pair.  Measured to buy nothing and to cost the host submission path — only for a topology where a direct peer copy is genuinely cheaper. |
| `GGML_CUDA_AR_CE_SCRATCH_MIB` | `0` = unlimited | **opt-in tuning** | Budget for the copy-engine scratch (three per-rank staging buffers of `n_rank * ceil(ne/n_rank) * 2 B`).  Above it, CE returns `false` **before** any collective phase and the dispatcher falls back to the internal pipeline; the fallback is sticky after the first failed grow. |
| `GGML_CUDA_P2P` | off | tuning | Enables peer access.  VMM allocations need explicit `cuMemSetAccess` for P2P. |
| `GGML_CUDA_AR_SMALL_BYTES` | `65536` | tuning | The small-message threshold in bytes for the knob above. |
| `GGML_CUDA_AR_P2P` | off | **opt-in** (`-of ar-p2p`) | 2-device, not-fused P2P push all-reduce: each device writes its wire data into the peer's fine-grained VRAM and its arrival token into the peer's uncached device VRAM, then polls/reads locally, replacing the host ring and three all-thread `__threadfence_system()` calls.  The arrival allocation is uncached (`hipDeviceMallocUncached`) so partial-P2PDMA topologies (P2P write-only, issue #621) do not stealth-fail the arrival read as 0.  Falls back to the host ring if peer access or either allocation fails, or there are not exactly 2 devices.  Bit-identical. |
| `GGML_CUDA_AR_P2P_LARGE` | off | **opt-in** | 2-device copy-engine path: each device pulls the peer's contribution straight into `dev_tmp` (one PCIe crossing) instead of bouncing both halves through pinned host memory (two).  Same add kernel on the same bytes, so bit-identical.  Unset/`0` keeps the host-bounce path. |
| `GGML_CUDA_AR_LARGE_BLOCKS` | `0` = auto | tuning | Block count for the host-staged large-tensor all-reduce kernel (block `0002`; `GGML_CUDA_AR_LARGE_KERNEL`, `DIAGNOSTIC.md` §6): `0` picks `8` blocks for a wire chunk `<= 6 MiB` and `16` above, a positive value overrides it and is clamped to `64` (the arrival-ring width). |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §6.*

---

## 7. Fusion A/B switches

### 7.1 `GGML_CUDA_FUSE_*` — presence of the variable with a value, `0` disables

*Everything in this section is a kill-switch, A/B arm or diagnostic — catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §7.1.*

### 7.2 `GGML_CUDA_DISABLE_*` — value-gated (`=1` disables, `0` keeps it on)

*Everything in this section is a kill-switch, A/B arm or diagnostic — catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §7.2.*

### 7.3 `GGML_CUDA_DISABLE_*` — **presence-only** (any value, including `0`, disables)

*Everything in this section is a kill-switch, A/B arm or diagnostic — catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §7.3.*

### 7.4 Other kernel tuning

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMQ_J_MAX` | tuning | tuning | MMQ `J` tile width cap. |
| `GGML_Q6_COMPACT_J` | tuning | tuning | Q6 compact-`J` variant. |
| `GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS` | off | **opt-in** (`-of rdna35-single-token-fuse`), RDNA3.5 only | The qwen4exp weighted-down single-token chain. |
| `GGML_CUDA_SPLICE_GATHER`, `GGML_CUDA_SCALE_UNARY`, `GGML_CUDA_HC_MIX_BAND`, `GGML_CUDA_HC_MIX_PREQ`, `GGML_CUDA_DISABLE_HC_COMB`, `GGML_CUDA_DISABLE_HC_MIX`, `LLAMA_FUSED_HC_MIX`, `LLAMA_FUSED_HC_COMBINE`, `LLAMA_FUSED_DSV4_HC_PRE`/`POST`, `LLAMA_HC_MIX_BF16`, `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100`/`GFX1201`, `LLAMA_INDEXER_NOBLOCK`, `LLAMA_INDEXER_NOGROUP` | off / default-on | tuning | Model-specific fused chains; A/B only.  Since r566 the `LLAMA_FUSED_DSV4_HC_PRE`/`_POST` ops are bit-identical to the unfused chain on every reaching class/split and are HARD arms in `scripts/gate-hc-fusions.sh`; the historical `DSV4_HC_POST` split-mode-dependent default (fused op whenever a Meta/tensor-split device is in play, plain chain otherwise) is kept and is now text-identical either way.  The qwen4exp `LLAMA_FUSED_HC_MIX` / `_HC_COMBINE` are two **independent** arms and each must reproduce its own chain **with the two DSV4 switches pinned OFF** — that is the oracle `scripts/gate-hc-fusions.sh` checks.  The Q8_0-up and Q6_K-up fused mixers are bit-identical to the unfused chain since r567/r564 (so `mix_op` is a HARD arm on those classes); the BF16-hc mixer remains the rounding-level numeric arm the gate anchors per class and split state.  The three CUDA-side `GGML_CUDA_DISABLE_HC_*` knobs disable matchers over the unfused chain, so on a default qwen4exp build they are inert. |
| `GGML_CUDA_FA_KQ_BLOCKS_REUSE` | **off** = opt-in `=1` | **opt-in** (`-of fa-kq-blocks-reuse`) | The packed FA KV-group bitmap is built ONCE per graph evaluation and shared by its attention layers (the first layer builds it into a context-owned 64 KiB buffer, later layers reuse it when the mask tensor, its `data` pointer, the stream and the producer's whole argument list match).  **Bit-identical by construction.**  Off by default because it buys nothing here — its case is launch cost (Windows/WDDM), which this repo does not validate.  Reach: needs a multi-sequence ubatch or the RDNA4 band at depth.  **The key is the producer's ARGUMENTS, not a hash of its body: re-audit it whenever the band's tile/KV split moves.** |
| `GGML_CUDA_HC_NT_STORE` | **`0` (off)** | **opt-in**, tuning (`-of`-less) | `=1` makes the qwen4exp combine/norm kernel (`hc_combine_norm_f32`, block `0012`) write `out_res` / `out_xn` with non-temporal (streaming) stores and read `block_out` / `res` / `gamma` through 128-bit `float4` loads, instead of the plain scalar path.  **A cache policy, never a value: both arms are bit-identical** (one greedy hash, Qwen3.8-Flash-Next IQ3_S).  It is a *trade* — the two outputs are read again by the next kernels of the block — and on this repo's own box the trade is neutral (pp4096 +0.5 % at best over two runs a side, decode flat) while the contribution measured −4.8 % on the kernel's own time on Windows / 2 cards, which is a platform this repo does not validate.  Hence: accepted, default **off**, and no gate claims it.  The `float4` loads carry their own 16-byte alignment check (`block_out` / `res`), separate from the `vec4` predicate, which selects the reduction *grouping* and must not be tightened. |
| `GGML_CUDA_GRAPH_MAX_ENTRIES` | `256` | tuning | Hard cap on cached CUDA/HIP graph entries per backend context; the least-recently-used entry is evicted above it.  Positive integer; unset/0/negative keeps 256 (the graph retention and LRU policy are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §7.4). |
| `GGML_CUDA_GRAPH_OPT` | off | **opt-in**, diagnostic/experimental | The concurrent fork/join scheduler: a decode graph whose `attn_norm` forks 3 ways runs the branches on their own streams and joins before attention.  The stream-number layout is a contract — `0` compute, `1..4` copy streams, `5..7` the branch streams, `static_assert`ed and printed by a `-lv 4` census.  Gate `scripts/gate-graph-opt-streams.sh` (**needs `--fit off`**, or no concurrent event is created and it fails rather than passing vacuously).  Measured effect is inside noise. |
| `GGML_FORCE_NO_INTEGRATED` | off | tuning | Ignore integrated GPUs when picking devices. |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §7.4.*  The r701 RDNA4 dense Q4_0 VDR-4 family switch (`GGML_CUDA_Q4_0_VDR4=0` restores stock VDR-2) is a kill switch and is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §7.4 with its calibrated P1 family-switch row `r701-q4-0-vdr4-rdna4`.  The r719 verify-width QK rotate kill switch (`GGML_CUDA_QK_ROTATE_VERIFY=0` restores the pre-change VIEW-Q/deferral conditions) is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §7.4 with its exact row `r719-qk-rotate-verify`.

### 7.5 Numerics selectors

Not optimizations that can be turned off: they choose which of two numerically different implementations of
the same reduction runs.  Treat a change here as a **new reference**, not a tuning experiment.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_RMS_NORM_VEC` | **off** (value-gated: `=1` opts in) | numerics selector | Upstream #29720 replaced `rms_norm_f32`'s **strided scalar** reduction with a **float4** one.  Different partial sums ⇒ a different last bit ⇒ every layer moves by ~1 ulp, enough to move **MTP draft acceptance** by a payload-dependent amount.  The **strided reduction is the default**: it is the reference every recorded MTP/acceptance number, the adaptive-MTP controller's tuning and the decode-band norm fusions were built on — those fusions are documented bit-identical to `rms_norm_f32`, which only holds while both reduce the same way.  `=1` is an A/B and bisection arm, not a shipping configuration (`GREEDY-PURITY.md` §60). |

### 7.6 `--wmma-verify` / `GGML_CUDA_WMMA_MMVQ` — the verify band's WMMA iu8 matvec family — **opt-in, default OFF**

The delivery's one deliberate, opt-in escape from the decode/verify purity contract.  The family replaces the
K-split `mmvq` kernel for a dense, unfused `MUL_MAT` at N..8 columns and **always leaves 1 column on it**, so
while it is enabled a W=1 decode and a W=N verify of the same state take different kernels
(`GREEDY-PURITY.md` invariant 1, §91).  It is not bit-identical to the K-split kernel (same real number,
different accumulation order) and greedy text **does** move with it on; off — the default — nothing of it is
reached and the release's byte-identical contract holds, which is the arm every gate runs.  **Use it for a
fixed deep draft** (`n_max` 5..7); above 8 columns MMQ owns the width.  RDNA4 only; Q4_K, Q5_K, Q6_K, IQ4_XS
and Q8_0.  It cannot become default-on while width 1 keeps the K-split kernel: that is the purity break
(`archive/work/rdna4-wmma-verify/LOW-BAND-2026-11-18.md`).

| variable / option | default | class | what it does |
|---|---|---|---|
| `--wmma-verify off\|auto\|N` | `off` | opt-in | The **floor** in verified columns: the first verify width that takes the family (2..16; `1` is clamped to 2 because width 1 is decode and must keep the K-split kernel).  `auto` = the **per-type** floor measured on this box (5 for Q4_K and Q5_K, 8 for Q6_K, IQ4_XS and Q8_0, resolved in ggml), which is what an operator should use.  An explicit `N` is that floor for every type — the calibration knob. |
| `GGML_CUDA_WMMA_MMVQ` | unset = off | opt-in (**deprecated alias**) | The same floor, read from the environment, for a tool that does not go through `common`.  It **wins when set**, so `=0` disables a run that `--wmma-verify` enabled and `=auto` is `--wmma-verify auto` (the value is read by its first letter, so `atoi()` cannot turn it into `0`). |

### 7.7 The Q8_0 hyper-connection mixer (block 11) — **on**, one switch per piece

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_HC_UP_FUSE` | `1` | **tuning** | `0` restores the two launches (up band, then collapse+inject); `1`/`2`/`3` fuse them into `hc_mix_up_collapse_q8` with 4/2/1 sub-blocks of 256 threads (2 is a measured tie, 3 is for occupancy experiments).  Needs the band, the pre-quantized `v`, `hc == 4`, `blocks_up == 10` (`hc_lr == 320`) or `blocks_up == 8` (`hc_lr == 256`, since r432) and `nt <= 8`.  **Since r339 the sub-block count is only read when `GGML_CUDA_HC_UP_ROWS=0`.** |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §7.7.*

---

## 8. Flash attention / QSA (qwen4exp)

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_HIP_FA_BAND_WMMA`, `GGML_HIP_FA_BAND_WMMA_SPLIT`, `GGML_HIP_FA_BAND_WMMA_GQA_MAX` | unset | tuning | Band kernel selection.  `GGML_HIP_FA_BAND_WMMA=0` disables the band; `2`/`4` force `ncols1` (any other non-zero value means 4; the default is **4 for every K/V type**).  `..._SPLIT` = blocks per output tile: derived so the launch keeps ~16 warps in flight per SM (`P = max(nsm/2, ceil(nsm * blocks_per_sm / tiles))`, `tiles` counting **this device's slice** of a split, `blocks_per_sm = max(1, 16/nwarps)`), so a tensor split that cuts the K/V head count raises it.  It is numeric order — a change moves the text of every banded model — and it must not depend on `n_q` or the KV length, or decode and verify would split differently (`GREEDY-PURITY.md` §98).  `..._GQA_MAX` (default `12`) is the largest GQA ratio the band folds into its `ncols2 = 8` groups; `<= 8` keeps the old whole-group fold. |
| `GGML_CUDA_FA_WMMA_256` / `GGML_CUDA_FA_WMMA_MAX_HEAD` | unset | tuning | WMMA tile / head caps.  The RDNA4 cap is 576, which covers the head-512 Gemma 4 global layers; `GGML_CUDA_FA_WMMA_MAX_HEAD=256` is the A/B arm that shows the tile kernel is slower there. |
| `GGML_HIP_FA_GQA16_WMMA` | unset = `auto` | tuning / kill-switch | RDNA4 head-128 GQA-16 prefill WMMA (`ncols2 = 16`, `Q > 8`): `auto` takes the measured `q8_0-q8_0` prefill row, `1` forces `f16-f16`/`q4_0-q4_0`/`q8_0-q4_0` too, and `0` turns it off (switch documented in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §8).  Decode/verify is untouched. |
| `GGML_CUDA_PP_ATTN_RDNA3`, `GGML_CUDA_DEC_ATTN_RDNA3`, `GGML_CUDA_FUSE_DFLASH_CONV` | on (RDNA3_0) | kill-switch / tuning | RDNA3_0 GQA-16 head-128 q8_0 attention (prefill with 24-wave/three-tile staging since r704, bit-identical / decode-verify and short-read 1..48 tokens since r687) and the DFlash-2 conv one-launch fusion; switches documented in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §8.  `GGML_CUDA_FUSE_DFLASH_CONV=1` forces the conv on every device.  The attention kernel's `iq4_nl` K/V extension is **opt-in, default OFF** (`GGML_CUDA_ATTN_RDNA3_IQ4NL`, below). |
| `GGML_CUDA_ATTN_RDNA3_IQ4NL` | **`0` (off)** | **opt-in (lossy)**, RDNA3_0 only | `=1` lets the RDNA3_0 head-128 GQA-16 WMMA attention kernel (`fattn-prefill-rdna3.cu`, block `0016`) also serve `iq4_nl` K/V (K and V must be the same type; prefill `n_q >= 192`, decode/verify and short-read `n_q <= 48` with `K->ne[1] >= 64`), subject to the existing `GGML_CUDA_PP_ATTN_RDNA3` / `GGML_CUDA_DEC_ATTN_RDNA3` kill switches.  The `q8_0` arm is unchanged and default on.  **Off by default because it is a numeric arm, not a free win**: the iq4_nl loader uses an in-register `v_perm_b32` codebook lookup plus fp16 WMMA accumulation, and on gfx1100 Glimmer 1.5 30B UD-Q4_K_XL it moves logits past the delivery's fidelity limits -- prefill `--kv iq4_nl --ctx 2048 --chunks 8 --ub 1024` (off -> on) mean KLD **0.011273** / same-top-p **95.601 %** (base PPL 5.4199); decode `--ctx 512 --chunks 8 --ub 8` mean KLD **0.010155** / **94.608 %** (base PPL 7.6501) -- so greedy text can flip.  It is the documented high-speed opt-in ([`HIGH-SPEED.md`](HIGH-SPEED.md)); numeric register rows `r650-pp-attn-rdna3-iq4nl` / `r650-dec-attn-rdna3-iq4nl`.  Inert on any other arch.  Gate 84 `scripts/gate-rdna3-gqa16-attn.sh` checks default-off inertness, opt-in width purity/op matrix/text, and other-arch inertness. |
| `GGML_CUDA_PP_ATTN_MIN_Q` | `32` | tuning | Lowest query-token count at which the RDNA4 prefill attention kernels (block `0004`; default on, kill switch `GGML_CUDA_PP_ATTN=0` in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §8) take a head-256 / GQA-6 or (since r701) head-512 / GQA-8 q8_0 K/V `FLASH_ATTN_EXT`; clamped to at least 1. |
| `GGML_CUDA_PREFILL_CHUNK` | `6144` | tuning | Key-part size of those kernels: keys run in parts of this many tokens, one launch per part, each merging its normalized output into the destination by the per-row log-sum-exp; rounded down to a multiple of the kernel's 32-key tile (minimum 32). |
| `GGML_HIP_FA_BAND_H128_MIN_WORK` | `20000` | tuning | The constant of that work gate: cells × passes the band must save before its per-launch cost is paid back.  `0` withholds the gate. |
| `GGML_HIP_FA_BAND_H256_MIN_WORK` | `20000` | tuning | The constant of the 256-dim work gate.  `0` withholds the gate. |
| `GGML_CUDA_FA_KV_NATIVE` / `GGML_CUDA_FA_MASK_SKIP` | unset | tuning | Native-KV and mask-skip paths.  Since r701 the RDNA4 prefill reads the q8_0 cache natively for head > 256 (Gemma4 global head-512 layers; `ggml_cuda_fa_prefill_stages`, block `0004`, exact `0.000000 / 100.000 %`) while head <= 256 keeps the whole-prefix F16 staging arena; `GGML_CUDA_FA_KV_NATIVE=0` and `GGML_CUDA_FA_STAGE_MAX_MB=1` remain the forced-staged diagnostics. |
| `GGML_CUDA_FA_STAGE_MAX_MB` | unset | tuning | The **per-operand** cap on a FA staging request (`0` = unbounded).  A K/V view larger than the cap is not staged at all (the native read is used); it also caps the growth hint, so it is the knob that bounds the arena on a deep prefill.  It is per operand because the arena request covers both: `=256` on a K+V op caps each at 256 MiB and the arena at 512 MiB.  `=1` is the "never stage" arm.  **Since r360 it also sizes `--fit`'s reserve for the arena, and only when the K/V pair can actually be staged**: a pair the kernels read natively (the delivery default `-ctk q8_0 -ctv q8_0`, and any other pair `ggml_cuda_fattn_tile_type` resolves to the operand's own type) reserves nothing, so the flat 1024 MiB that every quantized K cache used to claim is gone (`MANIFESTS.md` gate 46, GitHub issue #367). |
| `GGML_CUDA_FA_STAGE_CHUNK` | off (`0`/unset) | **opt-in** | `<rows>` = the FA prefill staging becomes a **KV-chunked ring**: the prefill is launched one KV chunk at a time over ONE slot of `<rows>` F16 rows per operand instead of converting the whole prefix first, and the launcher merges the chunks with an online softmax.  The staging transient becomes O(chunk) and flat at any depth, so **use it when the prefix-sized transient is what hurts** (tight VRAM against `--fit`, or Windows/WDDM where the late arena step lands in shared memory).  Cost: ~1.5 % of prefill per chunk beyond the second, and the same shape applies to prefill-logit drift.  Rows are rounded to `lcm(nbatch_fa, FATTN_KQ_STRIDE)` and chunking only engages at ≥ 2 chunks.  **On a slab config (`-ncmoe` host experts) leave it off** — that arena already comes out of the wide-aux region and is released at the drop.  `GGML_CUDA_FA_STAGE_CHUNK_DEBUG=1` prints one `FA_CHUNK` decision line per op — the census a chunked arm needs, since a chunked arm that never engages reads as a flat no-op. |
| `GGML_CUDA_FA_STAGE_PREALLOC` | **`1`** | tuning (opt-in `2`) | Growth policy of the prefill staging arena: `0` = the plain 1.25× ladder, `1` = the default (a growth aims for at most 4× the request), `2` = **eager**, allocating the root-based hint in one go at the first request — the answer for Windows/WDDM, where a freed allocation stays committed and a late step lands in shared memory, at the cost of the full peak.  The growth is capped upwards by the F16 size of the K/V view roots and the hint is honoured only while the free cap allows it.  **It is a ceiling, not a target** (r156, issue #237).  `GGML_CUDA_SLAB_STATS=1` prints one growth line per allocation. |
| `GGML_CUDA_QSA3` | **on** (RDNA3_0/RDNA3_5/RDNA4) in the local r692 candidate | kill-switch / tuning | Packed-block QSA prefill attention (`fattn-qsa3.cu`, block `0012`): local candidate default ON for RDNA3_0 (gfx1100), alongside RDNA3_5 and RDNA4; `=0` disables it everywhere for A/B and bisect (a non-zero value is a no-op kept for older scripts).  Family-switch KLD record, near-tie text note, the 2-device residual and the r722 out-of-memory fallback to the VEC kernel (no switch) are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §8. |
| `LLAMA_QSA_KEYS_ONLY`, `LLAMA_QSA_PLE_HOSTGATHER`, `LLAMA_QSA_DENSE_SHORTCUT`, `LLAMA_QSA_SCORE_BOUNDS`, `LLAMA_QSA_SCORE_STRIP`, `LLAMA_QSA_SCORE_STRIP_MULTISTREAM`, `LLAMA_QSA_SCORE_WMMA`, `LLAMA_QSA_SCORE_WMMA_MB`, `GGML_CUDA_QSA_IDENTITY`, `GGML_CUDA_QSA_SLICES`, `GGML_CUDA_QSA_INDEXER_CACHE`, `GGML_CUDA_QSA_INDEXER_SCORE`, `GGML_QSA_DERIVED_BIAS`, `GGML_QSA_DERIVED_VIS`, `GGML_QSA_SCORE_MEM` | off / unset (except the default-ON kill switches noted in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §8) | tuning | QSA variants and indexer tuning.  `LLAMA_QSA_SCORE_STRIP_MULTISTREAM` (default **on**, `=0` kill switch) enables the QSA prefill query strip for multi-stream batches; full row in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §8.  `GGML_CUDA_QSA_INDEXER_SCORE` / `GGML_CUDA_QSA_INDEXER_CACHE` default ON and serve the whole decode/verify band (`n_tps <= 8`, one stream) since r543; their A/B arms remain `=0`.  (`GGML_CUDA_QSA_INDEXER_SCORE` has no `test-backend-ops` oracle: its reference is the per-op chain, and `gate-qwen4exp-quant-coherence.sh` requires the sparse arm's text to equal its chain arm byte for byte.)  The derived-row kernel's A/B switch is in `DIAGNOSTIC.md` §8 (`GGML_CUDA_QSA_SCORE_WARP`). |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §8.*

---

## 9. GDN / SSM (block 02)

*Everything in this section is a kill-switch, A/B arm or diagnostic — catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §9.*

---

## 10. MMB (block 0006)

The `mmb` campaign is part of the delivery: `GGML_CUDA_MMB` defaults to `1` and the rest are internal
tuning knobs for tile/shape selection and cache sizing.  The validated configuration is the default.

`GGML_CUDA_MMB`, `GGML_CUDA_MMB_BF16W`, `GGML_CUDA_MMB_CACHE`, `GGML_CUDA_MMB_CFG`,
`GGML_CUDA_MMB_DENSE`, `GGML_CUDA_MMB_DENSE_TYPES`, `GGML_CUDA_MMB_DOWN16`, `GGML_CUDA_MMB_F32SPLIT`,
`GGML_CUDA_MMB_F32SPLIT_MIN_K`, `GGML_CUDA_MMB_F32SPLIT_MIN_M`, `GGML_CUDA_MMB_GLU`,
`GGML_CUDA_MMB_FP4_PERM`, `GGML_CUDA_MMB_NVFP4`, `GGML_CUDA_MMB_GLU_THRESH`, `GGML_CUDA_MMB_HC16`, `GGML_CUDA_MMB_HC16_SKIP_FILL`, `GGML_CUDA_MMB_IQ3XXS`,
`GGML_CUDA_MMB_MIN_T`,
`GGML_CUDA_MMB_RDNA3`, `GGML_CUDA_MMB_ROUTED`, `GGML_CUDA_MMB_ROUTED_THRESH`, `GGML_CUDA_MMB_SHADOW`,
`GGML_CUDA_MMB_SHADOW_MB`, `GGML_CUDA_MMB_TALL`, `GGML_CUDA_MMB_TALL_MIN_M`, `GGML_CUDA_MMB_TILE`,
`GGML_CUDA_MMB_TINY_M`, `GGML_CUDA_MMB_TINY_TT`, `GGML_CUDA_MMB_TYPES`, `GGML_CUDA_MMB_LOG`,
`GGML_CUDA_MMB_MARK_LOG`, `LLAMA_MMB_CVT_LOG`, `LLAMA_MMB_F32SPLIT`, `LLAMA_HC_BLK16`,
`LLAMA_HC_GATEMIX`, `LLAMA_HC_RES16`.

On RDNA3/RDNA3_5 the routed MMB path (`GGML_CUDA_MMB_ROUTED`, default on both RDNA3_0 and RDNA3_5) serves only the exact
per-32 `Q8_1 x IQ4_NL/IQ4_XS` INT8-WMMA GEMM and fused `gate+up+SwiGLU` kernels (r558, A7), plus since r621
(r655 on RDNA3_0) the exact per-32 routed `MXFP4` path (`mmb_routed_exact_gemm_kernel` WTYPE 2: doubled-E2M1
LUT, per-32 E8M0 weight scales, `Q8_1 x MXFP4` INT8-WMMA); every other routed weight type stands down to stock
MMQ, and `GGML_CUDA_MMB_ROUTED=0` restores stock routed MMQ.  RDNA4 has no routed MMB path (the old opt-in BF16
routed kernels were removed at r604, TODO #474).  The RDNA3/RDNA3_5 routed descriptor thresholds
`GGML_CUDA_MMB_ROUTED_THRESH` / `GGML_CUDA_MMB_GLU_THRESH` default to `64`; `GGML_CUDA_MMB_LOG=1` prints
`MMB_ROUTED_EXACT_CENSUS` for the exact path.  The dense k-quant exact path and the fused FFN activation/Q8_1
cache are in §10.10.

The per-arch policy (defaults, weight-type sets, the dense flag) is resolved **per device** from the cc of the
device the kernel runs on, and every accessor is per device — that is what makes a mixed-arch box behave (MMB
stays off on the RDNA2 device).  There is no knob: on a single-arch box the two spellings are the same cc
(`GREEDY-PURITY.md` §56).  `GGML_CUDA_MMB_CFG=1` prints one `MMB_CFG device=<n> …` line per device at WARN
level, which is how a mixed box's rows are read off.

### 10.1 `GGML_CUDA_MMF32` — the F32 skinny prefill GEMM

Serves the F32 prefill GEMMs `mmb` cannot (non-quantized weights, more than 16 token columns, `m <= 256`: the
GDN `ssm_alpha`/`ssm_beta` projections and the MoE routers).  Taking them out of rocBLAS/hipBLASLt is what
makes those models' prefill logits reproducible across fresh processes (`GREEDY-PURITY.md` §47).  Scope: F32
weights only, `m <= 256`, `17 <= n <= 65536`, `256 <= k <= 8192`, `ldc == m`; every other mul_mat keeps the
rocBLAS call.

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.1.*

### 10.2 The BF16 dense GEMMs while hipBLASLt is **off**

The `GGML_CUDA_MMB_BF16_*` variables below are gated on the user's hipBLASLt pin (the BF16 dense GEMMs take MMB
only while `ROCBLAS_USE_HIPBLASLT=0` on RDNA4); `GGML_CUDA_MMB_DENSE` is the generic dense-tile opt-in on every
arch and is not pin-gated.  From r568 the pinned RDNA4 BF16 dense path is **exact-order FP32-FMA GSU1 + GSU3**
(`INVARIANTS.md` r568) and is bit-identical to the pinned rocBLAS chain (0.000000 / 99.992 % against the pinned
stock base, candidate `.kld` byte-identical; the 99.992 % is the base-file uint16 top-tie artifact).
`GGML_CUDA_MMB_BF16_DENSE=0` restores stock rocBLAS; the old divergent WMMA/tiny arm is the diagnostic A/B switch
`GGML_CUDA_MMB_BF16_LEGACY=1` (catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.2).  A one-line `warn:` hint on
**stderr** at model load tells an operator when the pinned exact default is active on RDNA4 with substantial BF16
dense weights, naming the `GGML_CUDA_MMB_BF16_LEGACY=1` option, its measured speed benefit and its KLD cost; it is
visible in `llama-cli`/`llama-perplexity`/`llama-server` without `-lv` and is silent when a switch above already
chose an arm or on gfx11 (`DIAGNOSTIC.md` §10.2).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_DENSE` | **`0` (off)** on every arch | **opt-in** (force on/off) | The generic BF16 dequantizing dense tile (`mmb_dense_flag()`).  Off by default on every arch since r556 (A8): on RDNA3_0/RDNA3_5 it used to serve every quantized dense type and failed the prefill-logit limits on the 27B Q5_0 GDN point on both gfx1100 and gfx1151 (**0.015982 / 96.848 %** vs `MMB=0`).  Since r557 the gfx11 default is the exact per-32 `Q8_1 x INT8-WMMA` path for `Q5_0`/`Q8_0`/`IQ4_NL`/`IQ3_S` (other types stock MMQ), which reads **-0.000005 / 100.000 %** vs `MMB=0` and beats the old BF16 tile on both boxes.  On gfx11 `=1` (or `GGML_CUDA_MMB_DENSE_TYPES=<csv>` selecting the type) declines the exact path for that type and restores the pre-S10 BF16 tile (**0.015982 / 96.848 %** on the Q5_0 point); `=0` forces it off; on RDNA4 the dense set is `Q4_1` plus NVFP4 (default ON since r672 via `GGML_CUDA_MMB_NVFP4`, see `DIAGNOSTIC.md` §10.3) and the exact paths are unaffected. |
| `GGML_CUDA_MMB_BF16_MIN_T` | **33** | tuning | The lowest `n_tokens` that may take the BF16 dense tile; clamped up to 33, because below that the decode/verify band must stay on MMVF. |
| `GGML_CUDA_MMB_SMALL_GRID` | **64** | tuning | The workgroup count a tile must reach to be taken; `<= 0` behaves as off. |

*The kill-switches, A/B arms and diagnostics for §10.1/§10.2 are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.2.*

### 10.3 `GGML_CUDA_MMB_FP8` — RDNA4 FP8 E4M3 dense prefill (opt-in, lossy)

**Off by default, RDNA4 (`gfx1200`/`gfx1201`) only, and LOSSY.**  Routes quantized dense prefill GEMMs
(`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`; `K` aligned to the block layout, `256` for the
superblock types and `64` for `Q8_0`/`IQ4_NL`, `M >= 128`) and fused dense `gate+up+SwiGLU` through RDNA4
native 16×16×16 FP8 E4M3 WMMA, with per-row static weight scaling (`448 / amax`) and single-pass per-token
dynamic activation quantization.  Like `GGML_CUDA_ALLREDUCE=q8ce`, this is a deliberate lossy
approximation and is therefore **never enabled by default**: it exceeds the delivery's `0.005` mean-KLD /
`98.0 %` same-top-p prefill-logit limit, and by a margin that depends on the model — mean KLD `0.0084`–`0.0103`
/ same-top-p `92.4`–`93.8 %` on `Qwen3.8-27B` (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, and the mixed UD files those
rows are), `0.0066` / `94.6 %` on a `phi-4 IQ4_XS`, `0.0185` / `92.0 %` on a 4B `Q8_0`, and `0.047`–`0.049` / ~`88 %` on a MoE (`Qwen4-35B-A3B`,
where only attention and the shared expert are covered).  Decode is untouched.  CDNA4 uses different FP8 WMMA intrinsics and is not targeted; on `gfx1100`, `gfx1150`/`gfx1151`
and other non-RDNA4 architectures the switch is inert and refused on the host.  `GGML_CUDA_MMB=0` disables
this path as well.  Its gate is a **cost-record** gate, not a purity gate:
`scripts/gate-mmb-fp8.sh` (see `DIAGNOSTIC.md` §10.4).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_FP8` | **`0` (off)** | **opt-in (lossy)** | `=1` enables the RDNA4 FP8 E4M3 WMMA dense prefill path and the fused dense `gate+up+SwiGLU` lane for `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS` and `IQ4_NL` weights.  Unset/`0` leaves the default path, the census and the greedy text bit-identical.  The prefill gain is still a property of the FILE as well as the kernel, because a mixed quant can carry types the arm does not serve: `Q2_K`, `Q3_K`, `IQ2_*`/`IQ3_*`, `MXFP4`/`NVFP4`, `BF16`/`F32` layers are declined, and the `MMB_FP8_CENSUS` line's `type=<names>` bucket is what names them.  Since the coverage reached `Q5_K`/`IQ4_XS`/`IQ4_NL`, a dynamic quant's *quantized* layers mostly route. |
| `GGML_CUDA_MMB_FP8_GLU` | **`1` (on when `MMB_FP8=1`)** | tuning / kill-switch | The fused dense `gate+up+SwiGLU` FP8 WMMA tile, chain-equivalent to the unfused FP8 pair (measured `mean KLD -0.000000` / `same top p 100.000 %`).  `=0` keeps the standalone dense FP8 GEMMs and disables only the fused lane. |
| `GGML_CUDA_MMB_FP8_MIN_T` | **`128`** | tuning | Minimum token rows `T` admitted to the FP8 path.  Below it the prompt stays completely inert (no launch, no census line), which is what keeps the whole decode/verify band on the pre-existing kernels. |

*The kill-switch order, `GGML_CUDA_MMB_LOG=1` census, and cost-record gate (`scripts/gate-mmb-fp8.sh`) are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.4.*

### 10.4 `GGML_CUDA_MMB_I8` — RDNA4 FWHT-256 / signed int8 dense prefill (opt-in, lossy)

**Off by default, RDNA4 (`gfx1200`/`gfx1201`) only, and LOSSY.**  A second, *better-quality* lossy arm beside
§10.3, not a replacement for it: it rotates BOTH operands along `K` with an orthogonal in-register wave32
256-point Walsh-Hadamard transform, quantizes to `1x256` symmetric signed `int8` and runs RDNA4's
`v_wmma_i32_16x16x16_iu8` (`317.7` TOPS on `gfx1201`, against the FP8 WMMA's `262.6` TFLOPS), with the same
admission shape as §10.3 (`K >= 256` and `K % 256 == 0`, `M >= 128`, `T >= 128`).  It serves all six block
layouts a k-quant prefill meets (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`), where §10.3 leaves
the `Q5_K`/`IQ4_*` layers of a dynamic quant to the default kernels.  Decode and the verify band are
untouched (`T < 128` never launches).

**It cannot be a default either, and the 8-bit activation quantization is why.**  Measured at ctx 512 / 10
chunks / `-ub 2048`, 1 device, `ROCBLAS_USE_HIPBLASLT=0` pinned, against the *same* exact base: mean KLD
**`0.000833` / `0.000915` / `0.002775`** and same-top-p **`97.569` / `98.000` / `97.804 %`** on `Qwen3.8-27B`
`Q8_0` / `Q6_K` / `UD-Q4_K_M` — against §10.3's `0.007219` / `0.007471` / `0.008889` and `94.471` /
`94.157` / `95.176 %` at the same point, i.e. **8.7x / 8.2x / 3.2x closer to exact** and still short of the
`98.0 %` floor at two of three points (the `Q6_K` point lands exactly ON it).  Raising the rescale
granularity does not buy the margin: with per-32 exact-integer rescaling - the weight error removed
entirely - the contributor's own arm still read `98.00 %` on `Q8_0`, so the residual is the activation
side.  The two further layouts measurable here read `UD-Q5_K_M` `0.001692 / 97.922 %` and `IQ4_NL`
`0.000821 / 98.627 %`: one layout clearing the floor is not a licence to widen the arm, `IQ4_XS` is
**UNKNOWN** here (no model file, recorded as unknown and never as zero).

**On a MoE the trade is much worse, in both currencies, and the census says why.**  A routed-expert model's
`MUL_MAT_ID` is not a dense GEMM, so the arm serves only the attention projections, the shared expert and the
per-layer embeddings: on `Qwen4-35B-A3B` `Q8_0` at 3 devices `-sm tensor` that is 566-574 dense GEMMs plus 78
fused GLU pairs **per rank**, with `fallback=60(shape=m_lt_128)`.  Measured on that model: `pp2048` 4862.84 ->
**5011.79** (`+3.1 %`, library default) or 4402.90 -> **4921.04** (`+11.8 %`, `ROCBLAS_USE_HIPBLASLT=0`
pinned), so the speed side is a third to a fifth of the dense 27B gain -- and the cost side is **30x worse**:
mean KLD **`0.030049` / same-top-p `93.098 %`** against the E4M3 arm's `0.051605` / `88.745 %` at the same
point (ctx 512 / 10 chunks / `-ub 2048`).  Both arms are far outside the limit there.  A router's top-k is a
near-tie by construction, so a small logit perturbation flips an expert rather than nudging a token, which is
why a MoE amplifies what a dense model absorbs -- the same reason §10.3 records `0.047`-`0.049` / ~`88 %` on
this model.  **Do not read the dense 27B rows as a MoE expectation.**  Speed at `pp2048`, 1 device: **`+29.0 %` / `+74.3 %` / `+33.2 %`** over the default, which is
`-4.3 %` / `+9.0 %` / `-1.5 %` against §10.3 - faster on `Q6_K`, a hair slower on the other two.  Its gate
is a **cost-record** gate, `scripts/gate-mmb-i8.sh` (`DIAGNOSTIC.md` §10.5); the default path is byte-identical
to a build without the arm (same logit file sha256, `mean KLD -0.000000`).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_I8` | **`0` (off)** | **opt-in (lossy)** | `=1` enables the FWHT-256 / `1x256` signed-int8 WMMA dense prefill path and its fused dense `gate+up+SwiGLU` lane for the six quantized dense layouts.  Unset/`0` leaves the default path, the census, every fusion decision and the greedy text bit-identical.  The gain is a property of the FILE as well as the kernel, and this arm's coverage is wider than §10.3's, so on a dynamic quant it routes layers §10.3 declines: the `MMB_I8_CENSUS` line's per-type counts are what say so. |
| `GGML_CUDA_MMB_I8_GLU` | **`1` (on when `MMB_I8=1`)** | tuning / kill-switch | The fused dense `gate+up+SwiGLU` int8 WMMA tile, chain-equivalent to the unfused pair (measured `mean KLD 0.000000` / `same top p 100.000 %`).  `=0` keeps the standalone dense int8 GEMMs and disables only the fused lane (the census then reads `glu=0 glu_pairs=0` with `dense` doubled). |
| `GGML_CUDA_MMB_I8_MIN_T` | **`128`** | tuning | Minimum token rows `T` admitted to the arm.  Below it the prompt stays completely inert (no launch, no census line), which keeps the whole decode/verify band on the pre-existing kernels.  **Tuning note (r593, discussion #600):** the default 128 is below the measured break-even at small ubatches: on one gfx1201 (`pp2048`) I8 reads `-34.5 %` (`Q8_0`, `-ub 256`), `-14.7 %` (`Q8_0`, `-ub 512`) and `-23.1 %` (`UD-Q4_K_XL`, `-ub 256`) against the exact default, and only becomes a win from `-ub 1024`; prefer `GGML_CUDA_MMB_I8_MIN_T=1024` (or FP8) when using I8 at small ubatches.  See `benchmarks/2026-12-22-high-speed-ubatch.md`. |

*The kill-switch order, the `GGML_CUDA_MMB_LOG=1` census, and the cost-record gate (`scripts/gate-mmb-i8.sh`)
are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.5.*

### 10.5 `GGML_CUDA_MMB_Q80_I8` — RDNA4 + RDNA3/3.5 exact per-32 Q8_1 x Q8_0 INT8-WMMA dense prefill (default ON, exact)

**On by default on RDNA4 (`gfx1200`/`gfx1201`) and since r557 on RDNA3/RDNA3.5 (`gfx1100`/`gfx1151`), exact arithmetic.**  Routes `Q8_0` dense prefill GEMMs and the
fused dense `gate+up+SwiGLU` lane through `v_wmma_i32_16x16x16_iu8` reading the native 68-byte `block_q8_0`
pairs directly (zero rotation, zero weight-staging buffer), with MMQ's exact Q8_1 per-32 activation
quantization cached per graph and the exact per-32 scale application.  It replaces stock MMQ on the same
shapes: the only difference is the FP32 split-K reduction order, so the prefill-logit gate reads mean KLD
`0.000000` / same-top-p `100.000 %` on the canonical 27B `Q8_0` point and one greedy hash spans the default,
the kill switch and the master-off arm.  Decode and the verify band are untouched (`T < 128` never
launches).  Admission: `Q8_0` dense weights, `K >= 64` and `K % 64 == 0`, `M >= 128`,
`T >= GGML_CUDA_MMB_Q80_I8_MIN_T` (128), contiguous, non-compute weight buffer, 4-byte-aligned data; RDNA4 and
RDNA3/RDNA3.5 (gfx11 uses the 16-byte WMMA fragment; the exact path yields to the explicit generic BF16 opt-in
`GGML_CUDA_MMB_DENSE=1` on gfx11).  Subordinate to `GGML_CUDA_MMB=0` and to the opt-in
`GGML_CUDA_MMB_I8=1` / `GGML_CUDA_MMB_FP8=1` arms.  Measured on this box (`Qwen3.8-27B Q8_0`,
`ROCBLAS_USE_HIPBLASLT=0`): pp2048/pp4096 `+7.7..+9.5 %` on 1-3 devices (`-sm tensor`), pp128/pp256
`+28 %`/`+13 %`, decode flat.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_Q80_I8` | **`1` (on)** | kill-switch (default-on) | `=0` disables the exact Q8_0 dense path and restores stock MMQ; the census and every other decision stay unchanged. |
| `GGML_CUDA_MMB_Q80_I8_GLU` | **`1`** | kill-switch / tuning | `=0` keeps the standalone dense Q8_0 GEMMs and disables only the fused dense `gate+up+SwiGLU` lane (the census then reads `glu=0 glu_pairs=0` with `dense` doubled). |
| `GGML_CUDA_MMB_Q80_I8_MIN_T` | **`128`** | tuning | Minimum token rows `T` admitted to the arm.  Below it the prompt stays completely inert (no launch, no census line), which keeps the whole decode/verify band on the pre-existing kernels. |

*The kill-switch order, the `GGML_CUDA_MMB_LOG=1` census, and the op/gate coverage are in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.6.*

### 10.6 `GGML_CUDA_MMB_IQ4NL_I8` — RDNA4 + RDNA3/3.5 exact per-32 Q8_1 x IQ4_NL INT8-WMMA dense prefill (default ON, exact)

**On by default on RDNA4 (`gfx1200`/`gfx1201`) and since r557 on RDNA3/RDNA3.5 (`gfx1100`/`gfx1151`), exact arithmetic.**  Routes `IQ4_NL` dense prefill GEMMs and the
fused dense `gate+up+SwiGLU` lane through `v_wmma_i32_16x16x16_iu8`: the native 18-byte `block_iq4_nl`
(`d` + 16 packed nibbles) is read directly, its 16-entry `kvalues_iq4nl` codebook unpacked through 3x
`v_perm_b32` into signed int8, and the activations quantized with the same exact per-32 `Q8_1` rule/cache as
§10.5.  It replaces stock MMQ on the same shapes (the only difference is the FP32 split-K reduction order) and
intercepts ahead of the RDNA4 `mmb_tall_shape` 7-bit BF16 path, which a ~15 GiB all-IQ4_NL 27B requant took for
its GDN `ssm_alpha`/`ssm_beta` projections (M=48 K=5120 T>=2048: mean KLD 0.016157 / max KLD 19.05 against
stock MMQ).  Measured here on this box (`Qwen3.8-27B-IQ4_NL`, ctx 512 / chunks 10 / `-ub 512`): prefill-logit
**mean KLD 0.000000 / same-top-p 100.000 %** against the kill-switch stock MMQ, fused-vs-unfused chain
**0.000001 / 100.000 %**, one greedy hash across default / `_IQ4NL_I8=0` / `_GLU=0` / `MMB=0`; `llama-bench`
pp512/pp2048/pp4096 **+4.5 %** on the standard file (the contributor's all-IQ4_NL requant measured
+9.7..11.2 %).  Admission: `IQ4_NL` dense weights, `M >= 16`, `K >= 64` and `K % 64 == 0`,
`T >= GGML_CUDA_MMB_IQ4NL_I8_MIN_T` (128), contiguous, non-compute weight buffer, 4-byte-aligned data; RDNA4 and
RDNA3/RDNA3.5 (gfx11 uses the 16-byte WMMA fragment; the exact path yields to the explicit generic BF16 opt-in
`GGML_CUDA_MMB_DENSE=1` on gfx11).  Subordinate to `GGML_CUDA_MMB=0` and to the opt-in
`GGML_CUDA_MMB_I8=1` / `GGML_CUDA_MMB_FP8=1` arms.  The `M >= 16` floor matches the tall tile's
`tall_min_m`, so a `M=4` HC-inject shape stays on its pre-existing path.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_IQ4NL_I8` | **`1` (on)** | kill-switch (default-on) | `=0` disables the exact IQ4_NL dense path and restores stock MMQ; the census and every other decision stay unchanged. |
| `GGML_CUDA_MMB_IQ4NL_I8_GLU` | **`1`** | kill-switch / tuning | `=0` keeps the standalone dense IQ4_NL GEMMs and disables only the fused dense `gate+up+SwiGLU` lane (the census then reads `glu=0 glu_pairs=0` with `dense` doubled). |
| `GGML_CUDA_MMB_IQ4NL_I8_MIN_T` | **`128`** | tuning | Minimum token rows `T` admitted to the arm.  Below it the prompt stays completely inert (no launch, no census line), which keeps the whole decode/verify band on the pre-existing kernels. |

*The kill-switch order, the `GGML_CUDA_MMB_LOG=1` census, and the op/gate coverage are in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.7.*

### 10.7 `GGML_CUDA_MMB_Q50_I8` — RDNA4 + RDNA3/3.5 exact per-32 Q8_1 x Q5_0 INT8-WMMA dense prefill (default ON, exact)

**On by default on RDNA4 (`gfx1200`/`gfx1201`) and since r557 on RDNA3/RDNA3.5 (`gfx1100`/`gfx1151`), exact arithmetic.**  Routes `Q5_0` dense prefill GEMMs and the
fused dense `gate+up+SwiGLU` lane through `v_wmma_i32_16x16x16_iu8`: two native 22-byte `block_q5_0` blocks
(44 B = 11 `uint32_t`, 4B-aligned for `K % 64 == 0`) are read directly, the exact signed 5-bit integers
(`[-16, +15]`, with the `qh` high bits) unpacked in registers, and the activations quantized with the same exact
per-32 `Q8_1` rule/cache as §10.5.  It replaces the RDNA4 7-bit BF16 Q5_0 dense path, which on a 27B Q5_0 GDN
model at `-c 2048 --chunks 8 -ub 2048` read **mean KLD 0.016190 / same-top-p 97.654 %** against stock MMQ (the
prefill-logit limit is 0.005 / 98.0 %).  RDNA4 also removes `Q5_0` from the generic MMB weight-type/dense sets
with a `mmb_dense_type_ok()` RDNA4 guard, so every Q5_0 shape the exact path declines (including `M < 16`, a
raised `MIN_T`, the opt-in `MMB_I8`/`MMB_FP8` arms and `GGML_CUDA_MMB_Q50_I8=0`) goes to **stock MMQ**, never the
BF16 tile.  Admission: `Q5_0` dense weights, `M >= 16`, `K >= 64` and `K % 64 == 0`,
`T >= GGML_CUDA_MMB_Q50_I8_MIN_T` (128), contiguous, non-compute weight buffer, 4-byte-aligned data; RDNA4 and
RDNA3/RDNA3.5 (gfx11 uses the 16-byte WMMA fragment; the exact path yields to the explicit generic BF16 opt-in
`GGML_CUDA_MMB_DENSE=1` on gfx11).  Subordinate to `GGML_CUDA_MMB=0` and to the opt-in `GGML_CUDA_MMB_I8=1` /
`GGML_CUDA_MMB_FP8=1` arms.  **RDNA3/RDNA3_5 are exact since r557** (Option B): the gfx11 default is this exact
path (**-0.000005 / 100.000 %** vs `MMB=0` on the 27B Q5_0 point, census `gemms=496 dense_128=272 dense_64=96
glu_pairs=64`) and it beats both r556 default and the old BF16 tile on gfx1100 and gfx1151; the divergent BF16
tile remains opt-in only (`GGML_CUDA_MMB_DENSE=1` / `DENSE_TYPES`, **0.015982 / 96.848 %** recorded cost).  Record:
`archive/work/rdna3-mmb-exact-dense/`, `archive/work/rdna3-mmb-bf16-precision/`.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_Q50_I8` | **`1` (on)** | kill-switch (default-on) | `=0` disables the exact Q5_0 dense path; on RDNA4 Q5_0 then falls to stock MMQ (the BF16 tile is never engaged); the census and every other decision stay unchanged. |
| `GGML_CUDA_MMB_Q50_I8_GLU` | **`1`** | kill-switch / tuning | `=0` keeps the standalone dense Q5_0 GEMMs and disables only the fused dense `gate+up+SwiGLU` lane (the census then reads `glu=0 glu_pairs=0` with `dense` doubled). |
| `GGML_CUDA_MMB_Q50_I8_MIN_T` | **`128`** | tuning | Minimum token rows `T` admitted to the arm.  Below it the prompt stays completely inert (no launch, no census line), which keeps the whole decode/verify band on the pre-existing kernels. |

*The kill-switch order, the `GGML_CUDA_MMB_LOG=1` census, and the op/gate coverage are in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.8.*

### 10.8 `GGML_CUDA_MMB_IQ3S_I8` — RDNA4 + RDNA3/3.5 exact per-32 Q8_1 x IQ3_S INT8-WMMA dense prefill (default ON, exact)

**On by default on RDNA4 (`gfx1200`/`gfx1201`) and since r557 on RDNA3/RDNA3.5 (`gfx1100`/`gfx1151`), exact arithmetic.**  Routes `IQ3_S` dense prefill GEMMs and the
fused dense `gate+up+SwiGLU` lane through `v_wmma_i32_16x16x16_iu8`: a `block_iq3_s` super-block (110 B = 256
values, 8 x 32-element sub-blocks) is read a 64-element quarter at a time -- `iq3s_grid[512]` staged once per
workgroup into 2 KiB of LDS, the 16 `qs` + 2 `qh` bytes selecting the exact integer grid magnitudes, the 8
`signs` bytes applied as branchless two's-complement (`(grid ^ (lsb * 0xFF)) + lsb`), one `scales` nibble pair
giving the per-32 `d * (1 + 2*ls)` -- and the activations quantized with the same exact per-32 `Q8_1`
rule/cache as §10.5.  It replaces the RDNA4 7-bit BF16 IQ3_S dense path, which on a 27B IQ3_S GDN model at
`-c 2048 --chunks 8 -ub 2048` read **mean KLD 0.031992 / same-top-p 96.579 %** against stock MMQ (the
prefill-logit limit is 0.005 / 98.0 %).  RDNA4 also removes `IQ3_S` from the generic MMB dense set
(`mmb_dense_tmask()`) with a `mmb_dense_type_ok()` RDNA4 guard, so every IQ3_S dense shape the exact path
declines (including `M < 16`, `K % 256 != 0`, a raised `MIN_T`, the opt-in `MMB_I8`/`MMB_FP8` arms and
`GGML_CUDA_MMB_IQ3S_I8=0`) goes to **stock MMQ**, never the BF16 tile; the routed IQ3_S path is a separate
exact path and stays in `mmb_wtype_mask()`.  Admission: `IQ3_S` dense weights, `M >= 16`, `K >= 256` and
`K % 256 == 0`, `T >= GGML_CUDA_MMB_IQ3S_I8_MIN_T` (128), contiguous, non-compute weight buffer, 2-byte-aligned
weight data and 4-byte-aligned src1/dst; RDNA4 and RDNA3/RDNA3.5 (gfx11 uses the 16-byte WMMA fragment; the
exact path yields to the explicit generic BF16 opt-in `GGML_CUDA_MMB_DENSE=1` on gfx11).  Subordinate to
`GGML_CUDA_MMB=0` and to the opt-in `GGML_CUDA_MMB_I8=1` / `GGML_CUDA_MMB_FP8=1` arms.  **RDNA3/RDNA3_5 are exact
since r557** (Option B): the gfx11 default is this exact path (**-0.000005 / 100.000 %** vs `MMB=0` on the 27B
Q5_0 point), and the divergent BF16 tile remains opt-in (`GGML_CUDA_MMB_DENSE=1`).  Record:
`archive/work/rdna3-mmb-exact-dense/`, `archive/work/rdna3-mmb-bf16-precision/`.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_IQ3S_I8` | **`1` (on)** | kill-switch (default-on) | `=0` disables the exact IQ3_S dense path; on RDNA4 IQ3_S then falls to stock MMQ (the BF16 tile is never engaged); the census and every other decision stay unchanged. |
| `GGML_CUDA_MMB_IQ3S_I8_GLU` | **`1`** | kill-switch / tuning | `=0` keeps the standalone dense IQ3_S GEMMs and disables only the fused dense `gate+up+SwiGLU` lane (the census then reads `glu=0 glu_pairs=0` with `dense` doubled). |
| `GGML_CUDA_MMB_IQ3S_I8_MIN_T` | **`128`** | tuning | Minimum token rows `T` admitted to the arm.  Below it the prompt stays completely inert (no launch, no census line), which keeps the whole decode/verify band on the pre-existing kernels. |

*The kill-switch order, the `GGML_CUDA_MMB_LOG=1` census, and the op/gate coverage are in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.9.*

### 10.9 `LLAMA_HC_GATEMIX` — fused hyper-connection gate + mix prefill (`hc_gate_mix`, generalized default-on, BF16 opt-in, r536)

Fuses the qwen4exp prefill `hc_*_up` projection and `DSV4_HC_PRE` (or the unfused sigmoid/mul/collapse/scale
chain) into one kernel launch.  `LLAMA_HC_GATEMIX=0` is the kill-switch; the mode selects admission:

- `LLAMA_HC_GATEMIX=0`: off on every architecture; the `hc_gate_mix:` teardown census stays silent.
- `LLAMA_HC_GATEMIX=1` (**shipping default**): on RDNA4 the exact per-32 `Q8_1 x INT8-WMMA` path serves
  `IQ4_NL`/`Q8_0` `hc_*_up` weights with a live F32 `xn` (`hc_gate_mix_i8_kernel`, same arithmetic as the exact
  dense GEMM + `DSV4_HC_PRE`: measured `-0.000000 / 100.000 %` on Flash-Next IQ4_NL and
  `0.000001 / 100.000 %` on Qwen4 UD-Q4_K_XL), from `T >= min(mmb_min_t(), 256)`; this also replaces the legacy
  BF16 gate epilogue on IQ4_NL at T >= 2048 that diverged from the exact dense baseline.  On RDNA3/RDNA3.5 the
  generalized path now serves the exact per-32 `Q8_1 x INT8-WMMA` `IQ4_NL`/`Q8_0` path too (r604,
  `0.000000` / `100.000 %` vs `LLAMA_HC_GATEMIX=0` on Qwen4 Q4_K_M Q8_0 hc weights, `i8_exact>0` on gfx1100 and
  gfx1151) at the existing `T >= mmb_min_t()` (512); the BF16 weight class is opt-in `=2` on every arch, so the
  stock MMQ band `< 512` is untouched.  On RDNA3_0 the default is now on (was off before r536).
- `LLAMA_HC_GATEMIX=2` (**explicit opt-in**): adds the `BF16` weight class on RDNA4 and extends the generalized
  admission on every RDNA3/3.5/4 arch (`K % 64 == 0`, `E % 32 == 0`, `hc == 4`, live F32 2D/3D `xn`).  BF16 is
  not default-on: under the shipping `ROCBLAS_USE_HIPBLASLT=1` its fused WMMA re-baselines the gate GEMM
  (measured mean KLD `0.022542 / same-top-p 94.706 %` vs the unfused default on Flash-Next GSQ-RCO-IQ3_S,
  over the 0.005 / 98.0 % prefill-logit limit; pinned `HLT=0` reads `0.000000 / 100.000 %`).

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_HC_GATEMIX` | `1` when `mmb_cfg().gatemix` is on (RDNA3.0/3.5/4) | kill-switch (`=0`) / opt-in (`=2`) | `=0` off; `=1` exact `IQ4_NL`/`Q8_0` INT8-WMMA path on RDNA4 and RDNA3/3.5 since r604, at `mmb_min_t()` on gfx11; `=2` opt-in generalized including BF16 on every arch (numeric arm) |

Since r685 the BF16 activation stream (`--act-type bf16`) is also admitted on the exact IQ4_NL/Q8_0
INT8-WMMA path (`LLAMA_HC_GATEMIX_BF16`, default on; the 600-token census reads `bf16_stream=40, i8_exact=40`),
while BF16-weight gates (`wtype 2`) deliberately stay on the cuBLAS/`DSV4_HC_PRE` fallback; `=0` restores the
unfused BF16 chain for A/B and F32 behavior is unchanged (`DIAGNOSTIC.md` §76).

*The teardown `hc_gate_mix:` census, debug switch (`LLAMA_HC_GATEMIX_DEBUG=1`), and long-prompt gate arm are in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.10.*

### 10.10 Dense exact k-quants (RDNA3), routed MXFP4 and fused FFN activation — RDNA3/RDNA4 (r621/r655/r669, default ON, exact)

**On by default on RDNA3_0/RDNA3_5 (`gfx1100`/`gfx115x`), with the fused FFN activation also on RDNA4 (`gfx120x`);
exact arithmetic, no new block.**  Three additions ride on blocks `0006`/`0007`/`0012`/`0016`; r621 landed them on
RDNA3.5, r655 extended them to RDNA3_0 and RDNA4 (`TODO` #496), and r669 declined the dense k-quant arm on RDNA4
(issue #675: measured slower than the stock MMQ route there; gfx12 keeps its own MMQ path):

* **Dense Q4_K/Q5_K/Q6_K exact per-32 INT8-WMMA** (`mmb_kquant_exact_gemm_kernel`, **gfx11 only since r669**):
  reads the native k-quant blocks directly through the gfx11 16-byte fragment, caches the exact per-32 `Q8_1`
  activation (`DS4` for Q4_K/Q5_K, `D4` for Q6_K), and replaces stock MMQ only where MMQ is the **arch's own**
  stock path — the admission asks `ggml_cuda_should_use_mmq(t, cc, T, 0)` and declines otherwise.  That gives
  RDNA3_5 Q6_K `T <= 256` and RDNA3_0 Q6_K `T <= 128` (`GGML_CUDA_Q6K_MMQ=1` raises that only where the opt-in
  actually routes MMQ); Q4_K/Q5_K on gfx11 are MMQ at every width.  **RDNA4 (gfx12) is declined entirely since
  r669** (issue #675): on gfx1201 the arm measured slower than the stock MMQ route for all three types at
  `T=128/256/512/2048` (pure Q4_K -0.5..-3.7 %, pure Q5_K -0.3..-3.4 %, pure Q6_K -4.1..-6.1 %; the reporter's
  UD-Q5_K_XL model -1.9..-5.0 %), so gfx12 stays on stock MMQ/hipBLASLt.  Measured exact vs
  `GGML_CUDA_MMB_KQUANT_I8=0` on gfx1100: Q4_K_M `-0.000011 / 100.000 %`, Q5_K `-0.000012 / 100.000 %`, Q6_K at
  `-ub 128` `0.000001 / 100.000 %` (RDNA3_5 r621 Q4_K_M `+7.0 % / +9.5 %` at `-ub 2048`; gfx1100 Q4_K_M
  `+0.1 % / +0.7 %`).
* **Routed MXFP4 exact per-32 INT8-WMMA** (block `0006` kernel/predicates + `0012` eligibility/launch): `MXFP4`
  expert tables on RDNA3_0 and RDNA3_5 join the routed `IQ4_NL/IQ4_XS` exact path (`GGML_CUDA_MMB_ROUTED` stays
  the switch).  RDNA4 keeps its `routed=0` default and stock routed MMQ: the routed MMB path loses on RDNA4 and
  its exact k-quant/IQ kernels live in `mmq-moe-kq-f16.cu`; routed MXFP4 there is deliberately deferred, not
  added to that owner.  Same-build gfx1100 `gpt-oss-20B-MXFP4_MOE` A/B: pp512/pp2048 **+25.7 % / +14.2 %**;
  gfx1151 r621 NemoChonk original MXFP4 **+11.3 % / +15.2 %**, decode +0.4 %.
* **Fused FFN activation** (`SCALE -> TANH -> SCALE -> RELU -> SQR`): `ffn_act_f32_kernel` (F32-only chain) and
  `mmb_ffn_act_q8_1_kernel` (same chain plus the downstream matmul's per-32 `Q8_1` activation cache; it skips
  the F32 output when that matmul is the sole reader).  Runs on RDNA3_0/RDNA3_5/RDNA4; on RDNA4 the existing
  decode-side `ggml_cuda_ffn_act_q8_1_try_fuse` (MMVQ Q8_1) still runs first and is unchanged, while the matcher
  here serves the prefill/MMB path.  `GGML_CUDA_MMB_FFN_ACT_Q8_1=0` falls back to the F32-only fused kernel,
  and `GGML_CUDA_FFN_ACT_F32=0` restores the separate softcap/ReLU/SQR launches.  Prefill-logit A/B **0.000000 /
  100.000 %** on gfx1100 (NemoChonk MXFP4, `-ncmoe 32`) and gfx1201 (NemoChonk UD-Q4_K_XL, 3-device tensor),
  and **-0.000000 / 100.000 %** on gfx1151 original MXFP4 (r621).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_KQUANT_I8` | **`1` (on)** | kill-switch (default-on) | `=0` disables the dense Q4_K/Q5_K/Q6_K exact per-32 INT8-WMMA arm on RDNA3_0/RDNA3_5 and restores the stock path (MMQ where stock uses it, rocBLAS/hipBLASLt where it does not).  Inert on RDNA4 since r669: the arm declines there and stays on stock MMQ (issue #675). |
| `GGML_CUDA_MMB_KQUANT_I8_MIN_T` | **`128`** | tuning | Minimum token rows `T` admitted to the dense k-quant arm on RDNA3_0/RDNA3_5.  Values `< 1` clamp to 128.  The arm additionally declines where `ggml_cuda_should_use_mmq()` says the stock route is not MMQ (the Q6_K RDNA3_5/RDNA3_0 caps).  RDNA4 declines the arm unconditionally since r669. |
| `GGML_CUDA_MMB_FFN_ACT_Q8_1` | **`1` (on)** | kill-switch (default-on) | `=0` disables the fused activation + downstream per-32 `Q8_1` cache helper and leaves the F32-only `ffn_act_f32` fusion (when `GGML_CUDA_FFN_ACT_F32=1`) or the stock chain. |
| `GGML_CUDA_FFN_ACT_F32` | **`1` (on)** | kill-switch (default-on) | Enables the fused F32 `SCALE -> TANH -> SCALE -> RELU -> SQR` activation kernel when the `Q8_1` helper declines (or is disabled); `=0` restores the separate softcap and ReLU/SQR kernels. |

*The kill-switch order, debug line and gate coverage are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.11.*

---

### 10.11 Routed-expert exact IQ / Q2_0 / k-quant on gfx11 (r692 + r696, default ON, exact)

**On by default on RDNA3_0/RDNA3_5 (`gfx1100`/`gfx115x`), exact arithmetic.**  Block `0016` (last touch of
`mmb.cu`) extends the gfx11 routed-expert exact INT8-WMMA harness to `IQ3_S`, `IQ3_XXS`, `Q2_0`, `IQ2_S`,
`IQ2_XS` and `IQ2_XXS`, and **r696** adds `Q4_K` (WTYPE 9), `Q5_K` (10) and `Q6_K` (11), so Qwen4
GSQ-RCO-IQ3_S / UD-Q4_K, NemoChonk GSQ-RCO-IQ3_S and Qwen3.8 Flash-Next GSQ-IQ3_XXS routed experts take the
exact per-32 integer-WMMA path instead of stock MMQ.  The k-quant arm adds no new environment variable: existing
`GGML_CUDA_MMB_ROUTED=0` and `GGML_CUDA_MMB_TYPES=<csv>` are the kills.  `IQ1_M` remains on stock MMQ.  Each
IQ type has a default-ON kill switch (setting it to `0` restores stock MMQ for that type; `GGML_CUDA_MMB_ROUTED=0`
still disables the whole routed path):

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_ROUTED_IQ3S` | **`1` (on)** | kill-switch | Routed `IQ3_S` exact INT8-WMMA (WTYPE 3); also its fused gate+up+SwiGLU. |
| `GGML_CUDA_MMB_ROUTED_IQ3XXS` | **`1` (on)** | kill-switch | Routed `IQ3_XXS` exact INT8-WMMA (WTYPE 4) and its fused GLU (replaces the old `GGML_CUDA_MMB_IQ3XXS` BF16-tile tuning flag for routed IQ3_XXS GLU). |
| `GGML_CUDA_MMB_ROUTED_Q20` | **`1` (on)** | kill-switch | Routed `Q2_0` exact INT8-WMMA (WTYPE 5). |
| `GGML_CUDA_MMB_ROUTED_IQ2S` | **`1` (on)** | kill-switch | Routed `IQ2_S` exact INT8-WMMA (WTYPE 6, stock-MMQ re-quantised LUT). |
| `GGML_CUDA_MMB_ROUTED_IQ2XS` | **`1` (on)** | kill-switch | Routed `IQ2_XS` exact INT8-WMMA (WTYPE 7, same LUT). |
| `GGML_CUDA_MMB_ROUTED_IQ2XXS` | **`1` (on)** | kill-switch | Routed `IQ2_XXS` exact INT8-WMMA (WTYPE 8). |

Measured exact: prefill-logit `--ab` all-six-off vs default reads `-0.000010 / 100.000 %` on Qwen4 GSQ gfx1100
and `-0.000000 / 100.000 %` on Flash-Next gfx1151; greedy text identical; `test-backend-ops -o MUL_MAT_ID`
passes on both boxes with `GGML_CUDA_MMB_MIN_T=1`; Qwen4 GSQ prefill +2.7..+4.8 %, Flash-Next pp4096
**+15.4..+16.3 %**.  The r696 k-quant extension is exact vs `GGML_CUDA_MMB_ROUTED=0`: Qwen4 UD-Q4_K_S gfx1100
`-0.000010 / 100.000 %`, UD-Q4_K_M gfx1100 `-0.000000 / 99.993 %` and gfx1151 `0.000000 / 99.995 %`; op matrix
q4_K 181/181, q5_K 24/24, q6_K 24/24 both boxes.  Default-on rows `r692-routed-iq-gfx11`,
`r692-routed-q20-rdna35` and `r696-routed-kquant-gfx11` in [`scripts/numeric-defaults.tsv`](scripts/numeric-defaults.tsv).
The kill-switch order, census and oracles are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.12.

*The kill-switches, census and oracles for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.12.*

---

## 11. Diagnostics and profiling

*Everything in this section is a kill-switch, A/B arm or diagnostic — catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §11.*

---

## 12. Non-ggml environment (HIP/ROCm runtime)

| variable | what it does |
|---|---|
| `HIP_VISIBLE_DEVICES` | Which GPUs are visible, in order.  Part of every validated multi-device command (`0,2` for the x8 pair, `0,1,2` for all three): without the pin the iGPU is enumerated and a `-sm tensor` load aborts with `invalid kernel file`. |
| `LD_LIBRARY_PATH` | The ROCm runtime libs of the line the build links.  The build's own `RUNPATH` already names it, so it normally needs no setting.  **Never point it at another ROCm install**: it is searched before `RUNPATH`, so a 10.2 build then loads 10.1's hipBLASLt (the per-start solution container) and every fresh-process comparison becomes a coin flip (`GREEDY-PURITY.md` §44).  `scripts/rocmlib.sh` resolves it from the build. |
| `ROCR_VISIBLE_DEVICES` | Lower-level alternative to `HIP_VISIBLE_DEVICES`; prefer the latter. |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | Forces managed allocations; not used in any validated configuration here. |
| `HSA_NO_SCRATCH_RECLAIM` | **ROCm runtime knob, not a delivery switch (r722 note).**  When a card is run almost full, the ROCm runtime can reclaim the queues' own stack/scratch (~300 MiB) under memory pressure and fail to reacquire it for the next kernel (`HSA_STATUS_ERROR_OUT_OF_RESOURCES` / a launch error).  The contributor reported that `HSA_NO_SCRATCH_RECLAIM=1` avoids that residual class on ROCm 10.1 (gfx1100) in their low-memory server harness; it did **not** prevent a later unrelated `ggml_cuda_try_fuse` OOM abort in this session's ROCm 10.2 / gfx1201 legacy-MTP harness, so treat it as a diagnostic workaround for near-full cards, not a fix or a supported configuration. |

**Near-full cards (r722 follow-up, contributor 2x R9700 / ROCm 10.2 / `-sm tensor` / legacy pool, NemoChonk Nano at 384K context):** with about 400 MiB free per card the server passed 4/4 (two more 100K prompts, 15 tool calls, two chats at once); at 24-47 MiB free per card the next 100K prompt completed and then 4/4 aborted in the first few tool calls with rocBLAS `CUBLAS_STATUS_ALLOC_FAILED`, a path the r722 fail-soft does not cover (`TODO` #515); `HSA_NO_SCRATCH_RECLAIM=1` made no difference in either case.  `hipMemGetInfo` can report 0 free while sysfs `mem_info_vram_used` still shows about 400 MiB available, so measure the near-full state from sysfs.

---

## 13. Retired / superseded

| variable | status |
|---|---|
| `MOE_EXPERT_CACHE_RESERVE_MIB=8192` | The old server workaround; no longer needed (the compute-buffer margin and the fail-soft yield cover it). |
| `MOE_ARENA_HEADROOM_MIB` | Tried and **removed**: a flat arena headroom changes nothing, because the failure is a realloc needing a block bigger than the one just freed — the slack has to be on the *allocation*. |
| `MTP_DRAFT_N_UBATCH=4` | Was a workaround for the same failure; a cap is now the default (`512`), so this is just an over-tight value. |
| `GGML_HIP_NO_VMM` (build option) | HIP VMM is off by default (`ON` = do not use VMM). |
| `LLAMA_SPEC_DRAFT_WINDOW` | **Removed**: promoted to the first-class `--spec-draft-kv-window [auto\|N]` (§17.2).  Not read any more — a leftover export is silently ignored, so check the startup log after an upgrade. |
| `LLAMA_KV_REGION_POOL` | **Removed**: promoted to `--kv-attendance-pool [on\|off]` (`--kv-region-pool` kept as the option alias, §17.1).  A leftover export is ignored. |
| `LLAMA_ARG_KV_REGION_POOL` | **Still honoured** as the env form of `--kv-attendance-pool`; the size is derived and a numeric value is accepted and ignored (§17.1). |
| `GGML_SCHED_STAGE_MODE` | **Removed**: the staging **redirect** form (point the split input at the ring slot instead of copying it in).  It bought one D2D and rested on "the consuming graph is not captured" — a heuristic, not an invariant.  A leftover export is silently ignored; the stage-then-D2D path is unconditional. |
| `GGML_CUDA_COMPUTE_VMM` | **Removed** with the movable-boundary slab, which replaces the per-allocation VMM pool. |
| `MOE_EXPERT_CACHE_DEVMAP`, `MOE_EXPERT_CACHE_DEVPOLICY`, `MOE_EXPERT_CACHE_DEVPOLICY_SPLIT`, `MOE_EXPERT_CACHE_KSLOT`, `MOE_EXPERT_CACHE_DEV_EAGER`, `MOE_HOST_POOL_POLICY` | **Deleted** with the r40 device-remap family and not coming back (§1.2).  Ignored. |
| `MOE_HOST_POOL_BGFETCH` | **Removed**: the pool is a layout, not a churning cache, so there is no eviction to prefetch.  Ignored. |
| `MOE_HOST_POOL_DIO` / `MOE_HOST_POOL_TRANSPORT` / `MOE_HOST_POOL_BULK_DIO` | **Removed** (the last is the old name of `MOE_HOST_POOL_PLACEMENT_MODE`): `--load-mode` IS the demand transport (§19).  Setting either WARNs once and is ignored; a rung is still pinnable with `MOE_HOST_POOL_TR_START`. |
| `GGML_CUDA_CONV_FUSION_MULTI` | **Retired**: the conv fusion is on for every device count, so the force-on knob has nothing to do.  Not read. |
| `GGML_MOE_CACHE_INPLACE` | **Removed** with the device-remap path; the cache-aware staging (`GGML_MOE_CACHE_STAGE`, §2) is the only prefill residency path. |
| `GGML_LF_DFLASH_DEV_GRAPH` | **Not read** — `LLAMA_DFLASH_DEV` always uses the in-graph store (§3). |
| `GGML_CUDA_SLAB_RING_MIB` | **Removed** (r369): the staging region is DERIVED — one transport buffer's bytes (`slab_set_stage_unit`) × the depth (`slab_stage_slots`), capped at 1/4 of the smallest staging device's VRAM — so the knob named no resizable quantity and could only cap the region below what a buffer needs.  A leftover export is ignored; the region's size is in the startup census and in the slab's stats line (§31). |
| `GGML_SCHED_STAGE_TABLE_REF_MB` | **Removed** (r369): with the staging transport a pipeline of 1–3 buffers in the slab, the old table-size scaling of the staging gate has nothing left to scale.  A leftover export is ignored. |

---

## 14. Build-time gates (not environment variables)

Compile-time, because a device-side runtime gate does not work cleanly here.

| flag | default | what it does |
|---|---|---|
| `-DGGML_HIP_RDNA4_Q4K_DENSE_VDR4` | off | RDNA4 uses the 32-element dense Q4_K VDR-4 dot product (RDNA3_0 always uses it).  One flag gates both the device selection and the host K-split, because the K partition must match.  It changes the K summation order, so greedy text moves on some prompts (deterministically); width purity is preserved.  A small win, so it stays off. |
| `-DGGML_HIP_RDNA4_Q4K_MOE_VDR4` | off | The **MoE expert** kernel uses the same dot product; only the summation changes.  Separate from the dense flag, so the two can be A/B'd independently.  The patch also defines a host-visible constant so ccache keys the HIP object on this device-only flag.  Flat on single-token decode, small and mixed gains at verify widths — not a clear default-on win. |
| `-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4` | off | RDNA4 uses the 32-element dense Q5_K VDR-4 dot product; RDNA3_0 uses it unless `-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2` below is set (r368, issue #374).  The mirror of `-DGGML_HIP_RDNA4_Q4K_DENSE_VDR4`, for the same reason: one flag gates the device selection and the host K-split, because the partition must match.  It changes the K summation order, so greedy text can move; width purity is preserved.  **Measured on gfx1201 (Linux, ROCm 10.2, r378), 27B shapes `m 4096 k 14336` µs/call: 41.7 -> 27.9 at n=1 (-33.2 %), 48.6 -> 32.9 at n=2 (-32.4 %), 57.9 -> 36.9 at n=3 (-36.3 %), 76.4 -> 48.5 at n=5 (-36.6 %), 94.9 -> 66.1 at n=8 (-30.5 %)**; the k=5120 decode shapes -24..-29 %, the k=2560 shapes -19..-23 %, and every n >= 128 inert (+-0.3 %).  End to end on 27B UD-Q5_K_XL (19.43 GiB, i.e. also at the DRAM roof): `tg128` **+0.6 %** (27.66 -> 27.83 t/s) and `llama-batched-bench -npp 512 -ntg 128` **+0.7 / +2.5 / +6.4 %** at B = 1/4/8 — the batched column is where a 30 % kernel win becomes visible.  `test-backend-ops -o MUL_MAT -p type_a=q5_K` **92/92 in both arms with the same max error** (0.0005), and the greedy text of the arm probed here (27B UD-Q5_K_XL, 24 tokens) was **identical**, so the "moves on some prompts" above is the RDNA3_0 observation: A/B your own prompt before relying on either.  It stays **off** — a 0-1 % single-stream win does not justify moving a default's text.  **One measurement trap worth knowing**: the shape `m 640 n 512 k 2560` is **bimodal in BOTH arms** (~45 µs and ~56 µs over 8 samples each), so a single A/B there invents a +-25 % "regression" out of the sampling order; only repeated interleaved samples mean anything (r378). |
| `-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2` | off (RDNA3_0 ships VDR 4) | **RDNA3_0 reproducibility escape** for the dense Q5_K `mmvq` dot product: compile the 16-element (VDR 2) form instead of the 32-element (VDR 4) one, i.e. the arithmetic every gfx1100 build before **r368** used.  The 32-element form is the default because it is 29-36 % cheaper per call (gfx1100, `m 4096 k 14336` µs/call at n = 1/2/3/4/5/8: **22.18/26.98/33.97/41.42/50.72/70.02 against 32.52/41.98/51.75/61.40/74.91/99.22**, r405) — but its merge of a sub-block's two half-chains into ONE rounded product-and-accumulate is a K-partition **rounding** change, so it moves that arch's greedy text once (the escape is for a consumer whose recorded gfx1100 answers predate r368; GitHub issues #403 and #374).  One macro gates the device selection and the host K-split, so the partition cannot disagree, and widths 1..8 share the kernel either way.  Not a performance switch on other arches: outside RDNA3_0 it does nothing.  Record: `WORKLOG.md` 261202.005, `GREEDY-PURITY.md` §111.1. |
| `-DGGML_HIP_FA_RDNA3_Q256_REG` | off (RDNA3_0 ships the #31746 row) | **RDNA3_0 reproducibility escape** for head-256 prefill attention: drop the RDNA3_0 `q_lds` config row (upstream ggml-org/llama.cpp#31746: Q streamed from shared memory, `nbatch_fa` 32) and take the generic 64-column head-256 row instead (Q in registers, `nbatch_fa` 64), i.e. the kernel every gfx1100 build before **r372** ran.  The row is still worth its default (**+0.7 / +2.7 / +4.9 %** prefill at depth 0 / 32768 / 81920 on gfx1100, 27B UD-Q4_K_M q8_0 KV `pp4096 -ub 1024`: 1291.94 / 946.14 / 678.43 against 1282.62 / 921.51 / 646.95 t/s, decode flat; r405, the r372 report read +6.3 / +11.3 % at two depths) but `nbatch_fa` 32 -> 64 was 64 -> 32, i.e. the number of KV rows one online-softmax rescaling covers changed, so it moves that arch's greedy text at some prompts (GitHub issue #401).  The scheduling fence goes with the row (its predicate keys on `Q_in_reg`), so the escape compiles the pre-r372 kernel exactly.  RDNA3_5 and RDNA4 are untouched.  Record: `WORKLOG.md` 261202.005, `GREEDY-PURITY.md` §113. |
| `-DGGML_HIP_RDNA3_IQ4NL_SCALAR` | off (RDNA3_0 ships the in-register loader) | **RDNA3_0 reproducibility escape** for the `iq4_nl` KV dequantization: compile the scalar `kvalues_iq4nl` codebook loader instead of the in-register `v_perm_b32` 8-value path (contributor PR #619, r614).  The fast path produces the same dequantized values (op matrix vs CPU and prefill KLD 0.000000 / 100.000 %), but uses fewer registers, so the attention kernel's occupancy query returns 9 instead of 10 at widths 1 and 8 on gfx1100 and the KV split changes from ~8K tokens on.  That is a reduction-order change of the same class as a plain reordering (mean KLD 0.0141 / top-1 448/460 against a stock-against-stock split control 0.0134 / 441/460 in the submission; width purity PASS both builds), so the escape restores the pre-r614 gfx1100 answers exactly.  RDNA3_5 and RDNA4 are untouched (the new path is compiled out).  Record: `WORKLOG.md` 261223.020, `GREEDY-PURITY.md` §128. |
| `-DGGML_HIP_Q6K_DENSE_VDR1` | off (dense Q6_K VDR=2) | The dense Q6_K `mmvq` uses the **VDR=1** chunk on every arch, i.e. the association order a pre-chunked base produced.  This is a **reproducibility** escape, not a performance switch — VDR sets the fp32 reduction order, so greedy text moves by design.  One macro gates both sides, so the partition cannot disagree. |
| `-DGGML_HIP_RDNA4_Q6K_DENSE_VDR4` | off | RDNA4 uses the 32-element dense **Q6_K** VDR-4 dot product (r378, issue #374's Q6_K counterpart — contributor PR #386).  The mirror of `-DGGML_HIP_RDNA4_Q5K_DENSE_VDR4`: the same K-partition contract (device selection and host K-split read one macro, so they cannot disagree), `GGML_HIP_Q6K_DENSE_VDR1` still wins over it, the **MoE** path keeps the 16-element chunk, and other arches are untouched.  It changes the K summation order, so greedy text moves once on a Q6_K model; widths 1..8 share the kernel, so the verify band stays pure.  **Measured on gfx1201 (Linux, ROCm 10.2), 27B shapes `m 4096 k 14336` µs/call: -19.4 % at n=1, -13.1 % at n=2, -28.0 % at n=3, -31.3 % at n=5, -36.2 % at n=8**, the k=5120 decode shapes -10.8..-15.2 %, the lm_head shape and every n >= 512 inert.  End to end the win is small because a Q6_K 27B decodes at the DRAM roof: `tg128` flat, MTP `draft-mtp` +1.6 %, `llama-batched-bench` +0.2/+0.3/**+6.9 %** at B = 1/4/8.  Off, for the same reason the Q4_K/Q5_K RDNA4 flags are: a default-on switch would move every Q6_K consumer's greedy text for a 1-2 % end-to-end gain.  Record: `archive/work/rdna4-q6k-dense-vdr4/`. |
| `-DGGML_HIP_NO_DPP_XOR` | off (DPP on) | Restores `__shfl_xor` for the wave32 warp reductions on RDNA3/RDNA4.  The DPP path is bit-identical and speeds up the HC_MIX/band work.  **There is deliberately no runtime env var**: a device-side runtime gate was implemented and reproducibly wedged the FA prefill at ~4096 tokens with MTP. |
| `-DGGML_HIP_WARP_REDUCE_UPSTREAM` | off (the delivery's DPP butterfly) | Selects **upstream's `ec3dac264` warp sum reduction** (`quad_perm` for the XOR offsets 1-2, `row_half_mirror` for 4, `row_ror:8` for 8, `ds_swizzle` swap16 for 16 on wave32, `row_bcast` + `wave_ror:1` on wave64) instead of the delivery's DPP XOR butterfly, **for every `warp_reduce_sum` call site at once** so no kernel can mix two reduction orders (`common.cuh`'s `warp_reduce_sum_impl` is the single selection point).  It is **the arm `DECISIONS.md` D107 left reachable and not promoted**: the two are the same butterfly with the offsets in the opposite order (16,8,4,2,1 for the delivery — `__shfl_xor`'s own order — against upstream's 1,2,4,8,16), so this flag changes the fp32 association.  **Measured on gfx1201 (Linux, ROCm 10.2) and not promoted:** the seven reduction-heavy ops read a median of 0.9985-1.0021 of the default at 2 and 3 GPUs, `MUL_MAT` q4_K 0.9982, `MUL_MAT_ID` q4_K 0.9881, the FA vec path 1.0001, end to end pp512 -0.03 %/+0.24 % and `tg128` **-0.86 %**/+0.08 % at 2/3 devices — no win, and a decode regression at two.  Greedy text is **identical** on both arms (4B Q8_0, 35B-A3B Q8_0, 27B UD-Q4_K_XL, 1-3 devices); the arm's prefill KLD is 0.000643 / same-top-p 98.980 % against a base taken on the delivery's order, which is what proves the arm is really compiled in.  `-DGGML_HIP_NO_DPP_XOR` wins over it (`__shfl_xor` is the third arm).  Build-time for the same reason as its neighbour above. |

The `llama` C++ target compiles with `-Wshadow=local` under GCC and plain `-Wshadow` under clang.  GCC's
`-Wshadow` additionally reports "declaration shadows a member" for the ubiquitous `Foo(int x) : x(x) {}`
idiom; `-Wshadow=local` keeps the class the gate exists for.

---

---

## 15. llama-server prompt cache (block 12)

The server keeps a host-side copy of a slot's context so the slot can be resumed after its KV cells were
reused; the copy itself is bounded by `--cache-ram` (`0` disables the prompt cache and the idle-slot saving).
A **context checkpoint** is a different copy: on a hybrid/recurrent (or SWA) model the memory cannot roll back,
so the server saves the parts it cannot re-derive (up to `--ctx-checkpoints`); `LLAMA_SERVER_CKPT_REUSE`
governs that copy, and it is not bounded by `--cache-ram`.

When upstream's disk prompt cache (`--cache-disk DIR`, `--cache-disk-max-size`, `--cache-disk-min-tokens`)
is enabled, the compatibility fingerprint covers backend topology/overrides, batch/thread geometry, KV
rotation, indexer RoPE, and the runtime environment namespaces (`GGML_*`, `LLAMA_*`, `MOE_*`, `MTP_*`,
`MTMD_*`, `HIP_*`, `ROCR_*`, `ROCBLAS_*`, `HSA_*`, `AMD_*`, `GPU_*`, `CUDA_*`, `ROCM_*`, `OMP_*`, `KMP_*`,
`HCC_*` plus the loader/cache path variables) as a scan rather than a fixed allow-list, so a new numeric,
kernel-selection or layout knob cannot silently bypass it; cache files carry a streaming XXH3-64 payload
checksum (header v3) with 64 MiB chunked I/O, and `--sleep-idle-seconds` sleep releases the L1 host RAM cache
after flushing to disk (no new environment variables; gate: `scripts/gate-cache-disk.sh`).  The fingerprint
hashes the environment, not the evolving MoE heat-map sidecar or the auto-sized arena, so for cross-restart
reproducibility on a partial expert arena pin `MOE_EXPERT_HEATMAP=load` and an explicit `MOE_EXPERT_CACHE_MIB`
(`GREEDY-PURITY.md` §89).

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §15.*

---

## 16. Backend sampling (`--backend-sampling`, block 12)

*Everything in this section is a kill-switch, A/B arm or diagnostic — catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §16.*

---

## 17. The streamed KV (block 14): the resident window, the attendance pool, the MTP draft window

Three ways to move attention KV out of VRAM, easy to confuse because they share vocabulary.  §17.0 and §17.1
are two **alternative** designs for the same bytes (one copy tiered by address, versus a host-authoritative
copy plus a device cache keyed by the sparse selection); §17.2 acts on a **different cache** (the MTP
drafter's) and **truncates** it.  **All three default to OFF**: each trades something for VRAM, and a default
run carries no placement decision.  All are also `llama_context_params` fields (`kv_resident_cells` /
`kv_region_pool` / `spec_draft_kv_window`, all `0` = off), so a library consumer can set them without a CLI;
the `LLAMA_ARG_*` forms are those options' env spellings, not a second knob.

| option | env form | default | what it does |
|---|---|---|---|
| `--kv-window [auto\|N]` | `LLAMA_ARG_KV_WINDOW` (`LLAMA_KV_RESIDENT_CELLS` = deprecated alias) | **`0`** (off) | §17.0.  **One copy**, tiered by address: the newest `N` cells stay in VRAM, everything older is pinned host RAM inside the same reservation.  Lossless and model-agnostic; the cost is **linear in the depth past the window**.  `auto` = `--fit` sizes it |
| `--kv-attendance-pool [on\|off]` | `LLAMA_ARG_KV_REGION_POOL` (`--kv-region-pool` = alias) | **`off`** | §17.1.  **Two copies**: the authoritative KV in a pinned host mirror plus a compact device pool of indexer pages the sparse QSA decode resolves through.  qwen4exp only, never with a window.  The pool's SIZE is derived and is not a knob |
| `--spec-draft-kv-window [auto\|N]` | `LLAMA_ARG_SPEC_DRAFT_KV_WINDOW` | **`0`** (off) | §17.2.  The **MTP draft** cache is truncated to a sliding window of `N` cells per sequence.  Lossy, so it can only cost decode |

**Which one, when the KV does not fit.**  A **dense** read set (every model but qwen4exp) reads the whole used
prefix every step, so recency predicts well: `--kv-window` is the option.  A **sparse** read set (the QSA top-k
reader) reads a scattered selection: `--kv-attendance-pool` keeps the authoritative copy in host RAM and
caches exactly the selected pages.  Enabling one declines the other, with a message naming it.  **`--fit`
names them and takes neither**: it lists the options with their costs and stops — a placement chosen for the
user, at a cost the user never asked for, is what produced a regression.  It only ever offers a placement the
model and devices can actually take, and the advice is a WARN, not part of the error block.

### 17.0 The resident window (`--kv-window`, `LLAMA_KV_RESIDENT_CELLS` = deprecated alias)

The KV cache's VRAM cost becomes a **resident window** of the newest `W` cells; the cells below it live in
pinned system RAM in the same VA reservation, so no kernel and no op changes.  Default off — unset, the KV
takes the plain device buffer and the run is byte-identical to a build without the block, including its OOM.
Nothing is copied for a spilled cell **that the stage does not cover**: the ring stages the leading prefix of each KV layer, and any spilled cell beyond it is still read in place, so the per-token cost of the uncovered
remainder is `spilled bytes / the in-place read rate`.  That rate is **calibrated at startup** per device
and both the enable line and `--fit`'s per-token estimate divide by it, never by the copy-engine rate.  The
spill is quantised to a whole map unit per tensor, so a window whose spill is under one unit costs nothing.
**The figures are DECODE, and the prefill side is not settled** — measure both phases on your own hardware.

**The stage (on by default for a windowed run).**  A windowed cache keeps a **pinned host mirror** of the spilled
prefix and copies one KV layer's leading prefix into a small device **ring** one layer ahead, so the attention
kernel reads a device-resident copy instead of the host mapping.  It is what makes a window worth taking at depth:
on the dense 27B at 63 k it reads **24.7 t/s staged against 15.3 in place** on an x16 card (+61 %, 88 % of
resident) and **12.5 against 9.4** on the 3-device x8 box.  It is selected **iff the graph owes no all-reduce** —
a single GPU or a `-sm layer` split.  On a **row (`-sm tensor`) split** the KV is split by row, so every card
reads its own slice of the spill **in place, in parallel, already overlapping the kernel**; the stage is a
measured loss there (−15 % at 63 k, −24 % at a wide window) and declines with one INFO line naming the reason.
A 1-device `-sm tensor` is not a row split (no all-reduce) and keeps the stage.
On Linux HIP the fill is copied by a direct ROCr/HSA SDMA async engine by default (one batched signal per slot's K+V, the consumer host-waits it), instead of the HIP copy stream; `LLAMA_KV_STAGE_HSA=0` restores the HIP copy-stream fill (`DIAGNOSTIC.md` §17.0).

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_KV_STAGE_SLOTS` | **`2`** (1..8) | tuning | Ring depth: how many KV layers' staged prefixes the device holds at once.  Measured flat at 2/4/8 — the fill is link-bound, not pipeline-bound — so raise it only on an experiment |
| `LLAMA_KV_STAGE_AHEAD` | **`1`** (1..slots−1) | tuning | How many KV layers ahead the fill is issued.  1 is the point of the mechanism (one layer's compute hides one layer's fill); more only adds slots for no measured gain |

**The loader's host staging is the unified DEVICE scope by default (r715, `archive/work/host-memory-unification/`)**:
non-mapped load modes read into owned, page-aligned, THP, `mlock`-ed, HostRegister-registered pages, so the
§S3.9 non-mapped load-mode loss is gone in every mode (the `LLAMA_LOAD_ANON_MLOCK` opt-in and the windowed-run
implication were retired; the variable is ignored).  On Linux/HIP the default is that unified scope; the driver
pool is the Windows path and the `GGML_HOST_ALLOC_DRIVER=1` diagnostic (`DIAGNOSTIC.md` §87).

| variable | default | class | what it does |
|---|---|---|---|
| `--kv-window [auto\|N]` (env `LLAMA_ARG_KV_WINDOW`; `LLAMA_KV_RESIDENT_CELLS` is the deprecated alias, still read and now warns) | **`0`** = off | **opt-in** | `N` = keep the newest `N` cells in VRAM; `auto` = `--fit` sizes it (only for a `-c` the user pinned — the fit then reports the split, the per-token read cost and the depth below which nothing spills); `0` = off.  **A tensor split carries the same window** (one region per child, all children at the same `W`, the grow fanned out); a **mirrored** cache still declines it (one window would cost `n_devices x`).  `-nkvo` declines it (a cache that is not device-offloaded is already pageable host RAM). |
| `LLAMA_KV_SPILL_RAM_PCT` | **`85`** | tuning (`0` disables the cap) | Cap the pinned spill at this % of `MemAvailable`.  At creation the window is **widened** until the worst case fits; at run time a mapping that would exceed it is refused loudly instead of being OOM-killed.  `--fit` only takes that widening while the wider window still meets its VRAM target, else it drops the window and fits the context by shrinking `-c`.  On Windows the figure comes from `GlobalMemoryStatusEx`. |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §17.0.*

### 17.1 The attendance pool (`--kv-attendance-pool`, alias `--kv-region-pool`; **default off**)

**A cache, not a spill.**  The attention KV lives twice: its **authoritative** copy in a pinned host mirror
(cell-indexed, so the writers, state read/write, K-shift, defrag and parking all work unchanged) and a compact
**device pool** of indexer-block pages with a page table.  A decode step resolves its top-k selection through
the table and fills what it missed from the mirror; the QSA reader gathers K/V at the pool slots.  Opt-in is
deliberate: it is a **fittability** feature, and it also costs the **prompt** — the page-fill path runs over a
whole chunk with no reuse, so on a KV that already fits it is a large prefill loss.  **Do not enable it on a
prompt-heavy server**, and never take it as a decode default on one: §17.0 is the placement that buys the
arena back with no kernel change.

| variable | default | class | what it does |
|---|---|---|---|
| `--kv-attendance-pool [on\|off]` (alias `--kv-region-pool`; env `LLAMA_ARG_KV_REGION_POOL`) | **`off`** | **opt-in** | `on` takes the pool, `off` keeps the plain device KV (byte-identical to a build without the block, including its OOM).  **The size is not a knob**: it is derived as `QSA_DECODE_BAND (8) × ceil((indexer_top_k + page - 1)/page)` cells, clamped to the cache's cell count — one decode band of the indexer working set, the minimum that lets a batch resolve without evicting a page it claimed in the same launch.  A legacy numeric value or `auto` is **accepted and ignored**, with a WARN.  **Per layer and per device** on a `-sm layer` split; a tensor split declines.  Declines (KV unchanged) on anything but a single-stream, non-MLA, uniformly-geometried, device-offloaded qwen4exp trunk cache with no window active, when the mirror would exceed `LLAMA_KV_SPILL_RAM_PCT`, and **on a shared host/device pool (an integrated GPU)** — the pool buys device memory back from a separate host tier, and an APU has none.  `--fit` sees it: the mirror is charged to host RAM and only the pool to VRAM. |
| `LLAMA_KV_POOL_DROP` | **`1`** (on) | kill-switch (`0` = pre-r363) | A non-resolving batch (a prefill chunk, the dense/shortcut arm) unmaps the pool pages it wrote, so a later resolve re-fills them from the authoritative mirror.  Off restores the r362 behaviour, where a second request over a shared prefix read the previous request's K/V.  A/B only — see `DIAGNOSTIC.md` §17.1. |
| `LLAMA_KV_POOL_MIRROR_UNIT_MIB` | **`1`** | tuning | The mirror's **grow unit** in MiB: it reserves its full `-c` as VA but pins only the units the run's cell watermark reaches, one `cudaHostRegister` per unit.  Every write grows first and a read above the pinned extent is refused loudly; `LLAMA_KV_SPILL_RAM_PCT` bounds it.  Parking on a pooled cache declines to the server's save-and-clear fallback. |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §17.1.*

### 17.2 The MTP draft window (`--spec-draft-kv-window`, **default `0`**; `auto` = cap or nothing)

The MTP draft context carries its own KV sized `-c` cells although the drafter only reads its recent prefix,
so it can be a sliding window.  **It is off by default, and it is a fittability feature, not a win**: a window
the request outgrows costs MTP decode through both a lower draft acceptance and a per-step cost past the ring
wrap, so it is a conscious opt-in.

| variable | default | class | what it does |
|---|---|---|---|
| `--spec-draft-kv-window` | **`0`** (off) | **opt-in** | `N` = a window of `N` cells **per sequence** (floored at one ubatch, dropped when it would hold the whole cache); `0` = a full `-c` draft cache, byte-identical to a build without it; `auto` = **the cap or nothing** — `min(65536, ctx)` cells, and if that does not leave one batch of room below every sequence's own context the window is **declined** rather than lowered (logged once).  At or above the context the drafter changes no draft, and every cell below that it masks is a decode cost.  **MTP draft contexts only** (an embedded MTP head or a separate `-md` MTP head).  **qwen4exp (since r626):** the sparse draft's hybrid-idx cache (attention + indexer) cannot be a ring, so a **granted** window routes the MTP context to the plain KV cache with dense draft attention (one INFO names the reroute beside the geometry line, and the draft indexer cache is not allocated); a **declined** window leaves the sparse hybrid-idx cache at full `-c` cells and logs the WARN.  **The window is per sequence**: under `--kv-unified` its cell count is `(win + one batch) × n_seq_max`.  **`--fit` sees it** for an embedded MTP head's draft reserve; a separate draft GGUF is conservatively charged its full `-c` cache even when qwen4exp takes a granted window (over- rather than under-estimated).  The window is a **true ring**: when position cannot place a batch (an M-RoPE image chunk), the drafter's cache evicts its own oldest cells, which costs a little acceptance and no token; one INFO line per granted run (qwen4exp's reroute adds the line naming the plain-cache switch).  A drafter failure drops the draft KV, retries once, and then stops drafting for that request — it can never fail the request. |

---

## 18. Optional artifacts (`optional/`) — **empty at r535**

Optional blocks `01xx` exist only in a checkout made with `scripts/apply-all.sh --include-optional`
(`[y/N]` per artifact) or `--include-optional-all`; the default delivery never reads them, and `release.json`
records their sha256 and produced trees.  **There are no optional artifacts at r535**: the last one, `0100`
(two-lane prefill), was promoted to official block `0019` and is catalogued in §61; `0101` (mixed K/V cache
types) was folded into block `0004` at r513 and is in §8.

**No artifact defines a fill/source variable.**  The one that did (`optional/host-pool-fill-src`,
`MOE_HOST_POOL_FILL_SRC`) was archived because §19 promoted its premise into the delivery, where `=file` is
the artifact's arm as a diagnostic and `auto` is the shipped default.

The mixed K/V cache types are **block `0004`'s code since r513** (optional block `0101` before that), and their
one variable is `GGML_CUDA_FA_KV_MIXED`, catalogued in §8.  **A default build does not compile the pairs**, so
the path is unreachable until a build lists `q8_0-q4_0` / `q8_0-q5_1` in `GGML_CUDA_FA_QUANTS`; since r526 the
context gate probes the assigned device's FlashAttention support and refuses an uncompiled mixed pair at
context creation instead of accepting it and falling back to CPU.  Since r527 the asymmetric cache also composes with
`--kv-window` (each operand keeps its own cell stride in the VMM region and the KV stage ring) and with
`--kv-attendance-pool` (the pool's mirror/pool tensors and fill/verify kernels are per-operand typed).  The gate is
`scripts/gate-mixed-kv.sh --build`, which makes that variant build (`benchmarks/` has no entry for it because it is not
a default configuration -- read `MANIFESTS.md` gate 7).

*No artifact is currently in `optional/`; the two-lane prefill that used to be here is block `0019` (§61).*

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §18.*

---

## 19. Host-read transport (block 12) — which transport serves a per-expert host read

All three transports read the same bytes, so the choice can only change timing: the model **mapping** (a
`memcpy` out of the page cache), a **buffered `pread`** through the page cache, or **`O_DIRECT`**.
`--load-mode` names the transport: **`buffered`** is the *mapped* master whose host reads are buffered `pread`s
(the combination that used to be unrepresentable); `mmap`/`buffered`/`dio` **lock** the arm, `auto` is the
adaptive one, and `none`/`mlock`/`mmap+mlock` keep their meaning.  `auto` starts optimistically on the
**mapping** and falls `map -> file -> dio`, never back (a reverse switch would rebuild the page cache that
caused the shortfall).  Every transition is logged with its evidence and the exit census reports the arm and
the switch count, so **pin the transport when measuring**.

**The unified PLE manager (block `0012`, r581; amended r639) is narrower than the host-pool ladder below:** `--load-mode dio` selects unbuffered reads for bulk load and for a BOUNDED pool (`--lazy-size N > 0`, the hard read bound); an unbounded manager (default) stays buffered page-cache reads even under `dio` (issue #650: per-row O_DIRECT random reads cost -45 % prefill / -25 % decode on Qwen4 PLE), every other mode (`mmap`/`buffered`/`none`/`auto`/`mlock`/`mmap+mlock`) uses buffered page-cache reads for bounded misses, and an unbounded mapped run is served from the model mapping.  The manager's `auto` therefore means buffered page-cache reads / mapped unbounded — there is no `map -> file -> dio` adaptive ladder inside the manager; the ladder described here is the host-expert pool's.

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_HOST_POOL_TR_STALL_K` | `400` (4.0×) | tuning | A **stall** is a read that took K times this arm's own running mean, so nothing here is an absolute rate. |
| `MOE_HOST_POOL_TR_STALL_N` | `4` | tuning | Consecutive stalls before the ladder moves. |
| `MOE_HOST_POOL_TR_PROBE_FILLS` | `128` | tuning | Every Nth **fill is served by the next arm** instead (the probe-fill A/B: same bytes, no extra I/O). |
| `MOE_HOST_POOL_TR_PROBE_GAIN` | `150` (1.5×) | tuning | The next arm must win by this much, `PROBE_N` samples running. |
| `MOE_HOST_POOL_TR_PROBE_GAIN_DIO` | `300` (3.0×) | tuning | Entering `O_DIRECT` needs a bigger win: it bypasses the page cache, so a single-read win can be a mirage. |
| `MOE_HOST_POOL_TR_PROBE_N` | `3` | tuning | Consecutive probe wins that latch the next step. |

**The coupling.**  A per-expert buffered read without the coalesced prefill span (§1.2.1) is a measured −41 %
pair, so `MOE_HOST_POOL_STAGE_SPAN=0` **refuses** the buffered arm (fell back to the mapping) and the ladder
steps over `file` to `dio`.  Nothing an operator can type lands in that pair.

**`--load-mode mlock` / `mmap+mlock` is a RESIDENCY request, not a transport.**  What it buys is residency for
the tensors the CPU reads (a CPU-only or partly CPU-offloaded model, where a reclaimed `mmap` page means a disk
fault mid-decode).  Three consequences: a model whose weights are all in device buffers has nothing left for
the pin to keep; **host-resident MoE experts are pinned by the TIER, not the load mode** (a no-XNACK GPU
cannot read a pageable master in a kernel), and the loader says so once at the tier census; and **an `-lme`
hole set is left PAGEABLE even under an mlock mode** (one WARN, and the mlock census names the bytes) — the
budget is the operator's explicit reservation and the tier's own pin covers exactly what it serves.  Gate
`scripts/gate-host-read-transport.sh` (`mlock-hole` / `mlock-nohole` arms).

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §19.*

---

## 20. The UMA GTT expert store (block 15) — an APU's MoE expert set in one registered region

On an **integrated GPU** VRAM and host RAM are one pool, so the host-expert tier is refused there and a MoE
model whose expert set exceeds RAM cannot run.  Block 15 adds the tier that can: ONE anonymous region
(`mmap` + `MADV_HUGEPAGE`, registered `Mapped|ReadOnly` once, `mlock`ed, sliced per `(tensor, expert)`) that
the GPU reads in place.  **`-lme N|auto` sizes it** — the same flag, units and heat ranking as the discrete
host-expert budget; a budget that covers the whole set **places** it (static, no eviction), one below it takes
the **arena** (the store is the cache's slot storage, LFS residency serves every read, a miss is one buffered
`pread` into the vacated slot).  `-lme` is also the streaming opt-in: without it a model that does not fit RAM
is refused at load with the fix rather than left to swap.  Everything here is inert on a discrete GPU.
Gate `scripts/gate-uma-experts.sh`.

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_EXPERT_GTT_ARENA` | unset = the budget decides | **override (tri-state)** | `1` = force the arena, `0` = force placement, unset = **arena iff the store cannot hold the whole expert set**.  The default is the budget because `-lme` caps non-swappable memory and only the arena keeps that promise.  (The old parse was presence-only, so `=0` used to ENABLE it.) |
| `MOE_EXPERT_GTT_PREFILL_READERS` | `8` | tuning | Reader-pool width for the coalesced prefill spans.  `1` reads inline on the caller (the transport A/B).  Contends with `-t` for CPU. |
| `MOE_HOST_LIMIT_FRAC` | `80` | tuning | The `auto` ceiling as a % of cgroup-aware available memory (`min(MemAvailable, cgroup memory.max - memory.current)`), shared with the discrete arm. |
| `MOE_EXPERT_SEED` | **`eager`** | **opt-in (measured arm)** | How much of either tier's sizing fill happens up front (§1.2): `eager` fills from the heat prior at sizing, `auto` applies the APU policy to both tiers (a subset tier fills on first miss, a covering tier is placed), `lazy` defers a covering tier too.  The seed is the prefetch, so deferring it does not save the bytes — it moves them into the request.  Neither alternative is a default. |

**The store is sized by `-lme`, never by a variable.**  The extent is clamped to `RLIMIT_MEMLOCK`, a model that
fits in RAM declines the store when the limit buys nothing useful, and a model that cannot fit is **refused**
at load, before a byte is read, when the store cannot be locked.  `MOE_EXPERT_CACHE_TOUCH` is a documented
no-op on this tier (every miss fills), and `MOE_EXPERT_CACHE_MIB` / the slab / the pinned host pool do not
apply — the census says so once.  The arena's read transport is `--load-mode` (§19): `mmap`/`mlock` pin it to
the model mapping, and on a box whose page cache cannot hold the set that is the only elastic tier, so it
churns — `buffered` and `dio` are both legitimate there and the choice is page-cache room against the drive's
O_DIRECT latency.  A pinned mapping transport on an arena prints one WARN naming the arm and the fix.

**The fit arithmetic charges each pool for what it holds.**  A device allocation does not always cost system RAM.
On a Linux APU it does: a device buffer is GTT pages, i.e. the same memory `MemAvailable` describes, so every
resident weight is charged against 90 % of it.  On an integrated GPU under Windows the frame buffer is a
**dedicated segment** carved out at boot, which `MemAvailable` excludes and the CPU cannot allocate from, so the
weights the load places on the device are charged to the device's own free memory and only the host-placed ones
(plus whatever does not fit the device pool) against RAM.  That is what lets a 34 GiB model load into a 32 GiB
carve-out on a box reporting 10 GiB of RAM available, instead of being refused as unfittable when the adapter
can hold it (issue #439).  The over-commit refusal is unchanged: a model that really cannot fit is still
refused at load with the fix named, and `--lazy-mode on` / `-ot per_layer_token_embd.weight=ROCm0` are what
the message points a PLE model at.  Nothing here is a knob; the diagnostic arm that forces either answer is
`MOE_EXPERT_GTT_DEV_POOL` ([`DIAGNOSTIC.md`](DIAGNOSTIC.md) §20).

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §20.*

---

## 21. Sequence parallelism (block 12) — the qwen4exp hyper-connection chain, token-split

Under `-sm tensor` the hyper-connection chain is mirrored: every device ran it for every token.  With
`LLAMA_SEQPAR` on (the shipped default **on Linux and every non-Windows platform**) a prefill ubatch of at least
`LLAMA_SEQPAR_MIN` tokens on a 2+-device
`-sm tensor` layout keeps the residual streams token-split from layer 0 to the last layer, gathers each
block's `hc_mixed` input for the feature-split parts, and reduce-scatters the attention and MoE partial sums by
token.  PLE layers and the last layer run on the gathered streams.  It is OFF-path inert and **not part of
decode or a verify batch** (those graphs are below `MIN` and say so once).  Gate `scripts/gate-seqpar.sh`.

**The shipped gather wire is the exact F32 wire (r569, correctness audit A5):** the per-layer `hc_mixed`
all-gathers are bit-identical to `LLAMA_SEQPAR=0` (mean KLD 0.000000 / same-top-p 99.990-100.000 % across the
2/3-device Flash-Next ub512..4096 and Qwen4-35B-A3B UD-Q4_K_XL/UD-IQ4_XS/Q8_0 matrix; greedy text identical) and
the seqpar speed-up is kept (+8.8-9.0 % over OFF at p8192/p31500 on 2 devices, +4.3-5.4 % on 3).  The old lossy
BF16 wire is an opt-in A/B arm only (`LLAMA_SEQPAR_GATHER_BF16=1`, `DIAGNOSTIC.md` §21).  Since r691 the 2-rank
exact F32 gather is the direct-write path (no receive-scratch hop) and the 3+-rank exact F32 gather uses a
single-round scratch when the slice fits 64 MiB (3+ ranks only since r698; the 2-rank direct-write gather
keeps the 24 MiB base cap); both are default ON exact code with kill switches
(`GGML_SEQPAR_GATHER_DIRECT=0`, `GGML_SEQPAR_GATHER_FULL_SCRATCH=0`, `DIAGNOSTIC.md` §21).  Token-split local
GEMMs dispatch their MMB token-count floors on the full batch token count (`ggml_mul_mat_set_full_tokens`,
blocks `0000`/`0006`/`0012`) so a Qwen4 shared-expert gate takes the same arithmetic as the OFF graph.

**The default is per platform: `LLAMA_SEQPAR` ships ON, but OFF on Windows (`_WIN32`).**  The split's token-axis
gather is a `hipMemcpyPeerAsync`, and WDDM grants no GPU-to-GPU peer access, so every gather is staged through
host memory there (80 of them per 2048-token `Qwen4-35B-A3B` ubatch, 2 per layer over 40 layers) and the copies
cost more than the halved token-local compute buys; `LLAMA_SEQPAR=1` forces the split on anyway.  Everywhere else
the split is the shipped default and **it is a win, not a neutral choice**: measured on 2x gfx1201 `-sm tensor`
at `-b/-ub 2048` (Qwen4-35B-A3B Q8_0), keeping it on reads pp2048 5168 vs 4554 t/s (**+13.5 %**) and pp8192 5276
vs 4659 t/s (**+13.2 %**); at the default `-ub 512` the same A/B is inside the noise band (+0.9 % / +1.8 %).
`INVARIANTS.md` r482.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SEQPAR_MIN` | `512` | tuning | Smallest ubatch that splits (the band below it does not pay).  **Values below 17 are clamped to 17 with one WARN**: 16 and below is the fused hyper-connection decode band, which asserts mirrored inputs and has no token-split form. |
| `LLAMA_SEQPAR_RS` | `3` | tuning / test | Bit 0 = the attention output is reduce-scattered, bit 1 = the MoE output.  A cleared bit all-reduces and slices instead (the same values, more link bytes) — the arm that proves the reduce-scatter is not the source of a rounding change. |
| `LLAMA_SEQPAR_ODD` | `1` | tuning | `0` = split even token counts only; the default gives the first `T % n` devices one token more. |

**Where it engages:** exactly `-sm tensor` on a Meta device with ≥ 2 sub-devices, a ubatch ≥
`LLAMA_SEQPAR_MIN`, and no drafter layer tap.  Everything else prints one
`sequence parallelism not engaged: <reason>` line per reason.  Above 2 ranks the copy-engine reduce-scatter declines (its exchange is 2-rank by
construction) and the Meta backend all-reduces + slices, while the gathers still run over N peers.  The census
is INFO (`-lv 4`): the engaged graph shape and the **executed** form, not the eligibility.

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §21.*

---

## 22. Server prompt admission (block 16) — the fair share, the skew, the interactive batch size, the duty cycle

`update_slots()` assembles ONE batch per step and cannot be joined mid-flight, so the policy that decides
**which prompt tokens enter that batch** is also the policy that decides how long every other slot waits.  The
per-step cap is a **contended bound**: a step with nothing decoding has nothing to bound, so it takes the whole
`-b` window and the cap applies only while some slot owes a decode token.  The number of concurrent *prompts*
is irrelevant — the window is shared max-min fairly either way.  Wide steps are also not a throughput lever:
the failure mode is a chunk smaller than `-ub`.  Gates `scripts/gate-prefill-fairness.sh`,
`scripts/gate-prefill-duty.sh`.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_PREFILL_SKEW` | **`1`** | **tuning** | Weights the slot with the **shortest remaining** prompt `N:1` against the others (1..64, clamped).  Not SRPT — every other slot still advances every step, so starvation is impossible.  `1` is the plain equal share, and since r373 the weight is applied to the PASS's budget, so `4:1:1` of a 2048 window really is 1365 / 341 / 341. |
| `-ib N` / `--interactive-batch-size N` (env `LLAMA_ARG_INTERACTIVE_BATCH_SIZE`; `LLAMA_SERVER_PREFILL_CHUNK` is the option's deprecated alias, still read with one WARN) | **`-1` = one `n_ubatch`** | **tuning** | Caps the prompt tokens admitted per step **while a decoder is waiting** — the bound on a decoding slot's inter-token latency and on the worst-case wait for a new request.  `-1` = one `n_ubatch`, `0` = no bound, `N` = explicit.  A step with nothing decoding takes the whole `-b` window, so `-ib` never caps an uncontended prefill.  **Below `n_ubatch` is dominated**: the step still issues one `llama_process()` and the same kernel launches, and when `-ub` is wide a small chunk is the whole difference. |
| `LLAMA_SERVER_PREFILL_DUTY` | **`16`** | **tuning** (`0`/`1` disables) | Up to `K-1` consecutive **decode-only** steps, then one step that carries prompt tokens.  **The burst is bounded in time, not just in steps**: the deferral stops once the idle time accumulated since the last prefill step reaches that step's own measured duration, so a concurrent prefill takes at most ~2× its uncontended wall.  Never defers into an empty batch.  Class: default-on because it helps, with the prefill stretch as the documented trade. |

Starvation is impossible in every mode: a one-token floor per active prompt is applied before the weighted
split.  `-lv 4` prints the configuration once at startup and `-lv 5` adds the per-step budget line.

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §22.*

---

## 23. The two-arm server (block 17 until r352) — **beta only, absent from a default build**

Every variable in this section belongs to the frozen artifact in [`archive/work/prefill-decode-arms/artifact-r382/`](archive/work/prefill-decode-arms/artifact-r382/README.md)
and only exists in a checkout applied with `apply-all.sh --include-beta`.  Nothing here is a delivery default
or a delivery knob.  §24 is the authoritative catalogue for the v2 design, which replaces this one in its
entirety on promotion; the rows below are what the frozen artifact reads.

| variable | default | class | what it does |
|---|---|---|---|
| `--prefill-decode-arms` / `--no-prefill-decode-arms` (env `LLAMA_ARG_PREFILL_DECODE_ARMS`) | **off** | **opt-in** | Run the server with a prefill arm and a decode arm co-owning one KV.  The explicit form: the server **refuses to start** if the pair cannot be honoured (mtmd/TTS/realtime, embeddings/rerank/decision, LoRA, `--sleep-idle`, backend sampling, `-np 1`, the layer-input drafters and a gemma4 assistant drafter). |
| `--prefill-decode-arms-mode` (env `LLAMA_ARG_PREFILL_DECODE_ARMS_MODE`) | **`off`** | **opt-in** | `off` \| `on` \| `auto`.  `on` = refuse rather than silently run one arm; `auto` = enable the pair when the shape can carry it and **fall back to the single-context server with a warning** when the decode context cannot be created.  The last of the three spellings wins. |
| `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` | derived when the pair runs | tuning (existing variable, **new use**) | The decode context's graph reserve, declared before the arena claims the space (no KV term, because the pair shares one cache).  Sized by a flat floor plus a width-keyed tier, because the pair creates a second late narrow view; with a speculator the derivation returns the decode arm's **plus** the draft context's, and a speculator on the pair therefore costs the arena more than the same speculator alone.  An explicit value still wins, and a manually set `GGML_CUDA_SLAB_RESERVE_MIB` wins over both. |
| `-ib` / `--interactive-batch-size`, `LLAMA_SERVER_PREFILL_DUTY` | unchanged | **reported DEPRECATED on this path** | Both are properties of a **shared** step, and the pair has none: they are reported deprecated and are inert (with a log line) whenever the pair is running.  Unchanged for the single-context server (§22). |

**What the pair refuses, by design:** mtmd/mmproj, TTS, realtime, embeddings/rerank/decision, LoRA,
`--sleep-idle`, backend sampling, `-np 1`, and two drafter families — the **layer-input** drafters (`draft-eagle3`,
`draft-dflash`, `draft-dspark`, `draft-dflash2`, `draft-lilicorr`, which read the target's per-layer inputs
through a buffer bound to ONE context) and a **gemma4 assistant** drafter (it shares the target's KV instead
of keeping its own, and that cache already has two co-owners here).  A **speculator is admitted** otherwise:
the decode arm drafts, verifies and accepts on its own context and is sized for the verify width, a drafter
that reads the target's hidden rows reads them from the context that ran the batch (so `LLAMA_MTP_DEV_ROWS`
is inert here), the speculative state machine is serialised by one mutex across two threads, a slot crossing
the boundary carries no speculative state, and the slab reserve is the SUM of the decode arm's and the draft
context's.

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §23.*

---

## 24. The two-arm server, v2 design (`wip/prefill-decode-arms-v2/`) — **wip: not shipped, not in any block**

**NOT PART OF THE DELIVERY.**  This documents the **v2** design in
[`wip/prefill-decode-arms-v2/`](wip/prefill-decode-arms-v2/README.md), absent from a default build and a
*different design* from §23: one `llama_memory_i`, two `llama_context`s, the prefill arm **owns** the memory
and the decode arm **borrows** it (`llama_context_params::ctx_memory`), nothing copied.  Promotion is a block
decision and is not made.

| variable | default | class | what it does |
|---|---|---|---|
| `--prefill-decode-arms` / `--no-prefill-decode-arms` (env `LLAMA_ARG_PREFILL_DECODE_ARMS`) | **off** | **opt-in** | Run the server with a decode arm (its own context and thread) that borrows the prefill arm's memory, so a reply keeps generating while another slot's prompt is processed.  It REFUSES to start when the shape cannot carry it (`-np 1`, mmproj, embeddings/rerank, LoRA, backend sampling, `--sleep-idle`, `--context-shift`, a speculator whose target side is bound to one context, a `gemma4-assistant` draft).  `draft-simple`, `draft-mtp`, `draft-mtp-adaptive` and the n-gram family are admitted. |
| `--prefill-decode-arms-mode` (env `LLAMA_ARG_PREFILL_DECODE_ARMS_MODE`) | **`off`** | **opt-in** | `off` \| `on` \| `auto`: `on` = refuse rather than silently run one arm; `auto` = create the pair when the shape can carry it and fall back with the reason; `off` = never create the second context. |

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §24.*

---

## 25. TQ1_0 / TQ2_0 (ternary) weights on the GPU (block `0009`)

A ternary model had no CUDA/HIP path before r356: the two types were refused by `supports_op` and the CPU
backend ran every matmul.  The block adds `MUL_MAT` (not `MUL_MAT_ID`), `GET_ROWS` and the dequantise rows for
them, default-on, everything inside `ggml/src/ggml-cuda/`.  All three variables are read once on first use.
The contract — bit-identity to the CPU backend's x86 AVX2 path, and why the accumulation must not be fused —
is `patches/README.md` (block `0009`, block 17 before the r383 restructure) and `GREEDY-PURITY.md` §109.  Gate `scripts/gate-tq.sh`.

*The kill-switches, A/B arms and diagnostics for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §25.*

---

## 26. The server's tool-text protection (block `0016`, r499)

A tool result, a tool call's arguments, an assistant's own text or user / system text can carry a special-token string
(`<|im_end|>`, `</tool_call>`, `<mask>`); the server keeps it as TEXT instead of letting it become the real token in the
rendered prompt, by tokenizing the prompt's request-sourced parts with no special-token matching inside them.  The
feature is **on with nothing set**, and it adds **no end-user variable**: both of its variables are diagnostics — a
kill switch and a census line — so they live in `DIAGNOSTIC.md` §26.  Nothing is configured per model: the strings come
from the vocab and the chat template, and the spans come from the renderer.

*The kill switch and the census for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §26.*

---

---

## 27. The exact top-k fast path and its penalty arm (block 12, r361)

The sampler's exact top-k fast path is **on with nothing set** and adds **no end-user variable**: a presence,
frequency or repeat penalty no longer stands it down (a penalty only moves the tokens in its last-n window, so it
is scored like a logit bias), which is worth ~4-6 % of MTP decode on a profile that sets one.  The only
configuration that still pays the full-vocabulary path is a penalty window **past 256 distinct tokens** (a very
large `--repeat-last-n`), which falls back per sample and moves no token.  The kill switch and the two diagnostics
live in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §27.

*The kill switch, the census and the self-check for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §27.*

---

## 28. The slab ring hole on a pool tier, and the residency map (block 10, r362)

No end-user variable is added: a host-expert run whose loader tier is the **pool** (`--host-experts pool`, or an
`-lme` budget that resolves to the per-expert pool) no longer gives the movable-boundary slab a whole-table H2D
staging hole, because that tier gathers its routed tables at every prefill width and the hole therefore holds
nothing.  Without the hole the slab's work boundary stops 8.5 GiB lower, 51 expert tables stay resident through a
`-ub 8192` prefill instead of standing down, and on the shape of GitHub issue #368 that is +3.4 % prefill and
+2.2 % decode (the L2 revisit of the same conversation goes 728 -> 902 t/s because it no longer re-evicts).
`GGML_SCHED_DEVGATHER` still changes it, and `MOE_EXPERT_CACHE_TABLES=1` prints which layers hold what.  Since
**r369** the hole is *derived* rather than capped: the transport region is one transport buffer × the pipeline
depth, so the old MiB knob (`GGML_CUDA_SLAB_RING_MIB`) was retired (§13) and its place is
`GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS` (the cushion above the decode band, §1.3) plus the depth rule (§31).

*The two knobs that change this, and the residency-map diagnostic, are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §28.*

## 29. The server's KV admission: the generation reserve (block 16, r365)

With a unified KV cache (the delivery's **default** server: `-np -1` resolves to 4 slots and `kv_unified = true`)
the server now defers a request whose prompt cannot fit beside what the other slots already hold, instead of
launching it into a cache the running prompts will need — the shape that used to answer HTTP 500 "Context size has
been exceeded." (or, with a speculator, "speculative batch index N is not inside the current sub-batch") once two
prompts together exceeded the context.  A deferred task is re-offered by the stock release wake, so it is serviced
in turn, and it produces the same tokens as when it runs alone.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_KV_ADMIT_RESERVE` | `min(n_ctx / n_parallel, n_ctx_slot())` cells | tuning | The reply space the admission charges for **each** admitted request: a request is admitted when every running slot's held cells plus this prompt, plus a reserve for every one of them, still fit the context.  The default is the per-sequence share a non-unified cache would have given each slot — so a unified cache admits as many concurrent requests as its slots were promised room for, and the one that could not finish its reply beside the others is the one that waits.  A request's own `n_predict` caps its reserve (`n_predict: 32` reserves 32 cells), and `-1` reserves the whole share.  It is an **admission heuristic, not a bound**: replies that grow past their reserves are ended by the full stop below instead of failing.  Smaller values admit more concurrent work and protect less; `0` admits on the prompts alone. |

The startup line `KV admission: on, reserve = N cells/request, unified = true` states the configuration each run
used, and every refusal is one INFO line with the numbers (`KV admission: task 2 needs 4884 cells, 1 running
slot(s) hold 4887 of 8192; deferred until a slot is released`) — the non-vacuity reading for any A/B on this path.

**A reply that outgrows its reserve does not fail (r377).**  Admission is a pre-launch veto, so the reserve cannot
bound a reply; the KV full stop ends the reply that has generated the most with a length stop (`truncated: true`,
`finish_reason: "length"`) once the cache is full, and the others finish.  The startup line
`KV full stop: on, a reply that no longer fits the cache ends with a length stop` states the arm.

Gate: `scripts/gate-kv-admit.sh` (`MANIFESTS.md` gate 46).

*The kill switches (and why turning one off is the pre-r365 / pre-r377 behaviour) are in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §29.*

---

## 30. RDNA3's Q6_K prefill band: MMQ below the MMB floor (block 07, r368)

Upstream's `ggml_cuda_should_use_mmq()` caps Q6_K on RDNA3_0 at `ne11 <= 128`, so above that the type is
dequantised and the GEMM goes to rocBLAS.  That cap is card-shaped, not universal: on a **7900 GRE** the rocBLAS
GEMM plus its dequantise costs 297 ms where `mul_mat_q<Q6_K>` costs 161 ms on a 2048-token prefill (+6.2 %
prefill, issue #374), and on this repo's **7900 XTX** the two are within noise (pp4096 at `-ub 256`
1026.2 vs 1027.9 t/s) with a large-`-ub` MMQ regression at one shape (`n = 2048`, `m 2560 k 6144`: 1115 vs
1090 µs).  Above **512 tokens the choice does not matter on an opt-in MMB dense build**: block 06's generic
dense tile takes Q6_K first (`mmb_min_t` is 512) when enabled (`GGML_CUDA_MMB_DENSE=1`; off by default since
r556 on non-RDNA4), so on the default build the switch reaches the 129..511 band and the stock MMQ path above it.
Hence a switch, not a default.

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_Q6K_MMQ` | **off** = upstream's cap; `=1` opts in | **opt-in**, RDNA3_0 (`gfx110x`) only | `=1` extends the RDNA3_0 MMQ ceiling for Q6_K from 128 to 512, i.e. to block 06's MMB floor.  Select it on a card whose rocBLAS tile selection is poor for the Q6_K shapes (a 7900 GRE measured +6.2 % prefill); it is a different reduction order, so prefill logits move a little (mean KLD 0.005112 / same top-1 96.01 % against the rocBLAS arm on this box, `GREEDY-PURITY.md` §46), and it changes nothing at all at `-ub 512` and above.  Read the dispatch with `GGML_CUDA_GCDBG=1` (`cublas` -> `mmq` in the `CUDAGC_MATMUL` line). |

Record: `archive/work/issue-374-kquant/README.md`; gate: `scripts/gate-prefill-logits.sh` at `--ub 256` (the
band it reaches), which is a **family-switch** point rather than a rounding-level one.

---

## 31. The staging pipeline and the transport region (blocks 09/10, r369)

Whole-table H2D staging of a routed host-expert table above the cache's decode band is a **PIPELINE of 1–3
buffers**, not a slot ring: buffer *k* is filled on the copy stream while split *k-1* computes, the split consumes
it **in place**, and its buffer is released the moment its compute is enqueued.  The buffers live in the slab's
**transport region** — a carve inside the work band, above the decode/verify band plus a cushion and under the wide
prefill view — so their real cost is the hot set they take out of the DECODE arena, which is why the count is
chosen from the *settled* arena instead of from free VRAM at startup.

Three consequences a consumer can see:

* **The region is derived.**  `unit × depth`, capped at 1/4 of the smallest staging device's VRAM, where the unit
  is the **largest host-expert TENSOR per device** (one scheduler split's input — not a layer's per-role sum, which
  over-carved by 1.3–2.1 GiB on every measured shape) and the depth is the count below.  The buffers are released
  at every prefill → decode transition and the carve is re-made when the next wide view is placed.
* **The depth is a table, not a preference** (`ggml_cuda_moe_transport_decide`, run once when the arena settles):
  one buffer would take the arena below `GGML_CUDA_SLAB_MIN_ARENA_MIB` → **0 buffers = GATHER**; two would →
  **1**; three would leave < 40 % of the host set → **2**; else **3**.  Decided ONCE (a count that follows every
  arena re-size flaps), reported as one INFO line with the numbers behind it, and overridable with
  `GGML_SCHED_PIPELINE_BUFS`.
* **Two staging forms, one selector.**  A backend with slots (`stage_buffer`/`stage_upload`/`stage_wait`) runs the
  pipeline and consumes in place; the **Meta** backend of a `-sm tensor` split has only `stage_input`, so each
  device's slot is filled on that device's copy stream and consumed in place too -- through the expert cache's
  identity view of the table for a routed expert table, and through the tensor for a dense host weight (r501; the
  drain copy that form used to pay is gone).  Both are eligible transports; which one serves a given ubatch is
  the exposure test -- `GGML_SCHED_STAGE_EXPOSE_US` for the slot form, `GGML_SCHED_STAGE_EXPOSE_US_SPLIT` for
  `stage_input` (r497) -- so no policy may hard-code "the gather owns that tier".
* **The stage-vs-gather choice is MEASURED, not modelled (r375, issue #368).**  The exposure test above is a model:
  it reads COVERAGE (`host - covered`, the capacity the arena keeps) as if it were the read the device gather would
  do.  It is not: on a shape whose routing concentrates, the gather touches a small part of the non-resident set
  and the model over-states it, while a slower link makes the model *more* eager to stage (the same bytes divided
  by a smaller bandwidth), which is backwards.  So once any wide graph has let the gather take an offloaded table,
  the selector compares the fill's volume against the gather's **counted** read: the CUDA backend counts one
  `expert_bytes` per expert a gather takes from host memory (the gather kernel knows, per expert, whether its source
  is the arena, the pool or the master), mirrors it into pinned memory behind an event and reads it back a graph
  later, so there is no synchronize and no warm-up bias.  Staging's only advantage is the copy engine's overlap and
  the overlap can save at most the read the gather would have done, so the rule is "stage only if the fill moves no
  more than `GGML_SCHED_STAGE_FILL_RATIO` times what the gather reads" (default **2.0** = a 50 % overlap
  efficiency, the delivery's own measured value).  The exposure test stays as the answer for the graphs before the
  first measurement.  Measured ratios on the 89k Flash-Next shape at `-ub 8192`: **0.80x** on a PCIe5 x8 card
  (28.7 GB/s), **1.13x** on PCIe5 x16 (55 GB/s) and **1.14x** on our slowest card (14.5 GB/s), all of which stage,
  against the reporter's box where the gather wins by 38 % and the ratio is far above 2.

The measured shape of it (2 cards `-sm tensor`, GSQ-IQ3_XXS 89k, `-ub 8192`, reproducible flags
`-lme mirror --lazy-mode off`): staged beats gather by **+8.1 % at 40 % coverage** and +3.4 % at 60 %, loses 2.1 %
at 80 % and ties at ~100 % — a crossover ~70 %, which is what the 38 µs rule predicts for that link.

**The fill must be able to KEEP UP, and that is a separate measurement (r381, issues #388/#389).**  Staging's whole
advantage is the copy engine's overlap, so it only pays if the fill **hides behind the prefill's compute**.  The
policy priced it with the 512 MiB H2D bandwidth calibration, which is the link's *ceiling* — but a staged fill does
not move 512 MiB, it issues **one DMA per host run of experts** (~2 MiB on this model class) and the copy engine
serializes them, so what a fill achieves is `piece / (latency + piece/bandwidth)`:

| box | 512 MiB ceiling | fill at 2 MiB | staged vs gather, field shape |
|---|---:|---:|---|
| R9700, PCIe 5.0 x16 | 28.8 GB/s | 19.4 GB/s | staging **+19 %** (the delivery's own arms) |
| R9700, M.2 x4 (14.5 GB/s) | 14.4 GB/s | 11.6 GB/s | staging **+34 %** |
| the reporter's, PCIe 3.0 x16, Windows | 12.5-13.3 GB/s | ~7.9 GB/s | staging **-10 % (his slow state) to -38 %** |

Two boxes 8 % apart on the ceiling fill **1.5x** apart, and that is what decides the transport.  On the reporter's
box the fill is the prefill's critical path, so the region the transport carved was paid for twice: as arena
evicted *during* the prefill, and again as the refill *after* the drop (issue #389: a short decode after a long
prefill is 21 % slow against r368, whose layout had no region at all — measured on our slow-link card, the region
pyramid is **+3456 MiB** of work band and 3 698 vs 188 MiB of prefill eviction, and his own arithmetic decomposes
the same 3456 MiB).

So at the model-load preflight the backend measures the fill's **own** rate — 5 pinned 2 MiB copies, median, its
`H2D FILL rate calibration` line — and below `GGML_SCHED_STAGE_FILL_GBPS` it **carves nothing**: the region request
is 0, the selector's "is a region carved?" test answers no, every host table gathers, and the layout is the r362
zero-carve one.  **Above the floor nothing changes at all**, which is what makes this a gate rather than a
re-tuning: every decision the delivery's own arms made is preserved by construction.  The verdict is latched, so it
cannot flap, and it is reported once with the numbers behind it (`transport fill check: ... -> at or above it |
BELOW it`).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_SCHED_PIPELINE` | unset = **on** | tuning | The pipeline.  `0` leaves every host weight to the serial whole-table upload (§31 of `DIAGNOSTIC.md`). |
| `GGML_SCHED_PIPELINE_BUFS` | unset = the residency rule | tuning | The buffer count, 0–3 (0 = GATHER, a real answer: no region carved, the selector keeps the gather); `GGML_SCHED_STAGE_SLOTS` is the alias the released block documents.  A user value wins over the rule. |
| `GGML_SCHED_STAGE_SELECT` | unset = **on** | tuning | The stage-vs-gather selector at prefill width.  `0` restores the gather for every pool-backed table, and also stops the transport region being carved at all (`DIAGNOSTIC.md` §31). |
| `GGML_SCHED_STAGE_FILL_GBPS` | `10` | tuning | The **fill-keepup floor**, in GB/s, on the fill's OWN rate at one DMA's granularity (not the link's ceiling).  Below it the staged transport cannot hide behind the prefill's compute on this link, so no region is carved and the gather is the transport — for the whole run, latched at the preflight.  The default sits between the measured points above (11.6-19.4 GB/s stage here, ~7.9 declines); raise it to be stricter about staging, lower it to allow staging on a slower link (`0`/unset restores 10).  **On a multi-device split the floor is answered per DEVICE and the SLOWEST card's decline wins for the whole run** (r500): the region, the slots and the fill are per device, and a split's consumer waits for all of its children, so a fast card cannot carry a slow one. |
| `GGML_SCHED_STAGE_FILL_MIB` | `2` | tuning | The fill probe's copy size in MiB — the granularity one fill DMA moves on this model class (~1.6-1.9 MiB measured from `host DMAs` vs MiB in the prefill census).  Clamped to the model's largest host table. |
| `GGML_SCHED_STAGE_FILL_RATIO` | `2.0` | tuning | The measured selector's threshold: stage only if the whole-table fill moves no more than this multiple of the host bytes the device gather **measured** it would read.  The physical bound is 2.0 (staging's overlap can save at most the gather's own read, and the delivery's measured overlap efficiency is 50 %); lower is more gather-favouring, higher more stage-favouring. |
| `GGML_SCHED_STAGE_EXPOSE_US` | `38` | tuning | The crossover in µs/token for the **slot** staging form (host bytes the staged ubatch would pull ÷ the device's calibrated H2D bandwidth).  It answers the graphs before the first gather measurement and it is the tie-breaker inside the measured rule's degenerate band (fill ÷ gather read between 1.0x and `GGML_SCHED_STAGE_FILL_RATIO`), where the byte comparison carries no signal. |
| `GGML_SCHED_STAGE_EXPOSE_US_SPLIT` | `66` | tuning | The crossover for the **`stage_input`** form (a `-sm tensor` split), measured at 62/67/70 µs/token on three shapes and 62-63 µs after r501 dropped that form's drain copy -- so the constant is the form's own, not the copy's.  Same two roles as the row above, on that form only. |
| `GGML_CUDA_SLAB_TRANSPORT_HEADROOM_CHUNKS` | `2` | tuning | The cushion above the decode/verify band, in compute chunks; `0` = no cushion. |
| `MOE_HOST_POOL_STAGE_BULK` | unset = **derived** per device (bulk ≥ ~50 GB/s, else the hybrid) | tuning | The prefill fill's engine: `0` = the pre-patch paths (two-tier kernel, then the per-expert bounce), `1` = one copy-engine DMA of the whole table, `2` = the HYBRID (merged host runs by DMA + one kernel launch for the arena-resident experts). |
| `MOE_HOST_POOL_STAGE_BULK_GBPS` | `50` | tuning | The link threshold the `auto` fill form uses (a copy engine above it, the hybrid below). |
| `MOE_HOST_POOL_STAGE_MERGE_FLOOR` | `auto` (`16` MiB when the device's link ≥ `_GBPS`, else `0`) | tuning | The smallest host DMA worth issuing: shorter runs are lengthened by over-fetching neighbouring experts from the pool mirror (`0` = off, `N` = an explicit MiB floor).  A table boundary is the one exception. |
| `MOE_HOST_POOL_STAGE_MERGE_FLOOR_GBPS` | `50` | tuning | The link threshold the merge floor's `auto` uses. |

On a `-sm tensor` split the pipeline itself does **not** run (it needs backend slots, which the Meta backend has
none of); the Meta `stage_input` transport is what the selector reaches, and since r501 it carries the depth, the
region, the selector **and** the in-place consume, so it no longer pays a drain copy per staged chunk
(`GGML_STAGE_META_INPLACE=0` in `DIAGNOSTIC.md` §2 restores that copy).  A deeper fill-ahead is worth nothing on
this form: measured 0.0 % for a fourth buffer (`benchmarks/2026-12-12-stage-select-per-form.md` §7).

The numbers of record are in `benchmarks/` and the `WORKLOG.md` entries for r369; the design record is
`archive/work/flash-next-prefill/`.

*The kill switches, the A/B arms and the censuses for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §31.*

---

## 32. The shared-expert down epilogue's rounding (block 08, r371)

There is nothing to opt in to and nothing to tune: the epilogue now performs the three roundings the chain it
replaces performs, by mechanism rather than by comment (`v_mul_f32_e32` / `v_add_f32_e32` instead of a contracted
`fma`), and the delivery ships it on.  The kill switch (`GGML_CUDA_DISABLE_SHEXP_DOWN_GATE`) and the census
(`GGML_CUDA_SHEXP_GATE_DEBUG`) are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §32.

Measured effect on the delivery's own configurations: none visible — same-seed greedy text is byte-identical and
the canonical prefill-logit point reads `0.000000 / 100.000 %`, because the fusion arms only at
≤ `MMVQ_MAX_BATCH_SIZE` tokens.  At `-ub 1` the same comparison reads 0.001354 KLD / 98.431 % (rounding level).
Details: `benchmarks/2026-11-27-shexp-down-epilogue-rounding.md`; rule: `GREEDY-PURITY.md` §112.

---

## 33. Prefill attention's GQA blocking under a tensor split (block 05, r372)

Nothing to opt in to or tune: the wider `ncols2` that a tensor split used to prefer was padding a GQA group
that does not divide by 8 (a gqa of 6 ran 6 real lanes and 2 zeroed ones), so a quarter of the head-256
prefill KQ/VKQ work was wasted and a per-GPU bandwidth rationale was buying it.  The stock AMD divisor rule
is the default again for RDNA4, and the head-256 RDNA3_0 row that ships beside it (Q from LDS, one K/V batch
per iteration) is a config-table row like the Strix Halo and head-512 rows, so it has no switch either.  The
kill switch for the first (`GGML_CUDA_FA_RDNA4_GQA_STOCK=0`) is in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §33.

Measured on the delivery's own configurations: 2 x R9700 `-sm tensor` q8_0 **+1.1 / +5.7 / +7.0 %** prefill at
depth 0 / 32768 / 81920, 3 x R9700 f16 **+1.7 / +6.2 / +6.6 %**, and **+9.0 %** at the r285 `pp150000` point;
neutral on a 4B head-256 gqa-4, a 35B-A3B head-128 gqa-4 and a Gemma4-31B head-512 gqa-2 model, on decode, and
on a single device; gfx1100 head-256 prefill (the RDNA3_0 row) **+6.3 % at 32768 and +11.3 % at 81920**.  Details:
`patches/README.md` block 05; rules: `INVARIANTS.md` r372.

---

## 34. Upstream's RDNA few-row MMQ WMMA — RESTORED for the 9..16-column class in r584 (block 0007)

Nothing to opt in to or tune: since r584 the RDNA WMMA few-row kernel serves the **9..16-column class** on
RDNA3/RDNA4 (default on; W=1..8 stays on the single MMVQ arm), and the retired diagnostic
`GGML_CUDA_MMQ_FEW_WMMA` remains **not read**.  The change, measurements, gate note and the r531 removal history
are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §34 (`§34.3` current state).  The delivery's own W=1..8 band — MMVQ/MMQ,
plus the opt-in `--wmma-verify` family (`ENVIRONMENT.md` §17) — is unchanged.

---

## Maintaining this file

The tables are derived from the code, so re-derive rather than trust them after a block change:

```bash
# every variable the delivery adds or repoints, with the idiom used
for f in patches/*.patch; do
  grep -hoE '(getenv|env_int|env_str|GGML_ENV_STR|ggml_cuda_ar_env_u64|ggml_cuda_env_flag|qsa_env_tokens) *\( *"[A-Z][A-Z0-9_]+"' "$f"
done | grep -oE '"[A-Z0-9_]+"' | tr -d '"' | sort -u
```

Then grep the tree for each name's usage and add it to the right file: a feature you can turn **on** or a value
you can set goes here; a switch that only turns a default-on feature **off**, or a diagnostic, goes to
[`DIAGNOSTIC.md`](DIAGNOSTIC.md).  **Do not** classify by name alone: `*_DISABLE_*` is not consistently
value-gated, and `*_FUSE_*` changed from opt-in to kill-switch.  Give each new variable its **default** and its
**class**, plus a line in the relevant block's `patches/README.md` note — and follow the repo's convention:
default-on if it helps, with the variable as the kill-switch that restores the old behaviour; default-off only
for a known-risky correctness workaround.

## 35. The GDN rollback engine (`LLAMA_RS_REPLAY`, `LLAMA_RS_MOVED_OUT_ROLLBACK`) — two diagnostic arms, not end-user variables

`LLAMA_RS_REPLAY` is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §35, **not here**: it selects upstream's
replay engine over the delivery's default snapshot rollback for an A/B measurement, it is default-off, and
nothing a user configures depends on it.  The same section carries `LLAMA_RS_MOVED_OUT_ROLLBACK` (r412), the
snapshot engine's own moved-cell rollback bound: it is the arm that *reproduces* the r400..r411 defect and it is
**on by default**, so no user needs to set it either — a run that sets it to `0` is deliberately degrading the
result.  This section exists only because the two catalogues share section numbers; it carries no end-user
variable.

## 36. The MoE amax rescaling (`LLAMA_MOE_AMAX_SKIP`) — a diagnostic arm, not an end-user variable

`LLAMA_MOE_AMAX_SKIP` is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §36, **not here**: it switches the routed
down projection off the F16 amax rescale onto the BF16 activation path, which is a numerics change used to
attribute a difference to that rescale. It is default-unset (the rescaling is ON) and nothing a user configures
depends on it; it also changes which `-sm` modes an amax architecture can take. This section exists only because
the two catalogues share section numbers; it carries no end-user variable.

## 37. (pointer) `GGML_CUDA_MMQ_FEW_WMMA` — RETIRED diagnostic, not an end-user variable

`GGML_CUDA_MMQ_FEW_WMMA` is **not read** since r531: the RDNA few-row MMQ WMMA arm it selected was deleted with the
variable (`DIAGNOSTIC.md` §34.2, `INVARIANTS.md` r531), and the r584 restoration of the 9..16-column class is
default-on without recreating it (`§34.3`), so a leftover export is ignored.  This section exists only because the
two catalogues share section numbers; it carries no end-user variable.

## 38. (pointer) `MOE_GATHER_MASK_FINE` — a diagnostic arm, not an end-user variable

`MOE_GATHER_MASK_FINE` is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §38 (and its row in §2): it selects the
memory type of the MoE gather's used-expert bitmap, which is the issue #398 correctness fix on gfx1201 + Windows.
It is default-on because it is a fix, and it costs nothing where the problem does not appear (the fine-grained
allocation is ordinary VRAM on gfx1201 + Linux). This section exists only because the two catalogues share section
numbers; it carries no end-user variable.

## 39. (pointer) the gemma4 decode-fusion kill switches — not end-user variables

`GGML_CUDA_FUSE_NORM3`, `GGML_CUDA_ROPE_QK_PAIR_SKIP_PLAIN` (r411) and `GGML_CUDA_FUSE_NORM_HUB`,
`GGML_CUDA_QK_DEFER_PLAIN`, `GGML_CUDA_QK_PAIR_VNORM`, `GGML_CUDA_FUSE_NORM4` (r428) are catalogued in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §39, together with their census variables (`GGML_CUDA_FUSE_NORM3_CENSUS`,
`GGML_CUDA_QK_PAIR_CENSUS`, `GGML_CUDA_FUSE_NORM_HUB_CENSUS`, `GGML_CUDA_FUSE_NORM4_CENSUS`): they are the A/B and
bisect arms of the default-on gemma4 decode fusions (block `0011`), and they exist only to turn a beneficial default
**off** (or to force the r428 ones **on** on an arch whose last-bit contraction nobody has compared).  There is no
end-user variable here — the fusions are on, they are bit-identical to the launches they replace, and a consumer never
needs to set either.  This section exists only because the two catalogues share section numbers.

## 40. (pointer) `GGML_CUDA_MMVQ_SCALE_FOLD` — a kill switch, not an end-user variable

Catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §40: it turns **off** the NVFP4 weight-scale fold — the r415 plain
MMVQ epilogue (block `0001`), which removes one `ggml_cuda_op_mul_mat_scale` launch per scaled one-token matmul, and
the r491 gate+up pair threading (block `0011`), which folds a scaled pair's two MMVQ launches, the GLU and the scale
pass into one.  Both are bit-identical to the chain they replace.  It exists only to disable a beneficial default, so
a consumer never sets it.  This section exists only because the two catalogues share section numbers.

## 41. (pointer) `GGML_CUDA_L2_CLIP_KV` — a kill switch, not an end-user variable

Catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §41, with its `GGML_CUDA_FUSE_TRACE` census line: it turns **off** the
r415 Inkling 2 fusion that writes the K and V cache rows from the `l2_clip` kernel (kernel in block `0007`, matcher
in `0011`), removing two `SET_ROWS` launches per layer.  It is bit-identical to the launches it replaces, so it stays
on and a consumer never sets it.  This section exists only because the two catalogues share section numbers.

## 42. (pointer) `LLAMA_LAYER_WEIGHTS` — a kill switch, not an end-user variable

Catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §42: it restores the pre-r427 layer-split placement, which counted every
KV cache slot as its own layer.  A model that repeats a layer set over shared weights (`inkling2_loop`, `nanbeige`,
`metis16`) then puts every weight on the card that received the low half of the slots.  Every architecture that visits
each layer once is unaffected by either arm, and the variable is read once at model load.  This section exists only
because the two catalogues share section numbers.

## 43. (pointer) the r430 Inkling decode switches — diagnostics, not end-user variables

Catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §43: `GGML_CUDA_DEPTH_MIX_PRE` (unset = on for RDNA3_0/RDNA3_5/RDNA4,
`=1` every arch, `=0` off), `GGML_CUDA_LOOP_CTRL_MSG_VIEW`, `GGML_CUDA_FUSE_FILL_PAD` (RDNA3_0-only
`GGML_MMVQ_RDNA3_TWO_ROWS`, `GGML_CUDA_RDNA3_WAVE_PAD`).  Every one of them disables a default-on, bit-identical
decode item (or forces the depth mix onto an arch whose default is off), so none is needed to run the delivery; the
censuses (`GGML_CUDA_FUSE_TRACE`, `GGML_MMVQ_RDNA3_TWO_ROWS_TRACE`, `GGML_CUDA_GRID_STALL_PAD_DEBUG`) are what proves
an arm took one.  This section exists only because the two catalogues share section numbers.

## 44. (pointer) the r437 GDN replay-decode kill switches — diagnostics, not end-user variables

Catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §44: `GGML_CUDA_GDN_CONV_REPLAY` (unset = on; `=0` restores the
unfused replay CONCAT chain) and `GGML_CUDA_FUSE_GET_ROWS_BATCH` (unset = on; `=0` restores one `k_get_rows_float`
launch per gather).  Both disable a **bit-identical** item (the conv-over-replay-CONCAT fold — together with `x` as
a row view of a merged qkv+z projection — and the batched pending-input gathers), so neither is needed to run the
delivery; the `GGML_CUDA_FUSE_TRACE` / `GGML_CUDA_CONV_DEBUG` censuses are what prove an arm took one.  This section
exists only because the two catalogues share section numbers.

## 45. (pointer) the r441 qwen4exp decode folds — diagnostics, not end-user variables

Every variable this section would carry is a kill switch, a test hook or a census
(`GGML_CUDA_PLE_CONV_FROM_CONCAT`, `GGML_CUDA_PLE_CONV_MIN_T`, `GGML_CUDA_FUSE_HC_SHEXP_GATE`,
`GGML_CUDA_HC_SHEXP_LOG`, `GGML_CUDA_FUSE_GATE_BETA_MERGED`, and the BF16 arm's lines under the existing
`GGML_CUDA_HC_UP_CENSUS`): they exist to disable a default-on fusion, to restore the pre-r441 matcher, or to prove
an arm is not vacuous.  Nothing here is needed to *run* the delivery, so the catalogue entry is
[`DIAGNOSTIC.md` §45](DIAGNOSTIC.md#45-the-qwen4exp-decode-folds) — read that before changing a default.

## 47. (pointer) `LLAMA_PIPELINE_PREFILL_REUSE` — the A/B for the pipeline-prefill reuse skip, not an end-user variable

The reuse skip is **default-on** and needs no variable to run: with `cparams.pipeline_parallel` (a multi-device
`-sm layer` split) a prefill ubatch wider than 65 tokens no longer reuses the previous graph, because the reuse
branch's `ggml_backend_sched_synchronize` drains every device between chunks.  `LLAMA_PIPELINE_PREFILL_REUSE=1`
*restores* the old behaviour for an A/B or a bisect, so the catalogue entry is
[`DIAGNOSTIC.md` §47](DIAGNOSTIC.md#47-the-pipeline-prefill-reuse-skip-llama_pipeline_prefill_reuse--block-0012-r456).

## 48. `LLAMA_QSA_PREFILL_POOL` — the qwen4exp derived indexer pool's prefill arm (OPT-IN, default off)

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_QSA_PREFILL_POOL` | **off** | opt-in (compute-buffer / deep-context scaling) | fill the per-layer derived indexer pool incrementally during a **single-stream prefill** (`ggml_indexer_fill` over the newly completed blocks, with a monotonicity/contiguity guard that falls back to a full `[0, n_bid)` refill for 2D/ranked/multi-sequence/out-of-order batches) instead of rebuilding `mean -> rms_norm -> rope_multi` over every block of the cache on every chunk. |

**Why it is off by default — and why that reason has changed (r462).**  It was made an opt-in at the r456 review
because the pool was **not an exact fallback** for the per-op chain it replaces, and the delivery's prefill-logit
limit is 0.005 mean KLD: measured on Qwen4-35B-A3B Q8_0 at `--ctx 8192 --chunks 10` (wikitext, 3 devices), **f16
0.004038 / 98.325 %**, **bf16 0.005485 / 97.499 %**, **q8_0 0.006066 / 97.363 %** against
`LLAMA_QSA_PREFILL_POOL=0`, so two of the three cache types failed the gate.  It was not the incremental range (a
forced full refill each step read the identical number), not a delivery fusion (`GGML_CUDA_DISABLE_FUSION=1` on both
arms: 0.003834) and not the hipBLASLt lottery (pinned: 0.006457); it was `indexer_fill_kernel`'s pass 1-3 arithmetic
**compiled with FMA contraction**, while `ggml_rope_multi` in `rope.cu` is not (`INVARIANTS.md` r456, `TODO` #459).
**r462 closed that**: the rotation sites in `indexer_fill_kernel` and `indexer_score_kernel` now scope `rope.cu`'s
`#pragma clang fp contract(off)`, and the arm is **bit-identical to the chain** -- mean KLD **-0.000000 /
same-top-p 100.000 %** at f16 and **0.000000 / 100.000 %** at q8_0 (`--ctx 4096 --chunks 2 --device 0,1,2
-sm tensor -ncmoe 48`, `gate-prefill-logits.sh --ab "LLAMA_QSA_PREFILL_POOL=0" --candidate-env
"LLAMA_QSA_PREFILL_POOL=1"`), with `test-backend-ops -o INDEXER_FILL`'s chain cases at `err = 0`.  It stays OFF
because what it buys is the **-563 MiB** compute buffer (2 cards) and `O(ubatch)` instead of `O(n_kv)` indexer work at
1M ctx, at a throughput of nil on the delivery's shapes (63k `-sm layer`: **5931.5** t/s without the pool, **5967.3**
with it; 16k `-sm tensor`: 4541.1 vs 4510.3) -- a memory opt-in, not a speed one.  Flipping it to default-on is a
maintainer decision with that KLD evidence behind it; the pool's **decode** arm is separately default-on under
`GGML_CUDA_QSA_INDEXER_CACHE`.

## 49. (pointer) the r465 Qwen4-35B-A3B GDN decode / verify folds — diagnostics, not end-user variables

The five qwen4exp launch folds of r465 (the conv norm hold, the conv + merged `ssm_beta_alpha` gate / beta one
launch, the GDN output norm from the GDN launch, the verify-width strided `z`, and the row-split `concat_non_cont`)
are default-on and change no token, so their six variables are kill switches, a census and A/B arms, not opt-ins: the
catalogue, the defaults and the measurements are
[`DIAGNOSTIC.md` §49](DIAGNOSTIC.md#49-the-qwen4-35b-a3b-gdn-decode--verify-folds-the-conv--merged-gate--beta-in-one-launch-the-output-norm-from-the-gdn-launch-the-verify-width-z-stride-and-the-row-split-concat-ggml_cuda_gdn_conv_norm_hold-ggml_cuda_fuse_gdn_conv_gate_beta-ggml_cuda_fuse_gdn_ng-ggml_cuda_gdn_ng_log-ggml_cuda_gdn_norm_gate_zstride-ggml_cuda_concat_split--blocks-0007--0011--0012-r465).

## 50. The load-time model scan — the two opt-ins and the trust pin (block `0018`, r469; opt-in since r472)

**Not needed to run the delivery**: both scans change no token and are **off by default** (they were default-on from
r469 to r470, and a heuristic that could refuse a production template made that wrong -- issue #468).  Turn on the half
you want; a consumer who sets nothing is where r463 was.

| variable | default | what it does |
|---|---|---|
| `LLAMA_ARG_MODEL_SCAN` / `--model-scan`, `--no-model-scan` | off | scan the **model files** (the model, every split, an mmproj, caller-given metadata) for data a GGUF loader never reads -- an appended payload, non-zero padding, encoded metadata -- and refuse one that has it.  Does **not** scan a chat template (that is the next row). |
| `LLAMA_ARG_CHAT_TEMPLATE_SCAN` / `--chat-template-scan`, `--no-chat-template-scan` | off | scan the **chat template** (the model's, or `--chat-template` / `--chat-template-file`) for commands and hidden instructions.  A model-supplied template is refused on any finding; a template YOU supply only on an unambiguous one (a command, a download, a decoder, a script URL, an encoded blob, a sandbox escape) and is merely warned about the heuristic half (text that depends on the words of a message), because agentic templates add retry hints on purpose. |
| `LLAMA_ARG_CHAT_TEMPLATE_TRUST` / `--chat-template-trust SHA256[,...]` | unset | skip the template scan for a template whose exact bytes you have reviewed -- **both halves**, the source scan and the rendering probe (r481, issue #478).  The census at `-lv 4` prints the sha256, and for `--chat-template-file` it is the sha of the file's bytes, so `sha256sum` reproduces it.  Repeatable or comma-separated, case-insensitive hex, a `sha256:` prefix is accepted. |

The rules, the census lines, what a refusal says, what is **not** scanned and the measurements are
[`DIAGNOSTIC.md` §50](DIAGNOSTIC.md); the gate is `scripts/gate-model-scan.sh` (gate 64).

## 51. (pointer) the Meta split-state pre-warm walk — diagnostics, not end-user variables

`GGML_META_SS_SCRATCH` and `GGML_META_SS_VERIFY` only A/B the walk's arena and recompute every cache hit to catch a
stale entry; neither is needed to run the delivery and neither changes a result.  Their catalogue entries, what a
stale entry means and the r470 bound they verify are
[`DIAGNOSTIC.md` §51](DIAGNOSTIC.md#51-the-meta-split-state-pre-warm-walk-ggml_meta_ss_scratch-ggml_meta_ss_verify--block-0012-r470).

## 52. (pointer) the Q8_0 hc mixer's launch pipelining (`GGML_CUDA_HC_MIX_PIPE`) — a diagnostic, not an end-user variable

`GGML_CUDA_HC_MIX_PIPE=0` stands down the RDNA3_0/RDNA4 launch pipelining of the Qwen4-35B-A3B (qwen4exp) fused hc
mixer, and its census field set is documented with the other kill switches and censuses in `DIAGNOSTIC.md` §52.
Nothing in this section is needed to run the delivery: the feature is on by default, bit-identical, and the switch
exists only to disable it for an A/B, a bisect or a report.

## 53. (pointer) the routed-expert k-quant GEMMs, the Q5_0/Q8_0 extension, and the opt-in IQ/Q2_0 extension — diagnostics, not end-user variables

The RDNA4 routed-expert GEMMs for Q4_K / Q5_K / Q6_K are now served by the **exact-int32 INT8-WMMA path** default
ON since r565 (`mmq-moe-kq-f16.cu`): same Q8_1 quantization, integer weight codes and MMQ accumulation order, so it is
bit-identical to the exact chain (confident Qwen4 UD-Q4_K_XL and all-Q6_K Qwen3.6-35B-A3B points: 0.000000 / 100.000 %
vs the chain; +5.3 % / +4.9 % pp512/pp2048 over the r564 exact chain).  `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` restores
stock routed MMQ for all k-quants.  The f16 variant that was default-on at r494 is not bit-identical, and **since r555
it is opt-in (`GGML_CUDA_MOE_KQ_F16=1`, default off; **RDNA4-only reach** — the switch is inert on gfx1100/gfx1151, where non-IQ routed experts keep stock MMQ and IQ4_NL/IQ4_XS use the exact gfx11 routed path)**: its confident-point exact-fallback A/B reads mean KLD 0.007674 /
same-top-p 97.434 % on Qwen4-35B-A3B UD-Q4_K_XL and 0.020436 / 97.886 % on the all-Q6_K Qwen3.6-35B-A3B point, over
the 0.005 / 98.0 % limits, so a path over the limits is not a default (its product is still closer to the BF16/f32
reference than int8 — 0.015559 vs 0.016493 KLD against a BF16 base — and the opt-in arm keeps the fused
gate+up+SwiGLU, measured +8.8 % pp512 / +8.6 % pp2048 at 2 devices in its r555 record).  The IQ / Q2_0 routed-expert
layouts (`IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS` / `IQ4_NL` / `Q2_0`) have **two** paths: since r516 (contributor
PR #499) the default is an exact-integer Q8_1 x integer code INT8-WMMA path (`mmq-moe-kq-f16.cu`), bit-identical to
stock MMQ on the prefill-logit gate and a measured prefill win (+24.6 % pp4096 at `-ub 512`, +9.7 % at `-ub 2048` on
`Qwen3.8-Flash-Next IQ3_S`, decode flat), disabled only by `GGML_CUDA_MOE_KQ_I8_IQ=0` and (since r555) independent of
`GGML_CUDA_MOE_KQ_F16`; the r505 opt-in f16 IQ arm (`GGML_CUDA_MOE_KQ_F16_IQ=1`, contributor PR #495) is still
selectable and still off by default because it costs mean KLD **0.0229** / 96.2 % same-top-p against the int8 arm,
over the delivery's 0.005 / 98.0 % limit (MMQ keeps the IQ codes exact and quantises only the activation; that kernel
rounds both the dequantized weight and the activation to f16).  With `GGML_CUDA_MOE_KQ_F16_IQ` unset the r505 arm
never runs, and disabling all routed-expert WMMA takes `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` (k-quant exact path) and
`GGML_CUDA_MOE_KQ_I8_IQ=0` (IQ/Q2_0 exact path); `GGML_CUDA_MOE_KQ_F16=0` is its default and does not disable the
exact paths.  Since r645 (contributor PR #649) the same exact-integer INT8-WMMA path also serves routed `Q5_0` and
`Q8_0` experts (standalone `MUL_MAT_ID` and the fused gate+up+SwiGLU, J=32/J=64), bit-identical to stock MMQ
(0.000000 / 100.000 % on Qwen3.6-35B-A3B Q8_0 and a Q5_0-quantised Ling 3.0 tiny) and a measured prefill win
(+8.8 % pp2048 on the Ling Q5_0 file, +7.0 % pp2048 on Qwen3.6-35B-A3B Q8_0, decode flat).  It is on by default on
RDNA4 behind its own kill switch `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` (and honours `GGML_CUDA_MOE_KQ_F16_GLU=0` /
`GGML_CUDA_MOE_KQ_F16_J64=0`); with it set, disabling all routed-expert WMMA takes
`GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`, `GGML_CUDA_MOE_KQ_I8_IQ=0` and `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0`.
Their kill switches, the bit-for-bit checker and the census are documented in `DIAGNOSTIC.md` §53.
Nothing in this section is needed to run the delivery.

## 54. (pointer) the RDNA4 dense K-quant large-batch route — a diagnostic, not an end-user variable

From `ne11 >= 1536` a dense `Q4_K` / `Q6_K` prefill GEMM on RDNA4 dequantizes its weight once into BF16 and runs it on
hipBLASLt instead of MMQ (block `0003`, r483).  It is on by default and there is nothing to set: its only switch,
`GGML_CUDA_RDNA4_CUBLAS_KQUANT=0`, exists to disable it for an A/B or a bisect, and `ROCBLAS_USE_HIPBLASLT=0` (the
§44 determinism pin) already does the same.  See `DIAGNOSTIC.md` §54.

## 55. (pointer) the GDN prefill conv + norm wave form — a diagnostic, not an end-user variable

In a prefill ubatch the GDN conv writes its output and the folded q / k l2 norm pair with one wave per 128-channel
group and no block barrier instead of one thread per channel with two barriers per token (block `0005`, r489,
contributor PR #480).  Every output is bit-identical, it is on by default on RDNA, and there is nothing to set: its only
switch, `GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE=0`, exists to disable it for an A/B or a bisect, and
`GGML_CUDA_FUSE_GDN_CONV_NORM_WAVE_CENSUS=1` prints the shapes it takes at `-lv 4`.  See `DIAGNOSTIC.md` §55.

## 56. (pointer) an INTEGRATED device as a secondary rank of a row split — a refusal with an override, not an end-user variable

A `-sm tensor` split whose second-or-later device is an INTEGRATED (APU) device of an AMD architecture this
delivery does not validate is refused at model load (block `0012`, r490, TODO #455) -- gfx1151, the delivery's
validated APU, and any device without an AMD arch token are unaffected: that shape faults inside a split-prefill `mul_mat_q` on the APU rank on the box that
exposed it.  The refusal names its alternatives (`-sm layer`, the reorder) and its override,
`LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED` (set = run the shape anyway, with a load-time warning), which exists for an A/B
arm and the gate, not for a supported configuration.  No end-user tuning lives here: an integrated device is not in
this delivery's validated set.  See `DIAGNOSTIC.md` §56.

## 57. (pointer) `GGML_CUDA_USE_COUNT_INDEX` — a bisect arm and an oracle, not an end-user variable

Catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §57: the r492 per-graph reader-count index the fusion matchers read
instead of walking the graph per count (block `0011`), which cuts the dispatcher's host time on a 64-layer hybrid by a
third and moves no number.  `=0` restores the walk (the A/B) and `=2` answers both ways and aborts on a disagreement
(the decision-equivalence oracle).  A consumer never sets it.  This section exists only because the two catalogues
share section numbers.

## 58. The cuBLAS residency knobs — how much device memory the ROCm GEMM libraries may hold per context (block `0001`, r496)

A cuBLAS handle is created lazily, per CUDA **context** (not per process), by the first GEMM that reaches the
library, and everything it pulls in stays for the life of that context.  Measured on gfx1201 with
`archive/work/vram-headroom-audit/hipalloc-trace.so` in the shape of GitHub issue #485 (a vision model plus a text model, i.e.
the mtmd clip context and the text context), per context:

| what | before r496 | default since r496 | who owns it |
|---|---:|---:|---|
| rocBLAS's own device memory | 32 MiB | **8 MiB** | `GGML_CUDA_ROCBLAS_DEVMEM_MIB` |
| hipBLASLt's internal buffers (25 + 8) | 33 MiB | 33 MiB | not controllable |
| llama.cpp's `cublasSetWorkspace` buffer | 32 MiB | **8 MiB** | `GGML_CUDA_CUBLAS_WS_MIB` |
| **per context** | **97 MiB** | **49 MiB** | |

Two contexts therefore cost 132 MiB instead of 194, and the **whole saving scales with the device count**: every
device that reaches cuBLAS creates its own handle and its own workspace, so a 2-device split pays twice, a 3-device
split three times (`-sm tensor` and `-sm layer` alike -- whichever device a GEMM lands on pays for it).  Nothing is
paid at all on a run whose GEMMs all stay in the delivery's own kernels: a text-only Qwen4-35B-A3B Q8_0 / IQ3_XXS
arm reaches cuBLAS zero times, and it is the vision tower's f16/bf16 GEMMs (and any weight type the in-house kernels
decline) that pull the libraries in.

Both values are **default-on tuning**, measured value-neutral: the same greedy text and the same cublas-heavy encode
time at 8 MiB as at 32 (gfx1201 and gfx1151/GTT), and a prefill-logit point that reaches the RDNA4 dense
`Q4_K`/`Q6_K` hipBLASLt route reads mean KLD `0.000000` / same-top-p `100.000 %` between the two -- i.e. the smaller
workspace did not change a single GEMM's kernel on ROCm 10.2.

| variable | default | what it does |
|---|---|---|
| `GGML_CUDA_CUBLAS_WS_MIB` | `8` | the `cublasSetWorkspace` buffer llama.cpp hands rocBLAS, per (device, stream).  `0` hands it none (rocBLAS then uses only its own device memory).  Raise it if a future ROCm line picks a workspace-hungry kernel at 8 (then A/B the text: a bigger workspace can select a **different** kernel, which is a numerics question, not only a memory one) |
| `GGML_CUDA_ROCBLAS_DEVMEM_MIB` | `8` | exported as `ROCBLAS_DEVICE_MEMORY_SIZE` from the backend's init, for every context of the process.  A value **you** export yourself always wins; `0` leaves rocBLAS alone (its own default is 32 MiB).  This is the switch to raise if a large GEMM on another ROCm line prefers the split-K kernels that want the scratch |

Both are read once, at the first GEMM of the process.  `ROCBLAS_DEVICE_MEMORY_SIZE` is rocBLAS's own variable --
documented here only because the delivery sets its default.  The verification is
`scripts/gate-cublas-residency.sh` (gate 66); the kill switches and the before/after census are
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §58.

## 59. (pointer) the Q6_K hc-up fused mixer, the DSV4 HC pre/post ops and the RDNA3_0 Q6_K short-K mmvq block — diagnostics, not end-user variables

`LLAMA_HC_MIX_Q6K`, `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K`, `GGML_CUDA_HC_POST_RMS` (and its `_DEBUG` census),
`GGML_CUDA_HC_UP_CENSUS=1` and the `w_up=` field are kill-switches and diagnostics, not end-user tuning.  Since r564
the fused Q6_K hc mixer is bit-identical to the unfused chain on gfx1201/gfx1100/gfx1151 (0.000000 / 100.000 %
default vs `LLAMA_HC_MIX_Q6K=0`) and remains default ON, with `=0` the exact chain fallback; since r567/A2 the
Q8_0-up fused hc mixer is bit-identical to the chain too (`LLAMA_FUSED_HC_MIX=0` the chain fallback; the old Q8_0
A/B knobs restore the previous divergent kernels for evidence), and since r566 the DSV4
`HC_PRE`/`_POST` ops and the `HC_POST_RMS` fusion are bit-identical to the chain on every reaching class/split too
(0.000000 / 100.000 % default/PRE/POST, `dsv4_pre_op`/`dsv4_post_op` hard arms), and `GGML_CUDA_HC_POST_RMS=0` is
the unfused three-op chain.  The opt-in `GGML_CUDA_MMB_HC16=1` BF16 producer-slot arm remains a separate numerics
arm (0.015575 / 95.259 %) and stays off by default.  The 3-arch KLD/tg128 matrix, the r514 numeric-arm history,
the DSV4 exactness table and the short-K block are [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §59.

## 60. (pointer) the CPU multimodal-projector file mapping — a kill switch, not an end-user variable

`MTMD_MMAP` (default on; `=0` restores the read path) is a kill switch and A/B arm for the block `0018` CPU
projector file mapping.  The mechanism, the mapping log line, the measured RssAnon/RssFile delta and
`scripts/gate-mtmd-mmap.sh` (gate 69) are [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §60.

## 61. The two-lane prefill (block `0019`, r535) — `--two-lane-prefill` / `-tlp`

**Off by default; enable with the command-line option `--two-lane-prefill` (short `-tlp`).**  The old
`LLAMA_PREFILL_LANES` env var is retired.  The option runs consecutive prefill ubatches on two backend schedulers
with interleaved splits.  It is eligible only on a `-sm layer` split with >= 2 non-CPU backends, no pipeline
parallelism (e.g. any `-ot` override), a target context (never a draft) and no cache-managed routed-expert
tier (`-ncmoe` / `-lme` / `--host-experts` / `--moe-cache-mib`); when requested on any other layout it prints
`--two-lane-prefill (-tlp) ignored (...)` to stderr and stays single-lane.

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_LANES_SPLIT_MIN` | `1024` | tuning (value) | Minimum batch size in tokens for the sub-ubatch split; `0` disables the split (whole-ubatch pairing only).  The split is gated exactly like the pair.  Only read when the option is on. |
| `LLAMA_LANES_SPLIT_FRAC` | `0.55` | tuning (value) | Fraction of the batch the first sub-ubatch takes (clamped to [0.1, 0.9], rounded up to 64).  Only read when the option is on. |

*The diagnostics and A/B arms for this section are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §61; the option's help is
in the generated `tools/{cli,server,completion}/README.md`.*

## 62. (pointer) the GDN MTP verify-step launch folds — diagnostics, not end-user variables

`GGML_CUDA_GDN_CONV_REPLAY_WIN`, `GGML_CUDA_GDN_CONV_REPLAY_TAIL`, `GGML_CUDA_GDN_CONV_REPLAY_ROW`,
`GGML_CUDA_GDN_FRONT_GB`, `GGML_CUDA_GDN_FRONT_Q8GB`, `GGML_CUDA_GDN_FRONT_Q8GB_ROWS`,
`GGML_CUDA_GDN_FRONT_GB_ROWS`, `GGML_CUDA_GDN_NG_REPLAY`, `GGML_CUDA_GDN_CONV_REPLAY_ROW_LOG` and
`GGML_CUDA_GDN_FRONT_GB_LOG` are kill-switches and censuses for the r538 GDN MTP verify-step folds, not
end-user tuning.  They are [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §62; gate 70 is
`scripts/gate-gdn-verify-folds.sh`.

## 63. (pointer) the server text-reuse splice — a kill switch, not an end-user variable

`LLAMA_SERVER_TEXT_REUSE` (default on; `=0` restores token-prefix-only matching) is the A/B kill switch for the
block `0016` cached-token splice that keeps a warm re-sent turn reusable when it is re-tokenized differently.  The
mechanism, scope and gate 71 (`scripts/gate-server-text-reuse.sh`) are [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §63.


## 64. NemoChonk tensor split and decode folds (blocks `0000`/`0003`/`0005`/`0006`/`0007`/`0010`/`0011`/`0012`/`0016`, r591)

The NemoChonk `-sm tensor` split and its decode folds add one tuning value here; the kill-switches,
A/B arms and diagnostic censuses are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §64.  **r696** extends the exact decode/prefill
folds to RDNA3/RDNA3.5 with all existing kill switches kept (no new variable; exact row `r696-nemochonk-i4-rdna3`).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMVF_STALL_PAD` | `8` | tuning (value) | Padding block rows added to a `mul_mat_vec_f` launch on RDNA4 when `ggml_cuda_grid_stall_pad()` fires (the gfx1201 dispatch-stall workaround, §7.4).  `8` is the measured clean pad for a 513-block 512-row F32 router GEMV; `1` restores the old one-block pad; `0` disables this site (no pad at `mul_mat_vec_f`; `GGML_CUDA_GRID_STALL_PAD=0` still disables every site).  Inert off RDNA4 unless `GGML_CUDA_GRID_STALL_PAD=1` forces the helper on. |

## 65. (pointer) the MoE identity no-split scheduler collapse — a kill switch, not an end-user variable

`GGML_SCHED_MOE_IDENTITY_NOSPLIT` (default on; `=0` restores the normal split input copy and per-layer split
boundaries on `-sm layer` and `-sm tensor`) and the `GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK` diagnostic are the
switches for the block `0012`/`0016`/`0019` MoE identity no-split collapse.  The mechanism (including the
all-or-nothing Meta tensor-split query and fused-table decline), safety fallbacks and `-lv 4` census are
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §65.

## 66. (pointer) RDNA few-waves matmul occupancy — a kill switch, not an end-user variable

Catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §66: `GGML_CUDA_RDNA_FEW_WAVES` (unset/1 on; `0` restores the
default-occupancy few-row WMMA and Q4_K MMVQ kernels and also disables the r640 verify-step matmul arms in §67)
and `GGML_CUDA_RDNA_FEW_WAVES_LOG` (presence-only census, now also printing `mmq_few_multi` on
RDNA3_0/RDNA4 and `mmvq_q4k_x2_half` on RDNA3_0).  The WMMA arm covers RDNA3_0/RDNA3_5/RDNA4; the Q4_K MMVQ 6-wave copy is RDNA3_0 only.
Both are bit-identical codegen changes, so `=0` is a diagnostic/A-B arm, never needed to run the delivery.

## 67. (pointer) RDNA verify-step savings and derived FA bitmap reuse — a kill switch, not an end-user variable

Catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §67: `GGML_CUDA_MMQ_FEW_MULTI` (RDNA3_0/RDNA4 few-row WMMA multi-matmul
launch since r690; **RDNA3_5 admitted since r696** — gfx1151 W16 logs `mmq_few_multi`, text identical, op matrix 229/229, gate 85 updated), `GGML_CUDA_MMVQ_X2_HALF` (RDNA3_0 Q4_K MMVQ repacked activation at 7..8 columns: 27M-weight floor at 8 columns, 48M at 7 since r678) and
`GGML_CUDA_FA_KQ_DERIVED_REUSE` (derived FA kq bitmap shared across layers on all arches).  All three are default
on and bit-identical; `=0` is the diagnostic/A-B arm, also disabled by `GGML_CUDA_RDNA_FEW_WAVES=0` for the two
matmul arms, and never needed to run the delivery.


## 68. Multimodal-projector host weights (`--mmproj-host-weights`, block `0018`, r641)

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_ARG_MMPROJ_HOST_WEIGHTS` / `--mmproj-host-weights`, `--no-mmproj-host-weights` | off | option | Keep the multimodal projector's large weight tensors (>= 256 KiB) in the device's pinned host buffer type (`ggml_backend_dev_host_buffer_type`) while the encoder still runs on the GPU. On a discrete GPU the scheduler uploads them through its staging pipeline; on an integrated GPU the device reads the host buffer directly. Norms and biases stay on the device, so layer norms remain fused. Off by default because a full GPU offload is faster when VRAM is available and a small projector's upload buffers can cost more VRAM than its weights; with `--no-mmproj-offload` it is a no-op. `-lv 4` logs `load_tensors: ... <N> MiB in <K> large weight tensors kept in <...Host> (uploaded by the scheduler)` and `mtmd_context: host weights enabled on ... (integrated|discrete): ...`. Gate: `scripts/gate-mmproj-host-weights.sh` (gate 86); mechanism and records in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §68 and `patches/README.md` 261225.023. |

## 69. CPU-miss MoE expert pool (`MOE_CPU_MISS_POOL`, blocks `0001`/`0012`/`0016`, r642 + hardening r648 + validation r662; **opt-in, default OFF**)

Contributor PR #645 (`@zhq445078388`, `register`); hardening PR #657 (r648, `register`).  An
AVX2/scalar host worker pool computes a share of host-expert MoE misses through a `< 64 KiB` mapped
doorbell page while the GPU computes the resident/hit experts; supported quant types are Q4_K, Q6_K,
Q8_0, IQ3_S and IQ2_S.  **Default OFF** (unset or `0`): the feature is inert unless enabled.  The
maintainer's decision (2026-12-27) keeps it opt-in default OFF even after the Linux validation matrix
(`benchmarks/2026-12-27-todo501-moe-cpu-pool-linux-validation.md`, `INVARIANTS.md` r662): when active,
the CPU kernels use their own arithmetic, so **greedy purity is not guaranteed while active**
(`GREEDY-PURITY.md` §130); the reaching prefill-logit point is 0.001368 / 98.413 % (base PPL 7.7226),
not exact, and the active greedy/MTP text can differ from the GPU path.  `MOE_CPU_MISS_POOL=auto` uses a time-windowed `us_per_pass` ABBA wall-step
oracle (startup CPU micro-bench, warmup/drift retry, one conservative backoff, periodic reprobe,
high-hit-rate stand-down) and a live mapped `pcie_q16`; pin a share with
`MOE_CPU_MISS_POOL_PCIE_FRAC` for controlled A/B use (this disables the oracle and startup bench).
The pool is discrete-GPU only and stays dormant on unified/GTT arenas, 100% VRAM residency, `>= 99%`
runtime hit rate over `>= 1000` accesses, and low Windows commit headroom.  Since r648 the pool keeps
per-stream doorbell slots (up to 4 streams, further streams fail soft to GPU), invalidates captured
graphs on topology/steady-DMA/fault changes, fences host-pool slot eviction against CPU readers, and
recomputes CPU-delegated rows on the GPU (0-ULP) when a delegated op times out, is invalid or
overflows.  Gate: `scripts/gate-moe-cpu-pool.sh` (gate 87).  **r728 (contributor PR #712):** on concrete `gfx1200`/`gfx1201` the `Q4_K`, `IQ3_S` and `IQ2_S` CPU kernels are bit-identical to the GPU path (the doorbell page is 65152 B, `out_buf` 9984 floats, fused GLU activation runs on the GPU in `wait_acc_kernel` and fails closed on shapes it cannot wave); `Q6_K`/`Q8_0` keep the original CPU kernels and `gfx1100`/`gfx1151` keep the generic route, so the default remains OFF and greedy purity is still not guaranteed for those types/arches.

**r731 (contributor PR #716):** in `auto` mode (no explicit `MOE_CPU_MISS_POOL_PCIE_FRAC`) the device now starts in a dormant pre-gate state (`MOE_CPU_ORACLE_PREGATE_DORMANT`, `pcie_frac == 1.0`): no startup CPU micro-bench, no worker threads, no doorbell producer wake until sustained decode-band cold traffic passes the L2 (GPU-readable cold) or L3 (non-GPU-readable) bounded-influence winsorized Page CUSUM gates and the OS idle-core budget; `MOE_CPU_PREGATE_DISABLE=1` restores the immediate pre-r731 auto oracle.  The pool also tracks exact `n_tok` (including device-remap lag) to isolate prefill batches, budgets active worker threads from host CPU load, lowers dispatcher/helper priority by default, shares one startup micro-bench across lockstep multi-GPU peers and coordinates cross-device probe/stand-down transitions, and forces a true GPU recompute when staged `-1` CPU masks exist without a publish.  Default `MOE_CPU_MISS_POOL` remains **OFF** with zero pool initialization; `MOE_CPU_MISS_POOL=1` (force) keeps the legacy immediate-startup path (the pre-gate is `auto` only).  New `-lv 4` census lines: `moe_cpu_pool: dev N pregate_dormant_init (...)`, `moe_cpu_pool: dev N pregate_admit tier=L2|L3 ...`, the exit line `moe_cpu_pool: pregate_admits=... pregate_cpu_bench_calls=... no_idle_cores_yields=... ext_cpu=... avail_idle_cores=... active_threads=... l2_mib_per_tok=... l3_mib_per_tok=... cum_l2_cold_mib=... cum_l3_cold_mib=... l2_exc=... l3_exc=... tier=...`, and the existing `oracle ...` / `graph invalidated (...)` diagnostics.  The bounded-influence winsorized Page CUSUM uses `K_min = 4` (`per-token cap = H / 4`, with a subnormal guard that falls back to `H` when `H > 0 && H / 4 == 0`).


**r738 (contributor PR #718):** the opt-in pool gains **v8 L3 in-place CPU execution** and **post-DONE async L3->L2 promotion** (default `MOE_CPU_MISS_POOL=0` unchanged, fully inert).  The v8 engine reads eligible pageable host-master expert rows directly on the CPU (Scheme C 15-bit `0x7FFF` L3 sentinel; DIO / graph-capture / `n_slices>0` fail closed) through the doorbell page, with a real `wall_clock64()` `4/8/150 ms` two-stage heartbeat watchdog (page-fault lease; calibrated spin fallback), a fail-closed host sync-rescue at the same safety point (4 B D2H into a lazy `ggml_host_alloc_new` pinned mirror, or mapped-doorbell read on allocation failure) and a dirty-L3 rescue; post-DONE promotion copies a full `[0, host_bytes)` L3 expert into a reserved L2 slot behind a 2-bit 2-hit sketch and a bandwidth/per-token budget.  `MOE_CPU_V8_L3_INPLACE` and `MOE_CPU_V8_PROMOTE` are default-on kill switches in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §69; the v8 L3 pre-gate defaults are `8.0` MiB/tok and `512.0` MiB excess unless the user sets the existing `MOE_CPU_PREGATE_L3_*` variables (their v8 variants are below).  The `-lv 4` exit census adds `moe_cpu_pool: v8 l3_inplace_jobs=... l3_promote_ok=... l3_promote_skip_1hit=... l3_promote_skip_bw=... l3_host_rescues=... l3_fault_latched=...` when any v8 activity occurred.  Gate 87 has v8 L3/promotion/kill-switch/timeout-rescue arms.

**r739 (contributor PR #720):** on concrete `gfx1200`/`gfx1201` the remaining `Q6_K`/`Q8_0` CPU kernels are now also bit-identical to the GPU path (order selectors `moe_cpu_q6k_order`/`moe_cpu_q80_order`, `Q6_K` `n_groups=2` / 16 sublanes, `Q8_0` `n_groups=16` / 2 sublanes, the `16->8->4->2->1` butterfly, fused GLU deferred to the GPU); live parity with the pool active is 0.000001 / 100.000 % on the all-`Q6_K` model and -0.000001 / 100.000 % on the all-`Q8_0` model (pre-fix 0.001158 / 96.825 % and 0.005188 / 98.413 %).  `gfx1100`/`gfx1151` keep the generic route and non-exact arithmetic, and `MOE_CPU_MISS_POOL` remains opt-in default OFF; the r642 reaching point (0.001368 / 98.413 %) is the pre-r728 generic route.

| variable | default | class | what it does |
|---|---|---|---|
| `MOE_CPU_MISS_POOL` | **off** | **opt-in** | Mode: unset/`0`/`off`/`false`/`no` = off (inert); `auto`/`default` = active on overflow with the wall-step ABBA auto oracle and runtime dormancy; `1`/`on`/`true`/`yes` = force ON on overflow (still dormant at 100% VRAM).  Any non-zero integer is force ON; any other non-zero number is ignored.  The `-lv 4` census lines are `moe_cpu_pool: dev N armed (...)`, `moe_cpu_pool: batches=... jobs=... weight_read=... time=... (...) l2_ram=... l2_only=... pcie_frac_updates=... gpu_timeouts=... gpu_overflows=... avx2=...`, and (when non-zero) `l2_fence_fallbacks=... graph_invalidations=...` / `gpu_fallbacks=...`. |
| `MOE_CPU_MISS_POOL_PCIE_FRAC` | auto-calibrated (initial ~0.15-0.25) | tuning | Explicit PCIe DMA share in `[0.0, 1.0]` (clamped); setting it disables the wall-step oracle and startup CPU micro-bench.  `1.0` = DMA-only (feature dormant); `0.0` = CPU for all eligible misses.  Requires `MOE_CPU_MISS_POOL` enabled. |
| `MOE_CPU_MISS_POOL_THREADS` | `min(12, max(1, cores - 1))` | tuning | CPU worker threads (1..256; explicit values above 12 are allowed). |
| `MOE_CPU_MISS_POOL_MIN_COMMIT_MIB` | `2048` | tuning | Minimum pageable-RAM commit headroom floor in MiB (the Windows `GlobalMemoryStatusEx` guard; unknown/`-1` on POSIX leaves it inactive).  `0` disables the guard. |
| `MOE_CPU_MISS_POOL_L2_ONLY` | `1` | tuning | Delegate only misses already resident in the pinned L2/host pool (avoids pageable/NVMe page faults); `0` allows host-master reads. |
| `MOE_CPU_MISS_POOL_DEVREMAP` | `1` | tuning | GPU-side `devremap` deterministic L2-miss partitioning; `0` disables the GPU-side partition (the eager host partition still applies). |
| `MOE_CPU_POOL_LOW_PRIO` | `1` | tuning | Lower the CPU-pool dispatcher and helper worker thread priority (`THREAD_PRIORITY_BELOW_NORMAL` on Windows; `SCHED_BATCH` + `nice 10` on Linux); `0` leaves normal priority.  Applies whenever CPU-pool threads start (requires `MOE_CPU_MISS_POOL` enabled). |
| `MOE_CPU_PREGATE_RESERVE_CORES` | `1` | tuning | `auto` pre-gate: logical host cores reserved for OS/foreground headroom in the idle-core budget (clamped `[0, 256]`).  Inert outside `auto` mode without explicit `PCIE_FRAC`. |
| `MOE_CPU_PREGATE_MIN_IDLE_CORES` | `2` | tuning | `auto` pre-gate: minimum available idle cores required to admit or keep the pool active (clamped `[1, 256]`); below it admission is blocked and two consecutive ~500 ms OS samples yield to `STEADY_DMA_ONLY`. |
| `MOE_CPU_PREGATE_L3_MIN_MIB_PER_TOK` | `16.0` | tuning | `auto` pre-gate `TIER_L3` (non-GPU-readable cold miss) excess-rate baseline in MiB/token; `0` disables the baseline subtraction. |
| `MOE_CPU_PREGATE_L3_MIN_CUM_MIB` | `2048.0` | tuning | `auto` pre-gate `TIER_L3` minimum cumulative decode-band cold volume in MiB required before admission. |
| `MOE_CPU_PREGATE_L3_MIN_GAIN` | `0.03` | tuning | `auto` pre-gate `TIER_L3` minimum wall-step net gain gate in `[0, 1]` (fraction; `0.03` = +3 %). |
| `MOE_CPU_PREGATE_L2_MIN_MIB_PER_TOK` | `64.0` | tuning | `auto` pre-gate `TIER_L2` (GPU-readable PCIe cold miss) excess-rate baseline in MiB/token; `0` disables the baseline subtraction. |
| `MOE_CPU_PREGATE_L2_MIN_CUM_MIB` | `24576.0` | tuning | `auto` pre-gate `TIER_L2` minimum cumulative decode-band cold volume in MiB required before admission. |
| `MOE_CPU_PREGATE_L2_MIN_GAIN` | `0.05` | tuning | `auto` pre-gate `TIER_L2` minimum wall-step net gain gate in `[0, 1]` (fraction; `0.05` = +5 %). |
| `MOE_CPU_PREGATE_L3_EXCESS_MIB` | `1024.0` | tuning | `auto` pre-gate `TIER_L3` winsorized Page CUSUM trigger `H` in MiB (per-token step cap `H/4`; clamped accumulated excess `[0, 2H]`); `0` disables the trigger threshold. |
| `MOE_CPU_PREGATE_L2_EXCESS_MIB` | `4096.0` | tuning | `auto` pre-gate `TIER_L2` winsorized Page CUSUM trigger `H` in MiB (per-token step cap `H/4`; clamped accumulated excess `[0, 2H]`); `0` disables the trigger threshold. |
| `MOE_V8_PROMOTE_MAX_GBPS` | `8.0` | tuning | v8 post-DONE async L3->L2 promotion bandwidth token-bucket cap in GB/s (clamped `[0.0, 256.0]`); `0` disables promotion.  Inert when `MOE_CPU_MISS_POOL=0`. |
| `MOE_V8_PROMOTE_MAX_EXPERTS_PER_TOK` | `4` | tuning | v8 post-DONE async L3->L2 promotion per-token cap per pool (integers `0..64`; `> 64` clamps to `64`, negative/empty falls back to `4`).  Inert when `MOE_CPU_MISS_POOL=0`. |
| `MOE_CPU_PREGATE_V8_L3_MIN_MIB_PER_TOK` | `8.0` | tuning | v8 L3 pre-gate baseline in MiB/token (clamped `[0.0, 65536.0]`); used as the `MOE_CPU_PREGATE_L3_MIN_MIB_PER_TOK` default when v8 L3 is enabled and that variable is unset.  Inert when `MOE_CPU_MISS_POOL=0`. |
| `MOE_CPU_PREGATE_V8_L3_EXCESS_MIB` | `512.0` | tuning | v8 L3 pre-gate winsorized Page CUSUM trigger `H` in MiB (clamped `[0.0, 1048576.0]`); used as the `MOE_CPU_PREGATE_L3_EXCESS_MIB` default when v8 L3 is enabled and that variable is unset.  Inert when `MOE_CPU_MISS_POOL=0`. |

## 70. (pointer) NemoChonk prefill promotion — default-on mechanisms and kill switches, not end-user variables

The NemoChonk prefill campaign subset promoted into `v20-9c6a37dab-r656` (sparse top-k attention, filtered
indexer, STEP 3 staging, RDNA4 MXFP4 grouped experts + tail tiling, GDN front/qkv/convc+front folds, STEP 6
graph/staging/norm/indexer/GDN folds, derived causal kq mask, split-after-down, and the retained STEP 4/5/6
diagnostic censuses) is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §70.  Every beneficial mechanism is
default ON with a named `FEATURE=0` kill switch (there is no opt-in to enable any of them); the sparse
top-k attention + filtered indexer path is classified as a `family-switch` in
[`scripts/numeric-defaults.tsv`](scripts/numeric-defaults.tsv) row `r656-nemochonk-sparse-attn`
(`GREEDY-PURITY.md` §132, `GREEDY-PURITY.md` §46 protocol), and all other promoted mechanisms are bit-identical
`exact` rows.  No end-user option or CLI flag was added; the old campaign WIP bitmask names
(`LLAMA_NEMOCHONK_SPARSE_TOPK`, `LLAMA_NEMOCHONK_INDEXER_TOPK`, `LLAMA_NEMOCHONK_STEP5`,
`LLAMA_NEMOCHONK_STEP6`, `LLAMA_NEMOCHONK_MXFP4_EXPERT`) are retired and no longer read by the delivery tree.
**r696** extends the NemoChonk direct sparse prefill and derived-mask dense-parts prefill indexer to
RDNA3/RDNA3.5 through the same switches (`LLAMA_NEMOCHONK_SPARSE_ATTN`, `LLAMA_NEMOCHONK_DERIVED_MASK`,
`GGML_CUDA_LIGHTNING_INDEXER4_Q8`, `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=0` for RDNA3_0); no new variable was
added (family-switch row `r696-i5-nemochonk-sparse-indexer-rdna3`).

## 71. (pointer) NemoChonk decode-width indexer + sparse attention and the covering host-pool partial repair — kill switches, not end-user variables

The three default-on mechanisms promoted in `v20-9c6a37dab-r667` (`MOE_HOST_POOL_PARTIAL_REPAIR`,
`LLAMA_NEMOCHONK_DECODE_INDEXER`, `LLAMA_NEMOCHONK_DECODE_SPARSE`) are kill switches and diagnostics, catalogued in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §71.  No end-user option, tuning value or CLI flag was added; every variable is ON
when unset and `0` restores the pre-r667 path (`exact` rows `r667-host-pool-partial-repair`,
`r667-nemochonk-decode-indexer`; `family-switch` rows `r667-nemochonk-decode-sparse` and the r671 F16 sibling
`r671-nemochonk-decode-sparse-f16`, `GREEDY-PURITY.md` §133/§134).

## 72. (pointer) Muse Glimmer sandwich-norms fusion — a kill switch, not an end-user variable

The default-on RDNA3_0/RDNA4 fusion and its census added in `v20-9c6a37dab-r674` (`GGML_CUDA_FUSE_NORM_PP`,
`GGML_CUDA_FUSE_NORM_PP_CENSUS=1`) are a kill switch and a diagnostic, catalogued in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §72.  No end-user option, tuning value or CLI flag was added; `GGML_CUDA_FUSE_NORM_PP`
is ON when unset on RDNA3_0/RDNA4, `=0` restores the two pre-r674 launches, `=1` forces every arch (`exact` row
`r674-glimmer-sandwich-norms`).

## 73. (pointer) Q8_0 sparse tile attention and Q8_0 indexer WMMA paths — kill switches, not end-user variables

The two default-on mechanisms added in `v20-96585a55b-r680` (`GGML_CUDA_FA_TILE_Q8_SPARSE`,
`GGML_CUDA_LIGHTNING_INDEXER4_Q8`) are kill switches, catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §73.  No
end-user option, tuning value or CLI flag was added; both are ON when unset on RDNA4 (+ `GGML_CUDA_LIGHTNING_INDEXER4_Q8` also on RDNA3/RDNA3.5 since r696) and `0` restores the pre-r680
path (`family-switch` rows `r680-q8-sparse-tile`, `r680-q8-wmma-indexer`, and r696 rows `r696-i5-nemochonk-sparse-indexer-rdna3` / `r696-i5-indexer4-gfx1100`; `exact` row `r680-rdna4-indexer-kernels` for the bit-identical indexer kernels).
**r696:** `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` defaults ON for RDNA3_0 (`=0` is its kill switch; RDNA3_5
was already on), and the gfx11 WMMA4 keyreg kernel gained the derived-mask branch and Q8_0-key arm.

## 74. (scope note) upstream SYCL `GGML_SYCL_DNN_DETERMINISTIC` — upstream-owned, out of scope for this AMD/ROCm delivery

`GGML_SYCL_DNN_DETERMINISTIC` (value-gated, default `0`; `1` asks oneDNN's deterministic mode for the oneDNN
matmuls) was added by upstream HOP-4 commit `27f9abaa5` and is read only by `ggml/src/ggml-sycl/ggml-sycl.cpp`
under `GGML_SYCL_DNNL`.  The delivery is AMD/ROCm (HIP) specific and adds no SYCL backend code: this variable is
**upstream-owned and out of scope** here, not shipped or read by any HIP/ROCm path, and is catalogued by reference
to upstream's `docs/backend/SYCL.md` and [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §74.  It is not a supported or
delivery-tested configuration; setting it on a HIP build has no effect.

## 75. (pointer) NemoChonk prefill tensor split, derived-mask indexer, top-k filter and Q8_0 prefill/sparse thresholds — kill switches, not end-user variables

The PR #682 mechanisms added in `v20-96585a55b-r684` (`GGML_CUDA_TOP_K_FILTER`, `LLAMA_NC_TP_ATTN`,
`LLAMA_NC_TP_INDEXER`, the extended `GGML_CUDA_FA_TILE_Q8_SPARSE` 8-head threshold and prefill
`GGML_CUDA_LIGHTNING_INDEXER4_Q8`, and the `LLAMA_NC_TP_CENSUS` diagnostic) are kill switches and diagnostics,
catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §75 (extended switches in §73).  No end-user option, tuning value or
CLI flag was added; each is ON when unset and `0` restores the pre-r684 path (`exact` rows `r684-topk-filter`,
`r684-sparse-list-bitmap`, `r684-derived-mask-tp-indexer`; `family-switch` rows `r684-nc-tp-attn`,
`r684-q8-wmma-indexer-prefill`, `r684-q8-sparse-tile-gqa8`).  **r696** reaches the derived dense-parts prefill
indexer and Q8_0 WMMA4 keys on RDNA3/RDNA3.5 with the same switches (rows `r696-i5-nemochonk-sparse-indexer-rdna3`
and `r696-i5-indexer4-gfx1100`); `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` now defaults ON with `=0` as its kill switch.


## 76. (pointer) BF16 activation-perf switches — kill-switches and A/B arms, not end-user variables

The `bf16-activation-perf` campaign promoted in `v20-96585a55b-r685` added three BF16-stream switches, all
catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §76: `LLAMA_HC_GATEMIX_BF16` (default ON on the exact BF16 gate
stream; `=0` restores the unfused BF16 chain), `GGML_CUDA_GDN_CHUNKED_BF16_CVT` (A/B: `=1` forces the old BF16->F32
conversion in the RDNA4 chunked GDN prefill kernels; default off = direct BF16 read) and
`GGML_CUDA_MWR_BF16_DECLINE` (A/B: `=1` stands down the BF16 MoE weighted-reduction fold; default off = the
chain-exact fold).  None is a tuning knob or an opt-in; they exist to turn a default-on fusion off or to run the
A/B arm, and the default F32 path is unchanged.

## 77. (pointer) NemoChonk post-r685 prefill micro-optimisations — kill switches and censuses, not end-user variables

The `nemochonk-followup` W2 candidates promoted in `v20-96585a55b-r686` are catalogued in
[`DIAGNOSTIC.md`](DIAGNOSTIC.md) §77: `GGML_CUDA_TOP_K_FILTER_COALESCED` (default ON; `=0` restores the strided
pair sample), `GGML_CUDA_TOP_K_FILTER_BLOCKS` (default 8 blocks/row; `=64` restores the old 64-block grid),
`GGML_CUDA_TOP_K_FILTER_GATHER_VEC` (default ON; `=0` restores the scalar gather), `LLAMA_NEMOCHONK_INDEXER_CONCAT_TREE`
(default ON; `=0` restores the linear concat chain), `GGML_CUDA_CONCAT_CONT_VEC` (default ON; `=0` restores the
scalar `concat_cont`), and `GGML_CUDA_HC_NORM_BF16_ELIDE_F32` (default ON; `=0` restores the F32 store on the
fused HC-norm prefill output), plus the existing `GGML_CUDA_FFN_ACT_BF16_PRODUCER` kill switch which now also
gates the `ffn_act_f32` F32-store elision.  The new censuses (`GGML_CUDA_TOP_K_FILTER_CENSUS`,
`GGML_CUDA_CONCAT_CONT_CENSUS`, the extended `LLAMA_NC_TP_CENSUS` indexer-concat line and the extended
`LLAMA_NEMOCHONK_STEP6_CENSUS` `elide_f32=` / `ffn_act_bf16_elide_f32` lines) are diagnostics only.  No end-user
option, tuning value or CLI flag was added; every feature is beneficial and default ON with a `FEATURE=0`/value
kill switch, and all are recorded as `exact` rows `r686-nemochonk-*` in
[`scripts/numeric-defaults.tsv`](scripts/numeric-defaults.tsv).

## 78. (pointer) Equal-length non-causal ubatch merge — a kill switch, not an end-user variable

`LLAMA_KV_ISWA_EQUAL_BATCH` (default ON; `=0` restores the per-sequence split) added in `v20-96585a55b-r689`
(contributor PR #685, block `0012`) is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §78.  No end-user option,
tuning value or CLI flag was added.

## 79. Bimodal MoE prefill arena (`--bimodal`, blocks `0012`/`0016`/`0019`, r693; multi-device r706; **opt-in, default OFF**)

`--bimodal on|off` (env `LLAMA_ARG_BIMODAL`) is an opt-in prefill residency mode for a host-resident MoE
model on **discrete GPU device(s)**.  It is OFF by default; the off value (or unset) leaves the default path
unchanged.

**Discrete-GPU guard.**  `--bimodal` is honoured on a single discrete GPU, a `-sm layer` split, or a `-sm tensor`
/ Meta split whose physical devices are all `GGML_BACKEND_DEVICE_TYPE_GPU` (`r706`, `TODO` #510 resolved).  The
MTP draft context silently disables the option (it shares the target's model/device, never the inferencing
context the policy is defined for); an integrated GPU (`IGPU`) or any other non-discrete device (CPU-only
included) logs a WARN (`--bimodal requires discrete GPU device(s) only; disabling it (...)`) and disables it.
A split is refused if any physical device is non-discrete.

**What it does.**  On a multi-batch prefill (batch tokens > `n_ubatch`, or a prompt chunk with zero output
rows), after the wide graph/transport decision and before compute, the expert cache enters bimodal mode:

* every partial expert-cache table is evicted from the arena; existing complete identity layers are kept;
* COMPLETE layers (all experts of gate/up/down, identity-resident) are packed into the free arena above the
  prefill band floor (`ggml_cuda_slab_seed_floor(dev) + 256 MiB` margin), greedily in ascending layer-byte
  order to maximise the layer count, forcing identity placement even where the heat-seed rule would decline;
* on a **layer split** each device owns its layers' tables, so each candidate is costed and budgeted against
  its own device's arena floor and `g_size_request[dev]` budget.  On a **tensor split / Meta wrapper** a
  layer's per-device slices must ALL fit their own device's floor and budget; the layer is pinned across the
  whole split or rolled back to stood-down (all-or-nothing, matching the Meta identity take-over/in-place
  contract).  Fused/segmented host tables (`ffn_gate_up_exps`) are packed and taken over in place like
  unfused ones;
* an explicit `MOE_EXPERT_CACHE_MIB` / `MOE_EXPERT_CACHE_MIB_TOTAL` budget still caps the packing per device
  (an auto budget is bounded by the arena free space alone);
* the stood-down layers stream via staged prefill.  While bimodal is active, the scheduler prefers staged
  prefill whenever staging is enabled and available, bypassing the exposure/ratio/width selector; on a
  tensor split the Meta device forwards the bimodal-active/slab-enabled state and the whole-split
  `stage_input` ring is preferred (and consumed in place).  User disables are respected (`GGML_SCHED_STAGE=0`,
  `GGML_SCHED_PIPELINE=0`, `GGML_SCHED_STAGE_SELECT=0`, a backend without staging slots, or no carved
  staging region all leave the normal transport decision alone); with `--bimodal` off the old transport
  selection path is unchanged;
* the transport unit is sized from `llama_model::max_host_expert_layer_bytes()` (all routed roles in one layer,
  per device on a tensor split) because standing tables down makes the cache-aware fusions decline and the
  scheduler merges gate+up+down into one split.

At the prefill -> decode drop, `moe_cache_rearm()` leaves bimodal mode: it releases every complete-layer arena
table across all devices, marks all non-pinned tables stood down/allocated, and runs the normal
heat-seeded/marginal-mass rearm to rebuild the decode arena.  The state is also cleared on model teardown
(`moe_cache_forget_all`).  A `-lv 4` census reports `moe_cache_bimodal_enter: bimodal prefill arena: evicted N
partial table(s); kept K existing complete layer(s), pinned P complete layer(s) (T tables, X MiB, D device(s))`,
`transport: --bimodal active -> STAGE (...)` and `moe_cache_rearm: bimodal prefill OFF: released N complete-layer
arena table(s)`.

| option | default | class | what it does |
|---|---|---|---|
| `--bimodal on\|off` / `LLAMA_ARG_BIMODAL` | `off` | **opt-in** | Complete-layer prefill arena on discrete GPU device(s): one GPU, a `-sm layer` split, or a `-sm tensor` split over discrete GPUs (integrated/non-discrete layouts WARN and disable).  Intended for wide prefill ubatches on a host-resident MoE model (e.g. `-ub 8192`).  Single GPU: Qwen4-35B-A3B GSQ-RCO-Q4_K_S, 1x R9700, 16 GiB GPU ballast, heatmap pinned, 69 206-token prompt: `-ub 8192` prompt-eval **4914 -> 5301 t/s (+7.9 %)** on the final pair (earlier 4945 -> 5277, +6.7 %; one baseline outlier 4422) with 8 complete layers pinned (3008 MiB), 870 staged fills and 0 device gathers vs baseline 1059 gathers; `-ub 4096` is within the box's period-2 spread (5092 -> 5105 on the final pair; earlier 5170 -> 5127; prior 5103 -> 5189/5338; 11 layers pinned); `-ub 2048` is flat/no clear win (4887 -> 4792; earlier 4965 -> 4969); `-ub 512` is a **loss** (2279 -> 1982, -13 %) because forcing staged prefill at tiny ubatches loses the gather, so keep it for wide ubatches (`>= 2048`, clear at 8192).  Multi-device (`r706`, gfx1201/ROCm 10.2, Qwen4 GSQ `-ncmoe 40 -lme mirror`, arena 4096 MiB/device, heatmap pinned): 2-device `-sm layer` pins 19 complete layers (57 tables, 7562 MiB, 2 devices), 2-device `-sm tensor` pins 20 complete layers (120 tables, 8080 MiB, 2 devices), 3-device `-sm layer` keeps 3 complete layers and pins 25 more (75 tables, 10054 MiB, 3 devices); 3-device uneven `-sm tensor` Flash-Next GSQ-RCO-IQ3_S pins 13 complete layers (117 tables, 11126 MiB, 3 devices); 2-device fused-table Gemma4 26B-A4B pins 9 complete layers (36 tables, 3708 MiB).  Bimodal is a distinct residency configuration (`GREEDY-PURITY.md` §89); the recorded prefill-logit point is Qwen4-35B-A3B GSQ-RCO-Q4_K_S, `-c 1024 --chunks 1 --ub 512` with batch 1024, `-ncmoe 40 -lme mirror`, arena 4096 MiB, pins `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_CACHE_MIB=4096`: `--bimodal on` vs `off` reads **0.000000 mean KLD / 100.000 % same-top-p** on 1 GPU, and **0.000000 / 100.000 %** on 2-device `-sm layer` (base PPL 3.6816) and 2-device `-sm tensor` (base PPL 3.7035).  Same-seed greedy text with the heatmap pinned is byte-identical on/off (`5e8dbddf7e48` on Qwen4 GSQ across 2/3-device layer and tensor; `f274b3c660dc` on 3-device Flash-Next; `02e7af5a0fb2` on 2-device Gemma4).  Gate: no dedicated gate yet; validated with `gate-prefill-logits.sh`, `gate-host-pool.sh` (64/64 with true 2-device `tsplit`), greedy coherence (on/off/full-VRAM), MTP four-axis Protocol A, `llama-batched-bench -npl 1,4,8`, the `-lme 1` no-mirror arm and the induced-eviction arm (`MOE_EXPERT_TAKEOVER_FAULT=1`, identical text on both layouts; records: `archive/work/bimodal-slab/RESOLUTION.md`, `WORKLOG.md` 261229.023 and 261230.020). |

## 80. (pointer) Short-prompt-first recurrent prefill ordering — a kill switch, not an end-user variable

`LLAMA_SERVER_PREFILL_SHORT_FIRST` (default ON; `=0` restores the pre-r694 fair share) added in
`v20-96585a55b-r694` (contributor PR #687; block `0016` feature, folded into block `0019` by last-touch
ownership) is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §80.  No end-user option, tuning value or CLI flag
was added.


## 81. (pointer) Q4KW dense Q4_K/Q5_K/Q6_K prefill — RDNA4 default-on kill switches and gfx11 opt-in, not end-user variables

The RDNA4 layout-preserving Q4_K/Q5_K/Q6_K prefill added in `v20-96585a55b-r695` is default ON on RDNA4: no end-user option, tuning value or CLI flag was added, and `GGML_CUDA_Q4KW=0` is its kill switch.  **r696** adds the gfx11 prefill-only Q4_K port: it is **opt-in default OFF on RDNA3/RDNA3.5** (`GGML_CUDA_Q4KW=1` enables it; `=0` keeps it off), documented as a lossy opt-in in [`HIGH-SPEED.md`](HIGH-SPEED.md).  `GGML_CUDA_Q4KW_GLU=0` and `GGML_CUDA_Q4KW_MULTI=0` are the fused-SwiGLU / multi-projection A/B kills, and `GGML_CUDA_Q4KW_CENSUS=1` is the mechanism census; all four are catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §81.  Numeric register rows `r695-q4kw` (`exception`, RDNA4) and `r696-q4kw-gfx11` (`opt-in`, gfx11; `INVARIANTS.md` r695/r696, `GREEDY-PURITY.md` §147/§148).

## 82. (pointer) Q8_1 arena grow-and-copy ordering — a diagnostic test hook, not an end-user variable

`GGML_CUDA_Q8_1_ARENA_MIB` (default 32; diagnostic only) added in `v20-96585a55b-r700` (contributor PR #688, block `0014`) is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §82.  No end-user option, tuning value or CLI flag was added.


## 83. (pointer) RDNA3_5 verify-width row-block rule — a kill switch, not an end-user variable

`GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` (default ON; `=0` disables the RDNA3_5 verify-width `ncols_dst 5..8` multi-row rows-per-block rule, restoring one row per block) added in `v20-96585a55b-r702` (blocks `0003`/`0014`) is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §83.  No end-user option, tuning value or CLI flag was added.  Numeric register row `r702-i7-mmvq-rdna35-verify-rpb` (`exact`).

## 84. (pointer) The `-sm layer` multi-device alloc-sync deferral (`GGML_SCHED_DEFER_ALLOC_SYNC`, block `0019` by last-touch, r705, contributor PR #696; 3-GPU fix + default ON r721) — a default-on kill switch, not an end-user variable

`GGML_SCHED_DEFER_ALLOC_SYNC` is **default ON** since r721 (`=0` restores the full multi-device sync) and is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §84.  No end-user option, tuning value or CLI flag was added.  Numeric register row `r721-sched-defer-alloc-sync` (`exact`).

## 85. (pointer) KV sequence-index removals and bitmap first mask row — a kill switch, not an end-user variable

`LLAMA_KV_MASK_BITS` (default ON; `=0` restores the full-column loop for the first attention-mask row) added in `v20-96585a55b-r709` (contributor PR #699, blocks `0012` + `0014`) is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §85.  No end-user option, tuning value or CLI flag was added.

## 86. (pointer) 5..8-token RDNA4 verify-width folds — a kill switch, not an end-user variable

`GGML_CUDA_VERIFY_FOLDS_WIDE` (default ON, RDNA4 only; `=0` restores the 4-token limits for the Q8_0 row concat + GDN epilogue/elision, the NemoChonk GDN tail and the router + top-k launch) added in `v20-96585a55b-r712` (contributor PR #700, blocks `0007` + `0014` + `0016`) is catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §86.  No end-user option, tuning value or CLI flag was added.

## 87. (pointer) Unified host allocation scope (`GGML_HOST_ALLOC_DRIVER`, r715) — a diagnostic, not an end-user variable

The unified host-allocation scope (`ggml/src/ggml-host-alloc.*`) is default ON for every migrated host buffer; the
only global diagnostic is `GGML_HOST_ALLOC_DRIVER=1`, catalogued in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §87.  On
POSIX a non-growable DEVICE/DEVICE_RO allocation whose `mlock` cannot fit the process's finite `RLIMIT_MEMLOCK`
selects the driver pinned pool up front (r726, issue #714: `mmap + HostRegister` without the lock is not a pin on
ROCm, rocm-systems #14771); no variable is needed for this fallback.  The per-feature A/B arms
(`LLAMA_KV_STAGE_HOSTALLOC`, `MOE_HOST_POOL_ALLOC`, `LLAMA_KV_STAGE_MLOCK`, `MOE_EXPERT_GTT_MLOCK`) remain
diagnostics; the former `LLAMA_LOAD_ANON_MLOCK` opt-in is retired (ignored).
No end-user option, tuning value or CLI flag was added.


## 88. Context-checkpoint short-tail opt-in (`LLAMA_SERVER_CKPT_SHORT_TAIL`, block `0019` by last-touch / feature layer `0016`, r720, contributor PR #707) — **opt-in, default OFF**

On a hybrid/recurrent (or SWA) model with `--ctx-checkpoints > 0` the server stops 4 tokens before the end of a
prompt to create a checkpoint, so the last 4 tokens run as a separate forward pass (plus the state copy).  Setting
`LLAMA_SERVER_CKPT_SHORT_TAIL=K` (a positive token count, e.g. `64`) removes that break when the prompt batch
starts with at most K prompt tokens left: the tokens run in one pass, a fresh short prompt creates no checkpoint,
and a cached prefix plus short tail creates the checkpoint at the start of the tail.  A prompt that starts with
more than K tokens left is unchanged (same split, same `n_tokens - 4` checkpoint, same text).  A batch after an
`mtmd` chunk keeps the current break.

**Opt-in default OFF** (maintainer decision 2026-12-31): the short prompt's chunking becomes equal to
`--ctx-checkpoints 0`, so greedy text can move on near-ties (the same class as a different `-ub`).  With the
variable unset or `0` the pre-change split is kept and the output is byte-identical to the previous release.  On
the gate's short prompts the opt-in's greedy text is byte-identical to `--ctx-checkpoints 0` (on Qwen4-35B-A3B
Q4_K_M 3 of 4 short prompts differ from stock and match `--ctx-checkpoints 0`); short-prompt latency drops ~2x
(contributor 2x R9700 Nano/Qwen4 tables in `benchmarks/2026-12-31-pr707-ckpt-short-tail.md`).  The variable is
read once per process.  Gate `scripts/gate-ckpt-short-tail.sh` (gate **97**) pins default == `=0`, the `=64`
checkpoint skip and `--ctx-checkpoints 0` text identity, the over-threshold invariance, the timing win and a
clean GPU journal.  Numeric register row `r720-ckpt-short-tail` (`opt-in`).


## 89. Q4_K 16-row strips opt-in (`GGML_CUDA_Q4K_STRIPS`, blocks `0012` kernels + `0014`/`0016`/`0018`/`0019` seams, r730, contributor PR #715) — **opt-in, default OFF**

With `GGML_CUDA_Q4K_STRIPS=1` (unset or `0` = off, the default) the loader repacks large dense Q4_K tensors
matching the matmul-weight name regex (`blk.N.ffn_{gate,up,down}`, `attn_{q,k,v,gate,output}`, `output`, `fc`)
once after loading, in place, into strips of 16 rows: a matrix qualifies only on **one RDNA3_0 (gfx1100/gfx1101/
gfx1102) GPU**, with `K >= 4096`, at least 16M weights, and only when every super-block's 8 scales and 8 mins are
equal (Fuse-Glimmer-1.5 30B UD-Q4_K_XL has 313 of 313 large matrices plus 26 of 26 in the DFlash-2 drafter; a
matrix that does not qualify keeps its normal layout and one WARN line reports `N of M large Q4_K tensors
repacked`).  The repacked type exists in memory only (`GGML_TYPE_Q4_K_STRIPS`; GGUF files carrying type id 144
are refused and host reads/writes/copies abort).  Widths 1..8 use `sudot4`, 9..127 use
`v_wmma_i32_16x16x16_iu8`, and >=128 use the exact INT8-Q4_K tile loader (same bits as Q4_K from 128 tokens up).
**It does not combine with Q4KW**: a repacked matrix no longer has the `block_q4_K` layout Q4KW reads, so with
both `GGML_CUDA_Q4K_STRIPS=1` and `GGML_CUDA_Q4KW=1` set Q4KW does nothing for those tensors and the loader emits a WARN naming the conflict.  Pick one switch.

**Opt-in default OFF** under the numeric policy: below 128 tokens the arm is not bit-identical to stock (a
different rounding family), while the >=128 path is exact.  On gfx1100 / r729 / Glimmer 30B UD-Q4_K_XL the measured
`llama-bench` deltas are pp64 **+9.9 %**, pp512 **+4.8 %**, pp2048 **+3.8 %**, tg128 **+0.1 %**; the contributor's
r722 DFlash-2 writing-pass table reads **-6..-12 %** time per pass (their number, not re-timed here); KLD vs stock
at `--ub 1024`/`--ub 256` is exact **0.000000 / 100.000 %**, and at `--ub 8` (reaching 1..8-token path) reads
**0.000478 ± / 98.824 %** (contributor r722: 0.000427 / 99.585 %).  Gate `scripts/gate-q4k-strips.sh` (gate 99)
pins default == `=0` silent, RDNA3_0 repack non-vacuity, run-to-run text, op test 105/105, width probe PASS,
ub1024 exact KLD, ub8 cost record, non-RDNA3_0 inertness and a clean GPU journal; numeric register row
`r730-q4k-strips` (`opt-in`).  Credit: layout kazuho's MIT `citri-museglimmer15-rx7900xtx` (`third_party/`), kernels
PR #715 `@briansp2020`.

## 90. NemoChonk separate MTP draft head requantization (`LLAMA_NC_DRAFT_HEAD`, blocks `0012` + `0019`, r742, contributor PR #723) — **opt-in, default OFF**

With `LLAMA_NC_DRAFT_HEAD=q3_K|q4_K|q5_K|q6_K` (unset or another value = off; an unknown value logs one WARN
and is ignored) a NemoChonk **separate MTP draft file**'s 2-D `output.weight` (Q8_0, 262144 rows) is
requantized in memory while the draft file is loaded.  Only that draft file is affected: the target model, an
embedded MTP head, and the GGUF on disk are untouched.  The target verifies every draft with its own head, so
**greedy text is byte-identical**; draft proposals (hence acceptance) may move slightly and sampled runs can
differ.  Measured local gfx1201 2x R9700 (`-sm tensor`, q8_0 KV, `--spec-type draft-mtp --spec-draft-n-max 3`):
`output.weight converted from q8_0 to q4_K (816 -> 432 MiB)`, draft `Meta()` model buffer 1283.14 -> 1091.14
MiB per device (-192 MiB/GPU; `q3_K` 330, `q5_K` 528, `q6_K` 630 MiB); recall 256-token greedy
130.3/130.7 -> 134.2/135.4 t/s (+2.7..+3.9 %), code-python 512-token 130.9/130.5 -> 130.0/130.5 (neutral),
393K-context 136.2 -> 140.3 t/s (+3.0 %), identical greedy hashes; draft acceptance 0.52189 -> 0.53061.  The
contributor's 10-prompt table (greedy 120.3 -> 131.0 t/s, +8.9 %, sampled +7.1 %, 30 -> 33 s load) is theirs.
Works with `-ngld 0` (CPU draft) and `--load-mode none|dio`; non-NemoChonk models ignore the variable.
**Opt-in default OFF** under the numeric policy: lossy by construction (requantized draft-head weights; the
draft-side arithmetic moves, target logits do not).  The generic loader seam is
`llama_model_tensor_convert_on_load` / `llama_model_tensor_has_converted` in the narrow
`src/llama-loader-convert.h`; a context owning a converted tensor is not backed by the read-only file mapping.
Gate `scripts/gate-nc-draft-head.sh` (gate **102**) pins default == `q4_K` greedy text, the conversion census,
bogus-value warning/no-conversion, CPU-draft text/census and an optional `PREFIX_BIN` negative control; numeric
register row `r742-nc-draft-head` (`opt-in`).

## 91. Completion-first (SRTF) server prefill scheduler (`LLAMA_SERVER_PREFILL_SRTF`, blocks `0016` + `0019`, r746, contributor PR #725) — **opt-in, default OFF**

`LLAMA_SERVER_PREFILL_SRTF=1` (value-gated; unset or `0` = off, the shipped default) enables the
completion-first (shortest-remaining-time-first) prompt scheduler in `tools/server/server-prefill-plan.h`.
While active it replaces the default max-min fair-share / short-first / skew budget for prompt admission,
exempts a completion step from the `LLAMA_SERVER_PREFILL_DUTY` deferral, and tracks starvation strictly from
actually filled tokens (`next_wait_steps`, with the whole-ubatch recurrent rule honoured in the planner).  It
requires the fair share (`LLAMA_SERVER_PREFILL_FAIR=0` disables SRTF too), and keeps near-tail checkpoint splits
unless `LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL=1` is set as well.  The startup `prefill admission:` census adds
`srtf = on/off, starve = N, skip_tail = on/off`.  **Opt-in default OFF** by maintainer decision (r746): the
existing fair-share, short-prompt-first and checkpoint-tail defaults and gates stay unchanged; the contributor's
own arms trade uniform-wave TTFT wins against a mixed-wave short-prompt regression when the checkpoint tail is
kept (recorded in `benchmarks/2027-01-02-pr725-server-prefill-srtf.md`).  Gate `scripts/gate-prefill-srtf.sh`
(gate **103**).

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_SERVER_PREFILL_SRTF` | `0` (unset = off) | **opt-in** | Value-gated `1` enables completion-first SRTF prompt budgeting, the completion-step duty exemption and the actual-fill starvation guard; unset or `0` keeps the legacy fair-share / short-first / water-fill / duty path.  Requires `LLAMA_SERVER_PREFILL_FAIR` on. |
| `LLAMA_SERVER_PREFILL_SRTF_STARVE` | `4` (clamped `1..64`) | tuning (with SRTF on) | Consecutive low-progress steps (actual fill below `window / 4`, or `0`) before a slot is forced ahead of non-starved slots; inside the starved group slots are ordered by descending `wait_steps` (oldest waiter first). |
| `LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL` | `0` (off) | **opt-in** (requires SRTF on) | `1` skips the 4-token / `4 + n_ubatch` near-tail checkpoint break on the step that completes a prompt.  User-message checkpoint boundaries are never bypassed and `-ctxcp 0` has no tail break; off by default to preserve the r720 checkpoint-tail decision. |
