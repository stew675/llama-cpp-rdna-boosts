# load-mode / lazy-mode unification — one transport axis, one lazy-policy axis, and the row-granular PLE manager

**Status: OPEN implementation in the working chain — code-review fix pass and final Linux validation complete
on branch `load-lazy-mode-unification` at `~/llama.cpp` HEAD `ee685a156` + uncommitted working-tree fixes
(13 files; v0.2 design 2026-12-19; first implementation, follow-up lookahead/loader-polish, and review-fix
cuts 2026-12-21).  `CODE-REVIEW.md` is the review record and the section below records every decision, fix,
test/gate result and validation arm.  Nothing in `patches/` yet — the block shape is still a maintainer
decision; no `TODO` handle yet.  Awaiting the maintainer's release-promotion decision.**
This campaign is the design record for replacing the overlapping `--load-mode`, `--lazy-mode` and managed
PLE-reader mechanisms with one transport authority and one row-granular PLE management system, and for
folding the `ple-residency` campaign's row store and read-ahead lessons into it.

Baseline: delivery `v20-c4b6890f8-r578` (`release.json`).  Related records / constraints:

* PR #572 — `wip: Win32 DirectIO backend for llama_lazy_reader PLE table (default-on, r571)` (OPEN,
  `@zhq445078388`).  Its Win32 DirectIO engine, sector/EOF handling and unused-mapping release are the
  Windows-parity material this campaign salvages as the `dio` backend; its 512 MiB default-on reader wiring
  belongs to the mechanism being retired.  Any shipped code from it keeps `@zhq445078388`'s credit.
* `archive/work/ple-residency/README.md` — **absorbed (2026-12-19)**: measured PLE footprint, row-granular
  store prototype and predictor/async read-ahead.  Reference only; its r229 patches are not applied.
* `wip/host-memory-unification/README.md` — host-allocation shape campaign (U5 touches the lazy loader);
  its scope excludes `--load-mode` semantics, which this campaign owns.
* `ENVIRONMENT.md` §4 / §19, `DIAGNOSTIC.md` §4, `INVARIANTS.md` r434 (issue #435),
  `scripts/gate-host-read-transport.sh`.

## 1. Why this campaign exists

The current tree has **three overlapping mechanisms** for one job:

* **`--load-mode` mixes transport and residency.**  `mmap`, `buffered`, `dio`, `none`, `auto` name a
  transport; `mlock` and `mmap+mlock` are a residency request.  For host-expert demand fills the load mode
  is mapped to the pool transport (`map` / buffered `pread` / `O_DIRECT` / adaptive ladder).
* **`--lazy-mode` is hard-wired to mmap and ignores `--load-mode`.**  `lazy_read::add()` records mapping
  ranges and `TENSOR_READ_LAZY` still assumes a mapping; `is_lazy_mapped` forces a mapping even when the
  load mode is not mmap; `AUTO` is downgraded to `OFF` when `!use_mmap`; `--lazy-mode off` under
  `--load-mode mmap` bypasses the mapping through `add_resident()` and reads into a separate host buffer.
  The delivery had added `mlock`/`mlockr` lazy modes, but they are supplanted and their r578 pin path is
  dead (`lazy_read::add()` returns early on `whole_t::off_or_pin`, so `lazy.pin` is never populated).
* **The managed PLE reader is a fourth, private transport.**  `llama_lazy_reader` is POSIX-only
  (`LLAMA_LAZY_READER_POSIX == 0` on Windows; its constructor `GGML_ABORT`s and qwen4exp's managed branch
  is compiled out), opt-in only through `LLAMA_LAZY_BUF_MB` and only under `LAZY_MODE_AUTO`, hard-coded
  buffered `pread` into its own 4 KiB page arena (45 rows/page for 90 B PLE rows, ~43x amplification),
  synchronous under one mutex with per-gather threads, and wired to qwen4exp only while `deepseek41`,
  `gemma4` and `hy-v4-flash` also mark `TENSOR_READ_LAZY` tables.

The result is that one operator intent (how to read a huge PLE table, and how much host RAM to spend on it)
is expressed by three flags/env vars on one OS and not at all on the other.

## 2. Design v0.2 — four independent decisions

### 2.1 Axes and invariants

| question | knob | values | scope |
|---|---|---|---|
| **Is the PLE manager used?** | `--lazy-mode` | `off` / `auto` / `on` | policy only |
| **How much managed cache?** | `--lazy-size N` (MiB) | `0`/unset = unbounded; `N > 0` = bounded row pool | capacity only |
| **When does `auto` manage?** | `--lazy-threshold N` (MiB) | default `4096` (upstream 4 GiB) | auto cutoff only |
| **How are bytes read?** | `--load-mode` | unchanged transport (`mmap`/`buffered`/`dio`/`none`/`auto`) + existing `mlock`/`mmap+mlock` residency modifiers | transport only |

**Orthogonality invariants:**

* `--lazy-size` always means **cache capacity**; `--lazy-threshold` always means the **`auto` cutoff**.
  `--lazy-size 0`/unset always means unbounded; `--lazy-size N>0` always means a bounded N MiB pool.
  There is no explicit-vs-default trap and no overloaded value.
* The lazy decision (`off`/`auto`/`on`) never depends on `--load-mode`; the transport choice never depends
  on the lazy policy.
* When `--lazy-mode` is not `off` and the policy selects the manager, the unified PLE manager owns the
  `TENSOR_READ_LAZY` tables (row addressing, readiness, pool/cache, read-ahead), and `--load-mode` owns
  **how every byte is read** (initial load, manager misses, read-ahead, expert fills).
* `--lazy-mode off` (and `auto` below the threshold) **bypasses the manager entirely**: the marked table is
  an ordinary tensor loaded/placed under `--load-mode` like any other weight.
* `llama_lazy_mode` keeps `OFF=0`, `AUTO=1`, `ON=2`; the temporary `MLOCK`/`MLOCKR` values are removed, not
  renumbered.  `LLAMA_LOAD_MODE_MLOCK` / `MMAP_MLOCK` stay in `enum llama_load_mode` for C ABI stability
  (`use_mlock`/`--mlock`/`--no-mmap` do not exist in the `c4b6890f8` base).

Environment / API precedence: CLI > environment > default.  New env vars
`LLAMA_LAZY_SIZE_MIB` and `LLAMA_LAZY_THRESHOLD_MIB`; new `llama_model_params` fields
`lazy_size_mib` (default `0` = unbounded) and `lazy_threshold_mib` (default `4096`).

### 2.2 Policy × capacity matrix

| `--lazy-mode` | table vs threshold | `--lazy-size` | behaviour |
|---|---|---|---|
| `off` | ignored | ignored (log once) | **manager bypassed**; ordinary tensor under `--load-mode` |
| `auto` | `<= threshold` | any | **manager bypassed**; ordinary tensor under `--load-mode` |
| `auto` | `> threshold` | unset/`0` | manager active, **unbounded** on-demand reading through `--load-mode` |
| `auto` | `> threshold` | `N > 0` | manager active, **bounded row pool of N MiB + read-ahead** |
| `on` | ignored | unset/`0` | manager active, **unbounded** on-demand reading through `--load-mode` |
| `on` | ignored | `N > 0` | manager active, **bounded row pool of N MiB + read-ahead** |

Defaults (`mode = auto`, threshold `4096 MiB`, `lazy_size = 0`) preserve upstream behaviour: marked tables
at or below 4 GiB behave as ordinary tensors; larger tables use the unbounded on-demand path.  The bounded
managed cache is an explicit `--lazy-size N` opt-in, not a redefinition of `auto` or `on`.

**`off` / auto-below semantics:** ordinary tensor under `--load-mode`.  Under `mmap` it stays on the normal
mapped path like any other weight; under non-mmap it is loaded normally into its backing.  The delivery-only
`add_resident()` mapping bypass (which copied the table into a separate host buffer under `--lazy-mode off`)
is removed as lazy-specific policy.  If eager host-RAM residency is desired, express it through the load
mode/residency (`--load-mode mlock`/`none`/etc.) or a bounded pool; do not special-case `off`.
Threshold comparison is in bytes against `threshold_mib * 1024 * 1024`: `table_size <= threshold` → bypass,
`> threshold` → manager.  `threshold = 0` means every marked table goes to the manager in `auto`.

### 2.3 The PLE manager: unbounded and bounded

**Unbounded (`--lazy-size` unset or `0`):** no explicit arena and no fixed cache.  Manager-active rows are
read on demand through `--load-mode`:

* `mmap`: mapping faults, with the mapped path's existing `WILLNEED` hints (the per-row/batched `WILLNEED`
  loop is load-bearing — removing it costs 40 % of prefill, 1708 → 1046 t/s; `LLAMA_PLE_ADVISE_ONCE`
  already keeps the per-row path under memory pressure);
* `buffered` / `dio` / `none` / `auto`: the selected transport's reads, **not** a forced mapping.

**Bounded (`--lazy-size N > 0`):** one row-granular pool of N MiB **per model**, shared across all marked
tables:

* **Unit = one row/entry** of a marked table (`row_bytes`, `n_rows`, quant type, file offset), not a 4 KiB
  page and not a whole tensor.  For Flash-Next PLE a row is 90 B (IQ4_NL `[160, 320 001 536]`; 16 rows per
  token; 26.8 GiB table).
* **Structure:** open-addressed row index (row id → slot), clock-LRU slot pool, persistent I/O worker pool
  (not per-gather threads), per-row readiness so a gather waits only for its own rows, multi-context safety
  (one manager shared by contexts), and a cache/fallback census (hits/misses/bytes/fallbacks) for gates and
  `-lv 4`.
* **N is the total managed host pool budget** for row slots plus index/scratch overhead (page-rounded), so
  memory accounting is unambiguous; the fit arithmetic charges `min(N, total marked-table bytes)` **once
  per model** in the shared `whole_gate()`/`resident_bytes()` predicate, not per tensor, and the same
  reservation is visible to the expert-pool/GTT ceilings.  N bounds the **managed row pool only** — it does
  not bound the OS page cache and does not change the read transport.  Under a page-cache transport
  (`mmap`/`buffered`/`none`/`auto`) rows may also sit in page cache and be reclaimed freely by the system;
  a strict no-page-cache hard bound is `--lazy-size N --load-mode dio`.
* **Pinning:** the bounded pool is a managed host arena; pinning (`mlock`/`VirtualLock`/equivalent) is
  attempted as a property of the bounded pool, not a separate policy axis.  If pinning fails, continue with
  a pageable pool and one WARN; if host headroom cannot support the reservation, decline the cap and fall
  back to unbounded `on` with one WARN.  Never abort/OOM.  The PLE gather is a CPU host gather → dequant →
  small F32 H2D, so mlock-style non-swappable pageable RAM is the target, not driver `hipHostMalloc`.
  `--load-mode mlock`/`mmap+mlock` must not double-pin the managed pool.
* **Read-ahead** (below) is engaged in bounded mode; unbounded mode keeps the existing mapping/transport
  read path.

### 2.4 Transport contract: `--load-mode` is the single read authority

`--load-mode` decides the read transport for initial load, manager misses and read-ahead, in **unbounded
and bounded mode alike**.  `--lazy-size N` is a pool-capacity decision only; it never overrides the selected
transport.

| `--load-mode` | manager bypassed (`off`/auto-small) | manager unbounded | manager bounded `N > 0` |
|---|---|---|---|
| `mmap` | ordinary tensor in the model mapping | mapping fault + mapped-path `WILLNEED` hints | page-cache-backed row reads; rows may also remain in page cache and be reclaimed by the OS |
| `buffered` | loader's normal buffered read | manager row reads via buffered `pread` | buffered/page-cache-backed row reads |
| `dio` | loader's `O_DIRECT` / Win32 DirectIO read | manager row reads via unbuffered transport | unbuffered reads — the strict no-page-cache hard-bound arm |
| `none` | plain non-mmap load | manager row reads via buffered `pread` | buffered/page-cache-backed row reads |
| `auto` | transport `auto` selects | adaptive map → buffered → dio per miss | the same transport selection as unbounded; no cap-driven transport override |

**Bounded capacity vs transport:** the bounded pool is a managed row cache of N MiB in front of whatever
`--load-mode` chooses.  Under `mmap`/`buffered`/`none`/`auto` the OS page cache is permitted and expected:
that is the "go fast when there is sufficient page cache, let the system evict under pressure" policy.
`--lazy-size` does **not** force a dedicated uncached handle and never declines a cap merely because
direct I/O is not selected or unavailable; only host-headroom / too-small-budget limits can decline the
cap.  A hard host read bound (no page cache at all) is an explicit **`--load-mode dio`** choice.  If an
explicit `dio` unbuffered open fails, the reader WARNs and falls back to buffered, matching the unbounded
`dio` arm.  `POSIX_FADV_DONTNEED` / Win32 `VirtualUnlock` are not used to pretend a page-cache copy is
bounded.

`mlock` / `mmap+mlock` remain upstream-compatible **residency modifiers** inside `--load-mode`, not
transports.  Windows DirectIO (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, IOCP queue, sector
alignment, short-EOF handling, buffered fallback) is the Windows `dio` backend, shared by the bulk loader
and the manager rather than living inside one reader class.

### 2.5 Legacy → unified mapping

| before | in the unified design |
|---|---|
| managed `llama_lazy_reader` (`LLAMA_LAZY_BUF_MB`, `AUTO`-only, qwen4exp POSIX only, 4 KiB page arena, private buffered `pread`) | **removed outright**; replaced by the row-granular PLE manager (bounded via `--lazy-size`, unbounded via `on`/auto-large), reusing the `archive/work/ple-residency/` row-store design (row slots, open-addressed index, clock LRU, persistent I/O pool, async prefetch).  No old reader code, env handling or shim is kept |
| `--lazy-mode mlock` / `mlockr`, `LLAMA_LAZY_MLOCK_RESERVE_MIB` | **removed outright** from the CLI grammar, enum and model code; no migration message or tombstone is retained (`mlock`/`mlockr` are simply invalid values).  On r578 their pin path was inert (`lazy_read::add()` returned early on `whole_t::off_or_pin`) and neither mapped 1-to-1 to `off` or `--load-mode mlock` |
| `--lazy-mode off` under `--load-mode mmap` (`add_resident()` mapping bypass) | removed as lazy policy: `off` is the ordinary tensor path under `--load-mode` |
| `LLAMA_LAZY_BUF_MB` | **removed outright** (not read, not warned).  `--lazy-size` / `LLAMA_LAZY_SIZE_MIB` is the one capacity authority |
| `LLAMA_LAZY_IO_THREADS` / `LLAMA_LAZY_READER_STATS` | retained as diagnostics on the unified manager (persistent I/O pool / cache census) |
| `--load-mode mlock` / `mmap+mlock` | retained as residency modifiers, not transports (values kept for C ABI stability) |
| `--load-mode mmap` / `buffered` / `dio` / `none` / `auto` | same names, now the single transport definition for bulk load, manager misses and read-ahead |
| PR #572 `LLAMA_LAZY_DIRECT_IO` + Windows 512 MiB default | dropped; the Win32 DirectIO engine becomes the `dio` backend, and the default policy is the same on every OS |

Also removed with the old private reader, with no compatibility tombstones: `TENSOR_SKIP_MANAGED`,
`add_range()`, `managed_budget`, `add_resident()`, `mlock_ranges`, `llama-loader-mlock.cpp`, the old
qwen4exp private `lazy_reader` branch, `TENSOR_READ_LAZY`'s mmap-only assumption, the `AUTO`→`OFF` downgrade
when `!use_mmap`, and the POSIX-only guards in `scripts/check-windows-portability.sh`.  The loader's
`TENSOR_READ_LAZY` path now owns the decision (`none` / `mapping` / `managed`) and the manager reader for
the manager-capable arch.  Update the gates/records that pass `--lazy-mode mlock*` (`gate-mmb-hc16.sh`)
and regenerate the CLI docs for the option changes.

### 2.6 Fit / residency arithmetic

`resident_bytes()` and the loader share `whole_gate()` so fit decisions and the load agree.  The unified
policy keeps one predicate and charges:

* `off` / `auto` below threshold → the ordinary tensor's bytes as the loader/load-mode places them (same as
  any other weight);
* manager **unbounded** → `0` resident (reclaimable page cache / transport reads);
* manager **bounded N** → `min(N, total marked-table bytes)` **once per model**, including the pool's
  overhead and non-swappable accounting when pinned;
* `--load-mode mlock` / `mmap+mlock` → full tensor/model as today (never double-counting the bounded pool).

The `TENSOR_READ_LAZY` decision must remain independent of the memory-fit pass's `no_alloc`/no-mmap state
(the existing rule in `create_tensor()`).

### 2.7 Read-ahead lessons and the lookahead runway

The bounded manager owns prediction and read-ahead; the lessons from `archive/work/ple-residency/` are
design requirements, not optional notes:

* **Rows are exactly predictable from token ids** (the n-gram hash touches no weights): prefill can enumerate
  and dedup a chunk's rows before the gather (15 ms per 190k tokens; 189 806/189 809 reproduced).  190k
  tokens touch only 0.199 % of rows (54.6 MiB); 32-128 MiB is the measured sweet spot; cache rows, never
  4 KiB pages (~43x amplification).
* **Deliver prefetch jobs in token order**, not sorted by row id (sorting scattered a ubatch through the
  list and drained the whole prefetch before the first gather; dropping the sort was the fix).
* **Size from the predicted row count**, not a fixed MiB: 64 MiB thrashed at 190k tokens (129k fallbacks),
  192 MiB held the corpus's 635k rows.  `--lazy-size N` is the hard cap on the managed row pool; the
  manager declines/clamps a prefetch that does not fit.
* **Lookahead runway:**
  * within one `decode()` call, other ubatches (`n_batch > n_ubatch`) are compute to hide behind;
  * for `batch == ubatch`, predict **chunk k+1** from its token ids before `decode()` chunk k and enqueue its
    fetch — the whole multi-split graph of chunk k (layer/sub-layer, MoE gate/up/down, staged host weights)
    is runway.  This is the `common/` or `tools/server` seam; it is required for the default delivered
    `runme` shape (`-b 6144 -ub 6144`).  A PLE gather is materialised in `llm_graph_input_ple::set_input()`
    before `ggml_backend_sched_graph_compute()`, so the *same* ubatch's splits cannot hide its own gather;
  * a known decode token (sampled at the previous step) is prefetched with its real history through the
    current-batch API in `common/`/`tools/server`; the only lookahead work known before sampling is the MTP
    verify batch.  A single-token stream is still first-touch/latency bound beyond that;
  * keep the prototype's hazards visible via counters: a pass-2 fallback must not take a slot from an
    in-flight prefetch, and a thrashing store can drop an insert silently.
* **Sub-page `O_DIRECT`** is a `dio`-transport read detail (~6× less traffic: 0.6 KiB vs 4.1 KiB per cold
  read); the pool still caches whole rows even if a miss reads a sector/page.  It is not required for the
  page-cache transports (`mmap`/`buffered`/`none`/`auto`).
* Measured payoff (r229 prototype, archived): row store + token-order prefetch, 192 MiB, `-b 24576 -ub 6144`
  = **1736.1 t/s vs 1691.9 delivered** (+2.6 %), fetch 1.7 us/row (4.9 s vs 8.6 s); on-demand row fetch
  without prefetch was a wash, as decode is drive-latency bound.

### 2.8 Files / seams

* `src/llama-model-loader.cpp/.h` — `lazy_read::{wants,add,reader}`: the loader owns the lazy policy, the
  `TENSOR_READ_LAZY` result (`none` / `mapping` / `managed`) and reader creation for the manager-capable
  arch; `use_mmap`/`use_direct_io`, `create_tensor`, `load_all_data`, mapping setup, `weights_resident_bytes`.
* `src/llama.cpp` — params handoff (`ml.lazy.*`), `lazy_size_mib`/`lazy_threshold_mib`.
* `src/llama-model.cpp` — lazy/`use_mmap` downgrade removal, buffer/context setup, `can_prefetch` /
  prefetch path.
* `src/llama-lazy-reader.{h,cpp}` + `tests/test-lazy-reader.cpp` — the row-granular PLE manager and its
  transport read API (POSIX buffered `pread` / `O_DIRECT`, Win32 buffered / DirectIO, one shared row pool).
* `src/models/qwen4exp.cpp`, `deepseek41.cpp`, `gemma4.cpp`, `hy-v4-flash.cpp` — PLE/Engram gather
  contract; qwen4exp uses the unified manager, the other three keep the explicit `on` mapping fallback with
  a warning until ported.
* `src/llama-mmap.cpp` / `llama-mmap.h` — existing Win32 DirectIO (`init_direct_io`) and POSIX `O_DIRECT`
  file backends; extend/centralize for shared cached/uncached use.
* `common/arg.cpp` + generated docs (`tools/cli`, `tools/completion`, `tools/server` via `llama-gen-docs`) —
  option grammar/help; last official block touching `common/arg.cpp` owes the regeneration.
* `common/common.cpp` / `tools/server` prompt loop — history-aware current-batch PLE prefetch and
  one-chunk-ahead lookahead for `batch == ubatch`; the row predictor itself lives in the model manager.
* `src/llama-expert-gtt.cpp` / host-pool transport wiring (`ggml_backend_dev_moe_cache_set_host_fill_mode`
  mapping of `--load-mode`) — align semantics of `none`/`buffered`/`dio`/`auto` with the unified transport.
* `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §4/§19, `INVARIANTS.md` r434, gates listed below.

## 3. Work items (order to spend time)

| # | item | oracle / gate |
|---|---|---|
| **W0** | Confirm the measurement baseline on the current r578 tree: `--lazy-mode off` vs `on`/`auto` (and record that `mlock`/`mlockr` are inert on r578), on qwen4exp and at least one non-qwen4exp `TENSOR_READ_LAZY` arch; Linux and Windows where available. Pin `--load-mode` arms. Record before changing semantics. | rate + RSS/page-cache census + same-seed text; fit arithmetic |
| **W1** | Define the transport read API (cached and uncached reads) and route all consumers (bulk loader, host-expert pool, manager misses, read-ahead) through it; add/centralize POSIX `O_DIRECT` and Win32 DirectIO (salvaging PR #572's engine + mapping release); bounded fills follow `--load-mode` without a cap-driven transport override. | `gate-host-read-transport.sh`, `gate-host-pool.sh`, `gate-stage-keepup.sh`, `gate-prefill-logits.sh`, text identity across transports |
| **W2** | Rework `--lazy-mode` policy: `off` = ordinary tensor (drop `add_resident` special case), `auto` threshold 4096 default with `--lazy-threshold`, `on` = manager regardless; `on` unbounded works under every transport and no longer forces mmap; remove `mlock`/`mlockr` outright with no shim; keep fit predicate single. | lazy-mode text identity across `off`/`on`/`auto` × load modes; fit/over-commit tests; `check-offline-tests.sh` (`test-arg-parser`) |
| **W3** | Add `--lazy-size N` capacity field/knob (and `--lazy-threshold` + env); implement the unified **row-granular PLE manager** for both unbounded (no arena) and bounded (open-addressed row index, clock LRU, persistent I/O pool, per-row readiness, multi-context safety, stats, N total pool bytes, best-effort pinning + pageable/decline fallback) with **predicted-row read-ahead** (token-order jobs; next-chunk lookahead for `batch == ubatch` via common/server, other ubatches, MTP verify; sizing from predicted rows); port the `archive/work/ple-residency/` design; qwen4exp first with explicit `on` fallback for `deepseek41`/`gemma4`/`hy-v4-flash`. | new/updated lazy-mode gate; same-seed text vs `on`/`off`; `-lv 4` cache census non-vacuous; `gate-ple-advise-once.sh` (host gather), `gate-prefill-logits.sh` |
| **W4** | Retire the old private `llama_lazy_reader` glue, `LLAMA_LAZY_BUF_MB` / `LLAMA_LAZY_MLOCK_RESERVE_MIB` handling and all tombstones/migration shims; update `check-windows-portability.sh` rule for the removed POSIX macro; update `ENVIRONMENT.md`/`DIAGNOSTIC.md`/`INVARIANTS.md` and any gate using `--lazy-mode mlock*` (`gate-mmb-hc16.sh`). | `validate-set.sh`, `check-windows-portability.sh --diff-from`, `check-gen-docs.sh`, `check-credit.sh` |
| **W5** | Cross-platform verification: Linux gfx1201/gfx1151/gfx1100 and Windows arms on the same mode matrix — contributor Windows 11 + 1x/2x R9700 `qwen4exp` (IQ3_S/Q4_K_M, ±MTP, Standby List, KLD, bit-exact) and Win32 `dio` unit tests; same-seed greedy text, prefill-logit KLD, memory/Standby / RSS census; check `check-shlib-symbols.sh` on both config shapes. | gates per changed file (`MANIFESTS.md` quick table), plus Windows evidence is the contributor's until validated here |
| **W6** | Record and credit: `WORKLOG.md`, `patches/README.md` block notes, `INVARIANTS.md`, `CONTRIBUTORS.md` if PR #572 code is used; answer/close PR #572 per the final outcome. | record audit / `check-credit.sh` |

**Nothing here is cut into `patches/` until the maintainer decides the block shape** (a new block or an
amendment to the loader/CLI blocks is a maintainer decision, `AGENTS.md`).  No `TODO` row is opened here
without the same approval.

## 4. Deferred / not in this cut

* Fit-aware `auto` that chooses a bounded size from free RAM automatically (the explicit
  `--lazy-size`/`--lazy-threshold` axes are the v0.2 contract; any automatic sizing is a later measured
  refinement).
* A persisted PLE heat map (the bounded pool uses predicted rows + LRU; cross-request heat is not required).
* Decode read-ahead of an unsampled future token (a known token is prefetched via the current-batch API;
  the MTP verify batch is the only pre-sampling lookahead batch).
* Splitting residency out of `--load-mode` as a separate API axis (keep `mlock`/`mmap+mlock` values for C ABI
  and upstream compatibility; revisit only in a later API pass).

## 5. Background facts verified on r578 (for the implementation session)

* `--lazy-mode mlock`/`mlockr` are inert on r578: `lazy_read::add()` returns `false` at
  `whole_t::off_or_pin` before populating `lazy.pin` (the table behaves as a normal mapped tensor while
  `resident_bytes()` still charges the whole table).  Their retirement loses no working behaviour.
* `LLAMA_LAZY_BUF_MB` is read only when `lazy_mode == AUTO` (`src/llama.cpp`) and only qwen4exp on POSIX
  has the managed gather hook; `deepseek41`, `gemma4` and `hy-v4-flash` mark the same table
  `TENSOR_READ_LAZY` without a managed consumer, and Windows compiles the qwen4exp branch out.
* The upstream `auto` threshold is a hard-coded `constexpr size_t auto_min_size = 4ull * 1024 * 1024 * 1024;`
  in `src/llama-model-loader.cpp` (no env/CLI knob today); v0.2 exposes it as `--lazy-threshold` default
  4096 MiB.
* `mlock`/`mlockr` are not 1-to-1 with `off` or `--load-mode mlock`; `--mlock`/`--no-mmap`/`use_mlock` are
  not in the `c4b6890f8` base, so `LLAMA_LOAD_MODE_MLOCK`/`MMAP_MLOCK` values must stay for C ABI stability.
* Contributor Windows validation scope (PR #572 author): Windows 11 + 1x/2x R9700 (`gfx1201`) on qwen4exp
  (`Qwen3.8-Flash-Next` IQ3_S and Q4_K_M, ±MTP, Standby List, KLD, bit-exact text) plus Win32 `dio` unit
  tests; no local weights for `deepseek41`, `gemma4` or `hy-v4-flash` (hence qwen4exp-first with explicit
  `on` fallback).

## 6. Constraints / do-not list

* Do not add another private transport or another Windows-only default-on path while this design is open.
* Do not force unbuffered I/O or override `--load-mode` because `--lazy-size` is set: the cap limits the
  managed row pool only.  `mmap`/`buffered`/`none`/`auto` accept the page cache and its eviction;
  `--load-mode dio` is the strict no-page-cache hard-bound choice.
* Do not resurrect a 4 KiB page arena for the bounded cache: the cache unit is one **row/entry** of the
  marked table, and its disk reads go through the `--load-mode` transport.
* Do not leave a second PLE-management path outside the unified manager: `--lazy-mode off` bypasses it
  (ordinary tensor); every non-`off` manager mode is the manager's responsibility.
* Do not keep migration shims, env notices or tombstones for the retired managed PLE reader,
  `--lazy-mode mlock`/`mlockr`, `LLAMA_LAZY_BUF_MB` or `LLAMA_LAZY_MLOCK_RESERVE_MIB`: remove them outright
  (old option values are ordinary invalid input).
* The `--load-mode` transport table and the fit arithmetic must be updated together; a change to one without
  the other is the defect class r434 already recorded.
* Text/hash purity is the first oracle; rate or memory claims need their own census and an idle box
  (`AGENTS.md` *Verify* / `GREEDY-PURITY.md`).  Never judge a prefill-kernel-adjacent change by text alone.
* This is scoping work: do not apply anything in this directory to `~/llama.cpp` or to `patches/` without the
  maintainer's explicit direction, and do not open a `TODO` row without asking.
* `archive/work/ple-residency/` is reference only (do not apply its r229 patches directly); port its design
  to the current tree.
* PR #572's Win32 DirectIO and mapping-release code is the contributor's work: if used, credit
  `zhq445078388` (`yikuaier <445078388@qq.com>`) in the shipping patch and `CONTRIBUTORS.md`.

## 7. Implementation progress — 2026-12-21 session (branch `load-lazy-mode-unification` in `~/llama.cpp`)

**Status: first implementation cut done in the working chain, not yet re-cut into `patches/` (the block shape is
still the maintainer's decision).**  The focus model for this cut is `/llm/models/Qwen4/35B-A3B/Q8_0/`; the
Qwen3.8 Flash-Next IQ3_XXS shape is the next validation target.

### What landed in the working chain

* **Axes / CLI / API:** `--lazy-mode` is `off` / `auto` / `on` only; `--lazy-size N` (MiB, default 0 = unbounded)
  and `--lazy-threshold N` (MiB, default 4096) are new options with env aliases `LLAMA_LAZY_SIZE_MIB` /
  `LLAMA_LAZY_THRESHOLD_MIB`; `llama_model_params` gained `lazy_size_mib` and `lazy_threshold_mib`;
  `llama_lazy_mode` keeps `OFF=0/AUTO=1/ON=2` and removes `MLOCK`/`MLOCKR`; `--lazy-mode mlock`/`mlockr` are
  gone (ordinary invalid values, no shim; cleanup completed in the final cleanup step below), and
  `LLAMA_LAZY_BUF_MB` / `LLAMA_LAZY_MLOCK_RESERVE_MIB` are not read at all.  Generated CLI docs were
  regenerated (`llama-gen-docs`).
* **Policy:** `lazy_read::wants()` is the one predicate (off = never; auto = only above threshold; on = always).
  `off` and auto-below are ordinary tensors under `--load-mode` (`add_resident` and its mapping bypass are gone).
  The AUTO->OFF downgrade when `!use_mmap` and the `--lazy-mode mlock` pin machinery (`llama-loader-mlock.cpp`,
  `lazy.pin`, `mlock_ranges`, `llama_mlock::release`) are removed.  `--lazy-mode on` unbounded no longer forces
  mmap: qwen4exp uses the mapping path only for `mmap`/`mmap+mlock`/`auto`-resolved-mmap, and a read-through
  manager for buffered/dio/none/non-mmap-auto.
* **Unified manager (`src/llama-lazy-reader.{h,cpp}`):** row-granular store replacing the 4 KiB page arena:
  open-addressed row index, clock-LRU row slots, persistent I/O workers, per-row readiness and gather pinning,
  multi-context serialisation, best-effort pool pinning with pageable fallback, headroom refusal of an
  impossible cap, bounded budget accounting for slots + index + worker scratch, cache/fallback/prefetch/eviction
  census, and `prefetch()` (token order preserved).  Unbounded mode has no arena and reads rows through the
  selected transport.  Transports: POSIX buffered `pread` and `O_DIRECT` (sector-aligned bounce, short-EOF
  handling), Win32 `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` with sector alignment/EOF handling and
  buffered fallback, plus the PR #572 Windows mapping release (`@zhq445078388` credit owed if this ships).
* **Bounded transport rule:** bounded qwen4exp tables open a dedicated unbuffered handle (also under
  `--load-mode mmap`/`buffered`/`none`); if unbuffered I/O is refused, or host headroom cannot support the
  reservation, the cap is **declined with a WARN** and the manager falls back to unbounded `on`.  No abort/OOM.
* **qwen4exp integration:** reader hooked into `load_arch_tensors`; `ple_prefetch(const llama_batch_ext &)` is a
  new model virtual called once per `llama_context::decode()` batch, using a factored `qwen4exp_ple_rows()` hash
  shared with `set_input()`.
* **Fit/residency arithmetic:** `weights_resident_bytes()` charges `min(N, marked table bytes)` once per model
  for the bounded pool, 0 for unbounded, and full bytes for `off`/auto-below; `memory_breakdown()` also reports
  the bounded pool as host RAM.  The loader only builds a mapping for tensors that really use it (separate
  `mapping_tensors` vs prefetch-excluded `ranges`).
* **Tests/gates:** `tests/test-lazy-reader.cpp` rewritten for the row store (unbounded, bounded, eviction,
  prefetch, O_DIRECT, declined-too-small budget, threaded gather); `test-llama-archs` fixture uses
  `lazy_mode=ON` + `lazy_size_mib`; `scripts/gate-mmb-hc16.sh` uses `--lazy-mode on` instead of removed `mlock`.

### Verification on Qwen4 35B-A3B Q8_0 (gfx1201 x3, `--load-mode mmap` unless noted)

* **W0 baseline (pre-change r578):** `off` rss 23.8 GiB / 16.1 s; `auto`/`on` rss 2.59 GiB / 11.4 s; `mlock` and
  `mlockr` measured identical to `on` (their pin path was inert).  PLE table = 20 752 MiB.
* **Post-change text identity:** six arms — `off` (mmap), `auto` (mmap), `auto --lazy-threshold 30000` (bypass),
  `on --lazy-size 64` (mmap, bounded O_DIRECT), `on --load-mode buffered` (unbounded buffered manager), and
  `on --load-mode dio` (unbounded direct manager) — all produced **91 chars, sha `791f304ef947`**.
  `off` rss fell to 2.59 GiB (ordinary mapped tensor, no resident copy); bounded 64 MiB rss ~2.64 GiB.
  Bounded run census: `budget 67108862 bytes`, prefetch/hits/misses non-zero, 0 fallbacks/evictions on the
  short prompt.  `--lazy-size 200000` declined with a WARN (`MemAvailable` headroom) and fell back to unbounded
  mapped `on`.  Env aliases and CLI-over-env precedence verified (`LLAMA_LAZY_SIZE_MIB=64` + CLI 128 -> 127 MiB).
* **Qwen3.8 Flash-Next IQ3_XXS sanity (the second PLE model):** `off` (14.50 s, rss 2.997 GiB),
  `auto` (13.83 s, rss 2.996 GiB) and `on --lazy-size 64` (13.88 s, rss 3.056 GiB) all produced the same
  58-char greedy text (`sha=7340ec1a5889`); bounded census read 920 hits / 144 misses / 108 000 bytes read /
  1 056 prefetched / 0 fallbacks / budget 67 108 799 bytes.
* **Tests:** `test-lazy-reader` PASS, `test-arg-parser` PASS, `test-llama-archs -a qwen4exp` PASS.
  (`test-llama-archs -a gemma4` aborts in `gemma4_prune::set_input` identically on the unmodified baseline tree —
  pre-existing, not from this change.)


### Follow-up session — 2026-12-21 (lookahead seam, loader-owned manager, parallel gather)

**Working chain:** `~/llama.cpp` branch `load-lazy-mode-unification`, commit after `3022ae8d5`; delivery
record updated in this file only (not cut into `patches/`).

* **Next-chunk lookahead seam (W3):** added the public `llama_ple_prefetch` request and
  `llama_model_prefetch_ple` / `llama_context_prefetch_ple` APIs (`include/llama.h`, `src/llama.cpp`),
  with a model virtual implemented by qwen4exp (`src/models/qwen4exp.cpp`) that hashes the next chunk's
  tokens with their positions and preceding-token history using the same `qwen4exp_ple_rows()` helper as
  the gather.  Wired before the current decode in `common/common.cpp` (`common_prompt_batch_decode`,
  called from `tools/completion/completion.cpp`) and at the end of the server's `pre_decode()` prompt
  assembly (`tools/server/server-context.cpp`), per slot and stopping at media placeholders.  The
  existing `llama_context::decode()` batch prefetch stays for multi-ubatch and MTP verify.
* **Loader-owned unified manager (polishes §2.5):** `TENSOR_SKIP_MANAGED` and
  `lazy_read::add_range()` are removed.  `lazy_read::add()` now owns the `TENSOR_READ_LAZY` decision and
  reader creation for the manager-capable arch (qwen4exp): `none` (ordinary tensor), `mapping` (model
  mapping path, including unbounded+mapped), or `managed` (metadata-only tensor, no data allocation; the
  reader is exposed via `ml.lazy.reader`).  qwen4exp's load block is reduced to one `create_tensor(...,
  TENSOR_READ_LAZY)` call plus `lazy_reader = ml.lazy.reader`.
* **Unported `TENSOR_READ_LAZY` arches (`deepseek41`, `gemma4`, `hy-v4-flash`):** kept on the explicit
  model-mapping fallback; the loader warns that the arch has no unified-manager integration yet and that
  explicit `--lazy-mode on` is not honoured there.  Porting them is still follow-up work (they have no
  local weights here).
* **Parallel gather dequant:** `llama_lazy_reader::gather()` now fans out prompt-sized per-row
  dequantization across threads (bounded path after all slots are ready; unbounded path also spreads the
  transport reads with per-worker scratch) using the same `LLAMA_PLE_THREADS` ceiling / one-thread-per-
  4096-rows rule as the mapped host gather; decode-sized gathers stay on the calling thread.

### Verification (follow-up session, gfx1201 x3, `HIP_VISIBLE_DEVICES=0,1,2`, `ROCBLAS_USE_HIPBLASLT=0`)

* **Qwen4 35B-A3B Q8_0** (`-c 8192 -b 6144 -ub 6144`, fixed prose prompt): `off`, `auto`,
  `auto --lazy-threshold 30000` (bypass), `on --lazy-size 64`, `on --load-mode buffered`,
  `on --load-mode dio` -> all **89 chars, sha `3b97c5f1e776`**.  Bounded 64 MiB census:
  `1000 hits, 112 misses, 132736 bytes read, 864 prefetched`, budget 67108862 B, pinned.
  `on --load-mode buffered` prompt ~3237 t/s vs ~3475 `off`; `dio` ~1482 t/s on that short prompt
  (per-row unbuffered overhead; text identical).
* **Bounded eviction/prefetch-drop on a long diverse prompt** (~18k tokens, `-c 32768 -b 6144 -ub 6144`,
  `on --lazy-size 4`): text identical to `off` (`51 chars sha=b7ac86fae185`); census
  `35414 hits, 252265 misses, 43496472 bytes read, 67562 prefetched, 510438 prefetch dropped,
  297476 evictions, 0 fallbacks`, budget 4194201 B, pinned.
* **Cap decline:** `on --lazy-size 200000` (195 GiB) on Qwen4 declined with the headroom WARN, fell back
  to unbounded mapped `on`, text `3b97c5f1e776`.
* **Qwen3.8 Flash-Next IQ3_XXS** (`-c 8192 -b 6144 -ub 6144`, `-n 16`): `off`, `auto`,
  `auto --lazy-threshold 30000`, `on --lazy-size 64`, `on --load-mode buffered`, `on --load-mode dio`
  -> all **101 chars, sha `a54ec7c7de1e`**.  Bounded 64 MiB census: `1176 hits, 112 misses, 126720 bytes
  read, 1296 prefetched`, 0 drops/evictions, budget 67108799 B, pinned.
* **Server prompt-assembly seam smoke:** `llama-server` Qwen4 `-c 32768 -b 6144 -ub 6144 --lazy-mode on
  --lazy-size 64` on an 18 075-token prompt completed; census `282840 hits, 24 misses, 37599512 bytes
  read, 276443 prefetched, 0 drops/evictions`.
* **Tests/gates:** `test-lazy-reader` PASS, `test-arg-parser` PASS, `test-llama-archs -a qwen4exp` PASS
  (6/6, `gemma4` remains the known pre-existing failure).  `scripts/gate-ple-advise-once.sh` PASS
  13/13 on Qwen4 (`ref`/`off` 177 chars sha `929084967b01`, `dec`/`decoff` 156 chars
  sha `ecad54757071`, 1 reclaim reset, no GPU faults).

### Transport-authority correction (maintainer ruling, 2026-12-21)

The first cut's bounded path forced an unbuffered handle whenever `--lazy-size N` was set,
including under `--load-mode mmap`/`buffered` (design §2.4's real-bound rule).  That silently
overrode `--load-mode`, which is the user's transport choice: choosing `mmap` means the page cache
is accepted.  Corrected in the working chain:

* `--load-mode` is the read authority for **all** manager fills, bounded included.  Only
  `--load-mode dio` uses `O_DIRECT`/unbuffered reads; `mmap`/`mmap+mlock`/`buffered`/`none`/`auto`
  use the page-cache-backed read path.  A failed unbuffered open under `dio` falls back to buffered
  with the reader's WARN, matching the unbounded `dio` arm.
* `--lazy-size N` caps the managed row pool only, not the OS page cache; a hard read bound is
  `--lazy-size N --load-mode dio`.  The headroom / too-small-budget cap decline still applies.
* Measured on the same Qwen4 8k-prompt + 2000-token arm: bounded 1024 MiB with `--load-mode mmap`
  now logs `transport buffered`, keeps the same text (`3292 chars sha=7925891e1d4f`) and census
  (`0 misses`, `55385 prefetched`, `0 evictions`, `0 drops`), and reads 4534 t/s prompt / 92.7 t/s
  gen — the remaining gap to the mmap gather path is the row-store copy/prefetch/worker overhead
  (the manager still does row-granular preads/copies rather than reading the mapping directly),
  not the forced O_DIRECT 4K amplification.  Mapping-backed bounded fills and raising the default
  worker count remain follow-up optimizations.

### Bounded/no-churn parity investigation (2026-12-21)

The bounded 1024 MiB arm (`--lazy-mode on --lazy-size 1024`) was still slower than
`--load-mode mmap --lazy-mode on` even though the census showed no churn (71,106 unique rows,
0 evictions, 0 drops, 0 fallbacks; occupancy ~1% of the pool).  Census split showed the causes:

* **Read-ahead was logically working** (prompt-only bounded: 0 misses, 55,385 prefetched, 95,955
  hits; `LLAMA_PLE_NOPREFETCH=1` read 55,297 misses and 3513 vs 4498 t/s), but the row store still
  ran every row through a job: hash insert + slot allocation + `pread` + copy into the arena, then
  `gather()` lock/map/pin/dequant and a scratch->graph-input copy.  The unbounded mmap path reads
  the mapped page directly and dequantizes straight into the graph input, with no per-row job,
  syscall or arena copy.
* **Lookahead FIFO inversion:** next-chunk advisory prefetch jobs were enqueued before the
  current batch's jobs, so the current gather waited behind its successor's backlog.
* **Decode prefetch used missing history:** the batch-prefetch path on a single-token decode
  hashed an EOS-reset row (all predecessors absent from the batch), wasting ~6.8k cold reads per
  2000 tokens while the true ~8.9k new rows still missed.  The server prompt path also had no
  current-batch history-aware prefetch.
* **Under-provisioned I/O workers:** bounded reader defaulted to 4 threads for row-granular
  reads.  `LLAMA_LAZY_IO_THREADS=16` raised bounded prompt 4498 -> 5524 t/s (prefill only).

Fixed in the working chain:

* dual-priority job queue: advisory lookahead jobs are low priority, current-batch/gather jobs
  overtake them;
* gather completion waits on a pending-slot counter instead of driving a per-row `notify_all`
  scan of the whole pinned list;
* default I/O workers scaled to `min(16, max(4, hardware_concurrency))`;
* history-aware current-batch prefetch (`llama_ple_prefetch` now carries `low_priority`), wired
  into the server `pre_decode()` for both prompt chunks and the generated decode token, and into
  `common_prompt_batch_decode`; qwen4exp's batch fallback prefetch skips tokens whose predecessor
  history is not in the batch instead of guessing an EOS-reset row.

Measured on the same Qwen4 8k-prompt + 2000-token arm (`--load-mode mmap -b 2048 -ub 2048`,
greedy sha `7925891e1d4f`):

* bounded 1024 MiB: **5967 t/s prompt / 95.4 t/s gen** (census full run: 111,395 hits, **0
  misses**, 64,220 prefetched, 0 drops/evictions), against `off`/`on` ~5930 t/s prompt / 96-98 t/s
  gen.  Prefill now matches; the remaining ~1-2 % decode gap is the row-store gather/dequant/copy
  path versus direct mapped host gather (and cancels only when rows are served from the mapping
  without the arena copy).
* `--lazy-mode on` (unbounded mapped) and `off` are unchanged.

### Spec sync + legacy cleanup (2026-12-21)

* Design §2.3/§2.4/§2.5/§2.7/§2.8/§3/§6 corrected to the maintainer ruling: `--load-mode` is the single
  read authority in bounded and unbounded mode; `--lazy-size` caps the managed row pool only; page-cache
  transports accept page cache and system eviction; `--load-mode dio` is the strict no-page-cache bound.
  The old "real-bound rule" forcing unbuffered handles/dedicated handles/decline on bounded is removed
  from the spec.
* Retired the last remnants of the old private managed PLE reader with no tombstones: removed the
  `LLAMA_LAZY_BUF_MB` / `LLAMA_LAZY_MLOCK_RESERVE_MIB` env notices (`src/llama.cpp`), the special
  `mlock`/`mlockr` rejection messages and help note (`common/arg.cpp`, `tools/llama-bench/llama-bench.cpp`),
  stale comments referencing removed `lazy_read::mlock_ranges` / `llama-loader-mlock.cpp` / old `mlock`/
  `mlockr` modes, and regenerated CLI docs.  `--lazy-size` help now states that the cap covers the managed
  row pool only and that `--load-mode` remains the transport.
* Tests re-run after the cleanup: `test-lazy-reader` PASS, `test-arg-parser` PASS,
  `test-llama-archs -a qwen4exp` PASS 6/6; generated docs regenerated via `llama-gen-docs`.

### Remaining after follow-up session

1. **Delivery cut:** still blocked on the maintainer's block-shape decision; then update
   `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §4/§19, `INVARIANTS.md` r434, `patches/README.md` block notes,
   `CONTRIBUTORS.md` (PR #572 `zhq445078388` / `yikuaier <445078388@qq.com>` credit), `WORKLOG.md`, and
   cut/update the lazy-mode gate.
2. **Other `TENSOR_READ_LAZY` arches:** port `deepseek41` / `gemma4` / `hy-v4-flash` gather+prefetch to
   the unified manager (or keep the documented/warned mapping fallback); no local weights for them here.
3. **Further validation:** prefill-logit KLD on the manager paths, idle-box timing comparison for the
   lookahead seam, bounded long-prompt Flash-Next eviction/prefetch-drop, Windows `dio` unit tests and
   the contributor's R9700 arms.
4. The unbounded `--load-mode dio` prefill path is still per-row unbuffered reads (text-exact, slower on
   small prompts); sub-page O_DIRECT coalescing from §2.7 remains follow-up if timing shows it matters.

### Still open / next session

> **Superseded 2026-12-21 by the code-review fix pass below.**  The lookahead seam and loader-owned manager
> listed here are already implemented, and the review-fix pass adds the loader-owned single-table guard,
> Windows portability blocker fix, recoverable I/O, prefetch-history parity, hash reclamation, page-rounded
> budgets, the `threads_batch` gather ceiling and tests.  Items 1-5 here are kept as historical notes; use the
> **Remaining pre-release obligations** at the end of the review-fix section below.

1. **Next-chunk lookahead for `batch == ubatch`:** the current prefetch covers one decode batch (multi-ubatch
   `n_batch > n_ubatch` and MTP verify) via `llama_context::decode()`; the `common/` and `tools/server` seam
   that predicts chunk k+1 before `decode()` chunk k (the delivered `-b 6144 -ub 6144` shape) is **not yet
   wired**.  Needs a small public model prefetch API (tokens + positions) and calls from the server prompt
   assembly / `common_prompt_batch_decode`.
2. **Polish against the design text:** decide whether to retire `TENSOR_SKIP_MANAGED`/`add_range()` entirely by
   moving qwen4exp's manager-owned table into the loader's `TENSOR_READ_LAZY` path (currently the manager owns
   the reader and the metadata-only tensor still uses `TENSOR_SKIP_MANAGED`); port prefetch/read-ahead to the
   other three `TENSOR_READ_LAZY` arches explicitly (today they log the fallback).
3. **Unbounded manager prefill dequant:** `gather()` currently dequantizes on the calling thread; the mapped
   host-gather path retains its thread fan-out.  Measure and parallelise if the bounded/unbounded non-mmap
   prefill rate needs it.
4. **Validation matrix:** Qwen3.8 Flash-Next IQ3_XXS (`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/`), bounded
   pool on long prompts with evictions/prefetch drops, KLD/prefill-logits, load-mode matrix, idle-box timing,
   Windows `dio` unit tests + contributor R9700 validation (PR #572).
5. **Delivery cut:** update `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §4/§19, `INVARIANTS.md` r434, the
   block/`patches/README.md` notes, `CONTRIBUTORS.md` credit for PR #572's Win32 engine/mapping release, and
   `WORKLOG.md`; add/update the lazy-mode gate; re-cut into the maintainer-approved block (block shape decision
   still required before touching `patches/`).

---

## Code-review fix pass and final Linux validation — 2026-12-21 (second session)

**Working chain state:** `~/llama.cpp`, branch `load-lazy-mode-unification`, HEAD `ee685a156` plus the
working-tree changes below (13 modified files, **uncommitted** — the working-chain commit/cut is part of the
release-promotion decision).  Delivery repo: `~/llama-cpp-rdna-boosts` `main`, with `CODE-REVIEW.md` and this
record committed together.  No `patches/`, `TODO`, tags, releases, commits or pushes were made in the working
chain by this session.

### Review decisions (validated, rejected or narrowed before implementation)

* **#1 Windows `close()` blocker — accepted and fixed.**  `close_fds()` is now a POSIX-only helper used by
  both constructor failure and `shutdown()` (no-op on Windows).  In addition, the Windows `cfg.fd` path was
  found to store the same borrowed `_get_osfhandle` handle in every worker slot and would have called
  `CloseHandle()` on it repeatedly; it is now marked borrowed (`win_owns_handles=false`) and not closed by
  the reader.  Path-opened handles remain owned and closed once.
* **#2 per-model shared pool — implemented as a hard single-table guard + accounting, not a shared
  multi-table manager.**  `qwen4exp` currently marks exactly one table (`per_layer_token_embd.weight`).  A
  true multi-table pool needs a descriptor/row-namespace registry and multi-table eviction/index semantics
  that do not exist yet; the guard refuses a second managed marked table in `add()` and
  `weights_resident_bytes()`, and fit/load charge the accepted pool once per model.  The design's “shared
  across all marked tables” sentence still needs maintainer sync or a future multi-table port.
* **#3 stale `loader_use_mmap` — accepted and fixed, plus one extra mutation path.**  Synced after the
  `AUTO`/`mmap_support` downgrade in `llama_model.cpp`, and also after `llama-expert-gtt.cpp` forces
  `use_mmap=true` for the GTT arena arm (preserves r344's lazy PLE-on-mapping behavior).
* **#4 cap acceptance / fit ordering — accepted and fixed.**  Added shared
  `llama_lazy_reader::plan_budget()` and loader `lazy_read::resolve_cap()`, consumed by the fit `no_alloc`
  pass, `weights_resident_bytes()` and real `add()`.  `size_bytes` is never mutated; the accepted pool bytes
  are stored separately; headroom/too-small cap decline is warned distinctly from transport-open/allocation
  failure; a bounded reader is created with the prechecked accepted budget; open/alloc failure falls back to
  unbounded/mapped with a separate warning.
* **#5 Windows DirectIO fallback / short EOF — accepted and fixed.**  Open fallback now sets
  `direct=false`; runtime failure latches `direct_degraded` (one fallback event, later rows stay buffered;
  POSIX now also has a runtime buffered fallback); `win_read_at()` returns an error status + byte count and
  callers compare `got >= need` (old `need > want + head` was always false).
* **#6 `--load-mode auto` adaptive ladder — narrowed, not wired.**  The existing adaptive
  `map→buffered→dio` ladder lives in the CUDA host-pool module and cannot be shared through the llama/CUDA
  ABI without a new interface and validation.  The manager's `auto` uses page-cache buffered reads
  (unbounded+mapped uses the model mapping); `--load-mode dio` is the explicit unbuffered arm.  This is
  stated in the reader/loader comments; the delivery spec/README wording still needs maintainer sync.
* **#7 recoverable `GGML_ABORT`s — accepted and fixed.**  Constructor invalid config/declined cap returns
  `init_status`; `read_row()`/`gather()` return failure; worker failures mark slots failed and are cleaned
  up; scratch OOM returns `false`; qwen4exp throws a `runtime_error` on gather failure and
  `prepare_ubatch()` catches `set_inputs()` exceptions as graph failure.  No `GGML_ABORT`/`GGML_ASSERT`
  remains in `llama-lazy-reader.cpp`.
* **#8 prefetch history parity — accepted and fixed conservatively.**  Request prefetch skips a token when a
  required predecessor cannot be proven instead of guessing EOS; `LLAMA_TOKEN_NULL`/embedded rows map to
  `ple_embd_token`; mixed/embd batches resolve by ubatch order with pseudo-positions.  `common` supplies
  real positions and only uses the `all_tokens` tail as history when `p0 == offset` (no context-shift/session
  gap); server counts embedded/media placeholders in `start`, preserves them in the run, and resets
  next-chunk history across media.
* **#9 hash tombstones — accepted and fixed.**  Explicit tombstones, erase-on-evict/failure, tombstone count
  and in-place rehash at threshold.  Fixed a subtle ordering issue: clear slot row/state *before*
  `erase_slot()` so a rehash triggered by erase cannot resurrect the evicted slot.
* **#10 page-rounded budget / pinning — accepted and fixed.**  Pool budget is page-rounded up within the
  requested cap (`67108864 B` for 64 MiB and `4194304 B` for 4 MiB, not 67,108,862 / 4,194,201).  Only the
  row arena is pinned; index/scratch are documented/logged as pageable.
* **#11 gather thread ceiling — accepted and fixed.**  `gather(..., max_threads)` clamps fan-out;
  qwen4exp passes `cparams.n_threads_batch`, matching the mapped host gather's
  `LLAMA_PLE_THREADS`/hardware/`--threads` rule for both bounded dequant and unbounded read/dequant.
* **#12 tests — implemented as far as this Linux box allows.**  `test-lazy-reader` is now path-based and
  portable (POSIX-only fd/rlimit cases guarded), with headroom decline, invalid config, too-small,
  pageable fallback (`RLIMIT_MEMLOCK=0`), duplicate/in-flight prefetch suppression, drop cap, low-priority
  prefetch, short EOF, threaded clamp, tombstone/eviction churn, concurrent prefetch-vs-pinned-gather and
  page-rounded budget checks.  `test-llama-archs` exercises the qwen4exp prefetch API in its roundtrip.
  Real Windows DirectIO compilation/run and the contributor's Windows 11 + R9700 arms remain owed.
* **#13 stale comments / dead resident remnants — fixed in the working chain.**  Removed
  `ctx_key.resident`/`is_resident` and dead resident-context comments; updated stale comments in
  `llama-model-loader.{h,cpp}`, `llama-lazy-reader.h`, `llama-model.cpp`, `llama-expert-gtt.cpp`.  Delivery
  docs/script comments outside the working chain (e.g. `check-windows-portability.sh`) remain for the cut.

### Working-chain file changes (13 files, uncommitted)

- `src/llama-lazy-reader.h` / `src/llama-lazy-reader.cpp` — shared plan/cap status, close/handle ownership,
  recoverable I/O, hash tombstones/rehash, page-rounded budget, thread limit, census errors, Windows
  DirectIO fallback/EOF, `auto` narrowing comment.
- `src/llama-model-loader.h` / `.cpp` — single-table guard, shared cap resolution, fit/cap agreement,
  warning distinction, removal of resident context remnants.
- `src/llama-model.cpp`, `src/llama-expert-gtt.cpp` — `loader_use_mmap` sync on both mutation paths and
  dead-comment cleanup.
- `src/models/qwen4exp.cpp`, `src/models/models.h` — history-correct prefetch, mixed/embd mapping, gather
  error/thread handling, census `errors`.
- `src/llama-context.cpp` — recoverable `set_inputs()` exception handling in `prepare_ubatch()`.
- `common/common.cpp`, `tools/server/server-context.cpp` — position/history-correct current/next-chunk
  prefetch and server placeholder/start accounting.
- `tests/test-lazy-reader.cpp`, `tests/test-llama-archs.cpp` — expanded portable tests + prefetch API test.

### Tests, gates and delivery checks (final working tree)

All passed:

* `./build-rocm/bin/test-lazy-reader` — all tests passed
* `./build-rocm/bin/test-arg-parser` — all tests OK
* `./build-rocm/bin/test-llama-archs -a qwen4exp` — 6/6 passed
* `scripts/check-windows-portability.sh --root ~/llama.cpp --diff-from 08a0c5e7e` — OK: 23 files scanned,
  0 unguarded POSIX calls, 0 keyword-macro collisions, 0 POSIX-only types, no `<stdexcept>` gap
* `scripts/check-gen-docs.sh ~/llama.cpp` — OK (generated CLI docs match)
* CPU-only build `~/llama.cpp/build-cpu-tests` +
  `scripts/check-offline-tests.sh --build-dir ~/llama.cpp/build-cpu-tests --jobs 16` —
  `OFFLINE_TESTS=PASS (4 environment-exempt test(s))` (`test-conversion-fp8`, `test-jinja-py`,
  `test-kv-cache-scales`, `test-tokenizers-ggml-vocabs`)
* `scripts/gate-ple-advise-once.sh` — 13/13 checks passed (ref 177 chars `929084967b01`, dec 156 chars
  `ecad54757071`, GPU journal clean)
* `git diff --check` — clean

### Final Linux performance / text / census validation

Built with `~/bin/build-llama-rocm` (whole `all` profile).  No benchmarks run in parallel.  Text arms used no
`-lv`; census arms used `-lv 4` and `-n 1` (separate runs).  Common shape:

```bash
env HIP_VISIBLE_DEVICES=0,1,2 ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
/usr/bin/time -f 'TIME wall=%e rss_kb=%M' \
  ~/llama.cpp/build-rocm/bin/llama-cli -m <model> -ngl 99 -sm layer -fa on -t 15 \
  -c 8192 -b 6144 -ub 6144 --seed 42 --temp 0 -n <32|16|1> \
  --no-display-prompt --single-turn -p "$(cat prompts/prose-rdna-boosts.txt)" <arm flags>
```

Prompts: `prompts/prose-rdna-boosts.txt` (sha256 `fabdec65…`, 5246 tokens); long-diverse arm used
`prompts/kld-corpus-35b-in-domain.txt` (92,892 B) with `-c 32768 -b 6144 -ub 6144`.

#### Qwen4 35B-A3B Q8_0 (`Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf`)

All text arms produced **181 chars, sha `330a69ed41bd`**.

| Arm | Prompt / Gen t/s | Wall s | RSS GiB | Manager census / notes |
|---|---:|---:|---:|---|
| `off` (`--load-mode mmap`) | 3931.3 / 56.9 | 12.83 | 3.57 | no manager/reader; an earlier repeat of the same arm read 4666/56.7 (single-run variance) |
| `auto` (`--load-mode mmap`) | 4659.0 / 58.9 | 12.61 | 3.57 | active: unbounded, mapped transport (host mapping path) |
| `auto --lazy-threshold 30000` | 4642.0 / 58.3 | 12.41 | 3.57 | bypass (below threshold) |
| `on` (`--load-mode mmap`) | 4648.5 / 58.5 | 12.48 | 3.57 | active: unbounded, mapped transport |
| `on --lazy-size 64` | 4108.7 / 56.7 | 12.62 | 3.33 | text: 55,777 hits, 0 misses, 7,578,056 B, 55,721 prefetched, 0 drops/evictions/fallbacks/errors, budget 67,108,864 B. `-lv4`: 55,281 hits, 0 misses, 7,514,952 B, 55,257 prefetched, 0 drops/evictions/fallbacks/errors, budget 67,108,864 B, **pinned**, transport **buffered** |
| `on --load-mode buffered` | 3119.5 / 54.3 | 12.85 | 3.28 | text: 0 hits, 84,848 misses, 11,539,328 B, 0 prefetched, 0 drop/evict/fallback/errors, budget 0. `-lv4`: budget 0, **pageable**, **buffered**, 84,352 misses, 11,471,872 B |
| `on --load-mode dio` | 2780.6 / 53.7 | 10.28 | 3.55 | text: 0 hits, 84,848 misses, 11,539,328 B, 0 prefetched, 0 drop/evict/fallback/errors, budget 0. `-lv4`: budget 0, **pageable**, **unbuffered**, 84,352 misses, 11,471,872 B |
| `on --lazy-size 200000` (cap decline) | 4655.2 / 58.2 | 12.26 | 3.46 | `-lv4`: `--lazy-size 200000 MiB DECLINED ... exceeds 90% of available host memory; falling back to unbounded manager`; active unbounded mapped transport, same text |
| Long `off` | 4508.5 / 51.5 | 16.63 | 4.20 | text **597 chars, sha `e64371bf5323`** |
| Long `on --lazy-size 4` | 3470.1 / 52.7 | 18.51 | 3.40 | same text **`e64371bf5323`**; text: 35,105 hits, 224,914 misses, 48,575,800 B, 132,261 prefetched, **887,811 dropped**, **335,041 evictions**, 0 fallbacks/errors, budget 4,194,304 B. `-lv4`: 27,711 hits, 232,068 misses, 49,386,904 B, 131,071 prefetched, 888,883 dropped, 341,005 evictions, 0 fallbacks/errors, budget 4,194,304 B, **pinned**, **buffered** |

#### Qwen3.8 Flash-Next IQ3_XXS (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`)

All short text arms produced **82 chars, sha `7a8734a9f1a6`**.

| Arm | Prompt / Gen t/s | Wall s | RSS GiB | Manager census / notes |
|---|---:|---:|---:|---|
| `off` | 1706.9 / 42.9 | 16.73 | 4.09 | no reader; ordinary/mapped path |
| `auto` | 1934.6 / 43.8 | 16.34 | 4.09 | active: unbounded, mapped transport |
| `auto --lazy-threshold 30000` | 1935.7 / 44.1 | 16.34 | 4.09 | bypass |
| `on` | 1928.3 / 44.2 | 16.35 | 4.09 | active: unbounded, mapped transport |
| `on --lazy-size 64` | 1916.7 / 40.8 | 16.40 | 3.90 | text: 55,981 hits, 0 misses, 5,036,130 B, 55,957 prefetched, 0 drops/evictions/fallbacks/errors, budget 67,108,864 B. `-lv4`: 55,741 hits, 0 misses, 5,014,530 B, 55,717 prefetched, 0 drops/evictions/fallbacks/errors, budget 67,108,864 B, **pinned**, **buffered** |
| `on --load-mode buffered` | 1543.6 / 39.9 | 17.05 | 3.84 | text: 0 hits, 85,072 misses, 7,656,480 B, 0 prefetched, 0 drop/evict/fallback/errors, budget 0. `-lv4`: budget 0, **pageable**, **buffered**, 84,832 misses, 7,634,880 B |
| `on --load-mode dio` | 1427.6 / 39.7 | 13.33 | 3.87 | text: 0 hits, 85,072 misses, 7,656,480 B, 0 prefetched, 0 drop/evict/fallback/errors, budget 0. `-lv4`: budget 0, **pageable**, **unbuffered**, 84,832 misses, 7,634,880 B |
| `on --lazy-size 200000` (cap decline) | 1709.8 / 41.6 | — | — | text same **82 chars, sha `7a8734a9f1a6`**; `-lv4`: declined for host headroom, fell back to unbounded mapped |
| Long `off` | 2036.7 / 39.1 | 26.38 | 4.76 | text **601 chars, sha `e54b0fc74df2`** |
| Long `on --lazy-size 4` | 1792.1 / 39.7 | 28.08 | 4.00 | same text **`e54b0fc74df2`**; text: 45,611 hits, 176,514 misses, 30,964,950 B, 167,541 prefetched, **678,983 dropped**, **313,944 evictions**, 0 fallbacks/errors, budget 4,194,304 B. `-lv4`: 52,992 hits, 168,893 misses, 30,885,750 B, 174,282 prefetched, 667,309 dropped, 313,064 evictions, 0 fallbacks/errors, budget 4,194,304 B, **pinned**, **buffered** |

All arms had 0 fallbacks and 0 errors; `prefetched=0` on unbounded non-mapped arms is by design
(no arena).  The 64 MiB bounded arms had 0 misses because current-batch/lookahead prefetch filled the rows
before gather (`hits` includes prefetch-served rows; `bytes read` reflects prefetch I/O).

### Remaining pre-release obligations (for the promotion session)

1. **Block shape / delivery cut:** the maintainer must choose the block structure/cut (no block was created
   or renumbered here).  Working-chain changes must be committed/cut into the approved delivery block(s)
   before touching `patches/`.
2. **Docs/records at cut:** update `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §4/§19 (`LLAMA_PLE_NOPREFETCH`,
   lazy vars), `INVARIANTS.md` r434 and active historical `mlock`/`mlockr` references, `MANIFESTS.md`
   old lazy-mode references, `COMMUNITY-CONFIG.md`, `patches/README.md` block notes, `WORKLOG.md`, and add
   `CONTRIBUTORS.md` PR #572 credit for `@zhq445078388` / `yikuaier <445078388@qq.com>` (Win32 DirectIO
   engine and mapping release).
3. **Spec sync for narrowed decisions:** §2.3 single-table guard vs shared multi-table wording; §2.4 `auto`
   buffered/mapping narrowed wording (explicit `dio` for unbuffered).  Also clean the delivery-side stale
   comments in `scripts/check-windows-portability.sh` (`LLAMA_LAZY_READER_POSIX`) and the stale sections in
   this README (marked superseded above).
4. **Gates still owed:** a repeatable lazy-mode gate script (full mode × transport matrix, eviction/drop,
   headroom/cap decline, pageable fallback, fit arithmetic, env/CLI precedence, unported-arch fallback);
   `gate-prefill-logits.sh` on manager paths and KLD; idle-box timing for the lookahead seam;
   `check-shlib-symbols.sh` on both configuration shapes (`GGML_HIP_NO_VMM`, `GGML_HIP_RCCL=OFF`).
5. **Windows validation:** real Win32 DirectIO compile/run (sector alignment, short EOF, buffered fallback)
   and the contributor's Windows 11 + R9700 arms (PR #572) are still owned by the contributor/Windows
   hardware; only the portability scan and portable path tests ran on Linux here.


### Promotion applied at r581 (2026-12-21)

The campaign was promoted under the maintainer-approved Option A (no new or renumbered block): the working-chain diff was folded into the existing layer blocks by `scripts/recut-chain.py` and cut into `patches/`; the single-table guard and the narrowed `--load-mode auto` wording above are the shipped decisions.  The repeatable lazy-mode gate is `scripts/gate-lazy-mode.sh`; docs/records/credit are updated in `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §4/§19, `INVARIANTS.md` r434/r581, `MANIFESTS.md`, `COMMUNITY-CONFIG.md`, `patches/README.md` and `CONTRIBUTORS.md` (PR #572, `@zhq445078388` / `yikuaier <445078388@qq.com>`, register).  `check-shlib-symbols.sh` ran on both configurations (`GGML_HIP_NO_VMM=ON`, `GGML_HIP_RCCL=OFF`), `gate-prefill-logits.sh` and the idle-box timing arms are recorded in `WORKLOG.md` 261221.008.  The Windows DirectIO compile/run and the contributor's Windows 11 + R9700 arms remain contributor/hardware-owned and are not claimed as run here.  The campaign record moved to `archive/work/load-lazy-mode-unification/`.
