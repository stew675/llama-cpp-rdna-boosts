# load-mode / lazy-mode unification — one transport axis, one lazy-policy axis, and the managed PLE reader retired

**Status: OPEN scoping / design note (opened 2026-12-19 from the PR #572 review; contributor feedback assessed
2026-12-19 in §2.4).  Nothing in `patches/`, no block proposed, no `TODO` handle yet (a `TODO` row needs the
maintainer's approval first).**  This campaign is the design record for cleaning up the current overlap
between `--load-mode`, `--lazy-mode`, and the managed PLE reader.  The proposal was posted as a reply on
contributor PR #572 so the direction can be refined in the open before anyone cuts delivery code.

Baseline: delivery `v20-c4b6890f8-r578` (`release.json`; the design opened at r576 and the contributor's
claims below were checked against the r578 tree).  Related records / constraints:

* PR #572 — `wip: Win32 DirectIO backend for llama_lazy_reader PLE table (default-on, r571)` (OPEN,
  `@zhq445078388`).  Its Win32 DirectIO engine, sector/EOF handling and unused-mapping release are the
  Windows-parity material this campaign would like to salvage; its 512 MiB default-on wiring belongs to the
  reader being retired.
* `wip/host-memory-unification/README.md` — the host-allocation shape campaign (U5 touches the lazy loader);
  its stated scope explicitly excludes changes to `--load-mode` **semantics**, which is this campaign.
* `archive/work/ple-residency/README.md` — **absorbed (2026-12-19) as the foundational design of the PLE
  management system (§2.5)**: measured PLE footprint, the row-granular store prototype (`0002`) and the
  predictor + async read-ahead (`0003`).  Archived and reference-only; its `LLAMA_LAZY_BUF_MB` experiments
  are the ancestor of the managed reader retired here.
* `ENVIRONMENT.md` §4 / §19, `DIAGNOSTIC.md` §4, `INVARIANTS.md` r434 (issue #435), `scripts/gate-host-read-transport.sh`.

## 1. Why this campaign exists

Contributor PR #572 added a Win32 DirectIO backend to `llama_lazy_reader`.  Reviewing it exposed a
tech-debt knot that predates that PR, and bolting another Windows special case onto it would make the knot
worse.  The current tree has **three overlapping mechanisms** for one job:

* **`--load-mode` already mixes two axes.**  `mmap`, `buffered`, `dio`, `none`, `auto` name a *transport*
  (how bytes come off disk / into host memory); `mlock` and `mmap+mlock` are a *residency request* (`ENVIRONMENT.md`
  §19 already says so).  For host-expert demand fills the load mode is mapped to the pool transport
  (`map` / buffered `pread` / `O_DIRECT` / adaptive ladder).
* **`--lazy-mode` is hard-wired to mmap and ignores `--load-mode`.**  `lazy_read::add()` records mapping
  ranges and `lazy_read::buft()` returns a host buffer; `TENSOR_READ_LAZY` still carries the comment
  “requires mmap for now”; `is_lazy_mapped` forces a mapping even when the load mode is not mmap; `AUTO` is
  downgraded to `OFF` when `!use_mmap` (`src/llama-model.cpp`); `--lazy-mode off` under `--load-mode mmap`
  bypasses the mapping through `add_resident()` and reads the table into a separate host buffer.  The
  delivery had added `--lazy-mode mlock` / `mlockr` as page-cache pinning variants, but the measured winner
  is now `--lazy-mode off` (eager read into RAM), so those two values are supplanted and should go.
* **The managed PLE reader is a fourth, private transport.**  `llama_lazy_reader` is:
  * POSIX-only (`LLAMA_LAZY_READER_POSIX == 0` on Windows; its constructor `GGML_ABORT`s and the qwen4exp
    managed branch is compiled out);
  * opt-in only through `LLAMA_LAZY_BUF_MB`, and only under `LAZY_MODE_AUTO`;
  * hard-coded `pread` into its own arena, ignoring `--load-mode buffered`/`dio` entirely;
  * wired to qwen4exp only, while `TENSOR_READ_LAZY` is also used by `deepseek41`, `gemma4` and
    `hy-v4-flash` (those consume the table through a graph `ggml_get_rows` over the mapping, with only
    qwen4exp having the explicit `llm_graph_input_ple` host-gather that hooks the reader).

The result is that the same operator intent (how to stream this big lazy table, and how much RAM to spend
caching it) is expressed by three flags/env vars on one OS and not at all on the other.

## 2. Proposed design (v0.1)

### 2.1 Two orthogonal axes

**Axis 1 — `--load-mode` is the single transport authority** (Linux and Windows, initial load and runtime
reads, model weights and on-demand rows):

| `--load-mode` | bulk / resident load | on-demand miss (lazy tables, host-expert fills) |
|---|---|---|
| `mmap` | memory map | mapping fault (OS page cache) |
| `buffered` | mapped master for bulk, buffered `pread` for host reads | buffered `pread` |
| `dio` | `O_DIRECT` on POSIX / unbuffered Win32 DirectIO | same unbuffered transport |
| `none` | plain non-mmap read (current behaviour) | buffered `pread` |
| `auto` | current adaptive choice | adaptive map → buffered → dio ladder |

`mlock` / `mmap+mlock` remain upstream-compatible **residency modifiers** on the chosen transport, not a
separate read mechanism (or are split out cleanly in a later API pass if the maintainer prefers).  Windows
DirectIO (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, IOCP queue, sector alignment, short-EOF handling)
is the `dio` backend, shared by the bulk loader and the on-demand reader rather than living inside one
reader class.

**Axis 2 — `--lazy-mode` is the single policy for the tables the architecture marks `TENSOR_READ_LAZY`:**

| value | meaning |
|---|---|
| `off` | **bypasses the PLE management system entirely**: the marked table is treated as an ordinary tensor and loaded eagerly at model load by `--load-mode` into its normal backing (resident, pageable).  No row index, pool, prefetch or manager is built for it.  This is **eager/resident, not an mlock pin**; pinning stays with the residency modifier. |
| `on` | **manager active, unbounded**: on-demand row reads through `--load-mode`, no explicit row arena; the OS page cache / mapping is the cache.  Under `mmap` this is a mapping fault with the mapped path's `WILLNEED` hints; under `dio`/`buffered`/`none`/`auto` it is the transport's read.  Must work under every transport, not only `mmap`. |
| `auto` | policy that chooses `off` (bypass) or `on` / `<MiB>` (manager active).  Today: `on` for marked tables over a hard-coded **4 GiB** threshold, `off` below — **not user-configurable** (`auto_min_size`, `src/llama-model-loader.cpp`, no env/CLI knob; see §2.5/§5.2).  With the fit-aware refinement (W0): plenty of headroom → eager `off`; moderate → unbounded `on`; RAM-tight → bounded `<MiB>` over an unbuffered transport — see §2.3/§2.4.  The resolved mode and inputs are logged once. |
| `<MiB>` | **manager active, bounded**: `on` with a bounded host-side **row-granular** entry pool of that many MiB (one shared implementation across all marked tables and both OSes).  The cache entry is one row of the marked table (90 B for Flash-Next PLE), **not a 4 KiB page**; misses use the `--load-mode` transport and predicted rows are read ahead / prefetched (§2.5). |

**Management invariant:** when `--lazy-mode` is not `off`, the `TENSOR_READ_LAZY` tables are owned by the
one unified PLE management system (row addressing, per-row readiness, policy-selected cache, read-ahead
scheduling), and `--load-mode` controls **how** every initial load, miss and read-ahead reads bytes from disk
(and whether a cap can be a real bound).  When `off` is selected, the manager is bypassed and the table is
just an ordinary weight tensor.  In particular, no arch/table-specific private transport survives outside
this split.

**Orthogonality invariant:** the lazy decision (`off`/`on`/`auto`/cap) must not depend on `--load-mode`,
and the transport choice must not depend on `--lazy-mode`.  The single shared predicate already used by
`whole_gate()` / `resident_bytes()` stays the one place that decides what a load makes resident, so the fit
arithmetic and the loader cannot disagree.

### 2.1.1 Relationship matrix — `--load-mode` × `--lazy-mode`

What actually happens to a table marked `TENSOR_READ_LAZY` for each policy under each transport (the
resolutions in §2.2 applied; open points marked):

| policy for a marked table | `mmap` | `buffered` | `dio` | `none` | `auto` |
|---|---|---|---|---|---|
| **`off`** (manager bypassed; ordinary tensor, eager, not pinned) | ordinary tensor; eager whole-table load into its host backing, no mapping shortcut | eager load via buffered `pread` | eager load via `O_DIRECT` / Win32 unbuffered | eager load via plain non-mmap read | eager load via the transport `auto` selects |
| **`on`** (manager active; on-demand, unbounded) | mapping fault with mapped-path `WILLNEED` hints — the mapping/page cache is the cache | manager row reads via buffered `pread` per miss | manager row reads via unbuffered per miss (`O_DIRECT` / Win32 DirectIO) | manager row reads via buffered `pread` per miss | adaptive map → buffered → dio ladder |
| **`auto`** (upstream threshold, optionally fit-aware) | threshold / fit decision (`off`, `on`, or `<MiB>`); the selected policy then follows its own row | same | same | same | same |
| **`<MiB>`** (bounded row cache, per model shared across marked tables) | **cap is not enforceable over the active mapping** (`POSIX_FADV_DONTNEED` skips mapped pages on Linux): either a dedicated unbuffered handle serves the capped table while the rest stays mapped, or the cap is declined with a warning (§2.2.1) | same: DONTNEED is not a real bound while the file is mapped; require a dedicated unbuffered handle or decline | bounded cache with unbuffered misses — the clean true-cap arm | `pread` + `DONTNEED` may work for unmapped pages; verify it is not mapped and decline if it cannot bound | bounded cache over the selected transport; decline/force unbuffered when that transport cannot enforce the bound |

**Residency modifiers** (`mlock` / `mmap+mlock`) layer on top of the chosen transport: they change whether the
table's pages are pinned, not how misses are read, and both charge the whole table in the fit arithmetic.
The initial bulk-load path is the subject of the carve-out question in §5.7; until that is confirmed,
`--load-mode` is the authority for it as well.

### 2.1.2 Legacy → unified mapping

| before | in the unified design |
|---|---|
| managed `llama_lazy_reader` (`LLAMA_LAZY_BUF_MB`, only under `LAZY_MODE_AUTO`, qwen4exp POSIX only) | retired as a private transport; replaced by the unified row-granular PLE manager whose misses use the `--load-mode` transport.  Reuse the row-granular design from `archive/work/ple-residency/` (90 B row slots, open-addressed row index, clock LRU, persistent I/O pool, async predicted-row prefetch), not its hard-coded buffered `pread` |
| `--lazy-mode mlock` / `mlockr` (and `LLAMA_LAZY_MLOCK_RESERVE_MIB`) | **deprecated and removed entirely**: neither is 1-to-1 with `off` or `--load-mode mlock` (targeted lazy-table pin / populate-then-`munlock`), and on r578 both are inert (`lazy_read::add()` returns early on `whole_t::off_or_pin`, so `lazy.pin` is never populated, §2.4).  No compatibility mapping to `off`; reject with a migration message naming the replacements |
| `--lazy-mode off` under `--load-mode mmap` (the `add_resident()` mapping bypass) | one eager path: the marked table becomes an ordinary tensor loaded into its host backing, resident but not pinned |
| `LLAMA_LAZY_BUF_MB` | only read when `lazy_mode == AUTO` today and only consumed by qwen4exp on POSIX; deprecated alias of the unified cap **only once the cross-arch/cross-OS bounded reader exists**, otherwise reject with a migration error.  One canonical cap authority |
| `LLAMA_LAZY_IO_THREADS` / `LLAMA_LAZY_READER_STATS` | retained as diagnostics on the unified bounded reader |
| `--load-mode mlock` / `mmap+mlock` | retained as residency modifiers, not transports |
| `--load-mode mmap` / `buffered` / `dio` / `none` / `auto` | same names, now the single transport definition for bulk load and runtime/on-demand reads |
| PR #572 `LLAMA_LAZY_DIRECT_IO` + Windows 512 MiB default | dropped; the Win32 DirectIO engine becomes the `dio` transport backend, and the default policy is the same on every OS |

### 2.2 Settled design resolutions (2026-12-19 review)

1. **A `<MiB>` cap must be a real memory bound.**  A fixed arena plus buffered `pread` still leaves a second
   copy in the OS page cache, and `mmap` *is* the page cache.  The contributor verified the OS limits:
   `POSIX_FADV_DONTNEED` skips pages still mapped on Linux, and Win32 `VirtualUnlock` demotes pages to the
   Standby List rather than dropping them; **only unbuffered I/O (`O_DIRECT` / `FILE_FLAG_NO_BUFFERING`)
   enforces a real bound on both OSes**.  Therefore a capped mode's miss path must be unbuffered.  Under
   `--load-mode mmap`/`buffered`, either a dedicated unbuffered handle serves the capped table (while the
   rest of the model stays mapped) or the combination warns and declines the cap — DONTNEED alone is not
   sufficient while the file is mapped.  The rule is stated per transport and tested.  The cap is **per
   model, shared across all marked tables**.  **Granularity is one row/entry, not a 4 KiB page**: a 90 B
   Flash-Next PLE row behind a 4 KiB page has ~43x read amplification, and the shipped page-arena
   `llama_lazy_reader` is precisely the wrong cache unit (`archive/work/ple-residency/`); store whole rows
   so the cache holds the measured working set (32-128 MiB) instead of a tiny fraction of it.
2. **API/parser shape keeps the C enum stable.**  `llama_lazy_mode` stays `OFF`/`AUTO`/`ON` (the delivery's
   temporary `MLOCK`/`MLOCKR` values are **deprecated and removed entirely**); add a sibling cap field in
   `llama_model_params` (MiB).  Keep `LLAMA_LOAD_MODE_MLOCK` / `MMAP_MLOCK` values in `enum llama_load_mode`
   for C ABI stability — `use_mlock`/`--mlock`/`--no-mmap` do not exist in the `c4b6890f8` base, so removing
   those values would break C callers.  Keep `on` in the enum and CLI even if the everyday surface is
   `off`/`auto`/`<MiB>` (needed as the explicit unbounded fallback).  Contributor preference is bare
   `--lazy-mode <MiB>` as CLI sugar; `on:<MiB>` stays an alternative.  `LLAMA_LAZY_BUF_MB` is deprecated to
   an alias of the cap only once the generic reader exists (today it is `AUTO`-only and qwen4exp-POSIX-only),
   otherwise rejected with a migration error; `LLAMA_LAZY_IO_THREADS` / stats remain diagnostics under the
   unified reader.
3. **`off` defaults stay safe for >RAM models.**  Keep upstream's `auto` as the default; fit-aware `auto` is
   a measured refinement (§2.3/§2.4), never a default `off` — eager loading is the fastest measured path when
   the table fits but an OOM/refusal when it does not.
4. **Generic consumer contract for lazy tables.**  A bounded or non-mmap lazy mode cannot expose the table as
   a dereferenceable mapping pointer.  `TENSOR_READ_LAZY` tables are read through an explicit gather contract
   (the qwen4exp `llm_graph_input_ple` pattern, or a reader-aware CPU `get_rows`).  First cut: qwen4exp (the
   contributor can validate it on Windows silicon); `deepseek41`, `gemma4` and `hy-v4-flash` keep an
   **explicit `on` fallback** with a warning/census until they get the same gather contract — never a silent
   qwen4exp-only limitation.
5. **Deprecate and remove the private mechanisms entirely (no silent meaning change):**
   * delete the page-arena `llama_lazy_reader` as a separate class and its
     `LLAMA_LAZY_BUF_MB`/`LLAMA_LAZY_READER_STATS` special path, `TENSOR_SKIP_MANAGED`, `add_range()`,
     `managed_budget`, the qwen4exp `lazy_reader` branch, and the POSIX-only guards in
     `scripts/check-windows-portability.sh` — replacing it with the unified row-granular bounded cache
     (§2.5/W3), not simply deleting the bounded-cache capability;
   * **deprecate `--lazy-mode mlock` / `mlockr` and `LLAMA_LAZY_MLOCK_RESERVE_MIB` entirely** (maintainer
     direction 2026-12-19): remove the CLI values, enum entries and pin machinery; reject old configs with a
     migration message naming `--lazy-mode off` (eager resident), `--lazy-mode on` (on-demand) and
     `--load-mode mlock` (whole-model pin) rather than mapping them as if equivalent.  Update the
     gates/records that pass them;
   * keep `--load-mode mlock` / `mmap+mlock` as residency modifiers; the contributor also recommends keeping
     them inside `--load-mode` for C ABI compatibility unless the maintainer chooses a later API pass.
6. **Windows parity is a transport feature, not a PLE-reader feature.**  Salvage from PR #572:
   * the Win32 IOCP `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` row-fetch engine, sector alignment, EOF
     probe and buffered fallback — as the Windows `dio` backend of the unified transport/reader;
   * the `llama-model.cpp` release of unused file mappings for shards with no live host-backed tensor ranges
     (the NTFS `DataSectionObject` QD=1 serialization fix) — a general Windows correctness fix independent of
     the reader;
   * its test cases — re-homed as transport / generic-reader tests.
   Drop the 512 MiB Windows-only default, `LLAMA_LAZY_DIRECT_IO` special case and the managed-reader glue.
   Any shipped code from PR #572 keeps `@zhq445078388`'s credit per `CONTRIBUTORS.md`.
7. **Initial-load carve-out.**  The bulk load follows `--load-mode` today (mapping under `mmap`, the loader's
   staging under `none`/non-mmap, unbuffered file open under `dio`, Win32 included).  The contributor agrees
   there is no need for a carve-out: `--load-mode` stays the single authority across initial load and runtime
   reads (Win32 synchronous `FILE_FLAG_NO_BUFFERING` already exists in `llama_file` with buffered fallback).
   Awaiting only the maintainer's confirmation of the wording; the design assumes no exception.

### 2.3 Fit / residency arithmetic

`resident_bytes()` and the loader already share `whole_gate()` so memory-fit decisions and the actual load
agree.  The unified policy keeps that single predicate and charges:

* `off` → full table resident;
* `on` → 0 (reclaimable page cache);
* `auto` → threshold decision, as today, or the fit-aware decision below;
* `<MiB>` → `min(cap, table size)` (cap shared per model);
* `mlock` / `mmap+mlock` → full table, as today.

The `TENSOR_READ_LAZY` decision must remain independent of the memory-fit pass's `no_alloc`/no-mmap state (the
existing comment in `create_tensor()` is the rule).

**Fit-aware `auto` (contributor proposal, to measure in W0).**  Resolve deterministically from host RAM
available (`MemAvailable` / cgroup v2 on Linux, `GlobalMemoryStatusEx` on Windows) minus non-lazy host
weights and a conservative safety margin: plenty of headroom → eager `off`; moderate → unbounded `on`;
RAM-tight → bounded `<MiB>` over the unbuffered transport.  Log the resolved mode and inputs once.  Three
caveats are part of the design: (a) `kv_budget_bytes` is not known inside `llama_model_load()`, so use a
conservative margin or an explicit hint; (b) Windows `ullAvailPhys` does not capture WDDM shared-GPU
spillover or Standby List dynamics, so only `FILE_FLAG_NO_BUFFERING` enforces a real bound; (c) 4 KiB pages
on 90 B PLE rows have ~43x read amplification, so a conservative cap is safer than a large page cache.

### 2.4 Contributor feedback (PR #572 author, 2026-12-19)

**Verified against r578.**  Three claims were checked in the tree and hold:

* `lazy_read::add()` returns `false` at `whole_t::off_or_pin` before reaching the branch that appends to
  `pin`, so `--lazy-mode mlock`/`mlockr` never populate `lazy.pin` today (the pin is inert; the code reads as
  a normal mapped tensor while `resident_bytes()` still charges the whole table).  This reinforces retiring
  those two values rather than relying on them as a baseline.
* `LLAMA_LAZY_BUF_MB` is read only when `lazy_mode == AUTO` (`src/llama.cpp`) and only qwen4exp on POSIX has
  the managed gather hook; `deepseek41`, `gemma4` and `hy-v4-flash` mark the same table `TENSOR_READ_LAZY`
  without a managed consumer, and Windows compiles the qwen4exp branch out (`LLAMA_LAZY_READER_POSIX == 0`).
* `mlock`/`mlockr` are not 1-to-1 with `off` or `--load-mode mlock`; `--mlock`/`--no-mmap`/`use_mlock` are
  not in the `c4b6890f8` base, so `LLAMA_LOAD_MODE_MLOCK`/`MMAP_MLOCK` values must stay for C ABI stability.

**Adopted into the design.**  Keep `on` as an explicit enum/CLI fallback even if the everyday surface is
`off`/`auto`/`<MiB>`; fit-aware `auto` with the three deterministic outcomes and its caveats (§2.3); a
real `<MiB>` bound requires unbuffered I/O on both OSes, so DONTNEED/`VirtualUnlock` over an active mapping
is not a bound (§2.2.1); non-1-to-1 retirement semantics for `mlock`/`mlockr` and the `LLAMA_LAZY_BUF_MB`
scope caveat (§2.2.5); no initial-load carve-out — `--load-mode` governs initial bulk load and runtime
reads, and Win32's synchronous `FILE_FLAG_NO_BUFFERING` already exists in `llama_file` with buffered
fallback; qwen4exp-first consumer scope with explicit `on` fallback for the other three arches.

**Maintainer direction (2026-12-19).**  `--lazy-mode mlock`/`mlockr` and the pin machinery are to be
**deprecated and removed entirely**, with old configs refused via a migration message rather than mapped
onto `off` or `--load-mode mlock` (they are not equivalent, and their r578 pin path is dead anyway).

**Contributor test scope (W5).**  They are finishing their own out-of-VRAM PR series first and are happy for
us to drive the unified implementation.  Once a branch/PR is ready they can test Windows 11 + 1x/2x R9700
(`gfx1201`) on qwen4exp (`Qwen3.8-Flash-Next` IQ3_S and Q4_K_M, ±MTP, Standby List, KLD, bit-exact text)
and the Win32 `dio` unit tests; they do not have local weights for `deepseek41`, `gemma4` or `hy-v4-flash`,
so those three are the explicit `on` fallback in the first cut.

**Still the maintainer's call.**  Whether a later API pass splits residency out of `--load-mode`; the final
CLI spelling (`<MiB>` vs `on:<MiB>`); and whether `auto` becomes fit-aware in the same cut or after W0
measurements.

### 2.5 Row-granular PLE management system (absorbed from `archive/work/ple-residency/`)

**Design direction (maintainer, 2026-12-19):** `archive/work/ple-residency/` is integrated here as the
foundation of the PLE management system.  The bounded `<MiB>` cache is a row-granular entry pool with
read-ahead, and its disk transport is the `--load-mode` transport; `--lazy-mode off` bypasses the manager
and treats the table as an ordinary tensor, while every other mode (`on`/`auto`/`<MiB>`) runs through the
manager.  The shipped `llama_lazy_reader` was a page-granular arena (4 KiB pages holding 45 × 90 B rows,
synchronous `pread` under one mutex, per-gather thread spawn), measured slower than mmap on gfx1151 and
with no win anywhere; the archived row-granular prototype is the design to port.

**The fundamental management unit:** one **row/entry** of a `TENSOR_READ_LAZY` table — `row_bytes`,
`n_rows`, quant type, file offset — not a page and not a whole tensor.  The manager owns:

* per-table row addressing and an **open-addressed row index** (row id → slot);
* a **clock-LRU** slot pool in the bounded `<MiB>` mode, **shared per model across all marked tables**,
  with per-row readiness so a gather waits only for the rows it needs;
* a **persistent I/O worker pool** (not per-gather threads), a dequant path from row bytes to F32, and
  multi-context safety (one reader shared by contexts);
* **predicted-row read-ahead** and packing of row reads into the `--load-mode` transport
  (`dio`/unbuffered for a real bound, `buffered`/`mmap`/`auto` per the matrix; sub-page `O_DIRECT` ~6× less
  traffic is a W3 detail);
* a cache census (hits/misses/bytes/fallbacks) for the gate and `-lv 4`.

`on` keeps the mapped/transport read path with no explicit pool (the OS page cache is the cache).  On the
mapping path the `MADV_WILLNEED` loop is **load-bearing** — removing it costs 40 % of prefill (1708 →
1046 t/s) — and `LLAMA_PLE_ADVISE_ONCE` already keeps the per-row path under memory pressure.

**Read-ahead lessons designed in:**

* PLE rows are exactly predictable from token ids (no weights involved): the n-gram hash yields 16 pseudo-
  random 90 B rows/token (Flash-Next), so prefill can enumerate, dedup and fetch a chunk's rows **before**
  the gather (15 ms per 190k tokens; 189 806/189 809 reproduced).
* Deliver prefetch jobs in **token order**, not sorted by row id — sorting scatters a ubatch through the
  list and drains the whole prefetch before the first gather (measured: the fix was dropping the sort).
* **Size from the predicted row count**, not a fixed MiB: 64 MiB thrashed at 190k tokens (129k fallbacks),
  192 MiB held the corpus's 635k rows; across the measured workload 32-128 MiB is the sweet spot and the
  table is 26.8 GiB (a 190k-token prefill touches 0.199 % of rows, 54.6 MiB).
* Cache **rows**, never 4 KiB pages: one page holds 45 rows and a cold gather pulls 4 KiB per 90 B row
  (~43× amplification, 2.37 GiB of pages for 54.6 MiB of rows).
* Keep the prototype's hazards in view: a pass-2 fallback must not take a slot from an in-flight prefetch,
  and a thrashing store can drop an insert silently; the cache/fallback counters are the non-vacuity oracle.
* **`auto`'s 4 GiB threshold is a hard-coded `constexpr` (`auto_min_size`), with no knob today.**  With
  predicted row counts and fit arithmetic available, `auto` should become policy-driven (bypass `off` when
  the table fits / headroom is plenty; manager `on`/`<MiB>` otherwise), not a fixed 4 GiB constant.

**Why the campaign was parked (two different reasons, both now outdated):**

1. **2026-11-06:** the Phase 2 first cut was correct and measured, but the lookahead runway was unresolved:
   the predictor ran once per `decode()` batch and only hid fetch behind the *other ubatches* in that call,
   so the win scaled with `n_batch / n_ubatch`; the delivered `runme` arm (`-b 6144 -ub 6144`, one ubatch
   per call) hid nothing.  Measured at `-b 24576 -ub 6144` with the 192 MiB row store and token-order
   prefetch: **1736.1 t/s vs 1691.9 delivered** (+2.6 %), fetch 1.7 us/row (4.9 s vs 8.6 s); on-demand row
   fetch without prefetch was a wash (decode drive-latency bound, ~90 % first-touch rows).
2. **2026-11-07 (r230):** `--lazy-mode mlock` pinned the whole 27 GiB table in the page cache and dominated
   the bounded store on the maintainer's box whenever RAM could hold it (full coverage, no copy, 8.26 s warm,
   70k prefill ~4500 -> 3000 t/s).  That re-scoped the row store to the RAM-constrained tier and parked it.
   Now `mlock`/`mlockr` are being deprecated/removed entirely and their pin path is dead on r578 — so the
   pin no longer dominates, and the row pool is the bounded tier again.

**Lookahead runway and the layer pipeline.**  A decode call is many graph splits (layer/sub-layer steps, MoE
`gate/up/down`, host-weight staging one split ahead), so there *is* compute to overlap I/O with even when
`n_batch == n_ubatch` — but not the **same ubatch's** PLE gather under the current graph shape:
`llm_graph_input_ple::set_input()` materialises `ple_emb` on the host before
`ggml_backend_sched_graph_compute()`, and the graph consumes it at the PLE layer (`ple.layers=[1]` in
Flash-Next), so all rows for that ubatch are demanded in the prologue before split 0.  The staging
pipeline hides host-expert fills because each split stages its own weights behind the previous split's
compute; the PLE gather is a single graph input dependency and has no per-split stage.

What can hide the PLE fetch:

* **Next ubatch/chunk lookahead (works with `batch == ubatch`):** predict chunk *k+1*'s rows from its token
  ids before calling `decode()` for chunk *k* and enqueue the async fetch; the whole multi-split graph of
  chunk *k* is then compute runway.  This is the `archive/work/ple-residency/` §8.1(b) option (touch `common/` or
  `tools/server`), and with prefill tokens known it also composes with the per-request prediction (rows are
  predictable from token ids without touching weights).
* **Other ubatches in the same `decode()` call:** the existing Phase 2 overlap, for `n_batch > n_ubatch`.
* **Decode:** only the MTP verify batch's rows are known ahead (from the drafts), so prefetch those during
  drafting; a single-token stream is ~90 % first-touch and bounded by the drive's isolated cold-read
  latency.
* **Within one ubatch:** possible only by deferring the dependency past layer 0 (the PLE is consumed at
  layer 1), which needs an async input/event in the scheduler — a deeper graph change, much smaller gain
  than one-chunk-ahead lookahead.

Sub-page `O_DIRECT` reads (~6x less traffic: 0.6 KiB vs 4.1 KiB per cold read measured) remain a W3 detail;
the pool caches 90 B rows even if the transport reads a sector/page to fill one on a miss.

## 3. Files / seams this touches (delivery map)

* `src/llama-model-loader.cpp/.h` — `lazy_read::{whole_gate,resident_bytes,add,add_resident,mlock_ranges}`,
  `use_mmap`/`use_direct_io`, `TENSOR_READ_LAZY`, `create_tensor`, `load_all_data`, mapping setup.
* `src/llama.cpp` — `llama_lazy_managed_budget()` and params handoff (`ml.lazy.*`).
* `src/llama-model.cpp` — lazy/`use_mmap` downgrade, buffer/context setup (`is_lazy_mapped`, `is_resident`),
  `can_prefetch` / prefetch path.
* `src/llama-lazy-reader.{h,cpp}` + `tests/test-lazy-reader.cpp` — retired/rewritten as the generic bounded
  reader + transport read API (POSIX `pread`/`O_DIRECT` and Win32 DirectIO backends, one cache).
* `src/models/qwen4exp.cpp`, `deepseek41.cpp`, `gemma4.cpp`, `hy-v4-flash.cpp` — PLE/Engram consumer gather
  contract.
* `src/llama-mmap.cpp` / `llama-mmap.h` — existing Win32 DirectIO (`init_direct_io`) and POSIX `O_DIRECT`
  file backends; extend/centralize for shared use.
* `common/arg.cpp` + generated docs (`tools/cli`, `tools/completion`, `tools/server` via `llama-gen-docs`) —
  option grammar/help; last official block touching `common/arg.cpp` owes the regeneration.
* `common/common.cpp` / `tools/server` prompt loop — the one-chunk-ahead PLE row prediction/prefetch seam
  for `batch == ubatch` (§2.5); the row predictor itself lives in the model manager.
* `src/llama-expert-gtt.cpp` / host-pool transport wiring (`ggml_backend_dev_moe_cache_set_host_fill_mode`
  mapping of `--load-mode`) — align semantics of `none`/`buffered`/`dio`/`auto` with the unified table.
* `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §4/§19, `INVARIANTS.md` r434, gates listed below.

## 4. Work items (order to spend time)

| # | item | oracle / gate |
|---|---|---|
| **W0** | Confirm the measurement baseline on the current r578 tree: `--lazy-mode off` vs `on`/`auto` (and record that `mlock`/`mlockr` are inert on r578, §2.4), on qwen4exp and at least one non-qwen4exp `TENSOR_READ_LAZY` arch; Linux and Windows where available. Pin `--load-mode` arms. Record before changing semantics. | rate + RSS/page-cache census + same-seed text; fit arithmetic |
| **W1** | Define the transport read API and route all four consumers (bulk loader, host-expert pool, lazy miss, and the new bounded cache) through it; add/centralize POSIX `O_DIRECT` and Win32 DirectIO (salvaging PR #572's engine + mapping release). | `gate-host-read-transport.sh`, `gate-host-pool.sh`, `gate-stage-keepup.sh`, `gate-prefill-logits.sh`, text identity across transports |
| **W2** | Rework `--lazy-mode` policy: `off` = eager (no mapping short-cut), `on` works under every transport (explicit fallback for non-qwen4exp arches), `auto` no longer forced off when `!use_mmap`; deprecate and remove `mlock`/`mlockr` entirely (reject old configs with migration message); keep fit predicate single. | lazy-mode text identity across `off`/`on`/`auto` × load modes; fit/over-commit tests; `check-offline-tests.sh` (`test-arg-parser`) |
| **W3** | Add `--lazy-mode <MiB>` (enum + cap field; CLI sugar; env alias/deprecation); implement the unified **row-granular PLE management system** (one row slot per entry, open-addressed row index, clock LRU, multi-context safety, stats, persistent I/O pool) with **predicted-row read-ahead** (token-order jobs; next chunk lookahead for `batch == ubatch`, other ubatches, MTP verify; sizing from predicted rows) and the real-bound rule (unbuffered misses via the `--load-mode` transport; dedicated handle or decline under mapped transports); port the `archive/work/ple-residency/` row-store design (not its hard-coded pread); `off` bypasses the manager; `on`/`auto` keep the manager active; qwen4exp consumer first with explicit `on` fallback for `deepseek41`/`gemma4`/`hy-v4-flash`. | new/updated lazy-mode gate; same-seed text vs `on`/`off`; `-lv 4` cache census non-vacuous; `gate-ple-advise-once.sh` (host gather), `gate-prefill-logits.sh` |
| **W4** | Retire `llama_lazy_reader` private glue and `LLAMA_LAZY_BUF_MB` special path; update `check-windows-portability.sh` rule for the removed POSIX macro; update `ENVIRONMENT.md`/`DIAGNOSTIC.md`/`INVARIANTS.md` and any gate using `--lazy-mode mlock*` (`gate-mmb-hc16.sh`). | `validate-set.sh`, `check-windows-portability.sh --diff-from`, `check-gen-docs.sh`, `check-credit.sh` |
| **W5** | Cross-platform verification: Linux gfx1201/gfx1151/gfx1100 and Windows arms on the same mode matrix — contributor Windows 11 + 1x/2x R9700 `qwen4exp` (IQ3_S/Q4_K_M, ±MTP, Standby List, KLD, bit-exact) and Win32 `dio` unit tests; same-seed greedy text, prefill-logit KLD, memory/Standby / RSS census; check `check-shlib-symbols.sh` on both config shapes. | gates per changed file (`MANIFESTS.md` quick table), plus Windows evidence is the contributor's until validated here |
| **W6** | Record and credit: `WORKLOG.md`, `patches/README.md` block notes, `INVARIANTS.md`, `CONTRIBUTORS.md` if PR #572 code is used; answer/close PR #572 per the final outcome. | record audit / `check-credit.sh` |

**Nothing here is cut into `patches/` until the maintainer decides the block shape** (a new block or an
amendment to the loader/CLI blocks is a maintainer decision, `AGENTS.md`).  No `TODO` row is opened here
without the same approval.

## 5. Open points for feedback (including from PR #572's author)

1. CLI grammar: bare `--lazy-mode <MiB>` as sugar for `on` + cap, or `--lazy-mode on:<MiB>`?  Keep
   `LLAMA_LAZY_BUF_MB` as a deprecated alias or remove it?  **Contributor leans toward bare `<MiB>` and
   keeping `on` in the enum/CLI; the env alias is only 1-to-1 once the cross-arch/cross-OS reader exists
   (today it is `AUTO`-only and qwen4exp-POSIX-only), so otherwise reject with a migration error.**
2. Should `auto` stay the simple >4 GiB threshold, or become fit-aware (prefer eager `off` when the table
   fits and on/cap when it does not)?  **Today the 4 GiB threshold is a hard-coded `constexpr` in
   `src/llama-model-loader.cpp` (`auto_min_size`) with no env or CLI knob.  Contributor favors fit-aware with three deterministic outcomes
   (`off` / `on` / bounded `<MiB>`), logging the resolved mode and inputs once; caveats on unknown
   `kv_budget_bytes`, Windows `ullAvailPhys`, and ~43x page amplification are in §2.3.**
3. Under `--load-mode mmap`, does a `<MiB>` cap switch the lazy miss path to `DONTNEED`/unbuffered, or is
   that combination warned and declined?  Same question for `buffered` + `<MiB>` (page cache retention).
   **Contributor verified DONTNEED skips mapped pages on Linux and `VirtualUnlock` only demotes to Standby
   on Windows, so only unbuffered I/O enforces a real bound: use a dedicated unbuffered handle for the
   capped table or warn/decline.**
4. Is `off` strictly eager-resident (reclaimable memory) with pinning exclusively via `--load-mode mlock` /
   `mmap+mlock`, or is any part of `off` expected to pin?  **Contributor agrees: `off` is eager resident,
   not pinned.**
5. Exact mapping for retired `--lazy-mode mlock`/`mlockr` configs (warn → `off`? refuse with a message naming
   `--lazy-mode off` / `--load-mode mlock`?).
   **Resolved (maintainer direction 2026-12-19): deprecate and remove them entirely — refuse old configs
   with a migration message; do not map them onto `off`/`--load-mode mlock`.  The r578 pin path is inert
   anyway (§2.4).**
6. First-cut consumer scope: all `TENSOR_READ_LAZY` arches (needs the gather contract for `deepseek41`,
   `gemma4`, `hy-v4-flash`) or qwen4exp first with the others falling back to `on` until migrated?
   **Contributor can validate qwen4exp on Windows and has no weights for the other three; qwen4exp first
   with explicit `on` fallback fits.**
7. Confirmation of the initial-load carve-out wording: does `--load-mode` govern the initial bulk load too,
   or is initial load deliberately one fixed mechanism while `--load-mode` governs post-load reads?
   **Contributor agrees `--load-mode` should be single authority; Win32 synchronous
   `FILE_FLAG_NO_BUFFERING` already exists in `llama_file` with buffered fallback — no carve-out.**
8. Whether residency (`mlock` / `mmap+mlock`) should remain values inside `--load-mode` (upstream spelling) or
   become a separate modifier in a later API pass.
   **Contributor recommends keeping them inside `--load-mode` for now; removing `LLAMA_LOAD_MODE_MLOCK` /
   `MMAP_MLOCK` would break C ABI callers because `use_mlock`/`--mlock` do not exist in the base.**

## 6. Constraints / do-not list

* Do not add another private transport or another Windows-only default-on path while this design is open.
* Do not treat `POSIX_FADV_DONTNEED` or Win32 `VirtualUnlock` as enforcing a real `<MiB>` bound over an
  active mapping; only unbuffered I/O is a bound on both OSes.
* Do not resurrect a 4 KiB page arena for the bounded cache: the cache unit is one **row/entry** of the
  marked table, and its disk reads go through the `--load-mode` transport.
* Do not leave a second PLE-management path outside the unified manager: `--lazy-mode off` bypasses it
  (ordinary tensor); every non-`off` mode is the manager's responsibility.
* `archive/work/ple-residency/` is reference only (do not apply its r229 patches directly); port its
  design to the current tree.
* Do not silently change or map `--lazy-mode mlock`/`mlockr`: they are deprecated and removed entirely.
* The `--load-mode` semantics table and the fit arithmetic must be updated together; a change to one without
  the other is the defect class r434 already recorded.
* Text/hash purity is the first oracle; rate or memory claims need their own census and an idle box
  (`AGENTS.md` *Verify* / `GREEDY-PURITY.md`).  Never judge a prefill-kernel-adjacent change by text alone.
* This is scoping work: do not apply anything in this directory to `~/llama.cpp` or to `patches/` without the
  maintainer's explicit direction, and do not open a `TODO` row without asking.
* PR #572's Win32 DirectIO and mapping-release code is the contributor's work: if used, credit
  `zhq445078388` (`yikuaier <445078388@qq.com>`) in the shipping patch and `CONTRIBUTORS.md`.
