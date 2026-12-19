# load-mode / lazy-mode unification — one transport axis, one lazy-policy axis, and the managed PLE reader retired

**Status: OPEN scoping / design note (opened 2026-12-19 from the PR #572 review).  Nothing in `patches/`, no
block proposed, no `TODO` handle yet (a `TODO` row needs the maintainer's approval first).**  This campaign is
the design record for cleaning up the current overlap between `--load-mode`, `--lazy-mode`, and the managed
PLE reader.  The proposal was posted as a reply on contributor PR #572 so the direction can be refined in the
open before anyone cuts delivery code.

Baseline: delivery `v20-c4b6890f8-r576` (`release.json`).  Related records / constraints:

* PR #572 — `wip: Win32 DirectIO backend for llama_lazy_reader PLE table (default-on, r571)` (OPEN,
  `@zhq445078388`).  Its Win32 DirectIO engine, sector/EOF handling and unused-mapping release are the
  Windows-parity material this campaign would like to salvage; its 512 MiB default-on wiring belongs to the
  reader being retired.
* `wip/host-memory-unification/README.md` — the host-allocation shape campaign (U5 touches the lazy loader);
  its stated scope explicitly excludes changes to `--load-mode` **semantics**, which is this campaign.
* `wip/ple-residency/README.md` — measured PLE footprint/row-granular store; its `LLAMA_LAZY_BUF_MB`
  experiments are the ancestor of the managed reader retired here.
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
| `off` | eager whole-table load at model load (ordinary tensor, resident in whatever backing the transport gives it).  This is **eager/resident, not an mlock pin**; pinning stays with the residency modifier. |
| `on` | on-demand row reads, no explicit arena; the OS page cache / mapping is the cache.  Must work under every transport, not only `mmap`. |
| `auto` | current upstream policy (on for marked tables over the 4 GiB threshold; off below).  May become fit-aware if measurement supports it — see §5. |
| `<MiB>` | `on` with a bounded host-side row cache of that many MiB (one shared implementation across all marked tables and both OSes). |

**Orthogonality invariant:** the lazy decision (`off`/`on`/`auto`/cap) must not depend on `--load-mode`,
and the transport choice must not depend on `--lazy-mode`.  The single shared predicate already used by
`whole_gate()` / `resident_bytes()` stays the one place that decides what a load makes resident, so the fit
arithmetic and the loader cannot disagree.

### 2.1.1 Relationship matrix — `--load-mode` × `--lazy-mode`

What actually happens to a table marked `TENSOR_READ_LAZY` for each policy under each transport (the
resolutions in §2.2 applied; open points marked):

| policy for a marked table | `mmap` | `buffered` | `dio` | `none` | `auto` |
|---|---|---|---|---|---|
| **`off`** (eager, resident — not pinned) | ordinary tensor; eager whole-table load into its host backing, no mapping shortcut | eager load via buffered `pread` | eager load via `O_DIRECT` / Win32 unbuffered | eager load via plain non-mmap read | eager load via the transport `auto` selects |
| **`on`** (on-demand, unbounded) | mapping fault — the mapping/page cache is the cache | buffered `pread` per miss | unbuffered per miss (`O_DIRECT` / Win32 DirectIO) | buffered `pread` per miss | adaptive map → buffered → dio ladder |
| **`auto`** (upstream threshold) | `on` for tables over the 4 GiB threshold, `off` below (fit-aware refinement is open, §5.2) | same | same | same | same |
| **`<MiB>`** (bounded row cache, per model shared across marked tables) | bounded cache; the miss path must drop page cache (`DONTNEED`/unbuffered) or the combination warns/declines the cap (§5.3) | bounded cache; `DONTNEED` or unbuffered misses required for the bound to be real | bounded cache with unbuffered misses — the clean true-cap arm | bounded cache, `pread` + `DONTNEED` | bounded cache over the transport the adaptive arm selected |

**Residency modifiers** (`mlock` / `mmap+mlock`) layer on top of the chosen transport: they change whether the
table's pages are pinned, not how misses are read, and both charge the whole table in the fit arithmetic.
The initial bulk-load path is the subject of the carve-out question in §5.7; until that is confirmed,
`--load-mode` is the authority for it as well.

### 2.1.2 Legacy → unified mapping

| before | in the unified design |
|---|---|
| managed `llama_lazy_reader` (`LLAMA_LAZY_BUF_MB`, only under `LAZY_MODE_AUTO`, qwen4exp only) | retired as a private transport; replaced by the generic `<MiB>` bounded cache whose misses use the `--load-mode` transport |
| `--lazy-mode mlock` / `mlockr` (and `LLAMA_LAZY_MLOCK_RESERVE_MIB`) | retired; warn/map to the eager `off` path (and/or `--load-mode mlock` residency), never silently redefined |
| `--lazy-mode off` under `--load-mode mmap` (the `add_resident()` mapping bypass) | one eager path: the marked table becomes an ordinary tensor loaded into its host backing, resident but not pinned |
| `LLAMA_LAZY_BUF_MB` | deprecated alias of the cap (or removed with a warning); one canonical cap authority |
| `LLAMA_LAZY_IO_THREADS` / `LLAMA_LAZY_READER_STATS` | retained as diagnostics on the unified bounded reader |
| `--load-mode mlock` / `mmap+mlock` | retained as residency modifiers, not transports |
| `--load-mode mmap` / `buffered` / `dio` / `none` / `auto` | same names, now the single transport definition for bulk load and runtime/on-demand reads |
| PR #572 `LLAMA_LAZY_DIRECT_IO` + Windows 512 MiB default | dropped; the Win32 DirectIO engine becomes the `dio` transport backend, and the default policy is the same on every OS |

### 2.2 Settled design resolutions (2026-12-19 review)

1. **A `<MiB>` cap must be a real memory bound.**  A fixed arena plus buffered `pread` still leaves a second
   copy in the OS page cache, and `mmap` *is* the page cache.  Therefore a capped mode's miss path must not
   leave unbounded page cache behind: use the unbuffered transport (`dio` / Win32 `FILE_FLAG_NO_BUFFERING`)
   or issue `fadvise(DONTNEED)` after filling the arena (Windows unbuffered is required for the Standby List
   benefit PR #572 measured).  Under `--load-mode mmap`, either the bounded reader uses the non-caching miss
   path (while the rest of the model stays mapped) or the combination warns/declines the cap; the rule is
   stated per transport and tested.  The cap is **per model, shared across all marked tables**.
2. **API/parser shape keeps the C enum stable.**  `llama_lazy_mode` stays `OFF`/`AUTO`/`ON` (the delivery's
   temporary `MLOCK`/`MLOCKR` values are retired); add a sibling cap field in `llama_model_params` (MiB) and
   accept `--lazy-mode <MiB>` (or `on:<MiB>`) as CLI sugar.  The exact spelling is open for feedback; what is
   fixed is one canonical authority for the cap and no duplicated env path.  `LLAMA_LAZY_BUF_MB` is
   deprecated to an alias of the cap or removed with a warning; `LLAMA_LAZY_IO_THREADS` / stats remain
   diagnostics under the unified reader.
3. **`off` defaults stay safe for >RAM models.**  Keep upstream's `auto` as the default (or let `auto` consult
   the fit arithmetic), never default `off` — eager loading is the fastest measured path when the table fits
   but an OOM/refusal when it does not.
4. **Generic consumer contract for lazy tables.**  A bounded or non-mmap lazy mode cannot expose the table as
   a dereferenceable mapping pointer.  `TENSOR_READ_LAZY` tables are read through an explicit gather contract
   (the qwen4exp `llm_graph_input_ple` pattern, or a reader-aware CPU `get_rows`).  `deepseek41`, `gemma4` and
   `hy-v4-flash` need the same treatment, or the first cut must state which arches fall back to `on`/unbounded
   rather than quietly keeping the feature qwen4exp-only.
5. **Retire the private mechanisms with a warning, not a silent meaning change:**
   * delete `llama_lazy_reader` as a separate class and its `LLAMA_LAZY_BUF_MB`/`LLAMA_LAZY_READER_STATS`
     special path, `TENSOR_SKIP_MANAGED`, `add_range()`, `managed_budget`, the qwen4exp `lazy_reader` branch,
     and the POSIX-only guards in `scripts/check-windows-portability.sh`;
   * retire `--lazy-mode mlock` / `mlockr` (and `LLAMA_LAZY_MLOCK_RESERVE_MIB`): warn and map them to the
     unified eager/policy path (or reject in a later breaking step), updating the gates/records that pass
     them;
   * keep `--load-mode mlock` / `mmap+mlock` as residency modifiers unless the maintainer decides to split
     residency out as its own axis.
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
   staging under `none`/non-mmap, unbuffered file open under `dio`, Win32 included).  If the design wants a
   deliberate single fixed mechanism for the initial bulk load regardless of `--load-mode`, that exception is
   written down explicitly as such; otherwise `--load-mode` stays authority across initial load and runtime
   reads.  (The current prose “initial load is `dio` only on purpose” is ambiguous and is called out for
   confirmation before coding.)

### 2.3 Fit / residency arithmetic

`resident_bytes()` and the loader already share `whole_gate()` so memory-fit decisions and the actual load
agree.  The unified policy keeps that single predicate and charges:

* `off` → full table resident;
* `on` → 0 (reclaimable page cache);
* `auto` → threshold decision, as today;
* `<MiB>` → `min(cap, table size)` (cap shared per model);
* `mlock` / `mmap+mlock` → full table, as today.

The `TENSOR_READ_LAZY` decision must remain independent of the memory-fit pass's `no_alloc`/no-mmap state (the
existing comment in `create_tensor()` is the rule).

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
* `src/llama-expert-gtt.cpp` / host-pool transport wiring (`ggml_backend_dev_moe_cache_set_host_fill_mode`
  mapping of `--load-mode`) — align semantics of `none`/`buffered`/`dio`/`auto` with the unified table.
* `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §4/§19, `INVARIANTS.md` r434, gates listed below.

## 4. Work items (order to spend time)

| # | item | oracle / gate |
|---|---|---|
| **W0** | Confirm the measurement baseline on the current r576 tree: `--lazy-mode off` vs `on`/`auto`/`mlock`/`mlockr`, on qwen4exp and at least one non-qwen4exp `TENSOR_READ_LAZY` arch; Linux and Windows where available. Pin `--load-mode` arms. Record before changing semantics. | rate + RSS/page-cache census + same-seed text; fit arithmetic |
| **W1** | Define the transport read API and route all four consumers (bulk loader, host-expert pool, lazy miss, and the new bounded cache) through it; add/centralize POSIX `O_DIRECT` and Win32 DirectIO (salvaging PR #572's engine + mapping release). | `gate-host-read-transport.sh`, `gate-host-pool.sh`, `gate-stage-keepup.sh`, `gate-prefill-logits.sh`, text identity across transports |
| **W2** | Rework `--lazy-mode` policy: `off` = eager (no mapping short-cut), `on` works under every transport, `auto` no longer forced off when `!use_mmap`; retire `mlock`/`mlockr` with warning/mapping; keep fit predicate single. | lazy-mode text identity across `off`/`on`/`auto` × load modes; fit/over-commit tests; `check-offline-tests.sh` (`test-arg-parser`) |
| **W3** | Add `--lazy-mode <MiB>` (enum + cap field; CLI sugar; env alias/deprecation); implement the generic bounded row cache (page/row granularity, clock LRU, multi-context safety, stats) and the real-bound rule (DIO or `DONTNEED`; mmap rule); migrate lazy-table consumers or state the fallback. | new/updated lazy-mode gate; same-seed text vs `on`/`off`; `-lv 4` cache census non-vacuous; `gate-ple-advise-once.sh` (host gather), `gate-prefill-logits.sh` |
| **W4** | Retire `llama_lazy_reader` private glue and `LLAMA_LAZY_BUF_MB` special path; update `check-windows-portability.sh` rule for the removed POSIX macro; update `ENVIRONMENT.md`/`DIAGNOSTIC.md`/`INVARIANTS.md` and any gate using `--lazy-mode mlock*` (`gate-mmb-hc16.sh`). | `validate-set.sh`, `check-windows-portability.sh --diff-from`, `check-gen-docs.sh`, `check-credit.sh` |
| **W5** | Cross-platform verification: Linux gfx1201/gfx1151/gfx1100 and Windows arms (contributor or maintainer) on the same mode matrix; same-seed greedy text, prefill-logit KLD, memory/Standby / RSS census; check `check-shlib-symbols.sh` on both config shapes. | gates per changed file (`MANIFESTS.md` quick table), plus Windows evidence is the contributor's until validated here |
| **W6** | Record and credit: `WORKLOG.md`, `patches/README.md` block notes, `INVARIANTS.md`, `CONTRIBUTORS.md` if PR #572 code is used; answer/close PR #572 per the final outcome. | record audit / `check-credit.sh` |

**Nothing here is cut into `patches/` until the maintainer decides the block shape** (a new block or an
amendment to the loader/CLI blocks is a maintainer decision, `AGENTS.md`).  No `TODO` row is opened here
without the same approval.

## 5. Open points for feedback (including from PR #572's author)

1. CLI grammar: bare `--lazy-mode <MiB>` as sugar for `on` + cap, or `--lazy-mode on:<MiB>`?  Keep
   `LLAMA_LAZY_BUF_MB` as a deprecated alias or remove it?
2. Should `auto` stay the simple >4 GiB threshold, or become fit-aware (prefer eager `off` when the table
   fits and on/cap when it does not)?  If fit-aware, the default can win `off`'s speed without risking >RAM
   loads.
3. Under `--load-mode mmap`, does a `<MiB>` cap switch the lazy miss path to `DONTNEED`/unbuffered, or is
   that combination warned and declined?  Same question for `buffered` + `<MiB>` (page cache retention).
4. Is `off` strictly eager-resident (reclaimable memory) with pinning exclusively via `--load-mode mlock` /
   `mmap+mlock`, or is any part of `off` expected to pin?
5. Exact mapping for retired `--lazy-mode mlock`/`mlockr` configs (warn → `off`? refuse with a message naming
   `--lazy-mode off` / `--load-mode mlock`?).
6. First-cut consumer scope: all `TENSOR_READ_LAZY` arches (needs the gather contract for `deepseek41`,
   `gemma4`, `hy-v4-flash`) or qwen4exp first with the others falling back to `on` until migrated?
7. Confirmation of the initial-load carve-out wording: does `--load-mode` govern the initial bulk load too,
   or is initial load deliberately one fixed mechanism while `--load-mode` governs post-load reads?
8. Whether residency (`mlock` / `mmap+mlock`) should remain values inside `--load-mode` (upstream spelling) or
   become a separate modifier in a later API pass.

## 6. Constraints / do-not list

* Do not add another private transport or another Windows-only default-on path while this design is open.
* Do not silently change `--lazy-mode mlock`/`mlockr` semantics; warn/map or refuse.
* The `--load-mode` semantics table and the fit arithmetic must be updated together; a change to one without
  the other is the defect class r434 already recorded.
* Text/hash purity is the first oracle; rate or memory claims need their own census and an idle box
  (`AGENTS.md` *Verify* / `GREEDY-PURITY.md`).  Never judge a prefill-kernel-adjacent change by text alone.
* This is scoping work: do not apply anything in this directory to `~/llama.cpp` or to `patches/` without the
  maintainer's explicit direction, and do not open a `TODO` row without asking.
* PR #572's Win32 DirectIO and mapping-release code is the contributor's work: if used, credit
  `zhq445078388` (`yikuaier <445078388@qq.com>`) in the shipping patch and `CONTRIBUTORS.md`.
