# Code review — load-mode / lazy-mode unification working chain

Review target:

* Delivery repo: `~/llama-cpp-rdna-boosts`, branch `main`, commit `875d7518`
* Working chain: `~/llama.cpp`, branch `load-lazy-mode-unification`, commit `ee685a156`
  (diff `08a0c5e7e..ee685a156`, delivery baseline r578 / block `0300` tip)
* Design spec: `~/llama-cpp-rdna-boosts/archive/work/load-lazy-mode-unification/README.md`
* Reviewed read-only: no source files were modified, no patches cut, no commits/pushes,
  no TODO items opened. Both checkouts were left clean.

## Overall verdict: **FAIL** (not ready for release promotion)

The Linux working chain implements most of the v0.2 design and the claimed Linux tests are
reproducible, but the diff **fails a mandatory release portability gate**
(`scripts/check-windows-portability.sh`) because of six unguarded POSIX `close()` calls in a file
whose Windows branch does not include `<unistd.h>` — a real Windows build break. There are also
several major spec-conformance and robustness gaps that should be fixed before any patch/block
cut.

---

## Findings

### BLOCKER

#### 1. Unguarded POSIX `close()` breaks the Windows build and fails `check-windows-portability.sh`

**Files/lines:** `~/llama.cpp/src/llama-lazy-reader.cpp:346-347`, `:373-374`, `:405-406`
(also the POSIX-only include is under the `#else` of `#if defined(_WIN32)` at `:19-32`).

**Evidence / reproduction:**

```text
./scripts/check-windows-portability.sh --root ~/llama.cpp --diff-from 08a0c5e7e
==> Windows portability scan: 23 added ... C/C++ file(s)
FAIL: 6 unguarded POSIX call site(s) in 23 scanned file(s)
  src/llama-lazy-reader.cpp:346: if (fd_buf != -1) { close(fd_buf); fd_buf = -1; }
  src/llama-lazy-reader.cpp:347: if (fd_dio != -1) { close(fd_dio); fd_dio = -1; }
  src/llama-lazy-reader.cpp:373: if (fd_buf != -1) { close(fd_buf); fd_buf = -1; }
  src/llama-lazy-reader.cpp:374: if (fd_dio != -1) { close(fd_dio); fd_dio = -1; }
  src/llama-lazy-reader.cpp:405: if (fd_buf != -1) { close(fd_buf); fd_buf = -1; }
  src/llama-lazy-reader.cpp:406: if (fd_dio != -1) { close(fd_dio); fd_dio = -1; }
exit=1
```

The early-return paths for headroom decline, too-small budget, and `bad_alloc` call
`close(fd_buf)` / `close(fd_dio)` unconditionally, then also call `win_close_handles()`. On
Windows `fd_buf`/`fd_dio` are never populated, but the compiler still has to parse the POSIX
`close()` call with no `<unistd.h>`/`<fcntl.h>`. `validate-set.sh` runs this check on every
delivery cut, so this alone blocks promotion.

**Suggested fix:** Factor a `close_fds()` helper, implemented as a no-op on `_WIN32` and
`close()` of the fd(s) elsewhere (or wrap each `close` in `#if !defined(_WIN32)`), and reuse it at
`:346`, `:373`, `:405`, and `shutdown()` `:505-516`. Re-run `check-windows-portability.sh`.

---

### MAJOR

#### 2. The unified manager is per marked table, not one shared pool per model

**Files/lines:** `src/llama-model-loader.cpp:1353-1498` (`lazy_read::add` creates a new
`llama_lazy_reader` with full `budget = size_bytes` for every `create_tensor()` call), `:1395-1396`
(`no_alloc` overwrites `pool_bytes` per table), `:1479`, `:1592-1596` (fit charges
`min(N, marked)` once), `src/llama-model-loader.h:299-300` (one overwritten `reader` member),
`src/models/models.h:3483` (model keeps one `lazy_reader`).

**Evidence:** Spec §2.3 says the bounded pool is “one row-granular pool of N MiB per model,
shared across all marked tables” and N is the total managed host pool budget. Implementation
constructs one reader per `TENSOR_READ_LAZY` table, each with the full `--lazy-size` budget;
`ml.lazy.reader` is then overwritten by the last table, and `pool_bytes = reader->budget()`
overwrites rather than sums. `weights_resident_bytes()` and `memory_breakdown()` charge a single
`min(N, marked)` pool, so fit and actual allocation disagree if a model ever marks two tables.
Today qwen4exp marks only `per_layer_token_embd.weight`, so this is latent, not an immediate
qwen4exp runtime break — but it is an explicit design invariant and breaks as soon as another
arch/table is ported.

**Suggested fix:** Own one manager per model (a registry of table descriptors/row-id namespaces
mapped into one shared pool), or at minimum enforce a single marked table per model with a hard
error, and derive `pool_bytes` from the one actual reader's budget once. Charge/account the shared
pool once in both fit and `memory_breakdown`.

#### 3. `loader_use_mmap` is stale after the device `mmap_support` AUTO downgrade

**Files/lines:** `src/llama-model-loader.cpp:666-668`, `:1088` (sets `lazy.loader_use_mmap` from
constructor/platform check), `src/llama-model.cpp:2124-2129` (changes `ml.use_mmap = false` for
`--load-mode auto` when a device lacks `mmap_support`), `src/llama-model-loader.cpp:1369-1374`,
`:1410-1413` (`add()` consults stale `loader_use_mmap`), `:1575` (`weights_resident_bytes()` uses
the resolved `use_mmap`).

**Evidence / code path:** On a device whose `props.caps.mmap_support` is false with
`--load-mode auto`, `ml.use_mmap` becomes false, but `ml.lazy.loader_use_mmap` stays true. Then:

* qwen4exp unbounded takes `mapped_transport == true` (`:1410-1413`) and returns `result::mapping`
  (`:1491-1495`), forcing a model mapping despite AUTO resolving to non-mmap.
* An unported arch takes the mapping branch at `add()` while `weights_resident_bytes()` sees
  `use_mmap == false` and charges the whole table as resident (`:1575`), recreating the fit/load
  disagreement class r434 exists to prevent.

**Suggested fix:** Update `ml.lazy.loader_use_mmap = ml.use_mmap` immediately after the
device-capability downgrade in `llama_model_base::load_tensors()` (and ensure no other
post-construction mutation of `ml.use_mmap` exists without syncing it).

#### 4. Cap decline is decided after the fit pass, out of order, and mutates loader-global state

**Files/lines:** `src/llama-model-loader.cpp:1458-1464` (on `!rd->ready() && budget > 0`, sets
local `budget = 0`, mutates `size_bytes = 0`, `pool_bytes = 0`), `:1592-1596` (fit already charged
`min(size_bytes, marked)` before tensor creation), `src/llama-expert-gtt.cpp:226` /
`plan_host_expert_placement` ordering.

**Evidence:** `plan_host_expert_placement()` / `weights_resident_bytes()` run before
`load_arch_tensors()` creates the reader. If `--lazy-size N` would later be declined for
headroom, fit has already charged N (potentially refusing a memory-tight APU load that should
have fallen back to unbounded `on`). Conversely, the decline path mutates `lazy.size_bytes = 0`,
so if multiple marked tables existed, later tables silently lose the requested cap. The same
decline warning also fires for file-open failure/OOM, not just host-headroom/too-small-budget as
spec §2.4 specifies.

**Suggested fix:** Resolve cap acceptability once in a shared predicate before the fit plan (or
make fit use the same headroom/too-small checks as the reader), store the accepted model budget
without mutating `size_bytes` transiently, and distinguish transport/open failure warnings from
genuine cap decline. Re-check fit and load agreement in a test.

#### 5. Windows DirectIO fallback leaves `direct=true` and has a dead short-EOF condition

**Files/lines:** `src/llama-lazy-reader.cpp:234-245` (unbuffered open fails, buffered handle
opened, `align_bytes=1`, but `direct` remains true), `:258` (worker handles opened with
`direct && align_bytes > 1`), `:566-595` (runtime fallback; `direct` never cleared,
`n_fallbacks++` on every failed row; `if (!ok || (eof_short && need > want + head))` is always
false because `need == head + want`).

**Evidence / impact:** On Windows `--load-mode dio` with an unbuffered-open refusal:

* `unbuffered()` still returns true, so the loader logs `transport unbuffered` after warning that
  it fell back to buffered.
* `read_buf_size` and `read_row()` take the direct branch even though handles are buffered
  (usually works only because `align_bytes=1`, but misreports and keeps fallback paths armed).
* After a runtime direct failure, every subsequent row still uses the failing direct handle and
  increments `n_fallbacks` per row instead of staying on the buffered handle.
* The EOF guard cannot fire; if `win_read_at()` returns short before `need`, the code copies
  uninitialized bytes into `dst`. For a normal full table this is masked by valid file bounds,
  but it is not robust for truncated/EOF edge cases.

**Suggested fix:** Set `direct = false` when falling back at open; latch a per-worker buffered
fallback (or switch the reader to buffered after first runtime failure); change the EOF check to
compare bytes returned against `need` (`done < need` / return a byte count from `win_read_at`).

#### 6. `--load-mode auto` has no adaptive `map → buffered → dio` transport in the manager

**Files/lines:** `src/llama-model-loader.cpp:1410-1413` (AUTO mapped only if `loader_use_mmap`),
`:1454-1456` (only `DIRECT_IO` selects `direct`; every other mode selects `buffered`),
`src/llama-lazy-reader.h:26-30` (only two transports, no ladder).

**Evidence:** Spec §2.4 table says `auto` for manager unbounded is “adaptive map → buffered → dio
per miss” and bounded uses the same transport selection as unbounded. The implementation has no
adaptive transport inside the manager: AUTO+mapped is served by the model mapping path (or
buffered for bounded), and AUTO+non-mapped is always buffered with no fallback to direct. This is
a conformance gap (performance/behavior, not text corruption).

**Suggested fix:** Either wire the existing host-pool adaptive transport ladder into the manager,
or explicitly narrow/document the spec with maintainer sign-off. Do not silently claim `auto`
behaves as the table says.

#### 7. Recoverable I/O and scratch-allocation failures `GGML_ABORT` the process

**Files/lines:** `src/llama-lazy-reader.cpp:535-537` (scratch OOM), `:553-559` (buffered
ReadFile/EOF), `:588`, `:592` (fallback open/read failure), `:601`, `:611`, `:614`, `:631-632`,
`:638-639` (POSIX fd/pread/EOF failures), `:993-997` (unbounded gather scratch OOM), `:211-218`
(constructor invalid config aborts rather than returns not-ready).

**Evidence:** Spec §2.3/§6 requires no abort/OOM path for normal cap/resource failure; failed
opens and cap allocation are handled gracefully, but a per-row scratch allocation failure or a
short/erroring read aborts the whole process. The loader already has a whole-tensor/throw path
that a failed manager could fall back to. Suggested fix: return `false`/error status from
`read_row`/`gather` (or throw a recoverable error caught at model load) and fall back/disable the
manager, at least for allocation failures and failed reads; keep `GGML_ASSERT` only for true
programming invariants.

#### 8. Prefetch history does not always match the KV-cache gather path

**Files/lines:** `src/models/qwen4exp.cpp:4034-4048` (`req.pos` optional, silently treats
missing/too-short history as `LLAMA_TOKEN_NULL`/EOS; no check that `req.history` covers `n_prev`
when mid-sequence), `common/common.cpp:3441-3462` (`req.pos = nullptr`, history is raw
`all_tokens` incl. any shifted/session tokens), `tools/server/server-context.cpp:6156-6175`
(`start = prompt.tokens.size() - n_slot_toks` excludes `i_embd >= 0` entries from `n_slot_toks`
while `prompt.tokens` includes media placeholders; NULL tokens are counted in `n_slot_toks` but
compacted out of `btoks/bpos`), `src/llama-kv-cache.cpp:2198-2250` (gather reads predecessors
from KV cells/nearest cell).

**Evidence / impact:** For pure text, contiguous, non-shifted batches this matches. For
multimodal/mixed batches (image placeholders), context-shifted/session-reuse sequences, or a
caller passing shortened history, the prefetch hashes different rows than `set_input()` will
gather. Because prefetching is advisory this does **not** change text/logits, but it defeats the
read-ahead and makes the census misleading (extra misses / wrong prefetched rows), contrary to
the spec's “prefetch history matching the KV-cache gather path” requirement.

**Suggested fix:** Build prefetch history from the same source as
`llm_graph_input_ple::set_input()` (KV cells / `get_prev_tokens`, or the slot's processed-token
state with explicit position checks), skip prediction when a required predecessor cannot be
proven, and fix server `start` accounting to include media placeholders / avoid compacting
across `LLAMA_TOKEN_NULL`/embed rows.

---

### MINOR

#### 9. Hash-table tombstones are never cleared; long eviction workloads can degrade lookup to O(hash_cap)

**Files/lines:** `src/llama-lazy-reader.cpp:703-752` (`find_slot` probes until empty;
`insert_slot` lazily reuses stale entries), `:771-774` (eviction clears `slot_row`/`state` but
leaves the old hash entry stale).

**Evidence:** Repeated evictions leave stale entries identified only by
`slot_row[s] != hash_row[h]`. As the table accumulates tombstones, a missing-row lookup
(`prefetch()` does one for every outgoing row) can probe up to the full `hash_cap`, and
`insert_slot` only reuses a stale entry if it encounters one before an empty slot. The §7
long-prompt arm already recorded 297,476 evictions on a 4 MiB pool; timing/census under that load
should be checked. Suggested fix: implement proper open-addressing deletion (backward-shift or
tombstone compaction/count with rehash), or clear/rehash when tombstones exceed a threshold.

#### 10. Budget is not page-rounded, and pinning covers only the arena

**Files/lines:** `src/llama-lazy-reader.cpp:389` (`budget_bytes = total_for(n_slots)` not rounded
to page size; e.g. §7 reports `67108862` bytes for 64 MiB), `:422`
(`mlock(arena.data(), arena.size())` only; index vectors and worker scratch are charged in
`total_for()` but not pinned).

Spec §2.3 describes N as page-rounded total managed host pool budget including index/scratch
overhead and non-swappable accounting when pinned. This is conservative for memory accounting
(charging more than pinned is safe), but the reported `budget()` is not page-rounded and the
pinned/non-swappable footprint is smaller than the charged figure. Suggest rounding
`budget_bytes`/accounting explicitly and either pin/include the index and scratch or document
that they stay pageable.

#### 11. Parallel gather dequant ignores `--threads` (`cparams.n_threads_batch`)

**Files/lines:** `src/llama-lazy-reader.cpp:927-934` (bounded) and `:982-989` (unbounded) cap only
by `LLAMA_PLE_THREADS` and `hardware_concurrency()` (unbounded also by `n_threads`, the I/O
worker count). The mapped host gather uses `min(LLAMA_PLE_THREADS, hardware_concurrency,
n_threads_batch)` in `src/models/qwen4exp.cpp:4287-4292`.

Spec §7 says the manager gather uses the same ceiling / rule as the mapped host gather. With
`-t 2`, the manager may spawn up to 8 dequant threads. Pass `n_threads_batch` into the reader
config (or clamp by a reader parameter) to match.

#### 12. Tests skip Windows and miss key manager behaviors

**Files/lines:** `tests/test-lazy-reader.cpp:18-22`, `:291-295` (`TEST_HAS_POSIX`; Windows returns
0 “skipped (POSIX only)”). Current cases cover unbounded buffered, bounded buffered, eviction,
prefetch, bounded O_DIRECT (if available), too-small budget decline, and threaded gathers.

Missing coverage:

* Windows DirectIO unit tests, sector alignment, short EOF, buffered fallback (spec W5 and
  PR #572 obligation);
* headroom-decline and pinned→pageable fallback (only too-small budget 64 B is tested);
* low-priority vs normal-priority queue ordering, duplicate/in-flight prefetch suppression,
  prefetch-drop cap, and eviction vs gather pin interaction;
* `llama_ple_prefetch` / `llama_model_prefetch_ple` history, EOS/start-of-sequence/NULL
  predecessors, and single-token current-batch path parity with `set_input()`;
* multi-table/shared-pool behavior (currently nonexistent), `--load-mode auto` adaptive
  selection, `LLAMA_LAZY_IO_THREADS` / `LLAMA_PLE_THREADS` env behavior;
* no new `scripts/gate-lazy-mode.sh` (or equivalent) exists yet; §7's manual arms are not a
  repeatable gate.

Also note the `§7` “Remaining after follow-up session” / “Still open / next session” sections are
stale: they still say the lookahead seam is not wired and `TENSOR_SKIP_MANAGED` / `add_range`
cleanup is still to do, while the later sections and the working chain have completed both.
Update the campaign record when next touched.

#### 13. Stale comments / dead `resident` context field remain after legacy removal

No old code symbols remain (verified grep for `LLAMA_LAZY_BUF_MB`,
`LLAMA_LAZY_MLOCK_RESERVE_MIB`, `LAZY_MODE_MLOCK`, `mlockr`, `TENSOR_SKIP_MANAGED`, `add_range`,
`add_resident`, `mlock_ranges`, `llama-loader-mlock`, `LLAMA_LAZY_READER_POSIX`,
`managed_budget`, `lazy.pin` found none in the working tree outside build artifacts). However
stale documentation/comments remain:

* `src/llama-model-loader.h:515` refers to removed `lazy.tensors`;
* `src/llama-model-loader.h:412-417` and `src/llama-model.cpp:2406-2411` still describe a
  `resident` context and `ctx_key.resident` (always passed `false` at
  `llama-model-loader.cpp:1678`);
* `src/llama-model-loader.cpp:1532` refers to removed `lazy_read::resident_bytes`;
* `src/llama-model-loader.cpp:2245` says “read_lazy also requires mmap” (no longer the model
  mapping path only; managed path can be non-mapped);
* `src/llama-lazy-reader.h:22-24` says the unbounded path is not served by this object, but
  unbounded non-mapped rows are served by `llama_lazy_reader::gather()` (only unbounded mapped is
  external);
* `scripts/check-windows-portability.sh:584,611` comments still cite removed
  `LLAMA_LAZY_READER_POSIX` as the example.

These are cosmetic but are exactly the kind of stale-comment drift the campaign's cleanup step
was meant to remove.

---

## Spec requirements verified (checklist)

**Verified as implemented / conforming (Linux working chain):**

* **Axes / CLI / API:** `--lazy-mode` accepts only `off`/`auto`/`on`; `mlock`/`mlockr` are
  ordinary invalid values with no shim; `--lazy-size N` (0=unbounded) and `--lazy-threshold N`
  (4096 default) exist with env aliases `LLAMA_LAZY_SIZE_MIB` / `LLAMA_LAZY_THRESHOLD_MIB`;
  `llama_model_params` fields default `0`/`4096`; negative values rejected in CLI and API;
  CLI > env via standard parser (warning on override); `LLAMA_LAZY_MODE_OFF/AUTO/ON` values
  unchanged; load-mode `MLOCK`/`MMAP_MLOCK` enum values kept.
* **Generated docs:** `tools/cli`, `tools/completion`, `tools/server` READMEs match
  `llama-gen-docs` output (verified; no diff produced).
* **Policy:** `lazy_read::wants()` is off=never, auto=`> threshold`, on=always; threshold boundary
  uses `<=` to bypass; `off`/auto-below return `result::none` and become ordinary tensors under
  `--load-mode`; `add_resident()` bypass and AUTO→OFF downgrade removed.
* **Transport authority:** bounded path does not force an uncached handle; only `--load-mode dio`
  selects `transport::direct`; `mmap`/`buffered`/`none`/auto non-mapped use page-cache-backed
  buffered reads; failed unbuffered open falls back buffered with WARN; cap decline only on
  headroom/too-small/OOM/open failure (see Major #4/#6 caveats).
* **Manager:** row-granular slots (not 4 KiB page arena), open-addressed index, clock-LRU second
  chance, persistent worker pool, per-row load state and gather pinning, `gather_mtx`
  multi-context serialisation, best-effort `mlock`/`VirtualLock` on arena with pageable warning,
  hit/miss/bytes/prefetch/drop/eviction/fallback census at teardown (`-lv 4` and
  `LLAMA_LAZY_READER_STATS`), headroom decline to unbounded with WARN, dual priority queues,
  parallel dequant fan-out. Locking order (`gather_mtx` outer, `mtx` inner) and worker shutdown
  drain look sound; no obvious deadlock in the allocated-slot-≤-n_slots bound.
* **Loader / fit:** `TENSOR_READ_LAZY` decision now `none`/`mapping`/`managed`; managed table is
  skipped from tensor load (no data allocation); table excluded from load-time WILLNEED prefetch
  via `ranges`; `weights_resident_bytes()` charges `min(N, marked)` once and 0 for
  unbounded/manager off/auto-below as specified for the single-table qwen4exp shape;
  `memory_breakdown()` adds the pool to the CPU host buft; no_alloc fit pass preserves metadata
  accounting.
* **Next-chunk lookahead seam:** `llama_ple_prefetch`, `llama_model_prefetch_ple`,
  `llama_context_prefetch_ple` exported; `llama_context::decode()` calls
  `model.ple_prefetch(batch_inp)`; `common_prompt_batch_decode` + completion caller pass
  current-chunk normal + next-chunk low-priority prefetch; server `pre_decode()` does
  current-batch history-aware normal prefetch and next-chunk low-priority prefetch stopping at
  media placeholders; `qwen4exp` hash factored into shared `qwen4exp_ple_rows()` (old `set_input`
  loop is byte-for-byte equivalent); batch fallback skips tokens whose predecessor is absent from
  the batch instead of guessing an EOS-reset row.
* **qwen4exp / unported arches:** qwen4exp uses the loader-created reader; `per_layer_tok_embd`
  is null in managed mode and `build_inp_ple`/`set_input` take the managed `emb` path; unported
  `deepseek41`/`gemma4`/`hy-v4-flash` keep mapping fallback with explicit warning (and non-mmap
  whole-load fallback warning).
* **Legacy cleanup:** `src/llama-loader-mlock.cpp` deleted from tree and `src/CMakeLists.txt`;
  `llama_mlock::release` removed; no old env handling/tombstones/`TENSOR_SKIP_MANAGED`/
  `add_range`/`add_resident`/`mlock_ranges`/`managed_budget`/`LLAMA_LAZY_READER_POSIX` remain in
  the working tree; `tools/llama-bench` and `tools/imatrix` updated; `scripts/gate-mmb-hc16.sh`
  in the delivery repo already uses `--lazy-mode on`.
* **Spot checks run:** `test-lazy-reader` PASS (all 7 cases incl. O_DIRECT on XFS),
  `test-arg-parser` PASS, `test-llama-archs -a qwen4exp` PASS 6/6; generated docs check clean.
  The §7 Linux text hashes/census figures are plausible and consistent with the code paths (they
  were not re-run against models in this read-only review).

---

## Remaining pre-release obligations / docs / gates

Before this can be promoted (and before any patch or block cut, which still requires the
maintainer's explicit block-shape decision):

1. **Fix the blocker/majors above**, especially unguarded `close()`, per-model shared pool,
   `loader_use_mmap` resync, fit/cap ordering, Windows DirectIO fallback/EOF, `auto` transport,
   abort paths, and prefetch history accounting.
2. **Windows validation and portability:**
   * `scripts/check-windows-portability.sh` must be clean (currently fails 6 findings).
   * Add real Win32 DirectIO unit coverage (sector alignment, short EOF, fallback, mapping
     release) and get the contributor's Windows 11 + R9700 validation arms recorded; currently
     `test-lazy-reader.cpp` skips entirely on Windows.
   * Run `check-shlib-symbols.sh` on both config shapes (`GGML_HIP_NO_VMM` /
     `GGML_HIP_RCCL=OFF`) when cutting.
3. **Docs to update:**
   * `ENVIRONMENT.md` §4: remove `LLAMA_LAZY_BUF_MB` / `LLAMA_LAZY_MLOCK_RESERVE_MIB`, update
     `LLAMA_LAZY_IO_THREADS` / `LLAMA_LAZY_READER_STATS`, document `LLAMA_LAZY_SIZE_MIB` /
     `LLAMA_LAZY_THRESHOLD_MIB` and the new `--lazy-size` / `--lazy-threshold` semantics
     (transport authority, bounded pool only, `off` = ordinary tensor under load-mode).
   * `DIAGNOSTIC.md` §4: add the new `LLAMA_PLE_NOPREFETCH` diagnostic/kill switch (currently
     undocumented), update lazy-reader/env statements; check §19 load-mode/lazy interactions.
   * `INVARIANTS.md`: update `r434` (mode-gated `mlock`/`mlockr` reasoning and bounded-pool
     charging now unified; `off` no longer loads resident under mmap), and the other active
     references to `--lazy-mode mlockr`/`mlock` (`INVARIANTS.md:164`, `:2202`, etc.) or mark
     historical points explicitly.
   * `MANIFESTS.md`: line ~309 validation point still specifies `--lazy-mode mlockr`; update or
     explicitly mark as a historical r310 point. Gate notes referencing `LLAMA_LAZY_BUF_MB`
     (`MANIFESTS.md` gate 11 rows) need updating if they are still executable instructions.
   * `COMMUNITY-CONFIG.md:34` still advertises `LLAMA_LAZY_BUF_MB` and the old off-is-resident
     semantics.
   * `patches/README.md` block notes (e.g. lines ~4760/4762 still mention `LLAMA_LAZY_BUF_MB`,
     `mlock`/`mlockr`; block notes for whichever blocks carry the loader/policy/reader/CLI
     changes) and a new `WORKLOG.md` entry for the day.
   * `CONTRIBUTORS.md`: add the PR #572 credit row for `@zhq445078388`
     (`yikuaier <445078388@qq.com>`) covering the Win32 DirectIO engine and mapping release
     (`llama-model.cpp:2597-2605` carries the source comment credit; the reader Win32
     implementation also derives from PR #572), with the required credit form; answer/close PR
     #572 per final outcome.
   * `scripts/check-windows-portability.sh` comments referencing removed
     `LLAMA_LAZY_READER_POSIX`; `archive/work/load-lazy-mode-unification/README.md` stale “Still open /
     next session” section.
4. **Gates still owed:**
   * `scripts/validate-set.sh` after the patch/block cut (plus `check-credit.sh`,
     `check-gen-docs.sh`, `check-windows-portability.sh`, `check-windows-paths.sh`,
     `check-macro-brace-init.py`).
   * A repeatable **lazy-mode gate** script covering the full mode × transport matrix (text
     identity off/auto/auto-threshold/on × mmap/buffered/dio/none/auto), bounded
     eviction/prefetch-drop/prefetch-priority census, headroom/too-small cap decline and pageable
     fallback, fit arithmetic (`weights_resident_bytes`/`memory_breakdown`), env/CLI precedence,
     and unported-arch warning/fallback. The existing `scripts/gate-ple-advise-once.sh` and
     `gate-mmb-hc16.sh` edits are not a substitute.
   * `scripts/check-offline-tests.sh` (CPU test build + upstream ctest; `test-arg-parser` passed
     manually but the gate is owed), `gate-prefill-logits.sh` on manager paths
     (bounded/unbounded, `dio`, mapping) — §7 lists this as remaining.
   * `gate-ple-advise-once.sh` on the manager-gather variants, idle-box timing for the lookahead
     seam, bounded long-prompt Flash-Next eviction/prefetch-drop arm, and Windows contributor
     arms.
   * `gate-host-read-transport.sh`, `gate-host-pool.sh`, `gate-stage-keepup.sh` as applicable if
     shared loader/mapping/transport code is touched by the final fix.
5. **Block/TODO policy:** Do not create/renumber/cut a block, open a `TODO` row, or touch
   `patches/` until the maintainer confirms the block shape; this review is read-only and
   performed no release/patch operations.

---

## Status of the old private managed PLE reader

**It is properly removed from the working chain source.** Verified:

* `src/llama-loader-mlock.cpp` is deleted and removed from `src/CMakeLists.txt`; `llama_mlock::release`
  is removed from `llama-mmap.cpp/.h`.
* No occurrences remain in `~/llama.cpp` (source, tools, tests, headers) of:
  `LLAMA_LAZY_BUF_MB`, `LLAMA_LAZY_MLOCK_RESERVE_MIB`, `LLAMA_LAZY_MODE_MLOCK`/`MLOCKR`,
  `mlockr`, `TENSOR_SKIP_MANAGED`, `add_range`, `add_resident`, `mlock_ranges`,
  `lazy_read::resident_bytes`, `managed_budget`, `lazy.pin`, `LLAMA_LAZY_READER_POSIX`,
  or `llama-loader-mlock`.
* The old qwen4exp POSIX-only private `lazy_reader` branch and the 4 KiB page arena are gone;
  the new `llama-lazy-reader.{h,cpp}` is the row-granular manager.
* Only stale comments/docs remain (Finding 13) and delivery-side docs/patches have not yet been
  updated (those are the pre-release obligations above; the current `patches/` still contain the
  old reader code because the working chain has not been re-cut into patches — expected).

---

## Handoff prompt for a fresh session

The following is a self-contained prompt to give a fresh session. It asks the session to first
validate the fix suggestions above before changing code, then implement all remaining fixes and
re-run the performance validation.

```text
You are working in ~/llama.cpp (branch `load-lazy-mode-unification`, currently ee685a156) and
the delivery repo ~/llama-cpp-rdna-boosts (branch main, currently 875d7518). First read:
- ~/llama-cpp-rdna-boosts/AGENTS.md (policy: apply-flow, no block/TODO/release decisions without
  explicit maintainer approval, report findings before shipping, credit rules, verify/gates),
- ~/llama-cpp-rdna-boosts/INVARIANTS.md (r434 and the load/lazy/transport facts),
- ~/llama-cpp-rdna-boosts/archive/work/load-lazy-mode-unification/README.md (the whole design spec),
- ~/llama-cpp-rdna-boosts/archive/work/load-lazy-mode-unification/CODE-REVIEW.md (the review findings,
  verified requirements, and owed obligations — all findings and suggested fixes are there).

Task:
1) FIRST, independently review each fix suggestion in CODE-REVIEW.md for validity and
   unintended consequences. Do not blindly implement them. Check especially:
   - the Windows `close()` blocker and that the fix does not break shutdown/POSIX ownership;
   - the per-model shared-pool suggestion vs the current qwen4exp single-table shape (decide
     whether to implement a shared manager or a hard single-table guard + accounting, and say
     which you chose and why);
   - syncing `lazy.loader_use_mmap` after the AUTO/mmap_support downgrade and all other
     `ml.use_mmap` mutation paths;
   - shared cap-acceptance/fit ordering (headroom/too-small vs open/OOM) and avoiding fit/load
     disagreement or `size_bytes` mutation across tables;
   - Windows DirectIO open/runtime fallback state and short-EOF handling (and whether the
     suggested `win_read_at` byte-count change is safe);
   - `--load-mode auto` adaptive transport: either wire the existing adaptive ladder into the
     manager or determine whether the spec should be narrowed; report the decision (do not
     silently ignore it);
   - replacing recoverable GGML_ABORTs in read/OOM paths with recoverable failure/fallback;
   - making prefetch history match the KV-cache gather path (qwen4exp `get_prev_tokens`,
     server media placeholders/start accounting, common context-shift/session history);
   - hash-table tombstone reclamation, page-rounded budget/pinning accounting, and matching the
     `LLAMA_PLE_THREADS`/`--threads` ceiling;
   - updating stale comments/removing dead `resident` context remnants.
   If any suggested fix is wrong or too risky, report that finding and propose the correct fix
   before implementing.

2) Implement ALL remaining fixes in the working chain (~/llama.cpp) for the findings above
   (blocker + all majors + minors/nits you agree with), while staying within policy: do NOT
   create/renumber/cut patches.py blocks, do NOT open/close TODO items, do NOT commit/push/cut
   patches/tags/releases, do NOT touch `patches/` or run release/publish actions without the
   maintainer's explicit direction. Working-chain edits in ~/llama.cpp are expected. Keep
   `--lazy-mode off`/auto default behavior and non-AMD backends uninjured; `--load-mode` remains
   the sole transport authority; `--lazy-size` caps only the managed row pool.

3) Add/update the needed tests in ~/llama.cpp (test-lazy-reader incl. platform coverage as
   feasible, prefetch/API/history tests, headroom/fallback/priority/duplicate-inflight cases,
   and any unit tests supporting the fixes) and run them: test-lazy-reader, test-arg-parser,
   test-llama-archs -a qwen4exp, plus the delivery checks that apply to the working tree:
   scripts/check-windows-portability.sh --root ~/llama.cpp --diff-from 08a0c5e7e,
   scripts/check-gen-docs.sh ~/llama.cpp (regenerate CLI docs if help changed), and
   scripts/check-offline-tests.sh as appropriate. Verify `git diff --check`. Do not leave
   generated docs or tracked files dirty unexpectedly outside the working-chain changes.

4) Re-do the performance validation in CODE-REVIEW.md / spec §7 on the fixed working chain,
   read-only with respect to delivery artifacts:
   - build ~/llama.cpp/build-rocm (use ~/bin/build-llama-rocm as documented),
   - run text/hash arms on Qwen4 35B-A3B Q8_0 and Qwen3.8 Flash-Next IQ3_XXS for off / auto /
     auto-below-threshold / on / on --lazy-size 64 / on --load-mode buffered / on --load-mode dio
     / bounded long-prompt eviction arm, using HIP_VISIBLE_DEVICES=0,2 (or 0,1,2 as documented),
     ROCBLAS_USE_HIPBLASLT=0 on fresh-process comparisons, no `-lv` on text/hash arms and `-lv 4`
     on census arms, `--single-turn` + `--no-display-prompt` for llama-cli, never run benchmarks
     in parallel, and report text hashes + census (hits/misses/bytes/prefetched/drop/evictions/
     fallbacks/budget/pinned/transport) + prompt/gen rates and RSS as before.
   - Include the bounded eviction/prefetch-drop long-diverse-prompt arm and cap-decline arm.
   - Re-check the `gate-ple-advise-once.sh` arm if affected.
   Report exact commands, results, and any remaining gaps honestly. Do NOT claim an unrun arm.

5) Report back:
   - what you validated/rejected among the fix suggestions and why,
   - every code/doc/record change made in ~/llama.cpp and (if the maintainer approved anything
     outside the working chain) elsewhere,
   - test/gate results,
   - performance/text/census results vs the design spec and previous §7 numbers,
   - any remaining findings or pre-release obligations that still need the maintainer's decision
     (especially block shape, docs/records/CONTRIBUTORS PR #572 credit, and any Windows arms
     that require the contributor's hardware).
   Do not create a block, edit patches/, or tag/release anything.
```
