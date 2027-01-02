# PR #724 resolution -- Windows PLE `PrefetchVirtualMemory` page deduplication, coalescing, epoch-checked bitmap commit and page-unit census (r743, 2027-01-02)

**Submission.** Contributor PR #724 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/win-ple-prefetch-dedup-r735`), one commit adding the WIP campaign directory (`README.md` and a 6-file, 1683 /
35 patch cut against r735: `src/llama-mmap.cpp/.h`, new `src/llama-ple-prefetch-plan.h`, `src/models/qwen4exp.cpp`,
`tests/CMakeLists.txt`, new `tests/test-ple-prefetch-plan.cpp`).  Merged into `main` for merged-PR acknowledgement
(`95e24c1c`); the whole directory moved here (no `wip/` stub).

**Outcome: accepted and integrated into existing blocks (`0012` + `0016` + `0018`)**, with the source adaptation
described below.  All submitted offline claims reproduced on Linux/g++/clang++ (planner suite 464/464 and 8/8
`--falsify-ple-*` RC=1, built and passing in the whole-set build on gfx1201 and gfx1100).  The Windows 11 /
dual-R9700 silicon and MSVC arms remain the contributor's (recorded in `benchmarks/2027-01-02-pr724-win-ple-prefetch.md`).

## What shipped

- `src/llama-ple-prefetch-plan.h` *(new, block 0012)*: platform-independent C++17 planner -- 64-bit overflow-safe
  page-span math, `llama_ple_bitmap_state` (mutex + epoch), two-phase `llama_ple_plan_prefetch()` /
  `llama_ple_commit_prefetch_plan()` (commit only when the OS accepted the request and the epoch still matches; a
  concurrent reset aborts the commit rather than poisoning the bitmap), contiguous range merge, and unified
  page-unit census counters.
- `src/llama-host-prefetch.h` *(new narrow header, block 0012)*: delivery-only prefetch helper declarations
  (`llama_os_page_size`, `llama_os_memory_pressure`, `llama_prefetch_result`, `llama_prefetch_checked_ex`,
  `llama_prefetch_checked`), so `src/llama-mmap.h` (hub header, 27 objects) stays byte-identical to r742 (hub churn 0).
- `src/llama-mmap.cpp` *(0012)*: implements those helpers and keeps the page-aligned, overflow-safe merge rewrite;
  Windows calls `PrefetchVirtualMemory` once over the coalesced ranges and reports OS acceptance + submitted pages.
- `src/models/qwen4exp.cpp` *(0016 by last-touch)*: on `_WIN32`, prompt-sized batches (>= 4096 rows) plan/commit
  through the planner (`LLAMA_PLE_ADVISE_ONCE=0` restores the legacy row path), with a `GlobalMemoryStatusEx`
  pressure reset (`dwMemoryLoad >= 92 %`, available physical RAM below `min(4 GiB, 10 % of total)`, or query
  failure), `ple prefetch (win):` debug line and page-unit census counters.  Linux/macOS gather code is unchanged.
- `tests/test-ple-prefetch-plan.cpp` + `tests/CMakeLists.txt` *(0018)*: Release-active 464-check planner contract
  (`T1`-`T13`, 8 `--falsify-ple-*` negative controls RC=1), added to the required offline ctest list (fourteen
  delivery tests).
- `DIAGNOSTIC.md` §4 updated for the Windows marked path and page-unit census; `CONTRIBUTORS.md` PR #724
  `register`; `patches/README.md` 270102.015 amendment; `scripts/README.md` + `scripts/check-offline-tests.sh`.

## Polish on integration

1. **Hub-header churn 0.**  The submission added 21 lines of declarations to `src/llama-mmap.h` (a hub header,
   27-object rebuild cone); moved them to the narrow `src/llama-host-prefetch.h` so the hub header is untouched.
2. **Fold ownership.**  `src/llama-mmap.cpp` + both new headers land in `0012`; `src/models/qwen4exp.cpp` folds in
   `0016` by last-touch (the submission named `0012`, but block `0016` is the last block that edits the file);
   `tests/CMakeLists.txt` + the new test land in `0018`.
3. **Closure ratchet held at 22.**  Two new planner identifiers (`state_`, `row_off`) collided with declarations
   used by earlier blocks; renamed to `ple_state_` and `ple_row_off` so the closure count is unchanged.
4. **Unused-variable warning fixed.**  `distinct_pages` moved inside the `_WIN32` branch (the POSIX arm never read
   it; the whole-set build is warning-free from the change).
5. **Reset clears the whole supplied bitmap** (all `bitmap_n_words`, not only the current table's word count) and
   explicit `<limits>` include in `qwen4exp.cpp`.

No block added/renumbered/retired, `0300` unchanged, no block message amendment, no new env var/option/`#define`/
hub header/TODO/numeric row.

## Placement and validation

Folded by `scripts/fold-into-blocks.py --fix-whitespace` onto r742 (`base` `2836c22f3`, old tip `02772f817`):
`0012` (new `src/llama-host-prefetch.h` + `src/llama-ple-prefetch-plan.h` explicit owners, `src/llama-mmap.cpp`),
`0016` (`src/models/qwen4exp.cpp` last-touch), `0018` (`tests/CMakeLists.txt` + `tests/test-ple-prefetch-plan.cpp`).
Release `v20-2836c22f3-r743`, derived tip `14230e4af`, tree `09f65b60e64bb129892452624de5a844f61e1c05`.

Validation: `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 22
within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 2 new, hub churn 0, credit 69/300/0,
numeric 120 rows, host-alloc clean); whole-set `all` builds rc 0 on gfx1201 (local, warning-free from the change)
and gfx1100 (`fingon`); `check-shlib-symbols.sh` 16/16 both; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS
(4 environment-exempt, fourteen delivery tests); `test-ple-prefetch-plan` 464/464 + 8/8 falsify RC=1 both arches;
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-ple-advise-once.sh` **PASS 13/13** (ref/off/dec/
decoff text identical, 29076/84352 skipped, 1 reset, 1.53x switch, journal clean); coherence 4B `111 chars
sha=7e6229b260f6` (1 GPU layer and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`; Windows-target syntax
parse of the changed `qwen4exp` unity and `llama-mmap.cpp` rc 0 (0 errors, 0 target-file diagnostics; mingw-w64 +
libc++ headers, ROCm clang 23).  Not run / theirs: Windows 11 / MSVC / dual-R9700 silicon (contributor's), NVIDIA/CUDA
compile, gfx1151 (`halo` off-limits this session), gfx1200 silicon.
