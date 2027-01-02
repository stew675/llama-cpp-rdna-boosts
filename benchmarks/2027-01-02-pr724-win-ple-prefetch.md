# PR #724 -- Windows PLE `PrefetchVirtualMemory` page deduplication, coalesced ranges, epoch-checked bitmap commit and page-unit census, r743 (2027-01-02)

**Submission.** Contributor PR #724 (`@zhq445078388` / `yikuaier <445078388@qq.com>`), cut against r735, a 6-file
patch (1683 insertions / 35 deletions): `src/llama-mmap.cpp/.h`, new `src/llama-ple-prefetch-plan.h`,
`src/models/qwen4exp.cpp`, `tests/CMakeLists.txt`, new `tests/test-ple-prefetch-plan.cpp`.  Accepted and folded into
blocks `0012` + `0016` + `0018`; the submission archive is `archive/work/pr-724-win-ple-prefetch-r743/`.

**Delivery shape (r743).**  New pure-C++17 `src/llama-ple-prefetch-plan.h` planner (overflow-safe page span,
epoch-checked two-phase plan/commit, range merge, page-unit census); narrow `src/llama-host-prefetch.h` for the
prefetch helpers (keeps hub header `src/llama-mmap.h` untouched, churn 0); `src/llama-mmap.cpp` helpers and
page-aligned/overflow-safe merge; Windows `qwen4exp.cpp` host-PLE gather (>= 4096 rows) using the planner,
`GlobalMemoryStatusEx` pressure reset and `LLAMA_PLE_ADVISE_ONCE=0` legacy switch; `tests/test-ple-prefetch-plan.cpp`
(464 checks) added to the required offline ctest list.  No new env var/option/`#define`/hub header/`TODO`/numeric row.

## Contributor measurements (r735, Windows 11 / dual R9700 gfx1201, ROCm 10.2, `M2b` Qwen3.8-Flash-Next Q4_K_M, `2x -sm layer`, 24K prompt, `n=256`) -- theirs

- Offline Release (`-DNDEBUG`), Clang++ default/scalar + MSVC: `test-ple-prefetch-plan` 464/464 checks PASS, 0
  warnings; 8/8 `--falsify-ple-*` negative controls RC=1 (`24/24` total).
- `check-system-headers.py`: 0 violations across 6 files / 1,680 lines.  ROCm gfx1201 Release build: only `llama.dll`
  rebuilt, `+0` warning delta, other 8 core binaries byte-identical to base.
- Dual-R9700 ABBA (2 swapped cold-start pairs, 2 reps each): page advisories `574,474 -> 258,552` calls with
  `315,922` skipped (55.0 %, exact sum) and 0 resets; `rep0` PP 720.41 -> 730.79 t/s (+1.44 %), TTFT -1.43 %;
  `rep1` PP 192.83 -> 202.45 t/s (+4.99 %), TTFT -4.82 %; 8/8 outputs identical `text_sha256` prefix `e4ad6817395e`.
- Pre-existing host finding reported by them: all four ABBA runs (OFF and ON) triggered a `ggml_gallocr` `ROCm_Host`
  buffer reallocation (`0.43 -> 240.32 MiB`) before `rep1` prefill, dropping rep1 prefill from ~730 to ~195 t/s; it is
  present in both arms and confounds the rep1 percentage.

## Independent verification here (Linux / ROCm 10.2; local gfx1201, `fingon` gfx1100)

- Planner suite built and run in the whole-set build on both arches: `464/464` PASS, all `8/8` `--falsify-ple-*` RC=1
  (Clang++ `-Werror -Wshadow -Wconversion -Wsign-conversion` also clean standalone with g++/clang++).
- Whole-set `all` build rc 0 at tree `09f65b60e64bb129892452624de5a844f61e1c05` (tip `14230e4af`) on gfx1201 and
  gfx1100; warning-free from the change (an unused `distinct_pages` on POSIX was fixed during integration).
- Windows-target syntax parse (ROCm clang 23, `--target=x86_64-w64-windows-gnu`, mingw-w64 + libc++ headers): changed
  `qwen4exp` unity and `llama-mmap.cpp` rc 0, 0 errors, 0 target-file diagnostics.
- `validate-set.sh` PASS (strict 21/21, tree match, whitespace OK, closure 22 within ratchet 32, block syntax 73
  within 76, rung 0 unexplained / 0 moved / 2 new, hub churn 0, credit 69 handles / 300 rows / 0 debt, numeric 120
  rows, host-alloc clean); `check-shlib-symbols.sh` 16/16 both arches; `check-gen-docs.sh` OK; `check-offline-tests.sh`
  PASS (4 environment-exempt, fourteen delivery tests).
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (base on ROCm 10.2, GPU journal clean); `gate-ple-advise-once.sh`
  **PASS 13/13** (Linux arm unchanged: ref/off/dec/decoff texts identical, 29,076/84,352 skipped, 1 reset, 1.53x
  switch, journal clean); coherence 4B `111 chars sha=7e6229b260f6` (1 GPU layer and 3-GPU tensor), gfx1100 9B
  `116 chars sha=0fcee4c7c9cb`.
- Not run / theirs: Windows 11 / MSVC / dual-R9700 silicon arms; NVIDIA/CUDA compile; gfx1151 (`halo` off-limits
  this session); gfx1200 silicon.
