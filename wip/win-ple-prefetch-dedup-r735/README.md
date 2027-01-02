# win-ple-prefetch-dedup-r735

> Windows PLE `PrefetchVirtualMemory` page deduplication, contiguous range coalescing,
> two-phase epoch-checked bitmap commit, and unified page-unit `LLAMA_PLE_CENSUS` accounting,
> rebased cleanly onto `v20-2836c22f3-r735` (canonical tree `df48f0f919c5d0f88aedf3748dd5c860dc2279d8`).
>
> **Kill-switch `LLAMA_PLE_ADVISE_ONCE=0` restores the uncached legacy row-prefetch path.**
> Top-level `ENVIRONMENT.md` and `DIAGNOSTIC.md` are intentionally untouched here.

## Base & Attribution

- Base release: `v20-2836c22f3-r735` (upstream base `2836c22f3`, base tree `a553bb5e775933583361db8f88d8ce9431acfbb2`, canonical tree `df48f0f919c5d0f88aedf3748dd5c860dc2279d8`, derived tip `3269a4673`).
- Patch artifact: `0001-win-ple-prefetch-dedup-r735.patch` (`84181` B, SHA-256 `c2ee5167c9e7d19fe5ec21662514082d655b4d7be40f7f7c4bb625f5db4a69f3`, pure `git diff`, `6 files changed, 1683 insertions(+), 35 deletions(-)`).
- Build and offline verification scope: **Windows ROCm / MSVCRT** (`gfx1201` build + Clang++/MSVC offline unit tests); Linux/macOS native builds and `madvise()` runtime paths were not executed on this host.
- Silicon verification scope: **Windows 11 / dual AMD Radeon AI PRO R9700 (`gfx1201`)** host across `4` ABBA swapped cold-start runs (`2` pairs, `2` reps each) plus `1` `LLAMA_PLE_DEBUG=1` diagnostic run.
- Zero hub header changes (`include/llama.h`, `common/common.h`, `ggml/include/*.h`, `src/models/models.h`, and `src/llama-impl.h` untouched).

## Target Fold Blocks (per `r735`, 6 files, 0 hub headers)

| Block | File(s) | Summary |
|---|---|---|
| `0012` | `src/llama-ple-prefetch-plan.h` (new, 500 lines), `src/llama-mmap.h` (+21), `src/llama-mmap.cpp` (+136/-33), `src/models/qwen4exp.cpp` (+119/-2) | Pure C++17 planner with 64-bit overflow-safe page span math, Windows physical memory pressure check, and `llama_ple_bitmap_state` (`std::mutex` + `uint64_t epoch`). Splits execution into two phases: `llama_ple_plan_prefetch()` (read-only bitmap query, intrabatch dedup, sort/merge, epoch snapshot) -> `llama_prefetch_checked_ex()` (`<windows.h>` isolated in `llama-mmap.cpp`, returning exact `ok`, `os_calls`, `submitted_pages`) -> `llama_ple_commit_prefetch_plan()` (only when `submit_res.ok` and `state.epoch == planned_epoch`). `force_reset` increments `epoch` and clears the table under lock so concurrent resets cannot race or partially clear snapshots. Unified page-unit accounting via `llama_ple_census_record()` on Windows; Linux/macOS `madvise()` branch and regex preserved unchanged. |
| `0018` | `tests/test-ple-prefetch-plan.cpp` (new, 904 lines), `tests/CMakeLists.txt` (+3) | Release-active (`-DNDEBUG`) offline unit test (`T1`-`T13`, 464 checks) plus 8 deterministic `--falsify-ple-*` negative controls, registered under `LABEL "main behavior"` alongside `test-moe-event-lifetime` and `test-moe-cpu-pool-oracle`. Note for integration folding: block `0012` also carries a hunk in `tests/CMakeLists.txt`, so apply context must be checked in order across `0012` and `0018`. |

## Environment Variables (Windows path)

| Variable | Default | Semantics |
|---|---|---|
| `LLAMA_PLE_ADVISE_ONCE` | `1` (on unless `0`) | Enables Windows page-deduplicated prefetch bitmap. Setting `0` restores the uncached legacy row-prefetch path (still routed through `llama_prefetch_checked_ex()` for matching distinct-page census units). |
| `LLAMA_PLE_CENSUS` | existing (`0` unless set) | Existing census toggle. On Windows, keeps the historical `madvise calls` format label while counting distinct OS-accepted pages (`advise_calls`), bitmap-skipped distinct pages (`advise_skipped`, excluding intrabatch dedup), and bitmap resets (`advise_resets`). |
| `LLAMA_PLE_DEBUG` | existing (`0` unless set) | Emits `ple prefetch (win):` per-ubatch diagnostics (`mode`, `rows`, `valid`, `invalid`, `touched_pages`, `fresh_pages`, `bitmap_skipped_pages`, `intrabatch_dedup`, `ranges`, `os_calls`, `submitted_pages`, `ok`, `committed`, `bitmap`, `reset`, `epoch`). |

## Key Invariants & Review Closure

Independent cross-family re-review passed with `0/0/0/0` (P0/P1/P2/P3) after closing all prior `3 P2 + 2 P3` findings:

1. **No bitmap poisoning on transient OS failure**: `llama_prefetch_checked_ex()` reports `ok=false` when `PrefetchVirtualMemory` is unavailable, given no valid range, or returns `FALSE`; `llama_ple_commit_prefetch_plan()` only runs when `submit_res.ok` is true (`T11` + `--falsify-ple-poison-on-fail`).
2. **Atomic whole-table reset vs plan/commit**: `llama_ple_bitmap_state` (`std::mutex` + `epoch`) guards bitmap reads, full clears, and epoch-checked commits while keeping the OS prefetch call outside the lock (`T12a`/`T12b`/`T12c` + `--falsify-ple-reset-race`).
3. **Unified Windows census units**: `OFF` and `ON` paths both count distinct OS pages accepted by `llama_prefetch_checked_ex()`; intrabatch dedup is reported separately from cross-batch bitmap skips (`T13`).
4. **Patch and fold-block hygiene**: pure `git diff` (no `From:` mail header), zero privacy hits, explicit `0012` + `0018` block mapping.

## Offline Verification Matrix (Windows Release, `-DNDEBUG`)

### Unit Tests (`tests/test-ple-prefetch-plan.cpp`)

| Toolchain | Flags | Warnings | Positive (`T1`-`T13`) | Negative (`8` `--falsify-ple-*`) |
|---|---|---:|---|---|
| Clang++ Default | `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Werror -Wshadow -Wconversion -Wsign-conversion` | `0` | `checks=464 fails=0` (`RC=0`) | `8/8 RC=1` |
| Clang++ Scalar | same + `-mno-avx2 -mno-avx -mno-sse4.2` | `0` | `checks=464 fails=0` (`RC=0`) | `8/8 RC=1` |
| MSVC `cl.exe` | `/nologo /std:c++17 /O2 /DNDEBUG /W4 /WX /EHsc` | `0` | `checks=464 fails=0` (`RC=0`) | `8/8 RC=1` |

Total: `3/3` positive runs `464/464` (`RC=0`), `24/24` negative controls `RC=1`:

- `--falsify-ple-no-dedup`: `checks=472 fails=4` (`RC=1`)
- `--falsify-ple-no-merge`: `checks=464 fails=3` (`RC=1`)
- `--falsify-ple-32bit-trunc`: `checks=464 fails=1` (`RC=1`)
- `--falsify-ple-no-reset`: `checks=457 fails=4` (`RC=1`)
- `--falsify-ple-ignore-killswitch`: `checks=460 fails=2` (`RC=1`)
- `--falsify-ple-bad-bounds`: `checks=464 fails=1` (`RC=1`)
- `--falsify-ple-poison-on-fail`: `checks=457 fails=4` (`RC=1`)
- `--falsify-ple-reset-race`: `checks=453 fails=2` (`RC=1`)

### Production TUs, System Headers, Patch & Release Build

- Production TU compile (`-DNDEBUG -D_CRT_SECURE_NO_WARNINGS -D_WIN32_WINNT=0x0A00`): `src/llama-mmap.cpp` and `src/models/qwen4exp.cpp` compile with `RC=0` and `0` warnings under Clang++ (`-Wall -Wextra -Werror`; `qwen4exp.cpp` with `-Wno-shadow -Wno-unused-function`) and `0` new/modified-line warnings under MSVC `/utf-8 /W4`.
- `scripts/check-system-headers.py --diff-from HEAD~1 -v`: `6` delivered files (`2` whole, `4` inserted lines), `1680` lines judged, `0` violations, `RC=0`.
- `git diff --check`: `RC=0`. Forward apply on clean `v20-2836c22f3-r735` tree (`df48f0f9`) and reverse apply (`-R`) with `core.autocrlf=false --check --whitespace=error`: both `RC=0`.
- ROCm Release (`gfx1201`, AMD clang 23.0.0, Ninja, OpenMP ON): only `llama.dll` rebuilt (`9.36 s`, `2 == 2` warnings, `+0` delta, `8/8` other core binaries byte-identical to `base_r735`).
  - `base_r735` `llama.dll`: `5690368` B, SHA-256 `70011B2CB76F2A04251AE0177B49864234B483D42D574CB5C800E96DF8033CA6`
  - `p01_ple` `llama.dll`: `5700096` B, SHA-256 `C49CB6C5D3852C090BA1DDC19291B2EAA5B2036FD88D7F76209809D8098A4A0C`

## Silicon Verification on Dual-R9700 Host (`gfx1201`, Windows 11)

Scene: `M2b` (`Qwen3.8-Flash-Next-Q4_K_M`, `2x` `-sm layer`, `-cmoe -lme auto -c 65536 -ctk q8_0 -ctv q8_0 -fa on -b 4096 -ub 4096 -np 1 --no-cache-prompt -cram 0 --no-context-shift --seed 42`, `MOE_CPU_MISS_POOL=0`, `ROCBLAS_USE_HIPBLASLT=0`, `24000` prompt tokens, `n=256` completion tokens). All `5/5` runs passed Win32 Toolhelp32 loaded-module SHA-256 verification against `p01_ple` `llama.dll`, with `remaining_process_count == 0` and unchanged read-only heatmap prior SHA-256.

| Run | Mode | `rep0` PP (t/s) | `rep0` TG (t/s) | `rep0` TTFT (ms) | `rep1` PP (t/s) | `rep1` TG (t/s) | `rep1` TTFT (ms) | `PLE advise census` (calls / skipped / resets) | `text_sha256[:12]` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `T1_pair1_OFF` | `LLAMA_PLE_ADVISE_ONCE=0` | 710.50 | 13.90 | 33796.2 | 185.69 | 28.44 | 129277.3 | `574,474 / 0 / 0` | `e4ad6817395e` |
| `T1_pair1_ON` | `LLAMA_PLE_ADVISE_ONCE=1` | 728.75 | 14.06 | 32953.8 | 197.32 | 28.57 | 121644.7 | `258,552 / 315,922 / 0` | `e4ad6817395e` |
| `T1_pair2_ON` | `LLAMA_PLE_ADVISE_ONCE=1` | 732.82 | 13.49 | 32779.0 | 207.57 | 27.22 | 115648.7 | `258,552 / 315,922 / 0` | `e4ad6817395e` |
| `T1_pair2_OFF` | `LLAMA_PLE_ADVISE_ONCE=0` | 730.32 | 13.93 | 32888.7 | 199.97 | 27.53 | 120032.4 | `574,474 / 0 / 0` | `e4ad6817395e` |
| `T1_debug_ON` | `2048` tok, `n=64`, `DEBUG=1` | 384.48 | 13.38 | 5340.5 | - | - | - | `25,570 / 0 / 0` | `09689340b0aa` |

- **ABBA swapped-pair averages**:
  - `rep0` (cold first pass): PP `720.41 -> 730.79 t/s` (**`+1.44%`**), TTFT `33342.5 -> 32866.4 ms` (`-0.48 s`, `-1.43%`).
  - `rep1` (second 24K pass): PP `192.83 -> 202.45 t/s` (**`+4.99%`**), TTFT `124654.8 -> 118646.7 ms` (**`-6.01 s`, `-4.82%`**).
- **Exact deduplication**: both independent cold-start pairs reproduced `258,552 + 315,922 = 574,474`, skipping exactly **`55.0%`** (`54.99%`) duplicate page advisories with `0` resets.
- **Debug telemetry (`T1_debug_ON`)**: `rows=32704 valid=32704 invalid=0 touched_pages=33561 fresh_pages=24405 bitmap_skipped_pages=0 intrabatch_dedup=9156 ranges=23722 os_calls=1 submitted_pages=24405 ok=1 committed=1 bitmap=1 reset=0 epoch=0 24.525 ms` (small decode batches such as `rows=16` stay `bitmap=0 committed=0` as expected).
- **Parity**: `8/8` ABBA cold-start outputs (`4` runs x `2` reps) match byte-for-byte (`text_sha256` prefix `e4ad6817395e`).
- **Scope & pre-existing host finding**:
  - Windows-only host verification; Linux/macOS native builds and `madvise()` runtime tests were not run here.
  - Under `M2b` (`dev0=310.53 MiB free`, `dev1=274.96 MiB free`), **all 4** ABBA runs (both `OFF` and `ON`) triggered a pre-existing `ggml_gallocr_reserve_n_impl: reallocating ROCm_Host buffer from size 0.43 MiB to 240.32 MiB` before `rep1` prefill, dropping `rep1` prefill throughput from `~730 t/s` to `~195 t/s` (then shrinking back to `0.42 MiB` before `rep1` decode, where `MoE arena=99.32%` raised decode to `~28 t/s`). This reallocation is pre-existing and unaffected by `LLAMA_PLE_ADVISE_ONCE`.
