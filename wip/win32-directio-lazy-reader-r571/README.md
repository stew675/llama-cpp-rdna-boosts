# wip/win32-directio-lazy-reader-r571

Status: DRAFT -- user review pending; NOT submitted.

## Summary

Adds a Windows (`_WIN32`) `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` DirectIO backend for `llama_lazy_reader` (PLE on-demand table reader), default-on on Windows under `--lazy-mode auto` with a bounded 512 MiB host arena for large (>4 GiB) lazy tables, and an environment kill switch `LLAMA_LAZY_DIRECT_IO=0` (or `LLAMA_LAZY_BUF_MB=0`) that restores the Windows mmap lazy path. POSIX code paths and defaults are untouched.

Key details:
- **`src/llama-lazy-reader.h` / `src/llama-lazy-reader.cpp`**:
  - Adds `LLAMA_LAZY_READER_WIN32` (`_WIN32`), appends `std::string path;` as the last member of `llama_lazy_reader::config` (preserving positional aggregate initializers), and adds `bool ready() const`.
  - Opens UTF-8 paths via `MultiByteToWideChar(CP_UTF8)` + `CreateFileW(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS)`.
  - Queries sector alignment via `GetFileInformationByHandleEx(FileStorageInfo)`, uses `max(4096, queried)` requiring a power of 2, attaches the handle to an I/O Completion Port (`CreateIoCompletionPort`), allocates `QD = min(64, n_threads * 8)` (default 32) `_aligned_malloc` bounce buffers, and probe-reads both the first and last page (EOF edge) in the constructor. Any open/probe failure or `LLAMA_LAZY_DIRECT_IO=0` cleans up resources and leaves `ready() == false` (no abort).
  - Coalesces consecutive sorted miss pages whose sector-aligned spans touch or overlap (up to 16 pages) into one unbuffered overlapped `ReadFile` into the bounce buffer, handles short reads at unaligned EOF (`got >= needed`), and writes directly into the bounded arena. Runtime DirectIO errors retry once via a buffered synchronous handle before `GGML_ABORT`.
- **`src/llama-model.cpp`**:
  - On Windows (`!use_mlock`), releases `llama_mmap` objects for shards with no live host-backed tensor ranges (`mmaps_used[idx].empty()`, e.g., a standalone PLE shard). Keeping an unused file mapping alive retains NTFS's `DataSectionObject` and serializes concurrent `FILE_FLAG_NO_BUFFERING` reads on that file to QD=1 (~9-11x slower on NVMe: 6.31 ms -> 0.57 ms per MTP gather, 1.81 ms -> 0.20 ms per no-MTP gather).
- **`src/models/qwen4exp.cpp` & `src/llama.cpp`**:
  - Wires the Win32 DirectIO `llama_lazy_reader` (512 MiB default budget under `LAZY_MODE_AUTO` for tables >4 GiB; `LLAMA_LAZY_DIRECT_IO=0` or `LLAMA_LAZY_BUF_MB=0` falls back to `TENSOR_READ_LAZY` mmap) and supports direct host-buffer dequantization (`LLAMA_PLE_DIRECT`) on the managed reader path.
- **`tests/test-lazy-reader.cpp` & `tests/CMakeLists.txt`**:
  - Adds a full Win32 unit test arm (UTF-8 temp files, non-sector-multiple sizes, unaligned `data_offs` straddling sectors, partial EOF page, clock eviction, single-slot clamp, page-size bump, 4-thread contention, `LLAMA_LAZY_DIRECT_IO=0/1` toggle, and forced-failure `ready() == false` checks).

## Packaging

- **Branch base**: `v20-c4b6890f8-r571` (`origin/main` `e37e7034`, release commit `f5721a2b`, delivery tree `312ccaf052aca3db9f02d2196ac2926846e019f1`).
- **Build/GPU verification base**: `v20-c4b6890f8-r568` (`d919d324`, delivery tree `22c63e23e9cc4595624eac1f8581c36ef3354720`). Zero semantic code delta vs the verified `r568`/`r570` patch (only trivial line-offset shifts in `src/models/qwen4exp.cpp`: `+4`, `+4`, `+11`).
- **Target fold block**: `patches/0012-rdna-boosts-block-0012-the-model-loader-graph-contex.patch` (note: `src/llama-lazy-reader.h` and `src/models/qwen4exp.cpp` are also touched by `0016`, and `src/llama-model.cpp` by `0000`).
- **Patch**:
  - `0001-llama-add-Win32-DirectIO-backend-for-llama_lazy_read.patch` (7 files, `+906/-21`, SHA-256 `46924c9b02f3267448fddd48657b6ccb7abc88a468adf4386fbb03956cd9c2bc`)
- **Env vars**: `LLAMA_LAZY_DIRECT_IO` registered in `DIAGNOSTIC.md` section 4; Windows 512 MiB default noted on `LLAMA_LAZY_BUF_MB` in `ENVIRONMENT.md` section 4 (`LLAMA_*` covered by namespace scan).

## Verification

- **Platform**: Windows 11 (build 26300) WDDM, AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB), 64 GiB host RAM, PCIe 4.0 NVMe, AMD Software: Adrenalin Edition **26.12.1** (`DriverVersion 32.0.32031.5009`), TheRock ROCm SDK 10.0.0 (`amdhip64_7.dll` `10.0.3581.0`, HIP `7.15.26333`).
- **Model**: Qwen3.8-Flash-Next GSQ-RCO IQ3_S (27,465 MiB PLE table in shard 2) on 1x R9700 out-of-VRAM (`-cmoe -lme auto -c 32768 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 2048`, +/- MTP `draft-mtp` `n_max=4`).

| Gate / Check | Base | Result |
|---|---|---|
| `git apply --check --whitespace=error` | r568, r570, r571 | **PASS** (r571 tree `312ccaf052`, exit 0) |
| Patch hygiene (`--no-signature`, LF, ASCII, no BOM) | r571 | **PASS** (0 CR, 0 BOM, 0 non-ASCII added lines, no signature) |
| `scripts/check-hub-header-churn.py` (issue #571) | r571 | **PASS** (0 of 10 `HUB_HEADERS` touched; `--self-test` OK; full patch-set run on Windows hits line-ending mismatch applying `0000` to `rdna-boost-llama.cpp`) |
| `scripts/check-windows-portability.sh --diff-from <r571>` | r571 | **PASS** (6 C/C++ files scanned, exit 0) |
| Full Windows HIP Release build/link (`-DLLAMA_BUILD_TESTS=ON`) | r568 | **PASS** (`RC=0`, 0 warnings in modified files) |
| `test-lazy-reader.exe` (Win32 DirectIO unit suite) | r568 | **PASS** (`RC=0`, all 8 Win32 cases) |
| Greedy SHA-256 + top-20 logprob identity (`default` vs `LLAMA_LAZY_DIRECT_IO=0`, +/- MTP) | r568 | **PASS (bit-exact)**: `meanKLD=0.000000`, `maxKLD=0.000000`, `top1=100.000%`, `probs_bitexact=True` |
| Prefill-logit KLD (`llama-perplexity --kl-divergence`, `4 x 2048`) | r568 | **PASS**: `mean 0.000000`, `max 0.000050`, `same-top 100.000%` (identical to mmap control) |
| Linux ROCm 10.2 delivery gates | -- | **not run (no Linux host)** |

### Speed & Host Memory (1x R9700 IQ3_S, 6 order-balanced ABBA reps = 2 rounds x 3, ~6.33k prompt, 256 gen)

| Arm (`r568`, Adrenalin 26.12.1) | No-MTP TG (t/s) | MTP TG (t/s) | No-MTP PP (t/s) | MTP PP (t/s) |
|---|---|---|---|---|
| `LLAMA_LAZY_DIRECT_IO=0` (mmap) | 26.66 sd 2.25 `[23.15-28.70]` | 32.24 sd 1.99 `[29.24-34.26]` | 104.30 sd 8.39 `[92.54-112.08]` | 118.51 sd 7.60 `[108.67-124.63]` |
| **Default (Win32 DirectIO 512 MiB)** | **26.84** sd 1.95 `[24.33-28.64]` | **32.83** sd 1.98 `[30.38-34.89]` | **103.80** sd 8.53 `[91.50-112.82]` | 115.82 sd 7.78 `[104.49-124.36]` |
| **Delta (default vs mmap)** | **+0.67%** (`[-0.77..+5.08%]`) | **+1.82%** (`[-0.77..+4.10%]`) | -0.47% (`[-1.60..+0.66%]`) | -2.27% (`[-4.28..+0.14%]`, R1 -0.48%) |

### Host Memory / Windows Standby List Savings

- **6-rep benchmark (pre-warmed ~35 MiB PLE working set)**: `default` kept `+447 MiB` more Available RAM during no-MTP runs (`25,107` vs `24,660 MiB`) with identical WorkingSet (`18,115` vs `18,117 MiB`).
- **Fresh unseen diverse text sweep (33,018 tokens across 4 disjoint slices, 305,970 PLE page misses / 1.15 GiB unique PLE pages exercising 512 MiB clock eviction)**:
  - **WorkingSet (`after_run`)**: `18,895.4 MiB` (`default`, capped at 512 MiB arena) vs `19,576.6 MiB` (`mmap`, unbounded growth) -> **-681 MiB WorkingSet** on just 33k tokens.
  - **Available RAM (`after_run`)**: `22,894.0 MiB` (`default`) vs `22,101.0 MiB` (`mmap`, Standby Reserve hit `0.0 MiB`) -> **+793 MiB Available RAM**.
  - **Standby List retention (`after_exit - before_start`)**: `-1,485.0 MiB` (`default`, Standby Normal `-105.3 MiB`, zero PLE pages added) vs `+411.4 MiB` (`mmap`, Standby Normal `+475.5 MiB` retained after exit) -> **~1.9 GiB net Standby-List savings** after 33k tokens, scaling up to ~27 GiB as long-context sessions touch more of the 27.5 GiB PLE table.
