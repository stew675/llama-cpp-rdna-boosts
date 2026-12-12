# Win32/WDDM: Fix Single-GPU MoE Expert Cache Crashes (VMM Slab Default, `wddm-mem.cu` `UINT64_MAX` Wraparound, and Non-Local Reservation Cap)

Target baseline: `v19-8e821c729-r491` (`4c5c9979`, llama.cpp fork point `8e821c729`).  
Scope: **100% `#if defined(_WIN32) && defined(GGML_USE_HIP)`** (zero Linux or CUDA tokens changed).  
Test hardware: Windows 11 (26300), 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, 31.7 GiB WDDM local budget), Intel Core Ultra 7 270K Plus, 64 GiB RAM (`64,900 MiB` `TotalPhys`), ROCm `10.0.3688.0`.  
Test model: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (`51.05 GiB` main + `26.82 GiB` PLE, 48 MoE layers, `47.96 GiB` host expert set) on 1x R9700 (`-dev ROCm0 -ngl 999 -ncmoe 48 -c 32768 -ctk q8_0 -ctv q8_0 -fa on`).

---

## Summary of Three Root Causes Found & Fixed

Running host-offloaded MoE models with the expert cache (`-ncmoe 48`) out of the box on Windows WDDM ROCm hits **two sequential fatal crashes**, and fixing the second uncovered a **64-bit unsigned wraparound bug in `wddm-mem.cu`**:

### 1. Crash 1 — `GGML_CUDA_SLAB=1` VMM `hipMemSetAccess` Access Violation (`0xC0000005`)
- With stock defaults (`GGML_CUDA_SLAB=1`), arming the movable-boundary VMM slab calls `hipMemSetAccess()` (`ggml-cuda-slab.cu:115`) and immediately segfaults inside `amdhip64_7.dll`:
  ```text
  exit 0xC0000005 (dt = 11.8 s)
  amdhip64_7.dll + 0x39701F, hipMemSetAccess() + 0x3F byte(s)
  ```
- **Fix (`ggml/src/ggml-cuda/ggml-cuda-slab.cu`)**: Under `#if defined(_WIN32) && defined(GGML_USE_HIP)`, default `GGML_CUDA_SLAB` to `0` when unset so the expert cache cleanly uses its static `hipMalloc` arena (`24,918 MiB`). `GGML_CUDA_SLAB=1` still explicitly overrides for testing future ROCm drivers.

### 2. Bug in `wddm-mem.cu` — `ggml_hip_win_shared_mem_info()` Overflows `uint64` on WDDM 3.x `SYSMEM` Segment
- Dumping all `D3DKMT_QUERYSTATISTICS_SEGMENT` entries for R9700 on Windows 11 WDDM 3.x explains why the existing `limit += seg.CommitLimit` loop returned a bogus `64,900 MiB` (`TotalPhys`):
  ```text
  GlobalMemoryStatusEx: TotalPhys = 64900 MiB, AvailPhys = 48153 MiB

  AMD Radeon AI PRO R9700 (LUID 00000000:0001c8f8):
    seg[0]: Ap=0 SegType=1 (MEMORY)   CommitLimit=0x00000007edf58000 (32479 MiB)  Resident=  152 MiB
    seg[1]: Ap=1 SegType=0 (APERTURE) CommitLimit=0x00000001ffe00000 ( 8190 MiB)  Resident=    0 MiB
    seg[2]: Ap=1 SegType=0 (APERTURE) CommitLimit=0x0000000dd86b6000 (56710 MiB)  Resident=    0 MiB
    seg[3]: Ap=1 SegType=2 (SYSMEM)   CommitLimit=0xffffffffffffffff (UINT64_MAX) Resident=    2 MiB  <-- hipHostMalloc lands here!
  ```
- `seg[3]` (`D3DKMT_QUERYSTATISTICS_SEGMENT_TYPE_SYSMEM`) is where `hipHostMalloc(portable|mapped)` actually allocates (verified: a `2 GiB` `hipHostMalloc` moves `seg[3]` from `2 MiB` to `2,055 MiB`, while `seg[1]`/`seg[2]` remain `0 MiB`), and Windows sets `seg[3].CommitLimit = UINT64_MAX` (`~0ULL`).
- Summing `limit += seg.CommitLimit` wraps 64-bit unsigned arithmetic by `-1` byte and yields `seg[1] + seg[2] = 64,900 MiB` (100% of host RAM; on Intel iGPU `3,983 + 64,901 = 68,883 MiB > TotalPhys`).
- Meanwhile, `gdi32.dll` already exports `D3DKMTOpenAdapterFromLuid` + `D3DKMTQueryVideoMemoryInfo` + `D3DKMTCloseAdapter` (WDDM 2.0+, zero new link dependencies). Querying `D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL` returns the exact OS-enforced figures:
  ```text
  0 GiB (init)      : Budget=47748  Usage=    0  AvailRes=24002  AllProcApRes=    2 MiB
  +2 GiB hipHost    : Budget=47748  Usage= 2053  AvailRes=24002  AllProcApRes= 2055 MiB
  +4 GiB hipHost    : Budget=47748  Usage= 4101  AvailRes=24002  AllProcApRes= 4103 MiB
  +6 GiB hipHost    : Budget=47748  Usage= 6149  AvailRes=24002  AllProcApRes= 6151 MiB
  +8 GiB hipHost    : Budget=47748  Usage= 8197  AvailRes=24002  AllProcApRes= 8199 MiB
  after hipHostFree : Budget=47748  Usage= 2053  AvailRes=24002  AllProcApRes= 2055 MiB  (ROCclr caches freed pinned slab)
  ```
- **Fix (`ggml/src/ggml-cuda/wddm-mem.cu`)**:
  - Guard `if (seg.CommitLimit != ~0ULL)` in the aperture segment walk while preserving all-process `seg.BytesResident` summation.
  - Add `ggml_hip_win_shared_mem_budget(budget_mib, avail_res_mib, resident_mib)` using `D3DKMTQueryVideoMemoryInfo(D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL)` via dynamic `gdi32.dll` lookup (closing `hAdapter` every call; falling back cleanly to `seg_limit` / `seg_limit / 2` on pre-WDDM 2.0).
  - Forward `ggml_hip_win_shared_mem_info()` to `ggml_hip_win_shared_mem_budget()` so the exit census diagnostic also reports the real WDDM shared budget (`47,748 MiB`) rather than the `UINT64_MAX`-wrapped `64,900 MiB`.

### 3. Crash 2 — `MOE_HOST_POOL` Pinning Past WDDM `AvailableForReservation` Trips GPU TDR (`hipErrorLaunchFailure`)
- Directly answering the comment at `moe-expert-cache.cu:3120-3131` (issue `#274` / `#278`): with `GGML_CUDA_SLAB=0`, `pool_ram_cap_locked()` targets `85% of MemAvailable` (`~39.4 GiB`). On Windows WDDM ROCm, `hipHostMalloc(portable|mapped)` does **not** return a clean allocation failure for `g_pinned_off` to latch — instead, pushing non-evictable `seg[3]` (`SYSMEM`) usage past **`AvailableForReservation` (`24,002 MiB` = `23.44 GiB`)** stalls ~19 s and triggers a WDDM GPU TDR (`ROCm error: unspecified launch failure`, `current device: -1`, `0xC0000409`).
- Knife-edge `MOE_HOST_POOL_RAM_PCT` sweep on this 64 GiB R9700 box (`GGML_CUDA_SLAB=0`, no WDDM cap):
  ```text
  RAM_PCT   pool_cap      peak_shared   result
  ---------------------------------------------------------------------
  35%       15,239 MiB    18.61 GiB     PASS  (ready 17.9 s)
  40%       17,738 MiB    17.91 GiB     PASS  (ready 17.6 s)
  45%       19,932 MiB    20.02 GiB     PASS  (ready 18.0 s)
  50%       22,158 MiB    22.15 GiB     PASS  (ready 19.3 s)
  52%       23,462 MiB    22.26 GiB     CRASH hipErrorLaunchFailure TDR (21.2 s)
  55%       24,767 MiB    22.28 GiB     CRASH hipErrorLaunchFailure TDR (21.6 s)
  60%       26,676 MiB    22.39 GiB     CRASH hipErrorLaunchFailure TDR (22.6 s)
  ```
  Notice the cliff (`22.15 GiB` pass vs `22.26 GiB` TDR, plus ~1.2–1.5 GiB ROCm/ring overhead) sits **right at `AvailableForReservation = 24,002 MiB` (`23.44 GiB`)**. This also explains issue `#274` (`~9.3–9.4 GiB` on a 47 GiB classic-WDDM box where `Budget ≈ 23.5 GiB` -> `AvailableForReservation ≈ 11.7 GiB` minus existing shared usage).
- **Fix (`ggml/src/ggml-cuda/moe-expert-cache.cu`)**: Under `#if defined(_WIN32) && defined(GGML_USE_HIP)` inside `pool_ram_cap_locked()`, clamp `g_pool_ram_cap` to `MOE_HOST_POOL_WIN32_SHM_PCT` (default `70%`, `0` disables) of `(AvailableForReservation - resident)`, leaving ~30% headroom for ROCm's pinned caches, bounce ring, `cuda_h2d_gbps()` probe, and desktop processes. Explicit `-lme N` / `MOE_HOST_POOL_MIB=N` budgets remain untouched (`g_pool_budget_explicit`).

---

## Verification

### 1. Three-Arm Ablation (1x R9700, `Qwen3.8-Flash-Next IQ3_S`, `-dev ROCm0 -ngl 999 -ncmoe 48 -c 32768 -ctk q8_0 -ctv q8_0 -fa on`)
```text
Arm                                              Result        Time    Details
------------------------------------------------------------------------------------------------------------------------
Arm 1: GGML_CUDA_SLAB=1, WIN32_SHM_PCT=0         CRASH         11.8 s  0xC0000005 in amdhip64_7.dll hipMemSetAccess+0x3F
Arm 2: GGML_CUDA_SLAB=0, WIN32_SHM_PCT=0         CRASH         26.3 s  0xC0000409 ROCm unspecified launch failure (dev -1)
Arm 3: DEFAULT (0 env overrides)                 PASS (rc=0)   17.4 s  cap=16684 MiB (70% of 24002-167), peak_sh=18.14 GiB
```
Arm 3 default run metrics:
- `cuda_h2d_gbps`: `18.9–20.5 GB/s` (`512 MiB x3` in `78.8–85.0 ms`) — stock calibration untouched and healthy.
- `arena`: `24,918.0 MiB` (`52.0%` of `47,962.5 MiB` host set), `host pool (L2)`: `16,580.8 MiB` pinned (`0` evictions).
- `short` (128 tok): `tg = 16.7 t/s`, `MoE arena hit = 92.77%`.
- `ctx4k` (3,651 prompt tok): `pp = 73.9 t/s`, `tg = 22.5 t/s`, `MoE arena hit = 93.12%`.
- Clean `CTRL_BREAK` shutdown: `rc = 0`, full exit census (`88.79%` hit / `10.30%` fill / `0.91%` cold).

### 2. Bit-Exact Output Parity (Default vs Manual `GGML_CUDA_SLAB=0 MOE_HOST_POOL_WIN32_SHM_PCT=0 MOE_HOST_POOL_RAM_PCT=35`)
Deterministic greedy (`/v1/chat/completions`, `temperature=0, top_k=1, seed=42, enable_thinking=false`):
```text
Prompt                     Default SHA256   Manual Ref SHA256   Match
-----------------------------------------------------------------------
short (64 tok)             4db0c4b629a8     4db0c4b629a8        EXACT
needle (431 tok, ZETA-...) 8dddd4251243     8dddd4251243        EXACT (needle=True: "ZETA-9482-OMEGA")
```

### 3. Two-GPU Regression Check (2x R9700, `Qwen3.8-27B Q4_K_M`, `-sm tensor -fa 1 -b 2048 -ub 2048 -p 2048 -n 64 -r 3`)
```text
pp2048 : 2036.20 +/- 4.13 t/s
tg64   :   57.38 +/- 1.23 t/s
AR/ROCm warnings: 0
```

### 4. Clean Patch Apply Check
- Verified `git apply --check -v -C3` with **0 offset / 0 fuzz** on a clean `8e821c729` worktree patched with all 19 upstream `v19-8e821c729-r491` blocks.

---

## Suggested Documentation Updates
- `DIAGNOSTIC.md` §1.3 (`GGML_CUDA_SLAB`): note default is **off** on Windows HIP (`hipMemSetAccess` crashes on WDDM; `GGML_CUDA_SLAB=1` overrides).
- `ENVIRONMENT.md` §1.2.1 (below `MOE_HOST_POOL_RAM_PCT`): add `MOE_HOST_POOL_WIN32_SHM_PCT` (default `70`, Windows HIP only, `0` disables) — caps auto-sized pinned host pool to `%` of `(D3DKMT NON_LOCAL AvailableForReservation - resident)`.
