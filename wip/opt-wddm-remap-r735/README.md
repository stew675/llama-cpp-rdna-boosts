# opt-wddm-remap-r735

> Windows HIP WDDM device-remap submission optimizations (single pre-flush
> `cudaEventDisableTiming` `hipEventRecord` kick, lock-free per-domain AR-dirty
> epoch skip for blocking-site `comm_flush`, honest poll telemetry) plus a
> cross-platform opt-in `n_tok == 1` async device-remap bypass (`default 0`),
> cleanly rebased onto `v20-2836c22f3-r735` (for `stew675/llama-cpp-rdna-boosts`,
> based on `v20-2836c22f3-r737`).
>
> **Kill switches restore baseline behavior: `GGML_MOE_DEVREMAP_WDDM_EVENT_KICK=0`,
> `GGML_CUDA_WIN32_COMM_EPOCH_SKIP=0`, and `GGML_MOE_DEVREMAP_ASYNC_1TOK=0` (default; set `1` to enable).**
> Top-level `ENVIRONMENT.md` and `DIAGNOSTIC.md` are intentionally untouched here.

## Base & Attribution

- Target repository: `stew675/llama-cpp-rdna-boosts` (based on `v20-2836c22f3-r737`; patch applies cleanly to the `v20-2836c22f3-r735` canonical tree with 0 conflicts, and `r735 -> r737` has 0 overlapping source paths).
- Patch artifact: `0001-opt-wddm-remap-r735.patch` (`115,659` B, SHA-256 `477EFBB3B27F2F192D08A03F7DEB6F8FA0D9BEF4996F0FEFB28720E75670CA78`, pure `git diff`, `5 files changed, 2017 insertions(+), 70 deletions(-)`).
- Build and offline verification scope: **Windows ROCm / MSVCRT** (`gfx1100`, `gfx1151`, `gfx1201` compile checks + Clang++/MSVC offline unit tests); Linux/macOS native builds and non-Windows runtime paths were not executed on this host.
- Silicon verification scope: **Windows 11 / dual AMD Radeon AI PRO R9700 (`gfx1201`)** host across `12` main verification runs (`M1c_tensor` 6-run 3-arm mirrored `B0->B1->DEF | DEF->B1->B0`, `M1c_layer` 4-run 2-arm ABBA, `M1b_1x_IQ3S` 2-run `B0->DEF` pair) plus a `4`-run 2-arm ABBA follow-up confirmation on `M1c_tensor`, driven via the `rdna-boosts-launcher` (`https://github.com/zhq445078388/rdna-boosts-launcher`) headless CLI.
- Zero hub header changes (`include/llama.h`, `common/common.h`, `ggml/include/*.h`, `src/models/models.h`, and `src/llama-impl.h` untouched).
- Thanks to `@stew675` for the `v20-2836c22f3-r735` / `r737` base and Windows WDDM device-remap infrastructure.

## Target Fold Blocks

| File | Diff Stat | Target Fold Block (`r737`) | Hunk Ownership & Boundary |
|---|---|---|---|
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `184` lines changed | **Block `0016`** (primary: Windows WDDM comm registration, domain flush & blocking-site `comm_flush`), **Block `0014`** (allreduce launch hook), **Block `0001`** (forward declarations) | Block `0016` owns the Windows WDDM comm registration/unregistration, `ggml_backend_cuda_comm_flush`, `ggml_cuda_win32_comm_epoch_skip_enabled()`, `ggml_cuda_win32_flush_active_comm_ex()`, `bool ggml_cuda_win32_flush_active_comm_force()`, and census fields (`epoch_skip`, `skipped_clean`, `stream_merged`). Block `0014` owns the `ggml_backend_cuda_comm_allreduce` hunk that calls `ggml_cuda_win32_comm_mark_ar_launched(comm_ctx->win32_slot)` after `ggml_cuda_ar_allreduce()`. Block `0001` owns the forward declarations. All WDDM comm-flush functions and launch hooks are guarded under `_WIN32 && GGML_USE_HIP`; the `int win32_slot = -1;` member declaration on `ggml_backend_cuda_comm_context` sits outside platform guards. |
| `ggml/src/ggml-cuda/moe-wddm-remap-plan.h` | new, `296` lines | **Block `0008`** (the expert cache engine) | Pure C++17 lock-free `wddm_comm_epoch_registry<N>`, stream-flush gating, event-kick / async-bypass / poll-telemetry decision helpers. Header-only, free of CUDA/HIP/Windows headers. |
| `ggml/src/ggml-cuda/moe-expert-cache.cu` | `253` lines changed | **Block `0008`** (the expert cache engine & device-remap path) | Windows HIP (`_WIN32 && GGML_USE_HIP`) `devremap_event_kick(s, device)` and per-device `g_devremap_kick_ev` lifecycle; unconditional `poll_ge1ms_waits` vs true `poll_force_comm_flushes` telemetry in `report_locked()`; cross-platform opt-in `GGML_MOE_DEVREMAP_ASYNC_1TOK` (`default 0`) path selection and `dr_remap_ev` cross-stream safety. |
| `tests/CMakeLists.txt` | `4` lines changed | **Block `0008`** (primary; alternative: Block `0000`) | Registers Release-active CPU-only `test-moe-wddm-remap-plan` under `LABEL "main behavior"`. |
| `tests/test-moe-wddm-remap-plan.cpp` | new, `1,350` lines | **Block `0008`** (primary; alternative: Block `0000`) | Offline deterministic unit test suite (`180` checks) + `16` `--falsify-wddm-remap-*` negative controls mirroring `record_event_kick -> flush_blocking_site` ordering. |

## Core Optimizations & Causal Attribution

1. **Windows HIP WDDM Event Kick (`GGML_MOE_DEVREMAP_WDDM_EVENT_KICK=1`, default ON; `_WIN32 && GGML_USE_HIP` only)**:
   In the synchronous sub-mirror device-remap path, emits a single lightweight `cudaEventDisableTiming` `hipEventRecord` (`devremap_event_kick`) after `moe_cache_remap_kernel` launch (and error check) and strictly before `ggml_cuda_win32_flush_active_comm_ex()`, with no duplicate event records inside the `elapsed_ms >= 1` polling loop (`M1c_tensor` `event_kicks`: exact `75,168`; `M1c_layer`: exact `37,584`). On `M1c_tensor`, event kick alone (`B1` vs `B0`) reduced `ge1ms` waits by **`-16.34%`** (`2,041.0 -> 1,707.5`), while combined `DEF` (`event_kick=1, epoch_skip=1`) vs `B0` reduced `ge1ms` waits by **`-17.42%`** (`2,041.0 -> 1,685.5`). On `M1c_layer` (two-arm `DEF` vs `B0`), `ge1ms` dropped **`-7.50%`** (`3,032.0 -> 2,804.5`).
2. **Lock-free AR-Dirty Epoch Skip (`GGML_CUDA_WIN32_COMM_EPOCH_SKIP=1`, default ON; `_WIN32 && GGML_USE_HIP` only)**:
   Tracks launched all-reduce epochs per communicator domain via `wddm_comm_epoch_registry` so blocking-site `comm_flush` skips clean domains without acquiring `g_win32_comm_mtx`. On dual-R9700 `-sm tensor`, the blocking-site `comm_flush` census (including poll-loop forced flushes) dropped by **`-97.74%`** both vs `B0` (`104,932.5 -> 2,366.5`) and vs kick-controlled `B1` (`104,923.0 -> 2,366.5`), skipping `104,243+` clean flushes per run.
3. **Honest Poll Telemetry**:
   `ggml_cuda_win32_flush_active_comm_force()` now returns `bool` (`true` only when at least one active communicator domain was actually flushed). The telemetry line separates unconditional `poll_ge1ms_waits` from real `poll_force_comm_flushes` (honestly reporting `0` on `-sm layer` and single-GPU runs) and reports `event_kicks`, `async_1tok_bypass`, and `stream_flush_merged`.
4. **Opt-in `n_tok == 1` Async Devremap Bypass (`GGML_MOE_DEVREMAP_ASYNC_1TOK=0`, default OFF; set `1` to enable; cross-platform HIP/CUDA)**:
   Unlike the two Windows HIP WDDM flags above, `GGML_MOE_DEVREMAP_ASYNC_1TOK` is parsed and applied in `moe-expert-cache.cu` without an OS `#ifdef`, so setting `1` opts in on any HIP/CUDA build while default `0` keeps non-Windows behavior unchanged (non-Windows runtime paths were not executed on this host). Because the default sub-mirror path already served 100% of offers in our verified runs (`async_1tok_bypass=0`, `declined=0`, `fallbacks=0`), keeping default `0` avoids redundant `n_jobs x dr_remap_ev` overhead in sub-mirror mode while keeping cross-stream and mode-switch safety covered by offline positive and negative controls.

## Environment Variables & Platform Scope

| Variable | Platform Scope | Default | Semantics |
|---|---|---|---|
| `GGML_MOE_DEVREMAP_WDDM_EVENT_KICK` | Windows HIP (`_WIN32 && GGML_USE_HIP`) | `1` (on unless `0`) | Enables the single pre-flush `cudaEventDisableTiming` `hipEventRecord` kick after `moe_cache_remap_kernel` in the synchronous sub-mirror path. Set `0` to disable. |
| `GGML_CUDA_WIN32_COMM_EPOCH_SKIP` | Windows HIP (`_WIN32 && GGML_USE_HIP`) | `1` (on unless `0`) | Enables lock-free per-domain AR-dirty epoch skipping for blocking-site `comm_flush`. Set `0` to flush on every blocking site. |
| `GGML_MOE_DEVREMAP_ASYNC_1TOK` | Cross-platform HIP/CUDA (Windows verified only) | `0` (default `0`; set `1` to enable) | Opt-in async `!submirror` bypass and `dr_remap_ev` reader-event tracking for `n_tok == 1`. Default `0` leaves non-Windows and sub-mirror paths untouched. |

Table shorthand below: `E/A/K` = `GGML_CUDA_WIN32_COMM_EPOCH_SKIP` / `GGML_MOE_DEVREMAP_ASYNC_1TOK` / `GGML_MOE_DEVREMAP_WDDM_EVENT_KICK`.
Default runs (`DEF`, passing none of these three variables) self-reported `(event_kick=1, async_1tok=0, epoch_skip=1)` and `async_1tok_bypass=0`.

## Offline Verification Matrix (Windows Release, `-DNDEBUG`)

### Unit Tests (`tests/test-moe-wddm-remap-plan.cpp`)

| Toolchain | Flags | Warnings | Positive (`180` checks) | Negative (`16` `--falsify-wddm-remap-*`) | Exe SHA-256 |
|---|---|---:|---|---|---|
| Clang++ AVX2 | `-std=c++17 -O3 -DNDEBUG -Wall -Wextra -Werror` | `0` | `PASSED (180 checks)` (`RC=0`) | `16/16 RC=1` | `7B7CFE9DED62E9160E2B94B4B0FADE75EAC24C6553F3B3A6155189E01AB9E91D` |
| Clang++ Scalar | same + `-mno-avx2 -mno-avx -mno-sse4.2` | `0` | `PASSED (180 checks)` (`RC=0`) | `16/16 RC=1` | `D2DD6B90C7D1F7407CB9D1ED9094C0DCB1989BD5929AD71AF61B906849BC9BBA` |
| MSVC `cl.exe` | `/O2 /DNDEBUG /W4 /WX` | `0` | `PASSED (180 checks)` (`RC=0`) | `16/16 RC=1` | `F750A8CA4F721E13A8D0872293B316C8426F9CF2B3F22C96DD42C1CF6B3CEEDE` |

Total: `3/3` positive runs `180/180` (`RC=0`), **`48/48`** negative controls `RC=1`:

- `--falsify-wddm-remap-a0-upload-fail` (6 failed)
- `--falsify-wddm-remap-async-without-cold` (1 failed)
- `--falsify-wddm-remap-cross-device-merge` (6 failed)
- `--falsify-wddm-remap-cross-domain-clear` (6 failed)
- `--falsify-wddm-remap-cross-stream-h2d-reuse` (3 failed)
- `--falsify-wddm-remap-cross-stream-map` (10 failed)
- `--falsify-wddm-remap-event-kick-killswitch` (1 failed)
- `--falsify-wddm-remap-false-clean-window` (6 failed)
- `--falsify-wddm-remap-killswitch-ignored` (6 failed)
- `--falsify-wddm-remap-killswitch-poll` (2 failed)
- `--falsify-wddm-remap-lost-concurrent-ar` (3 failed)
- `--falsify-wddm-remap-no-comm-takes-lock` (1 failed)
- `--falsify-wddm-remap-poll-telemetry-gating` (3 failed)
- `--falsify-wddm-remap-skip-active-ar` (20 failed)
- `--falsify-wddm-remap-stale-map-switch` (2 failed)
- `--falsify-wddm-remap-timeout-no-force` (3 failed)

### Windows ROCm 3-Arch Compile Parity, Headers & Patch Hygiene

- `check-system-headers.py --diff-from HEAD~1 -v`: `RC=0` (`5` files, `1,942` lines judged, `0` violations).
- Patch hygiene: `115,659` B, SHA-256 `477EFBB3B27F2F192D08A03F7DEB6F8FA0D9BEF4996F0FEFB28720E75670CA78`, pure ASCII, LF only, no BOM, starts with `diff --git`, no `From ` mail header; inner source apply check `git -c core.autocrlf=false apply --check --whitespace=error` `RC=0` on clean `v20-2836c22f3-r735` (outer repo diff passes with `-blank-at-eol` due to standard single-space blank context lines inside unified `.patch` files).
- Windows ROCm 3-arch compile (`6/6 RC=0`, `+0` new warnings, `new_uniq=0`):

| Arch | `ggml-cuda.cu` (base -> final) | `moe-expert-cache.cu` (base -> final) |
|---|---|---|
| `gfx1100` | `56 -> 56` (`+0`) | `16 -> 16` (`+0`) |
| `gfx1151` | `56 -> 56` (`+0`) | `16 -> 16` (`+0`) |
| `gfx1201` | `56 -> 56` (`+0`) | `16 -> 16` (`+0`) |

- Built final `ggml-hip.dll`: `696,752,128` B, SHA-256 `29E910080CC7522E108BF304C55B823731B43AEE2310337288460AFCDCFB1A53` (all 7 other core binaries byte-identical to baseline, 0 unresolved DLL dependencies).

## Silicon Verification on Dual-R9700 Host (`gfx1201`, Windows 11)

All runs used `ignore_eos=true`, `cache_prompt=false`, `temperature=0.0`, `seed=42`, `n_predict=256`, `1w+2r`, `ROCBLAS_USE_HIPBLASLT=0`, and `MOE_CPU_MISS_POOL=0`, driven via the `rdna-boosts-launcher` headless CLI. `DEF` runs passed none of the three new environment variables and self-reported `(event_kick=1, async_1tok=0, epoch_skip=1)` with `async_1tok_bypass=0`.

### Main Verification Matrix (`12` Runs; Toolhelp32 `29E91008...`, `process_count==1`, `remaining==0`, `36/36` Token-Sequence SHA Verified)

| Scene & Run Pattern | Config (`E/A/K`) | TG mean (t/s) | TG SD | Delta vs `B0` | `ge1ms` mean | `comm_flush` mean | `pfcf` | `tokens_sha256[:12]` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `M1c_layer` (4-run 2-arm ABBA) | `B0` (`0/0/0`) | `33.573` | `1.416` | baseline | `3,032.0` | - | `0` | `44FB6F05F796` |
| `M1c_layer` (4-run 2-arm ABBA) | **`DEF` (`1/0/1`)** | **`38.071`** | **`0.768`** | **`+13.40%`** | **`2,804.5` (`-7.50%`)** | - | **`0`** | `44FB6F05F796` |
| `M1b_1x_IQ3S` (2-run `B0->DEF` pair) | `B0` (`0/0/0`) | `23.889` | `0.045` | baseline | `2,361.0` | - | `0` | `9ABCF0E57DC2` |
| `M1b_1x_IQ3S` (2-run `B0->DEF` pair) | **`DEF` (`1/0/1`)** | **`25.083`** | `0.092` | **`+5.00%`** | **`2,291.0` (`-2.96%`)** | - | **`0`** | `9ABCF0E57DC2` |
| `M1c_tensor` (6-run 3-arm mirrored) | `B0` (`0/0/0`) | `30.169` | `1.228` | baseline | `2,041.0` | `104,932.5` | `0` | `26C1615C3386` |
| `M1c_tensor` (6-run 3-arm mirrored) | `B1` (`0/0/1`) | `30.311` | `2.022` | `+0.47%` | `1,707.5` (`-16.34%`) | `104,923.0` | `0` | `26C1615C3386` |
| `M1c_tensor` (6-run 3-arm mirrored) | **`DEF` (`1/0/1`)** | **`30.375`** | **`0.733`** | **`+0.68%`** | **`1,685.5` (`-17.42%`)** | **`2,366.5` (`-97.74%`)** | `1,685.5` | `26C1615C3386` |

### `M1c_tensor` Follow-up 4-Run 2-Arm ABBA Confirmation

Because the initial 2-run `DEF` sample on `M1c_tensor` landed at `30.375` t/s despite the `-17.42%` `ge1ms` reduction and `-97.74%` `comm_flush` reduction, a follow-up 4-run 2-arm ABBA comparison paired the final pre-flush single-kick build (`29E91008...`) against a distinct prior intermediate build (which still recorded `hipEventRecord` inside the polling loop):

| Variant | TG mean (t/s) | TG median (t/s) | TG SD | `ge1ms` mean | `comm_flush` mean | `event_kicks` |
|---|---:|---:|---:|---:|---:|---:|
| Prior intermediate build (`1/0/1`) | `30.668` | `30.948` | `1.788` | `1,811.0` | `2,492.0` | `77,179 / 76,779` |
| **Final build (`1/0/1`)** | **`31.933`** | **`32.118`** | **`1.530`** | **`1,753.5`** | **`2,434.5`** | **`75,168 / 75,168`** |

- The final build won **2/2** paired rounds (`32.118 vs 30.388`, `31.748 vs 30.948`), `+1.265 t/s (+4.12%)` mean and `+1.170 t/s (+3.78%)` median, showing no regression across these 2/2 paired follow-up rounds from moving `devremap_event_kick` before `comm_flush` and removing duplicate polling-loop event records.
- Descriptive cross-batch pool across all `M1c_tensor` final-build `DEF` repetitions (`n=8` reps: 4 main + 4 follow-up): **`31.154 t/s`** (median `30.772`, SD `1.388`, range `29.746-33.377`), **`+0.985 t/s (+3.27%)`** vs main `B0` (`30.169`).
- Evidence scope for the 4 follow-up runs: archived server logs verify `3 x 256-token` completions per run plus WDDM/comm telemetry and `0` post-batch residual processes, while per-run token SHA and Toolhelp32 module SHA fields were recorded only for the 12 main runs.

### Parity & Exact Telemetry Identities

- **Token-sequence parity (12 main runs)**: The harness hashes comma-joined generated integer token IDs (`256` tokens per request; raw logits were not archived). Within each scene, all main runs produced 100% identical `tokens_sha256` across warmup and measured reps (`18/18` on `M1c_tensor`, `12/12` on `M1c_layer`, `6/6` on `M1b_1x_IQ3S`; `36/36` total).
- **Sub-mirror (12 main runs)**: `declined=0`, `fallbacks=0`, `timeouts=0`, `async_1tok_bypass=0`, `stream_flush_merged=0` in every run (`served/offer = 221,472/221,472` on `M1c_tensor`, `110,736/110,736` on `M1c_layer` and `M1b_1x_IQ3S`).
- **`comm_flush` identities**: on `M1c_tensor` `DEF`, `comm_flush_sync - poll_force_comm_flushes == 672` and `poll_ge1ms_waits == poll_force_comm_flushes` hold exactly (`1,693`/`1,678` on main runs; `1,981`/`1,526` on follow-up runs). On `M1c_layer` and `M1b_1x_IQ3S`, `poll_force_comm_flushes` is honestly `0`.
- **Skipped clean flushes**: `104,243` and `104,244` on the two main `M1c_tensor` `DEF` runs (`104,239` and `104,240` on the two follow-up final-build runs).
