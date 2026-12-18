# wip/prompt-cache-disk-hardening-r557

Hardening add-on built directly on top of upstream's delivered `server_prompt_cache_disk` (`571cefad8`, llama.cpp #32303), superseding the separate `LPC2` / `--cache-disk-path` cache in PR #525 (`wip/prompt-cache-l2-r526`). Retargeted onto `v20-c4b6890f8-r557` from `wip/prompt-cache-disk-hardening-r555` with the r555-r557 delta env-var audit and fresh Windows 2x R9700 GPU gate validation.

Keeps upstream's CLI (`-cdisk`/`--cache-disk DIR`, `--cache-disk-max-size`, `--cache-disk-min-tokens`), file naming, lock/shared-directory behaviour, Prometheus metrics, and unit tests intact. Adds no new CLI flags and no new opt-in environment variables; all hardening is default-on.

## Base and Target Fold Blocks

- **Base release**: `v20-c4b6890f8-r557`
  - Upstream `llama.cpp` base: `c4b6890f8`
  - Fork tip: `1ce209c0e`
  - Delivery tree: `104b15260eec61035db9a9e8a329195457e3ed7d`
  - `rdna-pr-repo` `origin/main`: `b8297497ec497fd337cfafff7717015cf36c200b`
- **Target fold blocks**:
  - **Block `0012`** (`0001-llama-extend-state_seq_compat_id-with-context-indexe.patch`): `src/llama-context.cpp` (note: resolved KV rotation `n_rot_k`/`n_rot_v` is already written unconditionally by `llama_kv_cache::state_write_data()` at `src/llama-kv-cache.cpp:2625-2626` during `io.layout_only()`).
  - **Block `0016`** (`0002-server-harden-disk-prompt-cache-compat-ID-checksum-c.patch`): `tools/server/server-slot-sched.cpp`, `tools/server/server-context.cpp`, `tests/test-server-component.cpp`
- **Companion repo files**:
  - `scripts/gate-cache-disk.sh` (rewritten onto upstream `--cache-disk` CLI)
  - `ENVIRONMENT.md` (short note under sec. 15; zero new env vars)

## Patches

| File | Target Block | Size | SHA-256 |
|---|---|---|---|
| `0001-llama-extend-state_seq_compat_id-with-context-indexe.patch` | `0012` | 2,767 B | `c32f52f98812508ed01891e854406742f6d21ce39b44d2fd0f63430a975bf806` |
| `0002-server-harden-disk-prompt-cache-compat-ID-checksum-c.patch` | `0016` | 31,703 B | `5b69983ef42b70d768f318700936a9e542245798d08efb6d29b0913de4652c63` |

## What Changed

1. **`llama_state_seq_compat_id()` (`0001`, block `0012`)**:
   - `src/llama-context.cpp` (`llama_state_seq_compat_id`): extends the existing path (no parallel `state_layout_hash()`) with `rope_scaling_type`, resolved `flash_attn`, `kv_unified`, `offload_kqv`, `op_offload`, `n_batch`, `n_ubatch`, resolved `n_threads`, `n_threads_batch`, `rs_replay`, `prefill_lanes`, KV window/pool/MTP/fusion flags (`fused_*`), and per-layer `get_rope_params_indexer()` when `indexer_head_size > 0`. Preserves `-c` hits on non-scaled models while remaining sensitive to resolved YaRN/Linear/LongRoPE scaling. Resolved KV rotation (`n_rot_k`/`n_rot_v`, covering `LLAMA_ATTN_ROT_DISABLE` and `llama_model_set_attn_rot()`) is already hashed via `llama_kv_cache::state_write_data()` (`src/llama-kv-cache.cpp:2625-2626`).
2. **Compat-ID topology + audited env switches (`0002`, block `0016`)**:
   - `tools/server/server-slot-sched.cpp` (`server_prompt_cache_disk_compat`): preserves the 16-hex-char return contract while adding `split_mode`, `tensor_split`, `n_gpu_layers`, `n_cpu_moe`, `main_gpu`, device names/descriptions, `-ot` (`tensor_buft_overrides`), `--override-kv` (`kv_overrides`), `n_batch`/`n_ubatch`, `wmma_verify`, `two_lane_prefill`, `kv_region_pool`, `kv_resident_cells`, draft geometry (when `id_dft` is present), and **209** audited unique live numerics/kernel-selection/layout runtime env vars from r557 `ENVIRONMENT.md` + `DIAGNOSTIC.md` + source.
   - **Delta audit progression**: 203 (r551) -> 207 (r555: added r553 PR #554 `GGML_CUDA_PP_ATTN`, `GGML_CUDA_PP_ATTN_MIN_Q`, `GGML_CUDA_PREFILL_CHUNK`, `GGML_CUDA_GDN_HILO`) -> **209** (GPU round + Review 6: added `LLAMA_QSA_KEYS_ONLY` and `LLAMA_QSA_DENSE_DECODE_STREAM`; excluded verified bit-identical knobs including `GGML_CUDA_QSA_INDEXER_CACHE`, `LLAMA_QSA_PLE_HOSTGATHER`, `LLAMA_HC_MIX_PLANAR`, and excluded `LLAMA_ATTN_ROT_DISABLE` plus `LLAMA_FUSED_HC_MIX`/`COMBINE`/`DSV4_HC_PRE`/`POST` because they are already covered by resolved `n_rot_k`/`n_rot_v` and `cparams.fused_*`) -> **209** (r555 -> r557: 0 env vars added, 0 removed; r556/r557 touched only `ggml/src/ggml-cuda/mmb.cu` and `tests/test-backend-ops.cpp`, and all 15 MMB env vars referenced in r556/r557 docs are already in `compat_env_vars[]`).
3. **Payload integrity checksum + >2 GiB chunked I/O (`0002`, block `0016`)**:
   - `tools/server/server-slot-sched.cpp`: bumps `server_cache_disk_header::version` from `2` to `3` and appends `uint64_t payload_hash` (streaming `XXH3-64` via vendored `hash/xxhash/xxhash.h`, already compiled in `vendor::hash`) at the **end** of the header (56 -> 64 bytes), preserving upstream test offsets. Covers `main`, `drft`, and all serialized checkpoint headers + bytes; on mismatch throws `std::runtime_error("payload checksum mismatch")` into upstream's catch path (warn, remove corrupted file, recompute cleanly).
   - `read_bytes()` / `write_bytes()` loop in <=64 MiB chunks for states exceeding 2 GiB on Windows/macOS.
4. **Sleep L1 RAM release (`0002`, block `0016`)**:
   - `tools/server/server-context.cpp` (`server_context_impl::destroy`): calls `prompt_cache.reset()` immediately after `flush_prompt_cache()` when `prompt_cache && prompt_cache->disk`. Behaviour without `--cache-disk` is unchanged.
5. **Unit tests & delivery gate**:
   - `tests/test-server-component.cpp`: extends `test_server_prompt_cache_disk` with compat-ID sensitivity checks (topology, `-ot`, `--override-kv`, batch/ubatch, draft geometry, and 24 key env probes) plus 1-bit flip rejection/removal tests for `main`, `drft`, checkpoint payload, header checksum, and legacy v2 header rejection.
   - `scripts/gate-cache-disk.sh`: rewritten onto upstream's `--cache-disk DIR`, `--cache-disk-max-size`, `--cache-disk-min-tokens` CLI, with graceful Windows `CTRL_BREAK_EVENT` shutdown (so `flush_prompt_cache()` runs on Windows as well as Linux `SIGTERM`), `gate-cache-ram.sh` census preservation, non-vacuous Prometheus `/metrics` checks (`loads_total >= 1`, `load_bytes_total > 0`, `files >= 1`, `evictions_total >= 1`), strict sleep/wake RSS release check, compat-rejection arms (`-ctk/-ctv`, `-ub`, `GGML_CUDA_DISABLE_FUSION=1`, `LLAMA_QSA_OFF=1`, `GGML_QSA_DERIVED_VIS=0`, `GGML_CUDA_MOE_KQ_F16_GLU=0`, `GGML_CUDA_PP_ATTN=0`, `GGML_CUDA_GDN_HILO=1`, optional `LLAMA_QSA_KEYS_ONLY`), 1-bit payload corruption recovery, multi-prompt shared-prefix reuse (issue #538), and quota eviction.

## Verification

### Test Platform

- **Host OS**: Windows 11 (`Windows-10-10.0.26300-SP0`, MSYS2/Git Bash `MINGW64_NT-10.0-26300`, Python 3.11.9). No Linux host exists in this environment.
- **GPUs**: 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB VRAM each).
- **Toolchain & ROCm runtime**: TheRock ROCm `10.0.0` (`amdhip64_7.dll`, `rocm_sdk_core-10.0.0`, `rocm_sdk_device_gfx1201-10.0.0`), AMD Clang `23.0.0git` (`x86_64-pc-windows-msvc`), Ninja.
- **HIP build (`r557`, commit `14a812907`)**: Clean `r557` (`104b1526`) + patches `0001` + `0002` with zero Win32 build workarounds (`-DGGML_HIP=ON -DGGML_BACKEND_DL=ON -DGPU_TARGETS=gfx1201 -DAMDGPU_TARGETS=gfx1201 -DLLAMA_BUILD_WEBUI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_TESTS=ON`), building `ggml-hip.dll`, `ggml-cpu.dll`, `llama-server.exe`, `llama-completion.exe`, `llama-perplexity.exe`, and `llama-cli.exe` (`HIP_BUILD_RC=0`). (`test-server-component` is gated by `if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)` in `tests/CMakeLists.txt:191` when `GGML_BACKEND_DL=ON`, and is verified on the CPU static build of the exact same `r557` commit `14a812907`.)
- **Models**: `Qwen3.8-27B-Q4_K_M.gguf` (`qwen35`, 16.8 GB, 1x R9700 -- smallest LLM GGUF available across `F:/Qwen-Next` and `E:/LMS_models`) and `Qwen4-35B-A3B-Q4_K_M` (`qwen4exp`, 32.9 GB 3-part split, 2x R9700).

### Gate & Check Matrix

| Check / Gate | Base / Platform | Result | Measured Details / Reason |
|---|---|---|---|
| Patch hygiene + `git apply --check --whitespace=error` on r557 (`104b1526`) | r557 / Windows | **PASS** | Pure LF, pure ASCII, zero BOM; applies cleanly and reproduces exact worktree tree `3d7b4fd8` |
| `scripts/check-system-headers.py --diff-from HEAD~2` | r557 / Windows | **PASS** | 4 files, 661 lines judged, 0 findings |
| `scripts/check-windows-portability.sh --diff-from HEAD~2` | r557 / Windows | **PASS** | 4 files scanned, 0 findings |
| `bash -n scripts/gate-cache-disk.sh` | r557 / Windows | **PASS** | Clean syntax |
| `llama-gen-docs.exe` semantic drift check | r557 / Windows | **PASS** | 0 semantic diff lines (`git diff -w` empty) |
| `test-server-component.exe` (CPU static build, `14a812907`) | r557 / Windows | **PASS** | 76/76 tests, 539/539 assertions, 0 failures (158 in `server_prompt_cache_disk`) |
| `scripts/gate-cache-disk.sh` (`Qwen3.8-27B` 1x + `Qwen4-35B-A3B` 2x) | r557 / Windows 2x R9700 | **PASS (15/15 arms)** | `ALL_GATE_CACHE_DISK_PASS` (`RC=0`); see `r557` arm breakdown below |
| `scripts/gate-prefill-logits.sh --record` (`Qwen3.8-27B`, `kld-corpus-35b-in-domain.txt`, `-c 512`, 8 chunks, `-ub 512`) | r557 / Windows 2x R9700 | **PASS** | `RC=0`; `PPL=2.6969`, `mean KLD = -0.000000` (limit 0.005), `same top p = 100.000%` (floor 98.0%), logit hash `25905c77...` identical to r555 |
| `scripts/gate-ckpt-reuse.sh` (`Qwen3.8-27B`, 1x, `-c 16384`) | r557 / Windows 2x R9700 | **PASS** | `RC=0`; `keep`: 3/3 kept, 5 vs 8 checkpoints created; A1-A4 exact text match (`==`), A2/A3/A4 saved `26.3 / 33.6 / 27.0 ms` |
| `scripts/gate-cache-ram.sh` (`Qwen3.8-27B`, 1x, `-c 16384`, `CYCLES=4`) | r555 / Windows 2x R9700 | **PASS (via temp Windows wrapper; unmodified Linux script FAIL on `%p`/cap)** | Committed script untouched; r556/r557 touched only `mmb.cu` (no server/cache changes). Unmodified script fails on Windows UCRT `%p` (no `0x`) and 4B hardcoded `--cache-ram 1024` < 27B 15.7k-token state (1434.0 MiB). Temp wrapper adapting only `%p` regex and 27B caps (`4096`/`2048`/`4096`) passed all 3 arms (`RC=0`): `limit` worst `2400.0/4096 MiB` (32 states, 3 restores), `evict` worst `1933.7/2048 MiB` (56 states, 7 restores, 6 evictions), `reuseoff` worst `1759.5/4096 MiB` (0 spares, 1 restore). |
| `scripts/gate-park-idle-slots.sh` (`Qwen3.8-27B` 1x; `Qwen4-35B-A3B` 2x) | r555 / Windows 2x R9700 | **FAIL (`conc: E != E1`, pre-existing upstream A/B confirmed)** | A/B/C/D PASS (`park == lazyoff`, 96 tokens each) with non-vacuity (`parkoff != lazyoff` on B for 27B; B/C/D for 35B). Clean r555 (`1196b8a56`) vs patched #525 A/B produced byte-identical `steps.json` and identical `conc: E != E1` failures (`Qwen3.8-27B`: `len=(467,451)`, `first_diff=329`; `Qwen4-35B-A3B`: `len=(412,414)`, `first_diff=198`). |
| `scripts/gate-kv-admit.sh` (`Qwen3.8-27B`, 1x, `-c 8192`, `-np 4`) | r555 / Windows 2x R9700 | **not run to completion (Linux-only harness)** | Unmodified script unconditionally opens `/proc/%d/stat` in `Server.ticks()` (line 190, `spin` arm) and relies on POSIX `SIGTERM` graceful exit (`shut` arm). First 5 arms (`fit`, `fit0`, `lone`, `over`, `over0`) completed cleanly. |
| `tools/server/tests/unit/test_cache_disk.py` | Windows | **not run (blocked: pip SSL error & offline HF)** | `python -m pip install pytest prometheus-client wget` failed with `SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING]')` against `files.pythonhosted.org` (`PIP_RC=1`); no local `pytest` wheel or cached TinyLlama model exists, and HuggingFace downloads fail/timeout. |
| Linux ROCm 10.2 delivery gates & `gfx1100`/`gfx1151` validation | Linux | **not run (no Linux host)** | Left to the maintainer on Linux ROCm 10.2. |

### `scripts/gate-cache-disk.sh` Arm Breakdown on `r557` (Windows 2x R9700, 15/15 PASS)

- `arm1_default_off`: PASS (`foots=6 entries=7 max_state=498.3MiB disk_scan=False eq=True`)
- `arm2_disk_restart`: PASS (`files=3 compat=ac5617de0f0b369c scan=('3', '0', '1146.609') cold_pn=1467 warm_pn=4 loads=1.0 eq=True`; graceful Windows `CTRL_BREAK_EVENT` shutdown flush)
- `arm3_sleep_wake_rss`: PASS (`slept=True rss_awake=1833.8MiB rss_sleep=1142.0MiB wake_pn=4 eq=True`; 691.8 MiB RSS released during sleep, warm disk restore on wake)
- `arm4_compat_ctkv_f16`: PASS (`scan=('0', '3', '1146.609') new_compat=['54eb657fb0dfcdf8'] disk_load=False`)
- `arm4_compat_ub_256`: PASS (`scan=('0', '3', '1146.609') new_compat=['04f4021082008c98'] disk_load=False`)
- `arm4_compat_env_disable_fusion`: PASS (`scan=('0', '3', '1146.609') new_compat=['d6bfda3a1cf4a867'] disk_load=False`)
- `arm4_compat_env_qsa_off`: PASS (`scan=('0', '3', '1146.609') new_compat=['da67a5832cc29ed4'] disk_load=False`)
- `arm4_compat_env_qsa_derived_vis`: PASS (`scan=('0', '3', '1146.609') new_compat=['3305e77413576c33'] disk_load=False`)
- `arm4_compat_env_moe_kq_f16_glu`: PASS (`scan=('0', '3', '1146.609') new_compat=['399b5e0e99f0ba29'] disk_load=False`)
- `arm4_compat_env_pp_attn`: PASS (`scan=('0', '3', '1146.609') new_compat=['9e7536b58ce2c97b'] disk_load=False`)
- `arm4_compat_env_gdn_hilo`: PASS (`scan=('0', '3', '1146.609') new_compat=['30f109807e28f571'] disk_load=False`)
- `arm4_qsa_keys_only` (`Qwen4-35B-A3B-Q4_K_M`, 2x R9700): PASS (`compat1=['2b690a804557849d'] compat2=['46031db7cad3c4f7'] scan=('0', '1', '206.657')`)
- `arm5_corrupt_payload`: PASS (`mismatch=True removed=True eq=True`)
- `arm6_shared_prefix_538`: PASS (`eq=(True,True,True) ref_pn=(1468,1466) warm_pn=(514,512)`)
- `arm7_quota_eviction`: PASS (`tight=698MiB after=497.9MiB evictions=1.0 tmps=0`)
