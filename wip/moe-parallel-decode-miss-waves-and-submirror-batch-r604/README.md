# moe-parallel-decode-miss-waves-and-submirror-batch-r604

Two standalone, bisectable commits on top of `v20-6a72ead81-r604` + `#614` (zero dependency on `#613`, `#615`, or `#616`; co-applies cleanly with `#613`).

- **Upstream release**: `v20-6a72ead81-r604` (`origin/main` `648f270d0e107c4dafa9172ecffd30f173942fba`, base `6a72ead81`, `base_tree` `ad1374cb99ebff22069537737abc469c39f47fc1`, release `tree` `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **`rdna-boosts-all.patch` SHA-256**: `117b9badcd89bbada992f7e245b17838e164ff209acf8b4b4a5060402f64f658`.
- **Branch / Campaign**: `wip/moe-parallel-decode-miss-waves-and-submirror-batch-r604`.
- **Live PR**: `#617`.
- **Minimal prerequisites**: `#614` (`moe-tensor-split-cold-handoff-and-l2-sink-r604`) only. Verified `git apply --check --whitespace=error` PASS on both `r604 + #614` and `r604 + #613 + #614`.

## 7-PR Series Map (`#611` - `#617`)

| PR | Focus | Prereqs |
|---|---|---|
| `#611` | H1 telemetry denominator, heatmap hygiene, MTP tail-skip | none |
| `#612` | MoE host-lane safety guards + opt-in identity no-split | none |
| `#613` | Split-aware coalesced prefill spans + meta zero-copy L1 staging | none |
| `#614` | Split decode cold-miss peer handoff + shared L2 eviction sink | none |
| `#615` | Overflow-only L2 sizing, `qd=8` parallel startup, direct L2 fill | `#613` + `#614` |
| `#616` | Two-tier span ring (`16L+64c`) + cross-device peer reuse | `#613` + `#614` |
| **`#617` (this PR)** | Parallel `qd=12` decode-miss waves + sub-mirror batch repair | `#614` (co-applies with `#613`) |

> **Platform validation note**: Validated on Windows 11 + 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, AMD PRO driver `32.0.31036.5004`, 64 GiB RAM, fast NVMe `F:`); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` delivery gates have not been run yet (no native Linux host) -- ready for maintainer Linux validation and adaptation.

## Commit Manifest

| # | Patch file | `+ins / -del` | Bytes | SHA-256 | Target fold block(s) | Switch / default |
|---|---|---:|---:|---|---|---|
| `0001` | `0001-ggml-cuda-parallel-decode-miss-nvme-wave-engine.patch` | `+1,720 / -88` | 99,477 | `9ba768bd2a6814f4b8717efa9f5e36c1885ed019eab7d55337fb1ac09b71b604` | `0008` | `MOE_DECODE_MISS_PARALLEL=1` (default ON; `=0` serial); `MOE_DECODE_MISS_QD` default `12`; uses existing `MOE_EXPERT_CACHE_DEDUP` (default `0`) |
| `0002` | `0002-ggml-cuda-submirror-inline-batch-repair.patch` | `+250 / -85` | 20,512 | `1884cb9799ca335e6a71777f92118ee9f11f1e1a6a3e72508ea4136d71c77d25` | `0008` | Follows `MOE_DECODE_MISS_PARALLEL=1`; `MOE_DEVREMAP_MISS_BIT` / `MOE_DEVREMAP_MAX_JOBS` |

Net diff in 1 file (`ggml/src/ggml-cuda/moe-expert-cache.cu`): `+1,970 / -173`.

## 0001 -- Parallel `qd=12` decode-miss NVMe wave engine and eager `moe_cache_update_host`

- **Why / stock bottleneck**: Decode misses were served serially, one expert at a time, on a fast NVMe device with queue depth available. Stock also kept the host update path serial, and could not safely overlap reads across waves when graph capture or transport switches were in play.
- **Mechanism**: Adds `decode_miss_parallel_enabled()`, `decode_miss_qd()` (default `12`, override `MOE_DECODE_MISS_QD`), `decode_pool_try_reserve_slot_locked()`, `split_cold_wave_at_cap_locked()`, `decode_split_cold_try_reserve_idle_locked()`, `decode_split_cold_sync_oldest_unlocked()`, `decode_prefetch_release_entry_locked()`, `decode_prefetch_release_unconsumed_bounces_locked()`, `decode_prefetch_release_all_locked()`, `decode_table_miss_eligible_locked()`, `decode_bounce_try_reserve_locked()`, `decode_run_access_waves()` (with `decode_io_wave_guard_t` RAII), `pool_transport_flush_pending_locked()`, and an eager `moe_cache_update_host()` rewrite. Uses `slot_state==4` reservations/direct L2 fills, `pf_job_t::msrc`, per-wave telemetry (`g_par_dec_waves`, `g_par_dec_experts`, `g_par_dec_bytes`, `g_par_dec_us`), and resets those counters in `moe_cache_forget_all()`. It reuses `r604`'s `MOE_EXPERT_CACHE_DEDUP` directly (`moe_cache_dedup_ptr()`) with no new dedup variable.
- **Invariants / safety**: `g_mutex` is released around every wave's NVMe submit/wait (`lock.unlock()` -> `pf_read_submit` + `pf_read_wait` -> `lock.lock()`); `decode_io_wave_guard_t` keeps teardown and transport switches from running while a wave is in flight; table identity/generation is re-validated after every relock. An explicit capture guard `!moe_stream_is_capturing(stream)` falls back to the serial stream-ordered path while capturing. `slot_state==4` reservations exclude those slots from free/victim pools until publish or RAII release. `moe_cache_forget_all()` waits on `g_decode_io_inflight == 0` with `cv.wait` under `std::unique_lock`, bumps `g_tables_gen++` and notifies before its early return. `MOE_DECODE_MISS_PARALLEL=0` takes the zero-overhead serial fast path; single-miss (`<= 1`) also stays serial.
- **Env switches**: `MOE_DECODE_MISS_PARALLEL` (default `1`, `0` serial), `MOE_DECODE_MISS_QD` (default `12`), existing `MOE_EXPERT_CACHE_DEDUP` (default `0`), `MOE_EXPERT_FILL_QD`, `MOE_HOST_POOL_FILL_FAULT`, `MOE_HOST_POOL_H2D` (diagnostics), `MOE_EXPERT_CACHE_MAX_TOK` (telemetry cap).

## 0002 -- Sub-mirror inline batch repair via the decode wave engine

- **Why / stock bottleneck**: Sub-mirror miss repair rebuilt one table at a time. When several routed tables missed across a layer, the repair path serialized their disk reads instead of batching them through the new decode wave engine.
- **Mechanism**: Adds `devremap_submirror_repair_batch()` (up to `MOE_DEVREMAP_MAX_JOBS` tables), `devremap_submirror_miss_repair_locked()` wrapper, and a `moe_cache_remap_dev()` batch path. On `MOE_DEVREMAP_MISS_BIT` (without `BAD_BIT`), it snapshots `lag_snap[]`, `acc_snap[]`, and `decode_access_target_t targets[]` for all jobs, prefetches `>= 2` unique disk-backed misses in parallel waves at `qd <= 12` with `g_mutex` released, resets per-table `remap_n_used` on missed entries, and overwrites `u.remap_dev`. Respects the capture guard and `#614`'s 1-arg want-mask contract.
- **Invariants / safety**: Batch size is bounded by `MOE_DEVREMAP_MAX_JOBS`; all tables are snapshotted before the waves; the capture guard falls back to the stream-ordered serial path; failed tables fall back to per-table repair; per-table `remap_n_used` is reset on a miss; `MOE_DEVREMAP_MISS_BIT` semantics are unchanged; dedup follows existing `MOE_EXPERT_CACHE_DEDUP`.
- **Env switches**: follows `MOE_DECODE_MISS_PARALLEL` and `MOE_DECODE_MISS_QD`; existing `GGML_MOE_DEVREMAP_SUBMIRROR`, `MOE_DEVREMAP_MAX_JOBS`, `MOE_DEVREMAP_MISS_BIT`.

### Env Switches

| Env var | Default | Kill switch / legacy | Behavior |
|---|---|---|---|
| `MOE_DECODE_MISS_PARALLEL` | `1` (ON) | `0` = serial fast path | Parallel decode-miss NVMe wave engine |
| `MOE_DECODE_MISS_QD` | `12` | lower qd | Wave queue depth (locked default `12`) |
| `MOE_EXPERT_CACHE_DEDUP` | `0` | `1` enables | Existing `r604` dedup switch reused without a new variable |
| `MOE_DEVREMAP_MAX_JOBS` | existing | lower bound | Batch-repair job cap |
| `MOE_DEVREMAP_MISS_BIT` | existing | -- | Sub-mirror miss bit handled by the batch path |
| `GGML_MOE_DEVREMAP_SUBMIRROR` | existing | -- | Existing sub-mirror enable/disable switch |
| `MOE_HOST_POOL_FILL_FAULT` / `MOE_HOST_POOL_H2D` | unset | diagnostics | Existing fill-fault and host-pool H2D checks |

## Cross-PR Sequencing & Compatibility

- **`#617` <-> `#611`**: If stacked after `#611` (H1), exactly **1 hunk** in `0001`'s `moe_cache_update_host` needs a one-line refresh to call `set_taken_cpy_locked(t_post, weight_cpy); decode_tok_note_locked(t_post, n_tok);`. Solo on `#614` and `#613 + #614` applies with zero conflicts.
- **`#617` vs `#613`, `#615`, `#616`**: Zero dependency on `#613`; co-applies cleanly with `#613`; independent of `#615` and `#616`. No shared hunks with `#612`.

## Verification & Silicon Evidence

- **Apply**: `git apply --check --whitespace=error` PASS on `r604 + #614` and on `r604 + #613 + #614` (tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **Syntax / build**: ROCm LLVM `clang++ --cuda-host-only -fsyntax-only`: 0 errors, 7 baseline warnings (`+0` new); full-stack Release HIP build `BUILD_FULLSTACK_RC=0` (0 errors, 7 baseline warnings); 3-arch gate `gfx1100`/`gfx1151`/`gfx1201` 0 errors.
- **Unit gates (ROCm0)**: `test-arg-parser` PASS; `test-llama-archs -a qwen4exp` 4/4 PASS; `MUL_MAT_ID` 1793/1793 PASS; `MOE_EXPERT_CACHE_SELFTEST=1 ADD` 180/180 PASS.

### `DEDUP=0` vs `DEDUP=1` A/B (`Windows 11`, 2x R9700; `r604` default is `MOE_EXPERT_CACHE_DEDUP=0`; 1 warm-up + 2 reps, `n_predict=128`, greedy `temp=0, seed=42`)

| Workload | Batch 1 TG (t/s) | Full `DEDUP=0` TG | Full `DEDUP=1` TG | `DEDUP=1` vs `0` | Parity / `parDec` (`qd=12`) |
|---|---:|---:|---:|---:|---|
| `1x IQ3_S -ub 6144 No-MTP` | `27.70` | **`31.54` (`+13.9%`)** | -- | -- | 2/2 exact; `4,867w, 4,278.1 MiB/s` |
| `1x IQ3_S -ub 6144 MTP` | `30.02` | `36.67` (`+22.2%`) | **`37.58` (`+25.2%`)** | `+2.5%` | 2/2 exact; `4,511.6 / 4,619.4 MiB/s` |
| `2x Q4_K_M -sm layer -ub 6144 MTP` | `42.50` | **`48.20` (pk `61.57`, `+13.4%`)** | `46.53` (pk `52.56`) | `-3.5%` | rep1 exact; `3,989.7 / 3,930.6 MiB/s` |
| `2x Q4_K_M -sm tensor -ub 2048 MTP` | `32.60` | `33.61` | **`34.62`** | `+3.0%` | 2/2 exact; `2,635.3 / 2,619.7 MiB/s` |
| `2x Q4_K_M -sm tensor -ub 6144 MTP` | `31.20` | **`33.70` (pk `45.00`)** | `33.60` (pk `44.58`) | `-0.3%` | rep1 exact; `3,799.6 / 3,704.1 MiB/s` |

| Telemetry arm | `DEDUP` | `ring` / `fallbacks` | `peer_span_hits` / saved | `parDec` (`qd=12`) | Submirror hit / fb / sync_free | `H1` MiB/token |
|---|---:|---|---|---|---|---:|
| `1x IQ3_S -ub 6144 No-MTP` | `0` | `ring=80 / fb=0` (`527.2 ms`) | -- (1 GPU) | `4,867w, 24,442e, 4,278.1 MiB/s` | `76.81%, fb=0, 100%` | `103.19` |
| `1x IQ3_S -ub 6144 MTP` | `0` | `ring=80 / fb=0` (`496.1 ms`) | -- (1 GPU) | `4,293w, 28,889e, 4,511.6 MiB/s` | `47.04%, fb=0, 100%` | `143.09` |
| `1x IQ3_S -ub 6144 MTP` | `1` | `ring=80 / fb=0` (`371.8 ms`) | -- (1 GPU) | `4,100w, 28,381e, 4,619.4 MiB/s` | `47.89%, fb=0, 100%` | `137.52` |
| `2x Q4_K_M -sm layer -ub 6144 MTP` | `0` | `ring=66 / fb=0` | -- (layer) | `1,311w, 5,150e, 3,989.7 MiB/s` | `74.05%, fb=0, 100%` | `30.17` |
| `2x Q4_K_M -sm tensor -ub 2048 No-MTP` | `0` | `ring=104 / fb=0` | `42,189 / 64,659.0 MiB` | `1,332w, 4,270e, 4,608.2 MiB/s` | `96.36%, fb=0, 100%` | `18.64` |
| `2x Q4_K_M -sm tensor -ub 2048 MTP` | `0` | **`ring=0 / fb=26,930`** | -- | `1,394w, 4,957e, 2,635.3 MiB/s` | `82.17%, fb=0, 100%` | `24.70` |
| `2x Q4_K_M -sm tensor -ub 6144 MTP` | `0` | `ring=97 / fb=0` (`387.4 ms`) | `25,335 / 37,471.2 MiB` | `2,433w, 8,902e, 3,799.6 MiB/s` | `78.12%, fb=0, 100%` | `33.25` |
| `2x Q4_K_M -sm tensor -ub 6144 MTP` | `1` | `ring=98 / fb=0` (`270.0 ms`) | `25,569 / 38,130.1 MiB` | `2,153w, 7,699e, 3,704.1 MiB/s` | `79.89%, fb=0, 100%` | `28.69` |

- **Greedy SHA-256**: 1x `IQ3_S` `487119872bd027ec`, `12429cf51c5b672e`; 2x `Q4_K_M -sm layer` `DEDUP=0` `3dd00a2e55c1e6fd`, `5842f60d9bcbd51e` / `DEDUP=1` `2193191e6272bb7b`, `5842f60d9bcbd51e`; 2x `Q4_K_M -sm tensor -ub 2048` `53e96a1ed4464ff0`, `d90c1b7535656da7`; `-ub 6144` `DEDUP=0` `95a87cbcf7460f90`, `5842f60d9bcbd51e` / `DEDUP=1` `a6d26435dba1b433`, `5842f60d9bcbd51e` (rep1 exact; stock `r604` `ub6144` has pre-existing cross-run variance).
- **Diagnostic**: `-sm tensor -ub 2048 MTP` still reports `ring=0, fallbacks=26,930` under both `DEDUP=0` and `1`; this PR is not claimed to cure that arm. At `-ub 6144`, `ring=97/98` stays active with `25.3k-25.6k peer_span_hits` saving `37.5-38.1 GiB`.

## Reproduction Commands (Windows 11, 2x R9700)

```bat
set MOE_EXPERT_CACHE_STATS=1
set MOE_EXPERT_HEATMAP=load
set MOE_EXPERT_HEATMAP_DIR=%TEMP%\rdna4_prior_readonly
set HIP_VISIBLE_DEVICES=0,1
set MOE_EXPERT_CACHE_DEDUP=0
llama-server.exe -m F:\Qwen-Next\MoeModule\Qwen3.8-Flash-Next\Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf ^
  --load-mode dio --lazy-mode on --lazy-size 512 -c 32768 -ctk q8_0 -ctv q8_0 -fa on ^
  -b 2048 -ub 6144 -cmoe -lme auto -np 1 -sm tensor --seed 42
```
- Request: greedy `temperature=0, top_k=1, top_p=1.0, seed=42, ignore_eos=true, cache_prompt=false`, `n_predict=128`, 1 warm-up + 2 measured reps, `-lv 4` for `report_locked:` telemetry, clean `CTRL_BREAK_EVENT` stop. For the dedup A/B set `MOE_EXPERT_CACHE_DEDUP=1`; `-ub 2048` arms set `-ub 2048`; for 1x `IQ3_S` use the `IQ3_S` model and `-sm layer` or `-sm tensor` as listed.

*All measurements were captured on the Windows 11 2x R9700 host above. Full per-arm raw JSON and logs remain in the local ORCA evidence tree; every patch byte size, `--numstat`, and SHA-256 matches the staged manifest exactly.*
