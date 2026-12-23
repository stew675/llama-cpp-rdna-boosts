# moe-tensor-split-prefill-staging-r604

Two standalone, bisectable commits on top of pure `v20-6a72ead81-r604` (zero prerequisites).

- **Upstream release**: `v20-6a72ead81-r604` (`origin/main` `648f270d0e107c4dafa9172ecffd30f173942fba`, base `6a72ead81`, `base_tree` `ad1374cb99ebff22069537737abc469c39f47fc1`, release `tree` `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **`rdna-boosts-all.patch` SHA-256**: `117b9badcd89bbada992f7e245b17838e164ff209acf8b4b4a5060402f64f658`.
- **Branch / Campaign**: `wip/moe-tensor-split-prefill-staging-r604`.
- **Live PR**: `#613`.
- **Minimal prerequisites**: None (both commits apply solo on pure `r604` with `git apply --check --whitespace=error`).

## 7-PR Series Map (`#611` - `#617`)

| PR | Focus | Prereqs |
|---|---|---|
| `#611` | H1 telemetry denominator, heatmap hygiene, MTP tail-skip | none |
| `#612` | MoE host-lane safety guards + opt-in identity no-split | none |
| **`#613` (this PR)** | Split-aware coalesced prefill spans + meta zero-copy L1 staging | none |
| `#614` | Split decode cold-miss peer handoff + shared L2 eviction sink | none |
| `#615` | Overflow-only L2 sizing, `qd=8` parallel startup, direct L2 fill | `#613` + `#614` |
| `#616` | Two-tier span ring (`16L+64c`) + cross-device peer reuse | `#613` + `#614` |
| `#617` | Parallel `qd=12` decode-miss waves + sub-mirror batch repair | `#614` (co-applies with `#613`) |

> **Platform validation note**: Validated on Windows 11 + 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, AMD PRO driver `32.0.31036.5004`, 64 GiB RAM, fast NVMe `F:`); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` delivery gates have not been run yet (no native Linux host) -- ready for maintainer Linux validation and adaptation.

## Commit Manifest

| # | Patch file | `+ins / -del` | Bytes | SHA-256 | Target fold block(s) | Switch / default |
|---|---|---:|---:|---|---|---|
| `0001` | `0001-ggml-cuda-split-aware-coalesced-parallel-stage-spans.patch` | `+355 / -86` | 35,497 | `c9079c2ad6667e2764bbfcf17458f324bfa40b4fbf58be4f289b8c98034ee02d` | `0008` | Default ON (split-aware coalesced `qd=8` prefill spans) |
| `0002` | `0002-ggml-cuda-wire-meta-moe_cache_prefill_stream-and-unl.patch` | `+199 / -46` | 29,585 | `f3bfe4fd3a8feb921cd50caf626568993bbd9c2eca16cdd26d394cc9ec0966d5` | `0001`, `0008`, `0012` | Default ON (meta `moe_cache_prefill_stream`, unlocks ZC-L1 under `-sm tensor`) |

Net diff across 5 files (`ggml/src/ggml-cuda/moe-expert-cache.cu`, `ggml/src/ggml-cuda/moe-expert-cache.h`, `ggml/src/ggml-cuda/moe-split-prefill-plan.h` [new, 133 lines], `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`): `+554 / -132`.

## 0001 -- Split-aware coalesced prefill spans

- **Why / stock bottleneck**: The existing coalesced parallel prefill staging (buffered `pread`, `qd=8`, ring) and zero-copy L1 staging were written for unsplit host tables. Under `-sm tensor`, expert weights are sliced/strided across devices; stock declined those tables (0 coalesced reads) and fell back to serial staging. On `2x Q4_K_M -sm tensor -ub 2048 No-MTP` stock prefill was `20.49 t/s` while the combined `#613` + `#614` stack reached `728.85 t/s` (`35.6x`).
- **Mechanism**: Adds pure-C++ `moe-split-prefill-plan.h` with `moe_split_slice_geom_t`, `MOE_SPLIT_MAX_SDMA_2D_HEIGHT = 16384`, `moe_sdma_2d_batch_step_plan()`, `moe_set_tensor_2d_span_bytes_plan()`, `moe_prefill_l1_range_overlaps_plan()`, and `moe_prefill_should_reset_global_plan()`. Extends `stage_span_fill_pool_locked()` and `moe_cache_stage_used_table()` to split sliced geometry, using chunked 2D copies capped at 16,384 rows and coalesced `qd=8` span reads. `moe_cache_stage_table()` passes `&copy_queued` to per-expert chunked copies and calls `expert_src_done()` when `err == cudaSuccess || copy_queued`, so a mid-chunk failure cannot leak a completion event. `moe_cache_forget_all()` resets global state only inside `if (moe_prefill_should_reset_global_plan(g_tables.size()))` after `report_locked()` and `g_tables = std::move(kept)`.
- **Invariants / safety**: `MOE_HOST_POOL_STAGE_SPAN_SPLIT=0` declines all split tables (back to legacy path). The 16,384-row chunk cap bounds each SDMA 2D copy. `moe_split_slice_geom()` rejects non-matching geometry before any span is queued. Global reset discipline prevents stale ring/L1 state across model reloads. `#613` does not change unsplit `-sm layer` behavior.
- **Env switches**: `MOE_HOST_POOL_STAGE_SPAN_SPLIT` (default `1`; `0` declines split tables); compile-time `MOE_SPLIT_MAX_SDMA_2D_HEIGHT = 16384`; `MOE_CACHE_MEMCPY_2D_CHUNKED_DEFINED` guards chunked helper visibility.

## 0002 -- Wire meta `moe_cache_prefill_stream` and unlock zero-copy L1

- **Why / stock bottleneck**: The meta backend (`-sm tensor`) did not forward `moe_cache_prefill_stream` to child devices, so zero-copy L1 staging of hot experts was inert under tensor split (stock `zc_hits=376`, `57,585.9 MiB` = `56.2 GiB` saved). If a gather declined after children had staged ranges, child L1 could also keep stale mappings for the fallback path.
- **Mechanism**: `ggml_backend_meta_moe_cache_prefill_stream()` forwards stream registration to every child device; `ggml_backend_meta_invalidate_prefill_l1()` and `moe_cache_invalidate_prefill_l1()` clear child L1 ranges on any decline, backed by `prefill_l1_clear_device_locked()` and `prefill_l1_invalidate_range_locked()`. `ggml-cuda.cu` hooks `moe_cache_get_tensor_async` / mirror paths to invalidate overlapping ranges. `ggml_backend_meta_i` now exports the hook. Both `r599` bounds checks remain in `moe_cache_gather_host()` (`ait->second >= 0 && ait->second < cand.slots`, `(size_t) pit->second < gpool->slot_state.size()`).
- **Invariants / safety**: Any meta decline invalidates all child L1 ranges before returning false, so no fallback observes a stale mapping. `MOE_PREFILL_SPLIT_STREAM=0` keeps the legacy sliced decline path. The helper is backend-agnostic (no CUDA include in `ggml-backend-meta.cpp`) and guarded by `MOE_CACHE_STREAM_CAPTURING_DEFINED` where capture is relevant.
- **Env switches**: `MOE_PREFILL_SPLIT_STREAM` (default `1`; `0` = legacy sliced decline); `MOE_HOST_POOL_STAGE_SPAN_SPLIT` as above.

### Env Switches

| Env var | Default | Kill switch / legacy | Behavior |
|---|---|---|---|
| `MOE_HOST_POOL_STAGE_SPAN_SPLIT` | `1` (ON) | `0` declines split tables | Enable split-aware coalesced prefill spans |
| `MOE_PREFILL_SPLIT_STREAM` | `1` (ON) | `0` = legacy sliced decline | Forward meta `moe_cache_prefill_stream` to child devices |
| `MOE_EXPERT_HEATMAP` | `1` | `0` = zero-write | Existing heatmap enable/disable used by the frozen-prior arms |

## Cross-PR Sequencing & Compatibility

- **`#613` + `#614`** are the minimal pair required for the measured `-sm tensor` prefill handoff: `#614` supplies the cold-miss peer handoff and shared L2 eviction sink that feed the split-aware spans. They apply in either order and co-apply cleanly on pure `r604`.
- **`#615` and `#616`** declare `#613` + `#614` as minimal prerequisites. **`#617`** needs only `#614` and co-applies cleanly with `#613` (verified on `r604 + #614` and `r604 + #613 + #614`). `#611` and `#612` have no shared hunks with `#613`.

## Verification & Silicon Evidence

- **Apply**: `git apply --check --whitespace=error` PASS 2/2 on pure `r604` (tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **Syntax / unit**: ROCm LLVM `clang++ --cuda-host-only -fsyntax-only`: 0 errors, 7 baseline warnings (`+0` new); MSVC `/std:c++17 /O2 /DNDEBUG /W4 /WX` external `test-moe-split-plan.cpp`: 89/89 CHECKs PASS, negative falsification (`n_streams <= 0` -> `return true`) exits `RC=1` (the test harness is external to the patch).

### Batch 1 / `#613` + `#614` Silicon A/B (`2x R9700 Q4_K_M -sm tensor -ub 2048 No-MTP`, `DEDUP=0`, frozen heatmap prior, 1 warm-up + 2 reps)

| Metric | Stock `r604` | `#613` + `#614` (Batch 1) | Delta |
|---|---:|---:|---|
| Load (s) | `67.21` | **`51.41`** | `-15.80 s` |
| PP mean (t/s) | `20.49` | **`728.85`** | **`35.6x`** |
| TG mean (t/s) | `22.21` | `21.62` | ~flat (`-2.7%`) |
| Peak WS / Priv (GiB) | `40.89 / 21.12` | **`19.34 / 20.72`** | **`-21.55 GiB` WS** |
| Coalesced prefill reads | `0` | `86,045` reads, `131,794.5 MiB` (`1.53 MiB/read`), `128,480` experts, `4.9 ms` ring wait | split spans active |
| Zero-copy L1 | `zc_hits=376`, `57,585.9 MiB` (**`56.2 GiB`**) saved | `zc_hits=3,384`, **`383,260.7 MiB`** (**`374.3 GiB`**) saved, `materialized=0` | **`374.3 GiB`** arena copies skipped |
| Greedy SHA-256 (rep0, rep1) | `53e96a1ed4464ff0`, `d90c1b7535656da7` | **same, 2/2 exact** | bit-exact |

- **`-ub 6144` No-MTP**: `920.09 t/s` PP (beats Strata `0.1.84` No-MTP `resident` `889.80 t/s`). **`-sm layer -ub 2048` No-MTP smoke**: exact greedy SHA-256 `eaeb4ff19298b60b`.
- **Attribution**: the prefill speedup and L1 savings above are from the combined `P1 + P2b + P2a` run, i.e. `#613` + `#614`; they are not a `#613`-only measurement. `#614` is where the cold handoff and L2 sink that make the split spans productive live.

## Reproduction Commands (Windows 11, 2x R9700)

```bat
set MOE_EXPERT_CACHE_STATS=1
set MOE_EXPERT_HEATMAP=load
set MOE_EXPERT_HEATMAP_DIR=%TEMP%\rdna4_prior_readonly
set HIP_VISIBLE_DEVICES=0,1
llama-server.exe -m F:\Qwen-Next\MoeModule\Qwen3.8-Flash-Next\Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf ^
  --load-mode dio --lazy-mode on --lazy-size 512 -c 32768 -ctk q8_0 -ctv q8_0 -fa on ^
  -b 2048 -ub 2048 -cmoe -lme auto -np 1 -sm tensor --seed 42
```
- Request: greedy `temperature=0, top_k=1, top_p=1.0, seed=42, ignore_eos=true, cache_prompt=false`, `n_predict=128`, 1 warm-up + 2 measured reps, `-lv 4` for `report_locked:` telemetry, clean `CTRL_BREAK_EVENT` stop. Apply `#614` alongside `#613` for the measured `-sm tensor` arm.
- For `-ub 6144` arms set `-ub 6144`; the `-sm layer` smoke arm replaces `-sm tensor` with `-sm layer` at `-ub 2048`.

*All measurements were captured on the Windows 11 2x R9700 host above. Full per-arm raw JSON and logs remain in the local ORCA evidence tree; every patch byte size, `--numstat`, and SHA-256 matches the staged manifest exactly.*
