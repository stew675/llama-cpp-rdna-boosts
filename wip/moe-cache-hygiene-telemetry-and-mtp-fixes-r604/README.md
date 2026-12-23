# moe-cache-hygiene-telemetry-and-mtp-fixes-r604

Three standalone, bisectable commits on top of pure `v20-6a72ead81-r604` (zero prerequisites).

- **Upstream release**: `v20-6a72ead81-r604` (`origin/main` `648f270d0e107c4dafa9172ecffd30f173942fba`, base `6a72ead81`, `base_tree` `ad1374cb99ebff22069537737abc469c39f47fc1`, release `tree` `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **`rdna-boosts-all.patch` SHA-256**: `117b9badcd89bbada992f7e245b17838e164ff209acf8b4b4a5060402f64f658`.
- **Branch / Campaign**: `wip/moe-cache-hygiene-telemetry-and-mtp-fixes-r604`.
- **Live PR**: `#611`.
- **Minimal prerequisites**: None (3/3 commits apply solo on pure `r604` with `git apply --check --whitespace=error`).

## 7-PR Series Map (`#611` - `#617`)

| PR | Focus | Prereqs |
|---|---|---|
| **`#611` (this PR)** | H1 decode telemetry denominator, heatmap zero-write hygiene, Win32 commit headroom, MTP tail-skip | none |
| `#612` | MoE host-lane safety guards + opt-in identity no-split | none |
| `#613` | Split-aware coalesced prefill spans + meta zero-copy L1 staging | none |
| `#614` | Split decode cold-miss peer handoff + shared L2 eviction sink | none |
| `#615` | Overflow-only L2 sizing, `qd=8` parallel startup, direct L2 fill | `#613` + `#614` |
| `#616` | Two-tier span ring (`16L+64c`) + cross-device peer reuse | `#613` + `#614` |
| `#617` | Parallel `qd=12` decode-miss waves + sub-mirror batch repair | `#614` (co-applies with `#613`) |

> **Platform validation note**: Validated on Windows 11 + 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, AMD PRO driver `32.0.31036.5004`, 64 GiB RAM, fast NVMe `F:`); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` delivery gates have not been run yet (no native Linux host) -- ready for maintainer Linux validation and adaptation.

## Commit Manifest

| # | Patch file | `+ins / -del` | Bytes | SHA-256 | Target fold block(s) | Switch / default |
|---|---|---:|---:|---|---|---|
| `0001` | `0001-ggml-cuda-fix-decode-H2D-MiB-token-telemetry-denomin.patch` | `+45 / -3` | 7,512 | `1ca63865b13e6554c6544703611f6563dcc7be1f4b4c22dfa3c67c49d35a2298` | `0008` | Always on (telemetry only; zero output change) |
| `0002` | `0002-moe-cache-qwen4exp-zero-write-heatmap-hygiene-win32-.patch` | `+214 / -73` | 33,418 | `a4eae42c645e8df809b7222a88df0a17a96a93e9600ff9fc1fc9863ff9b62db3` | `0008`, `0012` | `MOE_EXPERT_HEATMAP=0` zero-write; debounce `600 s`; `EXIT_ONLY=0`; Win32 headroom `4096 MiB`; tail skip ON |
| `0003` | `0003-llama-context-mtp-tail-skip-graph-type.patch` | `+16 / -1` | 2,112 | `fd04dda8752c3da7743534601890e0aa4f8f14a3437d048fd01ce69f8e57f2ac` | `0012`, `0013` | Always on (`LLAMA_QWEN4EXP_MTP_SKIP_TAIL2=1` default) |

Net diff across 5 files (`ggml/src/ggml-cuda/moe-expert-cache.cu`, `src/llama-context.cpp`, `src/llama-graph.{h,cpp}`, `src/models/qwen4exp.cpp`): `+275 / -77`.

## 0001 -- Fix decode `expert H2D traffic` MiB/token denominator

- **Why / stock bottleneck**: Stock `report_locked()` divided decode-band host-to-device bytes by `g_band_ops / g_band_n_tables`. `g_band_ops` is incremented at op dispatch, which a replayed CUDA/HIP graph skips, so the denominator counted graph captures (~17 tokens) instead of the ~385-395 decode-policy tokens that actually ran. On `Q4_K_M -sm tensor -ub 2048 No-MTP` stock reported `411.10 MiB/token`; the true rate was `17.83 MiB/token`.
- **Mechanism**: Adds `int64_t dec_calls` to `table_t` plus globals `g_decode_tok_sum`, `g_decode_call_sum`, `g_decode_tok_tables`, and inline `decode_tok_note_locked(table_t & t, int64_t n_tok)`. The helper is called from `moe_cache_update_host()`, the lag path of `devremap_prep_locked()`, and both successful `moe_cache_remap_dev()` repair paths. `report_locked()` computes `policy_tokens = g_decode_tok_sum / g_decode_tok_tables`, prefers it whenever non-zero, and logs `[token source: decode policy; decode calls ~N; dispatch-census estimate ~M tokens]`.
- **Invariants / safety**: Telemetry only -- no routing, allocation, compute, or numeric change. Identity/full-VRAM tables that never run the decode policy contribute to neither sum. If no policy activity was seen, the old `dispatch census` path remains the fallback. `report_locked:` lines are `GGML_LOG_INFO`, so they appear under `-lv 4` (`--verbose`).
- **Env switches**: none introduced.

## 0002 -- Zero-write heatmap hygiene, Win32 commit headroom, MTP tail-skip

- **Why / stock bottleneck**: `MOE_EXPERT_HEATMAP=load` on a read-only prior still performed the 288 blocking D2H pulls and could attempt sidecar writes; writable runs had no guard against pushing Windows commit charge toward `CommitLimit`; qwen4exp MTP prefill exported a second full-row last-layer tail even when every row of a 0-output ubatch was below `embd_nextn_from`.
- **Mechanism**: `heat_map_writable_locked()`, `heat_pending_delta_locked()`, and `heat_map_save_locked()` enforce the read-only/clean/disabled fast path and never overwrite a sidecar with a header-only stub (`hdr.n_tables == 0` -> return). Defaults: `MOE_EXPERT_HEATMAP_DEBOUNCE_S=600`, `MOE_EXPERT_HEATMAP_MIN_DELTA=1024`, `MOE_EXPERT_HEATMAP_EXIT_ONLY=0`; when debounce is `0`, `MIN_DELTA` is bypassed by design. `win32_commit_headroom_mib()` queries `GlobalMemoryStatusEx().ullAvailPageFile` and refuses implicit pinned growth when `avail < need + MOE_HOST_POOL_COMMIT_HEADROOM_MIB` (default `4096 MiB`). `nextn_tail_readback_skip_enabled()`, `qwen4exp_mtp_skip_tail2_enabled()`, and `ubatch_nextn_rows_unneeded()` gate the MTP tail skip across `src/llama-context.cpp`, `src/llama-graph.{h,cpp}`, and `src/models/qwen4exp.cpp`.
- **Invariants / safety**: Read-only, disabled, or clean heatmap states skip both D2H pulls and writes, including exit report and teardown flush; `EXIT_ONLY=1` suppresses mid-run saves; `COMMIT_HEADROOM_MIB=0` disables the guard and over-budget runs cleanly fall back to pageable (`status=ok`, zero `E` lines). The tail skip preserves graph reserve, the `allow_reuse` key (now includes `nextn_tail_skip`), logits, and all consumed `h_nextn` rows; `LLAMA_MTP_INGEST_TAIL=0` default is unchanged and `LLAMA_QWEN4EXP_MTP_SKIP_TAIL2=0` restores legacy behavior.

| Env var | Default | Kill switch / legacy | Behavior |
|---|---|---|---|
| `MOE_EXPERT_HEATMAP` | `1` (writable) | `0` = zero-write; `load` = read-only seed | Existing heatmap mode consumed by the zero-write hygiene path |
| `MOE_EXPERT_HEATMAP_DEBOUNCE_S` | `600` | `0` = mid-run eligible | Seconds between mid-run heatmap saves |
| `MOE_EXPERT_HEATMAP_MIN_DELTA` | `1024` | bypassed when debounce `0` | Minimum new routed selections for a mid-run save |
| `MOE_EXPERT_HEATMAP_EXIT_ONLY` | `0` | `1` = exit-only | Suppresses mid-run saves; clean exit still saves once |
| `MOE_HOST_POOL_COMMIT_HEADROOM_MIB` | `4096` | `0` disables | Windows commit headroom reserved before implicit pinned growth |
| `LLAMA_QWEN4EXP_MTP_SKIP_TAIL2` | `1` (ON) | `0` restores legacy | Skip unused second full-row MTP tail for 0-output ubatches |
| `LLAMA_MTP_TAIL_READBACK` | unset (enabled) | `0` disables both halves | Prompt-tail readback skip |

## 0003 -- MTP tail-skip graph type

- **Why / stock bottleneck**: `llama_context::graph_params()` accepted only `gtype == LLM_GRAPH_TYPE_DECODER`, while normal server contexts resolve to `LLM_GRAPH_TYPE_DEFAULT`; on those contexts the 0002 tail skip never fired.
- **Mechanism**: Accepts both `LLM_GRAPH_TYPE_DEFAULT` and `LLM_GRAPH_TYPE_DECODER`, includes `<atomic>`, and emits the first skip at INFO (`LLAMA_QWEN4EXP_MTP_SKIP_TAIL2 active: skipping unused full-row layer-tail export`) plus a DEBUG counter (`nextn_tail_skip #N`) for later skips.
- **Invariants / safety**: Logging and graph-type selection only; tensor shapes, reserve, and outputs are unchanged. `LLAMA_MTP_INGEST_TAIL=0` and `LLAMA_QWEN4EXP_MTP_SKIP_TAIL2=0` behavior remain unchanged.

## Cross-PR Sequencing & Compatibility

- **`#611` <-> `#617`**: Stacking `#617` after `#611` needs exactly one adjacent hunk refresh in `moe_cache_update_host` (`set_taken_cpy_locked(t_post, weight_cpy); decode_tok_note_locked(t_post, n_tok);`). `#617` applies with zero conflicts solo on `#614` and on `#613` + `#614`.
- **`#611` vs `#612` - `#616`**: No shared hunks. `#611` is independent of all other six PRs.

## Verification & Silicon Evidence

- **Apply**: `git apply --check --whitespace=error` PASS 3/3 on pure `r604` (tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **3-arch HIP gate**: `moe-expert-cache.cu` syntax gate on `gfx1100`, `gfx1151`, `gfx1201`: 0 errors, 7 baseline warnings (`+0` new).
- **Unit tests (ROCm0)**: `test-arg-parser` PASS; `test-llama-archs -a qwen4exp` 4/4 PASS; `MUL_MAT_ID` 1793/1793 PASS; `MOE_EXPERT_CACHE_SELFTEST=1 ADD` 180/180 PASS (H1 telemetry line active).
- **Heatmap / Win32 probes**: Read-only prior 0 saves; default debounce 0 mid-run / 1 exit save (601,376 B `MHT2` v2, `n_tables=144`); `EXIT_ONLY=1` 0 mid-run / 1 exit; `DEBOUNCE_S=0` 1 mid-run; `COMMIT_HEADROOM_MIB=100000` logs the new guard WARN and falls back to pageable without error; 12 normal runs had 0 refusals and at least 10.4 GiB headroom against a 123.38 GiB limit.
- **MTP tail-skip**: 1x `IQ3_S` 4/4 identical greedy SHA-256 `02d97e3be2d5148c` with skip total `2` ON / `0` OFF; 2x `Q4_K_M -sm layer` skip total `2` ON / `0` OFF with 96 cross-device hand-overs; 2x `IQ3_S` MTP and No-MTP both `9176df9f27aa023a`.

| Arm | Stock `expert H2D traffic` | `#611` `expert H2D traffic` |
|---|---|---|
| 2x `Q4_K_M -sm tensor -ub 2048 No-MTP` | `411.10 MiB/token` over `~17` dispatch-census tokens | `17.83 MiB/token` over `~395` decode-policy tokens (decode calls `~385`) |
| 1x `IQ3_S -ub 2048` (H1 verify) | `~6` census tokens | `40.07 MiB/token` over `~195` tokens (decode calls `~40`) |
| 2x `Q4_K_M -sm tensor -ub 2048` (H1 verify) | `~5` census tokens | `30.81 MiB/token` over `~134` tokens (decode calls `~129`) |

| Arm (`#611` vs stock) | Greedy SHA-256 | Result |
|---|---|---|
| 2x `Q4_K_M -sm tensor -ub 2048 No-MTP` | `53e96a1ed4464ff0`, `d90c1b7535656da7` | 2/2 bit-exact; H1 telemetry only |
| 1x `IQ3_S` MTP tail-skip (ON vs OFF) | `02d97e3be2d5148c` | 4/4 identical |
| 2x `IQ3_S -sm layer` No-MTP vs MTP | `9176df9f27aa023a` | identical |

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
- Request: greedy `temperature=0, top_k=1, top_p=1.0, seed=42, ignore_eos=true, cache_prompt=false`, `n_predict=128`, 1 warm-up + 2 measured reps, `-lv 4` for `report_locked:` telemetry, clean `CTRL_BREAK_EVENT` stop.
- The P6 heatmap/commit probes used `-c 16384 -ub 2048`; the H1 telemetry comparison and Batch 1 arm used `-c 32768 -ub 2048` as shown.
- For MTP arms add `-md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 4`.

*All measurements in this document were captured on the Windows 11 2x R9700 host above. Full per-arm raw JSON and logs remain in the local ORCA evidence tree; every patch byte size, `--numstat`, and SHA-256 matches the staged manifest exactly.*
