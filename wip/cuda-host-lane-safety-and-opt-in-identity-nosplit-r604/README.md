# cuda-host-lane-safety-and-opt-in-identity-nosplit-r604

Two standalone, bisectable commits on top of pure `v20-6a72ead81-r604` (zero prerequisites).

- **Upstream release**: `v20-6a72ead81-r604` (`origin/main` `648f270d0e107c4dafa9172ecffd30f173942fba`, base `6a72ead81`, `base_tree` `ad1374cb99ebff22069537737abc469c39f47fc1`, release `tree` `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **`rdna-boosts-all.patch` SHA-256**: `117b9badcd89bbada992f7e245b17838e164ff209acf8b4b4a5060402f64f658`.
- **Branch / Campaign**: `wip/cuda-host-lane-safety-and-opt-in-identity-nosplit-r604`.
- **Live PR**: `#612`.
- **Minimal prerequisites**: None (2/2 commits apply solo on pure `r604` with `git apply --check --whitespace=error`).

## 7-PR Series Map (`#611` - `#617`)

| PR | Focus | Prereqs |
|---|---|---|
| `#611` | H1 telemetry denominator, heatmap hygiene, MTP tail-skip | none |
| **`#612` (this PR)** | MoE host-lane safety guards + opt-in identity no-split (`-sm layer`) | none |
| `#613` | Split-aware coalesced prefill spans + meta zero-copy L1 staging | none |
| `#614` | Split decode cold-miss peer handoff + shared L2 eviction sink | none |
| `#615` | Overflow-only L2 sizing, `qd=8` parallel startup, direct L2 fill | `#613` + `#614` |
| `#616` | Two-tier span ring (`16L+64c`) + cross-device peer reuse | `#613` + `#614` |
| `#617` | Parallel `qd=12` decode-miss waves + sub-mirror batch repair | `#614` (co-applies with `#613`) |

> **Platform validation note**: Validated on Windows 11 + 2x AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, AMD PRO driver `32.0.31036.5004`, 64 GiB RAM, fast NVMe `F:`); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` delivery gates have not been run yet (no native Linux host) -- ready for maintainer Linux validation and adaptation.

## Commit Manifest

| # | Patch file | `+ins / -del` | Bytes | SHA-256 | Target fold block(s) | Switch / default |
|---|---|---:|---:|---|---|---|
| `0001` | `0001-ggml-cuda-moe-host-lane-safety-fixes.patch` | `+158 / -1` | 16,809 | `ed5922a81ac99b1327ecd446a5ffe1aba8d55923d63cc3a135288926aa466e25` | `0006`, `0008`, `0011` | Always on (safety guards + per-op staging fallback) |
| `0002` | `0002-ggml-backend-opt-in-identity-nosplit.patch` | `+789 / -3` | 54,073 | `d2462a600342634bfcd94611a27e467a3dced58ebd1b1a146a9ccbe45636e993` | `0000`, `0001`, `0008`, `0012` | `GGML_SCHED_MOE_IDENTITY_NOSPLIT=1` (default **OFF**; `-sm layer` only; inert under `-sm tensor` meta) |

Net diff across 15 files (including `+551` LOC standalone unit test `tests/test-sched-nosplit.cpp`): `+947 / -4` (`+396` production LOC).

## 0001 -- MoE host-lane safety guards

- **Why / stock bottleneck**: Once the opt-in scheduler may leave a routed host weight uncopied as `src0`, the fused kernels in `ggml-cuda-try-fuse.cu` read `src0` directly, and `mm.cu` / `mmvq.cu` could hand a host pointer to a kernel after an arena stand-down or inside graph capture. Stock had no last-resort path that both refused raw host pointers and staged the table safely.
- **Mechanism**: Adds `ggml_cuda_moe_host_lane_unserved()` and makes `moe_cache_fusion_serve()` return `MOE_CACHE_SERVE_MIXED` whenever `moe_cache_raw_host_lane()` is true, standing the fusion down so per-op dispatch stages the table. `moe_cache_host_master_id_locked()` resolves an uncopied host master by its exact `(weight, device)` registration key; `moe_cache_nosplit_ok()` is the side-effect-free backend query (requires an unsplit identity table with armed arena and no failed fills). In `ggml_cuda_mul_mat_id()`, if the cache no longer serves an uncopied host master, the whole contiguous table is staged once into stream-ordered pool memory with a 512-byte zeroed quantized tail, then re-dispatched. `ggml-cuda.cu` exports the hook as `ggml_backend_cuda_moe_cache_identity_nosplit`.
- **Invariants / safety**: Discrete devices only (integrated devices read host memory in place). Any non-contiguous or non-weight-buffer table calls `GGML_ABORT` instead of copying wrong bytes or passing a host pointer to a kernel. Tables above 4 GiB are refused before allocation. Inside graph capture the last-resort staging aborts with a message telling the user to rerun with `GGML_SCHED_MOE_IDENTITY_NOSPLIT=0` rather than falling through to a raw host pointer. `src0c.buffer = nullptr` selects pool-memory semantics and disables the MMVQ padding clear only for that staged copy; `moe_cache_serves_in_place()` remains unchanged.
- **Env switches**: none; the guards are always active and only take the staging path when an uncopied host master is no longer served.

## 0002 -- Opt-in scheduler collapse for fully-resident identity MoE tables

- **Why / stock bottleneck**: Under `-sm layer`, the scheduler copies every routed host weight into the graph inputs and inserts a per-layer split boundary on each decode. When the backend already serves the op from the identity arena using the raw routing ids, both the input copy and the split boundary are dead work. On `2x IQ3_S -sm layer` the target decode graph kept 51 splits even with the tables fully resident.
- **Mechanism**: Appends `bool (*moe_cache_identity_nosplit)(ggml_backend_t backend, const ggml_tensor * weight, int64_t n_tok)` to the very end of `ggml_backend_i` (`ggml-backend-impl.h`), so other backends keep positional initializers and see `NULL`. In `ggml-backend.cpp`: `sched_moe_identity_nosplit()`, `sched_moe_nosplit_push()`, and per-pass `ns_answer_t` caching let `ggml_backend_sched_split_graph()` skip the input copy and split boundary for a decode-band routed weight whose hook answers true. Before every compute, `sched_moe_nosplit_prepare()` re-asks the backend for each collapsed consumer; on a false answer it keeps the host master as `src0`, renews the split graph uid so a captured graph is not replayed, and lets per-op staging take over. `tests/test-sched-nosplit.cpp` (`+551` LOC, CPU mock backend) covers default off, opt-in collapse, runtime fallback in both directions, reset + fresh graph, and same-graph reset + realloc.
- **Invariants / safety**: `GGML_SCHED_MOE_IDENTITY_NOSPLIT` is **opt-in and default OFF**; when unset the hook is never consulted and output is bit-exact. The hook is `NULL` for the meta backend, so the feature is inert under `-sm tensor` and only active on simple CUDA backends (`-sm layer`). Re-checking before every compute means an arena release/stand-down cannot leave a stale collapsed graph; nothing is allocated or swapped during fallback. `GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK=<count>` simulates scheduler-side fallback only (served flip + graph uid renewal) and explicitly notes that CUDA table serves and `mm.cu` staging are not exercised.

| Env var | Default | Kill switch / legacy | Behavior |
|---|---|---|---|
| `GGML_SCHED_MOE_IDENTITY_NOSPLIT` | `0` (OFF) | unset / `0` = normal split | Opt-in scheduler elision for decode-band fully-resident identity MoE tables |
| `GGML_SCHED_MOE_NOSPLIT_FORCE_FALLBACK` | unset | any value disables the simulation | Diagnostic: simulate scheduler-side fallback for the first `<count>` compute passes |

## Cross-PR Sequencing & Compatibility

- **`#612` <-> `#614`**: Both append one trailing function pointer to `ggml_backend_i` across the same five files: `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-cpu/ggml-cpu.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-rpc/ggml-rpc.cpp`. Whichever PR lands second keeps **both** fields (`moe_cache_identity_nosplit` then `moe_cache_split_scope`). There is no runtime overlap: `#612` is inert under the `-sm tensor` meta backend and `#614`'s `split_scope` is meta-only.
- **`#612` vs `#611`, `#613`, `#615`, `#616`, `#617`**: No shared hunks and no semantic interaction.

## Verification & Silicon Evidence

- **Apply**: `git apply --check --whitespace=error` PASS 2/2 on pure `r604` (tree `81d773e329b5db177e24f4b66b87197ae3dfedb8`).
- **3-arch HIP gate**: all six modified CUDA files build for `gfx1100`, `gfx1151`, `gfx1201` with 0 errors and 0 new warnings (`moe-expert-cache.cu` retains 7 baseline warnings; `ggml-cuda.cu` 26 baseline warnings; `mmvq.cu` 7; `try-fuse.cu` 1).
- **Unit tests**: `test-sched-nosplit` **5/5 `[PASS]`** (default off, opt-in collapse, runtime fallback, reset + fresh graph, same-graph reset + realloc); full-stack gates `test-arg-parser` PASS, `test-llama-archs -a qwen4exp` 4/4, `MUL_MAT_ID` 1793/1793, `MOE_EXPERT_CACHE_SELFTEST=1 ADD` 180/180 (the isolated r590 run reported 5/5).

### Isolated `GGML_SCHED_MOE_IDENTITY_NOSPLIT` A/B (Windows 11 2x R9700, `2x IQ3_S -sm layer`, `-ub 6144`, earlier `r590 + #585` baseline)

| Arm | OFF (default) | ON (`NOSPLIT=1`) | Delta | Greedy SHA-256 |
|---|---:|---:|---:|---|
| `2x IQ3_S -sm layer` No-MTP, decode splits | `51` | **`3`** | `51 -> 3` | `902fae3a6b4be439` (identical) |
| `2x IQ3_S -sm layer` No-MTP, PP mean (t/s) | `2,143.92` | **`2,264.21`** | **`+5.61%`** | identical |
| `2x IQ3_S -sm layer` No-MTP, TG mean (t/s) | `63.506` | **`66.934`** | **`+5.40%`** | identical |
| `2x IQ3_S -sm layer` MTP, target / MTP graph splits | `51 / 2` | **`3 / 2`** | target collapsed | `902fae3a6b4be439` (identical) |
| `2x IQ3_S -sm layer` MTP, TG mean (t/s) | `95.993` | `96.908` | `+0.95%` (second batch `+0.58%`) | identical; accepted `89/147` same |

### `r604` Full-Stack Arm (`#611` - `#617`) with `GGML_SCHED_MOE_IDENTITY_NOSPLIT=1`

| Arm | Load (s) | PP (t/s) | TG (t/s) | Peak WS (GiB) | Peak Priv (GiB) | Telemetry | Greedy SHA-256 |
|---|---:|---:|---:|---:|---:|---|---|
| `2x IQ3_S -sm layer -ub 6144 MTP`, full stack + `NOSPLIT=1` | `21.36` | `2,549.35` | `71.19` | **`5.90`** | `6.40` | `141 routed host weight(s) uncopied, graph has 4 splits` | `487119872bd027ec` (exact) |
| Same full stack, `NOSPLIT` off (reference) | `21.40` | `2,726.82` | `74.36` | `6.37` | `6.87` | normal split path | `487119872bd027ec`, `12429cf51c5b672e` |

- On the full `r604` stack this opt-in arm trades about `-4.3%` TG for `-0.47 GiB` Peak WS (`6.37 -> 5.90`); the isolated `r590 + #585` No-MTP A/B above is the clean positive-efficiency measurement (`+5.40%` TG). Both are reported so maintainers can judge the tradeoff per workload.

## Reproduction Commands (Windows 11, 2x R9700)

```bat
set HIP_VISIBLE_DEVICES=0,1
set GGML_SCHED_MOE_IDENTITY_NOSPLIT=1
llama-server.exe -m F:\Qwen-Next\MoeModule\Qwen3.8-Flash-Next\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf ^
  --load-mode dio --lazy-mode on --lazy-size 512 -c 32768 -ctk q8_0 -ctv q8_0 -fa on ^
  -b 6144 -ub 6144 -cmoe -lme auto -np 1 -sm layer --seed 42
```
- Request: greedy `temperature=0, top_k=1, top_p=1.0, seed=42, ignore_eos=true, cache_prompt=false`, `n_predict=128`, 1 warm-up + 3 measured reps, `-lv 4` for `report_locked:` telemetry. The test binary is built from `tests/test-sched-nosplit.cpp` via `tests/CMakeLists.txt` (`-DLLAMA_BUILD_TESTS=ON`).
- MTP arm: set `-b 2048 -ub 2048` and add `-md mtp-Qwen3.8-Flash-Next-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 4`; the No-MTP arm above used `-b 6144 -ub 6144`.

*All measurements were captured on the Windows 11 2x R9700 host above. Full per-arm raw JSON and logs remain in the local ORCA evidence tree; every patch byte size, `--numstat`, and SHA-256 matches the staged manifest exactly.*
