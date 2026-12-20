# wip/moe-prefill-gather-stage-used-r578

> **Dependency**: Fold after **#585** (`0001-ggml-cuda-whole-table-used-expert-prefill-staging.patch`, `moe_cache_stage_used_table`). **Rebased onto `v20-6a72ead81-r589` (`origin/main` `a683a26d`; delivery tip `9bb833378`, tree `02583055faddabba762c6cfd6025ef18a80206bc`)**: the patch was regenerated (hunk line numbers only; every `+`/`-` and context line is byte-identical; it absorbs the `r586`/`r589` `moe-expert-cache.cu` line drift) and applies on `r589 + #585` with `git apply --check --whitespace=error`, 0 offsets / 0 fuzz, and in the full open-PR stack.  The silicon numbers below were measured on `r578` and were not re-run on `r589`.
> Build and GPU verification ran on Windows 11 WDDM (AMD Adrenalin 26.12.1, ROCm 10.0, 1x & 2x Radeon AI PRO R9700 `gfx1201`, fast NVMe `F:`).
> Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.

Minimal (`+42 / -3`, single file `ggml/src/ggml-cuda/moe-expert-cache.cu`, fold block `0008`), transport-only prefill optimization gated by `MOE_PREFILL_GATHER_STAGE_USED` (default `1`, `0` = exact legacy gather).

## Why

When a pageable pool-backed MoE expert table has disk-backed experts (neither L1 arena nor L2 pinned host pool), `moe_cache_gather_host` previously ignored the routing `ids` tensor and blindly read every non-resident expert `(n_experts - L1 - L2)` from disk -- even on sub-staging-gate prefill chunks (e.g. 185-189 tokens) and priming chunks that only route a subset of experts.  When native `-b 6144 -ub 6144` is used on hybrid models (where priming/checkpoint chunks hit `gather_host` ~67% of the time), this caused massive redundant disk I/O.

## Change & Invariants

- **Patch**: `0001-ggml-cuda-delegate-prefill-gather-to-stage-used.patch` (`+42 / -3` in `moe-expert-cache.cu`).
- After idempotent `moe_cache_table` registration, delegates eligible unsplit pageable pool-backed tables (`ids != nullptr && t.split_axis < 0 && t.n_slices == 0 && t.src_off == 0 && t.host_bytes == t.expert_bytes`) to `moe_cache_stage_used_table` (inheriting `#580` `stage_span_fill_parallel`, `#585` Zero-Copy L1, and GPU-side 512 B MMQ finite-head guards).
- Fail-soft: if delegation declines or fails, falls through unchanged to the original `moe_cache_gather_host` body.
- Zero changes to prompt segmentation, routed weights, kernel math, or `server-context.cpp`.

## Real-Silicon Verification (Windows 11, Adrenalin 26.12.1, 1x & 2x R9700, `Qwen3.8-Flash-Next`, Fast NVMe `F:`)

- **Build & Unit Gates**: `git apply --check --whitespace=error` PASS (0 CR / 0 BOM / pure ASCII); `gfx1201` Release 0 errors / 0 new warnings; 3-arch HIP compile (`gfx1100;gfx1151;gfx1201`) **3/3 PASS**; `MUL_MAT_ID` **1617/1617 PASS**; `MOE_EXPERT_CACHE_SELFTEST=1` **B1/B2/B3 + 180/180 PASS**.
- **Direct Same-Binary A/B (`MOE_PREFILL_GATHER_STAGE_USED=1` vs `=0`, `-ub 2048`)**:
  - 1x `IQ3_S`: PP `135.2` -> **`150.3 t/s` (`+11.1%`)**, 189-tok chunk **`-58%`**, disk reads **`-23%`**, 100% bit-exact.
  - 2x `Q4_K_M` (`-sm layer`): PP `198.9` -> **`229.7 t/s` (`+15.5%`)**, 189-tok chunk **`-59%`**, disk reads **`-33%`**, 100% bit-exact.
- **Native `-b 6144 -ub 6144` Fast-NVMe Matrix (Combined `#572/#573/#579/#580` + `#585` + `PR-C` + `pin-trim`)**:

| Configuration (6.33k prompt, 256 new tok) | Mean / Peak PP (t/s) | Mean / Peak TG (t/s) | `delegated` | SHA-256 Parity |
|---|---:|---:|---:|---|
| **1x `IQ3_S` `-ub 6144` No-MTP** | **`1,227.9 / 1,369.3`** (`4.63 s`) | `38.2 / 40.8` | 705 | `89ccdb31`, `bbe7ec62`, `892bc945` |
| **1x `IQ3_S` `-ub 6144` MTP** | **`1,040.1 / 1,122.6`** | `39.3 / 41.3` | 564 | **2/2 exact vs No-MTP** (`89ccdb31`, `bbe7ec62`) |
| **1x `Q4_K_M` `-ub 6144` No-MTP** (`31.5%` L1) | **`589.8 / 595.1`** | `8.8 / 9.4` | 564 | `44879791`, `cd232cde` |
| **2x `Q4_K_M` `-sm layer -ub 2048` No-MTP** | **`350.4 / 403.8`** | `25.8 / 31.5` | 564 | **2/2 exact vs r578 primary** (`7f3b1aca`, `0469c613`) |
| **2x `Q4_K_M` `-sm layer -ub 6144` No-MTP** (`67.5%` L1) | **`954.1 / 1,106.1`** (`5.73 s`) | `32.0 / 39.7` | 705 | `64c478e2`, `f26d2218`, `536bd1cd` |
| **2x `Q4_K_M` `-sm layer -ub 6144` MTP** (`65.3%` L1) | `250.3 / 262.9` | **`43.1 / 58.96`** | 720 | **2/2 exact vs 1x `Q4_K_M`** (`44879791`, `cd232cde`) |
| **2x `IQ3_S` `-sm layer -ub 6144` (100% VRAM)** | **`2,978.8 / 3,025.7`** (`2.09 s`) | `54.3 / 57.7` | 0 | **2/2 exact vs 1x `IQ3_S`** (`89ccdb31`, `bbe7ec62`) |

- Note on 2x `Q4_K_M` MTP `-ub 6144`: all-position MTP logits at `-ub 6144` add ~4.1 GiB WDDM Non-Local memory; `-ub 2048`/`4096` remains preferable for 2x MTP on 64 GiB hosts.
- Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.
