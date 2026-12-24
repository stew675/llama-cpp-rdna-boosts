# Wave 2 PR-1: Draft-Aware `-sm layer` Balance, Non-Cliff MoE Arena Fit, Narrow-Ubatch MTP Reserve & Preflight Teardown Reset (`S-FIT`)

Base: `v20-6a72ead81-r619` (`6a72ead81` + `rdna-boosts-all.patch` @ `5f7f4358`, `tree 2427045b597f715a356cdbf7bc5dad911cac6b92`, `all_patch` SHA-256 `b4beccc423ee1f0bbf04b8ea3314117fd3d42446075d14618307de127040b85c`).
Minimal prerequisites: **zero** (applies cleanly forward and reverse on pure `v20-6a72ead81-r619`).

## Patches (4 bisectable commits, pure LF, no BOM, 100% ASCII)

1. `0001-common-balance-sm-layer-split-for-draft-VRAM-reserve.patch` (`22,946 B`, SHA-256 `4bfbed06829429e2379df2e5107517aa90a22ffcd3a157b391ad9deb8eda4be5`)
   - Pure helper `common/fit-draft-balance.h` + `common/fit.cpp`: accounts for the MTP draft model's VRAM reserve on the last device when `--fit` chooses `-sm layer` splits (moving `2x` `IQ3_S` split from `[25, 24]` -> `[26, 23]` so GPU 1 no longer clips layer 47). Kill switch: `LLAMA_FIT_DRAFT_BALANCE=0`.
2. `0002-ggml-cuda-add-non-cliff-MoE-arena-slot-fit-planner.patch` (`23,191 B`, SHA-256 `80f5cbfe467c8c7336a1a5dc2a2796c05200793d48174778c39686c1a6d68202`)
   - Pure helper `ggml/src/ggml-cuda/moe-arena-fit-plan.h` + `moe-expert-cache.cu`: replaces the all-or-nothing drop-to-0-slots cliff when a device is a few percent short of full residency with cold-expert-only eviction across layers (with Linux slab `head_pad` / `slab_unit` byte accounting so slab mode never over-commits). Kill switch: `MOE_EXPERT_CACHE_NONCLIFF=0`.
3. `0003-common-tier-narrow-ubatch-MTP-draft-compute-reserve.patch` (`3,132 B`, SHA-256 `9cffbbfeddd54cc50f306d6cef1d2ad75807859744973184f01a59befd196341`)
   - `common/draft-reserve.h` / `common/draft-reserve.cpp`: tiers single-layer narrow-ubatch MTP draft compute reserve (`384/512/768/1024 MiB` vs flat `1024 MiB`, cutting `aux` reserve `1324 -> 684 MiB/GPU` on `-c 32K -ub 6144` MTP while leaving DFlash, multi-layer drafters, and large draft ubatches untouched).
4. `0004-ggml-cuda-reset-preflight-state-on-empty-table-model.patch` (`7,570 B`, SHA-256 `549ca288b57eb5f9b7dbe82b7c9aaf58f76084d8a3b9105401be40f58a28fab7`)
   - `ggml/src/ggml-cuda/moe-expert-cache.cu` + `ggml-cuda.cu`: fixes upstream empty-table early return in `moe_cache_forget_all()` that skipped clearing `g_preflight_device_bytes/max/seen/done/aux/disabled` when `--fit`'s no-alloc dry-run model tore down, which previously caused a stale per-device high-water mark (`0.0 MiB` arena) whenever Layer A shifted layers between GPUs; preserves active multi-model devices.

## Real-Silicon Verification (Windows 11 / 2x Radeon AI PRO R9700, `gfx1201`)

All real-silicon benchmarks were collected on Windows 11 / 64 GiB RAM / 2x Radeon AI PRO R9700 (`gfx1201`, 32,624 MiB each), Qwen3.8-Flash-Next `IQ3_S` + `mtp-Qwen3.8-Flash-Next-Q4_0.gguf`, `-sm layer -b 6144 -ub 6144 -fa on -cmoe -lme auto --seed 42`, `temperature=0`, zero PDH polling. Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run on this host.

- GPU UTs (`ROCm0`): `MUL_MAT_ID 1793/1793 (RC=0)`, `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD 180/180 (B1/B2/B3=PASS, RC=0)`.
- CPU gates: MSVC `/W4 /WX` unit tests + negative falsification (`RC=1`); 3-arch ROCm `clang++` (`gfx1100/1151/1201`) `0` errors / `+0` new warnings; forward+reverse apply `RC=0` on pure `v20-6a72ead81-r619`.

| Arm (`2x IQ3_S -sm layer -b/-ub 6144` MTP) | `-c` / `-np` / KV | Split | Resident MiB (`%`) | Dropped Layers | L1 `h` | PP mean (t/s) | TG mean (t/s) | `0-ULP` SHA-256 |
|---|---|---|---:|---:|---:|---:|---:|---|
| Baseline (pre-S-FIT, `r604` stack) | `32K / 1 / q8_0` | `[25, 24]` | `46,662.5 (97.9%)` | **1 (layer 47)** | — | `2,718.11` | `63.01` | ref (`b197/89cc/bbe7`) |
| `F1` Default S-FIT (`r604` + S-FIT) | `32K / 1 / q8_0` | `[26, 23]` | **`47,962.5 (100.0%)`** | **`0`** | `100% (id=48)` | **`2,983.20 (+9.8%)`** | **`95.48 (+51.5%)`** | **exact == ref** |
| `W1` Default S-FIT (`r618` + W2 pack) | `32K / 1 / q8_0` | `[26, 23]` | **`47,962.5 (100.0%)`** | **`0`** | `100% (id=48)` | `2,498.60` | **`93.24`** | **exact == ref** |
| `F2` Large-KV mild (`1.9%` evicted) | `131K / 2 / q8_0` | `[26, 23]` | `47,064.9 (98.1%)` | **`0`** | `0.9998` | `2,305.98` | `68.78` | **exact == ref** |
| `F3` Large-KV (`31.6%` evicted, `14.6 GiB` f16 KV) | `524K / 2 / f16` | `[27, 22]` | `32,828.0 (68.4%)` | **`0`** | `0.9942` | `439.86` | `48.22` (rep1 `61.38`) | **exact `F3==F4`** |
| `F4` Large-KV (`63.4%` evicted, `29.3 GiB` f16 KV) | `1048K / 4 / f16` | `[25, 24]` | `17,548.4 (36.6%)` | **`0`** | `0.9227` | `304.81` | `21.15` | **exact `F4==F3`** |
