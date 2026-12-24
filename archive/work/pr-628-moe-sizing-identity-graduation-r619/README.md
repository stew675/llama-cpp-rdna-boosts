# Wave 2 PR-2: Deterministic MoE Identity Graduation Pass for Near-Full `SIZING` Layers

Base: `v20-6a72ead81-r619` (`6a72ead81` + `rdna-boosts-all.patch` @ `5f7f4358`).
Minimal prerequisite: **Wave 2 PR-1** (`wip/moe-sfit-non-cliff-arena-and-draft-reserve-r619`, hunk context in `moe-expert-cache.cu` from PR-1 `0002`). Zero dependency on PR-3 (commutes cleanly with PR-3 in either order).

## Patch (1 commit, pure LF, no BOM, 100% ASCII)

- `0001-ggml-cuda-add-deterministic-MoE-identity-graduation-.patch` (`46,303 B`, SHA-256 `7d293511b20098b027e40157e5b640c3dea943f78cc2cb3f31e9ba828517098a`)

## Problem

In `ggml/src/ggml-cuda/moe-expert-cache-plan.h`, the legacy `id_cap = n_experts - 1` cap forbids ANY layer from reaching `slots == n_experts` (`t.identity = true`) whenever uniform sizing is even 1 slot short (`uniform_s < n_experts`). On near-full Large-KV runs such as `F2` (`2x IQ3_S -c 131072 -np 2`, `98.1%` VRAM residency, `prior=100.00%->100.00%`), this artificial cap locked all 48 layers to `499..506 < 512` (`identity=0`), forcing `24,921` takeovers / `24,777` device remaps, disabling `#612` `GGML_SCHED_MOE_IDENTITY_NOSPLIT` (`52` decode splits), and losing `#615` `OVERFLOW_ONLY` zero-L2 savings across 46 layers.

## Mechanism & Safety

1. Pure-C++ **Identity Graduation Pass** in `ggml/src/ggml-cuda/moe-expert-cache-plan.h`:
   - Default ON (`MOE_EXPERT_CACHE_SIZING_PROMOTE_ID=0` restores legacy `n_experts - 1` cap bit-for-bit, verified byte-identical across 120 deterministic marginal + re-arm scenarios).
   - **Near-full eligibility gate (`>= 80%`)**: only layers already at `cur_slots * 5 >= n_experts * 4` after the marginal-mass heap may graduate, preventing sparse-prior over-promotion on heavy-overflow workloads (e.g. `2x Q4_K_M` at `63%` residency stays `promoted=0`).
   - **Capped per-deficit-device donor filter**: donors must contribute `useful_bytes > 0` on currently-deficit devices (`trial_remain[d] < req[d]`), preventing cross-device donor vandalism under `-sm layer` / unequal `-sm tensor`.
   - **Bounded cumulative prior loss**: `MOE_EXPERT_CACHE_SIZING_PROMOTE_MAX_LOSS_PP` (default `0.15 pp`, `NaN`/negative clamped to `0.0`) caps total average prior-mass loss across all promoted layers; exact `int64_t` per-device budget + donor `min_s` floor + full rollback on infeasible candidates.
2. **Shadow re-arm safety (`moe_cache_plan_rearm_step`)**:
   - Non-slab promoted layers (`!L.all_slab`, Windows WDDM where `dev_budget_plan == 0`) stay fixed in the identity partition (`want = n_experts`, `touch = stood_down || cur_slots < n_experts`), never demoted against `0` budget.
   - Slab promoted layers (`L.all_slab`) retain exact slab shrink accounting (`demoted_promoted`, `D.touch` on `want != cur_eff`, `min_rep_floor` representability guard).
3. Verified per-table compatibility with `#612` (`moe_cache_nosplit_ok`) and `#615` (`pool_estimate_overflow_bytes_from_layers_locked`, which runs after `layer_slots` update).

## Real-Silicon Verification (Windows 11 / 2x Radeon AI PRO R9700, `gfx1201`, `r618` stack)

Same-binary A/B (`bin_r618_w2_r3\llama-server.exe`, `seed=42`, 1 warmup + 2 reps, `n_gen=256`, zero PDH polling). Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run on this host.

- GPU UTs (`ROCm0`): `MUL_MAT_ID 1793/1793 (RC=0)`, `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD 180/180 (B1/B2/B3=PASS, RC=0)`.
- CPU gates: MSVC `/W4 /WX` unit + adversarial repros (`T1b`, `T5`, `T7`, `P2-1`, non-slab, sparse `W8`, 80% boundary) + `--falsify` `RC=1`; 120-scenario legacy differential byte-identical (`b15a5763...`); 3-arch ROCm `clang++` (`gfx1100/1151/1201`) `0` errors / `+0` new warnings; forward+reverse apply `RC=0` on `r619` + PR-1.

| Arm (`bin_r618_w2_r3`, same binary) | `PROMOTE_ID` | `id / prom` | `rearm` | `takeover` | `L2 MiB` | `v_med` (ms) | `v_p90` (ms) | `TG` (t/s) | `TG delta` | `0-ULP` SHA-256 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `W3` `F2` (`2x IQ3_S 131K -np 2`) | `0` | `0 / 0` | `0` | `24,921` | `13,471.9` | `41.863` | `48.995` | `67.50` | ref | exact `==U2` |
| **`W2` `F2` (`2x IQ3_S 131K -np 2`)** | **`1`** | **`46 / 46`** (`0.0427pp`) | **`0`** | **`1,047` (`-95.8%`)** | **`2,437.5` (`-81.9%`)** | **`34.664` (`-7.20 ms`)** | **`42.186` (`-6.81 ms`)** | **`79.42`** | **`+17.66%`** | **exact `==W3==U2`** |
| `W6` `F3` (`2x IQ3_S 524K -np 2 f16`) | `0` | `0 / 0` | `0` | `26,937` | `13,466.6` | `51.468` | `68.285` | `51.19` | ref | exact `==F3` |
| **`W5` `F3` (`2x IQ3_S 524K -np 2 f16`)** | **`1`** | **`3 / 3`** (`0.0535pp`) | **`0`** | `25,254` (`-6.2%`) | `13,467.0` | **`49.906` (`-1.56 ms`)** | **`66.653`** | **`52.86`** | **`+3.26%`** (PP `+23.9%`) | **exact `==W6==F3`** |
| `W7` `1x IQ3_S` overflow | `1` | `0 / 0` | `0` | `24,777` | `13,518.9` | `68.726` | `125.096` | `42.02` | guard | exact `==U2` |
| `W8` `2x Q4_K_M -sm tensor` overflow | `1` | `0 / 0` | `0` | `55,314` | `13,350.9` | `91.393` | `184.279` | `39.97` (pk `49.06`) | guard (PP `977.22`) | clean (`ring=80/fb=0`) |

_Transparent note on `W2` prefill: with `~440 MiB` free VRAM left on Windows WDDM after `F2` allocation, `#612` collapsed host-weight splits to `3`, and `ggml_backend_sched_pipe_begin` allocated `3 x 450 MiB` staging buffers causing a one-off WDDM spill on `rep1` prefill (`307.8 t/s`, vs `warmup 1328.7 / rep0 1666.9 t/s`), while the `47.1 GiB` MoE arena stayed 100% intact (`0` re-arms) and `rep0/rep1` decode held steady at `79.02 / 79.82 t/s`._
