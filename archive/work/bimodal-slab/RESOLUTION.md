# RESOLUTION — `bimodal-slab/` promoted as `--bimodal` (r693)

**Date:** 2026-12-29
**Release:** `v20-96585a55b-r693` (base `96585a55b`, tree `6d1dd00bac8e31e4749c21b87814b84873a41c24`, derived
tip `2596623e1`, 20 official + temporary `0300` = 21 default blocks, 0 optional)
**Blocks:** `0012` (`llama_model::max_host_expert_layer_bytes`), `0016` (`moe-expert-cache.{cu,h}`,
`ggml-cuda-slab.cu`, `ggml-cuda-vmm.h`), `0019` (`--bimodal` option + generated docs, `common/*`, `include/llama.h`,
`llama-context.*`, `llama-cparams.h`, `ggml-backend*`, `ggml-cuda.cu`, scheduler staging preference and transport
unit).  No block added, renumbered or retired; temporary block `0300` is untouched.

**What was promoted.**  The original assessment's S (arena sizing) shipped at r292; the 2026-12-29 session
implemented the opt-in `--bimodal on|off` complete-layer prefill arena for host-resident MoE models on one
discrete GPU, ported it from the r691 prototype onto the r692 base, and folded it into the existing layer blocks.
See `README.md` (campaign result section), `ENVIRONMENT.md`/`DIAGNOSTIC.md` §79, `patches/README.md` 261229.023,
`INVARIANTS.md` r693 and `WORKLOG.md` 261229.023 for the evidence and records.

**Validation (final tree `6d1dd00bac8e31e4749c21b87814b84873a41c24`).**  `scripts/validate-set.sh` PASS (strict
21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76,
rung 0 unexplained / 0 moved / 1 new option, hub churn code-only on `common/common.h`, `ggml/include/ggml-backend.h`,
`include/llama.h`, `src/llama-model.h`); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-credit.sh`
67 handles / 266 rows / 0 debt; whole-set `all` build rc 0.  Canonical `gate-prefill-logits.sh` (27B Q8_0):
0.000017 / 99.922 % vs the existing recorded base.  Bimodal prefill-logit point (Qwen4 GSQ, off vs on):
-0.000001 / 100.000 % (base PPL 3.6838).  `gate-host-pool.sh` **64/64** on Flash-Next GSQ-RCO-IQ3_S (text
`50 chars sha=8e7cb6422ad1`, pinlate KLD 0.000000 / 100.000 %; note the primary box has one R9700, so the
`tsplit` arms ran with `GPU2=0,0` as single-device arms — the true 2-device tensor geometry is not exercised
here).  Bimodal prefill-logit point: Qwen4 GSQ, `-c 1024 --chunks 1 --ub 512` with batch 1024, `-ncmoe 40 -lme
mirror`, arena 4096 MiB, pins `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_CACHE_MIB=4096`:
off vs on **-0.000001 / 100.000 %** (base PPL 3.6838, base sha256 `f37868358fd12b3a0d074ae6d310d3226354cfaf9e25398e93a0c3d5fc93fecc`).
Coherence/guard arms: single R9700 warning-free; `--device ROCm0,ROCm0 -sm layer`, `-sm tensor` (Meta) and
`--device none` each WARN and disable the option.  Qwen4 GSQ host-expert shape: `--bimodal on` vs `off`
same-seed greedy text identical (`56 chars sha=b48d6e055c80`); final `-ub` pair: 8192 4913.7 -> 5300.6 (+7.9 %,
8 complete layers pinned, 870 staged fills, 0 gathers vs baseline 1059; earlier 4945.4 -> 5276.8, +6.7 %),
4096 5092.0 -> 5105.3 (+0.3 %, within period-2 spread; earlier 5170.4 -> 5127.3; prior 5103 -> 5189/5338; 11
layers), 2048 4887.0 -> 4791.5 (earlier 4964.5 -> 4968.8; flat/no clear win; 14 layers), 512 2278.8 -> 1981.7
(-13.0 %, documented trade: use wide ubatches).  Full-VRAM `-ncmoe 0` control: 5561.2/5556.2 t/s on/off, same
greedy text `b48d6e055c80`.  Transport-disabled arms (`GGML_SCHED_STAGE=0`, `GGML_SCHED_PIPELINE=0`,
`GGML_SCHED_STAGE_SELECT=0` with `--bimodal on`) all exit clean with the normal gather decision and no
forced-STAGE line (`48 chars sha=4986571caf93`).  No-mirror `-lme 1` baseline vs bimodal: both exit clean and
read the same text (`48 chars sha=4986571caf93`; bimodal pinned 10 complete layers in 3836 MiB, released 30
tables at the drop; `arena 7564.9 MiB`); induced mid-prefill eviction occurs on the `-ub 4096`/`-ub 2048`/
no-mirror bimodal arms (`evicted 132/138 MiB ... 1-2 table(s) stood down`) and the drop rearms all 120 tables.
MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`,
`ROCBLAS_USE_HIPBLASLT=0`): `none == draft-mtp` all four axes (R `8910 sha=2410a21f3f75`, P `5910
sha=4ee8cc6513e5`, C `12666 sha=cc067c8ccfd9`, K `2167 sha=5ebd156073f6`); acceptance 0.75801 / 0.71993 /
0.87874 / 0.99462; rates 121.7->229.3 / 118.7->214.5 / 121.1->254.0 / 121.8->278.8 t/s.
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 1 GPU, `-b 2048 -ub 512`, q8_0 KV) rc 0
(TG 19.27 / 73.77 / 132.14 t/s).  `check-gpu-faults.sh` clean over the validation window; `check-offline-tests.sh`
PASS (4 environment-exempt, 1 stale-cache refresh).

**Findings fixed in the promotion.**  (1) The prototype's packing ignored an explicit cache budget
(`MOE_EXPERT_CACHE_MIB` / `_TOTAL`): with `MOE_EXPERT_CACHE_MIB=4096` it packed 16 400 MiB.  `moe_cache_bimodal_enter`
now caps the packing by `g_size_request[dev]` (verified: 10 layers = 3836 MiB, `resident 3776.0 MiB (budget
4096 MiB/device)`, identical PPL).  (2) `moe_cache_forget_all()` resets the bimodal state so an aborted or
teardown path that never reaches `moe_cache_rearm()` cannot leave a later context seeing a stale active mode.
(3) The option help/comments were cleaned of WIP/PoC wording.

**Known trade / residuals.**  `--bimodal` is opt-in (OFF by default) and intended for wide prefill ubatches;
at `-ub 512` it loses ~13 % because forced staged prefill at tiny ubatches loses the device gather.  Multi-device /
split support is deferred and explicitly disabled by the guard (`TODO` #510, maintainer-requested at r693).  The primary box has one R9700, so the
integrated-GPU branch and true 2-device tensor-split arms were not exercised here; the guard's multi-device/meta
and CPU-only paths were exercised.
