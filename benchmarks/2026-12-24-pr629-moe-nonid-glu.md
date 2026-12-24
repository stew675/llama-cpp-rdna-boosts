# PR #629 — non-identity MoE gate+up+GLU decode fusion (`GGML_CUDA_MOE_NONID_GLU`), r628

**Model / build.**  Tree `523331c40f47e59252ccacf4182fab4dba511169` (derived tip `a2671bea9`,
`v20-6a72ead81-r627` + PR #629 folded), Linux gfx1201 / R9700 / ROCm 10.2 unless noted.
Pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`.

## What the patch changes

The decode gate+up+GLU fusion guard checked `moe_cache_table_serves()`, which required an identity
(fully resident) table; a partial arena with a published remap stood the fused `mmvq_glu` launch
down and ran the per-op chain.  PR #629 adds pure-C++ `moe-glu-fuse.h` decisions, admits a
non-identity table with a published remap at decode width via `moe_cache_table_fusion_serves()`,
threads independent `gate_ids`/`gate_ids_stride` through `ggml_cuda_mm_fusion_args_{host,device}`,
`mmvq.cu` and `mul_mat_vec_q_moe`, resolves gate cold geometry unconditionally and mirrors the
negative-id skip guard on `raw_gate_id`.  `GGML_CUDA_MOE_NONID_GLU=0` restores the identity-only
guard.  P7b host-master, MMVF `need_full` identity and prefill MMB/MMQ `MIXED` stand-down contracts
are kept (prefill callers pass no `gate_ids_cpy` and now decline any slot remap).

## Exactness

* `gate-prefill-logits.sh` canonical (Qwen3.8-27B Q8_0, ctx 512, chunks 40): **0.000000 / 100.000 %**.
* Reaching host-expert A/B vs `GGML_CUDA_MOE_NONID_GLU=0` (Qwen3.6-35B-A3B UD-Q4_K_M, `-ncmoe 24`,
  `MOE_EXPERT_CACHE_MIB=2048`, plus heatmap/BLAS pins):
  - `--ub 1`, `--ctx 128 --chunks 4` (512 scored tokens): **0.000000 / 100.000 %**, base PPL 7.7226.
  - `--ub 4`, `--ctx 256 --chunks 4` (1024 scored tokens): **0.000000 / 100.000 %**, base PPL 8.7201.
* `scripts/gate-moe-nonid-glu.sh` (gate 79), Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU `-ncmoe 24`,
  2048 MiB arena, prose prompt, n=32: default `decode MoE fusions: ... mmvq_glu=94/... mixed_lanes=0`
  vs `GGML_CUDA_MOE_NONID_GLU=0` `46/... mixed_lanes=0`; one greedy hash `6541eadb9041`;
  0 GPU faults.  Same gate PASS on gfx1100 (`fingon`, Qwen3.6 UD-Q4_K_M): same 94 vs 46 and same
  hash `6541eadb9041`.
* `test-backend-ops -o MUL_MAT_ID` 1793/1793; `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD` 180/180 with
  `B1/B2/B3=PASS`.
* `test-logits-width-probe` Qwen3.6-35B-A3B UD-Q4_K_M P=4096 ub=512: `width_purity=PASS`, every
  `maxdiff_vs_W8=0`.

## Performance (same-binary vs r627 binary, host-expert partial arena)

`llama-bench -m Qwen3.6-35B-A3B-UD-Q4_K_M -ngl 99 -sm layer -ncmoe 24 -b 512 -ub 512 -p 0 -n 1024 -r 2`, env `MOE_EXPERT_CACHE_MIB=2048`, interleaved rounds:

| round | r627 base (t/s) | PR default (t/s) | `GGML_CUDA_MOE_NONID_GLU=0` (t/s) |
|---|---:|---:|---:|
| 1 | 90.81 ± 1.39 | 95.50 ± 0.41 | 90.02 ± 4.19 |
| 2 | 90.04 ± 0.99 | 95.13 ± 2.04 | 90.62 ± 1.73 |

+5.4 % decode on this shape (kill switch tracks the r627 binary); shorter `-n 128` arms are noisy
because the arena warms during generation (the user's note), so the >1000-token arm is the record.
The submission's Windows 11 / 2x R9700 arms (`F2 +4.38 % TG`, 0-ULP parity, 3-arch ISA 0
VGPR/spill/LDS delta) remain theirs; direction and magnitude agree.

## Validation (tree `523331c40f47e59252ccacf4182fab4dba511169`, derived tip `a2671bea9`)

* `validate-set.sh` PASS (strict 21/21, tree match, closure 7, syntax 63, rung 0 unexplained / 0
  moved / 1 new env, hub churn code-only `mm.cuh` 19 tokens, credit 0 debt, check 14 OK); whole-set
  `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh`
  PASS (4 env-exempt); `check-credit.sh` PASS (220 rows, 0 debt).
* Gates: `gate-moe-nonid-glu.sh` (79) PASS; `gate-moe-promise.sh` PASS (seq stale 2598, fault
  broken=repaired=120, text `595 chars sha=c16ca3874bc2`); `gate-host-pool.sh` **60/60** (all arms
  `156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %); `gate-moe-residency-repro.sh
  --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9149,
  acceptance 0.68836); `gate-fusion-alias-copy.sh` PASS; `gate-lora-fusion.sh` PASS;
  `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16
  `9fde951db8b9`, 3-device tensor); `gate-prefill-logits.sh` canonical **0.000000 / 100.000 %**;
  `test-backend-ops -o MUL_MAT_ID` 1793/1793; `MOE_EXPERT_CACHE_SELFTEST=1` 180/180.
* Coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`;
  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG
  37.57 / 138.24 / 240.34 t/s); MTP four-axis Protocol A on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU
  (`-n 3000`, draft-mtp n3, f16 KV, pins) `none == draft-mtp` on all axes (R `8701 53d9ec81af61`,
  P `6013 e55df13b4a87`, C `12785 b814b5809b16`, K `2167 5ebd156073f6`; r627 binary R `8701
  53d9ec81af61`); acceptance from the `-lv 4` arms 0.71774 / 0.77441 / 0.86998 / 0.99462.
* Cross-arch: gfx1100 (`fingon`) build rc 0, coherence 9B `116 chars sha=0fcee4c7c9cb`, gate 79
  PASS; gfx1151 (`halo`) build rc 0, coherence 4B `111 chars sha=7e6229b260f6`.
* GPU journal clean over the gate windows; `gate-optional-build.sh` SKIP (0 optional artifacts).

## Adaptations recorded

Line-ownership fold: `0000` + `0006` + `0008` + `0011` (no block added/renumbered/retired).
Added gate 79 `scripts/gate-moe-nonid-glu.sh` (`DIAGNOSTIC.md` §1.2, `scripts/README.md`,
`MANIFESTS.md`).  Fixed `scripts/gate-host-pool.sh`'s `pinlate` per-table-ring non-vacuity branch
(the latch line + pre-latch pool fills are the HARD checks; 0 `FAILED fills` with
`MOE_HOST_POOL_SHARED_BOUNCE=0` is a valid arm — old binary read the same shape and failed the old
branch too).  Submission archived under `archive/work/pr-629-moe-nonid-glu-decode-fusion-r619/`.
