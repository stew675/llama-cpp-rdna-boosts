# Issue #669: split-after-down and STEP3 stage-first prefill fixes (r664)

**Date** 2026-12-27.  **Tree** `5387577617c48b9819f453cb226ede5f13277d10` (release `v20-9c6a37dab-r664`,
derived tip `1bc750ab7`).  **Hardware** gfx1201 1 x R9700, ROCm 10.2, Ryzen 7 9800X3D, PCIe 5 x16 (~50 GB/s
calibrated link).  The reporter's box is PCIe 4 x16 (~25 GB/s) with a 5800XT.

## What landed

Scheduler-only, exact fixes in `ggml/src/ggml-backend.cpp`:
- **Block `0012`** -- `LLAMA_NEMOCHONK_STEP3` bit 0 (stage-first) only stages the first wide graph when it is at
  least 2048 tokens (`SCHED_STAGE_FIRST_MIN_TOKENS`); a short first prompt keeps the gather.  Bit 1 unchanged.
- **Block `0019`** -- `GGML_SCHED_SPLIT_AFTER_DOWN` identifies the down table by name (`ffn_down`) instead of
  `K > N`, and is active only when the staging pipeline is on and the host master is not pool-backed
  (`moe_cache_pool_backed() == false`), i.e. the pinned-master path it was tuned for.

## Reporter evidence (issue #669)

- NemoChonk UD-Q4_K_XL, 1 x R9700, `--host-experts pool`: 134k prompt r658 default 2095 t/s vs split off **2824 t/s**
  (~35 %); 15.2k 2310 vs 3149; 3.7k 1622 vs 2203.  Fixed cost per ubatch ~0.6-1 s.
- Flash-Next UD-IQ4_XS 444 tokens: r658 default 102 t/s vs STEP3 off **156 t/s** (~53 %).  At 13.9k split off
  1848 -> 2175 t/s (~18 %), the misidentified-down defect.
- Output text identical on every switch arm; decode unchanged.

## Local reproduction and fix (gfx1201, 1 x R9700)

Flash-Next IQ4_XS with the reporter's exact server config (`--host-experts pool -ncmoe 47 --override-tensor
'per_layer_token_embd.*=CPU' --spec-type draft-mtp --spec-draft-n-max 3`, shared Q4_K_M MTP head, mmproj on CPU,
`--fit off -c 262144 -np 2 --kv-unified -fa on -ctk/ctv q8_0 -b/-ub 8192 -t 16 --cache-ram 0 --lazy-mode on`,
`MOE_HOST_POOL_RAM_PCT=85 MOE_HOST_LIMIT_FRAC=85 MOE_GATHER_NSPLIT=4 ROCBLAS_USE_HIPBLASLT=1
GPU_MAX_HW_QUEUES=2 GGML_CUDA_SLAB_HEADROOM_MIB=2048`, `MOE_EXPERT_HEATMAP=load`), first request 58 tokens then
460 tokens, `/completion` with `n_predict=0`:

| arm | 58 tokens t/s | 460 tokens t/s |
|---|---:|---:|
| pre-fix default (r663 + issue not fixed) | 65.1 | 425.9 |
| pre-fix `LLAMA_NEMOCHONK_STEP3=0` | 73.6 | 552.4 |
| fixed default (r664) | **74.7** | **557.7** |

The fixed default gathers on the 460-token first graph and logs no `split-after-down prefetch` line on the
pool-backed compute graph (the pre-fix log split 94 down tables on Flash-Next because gate/up matched `K > N`;
the fixed name test is 47, and the pool-backed skip removes it from compute).  A pinned-master NemoChonk arm still
logs the 28 down splits.

NemoChonk UD-Q4_K_XL server 15.2k prompt, 2 reps, pre-fix default (same reporter config): **4079 / 4095 t/s**,
text-identical to STEP3 off.  The reporter's ~35 % NemoChonk split regression did not reproduce on this box's
PCIe 5 link (~50 GB/s vs the reporter's PCIe 4 ~25 GB/s), so the fix is the pool-backed split skip plus the
name-based down detection; the reporter's table is the evidence for the regression.

## Exactness and validation (tree `5387577617c48b9819f453cb226ede5f13277d10`, tip `1bc750ab7`)

- NemoChonk UD-Q4_K_XL (1 GPU, `--host-experts pool --n-cpu-moe 40`, prompt 3618 tokens, `-n 20 --seed 42
  --temp 0`, no `-lv`): default vs `LLAMA_NEMOCHONK_STEP3=0` both `109 chars sha=faa959fc2aed`.
- NemoChonk UD-Q4_K_XL pinned master: `GGML_SCHED_SPLIT_AFTER_DOWN=1` vs `=0` both
  `109 chars sha=faa959fc2aed`; pinned still logs `split-after-down prefetch: 28 down-table split(s) ... graph has
  86 splits`.
- Canonical `gate-prefill-logits.sh` (Qwen3.8-27B Q8_0, ctx 512 x 40, rocm-10.2 base): **mean KLD 0.000017 /
  same-top-p 99.922 % PASS**, journal clean.
- `scripts/validate-set.sh` PASS: strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within
  ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 0 debt, numeric register 63 rows.
- `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt).
- Whole-set `all` build rc 0 at the release tree on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); coherence
  Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (gfx1201 1 GPU, gfx1151 4B `7e6229b260f6`), gfx1100 9B
  `116 chars sha=0fcee4c7c9cb`.

Record: `WORKLOG.md` 261227.011; `INVARIANTS.md` r664; `patches/README.md` 261227.011; `CONTRIBUTORS.md` issue
#669 (`@DanoPTT`, `@briansp2020`); `DIAGNOSTIC.md` §70; `scripts/numeric-defaults.tsv`
`r656-nemochonk-step3-staging` / `r656-nemochonk-split-after-down`.
