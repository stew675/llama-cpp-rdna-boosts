# PR #678 resolution -- RDNA3_0 Q4_K `x2_half` floor lowered at 8 columns only (r678, 2026-12-28)

**Outcome:** accepted and integrated into existing block `0007` (`ggml/src/ggml-cuda/mmvq.cu`,
`mmvq_use_x2_half`), with one adaptation: the lower 27M-weight floor applies at **8 columns only**; the 7-column
path keeps the existing 48M `mmvq_q4k_wide_large` floor.  No block added, renumbered or retired; no new
environment variable, CLI option, `#define`, numeric policy knob or arithmetic change.  The PR branch was merged
into `main` (`6bc88737`) for the formal merged-PR acknowledgement, then the change was folded into block `0007`
(line ownership of `mmvq_use_x2_half` / `mmvq.cu`) and the submission directory moved whole here (no stub).

## What the PR proposed and what landed

The submission lowers `mmvq_use_x2_half`'s size floor from `mmvq_q4k_wide_large` (`ncols * nrows >= 48M`) to
`ncols * nrows >= 27M` for 7 and 8 columns, so Muse Glimmer 1.5 30B's 27.3M-weight attention projections
(6656x4096 and 4096x6656) take the repacked-activation `block_q8_1x2_half` kernel instead of `mmvq_q4k_wide`.
The kernel is unchanged and bit-identical (same operations in the same order).

Independent gfx1100 (7900 XTX) sweep, stock r677 vs the proposed 27M-at-7-and-8 change, repacking included
(us per matrix multiply, >256 MB weights cycled so no 96 MB cache residue; the shape's two runs agreed within
0.3 us; output hashes identical on every shape):

| K x rows | weights | 8 cols stock -> x2_half | 7 cols stock -> x2_half |
|---|---:|---|---|
| 4096 x 4096 | 16.8M | 24.81 -> 24.69 (inert, unchanged) | 23.50 -> 23.34 (inert, unchanged) |
| 5120 x 5120 | 26.2M | 34.99 -> 34.49 (inert, unchanged) | 31.93 -> 31.62 (inert, unchanged) |
| 6656 x 4096 | 27.3M | 37.99 -> 36.21 (-4.7 %) | 34.63 -> 34.30 (moved in PR; -1.0 %) |
| 4096 x 6656 | 27.3M | 35.68 -> 32.78 (-8.1 %) | 32.98 -> 31.99 (moved in PR; -3.0 %) |
| 6144 x 6144 | 37.7M | 46.58 -> 41.28 (-11.4 %) | 42.56 -> 40.37 (moved in PR; -5.1 %) |
| 8192 x 5120 | 41.9M | 51.75 -> 50.56 (-2.3 %) | 47.49 -> **49.57 (+4.4 %)** |
| 6656 x 8192 | 54.5M | 55.93 -> 55.80 (already >= 48M) | 54.09 -> 53.96 (already >= 48M) |

The PR disclosed the 8192x5120 7-token loss (+4-6 %, reproduced as +4.4 % here).  To avoid a measured regression
in the newly eligible band, the accepted change keeps the 48M floor at 7 columns and applies the 27M floor only
at 8 columns:

```cpp
mmvq_q4k_wide_shape(ncols, nrows, (int) src1->ne[1]) &&
(mmvq_q4k_wide_large(ncols, nrows) || (src1->ne[1] == 8 && ncols * nrows >= 27000000)) && nrows % 4 == 0 &&
```

With that adaptation, 7-column behavior is byte-for-byte the previous policy (no 8192x5120 regression) and every
8-column win above is kept.  Output hashes are identical at every shape for both arms.

## Independent assessment of the PR's claims (gfx1100 / ROCm 10.2 unless noted)

The PR's claims reproduce:

- **Per-kernel sweep:** 27M weights at 8 columns are **-4.7 / -8.1 %**, 37.7M **-11.4 %**, 41.9M **-2.3 %**
  (vs the PR's -3 / -7 / -11 / -2 % on ROCm 10.1).  Shapes below 27M stay on `wide`.
- **Decode:** Glimmer 1.5 30B UD-Q4_K_XL + DFlash-2 Q4_K_M, `--spec-type draft-dflash2 --spec-draft-n-max 7`,
  q8_0 KV, 3 prompts x 300 tokens x 2 runs, stock r677 vs the adapted change:
  code-python 236.3/236.1 -> 239.8/239.7 t/s (+1.5 %), reasoning 237.0/236.9 -> 240.2/240.7 (+1.5 %),
  code-reasoning-mixed 181.2/181.3 -> 183.0/183.4 (+1.1 %); the PR reported +1.3 % over six 400-token replies.
- **Batched verify width:** `llama-batched-bench` on Glimmer Q4_K_XL, q8_0 KV, `-npp 16 -ntg 32 -npl 1,4,8`,
  default vs `GGML_CUDA_MMVQ_X2_HALF=0`: TG 1/4/8 prompts 58.67/220.16/363.22 vs 58.71/220.56/334.06 t/s
  (B=8 **+8.7 %**, B=1/B=4 flat).
- **Exactness:** Glimmer prefill-logit A/B vs `GGML_CUDA_MMVQ_X2_HALF=0` (`--ctx 64 --chunks 4 --ub 8`, pin
  `ROCBLAS_USE_HIPBLASLT=0`) reads **-0.000000 / 100.000 %**; canonical `gate-prefill-logits.sh` (gfx1201)
  **0.000000 / 100.000 %**; gate 85 width probe P=4096 identical arm hashes, `MUL_MAT q4_K` / derived
  `FLASH_ATTN_EXT` op subsets pass default and all-switches-off, DFlash2 `n_max 15` text
  `9c7d38614880` identical on/off.
- **Gates:** gates 80 and 85 PASS on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`) (x2_half is inert on the
  non-RDNA3_0 boxes).  Full `test-backend-ops -o MUL_MAT` on gfx1201 **4126/4126**.  gfx1100 full `MUL_MAT`
  reads 4125/4126 with one **pre-existing, unrelated** BF16 `m=1,n=37,k=4,bs=[8,1],nr=[1,3]` failure
  (`ERR = 2.109`); it reproduces on stock r677 with only `mmvq.cu` reverted and is filed as `TODO` #506.
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor; gfx1151 4B and 9B
  `7e6229b260f6`/`0fcee4c7c9cb`, gfx1100 9B `0fcee4c7c9cb`), `validate-set.sh`, `check-gen-docs.sh`,
  `check-credit.sh`, `check-shlib-symbols.sh` 16/16, `check-offline-tests.sh`, Windows/header/macro/hygiene
  lints, `check-rung-file-sets.py`, `build-containers.sh --check-module` and `gate-optional-build.sh` SKIP.

## Placement and records

Block `0007` only (commit message carries the r678 note); patches `0007`..`0300` and `rdna-boosts-all.patch`
regenerated; `release.json` derived (`v20-96585a55b-r678`, tree `143be6d643b8bca6df0fe7140f0cb9b96f9e9de5`,
derived tip `cc27ff39a`).  Records: `WORKLOG.md` 261228.003, `patches/README.md` 261228.003, `INVARIANTS.md`
r678, `CONTRIBUTORS.md` PR #678, `scripts/numeric-defaults.tsv` `r640-mmvq-x2-half` updated, `MANIFESTS.md`
gate 85 row, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §67, `benchmarks/2026-12-28-pr678-q4k-x2half-27m.md`,
`benchmarks/README.md`, `wip/CAMPAIGNS.md`, `TODO.md` #506.
