# PR #684 resolution -- Q8_0 K/V tile loader converts int8 to f16 with v_perm on RDNA3/RDNA3.5/RDNA4 (r688, 2026-12-29)

**Outcome:** accepted and integrated into existing block `0000` (`ggml/src/ggml-cuda/fattn-tile.cuh`).  No block
added, renumbered or retired; no CLI option or `#define` added; one new environment variable
(`GGML_CUDA_FA_TILE_PERM`, default on, `=0` kill switch) catalogued in `DIAGNOSTIC.md` §8 and registered as an
exact row `r688-fa-tile-q8-vperm` in `scripts/numeric-defaults.tsv`.  The PR branch was merged into `main`
(`e4856a2a`) for the formal merged-PR acknowledgement, then the change was folded into block `0000` and the
submission directory moved whole here (no stub).

## What the PR proposed

One patch in `ggml/src/ggml-cuda/fattn-tile.cuh` (+63/-20).  On HIP RDNA3/RDNA4 targets, the Q8_0 K/V tile loader
replaces the element-by-element int8 -> f16 conversion (`ggml_cuda_fattn_dequantize_q8_0_chunk`) with a `v_perm_b32`
conversion (`fa_tile_q8_convert_perm`): XOR each quant byte with `0x80` and splice it under the constant byte
`0x64`, which reads as the exact f16 value `1024 + (q + 128)` (all int8 are exact in f16 and the range
1024..1279 has ulp 1), then one packed `__hsub2` of 1152 recovers `q` exactly for two values at once.  The same
constants and selector pattern already ship in the delivery's RDNA3_0 IQ4_NL loader (`fattn-common.cuh`).  A new
`bool c_perm` template parameter threads through `flash_attn_tile_load_tile_native`, `flash_attn_tile_iter_KQ`,
`flash_attn_tile_iter` and `flash_attn_tile`; a host-side `fattn_tile_kernel()` wrapper reads
`GGML_CUDA_FA_TILE_PERM` once per instantiation and selects the `c_perm=true` or `c_perm=false` kernel for Q8_0
types on HIP (so the Q8_0 tile kernels are compiled twice on HIP).  The helper and its call site are guarded
`#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))`; all other targets keep the existing conversion.
The PR's motivation: Q8_0 K/V decode/verify attention work.

## Independent assessment

**Exactness argument (confirmed).**  `b = (uint8_t)(q ^ 0x80) = q + 128`; the f16 word with low byte `b` and high
byte `0x64` is `0x64xx = 1024 + b = 1152 + q`, since `0x6400` is f16 1024 and the mantissa low byte is the unit
digit at exponent 10.  `1024..1279` are all exactly representable in f16, and subtracting `1152` in f16 is exact,
so `__hsub2` recovers `half(q)` bit-for-bit, identical to `make_half2(q0, q1)`; multiplying by the block scale
`d2` then has the same operands and the same rounding as before.

**Claims reproduce on gfx1201 (ROCm 10.2).**

- Speed (PR: +3.2 % on Qwen3-30B-A3B Q4_K_M, 1 GPU, q8_0 KV, tg128 @ 32K): reproduced on
  Qwen3-Coder-30B-A3B-Instruct-Q4_K_M, 1 GPU, q8_0 KV, `llama-bench -p 0 -n 128 -d 32768 -r 3 -t 8`, 3 interleaved
  pairs of one build: `GGML_CUDA_FA_TILE_PERM=0` off **94.48 / 94.82 / 94.68 t/s**, default on **96.97 / 97.50 /
  97.71 t/s** -> **+2.9 %**.  The PR's 4K (+0.7 %, within spread) and Qwen3.6 (neutral) rows were not re-run.
- Bit-identity: prefill-logit A/B vs `GGML_CUDA_FA_TILE_PERM=0` (`gate-prefill-logits.sh --record --ab
  "GGML_CUDA_FA_TILE_PERM=0" --model Qwen3.6-35B-A3B-UD-Q4_K_M --kv q8_0 --ctx 512 --chunks 8 --ub 8 --pin
  ROCBLAS_USE_HIPBLASLT=0`) reads **0.000000 / 100.000 %** (base PPL 6.2162).  Same-seed greedy text identical on
  Qwen3.5-4B Q8_0 q8_0 KV (100 tokens) and Qwen3.6-35B-A3B UD-Q4_K_M q8_0 KV at a 14K-token prompt (64 tokens).
  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`
  on 1-GPU layer and 3-GPU tensor.
- Op matrix: `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` **8185/8185** in both the default and
  `GGML_CUDA_FA_TILE_PERM=0` arms (includes 879 Q8_0 cases, 79 of them sparse `n_kv_max > 0`).

**Gap closed (PR ran gfx1201 only, compiled gfx1100 only).**  `RDNA3` is defined for `__GFX11__`, so the path is
also active on RDNA3.5/gfx1151 (the PR text says RDNA3/RDNA4); both other delivery arches were built at tree
`7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae` and validated:

| arch | box | FLASH_ATTN_EXT full | q8_0 subset on/off | KLD A/B ub8 q8_0 | 35B q8_0 text | coherence |
|---|---|---:|---|---|---|---|
| gfx1201 | soar | 8185/8185 both arms | (in full) | 0.000000 / 100.000 % (base PPL 6.2162) | `787 chars 22eb4bc39cd1` equal | 4B `111 chars 7e6229b260f6` |
| gfx1100 | fingon | 8121/8121 | 876/876 both arms | -0.000000 / 100.000 % (base PPL 6.2108) | `787 chars 22eb4bc39cd1` equal | 9B `116 chars 0fcee4c7c9cb` |
| gfx1151 | halo | 8121/8121 | 876/876 both arms | -0.000000 / 100.000 % (base PPL 6.2168) | `787 chars 22eb4bc39cd1` equal | 4B `111 chars 7e6229b260f6` |

**Findings / adaptations:** (1) scope documented as RDNA3/RDNA3.5/RDNA4 because `RDNA3` covers `__GFX11__`
including gfx1151; RDNA2/CDNA/RDNA4_M and NVIDIA keep the old conversion.  (2) On non-RDNA3/4 HIP targets
`fattn_tile_kernel()` still instantiates the duplicate `c_perm=true` Q8_0 kernel (its inner `#if` compiles out the
new conversion there, so device code is identical); compile-time only, left unmodified so the shipped tree is the
validated contributor code.  (3) The kill switch is kept even though it doubles Q8_0 tile-kernel instantiation on
HIP (the contributor offered to drop it): the default-on exact numeric policy requires a kill switch and its
exact-fallback oracle.  (4) No new op-matrix cases were needed: the existing dense and sparse Q8_0 cases cover
both loader call paths; the numeric row, docs and benchmark record were added instead.  (5) MTP Protocol A
(`Qwen3.6-35B-A3B UD-Q4_K_M`, 1 GPU, `-n 3000`, bf16 KV, `draft-mtp n3` vs none) `none == draft-mtp` on all four
axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance
0.75801 / 0.71993 / 0.87874 / 0.99462) and `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0.

## Integration

PR merged into `main` (`e4856a2a`) for the formal merged-PR acknowledgement; submission archived whole here with
this `RESOLUTION.md` (no stub).  Change folded into block `0000` (`scripts/fold-into-blocks.py`, owner = last old
block touching `fattn-tile.cuh` = `0000`); every other rung tree preserved.  Patches regenerated
(`0000`..`0300` + net); `release.json` derived `v20-96585a55b-r688` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae`, tip `a466447e2`,
20 official + `0300` = 21 default blocks, 0 optional).

## Records

`patches/README.md` 261229.004; `DIAGNOSTIC.md` §8; `scripts/numeric-defaults.tsv` row `r688-fa-tile-q8-vperm`;
`INVARIANTS.md` r688; `GREEDY-PURITY.md` §144; `CONTRIBUTORS.md` PR #684; `MANIFESTS.md` verification row;
`benchmarks/2026-12-29-pr684-q8-tile-vperm.md`; `WORKLOG.md` 261229.004.
