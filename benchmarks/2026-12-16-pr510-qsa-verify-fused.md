# PR #510 `qsa-verify-fused` — verification and performance (r543, 2026-12-16)

**Tree:** `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa` (`v20-8e821c729-r543`), folded into block `0012`.
**Box:** gfx1201 (3x R9700), Ryzen 9 9950X3D, ROCm 10.2; cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`).

## Exactness / purity

Qwen4-35B-A3B Q4_K_M, `--kv-attendance-pool on`, ctx 8192, `-b 4 -ub 4`, `ROCBLAS_USE_HIPBLASLT=0`:

| arm vs base | mean KLD | max | same top p |
|---|---|---|---|
| warp-per-row vs 256-thread (`GGML_CUDA_QSA_SCORE_WARP=0`) | 0.000000 | 0.000060 (run floor) | 100.000 % |
| derived cache on vs off (`GGML_CUDA_QSA_INDEXER_CACHE=0`) | 0.000000 | 0.000060 | 100.000 % |
| patched default vs per-op chain (`GGML_CUDA_QSA_INDEXER_SCORE=0`) | 0.000000 | 0.000060 | 100.000 % |
| baseline r542 vs patched r543, `-ub 4 / 8 / 256` | 0.000000 | 0.000060 / 0.000060 / 0.000059 | 100.000 % |

The submission's README expected arm (c) to read a small non-zero KLD (0.000015); here it read
bit-identical within the run floor.  `test-logits-width-probe` W=1..8 read `width_purity=PASS`,
`maxdiff_vs_W8=0` at P=2560 and the 2812 boundary arm on: Qwen4 Q4_K_M 1 GPU f16 and q8_0; Qwen4 Q8_0
3-GPU `-sm tensor` q8_0; and gfx1151 Qwen4 Q4_K_M q8_0.

Multi-sequence unified cache (`test-qsa-multiseq-purity`, `LLAMA_QSA_DENSE_DECODE_UNTIL=0`): S=2 W=1,
S=2 W=4, S=4 W=2, shared-prefix S=2 W=4 all read derived == mask == baseline bit-identical logits
(gfx1201 Qwen4 Q8_0; gfx1151 Qwen4 Q4_K_M).  The updated gate `scripts/gate-qsa-multiseq-purity.sh`
default run (now including 2x4 and 2x1) passed 21/21 checks, 0 HARD.

MTP rollback: greedy text identical across baseline/default/chain/cache-off/`QSA_SCORE_WARP=0` at
`--spec-draft-n-max` 3 and 7; 4-slot unified MTP server with 4 concurrent requests produced coherent
own-request answers with no cross-slot leakage or GPU faults.  gfx1100 Qwen4 IQ4_NL MTP sparse:
default == chain == cache-off (`060b4f489943`).

## Decode speed (delivery shapes)

- 2-GPU layer (`HIP_VISIBLE_DEVICES=0,2`), Qwen4 Q4_K_M, `--kv-attendance-pool on`, MTP n-max 3,
  ~57K-token prompt, 256 tokens, 3 interleaved rounds: baseline 83.2/84.0, patched 90.4/91.4 t/s
  (**+8.6/+8.9 %**), identical text (`b73854adc7d4` in the 57K prompt arm).
- 3-GPU `-sm tensor`, Qwen4 Q8_0, forced sparse, MTP n-max 3, ~8K prompt, 128 tokens:
  baseline 135.6 -> patched 146.4 t/s (**+7.9 %**), identical text `528 chars sha=070df858d7a9`.
- Prompt processing flat (within noise) on both arms.
