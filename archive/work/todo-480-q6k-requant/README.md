# todo-480-q6k-requant

**Status:** CLOSED at r551 (TODO #480 retired; overlapping accepted limitation #343 closed; no patch block changed and
therefore no new release); recorded 2026-12-17.
**Tree:** `9361097f5c14fa28a1c5788d1a18365171f092aa` (the r551 release tree; gate run with the updated
`scripts/gate-gdn-epi.sh` default).

## Model

The box had no GDN GGUF whose separate `ssm_alpha` / `ssm_beta` projections are a K-quant type accepted by
`mmvq_gdn_epi_type`.  The local Qwen3.6 UD-Q4_K_M file keeps all 60 of those tensors in F32.  Requantized with
llama.cpp's own `llama-quantize`:

```bash
./build-rocm/bin/llama-quantize --allow-requantize \
  /llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  /llm/models/Qwen3.6/35B-A3B/Q6_K/Qwen3.6-35B-A3B-UD-Q6_K-requant.gguf Q6_K 16
```

Result: `/llm/models/Qwen3.6/35B-A3B/Q6_K/Qwen3.6-35B-A3B-UD-Q6_K-requant.gguf`, 27,844 MiB, sha256
`86f19eead0d3446c7171cdf8e74f03eae13985958aa5fb3407a0dd3ce6e10c15`.  All 60 `ssm_alpha.weight` /
`ssm_beta.weight` tensors read **Q6_K** in the output GGUF.

Note: Unsloth's remote `Qwen3.6-35B-A3B-UD-Q6_K.gguf` was inspected by header range and also keeps all 60
`ssm_alpha`/`ssm_beta` tensors F32, so it would not have closed the arm without requantization.  Qwen4's merged
`ssm_beta_alpha` layout also cannot serve this separate-weight arm.

## Gate result

`scripts/gate-gdn-epi.sh` (default MODEL_Q now points at the Q6_K requant), run with
`GPU=0,1,2 GPU_MERGED=0,1,2`:

```text
f32    mechanism: gdn_epi: gate_beta decode f32 rows 32 K 2048 tokens 1 | verify f32 ... tokens 2
       -ub 2/4/8/512 both 22bfcf93c0ab
q4k    mechanism: gdn_epi: decode q6_K rows 32 K 2048 tokens 1 | verify q6_K ... tokens 2
       -ub 2/4/8/512 both 22bfcf93c0ab
merged mechanism: gdn_epi: gate_beta_merged decode q8_0 rows 64 K 2048 tokens 1 | verify q8_0 ... tokens 2
       -ub 2/4/8 both 7b80dfd7adfe; -ub 512 both 3a103f5f5502
PASS: every arm fires in decode and in the verify band and is bit-identical to its fused-off chain at every ubatch
```

GPU fault journal and arm logs clean.
