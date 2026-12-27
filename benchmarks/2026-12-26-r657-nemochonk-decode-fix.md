# NemoChonk deep-context decode cliff fix in `v20-9c6a37dab-r657`

**Date:** 2026-12-26.  **Box:** two AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB each, `HIP_VISIBLE_DEVICES=0,2`),
Ryzen 7 9800X3D, ROCm 10.2, `~/llama.cpp/build-rocm`.  **Model:**
`/llm/models/Qwen4/35B-A3B/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (49.70 GiB, 95.19 B,
`-sm tensor`, `-ctk/-ctv q8_0`, `-fa auto`, `-lm dio`).

## Defects (both delivery-introduced in r656, not upstream)

1. **Fused filtered indexer collapses at decode width.**  `src/models/nemochonk.cpp::build_indexer_top_k`
   used `GGML_OP_LIGHTNING_INDEXER_TOPK` whenever `LLAMA_NEMOCHONK_FILTERED_INDEXER` was on.  That op's
   sample/filter kernels launch `ceil(n_tokens / 8)` blocks (one warp per token row), so at decode
   (`n_tokens = 1`) it ran one block per DSA layer scanning the whole KV cache serially.  Isolation at
   `d=65536`: default **19.3 t/s**, `LLAMA_NEMOCHONK_FILTERED_INDEXER=0` **61.4 t/s**.
2. **Decode attention ignored the top-k selection.**  `src/llama-graph.cpp::build_attn` took the direct
   sparse branch for every width, setting `sparse_topk` with no top-k mask.  At `n_tokens <= 8` the q8_0
   KV cache dispatches to the dense tile kernel, which cannot consume `sparse_topk` (the RDNA4 sparse MMA
   instances require `ncols >= 16`), so decode attended with only the packed causal mask.  The dense
   reference (`LLAMA_NEMOCHONK_SPARSE_ATTN=0`) at 8K had matched the intended top-k dense-mask path.

## Fix (block `0012`, two source hunks, no new env/option/block)

- `build_indexer_top_k`: use the fused filtered op only for prefill widths (`tokens >= 64`); narrow
  batches (decode, MTP verify, short ubatch tails) use the dense reference `ggml_lightning_indexer` +
  `ggml_top_k`, where the `[n_kv, tokens]` score matrix is negligible (and for `n_tokens = 1` the decode
  path is the pre-promotion dense path).
- `build_attn`: take the no-mask sparse direct path only for `n_tokens > 8`; decode/verify widths build
  `build_top_k_mask(mask, top_k, il)` (the existing else-branch fallback) and clear `attn_sparse_topk`.

## Decode depth sweep

`llama-bench -m MODEL -p 0 -n 64 -d <depth> -r 1 -ngl 99 -sm tensor -mg 0 -fa auto -ctk q8_0 -ctv q8_0
-b 4096 -ub 4096 -lm dio`, production default (no pin), one GPU job at a time:

| depth | before (r656 default) | after (r657) |
|---:|---:|---:|
| 0 | 80.5 t/s | 84.3 t/s |
| 16384 | 41.1 t/s | 68.5 t/s |
| 65536 | 19.6 t/s | **64.4 t/s** |
| 131072 | — | **57.1 t/s** |

Residual depth cost at 65K–131K is the dense decode indexer + generic top-k radix + dense-mask attention
(~1–2 ms/token); a native-q8_0 sparse decode attention path (width-pure) or decode-parallel filtered
indexer would be separate work.

## Oracles and validation

- **8K pinned greedy text** (`prompt-8192.txt`, `-n 16 --seed 42 --temp 0`, pinned
  `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): default = dense reference (`LLAMA_NEMOCHONK_SPARSE_ATTN=0`)
  = **89 chars `sha=d7202f8ede4d`**; plain decode = `--spec-type draft-mtp --spec-draft-n-max 3` =
  **89 chars `sha=d7202f8ede4d`** (verify width 4 uses the same dense top-k mask fallback).
- **Prefill logits unchanged vs r656**: base recorded from the r656 build and compared with r657 on
  NemoChonk MXFP4 2-device `-sm tensor`, `--kv q8_0 --ctx 512 --chunks 2 --ub 2048`, pinned
  `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`: **mean KLD -0.000000 / same-top-p 100.000 %**
  (1024 scored tokens, GPU journal clean).  Gate 74 `scripts/gate-nemochonk-tensor-split.sh`: **PASS**
  (3-device UD-Q8_K_XL plain/MTP `sha=7237543b6dda`, rollback clamp; 2-device UD-Q4_K_XL default/all-off
  `sha=7237543b6dda`, MTP-3 `sha=7c30b7613866`, all censuses and kill switches; Qwen3.8 Q6_K MTP-3
  `sha=d6b95785f1b4`; no GPU faults).
- **Server smoke**: `llama-server` with the exact `runme` flags (2 devices tensor, q8_0 KV, 131K context,
  unified KV, checkpoints, cache-ram 0) starts, `/health` ok, `/v1/chat/completions` answers 8 tokens,
  clean journal.
- **Set checks**: `scripts/validate-set.sh` PASS (strict 21/21, tree
  `8a2ff8c941a86ca008bf43b49a8503e7f63ff2be`, rung 0 unexplained / 4 allowed rows, closure 17 within 32,
  block syntax 73 within 76, hub churn OK, credit 0 debt, numeric register 62 rows);
  `check-rung-file-sets.py` 0 unexplained (0 loss/gone/shrunk, 0 new); `check-gen-docs.sh`,
  `check-shlib-symbols.sh` (16/16), `check-windows-paths.sh`, `check-windows-portability.sh`,
  `check-credit.sh` PASS; coherence Qwen3.5-4B `100 chars sha=1c5d32ac537d`.
- **Provenance/placement**: both defects came from the r656 NemoChonk campaign promotion (block `0012`
  lines); the upstream base `9c6a37dab` has no `sparse_topk` / `lightning-indexer-topk` code.  Both hunks
  fold into block `0012` (it owns the graph wiring and both source lines).  No new block, renumbering,
  env var, CLI option, define, numeric register row or TODO entry.

## Release

`v20-9c6a37dab-r657`, base `9c6a37dab`, derived tip `ed9f71fc4`, tree
`8a2ff8c941a86ca008bf43b49a8503e7f63ff2be`, 20 official + 1 temporary = 21 default blocks.
Records: `WORKLOG.md` 261226.026, `patches/README.md` 261226.026, `INVARIANTS.md` r657,
`DIAGNOSTIC.md`/`ENVIRONMENT.md` §70.
