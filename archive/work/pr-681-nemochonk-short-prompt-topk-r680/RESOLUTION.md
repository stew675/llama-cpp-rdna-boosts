# PR #681 resolution -- NemoChonk prefill top-k list handed to FLASH_ATTN_EXT only where a kernel reads it (r683, 2026-12-28)

**Outcome:** accepted and integrated into existing block `0012` (`src/llama-graph.cpp`).  No block added,
renumbered or retired; no CLI option, env var, `#define` or default added.  The PR branch was merged into
`main` (`26c75ab0`) for the formal merged-PR acknowledgement, then adapted and folded; the submission
directory moved whole here (no stub).

## What the PR proposed

One patch on r680/r681 in `src/llama-graph.cpp`: the direct sparse top-k branch (`LLAMA_NEMOCHONK_SPARSE_ATTN=3`,
default) handed `top_k` to `FLASH_ATTN_EXT` without a dense top-k mask for every prefill-width batch (`n_tokens > 8`).
Only the RDNA4 head-256 sparse MMA kernel consumes that list (from 4096 cells and twice the list); any other kernel
ignores `src[GGML_FA_EXT_SRC_SPARSE_TOPK]` and attends to every visible cell, without an error.  On RDNA4 with
`-ub 1024` every longer prompt passes through the 2049..4095-cell range; on non-RDNA4 GPUs the selection was lost at
every depth above `top_k`.  The patch gated the direct branch on the RDNA4 head-256 eligibility
(`llama_dev_all_rdna4()`, head size 256, GQA ratio % 8, `n_kv >= max(4096, 2*n_top)`, flash attention, GPU KV
offload) and let every other shape build the dense top-k mask.

## Independent assessment (gfx1201, ROCm 10.2)

The claims reproduce exactly.  On Nano UD-Q4_K_XL, 2x R9700, `-sm tensor`, Q8_0 KV, `-ub 1024`, 5 chunks of 3584
tokens against `LLAMA_NEMOCHONK_SPARSE_ATTN=0` (base PPL 5.3633):

| arm | mean KLD | same top p |
|---|---:|---:|
| pre-fix tree (`aade4e40`) | 0.001356 | 98.392 % |
| fixed tree (`e9c1bce7`) | 0.000000 | 99.978 % |
| same-kernel `-ub 512` control | 0.001681 | 98.314 % |

Single-GPU `-ncmoe 40 -lme mirror` point used in gate 91 (`--ctx 3584 --chunks 1 --ub 1024`, base PPL 6.7977):
pre-fix 0.001276 / 98.437 %, fixed 0.000000 / 100.000 %.  Canonical Qwen3.8-27B Q8_0 prefill-logit point unchanged
(0.000000 / 100.000 %); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); gate 91
PASS with the new arm; gate-spec-purity PASS.

**Claim correction:** the PR text's "only the RDNA4 sparse kernel reads that list" is imprecise -- the HIP tile
sparse launcher and the CDNA/NVIDIA MMA sparse kernels also read `sparse_topk` when they are selected.  The RDNA4-
only condition is deliberately preserved (conservative and correct everywhere; the other sparse eligibilities are
unvalidated here and other-backend performance is out of scope), and the comment in the graph says so.

## What the delivery adapted

- `llama_dev_all_rdna4()` refuses `nullptr` and an empty meta device, and requires EVERY device of a meta layer to
  be RDNA4 (`llama_hint_device_rdna4` is any-of).
- `direct_sparse` mirrors the kernel's remaining guards: `k->ne[0] == 256`, `k->ne[1] > 0` before the mod,
  `mask->ne[0] == k->ne[2]`, `mask->ne[2] == 1`, `!hparams.attn_soft_cap`, `hparams.f_max_alibi_bias == 0`.
- Gate 91 (`scripts/gate-nemochonk-decode.sh`) gained the tight-threshold single-GPU short-prefill KLD arm
  (`--record --ab "LLAMA_NEMOCHONK_SPARSE_ATTN=0"` at `--max-kld 0.0005 --min-top-p 99.5`; stock limits 0.005 / 98.0
  would not have caught this defect); numeric register row `r683-nemochonk-sparse-short-prefill`; records in
  `INVARIANTS.md` r683, `patches/README.md` 261228.014, `CONTRIBUTORS.md` (PR #681, `register`), `WORKLOG.md`
  261228.014 and `benchmarks/2026-12-28-pr681-nemochonk-short-prefill.md`.
- Validation on the release tree `e9c1bce73f397600894c4fb2f53fe4bd39797a77` (derived tip `12ec5d1cd`): whole-set
  `all` build rc 0; `validate-set.sh` PASS (strict 21/21, closure 17 within 32, syntax 73 within 76, rung 0
  unexplained / 0 new, hub churn 0, credit 66 handles / 261 rows / 0 debt, numeric 72 rows); gate 91 PASS (43
  checks); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-spec-purity.sh --no-probe` PASS
  (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, four axes); coherence `7e6229b260f6` (1 GPU and 3-GPU tensor);
  `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS; cross-arch gfx1100/gfx1151
  whole-set builds rc 0, coherence 9B/4B anchors, and the NemoChonk short-prefill point on both (0.000000 / 100.000 %
  vs the sparse-off reference) recorded in `WORKLOG.md` 261228.015.
