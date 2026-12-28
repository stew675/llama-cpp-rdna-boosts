# PR #681 — NemoChonk prefill top-k sparse attention at the 2049..4095-cell window (r683, 2026-12-28)

**Outcome.** Accepted and integrated into block `0012` (`src/llama-graph.cpp`) with no block added, renumbered or
retired and no new env var, option or define.  Submission archived at
`archive/work/pr-681-nemochonk-short-prompt-topk-r680/` (with `RESOLUTION.md`); record
`WORKLOG.md` 261228.014, `patches/README.md` 261228.014, `INVARIANTS.md` r683.

## What the PR reported

- Prefill handed the top-k list to `FLASH_ATTN_EXT` without a dense top-k mask for every `n_tokens > 8`.  Only the
  RDNA4 sparse MMA kernel reads the list; any other kernel attends to every visible cell.
- On RDNA4 with `-ub 1024`, every longer prompt passes through the 2049..4095-cell range (where the sparse kernel's
  4096-cell floor is not met); other AMD GPUs lose the selection at every depth above `top_k` (from code reading).
- Nano UD-Q4_K_XL, 2x R9700, `-sm tensor`, Q8_0 KV, `-ub 1024`, 5 chunks of 3584 tokens, against r680 with
  `LLAMA_NEMOCHONK_SPARSE_ATTN=0`: mean KLD 0.001356 -> 0.000000, same top token 98.39 -> 99.98 %.
- Prefill speed unchanged (4162/4120 t/s at 31K, 3036/3037 at 130K, 2238/2250 at 253K).

## Independent reproduction (gfx1201, ROCm 10.2)

The point was recorded on r682 (tree `aade4e40`, the pre-fix tree) with the sparse-off reference arm, then compared
on the fixed tree (`e9c1bce73f397600894c4fb2f53fe4bd39797a77`):

| arm | mean KLD | same top p | base PPL |
|---|---:|---:|---:|
| pre-fix default vs `LLAMA_NEMOCHONK_SPARSE_ATTN=0` | **0.001356** | **98.392 %** | 5.3633 |
| fixed default vs `LLAMA_NEMOCHONK_SPARSE_ATTN=0` | **0.000000** | **99.978 %** | 5.3633 |
| same-kernel `-ub 512` control (sparse off) | 0.001681 | 98.314 % | 5.3683 |

Point: `gate-prefill-logits.sh --record --ab "LLAMA_NEMOCHONK_SPARSE_ATTN=0" --family-switch --model
/llm/models/NemoChonk/Nano-95B-A7B-Preview/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
--base-dir ~/.cache/rdna-boosts/nemochonk-prefill --kv q8_0 --ctx 3584 --chunks 5 --ub 1024 --control-ub 512
--device 0,2 --sm tensor --pin "MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0"`.

Single-GPU shape used by the new gate 91 arm (`-ncmoe 40 -lme mirror`, same model, `-kv q8_0 --ctx 3584 --chunks 1
--ub 1024`): pre-fix **0.001276 / 98.437 %** (base PPL 6.7977), fixed **0.000000 / 100.000 %**.  The gate asserts
the tight thresholds 0.0005 / 99.5 % so a regression fails while the stock limits (0.005 / 98.0 %) would not see it.

## Adaptation and claim corrections

- `direct_sparse` mirrors the RDNA4 head-256 sparse MMA kernel's full eligibility: all devices of the layer RDNA4
  (`llama_dev_all_rdna4()`, requiring every meta sub-device -- the existing `llama_hint_device_rdna4` is any),
  head size 256 (`k`/`q`/`v`), GQA ratio a multiple of 8, `n_kv >= max(4096, 2*n_top)`, no ALiBi/softcap, mask
  shape, `cparams.flash_attn` and `cparams.offload_kqv`; every other shape builds the dense top-k mask.
- The PR text's "only the RDNA4 kernel reads the list" is imprecise: the sparse tile launcher also reads
  `sparse_topk` when it runs (RDNA2/3/CDNA F16 at deep `n_kv`; NVIDIA/CDNA MMA sparse).  Those eligibility
  predicates are deliberately not mirrored -- the RDNA4-only gate is conservative and correct everywhere, and
  other-backend performance is out of scope.
- No contribution to speed or VRAM: correcting the selection only moves logits in the affected window; the graph's
  dense top-k mask costs a mask build in the 2049..4095-cell passes and on non-RDNA4 prefill (previously wrong).
