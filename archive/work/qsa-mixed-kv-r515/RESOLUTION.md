# PR #519 — resolved: PROMOTED into block `0012` (+ block `0300` error line) at r526

The submission (`wip/qsa-mixed-kv-r515/` in PR #519, `@zhq445078388`) was assessed, **accepted with
corrections**, and folded at release `v19-8e821c729-r526` (`base 8e821c729`, default tree
`75fa909ec48800e66180fd51a787c78a68a9b6f6`, canonical tip `ac660891e`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261214.025 amendment + block `0012` |
| the docs corrected | `DIAGNOSTIC.md` §8 (`GGML_CUDA_FA_KV_MIXED`), `MANIFESTS.md` gate 7, `ENVIRONMENT.md` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #519, `register`) |
| the engineering facts | `INVARIANTS.md` r526 |
| the optional re-cut | `optional/two-lane-prefill/README.md` |

## What was submitted

A six-file patch (`fattn-qsa.cu`, `fattn-qsa3.cu`, `ggml.c`, `src/llama-context.cpp`, `src/models/qwen4exp.cpp`,
`tests/test-backend-ops.cpp`) plus `scripts/gate-mixed-kv.sh` and `wip/qsa-mixed-kv-r515/`: native mixed
K=`q8_0` / V=`q4_0|q5_1` in QSA VEC and QSA3 packed-block paths, `llama_kv_mixed_pair_supported()` probing
compiled device support so an uncompiled pair is refused at context creation, 20 new mixed `FLASH_ATTN_QSA`
op-matrix cases, and the qwen4exp gate arm converted from a refusal to a positive mixed-KV check.

## Assessment

Every checkable claim reproduced on gfx1201 / ROCm 10.2:

- Default 7-diagonal build: `test-backend-ops -o FLASH_ATTN_QSA` **53/53**; `q8_0/q4_0` and `q8_0/q5_1`
  are cleanly refused on Qwen3.8-27B and Qwen4-35B-A3B at context creation; `q8_0/q8_0` control runs.
- Mixed-pair build (`…;q8_0-q4_0;q8_0-q5_1`): `FLASH_ATTN_QSA` **53/53**; Qwen3.8-27B and Qwen4-35B-A3B
  accept both mixed pairs with zero `assigned to device CPU` at `-lv 2`; `GGML_CUDA_FA_KV_MIXED=0` is
  cleanly refused.  No `GGML_CUDA_FA_QUANTS` change is in the patch.
- Two corrections folded (all recorded in `INVARIANTS.md` r526):
  1. The direct V `q4_0`/`q5_1` QSA3 pack is **restricted to K=`q8_0`** (`qwen4exp.cpp`, `fattn-qsa3.cu`,
     `ggml.c`).  Production allowed it for any K while the submission's own test helper allowed it only for
     K=`q8_0`, silently changing the diagonal `q4_0/q4_0` and `q5_1/q5_1` qwen4exp prefill path from F16-cast V
     packs to direct packs with no oracle.
  2. The new `qsa_mixed()` gate arm grepped for the `resolve_fused_ops` device-mismatch line while running
     `llama-cli` at its default ERROR threshold, where that WARN is hidden (confirmed on unpatched r525:
     absent without `-lv`, present with `-lv 2`).  It now passes `-lv 2`.
- Docs made accurate: `DIAGNOSTIC.md` §8 (`GGML_CUDA_FA_KV_MIXED=0` now leaves the pair unsupported and the
  context gate refuses it; it is not the old "staging A/B" description), `MANIFESTS.md` gate 7 (the qwen4exp
  arm is now positive and `FLASH_ATTN_QSA` is an arm; the default-build refusal instrument remains
  `check-offline-tests.sh`), `ENVIRONMENT.md`.
- What remains the contributor's: Windows arms; the mixed real-model runs in their README were made together
  with the separate PR #520.  #519's QSA support is self-contained and was verified without #520.

## What the fold did

- Folded into block `0012` (which already carries the QSA template and the QSA graph/context seams) and the
  block `0300` mixed-form error line; blocks `0013`-`0300` replayed cleanly; no new block.  Default tree
  `75fa909ec48800e66180fd51a787c78a68a9b6f6`.
- Optional `0100` re-cut on the new default tree, strict `git am`: sha256
  `f90f4018dd21966a5b7f1ac4989ae65d42ad79bec1d234ac2860687c27577e34`, tree
  `4ccb96c10f287abb0d9de31d50223dc79ad4ed28`.
- `scripts/gate-mixed-kv.sh` carries the new `FLASH_ATTN_QSA` arm, the qwen4exp positive arm and the `-lv 2` fix.
