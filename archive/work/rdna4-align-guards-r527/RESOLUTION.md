# PR #526 — resolved: PROMOTED into block `0006` at r528

The submission (`wip/rdna4-align-guards-r527/` in PR #526, `@zhq445078388`) was assessed, **accepted with
corrections**, and folded at release `v19-8e821c729-r528` (`base 8e821c729`, default tree
`b86a93f3a3385b60e1a1de45e2f3781c08392f52`, canonical tip `aaf5f0e64`).

| what | where |
|---|---|
| the block note | `patches/README.md` 261215.001 amendment + block `0006` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #526, `register`) |
| the engineering facts | `INVARIANTS.md` r528 |
| the optional re-cut | `optional/two-lane-prefill/README.md` |

## What was submitted

A two-file patch (`ggml/src/ggml-cuda/mmb.cu`, `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu`, `+58 / -7`) adding
base-pointer alignment guards to the RDNA4 MMB / routed-expert admission predicates, plus a `wip/` README with
the audit and Windows/gfx1201 arms.  The submitted patch file is preserved beside this file as
`.AS-SUBMITTED`; its sha256 (`f1b3273152...`) and the resulting r527 patched tree (`0cf55bed0c...`) reproduce
the submission's claims exactly.

## Assessment

The premise is valid and the submission is clean on aligned tensors: the kernels dereference weight blocks
through `uint4` / `int4` / `uint2` / `uint32_t` / `uint16_t` (and `src1` through `float4`) while the predicates
did not check the base pointer, so a misaligned view (an arbitrary-offset `ggml_view_*`) could reach an
unaligned vector load.  On this tree every checkable claim reproduced (gfx1201, ROCm 10.2, Linux):

- whole-set `all` build clean; `test-backend-ops -b ROCm0 -o MUL_MAT_ID` **1527/1527**; `MUL_MAT` `type_a=q8_0`
  **127/127**; `MUL_MAT` `type_a=q4_K` with `GGML_CUDA_MMB_I8=1` **159/159** (census `gemms=1 dense=1(q4k=1)`) and
  with `GGML_CUDA_MMB_FP8=1` **158/159** — the expected E4M3 NMSE `0.001336 > 0.0005` on `128x256x4096` (census
  `gemms=1`).
- `gate-mmb-fp8.sh --skip-kld` **PASS** (default `108 chars sha=97799798a6b1`; `FP8=1` `gemms=1191 glu_pairs=189`,
  `MMB=0` restore, short prompt inert, 2/2 and 3/3-rank census; non-RDNA4 arm OWED as printed).
- `gate-mmb-i8.sh --skip-kld` **PASS** (14 passed / 0 failed / 4 skipped; default `sha=f89b858b7fbd`, `I8=1`
  `gemms=397 glu_pairs=63`, multi-GPU text identity, short prompt inert).
- coherence `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
  Qwen3.6-35B-A3B-UD-Q4_K_M prefill text `73 chars sha=86b7f9b5aa80` twice with
  `MOE_KQ_CENSUS int8=0 ... f16=156 f16_declined=0 f16_glu=78`; gfx1100/gfx1151 single-TU compiles of both
  changed TUs clean; GPU-fault scan clean.

## Two corrections folded

1. **`mmb_fp8_supported_mm()` checked `src1->data` at 4 B, but the activation conversion reads `float4`.**
   `mmb_cvt_f32_fp8_row_1pass_kernel` / `_2pass_kernel` cast `src1->data` to `const float4 *`, so the guard is
   16 B (the submission used 15u -> 3u).  The `mmb_i8` arm already used 16 B for the same reason.
2. **`mkqf_mul_mat_id()` / `mkqf_glu_shape_ok()` checked `dst`/`glu_dst` at 4 B, but the write-back is a
   `float4` store.**  The kernels take the vector store when `(stride_col_dst | i0) & 3 == 0`, which checks the
   stride and the row offset but not the base pointer; a 4-aligned base would still issue a misaligned `float4`
   store.  The guard is 16 B.

Minor prose inaccuracy, corrected in the record: the submission's kernel names `mmb_i8_fwht_act_kernel` and
`mkqf_f32_to_f16_*` are the tree's `mmb_i8_cvt_f32_fwht256_kernel`, `mmb_cvt_f32_fp8_row_*` and
`mkqf_rows_to_f16` / `mkqf_flat_to_f16`.

## What the fold did

- Folded into block `0006` only (both TUs' MMB / routed-expert code lives in that rung; no later block's hunk
  moved), with the block commit message carrying a PR #526 paragraph.  New default tree
  `b86a93f3a3385b60e1a1de45e2f3781c08392f52`; optional `0100` re-cut on it (sha256
  `305a2ea50b1009a9c72bd1846e98f3d930b43e7b4d2cfc81937f2829dd006cfa`, tree
  `0006c9ceef9f24698e34a8a147822120b3f898c8`).
- Non-RDNA4 runtime is inert by construction: the architecture check returns before the new guards in every
  predicate (`ggml_cuda_moe_kq_f16_glu_ok` / `mmb_*_supported_mm`), and both TUs compile clean for gfx1100 /
  gfx1151.  The contributor's Windows arms remain theirs.
