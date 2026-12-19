# PR #566 — resolved: FOLDED into blocks `0000` + `0001` + `0007` + `0012` + `0016` at r573

The submission (`wip/fix-h2d-stage-ring-slot-mmq-tail-r565/` in PR #566, `@zhq445078388`) was assessed and
**accepted** on its core diagnosis and fix, with two block-placement corrections by current r572 line ownership.

| what | where |
|---|---|
| block note | `patches/README.md` 261219.017 amendment + blocks `0000`/`0001`/`0007`/`0012`/`0016` |
| contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #566, `register`) |
| engineering facts | `INVARIANTS.md` r573 |
| release record | `WORKLOG.md` 261219.017 |

## What was submitted

Seven files, +128 / -44, SHA-256 `dadeaffc74f746086264a517a1084071e02522d0a136591b614e0bd1c6d0dede`
(verified byte-for-byte against the PR head):

- `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-backend.cpp`: query the target device buffer type's
  `get_alloc_size` for staged slices and packed pipeline entries; carry `tail_zero = alloc_bytes - copy_bytes`.
- `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.{cu,cuh}`: `stage_upload` /
  `stage_gather` take `tail_zero` and zero it on the copy stream before recording the done event, across the
  cache, pageable, plain H2D, pinned 2-D and 2-D compaction paths.
- `ggml/src/ggml-cuda/common-context.cuh`, `src/llama-context.cpp`: raise `H2D_STAGE_TAIL_RESERVE` and the
  slab transport unit headroom from 512 B to 2048 B.

## Assessment

The core defect and fix are real and correct.  A staged quantized slice whose `ne[0] % MATRIX_ROW_PADDING != 0`
(e.g. Flash-Next `ffn_down_exps` `ne[0] = 640` split 256/384 under 2-device `-sm tensor`) has a target-device
allocation larger than `ggml_nbytes`; the H2D slot / packed entry must hold that padded size and zero the tail.
When `moe_cache_pass_view` serves the ring slot in place, `ggml_cuda_mul_mat_id` sets `src0c.buffer = nullptr`,
so the MMQ/MMVQ compute-buffer tail clear is skipped and stale slot bytes are exposed.  In the non-Meta pipeline
the entries were packed from raw `ggml_nbytes` with only 256-byte alignment, so a consumer's own padded clear could
overwrite the adjacent entry.  The fold keeps the submission's semantics exactly.

Two accuracy notes from review:

- The ring slot already received a 512 B internal slack from `h2d_stage_buffer`, which was large enough for the
  observed Q5_0/Q8_0 pads; the two necessary halves are therefore the explicit tail **zeroing** (B6a) and the
  per-entry / slab-unit **reserve** for packed entries and the 2048 B unit (B6b).  The submission's wording
  "under-allocated ring slots" is conservative rather than wrong, and the fix is robust for every quant type.
- On this Linux box (gfx1201, ROCm 10.2), the reporter's `Qwen3.8-Flash-Next UD-IQ4_XS` 2-GPU `-sm tensor
  -ncmoe 24 --moe-cache-mib 6144 -lme auto` arm read coherent 341-char greedy text `sha=760748e683b5` with zero
  `"!!!!"` both pre-fix and post-fix; the Windows silent collapse was not reproduced in that arm here.  The fix
  is carried on the audited code path, plus the contributor's Windows 11 / 2x R9700 arms.

## Block-placement correction

The submission named blocks `0000`/`0001`/`0012`/`0016`/`0019`.  In the r572 tree the changed lines also include
block `0007` (`ggml-backend-meta.cpp`'s `stage_buffer` call and `ggml-cuda-moe-cache-hooks.cu`'s
`h2d_stage_buffer(slot, total)` sizing), and the meta/hook call sites are split between `0000`, `0007` and `0012`;
block `0019` is not touched.  The fold lands in `0000` (Meta alloc-size helper, `llama_context` unit/log), `0001`
(CUDA hooks + `H2D_STAGE_TAIL_RESERVE`), `0007` (gather slot sizing), `0012` (iface contract, scheduler packing,
Meta stage_input loop, plain-upload fallback) and `0016` (`stage_chunk.tail_zero` field).  Closure stays 0;
block syntax stays 66 == ratchet; rung reconciliation 0 new.

## What the fold did

- Folded the hunks into blocks `0000` + `0001` + `0007` + `0012` + `0016`, replayed every later block strictly and
  verified the tip tree equals the r572 tree plus the submitted patch (all seven files byte-for-byte).
- Regenerated `patches/` and `rdna-boosts-all.patch`; `release.json` derived tip `555cd5804`, tree
  `afa8125ad6f5e2ac6a7a6c20522150be7c652f0c` (release `v20-c4b6890f8-r573`).
- Linux verification: whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, closure 0, syntax 66,
  rung 0 new, hub-header real code change); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16;
  `gate-prefill-logits.sh` PASS 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick` PASS 2/2
  `337 chars sha=bed4f0c88454`; `gate-stage-keepup.sh` PASS (A-G including the in-place tensor-split consume);
  `gate-host-pool.sh` 61/61 PASS; `gate-fit-staging.sh` PASS; `gate-two-lane-prefill.sh` 15/15 PASS;
  `test-backend-ops -o MUL_MAT_ID` 1617/1617; `test-arg-parser` OK; GPU journal clean.
