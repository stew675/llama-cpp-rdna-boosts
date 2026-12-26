# PR #661 -- Q8_1 cache offset-view key walk

Date: 2026-12-26.  Blocks `0000` (six of the seven sites + the new op case) and `0012` (the RDNA3_0
`x2_half` repacked-activation site).  Release `v20-9c6a37dab-r654`, tree
`0141444df7d464456b47c98cbd132e0107782031`.  No arithmetic change.

## Finding

`ggml_backend_cuda_context`'s Q8_1 activation cache keys a walk over `view_src` so that only offset-free views
may take the root's entry.  The pre-r654 walk was:

```cpp
const ggml_tensor * src1_key = src1;
while (src1_key->view_src != nullptr && src1->data == src1_key->data) {
    src1_key = src1_key->view_src;
}
```

On the first turn `src1_key == src1`, so the comparison is always true and the walk always takes one step.  A
view with an offset therefore ended keyed on its parent (the root), even though the arena is quantized from the
view's own data pointer.  Two offset views of one parent with the same row layout (`q8_1_rows_canon`) then shared
one entry, and the second `MUL_MAT` computed with the first's rows.

## Fix

Compare with the next tensor before stepping, in all seven sites (5 in `mmvq.cu`, 2 in `unary.cu`):

```cpp
while (src1_key->view_src != nullptr && src1->data == src1_key->view_src->data) {
    src1_key = src1_key->view_src;
}
```

Offset-free views still share the root's entry; an offset view gets its own.  `tests/test-backend-ops/gemm.cpp`
adds `test_mul_mat_offset_views` (`MUL_MAT_OFFSET_VIEWS`): one weight times two views of one computed parent
that differ only in their offset, in one graph (Q4_K/Q5_K/Q8_0; 1/2/4/8 rows; offsets 0/8 and 8/16).

## Measured (gfx1201 / ROCm 10.2 unless noted)

| arm | stock r653 | r654 |
|---|---|---|
| `test-backend-ops -o MUL_MAT_OFFSET_VIEWS` | **0/24** | **24/24** |
| `test-backend-ops -o MUL_MAT` | -- | **3796/3796** |
| `test-backend-ops --check-groups` | -- | **40637/40637** |
| `gate-prefill-logits.sh` canonical (Qwen3.8-27B Q8_0) | -- | **0.000000 / 100.000 %** |
| coherence Qwen3.5-4B Q8_0, 1 GPU / 3-GPU `-sm tensor` | `7e6229b260f6` | **111 chars `7e6229b260f6`** (both) |
| coherence gfx1100 (`fingon`) 9B Q8_0 | `0fcee4c7c9cb` | **116 chars `0fcee4c7c9cb`** |
| coherence gfx1151 (`halo`) 4B Q8_0 | `7e6229b260f6` | **111 chars `7e6229b260f6`** |

- Gate 82 `gate-q8-1-cache-lifetime.sh` PASS including the new offset-view arm (Qwen4-35B-A3B Q8_0 as the
  default model for this fleet: PPL `3.7064 +/- 0.39011`, two fresh CLI starts `c5ab6d894de5`, GPU journal
  clean).
- Whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); `test-backend-ops -o
  MUL_MAT_OFFSET_VIEWS` 24/24 on all three arches.
- `validate-set.sh` PASS; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` PASS;
  `check-shlib-symbols.sh` 16/16; `check-windows-portability.sh` / `check-windows-paths.sh` PASS;
  `build-containers.sh --check-module` covers every image architecture.

No model in the fleet was found to deliver an offset view as a `MUL_MAT` `src1`, so the fix is a latent
correctness repair with no visible symptom; the op case is the oracle.  The RDNA3_0-only `x2_half` site is
untested by that shape (the matrix is small), but the edit is the same condition and both other arches build,
cohere and run the new case.
