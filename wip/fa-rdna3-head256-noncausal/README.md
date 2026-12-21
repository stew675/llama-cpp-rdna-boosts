# fa-rdna3-head256-noncausal: FLASH_ATTN_EXT head-256 WMMA is non-causal on RDNA3/RDNA3_5

**Status: OPEN, root cause narrowed, fix not yet written.**  Found while assessing PR #576 / #589 on
2026-12-21 (`fingon` gfx1100, `halo` gfx1151).  Not part of the delivery yet.

## The defect

The pre-existing RDNA3/RDNA3_5 FA WMMA path (`BEST_FATTN_KERNEL_MMA_F16`, `AMD_WMMA_256B_AVAILABLE`)
makes an earlier query row depend on a later token.  On gfx1100, Qwen3.8-27B GSQ-RCO IQ3_S (head 256,
GQA 6, f16 KV), a fresh-context no-rollback probe decoding `n` tokens with all logits and changing only
one token shows, for every `n >= 9`, the **odd token index `2k+1` leaking into row `2k`** (the previous
even row): `n=10 tok=3 -> row2`, `tok=5 -> row4`, ..., `tok=9 -> row8`; even tokens do not leak
backwards.  With the last token changed, the observed failures are `n=10,12,14,16` and every even
`n=20..64`, first differing row `n-2`.  Details:
- packed mask and derived mask both show it (`LLAMA_KQ_MASK_DERIVED=0` does not clear it);
- `GGML_CUDA_FA_WMMA_256=0` gives 0 at every width `2..64` (the tile kernel is causal);
- `-fa off` also clears `n=2..32` (larger widths have a separate non-FA issue);
- deterministic (`repeat: 0`), not a race or near-tie.

This is why `test-recurrent-state-depth` with `#589`'s same-width reference fails 40 cases on gfx1100
and gfx1151 even with `LLAMA_TEST_RS_EXACT_BAND=all`: the reference changes tail tokens and relies on
causality, which this kernel violates.  It is NOT the rollback code of #576/#589.

## Reproduce

On gfx1100/gfx1151, apply `#589` + `#576` 0001-0004 and the PR's probe patch
(`wip/ngram-v2-replay-r579` `commands/probe-print-only.diff`), build with `CCACHE_DISABLE=1 cmake --build
build-rocm --target test-recurrent-state-depth` (**ccache returned stale objects on a header touch in
this tree; disable it for kernel A/B**), then:

```
LLAMA_TEST_RS_PROBE=1 ./build-rocm/bin/test-recurrent-state-depth -m <27B head-256 GQA-6> -ngl 99 -c 512
# control:
LLAMA_TEST_RS_PROBE=1 GGML_CUDA_FA_WMMA_256=0 ./build-rocm/bin/test-recurrent-state-depth -m <model> -ngl 99 -c 512
```

## Where to look next

- `fattn-mma-f16.cuh` RDNA3 (`AMD_WMMA_256B_AVAILABLE`) path: `get_half2(KQ_C)` / VKQ
  `load_ldmatrix_trans_swizzled` key-pairing, `T_C_KQ`/`T_C_VKQ` `get_i`/`get_j` layouts, and the
  RDNA3 mask-add branch.  Swapping only `get_i`/`get_j` in the mask add is WRONG (row 0 breaks); the
  pair coupling points at the key-pair (even/odd) layout between KQ_C, V, and the half2 probability
  vector rather than the mask row index.
- Candidate safe fallback if a kernel fix is not ready: stand down WMMA for heads > 128 on RDNA3/RDNA3_5
  (keeps head<=128 WMMA; loses the documented head-256 prefill win).  Needs the maintainer's call.

## Effect on PR #576 / #589

`#589` test logic is sound; both PRs remain blocked only on this delivery bug (or on the fallback),
not on contributor work.  `#576` packaging as WIP for credit is accepted.
