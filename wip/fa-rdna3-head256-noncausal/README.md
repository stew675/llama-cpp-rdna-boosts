# fa-rdna3-head256-noncausal: FLASH_ATTN_EXT WMMA is non-causal on RDNA3/RDNA3_5

**Status: OPEN, ROOT-CAUSED, fix decision pending (2026-12-21).**  Found while assessing PR #576 / #589 on
2026-12-21 (`fingon` gfx1100, `halo` gfx1151).  Not part of the delivery yet; no delivery patch has changed.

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

## Root cause (2026-12-21, gfx1100)

**gfx11 WMMA f16-accumulator signed-zero leak on partially masked key pairs, leaking the sign of a
masked V element into the previous even query row.**

Evidence, all reproducible on `fingon` (gfx1100, 27B GSQ-RCO IQ3_S, head 256, GQA 6, f16 KV):

1. With the PR #576 no-rollback probe (`LLAMA_TEST_RS_PROBE=1`, fresh context, `n=10`), the first
   full-attention layer's output rows are bit-identical between the toks and alt runs for rows `0..7`;
   row `8` changes only in heads `6` and `23`, and only in 10 of 6144 elements, by one f16 ULP
   (`0.000453` / `0.000983`).  The perturbation then grows across the 65 layers to the ~0.2 logit
   difference the probe reports.
2. Input isolation at that layer (`fa_iso`): changing only **Q row 9** or only **K cell 9** changes
   **nothing** in row 8; changing only **V cell 9** reproduces the row-8 change.  The change depends
   only on the **sign** of each V cell-9 element, not its magnitude: setting V9 to `0`, `+1`, `+100`
   gives one identical row-8 result; `-0`, `-1`, `-100` give another identical result.  With the tile
   kernel (`GGML_CUDA_FA_WMMA_256=0`), rows `0..8` are bit-identical across all V9 signs.
3. The existing `gfx11 signed-zero leak` workaround in `fattn-mma-f16.cuh` zeroes the V rows of keys
   masked (`-inf`) for **every query column of the block** (`dead`).  For a causal mask the diagonal
   key pair `(2m, 2m+1)` is not dead: key `2m+1` is masked for query `2m` but visible to query
   `2m+1` in the same tile.  Its P half2 for query `2m` is `(P[2m], +0.0)` (one live half, one zero
   half); the V half2 is `(V[2m], V[2m+1])`.  On gfx11 the f16-accumulator WMMA sums that half2
   inexactly: a *negative* masked V element (`+0.0 * V = -0.0`) perturbs the accumulator, while a
   positive V element (`+0.0`) does not.  Both halves zero (pairs past the diagonal) and both halves
   live do not leak, which is why only odd tokens leak into the previous even row.
4. This also explains why `test-backend-ops` passes its causal cases with NMSE `~8e-8`: the leak is a
   sub-ULP accumulator perturbation; the CPU-vs-GPU tolerance does not see it, while a deep hybrid
   model amplifies it across layers.  It is not a WMMA fragment-layout / `get_i`/`get_j` / key-pairing
   bug (swapping those is still wrong and breaks row 0).

A standalone single-FA-op reproducer is saved under [`repro/`](repro/README.md): it runs the dumped
model layer-0 Q/K/V through `ggml_flash_attn_ext` on gfx1100 with a causal mask and reproduces the
exact row-8 heads-6/23 ULP changes between `V9` toks and alt.

## Fix options

The WMMA V fragment is shared by all 16 query columns of a tile, so a masked key's V cannot be zeroed
per query row inside one WMMA.  The options are:

1. **Kernel fix preserving the head-256 WMMA prefill win (preferred):** handle the partially masked
   (causal diagonal) KV iteration without the f16-accumulator WMMA — e.g. a scalar/ALU half2 VKQ path
   for iterations whose mask has both visible and masked cells for some key pair, while full-live and
   fully-dead blocks keep WMMA.  Cost is confined to the diagonal iteration(s).  Needs a careful
   implementation in `fattn-mma-f16.cuh` and the full RDNA3/RDNA3_5 validation set.
2. **Temporary stand-down (safe, loses a documented win):** route heads > 128 back to the tile kernel
   on RDNA3/RDNA3_5 only (`GGML_CUDA_FA_WMMA_256`-style predicate in `fattn.cu`), keeping head <= 128
   WMMA.  **This is a maintainer decision** because it gives up the measured head-256 prefill win.
   Note the same partial-mask leak is latent for head <= 128 WMMA too (smaller model effect); option 2
   only removes the failing 27B head-256 case, and should be labelled as a temporary stand-down rather
   than a full correctness fix.
3. Broader: stand down RDNA3/RDNA3_5 WMMA entirely until option 1 is implemented.

**Decision (maintainer, 2026-12-21):** implement option 1 (the kernel fix preserving the head-256 WMMA
prefill win); do not take the option 2 stand-down.  Work continues in a fresh session.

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

The standalone single-op reproducer is in [`repro/`](repro/README.md).

## Effect on PR #576 / #589

`#589` test logic is sound; both PRs remain blocked only on this delivery bug (or on the fallback),
not on contributor work.  `#576` packaging as WIP for credit is accepted.
