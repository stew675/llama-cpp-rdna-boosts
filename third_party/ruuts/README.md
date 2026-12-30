# third_party/ruuts: the MIT notice for the few-row WMMA Q4_K `2xint2` loader and `q8_1_cache` reuse

`LICENSE` in this directory is a **verbatim copy** of ruuts' own file, taken from
<https://github.com/ruuts/muse-glimmer-1.5-r9700> at commit **`2ed2860f10df725c62417565d2d5531d8effba7b`**
(2026-12-29).  The author is Ruud Seydel (`Ruud Seydel <ruud@seydel.me>`).

| file | sha256 |
|---|---|
| `LICENSE` | `a4da021ae8d06dfc033057c2ccf3bdb202cc008432a34a8bb74af40d34ffd124` |

The licence is MIT ("Copyright (c) 2026 ruuts"), the same terms as the rest of the delivery, so nothing is
relicensed.  The copy is here so the provenance and the MIT copyright/permission notice travel with the code.

## What was used (r690, `archive/work/glimmer-30b-rdna4-opt/` promotion)

From ruuts' `patches/0001-rdna4-gfx1201-muse-glimmer-opt.patch`, the `ggml/src/ggml-cuda/mmq-few.cu` hunk in
`mmq_few_wmma_vec_dot_q45_K()` and the few-row `q8_1_cache` reuse around `ggml_cuda_mul_mat_q_few_wmma()`:

- the RDNA4 `2xint2` half-warp Q4_K `qs` loader (each half-warp reads the four of eight ints it uses per 32-byte
  `qs` chunk), adapted to keep the delivery's r661 `ggml_cuda_mul_small(C.x[v], ls)` scale multiply;
- routing the few-row WMMA `src1_q` quantisation through the context's existing `q8_1_cache` (`layout=2`).

The promoted code is folded into existing block `0016` (`mmq-few.cu` line ownership; block `0007` is the
few-row WMMA layer).  Credit row: `CONTRIBUTORS.md` (`@ruuts`, `register`).

## What was used (r695, `archive/work/q4kw-rdna4-general/` promotion)

The Path B layout-preserving Q4KW prefill derives from ruuts' `q4kw-rdna4.cuh` in the same
`ruuts/muse-glimmer-1.5-r9700` repository at the same pinned commit `2ed2860f10df725c62417565d2d5531d8effba7b`:
RDNA4 FP16-WMMA prefill reading the original `block_q4_K`/`block_q5_K`/`block_q6_K` layout directly (no
in-place repack, no INT32-WMMA decode), extended with Q5_K/Q6_K breadth, fused gate+up+SwiGLU and
same-`src1` multi-projection, the narrow-width performance guard, and the weighting fixture.  The delivery
adds `ggml/src/ggml-cuda/q4kw-rdna4.cuh` (block `0007`) with dispatch/norm seams in block `0012` and fusion
matchers in block `0016`; default ON on RDNA4 (`GGML_CUDA_Q4KW=0` kill switch).  Credit row: `CONTRIBUTORS.md`
(`@ruuts`, `register`).

## What was used (r696, gfx11 Q4KW prefill-only port)

The gfx11 (RDNA3/RDNA3.5) prefill-only Q4_K port added to the same `ggml/src/ggml-cuda/q4kw-rdna4.cuh` at r696
derives from the same pinned `ruuts/muse-glimmer-1.5-r9700` repository at commit
`2ed2860f10df725c62417565d2d5531d8effba7b`: the layout-preserving Path B FP16-WMMA prefill reading the original
`block_q4_K` layout directly (no repack), with gfx11 WMMA4 fragment helpers and Q4_K-only prefill kernels, opt-in
default OFF on gfx11 (`GGML_CUDA_Q4KW=1`).  The RDNA4 arm is unchanged.  Credit row: `CONTRIBUTORS.md` (`@ruuts`,
`register`); campaign record `wip/rdna4-to-rdna3/`.
