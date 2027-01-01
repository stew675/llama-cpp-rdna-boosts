# third_party/citri-museglimmer15-rx7900xtx: the MIT notice for the Q4_K strips layout

`LICENSE` in this directory is a **verbatim copy** of kazuho's own file, taken from
<https://github.com/kazuho/citri-museglimmer15-rx7900xtx> at commit
**`9d65fd18b15502d0ac9dff7d1488824b51c57243`**.  The author is Kazuho Oku (`Copyright (c) 2026 Kazuho Oku`).

| file | sha256 |
|---|---|
| `LICENSE` | `471a972ec6972abc0394f05a0fa950009eff438ee462e2122f386337c5de01b3` |

The licence is MIT, the same terms as the rest of the delivery, so nothing is relicensed.  The copy is here so
the provenance and the MIT copyright/permission notice travel with the code.

## What was used (r730 / PR #715, `archive/work/pr-715-q4k-strips-r729/`)

The 16-row strip weight layout in `ggml/src/ggml-cuda/q4k-strips.cu` / `.cuh` (block `0012`) follows the
`muse_rows.comp` layout of `citri-museglimmer15-rx7900xtx`: a Q4_K matrix whose super-blocks each have one scale
and one min is repacked in place into strips of 16 rows, codes as `[G][block 8][row 16]` 16-byte blocks followed by
`[G][row 16]` `float2` `(d*scale, -dmin*min)` factors.  The kernels (`sudot4` for 1..8 tokens,
`v_wmma_i32_16x16x16_iu8` for 9..127, and the exact INT8-Q4_K tile loader from 128 tokens) are the delivery's own.
Credit rows: `CONTRIBUTORS.md` (`@kazuho` layout, `@briansp2020` PR #715, both `register`).
