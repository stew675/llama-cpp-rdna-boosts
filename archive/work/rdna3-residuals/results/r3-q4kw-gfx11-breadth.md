# R3 — Q4KW gfx11 breadth + `MMQ_FEW` loader gap — partial close 2026-12-30

Release tree `1174918da9fd52e1664c9b64548d4e37985e3d44` (`v20-96585a55b-r707`), build `41c967993`.

## R3b — routed / MoE Q4_K reach of the gfx11 Q4KW prefill path — CLOSED (unreachable by construction)

`ggml_cuda_q4kw_should_use()` is called only from the **dense** `ggml_cuda_mul_mat()` dispatch
(`ggml/src/ggml-cuda/mm.cu:1249`); routed experts are `MUL_MAT_ID` and go through
`ggml_cuda_mul_mat_id_mmb()` / routed MMQ, never `ggml_cuda_mul_mat()`.  The gfx11 arm is also Q4_K-only
(`rdna3 ? src0->type != GGML_TYPE_Q4_K`), so no other routed type is eligible either.

Measured (halo gfx1151, Qwen4-35B-A3B UD-Q4_K_M, ~700-token prompt at `-b/-ub 512` so the narrow-width
guard is satisfied — `ncols=512`, `grid_m*grid_n >= 64`, ≥85 % useful columns):
`GGML_CUDA_Q4KW=1 GGML_CUDA_Q4KW_CENSUS=1 GGML_CUDA_MMB_LOG=1 -lv 4`:
**0 `Q4KW CENSUS` lines** (the census is `GGML_LOG_INFO`-gated and only called from
`q4kw_census_note("mul_mat"/"swiglu"/"multi")`), while the routed census reads
`MMB_ROUTED_EXACT_CENSUS ... q4k/q5k ...` as expected.  A `-ub 1024` run with ~650 tokens hits the
narrow-width guard (`ncols * 100 < grid_n * tile_tokens * 85`) and logs nothing — not a reach signal; the
`-ub 512` arm is the valid one.
No code change: routed Q4_K stays on the routed MMB/MMQ path.  Closed as unreachable; closing R3b also
confirms the parent's Q4KW gfx11 win (+14.7..+16.5 % prefill on Glimmer, all-Q4_K dense) is a **dense-only**
feature.

## R3d — tile differences / historical note — CLOSED (documentation)

* The gfx1100 vs gfx1151 Q4KW tile differences were never split out; the gfx11 opt-in arm uses the shared
  narrow-width guard (`nrows * nunits >= 4096`, ≥85 % pad efficiency, ≥64 blocks, `ncols > 32`) measured on
  gfx1201 and shared by both gfx11 arches; no pack showed a gfx1100-vs-gfx1151 split worth a separate tile.
  It stays a documented note; the delivery's `patches/README.md` block `0007`/`0016` notes and the r696
  record are the reference.
* The old "RDNA4 repacked-decode re-measure" is **historical**: Path A (repack + WMMA decode) was retired at
  r700 (PR #690 declined, `-13.0 %` gfx1100 tg128); Path B (layout-preserving, `T <= 32` stock exact decode,
  prefill-only) is the shipped RDNA4 and gfx11-opt-in design.  No re-measure is owed.
* Credit/licensing (`third_party/ruuts/`, `CONTRIBUTORS.md`) and the multiple-of-16 weighted `MUL_MAT q4_K`
  fixture were closed at r696 (see the archived parent register).

## R3a — gfx11 Q5_K / Q6_K prefill breadth — SCOPED, DEFERRED (still open)

Dense-weight type census over the local packs (all shards, tensor table; `exps` = routed):

| pack | dense weights (non-`exps`) | routed |
|---|---|---|
| Glimmer 1.5 30B UD-Q4_K_XL | Q4_K 418 | — |
| Qwen4 UD-Q4_K_S | Q4_K 14, Q8_0 360, Q6_K 1, BF16/F32 | Q4_K 22 + IQ4_XS/Q2/Q3 |
| Qwen4 UD-Q4_K_M (halo) | **Q5_K 12**, Q8_0 80, F32/BF16 | Q4_K 48, Q5_K 54, Q6_K 8, IQ4_XS 16 |
| Qwen4 UD-Q4_K_XL | **Q5_K 14, Q6_K 1**, Q8_0 412 | Q4_K 48, Q5_K 51, Q6_K 24 |
| Qwen4 UD-IQ4_XS | **Q5_K 45, Q6_K 81**, Q8_0 302 | IQ4_XS 80, Q4_K 40, Q5_K 3 |
| Flash-Next UD-Q4_K_XL | Q8_0 297, BF16/F32 | Q4_K 55, Q5_1 27, Q5_K 2 |

The dense Q4_K Q4KW arm's win is on the all-Q4_K pack (Glimmer); on the other packs the dense weights are
predominantly Q8_0 (already on its own exact paths) or run the dense gfx11 exact MMB k-quant path
(`mmb_dense_kquant_i8_launch` serves dense Q5_K/Q6_K).  A Path-B Q5_K/Q6_K Q4KW kernel would need new
5/6-bit layout WMMA kernels + the fused gate/up and multi-projection matchers + the whole gate ladder for a
weight class with no pack where dense Q5_K/Q6_K dominates; no measured incentive exists.  **Deferred, not
ported** — no code, no env, no `TODO` (a promotion/port decision belongs to the maintainer).

## R3c — gfx1151 `MMQ_FEW` Q4_K `2xint2` half-warp loader gap — SCOPED, DEFERRED (still open)

The gfx12 `MMQ_FEW_WMMA_NE == 2` branch needs the full row in both half-warps on gfx11's mirrored fragment
layout and does not port as-is; the gfx1151 `MMQ_FEW_MULTI` admit (the other half of I8) shipped in r696 and
the parent's pp16 arm read flat/noise (`192-194 off vs 191 on t/s`, text identical).  No measured shape
benefits from a gfx11 `2xint2` half-warp loader, so it is deferred, not ported (no code change).
