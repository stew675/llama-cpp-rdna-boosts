# Glimmer campaign patches (WIP backups — never applied by the delivery)

These are WIP snapshots against the r686 tree (`~/llama.cpp` `rdna-boosts` @ `8ae973615`).
They are **not** delivery blocks and have no `release.json` row; a promoted fix must be folded
into an existing block with the delivery gates (see the campaign README).

| file | base | what it contains | status |
|---|---|---|---|
| `0001-mmq-few-q4k-2xint2-q8-cache.patch` | r686 | `mmq-few.cu`: Q4_K RDNA4 `2xint2` half-warp qs loader in `mmq_few_wmma_vec_dot_q45_K` + reuse of the existing `q8_1_cache` (layout 2) for the few-row WMMA `src1_q` quantisation.  Bit-identical (same arithmetic; only fewer loads and one shared quantise). | **candidate, safe** — measured +0.7 % reporter quick (97.63→98.55 t/s, f16 KV), op n=16 50.2→46.5 µs, n=9 57.4→45.7 µs |
| `0002-mmq-few-multi-rdna4.patch` | r686 (independent of `0001`) | `mmq-few.cu`: enables the existing `GGML_CUDA_MMQ_FEW_MULTI` shared-launch fusion on RDNA4 (extends the supported-arch predicate from RDNA3_0-only to RDNA3_0 or RDNA4 using `ggml_cuda_rdna_few_waves()`), so neighbouring dense MUL_MATs sharing `src1` at 9..16 columns share one wide-kernel launch (`n=3` Q/K/V, `n=2` FFN gate/up). Rows are computed by the unchanged wide-kernel dot -> bit-identical. | **candidate, safe** — reporter quick f16 default 98.11 -> **99.09 t/s** (1281.63 ms, repeat 99.24); fixed-width `LLAMA_DFLASH2_P_CUM=0` 96.69/96.51 -> **98.56/98.46 t/s** (-26 ms); q8_0 fixed-width 89.56 -> **90.43 t/s**; greedy text identical (`02b981f1f8ed`), width probe PASS; pp9/pp16/pp512 parity (+0..1.4 %, no regression) |
| `2026-12-29-experimental-few3wide-vdr4-sampling.patch` | r686 | all session experiments: `0001` + few-row WMMA min-column clamp lowered 9→3 + RDNA4 Q4_K half-width launches routed through the wide kernel + RDNA4 Q4_K dense VDR-4 dot enabled by default + pure-greedy backend-sampling fast path and `set_logits` moved after the backend check. | **experimental only** — changes greedy text / breaks W=1..2 width purity; end-to-end +1.2 % over the safe patch in the reporter quick arm, not a promotion candidate as-is |
