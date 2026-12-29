# Glimmer campaign patches (WIP backups — never applied by the delivery)

These are WIP snapshots against the r686 tree (`~/llama.cpp` `rdna-boosts` @ `8ae973615`).
They are **not** delivery blocks and have no `release.json` row; a promoted fix must be folded
into an existing block with the delivery gates (see the campaign README).

| file | base | what it contains | status |
|---|---|---|---|
| `0001-mmq-few-q4k-2xint2-q8-cache.patch` | r686 | `mmq-few.cu`: Q4_K RDNA4 `2xint2` half-warp qs loader in `mmq_few_wmma_vec_dot_q45_K` + reuse of the existing `q8_1_cache` (layout 2) for the few-row WMMA `src1_q` quantisation.  Bit-identical (same arithmetic; only fewer loads and one shared quantise). | **candidate, safe** — measured +0.7 % reporter quick (97.63→98.55 t/s, f16 KV), op n=16 50.2→46.5 µs, n=9 57.4→45.7 µs |
| `2026-12-29-experimental-few3wide-vdr4-sampling.patch` | r686 | all session experiments: `0001` + few-row WMMA min-column clamp lowered 9→3 + RDNA4 Q4_K half-width launches routed through the wide kernel + RDNA4 Q4_K dense VDR-4 dot enabled by default + pure-greedy backend-sampling fast path and `set_logits` moved after the backend check. | **experimental only** — changes greedy text / breaks W=1..2 width purity; end-to-end +1.2 % over the safe patch in the reporter quick arm, not a promotion candidate as-is |
