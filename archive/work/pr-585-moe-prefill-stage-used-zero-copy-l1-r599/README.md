# archive/work/pr-585-moe-prefill-stage-used-zero-copy-l1-r599

**Status: PROMOTED in r599 (2026-12-22), folded into existing blocks `0006` + `0012`, register `@zhq445078388`.**
Archived submission record for contributor PR #585 (two patches); the shipped code is in
`patches/0006-rdna-boosts-block-0006-the-MoE-family-MMB-quantized.patch` and
`patches/0012-rdna-boosts-block-0012-the-model-loader-graph-contex.patch`, the engineering facts are
`INVARIANTS.md` r599, and the dated narrative is `WORKLOG.md` 261222.033.

- `0001-ggml-cuda-whole-table-used-expert-prefill-staging-MO.patch` — whole-table used-expert prefill staging
  (`MOE_PREFILL_STAGE_USED`), folded into block `0012`.
- `0002-ggml-cuda-prefill-zero-copy-L1-hot-experts-in-MMQ-an.patch` — zero-copy L1 hot-expert serving for
  MMQ/MMB prefill (`MOE_PREFILL_ZERO_COPY_L1`), folded into blocks `0006` + `0012`.

Both patches were folded by line ownership, not applied standalone.  A collaborative review fix restored
`ensure_ordered()` before the hybrid zero-copy L1 head-zero/record path and is in the r599 chain.  See
`RESOLUTION.md`.
