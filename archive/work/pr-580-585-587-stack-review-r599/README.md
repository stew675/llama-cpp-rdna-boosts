# archive/work/pr-580-585-587-stack-review-r599

Review/promotion handover for the linked MoE prefill stack (contributor PRs #580 -> #585 -> #587), archived
when the stack was promoted in r599 (2026-12-22).

- `HANDOVER.md` — the mid-flight handover from the review session (historical state; paths under `wip/` are the
  locations at the time it was written).
- `fold-replay-planned.sh` — the corrected fold replay script used for the r599 chain.  It stages the manual
  `moe-expert-cache.h` edits before each commit, places the `keep_prefill_l1` header hunk in block `0012`, and
  preserves the final header declaration order so the folded tree equals the reviewed stack tree.

The three PR records are in the sibling directories `pr-580-moe-prefill-span-parallel-r599/`,
`pr-585-moe-prefill-stage-used-zero-copy-l1-r599/` and `pr-587-moe-prefill-gather-delegate-r599/`.
