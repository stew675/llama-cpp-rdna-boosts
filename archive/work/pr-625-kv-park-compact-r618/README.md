Thanks for the r540 solo-slot compaction (issue #538). It keeps long single-slot sessions tidy, and this builds directly on it.

Flagging in case it's useful: `compact_solo_slot()` runs on every request launch with unified KV. In the common case the sequence already sits in cells [0, n) in position order, but `can_compact`, `seq_compact` and the hybrid `attn_idx_in_step` each walk the `std::set` of (position, cell) pairs to find that out. That's about eight walks per launch on a hybrid model with an indexer cache, so it grows with context.

This patch adds `llama_kv_cells::seq_is_compact`. It checks the same layout in one pass over the cell arrays: every cell in [0, n) non-empty, holding only this sequence, positions strictly increasing. `can_compact` / `seq_compact` return early with the result the set walks would give, and `attn_idx_in_step` compares positions directly when both caches are compact. Any other layout takes the existing path; nothing moves or changes value.

Two related bits in `llama-memory-hybrid-idx.cpp`:
- When both caches are already compact, the hybrid `seq_compact` no longer marks every sequence stale and drops every derived pool watermark. That was regrouping the pool layout and refilling each derived pool from row 0 once per request.
- That launch-time drop had also been covering a restore case. `state_read` marked the restored sequence stale but kept derived pool rows computed from the cells' old contents, so `state_read` now drops them itself. With more than one slot, or without unified KV, nothing was covering it.

**Measured on stock r612 (6323788bf1) vs r612 + this commit:** Flash-Next UD-IQ4_XS, 2x R9700, `-sm tensor --n-cpu-moe 48 --host-experts pool -ub 2048`, MTP n-max 3 + ngram-mod. llbench prime-extend: 2048 new tokens on a cached prefix, 2 repeats after 1 warm-up. "Gap" is time to first token minus the server's prompt-eval time:

| depth | r612 | + patch |
|---|---|---|
| 128K | 65 / 69 ms | 24 / 23 ms |
| 245K | 119 / 118 ms | 36 / 38 ms |

0 faults. On our own build this has been in production since r551, with outputs unchanged across our validation suite. Diff: 4 files, +59 / −1. It applies cleanly on stock r618 (tree ec98f22db0c6), where the functions it touches are unchanged since r612; log in `logs/`.

Nothing urgent on our side. Happy to run any other configurations you'd like to see.
