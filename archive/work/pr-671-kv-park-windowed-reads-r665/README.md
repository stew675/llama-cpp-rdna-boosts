Thanks for taking #665 into r658. This is a small follow-up to it, for a case I didn't cover there.

**What happens.** `cells_move` reads through short gaps, but caps the read-ahead at twice the moved rows. When three or more slots generate side by side, each sequence's cells are spread thinly enough to exceed that cap. The move then goes back to one synchronous read per run of cells and tensor, with about one run per decode step. The next solo launch waits for all of them.

**The patch** drops the cap and bounds the buffer another way. Gaps of up to 256 cells are always read through, and one read covers at most `max(n, 4096)` rows, where `n` is the number of moved rows. The write side is unchanged.

**Measured on stock r665 vs r665 + this patch:** Flash-Next UD-IQ4_XS, 2x R9700, `-sm tensor --n-cpu-moe 24 -c 131072 -np 4 -kvu`, q8_0 KV, MTP n-max 3. Four slots generate at once, then slot 0 continues alone (one run each):

| 4 slots x | | r665 | + patch |
|---|---|---|---|
| 1,000 tokens | solo turn (11 new tokens, 16 generated) | 2.27 s | 1.05 s |
| | of which compaction | 1.09 s | 0.01 s |
| 4,000 tokens | solo turn | 6.38 s | 1.83 s |
| | of which compaction | 4.36 s | 0.04 s |

"Compaction" is the time from the preceding log line to the last `seq_compact: ... compacted to` line, so it is an upper bound.

**Checks**
- `gate-park-idle-slots.sh` passes on the patched build (2 GPUs, `NCMOE=24`, UD-IQ4_XS), including the post-concurrency compaction.
- On r658 with the same change, I hashed every K/V row of the sequence before and after each move with a test-only checker (not in the patch). No mismatches.
- It moves cells only, so no arithmetic changes. 0 GPU faults.

**Worth knowing**
- The read buffer now holds one window instead of all ranges together, so it is at most `max(n, 4096)` rows of the largest KV tensor.
- The timing build also carried the other three patches I'm sending today. None of them touches this path.
- Only `-sm tensor` was tested.

Diff: 1 file, +26 / -50. No new settings. Logs and the reproducer are in `logs/`. Nothing urgent on our side.
