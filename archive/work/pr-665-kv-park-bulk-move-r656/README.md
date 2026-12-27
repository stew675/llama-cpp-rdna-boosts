Thanks for `gate-park-idle-slots.sh`, and in particular for the post-concurrency phase you added for #538. It covers exactly the path this patch touches, which made it easy to check.

Flagging in case it's useful: when two slots overlap and one then continues alone, `seq_compact` can take a very long time, and every slot waits while it runs.

**What happens.** A short chat holds the low cells and a long one sits above it. When the short one ends, the long one's next tokens can land in the freed low cells, so its cells are no longer in position order. The next solo launch then takes the general-permutation branch, which moves one cell at a time. Each move is a synchronous copy per layer and K/V tensor, about 3.8 ms per cell for us with `-sm tensor`. On our r628-based server we saw two pauses of about 250 s with a ~65K-token chat in the slot. A stack sample from a later pause in the same run was in `compact_solo_slot` → `seq_compact` → `park_move`.

**The patch** adds `cells_move`: read a tensor's rows once, put them in order in host memory, write them back once. This is much like what a slot save and restore already does.
- `seq_compact` keeps the block moves when the layout is in order and needs at most 32 block copies. Otherwise it uses `cells_move`. Cells already in place at the start are left alone.
- `park_move` also uses `cells_move` when it would need more than 32 block copies (a long run moved by a short distance).
- The scratch cell is no longer needed, so the refusal when none is free is gone.

**Measured on stock r656 (tree a597a4b88d26) vs r656 + this patch:** Flash-Next UD-IQ4_XS, 2x R9700, `-sm tensor --n-cpu-moe 24 -c 131072 -np 4 -kvu`, q8_0 KV, MTP n-max 3, default idle-slot settings. A short chat overlaps a long one, then the long one continues alone:

| long chat | | r656 | + patch |
|---|---|---|---|
| ~18.7K tokens | first token of the solo turn | 73.3 / 73.2 s | 1.5 / 2.6 / 2.6 s |
| | of which compaction | 71.9 / 70.5 s | 0.07-0.08 s |
| ~75K tokens | first token of the solo turn | not run | 2.1 / 1.9 / 2.9 s |
| | of which compaction | not run | 0.41 s |

**Checks**
- `gate-park-idle-slots.sh` passes on the patched build (2 GPUs, `NCMOE=24`), including the post-concurrency compaction. That is with UD-IQ4_XS rather than your default model.
- For the timing runs, both builds carried a test-only checker (not in the patch). It hashes every K/V row of the sequence in position order, and all other live cells, before and after each compaction. No mismatch in 46 checked compactions with the patch. In the one case where both builds compacted the same 74,789-token chat, the resulting rows were identical. The checker adds some time to both columns.
- 0 GPU faults.

**Worth knowing**
- On a single GPU or `-sm layer`, block copies stay on the device, so a move of more than 32 blocks now goes through host memory where it did not before. We only tested `-sm tensor`, and 32 is a guess, not a measured break-even.
- Host memory use is temporary: about twice the moved rows of the largest KV tensor in the usual case, more if the cells are widely scattered. It is allocated before anything moves.

Diff: 3 files, +166 / -125. No new settings. Logs and the reproducers are in `logs/`. Lines marked `code WRONG` there are overlapping turns whose reply was cut off at the script's 900-token limit while still thinking; they occur on both builds.

Nothing urgent on our side. Happy to run single-GPU or layer-split timings, or anything else you'd like to see.
