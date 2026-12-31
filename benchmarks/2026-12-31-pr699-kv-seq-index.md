# PR #699 — KV cell removals and the first attention mask row from the sequence index

**Submission.** Contributor PR #699 (`@briansp2020`, branch `wip/kv-seq-index-r707`), one patch against r707,
3 files (+50/-29), no kernel change.  It replaces two CPU-side scans that grew with the context in use:
`llama_kv_cache::seq_rm_scan()` (used by speculative draft rollback and `seq_rm`) now walks the per-sequence
`seq_pos` position index under the parked-region bound instead of scanning every used cell, and the first
attention-mask row of each sequence is built from the per-sequence cell bitmap (`seq_bits`) plus the
near-batch cells instead of scanning every column.  SWA, M-RoPE, ALiBi and row-gathered masks keep the old
loop; `LLAMA_KV_MASK_BITS=0` restores the old mask loop (default on kill-switch).  The removal path has no
switch.

**Assessment.** Accepted.  The bitmap is maintained as the transpose of `seq` through add/remove/move and the
position index holds exactly the cells in `[p0, p1)`, so both paths compute the same cell set and the same
mask; `lim` preserves the parked-region bound (issue #273).  Integration added `tests/test-kv-cache.cpp`
coverage for the bitmap invariant and the bounded `seq_rm` overload, documented the kill switch in
`DIAGNOSTIC.md`/`ENVIRONMENT.md` §85, and folded the code into blocks `0012` (`llama-kv-cells.h` + test) and
`0014` (`llama-kv-cache.cpp`, `llama-kv-park.cpp`) by last-touch.  No block added/renumbered/retired.

**Contributor's timing table (as submitted; 2x R9700 gfx1201, Linux, ROCm 10.2, legacy pool
`GGML_HIP_NO_VMM=ON`, `-sm tensor`, NemoChonk Nano UD-Q4_K_XL + its MTP drafter `--spec-draft-n-max 3`,
q8_0 KV, `-kvu`, 600 greedy tokens per chat; stock r707; order stock, patch, patch, stock; means of two runs,
ms per step (tokens/s in brackets)).**

| arm | stock r707 | patch |
|---|---|---|
| one chat, 52K | 18.76 (119.6) | 18.41 (121.9) |
| two chats, 52K + 71K | 29.00 / 27.85 (79.5 / 77.7) | 27.23 / 26.15 (84.6 / 82.7) |
| one chat, 121K | 20.83 (105.8) | 19.30 (114.2) |
| two chats, 121K + 125K | 31.69 / 32.44 (69.3 / 73.6) | 28.41 / 28.85 (77.4 / 81.3) |

The contributor also reported a check build running the old scan and old mask loop beside the new ones
(5000 removals and 4000 mask rows at 121K + 125K, zero differences, with idle-slot parking active and some
removals with a chat parked), identical greedy text on the single-chat and 52K + 71K two-chat arms, and no
GPU faults.  Those logs are archived under `archive/work/pr-699-kv-seq-index-r708/logs/`.

**Independent validation here (tree `6d3e07980646863e8a42be5a175772c59ba995ed`, gfx1201/ROCm 10.2 plus
gfx1100/gfx1151 builds).**  `test-kv-cache` PASS on all three boxes; canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; coherence 4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU layer and 3-GPU tensor, both
default and `LLAMA_KV_MASK_BITS=0` (`9B` on gfx1100 `0fcee4c7c9cb`, `4B` on gfx1151 `7e6229b260f6`);
long-context MTP rollback arm (Qwen3.6-35B-A3B UD-Q4_K_M, `-c 24576 -b/-ub 2048`, `draft-mtp n3`, ~15k-token
prompt, `-n 256`) default == `LLAMA_KV_MASK_BITS=0` (`1378 chars sha=e8216c7497f0`); `gate-spec-purity.sh
--no-probe --no-four-axis` PASS; `gate-park-idle-slots.sh` PASS; `gate-ckpt-reuse.sh`, `gate-state-pipe.sh`,
`gate-seqpar.sh`, `gate-kv-window-split.sh`, `gate-kv-residency.sh --window-only`, `gate-host-pool.sh` (64/64)
PASS; MTP four-axis Protocol A `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C
`12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; the pre-PR r708 build reproduces the R hash); `llama-batched-bench
-npp 16 -ntg 32 -npl 1,4,8` rc 0; GPU journals clean.  The timing table above was not independently re-timed in
this pass; the mechanism and text/cell-set equivalence were verified.

**Record.**  `archive/work/pr-699-kv-seq-index-r708/RESOLUTION.md`; `patches/README.md` 261231.004;
`INVARIANTS.md` r709; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §85; `CONTRIBUTORS.md` PR #699; `WORKLOG.md` 261231.004.
