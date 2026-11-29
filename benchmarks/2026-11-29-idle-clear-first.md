# An idle slot's cells are in the way of the next restore: two long agents taking turns on a unified cache

**Date:** 2026-11-28/29 (r379 → r380) · **Change:** block `0012` (contributor PR #380, `briansp2020`) + block `0016`
(two amendments, r380) · **Record:** `WORKLOG.md` 261129.006 · `archive/work/idle-clear-first/` ·
`GREEDY-PURITY.md` §113 · `INVARIANTS.md` r380

## What this measures

`llama-server` with a **unified** KV cache and `--cache-idle-slots` (the default) saves an idle slot's state to the
prompt cache and clears it — but, until r379, only AFTER the next task had launched.  A restore therefore ran while
the other idle slots still held their cells.  Three consequences, measured on a synthetic two-agent workload (the
same shape as the reporter's `agpar.py`, scaled down to one R9700):

| # | consequence | what a consumer sees |
|---|---|---|
| 1 | a restore that NEEDS an idle slot's cells fails | `state_read_meta: failed to find N available cells in kv cache` → `failed to load prompt from cache` → the whole prompt is re-prefilled |
| 2 | a restore that FITS is placed above their cells and keeps that offset | every ubatch of the sequence declines a cell↔position layout check (the QSA indexer's regular top-k path: cell `j` must hold position `j`) |
| 3 | a request that PINS `id_slot` onto an EMPTY slot never asks the cache at all | `update_cache = false` on the pinned path, so the prompt is re-prefilled from zero — **reachable in the default configuration** |

## The arm

One R9700, Qwen3.5-4B-Q8_0, `-c 65536 -np 2 -kvu -b 2048 -ub 2048 -cram 8192`, `-lv 4`, `-c 65536` shared by two
slots.  Agent A's context is **40 457** tokens, agent B's **30 277**; they cannot both be resident, so B's launch
makes room, and then A sends its next turn (**42 397** tokens, i.e. its own context plus ~1.9 k new tokens).
Scripts and full server logs: `archive/work/idle-clear-first/logs/r379-r380/`.

| build | arm | A's turn 2 | note |
|---|---|---|---|
| stock r379 | lazy slots **off**, unpinned | **42 397 tokens re-prefilled, 7.45 s** | failed restore (`40464 available cells`) |
| r379 + block-12 fold | lazy slots **off**, unpinned | **1 944 tokens, 0.48 s** | no failed restore; `saving idle slot to prompt cache before the restore` |
| stock r379 | lazy slots off, both fit (32.3 k + 32.3 k) | 1 944 tokens, 0.48 s | restore SUCCEEDS but lands above the idle slot's cells (the offset) |
| r379 + block-12 fold | same | 1 944 tokens, 0.48 s | restore lands at cell 0 |
| stock r379 | DEFAULT lazy slots, `id_slot` pinned | **42 397 tokens, 7.47 s** | `try_clear_idle_slots` had emptied the slot; no restore attempted |
| r380 | DEFAULT lazy slots, `id_slot` pinned | **1 944 tokens, 0.48 s** | block-16 amendment 1 (`update_cache` on an empty pinned slot) |

Prefill runs at ~5.8-6.3 k t/s on this model, so the arm is ~7 s of work per full prompt and the whole table is
minutes, not hours.

**Default-path neutrality** (the block-12 fold is inert with the lazy idle slots on): eight greedy API responses
(two rounds of four prompts, `cache_prompt: true`) hash identically on stock r379 and on the r380 build —
`cda382d1ef33b394`, `c7266567b3313dae`, `960783ba5808826b`, `93daea73d25babbf`.

**The reporter's own numbers** (r366, Flash-Next IQ3_XXS, 2x R9700, `-c 262144 -cram 10240`, 4 slots, two ~130 k-token
agents): the 3-round turn test **184.6 s → 35.4 s** (rounds 2-3 : 85.0/86.3 s → 11.8/11.8 s), the both-fit "par"
test 30.9 → 31.3 s, and the first turn's append **1 623 → 2 421 t/s** (the offset effect).  Their `-cram 2048` arm
(the agent states do not fit the cache) is unchanged, 252 s either way, which is the expected shape: with nothing to
restore there is nothing to place.

## Why it is not a "text changed" event

Nothing arithmetic moved: the fold changes WHERE a restored sequence's cells are and WHEN idle slots are cleared.
The default configuration never reaches it; the lazy-off arm reads the same tokens either way (the reporter verified
their reference greedies with the patch on, and this box's default-config hashes are identical).

## Gates run for the fold

`tools/server/tests/unit/test_kv_keep_only_active.py` **3/3** (the lazy arm, the `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`
eager arm, and `--no-cache-idle-slots`); `test_systemone.py` + `test_rerank.py` + the above **103/103**;
`scripts/gate-park-idle-slots.sh` (its `lazyoff` arm is the reference it compares `park` against — see
`WORKLOG.md` 261129.006 for the reading); `scripts/validate-set.sh`, `scripts/check-credit.sh`.
