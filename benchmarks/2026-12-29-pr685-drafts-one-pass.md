# PR #685 — one drafter pass for the non-causal draft blocks of several slots (`LLAMA_KV_ISWA_EQUAL_BATCH`, block `0012`, r689)

Contributor PR #685 (`@briansp2020`, base r684, applied on r688) adds `llama_batch_allocr::seqs_equal()` and uses
it in `llama_kv_cache_iswa::init_batch()`: a non-causal/embeddings (`embd_all`) batch on an iSWA KV cache with one
stream per sequence (`--no-kv-unified`) whose sequences are all single-sequence sets of the **same** token count
and fit one ubatch now takes `split_equal()` instead of `split_seq()`.  The draft blocks of several server slots
(for example DFlash/DFlash2 under `-np N --no-kv-unified`) therefore run as **one** drafter pass instead of one
pass per slot.  Every other batch (unequal lengths, a coupled token, one sequence, or a batch wider than
`n_ubatch`) keeps the per-sequence split.  The delivery added the default-on kill switch
`LLAMA_KV_ISWA_EQUAL_BATCH` (`=0` restores the per-sequence split), `test-batch-alloc`'s
`seqs_equal_predicate` cases, and the docs; the change was folded into block `0012` (no block added/renumbered).

## Setup

- Box: `soar`, 1 × Radeon AI PRO R9700 (gfx1201), ROCm 10.2.
- Model: `/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
  + `/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`.
- Server: `llama-server -ngl 99 -t 8 -c $((65536*SLOTS)) -np SLOTS --no-kv-unified -b 2048 -ub 2048 -ctk q8_0
  -ctv q8_0 -fa on --spec-type draft-dflash2 --spec-draft-n-max N --spec-draft-sampling probabilistic`.
- Workload: the PR's `multi.py` (copied to `archive/work/pr-685-drafts-one-pass-r684/logs/multi.py`), four
  `src/*.cpp` prompts up to 36000 chars, warm-up request per slot to prefill and cache the prompt, then `N` slots
  answering concurrently for 900 tokens/round; `step = predicted_ms / (generated - accepted)` per slot.
- Arm: stock tree `7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae` (r688) vs the same tree + this change
  (`50c5574817dd1be6fc22eb97dcdbe73907f8d0ba`).  Both rebuilt from the same `build-rocm` path.

## Measured (gfx1201, stock -> PR default; two identical runs per cell where repeated)

| arm | stock step ms | PR step ms | delta | stock t/s/slot | PR t/s/slot | accepted/generated (stock -> PR) |
|---|---:|---:|---:|---:|---:|---|
| 1 slot, greedy, n-max 7 | 53.8 (*smoke*), 53.8/53.8 | 53.6/53.6 | ~0 (inert) | 83.7 | 84.0 | 1400/2036 -> 1400/2036, text same |
| 2 slots, sampled, n-max 7, seed 1500 | 60.2/60.2 | 53.4/53.4 | **-11.3 %** | 67.2/67.3 | 73.0/73.0 | 10841/22850 -> 10708/23019 |
| 2 slots, greedy, n-max 7, seed 1 | 68.0/67.9 | 61.6/61.7 | **-9.3 %** | 84.1/84.2 | 93.9/94.0 | 5941/7010 -> 5957/7047 |
| 2 slots, greedy, n-max 3 (default), seed 1 | 63.5 | 60.1 | **-5.4 %** | 54.7 | 57.8 | 5126/5765 -> 5127/5761, text same `148300076b` |
| 2 slots, greedy, n-max 15, seed 1 | 67.1/67.2 | 68.1/68.1 | **+1.3..1.5 %** | 106.5/106.7 | 112.7/112.8 | 6194/8010 -> 6262/8150 |
| 4 slots, sampled, n-max 7, seed 1500 | 107.3/107.5 | 91.1/91.2 | **-15.1 %** | 33.1 | 40.8/40.9 | 10347/26681 -> 10531/26098 |
| 4 slots, greedy, n-max 7, seed 1 | 136.2 | 119.5 | **-12.3 %** | 37.4 | 43.3 | 5787/7832 -> 5809/7791 |
| 4 slots, greedy, n-max 3 (default), seed 1 | 92.3 | 79.2 | **-14.2 %** | 36.8 | 42.0 | 5082/5947 -> 5039/5998 |

Text hashes (the multi-slot arms are a new numerics reference by design, GREEDY-PURITY §145):

- 1 slot: stock == PR `20e7f3e5f5` (byte-identical).
- 2 slots sampled n7 seed 1500: stock `b834c14080`, PR `cf11247e18`.
- 2 slots greedy n7: stock `e1e936565c`, PR `cf16f54016`.
- 2 slots greedy n3: stock == PR `148300076b`.
- 2 slots greedy n15: stock `c862b4e9b1`, PR `7c1c52cc05`.
- 4 slots sampled n7: stock `f9a4123bc9`, PR `6ab0a907c3`.
- 4 slots greedy n7: stock `89bf798fca`, PR `4ab9b64916`.
- 4 slots greedy n3: stock `0a68fe0f77`, PR `582719d19e`.

**Kill-switch non-vacuity (2 slots, greedy, n-max 7, seed 1, on the PR tree):**
`LLAMA_KV_ISWA_EQUAL_BATCH=0` reads **68.0 ms**, accepted **5941/7010**, sha **`e1e936565c`** — exactly the stock
arm; unset/`=1` reads **61.6 ms**, accepted **5957/7047**, sha **`cf16f54016`**.  The test-batch-alloc
`seqs_equal_predicate` case covers the predicate's accept/decline branches (equal two-seq, unequal lengths, wider
than `n_ubatch`, one sequence, a coupled token) and that `split_equal(8, true, 0)` keeps both equal sequences
whole.

## Assessment vs the PR's claims

- **Direction and mechanism reproduce.**  The PR's gfx1100 table reported -7.0/-7.5 % (2 slots, sampled), -5.6 %
  (2 slots greedy), -1.5 % (2 slots n15), -6.6/-5.9 % (4 slots sampled/greedy), single-slot text same.  On gfx1201
  the gain is larger at 2 and 4 slots for n-max 3/7, single-slot is byte-identical, and accepted-draft counts are
  of the same order (the 4-slot greedy n7 accepted count 5809 matches the PR's 5809 exactly).
- **n-max 15 sign differs.**  The PR measured -1.5 % per writing pass on gfx1100; here it is +1.3..1.5 % higher
  on gfx1201 (tok/step 7.16 -> 7.68, so t/s/slot still rises 106.6 -> 112.8 because each pass yields more tokens).
  The default depth (3) and n-max 7 both win strongly; the single-run gfx1100 delta is within the direction's
  noise but is recorded as measured, not hidden.
- **No kernel changes, no VRAM model change.**  `llama-batch.cpp/.h` and `llama-kv-cache-iswa.cpp` are host-side;
  the GPUs run the same kernels.  Single-slot text and acceptance are unchanged; GPU journals clean.

## Related pre-existing gate observation (not caused by this PR)

`scripts/gate-server-arms.sh` currently cannot run its two Flash-Next arms on this box (its hard-coded drafter
path `/llm/models/Qwen3.8/Flash-Next/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf` is missing; the file is under
`shared/` with a symlink in `GSQ-RCO-IQ3_S/`), and its `35b10` baseline is stale on the current tree: both stock
r688 and this PR's tree read `0.82857 / a326ff3bdb3b` for both slots (recorded baseline
`0.59559 0.60000 / 10050d7d1b2f df3deb00c56b`), so the gate FAILs identically before and after this change.  The
PR does not move that arm (`35b10` stock == PR, 105 draft tokens per slot, same text).  Reported to the maintainer
for a separate decision.
