# archive/work/decay-per-call-r464 — the MoE expert cache's LFRU decay clock advances once per decode policy call (PROMOTED at r471, contributor PR #443, `@briansp2020`)

> **PROMOTED at r471 (2026-12-10) and moved here from the contributor's `wip/decay-per-call-r464/` (it never sat on
> `main`: PR #443 carries it).**  The submission's second revision is what shipped — the decay unit restated as one
> token's routed ids per policy call, the docs and the kill switch in the same change, `dr_lag_nused` reset with
> `dr_lag_n`, and the replay model scoring the shipped clock.  The delivery's part is in
> [`PROMOTION.md`](PROMOTION.md): the hunk placement into blocks `0008`/`0012`, the corrected claim (residency has no
> text invariant — §89 — so the row states the measured arms), and the A/B on this box, which reads **neutral** and did
> not reproduce the +3.5 % server cell this directory quotes.  The campaign's own README below is the submission's,
> unchanged; its numbers are theirs.

Thank you for the careful read of #443, and for tracing the clock through `access_locked` and the `used` vector. You were right: the rationale described a per-token period that the code never had. This revision restates the unit, adds the docs and the switch in the same change, resets `dr_lag_nused` with `dr_lag_n`, and re-measures on r464 with the arms you listed.

One patch on stock r464 (`v18-8e821c729-r464`, tree `505cf7c2fe89`, the `release.json` tree). It applies cleanly and gives tree `cc2ac76f85ad`, the tree of the build measured below (`logs/apply-check.log`). The patch touches `moe-expert-cache.cu` only. This PR also edits `ENVIRONMENT.md`, `DIAGNOSTIC.md` §1.2 and `scripts/moe-trace-replay.py`.

**What the clock does.** The decay halves every resident's count and every ghost once per `MOE_EXPERT_CACHE_PERIOD` ticks.
- **Stock:** every routed id ticks the clock (`access_locked`, `t.clock++`, over the non-deduplicated `used`). That is a halving every `PERIOD / n_used` tokens at any width: about every 4 tokens at top-k 8, which is about once per verify call at T = 4.
- **This patch:** the clock advances `n_used` once per decode policy call, whatever the call's width. That is a halving every `PERIOD / n_used` calls. At T = 1 the schedule is unchanged; the halving lands at the start of the crossing call instead of at the crossing id. At T = 4 the window is four times longer in tokens, the same as `MOE_EXPERT_CACHE_PERIOD=128` with the per-id clock. It is a longer window at verify widths, not a restored per-token period.
- **Call sites:** the eager batch hook (`moe_cache_update_host`) and the one-call-late device-remap loop (`devremap_prep_locked`), each just before its access loop. `access_locked` no longer decays. Prefill does not reach the decay, as before.
- **`dr_lag_nused`:** it is now reset at every site that resets `dr_lag_n`. The lagged loop reads it into a local before the reset.
- **Kill switch:** `MOE_EXPERT_CACHE_DECAY_PER_CALL=0` restores the per-id clock. Residency only, so the output does not change.

**Docs and tools in this PR**
- `ENVIRONMENT.md` §1.2: the `MOE_EXPERT_CACHE_PERIOD` row now states the unit, with both clocks.
- `DIAGNOSTIC.md` §1.2: a `MOE_EXPERT_CACHE_DECAY_PER_CALL` kill-switch row.
- `scripts/moe-trace-replay.py`: the shipped model (and the pool model) uses the per-call clock on decode calls by default. `--decay-per-call 0` gives the per-id clock.

**Measurements.** 2x R9700 (gfx1201), `-sm tensor`, Flash-Next GSQ IQ3_S in the delivery's pool config: `--n-cpu-moe 47 -lme 47 --load-mode dio --lazy-mode auto`, `MOE_HOST_POOL_RAM_PCT=0`. Both builds are the r464 tree, stock vs `cc2ac76f85ad`. `MOE_EXPERT_HEATMAP=load` was pinned with the same seed file in every arm; the file is byte-identical after every arm. One load per arm (`logs/r9700-r464.log`, `logs/r9700-r464-arena4g.log`, scripts beside them).

Every arm gives the same text: greedy `c74123bcb468`, 512-token decode `c59812e33b68`, 4.4K prompts `a348a8256beb`. 0 GPU faults.

| arena | width | greedy t/s | 512-token decode t/s | 4.4K-prompt decode t/s | arena hit rate (mean of the last 3 turns) |
|---|---|---|---|---|---|
| delivery default (36 GiB) | MTP-3 | 112.8 / 111.2 | 119.2 / 121.3 | 109.6 / 109.1 | 98.1 / 98.6 % |
| delivery default | T = 1 | 69.9 / 69.9 | 67.2 / 67.2 | 65.0 / 65.0 | 98.3 / 98.3 % |
| `MOE_EXPERT_CACHE_MIB=12288` (24 GiB) | T = 1 | 62.5 / 63.0 | 60.3 / 59.9 | 65.9 / 65.9 | 97.2 / 97.2 % |
| `MOE_EXPERT_CACHE_MIB=12288` | MTP-3 | 98.6 / 99.4 | 103.2 / 106.8 | 116.7 / 118.4 | 97.6 / 98.5 % |
| `MOE_EXPERT_CACHE_MIB=4096` (8 GiB) | T = 1 | 45.8 / 45.5 | 44.3 / 44.1 | 49.0 / 48.8 | 77.7 / 77.7 % |
| `MOE_EXPERT_CACHE_MIB=4096` | MTP-3 | 54.1 / 57.1 | 62.9 / 63.3 | 57.4 / 62.6 | 77.3 / 76.9 % |

(each cell: stock / patch)

- **Four MTP axes** (`prompts/`, `-n 3000`, MTP-3, delivery default arena):

  | | R | P | C | K | all four |
  |---|---|---|---|---|---|
  | stock | 138.4 | 133.4 | 142.4 | 143.3 | 139.0 t/s |
  | patch | 139.3 | 133.8 | 144.8 | 145.4 | 140.3 t/s |

  The text is identical on all four axes. Acceptance moves slightly (stock / patch: R 2126/2616 vs 2124/2622, P 1318/1569 vs 1315/1578, C 2201/2391 vs 2200/2394, K 372/375 both), which I read as the draft's own MoE path seeing different residency.
- **The partial arena you asked about:** at 24 GiB the longer window raises the hit rate at MTP-3 (97.6 to 98.5 %) and does not move T = 1. At 8 GiB (about 35 % of the expert set) your concern shows: the hit rate is slightly lower with the patch at MTP-3 (77.3 to 76.9 %). Throughput there was not lower in these single runs, and I would not lean on the 4.4K-prompt +9 % in that row. A longer window can still cost on a small arena, so `=0` stays a real switch. I can repeat the 8 GiB arms or try another size if that would help the decision.
- **Replay model** (`logs/trace-replay.log`): one `MOE_EXPERT_TRACE` capture per build on the 24 GiB arena, MTP-3, replayed with `--arena-mib 12288 --devices 2 --policies shipped --score-band decode`:
  - `shipped` h with the per-id clock: 0.8955 (stock trace) / 0.8985 (patch trace);
  - with the per-call clock: 0.9466 / 0.9466;
  - the runs' own last-turn arena h: 0.912 stock, 0.942 patch;
  - the model moves the same way as the runs.
- **`gate-host-pool.sh`** (this tree's copy, GSQ IQ3_S, `MOE_EXPERT_CACHE_MIB=8192`, `GPU2=0,1`) on the patched build: 61/61 with `GGML_MOE_DEVREMAP=1` and 61/61 with `GGML_MOE_DEVREMAP=0`.
- **`check-gpu-faults.sh`** on the host over the whole session (kernel journal plus every arm and gate log): clean.

None of this is urgent on our side. I'm glad to re-run anything on a build or setting you prefer, or to test any change you make to the patch.

(Claude-assisted, as before.)
