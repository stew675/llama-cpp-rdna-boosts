# 2026-12-23 — Stage 1 pinned VRAM experts: implementation and 1-GPU measurement

Status: **Stage 1 built and measured; negative on the available 1-GPU short-arena shape.**  Not promoted,
nothing in `patches/`.  Portable patch: [`pinned-vram-experts-stage1.patch`](pinned-vram-experts-stage1.patch)
(sha256 `2b5498a1ce328510b5e35e10d99323b5520ee03403b7598960584e6425672d64`, 611 lines; `~/llama.cpp` branch
`wip/pinned-vram-experts`, commit `d3673364b`, cut from delivery tip `0cf1bb8f3` / r604).

## What Stage 1 implements

`--pinned-vram-experts N` (default `0`, env alias `MOE_EXPERT_PINNED_PCT`, parsed in `common/arg.cpp`);
`MOE_EXPERT_PINNED_RANK=decode` is a diagnostic arm for the rank source.

* **Selection**: at `alloc_all_locked()` sizing time, after the per-layer L1 slot counts are known, rank
  all unique trunk `(layer, expert)` tuples by **combined** historical heat `t.heat` (the user-chosen
  counter; `MOE_EXPERT_PINNED_RANK=decode` swaps in `t.heat_dec`), excluding the MTP/nextn head and
  PLE/meta roles.  Take the global top `floor(N% × n_pairs)`, subject to per-layer slot capacity.  The
  same per-layer pinned set is attached to every eligible role table and device slice of that layer.
* **Population**: `apply_pinned_seed_locked()` places the pinned experts before the adaptive decode seed,
  in decreasing combined-heat order, in the **highest slots** of each table's arena (`slot slots-1` is
  the hottest); they get `slot_prov = 0` (not provisional) and serve hits normally.  The existing
  `apply_heat_seed_locked()` was extended to fill the remaining empty slots (skipping pinned experts).
* **Eviction**: `access_locked()` skips pinned experts in the victim scan; `moe_cache_shrink_step()` /
  `moe_cache_shrink_arena()` skip pinned-bearing tables; `pf_in_place_locked()` never reclaims a pinned
  slot.  Pinned experts are still in the table's slab arena, so a **slab boundary stand-down** can still
  drop them; the census counts `standdown_evictions` and `moe_cache_rearm()` re-seeds them after the drop.
  This is Stage 1's deliberate limit; Stage 2 (anonymous-VRAM table arenas or a second base) was not
  implemented.
* **Census**: `select_pinned_locked` prints the selected pair count / capacity clamp / layers; each table
  logs its pinned count; the exit census prints `pinned VRAM experts: ... resident=... standdown_evictions=...`.

## Box and shape

Current box enumerates **one R9700 (`gfx1201`)** plus the Ryzen iGPU; the 2-GPU/3-GPU cells from 2026-11-15
could not be rerun.  All runs: Flash-Next
`Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`,
`-ngl all --n-cpu-moe 48 --flash-attn on -ctk q8_0 -ctv q8_0 --load-mode mmap --lazy-mode auto -t 7 --fit off
-sm none`, `HIP_VISIBLE_DEVICES=0`, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load` (read-only prior).
The 1-GPU auto arena is **23 380.6 MiB / 49.8 % residency** (36 591 of 73 728 table slots), the short-arena
shape the campaign wanted.

Transport note: `MOE_HOST_POOL_STAGE_BULK` auto-derives from the calibrated link and the 50 GB/s threshold
was straddled across runs (49.1 vs 51.2 GB/s), so the definitive long-prompt A/B pins
`MOE_HOST_POOL_STAGE_BULK=2` (the hybrid arm).

## Results — short prompt (5,246 tokens, 1,000 generated tokens, `-ub 2048`)

Clean arms (text hash `sha=2cd569093daa`, 3 971 chars, identical in every arm):

| arm | Prompt t/s | Gen t/s |
|---|---:|---:|
| pin 0 | 1423.7 | 61.0 |
| pin 10% combined | 1386.3 | 60.7 |
| pin 20% combined | 1374.0 | 60.2 |

`-lv 4` census arms (same shape):

| arm | hit % | fills | cold % | H2D traffic MiB | pinned resident | standdown evictions |
|---|---:|---:|---:|---:|---:|---:|
| pin 0 | **94.75** | 62 651 | 3.28 | 50 972 | — | — |
| pin 2% | 94.60 | 62 745 | 3.45 | 52 400 | 1 473 slots / 976 MiB | 264 |
| pin 5% | 94.36 | 63 032 | 3.71 | 54 718 | 3 684 / 2 405 MiB | 583 |
| pin 10% | 93.89 | 63 346 | 4.22 | 59 276 | 7 371 / 4 811 MiB | 1 087 |
| pin 20% | 92.89 | 64 111 | 5.32 | 68 972 | 14 745 / 9 562 MiB | 2 262 |
| pin 10% decode-rank | 93.58 | 64 252 | 4.49 | 62 275 | 7 371 / 4 843 MiB | 1 287 |
| pin 20% decode-rank | 92.49 | 64 672 | 5.69 | 72 669 | 14 745 / 9 594 MiB | 2 340 |

`-ub 512` (500 tokens, prose prompt): Prompt 557.6 / 557.4 / 556.7 t/s; Gen 59.1 / 59.2 / 59.2 t/s;
hit 94.65% / 94.29% / 93.90% for pin 0 / 5 / 10 — same direction: no prefill win, lower hit rate.

## Results — long prompt (`long-context-70k.txt`, 58 742 tokens in-run, 2,000 generated tokens, `-ub 2048`)

Clean arms (`MOE_HOST_POOL_STAGE_BULK=2`; text hash `sha=cfe571108bdb`, 7 744 chars, identical in every arm):

| arm | Prompt t/s | Gen t/s |
|---|---:|---:|
| pin 0 | 1720.9 | 52.2 |
| pin 5% | 1655.5 | 51.8 |
| pin 10% | 1704.0 | 51.4 |

TTFT/prompt rate is flat within the ~4 % run-to-run noise and does not improve with N; generation is
0.6–1.5 % **slower**.

Census arms (`-lv 4`, same prompt/generation; pin0 and pin10 used the same hybrid fill path):

| arm | Prompt t/s | Gen t/s | hit % | cold % | H2D traffic MiB | pinned | standdown evictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| pin 0 | 1821.8 | 52.3 | **91.82** | 6.77 | 157 706 | — | — |
| pin 10% | 1821.1 | 51.4 | 89.83 | 8.64 | 195 479 | 7 371 / 4 811 MiB | 1 141 |

The 5% long census arm in `/tmp/long-census-pin5.log` and the earlier unpinned clean pair were drawn with the
other fill form (the link calibration crossed the 50 GB/s threshold); they are not used for the pinned
comparison.  A fourth census arm at 5 % with the hybrid form was not rerun after the transport was pinned.

## Reading it

1. **Static pinning loses to the adaptive arena even at 2–5 %.**  Ranks 2–20 % of the full expert universe;
   on a 49.8 % residency arena, 10 % of pairs consume 7 371 of 36 591 slots (20.1 % of the arena).  The
   resident set is the same size in every arm; the pinned subset displaces slots LFRU would otherwise use.
   The prior's top combined set covers only 32.9 % of decode mass at 10 % pairs (40.7 % for the decode
   ranking), and the live workload diverges from the cross-run prior, so protecting it costs 0.15–1.9 pp of
   hit rate and raises cold reads/H2D traffic.  This is the r74 finding reproduced on r604 at the current
   defaults: **adaptive LFRU beats a static cross-run hot set at equal residency**.
2. **TTFT does not move.**  A long prefill routes most experts of a table in every 2048-token ubatch, so the
   fraction of a table's experts that zero-copy L1 can skip is set by the **slot budget**, not by which
   experts are pinned (`arena_copy_bytes_saved` 583 164 vs 583 815 MiB — identical); staging copies the
   same host bytes.  Pinning changes *which* experts are in L1, not *how many*.  TTFT would only improve
   if pinned experts were **extra** resident bytes (a separate VRAM tier from an unused band/card) or if
   the workload's used set is much narrower than the ubatch coverage — neither is true on this shape.
3. **The slab boundary still takes pinned tables.**  On the 1-GPU long prompt, 27 of 144 tables were stood
   down at the first prefill (3.7 GiB taken); 1 141 of 7 371 pinned slots were evicted and re-seeded after
   the drop.  Stage 1's heat-ordered placement did not avoid this because a global top-N% selection puts
   pinned experts in cold layers too.  Stage 2 (anonymous-VRAM table arenas, or a second base) would keep
   them, but would also remove the table arenas (not just the pinned slots) from slab reclaim, which is a
   larger memory trade on this one-card shape (the slab currently reclaims 3.7 GiB for the wide prefill).

## Conclusion

**Do not pursue Stage 1 static pinning inside the existing arena as a delivery feature.**  On the available
1-GPU short-arena shape it is a measurable regression in hit rate/traffic and a small generation loss, with no
TTFT improvement.  The campaign's original risk (prior overfit; freeze only a robust core) is confirmed for
even a 2 % pin, and the r604 defaults already ship the heat-based placement/sizing that adaptive LFRU builds
on.

Remaining options, for a maintainer decision:

* **Stage 2, anonymous extra tier only** — only meaningful where VRAM is genuinely spare/not used by the
  arena (the 2-GPU saturated band, or a card with unmapped reserves); on the 1-GPU 49.8 % shape there is no
  spare VRAM and any pinned bytes still displace adaptive slots.  The 2-GPU/3-GPU cells could not be run on
  this box.
* **Stop/close** the campaign with this record; the earlier drop-band retention store result (+4.4 % on a
  storage-backed fill, neutral on pinned-mirror) remains the only measured positive, and it is the
  retention-store shape, not static slot pinning.
* **Do not** enable `--pinned-vram-experts` by default or promote this patch into `patches/`.
