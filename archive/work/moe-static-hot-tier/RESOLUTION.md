# RESOLUTION — retired 2026-12-23

**Status: RETIRED.**  The campaign's Stage 1 implementation was built and measured on the available
1-GPU short-arena shape and was negative; it is not promoted, nothing is in `patches/`, and no `TODO`
handle was taken.

## Why it was retired

* **Stage 1 per-expert pinned VRAM mode measured negative** (Flash-Next GSQ-RCO-IQ3_S, 1 × R9700,
  49.8 % residency, `MOE_EXPERT_HEATMAP=load`).  The option `--pinned-vram-experts N` selected the global
  top-N % of unique trunk `(layer, expert)` tuples by combined historical heat, seeded them into the
  highest slots, and excluded them from LFRU/shallow eviction.  It still left the tables in the slab
  arena (Stage 2 never written).
  * Short prompt (5 246 tokens, 1 000 gen): text identical, hit rate 94.75 % → 94.60 (2 %) → 94.36 (5 %)
    → 93.89 (10 %) → 92.89 % (20 %), H2D traffic 50 972 → 59 276 → 68 972 MiB, generation 61.0 → 60.7 →
    60.2 t/s.
  * Long prompt (`long-context-70k.txt`, 58 742 in-run tokens, 2 000 gen): text identical; TTFT/prompt
    rate flat within run noise (1720.9 / 1655.5 / 1704.0 t/s at 0/5/10 %, hybrid fill form pinned);
    generation 52.2 → 51.8 → 51.4 t/s; census hit 91.82 → 89.83 %, cold reads 6.77 → 8.64 %, H2D 157.7 →
    195.5 GiB.
  * TTFT cannot improve from moving pins inside the same slot budget: a long ubatch routes most experts,
    so zero-copy L1 skips the same number of resident experts (saved bytes identical 583 164 vs
    583 815 MiB); only extra VRAM or a narrower used set changes TTFT.
  * The slab boundary still stood down 27/144 tables at the long prefill, losing 1 141 of 7 371 pinned
    slots (re-seeded after the drop).  Stage 2 (anonymous-VRAM arenas or a second base) would prevent
    that but removes the table arenas from slab reclaim and has no free-VRAM shape on the available
    1-GPU box (2-GPU/3-GPU cells were unavailable).
* **The delivery already ships the useful part of the content policy**: `MOE_EXPERT_HEATMAP`,
  `MOE_EXPERT_CACHE_SIZING` (default-on marginal historical-heat L1 sizing, r595), heat-ordered
  allocation, and `MOE_PREFILL_ZERO_COPY_L1` (r599).  Adaptive LFRU beats a static cross-run hot set at
  equal residency — the r74 warning reproduced on r604.
* **The earlier 2026-11-15 multi-GPU measurement was also negative on its cells** (band worth
  0.08–0.42 pp, whole-table reclaim costs -41 % prefill / -4.6 % on an 84 k prompt; 3 GPUs have no band).
  The only positive recorded was the band-resident **retention store** on a storage-backed fill (+4.4 %,
  neutral on a pinned mirror), which is a different mechanism and remains recorded in the 2026-11-15
  results.

## What was preserved

* [`pinned-vram-experts-stage1.patch`](pinned-vram-experts-stage1.patch) — portable Stage 1 patch against
  the r604 delivery tree (`0cf1bb8f3`); its prototype branch in `~/llama.cpp`
  (`wip/pinned-vram-experts`, commit `d3673364b`) was removed during clean-up.
* [`RESULTS-2026-12-23-1gpu-pinned.md`](RESULTS-2026-12-23-1gpu-pinned.md) — full 1-GPU numbers, commands
  and reading.
* [`RESULTS-2026-11-15-2gpu-3gpu.md`](RESULTS-2026-11-15-2gpu-3gpu.md), [`README.md`](README.md),
  [`band-ab.sh`](band-ab.sh), [`drop-band-store.patch`](drop-band-store.patch) — the earlier record.

Reopen only if a future shape has genuinely spare VRAM (a 2/3-GPU saturated split, or a card with
unmapped reserve) and a workload whose used expert set is narrow enough for an extra anonymous tier to
matter; do not re-run static in-arena pinning as a delivery feature.
