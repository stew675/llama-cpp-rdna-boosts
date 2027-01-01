# HANDOFF — campaign `upstream-rebase-261231`

**Updated 2026-12-31 (HOP-1/HOP-2 done).**  `carry` tip `a1dec1ae3` (tree `0a1c6d9b16f5c0797b3bdfa12c74453552f76ff5`) on upstream `5b90097e9`.
HOP-1 12 commits + HOP-2 9 commits carried; ladder green (build, coherence `7e6229b260f6`, KLD 0.000000/100%, FA 8237/8237, width probe PASS).
Next: HOP-3 (`5b90097e9..` 30 commits, ordinals 22-51), then HOP-4 (`..52-71`), HOP-5 (72-99), HOP-6 (100-112), HOP-7 (113-137), HOP-8 (138-139, graph arenas + opencl fix).
Owed from HOP-2: upstream's MMVQ config refactor (`mmvq-config-*.cuh`, k_mode/prefetch_dist) not adopted — delivery MMVQ is authoritative; evaluate upstream's new RDNA config rows/small-K k_mode/prefetch as a perf follow-up only (record as TODO at re-cut).
