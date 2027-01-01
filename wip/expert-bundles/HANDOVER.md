# HANDOVER — expert-bundles

**Current state (2027-01-01, session-02-stage1):** Stage 0 baseline and Stage 1 knob A/Bs + trace analysis are
recorded in [`MEASUREMENTS.md`](MEASUREMENTS.md).  Code tree unchanged at `d4d3a0e23` / `8ac8d684755b…`
(no campaign code commits; `patches/` has no code commits yet).

Stage 0 baseline of record (radix, 1×R9700 gfx1201, NemoChonk MXFP4; `prompt-8192.txt`, `--ignore-eos -n 1024`):
prefill pp8192 ~4.0–4.1k t/s (batched-bench), decode plain 62.5 t/s, MTP-3 104.8 t/s, hash
`4423 chars sha=8bfdf91d3633` (plain == MTP-3), MTP acceptance 0.68594 (688/1003), prefill-logit base PPL 6.5293
(`~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-NemoChonk-MXFP4-campaign-baseline-r726.kld`), census arena
19,214 MiB / h=0.9570 / 38.40 MiB/tok (MTP-3), host L2 mirror 45,696 MiB pinned h=1.0000.

Stage 1 key results (all arms hash `8bfdf91d3633`; full table in `MEASUREMENTS.md` §3):
* `MOE_EXPERT_CACHE_SIZING=0`: plain 61.9, MTP 103.4, h 0.9512, H2D 43.56 MiB/tok (default sizing on is a keep).
* `MOE_EXPERT_CACHE_DEDUP=1`: plain/MTP flat, MTP 104.4–104.5; census `skipped=35.0%` at T=4 but no win ->
  do not default-on.
* `MOE_HOST_POOL_SIZING=1` at `-lme 32`: flat within noise (pool sizing is not read in mirror band).
* `MOE_CPU_MISS_POOL=auto`: **inert on MXFP4** — qtype unsupported (only Q4_K/Q6_K/Q8_0/IQ3_S/IQ2_S), no
  `moe_cpu_pool:` census; numeric caveat unchanged.
* lme spill sweep: mirror (full pinned fit) = baseline; `-lme 32` (COMPLEMENT 52.1 %, 32,767 MiB pinned) =
  prefill ~2828–3108, plain 60.3, MTP 97.0; `-lme 8` (COMPLEMENT 13.1 %, 8,192 MiB pinned) = prefill ~2443–2740,
  plain 55.4–55.5, MTP 71.6–74.1.  Coalesced prefill reads 4,801 / 12,374 MiB (2.58 MiB/read) at lme32 and
  3,544 / 29,191 MiB (8.24 MiB/read) at lme8; parallel decode 759 / 3,308 waves.
* arena sweep: `MOE_EXPERT_CACHE_MIB=8192` -> plain 53.8 / MTP 87.6; `=4096` -> prefill ~3181–3243, plain 49.0,
  MTP 77.0.  Auto arena (~19.2 GiB) is a strong decode lever.
* Trace (`tools/analyze-trace.py` on `/home/stew675/eb-baseline/nemochonk-mtp-1024-dm0.trace`): unique/table
  10.00 at T=1, 17.86/20 at T=2, 26.03/40 at T=4 (34.9 % dedup saved); rows/unique expert mean 1.538;
  **miss adjacent runs mean 1.015, runs≥2 only 1.51 %** (no decode span coalescing headroom);
  **up/down sibling residency equal 81.73 % of layer-passes, routed-expert xor 0.02 %** (nearly lockstep);
  uniform slot sweep 64→512: h 0.826→1.000; runtime sizing on 0.9570 vs uniform 0.9512.

Stage-1 recommendation (in `MEASUREMENTS.md` §3): keep default sizing; **Stage 2 GO scoped** as bundle registry
+ shared up/down wave/event prerequisite (expect modest mirror gain; do not flip dedup default-on); **Stage 3
GO** as highest-value layout work, targeting mirror + `-lme 32` + `-lme 8` spill shapes; **Stage 4** only as the
Stage 3 paired-slot consumer, de-prioritized on residency grounds (0.02 % divergence); **Stage 5 DEFER/BLOCKED**
on MXFP4 (CPU pool unsupported qtype; numeric caveat); **Stage 6 CONDITIONAL** only for spill shapes after
Stage 3 (mirror has no disk miss stream/waves/spans).

**Next step:** Stage 2 of [`PLAN.md`](PLAN.md): implement the logical expert-bundle registry in
`~/llama.cpp` (sibling up/down tables of a layer, conservative fallbacks for split/fused/different geometry),
a `MOE_EXPERT_BUNDLE=0` kill switch and `-lv 4` bundle census, then the shared up/down wave/access path
(`decode_run_access_waves` extended to a bundle), keeping per-table residency for now.  Keep the default path
untouched unless the bundle path is gated; verify text hash `8bfdf91d3633` plain+MTP-3, a fresh prefill-logit
base compare `0.000000 / 100.000 %`, the named MoE gates, and measure mirror + lme32/lme8.  Do not add a new
delivery block; all code stays on the campaign branch in `~/llama.cpp`.

## Cold-start prompt for the next session

Paste this to start a new session:

> Continue the `expert-bundles` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo, branch
> `wip/expert-bundles`) and `/home/stew675/llama.cpp` (code repo, branch `wip/expert-bundles`). Read
> `wip/expert-bundles/README.md`, `wip/expert-bundles/PLAN.md`, `wip/expert-bundles/MEASUREMENTS.md` and
> `wip/expert-bundles/HANDOVER.md` first, then follow `AGENTS.md` (including the `-lv`, timeout,
> `llama-cli --single-turn`, device-pin and benchmark rules). Stage 0 baseline and Stage 1 analysis are
> complete; this session's task is **Stage 2: logical expert bundles** — implement the conservative sibling
> bundle registry (up/down per layer, fallback for fused/split/different geometry), `MOE_EXPERT_BUNDLE=0`
> kill switch and `-lv 4` census, then shared up/down access waves in `moe-expert-cache.cu`, keeping
> per-table residency; verify same-seed greedy hash `8bfdf91d3633` (plain and MTP-3), prefill-logit
> 0.000000/100.000 % against the recorded base, the MoE gates named in `PLAN.md` §2.3, and measure B1/B2/B3
> plus `-lme 32`/`-lme 8` spill arms; record in `MEASUREMENTS.md` and `HANDOVER.md`, commit code in
> `~/llama.cpp`, then run `wip/expert-bundles/backup-session.sh session-03-stage2`.  Keep prefills 8192 tokens
> and generations 1024 tokens (`prompt-8192.txt`, `--ignore-eos`), pin `HIP_VISIBLE_DEVICES`,
> `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, and keep text arms free of `-lv 4`.
