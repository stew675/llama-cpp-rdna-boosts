# Benchmark results: llama.cpp master vs rdna-boosts

The current, full benchmark suite. **v2 (2026-08-27)** is the complete
gamut; the **v1** record (curl + `/completion`) is preserved for history.

> **MTP gate (2026-09-02):** adaptive/draft MTP is NOT covered by these
> decode suites (llama-bench/benchy decode 1 token/step and never touch
> the speculative verify batch or draft context). MTP regressions slip
> through them (worked example: the 2026-09-02 block-13/block-08 MoE MTP
> collapse, 0/1527 draft acceptance). The MTP protocol, baselines and
> acceptance gate live in [mtp-adaptive-methodology.md](mtp-adaptive-methodology.md).
>
> **Prefill-logit gate (2026-10-08):** same-seed coherence and MTP are also
> blind to a uniform prefill-logit shift. The default-on BF16 chunked GDN
> (issue #113) passed both while shifting prefill logits by mean KLD 0.03 to
> 0.62. The protocol and thresholds live in
> [prefill-logit-methodology.md](prefill-logit-methodology.md); run it for any
> prefill-kernel or default-on approximate-path change.
>
> **Freshness note:** these are the v1/v2 records of the 11-block era
> (builds: master `fe235f434` vs `build-rdna-boosts` @ `a265041b1`). The
> current delivery adds block 12 (hybrid all-reduce, RDNA4-gated) — its
> numbers live in `patches/README.md` (tg64 38.12 / tg512 41.08 on the
> clean-apply build; depth-16384 3-GPU hybrid 38.71 t/s unpinned) and the
> benchy depth-16384 protocol in `wip/HANDOFF.md`.

## 2026-12-29 — PR #684 Q8_0 K/V tile loader int8 -> f16 through `v_perm_b32` (r688)

**`WORKLOG.md` 261229.004** + [`2026-12-29-pr684-q8-tile-vperm.md`](2026-12-29-pr684-q8-tile-vperm.md) —
contributor PR #684 (`@briansp2020`, `register`) folded into block `0000` (no block added/renumbered; no new
option/define; new kill switch `GGML_CUDA_FA_TILE_PERM`, default on): the HIP RDNA3/RDNA3.5/RDNA4 Q8_0 K/V tile
loader converts int8 -> f16 through `v_perm_b32` + packed subtract 1152, bit-identical.  gfx1201
Qwen3-Coder-30B-A3B Q4_K_M q8_0 KV `tg128 @ d32768` 3 pairs off 94.48/94.82/94.68 -> on **96.97/97.50/97.71 t/s
(+2.9 %)**; exact-fallback KLD A/B **0.000000 / 100.000 %** on gfx1201 (base PPL 6.2162), -0.000000 / 100.000 %
on gfx1100 (6.2108) and gfx1151 (6.2168); `FLASH_ATTN_EXT` 8185/8185 gfx1201 both arms and 8121/8121
gfx1100/gfx1151 (q8_0 876/876 both arms); greedy text identical on/off; coherence unchanged (4B `7e6229b260f6`,
gfx1100 9B `0fcee4c7c9cb`); MTP `none == draft-mtp` all axes.

## 2026-12-29 — PR #683 RDNA3_0 short-read split-key attention up to 48 tokens (r687)

**`WORKLOG.md` 261229.002** + [`2026-12-29-pr683-attn-dec48.md`](2026-12-29-pr683-attn-dec48.md) —
contributor PR #683 (`@briansp2020`, `register`) folded into block `0016` (no block added/renumbered; no new
env/option/define): `P3_MAXQ_DEC` 8 -> 48 so the RDNA3_0 head-128 GQA-16 split-key attention path serves
short-read batches of 1..48 tokens (kernel unchanged; prefill `Q >= 192`, 49..191 generic).  gfx1100 ROCm 10.2
`llama_process` stock -> patched: 9 tokens 32.8/38.6/49.7 -> 29.2/30.8/33.7 ms at P=2K/16K/48K, 16 tokens
33.8/39.7/51.0 -> 31.2/33.5/37.3, 48 tokens 72.5/83.2/95.3 -> 71.5/78.0/88.3; 8 and 64..191 flat.  Family-switch
KLD ub16 **0.000428 / 98.431 %** and ub48 **0.000344 / 99.608 %** (controls 0.000536 / 99.216 % and 0.000462 /
99.608 %); `FLASH_ATTN_EXT` 8121/8121 gfx1100 (18 short-read cases added) and 8185/8185 gfx1201; gate 84 PASS
gfx1100/gfx1201; W=1..8 band unchanged.

## 2026-12-28 — PR #682 NemoChonk prefill: filtered top-k, derived-mask indexer slices, bitmap sparse lists, head split, Q8_0 WMMA prefill indexer, 8-head sparse tile (r684)

**`WORKLOG.md` 261228.016** + [`2026-12-28-pr682-nemochonk-prefill.md`](2026-12-28-pr682-nemochonk-prefill.md) —
contributor PR #682 (`@briansp2020`, `register`) folded into existing blocks `0000`/`0001`/`0004`/`0007`/`0012`/`0016`
(no block added/renumbered): 0001 top-k filter exact (`GGML_CUDA_TOP_K_FILTER=0`, 0.000000 / 100.000 %, tkh
637/637); 0002/0006 derived-mask prefill indexer + per-device token slices exact (`LLAMA_NEMOCHONK_DERIVED_MASK=0`,
`LLAMA_NC_TP_INDEXER=0`, 0.000000 / 100.000 %); 0003 shared-memory bitmap sparse lists exact (fah 36/36 identical
hashes); 0004/0005/0007 family switches — 8-head sparse tile (`GGML_CUDA_FA_TILE_Q8_SPARSE=0`, ctx3072 0.001019 /
98.502 %, control 0.001592 / 97.329 %), query-head tensor split (`LLAMA_NC_TP_ATTN=0`, 0.001271 / 98.120 %,
control 0.001236 / 98.120 %), prefill Q8_0 WMMA indexer (`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`, 0.001197 / 98.095 %,
control 0.001337 / 97.851 %).  New `LLAMA_NC_TP_CENSUS` diagnostic (model-keyed attention split + per-shape derived
prefill indexer line); PR's Nano 2x R9700 Q8_0 prefill 4162/3036/2238 -> 4842/4593/4323 t/s at 31K/130K/253K,
decode 23.33 -> 21.84 ms/step, VRAM peak 32236 -> 30671 MiB; gate 93 `scripts/gate-nemochonk-prefill.sh` PASS.

## 2026-12-28 — PR #681 NemoChonk prefill top-k sparse window: 2049..4095-cell passes attended every cell (r683)

**`WORKLOG.md` 261228.014** + [`2026-12-28-pr681-nemochonk-short-prefill.md`](2026-12-28-pr681-nemochonk-short-prefill.md) —
contributor PR #681 (`@briansp2020`, `register`) fixes `llm_graph_context::build_attn` (`src/llama-graph.cpp`, block
`0012`): the direct top-k list was passed to `FLASH_ATTN_EXT` without a dense mask for every `n_tokens > 8`, but only
the RDNA4 head-256 sparse MMA kernel consumes it, so the 2049..4095-cell ubatch passes with `-ub 1024` (and every
depth above `top_k` on other GPUs) attended to every visible cell.  Reproduced: Nano UD-Q4_K_XL 2x R9700
`-sm tensor` q8_0 `-ub 1024`, 3584-token chunks vs `LLAMA_NEMOCHONK_SPARSE_ATTN=0`: mean KLD **0.001356 -> 0.000000**,
same top token **98.392 -> 99.978 %** (control 0.001681 / 98.314 %); gate 91 gained a tight-threshold single-GPU
short-prefill KLD arm (pre-fix 0.001276 / 98.437 %, fixed 0.000000 / 100.000 %); numeric row
`r683-nemochonk-sparse-short-prefill`.

## 2026-12-28 — PR #679 RDNA4 4-head lightning-indexer kernels and Q8_0 KV/indexer decode paths (r680)

**`WORKLOG.md` 261228.008** + [`2026-12-28-pr679-rdna4-indexer-q8-decode.md`](2026-12-28-pr679-rdna4-indexer-q8-decode.md) —
contributor PR #679 (`@briansp2020`, `register`) adapted into blocks `0000` + `0012`: 0001 RDNA4 batch/pack
indexer arms are bit-identical (110/110 F16/F32 harness hashes, F16 KLD 0.000000 / 100.000 %; 131K F16 KV prefill
2851 -> 3002 t/s); 0002 adds the Q8_0 K/V sparse tile kernel at decode/verify width; 0003's Q8_0 indexer WMMA path
is **limited to decode/verify width** (`tokens <= 8`) after the PR's all-width prefill dense score matrix measured
+1.7 GiB VRAM and OOM'd the 2x R9700 262144-context `-ub 2048` shape.  Adapted decode/verify (2x R9700 Nano Q8_0
KV MTP-3): 131K decode 95.8 -> 116.4 t/s (ms/step 28.14 -> 24.88), 32K 106.3 -> 111.3 t/s, prefill flat and VRAM
baseline; family-switch rows 0.000569 / 99.218 % and 0.000447 / 99.072 %; gate 91 PASS (37 checks),
LIGHTNING_INDEXER 374/374, FLASH_ATTN_EXT 8167/8167.

## 2026-12-28 — PR #678 RDNA3_0 Q4_K `x2_half` from 27M weights at 8 columns (r678)

**`WORKLOG.md` 261228.003** + [`2026-12-28-pr678-q4k-x2half-27m.md`](2026-12-28-pr678-q4k-x2half-27m.md) —
contributor PR #678 (`@briansp2020`, `register`) adapted into block `0007`: `mmvq_use_x2_half()` now takes
`ncols * nrows >= 27M` at **8 columns only**, while 7 columns keep the 48M `mmvq_q4k_wide_large` floor (the PR
proposed 27M for both; the 7-token 8192x5120 shape regressed +4.4..6 %).  gfx1100 stock-vs-adapted per-kernel
sweep: 27.3M cols 8 37.99 -> 36.21 and 35.68 -> 32.78 us (-4.7 / -8.1 %), 37.7M 46.58 -> 41.28 (-11.4 %), 41.9M
51.75 -> 50.56 (-2.3 %), outputs hash-identical; Glimmer + DFlash2 `n_max 7` decode +1.1..1.5 %, batched-bench
B8 TG +8.7 %; prefill A/B **-0.000000 / 100.000 %**; gates 80/85 on gfx1201/gfx1100/gfx1151, `MUL_MAT`
4126/4126 gfx1201 (pre-existing unrelated gfx1100 BF16 failure `TODO` #506).

## 2026-12-27 — PR #674 Muse Glimmer sandwich norms fused into one launch (r674)

**`WORKLOG.md` 261227.033** + [`2026-12-27-pr674-glimmer-sandwich-norms.md`](2026-12-27-pr674-glimmer-sandwich-norms.md) —
contributor PR #674 (`@briansp2020`, co-author) folded into block `0011`: `rms_norm_post_pre_f32` /
`ggml_cuda_rms_norm_post_pre_try_fuse()` runs Muse Glimmer's `RMS_NORM MUL ADD` post norm + residual and the next
`RMS_NORM MUL` with its Q8_1 rows as one launch for 1..8 rows, bit-identical on RDNA3_0/RDNA4 (`GGML_CUDA_FUSE_NORM_PP`:
unset = on for RDNA3_0/RDNA4, `0` off, `1` every arch; `GGML_CUDA_FUSE_NORM_PP_CENSUS=1`).  Glimmer 1.5 30B
UD-Q4_K_XL 1x R9700 interleaved on/off: **36.85/36.87 vs 36.01/36.00 t/s (+2.35 %)**, gfx1100 49.08 vs 48.37 (+1.47 %);
103 fused chains; KLD **0.000000 / 100.000 %** at ub1+ub8 on gfx1201 and ub8 on gfx1100; width probe identical;
RDNA3_5 stays off (forced `=1` -0.000002 / 100.000 %); gate 92 `scripts/gate-glimmer-norms.sh` PASS.

## 2026-12-27 — issue #676 pinned split-after-down on cache-off and the 16 GiB recommendation (r673)

**`WORKLOG.md` 261227.031** + [`2026-12-27-issue676-pinned-split-lowmem.md`](2026-12-27-issue676-pinned-split-lowmem.md) —
GitHub issue #676 (`@zbldr`, gfx1101 RX 7800 XT 16 GiB, `-ncmoe 8 --host-experts pinned`, upstream ClassLRU via a
reporter arg toggle) bisected a regression to r664.  The r664 `ffn_down`-name split merges gate+up into one larger
split set on Qwen4/Flash-Next (`n_ff < n_embd`: Swift tables are down 110 MiB, gate/up 66 MiB each; old `ne0>ne1`
matched gate/up and missed down).  r673 keeps the name rule with the delivery cache active and closes a split after
every routed host-weight op again on the cache-off (streamed) path; pool-backed skip unchanged.  Exact Swift model,
gfx1100 16 GiB emulated: ClassLRU split 8->24 tables, cold 3977-token pp 1618-1631 -> 1654-1663 t/s, hit-571 pp
1027-1041 -> 1043-1056; the reporter's 17 % gfx1101 delta did not reproduce here (gfx1201 split arms within 1 %);
text identical `79 chars sha=8dbb49155be7`, NemoChonk anchor `117 chars sha=77e8cc853f26`.  Delivery arena beats
ClassLRU on this low-memory shape: explicit 1536 173.28 vs 173.74 sustained gen, auto arena (drop
`--moe-cache-mib`, 1854 MiB) 175.04, and auto + `--spec-draft-mtp-vocab auto` **180.82 (+4.1 %)** with ~3-4 %
higher prefill.

## 2026-12-27 — PR #673 RDNA4 dense NVFP4 on MMB default ON (r672)

**`WORKLOG.md` 261227.030** + [`2026-12-27-pr673-mmb-nvfp4-dense-rdna4.md`](2026-12-27-pr673-mmb-nvfp4-dense-rdna4.md) —
contributor PR #673 (`@briansp2020`, `register`) folded into block `0006`: NVFP4 joins the RDNA4 MMB weight-type
and dense masks via `mmb_nvfp4_rdna4()`, default ON (`GGML_CUDA_MMB_NVFP4=0` restores MMQ), routed `MUL_MAT_ID`
stays on MMQ and gfx11 masks are unchanged.  The arm is a BF16/WMMA numeric exception default ON on RDNA4 while
opt-in on RDNA3/3.5 (maintainer-approved recorded cross-arch exception `r672-rdna4-dense-nvfp4`).  Qwen3.8-27B-NVFP4-Q8_0
1x R9700 A/B: pp512/pp2048 **+3.7/+3.5 %** at ub 512 and **+4.2/+9.6 %** at ub 2048, decode flat; numeric point
**0.000960 / 98.990 %** (base PPL 5.4749), canonical Q8_0 gate **0.000000 / 100.000 %**; `test-backend-ops -o
MUL_MAT` 3796/3796; validate-set, coherence, cross-arch builds and release gates clean.

## 2026-12-27 — PR #672 F16 KV decode/verify-width sparse attention uses the sparse tile kernel (r671)

**`WORKLOG.md` 261227.028** + [`2026-12-27-pr672-nemochonk-f16-sparse-decode.md`](2026-12-27-pr672-nemochonk-f16-sparse-decode.md) —
contributor PR #672 (`@briansp2020`, `register`) adapted into block `0012`: F16 K/V at decode/verify width
(`n_tokens / k->ne[3] <= 8`) takes the dense top-k mask branch with `attn_n_kv_max = n_top`, selecting the F16-only
sparse tile kernel; non-F16 KV types keep the r667 `kv_rows` form and `LLAMA_NEMOCHONK_DECODE_SPARSE=0` still
restores the dense fallback for every type.  2x R9700 F16 KV A/B vs the r670 default (NemoChonk UD-Q4_K_XL, MTP-3):
ms/step 32K/131K/261K **23.23 -> 22.35**, **27.90 -> 25.20**, **32.12 -> 27.62**; plain 32K/131K **14.08 -> 13.17**,
**14.59 -> 14.23** ms/token.  F16 numeric point `r671-nemochonk-decode-sparse-f16` **0.000054 / 99.805 %** (base PPL
7.2074); gate 91 gains F16 anchors (`c9756d944848` default vs `6dc6594e5d70` nospares) and decode-width sparse-FA
census arms; canonical prefill-logit gate, coherence and cross-arch builds clean.

## 2026-12-27 — PR #671 unified-KV scattered compaction reads cells in windows (r670)

**`WORKLOG.md` 261227.025** + [`2026-12-27-pr671-kv-park-windowed-reads.md`](2026-12-27-pr671-kv-park-windowed-reads.md) —
contributor PR #671 (`@briansp2020`, `register`) folded into block `0012`: `cells_move()` no longer falls back to
one synchronous read per consecutive run when the coalesced range exceeds `2 * n`; gaps up to 256 cells are read
through and windows span at most `max(n, 4096)` cells (host buffer sized by the largest window; write side
unchanged).  Local 2-GPU tensor 4B (4 interleaved slots then solo): 400 tokens 0.70 -> 0.30 s; 1,000 tokens
1.45 -> 0.43 s; the contributor's Flash-Next 2x R9700 table is 4,000 tokens 6.38 -> 1.83 s (compaction 4.36 ->
0.04 s).  No arithmetic change; `gate-park-idle-slots.sh`, `gate-ckpt-reuse.sh`, `gate-state-pipe.sh` and the
canonical prefill-logit gate PASS; coherence and cross-arch builds clean.

## 2026-12-27 — host-expert coverage: cgroup-aware loader figure, visible verdict, `/props`, `-lme` guard (r666)

**`WORKLOG.md` 261227.017** + [`2026-12-27-host-expert-coverage-cgroup.md`](2026-12-27-host-expert-coverage-cgroup.md) —
the 56 GiB cgroup rig (`archive/work/bench-56gb/run.sh`) now sizes the loader from **55.7-55.9 GiB** instead of the host's
~78 GiB (`host_experts_available_bytes` and `pool_available_ram_bytes` walk cgroup v2 ancestors); the RESOLVED
pool WARN leads with `MIRROR` / `NEAR-MIRROR` / `COMPLEMENT` + coverage + `fills: buffered`/`O_DIRECT` and is
exposed in `/props` as `host_experts`; an explicit `-lme N` WARN names the set size, byte coverage, mirror value
and available memory (`-lme 52` -> set 46.84 GiB, 100.0 %, `-lme 47`, 55.9 GiB available).  **Finding:** with the
shipped `MOE_HOST_LIMIT_FRAC=80`, 80 % of 55.8 GiB is 44.6 GiB < the 46.84 GiB set, so `-lme auto` still lands
partial (95.3 %, `COMPLEMENT 488/512`); a mirror needs `MOE_HOST_LIMIT_FRAC>=86` or `-lme 47`/`mirror`.
`validate-set.sh` PASS; gate 21 `gate-host-pool.sh` 64/64 (`83d058e8af9c`); `gate-host-read-transport.sh` 33/33
(`bcff534f778e`); `check-shlib-symbols.sh` 16/16; all build rc 0.

## 2026-12-27 — NemoChonk decode-width fused indexer + sparse attention and the covering host-pool partial repair (r667)

**`WORKLOG.md` 261227.020** + [`2026-12-27-nemochonk-decode-promotion.md`](2026-12-27-nemochonk-decode-promotion.md) —
two default-on promotions from `archive/work/nemochonk-prefill/` in existing blocks (`0008`/`0010`/`0012`):
`MOE_HOST_POOL_PARTIAL_REPAIR` (partial covering host pools take the sub-mirror current-routing repair path; exact,
-0.000000 / 100.000 % vs `=0`, NemoChonk UD-Q4_K_XL short MTP-3 79.3 vs 73.4 t/s) and
`LLAMA_NEMOCHONK_DECODE_INDEXER` / `LLAMA_NEMOCHONK_DECODE_SPARSE` (decode-width warp-cooperative fused indexer,
exact 0.000000 / 100.000 % at a ub=1 decode-width point; `n_tokens <= 8` routed through the `kv_rows` + compact-mask
sparse attention form, family switch 0.000509 / 98.876 %, 131K `n=512` pinned 57.2 vs 51.8 t/s plain and 63.4 vs
52.3 MTP-3).  Anchors 8K `c9756d944848` / `77e8cc853f26`, short `6ef84c3c8334` / `bf979aeb58c4`, 131K `n=64`
`271c568b23d5`; gates `gate-moe-devremap-partial.sh` (88, `pool-*` arms) and `gate-nemochonk-decode.sh` (91).

## 2026-12-27 — PR #670 restored prompt kept in the prompt cache is the last to be evicted (r665)

**`WORKLOG.md` 261227.013** + [`2026-12-27-pr670-prompt-cache-keep-last.md`](2026-12-27-pr670-prompt-cache-keep-last.md) —
the r666 keep path spliced the restored prompt-cache entry to the front of `states`, so with a full cache the
`update()` right after the restore evicted it and a second request on the same conversation still re-processed
the whole prompt.  `server_prompt_cache::load()` now splices it to `states.end()` (last to be evicted): an older
conversation is evicted instead.  Pre-fix fails the contributor's new `test_restored_prompt_stays_in_full_cache`
(second request `cache_n=0`) and the new gate-62 `keepfull` arm (`cache_n=0 prompt_n=603`); fixed passes both
(pytest module 9/9; `keepfull` `cache_n=600 prompt_n=3`, 2 restores / 2 kept / 1 full-cache eviction; full 6-arm
gate 62 PASS).  `gate-cache-disk`, `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-server-text-reuse` (20/20),
`gate-kv-admit`, canonical prefill-logit (0.000000 / 100.000 %) PASS; coherence unchanged on
gfx1201/gfx1100/gfx1151; strict 21/21 validate-set and whole-set builds rc 0 on all three arches.

## 2026-12-27 — issue #669 split-after-down and STEP3 stage-first fixes (r664)

**`WORKLOG.md` 261227.011** + [`2026-12-27-issue669-split-after-down-step3.md`](2026-12-27-issue669-split-after-down-step3.md) —
`LLAMA_NEMOCHONK_STEP3` bit 0 now requires a first wide graph of >= 2048 tokens (Flash-Next 444-token request
425.9 -> 557.7 t/s with the fix); `GGML_SCHED_SPLIT_AFTER_DOWN` identifies the down table by `ffn_down` name
(Flash-Next `n_ff < n_embd` mis-ID) and is limited to the staging pipeline + non-pool-backed pinned host masters
(the pool-backed path regressed ~35 % on the reporter's 1 x R9700).  Scheduler-only/exact; NemoChonk default vs
STEP3=0 and pinned split on/off `109 chars sha=faa959fc2aed`; canonical prefill-logit 0.000017 / 99.922 % PASS;
strict 21/21 validate-set, gfx1201/gfx1100/gfx1151 builds and coherence.

## 2026-12-27 — mixed-architecture q8 all-reduce wire (TODO #495, r663)

**`WORKLOG.md` 261227.009** + [`2026-12-27-mixed-ar-q8-wire.md`](2026-12-27-mixed-ar-q8-wire.md) —
`GGML_CUDA_ALLREDUCE=q8ce` on a mixed-architecture `-sm tensor` split through the collective module (ABI 3): the
shared q8_0/Hadamard kernels and raw forms live in `allreduce-q8.cuh`/`allreduce-hip.cu` (delivery and module one
implementation), `GGML_CUDA_AR_MODULE=0` downgrades to `mixedce` bf16 with a WARN, and `gate-mixed-q8-wire.sh`
(gate 90) passes 34/34: homogeneous module==delivery exactness KLD 0.000000/100 % at 2 and 3 ranks, mixed-pair
census/form/fallback, and the exact CPU q8 expectation on gfx1036+gfx1201 (1,048,576/1,048,576 matched, 0 neither,
ranks identical).  Mixed-pair cost KLD 0.000640 / 98.824 % vs bf16; homogeneous dynamic-loading pp2048 +2.2 % vs
default / +3.8 % module (27B Q8_0), decode flat; mixed pair is gfx1036-compute-bound so its rate is flat.

## 2026-12-27 — TODO #501 CPU-miss MoE expert pool Linux validation; stays opt-in (r662)

**`WORKLOG.md` 261227.007** + [`2026-12-27-todo501-moe-cpu-pool-linux-validation.md`](2026-12-27-todo501-moe-cpu-pool-linux-validation.md) —
Linux validation matrix for the opt-in CPU-miss pool (128K/32K coherence on gfx1201/gfx1100, 1/2/3-device
`-sm layer`/`-sm tensor` short/long decode, `-np 4` and parking server arms, MTP embedded/sidecar parity,
prefill role, gate 87 + release ladder).  The mechanism is faster and fault-free when active, but CPU and
GPU arithmetic are not bit-identical (reaching KLD 0.001368 / 98.413 %; active greedy/MTP text differs on
some shapes), so the maintainer's decision is to keep **`MOE_CPU_MISS_POOL` permanently opt-in, default
OFF**; no default-on promotion.

## 2026-12-27 — PR #667 few-row WMMA Q4_K/Q5_K scale multiply uses `ggml_cuda_mul_small` (r661)

**`WORKLOG.md` 261227.005** + [`2026-12-27-pr667-few-row-wmma-mul24.md`](2026-12-27-pr667-few-row-wmma-mul24.md) —
the 9..16-column few-row WMMA Q4_K/Q5_K scale multiply uses the 24-bit `ggml_cuda_mul_small` helper (exact:
accumulator < 2^17, 6-bit scale < 2^6, product < 2^23), bit-identical; direct GPU output hashes equal across
gfx1201/gfx1100/gfx1151, reaching ub16 prefill-logit 0.000000 / 100.000 %, canonical -0.000000 / 100.000 %.
Per-launch `test-backend-ops perf` 79872x6656 at 9/12/16 columns: gfx1201 Q4_K -5.5..-6.0 % / Q5_K
-3.9..-4.3 %; gfx1100 Q4_K -3.8..-4.1 % / Q5_K -1.6..-1.9 %; gfx1151 flat; n=8 unchanged.  Gates 80/85 PASS on
all three arches; full `MUL_MAT` 3796/3796; coherence unchanged.

## 2026-12-27 — PR #666 restored prompts stay in the prompt cache (r660)

**`WORKLOG.md` 261227.003** + [`2026-12-27-pr666-prompt-cache-keep.md`](2026-12-27-pr666-prompt-cache-keep.md) —
a restored prompt-cache entry stays in the cache at the front of the eviction list while its slot runs, so a
second request on the same conversation restores the cached prefix (`keep`: 600 of 600 tokens, prompt_n 3 vs
`keepoff`: 0, prompt_n 603 on the 4B gate arm).  Default on, `LLAMA_SERVER_CACHE_KEEP=0` restores consume-on-
restore; gate 62 gains `keep` / `keepoff` arms.  `gate-cache-ram`, `gate-cache-disk` (18/18),
`gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-server-text-reuse` (20/20), `gate-kv-admit` and prefill-logit
(-0.000000 / 100.000 %) PASS; coherence unchanged on gfx1201/gfx1100/gfx1151.

## 2026-12-26 — PR #665 unified-KV out-of-order bulk compaction (r658)

**`WORKLOG.md` 261226.028** + [`2026-12-26-pr665-kv-park-bulk-move.md`](2026-12-26-pr665-kv-park-bulk-move.md) —
`cells_move()` reads each tensor's rows once, reorders them in host memory (read-ahead capped at 2x moved rows)
and writes once; `seq_compact()`/`park_move()` use it beyond 32 block copies, and the old cell-by-cell scratch
path is gone.  Local 44-block compaction A/B was neutral on 1 GPU / layer and 36 % faster on 2-GPU tensor;
`gate-park-idle-slots.sh`, `gate-ckpt-reuse.sh`, `gate-state-pipe.sh` and prefill-logit (0.000000 / 100.000 %)
PASS; coherence unchanged on gfx1201/gfx1100/gfx1151.

## 2026-12-26 — server `pool_groups` / `pool_unit` embeddings API validation (r654, TODO #500)

**`WORKLOG.md` 261226.020** + [`2026-12-26-r654-pool-groups-server-test.md`](2026-12-26-r654-pool-groups-server-test.md) —
the upstream `tools/server/tests/unit/test_embedding.py` module read **54/54 PASS** on the final r654 tree
(gfx1201 / ROCm 10.2), including all 18 `pool_groups` / `pool_unit` cases (mean/cls/last pooling, token and byte
units, 64-span cap, 12 invalid-range/request refusals).  No delivery code change was needed; TODO #500 retired.

## 2026-12-26 — PR #661 Q8_1 cache offset-view key walk (r654)

**`WORKLOG.md` 261226.018** + [`2026-12-26-pr661-q8-1-key-offset-view.md`](2026-12-26-pr661-q8-1-key-offset-view.md) —
two offset views of one parent shared a Q8_1 cache entry because the view-key walk compared with the key it
already stood on (`src1_key == src1` on the first turn) and always overshot one step.  The new
`test-backend-ops` case `MUL_MAT_OFFSET_VIEWS` reads **0/24** pre-fix and **24/24** post-fix; `MUL_MAT` 3796/3796;
canonical prefill-logit 0.000000 / 100.000 %; coherence unchanged on gfx1201/gfx1100/gfx1151.  Latent
correctness repair: no fleet model was found with an offset view as `MUL_MAT` `src1`.

## 2026-12-25 — PR #645 CPU-miss MoE expert pool assessment (r642, opt-in default OFF)

**`WORKLOG.md` 261225.026/.027** + [`2026-12-25-pr645-moe-cpu-miss-pool.md`](2026-12-25-pr645-moe-cpu-miss-pool.md) —
Qwen3.6-35B-A3B Q4_K_M, 1 GPU, `-ncmoe 40`, 1024 MiB arena, heat prior pinned: real-text 1024-token
greedy generation off 36.9 t/s vs opt-in 44.9 t/s (+21.7 %) with different greedy text; 2/4/8 GiB arenas
neutral; synthetic random-token `llama-bench -p 512 -n 1024` off ~50 vs auto 36.8 t/s (-26 %) and
timing-dependent (57.9 vs 36.8 on repeat); opt-in prefill-logit KLD 0.001368 / 98.413 % (base PPL
7.7226). Shipped opt-in default OFF with gate 87 `scripts/gate-moe-cpu-pool.sh`; campaign
[`wip/moe-cpu-overlap/`](../wip/moe-cpu-overlap/README.md) reopened for the auto-policy, graph/fault,
concurrency and long-context follow-ups.

## 2026-11-19 — a fusion's overlap test must test the buffers the kernel reads: the GDN conv + q/k norm fold on a deferred conv-state gather (r320, PR #316)

**`WORKLOG.md` 261119.004** + [`2026-11-19-gdn-norm-deferred-gather.md`](2026-11-19-gdn-norm-deferred-gather.md) —
the contributor's premise (every DFlash2 verify call refused, -0.7 ms/cycle) belongs to a tree from before r244:
since then the one-kernel `gdn_conv_store` owns that band and already writes `q_out`/`k_out`, so the matcher is never
entered (census: `GDN_CONV_STORE T=2/4/8/5/6/3/9`, no matcher entry; same for `draft-dflash,ngram-mod` and
`draft-mtp-adaptive`).  The mechanism is real in the arms that do **not** take the rollback store: with a deferred
conv-state gather the direct conv reads the cache row and never `m.state->data`, the allocator puts the q `SCALE`
output over that dead node (the spans are `128*nk*T` against `3*C`, colliding from `T=6`), and the matcher refused.
Measured refusals: `ngram-mod` `T=8/11/16`, `ngram-cache` `T=6,9`, `ngram-map-k` `T=16`, `draft-simple` `T=6,7,8`,
width probe `W=6,7,8`.  The matcher now tests the **cache tensor** in exactly that case (stricter than the
contributor's skip).  Worth **0.02 %** of decode on the one delivery arm that reaches it (38 692.4 -> 38 685.6 ms
over 2048 tokens, 5 interleaved pairs, against 39 262.4 ms fold-off), i.e. a correctness fix; the width probe's
`W=1..8` hashes are unchanged, so the non-vacuity instrument is the matcher census.

## 2026-11-19 — the FA tile kernel's KV split must be a run constant, not a function of the padded KV extent (r319, issue #330)

**`WORKLOG.md` 261119.003** + [`2026-11-19-fa-split-boundary-purity.md`](2026-11-19-fa-split-boundary-purity.md) —
on a 3-device `-sm tensor` split `--spec-type none` and `--spec-type draft-mtp` emitted different greedy text
(q8_0 prose `120c74935967` against `c1f9d0b3f5b6`, bf16 reasoning `7dca501eeb0e` against `759c1a4515c6`).  At the FA
op `K->ne[1]` is `GGML_PAD(used, 256)` computed after the batch is applied, so a W-row verify sees `pad(p+W)` against
the decode's `pad(p+1)`; the tile launcher's KV split `parallel_blocks` **is** the reduction order and was chosen
from `ntiles_KV`, so at a 256-cell multiple the verify took a different split (176 against 175) and the logits moved
by up to **0.232868** -- a greedy near-tie flipped.  The split is now `min(P_const, ntiles_KV)` for `Q->ne[1] <= 8`
(`P_const` = the search's one-full-wave value), exact by construction; `GGML_CUDA_FA_SPLIT_CONST=0` is the pre-fix
control and reproduces the old pair byte for byte.  Only the plain 3-device tensor arm moves, and decode is flat at
every depth to 131k (tg128 46.6 / 45.6 / 42.3 / 39.3 / 36.8 / 34.6 at d0/8k/32k/65k/98k/131k).  The width probe gained
a **256-cell-boundary** prefix arm (the flat arm on a 256-multiple prefix cannot see this class: it read PASS through
r318); pre-fix the boundary arm reads **0.232868** (q8_0) / **0.196008** (bf16), post-fix **0**.  Gate:
`scripts/gate-spec-purity.sh`.

## 2026-10-29 — the derived kq mask for batches of several sequences (r172, PR #247)

**`WORKLOG.md` 261029.003** + [`2026-10-29-derived-kq-multiseq.md`](2026-10-29-derived-kq-multiseq.md) —
`--parallel > 1 --kv-unified` gives each of the ubatch's sequences its own position range (`k * 2^23`), so the one
predicate `tok_lo <= cell_pos <= tok_hi` stays exact for a multi-sequence batch with **no kernel change**, and a
context no longer reserves the packed mask it could not consume: **-1.031 GiB device and -0.937 GiB pinned host** at
`-c 245760 -ub 2048 --parallel 2 -ctk/-ctv q8_0` (dense 27B), with two concurrent 16K prefills unchanged (26.96 vs
27.23 s at 1 GPU, 17.07 vs 17.09 s at 2 GPU `-sm tensor`) and a 112K-resident decode beside a 16K prefill unchanged
(13.97 vs 13.96 s).  The predicate is the packed one, verified cell by cell (0 mismatches on dense 27B at 1 and 2 GPU
tensor, Qwen3.5-4B hybrid, Gemma4-12B and gpt-oss-20b iSWA, 4 sequences per perplexity batch) and at the logits
(**0.000000 / 100.000 %** at f16 and q8_0 KV), with `plain == draft-mtp` intact.  Two negatives are recorded there: it
buys nothing on qwen4exp/Flash-Next (its QSA builder keeps the packed mask anyway) and a server that really shares
prefixes through `llama_memory_seq_cp` latches once and keeps the packed mask.

## 2026-10-29 — MMB owns what MMB claims: the pair fusion's stand-down predicate (r171, `TODO` #115 closed)

**`WORKLOG.md` 261029.001** + [`2026-10-29-mmb-pair-ownership.md`](2026-10-29-mmb-pair-ownership.md) —
`mul_mat_q_pair` stood down for MMB on a weight-*type* test while the mmb dispatch, the fused-GLU matcher and the
mmq triple decide on the *shape*, so on every shape MMB declines (`T < mmb_min_t()`, `n_used > 64`, ...) the pair
had already stood down and the triple served the gate+up pair.  Both pair arms now ask
`ggml_cuda_mmb_supported_mm()`/`_supported_mmid()` (the dispatch predicates, a superset of the fused-GLU one), which
also closes a latent hole in the optimizer's BF16-only activation marking, and the marking pass no longer elides an
activation with a routed `MUL_MAT_ID` reader.  Measured **inert-to-neutral**: gfx1201 byte-identical text on 27B
Q8_0 / 35B-A3B Q4_K_M (1 and 3 GPU) / LFM2 Q6_K with prefill-logit KLD 0.000000 / 100.000 %; gfx1151 pair == triple
== unfused == `GGML_CUDA_MMB=0` byte-identical, pp512 pair vs triple 3379/3399 vs 3348/3407 (LFM2) and
2304/2312 vs 2296/2313 (35B-A3B).  The exercise also found a first-cut **SIGSEGV** (a null `src[1]` probed on an
arbitrary node pair) that only gfx1151's Flash-Next warm-up graph hit.

## 2026-10-26 — decode graphs replay: the graph-cache key must name the layer, not only the activation (r149, TODO #107 closed)

**`WORKLOG.md` 261026.007** + [`2026-10-26-graph-replay-keys.md`](2026-10-26-graph-replay-keys.md) —
`ggml_cuda_graph_key` was `(first node data, n_tokens)`, and under a split mode every layer's subgraph can
begin on the same activation buffer, so one entry served them all and each layer was compared against the
previous layer's properties.  The key now also carries the subgraph's **weight identity** and a structural
signature.  2x R9700 x8, Flash-Next IQ4_NL `-sm tensor -ncmoe 48`, 2000-token decode: **37.7 -> 42.8 t/s
(+13.5 %)** and `properties_changed` 452439 -> 28; +12.0 % on the same shape at 3 devices, +1.4-2.0 % with a
draft, flat on 1 GPU / 2-3-device dense / `-sm layer` / `llama-bench tg128`; **-6..-9 % on a 3-device
tensor-split dense *plain* decode**, which `GGML_CUDA_ALLREDUCE=internal` removes (`TODO #109`).  Text is
byte-identical in 10/10 config pairs and draft acceptance is bit-identical; prefill KLD 0.000000.

## 2026-10-26 — the qwen4exp HC fused ops must reproduce the model's chain, and the arms are the oracle (r148, issue #228)

**`WORKLOG.md` 261026.006** + [`2026-10-26-hc-fusion-arms.md`](2026-10-26-hc-fusion-arms.md) —
`GGML_OP_HC_MIX` published the **raw** inject scatter logit while `GGML_OP_HC_COMBINE` divided it by `hc`
again.  That pair is self-consistent, so the Q8_0/BF16-hc models (which take both fused halves) stayed
right — but `LLAMA_FUSED_HC_MIX` / `LLAMA_FUSED_HC_COMBINE` select the halves **independently**, and the
`6050b467c` re-base had inverted the convention under the ops (upstream's chain now emits `inject/hc` and
the combine applies only `2*sigmoid`; v14 emitted it raw with the scale in the combine).  Measured on
gfx1151 (halo): every hc-down quant that is not Q8_0/BF16 (Flash-Next Q5_K_M, IQ4_NL) degenerated into a
greedy repetition loop at default config, and a BF16-hc model (GSQ-RCO IQ3_XXS) produced an **empty
generation** with the documented `LLAMA_FUSED_HC_COMBINE=0` kill-switch.  After the fix all four arms (plus
the CUDA-side chain fusions and the DSV4 HC pre arm) are **byte-identical to the unfused chain** on all
three GGUFs, the BF16-hc default is **bit-identical before vs after**, and the fusions keep their value
(decode tg64 34.78 vs 31.73 t/s with both arms off, +9.6 %, prefill flat).  New gate:
`scripts/gate-hc-fusions.sh`.  Rule: `GREEDY-PURITY.md` §61.

## 2026-10-26 — the rms_norm float4 reduction is opt-in; the strided reduction is the default again (r145, issue #229)

**`WORKLOG.md` 261026.002** + [`2026-10-26-rms-norm-float4-ab.md`](2026-10-26-rms-norm-float4-ab.md) —
upstream #29720 (adopted by the r127 re-base) replaced `rms_norm_f32`'s strided scalar reduction with a
float4 one.  Measured on gfx1201: it is worth **+1.0-2.7 % prefill and ~0 % decode** (27B 1 GPU pp2048
1403 vs 1366, pp512 1397 vs 1371, pp8192 1341 vs 1316, tg128 30.89 vs 30.87; 35B-A3B pp2048 4976 vs 4922;
27B 3 GPU tensor pp2048 1990 vs 1972) — but a reduction-order change is a *numerics* change, and MTP draft
acceptance is a discrete function of it: **+0.7..+1.3 points** on this box's default arm (27B, 5.2 k and
94 k contexts) versus **0.611 vs 0.792 acceptance, −18 % t/s** on the same model with the SSM decode
fusions disabled (the shape the issue reporter runs), and **−7..−9 % tg** on his box.  The arms are pure in
every case (`plain == draft-mtp` byte-identical), so it is a payload-dependent lottery, not a defect.  The
default is therefore the **strided** reduction (which is also what the decode-band norm fusions are
bit-identical to); `GGML_CUDA_RMS_NORM_VEC=1` opts into float4.  Rule: `GREEDY-PURITY.md` §60.

## 2026-10-26 — where a 2-GPU out-of-VRAM MoE decode token actually goes (r144, block 09 diagnostics)

**`WORKLOG.md` 261026.001** + [`archive/work/moe-cpu-overlap/FINDINGS-2026-10-26.md`](../archive/work/moe-cpu-overlap/FINDINGS-2026-10-26.md)
— the O0 measurement that retired `TODO #36` (genuine CPU/GPU overlap for the MoE misses).  2x R9700 on
the **PCIe 5.0 x8** root ports (`HIP_VISIBLE_DEVICES=0,2`), Qwen3.8 Flash-Next IQ4_NL (100.4 GB, 512
experts x 10 used -> 64.8 GB of expert weights, 85.4 % slot residency at the auto arena), **2000-token**
generations with a frozen heat prior:

| arm (`-ncmoe 48`, `-fa 1`, q8_0 KV) | t/s | ms/token | access hit | expert H2D |
|---|---:|---:|---:|---:|
| `-sm tensor`, auto arena (85 % residency) | 35.53 | 28.15 | 99.74 % | 3.3 MiB/tok |
| `-sm tensor`, `MOE_EXPERT_CACHE_MIB=8192` (25 %) | 34.04 | 29.37 | 98.71 % | -- |
| `-sm tensor`, `MOE_EXPERT_CACHE_MIB=2048` (6 %, the floor) | 34.44 | 29.04 | 95.66 % | 55 MiB/tok |
| `-sm layer`, auto arena | 25.73 | 38.86 | 99.48 % | 6.6 MiB/tok |
| `-sm tensor`, `GGML_CUDA_DISABLE_GRAPHS=1` | 35.14 | 28.46 | -- | -- |

Two conclusions worth keeping: **the expert misses are not the cost** (14x smaller arena = 0.9 ms of a
28 ms token; 3.3 MiB/token of H2D at ~28 GB/s is 0.12 ms), and **the token is dispatch-bound** — 297
`graph_compute` calls / 12 258 node dispatches per token = 13.5 ms of host time, with the decode graph
captured but never replayed (93 % `properties_changed`; hence `DISABLE_GRAPHS` costs nothing).  Also:
`-sm tensor` is **+38 %** over the `-sm layer` CLI default on this shape.  Follow-up: `TODO #107` /
`archive/work/graph-replay-placement/` (closed by r149's graph-cache key).

## 2026-10-25 — the expert cache at a model teardown (block 12, r143)

**`WORKLOG.md` 261025.017** — a table whose host master was freed by `llama_model_free` stayed registered,
and the deferred arena sizing read it: a host memcpy SIGSEGV in `fill_slot_from_host` (reproduced on
Flash-Next GSQ, 2 GPU `-sm layer -ts 59,41 -ncmoe 24`, where a `-ts` *list* makes llama-bench run one test
per value and reload the model between them; `--host-experts pool` failed identically).  `llama_model_free`
now drops the model's tables and un-sizes the cache, so the next model sizes on its own first band pass
instead of running uncached.  Single-model runs unchanged (same cache lines, same text, pp4096 570.20 ->
569.91 t/s).  The same record carries the reporter's **IQ3_S** arm for r142: pp8192 **2185 -> 2255 t/s
(+3.2 %)** at 31.5k **2134 -> 2197 (+2.9 %)**, `HC_POST=0` **+2.2 %**, PPL and greedy text unchanged.

## 2026-10-25 — qwen4exp HC mixer: the inject GEMM must sit beside the down GEMM (block 11, r142)

**[2026-10-25-qwen4exp-hc-inject-adjacency.md](2026-10-25-qwen4exp-hc-inject-adjacency.md)** —
issue #226 follow-up.  The backend's per-graph BF16 src1 cache holds one converted tensor, so the mixer's
two BF16 GEMMs over the same F32 `xn` only share it while they are **adjacent in the graph**; #31028's
emission order (inject last, behind the gate GEMM whose src1 evicts the entry) converted
`[hc*n_embd, n_tok]` twice per mixer.  Flash-Next GSQ-IQ3_XXS, 3 GPU `-sm tensor`, all-VRAM: pp8192
**2208 -> 2284 t/s (+3.4 %)**, pp2048 +3.2 %, pp31500 **2158 -> 2228 (+3.2 %)**, and the trace shows the
`convert_unary_cont_vec4<float,bf16>` launches on `xn` **4560 -> 2280** (274 -> 85 ms in one pp2048 pass).
Bit-identical throughout (PPL to the last digit, 24/24 chunk PPLs, 7/7 greedy cells, fused-vs-chain KLD
-0.000000 / 100.000 %); `GGML_CUDA_BF16_SRC1_CACHE=0` is the mechanism control.

## 2026-10-23 — PR #206 promotion: MTP prompt-tail readback skip (block 02, r118)

**[2026-10-23-pr206-mtp-tail-readback-promotion.md](2026-10-23-pr206-mtp-tail-readback-promotion.md)** —
with `LLAMA_MTP_INGEST_TAIL=4096`, a prompt ubatch entirely below the ingested tail no longer forces the
MTP hook's `llama_get_embeddings_nextn()` (whose `ctx->synchronize()` drained both backends after every
prompt batch) or the target's nextn readback.  31,476-token prompt, 2x R9700, Flash-Next IQ3_XXS + shared
Q8_0 MTP head: prefill **1488.3 -> 1506.8 t/s (+1.24 %)**; the `LLAMA_MTP_TAIL_READBACK=0` arm lands at
1490.0 (+0.1 %, i.e. r117).  Identical greedy text and identical draft counts (177/364) on every load,
decode flat, prefill logits bit-identical, no change at all with the tail unset.  Also records the 2x2
that splits the win (most of it is the drain the hook used to force, not the 21 MB copy) and the side
finding that `decode()`'s per-ubatch `sync_readback` only runs when another ubatch follows.

## 2026-09-27 — block 06 tiny-CPU-graph heuristic vs CPU-offloaded FFN (issue #52, r13)

**[2026-09-27-block-06-tiny-cpu-graph-issue52.md](2026-09-27-block-06-tiny-cpu-graph-issue52.md)** —
the r8 single-thread heuristic sized a graph by its node outputs, so a CPU-offloaded FFN chunk ran on
one thread (r12 3.22 t/s); the r13 fix also counts node inputs (4.76-5.02 t/s, matching the
kill-switch's 4.82-4.95), with `GET_ROWS` `src0` exempt.  Same-seed greedy text byte-identical on/off.

## 2026-09-20 — Qwen3.8-Flash-Next IQ4_XS prefill: delivery base vs the `mmb` WIP

**[2026-09-20-qwen4exp-iq4xs-prefill-wip-vs-base.md](2026-09-20-qwen4exp-iq4xs-prefill-wip-vs-base.md)** —
prefill (`-n 0`) on the 94 GiB qwen4exp model, gfx1151/ROCm 7.14, bf16 KV, `-b/-ub 2048`, `-r 3`, across
the **true delivery base** (`8a2567e1e`, unmodified — built in a separate worktree) and two WIP arms:
MMB/HC16 off and all gates on.  Headline: the WIP is **+32 % at pp2048 and +43–48 % from pp4096 to
pp32768** end to end, of which ~+14–16 % at 8K–32K is the WIP's always-on work (qsa3, always-QSA,
non-temporal, indexer) and ~+27–29 % is MMB/HC16.  Also records the base's pp4096 QSA dense-shortcut
cliff that the always-QSA flip removes.  Read it before quoting any prefill delta: the older "MMB off"
arm was the WIP tree with only the MMB gates off, **not** the delivery base.

## Adaptive MTP — four-workload records

**[2026-12-11-r487-mtp-4axis.md](2026-12-11-r487-mtp-4axis.md)** is the **r487 re-record** made when the fused MoE
router was made bit-exact (`TODO` #464, `INVARIANTS.md` r487): the four axes on Qwen3.6-35B-A3B UD-Q4_K_M with a
**same-session A/B against the pre-fix build**, because acceptance is a per-shape statement and cannot be compared
across a change.  Result: acceptance moves by at most **-1.3 points** (R 0.76243, P 0.77074, C 0.87505, K 0.98148) and
throughput by <= 1 %, so a routing fix does not disturb MTP.  These are the r487 baselines; do not compare them to the
older tables (200 revisions of drafter tuning separate them).

**[2026-09-15-adaptive-mtp-tuning.md](2026-09-15-adaptive-mtp-tuning.md)** is the **current**
adaptive-MTP controller record: it replaced the mean-reverting table with the **credit bucket** and
tuned it (the block-01 amendment).  Read this one for the delivery's controller numbers.

**[2026-09-13-adaptive-mtp-4-axis-n12.md](2026-09-13-adaptive-mtp-4-axis-n12.md)** is the
authoritative four-workload measurement of the **pre-tuning table controller**:
`draft-mtp-adaptive` at its recommended **ceiling 12** (the
2026-09-13 clamp relaxation), across the R/P/C/K workloads, at a realistic **`-n 3000`** with
reasoning pinned per axis (`--reasoning off` for P/C/K).  Against fixed `n3` it is reasoning
-1%, prose +13%, code +28%, recall +61%; a 256-token run measured the warm-up and inverted the
code ranking.  It supersedes all earlier adaptive records -- both the `n_max <= 7` clamp and the
`-n 256` / default-reasoning protocol were artifacts.  **Beware (2026-09-17):** its prose acceptance
(0.50654) is the *table's*; the delivery credit bucket's is 0.60232, so cite this record as the table
arm, **not** as "the delivery".  **Beware (2026-09-18):** its ceiling 12 is for **UD-Q4_K_XL on one
card** -- on a Q8_0 27B with a 2-card `-sm tensor` split, 12 *loses* to 7 (-5.8 % on the code prompt),
so treat the ceiling as shape-dependent (single card ~9, multi-GPU 6-7) and see the caveat in
[mtp-adaptive-methodology.md](mtp-adaptive-methodology.md).  The gate protocol (length, reasoning,
baselines) lives in [mtp-adaptive-methodology.md](mtp-adaptive-methodology.md).

## Block 12 — hybrid all-reduce env matrix (2026-08-30)

**[block12-hybrid-ar-matrix.md](block12-hybrid-ar-matrix.md)** — the
`GGML_CUDA_ALLREDUCE` (hybrid / nccl / internal / none) x
`NCCL_P2P_DISABLE` (0/1) matrix on 2x R9700 (gfx1201), ROCm 7.14, at
depth-16384: hybrid wins prefill (1620 t/s), internal/none unchanged by
P2P (as designed), RCCL legs lose ~6% with P2P disabled.

## 2026-09-13 — Qwen3.8-27B Unc Q8 ngram-mod 16/2/96

**[2026-09-13-qwen38-unc-ngram-mod.md](2026-09-13-qwen38-unc-ngram-mod.md)** — HIP 12-set, 2× R9700. Stock `--spec-type ngram-mod` with **n-min 2** drafts on dense Unc (farm 24/48/64 did not). Prefill ≈ nospec; MTP n-max 3 still wins unique-prose median. Not qwen4exp managed-ngrams.

## v2 — the current results (llama-benchy live-server suite)

**[v2-results.md](v2-results.md)** is the canonical results document:
24 throughput rows (16 ROCm + 8 Vulkan) × f16/bf16 KV, plus 18 PPL
corners.

Full matrix: build (master `fe235f434` vs rdna-boosts `a265041b1`) × KV
cache (f16 vs bf16) × 4 model/card sets (1-card Q6_K, 1-card Q4_K_XL,
2-card Q8_0, 3-card Q8_0), on both ROCm and Vulkan.

- **[v2-results.md](v2-results.md)** — the headline numbers, tables, and analysis.
- **All charts on one page**: [graphs/ALL-CHARTS.md](graphs/ALL-CHARTS.md)
  (16 charts, split by KV type: 3 series per chart, red=master,
  amber=boosts, blue=vulkan).
- **[benchy-methodology.md](benchy-methodology.md)** — protocol (llama-benchy
  v0.4.0, `--pp 2520 --tg 240 --depth 0 4096 8192 16384 32768 65536 131072
  --no-cache --runs 2`), harness validation, and why it matches v1.
- Harness: [`scripts/`](scripts/) (`benchy-run.sh`, `run-benchy-suite.sh`,
  `run-benchy-vulkan-suite.sh`, `run-all.sh`, `run-vulkan-all.sh`,
  `benchy-json-to-md.py`, `make-v2-graphs.py`).
- Raw data: [`results/benchy/`](results/benchy/) (per-row JSON + md) and
  [`results/ppl/`](results/ppl/).

### v2 headline

Master's ROCm BF16 KV silently degrades decode with depth (−2% shallow to
**−39 to −51% at 128K**); rdna-boosts fixes that and goes further — its
BF16 config is **faster than master-f16 at every depth and more accurate
(PPL) on every model**, and even its f16 config beats master-f16 at the
same KV type. Vulkan is a genuine native-BF16 reference with superb
single-card prefill, but its decode collapses on multi-card and its BF16
costs prefill at depth. No performance or accuracy reason to choose
either baseline approach.

## v1 — the historical record

**[v1-results.md](v1-results.md)** (2026-08-26) was the first benchmark
pass, using a curl + `/completion` protocol against a llama.cpp server.
It covered 4 configs (A/B/C/V) × 1/2/3 GPUs. The v2 suite supersedes it
(wider KV matrix, both backends, PPL corners), and v2's A/B/C/V corners
reproduce v1's baselines exactly — so the two are directly comparable.

## Environment

Machine: 3× Radeon R9700 (gfx1201, 34 GiB, ~640 MB/s each), ROCm 7.14,
9950X3D host. ROCm builds: `build-rocm` = master `fe235f434`,
`build-rdna-boosts` = `a265041b1` (all 10 blocks), `build-vulkan` = master
`fe235f434` (RADV/Mesa 26.1.7). Models: Q8_0 (29 GB), Q6_K (22.9 GB),
Q4_K_XL (17.6 GB); wikitext-2 for PPL.
