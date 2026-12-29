# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.
## 261229.005 (r686, wip) -- new follow-up campaign `wip/q4kw-rdna4-general/`; Q4KW snapshot carried forward

**Campaign setup only — nothing in delivery `patches/`.**  Created
[`wip/q4kw-rdna4-general/`](wip/q4kw-rdna4-general/README.md) as the live follow-up campaign for the generic
RDNA4 Q4_K Q4KW mechanism from `glimmer-30b-rdna4-opt` session 3; copied its cumulative snapshot
(`patches/2026-12-29-q4kw-prefill-optin.patch`) and Glimmer quick harness into that campaign so the work
survives the Glimmer archive.  Added its `wip/CAMPAIGNS.md` row.  Backlog recorded there: decode T=1..8 parity
and multi-projection fusion (current plain tg128 -3.2 %), other dense Q4_K model measurements, fusion-guard/GLU
variants, Q5_K/Q6_K/Q8_0/IQ4_NL and RDNA3/3.5 breadth, routed `MUL_MAT_ID` decision, repack/load/server
robustness, decode-width KLD + promotion/credit/licensing/attribution gates.  No block, no default-on knob, no
TODO handle.  Also noted in the Glimmer README.

## 261229.004 (r686, wip) -- `glimmer-30b-rdna4-opt` session 3 (prefill): Q4KW WIP opt-in arm pp512 1438-1453→1753 t/s (+21 %), 4.8k prompt 1398→1650 t/s, quick total -11.5 %

**Campaign only — default path unchanged.**  No delivery block, no `patches/` change, no TODO handle.  Work is
in [`wip/glimmer-30b-rdna4-opt/`](wip/glimmer-30b-rdna4-opt/README.md); cumulative WIP snapshot
**`patches/2026-12-29-q4kw-prefill-optin.patch`** (r686 + `0001` + `0002` + Q4KW) is opt-in **default OFF**
(`GGML_CUDA_Q4KW=1`; A/B kills `GGML_CUDA_Q4KW_GLU=0`, `GGML_CUDA_Q4KW_CACHE=0`).  `~/llama.cpp` `rdna-boosts`
@ `8ae973615` working diff = that cumulative snapshot; `build-rocm` rebuilt at that tree; default quick remains
99.3 t/s.

**What landed in the WIP patch.**  Port of ruuts' MIT `q4kw-rdna4.cuh` (their `0001` has the same `2xint2` hunk
as our `0001`): lazy in-place Q4_K 16-row repack before graph capture, pure-INT32 Q8_G256 WMMA decode (T<=32)
with per-graph activation cache, 128x128 FP16-WMMA cooperative prefill (T>32), fused gate+up+SwiGLU
prefill/decode.  Only RDNA4 Q4_K weights (`ne0%256=0`, `ne1%16=0`, F32 src1/dst, contiguous, not token_embd /
non-MUL_MAT) are repacked.  Guards added so stock fusions never read repacked layouts: dense pair
(`mul_mat_q_pair`), few-row multi, row-concat, dual-output, `GLU->MMQ down`, and `unary(sigmoid)->MUL->matmul`
Q8_1 (that last one skipped F32 output, the cause of the first garbage-output debugging round).  Cache resets
per graph, persists only across consecutive repacked MUL_MATs (Q/K/V, gate/up), invalidated after any other
node/fused group; cache on/off width-probe hash identical `4c05a2d148849102`.

**Measured (1x R9700, f16 KV, idle, sequential).**  `llama-bench pp512` clean interleaved pair base
1438.4/1453.3 ±1.3 -> Q4KW **1752.8/1753.2 ±1.2 t/s** (+20.6..21.9 %; earlier runs 1641 as box power moved,
237 W at the final pair); `pp2048` 1409.6 ±11.0 -> **1702.8 ±15.7** (+20.8 %); `pp16` 478.5 -> 495.9 (+3.6 %);
quick 4867-token prompt 3480-3510 ms / 1387-1398 t/s -> **2950-2997 ms / 1624-1650 t/s** (-15.2 % prompt time);
quick default temp1.0 eval 1278-1286 ms / 98.75-99.33 t/s -> **1254-1274 ms / 99.70-101.25 t/s** (acceptance
4.06 vs 4.23 because temp-1.0 drafting diverges); quick prompt+eval total ~4790 -> **~4212 ms (-11.5 %)**;
plain `tg128` 37.31 -> 36.13 t/s (-3.2 %; before cache 34.96 / -6.3 %, cache recovered ~2.6 points).

**Numeric / purity.**  `scripts/gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_Q4KW=0"
--candidate-env "GGML_CUDA_Q4KW=1"` on Glimmer Q4_K_XL (`--ctx 2048 --chunks 3 --ub 2048`): **PASS mean KLD
0.000044 / same-top-p 99.609 %**, control same-kernel `-ub 256` 0.000340 / 99.251 % (base PPL 7.8166, control
7.8221); GPU journal clean.  Same-seed greedy f16 text identical (`02b981f1f8ed`); `test-logits-width-probe`
PASS worst maxdiff 0.  The KLD point exercises the FP16-WMMA prefill path; the Q8_G256 decode arithmetic still
owes a decode-width numeric gate and the maintainer a promotion decision (numeric family switch).

**Next.**  Tune Q4KW T=1..8 decode / add multi-projection QKV fusion to remove the ~3 % plain-tg regression;
run decode-width KLD; then re-test q8_0 FA staging row-extent and draft-lattice D2H/sync from 261229.003.

## 261229.003 (r686, wip) -- `glimmer-30b-rdna4-opt` session 2: RDNA4 `MMQ_FEW_MULTI` candidate (f16 quick 98.1→99.1-99.2 t/s), f16/q8 KV diagnosis, next leads

**Campaign only — nothing in the delivery.**  No block, no `patches/` change, no TODO handle.  Work is in
[`wip/glimmer-30b-rdna4-opt/`](wip/glimmer-30b-rdna4-opt/README.md); WIP patch backups in `patches/` are `0001`
(previous session, unchanged) and new **`0002-mmq-few-multi-rdna4.patch`** (independent of `0001`, applies on
r686).  `~/llama.cpp` `rdna-boosts` @ `8ae973615` working diff = `0001` + `0002`; `build-rocm` rebuilt at that
tree.

**Kept candidate (bit-identical).**  `0002`: extend `ggml_cuda_mul_mat_q_few_multi_supported()` from RDNA3_0-only
to RDNA3_0 or RDNA4 (using `ggml_cuda_rdna_few_waves()`), so the existing `GGML_CUDA_MMQ_FEW_MULTI` shared launch
fuses Glimmer's Q/K/V (`n=3`) and FFN gate/up (`n=2`) at 9..16 columns (census: `mmq_few_multi type=q4_K n=2/3
ncols=16/13/10`; a 4th matrix is not reached because `wqkv_gate` is non-adjacent after attention).  Reporter quick
(f16 KV, temp 1.0, idle 1x R9700): default `p_cum=0.3` multi off 1294.45 ms / 98.11 t/s -> on **1281.63 ms /
99.09 t/s** (repeat 1279.75 / **99.24**), acceptance unchanged (4.23, 97/175); fixed-width `p_cum=0`: off
1313.48/1315.94 (96.69/96.51) -> on **1288.52/1289.81 (98.56/98.46)**; q8_0 fixed-width 89.56 -> **90.43**
(default 88.01 -> 88.31).  Same-seed greedy f16 text identical on/off (`02b981f1f8ed`), width probe PASS; pp9/16/512
multi off->on 284.28/484.60/1451.49 -> 288.25/490.58/1452.56 t/s (no regression; the old gfx1201 multi trial quoted
in `INVARIANTS.md` did not reproduce with the current wide kernel).  `max_waves=12` regressed fixed-width f16
(1293.7/1296.1 vs 1288.5/1289.8 ms) and was reverted to 9.

**Findings.**  (a) Fused gate+up+SwiGLU for few-row WMMA is low-value: the GLU kernel is only ~1.6 ms (+ ~1.6 ms
q8_1 form) in the 585 ms n=64 generation kernel window (~0.5 %).  (b) Lead 2 correction: the
`fattn_stage_try_get` false warning is logged on the first capturing call even when the arena already fits (arena
16 MiB vs ~9 MiB per-layer request), and q8_0 actually runs its staging conversion (1606 `dequantize_block_q8_0_f16`
calls for 803 FA ops); `GGML_CUDA_GRAPH_MAX_TOKENS=8` did not help q8 (88.68 vs 88.64 t/s).  The q8 cost is
per-step conversion over full `n_ctx` + FWHT writes, not a missing arena.  (c) f16 KV's +11 % temp-1.0 quick win
is partly greedy-draft workload divergence (175 vs 192 draft tokens); fixed-width `p_cum=0` still +7.8 % (1317 vs
1419 ms), plain tg128 only +1.5 % (37.28 vs 36.74 t/s).  (d) `TEMP=0` exported to the child breaks ROCm
(`hipStreamCreateWithFlags` OOM); `scripts/quick.sh` now passes `env -u TEMP` to the child.  (e) Gap trace: ~4 ms
one-time first capture, ~1.1 ms/step draft-lattice D2H boundary before `ain_batch`, ~0.3 ms/step softcap boundary;
the many ~4 us gaps are profiler/dispatch overhead.

**Not implemented / next.**  Cloned the MIT `ruuts/muse-glimmer-1.5-r9700` reference (their `0001` has the same
`2xint2` hunk as our `0001`, plus Q4KW in-place repack + coalesced INT32-WMMA decode/prefill, custom FA, norm
Q8_G256 producer, top-k).  Next: port Q4KW repack + decode as a gated WIP numeric arm (target 520-567 GB/s);
narrow q8_0 FA staging conversion to attended rows (SWA 2048 / active `n_kv`) to close the q8 gap without VRAM;
profile the draft-lattice D2H/sync; then their FP16-WMMA prefill (pp512 1452 -> ~1800 target).

## 261229.002 (r686, wip) -- `glimmer-30b-rdna4-opt` session 1: f16 KV +11 % on Glimmer+DFlash2, bit-identical mmq-few Q4_K 2xint2 + q8_1 cache candidate

**Campaign only — nothing in the delivery.**  No block, no `patches/` change, no TODO handle.  Work is in
[`wip/glimmer-30b-rdna4-opt/`](wip/glimmer-30b-rdna4-opt/README.md) with WIP patch backups in `patches/`.

**Measured on r686 (`~/llama.cpp` `rdna-boosts` @ `8ae973615`, 1x R9700, gfx1201, idle box).**  Reporter quick
arm (`scripts/quick.sh`, 4867-token prose, n=128, `--spec-draft-n-max 15`): q8_0 KV **87.8 t/s**, f16 KV
**97.6 t/s** (+11 %, draft 262→207 ms; the q8_0 run hits the staged-FA-in-capture warning and reads K/V natively).
`llama-bench pp512` 1451-1453 t/s (J cap 64/96/112/128 = 1378/1268/1302/1453 → 128 best); plain tg128 36.8-37.2
t/s.  Metric profile: target verify dense Q4_K GEMMs ≈73 % of generation kernels at ~450-460 GB/s effective
(peak ~604), draft+FA+norms ≈25 %, ~2-3 ms/step host gap.  `p_cum=0` / `n_max 7` / `n_max 3` all lost to the
default (`94.3 / 85.8 / 81.6` t/s).

**Candidate patch (bit-identical).**  `patches/0001-mmq-few-q4k-2xint2-q8-cache.patch`: RDNA4 Q4_K `2xint2`
half-warp loader in `mmq_few_wmma_vec_dot_q45_K` + reuse the context's existing `q8_1_cache` (layout tag 2) for
few-row WMMA `src1_q`; reporter quick f16 97.63→**98.66 t/s** (q8_0 88.48), acceptance counts unchanged,
`test-logits-width-probe` PASS worst maxdiff 0.  `~/llama.cpp` `build-rocm` is built at this tree (working diff
is that patch only).  Experimental snapshot (few-WMMA 3..8 + RDNA4 Q4_K VDR4 default + pure-greedy backend
sampling) saved as `patches/2026-12-29-experimental-few3wide-vdr4-sampling.patch`: changes text / breaks W=1..2
width purity; NWARPS 8/16 regressed (98.5→92.1 t/s) and `-bs` was slower (1295 vs 1274 ms) — all rejected/parked
with numbers.

**Next leads.**  Adapt ruuts' MIT RDNA4 Q4_K Q4KW INT32-WMMA decode + MALL FP16-WMMA prefill kernel suite
(520-567 GB/s target, 1588-1798 t/s pp512) as a gated numeric arm; extend `MMQ_FEW_MULTI` to RDNA4 + 4 matrices
and fuse gate+up+SwiGLU; pre-grow the FA staging arena so q8_0 matches f16; profile the ~2-3 ms/step host gap.

## 261229.001 (r686) -- release actions: `v20-96585a55b-r686` tagged/pushed, fork `rdna-boosts` refreshed; container publish owed

**Release state.**  Integration commit `0c071526a7e04d63498bcc832fbda41592f6da90` on `main` tagged annotated
**`v20-96585a55b-r686`** (tag object `8dd0d9a8ce63c3244f734b4a9bd1c08fb21b0c68`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r686` -> `0c071526a` / `8dd0d9a8`).  The tag sits
on the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r686` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`, tip `8ae973615`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5` == `release.json.tree`; applied tip `8ae973615` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`618f3e75a -> 8ae973615`, personal fork only); `git ls-remote origin refs/heads/rdna-boosts` confirms
`8ae973615832ab1763617146f3421ce9c11aba1d`.  `--gates` PASS: `check-shlib-symbols.sh` 16/16, coherence, canonical
`gate-prefill-logits.sh` **0.000017 / 99.922 %**; journal clean.  `~/llama.cpp` left on branch `rdna-boosts` at
`8ae973615` (tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`), `build-rocm` built at that tree; the local WIP
branch `wip/nemochonk-followup-r685` and `~/llama-recut-r686` remain as history only.

**Validation.**  Final `scripts/validate-set.sh` PASS on the r686 set (strict 21/21 fresh-tarball apply, tree match,
whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 8 new envs,
hub churn 2 code headers, credit 66 handles / 262 rows / 0 debt, numeric register 81 rows); `scripts/check-credit.sh`
PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-gpu-faults.sh` clean.  Gate evidence recorded
on tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5` for: `gate-nemochonk-decode` (gate 91, 39 checks),
`gate-nemochonk-prefill` (gate 93, single-GPU arms + W2 censuses + 3 KLD points; 2-device tensor arms SKIP on the
1-GPU `radix` box with the device count printed), `gate-prefill-logits` (canonical 0.000017 / 99.922 %, decode-width
`--ub 1` 0.000518 / 98.925 %, top-k exact points 0.000000 / 100.000 %), `gate-host-pool` 64/64 (`83d058e8af9c`),
`gate-moe-residency-repro` (one text `86b796d314e3`), `gate-moe-devremap-partial` (25 checks, `16c01822b96f`),
`coherence` (Qwen3.5-4B Q8_0 `7e6229b260f6`, NemoChonk 32K/131K anchors `a72574d9fb01`/`8b1fde871b3a`),
`mtp-four-axis` (Protocol A Qwen3.6-35B-A3B UD-Q4_K_M `-n 3000`: `none == draft-mtp` on R/P/C/K, prose acceptance
0.75980), `batched-bench` (`-npp 16 -ntg 32 -npl 1,4,8` flat vs all-off), `cross-arch` (`fingon` gfx1100 build rc 0
+ 9B `0fcee4c7c9cb`; `halo` gfx1151 build rc 0 + 4B `7e6229b260f6`; both tree `018ea339`, default == all-off),
`check-shlib-symbols`, `check-gen-docs`, `check-credit`.  Details in 261228.035; all logs under
`~/.cache/rdna-boosts/gates/r686/`.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r686` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `b901b05ba5ab`; missing
`full-rocm-10.2-v20-96585a55b-r686`, `rocm-10.2-v20-96585a55b-r686` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) picked up the tag at 00:00:01 (after aborting
the r685 build as superseded) and is building/pushing it; re-run `--verify-only` after it reports pushed.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-28 | 35 | `261228.001-261228.035` | [`WORKLOG-20261228.md`](archive/worklog/WORKLOG-20261228.md) |
| 2026-12-27 | 39 | `261227.001-261227.039` | [`WORKLOG-20261227.md`](archive/worklog/WORKLOG-20261227.md) |
| 2026-12-26 | 29 | `261226.001-261226.029` | [`WORKLOG-20261226.md`](archive/worklog/WORKLOG-20261226.md) |
| 2026-12-25 | 39 | `261225.001-261225.039` | [`WORKLOG-20261225.md`](archive/worklog/WORKLOG-20261225.md) |
| 2026-12-24 | 28 | `261224.001-261224.028` | [`WORKLOG-20261224.md`](archive/worklog/WORKLOG-20261224.md) |
| 2026-12-23 | 33 | `261223.001-261223.033` | [`WORKLOG-20261223.md`](archive/worklog/WORKLOG-20261223.md) |
| 2026-12-22 | 45 | `261222.001-261222.045` | [`WORKLOG-20261222.md`](archive/worklog/WORKLOG-20261222.md) |
| 2026-12-21 | 38 | `261221.001-261221.038` | [`WORKLOG-20261221.md`](archive/worklog/WORKLOG-20261221.md) |
| 2026-12-20 | 13 | `261220.001-261220.013` | [`WORKLOG-20261220.md`](archive/worklog/WORKLOG-20261220.md) |
| 2026-12-19 | 37 | `261219.001-261219.037` | [`WORKLOG-20261219.md`](archive/worklog/WORKLOG-20261219.md) |
| 2026-12-18 | 32 | `261218.001-261218.032` | [`WORKLOG-20261218.md`](archive/worklog/WORKLOG-20261218.md) |
| 2026-12-17 | 26 | `261217.001-261217.028 (26; .010/.024 absent)` | [`WORKLOG-20261217.md`](archive/worklog/WORKLOG-20261217.md) |
| 2026-12-16 | 19 | `261216.001-261216.019` | [`WORKLOG-20261216.md`](archive/worklog/WORKLOG-20261216.md) |
| 2026-12-15 | 34 | `261215.001-261215.034` | [`WORKLOG-20261215.md`](archive/worklog/WORKLOG-20261215.md) |
| 2026-12-14 | 28 | `261214.001-261214.028` | [`WORKLOG-20261214.md`](archive/worklog/WORKLOG-20261214.md) |
| 2026-12-13 | 25 | `261213.001-261213.025` | [`WORKLOG-20261213.md`](archive/worklog/WORKLOG-20261213.md) |
| 2026-12-12 | 27 | `261212.001-261212.027` | [`WORKLOG-20261212.md`](archive/worklog/WORKLOG-20261212.md) |
| 2026-12-11 | 22 | `261211.001-261211.022` | [`WORKLOG-20261211.md`](archive/worklog/WORKLOG-20261211.md) |
| 2026-12-10 | 25 | `261210.001-261210.025` | [`WORKLOG-20261210.md`](archive/worklog/WORKLOG-20261210.md) |
| 2026-12-09 | 10 | `261209.001-261209.010` | [`WORKLOG-20261209.md`](archive/worklog/WORKLOG-20261209.md) |
| 2026-12-08 | 17 | `261208.001-261208.017` | [`WORKLOG-20261208.md`](archive/worklog/WORKLOG-20261208.md) |
| 2026-12-07 | 29 | `261207.001-261207.029` | [`WORKLOG-20261207.md`](archive/worklog/WORKLOG-20261207.md) |
| 2026-12-06 | 22 | `261206.001-261206.022` | [`WORKLOG-20261206.md`](archive/worklog/WORKLOG-20261206.md) |
| 2026-12-05 | 9 | `261205.001-261205.009` | [`WORKLOG-20261205.md`](archive/worklog/WORKLOG-20261205.md) |
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |
