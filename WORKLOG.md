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

## 261228.035 (r686) -- `nemochonk-followup` W2 promoted into existing blocks `0007`/`0011`/`0012`/`0016`; `v20-96585a55b-r686` prepared (tree `018ea339`, derived tip `8ae973615`); campaign archived

**Fold and re-cut.**  The maintainer approved squashing and promoting all seven WIP patches (`0001`-`0007`) and
archiving the campaign.  The r685 delivery (`v20-96585a55b-r685`, tree `0ac6a157`, tip `618f3e75a`) was the new
base -- the branch `nemochonk-followup` was rebased onto `origin/main` first (its r685 release + records commits
preserved; the old WORKLOG ids `261228.024`/`.025` renumbered to `.033`/`.034`) and all seven WIP commits were
cherry-picked onto the r685 chain; `mm.cu`/`mm.cuh`/`norm.cu`/`unary.cu`/`ggml-cuda-try-fuse.cu` had moved under r685
and the semantic merge was verified (the BF16 helper mirrors the r685 dispatch; the elision declines on the r685
MMB BF16 dense route).  The seven changes were folded into the existing layer blocks with
`scripts/fold-into-blocks.py` (old chain `96585a55b..618f3e75a`, new tip `0d99378f2`): `0007` `concat.cu`,
`top-k.cu`, `unary.cu`, `unary.cuh`; `0011` `mm.cuh`; `0012` `mm.cu`, `norm.cu`, `src/models/nemochonk.cpp`;
`0016` `ggml-cuda-try-fuse.cu`.  No block added, renumbered or retired; no CLI option changed.  Two in-flight
fixes were folded: a new `ggml_cuda_mul_mat_uses_bf16_src1_cache()` predicate gates the HC-norm and ffn-act F32-store
elisions, and the concat-tree / ffn-act-elide censuses were keyed on shape (`tokens`/`parts`/`tree`, `k`) instead of
one-shot `static bool logged` because the `--fit` probe's graph build consumed the first log.  The final fold tree
equals the WIP tip tree exactly (`018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`); `scripts/make-patches.sh
~/llama-recut-r686 96585a55b HEAD` regenerated the 21 default patches + `rdna-boosts-all.patch`, and
`scripts/make-release.sh --fork ~/llama.cpp --base 96585a55b --base-tree
df62369cce6e7bd3ca402a48988487746f25455c --release v20-96585a55b-r686` derived tip `8ae973615` and tree
`018ea339f5ad3ca5cbe64a345e356daf2dcb45a5` (base unchanged).

**Validation on the final tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`.**  `scripts/validate-set.sh` PASS (strict
21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0
unexplained / 0 moved / 8 new envs, hub churn 2 code headers, credit 66 handles / 262 rows / 0 debt, numeric register
81 rows); `scripts/check-credit.sh` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16 on the `all` build;
`scripts/gate-nemochonk-decode.sh` (gate 91) PASS (39 checks: anchors `6ef84c3c8334`/`c9756d944848`/`271c568b23d5`,
131K n=512 default == noindexer `e5fc36247ad8`, nospares == bothoff != default, decode census non-vacuity, F16 arms,
short-prefill KLD, journal clean); `scripts/gate-nemochonk-prefill.sh` (gate 93) PASS on the 1-GPU host: single-GPU
census arms, the new W2 censuses (`top_k_filter sample coalesced=1 blocks=8 gather_vec=1` vs off `0/64/0`; `indexer
concat tree=1 parts=16` vs off `tree=0`; `concat_cont vec dim=0/1 elem=4` vs off absent; unpinned `elide_f32=256` of
`write_read_norm=284 read_norm=116 bf16_writes=400` and `ffn_act_bf16_elide_f32` fired, both 0/absent under the
switches), and the 1-GPU KLD points (`kld-0001-topk` 0.000000/100.000 %, `kld-w2-all-off` 0.000000/100.000 %,
`kld-0007-q8-indexer` 0.001197/98.095 %); its 2-device tensor arms SKIP on this box (one visible R9700; the script
now prints the detected device count and SKIP rather than failing); `scripts/gate-prefill-logits.sh` PASS: canonical
Qwen3.8-27B Q8_0 **0.000017 / 99.922 %**, decode-width `--ub 1` Q8_K_XL ctx 4096 **0.000518 / 98.925 %** (r667
base), `GGML_CUDA_TOP_K_FILTER=0` ctx 16384 q8_0 1 GPU **0.000000 / 100.000 %** (tight 0.000001/99.99, base PPL
3.6965, base logits sha256 `70f4b7f5…`), W2 top-k switches off **0.000000 / 100.000 %** and all seven W2 switches
off **0.000000 / 100.000 %** (identical base sha256); pinned 32K/131K Q8_K_XL `-n 20` anchors default == all-off
(`126 chars sha=a72574d9fb01` / `131 chars sha=8b1fde871b3a`); `gate-host-pool.sh` 64/64 (`83d058e8af9c`, pinlate
0.000000 / 100.000 %; MODEL passed as Flash-Next 5bpw path, the script default STEW675-IQ4_NL dir is absent on this box); `gate-moe-residency-repro.sh` PASS (8 claim runs + rows-host 4/4 one text `86b796d314e3`,
pressure/trigger agree, evictions=9690 acceptance=0.68836); `gate-moe-devremap-partial.sh` PASS 25 checks
(`16c01822b96f`, `submirror_repairs=441`); coherence Qwen3.5-4B Q8_0 n24 seed 42 `111 chars sha=7e6229b260f6`
(1 GPU `-sm layer`); GPU journals clean.  Cross-arch builds/coherence: `fingon` (gfx1100) whole-set build rc 0 at tree `018ea339`, Qwen3.5-9B Q8_0 n24
seed 42 `116 chars sha=0fcee4c7c9cb` default == all-seven-W2-off; `halo` (gfx1151) whole-set build rc 0 at tree
`018ea339`, Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` default == all-off.  MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU, `-n 3000`, bf16 KV, `draft-mtp n3` vs `none`): `none == draft-mtp` on all four
axes (R `87870767ff66`, P `10f14bdc5bbc`, C `46a0796cda57`, K `b99f18798b64`), prose `-lv 4` draft acceptance
0.75980 (1550/2040, acc per pos 0.893/0.759/0.628); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on
Qwen3.8-27B Q4_K_XL 1 GPU q8_0 KV default vs all-off flat within noise (TG 29.69/106.42/170.20 vs
30.30/108.44/171.00 t/s).  Evidence recorded with `gate-evidence.sh record --tree
018ea339f5ad3ca5cbe64a345e356daf2dcb45a5` for all above gates.

**Measurements (from `archive/work/nemochonk-followup/MEASUREMENTS.md` §9).**  Top-k filter trio 1270.6 -> 913.4 ms
@131K (-28 %, -357 ms), 117.9 -> 95.2 ms @32K (-19 %); indexer `concat_cont<u32,1>` 62.4 -> 22.7 ms @32K (-64 %),
255.2 -> ~87 ms @131K (-66 %); HC norm 541.7 -> 498.1 ms @32K (-8.0 %), 2181.6 -> 1981.1 ms @131K (-9.2 %); 6B
`ffn_act_f32` 86.6 -> 62.0 ms @32K, 345.9 -> 240.7 ms @131K; paired `llama-bench` production shape (on = 0001-0007,
off = all switches off, `MOE_EXPERT_HEATMAP=load`, no hipBLASLt pin): pp32768 +3.14 % / +2.77 % (two pairs),
pp131072 +3.16 %.  Numeric register 81 rows after adding `r686-nemochonk-topk-filter-tuning` and
`r686-nemochonk-concat-hc-ffn-elide` (`exact`, 3.6965/3.6965, 0.000000 / 100.000 %); `INVARIANTS.md` r686,
`GREEDY-PURITY.md` §142, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §77, `patches/README.md` 261228.035.  Campaign moved whole
to `archive/work/nemochonk-followup/` with `RESOLUTION.md` (no stub), `wip/CAMPAIGNS.md` updated, active prompt paths
repointed to the archive location; no `TODO.md` change.

## 261228.034 (r684, campaign) -- nemochonk-followup: 6B WIP patch backed up + optimization continuation prompt

Saved the 6B WIP as `archive/work/nemochonk-followup/patches/0001-ffn-act-f32-elide-on-bf16-producer.patch` (sha256
`16858e7367ff131784d2dd2c6f0ccf09e2be83bca25cfc2091894b2fc2ee7f02`, matches the git diff of local `~/llama.cpp`
branch `wip/nemochonk-followup-r684` at `e0f521f1f` vs r684 `dc4e2bfc4`) and added `patches/README.md`.  Added
`archive/work/nemochonk-followup/NEXT-SESSION-PROMPT.md` for the next optimization session: maintenance directive is
**more measured gains before promoting anything**, so the prompt is WIP-only (no delivery `patches/`/release.json/
block/`TODO.md` changes without approval) and ranks targets by the r684 profile (decode routed MXFP4 FP4-L2/L3 at
~26 % of MTP-3 decode, decode `fillBuffer`/host staging ~10 %, prefill routed MXFP4 22-23 % + act 5.9 %, dense
hipBLASLt 24-25 %, indexer 4-8 %, GDN 12 %, HC norm 8 %, FA 8-11 %, small items), with anchors, hygiene,
do-not-redo list and per-candidate definition of done.  Updated campaign README/HANDOVER pointers.  Nothing in
delivery `patches/`, `release.json`, `TODO.md` changed; `~/llama.cpp` remains on `rdna-boosts` at r684 with
`build-rocm` at that tree.

## 261228.033 (r684, campaign) -- nemochonk-followup re-baselined on r684: profiles, STEP 7 long-context/MTP/residency, STEP 6 closures, WIP `ffn_act_f32` F32-store elision

Picked up `archive/work/nemochonk-followup/` against the current delivery (`v20-96585a55b-r684`, tree
`f4c5770791f208be505f9009efb1f0f67ad87397`, tip `dc4e2bfc4`, PR #682 in blocks
`0000`/`0001`/`0004`/`0007`/`0012`/`0016`).  Delivery `patches/`, `release.json`, block structure and
`TODO.md` untouched; all runs on gfx1201 `radix` `HIP_VISIBLE_DEVICES=0`, one GPU job at a time, logs/traces
under `~/.cache/rdna-boosts/nemochonk-followup/{logs,profiles}/`, GPU journal clean.

- Anchors verified on r684: Q8_K_XL 8K pinned `77e8cc853f26`, Q4_K_XL 8K pinned `c9756d944848`, Q4_K_XL short
  `6ef84c3c8334`, Q8_K_XL 8K production default `c9756d944848`.
- Shipping-default profiles re-taken: 32K 6637.9 ms kernel / 4373.3 t/s (dense hipBLASLt 25.0 %, routed MXFP4
  23.2 %, GDN 12.8 %, FA 8.3 %, HC norm 8.2 %, routed act 5.9 %, indexer 4.0 %, rest <=1.7 %) and 131K
  28108.2 ms / 4339.3 t/s (23.6 / 22.0 / 11.8 / 11.4 / 7.8 / 5.7 / 8.3 %, rest <=1.6 %).  PR #682 made 131K
  near depth-flat and cut the old indexer share from ~11 % to ~4-8 %.
- Long-context prefill vs the STEP 0 baseline (Q8_K_XL `-ub 8192`): production default pp32768/131072/299008 =
  4795.94 / 4353.41 / 3824.59 tok/s vs 2936.17 / 1867.92 / 1069.56 = **+63.3 % / +133.1 % / +257.6 %**;
  comparison pin (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`) 1755.98 / 1695.99 / 1620.79 vs 1438.69 /
  1130.19 / 777.25 = **+22.1 % / +50.1 % / +108.5 %**.
- r667 deep-context MTP follow-up (Q4_K_XL mirror, `-c 262144 -n 512`): 131K plain 60.6 / fixed MTP-3 74.0
  (+22.1 %) / adaptive 74.7 (+23.3 %) t/s; 261K plain 58.9 / fixed 66.8 (+13.4 %) / adaptive 68.6 (+16.5 %);
  short plain 63.2 / fixed 75.2 (+19.0 %) / adaptive 71.8 (+13.6 %); all arms at a prompt share one greedy hash
  (131K `2300 chars sha=e5fc36247ad8`, 261K `a7203bbb804a`, short `6ef84c3c8334`).  The pre-r667 depth regression
  is gone; **fixed MTP-3 stays the `runme` recommendation**, adaptive is a minor depth-only option.
- Residency at `-c 262144 -kv q8_0` (Q8_K_XL mirror, `--fit off`): KV 1088.01 + 272.00 MiB; compute buffer
  4420.63 / 5494.36 / 7324.90 MiB at ub 8192 / 12288 / 16384 (depth-flat at ub 8192 — the old 16.7 GiB 299K
  growth is moot on r684); settled arena 16689.8 / 15618.8 / 13833.8 MiB (36.5 / 34.2 / 30.3 % residency); runme
  (`--kv-window 65536 -ub 2048`, headroom 512) compute 1815.62 MiB, arena 20616.8 MiB (45.1 %); transport buffers
  3->2 (1632 MiB) everywhere; host tier full 45696.0 MiB pinned mirror (56/56 sources).
- STEP 6 leftovers decomposed and closed with reasons (6A indexer already addressed by PR #682; 6C `k_bin_bcast`
  residual adds 1.0 % not a local fold; 6D routed/FA/HC already the promoted exact paths; 6E dense hipBLASLt is the
  right production default, shared/routed both compute-bound, `topk_moe` already fires at 0.1 %).  Only 6B
  (`ffn_act_f32` F32-store elision) was implemented: local `~/llama.cpp` branch `wip/nemochonk-followup-r684`
  commit `e0f521f1f`, backup `archive/work/nemochonk-followup/patches/0001-ffn-act-f32-elide-on-bf16-producer.patch`;
  `ggml_cuda_mul_mat_uses_bf16_src1_cache()` gates the producer/elision to the cuBLAS BF16 route (the first cut
  broke the 14-token tail because MMB/MMVF do not read `bf16_src1_cache`); anchors unchanged on pinned/default/switch,
  `ffn_act_f32_kernel` 86.6 -> 66.9 ms at 32K op-level; not promoted, owes gates + maintainer approval.
- Campaign records: new `archive/work/nemochonk-followup/MEASUREMENTS.md` §§1-§8, updated `README.md`, `HANDOVER.md`
  (UPDATE 2026-12-28), `PLAN.md`, `wip/CAMPAIGNS.md` row.  `~/llama.cpp` restored to `rdna-boosts` at r684 and
  `build-rocm` rebuilt.  FP4-L2/L3 remain unmeasured leads: the r684 decode profile records routed MXFP4 at
  15.8 % of plain / 26.3 % of MTP-3 decode kernel time (one `mul_mat_vec_q_moe<MXFP4,2,false>` kernel 25.9 % on
  MTP-3), dense Q8_0 MMVQ 58.0 %/47.3 %, host staging 5.3 %/5.8 %, fillBuffer 4.9 %/6.0 % (`MEASUREMENTS.md` §7);
  closeout awaits the maintainer.

## 261228.032 (r685) -- release actions: `v20-96585a55b-r685` tagged/pushed, fork `rdna-boosts` refreshed; cross-arch and container publish owed

**Release state.**  Integration commit `14b9329a98863bc63a5ce9082b2d8dc360a5c62d` on `main` tagged annotated
**`v20-96585a55b-r685`** (tag object `ce251b54282474ec843473506f35682619437c43`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r685` -> `14b9329a` / `ce251b54`).  The tag sits on
the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r685` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`0ac6a157766c866bd56583ba288fa3faea4924d6`, tip `618f3e75a`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`0ac6a157766c866bd56583ba288fa3faea4924d6` == `release.json.tree`; applied tip `618f3e75a` == `release.json.tip`;
force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`dc4e2bfc4 -> 618f3e75a`, personal
fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms
`618f3e75a9b645366da839aad44bcf1ddc945c0b`.  `~/llama.cpp` left on branch `rdna-boosts` at `618f3e75a` (tree
`0ac6a157766c866bd56583ba288fa3faea4924d6`).  Remote `fingon`/`halo` were not touched and remain clean at the
previous `rdna-boosts` `dc4e2bfc4`; the r685 cross-arch builds/tests are `TODO` #507.

**Validation.**  Final `scripts/validate-set.sh` PASS on the r685 set (strict 21/21 fresh-tarball apply, tree match,
whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 17 new, hub
churn 2 code headers, credit 66 handles / 262 rows / 0 debt, numeric register 79 rows);
`scripts/check-credit.sh` PASS; `scripts/check-rung-file-sets.py` 0 unexplained.  Campaign gate evidence carried on
the code-identical campaign tree (`WORKLOG.md` 261228.030) as summarised in 261228.031.  Local GPU journal clean; no
GPU jobs started in this release pass.

**CI.**  `Validate delivery set` on `14b9329a` started as run `52443730270` (`in_progress` at record time); check
`gh run list` after the post-release commit.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r685` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `b901b05ba5ab`; missing
`full-rocm-10.2-v20-96585a55b-r685`, `rocm-10.2-v20-96585a55b-r685` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag; re-run
`--verify-only` after it reports.

## 261228.031 (r685) -- `wip/bf16-activation-perf` promoted into existing layer blocks; `v20-96585a55b-r685` prepared (tree `0ac6a157`, derived tip `618f3e75a`); campaign archived, residual TODO #507-#509 filed

**Fold and re-cut.**  The maintainer approved promoting and archiving the campaign and target r685.  The 13 campaign
backup patches were folded into existing blocks (`0000`/`0003`/`0006`/`0007`/`0010`/`0011`/`0012`/`0014`/`0016`/`0019`,
no block added/renumbered) by replacing each campaign file with its final version at the last r684 block that touches
it (`convert.cuh` -> `0003`; the two `mwr_fold_bf16_add_fused` users deferred to `0014`), preserving exact r684 rung
ownership for all untouched lines.  `scripts/recut-chain.py` was not used: its repair passes are not idempotent on the
already-recuted r684 chain and produced 104 unbalanced + 44 closure (handoff blocker); the per-file last-touch fold
reads syntax **73** (ratchet 76) and closure **17** (ratchet 32, identical to r684).  One whitespace-only line
(`hc-mix.cu:2486`) was stripped, so the release tree is `0ac6a157766c866bd56583ba288fa3faea4924d6` -- the campaign
tree `68f5d36a941e9de31a7c35dd5c8220807ea049e1` with that one blank-line whitespace change (code identical).

**Metadata / validation.**  `scripts/make-patches.sh ~/llama-recut-r685h 96585a55b HEAD` regenerated the 21 default
patches (20 official + `0300`) + `rdna-boosts-all.patch`; `scripts/make-release.sh --fork ~/llama-recut-r685h
--base 96585a55b --base-tree df62369cce6e7bd3ca402a48988487746f25455c --release v20-96585a55b-r685` derived tip
`618f3e75a` and tree `0ac6a157766c866bd56583ba288fa3faea4924d6`.  `scripts/validate-set.sh` **PASS** (strict 21/21
fresh-tarball apply, tree match, whitespace OK, closure 17 within 32, block syntax 73 within 76, rung 0 unexplained /
17 new / 0 moved, no `FILE-SET-RETIREMENTS.tsv` rows needed -- the 3 earlier candidate rows were recut-churn only;
hub churn 2 code headers `common-context.cuh` 5 tokens / `mm.cuh` 39-7, predicted 306 dirty objects; credit OK).
Default-on numeric register 79 rows after adding `r685-bf16-activation-fusions`; `r675-act-type-bf16` re-recorded
**0.000866 / 98.833 %** (limits 0.005 / 98.0) beside the unchanged F32 canonical **0.000000 / 100.000 %**.

**Campaign gate evidence carried on the code-identical campaign build (`2bd12ba70`).**  `test-backend-ops -o MUL_MAT`
**4126/4126** and `-o MUL_MAT_ID` **1805/1805**; F32 coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU
`-sm layer` and 3-GPU tensor); BF16 Qwen4 Q4_K_M hashes `21760620d4ab` / `09983a97bde5` / `54c4744ca136` identical
across default / `LLAMA_HC_GATEMIX=0` / `LLAMA_HC_GATEMIX_BF16=0`; MTP four-axis `none == draft-mtp` on all four
axes (`9f20550520db`/`5d7c8e4f5ae0`/`d76b20260d9b`/`a36b056175c4`), prose acceptance 0.55495, target+draft
`act_type=bf16` 0 declines; server target+draft BF16 0 declines with output parity; `llama-bench` Qwen4 Q4_K_M F32
pp512 4155.87 / tg32 96.46 vs BF16 4196.89 / 97.86; GPU journal clean (details in campaign `MEASUREMENTS.md` §17-§18
now under `archive/work/bf16-activation-perf/`).  Residuals filed as maintainer-approved `TODO` #507 (cross-arch
builds/tests on fingon gfx1100 and halo gfx1151), #508 (BF16 server-MTP short-arm regression vs F32: prefill -3.6 %,
MTP decode -11.4 % on Q4_K_M + external MTP head despite identical acceptance/output), #509 (BF16-weight HC gates stay
on cuBLAS/`DSV4_HC_PRE`, not fused `hc_gate_mix` because BF16-WMMA is not chain-exact).  Campaign moved whole to
`archive/work/bf16-activation-perf/` with `RESOLUTION.md` (no stub); `wip/CAMPAIGNS.md` updated; records
`patches/README.md` 261228.031, `INVARIANTS.md` r685, `GREEDY-PURITY.md` §141, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §76
(extended §10.9/§10.10), `scripts/numeric-defaults.tsv`.

## 261228.030 (r684, campaign) -- bf16-activation-perf: unit 13 MUL_MAT_ID sync gate fix + Phase 2 promotion gates (gfx1201)

Continued the `archive/work/bf16-activation-perf/` campaign on local `~/llama.cpp` branch `bf16-act-perf` (delivery
`patches/`, `release.json` and block structure untouched; branch local-only).  Phase 2 `test-backend-ops -o
MUL_MAT_ID` caught a BF16-result gate bug: `ggml_cuda_mul_mat_id_needs_sync()` did not gate its few-row-MMQ and
MMF branches on `dst->type == GGML_TYPE_F32` as `ggml_cuda_mul_mat_id()` does, so an F16/F32 expert table with
a BF16 result fell through to the sort/scatter path and tripped the `needs_sync` assert (rc 134 on the pre-fix
build).  Unit 13 (`2bd12ba70`) adds the two F32-result guards; `MUL_MAT_ID` passes **1805/1805** and `MUL_MAT`
**4126/4126**.  The series 0001-0013 applies strictly to `dc4e2bfc4` with tree
`68f5d36a941e9de31a7c35dd5c8220807ea049e1`; backup patch `patches/0013-*.patch`.

Promotion gates run on gfx1201 (1x R9700, `2bd12ba70`):
* Default F32 canonical `gate-prefill-logits.sh`: **0.000000 mean KLD / 100.000 % same-top-p PASS**; BF16
  `--candidate-env "LLAMA_ARG_ACT_TYPE=bf16"`: **0.000866 / 98.833 % PASS** (limits 0.005 / 98.0; r675 row
  0.000783 / 98.696 %), both re-run after the `mm.cu` fix.
* F32 coherence Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and
  3 GPUs (`0,1,2 -sm tensor`).
* BF16 Qwen4 Q4_K_M greedy hashes: short 88 `21760620d4ab`, long 64 `09983a97bde5` (`8410e4da2a58` under
  `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), 600-token multi-chunk 51 `54c4744ca136`, identical across default /
  `LLAMA_HC_GATEMIX=0` / `LLAMA_HC_GATEMIX_BF16=0`.
* MTP four-axis on Qwen4 Q4_K_M BF16 + external `mtp-Qwen4-35B-A3B-Q4_0.gguf` (`--spec-draft-n-max 7`,
  `-n 2000`, prompts R/P/C/K): `none == draft-mtp` byte-identical on all four axes (`9f20550520db`,
  `5d7c8e4f5ae0`, `d76b20260d9b`, `a36b056175c4`) with generation >= none on all four; prose `-lv 4` draft
  acceptance **0.55495 (707/1274)**, target and draft both log `resolve_act_type: act_type = bf16` (2 lines,
  0 declines).
* Server shape (Q4_K_M + mtp head, `--spec-type draft-mtp --spec-draft-n-max 2`, ctx 8192, q8_0 KV, port
  18038): two `act_type = bf16` lines, **0 declines**; short prompt decode 149.16 t/s (acceptance 0.86022),
  4001-token prompt-eval 4125.05 t/s, output identical to F32 (` Paris. The capital of Germany is Berlin...` /
  long ` The`).  **Finding reported for maintainer decision:** BF16 server-MTP short arm is prefill -3.6 % and
  decode **-11.4 %** vs F32 (4125.05 vs 4279.10 t/s; 149.16 vs 168.39 t/s) with identical acceptance/output.
  The local `/llm/models/Qwen4` has no GSQ-RCO-IQ3_S directory, so Q4_K_M + external MTP head was used.
* `llama-bench` matrix: Qwen4 Q4_K_M `-p 512 -n 32 -r 2 -at f32,bf16`: F32 pp512 **4155.87 ± 29.22**, tg32
  **96.46 ± 1.60**; BF16 pp512 **4196.89 ± 11.77** (+1.0 %), tg32 **97.86 ± 0.86** (+1.45 %).  Qwen3.5-4B Q8_0
  `-p 512 -n 64 -r 2`: F32 9111.81 ± 524.47 / tg64 107.79 ± 0.72; BF16 8489.60 ± 207.09 (93.2 %) / 105.31 ±
  0.05 (97.7 %).
* GPU fault check clean.  **Cross-arch owed:** the 0001-0013 series applies cleanly on `fingon` (gfx1100) and
  `halo` (gfx1151) to tree `68f5d36a...`, but the remote cold rebuild was still running at checkpoint and was
  stopped; remote `~/llama.cpp` was restored clean to `rdna-boosts`.  No delivery fold yet — findings go to
  the maintainer for approval.  Records: `MEASUREMENTS.md` §18, `README.md` §2.4.9, `NEXT-SESSION-PROMPT.md`.

## 261228.029 (r684, campaign) -- bf16-activation-perf: chain-exact BF16 hc_gate_mix fusion (`150312776`)

Continued the `archive/work/bf16-activation-perf/` campaign on local `~/llama.cpp` branch `bf16-act-perf` (delivery
`patches/`, `release.json` and block structure untouched; branch local-only).  Unit 12 extends the qwen4exp HC
gate `MUL_MAT -> DSV4_HC_PRE` fusion to the BF16 activation stream: `hyperconn.cu` admits a BF16 `pre` in path
(b) with matching types; `mmb.cu` adds `mmb_q80_quant_act_bf16_kernel` (exact per-32 Q8_1 quantization widening
BF16 exactly to F32, matching stock `quantize_mmq_q8_1` for BF16 src1) and an `XN_BF16` branch in
`hc_gate_mix_i8_kernel` that rounds the gate accumulator to BF16 before sigmoid, reads BF16 `xn` directly,
replays `dsv4_hc_pre<bf16>`'s non-FMA per-stream mul/add and scale, and stores BF16.  The BF16 stream is admitted
only on the exact IQ4_NL/Q8_0 INT8-WMMA path (RDNA3/4, non-capturing, aligned); BF16 hc-gate weights (wtype 2)
still decline and F32 behavior is unchanged.  `LLAMA_HC_GATEMIX_BF16=0` restores the unfused BF16 chain for A/B
(default on); the `-lv 4` census adds `bf16_stream=` (`hc_gate_mix: ... calls=40 (bf16_stream=40, i8_exact=40)`
on a 600-token prompt, 40 Q8_0 gates per pass; the 39-40 BF16-weight ffn gates stay on their previous path).
Prefill profile (Qwen4 Q4_K_M BF16, `llama-bench -p 512 -n 0 -r 1 -at bf16` under rocprofv3; two passes):
removed 80 `dsv4_hc_pre<bf16>` (6.582 -> 3.123 ms / 158 -> 78), 80 `mul_mat_q<Q8_0,128,false>` gate launches
(T=512 group 100 -> 20, 7.030 -> 3.655 ms) and 80 `quantize_mmq_q8_1<bf16>` launches (grid_y=1 group 158 -> 78,
1.936 -> 0.957 ms), added `hc_gate_mix_i8_kernel<4,1,true>` 80 / 5.693 ms and `mmb_q80_quant_act_bf16_kernel`
80 / 0.238 ms, net **-1.88 ms** across the two-pass profile (~0.94 ms per pp512 pass); total launches
5357 -> 5277.  Same-build BF16 prefill A/B (`llama-bench -p 512 -n 0 -r 2 -at bf16`, three interleaved rounds):
default 4168.38 / 4161.09 / 4156.97 t/s (avg 4162.15) vs `LLAMA_HC_GATEMIX_BF16=0` 4127.98 / 4111.41 / 4142.10
t/s (avg 4127.16) = avg **+0.85 %**.  BF16 greedy text is bit-identical to the unfused BF16 chain: short 88
chars `21760620d4ab`, long 64 chars `09983a97bde5` (`8410e4da2a58` with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), and
a 600-token multi-chunk prompt 51 chars `54c4744ca136` — identical across default, `LLAMA_HC_GATEMIX=0` and
`LLAMA_HC_GATEMIX_BF16=0`.  F32 coherence Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on
1 GPU (`-sm layer`) and 3 GPUs (`0,1,2 -sm tensor`); GPU fault check clean.  Backup patch
`archive/work/bf16-activation-perf/patches/0012-bf16-act-perf-chain-exact-BF16-hc_gate_mix-fusion.patch` (series 0001-0012
applies strictly to `dc4e2bfc4`, tree `2922ee438e4b1518f5a35789ad1f150288fc6994`); records in `MEASUREMENTS.md`
§17, `README.md`, `NEXT-SESSION-PROMPT.md`.

## 261228.028 (r684, campaign) -- bf16-activation-perf: BF16 GDN q/k/v read directly in chunked kernels (`5738cc49a`)

Continued the `archive/work/bf16-activation-perf/` campaign on local `~/llama.cpp` branch `bf16-act-perf` (delivery
`patches/`, `release.json` and block structure untouched; branch local-only).  Unit 11 removes the BF16 GDN
scratch conversion (`gdn_cvt_bf16_f32_kernel`, 3.56 ms on Qwen4 prefill): the RDNA4 chunked KKT and scan kernels
now take `void *` q/k/v plus a BF16 flag, load the BF16 rows directly (native bf16 fragment loaders in KKT
stage/non-stage, direct `uint4` loads in the scan prefetch), and take element strides from the BF16 tensor.  A
16-byte alignment/stride check keeps the old conversion path as a fallback; `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1`
forces it for A/B.  Direct and cvt paths are bit-identical on the greedy hashes: 30-token `e0029f8efdf1` and a
~100-token prompt `68 chars sha=cd26420a68b2`, identical with and without the switch.  Prefill profile total
kernel time 223.19 -> **216.42 ms** (F32 224.44 ms); `gdn_cvt_bf16_f32_kernel` gone, `gdn_bf16_scan` 3.32 ms and
`gdn_bf16_kkt` 0.76 ms.  Same-build BF16 A/B (`llama-bench -p 512 -n 0 -r 1 -at bf16`, two interleaved rounds):
default 4082.61 / 4116.93 t/s vs `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1` 4053.23 / 4043.54 t/s (avg **+1.3 %**).
BF16 short/long hashes unchanged (`21760620d4ab` / `8410e4da2a58`); F32 coherence Qwen3.5-4B Q8_0 n24 seed 42
`7e6229b260f6` unchanged on 1 GPU; GPU fault check clean.  Backup patch
`archive/work/bf16-activation-perf/patches/0011-bf16-act-perf-read-BF16-GDN-q-k-v-directly-in-the-ch.patch` (tree
`eb9a64ed3564225511442341eea7b30c6963988c`); records in `MEASUREMENTS.md` §16, `README.md`,
`NEXT-SESSION-PROMPT.md`.

## 261228.027 (r684, campaign) -- bf16-activation-perf: F32-weight MMB tiny-M/f32-split on BF16 activations (`17febca51`)

Continued the `archive/work/bf16-activation-perf/` campaign on local `~/llama.cpp` branch `bf16-act-perf` (delivery
`patches/`, `release.json` and block structure untouched; branch local-only).  Unit 10 extends the F32-weight MMB
dense paths to read a BF16 activation directly (`llm_graph_f32_input_act` no longer casts it on CUDA/HIP):
`mmb_supported_mm` admits BF16 `src1` with an F32 result for the `mmb_tiny_m_f32` (`M <= 8`) and `mmb_f32split`
shapes; the split tile widens BF16 loads exactly to float in its B-tile load, and the tiny-M kernel reuses its
existing `XBF16` path with the graph's BF16 tensor.  On Qwen4 Q4_K_M BF16 prefill this replaces the cuBLAS
fallback for the F32 MoE router (`ffn_gate_inp` M=256 K=2048 T=512: `mmb_f32split` 5.63 ms vs cuBLAS 11.31 ms)
and the shared-expert gate (`ffn_gate_inp_shexp` M=1: `mmb_tiny_m_f32<4,1,true,false>` 0.86 ms vs 1.93 ms F32 /
cuBLAS fallback).  Prefill profile kernel time 228.95 -> **223.19 ms** (F32 224.44 ms); same-build A/B on
`llama-bench -p 512 -n 0 -r 1 -at bf16`, two interleaved rounds: default 4053.83 / 3994.58 t/s vs
`GGML_CUDA_MMB_F32SPLIT=0 GGML_CUDA_MMB_TINY_M=0` 3957.93 / 3979.63 t/s (avg **+1.4 %**).  Combined
`-p 512 -n 32 -r 2 -at f32,bf16`: F32 pp512 4128.06 ± 25.29 / tg32 96.64 ± 1.40 t/s; BF16 pp512 4081.75 ± 78.76
/ tg32 96.44 ± 1.55 t/s (`-p 512 -n 0 -r 2 -at f32,bf16`: F32 4130.97 ± 7.29, BF16 4043.16 ± 0.85 t/s, ~98 % of
F32 prefill; kernel time now slightly below F32).  BF16 greedy hashes unchanged: short 88 chars
`21760620d4ab`, long 64 chars `8410e4da2a58`, 30-token 105 chars `e0029f8efdf1`.  F32 coherence Qwen3.5-4B Q8_0
n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and 3 GPUs (`-sm tensor`); GPU fault
check clean.  Backup patch `archive/work/bf16-activation-perf/patches/0010-bf16-act-perf-F32-weight-MMB-tiny-M-f32-split-on-BF1.patch`
(tree `42283a880ab7842806264d4a865708dee9d64871`); records in `MEASUREMENTS.md` §15, `README.md`,
`NEXT-SESSION-PROMPT.md`.

## 261228.026 (r684, campaign) -- bf16-activation-perf: exact INT8-WMMA routed MoE on BF16 streams (`79f6f5e49`)

Continued the `archive/work/bf16-activation-perf/` campaign on local `~/llama.cpp` branch `bf16-act-perf` (delivery
`patches/`, `release.json` and block structure untouched; branch local-only).  Unit 9 extends the RDNA4 exact
INT8-WMMA k-quant routed-expert path (`mmq-moe-kq-f16.cu`: `mkqk_*`) to BF16 `src1`/`dst`: the activation
quantizer templates on `src_t` with the exact `quantize_load4` BF16->F32 widening, the kernels take a runtime
destination type, the down projection stores BF16 directly, and the fused gate+up+GLU kernel replays the unfused
BF16 chain's roundings (gate and up rounded to BF16 before SwiGLU, output rounded once).  The stock `has_gate`
MMQ BF16 epilogue (`mmq.cuh`) is fixed to round gate/up before the GLU too, so stock MMQ and the exact path both
match the unfused BF16 chain; the IQ/Q5_0/Q8_0 exact kernels and the opt-in f16 arms stay F32-only and decline
BF16 (falling back to stock MMQ).  `mmq.cu` routes BF16 down `MUL_MAT_ID` and the BF16 gate+up+GLU fusion into
the exact path (`f16=78 f16_glu=39` for a 30-token prompt).  Same-build A/B on Qwen4 Q4_K_M BF16 `llama-bench
-p 512 -n 0 -r 1 -at bf16`, two interleaved rounds: default 3957 t/s vs `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` 3630
t/s (**+9.0 % prefill**); prefill profile total kernel time 249.05 -> **228.95 ms** (F32 224.44 ms), `mkqk_glu`
45.67 ms + `mkqk_kernel` 24.19 ms replacing stock `mul_mat_q` 61.53 + routed-compact 28.32 ms.  Combined
`-p 512 -n 32 -r 2 -at f32,bf16`: F32 4069.50 / 96.16 t/s, BF16 3887.46 ± 191.98 / 96.29 ± 1.50 t/s (box jitter
high; `-p 512 -n 0 -r 2` BF16 read 3972.20 ± 15.78 t/s, ~98 % of F32 prefill, decode parity).  BF16 hashes:
short 88 chars `21760620d4ab` unchanged; long 64 chars `8410e4da2a58` and 30-token 105 chars `e0029f8efdf1`,
both identical across `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1`, `GGML_CUDA_DISABLE_MOE_MMQ_FUSION=1`, both, and
`GGML_CUDA_DISABLE_FUSED_ADDMUL=1` (the multi-token prefill hashes changed from the pre-unit values because the
old stock `has_gate` BF16 fusion rounded only once; the 5-token decode-band hash is unchanged).  F32 coherence
Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU (`-sm layer`) and 3 GPUs (`-sm
tensor`); GPU fault check clean.  Backup patch
`archive/work/bf16-activation-perf/patches/0009-bf16-act-perf-exact-INT8-WMMA-routed-MoE-on-BF16-act.patch` (tree
`85151ef025d8c54970f0f90fb93e72a9a4d0444f`); records in `MEASUREMENTS.md` §14, `README.md`,
`NEXT-SESSION-PROMPT.md`.

## 261228.025 (r684, campaign) -- bf16-activation-perf: chain-exact MoE fold, BF16 chunked GDN prefill, BF16 HC combine+norm fusion (`e65bb29e9`)

Continued the `archive/work/bf16-activation-perf/` campaign on local `~/llama.cpp` branch `bf16-act-perf` (delivery
`patches/`, `release.json` and block structure untouched; branch local-only).  Three units landed:
(1) `c1668145c` extends the F32 `red_dst` MoE down+reduction fold to BF16 chain-exact arithmetic (BF16 product
roundings, F32 fused-add sum + BF16 store, or per-add under `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`) and makes the
`x_scale_channel_dst` MUL fold round the down result to BF16 before the router weight (`GGML_CUDA_MWR_BF16_DECLINE`
now defaults off, `=1` restores the standalone MWR kernel); (2) `a9dae9c3d` enables the RDNA4 chunked GDN prefill
for BF16-qkv graphs via an exact BF16->F32 scratch widening (sequential fallback on other archs), cutting
`gated_delta_net_cuda<bf16>` 25.22 -> 0.96 ms and prefill +4.4 % (`GGML_CUDA_GDN_CHUNKED_BF16=0` A/B);
(3) `e65bb29e9` adds the repeat-anchored BF16-stream HC combine+norm prefill fusion (`hc_combine_norm_bf16`)
replaying the BF16 roundings and the one-rounding `rms_norm_fused` gamma multiply, replacing the repeat/mul/add/rms
launches (bit-identical 30-token greedy hash with `GGML_CUDA_DISABLE_HC_FUSION=1`), prefill +6-7 %.
BF16 hashes unchanged (`09983a97bde5` long / `21760620d4ab` short; `8410e4da2a58` with fused_add off); F32 coherence
Qwen3.5-4B Q8_0 `7e6229b260f6` unchanged on 1 GPU (`-sm layer`) and 3-GPU tensor; GPU fault check clean.
Qwen4-35B-A3B Q4_K_M `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`: F32 4028.89 / 97.21 t/s; BF16 pp512
3222.63 -> **3625.60** t/s (~90 % of F32), tg32 95.34 -> **96.48** t/s (~99 % of F32).  Backup patches
`archive/work/bf16-activation-perf/patches/0006-*.patch`..`0008-*.patch`; records in `MEASUREMENTS.md` §11-§13, `README.md`,
`NEXT-SESSION-PROMPT.md`.

## 261228.024 (r684, campaign) -- bf16-activation-perf: BF16 F32-weight MMVF, router/topk, MoE reduction, SHG fold and Q8 HC prefetch (`0ae8d9dbd`)

Closed the decode-band BF16 gaps on the local `~/llama.cpp` `bf16-act-perf` branch: dense F32 weights on CUDA/HIP now
read BF16 activations directly through MMVF (non-CUDA/host weights keep the F32 cast; removes the ~600
`cpy_scalar_contiguous<bf16,float>` casts), the router+topk fusion accepts BF16 `y`, the BF16 MoE weighted reduction is
a chain-exact kernel (matching the graph's `fused_add` chain, or per-add with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`) and
the old BF16 MUL-only down fold is declined when that chain follows (`GGML_CUDA_MWR_BF16_DECLINE=0` A/B), the
shared-expert gate chain folds into the BF16 HC combine+mix (`hc_shg_sig` BF16 `y`, both HC weight classes), and the
BF16 Q8 HC path now launches the F32 path's w_down/w_up L2 prefetch blocks -- the real cause of the
`hc_mix_up_collapse_q8_exact` "register pressure" gap (260 vs 804 blocks; 3.17 -> 1.40 ms, F32 1.34 ms).  BF16 greedy
text is now chain-exact (`sha=09983a97bde5` long, `21760620d4ab` short; old `8410e4da2a58` was the non-bit-identical
BF16 down fold).  F32 default coherence Qwen3.5-4B Q8_0 n24 seed 42 remains `111 chars sha=7e6229b260f6` on 1 GPU
(`-sm layer`) and 3 GPUs (`-sm tensor`); GPU fault check clean.  Qwen4-35B-A3B Q4_K_M `llama-bench -p 512 -n 32 -r 2
-at f32,bf16`: BF16 pp512 3092.2 -> **3222.6** t/s, tg32 91.30 -> **95.34** t/s (F32 3956.2 / 96.56; decode ~1.3 %
behind, prefill ~81.5 %); short-prompt profile 15,674 -> **14,446** launches / 192.0 ms (F32 12,277 / 185.5 ms).
Delivery `patches/`, `release.json` and block structure untouched; backup patch
`archive/work/bf16-activation-perf/patches/0005-*.patch` (tree `dfd361f19170acfa7847f994e15671da6871fd49`); records in
`MEASUREMENTS.md` §10, `README.md`, `NEXT-SESSION-PROMPT.md`.

## 261228.023 (r684, campaign) -- bf16-activation-perf: BF16 mixed attention-gate MUL -> Q8_1 fusion (`1144b89ab`)

Added the BF16 attention-output gate MUL -> Q8_1 producer fusion on the local `~/llama.cpp` `bf16-act-perf` branch
(`ggml_cuda_attn_gate_bf16_try_fuse` in `ggml-cuda-try-fuse.cu`, `unary_mul_bf16_f32_q8_1_kernel` in `unary.cu`;
gated by `GGML_CUDA_FUSE_CONT_GATE_Q8_1`).  The gate UNARY still runs itself: the gate view aliases `Qcur_full`'s
buffer, which the allocator reuses for the attention output before the MUL, so the fused kernel reads the already
computed BF16 `gate_sigmoid`, rounds the product to BF16 and writes the `attn_output` Q8_1 rows, skipping the MUL and
its RESHAPE.  Bit-identical to the unfused chain (BF16 Qwen4 greedy hashes `c5df6febf0a7` short / `8410e4da2a58`
long, both identical with `GGML_CUDA_FUSE_CONT_GATE_Q8_1=0`); F32 coherence `7e6229b260f6` unchanged.  Qwen4 Q4_K_M
`llama-bench -p 512 -n 32 -r 2 -at f32,bf16`: BF16 tg32 90.87 -> 91.30 t/s (F32 96.76; ~5.6 % behind), pp512 3092.2
vs F32 3832.9.  Delivery `patches/`, `release.json` and block structure untouched; backup patch
`archive/work/bf16-activation-perf/patches/0004-*.patch`; records in `MEASUREMENTS.md` §9, `README.md`, `NEXT-SESSION-PROMPT.md`.

## 261228.022 (r684, campaign) -- bf16-activation-perf: BF16 GDN decode fusions on campaign branch (`337738db3`)

Extended three F32-only GDN decode fusions to BF16 streams on the local `~/llama.cpp` `bf16-act-perf` branch (never
pushed; delivery `patches/`, `release.json` and block structure untouched): the q/k l2-norm RMS_NORM+SCALE pair
(`rms_norm_scale_pair_typed`/`_typed` with BF16 intermediate rounding), the merged `ssm_beta_alpha` gate/beta
projection (`ggml_cuda_gate_beta_merged_try_fuse` on BF16 activations via `mul_mat_vec_f`'s `T_y=BF16` gate_beta
instance), and the GDN output norm-gate (gate-first BF16 node order, `unary_gated_q8_1_norm_bf16_kernel`, BF16
rounding before Q8_1).  All three reproduce the unfused BF16 chains bit-for-bit: Qwen4 Q4_K_M BF16 greedy hashes
unchanged (`c5df6febf0a7` short, `8410e4da2a58` long with norm-gate kill-switch identical), F32 coherence
`7e6229b260f6` unchanged.  Qwen4 Q4_K_M `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`: BF16 tg32 77.59 -> 90.87 t/s
(F32 96.61), pp512 3105.7 vs F32 3914.4 (unchanged by decode fusions); short-prompt kernel profile 18,324 -> 15,774
launches.  Backup patch `archive/work/bf16-activation-perf/patches/0003-*.patch`; records in
`archive/work/bf16-activation-perf/{MEASUREMENTS,README,NEXT-SESSION-PROMPT}.md`.  Earlier campaign checkpoints: `261228.019`
(unit 1), `261228.020` (unit 2), `261228.021` (backup/handoff).

## 261228.021 (r684, campaign) -- bf16-activation-perf: campaign patch backup + fresh-session handoff prompt

Backed up the local `~/llama.cpp` `bf16-act-perf` campaign branch as `archive/work/bf16-activation-perf/patches/`
(`0001-*.patch` = `7a625fefe`, `0002-*.patch` = `5a354f4a3`; base `dc4e2bfc4`) and added
`archive/work/bf16-activation-perf/NEXT-SESSION-PROMPT.md` for a fresh session: state, backup restore command,
implemented units, measurements/profile, remaining BF16 fusion targets (GDN norm-gate, narrow norms/Q8_1
producers, shared-expert/MMQ/MMB paths), campaign gates and test hygiene.  Delivery `patches/`,
`release.json` and block structure untouched; campaign branch remains local-only.  Earlier campaign
checkpoints: `261228.019` (unit 1), `261228.020` (unit 2).

## 261228.020 (r684, campaign) -- bf16-activation-perf: qwen4exp fused HC on BF16 streams + shared-expert gate fusion on campaign branch (`5a354f4a3`)

Continued `archive/work/bf16-activation-perf/` on local branch `bf16-act-perf` in `~/llama.cpp` (delivery `patches/`,
`release.json` and block structure untouched; not pushed).  Implemented BF16-stream variants of both fused
hyper-connection paths: `ggml_hc_mix`/`ggml_hc_combine` accept BF16 streams and return BF16; the BF16-weight
kernels and the Q8_0/Q6_K exact kernels replay the unfused BF16 chain's per-op BF16 roundings, with a
device/shape capability probe keeping unsupported shapes/back-ends on the chain.  Added a mixed-precision
`sigmoid_mul_add_bf16` fusion for the qwen4exp shared-expert gate (F32 gate/sigmoid, BF16 shared output/MUL/ADD)
with the chain's two BF16 roundings.  All in existing blocks' file ownership; no new block, no delivery patch
edited.

Measured (gfx1201, Qwen4-35B-A3B Q4_K_M `llama-bench -p512 -n32 -r2`): F32 default pp512 3870.9 / tg32 96.88;
F32 `LLAMA_FUSED_HC_MIX=0` price control 3785.0 / 73.04 (HC fusion worth ~25 % tg on F32); BF16 tg32 60.75 ->
71.83 after BF16 fused HC -> 77.59 after shared-expert gate fusion (pp512 3097.6, F32 ~80 %).  BF16 fused HC
output matches the BF16 chain and `GGML_CUDA_FUSE_SIGMOID_MUL_ADD=0` on Q4_K_M seed-42 n16
(`86 chars sha=c5df6febf0a7`); F32 Q4_K_M text unchanged; default F32 coherence Qwen3.5-4B Q8_0 remains
`111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`.  Remaining BF16 overhead is mostly F32-only GDN
norm-gate/narrow-norm/Q8_1-producer fusions, exact dense MMB paths and MMQ fusions; profile, commands and next
steps are in `archive/work/bf16-activation-perf/MEASUREMENTS.md` §7.  BF16 KLD/`test-backend-ops`/MTP/server runme and
cross-arch gates remain owed before any delivery fold (maintainer approval required).

## 261228.019 (r684, campaign) -- bf16-activation-perf: native BF16 matmul stores + fusions on campaign branch (`7a625fefe`)

Started the `archive/work/bf16-activation-perf/` campaign on local branch `bf16-act-perf` in `~/llama.cpp` (delivery
`patches/`/`release.json` untouched; not pushed).  Retired the r675/r684 per-matmul F32-temp wrapper for routes
with native BF16 result support: MMVQ dense (`mul_mat_vec_q_ksplit` variants + non-ksplit), `mul_mat_vec_q_moe`,
MMQ tile/routed-compact/stream-k fixup, `mmid` skipped-slot zeroing, `mul_mat_vec_f`/`_vb`, and direct BF16
`x_bias`/typed stores in the MMVQ/MMVF fusions (including `shared_dst`/`cat_dst`/`dst_gate`).  Enabled BF16
`src1`/result in the MMVQ/MMVF fusion predicates; left MMQ/MMQ-few fusions F32-only for now.  MMB generic
quantized dense tile now takes BF16 `src1` directly as `xhp` and writes BF16 `dst` via `Dh`; the exact MMB
helpers were kept F32-only after a blanket predicate relaxation caused a Qwen4 Q4_K_M aperture fault (their
launch paths write F32 only), and the norm->Q8_1 producer fusion is guarded to F32 norm output.

Measured (gfx1201, Qwen3.5-4B Q8_0): BF16 tg64 90.6 -> 102.6 t/s (F32 108), pp512 ~7.2k -> ~8.4k t/s; short
prompt kernel profile BF16 155.2 -> 120.3 ms, launches 19,866 -> 7,955 (F32 130.6 ms / 5,574; conversion kernel
gone), default F32 text unchanged and BF16 text matches with/without MMB.  Qwen4-35B-A3B Q4_K_M still shows the
remaining gap (pp512 2991 vs F32 3695, tg32 57.4 vs 96.2): unfused qwen4exp HC chain under BF16, dense MMB exact
paths F32-only, and remaining fusion stand-downs.  Measurements and next steps in
`archive/work/bf16-activation-perf/MEASUREMENTS.md` §6; BF16 KLD/test-backend-ops/MTP/cross-arch gates are still owed
before any delivery fold (which needs maintainer approval).

## 261228.018 (r684, post-release) -- PR #682 headline prefill speed-up independently reproduced on the shipped r683/r684 binaries

**What was missed.**  The r684 release validation measured correctness/numerics (gate 93, KLD, gates, cross-arch
coherence) but did not reproduce PR #682's headline throughput claim; the benchmark record only quoted the
contributor's table.  Reproduced after release on the shipped trees so the record carries a delivery measurement.

**Measurement (gfx1201 `soar`, 2x R9700 devices 0,2, Nano UD-Q4_K_XL, Q8_0 K/V, `-ngl 99 -sm tensor -mg 0 -fa on
-b 4096 -ub <ub> -c <ctx>`, pinned `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, `llama-cli` one run per arm).**
r683 = tree `e9c1bce73f397600894c4fb2f53fe4bd39797a77` (`build-r683`, `12ec5d1cd`); r684 = tree
`f4c5770791f208be505f9009efb1f0f67ad87397` (`build-rocm`, `2b8baa674`).  Prompts are the nearest available
`archive/work/nemochonk-followup/prompts` files (~32.8K / ~131.1K / ~261K) rather than the PR's 31K/130K/253K text.

| KV, ubatch | prompt | r683 prefill t/s | r684 prefill t/s | delta | r683 gen t/s | r684 gen t/s |
|---|---|---:|---:|---:|---:|---:|
| Q8_0, 1024 | ~32K | 4277.6 | 4888.9 | **+14.3 %** | 68.4 | 71.5 |
| Q8_0, 1024 | ~131K | 3145.9 | 4704.0 | **+49.5 %** | 67.9 | 68.2 |
| Q8_0, 1024 | ~261K | 2255.4 | 4464.5 | **+97.9 %** | 62.8 | 64.7 |
| Q8_0, 2048 | ~261K | 2448.6 | 5109.7 | **+108.7 %** | 62.3 | 64.5 |

This matches the PR's headline table in direction and magnitude (`-ub 1024`: 4162/3036/2238 -> 4842/4593/4323 t/s;
`-ub 2048` at 253K: 2361 -> 4797 t/s).  Decode is plain `llama-cli` generation, not the PR's MTP-3 server ms/step
(flat-to-slightly-up here).  Logs in `/tmp/bench3_*.log`; recorded in `benchmarks/2026-12-28-pr682-nemochonk-prefill.md`
under "Delivery reproduction of the headline speed-up".

## 261228.017 (r684) -- release actions: `v20-96585a55b-r684` tagged/pushed, fork `rdna-boosts` refreshed; cross-arch, gate evidence and PR acknowledgement; container publish owed

**Release state.**  Integration commit `0cf4ddba646372183f39cde8ce5b754d7e235c6c` on `main` tagged annotated
**`v20-96585a55b-r684`** (tag object `332838665b6246b85756b38e77a9724f12d3e1a1`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r684` -> `0cf4ddba` / `33283866`).  The tag sits on
the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r684` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`f4c5770791f208be505f9009efb1f0f67ad87397`, tip `dc4e2bfc4`, 20 official + 0300 = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`f4c5770791f208be505f9009efb1f0f67ad87397` == `release.json.tree`; applied tip `dc4e2bfc4` == `release.json.tip`;
force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`12ec5d1cd -> dc4e2bfc4`, personal
fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms
`dc4e2bfc47e7f04973a671be79248351f90dadfe`.  `~/llama.cpp` left on branch `rdna-boosts` at `dc4e2bfc4` (tree
`f4c5770791f208be505f9009efb1f0f67ad87397`).

**Cross-arch / evidence.**  Remote gfx1100 (`fingon`) and gfx1151 (`halo`) received the final `release.json`,
`patches/` and `scripts/`; both applied the set via strict 21/21 `scripts/apply-all.sh` at `96585a55b` with
deterministic tip `dc4e2bfc4` and tree `f4c5770791f208be505f9009efb1f0f67ad87397`, rebuilt the whole set `UI=0` `all`
rc 0, and read the same-seed references: gfx1100 9B `116 chars sha=0fcee4c7c9cb`; gfx1151 4B `111 chars
sha=7e6229b260f6` and 9B `116 chars sha=0fcee4c7c9cb`; local 4B `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU
`-sm tensor`).  `check-offline-tests.sh` PASS (4 environment-exempt).  Gate evidence recorded on tree
`f4c5770791f208be505f9009efb1f0f67ad87397`: `validate-set`, `gate-nemochonk-prefill` (gate 93, 21/21),
`gate-nemochonk-tensor-split` (gate 74), `gate-nemochonk-decode` (gate 91, 40 checks), `gate-spec-purity`,
`gate-prefill-logits` (canonical 0.000000 / 100.000 %), `coherence`, `cross-arch-coherence`, `check-gen-docs`,
`check-credit` (66 handles / 262 rows / 0 debt), `check-shlib-symbols` (16/16), `check-offline-tests`; logs under
`~/.cache/rdna-boosts/r684-logs/`; local and remote GPU journals clean.  `check-gen-docs` build ref `2b8baa674`
(tree `f4c57707`); `check-shlib-symbols` 16/16 (8 stale sonames skipped).

**PR acknowledgement.**  PR #682 merged into `main` (`d3f5a02b`) and answered with the fold placement (blocks
`0000`/`0001`/`0004`/`0007`/`0012`/`0016`), the `gqa_min` switch routing, the `LLAMA_NC_TP_CENSUS` diagnostic, the
exact/family-switch numbers and validation: https://github.com/stew675/llama-cpp-rdna-boosts/pull/682#issuecomment-8163781884.

**CI.**  Push/tag GitHub Actions (`Validate delivery set` and `Release patch set v20-96585a55b-r684`) started on
`0cf4ddba`; check `gh run list` after the post-release commit.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r684` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `09d036bba42b`; missing
`full-rocm-10.2-v20-96585a55b-r684`, `rocm-10.2-v20-96585a55b-r684` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag; re-run
`--verify-only` after it reports.

## 261228.016 (r684, contributor PR #682, register @briansp2020) -- NemoChonk prefill: top-k filter, derived-mask indexer + per-device token slices, bitmap sparse lists, query-head tensor split, Q8_0 prefill WMMA indexer and 8-head sparse-tile threshold (`0000` + `0001` + `0004` + `0007` + `0012` + `0016`); release `v20-96585a55b-r684` prepared

**Submission.**  GitHub PR #682 (`@briansp2020`, `register`, `wip/nemochonk-prefill-r680`) packages seven patches on
r680/r681.  The PR branch was merged into `main` (`d3f5a02b`) for the formal merged-PR acknowledgement, then
adapted and folded into existing blocks; the submission moved whole to
`archive/work/pr-682-nemochonk-prefill-r680/` with `RESOLUTION.md` (no stub).

**Assessment / adaptation.**  Accepted; no rejection.  Fold placement: block `0000` (`ggml-ext.h`, `ggml.c`,
`ggml-backend-meta.cpp`: derived-mask op params + `TOKEN_SCATTER` split state), `0001` (`ggml-cpu.cpp` CPU derived
mask), `0004` (`fattn-common.cuh` + `fattn.cu` bitmap sparse-list hunks), `0007` (`top-k.cu` filtered long-row
selection), `0012` (`fattn.cu` STEP 1B comment, `lightning-indexer.cu`, `llama-kv-region.cpp`, `llama-model.cpp`,
`nemochonk.cpp`), `0016` (`fattn.cu` `gqa_min` hunk, because `n_q_band` is block-0016-owned).  No block
added/renumbered/retired.  Polish: `gqa_min` in `ggml_cuda_get_best_fattn_kernel` is gated on
`GGML_CUDA_FA_TILE_Q8_SPARSE` so `=0` restores the pre-0004 dispatch; `LLAMA_NC_TP_CENSUS=1` diagnostic added
(once-per-model model-keyed `NemoChonk tensor-split attention: nc_attn_split=... tp_attn=...`, and per-shape
`NemoChonk indexer prefill: derived=1 tokens=... devs=... split=... rows_max=... parts=...`); the `llama-kv-region.cpp`
window warning now names NemoChonk with `LLAMA_NC_TP_ATTN`.

**Numeric (final tree).**  Six rows in `scripts/numeric-defaults.tsv` (`GREEDY-PURITY.md` §140): exact
`r684-topk-filter` (ctx 16384 q8_0 1 GPU vs `GGML_CUDA_TOP_K_FILTER=0` **0.000000 / 100.000 %**, base PPL 3.6965),
`r684-derived-mask-tp-indexer` (ctx 8192 2-GPU tensor F16 vs `LLAMA_NEMOCHONK_DERIVED_MASK=0` **-0.000000 /
100.000 %**, base PPL 6.5271; ctx 2048 vs derived=0 and vs `LLAMA_NC_TP_INDEXER=0` both **0.000000 / 100.000 %**,
base PPL 5.1456), `r684-sparse-list-bitmap` (`fah` harness 36/36 hashes equal r680/r683 on gfx1201, clean on
gfx1100/gfx1151); family-switch `r684-q8-sparse-tile-gqa8` (ctx 3072 2-GPU tensor q8_0 ub8/control 4 vs
`GGML_CUDA_FA_TILE_Q8_SPARSE=0` **0.001019 / 98.502 %**, base 7.1434 / control 7.1471, control 0.001592 / 97.329 %;
ctx 4096 read 97.460 % vs 97.362 % control and was not used), `r684-nc-tp-attn` (ctx 8192 2-GPU tensor q8_0
ub1024/control 512 vs `LLAMA_NC_TP_ATTN=0` **0.001271 / 98.120 %**, base 6.5264 / control 6.5201, control 0.001236 /
98.120 %), `r684-q8-wmma-indexer-prefill` (ctx 8192 1 GPU q8_0 ub1024/control 512 vs
`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` **0.001197 / 98.095 %**, base 6.5224 / control 6.5214, control 0.001337 /
97.851 %).  Op matrices: `TOP_K` 534/534, `LIGHTNING_INDEXER` 374/374; `tkh` 637/637 on gfx1201/gfx1100/gfx1151.

**Gate 93 / release gates.**  New gate 93 `scripts/gate-nemochonk-prefill.sh` covers the `LLAMA_NC_TP_CENSUS` arms
(2-GPU default `nc_attn_split=1 tp_attn=1` and `derived=1 tokens=64 devs=2 split=1`, `LLAMA_NC_TP_ATTN=0`
`nc_attn_split=0 tp_attn=0`, `LLAMA_NC_TP_INDEXER=0` `devs=1 split=0`, 1-GPU `derived=1 ... devs=1 split=0`, absence
under `LLAMA_NEMOCHONK_DERIVED_MASK=0` and `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`), the seven KLD comparisons above
(tight 0.000001 / 99.99 for exact, default limits with controls for family-switches) and the GPU journal: gate 93
**PASS 21/21** on tree `f4c5770791f208be505f9009efb1f0f67ad87397`.  Also PASS on that tree (derived tip
`dc4e2bfc4`, release `v20-96585a55b-r684`): `validate-set.sh` (strict 21/21 fresh-tarball apply, tree match,
whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 5 new envs, hub churn 1
code header, credit 66 handles / 262 rows / 0 debt, numeric 78 rows); whole-set `all` build rc 0 (and on gfx1100
`fingon` + gfx1151 `halo`); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; gate 74
`gate-nemochonk-tensor-split.sh` PASS (3-device Q8 `7237543b6dda`, 2-device Q4 `7237543b6dda` / MTP-3
`7c30b7613866`, Qwen3.8 Q6_K `d6b95785f1b4`); gate 91 `gate-nemochonk-decode.sh` PASS 40 checks (anchors
`6ef84c3c8334` / `c9756d944848` / `271c568b23d5`, F16 `6dc6594e5d70`, short-prefill tight arm);
`gate-spec-purity.sh` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`, four axes, width probe PASS);
`check-gen-docs.sh` OK; `check-credit.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4
environment-exempt).  Coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor);
cross-arch `fingon` gfx1100 9B `116 chars sha=0fcee4c7c9cb`, `halo` gfx1151 4B `111 chars sha=7e6229b260f6` and 9B
`116 chars sha=0fcee4c7c9cb`, strict 21/21 apply with deterministic tip `dc4e2bfc4` on both, GPU journals clean.
Gate evidence recorded with `scripts/gate-evidence.sh` on tree `f4c5770791f208be505f9009efb1f0f67ad87397` for all
twelve gates above (`validate-set`, `gate-nemochonk-prefill`, `gate-nemochonk-tensor-split`, `gate-nemochonk-decode`,
`gate-spec-purity`, `gate-prefill-logits`, `coherence`, `cross-arch-coherence`, `check-gen-docs`, `check-credit`,
`check-shlib-symbols`, `check-offline-tests`).

**Records.**  Patch set regenerated and `release.json` derived `v20-96585a55b-r684` (tree
`f4c5770791f208be505f9009efb1f0f67ad87397`, derived tip `dc4e2bfc4`, 20 official + 0300 = 21 default, 0 optional);
`DIAGNOSTIC.md`/`ENVIRONMENT.md` §75 (extended §73), `scripts/numeric-defaults.tsv`, `INVARIANTS.md` r684,
`GREEDY-PURITY.md` §140, `CONTRIBUTORS.md` PR #682, `benchmarks/2026-12-28-pr682-nemochonk-prefill.md` +
`benchmarks/README.md`, `patches/README.md` 261228.016, `scripts/README.md` gate 93, `MANIFESTS.md` gate 93,
`wip/CAMPAIGNS.md` archived note, archived submission + `RESOLUTION.md`.

## 261228.015 (r683) -- release actions: `v20-96585a55b-r683` tagged/pushed, fork `rdna-boosts` refreshed; cross-arch, offline tests and PR acknowledgement; container publish owed

**Release state.**  Integration commit `56490ced065a88829cb7929d4f77835c4a5fbe05` on `main` tagged annotated
**`v20-96585a55b-r683`** (tag object `417b2a155ba707fa4ca724ded350d8ff5a2033b2`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r683` -> `56490ced` / `417b2a15`).  The tag sits on
the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r683` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`e9c1bce73f397600894c4fb2f53fe4bd39797a77`, tip `12ec5d1cd`, 20 official + 0300 = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`e9c1bce73f397600894c4fb2f53fe4bd39797a77` == `release.json.tree`; applied tip `12ec5d1cd` == `release.json.tip`;
force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`fc296ae34 -> 12ec5d1cd`, personal
fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms
`12ec5d1cdac316db3a1837138e6a16d0f3b7e725`.  `~/llama.cpp` left on branch `rdna-boosts` at `12ec5d1cd` (tree
`e9c1bce73f397600894c4fb2f53fe4bd39797a77`).

**Cross-arch / evidence.**  Remote gfx1100 (`fingon`) and gfx1151 (`halo`) fetched `56490ced`, applied the set via
strict 21/21 `scripts/apply-all.sh` (tree `e9c1bce7`), rebuilt the whole set `UI=0` `all` rc 0, and read the same-seed
references: gfx1100 9B `116 chars sha=0fcee4c7c9cb`; gfx1151 4B `111 chars sha=7e6229b260f6` and 9B `116 chars
sha=0fcee4c7c9cb`; 4B absent on fingon.  The NemoChonk short-prefill point was also run on both non-RDNA4 arches
(GSQ-RCO-IQ3_S, 3584 tokens `-ub 1024`, Q8_0 KV, vs `LLAMA_NEMOCHONK_SPARSE_ATTN=0`, tight 0.0005 / 99.5 %): gfx1100
`-ncmoe 40 -lme mirror` **0.000000 / 100.000 %** (base PPL 7.0546) and gfx1151 1 GPU **-0.000000 / 100.000 %** (base
PPL 7.0612), proving the non-RDNA4 default path is the dense top-k mask and matches the reference.  `check-offline-tests.sh`
PASS on the CPU-only 21-block build (4 environment-exempt); journals/logs clean.  Gate evidence recorded on tree
`e9c1bce73f397600894c4fb2f53fe4bd39797a77` for `validate-set`, `gate-nemochonk-decode` (43 checks), `gate-prefill-logits`
(canonical 0.000000 / 100.000 % plus `r683-nemochonk-sparse-short-prefill`), `gate-spec-purity`, `coherence`,
`cross-arch-coherence`, `cross-arch-nemochonk-short-prefill`, `check-gen-docs`, `check-credit` (66 handles / 261 rows /
0 debt), `check-shlib-symbols` (16/16) and `check-offline-tests`.

**PR acknowledgement.**  PR #681 merged (`26c75ab0`) and answered with the reproduction, the adaptation (full
eligibility mirror + `llama_dev_all_rdna4()`), the claim correction (the HIP tile / CDNA / NVIDIA sparse paths also
read the top-k list when selected; RDNA4-only condition kept conservative), the extended gate 91 arm and the
validation: https://github.com/stew675/llama-cpp-rdna-boosts/pull/681#issuecomment-8160413691.

**CI.**  GitHub Actions on `56490ced`: `Validate delivery set` (both push and tag runs) and `Release patch set
v20-96585a55b-r683` all completed successfully; GitHub Release assets published.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r683` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `aa5d36d39bfc`; missing
`full-rocm-10.2-v20-96585a55b-r683`, `rocm-10.2-v20-96585a55b-r683` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag; re-run
`--verify-only` after it reports.

## 261228.014 (r683, contributor PR #681, register @briansp2020) -- NemoChonk prefill hands the top-k list to FLASH_ATTN_EXT only where a kernel reads it (`0012`); release `v20-96585a55b-r683` prepared

**Submission.**  GitHub PR #681 (`@briansp2020`, `register`) packages `wip/nemochonk-short-prompt-topk-r680`: one
patch in `src/llama-graph.cpp` for the NemoChonk prefill top-k sparse attention defect.  The PR branch was merged
into `main` (`26c75ab0`) for the formal merged-PR acknowledgement, then adapted and folded into existing block
`0012`; the submission moved whole to `archive/work/pr-681-nemochonk-short-prompt-topk-r680/` with `RESOLUTION.md`.

**Assessment / adaptation.**  The claims reproduce exactly on gfx1201/ROCm 10.2: the direct sparse branch
(`LLAMA_NEMOCHONK_SPARSE_ATTN=3`, default) handed `top_k` to `FLASH_ATTN_EXT` without a dense top-k mask for every
`n_tokens > 8` prefill, but only the RDNA4 head-256 sparse MMA kernel consumes that list; any other kernel ignores
it and attends to every visible cell.  Nano UD-Q4_K_XL 2x R9700 `-sm tensor` q8_0 `-ub 1024`, 5 x 3584-token chunks
vs `LLAMA_NEMOCHONK_SPARSE_ATTN=0` (base PPL 5.3633): pre-fix tree `aade4e40` **0.001356 / 98.392 %**, fixed tree
`e9c1bce7` **0.000000 / 99.978 %** (control `-ub 512` 0.001681 / 98.314 %).  **Adaptation:** `direct_sparse` now
mirrors the kernel's remaining guards (`k->ne[0]`/`k->ne[1] > 0`, mask shape, `!attn_soft_cap`, ALiBi 0) and a
new `llama_dev_all_rdna4()` helper requires EVERY device of a meta layer to be RDNA4 (`llama_hint_device_rdna4` is
any-of); every other shape builds the dense top-k mask.  The PR's blanket "only the RDNA4 kernel reads the list"
is corrected in the record: the HIP tile sparse launcher and the CDNA/NVIDIA MMA sparse kernels also read it when
selected, and are deliberately not mirrored (conservative, unvalidated there, other backends out of scope).  No
new env var, option, `#define`, block or default; no block added, renumbered or retired.

**Numeric / gates (docs-only PR; no kernel change).**  New numeric row `r683-nemochonk-sparse-short-prefill`
(family-switch; base 5.3633 / control 5.3683, candidate 0.000000 / 99.978 %, control 0.001681 / 98.314 %).  Gate 91
gained a tight-threshold single-GPU short-prefill KLD arm (`-ncmoe 40 -lme mirror`, 3584 tokens `-ub 1024`,
`--max-kld 0.0005 --min-top-p 99.5`): pre-fix **0.001276 / 98.437 %**, fixed **0.000000 / 100.000 %**; the full
gate PASSes 43 checks.  Also PASS on tree `e9c1bce73f397600894c4fb2f53fe4bd39797a77` (derived tip `12ec5d1cd`):
`validate-set.sh` (strict 21/21 fresh-tarball apply, tree match, whitespace, closure 17/32, syntax 73/76, rung 0
unexplained / 0 new, hub churn 0, credit 66 handles / 261 rows / 0 debt, numeric 72 rows); whole-set `all` build rc 0;
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-spec-purity.sh --no-probe` PASS (q8_0
`7faa30b876f7`, bf16 `9fde951db8b9`, four axes); `check-gen-docs.sh`, `check-credit.sh`, `check-shlib-symbols.sh`
16/16; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); offline tests and
cross-arch builds recorded in 261228.015.

**Records.**  Patch set regenerated and `release.json` derived `v20-96585a55b-r683` (tree
`e9c1bce73f397600894c4fb2f53fe4bd39797a77`, tip `12ec5d1cd`, 20 official + 0300 = 21 default, 0 optional);
`patches/README.md` 261228.014, `INVARIANTS.md` r683, `CONTRIBUTORS.md` PR #681, `scripts/README.md` gate 91,
`scripts/numeric-defaults.tsv`, `benchmarks/2026-12-28-pr681-nemochonk-short-prefill.md`, archived submission +
`RESOLUTION.md`.

## 261228.013 (r682) -- release actions: `v20-96585a55b-r682` tagged/pushed, fork `rdna-boosts` refreshed; CI green; container publish owed

**Release state.**  Integration commit `8cfcc1f7b0fba989bea98f5dc67840c68dcd1f15` on `main` tagged annotated **`v20-96585a55b-r682`** (tag object `d944133bad81276b02357012054e61226b93b751`) and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r682` -> `8cfcc1f7` / `d944133b`).  The tag sits on the integration commit; this post-release records commit follows it on `main`.  `release.json` = `v20-96585a55b-r682` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `aade4e40188e4c0a579c21c0e7d278930d1e4db6`, tip `fc296ae34`, 20 official + 0300 = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree `aade4e40188e4c0a579c21c0e7d278930d1e4db6` == `release.json.tree`; applied tip `fc296ae34` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts` (already at `fc296ae34`, everything up-to-date); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms `fc296ae34f8321dcfbb79cc3af812f7c96b0c7a7`.  `~/llama.cpp` left on branch `rdna-boosts` at `fc296ae34` (tree `aade4e40188e4c0a579c21c0e7d278930d1e4db6`).

**CI.**  GitHub Actions on the push/tag: `Validate delivery set` on `main` and on tag `v20-96585a55b-r682`, and `Release patch set v20-96585a55b-r682` all completed successfully; GitHub Release assets published.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r682` (present `full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `6d4c610376e9`; missing `full-rocm-10.2-v20-96585a55b-r682`, `rocm-10.2-v20-96585a55b-r682` and module coverage of the release-tagged full image).  The off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag; re-run `--verify-only` after it reports.

## 261228.012 (r682, `TODO` #502-#505 closed) -- final-tree validation refresh on `aade4e40`, gate-script lazy-mode/ITL/lone-prefill fixes, SYCL env scope note; release `v20-96585a55b-r682` prepared

**Scope.**  Resolved the four r677 follow-ups on the current release tree `aade4e40188e4c0a579c21c0e7d278930d1e4db6` (`v20-96585a55b-r681`; the r677 items were superseded by r678-r681, so the validation was refreshed on the current tree rather than the superseded `83bb8dc8`).  No delivery patch artifact changed; `release.json` tree/tip stay `aade4e40...` / `fc296ae34` (derived), with only the release revision moved to **`v20-96585a55b-r682`**.

**`#502` closed -- cross-arch validation on current tree.**  `fingon` (gfx1100) and `halo` (gfx1151) pulled the tree, ran whole-set `UI=0` `all` builds rc 0, and read the same-seed references: gfx1100 Qwen3.5-9B Q8_0 **116 chars sha=0fcee4c7c9cb**; gfx1151 Qwen3.5-4B Q8_0 **111 chars sha=7e6229b260f6**; local gfx1201 Qwen3.5-4B Q8_0 **111 chars sha=7e6229b260f6** on 1 GPU and 3-GPU tensor.  GPU journals and step logs clean; evidence `cross-arch-coherence` recorded on `aade4e40...`.

**`#503` closed -- release/blocker gates, extra gate-16 shapes and BF16 arms on `aade4e40...`.**  All six blocker gates **PASS**: `gate-hc-base-copy` (anchor `a6aa7c878368`, `hc=0`, `made>0`, `mmb=4`/`bf16=1`, per-device retained 123.1/123.1/114.1 MiB <= 512 MiB, cache-off `bf16=0`, `MUL_MAT_ID` 119/119), `gate-gdn-epi` (`GPU_MERGED=0,1,2`; f32/q4k/merged mechanism + bit-identical on/off text at ub 2/4/8/512), `gate-hc-fusions` (STEW675 IQ4_NL, HIP_VISIBLE_DEVICES=0,1,2; all hard arms `446 2913056a7b48`), `gate-kv-residency` (full gate; 1-GPU pool text `5fe6a1bd77a4`, stale re-prefill `bad 0` vs control `224583911`, 2-device pool 849 chars same text), `gate-prefill-fairness` (all four MANIFESTS gate-16 shapes: dense 4B 2.6x/share 15-15; streamed host-expert Flash-Next IQ3_XXS `-sm tensor --n-cpu-moe 47` `MOE_EXPERT_CACHE_MIB=8192` 2.4x/share 15-15; pooled KV Flash-Next `--kv-unified --kv-attendance-pool on` 4.1x; 27B + `draft-mtp n3` 4.3x, acceptance 0.943) and `gate-prefill-duty` (all three shapes: dense 4B 14->121 tokens 8.6x/stretch 2.16x; 27B + `draft-mtp n3` 52->393 7.6x/stretch 1.81x/acceptance 0.93237 both; 35B-A3B `-n-cpu-moe 47 MOE_EXPERT_CACHE_MIB=8192` 14->199 14.2x/stretch 1.57x).  BF16 opt-in candidate canonical point re-read **0.000783 / 98.696 %** (base F32 `0.000000 / 100.000 %`), and BF16 on/off arms (4B, 35B-A3B, Qwen4 IQ4_XS, Flash-Next IQ3_S, 27B NVFP4; `--act-type`/env precedence, tensor/relaxed-tensor, `-ncmoe`+`--moe-cache-mib`, `--host-experts pool`, KV window+pool) all rc 0 with `resolve_act_type: act_type = bf16` on opt-in arms.  Release checks re-recorded on the tree: `validate-set`, `check-gen-docs`, `check-credit` (66h/260r/0d), `check-shlib-symbols` 16/16, `check-offline-tests` PASS (4 env-exempt), `coherence`, `check-rung-file-sets` 0 unexplained.  Evidence recorded for every PASS on `aade4e40...`.

**Gate-script fixes found during the refresh.**  (1) **`--lazy-mode on` for the large PLE/Flash-Next shapes:** the `gate-kv-residency` pool arms plus `gate-host-expert-text`, `gate-qsa-topk-regular` and `gate-qwen4exp-quant-coherence` still used `-lm none -lzm off`, which loads the PLE table whole (~72 GiB host) and thrashed the 91 GiB box; they now pass `--lazy-mode on` (documented in `scripts/README.md`).  (2) **Streamed host-expert fairness ITL bound:** `gate-prefill-fairness` now treats a host-expert/server-args-detected shape like the streaming-KV fixed-cost case (`baseline_max x 0.75`), because the per-step host-expert/PLE fixed cost does not scale with the chunk; the candidate read 945 ms against the old proportional bound 764 ms while still 1.8x better than baseline.  (3) **Duty lone-prefill ordering:** `gate-prefill-duty` measured its lone-prefill arm after the mixed arm on the same server; on the 27B+draft-mtp shape that reported -7.5..-8.3 % for a correct duty cycle.  It now measures lone prefill on its own fresh server per arm (session-scheduling README §6.1 trap 2), and the shape PASSes.  MANIFESTS gates 30/31 updated to match.

**`#504` closed -- MTP four-axis Protocol A on `aade4e40...`.**  Canonical `Qwen3.8-27B UD-Q4_K_XL`, 1 GPU gfx1201, `-n 3000`, bf16 KV, ctx 32768, seed 42/temp 0, reasoning on for R and off for P/C/K, `ROCBLAS_USE_HIPBLASLT=0`, `--lazy-mode on`, `draft-mtp n3` vs `--spec-type none` in 12 runs (8 text, 4 `-lv 4` draft acceptance).  Purity `none == draft-mtp` on all four axes: R `11746 0ed5339533ab`, P `7348 be8f1b6f9c12`, C `12637 c1c0b6fd8eaa`, K `2174 a87c4318b649`; rates plain -> draft **31.5->60.4 (1.92x) / 31.1->70.4 (2.26x) / 31.5->81.6 (2.59x) / 31.8->87.1 (2.74x) t/s**; draft acceptance **0.59283 / 0.78683 / 0.91781 / 0.99200** (mean len 2.78/3.36/3.75/3.98), all >= 0.45 and MTP >= plain; GPU journal and all 12 logs clean.  Evidence `mtp-four-axis` recorded.

**`#505` closed -- `GGML_SYCL_DNN_DETERMINISTIC` scope record.**  Upstream HOP-4 `27f9abaa5` adds the SYCL-only variable (read only by `ggml/src/ggml-sycl/ggml-sycl.cpp` under `GGML_SYCL_DNNL`, default `0`, documented in upstream `docs/backend/SYCL.md`).  Recorded as **upstream-owned and out of scope** for this AMD/ROCm delivery in `ENVIRONMENT.md` §74 and `DIAGNOSTIC.md` §74 (no HIP/ROCm path reads it; no code change).

**Records.**  No block added/renumbered/retired; no patch artifact changed; `release.json` re-derived `v20-96585a55b-r682` (tree `aade4e40188e4c0a579c21c0e7d278930d1e4db6`, tip `fc296ae34`); `TODO.md` #502-#505 retired (next free handle stays #507); `INVARIANTS.md` r682; `ENVIRONMENT.md`/`DIAGNOSTIC.md` §74; `MANIFESTS.md` gates 30/31; `scripts/README.md`; gate scripts above.

## 261228.011 (r681) -- release actions: `v20-96585a55b-r681` tagged/pushed, fork `rdna-boosts` refreshed; cross-arch, offline tests, canonical KLD and CI green; container publish owed

**Release state.**  Integration commit `7ee9553332a32d4e33c6bd85452eb9322cc97337` on `main` tagged annotated
**`v20-96585a55b-r681`** (tag object `962136a2de7e7fc888302ab0f6299f37975840b5`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r681` -> `7ee95533` / `962136a2`).  The tag sits on
the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r681` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`aade4e40188e4c0a579c21c0e7d278930d1e4db6`, tip `fc296ae34`, 20 official + 0300 = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`aade4e40188e4c0a579c21c0e7d278930d1e4db6` == `release.json.tree`; applied tip `fc296ae34` == `release.json.tip`;
force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`517be8f3f -> fc296ae34`, personal
fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms
`fc296ae34f8321dcfbb79cc3af812f7c96b0c7a7`.  `~/llama.cpp` left on branch `rdna-boosts` at `fc296ae34` (tree
`aade4e40188e4c0a579c21c0e7d278930d1e4db6`).

**Cross-arch / evidence.**  Remote gfx1151 (`halo`) and gfx1201 (`soar`) pulled `7ee95533`, re-applied the set via
strict 21/21 `scripts/apply-all.sh` (applied tree `aade4e40188e4c0a579c21c0e7d278930d1e4db6`, tip `fc296ae34`),
and rebuilt the whole set `all` rc 0.  `test-backend-ops -o MUL_MAT`: gfx1100 (`fingon`) **4126/4126** (was
4125/4126); gfx1151 (`halo`) **4126/4126** (the targeted BF16 case failed pre-fix `ERR ~2.6` and passes fixed);
gfx1201 (`soar`) targeted case PASS (full matrix was 4126/4126 pre-fix and is unchanged on the F32 direct path).
Coherence: gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`, gfx1201 4B
`111 chars sha=7e6229b260f6`.  Canonical `gate-prefill-logits.sh` on gfx1201 (`soar`, Qwen3.8-27B Q8_0) **0.000000
mean KLD / 100.000 % same-top-p** PASS (base PPL 5.9322); GPU journal clean.  `check-offline-tests.sh` PASS (4
environment-exempt); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS (66 handles /
260 rows / 0 debt); `validate-set.sh` PASS.  CI on the push/tag: `Validate delivery set` (main and tag) and
`Release patch set` all succeeded; GitHub Release `v20-96585a55b-r681` published `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json` and `SHA256SUMS`.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r681`; the off-host
`radiance` worker (`scripts/container-watch.sh`, `build-containers.sh --push --prune --force`) was building them
at record time.  Re-run `--verify-only` after it reports.

## 261228.010 (r681, `TODO` #506 closed) -- BF16 cuBLAS temp-output batch stride uses the actual C element size (`0012`); release `v20-96585a55b-r681` prepared

**Root cause / fix.**  `TODO` #506's lone gfx1100 `MUL_MAT` failure
(`type_a=bf16,type_b=f32,m=1,n=37,k=4,bs=[8,1],nr=[1,3]`, ERR ~2.1 with run-to-run variation) was a
block `0012` regression in the upstream src0-broadcast-across-dim-3 branch of
`ggml_cuda_mul_mat_cublas_impl` (`ggml/src/ggml-cuda/mm.cu`).  Block `0012`'s `prefer_f32_output` false path
(RDNA3, RDNA3_5, RDNA4_M, CDNA) allocates a BF16/F16 `dst_temp` and halves `nbd2`/`nbd3` to that element
size, but the new branch still divided `nbd2` by `ggml_type_size(dst->type)` (F32 = 4), truncating the batch
stride (`n=37` -> 18) and leaving half of each batch unwritten.  The same case reproduced pre-fix on gfx1151
(`ERR ~2.6`); gfx1201 passes because its `prefer_f32_output` path writes F32 directly (stride 37 either way).
The stride now uses the element size of the C type actually passed to cuBLAS
(`cu_data_type == CUDA_R_32F ? sizeof(float) : sizeof(cuda_t)`); block `0012`'s commit message carries the
r681 note.  No block, option, env var, define or default changed.

**Validation (tree `aade4e40188e4c0a579c21c0e7d278930d1e4db6`, derived tip `fc296ae34`; gfx1100 unless noted).**
`test-backend-ops test -b ROCm0 -o MUL_MAT` **4126/4126** on gfx1100 (was 4125/4126; the failing case repeated
3/3 PASS fixed and with `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`, `=f32` control PASS); targeted case PASS on
gfx1201 (`soar`, pre-fix PASS) and to be rechecked on gfx1151 (`halo`) after the release sync; coherence
Qwen3.5-9B Q8_0 `116 chars sha=0fcee4c7c9cb`; whole-set `all` build rc 0; `validate-set.sh` PASS (strict
21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within 32, block syntax 73 within 76, rung 0
unexplained, hub churn 0, credit 66 handles / 260 rows / 0 debt, numeric 71 rows); `check-shlib-symbols.sh`
16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS.  `release.json` derived `v20-96585a55b-r681` (base
`96585a55b`, 20 official + 1 temporary = 21 default blocks, 0 optional, tree `aade4e40188e4c0a579c21c0e7d278930d1e4db6`,
tip `fc296ae34`).  Records: `patches/README.md` 261228.010, `INVARIANTS.md` r681.

## 261228.009 (r680) -- release actions: `v20-96585a55b-r680` tagged/pushed, fork `rdna-boosts` refreshed; cross-arch and offline tests green; container publish owed

**Release state.**  Integration commit `27af69039e13a99f26529063f331fde8057cb70f` on `main` tagged annotated
**`v20-96585a55b-r680`** (tag object `9ba7568226a40520388abb178c27c0ffaf5fec18`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r680` -> `27af6903` / `9ba75682`).  The tag sits on
the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r680` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`8feb78a5c185846a912417c360a360beda3e5d58`, tip `517be8f3f`, 20 official + 0300 = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`8feb78a5c185846a912417c360a360beda3e5d58` == `release.json.tree`; applied tip `517be8f3f` == `release.json.tip`;
force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`f58c12792 -> 517be8f3f`, personal
fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms
`517be8f3f033c0e4c77a6519951d73507cbe93ae`.  `~/llama.cpp` left on branch `rdna-boosts` at `517be8f3f` (tree
`8feb78a5c185846a912417c360a360beda3e5d58`).

**Cross-arch / evidence.**  Remote gfx1100 (`fingon`) and gfx1151 (`halo`) pulled `27af6903`, re-applied the set via
strict 21/21 `scripts/apply-all.sh` (applied tree `8feb78a5c185846a912417c360a360beda3e5d58`, tip `517be8f3f`),
rebuilt the whole set `all` rc 0 and `test-kv-cache` rc 0: gfx1100 9B coherence `116 chars sha=0fcee4c7c9cb`
(the 4B file is not present on `fingon`), gfx1151 4B `111 chars sha=7e6229b260f6` and 9B `116 chars sha=0fcee4c7c9cb`.
`check-offline-tests.sh` PASS (4 environment-exempt tests, CPU-only build of the 21-block default set).
Gate evidence recorded on tree `8feb78a5c185...` for `validate-set`, `gate-nemochonk-decode` (37 checks),
`gate-spec-purity`, `gate-prefill-logits` (canonical 0.000000 / 100.000 % plus the two r680 family-switch
points), `test-backend-ops-lightning-indexer` (374/374), `test-backend-ops-flash-attn-ext` (8167/8167),
`coherence`, `cross-arch-coherence`, `check-gen-docs`, `check-credit` (66 handles / 260 rows / 0 debt),
`check-shlib-symbols` (16/16), `check-offline-tests` and `check-rung-file-sets` (0 unexplained, 3 new envs).
`~/llama.cpp` whole-set `all` build rc 0; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; coherence
Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor).

**PR acknowledgement.**  PR #679 merged (`6112f8f5`) and answered with the integration summary, the decode/verify
adaptation `tokens <= 8` and the validation results: https://github.com/stew675/llama-cpp-rdna-boosts/pull/679#issuecomment-8154384768.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r680` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `7a12e7e41e84`; missing
`full-rocm-10.2-v20-96585a55b-r680`, `rocm-10.2-v20-96585a55b-r680` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag; re-run
`--verify-only` after it reports.

## 261228.008 (r680, contributor PR #679, register @briansp2020) -- RDNA4 4-head lightning-indexer kernels and Q8_0 KV/indexer decode paths (`0000` + `0012`); release `v20-96585a55b-r680` prepared

**Submission.**  GitHub PR #679 (`@briansp2020`, `register`) packages `wip/indexer-gfx12-q8-r674`: 0001 adds
RDNA4 register-resident batch/pack arms for the 4-head lightning indexer (bit-identical), 0002 routes Q8_0 K/V
decode/verify sparse attention through the sparse tile kernel's raw-cache row loader, 0003 puts Q8_0 indexer keys
on the 4-head WMMA kernel on RDNA4.  The PR branch was merged into `main` (`6112f8f5`) for the formal merged-PR
acknowledgement, then adapted and folded into existing blocks `0000` (FA tile loader + 72 op-matrix cases) and
`0012` (indexer kernels, NemoChonk Q8_0 graph/indexer routing, `llama_hint_device_rdna4` non-static declared in
`llama-ext.h`); submission archived at `archive/work/pr-679-indexer-gfx12-q8-r674/` with `RESOLUTION.md`.

**Assessment / adaptation.**  The claims reproduce on gfx1201/ROCm 10.2: 0001 reads 110/110 identical F16/F32
harness hashes and 0.000000 / 100.000 % F16 KLD (ub1024 and ub16), with 131K F16 KV prefill 2851 -> 3002 t/s
(+5.3 %) and decode flat; 0002+0003 on Nano Q8_0 KV 2x R9700 MTP-3 read 131K prefill 2851 -> 2984 t/s and decode
ms/step 28.14 -> 24.37 (-13.4 %), 32K 23.44 -> 21.84.  **Adaptation:** the PR's 0003 dense Q8_0 indexer at prefill
widths costs +1.7 GiB VRAM at `-ub 1024` (fuller-GPU peak 29697 -> 31400 MiB) and **OOMs the 2x R9700
262144-context `-ub 2048` startup** (883 MiB MTP draft compute buffer failed on device 1) for no prefill win in
the PR's own table; it is limited to decode/verify width (`tokens <= 8`, `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0`
restores the filtered/generic path) and prefill keeps the fused filtered op, so VRAM returns to baseline and
`-ub 2048` loads (adapted 2844 t/s / 116.4 t/s / 24.88 ms/step at 131K; 4265 t/s at 32K `-ub 2048`, 30010/30270
MiB).  The `LLAMA_NEMOCHONK_FILTERED_INDEXER=1` overload was dropped so the existing switch keeps its semantics;
the graph helper uses `model.dev_layer(il)`.  `GGML_CUDA_FA_TILE_Q8_SPARSE=0` restores `kv_rows`; other arches keep
the pre-r680 path.

**Placement / numeric / gates.**  Blocks `0000` (fattn-tile.cuh, attention.cpp) and `0012` (lightning-indexer.cu,
llama-graph.cpp, llama-model.cpp, nemochonk.cpp, llama-ext.h); block messages carry the r680 notes; no block added,
renumbered or retired; two new kill switches documented in `DIAGNOSTIC.md`/`ENVIRONMENT.md` §73.  Numeric rows:
`r680-rdna4-indexer-kernels` exact (0.000000 / 100.000 %, base PPL 7.2096), `r680-q8-sparse-tile` family-switch
(0.000569 / 99.218 %, base 7.2090 / control 7.2101; control 0.000620 / 98.779), `r680-q8-wmma-indexer`
family-switch (0.000447 / 99.072 %, base/control 7.2181; control -0.000000 / 99.951).  `test-backend-ops`
LIGHTNING_INDEXER **374/374**, FLASH_ATTN_EXT **8167/8167**; gate 91 extended and **PASS** (37 checks); gate
`gate-spec-purity.sh --no-probe` **PASS**; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** PASS
(unchanged from r679); `validate-set.sh` PASS; whole-set `all` build rc 0; coherence unchanged.  Patches
regenerated; `release.json` derived `v20-96585a55b-r680` (tree `8feb78a5c185846a912417c360a360beda3e5d58`, derived
tip `517be8f3f`).  Records: `patches/README.md` 261228.008, `INVARIANTS.md` r680, `CONTRIBUTORS.md` PR #679,
`benchmarks/2026-12-28-pr679-rdna4-indexer-q8-decode.md`, `scripts/README.md` gate 91,
`scripts/numeric-defaults.tsv` r680 rows, `wip/CAMPAIGNS.md`.

## 261228.007 (no delivery revision) -- seeded `archive/work/bf16-activation-perf/`: BF16 activation performance regression on RDNA (r679)

**Finding.**  `--act-type bf16` on the r679 delivery is 13-49 % slower than the F32 default, not faster.  The r679
Qwen4-35B-A3B GSQ-RCO-IQ3_S `runme` measures **F32 3411 t/s prefill / 187 t/s decode** vs **BF16 2675 t/s (-22 %) /
95 t/s (-49 %)**; Qwen3.5-4B Q8_0 `llama-bench` reads pp512 **9955 -> 7893 (-21 %)** and tg64 **106.9 -> 92.6
(-13 %)**.  The r675 union wired BF16 to HIP by wrapping every BF16-result `MUL_MAT`/`MUL_MAT_ID` through
`ggml_cuda_mul_mat_via_type(..., GGML_TYPE_F32)` (`mm.cu:1154-1163`, `1357-1363`): F32 temporary + per-matmul
`convert_unary_cont_vec4<float,bf16>` launch.  Every delivery fast path is F32-only: generic MMB requires F32
src1/dst (`mmb.cu:8336/8456`), MMVQ/MMVF/MMQ fusions require F32 (`mmvq.cu:4804-4825`, `mm.cu:701-735`,
`ggml-cuda-try-fuse.cu:142-163`), MMQ/MMQ-few/MMVF/mmid/moe-weighted-reduction assert F32 destinations, and the
qwen4exp fused HC mixer/combine requires F32 streams (`src/models/qwen4exp.cpp:1162`, `hc-mix.cu:2190/2364/2953/3098`).
A rocprof trace of the Qwen4 shape shows **12,731 (F32) vs 38,123 (BF16) kernel launches**, 6,024 cast launches,
`mul_mat_vec_q_ksplit` +61 % time / 2.1x launches, and the unfused HC chain producing thousands of `k_bin_bcast`,
`rms_norm_f32`, `scale_f32` and unary launches.  `GGML_CUDA_MMB=0` on F32 costs only -6 % prefill, so MMB alone is
not the cause.  Upstream PR #33975 reports prefill gains (+7.6 to +53.5 %) with decode roughly flat (-0.4/-0.7 % on
Qwen4), so the delivery's -49 % decode is a delivery-side implementation regression, not an inherent BF16 cost.

**Campaign.**  Created `archive/work/bf16-activation-perf/` (`README.md` = findings, suspects S1-S8, STEP 0-5 plan and
decision criteria; `MEASUREMENTS.md` = timings, kernel profile buckets, exact commands and source anchors as of
`f58c12792`), indexed in `wip/CAMPAIGNS.md`.  Plan: restore native BF16 result write-back in the delivery kernels
(porting the intent of upstream #33024: MMVQ/ksplit/MoE, MMQ/MMQ-few/MMVF, mmid, moe-weighted-reduction, cuBLAS),
add direct BF16 input/output to MMB, restore BF16 support in delivery fusions/epilogues, then qwen4exp fused HC
(and decide whether to port or accept/decline).  Acceptance target: default F32 bit-identical; BF16 prefill >= F32
and decode near parity; otherwise record the measurement and decide with the maintainer to decline/withdraw BF16 or
scope it.  Documentation-only seeding: no `patches/`, no `release.json`, no block change, no TODO item; docs-only
change owes no gate run.  r679 remains the current release and default F32 is unaffected.

## 261228.006 (r679) -- release actions: `v20-96585a55b-r679` tagged/pushed, fork `rdna-boosts` refreshed; container publish owed

**Release state.**  Integration commit `1f06d0eb058be470b907a260dc00c9b3aff5694a` on `main` tagged annotated
**`v20-96585a55b-r679`** (tag object `64ec8624ab74ff4899525926a8d27b8f5e9ae8b5`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r679` -> `1f06d0eb` / `64ec8624`).  The tag sits on
the integration commit; this post-release records commit follows it on `main`.  `release.json` = `v20-96585a55b-r679`
(base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`4fbec3d1b25622abccd002c1efd741ed3096a3dc`, tip `f58c12792`, 20 official + 0300 = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `4fbec3d1b25622abccd002c1efd741ed3096a3dc` == `release.json.tree`; applied tip `f58c12792` ==
`release.json.tip`; whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; coherence Qwen3.5-4B Q8_0
`111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` PASS (**mean KLD 0.000017** / same-top-p
**99.922 %**, limits 0.005 / 98.0 %, base recorded on ROCm 10.2.0-gfx120X); force-with-lease push to
`git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`cc27ff39a -> f58c12792`, personal fork only);
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms
`f58c12792bd08462b6f0a8717a24fbf8e0b35e0d`.  `~/llama.cpp` left on branch `rdna-boosts` at `f58c12792` (tree
`4fbec3d1b25622abccd002c1efd741ed3096a3dc`).

**Release validation.**  `scripts/validate-set.sh` PASS on the recut set (strict 21/21 fresh-tarball apply, tree
`4fbec3d1b25622abccd002c1efd741ed3096a3dc`, whitespace OK, closure 17 within ratchet 32, syntax 73 within 76,
rung 0 unexplained/moved/new, hub churn 0, credit 66 handles / 259 rows / 0 debt, numeric 68 rows); whole-set
`all` build rc 0 on gfx1201; Qwen4-35B-A3B GSQ-RCO-IQ3_S `runme` server started and served both default F32 and
`--act-type bf16` arms with identical short and 4000-token greedy output, BF16 logged `act_type = bf16` for target
and MTP draft contexts with 0 declines and draft acceptance present, no abort/assert/error lines.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r679` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at old digest `0ab91becc3cf`; missing
`full-rocm-10.2-v20-96585a55b-r679`, `rocm-10.2-v20-96585a55b-r679` and module coverage of the release-tagged full
image).  The off-host `radiance` worker saw the new tag at `07:03:05` and aborted the `v20-96585a55b-r678` build it
had started at `07:00:02` as superseded by `v20-96585a55b-r679` (not counted a failure); the `v20-96585a55b-r679`
image build/push is owed and `--verify-only` must be re-run after the worker reports it pushed.

## 261228.005 (r679) -- Qwen4 `--act-type bf16` startup assertion and MTP BF16 decline fixed (`0012`); release `v20-96585a55b-r679` prepared

**Finding and fix.**  The maintainer's Qwen4-35B-A3B GSQ-RCO-IQ3_S `runme` (`--act-type bf16`) aborted during
startup in `ggml_lightning_indexer` at `GGML_ASSERT(q->type == GGML_TYPE_F32)`.  Upstream `fa786e7e9` put the
f32 `qwen4exp_compute_type` scope in `build_qsa_sel`, but block `0012` had replaced that function with
`build_qsa_top_k`, so under BF16 activations the indexer query was built in BF16 and passed to an F32-only op.
The F32 compute-type scope is restored in `build_qsa_top_k` and `build_qsa_sel_no_mem`.  With that fixed, the
contexts started but `resolve_act_type()` declined BF16 to F32 on `MUL (mtp_attn_gated-40)` because the
qwen4exp MTP graph used a raw `ggml_mul` on mixed F32/BF16 operands; it (and the no-memory attention branch)
now uses `build_mul_act`.  Both target and draft contexts then resolve `act_type = bf16`.

**Testing.**  Whole-set `all` build rc 0 on gfx1201 (build 13762, commit `51cb9d116` + patches recut); the
`runme` server started and served both the default F32 arm and the `--act-type bf16` arm on the same model
(`--spec-type draft-mtp`, Q8_0 KV, 262144 context): short greedy completion `' Paris. The capital'` and a 4000-token
prompt completion `' The quick brown fox'` matched across both arms; BF16 logged `act_type = bf16` twice (target +
MTP draft) with 0 declines, both arms logged draft acceptance, 0 abort/assert/error lines.  F32 default graph is
unchanged (`build_mul_act` leaves an F32/F32 mul as the same op; the F32 compute-type scope is a no-op when the
default is already F32).  `scripts/validate-set.sh` PASS on the recut set (strict 21/21 fresh-tarball apply, tree
`4fbec3d1b25622abccd002c1efd741ed3096a3dc`, closure 17 within ratchet 32, syntax 73 within 76, rung 0
unexplained/moved/new, hub churn 0, credit 0 debt, numeric 68 rows).

**Placement / records.**  Block `0012` only (commit message carries the r679 note); no block added, renumbered or
retired; no new env var, CLI option, `#define`, numeric register row or default change.  `patches/0012`..`0300`
and `rdna-boosts-all.patch` regenerated; `release.json` derived `v20-96585a55b-r679` (tree
`4fbec3d1b25622abccd002c1efd741ed3096a3dc`, derived tip `f58c12792`).  `patches/README.md` 261228.005,
`INVARIANTS.md` r679.

## 261228.004 (r678) -- release actions: `v20-96585a55b-r678` tagged/pushed, fork `rdna-boosts` refreshed; container publish owed

**Release state.**  Integration commit `0d6e18a290c4f188d47bce9fd9910a7496e448f7` on `main` tagged annotated
**`v20-96585a55b-r678`** (tag object `3d372cb188ecefb07f8b6699661156e431a5554e`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r678` -> `0d6e18a2` / `3d372cb1`).  The tag sits on
the integration commit; this post-release records commit follows it on `main`.  `release.json` = `v20-96585a55b-r678`
(base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48987746f25455c`, tree
`143be6d643b8bca6df0fe7140f0cb9b96f9e9de5`, tip `cc27ff39a`, 20 official + 0300 = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`143be6d643b8bca6df0fe7140f0cb9b96f9e9de5` == `release.json.tree`; applied tip `cc27ff39a` == `release.json.tip`;
force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`b72faa48b -> cc27ff39a`, personal
fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms
`cc27ff39a530011e50c699db4d8d4b0935410d45`.  `~/llama.cpp` left on branch `rdna-boosts` at `cc27ff39a` (tree
`143be6d643b8bca6df0fe7140f0cb9b96f9e9de5`).

**Cross-arch / evidence.**  Remote gfx1100 (`fingon`) and gfx1151 (`halo`) pulled `0d6e18a2`, re-applied the set via
strict 21/21 `scripts/apply-all.sh` (applied tree `143be6d643b8bca6df0fe7140f0cb9b96f9e9de5`, tip `cc27ff39a`) and
rebuilt the whole set `all` rc 0; coherence matched (gfx1100 9B `116 chars sha=0fcee4c7c9cb`; gfx1151 4B `111 chars
sha=7e6229b260f6`, 9B `116 chars sha=0fcee4c7c9cb`).  Gate evidence recorded on tree `143be6d6` for `validate-set`,
`gate-rdna-verify-step` (gate 85, PASS on gfx1201/gfx1100/gfx1151), `gate-rdna-few-waves` (gate 80, PASS on all
three), `gate-prefill-logits` (canonical 0.000000 / 100.000 % and gfx1100 Glimmer A/B vs
`GGML_CUDA_MMVQ_X2_HALF=0` -0.000000 / 100.000 %), `test-backend-ops-mul-mat` (gfx1201 4126/4126; gfx1100 4125/4126
with the pre-existing unrelated BF16 case, `TODO` #506), `coherence`, `cross-arch-coherence`,
`check-gen-docs`, `check-credit`, `check-shlib-symbols` 16/16, `check-offline-tests`, `check-rung-file-sets`,
`build-containers-check-module` (11 image arches) and `gate-optional-build` (SKIP, 0 optional artifacts).

**PR acknowledgement.**  PR #678 answered with the integration summary, the 8-column-only adaptation and the
validation results: https://github.com/stew675/llama-cpp-rdna-boosts/pull/678#issuecomment-8150873589 (reply posted
without em dashes).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r678` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at old digest `0ab91becc3cf`; missing
`full-rocm-10.2-v20-96585a55b-r678`, `rocm-10.2-v20-96585a55b-r678` and module coverage of the release-tagged full
image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run
`--verify-only` after the worker reports.

## 261228.003 (r678, contributor PR #678, register @briansp2020) -- RDNA3_0 Q4_K `x2_half` from 27M weights at 8 columns only (`0007`); release `v20-96585a55b-r678` prepared

**Submission.**  GitHub PR #678 (`@briansp2020`, `register`) packages
`wip/q4k-x2half-27m-r674`: a one-commit patch (+3/-2) lowering `mmvq_use_x2_half()`'s size floor in
`ggml/src/ggml-cuda/mmvq.cu` from `mmvq_q4k_wide_large` (`ncols*nrows >= 48M`) to `>= 27M` for 7 and 8 columns,
so Muse Glimmer 1.5 30B's 27.3M-weight attention projections (6656x4096 and 4096x6656) use the repacked-activation
`block_q8_1x2_half` kernel instead of `mmvq_q4k_wide`.  The PR was merged into `main` (`6bc88737`) for the formal
merged-PR acknowledgement, then folded into existing block `0007` (which owns `mmvq_use_x2_half`); submission moved
whole to `archive/work/pr-678-q4k-x2half-27m-r674/` with `RESOLUTION.md`.

**Assessment of the PR's claims.**  The mechanism and claims were accurate.  Independent gfx1100 (`fingon`,
ROCm 10.2) r677 stock-vs-patched sweep (us per matrix multiply, >256 MB weights cycled, repacking included;
output hashes identical on every shape): 6656x4096 (27.3M) cols 8 37.99 -> 36.21 (-4.7 %), 4096x6656 (27.3M)
35.68 -> 32.78 (-8.1 %), 6144x6144 (37.7M) 46.58 -> 41.28 (-11.4 %), 8192x5120 (41.9M) 51.75 -> 50.56 (-2.3 %);
shapes < 27M stayed on `wide`.  The PR's own table and our sweep both disclosed a 7-token loss on 8192x5120
(41.9M): stock 47.49 -> x2_half 49.57 us (+4.4 %; PR +6 %).  **Adaptation:** the lower 27M floor applies at
**8 columns only** (`src1->ne[1] == 8 && ncols*nrows >= 27000000`), while 7 columns keep the existing 48M floor,
so the measured regression cannot occur and every 8-column win remains.  End-to-end on gfx1100: Glimmer + DFlash2
`draft-dflash2 --spec-draft-n-max 7`, q8_0 KV, 3 prompts x 300 tokens x 2 runs read +1.1..1.5 % (236.3/236.1 ->
239.8/239.7, 237.0/236.9 -> 240.2/240.7, 181.2/181.3 -> 183.0/183.4 t/s; PR +1.3 %); `llama-batched-bench`
Glimmer Q4_K_XL q8_0 `-npp 16 -ntg 32 -npl 1,4,8` default vs `GGML_CUDA_MMVQ_X2_HALF=0` read B=8 TG 363.22 vs
334.06 t/s (+8.7 %) with B=1/B=4 flat.  Prefill-logit A/B on Glimmer (`--ctx 64 --chunks 4 --ub 8`, pin
`ROCBLAS_USE_HIPBLASLT=0`) read **-0.000000 / 100.000 %**; canonical gate **0.000000 / 100.000 %**.

**What landed / placement.**  Block `0007` only (`mmvq.cu` comment + one predicate line); block `0007`'s commit
message carries the r678 note; no block added, renumbered or retired; no new env var, CLI option, `#define`,
numeric register row or arithmetic change (kernel unchanged, bit-identical).  Patches `0007`..`0300` and
`rdna-boosts-all.patch` regenerated; `release.json` derived with `scripts/make-release.sh --release
v20-96585a55b-r678` (tree `143be6d643b8bca6df0fe7140f0cb9b96f9e9de5`, derived tip `cc27ff39a`).

**Validation (tree `143be6d643b8bca6df0fe7140f0cb9b96f9e9de5`, derived tip `cc27ff39a`, release
`v20-96585a55b-r678`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace
OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles /
258 rows / 0 debt, numeric 68 rows); whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151
(`halo`); gate 85 `gate-rdna-verify-step.sh` PASS on all three (gfx1100 W8 x2_half census, kill switch, op
subsets, width probe identical arm hashes, DFlash2 `n_max 15` text `9c7d38614880` identical, journal clean) and
gate 80 `gate-rdna-few-waves.sh` PASS on all three; full `test-backend-ops -o MUL_MAT` **4126/4126** on gfx1201;
gfx1100 full `MUL_MAT` reads 4125/4126 with one **pre-existing unrelated** BF16 `m=1,n=37,k=4,bs=[8,1],nr=[1,3]`
failure (`ERR = 2.109447103 > 0.000500000`), reproduced on stock r677 with only `mmvq.cu` reverted and filed as
`TODO` #506; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 `111 chars
sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars
sha=7e6229b260f6` and 9B `116 chars sha=0fcee4c7c9cb`; `check-gen-docs.sh` OK, `check-credit.sh` PASS,
`check-shlib-symbols.sh` 16/16, `check-offline-tests.sh` PASS (4 environment-exempt), `check-windows-paths.sh`,
`check-windows-portability.sh`, `check-system-headers.py`, `check-macro-brace-init.py`, `check-tree-hygiene.sh`,
`check-rung-file-sets.py --old v20-96585a55b-r677` OK, `build-containers.sh --check-module --force` (11 image
arches) and `gate-optional-build.sh` SKIP (0 optional artifacts).  Records: `patches/README.md` 261228.003,
`INVARIANTS.md` r678, `CONTRIBUTORS.md` PR #678, `scripts/numeric-defaults.tsv` `r640-mmvq-x2-half` updated,
`MANIFESTS.md` gate 85 row, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §67, `benchmarks/2026-12-28-pr678-q4k-x2half-27m.md`,
`benchmarks/README.md`, `wip/CAMPAIGNS.md`, `TODO.md` #506.

## 261228.002 (r677) -- release actions: `v20-96585a55b-r677` promoted to `main`, tagged/pushed, fork `rdna-boosts` refreshed; off-host container build in progress

**Promotion.**  Maintainer approval received (D603).  `main` fast-forwarded from `bd5600d3` to `18b57b8d`
(the final re-cut commit: base `96585a55b`, tree `83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`, derived tip `b72faa48b`).
Annotated tag **`v20-96585a55b-r677`** placed on `18b57b8d`; pushed `main` + tag to
`github.com/stew675/llama-cpp-rdna-boosts` (`bd5600d3..18b57b8d` and `[new tag] v20-96585a55b-r677`).
`release.json` = `v20-96585a55b-r677` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`,
tree `83bb8dc8...`, tip `b72faa48b`, 20 official + 0300 = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `83bb8dc8...` == `release.json.tree`; applied tip `b72faa48b` == `release.json.tip`; whole-set `all`
build rc 0; `check-shlib-symbols.sh` PASS; coherence PASS; canonical `gate-prefill-logits.sh` **0.000000 /
100.000%** PASS; force-with-lease push `6a7539b8c...b72faa48b` to
`git@github.com:stew675/llama.cpp.git` `rdna-boosts` (personal fork only).  Fork tip is the reproducible
`b72faa48b`.

**Off-host containers (in progress).**  Worker `radiance` refreshed per `CONTAINERS.md`: repo synced to
`18b57b8d`, `~/bin/rdna-container-watch.sh` and `~/bin/rdna-validate-gpu.sh` re-installed from the tag scripts;
`FORCE_TAG=v20-96585a55b-r677 ~/bin/rdna-container-watch.sh` triggered at `04:38:19` (`attempt 1/3`, source
exported at `18b57b8d`, log `~/.cache/rdna-containers/build-v20-96585a55b-r677.log`).  At record time the 11-arch
ROCm 10.2 build was still running (76 %, ~21 min elapsed) and `last-built` still read
`v20-9c6a37dab-r674`; pre-build local `scripts/build-containers.sh --verify-only` reported the expected 4
missing tags / 2 present.  **`scripts/build-containers.sh --verify-only` is owed once the worker reports the tag
pushed** (do not assume the push exit status proves the tags resolve, issue #364).

**Records / archive.**  Campaign archived whole to `archive/work/upstream-rebase-261227/` (no `wip/` stub);
`wip/CAMPAIGNS.md` closed note; `patches/README.md` reference updated.  Follow-up items filed as `TODO.md`
`#502` (final-tree cross-arch validation on `fingon`/`halo`), `#503` (final-tree release/blocker gate evidence,
gate-16 extra shapes and BF16 candidate arms), `#504` (MTP four-axis Protocol A on the final tree), `#505`
(catalogue upstream `GGML_SYCL_DNN_DETERMINISTIC` or record out-of-scope).  This post-release records commit
follows the `18b57b8d` release commit on `main`; the tag stays at `18b57b8d`.

## 261228.001 (r677) -- `upstream-rebase-261227` HOP-3/HOP-4 carried, blockers resolved, final re-cut at `96585a55b`; campaign awaiting maintainer approval

**Blocker 1 -- `gate-hc-base-copy` attributed and fixed.**  Rebuilt r674 in `~/llama.cpp` and reproduced the failure byte-for-byte (same `a6aa...` text and `dead=40/551.1 MiB`), proving it predates the re-base.  Release bisect (`r512`->`r537`->`r548`->`r567`->`r584`->`r674`) attributed the text moves to three intentional delivery changes: `r537` PR #513 Q8_1 block-sum correction (`e52f27fb3492`->`f9f7ff2685ed`), `r567` correctness audit A2 Q8_0-up fused HC mixer bit-identical to chain (`->35bf3ef78c6c`), and `r584` issue #592 restored RDNA few-row WMMA W=9..16 (`->a6aa7c878368`, holding through r674).  The census regression was `r549` PR #550: its overlap invalidation eagerly `pool_stack_kill`ed quantized activation-cache blocks mid-graph, leaving them dead-but-blocked under newer blocks (the issue #290 class; r548 passes with retained 159.1 MiB, r549 reads 641.9 MiB).  Folded a block `0006` fix: invalidation zombie-marks entries and keeps buffers on the owning stream's cache for best-fit reuse; foreign streams were already zombie-marked and never killed; all buffers are released at graph end.  `gate-hc-base-copy.sh` ANCHOR re-recorded to `a6aa7c878368` with the attribution chain in its header; full gate PASS (`mmb=4 bf16=1 dead<=1`, retained 123.1/123.1/114.1 MiB per device, cache-off `bf16=0`, `MUL_MAT_ID` 119/119).

**Blockers 2/3 -- merged GDN arms and unrun gates.**  `gate-gdn-epi.sh` PASS with the documented multi-card pin `GPU_MERGED=0,1,2`: f32/q4k/merged arms all mechanism-fire and read identical on/off text (`22bfcf93c0ab` / `460950466c59` / `1930cee16d4c`).  `gate-hc-fusions.sh` PASS (STEW675 fusedmixer local state, all hard arms `446 2913056a7b48`, up/pipe/shexp/gate-mix/post-rms censuses green); `gate-kv-residency.sh` PASS (window/stage/pool/multi-device, 2-device pool `5fe6a1bd77a4`); `gate-prefill-fairness.sh` PASS (dense 4B `-np 2`, 6.3x band, share split 15/15); `gate-prefill-duty.sh` PASS (dense 4B, 15->125 decode tokens 8.3x, stretch 2.19x).  Evidence recorded on tree `1339d5f6...` for `gate-hc-base-copy`, `gate-gdn-epi`, `gate-hc-fusions`, `gate-kv-residency`, `gate-prefill-fairness`, `gate-prefill-duty`.

**HOP-3 remaining (`a83f1919f`, `fd36a77cf`) carried.**  `rebase-261227/carry` rebuilt from `fa786e7e9` + the r676 block set.  `a83f1919f` (nvcc unroll workaround): `fattn-common.cuh` conflict resolved keeping the delivery BF16 tile-load zero block and adding the compiler-guard `(void) 0;`; all 12 workaround sites present; `preserve.py` PASS (FA 7742, LOST 0).  `fd36a77cf` (sampling top-k from logits): `common/sampling.cpp` union keeps the delivery exact top-k fast path/penalty arm/census, adds upstream `k_first`/`common_sampler_top_k_logits` (used only when the delivery fast path is eligible but did not take the sample, `fast_k > 0`), and keeps `GGML_LF_FAST_TOPK=0` as the full-vocabulary oracle.  `gate-fast-topk-penalties.sh` failed on fresh-process flakiness until `ROCBLAS_USE_HIPBLASLT=0` was pinned (T-23 / `INVARIANTS.md` §44): pin added to the gate; gate PASS (all profiles fast == full, census fast 128/full 0 vs killswitch 0/128, self-check 0 mismatches, cap fallback equal).  `test-sampling`/`test-backend-sampler`/`test-chat` PASS; canonical KLD 0.000000/100%; FA 8095/8095 x3; width probe PASS; coherence `7e6229b260f6` (1 GPU + 3-GPU tensor).

**HOP-4 (`fd36a77cf..96585a55b`, 6 SYCL/OpenCL/GDN commits) carried.**  All 6 cherry-picked cleanly (`4eb33e71b`, `4c6c272c6`, `b8f8ff2d6`, `6ef95e020`, `27f9abaa5`, `96585a55b`); `preserve.py` PASS (FA 7742, LOST 0); whole-set `all` build rc 0; coherence `7e6229b260f6`.  Final re-cut from pristine `96585a55b`: only block 0000 (`fattn-common.cuh` conflict, union with a83 workaround) and block 0014 (`common/sampling.cpp`, union with fd36) conflicted; resolved to the proven carry tree.  `validate-set.sh` caught an upstream/delivery signature-drift defect (`tests/test-backend-ops/recurrent.cpp`): upstream HOP-4's two new `test_gated_delta_net` cases map its positional args against upstream's constructor, so in the delivery signature (`K` inserted after `kda`) they passed `K=0` and the CPU op asserted `GGML_K >= 1` (`test-backend-ops-groups` aborted).  Fixed in block 0000 by making `K=1` explicit and mapping `correlated`/flags/g_min to the delivery signature; `test-backend-ops --check-groups` PASS (41 244 cases); `check-offline-tests.sh` rerun on the final tree.

**Final re-cut and release metadata.**  `rebase-261227/set` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`) re-cut to 21 default blocks (20 official + 0300, 0 optional), set tip `a02ef6e47`, tree `83bb8dc837e473ca18a4c1e861b620f4b2fc17fc` == carry tree; `release.json` derived **`v20-96585a55b-r677`**, derived tip `b72faa48b`, tree `83bb8dc837e473ca18a4c1e861b620f4b2fc17fc`.  `rebase-261227/up` = `96585a55b`.  Checks on final tree: `validate-set.sh` PASS (21/21 strict fresh tarball, closure 17 within 32, syntax 73 within 76, whitespace OK, rung 0 unexplained/moved/new, numeric 68 rows); `check-rung-file-sets.py` OK (0 unexplained/0 moved/0 new); `check-credit.sh` PASS (66 handles/258 rows/0 debt); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt); `test-backend-ops --check-groups` PASS 41 244; coherence `7e6229b260f6` (1 GPU and 3-GPU tensor); canonical KLD 0.000000/100%; `gate-fast-topk-penalties` PASS; `test-sampling`/`test-backend-sampler`/`test-chat` PASS; FA 8095/8095 x3; width probe PASS.  No release, tag, push, fork-branch refresh, container publish or `main` merge was performed; promotion awaits maintainer approval.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
