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

## 261217.028 (r552) -- release actions: tag `v20-c4b6890f8-r552`, delivery push, fork re-cut (tip `8d88df703`, tree `90df49dea`)

**What was published.**  The r552 fix commit `bc8cd555d29099a53a3ee2c4d5a8a817993bd6e5` (tree
`90df49dea1d9a77210e7ea8c5842f9049a85e36e`, `validate-set.sh` PASS) carries `release.json`
`release=v20-c4b6890f8-r552` (base `c4b6890f8`, base_tree `01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official
+ 1 temporary = 21 default, 0 optional, derived tip `8d88df703`, tree
`90df49dea1d9a77210e7ea8c5842f9049a85e36e`).  Annotated tag **`v20-c4b6890f8-r552`** was placed on `bc8cd555`
and pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`); `main` fast-forwarded
`771b4a9a..bc8cd555` and the tag ref resolves at `f132a31042ecfdb1f87821ec8d07cc0c522669f7`.  The tag-triggered
`Release patch set` (50264450866) and `Validate delivery set` (50264450668), and the `main` `Validate delivery
set` (50264447344), all completed **success**.  The personal fork's `rdna-boosts` branch was re-cut at `.base`
(`c4b6890f8`) by `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply, applied tree
`90df49dea1d9a77210e7ea8c5842f9049a85e36e` == `release.json`, deterministic tip `8d88df703`; the
force-with-lease push replaced `859a17783` and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` matches `8d88df703a57be35407190ecd7378d28faab462b`.

**Container images.**  The `radiance` container watcher picked up the tag on its next poll (`03:20:02 -06:00`,
"new release v20-c4b6890f8-r552 (last built: v20-c4b6890f8-r551); building (attempt 1/3)") and is building the
ROCm 10.2 images off-host (log `~/.cache/rdna-containers/build-v20-c4b6890f8-r552.log` on `radiance`).
`scripts/build-containers.sh --verify-only` at release-action time read **3 missing, 0 stale, 0
module-coverage, 0 unverifiable, 3/6 present**: missing `full-rocm-10.2-v20-c4b6890f8-r552`,
`rocm-10.2-v20-c4b6890f8-r552` and module coverage; the moving tags still carry digest
`sha256:c438f8dc1d92`.  The wait for the worker was stopped at the maintainer's direction; re-run
`scripts/build-containers.sh --verify-only` once the worker reports.

## 261217.027 (r552) -- TODO #476 resolved: upstream's qwen4exp direct depthwise PLE conv NOT adopted; the r441 fold stops intercepting the CONCAT node (block 0007)

**What landed.**  Block `0007` amended (`ggml/src/ggml-cuda/ple-conv.cu`): `ggml_cuda_ple_conv_try_fuse` no
longer intercepts the graph's `GGML_OP_CONCAT` node; only the tap `CONT` fusion runs.  The regular vectorized
CUDA CONCAT computes the window the fused `from_concat` kernel reads (and the state-tail CPY reads its tail
view), removing the scalar `ple_concat_tail` writer launch.  Blocks `0008`-`0300` replayed strictly; 21 default
patches, no block added/renumbered; closure 0, syntax 66.  `release.json` re-derived to
`v20-c4b6890f8-r552` (base `c4b6890f8`, base_tree `01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1
temporary = 21 default, 0 optional, derived tip `8d88df703`, tree
`90df49dea1d9a77210e7ea8c5842f9049a85e36e`).  No tag, push, fork refresh or container publish was performed
(maintainer authorization gate).

**TODO #476 measurement and decision (D303).**  Upstream `d820375bd`'s qwen4exp direct depthwise conv
(`ggml_conv_2d_dw_direct`) was A/B'd against the r441 fold on Qwen4-35B-A3B Q8_0, 3 x R9700, `-sm tensor`,
`-ngl 99`, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`, ROCm 10.2.  As carried, `conv2d-dw.cu`'s
accumulation contracts to FMA while the fold/reference uses explicit unfused RN mul/add: greedy text moves
(`-n 64` fold `fce19c208691` vs direct `d5e0e7c4056a`; `-n 1000 -ub 2048` `e7fed8579088` vs `2c8cbae773e3`),
and `gate-prefill-logits.sh` reads **0.020829 / 95.784 %** (default ubatch) and **0.019780 / 94.673 %**
(`--ub 2048`) against limits 0.005 / 98.0 %.  An unfused-RN conv2d-dw variant reads the fold's greedy hash but
its margin is within noise of the fold (and adopting it would displace the r441 fold / rework
`gate-ple-conv.sh`, D303 rule 3).  **Not adopted**; the fold stays the qwen4exp PLE path and the direct branch
stays off (`cparams.fused_conv_2d_dw` / `auto_fcdw` false), generic `CONV_2D_DW` capability carried.

**The win found on the fold itself.**  Op-level `rocprofv3 --kernel-trace` (5.2K-token prose prefill, `-ub 2048`):
old fold `ple_concat_tail` 43.30 ms + `ple_conv_kernel` 17.81 ms = **61.10 ms**; delivered fold
`concat_transposed_src1_dim0` 2.59 ms + `ple_conv_kernel` 16.63 ms = **19.23 ms**.  End-to-end
`llama-bench -b 2048 -ub 2048 -p 512,2048 -n 1000 -r 5`, two interleaved rounds: old fold
3257.7/3302.6 pp512 and 5516.3/5578.6 pp2048 -> **3300.7/3325.7 pp512 and 5658.0/5768.7 pp2048**
(+0.7-1.3 % / +2.2-3.4 %), `tg1000` flat (100.3 vs 100.2); at default `-ub 512` (+0.7-1.0 % pp).  Bit-identical:
`-n 1000 -ub 2048` prose `3106 chars sha=e7fed8579088` == unfused reference
(`GGML_CUDA_DISABLE_CONV_FUSION=1`); `gate-prefill-logits.sh --ab GGML_CUDA_DISABLE_CONV_FUSION=1` (Qwen4 Q8_0,
3-GPU `-sm tensor`, ctx 512 chunks 4, pinned) **-0.000001 / 100.000 %**.

**Validation here (tree `90df49dea1d9a77210e7ea8c5842f9049a85e36e`; gfx1201, ROCm 10.2).**  `gate-ple-conv.sh`
**PASS** on arms `0,1:tensor`, `0,1,2:tensor`, `0,1,2:layer` (3 repeats each; fused == reference
`2e6b365265dc` / `fce19c208691` / `280a88179609`; both r441 switches inert; GPU journal clean);
`validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66, credit 57 handles/162
rows/0 debt, rung 0 unexplained); whole-set `~/bin/build-llama-rocm` `all` build rc 0;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; coherence Qwen3.5-4B Q8_0 seed42 n20
`1c5d32ac537d` / n24 `7e6229b260f6` on 1 GPU and 3-GPU tensor; `gate-prefill-logits.sh` canonical **0.000017 /
99.922 %**; Qwen4 point -0.000001 / 100.000 %; `gate-optional-build.sh` **SKIP** (0 optional artifacts); GPU
faults clean.  Evidence recorded in the ledger for the tree (`validate-set`, `build`, `check-shlib-symbols`,
`check-gen-docs`, `coherence`, `gate-prefill-logits`, `gate-ple-conv`, `gpu-faults`).

Record: `TODO.md` #476 removed; `archive/work/todo-476-ple-direct-conv/README.md`;
`benchmarks/2026-12-17-ple-conv-concat-ab.md`; `archive/work/upstream-rebase-261216/DECISIONS.md` D303
amendment; `LEDGER.md` HOP-5 row; `patches/README.md` 261217.027; `INVARIANTS.md` r552.

## 261217.026 (r551) -- TODO #477 removed: upstream QSA K/V row-list selection is already slower on RDNA and the delivery sparse QSA path supersedes its motivation (no patch change, no new release)

**Why closed.**  TODO #477 was the parked D303 candidate for integrating upstream `d521ac526`'s QSA row-list
selection.  The delivery default already uses `build_qsa_top_k` with derived visibility and fused sparse
`ggml_flash_attn_qsa` consuming per-token cell indices; the upstream `sel_group`/`sel_rows` branch is unreachable
(`llm_graph_input_kpool::n_group` is never set).  Its transport form `ggml_flash_attn_ext_rows`
(`LLAMA_KV_ROWS_DISABLE=0`) was measured slower on RDNA at every shape (`INVARIANTS.md` r359 -- it forfeits the
derived kq mask and falls to the stream-k MMA kernel, losing even at 18x compaction), and the delivery sparse QSA
kernel already avoids the full `[n_kv, n_tokens]` mask scan.  Maintainer's direction (2026-12-17): close it.

No patch block or patch artifact changed; `release.json` remains `v20-c4b6890f8-r551` (no new release/tag).
Record: `archive/work/todo-477-qsa-rowlists/`; `TODO.md` #477 removed.

## 261217.025 (r551) -- TODO #443 retired: gate-arch-variants PASS on the r551 tree (arms 1-4, 6, 7), and two gate defects fixed (no patch change, no new release)

**What was done.**  Rebuilt `~/llama.cpp/build-dl` at the current tip tree `9361097f5c14fa28a1c5788d1a18365171f092aa`
(gfx1201, `GGML_BACKEND_DL=ON`) and built the foreign gfx1100 and second visible-arch gfx1036 `libggml-hip.so` from
the same tree with `GGML_BACKEND_DL=ON`.  `scripts/gate-arch-variants.sh` **PASS** with arms 1, 2, 2c, 3, 4, 6 and 7:
arm 1/2/4 read 1 device and text `787406751c1b`, arm 2c opened exactly the gfx1201 library, arm 3 read 0 devices
(non-vacuity), arm 6 exposed 4 unique selectable names over the gfx1201 + gfx1036 libraries, arm 7 served one device
as `ROCm1` with an unserved `ROCm3` placed first and decoded `787406751c1b`.  SKIP: arm 5 (mixed-arch box absent),
arms 8/10 (second rank is the integrated gfx1036, refused by the r490 guard), arm 9 (needs `--devices 2`), arm 11
(box exposes 4 devices).  Evidence recorded in the ledger for tree `9361097f`.

**Two gate defects found and fixed on the way (both in `scripts/gate-arch-variants.sh`).**  (1) Library placement
used `cp -P`, which copied a versioned backend symlink (`libggml-hip.so -> .so.1 -> .so.1.3.0`) as a dangling link
without its target, so the foreign/second library was absent from the scratch view (arm 3 read 0 devices without the
arch filter; arms 6/7 could not find the second library).  All library copies now use `cp -L`.  (2) The header's
foreign-library build one-liner omitted `-DGGML_BACKEND_DL=ON`; a non-DL library exports neither
`ggml_backend_init` nor `ggml_backend_score`, so the DL loader cannot open it and arms 2/3 are vacuous.  The header
now carries the DL flags, and the gate checks both symbols on the foreign and second libraries so a non-DL library
fails as a prerequisite instead of passing vacuously.

No patch block or patch artifact changed; `release.json` remains `v20-c4b6890f8-r551` (no new release/tag).
Record: `archive/work/todo-443-arch-variants/`; `TODO.md` #443 removed.

## 261217.023 (r551) -- TODO #480 and accepted limitation #343 closed: Q6_K requant of the local Qwen3.6 UD-Q4_K_M fires the GDN epilogue in decode and verify, gate-gdn-epi PASS (no patch change, no new release)

**What was done.**  The local `/llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` has all 60
separate `ssm_alpha.weight`/`ssm_beta.weight` tensors in F32, so it was requantized with llama.cpp's own
`llama-quantize --allow-requantize ... Q6_K 16` to
`/llm/models/Qwen3.6/35B-A3B/Q6_K/Qwen3.6-35B-A3B-UD-Q6_K-requant.gguf` (27,844 MiB, sha256
`86f19eead0d3446c7171cdf8e74f03eae13985958aa5fb3407a0dd3ce6e10c15`); all 60 tensors are Q6_K.  The
`scripts/gate-gdn-epi.sh` `MODEL_Q` default now points at this file.

**Validation (tree `9361097f5c14fa28a1c5788d1a18365171f092aa`, gfx1201 ROCm 10.2; `GPU=0,1,2 GPU_MERGED=0,1,2`).**
`gate-gdn-epi.sh` **PASS** with all three arms: f32 `gate_beta decode|verify f32` (`22bfcf93c0ab` at -ub
2/4/8/512), q4k `gdn_epi: decode q6_K rows 32 K 2048 tokens 1` / `verify q6_K ... tokens 2` (`22bfcf93c0ab` at
-ub 2/4/8/512), merged `gate_beta_merged decode|verify q8_0` (`7b80dfd7adfe` at -ub 2/4/8, `3a103f5f5502` at
-ub 512), each ON == OFF; GPU faults clean.  A remote Unsloth `Qwen3.6-35B-A3B-UD-Q6_K.gguf` header was also
checked and also keeps all 60 `ssm_alpha`/`ssm_beta` tensors F32, so it was not downloaded; Qwen4's merged
`ssm_beta_alpha` layout cannot serve the separate-weight arm.  No patch block changed; no new release/tag.

Record: `archive/work/todo-480-q6k-requant/`; `scripts/gate-gdn-epi.sh` default; `TODO.md` #480 removed, #343 closed.

## 261217.022 (r551) -- release actions: tag `v20-c4b6890f8-r551`, delivery push, fork re-cut (tip `859a17783`, tree `9361097`)

**What was published.**  The r551 fix commit `c6f8f57f` (tree `9361097f5c14fa28a1c5788d1a18365171f092aa`,
`validate-set.sh` PASS) carries `release.json` `release=v20-c4b6890f8-r551` (base `c4b6890f8`, base_tree
`01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip
`859a17783`, tree `9361097f5c14fa28a1c5788d1a18365171f092aa`).  Annotated tag **`v20-c4b6890f8-r551`** was
placed on `c6f8f57f` and pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`); `main`
fast-forwarded `9c2a865a..c6f8f57f` and the tag ref resolves at `9c902eb8`.  The `Release patch set` and
`Validate delivery set` workflows were triggered on the tag/main pushes.  The personal fork's `rdna-boosts`
branch was re-cut at `.base` (`c4b6890f8`) by `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply,
applied tree `9361097f5c14fa28a1c5788d1a18365171f092aa` == `release.json`, deterministic tip `859a17783`;
the force-with-lease push replaced `7c94ed0a1` and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` matches `859a177833a4b29a8011f6689978e30a775ae762`.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-
host; `scripts/build-containers.sh --verify-only` at release-action time read 3/6 tags present and the three
r551 tags missing (`full-rocm-10.2-v20-c4b6890f8-r551`, `rocm-10.2-v20-c4b6890f8-r551`, module coverage;
moving tags still on the previous release digest `sha256:66e1d4df13da`) -- re-run `--verify-only` once the
worker reports.

## 261217.021 (r551) -- Clef-2 validation retired TODO #478: derive the QSA kpool fields for clef-2, give the no-memory GDN zero state a head split, and mirror the clef lexical output weight, blocks `0000` + `0012`

**What was found.**  The first Clef-2 GGUF on this box (`/llm/models/Clef-2/Q4_K_M/Clef-2-Q4_K_M.gguf`)
did not load on r550: `src/models/clef2.cpp` asserted `hparams.indexer_kpool > 0` because the delivery's
cached-QSA rewrite of `qwen4exp` (r451 block `0012`) dropped upstream's derivation of the kpool layout
fields, while clef-2's no-memory graph is upstream's kpool form.  After deriving them, `-sm tensor` hit two
more meta-split asserts: the no-memory GDN zero state was `MIRRORED` while q/k/v/g/beta split on the head axis
(`handle_gated_delta_net` `src_ss[5]` assert), and `output.weight` (the clef head's lexical embedding table
read by `GET_ROWS`, not an LM head) was placed on the LM-head axis-1 split.

**What landed.**  Block `0012`: `llama_model_clef2::load_arch_hparams` derives `indexer_kpool`/`_row`/
`_by_order`/`_select_tail` from `dsv4_compress_ratios` (one shared ratio > 1 dividing `indexer_top_k`) without
changing the delivery qwen4exp cached-QSA path; the no-memory GDN zero state in `qwen4exp.cpp` and the clef
backbone's analogous state in `clef.cpp` are built from a 2-D `[n_embd_s, n_seqs]` template named
`cache_s_l%d` and reshaped 4-D, so the tensor split policy gives every device its head slice.  Block `0000`:
`output.weight` is mirrored for `LLM_ARCH_CLEF`/`LLM_ARCH_CLEF2`.  Blocks `0001`-`0011` and `0013`-`0300`
replay strictly; 21 default patches, no block added.

**Validation here (tree `9361097f5c14fa28a1c5788d1a18365171f092aa`, derived tip `859a17783`; gfx1201, ROCm
10.2).**  Clef-2 Q4_K_M `llama-server` `/v1/systemone` on 3 GPUs `-sm tensor` read one identical response
across 3 fresh processes (sha256 `630b1d9141de5f5cdfdd68fce28ed1c5bbc9f1dfe4ad84bb6e53412403b153e9`;
route=billing confidence 0.997728, urgency 2.317328, angry 0.709861, 330 input tokens), with `-sm layer`
(0.997834 / 2.316681 / 0.700412) and 2-GPU `-sm tensor` (0.997658 / 2.286537 / 0.711473) agreeing closely;
`gate-qsa-multiseq-purity.sh` PASS 21/21; `gate-qwen4exp-quant-coherence.sh` PASS (IQ4_NL `df389355f5e8`,
IQ4_XS `98c1b39a5be8`, sparse fused == chain `13406dc51399`, dense `3098a0b3693c`); `test-backend-meta-plan`
32/32; `test-llama-archs -a clef2` executes no test (all SKIP); coherence Qwen3.5-4B Q8_0 seed 42 n20
`1c5d32ac537d` / n24 `7e6229b260f6` on 3-GPU tensor; `validate-set.sh` PASS (strict 21/21 fresh tarball, tree
match, closure 0, syntax 66, credit 57 handles / 162 rows / 0 debt, rung 0 unexplained); whole-set
`~/bin/build-llama-rocm` `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; GPU journal
and arm logs clean.  Evidence recorded in the ledger for the tree.  TODO #478 retired.

Record: `patches/README.md` 261217.021; `INVARIANTS.md` r551; `archive/work/clef2-validation-r551/`.

## 261217.020 (r550) -- release actions: tag `v20-c4b6890f8-r550`, delivery push, fork re-cut (tip `8bdbfb99d`, tree `ecd2845a`)

**What was published.**  The r550 fold commit `4be659ce` (tree `ecd2845a744a5ed0cde93f2be67d641479052b5c`,
`validate-set.sh` PASS) carries `release.json` `release=v20-c4b6890f8-r550` (base `c4b6890f8`, base_tree
`01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip
`8bdbfb99d`, tree `ecd2845a744a5ed0cde93f2be67d641479052b5c`).  Annotated tag **`v20-c4b6890f8-r550`** was
placed on `4be659ce` and pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`); `main` fast-
forwarded `6bb32458..4be659ce` and the tag ref resolves at `52e47780`.  The personal fork's `rdna-boosts` branch
was re-cut at `.base` (`c4b6890f8`) by `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply, applied tree
`ecd2845a744a5ed0cde93f2be67d641479052b5c` == `release.json`, deterministic tip `8bdbfb99d`; the force-with-lease
push replaced `2d6bb505f` and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` matches.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-
host; `scripts/build-containers.sh --verify-only` read 3/6 tags present and the three r550 tags missing
(`full-rocm-10.2-v20-c4b6890f8-r550`, `rocm-10.2-v20-c4b6890f8-r550`, module coverage; moving tags still on the
previous release digest `sha256:66e1d4df13da`) -- re-run `--verify-only` once the worker reports.

## 261217.019 (r550) -- pre-existing `GGML_CUDA_GRAPH_OPT=1` segfault fixed: base-relative `is_valid()`, branch-stream fork wait and cross-stream pair-fusion guards, blocks `0000` + `0003` + `0007` + `0011` + `0016`

**What landed.**  The pre-existing gate-graph-opt-streams failure recorded in 261217.017/261217.018 is fixed in
blocks `0000`, `0003`, `0007`, `0011` and `0016` (21 default patches, no new block; those blocks amended,
the others replayed strictly).  `ggml/src/ggml-cuda/graph.cuh`: `ggml_cuda_concurrent_event::is_valid()` indexes
`write_ranges` relative to `GGML_CUDA_STREAM_BRANCH_BASE` with a range assert and uses the same base for the
self-skip test -- the r251 fix was lost at the r278 re-base, and `stream - 1` wrote out of bounds with the 5..7
branch mapping (the SIGSEGV in `std::sort` inside `is_valid()`).  `ggml/src/ggml-cuda/ggml-cuda.cu`:
`try_launch_concurrent_event()` waits on branch streams `GGML_CUDA_STREAM_BRANCH_BASE + i`, not copy streams
1..n_streams (the join event record already used the base).  `ggml/src/ggml-cuda/mmvq.cu`:
`ggml_cuda_mul_mat_row_concat_try_fuse` and `ggml_cuda_mul_mat_dual_output_try_fuse` decline while
`stream_context().concurrent_events` is non-empty, because their pair can fuse V (stream 6) and K (stream 7)
projections across concurrent branch streams and run the fused launch on only one of them.  The same guard is
carried on the other independent pair fusions that can share an input across branches: the Q8_0 and BF16
gate/beta pairs (`mmvq.cu`, `mmvf.cu`), the MMQ matmul pair (`mmq.cu`), the GDN epilogue pair
(`ggml-cuda-gdn-arms.cu`), the L2-norm view pair (`norm.cu`), and the TQ matmul pair, gate+up pair,
RMS_NORM+SCALE view pair and L2-clip K/V fold (`ggml-cuda-try-fuse.cu`).  Default path (`GGML_CUDA_GRAPH_OPT`
unset, no concurrent events) is unchanged.

**Diagnosis.**  Reproduced on r549/r548: `text_opt1` exit 139 in `is_valid()`, census still printed the 5..7
branch range.  gdb showed the write into the `write_ranges` vector from `stream - 1` with stream 5.  After the
base-relative fix the arm ran but text was nondeterministic (135/137/146/149/158 chars across fresh processes);
tracing fused nodes found the fork wait still on copy streams 1..3 and the V/K row-concat/dual-output pair
fused across streams 6 and 7 (the only cross-stream fusions in the decode graph).  With all three fixed, the
opt=1 text is deterministic and equals unset.

**Where it landed / tree.**  Tree `ecd2845a744a5ed0cde93f2be67d641479052b5c`, derived deterministic tip
`8bdbfb99d`; `release.json` re-derived to `v20-c4b6890f8-r550`; `validate-set.sh` PASS (strict 21/21 fresh
tarball, tree match, closure 0, syntax 66, credit 57 handles / 162 rows / 0 debt, rung 0 unexplained).  No tag,
push or release action was performed (maintainer authorization gate).

**Validation here (tree `ecd2845a744a5ed0cde93f2be67d641479052b5c`; gfx1201, ROCm 10.2).**
`scripts/gate-graph-opt-streams.sh` PASS with GPU fault scan: unset == opt=1 `147 chars sha=b065f37593b3`,
census `fork attn_norm-31, 3 branches -> branch streams 5..7; copy streams 1..4 are reserved (copy_stream() =
1)`; coherence Qwen3.5-4B Q8_0 seed 42 n20 `1c5d32ac537d`, n24 `7e6229b260f6` on default and `GRAPH_OPT=1`,
n32 `b065f37593b3`; whole-set `~/bin/build-llama-rocm` `all` build rc 0; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `validate-set.sh` PASS; GPU journal and gate logs clean.  Evidence recorded in the
ledger for the tree: `gate-graph-opt-streams`, `validate-set`, `check-shlib-symbols`, `check-gen-docs`, `build`,
`coherence`, `gpu-faults`.

Record: `patches/README.md` 261217.019; `INVARIANTS.md` r550; `archive/work/graph-opt-branch-streams-r550/`.

## 261217.018 (r549) -- release actions: tag `v20-c4b6890f8-r549`, delivery push, PR #550 closed as folded, fork re-cut (tip `2d6bb505f`, tree `7170cd0a`)

**What was published.**  `release.json` re-derived to `release=v20-c4b6890f8-r549` (base `c4b6890f8`, base_tree
`01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip
`2d6bb505f`, tree `7170cd0a79d3955ffe0444494b392e0e38d0dcaa`), committed `35c779b2`; `validate-set.sh` **PASS**;
annotated tag **`v20-c4b6890f8-r549`** placed on `35c779b2` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).  The tag-triggered `Release patch set` and `Validate delivery set`
workflows were triggered on that commit.  The personal fork's `rdna-boosts` branch was re-cut at `.base`
(`c4b6890f8`) by `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply, applied tree
`7170cd0a79d3955ffe0444494b392e0e38d0dcaa` == `release.json`, deterministic tip
`2d6bb505f81e38927fcaae9efed0aad32f8de364`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads the same (lease replaced `64d51e24a`).  PR #550 was answered with the assessment/fold notes and closed as
folded; the submission is archived at `archive/work/mmb-act-cache-stream-subnormal-r549/`.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-host;
`scripts/build-containers.sh --verify-only` at release-action time read 3/6 tags present and the three r549 tags
missing (`full-rocm-10.2-v20-c4b6890f8-r549`, `rocm-10.2-v20-c4b6890f8-r549`, module coverage; moving tags still on
the previous release digest, sha `07ec90db19cc`) — re-run `--verify-only` once the worker reports.

## 261217.017 (r549) -- PR #550 folded: MMB activation-cache stream keying, overlap invalidation and subnormal quantizer guard, block `0006`

**What landed.**  Contributor PR #550 (`@zhq445078388`, register in `CONTRIBUTORS.md`) is folded into block `0006`
(no new block; 21 default patches unchanged in count).  `ggml/src/ggml-cuda/mmb.cu` (+295/-124 vs r548) keys
`g_mmb_fp8_act` (the shared Q8_1-PER32 / FP8 / I8-FWHT256 activation cache) by `(ctx, ctx.curr_stream_no)`; an MMB
op writing `dst`/`glu` and a buffer/range invalidation mark overlapping entries stale across streams, with foreign
streams zombie-marked only (never `pool_stack_kill`ed from another stream) and reclaimed on their owning stream's
next acquire or at graph end/teardown.  `mmb_fp8_act_root()` walks only view/no-op wrappers, `mmb_tensor_span_bytes()`
adds a saturating dim0-stride-aware span, `g_mmb_fp8_act_nonempty` resets with the map, and
`mmb_q80_quant_act_kernel` guards `amax >= 127.0f * FLT_MIN` so `d_inv`/`d` stay finite normal and the
`float -> int8` conversion never sees `Inf`/`NaN` (bit-identical to stock MMQ above the threshold).  The fold
corrected the subnormal guard's in-code comment to state the actual defect (undefined conversion, not an
observable NaN — the old `d` was already 0); blocks `0007`-`0300` replay strictly and no block is added.

**Assessment and corrections.**  The cache hardening is sound and matches the repo's existing per-stream caches
(`q8_1_cache_get`, the BF16 producer cache), but the submission's reachability claim is overstated: `two-lane-prefill`
shares each backend's in-order stream and does not rotate `curr_stream_no`; branch streams exist only under the
opt-in `GGML_CUDA_GRAPH_OPT=1` scheduler, and its fork/join optimizer only builds concurrent events for single-token
(`ggml_nrows(node) <= 1`) graphs while these MMB activation paths require `T >= 128`.  The change is therefore
defensive hardening and moves no default-path arithmetic.  The subnormal guard is real but prevents UB, not a NaN
output (the old block scaled by `d = 0`), and stock `quantize_mmq_q8_1` has no guard, so the bit-exact parity holds
above the threshold only.  The submission's `test-backend-ops MUL_MAT` 3042/3042 (with its Windows-only outlier and
subnormal cases) is their Windows ROCm 7.2 count; this box reads 3068/3068.  Their Windows/2x R9700 arms are theirs.

**Where it landed / tree.**  Block `0006` amended in the working chain; blocks `0007`-`0300` replayed strictly; tree
`7170cd0a79d3955ffe0444494b392e0e38d0dcaa`, derived deterministic tip `2d6bb505f`; `release.json` re-derived to
`v20-c4b6890f8-r549`.

**Validation here (tree `7170cd0a79d3955ffe0444494b392e0e38d0dcaa`; gfx1201, ROCm 10.2 unless noted).**  Coherence
Qwen3.5-4B Q8_0 seed 42 n24 `7e6229b260f6` on 1/2/3 GPUs `-sm tensor`, n20 `1c5d32ac537d`; prefill logits canonical
**0.000017 / 99.922 %** and 3-GPU `-sm tensor` **0.000564 / 98.794 %** (unchanged from r548);
`gate-mmb-i8.sh --skip-kld` PASS (14 passed / 0 failed / 4 skipped; default `f89b858b7fbd`, `I8=1` census
`gemms=396 glu_pairs=63 act_cvt=253 act_hit=80`); `gate-mmb-fp8.sh --skip-kld` PASS (default `97799798a6b1`,
`FP8=1` census `gemms=1188 glu_pairs=189 act_cvt=759 act_hit=240`); `test-backend-ops -b ROCm0 -o MUL_MAT`
**3068/3068 PASS**; gfx1100 (`fingon`) and gfx1151 (`halo`) `all` builds rc 0 with 0 `mmb.cu` warnings, Qwen3.5-9B
Q8_0 seed 42 n24 `0fcee4c7c9cb` on all three arches and default == `GGML_CUDA_MMB_Q80_I8=0` on both remote arches.

**Gates on tree `7170cd0a79d3955ffe0444494b392e0e38d0dcaa`.**  `validate-set.sh` **OK** (strict 21/21 fresh
tarball, tree match, closure 0, syntax 66 == ratchet, credit clean, rung 0 unexplained); whole-set `all` build clean;
`check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 optional);
`build-containers.sh --check-module --force` covers all 11 image arches; GPU fault scan clean.

**Unrelated pre-existing observation.**  `scripts/gate-graph-opt-streams.sh` fails on the r548 baseline tree as well
as the folded tree (`GGML_CUDA_GRAPH_OPT=1` segfaults in `ggml_cuda_concurrent_event::is_valid()` via
`ggml_cuda_graph_evaluate_and_capture`); this change does not touch the stream layout or the concurrent-event
scheduler and does not fix it.  No TODO filed (needs the maintainer's decision).

Record: `patches/README.md` 261217.017; `INVARIANTS.md` r549; `CONTRIBUTORS.md` (PR #550);
`archive/work/mmb-act-cache-stream-subnormal-r549/`.

## 261217.016 (r548) -- release actions: tag `v20-c4b6890f8-r548`, delivery push, PR #546 closed as folded, fork re-cut (tip `64d51e24a`, tree `2b71fc21`)

**What was published.**  `release.json` re-derived to `release=v20-c4b6890f8-r548` (base `c4b6890f8`, base_tree `01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip `64d51e24a`, tree `2b71fc210005a35646e1ebed5e6d0e194c702c56`), committed `3924178d`; `validate-set.sh` **PASS**; annotated tag **`v20-c4b6890f8-r548`** placed on `3924178d` and pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  The tag-triggered `Release patch set` and `Validate delivery set` workflows were triggered on that commit.  The personal fork's `rdna-boosts` branch was re-cut at `.base` (`c4b6890f8`) by `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply, applied tree `2b71fc210005a35646e1ebed5e6d0e194c702c56` == `release.json`, deterministic tip `64d51e24a64faf80155050455cb15e35132b55ef`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same (lease replaced `88d3012ea`).  PR #546 was answered with the assessment/fold notes and closed as folded; the submission is archived at `archive/work/meta-subgraph-boundary-r548/`.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` at release-action time read 2/6 tags present and the four r548 tags missing (`full-rocm-10.2-c4b6890f8`, `full-rocm-10.2-v20-c4b6890f8-r548`, `rocm-10.2-v20-c4b6890f8-r548`, module coverage; moving tags still on the previous release digest) — re-run `--verify-only` once the worker reports.

## 261217.015 (r548) -- PR #546 folded: Meta tensor-parallel subgraph-boundary collectives and non-contiguous mirrored async set, block `0016` + `0300`

**What landed.**  Contributor PR #546 (`@zhq445078388`, register in `CONTRIBUTORS.md`) is folded into block `0016` (no new block; 21 default patches unchanged in count; block `0300` re-cut onto it).  `ggml/src/ggml-backend-meta.cpp`: removes the stale `#19378` host-leaf view early-continues (they skipped trailing nodes and aborted at `GGML_ASSERT(i_start == cgraph->n_nodes)` at `-sm tensor -ngl 20/24 -ncmoe 40/48`, and skipped `is_gather`), guards the host-buffer passthrough with `!ggml_backend_buffer_is_meta`, tracks per-subgraph reduction endpoints (`reduce_nodes`) instead of gating AllReduce on `i < n_subgraphs - 1` so a split ending on a `PARTIAL`/delayed-partial node AllReduces, asserts `n_nodes > 0` in `comm_allreduce`/`allreduce_fallback` and skips empty collective-only subgraphs, tracks per-tensor runtime `PARTIAL` sync state (`UNREDUCED`/`REDUCED` with an `nbtc` header snapshot on the Meta buffer context; delayed intermediates, reduce-scatter sources and pending endpoints marked `UNREDUCED`, flipped `REDUCED` only after AllReduce) so `split_plan()`/`all_gather()` accept `assume_sync = true` only for genuinely reduced tensors and abort loudly on unreduced partials/views, guards delay on `n_used == 1` and `GGML_TENSOR_FLAG_OUTPUT` (keeping mandatory `PER_DEVICE` MoE amax absorption), handles standalone/node-0/consecutive `ALL_GATHER` and `i_src < 0` via `simple_tensor`, stops `skip_unrelated`/`get_i_delayed` at `ALL_GATHER` and runs gather after a subgraph's AllReduce, and relaxes `set_tensor_async()`'s contiguity assert to `MIRRORED` after the `size == 0` guard.  `tests/test-backend-meta-plan.cpp`: six CPU-Meta collective/boundary cases plus five subprocess abort probes (32/32).  All hunks fold into block `0016` (the current Meta context/graph rung; the submission's r542 `0000`+`0012` split predates the HOP-12 re-cut), with block `0300`'s `PER_DEVICE` branch re-cut onto the new `MIRRORED` guard; blocks `0017`-`0019` replayed strictly.

**Assessment and corrections.**  The submission's root causes and fix are accurate.  Pre-fix Qwen4-35B-A3B Q4_K_M `-sm tensor -ngl 20 -ncmoe 40` aborts on the `i_start == n_nodes` assert; the folded tree exits 0, matches the full-offload reference (`-sm tensor -ngl 99 -ncmoe 40`) on greedy text, and `GGML_CUDA_ALLREDUCE=none` matches default.  Three record corrections: (1) the PR's greedy parity table says tensor partial == `-sm layer -ngl 20 -ncmoe 40`; on this r547 Linux tree the layer partial arm differs from full-offload/tensor (the same pre-existing layer-split partial defect the PR itself reports as `PPL = 248320`), so the full-offload reference is the correct oracle and the tensor partial arm matches it; (2) the PR body is the stale 1-file/14-hunk cut while the updated in-PR README carries the 2-file/+962/-73 patch (the archived submission is the updated patch, sha256 `c30d93e1...`); (3) the non-delayed `PARTIAL` -> `ALL_GATHER` boundary is covered by the added test, and the delayed case is prevented by the `next_is_gather` skip.  The PR's Windows 11 / 2x R9700 arms are theirs.

**Where it landed / tree.**  Block `0016` amended (`ggml/src/ggml-backend-meta.cpp` +258/-72 and tests +704/-1 as submitted, plus commit-message note), block `0300` re-cut, blocks `0017`-`0019` replayed strictly; tree `2b71fc210005a35646e1ebed5e6d0e194c702c56`, derived deterministic tip `64d51e24a`; `release.json` re-derived to `v20-c4b6890f8-r548`; `patches/FILE-SET-RETIREMENTS.tsv` needs no row (0 unexplained).

**Validation here (tree `2b71fc210005a35646e1ebed5e6d0e194c702c56`; gfx1201, ROCm 10.2 unless noted).**  `test-backend-meta-plan` **32/32** on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`).  Flash-Next GSQ-RCO-IQ3_S `-sm tensor -ngl 24 -ncmoe 48 -c 512 -b 512 --chunks 2` PPL **2.5063 +/- 0.22009** vs `-sm layer` **2.4778 +/- 0.21527** (pre-fix abort); Qwen4 multi-seq `llama-perplexity -sm tensor -ngl 20 -ncmoe 40 -c 256 --chunks 2` (`n_seq=8`) exits 0 (PPL 6.7442); `LLAMA_SEQPAR=1` Qwen4 full offload executes reduce-scatter 1 / token all_gather 2 through the comm backend copy engine; 3-GPU full offload Qwen4 default == `ALLREDUCE=none`; dense 4B Q8_0 reads `1c5d32ac537d` (n20) / `7e6229b260f6` (n24) across 1/2/3 devices and with `ALLREDUCE=none`; gfx1100 partial offload rc 0 (Flash-Next IQ3_XXS `-ngl 24 -ncmoe 48`), gfx1151 dense 4B tensor `1c5d32ac537d` and Qwen4 Q8_0 full-offload tensor rc 0.

**Gates on tree `2b71fc210005a35646e1ebed5e6d0e194c702c56`.**  `validate-set.sh` **OK** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet, credit 57 handles / 161 rows / 0 debt, rung 0 unexplained, Windows portability/system headers/tree hygiene clean); whole-set `all` build clean (gfx1201, and gfx1100/gfx1151 remote builds rc 0 on the same 3-file delta); `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` OK; `check-offline-tests.sh` **PASS**; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module` covers all 11 image arches; `gate-meta-slot.sh` **PASS** (plain == draft-mtp == chain `c6d8d892dce4` / `f8a0cbfa5745`, role arm diverges); `gate-meta-seg-drain.sh` **PASS** (90 drains, text `e2dde701fc04`, 4/4 loads); `gate-prefill-logits.sh` **0.000017 / 99.922 %** canonical and **0.000564 / 98.794 %** 3-GPU `-sm tensor`; `gate-qsa-multiseq-purity.sh` **PASS 21/21**; `gate-qwen4exp-quant-coherence.sh` **PASS**; `gate-mtp-hnorm.sh` **PASS** (`b5a372227fa8`); coherence 4B Q8_0 3-GPU tensor `7e6229b260f6`; `check-gpu-faults.sh` clean.

Record: `patches/README.md` 261217.015; `INVARIANTS.md` r548; `CONTRIBUTORS.md` (PR #546); `archive/work/meta-subgraph-boundary-r548/`.

## 261217.014 (r547) -- release actions: tag `v20-c4b6890f8-r547`, delivery push, PR #545 closed as folded, fork re-cut (tip `88d3012ea`, tree `08a2fa41`)

**What was published.**  `release.json` re-derived to `release=v20-c4b6890f8-r547` (base `c4b6890f8`, base_tree `01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip `88d3012ea`, tree `08a2fa41ba83d66acc7e059e69510f9cc1bad19b`), committed `cd3ec183`; `validate-set.sh` **PASS**; annotated tag **`v20-c4b6890f8-r547`** placed on `cd3ec183` and pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  The tag-triggered `Release patch set` and `Validate delivery set` workflows were triggered on that commit.  The personal fork's `rdna-boosts` branch was re-cut at `.base` (`c4b6890f8`) by `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply, applied tree `08a2fa41ba83d66acc7e059e69510f9cc1bad19b` == `release.json`, deterministic tip `88d3012eaee1885288dd1f9740d7799948ace538`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same (lease replaced `e21971323`).  PR #545 was answered with the assessment/fold notes and closed as folded; the submission is archived at `archive/work/qwen4exp-qsa-mixed-offload-r547/`.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` at release-action time read 2/6 tags present and the four r547 tags missing (`full-rocm-10.2-c4b6890f8`, `full-rocm-10.2-v20-c4b6890f8-r547`, `rocm-10.2-v20-c4b6890f8-r547`, module coverage; moving tags still on the previous release digest) — re-run `--verify-only` once the worker reports.

## 261217.013 (r547) -- PR #545 folded: mixed-device partial-offload QSA derived visibility (`qwen4exp`), block `0012`

**What landed.**  Contributor PR #545 (`@zhq445078388`, register in `CONTRIBUTORS.md`) is folded into block `0012` (no new block; 21 default patches unchanged in count).  `llm_graph_input_qsa` is shared per compress ratio while `qsa_derived_vis_supported()` is per layer; under partial GPU offload or heterogeneous `-ot` placement a CPU layer sharing a ratio with a GPU layer left `cell_vis`/`q_vis` NULL when the CPU layer built the input first (the later GPU layer's top-k dereferenced them: `0xC0000005` / SIGSEGV), or let a later CPU layer inherit the GPU layer's derived-visibility FA form or trimmed score strips.  Under opt-in `fused_kv_rows`, QSA also indexed the row-indexed `self_attn_mask.raw` by cell ID and disagreed across layer orders on `blk_bias`; `can_reuse()` skipped `qsa_vis_columns_ok()`.  The fold upgrades the shared per-ratio input in place (`derived_vis`/`vis_supported` mutable; one input per ratio keeps `set_input_qsa()`'s derived-pool watermark advance single), gates `build_attn_qsa()` and the trimmed score strips per layer, re-checks the visibility-column gate on reuse, and adds a lazily-created cell-indexed `llm_graph_input_qsa_mask` used only when `fused_kv_rows` makes the attention mask row-indexed (left unallocated when every QSA layer uses derived visibility, so the pure-GPU mask elision is unchanged).  A stale comment referencing the removed `qwen4exp_want_derived_vis()` was cleaned up; no behaviour change.

**Assessment and corrections.**  The submission's root cause and fix are accurate.  The r546 crash reproduces here on gfx1201 (local), gfx1100 (`fingon`) and gfx1151 (`halo`) at `-sm tensor -ngl 20/24`, and the folded tree passes partial offload in both layer orders, `llama-fit-params -sm tensor -c 1048576 -ctk q8_0 -ctv q8_0`, and MTP verify-band sparse QSA.  One verification caveat corrected in the record: the PR's `LLAMA_QSA_DENSE_DECODE_UNTIL=0` arms make the reserve probe build the QSA sparse arm, so no rows node is observed and `resolve_fused_ops()` declines `LLAMA_KV_ROWS_DISABLE=0`; the fold re-ran the `fused_kv_rows` full and partial server arms without that override (probe logs `Flash Attention over K/V rows enabled`) and confirmed parity with the default.  gfx1151 partial offload hits an unrelated pre-existing `ggml_backend_buft_is_cuda` assertion that also occurs on dense Qwen3.5-4B and with `GGML_QSA_DERIVED_VIS=0`; it is not this change.

**Where it landed / tree.**  Block `0012` amended (`src/models/qwen4exp.cpp`, +151/-50 vs +148/-48 as submitted); blocks `0013`-`0300` replayed strictly; tree `08a2fa41ba83d66acc7e059e69510f9cc1bad19b`, derived deterministic tip `88d3012ea`; `release.json` re-derived to `v20-c4b6890f8-r547`.

**Validation here (gfx1201, ROCm 10.2 unless noted).**  Full-offload greedy text bit-identical to r546 (`170 chars sha=5b36e7b1d16e` on Flash-Next GSQ-RCO-IQ3_S, `-sm tensor -ngl 99 -ncmoe 48`, 340-token prompt, `n 32`); derived-visibility on/off bit-identical on full offload and on partial offload (Qwen4-35B-A3B Q4_K_M long prompt `4bfd4af515d6` on `-sm layer -ngl 24 -ncmoe 24`); `llama-fit-params` exits 0; `fused_kv_rows` full/partial server arms with the rows probe enabled match default (`195763971707`); MTP verify-band sparse QSA server arm drafts/accepts 23/23; `-sm tensor -ngl 24` and `-sm layer -ngl 24 -ncmoe 48` partial arms exit 0; GPU->CPU `-ot` placement arm exits 0.  gfx1100 (`fingon`, build `all` rc 0, tree `08a2fa41` source): r546 crash reproduced, patched partial offload rc 0 with derived on/off identical (`90 chars sha=085a17a86f45`, census `qsa derived visibility` logged).  gfx1151 (`halo`, build `all` rc 0): r546 crash reproduced, patched full offload rc 0 with derived on/off identical (`44 chars sha=efb8d63a7e55`).

**Gates on tree `08a2fa41ba83d66acc7e059e69510f9cc1bad19b`.**  `validate-set.sh` **OK** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet, credit 57 handles / 160 rows / 0 debt, rung 0 unexplained, Windows portability/system headers/tree hygiene clean); whole-set `all` build clean (gfx1201); `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module` covers all 11 image arches; coherence 4B Q8_0 3-GPU tensor `7e6229b260f6`; `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `gate-qsa-multiseq-purity.sh` **PASS 21/21**; `gate-qwen4exp-quant-coherence.sh` **PASS** (IQ4_NL/IQ4_XS gather transparent, section E sparse fused == chain `13406dc51399`, dense differs); `gate-mtp-hnorm.sh` **PASS** (`b5a372227fa8`, acceptance 0.71076 vs 0.69623); `check-gpu-faults.sh` clean.

Record: `patches/README.md` 261217.013; `INVARIANTS.md` r547; `CONTRIBUTORS.md` (PR #545); `archive/work/qwen4exp-qsa-mixed-offload-r547/`.

## 261217.012 (r546) -- image web stage: copy `ui/lib/mcp/src` (issue #552)

The r546 worker build failed 8-20 s into the web stage with `UNLOADABLE_DEPENDENCY: Could not load
../../lib/mcp/src/index.ts` and `ENOENT ... /app/ui/lib/mcp/src/logo.svg`.  Upstream's `c4b6890f8`
tree added the `ui/lib/mcp` workspace package (`@ggml-org/llama-mcp`) and its own
`.devops/{cuda,rocm}.Dockerfile` copies it; `.devops/rdna-rocm.Dockerfile`'s explicit COPY list had
drifted from upstream again (same class as r400's harness/huggingface miss, WORKLOG 261201.007).
Added `COPY ui/lib/mcp/src/ /app/ui/lib/mcp/src/` and updated the comment to record the r546
instance.  Verified the `web` stage on the r546 tree (`tree 823d2080`): `podman build --target web`
built the UI and wrote `ui/apps/chat/dist` (`Created build.json (version: c4b6890f8)`).  Nothing in
`patches/`, `release.json` or the delivery tree changed; the existing `v20-c4b6890f8-r546` tag is
re-pointed to carry the Dockerfile fix (no new release tag) so the `radiance` watcher builds the
fixed tag.

---

## 261217.011 (r546) -- release actions: tag `v20-c4b6890f8-r546`, delivery push, fork re-cut (tip `e21971323`, tree `823d2080`), container check, and `upstream-rebase-261216` retired to `archive/work/`

**What was published.** `release.json` re-derived to `release=v20-c4b6890f8-r546` (base `c4b6890f8`, base_tree
`01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip
`e21971323`, tree `823d2080b8ee66c26d271090a3b601591092d192`), committed `ed745923`; `validate-set.sh` **PASS**;
`rebase-261216` fast-forward merged into `main`; annotated tag **`v20-c4b6890f8-r546`** placed on `ed745923` and
pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`). The tag-triggered `Release patch set`
and `Validate delivery set` workflows were in progress at the release-action check. The personal fork's
`rdna-boosts` branch was re-cut at `.base` (`c4b6890f8`) by `scripts/fork-refresh.sh --push --yes`: strict 21/21
apply, applied tree `823d2080b8ee66c26d271090a3b601591092d192` == `release.json`, deterministic tip
`e21971323195c4b1eeff9c385a0c23e612ac59d8`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads the same (lease replaced `5c0a68813`). Container check at release-action time: `scripts/build-containers.sh
--verify-only` read 2/6 tags present and the four r546 tags missing (`full-rocm-10.2-c4b6890f8`,
`full-rocm-10.2-v20-c4b6890f8-r546`, `rocm-10.2-v20-c4b6890f8-r546`, module coverage; moving tags still on the
previous release digest) — the `radiance` watcher polls the new tag and builds off-host; re-run `--verify-only`
once it reports.

**Campaign retired.** `wip/upstream-rebase-261216/` moved whole to
[`archive/work/upstream-rebase-261216/`](archive/work/upstream-rebase-261216/README.md) (no stub); its row left
`wip/CAMPAIGNS.md` for a Closed (r546) banner; every record/tool reference to the old `wip/` path now cites the
archive path; TODO #479 closed on the maintainer's go-ahead (the 12-file block-0000 attribution caveat is recorded
as **relocated** layer attribution, not deferred work; final tree byte-identical to carry). `TODO` #443 remains the
one open follow-up (`gate-arch-variants.sh`, `build-dl` done at tree `823d2080`, foreign gfx1100 library/gate owed).
No changes to patches or tree after the tag.

---

## 261217.009 -- `upstream-rebase-261216` follow-up TODO maintenance after HOP-12 review

Maintainer review of the HOP-12 report: D301 integration without `0301` confirmed correct (D201/D203), both
`qwen4exp.cpp` adaptations accepted where the layer re-cut places them (block `0012` segment); gate-meta-slot role-arm
update accepted; closures confirmed: **#475** (`test-backend-sched` expectation adapted to the delivery r327 split
rule, exit 0 on tree `823d2080`), **#481** (`gate-moe-promise` both arms PASS: `broken=240 repaired=240 stale=0`),
**#482** (`check-gen-docs` PASS on tree `823d2080`) removed from `TODO.md`; **#443** updated with the HOP-12 state
(`build-dl` rc 0 at tree `823d2080`, foreign gfx1100 library/gate still owed and stored as the follow-up item);
**#479** updated with the HOP-12 counts (12 wholesale block-0000 files remain from HOP-10, 77 file-set / 219 closure
rows, final tree `823d2080` byte-identical to carry, `patches/README.md` 261217.008 notes added) and kept open for
maintainer sign-off before merge/tag/push. No delivery artifacts changed.

---

## 261217.008 -- `upstream-rebase-261216` HOP-12 closed: final re-cut at `c4b6890f8` (tree `823d2080`), full ladder green, release STOPPED for sign-off

Carried `191ce2bbe..c4b6890f8` (18 commits) onto `rebase-261216/carry` plus two tip fixups (`d72fa63f6` host-side
`tiles_by_col` for `mm_id_retile_kernel`; `402c8b7be` `test-backend-sched` view split expectation adapted to the
delivery r327 rule, #475) -> carry tip `402c8b7be`, tree `823d2080`; `hop.sh` verified all 18, subjects match;
`preserve.py` PASS (7 733 FA instances, 1 188 files, 19 CLI options, 197 `#define`s, 615 env vars, 0 lost/renamed).
Resolutions: server disk cache (`571cefad8`) union with delivery slot-sched/parking/compaction/cache-ram ordering
(T-86); upstream MoE-cache engine stays separate/dormant (D302, `c4b6890f8`/`d8f2a2a26`/`864f14b86`); `b3f8560b5`
MUL_MAT_ID tile-by-col + hash quantizer unioned into delivery `mmid.cu`/`mmf.cu`/`mmq.cu`/`quantize.cu` preserving
per-expert retile/512-expert/2-dst paths; `ad745b609` Inkling depth-mix hunk ported to `ggml-cuda-try-fuse.cu`
(`fusion.cu` stays deleted); `6d44fea7e` qwen4 Dflash2 attention tap unioned into delivery `qwen4exp.cpp` (D303).
`gate-meta-slot.sh` role non-vacuity arm now also sets `LLAMA_SHARE_COMPUTE_BUFFERS=0` (HOP-11 sharing otherwise
makes the pre-fix role slot coherent). Both D201 adaptations remain in the delivered `qwen4exp.cpp` (in block
`0012`'s loader segment, same as HOP-10 — flagged for review).

**Final re-cut at `c4b6890f8`:** 21-block chain rebuilt by ownership reconstruction from the HOP-10 chain plus
`recut-chain.py` syntax repair and R2(c) deferral; set tip `738b2ce14`, tree `823d2080` == carry tree. Regenerated
`patches/`, `rdna-boosts-all.patch`, `release.json` (base `c4b6890f8`, 20 official + 1 temporary = 21 default, 0
optional, derived tip `e21971323`, tree `823d2080`, release string inherited `v20-8e821c729-r545`). `validate-set.sh`
PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66, credit 0 debt, file-set 0 unexplained: 77 decision
rows / 219 closure allow rows, stale closure rows pruned); `check-rung-file-sets.py`, `check-block-closure.py`,
`check-credit.sh`, `check-gen-docs.sh` PASS. `preserve.py` PASS.

**Final-tree validation (tree `823d2080`):** coherence **`1c5d32ac537d`**; KLD canonical **0.000017 / 99.922 %**;
host-expert KLD Qwen4-35B-A3B 3-GPU `-sm tensor -ub 2048 -ncmoe 48` `--ab MOE_EXPERT_PREFILL_IN_PLACE=0` **-0.000000 /
100.000 %**; `test-backend-ops` **FLASH_ATTN_EXT 7822/7822**, **MUL_MAT 3068/3068**, **MUL_MAT_ID 1609/1609**;
`gate-inkling-decode` PASS; server gates `gate-kv-admit`, `gate-park-idle-slots`, `gate-cache-ram`,
`gate-prefill-fairness`, `gate-prefill-duty`, `gate-server-text-reuse` (20/20), `gate-prefill-progress` PASS;
`gate-host-pool` 61/61; `gate-gather-mask` 10/10; `gate-moe-promise` PASS both arms (`seq` broken=0 stale=2304,
`fault` broken=240 repaired=240 text `c16ca3874bc2`) — TODO #481 fault arm now passes; `gate-qwen4exp-quant-coherence`
PASS; `gate-ple-conv` PASS (3 arms x3); `gate-qsa-multiseq-purity` 21/21; `gate-hc-fusions` PASS (3-GPU, hard chain
`01e567764365`); `gate-meta-slot` PASS (role arm diverges with sharing off); `gate-mtp-dev-rows` PASS
(`ef279d67a708`, 84/126); `gate-mtp-hnorm` PASS (`b5a372227fa8`, 0.71076 vs 0.69623); `gate-ckpt-reuse` PASS;
Qwen4-35B-A3B greedy `bb3b4803436c`; `gate-spec-purity` PASS (8 axes + width probe flat/boundary); `test-backend-sched`
exit 0 (#475); `check-shlib-symbols` 16/16; cross-arch 9B **`aa6691ba9089`** local + halo gfx1151 + fingon gfx1100
(builds rc0, tree `823d2080`); GPU faults clean. Evidence recorded against tree `823d2080` for all checks run there;
the earlier HOP-12 runtime gates on tree `d1b84ccf` (differs only in test-only `tests/test-backend-sched.cpp`) are
recorded in `gate-evidence.sh` with that tree id and code-identical proof.

**RELEASE STOPPED — no tag, fork push or container publish.** Owed before release: maintainer sign-off on TODO #479
re-cut attribution caveat (12 wholesale block-0000 files from HOP-10 remain; 77 file-set / 219 closure rows; final tree
byte-identical to carry) and `patches/README.md` HOP-10/11/12 amendment notes; confirm closing TODO #475/#481/#482;
D301 adaptation placement note (they live in block 0012's qwen4exp segment, same as HOP-10); #476/#477 unmeasured/parked;
#478 clef-2 text gap; #480 Q4_K ssm_alpha model absent; #443 `gate-arch-variants.sh` — build-dl/gfx1100 builds started
after the gate ladder, not yet completed at record time (check `/tmp/hop12-build-dl.log` / `.rc` and
`/tmp/hop12-build-gfx1100.log` / `.rc`).

---

## 261217.007 -- `upstream-rebase-261216` HOP-11 closed: 30 commits carried; delivery ladder green on tree `61c8eb5a8`

Carried `c873d177e..191ce2bbe` (30 commits) plus one tip fixup `2cbc677fe` onto `rebase-261216/carry`; tree
`61c8eb5a8b018c750967f2d394f8bf83e62c0b8a`. `hop.sh` verified all 30 (`-x` trailers, subjects match); `preserve.py`
**PASS** (7 733 FA instances, 1 188 files, 19 CLI options, 197 `#define`s, 615 env vars, 0 lost/renamed; 24
pre-existing unreachable tile instances). Key resolutions: `d316259b1` shared draft/target compute buffers (T-87)
union with delivery alt/lane/meta schedulers, probe/layout-valid/drop-buffers and generation pool; `f8b2ea0be`
upstream MoE-cache scratch borrow kept separate/dormant (D302); `4530d1c83` per-expert contiguous `tile_spec`
indexing ported into `mm_ids_write_tile_spec`; `96ffc6887` matcher/guards ported into `ggml-cuda-try-fuse.cu`
(kernel BF16-bias `T_dst` omitted to keep the HOP-8 F32-result convention; fixup `2cbc677fe`); `3f4c934b9` BF16
SSM_CONV/GDN templated union with chunked prefill F32-qkv-guarded and BF16 test cases adapted to delivery `K`.
`fusion.cu`/`fusion.cuh` stayed deleted; upstream hunks ported to `ggml-cuda-try-fuse.cu`.

Final-tree validation on `61c8eb5a8`: `all` build ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed42 **`1c5d32ac537d`**
(== HOP-10); `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**; `test-backend-ops` **FLASH_ATTN_EXT
7822/7822**, **MUL_MAT_ID 1597/1597**, **GATED_DELTA_NET 118/118**, **SSM_CONV 77/77**, **RMS_NORM 121/121**;
`gate-gdn-epi.sh` PASS (`GPU=0,1,2 GPU_MERGED=0,1,2 Q_ARM=0`; f32 + merged arms; Q4_K model absent as #480);
`gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance 84/126); `gate-mtp-hnorm.sh` PASS (`b5a372227fa8`, acceptance
0.71076 vs 0.69623); `gate-ckpt-reuse.sh` PASS; `gate-mixed-kv.sh --build` PASS **14/14** (`LLAMA_SRC=~/llama.cpp`;
FA 7830/7814/7814, QSA 53/53, width purity q8_0/q8_0 + q8_0/q5_1 + q8_0/q4_0, text/refusal/QSA arms, journal clean);
`check-shlib-symbols.sh` 16/16; local GPU-fault journal/logs clean. A parallel invocation of `gate-gdn-epi` and the
MTP gates was invalid (GPU contention/OOM) and was rerun sequentially on an idle box. All PASSes recorded with
`gate-evidence.sh` against tree `61c8eb5a8b018c750967f2d394f8bf83e62c0b8a`. HOP-12 (`191ce2bbe..c4b6890f8`, 18
commits, REQUIRED final re-cut) is next; no release/tag/push cut.

---

## 261217.006 -- `upstream-rebase-261216` follow-up TODO items filed (#475-#482)

Filed the open follow-ups from HOP-1..HOP-10 in `TODO.md` (maintainer-approved): `#475` `test-backend-sched`
host-weight "view" case (6/692 failures vs delivery split rule); `#476` D303 measure upstream qwen4exp direct
depthwise PLE conv (`CONV_2D_DW`) vs delivery r441 fold; `#477` D303 upstream QSA K/V row-list selection vs
delivery dense fallback; `#478` clef-2 text validation gap (no clef-2 GGUF); `#479` HOP-10 re-cut attribution
sign-off + `patches/README.md` block notes; `#480` `gate-gdn-epi.sh` Q4_K `ssm_alpha` arm (no model);
`#481` pre-existing `gate-moe-promise.sh` fault-arm failure; `#482` final re-cut `check-gen-docs.sh`.
Marked `DECISIONS.md` D304 resolved at HOP-10 and pointed `HANDOFF.md` at the new handles. No delivery patches
or release artifacts changed by this entry.

---

## 261217.005 -- `upstream-rebase-261216` HOP-10 closed: width-purity regression fixed; full ladder green on tree `71fce1bc`

**Fix (delivery-side, not the upstream crop).** Root cause of the HOP-10 blocker: the verify-band Q8_1 norm
fusions (`ggml_cuda_op_add_rms_norm_q8_1`, `ggml_cuda_op_rms_norm_q8_1`) had no graph_optimize alloc deps and no
memory-range check. The allocator's last-use rule is computed on the UNFUSED graph, so after HOP-9's crop-before-wo
commit `c34136877` (kept unchanged) changed the last-layer buffer packing, the fused ADD->RMS_NORM->MUL kernel wrote
its MUL output into a range partially overlapping an ADD operand it reads (W=8 measured: `dst = b + 138240` bytes =
6.75 rows; other layers at `-12288` / `-46080`). With one thread block per token row (no cross-block barrier), the
overlapping writes raced other rows' reads and corrupted the W=8 tail rows nondeterministically. Fixed in the
delivery blocks: block `0007` adds `norm_q8_1_ranges_ok()` (exact alias or disjoint) + the `add_rms` check + the
`ggml-backend-impl.h` include in `norm.cu`; block `0011` adds the check in `ggml_cuda_norm_q8_1_try_fuse`; block
`0016` registers graph_optimize alloc deps for both patterns (`ADD->RMS_NORM->MUL` and `RMS_NORM->MUL` feeding a
matmul; covers single-device and the meta/tensor-split `allocs_only` forward). All fusions still fire (0 runtime
declines after the deps). Carry tip folded at `2959a86ef` (tree `71fce1bc35ba287bb06d323ab3ecdffc03851a02`);
re-cut set chain amended at blocks 0007/0011/0016 -> tip `a9aafa115` (tree `71fce1bc`); `make-patches` /
`make-release` regenerated `patches/`, `rdna-boosts-all.patch`, `release.json` (base `c873d177e`, derived tip
`bf67005c3`, tree `71fce1bc`; release string inherited `v20-8e821c729-r545`).

**Checks + full ladder on tree `71fce1bc`.** `validate-set.sh` PASS (strict 21/21, tree match, closure 0, syntax
76/ratchet, credit OK, file-set 0 unexplained); `check-rung-file-sets.py` 0 unexplained (82 decision rows);
`check-block-closure.py` 0 (227 rows); `check-credit.sh` 0 debt; `preserve.py` PASS. Build `all` ok; coherence
4B Q8_0 3-GPU `-sm tensor` seed 42 **`1c5d32ac537d`** == HOP-9; KLD **0.000017 / 99.922 %**; `test-backend-ops`
**FLASH_ATTN_EXT 7817/7817**, **MUL_MAT 3067/3067**, **MUL_MAT_ID 1596/1596**, touched ops (ROPE 714,
ROPE_CPY/RMS_NORM_MUL_ROPE 508, RMS_NORM 121, DSV4_HC_PRE 26/POST 29/COMB 11/WEIGHTS 12, HC_MIX 62,
HC_COMBINE_MIX 23, GATED_DELTA_NET 112, PAD 39); `gate-tq` 18/18; `gate-qsa-multiseq-purity` 21/21;
`gate-qwen4exp-quant-coherence`, `gate-ple-conv`, `gate-norm-rows-alias`, `gate-meta-slot`, `gate-hc-fusions`
(3-GPU chain `01e567764365`) PASS; **`gate-mixed-kv.sh --build` PASS 14/14** on the current tree (`LLAMA_SRC=
~/llama.cpp`: FA 7825/7809/7809, QSA 53/53, width purity q8_0/q8_0 + q8_0/q5_1 + q8_0/q4_0 all PASS, text/refusal/
QSA arms, journal clean); **`gate-spec-purity.sh` PASS** (plain==draft q8_0+bf16 3-device, width probe q8_0+bf16
flat+boundary PASS); `check-shlib-symbols` 16/16; cross-arch Qwen3.5-9B Q8_0 **`aa6691ba9089`** on gfx1201, halo
gfx1151 and fingon gfx1100 (remote branches `hop10b-check-261216` @ `2959a86ef`, tree `71fce1bc`, builds rc 0);
local + remote GPU fault checks clean. All PASSes recorded with `gate-evidence.sh record --tree
71fce1bc35ba287bb06d323ab3ecdffc03851a02`. **HOP-10 CLOSED**; HOP-11 (`c873d177e..191ce2bbe`) is next.
Recut attribution caveat stays for maintainer sign-off before any release/tag/push: 12 wholesale block-0000 files,
82 file-set rows + 227 closure allowlist rows; final tree byte-identical to carry. No release/tag/push cut.

---

## 261217.004 -- `upstream-rebase-261216` HOP-10 ladder: green except a HOP-9 width-purity regression (tree `41e70b45c`; HOP-10 NOT closed)

**Validation run on tree `41e70b45c2685cfe053aebad8a0c614de2256281` (final re-cut tree).** `preserve.py
--before f5b4584c7 c3465177e --after c873d177e 2addad486` **PASS** (7 733 FA instances, 1 188 delivery files,
19 CLI options, 197 `#define`s, 615 env vars, 0 lost/renamed; 24 pre-existing unreachable tile instances).
`validate-set.sh` PASS again (strict 21/21 fresh tarball, tree match, closure 0, syntax 76/ratchet, credit OK,
file-set 0 unexplained); a fresh `make-release.sh --out /tmp/rel-check.json` re-derives tip **`c58f4c8c2`** (not
`05c4bd1fa` as 261217.003 wrote; release.json already records `c58f4c8c2`). Coherence 4B Q8_0 3-GPU `-sm tensor`
seed 42 **`1c5d32ac537d`** == HOP-9; `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**;
`test-backend-ops` **FLASH_ATTN_EXT 7817/7817**, **MUL_MAT 3067/3067**, **MUL_MAT_ID 1596/1596**, plus ROPE
714/714, ROPE_CPY/RMS_NORM_MUL_ROPE 508/508, RMS_NORM 121/121, DSV4_HC_PRE 26, POST 29, COMB 11, WEIGHTS 12,
HC_MIX 62, HC_COMBINE_MIX 23, GATED_DELTA_NET 112, PAD 39; `gate-tq` 18/18; `gate-qsa-multiseq-purity` 21/21;
`gate-qwen4exp-quant-coherence` PASS (sparse `13406dc51399` == chain != dense `3098a0b3693c`); `gate-ple-conv` PASS;
`gate-norm-rows-alias` PASS; `gate-meta-slot` PASS; `gate-hc-fusions` PASS (`HIP_VISIBLE_DEVICES=0,1,2`, hard
chain `01e567764365`, 5 numeric anchors, censuses ok); `check-shlib-symbols` 16/16; cross-arch Qwen3.5-9B Q8_0 text
**`aa6691ba9089`** on gfx1201, halo gfx1151 and fingon gfx1100 (fingon's GPU0 resident server was gone; the owed
gfx1100 arm is now **closed**). All those PASSes are recorded in `gate-evidence.sh` for tree `41e70b45c`; remote
builds `hop10-check-261216` on halo/fingon are at tree `41e70b45c` and their kernel journals are clean.

**BLOCKER found by `gate-mixed-kv.sh --build` (tree not closeable): width-purity regression.** The mixed-KV gate
passed its FA op matrices (`FLASH_ATTN_EXT` 7825/7825 default, 7809/7809 mixed0 and native0; `FLASH_ATTN_QSA`
53/53), text arms, refusal, QSA mixed arm and fault check, then **failed** its q8_0/q8_0 width-purity probe:
`test-logits-width-probe` on Qwen3.8-27B Q4_K_M, 3 GPUs `-sm tensor`, `FA=1 KV=q8_0 KVV=q8_0`, P=1500/512 (and
reproduced at P=256/508) reads nondeterministic `width_purity=FAIL` at **W=7 vs W=8** (rows 6/7 of W=8 vary run to
run; rows 0..5 and W=7 row 6 are stable). Single GPU, `-sm layer` and 2-GPU tensor pass (3/3 each); 4B passes; 3-GPU
tensor fails. Tree bisect: HOP-8 `6564f0f23` passes 3/3; HOP-9 `c3465177e` fails; HOP-9 structural `fa8173bb0`
passes; `d773b1f4c` passes 2/2; **`c34136877` (`models: qwen35/qwen35moe: move inp_out_ids crop before wo in
last layer`, upstream #34046, carried at HOP-9) fails 3/3** — the regression entered at HOP-9 and was not seen
because HOP-9 ran no width probe. `GGML_CUDA_DISABLE_FUSION=1`, `GGML_CUDA_FUSE_Q8_1_VERIFY=0`,
`GGML_CUDA_FUSE_ADD_RMS_Q8=0` and `GGML_CUDA_DISABLE_NORM_Q8_1=1` each pass 3/3; a wide set of other fusion/GDN/
rope/allreduce/seqpar switches does not fix it (full matrix in `work/hop-10-width-purity-finding.txt`). Lead: the
moved crop adds GET_ROWS on the last-layer attention `cur`/`gate` ahead of `sigmoid`+MUL+`wo`, and the verify-band
Q8_1 activation fusions on 3-device tensor split are implicated; exact site/root cause not yet isolated. **Do not
close HOP-10 or ship r545 line until fixed and the ladder re-run (incl. gate-mixed-kv and gate-spec-purity).**
Caveat still open for maintainer review: re-cut 12-file wholesale block-0000 attribution (82 file-set / 227 closure
allowlist rows; final tree byte-identical to carry).

---

## 261217.003 -- `upstream-rebase-261216` HOP-10 re-cut completed (tree `41e70b45c`, validate-set green; gate ladder owed)

**Recut.** Rebuilt the 21-block chain on `c873d177e` (base `c873d177e`, base_tree
`6b3ff69c61135ab6aa79e5175f8228d0a52271c2`) to tree `41e70b45c2685cfe053aebad8a0c614de2256281` == carry tree.
`rebase-261216/set` tip `da4869356`; `make-patches.sh` / `make-release.sh` regenerated `patches/`, `rdna-boosts-all.patch`
and `release.json` (release field inherited `v20-8e821c729-r545`, base now `c873d177e`; derivation tip `05c4bd1fa`,
tree `41e70b45c`). `validate-set.sh` **PASS** (strict 21/21 on fresh tarball, tree match, closure 0, syntax 76/ratchet,
credit OK, file-set 0 unexplained). `check-rung-file-sets.py` PASS with 82 transition rows in
`patches/FILE-SET-RETIREMENTS.tsv`; `check-block-closure.py` PASS with 227 accepted line-layer rows in
`patches/BLOCK-CLOSURE-ALLOW.tsv` (the default allow path now resolves relative to the script repo, fixing a CWD
latent bug in `validate-set.sh`'s call). `check-credit.sh` 0 debt.

**Finding / caveat for maintainer review.** The recut was built by ownership reconstruction from the carried
history (blame/provenance) plus a syntax-closure attribution pass; 12 files whose rung syntax could not be closed
by ownership alone were deferred wholesale to block `0000`, producing the large file-set/closure allowlist
entries above. Final tree is byte-identical to carry (every delivery line preserved; common.cuh split intact), but
the block-layer attribution of those 12 files is coarse and should be reviewed before shipping. `ggml-cuda-instrument.cuh`
remains in its natural shared block assignment.

**Still owed before HOP-10 close:** HOP-10 validation ladder on tree `41e70b45c` (preserve.py recheck, gates/op-matrix/KLD,
cross-arch 9B, gate evidence recording). `~/llama.cpp` clean on `rebase-261216/carry` @ `2addad486`; `rebase-261216/set`
= `da4869356` (tree `41e70b45c`).

---

## 261217.002 -- `upstream-rebase-261216` HOP-10 carried to `c873d177e` (35 commits, 299/348 total); re-cut in progress

**What was carried.** 35 upstream commits `f5b4584c7..c873d177e`; carry tip
`2addad486c5bde622275d16ed9cf9a12b846f486`, tree `41e70b45c2685cfe053aebad8a0c614de2256281`. `hop.sh` verified
35/35 with matching subjects. `preserve.py` PASS (7 733 FA instances, 1 188 delivery files, 19 CLI options, 197
`#define`s, 615 env var names, 0 lost/renamed; 24 pre-existing unreachable tile instances unchanged). `~/bin/build-llama-rocm`
`all` profile ok; coherence 4B Q8_0 3-GPU `-sm tensor` seed 42 **`1c5d32ac537d`** == HOP-9.

**Conflict resolutions (4 stops + structural port).**
* `e80a04cbb` (hc_pre weights inside kernel): union in `dsv4-hc.cu` preserving delivery T/wbf16/xbf16/NT/vec4
  paths; upstream affine branch added to the general kernel (vec4 stays disabled for affine); upstream
  `fusion.cu` hunk ported to `ggml_cuda_try_fuse_hc_weights` in `ggml-cuda-try-fuse.cu` (T-80); `fusion.cu` stays
  deleted.
* `7c51d8cd0` (HIP staged uploads): union in `ggml-cuda.cu`; delivery pageable bounce and slab/VMM teardown kept,
  upstream staged upload context/method added, moved `ggml_cuda_host_malloc` retains the Win32 comm flush, destructor
  cleans staged buffers before the delivery returns.
* **`ca230f755` (#280 common.cuh split — structural, T-81/D304):** took upstream's split unchanged; re-homed all
  1 679 delivery `+` lines of the old `common.cuh` into the matching new headers (`common-context.cuh` 301->1 822,
  `common-math.cuh` 162->182, `common-reduce.cuh` 356->428, `common.cuh` 278->329; `common-arch/float/launch/fastdiv`
  unchanged). Delivery's duplicate `ggml_cuda_is_view_or_noop` removed from `common-rdna-host.cuh` (upstream now
  owns it in `common-context.cuh`; `common-rdna-host.cuh` includes context to keep the 15 delivery includers).
  Added the missing new-header includes to 65 delivery/affected TUs (allreduce-hip, delivery-only CUDA TUs and
  headers, kv-pool, etc.); `fusion.cu/cuh` stay deleted.
* `10e2aca03` (RDNA2 MMVQ): delivery `MMVQ_PARAMETERS_NAVI21` kept for real RDNA2; upstream's RDNA3_5/RDNA4_M
  default-table split applied in the device selector and in `mmvq.cuh` (delivery's home for the enum/host table);
  upstream `calc_rows_per_block` RDNA2 branch added beside the NAVI21 branch.
* `1f073164f` (BF16 mat-vec warps): delivery `mul_mat_vec_f_vb` kept and upstream CUDA-only
  `mul_mat_vec_f_bf16_warp_rows` added beside it; adapted the new dispatch to delivery's HOP-8 F32-result
  convention (removed `T_dst` from the template and its `is_same_v<T_dst,float>` guard).
* `a16e31ea3` (BF16 rope / norm fusion): union in `rope.cu/.cuh`, `ggml-cuda-try-fuse.cu/.cuh`,
  `common-context.cuh`; BF16 input `T` threaded through delivery's `rms_norm_mul_rope_f32_dev`/`rms_norm_mul_rope_cuda`
  while FWHT/KV/qk_pair forms stay F32-only (compile-time guard); generic `fused_out` CPY handling added to
  `ggml_cuda_op_rope_impl` and `ggml_cuda_op_rms_norm_mul_rope_fused`; added BF16->F32 rope arms, `should_fuse_rope_cpy`,
  ROPE+CPY and RMS_NORM+MUL+ROPE+CPY matcher/dispatch arms, and `check_inputs` to
  `ggml_cuda_check_fusion_memory_ranges` (delivery immutable-leaf rule kept; CPY `src[1]` skipped).
* `b046a8d2d` (Hadamard-folded weights for Qwen4-Exp) auto-merged cleanly into `src/llama-model.cpp` (load_hparams_hadamard
  enum/kinds union; D303 qwen4exp graph untouched).
* `fusion.cu/cuh` stayed deleted (T-80); upstream MoE cache stays separate/dormant (D302).

**Re-cut status — IN PROGRESS, not closed.** `apply-all.sh -3` from `rebase-261216/up` (c873d177e) was started
and stopped at block 0000 with 16 conflicted files (list in `work/hop-10-recut-block0000-conflicts.txt`,
notably `common.cuh` split re-home and upstream-rewritten TUs); the `git am` was **cleanly aborted** (`git am
--abort`, temporary `rebase-261216/set` branch deleted), `~/llama.cpp` restored clean to
`rebase-261216/carry` @ `2addad486` (tree `41e70b45c`), build matches. `patches/` and `release.json` remain at
r545. Owed next session: finish the 21-block re-cut (block 0000 onward; assign the HOP-9-shared
`ggml-cuda-instrument.cuh` to its natural block `0001` — no new block/renumbering; ask the maintainer if any
boundary question arises), require `set` tree == `41e70b45c`, then `make-patches.sh`, `make-release.sh`,
`validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`; then the HOP-10 gate ladder (KLD, op matrix,
touched-file gates, T-3/T-74, cross-arch, faults, evidence) and close HOP-10.

## 261217.001 -- `upstream-rebase-261216` HOP-9 closed (25 commits, 264/348 total; tree `32c0e879`)

**What was carried.** 25 upstream commits `f6b187654..f5b4584c7`, carry tip
`c3465177e06d4da9710d458ac1665dd7b7e4fb22`, tree `32c0e879e093e044fcaf7c78c085b574f66648d9`. The six
checkpointed commits on `rebase-261216/hop9-wip` (clef-2, PTQ1_0, CI fixes) were resumed and the remaining 19
carried with `tools/hop.sh`. `preserve.py` PASS (7 733 FA instances, 1 188 delivery files = +1 shared
`ggml-cuda-instrument.cuh`, 19 CLI options, 197 `#define`s, 615 env vars, 0 lost/renamed; 24 pre-existing
unreachable tile instances unchanged). No re-cut (HOP-10 is the required one).

**Conflict resolutions and structural port (`6b6061a68`).** `fusion.cu/cuh` stayed deleted; upstream's
Inkling2 matcher move was not duplicated (delivery already owns them in `ggml-cuda-try-fuse.cu`, T-80).
Matrix dispatch moved to new `mm.cu`/`mm.cuh`; delivery extended `ggml_cuda_mm_fusion_args_*` re-homed into
`mm.cuh` (removed from `common.cuh`), delivery `mmq_args` (`float* dst`, `expert_bounds`, `x_gate`, `glu_op/
glu_limit`) + gate macro/externs + extended declarations re-homed to `mmq-config.cuh`/`mm.cuh`; delivery
`write_back` typedef/includes kept; `ggml_cuda_mul_mat_q_fusion_matches` exported; shared instrumentation
counters made inline in `ggml-cuda-instrument.cuh`; CMake FA_QUANTS combination defines extended to
`fattn-rdna-policy.cu`. `fattn-common.cuh` vec-KQ move to `fattn-vec-quant.cuh` carried delivery's IQ4_NL
vec-dot/dequant/cases; `flash_attn_mask_to_KV_max` and delivery's extended
`flash_attn_combine_results<D,has_had>` ported to `fattn.cu` behind `launch_fattn_combine_results`;
`fattn-qsa.cu` includes `fattn-vec-quant.cuh` and uses the launcher; `quantize.cu` includes `unary.cuh`,
`mmq_get_q8_1_ds_layout` moved to `quantize-types.cuh`, `mmvq-moe` includes updated. `clef2.cpp` adapted to
delivery `build_hc_mix`/`build_hc_combine` and folded into the carried clef-2 commit. Other stops:
`2b4e7f646` test label union (`tests/CMakeLists.txt`), `16284da37` moe-cache non-host test union
(`tests/test-llama-archs.cpp`). `dc93509ad` PTQ1_0 auto-merged as a union with TQ1_0/TQ2_0 (T-83);
`4b6414fa9` qwen35/qwen35moe crop auto-merged with delivery models (T-84). No delivery arm removed (D302/
D303); D306 records the `preserve.py` accounting.

**T-3/T-74 (left = set tip `5c0a68813`).** 115 shared files: 79 identical, 36 DIFFERS (`work/hop-9-t3.txt`);
new-only missing delivery lines reviewed (`work/hop-9-t74.txt`): `common.cuh` 88 = fusion structs to
`mm.cuh`; `ggml-cuda.cu` 1001 = dispatch block to `mm.cu` + inline instrumentation; `mmq.cuh` 44 =
`mmq_args`/gate decls/defaults to `mmq-config.cuh`/`mm.cuh` + re-expressed gate macro; `qwen4exp.cpp` 3 =
clef-2 `has_lm_head()` indentation; `fusion.cu/cuh` hunks in `ggml-cuda-try-fuse.cu`.

**Validation on tree `32c0e879` (gfx1201, ROCm 10.2).** `all` build ok; coherence 4B Q8_0 3-GPU seed 42
**`1c5d32ac537d`** == HOP-8; `gate-prefill-logits.sh` canonical **0.000017 / 99.922 %**; `test-backend-ops`
**FLASH_ATTN_EXT 7813/7813**, **MUL_MAT 3059/3059**, **MUL_MAT_ID 1596/1596**; `gate-tq.sh` **PASS 18/18**
(op oracle 61/61 + 16/16 NMSE exactly 0, text arms, censuses, neutrality); `gate-qsa-multiseq-purity.sh`
**PASS 21/21**; `gate-qwen4exp-quant-coherence.sh` **PASS** (sparse `13406dc51399` == chain != dense
`3098a0b3693c`); `gate-hc-fusions.sh` **PASS** (`HIP_VISIBLE_DEVICES=0,1,2`, hard chain `01e567764365`, 5
numeric anchors, censuses ok); `gate-ple-conv.sh` **PASS** (3 device arms x 3 repeats); `check-shlib-symbols.sh`
16/16; local Qwen3.5-9B Q8_0 `aa6691ba9089`; GPU fault journal + all logs clean. All PASSes recorded with
`gate-evidence.sh` against tree `32c0e879`. Cross-arch: halo `hop9-check-261216` (tree `32c0e879`) built OK
and read 9B Q8_0 `aa6691ba9089` (matches gfx1201; `cross-arch-9b` recorded); fingon `hop9-check-261216` was
still building (`JOBS=4`) at handoff and its GPU0 resident server keeps the gfx1100 text arm owed (not killed).
LEDGER HOP-9 row marked DONE; HANDOFF rewritten for HOP-10; WORKLOG rolled over to 2026-12-17.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
