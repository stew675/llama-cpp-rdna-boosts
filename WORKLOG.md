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

## 261216.004 (r544) -- the release actions: tag `v20-8e821c729-r544`, delivery push, PR #512 closed as folded, fork re-cut (tip `cb2f1bc26`, tree `7aa151c31237d1d3a65e489fcd8a9b259d15da31`)

**What was published.**  The annotated tag `v20-8e821c729-r544` on delivery commit `6f5a5e76166ce5234075cd70935df9987c3f840f` on delivery `main`, pushed to `origin`; the tag-triggered `Release patch set` workflow succeeded and the GitHub Release exists with its four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`), and `Validate delivery set` was triggered on the tag and on `main`.  The fork's `rdna-boosts` branch was re-cut at `.base` (`8e821c729`) by `scripts/fork-refresh.sh --push --yes`: applied tree `7aa151c31237d1d3a65e489fcd8a9b259d15da31` == `release.json`, tip `cb2f1bc26b8a248461bb9826d89884bf262ea726` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same; lease replaced `336a23deb`).  PR #512 was answered with the assessment/fold notes (the three defects and two selection leaks corrected at the fold, gate 71 and cross-arch results) and closed as folded; the submission is archived at `archive/work/server-text-reuse/`, and `beta/README.md` records the empty candidate set at r544.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` at release-action time read 3/6 tags present and the three r544 tags missing (`full-rocm-10.2-v20-8e821c729-r544`, `rocm-10.2-v20-8e821c729-r544`, module coverage; the moving tags still carried `sha256:4fb3c8ab597b`).  Re-check with `scripts/build-containers.sh --verify-only` once the worker reports.

## 261216.003 (r544) -- PR #512 folded: `server-text-reuse` -- cached-token splicing keeps a warm re-sent turn reusable when it is re-tokenized differently, block `0016`

**What landed.**  Contributor PR #512 (`@ioctlLR` / Andrew Ward, `beta/server-text-reuse/`, register in `CONTRIBUTORS.md`) is folded into block `0016` (no new block; 21 default patches unchanged in count).  `align_task_tokens()` in `tools/server/server-context.cpp` runs before `slot_sched.select()`: for the idle slot with the longest token prefix, it walks the cached tokens over the request suffix's bytes and splices cached tokens up to the last point that is also a token boundary of the request, requiring a special token on either side (CONTROL/USER_DEFINED/UNKNOWN by vocab attribute) to be the same token id at the same byte offset and skipping any suffix carrying media (`LLAMA_TOKEN_NULL`).  Default on; `LLAMA_SERVER_TEXT_REUSE=0` restores token-prefix matching; the `-lv 4` census is `text reuse: token prefix <p> -> <q> of <c> cached (prompt <n> -> <m> tokens)`.  `server_task_params` also stores the chat message delimiters (`server_task.h`) so the splice can recompute `message_spans` for checkpointing.

**Assessment and corrections.**  The feature is sound and its claim reproduces (QFN agentic turns and our probes), but the submitted `align_task_tokens` had three defects and two selection leaks, all fixed at the fold: (1) it ran for every task type and even with `cache_prompt:false`, so idle slot state could change tokenization/logits of a request that must not reuse cache -- reproduced `prompt_n` 2904 vs canonical 2902 and first-token logprob `-0.369307` vs `-0.362929`; now gated to non-stateless COMPLETION/INFILL tasks with `cache_prompt` on. (2) it called `llama_vocab_get_attr()`/`common_token_to_piece()` on a client-supplied token array before `launch_slot_with_task()`'s `validate()`; posted `[999999999, 100]` after a seeded slot aborted the server in `std::out_of_range` -- now `validate()` runs first and the request gets its normal HTTP 400. (3) it left `n_cmpl` child tasks (cloned before the splice) and `message_spans` stale and could splice from a lora-incompatible or non-selectable slot -- now children receive a clone of the spliced tokens and recomputed spans, lora-incompatible slots are skipped, and unpinned splices require the similarity path/threshold.  The `has_mtmd` early return and media/tail checks in the submission are kept.

**Where it landed / trees.**  Block `0016` amended (two files `tools/server/server-context.cpp`, `tools/server/server-task.h`); blocks `0017`-`0300` replayed strictly; tree `7aa151c31237d1d3a65e489fcd8a9b259d15da31`, derived tip `cb2f1bc26`; `release.json` re-derived to `v20-8e821c729-r544`.

**Validation here (gfx1201 / ROCm 10.2 unless noted; gfx1100 `fingon` and gfx1151 `halo` builds + gate).**  `validate-set.sh` **OK** (strict 21/21 apply/tree, 0 optional, closure 11, block syntax 76, rung reconciliation 0 unexplained / 1 new env, credit 57 handles / 157 rows / 0 debt, Windows portability / system headers / tree hygiene / macro-brace-init clean); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok; `check-offline-tests.sh` **PASS** (third run; first two hit the known random-fixture `kimi-k3-moe.gguf` replay nmse 0.000322 > 1e-4 and the 4 env-exempt tests); coherence 1 GPU `1c5d32ac537d` and 3-GPU tensor `7e6229b260f6` == r543; canonical `gate-prefill-logits.sh` **mean KLD 0.000017 / same-top-p 99.922 %**; `gate-server-text-reuse.sh` (gate 71) **PASS 20/20 with GPU fault journal clean** on 1 GPU and 3-GPU `-sm tensor`: split re-send 183 evaluated vs 3236 off, special guard 3235, `cache_prompt:false` canonical 3053 and identical logprob, invalid token HTTP 400 server alive, ordinary canonical/warm identical, `n_cmpl:2` both 200, 2-slot auto/pin0 5 vs pin1 3058, 4-slot unified clean + splice logged, mmproj text 183 vs 3236 off and real image 200; `gate-tool-text.sh` **55 passed / 0 failed** (1 skipped no-faults); `gate-park-idle-slots.sh` PASS; `gate-ckpt-reuse.sh` PASS; `gate-kv-admit.sh` PASS; `gate-cache-ram.sh --quick` PASS; `gate-prefill-fairness.sh` PASS; `gate-prefill-duty.sh` PASS; cross-arch: gfx1151 (`halo`) Qwen3.5-4B Q8_0 gate **PASS 16/16** (2 skipped no-mmproj/no-faults), gfx1100 (`fingon`) Qwen3.5-9B Q8_0 gate **PASS 16/16** (2 skipped); both remote builds clean.  The first gate run on gfx1100 used Gemma4-E4B, whose non-byte-level tokenizer cannot construct the gate's synthetic byte-preserving split (it reported the expected skip/fail, not a code defect, and the Qwen arm passed).  GPU journal clean.

Record: `patches/README.md` 261216.003 + block `0016`; `DIAGNOSTIC.md` §63; `ENVIRONMENT.md` §63; `INVARIANTS.md` r544; `CONTRIBUTORS.md` (PR #512); `archive/work/server-text-reuse/`; `benchmarks/2026-12-16-pr512-server-text-reuse.md`; `scripts/gate-server-text-reuse.sh` (gate 71); `MANIFESTS.md`; `scripts/README.md`.  Release actions (tag/push/fork refresh/PR response) are OWED at this entry.

## 261216.002 (r543) -- the release actions: tag `v20-8e821c729-r543`, delivery push, PR #510 closed as folded, fork re-cut (tip `336a23deb`, tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa`)

**What was published.**  The annotated tag `v20-8e821c729-r543` on delivery commit `c848c26c802f6202ed14a56e895814b02d9987b4` on delivery `main`, pushed to `origin`; the tag-triggered `Release patch set` workflow and `Validate delivery set` workflow were triggered on that commit.  The fork's `rdna-boosts` branch was re-cut at `.base` (`8e821c729`) by `scripts/fork-refresh.sh --push --yes`: applied tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa` == `release.json`, tip `336a23deb01a726364f220536528efe173521def` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same; lease replaced `e67e6526c`).  PR #510 was answered with the assessment/fold notes and closed as folded; the submission is archived at `archive/work/qsa-verify-fused/`, and `beta/README.md` records the empty candidate set at r543.

**Container images.**  The `radiance` container watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once the worker reports.  The previous r542 image check was still pending at release-action time.

## 261216.001 (r543) -- PR #510 folded: `qsa-verify-fused` -- the fused QSA indexer score and its derived key cache serve the single-stream verify band (`n_tps <= 8`), block `0012`

**What landed.**  Contributor PR #510 (`@ioctlLR` / Andrew Ward, `beta/qsa-verify-fused/`, register in `CONTRIBUTORS.md`) is folded into block `0012` (no new block; 21 default patches unchanged in count).  `ggml_indexer_score` gains `n_tps` (op param 15) and a nullable bias; the fused score serves `n_tps <= QSA_DECODE_BAND` (8) on one stream instead of `n_tokens == 1` only, pools/norms/ropes each block once and loops query tokens, and derived pool rows run a warp-per-row kernel (`GGML_CUDA_QSA_SCORE_WARP=0` restores the 256-thread kernel; byte-identical here).  qwen4exp's fused guard is `n_tps <= QSA_DECODE_BAND && n_stream == 1`; the derived cache advances on the band, `seq_rm` keeps pool rows that end before the edited position for single-stream unranked groupings (`pool_invalidate_from`) while other edits still drop the pool, and `llama_graph_n_input_tensors` steps over a NULL `src` (the score op leaves `src[5]` NULL on the derived-bias band).  The submission was cut on r513; all seven files applied cleanly at r542 and were folded as new block `0012` lines, with blocks `0013`-`0300` replayed strictly.

**Assessment and corrections.**  No correctness defect was found.  The README's claims are substantially accurate: KLD arms (warp-rows vs 256-thread, derived-cache on vs off) read mean 0.000000 / max 0.000060 (run floor) / same-top-p 100.000 % on Qwen4 Q4_K_M at ctx 8192 W=4 with `--kv-attendance-pool on`; arm (c) against the per-op chain read **bit-identical within the run floor** here (not the README's small non-zero 0.000015 — conservative, not a defect).  Two adjustments were made at the fold: `GGML_CUDA_QSA_SCORE_WARP` was missing from `DIAGNOSTIC.md` §8 (added, with the `ENVIRONMENT.md` §8 note), and the PR's branch was stale against `main` (r513 cut with the r420-era beta banner), so the submission is archived at `archive/work/qsa-verify-fused/` and `beta/README.md` records the promotion.  `scripts/gate-qsa-multiseq-purity.sh` now sets `LLAMA_QSA_DENSE_DECODE_UNTIL=0` for its default run and adds the `2 4 2048` / `2 1 2048` verify-band shapes so the <=8 band reaches the sparse scorer.

**Where it landed / trees.**  Block `0012` amended (all seven files: `ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cuda/indexer-score.cu`, `src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-context.cpp`); blocks `0013`-`0300` replayed strictly; tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa`, derived deterministic tip `336a23deb`; `release.json` re-derived to `v20-8e821c729-r543`.

**Validation here (gfx1201, ROCm 10.2 unless noted; record `benchmarks/2026-12-16-pr510-qsa-verify-fused.md`).**  KLD arms and baseline-vs-patch at `-ub 4/8/256`: all mean 0.000000 / max 0.000060 / 100.000 %; width purity W=1..8 `maxdiff_vs_W8=0` on 1-GPU f16/q8_0, 3-GPU `-sm tensor` q8_0 and gfx1151; multi-sequence unified S=2 W=1/4, S=4 W=2 and shared-prefix S=2 W=4: derived == mask == baseline bit-identical logits on gfx1201 and gfx1151; MTP rollback (`n_max` 3 and 7) text identical across baseline/default/chain/cache-off/`QSA_SCORE_WARP=0`; 4-slot unified MTP server clean with no cross-slot leakage; gfx1100 (`fingon`) Qwen4 IQ4_NL MTP sparse default == chain == cache-off (`060b4f489943`); gfx1100/gfx1151 builds clean.  Speed on delivery shapes: 2-GPU layer Qwen4 Q4_K_M with attendance pool at ~57K depth 83.2/84.0 -> 90.4/91.4 t/s (+8.6/+8.9 %, identical text); 3-GPU tensor Qwen4 Q8_0 forced sparse 135.6 -> 146.4 t/s (+7.9 %, identical text `070df858d7a9`), prompt flat.

**Gates on tree `eb1af7e317fc56fb5abe85a9435b3ebe999fcaaa`.**  `validate-set.sh` **OK** (strict 21/21 apply/tree match, 0 optional, rung 0 unexplained / 1 new env `GGML_CUDA_QSA_SCORE_WARP`, closure 11 == ratchet, block syntax 76 == ratchet, credit 57 handles / 156 rows / 0 debt, Windows portability/system headers/tree hygiene clean); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok; `check-offline-tests.sh` **PASS** (4 env-exempt; first run hit the known random-fixture `raon1-moe.gguf` replay nmse 0.000111 vs 1e-4 in `test-llama-context` — same class as r542's note — and the rerun passed); coherence 4B Q8_0 `1c5d32ac537d`; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `gate-qsa-multiseq-purity.sh` **PASS 21/21** (including the new verify-band shapes); `gate-qwen4exp-quant-coherence.sh` **PASS** (section E fused width-4 census, fused == chain `13406dc51399`, dense differs; IQ4_NL/IQ4_XS gather transparent); `gate-optional-build.sh` SKIP (0 artifacts); `check-gpu-faults.sh` clean.

Record: `patches/README.md` 261216.001; `DIAGNOSTIC.md` §8; `ENVIRONMENT.md` §8; `INVARIANTS.md` r543; `CONTRIBUTORS.md` (PR #510); `archive/work/qsa-verify-fused/`; `benchmarks/2026-12-16-pr510-qsa-verify-fused.md`; `scripts/gate-qsa-multiseq-purity.sh`.

## 261215.034 (r542) -- the release actions: tag `v20-8e821c729-r542`, delivery push, fork re-cut (tip `e67e6526c`, tree `a345d810baeaff9003d4f1e342f950b18703a34b`), issue #544 closed

**What was published.**  The annotated tag `v20-8e821c729-r542` on delivery commit
`8fc1763edf09070cf93f7a85c85c861f949697a1` on delivery `main`, pushed to `origin`; the tag-triggered
`Release patch set` workflow succeeded and the GitHub Release exists.  The fork's `rdna-boosts` branch
was re-cut at `.base` (`8e821c729`) by `scripts/fork-refresh.sh --push --yes`: applied tree
`a345d810baeaff9003d4f1e342f950b18703a34b` == `release.json`, tip
`e67e6526ce91f37d60e7248bcacd59372db8334c` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` reads the same; lease replaced `9b2fb0239`).  The local r541 backup commit
(`358f7cbd`, PRs #509/#510/#512 in `wip/`) was preserved on branch `backup/pr509-pr512-r540`; the
release commit was rebased onto `origin/main`'s `429db61e` so the delivery history stays linear.
Issue #544 was answered without emdashes (fix, container `LLAMA_BUILD_TESTS=OFF` note, and the new
gate) and closed as completed; the campaign note is `archive/work/issue-544/`.

**Container images.**  `scripts/build-containers.sh --verify-only` at release-action time read 3/6
tags present and the three r542 tags missing (`full-rocm-10.2-v20-8e821c729-r542`,
`rocm-10.2-v20-8e821c729-r542`, module coverage); the moving tags still carried the r541 digest
`7c346e709575`.  The `radiance` container watcher will pick up the tag; re-check with
`scripts/build-containers.sh --verify-only` once the worker reports.

## 261215.033 (r542) -- issue #544 folded: parenthesize the brace-init `assert`s in `tests/test-arg-parser.cpp` (block `0014`), and add the macro brace-initializer gate

**What landed.**  Reporter @DanoPTT's issue #544 (r540/r541, ROCm 10.2 / Clang 24, non-variadic `assert(expr)` on their host) is folded into block `0014` (no new block; 21 default patches unchanged in count).  The r540 issue-#538 fold added three `std::vector<common_speculative_type>{...}` assertions to `tests/test-arg-parser.cpp`; the two-element line 354 splits the `assert` macro argument at the comma inside `{...}`, because the preprocessor counts parentheses only.  All three (lines 340, 347, 354) now use `std::vector<common_speculative_type>({...})`, so none relies on the single-element element count; the block's message gains an r542 paragraph.  Test-only, 3 lines changed; tree moves by that test hunk.

**Repro and why the old gates missed it.**  This box's glibc defines `assert(...)` variadically, so Clang 24 compiled the r541 TU here and `check-offline-tests.sh` passed; a fixture with the non-variadic `#define assert(expr)` reproduces the exact "too many arguments provided to function-like macro invocation" error.  The off-host containers build with `-DLLAMA_BUILD_TESTS=OFF`, so they were not compiling the test targets.

**New gate.**  `scripts/check-macro-brace-init.py` (check 12 in `scripts/validate-set.sh`) scans the delivery's added files whole and inserted lines on edited files (same scope as `check-windows-portability.sh`), strips comments/literals/preprocessor lines, and fails on an `assert`/`assert_perror` or ALL-CAPS macro argument whose top-level brace list contains a comma.  It has a `--self-test` (two pre-fix fixture shapes reported; fixed/nested/single-element clean); the r541 worktree reports exactly `tests/test-arg-parser.cpp:354`, the r542 tree is clean.

**Gates.**  `scripts/validate-set.sh` OK (strict 21/21, closure 11, syntax 76, rung reconciliation 0 unexplained, credit 0 debt, Windows portability/system-headers/tree-hygiene/macro-brace-init clean); whole-set `all` build clean (includes `test-arg-parser` link); built `test-arg-parser` PASS; `check-offline-tests.sh` PASS (4 env-exempt); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6378); `check-system-headers.py` clean; coherence 4B Q8_0 `-c 4096 -n 24` `7e6229b260f6`; canonical `gate-prefill-logits.sh` **mean KLD 0.000017 / same-top-p 99.922 %**; `check-gpu-faults.sh` clean.  **Upstream test fixture observation (not a delivery regression):** the first two `check-offline-tests.sh` runs failed `test-llama-context` on `kimi-k3-moe.gguf`'s `replay` case (nmse 0.000294 and 0.000118 against its 1e-4 bound), because `test-generate-models` seeds `test-llama-archs` from `std::random_device` (no `-s` in `tests/CMakeLists.txt`), so each run gets different dummy weights; the same test passes on a fixed seed 1 and on the third run, and the runtime source is byte-identical to r541.  Cross-arch `halo`/`fingon` not run: this is a test-only 3-line parenthesization plus a static gate, not a runtime/kernel change.

Record: `patches/README.md` 261215.033 + block `0014`; `INVARIANTS.md` r542; `CONTRIBUTORS.md` (issue #544); `scripts/check-macro-brace-init.py`; `scripts/validate-set.sh` check 12; `scripts/README.md`; `archive/work/issue-544/`.

## 261215.032 -- r540 container images backfilled: the two r540 release tags published, moving/fork-point tags left on r541; issue #542 closed

**What happened.**  After the router replacement the path to GitHub's registry edge still showed loss on
push sockets (140.82.112.34 pinged 0 %, but some ghcr.io answers were 140.82.113/114.x with 5-33 % ICMP loss
and 5-10 % TCP retransmits; a Cloudflare upload still ran at ~32 MB/s).  With cubic, `podman push` of the
r540 image crawled at ~0.5-1.7 MB/s with the socket temp-file positions barely moving, so it would not finish
inside a 900 s attempt.  Loading `tcp_bbr` and temporarily setting
`net.ipv4.tcp_congestion_control=bbr` lifted the same push to ~26 MB/s and it completed in ~4 minutes
(cubic restored afterwards).  Built the r540 tree in a temporary worktree with the hardened
`scripts/build-containers.sh` and pushed **only** the two r540-specific release tags (never the moving or
fork-point tags): both resolve to `sha256:197768a16ba7f43c1023ba7a71639cb8c60ba104a2b73e1740973982e74feff9`
while `latest`, `rocm-10.2`, `full-rocm-10.2` and `full-rocm-10.2-8e821c729` were left on the current r541
image `sha256:7c346e7095756ce643e51a5120c7be3029ffd1ae3e68e13ef3572fe55730b942`.  Issue #542 was commented
with the digests and closed as completed; the temporary worktree, local r540 image and r540 failure/notify/
issue state were removed and `last-built` stays `v20-8e821c729-r541`.

## 261215.031 -- two deleted-account open PRs recovered from dangling commits and archived: PR #525 (server prompt-cache L2 disk persistence) and PR #517 (RDNA4 zero-LDS F16 WMMA dense GEMM)

**What happened.**  The contributor account `zhq445078388` disappeared from GitHub on 2026-12-16 ~03:58Z, deleting every PR they had opened in this repo (including PR #541/#543, which were already folded into r541).  Two open PRs had not been processed: PR #525 (`wip/prompt-cache-l2-r526`, server `--cache-disk-path` / `-cdisk` L2 NVMe/disk prompt-cache persistence on the r540 baseline) and PR #517 (`wip/rdna4-f16-zero-lds-dense-r513`, RDNA4 zero-weight-LDS direct-register F16 WMMA dense GEMM + fused SwiGLU on r525).  Both PR pages are 404, but their head commits were still readable in this repo's object API (`e9d81b6f18e70c667501d1f4d22791680e14834e` and `e26030103c8fe4556bca22f03e9db006b6ccf4e1`).

**Recovery.**  PR #525's README, 168 292-byte patch (sha256 `70fb68e7a5471115fc966e0f4b03ebe72fece3f9b2fc9e8e09bfe38f4ab5c226`, matching its own claim) and `gate-cache-disk.sh` are archived under `archive/work/prompt-cache-l2-r526/`; PR #517's README and 66 968-byte patch (sha256 `85cd11f695c2ed29b2f6393fc29fe46e30eb611071ef6cff7dd789c5c4302`) under `archive/work/rdna4-f16-zero-lds-dense-r513/`.  Neither is part of the delivery.  **Maintainer status note:** both PRs had already been reviewed before the account disappeared and changes had been requested, so neither is a ready-to-apply candidate; the archive is reference-only, and any future adoption would use the core ideas and reconstruct a corrected fix rather than applying these submissions.

Record: `archive/work/prompt-cache-l2-r526/`, `archive/work/rdna4-f16-zero-lds-dense-r513/`.

## 261215.030 (r541) -- the release actions: tag `v20-8e821c729-r541`, delivery push, fork re-cut (tip `9b2fb0239`, tree `e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac`), PR #541 and PR #543 closed as folded

**What was published.**  The annotated tag `v20-8e821c729-r541` on delivery commit `cf06cac85b5ba1893de49f1d27321a8afe2c0bbb` on delivery `main`, pushed to `origin`; the GitHub release workflow creates the release assets from the tag.  The fork's `rdna-boosts` branch was re-cut at `.base` (`8e821c729`) by `scripts/fork-refresh.sh --push --yes`: applied tree `e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac` == `release.json`, tip `9b2fb023921493aa8d0ad1fd322d3bfb93b13c7a` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same; lease replaced `18cce9c3a`).  PR #541 and PR #543 were answered with their assessment/fold notes and closed as folded.

**Container images.**  The `radiance` container watcher will pick up the tag; `scripts/build-containers.sh --verify-only` is owed once the worker reports (the earlier r535-r540 image backlog may still be draining).  Cross-arch validation on `halo` (gfx1151) and `fingon` (gfx1100, unreachable during the window) remains owed as a follow-up.

## 261215.029 (r541) -- PR #541 and PR #543 folded: Win32 `compute_split` compile fix (block `0012`) and Win32 WDDM non-P2P staged peer copies with staged-copy hardening (block `0016`)

**What landed.**  Contributor PRs #541 and #543 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) are folded into existing layer blocks (no new block; 21 default patches unchanged in count).  PR #541 is the one-line Win32 compile fix in block `0012`: block 0019's `compute_split` extraction removed the local `splits` array the block-0012 `#ifdef _WIN32` CPU-handoff pause guard referenced; it now reads `sched->splits[split_id + 1].backend_id`, valid in both forms.  PR #543 adds `ggml_cuda_win32_peer_copy_needs_staging()` (caches `hipDeviceCanAccessPeer`; `GGML_CUDA_WIN32_STAGED_PEER=0` A/B; compiles false on Linux/CUDA/MUSA) and routes the three cross-device copy sites through `ggml_cuda_peer_copy_staged()` on Windows WDDM HIP where non-P2P `hipMemcpyPeerAsync` ignores prior `src_stream` work; the staged helper is hardened platform-independently (32 MiB bounce cap/chunking, 16-slot `(d2h, done)` event ring with chain-tail drain on wrap/realloc, `ggml_cuda_lock` capture barrier, `cudaHostAlloc(..., cudaHostAllocPortable)` on HIP, and the staged async path skips the redundant cross-device `copy_event` record/wait).  All 31 PR #543 hunks fold into block `0016` (the PR body names block `0001`, but the current lines are 0016's peer-copy rung); closure stays 11, block syntax 76.

**Assessment and corrections.**  Both patches apply with `git am --whitespace=error` at `v20-8e821c729-r540`, reproducing their claimed trees (`1457bdea...` and `b780cecb...`).  PR #541 is strictly inside `#ifdef _WIN32`; the full-TU Linux preprocessed token stream is byte-identical before/after (1 887 592 bytes, sha256 `cd222fa8...`).  PR #543: the Linux record is platform-independent staged-copy execution (3-GPU 35B-A3B Q4_K_M slab arm, `-sm layer -ncmoe 48`, `staging it through host memory` for `0->1` and `1->2`, clean completion) plus neutrality; `gate-moe-promise.sh`'s `fault` arm hit the pre-existing intermittent HIP capture abort (`TODO` #386 class) and reproduces with PR #543's staged body and async impl reverted to r540, so it is not a regression from the PR.  Contributor Windows arms (Windows 11, 2x R9700, ROCm 10.0) remain theirs.  Corrected: PR #543's body says block `0001`; folded into block `0016` (line ownership), and `DIAGNOSTIC.md` §6 gains `GGML_CUDA_WIN32_STAGED_PEER`.

**Where it landed / trees.**  Block `0012` amended (PR #541 line + note), block `0016` amended (PR #543 31 hunks + note); blocks `0013`-`0300` replayed strictly; folded tip tree equals r540 tree + both submissions (`e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac`), derived tip `9b2fb0239`; `release.json` re-derived to `v20-8e821c729-r541`.

**Gates on tree `e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac` (gfx1201, ROCm 10.2 unless noted).**  `validate-set.sh` **OK** (strict apply/tree, 21/21, closure 11, block syntax 76, rung reconciliation 0 unexplained / 0 new, credit 0 debt, Windows portability, system-header closure, tree hygiene); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok; coherence 4B `1c5d32ac537d` (1 GPU), `7e6229b260f6` (3-GPU tensor), 2-GPU layer `1c5d32ac537d`, host-pool `e8e834bc572a`; canonical `gate-prefill-logits.sh` **mean KLD 0.000017 / same-top-p 99.922 %**; `gate-host-pool.sh` **61/61**; `gate-state-pipe.sh` **PASS**; `gate-park-idle-slots.sh` **PASS**; 3-GPU 35B-A3B slab arm clean with staged peer copies; `build-containers.sh --check-module --force` covers all 11 image arches (`gfx1030`..`gfx1201`); `check-gpu-faults.sh` clean.  `gate-moe-promise.sh`: `seq` PASS, `fault` arm pre-existing capture flake as above (reproduced with PR #543 reverted to r540 code).  Cross-arch `fingon` was unreachable (no route) and `halo` was not run before this checkpoint.  Release actions (tag/push/fork-refresh) are OWED.

Record: `patches/README.md` (261215.029 amendment + blocks `0012`/`0016`), `DIAGNOSTIC.md` §6,
`INVARIANTS.md` r541, `CONTRIBUTORS.md` (PR #541, PR #543), `archive/work/win32-sched-split-fix-r540/`,
`archive/work/win32-peer-copy-order-r540/`.

## 261215.028 (r540-wip) -- container worker hardened: bounded/retried pushes, build timeout, superseded/deleted failure issues not re-filed; stuck r540 pushes terminated

**What happened.**  The day's container failures (issue #542) are a push problem, not a build problem: only
r534 published (09:08, digest `7d2202e7204b`); r535/r536/r540 pushes stalled for 28 min - 3 h and failed with
`use of closed network connection`, r538's push was lost to the 19:15 reboot, r539's push was SIGKILLed after
10m22, and r537/r538 were skipped when newer tags superseded them.  The cause is a degraded path from
`radiance` to GitHub's registry edge (140.82.113/114.x): the push sockets showed 24-26 % TCP retransmits with
`cwnd:2`, 37-50 % ICMP loss vs 0 % to the gateway and 1.1.1.1, and `mtr` loss from the transit hops; GitHub
codeload still read 5.3 MB/s.  All six r535-r540 tags remain unpublished (`--verify-only` reads 3/6 present,
the moving tags still r534).

**What changed.**  `scripts/build-containers.sh`: every `push` runs under `CONTAINER_PUSH_TIMEOUT` (default
900 s) with `CONTAINER_PUSH_ATTEMPTS` (default 2) and `CONTAINER_PUSH_RETRY_DELAY` (default 30 s), and
podman's internal retry is pinned to `--retry 1` so the loop owns the timeout and logs a clear
timeout/failure line.  `scripts/container-watch.sh`: the whole tag run is bounded by `BUILD_TIMEOUT`
(default 14400 s); `latest_release_tag()` handles a tagless repo without `pipefail` exiting silently; a
failure superseded by a newer release tag (re-fetched first) is logged without filing an issue; and the
issue number is stored in `issue-<tag>` so a deleted issue is not re-filed on the next failure.  The stalled
r540 attempt-2 `podman push` was terminated at 20:57; cron then started attempt 3 at 21:00, which was
terminated 7 s into the build, so the watcher logged attempt 3/3 (and commented on issue #542) and r540
will park on the next tick until the publish is retried by hand.

**State.**  `bash -n` clean on both scripts; `--help`/`--list-tags` and the bad-env validation checked; the
retry/timeout loop exercised against a slow fake engine.  Refreshed the worker checkout to `main` and
installed the updated watcher to `~/bin/rdna-container-watch.sh`.  **r540 images remain OWED:** the r540
tag's own copy of the scripts predates this hardening, so retry from `main` once the path to GHCR recovers
(`scripts/build-containers.sh --push --prune --force`, then `--verify-only`, then update `last-built` and
the issue state).

## 261215.027 (r540) -- the release actions: tag `v20-8e821c729-r540`, delivery push, fork re-cut (tip `18cce9c3a`, tree `6935cc46f6d60f42d039581075101a354f4891d9`), issue #538 closed

**What was published.**  The annotated tag `v20-8e821c729-r540` on delivery commit
`6ff5673b6fe30988d02475c75929f09a12ab2d8d` on delivery `main`, pushed to `origin`; the GitHub Release was created
by the tag workflow with its four assets.  The fork's `rdna-boosts` branch was re-cut at `.base` (`8e821c729`) by
`scripts/fork-refresh.sh --push --yes`: applied tree `6935cc46f6d60f42d039581075101a354f4891d9` == `release.json`,
tip `18cce9c3a1941bdf65a1810117749570f031d1aa` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` reads the same; lease replaced `2842736e9`).  Issue #538 was answered without emdashes and closed
as completed; the campaign notes moved to `archive/work/issue-538/` and `wip/CAMPAIGNS.md` records the closure
(no stub).

**Container images.**  The `radiance` container watcher is serial: at release-action time it was still on the
prior r539 build (started 19:20), so `scripts/build-containers.sh --verify-only` on r540 read 3/6 tags present and
the three r540 tags missing; the r540 image build/verify is owed once the worker reports (the watcher polls the
next tag after the running build).  Re-check with `scripts/build-containers.sh --verify-only`.

## 261215.026 (r540) -- issue #538 folded: solo KV compaction, hybrid/GDN mixed-batch ubatch isolation, and `--spec-type none` reset (blocks `0012` + `0014` + `0016` + `0017`)

**What landed.**  Reporter @DanoPTT's issue #538 (r524/r535, `-np 2 --kv-unified`, `draft-mtp n3`, Qwen3.8-27B) is
folded into existing layer blocks (no new block; 21 default patches unchanged in count).  (1) Unified-KV solo
compaction: `llama_memory_seq_compact()` in `llama-kv-park.cpp` plus `llama-ext.h`/`llama-memory.cpp`/
`llama-kv-cache.h`/`llama-memory-hybrid-idx.{h,cpp}`/`common/common.{h,cpp}` (block `0012`) moves an unparked
sequence's cells into `[0,n)` in position order (monotonic block moves, scratch-cell fallback) preserving every
`(position, value)` pair; `compact_solo_slot()` in `server-context.cpp` (block `0016`) calls it after idle-slot
parking and the non-lazy save-and-clear when exactly one slot is processing.  (2) Hybrid/GDN mixed-batch purity:
`llama_batch_allocr::split_equal(..., isolate_above)` (block `0012`) emits one sequence set at a time in full
`n_ubatch` chunks when any set has >16 tokens left (short decode/verify sets still mix, preserving multi-slot decode
batching), and the server (`model_recurrent`, block `0016`) rounds a continuing prompt's chunk to whole ubatches
(at least one, floor when larger, bounded by batch room), so a prompt's ubatch sequence no longer moves with a
co-batched MTP verify row's length.  (3) `--spec-type none` now replaces the accumulated type list and a later
non-none list drops the `none` placeholder and combines (`common/arg.cpp`, block `0017`; parser test block `0014`).
(4) Reporter's 3.69 t/s collapse is their launcher's `LLAMA_SERVER_PREFILL_FAIR=0`,
`LLAMA_SERVER_PREFILL_DUTY=0`, `LLAMA_ARG_INTERACTIVE_BATCH_SIZE=0` disabling default-on bounds: reproduced ~4.7
t/s with those vs ~56 t/s with shipped defaults.  Defaults unchanged.

**Repro results (gfx1201, ROCm 10.2, 27B Q5_K_XL, `-np 2 --kv-unified`, `draft-mtp n3`).**  Overlap clean vs
concurrent now reads `a0917555b05b5` on P/Q/R (before the fix overlap R read `9806428e34ea6`); with
`--no-kv-unified` clean and overlapped both `a0917555b05b5` with default `GGML_CUDA_GDN_CHUNKED=1`; a fresh solo
follow-up after concurrency matches its clean hash `f5f32fffb0e2f`.  The residual `--kv-unified` difference for a
prefix **computed while a neighbour was resident** is the documented §38 placement effect (compaction restores the
solo cell layout, not concurrent KV arithmetic); strict reproducibility remains `--no-kv-unified`.  `test-arg-parser`
PASS.

**Where it landed / trees.**  Blocks `0012` (compaction core + split_equal/GDN isolation), `0014` (`test-arg-parser`
cases + common wrapper), `0016` (server compaction hook + prompt whole-ubatch alignment), `0017` (`arg.cpp` reset).
Rewritten chain commits preserve authors/dates/messages; tree `6935cc46f6d60f42d039581075101a354f4891d9`, derived
tip `18cce9c3a`.  `validate-set.sh` **OK** (strict 21/21, closure 11 = baseline, block syntax 76 = baseline, rung
reconciliation 0 unexplained, Windows/system-header/tree-hygiene/credit OK).

**Gates on tree `6935cc46f6d60f42d039581075101a354f4891d9` / tip `18cce9c3a` (gfx1201, ROCm 10.2 unless noted).**
Whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok; `check-offline-tests.sh`
**PASS** (4 env-exempt); `check-windows-paths.sh` safe (6351); coherence 4B Q8_0 1 GPU `-n 20` **100 chars
`1c5d32ac537d`**, 3-GPU `-sm tensor` `-n 24` **111 chars `7e6229b260f6`**, 27B UD-Q4_K_XL **90 chars
`d45e2221805a`**, Flash-Next host-pool `147 chars e8e834bc572a` (`tsplit` `83d058e8af9c`) -- all equal to r539;
canonical `gate-prefill-logits.sh` **mean KLD 0.000017 / same-top-p 99.922 %** (within rounding); `gate-park-idle-slots.sh`
**PASS** on the default 3-GPU Flash-Next shape: A-D park == lazyoff, post-concurrency `seq_compact` traced (2 moves),
E == E1 within the park arm (cached prefix continuation preserved); `gate-host-pool.sh` **61/61**; GPU journal clean.
Cross-arch: gfx1151 (`halo`) applied strict 21/21, built `llama-cli`/`llama-server`/`test-arg-parser` clean,
`test-arg-parser` PASS, 4B Q8_0 coherence **100 chars `1c5d32ac537d`** == r539; gfx1100 (`fingon`) was unavailable
during the window (port 22 refused/no route), recorded as not run.  Campaign notes moved to
`archive/work/issue-538/` (no wip stub).

Record: `patches/README.md` (261215.026), `INVARIANTS.md` r540, `DIAGNOSTIC.md` §22 parking row,
`GREEDY-PURITY.md` §38/§57, `scripts/gate-park-idle-slots.sh` concurrent/solo-compaction arm, `CONTRIBUTORS.md`
(issue #538).  Release actions follow in 261215.027.

## 261215.025 (r540-wip) -- issue #538 checkpoint: solo KV compaction and `--spec-type none` reset; mixed-batch GDN state residual open

**Reproduced on gfx1201 (ROCm 10.2, 27B Q5_K_XL, `-np 2 --kv-unified`, `draft-mtp n3`).**  (1) The reporter's 3.69 t/s
collapse and the later solo divergence both reproduce: with their
`LLAMA_SERVER_PREFILL_FAIR=0 LLAMA_SERVER_PREFILL_DUTY=0 LLAMA_ARG_INTERACTIVE_BATCH_SIZE=0` a decode slot sharing a
32-step prompt step reads 4.7 t/s, while the shipped defaults read 56 t/s (their env disables the default-on bounds).
(2) After slot 1's resident prompt occupies the unified cache, the next slot 0 request's cells are offset and its
output/prefill differ from a clean session; a solo transition now compacts the sequence's cells to `[0,n)` in
position order (`llama_memory_seq_compact`, hooked in `park_idle_slots_for_launch`/non-lazy clear path), restoring
the clean hash `62a34168c9551` and 993 vs 1008 t/s prefill.  (3) `--spec-type draft-mtp --spec-type none` now
clears the earlier type (parser test covers both orders and combination).  (4) **Open residual:** with
`--no-kv-unified` too, a prompt whose first chunk is co-batched with the other slot's MTP verify rows takes a
different chunked/sequential GDN state than solo (`a0917555b05b5` clean vs `9806428e34ea6` overlapped;
`GGML_CUDA_GDN_CHUNKED=0` makes both read `9806428e34ea6`).  An attempted `split_equal` isolation + prompt-budget
alignment did not remove it and was reverted.

**Checkpoint state.**  Test tree `~/llama.cpp` branch `archive/work/issue-538` commit `346b596a2` (built in `build-rocm`),
diff [`archive/work/issue-538/issue-538.patch`](archive/work/issue-538/issue-538.patch), notes and next steps
[`archive/work/issue-538/README.md`](archive/work/issue-538/README.md).  `test-arg-parser` PASS; no delivery patch or release was cut.

## 261215.024 (r539) -- the release actions: tag `v20-8e821c729-r539`, delivery push, fork re-cut (tip `2842736e9`, tree `6a354a7969b2fa824bfc9d386185e3eef61e61b8`), PR #535 closed as folded

**What was published.**  The annotated tag `v20-8e821c729-r539` on delivery commit
`0b9462c881c73e8ae700cbf1ff5ea41075880d46` on delivery `main`, pushed to `origin`; the fork's `rdna-boosts`
branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at `.base` (`8e821c729`) and
checked it against `release.json`: tree `6a354a7969b2fa824bfc9d386185e3eef61e61b8`, tip
`2842736e9f0a713d355476994e85d703b80dc8f1` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` reads the same, lease replaced `e1d2e370f`).  PR #535 answered with the fold summary and the
issue-#217 helper correction and closed as folded; submission archived at
`archive/work/win32-wddm-tdr-headroom-r535/`; contributor row added in `CONTRIBUTORS.md`.  The `radiance`
watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only`
is owed once it reports.

## 261215.023 (r539) -- PR #535 folded: Win32 WDDM multi-GPU shared-memory accounting and live TDR headroom guards across blocks `0007`/`0008`/`0012`

**What landed.**  Contributor PR #535 (`@zhq445078388`, register in `CONTRIBUTORS.md`) is promoted into the
existing layer blocks (no new block).  Block `0007` (`wddm-mem.cu`): `ggml_hip_win_shared_mem_budget()` walks
all visible discrete HIP adapters (dedup by LUID, skip integrated), separates the mirrored pinned/shared base
from per-adapter local-VRAM SYSMEM overflow (`base_shared = max_d(max(ap_res_d - spill_d, vmi_nonlocal_d))`,
`resident = max(max_d(ap_res_d), base_shared + sum_d(spill_d))`), and queries both LOCAL and NON_LOCAL VMI.
Block `0008` (`moe-expert-cache.cu`): `win32_wddm_shm_pct()`, `win32_extra_slab_mib()` (`sum_d - max_d` for
`GGML_CUDA_SLAB=1`), `win32_wddm_pin_headroom_ok()` (live hard ceiling `ceiling - min(ceiling/8, 2560)` MiB,
50 ms refusal cache), `pool_ram_cap_locked()`'s fixed reserve `min(ceiling/5, 4096)` MiB before the percentage,
the explicit-budget WARN, and the `device_guard` placement ahead of the clamp.  Block `0012`: the
`table_pool_locked` auto-pool headroom refusal and clean `g_pinned_off_why`; the bounce-ring
`bounce_drain_oldest_locked()` drain/reuse plus `seq` reuse update; and the span-ring `raw_bytes`/`reading`
bookkeeping, fit preference, deferred `g_span_used` and error drain.  All `_WIN32 && GGML_USE_HIP` checks
compile out on Linux/CUDA; the ring bookkeeping is shared code.  `MOE_HOST_POOL_WIN32_SHM_PCT=0` remains the
sole opt-out; `MOE_HOST_POOL_RAM_PCT=0` no longer silently disables the live guard.

**Review corrections.**  The submission's three `std::min<int64_t>` calls reintroduced the issue-#217
Windows HIP codegen clash in `moe-expert-cache.cu` (the file's documented `moe_cache_min_i64` rule; the
MANIFESTS block-09 grep expects 0) -- converted to `moe_cache_min_i64`, and the two stale
`std::max<int64_t>` sites the r400 re-cut had put back in the same file to `moe_cache_max_i64`; the grep now
reads 0.  `ENVIRONMENT.md` §1.2.1 and `DIAGNOSTIC.md` §1.3 were updated for the reserve/hard-ceiling arithmetic
and the multi-adapter accounting.

**Where it landed / trees.**  Block amendments only: `0007`, `0008`, `0012` (blocks `0000`-`0006`, `0009`-`0011`,
`0013`-`0019`, `0300` replay strictly; closure 11 = baseline, block syntax 76 = baseline, rung reconciliation
0 unexplained / 0 new).  `release.json` re-derived to `v20-8e821c729-r539` (deterministic tip `2842736e9`,
default tree `6a354a7969b2fa824bfc9d386185e3eef61e61b8`).

**Assessment and accuracy.**  The PR's Windows claims (three-arm crash ablation, five-arm external-pin sweep
with bit-exact greedy hashes `8a9f404cfc91cb96`, 1M-context 8-slot server arms, 22.15/22.26 GiB knife edge)
are the contributor's (Windows 11, 2x R9700 gfx1201, 64 GiB, ROCm 10.0); no Windows host is in this repo's
validation set.  Its reachability/hygiene claims reproduce here: the patch applies cleanly on r538, the
`_WIN32 && GGML_USE_HIP` blocks compile out, and the shared ring edits are neutral and correct in the
mechanism gates below.  The one defect found was the issue-#217 helper rule, fixed in the fold.

**Gates on tree `6a354a7969b2fa824bfc9d386185e3eef61e61b8` / tip `2842736e9` (gfx1201, ROCm 10.2 unless
noted).**  Whole-set `all` build clean; `validate-set.sh` **OK** (21/21 strict apply/tree match, 0 optional,
rung reconciliation 0 unexplained, closure 11, block syntax 76, credit OK, Windows/system-header/hygiene OK);
`check-shlib-symbols.sh` **16/16**; `check-gen-docs.sh` ok; `check-offline-tests.sh` **PASS** (4 env-exempt);
`check-windows-paths.sh` safe (6344 paths); `gate-host-pool.sh` **61/61** (every arm one hash per geometry,
`pinlate` latch arm reaches the new bounce reuse, GPU journal clean); coherence 4B Q8_0 `-n 20` **100 chars
`1c5d32ac537d`**, 3-GPU `-sm tensor` `-n 24` **111 chars `7e6229b260f6`**, 27B UD-Q4_K_XL `90 chars
`d45e2221805a``, Flash-Next host-expert pool `147 chars` `e8e834bc572a` -- all equal to the r538 build; canonical
`gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p 100.000 %**; GPU-fault scan clean.  Cross-arch:
gfx1100 (`fingon`) and gfx1151 (`halo`) trees built clean and read coherent greedy text (`ad1333a99867` 27B
Q4_K_M on gfx1100; `1c5d32ac537d` 4B Q8_0 on gfx1151); `halo` `gate-uma-experts.sh --quick` **60/60** (the
span-ring prefill path: 11 258 coalesced spans, `pfverify` equal, `inplace`/`read`/eviction arms) and
`gate-prefill-logits.sh` **mean KLD 0.000000 / 99.990 %**; `fingon` 27B coherence `ad1333a99867`.

Record: `patches/README.md` (261215.023), `INVARIANTS.md` r539, `ENVIRONMENT.md` §1.2.1, `DIAGNOSTIC.md`
§1.3, `benchmarks/2026-12-15-pr535-wddm-headroom.md`, `archive/work/win32-wddm-tdr-headroom-r535/`,
`CONTRIBUTORS.md` (PR #535); the release actions follow in 261215.024.

## 261215.022 (r538) -- the release actions: tag `v20-8e821c729-r538`, delivery push, fork re-cut (tip `e1d2e370f`, tree `0c1715b4e5dafebc6c137ff0c1b48f7fa89f1db7`), PR #534 closed as folded

**What was published.**  The annotated tag `v20-8e821c729-r538` on delivery commit `60333d72` on delivery
`main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push
--yes` re-cut it at `.base` (`8e821c729`) and checked it against `release.json`: tree
`0c1715b4e5dafebc6c137ff0c1b48f7fa89f1db7`, tip `e1d2e370ffcdbec9ee98d58c6e0f241f643e1dca` (`gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same, lease replaced `4928650e8`).
PR #534 answered with the fold summary and closed as folded; campaign archived at
`archive/work/gdn-verify-r531/`; contributor row added in `CONTRIBUTORS.md`.  The `radiance` watcher polls
for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed
once it reports.

## 261215.021 (r538) -- PR #534 folded: the GDN MTP verify-step launch folds across blocks `0007`/`0010`/`0011`/`0012`/`0016`

**What landed.**  Contributor PR #534 (`@briansp2020`, register in `CONTRIBUTORS.md`) is promoted into the
existing layer blocks (no new block): the rs_replay window-form GDN conv launched at the CONT, its cache-row
tail store, the replay-row window read, the F32 and Q8_0 gate/beta fold (the Q8_0 row helper shared in a new
`ssm-gate-beta-q8.cuh`), the pending-input gather copies and the verify-width output-norm scan.  Eight default-on
kill switches and two censuses are documented in `DIAGNOSTIC.md` §62 / `ENVIRONMENT.md` §62; gate 70
(`scripts/gate-gdn-verify-folds.sh`) is added.  The submission's campaign moved whole to
`archive/work/gdn-verify-r531/`.

**Verified.**  Gate 70 PASS on gfx1201 (Qwen4 Q4_K_XL MTP-3: `gdn_conv_row` 30 folded, `gdn_front_gb` 30
folded / 30 batches copied, `gdn_ng` fired; every switch stood down to 0; text `cdeb518282f5` ON == all-off;
Flash-Next IQ4_XS 2x R9700 `-sm tensor --n-cpu-moe 24`: F32 fold/copy fired, `FRONT_GB`/`FRONT_GB_ROWS` stood
down, text `69fa796f489b`; GPU faults clean).  Same-seed MTP text matched the r537 build on Qwen4 Q4_K_XL
(1 GPU, 2 GPU tensor, long prompt) and Flash-Next (2 GPU tensor).  `test-logits-width-probe` on Qwen4 Q4_K_XL
and gfx1100 IQ4_XS read `maxdiff_vs_W8=0` on every line and identical ON/OFF hashes; gfx1100 and gfx1151 trees
built clean and read identical ON/OFF MTP text (gfx1151 arch-inert; long-prompt wave prefill identical).
Local 2-GPU tensor Qwen4 Q4_K_XL MTP-3 `llama-cli` generation 207.2 vs 200.2 t/s (+3.5 %, two rounds).
Whole-set `all` build, `validate-set.sh`, `check-shlib-symbols.sh`, `check-windows-portability.sh`,
`check-credit.sh`, `gate-gdn-conv-norm-wave.sh`, `gate-gdn-norm-gate.sh` and `gate-prefill-logits.sh` recorded in
`benchmarks/2026-12-15-pr534-gdn-verify.md`; the release actions follow in 261215.022.

## 261215.020 (r537) -- the release actions: tag `v20-8e821c729-r537`, delivery push, fork re-cut (tip `4928650e8`, tree `4d96652f49af6b4b9699a6b3498e2927714c83eb`), PR #513 closed as folded

**What was published.**  The annotated tag `v20-8e821c729-r537` on delivery commit `a0f7e4d17d6543a3a7f97c4e4cfacbb4ef106e7a` on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at `.base` (`8e821c729`) and checked it against `release.json`: tree `4d96652f49af6b4b9699a6b3498e2927714c83eb`, tip `4928650e8b605f3bed57ad21b7de694f7e640c57` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same, and the lease replaced `985d2555b`).  PR #513 answered with the assessment and closed as folded; submission archived at `archive/work/fused-glu-q8-sum/`; contributor row added in `CONTRIBUTORS.md`.  The `radiance` watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

## 261215.019 (r537) -- PR #513 folded: the fused MoE gate/up+GLU Q8_1 block sum is `d * sum(q)`, plus the same-class sweep over every delivery Q8_1 writer (blocks `0003`/`0004`/`0006`/`0007`/`0010`/`0011`)

**What landed.**  Contributor PR #513 (`@ioctlLR` / Andrew Ward, `beta/fused-glu-q8-sum/`, register in
`CONTRIBUTORS.md`) is folded into block `0006` as the 2-line correction in `mmvq-moe.cu`: the 1-token fused
MoE gate/up+GLU kernel's Q8_1 publish used the raw float sum while `quantize_q8_1` stores
`d * sum(q)` since upstream `8fc037672` (#31247), so down types that read `ds.y` (Q4_0/Q5_0 family) saw a
different activation from the unfused path.  The same-class audit found the raw sum still in the delivery's
amended `quantize_mmq_q8_1` (block `0003`, upstream's `int sum_q` form had been lost at the r400/r450 re-cut),
`fwht.cu` (0003), two `fattn-common.cuh` publishes (0004), `gdn-norm-gate.cuh`/`norm.cu`/`unary.cu` (0007),
nine `hc-mix.cu` writers (0010; four already-correct epilogues untouched), and two `norm.cu` gemma4 norms
(0011).  All now store `d * warp_reduce_sum<..., true>((int) q)` / the restored `d * float(sum_q)`.  The
fused-mixer anchors in `scripts/gate-hc-fusions.sh` moved on the correction and were re-derived for both split
states (old rows kept in the script history).

**Assessment and accuracy.**  PR #513's claims are accurate on gfx1201 / ROCm 10.2: Qwen3.8-Flash-Next
UD-IQ4_XS has Q5_0 `ffn_down_exps` in 33/48 layers, and the PR's BETA-TESTING recipe reproduces **0.014080 /
max 0.316683 / same-top 94.118 %** unpatched and **0.000001 / max 0.000052 / same top 100.000 %** with the fix
(submitted 0.014080 -> 0.000000, max ~0.00005, 100 %).  The PR's patch applies cleanly on r536; the beta
submission is archived at `archive/work/fused-glu-q8-sum/`.

**Where it landed / trees.**  Block amendments only: `0003`, `0004`, `0006`, `0007`, `0010`, `0011` (blocks
`0000`-`0002`, `0005`, `0008`-`0009`, `0012`-`0019`, `0300` replay strictly; closure 11, block syntax 76
unchanged; rung reconciliation 0 unexplained).  `release.json` re-derived to `v20-8e821c729-r537`
(deterministic tip `4928650e8`, default tree `4d96652f49af6b4b9699a6b3498e2927714c83eb`).

**Gates on tree `4d96652f49af6b4b9699a6b3498e2927714c83eb` / tip `4928650e8` (gfx1201, ROCm 10.2).**
`validate-set.sh` **OK** (21/21 strict apply/tree match, 0 optional, rung 0 unexplained, closure 11, block
syntax 76, credit OK, Windows/system-header/hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh`
**16/16**; `check-gen-docs.sh` ok; `check-offline-tests.sh` PASS (4 env-exempt); `gate-optional-build.sh` SKIP
(0 artifacts); coherence 4B 1 GPU `-n 20` **100 chars `1c5d32ac537d`**, `-n 24` **`7e6229b260f6`**, 3 GPU
`-sm tensor` `-n 24` **`7e6229b260f6`**, 27B UD-Q4_K_XL `-n 32` **171 chars `53b3ada3a8ca`**; canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-gdn-norm-gate.sh --kld` **PASS** (both models, all
ubatch arms, prefill KLD -0.000000 / 100.000 % at -ub 1/-ub 4); `gate-gemma4-decode-fusions.sh` **PASS**
(both splits, all hard arms identical, exact-fallback KLD 0.000000); `gate-lora-fusion.sh` **PASS**;
`gate-hc-fusions.sh` **PASS** local and `-sm tensor` (re-derived anchors; hard arms identical); 
`gate-spec-purity.sh --no-probe` **PASS** (plain == draft-mtp on q8_0/bf16, all four axes); `llama-batched-bench
-npp 16 -ntg 32 -npl 1,4,8` B=1 28.80 / B=4 101.21 / B=8 150.80 t/s; GPU-fault scan clean.  Cross-arch:
`fingon` (gfx1100) and `halo` (gfx1151) apply strictly to the tree, build `llama-cli`/`llama-perplexity`
clean, and read coherent greedy text (`7deda6ee90ff` 27B Q5_0 on fingon, `268aa5777066` 4B Q8_0 on halo).

Record: `patches/README.md` (261215.019), `INVARIANTS.md` r537,
`benchmarks/2026-12-15-pr513-q8_1-sum.md`, `archive/work/fused-glu-q8-sum/`, `CONTRIBUTORS.md` (PR #513),
`scripts/gate-hc-fusions.sh` (anchor history).

## 261215.018 (r536) -- the release actions: tag `v20-8e821c729-r536`, delivery push, fork re-cut (tip `985d2555b`, tree `2fa66cfbeca06bafc69c8b26ca50c772f461f204`), images left to the worker

**What was published.**  The annotated tag `v20-8e821c729-r536` (on delivery commit `4c2c4d9b`) on delivery
`main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push
--yes` re-cut it at `.base` and checked it against `release.json`: tree
`2fa66cfbeca06bafc69c8b26ca50c772f461f204`, tip
`985d2555bc1b9ff8a3f4a04d9d2bdb314af9aa3d`.  PR #515 answered with the assessment and closed as folded;
submission archived at `archive/work/hc-gatemix-general-r513/`; contributor row added in `CONTRIBUTORS.md`.
The `radiance` watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh
--verify-only` is owed once it reports.

## 261215.017 (r536) -- PR #515 folded: generalized `hc_gate_mix` with exact per-32 RDNA4 INT8-WMMA `IQ4_NL`/`Q8_0` default-on, BF16 opt-in, RDNA3/3.5 neutral at `mmb_min_t()` (block `0012`)

**What landed.**  Contributor PR #515 (`@zhq445078388`, register in `CONTRIBUTORS.md`) is folded into block
`0012` (the block that owns `hc_gate_mix_kernel` and the `DSV4_HC_PRE` test anchor) as a `mmb.cu` / `mmb.cuh` /
`hyperconn.cu` / `tests/test-backend-ops.cpp` amendment: `hc_gate_mix_kernel` parameterized over
`IQ4_NL`/`Q8_0`/`BF16` and F32/BF16 `xn` (BN=64, 27 KiB LDS, 2 WGs/CU); a new RDNA4-only
`hc_gate_mix_i8_kernel` computes the exact per-32 `Q8_1 x INT8-WMMA` gate + mix for `IQ4_NL`/`Q8_0` matching
the exact dense arms and `DSV4_HC_PRE`'s FMA epilogue; live F32 2D/3D `xn`; the view-aware overlap guards; the
`hc_gate_mix:` teardown census; 6 `DSV4_HC_PRE` test cases; and a long-prompt (~700 token) `mode=1/2/0` gate
section in `scripts/gate-hc-fusions.sh`.

**Admission policy.**  `LLAMA_HC_GATEMIX=0` off.  **`=1` default:** RDNA4 `IQ4_NL`/`Q8_0` with live F32 `xn`
take the exact INT8 path from `T >= min(mmb_min_t(), 256)` -- this also fixes the shipping-default legacy IQ4_NL
BF16-epilogue divergence at `T >= 2048` (`Flash-Next IQ4_NL -c8192 -ub2048`: r535 default 83 chars
`894070e522f7` vs mode 0 82 chars `7a8734a9f1a6`; r536 default == mode 0 `7a8734a9f1a6`).  RDNA3/RDNA3_5
generalized admission is default-on at the existing `T >= mmb_min_t()` (512) using the same BF16-WMMA arithmetic
as the non-RDNA4 MMB dense default, and RDNA3_0's `gatemix` default flips `0 -> 1`.  **`=2` opt-in:** BF16 on
RDNA4 (shipping `HLT=1` mean KLD `0.022542 / 94.706 %` vs mode 0 on Flash-Next GSQ-RCO-IQ3_S -- over the
0.005 / 98.0 % limit, pinned `HLT=0` `0.000000 / 100.000 %`) and the gfx11 generalized/numeric arm.  `min_t`
is lowered to 256 **only on RDNA4**: gfx11 has no exact INT8 gatemix (`i8_exact=0`) and lowering there puts the
BF16 kernel in the `[256, 512)` stock-MMQ band (measured gfx1100 Qwen4 UD-IQ4_NL T=389 text `852 chars
2f5ad6a382fe` -> `840 chars cc39f79e3153`), so gfx11 keeps 512.

**Assessment and accuracy.**  The submitted code was functionally correct after the r535 rebase; the PR body's
stale "12 weight types / F16" claim does not match the folded three-type code (the WIP README had already
dropped F16/Q5_K/Q5_0).  Measured here on gfx1201/ROCm 10.2: Flash-Next IQ4_NL default vs `GATEMIX=0`
ctx512/ch4 **-0.000000 / 100.000 %**, Qwen4 UD-Q4_K_XL default vs mode 0 ctx512/ch4 **0.000001 / 100.000 %**;
`test-backend-ops -o DSV4_HC_PRE` **24/24** in default / `=0` / `=2` on gfx1201, gfx1151 and gfx1100 (RDNA4
default fires `i8_exact=4` and leaves the 2 BF16 cases unfused; mode 2 fires all 6; gfx11 mode 2 fires all 6
with `i8_exact=0`).  Cross-arch validation (the PR was compile-only there): gfx1151 (`halo`) Qwen4 UD-Q4_K_M
ctx512/ch4 **0.000001 / 100.000 %**, pp2048 **1962.55 -> 2030.89 t/s (+3.5 %)**, greedy text identical; gfx1100
(`fingon`) Qwen4 UD-IQ4_NL `-ncmoe 40` ctx512/ch2 **-0.000002 / 100.000 %**, pp2048 **4053.80 -> 4123.56 t/s
(+1.7 %)**, greedy text identical.  `scripts/gate-hc-fusions.sh` long-prompt census **PASS** on Qwen4
UD-Q4_K_XL (`SOFT_EXPECT=""` unanchored file; default `mode=1` 42 calls `i8_exact=42`, `mode=2` 42 calls,
`mode=0` silent; all hard arms byte-identical, `23c1d83b83e6`).

**Where it landed / trees.**  Block `0012` only (all code in the block that owns `hc_gate_mix_kernel` and the
tests anchor; blocks `0013`-`0300` replayed strictly; closure 11 unchanged, block syntax 76 unchanged; rung
reconciliation 0 unexplained).  `release.json` re-derived to `v20-8e821c729-r536` (deterministic tip
`985d2555b`, default tree `2fa66cfbeca06bafc69c8b26ca50c772f461f204`).  Submission archived at
`archive/work/hc-gatemix-general-r513/`.

**Gates on tree `2fa66cfbeca06bafc69c8b26ca50c772f461f204` / tip `985d2555b` (gfx1201, ROCm 10.2).**
`validate-set.sh` **OK** (21/21 strict apply/tree match, 0 optional, rung reconciliation 0 unexplained / 2 new
(1 define + 1 env), closure 11, block syntax 76, credit 148 rows 0 debt, Windows portability/system
headers/tree hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16** (scratch build);
`check-gen-docs.sh` ok (`llama-gen-docs` built from the tree); `check-offline-tests.sh` **PASS** (4
environment-exempt); coherence 4B `-p "The capital of France is" -n 20` = **100 chars `1c5d32ac537d`**; canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; feature KLD points PASS (IQ4_NL -0.000000 / 100.000 %,
Qwen4 Q8_0 0.000001 / 100.000 %); `gate-hc-fusions.sh` long-prompt/hard arms PASS as above; GPU-fault scan
(`--since 2026-12-15 10:00:00`) clean.  The contributor's Windows/gfx1201 arms remain theirs.

Record: `patches/README.md` (261215.017 + block `0012`), `ENVIRONMENT.md` §10.9, `DIAGNOSTIC.md` §10.10,
`INVARIANTS.md` r536, `benchmarks/2026-12-15-pr515-hc-gatemix-general.md`,
`archive/work/hc-gatemix-general-r513/`, `CONTRIBUTORS.md` (PR #515), `scripts/gate-hc-fusions.sh`.

## 261215.016 (r535) -- the release actions: tag `v20-8e821c729-r535`, delivery push, fork re-cut (tip `fd8be1651`, tree `2c85882f1d818ce5844432949b2b2c53526c0cb0`), images left to the worker

**What was published.**  The annotated tag `v20-8e821c729-r535` (tag object `91500d30d493c61dc4d614399fb8ed98631e0c86`,
pointing at `f26a04d8b85cc06732ebb698459c7cc82083003e`) on delivery `main`, pushed to `origin`; the fork's
`rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it
against `release.json`: tree `2c85882f1d818ce5844432949b2b2c53526c0cb0`, tip
`fd8be16510abb1049e9c139c07b24b9134143b2e` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` reads the same).  Optional `0100` is retired (`n_optional` 0, `optional_tree` empty); the artifact
is archived at `archive/work/two-lane-prefill/`.  The `radiance` watcher polls for the tag and builds the ROCm
10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates on tree `2c85882f1d818ce5844432949b2b2c53526c0cb0` / tip `fd8be1651`.**  Whole-set `all` build clean;
`validate-set.sh` OK (21/21 strict, tree match, 0 optional, promotion decision row, closure 11, block syntax 76);
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` generator clean; `check-windows-paths.sh` 6318;
`check-windows-portability.sh` OK; `check-offline-tests.sh` PASS (4 env-exempt); `gate-two-lane-prefill.sh`
(gate 67) PASS 15/15 (engaged text `86b7f9b5aa80` default == `-tlp`, refusals on tensor/host/moe-cache host
tier, GPU journal clean); coherence 4B `1c5d32ac537d`; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %;
`gate-optional-build.sh` SKIP (0 artifacts); `check-credit.sh --strict` 0 debt; GPU-fault scan clean.  The refresh
owed the deterministic re-cut, `.tree`/`.tip` equality and the push (no second build on the same tree).

## 261215.015 (r535) -- optional `0100` (two-lane prefill) promoted to official block `0019`: off by default behind `--two-lane-prefill` / `-tlp`, and the CLI WARN visible without `-lv`

**What landed.**  `optional/two-lane-prefill/` (`0100`) became official delivery block **`0019`** in the default
set (20 official blocks `0000`-`0019` + temporary `0300` = 21 default patches, release
`v20-8e821c729-r535`, tree `2c85882f1d818ce5844432949b2b2c53526c0cb0`, tip `fd8be1651`).  This removes the
second full build of the optional tree that every PR/release validation was paying (gate 47 now prints
`OPTIONAL_BUILD=SKIP` with `optional/` empty) and puts the code on the one default-tree gate ladder.  The
feature stays **off by default** and is activated by the new `--two-lane-prefill` / `-tlp` command-line option
(`llama_context_params.two_lane_prefill` -> `cparams.two_lane_prefill`; generated docs regenerated in block
`0019`); the old `LLAMA_PREFILL_LANES` env var is retired.  When requested on a layout that cannot pair, the arm
gate prints `--two-lane-prefill (-tlp) ignored (...)` to stderr (visible at llama-cli's default verbosity, not
filtered as a library `WARN`), and stays single-lane.

**Finding fixed in the same change.**  `scripts/gate-two-lane-prefill.sh`'s `refused-moecache` arm still
asserted `moe_cache = 1` for `--moe-cache-mib` on a device-resident model, but since r507 that option translates
to `MOE_EXPERT_CACHE_MIB_TOTAL` and leaves `cparams.moe_cache_size = 0`; the pair armed with a 0 MiB budget (no
arena) and the arm failed 2/14.  The arm now runs `--moe-cache-mib 8192` on the cache-managed host tier (above
the 2048 MiB/device floor) and asserts `host_experts = 1`; the C-API `moe_cache = 1` branch remains in the arm
gate.  The archived artifact record is `archive/work/two-lane-prefill/`; `FILE-SET-RETIREMENTS.tsv` carries the
promotion decision row, and `CONTRIBUTORS.md` credits `@slavap` against block `0019` (the patch keeps their
`Co-authored-by:` trailer).

**Gates on tree `2c85882f1d818ce5844432949b2b2c53526c0cb0` / tip `fd8be1651` (gfx1201, ROCm 10.2).**
`validate-set.sh` **OK** (21/21 strict, tree equality, 0 optional, rung reconciliation explained by the promotion
row, closure 11, block syntax 76); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**;
`check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6318 paths); `check-windows-portability.sh` OK;
`gate-optional-build.sh` **SKIP** (0 artifacts); `gate-two-lane-prefill.sh` (gate 67) **PASS 15/15** -- engaged
layout `-sm layer -ot` with census `two-lane prefill enabled` + `pair decided: ... interleaved=1`, greedy text
`86b7f9b5aa80` across default and `-tlp`, refusals on `-sm tensor` (`n_gpu = 1`), host-expert
(`host_experts = 1`) and `--moe-cache-mib` host tier, GPU journal clean; coherence 4B
`-p "The capital of France is" -n 20` = `1c5d32ac537d` (default off); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; `check-offline-tests.sh` PASS (4 env-exempt); `release.json` re-derived (`v20-...`, `n_blocks` 20, `n_default` 21, `n_optional` 0, `optional_tree` empty).

Record: `patches/README.md` (261215.015 + block `0019`), `MANIFESTS.md` gate 67, `ENVIRONMENT.md` §61,
`DIAGNOSTIC.md` §61, `INVARIANTS.md` r535, `CONTRIBUTORS.md`, `archive/work/two-lane-prefill/`,
`scripts/gate-two-lane-prefill.sh`, `scripts/gate-optional-build.sh`, `scripts/make-release.sh`,
`optional/README.md`.

## 261215.014 (r534) -- the release actions: tag `v19-8e821c729-r534`, delivery push, fork re-cut (tip `beb7a4736`, tree `28373e3bb6b358620b86332fab63cfcd2ca73aef`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r534` (tag object `1ee99c7ff4fe51249417a969a0c3158e47a969f5`, pointing at `1554ef029e`) on
delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`28373e3bb6b358620b86332fab63cfcd2ca73aef`, tip `beb7a4736367657c6a01c453d9d1d3cf5b413d65` (`gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100` tree on the
new default is `bf3fa224786d590b3a35b372faeeedcb38c7da32` (sha256
`fa2f5c0abce5691e4bfeb6154f38301afab6c86c2a75827f99d07b8beee4f453`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.013 on the same tree
`28373e3bb6b358620b86332fab63cfcd2ca73aef` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs` ok, `check-windows-paths` 6313 paths,
`check-windows-portability` OK, `gate-optional-build` gate 47 PASS on optional tree
`bf3fa224786d590b3a35b372faeeedcb38c7da32` (`all`, 16/16 shlibs), `gate-mtmd-mmap` gate 69 PASS including the
`BUGGY_CLI` exit-134 negative control, coherence `111 chars sha=7e6229b260f6`, canonical `gate-prefill-logits`
0.000000 / 100.000 % against the r533 base, GPU-fault scan clean), so the refresh owed the re-cut, the
`.tree`/`.tip` equality and the push: the re-cut applied all 20 patches strictly at `8e821c729`, matched tree
`28373e3bb6b358620b86332fab63cfcd2ca73aef` / tip `beb7a4736`, and pushed to the personal fork only; the fork
checkout's generated docs match `llama-gen-docs` (`check-gen-docs.sh` ok on `~/llama.cpp`).  Note: `main` had
moved by one commit between the fold and the push (`e9fdbb5e`, the r533 image-report update); the fold commit was
rebased onto it (new id `1554ef029e`) and the tag moved onto the rebased commit before publishing.

**PR #511.**  Merged via GitHub merge commit `9be8634c4` (recording `@ioctlLR`'s commits on `main`), then answered
with the assessment (accepted with the alignment-before-buffer correction and the mapped-path progress
completion; folded into block `0018`), and `beta/mmproj-mmap/` retired to `archive/work/mmproj-mmap/`.

## 261215.013 (r534) -- PR #511 folded: the CPU multimodal-projector file mapping (`MTMD_MMAP`) becomes block `0018`, with the alignment correction

**What landed.**  Contributor PR #511 (`@ioctlLR` / Andrew Ward, one of seven beta candidates from one RDNA4 box,
tracking issue #506) maps a CPU-resident multimodal projector (`--no-mmproj-offload`) from its file instead of
reading its weights into anonymous memory.  `mtmd_map_cpu_weights()` in `tools/mtmd/mtmd-model.cpp` (called from
`load_tensors`) computes the tensor span, `mmap`s the mmproj (`PROT_READ + PROT_WRITE, MAP_PRIVATE`), points a
CPU host-pointer buffer (`CPU_Mapped`) at `base + lo`, allocates every tensor into it, and holds the mapping in
`std::shared_ptr<void> mtmd_model::data_map` (declared before `ctx_data`/`buf`, so `munmap` is last).  It applies
only when the projector's buffer type is the CPU device's default one, that device can wrap a host pointer, and
every tensor's file offset sits on the buffer type's alignment (32) — Linux/macOS only; everything else keeps
the read path.  `MTMD_MMAP=0` is the kill switch; the mapping is an mtmd INFO line at `-lv 4`
(`mtmd_map_cpu_weights: <file>: <N> MiB of CPU weights mapped from the file`).  The PR was merged via GitHub
merge commit `9be8634c4` so the contributor's commits stay in `main`, and `beta/mmproj-mmap/` was retired whole
to `archive/work/mmproj-mmap/` (README, BETA-TESTING, `mmproj-mmap.patch.AS-SUBMITTED`, RESOLUTION).

**Assessment and accuracy.**  The submitted patch (sha256 `02019337...`, matches its README) applies cleanly on
r513, r533, r534 and (dry-run) unadulterated `8e821c729`, and its claim reproduces on gfx1201 / ROCm 10.2 at the
contributor's own point generalized to this box (`Qwen3.5-4B-Q8_0` + a 642 MiB `mmproj-F16`, one 1280x720 image):
mapped RssAnon `868 512 kB` / RssFile `1 584 268 kB` against `MTMD_MMAP=0` `1 525 168 kB` / `927 668 kB` =
**-641.3 MiB RssAnon, +641.3 MiB RssFile** = the 641.26 MiB the log reports, byte-identical reply, encode time
unchanged (8587.9 vs 8565.8 ms), no write into the mapping (RssAnon flat across the request).  **One real defect,
in the path the submission marked "Not run": the misalignment fallback aborted.**  `mtmd_map_cpu_weights()`
called `ggml_backend_dev_buffer_from_host_ptr(dev, base + lo, ...)` before checking alignment, and
`ggml_backend_cpu_buffer_from_ptr()` asserts `(uintptr_t)ptr % TENSOR_ALIGNMENT == 0` (32): a legal GGUF with
`general.alignment=16` and its data section 16 mod 32 (built here from the mmproj, data offset 18032) died in
`ggml_backend_cpu_buffer_from_ptr` <- `load_tensors` with exit 134 instead of falling back.  The fold reads
`align` first, rejects every tensor whose absolute offset is `not % align` (and re-checks `base + lo` after the
mmap) before creating the buffer, so the file falls back to the read path.  Two smaller corrections: the mapped
path completes `progress_callback` at 1.0 (the read loop drives it there; the submitted mapped path left the
server's mmproj load progress at 0), and logs its own mapped DBG line instead of "no_alloc is set".

**Where it landed / trees.**  Block `0018` only (blocks `0000`-`0017` unchanged, `0300` replayed strictly; the
diff is `tools/mtmd/mtmd-model.{cpp,h}` only — block `0018`'s last-toucher territory; closure 11, block syntax
76 unchanged; rung reconciliation 0 lost / 1 new env `MTMD_MMAP`).  `release.json` re-derived to
`v19-8e821c729-r534` (deterministic tip `beb7a4736`, default tree
`28373e3bb6b358620b86332fab63cfcd2ca73aef`).  Optional `0100` re-cut on the new default tree: sha256
`fa2f5c0abce5691e4bfeb6154f38301afab6c86c2a75827f99d07b8beee4f453`, tree
`bf3fa224786d590b3a35b372faeeedcb38c7da32` (own diff unchanged, only exported commit id/sha256 moved).  New gate
`scripts/gate-mtmd-mmap.sh` (gate 69), registered in `MANIFESTS.md` and `scripts/README.md`; upstream candidate
`upstream/mmproj-mmap/`; submission archived at `archive/work/mmproj-mmap/`.

**Gates on tree `28373e3bb6b358620b86332fab63cfcd2ca73aef` / optional tree
`bf3fa224786d590b3a35b372faeeedcb38c7da32`, gfx1201, ROCm 10.2.**  `validate-set.sh` **OK** (strict
apply/tree, optional strict apply/tree, rung reconciliation **0 unexplained / 0 loss / 1 new env**, closure **11**
= baseline, block syntax **76** = baseline, credit 0 debt 147 rows, Windows portability/system headers/hygiene
OK); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `gate-mtmd-mmap.sh` (gate 69) **PASS**
(mapping line 641.26 MiB, text `9e2be0712272` across default / `MTMD_MMAP=0` / misaligned fixture, peak RssAnon
drop 656 636 kB vs 656 650 kB mapped, RssFile rise 656 788 kB, misaligned fixture read path, `BUGGY_CLI`
exit 134); `check-offline-tests.sh` PASS (4 environment-exempt, 1 stale-cache refresh); `check-gen-docs.sh` ok
(manual generator run on the tree: no drift); `check-windows-paths.sh` safe (6313 paths);
`check-windows-portability.sh` OK (1375 files scanned); `gate-optional-build.sh` (gate 47) **PASS** on optional
tree `bf3fa224786d590b3a35b372faeeedcb38c7da32` (`all`, 16/16 shlibs); coherence `111 chars
sha=7e6229b260f6` == r533; canonical `gate-prefill-logits.sh` (base recorded from the r533 build `e243ee075`,
PPL 5.9325, sha256 `ce8bb26f...`) **0.000000 / 100.000 %**; GPU-fault scan clean.

Record: `patches/README.md` (261215.013 amendment + block `0018`), `DIAGNOSTIC.md` §60, `ENVIRONMENT.md` §60,
`INVARIANTS.md` r534, `CONTRIBUTORS.md` (PR #511), `benchmarks/2026-12-15-pr511-mmproj-mmap.md`,
`archive/work/mmproj-mmap/`, `upstream/mmproj-mmap/`, `scripts/gate-mtmd-mmap.sh`, `MANIFESTS.md`,
`scripts/README.md`, `optional/two-lane-prefill/README.md`.

## 261215.012 (r533) -- the release actions: tag `v19-8e821c729-r533`, delivery push, fork re-cut (tip `e243ee075`, tree `c50a7e49690ba89bce74975834285ee070f22d6b`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r533` (tag object
`48a8b09e32a1d72eafc1b58d5ba1807481ce0b45`, pointing at `f18dcc63`) on delivery `main`, pushed to `origin`; the
fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and
checked it against `release.json`: tree `c50a7e49690ba89bce74975834285ee070f22d6b`, tip
`e243ee075eb52eea037d845ba2ea6fc071efd46f` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` reads the same).  The optional `0100` tree on the new default is
`5845786d11ceff059f1657e3100587c448826628` (sha256
`e2b66f4e4b4b5c846e04ceaf186e0c34b77334ea37f96d40b05c457ff85000a0`).  The GitHub `Release patch set` workflow
completed success and created the release `v19-8e821c729-r533`; the `Validate delivery set` runs were still in
progress at record time.  The `radiance` watcher picked up the tag at 08:10 (`new release
v19-8e821c729-r533 (last built: v19-8e821c729-r532); building (attempt 1/3)`) and builds the ROCm 10.2 images
off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.011 on the same tree
`c50a7e49690ba89bce74975834285ee070f22d6b` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6306 paths,
`gate-optional-build` gate 47 PASS on optional tree `5845786d11ceff059f1657e3100587c448826628` (`all`, 16/16
shlibs), `test-backend-ops` `MUL_MAT iq3_s` 60/60 default and 60/60 `MIN_T=16`, fusion iq3_s 1/1, q8_0 127/127,
iq4_nl 97/97, q5_0 67/67, `MUL_MAT_ID` 1527/1527, `gate-mmb-fp8 --skip-kld` PASS, `gate-mmb-i8 --skip-kld` PASS
14/0/4, coherence `111 chars sha=7e6229b260f6`, canonical `gate-prefill-logits` 0.000000 / 100.000 %, IQ3_S
point -0.000000 / 99.988 % default and -0.000000 / 100.000 % under `IQ3S_I8=0`, UD-IQ3_S -0.000000 / 100.000 %,
fused chain -0.000000 / 100.000 %, GPU-fault scan clean over today's window), so the refresh owed the re-cut, the
`.tree`/`.tip` equality and the push: the re-cut applied all 20 patches strictly at `8e821c729`, matched tree
`c50a7e49690ba89bce74975834285ee070f22d6b` / tip `e243ee075`, and pushed to the personal fork only.  Gate
evidence recorded on both trees in the ledger.  The `fingon`/`halo` trees were restored clean after the
cross-arch compile/inertness checks.

**Images (update, 08:36).**  The `radiance` watcher's attempt 1 (08:10) failed on an npm-registry `ETIMEDOUT` in
the web stage and filed issue #533; attempt 2 (08:20) pushed the ROCm 10.2 `full` image at 08:33 and closed
issue #533 (`ghcr.io/stew675/llama-cpp-rdna-boosts` digest `sha256:e1503fd0da69`, all six tags:
`full-rocm-10.2`, `full-rocm-10.2-8e821c729`, `full-rocm-10.2-v19-8e821c729-r533`, `rocm-10.2`,
`rocm-10.2-v19-8e821c729-r533`, `latest`).  `scripts/build-containers.sh --verify-only` on `radiance` (the box
whose store holds the layers) returned **OK**: all 6 tags PRESENT and pointing at this release, and the module
grade reads `covers every image architecture: gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152
gfx1153 gfx1200 gfx1201`.  The delivery CI `Validate delivery set` and `Release patch set` workflows completed
success on the tag.

## 261215.011 (r533) -- PR #530 folded: the RDNA4 exact per-32 `Q8_1 x IQ3_S` INT8-WMMA dense prefill becomes the default, RDNA4-scoped (block `0006`)

**What landed.**  Contributor PR #530 (`@zhq445078388`, register in `CONTRIBUTORS.md`) adds the default-on
RDNA4 exact per-32 `Q8_1 x IQ3_S` INT8-WMMA dense GEMM and fused dense `gate+up+SwiGLU` in `mmb.cu` (block
`0006` only): a `block_iq3_s` super-block (110 B = 256 values, 8 x 32-element sub-blocks) is read a 64-element
quarter at a time -- `iq3s_grid[512]` staged once per workgroup into 2 KiB of LDS, the 16 `qs` + 2 `qh` bytes
selecting the exact integer grid magnitudes, the 8 `signs` bytes applied as branchless two's-complement
(`(grid ^ (lsb * 0xFF)) + lsb`), one `scales` nibble pair for the per-32 `d * (1 + 2*ls)` -- and
`v_wmma_i32_16x16x16_iu8` runs against PR #501's exact per-32 `Q8_1` activation quantizer/cache with
`fmaf((float) iacc * dA, dB, acc)`.  It replaces RDNA4's 7-bit BF16 IQ3_S dense path, which on a 12 008.30 MiB
IQ3_S requant (`Qwen3.8-27B`, 440 IQ3_S + 65 Q4_K + `output.weight` Q6_K + 360 F32, sha256 `f104c1aa...`) at
`-c 2048 --chunks 8 -ub 2048` (`prompts/kld-corpus-35b-in-domain.txt`) read **mean KLD 0.031992 / same-top-p
96.579 %** against stock MMQ (limit 0.005 / 98.0 %; base PPL 3.1250, base sha256 `c510fea7...`).  The fold
**removes `IQ3_S` from the RDNA4 `mmb_dense_tmask()`** and adds a `mmb_dense_type_ok()` RDNA4 guard (the r532
Q5_0 pattern; `mmb_wtype_mask()` is untouched because the routed IQ3_S path is a separate exact path), so
`GGML_CUDA_MMB_IQ3S_I8=0`, the opt-in `MMB_I8`/`MMB_FP8` arms, `M < 16`, `K % 256 != 0`, a raised `MIN_T` and
every alignment decline go to stock MMQ, never the BF16 tile.  Knobs: `GGML_CUDA_MMB_IQ3S_I8` (default 1),
`_IQ3S_I8_GLU` (1), `_IQ3S_I8_MIN_T` (128); census `MMB_IQ3S_CENSUS` under `GGML_CUDA_MMB_LOG=1`; admission
`M >= 16`, `K % 256 == 0`, `T >= 128`, contiguous, non-compute weight buffer, 2B weight / 4B src1+dst
alignment, RDNA4 only.

**Assessment and accuracy.**  The submitted code needed no functional correction and its core claims reproduce
on gfx1201 / ROCm 10.2 to the digit: premise r532 default vs `MMB=0` **0.031992 / 96.579 %**; r533 default
**-0.000000 / 99.988 %** (submission 99.988 +/- 0.012 %), `IQ3S_I8=0` **-0.000000 / 100.000 %**, fused-vs-
unfused (`IQ3S_I8_GLU=0`, chunks 4) **-0.000000 / 100.000 %**; the local 27B UD-IQ3_S point reads premise
0.011106 / 98.167 % and fix **-0.000000 / 100.000 %**.  `test-backend-ops`: `MUL_MAT type_a=iq3_s` **60/60**
default (`gemms=4 dense_128=1 dense_64=3`) and **60/60** at `MIN_T=16` (`gemms=10 dense_128=1 dense_64=9`),
`MUL_MAT_FUSION type=iq3_s` 1/1 (`glu_pairs=1`), `MUL_MAT q8_0` 127/127, `iq4_nl` 97/97, `q5_0` 67/67,
`MUL_MAT_ID` 1527/1527.  Two fold corrections: the submission's 56/56 default never reached the new dense
kernels (cases below `min_t=128`), so four `MUL_MAT type_a=iq3_s` cases with `K=256` were added reaching both
tile geometries at the default (`m=48,n=257`; `m=193,n=257`; `m=128,n=128`; `m=1024,n=1024`), and the
kill-switch/declined shapes now fall to stock MMQ rather than the BF16 tile.  `llama-bench`
pp512/2048/4096 (`-ub 2048`, 2 interleaved rounds): r532 BF16 1136/1225/1203 t/s, MMQ 1405/1406/1379 t/s,
r533 exact **1453/1483/1458 t/s** = **+27.9 / +21.1 / +21.2 %** vs r532 and **+3.4 / +5.5 / +5.8 %** vs MMQ
(the contribution's vs-BF16 claim +24..32 % reproduces; their vs-MMQ +5.4..7.3 % is against their slower
ROCm 10.0 MMQ baseline).

**RDNA3/RDNA3_5 (unchanged, RDNA4-scoped per the r532 decision).**  The change compiles and `MUL_MAT
type_a=iq3_s` reads 60/60 with the exact arm inert on gfx1100 (`fingon`) and gfx1151 (`halo`) (census
`gemms=0 non_rdna4=3`).  On non-RDNA4 `mmb_dense_flag()` defaults true and `mmb_dense_tmask()` is `~0ull`, so
the generic BF16 dense IQ3_S path is unchanged there and is the same deferred precision debt as Q5_0, noted
in `wip/rdna3-mmb-bf16-precision/` for a follow-up session.  No `TODO.md` item created.

**Where it landed / trees.**  Block `0006` only (blocks `0007`-`0300` replayed strictly; closure 11, block
syntax 76); `release.json` re-derived to `v19-8e821c729-r533` (deterministic tip `e243ee075`, default tree
`c50a7e49690ba89bce74975834285ee070f22d6b`).  Optional `0100` re-cut on the new default tree: sha256
`e2b66f4e4b4b5c846e04ceaf186e0c34b77334ea37f96d40b05c457ff85000a0`, tree
`5845786d11ceff059f1657e3100587c448826628`.  Submission archived at
`archive/work/fix-mmb-bf16-iq3s-exact-i8-r527/` (README, `.AS-SUBMITTED`, RESOLUTION).

**Gates on tree `c50a7e49690ba89bce74975834285ee070f22d6b` / optional tree
`5845786d11ceff059f1657e3100587c448826628`, gfx1201, ROCm 10.2.**  `validate-set.sh` **OK** (strict
apply/tree, optional strict apply/tree, rung reconciliation **0 unexplained / 3 new envs**, closure **11** =
baseline, block syntax **76** = baseline, credit 0 debt 146 rows, Windows portability/system headers/hygiene
OK); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; `check-offline-tests.sh` PASS (4
environment-exempt); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6306 paths);
`gate-optional-build.sh` (gate 47) **PASS** on optional tree `5845786d...` (`all`, 16/16 shlibs); coherence
`111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; IQ3_S point
**-0.000000 / 99.988 %** default and **-0.000000 / 100.000 %** under `IQ3S_I8=0`; UD-IQ3_S **-0.000000 /
100.000 %**; fused chain -0.000000 / 100.000 %; `gate-mmb-fp8.sh --skip-kld` PASS (default
`108 chars sha=97799798a6b1`); `gate-mmb-i8.sh --skip-kld` PASS (14 passed / 0 failed / 4 skipped); GPU-fault
scan clean (today's window; the journal's only faults are pre-existing 2026-12-12 entries).  Gate evidence
recorded for both trees in the ledger.  The contributor's Windows/gfx1201 arms remain theirs.

Record: `patches/README.md` (261215.011 amendment + block `0006`), `INVARIANTS.md` r533, `CONTRIBUTORS.md`
(PR #530), `ENVIRONMENT.md` §10.8, `DIAGNOSTIC.md` §10.9, `benchmarks/2026-12-15-pr530-iq3s-i8-dense.md`,
`wip/rdna3-mmb-bf16-precision/README.md`, `optional/two-lane-prefill/README.md`,
`archive/work/fix-mmb-bf16-iq3s-exact-i8-r527/`.

## 261215.010 (r532) -- the release actions: tag `v19-8e821c729-r532`, delivery push, fork re-cut (tip `c22670445`, tree `32f296b87f2671b52f68353abeb079e78be9d174`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r532` (tag object
`20fc203d485b3b080f32b27ef35bd769c7fc8f8f`, pointing at `bf8adb31`) on delivery `main`, pushed to `origin`; the
fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and
checked it against `release.json`: tree `32f296b87f2671b52f68353abeb079e78be9d174`, tip
`c22670445dc2bf9e3648ccdc0c0881a48f1dd5f1` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` reads the same).  The optional `0100` tree on the new default is
`489c4b3de768a7cf6b3e89e176f426342736cb05` (sha256
`f218fa26175b4c37cb5f05703ca5f717b41544bb35cfe8108a9da7f6abd91d98`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.009 on the same tree
`32f296b87f2671b52f68353abeb079e78be9d174` (whole-set `all` build clean, `validate-set` OK,
`check-shlib-symbols` 16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths`
6301 paths, `gate-optional-build` gate 47 PASS on optional tree `489c4b3de768a7cf6b3e89e176f426342736cb05`
(`all`, 16/16 shlibs), `test-backend-ops` q5_0 67/67 default and 67/67 `MIN_T=16`, fusion q5_0 1/1, q8_0 127/127,
iq4_nl 97/97, `MUL_MAT_ID` 1527/1527, `gate-mmb-fp8 --skip-kld` PASS, `gate-mmb-i8 --skip-kld` PASS 14/0/4,
coherence `111 chars sha=7e6229b260f6`, canonical `gate-prefill-logits` 0.000000 / 100.000 %, Q5_0 point
-0.000000 / 100.000 % default and `Q50_I8=0`, fused chain -0.000000 / 100.000 %, GPU-fault scan clean), so the
refresh owed the re-cut, the `.tree`/`.tip` equality and the push: the re-cut applied all 20 patches strictly at
`8e821c729`, matched tree `32f296b87f2671b52f68353abeb079e78be9d174` / tip `c22670445`, and pushed to the
personal fork only.  Gate evidence recorded on both trees in the ledger.  PR #529 was answered with the
assessment (accepted, RDNA4-scoped with the two fold corrections and the gfx11 follow-up campaign), folded, and
closed.  The `fingon`/`halo` trees were restored clean after the cross-arch measurements; the Q5_0 test model and
the gate scripts remain staged there for the follow-up session (`wip/rdna3-mmb-bf16-precision/`).

## 261215.009 (r532) -- PR #529 folded: the RDNA4 exact per-32 `Q8_1 x Q5_0` INT8-WMMA dense prefill becomes the default, RDNA4-scoped (block `0006`)

**What landed.**  Contributor PR #529 (`@zhq445078388`, register in `CONTRIBUTORS.md`) adds the default-on
RDNA4 exact per-32 `Q8_1 x Q5_0` INT8-WMMA dense GEMM and fused dense `gate+up+SwiGLU` in `mmb.cu` (block `0006`
only): `mmb_q50_exact_gemm_kernel<128,128>` / `<64,64>` and `mmb_q50_exact_glu_kernel` read two native 22-byte
`block_q5_0` blocks (44 B = 11 `uint32_t`, 4B-aligned for `K % 64 == 0`), unpack the exact signed 5-bit integers
(`[-16, +15]`) with the `qh` high bits in registers, and run `v_wmma_i32_16x16x16_iu8` against PR #501's exact
per-32 `Q8_1` activation quantizer/cache.  It replaces RDNA4's 7-bit BF16 Q5_0 dense path, which on a 27B Q5_0
GDN requant at `-c 2048 --chunks 8 -ub 2048` (`prompts/kld-corpus-35b-in-domain.txt`) read **mean KLD 0.016190 /
same-top-p 97.654 %** against stock MMQ (limit 0.005 / 98.0 %; base PPL 2.4852, base sha256 `648fcb27...`).
The fold also **removes `Q5_0` from the RDNA4 `mmb_wtype_mask()` / `mmb_dense_tmask()` sets** and adds a
`mmb_dense_type_ok()` RDNA4 guard, so every declined shape (`GGML_CUDA_MMB_Q50_I8=0`, opt-in
`MMB_I8=1`/`MMB_FP8=1`, `M < 16`, raised `MIN_T`, alignment declines) goes to stock MMQ, never the BF16 tile;
`Q50_I8=0` therefore restores stock MMQ on RDNA4.  Knobs: `GGML_CUDA_MMB_Q50_I8` (default 1),
`GGML_CUDA_MMB_Q50_I8_GLU` (default 1), `GGML_CUDA_MMB_Q50_I8_MIN_T` (default 128); census `MMB_Q50_CENSUS`
under `GGML_CUDA_MMB_LOG=1`; subordinate to `GGML_CUDA_MMB=0` and the opt-in I8/FP8 arms; admission `M >= 16`,
`K % 64 == 0`, `T >= 128`, contiguous, non-compute weight buffer, 4B-aligned, RDNA4 only.

**Assessment and accuracy.**  The submitted code needed no functional correction and core claims reproduce on
gfx1201 / ROCm 10.2 at the contributor's own point, to the digit: r531 default vs `MMB=0` **0.016190 / 97.654 %**;
r532 default vs the same base **-0.000000 / 100.000 %**; `Q50_I8=0` (now MMQ) **-0.000000 / 100.000 %**;
fused-vs-unfused (`Q50_I8_GLU=0`, chunks 4) **-0.000000 / 100.000 %**; canonical Q8_0 point 0.000000 / 100.000 %.
`test-backend-ops`: `MUL_MAT q5_0` **67/67** default (`gemms=4 dense_128=1 dense_64=3`) and **67/67** at
`MIN_T=16` (`gemms=9`), `MUL_MAT_FUSION q5_0` 1/1 (`glu_pairs=1`), `MUL_MAT q8_0` 127/127, `iq4_nl` 97/97,
`MUL_MAT_ID` 1527/1527.  `llama-bench` pp512/2048/4096 (2 interleaved rounds): r531 BF16 1147/1235/1212 t/s,
MMQ 1449/1460/1435, r532 exact **1568/1584/1541 t/s** = **+36.7 / +28.3 / +27.1 %** vs r531 and **+8.2 / +8.5 /
+7.4 %** vs MMQ — the vs-BF16 claim (+28.6..38.8 %) reproduces; the vs-MMQ row is smaller than the submission's
+30 % because local ROCm 10.2 MMQ is faster than their ROCm 10.0 baseline.  Two fold corrections: the
submission's 63/63 `MUL_MAT q5_0` default was below `min_t=128` and never reached the new kernels (the fold adds
four `MUL_MAT type_a=q5_0` cases mirroring the IQ4_NL four, reaching both tile geometries at the default), and
the submission left the BF16 Q5_0 tile reachable behind its kill switch (now removed from the RDNA4 sets).

**RDNA3/RDNA3_5 finding (measured, deferred by the maintainer).**  The same defect reproduces on gfx1100
(`fingon`) and gfx1151 (`halo`): r531 default vs `MMB=0` at the same point reads **0.015982 / 96.848 % FAIL** on
both (base PPL 2.5097, base sha256 `1a152bba...`, identical on both).  On non-RDNA4 `mmb_dense_flag()` defaults
true and `mmb_dense_tmask()` is `~0ull`, so the generic BF16 dense tile covers every quantized type; on this
mixed file `Q6_K output.weight` alone leaves a separate **0.002015 / 97.923 %** residual vs MMQ (Q5_0 and Q6_K
excluded reads **-0.000005 / 100.000 %**).  Routing Q5_0 to MMQ there would cost pp512/2048/4096 **-0.9 / -3.5 /
-3.4 %** on gfx1100 and **-19.8 / -8.7 / -8.9 %** on gfx1151.  The maintainer's decision (2026-12-15): r532 is
**RDNA4-scoped** (non-RDNA4 behaviour unchanged), and both gfx11 findings are recorded in the new campaign
`wip/rdna3-mmb-bf16-precision/` for a follow-up session on those architectures directly (remote trees restored
clean; no `TODO.md` item created).

**Where it landed / trees.**  Block `0006` only (blocks `0007`-`0300` replayed strictly; closure 11, block syntax
76 unchanged); `release.json` re-derived to `v19-8e821c729-r532` (deterministic tip `c22670445`, default tree
`32f296b87f2671b52f68353abeb079e78be9d174`).  Optional `0100` re-cut on the new default tree: sha256
`f218fa26175b4c37cb5f05703ca5f717b41544bb35cfe8108a9da7f6abd91d98`, tree
`489c4b3de768a7cf6b3e89e176f426342736cb05`.  Submission archived at
`archive/work/fix-mmb-bf16-q50-exact-i8-r527/` (README, `.AS-SUBMITTED`, RESOLUTION).

**Gates on tree `32f296b87f2671b52f68353abeb079e78be9d174` / optional tree
`489c4b3de768a7cf6b3e89e176f426342736cb05`, gfx1201, ROCm 10.2.**  `validate-set.sh` **OK** (strict apply/tree,
optional strict apply/tree, rung reconciliation **0 unexplained / 0 new**, closure **11** = baseline, block
syntax **76** = baseline, credit 0 debt 145 rows, Windows portability/system headers/hygiene OK); whole-set `all`
build clean; `check-shlib-symbols.sh` **16/16**; `check-offline-tests.sh` PASS (4 environment-exempt);
`check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6301 paths); `gate-optional-build.sh` (gate 47) **PASS**
on optional tree `489c4b3de768a7cf6b3e89e176f426342736cb05` (`all`, 16/16 shlibs); coherence `111 chars
sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; Q5_0 point **-0.000000 /
100.000 %** default and under `Q50_I8=0`, fused chain **-0.000000 / 100.000 %** (chunks 4); `test-backend-ops`
`MUL_MAT` q5_0 **67/67** default and **67/67** `MIN_T=16`, `MUL_MAT_FUSION` q5_0 1/1, `MUL_MAT` q8_0 127/127 /
iq4_nl 97/97, `MUL_MAT_ID` 1527/1527; `gate-mmb-fp8.sh --skip-kld` PASS (default `108 chars sha=97799798a6b1`);
`gate-mmb-i8.sh --skip-kld` PASS (14 passed / 0 failed / 4 skipped); GPU-fault scan clean.  The contributor's
Windows/gfx1201 arms remain theirs.

Record: `patches/README.md` (261215.009 amendment + block `0006`), `INVARIANTS.md` r532, `CONTRIBUTORS.md`
(PR #529), `ENVIRONMENT.md` §10.7, `DIAGNOSTIC.md` §10.8, `benchmarks/2026-12-15-pr529-q50-i8-dense.md`,
`wip/rdna3-mmb-bf16-precision/README.md` + `wip/CAMPAIGNS.md`, `optional/two-lane-prefill/README.md`,
`archive/work/fix-mmb-bf16-q50-exact-i8-r527/`.

## 261215.008 (r531) -- the release actions: tag `v19-8e821c729-r531`, delivery push, fork re-cut (tip `62f686e9c`, tree `efa0f4585c9a`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r531` (tag object `0d3a1f125b9aef0d666cef73a786dcdc2db18bb7`,
pointing at `ac80aacc`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`efa0f4585c9a535b1a337433cf417014ceb2c4a4`, tip `62f686e9ccfbd9e5c1fb2228611233b2ae83e5ed`.  The optional `0100`
tree on the new default is `38085ddd37d58b3e52e2f7304b1288957cd45342` (sha256
`5b69a9954b19ef0d04b9e44b6689ecfa3b9886938114d84e3793da3b67491c27`).  The `radiance` watcher polls for the tag
and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.007 on the same tree
`efa0f4585c9a535b1a337433cf417014ceb2c4a4` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6300 paths,
`gate-optional-build` gate 47 PASS on optional tree `38085ddd37d58b3e52e2f7304b1288957cd45342` (`all`, 16/16 shlibs),
`test-backend-ops` `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl 449/449, width probe PASS maxdiff 0 on gfx1151/gfx1100/gfx1201,
coherence 111 chars sha=`7e6229b260f6`, canonical `gate-prefill-logits` 0.000000 / 99.990 % PASS, GPU-fault scan
clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the push: the re-cut applied all 20 patches
strictly at `8e821c729`, matched tree `efa0f4585c9a535b1a337433cf417014ceb2c4a4` / tip `62f686e9c`, and pushed to
the personal fork only.

## 261215.007 (r531) -- the RDNA3_5 few-row MMQ WMMA exception is removed and the arm is deleted (block `0007`)

**What was wrong.**  D112's exception enabled upstream's few-row MMQ WMMA arm on RDNA3_5 only, while its per-type
column windows (Q4_K/Q5_K from 3, Q6_K from 5, IQ4_NL from 6) made it a width-dependent kernel family inside the
decode/verify band: W=1..5 decode took MMVQ and W=6..8 verify took WMMA, violating `GREEDY-PURITY.md` invariant 1.
On the r530 tree an **unpinned** `test-logits-width-probe` (`GGML_CUDA_MMB=0`, `P=512`, `ubatch=512`) on gfx1151 read
`Qwen3.6-27B-Q6_K` **FAIL worst 0.172496** flat / **0.262796** boundary, and `Qwen3.8-27B-UD-Q4_K_XL` under the old
default **FAIL 0.621185**.  It had slipped the routine gates because the canonical probe model is
`Qwen3.8-27B-Q8_0` (the arm only serves Q4_K/Q5_K/Q6_K/IQ4_NL) and the r514 K-quant gfx1151 arm pinned
`GGML_CUDA_MMQ_FEW_WMMA=0`.

**Why the arm is deleted, not defaulted off or extended.**  The uniform extension (lowering the RDNA3_5 minima to 1)
makes the probe width-pure (PASS maxdiff 0 on both K-quant models) but the WMMA kernel computes an eight-column tile
even at W=1: `test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'` n=1 goes ~52 -> ~103 µs on the 27B shapes and
`llama-bench` tg64 on `Qwen3.8-27B-UD-Q4_K_XL` drops **7.25 -> 5.39 t/s** (~25 %).  A 2x decode loss is not repaid by
the n=8 verify win (invariant 5).  So the RDNA WMMA arm is deleted outright, no tombstone and no env override:
`mmq-few.cu`'s `AMD_WMMA_AVAILABLE` body, `mul_mat_q_few_wmma` kernel, launchers, `mmq_few_wmma_ncols_range`,
`mmq_few_use_wmma` and the three dispatch branches; `quantize.cu`/`quantize.cuh`'s `wmma` template arms,
`quantize_mmq_few_wmma_q8_1_cuda` and `MMQ_FEW_WMMA_*` constants/layout; and the `GGML_CUDA_MMQ_FEW_WMMA` variable
(a leftover export is ignored).  On AMD `ggml_cuda_mmq_few_min_ncols()` now returns 0 at the `ampere_mma_available`
gate, so the band is the delivery's uniform MMVQ/MMQ family.  NVIDIA's non-WMMA few-row MMQ and the MUSA stub are
untouched; the 60 model-shape `MUL_MAT` cases stay as generic op coverage.

**Where it landed / trees.**  Block `0007` only; its `mmq-few.cu` added-line count falls 32 -> 1 because the block now
deletes upstream's arm rather than adding the policy override, and the env var retires — both are decision rows in
`patches/FILE-SET-RETIREMENTS.tsv` for the r530 transition.  `release.json` re-derived to `v19-8e821c729-r531`
(deterministic tip `62f686e9c`, tree `efa0f4585c9a535b1a337433cf417014ceb2c4a4`); optional `0100` re-cut on the new
default tree (sha256 `5b69a9954b19ef0d04b9e44b6689ecfa3b9886938114d84e3793da3b67491c27`, tree
`38085ddd37d58b3e52e2f7304b1288957cd45342`).

**Validated on all three architectures on the applied r531 tree** (remote trees built, tested, then restored clean):
- **gfx1151** (local 8060S): unpinned width probe **PASS maxdiff 0** on `Qwen3.6-27B-Q6_K` and
  `Qwen3.8-27B-UD-Q4_K_XL` (a retired `GGML_CUDA_MMQ_FEW_WMMA=1` is ignored and stays PASS); `MUL_MAT`
  q4_K/q5_K/q6_K/iq4_nl **449/449**; MTP `draft-mtp n_max 7` on 27B `UD-Q4_K_XL` **24.3 -> 26.8-26.9 t/s**
  arm-on -> deleted (Qwen3.6-27B Q6_K MTP neutral 14.7 vs 15.0).
- **gfx1100** (`fingon`, RX 7900 XTX): width probe `Qwen3.8-27B-UD-Q4_K_M` **PASS maxdiff 0** (retired env ignored:
  PASS), `MUL_MAT` **449/449**.
- **gfx1201** (`radix` / 192.168.50.105, R9700): width probe `Qwen3.8-27B-Q6_K` **PASS maxdiff 0** (retired env
  ignored: PASS), `MUL_MAT` **449/449**.

**Gates on tree `efa0f4585c9a535b1a337433cf417014ceb2c4a4` / optional tree
`38085ddd37d58b3e52e2f7304b1288957cd45342`, gfx1151, ROCm 10.2.**  `validate-set.sh` OK (strict apply/tree, optional
strict apply/tree, rung reconciliation 0 unexplained / 2 explained retirement rows, closure 11 = baseline, block
syntax 76 = baseline, credit 0 debt (144 rows), Windows portability/system-header/hygiene OK); whole-set `all` build
clean; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` ok;
`check-windows-paths.sh` safe (6300 paths); `gate-optional-build.sh` gate 47 PASS on optional tree (all, 16/16
shlibs); coherence `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` 0.000000 / 99.990 % PASS; GPU-fault
scan clean.  `GREEDY-PURITY.md` carries no reference to the removed exception; the history is here and in
`DIAGNOSTIC.md` §34.2 / `INVARIANTS.md` r531 / `benchmarks/2026-12-15-few-row-wmma-removed.md`.  Files touched:
`patches/0007...`, `rdna-boosts-all.patch`, `release.json`, `patches/FILE-SET-RETIREMENTS.tsv`, `patches/README.md`,
`optional/two-lane-prefill/*`, `DIAGNOSTIC.md`, `ENVIRONMENT.md`, `INVARIANTS.md`, `GREEDY-PURITY.md` (cleanup),
`benchmarks/2026-12-15-few-row-wmma-removed.md`.

## 261215.006 (r530) -- the release actions: tag `v19-8e821c729-r530`, delivery push, fork re-cut (tip `b694b6ded`, tree `f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r530` (tag object `65f0892578a2127d1f91c6d658c8fe1cccad71e1`,
pointing at `c772e82a`) on delivery `main`, pushed to `origin`; the GitHub `Release patch set` workflow completed
success and created the release `v19-8e821c729-r530`.  The fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f`, tip `b694b6deddea1b180274907b7952f6febe69cc5a`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100`
tree on the new default is `b4bf0a2971eb7b142d77b93cf9e5db76368a021d` (sha256
`9bba6661966a41c89005eb8c742ff3e033e2bd05f2940a1b3a731b3fdc2bb56e`).  The `radiance` watcher polls for the tag
and builds the ROCm 10.2 images off-host (it was still on the r529 build when r530 was pushed, so r530 is
queued); `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.005 on the same tree
`f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6296 paths,
`test-backend-ops` MUL_MAT IQ4_NL 97/97 default and `MIN_T=16`, MUL_MAT_FUSION iq4_nl 1/1, Q8_0 127/127,
MUL_MAT_ID 1527/1527; IQ4_NL point KLD 0.000000 / 100.000 %, fused chain 0.000001 / 100.000 %; `gate-mmb-fp8
--skip-kld` PASS, `gate-mmb-i8 --skip-kld` PASS 14/0/4; coherence 111 chars sha=`7e6229b260f6`; canonical
`gate-prefill-logits` 0.000000 / 100.000 %; `gate-optional-build` gate 47 PASS on optional tree
`b4bf0a2971eb7b142d77b93cf9e5db76368a021d`, gfx1100/gfx1151 compile + runtime inert, GPU-fault scan clean), so
the refresh owed the re-cut, the `.tree`/`.tip` equality and the push: the re-cut applied all 20 patches strictly
at `8e821c729`, matched tree `f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f` / tip `b694b6ded`, and pushed to the
personal fork only.  Gate evidence recorded on both trees in the ledger.  PR #528 was answered with the
assessment (accepted, with the tall-weight and non-RDNA4 census scope notes), folded, and closed.

## 261215.005 (r530) -- PR #528 folded: the RDNA4 exact per-32 `Q8_1 x IQ4_NL` INT8-WMMA dense prefill becomes the default (block `0006`)

**What landed.**  Contributor PR #528 (`@zhq445078388`, register in `CONTRIBUTORS.md`) adds the default-on
RDNA4 exact per-32 `Q8_1 x IQ4_NL` INT8-WMMA dense prefill and fused dense `gate+up+SwiGLU` in `mmb.cu`
(block `0006` only): `mmb_iq4nl_exact_gemm_kernel<128,128>` / `<64,64>` and `mmb_iq4nl_exact_glu_kernel` read
the native 18-byte `block_iq4_nl`, unpack `kvalues_iq4nl[16]` through 3x `v_perm_b32` into signed int8, and run
`v_wmma_i32_16x16x16_iu8` against PR #501's exact per-32 `Q8_1` activation quantizer/cache, accumulating with
`fmaf((float) iacc * dA, dB, acc)`.  Admission `IQ4_NL`, `M >= 16`, `K >= 64` and `K % 64 == 0`,
`T >= GGML_CUDA_MMB_IQ4NL_I8_MIN_T` (128), contiguous, non-compute weight buffer, 4-byte-aligned data; RDNA4
only.  It intercepts ahead of the RDNA4 `mmb_tall_shape` 7-bit BF16 path (an IQ4_NL GDN gate projection
M=48 K=5120 T>=2048 read mean KLD `0.016157` / max KLD `19.05` against stock MMQ on the contributor's
15.01 GiB all-IQ4_NL requant).  Knobs: `GGML_CUDA_MMB_IQ4NL_I8` (default 1; `=0` restores stock MMQ),
`GGML_CUDA_MMB_IQ4NL_I8_GLU` (default 1), `GGML_CUDA_MMB_IQ4NL_I8_MIN_T` (default 128); census
`MMB_IQ4NL_CENSUS` under `GGML_CUDA_MMB_LOG=1`; subordinate to `GGML_CUDA_MMB=0` and the opt-in `MMB_I8=1` /
`MMB_FP8=1` arms.

**Assessment and claim accuracy.**  The submitted code needed **no functional correction** and its core claims
reproduce on gfx1201 / ROCm 10.2: IQ4_NL point (`Qwen3.8-27B-IQ4_NL`, ctx 512 / chunks 10 / `-ub 512`)
mean KLD **0.000000 / 100.000 %** against `GGML_CUDA_MMB_IQ4NL_I8=0` (base PPL 7.4023, base sha256
`109c7b14...`), fused-vs-unfused chain **0.000001 / 100.000 %** (chunks 4, against `_GLU=0`), one greedy hash
`171 chars sha=c04477909872` across default / `_IQ4NL_I8=0` / `_GLU=0` / `MMB=0`, `test-backend-ops`
`MUL_MAT type_a=iq4_nl` **93/93** default and **93/93** at `MIN_T=16` (`dense_128=2 dense_64=7` as submitted),
`MUL_MAT_FUSION iq4_nl` **1/1**, `MUL_MAT Q8_0` **127/127**, `llama-bench` pp512/pp2048/pp4096 **+4.5 %** on
the standard 27B IQ4_NL file (their all-IQ4_NL requant measured +9.7..11.2 %), gfx1100/gfx1151 `mmb.cu`
compile clean and runtime inert (default text == `_IQ4NL_I8=0`).  Three scope notes are recorded rather than
treated as defects: (1) the tall-shape BF16 regression needs an IQ4_NL `ssm_alpha`/`ssm_beta` -- the local
standard 16.24 GiB `Qwen3.8-27B-IQ4_NL` keeps those weights F32, so r529 default vs `MMB=0` at
`-c 2048 --chunks 4 -ub 2048` reads `0.000000 / 100.000 %` (base PPL 6.2448) and the `0.016157` row is the
contributor's 15.01 GiB requant's; the mechanism is real in the code and the exact predicate is checked ahead
of the tall path.  (2) `M >= 16` matches `tall_min_m=16`, so an M=4 HC-inject shape stays on its pre-existing
path and the census names it `shape(m_lt_16)` when `MIN_T` is lowered.  (3) `MMB_IQ4NL_CENSUS` is silent on a
long prompt on gfx1100/gfx1151 (generic non-RDNA4 MMB handles it there) but a prompt in `[128, mmb_min_t)`
prints the `non_rdna4` fallback line, exactly as `MMB_Q80_CENSUS` does.

**What the fold added.**  The submission's only test addition was one `MUL_MAT_FUSION iq4_nl` case; at the
default `min_t=128` the pre-existing IQ4_NL eval cases never reached the dense kernels (`gemms=0`), so the fold
adds four `MUL_MAT type_a=iq4_nl` cases that reach both tiles at the default: `m=48,n=257,k=320` and
`m=193,n=257,k=320` (`<64,64>`, partial M/T), `m=128,n=128,k=64` (aligned minimum) and `m=1024,n=1024,k=64`
(`<128,128>`, 64 workgroups past `nsm*2`).  Result: **97/97** default (`gemms=4 dense_128=1 dense_64=3`) and
**97/97** at `MIN_T=16` (`gemms=13 dense_128=3 dense_64=10`, `fallback=2` with `m_lt_16=1,k_not_mult=1`).  Docs
added: `ENVIRONMENT.md` §10.6, `DIAGNOSTIC.md` §10.7, `patches/README.md` 261215.005 + block `0006`,
`INVARIANTS.md` r530, `CONTRIBUTORS.md` PR #528, benchmark record, archived submission.

**Where it landed / trees.**  Block `0006` only (blocks `0007`-`0300` replayed strictly; closure 11, block
syntax 76 unchanged); optional `0100` re-cut on the new default tree: sha256
`9bba6661966a41c89005eb8c742ff3e033e2bd05f2940a1b3a731b3fdc2bb56e`, tree
`b4bf0a2971eb7b142d77b93cf9e5db76368a021d`.  `release.json` re-derived to `v19-8e821c729-r530` (deterministic
tip `b694b6ded`, tree `f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f`).  Submission archived at
`archive/work/fix-pr492-pr497-iq4nl-exact-i8-r527/` (README, `.AS-SUBMITTED`, RESOLUTION).

**Gates on tree `f3f4a34bb6d65ea3b6379dc5de8171b336e8f00f` / optional tree
`b4bf0a2971eb7b142d77b93cf9e5db76368a021d`, gfx1201, ROCm 10.2.**  `validate-set.sh` **OK** (strict apply/tree,
optional strict apply/tree, rung reconciliation **0 unexplained / 0 new**, closure **11** = baseline, block
syntax **76** = baseline, credit 0 debt 144 rows, Windows portability/system headers/hygiene OK); whole-set
`all` build clean; `check-shlib-symbols.sh` **16/16**; `check-offline-tests.sh` PASS (4 environment-exempt);
`check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6296 paths); `gate-optional-build.sh` (gate 47) **PASS**
on optional tree `b4bf0a2971eb7b142d77b93cf9e5db76368a021d` (`all`, 16/16 shlibs); coherence `111 chars
sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; IQ4_NL point **0.000000 /
100.000 %** and fused chain **0.000001 / 100.000 %**; `test-backend-ops MUL_MAT IQ4_NL` **97/97** default and
**97/97** `MIN_T=16`, `MUL_MAT_FUSION iq4_nl` 1/1, `MUL_MAT Q8_0` 127/127, `MUL_MAT_ID` 1527/1527;
`gate-mmb-fp8.sh --skip-kld` PASS (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191 glu_pairs=189`);
`gate-mmb-i8.sh --skip-kld` PASS 14/0/4 (default `sha=f89b858b7fbd`, `I8=1` `gemms=397 glu_pairs=63`);
gfx1100/gfx1151 compile clean + runtime inert (default text == `_IQ4NL_I8=0` on both); GPU-fault scan clean.
The contributor's Windows/gfx1201 arms remain theirs.  Gate evidence recorded on both trees.

Record: `patches/README.md` (261215.005 amendment + block `0006`), `INVARIANTS.md` r530, `CONTRIBUTORS.md`
(PR #528), `ENVIRONMENT.md` §10.6, `DIAGNOSTIC.md` §10.7, `benchmarks/2026-12-15-pr528-iq4nl-i8-dense.md`,
`optional/two-lane-prefill/README.md`, `archive/work/fix-pr492-pr497-iq4nl-exact-i8-r527/`.

## 261215.004 (r529) -- the release actions: tag `v19-8e821c729-r529`, delivery push, fork re-cut (tip `b1c7b1856`, tree `089a3b37dc5301`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r529` (tag object `5c160a1c`, pointing at
`1dfef44c`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`089a3b37dc5301bdb0f72b0defb4d48b3962ce9d`, tip `b1c7b18564e469abc281ad2c1985c6215b3b71a8`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100`
tree on the new default is `d10796193322d81b78de5fb61830f72b0af49cdd` (sha256
`9af08b9c51c8efe6d8452b4f4cec1d182ff5a30c34b798ced97218c57c363457`).  The `radiance` watcher polls for the tag
and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.003 on the same tree
`089a3b37dc5301bdb0f72b0defb4d48b3962ce9d` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6293 paths,
`gate-mmb-fp8 --skip-kld` PASS, `gate-mmb-i8 --skip-kld` PASS 14/0/4, `test-backend-ops` MUL_MAT_ID 1527/1527 /
MUL_MAT Q8_0 127/127 / Q4_K MMB_I8 159/159 / MMB_FP8 158/159 (expected NMSE), coherence 111 chars
sha=`7e6229b260f6`, canonical `gate-prefill-logits` 0.000000 / 100.000 %, `gate-optional-build` gate 47 PASS on
optional tree `d10796193322d81b78de5fb61830f72b0af49cdd`, gfx1100/gfx1151 single-TU compiles clean, GPU-fault
scan clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the push: the re-cut applied all 20
patches strictly at `8e821c729`, matched tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d` / tip `b1c7b1856`, and
pushed to the personal fork only.  Gate evidence recorded on that tree and optional tree in the ledger.  PR #527
was answered with the assessment (including the claim-2 overstatement note), folded, and closed.

## 261215.003 (r529) -- PR #527 folded: key and capacity fixes for the RDNA4 quantized dense activation caches (block `0006`)

**What landed.**  Contributor PR #527 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) fixes three defects
in the per-context activation cache shared by `mmb_fp8_activation` / `mmb_i8_activation` /
`mmb_q80_i8_activation` (block `0006`): `mmb_fp8_act_entry` now keys the list on `(root, data, K, T, kind)`
instead of `(root, data, n_bytes)`, so a reshaped view with the same `T*K` product (the same `total_bytes` and
`scale_off`) or another converter's entry cannot hit a stale conversion; it carries `cap_bytes` so reusing a
larger pool buffer preserves its original recorded capacity instead of shrinking it to the reused tensor size;
and `mmb_fp8_act_root()` walks a `view_src` chain to the root.  `+55 / -16` in `ggml/src/ggml-cuda/mmb.cu`, no
arithmetic change, no new knob.

**Assessment and accuracy.**  Claims 1 (cache key collision) and 3 (LRU capacity shrinkage) reproduce as
structural defects from the code and are fixed correctly: the shared list is keyed only on
`(root, data, n_bytes)` while `total_bytes`/`scale_off` depend on `T*K` alone, and a reused buffer was re-pushed
with the smaller `total_bytes`.  Claim 2 (nested `view_src` chain) is **overstated**: `ggml_new_tensor_impl()`
flattens a view of a view to the root at creation, so the premise is not a reachable bug through normal graph
views; the `while (r && r->view_src)` helper is harmless defence-in-depth and matches the GDN/dsv4 sites, so it
is kept and the record says so.  The submission's patch applies cleanly to the r528 tree; its own base/tree
claims are consistent and its Windows/gfx1201 arms remain theirs.

**Where it landed / trees.**  Folded into block `0006` only (blocks `0007`-`0300` replayed strictly, closure 11,
block syntax 76 unchanged), with a PR #527 paragraph in the block commit.  Optional `0100` re-cut on the new
default tree: sha256 `9af08b9c51c8efe6d8452b4f4cec1d182ff5a30c34b798ced97218c57c363457`, tree
`d10796193322d81b78de5fb61830f72b0af49cdd`.  `release.json` re-derived to `v19-8e821c729-r529` (deterministic tip
`b1c7b1856`, tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d`).  Submission archived at
`archive/work/fix-pr488-pr497-pr501-act-cache-r527/` (README, `.AS-SUBMITTED`, RESOLUTION).

**Gates on tree `089a3b37dc5301bdb0f72b0defb4d48b3962ce9d` / optional tree
`d10796193322d81b78de5fb61830f72b0af49cdd`, gfx1201, ROCm 10.2.**  `validate-set.sh` **OK** (strict apply/tree,
optional strict apply/tree, rung reconciliation **0 unexplained / 0 new**, closure **11** = baseline, block syntax
**76** = baseline, credit 0 debt 142 rows, Windows portability/system headers/hygiene OK); whole-set `all` build
clean; `check-shlib-symbols.sh` **16/16**; `check-offline-tests.sh` PASS (4 environment-exempt);
`check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6293 paths); `gate-optional-build.sh` (gate 47) **PASS**
on optional tree `d10796193322d81b78de5fb61830f72b0af49cdd` (`all`, 16/16 shlibs); coherence `111 chars
sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-backend-ops -o MUL_MAT_ID`
**1527/1527**, `-o MUL_MAT -p type_a=q8_0` **127/127**, `-p type_a=q4_K` `MMB_I8=1` **159/159** (census
`gemms=1 dense=1(q4k=1) act_cvt=1`) and `MMB_FP8=1` **158/159** (expected E4M3 NMSE `0.001336 > 0.0005`, census
`gemms=1`); `gate-mmb-fp8.sh --skip-kld` **PASS** (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191
glu_pairs=189 act_cvt=762 act_hit=240`, `MMB=0` restore, 2/2 and 3/3-rank census, short prompt inert);
`gate-mmb-i8.sh --skip-kld` **PASS** (14 passed / 0 failed / 4 skipped; default `sha=f89b858b7fbd`, `I8=1`
`gemms=397 glu_pairs=63 act_cvt=254 act_hit=80`, multi-GPU text identity, short prompt inert); gfx1100 and
gfx1151 single-TU compiles of `mmb.cu` clean (0 warnings); GPU-fault scan clean.  The contributor's
Windows/gfx1201 arms remain theirs; the gates' non-RDNA4 runtime arms remain skipped on this gfx1201 box (the
changed code is RDNA4-gated and compiles clean for both other arches).  Gate evidence recorded on both trees.

Record: `patches/README.md` (261215.003 amendment), `INVARIANTS.md` r529, `CONTRIBUTORS.md` (PR #527),
`optional/two-lane-prefill/README.md`, `archive/work/fix-pr488-pr497-pr501-act-cache-r527/`.

## 261215.002 (r528) -- the release actions: tag `v19-8e821c729-r528`, delivery push, fork re-cut (tip `aaf5f0e64`, tree `b86a93f3a3385`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r528` (tag object `c512e737`, pointing at
`a2755657`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`b86a93f3a3385b60e1a1de45e2f3781c08392f52`, tip `aaf5f0e64c02075f2e9ce30064351931b0d25615`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100`
tree on the new default is `0006c9ceef9f24698e34a8a147822120b3f898c8` (sha256
`305a2ea50b1009a9c72bd1846e98f3d930b43e7b4d2cfc81937f2829dd006cfa`).  The `radiance` watcher polls for the tag
and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261215.001 on the same tree
`b86a93f3a3385b60e1a1de45e2f3781c08392f52` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6289 paths,
`gate-mmb-fp8 --skip-kld` PASS, `gate-mmb-i8 --skip-kld` PASS 14/0/4, `test-backend-ops` MUL_MAT_ID 1527/1527 /
MUL_MAT Q8_0 127/127 / Q4_K MMB_I8 159/159 / MMB_FP8 158/159 (expected NMSE), coherence 111 chars
sha=`7e6229b260f6`, canonical `gate-prefill-logits` 0.000000 / 100.000 %, `gate-optional-build` gate 47 PASS on
optional tree `0006c9ceef9f24698e34a8a147822120b3f898c8`, gfx1100/gfx1151 single-TU compiles clean, GPU-fault
scan clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the push: the re-cut applied all 20
patches strictly at `8e821c729`, matched tree `b86a93f3a3385b60e1a1de45e2f3781c08392f52` / tip `aaf5f0e64`, and
pushed to the personal fork only.  Gate evidence recorded on that tree and optional tree in the ledger.  PR #526
was answered with the assessment and the two guard-width corrections, then closed as folded.

## 261215.001 (r528) -- PR #526 folded: explicit pointer-alignment guards for the RDNA4 MoE and MMB predicates (block `0006`)

**What landed.**  Contributor PR #526 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) adds explicit
base-pointer alignment guards to the delivery's RDNA4 MMB and routed-expert admission predicates so a misaligned
view falls back to MMQ instead of issuing an unaligned vector load: `mmb_fp8_supported_mm()` /
`mmb_i8_supported_mm()` check `src0->data` against the layout's vector width (16 B Q4_K/Q5_K, 4 B
IQ4_XS/Q8_0/IQ4_NL, 2 B Q6_K for FP8; 8 B Q4_K/Q5_K/IQ4_XS, 2 B Q6_K/Q8_0/IQ4_NL for I8), `src1->data` 16 B
(the float4 activation conversion) and `dst->data` 4 B; `mmb_q80_i8_supported_mm()` makes its existing 4 B
`src0->data` check null-safe and adds the 4 B `src1`/`dst` checks.  `mkqf_glu_shape_ok()` / `mkqf_mul_mat_id()`
check `src1->data` 16 B (float4), the weight base/row/expert strides (16 B Q4_K/Q5_K `const int4 *`, 2 B
Q6_K/IQ/Q2_0 `__builtin_assume_aligned(b, 2)`) and `dst`/`glu_dst` 16 B (the float4 write-back).  Aligned GGUF
weights and pool activations are unchanged; a misaligned view is declined and MMQ serves the op.

**Assessment and corrections.**  The submission's own patch sha256 (`f1b3273152...`), its r527 patched tree
(`0cf55bed0c...`), and the auditor's premise reproduce here; the audit found no silent default-on precision
defect in the earlier folds.  Two guard widths in the submission were narrower than the kernels they guard and
were corrected in the fold (recorded in `INVARIANTS.md` r528): (1) `mmb_fp8_supported_mm()` checked `src1->data`
at 4 B while `mmb_cvt_f32_fp8_row_{1,2}pass_kernel` read it as `const float4 *` (16 B) — the fold checks 16 B;
(2) `mkqf_mul_mat_id()` / `mkqf_glu_shape_ok()` checked `dst`/`glu_dst` at 4 B while the write-back takes a
`float4` store whenever `(stride_col_dst | i0) & 3 == 0` (stride and row offset only, not the base pointer), so a
4-aligned base would still issue a misaligned store — the fold checks 16 B.  The submission's prose kernel names
(`mmb_i8_fwht_act_kernel`, `mkqf_f32_to_f16_*`) are the tree's `mmb_i8_cvt_f32_fwht256_kernel`,
`mmb_cvt_f32_fp8_row_*`, `mkqf_rows_to_f16` / `mkqf_flat_to_f16`.  The contributor's Windows/gfx1201 arms remain
theirs.

**Where it landed / trees.**  Both files' MMB and routed-expert code lives in block `0006`; the block commit
carries the guards and a PR #526 message paragraph, blocks `0007`-`0300` replayed strictly, no new block,
closure 11, block syntax 76.  Optional `0100` re-cut on the new default tree: sha256
`305a2ea50b1009a9c72bd1846e98f3d930b43e7b4d2cfc81937f2829dd006cfa`, tree
`0006c9ceef9f24698e34a8a147822120b3f898c8`.  `release.json` re-derived to `v19-8e821c729-r528`
(deterministic tip `aaf5f0e64`, tree `b86a93f3a3385b60e1a1de45e2f3781c08392f52`).  Submission archived at
`archive/work/rdna4-align-guards-r527/` (README, `.AS-SUBMITTED`, RESOLUTION).

**Gates on tree `b86a93f3a3385b60e1a1de45e2f3781c08392f52` / optional tree
`0006c9ceef9f24698e34a8a147822120b3f898c8`, gfx1201, ROCm 10.2.**  `validate-set.sh` **OK** (strict apply/tree,
optional strict apply/tree, rung reconciliation **0 unexplained / 0 new**, closure **11** = baseline, block syntax
**76** = baseline, credit 0 debt 142 rows, Windows portability/system headers/tree hygiene OK); whole-set `all`
build clean; `check-shlib-symbols.sh` **16/16**; `check-offline-tests.sh` PASS (4 environment-exempt);
`check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6289 paths); `gate-optional-build.sh` (gate 47) **PASS**
on optional tree `0006c9ceef9f24698e34a8a147822120b3f898c8` (`all`, 16/16 shlibs); coherence `111 chars
sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-backend-ops -o MUL_MAT_ID`
**1527/1527**, `-o MUL_MAT -p type_a=q8_0` **127/127**, `-p type_a=q4_K` `MMB_I8=1` **159/159** (census
`gemms=1 dense=1(q4k=1)`) and `MMB_FP8=1` **158/159** (expected E4M3 NMSE `0.001336 > 0.0005`, census `gemms=1`);
`gate-mmb-fp8.sh --skip-kld` **PASS** (default `108 chars sha=97799798a6b1`, `FP8=1` `gemms=1191 glu_pairs=189`,
`MMB=0` restore, 2/2 and 3/3-rank census, short prompt inert); `gate-mmb-i8.sh --skip-kld` **PASS** (14 passed /
0 failed / 4 skipped; default `sha=f89b858b7fbd`, `I8=1` `gemms=397 glu_pairs=63`, multi-GPU text identity, short
prompt inert); Qwen3.6-35B-A3B-UD-Q4_K_M prefill text `73 chars sha=86b7f9b5aa80` twice with
`MOE_KQ_CENSUS int8=0 ... f16=156 f16_declined=0 f16_glu=78`; gfx1100/gfx1151 single-TU compiles of both changed
TUs clean; GPU-fault scan clean.  Gate evidence recorded on both trees.

Record: `patches/README.md` (261215.001 amendment), `INVARIANTS.md` r528, `CONTRIBUTORS.md` (PR #526),
`optional/two-lane-prefill/README.md`, `archive/work/rdna4-align-guards-r527/`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
