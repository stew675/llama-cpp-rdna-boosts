# PR #576: rejected for promotion as submitted (WIP ngram-v2 drafter + deep replay rollback + test-reference fix)

The submission (`wip/ngram-v2-replay-r573/` in PR #576, `@katalystnord`, base r573) adds four WIP patches:
ngram-v2 (port of rdna-lab D169), deep replay rollback behind `LLAMA_NGRAM_V2_REPLAY=1`, and two patches
that fix the reference width in `test-recurrent-state-depth`.  All four apply cleanly (sequential
`git am -3 --whitespace=error`) on the current release tree `v20-c4b6890f8-r578` (base `c4b6890f8`, fork
tree `fe15904dd`), and the whole-set `all` build is rc 0 on gfx1201 / ROCm 10.2.  It was assessed on r578
and **not accepted for release promotion as submitted**.  Reply posted at
[`#issuecomment-7877298858`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/576#issuecomment-7877298858);
PR closed 2026-12-19.

## What was accurate and reproduced

* **The `test-recurrent-state-depth` reference-width diagnosis is accurate.**  On r578, Qwen3.8-27B
  GSQ-RCO IQ3_S (`-ngl 99 -c 512`, one gfx1201) the default gate fails with exactly **64** Phase-A
  failures at `n_rs_seq` 8..15, e.g. `n_rs_seq=8 rollback=1 max diff=0.176763`, matching the PR's
  table.  With patches 0003/0004 applied the default gate is **PASS (0 failures)**.
* **The deep sweep reproduces.**  `LLAMA_TEST_RS_DEPTHS=63` ran all 126 Phase-A cases plus Phase D in
  7m21s and read **PASS (0 failures)**, saved-state size **153.08..367.30 MiB** (the PR's ~150 vs 367
  claim).  Additional local arms not in the submission also passed: Qwen4-35B-A3B UD-IQ4_XS on 3
  devices `-sm layer` at depth 63 (`LLAMA_TEST_RS_ROLLBACKS=1,63`, state 64.80..170.27 MiB, covering
  the PLE history live ranges) and the 27B on 2 devices `-sm tensor` at depth 16 (state
  207.36..208.30 MiB, whole-row path).  Patches 0003/0004 are a sound test fix and could be submitted
  separately as a promotion candidate.
* **With `ngram-v2` selected and the replay switch unset, greedy text was unchanged** on the local
  prompts (`prompts/reasoning.txt`, n=256, seed 42 temp 0: plain 1614 chars `f05c07fcc8f8` ==
  ngram-v2-off `f05c07fcc8f8`).

## Why it was rejected for promotion

1. **The greedy-text claim for `LLAMA_NGRAM_V2_REPLAY=1` is inaccurate, and the stated mechanism is
   wrong.**  The README says "With replay on, 3 of 4 prompts give r571's text; the code prompt differs",
   and the last paragraph attributes this to "a verify wider than 32 rows flips a near-tie through the
   BF16 paths above".  On r578 / gfx1201, Qwen3.8-27B GSQ-RCO IQ3_S, `prompts/reasoning.txt`, n=128,
   seed 42 temp 0, with **zero drafts**:
   * `--spec-type ngram-v2 --spec-ngram-v2-n-match 256` (so the drafter cannot match), `-lv 4` reports
     `#calls(b,g,a) = 1 126 0, #gen drafts = 0`, yet `LLAMA_NGRAM_V2_REPLAY=1` changes the generated
     text from 1040 chars `8253282a6bce` (replay unset) to 1025 chars `e27482757c80`.
   * The divergence starts between generated token 64 and 72.  Scanning `--spec-ngram-v2-n-max` with
     `n_match=256` finds the boundary between `n_max=40` (text identical to plain) and `n_max=44`
     (changed): the server's first prompt chunk is **42 tokens**, and once `n_rs_seq + 1 >= 42` that
     prefill chunk is a `keep` ubatch (`rs_replay_keep`) and takes the **sequential GDN kernel**
     instead of the chunked kernel.  There is no draft and no verify batch at all.
   * With actual drafts at n=256 the same effect appears: plain / ngram-v2-off is `f05c07fcc8f8`;
     replay-on is `a7c3cbdba13d`; `--spec-ngram-v2-n-max 7` replay-on is identical to plain
     (`f05c07fcc8f8`).  `--spec-type ngram-mod` with `LLAMA_NGRAM_V2_REPLAY=1` also raised `n_rs_seq`
     to 64 and read the same changed `a7c3cbdba13d`.
   So the switch changes the target's arithmetic for any ubatch of 2..`n_rs_seq + 1` tokens (including
   ordinary prefill tail chunks) even when the n-gram drafter never drafts, not only for verify batches
   wider than 32 rows.  This contradicts the existing `common.h` note that `n_rs_seq > 0` is not
   neutral and that a config which cannot draft must keep the plain decode path (r378/issue #400), and
   it means the README must describe the real trade: memory 163 -> 367 MiB on the 27B and a different
   GDN arithmetic on keep-sized ubatches.

2. **WIP-only packaging, missing promotion records, default-policy gap.**  The PR adds only files under
   `wip/` and no `wip/CAMPAIGNS.md` row.  For promotion:
   * fold into the blocks it names (`0013` drafter, `0005`/`0012` replay/state, `0000` test) with
     `patches/README.md`, `INVARIANTS.md`, `WORKLOG.md` and the archive record;
   * `LLAMA_NGRAM_V2_REPLAY=1` is opt-in default-off, while the policy requires a beneficial feature to
     be default-on with a kill switch, or a documented known-risky/tuning justification.  Here the
     submission itself reports ~-30 % on Qwen4-35B-A3B `-ncmoe 12` / MTP n3 at normal acceptance, and
     the replay path changes greedy text even with zero drafts; the default-on/off decision is the
     maintainer's and must be recorded;
   * new environment variables `LLAMA_NGRAM_V2_REPLAY`, `LLAMA_NGRAM_V2_REANCHOR`,
     `LLAMA_NGRAM_V2_TRACE`, `LLAMA_TEST_RS_DEPTHS`, `LLAMA_TEST_RS_ROLLBACKS`,
     `LLAMA_TEST_RS_EXACT_BAND` are in neither `ENVIRONMENT.md` nor `DIAGNOSTIC.md`;
   * new options `--spec-type ...,ngram-v2`, `--spec-ngram-v2-n-match`, `--spec-ngram-v2-n-max` are not
     in `docs/speculative.md`, and the generated docs (`tools/cli/README.md`,
     `tools/completion/README.md`, `tools/server/README.md`) are not regenerated, so
     `check-gen-docs.sh` would fail after a fold;
   * credit and licence records are missing: the ported code is MIT from rdna-lab (Chris,
     `@MrLordCat`), patches carry `Co-authored-by: Chris` but there is no `CONTRIBUTORS.md` row and no
     shipped MIT licence/NOTICE attribution (compare `third_party/radiance/` for the Apache-2.0 case).

3. **Verification is thin for a promotion.**  The submission measured one gfx1201 RX 9070 and one dense
   27B IQ3_S model; patch 0002's commit message says "Not run here: built and tested on no GPU; a CPU
   syntax check of the changed C++ files only."  There are no gfx1100/gfx1151 arms, no multi-device
   `-sm tensor`/`-sm layer` state/replay arms, no qwen4exp/qwen35moe/KDA arms (PLE history and live
   state ranges), no server arm that saves/restores state with pending tokens, no MTP four-axis
   protocol, no `llama-batched-bench -npl 1,4,8`, and no prefill-logit gate for the changed GDN/conv
   path.  The test patches also hardcode kernel-switch bands `{8, 32}` tuned on gfx1201; they need the
   gfx1100/gfx1151 arms to confirm the same boundary there.
   The deep state format also has a cross-split limitation that needs a decision/documentation: for
   `n_rs_seq > 15`, a non-meta writer writes live-range rows, and `state_read_data` refuses that form in
   a context whose tensor is on the meta buffer (`-sm tensor`).  Saved states at depth > 15 therefore
   do not load between a `-sm layer`/single-GPU writer and a `-sm tensor` reader.

## Update 261219.032: PR reopened for revision

After the maintainer reopened PR #576, a follow-up comment (`#issuecomment-7879905535`) laid out the repair path: split the test-reference fix into its own promotion PR; keep the feature as WIP with `wip/CAMPAIGNS.md` or pursue promotion with the corrected README, docs/catalogue rows, regenerated generated docs, `CONTRIBUTORS.md`/MIT attribution, default-policy decision, and the full gfx1201/gfx1100/gfx1151 gate set.  The technical clarification: r578 already uses the replay engine for model drafters up to the 15-token clamp; model-free n-gram drafters do not raise `n_rs_seq`, so long n-gram drafts currently fall back to the server host-checkpoint path, and the PR's `n_rs_seq_replay` extends the existing device replay path to them.  The stale comments in `src/llama-cparams.h`/`src/llama-graph.h` claiming replay is off by default are noted for separate cleanup.

## What a revived submission would need

* Correct the `LLAMA_NGRAM_V2_REPLAY` README claims: state that arming it raises the target's
  `n_rs_seq` and changes the GDN arithmetic on every ubatch of 2..`n_rs_seq + 1` tokens, including with
  zero drafts; re-measure and report text movement with and without drafts, and include the Qwen4
  host-expert arm honestly.
* If kept as WIP: add the `wip/CAMPAIGNS.md` row and corrected README (the test-reference fix can be
  split out and proposed for promotion on its own).
* For promotion: add docs/catalogues (`ENVIRONMENT.md` / `DIAGNOSTIC.md`, `docs/speculative.md`,
  regenerated CLI/server/completion docs), credit (`CONTRIBUTORS.md`) and MIT attribution, decide and
  record default-on/kill-switch policy, fold into the target blocks, and run the promotion gates:
  `validate-set.sh`, whole-set build, `check-offline-tests.sh`, `check-gen-docs.sh`,
  `check-shlib-symbols.sh`, same-seed text matrix, prefill-logit gate, MTP four-axis,
  `llama-batched-bench -npl 1,4,8`, multi-device and gfx1100/gfx1151 arms, and a server
  state-save/restore arm.
