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

## 261219.037 (wip) -- v0.2 design overview posted to PR #572; implementation after today's fresh upstream rebase

Posted the v0.2 design overview as a reply on contributor PR #572
([`#issuecomment-7887095028`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/572#issuecomment-7887095028)):
separated `--load-mode` transport, `--lazy-mode` policy, `--lazy-size` capacity and `--lazy-threshold` auto
cutoff; `off`/auto-below bypass the manager as ordinary tensors; bounded manager is the row-granular
`ple-residency` design with uncached `--load-mode` reads, fit accounting and best-effort pinning; legacy
reader/mlock/mlockr/env removals with migration messages; PR #572 Win32 DirectIO salvaged with credit;
qwen4exp-first consumer scope with explicit `on` fallback for the other three lazy arches.  Told the
contributor we will likely start work on this after today's fresh upstream rebase, and kept PR #572 open
pending the unified implementation.  Nothing in `patches/` changed; no block, gate, knob or release moved.

The comment was then updated in place to include the axes, policy × capacity and transport-contract mode
decision tables.

**Records:** PR #572 comment `#issuecomment-7887095028`; `wip/load-lazy-mode-unification/README.md`.

## 261219.036 (wip) -- `load-lazy-mode-unification/` design rewritten as v0.2 (orthogonal transport/policy/capacity/threshold axes)

**What changed.**  Rewrote `wip/load-lazy-mode-unification/README.md` as the clean v0.2 design and removed the
superseded v0.1 line items so an implementation session has one contract: `--load-mode` = transport only;
`--lazy-mode off|auto|on` = policy only (default `auto`); `--lazy-size N` MiB = capacity only (`0`/unset =
unbounded, `N>0` = bounded row pool; no explicit-vs-default trap); `--lazy-threshold N` MiB = `auto` cutoff
only (default 4096, exposing the previously hard-coded `auto_min_size`).  `off` and `auto` at/below threshold
bypass the manager as ordinary tensors under `--load-mode` (delivery `add_resident()` bypass removed); `on`
and `auto` above threshold run the row-granular PLE manager, unbounded with no arena or bounded with the
`archive/work/ple-residency/` row pool + token-order read-ahead.  Bounded pool charges once per model in the
shared fit predicate, attempts mlock/VirtualLock with pageable/decline fallback, and reads through a dedicated
uncached `--load-mode` handle (or warns/declines the cap) so the bound is real.  All open v0.1 questions
(`on:<MiB>`, `LLAMA_LAZY_BUF_MB` alias, fit-aware auto, warn/map mlock) are gone or explicitly deferred in §4;
legacy removals (`--lazy-mode mlock`/`mlockr`, `LLAMA_LAZY_BUF_MB`, page-arena reader) are migration errors.
Updated `wip/CAMPAIGNS.md` row to match.  Nothing in `patches/` changed; no block, gate, knob or release moved.

## 261219.035 (wip) -- `ple-residency/` absorbed into `load-lazy-mode-unification/` as the PLE management system; lazy-mode mapped onto it

**Note:** the preliminary axis layout described here was superseded by v0.2 in `261219.036` (separate
`--lazy-size` capacity and `--lazy-threshold` auto cutoff; `off` is the ordinary-tensor path; no `<MiB>`
`--lazy-mode` spelling).

**What changed.**  Moved `wip/ple-residency/` to `archive/work/ple-residency/` (reference-only, resolution
banner added) and integrated it into `wip/load-lazy-mode-unification/README.md` §2.1/§2.5 as the
**fundamental management unit**: one row/entry of a `TENSOR_READ_LAZY` table (90 B for Flash-Next PLE),
with open-addressed row index, clock-LRU slot pool, persistent I/O pool, predicted-row read-ahead in token
order, per-row readiness and a cache census.  `--load-mode` is the single transport authority for how every
initial load, miss and read-ahead reads bytes from disk; `--lazy-mode off` **bypasses the manager** entirely
(the PLE table is an ordinary eager-resident tensor), and every non-`off` mode (`on`/`auto`/`<MiB>`) runs
through the unified manager (unbounded mapping/transport reads vs bounded row pool).

**Read-ahead lessons written into the design.**  Rows are predictable from token ids; prefetch in token
order (not sorted by row id); size from predicted row counts (32-128 MiB sweet spot; 64 MiB thrashed at
190k tokens, 192 MiB held 635k rows); cache rows not 4 KiB pages (~43× amplification); keep pass-2
fallback vs in-flight prefetch and thrashing-store insert-drop hazards visible via counters; sub-page
`O_DIRECT` (~6× less traffic) as a W3 detail; one-chunk-ahead lookahead for `batch == ubatch` because the
PLE gather is materialised in `set_input()` before graph compute, while decode is limited to MTP verify-batch
prefetch.  Also confirmed the `auto` 4 GiB threshold is a hard-coded `constexpr` (`auto_min_size`,
`src/llama-model-loader.cpp`) with no env/CLI knob.

**References updated:** active refs in `wip/load-lazy-mode-unification/README.md`, `wip/CAMPAIGNS.md`,
`patches/README.md`, `INVARIANTS.md` and `scripts/gate-ple-advise-once.sh` now point at
`archive/work/ple-residency/`; the archived README's own apply/reproduce paths were updated and marked
absorbed.  Nothing in `patches/` changed; no block, gate, knob or release moved.

## 261219.034 (wip) -- bounded `<MiB>` cache design pinned to row-granular PLE entry pool + read-ahead; `ple-residency` park reason revisited

**Design refinement.**  Reviewed why `archive/work/ple-residency/` was parked and folded the conclusion into
`wip/load-lazy-mode-unification/README.md` §2.5/W3: the `<MiB>` bounded cache is a **row-granular entry
pool** (one row/entry, 90 B for Flash-Next PLE; not the shipped 4 KiB page arena), with predicted-row
read-ahead and misses routed through the `--load-mode` transport.  The parked campaign was stopped for two
reasons that no longer hold: (1) the Phase 2 lookahead was unresolved because the predictor ran once per
`decode()` batch and gained only with `n_batch > n_ubatch` (`-b 24576 -ub 6144`: 1736.1 t/s vs 1691.9
delivered, 192 MiB row store, 1.7 us/row; delivered `-b 6144 -ub 6144` had no runway); (2) r230's
`--lazy-mode mlock` pinned the whole 27 GiB table and dominated when RAM fit, but `mlock`/`mlockr` are now
deprecated/removed and their r578 pin path is dead.  Noted the graph-shape constraint: the PLE gather is
materialised in `set_input()` before `ggml_backend_sched_graph_compute()`, so same-ubatch layer/MoE splits
cannot hide it; one-chunk-ahead lookahead (server/CLI) works even with `batch == ubatch`, while decode is
limited to MTP verify-batch prefetch.

**Records:** `wip/load-lazy-mode-unification/README.md` (§2.1, §2.2.1, §2.2.5, new §2.5, W3, §6);
`wip/CAMPAIGNS.md`.  Nothing in `patches/` changed; no block, gate, knob or release moved.

## 261219.033 (wip) -- PR #572 author feedback assessed and folded into `wip/load-lazy-mode-unification/`

**What was assessed.**  The PR #572 author's reply (`#issuecomment-7878697463`) was checked against the r578
tree and folded into `wip/load-lazy-mode-unification/README.md` (§2.4).  Verified true: `lazy_read::add()`
returns early on `whole_t::off_or_pin` before populating `lazy.pin`, so `--lazy-mode mlock`/`mlockr` are inert
on r578; `LLAMA_LAZY_BUF_MB` is read only under `LAZY_MODE_AUTO` and consumed only by qwen4exp on POSIX;
`mlock`/`mlockr` are not 1-to-1 with `off` or `--load-mode mlock`; and `--mlock`/`--no-mmap`/`use_mlock` do
not exist in the `c4b6890f8` base, so `LLAMA_LOAD_MODE_MLOCK`/`MMAP_MLOCK` must stay for C ABI stability.

**Adopted into the design.**  Keep `on` as explicit enum/CLI fallback; candidate fit-aware `auto` with three
deterministic outcomes and caveats (unknown `kv_budget_bytes`, Windows `ullAvailPhys`, ~43x 4 KiB page
amplification on 90 B PLE rows); a real `<MiB>` bound requires unbuffered I/O on both OSes (`DONTNEED` skips
mapped Linux pages; `VirtualUnlock` only demotes to Standby); no initial-load carve-out; qwen4exp-first
consumer scope with explicit `on` fallback for `deepseek41`/`gemma4`/`hy-v4-flash`; contributor Windows
validation scope (Windows 11 + 1x/2x R9700 qwen4exp IQ3_S/Q4_K_M, ±MTP, Standby List, KLD, bit-exact, Win32
`dio` unit tests).  Maintainer direction: deprecate and remove `--lazy-mode mlock`/`mlockr` and
`LLAMA_LAZY_MLOCK_RESERVE_MIB` entirely, rejecting old configs with a migration message rather than mapping
them onto `off`/`--load-mode mlock`.  Remaining maintainer calls: CLI spelling (`<MiB>` vs `on:<MiB>`),
fit-aware `auto` timing, later API split of residency.

**Records:** `wip/load-lazy-mode-unification/README.md`; `wip/CAMPAIGNS.md`.  Nothing in `patches/` changed;
no block, gate, knob or release moved.

## 261219.032 -- PR #576 reopened for revision; repair path posted

**What changed.**  The maintainer reopened contributor PR #576 after the 261219.031 rejection/close was judged too harsh.  The assessment found the test-reference fix (patches 0003/0004) independently sound and the feature (ngram-v2 + deep replay) a recoverable port, not a dead end.  A repair path was posted at
[`#issuecomment-7879905535`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/576#issuecomment-7879905535): split the test fix into its own promotion PR (with `DIAGNOSTIC.md` rows for `LLAMA_TEST_RS_*` and gfx1100/gfx1151 validation of the `{8,32}` bands), keep the feature as WIP or promotion candidate with the corrected README (including the zero-draft replay text movement and the Qwen4 host-expert result), add `wip/CAMPAIGNS.md` if WIP, document the env vars/options/regenerate docs, add `CONTRIBUTORS.md`/MIT attribution, decide the default policy, and run the full promotion gate set on gfx1201/gfx1100/gfx1151.

**Technical clarification in the comment.**  On r578 the replay architectures already use the replay engine when `n_rs_seq > 0`; MTP/DFlash model drafters raise `n_rs_seq` up to the 15-token clamp.  The PR's gap is real: model-free n-gram drafters do not raise `n_rs_seq`, so their long drafts exceed the target depth and fall back to the server host-checkpoint path; `n_rs_seq_replay` raises the target depth so they take the existing device `seq_rm`/replay path.  Stale comments in `src/llama-cparams.h` and `src/llama-graph.h` still say replay is off by default / `LLAMA_RS_REPLAY=1`, contradicting current `llama-context.cpp` and `INVARIANTS.md` r417; noted for a separate cleanup.

**Records:** `archive/work/ngram-v2-replay-r573/RESOLUTION.md` (reopened update); PR #576 comment `#issuecomment-7879905535`.  Nothing in `patches/` changed; no block, gate, knob or release moved.

## 261219.031 -- PR #576 (ngram-v2 drafter + deep replay rollback + test-reference fix) rejected for promotion as submitted and closed

**What was assessed.**  Contributor PR #576 (`@katalystnord`, branch `wip/ngram-v2-replay-r573`, base r573)
adds four WIP patches: ngram-v2 (port of rdna-lab D169), deep replay rollback behind
`LLAMA_NGRAM_V2_REPLAY=1`, and two patches fixing the reference width in `test-recurrent-state-depth`.
All four apply cleanly in sequence on r578 (`git am --whitespace=error`) and the whole-set `all` build is
rc 0.

**What reproduced (accurate claims).**  The test-reference diagnosis is exact on r578 / gfx1201:
Qwen3.8-27B GSQ-RCO IQ3_S (`-ngl 99 -c 512`) fails the pre-patch default gate with exactly 64 Phase-A
cases at `n_rs_seq` 8..15 (e.g. `n_rs_seq=8 rollback=1 max diff=0.176763`); with patches 0003/0004 the
default gate is PASS.  `LLAMA_TEST_RS_DEPTHS=63` passed all 126 cases plus Phase D (7m21s, state
153.08..367.30 MiB), and additional local arms passed: Qwen4-35B-A3B UD-IQ4_XS 3 devices `-sm layer`
depth 63 (state 64.80..170.27 MiB, PLE history live ranges) and the 27B 2 devices `-sm tensor` depth
16 (state 207.36..208.30 MiB).  The test fix is sound and can be submitted separately.

**Why rejected for promotion as submitted.**  (1) The `LLAMA_NGRAM_V2_REPLAY` greedy-text claim is
inaccurate: with `--spec-type ngram-v2 --spec-ngram-v2-n-match 256` and `-n 128` on
`prompts/reasoning.txt` there are zero drafts (`-lv 4`: `#gen drafts = 0`), yet replay-on changes the
text from `8253282a6bce` (1040 chars) to `e27482757c80` (1025 chars).  The boundary is between
`n_max=40` and `n_max=44` because the server's 42-token first prompt chunk becomes a `keep` ubatch and
takes the sequential GDN kernel once `n_rs_seq + 1 >= 42`; this is not "a verify wider than 32 rows"
through BF16 paths.  With drafts at n=256, plain `f05c07fcc8f8` vs replay-on `a7c3cbdba13d`, while
`n_max=7` replay-on matches plain; `--spec-type ngram-mod` with the env var also raised `n_rs_seq` to 64
and read `a7c3cbdba13d`.  The README must state that arming replay changes GDN arithmetic on every
2..`n_rs_seq + 1`-token ubatch (and costs 163 -> 367 MiB) even with zero drafts.  (2) WIP-only: no
`wip/CAMPAIGNS.md` row, no block fold (`0013`/`0005`/`0012`/`0000`), no docs/catalogues for the six new
env vars or the new options, generated docs not regenerated (`check-gen-docs.sh`), no `CONTRIBUTORS.md`
row or shipped MIT attribution for the rdna-lab code, and the default-on/opt-in policy question
(unreported -30% Qwen4 host-expert arm) is undecided.  (3) Verification is thin for promotion: one
gfx1201 card and one dense 27B model, no gfx1100/gfx1151, multi-device, qwen4exp/qwen35moe/KDA, server
state, MTP four-axis, batched-bench or prefill-logit arms; the test bands `{8,32}` also need remote
validation.  A state-format limitation is also undocumented: at depth > 15 live-range states written on
a non-meta buffer are refused by a `-sm tensor` meta reader.

**Records:** `archive/work/ngram-v2-replay-r573/` (`README.md`, `RESOLUTION.md`, four
`.AS-SUBMITTED` patches); PR #576 comment `#issuecomment-7877298858`.  Nothing in `patches/` changed;
no block, gate, knob or release moved.

## 261219.030 -- PR #575 (DFlash/DFlash2 cumulative-probability draft cut) rejected for promotion and closed

**What was assessed.**  Contributor PR #575 (`@katalystnord`, branch `wip/dflash-cum-cut-r573`, base r573)
adds two WIP patches for `LLAMA_DFLASH_P_CUM` / `LLAMA_DFLASH2_P_CUM`: stop a draft when the product of the
sampler's top probabilities falls below a threshold, both default off.  Both patches apply cleanly on r578.

**Decision: not accepted for promotion; PR answered and closed** (reply
[`#issuecomment-7876918619`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/575#issuecomment-7876918619)).
The cut idea is sound, and the DFlash2 half works on r578 (quick single-run check: 27B UD-Q4_K_XL +
DFlash2-Q4_K_M and 35B-A3B UD-Q4_K_M + DFlash2-Q8_0, greedy 512-token prose, `n_max 7`, one GPU, identical text
across unset/0.3/0.5 `4037cad3b983` and `c8ddb191ebcf`; generation 69.0 -> 73.0/73.1 and 180.0 -> 191.4/195.0
t/s), but the submission is not promotion-ready:

* WIP-only and both switches default off (the delivery's default-on policy; no docs or block fold; no
  `wip/CAMPAIGNS.md` row).
* The probability claim is inaccurate: plain DFlash reads `cur_p->data[0].p` renormalized over its top-10
  sampler chain, and DFlash2 sums over `selector_top_k = 16` only; the product is a top-k-conditioned heuristic,
  not the drafter's full-acceptance probability; DFlash2 silently ignores it under probabilistic sampling.
* Verification is thin/stale/self-contradictory: no plain DFlash head locally to reproduce the claimed +17 % on
  z-lab DFlash; table omits `n_max` on rows 2-3 and contradicts the commit message's 53.3 vs 73.1; one run per
  row despite the submitter's own documented ~10 t/s mixed-prompt swing; DFlash2 +1.9 % is from stale r555 vs
  ~+6-8 % on our r578 quick check; no MTP four-axis, batched-bench, multi-device or gfx1100/gfx1151 arms.

**Records:** `archive/work/dflash-cum-cut-r573/` (`README.md`, `RESOLUTION.md`, both patches `.AS-SUBMITTED`);
PR #575 comment `#issuecomment-7876918619`.  Nothing in `patches/` changed; no block, gate, knob or release moved.

## 261219.029 (r578) -- release actions: tag v20-c4b6890f8-r578, delivery push, fork refresh (tip fe15904dd, tree a3a3593e124da0a268aa9204b3b6b0159d003837), PR #574 answered and closed, containers pending

**What was published.**  The r578 commit `874647ad3ce9874935078152867a14e40e2de0ca` on delivery `main`
(applied tree `a3a3593e124da0a268aa9204b3b6b0159d003837`, derived tip `fe15904dd`, `validate-set.sh` PASS,
20 official + 1 temporary = 21 default, 0 optional) carries the contributor PR #574 fold (block `0000`, the
shared-pool child re-reserve guard plus the `test_sched_share_buffers_parent_shrink` regression test), the docs
and credit register, and `release.json` `release=v20-c4b6890f8-r578`.  Annotated tag
**`v20-c4b6890f8-r578`** (tag object `f529aa6ac099a82880832c2b0181bc29c61fab6f`) was placed on `874647ad` and
pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  Both **Validate delivery set**
runs and **Release patch set** completed **success** on `874647ad`.

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates` at `.base` (`c4b6890f8`): strict 21/21 apply
produced tree `a3a3593e124da0a268aa9204b3b6b0159d003837` == `release.json`, deterministic tip `fe15904dd` ==
`.tip`; whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; coherence Qwen3.5-4B Q8_0 seed 42 n24
`111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 environment-exempt); `gate-glu-inplace.sh` PASS; GPU journal clean.  Remote
builds on gfx1100 (`fingon`) and gfx1151 (`halo`) applied the same tree strictly 21/21, built `all` rc 0, ran
`test-alloc` 40/40 and read coherent greedy text.  Then `scripts/fork-refresh.sh --push --yes` force-with-lease
replaced `d1720c109` on the personal fork (`rdna-boosts` only);
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`fe15904dd4880f2cc66a7aef2b4b03f280ae213c`.

**PR #574.**  Accepted for its accurate diagnosis and 15-line guard, folded into block `0000` with the added
regression test; the reply notes the one wording imprecision in the submission's `n_max 7` table row (the
drop fires at that width too; what does not happen is a re-reserved pool smaller than the child's layout) and
that the exact z-lab DFlash Q4_K_M server arm remains the contributor's while the generic mechanism is
reproduced in `test-alloc` (pre-fix abort at `ggml_backend_tensor_alloc`, post-fix pass).  Reply posted at
[`#issuecomment-7876844537`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/574#issuecomment-7876844537);
PR **closed** as integrated.

**Container images.**  `scripts/build-containers.sh --verify-only` right after the tag read **3/6 present**
(moving tags at `sha256:85b4ec9f4dfa`, versioned r578 tags and module coverage missing).  The off-host
`radiance` watcher polls for the new tag and builds the ROCm 10.2 `full` image; re-run `--verify-only` after it
finishes to confirm 6/6.

**Records:** `WORKLOG.md` 261219.028/.029; `patches/README.md` 261219.028; `INVARIANTS.md` r578;
`CONTRIBUTORS.md` (@katalystnord, PR #574); `archive/work/shared-pool-realloc-r573/`; `release.json`;
`/tmp/fork-refresh-r578-pregate.log`, `/tmp/fork-refresh-r578-push.log` (local run logs).

## 261219.028 (r578) -- contributor PR #574 folded: ggml-alloc shared-pool child re-reserve when another user shrinks the buffers (block `0000`) + regression test; release v20-c4b6890f8-r578

**What changed (no block added or renumbered; release `v20-c4b6890f8-r578`, base `c4b6890f8`, derived tip
`fe15904dd`, applied tree `a3a3593e124da0a268aa9204b3b6b0159d003837`, 20 official + 1 temporary = 21 default,
0 optional).**  Contributor PR #574 (`@katalystnord`, David, `register` in `CONTRIBUTORS.md`) reported that a
DFlash draft context's scheduler (`ggml_gallocr_new_child` of the target's shared compute pool) kept
`layout_valid` over non-NULL buffers that the target's post-prefill `ggml_gallocr_drop_buffers()` plus narrower
re-reserve had shrunk under it; the reused offsets tripped `ggml_backend_tensor_alloc()`'s bounds assert when a
draft came out shorter than `--spec-draft-n-max`.  The fix makes `ggml_gallocr_needs_realloc()` verify every
buffer chunk still holds the allocator's `ggml_dyn_tallocr_max_size()` layout and re-reserve when it no longer
does (block `0000`, `ggml/src/ggml-alloc.c` +15).  The fold adds the regression test
`tests/test-alloc.cpp::test_sched_share_buffers_parent_shrink` (36 lines): a parent drop and smaller re-reserve,
then the child rebuilding its unchanged 64 B graph.  On the pre-fix r577 tree it aborts at the same
`ggml_backend_tensor_alloc()` bounds assert; with the guard it re-reserves and passes.  No kernel, dispatch,
option, environment variable or arithmetic changed.

**Accuracy note.**  The PR's root cause and fix are accurate.  Its verification table's parenthetical that
`--spec-draft-n-max 7` makes "the drop never fires" is imprecise: the drop fires at that width too (our r577
Qwen3.6-35B-A3B UD-Q4_K_M + DFlash2 Q8_0 arm logged four drop/re-arm attempts at `n_max` clamped to 7), but the
target's post-drop reservation still holds the child's layout there; the crash needs the re-reserved pool to be
smaller than the child's layout, which the unit test pins.  The contributor's exact server model (z-lab DFlash
Q4_K_M) is not local; the generic mechanism is directly reproduced in `test-alloc`.

**Block placement.**  The submission named block `0000`; the change lands there (block `0000` owns
`ggml_gallocr_needs_realloc` and `tests/test-alloc.cpp`).  Closure 0; block syntax 66 == ratchet; rung
reconciliation 0 unexplained / 0 new.

**Verification (gfx1201, ROCm 10.2).**  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree
`a3a3593e124da0a268aa9204b3b6b0159d003837`, closure 0, syntax 66, rung 0 unexplained/new, credit OK, hub-header
churn 0, Windows lints OK); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh`
PASS (4 environment-exempt; `test-alloc` 40/40 including the new case); `gate-glu-inplace.sh` PASS (test-alloc
40/40, non-vacuity fails with `GGML_GLU_INPLACE=0`, saving 149.60 MiB, dense/moe text identical, GPU journal
clean); coherence Qwen3.5-4B Q8_0 seed 42 n24 `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh`
PASS `0.000017 / 99.922 %` (GPU journal clean).  Remote builds: gfx1100 (`fingon`) and gfx1151 (`halo`) applied
the same tree `a3a3593e124d` strictly 21/21, built `all` rc 0, ran `test-alloc` rc 0, and read coherent greedy
text.

**Records:** `patches/README.md` 261219.028; `INVARIANTS.md` r578; `CONTRIBUTORS.md` (@katalystnord, PR #574);
`archive/work/shared-pool-realloc-r573/`; `release.json`; `gate-evidence.sh` rows for tree `a3a3593e124d`.

## 261219.027 (r577) -- release actions: tag v20-c4b6890f8-r577, delivery push, fork refresh (tip d1720c109, tree 0306142766247d8fd00cc628ed2bd334640f31f3), issue #578 replied to and closed, containers pending

**What was published.**  The r577 commit `bdcde9b999c282c03e4f0b45046746a06f69b5b9` on delivery `main`
(applied tree `0306142766247d8fd00cc628ed2bd334640f31f3`, derived tip `d1720c109`, `validate-set.sh` PASS,
20 official + 1 temporary = 21 default, 0 optional) carries the issue #578 decision, the retired-type
fallback warning fixes (blocks `0004`, `0010`, `0012`), the docs corrections and `release.json`
`release=v20-c4b6890f8-r577`.  Annotated tag **`v20-c4b6890f8-r577`** (tag object
`0d4a707a434f0ada64dfd3eb8afd7066c6db4b16`) was placed on `bdcde9b9` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).  Both **Validate delivery set** runs (50553223530, 50553223835)
and **Release patch set** (50553223856) completed **success** on `bdcde9b9`.

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates` at `.base` (`c4b6890f8`): strict 21/21 apply
produced tree `0306142766247d8fd00cc628ed2bd334640f31f3` == `release.json`, deterministic tip `d1720c109` ==
`.tip`; whole-set `all` build rc 0; gates green (shlib 16/16, coherence, canonical prefill-logit
**0.000017 / 99.922 %**, GPU journal clean in the prefill-logit window, `test-backend-ops -o FLASH_ATTN_EXT`
**7835/7835**, `check-gen-docs.sh` OK, `check-gpu-faults.sh --since "2026-12-19 16:20:00"` clean).  Then
`scripts/fork-refresh.sh --push --yes` force-with-lease replaced `177dfa61b` on the personal fork
(`rdna-boosts` only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`d1720c109151d3154bd49f28d9af81c0963e3eaa`.

**Issue #578.**  Reproduced the retired-type fallback on Muse Glimmer 30B Q8_0: `-ctk/-ctv q4_1` stages through
F16 with the old warning suggesting an impossible `GGML_CUDA_FA_QUANTS` pair, while `iq4_nl` is native and in the
default seven-pair set.  Reply posted at
[`#issuecomment-7876591099`](https://github.com/stew675/llama-cpp-rdna-boosts/issues/578#issuecomment-7876591099)
(no emdashes) with the size/KLD/decode evidence and the `iq4_nl` / `q5_1` recommendation; issue **closed**
(`NOT_PLANNED`), no restoration of `q4_1`/`q5_0`.

**Container images.**  `scripts/build-containers.sh --verify-only` right after the tag read **3/6 present**
(moving tags at `sha256:85b4ec9f4dfa`, versioned r577 tags and module coverage missing).  The off-host
`radiance` watcher polls for the new tag and builds the ROCm 10.2 `full` image; re-run
`scripts/build-containers.sh --verify-only` after it finishes to confirm 6/6.

**Records:** `WORKLOG.md` 261219.026/.027; `patches/README.md` 261219.026; `INVARIANTS.md` r577;
`benchmarks/2026-12-19-issue-578-retired-kv-types.md`; `release.json`;
`/tmp/fork-refresh-r577-pregate.log` (local run log).

## 261219.026 (r577) -- issue #578: retired `q4_1`/`q5_0` K/V types stay retired, and their fallback warnings name `iq4_nl`/`q5_1` (`0004` + `0010` + `0012`; docs); release v20-c4b6890f8-r577

**What changed (no block added or renumbered; release `v20-c4b6890f8-r577`, base `c4b6890f8`, derived tip
`d1720c109`, applied tree `0306142766247d8fd00cc628ed2bd334640f31f3`, 20 official + 0300 temporary = 21 default,
0 optional).**  Issue #578 asked to restore the native `q4_1-q4_1` FA vec instance and add it to the default
`GGML_CUDA_FA_QUANTS`, for a Muse Glimmer 1.5 recipe suggestion tied to still-open upstream PR #35154
(`--cache-type-k-swa` / `--cache-type-v-swa`).  The decision is **not to restore `q4_1` or `q5_0`**: nothing
forces either type, `iq4_nl` is already native and in the seven-pair default (18/32 bytes = 4.5 bpw against
`q4_1`'s 20/32 = 5.0 bpw, with 34 % lower mean KLD at 16k depth: 0.007427 against 0.009983), and `q5_1` beats
`q5_0` on size, quality and decode.  On Muse Glimmer 30B Q8_0 (3 x R9700, gfx1201, `-sm tensor`, `llama-bench
-n 32 -d 0,32768,65536 -r 2`, default seven-pair build), native `iq4_nl` reads 38.42/36.38/35.59 t/s against
staged `q4_1` 38.39/35.80/34.64, with native `q5_1` 39.01/36.62/36.00 and `q8_0` 39.69/37.43/36.71
(`benchmarks/2026-12-19-issue-578-retired-kv-types.md`).  r433's retirement stands and r443 deleted the retired
instance TUs.

**What landed.**  The three FA fallback warnings now detect the retired types and name their replacements instead
of telling users to add them to `GGML_CUDA_FA_QUANTS` (which has been a configure error since r443): the tile
warning in `fattn-tile.cu` (block `0004`), the MMA warning in `fattn.cu` (block `0010`), and the vec warning in
`fattn.cu` (block `0012`).  Missing-pair warnings for the compiled types keep the `GGML_CUDA_FA_QUANTS` message.
No kernel, dispatch, default pair, option or env variable changed.  Current-state docs were corrected:
`README.md` and `CONTAINERS.md` now point `q4_1`/`q5_0` users at `iq4_nl`/`q5_1` and state the r443 retirement;
`patches/README.md` drops the stale claim that the retired pairs can be restored with `-DGGML_CUDA_FA_QUANTS=...`
and carries the 261219.026 amendment; `INVARIANTS.md` r577 and the benchmark record above carry the decision and
measurements.

**Operational finding fixed.**  The local `~/bin/build-llama-rocm` had its active default left at the four-pair
arm (`q8_0-q5_1;q8_0-q8_0;bf16-bf16;f16-f16`), so `~/llama.cpp/build-rocm` staged `iq4_nl` too.  Restored the
active default to the documented seven pairs before the measurements and release gates; the existing cache was
reconfigured and rebuilt cleanly.

**Verification (gfx1201, ROCm 10.2).**  `validate-set.sh` PASS (strict 21/21, tree `0306142766247d8fd00cc628ed2bd334640f31f3`,
closure 0, syntax 66 == ratchet, rung 0 unexplained/new, hub-header churn 0, Windows lints OK); whole-set `all`
build rc 0 (via `scripts/fork-refresh.sh --build --gates`); `test-backend-ops -o FLASH_ATTN_EXT` **7835/7835**;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; canonical `gate-prefill-logits.sh` PASS **0.000017 /
99.922 %**; coherence gate clean; new warning verified on Muse Glimmer with `-ctk/-ctv q4_1` and `q5_0` (names
`iq4_nl`/`q5_1`) and absent for `iq4_nl`; `check-gpu-faults.sh --since "2026-12-19 16:20:00"` clean (the journal
holds an older 05:07 fault from before this session).

**Records:** `patches/README.md` 261219.026; `INVARIANTS.md` r577; `benchmarks/2026-12-19-issue-578-retired-kv-types.md`;
`release.json`.

## 261219.025 (wip) -- PR #572 review opens `wip/load-lazy-mode-unification/`: retire the managed PLE reader; make `--load-mode` the transport authority and `--lazy-mode` the policy axis

**What happened.**  Reviewing contributor PR #572 (`wip: Win32 DirectIO backend for llama_lazy_reader PLE table
(default-on, r571)`, `@zhq445078388`, OPEN) showed it extends a mechanism the delivery already keeps dormant:
`llama_lazy_reader` is POSIX-only (`LLAMA_LAZY_READER_POSIX == 0` on Windows; the ctor aborts and qwen4exp's
managed branch is compiled out), opt-in via `LLAMA_LAZY_BUF_MB` and only under `LAZY_MODE_AUTO`, hard-coded
`pread`, and wired only to qwen4exp while `deepseek41`/`gemma4`/`hy-v4-flash` also mark `TENSOR_READ_LAZY`.
At the same time `--lazy-mode` is mapping-only and ignores `--load-mode` (the `TENSOR_READ_LAZY` comment still
says mmap required; `AUTO` is forced `OFF` when `!use_mmap`), the delivery's `mlock`/`mlockr` lazy modes are
supplanted by the faster eager `off`, and `--load-mode` mixes transport (`mmap`/`buffered`/`dio`/`none`/`auto`)
with residency (`mlock`/`mmap+mlock`, documented as residency not transport).  PR #572 brought this tech-debt
knot to attention; the decision is to unify it rather than bolt a Windows special case onto the reader being
retired.

**Design recorded.**  New campaign `wip/load-lazy-mode-unification/README.md` (scoping note, nothing in
`patches/`, no block proposed, no `TODO` handle): `--load-mode` is the single transport authority on Linux and
Windows (Win32 DirectIO and the unused-mapping NTFS fix salvaged from PR #572 as the `dio` backend / general
Windows fix, with `@zhq445078388` credited if used); `--lazy-mode` is the single policy for `TENSOR_READ_LAZY`
tables (`off` eager-resident not pinned, `on` on-demand over every transport, `auto`, and `<MiB>` bounded cache
whose cap must be real via DIO/`DONTNEED`); one shared fit predicate (`whole_gate`/`resident_bytes`); generic
gather contract for all lazy arches; `--lazy-mode mlock`/`mlockr` and the managed reader retired with warning;
API keeps `llama_lazy_mode` enum plus a cap field; default stays `auto` for >RAM safety; initial-load carve-out
and exact CLI spelling listed as open feedback points (§5).  The write-up carries the `--load-mode` ×
`--lazy-mode` relationship matrix (§2.1.1) and the legacy → unified mapping table (§2.1.2) as the working
representation.

**PR response.**  Posted a reply on PR #572
([`#issuecomment-7876093121`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/572#issuecomment-7876093121))
pointing at the campaign, explaining the mess and the proposed
two-axis direction, inviting feedback on the design, and asking that the next PR be changes adapted to this
design as it fits Windows operations; either the submitter or the maintainer can take the implementation PR once
the design is solid.  A follow-up comment
([`#issuecomment-7876112367`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/572#issuecomment-7876112367))
cross-posted the `--load-mode` × `--lazy-mode` relationship matrix and legacy mapping.  PR stays open pending
that.

**Records:** `wip/load-lazy-mode-unification/README.md`; `wip/CAMPAIGNS.md`; PR #572 replies
`#issuecomment-7876093121` and `#issuecomment-7876112367`.

## 261219.024 (r576) -- release actions: tag v20-c4b6890f8-r576, delivery push, fork refresh (tip 177dfa61b, tree 3e5e9be40a16), PR #577 answered and closed, containers pending

**What was published.**  The r576 fold commit `6f66e4462a16dbab615f33fd72db9be2545ec90c` on delivery `main`
(applied tree `3e5e9be40a16d7e1eaa2019fef8dab029c89885a`, derived tip `177dfa61b`, `validate-set.sh` PASS, 20
official + 1 temporary = 21 default, 0 optional) carries `release.json` `release=v20-c4b6890f8-r576` (contributor
PR #577 folded: host-pool slot `slot_state`/per-device `slot_ev` drain before saturated reclaim and rerank
overwrite, blocks `0008` + `0012`, plus the trailing-blank-line-at-EOF patch cleanup).  Annotated tag
**`v20-c4b6890f8-r576`** (tag object `015c09dae19d5090701fe9de514c409917a51bad`) was placed on `6f66e446` and
pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  `gh run list` showed **Release patch
set** `success` on the tag and both **Validate delivery set** runs in progress at the time of recording.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates --build` at `.base` (`c4b6890f8`): strict 21/21
apply, applied tree `3e5e9be40a16d7e1eaa2019fef8dab029c89885a` == `release.json`, deterministic tip `177dfa61b` ==
`.tip`; whole-set build rc 0; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %,
GPU journal clean); force-with-lease replaced `16654a0fc` on the personal fork (`rdna-boosts` only) and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`177dfa61ba18dedf58ff59fab38770e964a981b8`.  Remote builds on gfx1100 (`fingon`) and gfx1151 (`halo`) built the
same tree `3e5e9be40a16` rc 0.

**Pull request.**  PR #577 commented with the accepted fold, the `0008` + `0012` block-placement correction, the
Linux non-vacuity/accuracy notes, the trailing-newline cleanup and the gate results
(`#issuecomment-7875989290`), then **closed** as integrated.  Submission archived under
`archive/work/fix-moe-sink-reclaim-slot-ev-drain-r574/`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the tag read **3/6 present**
(moving tags at `sha256:c9500a39a3d4`; the versioned r576 tags and module coverage missing).  The off-host
`radiance` watcher poll builds the release images off the tag; **re-run `scripts/build-containers.sh --verify-only`
after the watcher finishes and confirm 6/6 r576 tags plus module coverage** (pending follow-up, same state as
r569-r575).

**Records:** `patches/README.md` 261219.023; `INVARIANTS.md` r576; `CONTRIBUTORS.md` (@zhq445078388, PR #577);
`archive/work/fix-moe-sink-reclaim-slot-ev-drain-r574/`; `WORKLOG.md` 261219.023.

## 261219.023 (r576) -- contributor PR #577 folded: host-pool slot drain before saturated reclaim / rerank overwrite (blocks 0008 + 0012); trailing-blank-line warning cleanup; release v20-c4b6890f8-r576

**What changed (no block added or renumbered; release `v20-c4b6890f8-r576`, base `c4b6890f8`, derived tip
`177dfa61b`, applied tree `3e5e9be40a16d7e1eaa2019fef8dab029c89885a`, 20 official + 0300 temporary = 21 default, 0
optional).**  PR #577 (`wip/fix-moe-sink-reclaim-slot-ev-drain-r574/`, @zhq445078388, patch SHA-256
`0c1ddbe2b9ba47cb9cef530cda100876a953dfc19c1088b98bae920e51324598`, 1 file +35/-19) was assessed as accurate on
both hazards and folded.  In `ggml/src/ggml-cuda/moe-expert-cache.cu`, `expert_src_done()` records one
`slot_ev` per `(slot, device)` and `pool_slot_event()` reuses that event; the saturated-pool duplicate-reclaim in
`access_locked()` checked neither `slot_state[s2]` nor any device's `slot_ev` before the async D2H overwrite of
`pool->base + s2 * host_bytes` and `cudaEventRecord()`, racing in-flight H2D reads on another stream/device, and
`pool_rerank_from_heat_locked()`'s live-slot free loop freed state-1 slots without checking their events.  The fold
factors `pool_slot_drained_locked()` out of `pool_reap_locked()`, guards the saturated scan with
`slot_state == 1` + drain (declining through `g_sink_decl_noslot++`), and guards the rerank free loop.  No new env
variables or knobs.

**Block placement.**  The submission named `0008`; by current line ownership the helper (hunk 1) lands in block
`0008`, while hunks 2-4 (`pool_reap_locked` loop rewrite + `pool_rerank_from_heat_locked` / `access_locked`
conditions, whose context is block-`0012`-owned) apply only at block `0012`.  Closure stays 0; block syntax stays
66 == ratchet; rung reconciliation 0 unexplained / 0 new.

**Trailing-newline cleanup (requested in this session).**  The re-cut removes the trailing blank line at EOF that
`git apply --whitespace=error` flagged in blocks `0000`/`0001`/`0003`/`0007`/`0012`/`0016`; all 21 regenerated
patches and `rdna-boosts-all.patch` now apply with `--whitespace=error` clean.  Beyond the PR, the r575 -> r576
tree diff is the PR (+35/-19) plus one blank line removed at EOF from `ggml-cuda-instrument.cuh` and `rope.cuh`.

**Verification on the r576 tree (gfx1201, ROCm 10.2).**  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict
21/21, tree `3e5e9be40a16`, closure 0, syntax 66, rung 0 unexplained/new, hub-header churn 0, Windows lints OK);
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `test-backend-ops -o MUL_MAT_ID` 1617/1617 (ROCm0);
`gate-prefill-logits.sh` PASS 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick` PASS 2/2 `337 chars
sha=bed4f0c88454`; `gate-host-pool.sh` 61/61 (ref `83d058e8af9c`, tsplit `e8e834bc572a`, KLD 0.000000 / 100.000 %;
sink arm `9591 demoted`, `reclaimed 0`); `gate-stage-keepup.sh` PASS A-G (text `bfe4242c6a53`, layer `4c86f56df048`,
in-place `e2dde701fc04`); GPU journal clean over the gate windows.  Non-vacuity on Qwen4-35B-A3B UD-Q4_K_M 1 GPU
(`--cpu-moe -lme 8 --moe-cache-mib 4096 --load-mode mmap --lazy-mode on -c 8192`, `prompts/kld-corpus-35b-in-domain.txt`,
greedy `-n 128`, `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0`): r575 base `sink reclaimed 822 saturated slots`
(`declined 155 no-free-slot`, `1579 demoted`) vs folded tree `0` (`632` declined, `1102` demoted), same greedy text
`595 chars sha=8c1775c5843b`.  Remote builds: gfx1100 (`fingon`) and gfx1151 (`halo`) built the same tree
`3e5e9be40a16` rc 0.  The contributor's Windows 11 / 2x R9700 arms remain theirs, including their honest note that
the `R1_en` bimodality is a separate residency-trajectory effect.

**Records:** `patches/README.md` 261219.023; `INVARIANTS.md` r576; `CONTRIBUTORS.md` (@zhq445078388, PR #577);
`archive/work/fix-moe-sink-reclaim-slot-ev-drain-r574/`; `release.json`.

## 261219.022 (r575) -- release actions: tag v20-c4b6890f8-r575, delivery push, fork refresh (tip 16654a0fc, tree 113879973a68), PR #568 answered and closed, containers pending

**What was published.**  The r575 fold commit `bc9f224827ab363e7bd6206895732ec7e10b5333` on delivery `main`
(applied tree `113879973a68a66ea3d823c691d81bafb13f08c7`, derived tip `16654a0fc`, `validate-set.sh` PASS, 20
official + 1 temporary = 21 default, 0 optional) carries `release.json` `release=v20-c4b6890f8-r575` (contributor
PR #568 folded: `moe_cache_stage_table` cross-stream ordering on the pooled host-expert paths and persistent async
PRS upload source, block `0012`).  Annotated tag **`v20-c4b6890f8-r575`** (tag object
`baee7187158092647396526389933ad877aa30d8`) was placed on `bc9f2248` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).  `gh run list` showed **Release patch set** `success` on `bc9f2248`
and both **Validate delivery set** runs in progress.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `113879973a68a66ea3d823c691d81bafb13f08c7` == `release.json`, deterministic tip `16654a0fc` ==
`.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %, GPU journal clean);
force-with-lease replaced `ad20e6c77` on the personal fork (`rdna-boosts` only) and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`16654a0fcf66476797a21b6db78241788b9f0c16`.  Remote builds on gfx1100 (`fingon`) and gfx1151 (`halo`) built the
same tree rc 0.

**Pull request.**  PR #568 commented with the accepted fold, the block-placement and accuracy notes and the
Linux/remote gate results (`#issuecomment-7875062732`), then **closed** as integrated.  Submission archived under
`archive/work/fix-moe-stage-table-stream-order-and-stack-dma-r565/`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the tag read **3/6 present**
(moving tags at `sha256:26c2cc169815`; the versioned r575 tags and module coverage missing).  The off-host
`radiance` watcher poll builds the release images off the tag; **re-run `scripts/build-containers.sh --verify-only`
after the watcher finishes and confirm 6/6 r575 tags plus module coverage** (pending follow-up, same state as
r569-r574).

**Records:** `patches/README.md` 261219.021; `INVARIANTS.md` r575; `CONTRIBUTORS.md` (@zhq445078388, PR #568);
`archive/work/fix-moe-stage-table-stream-order-and-stack-dma-r565/`; `WORKLOG.md` 261219.021.

## 261219.021 (r575) -- contributor PR #568 folded: `moe_cache_stage_table` cross-stream ordering on the pooled paths and persistent async PRS upload source (block 0012)

**What changed (no block added or renumbered; release `v20-c4b6890f8-r575`, base `c4b6890f8`, derived tip
`16654a0fc`, applied tree `113879973a68a66ea3d823c691d81bafb13f08c7`, 20 official + 0300 temporary = 21 default, 0
optional).**  PR #568 (`wip/fix-moe-stage-table-stream-order-and-stack-dma-r565/`, @zhq445078388, patch SHA-256
`be0487d446d55df544a2e64a2874ced84191972ebde0d29ecb1cedeb7b752cc9`, 1 file +53/-32) was assessed as accurate on all
three claimed hazards and folded.  `B4a` the pooled hybrid branch and `B4b` the pooled two-tier branch read
`t.arena` / the pool alias on `copy_stream` with no `order_event` barrier against prior compute-stream arena fills
and `pool_sink` D2H demotions; the fold hoists the `g_write_seq` snapshot and shares `ensure_ordered()` across all
three branches (hybrid arena kernel before launch; two-tier after `stage_span_fill` before the per-expert loop and
batch kernel; pinned branch unification).  `D-STACK` the pooled hybrid branch passed stack-local `prs_new.data()`
to `cudaMemcpyAsync`; it now uploads from persistent `t.prs_host`, and the dead `n_arena == 0` PRS upload + no-op
kernel launch is skipped.  Review accuracy notes: on a full-coverage pool mirror the host-run DMAs read CPU-filled
host memory (the exchange is inert), so the barrier is required specifically for the arena read (and for the
two-tier pool alias); the stack source is an API lifetime violation even if the driver may stage pageable copies
synchronously, and the persistent source matches the sibling paths.  The submission's delta ends at r565; on r574
the code still had the hazard and the patch applied cleanly (76-line offset), and the three r574 block-`0016`
`t.prs_gen = g_write_seq.load()` lines inside the function are superseded by the hoisted `seq`.

**Block placement.**  The submission named `0008` + `0012`; the fold lands entirely in block `0012` (where the
pooled staging branches live, matching the PR #567 fold convention for `moe-expert-cache.cu`), with block `0016`
dropping the three superseded `t.prs_gen` lines.  Closure stays 0; block syntax stays 66 == ratchet; rung
reconciliation 0 unexplained / 0 new.

**Verification on the r575 tree (gfx1201, ROCm 10.2).**  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict
21/21, tree `113879973a68`, closure 0, syntax 66, credit OK, hub-header OK, Windows lints OK); `check-gen-docs.sh`
OK; `check-shlib-symbols.sh` 16/16; `test-backend-ops -o MUL_MAT_ID` 1617/1617 (ROCm0); `test-arg-parser` all tests
OK; `gate-prefill-logits.sh` PASS 0.000017 / 99.922 %; `gate-host-expert-text.sh --quick` PASS 2/2 `337 chars
sha=bed4f0c88454`; `gate-host-pool.sh` 61/61 (ref `83d058e8af9c`, tsplit `e8e834bc572a`, KLD 0.000000 / 100.000 %);
`gate-stage-keepup.sh` PASS A-G (text `bfe4242c6a53`, layer `4c86f56df048`, in-place `e2dde701fc04`); GPU journal
clean over the run window.  Remote builds: gfx1100 (`fingon`) and gfx1151 (`halo`) built the same tree
`113879973a68` rc 0.  The contributor's Windows 11 / 2x R9700 arms remain theirs.

**Records:** `patches/README.md` 261219.021; `INVARIANTS.md` r575; `CONTRIBUTORS.md` (@zhq445078388, PR #568);
`archive/work/fix-moe-stage-table-stream-order-and-stack-dma-r565/`; `release.json`.

## 261219.020 (r574) -- release actions: tag v20-c4b6890f8-r574, delivery push, fork refresh (tip ad20e6c77, tree 77b56e75), PR #567 answered and closed, containers pending

**What was published.**  The r574 fold commit `ae6ec03c2201fe573e27055a1016cf634213e05f` on delivery `main`
(applied tree `77b56e7540ed8f8a3997a4c22a72e8f97e2502f5`, derived tip `ad20e6c77`, `validate-set.sh` PASS, 20
official + 1 temporary = 21 default, 0 optional) carries `release.json` `release=v20-c4b6890f8-r574` (contributor
PR #567 folded: MoE expert-cache take-over repair promises across shrink, release, Meta subgraphs and fused lanes,
blocks `0000` + `0012` + `0016`).  Annotated tag **`v20-c4b6890f8-r574`** (tag object
`a40f05c6868e15af80c57c3abbdec096f082feb1`) was placed on `ae6ec03c` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `77b56e7540ed8f8a3997a4c22a72e8f97e2502f5` == `release.json`, deterministic tip `ad20e6c77` ==
`.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %, GPU journal clean);
force-with-lease replaced `555cd5804` on the personal fork (`rdna-boosts` only) and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`ad20e6c77fb8db9d81888da860bb2476e41ee28d`.

**Pull request.**  PR #567 commented with the accepted fold, the two review fixes (`moe_cache_release_arena`
resident accounting + selftest live-cache guard), the block-placement correction and the Linux/remote gate results
(`#issuecomment-7874315977`), then **closed** as integrated.  Submission archived under
`archive/work/fix-moe-cache-takeover-repair-promises-r565/`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the tag read **3/6 present**
(moving tags at `sha256:26c2cc169815`; the versioned r574 tags and module coverage missing).  The off-host
`radiance` watcher poll builds the release images off the tag; **re-run `scripts/build-containers.sh --verify-only`
after the watcher finishes and confirm 6/6 r574 tags plus module coverage** (pending follow-up, same state as
r569-r573).

**Records:** `patches/README.md` 261219.019; `INVARIANTS.md` r574; `CONTRIBUTORS.md` (@zhq445078388, PR #567);
`DIAGNOSTIC.md` §1.2; `archive/work/fix-moe-cache-takeover-repair-promises-r565/`; `WORKLOG.md` 261219.019.

## 261219.019 (r574) -- contributor PR #567 folded: MoE expert-cache take-over repair promises across shrink, release, Meta subgraphs and fused lanes (blocks 0000 + 0012 + 0016)

**What changed (no block added or renumbered; release `v20-c4b6890f8-r574`, base `c4b6890f8`, derived tip `ad20e6c77`,
applied tree `77b56e7540ed8f8a3997a4c22a72e8f97e2502f5`, 20 official + 0300 temporary = 21 default, 0 optional).**
PR #567 (`wip/fix-moe-cache-takeover-repair-promises-r565/`, @zhq445078388, patch SHA-256 `81ad0a7c…`, 5 files
+531/-75) was assessed as accurate on all six claimed promise hazards and folded.  `B1` `stand_down_table_locked`
erased the active `taken_cpy` alias; `B2` `moe_cache_release_arena` cleared `g_enabled` so repair hooks skipped the
live promise; `B3` `moe_cache_pass_end(device)` dropped every promise on the device at Meta child subgraph 0 (so
`i >= 1` lost theirs); `C-W1` the RDNA3_5 weighted-down gate ignored pending promises; `C-GTT` the repair path had
no pageable fallback when the pinned tier refused; `C-MIXED` fused probing consumed a lane promise before both
lanes committed.  The fold routes every `taken_cpy` mutation through `set_taken_cpy_locked` with atomic
`g_pending_promises`/`moe_cache_has_pending_promises()`, repairs on pending promises after `g_enabled` is false with
`device_guard` + `copy_slot_pageable`, scopes `moe_cache_pass_end(device, cgraph)` to promises referenced in `cgraph`
and passes `cgraph` from `ggml_backend_cuda_graph_compute`, makes fused probes non-consuming and commits both lanes
atomically in `moe_cache_redirect_fused`, extends `MOE_EXPERT_TAKEOVER_FAULT` to `2|shrink`/`3|release` and wires
`MOE_EXPERT_CACHE_SELFTEST=1` with deterministic B1/B2/B3 byte-verified sub-tests.

**Review findings fixed in flight.**  (1) `moe_cache_release_arena` freed each table's arena without
`arena_bytes_delta`, leaving `g_arena_bytes`/the per-device mirror stale (the new B2 selftest showed
`resident=0.1 MiB` with `tables=0`); the release loop now updates the accounting.  (2) The submitted selftest could
register a synthetic table on a cache that already had live tables and orphan it; it now skips with an INFO line
when `g_tables` is non-empty.  (3) Block placement: the submission named `0000`, `0001`+`0008`+`0012`, `0016`; the
fold lands in `0000` (`mm.cu` repair outside `moe_cache_enabled()`, `mmvq.cu` pending-promise stand-down, and the
`moe_cache_has_pending_promises()` declaration its callers need), `0012` (`moe-expert-cache.cu` promise funnel,
repair/fusion/Meta-scoped pass-end/selftest and the `moe_cache_pass_end` declaration) and `0016` (`ggml-cuda.cu`
pass guard carrying `cgraph`).  Closure stays 0; syntax 66 == ratchet; rung reconciliation 0 unexplained / 1 new
env (`MOE_EXPERT_CACHE_SELFTEST`).  Docs: `DIAGNOSTIC.md` §1.2 updated/new rows; `INVARIANTS.md` r574;
`CONTRIBUTORS.md` (@zhq445078388, PR #567, `register`); `patches/README.md` 261219.019; submission archived under
`archive/work/fix-moe-cache-takeover-repair-promises-r565/`.

**Verification on the r574 tree (gfx1201, ROCm 10.2).**  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict
21/21, tree `77b56e75…`, closure 0, syntax 66, credit OK, hub-header OK, Windows lints OK); `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; `MOE_EXPERT_CACHE_SELFTEST=1 test-backend-ops -o ADD` **PASS** (`180/180`,
`B1=PASS B2=PASS B3=PASS`, exit `tables=0 resident=0.0 MiB`); `gate-moe-promise.sh` **PASS** (`seq`: `broken=0
repaired=0 stale=2256`, repeated prompt identical; `fault`: `broken=240 repaired=240`, `stale=0`, one text
`c16ca3874bc2`); `gate-prefill-logits.sh` **PASS 0.000017 / 99.922 %**; `gate-host-expert-text.sh --quick`
**PASS** (2/2 `337 chars sha=bed4f0c88454`); `gate-host-pool.sh` **61/61** (pool arms `83d058e8af9c`, tsplit
`e8e834bc572a`); `gate-moe-residency-repro.sh` **PASS** (claim 8/8 `86b796d314e3`, rows-host 4/4, pressure/trigger
agree, evictions 8962, acceptance 0.68836); `gate-meta-slot.sh` **PASS** (plain/fused/chain 568
`50ef4385ff0b`, role control `a3165603391a` diverges); `test-backend-ops -o MUL_MAT_ID` **1617/1617** (ROCm0);
`test-arg-parser` all tests OK; 3-GPU `-sm tensor` `MOE_EXPERT_TAKEOVER_FAULT=0/2/3` one 595-char text
`c16ca3874bc2` (`2/3`: `broken=repaired=718`); GPU journal clean.  Remote builds on gfx1100 (`fingon`) and gfx1151
(`halo`) built the tree rc 0, ran `MOE_EXPERT_CACHE_SELFTEST=1` PASS (`B1/B2/B3`) and 35B-A3B host-expert
`TAKEOVER_FAULT=0/2/3` one text `73 chars sha=86b7f9b5aa80` on both.

**Records:** `patches/README.md` 261219.019; `INVARIANTS.md` r574; `DIAGNOSTIC.md` §1.2; `CONTRIBUTORS.md`
(@zhq445078388, PR #567); `archive/work/fix-moe-cache-takeover-repair-promises-r565/` (README, AS-SUBMITTED patch,
RESOLUTION); `release.json`.

## 261219.018 (r573) -- release actions: tag v20-c4b6890f8-r573, delivery push, fork refresh (tip 555cd5804, tree afa8125a), PR #566 answered and closed, containers pending

**What was published.**  The r573 fix/records commit `76af474020d6615e2edfab4293b883730571a14d` on delivery
`main` (applied tree `afa8125ad6f5e2ac6a7a6c20522150be7c652f0c`, derived tip `555cd5804`, `validate-set.sh` PASS,
20 official + 1 temporary = 21 default, 0 optional) carries `release.json` `release=v20-c4b6890f8-r573`
(contributor PR #566 folded: H2D stage ring-slot tail padding and zeroing, blocks `0000` + `0001` + `0007` +
`0012` + `0016`).  Annotated tag **`v20-c4b6890f8-r573`** (tag object `71e1b9dacb8268415108b168c0fcd15fe2dda958`)
was placed on `76af4740` and pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).
`gh run list` immediately after showed `Release patch set` and both `Validate delivery set` runs (tag + main)
in progress on `76af4740`.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `afa8125ad6f5e2ac6a7a6c20522150be7c652f0c` == `release.json`, deterministic tip `555cd5804` ==
`.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %, GPU journal clean);
force-with-lease replaced `e1115a4b2` on the personal fork (`rdna-boosts` only) and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`555cd5804a0364d0416b0d15779740e77474645e`.

**Pull request.**  PR #566 commented with the accepted fold, the block-placement correction, the two accuracy
notes and the Linux gate results (`#issuecomment-7873109260`), then **closed** as integrated
(`#issuecomment-7873109522`).  Submission archived under `archive/work/fix-h2d-stage-ring-slot-mmq-tail-r565/`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the tag read **3/6 present**
(moving tags now at `sha256:229c059e815d`; the versioned r573 tags and module coverage missing).  The off-host
`radiance` watcher poll builds the release images off the tag; **re-run `scripts/build-containers.sh --verify-only`
after the watcher finishes and confirm 6/6 r573 tags plus module coverage** (pending follow-up, same state as
r569-r572).

**Records:** `patches/README.md` 261219.017; `INVARIANTS.md` r573; `CONTRIBUTORS.md` (@zhq445078388, PR #566);
`archive/work/fix-h2d-stage-ring-slot-mmq-tail-r565/`; `WORKLOG.md` 261219.017.

## 261219.017 (r573) -- contributor PR #566 folded: H2D stage ring-slot tail padding and zeroing (blocks 0000 + 0001 + 0007 + 0012 + 0016)

**What changed (no block added or renumbered; release `v20-c4b6890f8-r573`, base `c4b6890f8`, derived tip `555cd5804`,
applied tree `afa8125ad6f5e2ac6a7a6c20522150be7c652f0c`, 20 official + 0300 temporary = 21 default, 0 optional).**
PR #566 (`wip/fix-h2d-stage-ring-slot-mmq-tail-r565/`, @zhq445078388, patch SHA-256 `dadeaffc…`) was assessed as
accurate on its core diagnosis and fix and folded.  A staged quantized device slice whose `ne[0] % MATRIX_ROW_PADDING != 0`
(Flash-Next `ffn_down_exps`, `ne[0] = 640` split 256/384 under 2-device `-sm tensor`) has a target-device allocation
larger than `ggml_nbytes`; the H2D ring slot and the scheduler's packed pipeline entries must reserve that padded
size and **zero** its tail.  The fold adds `ggml_backend_meta_stage_tensor_alloc_size()` (block `0000`) and
`sched_stage_tensor_alloc_size()` (block `0012`) querying the target device buffer type's `get_alloc_size`, threads
`tail_zero = alloc_bytes - copy_bytes` through `stage_upload` / `stage_gather` (block `0012` iface, block `0016`
`stage_chunk` field), zeroes it on the copy stream before the done event on every fill path (cache, pageable, plain
H2D, pinned 2-D, 2-D compaction; blocks `0001` + `0012`), sizes the gather slot as `total + tail_zero` (block `0007`),
and raises `H2D_STAGE_TAIL_RESERVE` and the `llama_context` slab transport unit from 512 B to 2048 B (blocks `0001` +
`0000`).  This closes the stale-tail read under `moe_cache_pass_view` (where `src0c.buffer = nullptr` skips MMQ/MMVQ's
compute-buffer padding clear) and the cross-entry overwrite when a packed pipeline entry's consumer clears its own
padded tail.

**Assessment / placement corrections.**  Core claims verified against the code and the submitted patch (7 files,
+128/-44; all seven final files byte-identical to the PR patch on r572).  Submission named fold blocks
`0000`/`0001`/`0012`/`0016`/`0019`; by current r572 line ownership two changed lines are block `0007`'s and the
meta/hook call sites split across `0000`/`0007`/`0012`, so the fold lands in `0000`/`0001`/`0007`/`0012`/`0016` and
`0019` is untouched.  Two accuracy notes: the ring slot already had 512 B internal slack from `h2d_stage_buffer`
(adequate for the observed Q5_0/Q8_0 pads) so the necessary halves are the explicit tail zeroing and the per-entry /
slab-unit reserve; and on this Linux box the reporter's collapse did not reproduce — `Qwen3.8-Flash-Next UD-IQ4_XS`
2-GPU `-sm tensor -ncmoe 24 --moe-cache-mib 6144 -lme auto` read coherent 341-char greedy text
`sha=760748e683b5` with 0 `"!!!!"` both pre- and post-fix, so the fix is carried on the audited path and the
contributor's Windows 11 / 2x R9700 arms.

**Verification on the r573 tree (gfx1201, ROCm 10.2).**  Whole-set `all` build rc 0 (`build-rocm`, UI=0);
`validate-set.sh` PASS (strict 21/21, tree `afa8125ad6f5e2ac6a7a6c20522150be7c652f0c`, rung reconciliation 0
unexplained / 0 new, closure **0**, syntax 66 == ratchet, credit OK, hub-header churn real code change in
`common-context.cuh`, Windows portability/paths OK); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16;
canonical `gate-prefill-logits.sh` **PASS 0.000017 / 99.922 %**; `gate-host-expert-text.sh --quick` **PASS**
(2/2 `337 chars sha=bed4f0c88454`, same as r572); `gate-stage-keepup.sh` **PASS** (A-D probe/decline/kill-switch/
text, E layer-split stage-slot ownership, F per-device floor, G tensor-split in-place consume `set=234 served=234
declined=0`, one text `e2dde701fc04`); `gate-host-pool.sh` **61/61**; `gate-fit-staging.sh` **PASS**;
`gate-two-lane-prefill.sh` **15/15**; `test-backend-ops -o MUL_MAT_ID` **1617/1617**; `test-arg-parser` all tests
OK; `check-gpu-faults.sh` clean since 12:54.  `fingon`/`halo` remote builds were not run: no arch-specific code
changed (generic host staging/backend interface only).

**Records:** `patches/README.md` 261219.017; `INVARIANTS.md` r573; `CONTRIBUTORS.md` (@zhq445078388, PR #566);
`archive/work/fix-h2d-stage-ring-slot-mmq-tail-r565/` (README, AS-SUBMITTED patch, RESOLUTION); `release.json`.

## 261219.016 (r572) -- release actions: tag v20-c4b6890f8-r572, delivery push, fork refresh (tip e1115a4b2, tree 75d32cb5), PRs #565/#569 answered and closed, containers pending

**What was published.**  The r572 fix/records commit `4c95c51119c93165eecca80b1db1d758461c631d` on delivery
`main` (applied tree `75d32cb512c6d5f911be12393eb900d9e73578d0`, derived tip `e1115a4b2`, `validate-set.sh` PASS,
20 official + 1 temporary = 21 default, 0 optional) carries `release.json` `release=v20-c4b6890f8-r572`
(contributor PRs #565 + #569 folded: WDDM local-budget clamp and `--fit` MoE slab headroom,
blocks `0007` + `0012` + `0014`; HIP slab-inactive optional-allocation floor with `h2d_stage_bound` Linux widening
and the OS-independent scheduler `pipe_n_host` reset, blocks `0001` + `0012` + `0019`).  Annotated tag
**`v20-c4b6890f8-r572`** (tag object `d0ff72a9`) was placed on `4c95c511` and
pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  CI: `Release patch set` completed
**success**; `Validate delivery set` (tag + main) started on `4c95c511`.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `75d32cb512c6d5f911be12393eb900d9e73578d0` == `release.json`, deterministic tip `e1115a4b2` ==
`.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %, GPU journal clean);
force-with-lease replaced `1d1f91b7e` on the personal fork (`rdna-boosts` only) and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`e1115a4b201ec267e2805f5b39e097b40a5bb0e9`.

**Pull requests.**  Both PRs commented with the r572 fold, Linux widening, gates, and archived records, then
**closed** as integrated: #565 comment `7872461704`, #569 comment `7872462245`.  Submissions archived under
`archive/work/fix-fit-wddm-local-vmi-and-moe-slab-headroom-r565/` and
`archive/work/fix-win32-optional-alloc-floor-and-slab-headroom-r565/`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the tag read **3/6 present**
(moving tags still at `sha256:4fe761726bf7`; the versioned r572 tags and module coverage missing).  The off-host
`radiance` watcher poll builds the release images off the tag; **re-run `scripts/build-containers.sh --verify-only`
after the watcher finishes and confirm 6/6 r572 tags plus module coverage** (pending follow-up, same state as
r569-r571).

**Records:** `patches/README.md` 261219.015; `INVARIANTS.md` r572; `CONTRIBUTORS.md` (@zhq445078388, PRs #565/#569);
`ENVIRONMENT.md`/`DIAGNOSTIC.md` §1.3; `archive/work/fix-fit-wddm-local-vmi-and-moe-slab-headroom-r565/`;
`archive/work/fix-win32-optional-alloc-floor-and-slab-headroom-r565/`; `WORKLOG.md` 261219.015.

## 261219.015 (r572) -- contributor PRs #565 + #569 folded: WDDM local-budget clamp and `--fit` MoE slab headroom, plus the HIP slab-inactive optional-allocation floor widened to Linux

**What changed (no block added or renumbered; release `v20-c4b6890f8-r572`, base `c4b6890f8`, derived tip
`e1115a4b2`, applied tree `75d32cb512c6d5f911be12393eb900d9e73578d0`, 20 official + 0300 temporary = 21 default,
0 optional).**  Two open contributor PRs by @zhq445078388 were assessed as accurate and folded into existing
blocks by current line ownership; both preserve the contributor's Windows evidence and add a Linux-visible
benefit.

* **PR #565, folded into blocks `0007` + `0012` + `0014`.**  `wddm-mem.cu` (`0007` proc cache,
  `wddm_local_vmi_avail()`; `0012` `wddm_free()` clamp and `(local-budget clamped)` log) clamps a discrete GPU's
  Windows WDDM free figure to this process's `D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL` `Budget - CurrentUsage`; APUs and
  `GGML_CUDA_WDDM_FREE=0` are unchanged.  `common/fit.cpp` (`0014`): `margin()` reserves the slab headroom floor on
  every non-refused discrete GPU whenever any host experts exist; self-overflow MoE fits raise margins to the slab
  headroom floor before sizing targets; Step 4 acceptance checks `fits_up_to(mem_cand, id)` over `jd <= id`.  The
  PR body named `0001` + `0007` + `0014`; the current `wddm_free()` lines are block `0012`'s.  On Linux the fit fix
  is live (slab default on): `llama-fit-params` Flash-Next 2-GPU `-c 32768` margins 1024 → 1664 MiB and targets
  shifted (one more layer's experts overflow to host); Qwen4 `-ncmoe 18` ROCm0 margin 1024 → 1664 MiB, ROCm1
  unchanged 4307 MiB.  The WDDM clamp has no Linux analogue: Linux `hipMemGetInfo()` already reflects another
  process's VRAM (measured 4 GiB holder: free 32 552 → 28 454 MiB from a second process).
* **PR #569, folded into blocks `0001` + `0012` + `0019`, widened to Linux at review.**  `common-context.cuh`
  (`0012`) makes `optional_alloc_within_free_cap()` take the incremental request and adds a slab-inactive
  free-VRAM floor (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, default 768 MiB, auto-raised by
  `GGML_CUDA_LOW_FREE_MIB + 256` / `GGML_CUDA_MIN_FREE_MIB`, disabled by `0` or `GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT=0`),
  routing `fattn_stage_try_get`, `h2d_stage_buffer` and `h2d_scratch` through it; **the floor guard was widened
  from `_WIN32 && GGML_USE_HIP` to `GGML_USE_HIP`** so Linux dense models, declined slabs and `GGML_CUDA_SLAB=0`
  get the same fail-soft protection (verified on dense 4B with `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB=999999999`:
  refusal line fires, same greedy text, run completes).  `h2d_scratch` is under the existing slab-active 50 % cap
  on Linux too.  `ggml-cuda.cu` / `ggml-cuda-moe-cache-hooks.cu` (`0001`) align Windows unset/`=0` and use
  `ggml_cuda_slab_configured()` on Linux, and **widened**: `ggml_backend_cuda_h2d_stage_bound()` now omits the
  static worst-case H2D reserve on Linux too when the slab is inactive, so `GGML_CUDA_SLAB=0` no longer inflates
  the `--fit` compute projection by +6144 MiB/GPU (measured 6625/8163 → 481/2019 MiB on Qwen4 Q8_0 `-ncmoe 18`;
  slab headroom still follows configured: margins 1024/3667 vs 1664/4307).  `ggml-backend.cpp` (`0019`) resets
  `sched->pipe_n_host = 0` at `ggml_backend_sched_pipe_begin()` entry (OS-independent; protects Linux slab-G4
  refusals and consecutive wide graphs).  The PR body named `0001`/`0007`/`0012`/`0019`; all common-context hunks
  are current block `0012` lines.

**Docs / credit.**  `ENVIRONMENT.md` §1.3 adds `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB` and updates
`GGML_CUDA_OPTIONAL_ALLOC_MAX_FREE_PCT` (HIP slab-inactive); `DIAGNOSTIC.md` §1.3 updates
`GGML_CUDA_WDDM_FREE` with the local-budget clamp; `CONTRIBUTORS.md` adds PRs #565/#569 rows; `patches/README.md`
261219.015 amendment + per-block notes; `INVARIANTS.md` r572; submissions archived under
`archive/work/fix-fit-wddm-local-vmi-and-moe-slab-headroom-r565/` and
`archive/work/fix-win32-optional-alloc-floor-and-slab-headroom-r565/` (`AS-SUBMITTED`, README, RESOLUTION).

**Verification on the r572 tree (gfx1201, ROCm 10.2).**  Whole-set `all` build rc 0 (`build-rocm`, UI=0);
`validate-set.sh` PASS (strict 21/21, checksums, tree `75d32cb512c6d5f911be12393eb900d9e73578d0`, rung
reconciliation 0 unexplained/0 new, closure **0**, syntax 66 == ratchet, credit OK, hub-header churn OK, headers OK);
`check-gen-docs.sh` ok; `check-shlib-symbols.sh` 16/16; `check-windows-portability.sh` OK;
`check-windows-paths.sh` 6599 paths safe; coherence dense 4B `100 chars sha=1c5d32ac537d`; host-expert Qwen4 Q4_K_XL
2-GPU `-sm layer`/`-sm tensor` pinned arms completed cleanly; `gate-host-pool.sh` **61/61**; `gate-stage-keepup.sh`
**PASS** (A-D probe/decline/kill-switch/text, E layer-split stage-slot ownership, F per-device floor, G tensor-split
in-place consume); `gate-fit-staging.sh` **PASS**; `gate-kv-window-split.sh` **PASS** (all arms + fit arms);
`gate-two-lane-prefill.sh` **15/15**; `gate-host-expert-text.sh --quick` **PASS** (2/2 identical `337 chars
sha=bed4f0c88454`, GPU journal clean); canonical `gate-prefill-logits.sh` **PASS 0.000017 / 99.922 %** (GPU journal
clean); Windows checks: `wddm-mem.cu` Linux full-TU `-E -P` stream byte-identical old vs new (sha256
`1acdebeb3866c34a…`), Windows-target parses: `ggml-cuda-moe-cache-hooks.cu` rc 0, `ggml-cuda.cu` only the two
pre-existing `_putenv_s` errors, `wddm-mem.cu` rc 0 with minimal Windows stubs.  The contributors' Windows 11 /
2x R9700 arms remain theirs.  `ggml_cuda_slab_active` on Linux dense models is false (slab armed only for
host-expert models), which is why the widened floor and H2D-bound omission are live Linux paths.

**Remotes.**  `fingon` (gfx1100) and `halo` (gfx1151) were at r571; remote builds were not run for this fold (no
arch-specific kernel changed; primary gfx1201 build/gates above plus arch-independent host/scheduler code).

**Records:** `patches/README.md` 261219.015; `INVARIANTS.md` r572; `CONTRIBUTORS.md` (@zhq445078388, PRs #565/#569);
`ENVIRONMENT.md`/`DIAGNOSTIC.md` §1.3; `archive/work/fix-fit-wddm-local-vmi-and-moe-slab-headroom-r565/`;
`archive/work/fix-win32-optional-alloc-floor-and-slab-headroom-r565/`; `release.json`.

## 261219.012 (r570) -- release actions: tag v20-c4b6890f8-r570, delivery push, fork refresh (tip f6ca9b9bc, tree e3d4153f), CI green, issue #563 answered and closed, containers pending

**What was published.**  The r570 resolution commit `87bce03e73e0d2c627848c22fe33dc46a26d646d` on delivery `main`
(applied tree `e3d4153f20f38859f750bf3fcd5cfca28300a884`, derived tip `f6ca9b9bc`, `validate-set.sh` PASS, 20
official + 1 temporary = 21 default, 0 optional) carries `release.json` `release=v20-c4b6890f8-r570` (issue #563:
RDNA2/no-bidirectional-P2P cross-device copies stage through host memory, block `0016`; staging pipeline declines
a no-events backend so `GGML_CUDA_NO_PEER_COPY` no longer NULL-derefs in `stage_wait`, block `0000`).  Annotated
tag **`v20-c4b6890f8-r570`** (tag object `3fdc82df`) was placed on `87bce03e` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).  CI: `Release patch set` and both `Validate delivery set` runs
(tag and main) completed **success**.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `e3d4153f20f38859f750bf3fcd5cfca28300a884` == `release.json`, deterministic tip
`f6ca9b9bc46364d825dd81e4789c77eb75a5ac26` == `.tip`; gates green (shlib 16/16, coherence, canonical
prefill-logit 0.000017 / 99.922 %, GPU journal clean); force-with-lease replaced `617e05cec` on the personal fork
(`rdna-boosts` only) and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`f6ca9b9bc46364d825dd81e4789c77eb75a5ac26`.

**Gates and verification on the r570 tree.**  `validate-set.sh` PASS (strict 21/21, tree
`e3d4153f...`, rung reconciliation 0 unexplained / 0 new, closure 0, syntax 66 == ratchet, Windows/header/hygiene
OK, credit OK); `check-credit.sh` OK; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; canonical
`gate-prefill-logits.sh` **PASS 0.000017 / 99.922 %**; GPU journal clean since 09:50 (the only fault in the boot
journal is the pre-session 05:07 one recorded at r568); whole-set `all` build rc 0 (build-rocm, UI=0).  Text arms:
dense 4B `634 chars sha=56c8c4e51a4c`, Qwen4-35B-A3B Q4_K_XL 2-GPU `-sm layer` and `-sm tensor` both `593 chars
sha=b1d6f73e511b` (all == r569); fixed `build-nopeer` repro now exit 0 with the `pipeline staging off` line and the
same `94 chars sha=6eb2f35ba14d` as the default staged arm (pre-fix was exit 139).  The gfx1036 `ggml-cuda-slab.cu`
and `ggml-backend.cpp` objects compile.

**Issue #563.**  Reply `#issuecomment-7870477451` posted (no em dashes; text saved at
`archive/work/issue-563-rdna2-image-hang/ISSUE-REPLY-r570.md`) covering the RDNA2 host-staged copy fix, the
NO_PEER_COPY pipeline event guard, the r570 tag/fork, and the container image queue note; **issue #563 closed** as
completed.

**Container images.**  `scripts/build-containers.sh --verify-only` at 10:20 and 10:24 read **3/6 present** (moving
tags still `sha256:5a9cff71e1f8`; the versioned r570 tags and module coverage missing).  The off-host `radiance`
watcher was still building the r569 images (maintainer report: about 45 minutes remaining), so the r570 build is
queued behind it; **re-run `scripts/build-containers.sh --verify-only` after the watcher finishes and confirm 6/6
r570 tags + module coverage** (owes follow-up, same state r569 recorded at 261219.009).
## 261219.014 (r571) -- release actions: tag v20-c4b6890f8-r571, delivery push, fork refresh (tip 1d1f91b7e, tree 312ccaf052), issue #571 answered and closed, containers pending

**What was published.**  The r571 fix commit `f5721a2b` on delivery `main` (parent r570 release-actions
`938893a6`; applied tree `312ccaf052aca3db9f02d2196ac2926846e019f1`, derived tip `1d1f91b7e`, `validate-set.sh`
PASS, 20 official + 0300 temporary = 21 default, 0 optional) carries `release.json`
`release=v20-c4b6890f8-r571` (issue #571: delivery-only ggml API declarations moved out of the hub header
`ggml.h` into narrow feature headers, the hub-header churn check, and all delivery-caused compile warnings
removed).  Annotated tag **`v20-c4b6890f8-r571`** was placed on `f5721a2b` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).  CI: `Release patch set` completed success; `Validate delivery
set` runs started on `f5721a2b`.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `312ccaf052aca3db9f02d2196ac2926846e019f1` == `release.json`, deterministic tip
`1d1f91b7e` == `.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %, GPU
journal clean); force-with-lease replaced `f6ca9b9bc` on the personal fork (`rdna-boosts` only) and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`1d1f91b7ee78382c947d0da679893d597873a833`.

**Issue #571.**  Reply `#issuecomment-7870700711` posted (plain ASCII, no em dashes; saved at
`archive/work/issue-571-hub-header-churn/ISSUE-REPLY.md`) covering the four narrow headers, the 259 -> 1/2/1/1
object fan-out, the new `check-hub-header-churn.py` validate-set check, the warning cleanup, and the release
verification; **issue #571 closed** as completed.  Campaign record at
`archive/work/issue-571-hub-header-churn/`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the tag read **3/6 present**
(moving tags still at `sha256:5a9cff71e1f8`; the versioned r571 tags and module coverage missing).  The off-host
`radiance` watcher was still working through the r569/r570 queue; **re-run `scripts/build-containers.sh
--verify-only` after the watcher finishes and confirm 6/6 r571 tags plus module coverage** (pending follow-up,
same state r569/r570 recorded).

**Records:** `patches/README.md` 261219.013; `INVARIANTS.md` r571; `MANIFESTS.md` check 13; `CONTRIBUTORS.md`
(@noctrex); `archive/work/issue-571-hub-header-churn/`; `scripts/check-hub-header-churn.py`; `WORKLOG.md`
261219.013 (the fix/verification entry).

## 261219.013 (r571) -- issue #571: delivery-only ggml API declarations moved out of the hub header (`ggml.h`) into narrow feature headers; all delivery-caused compile warnings removed

**What changed (no block added or renumbered; release `v20-c4b6890f8-r571`, base `c4b6890f8`, derived tip
`1d1f91b7e`, applied tree `312ccaf052aca3db9f02d2196ac2926846e019f1`, 20 official + 0300 temporary = 21 default).**
* **Hub-header placement (issue #571, blocks `0000` + `0003` + `0007` + `0012`).**  The 25 delivery-only
  function declarations were moved verbatim out of `ggml/include/ggml.h` into four narrow headers that
  `ggml.h` does not include: `ggml-meta.h` (3 meta/seqpar collectives), `ggml-ext.h` (5 FA/graph/mul_mat
  extensions), `ggml-hc.h` (3 hc mixer constructors/setters) and `ggml-qsa.h` (14 QSA/KV-pool/indexer
  functions), added to `GGML_PUBLIC_HEADERS`.  Only the macros (`GGML_MAX_SRC 12` and the three
  `GGML_FA_EXT_SRC_KQ_DERIVED_*` slots), the `GGML_OP_*` enum slots and the GDN declaration wording remain in
  `ggml.h`.  The callers include the header they need (`ggml.c`, `llama-context.cpp`, `llama-graph.cpp`,
  `llama-kv-region.cpp`, `llama-memory-hybrid-idx.cpp`, `models/qwen4exp.cpp`, `models/dflash2.cpp`, `fattn.cu`,
  `test-backend-ops.cpp`, `test-backend-meta-plan.cpp`).  Four `patches/FILE-SET-RETIREMENTS.tsv` rows scoped to
  `v20-c4b6890f8-r570` record the deliberate `ggml.h` shrink (content moved, not retired).
* **New re-cut check.**  `scripts/check-hub-header-churn.py` (validate-set check 13, `--self-test` included)
  reconstructs the hub headers (`ggml.h`, `ggml-backend.h`, `llama.h`, `common.cuh`, `common-context.cuh`,
  `fattn-common.cuh`, `fattn-rdna.cuh`, `vecdotq.cuh`, `mm.cuh`, `mmq-vec-dot.cuh`) from the previous release
  tag and from the working patch set on `release.json.base`, and FAILS a comment/whitespace-only change (equal
  normalized token stream); a real code change is reported and allowed, `--strict` fails any change.  It is
  wired into `validate-set.sh` after the rung reconciliation.
* **Compile-warning cleanup across the touch sites (blocks `0000`/`0003`/`0004`/`0007`/`0008`/`0010`/`0012`/
  `0013`/`0014`/`0015`/`0016`/`0019`/`0300`).**  Missing appended interface fields named explicitly in
  Meta/CPU/RPC backend and test initializers (`mem_pool_separate`, `moe_cache_pass_view`); deprecated
  `ggml_flash_attn_ext_has_indexed_bias` -> `ggml_flash_attn_ext_bias_is_indexed` in `fattn-tile.cu`;
  `CUDA_CHECK(cudaMemGetInfo(...))` in `mm.cu`; literal `%%` in the `ggml-cuda.cu` all-reduce INFO line;
  duplicate `static` removed in `fusion-predicates.cuh`; unused `kiB`/`MiB`/`GiB` constants removed from
  `llama-expert-gtt.cpp`/`llama-expert-tier.cpp`; `llama-kv-region.cpp`'s `snprintf` consumes `cost.text`
  through its own `%s`; the second `decode()` path drops the unused `layer_inp_read`/`nextn_read` locals; and
  `tests/test-mtp-draft-vocab.cpp` now uses `llama_batch_ext_init`/`llama_batch_ext_set_embd_state`/
  `llama_process`/`llama_batch_ext_free` instead of the deprecated `llama_batch_init`/`llama_decode`/
  `llama_batch_free`.

**Reproduction and measurement.**  On the r569 tree `archive/work/fa-tu-decoupling/tools/rebuild-matrix.sh`
(`ggml-hip` target, gfx1201) read `ggml.h` **259 objects (100 FA instances)**; the new headers read
`ggml-meta.h` **1**, `ggml-ext.h` **2**, `ggml-hc.h` **1**, `ggml-qsa.h` **1** object (plus their call-site TUs
in `llama`), so a feature-declaration recut no longer touches the whole tree.  `check-hub-header-churn.py`
against `v20-c4b6890f8-r570` reports `ggml.h: 0 token(s) added, 684 removed` (code change, no cosmetic churn);
a synthetic comment/whitespace edit is classified COSMETIC by `--self-test`.

**Verification (tree `312ccaf052aca3db9f02d2196ac2926846e019f1`, derived tip `1d1f91b7e`).**  Clean no-cache
whole-set `all` build (`CCACHE_DISABLE=1 cmake --build build-rocm --clean-first -j 16`) **rc 0, 0 compiler
warnings** (13 `ld.lld` loop-unroll device-codegen notices remain); `validate-set.sh` **PASS** (strict 21/21,
applied tree `312ccaf052`, checksums/counts, 4 rung rows explained 0 unexplained, hub-header churn OK, closure
0, syntax 66 <= ratchet 76, macro-brace clean, credit 0 debt); `check-offline-tests.sh` **PASS** (4
environment-exempt tests, 1 stale-cache refresh); canonical `gate-prefill-logits.sh` **PASS 0.000017 /
99.922 %** (base 10.2); coherence dense 4B `111 chars sha=7e6229b260f6` (long-standing anchor), Qwen4-35B-A3B
UD-Q4_K_XL 2-GPU `-sm layer` `307 chars sha=ec06c5216387`; `check-shlib-symbols.sh` 16/16 resolved;
`check-gen-docs.sh` OK; `check-windows-paths.sh` safe (6597 paths); GPU journal clean; `make-release.sh`
derived tip/tree from a fresh apply at `c4b6890f8`.

**Records:** `patches/README.md` 261219.013 (+ per-block r571 notes); `INVARIANTS.md` r571; `MANIFESTS.md`
check 13 paragraph; `AGENTS.md` verification row; `scripts/README.md`;
`patches/FILE-SET-RETIREMENTS.tsv`; `scripts/check-hub-header-churn.py`; `CONTRIBUTORS.md` (@noctrex).

## 261219.011 (r570) -- issue #563: RDNA2 cross-device slab copies stage through host memory, and the staging pipeline declines a no-events backend (`GGML_CUDA_NO_PEER_COPY`)

**What changed (blocks `0000` + `0016`; no block added or renumbered).**
* **Block `0016` (`ggml/src/ggml-cuda/ggml-cuda-slab.cu`).**  `ggml_cuda_peer_copy_must_stage()` stages a
  cross-device copy through the existing pinned-host `ggml_cuda_peer_copy_staged()` path when either physical
  endpoint is RDNA2 (`GGML_CUDA_CC_IS_RDNA2`) or the runtime answers `cudaDeviceCanAccessPeer` false in either
  direction; `ggml_cuda_slab_peer_copy_ok()` calls it before its slab grant scan and logs one `-lv 4` line per
  physical pair.  Same-device and invalid-ordinal calls fall through to the existing grant logic (the VMM
  selftest's same-device / freed-region arms unchanged).  Issue #563: the reporter's two-card `gfx1030` box wedged
  SDMA (`ring sdma3 timeout`, SMU `No response`) during the first warmup forward, while their
  `-DGGML_CUDA_NO_PEER_COPY=ON` build reached `listening` on the same model.  A successful VMM grant is not proof
  that a raw `cudaMemcpyPeerAsync` can complete on RDNA2.
* **Block `0000` (`ggml/src/ggml-backend.cpp`).**  `ggml_backend_sched_new()`'s pipeline capability check now also
  requires `props.caps.events` on every staging backend.  `GGML_CUDA_NO_PEER_COPY` sets `caps.events = false` and
  its `event_new` returns null; the old check left `pipe_on` true and the first staged split passed a NULL event
  to `ggml_backend_cuda_stage_wait` (the reporter's segfault log).  The pipeline now declines with an INFO line
  naming the cause and the split takes the whole-split upload.

**Reproduction and verification.**  Pre-fix r569 `build-nopeer` (`-DGGML_CUDA_NO_PEER_COPY=ON`): Qwen4-35B-A3B
UD-Q4_K_XL, 1 GPU, `-ncmoe 20`, `MOE_EXPERT_PREFILL_IN_PLACE=0 GGML_SCHED_DEVGATHER=0`, 5237-token prompt + `-lv 4`
-> exit 139 (SIGSEGV) in `ggml_backend_cuda_stage_wait` via `sched_pipe_issue`/`sched_pipe_begin`; after the
guard -> exit 0, `-lv 4` line `pipeline staging off: ROCm0 reports no event support`, and the `-n 16` greedy arm
completes (94 chars sha=`6eb2f35ba14d`).  Default build (build-rocm) text arms unchanged from r569: dense 4B
`634 chars sha=56c8c4e51a4c`, Qwen4 Q4_K_XL 2-GPU `-sm layer` and `-sm tensor` both `593 chars
sha=b1d6f73e511b` (pinned `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`).  Canonical
`gate-prefill-logits.sh`: **PASS 0.000017 / 99.922 %**, GPU journal clean.  the gfx1036 `ggml-cuda-slab.cu` and
`ggml-backend.cpp` objects compile (the full target link was not waited for).  RDNA2 two-card hardware is not present on this box; the reporter's
NO_PEER_COPY observation is the RDNA2 evidence.  Gates and release actions recorded in 261219.012.

**Records:** `patches/README.md` 261219.011 (blocks `0000`/`0016` amendment notes), `INVARIANTS.md` r570,
`CONTRIBUTORS.md` (@kyylvisa, issue #563), `archive/work/issue-563-rdna2-image-hang/` (moved from `wip/`),
`wip/CAMPAIGNS.md`.

## 261219.010 -- HIGH-SPEED.md: the opt-in lossy high-speed one-liner and table

**Docs-only (no patch, `release.json` or gate changed).**  Added [`HIGH-SPEED.md`](HIGH-SPEED.md) for users who
want maximum benchmark numbers and accept changed numerics: it opens with the repo's purpose and its
numeric-fidelity-over-speed default contract, explains that every lossy path is strictly opt-in, then gives a
copy-paste one-liner (`GGML_CUDA_ALLREDUCE=q8ce LLAMA_SEQPAR_GATHER_BF16=1 GGML_CUDA_MMB_BF16_LEGACY=1
GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_I8=1 GGML_CUDA_MOE_KQ_F16=1 GGML_CUDA_MOE_KQ_F16_IQ=1 GGML_CUDA_MMB_HC16=1`)
and a two-column table of each option with a <= 20-word description, plus the arch/pin notes and the legacy lossy
switches deliberately omitted because they are slower than the current exact defaults or A/B-only
(`GGML_CUDA_MMB_DENSE=1`, `GGML_CUDA_MMB_ROUTED=1`, `LLAMA_HC_GATEMIX=2`, `GGML_CUDA_MMB_BF16_DENSE=1`).
Linked from `README.md` (default-on note and "What to read next").  No gates owed (docs-only).

## 261219.009 (r569) -- release actions: tag v20-c4b6890f8-r569, delivery push, fork refresh (tip 617e05cec, tree 416d7fdd), CI green, issue #558 A5 summary + closed, campaign archived

**What was published.**  The r569 resolution commit `f7469e21d1bfd176f7557f54c8460f5f00944297` on delivery `main`
(applied tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`, derived tip `617e05cec`, `validate-set.sh` PASS, 20
official + 1 temporary = 21 default, 0 optional) carries `release.json` `release=v20-c4b6890f8-r569` (A5 exact
F32 seqpar gather wire default ON, Qwen4 full-batch MMB dispatch hint, blocks `0000` + `0006` + `0012`).  Annotated
tag **`v20-c4b6890f8-r569`** (tag object `866d4feb`) was placed on `f7469e21` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).  CI: `Release patch set` and both `Validate delivery set` runs
(tag and main) completed **success**.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614` == `release.json`, deterministic tip
`617e05cecb465a473fd8eb772573ed5fc860f52f` == `.tip`; gates green (shlib 16/16, canonical prefill-logit 0.000017 /
99.922 %, GPU journal clean); force-with-lease replaced `2601c33a0` on the personal fork (`rdna-boosts` only) and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`617e05cecb465a473fd8eb772573ed5fc860f52f`.

**Container images.**  `scripts/build-containers.sh --verify-only` at 09:13 and 09:14 read **3/6 present** (the
versioned r569 tags missing; moving tags still point at r568 `sha256:5a9cff71e1f8`) — the off-host `radiance`
watcher image build was still pending when the session moved on per the maintainer; **re-run
`scripts/build-containers.sh --verify-only` after the watcher finishes and confirm 6/6 r569 tags + module
coverage**.

**Issue #558.**  A5 summary comment `#issuecomment-7869477325` posted (exact F32 seqpar default + matrix, Qwen4
full-batch MMB dispatch hint, per-site BF16 exploration declined, performance numbers, gates, release/fork tip,
container verification pending, campaign archive path) and **issue #558 closed** as completed (all Tier A items
A1-A8 resolved).  Remaining `TODO` #474 items are policy/record work only.

**Campaign archived.**  `wip/correctness-audit-2026-12-15/` moved whole to
`archive/work/correctness-audit-2026-12-15/` (with its resolution records, checkpoints, handover and logs),
references updated throughout the records, and the active row removed from `wip/CAMPAIGNS.md` (an ARCHIVED note
added at the top).  The exact-wire overlap campaign `wip/seqpar-gather-overlap/` stays open as the follow-up
scoping note; `TODO` #474 stays open for the remaining policy/record items.

## 261219.008 (r569) -- correctness audit A5 resolved: exact F32 seqpar gather wire default ON (bit-identical to seqpar off), Qwen4 full-batch MMB dispatch hint

**Local release tree ready for maintainer sign-off; no delivery commit/tag/push, fork refresh, container publish or issue #558 comment yet.**  A5 (`LLAMA_SEQPAR`) was the sole remaining Tier A audit item.  Blocks amended: `0012` (`src/models/qwen4exp.cpp`: exact F32 gather wire default ON — `LLAMA_SEQPAR_GATHER_BF16=1` stays the opt-in lossy A/B arm with `GGML_SEQPAR_GATHER_ROUND=1` its round-only control; shared-expert gate marked with the full token count under seqpar), `0000` (`ggml_mul_mat_set_full_tokens` API storing the full batch token count in `op_params[2]`; unmarked/OFF graphs unchanged), `0006` (`ggml_cuda_mmb_supported_mm` reads the hint for its token-count floors while shape/grid keep the local slice).  New `release.json` is **`v20-c4b6890f8-r569`** (base `c4b6890f8`, derived tip `617e05cec`, tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`; local working chain tip `08065618b`); `validate-set.sh` PASS.

**Exactness matrix** (default F32 wire vs pre-change r568 `LLAMA_SEQPAR=0` bases; Flash-Next GSQ-IQ3_XXS 2x gfx1201 ROCm 10.2 `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 -sm tensor -ncmoe 47 -ot per_layer_token_embd.*=CPU`, plus noted): gate point -0.000000 / 100.000 %; ub1024/2048/4096 -0.000000 / 100.000 %; ub2048 ctx2048 ch10 0.000000 / 99.990 % (base top-tie, sha256 `826b56e7…` unchanged); 3 devices -0.000000 / 100.000 %; `LLAMA_SEQPAR_RS=0` -0.000000 / 100.000 %; `-sm relaxed-tensor` -0.000000 / 100.000 %; `GGML_CUDA_ALLREDUCE=ce` -0.000000 / 100.000 %; GSQ-RCO-IQ3_S/IQ4_NL PROJFIX/STEW675-IQ4_NL 100.000/100.000/99.961 % (base top-tie); Qwen4-35B-A3B UD-Q4_K_XL ub512/1024/2048, UD-IQ4_XS, Q8_0 3 dev all 0.000000 / 100.000 %.  Greedy text: Flash-Next OFF = F32 default `91ef8940d66e` (BF16 `80e0fa129344`), Qwen4 UD-Q4_K_XL OFF = F32 default `f6dca7b22ebd`.  **Qwen4 divergence found and fixed:** UD-Q4_K_XL/UD-IQ4_XS/Q8_0 read 0.020393 / 94.608 %, 0.023367 / 94.902 %, 0.021819 / 93.971 % at ub512 because the F32 shared-expert gate (`ffn_gate_inp_shexp`) crossed the MMB `min_t` 512 floor on the token-local `T/n` slice (`GGML_CUDA_MMB_MIN_T=256` restored 0.000000; `GGML_CUDA_MMB_TINY_M=0` OFF read 0.020393; `GGML_CUDA_MMB_Q80_I8=0` OFF -0.000000); the full-token hint fixes the whole class.  Per-site BF16 wire explored and declined (attention-only 0.012924, FFN-only 0.012326, both 0.012732 KLD).

**Performance** (interleaved, `llama-bench -n 0 -b 4096 -ub 4096 -r 2`): F32 default +8.8-9.0 % over OFF on 2 devices at p8192/p31500 (auto and ce), +4.3-5.4 % on 3, and 4.1-4.8 % (2 dev) / 7.1-7.3 % (3 dev) below the lossy BF16 arm; `llama-batched-bench -npl 1,4,8` prefill +5.4 / +11.0 / +11.4 % with decode flat.  The ~4 % is PCIe link bytes (96 gathers/ubatch x `[2560,T]` F32 ~2.0 GiB/rank at ub4096; raw peer copy 14/27 GB/s one-way/bidirectional); PEER/direct-copy declined (r165 decode host cost), structural byte ideas documented; new campaign `wip/seqpar-gather-overlap/` opened for the exact compute/DMA overlap route.

**Gates**: `scripts/gate-seqpar.sh` re-cut PASS (default exact F32 arm -0.000000 / 100.000 %, opt-in BF16 0.012732 / 96.461 % == round-only control, ON text == OFF text, census non-vacuous, inertness/floor/relaxed arms, GPU faults clean; `A5-final-261219.log`); `gate-prefill-logits.sh` canonical 0.000017 / 99.922 % PASS + all A5 matrix points; whole-set `all` build rc 0; `validate-set.sh` PASS; `check-rung-file-sets.py --old v20-c4b6890f8-r568` 0 unexplained; `check-block-closure.py` 0; `check-block-syntax.py` 66 == ratchet; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean.  Comm/meta gather code not changed, so q8ce/module gates not owed.

**Records:** `archive/work/correctness-audit-2026-12-15/RESOLUTION-A5.md`, `A5-CHECKPOINT.md`, `HANDOVER.md`, `README.md`, `A5-final-261219.log`, `A5-matrix-261219.txt`; `benchmarks/2026-12-19-seqpar-f32-exact.md`; `wip/seqpar-gather-overlap/README.md`; `MANIFESTS.md` gate 12; `ENVIRONMENT.md`/`DIAGNOSTIC.md` §21; `GREEDY-PURITY.md` §92/§125; `INVARIANTS.md` r569; `patches/README.md` 261219.008; `TODO.md` #474; `wip/CAMPAIGNS.md`.  **Issue #558 stays open** until A5 is released.

## 261219.007 (r568) -- correctness audit A5 preparation: r568 baseline recorded; F32 gather wire is bit-identical to seqpar off on the gate point

**Docs-only preparation; no delivery source, patch, release.json or container changed.**  A5 (`LLAMA_SEQPAR`) is
the sole remaining Tier A item after A1/A2/A3/A4/A6/A7/A8.  Ran `./scripts/gate-seqpar.sh --record` on the r568
tree (`22c63e23e9cc4595624eac1f8581c36ef3354720`, tip `2601c33a0`; raw log
`archive/work/correctness-audit-2026-12-15/A5-baseline-261219.log`): **PASS rc 0**.  Model
`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS`, 2x R9700 gfx1201, ROCm 10.2, `MOE_EXPERT_HEATMAP=load
ROCBLAS_USE_HIPBLASLT=0`, `-sm tensor -ncmoe 47 -ot per_layer_token_embd.*=CPU`: OFF text `91ef8940d66e`, ON
default BF16 text `80e0fa129344`, relaxed-tensor == ON, inertness arms identical.  **Key finding (supersedes the
r291/r485 numbers on the r568 exact-default chain):** F32 gather wire (`LLAMA_SEQPAR_GATHER_BF16=0`) vs
`LLAMA_SEQPAR=0` base at the ub512 gate point is **-0.000000 / 100.000 %** (bit-identical), and `0.000000 /
99.990 %` at ub2048/ctx2048/ch10; the shipped BF16 wire is **0.012732 / 96.461 %** (same-kernel `-ub 256` control
0.010572 / 96.863 %, round-only control identical).  F32-wire ablations (`LLAMA_FUSED_HC_MIX=0`,
`LLAMA_FUSED_DSV4_HC_PRE=0`/`POST=0`, `GGML_CUDA_MMB=0`, `GGML_CUDA_DISABLE_FUSION=1`, `LLAMA_SHEXP_FIRST=0`) all
keep the bit-identical result.  Throughput on r568 (`llama-bench -n 0 -b 4096 -ub 4096`, interleaved, p31500):
OFF 2238.2/2313.8, F32 2441.6/2477.5, BF16 2550.8/2554.9 t/s (p8192: OFF 2424.4/2460.2, F32 2639.9/2666.8, BF16
2763.9/2774.6) — F32 is +8.1 % over OFF and ~3.8 % below the lossy BF16 arm.  Bases recorded in
`~/.cache/rdna-boosts/gates/` (filenames/sha in `A5-CHECKPOINT.md` §2; do not re-record them on a candidate).

**Prepared for next session:** `archive/work/correctness-audit-2026-12-15/A5-CHECKPOINT.md` (item, baseline, bases,
throughput, likely resolution: F32 wire default ON in block 0012, keep BF16 as opt-in lossy arm, verify 2/3 devices
ub512..4096/models/arches, recover/report the wire gap, re-cut `gate-seqpar.sh`, full gate/record list),
`A5-baseline-261219.log`, `HANDOVER.md` continuation prompt, campaign `README.md`, `TODO.md` #474,
`wip/CAMPAIGNS.md`.  **A5 remains open; issue #558 stays open; r568 release/tag/fork/containers untouched.**

## 261219.006 (r568) -- release actions: tag v20-c4b6890f8-r568, delivery push, fork refresh (tip 2601c33a0, tree 22c63e23), containers verified 6/6, issue #558 A6 summary

**What was published.**  The r568 fix/records commit `925a8145ed5927e98de12ec303e8c575b2d0d75f` on delivery `main`
(applied tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`, `validate-set.sh` PASS, 20
official + 1 temporary = 21 default, 0 optional) carries `release.json` `release=v20-c4b6890f8-r568` (exact-order
GSU1+GSU3 BF16 dense MMB in block `0006` + the block-`0000` load-time legacy hint).  Annotated tag
**`v20-c4b6890f8-r568`** (tag object `82ff8f0b`) was placed on `925a8145` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).  CI: `Release patch set` (50486450879) and both `Validate delivery
set` runs (50486450820 for the tag, 50486449547 for main) completed **success**.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `22c63e23e9cc4595624eac1f8581c36ef3354720` == `release.json`, deterministic tip
`2601c33a0a5ff1742ed2b531ec7c1c15dd319088` == `.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit
0.000017 / 99.922 %); force-with-lease replaced `a4a57ac91` on the personal fork and `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`2601c33a0a5ff1742ed2b531ec7c1c15dd319088`.

**Container images.**  The r567 watcher build succeeded at 05:03:44 (`attempt 2/3`, closing auto-filed issue
#570), superseding the 03:52 missing-tag record in 261219.004.  The r568 watcher picked up the tag at 06:20:02
and pushed at 06:32:05; `scripts/build-containers.sh --verify-only` then read **6/6 tags PRESENT** at moving-tag
sha256 `5a9cff71e1f8`, module coverage covering all 11 image arches (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103
gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`) -- **OK: all 6 tags for v20-c4b6890f8-r568 resolve and every
moving tag carries this release**.

**Issue #558.**  A6 summary comment `#issuecomment-7866934236` posted covering the exact-order GSU1+GSU3 fix,
the gate table (pinned 0.000000 / 99.992 %, hipBLASLt-on 0.000000 / 100.000 %, canonical 0.000017 / 99.922 %,
legacy 0.011824 / 96.638 %, greedy/width/backend-ops/remote A8), the exactness-vs-WMMA performance analysis, the
load-time stderr hint for `GGML_CUDA_MMB_BF16_LEGACY=1`, and the scope note that the exact BF16 dense mode is
RDNA4-only while gfx1100/gfx1151 have the A7/A8 exact quantized dense/routed paths and keep generic BF16 dense
opt-in.  Issue #558 stays **OPEN** while A5 (`LLAMA_SEQPAR`) remains open.

## 261219.005 (r568) -- correctness audit A6 follow-up: load-time hint for the BF16 dense legacy arm; block 0000 amended, final r568 tree regenerated

**What changed.**  `src/llama-model.cpp` (block `0000`; no block added/renumbered): at the end of
`llama_model_base::load_tensors` (after a real load; `no_alloc` fit probes return before it), when
`ROCBLAS_USE_HIPBLASLT=0` on an RDNA4 device and the model has >= 8 MiB of eligible BF16 dense MMB weights in a
non-host device buffer (2-D BF16, `view_src == nullptr`, `K % 64 == 0`, `M >= 8`, `token_embd` skipped; Meta
tensor-split devices unwrapped and the arch parsed from the backend description `(gfxNNNN)` token), print one
`warn:` line to **stderr** with the tensor count/MiB (full 2-device Flash-Next pinned load: 340 tensors / 1449.4
MiB), the exact-order default, `GGML_CUDA_MMB_BF16_LEGACY=1`, the measured pinned Flash-Next benefit (~3110 vs
~2537 t/s: +23 % over exact, +45 % over pinned stock) and the fidelity cost (mean KLD ~0.0118 / same-top-p
~96.6 % against the pinned stock chain, over the 0.005 / 98.0 % limits).  Silent when an arm is already chosen
(`GGML_CUDA_MMB_BF16_LEGACY` set, `BF16_DENSE=0`), when `GGML_CUDA_MMB=0` or `GGML_CUDA_MMB_BF16W=0`, when
hipBLASLt is not pinned off, when the eligible weights are not on a GPU (`-ngl 0`), on a model with no eligible
BF16 dense weights or < 8 MiB, and on gfx1100/gfx1151.  Stderr rather than `LLAMA_LOG_WARN` is deliberate:
`llama-cli`'s default verbosity (`LOG_LEVEL_ERROR`) filters library WARN, and this is the channel `common/arg.cpp`
already uses for notices that must be visible without `-lv`.  Block `0006`'s commit message also gained the r568
exact-order note.  Final delivery tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`,
`release.json` `v20-c4b6890f8-r568`.

**Verified.**  Hint printed by `llama-cli` (default verbosity), `llama-perplexity` and `llama-server` on the
Flash-Next pinned point; present on a 2-device `-sm tensor` Meta setup; absent on hipBLASLt unset/`=1`,
`BF16_DENSE=0`, `BF16_LEGACY=0|1`, `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_BF16W=0`, `-ngl 0`, Qwen3.5-4B Q8_0 and
both gfx11 remotes (`fingon`/`halo` synced + rebuilt, 0 hits).  No arithmetic change: pinned KLD **0.000000 /
99.992 % PASS**; canonical **0.000017 / 99.922 % PASS**; greedy pinned local `638 chars sha=9bd5ee1fc23e`
(extraction clean with the hint in the log); remotes gfx1100 `922 chars sha=29c25dbc361b` / gfx1151 `1026 chars
sha=4166b4906a48` unchanged and remote A8 Q5_0 **-0.000005 / 100.000 % PASS** on both.  Whole-set `all` build rc
0; `validate-set.sh` PASS (strict 21/21); rung reconciliation 0 unexplained / 4 new env reads (3 in block `0000`,
`BF16_LEGACY` in block `0006`); closure 0; syntax 66 == ratchet; shlib 16/16; gen-docs OK; GPU journal clean for
our windows (the only journal fault is the previous session's 05:07 `gsusel` probe).

**Records:** `patches/README.md` 261219.005, `DIAGNOSTIC.md` §10.2, `ENVIRONMENT.md` §10.2, `INVARIANTS.md` r568,
`README.md`, `MANIFESTS.md` gate 06, `GREEDY-PURITY.md` §44/§124, `TODO.md` #474,
`benchmarks/2026-12-19-mmb-bf16-exact-order.md` §9, campaign `RESOLUTION-A6.md`/`A6-CHECKPOINT.md`/`HANDOVER.md`/
`README.md`, `wip/CAMPAIGNS.md`.  **A5 (`LLAMA_SEQPAR`) remains open; issue #558 stays open.**

## 261219.004 (r568, pending sign-off) -- correctness audit A6 resolved: exact-order GSU1+GSU3 BF16 dense MMB is bit-identical to the pinned chain; block 0006 amended and delivery tree regenerated locally

**What A6 was.**  On RDNA4 with `ROCBLAS_USE_HIPBLASLT=0`, `GGML_CUDA_MMB_BF16_DENSE` routed qwen4exp's BF16 dense
GEMMs to MMB's BF16 WMMA/tiny-M kernels, whose summation order differs from the pinned rocBLAS/TensileLite chain.
Flash-Next GSQ-RCO-IQ3_S pinned baseline: default vs pinned stock (`BF16_DENSE=0`) **0.011824 / 96.638 % FAIL**;
`TINY_BF16_XH=0` 0.012474 / 96.760 %; `TINY_M_BF16=0` 0.012710 / 96.817 %; any subset on MMB still ~0.012.

**Fix (block `0006` amended, `ggml/src/ggml-cuda/mmb.cu` only; `mmb.cuh` unchanged; no block added or
renumbered; block `0006` commit rewritten and later blocks replayed; patches/ and release.json regenerated
locally, tree `799eb649e0413948021df022f75650e5aa17e15d`, derived tip `a8b632f9f`, release `v20-c4b6890f8-r568`).**
The pinned path now uses exact-order FP32-FMA kernels: `mmb_bf16_exact_kernel` for the measured GSU1 order
(cyclic StaggerU DepthU=8 blocks, sequential `fmaf`; 64x128 8x8 128-thread tile with 203 VGPR/no spills for
large grids, 64x64 4x4 256-thread tile below `3*nsm` workgroups) and `mmb_bf16_exact_gsu3_kernel` for the measured
GSU3 + PostGSU3 order (K blocks of 16 dealt by `block % 3`, `(p0+p1)+p2`).  Selection boundaries were measured
in-process against rocBLAS (K=64..10240, M=1..140, N=33..4096): decline `T<=64`; `M>64` -> GSU1; `M==64 &&
T<128` -> GSU1; `M<=64` otherwise `K>=768` -> GSU3, `K<768` -> GSU1 (K=512 GSU1 vs K=768 GSU3 confirmed; the
`M=64, T=65..127` GSU1 window fixed a real boundary bug in the earlier candidate).  `GGML_CUDA_MMB_BF16_DENSE=0`
remains stock; `GGML_CUDA_MMB_BF16_LEGACY=1` restores the old divergent WMMA/tiny arm (A/B only; `TINY_M_BF16`,
`TINY_BF16_XH`, `SMALL_TILE`, `PRODUCER_BF16` still govern it).  The experimental `BF16_WMMA` and `BF16_DOT2`
arms were removed from the delivery (record in `A6-exact-opt-wip.patch`).

**Track 1 (fast lossy WMMA) closed with the ceiling measured.**  Any 16-term WMMA dot changes the FP32
association (rotated WMMA 0.013540 / 96.565 %, `v_dot2_f32_bf16` 0.012987 / 96.597 %); a bit-exact WMMA use
would have to put one product per 16-wide K dot (16x waste), and the old WMMA arm is only 1.23x faster than the
exact kernel (3109.6 vs 2537.4 t/s), so that ceiling is ~13x slower than scalar FMA.  No feasible exact or
error-corrected WMMA scheme exists; stopped track instead of churning.

**Track 2 (exact FMA optimisation) — bit-identical throughout, standalone `diff=0` on the full 28-shape sweep.**
The 8x8 64-accumulator 128-thread tile raised the large kernel from ~50-55 % to **63-70 % of the measured
12.9 TMAC/s FP32 FMA peak** (`vfmapeek`; the earlier 11.6 figure was a scalarised loop); the 1:4 widen-ALU/FMA
ratio caps a perfectly packed loop near 80 %, and panel load+barriers are ~3-7 %.  Rejected with measurements:
32-acc layouts, `uint2` 4-K loads (spills), FP32/hybrid LDS (2x load instructions), double-buffering/prefetch
(panel load ~3 %), BK16/BK64, 256-VGPR super-tiles, higher min-block limits.  Standalone new kernel is 1.27-1.75x
faster than pinned rocBLAS across the model shapes.

**Verification (final tree; delivery patches/release regenerated locally, NOT committed/tagged/pushed — sign-off
owed).**  Pinned default vs pinned stock base `r336-pinned-stock.kld`: **0.000000 / 99.992 % PASS** with the
candidate `.kld` **byte-identical** to the base (sha256 `9c06af09...`; stock-vs-stock `a6-self-pinned-stock.kld`
also identical; the 99.992 % is the gate's uint16 base-quantization top-tie artifact).  hipBLASLt-on default vs
r567 base **0.000000 / 100.000 % PASS**.  Legacy arms reproduce 0.011824 / 96.638 %, `TINY_M_BF16=0` 0.012710 /
96.817 %, `TINY_BF16_XH=0` 0.012474 / 96.760 %.  Census 0 hipBLASLt-on / 160 exact lines pinned (80 gsu1 + 80
gsu3) / 0 pinned `BF16_DENSE=0` / 0 exact + 80 old pinned legacy.  Greedy all four arms `638 chars
sha=9bd5ee1fc23e`; width probe `P=4096 ub=2048` PASS maxdiff 0, hashes identical to stock; `test-backend-ops -o
MUL_MAT` 3070/3071 (known `f16 n=2105344`); canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**.
Remotes `fingon` gfx1100 / `halo` gfx1151 source synced + rebuilt: A8 Q5_0 **-0.000005 / 100.000 % PASS**, greedy
`922 29c25dbc361b` / `1026 4166b4906a48` unchanged.  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict
21/21, tree `799eb649...`); rung reconciliation 0 unexplained / 1 new (`GGML_CUDA_MMB_BF16_LEGACY`); closure 0;
block syntax 66 == ratchet; shlib 16/16; gen-docs OK; final gate windows GPU-journal clean (the session's only
journal fault was the standalone `gsusel` sweep probe at 05:07, buffer sized for M<=64 while walking M<=140;
fixed and rerun, not a delivery binary).

**Performance (pinned, prose 5246, `--lazy-mode off`, interleaved 2 rounds/4 runs each):** stock 2145.1 t/s,
**exact default 2537.4 t/s (+18.3 % vs stock; +2.8 % over the r567 checkpoint exact 2467.1)**, old WMMA legacy
3109.6 t/s (-18.4 % vs legacy — the exactness price of the scalar FMA roofline).

**r567 container verify at 03:52 still FAILED 3/6 present** (r567 versioned tags missing, worker
inspection/retry needed; no worker action taken here).  Records: `benchmarks/2026-12-19-mmb-bf16-exact-order.md`,
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A6.md`, `A6-CHECKPOINT.md`, `HANDOVER.md`, campaign `README.md`,
`TODO.md` #474, `INVARIANTS.md` r568, `GREEDY-PURITY.md` §44 addendum/§124, `DIAGNOSTIC.md` §10.2,
`ENVIRONMENT.md` §10.2, `MANIFESTS.md` gate 06, `patches/README.md` 261219.004, `wip/CAMPAIGNS.md`.
**A5 (`LLAMA_SEQPAR`) remains open and untouched; issue #558 stays open.**

**Amendment (261219.005):** the maintainer's decision kept exact-order GSU1+GSU3 as the default and
`GGML_CUDA_MMB_BF16_LEGACY=1` as the documented faster-but-divergent A/B arm; the block-`0000` load-time stderr
hint was added on the same r568 release, moving the final tree to `22c63e23e9cc4595624eac1f8581c36ef3354720`
(derived tip `2601c33a0`).  See 261219.005.

## 261219.003 (r567) -- correctness audit A6 baseline + redirected fix plan (exact-order BF16 dense MMB); r567 container verify still missing

**A6 baseline (RDNA4 gfx1201, ROCm 10.2, Flash-Next GSQ-RCO-IQ3_S pinned point `--device 0,2 --sm tensor --ctx 8192
--chunks 3 --ub 4096 --extra \"-ncmoe 47 -lme 47 --load-mode dio\" --pin ROCBLAS_USE_HIPBLASLT=0`).**  Base recorded
with `GGML_CUDA_MMB_BF16_DENSE=0` (pinned stock), PPL 2.7322, sha256 `9c06af09...`
(`~/a6-probe/bases/r336-pinned-stock.kld`).  Default vs pinned stock **0.011824 / 96.638 % FAIL**;
`GGML_CUDA_MMB_TINY_BF16_XH=0` 0.012474 / 96.760 %; `GGML_CUDA_MMB_TINY_M_BF16=0` 0.012710 / 96.817 %;
`GGML_CUDA_MMB_PRODUCER_BF16=0` identical to default (0.011824 / 96.638 %).  Census `GGML_CUDA_MMB_LOG=1`: 0
BF16 dense launches with hipBLASLt on, 80 (cap) pinned, 0 pinned + `BF16_DENSE=0`.  Greedy text (`code-python`,
seed 42, temp 0, n=24): all three arms `638 chars sha=9bd5ee1fc23e`.  Any partial subset left on MMB still reads
~0.012 KLD (skip router 0.012119; skip small-M 0.012282; skip hc mixer 0.012647; skip all 0.012978), so every BF16
dense GEMM must match the pinned chain.

**Redirected A6 fix (not a fallback).**  The pinned chain's arithmetic was measured: rocBLAS/TensileLite uses
`MT64x32x8_SE_AMAS2...GSU1` (depthU=8, staggerU=32, staggerStrideShift=4, WGM=8) for the large-M shapes with FP32
FMA on widened BF16 operands and a deterministic per-M-tile cyclic StaggerU order (`nb=K/8`, `P=largest power of
two <= nb`, `offset_blocks=(tile & (P/16-1))*16`, blocks `(kb+offset_blocks)%nb`, sequential `j=0..7` inside each
8-K block), verified bit-identical on all tested outputs/tiles (`M=512/10240 K=2560`, `M=320/512 K=10240`,
`M=10240 K=320/640/1280`); small-M shapes (`M=1,4,24`) use `MT128x32x16_SE...GSU3` + `Cijk_S_PostGSU3`.
`mmb_f2bf` matches `__float2bfloat16` (RNE) bit-for-bit on gfx1201.  Next session implements a tiled exact-order
FP32-FMA BF16 dense kernel in block `0006` matching that order for large-M shapes, declining small-M GSU3 shapes
to stock rocBLAS first (or emulating GSU3 later), keeping `BF16_DENSE=0` stock fallback and hipBLASLt-on default
untouched; dual goal bit-identical/rounding-level exact and sustaining as much of the r336 pinned prefill gain as
possible.  Full baseline/design/gates and the fresh-session prompt: `archive/work/correctness-audit-2026-12-15/A6-CHECKPOINT.md`
and `HANDOVER.md`; campaign `README.md`, `TODO.md` #474, `wip/CAMPAIGNS.md` updated.  No delivery source, patch,
release or delivery-contract file changed; docs-only checkpoint.

**r567 container verification.**  `./scripts/build-containers.sh --verify-only` at 03:52 returned **FAILED — 3/6
present**: `full-rocm-10.2-v20-c4b6890f8-r567` and `rocm-10.2-v20-c4b6890f8-r567` MISSING (manifest unknown), module
coverage has no image to grade; moving tags still point at pre-r567 sha256 `8b5885bcffeb`.  Watcher picked up r567
at 03:20; worker inspection/retry needed.

## 261219.002 (r567) -- release actions: tag `v20-c4b6890f8-r567`, delivery push, fork re-cut (tip `a4a57ac91`, tree `0808beb8`), issue #558 A2 summary

**What was published.**  The r567 fix/records commit `d023096807662b6716812e28908c1af462952ba0` on delivery `main`
(applied tree `0808beb8a4b77cdc90955a557d5dc67ead85b4df`, `validate-set.sh` PASS, 20 official + 1 temporary = 21
default, 0 optional, derived tip `a4a57ac91`) carries `release.json` `release=v20-c4b6890f8-r567`.  Annotated tag
**`v20-c4b6890f8-r567`** (tag object `8662cd67`) was placed on `d0230968` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`).  The tag-triggered `Release patch set` (50470023897) and both
`Validate delivery set` runs (50470023869, 50470023081) completed **success**.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `0808beb8a4b77cdc90955a557d5dc67ead85b4df` == `release.json`, deterministic tip
`a4a57ac917a73be6b8d2a23ff45a9e7ff715aac6` == `.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit
0.000017 / 99.922 %); force-with-lease replaced `e93e0195d` on the personal fork, and `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `a4a57ac917a73be6b8d2a23ff45a9e7ff715aac6`.

**Container images.**  The r566 worker build finished after the 00:05 verify check (`watch.log`: `v20-c4b6890f8-r566
pushed` at 00:08); that check had read 3/6 present while the versioned tags were still absent, and r566 was not
re-verified after `release.json` moved to r567.  The `radiance` watcher picked up **r567** at 03:20 (`new release
v20-c4b6890f8-r567 (last built: v20-c4b6890f8-r566); building (attempt 1/3)`) and is building the published ROCm
10.2 `full` image; `scripts/build-containers.sh --verify-only` should be re-run once it finishes (immediate check at
03:20 read 3/6 present, versioned r567 tags absent while building).

**Issue #558.**  A2 summary comment `#issuecomment-7864556193` posted to the correctness-audit issue covering the
r567 exact Q8_0-up fused hc mixer (blocks `0010` + `0012`), the 0.000000 / 100.000 % table across Qwen4
UD-Q4_K_XL in-domain ub 8 layer/tensor, STEW675-IQ4_NL lowrank-320 and gfx1100/gfx1151, the `mix_op` HARD
`gate-hc-fusions.sh` PASS both splits and `band320-rows-exact` census, the record-contradiction reconciliation,
the performance table, the restore switches, the release checks, and the campaign status: A1, A2, A3, A4, A7 and A8
resolved; A5 and A6 still open; issue #558 left open.

Record: `WORKLOG.md` 261219.001-.002; `archive/work/correctness-audit-2026-12-15/RESOLUTION-A2.md`;
`benchmarks/2026-12-19-hc-mix-q8-exact.md`; logs `~/gate-a2-local/logs/fork-refresh-r567.log`,
`~/gate-a2-local/logs/issue558-r567.log`.

## 261219.001 (r567) -- correctness audit A2 resolved: the Q8_0-up fused hc mixer made bit-identical to the chain and kept default ON (blocks `0010` + `0012`)

**What was wrong.**  Item **A2** of `archive/work/correctness-audit-2026-12-15/AUDIT.md` / `AUDIT-r542.md`: the default-on
Q8_0-up fused hyper-connection mixer (`LLAMA_FUSED_HC_MIX`) was its own arithmetic.  The pre-A2 Qwen4 UD-Q4_K_XL
in-domain point at the only ubatch that reaches the fused band (`--ctx 2048 --chunks 8 --ub 8`) read **0.007951 /
97.214 %** on 2-device `-sm layer` and **0.007472 / 97.617 %** on 3-device `-sm tensor` against the true chain
(greedy 256 layer default `1019 a5a711bf8bbd` vs chain `1108 9cf3ea554a81`; tensor `927 b0ff1b1b318a` vs `971
ddf47480161c`).  The audit's record contradiction is reconciled in the benchmark record: the **0.0226 / 93.9 %**
row is the **Q8_0-up** class on UD-Q4_K_XL at wikitext `-c 512 -b 512 -ub 8 --chunks 64` on gfx1100; the
**0.000000 / 100 %** "inject half" row is the **BF16-hc** class (GSQ-IQ3_XXS, BF16 hc weights/up, BF16 kernel
family) at 20 × 512 wikitext `-sm tensor` — a different class, arm and point.  The BF16 mixer stays the
rounding-level soft gate arm; the Q8_0-up row is superseded by the exact path.  `AUDIT.md` / `AUDIT-r542.md` are
dated snapshots and were not rewritten.

**What landed.**  Blocks `0010` + `0012`, no block added/renumbered:
* **Block `0010` (`ggml/src/ggml-cuda/hc-mix.cu`, `ggml/src/ggml.c`, `ggml/include/ggml.h`).**
  `hc_mix_down_dots_exact<NT, NW, BPR>` (shared by Q8_0-up and Q6_K-up) now uses the chain's per-arch
  `mul_mat_vec_q_ksplit` nwarps (**RDNA4 long-K 1 / short-K 8, RDNA3_5 2, RDNA3_0 8**), gains an optional per-group
  `y_v` finisher (one 32-row completion counter; one warp quantizes `silu(lo/hc)` for every token with
  `hc_mix_quant_v_exact`'s arithmetic) and templates `BPR = 320` beside `256` (Flash-Next `hc_dim 10240`).
  `hc_mix_up_collapse_q8_rows8` becomes `hc_mix_up_collapse_q8_exact<NT, QV, Q6K, BPR>` (BPR 8/10): at BPR 10
  (lowrank 320) the chain's two-warp ksplit map is `x[a] = d[a] + (a < 2 ? d[8+a] : 0)` before the xor 16,8,4 /
  xor 2,1 butterfly; BPR 8 (lowrank 256) is unchanged.  The exact Q8_0 path runs on the default fast shape
  (lowrank 256/320, inject null or Q8_0, `up_rows && fuse && down_mt`, hc 4); the old Q8_0 A/B knobs
  (`GGML_CUDA_HC_UP_ROWS=0`, `_UP_PRELOAD=0`, `_MIX_PREQ=0`, `_UP_FUSE=0`, `_DOWN_MT=0`) restore the previous
  kernels for A/B evidence, and `LLAMA_FUSED_HC_MIX=0` is the chain fallback.  The up census adds
  `band320-rows-exact`; `qv` stays lowrank-256 only (the lowrank-320 path uses the down-launch `y_v` finisher,
  because computing v in every up block cost ~4-8 % decode).  `ggml.h`/`ggml.c` comments now claim exactness only for
  the Q8_0-up/Q6_K-up mixers.
* **Block `0012` (`src/models/qwen4exp.cpp`).** Comment-only: `build_hc_mix` records both exact fused mixers,
  `LLAMA_FUSED_HC_MIX=0` the chain fallback for both and `LLAMA_HC_MIX_Q6K=0` for the Q6_K pair.

**Verification (tree `0808beb8a4b77cdc90955a557d5dc67ead85b4df`, derived tip `a4a57ac91`).**  Qwen4-35B-A3B UD-Q4_K_XL
in-domain (`--ctx 2048 --chunks 8 --ub 8`, base PPL 2.0112/2.0113) layer and tensor **-0.000000 / 100.000 % PASS**;
Flash-Next STEW675-IQ4_NL lowrank-320 (`ctx 512`, ch 2, `ub 8`, base PPL 2.9821) **-0.000000 / 100.000 % PASS**;
remotes `fingon` gfx1100 Q4_K_M **-0.000000 / 100.000 % PASS**, `halo` gfx1151 Q8_0 **0.000000 / 100.000 % PASS**.
Greedy 256 default == chain on every arm: Qwen4 Q4_K_XL layer `1108 9cf3ea554a81`, tensor `971 ddf47480161c`;
STEW675 layer `436 01e567764365`, tensor `438 f346d80be400` (pre-A2 mix was `438 f346d80be400` on layer); `fingon`
`922 29c25dbc361b`; `halo` `1026 4166b4906a48`.  Oracles: `test-backend-ops -o HC_MIX -o HC_COMBINE_MIX`
**23/23** on gfx1201 and both remotes; `test-logits-width-probe` Q4_K_XL `P=1024 ub=512` flat+boundary **PASS
maxdiff 0**; censuses `lowrank256-rows8 ... qv=1 w_up=q8_0` / `band320-rows-exact ... qv=0 w_up=q8_0`, controls
`silu-dot-generic` / `band320-unfused`; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**;
`gate-hc-fusions.sh` PASS on STEW675 both split states with `mix_op` **HARD** on exact Q8_0/Q6_K classes and
re-derived anchors (`fusedmixer/local` all **436 `01e567764365`**, `fusedmixer/meta` all **438 `f346d80be400`**,
post+rms census non-vacuous); `validate-set.sh` PASS (strict 21/21, tree `0808beb8…`, closure 0, block syntax 66 ==
ratchet); `check-rung-file-sets.py --old v20-c4b6890f8-r566` **0 unexplained / 1 new**; `check-shlib-symbols.sh`
16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean; whole-set `all` build rc 0.

**Performance (`--lazy-mode off`, interleaved old-divergent r566 vs exact r567).**  Qwen4 Q4_K_XL 2-device layer
tg64 75.33/75.28 vs 76.17/76.09 (**-1.1 %**), pp flat/noisy; 3-device tensor tg64 100.48/100.97 vs 101.63/101.85
(**-1.0 %**), pp flat; STEW675 lowrank-320 3-device layer tg64 46.57/46.93 vs 46.10/46.26 (**+1.2 %**), pp512
2555.53/2552.39 vs 2546.12/2534.37 (+0.5 %).  Remotes: `fingon` gfx1100 Q4_K_M tg64 134.38/134.15 vs 131.44/134.22
(flat/slightly better, pp128 1696/1776 vs 1624/1790); `halo` gfx1151 Q8_0 tg64 47.17/47.12 vs 49.30/49.30 (**-4.4 %**,
pp128 880/866 vs 860/856 +1.7 %), the same iGPU exact-spread class A1 recorded (-4.2 %).  Record:
`benchmarks/2026-12-19-hc-mix-q8-exact.md`.

**r566 container image verification (off-host worker).**  `scripts/build-containers.sh --verify-only` run
2026-12-19 00:05 read **FAILED: 3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present**: the four
moving/point tags are present (`full-rocm-10.2`, `full-rocm-10.2-c4b6890f8`, `rocm-10.2`, `latest`, sha256
`c7d4ca720d83`) but the three versioned `v20-c4b6890f8-r566` tags (`full-rocm-10.2-v20-c4b6890f8-r566`,
`rocm-10.2-v20-c4b6890f8-r566`, and its module-coverage check) are missing — the `radiance` worker build of the
r566 image had not finished (or did not publish) at that time; re-run `--verify-only` once the worker finishes.
Nothing in this session published a new image, tag, fork branch or issue comment.

**Next / sign-off gate.**  `patches/` and `release.json` (`v20-c4b6890f8-r567`) are regenerated and `validate-set.sh`
is green.  **STOP for the maintainer's sign-off before the delivery commit/tag/push, fork refresh, new container
verification and issue #558 comment.**  Issue #558 remains open (A5-A6 and the policy/record items remain under
`TODO` #474).  Record: `archive/work/correctness-audit-2026-12-15/RESOLUTION-A2.md`;
`benchmarks/2026-12-19-hc-mix-q8-exact.md`; `INVARIANTS.md` r567; `DIAGNOSTIC.md` §7.4/§59; `ENVIRONMENT.md`
§7.4/§59; `GREEDY-PURITY.md` §61/§123; `MANIFESTS.md` gate 9; `patches/README.md` 261219.001; `TODO.md` #474;
`wip/CAMPAIGNS.md`; campaign README/HANDOVER.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
