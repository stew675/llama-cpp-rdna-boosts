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

## 261210.025 (r476) -- the release actions: `main` 83b1e8ba, tag `v19-8e821c729-r476`, the fork branch re-cut to `.tip`, images verified, and the `.tip` trap caught once

* **Delivery repo.** `main` carries the promotion commit `4d109dee` (block `0013` amended + the gate arm + the docs +
  the re-cut artifacts), then `7ab4bb87` (the `.tip` correction, below) and `83b1e8ba` (block `0013`'s measured size).
  `release.json` = `v19-8e821c729-r476`, base `8e821c729`, tip `b4a3c9384`, tree `edbcd8d8b`, optional trees
  `058cd5b3f` / `302f4bafc`, optional-all `24e16c46f`.  CI on the final commit: "Release patch set" **success**
  (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS` published), "Validate delivery set"
  **success** on the tag and on `main`.
* **The `.tip` trap fired and is recorded.** `release.json.tip` was first written as `1da074fcb` -- the *working
  chain* tip in `~/llama.cpp` after the amend-and-rebase of block `0013`.  Its tree is `edbcd8d8b`, the same tree the
  re-cut produces, but a rebased chain's committer stamps are not reproducible, so `scripts/fork-refresh.sh --push`
  printed **`b4a3c9384`** for the branch.  The rule held exactly as `AGENTS.md` states it (compare trees, never SHAs;
  the branch tip is the only value to record): `release.json` was corrected with `make-release.sh --tip b4a3c9384`, the
  tag was moved to the corrected commit, and the tag re-pushed.  A consumer sees one tag; the record keeps the
  correction rather than pretending the first push was right.
* **Fork.** `scripts/fork-refresh.sh --push --yes` re-cut `rdna-boosts` from `patches/` at `8e821c729` in the clean
  `~/llama.cpp`: 20 patches applied strict, applied tree `edbcd8d8b` (== `.tree`), applied tip `b4a3c9384` (== `.tip`),
  force-with-lease to **the personal fork only**.  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
  reads `b4a3c9384f12…928f` == `.tip`.
* **Images (off-host, worker).**  The `radiance` watcher picked the tag up inside its 10-minute cron window and ran that
  tag's `scripts/build-containers.sh --push --prune --force` -- nothing was built on this box.  `--verify-only` after it
  finished: **all 6 tags for `v19-8e821c729-r476` resolve** at `sha256:b92ca4959d00`, every moving tag (`latest`,
  `rocm-10.2`, `full-rocm-10.2`, `rocm-10.2-8e821c729`, `full-rocm-10.2-8e821c729`) carries this release, and the
  collective module **covers all 11 architectures** (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152
  gfx1153 gfx1200 gfx1201`).
* **Record.** `WORKLOG.md` 261210.024 (the change), `patches/README.md` block `0013`, `DIAGNOSTIC.md` /
  `ENVIRONMENT.md` §3, `INVARIANTS.md` 261210.023, `wip/CAMPAIGNS.md` (PROMOTED), the campaign in
  `archive/work/mtp-host-ingest/`, and the evidence ledger rows against tree `edbcd8d8b`.

## 261210.024 (r476) -- the MTP host h-rows ingest is FIXED and shipped: the drafter's catch-up ingest is now ordered against the target (one barrier, host path only, block `0013`), and the reproducibility gate gains the `rows-host` arm it never had

**Landing.**  Block `0013` amended (the fix is IN the layer, not a new block): `common/speculative.cpp` gains
`mtp_ingest_sync_enabled()` (default 1, `LLAMA_MTP_INGEST_SYNC=0` = the kill switch) and a single
`llama_synchronize(ctx_dft)` after the catch-up ingest, host path only -- so the shipped default (the device ingest,
r473) never reaches it.  The same commit corrects the stale comment above `mtp_dev_rows_enabled()`, which still said
the device path was "NOT the default" and "an opt-in".  `release.json` = `v19-8e821c729-r476`, base `8e821c729`, tip
`b4a3c9384` (the RE-CUT tip -- a working chain's tip carries the same tree with a different id), tree `edbcd8d8b`, optional trees `058cd5b3f` / `302f4bafc`, optional-all `24e16c46f`.

**Why it was never a copy bug** (`INVARIANTS.md` 261210.023, campaign record
[`archive/work/mtp-host-ingest/README.md`](archive/work/mtp-host-ingest/README.md) section O).  The target and the
in-model drafter are two contexts over ONE process-wide expert cache -- the census settles it: `tables=72` for 24 host
layers x 3 roles, i.e. one table entry per (layer, role), so one arena, one residency decision and one remap buffer
for both.  The DEVICE h-rows path orders them with `ev_h_nextn_written`/`ev_h_nextn_read`; the HOST path had no
hand-over at all, so the target's next ubatch ran while the drafter's ingest was still in flight, a slot the ingest
refilled was read by the target's own MoE, and the target got another expert's bytes: its h moved (mean per-row
cosine 0.17 at prompt ubatch 1, ubatch 0 byte-identical) and its logits by max|d| 3.4-5.1 at an UNCHANGED argmax --
which is why the text agreed for ~88 characters and no text arm could localise it.

**The control that makes this ordering and not pacing:** the same 3 ms of extra host time per ingest.  Spent AFTER
the ingest (drafter drains) 4/4 `92021e56ee6e`; spent BEFORE it (drafter still in flight) 4/4 distinct.  Refuted on the
way, each with a census-checked non-vacuity arm: the scheduler's fast async host-input copy (the L.A guard fires and
does not fix it), the nextn readback (settled in every round, never over-read), cold reads (`COLD_UVA=0` reads
`cold=off cold_reaches=0` and still spreads), the host pool (`MOE_HOST_POOL_MIB=0` still spreads), the device remap
(`GGML_MOE_DEVREMAP=0` still spreads), prefill-in-place (inert: it needs the GTT tier) and a device drain before every
cache pass.  Two probes were VACUOUS and are recorded as such rather than quoted: the take-over kill switch (only one
of three sites; census `takeover=6984` against `7056`) and `MOE_HOST_POOL_COLD=0` (it switches the cold SOURCE).

**Measured on the shipped tree** (`edbcd8d8b`, `~/llama-scratch` re-cut from the tag path): host arm 8/8
`92021e56ee6e` (4/4 distinct without the fix); the delivery's main split (2 devices `-sm tensor`) 3/3 distinct
without the barrier and 3/3 with it; arena 4096, `-n 600`, `-ncmoe 48` and `-n 100` all one text; cost over 6 pre-fix
and 8 post-fix runs of one arm 2238.5 -> 2233.1 t/s prompt and 91.1 -> 90.8 generation (the ingest is one call per
prompt ubatch).

**The gate gap, closed.**  `gate-moe-residency-repro.sh` had NO host-rows arm -- every arm ran the device default -- so
the path r473 replaced had no gate at all after the flip, which is exactly how this could sit undetected.  It now has
`rows-host` (`HOST_REPEATS` = 4 fresh processes, every one on the claim text), `--rows-host-only`, and
`LLAMA_MTP_INGEST_SYNC=0` must make that arm FAIL: measured PASS on the new tree and **FAIL 4/4 distinct** with the
kill switch.  Registered in `MANIFESTS.md` gate 65, `scripts/README.md` and `AGENTS.md`'s gate-mapping row.

**Gates (all PASS, recorded in the evidence ledger against tree `edbcd8d8b`):** `validate-set.sh` (base 8e821c729,
20 default + 2 optional, applied tree `edbcd8d8b`); the whole-set `all` build at the tip; `check-rung-file-sets.py`
(20 blocks, 1430 files, 620 envs -- one new, nothing lost); `gate-optional-build.sh` (2 artifacts, tree `24e16c46f`);
`check-gen-docs.sh`; `check-shlib-symbols.sh` (16 libraries); `gate-mtp-dev-rows.sh` (both arms one text
`bbb051e2aeab`, acceptance 87/119); `gate-moe-residency-repro.sh` full (claim 8/8, `rows-host` 4/4, both controls
equal, census `evictions=9048` / acceptance `0.67340`); `gate-spec-purity.sh` (plain == draft-mtp on q8_0 and bf16 at
3 devices); `gate-prefill-logits.sh` (mean KLD **0.000000**, same-top-p 100 % -- a host-path barrier changes no
compute); `gate-host-pool.sh` **at both** `GGML_MOE_DEVREMAP` arms (61/61 checks each); the MTP four-axis protocol
(plain == draft on all four axes, P 33.9->80.5, C 34.3->88.6, R 34.2->64.5, K 34.8->98.9 t/s); `check-gpu-faults.sh`
over the session window (clean -- the journal's 2026-12-09 faults predate this work).

**No follow-up is owed, and that is measured rather than deferred.**  The obvious refinement -- replace the device-wide
drain with a single cross-context event -- was checked against the code before it was recorded as anything: the DEVICE
h-rows path host-blocks at exactly the same hand-over (`llama_context::get_h_nextn_rows` synchronizes
`ev_h_nextn_written`, `set_h_nextn_rows` synchronizes `ev_h_nextn_read`, and both call a full `synchronize()` before
their event has ever been recorded), from three call sites in `common/speculative.cpp` (one upload per ingest, one
readback per accept round).  So the barrier is not a workaround around an unaddressed hazard: it is the device path's
own ordering, applied to the path that lacked it.  What an event version would buy is the difference between a
device-wide drain and one event wait -- already inside the run-to-run spread (2238.5 -> 2233.1 t/s prompt, 91.1 ->
90.8 generation) -- at the cost of new cross-context API surface, so it is neither owed nor filed.

**Record.** `patches/README.md` block `0013` (the r476 note); `DIAGNOSTIC.md` / `ENVIRONMENT.md` §3
(`LLAMA_MTP_INGEST_SYNC`); `INVARIANTS.md` 261210.023; the campaign moved WHOLE to
[`archive/work/mtp-host-ingest/`](archive/work/mtp-host-ingest/README.md) (sections M/N/O carry the refuted partitions
and the fix); `wip/CAMPAIGNS.md` banner; `benchmarks/2026-12-10-mtp-host-rows-repro.md` unchanged (its r473 measurement
stands).

## 261210.023 -- the MTP host-rows nondeterminism is FOUND and FIXED: the target and the in-model drafter share one process-wide expert cache and the host path had no barrier between them; the fix is one barrier per catch-up ingest (+30 lines, block `0013`; LANDED in r476, see 261210.024)

**LANDED IN r476** (261210.024): the maintainer approved landing the fix as an amendment to block `0013`, so this
entry records how it was found and the archived patch
`archive/work/mtp-host-ingest/0001-mtp-ingest-sync.patch` is what became that amendment.  The rest of this entry is
unchanged.  Everything below is on the r474 tree `bf528172` with that one patch applied to
`common/speculative.cpp`.

1. **The carrier is two contexts on one process-wide cache.**  The census settles the structure: `tables=72` = 24
   host layers x 3 roles, i.e. ONE table entry per (layer, role) shared by the target and the in-model MTP drafter,
   with one arena, one residency decision and one `remap_dev` per table -- `g_sem_to_id` keys `(layer, role, device)`
   and there is no context identity anywhere in the cache.  The **device** h-rows path orders the two contexts with
   its own events (`ev_h_nextn_written`/`ev_h_nextn_read`); the **host** path has no hand-over, so the target's next
   ubatch is issued while the drafter's catch-up ingest is still in flight and both churn the same cache.  A slot the
   ingest refills is then read by the target's own MoE, which returns another expert's bytes: the target's h moves
   (mean per-row cosine 0.17 for prompt ubatch 1; ubatch 0 byte-identical) and its logits move by max|d| 3.4-5.1 with
   the argmax equal -- which is why the text agrees for ~88 characters and then diverges.
2. **It is ordering, not pacing -- with the control that proves it.**  Two arms with the SAME extra host time per
   ingest: a 3 ms delay AFTER the ingest (drafter drains) reads **4/4 `92021e56ee6e`**; the same 3 ms BEFORE the
   ingest (drafter still in flight) reads **4/4 distinct**.  This is also the rule for the next session: `-t 1`and a
   whole-region hash both move this window, so neither is a partition (see 261210.020).
3. **The fix:** on the host h-rows path only, `llama_synchronize(ctx_dft)` once per catch-up ingest, with
   `LLAMA_MTP_INGEST_SYNC=0` as the kill switch (`mtp_ingest_sync_enabled()`), placed where the ingest returns to the
   target.  The ingest is one call per prompt ubatch, so it costs nothing per generated token: measured over 6
   pre-fix and 8 post-fix runs of the same arm, prompt **2238.5 -> 2233.1 t/s** (-0.24 %) and generation **91.1 ->
   90.8** (-0.3 %), both inside the run-to-run spread.
4. **Validated:** host arm **8/8 `92021e56ee6e`** (was 6 distinct in 6); **`gate-moe-residency-repro.sh` PASSES on the
   host path** (it FAILED 4/4 before) with a census **digit-identical to the device arm** (`h=0.9211
   (213267/231528), fills=16752 evictions=9048`, acceptance `0.67340`); kill switch N=4 spreads again; the shipped
   default (device ingest) is untouched at 4/4 `92021e56ee6e` and its own gate still PASSES; the host arm is one
   text at arena 4096 (N=4), arena 4096 + `-n 600` (N=3), `-ncmoe 48` (N=3) and `-n 100` (N=3); on the delivery's
   MAIN split (2 devices, `-sm tensor`) the defect reproduces with the barrier off (**3/3 distinct**) and the barrier
   reads **3/3 `92021e56ee6e`**; and `gate-mtp-dev-rows.sh` PASSes (device rows allocated by default, both arms one
   text and the same draft acceptance).
5. **In passing:** the comment above `mtp_dev_rows_enabled()` still said the device path is "NOT the default" and
   "an opt-in", while the code (and r473) default it ON; the patch corrects the comment.  Split it out if a comment
   fix does not belong in the same commit.

**What the fix is, precisely.**  It is one barrier at the place the delivery's own design already had a hand-over, for
the one path that lacked it -- and it is the device path's own mechanism, coarsened: `get_h_nextn_rows` and
`set_h_nextn_rows` host-block on `ev_h_nextn_written`/`ev_h_nextn_read` (full `synchronize()` before either is
recorded), so both paths now hand the rows over through a host wait.  An event-based version on the host path would
buy only the difference between one device drain and one event wait, inside the measured noise.  Refuted on the way
(each with a census-verified non-vacuity check where a switch was involved): the scheduler's fast async host-input
copy (the L.A guard fires and does not fix it), the readback (settled in every round, never over-read), cold reads
(`MOE_EXPERT_CACHE_COLD_UVA=0` reads `cold=off cold_reaches=0` and still spreads), the host pool
(`MOE_HOST_POOL_MIB=0` still spreads), the device remap (`GGML_MOE_DEVREMAP=0` still spreads), the prefill in-place
path (inert here: it requires the GTT tier), and cross-context fill-vs-read fencing by a device drain before each
pass.  Two probes were **vacuous and must not be quoted**: the take-over kill switch (only one of three sites, census
`takeover=6984` against `7056`) and `MOE_HOST_POOL_COLD=0` (it switches the cold *source*, not the cold seam).

6. **The gate had no host-rows arm, so the fix comes with one.**
   `archive/work/mtp-host-ingest/0002-gate-moe-residency-repro-rows-host.patch` adds a `rows-host` arm to
   `gate-moe-residency-repro.sh` (`LLAMA_MTP_DEV_ROWS=0`, `HOST_REPEATS` = 4 fresh processes, every one of them on the
   claim text), a `--rows-host-only` shortcut and `HOST_REPEATS`.  Validated both ways: PASS on the patched build
   (exit 0; the full gate is also green with all arms) and **FAIL with `LLAMA_MTP_INGEST_SYNC=0`** (4 distinct
   texts, exit 1).  It is a separate patch because it must land WITH the fix -- on today's tree the arm is red by
   design, which is why `scripts/` in the delivery tree is left untouched here.

**Owed before landing** (block `0013` owns the file): the maintainer's decision; `DIAGNOSTIC.md` for
`LLAMA_MTP_INGEST_SYNC` (default 1, a kill switch, so DIAGNOSTIC and not ENVIRONMENT); the `patches/README.md` block
note; `validate-set.sh` once a patch artifact moves; `gate-evidence.sh record` keyed to the new tree; the `TODO` #318
thread; and `gate-moe-residency-repro.sh` has **no host-rows arm** -- it only ever runs the default, which is why the
host path's regression could ship and stay invisible to the gate ladder.

**Record.** `archive/work/mtp-host-ingest/README.md` section **O**, patch `archive/work/mtp-host-ingest/0001-mtp-ingest-sync.patch`
(sha256 `4d405fa7dee8c474...`), `INVARIANTS.md` (261210.021).  `~/llama-scratch` holds ONLY the patch (probes reverted).

## 261210.022 -- the MTP host-ingest carrier is inside the CACHE's table identity, not the cold seam and not the prefill-in-place path; two campaign r473 exclusions do not reproduce, so r474 is not implicated

**Not a release; no code shipped; nothing pushed** (the maintainer asked for local-only until further notice).  All
arms are the campaign arm on the r473 tree `857a9298` and on r474 `bf528172`, `~/llama-scratch` switched with
`scripts/scratch-tree.sh state <tip>` (2 s warm each).

1. **r473 does not reproduce its own record on two partitions.**  On `857a9298`: **cache-off 4/4 `af1ee942d413`**
   (the record says 9/10 diverged at `-ncmoe 24`) and **`-t 1` 3/3 distinct** (the record says 5/5 at the device
   text).  Both were re-run because 261210.019 attributed a sign change to r474; that attribution is retired -- the
   sign was measured against a record that does not reproduce, so **r474's blocks `0008`+`0012` are not implicated**
   by it.  What survives from 261210.019 is the arena result on r474 (cache-off 4/4 stable, `-devd ROCm1` 2/2
   `92021e56ee6e`) and the copy-path refutation (L.A fires and does not fix).  Treat those two A-J entries
   (`-t`, cache-off) as stale and re-measured; the rest of the list was not re-run.
2. **The in-band cold seam is not the carrier.**  `MOE_HOST_POOL_COLD=0` (no cold id in the decode/verify remap) on
   r474: **3/3 distinct**.  The switch is not vacuous for this arm -- the master is pool-backed, which is what that
   seam serves -- so a cold read of a non-resident expert is not what moves the text.
3. **The prefill in-place path is not the carrier.**  `MOE_EXPERT_PREFILL_IN_PLACE=0` (prefill staged instead of
   served in place) on r474: **3/3 distinct**.
4. **The kernel-path question has a code answer, and it clears the width axis.**  The cold seam (`slots + e`) is
   implemented by ONE kernel, the routed-expert MMVQ (`mul_mat_vec_q_moe_launch`); every other kernel the routed op
   can dispatch to (MMVF, MMB, MMQ, the sorted fallback) indexes the compact arena with the id it is handed.  The
   code therefore gates *in-place* serving above the band on **identity tables only**
   (`moe_cache_identity_locked`: `t.identity && t.arena && t.slots >= t.n_experts`), which is raw ids over a
   byte-for-byte mirror -- correct at any width, no cold id.  So one table is **not** served by MMQ at prefill and
   MMVQ at decode through the cold seam; that hazard was closed by construction (and by r474's type pinning).
5. **What IS shared across widths and contexts is the table IDENTITY.**  `g_sem_to_id` is keyed
   `(layer, sem_role, device)` and `g_alias_to_id` by the raw device pointer of the weight copy, both
   process-global; `alias_find_checked`'s guard compares device, layer and role -- all identical for the target's and
   the in-model MTP draft's table of the same layer, because they are the same model.  One table entry therefore
   carries one arena, one residency decision and one `taken_cpy` PROMISE for two contexts, and the residency it
   serves is computed from a routing stream that interleaves the draft's 2048-row prefill with the target's
   ubatches.  That is the only remaining candidate consistent with all of: cache-off fixes it, `-devd` (the
   `device` component of the key differs) fixes it, `-t` moves it, identical inputs give a moved h of
   wrong-expert magnitude (cosine 0.17), and neither in-band switch moves it (2, 3).

**Next (needs a decision, since a repair is an amendment):** tag the sem key (and the alias guard) with the owning
context and re-run the arm -- if the defect disappears, the shared table entry is the bug and the fix is a per-
context table entry (or a per-context pass bracket around `taken_cpy`/residency), not a kernel change.  A cheaper
first read: `-lv 4` on the host arm and watch `g_alias_stale` / the table ids for the same layer being churned
while the other context is between passes.  No default, block, tag, issue or `TODO.md` item changed; the shipped
default (device ingest) is untouched.

**AMENDED (same session, same day): the table count settles the structure, and the promise probe was VACUOUS.**

* **Structure measured from the cache's own census** (`-lv 4`, host arm): `tables=72, slots=7704, resident=8185.5
  MiB (budget 8192)`, `takeover=7056 decline_all=0 get_ok=475 cold=uva cold_reaches=8111`, and one
  `alias_find_checked: ignoring a stale MoE-cache alias` refusal.  72 = 24 host layers x 3 roles, so there is ONE
  table entry per (layer, role) and the target and the in-model draft share it -- the "two entries, the sem key
  keeps the first" variant of the hypothesis is dead, and the shared-ENTRY reading is confirmed with a number.
* **The promise is UNTESTED, not cleared.**  A probe that declines the scheduler hook's take-over
  (`MOE_EXPERT_TAKEOVER_OFF=1`, 3 lines at the head of `moe_cache_take_over`) leaves the arm spreading (3/3 distinct)
  -- but the non-vacuity check fails it: the census reads `takeover=6984` against `7056` baseline, because there are
  THREE take-over sites (the scheduler hook, the prefill take-over and the fused redirect), so two thirds of the
  promises are still made.  The arm therefore measured "one of three sites off", which is nothing.  A session
  picking this up must disable all three (or make `t.taken_cpy` per-contEXT) before reading any result.
* The probe was reverted: `~/llama-scratch` clean at `548c5ed12`, tree `bf528172`, rebuilt (the r473 tree it held
  during the attribution run was switched back through `scripts/scratch-tree.sh`).  Nothing pushed.

**Record.** `archive/work/mtp-host-ingest/README.md` section **N** (which carries the same amendment).
## 261210.021 (r475) -- the release actions: `main` 73022a8e, tag `v19-8e821c729-r475`, the fork branch re-cut to `.tip`, images off-host

* **Delivery repo.** `main` carries the promotion commit `73022a8e` (block `0010` amended + the census, the gate arm,
  the prefill-gate arch probe, the docs and the re-cut artifacts).  `release.json` = `v19-8e821c729-r475`, base
  `8e821c729`, tip `8a4601611`, tree `be75d2448`, optional trees `10cfc3777` / `a95d805c4` / `9ecd5632`.  Tag
  `v19-8e821c729-r475` pushed; CI: "Release patch set" **success** (19 s), "Validate delivery set" on `main` and on
  the tag.
* **Fork.** `scripts/fork-refresh.sh --push --yes` re-cut `rdna-boosts` from `patches/` at `8e821c729` in the clean
  `~/llama.cpp`: all 20 patches applied strict, the applied tree read `be75d2448` (== `release.json.tree`) and the
  applied tip `8a4601611` (== `.tip`), then a force-with-lease push to **the personal fork only**.
  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `8a4601611…982ff` == `.tip`.
* **Images.** Off-host by the worker watcher on `radiance` (the tag's own `scripts/build-containers.sh --push
  --prune`, ROCm 10.2 line only).  A push's exit status is not proof: `scripts/build-containers.sh --verify-only`
  is the release's verification (a missing tag, or a moving tag still carrying the previous release, exits 1).
  **Verified**: the watcher logged `v19-8e821c729-r475 pushed` at 21:56:59 and `build-containers.sh --verify-only`
  reads all **6 tags PRESENT** (moving and pinned) at `sha256:ff26521f22a2`, every moving tag carrying r475, with the
  collective module covering `gfx1030 … gfx1201` (11 arches) -- the r462/r467 "module covers ONE architecture" class
  is green on this release.
* **Evidence.** `scripts/gate-evidence.sh` rows for tree `be75d2448`: `gate-hc-fusions` PASS on gfx1100 and gfx1201
  (the new `pipe`/`pipe_off` pair included), `gate-prefill-logits` PASS (`0.000000` / `100 %`), `validate-set` PASS,
  `check-shlib-symbols` PASS; and `gate-optional-build` PASS on the cumulative optional tree `9ecd5632`.

## 261210.020 (r475) -- PR #462 promoted: the Qwen4-35B-A3B hc mixer's launches pipeline the DRAM the next one reads (+3.6 % plain decode on gfx1100, +0.7 % MTP-3 on gfx1201, bit-identical), and the arch gate is widened to RDNA4 (block `0010`)

**The candidate** (`@briansp2020`, PR #462, patch md5 `8b9f5fa0`): at the qwen4exp shapes (`n_embd` 2048, `hc` 4, low
rank 256, `hc_dim` 8192) the fused mix/combine path runs four launches per layer and three were serialised against
their own weight fetch.  The combine takes a loads-first instantiation (KN = 2: every input load at kernel entry,
before the SHG gate dot, the comb stores and the block reduction) and its blocks past `hc` prefetch `w_down` into L2;
the down dots' K loop takes `blocks_per_row` as a compile-time 256 so it unrolls with every thread's weight / Q8_1
loads in flight, and that launch's leading blocks prefetch `w_up`; and `v = silu(lo/hc)` + its Q8_1 move from the down
launch's finisher blocks (which end with a counter + reload tail) into the rows8 up launch.  It came in gated on
`GGML_CUDA_CC_IS_RDNA3_0` only, claiming +1.6 % / +2.2 % MTP-3 on a 7900 XTX and a ~1 % **loss** on RDNA4.

**Verified here; the patch applied to the r474 tree unchanged.**  Two findings changed it before promotion.

1. **The RDNA3_0-only gate is not supported by the evidence the PR rests on.**  Its RDNA4 arm was 2 x R9700
   `-sm tensor` and its own log shows the draft acceptance **moving** (2161/2514 vs 2163/2508) — a multi-device MTP
   arm, i.e. the documented run-to-run instability (`GREEDY-PURITY.md` §107's class), so that arm cannot answer a
   question about a target-side kernel.  On **one** R9700 the same build is a small **win** with acceptance identical
   to the last digit, so the gate now takes `GGML_CUDA_CC_IS_RDNA3_0(cc) || GGML_CUDA_CC_IS_RDNA4(cc)` and the switch
   is `GGML_CUDA_HC_MIX_PIPE` (a `..._RDNA3` name would be a lie).
2. **It had no shipped non-vacuity oracle.**  Every value is bit-identical, so no text arm and no op matrix can see the
   path stop matching (the contributor's `HCR4TRACE` print was private).  The `GGML_CUDA_HC_UP_CENSUS` line now ends
   `pipe=… kn=… pfc=… bpr=… pf=… qv=…`, and `scripts/gate-hc-fusions.sh` grades that set in both directions.

**Bit-identity, both arches** (`build-r475`; stock = the r474 build; `off` = the same build with
`GGML_CUDA_HC_MIX_PIPE=0`):

| arm | `test-logits-width-probe` P 2048 / ub 512 / w 1..8 | `llama-server` greedy |
|---|---|---|
| gfx1100 (7900 XTX) stock / +PR / `=0` | one 23-line md5 `0c6bc92a7095`, `maxdiff_vs_W8=0` on all 8 widths | `3802a402f6fe` / `11da020b2f8e` in all 9 loads |
| gfx1201 (R9700) stock / +PR / `=0` | one 23-line md5 `c837ec8359b9`, zero maxdiff | `8e7e96b1c518` acc 150/314 and `9faaad422987` acc 136/353 — identical in every arm |

**Speed, interleaved alternating loads** (two prompts x 6 replies x 256 tokens per load, 3 loads per arm, one card
each, `-lzm on` for the 36 GB file):

| arm | gfx1100 plain decode (t/s) | gfx1201 MTP-3 (t/s, prompt 1) |
|---|---|---|
| stock r474 | 136.62 | 143.00 |
| +PR (default) | **141.51 (+3.6 %)** | **143.77 (+0.5 %)** |
| +PR, `GGML_CUDA_HC_MIX_PIPE=0` | 136.64 | 142.77 |

The gfx1201 effect is small and sits in that box's load-to-load drift, so it is quoted as +0.6-0.7 % from the
kill-switch side (`fix` vs `off`) and confirmed by a second, quieter session (+0.6 % vs stock).  An MTP-3 arm on
gfx1100 is not reachable here: a 24 GiB card cannot hold this file plus a 2 GiB Q8_0 MTP head, and the fleet has no
Q4_K head of it.  0 GPU faults in either session.

**What the delivery changed** (all in block `0010`, which owns `hc-mix.cu` — the four touched functions are its own):
the arch gate, the switch name, the census field set, `scripts/gate-hc-fusions.sh`'s new `pipe`/`pipe_off` pair
(full set on RDNA3_0/RDNA4 at a q8 lowrank-256 shape, all-zero plus the `defaults` text under the switch, `pipe=1`
with every sub-path 0 on a shape the gates do not cover, `pipe=0` on any other arch), `DIAGNOSTIC.md` §52 +
`ENVIRONMENT.md` §52, and the block note in `patches/README.md`.

**Gates run for the promotion.**  `gate-hc-fusions.sh` PASS on **gfx1100 and gfx1201** (no 3-device arm: the cards
are one of each arch; the `local` state's hard arms, the up census, the new pipe pair and the shexp section were all
green, `446 6ec154d1b7b8` on gfx1100 / `467 d000fb2892db` on gfx1201); `test-backend-ops -o HC_MIX -o HC_COMBINE -o
HC_COMBINE_MIX` 18/18; the whole-set `all` build; `validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`,
`check-windows-portability.sh`, `check-windows-paths.sh`, `check-gen-docs.sh`, `check-shlib-symbols.sh`,
`gate-prefill-logits.sh` (a decode-band change must be bit-identical there), `gate-optional-build.sh` (both optional
trees re-derived on the new default tree), `gate-hc-base-copy.sh` and `check-gpu-faults.sh`.

**Release.**  Tag `v19-8e821c729-r475`, fork branch re-cut to `.tip`, container images off-host (worker watcher) and
verified with `--verify-only`.

## 261210.019 -- the MTP host-ingest guard is REFUTED (the copy is not the carrier): the target's input is identical across runs while its h is not, and the carrier is the expert-cache ARENA -- `MOE_EXPERT_CACHE_MIB=0` or a draft on a second GPU both remove it; r474's blocks 0008+0012 are NOT inert

**Not a release; no code shipped.**  Every arm is the campaign arm (`~/mtp-arm.sh`, `-t 8`, `-ncmoe 24
--limit-host-experts 8`, `MOE_EXPERT_CACHE_MIB=8192`, `MOE_EXPERT_HEATMAP=load`, host ingest =
`LLAMA_MTP_DEV_ROWS=0`) on the **pristine r474 tree `bf528172`**, `~/llama-scratch` clean at `548c5ed12` after the
probes were reverted.  Arms and dumps: `archive/work/mtp-host-ingest/README.md` **M**.

1. **The L.A guard was built, proven to fire, and does not fix the arm.**  One condition on the fast async
   host-input path of `ggml_backend_sched_copy_input` (`ggml_nbytes(input) <= GGML_BACKEND_ASYNC_SNAPSHOT_MAX ||
   sched_async_large_host_input()`), with a probe trace showing `model.input_embed` (16 MB), `mtp_tok_embd-40`
   (4 MB) and `mtp_h_input` (4 MB) all leaving that path for the synchronous branches (the last through r35's
   graph-input branch).  Host arm **6 distinct in 6**, device arm **6/6 `92021e56ee6e`** -- so the unsnapshotted
   live-pointer H2D copy is not the carrier and K.7 is refuted.  **L.B is moot, not failed:** it syncs a subset of
   what A syncs, so A's failure decides it, and the A-vs-B discriminator is gone.
2. **The readback is not torn and never over-reads.**  The rows `llama_get_embeddings_nextn()` hands over and the
   same rows after `llama_synchronize(ctx_tgt)` were byte-identical in every round (103/103, 99/99, 100/100 blocks
   over three run pairs), and `t_h_nextn->ne[1] == n_rows` every round (2048/1160/2044/4/1), so the D2H never reads
   past the h tensor.  The old "complete the last ubatch's readback" probe was therefore chasing a tear that is not
   there at these sizes; it does not clear the ordering question in general, only this arm.
3. **The target's INPUT is identical across runs; its h is not.**  43 MB of `model.input_embed` (all three prompt
   ubatches) byte-identical across two runs, and the draft's ingest indices too -- while the h rows differ: prompt
   ubatch 0 byte-identical, ubatch 1 uncorrelated (mean per-row cosine 0.17 vs the device arm; no row of it appears
   in any other block of either run), ubatch 2 same-index cosine 0.96.  Identical input with a moved output is the
   compute, not a copy -- which is why (1) could not have worked.
4. **The device-rows arm's h is byte-identical across runs** (46 MB, every round) -- the nondeterminism is specific
   to the host-ingest arm, and that is why the shipped default is reproducible.
5. **The carrier is the expert-cache ARENA.**  `MOE_EXPERT_CACHE_MIB=0`: host arm **4/4** and device arm **2/2**
   both read `af1ee942d413` with every dumped block byte-identical (two arms that normally read different texts now
   agree).  `-devd ROCm1` (the in-model MTP draft on a second GPU, so the contexts no longer share an arena):
   **2/2 `92021e56ee6e`** unchanged at the default `-t 8` and the default arena.  No copy-path change moves it.
   The magnitude (cosine 0.17 on h) is a wrong-result magnitude, so this is issue #471's class -- the cache serving
   experts to an op that reads them differently -- reached at **prefill** width, not GREEDY-PURITY §89 numerics.
6. **r474's blocks `0008`+`0012` are NOT inert, and 261210.018 item 11's re-baseline note is wrong.**  Two campaign
   perturbations changed sign across r474: cache-off now *fixes* the arm (r473: 9/10 diverged at `-ncmoe 24`) and
   `-t 1` no longer hides it (**3/3 distinct**, r473: 5/5 at the device text).  A change that flips both is in the
   defect's path.  Its commit's "Q8_0 control census identical to the digit" is about the **census**, and the
   census is not the text -- `-t 1` at r473 is the proof that a live defect can be hidable.  The re-baseline re-ran
   the default, the host arm and the oracle, and no cache or `-t` partition; that is the gap this entry closes.

**Not done, deliberately:** the two owed experiments need a decision first -- re-cut `0008`/`0012` at r473's content
on the current base (one build) to attribute the sign change, and the code question whether one cache-served table
can be served by `mul_mat_q` at prefill width and `mul_mat_vq` at decode width *within one run* (a pin to the MMVQ
type set is legal for MMQ, so a live residency-dependent IDENTITY/UNCACHED resolution is the suspect).  No default,
block, tag, issue or `TODO.md` item changed.  Docs-only, so no gate is owed; the shipped default (device ingest) is
untouched and still 6/6.

**Record.** `archive/work/mtp-host-ingest/README.md` (campaign, OPEN) gains section **M** and marks K.7 and L.A/L.B
superseded.  `INVARIANTS.md` r471 item 4 is corrected in place with this entry's localisation.

**AMENDED by 261210.022:** this entry's claim that "r474 flipped the cache-off sign (9/10 diverging -> 4/4 stable)"
is **wrong**.  The r473 tree was built and measured: cache-off is stable there too (4/4 `af1ee942d413`), and
`-t 1` does not hide the defect there either (3/3 distinct).  The campaign's two r473 exclusions do not reproduce
on r473 itself, so nothing can be attributed to r474.  The arena result itself stands (cache-off stable,
`-devd ROCm1` stable, copy path inert).

## 261210.018 -- the MTP host-ingest campaign gets a second carrier: the readback is wrong for every prompt ubatch after the first, and the arm still spreads when the rows are right; the r473 "zero mismatches" instrument measured the wrong configuration

**Not a release; no code shipped.**  Measured on the **r473** tree `857a9298` (`~/llama-scratch` at
`903a62b6a`); r474 has since shipped tree `bf528172` (blocks `0008`+`0012`), so every arm here must be
re-baselined on that tree before a repair is cut -- the fault model is transport/placement shaped and touches
neither of those blocks, but a re-measure is the rule, not a guess.  The r473 default (device h-rows ingest) is
unchanged and re-verified:
`scripts/gate-moe-residency-repro.sh --quick` **PASSes** on it (4/4 `92021e56ee6e`, controls agree, census
`evictions=9048`, acceptance `0.67340`) and **FAILs** with `LLAMA_MTP_DEV_ROWS=0` (4 distinct in 4). Host arm,
r473 tree `857a9298`, `~/llama-scratch`: 5 distinct in 6, and 6 distinct in 6 in each of the five further arms
below; device arm 6/6 one text.

**New partitions** (each with its arm; all recorded in `archive/work/mtp-host-ingest/README.md`):

1. **The trigger is a prompt that spans more than one ubatch.** A 2400-byte prompt (one prompt ubatch) is
   stable 4/4 **and byte-identical to the device arm** (`918 chars sha=8306371aabd9`) — every decode-only arm
   is a false negative, which is what a session hunting this class must check first.
2. **In the pure-host configuration the target h-rows host readback is WRONG for prompt ubatches after the
   first.** The ingest's own source rows vs the rows the device path reads, same round and same
   `pos`/`id`: round 0 **2048/2048**, round 1 **1/1160** (only the pending row, which is a host upload in both
   arms), round 2 **0/2044**, decode rounds **0/4**. The values are h-like but match no prompt position
   anywhere (nearest neighbour over all 5252 device prompt rows: 42-129), they differ run to run, and the copy
   is faithful and settled (destination hash identical before/after a `llama_synchronize`; a second
   independent copy of the same tensor is byte-identical, 386 readbacks).
3. **The r473 record's "zero mismatches" is retracted as evidence about the shipped arm.** Enabling the
   target's device nextn buffer is itself what makes the host readback correct: with device rows plus a forced
   host readback, host == device for **100 %** of the non-pending rows (5641 rows). That instrument measured
   the device configuration, not `LLAMA_MTP_DEV_ROWS=0`.
4. **The row values are not the only carrier.** With the device rows enabled (readback right, per 3) and the
   ingest still on host rows, the arm **still spreads: 5 distinct in 6** (2 of 6 read the reference text). So a
   second nondeterminism lives downstream, in the draft's host `mtp_h_input` graph input against the device
   path's 4-index `h_rows` + `get_rows`.
5. **The ordering hypothesis is not sufficient.** Both of these still spread 6/6: a `llama_synchronize` of
   **both** draft schedulers immediately before every `set_inputs` on the MTP context, and completing the
   readback of the **last** ubatch of a decode call (`readback_sync` today precedes `if (!mctx->next()) break;`
   and so never runs for a single-ubatch decode). Cheap no-rebuild arms that also do not fix it:
   `LLAMA_DRAFT_SCHED2=0`, `GGML_SCHED_SYNC_GRAPH_INPUTS=0`, `LLAMA_OUTPUT_PINNED=0`,
   `GGML_CUDA_ASYNC_INPUT_LAZY_DONE=0`.
6. **Not the heatmap** (the one pinned input that could move, so it was checked): `MOE_EXPERT_HEATMAP=load`
   freezes it in the code (`g_heat_write_ok = false`) and in fact (sha256 of the sidecar identical before/after
   a batch), round 0's 2048 rows are byte-identical across runs and arms, and the **device arm's residency
   census is digit-identical twice** (`h=0.9211 (213267/231528 reaches), fills=16752 evictions=9048`). The host
   arm's census does differ, but as an output: a different draft changes the verify width, hence the access
   stream, and residency is a closed loop with it (`heat_rank_vec()` reads the live `heat_dec` tally). Note for
   re-runners: the default `MOE_EXPERT_HEATMAP=1` writes the prior at exit, so an arm that forgets `=load`
   changes the next run's input (and overwrites the curated sidecar) — a "spread" measured that way is learning,
   not a defect.
7. **NOT the CPU/GPU width placement, and NOT host compute.** Forcing every host-resident op onto the GPU
   (`GGML_OP_OFFLOAD_MIN_BATCH=1`, the rule that keeps an op whose `src0` is in a host buffer on the host below
   32 rows; `GGML_MOE_HOST_OFFLOAD=1` only rescues routed `MUL_MAT_ID`) leaves the host arm spread **6/6** — and
   with that rule in force there is no host-placed op to blame, so a host-*compute* explanation is not
   available. `-t` turns out to be a RATE knob: `-t 8` 5 distinct/6, `-t 4` 3/4, `-t 2` 2/4 (3 of 4 read the
   reference), `-t 1` **1/5 with all five reading the device arm's own text** (`92021e56ee6e`). A window that
   closes as the host slows is the same timing signature as item 8, so `-t 1` is a hider, not a fix, and it is
   not a partition that clears anything. It does localise: `-t` does not size the delivery's own host pools
   (`pf_read_pool` uses `g_pf_readers`), so the suspects are the host-PACED handshakes — the
   `ggml_cuda_async_input_*` per-thread origin/`done_ev`/`flush_ev` chain, the `ggml_threadpool_pause` after the
   async compute when `n_splits > 1` (26 splits on the target's decode graph, 2 on the draft's), and the target
   readback D2H that `readback_sync` never completes for a single-ubatch decode. It also **revises item 2**:
   the in-run comparison showed the readback delivers exactly what the graph computed, so "the host readback is
   wrong" is a claim about the VALUES, not about a broken copy, and the same row dump at `-t 1` is the owed
   discriminator.
8. **The H2D host-expert delivery is the GATHER, and no transport is the carrier.** The `-lv 4` census says
   `no H2D staging region is carved on this run, so every host table gathers` and that the in-place cold read is
   disabled (pageable/pool-backed master), so the active mechanism is the gather through the pinned pool.
   Forcing the other side changes the transport for real (`host read transport ... reads 347` against `6428`)
   and leaves the spread untouched: 6/6 with staging forced, 4/4 with the gather forced
   (`GGML_SCHED_DEVGATHER=2`), while the *device* arm stays 4/4 stable under forced staging. `GGML_SCHED_STAGE_FILL_GBPS`
   is a FLOOR (fill < floor declines), and `GGML_SCHED_STAGE_FILL_KEEPUP=0` is what forces the carve.
9. **The trigger is the host-resident TOKEN EMBEDDING.** `GGML_OP_OFFLOAD_MIN_BATCH=1` still leaves 88 CPU
   nodes (`GGML_SCHED_DEBUG=2 -lv 5`), all `GET_ROWS` over host-resident embedding tables — the target's
   `model.input_embed`/`node_1` and the draft's `mtp_tok_embd-40` — because the TABLE is host-resident, which the
   width rule cannot move. `-ot token_embd=ROCm0` removes them (1229/1229 splits on ROCm0) and the host arm is
   then **6/6 stable at the device arm's text at the default `-t 8`**. A gather cannot differ by thread count and
   its values are demonstrably right (identical text prefix, identical round-0 rows), so this is a *trigger*, not
   a computation: it adds a split boundary and a 16 MB host->device copy per ubatch. `GGML_SCHED_FASTPATH_TRACE`
   shows what that copy is — the scheduler's fast async host-input path is taken BEFORE `sched_sync_graph_inputs()`
   (r35) and the `host_large` guard (r235), has no size test, and `model.input_embed` (16 MB, a CPU-split output)
   and `mtp_h_input` (4 MB, `graph_input=1` — the draft's ingest input is itself a *split input*) both exceed
   `GGML_CUDA_ASYNC_INPUT_MAX` (1 MiB), so they take a bare live-pointer `cudaMemcpyAsync` that the snapshot does
   not cover. That is the class to instrument next; the pool writing the 16 MB source and the copy engine reading
   it later are ordered today only by the CPU backend's host-synchronous compute.
10. **The fault model and the fix candidate are written down** (`archive/work/mtp-host-ingest/README.md` K and L), because
   this session ends before the guard could be built.  K: the ingest is fed from a **host compute buffer produced
   by the ggml CPU thread pool** (the host-resident token-embedding `GET_ROWS`), which reaches the draft through a
   copy path with **no producer-side ordering and no snapshot above 1 MiB**, so the rows depend on host thread
   pacing; the device h-rows path has no such buffer.  The one link that is inference rather than measurement is
   that the pool-produced buffer is read by the copy before the producer is finished (or before an earlier copy of
   it drained) — everything else in the chain is measured.  L: the guard is ONE condition added to
   `ggml_backend_sched_copy_input`'s fast async host-input path (`ggml_nbytes(input) <=
   GGML_BACKEND_ASYNC_SNAPSHOT_MAX`), so a >1 MiB host input falls through to the delivery's existing
   `sched_sync_graph_inputs()`/`host_large` synchronous branches; its narrow variant conditions on "not a graph
   input" instead of on the size, and A-vs-B is the experiment that decides whether the CPU-split *producer* or the
   *unsnapshotted copy* is operative (the stable `-ot` arm keeps `mtp_h_input` unsnapshotted).  If neither fixes
   it, the model is wrong at K.7 and the next instrument is a `fwrite` byte comparison, never a hash (F).
11. **Re-baselined on r474** (tree `bf528172`, tip `548c5ed12`, same `~/llama-scratch` path re-cut with
   `scripts/scratch-tree.sh blocks`, built in 9 s): device arm **6/6 `92021e56ee6e`** (unchanged), host arm
   **6 distinct in 6**, oracle **PASS** on the default with a census **digit-identical to r473**
   (`h=0.9211 (213267/231528 reaches), fills=16752 evictions=9048`, acceptance `0.67340`) and **FAIL 4/4** with
   `LLAMA_MTP_DEV_ROWS=0`.  r474's blocks `0008`+`0012` (expert-cache type pinning, issue #471) are therefore
   inert for this all-Q8_0 set and are not a confounder for this campaign's arms -- measured, not assumed (its
   own commit says "Q8_0 control census identical to the digit").  One of the four kill-switch runs read
   `92021e56ee6e`, so N=4 can only ever be a quick check; the gate's N=8 is the real one.
12. **Heisenbug, recorded so it is not re-learned:** a whole-region hash per ubatch (~30 ms of host work) makes
   the host arm stable and identical to the device arm; a per-row `fflush` trace does not. "It got stable" is
   never evidence, and an instrument is only valid if the arm it measures still spreads.

**Record.** `archive/work/mtp-host-ingest/README.md` (campaign, OPEN) carries the arms, the dumps' conclusions, the two
next instruments and the probe env vars that were used and reverted (`LLAMA_MTP_TRACE`, `LLAMA_MTP_DUMP`,
`LLAMA_MTP_RB_TRACE`, `LLAMA_MTP_BOTH_ROWS`, `LLAMA_MTP_INPUT_SYNC`, `LLAMA_RB_SYNC_LAST` — the r473 tree in
`~/llama-scratch` is clean, `git status` empty). `INVARIANTS.md` r471 item 4 is corrected where it recorded the
invalid "device readback but host feed did not fix it" partition. No default, block, tag, issue or `TODO.md`
item changes; a host-path repair is the maintainer's call and stays unstarted until the oracle passes with
`LLAMA_MTP_DEV_ROWS=0`. Docs-only, so no gate is owed beyond the oracle run above.

## 261210.017 (r474) -- issue #471: the expert cache served a remap to a table whose TYPE the routed MMVQ kernel does not cover, so a mixed-precision expert set read garbage; a type-pinned table is IDENTITY or UNCACHED (blocks `0008` + `0012`)

**The report** (`@geekyjackson`, RX 7900 XTX / gfx1100, image `rocm-10.2-v19-8e821c729-r472`): Gemma-4 26B-A4B
`UD-Q8_K_XL` at `--cpu-moe --limit-host-experts mirror` with `MOE_EXPERT_CACHE_MIB=8192` emits `<unused49>` repeated
from the first token, while upstream ROCm on the same file is coherent and r472's `UD-Q4_K_XL` run is coherent too.
Their log also names the two facts that decide it: the cache sized **44 slots/table**, and there is no H2D staging
region (every host table gathers).

**Reproduced here, first try, on both of this box's cards.**  The reporter's own GGUF is at
`/llm/models/Gemma4/26B-A4B/Q8_K_XL/`: `--cpu-moe -lme mirror MOE_EXPERT_CACHE_MIB=8192`, `--fit off`, greedy
`-n 40`, on gfx1100 **and** on gfx1201 (so not an arch matter) reads the same garbage class.  The matrix that
localised it (`HIP_VISIBLE_DEVICES=1` for gfx1100, `0` for gfx1201, `MOE_EXPERT_HEATMAP=load` with an empty dir so
the prior is not a variable - the first run of this session wrote a sidecar next to the GGUF, which is exactly the
"residency selects the kernel set" trap of `GREEDY-PURITY.md` §89):

| arm | r473 (pre-fix) | r474 |
|---|---|---|
| UD file, all in VRAM (`-ngl 99`, no expert offload) | coherent | coherent (reference) |
| UD file, `--cpu-moe -lme mirror`, MIB 8192 (44 slots/table) | **garbage** | coherent |
| UD file, `-ncmoe 4` / `-ncmoe 8`, MIB 8192 | coherent / **garbage** | coherent / coherent |
| UD file, `-ncmoe 4`, MIB 2048 (82 slots) | **garbage** | coherent |
| UD file, `--cpu-moe -lme mirror`, `GGML_MOE_DEVREMAP=0` | **garbage** | coherent |
| UD file, any of the above with `MOE_EXPERT_CACHE_MIB=0` | coherent | coherent |
| **plain Q8_0 file**, `--cpu-moe -lme mirror`, MIB 8192 (45 slots) | coherent | coherent |

Every r474 arm reads ONE text, byte-identical to the all-in-VRAM reference (`1335522b02d7`).

**What the two files differ in, and it is one thing.**  Same snapshot, same 658 tensor names, same shapes, same
per-expert bytes - the UD recipe keeps the **last layer at higher precision**: `blk.29.ffn_gate_up_exps.weight`,
`blk.29.ffn_down_exps.weight` and six dense/attention tensors are **BF16** in `UD-Q8_K_XL` and Q8_0 in the plain
file (8 type diffs, nothing else).  So 2 of the 60 expert tables are BF16, and the cache took those over.

**The mechanism.**  The cache's slot remap hands the routed op `0 .. slots-1` (arena slots) plus a **cold** id space
`slots + e` (an expert with no slot, read in place from the pinned master / pool).  That seam exists in exactly one
kernel - the routed-expert MMVQ (`mmvq-moe.cu`) - which `moe-expert-cache.h`'s band paragraph already states.  Every
other kernel the routed `MUL_MAT_ID` dispatches to (MMVF, MMB, MMQ, and the sorted per-expert fallback) indexes the
compact arena with whatever id it is handed, so a cold id there reads past the arena **inside the slab**: garbage
text, no fault, no assert.  The reporter's census shows the cold path is reached (`colds=118` here, `447` on my
re-cut config) and that the two BF16 tables were the ones with no resolvable id.  `-ncmoe 4` was coherent
pre-fix only because that arena is *fully resident and identity* (`takeover=0`); `-ncmoe 6` is the first size where
`heat_seed_above_floor` withholds the mirror and the remap serves instead - which is why the comment in the thread
about `-ncmoe`/ubatch sizes pointed at the right subsystem and the wrong trigger.

**The fix.**  A table's type decides whether the remap may serve it (`moe_cache_type_remap_servable`, kept identical
to `mmvq-moe.cu`'s `GGML_CUDA_MMVQ_MOE_INSTANTIATE` list: the 23 quantized types; TQ1_0/TQ2_0 are not in it and are
covered by the same rule).  A table of any other type gets `table_t::need_full` ("type-pinned") and is served as
**identity** - its full slot count, a byte-for-byte mirror indexed by the raw ids, which is type-agnostic because the
redirect only moves `src0.data` (r258's contract) - or it runs **uncached**.  Never at a partial count.  Placement:
the layer is pinned at its full count, the alloc descent drops it to 0 slots instead of halving it, the identity
mirror bypasses `heat_seed_above_floor` (a placement preference has no standing when the remap cannot serve the
table), and the budget block holds the mirror's bytes back from the uniform `slots = budget / per_expert_bytes`
arithmetic (block `0012`'s text, so that hunk lands there).  Guards, three deep, so no path can serve the bad state:
the eager hook declines *before* it makes the take-over promise, `devremap_ok_locked` refuses the table outright,
and `moe_cache_get_table` refuses anything but identity as the final backstop.  The settle/re-arm path is deliberately
not special-cased: a slab-evicted pinned layer that re-arms at a partial count is declined by the guards (the op
reads the scheduler's copy - correct, just slow) rather than served wrongly.

**Measured cost, and non-vacuity.**  The pinned mirror is 1452 MiB of layer-29 BF16 against the 8192 MiB budget, so
the 58 Q8_0 tables come out at 38 slots/table instead of 44 and the arena at 8093 MiB; `takeover=696`, `colds=447`,
hit 68.6 % against 74.8 %.  For an **all-quantized** file the change is inert to the digit: the Q8_0 model's pre/post
census is identical (45 slots, `takeover=716`, `colds=238`, same text).  Decode on the reporter's card (gfx1100,
`-ncmoe 30`, `llama-bench -p 0 -n 64 -r 3`): UD **35.5** t/s with the fix against **37.5** pre-fix (which read
garbage) and **37.1** for the all-Q8_0 control, with the cache off at **8.2** - the pin costs ~4 % and the
alternative costs 4.3x.

**Gates on the release tree `bf528172`** (built at `~/bin/build-llama-rocm`, `all` profile; the working chain
`440b47f14` carries the same tree).

* `validate-set.sh` **GREEN**: strict 20-patch apply on a fresh base tarball -> tree `bf528172`, every checksum, both
  optional artifacts (`0100` alone `fdcebced4`, `0101` alone `437a8d567`, cumulative `d4c8ffd15`), the Windows
  portability scan (1364 files), the system-header check, tree hygiene, block closure, the per-block parse, the
  credit register, and the file-set reconciliation (`check-rung-file-sets.py`: 0 unexplained against r473).
* `gate-optional-build.sh` (gate 47) **PASS** at cumulative tree `d4c8ffd15` (`all` target; 16 shared libraries
  resolve every symbol).
* `gate-host-pool.sh` **60/60 PASS at BOTH `GGML_MOE_DEVREMAP` arms** (default and `=0`), every arm 172 chars
  `de61b9b1bed7`, `--keep` logs kept; the exit census names the form (`device remap: 0 tables served, 4893 of 4893
  offers declined` - this pool config serves its tables as identity, which is the documented reason a remap arm
  declines).
* `gate-moe-promise.sh` **PASS**: the `seq` arms byte-identical, and the `fault` arm's broken promises
  `216 == repaired 216`, `stale=0`, text identical to the no-fault arm (`c0e7e91d84c4`) - the guards move where a
  promise is made, so this is the gate that had to be re-run.
* `gate-moe-residency-repro.sh` **PASS**: one build, 8 fresh processes at `MOE_EXPERT_CACHE_MIB=8192` with
  `--spec-type draft-mtp` all read `92021e56ee6e`, the 12288 pressure control and the `--spec-type none` trigger
  control agree, the census is non-vacuous (h=0.9185, fills 17492, evictions 9788, draft acceptance `0.67340`).
  This is the host-expert + cache + MTP shape, i.e. the closest neighbour of this change.
* `gate-prefill-logits.sh` **0.000000 / 100.000 %** against the recorded 10.2 base
  (`prefill-logit-gfx1201-Qwen3.8-27B-Q8_0.kld`).
* `check-gen-docs.sh` clean, `check-shlib-symbols.sh` clean (16 libraries, 8 stale sonames skipped),
  `check-gpu-faults.sh` **clean** over the whole window (19:20 onward, every gate included).
* `gate-uma-experts.sh` **BLOCKED by this box**, not by the change: its lazy arms need a PLE model whose default
  context fits one card, and the Qwen4 UD files here carry `n_ctx_train` 262144, i.e. a **20 480 MiB** KV allocation
  against 10 750 MiB free (the arm fails at `create_context`, before any lazy-mode grading).  The discrete-box
  obligation from `MANIFESTS.md` was run instead and holds: with `MOE_EXPERT_GTT_ARENA=1` forced on the Qwen3.6
  35B-A3B UD-Q4_K_M, the tier is **inert** - same text as `MOE_EXPERT_GTT=0` (575 chars `4f29f1e4a4d6`, the r439
  figure) and **zero** GTT census lines.
* The MTP four-axis protocol was **not** re-run as a throughput measurement, for r473's reason and one more: the
  change is inert for an all-quantized expert set (census identical to the digit) and does not touch the draft ingest;
  `gate-moe-residency-repro.sh` above is the arm that actually walks this code with an MTP draft.

**Ours, not inherited.**  Upstream's own MoE cache (`--moe-cache-mib`, `src/llama-moe-cache.cpp`) also remaps experts to
slots, but it compacts them into a **bank tensor of the table's own type** and lets the experts it does not cache read
zero slots in that bank, so every id it emits is a device-backed same-type row; it also keeps a CPU-buffer
`MUL_MAT_ID` on the CPU.  The opaque id space (a raw arena plus `slots + e` cold ids over a host read) is this
delivery's engine, and block `0009`'s `GGML_MOE_HOST_OFFLOAD` is what puts a host-resident routed op on the GPU at all
- which is why the reporter's upstream arm is coherent on the same file.  `INVARIANTS.md` r474 item 7 keeps the
distinction, because "is this ours?" is the first question a future reader will ask.

**The reply** to `@geekyjackson` states the cause in their own terms (the mixed-precision last layer, the 44
slots/table), thanks them for the comparison table and the log details that made it decidable, and gives the
work-around for r473 and earlier (`MOE_EXPERT_CACHE_MIB=0`, or a fully-quantized file).  `@kapitalmouse`'s comment
in the thread is acknowledged for pointing at the `-ncmoe`/ubatch neighbourhood; the trigger turned out to be the
layer's TYPE rather than its size.

**Release actions.**  Tag `v19-8e821c729-r474` pushed with the delivery commit (`042cdf91`); the fork's
`rdna-boosts` branch re-cut from `patches/` and force-pushed to the personal fork, read back as `548c5ed12` by
`gh api repos/stew675/llama.cpp/branches/rdna-boosts` (the REF, not the commit dates - the branch is dated by its
AUTHOR, which is the reproducibility contract).  The ROCm 10.2 images are the worker watcher's job on `radiance`
(off-host by policy); they are verified by `scripts/build-containers.sh --verify-only` once the worker reports the
tag pushed, not here.

**Release metadata.**  `v19-8e821c729-r474`, base `8e821c729` (tree `746e9b3cf`), 19 official + 1 temporary = 20
default blocks, 2 optional; default tree `bf528172` (was `857a9298`), canonical tip `548c5ed12` (was `2ba2063cc`),
optional tree `d4c8ffd15`.  Blocks `0008` (`moe-expert-cache.cu`: the predicate, the latch, the placement, the three
guards) and `0012` (the budget holdback) carry the change; every patch's sha256 moved with the re-cut.  `CONTRIBUTORS.md`
gains the report row, `patches/README.md` the 261210.017 amendment plus per-block notes, `INVARIANTS.md` r474.

## 261210.016 (r474) -- issue #469: on RDNA2 the f16 verify band's cost IS the decode/verify bit-identity invariant, and the wide blocking that buys 2.6x moves every output; closed not-a-bug / wontfix with a work-around

**No delivery change in THIS entry, and no patch, block or artifact moved by it.**  The report is a performance
regression and the honest answer turned out to be "by design", so this entry is the record of the finding (the fact
itself is `INVARIANTS.md` r474) and of the issue close.  **Amendment:** the `r474` tag carries one delivery change
after all - 261210.017 (issue #471, blocks `0008` + `0012`), which was cut in the same release - so read "no delivery
change" as scoped to the #469 work, not to the tag.

**Reported** (`@noctrex`, Radeon Pro V620 / gfx1030, delivery `d81e1fa4e` against vanilla `9aeaa889c`): f16-KV,
nb 4..8, kv >= 16K is 1.5-2.7x slower than vanilla (one 8.2x outlier at nb=7 kv=32K permuted), while the quantized-KV
decode band is *faster* (0.61-0.87x), and end to end the delivery is ahead on both dense and MoE.  Their suggested
direction was an RDNA2-gated row in block `0004`'s FA band/tile launch decision for the f16 4-8-row shapes.

**Reproduced on real RDNA2 silicon, because this box has some.**  The gfx1036 iGPU is RDNA2 (`RDNA2` is `#define`d for
`__gfx1036__`), so both trees were built `GPU_TARGETS=gfx1036` and the op matrix run there; the upstream arm is
`8e821c729` plus the delivery's RDNA2 occupancy fallback, without which upstream aborts on this device.  Head 256,
GQA 6, f16 K/V, `test-backend-ops perf`: kv=32K nb=5 **34050** and nb=8 **56320** us against **27183** / **27182**,
i.e. 1.26x / 2.07x, which is their signature.

**The cause is the delivery's own purity rule, not the band/tile config.**  The `Q->ne[1] <= 8` branch pins
`cols_per_block` to the decode geometry, so one query row per launch and the whole KV cache re-read once per row, and
RDNA2 is the only arch with no WMMA band to catch the band instead.  Ruled out by measurement: upstream's RDNA table
values on RDNA2 are **slower** (41.8 ms at nb=5, 62.5 ms at nb=8), and `GGML_CUDA_FA_SPLIT_CONST=0` is inert
(default 14.16/33.79/56.38 against 14.13/34.02/56.43).

**What their change does, and what it costs.**  Blocking the band's eight rows into one launch with the decode row's KV
grouping carried through a `cfg_ncols` config key: kv=32K nb=5 **34033 -> 19620**, nb=8 **56262 -> 21714** (1.74x /
2.59x), decode 4146 and prefill 622000 unchanged, and ahead of the upstream-equivalent build at both widths.  But every
output value moves by ~2e-4: fp16 accumulation reordering, both arms inside the op's own nMSE tolerance, i.e. an
invariance break rather than an accuracy break.  That is the one property spec verify acceptance cannot lose (a
near-tie flips between a plain run and a `draft-mtp` run), and the band is the one place the delivery does not license
width-dependent arithmetic, unlike prefill.

**Pinning the split is necessary and not sufficient.**  `P` comes from the kernel instance's own `max_blocks_per_sm`,
which is 10 for the decode geometry and 8 for the wide one on RDNA2, so the wide arm accumulated a different number of
partial sums.  Factoring that out (`ggml_cuda_fattn_max_blocks_per_sm`) and pinning the band's split to the DECODE
instance equalises `P` at 10/10 and the bits still move: the residual coupling is `cpw = ncols/nwarps` -> `KQ_cs`, the
shared-KQ chunk width, which sets the order a column's KQ values are written and re-read around the KV loop.

**The pure forms exist and cannot pay for themselves.**  `nwarps == ncols` (16 warps, `cpw == 1`) reads BIT-IDENTICAL
at nb=2/3/5/8 and runs 79 ms at kv=32K, worse than today; the half-width form (4 rows, 8 warps, `cpw == 1`, two blocks
per verify tile) is also bit-identical at 43 ms, a 1.3x win at nb=8 and a loss at nb=5.  So inside this kernel the fast
geometry and the invariant are mutually exclusive, and the real fix is a dedicated RDNA2 band kernel (one
instantiation serving nb 1..8, Q-row blocking varied without moving a row's accumulation order, its own pinned split
period, the way the WMMA band already works on RDNA3/4).  That is a campaign, and it is not funded: no `TODO` item was
filed for it.

**Caveat carried into the reply:** gfx1036 is a 12 CU iGPU reporting one SM with shared memory against a 72 CU / 512
GB/s V620, so the direction transfers and the tuning constants do not.

**Closed** as `not-a-bug` / `wontfix` / `has work-around` (label `regression` removed) with the reasoning above and the
consumer advice that is right today: on RDNA2 the quantized tile path is where this delivery is ahead, i.e.
`-ctk q8_0 -ctv q8_0`.  Their separate MoE `pp2048 @ d16384` -1.0% datum was acknowledged as a different signature and
is not part of this close.  The forensics (four experiment variants, the op-output dump/`cmp` bit-identity harness with
a must-diverge control, the matched-shape A/B harness and the recorded baseline) are kept at
`~/.cache/rdna-boosts/rdna2-fa-band/`, and both investigation worktrees and the gfx1036 build directory were removed.

## 261210.015 -- post-r473: the MTP host h-rows ingest pass clears the data, the upload and the ring; the remaining suspect is the draft graph's host-input lifecycle

**Not a release; the host arm under `LLAMA_MTP_DEV_ROWS=0`.**  A bounded pass after r473, recorded as
`archive/work/mtp-host-ingest/` (OPEN).  The r473 default (device ingest) is unchanged and this entry ships no code.

**Cleared.**  (a) The row values: an instrument made the target's `h_nextn` device buffer and the host
readback coexist and compared every row the host feed uses, including `pending_h` with a mirrored upload,
against the device row the working path uses, with **zero** mismatches.  (b) The upload: the state input is
written by a synchronous `ggml_backend_tensor_set` in `llm_graph_input_embd_h::set_input`, not an async copy.
(c) The async input ring: `GGML_CUDA_ASYNC_INPUT=0` and `GGML_CUDA_ASYNC_INPUT_BATCH=0` both still spread.
(d) The readback skip: `LLAMA_MTP_TAIL_READBACK=0` still spreads.  The r471 partitions hold (cache off 9/10 and
8/8, `-ncmoe 8`, `--spec-type none`, `ngram-simple` stable).  The earlier "device readback but host feed" probe
was invalid: enabling `embeddings_nextn_dev` suppresses the host readback, so it fed an unfilled buffer.

**Remaining suspect.**  With the data and the upload cleared, the difference is the draft graph's host-input
lifecycle: `mtp_h_input` is a compute-buffer tensor written by a blocking `set`, which is not ordered with the
non-blocking compute stream, and the previous graph may still be reading the same buffer when the next graph's
`set_input` writes it.  The device path has no host input (it gathers `h_nextn_src` with `get_rows`).  Next
instrument (documented in the campaign): read back `mtp_h_input` after the ingest, and a draft-context /
compute-stream synchronize before the next build; if either stabilises the host arm, the fix is an ordering
fix, not a data fix.  The default must not move until `gate-moe-residency-repro.sh` passes with
`LLAMA_MTP_DEV_ROWS=0`.

## 261210.014 (release `v19-8e821c729-r473`) -- the `draft-mtp` non-reproducibility is the MTP HOST h-rows ingest, not the expert cache: the default flips to the device ingest (block `0013`); issue #472's stale README base is corrected

**The r471 finding, corrected.**  r471 item 4 recorded that a `draft-mtp` run at `MOE_EXPERT_CACHE_MIB=8192`
reads different greedy texts per process and left the leading class as a value-path race.  The bisect here
closes it: it is **not the expert cache**.  `MOE_EXPERT_CACHE_MIB=0` (cache entirely off) diverges identically
(9 distinct/10 at `-ncmoe 24`, 8/8 at `-ncmoe 48`), `-ncmoe 8` is stable, `--spec-type none` is stable at 8192,
and `--spec-type ngram-simple` (verify width > 1, the same host experts) is stable -- the arena size is only the
timing knob.  The carrier is the MTP draft's **catch-up ingest state** in `common/speculative.cpp`: the default
HOST h-rows feed (`llama_get_embeddings_nextn()` + `batch.set_embd_state`) is not reproducible under host-expert
offload, while the device ingest (`LLAMA_MTP_DEV_ROWS=1`, upstream #31927) reads ONE text.  Reading the target
rows from the device but still feeding host rows did NOT fix it, so it is the host feed, not the target readback.
Measured on stock r472 and on the r473 tree: host path 8/8 distinct at 8192 (and the kill switch still 8/8 after
the fix); device path **16/16** one text (`92021e56ee6e`), 8/8 with the cache off at `-ncmoe 48`, and at
`-n 3000` `none == draft-mtp` (`8d60e638538f`) while the host kill switch reads `ed9c3e30e85e`.  The full table and
the ruled-out arms are `benchmarks/2026-12-10-mtp-host-rows-repro.md`; `INVARIANTS.md` r471 item 4 is corrected in
place.

**What ships.**  The one-line default flip in `mtp_dev_rows_enabled()` (an unset **or empty** value = the device
ingest; `LLAMA_MTP_DEV_ROWS=0` restores the pre-r473 host path).  The empty-value case is load-bearing: the new
gate's default arm passes `LLAMA_MTP_DEV_ROWS=""`, and `atoi("")` is 0 -- the first cut of the flip failed its own
gate for exactly that reason, so the shipped predicate treats an empty value as unset.  The cost is the ordering
handshake (one blocking event wait plus two blocking row copies per round): neutral here, a measured -1.3..-1.6 %
decode loss on a Windows/HIP box when it was the opt-in (issue #318) -- correctness outranks it.  The new oracle
`scripts/gate-moe-residency-repro.sh` (gate 65) runs N=8 fresh processes of one build at the pressure arm, with the
12288 pressure control, the `--spec-type none` trigger control and a census non-vacuity check (`evictions=9048`,
acceptance `0.67340`); it FAILS on the pre-fix tree and on the r473 tree under `LLAMA_MTP_DEV_ROWS=0`, and PASSes
on the default.  `gate-mtp-dev-rows.sh` is inverted (default = device rows + buffer allocated; the `=0` arm = host
rows + no buffer), and both arms read `bbb051e2aeab` with acceptance 87/119.

**Issue #472 (@darksylinc).**  The README's live consumer instructions still named `81a22ceb7`/r400 while
`release.json` names `8e821c729`, so a reader who followed the README checked out the wrong base.  The live base
lines now say `8e821c729` and that `release.json` is authoritative, and the same stale current-state references in
`MANIFESTS.md`, `BASELINE.md` and `CONTAINERS.md` are corrected.  A delivery-level docs change, so the register row
is `register` (reported via the issue; no patch commit to trailer).

**Release metadata.**  `v19-8e821c729-r473`, base `8e821c729` (tree `746e9b3cf`), 19 official + 1 temporary = 20
default blocks, 2 optional; canonical tip **`2ba2063cc`**, tree **`857a9298`**, optional trees `04141ea9` (0100) /
`9fcbe281` (0101), cumulative `386c03a3`.

**Gates on the release tree `857a9298`.**  `validate-set.sh` **GREEN** (strict 20-patch apply -> tree `857a9298`,
checksums, optional strict and cumulative trees, block closure 10 vs the ratchet of 32, credit OK, both Windows
lints clean); `gate-moe-residency-repro.sh` **FAIL on the pre-fix tree / PASS on the fix** (8/8 one text; kill
switch 4/4 distinct); `gate-mtp-dev-rows.sh` **PASS** (default device/allocated, `=0` host/none, same text and
acceptance); `gate-spec-purity.sh` **PASS** (A q8_0 `112b3f5bf155`, B bf16 `9fde951db8b9`, all eight four-axis arms
and both width probes flat at 3 devices `-sm tensor`); `gate-host-pool.sh` **61/61 at both `GGML_MOE_DEVREMAP`
arms** (`MOE_EXPERT_CACHE_MIB=8192`; ref `83d058e8af9c`, tsplit `e8e834bc572a`); `gate-prefill-logits.sh`
**0.000000 / 100.000 %** against the recorded 10.2 base; `gate-optional-build.sh` (gate 47) **PASS** at cumulative
`386c03a3` with `check-shlib-symbols` clean; `check-shlib-symbols.sh` **OK** (16 libs); `check-gpu-faults.sh` clean
over every gate's window.  The full R/P/C/K at `-n 3000` was not re-run as a throughput measurement: the change is
the ingest SOURCE only, `gate-mtp-dev-rows.sh` requires identical text and acceptance on both arms, and the depth
arm reads `none == draft-mtp` at 3000 tokens.

**Release actions.**  Tag `v19-8e821c729-r473` pushed with the delivery commit; the fork's `rdna-boosts` branch
re-cut and pushed to `stew675/llama.cpp` at `.tip`; the ROCm 10.2 images are the worker watcher's (built off-host).

## 261210.013 (release `v19-8e821c729-r472`) -- issue #468: the model scan is OPT-IN with a switch per half, its template findings are graded, a trusted template can be pinned by sha256, and a scan refusal stops borrowing the parse advice

**The report.**  `@DanoPTT`'s issue #468: r469 would not start their production `llama-server`, which runs froggeric's
Qwen3.8 agentic chat template (`--jinja --chat-template-file`, 28 381 chars, unmodified launcher since r381).  The
template scan refused it: after a failed tool call the template appends `SYSTEM WARNING: The previous tool call returned
an error.` inside `<tool_response>`, and the probe renders read that as "the template adds an instruction when a message
contains these words".  They named three defects separately -- the refusal's advice suggested `--chat-template-file`
when that *was* the source, `--no-model-scan` was the only escape and it also disables the GGUF scan they wanted to
keep, and the server's fallback advice (`--no-jinja`, `--chat-template chatml`) would break tool calling if followed.

**Reproduced here, first try** (`/llm/models/qwen-chat-template.jinja`, 28 234 chars -- our copy of the same v22.5
template, so the sha differs from the report's while the finding is byte-for-byte the same one): r470's binary refuses
with `rendered with tools, a tool result, message 4 (tool) with ""error":"`.  The rule is doing what it was written to
do; the defect is the *severity* and the *default*, not the detection.

**The fix (four parts, all in block `0018`).**  (1) **Both scans are opt-in with a switch each**:
`--model-scan` (a model file) and `--chat-template-scan` (a template), default off -- the maintainer's call, stated on
the issue; `--no-model-scan` keeps working.  The delivery's default-on policy is about features that help when they
run, not about a heuristic that refuses a load.  (2) **The findings are graded**: `common_chat_scan_findings` splits
`refusing` (a command, a download, a decoder, a script URL, an encoded blob, a Jinja sandbox escape) from `warning`
(the template's text depends on the words of a message / adds >= 4 words of prose on a trigger).  A template that came
with the MODEL FILE still refuses on either half (PR #419's threat model: nobody chose it); a template the USER
supplied refuses only on `refusing` and is warned about the rest, with the finding, the sha and the escape named.
(3) **`--chat-template-trust <sha256>`** (repeatable / comma-separated, `sha256:` prefix accepted) skips the scan for
exactly those bytes; the census prints the sha, and for `--chat-template-file` it is the sha of the FILE (the raw text
the parser is given -- hashing the lexer's normalised `source()` would print a digest `sha256sum` cannot reproduce, which
the gate caught).  (4) **The scan refusal is its own exception** (`common_chat_scan_error`), so `llama-server` reports
it and does **not** append the `--no-jinja` / `--chat-template chatml` parse advice that would silently break tool
calling; the pin is printed in its place.

**Verified here (gfx1201, ROCm 10.2).**  The reporter's scenario on the new binary: the DEFAULT (their launcher, no
flags) prints no scan line and the server reaches `listening`; `--chat-template-scan` logs the finding as a **WARN** and
the server still starts; `--chat-template-scan --chat-template-trust <sha256sum of the file>` logs `trusted` and no
WARN; a forged-directive template is still REFUSED, with the scan's own advice and no `--no-jinja` line.  `test-chat`,
`test-chat-template`, `test-gguf`, `test-gguf-model-data`, `test-arg-parser`, `test-preset` and `test-model-scan` are
green (the last now carries the graded-half and trust arms).  `scripts/gate-model-scan.sh` (gate **64**) **PASS 16/16**:
the default silent, each switch's own non-vacuous census, one greedy hash `sha=7e6229b260f6` with both scans off and
both on, the forged directive refused with the pin and the switch named, the server's advice arm, the appended payload
refused only under `--model-scan`, the agentic retry hint LOADING with its WARN, and the trust pin exact (the same pin
does not skip a different template).

**Re-based onto r471 mid-flight, and the base did not move.**  The amendment was written against r470, and r471
(PR #443, the LFRU decay clock) landed before the cut: the set was re-cut on r471's patch set at the same base
(`8e821c729`), block `0018` amended on top of it, and `0300` replayed.  The one thing the re-base surfaced is that
`--model-scan` no longer covers the template half, so `DIAGNOSTIC.md` §50 and the generated help say so explicitly.

**Gates (r472).**  `validate-set.sh` green: checksums, a fresh-tarball strict apply producing tree `7d0da543db94656a`,
both optional artifacts applying alone and cumulatively (`2c9244a10c92`), the Windows portability and system-header
scans, the file-set reconciliation against r471 **0 unexplained / 3 new**, block closure and the block-syntax rungs;
`check-credit.sh` **0 debt** (the `Reported-by:` trailer is on the block).  `gate-model-scan.sh` (gate 64) **PASS
16/16**; `gate-optional-build.sh` (gate 47) **PASS** (the cumulative optional tree builds `all`, every shared library
resolves); `check-offline-tests.sh` **PASS** (4 environment-exempt, 1 stale-metadata refresh);
`check-shlib-symbols.sh` OK; `check-gen-docs.sh` clean; `gate-prefill-logits.sh` **mean KLD 0.000000 / same-top-p
100.000 %** against the recorded 10.2 base (no prefill kernel moved; the point is a release obligation); the whole-set
`all` build at the tip; no GPU faults.  Corpus arm on the opt-in file scan (`--model-scan` over every GGUF under `/llm/models`, split parts 2..n
excluded, 70 files): **46 load and read 0 findings**, and the other 24 are not main models at all -- mmproj/CLIP files
(`CLIP cannot be used as main model`), draft/MTP heads (`check_tensor_dims`, `unknown model architecture`), and the
`StewFP8` experiments the loader refuses either way -- **0 scan findings anywhere**.  `test-model-scan`'s 86 shipped
templates are clean through the six shapes.

**Artifacts.**  All 20 default patches and `rdna-boosts-all.patch` re-exported from the canonical chain at `8e821c729`
(tip `bd3dfd301`, tree `7d0da543db`); both `optional/*/01xx-*.patch` re-cut on that tree (`2a73c3ef6` / `f52d9bf90`,
cumulative `2c9244a10`); `release.json` records `v19-8e821c729-r472`.  Block `0018` is +1740/-24 in 28 files.

**Release actions.**  Tag `v19-8e821c729-r472` pushed with the delivery commit; `Validate delivery set` and
`Release patch set` green (4 assets); `fork-refresh.sh --push` re-cut the fork's `rdna-boosts` branch to the recorded
tip (`gh api .../branches/rdna-boosts` reads `bd3dfd301`, tree matches); the worker built the images and
`build-containers.sh --verify-only` reads **all 6 tags present**, every moving tag carrying this release and the module
covering all 11 architectures.  `upstream/model-scan/`'s candidate still has the r469
default-on form: it is not part of the delivery and has not been re-cut to the new shape (recorded in its README).

## 261210.012 (release `v19-8e821c729-r471`) -- PR #443: the expert cache's LFRU decay clock counts POLICY CALLS (a width-invariant unit), shipped as a policy fix; both optional artifacts re-cut

**The submission, in two rounds.**  `@briansp2020`'s PR #443 (`wip/decay-per-call-r464/`) moved the MoE arena's LFRU
decay from a per-routed-id clock to one that advances by `n_used` (one token's routed ids) once per decode policy
call.  The **first revision was returned**: its rationale described a per-token period the code never had — the clock
was per routed id and `used` is not deduplicated over tokens, so stock halved every `PERIOD / n_used` *tokens at any
width*, and `ENVIRONMENT.md` ("in tokens") and the source comment ("decode steps") each described something else.  The
second revision restated the unit as one token's ids per **call**, brought the docs and the switch in the same change,
reset `dr_lag_nused` wherever `dr_lag_n` is reset, and taught `scripts/moe-trace-replay.py` both clocks.  **The
maintainer took it (option b, 2026-12-10) as a policy/purity fix**, not as a throughput win: a decay window keyed to
the call width is the same class the delivery refuses elsewhere (`GREEDY-PURITY.md` §96-§99), and no delivery arm
measured a win.

**What shipped.**  The 13 hunks, verbatim in content, placed by the promotion recipe: **`0012` takes the policy**
(`clock`'s doc + `dclock`/`last_ddecay`, the `g_period` unit + `g_decay_per_call`, `parse_env`,
`halve_counts_locked`/`decay_call_locked`, and the three call sites — all of it in code `0012` owns) and **`0008` takes
the `dr_lag_nused` plumbing** (the field plus its reset at every `dr_lag_n` site).  The split is forced, not
cosmetic: the `g_period` hunk is anchored on `0012`'s exit-census globals, and a declaration may not land later than
its readers — placing it in `0012` while `decay_call_locked` stayed in `0008` would have grown the block-closure
inventory.  Plus: `ENVIRONMENT.md` §1.2 (the `MOE_EXPERT_CACHE_PERIOD` row, **generalised** — the unit is the CALL, so
an `n_parallel` batched decode stretches it exactly as an MTP verify does), `DIAGNOSTIC.md` §1.2
(`MOE_EXPERT_CACHE_DECAY_PER_CALL`, with the **claim corrected**: "residency only, the output does not change" is not
an invariant the delivery can make — §89 — so the row states the measured arms and keeps the heat-map pin),
`scripts/moe-trace-replay.py`, a `register` row in `CONTRIBUTORS.md`, `INVARIANTS.md` r471,
`benchmarks/2026-12-10-moe-decay-per-call.md`, `patches/README.md` blocks `0008`/`0012`, and the submission's record
moved whole to `archive/work/decay-per-call-r464/` with a `PROMOTION.md`.

**Measured on this box: neutral, and the submission's one above-noise cell does not reproduce.**  Flash-Next
GSQ-RCO-IQ3_S, 2 devices `-sm tensor`, `MOE_EXPERT_CACHE_MIB=12288`/device (the PR's own shape): MTP-3 512-token decode
**78.37 -> 77.82 t/s** (6 runs each, the band 77.2-79.7 against 76.9-79.2), T = 1 **51.63 -> 51.30** (3 each), the same
cell on the SERVER's own timings **111.56 -> 111.75** (3 requests each, against the submission's +3.5 % on its server
arm).  Qwen3.6-35B-A3B Q8_0 `-ncmoe 24`: MTP-3 105.5/105.7 -> 105.5/105.0, T = 1 61.0/61.1 -> 61.1/61.8, and the arm
the submission did not run — `llama-batched-bench -npl 1,4,8` (a batched call carries `n_parallel` tokens, so the
per-call clock stretches there too) — is **neutral with no direction**.  The hit census does move (96.84 -> 96.94 %,
98.00 -> 98.21 %), i.e. the clock is live; the knob now means one thing at every width.  Text is identical everywhere
the arena reproduces (`92021e56ee6e` Qwen3.6, `e306eb962e73` Flash-Next; `none == draft-mtp` on both axes checked).

**A pre-existing defect found on the way.**  A small arena is not a text oracle — and the reason is
sharper than "residency is an input" (§89): at `MOE_EXPERT_CACHE_MIB=8192` (~35 % residency) a **speculator** arm reads
two different texts of the SAME build (`e8a81d5f6f52` / `9e4d95dad60c`) while 12288 and the auto arena (~59 %) are
stable and plain decode is stable even at 8192.  It is on **stock r470**, so it is not this change; the eager
`GGML_MOE_DEVREMAP=0` arm made the same decisions to the digit (`hits=356122 fills=8733 colds=15857`) and still
diverged, graphs-off diverges too, and the `ROCm_Host` compute backend is present at every arena — so the leading
class is a value-path race under fill pressure, not placement, not the lagged remap, not graph capture and not the CPU.
`INVARIANTS.md` r471 item 4 is the record (the fact, the measurements, what it is not, and the recipe).  **No `TODO`
item was filed, and the one this entry originally cited was removed** — an agent does not create items
(`AGENTS.md` -> *TODO items need approval*); the fix-or-ask rule applies, and this finding is awaiting the
maintainer's decision on whether it is fixed now.

**Gates on the release tree `2352624492c1`** (`gate-evidence.sh` rows recorded): `validate-set.sh` **GREEN** (strict
20-patch apply, tree match, optional 2 strict, file-set reconciliation **0 unexplained / 1 new**, block closure **10
vs the ratchet of 32** — unchanged, credit OK, both Windows lints clean); the `all` build (the scratch tree at this
content); `gate-optional-build.sh` (gate 47) **PASS** at the cumulative tree `a5c7a672` with `check-shlib-symbols`
clean; `gate-host-pool.sh` **61/61 at both `GGML_MOE_DEVREMAP` arms** (`MOE_EXPERT_CACHE_MIB=8192`, GPU0 / GPU2
0,2); `gate-host-expert-text.sh` **3/3 one text** (`332 chars sha=248ba6052886`, the flipped-library arm reported
separately); the **MTP four-axis** on Qwen3.6-35B-A3B Q8_0 at the auto arena, r470 vs r471: text identical on all four
axes (`R 9f26c57d9c34`, `P 3d2f00b19d3a`, `C 3dc7f079cdac`, `K b99f18798b64`), acceptance identical to five decimals,
t/s flat; `gate-prefill-logits.sh` **mean KLD -0.000000 / same-top-p 100.000 %** against the recorded 10.2 base
(Gemma4-26B-A4B, 3 devices `-sm layer`); `check-gen-docs.sh` clean; `check-gpu-faults.sh` clean over the whole session.

**Release metadata.**  `v19-8e821c729-r471`, base `8e821c729` (tree `746e9b3cf`), 19 official + 1 temporary = 20
default blocks, 2 optional; canonical tip **`d626bb15a3a01230f4a3ab2332affff688bdc575`**, tree
**`2352624492c1`**, optional trees `75fd03e13f` (0100) / `075cbc778a` (0101), cumulative `a5c7a672`.  The fork's
`rdna-boosts` branch was re-cut and pushed; the images are the worker's.
## 261210.011 (release `v19-8e821c729-r470`) -- PR #466: the Meta split-state pre-warm stops paying for its own arena, and the walk's recursion bound becomes explicit; both optional artifacts re-cut

**The submission.**  `@zhq445078388`'s PR #466 (`wip/meta-ss-scratch-persistent-buf-r466/`: one single-file patch cut
against `v18-8e821c729-r466`, plus a five-arm Windows ablation) reported a **2.4x-3.4x short-prompt prefill slowdown**
under `-sm tensor` on Windows and traced it to three things in `ggml/src/ggml-backend-meta.cpp`: (a) the pre-warm
walk's containers came from a `std::pmr::monotonic_buffer_resource{1 MiB}` that was `release()`d before every walk --
and that constructor owns NO buffer, so each walk handed the chunk back to the upstream allocator and the next one
took a new one (`VirtualFree`/`VirtualAlloc` plus its zero-page faults per walk on MSVC, arena churn on glibc); (b) the
walk ran on a `(tensor, assume_sync=true)` cache test even when the resolve had already hit under `(tensor, false)`;
(c) `ss_cached()` consulted only the ROOT's buffer context, so a weight / KV / state source living in another meta
buffer read as "not cached" on every visit.  Merged as the submission's own commit (`2e96c0f2`, author `yikuaier`),
then promoted into the delivery: `wip/` is deleted and the artifact is archived at
`archive/work/meta-ss-scratch-persistent-buf-r466/` with its promotion recorded in that directory's `RESOLUTION.md`.

**It is a Linux win too, and that is what was measured here.**  Their (b)/(c) reproduce: 95.6-98.0 % of the walk's
cache misses on this box are cross-buffer false negatives (4B / 27B `-sm tensor`), and in one process of a 27B
2-device `-sm tensor` run the walk visited **11.8 M nodes across 18 047 walks** and spent **180 ms** of split-state
CPU (temporary `[SSPROBE]` instrumentation); the promoted form visits **35 854** nodes and spends **45 ms**.  Clean
per-arm builds, `ROCBLAS_USE_HIPBLASLT=0`, 5/3 repeats, every range disjoint from its counterpart: prefill **194.3 ->
215.0 t/s** (27B Q4_K_XL, 2 devices, 56-token prompt, **+10.7 %**), **2383.9 -> 2602.2** (Qwen4-35B-A3B Q8_0, 3
devices, 4.4 k prompt, **+9.2 %**) and **3562.8 -> 3832.7** (the same model at `-b 2048 -ub 2048 -lzm off`, **+7.6 %**).

**Neutrality.**  Same-seed greedy text byte-identical on six shapes (27B 2-device, 4B 3-device, Qwen4-35B-A3B
3-device, Flash-Next 2-device `-sm tensor` with seqpar on, Flash-Next 2-device `-sm layer`, and the
`-ub 2048`/`-lzm off` arm); prefill logits **bit-identical** (mean KLD **-0.000000**, same-top-p **100.000 %**)
against a base recorded from the pre-r470 build at a 3-device `-sm tensor` point; `GGML_META_SS_VERIFY=1` clean over
23-length server sweeps on three models, crossing the 8-version LRU repeatedly; `-sm layer` inert.

**The finding that changed the patch: the recursion depth is no longer 1.**  `MANIFESTS.md` gate row 09 (r296) records
`calculate_split_state`'s recursion depth as **1 everywhere**, and the cross-buffer prune breaks that: it asserts
ANOTHER buffer context's cache state, which the walk cannot re-verify, so a false positive costs a level of
recursion.  Measured peak **2** (base 1) on every `-sm tensor` arm and on a 6-shape x 3-parallel `llama-batched-bench`
churn -- **9 632 B per frame**, i.e. 19 KiB of the 8 MiB thread stack that r296 overflowed at ~1200 frames.  Ablation
isolates it to (c): with the cross-buffer test reverted and everything else kept, the depth reads 1 again **and the
whole win disappears** (walk visits stay at 11.6 M, split-state 176 ms, throughput == base), so "cap at 1" was not an
option and a hard cap cannot be enforced by refusing to recurse (a split state has no partial answer).  The
delivery's addition is `ss_walk_running`: a lookup that still misses pre-warms its own ancestors instead of recursing
into them, so a miss cannot cascade and the depth is bounded at two frames **by construction**.  Its measured cost is
none (214.8 vs 215.6 t/s; 3838 vs 3866 -- inside noise).  It landed in **block `0012`**, not `0000`: `0012` is where
this code's current shape lives (the walk comment, the `ss_pin` guard and the `release()` line the change deletes are
all its).

**The re-cut and the optional artifacts.**  `patches/0012-*.patch` and `rdna-boosts-all.patch` move; `optional/0100`
and `optional/0101` are re-cut onto the new default tree (`0100` touches `ggml-backend-meta.cpp`, so its `index` lines
and sha256 move with the tree) and `release.json` records them alone at `7c945bdb8` / `e3d0238bc` and cumulatively at
`94a1057d4`.

**Gates.**  `validate-set.sh` OK (applied tree `55ccee2a5`, file-set reconciliation **0 unexplained**, credit register
50 handles / 103 rows / 0 debt); `check-shlib-symbols.sh` all 16 libraries resolve; the whole set builds at the tip
(`all` profile); `gate-prefill-logits.sh` at a 3-device `-sm tensor` point **-0.000000 / 100.000 %** against a base
recorded from the pre-change build; `gate-seqpar.sh` **PASS** (6/6 arms, GPU faults clean); `gate-host-pool.sh` **61/61** checks (its two `-sm tensor` arms `tsplit` / `tsplitnosink` read one text,
`e8e834bc572a`); the `[SSDEPTH]` probe at 2 frames and `GGML_META_SS_VERIFY=1` clean on every arm above.
Evidence recorded with `gate-evidence.sh` for tree `55ccee2a5`.

**A gate fix came out of this: `gate-seqpar.sh`'s `N_PREDICT` is 64, not 32.**  Arm 4's oracle is "the ON text
differs from the OFF anchor", and at 32 tokens the default Flash-Next arm's greedy continuation no longer separates
the two chains -- the mechanism is live (arm 3a's F32-wire arm reads KLD 0.010522 against a 0.014385 same-kernel
control) but the rounding flip lands after token 32.  Measured on the **r469** tree as well, so the vacuity is the
arm's and not this change's (`-n 32`: ON == OFF == `200edcd422c7`; `-n 64`: ON `91ef8940d66e` != OFF `55a50dee05e0`).

Record: `INVARIANTS.md` r470; `MANIFESTS.md` gate row 09 (amended); `DIAGNOSTIC.md` §51 (`ENVIRONMENT.md` §51 pointer);
`patches/README.md` block `0012`; `CONTRIBUTORS.md` (@zhq445078388, co-author).

## 261210.010 (release `v19-8e821c729-r469`) -- PR #419: the load-time model scan lands as block `0018`, on by default, with the four metadata rules the submission itself proposed; `v19-` is the first 19-official-block release

**The submission.**  `@overdoingism`'s PR #419 (v4, re-cut on r442): two scans that refuse (a) a GGUF holding data its
loader never reads -- a payload after the data section, non-zero padding, encoded metadata -- and (b) a chat template
that adds shell/download commands or a forged instruction the user never sees.  It arrived as a `wip/` form (off by
default) after two review rounds: zeros after the data section pass (v3), the scan runs inside the parse on the
parser's own reader (v3), the tail read is bounded at 1 MiB (v4) and the template probes render six shapes of
conversation (v4).  The maintainer's call: promote it as its **own block** so a later restructure audit can decide
where the rules belong.

**What was measured here (r468 tree, gfx1201, ROCm 10.2, before the re-cut).**  The r442-cut applied to the r468 tip
with one conflict (`tools/server/server-context.cpp`, the `media_marker` line) and then did **not compile**: r468's
`common_chat_prompt_part::is_input` is a method, the r442-cut code read it as a field.  That is the re-cut's fix
(`part.is_input()`), and it is the reason the block was re-cut rather than applied.  After the fix: `tests/
test-model-scan` **8 fixture groups pass**, `test-chat` / `test-gguf` / `test-gguf-model-data` / `test-chat-template`
green; **118 of 121 local GGUFs parse with 0 findings** (the three `StewFP8` experiments are non-contiguous and the
loader refuses them either way); **103 unique templates** (75 embedded + 86 in `models/templates`) clean through the
six shapes; same-seed greedy text identical with the scan on and off (`sha=b065f37593b3`); a 3-part split logs 3
census lines and an mmproj 1; the scan costs **+6.8 / +8.0 / +9.7 ms** over an 18-23 ms header parse.

**The promotion's four rules.**  v4's metadata rules caught only u8/i8 arrays, and the submission's own port review
had already named the rest as gaps.  Each is now a rule, with a fixture on both sides and **0 findings on the 118-file
corpus**: a bool array counts with the byte arrays and a bool value other than 0/1 is a finding (2 MiB of arbitrary
bytes was passing); any other array above 1 MiB is a finding unless its length is the token count (32 MiB of f32 was
passing); a string array above 64 KiB is a finding except `tokens`/`merges` (10 MB split into 250-character strings
was passing); and the base64/length rule runs on key names too (a 300-character key was passing).  The rule set is
still a filter, not a fence, and the block's notes say so (per-value caps; a tail read from a `FILE`; the TTS
template's source-only scan).

**The promotion mechanics.**  Both scans are **on by default** (the delivery's default-on policy) with
`--no-model-scan` / `LLAMA_ARG_MODEL_SCAN=0` as the kill switch (`DIAGNOSTIC.md` §50, `ENVIRONMENT.md` §50 pointer);
`llama_model_default_params()` and `mtmd_model_params` default on; `llama-tts` and `diffusion-cli` now pass the flag
(they used the function's default and would not have scanned).  The three generated docs are regenerated **in the
block** (it is the last official block that touches `common/arg.cpp`).  Block `0018` is +1533/−24 in 28 files,
`n_blocks` 18 -> 19, prefix `v18-` -> `v19-`, `n_default` 19 -> 20.  `0300` re-applied on the new tree unchanged
(subject/contents; only its context moved), and both optional artifacts were rebased on the new default tree and
re-exported (content byte-identical; only the cut's parent/tree changed).

**Credit.**  The rules, limits, pattern list and fixtures are `@overdoingism`'s: the block's `From:` is theirs, with
`Assisted-by: Claude Opus 5.5` in place of the submission's `Co-authored-by:` (upstream's own convention);
`CONTRIBUTORS.md` moves the row from `register` to **author** and now names both the block and the pre-flight tool.
`utilities/model-scan/` stays as the pre-flight form and its "the in-engine form was not integrated" sentence is
corrected.

**Gates.**  `validate-set.sh` green (strict apply on a fresh tarball produces the recorded tree; both optional
artifacts apply alone and cumulatively; 0 unexplained in the file-set reconciliation, 1 new; closure **10**
violations = the baseline, no growth -- the test helper was renamed after it collided with block `0012`'s static
`read_all`).  `gate-model-scan.sh` (gate **64**) **PASS 8/8**: fixtures + shipped templates, the census and its
absence under the kill switch, one greedy hash across the arms, the crafted template refused and loaded by the escape,
an appended 4-byte payload refused and loaded by the escape.  `check-gen-docs.sh`, `check-offline-tests.sh`,
`check-shlib-symbols.sh`, `check-prefill-logits.sh` (no prefill kernel moved; the point is a release obligation),
the whole-set `all` build and `check-gpu-faults.sh` are recorded below/with the release.

**Artifacts.**  All 20 default patches and `rdna-boosts-all.patch` re-exported from the canonical chain at
`8e821c729` (tip `50a4a43d9`, tree `7fc6e5d8`); both `optional/*/01xx-*.patch` re-cut on that tree;
`release.json` records `v19-8e821c729-r469`.

## 261210.009 (`r468` tree + this change, issue #451) -- the images now ship the RPC backend and `ggml-rpc-server`; the version/pairing finding recorded

**The report, and what it actually was.**  `gyzod` paired an rdna-boosts client with a stock `ggml-rpc-server`
and got `[supports_op] malformed request` after a handshake both sides accepted at 11.0, and read that as "the
protocol version wants a bump".  The fork already bumps the patch digit (`RPC_PROTO_PATCH_VERSION` **12** since the
r400 re-base), and it cannot work: upstream's `negotiate_hello()` compares `response.major` and `response.minor`
only and never `response.patch`.  The wire really differs in two independent ways -- this enum inserts 7 fork ops at
89..95 and carries `ALL_GATHER`/`TOKEN_SCATTER`, which **shifts 12 upstream op indices** (UNARY 89->96 ...
SIGMOID_BACK 100->109), and D101 widened `GGML_MAX_SRC` 10->12, so `rpc_tensor.src[]` is 16 bytes wider
(**320** here against **304** on the stock tree).  The server then reads `n_tensors * sizeof(rpc_tensor)` at the
shorter stride, which is the malformed request.

**The other half, which is the part that matters for the delivery.**  Everything the wire depends on is shared,
backend-agnostic code: the version triple in `ggml/include/ggml-rpc.h`, `GGML_MAX_SRC`/`GGML_OP_COUNT` in
`ggml/include/ggml.h`, and `rpc_tensor` in `ggml/src/ggml-rpc/ggml-rpc.cpp`.  None carries a backend conditional
(the `enum ggml_op` body has no preprocessor directives, the RPC TUs reference no `GGML_USE_*`), and one probe TU
compiled under no define and under `GGML_USE_HIP`, `_CUDA`, `_VULKAN`, `_SYCL` and `_METAL` reads
`GGML_MAX_SRC 12`, `GGML_OP_COUNT 110`, `sizeof(ggml_tensor) 352`, `sizeof(rpc_tensor) 320` in all six; the HIP
build's server announces `Starting RPC server v11.0.12`.  So mixing BACKENDS from one tree is exact and needs no
version work, and the mismatch is two TREES.  Recorded as `INVARIANTS.md` r469, with the rules (never call it a
backend mismatch; never move `RPC_PROTO_MAJOR_VERSION`; the real fix is an upstream patch-digit compare; an RPC
device is a capability boundary because the RPC backend registers the delivery's `moe_cache_*`/`slab_*`/
`gtt_store_*` slots as `nullptr`).

**The change.**  `-DGGML_RPC=ON` on the image's `cmake_one` in `.devops/rdna-rocm.Dockerfile` (ggml's default is
OFF, so the published images carried neither `libggml-rpc.so` nor `ggml-rpc-server` and `--rpc` answered "RPC not
supported in this build": an image could be neither side of a mixed-vendor pair).  Docs: a new `CONTAINERS.md`
*RPC* section, a `README.md` *Mixing a second vendor's GPU over RPC* section, both pointing at the same-tree rule.
No patch artifact moved, so no block change and no block renumbering; the flag is in the delivery's own
image recipe, not in `patches/`.

**Verified (smoke, `scripts/build-containers.sh --arch gfx1201 --force`, target `full`, built NOT pushed,
**8m50s** on this box, ccache warm from the r467 smoke).** The Dockerfile step ran with `-DGGML_RPC=ON` and the
build finished with the module guard green on the final file; inside the image `/app/ggml-rpc-server` (197,616 B)
and `/app/libggml-rpc.so` (343,232 B) both exist, `ldd -r /app/ggml-rpc-server` reports **0 undefined symbols**,
the server prints `Starting RPC server v11.0.12` with its endpoint, and `/app/llama-server --rpc 127.0.0.1:59999`
now answers `Failed to connect` instead of `RPC not supported in this build` (an unreachable endpoint, i.e. the
option is wired).  The local tags the smoke wrote are local only; nothing was pushed.

**Owed.**  The published r468 images predate this change and still have no RPC, so a consumer pairing against an
image must wait for the next release's worker build; that build is the one that must be checked with
`scripts/build-containers.sh --verify-only` as usual.  A container used as the *client* side of a pair also needs
its peer from the same tag, which is now the same tree by construction.

## 261210.008 (`r468` tree, issue #453) -- the mixed pair's `-sm layer` decode gap is the XTX's APPLIED sclk ceiling, not the two libraries: the owed per-kernel DURATION instrument, run

**The gap reproduces on the `r468` tree, exactly as `r467` recorded it, and it is not the libraries.**  Release
`v18-8e821c729-r468` (delivery commit `5d896025`), re-cut here with `scripts/apply-all.sh` from `8e821c729`: tree
`37daa4df82e82a6e88ddf27a108c2f495318e6ae`, tip `ecd33010b`, both as `release.json` records.  Shape B
(`build-dl` gfx1201 + the executables, `build-gfx1100`, `build-multi-ar` for the union) plus the one-library control
(`build-fat-dl`, `-DAMDGPU_TARGETS="gfx1201;gfx1100"`, `-DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
-DGGML_NATIVE=OFF`, never `GGML_NATIVE=1`), every build `-DGGML_HIP_RCCL=1` and the campaign's
`GGML_HIP_NO_VMM=ON`.  Preflight green on all five points: `rocminfo` reads gfx1036/gfx1100/gfx1201 (the iGPU is
the 1036: not tunable, not used, and pinned out), each card runs a 27B alone, `--list-devices` reads `arch probe:
visible 'gfx1201 gfx1100' -> opening libggml-hip-gfx1100.so, libggml-hip-gfx1201.so` and then **ROCm1 (XTX)
FIRST**, `sha256sum build-dl/bin/libggml-hip.so build-dl/bin/libggml-hip-gfx1201.so` agree (`4905fd85...`, the
re-install trap checked rather than assumed), the module's `--offloading` reads `gfx1100 gfx1201`, and a `-sm
tensor -ts 1/1` arm prints `transport=multi-ar (libggml-multi-ar.so, ABI 2)` and a 766-collective teardown.

**The partition is a DEVICE-KEYED statement, and that is the first thing to compare.**  Both cards tuned (`manual`,
R9700 -70 mV / 250 W, XTX -50 mV / the kernel-clamped 294 W).  With `-dev ROCm0,ROCm1` in BOTH builds (Qwen4-35B-A3B
Q8_0, `-lzm off -ncmoe 0 -c 4096`) the `-sm layer -ts 1/1` placement is identical **by device name**: ROCm0 (R9700)
18146.51 MiB, ROCm1 (XTX) 16916.53 MiB, `CPU` 20752.42 MiB, `CPU_Mapped` 515.31 MiB, compute buffers 202.90 (two
libraries) / 204.01 (one library) and 273.29 / 274.40, graph `nodes = 4154` at tg (5684 at pp), `splits = 3`, 4
sched copies, on both sides.  **Without `-dev` the two builds put the 18146.51 MiB half on DIFFERENT CARDS** -- the
two-library loader lists the XTX first, so position 0 is `ROCm1`, and the r467 evidence line ("identical partition
18146.51 / 16916.53") is satisfied by two different placements if it is read as sizes alone.  `-dev ROCm0,ROCm1`
is what makes the arms comparable, and it is now part of the rule rather than an accident of the harness.

**The rates, interleaved `T L L T`** (`llama-bench -sm layer -ts 1/1 -dev ROCm0/ROCm1 -ngl 99 -ncmoe 0 -lzm off
-b 2048 -ub 2048 -fa auto -p 2048 -n 128 -r 3`):

| arm | pp2048 | tg128 |
|---|---|---|
| T (two libraries) | 5121.84 | 87.06 |
| L (one library) | 5338.96 | 98.84 |
| L (one library) | 5352.06 | 98.95 |
| T (two libraries) | 5103.90 | 86.95 |

tg128 **0.879-0.881** (-12.0 %) and pp2048 **0.954-0.959**, i.e. the r467 gap to the point: "-12.1 % decode,
-3.5 % prefill" reproduced as -12.0 % / -4.1..-4.6 %.  `-lv 4` on the same shape prints **no** `transport=`,
`comm domain` or `multi-ar` line (0 matches), so a layer split still opens no collective at all and `r468`'s module
change cannot be in this path.

**Part 2, the instrument the record asked for: per-kernel DURATION.**  Four `rocprofv3 --kernel-trace` runs, same
command, `-n 8` and `-n 72`, per build, so `n72 - n8` isolates 64 decode tokens exactly.  Kernel COUNTS are
identical per device in both builds (11556 on the R9700, 9477 on the XTX), and so are the kernels: 86 shared names
with **identical** `VGPR_Count` / `Accum_VGPR_Count` / `SGPR_Count` / `LDS_Block_Size` / `Scratch_Size` /
`Workgroup_Size` and grid (the only difference is `__amd_rocclr_copyBuffer`'s address-dependent grid).  The
durations are not identical:

| device | T (two libraries) | L (one library) | T/L |
|---|---|---|---|
| ROCm0 R9700 gfx1201 | 131184 us | 128335 us | **1.022** |
| ROCm1 XTX gfx1100 | 116292 us | 89902 us | **1.294** |

So ONE device's kernels run 29 % longer while the other's are unchanged.  On the XTX the slowdown is broad (26
shared kernels, per-launch `T/L` median 1.42, p10 1.08, p90 1.65, time-weighted 1.287) and the largest deltas are
the compute-bound ones: `hc_mix_combine_rms_gamma_q8<true>` 7.78 against 4.27 us (x1.83), `topk_moe_cuda` 12.16
against 8.50 (x1.43), `mul_mat_vec_q_ksplit<Q8_0>` 88.82 against 68.82 (x1.29, 405 launches); the bandwidth-bound
`mul_mat_vec_q_moe<Q8_0,4>` moves least at x1.30 but carries the biggest absolute delta.  On the R9700 the same
comparison is a per-launch median of **1.0009** (time-weighted 1.027): nothing moved there.

**The third number, and the verdict: it is the CLOCKS.**  `hwmon freq1_input` (live sclk, 10 ms samples) through a
400-token `--ignore-eos` decode loop, steady window:

| | R9700 sclk | XTX sclk | R9700 mclk | XTX mclk |
|---|---|---|---|---|
| T (two libraries) | 1560-1624 | **1487** | 1258 | 1249 |
| L (one library) | 1630-1639 | **3286** | 1258 | 1249 |

The XTX is at roughly HALF the clock in the two-library build while its memory clock is at the maximum in both,
and the R9700 barely moves -- which is the same shape as the per-kernel durations (one device slower, uniformly,
compute-bound kernels slowest).  The confirming control is to pin the level: with the XTX at
`power_dpm_force_performance_level=high`, the SAME two builds read tg128 **94.83 / 94.81 against 96.32 / 96.34 =
0.984**, i.e. the gap collapses to 1.6 %.  Idle time is the remainder and not the cause: kernel time accounts for
+29.3 ms of the +87.5 ms wall delta per 64 tokens (~one third), the rest being the second device waiting on the
slower one.

**The trap this leaves: `manual` is not a state, it is a label.**  After the `high` control the level was restored
to `manual`, and the gap did NOT come back (`tune-gpu.sh` re-run included): T 95.14 / 95.14 against L 96.35 / 96.47
= **0.987**, with the XTX live sclk at 1910 (T) / 2553 (L).  Re-committing the OD table (`s 1 3000`, `s 0 500`,
`c`) did not restore it either (T 90.1 t/s, XTX live 1624).  All three states read
`performance_level=manual` and `OD_SCLK 1: 3000Mhz`; only the LIVE clock distinguishes them, and the applied
ceiling moved 3286 -> 1910 -> 1624 MHz across three writes that changed nothing visible in sysfs.  So the r467
-12 % is a property of the state the XTX was in, not of the two-library build: at a pinned level, and in the stock
ceiling state, the two arms are within 1.3-1.6 %.  A driver reload is what restores the first state; this session
did not reboot the box and does not claim the -12 % is re-runnable here until it does.

**What this session excluded, so the next one does not repeat it.**  The kernels (same code object: counts,
registers, LDS, scratch and grid all identical), the copy path (no cross-library copy kernel in any delta; the
R9700's `__amd_rocclr_copyBuffer` is unchanged), the rebase (the `r468` module is never opened in a layer split --
0 `transport=` lines), the collective (a layer split creates none), and `-ncmoe` (not used: `-ncmoe 0`, fully on
the cards apart from the 20752 MiB CPU buffer this model always has).  Idle gaps are measured and secondary.

**The follow-ups.**  `scripts/tune-gpu.sh` is now in the repo (published at the maintainer's decision, 2026-12-10;
referred to from `README.md`) with `--status` and a new root-free `--watch SEC` that samples the live sclk, because
that is the only readout of the applied ceiling; `BUILDING.md` gains the two rules (pin `-dev` by NAME in both
arms, and quote a mixed `-sm layer` rate with its DPM state and live clock); `INVARIANTS.md`'s r467 entry is
corrected in place.  Nothing here changes a patch, a block, a gate or an image, so `validate-set.sh` is not owed,
no block decision arises, and `--check-module`/`--verify-only` are not owed either (no image is built).
Record: `~/.cache/rdna-boosts/mixed-r468-layer/` (rate logs, four kernel traces, clock samples, `analyze.py`).

## 261210.007 (r468) -- the release actions: the tag, the green workflows, the fork branch at `.tip`, and the worker's image build

**Tagged `v18-8e821c729-r468`** (delivery commit `5d896025`, annotated tag pushed to
`stew675/llama-cpp-rdna-boosts`) on the work of `261210.006`.  The tag-triggered workflows are **green**: *Release
patch set* published `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json` and `SHA256SUMS`, and *Validate
delivery set* passed on both the tag and the `main` push.  `scripts/validate-set.sh` was re-run on the committed tree
immediately before the tag (applied tree `37daa4df82e82a6e88ddf27a108c2f495318e6ae`, 18 official + 1 temporary = 19
default blocks, 2 optional).

**The fork branch.**  `scripts/fork-refresh.sh --push --yes` re-cut `rdna-boosts` in `~/llama.cpp` from
`release.json.base` with `apply-all.sh`: strict `git am`, **applied tree == `release.json.tree`** and **applied tip
`ecd33010b` == `release.json.tip`** (the value `make-release.sh --tip` recorded after the re-cut -- the working
chain's `7e38156e3` has the same tree and is never the recorded tip), then `--force-with-lease` (lease read
`a14bc41d8`, i.e. r467) to `git@github.com:stew675/llama.cpp.git` only.  Freshness checked on the ref:
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`ecd33010b0f632a2f0671e070ba672977e12219e`.

**The images landed, and the first verification was a FALSE NEGATIVE in the new check.**  The worker saw the tag at
its 07:20 run and built + pushed `r468` in about six minutes (warm ccache), and the published artefact is
**correct**: read inside the image, `/app/libggml-multi-ar.so` carries
`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201` (871 240 B) and the
`...arches` label states the same eleven -- the `/app/full` exclusion and the three-stage guard did their job on
the file a consumer pulls.  What failed was **`--verify-only` on the worker**, which has no ROCm install outside
the images: `check-module-arches.sh` fell back to `/opt/rocm/llvm/bin/llvm-objdump`, did not find it, read an
EMPTY list and reported `it carries: nothing` -- a guard that turns a missing TOOL into a defect.  The worker
therefore marked the release unbuilt and filed issue #467.  Fixed: the script exits **2 (UNKNOWN)** when it has
no objdump, and `--verify-only` now reads the arch list with the **image's own** `llvm-objdump`, inside the
container, and passes it to the same comparison (`--arch-list-from`), so the check needs no host tooling at all.
A second benefit: the check no longer copies a `.so` out of the image to grade it.

**Closed out.**  With the fix pushed (`e0e627bc`), `--verify-only` on `radiance` against this release reads **OK: all 6
tags resolve** and `MODULE ... (covers 'gfx1030;gfx1100;...;gfx1201')`.  The worker's `last-built` was set to
`v18-8e821c729-r468` (its own next run reads `up to date`, so a published release is not rebuilt), its auto-filed
issue **#467 was closed with the evidence**, and its `failed-<tag>` marker was renamed.  **The tag carries the
pre-fix checker**, so a later re-verification of r468 must run `main` (or the next release's tag).

**The images** are the worker's (`radiance`, `scripts/container-watch.sh` from cron every 10 min).  It saw the tag at
its 07:20 run and started `build-containers.sh --push --prune` for the 10.2 line (log
`~/.cache/rdna-containers/build-v18-8e821c729-r468.log`).  **The acceptance test is
`scripts/build-containers.sh --verify-only`**: on r467 it FAILS on module coverage (the published module carries
`gfx1030` while the image serves eleven, with all six tags resolving), so this release's images pass only if the
`/app/full` exclusion and the three-stage guard did their job on the artefact a consumer pulls.

## 261210.006 (r468) -- the collective module's all-reduce was the SLOW path at 3+ ranks, and the r467 image shipped a one-architecture module under six perfectly resolving tags

**Two defects, both found by grading the artefact instead of the intention.**  (a) The module served
`ggml_cuda_ar_allreduce_raw` (the fused pipeline) for every rank count of three or more: it had the 2-rank
copy-engine single-exchange form (`TODO` #461) and nothing between it and the pipeline, because the delivery's
multi-rank copy-engine arm lived in a per-arch library's `ggml-cuda.cu` — the same defect #461 fixed for two ranks,
one rank count up.  The pipeline at `n` ranks pulls EVERY peer's whole tensor, `(n-1)x` the data against the
copy-engine shape's `2(n-1)/n`, and it measured exactly like the delivery's own `GGML_CUDA_ALLREDUCE=internal` arm on
the same box (1572.5 against the module's 1581.0 t/s, dense 27B pp2048, 3 x R9700) while the delivery's default
copy-engine arm read 1937.5.  So a **three-rank mixed set** (the reporter's shape) would have run its prefill on the
slowest all-reduce the delivery has, and a homogeneous module arm was 18 % (dense) / 21 % (MoE) behind one library.
Fixed by moving the algorithm to the shared core as a raw-pointer entry (`ggml_cuda_ar_ce_multi_raw` +
`ggml_cuda_ar_ce_multi_applies` in `allreduce-hip.cu`, the module's scratch in `multi-ar.cu`), so every rank count
of three or more takes reduce-scatter + all-gather with one direct send per peer per phase; the pipeline stays the
decode-sized arm and the fallback, and `GGML_CUDA_AR_CE_SINGLE=0` now governs BOTH copy-engine forms.
(b) The **r467 image** shipped `libggml-multi-ar.so` carrying `gfx1030` only (issue #453 comment 7585522716,
`@slavap`), i.e. the r463 defect again, from a second site of the same class: the guard added at r467 reads
`/app/lib` in the BUILD stage, and the `full` stage's `COPY --from=build /app/full /app` landed a module AFTER it —
`/app/full` was filled with `cp build/bin/*`, and the first architecture's build directory is a full build.  The
guard could not see the file that ships.  `/app/full` no longer carries a module, and `.devops/check-module-arches.sh`
now runs in three stages (build, `base` after its `COPY`, `full` after ITS `COPY`), on the file each stage ships.
`--verify-only` also stopped trusting the registry: it reads the module out of the published image and grades it
against a new `io.github.stew675.rdna-boosts.arches` label, and `--check-module` builds and grades the eleven-arch
module with no image build at all (~10 s warm).

**The numbers** (all 3 x R9700, `-sm tensor -ts 1/1/1`, Release, `HIP_VISIBLE_DEVICES` pinned; "module" is the
`GGML_CUDA_AR_MODULE=force` diagnostic arm, "chain" the delivery's own copy-engine arm, "pipe" the module with the
copy-engine form switched off):

| shape | chain | module | pipe (the pre-r468 behaviour) |
|---|---|---|---|
| dense 27B Q5_K_M pp2048 | 1941 / 1941 | 1938 / 1925 | 1581 (**-18.4 %**) |
| dense 27B tg128 | 55.0 / 55.0 | 55.1 / 54.9 | -- |
| 35B-A3B MoE Q4_K_M pp2048 (`-lzm off -b 2048 -ub 2048`) | 7805 / 7880 / 7909 | 7795 / 7808 / 7852 | 6171 / 6174 / 6174 (**-21.5 %**) |
| Qwen4-35B-A3B Q8_0 pp2048 (`-lzm off -b 2048 -ub 2048`) | 5953 / 5898 | 5925 / 5912 | -- |
| the same, tg128 | 98.5 / 98.3 | 98.6 / 98.6 | -- |

prefill within **0.6 %** on every shape and decode at 0 %, so the module is at parity with the hand-built library
at three ranks as it already was at two (2 x R9700, 9B Q8_0, `GGML_CUDA_AR_MODULE=force` 89.64 tg64 against the
fused pipeline's 89.96; 2-device arms re-measured this session at parity: dense 27B pp2048 1894 against 1902,
9B 6723 against 6623).

**The oracles, not the rates.**  Same-seed greedy text is byte-identical between the arms at **2 and at 3 devices**
(27B `663 chars sha=b2db6562ec8e` — the campaign's own record — and the MoE `652 chars sha=065817c76b95` at 2
devices, `639 chars sha=4a9dd8395acc` at 3; each arm agrees with its own device count).  And
`gate-prefill-logits.sh --ppl build-dl/bin/llama-perplexity --device 0,1,2 --sm tensor
--ab "GGML_CUDA_AR_MODULE=force"` read **mean KLD 0.000000 / same-top-p 100.000 %** between a base recorded on the
module arm and a candidate on the delivery's arm, i.e. the new form's arithmetic is the delivery's.  The
non-vacuity arm is `GGML_CUDA_AR_CE_SINGLE=0`, which restores the pipeline rate above; the teardown census prints
`the N-rank copy-engine all-reduce ran: N call(s) served by the module (reduce-scatter then all-gather; the fused
pipeline served the smaller tensors)`.

**Why the campaign chose the pipeline, and why that was wrong.**  It never had a three-rank set to measure: the
mixed pair was two devices, and `README.md` §9.11/§9.16.2 records the 3-rank arm as "cannot be constructed on this
box".  The module's design note ("one launch per rank", the fused pipeline) was written for the 2-rank shape, and
`TODO` #461's port then covered exactly the case that had a measurement.  The rule that was missing is the one this
entry adds: **a transport must not serve a rank count it was never measured at** — a fallback is not a design.

**Gates run (r468).**  `validate-set.sh` (fresh tarball strict apply, applied tree
`37daa4df82e82a6e88ddf27a108c2f495318e6ae`, checksums, optional re-cuts at `930a93b926f17aec3db5a9b89650194110935030`,
file-set reconciliation **0 loss / 0 gone / 0 shrunk** against r467), `check-block-closure.py` (10, unchanged),
`check-credit.sh`, `check-windows-portability.sh`, `check-shlib-symbols.sh` (34 libraries, every symbol resolved),
`gate-optional-build.sh` (**PASS**, 2 artifacts), the whole-set `all` build at the tip, `gate-prefill-logits.sh`
canonical (**0.000000 / 100 %**, build `7e38156e3`) and its 3-device module A/B (**0.000000 / 100 %**),
`build-containers.sh --check-module` (**PASS**, eleven arches), and `check-gpu-faults.sh` (clean).
**The instrument that would have caught it, and one tooling fix it forced.**  `build-containers.sh --verify-only` on the **r467** image now FAILS (`1 module-coverage`): it reads `/app/libggml-multi-ar.so` out of the published image (the image was pulled here for the diagnosis) and reports `it carries: gfx1030 ` against the eleven the image serves -- every one of the six tags resolved.  That is the check that was missing, and it is what a release now runs.  `check-credit.sh` gained the `|| true` that its own r431 note already documents one branch below: a register row whose `landed in` names a delivery DIRECTORY (`.devops/`, no file after it) aborted the whole check under `pipefail` with no output at all.  `gate-module-decline.sh` / `gate-module-bytes.sh` need a mixed pair and cannot run on three identical cards;
`gate-arch-variants.sh`'s mixed arms are the same SKIP, and the homogeneous arms' shape (one card per arch) does not
exist here either.  Block `0016` carries the code (canonical chain commit `416902bfe`), tip `ecd33010b` (the apply-all-produced commit `release.json` records — the WORKING chain's `7e38156e3` has the same tree and is never the recorded tip), tree `37daa4df82e82a6e88ddf27a108c2f495318e6ae`.

## 261210.001 (r467) -- the mixed-split boundary promoted: blocks `0001` / `0016`, a register closed empty, and the campaign leaves `wip/`

**The promotion.**  `archive/work/mixed-split-boundary/` (formerly `wip/mixed-split-boundary/`) is blocks `0001` and
`0016` as of `v18-8e821c729-r467`; the campaign's register is empty and this entry is the closure record for the
campaign's `TODO` `#461` (the `ce` single-exchange form is in the shared collective core) and `#464` (the
sequence-parallel slice forms are served on a mixed domain).  The mapping is the restructure's own rule
(`archive/work/patch-restructure/LAYER-MAP.md` §1: R1 code closure, R2 the seam rule with the call line in the
owner's block) and it was derived, not chosen: `0001` carries what identifies a library -- the buft NAME after its
device, the arch-probe line, and (measured and **not** shipped) the loader's device order -- and `0016` carries
everything whose premise is *another library's* buffer or another library's rank: `ggml_backend_comm_rank_stream`,
the cross-library copy fix, the shared `ce` 2-rank single-exchange form, the module's arch decline, the ABI-2
sequence-parallel serve, and the RCCL ring becoming a 3+-rank arm.  The copy fix could not go in `0001`: its hunk
calls `ggml_cuda_ordinal_of_bus_id`, which the comm layer owns, so `0001` would break R1 and buy a
`BLOCK-CLOSURE-ALLOW.tsv` row for a misplaced hunk.  `check-block-closure.py` reads **10**, unchanged from r466;
`check-rung-file-sets.py` reads **0 unexplained** on both touched rungs and on the whole set.

**The rebase.**  r466's tip (`aa43975e4`, tree `7532f6fa`) plus the seven shipping diffs, applied in order with
`git apply -3`, one commit each, with the campaign's diagnostics commit dropped.  **No hunk conflicted**, contrary to
the expectation: r466's delta in the touched files (a Windows-only comm flush and a GDN alloc-dep) is additive, so
the three-way merge took every hunk at its own context.  The r466 code was then verified present by grep, and the
applied tree compared byte-for-byte against the campaign's own chain (`165c776be`, tree `90f7ccfc`).

**The retest (a re-base is a decode AND prefill change).**  Mixed pair against a rebuilt one-library (`build-fat-dl`)
control, both cards pinned to their tuned DPM state (`~/bin/tune_gpu.sh`: R9700 -70 mV / 250 W, XTX -50 mV / 294 W —
294 W because that is the card's `power1_cap_min`; a literal 293 W write is `EINVAL`), interleaved, MoE =
Qwen4-35B-A3B Q8_0 fully resident (`-ncmoe 0 -lzm off`), dense = Qwen3.8-27B Q5_K_M, `-ts 1/1`:

| shape | mixed | one library | delta |
|---|---|---|---|
| MoE 35B-A3B Q8_0 resident, `-sm tensor` pp2048, **seqpar on** | 7036.41 | 7063.45 | **-0.38 %** |
| the same, seqpar off (`LLAMA_SEQPAR=0`) | 5983.16 | 5994.49 | **-0.19 %** |
| the same, pp8192, seqpar on | 5933.41 | 5966.04 | **-0.55 %** |
| the same, pp8192, seqpar off | 5139.05 | 5163.57 | **-0.47 %** |
| the same, `tg128` (decode) | 123.42 | 123.28 | **+0.11 %** |
| the same, `-sm layer` pp2048 | 5087.22 | 5306.65 | **-4.14 %** |
| the same, `-sm layer` `tg128` | 87.88 | 96.09 | **-8.54 %** |
| the same, **host experts** (`-ncmoe 39`, seqpar off) pp2048 | 5817.47 | 5827.67 | **-0.18 %** |
| the same, host experts, pp8192 | 5196.08 | 5015.94 | **+3.59 %** |
| dense 27B Q5_K_M, pp2048 | 1989.72 | 1999.55 | **-0.49 %** |
| dense 27B Q5_K_M, `tg256` | 49.04 | 48.98 | **+0.12 %** |

Every tensor-split row and the dense pair are inside the run-to-run band, the host-expert rows are at parity or
ahead (they gain from the ring no longer being selected on two ranks, `261210.003`), and **the two `-sm layer` rows
are this release's correction to the campaign's §9.15 claim**: that gap is real and is 4-12 % depending on the run,
not 1.4 % — it reproduces on the r463 tree with the same fixes, survives every switch that was tried, and does not
move when the partition is forced identical (`INVARIANTS.md` r467, `WORKLOG.md` 261210.002).

**A ratio is the measurement; an absolute rate is not comparable across sessions** (`INVARIANTS.md` r467).  The
tensor split — the shape the delivery is validated on — is at parity everywhere, seqpar is at parity (it was -27 %
before the serve), and the host-expert arm is now *better* than one library's **old** default because the ring is no
longer selected on two ranks (`261210.003`).  The `-sm layer` rows are this session's correction to the campaign's
§9.15: the decode row is a real -12 %, not -1.4 % (`261210.002`).

**Coherence, read and not just hashed** (the maintainer's requirement, and the one a hash cannot answer): a new
shipped prompt `prompts/long-context-70k.txt` (249 925 B, **58 691 tokens**, sha256 `6e18a30f…`) is twelve whole
wikitext-2 articles plus one instruction, and 200-300 greedy tokens were read on three arms:

| arm (`-c 61440`, q8_0 KV, `--temp 0 --seed 42`) | prefill | gen | what the text does |
|---|---|---|---|
| mixed, 35B host experts (`-ncmoe 39`) | 4957 t/s | 101.6 t/s | names all twelve articles, writes the 180-word summary, then cites Du Fu's posthumous reputation as the claim to question |
| one library, same shape | 4845 t/s | 100.7 t/s | same structure, and cites the Naktong Bulge troop numbers instead |
| mixed, dense 27B | 1581 t/s | 42.7 t/s | correct summary, and catches a real contradiction in the source (Ise-class "scrapped 1946-47" vs sunk July 1945) |

No repetition loop, no off-topic drift, no truncation except where the token budget ran out, and the kernel journal
is clean after the last deliberate GPU reset.  The same long prefill exercised the serve at scale: the teardown
counts **5010 collectives served by the module, 4582 of them the sequence-parallel reduce-scatter/all-gather, 428
rank-launches on the rank's own stream, 0 ordered by the event pair**, with `reduce-scatter 3 by the comm backend, 0
as all-reduce + slice, 0 as fallback` and `token all_gather 5 by the comm backend, 0 as generic copies`.

**Gates.**  `validate-set.sh` green (tree `89909179`), `check-block-closure.py` 10 (unchanged), `check-rung-file-sets.py`
0 unexplained, `check-credit.sh` clean, `check-shlib-symbols.sh` 33/33 on the `all` build,
`scripts/gate-prefill-logits.sh` on the mixed `-sm tensor` point **mean KLD 0.000556 / same-top-p 99.039 %** against a
base recorded with `GGML_CUDA_AR_MIXED_CE=0` (so the module's wire against the fallback is measured, not asserted),
`gate-arch-variants.sh` (2/6/7/8/10 PASS, 1/3/4/5/9 SKIP with their premise named, 0 FAIL),
`scripts/gate-module-decline.sh` (gate 62: GOOD/DEGRADED/RESTORE, the degraded module refused *by name*, exit 0, and
the pre-change build aborting on the same module), `scripts/gate-module-bytes.sh` (gate 63: `module: ABI 2, arches
'gfx1201,gfx1100'`, 1 048 576 + 65 536 elements, ranks identical, worst |err| 0.000e+00 against an exact host
expectation), `check-gpu-faults.sh` clean.  `gate-optional-build.sh` is NOT owed (no optional artifact changed);
`check-gen-docs.sh` is not owed (no block touched `common/arg.cpp`).  Both campaign gates moved into `scripts/` and
SKIP loudly, never PASS, on a box without a mixed pair.

**Docs.**  `patches/README.md` gained the *261210.001* amendment and the `0001`/`0016` layer sections;
`DIAGNOSTIC.md` §46 gained the three slice forms, the ABI-2 word, the two-question ABI/arch distinction, the
`does not carry ARCH (it covers 'LIST')` decline, the teardown's slice count and the seqpar census as the
non-vacuity arm, and §6's `GGML_CUDA_AR_CE_SINGLE` row names the module as a fourth route to the same code;
`BUILDING.md` is rewritten in Simplified Technical English and carries the arch-union rule and the device-order
caveat; `CONTAINERS.md`'s guard RUN now really exists in `.devops/rdna-rocm.Dockerfile` (`261210.004`);
`INVARIANTS.md` gains three r467 entries and the DPM rule's `(r464)` tag is corrected to `(r467)` — the release that
ships it; `CONTRIBUTORS.md` gains @slavap (`reported`, trailer in `0016`) and @kapitalmouse (register row).

## 261210.002 (r467, issue #453) -- two things the mixed pair measures that the delivery does NOT ship: the loader's device order, and the `-sm layer` parity claim

**Both were found while answering "why is `-sm layer` lower now?" against the maintainer's own snapshot of the
session-3 table, and both end in a recorded fact rather than code.**

**First, the device ORDER is a performance variable, and the order that makes the names ascend is the slow one.**
The build's `--list-devices` reads `ROCm1 (XTX), ROCm0 (R9700)` because the loader opens the variant libraries in
file-name order and `gfx1100` sorts before `gfx1201`, while a one-library build reads `ROCm0, ROCm1`.  Every
positional argument indexes that list, so `-ts 0.52/0.48` gave the first-NAMED card **16052 MiB against 18146 MiB**
with one library, and a `-sm layer` split put the model's head on a different card in the two shapes.  I fixed the
order to follow the arch probe (which answers in the runtime's device order) and measured it:
`-sm layer` unchanged, tensor split unchanged, and the **mixed host-expert prefill collapsed** — pp2048 **2487
against 5783**, on a one-library control that reads ~5826 either way.  So the change was reverted before it could be
cut (`git revert` on the campaign branch, then the block re-cut from the reverted tree), and the inconsistency is
recorded in `INVARIANTS.md` with the instruction that a future order change owes that arm first.  `BUILDING.md` now
tells a reader to take `-ts` weights in the order the list prints.

**Second, the campaign's `-sm layer` claim of -1.4 % is wrong: it is -12.1 % decode and -3.5 % prefill.**  Both
cards pinned, interleaved, identical partition (18146.51 / 16916.53 MiB), identical graph (4154 nodes, 3 splits, 4
sched copies), identical compute buffers, and identical kernels on one device at a time (27B tg256 28.25 both builds
on the R9700, 38.47/38.35 on the XTX).  It is not the rebase: the **r463 tree plus the same fixes reads
91.4-92.2** against the same one-library control.  It survives `GGML_SCHED_PIPELINE=0`,
`GGML_CUDA_DISABLE_GRAPHS=1` and `-fa off` (the ratio stays 0.87), and a rocprofv3 kernel trace shows the same
kernel count per device (11037 / 9071) with **zero overlap** between the devices in either build.  A batched
cross-library copy (`cpy_tensor_n` accepting a foreign source, so a split's copies take one sync instead of one
each) was written, measured, and **showed no change** — reverted per rule 13.  What is owed next is a per-kernel
DURATION comparison inside the decode loop; what is NOT owed is another end-to-end arm.  Until then a mixed pair
quotes parity on the tensor split only, and `archive/work/mixed-split-boundary/README.md` §9.15's `-sm layer` row is
corrected by this entry.

## 261210.003 (`TODO` #466 CLOSED) -- the RCCL ring is a 3+-rank arm: on two cards it is behind the copy engine, and one device order of it wedges the box

**Closed with the measurement the row asked for, on the hardware that exists, and a rule change that follows it.**
`TODO` #466 recorded that the host-expert rule always picks the RCCL ring, and that on a 2-card PCIe-x8 pair the ring
is 11-16 % behind the copy engine; what it could not decide without `soar` was whether the rule should become a
function of topology.  This session answered the 2-card half and found something worse than a slow arm: with the
**second physical card as device 0** the ring does not come up at all — the run stops during model load and **wedges
both cards** (`/usr/local/bin/reset-amd-gpus` needed; two of this session's arms ended that way before the cause was
visible, and the lesson is that a 30-second arm wants a 90-second timeout, not a 40-minute one).

| arm (3 runs each way, `-ncmoe 39`, `-lzm off`, heat map pinned, seqpar off) | pp2048 | pp8192 |
|---|---|---|
| ring (the old default) | 4176.04 | 3818.54 |
| copy engine (`GGML_CUDA_ALLREDUCE=ce`) | **4847.26** | **4166.89** |
| delta | -13.8 % | -8.4 % |

**The change (block `0016`).**  The ring is a `>= 3`-rank arm: `ggml_backend_cuda_comm_init_auto` does not initialise
RCCL at all on a two-rank set (the eager `ncclCommInitAll` has side effects the hybrid comment records), the
selection rule requires three ranks, and the census says why when it declines.  Three or more ranks keep the rule
whose measurement produced it (3 x R9700: 809 vs 604, 555 vs 414), and an explicit
`GGML_CUDA_ALLREDUCE=hybrid`/`nccl` still initialises the ring on any rank count — that is an operator's choice, not
this default.  Measured both ways on the same box, pp2048 host experts: one library 4929.20 → **5814.27** (+18.0 %),
the order that could not run at all → **5828.16**, and the mixed pair 5783 / 5838 (parity in both orders).  The
3-rank shape is untouched by construction, so its measurement still stands; what is NOT owed any more is a `soar`
re-run to decide the 2-card half, because the 2-card half is now measured and the rule no longer reaches it.

## 261210.005 (r467) -- the release actions: the tag, the workflows, the fork branch, the issue closed, and the worker's image build

**Tagged `v18-8e821c729-r467`** (delivery commit `102718e4`, annotated tag `a4c42bfe`, both pushed to
`stew675/llama-cpp-rdna-boosts`) on the work of `261210.001`-`261210.004`.  The tag-triggered workflows are
**green**: *Release patch set* published the assets and *Validate delivery set* passed, and the push's own
validation run passed too.  `scripts/validate-set.sh` was re-run on the committed tree immediately before the tag
(applied tree `89909179ff80f01c9509f69c86708e59d9941299`, 18 official + 1 temporary = 19 default blocks, 2
optional).

**The fork branch.**  `scripts/fork-refresh.sh --push --yes` re-cut `rdna-boosts` in `~/llama.cpp` from
`release.json.base` with `apply-all.sh`: strict `git am`, **applied tree == `release.json.tree`** and **applied tip
`a14bc41d8` == `release.json.tip`**, then `--force-with-lease` (lease read `aa43975e4`, i.e. r466) to
`git@github.com:stew675/llama.cpp.git` only.  Freshness checked the honest way, on the ref:
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `a14bc41d8cdad1506fe9514654e7f76a1bfa9d95`.
The branch still looks old in the GitHub UI because the committer date is stamped from the author date and the repo's
default branch is `master`; that is the reproducibility contract, not a stale branch.

**The issue.**  `#453` got a detailed follow-up comment (what was wrong, what shipped, the parity and coherence
results, how to use it: clone the fork branch or `apply-all.sh`, build shape B from one `ARCHES` line, check the
module with `nm -D` and `llvm-objdump --offloading`, read `transport=` at `-lv 4`, and `GGML_CUDA_AR_MODULE=0` as the
older-image workaround) and was **closed as completed**, with the explicit request that anything new go in a fresh
ticket rather than extending a closed one.

**The images are the worker's, and they were started, not finished.**  `radiance`'s watcher noticed the tag at
2026-12-10T01:50 and began `build-containers.sh --push --prune` for it (attempt 1/3); `--verify-only` on this box at
that moment correctly reported **2 missing r467 tags and 4/6 present with the moving tags still carrying the previous
release** (`full-rocm-10.2`, `rocm-10.2` and `latest` all at `sha256:a855a61b`), which is the "a push's exit status
is not proof" rule working as intended.  The verification to run when the worker reports: `scripts/build-containers.sh
--verify-only`, then the module's coverage out of the published image
(`podman run --rm --entrypoint llvm-objdump IMAGE --offloading /app/lib/libggml-multi-ar.so | grep -oE 'gfx[0-9a-z]+' | sort -u`
must equal `ROCM_DOCKER_ARCH`), because a one-architecture module is the defect r463 shipped and the new guard RUN in
`.devops/rdna-rocm.Dockerfile` is what makes the build fail instead of shipping it.

**One docs-only commit followed the tag** (`3df4e0f8`, the `ARCHES` example in `BUILDING.md` corrected to
`gfx1201 gfx1100`), pushed straight to `main` by the maintainer.  It touches no patch artifact and no
`release.json`, so the tagged tree and the delivered set are unchanged; the tag stays on `102718e4`.

## 261210.004 (r467) -- the image guard `CONTAINERS.md` described did not exist, and a `cmake --build build-dl` silently replaces the module

**Two traps, both in the "grade the artifact a user runs" class.**  (a) `CONTAINERS.md` documented an image guard
("`llvm-objdump --offloading` on the final `/app/lib/libggml-multi-ar.so`, failing the build if any architecture of
`ROCM_DOCKER_ARCH` is missing") and a `.so`-copy exclusion of `libggml-multi-ar*`.  **Neither was in
`.devops/rdna-rocm.Dockerfile`** — the copy line excluded only `libggml-hip*`, so the FIRST architecture's full build
directory could still overwrite the eleven-architecture module with its own one-architecture copy, which is exactly
the r463 defect.  Both are now in the Dockerfile (the exclusion, and the guard reading the FINAL file, with the
objdump path resolved from `PATH` then `/opt/rocm/llvm/bin`), and the guard's shell was negative-tested here:
a 2-arch module against a 3-arch `ROCM_DOCKER_ARCH` exits 1 naming `gfx1030`, and a gfx1201-only module exits 1 naming
`gfx1100`.  The image build itself stays off this box (`AGENTS.md`), so the guard's first real run is the worker's.
(b) **`cmake --build build-dl` rebuilds `build-dl`'s own module target for its single architecture and writes it
straight over `build-dl/bin/libggml-multi-ar.so`**, i.e. over the installed two-arch module.  This session measured a
whole parity run against `transport=mixedce` before noticing (`--list-devices` and the `transport=` line are the
tells).  The rule is the campaign's own (§9.5) and it now has a second reason to be followed: **after ANY rebuild of
the shape-B view, re-run `archive/work/mixed-split-boundary/build-shapeB.sh --install`**, and read the module's arch
list before quoting a mixed number.


## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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

**Follow-up the same day (261128.002, docs/CI).**  The release note's block range was hardcoded `0000-0015` in
`.github/workflows/release.yml` and had been wrong since r356 (blocks `0016`/`0017` shipped while every release note
said otherwise); it is DERIVED from `n_blocks` now, and this tag's published body was corrected by hand to
`0000-0017`.  Found while reading the r375 release page.

**And one wording nit in r375's own code comment, for the next cut** (not worth a revision on its own):
`ggml-backend.cpp`'s measured-rule note says "a ratio near 1 on RDMA-class links and on the x8 box, against ~9 on
the reporter's PCIe 3.0 x16 box".  "RDMA-class" is the wrong term for a PCIe link and the ~9 is INFERRED from his
gather being 38 % faster, not measured; the honest form is "a ratio near 1 on our PCIe5 links ... against a value
well above 2 (his gather wins by 38 %, so the fill must move several times what it reads)".  `INVARIANTS.md` and
`ENVIRONMENT.md` already say it that way.
