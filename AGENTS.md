# AGENTS.md — working in this repo

This guide is for humans AND LLM coding agents. Read it before changing anything in
`~/llama-cpp-rdna-boosts/` (or acting on its behalf). It is the **policy layer**: what is mandatory, what is
in and out of scope, how a change is verified and how a release is cut. It is deliberately short and it
carries **no findings and no numbers of record** — the engineering facts, invariants and "do not do that
again" rules live in [`INVARIANTS.md`](INVARIANTS.md), the purity rules in `GREEDY-PURITY.md`, the dated
record in `WORKLOG.md` (today, newest first) and `archive/worklog/` (every earlier day, one file per day), and
in `archive/`.  The pre-2026-10-04 AGENTS.md is preserved verbatim in `archive/docs/AGENTS-HISTORY.md`.

**Current state:** `release.json` is the single source of truth (fork point, canonical tip/tree, block
count, per-artifact sha256); the top of `WORKLOG.md` is the newest dated record, and the index at its end maps
every earlier day to `archive/worklog/WORKLOG-YYYYMMDD.md`.  Do not restate release history here.

## What this repo is

A **delivery repo**. It packages the RDNA/ROCm work of the [`stew675/llama.cpp`](https://github.com/stew675/llama.cpp)
fork (`rdna-boosts` branch) as a **21-patch default set** (20 official blocks `0000`-`0019` + the temporary
`0300`) that applies to a clean
llama.cpp checkout at the fork point named in `release.json`. This repo is NOT the fork: the fork
lives at `~/llama.cpp`; its `rdna-boosts` branch is re-cut from `patches/` on every release and
force-pushed to the personal fork so it never goes stale (see the Pushing policy). `patches/` is the
deliverable; `scripts/` is the apply/regenerate/validate flow; `README.md`
is the consumer overview; `MANIFESTS.md` is the apply order + verification contract, `BASELINE.md` the
provenance + drift policy (both are contracts now — their dated history is in `archive/docs/`);
`GREEDY-PURITY.md` is
the purity rulebook.

### Block numbering (the ranges are policy; since r383 a block is a LAYER)

* `0000`-`0099` — **official supported** blocks, contiguous from `0000`.  `N` in `v<N>-...` is the count of
  THESE blocks; the prefix is derived by `scripts/make-release.sh`, never hand-written.  Currently `0000`-`0019`
  (20 blocks, prefix `v20-`).  **A block IS a layer** (the maintainer's decision 2026-11-29,
  `archive/work/patch-restructure/LAYER-MAP.md` §7): its label names the highest-level feature it carries, its content is
  that layer plus the foundational infrastructure that feature needs, and **one TU may receive hunks from several
  blocks** — so a block's commit is a set of added *lines*, not a set of files.  The per-feature content of each
  layer, its knobs and its gates are `patches/README.md`'s layer sections; the closure property (no block uses a
  later block's symbol) is `scripts/check-block-closure.py`, and it is **ratcheted**: a re-cut may never grow the count,
  and lowering `RATCHET_VIOLATIONS` in the checker is part of the commit that removes an edge.  Block `0009` is
  the TQ1_0/TQ2_0 (ternary) path (contributor PR #358) and is whole-cloth that contributor's, so its commit
  carries their authorship.
* `0300`-`0399` — **temporary** blocks.  They ARE in the default apply (after every `00xx`), and they are
  **not** counted in `v<N>`.  Currently `0300` only (`-sm relaxed-tensor`, `TODO` #104).  `0301` (the Qwen4 model family,
  upstream PR #33626) retired at the r444 re-base, whose base carries the commit itself (`TODO` #426,
  `DECISIONS.md` D201 in `archive/work/upstream-rebase-261206/`) — the temporary range is not a home for a
  feature upstream has.
* **The two-arm server is WITHDRAWN from the delivery as of r352** (it was the official block 17 from r346 to
  r351; today's block 17 is the TQ block above — always say which one you mean, and prefer "the two-arm server").
  It lives, FROZEN, in `archive/work/prefill-decode-arms/artifact-r382/` (**never applied** — nothing under `wip/` or
  `archive/work/` is a source, and its r382 cut does not apply to the r383 layer tree: six files conflict, the six
  the restructure moved code out of; `wip/prefill-decode-arms-v2/` is the replacement the 2026-11-24 decision names
  and the campaign's only live entry, so the follow-up is a re-port, not a re-cut).  It is not
  in `patches/`, not counted in `v<N>`, and its gates (`gate-arms-spec.sh`, `gate-draft-ctx.sh`,
  `gate-arms-soak.sh`, `MANIFESTS.md` gate 17/39) are not release gates.  Re-admitting it is the
  maintainer's decision (the usual "ALWAYS ask before creating a block" rule) and it needs a validated window
  first.
  **The artifact is FROZEN as a code reproduction (2026-11-23), and its repair is the standalone project
  `wip/prefill-decode-arms-v2/`** — read that campaign, not the archived follow-ups or the artifact's design
  section: v2 is a clean-slate redesign that deletes this memory model, and its `README.md` §0 says which
  material may be read (it forbids the rest by policy, not by taste).  **The maintainer's decision
  (2026-11-24): v2 REPLACES that artifact in its entirety and becomes block 17 as ONE self-contained
  patch-block on promotion** — a modification to the lower-numbered blocks, cut against the release tree, not a
  rewrite of them.  Promotion is still a block decision and is still asked first.
* `0100`-`0199` — **optional** blocks under `optional/<name>/<NNNN>-<name>.patch`.  They are never in the
  default apply, the default tree, `rdna-boosts-all.patch`, the fork branch or the default release gates;
  `scripts/apply-all.sh --include-optional[-all]` applies them on the verified default tree in **numeric**
  order.  **No optional artifacts live here at r535**: `0100` (two-lane prefill) was promoted to official
  block `0019` (activated by `--two-lane-prefill` / `-tlp`, default off) and archived at
  `archive/work/two-lane-prefill/`; the mixed K/V cache types were optional block `0101` until r513 folded
  their CODE into block `0004` with the pair list unchanged.

A default apply is therefore `00xx` then `03xx` (`release.json.n_default` patches), and
`validate-set.sh` / `make-release.sh` enforce the split.  Moving a block between ranges, adding one, or
renumbering is a maintainer decision (`ALWAYS ask before creating a new delivery patch block`, below).

## Before you change anything (the rules that damage if missed)

These are the ones that bite immediately; the reasoning, the numbers and the rest of the engineering
invariants are in [`INVARIANTS.md`](INVARIANTS.md). Read the entries that name the file you are about to
touch.

1. **Apply with `scripts/apply-all.sh`** (strict `git am`). Never `git apply` the concatenated series — it
   silently drops hunks.
2. **`llama-cli` needs `--single-turn`** (plus `--no-display-prompt` for scripted output), anything that can
   block goes inside `timeout`, and **`-lv` is picked by the arm, never by habit**: a **text/hash** arm takes
   **no `-lv` at all** (the same stream carries the generated text), a **census/mechanism** arm takes
   **`-lv 4`**.  `-lv 3` is the trap — it pollutes the text *and* still hides the ggml censuses.  Table under
   *Verify* below.
3. **Pin `HIP_VISIBLE_DEVICES` on every multi-device arm** — it makes device *selection* explicit and
   reproducible.  (Since r401 the iGPU is no longer a load hazard: the per-arch device-table filter drops it with
   a warning, so an unpinned arm runs on the cards it can serve — `INVARIANTS.md` r401.)
4. **Throughput is not a correctness signal.** Verify with same-seed greedy text, then the gate the change
   actually needs (`MANIFESTS.md` → Release gates). A uniform prefill shift is invisible to text.
5. **A fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0`** on that run only; a per-start difference is
   the library, not the change (`INVARIANTS.md`, §44).  The same rule applies to the **expert-cache state** on a
   MoE arm: pin the residency prior (`MOE_EXPERT_HEATMAP=load`), because residency selects the MoE kernel set and
   the sets are not bit-identical (`GREEDY-PURITY.md` §89).
6. **Greedy text is a per-device-count reference** on a tensor split: judge a build change *within* one device
   count, or use `-sm layer`.
7. **Never run benchmarks in parallel**, and size `-t` (leave the GPU IRQ cores free).  **A timing arm also
   needs an IDLE box**: a desktop session is enough to move a multi-slot server arm by ~12-15 %, which is beyond
   the +-7 % its criterion was calibrated for (`gate-spec-width-band` read x1.101 on a quiet box and x1.096 / x1.022
   with a browser open, every mechanism check green in all three -- r450).
8. **A re-base is a decode *and* prefill change**: measure before tagging, not only verify.
9. **Every new environment variable goes in `ENVIRONMENT.md`** (an opt-in, a tuning value or an option) **or
   `DIAGNOSTIC.md`** (a kill-switch, an A/B or bisect arm, a test hook or a diagnostic), with its default and
   class; a beneficial gated feature is **on** by default.  The two files share section numbers, so a new
   section is added to both (with a one-line pointer where one file carries nothing).
10. **Do not regress a documented invariant**: if the code and an `INVARIANTS.md` entry disagree, fix the
    entry in the same change — and if the invariant itself must change, say so before shipping.
11. **Record the work**: a dated entry at the top of `WORKLOG.md` (newest first) for anything
    delivery-affecting — and at the first entry of a new day, move the previous day's block to
    `archive/worklog/WORKLOG-<YYYYMMDD>.md` and add its row to the index — plus the per-block note in
    `patches/README.md` when a block's contents change.
12. **Report findings before you commit, not after** (see the next section).
13. **Never drop or re-express delivery code without a measured A/B of that code.**  This applies to every
    re-base, refactor, "upstream's version is newer" port and every cleanup, and it is the rule that broke
    at R05 of the r383 re-base: a two-instantiation loader was replaced by a single correct-but-different one,
    and the replacement gave up up to **8x** on attention-heavy prefill shapes while every end-to-end number
    and every gate stayed green (`INVARIANTS.md` r383).  Measure with an **op-level** instrument
    (`test-backend-ops perf`, a kernel census, a VGPR/LDS read) on the shapes the code serves — an
    end-to-end `llama-bench` A/B is blind to a kernel that is a small fraction of the step, and a green gate
    ladder is not evidence.  "Upstream's version is cleaner", "the old code is a copy" and "it is
    unreachable" are all claims that need the measurement or the reachability proof (see the `f8_e4m3`
    instance drop at R05: unreachable *because* `ggml_cuda_fattn_tile_type` maps it to the F16 instance).
    When the measurement cannot be run here (another arch), the item is owed and tracked, never assumed.
14. **ALWAYS ask before creating a new delivery patch block.**  A new block, a block renumbering, or a
    change that moves a feature across block boundaries is the maintainer's decision — never a gate
    outcome.  A green gate ladder, a validated win, a passing PR or an optional artifact ready to
    promote are **not** approval.  Stop and ask before cutting, adding or renumbering a block, and before
    any release commit/tag/push that depends on that structure.  See the promotion rules below.
15. **Credit the person whose work you are shipping** (`CONTRIBUTORS.md`): an external contribution is
    co-owned, and the credit goes into the PATCH, not only into a document — the section below is
    mandatory and `scripts/check-credit.sh` enforces its mechanical half.
16. **Creating, renumbering or closing a `TODO.md` item requires the maintainer's confirmation first**
    (see the section below).  TODO items are allowed — this is a permission gate, not a ban — but the file is
    the maintainer's forward-looking list and every item is release churn.  Confirm with the maintainer before
    filing one; a finding is otherwise **fixed in the change in flight**, or **recorded where it belongs**
    (`INVARIANTS.md` for the fact, `WORKLOG.md` for the day, a gate's own header for an instrument gap) and
    **reported**.  In particular, do not file a TODO for a small finding that is only a few minutes of work:
    the oversight exists to prevent trivial items creating release churn.

## TODO items need approval — ask the maintainer first (MANDATORY)

**TODO items are allowed, but an agent must confirm with the maintainer before adding, renumbering or closing
one.**  This is a seek-permission rule, not a flat denial: the file is the maintainer's forward-looking list,
what lands in it is their call, and the confirmation step exists as oversight against excessive release churn
— especially a TODO created for a finding that would take only a few minutes to fix.

* **If a finding can be fixed in the change you are already making, fix it** — same change, same gates, no new
  item.  That is the default, and "it is pre-existing", "it is out of scope" and "it deserves its own campaign"
  are not reasons to write an item: they are reasons to **say so and ask**.
* **If it cannot reasonably be done now** (needs hardware this box does not have, a decision only the maintainer
  can make, a change the current release must not carry), **ask first** — one question, with the finding, the
  evidence and what a fix would touch.  The maintainer answers "fix it now", "file it" or "drop it", and only
  the first two of those produce a record.
* **A finding is never closed by being filed.**  If you are told to fix it, the fix and its gates are the record.
  If you are told to drop it, nothing is written — the `WORKLOG.md` entry for the day is where the observation
  lives.
* **An item you created without approval is removed when it is found**, and the entry that cited it is corrected
  in the same change (a `WORKLOG.md` amendment line, and the `TODO` reference dropped from `INVARIANTS.md`, a
  benchmark record or a campaign's `PROMOTION.md`).

## Report findings before shipping (MANDATORY)

Surface review findings, open questions and small nits to the maintainer **before** any
delivery-affecting commit and **before** any release or tag, and wait for a decision. Do not bury them
in a commit message, a post-push summary or a GitHub reply. If something turns up mid-flight, stop and
ask instead of finishing the release and mentioning it afterwards. The maintainer decides whether a
finding is fixed now, deferred or dropped, and the decision is recorded (a `TODO.md` item, a block
amendment, or a note in the relevant record).

**A new delivery patch block is never created without the maintainer's explicit approval.**  ALWAYS ask
before adding a block to `patches/`, renumbering blocks, folding a feature into a different block in a
way that changes the block structure, or promoting an optional/beta artifact into the delivery.  The
maintainer owns the block structure; "the gates are green" is not permission.  If the block decision is
still open, stop before the release cut, the commit and the tag.
## Credit for external contributions (MANDATORY)

This is a **patch set**: a contributor's diff is adapted to fit the block structure, so the commit that ships is
usually written and committed by the maintainer.  That must not leave the maintainer's name alone on work that is
not theirs alone — several submitters and reporters have asked for the credit, and they are right to.

**A patch derived from a PR, or from a fix suggested inside an issue report, is CO-OWNED by the person who supplied
it.**  **Since r383 the credit lives in `CONTRIBUTORS.md` only** (the maintainer's decision, 2026-11-29): a block is
a LAYER, so a layer block's lines are several people's work at once and a per-block trailer set would be noise on
most blocks.  A register row's form is therefore `register` (recorded, no trailer claimed) — and `author` where a
block IS whole-cloth one person's work (block `0009`, the TQ path of PR #358), because a `From:` line costs no
message noise and keeps `git log --format=%an` and GitHub's attribution honest.  `scripts/check-credit.sh` accepts
both and still fails a claimed form that is not in the named patch.  (Before r383 the mechanism was three vehicles,
below, and a future re-adoption of trailers needs no new tooling: `make-patches.sh` exports a block's message
verbatim.)

1. **In the patch itself** — this is the one that matters, because it travels.  Add to the block commit's message
   (`git commit --amend`, so it lands in `patches/NNNN-*.patch` via `make-patches.sh`):
   * `Co-authored-by: Name <email>` when their **code** is in the tree — GitHub then renders the commit with both
     authors and `git shortlog -sne` counts both, in every `git am`-ed consumer clone;
   * `Reported-by:` / `Suggested-by:` when what they supplied was the diagnosis or a proposed fix rather than
     code;
   * for a contribution that IS whole-cloth a block, make them the block's **author** (`--author=`) instead, as
     block `0017` does — `apply-all.sh` pins the committer to the series and stamps the committer date from the
     author date, so the author is the identity that shows everywhere and the tip stays reproducible.
   Use the identity from their own commits when it is known.  **Never strip an existing trailer, and never rewrite
   someone's authorship at a re-cut.**
2. **In `CONTRIBUTORS.md`** — one row per contribution: who, what, `landed in`, the PR/issue, and the credit form
   the patch carries *today* (`author` / `co-author` / `none` = debt).  The file also lists the report-only
   contributions and the PRs whose author the record does not name.
3. **In the block's `patches/README.md` note** — named with their PR/issue, because that is what a consumer reads.

**Debt.**  A row whose `credit` is `none` predates this policy; it is cleared by a **message-only re-cut** of that
block (`git commit --amend` on the trailer: the tree does not move; the patch's sha256 and `release.json`'s `.tip`
do).  The debt is cleared at the next re-cut that touches the block, in one pass, not drifted for ever (`TODO`
#392).

**The check.**  `scripts/check-credit.sh` (run by `scripts/validate-set.sh`) fails when a handle named in
`patches/README.md` has no `CONTRIBUTORS.md` row, when a row's claimed credit form is not really in the named
patch, or when a row names a block, an artifact or a delivery file (`.devops/`, `scripts/`, `.github/`) that does
not exist -- a delivery-level change is not in any patch, so its row is `register`-only.  It cannot judge *whether*
a contribution is owed credit — that is the review's job and the maintainer's call.

## Pushing policy (MANDATORY — read before any `git push`)

**Never push to upstream llama.cpp.** The only permitted push targets are this repo (the delivery,
`github.com:stew675/llama-cpp-rdna-boosts`) and the maintainer's personal fork
(`git@github.com:stew675/llama.cpp.git`). A bare `git push` in `~/llama.cpp` targets upstream
`ggml-org/llama.cpp` — never acceptable; repeated attempts can get the account banned.

- All deliverable changes live in THIS repo (`llama-cpp-rdna-boosts`) as the `patches/` set. That is
  the primary thing that gets pushed.
- **Every release MUST refresh the fork's `rdna-boosts` branch.**  Consumers clone the personal fork
  and check out `rdna-boosts` instead of applying the patch set, so a stale branch is what produced
  the 2026-10 Reddit "rdna-boosts is slow" incident (the branch was a month behind).  On every
  release (and whenever the block set changes) run **`scripts/fork-refresh.sh`** (add `--build
  --gates` for the full policy, and `--push` to publish once it has confirmed the tree):
  1. In a clean `~/llama.cpp`, check out upstream `master` at the **baseline point** — the `.base`
     commit in `release.json`, never the tip of `master`.
  2. Delete the existing `rdna-boosts` branch and re-create it with `scripts/apply-all.sh` (strict
     `git am`; the applied tree must equal `release.json`'s `.tree`).
  3. Build it and run the coherence + MTP gates and `scripts/gate-prefill-logits.sh`; `scripts/validate-set.sh` must be green.
  4. `git push --force-with-lease origin rdna-boosts` — the **personal fork only**, never upstream;
     never a bare `--force`.
- **`.tip` means the fork branch tip, and it is the only SHA to record — and since r478 it is DERIVED, not typed.**  `release.json.tip` names
  the commit the personal fork's `rdna-boosts` branch carries.  `scripts/apply-all.sh` prints it
  (`Applied tip: <sha>`), `scripts/fork-refresh.sh` re-checks it against `.tip`, and since the
  deterministic re-cut (tooling change after r150: `apply-all.sh` pins the committer identity to the
  patch series' author and stamps each commit's committer date from its own author date) any checkout
  of `.base` on any machine produces **the same commit ids**, so the value is reproducible.  Since r478
  `scripts/make-release.sh` **derives** it (and `.tree`): it adds a temporary worktree at `.base` in the
  fork checkout and runs the same `apply-all.sh`, so the field is written from an apply, never from a
  `git rev-parse HEAD`.  A hand-passed `--tip`/`--tree` that disagrees with the derivation is an ERROR;
  `--no-derive` (CI, or no checkout) is the only way to type one, and it says so.  Four
  traps, all of which have bitten before:
  (a) the *working chain* tip in `~/llama.cpp` (the commits a release is developed on) is a
  **different commit with the same tree** — never record it (this is what the derivation above removes: it
  bit at r476 and r477 after the rule was already written down); (b) a re-cut made before that tooling
  change (r150 and earlier) was stamped with the re-cut's wall-clock time, so its recorded tip is the
  commit the branch carries but the current `apply-all.sh` cannot reproduce that id (its tree still
  matches, which is the contract); (c) `scripts/validate-set.sh` cannot check the tip — it
  materialises `.base` from the commit tarball into a fresh repository, so its applied commit ids
  differ by construction (it checks the **tree**; `fork-refresh.sh` checks the tip against a real
  checkout); (d) **the fork branch always LOOKS stale in the GitHub UI, and that is not a defect** — the
  committer date is stamped from the author date, so the newest commit is whichever `03xx` block has the
  latest author date (`block 0300`, authored 2026-12-03) no matter when the release is cut, while the fork's
  *default* branch is `master`, so the
  repo landing page shows the last time `master` moved instead.  Freshness has exactly two honest
  checks: `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` (must equal `.tip`) and
  the branch page's "updated <time>", which is the ref push.  Do not "fix" it by dating the commits or
  by pushing `master` — the dated commits ARE the reproducibility contract.  If in doubt: **compare trees, never SHAs**; a matching tree plus a `rdna-boosts` branch
  whose tip is `.tip` is the whole contract.
- **Every release MUST also publish the ROCm container images — and verify they RESOLVE.**  They are
  built and pushed **off-host** by the worker watcher (`scripts/container-watch.sh` on `radiance`), which
  polls for the new release tag and runs that tag's `scripts/build-containers.sh --push --prune` (the ROCm
  line set comes from the tag, never from the worker's copy of the watcher); see `CONTAINERS.md` →
  "Offload the image build to a worker".  A push's exit status is **not** proof: after the worker reports
  the tag pushed, run `scripts/build-containers.sh --verify-only` (a missing tag, or a moving tag that
  still carries the previous release, exits 1 — GitHub issue #364, where r354-r358 published nothing and
  only the worker's own log knew).  **Do not run the full container image build
  (all targets, both ROCm lines) on the primary box during a release**: it pins all cores for tens of
  minutes and contaminates any benchmark running beside it.  Nothing here changes the normal local
  **source** build for testing and development (`~/bin/build-llama-rocm`, Common tasks → "Build the
  fork"), which stays on the primary box.  The local `scripts/build-containers.sh` is for a smoke test or
  a manual worker-less container build only.  The Actions *gating* workflow no longer builds them (the tag-push matrix took ~5 h and its failure mode was a cold
  retry).  The fork-branch refresh and the worker image push are both part of tagging a release.
- The `~/llama.cpp` checkout exists to host the block commits and to apply/test the diff set locally.
  Apart from the release-time branch refresh above it is disposable: delete the pre-patched branch and
  re-apply rather than editing history in place.
- Confirm the exact branch name and remote before any push: the branch is always `rdna-boosts`, the
  permitted target is always `git@github.com:stew675/llama.cpp.git` (the personal fork).
- Repeated attempts to push directly to llama.cpp can result in an account ban. When in doubt: don't
  push, ask.
## Scope policy — RDNA first, other backends uninjured

This repo is **RDNA/ROCm-specific**: validation, tuning and claims cover the AMD devices the
maintainer runs (gfx1201 = RDNA4, plus validated gfx1151/RDNA3_5 and gfx1100/RDNA3_0). The patch set
is generic llama.cpp, so it must not *break* other backends (NVIDIA/CUDA, MUSA, SYCL, Vulkan, CPU):
keep the shared CMake lists, dispatch tables and predicates mutually consistent even where a change
is unreachable on AMD. **Behaviour and performance on non-AMD backends are explicitly out of scope** —
no tuning, no validation, no waiting on hardware there.

- An AMD-only fix may land without its non-AMD counterpart as long as the non-AMD paths stay
  consistent (no aborts, no uninstantiated pairs) and the difference is documented (see the F1 chooser
  example in `upstream/fa-decode-verify-kernel-family/`).
- New KV-cache types / instances / predicates **are** kept cross-backend consistent — an inconsistent
  set is a crash on whichever backend reaches it (`GREEDY-PURITY.md` §20). That is correctness, not
  scope creep.
- "Not validated on NVIDIA" is an acceptable, documented state — never a blocker for an RDNA win.
- **A hybrid `-DGGML_HIP=ON -DGGML_CUDA=ON` build is compile-reachable but UNVALIDATED.**  Both backend
  targets glob the same `ggml/src/ggml-cuda/`, and `GGML_USE_HIP` is set per backend target, so `nvcc`
  compiles the delivery's backend and takes the non-HIP branch of every guard.  The delivery therefore owes
  two things and no more: a clang-only construct lives behind a macro or a `GGML_USE_HIP` guard rather than
  bare in shared source (the `GGML_CUDA_NT_LOAD`/`_STORE` pair in `common.cuh` is the pattern; `INVARIANTS.md`
  261208.015), and a compile-time assert never decides an arch question in a host pass.  Nothing here has an
  `nvcc` or an NVIDIA device, so the rest of that work is **not tracked**: this repo is RDNA/AMD-focused and will
  not carry a forward-looking item it can never validate (`TODO` #460 retired, 2026-12-11).  A hybrid-build PR from
  someone with the compiler is still welcome and is reviewed as a build plus `scripts/validate-set.sh` plus the AMD
  gates -- it just never gates a release here.
## Default-on policy — beneficial features are ON; env vars only disable

A feature that improves performance (or correctness) and has passed the relevant QA gates is
**enabled by default**. An environment variable for such a feature exists **only to disable it** — for
A/B testing, bisection or debugging — never to enable it.

**Why:** the maintainer's validation boxes (Strix Halo / gfx1151 in particular) are much slower than
gfx1201, so a gate that silently runs without a beneficial opt-in wastes wall-clock time and reports
slow numbers as if they were the product (the `mmb`/HC16 campaign measured ~835 t/s for a session
when the full set is ~1136 t/s, +36 %).

- When a gate passes, flip the default **in the same change** and turn the old opt-in into an opt-out
  (`FEATURE=0`). Keep reading the env var; just invert the default.
- A feature that is beneficial but not fully gated is a reason to **gate it**, not to leave it off.
  Default-on with the risk documented, then run the gate.
- A kill-switch for a *correctness* risk (a bisect knob, a known-bad-state workaround) may stay
  default-off — the distinction is "on because it helps" vs "off because it is known-risky".
- Before any benchmark, use the full feature set. If you write `FOO=1 <bench>`, ask why the default is
  not already `1`.

### Default-on numeric policy (MANDATORY)

Every default-on mechanism whose arithmetic moves prefill logits is classified and recorded in
`scripts/numeric-defaults.tsv` (checked by `scripts/check-numeric-policy.py`, `validate-set.sh` check 14):
the exact command, gate mode, base PPL, control PPL, mean KLD, same-top-p, hard-vs-reported and any
exception decision live in that register row, never only in a prose summary.

- **exact** — reproduces its chain bit for bit (0.000000 mean KLD / 100.000 % same-top-p, or the recorded
  base-artifact floor): may be default ON with a kill-switch and the gate evidence.
- **family-switch** — same real-number arithmetic, different reduction/kernel family: default ON only with the
  `GREEDY-PURITY.md` §46 record (a confident point, a same-kernel ubatch control, numeric base and control PPL,
  no PPL/top-p regression) in the register row.
- **numeric exception** — a mechanism with its own arithmetic: it may NOT be default ON while its recorded
  reaching point exceeds 0.005 mean KLD or falls below 98.0 % same-top-p, regardless of `--allow-control-pass`;
  only an explicit maintainer exception named in the row's decision record can override that.
- **opt-in** — any lossy/approximate arm over the limits, or one lossy by construction, ships default OFF behind
  its opt-in switch with a cost-record gate (`GGML_CUDA_MMB_FP8`/`_I8` are the template).

A BF16/WMMA rounding path is an approximate numeric arm on every architecture unless it is bit-identical: it is
never default ON on one arch while opt-in on another without a recorded exception.  The r568 pinned-mode BF16
dense default and the r557–r559 exact gfx11 dense/routed paths are bit-identical (`exact`), not exceptions; the
r604 RDNA3/3.5 `hc_gate_mix` default is the exact `IQ4_NL`/`Q8_0` INT8-WMMA path while the BF16 weight class
stays opt-in `LLAMA_HC_GATEMIX=2` on every arch.  An upstream-relative KLD table (e.g. discussion #600) is not a
release gate: the gate is the recorded-base point.

## WIP and promotion rules (MANDATORY)

Everything under `wip/` and `archive/work/` (including loose patches/diffs and experiment trees) is
**experimental work, NOT part of the delivery**. Never apply a `wip/`/`archive/work/` item to the fork
or any llama.cpp checkout, and never fold its content into `patches/`, **unless the user explicitly
asks for that specific item**. WIP stays env-gated OFF and excluded from `patches/`; the sanctioned way
out is promotion: collect *validated* wins, give each an env kill-switch, re-validate the
**combination** (individual validations do not carry over), then cut a new block with the maintainer's
go-ahead — **a new block is ALWAYS asked first and is never a gate outcome** (see "Report findings before
shipping"). Anything also applicable to unadulterated upstream gets a copy under `upstream/`.

**`beta/` is the external-validation holding area, not a third kind of source.**  `scripts/apply-all.sh
--include-beta` is the sanctioned way to *test* one (it applies `beta/*/*.patch` after the release blocks and
reports the resulting tree); nothing in `beta/` is ever picked up without that flag.  A candidate that
cannot sit in `wip/` because it edits a file a block owns, but is not yet validated on the reporter's
platform, goes to `beta/<name>/` (a `README.md`, a `BETA-TESTING.md` and a patch cut against the
current `release.json` tree; nothing in it is applied by `apply-all.sh`).  A candidate may carry **more than one
patch file** in its directory when it also carries a fix that belongs to a LOWER layer: `apply-all.sh
--include-beta` applies `beta/*/*.patch` in filename order, one commit each, so the candidate's own patch is
`prefill-decode-arms.patch` and a delivery-level fix it merely carries until promotion sorts after it — the
candidate's `README.md` must say which file is which and that the delivery-level one is dropped at promotion.  On confirmation or
refutation it moves to `archive/work/<name>/` and is recorded in `WORKLOG.md` — same no-stub rule as
`wip/`.

**`optional/` is for a finished feature that has no validated win here — it is not a fourth source
either.**  A contribution that is genuinely useful on hardware this repo does not validate (a
heterogeneous multi-GPU pair, say), or that is unreachable in the splits the delivery validates (a
backend-count gate is inert under `-sm tensor`, which is ONE backend — see `INVARIANTS.md`), earns an
`optional/<name>/` artifact instead of a block: `<name>.patch` cut against the **current `release.json`
tree**, a `README.md` that records its sha256, the tree it produces, the layouts it reaches and the
layouts it cannot, and what it measured.  `scripts/apply-all.sh --include-optional` is the sanctioned way
to apply one — it asks `[y/N]` per artifact (`--include-optional-all` for a headless apply) (strict `git am` on the verified release tree, one commit, tree reported; nothing here is
picked up without that flag).  An optional artifact **is rebased onto every new release** and is never
cut against a working branch or a part-applied set; it is promoted into `patches/` (with the full gate
ladder) only once it has a validated win on one of the delivery's own configurations, and archived to
`archive/work/` if it turns out wrong.  It is reviewed for build, default-path neutrality and
cross-backend consistency, but it is **not** covered by the delivery's gates and a consumer who applies
one is off the supported configuration — its `README.md` must say so.

**A finished campaign leaves `wip/` — it does not become a stub.**  The moment a campaign is promoted
(folded into `patches/`), closed, or refuted, its record moves to `archive/work/<campaign>/` and the
result is recorded in `WORKLOG.md`, then the `wip/` entry is **deleted** and `wip/CAMPAIGNS.md` is
updated.  Do **not** leave a "MOVED — see archive" placeholder behind: a redirect stub makes `wip/` claim
work is in flight when it is not, which is exactly the state this rule exists to prevent.  Dated records
(`WORKLOG.md`, `MANIFESTS.md`, `BASELINE.md`, `archive/`) keep the path that was correct when they were
written; when a campaign moves, fix those paths to the new `archive/work/` location rather than keeping a
stub alive to serve them, and treat a `wip/` path in an old record as a historical location.

## Layout

Docs each have one job: **this file** is policy; [`INVARIANTS.md`](INVARIANTS.md) is the engineering facts;
[`GREEDY-PURITY.md`](GREEDY-PURITY.md) is the purity rulebook; [`MANIFESTS.md`](MANIFESTS.md) is the apply
order + verification contract; [`BASELINE.md`](BASELINE.md) is provenance + the drift policy;
[`ENVIRONMENT.md`](ENVIRONMENT.md) catalogues the end-user variables and [`DIAGNOSTIC.md`](DIAGNOSTIC.md) the
kill-switches/A-B arms/diagnostics; [`WORKLOG.md`](WORKLOG.md) is the dated record — today's entries, plus the
index of earlier days, which live in [`archive/worklog/`](archive/worklog/);
[`release.json`](release.json) is the single source of truth for the release.

| path | what |
|------|------|
| `README.md` | consumer overview + workflow (start here) |
| `BUILDING.md` | **the two build shapes** (one library for one architecture; one library per architecture, with the collective module) — the cmake lines, the naming rule, and what a mixed run needs |
| `ENVIRONMENT.md` | **every end-user variable** the delivery adds or repoints — the opt-ins, the tuning values, the options and the one numerics selector, with their defaults. The switches that only turn a default-on feature *off*, the A/B and bisect arms, the test hooks and the diagnostics are in `DIAGNOSTIC.md` (same section numbers). Read whichever applies before adding a variable or changing a default |
| `DIAGNOSTIC.md` | **the kill-switches, A/B arms, test hooks and diagnostics** — everything that exists to disable a default-on behaviour, prove an arm ran, bisect a regression or reproduce a fault, with its default and what turning it off restores. Never needed to run the delivery; nothing here is a supported configuration |
| `WORKLOG.md` | **the dated delivery record**: today's entries (newest first) followed by a one-row-per-day index (date, entry count, entry-id range, link) of every earlier day.  A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — in this file if it is today's, otherwise via the index |
| `archive/worklog/` | **the earlier days of the dated record** — one `WORKLOG-YYYYMMDD.md` per completed day of work, newest entry first. Part of the LIVE record, not a retired one: a day rolls over here when its successor's first entry is written |
| `INVARIANTS.md` | **the engineering facts** (the `do not re-derive` list: measured facts, invariants and "do not do that again" rules, each tagged with the `rNN` that established it). Correct an entry in place when it changes; the narrative is in `WORKLOG.md`. Extracted from this file in 2026-11 |
| `VRAM-AUDIT.md` | **closed VRAM-headroom audit summary**: who allocates the VRAM the slab headroom keeps free, the F1-F7 findings and their disposition, with links to the archived campaign at `archive/work/vram-headroom-audit/` |
| `release.json` | **delivery single source of truth** (fork point, canonical tip/tree, block counts, per-artifact sha256) — read by `apply-all.sh`, `validate-set.sh` and CI; regenerate with `scripts/make-release.sh`, never hand-edit hashes.  `n_blocks` is the **official** count (it names `v<N>`), `n_temporary` the default-applied `03xx` blocks, `n_default` the **apply** count (`n_blocks + n_temporary`), `n_optional` (+ the `optional` map and `optional_tree`) the opt-in `01xx` artifacts |
| `MANIFESTS.md` | apply order + the verification contract (release gates, per-block verification, failure handling). Its dated validation history is in `archive/docs/validation-history.md` |
| `BASELINE.md` | fork point, what the patches are, how they are cut, drift policy. Its dated baseline/re-base records are in `archive/docs/baseline-history.md` |
| `CONTRIBUTORS.md` | **the credit register**: who owns what in this delivery -- one row per external contribution (PR or issue report), the block/artifact it landed in, and the credit form the shipped patch actually carries (`author` / `co-author` / `reported` / `suggested` / `none` = debt).  Read it before cutting a block that builds on someone else's diff, and add a row in the same change.  Policy: `AGENTS.md` → *Credit for external contributions*; check: `scripts/check-credit.sh` |
| `TODO.md` | **forward-looking only**: open items, items waiting on someone else, accepted limitations, parked ideas. A closed item is one `WORKLOG.md` entry — never a TODO entry. `#NN` numbers are permanent handles and are never reused |
| `GREEDY-PURITY.md` | the purity rulebook: 11 invariants + one entry per finding (claim / rule / numbers / record), `§`-numbered and stable. Dated narratives are in `WORKLOG.md` and the `benchmarks/` record each entry names; the pre-r100 ones are also in `archive/docs/GREEDY-PURITY-FINDINGS.md` (`§§1-42`) |
| `patches/` | **the default delivery set**: the 20 official LAYER blocks `0000`-`0019` then the temporary `0300` (`optional/` is empty at r535).  A block is a layer since r383 — the label names the feature it carries at its highest level, the content is that layer plus the foundational infrastructure it needs, and one TU may receive hunks from several blocks (see *Block numbering*).  `README.md` is the per-block reference: the **layer** sections are the current state, and the long-form per-feature notes, the amendment history and the r382 feature-block notes are in `archive/docs/patch-notes-history.md` (under the old numbering, with the `old -> new` map) -- so a knob, a purity note or a measurement is never lost to a renumbering.  Also here: `FILE-SET-RETIREMENTS.tsv`, the decision rows `scripts/check-rung-file-sets.py` reads (a deliberate retirement from a block, with its reason -- gate 38; it also carries the `renumber` row kind that marks a transition whose blocks are renumbered), and `BLOCK-CLOSURE-ALLOW.tsv`, the closure checker's decision register (**no rows** since r383: the one accepted edge was closed by attribution, not by moving code) |
| `scripts/` | `apply-all.sh` (the tested apply flow, strict tree check + `git am -3` fallback, **deterministic commit ids**), `fork-refresh.sh` (the release-time fork refresh: re-cut, tree/tip check, optional build/gates/push — the `.tip` rule below), `gate-prefill-logits.sh` (the prefill-logit KLD release gate, issue #113), `gate-per-block-build.sh` (**bisection tool only** since r332 — localises which block broke a build; never a release gate), `gate-tq.sh` (the TQ1_0/TQ2_0 ternary gate: `test-backend-ops` `MUL_MAT`/`GET_ROWS` **with `LLAMA_TEST_OP_NMSE=1` reading exactly 0 on every value** — the bit-identity claim is an ACCUMULATION property, so a `fmaf` in the kernels instead of an unfused mul+add reads ~1e-14 on every `k>256` and moves no hash; the three-arm text identity default/`TQ_FUSE=0`/`TQ=0` on two TQ models at two lengths and on a 3-GPU split; the census non-vacuity for both kill switches; and the non-TQ neutrality hash), `gate-park-idle-slots.sh` (the server idle-slot parking gate: park == lazy-off text + the indexer cache moves with the attention cache, issue #227), `gate-cache-ram.sh` (the prompt-cache footprint gate, gate 62: `--cache-ram` bounds the bytes the cache RESERVES -- states plus the spare pool -- and the `-lv 4` `cache footprint:` census is the oracle, because a length-based figure understates a buffer resized down, issue #482), `gate-meta-slot.sh` (the Meta backend VIEW SLOT identity gate, issue #430: a target + an in-model MTP draft on a merged-layout hc GGUF at 2 devices `-sm tensor` must read `plain` == `draft-mtp` == the `LLAMA_FUSED_HC_MIX=0` chain, and the pre-fix role-derived slot must diverge; it refuses a file or runtime that cannot reach the registration rather than pass vacuously), `gate-hc-fusions.sh` (the qwen4exp hyper-connection fusion-equivalence gate: all four mix/combine arms must reproduce the unfused chain, once per hc-down weight class, issue #228 -- and since r432 the up-kernel census arms, `up=lowrank256-rows8` / `up=band320-rows-exact` on the default and the generic path on the `GGML_CUDA_HC_UP_PRELOAD=0` control, because a bit-identical kernel cannot be seen in the text, issue #433; since r441 it also grades the **BF16** arm's `up=bf16-lowrank256` / `up=bf16-band320` (stand-down `LLAMA_HC_MIX_BF16=0`) and the shared-expert fold's `GGML_CUDA_HC_SHEXP_LOG` census), `gate-ple-conv.sh` (gate 57, the PLE conv fold of r441: `PLE_CONV_DIRECT` on the fused arm and none on the `GGML_CUDA_DISABLE_CONV_FUSION=1` reference, 3 repeats per arm because this class has a documented multi-device run-to-run instability, and the two r441 switches -- `GGML_CUDA_PLE_CONV_FROM_CONCAT=0` and `GGML_CUDA_PLE_CONV_MIN_T=256` -- must each restore the pre-r441 matcher, i.e. no line at a short prompt), `gate-ckpt-reuse.sh` (the context-checkpoint reuse gate: a kept restored checkpoint changes no token, and only a hybrid/recurrent target reaches the keep path), `gate-state-pipe.sh` (the batched state save/restore gate: the pipelined / plain-memcpy-copy / pipelining-off / save-only / synchronous arms must restore byte-identical text, and it is the only gate that reaches that code), `gate-embeddings.sh` (the embeddings row-width gate of r486/`TODO` #394: the vector LENGTH is the oracle, 4 arms including the SILENT one-token arm and a same-width control, and the pre-fix build fails 2/2), `gate-spec-width-band.sh` (the speculative verify-WIDTH gate: a band-0 3-GPU server at 1/2/4 slots, the bound must fire and win at 4 slots and be inert at 1-2 — the only gate that reaches it), `gate-spec-gdn-split.sh` (the speculator GDN-split gate, issue #309: four speculator sets on a hybrid target must report ONE chunked-GDN prefill tail in the `-lv 4` census while `n_rs_batch` differs, every set must reproduce the plain greedy text, and the default n-gram width must still out-draft the bounded one — the gate that keeps a speculator from choosing the prefill split), `gate-mtp-dev-rows.sh` (the MTP target h-rows gate, issue #318, default REVERSED at r473: the DEFAULT run must be the DEVICE ingest and must allocate the `h_nextn` device buffer, `LLAMA_MTP_DEV_ROWS=0` must restore the host rows and not allocate it, and both arms must give the same greedy text and the same draft-acceptance counts), `gate-moe-residency-repro.sh` (the r473 reproducibility gate: N=8 fresh processes of ONE build at `MOE_EXPERT_CACHE_MIB=8192` with `--spec-type draft-mtp` must read one greedy text, the 12288 pressure control and the `--spec-type none` trigger control must read that same text, the `-lv 4` census must show the arena really churned and the speculator really drafted, and `LLAMA_MTP_DEV_ROWS=0` must make it FAIL -- the negative control; the defect was the MTP HOST h-rows ingest, NOT
the cache; since r476 a `rows-host` arm grades that path directly -- `HOST_REPEATS` fresh processes all on the claim
text, `--rows-host-only`, and `LLAMA_MTP_INGEST_SYNC=0` must make the arm FAIL), `gate-mtp-hnorm.sh` (gate 61, the qwen4exp MTP h-norm FORM gate, issue #454: the DEFAULT arm must be the grouped per-stream norm and `LLAMA_MTP_HNORM_GROUPED=0` must restore upstream's whole-width one, `--spec-type none` == the default == the kill switch on one greedy hash per model, and the two forms' draft acceptance must DIFFER — a draft-side form can never move an accepted token, so acceptance is the only non-vacuity oracle), `gate-qwen4exp-quant-coherence.sh`, `gate-qsa-multiseq-purity.sh` (the QSA derived-visibility gate of r451/issue #445: a multi-sequence batch's rows must read **bit-identical** logits to the uploaded mask, `GGML_QSA_DERIVED_VIS=0`, on Qwen4-35B-A3B Q8_0 and on the gqa-12 Flash-Next (which reaches the qsa3 packed prefill), with the derived arm's census `qsa derived visibility: columns N` proving a multi-column batch -- no text arm can see this class, and the mask arm is both the reference and the coupled-token fallback; it is also what found the qsa3 mask row bug), `gate-grid-stall-pad.sh` (the gfx1201 grid-stall pad gate: every covered launch site must really pad at its shape, a padded launch must match the CPU reference, an unpaddable grid must be refused, and the text must be identical with the pad off, issue #277), `gate-kv-residency.sh` (the KV residency gate: block 15's window and attendance pool, each with a resident arm and a forced-miss arm, plus a multi-device `-sm layer` pool section that also proves the per-device counter blocks -- text byte-identical with the expert-cache state pinned, and the arms' residency numbers must differ, `archive/work/kv-residency-cleanup/` P0), `gate-fusion-alias-copy.sh` (the fusion-window leaf-copy gate, issue #287: a shared leaf is only skipped when it cannot be a graph result, so a scheduler copy of a host expert table is checked -- the **fused** arm must hold its anchor, the fused-vs-unfused-chain equivalence is a **KLD** point (r340, `TODO` #359: the chain moved at the r328 base under block 09's host-offload relaxation, one near-tie, mean KLD 0.000002), the failed-fill arm must hold the same anchor, and the trace must show the decline, issue #287), `check-hipblaslt-lottery.sh` (**a check, not a gate**: is the per-start hipBLASLt solution lottery present on this ROCm line? -- the delivery default's logits class over N fresh starts + the `getAllSolutions()` candidate-list census with `GGML_CUDA_MMF32=0`, one verdict per line: `NO-CHOICE` / `EXPOSED` / `STABLE-LIST`; 10.2 offers ONE candidate per call where 10.1 offers 18, `GREEDY-PURITY.md` §44, r340), `gate-host-pool.sh` (the host-expert pool gate, issue #274: the pool's fill must never require the disk tier a platform may not have, a FAILED fill must be rolled back rather than served as resident, the call that fails a fill must DECLINE and not take its op over, and the exit census must print once from the model teardown — thirteen arms on one pool config (r277 adds `qd1` and `bulkbuf` for the placement read queue, plus the census checks that say the queue really ran), byte-identical text, `takeover=0` under the fill faults), `gate-gather-mask.sh` (the MoE gather's used-expert BITMAP gate, r407/issue #398: the bitmap must be allocated FINE-GRAINED on HIP and really serve gathers, the memory type and the used test must be answer-neutral, and the scan arm must allocate nothing -- the gate pins the fix, because the reporter's Windows bug does not reproduce here), `gate-moe-cache-cli.sh` (gate 68, issue #494: upstream's `--moe-cache-mib` is TRANSLATED onto this arena as a total divided by the split and refused below 2048 MiB/device, `--moe-cache-cpu-share` is accepted and ignored with a warning naming `GGML_OP_OFFLOAD_MIN_BATCH` and printing its value, both notices visible without `-lv`, the negative-id readback's skip counting itself and its bisect arm aborting, and the PRE-FIX build failing the reporter's shape), `gate-moe-promise.sh` (the take-over promise's LIFETIME gate, issue #327: a promise is valid for one staging pass, so a pass that recycles the scheduler's `input_cpy` address must repair NOTHING (`broken=0 repaired=0` with `stale>0` as the non-vacuity check) while `MOE_EXPERT_TAKEOVER_FAULT=1` inside its own pass must still repair every table byte-for-byte), `check-shlib-symbols.sh` (**a check, not a gate**: `ldd -r` over every shipped shared library in a build's `bin/`, failing on any `undefined symbol:` / `not found` — a `.so` is ALLOWED to carry undefined symbols, so a definition behind a guard its caller is not behind (issue #353: `ggml_cuda_pool_peer_copy_ok` under `GGML_USE_VMM`, called from a backend-shared file) links here and breaks every consumer's executable link; and WHICH linker refuses differs — GNU ld.bfd checks a shlib's undefined symbols, lld does not, so a green ladder on this box is not the evidence), `check-gpu-faults.sh` (reads the kernel journal and scans a llama log for **real** GPU faults, filtering the echoed prompt lines — never grep a log for `page fault`/`slab` by hand), `make-patches.sh`, `make-release.sh`, `validate-set.sh` (checksums + fresh-tarball strict apply + the file-set reconciliation, runs in CI), `gate-optional-build.sh` (compiles the cumulative optional-applied tree -- check 8 only proves it APPLIES, which is how issue #371's non-compiling `0101` tree shipped from r360 to r366; gate 47), `check-rung-file-sets.py` (the re-base **file-set reconciliation**, `TODO` #358 done / gate 38: every block must still carry the files, `#define`s, env vars and options the patch it replaces carried — a shrunk block is a silent defect no build can see; `--rung NNNN --new-chain ~/llama.cpp --new-base <sha>` checks one rung mid-ladder, and a deliberate retirement is a decision row in `patches/FILE-SET-RETIREMENTS.tsv`), `build-containers.sh` (the image build itself), `container-watch.sh` (the off-host release watcher, run on `radiance`), `cleanup-ghcr.py` (GHCR version retention; called by `build-containers.sh --push`), `extract-generated.py` (hashes llama-cli generated text; a naive sed/grep slice does not reproduce the hashes), `gate-evidence.sh` (**the evidence ledger**: `record --tree <tree> --gate <gate> --verdict PASS --note ...` when a gate passes, `check --tree <tree> --gate ...` for what the shipped tree still owes, `show`/`list` for the WORKLOG -- a gate PASS is a fact about a TREE, so a release re-runs only what the tree owes instead of re-buying the review's evidence), `check-credit.sh` (**a check, not a gate**: the mechanical half of the credit policy -- every handle a block note names is registered, and every claimed credit form is really in that patch; run by `validate-set.sh`), `check-windows-paths.sh` (fails on a path that Windows cannot check out), `check-windows-portability.sh` (fails on a POSIX-only call outside a Windows-excluding region, a POSIX-only TYPE name (`ssize_t`, r349: a type in a cast is not a call, and MSVC never declares it -- PR #352), or a `near`/`far`/`pascal`/`cdecl` identifier that collides with a `<windows.h>` macro, in a file the delivery adds **or on a line it inserts into an upstream file** — `tests/` included; issues #231/#306/#310; run by `validate-set.sh`), `check-macro-brace-init.py` (fails on a macro argument whose unparenthesized braced initializer list contains a top-level comma, issue #544; run by `validate-set.sh`). **Index: `scripts/README.md`** |
| `rdna-boosts-all.patch` | the entire 21-patch **default** net as ONE patch (fork point only; optional blocks excluded) |
|  `benchmarks/` | dated bench records + methodology; **`mtp-adaptive-methodology.md` = the adaptive-MTP baseline gate** (run before shipping any decode/fusion change) and **`prefill-logit-methodology.md` = the prefill-logit KLD gate** (run before shipping any prefill-kernel change or release) |
| `prompts/` | versioned, hash-stable test prompts; sizes/token counts/**sha256** in `prompts/README.md`. A shipped prompt is **never edited in place** (add a new file); a result is only valid against the prompt hash it names |
| `wip/` | **ACTIVE** exploration docs/tools — **NOT part of the delivery**; see the WIP rule. Each campaign is a self-contained handover under its own `README.md` (no `wip/README.md`); the open set is indexed in `wip/CAMPAIGNS.md` |
| `beta/` | **promotion-candidate patches** staged for a beta test — **NOT part of the delivery**. Each candidate is `<name>/` with `README.md` (what/why/status), `BETA-TESTING.md` (the tester's apply + gate checklist) and `<name>.patch` cut against the current `release.json` tree. Nothing here is applied by default: `scripts/apply-all.sh --include-beta` applies `beta/*/*.patch` on top of the verified release tree for a tester. A confirmed or refuted candidate moves to `archive/work/` and is recorded in `WORKLOG.md` |
| `optional/` | **opt-in blocks `01xx` that are NOT part of the default delivery and not a beta.** Each is `<name>/` with `README.md` (what, sha256, applied tree, the layouts it reaches and cannot, what it measured) and `<NNNN>-<name>.patch` cut against the current `release.json` default tree, rebased onto every release. For a *finished* feature that has no validated win on the delivery's own configurations (it needs hardware this repo does not validate, or it is unreachable in the splits it validates). `scripts/apply-all.sh --include-optional` offers them one at a time (`[y/N]`, default N) and applies the accepted ones strictly on the verified release tree (`--include-optional-all` = no prompt; they must still apply **strictly**, and `scripts/validate-set.sh` check 8 fails on a stale one); not covered by the delivery's gates. Promoted only on a validated win here |
| `third_party/radiance/` | the **Apache-2.0 attribution** for block 03's libr4d-derived chunked-GDN kernels: radiance's `LICENSE` + `NOTICE` reproduced unchanged at a pinned commit, plus a `README.md` that names the two affected files. The scope statement is the repo-root [`NOTICE`](NOTICE). Not part of the delivery — it is the licence that travels with it; never edit the two vendored files, replace them whole on a new radiance pin |
| `third_party/rdna-lab/`, `third_party/ruuts/` | the **MIT notices** for, respectively, the ported ngram-v2 drafter/deep replay rollback (rdna-lab) and block 0016's ruuts-derived few-row WMMA Q4_K `2xint2` loader + `q8_1_cache` reuse (ruuts); each `LICENSE` is reproduced unchanged at a pinned commit with a `README.md` naming the affected code, and the repo-root [`NOTICE`](NOTICE) carries the scope statement |
| `upstream/` | **upstream-PR candidates** (self-contained changes for unadulterated `ggml-org/llama.cpp`), one sub-directory per candidate (`README.md` + `UPSTREAM-PR-<name>.patch`); the index is its `README.md`. None is part of the delivery |
| `utilities/` | **measurement/reporting tools, NOT part of the delivery** — nothing here is in `patches/`, nothing is applied by `scripts/apply-all.sh`, nothing is covered by a release gate; a tool measures, reports and changes nothing, needs no root, and says `UNKNOWN` rather than guess.  `storage-oracle/` takes a model file and reports which `--load-mode`/`--lazy-mode` to use for **that file on that device** (band map, cold per-read latency for `O_DIRECT`/buffered/`mmap`, sequential throughput, the idle-gap wake ladder, cold reads under a stream, page-cache residency, the `MemAvailable`/`RLIMIT_MEMLOCK` budget), with the measurement behind every verdict and an explicit avoid list; `--verify` checks the prediction against `llama-cli` head-to-head including a warm restart.  **Index: `utilities/README.md`** |
| `archive/docs/` | moved-out historical records (validation/baseline history, the pre-cleanup AGENTS.md) — reference only |
| `archive/work/` | closed experiments and campaigns, preserved for future re-evaluation (mmb/qsa3, moe-expert-cache, issues/PRs, …) — reference only |
| `baseline/*` branches, `block/*` tags | **historical** pre-block-12 checkpoints — do not use for the current delivery |
| `.github/workflows/` | `validate.yml` (per-push delivery validation), `release.yml` (tag-triggered GitHub Release assets) and `docker-ghcr.yml` (manual-only ROCm image fallback); fork point read from `release.json`. **The release container images are built and pushed off-host by the worker watcher (`scripts/container-watch.sh` on `radiance`), not in CI and not on the primary box** — see `CONTAINERS.md` |

## Common tasks

### Apply the set to a fresh llama.cpp checkout

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout <release.json.base>
bash <this-repo>/scripts/apply-all.sh .     # creates branch rdna-boosts, 21 default commits (20 official + 0300)

# with a beta candidate on top (NOT the release tree; for a beta test only -- beta/ is EMPTY at r420,
# the two-arm server is frozen in archive/work/prefill-decode-arms/artifact-r382/ and its campaign
# wip/prefill-decode-arms-v2/ is never applied)
bash <this-repo>/scripts/apply-all.sh --include-beta .   # 21 default blocks + beta/*/*.patch

# with the optional artifacts on top (NOT the release tree; opt-in features, see optional/README.md)
bash <this-repo>/scripts/apply-all.sh --include-optional .   # 21 default blocks + a [y/N] per optional artifact (none today)
```

### Verify (the coherence gate — mandatory after any change)

**A docs-only change owes no gate.**  This repo's own records and reference Markdown (`WORKLOG.md`,
`archive/worklog/`, `TODO.md`, `INVARIANTS.md`, `GREEDY-PURITY.md`, `ENVIRONMENT.md`, `DIAGNOSTIC.md`,
`benchmarks/`, `archive/docs/`, `archive/work/`, `wip/` prose, `README.md`, `CONTAINERS.md`, `NOTICE`) never reach
`patches/` or a build, so **neither the coherence gate nor `scripts/validate-set.sh` is owed for them.**  The
verification a docs change owes is its own: the WORKLOG id and roll-over rule, the TODO index, and every link and
number it cites still resolving.  **`scripts/validate-set.sh` is owed only when a delivery patch artifact changes** --
`patches/*.patch`, `rdna-boosts-all.patch`, `release.json` or `optional/*/*.patch`, i.e. the inputs it hashes,
applies and lints.  A change to a file the delivery only READS owes that file's own check and **not** the set
run: `patches/README.md` and `CONTRIBUTORS.md` owe `scripts/check-credit.sh`, and
`patches/FILE-SET-RETIREMENTS.tsv` owes the rung reconciliation (`scripts/check-rung-file-sets.py`).  `scripts/`,
`prompts/`, `third_party/`, `utilities/` and `.github/` are not docs either and owe the gate row that names them (the
gate whose arms they change, `scripts/check-gen-docs.sh` for a generated-doc block).  A mixed commit is judged by its
most demanding file.  (CI still runs `validate-set.sh` on every push because that is what tier 1 is for; a green CI
run is not evidence for a document, and a document cannot make the set fail.)

Local models live under `/llm/models/` (e.g. `Qwen3.5/4B/Q8_0/...`, `Qwen3.8/27B/Q4_K_XL/...`,
`Qwen3.6/35B-A3B/Q8_0/...`, the Gemma4 tree). Paths in older docs are host-specific; resolve them
against `/llm/models/`.

```bash
HIP_VISIBLE_DEVICES=0,1,2 ./build/bin/llama-cli -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 20 \
  --seed 42 --temp 0 --no-display-prompt --single-turn
```

**Pin `HIP_VISIBLE_DEVICES` for every multi-device arm on this box.**  The 9950X3D's iGPU (gfx1036) is
enumerated as a HIP device, and the delivery is built for `gfx1201` only, so an arm that lets `-sm tensor`
pick its devices without the pin aborts at model load with `ROCm error: invalid kernel file`
(`ggml-cuda.cu:130`) — it looks like a defect in the change under test and is not one.  Use
`HIP_VISIBLE_DEVICES=0,2` for the x8 pair and `0,1,2` for all three R9700s.  A **1 GPU** arm without the pin
happens to work (the iGPU is only reached when the split enumerates every device), which is what makes this
trap so easy to hit only on the 3-GPU arm.

Diff against a known-good build: same-seed output must be IDENTICAL. `GGML_CUDA_ALLREDUCE=nccl` is not
a bit-identical reference under `-sm tensor` (see `INVARIANTS.md`); treat it as a smoke comparison.

**`-lv` is a threshold you pick per arm, and `llama-cli` starts at errors-only.**  One flag, but there are
**two** ways a line reaches it, and that is the usual source of confusion:

1. **`common/`'s own macros self-filter.**  `LOG_TMPL` compares the macro's verbosity against the threshold, so
   `LOG_INF` / `LOG_CNT` (verbosity `LOG_LEVEL_INFO` = **3**) appear at **`-lv 3`**.  In practice the call site
   that matters is `common/sampling.cpp`'s **per-slot statistics block**, printed *between* streamed tokens.
2. **Anything logged through the ggml/llama logger is mapped up one notch.**  `LLAMA_LOG_INFO`
   (`src/llama-impl.h`) emits `GGML_LOG_LEVEL_INFO`, and `common_log_get_verbosity()` maps that level to
   **`LOG_LEVEL_TRACE` = 4** — so llama.cpp's *library* INFO (`sched_reserve: reserving …`, `two-lane prefill
   enabled`, the spec/`draft acceptance` lines) needs **`-lv 4`**, exactly like ggml's own `GGML_LOG_INFO`
   censuses.  Measured 2026-11-09: `llama-server`'s default and `llama-server -lv 3` produce **identical**
   startup logs (31 lines, 7 WARNs); only `-lv 4` adds its 191 INFO lines.

| `-lv` | what it adds | use it for |
|---|---|---|
| **none** (the `llama-cli` default, `LOG_LEVEL_ERROR`) | errors only — the banner, generic output, the generated text | **every text/hash arm**: `scripts/extract-generated.py` needs the clean stream, and the rates come from the `[ Prompt: … \| Generation: … ]` footer |
| `2` | WARN: the slab line, `narrow-2 … pinned at`, the pool/sink census WARNs | a quick mechanism spot-check |
| `3` | **`common/`'s** verbosity-3 INFO — in practice the per-slot statistics block, printed *between* streamed tokens | **nothing** — it corrupts a hash *and* adds no census, because llama's library INFO and every ggml census are one notch above it (see 2 above) |
| `4` | `LLAMA_LOG_INFO` (`sched_reserve`, `MoE expert cache:`, `expert access:`, `takeover=`, `cold admission=`, `two-lane prefill enabled`, the spec lines) **and** ggml INFO | **every census/mechanism arm** |

A hash and a census are therefore **two runs**: hash with no `-lv`, then repeat with `-lv 4` for the numbers
(that is what `wip`-style arm harnesses do; `archive/work/host-expert-parity/touch-ab.sh` is an example, and its
`VERBOSE=` is an explicit space, because `${VERBOSE:-default}` silently takes the default for an empty value).
`llama-server` is **not** more verbose where it matters: its default threshold is the common one
(`LOG_LEVEL_INFO` = 3) instead of `llama-cli`'s ERROR, so it already shows `common/`'s verbosity-3 lines — the
slot block, which is why a server arm *looks* chattier — and still hides every census and every
`LLAMA_LOG_INFO` until `-lv 4`.  What it does change is the hash: its generated text comes back over **HTTP**, so
`-lv 4` pollutes only the log — which is why `gate-ckpt-reuse.sh` hashes the API responses at `-lv 4` safely.
Every gate that hashes `llama-cli` text passes no `-lv` at all (`gate-host-pool.sh`, `gate-kv-residency.sh`, `gate-kv-window-split.sh`,
`gate-grid-stall-pad.sh`, `gate-norm-rows-alias.sh`, `gate-hc-fusions.sh`).  Code paths and the measured
consequences: `INVARIANTS.md` (2026-11-07).

The coherence gate is a decode/greedy check and is **blind to a uniform prefill-logit shift**. For any
change to a prefill kernel (GDN/SSM, FA, MMQ/MMVF/MMB, MoE prefill) or a default-on approximate path,
run the **prefill-logit gate** as well:

An **all-reduce arm** change (block 01) is only reachable with a multi-device `tensor` split, so pass
`--sm tensor --device 0,1,2` (r165): a single device has no comm layer and the default `layer` split
needs no all-reduce, so the bare gate would pass a broken arm.

```bash
./scripts/gate-prefill-logits.sh          # compare the current build against the known-good base
./scripts/gate-prefill-logits.sh --record # (re)record the base from a known-good build
./scripts/gate-prefill-logits.sh --ab "GGML_CUDA_GDN_CHUNKED_BF16=0"  # exact-fallback A/B
```

It requires mean KLD <= 0.005 and same-top-p >= 98 % (per ROCm line: a base recorded on another line is
refused). Protocol: `benchmarks/prefill-logit-methodology.md`.

### Release order (and where the time goes)

`MANIFESTS.md` → **Release cycle: order, concurrency and cost** is the contract.  Its rule 0 is the one that matters most: a gate PASS is evidence about a **TREE**, recorded with `scripts/gate-evidence.sh record` where it happens (usually in the review) and never paid for twice -- a release runs only what `gate-evidence.sh check --tree <release.json.tree> --gate ...` reports owed.  Then: `validate-set.sh` + the optional
re-cuts are CPU-only and go first; gate 47 is **one build** (never a second ladder) and runs beside the text arms;
the timing arms (`llama-bench`, `llama-batched-bench`, server t/s) are exclusive; the prefill-logit points are
chunk-budgeted (`--ub 1` scales to 2 048 passes and tags the base `-ch<N>` — an un-budgeted ub-1 point at 40 chunks
is 8+ min for a number the canonical point already gives); and `fork-refresh.sh --build --gates` is only for a
refresh that is the *first* build of that tree.  A decode-sized release is ~35-45 min on this box with that order;
it was 2 h because the steps were serialised and one ub-1 point was left at its default.

### Pick the gate for what you changed

`MANIFESTS.md` → *Release gates* is the contract (all of it is mandatory for a release, and it says which
tier runs what); this table is the quick answer for a change in flight.

| you changed | gate |
|---|---|
| decode kernels, fusions, the MoE host-expert path, a speculator | same-seed greedy text, then the MTP four-axis protocol (`benchmarks/mtp-adaptive-methodology.md`) and `llama-batched-bench -npl 1,4,8` |
| anything whose text you want to quote from the Flash-Next host-expert shape (or the admission rule's arm there) | `scripts/gate-host-expert-text.sh` (N repeats must read one text, the two pins are enforced; `--kld` adds the prefill-logit point) |
| the server's prompt admission: the fair share, the per-step chunk, the skew, the prefill/decode duty cycle, or the short-prompt-first whole-ubatch ordering (block 16) | `scripts/gate-prefill-fairness.sh` (including `--self-test`) and `scripts/gate-prefill-duty.sh` on the dense, the `draft-mtp` and a streamed host-expert shape; `scripts/gate-prefill-short-first.sh` (including `--self-test`) for the whole-ubatch ordering |
| the server's KV **admission** (block 16): `server_slot_sched::admit` / `select`, `kv_admit_ok` / `kv_admit_cells`, the reply reserve (`LLAMA_SERVER_KV_ADMIT[_RESERVE]`), the deferred-task wake in `update_slots`, or `server_queue::take_deferred_tasks` | `scripts/gate-kv-admit.sh` (`--self-test` must reject the pre-amendment server) |
| the server's **KV full stop** (block 16): `kv_full_check`, `LLAMA_SERVER_KV_FULL_STOP`, the victim rule, or the `n_batch_fill` cap in the prompt pass | `scripts/gate-kv-admit.sh` (its `full`/`full0`/`fullfit`/`fullstream` arms and `--self-test`); its arms carry **no text oracle on purpose** -- two co-batched requests are not reproducible across server runs (`INVARIANTS.md` r377), so do not "fix" that by adding a cross-run comparison |
| a prefill kernel, an approximate default-on path, an all-reduce arm | `scripts/gate-prefill-logits.sh` |
| the RDNA4 dense Q4_K/Q5_K/Q6_K layout-preserving prefill (`q4kw-rdna4.cuh`: eligibility/narrow guard, kernels, fused SwiGLU/multi, `GGML_CUDA_Q4KW`/`_GLU`/`_MULTI`/`_CENSUS`) | `scripts/gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_Q4KW=0" --candidate-env "GGML_CUDA_Q4KW=1"` at prefill width plus the ub4 decode point (0.000000 / 100 %), `test-logits-width-probe`, full-prompt greedy text, the weighted `MUL_MAT` fixture with `GGML_CUDA_Q4KW_CENSUS=1`, `test-backend-ops -o MUL_MAT` (q4_K/q5_K/q6_K), the MTP four-axis protocol and `llama-batched-bench -npl 1,4,8`; `gate-glimmer-norms.sh`/`gate-lora-fusion.sh`/`gate-norm-rows-alias.sh` for the norm-post-pre and fusion-dispatcher edges |
| the `q8ce` wire, the 2-rank single-exchange form, or the `GGML_CUDA_AR_CE_SINGLE` kill switch | `scripts/gate-q8ce-single.sh` (both forms' KLD against bases recorded from the PRE-change build, the `-lv 4` form line present by default and absent under the switch, 3-rank/default/`ce` bit-identity, pp2048 per arm).  A text arm cannot see this class -- the wire already diverges from `ce` -- so the KLD point and the census are the oracles |
| the module's wire selection (ABI 3 `ggml_multi_ar_set_wire`), the shared q8 wire (`allreduce-q8.cuh` / the `ggml_cuda_ar_ce_q8_*` raw forms), or `GGML_CUDA_ALLREDUCE=q8ce` on a mixed-architecture split | `scripts/gate-mixed-q8-wire.sh` (gate 90: homogeneous module q8 vs delivery q8ce exact KLD 0.000000 at 2 and 3 ranks, mixed-pair transport/q8 form/teardown/bf16 control/fallback WARN arms, and `gate-module-bytes.sh --wire q8` exact CPU q8 expectation on both architectures) plus `scripts/gate-q8ce-single.sh` and `scripts/gate-module-decline.sh`/`gate-module-bytes.sh` (gate 62/63) |
| the collective module's all-reduce (`multi-ar.cu`, the raw forms in `allreduce-hip.cu`, `ggml_cuda_ar_ce_scratch`), or **which form it serves at a given rank count** | a homogeneous `GGML_CUDA_AR_MODULE=force` arm at **2 and 3+ devices** against the delivery's own arm -- same-seed greedy text at each device count, a prefill rate within 1 % and a `GGML_CUDA_AR_CE_SINGLE=0` arm that must reproduce the fused pipeline's slower rate (the non-vacuity check), `gate-prefill-logits.sh --ab "GGML_CUDA_AR_MODULE=force"` at `--device 0,1,2 --sm tensor` (KLD 0.000000 between the arms), and the `-lv 4` teardown naming the form.  `gate-module-decline.sh`/`gate-module-bytes.sh` need a **mixed** pair and SKIP without one |
| the padded GQA-6 tile fold (block 05): `fattn-tile-gqa6-fold.cuh`, its `ncols2 = 8` dispatch in `fattn-tile.cuh`, or the `force_split` pin in `launch_fattn` | `scripts/gate-gqa6-fold.sh` (the census must fire by default and not in the `GGML_HIP_FA_TILE_GQA6_FOLD=0` arm, both text arms identical, `FLASH_ATTN_EXT` at `hsk=256 nr23=[6,1]` in both, and the **decode-width** `--kv q8_0 --ub 1` KLD point, where the kill-switch arm is the baseline; on RDNA4 the arm must be refused -- no census) |
| the QSA derived visibility — `cell_vis`/`q_vis`/`q_vis_col`, `set_input_qsa`, the derived keys' column axis, the top-k's derived-visibility predicate, or a `FLASH_ATTN_QSA` kernel's MASK application | `scripts/gate-qsa-multiseq-purity.sh` (issue #445: a multi-sequence batch must read **bit-identical** logits to the uploaded mask `GGML_QSA_DERIVED_VIS=0`, and the derived arm's census must prove a multi-column batch — no text arm can see this class, and the mask arm is both the reference and the coupled-token fallback), plus `test-backend-ops -o INDEXER_TOPK` / `-o FLASH_ATTN_QSA` and `gate-prefill-logits.sh` at 0.000000 on a single-sequence point |
| a **qsa3** change — the packed-block WMMA prefill (`fattn-qsa3.cu`: the row map / `HQ` templating, the packed K/V packers, `ublk`/`umask`, the launcher's dispatch), or anything that makes it reach a **new `GQA`** ratio or a new pack type | `test-backend-ops -o FLASH_ATTN_QSA` at the model's own shape (`hsk=256`, `nh`/`nh_kv` as the model sets them, `n_tps >= 128`) with the **packed** arms against the unpacked control — the op matrix is the only oracle for the row map and the pack kernels, and a text hash can never see them — plus `gate-prefill-logits.sh --family-switch --ctx 8192 --chunks 10` (a point with `n_kv` past the dense-shortcut threshold, or both arms read 0.000000 vacuously) reported beside its same-kernel `-ub 256` control, plus `gate-qsa-multiseq-purity.sh`.  A new `GQA` also needs its op case committed (`TODO` #458) |
| the MMB per-arch row (`mmb_arch_defaults`: `c.routed`, `c.dense_geom`, `c.f32split_mode`, ...) | a `llama-bench` prefill depth curve in BOTH arms of the field (`GGML_CUDA_MMB_ROUTED=0|1`, `MMB_GLU fused` at `GGML_CUDA_MMB_LOG=1` proving the routed path ran), `scripts/gate-prefill-logits.sh` on the MoE shape (a routing change is not bit-neutral), and same-seed text.  The IQ4_XS routed row is a loss on gfx1100; IQ4_NL is neutral -- state which weight class a row was measured on |
| an arch's dense **matmul-family band** — a `ggml_cuda_should_use_mmvq()` row (a per-arch/per-type `ne11` cap), `MMVQ_MAX_BATCH_SIZE`, or anything that moves where MMVQ stops and MMQ starts | `test-logits-width-probe RS=0` **on that arch** (worst maxdiff **0** at P=8/32/1024 *and* the 256-cell boundary), `scripts/gate-spec-purity.sh --devices <that arch>` (`plain == draft-mtp`), `test-recurrent-state-depth` Phase A's pass band, `test-backend-ops -o MUL_MAT -p type_a=<type>`, and the prefill A/B.  A cap **below** `MMVQ_MAX_BATCH_SIZE` splits the family *inside* the decode/verify band (`mul_mat_vec_q` up to it, `mul_mat_q` above), which is invisible to every text gate until a speculator is armed — gfx1151's Q8_0 `ne11 <= 6` read 1.01122 until r419 (`GREEDY-PURITY.md` §118).  A win at 7..8 columns belongs in a band-uniform knob (`nwarps`, `rows_per_block`), never in where the boundary falls |
| a **lossy MMB prefill opt-in** -- the E4M3 arm (`mmb_fp8_*`, `GGML_CUDA_MMB_FP8[_GLU|_MIN_T]`) or the signed-int8 FWHT arm (`mmb_i8_*`, `GGML_CUDA_MMB_I8[_GLU|_MIN_T]`), its admission predicate, kernels, rotation/rescale, fused dense-GLU lane, or its census | that arm's **cost-record** gate (`scripts/gate-mmb-fp8.sh` / `scripts/gate-mmb-i8.sh`): the default arm must stay bit-identical and silent, the kill-switch order (`MMB=0` then the arm's switch then its `_GLU`) must hold, the fused lane must reproduce the unfused chain, a sub-`MIN_T` prompt must be inert, every `-sm tensor` rank must census, and the recorded cost per weight type is the deliverable -- these paths CANNOT be default-on, so no purity pass exists to earn.  Judge them against the EXACT base, never against each other (`INVARIANTS.md` r510) |
| the **generic BF16 MMB dense** default (`mmb_dense_flag`, `mmb_dense_tmask`, `GGML_CUDA_MMB_DENSE[_TYPES]`) | `scripts/gate-prefill-logits.sh --ab "GGML_CUDA_MMB=0"` on gfx1100 and gfx1151 with the 27B Q5_0 point (`archive/work/rdna3-mmb-bf16-precision/README.md`): the default must read 0.000000 / 100.000 % vs `MMB=0`; `GGML_CUDA_MMB_DENSE=1` must reproduce the recorded 0.015982 / 96.848 % cost on both boxes |
| the **routed-expert k-quant GEMM family** (block `0006`: `mmq-moe-kq-f16.cu`'s kernel, its `has_t1`/occupancy shape, the `GGML_CUDA_MOE_KQ_F16` opt-in/default or its fused `{gate, up, SwiGLU}` triple), or the **MMB F32 `f32split` tile selection** / the **dense Q8_0 small-M `J` rule** (selection heuristics on the default path) | `MOE_KQ_CENSUS=1` (the only oracle for a value-neutral fusion: `f16_glu` must be `> 0` when the f16 opt-in or the exact INT8-WMMA IQ arm runs and `0` under `GGML_CUDA_MOE_KQ_F16_GLU=0`), `scripts/gate-prefill-logits.sh --candidate-env "GGML_CUDA_MOE_KQ_F16=1"` on a point that REACHES the routed GEMM and a confident PPL (the f16 kernel is NOT bit-identical and reads 0.007674 / 97.434 % on Qwen4-35B-A3B UD-Q4_K_XL and 0.020436 / 97.886 % on the all-Q6_K Qwen3.6-35B-A3B point in r555 — over the limits, so it stays opt-in; `GGML_CUDA_MOE_KQ_I8_IQ=0` is the exact IQ path's own A/B arm), one greedy hash for the tile/J rules, the MTP protocol + `llama-batched-bench -npl 1,4,8` (the kernel serves the verify batch), `test-logits-width-probe RS=0`, and the **gfx1100/gfx1151 arms** of any `nsm` threshold (`nsm` is a WGP count: 48 and 20 there, 32 on a R9700) |
| a **route** of a quantized GEMM out of the delivery's own kernel — `ggml_cuda_should_use_mmq()` returning false for a type/width band, a library-side compute type, or anything that hands a GEMM to hipBLASLt/rocBLAS on purpose | `scripts/gate-prefill-logits.sh --family-switch --ab "<kill switch>"` at a point whose **ubatch reaches the route** (a width-gated route at the tool's default ubatch, or on a weight type it excludes, reads `0.000000` on both arms **vacuously** — the r483 case needed `--model <Q6_K/Q4_K model> --ctx 2048 --ub 2048`), the A/B **per weight type** (a type-gated route can be a large win on one type and a wash on the next — report which is which, on THIS ROCm line, never the reporter's), the **crossovers** that justify the floor (lower the floor and show the route loses below it), `test-logits-width-probe RS=0` even though the route is width-gated, `test-backend-ops -o MUL_MAT -p type_a=<type>`, and the prefill + decode A/B on 1 and 2+ devices.  Where the routing decision and a second decision (the cuBLAS compute type) must agree, they read **one** predicate, or the kill switch restores the old kernel while the other site keeps the new precision and the A/B is not the old arithmetic (`GREEDY-PURITY.md` §121, `INVARIANTS.md` r483) |
| the MMA prefill **dispatch** — `switch_ncols2`'s `ncols2`, the RDNA band/GQA rule, or a `fattn-mma-f16` config row (which Q-row blocking and kernel shape a width takes) | `scripts/gate-prefill-logits.sh --record --ab "<feature-off env>" --family-switch --device 0,1,2 --sm tensor` (a dispatch change is **not** bit-identical even at constant `ncols`: `ncols1` feeds `ntiles_x` → `blocks_per_wave` → `pick_parallel_blocks`, so the number of partial KV blocks moves; the mode's same-kernel `-ub 256` control is what makes the number readable), plus same-seed greedy text and `test-backend-ops -o FLASH_ATTN_EXT -p hsk=<head>` as the claim check |
| the mixed K/V cache **dispatch** (block `0004` since r513): the tile `type_V`, `ggml_cuda_fattn_tile_type_V()`, the mixed instance list, the band predicate or the context gate | `scripts/gate-mixed-kv.sh` (`--build` makes its own variant build with the mixed pairs in `GGML_CUDA_FA_QUANTS`; a release build cannot reach the path, so this is never a default release gate) (+ `scripts/gate-prefill-logits.sh` for the default path) |
| two-lane prefill (**block `0019`**): the pair's arm gate in `llama_context::sched_reserve()`, the `--two-lane-prefill` / `-tlp` option surface, the sub-ubatch split, the pair/hazard path in `ggml-backend.cpp`, or the per-lane output extraction | `scripts/gate-two-lane-prefill.sh` (gate 67) on the default build, plus its `--self-test` on a build WITHOUT the arm gate's refusal (the pair must arm on the refused tiers there, or the gate is vacuous).  The pair shares its backends, so a **cache-managed routed-expert tier** (`-ncmoe`/`-lme`/`--host-experts`/`--moe-cache-mib`) must stay REFUSED, and a requested run that cannot activate must WARN; the expert-cache arena and slot maps are per DEVICE state with no lane in them, a measured -11.8 % *and* an assert with GPU page faults when the refusal is removed (`MANIFESTS.md` gate 67, `INVARIANTS.md` r502/r535) |
| the staged transport's CARVE, the H2D fill probe, `GGML_SCHED_STAGE_FILL_GBPS` / `_MIB` / `_KEEPUP`, anything that decides whether the transport region is carved at all, **the `stage_input` form's CONSUME** (the Meta drain's scope, `moe_cache_pass_view`, `GGML_STAGE_META_INPLACE`), **or the stage-slot EVENT OWNERSHIP** (`sched_pipe_issue`'s fill wait, the free event `ggml_backend_sched_compute_splits` records, `pipe_backend[]`'s meaning) | `scripts/gate-stage-keepup.sh` (sections A-D: the probe printed, the declined arm reaching the no-pyramid layout with `transport_req=0.00 GiB`, the kill switch restoring the carve, one text hash across all three arms; **section E**: 2 devices `-sm layer` at depth 3 must stage `N host-weight split(s), 3 buffer(s)` with one text hash against `GGML_SCHED_PIPELINE=0` and no GPU fault -- a single device makes every arm of E vacuous; **section F**: the floor is per DEVICE, so a mixed pair is answered by its SLOWEST card -- each card measured alone, the floor derived between them, the pair asserted `transport_req=0.00 GiB` on EVERY device with `BELOW it` printed, plus three non-vacuity controls; a homogeneous pair SKIPS and never passes vacuously; **section G**: the tensor split's IN-PLACE consume -- 2 devices `-sm tensor` on a host-expert MoE with a PARTIAL arena, the default arm's `-lv 4` census must read `staged in-place: set=N served=M declined=0` with N,M > 0, `GGML_STAGE_META_INPLACE=0` must restore the drain (`set=0` plus the copy's own line), and in-place / drain / gather must read ONE text hash; a box whose fill is below the floor SKIPS it) plus `gate-host-pool.sh` and `gate-prefill-logits.sh` on a slow-link **and** a fast-link card |
| the host-expert pool: a fill/staging path, `expert_host_src()`, the cache's admission, the `-lme`/`--host-experts pool` placement, the loader's source registration, or the `MOE_HOST_POOL_PIN_FAULT` latch | `scripts/gate-host-pool.sh` (its `pinlate` arm is gated on the KLD, never on the text -- a mixed fault state is a ~1e-5 fp32 path, `INVARIANTS.md` r299) |
| the unified host allocator (`ggml-host-alloc.{cpp,h}`): the finite-`RLIMIT_MEMLOCK` preflight/fallback, a scope's backing choice, or `lock_extent`/`map_new_extent`/`ggml_host_alloc_pin` | `scripts/gate-host-alloc-mlock.sh` (gate 98) |
| the qwen4exp PLE graph-input gather scratch (`qwen4exp_host_scratch`, model-owned `ple_emb_scratch`) or a graph-input object that frees a DEVICE host allocation per ubatch | `scripts/gate-prefill-cpusys.sh` (gate 100) |
| the NemoChonk DFlash/DFlash2 target layer-input capture (`src/models/nemochonk.cpp` `build_trunk` taps) or a change that removes/moves `res->t_layer_inp` population | `scripts/gate-nemochonk-dflash2.sh` (gate 101: plain == DFlash2 device == DFlash2 host greedy text, extract_layers/5-layer buffer/feature-path census, acceptance > 0 on both paths, optional `PREFIX_BIN` pre-fix negative control, clean journal) |
| the offload decision for a host-expert routed MoE (`ggml_backend_cuda_device_offload_op`, `GGML_MOE_HOST_OFFLOAD`), i.e. which backend a `MUL_MAT_ID` whose expert bank is in the host tier runs on | `scripts/gate-host-pool.sh` **plus a short-prompt arm at the default `GGML_OP_OFFLOAD_MIN_BATCH`** (a <= 31-token prompt, `GGML_SCHED_DEBUG=2`: no `MUL_MAT_ID` node may be placed on the CPU).  The gate's own `-ub 1024`/6-token prompt never reaches the 17..31-token window, so it cannot see this class of regression -- `INVARIANTS.md` r305 items 1-2 |
| **upstream's two MoE-cache CLI options**, their handlers/help text, `MOE_EXPERT_CACHE_MIB_TOTAL`, the total -> per-device division (`resolve_total_locked`), the below-floor refusal, or the fit reserve that mirrors it | `scripts/gate-moe-cache-cli.sh` (gate 68, issue #494): the parse-time notices visible WITHOUT `-lv` and the share notice printing the CURRENT `GGML_OP_OFFLOAD_MIN_BATCH`; the translation line agreeing with each device's census budget on 1, 3 (`-sm layer`) and 2 (`-sm tensor`) devices; the shares summing to the total and clearing 2048 MiB/device; `0` disabling the cache; the environment winning; every text arm on one hash; `ids-neg`/`ids-neg-bisect` for the negative-id readback; and the **PRE-FIX build FAILING** the reporter's shape.  Also owes `check-gen-docs.sh` (an option's help changed) and `check-offline-tests.sh` (`test-arg-parser`), and a budget change selects the kernel set, so `gate-moe-residency-repro.sh` and `gate-prefill-logits.sh` on the host-expert shape |
| the MoE **weighted reduction**: `moe_weighted_reduction_f32*`, the fold's `fusion.red_dst` sum, `ggml_cuda_mwr_fold_serve_ok()`, the down-fold precedence, or `GGML_CUDA_MWR_EXACT` / `GGML_CUDA_MWR_FOLD_FIRST` | `scripts/gate-mwr-exact.sh` (the fold must equal the **fully unfused chain's** text and KLD, the census must show `FOLD == ASIDE` with `DECLINE 0`, and both kill switches must reproduce the pre-r324 build) **plus** `scripts/gate-host-pool.sh` -- the down fold is one of the gate-less `moe_cache_fusion_serve()` sites (MANIFESTS gates 37 + 21) |
| the FFN split granularity (`get_split_granularity`'s FFN branch), the `-of`/`--optional-features` tag table or handler, or `ffn_even_logged` (block 09) | `scripts/gate-ffn-even-split.sh` (default inert, the tag reaches `128 -> 64`/`320 / device`, the four spellings agree, an unknown tag is refused, and the 3-device arm is untouched) — and a release owes `gate-prefill-logits.sh` on the default, which must stay bit-identical (`MANIFESTS.md` 37) |
| the expert-cache ALIAS resolution (`alias_find_checked`, `table_t.sem`, the redirect's served/declined split), the take-over PROMISE (`taken_cpy`, `moe_cache_repair_copy`), or a fused launch's placement (`moe_cache_fusion_serve`) | `MOE_EXPERT_ALIAS_ROLE_CHECK=0` vs the default + `gate-prefill-logits.sh --ab "MOE_EXPERT_PREFILL_IN_PLACE=0"` + a **staged** census arm (`mixed_lanes=0` with the gate-less kinds in the staged column -- a flat staged config reads 0 on the pre-fix build too, so it is vacuous) (MANIFESTS gate 28) |
| a promise's LIFETIME (`moe_cache_pass_end`, when the CUDA backend ends a staging pass) or any of the four promise sites | `scripts/gate-moe-promise.sh` (MANIFESTS gate 34: a stale promise must repair nothing and a same-pass break must still repair, byte for byte) |
| a partial pinned-master MoE table's device-remap path, `devremap_cold_ok_locked` / `devremap_submirror_ok_locked` / `devremap_ok_locked`, the sub-mirror repair loop's pinned cold IDs, or `GGML_MOE_DEVREMAP` / `GGML_MOE_DEVREMAP_SUBMIRROR` default behaviour on a partial pinned master | `scripts/gate-moe-devremap-partial.sh` (gate 88, issue #653: default current-routing sub-mirror repair census, `SUBMIRROR=0` eager control, `DEVREMAP=0`/`COLD_UVA=0` text parity, optionally `PREFIX_BIN` pre-fix control) |
| a `-sm tensor` **segmented (fused) tensor upload**, the meta backend's synchronous splice, or the loader's `--load-mode none` chunked upload | `scripts/gate-meta-seg-drain.sh` |
| the expert-cache prefill transport: the staging/gather decision, the pre-staging `moe_cache_in_place` query, `moe_cache_get_table`'s identity branch, or a fused kernel that reads a routed expert table directly | `scripts/gate-prefill-logits.sh --ab "MOE_EXPERT_PREFILL_IN_PLACE=0"` on an **identity** arena (`-device 0,1,2 --sm tensor --ub 2048 --extra "-ncmoe 48"`, 35B-A3B Q8_0) must read KLD 0.000000, plus same-seed greedy text both arms and `gate-host-pool.sh` |
| the gather's own launch or its USED TEST (`moe_cache_gather_kernel`, `moe_cache_gather_host`, `MOE_GATHER_NSPLIT`, `MOE_GATHER_MASK`), or the used-expert **bitmap's allocation/memory type** (`gather_mask_get`, `gather_mask_malloc`, `MOE_GATHER_MASK_FINE`) | `scripts/gate-gather-mask.sh` (the bitmap must be allocated fine-grained and really serve gathers, the memory type and the used test must not move the text, and the scan arm must allocate nothing; negative-tested on the pre-fix build) **plus** `scripts/gate-prefill-logits.sh --ab "MOE_GATHER_MASK=0"` on a HOST-EXPERT shape (the A/B is exact-fallback, so it must read 0.000000), same-seed greedy text both arms, and `scripts/gate-host-pool.sh` -- a gather change sits on the fill transport (r345, issue #350) |
| the server's idle-slot parking / a memory type carrying a second cache | `scripts/gate-park-idle-slots.sh` |
| the prompt-cache **buffer pool or its accounting**: `take()`, `recycle()`, the make-room loop in `alloc()`, `update()`, `server_prompt_cache{_state,_data}::size()`/`capacity()` | `scripts/gate-cache-ram.sh` (`--cache-ram` must bound the bytes the cache RESERVES: every update reads `reserved <= limit`, no spare is handed out when it is more than 2x the state it will hold, the pool and the eviction path really ran, and the `LLAMA_SERVER_CACHE_REUSE=0` reference agrees; issue #482) |
| the graph-capture decision (`ggml_cuda_graph_is_multi_token()`, `GGML_CUDA_GRAPH_MAX_TOKENS`), the capture-time FA staging rule (`ggml_backend_cuda_context::capturing`), or the FA staging arena's growth | `scripts/gate-graph-replay-width.sh` (a repeating 16-row verify must capture **and** replay, the kill switch must capture no 9..16-row graph, the delivery default's census and text must be **identical**, and a 9..16-row pre-fill ubatch must be captured with the staging arena left alone) |
| the node budget (`graph_max_nodes()`), the scheduler's sizing, or a memory module that adds graph nodes/leafs (the KV rotation is the current case) | `scripts/gate-node-budget.sh` |
| the server's context-checkpoint or speculative-checkpoint path | `scripts/gate-ckpt-reuse.sh` / `scripts/gate-spec-ckpt-device.sh` |
| a state save/restore (`llama_io_*`, `state_stage_dev`) | `scripts/gate-state-pipe.sh` |
| an **embeddings** read — `llama_context::decode`'s embd row width, `embd_row`, `get_embeddings_ith()` / `output_reorder()`'s stride, the `/embedding` response row, or a model's `n_embd_out_impl` | `scripts/gate-embeddings.sh` (gate 61: the row width is what the GRAPH produced, not what the model declares — `qwen4exp`/`deepseek4` declare the WIDE nextn width, 8 192 vs 2 048 on Qwen4-35B-A3B — and the vector LENGTH against the loader's own `print_info n_embd` is the oracle, because an embeddings answer has no greedy text to hash; the pre-fix build fails it 2/2) |
| the recurrent snapshot/rollback bookkeeping — `find_slot()`'s re-order, `seq_rm()`'s `rs_max` bound, `rs_idx`, or `build_rs`'s `s_copy_extra` relocation | `scripts/check-offline-tests.sh` (gate 49: `test-recurrent-state-depth` Phase C is the only oracle — it compares a rolled-back moved cell's replayed logits against the no-move arm) **plus** the same test on a multi-device `-sm tensor` arm, because a coherence run never rolls back and a CPU-only arm does not cover the split graph (r412).  The bound and the relocation are ONE contract: change either and both arms are owed |
| the recurrent-state **graph** — which nodes `build_rs` emits (the `rs_z` fill, the move, the extra-state copy) or a recurrent graph input's `set_input` fill | `scripts/gate-rs-empty-copy.sh` (gate 59: the node count must drop on the reserve **and** the in-place decode graph, five arms must read one text across `LLAMA_RS_KEEP_EMPTY_COPY`, and a null-buffer `set_input` abort is the class's crash oracle — an input no node consumes is never allocated), r457 / issue #418 |
| the verify-batch alignment / a multi-slot draft width | `scripts/gate-spec-align.sh` / `scripts/gate-spec-width-band.sh` |
| the context constructor's `ctx_other` adoption rule, or anything that gives a DRAFT context a `ctx_other` (an external shared-NextN MTP head is its own GGUF and its own model object) | `scripts/gate-draft-ctx.sh` (the head must load, keep its own cache, and not move the target's text; a same-model `ctx_other` keeps block 17's shared view) | **[BETA ONLY since r352 — block 17 is withdrawn, and its artifact is frozen in `archive/work/prefill-decode-arms/artifact-r382/`]**
| the chunked-GDN prefill threshold (`GDN_CHUNKED_MIN_TOKENS`), `n_rs_batch`'s use as a kernel input, or a speculator's draft width | `scripts/gate-spec-gdn-split.sh` |
| the MTP target h-rows path (`LLAMA_MTP_DEV_ROWS`, default device ingest since r473), the `h_nextn` device buffer, `llama_set_ctx_state_src`, the draft catch-up ingest's state feed, or the ingest barrier (`LLAMA_MTP_INGEST_SYNC`, r476) | `scripts/gate-mtp-dev-rows.sh` **plus** `scripts/gate-moe-residency-repro.sh` (its `rows-host` arm grades `LLAMA_MTP_DEV_ROWS=0` directly; `LLAMA_MTP_INGEST_SYNC=0` must make that arm FAIL -- the barrier is what makes the host feed reproducible) |
| the qwen4exp MTP head's hidden-state norm (`graph_mtp`'s `mtp_hnorm`), or `LLAMA_MTP_HNORM_GROUPED`'s default | `scripts/gate-mtp-hnorm.sh` (gate 61: the default must be the grouped form, the kill switch must restore upstream's whole-width form, the target text must be identical across `--spec-type none`, the default and the kill switch, and the two forms' draft acceptance must differ — the choice is draft-side, so no text arm can see it and acceptance is the only oracle).  Which form a HEAD prefers is what the four-axis protocol measures; neither form is a fix) |
| a qwen4exp hyper-connection op, chain or matcher, or a `hc-mix.cu` kernel/dispatch decision | `scripts/gate-hc-fusions.sh MODEL.gguf` (its HARD arms are the fusion-equivalence claim; since r432 it also runs the up-kernel **census** arms -- every up kernel is bit-identical, so `GGML_CUDA_HC_UP_CENSUS=1` plus its `GGML_CUDA_HC_UP_PRELOAD=0` control is the only oracle for the dispatch decision), plus `test-backend-ops -o HC_MIX -o HC_COMBINE -o HC_COMBINE_MIX` at the model's own shape (`hc_lr` 320 **and** 256) |
| the **BF16** hc mixer's low-rank admission (`GGML_OP_HC_MIX` with BF16 `hc_*` weights), the PLE conv fold (`ple_conv_check`, `from_concat`, `GGML_CUDA_PLE_CONV_MIN_T`), the shared-expert gate folded into the combine + mix, or the merged `ssm_beta_alpha` gate/beta fold (blocks `0010`/`0012`/`0011`) | `scripts/gate-ple-conv.sh` (gate 57: `PLE_CONV_DIRECT` on the fused arm and NOT on `GGML_CUDA_DISABLE_CONV_FUSION=1`, 3 repeats per arm on 1 and 2+ devices, and both r441 switches inert), `scripts/gate-hc-fusions.sh` on **both** hc classes (the `up=bf16-lowrank256` / `up=bf16-band320` census lines and the `hc_shexp_fold` section), `scripts/gate-gdn-epi.sh` on a merged-`ssm_beta_alpha` model (its `merged` arm) + `test-fusion-gate-beta-multiseq`, then `gate-lora-fusion.sh`, `gate-fusion-alias-copy.sh`, `gate-prefill-logits.sh` (`--ub 1`, `--ub 4`, canonical), `test-backend-ops -o HC_MIX -o HC_COMBINE_MIX`, and `check-shlib-symbols.sh` -- every fold reproduces its chain, so the census is the oracle, not the text |
| the layer split's PLACEMENT — `llama_model::layer_weights()`, `n_layer_weights()`, the `load_tensors()` `dev_layer`/`dev_output` mapping, or `llama_model_n_layer_weights()` | `scripts/gate-loop-layer-split.sh` (gate 55) on a model whose arch repeats layers (inkling2_loop, nanbeige, metis16), **two** devices: every looped cache slot must sit on the device that holds the weights it reads, the smaller card must carry >= 25 % of the larger one's model bytes, the fused-op probe must print NO cross-device Flash-Attention warning, `-ngl 13` must read `offloaded 13/25`, and the `-ts` spelling of the default partition must read the same text across N repeats; the `LLAMA_LAYER_WEIGHTS=0` arm is the positive control.  A repeat-layer arch's `-ngl`/`-tensor-split`/`--fit`/`-ncmoe` all count WEIGHT layers (issue #420, `INVARIANTS.md` r427) |
| the MMB HC16 producer slot / `GGML_CUDA_MMB_HC16` / the qwen4exp hc-gate MMB dispatch | `scripts/gate-mmb-hc16.sh` (default coherent, `=1` must reproduce the long-prefill run of one character; RDNA3_5-only, refuses other arches) |
| a ROCm line / its hipBLASLt, or anything that quotes §44's pin | `scripts/check-hipblaslt-lottery.sh` (a **check**, one verdict per line, no pass/fail on `EXPOSED`) |
| a GDN gate/beta chain fusion (the mmvf launch, the ksplit epilogue, its memory rule) or the concat reorder's `GGML_CUDA_FUSE_GDN_EPI` branch | `scripts/gate-gdn-epi.sh` (+ `tests/test-fusion-gate-beta-multiseq`) |
| a TQ1_0 / TQ2_0 kernel, the TQ fusor (`ggml_cuda_tq_try_fuse`), the TQ `graph_optimize` reorder, or the TQ branch of `supports_op` | `scripts/gate-tq.sh` (the op oracle's NMSE must read exactly 0 — a fused accumulation is invisible to every text arm — plus the three-arm text identity, the census and the neutrality hash), and because the fusor sits in block 10's dispatcher also `gate-lora-fusion.sh` + `gate-prefill-logits.sh` |
| the narrow-row norm fusion (`norm-gated.cu`), its alloc-dep registration, or a new fusion that pre-dispatches a node | `scripts/gate-norm-rows-alias.sh` |
| the Inkling 2 decode fusions or their kernels (block `0011`: `depth_mix_pre_f32`, the loop controller's message view, the `FILL`+`PAD` kernel), the RDNA3_0 two-rows-per-block / row-concat-evenness rule, or the gfx1100 wave-band pad and its call site (blocks `0003`/`0001`) | `scripts/gate-inkling-decode.sh` (one text across the five switches, every census firing and suppressed by its own switch, the non-Inkling control inert, the op oracle vs CPU, and the RDNA3_0 items asserted **both ways** — a gfx1100 box must fire them, any other arch must not; a 24 GiB card needs a sub-Q8 Inkling file, because with Q8_0 the dense stack is one row-concat launch and neither item can fire) |

| the host PLE gather's `madvise(MADV_WILLNEED)` marks (qwen4exp `llm_graph_input_ple::set_input`), the reclaim reset (`ple_reclaim_count`), or the 4096-row prompt/decode cut | `scripts/gate-ple-advise-once.sh` (gate 52: the marks are used at all on a host-resident table, the reclaim reset is live, `LLAMA_PLE_ADVISE_ONCE=0` restores the per-row path at >= 1.25x the calls, and a sub-4096-row arm is inert -- one text per prompt pair) |
| the hc base copy, `bf16_src1_cache_put()`, or the device `pool_stack` | `scripts/gate-hc-base-copy.sh` |
| the fusion-window range check (`ggml_cuda_check_fusion_memory_ranges()`), a fusion's out-node set, or a host-expert scheduler copy | `scripts/gate-fusion-alias-copy.sh` |
| a fusion's READER COUNT (`ggml_cuda_find_mul_q8_1_matmul`, `ggml_cuda_should_fuse_mul_q8_1`, `ggml_cuda_count_uses`) or anything that makes another node read a fused intermediate (a LoRA, a second consumer) | `scripts/gate-lora-fusion.sh` (MANIFESTS gate 1b: a synthetic adapter's delta must survive the fused chain, and a LoRA-free graph must keep every fusion decision) |
| a fused-op PROBE (`resolve_fused_ops()`), a `cparams.auto_*` / `fused_*` enable decision, or a probe descriptor | `scripts/gate-fused-probe-splits.sh` (a probe that cannot verify an op must disable it and must SAY how it verified, so a bare `enabled` fails; the rows form must never be PLACED ON THE CPU and `splits` is bounded by the LAYOUT, never text -- `--fixture-only` is the cheap class-wide arm; since r358 an AMD MMA kernel reads the rows form, so `enabled` itself is the correct verdict on an RDNA box and `KVROWS_EXPECT` pins the box) |
| the kv_rows (unified-KV row list) FA path -- **opt-in since r359 (`LLAMA_KV_ROWS_DISABLE=0`), a measured loss on RDNA at every shape: do not re-enable it by default** (`INVARIANTS.md` r359, issue #365): `ggml_cuda_get_best_fattn_kernel`'s `kv_rows` branch, a native K/V loader's `indices` arm, `ggml_cuda_fattn_band_wmma_applies()` / the band fetch-ahead predicate, or the packed fully-masked-group bitmap's column count | `scripts/gate-fused-probe-splits.sh` **plus** a `--kv-unified` two-slot arm (`LLAMA_KV_ROWS_DISABLE=1` as the control: a slot's answer must not move when another slot holds a long context) and the `GGML_CUDA_FA_KV_NATIVE=0` A/B on a q8_0 and a bf16 cache (native and staged must read one text) |
| a grid-stall pad call site, or `ggml_cuda_grid_stall_pad()` itself | `scripts/gate-grid-stall-pad.sh` |
| the MTP draft KV window (block 14 Goal C) | `scripts/gate-spec-draft-window.sh` |
| a drafter's own KV cache: the DFlash/MTP prompt-ingest tail, a restored draft checkpoint, or anything that decides which rows a draft ingests | `scripts/gate-spec-reuse-window.sh` |
| the KV window/region provider, the attendance pool, `is_streaming()` or the sparse decode arm (block 14) | `scripts/gate-kv-residency.sh` |
| a speculator ON the two-arm server: the decode arm's batch composition or width, `common_speculative_add_target_ctx()`, the MTP per-batch target-context read, the draft ingest's `arms_quiet` bracket, `spec_slot_reset()`, `accept_draft_round()`, or the arms+draft reserve sum (block 17) | `scripts/gate-arms-spec.sh` (a **three-way cold** text claim -- `pair+draft-mtp` == `pair+none` == `single+draft-mtp` -- plus non-vacuity, the adaptive controller, the MTP four axes on the pair and a concurrency arm; every arm pins `LLAMA_SERVER_PARK_IDLE_SLOTS=0` or the two servers place the next sequence at different cells and a near-tie flips, `GREEDY-PURITY.md` §107) | **[BETA ONLY since r352 — block 17 is withdrawn, and its artifact is frozen in `archive/work/prefill-decode-arms/artifact-r382/`]**
| the tile FA launcher's decode/verify KV split (`parallel_blocks`), the band's own fixup period `P` (`ggml_cuda_fattn_band_wmma_split`), the band predicates, the KV extent/padding (`get_n_kv`, `LLAMA_KV_N_PAD_*`) or a speculator's verify-batch composition | `scripts/gate-spec-purity.sh` (plain == draft-mtp on q8_0 and bf16 at 3-device `-sm tensor`, plus the width probe's 256-cell-boundary arm; `--control` proves the pre-fix split diverges) |
| the GDN conv fold's **replay CONCAT** form (a `CONCAT` followed directly by its `SSM_CONV`), its **`x` as a row view** of a merged qkv+z projection, or the **batched pending-input gathers** (`ggml_cuda_get_rows_batch_try_fuse`, `k_get_rows_batch_f32`) | same-seed greedy text on a GDN replay shape that **reaches** it (an MTP/`ngram-mod` arm with `n_rs_seq > 0` for the replay CONCAT; a merged-qkvz model for the row view) plus the `GGML_CUDA_FUSE_TRACE` / `GGML_CUDA_CONV_DEBUG` censuses, the `GGML_CUDA_GDN_CONV_REPLAY=0` / `GGML_CUDA_FUSE_GET_ROWS_BATCH=0` arms (which must restore the stock text **and** the stock launch census), `gate-prefill-logits.sh --ab "GGML_CUDA_DISABLE_FUSION=1"` at `--ub 1` **and** `--ub 4` and on the merged-qkvz 3-device `tensor` point, and `test-logits-width-probe` at P>=4096 |
| a GDN fold's own matcher (`gdn_conv_norm_match`, which layouts a fold accepts) or the conv-state gather deferral (`gdn_deferred_gathers`, `ggml_cuda_gdn_conv_gather_deferrable`) | `test-logits-width-probe` with `KV=q8_0` at `P=3584` and `P>=4096` on a dense and a MoE GDN model, plus a matcher **census**: a decision change moves no hash, so the arm is vacuous unless it shows the refusal (`deferred=1 base=overlap_state`) before and the fold after |
| the Meta backend's **view slot** — `ggml_backend_meta_set_view_slot`, `meta_bind_view_slot`, the per-context slot pair, or any path that builds/reserves/resolves a graph in a context that shares a Meta buffer (block 16) | `scripts/gate-meta-slot.sh` (a target + an in-model MTP draft on a merged-layout hc GGUF, 2 devices `-sm tensor`: `plain` == `draft-mtp` == the `LLAMA_FUSED_HC_MIX=0` chain, and the pre-fix role slot must diverge — the gate refuses a vacuous file/runtime) |
| the Meta split-state cache: the warm walk, a cache version, the resolve step or `calculate_split_state` (block 09) | `scripts/gate-seqpar.sh` plus the `-sm tensor` arms of `scripts/gate-host-pool.sh` and `scripts/gate-prefill-logits.sh`, and identical `-sm tensor` text against the previous build |
| the `--load-mode mlock`/`mmap+mlock` pin, `llama_mlock` itself, or where an `-lme` hole is placed | `scripts/gate-host-read-transport.sh` (its `mlock-hole` / `mlock-nohole` arms) |
| the GTT store, its residency/eviction, the fill transport, the prefill stream/IN-PLACE band, the admission ladder, the lock/budget policy, the shape decision or the weights-vs-resident fit arithmetic (block 15) | `scripts/gate-uma-experts.sh` (its `inplace` and `pfcp` arms; `lazyon`/`lazyoff` grade the resident-vs-file arithmetic on a PLE model, and `off` grades the kill switch's ordering), `scripts/gate-prefill-server-slots.sh` (two slots: one decoding while the other prefills), plus `scripts/gate-prefill-logits.sh` and (discrete) `scripts/gate-host-pool.sh` |
| the allocator's in-place rule (`ggml_op_can_inplace`, which parent's memory a node may take) | `scripts/gate-glu-inplace.sh` (the unit leg plus the compute-buffer saving and ON/OFF text), plus the whole-set build (an early block's breakage surfaces at the tip) |
| the exact top-k fast path, its penalty arm, the `llama_sampler_penalties_get_*()` accessors or the fast path's census/self-check | `scripts/gate-fast-topk-penalties.sh` (the `GGML_LF_FAST_TOPK=0` full-vocabulary arm is the text oracle, so a penalised profile's text must match it byte for byte; the census is the non-vacuity check -- two arms that both fell back read identical text, which is why the arm is unreadable without it) |
| the qwen4exp derived indexer pool or the fused indexer score: `indexer_fill_kernel`, `indexer_score_kernel`'s rotation, `indexer_score_rope_yarn()`, the `ggml_compute_forward_indexer_fill` CPU reference, or anything that moves the pool's rows | `test-backend-ops -o INDEXER_FILL` (its `vs_chain=1` cases are a whole-graph `sub(fill, get_rows -> mean -> rms_norm -> mul -> rope_multi)` at a 5e-8 sub-1-ULP limit on ROCm/CUDA, so they must read `err = 0`; the CPU reference must pass them too, 22/22 each) **plus** `scripts/gate-prefill-logits.sh --ab "LLAMA_QSA_PREFILL_POOL=0" --candidate-env "LLAMA_QSA_PREFILL_POOL=1"` on Qwen4-35B-A3B, which must read 0.000000 / 100 %.  No text arm can see this class (`INVARIANTS.md` r462 item 2) |
| a packed `qsa3` pack kernel (`qsa3_pack_{keys,values}_{f16,bf16,q8_0}_kernel`), or the packed input the model hands the qsa3 attention | `test-backend-ops -o FLASH_ATTN_QSA`: the cases attach the NATURAL `[D, n_head_kv, n_kv, 1]` K/V view for F16/BF16/Q8_0 so each pack kernel is reached (a `BF16 -> F32 -> F16` graph cast reaches the F16 pack only); 33/33, with `GGML_CUDA_QSA3=0` reading 25/25 as the non-vacuity check |
| the delivery set itself (**a changed patch artifact**: a regenerated or edited `patches/*.patch`, `rdna-boosts-all.patch`, a re-cut `release.json`, a re-cut `optional/*/*.patch`) | `scripts/validate-set.sh` |
| the per-context cuBLAS residency: `cublas_handle()`'s workspace size, `GGML_CUDA_CUBLAS_WS_MIB`, `GGML_CUDA_ROCBLAS_DEVMEM_MIB`, the `ROCBLAS_DEVICE_MEMORY_SIZE` export in `ggml_cuda_init()`, or a new allocation on the path to the first GEMM of a context | `scripts/gate-cublas-residency.sh` (gate 66): the DEFAULT arm's `-lv 4` census must read `workspace 8.0 MiB` / `rocBLAS device memory 8 MiB` per context, the pre-r496 CONTROL arm must cost `>= 40 MiB` more (non-vacuity), the kill-switch arm must report `0.0`/`0` and take at least the control's bytes, one greedy text across all three arms, and the cublas-heavy vision encode within 5 % -- **plus a halo arm**, because an APU's GTT path must be unmoved (its slab census reads `slab=0 mapped=0.0 outside_max=0.0` in every arm and its context-exit `free` moves by exactly the saving).  A residency change is also a NUMERICS question, not only a memory one: a workspace size can select a different Tensile/split-K kernel, so a `gate-prefill-logits.sh` point that REACHES the library is owed (`INVARIANTS.md` r496) |
| a recut that changes a hub header (`ggml.h`, `ggml-backend.h`, `llama.h`, `common.cuh`, `fattn-mma-f16.cuh`, `common/common.h`, `mm.cuh`, ...) | `scripts/check-hub-header-churn.py` (validate-set check 13): a comment/whitespace-only change FAILS; move delivery-only declarations to a narrow header included only by their call sites instead (`INVARIANTS.md` r571, r593) |
| only a file a check READS, with no patch artifact changed (`patches/README.md`, `CONTRIBUTORS.md`) | `scripts/check-credit.sh` (the set run is **not** owed: nothing it hashes or applies moved) |
| only `patches/FILE-SET-RETIREMENTS.tsv` | `scripts/check-rung-file-sets.py` on a clone that carries the previous release (the set run is not owed) |
| **this repo's own records and reference docs only** (`WORKLOG.md`, `archive/worklog/`, `TODO.md`, `INVARIANTS.md`, `GREEDY-PURITY.md`, `ENVIRONMENT.md`, `DIAGNOSTIC.md`, `benchmarks/`, `archive/docs/`, `archive/work/`, `wip/` prose, `README.md`, `CONTAINERS.md`, `NOTICE`) | **none** — no patch is touched and nothing is built, so neither the coherence gate nor `scripts/validate-set.sh` is owed (the exemption and its boundary are stated in *Verify* above).  `patches/README.md` and `CONTRIBUTORS.md` are **not** docs but owe only `scripts/check-credit.sh`, and `release.json`, `scripts/`, `optional/`, `beta/`, `prompts/`, `utilities/`, `third_party/` and `.github/` are **not** docs |
| the load-time model scan (block `0018`): the GGUF scan (`gguf_init_from_file_scan`, the tail/padding/metadata rules or a `GGUF_SCAN_*` constant), the template scan (`common_chat_templates_init`, a pattern, one of the six shapes, the trigger/prose rules, the refusing/warning split), the trust list, or either scan's default or switch | `scripts/gate-model-scan.sh` (gate 64): the fixtures and the shipped templates, the DEFAULT silent (both halves are opt-in since r472), each switch's own `-lv 4` census, one greedy hash across both scans off and both on, the crafted template plus an appended payload each refused with its escape working, an agentic retry hint from the user LOADING with its WARN, and `--chat-template-trust` pinning exactly the bytes it names.  Plus the corpus arm (118/121 local GGUFs parse, 0 findings) and the template corpus (103 unique templates) because a new rule's failure mode is a LEGITIMATE model that will not load |
| a runtime policy that replaces an upstream one (a diagnostic upstream's tests assert on, a configuration upstream accepts and the delivery refuses), or an option added/reordered in `common/arg.cpp` | `scripts/check-offline-tests.sh` (gate 49): the default set on a CPU-only test build, then upstream's own `ctest` -- the delivery's four tests are never exempt (`test-kv-cache`, `test-fp8-kv`, `test-arg-parser`, `test-llama-context`) |
| an **optional** artifact (`optional/*/01xx-*.patch`) — a re-cut, or a block amendment that touches a file it patches | `scripts/gate-optional-build.sh` (gate 47: the cumulative optional tree must **build**, which check 8 cannot see — issue #371; it is **one BUILD, never a second gate ladder** — it is model-free and owns its own build dir, so run it beside the *text/mechanism* arms and never beside a timing arm) plus `validate-set.sh` and the artifact's own gate (`gate-mixed-kv.sh`) on that build |
| a re-cut patch set / a re-base rung (any block that lands fewer files than the patch it replaces) | `scripts/check-rung-file-sets.py` (`--rung NNNN --new-chain ~/llama.cpp --new-base <sha>` per rung, then the whole set; a deliberate retirement goes in `patches/FILE-SET-RETIREMENTS.tsv`), then `scripts/validate-set.sh` |
| the per-arch backend split: `GGML_CUDA_DEVICE_ARCHES`, `ggml_cuda_device_served()`, the HIP `ggml_backend_score()` export, `ggml_backend_load_all_variants()`, the Dockerfile's arch list / per-arch library loop, or **the collective module's architecture coverage** (`ROCM_DOCKER_ARCH`, the `/app/lib` and `/app/full` copies, `--arch`) | `scripts/gate-arch-variants.sh` (match-only, mixed libraries, **foreign-only non-vacuity**, the plain-name fallback, and the two-served-library arm whose device names must be unique and selectable; its union arm needs a mixed-arch box and is never PASSed without one) **plus, for the module's coverage, `scripts/build-containers.sh --check-module` (no image build) and `--verify-only`, which reads the published `/app/libggml-multi-ar.so` and grades it against the image's own arch label** -- r463 and r467 each shipped a one-architecture module and no tag query saw it |
| a conditional-compilation guard (`#if defined(GGML_USE_VMM)`, a backend/config `#if`), or a function a header declares for EVERY configuration | `scripts/check-shlib-symbols.sh` on the `all` build, **plus a build of the OTHER configuration** (`GGML_HIP_NO_VMM=ON` and `GGML_HIP_RCCL=OFF`, the two configurations the delivery has shipped a break in: r462/issue #459 was a `GGML_USE_NCCL`-only definition with unguarded callers, and `GGML_HIP_RCCL=OFF` is the option's DEFAULT, so a supported configuration nobody builds is where this class hides).  An ASYMMETRIC guard fails one of those two instruments; a SYMMETRIC one compiles out of both configurations and only the second build (or a review of the guard) can see it — `MANIFESTS.md` gate 40 |
| a change **wholly inside a platform guard this repo does not validate** (e.g. `#ifdef _WIN32`: a WDDM-only fix) | **there is no gate, and a green one is coverage of nothing** — a Linux gate, text hash or op matrix cannot see a compiled-out line, so quoting one as evidence is the error.  The instrument is the preprocessor: `clang -E` the TU before and after, **in both passes** (`+ -Xclang -fcuda-is-device`), mask the file name and the integer in `ggml_abort(...)`/`ggml_cuda_error(...)`, and require a **byte-equal** token stream (only `__LINE__` may move — the object's `.text` differing solely in `movl $0xNNN` immediates confirms it).  Then compile the branch itself with `-D_WIN32 -U__linux__ -fsyntax-only` (0 errors, 0 diagnostics from the file), keep the coherence arms identical across the two trees, and record the contributor's own-platform arms **as theirs** — the r466 item-5 evidence model, never a gap discovered late (`INVARIANTS.md` r479 item 4) |
| an RDNA3_0 **build-time escape** (`-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2`, `-DGGML_HIP_FA_RDNA3_Q256_REG`, `-DGGML_HIP_RDNA3_IQ4NL_SCALAR`), the kernel each one restores, or the option→define wiring in `ggml/CMakeLists.txt` / `ggml/src/ggml-hip/CMakeLists.txt` | `scripts/gate-rdna3-text-escapes.sh` (gate 50): `--arm default` on every release (a cached `-D...=ON` silently ships the older arithmetic), the escape's own `--arm` plus `--ab` against a default build on the prompt that reaches the changed kernel — the escape must MOVE the text, or the define never reached the compiler — and `test-backend-ops` at `MUL_MAT type_a=q5_K` / `FLASH_ATTN_EXT hsk=256` / `FLASH_ATTN_EXT type_K=iq4_nl` |
| a **`supports_op` / `offload_op` / `supports_buft` NARROWING** — a probe that now rejects a type, a buft, an op form or a case it used to accept (a re-base's own upstream commit included) | a **model LOAD**, not `test-backend-ops`: that test builds its own tensors, so it cannot see a weight that now has no buffer. One `llama-cli -m <a model whose weight type/op form the narrowing now rejects> -n 1 --single-turn` (a load plus one token, seconds), plus `GGML_SCHED_DEBUG=2` when the question is *which backend* a node landed on. This is a **CAPABILITY** change: its oracle is a load / a graph placement, and a green `supports_op` or a green op matrix is not evidence about it (`TODO` #449 — HOP-6 narrowed the `SSM_CONV` probe past the F16 `ple_conv1d` weight and Qwen4-35B-A3B stopped loading until the placement hint was fixed, unseen by every ladder arm) |
| anything (before a tag) | the whole set's `all` build at the tip + `scripts/check-gpu-faults.sh` (the per-block walker is a bisect tool, not a gate) | + `scripts/check-shlib-symbols.sh` |

Each gate's *why*, its arms and its pass criteria are in `MANIFESTS.md` and the gate's own header; a gate
that another change makes vacuous (a switch that another fusion owns at that width, an arm the config
cannot reach) is called out there too — do not "simplify" a gate to the arm that passes.

### Regenerate the patches (after a fork change)

`scripts/make-patches.sh` (defaults read from `release.json`) `git format-patch --start-number 0`s the block
commits (block 00 keeps prefix `0000`; `git diff <base>..<tip>` yields `rdna-boosts-all.patch`). Always
regenerate from a canonical fork rebuilt at `release.json.base` via `scripts/apply-all.sh`: the working
`~/llama.cpp` branch is not the canonical chain, and a raw range there can export upstream commits. Then
`scripts/make-release.sh` (refreshes `release.json`; the `.tip` is the value `scripts/fork-refresh.sh`
prints after a re-cut) and re-verify with `scripts/validate-set.sh`.

**Folding a campaign/amendment into existing blocks is a DIFFERENT operation from a re-cut (r685 lesson).**
Use `scripts/fold-into-blocks.py` to fold a campaign/review tip into the previous release's block chain: it
keeps every old rung tree and all untouched rung ownership byte-for-byte, replaces only the changed files at
their owning block (default: the LAST old block that touches the file; `--owner PATH=NNNN` for a file no old
block touches or to defer a consumer past a later symbol introduction), and refuses an owner earlier than the
last old block that touches a file.  Do **not** use `scripts/recut-chain.py` for this: it re-derives ownership
for the whole chain and its repair passes are not idempotent on an already-recuted chain -- at r685 it
redistributed untouched files and read 104 unbalanced / 44 closure, while the last-touch fold gave the same
tree with r684's 73 / 17 in seconds.  `--fix-whitespace` strips trailing spaces/tabs on folded lines; then run
`check-patch-whitespace.sh`, `check-block-syntax.py`, `check-block-closure.py`,
`check-rung-file-sets.py` (a preserving fold should read 0 unexplained / 0 moved and need no
`FILE-SET-RETIREMENTS.tsv` churn rows) and `validate-set.sh`.  Use `recut-chain.py` only for a re-base or
restructure where the chain's rung ownership itself must be re-derived.

**A re-cut is when the file-set reconciliation earns its keep** (`scripts/check-rung-file-sets.py`, gate 38):
it compares every block against the block it replaces and fails on a file/`#define`/env var/option/block the
previous release carried and this one does not.  Run it per rung *while* porting (`--rung NNNN --new-chain
~/llama.cpp --new-base <sha>`) so a lost file is a five-minute fix, and on the whole set before the tag.  A
**deliberate** disappearance (upstream absorbed it, a file retired with a named replacement, a block
renumbered) is a decision row in `patches/FILE-SET-RETIREMENTS.tsv` with a reason — read by the check, and
scoped to the transition it was decided in.

### Build the fork

```bash
cd ~/llama.cpp && ~/bin/build-llama-rocm          # default BUILD_DIR=build-rocm, ROCm 10.2.0
# fast loop: cmake --build build-rocm --target llama-cli llama-bench -j 16
# runtime libs: the build's RUNPATH names them (/opt/rocm-10.2.0-gfx120X/lib).  Do NOT put another
# ROCm install in LD_LIBRARY_PATH: it is searched before RUNPATH, so a 10.2 build then loads 10.1's
# libraries (hipBLASLt 1.4 = the per-start solution container) and every fresh-process comparison becomes
# a coin flip -- INVARIANTS.md r359-wip.  scripts/rocmlib.sh resolves the right dir from the build.
```

`~/bin/build-llama-rocm` is the canonical tree (`build-rocm`); `~/bin/build-llama-rocm-714` is the older
ROCm 7.14 one (`build-rocm-714`) and is only for a 7.14-specific check. **Never pass
`EXTRA_CMAKE_FLAGS="-DCMAKE_HIP_FLAGS=…"`** — both scripts inject a joined `-isystem<rocm>/include` there
and abort the configure if it does not reach the HIP compile line (the include-order guard; without it HIP
headers silently resolve from Fedora's ROCm 7.1). ccache is on by default (`clean` wipes the build dir,
which is free); give it room (`ccache --max-size=30G`, 60G if the disk allows) or a per-block ladder
thrashes. Do **not** outline the FA loader (measured 1.5-2.5 % prefill loss) — that is the sanctioned answer
to "the build is slow" (`archive/work/build-time-regression/`).

Keep every arm in **one** long-lived source path (`scripts/scratch-tree.sh` switches states inside it) —
ccache keys on the absolute path, so a new worktree is a full cold build (5-6 min) while a fresh build dir
at the same path is ~9 s.  Give ccache room (`ccache --max-size=30G`, 60G if the disk allows).

**There is NO per-block build requirement (r332, the maintainer's decision of 2026-11-21).**  A block is a
**layer** on the blocks before it and is never expected to apply or build alone; the artifact is the applied
**set**, and the gate is **one build of the whole set** (`~/bin/build-llama-rocm`, the `all` profile —
measured 6-10 min cold, ~10 s warm).  `scripts/gate-per-block-build.sh` still exists, because it is the right
tool for exactly one job — localising *which* block introduced a breakage (`--changed-from <previous release
tip>` builds only the blocks whose delta moved, plus the tip) — and it is **not** a release gate and not a
per-push step.  The retired rule (r2: "every block commit builds the `all` target on its own") cost 35-55 min
per re-base and weeks of wall time over the project's life, and it never covered the failure it was credited
with: a block that is uncompilable *in the applied set* is caught by the set build (the thing a consumer
compiles), and a file a re-base silently dropped is caught by the file-set reconciliation
(`scripts/check-rung-file-sets.py`, gate 38, `TODO` #358 done — run it **per rung** while climbing the ladder),
not by any build.  `INVARIANTS.md` r332/r341, `WORKLOG.md` 261121.011/261121.022.

### Build the release container images (worker by default)

**The ROCm images are built and pushed off-host** by the worker watcher (`scripts/container-watch.sh` on
`radiance`), which polls for the new release tag and runs that tag's `scripts/build-containers.sh --push
--prune` there.  **The published line is ROCm 10.2 ONLY** (the maintainer's ruling, 2026-12-02: 7.14.1 is
retired from the release so a cold builder pays one line instead of two; `--rocm 7.14.1` still builds it on
request). So **after pushing a tag nothing else is needed** (the worker picks it up within ~10
minutes), and **do not run the full two-line image build on the primary box during a release** — it pins
every core for tens of minutes. This is the *image* build only; the normal source build and the release
gates stay on the primary box. A fast smoke: `scripts/build-containers.sh --arch gfx1201` (no `--push`; the default and only published
target is `full`). Worker one-time setup, the build args, `--prepare-only`, the prune rules
(prune only what was just built, never the base images or the ccache) and the GHCR retention
(`scripts/cleanup-ghcr.py`, 7-day window, current tags always kept) are in [`CONTAINERS.md`](CONTAINERS.md).

## What NOT to do

- Do not point a **large artifact** at `/tmp` — it is **tmpfs** on every box here (46 GiB of RAM, shared with the
  model's page cache).  A prefill-logit base is 1-5 GiB and its control is another, a `--kl-divergence-base`
  is ~0.6 GiB per 1024 scored tokens, so those go to `~/.cache/rdna-boosts/gates` (the gate's default) and
  `gate-prefill-logits.sh` now REFUSES a base that resolves onto tmpfs (`ALLOW_TMPFS_BASE=1` overrides).
- Do not `git apply` the concatenated block series (drops hunks); use `scripts/apply-all.sh`.
- Do not hand-edit the committed patches as a permanent drift fix — regenerate and re-verify.
- Do not mix the historical `baseline/*` branches or `block/*` tags with the current `patches/`.
- Do not push anything from the `~/llama.cpp` checkout except the release-time `rdna-boosts` refresh
  to the personal fork (see the Pushing policy). Never push to upstream `ggml-org/llama.cpp`.
- Do not present old docs as current: `MANIFESTS.md`/`BASELINE.md` are contracts, their dated history
  is in `archive/docs/`; current claims are their current-state headers + `patches/README.md` +
  `release.json` + the top of `WORKLOG.md`.
- Do not add new WIP experiments to the delivery set, and **never apply anything from `wip/`** or
  `archive/work/` unless the user explicitly asks for that specific item.

## Editing the docs

The docs have a freshness problem by design: historical records are kept, and the CURRENT state lives in the
current-state headers (`patches/README.md`, `README.md`, `MANIFESTS.md`, `BASELINE.md`, `INVARIANTS.md`,
`release.json`) plus the top of `WORKLOG.md`. When you change the delivery, update those headers and add a new
dated entry at the top of `WORKLOG.md` (and roll the previous day over when the day turns) — never edit dated
validation records in place.

**Three of the files the delivery ships are GENERATED** (`tools/cli/README.md`, `tools/completion/README.md`,
`tools/server/README.md`, from `llama-gen-docs` + `common/arg.cpp`).  A block that adds or changes an option owes a
regeneration, folded into the last OFFICIAL block that touches `common/arg.cpp` — never into the temporary `0300`,
which is dropped.  `scripts/check-gen-docs.sh` is the check (release gates, `MANIFESTS.md`); why it exists is
`INVARIANTS.md` r329.

**Each top-level doc has one job — keep it that way.**  `README.md` describes the *set* (what it is, how to
apply it, what a consumer needs); `MANIFESTS.md` is the apply order + verification contract; `BASELINE.md` is
provenance + the drift policy; `GREEDY-PURITY.md` is the rulebook (claim, rule, numbers per `§N`, with the
narratives in `WORKLOG.md` + `benchmarks/`, and for `§§1-42` in `archive/docs/GREEDY-PURITY-FINDINGS.md`); `TODO.md` is **forward-looking only** (open,
waiting, accepted-limitation, parked — a closed item is one `WORKLOG.md` entry, never a TODO entry);
`ENVIRONMENT.md` is the end-user variable catalogue and `DIAGNOSTIC.md` its switch/diagnostic half (same
section numbers); `INVARIANTS.md` is the engineering facts (current state — correct
an entry in place, with the `rNN` of the change); `AGENTS.md` is **policy only** (no findings, no numbers of
record, no release narrative).  **Release narrative belongs in the WORKLOG and nowhere else** — do not paste
a release summary into `README.md`, `BASELINE.md` or `MANIFESTS.md`; point at `WORKLOG.md` instead.

**Never quote the maintainer's decisions word for word.**  Record a decision's **substance**, who made it and the
date (`DECISIONS.md` D103 reads "the maintainer's ruling, 2026-11-30: with no measured benefit, retire the arm",
not a quotation).  No "verbatim" blocks, no `*"…"*` renderings of an instruction, in a record, a commit message or a
`TODO` row.  Quoting *upstream's code*, a prompt or a third party's own published text is unaffected — this rule is
about the maintainer's words.  The reason is practical: a quotation pins wording that a later session then treats
as a specification, and it is not the maintainer's to have frozen in a document.

**A new fact goes to `INVARIANTS.md`, appended** (its entries are ordered by when they were learned, so
append; and keep the `(rNN)`/PR tag so a reader can find the narrative). A *policy* goes here; a *number of
record* goes to `WORKLOG.md` or `benchmarks/`.  If `AGENTS.md` grows a section that is really a reference
table or a findings list, move it out — that is how this file ended up needing a cleanup.

**Revisions (`(rNN)` / the tag's `-rNN` suffix) are ONE delivery track: `previous release revision + 1`.**
The `rNN-wip` numbers that a `wip/` campaign issues are a **parallel** track and never consume a delivery
revision — `r354` and `r355` coexist as `r354`/`r354-wip` and `r355`/`r355-wip`, and the r354 release took
`354` while `r385-wip` already existed in the same commit.  So take the next revision from the **release
tags** -- by the NUMERIC `-rNN` suffix, never with `sort -V` on the whole tag.  A tag is
`v<N>-<hexbase>-r<NN>`, so `sort -V` compares the hex base BEFORE the revision and answers the newest *base*'s
newest tag instead of the newest *revision*: measured 2026-12-09 on this tag set,
`git tag --list 'v*-r*' | sort -V | tail -1` reads `v18-919794500-r383` where the highest revision is `r462`.
Use `git tag --list 'v*-r*' | sed 's/.*-r//' | sort -n | tail -1`.  And never take it from a flat max over
every `rNN` in the docs either: that reads a campaign's 30-odd `-wip` numbers as delivery revisions (the r355
cut was first numbered `r386` that way on 2026-11-24 and corrected within the hour).

**WORKLOG dated headers use `YYMMDD.VVV`** (e.g. `## 261011.005 (r47) -- ...`), today's entries at the top of
`WORKLOG.md` and each earlier day in `archive/worklog/WORKLOG-YYYYMMDD.md`.  `YYMMDD` is the
real local calendar date and `VVV` is a per-date, monotonically increasing 3-digit sequence number in
file order (the topmost/newest entry of a date carries the highest number).  The date is only a
date — never treat it as a version; the revision is the explicit `(rNN)` tag.  A new entry takes
today's real date and the next free number for that date.  Do not invent or extrapolate a future
date: if the work is done today, the header says today.  Session/dev handovers belong under `wip/` or
`archive/docs/`, not at the repo top level.

**Keep this file terse: policies and pointers only.**  No findings, no benchmark tables, no per-release
numbers, no per-block content — those have their own docs above.  If a section is growing into a reference,
move it (that is why `INVARIANTS.md` exists).
