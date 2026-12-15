# `optional/` — opt-in artifacts that are NOT part of the delivery

This directory holds **self-contained patches for features that are worth having on some hardware but
are not part of the delivery block set**.  Nothing here is in `patches/`, `release.json.tree`,
`release.json.tip`, `rdna-boosts-all.patch` or the fork's `rdna-boosts` branch, and a fresh
`scripts/apply-all.sh` checkout never contains it.

**The numbering (r288).**  The delivery uses three four-digit ranges, and only the first two are in the
default apply:

| range | meaning | default apply? | in `v<N>`? |
|---|---|---|---|
| `00xx` | official supported blocks (`0000`-`0019`) | yes | **yes — `N` = the count** |
| `03xx` | TEMPORARY blocks (`0300` the `-sm relaxed-tensor` port; `0301`, the Qwen4 model family, retired at the r444 re-base) | yes, after the `00xx` blocks | no |
| `01xx` | **optional** block (this directory; **empty since r535**, when `0100` was promoted to block `0019`) | no — `--include-optional` only | no |

So an artifact here is **optional block `01xx`**, applied in **numeric order** after the verified default
tree.  `release.json` records `n_blocks` (official), `n_temporary`, `n_default` (the apply count) and
`n_optional`, with a separate `optional` map holding each artifact's sha256 and produced tree.

**Why it exists — and how it differs from `beta/`.**  `beta/` is a *validation window*: a candidate for
the delivery blocks, awaiting a reporter's test, which will be promoted or archived.  `optional/` is a
*finished* artifact: it has been reviewed and is kept on purpose, but it does **not** earn a default block
because it has no validated win on the delivery's own configurations, or because the maintainer has
decided the default set should not carry it.  **No artifact currently lives here** (the last, `0100` two-lane
prefill, was promoted to block `0019` at r535).  The three cases that land here:

* the feature needs hardware the delivery does not validate (a heterogeneous GPU pair), or
* it is unreachable in the splits the delivery validates (`-sm tensor` is one backend — see
  `INVARIANTS.md`, "a backend-count gate is inert under `-sm tensor`"), so it cannot be measured here, or
* it is a genuine trade rather than a win, and the default set stays at the official blocks plus the
  temporary port.  (`mixed-kv`, the mixed K/V cache types, was the example until r513: its code was folded
  into block `0004` with its pair list unchanged, so a default build pays nothing for it and the pairs are
  compiled only by a build that lists them.)

Taking such a patch into a block would put unvalidated code in everyone's build and owe the full release
gate ladder for a feature most consumers cannot use.  Taking it here gives the consumer who *does* have
the hardware a supported, rebased artifact, and keeps the delivery honest about what it can measure.

## Conventions

* One sub-directory per artifact: `optional/<name>/` with `README.md` and **`<NNNN>-<name>.patch`**
  (e.g. `optional/two-lane-prefill/0100-two-lane-prefill.patch`).  The stable name does not follow the commit subject, so
  a message edit does not silently rename the artifact; `release.json` keys the map on that basename.
* The patch is a `git format-patch` cut against **the current `release.json` default tree** (the applied
  `00xx` + `03xx` chain), and nothing else.  It must apply strictly (`git am`) on a fresh
  `scripts/apply-all.sh` checkout of *this* release.  Record its **sha256** and the tree it produces in
  the artifact's `README.md`.
* **Rebase-only-against-the-fully-applied-default-set.**  An optional patch is rebased onto a new release
  whenever the delivery moves; it is never cut against a working branch, a part-applied set or an older
  release.  If it no longer applies, that is a rebase task, not a reason to relax the strict apply
  (`apply-all.sh --include-optional` refuses a 3-way merge for exactly this reason).  **Enforced since
  r285:** `scripts/validate-set.sh` check 8 applies every `optional/*/01xx-*.patch` strictly on the
  freshly built default tree, checks each one alone produces its recorded tree, and checks that all of
  them applied in numeric order produce `release.json.optional_tree`, so a drifted artifact fails CI
  instead of a consumer's apply (`TODO` #324 -- both artifacts had gone 40+ releases stale before that
  check existed).
* **Nothing here is applied by default.**  `scripts/apply-all.sh --include-optional` steps through every
  `optional/*/01xx-*.patch` in **numeric block order** (not directory order) **on top
  of the verified default tree** and asks `[y/N]` for each one — `N` is the default — applying the accepted
  ones with strict `git am`, one commit each, and reporting the resulting tree, which is *not*
  `release.json`'s tree.  `--include-optional-all` applies every artifact without asking; it is the
  non-interactive form (a scripted apply, CI, a gate) and is required when there is no terminal to ask
  on.  The prompt names each artifact's patch subject, so a consumer opts in to the specific feature they
  want instead of the whole directory.  A later artifact may build on an earlier one, so the numeric order
  is the contract (and what CI verifies).
* **Not covered by the delivery's gates.**  An optional artifact is reviewed (it must build, must not
  change the default path, and must not break another backend), but its own claims are the artifact's
  responsibility, and its `README.md` must say which layouts it was measured on and which it cannot
  reach.  A consumer who applies one is off the supported delivery configuration.  An artifact whose
  feature has a dedicated gate names it (`two-lane-prefill` → `scripts/gate-two-lane-prefill.sh`), run on the
  optional-applied build.

## Promotion and demotion

An artifact is promoted into the delivery — folded into the block that owns the code it changes, with the
full release gate ladder — only when it has a **validated win on one of the delivery's own configurations**
(gfx1201 RDNA4, gfx1151 RDNA3.5, gfx1100 RDNA3; the splits `patches/README.md` names).  Until then it stays
here.  An artifact that turns out to be wrong is archived to `archive/work/<name>/` and recorded in
`WORKLOG.md`; no stubs are left behind.  An artifact whose **premise has been promoted** into the delivery
is archived the same way (`host-pool-fill-src` → `archive/work/`, r285: the delivery's
`MOE_HOST_POOL_TRANSPORT` is the general form of it), because a second copy of delivered code is drift
with no consumer.  The reverse also happens: a feature promoted into a block can be **demoted** to an
optional block by the maintainer (the r288 block-number re-org moved `mixed-kv` out of the default set as
`0101`); the artifact keeps the block's bytes and the record names the move.  (That one came back the other way
at r513: `0101`'s code was folded into block `0004` and the artifact was deleted.)

## Current artifacts

| artifact | block | what | status |
|---|---|---|---|
| — | — | **no optional artifacts at r535** | `0100` (two-lane prefill) was **promoted to official block `0019`** and archived at `archive/work/two-lane-prefill/`; its activation is now `--two-lane-prefill` / `-tlp` (default off).  `0101` (mixed K/V cache types) was folded into block `0004` at r513. |

`release.json.n_optional` is `0` and `optional_tree` is empty while this directory has no artifacts; read
`release.json` for the current value.

**The cumulative tree is BUILT once per release since r367** (`scripts/gate-optional-build.sh`, gate 47):
`validate-set.sh` check 8 proves each artifact still applies and produces its recorded tree, but a tree is not a
build, and issue #371 was a tree that applied cleanly, re-verified and did not compile for seven releases.  The
gate applies the default set at `release.json.base`, applies every artifact in numeric order and builds the `all`
target once, asserting `release.json.optional_tree` on the way.  An artifact's own gate
(`gate-two-lane-prefill.sh`) runs on that build separately.
