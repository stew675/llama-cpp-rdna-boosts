# PROCEDURE — the operating manual for one hop

A **hop** = (A) carry upstream commits into the delivery tree until a structural stop, (B) re-cut the block
set there, (C) validate and commit the new baseline.  Then the next hop starts.  This file is command-level;
the *why* is [`README.md`](README.md), the scope is [`SCOPE.md`](SCOPE.md), the traps are [`TRAPS.md`](TRAPS.md).

---

## 0. THE DIRECTION OF EVERY RESOLUTION — read this before every conflict

> **We are ADDING upstream's new features to the delivery. We are not replacing the delivery's features
> with upstream's.**

The delivery is a superset that performs better.  A re-base that ends with upstream's kernel, upstream's
loader, upstream's matcher or upstream's scheduling site in place of the delivery's — because it is "newer",
"cleaner", "the same thing with a nicer name", or "what upstream does now" — is **the failure this campaign
exists to avoid**.  It happened once already: a *placement* change in the FA loader cost up to **8×** on
attention-heavy prefill while every text hash, the FA op matrix, the prefill-KLD gate and the whole gate
ladder stayed green (`TRAPS.md` T-7).

### The three questions, in this order, every time

1. **Can both exist?**  A second matcher, a second arm, a widened signature with a default, an `if` on a
   condition upstream has none for, an extra table row, a new enum value, a `static_assert` guard.
   → **UNION. Done. This is the answer for ~90 % of conflicts.**
2. **If they cannot coexist in one translation unit:** which side's *behaviour* is the one the delivery
   ships, and can the other side's *capability* be added to it?  e.g. upstream adds a compact-bias input
   and a new `src[]` slot → the delivery's FA dispatch takes the slot and keeps its own loader.
   → **DELIVERY's mechanism + upstream's new capability.  Record one ledger line.**
3. **If adding the capability requires deleting or disabling a delivery arm:** that is a **decision**, not a
   resolution.  `git commit` nothing, open `DECISIONS.md`, **STOP AND ASK** (`AGENTS.md` rules 12/13).
   The answer may well be "measure it" — then keep both and record the owed A/B.

**Forbidden, by name:** `git checkout --ours <file>`, `git checkout --theirs <file>`, a
`git merge-file` whole-file take, "take upstream's version and re-apply our diff", and any resolution whose
justification is a *sentence* rather than a measurement or a `static_assert`/census proof.

### The mechanical guard — run it after every hop, never skip it

```
wip/upstream-rebase-261130/preserve.py --before <upstream_before> <carry_before> \
                                       --after  <upstream_after>  <carry_after>
```

It extracts the delivery's **owned surface** from `git diff <upstream> <carry>` — 484 environment variables,
365 added files, 154 `#define`s, 13 CLI options, 261 FA quant instances at campaign start — and **fails** if
any FUNCTION the previous point carried has disappeared.  A *lost name* is the signature of a replacement: a
dropped kernel goes with its `#define`, a dropped knob goes with its `getenv`, a dropped file is a dropped
feature.  Negative-controlled on 2026-11-30 (a deleted `mmvq-rdna.cuh` is reported as 3 losses, exit 1).

**A rename is not a loss, but a rename must be proved REACHABLE** (the maintainer's ruling, 2026-11-30;
`DECISIONS.md` D104): a renamed thing nothing calls is a loss whatever its name.  So since the same day the
tool reads the FA instance surface from the TUs' `DECL_*_CASE(...)` content (`kind:shape[:type_K:type_V]`)
rather than from their file names — a typed-instance port legitimately regroups those TUs — and it proves
every tolerated rename:
* an FA instance is reachable when its family's HOST selection chain names its type pair (`FATTN_TILE_CASE`
  for the tile's diagonal select, `FATTN_MMA_CASE`/`FATTN_MMA_PAIRS_ROW` and `FATTN_VEC_CASES_ALL_D` for the
  mma/vec pairs); an instance the old point carried whose pair the select no longer names is reported LOST;
* a renamed declaration macro is named in the script's `RENAMED_DEFINES` table with its successor and the
  decision, and passes only when the successor (or the code that replaced it) is really IN USE in the tree.
"Reachable" is the intersection of what the dispatcher NAMES and what its host selector can RETURN (for the
tile family, `ggml_cuda_fattn_tile_type()`'s image — which is why `f8_e4m3` is dead at every point).
Reachability is judged at **both** points: an instance the old point carried that the new one cannot reach is
`LOST`, while one that was never reachable before either is reported as UNREACHABLE DEAD WEIGHT — to be
REMOVED rather than preserved, and removing it reads as a cleanup.

Three controls: deleting one pair TU loses its 12 kernels; deleting `FATTN_TILE_CASE(Q8_0)` from the
dispatcher (TUs present, nothing can select them) loses the same 12 with "nothing can reach this instance";
and deleting the never-reachable `f8_e4m3` tile TU PASSES, reported as a cleanup.

A green build, an identical text hash and a passing gate ladder **cannot** see a replacement.  This can.

---

## 1. Preconditions

```bash
cd ~/llama.cpp
git config --get-regexp '^branch\.rebase-261130' || true
git rev-parse master                       # must be the pinned snapshot (81a22ceb7 at campaign start)
git rev-parse rebase-261130/carry^{tree}   # f584ff670's tree == release.json.tree == 585cce84e...
```

* `master` is the snapshot.  It is fast-forwarded **only** (`git merge --ff-only origin/master`), never
  merged into, never committed on.  If it moves, re-run `scope.sh` and append to `SCOPE.md` §4.
* `rebase-261130/carry` is the delivery tree.  `rebase-261130/recut` is created at a hop.
* Build path stays `~/llama.cpp` (`~/bin/build-llama-rocm`, `build-rocm`): ccache keys on the absolute path,
  so a second worktree is a 5-6 minute cold build.  **One source path.**
* `HIP_VISIBLE_DEVICES=0,1,2` on every multi-device arm; `0` / `0,1` for the pairs.  The iGPU is enumerated.
* Never `-lv 3`.  Text/hash arms take **no** `-lv`; census arms take **`-lv 4`**.
* `llama-cli` always `--single-turn --no-display-prompt`, everything inside `timeout`.

---

## 2. Phase A — CARRY, one upstream commit at a time

```bash
cd ~/llama.cpp
git checkout rebase-261130/carry

# the next upstream commit, in order:
next=$(git rev-list --reverse --no-merges master ^rebase-261130/carry | head -1)
# (equivalently, work down CONFLICT-MAP.tsv — its ordinal IS this position)

git merge --no-ff --no-edit "$next"
```

Three outcomes:

| outcome | action |
|---|---|
| clean | next commit.  Ledger row `CLEAN`. |
| conflicts, **mechanical** (§0 q1/q2) | resolve in the merge, `git add -A`, `git commit`, next commit.  Ledger row `PORT` + one line per file saying what was added to what. |
| conflicts, **structural** (`README.md` §3) | resolve the merge **here, by hand** (this resolution is the oracle), `git commit`, then **Phase B**.  Ledger row `STOP` + the `DECISIONS.md` id. |

Rules for the merge itself:

* **Read every auto-merged hunk** in a file both sides touched.  Two of the abandoned campaign's five R05
  defects *compiled fine and produced wrong numbers* (`TRAPS.md` T-3).
* After a text-level merge, **grep every relocated symbol back in by name**.  `git merge-file` silently
  dropped three delivery helper *definitions* whose call sites survived (`TRAPS.md` T-4).
* Commit message: `carry: <upstream sha> <subject>` plus a body listing each resolution as
  `path: UNION <what>` or `path: ADD-UPSTREAM <what> -> <where>` or `path: DECISION D1xx`.  This body is what
  the re-cut reads to attribute hunks to layers, and what the next session reads to resume.
* `git status --short` **before** `git add -A`: a GPU fault drops ~240 MB `gpucore.*.gpu` in the cwd.
* Never `git merge --abort` a *structural* stop you have already begun resolving; and never leave a merge
  half-resolved (the abandoned campaign's tree was found with 10 unmerged paths and an empty `MERGE_HEAD`).

### When to batch (allowed, bounded)

A run of **clean** merges may be done in one loop and one ledger block — but the loop must stop on the first
conflict, and the ledger must list each sha.  Never batch *resolutions*.

---

## 3. Phase B — RE-CUT at the stop commit P

`P` = the upstream commit whose carry-merge you just resolved.  `T` = `git rev-parse rebase-261130/carry^{tree}`.

```bash
cd ~/llama.cpp
git checkout -B rebase-261130/recut "$P"
git status --short          # must be empty
for p in ~/llama-cpp-rdna-boosts/patches/*.patch; do
  GIT_EDITOR=true git am -3 "$p" || break        # one block per commit; stop at the first real conflict
  # resolve, git add, GIT_EDITOR=true git am --continue
done
git rev-parse HEAD^{tree}   # MUST equal $T
```

* `git am -3` uses the blob ids in the patch's `index` line as the merge base, so each block is a genuine
  3-way merge: **old upstream ⊕ (new upstream + earlier blocks)**.  That is "apply the delivery patches one at
  a time and resolve the conflicts at each patch application" — the maintainer's step 4.
* Strict `git am` will fail on the first block (the contexts moved).  Go straight to `-3`.
* Apply **every** block in release order — `0000`…`0017`, then `0300`.  Do not reorder, do not skip a block
  because it "looks unaffected": its context may have moved.
* A block that fails to apply **at all** (not just a hunk conflict): take the file from `T`
  (`git checkout $T -- <file>`) and then **trim it back** to only the lines that block owns.  Leaving all of
  `T` in an early block breaks the next block's apply and the closure property.
* **Do not edit `patches/`.**  The re-cut is produced by `make-patches.sh` from the recut chain at the end of
  the hop; hand-editing the patch files is how drift starts.

### The attribution pass (after the tree matches)

Tree equality is necessary, not sufficient: a hunk can be in the wrong **layer**.  Audit:

```bash
python3 ~/llama-cpp-rdna-boosts/scripts/check-block-closure.py     # must print 0 — no block may use a later block's symbol
git log --oneline 919794500..rebase-261130/recut                   # 19 commits, block order
git diff --stat HEAD~1 HEAD                                        # per block: does it carry the right files?
```

Then, per block, ask the `LAYER-MAP.md` §3/§4 question — *does this hunk belong to the block's layer, or to
the layer that owns the feature it implements?*  Mis-attribution is fixed with `git rebase -i` on the
19-commit chain (short, safe) — never by editing a patch file.

---

## 4. Phase C — re-cut the artifacts, then resume

```bash
cd ~/llama-cpp-rdna-boosts
scripts/make-patches.sh            # from the recut chain; regenerate, never hand-edit
scripts/make-release.sh            # rewrites release.json (base, tip, tree, per-artifact sha256)
scripts/validate-set.sh            # fresh-tarball strict apply + checksums + the file-set reconciliation
git add -A && git commit           # the delivery repo's hop commit
```

Then hand `carry` the new base and continue:

```bash
cd ~/llama.cpp
git checkout rebase-261130/carry
git reset --hard rebase-261130/recut     # same tree T, new ancestry/base — that is the point of the hop
```

**A hop is not a release.**  Do not force-push `rdna-boosts`, do not tag, do not publish images.  Those wait
for the campaign's final hop (`README.md` §4).

---

## 5. Validation tiers (what "full validation" costs, and when it is owed)

`MANIFESTS.md` is the contract for a **release**; a hop pays the tier its change reaches.

| tier | when | what |
|---|---|---|
| **H0 — every hop, no exceptions** | always | the set builds (`~/bin/build-llama-rocm`, `all`); same-seed greedy text on the dense 4B (1 GPU) **and** the MoE 35B-A3B (`HIP_VISIBLE_DEVICES=0,1 --sm tensor`); `check-block-closure.py` **0**; `validate-set.sh`; `preserve.py` **PASS**; `check-gpu-faults.sh` on the log |
| **H1 — the hop touched a gated area** | per `AGENTS.md` → *Pick the gate for what you changed* | that area's gate(s) **plus** `gate-prefill-logits.sh` (any prefill kernel / default-on approximate path / all-reduce arm) **plus** the delivery arm's **census** line proving it still fires (`-lv 4`, never `-lv 3`) |
| **H2 — the final hop / a release** | campaign end | the full `MANIFESTS.md` release ladder, every arm shown to fire, `optional/` rebuilt + `gate-optional-build.sh`, fork refresh, container build verified with `--verify-only` |

Two hard rules:
* **A gate that cannot fire is not a pass.**  `fused=0 declined=0`, `error: invalid argument: --host-experts`
  and an absent census line are **VACUOUS** — report them as vacuous, never green (`TRAPS.md` T-10).
* **Never run benchmarks in parallel**, `-t 8`, and pin the expert-cache prior (`MOE_EXPERT_HEATMAP=load`) on
  any MoE A/B; pin `ROCBLAS_USE_HIPBLASLT=0` on a fresh-process comparison.

---

## 6. The ledger row (write it before the next command)

`LEDGER.md`, one row per step, **newest at the bottom**.  The columns are what a cold session needs:

```
| hop | step | upstream | what | files | preserved | gates | notes |
```

* `step` = `A001`…`A269` (the ordinal from `CONFLICT-MAP.tsv`) or `B<n>` (a re-cut) or `C<n>`.
* `preserved` = `preserve.py`'s verdict — `PASS`, or `PASS w/ D1xx`.
* `gates` = the tier actually run, and the verdict, in the gate's own vocabulary (`PASS`, `FAIL <n>`,
  `VACUOUS`, `OWED`).
* `notes` = one clause.  A long note belongs in `DECISIONS.md`.

---

## 7. Recovery

| situation | what to do |
|---|---|
| a merge is half-resolved and you must stop | **finish or abort it** before leaving.  `git merge --abort` is only safe *before* you stage a resolution; after, `git stash`/`git reset --hard <tip>` — but read §T-5 first |
| a re-cut goes wrong at block N | `git checkout -B rebase-261130/recut "$P"` and start the series again.  Nothing is lost: `T` is the oracle and must not change |
| the build breaks on a resolution | `git bisect` is *not* the tool — the re-cut is 19 commits with no per-block build contract.  Build the set, then `scripts/gate-per-block-build.sh --changed-from <prev tip>` localises it if needed (a bisect tool, never a gate) |
| a delivery name disappears (`preserve.py` FAIL) | revert the offending resolution; a restore is cheaper than a re-derivation |
| `master` moved | `git merge --ff-only origin/master`, re-run `scope.sh`, append to `SCOPE.md` §4, keep climbing — the ladder is ordinal-based, so new tail commits are simply more `A` steps |

---

## 8. What stops the campaign and asks

Anything in `DECISIONS.md` with status `OPEN`.  Anything matching `README.md` §3 S1/S2/S3/S6.  Any loss
`preserve.py` reports that is not an obvious hunk move.  Any gate that turns red.  Any place where "the
upstream version is better" is being asserted without an op-level number.  In all six cases: **stop, write the
entry, ask, wait.**
