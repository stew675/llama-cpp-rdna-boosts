# PROCEDURE — the operating manual for one hop

A **hop** = (A) carry upstream commits into the delivery tree until the hop's target — stopping at the first
conflict, and at the first structural conflict per the maintainer's ping-pong procedure — (B) resolve and build,
(C) re-cut the block set **if** the hop is a structural stop or the final hop, (D) record.  Then the next hop
starts.  The *why* is [`README.md`](README.md); the hop list is [`HOP-PLAN.md`](HOP-PLAN.md); the scars are
[`TRAPS.md`](TRAPS.md) plus the carried `archive/work/upstream-rebase-261224/TRAPS.md` (binding).

The maintainer's ping-pong sequence:
1. start from a pristine delivery tree with all delivery patches applied;
2. fast-forward upstream commits one at a time until a structural conflict is reached that cannot be resolved in
   a few lines;
3. move the pristine upstream branch (`rebase-261227/up`) up to the commit where the structural conflict occurs;
4. apply the delivery patches one at a time on that pristine upstream and resolve the conflicts at each patch
   application (the re-cut);
5. validate all delivery features; 6. re-cut the delivery patch set at the new baseline and commit;
7. if not yet at the tip, return to step 2;
8. at the final tip, only with maintainer approval, merge `rebase-261227` into `main` and perform the release
   promotion sequence (tag, push, containers).

In practice the prior campaign's `PROCEDURE.md` (same file under
`archive/work/upstream-rebase-261224/`) is the command-level reference; this delta follows it, with the
structural stops defined below.

---

## 0. THE THREE QUESTIONS — ask them in this order, every time

> **We are ADDING upstream's new features to the delivery. We are not replacing the delivery's features
> with upstream's.**

### Q1. Can both exist?
A second matcher, a second arm, a widened signature with a default, an `if` on a condition upstream has no
branch for, an extra table row, a new enum value, a `static_assert` guard.
→ **UNION. Done. This is the answer for ~90 % of conflicts.**

### Q2. If they cannot coexist in one translation unit — whose *behaviour* ships, and can the other's
*capability* be added to it?
→ **DELIVERY's mechanism + upstream's new capability. One ledger line.**

### Q3. If adding the capability requires deleting or disabling a delivery arm — that is a DECISION.
Not a resolution. Commit nothing, add a row to [`DECISIONS.md`](DECISIONS.md), and **STOP AND ASK**
(`AGENTS.md` rules 12/13/14).  The answer may well be "measure it" — then keep both and record the owed A/B.

### Forbidden, by name
`git checkout --ours <file>` · `git checkout --theirs <file>` · a `git merge-file` whole-file take ·
"take upstream's version and re-apply our diff" · any resolution whose justification is a *sentence* rather
than a measurement or a `static_assert`/census proof.  `--ours`/`--theirs` on a **hunk** while reading the
surrounding code is fine and normal; the ban is on resolving a *region or file* without enumerating its lines.

---

## 1. The branches

| branch | is | purpose |
|---|---|---|
| `master` | pristine upstream mirror, ff'd to `origin/master` (`96585a55b`) | **never** carries delivery code |
| `rebase-261227/up` | a pristine upstream commit | the hop's upstream anchor (**no** delivery code) |
| `rebase-261227/carry` | `up` + the whole delivery, as a *carry chain* | the union tree under construction; the ladder climbs this |
| `rebase-261227/set` | `up` + the delivery **re-cut as blocks** | what a re-cut produces; equals `carry`'s tree when honest |
| `rdna-boosts` | the released fork branch | untouched until a release is cut (`6a7539b8c`) |

**Rule:** `carry` and `set` must have the **same tree** at every hop boundary.  A difference is a re-cut defect
(T-25) — the carry chain has upstream's commits as separate steps, the set has the delivery's blocks as separate
steps, but the union is one tree.

Work happens in `~/llama.cpp`'s working checkout — the canonical source path ccache is warm for; switch states,
never a new worktree (`AGENTS.md` → *Build the fork*).

---

## 2. Hop setup (once per hop)

```bash
cd ~/llama.cpp
git status                       # MUST be clean; no CHERRY_PICK_HEAD/MERGE_HEAD (T-5)
git rev-parse --abbrev-ref HEAD   # expected: rebase-261227/carry

# 2.1 the hop's upstream point, from HOP-PLAN.md
HOP_LAST=<sha of the hop's last upstream commit>
git branch -f rebase-261227/up "$HOP_LAST"

# 2.2 the carry branch for this hop starts at the previous hop's carry tip
git checkout -B rebase-261227/carry <previous carry tip>

# 2.3 what will collide in this hop (write it down in the ledger)
git merge-tree --write-tree --name-only rebase-261227/carry "$HOP_LAST" \
  | awk 'NR==1{next} /^$/{exit} {print}' > ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261227/work/hop-<N>-conflicts.txt
wc -l < ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261227/work/hop-<N>-conflicts.txt
git rev-list --count <previous carry tip>.."$HOP_LAST"
```

---

## 3. Carry the hop (the climb itself)

Carry **one upstream commit at a time**. `tools/hop.sh` does this and stops at the first conflict:

```bash
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261227/tools/hop.sh <range>
```

It is equivalent to, for each commit in order, `git cherry-pick -x "$c"`, stopping at the first conflict leaving
the conflict for you (`git status` shows paths).  `--continue` finishes the pending pick and carries the rest of
the range, skipping commits already carried by their `-x` trailer; an empty pick is recorded as skipped.  Exit 0 =
whole range carried and verified; 2 = stopped at conflict or not fully carried; 1 = refused (dirty tree, wrong
branch, no upstream branch).

### 3.1 Resolving one conflict

1. **Read the whole hunk and its context**, in both parents:
   `git show :2:<path>` (ours = delivery), `git show :3:<path>` (theirs = upstream).
2. **Enumerate** the differing lines and classify each: *added upstream capability* · *union* ·
   *decision D6xx*.
3. Apply Q1/Q2/Q3.  Default to union.
4. `git add <path>` then `tools/hop.sh --continue` (no message edit; `-x` already recorded the upstream sha).

**If the resolution is a structural conflict** (upstream moved/deleted a file a block owns, block boundary must
move, or a conflict whose resolution would cross two blocks — not a `fusion.cu`/`fusion.cuh` modify/delete, those
are always a port into `ggml-cuda-try-fuse.*` and `git rm`, T-80): abort BEFORE staging (`git cherry-pick --abort
&& rm -f .git/hop-range`), record the structural stop in the ledger/HANDOFF, and on the next step follow the
maintainer's ping-pong: move `rebase-261227/up` to that upstream commit, create `rebase-261227/set` fresh from
`rebase-261227/up` via `scripts/apply-all.sh`, resolve each block that refuses to apply in the source tree, and
re-cut the delivery patch set at that new baseline (`PROCEDURE.md` §6) before continuing the climb.

**If the resolution needs a maintainer decision** → `git cherry-pick --abort && rm -f .git/hop-range` (safe while
nothing is staged), write the `DECISIONS.md` row, ask, and move the hop boundary to just before that commit so the
hop still closes.

### 3.2 After every text-level merge, grep the symbols back in

`git cherry-pick` can drop whole *definitions* while keeping call sites (T-2).  For every conflicted file, grep
every relocated symbol by name; for every file both sides touched, take the delivery's `+` lines
(`git diff <base> <delivery tip> -- <file> | grep '^+'`) and require each to be present verbatim (`grep -Fxq`),
accounting for every missing line individually.  A re-expressed signature/launch line is acceptable; a whole lost
block is not (T-74).

### 3.3 Verify the carry — mechanically, never by eye

```bash
# 1. the count: the hop added exactly N commits
git rev-list --count <prev carry tip>..HEAD
# 2. the subjects: the carried set is the upstream set
diff <(git log --format=%s <range> | sort) <(git log --format=%s <prev carry tip>..HEAD | sort)
# 3. content: the delivery's +/- line multiset must be identical before and after (T-3)
base=9c6a37dab; setref=6a7539b8c; up=<this hop's last commit>
for f in $(comm -12 <(git diff --name-only $base $setref | sort) \
                   <(git diff --name-only $base $up     | sort)); do
    d1=$(git diff $base $setref -- "$f" | grep -E '^[+-]' | grep -v '^[+-][+-][+-]' | sort | md5sum)
    d2=$(git diff $up HEAD      -- "$f" | grep -E '^[+-]' | grep -v '^[+-][+-][+-]' | sort | md5sum)
    [ "$d1" = "$d2" ] && echo "OK      $f" || echo "DIFFERS $f"
done
```

A `DIFFERS` is a delivery line lost, duplicated or re-expressed by an auto-merge — read that file's hunks before
going further.  Grade by the delivery-side (`<`) lines: 0 means every delivery line survived; anything above 0 is
a lost or re-expressed delivery line and stops the hop.  **FORBIDDEN:** `git log --oneline <range> --not <carry>`
as an "all carried?" test (T-70).

---

## 4. The guard — run it at every hop, never skip it

```bash
cd ~/llama.cpp
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261227/tools/preserve.py \
    --before <prev upstream point> <prev carry tip> \
    --after  <this upstream point> <this carry tip>
```

* **`LOST` → STOP.**  Find the hop step that dropped it (`git log -S<name> rebase-261227/carry`).
* **`RENAMED` →** prove reachability; a rename nothing calls is `LOST`.
* **`UNREACHABLE DEAD WEIGHT` →** cleanup, not a loss; record it.

---

## 5. Build, coherence, and THE PER-HOP LADDER (every hop)

```bash
cd ~/llama.cpp && ~/bin/build-llama-rocm        # the `all` profile; 6-10 min cold, ~10 s warm
```

**Coherence arm** (same-seed greedy text identical to the previous hop's tree; the house shape is
`-c 4096 -n 24`, which matches the release-validation hash `111 chars sha=7e6229b260f6` on Qwen3.5-4B Q8_0; the
AGENTS.md `-n 20` form reads `100 chars sha=1c5d32ac537d`, both deterministic — use one shape consistently):

```bash
HIP_VISIBLE_DEVICES=0,1,2 ./build-rocm/bin/llama-cli \
  -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -sm tensor -mg 0 -c 4096 -p "The capital of France is" -n 24 \
  --seed 42 --temp 0 --no-display-prompt --single-turn > /tmp/coherence.log 2>&1
python3 ~/llama-cpp-rdna-boosts/scripts/extract-generated.py /tmp/coherence.log
```

No `-lv` on a text arm.  Hash with `scripts/extract-generated.py` — never `sed`/`grep`.  A hop in a spine area
runs that gate too.  `ROCBLAS_USE_HIPBLASLT=0` on fresh-process comparisons; pin `MOE_EXPERT_HEATMAP=load` on
MoE arms.

### 5.1 The per-hop ladder (all of it, every hop, in this order)

| # | arm | when | pass |
|---|---|---|---|
| 1 | `scripts/validate-set.sh` | only when the hop re-cut the set | exit 0 |
| 2 | coherence: same-seed greedy text vs previous hop's hash | always | identical, or `MOVED` + the gate that sanctioned it |
| 3 | `scripts/gate-prefill-logits.sh` (canonical point) | always | mean KLD ≤ 0.005, same-top-p ≥ 98 % — against the EXISTING base; never `--record` to clear a red gate |
| 4 | `./build-rocm/bin/test-backend-ops -o FLASH_ATTN_EXT` | always | no failures |
| 5 | the gate(s) `AGENTS.md` → *Pick the gate for what you changed* names for what the hop touched | when applicable | that gate's criteria |
| 5b | model-load arm for a hop that NARROWS a capability | when applicable | one `llama-cli -m <affected model> -n 1 --single-turn` by default; add `GGML_SCHED_DEBUG=2` for placement |
| 6 | cross-arch text arms: `ssh fingon` (gfx1100) and `ssh halo` (gfx1151) | when the hop touches a kernel those arches select, or a default-on path | one text across arches, or the documented per-arch difference; start both remote builds in PARALLEL |
| 7 | `scripts/check-gpu-faults.sh` on the hop's logs | always | no real GPU fault |

**Record each PASS as evidence about the TREE:**

```bash
scripts/gate-evidence.sh record --tree <carry tip tree> --gate <gate> --verdict PASS --note "..."
```

**A failure at any arm stops the hop.**  Attribute it before fixing it (rebuild the previous tree in the
scratch tree if needed).

---

## 6. Re-cut (only when the hop is a structural stop, or at the final hop)

A hop is a **structural stop** when the delivery's blocks can no longer be carried forward as hunks — upstream
moved or deleted a file a block owns, or the block boundary itself must move.  Symptoms: a `modify/delete`
conflict on a file the delivery owns (a `fusion.cu`/`fusion.cuh` hit is a **port**, not a structural stop), a
block whose owning file no longer exists, or a conflict whose "few lines" resolution would cross two blocks.

```bash
cd ~/llama-cpp-rdna-boosts

# 6.1 start from the pristine upstream point, NEVER from the carry branch
git -C ~/llama.cpp checkout --detach rebase-261227/up
RDNA_BRANCH=rebase-261227/set bash scripts/apply-all.sh <path to ~/llama.cpp> <this repo>
#   apply-all.sh refuses if $RDNA_BRANCH already exists (so do not pre-create it) and applies patches/*.patch
#   in name order, one `git am` commit each.

# 6.2 resolve, block by block.  A block that refuses to apply is resolved in the SOURCE tree and
#     re-cut -- never by hand-editing the committed .patch (AGENTS.md -> What NOT to do)

# 6.3 the re-cut must reproduce the carry tree exactly
git -C ~/llama.cpp rev-parse rebase-261227/set^{tree}
git -C ~/llama.cpp rev-parse rebase-261227/carry^{tree}
```

Then regenerate and verify:

```bash
scripts/make-patches.sh
scripts/make-release.sh            # do NOT hand-edit release.json
scripts/validate-set.sh            # checksums + fresh-tarball strict apply + file-set reconciliation
scripts/check-rung-file-sets.py    # gate 38 -- per block, against the previous release
scripts/check-credit.sh
```

---

## 7. Record the hop (mandatory, before you stop)

1. **`LEDGER.md`** — append the hop row + any detail.
2. **`HANDOFF.md`** — rewrite it so the next session starts cold.
3. **`DECISIONS.md`** — any open question, as an open row with the exact question.
4. **`TODO.md`** — any owed measurement or deferred item, with its `#NN` (ask first).
5. **`WORKLOG.md`** — one dated entry at the top for the session's net result.
6. **Leave `~/llama.cpp` clean** — no `MERGE_HEAD`, no cherry-pick, no unmerged paths:
   `git status && git rev-parse --git-path CHERRY_PICK_HEAD && git rev-parse --git-path MERGE_HEAD`.
7. Commit the campaign records on the delivery repo's `rebase-261227` branch.

---

## 8. Per-hop exit criteria (all must hold to close a hop)

- [ ] every commit in the hop's range is on `rebase-261227/carry` (proved by `hop.sh` or §3.3)
- [ ] `preserve.py` exits 0, every `RENAMED` proved reachable, every `LOST` explained or fixed
- [ ] the `all` build succeeds at the carry tip
- [ ] the coherence arm's text hash is recorded (`text: <sha256>`, or `MOVED: <why>` with the gate)
- [ ] the per-hop ladder (§5.1) is complete and green, PASSes recorded with `gate-evidence.sh record`
- [ ] if the hop was a structural stop: `set` tree == `carry` tree, `validate-set.sh` green,
      `check-rung-file-sets.py` green or explained by a decision row
- [ ] `LEDGER.md` row complete · `HANDOFF.md` rewritten · `WORKLOG.md` entry added
- [ ] `~/llama.cpp` clean, no merge in progress
