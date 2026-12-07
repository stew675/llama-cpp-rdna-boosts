# PROCEDURE — the operating manual for one hop

A **hop** = (A) carry upstream commits into the delivery tree until the hop's target, (B) resolve and
build, (C) re-cut the block set **if** the hop is a structural stop, (D) record. Then the next hop starts.

This file is command-level. The *why* is [`README.md`](README.md); the hop list is
[`HOP-PLAN.md`](HOP-PLAN.md); the scars are [`TRAPS.md`](TRAPS.md).

---

## 0. THE THREE QUESTIONS — ask them in this order, every time

> **We are ADDING upstream's new features to the delivery. We are not replacing the delivery's features
> with upstream's.**

### Q1. Can both exist?

A second matcher, a second arm, a widened signature with a default, an `if` on a condition upstream has
no branch for, an extra table row, a new enum value, a `static_assert` guard.
→ **UNION. Done. This is the answer for ~90 % of conflicts.**

### Q2. If they cannot coexist in one translation unit — whose *behaviour* ships, and can the other's
*capability* be added to it?

Example from the last campaign: upstream adds a compact-bias input and a new `src[]` slot → the delivery's
FA dispatch takes the slot and keeps its own loader.
→ **DELIVERY's mechanism + upstream's new capability. One ledger line.**

### Q3. If adding the capability requires deleting or disabling a delivery arm — that is a DECISION.

Not a resolution. Commit nothing, add a row to [`DECISIONS.md`](DECISIONS.md), and **STOP AND ASK**
(`AGENTS.md` rules 12/13/14). The answer may well be "measure it" — then keep both and record the owed
A/B.

### Forbidden, by name

`git checkout --ours <file>` · `git checkout --theirs <file>` · a `git merge-file` whole-file take ·
"take upstream's version and re-apply our diff" · any resolution whose justification is a *sentence*
rather than a measurement or a `static_assert`/census proof.

`--ours`/`--theirs` on a **hunk** while reading the surrounding code is fine and normal; the ban is on
resolving a *region or file* without enumerating its differing lines.

---

## 1. The branches, and why there are three of them

All campaign branches live in `~/llama.cpp` and are prefixed `rebase-261206/`.

| branch | is | purpose |
|---|---|---|
| `rebase-261206/up` | a pristine upstream commit | the hop's upstream anchor (**no** delivery code) |
| `rebase-261206/carry` | `up` + the whole delivery, as a *carry chain* | the union tree under construction; the ladder climbs this |
| `rebase-261206/set` | `up` + the delivery **re-cut as blocks** | what a re-cut produces; equals `carry`'s tree when the re-cut is honest |

**Rule:** `carry` and `set` must have the **same tree** at every hop boundary. A difference is a re-cut
defect (`TRAPS.md` T-25) — the carry chain has upstream's commits as separate steps, the set has the
delivery's blocks as separate steps, but the union is one tree.

`~/llama.cpp`'s working checkout is the *canonical* source path — the one ccache is warm for — so work
happens **there**, switching states, never in a new worktree (`AGENTS.md` → *Build the fork*).

---

## 2. Hop setup (once per hop)

```bash
cd ~/llama.cpp
git status                       # MUST be clean; no MERGE_HEAD, no cherry-pick in progress (T-5)
git rev-parse --abbrev-ref HEAD

# 2.1 the hop's upstream point, from HOP-PLAN.md
HOP_LAST=<sha of the hop's last upstream commit>
git branch -f rebase-261206/up "$HOP_LAST"

# 2.2 the carry branch for this hop starts at the previous hop's carry tip
git checkout -B rebase-261206/carry <previous carry tip, or 97fade180 for HOP-1>

# 2.3 what will collide in this hop (write it down in the ledger)
git merge-tree --write-tree --name-only rebase-261206/carry "$HOP_LAST" \
  | awk 'NR==1{next} /^$/{exit} {print}' > work/hop-<N>-conflicts.txt
wc -l < work/hop-<N>-conflicts.txt
# and the hop's COMMIT COUNT -- §3.3's verification compares against it
git rev-list --count <previous carry tip>.."$HOP_LAST"
```

`git merge-tree` is read-only and cheap — use it to **size** a hop before committing to it, and prefer
moving the hop boundary earlier if the conflict set is bigger than the hop's remaining session budget.

---

## 3. Carry the hop (the climb itself)

Carry **one upstream commit at a time**. `tools/hop.sh` does this and stops at the first conflict:

```bash
archive/work/upstream-rebase-261206/tools/hop.sh <first>..<last>
```

It is equivalent to, for each commit in order:

```bash
git cherry-pick -x "$c"
```

and on conflict it stops, leaving the conflict for you (`git status` shows the paths).

**The tool's contract (it is the whole carry — do not hand-roll a carve-up of the range):**

| `hop.sh` does | so that |
|---|---|
| records `range=` and `start=` in `$(git rev-parse --git-dir)/hop-range` before the first pick | `--continue` knows what the hop IS; without it a resume cannot tell how much is left |
| `--continue` completes the pending cherry-pick, then **carries the rest of the range** (skipping commits already carried, by their `-x` trailer) | one conflict does not cost a re-typed range, and the hop cannot be left half-carried |
| treats a **genuinely empty** pick (git left `CHERRY_PICK_HEAD` and an index identical to `HEAD`) as *already on the tree*, says so, and records `skipped=<sha>` in the state file | an upstream commit the delivery absorbed earlier is a no-op, not a conflict — and it leaves no `-x` trailer, so it must be recorded for the final check |
| **refuses** a pick git declines to start (a merge commit without `-m`, a bad patch, a missing object) and prints git's own message | it is never silently "skipped" as if it were empty |
| **verifies the whole range before printing `carried -- tree`**: every range commit must carry its `-x` trailer or be recorded as skipped, or it exits **2** and lists what is missing | a success exit means a COMPLETE hop.  This is the HOP-1 defect (2026-12-06): the old `--continue` was a no-op that printed `carried -- tree` and exited 0 with 10 of 21 commits uncarried (`TRAPS.md` T-70) |
| `--abort` on a conflict is safe **only before staging** a resolution; remove the state file with it (`git cherry-pick --abort && rm -f $(git rev-parse --git-dir)/hop-range`) | T-5: never inherit a half-resolved merge |

**Exit codes:** `0` = the whole range carried (verified), `2` = stopped at a conflict (resolve, then
`--continue`) **or** the range was found not fully carried, `1` = refused (dirty tree, wrong branch, no
upstream branch, range not on it, no recorded hop to resume).

**Do not verify "all commits carried" by diffing the ranges.** `git log --oneline <range> --not <carry>` is
**never** empty after a cherry-pick carry — cherry-pick rewrites the sha.  `hop.sh` does the check for you
in §3.3; trust it or repeat the same test.

**Why one at a time, not one `git merge`:** a single merge produces the whole hop's conflict set at once,
with upstream's intent for each hunk no longer visible. Per-commit carrying keeps each conflict attached
to the commit that caused it, which is what makes the D1xx/D2xx classification possible. It is also what
`trivial` hops cost — nothing.

If a cherry-pick is *pure* delivery-neutral (no overlap), it applies silently. Expect the majority of the
169 to do exactly that.

### 3.1 Resolving one conflict

1. **Read the whole hunk and its context**, in both parents:
   ```bash
   git show :2:<path> | sed -n '<a>,<b>p'   # ours   = the delivery
   git show :3:<path> | sed -n '<a>,<b>p'   # theirs = upstream
   ```
2. **Enumerate** the differing lines and classify each: *added upstream capability* · *union* ·
   *decision D2xx*.
3. Apply Q1/Q2/Q3. Default to union.
4. `git add <path>` then `tools/hop.sh --continue` (or `git cherry-pick --continue`) — **without editing the
   message** (`-x` already recorded the upstream sha; the carry chain's messages are provenance, not a
   product).

**If the resolution needs a decision →** `git cherry-pick --abort && rm -f .git/hop-range` (safe while
nothing is staged), write the `DECISIONS.md` row, ask, and move the hop boundary to just before that commit
so the hop still closes.

### 3.2 After every text-level merge, grep the symbols back in

`git cherry-pick` can drop whole *definitions* while keeping their call sites (T-2), and it **builds
green by luck or fails at link**. After resolving a file, grep every relocated symbol by name:

```bash
git show :2:<path> | grep -oE '^[A-Za-z_][A-Za-z0-9_]*\(' | sort -u > /tmp/ours.syms
git show :3:<path> | grep -oE '^[A-Za-z_][A-Za-z0-9_]*\(' | sort -u > /tmp/theirs.syms
comm -23 /tmp/ours.syms /tmp/theirs.syms   # symbols only the delivery had -- all must still exist
```

`preserve.py` catches a lost *name*; it cannot catch a lost *body* under a surviving name. This does.

> The snippet above only catches **column-0** definitions (indented code starts with a space).  For a file
> where the delivery's symbols are indented (a function body, a lambda, a call), use the wider form and then
> check each hit in the resolved file:
> ```bash
> git show :2:<path> | grep -oE '[A-Za-z_][A-Za-z0-9_]*\(' | sort -u > /tmp/ours.syms
> git show :3:<path> | grep -oE '[A-Za-z_][A-Za-z0-9_]*\(' | sort -u > /tmp/theirs.syms
> comm -23 /tmp/ours.syms /tmp/theirs.syms | while read -r n; do n="${n%(}";
>     grep -q "\b$n\b" <path> && echo "OK   $n" || echo "LOST $n"; done
> ```

### 3.3 Verify the carry — mechanically, never by eye

Three checks, cheapest first.  (1) is `hop.sh`'s own exit verification; run it again yourself if you
resumed by hand.

```bash
# 1. the count: the hop added exactly N commits (N from HOP-PLAN.tsv / `git rev-list --count <range>`)
git rev-list --count <prev carry tip>..HEAD

# 2. the subjects: the carried set is the upstream set
diff <(git log --format=%s <range> | sort) <(git log --format=%s <prev carry tip>..HEAD | sort)

# 3. the patches: only the RESOLVED commits may differ
for c in $(git rev-list --reverse <range>); do
    u=$(git show "$c" | git patch-id --stable | awk '{print $1}')
    a=$(git log --format='%H %s' <prev carry tip>..HEAD | grep -F "$(git log -1 --format=%s "$c")" | head -1 | awk '{print $1}')
    [ "$u" = "$(git show "$a" | git patch-id --stable | awk '{print $1}')" ] || echo "differs (resolved): $c"
done
```

**FORBIDDEN:** `git log --oneline <range> --not <carry>` as an "all carried?" test.  Cherry-pick rewrites
the sha, so it always lists the whole range (`TRAPS.md` T-70).

**The strongest T-3 check yet found** (HOP-1): for every file both sides touched, the delivery's own
`+`/`-` **line multiset** must be identical whether measured `base→<the delivery set's tip>` or
`upstream→carry`.  **Measure the LEFT side from the release tip (`release.json.tip`), not from the previous
hop's carry tip**: from HOP-2 on, the carry tip already contains upstream's earlier hops, so `base→carry_tip`
is upstream's work as well and the check reads ~176 spurious `DIFFERS` (measured at HOP-2, 2026-12-06).  The
right left-hand reference is the delivery's own set, which the climb does not change until a re-cut.

```bash
base=<fork point>; setref=<the delivery set's tip, e.g. release.json.tip>; up=<this hop's last commit>
for f in $(comm -12 <(git diff --name-only $base $setref | sort) \
                   <(git diff --name-only $base $up     | sort)); do
    d1=$(git diff $base $setref -- "$f" | grep -E '^[+-]' | grep -v '^[+-][+-][+-]' | sort | md5sum)
    d2=$(git diff $up HEAD      -- "$f" | grep -E '^[+-]' | grep -v '^[+-][+-][+-]' | sort | md5sum)
    [ "$d1" = "$d2" ] && echo "OK      $f" || echo "DIFFERS $f"
done
```

A `DIFFERS` is a delivery line lost, duplicated or re-expressed by an auto-merge — read that file's hunks
before going any further.  **Grade it by counting the delivery-side (`<`) lines of the two multisets, not by
the file name**: 0 means every delivery line survived and the difference is upstream's own lines (removed
upstream, or relocated by a delivery refactor), which is a ledger sentence; anything above 0 is a lost or
re-expressed delivery line and stops the hop.

> **`git patch-id --stable` is not a resolution test** (§3.3 check 3).  The id folds in each file's `index`
> blob hashes and its hunk offsets, so a **cleanly applied** commit reads "different" whenever the delivery
> also edits the touched files (HOP-2: 4 of 6 clean carries).  Diff the `^[+-][^+-]` content of the two
> commits first; only a content difference is a resolution.

---

## 4. The guard — run it at every hop, never skip it

```bash
cd ~/llama-cpp-rdna-boosts
archive/work/upstream-rebase-261206/tools/preserve.py \
    --before <prev upstream point> <prev carry tip> \
    --after  <this upstream point> <this carry tip>
```

* **`LOST` → STOP.** A lost function is the signature of a replacement. Do not proceed, do not "fix it
  later": find the hop step that dropped it (`git log -S<name> rebase-261206/carry`).
* **`RENAMED` → not a failure, but not free.** The tool only prints it once it has proved the rename
  reachable; a rename nothing calls is reported `LOST`, which is the point.
* **`UNREACHABLE DEAD WEIGHT` → remove it.** It was never reachable at either point, so removing it is a
  cleanup, not a loss — but record it in the ledger as such.

The tool's own controls (documented in its header) are the reason to trust a green run: deleting one FA
pair TU must lose its 12 instances, and deleting a never-reachable `f8_e4m3` tile TU must pass.

---

## 5. Build, coherence, and THE PER-HOP LADDER (every hop)

**The maintainer's direction (2026-12-06): the gate ladder runs at the end of EVERY hop, starting at the end
of HOP-1.**  It used to be "once, at the final re-cut".  So a hop closes on a green ladder, not just a green
build -- and the hop's own failures are found while the hop is still the only suspect.

```bash
cd ~/llama.cpp && ~/bin/build-llama-rocm        # the `all` profile; 6-10 min cold, ~10 s warm
```

A build failure is not automatically the hop's fault — check `git log` for whether the previous carry tip
built (`LEDGER.md` records "built: yes"). If it did not, the hop is two defects and must be split.

**Coherence arm** (the delivery's standing check — same-seed greedy text must be identical to the
previous hop's tree, on a shape the hop could plausibly move):

```bash
HIP_VISIBLE_DEVICES=0,1,2 ./build/bin/llama-cli \
  -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 20 \
  --seed 42 --temp 0 --no-display-prompt --single-turn
```

No `-lv` on a text arm. Script the hash with `scripts/extract-generated.py` — never a `sed`/`grep` slice.
A hop in a spine area (`AGENTS.md` → *Pick the gate for what you changed*) also runs **that gate** now,
not at the end.

**`ROCBLAS_USE_HIPBLASLT=0` on a fresh-process comparison**, and pin the MoE expert-cache prior
(`MOE_EXPERT_HEATMAP=load`) on a MoE arm — otherwise the comparison is measuring the library or the
residency prior, not the hop (`INVARIANTS.md` §44; `GREEDY_PURITY` §89).

### 5.1 The per-hop ladder (all of it, every hop, in this order)

The cheap arms first, the exclusive ones last (`MANIFESTS.md` → *Release cycle: order, concurrency and
cost* is the same reasoning at release scale).

| # | arm | when | pass |
|---|---|---|---|
| 1 | `scripts/validate-set.sh` | **only when the hop re-cut the set** (a structural stop) | exit 0 |
| 2 | coherence: same-seed greedy text vs the previous hop's hash | always | identical, or `MOVED` + the gate that sanctioned it |
| 3 | `scripts/gate-prefill-logits.sh` (the canonical point) | always | mean KLD <= 0.005, same-top-p >= 98 % — **against the EXISTING base; never `--record` to clear a red gate** |
| 4 | `./build/bin/test-backend-ops -o FLASH_ATTN_EXT` | always | no failures |
| 5 | the gate(s) `AGENTS.md` → *Pick the gate for what you changed* names for what the hop actually touched | when the hop touched such an area | that gate's own criteria |
| 5b | **the model-load arm**, for a hop that NARROWS a capability — upstream's own `supports_op` / `offload_op` / `supports_buft` / probe change that stops accepting a type, a buft or a form | when the hop's upstream commits narrow one | one `llama-cli -m <a model whose weight type or op form the narrowing now rejects> -n 1 --single-turn` by default; add `GGML_SCHED_DEBUG=2` when the question is placement.  `test-backend-ops` builds its own tensors and CANNOT see this class: at HOP-6 the `SSM_CONV` probe stopped accepting the F16 `ple_conv1d` weight and Qwen4-35B-A3B would not load, and no ladder arm up to `test-backend-ops` noticed (`TODO` #449) |
| 6 | the cross-arch text arms: `ssh fingon` (gfx1100) and `ssh halo` (gfx1151) | when the hop touches a kernel an RDNA3_0/RDNA3_5 row selects, or a default-on path | one text across arches, or the documented per-arch difference |

> **Start the two remote builds in PARALLEL** (the maintainer, 2026-12-06): each is ~10-12 min, so `fingon`
> and `halo` must be building at the same time (two backgrounded `ssh … ~/bin/build-llama-rocm` jobs, then
> wait), not one after the other.  The bundle/fetch/checkout can be done for both first.
| 7 | `scripts/check-gpu-faults.sh` on the hop's logs | always | no real GPU fault |

**Record each PASS as evidence about the TREE**, not about the hop:

```bash
scripts/gate-evidence.sh record --tree <carry tip tree> --gate <gate> --verdict PASS --note "..."
```

Then `scripts/gate-evidence.sh check --tree <tree> --gate ...` answers "what does this tree still owe",
which is how a later release avoids re-buying the review's evidence.

**A failure at any arm stops the hop.** Attribute it before fixing it: if the arm also fails on the
*previous* hop's tree (rebuild it in the scratch tree, `scripts/scratch-tree.sh state <rev>`), the hop did
not cause it — say so in the ledger and decide separately. Do not "fix forward" a failure you have not
attributed.

---

## 6. Re-cut (only when the hop is a structural stop)

A hop is a **structural stop** when the delivery's blocks can no longer be carried forward as hunks —
upstream moved or deleted a file a block owns, or the block boundary itself must move. Symptoms: a
`modify/delete` conflict, a block whose owning file no longer exists, or a conflict whose "few lines"
resolution would cross two blocks.

The re-cut is the normal release re-cut, at the hop's upstream point:

```bash
cd ~/llama-cpp-rdna-boosts

# 6.1 start from the pristine upstream point, NEVER from the carry branch
git -C ~/llama.cpp checkout --detach rebase-261206/up     # apply-all.sh creates the branch itself
RDNA_BRANCH=rebase-261206/set bash scripts/apply-all.sh <path to ~/llama.cpp> <this repo>
#   apply-all.sh has NO --no-push; it refuses if $RDNA_BRANCH already exists (so do not pre-create
#   rebase-261206/set) and it applies patches/*.patch in name order, one `git am` commit each.  With
#   patches/0301 deleted it applies 19 blocks; it reports the tip.

# 6.2 resolve, block by block.  A block that refuses to apply is resolved in the SOURCE tree and
#     re-cut -- never by hand-editing the committed .patch (AGENTS.md -> What NOT to do)

# 6.3 the re-cut must reproduce the carry tree exactly
git -C ~/llama.cpp rev-parse rebase-261206/set^{tree}
git -C ~/llama.cpp rev-parse rebase-261206/carry^{tree}
#   different trees => a re-cut defect (T-25), not a tolerable drift
```

Then regenerate and verify:

```bash
scripts/make-patches.sh
scripts/make-release.sh            # do NOT hand-edit release.json
scripts/validate-set.sh            # checksums + fresh-tarball strict apply + file-set reconciliation
scripts/check-rung-file-sets.py    # gate 38 -- per block, against the previous release
scripts/check-credit.sh
```

**`check-rung-file-sets.py` is the one that catches a silently shrunk block** — a block can lose a file,
a `#define` or an option and still build, still pass its own text arm, and still reproduce the tree.
A `LOSS`/`SHRUNK`/`GONE` finding fails unless a decision row in `patches/FILE-SET-RETIREMENTS.tsv`
names the retirement for **this** transition. The `0301` retirement is such a row (D201).

---

## 7. Record the hop (mandatory, before you stop)

1. **`LEDGER.md`** — append the hop row (template at the top of that file). Fill every column; "not run"
   is a verdict only if the ledger says why.
2. **`HANDOFF.md`** — rewrite it. The next session starts cold from that file alone.
3. **`DECISIONS.md`** — any open question, as an open row with the exact question.
4. **`TODO.md`** — any owed measurement or deferred item, with its `#NN`.
5. **`WORKLOG.md`** — one dated entry at the top for the session's net result (newest first; roll the
   previous day to `archive/worklog/` at the first entry of a new day).
6. **Leave `~/llama.cpp` clean** — no `MERGE_HEAD`, no cherry-pick, no unmerged paths:
   ```bash
   git status && git rev-parse --git-path CHERRY_PICK_HEAD && git rev-parse --git-path MERGE_HEAD
   ```
   The last campaign was found with 10 unmerged paths, an empty `MERGE_HEAD` and a cherry-pick in
   progress — an abandoned mid-flight resolution (T-5). Never leave that.

---

## 8. Per-hop exit criteria (all must hold to close a hop)

- [ ] every commit in the hop's range is on `rebase-261206/carry`, proved by `PROCEDURE.md` §3.3 (the count,
      the subject set, the per-commit `patch-id`) — or by `hop.sh`'s own exit verification, which refuses to
      print `carried` otherwise.  **Do not check this with `git log --oneline <range> --not <carry>` — it is
      never empty after a cherry-pick carry**, because the sha is rewritten (`TRAPS.md` T-70).
- [ ] `preserve.py` exits 0, with every `RENAMED` proved reachable and every `LOST` explained or fixed
- [ ] the `all` build succeeds at the carry tip
- [ ] the coherence arm's text hash is recorded (`text: <sha256>`, or `MOVED: <why>` with the gate that
      sanctioned it)
- [ ] **the per-hop ladder (§5.1) is complete and green**, each PASS recorded with `gate-evidence.sh record`
      against the carry tip's tree
- [ ] if the hop was a structural stop: `set` tree == `carry` tree, `validate-set.sh` green,
      `check-rung-file-sets.py` green or explained by a decision row
- [ ] `LEDGER.md` row complete · `HANDOFF.md` rewritten · `WORKLOG.md` entry added
- [ ] `~/llama.cpp` clean, no merge in progress
