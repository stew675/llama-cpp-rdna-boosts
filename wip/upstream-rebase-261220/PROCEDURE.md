# PROCEDURE — the operating manual for one hop

A **hop** = (A) carry upstream commits into the delivery tree until the hop's target, (B) resolve and build,
(C) re-cut the block set **if** the hop is a structural stop, (D) record. Then the next hop starts.

This file is command-level. The *why* is [`README.md`](README.md); the hop list is [`HOP-PLAN.md`](HOP-PLAN.md);
the scars are [`TRAPS.md`](TRAPS.md).  It is the same manual as
`archive/work/upstream-rebase-261216/PROCEDURE.md`, with this delta's structural differences called out in §0.1.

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
(`AGENTS.md` rules 12/13/14). The answer may well be "measure it" — then keep both and record the owed A/B.

### Forbidden, by name

`git checkout --ours <file>` · `git checkout --theirs <file>` · a `git merge-file` whole-file take ·
"take upstream's version and re-apply our diff" · any resolution whose justification is a *sentence* rather
than a measurement or a `static_assert`/census proof.

`--ours`/`--theirs` on a **hunk** while reading the surrounding code is fine and normal; the ban is on
resolving a *region or file* without enumerating its differing lines.

### 0.1 The structural differences this delta brings (port mechanics, not decisions)

1. **`tests/test-backend-ops.cpp` is DELETED by upstream at `ef5421c58` (HOP-7) and split into
   `tests/test-backend-ops/{attention,conv,fusion,gemm,recurrent,other,common,main,example}.cpp`.** The
   delivery modifies the old file in blocks `0000`, `0004`, `0006` (harness hooks `LLAMA_TEST_SEED`,
   `LLAMA_TEST_OP_NMSE`, `GDN_DBG_*`; `GGML_OP_HC_MIX` and other new-op tests; q8_0/q4_0 K/V attention
   cases; MMB dense/routed cases). A cherry-pick of `ef5421c58` stops on a **modify/delete** conflict.
   **Never resolve by resurrecting the old file or by dropping the commit.** Take upstream's split tree and
   port every delivery test/helper to the correct new group file (`common.{cpp,h}` for harness hooks,
   `fusion.cpp` for whole-graph/fusion tests, `attention.cpp` for FA, `gemm.cpp` for MUL_MAT/MMB, `other.cpp`
   for the remaining ops). Verify every delivery `+` line survives (T-74). `tests/CMakeLists.txt` follows the
   new sources.
2. **Upstream `775593b4b` (HOP-7) adds CUDA support for TQ1_0/TQ2_0 — the same quant types delivery block
   `0009` owns** (contributor PR #358, whole-cloth authorship, `gate-tq.sh`). Do not replace, renumber or
   narrow the delivery's TQ types/predicates/instances. Union where feasible, classify each differing line;
   if the paths compete for the same dispatch, this is a **D401** stop-and-ask. Run `gate-tq.sh`.
3. **`ggml/src/ggml-cuda/fusion.cu` / `fusion.cuh` remain deleted in the delivery.** Block `0011` owns the
   dispatcher in `ggml-cuda-try-fuse.cu` / `.cuh` and `fusion-predicates.cuh`. If a cherry-pick touches the
   deleted files, port the hunk by hand into `ggml-cuda-try-fuse.*` (or the owning kernel file) and `git rm`
   the conflicted `fusion.cu`/`fusion.cuh` path. The upstream MoE-cache Gate/Up/Swiglu hunk (`4fd791031`) is
   upstream's cache, **not** the delivery fusion dispatcher — keep it there.
4. **Upstream `b8cf501a3` (HOP-8) moves `create_memory` from `llama-model.cpp` into the model classes**
   (31 files: every `src/models/*.cpp`, `models.h`, `llama-model.*`). The delivery owns the model loader /
   graph-context hooks in blocks `0000`/`0012` and heavily rewrote `qwen4exp.cpp`. A large move is where a
   semantic auto-merge silently loses a delivery hook (T-30). Read every `src/models/*` hunk and re-home the
   delivery's loader/graph hooks into the moved method; run `preserve.py` and a model-load arm.
5. **Upstream `c000059b9` (HOP-7) declines shared compute buffers on tensor splits; the delivery already
   declines Meta sharing** (r563, issue #562, `LLAMA_SHARE_COMPUTE_BUFFERS=0` arm). Union the predicates;
   do not let one hide the other. Verify with `gate-meta-slot.sh` and the `graphs reused` census.
6. **Upstream `a537382b2` (HOP-8) pauses/recomputes a request when the unified KV cache is full**, and
   `7de71dc21` (HOP-5) shares prefix prompts across slots. Both land on delivery block `0016`'s server
   admission / KV full-stop / parking / slot-scheduler code. One union with the delivery's priority; never
   drop a delivery gate arm.
7. **Upstream `77ea610b2` (HOP-6) separates the NextN hidden-state width from `n_embd_out`**, colliding with
   the delivery's `n_embd_out_impl` (r486/gate-embeddings). Keep both capabilities; widen, do not rename.
8. **Upstream `0c93da0d7` (HOP-4) adds `--moe-cache-fit` and touches 18 shared files** (`common/arg.cpp`,
   `common/common.*`, `common/fit.*`, `llama-context.*`, `llama-ext.h`, `llama-model.*`, `llama-moe-cache.*`,
   `server-context.cpp`). Keep upstream's engine whole/separate/dormant (D402); union the CLI/help/fit
   plumbing without changing the delivery defaults; regenerate the generated docs (`scripts/check-gen-docs.sh`).

---

## 1. The branches, and why there are three of them

All campaign branches live in `~/llama.cpp` and are prefixed `rebase-261220/`.

| branch | is | purpose |
|---|---|---|
| `master` | pristine upstream mirror, ff'd to `origin/master` | **never** carries delivery code |
| `rebase-261220/up` | a pristine upstream commit | the hop's upstream anchor (**no** delivery code) |
| `rebase-261220/carry` | `up` + the whole delivery, as a *carry chain* | the union tree under construction; the ladder climbs this |
| `rebase-261220/set` | `up` + the delivery **re-cut as blocks** | what a re-cut produces; equals `carry`'s tree when the re-cut is honest |
| `rdna-boosts` | the released fork branch | untouched until a release is cut; == `release.json.tip` (`fe15904dd`) |

**Rule:** `carry` and `set` must have the **same tree** at every hop boundary. A difference is a re-cut defect
(T-25) — the carry chain has upstream's commits as separate steps, the set has the delivery's blocks as
separate steps, but the union is one tree.

`~/llama.cpp`'s working checkout is the *canonical* source path — the one ccache is warm for — so work happens
**there**, switching states, never in a new worktree (`AGENTS.md` → *Build the fork*).

---

## 2. Hop setup (once per hop)

```bash
cd ~/llama.cpp
git status                       # MUST be clean; no CHERRY_PICK_HEAD/MERGE_HEAD (T-5)
git rev-parse --abbrev-ref HEAD   # expected: rebase-261220/carry

# 2.1 the hop's upstream point, from HOP-PLAN.md
HOP_LAST=<sha of the hop's last upstream commit>
git branch -f rebase-261220/up "$HOP_LAST"

# 2.2 the carry branch for this hop starts at the previous hop's carry tip
git checkout -B rebase-261220/carry <previous carry tip, or fe15904dd for HOP-1>

# 2.3 what will collide in this hop (write it down in the ledger)
git merge-tree --write-tree --name-only rebase-261220/carry "$HOP_LAST" \
  | awk 'NR==1{next} /^$/{exit} {print}' > ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/work/hop-<N>-conflicts.txt
wc -l < ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/work/hop-<N>-conflicts.txt
# and the hop's COMMIT COUNT -- §3.3's verification compares against it
git rev-list --count <previous carry tip>.."$HOP_LAST"
```

`git merge-tree` is read-only and cheap — use it to **size** a hop before committing to it, and prefer moving
the hop boundary earlier if the conflict set is bigger than the hop's remaining session budget.

---

## 3. Carry the hop (the climb itself)

Carry **one upstream commit at a time**. `tools/hop.sh` does this and stops at the first conflict:

```bash
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/tools/hop.sh <first>..<last>
```

It is equivalent to, for each commit in order:

```bash
git cherry-pick -x "$c"
```

and on conflict it stops, leaving the conflict for you (`git status` shows the paths).

**The tool's contract:** records `range=` and `start=` in `$(git rev-parse --git-dir)/hop-range`; `--continue`
finishes the pending pick and carries the rest of the range (skipping commits already carried, by their `-x`
trailer); treats a genuinely empty pick as already on the tree and records `skipped=<sha>`; **refuses** a pick
git declines to start; and **verifies the whole range before printing `carried -- tree`** (every commit carries
its `-x` trailer or a skip record, or it exits 2 and lists what is missing).

**Exit codes:** `0` = the whole range carried (verified), `2` = stopped at a conflict (resolve, then
`--continue`) or the range was found not fully carried, `1` = refused (dirty tree, wrong branch, no upstream
branch, range not on it, no recorded hop to resume).

**Why one at a time, not one `git merge`:** a single merge produces the whole hop's conflict set at once, with
upstream's intent for each hunk no longer visible. Per-commit carrying keeps each conflict attached to the
commit that caused it.

### 3.1 Resolving one conflict

1. **Read the whole hunk and its context**, in both parents:
   ```bash
   git show :2:<path> | sed -n '<a>,<b>p'   # ours   = the delivery
   git show :3:<path> | sed -n '<a>,<b>p'   # theirs = upstream
   ```
2. **Enumerate** the differing lines and classify each: *added upstream capability* · *union* ·
   *decision D4xx*.
3. Apply Q1/Q2/Q3. Default to union.
4. For a `tests/test-backend-ops.cpp` modify/delete: take upstream's split directory and port every delivery
   test/hook to its group file; stage the deletion of the old `.cpp`. Never recreate it.
   For `fusion.cu`/`fusion.cuh` modify/delete: port the hunk into `ggml-cuda-try-fuse.cu` / `.cuh` (or the
   owning kernel file), then `git rm` the conflicted `fusion.cu`/`fusion.cuh` path.
5. `git add <path>` then `tools/hop.sh --continue` (or `git cherry-pick --continue`) — **without editing the
   message** (`-x` already recorded the upstream sha).

**If the resolution needs a decision →** `git cherry-pick --abort && rm -f .git/hop-range` (safe while
nothing is staged), write the `DECISIONS.md` row, ask, and move the hop boundary to just before that commit
so the hop still closes.

### 3.2 After every text-level merge, grep the symbols back in

`git cherry-pick` can drop whole *definitions* while keeping their call sites (T-2). After resolving a file,
grep every relocated symbol by name:

```bash
git show :2:<path> | grep -oE '^[A-Za-z_][A-Za-z0-9_]*\(' | sort -u > /tmp/ours.syms
git show :3:<path> | grep -oE '^[A-Za-z_][A-Za-z0-9_]*\(' | sort -u > /tmp/theirs.syms
comm -23 /tmp/ours.syms /tmp/theirs.syms   # symbols only the delivery had -- all must still exist
```

For indented symbols use the wider `[A-Za-z_][A-Za-z0-9_]*\(` form and check each hit in the resolved file.

**Per-line delivery check (T-74):** for every file both sides touched, take the delivery's `+` lines
(`git diff <base> <delivery tip> -- <file> | grep '^+'`) and require each to be present verbatim
(`grep -Fxq`), accounting for every missing line individually. A re-expressed signature/launch line is
acceptable; a whole lost block is not.

### 3.3 Verify the carry — mechanically, never by eye

```bash
# 1. the count: the hop added exactly N commits
git rev-list --count <prev carry tip>..HEAD

# 2. the subjects: the carried set is the upstream set
diff <(git log --format=%s <range> | sort) <(git log --format=%s <prev carry tip>..HEAD | sort)

# 3. content: only RESOLVED commits may differ from upstream's content
#    (git patch-id --stable folds index/hunk offsets -- do NOT use it as a resolution test, T-72)
```

**The strongest T-3 check:** for every file both sides touched, the delivery's own `+`/`-` **line multiset**
must be identical whether measured `base→<delivery set tip>` or `upstream→carry`. **Measure the LEFT side from
the delivery set's tip (`release.json.tip` = `fe15904dd`), not from the previous hop's carry tip** (T-72):

```bash
base=c4b6890f8; setref=fe15904dd; up=<this hop's last commit>
for f in $(comm -12 <(git diff --name-only $base $setref | sort) \
                   <(git diff --name-only $base $up     | sort)); do
    d1=$(git diff $base $setref -- "$f" | grep -E '^[+-]' | grep -v '^[+-][+-][+-]' | sort | md5sum)
    d2=$(git diff $up HEAD      -- "$f" | grep -E '^[+-]' | grep -v '^[+-][+-][+-]' | sort | md5sum)
    [ "$d1" = "$d2" ] && echo "OK      $f" || echo "DIFFERS $f"
done
```

A `DIFFERS` is a delivery line lost, duplicated or re-expressed by an auto-merge — read that file's hunks
before going further. **Grade it by counting the delivery-side (`<`) lines of the two multisets, not by the
file name**: 0 means every delivery line survived (the difference is upstream's own lines — one ledger
sentence); anything above 0 is a lost or re-expressed delivery line and stops the hop.

**FORBIDDEN:** `git log --oneline <range> --not <carry>` as an "all carried?" test (T-70).

---

## 4. The guard — run it at every hop, never skip it

Run from **`~/llama.cpp`** (the refs live there):

```bash
cd ~/llama.cpp
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/tools/preserve.py \
    --before <prev upstream point> <prev carry tip> \
    --after  <this upstream point> <this carry tip>
```

* **`LOST` → STOP.** Find the hop step that dropped it (`git log -S<name> rebase-261220/carry`).
* **`RENAMED` → not a failure, but not free.** The tool proves reachability; a rename nothing calls is `LOST`.
* **`UNREACHABLE DEAD WEIGHT` → remove it** (cleanup, record it as such in the ledger).

---

## 5. Build, coherence, and THE PER-HOP LADDER (every hop)

```bash
cd ~/llama.cpp && ~/bin/build-llama-rocm        # the `all` profile; 6-10 min cold, ~10 s warm
```

A build failure is not automatically the hop's fault — check whether the previous carry tip built. Do not
"fix forward" an unattributed failure.

**Coherence arm** (same-seed greedy text identical to the previous hop's tree):

```bash
HIP_VISIBLE_DEVICES=0,1,2 ./build/bin/llama-cli \
  -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf \
  -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 20 \
  --seed 42 --temp 0 --no-display-prompt --single-turn
```

No `-lv` on a text arm. Hash with `scripts/extract-generated.py` — never `sed`/`grep`. A hop in a spine area
runs that gate too. `ROCBLAS_USE_HIPBLASLT=0` on fresh-process comparisons; pin `MOE_EXPERT_HEATMAP=load` on
MoE arms.

### 5.1 The per-hop ladder (all of it, every hop, in this order)

| # | arm | when | pass |
|---|---|---|---|
| 1 | `scripts/validate-set.sh` | only when the hop re-cut the set | exit 0 |
| 2 | coherence: same-seed greedy text vs previous hop's hash | always | identical, or `MOVED` + the gate that sanctioned it |
| 3 | `scripts/gate-prefill-logits.sh` (canonical point) | always | mean KLD ≤ 0.005, same-top-p ≥ 98 % — against the EXISTING base; never `--record` to clear a red gate |
| 4 | `./build/bin/test-backend-ops -o FLASH_ATTN_EXT` | always | no failures |
| 5 | the gate(s) `AGENTS.md` → *Pick the gate for what you changed* names for what the hop touched | when applicable | that gate's criteria |
| 5b | model-load arm for a hop that NARROWS a capability (`supports_op`/`offload_op`/`supports_buft`/probe reject) | when applicable | one `llama-cli -m <affected model> -n 1 --single-turn` by default; add `GGML_SCHED_DEBUG=2` for placement |
| 6 | cross-arch text arms: `ssh fingon` (gfx1100) and `ssh halo` (gfx1151) | when the hop touches a kernel those arches select, or a default-on path | one text across arches, or the documented per-arch difference; start both remote builds in PARALLEL |
| 7 | `scripts/check-gpu-faults.sh` on the hop's logs | always | no real GPU fault |

**Record each PASS as evidence about the TREE:**

```bash
scripts/gate-evidence.sh record --tree <carry tip tree> --gate <gate> --verdict PASS --note "..."
```

**A failure at any arm stops the hop.** Attribute it before fixing it (rebuild the previous tree in the
scratch tree if needed).

---

## 6. Re-cut (only when the hop is a structural stop)

A hop is a **structural stop** when the delivery's blocks can no longer be carried forward as hunks —
upstream moved or deleted a file a block owns, or the block boundary itself must move. Symptoms: a
`modify/delete` conflict on a file the delivery owns, a block whose owning file no longer exists, or a
conflict whose "few lines" resolution would cross two blocks.

```bash
cd ~/llama-cpp-rdna-boosts

# 6.1 start from the pristine upstream point, NEVER from the carry branch
git -C ~/llama.cpp checkout --detach rebase-261220/up
RDNA_BRANCH=rebase-261220/set bash scripts/apply-all.sh <path to ~/llama.cpp> <this repo>
#   apply-all.sh refuses if $RDNA_BRANCH already exists (so do not pre-create it) and applies patches/*.patch
#   in name order, one `git am` commit each.

# 6.2 resolve, block by block.  A block that refuses to apply is resolved in the SOURCE tree and
#     re-cut -- never by hand-editing the committed .patch (AGENTS.md -> What NOT to do)

# 6.3 the re-cut must reproduce the carry tree exactly
git -C ~/llama.cpp rev-parse rebase-261220/set^{tree}
git -C ~/llama.cpp rev-parse rebase-261220/carry^{tree}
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

1. **`LEDGER.md`** — append the hop row.
2. **`HANDOFF.md`** — rewrite it so the next session starts cold.
3. **`DECISIONS.md`** — any open question, as an open row with the exact question.
4. **`TODO.md`** — any owed measurement or deferred item, with its `#NN` (ask first).
5. **`WORKLOG.md`** — one dated entry at the top for the session's net result.
6. **Leave `~/llama.cpp` clean** — no `MERGE_HEAD`, no cherry-pick, no unmerged paths:
   ```bash
   git status && git rev-parse --git-path CHERRY_PICK_HEAD && git rev-parse --git-path MERGE_HEAD
   ```
7. Commit the campaign records on the delivery repo's `rebase-261220` branch.

---

## 8. Per-hop exit criteria (all must hold to close a hop)

- [ ] every commit in the hop's range is on `rebase-261220/carry` (proved by `hop.sh` or §3.3)
- [ ] `preserve.py` exits 0, every `RENAMED` proved reachable, every `LOST` explained or fixed
- [ ] the `all` build succeeds at the carry tip
- [ ] the coherence arm's text hash is recorded (`text: <sha256>`, or `MOVED: <why>` with the gate)
- [ ] the per-hop ladder (§5.1) is complete and green, PASSes recorded with `gate-evidence.sh record`
- [ ] if the hop was a structural stop: `set` tree == `carry` tree, `validate-set.sh` green,
      `check-rung-file-sets.py` green or explained by a decision row
- [ ] `LEDGER.md` row complete · `HANDOFF.md` rewritten · `WORKLOG.md` entry added
- [ ] `~/llama.cpp` clean, no merge in progress
