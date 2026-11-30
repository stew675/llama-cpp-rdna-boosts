# COLD-START — resume in five minutes

A new session, no memory of the last one.  Read in this order; do not skip to the commands.

1. [`README.md`](README.md) §0 — the directive (in substance).  **§0.1 is the direction rule:
   we ADD upstream, we do not REPLACE the delivery**; §0.2 is the guard that makes it mechanical.  Nothing below
   makes sense without it.
2. [`PROCEDURE.md`](PROCEDURE.md) §0 — the three questions for a conflict, and the `preserve.py` guard.
3. [`LEDGER.md`](LEDGER.md) — the first row that is not `DONE` is where you start.
4. [`DECISIONS.md`](DECISIONS.md) — **any `OPEN` entry at or before your stop point means STOP AND ASK**;
   there is nothing to do until the maintainer answers.
5. [`TRAPS.md`](TRAPS.md) Part 1 (merge mechanics) and Part 3 (the measured facts).  Parts 2 and 4 as needed.

---

## Where the ladder is right now (2026-11-30) — **`A158` is carried and green; the ladder is STOPPED at `A159`, where D104 is OPEN**

**`A080`-`A158` are carried and green.**  `rebase-261130/carry` = **`2ab780e9b`**, tree **`a45c998f1`**, clean, **no
`MERGE_HEAD`**.  `A159` = `94a1e4b72` (*CUDA: refactor & deduplicate FA data loading*) is **D104**, probed and
aborted cleanly — **27 conflicted paths, 70 content regions plus 17 path-level ones** — and its shape, its three
options and what it owes are [`DECISIONS.md`](DECISIONS.md) §"D104 — the STOP, characterised".  **An `OPEN` entry at
the stop point means STOP AND ASK: there is nothing to climb until the maintainer answers.**

* `release.json` = **`v18-d35dc4d9e-r385`**, `patches/` = hop 2's re-cut — **both unchanged by the `A` work**
  (D110).  `rebase-261130/recut` names hop 2's re-cut (`aa463c85b`, tree `2026bee3d`) and is one hop stale by
  design.
* **The next `B` owes a `patches/FILE-SET-RETIREMENTS.tsv` row** for the retired `GGML_SCHED_EVENTS` (block `0000`),
  or `check-rung-file-sets.py` reads the env-var loss as unexplained.
* `carry`'s tip also carries two delivery changes made outside a merge: the `fixups` commit (`5ca4e8640`) and the
  `GGML_SCHED_EVENTS` retirement (`8b9a7f94c`, the maintainer's D103 ruling), plus one hand union that arrived as a
  port (`A156`, `A158`).
* Green at the stop: whole-set `all` build, H0 text arms (`1c5d32ac537d` 4B 1-GPU `-sm layer`, `627b2ebd7792`
  35B-A3B `-ncmoe 24` 2-GPU `-sm tensor`), `preserve.py` **PASS** (0 lost).

**NEXT ACTION — get D104's answer, then implement it.**  Whatever is decided, it owes the **134-shape
`test-backend-ops perf -o FLASH_ATTN_EXT`** A/B against the r383 structure (`TRAPS.md` T-30: the two-instantiation
`kv_rows` loader is worth up to 8× and no gate sees it) — and if option 1 is chosen, `generate_cu_files.py`'s
instance forms are regenerated, never hand-merged (`TRAPS.md` T-8).  When the merge lands, the ladder continues at
`A160` (the next `OPEN` decisions are D105 at ord 183 and the later ones — check `DECISIONS.md` before each rung).

**Do not re-ask, they are settled:** D110 (the revision advances per hop), the `optional/` re-cut at every hop, D102
(the snapshot engine stays live; the replay port is `TODO` #401), D103 sub-question 1 (retire `GGML_SCHED_EVENTS`) and
sub-question 2 (keep the `pipeline_parallel` bracket).

**`preserve.py` reminder (`TRAPS.md` T-43):** pass the **ladder position** as the after-upstream
(`--after c94333133 2ab780e9b`), never `master`'s tip, or a clean hop reads 6 phantom losses.

---

## Where the ladder was at the end of the hop-1 carry session (2026-11-30, superseded by the section above)

`rebase-261130/carry` = **`bdb21c448`** = ord **`A073`** (`239242322` `ggml: compact bias on the existing
FLASH_ATTN_EXT`), tree `ebe249334` — the campaign's first structural stop, **resolved by decision D101 = option A**
(the fork's `FLASH_ATTN_EXT` slots moved to `src[8..10]`, `GGML_MAX_SRC` 10 -> 12, upstream's bias keeps
`src[6..7]`).  **Next action: Phase B, the re-cut at `P` = `239242322`** — the method and the ownership map are in
`LEDGER.md` §"B1 — the re-cut, how far the probe got"; the probe was aborted cleanly, so `rebase-261130/recut`
does not exist and nothing is half-applied.
`A001`-`A072` are carried and green (72 merges, 10 of them ports; `preserve.py` **PASS**, a per-merge line-level
check **PASS**, `llama-cli`/`llama-bench` build at A072).  **`A073` (`239242322`, FA compact bias) is the first
structural stop: D101 is OPEN and the ladder is stopped there** — the collision was probed and aborted, its shape
is in `DECISIONS.md` D101 ("the STOP, characterised") and the ledger's `A073` row.  No `recut` branch exists yet
and nothing is half-resolved.  Do not climb past A073 until the maintainer answers D101.

---

## The 30-second state check

```bash
cd ~/llama.cpp
git log --oneline -1 master                       # the pinned snapshot (81a22ceb7 at campaign start)
git log --oneline -1 rebase-261130/carry          # the climb's tip (2ab780e9b = A158; the ladder is stopped at A159)
git rev-parse rebase-261130/carry^{tree}          # a45c998f1 (NOT release.json.tree: an A-only section moves no patch)
jq -r '.release,.base,.tip,.tree' ~/llama-cpp-rdna-boosts/release.json   # v18-d35dc4d9e-r385 / d35dc4d9e / 7f4b20cca / 2026bee3d
cd ~/llama-cpp-rdna-boosts
git log --oneline -1                             # the delivery repo's record commit (261130.016)
./wip/upstream-rebase-261130/scope.sh             # ~5 min; re-measures the surface, rewrites the TSVs
```

If `master` moved since the ledger's last entry: `git merge --ff-only origin/master`, re-run `scope.sh`,
append the new tail to `SCOPE.md` §4, and keep climbing — the ladder is **ordinal**-based, so new commits are
simply more `A` steps at the end.

If `carry`'s tree does **not** match the ledger's recorded tree, the last session left a half-resolved state:

```bash
git status --short          # any unmerged path or a MERGE_HEAD means: finish it or reset it, never leave it
git rev-parse -q --verify MERGE_HEAD && echo "a merge is in progress"
```

---

## The commands, in one block

```bash
# --- Phase A: carry one upstream commit -------------------------------------
cd ~/llama.cpp && git checkout rebase-261130/carry
next=$(git rev-list --reverse --no-merges master ^rebase-261130/carry | head -1)
git log --oneline -1 "$next"                      # confirm it is the next ordinal in CONFLICT-MAP.tsv
git merge --no-ff --no-edit "$next"
#   clean        -> ledger row CLEAN, next commit
#   mechanical   -> resolve by UNION / delivery+capability (PROCEDURE §0), commit, ledger row PORT
#   structural   -> resolve by hand (that resolution is the oracle), commit, ledger row STOP, go to B

# --- Phase B: re-cut at the stop commit P -----------------------------------
T=$(git rev-parse rebase-261130/carry^{tree}); P=$(git rev-parse rebase-261130/carry)
git checkout -B rebase-261130/recut "$P"
for f in ~/llama-cpp-rdna-boosts/patches/*.patch; do
  GIT_EDITOR=true git am -3 "$f" || break         # resolve, git add, GIT_EDITOR=true git am --continue
done
test "$(git rev-parse HEAD^{tree})" = "$T" && echo "TREE ORACLE OK" || echo "TREE ORACLE MISMATCH"
python3 ~/llama-cpp-rdna-boosts/scripts/check-block-closure.py    # must print 0

# --- Phase C: artifacts, guard, validate, commit ---------------------------
cd ~/llama-cpp-rdna-boosts
./wip/upstream-rebase-261130/preserve.py --before <up_before> <carry_before> --after <P> rebase-261130/recut
scripts/make-patches.sh && scripts/make-release.sh && scripts/validate-set.sh
git add -A && git commit -m "rebase hop <n>: re-cut at <P> ..."
cd ~/llama.cpp && git checkout rebase-261130/carry && git reset --hard rebase-261130/recut
```

(Phase C's `git reset --hard` is safe and expected: the recut tree **is** `T`, only the ancestry moves.)

---

## Things that will make you think something is broken when it is not

| symptom | truth |
|---|---|
| `master`'s tip is dated 2026-11-30 but the delivery's `rdna-boosts` branch looks months old | the fork's commits are stamped from their author dates by design (`AGENTS.md` → Pushing policy trap (d)) |
| a pristine (no-delivery) build hangs on its first GPU compute | the VMM/address-reserve path the delivery reverts; build it with `-DGGML_HIP_NO_VMM=ON` (T-13) |
| a multi-device arm aborts at load with `ROCm error: invalid kernel file` | an unpinned `HIP_VISIBLE_DEVICES` picked up the iGPU (T-21) |
| the width probe reads FAIL | a known, un-owned, hoisted defect — not necessarily your hop (T-39a) |
| an IQ3_S / UD-quant prefill aborts | the known MMB dense-prefill defect `TODO` #397, not a re-base regression (T-38) |
| `preserve.py` reports a lost env var / file / `#define` | **that is a replacement.**  Revert the resolution; do not `--accept` it without a decision (D100) |
| `git am -3` stops on `0000` | expected: the strict apply cannot match on a moved base.  `-3` is the path |
| a block "applies but the tree disagrees" | the hunk landed in the wrong layer; fix with `git rebase -i` on the 19-commit chain, never by editing a patch file |

---

## Where the campaign's own history lives

* `LEDGER.md` — every step, with the preserved/gates verdicts.
* `DECISIONS.md` — the register; `OPEN` = a stop.
* `SCOPE.md` §4 — the snapshot's tail, appended whenever `master` moves.
* `WORKLOG.md` (delivery repo) — the dated record; this campaign's entries are `261130.003` onward.
* `wip/upstream-rebase-261129/` — the abandoned campaign.  **Read it for its traps only**
  (distilled into `TRAPS.md`); do not follow its method, and do not treat its rung numbers as a comparison
  (its base is 22 commits behind this campaign's snapshot, `TRAPS.md` T-42).
