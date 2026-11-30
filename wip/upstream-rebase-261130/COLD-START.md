# COLD-START — resume in five minutes

A new session, no memory of the last one.  Read in this order; do not skip to the commands.

1. [`README.md`](README.md) §0 — the directive (verbatim).  **§0.1 is the direction rule:
   we ADD upstream, we do not REPLACE the delivery**; §0.2 is the guard that makes it mechanical.  Nothing below
   makes sense without it.
2. [`PROCEDURE.md`](PROCEDURE.md) §0 — the three questions for a conflict, and the `preserve.py` guard.
3. [`LEDGER.md`](LEDGER.md) — the first row that is not `DONE` is where you start.
4. [`DECISIONS.md`](DECISIONS.md) — **any `OPEN` entry at or before your stop point means STOP AND ASK**;
   there is nothing to do until the maintainer answers.
5. [`TRAPS.md`](TRAPS.md) Part 1 (merge mechanics) and Part 3 (the measured facts).  Parts 2 and 4 as needed.

---

## Where the ladder is right now (2026-11-30, end of the hop-2 B2/C2 session)

**HOP 2 IS CLOSED.**  Phase A carried `A074`-`A079` (the structural stop `A079` = upstream's *GDN: use replay
instead of rollback* resolved under **D102 = option 1**, the union); **B2 re-cut the patch set at `P` = `d35dc4d9e`
with `T` = `2026bee3dfade8699d172edbbdf059d4e7772eeb` as the byte-equality oracle — TREE ORACLE OK on the first
complete pass — and C2 re-cut the artifacts and the metadata.**

* `rebase-261130/recut` = `aa463c85b` (19 blocks on `d35dc4d9e`), tree `2026bee3d…` = `T`; closure **0**; every
  block's **file set is identical to the r383 chain's** (the direct check that the attribution did not shift).
* `rebase-261130/carry` was re-pointed at `recut` (same tree, new ancestry).
* `release.json` = **`v18-d35dc4d9e-r385`**, base `d35dc4d9e` / tree `9b25f1aaa`, **tip `7f4b20cca`** (the
  `apply-all.sh` product on a throw-away clone, reproduced twice — *not* the recut chain's own tip), tree
  `2026bee3d`, optional trees `5f75ff0c4` / `07735b9c7`, cumulative `513dde306`.
* `validate-set.sh` **green**, `preserve.py` **PASS** (0 lost; envs 484 → 485 = `LLAMA_RS_REPLAY`, defines
  154 → 158, files/files/options unchanged), `check-rung-file-sets.py` 0 unexplained / 5 new (the hop's own
  additions).  `~/bin/build-llama-rocm` green on the applied set.
* The risky, reusable fact this session bought: the reverse-delta must be **`git apply -R --3way`**, never
  `patch -R` (`INVARIANTS.md` `r384-wip`; a fuzzy `patch -R` deleted delivery lines silently on
  `gated_delta_net.cu`).  Full account: `LEDGER.md` §"Hop 2 — B2/C2".

**NEXT ACTION: resume Phase A at `A080`.**

```bash
cd ~/llama.cpp && git checkout rebase-261130/carry && git status --short   # must be empty
next=$(git rev-list --reverse --no-merges master ^rebase-261130/carry | head -1)
# expect 38b9cad71d14fa69b20393f42ebcd22ced77934e : quantize : make local const static for MSVC (#32902)
```

Then climb as `PROCEDURE.md` §2 says, one merge + one ledger row per commit, `preserve.py` at every hop and a
per-merge line-level check whenever a merge is more than trivial.  **The next decision stop is D103 (ord 135,
`62d6c8cb3` *ggml: allow input async copies*), which is still `OPEN`** — probe it, abort, characterise it under
"the STOP, characterised", and ask; do not resolve it.  D102's port-to-replay stays out of scope (`TODO` #401) and
**no hop may flip `rs_replay`'s default**.

**Do not re-ask, they are settled:** D110 (the revision advances per hop) and the `optional/` re-cut at every hop.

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
git log --oneline -1 rebase-261130/carry          # = rebase-261130/recut (aa463c85b after hop 2)
git rev-parse rebase-261130/carry^{tree}          # must equal release.json.tree (2026bee3d after hop 2); .tip is 7f4b20cca, same tree
cd ~/llama-cpp-rdna-boosts
git log --oneline -1                             # the hop commit (261130.013)
jq -r '.release,.base,.tip,.tree' release.json   # v18-d35dc4d9e-r385 / d35dc4d9e / 7f4b20cca / 2026bee3d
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
