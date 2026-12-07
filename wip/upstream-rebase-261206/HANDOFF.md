# HANDOFF — read this first in a new session

**Rewritten at the end of every session.**  If this file and `LEDGER.md` disagree, the ledger wins and this file is
stale — fix it before starting.

---

## 0. The one-line state

**The campaign is COMPLETE up to the release stop: the climb carried 169/169 upstream commits, the set was RE-CUT at
`8e821c729`, the block chain reproduces the carry tree exactly (`ab818602b`), the whole-release ladder is green, and
`fork-refresh.sh --build --gates` passes WITHOUT `--push`.**  **Nothing is tagged, nothing was pushed to the fork,
and no container image was published** — that is the pause contract (§3).  The maintainer runs their own manual
tests against the prepared tree and gives an explicit go-ahead for the tag and the push.

| | |
|---|---|
| **the cut** | base **`8e821c729`** (tree `746e9b3cf3`), default tree **`ab818602b846f4c18f279747140b6833f518f44a`**, deterministic tip **`b46f15a1ddc2d34147761fa1b0808616e33e6a42`**, 18 official `0000`-`0017` + temporary `0300`, 2 optional |
| **`release.json`** | written by `make-release.sh`; `release` reads `v18-8e821c729-r445` **as a planned value only** — the revision number is the maintainer's to set (§2) |
| **carry / set** | `rebase-261206/carry` = `870d4521e` (tree `ab818602b`); `rebase-261206/set` = the re-cut 19-block chain (**same tree**); `rebase-261206/det` is the superseded r444 chain; `recut-backup` is the first rebase pass (the audit trail) |
| **records** | `WORKLOG.md` 261207.004 is the net result; `LEDGER.md` -> *The re-cut — 2026-12-07, DONE*; `patches/README.md` -> *The 261206 re-base re-cut*; five D207 rows in `patches/FILE-SET-RETIREMENTS.tsv` |

## 1. What is DONE (do not re-buy any of it)

Every PASS is recorded against the final tree — `scripts/gate-evidence.sh show --tree ab818602b` is the list.  The
final tree **is** the carry tree, so the arms recorded on `ab818602b` during HOP-10/HOP-11 still apply (rule 0: a
PASS is a fact about a tree): `fa-opmatrix` 7760/7760, `MUL_MAT type_a=f8_e4m3` 132/132, `ADD_ID` 73/73, `MUL_MAT_ID`
1506/1506 (direct arm), `gate-gather-mask` 10/10, `gate-host-pool` 61/61, `gate-gdn-epi`, `gate-prefill-logits`,
`check-gen-docs`, `check-shlib-symbols` 24/24, `check-gpu-faults`, `coherence` `1c5d32ac537d`.

Re-measured on the re-cut: `validate-set` PASS (strict 19/19, tree `ab818602b`), rung file-sets **0 unexplained**,
credit 0 debt, **gate 47** PASS (optional tree `359823f1a3` builds, 16/16 libs), **MTP four-axis** PASS (acceptance
0.55041/0.81569/0.90309/0.99200, draft-mtp >= none on all four, prose `plain == draft-mtp` `e0b8d95648be`),
**cross-arch `aa6691ba9089`** on gfx1100 + gfx1151 **from the final tree**, `check-offline-tests` **REPORTED**
(delivery's 4 tests green; 4 arms exempt for missing packages; ONE red = `TODO` #414), `fork-refresh --build --gates`
PASS.  `check-gpu-faults` is clean for the session window (the 08:07 journal faults are HOP-11's).

## 2. The pause report's open points (the maintainer decides)

1. **The revision number.**  `git tag --list 'v*-r*' | sort -V | tail -1` reads **`v18-919794500-r383`** (the tags
   sort by base sha, not by revision), so the next cut is **`r445` by sequence** and **`r384` by the tags**.  ASK;
   do not infer.  `release.json` carries `r445` provisionally.
2. **D208** — confirm the `dst == nullptr` contract (the delivery's own `MUL_MAT_ID` consumers pass no dst, so no
   skipped-slot zeroing blocks are launched; unreachable in every graph this tree emits).
3. **`TODO` #453** — two `MUL_MAT_ID` shapes fail ONLY under the multi-token verify-graph capture, after upstream's
   skipped-slot cases have run (the direct arm is 1506/1506, `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1` clears it).  Fix
   the capture path or accept it as a limitation.
4. **`TODO` #414** — `test-quant-type-selection` (13/33 ftype sections, MXFP4_MOE override count 402 vs 306): the
   policy-vs-test decision (regenerate the snapshot + document the rule, or fix the dispatch).  Gate 49's one red.
5. **D206 / `TODO` #450** — `gate-prefill-fairness.sh`'s `share split` criterion is a release gate and a ~40 % coin
   flip on BOTH trees; still OPEN, still not blocking.
6. **`TODO` #444** — `gate-fused-probe-splits.sh`'s fixture ladder aborts on this box (pre-existing, VMM-only).

## 3. THE RELEASE STOP — the exact commands the go-ahead runs

```bash
# 1. the fork branch (PERSONAL fork only, never upstream), then confirm the tip
cd ~/llama-cpp-rdna-boosts && scripts/fork-refresh.sh --push
gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha   # must equal release.json.tip

# 2. the tag (revision number per §2; set it in release.json first with make-release.sh --release)
git -C ~/llama-cpp-rdna-boosts tag -a v18-8e821c729-r445 -m "..." && git push origin v18-8e821c729-r445

# 3. the images: the worker watcher picks the tag up off-host (~10 min), then VERIFY it resolved
scripts/build-containers.sh --verify-only     # a missing tag, or a moving tag on the previous release, exits 1
```

**Do not** run the full two-line image build on this box (it pins every core for tens of minutes and contaminates any
benchmark beside it), **do not** push to upstream `ggml-org/llama.cpp`, and **do not** re-cut `patches/` for a message
fix without re-running `validate-set.sh`.

## 4. If a session continues the campaign instead

The next snapshot's climb starts at `HOP-PLAN.tsv` row 170 with `tools/hop.sh <first>..<last>` from
`rebase-261206/carry` (`PROCEDURE.md` §3).  `PROCEDURE.md` §0's three questions and TRAPS T-25/T-30/T-63/T-75/T-77/T-78
are the ones that bite; **T-75's rung derivation** and the **`git diff A B` direction** lesson (WORKLOG 261207.004) are
the re-cut's own.
