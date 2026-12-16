# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** The new upstream snapshot is
`c4b6890f8` (348 commits ahead of our base `8e821c729`, 146 shared files, 55 wholesale conflicts). HOP-0 is
**DONE** (baseline build ok, coherence `1c5d32ac537d`, guard PASS, faults clean); **no upstream commits have
been carried yet — HOP-1 is next**.

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain; `rebase-261216/up` = pristine upstream anchor; `rebase-261216/set` = re-cut chain when cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |

## 1. THE NEXT ACTION — HOP-1

```bash
# 1. verify clean state
git -C ~/llama.cpp status --short
git -C ~/llama.cpp rev-parse --abbrev-ref HEAD     # rebase-261216/carry

# 2. set the hop's upstream anchor and carry branch (already created if HANDOFF says so)
git -C ~/llama.cpp branch -f rebase-261216/up f45516e90
git -C ~/llama.cpp checkout -B rebase-261216/carry 5c0a68813

# 3. size the hop (expect the a8fd0643e fusion.cu modify/delete)
git -C ~/llama.cpp merge-tree --write-tree --name-only rebase-261216/carry f45516e90 | head -40

# 4. carry it, stopping at the FIRST conflict
cd ~/llama-cpp-rdna-boosts
wip/upstream-rebase-261216/tools/hop.sh 8e821c729..f45516e90
```

**The first conflict will be `a8fd0643e` on `ggml/src/ggml-cuda/fusion.cu` (modify/delete) — see TRAPS T-80.**
Port the upstream hunk into `ggml-cuda-try-fuse.cu` / `dsv4-hc.cu` by hand, keep `fusion.cu` deleted, then
`git add` and `tools/hop.sh --continue`. Then run the HOP-1 per-hop ladder (`PROCEDURE.md` §5.1), guard, record.

If a conflict needs a decision, abort cleanly (`git cherry-pick --abort && rm -f .git/hop-range`), write
`DECISIONS.md`, and ask the maintainer — then move the hop boundary before that commit.

## 2. Verify the state in two minutes

```bash
cd ~/llama.cpp && git status --short | wc -l
git branch --list 'rebase-261216/*'
git log --oneline -3 rebase-261216/carry
cd ~/llama-cpp-rdna-boosts && git branch --show-current   # rebase-261216
grep -n '^| \*\*HOP-1' wip/upstream-rebase-261216/LEDGER.md
```

## 3. Standing rules (short form)

* **Delivery wins unless a measurement says otherwise**; union is the default; never `--ours`/`--theirs` a
  region; never drop delivery code without asking.
* `fusion.cu`/`fusion.cuh` are deleted in the delivery — port upstream `fusion.cu` hunks into
  `ggml-cuda-try-fuse.cu` (T-80).
* Upstream's MoE cache stays separate and dormant (`--moe-cache-mib` default off); delivery's CUDA cache is
  primary (D302).
* `qwen4exp`: delivery wins; measure upstream additions (D303). `0301` is already retired (D301).
* BF16 is first-class; upstream BF16 changes union, never narrow (T-82).
* Text/hash arms: no `-lv`; census arms: `-lv 4`; never `-lv 3`. Pin `HIP_VISIBLE_DEVICES`. Cap every
  potentially blocking command with `timeout`. `llama-cli` always `--single-turn --no-display-prompt`.
* Credentials/remote: personal fork only `git@github.com:stew675/llama.cpp.git`; never push upstream.
* Remote boxes: `ssh fingon` (gfx1100) and `ssh halo` (gfx1151); start remote builds in parallel with
  `setsid nohup ssh … &`, never `pkill -f build-llama-rocm`.
* Delivery repo work stays on branch `rebase-261216`; merge back to `main` only at the very end.

## 4. Owed / open

* HOP-0 baseline: build + coherence + guard baseline to be recorded in `LEDGER.md`.
* All hops: see `LEDGER.md`.
