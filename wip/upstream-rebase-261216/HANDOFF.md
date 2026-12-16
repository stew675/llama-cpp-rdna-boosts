# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and `LEDGER.md` disagree, the ledger wins and this file
is stale — fix it before starting.

---

## 0. The one-line state

**Campaign opened 2026-12-16 on branch `rebase-261216` of the delivery repo.** The new upstream snapshot is
`c4b6890f8` (348 commits ahead of our base `8e821c729`, 146 shared files, 55 wholesale conflicts). **HOP-0 and
HOP-1 are DONE**: 20/20 upstream commits carried, carry tip `11f946ff3`, tree
`162f53faf1ac3d0a2f5fee4836235b989243860a`; guard PASS, build ok, coherence `1c5d32ac537d` == baseline, full
HOP-1 ladder green. **Next: HOP-2 (`f45516e90..8b8662c37`, 25 commits).**

| | |
|---|---|
| delivery set | `v20-8e821c729-r545`, tip `5c0a68813`, tree `263860adbb3ed340387c919573c44a448387682d`, 20 official `0000`–`0019` + temporary `0300`, no optional, **no `0301`** |
| new upstream snapshot | `c4b6890f8` (`origin/master`, 2026-12-16); `master` in `~/llama.cpp` ff'd to it |
| campaign branches (in `~/llama.cpp`) | `rebase-261216/carry` = delivery tip + carry chain, tip `11f946ff3` (tree `162f53fa`); `rebase-261216/up` = `f45516e90` (HOP-1 anchor); `rebase-261216/set` = re-cut chain when cut; `rdna-boosts` = released fork branch (untouched) |
| delivery repo branch | `rebase-261216` (keep `main` stable; merge back at the very end) |

## 1. THE NEXT ACTION — HOP-2

```bash
# 1. verify clean state
git -C ~/llama.cpp status --short
git -C ~/llama.cpp rev-parse --abbrev-ref HEAD     # rebase-261216/carry

# 2. set the hop's upstream anchor (HOP-2 last commit) and size the hop
git -C ~/llama.cpp branch -f rebase-261216/up 8b8662c37
git -C ~/llama.cpp merge-tree --write-tree --name-only rebase-261216/carry 8b8662c37 | head -40

# 3. carry it, stopping at the FIRST conflict
cd ~/llama-cpp-rdna-boosts
wip/upstream-rebase-261216/tools/hop.sh f45516e90..8b8662c37
```

HOP-2's watch list is `HOP-PLAN.md` §HOP-2: `dd3417bdc` (vocab detokenize overflow), `9ffa84fc8` (MoE direct
I/O pinned), `4f4b5b261` (ggml-backend in-place op scheduling), `9b2d8001a` (CUDA sparse FA q8_0 K/V), plus
`d7e1e799b` (CUDA CUB cumsum row strides) and the other 20 commits. Resolve per `PROCEDURE.md` §0 (union
first); `fusion.cu`/`fusion.cuh` stay deleted — port any upstream hunk into `ggml-cuda-try-fuse.cu` (T-80).
On conflict: read both sides, resolve, `git add`, `tools/hop.sh --continue`. After the carry: guard, build,
coherence, HOP-2 ladder (`PROCEDURE.md` §5.1), record with `gate-evidence.sh`, update LEDGER/HANDOFF/WORKLOG.

If a conflict needs a decision: `git cherry-pick --abort && rm -f .git/hop-range` (safe only before staging),
write `DECISIONS.md`, ask the maintainer, and move the hop boundary before that commit.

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

* HOP-0 and HOP-1 are recorded in `LEDGER.md` with gates/evidence on tree `162f53fa`.
* `gate-hc-fusions.sh` box rule: the 95 GB default model's census arms pin `${HIP_VISIBLE_DEVICES:-0}` and
  OOM on one 32 GiB card; run the gate with `HIP_VISIBLE_DEVICES=0,1,2`.
* All later hops: see `LEDGER.md` / `HOP-PLAN.md`.
