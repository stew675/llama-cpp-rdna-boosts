# HANDOFF — read this first in a new session

**Rewritten at the end of every session.** If this file and the `LEDGER.md` disagree, the ledger is
authoritative and this file is stale — fix it before starting.

---

## Where the climb is

| | |
|---|---|
| **campaign** | `wip/upstream-rebase-261206/` — re-base r442 onto the 2026-12-06 upstream snapshot |
| **last closed hop** | **HOP-0** (baseline, 2026-12-06, re-taken at **r443** `90075cb0a`) |
| **current hop** | **HOP-1** — *staged, not started* |
| **HOP-1 range** | `81a22ceb7..e89795bf7` (21 commits) |
| **upstream snapshot** | `8e821c729` — **pinned**. Re-check with `git -C ~/llama.cpp rev-parse origin/master`; if it moved, re-pin `release.json`-adjacent notes, do **not** chase it (T-42) |
| **commits carried so far** | **0 of 169** |

## The exact next action

```bash
cd ~/llama.cpp
git status                                    # must be clean
git rev-parse --abbrev-ref HEAD               # must be rebase-261206/carry

git checkout -B rebase-261206/carry 90075cb0a        # the r443 tip, NOT 97fade180
~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/hop.sh 81a22ceb7..e89795bf7
```

Then, per `PROCEDURE.md`:

1. §3.1 for each conflict (Q1 union → Q2 delivery mechanism + upstream capability → Q3 **stop and ask**).
2. §3.2 — grep every delivery symbol back in after each resolved file.
3. §4 — the guard:
   ```bash
   ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261206/tools/preserve.py \
       --before 81a22ceb7 90075cb0a --after e89795bf7 rebase-261206/carry
   ```
   Baseline to compare against (HOP-0): 13 697 FA instances · 1 952 files · 13 CLI options · 171
   `#define`s · 529 env vars · 876 pre-existing unreachable tile instances. **Any `LOST` is a stop.**
4. §5 — `~/bin/build-llama-rocm`, then the coherence arm at `-sm tensor` on 3 devices (**no `-lv`**,
   `--single-turn`, `HIP_VISIBLE_DEVICES=0,1,2`), hash with `scripts/extract-generated.py`.
   The HOP-0 baseline text hash is **not yet recorded** (no build was made in the opening session) — so
   HOP-1's coherence arm is the one that *establishes* the baseline. Record it in the ledger.
5. §7 — ledger row, this file, `WORKLOG.md`.

## What the opening session established (do not re-derive)

* **169 commits**, 824 files, `+146 547 / −74 554`; **90** files both sides touch; **92** of 169 commits
  collide.
* A **wholesale merge conflicts on 29 files only** (28 content + 1 modify/delete). The ladder is about
  attribution and verifiability here, not rescue. Map: `CONFLICT-MAP.tsv`.
* **`0301` retires** — upstream `74e7f4465` is the same PR, and 4 further `qwen4exp` commits follow it.
  Not a plain delete: port its two `qwen4exp.cpp` adaptations into block `0010` first. **D201.**
* **Two MoE caches** now exist under one name; upstream's gets a pipelined direct-I/O path
  (`2ed8d0971`, +471). They stay separate. **D202.**
* **A real upstream bug fix the delivery also needs**: `111f42974` (#33504) makes the short-conv fusion
  match when `past` is the state cell. The delivery's `ggml-cuda-try-fuse.cu:3153` still has the pre-fix
  form, so **the delivery's Inkling 2 short-conv fusion is dead in decode today.** Adopt, and prove it
  with the `GGML_CUDA_FUSE_TRACE`/`GGML_CUDA_CONV_DEBUG` census (T-60). *No decision needed — it is a fix.*
* **Two `qwen4exp` upstream changes are adoptions on merit, not conflicts** (D203.1 the `eh_proj` one-matmul
  reshape; D203.2 the `hc*n_embd` MTP norm). Both need their measurement before they ship.

## Open decisions (blocking)

**None.** D201 and D202 are decided; D203 is decided in direction with two measurements owed at HOP-10.

## Owed, not blocking

| what | when | where |
|---|---|---|
| HOP-0 baseline coherence hash (no build was made at open) | HOP-1 | `LEDGER.md` |
| `0301` retirement row in `patches/FILE-SET-RETIREMENTS.tsv` | HOP-8 | with D201 |
| D203.1 / D203.2 **two-tree A/B** (measure-first, per the maintainer's ruling) | HOP-10 | `DECISIONS.md` D203 + `LEDGER.md` |
| kv_rows re-measure on RDNA **if** anyone proposes turning it on | whenever | `INVARIANTS.md` r359 stays until then |
| 876 pre-existing unreachable FA tile instances — remove or record | a later release | `TODO.md`, if the maintainer wants it |

## State left behind at the end of the opening session (2026-12-06)

| | |
|---|---|
| `~/llama.cpp` branch | `rebase-261206/carry` at `97fade180` (tree identical to `rdna-boosts`) |
| branches created | `rebase-261206/carry` → `97fade180`, `rebase-261206/up` → `e89795bf7` |
| working tree | clean; no cherry-pick, no merge in progress |
| `~/.pi` / delivery repo | campaign committed, `WORKLOG.md` entry added, `wip/CAMPAIGNS.md` index updated |
| builds | none made — `build-rocm` is at the r442 tree, warm |
| remote | nothing pushed; `origin/master` fetched only |

## Session log of this campaign

| session | hops | outcome |
|---|---|---|
| 2026-12-06 | HOP-0 | campaign opened; baseline measured and guarded; HOP-1 staged |
| 2026-12-06 | (r443, not a hop) | the delivery re-cut at `90075cb0a`: the FA instance retirement + the `0101` fix; the r442 baseline is superseded and HOP-0 re-taken |
