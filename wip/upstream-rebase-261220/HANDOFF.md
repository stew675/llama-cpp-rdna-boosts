# HANDOFF — read this first in a new session

**Written at the end of the campaign-open session, 2026-12-20.** If this file and `LEDGER.md` disagree, the
ledger wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220` is OPENED, no upstream commits carried yet.** The 165-commit delta
`c4b6890f8..18e1bd7e5` is scoped into 12 hops; the r578 delivery baseline is `fe15904dd` (tree
`a3a3593e124da0a268aa9204b3b6b0159d003837`). The next action is **HOP-1 setup + baseline verification**.

| | |
|---|---|
| delivery set | `v20-c4b6890f8-r578`, base `c4b6890f8`, tip `fe15904dd`, tree `a3a3593e`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional |
| new upstream snapshot | `18e1bd7e5` (`18e1bd7e513971330432b4d0f5b217cf5237dbc1`, 2026-12-20) |
| delta | 165 commits, 688 files, +59 594 / −28 654 |
| shared files / collision commits / wholesale conflicts | 108 / 99 of 165 / 30 (29 content + 1 modify/delete `tests/test-backend-ops.cpp`) |
| branches in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `18e1bd7e5`; `rebase-261220/carry` = `fe15904dd`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (record + campaign files committed; `main` left stable) |
| next action | see §1 |

## 1. Next action — HOP-1

HOP-1 carries `c4b6890f8..4e3b93a46` (15 commits, #1–#15; light warm-up, includes `95c3a09e1` no_realloc
and `4e3b93a46` one-column `MUL_MAT_ID` store fix).

1. In `~/llama.cpp`: confirm clean tree, then check out `rebase-261220/carry` (currently `fe15904dd`).
2. **Baseline verification (owed, see `LEDGER.md` HOP-0):**
   - `~/bin/build-llama-rocm` (`all` profile);
   - coherence arm:
     `HIP_VISIBLE_DEVICES=0,1,2 ./build/bin/llama-cli -m /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf -ngl 99 -sm tensor -mg 0 -p "The capital of France is" -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn`
     (no `-lv`; hash with `~/llama-cpp-rdna-boosts/scripts/extract-generated.py`);
   - guard baseline (run from `~/llama.cpp`):
     `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/tools/preserve.py --before c4b6890f8 fe15904dd --after c4b6890f8 fe15904dd`.
3. `git branch -f rebase-261220/up 4e3b93a46`.
4. Carry: `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/tools/hop.sh c4b6890f8..4e3b93a46`.
5. Resolve per `PROCEDURE.md` §3 (Q1/Q2/Q3; union first), run the per-hop ladder §5.1, record the result in
   `LEDGER.md`, rewrite this file, add a `WORKLOG.md` entry, commit on `rebase-261220`.

## 2. Named risks to keep in front of every session

- **(a) MoE cache:** upstream's `src/llama-moe-cache.cpp` (+ `--moe-cache-fit` `0c93da0d7`, `4fd791031`,
  `000778bff`) is a different engine from the delivery's CUDA slab cache. Keep two engines, upstream dormant
  (D402). Keep the delivery's two edits in that file.
- **(b) qwen4exp:** upstream has 4 commits (`858a5fe92`, `77ea610b2`, `b8cf501a3`, `79513e8fb`); the
  delivery's graph wins; measure genuine additions (D403).
- **(c) Structural stops:** HOP-7 (`ef5421c58` deletes `tests/test-backend-ops.cpp` and splits it;
  `775593b4b` adds upstream CUDA TQ1_0/TQ2_0 beside block `0009`; `c000059b9` compute-buffer sharing) —
  **required re-cut**. HOP-8 (`b8cf501a3` moves `create_memory` into the model classes; `a537382b2` server
  unified-KV full preempt) — check re-cut. HOP-12 — final required re-cut.

## 3. Decisions

- **D401** (TQ1_0/TQ2_0 vs block `0009`) — **maintainer ruling 2026-12-20:** measure both; if upstream is
  at least as performant, retire the delivery version (measurement reported). Owed at HOP-7.
- **D405** (NextN hidden width vs `n_embd_out_impl`) — **maintainer ruling 2026-12-20:** keep both; verify no
  correctness issues (`gate-embeddings.sh` + MTP/NextN arm). Owed at HOP-6.
- D402/D403/D404/D406 are carried policy rows (see `DECISIONS.md`).

## 4. Temporary files / branches

`~/llama.cpp` clean on `rdna-boosts` @ `fe15904dd`; `master` @ `18e1bd7e5`; `rebase-261220/up` @ `18e1bd7e5`;
`rebase-261220/carry` @ `fe15904dd` (no commits carried yet). Campaign maps and tools are under
`wip/upstream-rebase-261220/`. Do not confuse `rdna-boosts` with the campaign branches.
