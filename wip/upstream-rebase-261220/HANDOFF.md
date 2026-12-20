# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-1 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger
wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0 and HOP-1 are DONE and green. Next action is HOP-2
(`4e3b93a46..b8d32bd4f`, 15 commits, #16–#30).**

| | |
|---|---|
| delivery set | `v20-c4b6890f8-r578`, base `c4b6890f8`, tip `fe15904dd`, tree `a3a3593e`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42) |
| carry branch | `rebase-261220/carry` @ `c56c10187` (`c56c10187` is the tip fixup `2d69dd657`; tree `59750de941efbd3f97d9825acb74bb2a6c8f824c`) |
| carried so far | `c4b6890f8..4e3b93a46` (#1–#15) + `2d69dd657` (#42, brought forward from HOP-3 per T-115) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `4e3b93a46`; `rebase-261220/carry` = `c56c10187`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), file under `~/.cache/rdna-boosts/gates/` |
| evidence | tree `59750de94`: `gate-prefill-logits`, `test-backend-ops` (FA 7982/7982 x3 devices, MUL_MAT_ID 1701/1701), `coherence`, `check-gpu-faults` all PASS recorded |

## 1. Next action — HOP-2

HOP-2 carries `4e3b93a46..b8d32bd4f` (15 commits, #16–#30). Notable: `f48d38cc2` ggml-alloc zero-size blocks
(`gate-glu-inplace.sh`); `4fd791031` Gate/Up/Swiglu hunk (upstream MoE cache only — keep D402 separate);
`afaa31378` ggml-cpu skipped nodes; `mtmd` realloc fixes; `77a37b367` is in HOP-3 not here.

1. In `~/llama.cpp`: confirm clean tree on `rebase-261220/carry` @ `c56c10187`.
2. `git branch -f rebase-261220/up b8d32bd4f`.
3. Carry: `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/tools/hop.sh 4e3b93a46..b8d32bd4f`.
4. Resolve per `PROCEDURE.md` §3 (Q1/Q2/Q3; union first), guard, build, per-hop ladder §5.1, record evidence on
   the new tree, update `LEDGER.md`/`HANDOFF.md`/`WORKLOG.md`, commit on `rebase-261220`.

## 2. Named risks to keep in front of every session

- **(a) MoE cache:** upstream's `src/llama-moe-cache.cpp` (`4fd791031` in HOP-2, `0c93da0d7` in HOP-4,
  `000778bff` in HOP-8) is a different engine from the delivery's CUDA slab cache. Keep two engines, upstream
  dormant (D402). Keep the delivery's two edits in that file.
- **(b) qwen4exp:** upstream has 4 commits (`858a5fe92` HOP-5, `77ea610b2` HOP-6, `b8cf501a3` HOP-8,
  `79513e8fb` HOP-9); delivery graph wins; measure additions (D403).
- **(c) Structural stops:** HOP-7 (`ef5421c58` deletes/splits `tests/test-backend-ops.cpp`; `775593b4b` adds
  upstream CUDA TQ1_0/TQ2_0 beside block `0009`; `c000059b9` compute-buffer sharing) — **required re-cut**.
  HOP-8 (`b8cf501a3` create_memory move; `a537382b2` server unified-KV full preempt) — check re-cut. HOP-12 —
  final required re-cut.

## 3. Decisions

- **D401** (TQ1_0/TQ2_0 vs block `0009`) — **maintainer ruling 2026-12-20:** measure both; if upstream is at
  least as performant, retire the delivery version (measurement reported). Owed at HOP-7.
- **D405** (NextN hidden width vs `n_embd_out_impl`) — **maintainer ruling 2026-12-20:** keep both; verify no
  correctness issues (`gate-embeddings.sh` + MTP/NextN arm). Owed at HOP-6.
- D402/D403/D404/D406 are carried policy rows (see `DECISIONS.md`).

## 4. Notes / traps from HOP-1

- **T-115:** an upstream test can land before its fix (`83b768e2d` FA test vs `2d69dd657` fix). `2d69dd657`
  is already on `carry`; HOP-3's `hop.sh` will skip it by its `-x` trailer.
- HOP-1 conflicts: `tests/CMakeLists.txt` (kept upstream's non-system-ggml move and moved delivery's
  `test-backend-meta-plan` there too); `mmvq.cu` (upstream `nrows_dst` fix adapted to delivery's float-dst /
  ksplit / rows-per-block architecture).
- The prefill-logit base was (re)recorded from `fe15904dd` at HOP-0 (the cache was empty); do not re-record it to
  clear a red gate.

## 5. Temporary files / branches

`~/llama.cpp` on `rebase-261220/carry` @ `c56c10187` (clean, build matches); `rebase-261220/up` @ `4e3b93a46`;
`master` @ `18e1bd7e5`; `rdna-boosts` @ `fe15904dd` untouched. `/tmp/hop1-*` logs exist; evidence ledger under
`~/.cache/rdna-boosts/evidence/`.
