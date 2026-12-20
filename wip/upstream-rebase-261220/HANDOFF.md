# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-2 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger
wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0, HOP-1 and HOP-2 are DONE and green. Next action is HOP-3
(`b8d32bd4f..be2804a4b`, 15 commits, #31–#45).**

| | |
|---|---|
| delivery set | `v20-c4b6890f8-r578`, base `c4b6890f8`, tip `fe15904dd`, tree `a3a3593e`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42 — re-checked 2026-12-20, unchanged) |
| carry branch | `rebase-261220/carry` @ `657795dd6` (tree `e0de758ac81b422f5186a23d9221d182b493ca02`) |
| carried so far | `c4b6890f8..b8d32bd4f` (#1–#30) + `2d69dd657` (#42, brought forward from HOP-3 per T-115) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `b8d32bd4f`; `rebase-261220/carry` = `657795dd6`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), file under `~/.cache/rdna-boosts/gates/` |
| evidence | tree `59750de94` (HOP-1) and tree `e0de758ac` (HOP-2): `gate-prefill-logits`, `test-backend-ops` (FA 7982/7982 x3 devices), `coherence`, `check-gpu-faults` all PASS recorded; HOP-2 also `gate-glu-inplace` PASS |

## 1. Next action — HOP-3

HOP-3 carries `b8d32bd4f..be2804a4b` (15 commits, #31–#45). Notable: `77a37b367` quantize auto-type
(degrade-one delta-KL); `da7482f88` CUDA noncontiguous argmax/cross-entropy inputs; `b06819177` CUDA avoid
J=32 MMQ register spills on RDNA3 (op matrix + width probe + prefill-logits); `5e13c87f2` llama reject LoRA
adapters with wrong expert count (`gate-lora-fusion.sh`); `0c4e8c850` k-pool reserve sized by stream count
(`gate-kv-residency.sh`); `2d69dd657` is ALREADY carried on the tip (`c56c10187`) — `hop.sh` will skip it by
its `-x` trailer. **No structural stop / no re-cut expected in HOP-3.**

1. In `~/llama.cpp`: confirm clean tree on `rebase-261220/carry` @ `657795dd6`.
2. `git branch -f rebase-261220/up be2804a4b`.
3. Size the hop: `git merge-tree --write-tree --name-only rebase-261220/carry be2804a4b` into
   `work/hop-3-conflicts.txt`; then carry:
   `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/tools/hop.sh b8d32bd4f..be2804a4b`.
4. Resolve per `PROCEDURE.md` §3 (Q1/Q2/Q3; union first), guard, build, per-hop ladder §5.1 (including the
   gates named above for MMQ/LoRA/KV and cross-arch where a kernel requires it), record evidence on the new
   tree, update `LEDGER.md`/`HANDOFF.md`/`WORKLOG.md`, commit on `rebase-261220`, push backup branches.

## 2. Named risks to keep in front of every session

- **(a) MoE cache:** upstream's `src/llama-moe-cache.cpp` (`0c93da0d7` in HOP-4, `000778bff` in HOP-8) is a
  different engine from the delivery's CUDA slab cache. Keep two engines, upstream dormant (D402). Keep the
  delivery's two edits in that file. `4fd791031` (HOP-2) landed only in that upstream file (+6 lines,
  `ggml_build_forward_order`); the delivery fusion dispatcher was not touched.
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

## 4. Notes / traps from HOP-2

- HOP-2 had **no manual conflict resolution**: all 15 commits cherry-picked cleanly. `git merge-tree` had
  predicted `mmvq.cu` and `tests/CMakeLists.txt` (HOP-1's files), both from the delivery side's earlier touch;
  the T-3 multiset check showed 0 delivery lines missing on all 9 shared files HOP-2 actually touched.
- `f48d38cc2` (ggml-alloc zero-size free blocks) was verified with `scripts/gate-glu-inplace.sh` (PASS) plus
  `test-alloc` (41 cases).
- `tests/test-backend-ops` is still the single `.cpp` file in this delta until HOP-7's split.
- **T-115:** `2d69dd657` (already on carry) is in HOP-3's range; `hop.sh` will skip it as already carried.

## 5. Temporary files / branches

`~/llama.cpp` on `rebase-261220/carry` @ `657795dd6` (clean, build matches); `rebase-261220/up` @ `b8d32bd4f`;
`master` @ `18e1bd7e5`; `rdna-boosts` @ `fe15904dd` untouched. HOP-2 logs are `/tmp/hop2-*`; evidence ledger
under `~/.cache/rdna-boosts/evidence/`.
