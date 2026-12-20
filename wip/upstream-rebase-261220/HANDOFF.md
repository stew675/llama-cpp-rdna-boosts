# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-4 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger
wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0 … HOP-4 are DONE and green. Next action is HOP-5
(`f6caa9ecb..611fd6b58`, 15 commits, #61–#75).**

| | |
|---|---|
| delivery set | `v20-c4b6890f8-r578`, base `c4b6890f8`, tip `fe15904dd`, tree `a3a3593e`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42 — re-checked 2026-12-20, unchanged) |
| carry branch | `rebase-261220/carry` @ `89ada03709257b10cee8feb2d91559b2b816f324` (tree `9b751988afc74423cc0ff0af4973e1511ccff1c2`) |
| carried so far | `c4b6890f8..f6caa9ecb` (#1–#60, with `2d69dd657` (#42) brought forward at HOP-1 and skipped in HOP-3) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `f6caa9ecb`; `rebase-261220/carry` = `89ada0370`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), `~/.cache/rdna-boosts/gates/` |
| evidence | `59750de94` (HOP-1), `e0de758ac` (HOP-2), `967ae6c45` (HOP-3), `9b751988a` (HOP-4) — PASS recorded (see `LEDGER.md`) |
| remotes | `fingon` (gfx1100, ROCm 10.2.0-gfx1100) on carry `89ada0370` built; `halo` (gfx1151) still at `rdna-boosts` `fe15904dd` baseline (not synced since HOP-0) |

## 1. Next action — HOP-5

HOP-5 carries `f6caa9ecb..611fd6b58` (15 commits, #61–#75): `80ca635e1` Mistral NemoChonk Nano+Flash
(10 shared files, T-1/T-6, model tables); `7de71dc21` **server shared-prefix prompt across slots** (9 shared
files; lands on delivery block `0016` slot-sched/parking/reuse — **D406** union with delivery priority; run
`gate-park-idle-slots.sh`, `gate-server-text-reuse.sh`, `gate-kv-admit.sh`, `gate-cache-ram.sh`,
`gate-prefill-fairness.sh`/`duty`, `test-server-component`); `bc90d5510` app service mode; `858a5fe92`
qwen4exp PLE overlapping-head validation (D403 additive); `3ea58b123` NemoChonk built-in MTP; `8142a9c76`
**CUDA split gate/up weight reads for small-k MMVQ** (`mmvq.cu/.cuh`; delivery MMVQ bands r419/§118; run
`test-logits-width-probe RS=0`, `test-backend-ops -o MUL_MAT`, `gate-gdn-epi.sh`, `gate-prefill-logits.sh`).
`git merge-tree` sizes it into `work/hop-5-conflicts.txt` per `PROCEDURE.md` §2.

## 2. Named risks to keep in front of every session

- **(a) MoE cache:** upstream `src/llama-moe-cache.cpp` engine is separate/dormant vs the delivery CUDA slab
  cache (D402). Delivery's two edits must stay (`llm_split_mode_is_tensor_like(model.split_mode())` and the
  `GGML_OP_RESHAPE` `sel` cross-check). Remaining upstream MoE-cache commit: `000778bff` (HOP-8).
- **(b) qwen4exp:** upstream commits `77ea610b2` (HOP-6, D405 NextN width), `b8cf501a3` (HOP-8),
  `79513e8fb` (HOP-9); delivery graph wins; measure additions (D403).
- **(c) Structural stops:** HOP-7 (`ef5421c58` deletes/splits `tests/test-backend-ops.cpp`; `775593b4b` adds
  upstream CUDA TQ1_0/TQ2_0 beside block `0009`; `c000059b9` compute-buffer sharing) — **required re-cut**.
  HOP-8 (`b8cf501a3` create_memory move; `a537382b2` server unified-KV full preempt) — check re-cut. HOP-12 —
  final required re-cut.
- **Generated docs + `check-gen-docs.sh` + `check-offline-tests.sh`:** still owed at re-cut/release work
  (accumulated options: HOP-3 `--dkl-probe`/`--probe-chunks`, HOP-4 `--moe-cache-fit`; carry-tree
  `tools/{cli,completion,server}/README.md` hold the union rows but were not regenerated).
- **`--moe-cache-fit` is whole/separate/dormant (D402):** default false, `moe_cache_size` default 0; the
  delivery `--moe-cache-mib`/`--moe-cache-cpu-share` behaviour untouched.

## 3. Decisions

- **D401** (TQ1_0/TQ2_0 vs block `0009`) — maintainer ruling 2026-12-20: measure both; if upstream is at
  least as performant, retire the delivery version (measurement reported). Owed at HOP-7.
- **D405** (NextN hidden width vs `n_embd_out_impl`) — maintainer ruling 2026-12-20: keep both; verify no
  correctness issues (`gate-embeddings.sh` + MTP/NextN arm). Owed at HOP-6.
- D402/D403/D404/D406 are carried policy rows (see `DECISIONS.md`).

## 4. Notes / traps from HOP-4

- **`gate-gdn-epi.sh` needs `GPU_MERGED=0,1,2` on this box:** its merged arm model
  (`Qwen4-35B-A3B Q8_0`, ~38 GB) OOMs on the default single-card pin `GPU=0` and every merged arm fails to
  load; the gate's own header names `GPU_MERGED` as the multi-card pin for that full-size file. With it:
  PASS (f32 / q6_K / merged all fire, bit-identical at ub 2/4/8/512).
- `gate-moe-cache-cli.sh` arms A-E PASS; arm F (pre-fix r506 negative control) SKIPs because
  `~/.cache/rdna-boosts/pre-fix-r506/llama-cli` does not exist on this box (recorded `REPORTED`, not PASS).
- `gate-mixed-kv.sh` was not run in HOP-4: the mixed K/V dispatch/instances did not move (only the
  indexed-bias FA chooser changed); it needs a second `--build` with mixed pairs anyway.
- `halo` (gfx1151) still only has the r578 baseline build; HOP-4 ran cross-arch on `fingon` (gfx1100) only.
- T-23 still bites fresh-process comparison gates that don't pin `ROCBLAS_USE_HIPBLASLT` (see HOP-3 notes).
- gfx1201/ROCm 10.2 `gate-kv-residency.sh` still needs `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`.
- Cross-arch build: `git bundle create /tmp/hopN-carry.bundle rebase-261220/carry ^<prev>`; scp bundle +
  script; on remote `git fetch /tmp/hopN-carry.bundle rebase-261220/carry && git reset --hard FETCH_HEAD`
  (fingon's clone is on branch `rebase-261220/carry`, not clean of builds); start remote jobs with
  `setsid nohup ... < /dev/null &` (T-76) and poll a log file.

## 5. Temporary files / branches

`~/llama.cpp` on `rebase-261220/carry` @ `89ada0370` (clean, build matches); `rebase-261220/up` @ `f6caa9ecb`;
`master` @ `18e1bd7e5`; `rdna-boosts` @ `fe15904dd` untouched. HOP-4 logs are `/tmp/hop4-*`; evidence ledger
under `~/.cache/rdna-boosts/evidence/`.
