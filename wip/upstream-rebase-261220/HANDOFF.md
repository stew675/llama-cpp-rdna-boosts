# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-3 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger
wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0 … HOP-3 are DONE and green. Next action is HOP-4
(`be2804a4b..f6caa9ecb`, 15 commits, #46–#60).**

| | |
|---|---|
| delivery set | `v20-c4b6890f8-r578`, base `c4b6890f8`, tip `fe15904dd`, tree `a3a3593e`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42 — re-checked 2026-12-20, unchanged) |
| carry branch | `rebase-261220/carry` @ `b6c751907` (tree `967ae6c45e0655f4a0c9cbe353798a1e4eb31e01`) |
| carried so far | `c4b6890f8..be2804a4b` (#1–#45, with `2d69dd657` (#42) brought forward at HOP-1 and skipped in HOP-3) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `be2804a4b`; `rebase-261220/carry` = `b6c751907`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), `~/.cache/rdna-boosts/gates/` |
| evidence | `59750de94` (HOP-1), `e0de758ac` (HOP-2), `967ae6c45` (HOP-3) — all PASS recorded (see `LEDGER.md`) |
| remote | `fingon` (gfx1100, ROCm 10.2.0-gfx1100) has carry tree `b6c751907` built; `halo` (gfx1151) reachable |

## 1. Next action — HOP-4

HOP-4 carries `be2804a4b..f6caa9ecb` (15 commits, #46–#60). Notable: `34100709e` cuda/ggml compiler warnings
(**14 shared files**, read every hunk per T-3); `77aef257b` Aion Instruct model tables;
`0c93da0d7` **`--moe-cache-fit` (18 shared files; D402: keep upstream's MoE-cache engine whole/separate/dormant,
union CLI/help/fit plumbing only, regenerate generated docs at the re-cut)**; `7b6f97fc5` FA indexed bias in MMA
f16 (block `0004`, FA op matrix); `1c22f13f1` merge qkv_gate/ssm_beta_alpha for qwen35moe (`gate-gdn-epi.sh`);
`e1c548b6b` mtmd BF16 pixtral accumulation. Also jinja/vendor httplib/server/chat/EXAONE commits.

1. In `~/llama.cpp`: confirm clean tree on `rebase-261220/carry` @ `b6c751907`.
2. `git branch -f rebase-261220/up f6caa9ecb`.
3. Size the hop into `work/hop-4-conflicts.txt` with `git merge-tree`; then carry:
   `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261220/tools/hop.sh be2804a4b..f6caa9ecb`.
4. Resolve per `PROCEDURE.md` §3 (Q1/Q2/Q3; union first; delivery mechanism priority), guard, build, per-hop
   ladder §5.1 + named gates (`gate-gdn-epi.sh`, FA matrix, MOE cache fit CLI/help behaviour, `test-mtmd-model`),
   record evidence on the new tree, update `LEDGER.md`/`HANDOFF.md`/`WORKLOG.md`, commit on `rebase-261220`,
   push backup branches (`origin rebase-261220`; personal fork `rebase-261220/carry` and `/up`).

## 2. Named risks to keep in front of every session

- **(a) MoE cache:** upstream's `src/llama-moe-cache.cpp` (`0c93da0d7` in HOP-4, `000778bff` in HOP-8) is a
  different engine from the delivery's CUDA slab cache. Keep two engines, upstream dormant (D402). Keep the
  delivery's two edits in `src/llama-moe-cache.cpp` (`llm_split_mode_is_tensor_like(...)` and the
  `GGML_OP_RESHAPE` `sel` cross-check). `4fd791031` (HOP-2) landed only in that upstream file.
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

## 4. Notes / traps from HOP-3

- `2d69dd657` was skipped in HOP-3 (already on carry as `c56c10187`); `hop.sh` recorded `skipped=` in its hop
  state. Do not re-carry it. Note `c56c10187` contains the DKQ=576 `if` block twice in `fattn.cu` (benign
  identical duplicate from HOP-1 carry history).
- **T-23 bit twice this hop:** `gate-lora-fusion.sh` does not pin `ROCBLAS_USE_HIPBLASLT`, and its first run
  failed arm B on the per-start hipBLASLt lottery (arm A passed; trace arm matched unfused). Rerun with
  `ROCBLAS_USE_HIPBLASLT=0` — PASS. Pin it on fresh-process comparison gates that do not set it.
- **gfx1201/ROCm 10.2 `gate-kv-residency.sh` needs `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`** (documented
  r518 fact; the quarantine hold-off hazard does not reproduce on this driver). Use `REUSE=1` to regrade logs.
- HOP-3 added two imatrix CLI options (`--dkl-probe`, `--probe-chunks`) via `77a37b367`; generated docs and
  `check-offline-tests` remain re-cut/release work (the carry tree is not a delivery patch set).
- Cross-arch build: bundle the carry range (`git bundle create ... <prev>..HEAD`) and scp to `fingon`, or fetch
  once the backup branch is pushed; `fingon`'s `~/bin/build-llama-rocm` targets ROCm 10.2.0-gfx1100.

## 5. Temporary files / branches

`~/llama.cpp` on `rebase-261220/carry` @ `b6c751907` (clean, build matches); `rebase-261220/up` @ `be2804a4b`;
`master` @ `18e1bd7e5`; `rdna-boosts` @ `fe15904dd` untouched. HOP-3 logs are `/tmp/hop3-*`; evidence ledger
under `~/.cache/rdna-boosts/evidence/`.
