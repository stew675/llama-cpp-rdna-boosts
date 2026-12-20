# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-5 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger
wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0 … HOP-5 are DONE and green. Next action is HOP-6
(`611fd6b58..3fc1b0741`, 8 commits, #76–#83).**

| | |
|---|---|
| delivery set | `v20-c4b6890f8-r578`, base `c4b6890f8`, tip `fe15904dd`, tree `a3a3593e`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42) |
| carry branch | `rebase-261220/carry` @ `f1b8150a7e53839a1f1e16cb5145722f174144b3` (tree `235498e35c9016f375fc26c6d344a2f505f9b80a`) |
| carried so far | `c4b6890f8..611fd6b58` (#1–#75, with `2d69dd657` (#42) brought forward at HOP-1 and skipped in HOP-3) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `611fd6b58`; `rebase-261220/carry` = `f1b8150a7`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), `~/.cache/rdna-boosts/gates/` |
| evidence | `59750de94` (HOP-1), `e0de758ac` (HOP-2), `967ae6c45` (HOP-3), `9b751988a` (HOP-4), `235498e35` (HOP-5) — PASS recorded (see `LEDGER.md`) |
| remotes | `fingon` (gfx1100, ROCm 10.2.0-gfx1100) on carry `f1b8150a7` built; `halo` (gfx1151) still at `rdna-boosts` `fe15904dd` baseline (not synced since HOP-0) |

## 1. Next action — HOP-6

HOP-6 carries `611fd6b58..3fc1b0741` (8 commits, #76–#83): `77ea610b2` llama NextN hidden-state width vs
`n_embd_out` (**D405/T-103**: keep delivery `n_embd_out_impl`, widen not rename; run `gate-embeddings.sh` +
MTP/NextN model-load/decode arm), `518320e0f` vocab byte fallback to ugm tokenizer, `9f7ebbcb9` vocab
`clean_spaces` default false for exaone-moe, `28c8a81a9` common arg.cpp compile-time split (**T-113**: keep
every delivery option/help/handler, `check-gen-docs.sh`), `42d85ab2d` ggml-hip embedded device-code
compression (**T-114**: keep both it and HOP-8's revert `5079a9723` in order).  Other commits in range are
light; size with `git merge-tree --write-tree --name-only rebase-261220/carry 3fc1b0741` into
`work/hop-6-conflicts.txt` per `PROCEDURE.md` §2.  Also run `test-chat`/`test-tokenizer` where touched.

## 2. Named risks to keep in front of every session

- **(a) MoE cache:** upstream `src/llama-moe-cache.cpp` engine is separate/dormant vs the delivery CUDA slab
  cache (D402). Delivery's two edits must stay (`llm_split_mode_is_tensor_like(model.split_mode())` and the
  `GGML_OP_RESHAPE` `sel` cross-check). Remaining upstream MoE-cache commit: `000778bff` (HOP-8).
- **(b) qwen4exp:** upstream commits `77ea610b2` (HOP-6, D405 NextN width), `b8cf501a3` (HOP-8), `79513e8fb`
  (HOP-9); delivery graph wins; measure additions (D403). The r578 PLE validation from HOP-5 (`858a5fe92`) is
  installed additively; do not drop it.
- **(c) Structural stops:** HOP-7 (`ef5421c58` deletes/splits `tests/test-backend-ops.cpp`; `775593b4b` adds
  upstream CUDA TQ1_0/TQ2_0 beside block `0009` — **D401** measure and report before any retirement;
  `c000059b9` compute-buffer sharing — union with delivery Meta decline r563) — **required re-cut**.  HOP-8
  (`b8cf501a3` create_memory move; `a537382b2` server unified-KV full preempt — D406) — check re-cut.  HOP-12 —
  final required re-cut.
- **Generated docs + `check-gen-docs.sh` + `check-offline-tests.sh`:** still owed at re-cut/release work
  (accumulated options: HOP-3 `--dkl-probe`/`--probe-chunks`, HOP-4 `--moe-cache-fit`, HOP-5 no new option).
- **`--moe-cache-fit` is whole/separate/dormant (D402):** default false, `moe_cache_size` default 0; the
  delivery `--moe-cache-mib`/`--moe-cache-cpu-share` behaviour untouched.

## 3. Decisions

- **D401** (TQ1_0/TQ2_0 vs block `0009`) — maintainer ruling 2026-12-20: measure both; if upstream is at
  least as performant, retire the delivery version (measurement reported).  Owed at HOP-7.
- **D405** (NextN hidden width vs `n_embd_out_impl`) — maintainer ruling 2026-12-20: keep both; verify no
  correctness issues (`gate-embeddings.sh` + MTP/NextN arm).  Owed at **HOP-6**.
- D402/D403/D404/D406 are carried policy rows (see `DECISIONS.md`).

## 4. Notes / traps from HOP-5 (and carried from HOP-3/4)

- **`gate-park-idle-slots.sh` pre-existing failure (REPORTED, not a HOP-5 regression):** with
  `ROCBLAS_USE_HIPBLASLT=0`, A–D park==lazyoff and post-concurrency compaction PASS (8 park / 6 unpark moves),
  but the `E == E1` concurrent-prefix guard fails.  The identical failure reproduces on HOP-4 `89ada0370` and on
  HOP-0 baseline r578 `fe15904dd` with the same pin; one run also had C fail once then pass on reruns.  Reported
  to the maintainer; recorded `REPORTED` on tree `235498e35`.
- **NemoChonk:** upstream `llm_arch_supports_sm_tensor` returns **false** for `nemochonk` (it is in the refusal
  switch), so `-sm tensor` fails at load with "not implemented"; use `-sm layer`.  The local
  `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL` main + mtp sidecar loads and decodes on 3 GPUs `-sm layer`
  (greedy hash `48a3f7167b7e`); `-md mtp-...gguf --spec-type draft-mtp` loads and keeps the same target text.
- **HOP-5 server/prompt sharing union:** `7de71dc21` keeps `can_share_prompt` disabled on the delivery default
  because it requires `llama_uses_kv_rows(ctx)` (delivery's kv_rows opt-in default off per r359); enabling
  `LLAMA_KV_ROWS_DISABLE=0` is the arm that reaches prompt sharing.  The launch path keeps delivery
  parking/lazy-idle/admission priority (D406); the delivery's `cache_idle_slots()` / `park_idle_slots_for_launch()`
  logic is verbatim.  Do not drop the upstream donor/`start_waiting_slots()` capability or delivery admission.
- **HOP-5 MMVQ union:** `8142a9c76`'s separate small-K gate loop is re-expressed on the delivery's flattened
  `(token,row,kblock)` kernel (`has_fusion && !small_k`); `blocks_per_iter` defined as
  `vdr*nwarps*warp_size/qi` for the GB10 prefetch block.  Width probe and `MUL_MAT`/`MUL_MAT_FUSION` green.
- **`gate-gdn-epi.sh` needs `GPU_MERGED=0,1,2` on this box** (merged Qwen4 Q8_0 ~38 GB OOMs on `GPU=0`).
- **`gate-moe-cache-cli.sh`** arms A-E PASS; arm F SKIPs (no `~/.cache/rdna-boosts/pre-fix-r506/llama-cli`).
- **`gate-mixed-kv.sh`** not run in HOP-5: mixed K/V dispatch/instances did not move (needs second `--build`).
- **`gate-lora-fusion.sh` and fresh-process comparison gates need `ROCBLAS_USE_HIPBLASLT=0`** (T-23) or the
  per-start hipBLASLt lottery can fail an arm; pin `MOE_EXPERT_HEATMAP=load` on MoE arms.
- **gfx1201/ROCm 10.2 `gate-kv-residency.sh` needs `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`**
  (documented r518 fact).
- **`halo` (gfx1151)** still only has r578 baseline build; HOP-5 ran cross-arch on `fingon` (gfx1100) only.
- **Cross-arch build:** `git bundle create /tmp/hopN-carry.bundle rebase-261220/carry ^<prev>`; scp bundle +
  script; on remote `git fetch /tmp/hopN-carry.bundle rebase-261220/carry && git reset --hard FETCH_HEAD`
  (fingon's clone is on branch `rebase-261220/carry`); start remote jobs with
  `setsid nohup ... < /dev/null &` (T-76) and poll a log file.  `fingon` has no 4B Q8_0 model at
  `/llm/models/Qwen3.5/4B/...`; use `/llm/models/Qwen3.5/9B/Q8_0/Qwen3.5-9B-Q8_0.gguf` for the text arm and
  width probe there.

## 5. Temporary files / branches

`~/llama.cpp` on `rebase-261220/carry` @ `f1b8150a7` (clean, build matches tree `235498e35`);
`rebase-261220/up` @ `611fd6b58`; `master` @ `18e1bd7e5`; `rdna-boosts` @ `fe15904dd` untouched.  HOP-5 logs
are `/tmp/hop5-*` and `/tmp/hop0-gate-park*`/`/tmp/hop4-gate-park*`; evidence ledger under
`~/.cache/rdna-boosts/evidence/`.  `work/hop-5-conflicts.txt` was written; `hop-6-conflicts.txt` is next.
