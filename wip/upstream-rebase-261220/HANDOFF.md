# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-9 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0 … HOP-9 are DONE and green. HOP-8 and HOP-9 were carry-only
(check re-cut assessed, no structural stop); the delivery SET remains at the HOP-7 re-cut (`e3f4539a8`, tip
`9bde9cdfe`, tree `7dc8e8b3`). Next action is HOP-10 (`b1c080690..67c5ad3dd`, 15 commits, #121–#135).**

| | |
|---|---|
| delivery set | HOP-7 re-cut at base `e3f4539a8`, tip `9bde9cdfe`, tree `7dc8e8b3b9da3b3d66f2c6de59e688928ca8dd56`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional; release string inherited `v20-c4b6890f8-r578` (no tag cut).  **Carry is ahead of set until the HOP-12 final re-cut.** |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42 — still `18e1bd7e5` at HOP-8) |
| carry branch | `rebase-261220/carry` @ `ccaa79acb13fccabbc5446dcdbd2b97255b10c64` (tree `d8ac284a5375f88b22a22c1f204be676ae65723c`), clean, build matches |
| set branch | `rebase-261220/set` @ `9bde9cdfeaf2adc125d2d0812dc872aa6771a35b` (tree `7dc8e8b3…`, HOP-7 re-cut) |
| carried so far | `c4b6890f8..b1c080690` (#1–#120), with `2d69dd657` (#42) brought forward at HOP-1 and skipped in HOP-3 (do not re-carry it) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `b1c080690`; `rebase-261220/carry` = `ccaa79acb`; `rebase-261220/set` = `9bde9cdfe`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records + re-cut committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), `~/.cache/rdna-boosts/gates/` — do not re-record to clear a red gate |
| evidence | HOP-8 tree **`27ad375e283e2514f3d881f266f7fdad0b88a850`** (carry tip `f656d5b91`) and HOP-9 tree **`d8ac284a5375f88b22a22c1f204be676ae65723c`** (carry tip `ccaa79acb`) recorded; earlier trees `59750de94` … `7dc8e8b3` |
| remotes | `fingon` (gfx1100, ROCm 10.2.0-gfx1100) on HOP-9 carry `ccaa79acb` built (FA 7936/7936, MUL_MAT q8_0 133/133, width probe PASS, mtmd 99 OK, 9B `aa6691ba9089`); `halo` (gfx1151) still at r578 `fe15904dd` (not synced since HOP-0) |

## 1. Next action — HOP-10 (`b1c080690..67c5ad3dd`, 15 commits, #121–#135)

- In `~/llama.cpp`: confirm clean tree on `rebase-261220/carry` @ `ccaa79acb`; `git branch -f
  rebase-261220/up 67c5ad3dd`; size conflicts with `git merge-tree --write-tree --name-only
  rebase-261220/carry 67c5ad3dd > work/hop-10-conflicts.txt`; carry with
  `wip/upstream-rebase-261220/tools/hop.sh b1c080690..67c5ad3dd`.
- Watch for:
  - **#132 `3e3b48794` server: report allocated `n_ctx` as `context_length` in router `/v1/models`** —
    server/models/router; union with delivery server surface.
  - **#133 `8f3abefc7` llama: re-create KV cache when flash attention resolves to disabled** —
    `llama-context.*`, blocks `0012`/`0014`; union, run `gate-kv-residency.sh` (documented
    `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`, `REUSE=1` to regrade).
  - **#134 `075e6c75d` server: drop `u8path()`** — server/common; union.
  - **#135 `67c5ad3dd` models: enable NemoChonk recurrent rollback** — 7 shared files (`llama-context.*`,
    `llama-memory-*`, models); delivery recurrent-state/rollback bookkeeping; run `check-offline-tests.sh`
    (gate 49) and `gate-ckpt-reuse.sh`; NemoChonk arm uses `-sm layer` on 3 GPUs, local
    `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL` decodes greedy `48a3f7167b7e` and its MTP sidecar works
    with `--spec-type draft-mtp`.
  - Other commits auto-merge (likely).
- Run guard (`preserve.py --before b1c080690 ccaa79acb --after 67c5ad3dd HEAD`), T-3/T-74 audit, `all` build,
  coherence, KLD, FA matrix, touched gates/op matrices, `check-gen-docs`, `check-gpu-faults`, model-load arm,
  cross-arch fingon if arches' kernels/default paths touched; record PASS evidence on the new tree.
- No re-cut planned unless a structural stop appears; final REQUIRED re-cut is HOP-12. If a re-cut is forced:
  `scripts/recut-chain.py` + HOP-7 procedure; new files to attribute in the final re-cut include
  `src/llama-vocab-regex.{cpp,h}` (#112) and HOP-8's `create_memory` hooks/`qwen4exp::create_memory`.

## 2. Named risks / decisions to keep in front

- **D401 TQ:** delivery block `0009` remains active; upstream CUDA TQ unioned additively but inert on AMD;
  `gate-tq.sh` 18/18 PASS. Do not retire without measured report.
- **D402 MoE cache:** upstream host MoE cache stays separate/dormant; delivery's two edits in
  `src/llama-moe-cache.cpp` (`llm_split_mode_is_tensor_like(model.split_mode())` and `GGML_OP_RESHAPE` `sel`
  cross-check) stay intact. `gate-moe-cache-cli.sh` A–E PASS, F SKIPS (no pre-fix binary; exit 3 expected).
- **D403 qwen4exp:** delivery graph wins. HOP-9 kept upstream `79513e8fb` out of `qwen4exp.cpp` (reverted the
  strided-gate hunk to delivery `ggml_cont_2d` + 2-D mul); carried it in clef/clover-moe/qwen35/qwen35moe/
  qwen3next.  **Op-level measurement of the qwen4exp strided gate is owed** (recorded in D403; no TODO filed).
- **D404 test split:** delivery tests/hooks live in `tests/test-backend-ops/*`; never resurrect old file;
  `--check-groups` 39468 OK.
- **D405 NextN/`n_embd_out`:** both widths kept; do not regress `n_embd_out_impl`/`n_embd_nextn_impl`.
- **D406 server scheduling union (HOP-8):** delivery admission/full-stop/parking priority. Preemption is gated on
  `kv_admit && kv_full_stop` so delivery gate kill-switch arms `over0`/`full0` still get HTTP 500; paused
  recompute participates in `share_prompt_budget` and is capped by `prompt_budget`/`n_batch_fill` (otherwise a
  paused slot deadlocks). `gate-kv-admit` PASS + `--self-test` PASS (23 failing checks).
- **D407 OPEN (HOP-8):** upstream `9eb67f8fe` tunes/enables sparse tile FA on RDNA3/4/CDNA, while delivery
  invariant r401/D109 compiles the sparse tile arm out of RDNA builds (GCN-only). HOP-8 kept the delivery
  compile-time `GGML_USE_HIP && GCN` gate and carried the shared mask-kernel/MMA improvements; adopting an RDNA
  sparse-tile arm needs a maintainer decision/measurement. Not blocking HOP-10.
- **HOP-8 `create_memory` move (T-102):** delivery hooks live in `create_memory_attn` (MTP draft KV window) and
  `llama_model_qwen4exp::create_memory` (hybrid-idx for sparse MTP, plain attn otherwise); `kv_pool`/`kv_pool_cells`
  on hybrid constructors; `rs_replay` on `llama_memory_hybrid_iswa`. Keep them when re-cutting at HOP-12.
- **HOP-9 facts:** #112 vocab regex engine added `src/llama-vocab-regex.{cpp,h}` (new files for final re-cut);
  #106 Glimmer 1.5 mtmd/converter; #119 MXFP4 few-row MMQ (`mmq-few.cu`, `gemm.cpp`); `test-mtmd-model` 99 OK /
  0 FAIL / 4 TODO; `test-mtmd-impl` 31/904; ctest tokenizer/unicode/chat 21/21.
- **Traps carried:** `gate-gdn-epi.sh` needs `GPU_MERGED=0,1,2`; `gate-moe-cache-cli.sh` F SKIPS; `gate-lora-fusion.sh`
  and fresh-process comparisons need `ROCBLAS_USE_HIPBLASLT=0`; MoE arms pin `MOE_EXPERT_HEATMAP=load`; clean
  `*.moe-heatmap` files; `gate-kv-residency.sh` needs `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`;
  `gate-embeddings.sh` local `EMBD_MODEL=/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`;
  `gate-park-idle-slots.sh` E==E1 pre-existing failure (A–D + compaction pass); `gate-mixed-kv.sh` only when mixed
  K/V dispatch/instances move (`--build`); NemoChonk use `-sm layer`; Qwen4 MTP sidecar text `21760620d4ab`
  (pin env vars); fingon has no 4B Qwen3.5 — use 9B Q8_0 (`aa6691ba9089`); `test-llama-archs` arch groups
  separately where possible; syntax ratchet 76 (HOP-7 current 72); `FILE-SET-RETIREMENTS`/closure allow rows
  scoped to transition `v20-c4b6890f8-r578` / HOP-7 — keep until a new tag/re-cut.
- **Structural keeps for later hops:** HOP-11 (MMQ q2_k re-quant, Q3_K upcast, indexed-bias Turing, Inkling SWA
  cont, Vulkan BF16); **HOP-12 REQUIRED FINAL RE-CUT** (mtmd batch embeddings, DFlash draft device, iq2_xs
  re-quant, RMS norm launch bounds).

## 3. Temporary files / branches

`~/llama.cpp` clean on `rebase-261220/carry` @ `ccaa79acb` (tree `d8ac284a`); `rebase-261220/set` @ `9bde9cdfe`
(tree `7dc8e8b3`, HOP-7); `rebase-261220/up` @ `b1c080690`; `master` @ `18e1bd7e5`; `rdna-boosts` @ `fe15904dd`
untouched.  HOP-8/HOP-9 logs are `/tmp/hop8-*` and `/tmp/hop9-*` (and on fingon `/tmp/hop8-fingon*`,
`/tmp/hop9-fingon*`); evidence ledger under `~/.cache/rdna-boosts/evidence/`.  Re-cut scratch working repos
`/home/stew675/recut7` and `/home/stew675/recut7out` are the HOP-7 audit trail.
