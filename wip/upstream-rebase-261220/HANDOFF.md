# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-11 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0 … HOP-11 are DONE and green. HOP-10 and HOP-11 were carry-only
(no structural stop); the delivery SET remains at the HOP-7 re-cut (`e3f4539a8`, tip `9bde9cdfe`, tree
`7dc8e8b3`). Next action is HOP-12 (`1e74fb875..18e1bd7e5`, 15 commits, #151–#165) — the REQUIRED FINAL RE-CUT.**

| | |
|---|---|
| delivery set | HOP-7 re-cut at base `e3f4539a8`, tip `9bde9cdfe`, tree `7dc8e8b3b9da3b3d66f2c6de59e688928ca8dd56`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional; release string inherited `v20-c4b6890f8-r578` (no tag cut).  **Carry is ahead of set until the HOP-12 final re-cut.** |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42 — still `18e1bd7e5` at HOP-10/HOP-11) |
| carry branch | `rebase-261220/carry` @ `6410c5db0cff9267bb13559cb90868876454f3e5` (tree `11a7203eba7d8924f81f7ca0952326bebb9d21ec`), clean, build matches |
| set branch | `rebase-261220/set` @ `9bde9cdfeaf2adc125d2d0812dc872aa6771a35b` (tree `7dc8e8b3…`, HOP-7 re-cut) |
| carried so far | `c4b6890f8..1e74fb875` (#1–#150), with `2d69dd657` (#42) brought forward at HOP-1 and skipped in HOP-3 (do not re-carry it) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `1e74fb875`; `rebase-261220/carry` = `6410c5db0`; `rebase-261220/set` = `9bde9cdfe`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records + re-cut committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), `~/.cache/rdna-boosts/gates/` — do not re-record to clear a red gate |
| evidence | HOP-10 tree **`2c32f9ae0525981bd416ace2397336098845575c`** (carry tip `b03f62e14`) and HOP-11 tree **`11a7203eba7d8924f81f7ca0952326bebb9d21ec`** (carry tip `6410c5db0`) recorded; earlier trees `59750de94` … `d8ac284a` |
| remotes | `fingon` (gfx1100, ROCm 10.2.0-gfx1100) on HOP-11 carry `6410c5db0` built (FA 7943/7943, MUL_MAT q2_K 66/66, q3_K 64/64, q8_0 137/137, width probe PASS, 9B `aa6691ba9089`); `halo` (gfx1151) still at r578 `fe15904dd` (not synced since HOP-0; sync it for the HOP-12 final release ladder) |

## 1. Next action — HOP-12 (`1e74fb875..18e1bd7e5`, 15 commits, #151–#165) — REQUIRED FINAL RE-CUT

- In `~/llama.cpp`: confirm clean tree on `rebase-261220/carry` @ `6410c5db0`; `git branch -f
  rebase-261220/up 18e1bd7e5`; size conflicts with `git merge-tree --write-tree --name-only
  rebase-261220/carry 18e1bd7e5 > work/hop-12-conflicts.txt`; carry with
  `wip/upstream-rebase-261220/tools/hop.sh 1e74fb875..18e1bd7e5`.
- Watch for (HOP-PLAN §HOP-12):
  - **#152 `7e9975545` mtmd: transfer embeddings directly to `llama_batch_ext`** — 14 shared files
    (`tools/mtmd/*`, `llama-batch.*`, `llama-context*`, server/mtmd callers); blocks `0012`/`0018`; union;
    run `test-mtmd-model` / `test-mtmd-impl` / `test-chat`.
  - **#155 `eb5ae1050` llama: check draft devices for DFlash feature buffer access** — `llama-context`/draft;
    delivery DFlash/MTP (block `0013`); union.
  - **#159 `8f504eec6` metal: TQ1_0 ternary matmul** — Metal-only TQ support; keep consistent with delivery
    block `0009` and upstream CUDA TQ union (D401); do not retire delivery TQ (`gate-tq.sh` 18/18).
  - **#164 `f8de65784` CUDA: add `__launch_bounds__` to `rms_norm_f32`** — `norm.cu` (block `0007`); perf-only,
    verify op matrix + coherence.
  - **#165 `18e1bd7e5` CUDA: MMQ re-quant iq2_xs to q8_0 on load** — `mmq*`, `quantize*`, `ggml-cuda.cu`;
    union with delivery quantize dispatch/bands (same class as HOP-11's #141/#146: keep the delivery 4-arg
    `ggml_cuda_mmq_util_funcs` and the `mmq_get_q8_1_ds_layout(type_x, cc)` in `quantize-types.cuh`); run
    `test-logits-width-probe RS=0`, `gate-prefill-logits.sh`, MUL_MAT op matrix per type (`iq2_xs`, plus full),
    KLD, cross-arch fingon (and halo if gfx1151 differences are relevant).
- **FINAL RE-CUT REQUIRED** at the final snapshot (follow the HOP-7 procedure, `PROCEDURE.md` §6, and the
  `archive/work/upstream-rebase-261207/` / HOP-7 tooling notes):
  - Rebuild the 21-block chain on pristine `e3f4539a8` from the carry tree (ownership reconstruction on the
    carry tree; HOP-7 used `scripts/recut-chain.py` with `RECUT_DEFER_TSV` from `check-block-closure.py`).
  - **New files the final re-cut must attribute:** `src/llama-vocab-regex.{cpp,h}` (#112 HOP-9); HOP-8's
    `create_memory` hooks (`create_memory_attn` MTP draft KV window, `llama_model_qwen4exp::create_memory`
    override, `kv_pool`/`kv_pool_cells` args, `rs_replay` on `llama_memory_hybrid_iswa`); HOP-10's
    `resolve_fused_ops` bool return / `params_mem` recreate; HOP-11's `fattn_bias_indexed` `gqa_ratio`/`add_bin`
    and grouped-bias `fattn-mma-f16.cuh` additions; `quantize-types.cuh` `mmq_get_q8_1_ds_layout(type_x, cc)`.
  - `set` tree must equal `carry` tree; regenerate with `scripts/make-patches.sh`, `scripts/make-release.sh`
    (do NOT hand-edit `release.json`), then `scripts/validate-set.sh`, `scripts/check-rung-file-sets.py`,
    `scripts/check-credit.sh`, `scripts/check-block-closure.py --strict`, `scripts/check-gen-docs.sh`
    (regenerate generated docs if options changed: `--dkl-probe`, `--probe-chunks`, `--moe-cache-fit`, server
    options from HOP-8/10), `scripts/check-offline-tests.sh`, syntax ratchet <= 76 (HOP-7 current 72).
  - `patches/FILE-SET-RETIREMENTS.tsv` rows stay scoped to transition `v20-c4b6890f8-r578` (keep while no new
    tag); do not delete HOP-7 closure allow rows; add new decision rows only for deliberate retirements.
- Then the full `MANIFESTS.md` release gate ladder on the final tree across the validated arches (gfx1201 local,
  gfx1100 via `ssh fingon`, gfx1151 via `ssh halo` — sync halo from r578 at that point).  No tag / fork push /
  container publish without the maintainer's explicit go-ahead.

## 2. Named risks / decisions to keep in front

- **D401 TQ:** delivery block `0009` remains active; upstream CUDA TQ unioned additively but inert on AMD;
  `gate-tq.sh` 18/18 PASS. Do not retire without measured report.
- **D402 MoE cache:** upstream host MoE cache stays separate/dormant; delivery's two edits in
  `src/llama-moe-cache.cpp` (`llm_split_mode_is_tensor_like(model.split_mode())` and `GGML_OP_RESHAPE` `sel`
  cross-check) stay intact. `gate-moe-cache-cli.sh` A–E PASS, F SKIPS (no pre-fix binary; exit 3 expected).
- **D403 qwen4exp:** delivery graph wins. HOP-9 kept upstream `79513e8fb` out of `qwen4exp.cpp` (reverted the
  strided-gate hunk to delivery `ggml_cont_2d` + 2-D mul); HOP-11 MTP sidecar target text still `21760620d4ab`.
  **Op-level measurement of the qwen4exp strided gate is still owed** (recorded in D403; no TODO filed).
- **D404 test split:** delivery tests/hooks live in `tests/test-backend-ops/*`; never resurrect old file;
  `--check-groups` 39468 OK.
- **D405 NextN/`n_embd_out`:** both widths kept; do not regress `n_embd_out_impl`/`n_embd_nextn_impl`.
- **D406 server scheduling union:** delivery admission/full-stop/parking priority; preemption gated on
  `kv_admit && kv_full_stop`; paused recompute in `share_prompt_budget` capped by `prompt_budget`/`n_batch_fill`.
  HOP-10 added router `context_length` (`3e3b48794`) + u8path drop (`075e6c75d`) and FA-disabled KV re-create
  (`8f3abefc7`); all verified.
- **D407 OPEN:** upstream `9eb67f8fe` RDNA3/4/CDNA sparse-tile FA enablement stays GCN-only/inert on RDNA per
  delivery invariant r401/D109; do not adopt without maintainer decision/measurement.
- **HOP-8 `create_memory` move (T-102):** delivery hooks live in `create_memory_attn` (MTP draft KV window) and
  `llama_model_qwen4exp::create_memory` (hybrid-idx for sparse MTP, plain attn otherwise); `kv_pool`/`kv_pool_cells`
  on hybrid constructors; `rs_replay` on `llama_memory_hybrid_iswa`. Keep them when re-cutting at HOP-12.
- **HOP-9 facts:** #112 vocab regex engine added `src/llama-vocab-regex.{cpp,h}` (new files for final re-cut);
  #106 Glimmer 1.5 mtmd/converter; #119 MXFP4 few-row MMQ (`mmq-few.cu`, `gemm.cpp`).
- **HOP-10 facts:** #133 KV re-create on auto FA disabled (`resolve_fused_ops` returns bool, `params_mem` kept,
  `model.create_memory(params_mem, cparams)` recreate, `mem_other` nulled after); #135 NemoChonk rollback
  (`LLM_ARCH_NEMOCHONK` in `rs_replay` list, householder `n_steps`/`n_pend_gdn` in `llama-memory-recurrent.cpp`
  and `delta-net-base.cpp`); #132 router `context_length`; #134 server drops `u8path`; Vulkan shader union kept
  delivery `any_live`/`any_mask` masked-cell V-read skip with `V_PREFETCH` after the skip.
- **HOP-11 facts:** #141/#146 MMQ load re-quants use the delivery 4-arg `ggml_cuda_mmq_util_funcs` +
  `mmq_get_q8_1_ds_layout(type_x, cc)` in `quantize-types.cuh`; #143 grouped indexed-bias MMA FA (Turing+/Volta,
  RDNA3 excluded) in `fattn-common.cuh`/`fattn-mma-f16.cuh`/`fattn.cu` with the delivery AMD TILE/NONE bias
  fallback kept; delivery's `fattn_mma_f16_case` bias variant now instantiates for every ncols2 of DKQ 64/128
  (upstream's change; cold build time grows); #136 inkling2 SWA cont; #148 vocab Unicode case splitting; #147
  metal BF16; #149/#150 OpenCL.
- **Traps carried:** `gate-gdn-epi.sh` needs `GPU_MERGED=0,1,2`; `gate-moe-cache-cli.sh` F SKIPS; `gate-lora-fusion.sh`
  and fresh-process comparisons need `ROCBLAS_USE_HIPBLASLT=0`; MoE arms pin `MOE_EXPERT_HEATMAP=load`; clean
  `*.moe-heatmap` files; `gate-kv-residency.sh` needs `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`
  (`REUSE=1` only re-grades a saved `KEEPOUT`; fresh run without REUSE); `gate-embeddings.sh` local `EMBD_MODEL=`
  Qwen4-35B-A3B Q4_K_M first shard; `gate-park-idle-slots.sh` A–D + compaction PASS with
  `MOE_EXPERT_HEATMAP=load`, E==E1 pre-existing failure (REPORTED); unpinned park runs can flip C (documented
  sensitivity); `test-recurrent-state-depth` fails Phase A at `n_rs_seq >= 8` (documented pre-existing band:
  64 failures on 4B, 80 on 9B/27B; Phase B/C pass); `gate-mixed-kv.sh` only when mixed K/V dispatch/instances
  move (`--build`); NemoChonk use `-sm layer` on 3 GPUs and `-c 4096` for the MTP sidecar (`48a3f7167b7e` at
  `-n 16`); Qwen4 MTP sidecar text `21760620d4ab` (pin env vars, clean *.moe-heatmap); fingon has no 4B
  Qwen3.5 — use 9B Q8_0 (`aa6691ba9089`); `test-llama-archs` arch groups separately where possible; syntax
  ratchet 76 (HOP-7 current 72); `FILE-SET-RETIREMENTS`/closure allow rows scoped to transition
  `v20-c4b6890f8-r578` / HOP-7 — keep until a new tag/re-cut; `ctest -R test-tokenizers-ggml-vocabs` is the
  git-lfs environment-exempt test (fails on pointer files; exclude or record REPORTED); pytest is NOT installed
  on this box (router Python tests not runnable — use a stdlib HTTP/manual arm if needed).
- **Structural keeps for HOP-12:** `7e9975545` mtmd batch embeddings (14 shared), `eb5ae1050` DFlash draft
  device, `8f504eec6` metal TQ1_0, `f8de65784` RMS norm launch bounds, `18e1bd7e5` iq2_xs MMQ re-quant.

## 3. Temporary files / branches

`~/llama.cpp` clean on `rebase-261220/carry` @ `6410c5db0` (tree `11a7203e`); `rebase-261220/set` @ `9bde9cdfe`
(tree `7dc8e8b3`, HOP-7); `rebase-261220/up` @ `1e74fb875`; `master` @ `18e1bd7e5`; `rdna-boosts` @ `fe15904dd`
untouched.  HOP-10/HOP-11 logs are `/tmp/hop10-*` and `/tmp/hop11-*` (and on fingon `/tmp/fingon-hop10-*`,
`/tmp/fingon-hop11-*`); evidence ledger under `~/.cache/rdna-boosts/evidence/`.  Re-cut scratch working repos
`/home/stew675/recut7` and `/home/stew675/recut7out` are the HOP-7 audit trail.  The personal fork backup
branches `rebase-261220/carry` and `rebase-261220/up` are pushed to `origin`
(`git@github.com:stew675/llama.cpp.git`).
