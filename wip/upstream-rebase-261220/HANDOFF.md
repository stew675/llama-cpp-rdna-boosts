# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-7 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0 … HOP-7 are DONE and green, and the set is RE-CUT at base
`e3f4539a8` (HOP-7 required structural re-cut). Next action is HOP-8 (`e3f4539a8..58a8fd55d`, 15 commits,
#91–#105) — a check re-cut.**

| | |
|---|---|
| delivery set | re-cut at base `e3f4539a8`, tip `9bde9cdfe`, tree `7dc8e8b3b9da3b3d66f2c6de59e688928ca8dd56`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional; release string inherited `v20-c4b6890f8-r578` (no tag cut) |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42) |
| carry branch | `rebase-261220/carry` @ `73de6c81086e3a02f8103251d2c5b4ae0204bbb2` (tree `7dc8e8b3…`), clean, build matches |
| set branch | `rebase-261220/set` @ `9bde9cdfeaf2adc125d2d0812dc872aa6771a35b` (tree `7dc8e8b3…` == carry) |
| carried so far | `c4b6890f8..e3f4539a8` (#1–#90), with `2d69dd657` (#42) brought forward at HOP-1 and skipped in HOP-3 (do not re-carry it) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `e3f4539a8`; `rebase-261220/carry` = `73de6c810`; `rebase-261220/set` = `9bde9cdfe`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records + re-cut committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), `~/.cache/rdna-boosts/gates/` |
| evidence | trees `59750de94` … `bd295c793` (HOP-1..6), and **`7dc8e8b3b9da3b3d66f2c6de59e688928ca8dd56` (HOP-7)** — PASS recorded |
| remotes | `fingon` (gfx1100, ROCm 10.2.0-gfx1100) on HOP-7 carry `73de6c810` built (check-groups 39468, FA 7936/7936, MUL_MAT 3116/3116, 9B text `aa6691ba9089`); `halo` (gfx1151) still at r578 `fe15904dd` (not synced since HOP-0) |

## 1. Next action — HOP-8 (`e3f4539a8..58a8fd55d`, 15 commits, #91–#105; check re-cut)

- In `~/llama.cpp`: confirm clean tree on `rebase-261220/carry` @ `73de6c810`; `git branch -f rebase-261220/up 58a8fd55d`; size conflicts with `git merge-tree --write-tree --name-only rebase-261220/carry 58a8fd55d > work/hop-8-conflicts.txt`.
- Carry: `wip/upstream-rebase-261220/tools/hop.sh e3f4539a8..58a8fd55d`.
- Watch for:
  - `a537382b2` server pause/recompute when unified KV cache is full (10 shared files) — delivery block `0016` admission/KV-full-stop/parking/slot-sched; **D406** one union with delivery priority; run `gate-kv-admit.sh` (+ `--self-test`), `gate-park-idle-slots.sh`, `gate-cache-ram.sh`, `gate-prefill-fairness.sh`, `gate-prefill-duty.sh`, `gate-server-text-reuse.sh`, `gate-prefill-progress.sh`, `test-server-component`.
  - `b8cf501a3` llama move `create_memory` into model classes (31 files) — large move, read every `src/models/*` + `models.h` + `llama-model.*` hunk; re-home delivery loader/graph hooks (`qwen4exp.cpp` etc); run `preserve.py` + a model-load arm; check whether a re-cut is needed (check re-cut).
  - `000778bff` moe-cache in-graph lookup after experts pinned — upstream host MoE cache stays separate/dormant (D402); keep delivery's two `llama-moe-cache.cpp` edits.
  - `9eb67f8fe` CUDA/HIP sparse-tile FA masking RDNA tuning (block `0004`) — union with delivery band predicates; FA op matrix.
  - `5079a9723` reverts HOP-6 `42d85ab2d` HIP compression — keep both commits in order (T-114).
  - `58a8fd55d` tests count overtaking requests in KV preemption test — adapt to test layout.
  - Other commits auto-merge (likely).
- Re-cut: check whether `create_memory` move forces it; if re-cut, use the HOP-7 procedure: reconstruct 21-block chain on pristine `rebase-261220/up` from line ownership mapped to carry tree (`scripts/recut-chain.py`, `RECUT_DEFER_TSV` from `check-block-closure.py`), `set` tree == carry tree, `make-patches.sh`, `make-release.sh`, `validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`, `check-block-closure.py --strict`.
- Run guard (`preserve.py --before e3f4539a8 73de6c810 --after 58a8fd55d HEAD`), T-3 multiset + T-74 per-line checks, `all` build, coherence, KLD, FA/MUL_MAT op matrices, gates applicable to the touched areas, `check-gpu-faults.sh`, cross-arch as applicable; record PASS evidence on the new tree with `gate-evidence.sh record`.
- Update `LEDGER.md`, `HANDOFF.md`, `WORKLOG.md` (next id `261220.009 (wip)`) and `wip/CAMPAIGNS.md`, commit on `rebase-261220`, push `origin rebase-261220` and personal fork `rebase-261220/carry` + `rebase-261220/up` (never upstream `ggml-org/llama.cpp`; never touch `rdna-boosts` before a release).

## 2. Named risks / HOP-7 decisions to keep in front

- **HOP-7 re-cut facts:** `patches/` was regenerated from the new 21-block chain on `e3f4539a8`; `release.json` base `e3f4539a8`, base_tree `521a92bf`, tip `9bde9cdfe`, tree `7dc8e8b3`, 21 default (20+1), 0 optional, release string inherited `v20-c4b6890f8-r578`. `validate-set.sh` **PASS** (strict 21/21, closure strict 0, syntax 72 <= 76, credit 0 debt, rung 0 unexplained). 9 `FILE-SET-RETIREMENTS.tsv` rows and 2 `BLOCK-CLOSURE-ALLOW.tsv` rows are scoped to transition `v20-c4b6890f8-r578` (the previous tag; keep them while no new tag exists). `scripts/check-hub-header-churn.py` now resolves the previous tag's own `release.json.base` for the old side on a re-base (minimal per-side-base fix; keep it).
- **D404 test split:** `tests/test-backend-ops` is one file per group; delivery tests/hooks live in `common.{cpp,h}` (LLAMA_TEST_SEED / LLAMA_TEST_OP_NMSE / GDN_DBG_*), `fusion.cpp` (whole-graph hc/indexer), `attention.cpp` (FA/QSA + block 0004 K/V cases), `gemm.cpp` (block 0006 MMB + MUL_MAT/MUL_MAT_ID), `recurrent.cpp` (gated_delta_net), `other.cpp` (remaining new-op/argsort/indexer_fill). `GGML_OP_COUNT == 110`; `--check-groups` 39468 OK.
- **D401 TQ:** upstream `775593b4b` CUDA TQ support is unioned additively but inert on AMD (upstream's own `!GGML_CUDA_CC_IS_AMD` MMQ guard; delivery `supports_op`/`mul_mat` routes TQ to `tq.cu`). Delivery block `0009` remains active, no retirement; `gate-tq.sh` 18/18 PASS (NMSE 0). Keep contributor authorship/credit in block 0009.
- **T-106 compute buffers:** union kept in `src/llama-context.cpp` (`sched_shareable`: Meta decline + `LLAMA_SHARE_COMPUTE_BUFFERS=0`; `sched_shared_parent`: upstream tensor-split decline). `gate-meta-slot.sh` PASS (`50ef4385ff0b`, role `a3165603391a`); graphs-reused census (`graphs reused=3`, Meta-decline line) PASS.
- **D402 MoE cache** separate/dormant; delivery's two `llama-moe-cache.cpp` edits intact. **D403 qwen4exp** delivery graph default; **D405** NextN/`n_embd_out_impl` both kept (do not regress).
- **Traps carried:** `gate-gdn-epi.sh` needs `GPU_MERGED=0,1,2`; `gate-moe-cache-cli.sh` F SKIPS (no pre-fix binary); `gate-lora-fusion.sh` and fresh-process comparisons need `ROCBLAS_USE_HIPBLASLT=0`; MoE arms `MOE_EXPERT_HEATMAP=load`; `gate-kv-residency.sh` needs `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`; `gate-embeddings.sh` local `EMBD_MODEL=/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`; `gate-park-idle-slots.sh` E==E1 pre-existing failure; NemoChonk use `-sm layer`; Qwen4 MTP sidecar text `21760620d4ab` (pin env vars, clean heatmap files); fingon has no 4B Qwen3.5 model — use Qwen3.5-9B Q8_0 (`aa6691ba9089`); `--offload-compress` remote full rebuild once (already built at HOP-7).
- **Structural keeps for later hops:** HOP-8 check (create_memory move, server full preempt D406, revert 5079a9723, MoE cache in-graph 000778bff); HOP-12 REQUIRED final.

## 3. Temporary files / branches

`~/llama.cpp` clean on `rebase-261220/carry` @ `73de6c810` (tree `7dc8e8b3`); `rebase-261220/set` @ `9bde9cdfe` (same tree); `rebase-261220/up` @ `e3f4539a8`; `master` @ `18e1bd7e5`; `rdna-boosts` @ `fe15904dd` untouched.  HOP-7 logs are `/tmp/hop7-*` and `/tmp/fingon-hop7-*`; evidence ledger under `~/.cache/rdna-boosts/evidence/`.  Re-cut scratch working repos `/home/stew675/recut7` (synthetic chain) and `/home/stew675/recut7out` (recut-chain output, tree `7dc8e8b3`) are the audit trail.
