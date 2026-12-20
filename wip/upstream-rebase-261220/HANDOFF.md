# HANDOFF — read this first in a new session

**Rewritten at the end of the HOP-6 session, 2026-12-20.** If this file and `LEDGER.md` disagree, the ledger
wins.

## 0. The one-line state

**Campaign `upstream-rebase-261220`: HOP-0 … HOP-6 are DONE and green. Next action is HOP-7
(`3fc1b0741..e3f4539a8`, 7 commits, #84–#90) — a REQUIRED structural re-cut.**

| | |
|---|---|
| delivery set | `v20-c4b6890f8-r578`, base `c4b6890f8`, tip `fe15904dd`, tree `a3a3593e`, 21 default blocks (20 official `0000`–`0019` + temporary `0300`), 0 optional |
| new upstream snapshot | `18e1bd7e5` (pinned; re-check `origin/master` per T-42) |
| carry branch | `rebase-261220/carry` @ `b1adb77fc99eea9c01e6cd2a3aa03accbc56bb5d` (tree `bd295c79320f79c4d147eb483ec145c08f14fdfe`) |
| carried so far | `c4b6890f8..3fc1b0741` (#1–#83, with `2d69dd657` (#42) brought forward at HOP-1 and skipped in HOP-3) |
| branch layout in `~/llama.cpp` | `master` = `18e1bd7e5`; `rebase-261220/up` = `3fc1b0741` (move to `e3f4539a8` for HOP-7); `rebase-261220/carry` = `b1adb77fc`; `rdna-boosts` untouched = `fe15904dd` |
| delivery repo branch | `rebase-261220` (campaign records committed; `main` stable) |
| baseline records | coherence `1c5d32ac537d` (4B Q8_0 3-GPU tensor seed42); KLD base recorded from `fe15904dd` (PPL `5.9322`), `~/.cache/rdna-boosts/gates/` |
| evidence | `59750de94` (HOP-1), `e0de758ac` (HOP-2), `967ae6c45` (HOP-3), `9b751988a` (HOP-4), `235498e35` (HOP-5), `bd295c793` (HOP-6) — PASS recorded (see `LEDGER.md`) |
| remotes | `fingon` (gfx1100, ROCm 10.2.0-gfx1100) on carry `b1adb77fc` built (FA 7936/7936, 9B text `aa6691ba9089`, arg-parser/chat OK); `halo` (gfx1151) still at `rdna-boosts` `fe15904dd` baseline (not synced since HOP-0) |

## 1. Next action — HOP-7 (REQUIRED structural stop + re-cut)

HOP-7 carries `3fc1b0741..e3f4539a8` (7 commits, #84–#90) and MUST end with a re-cut:

- `ef5421c58` tests: split `tests/test-backend-ops.cpp` into `tests/test-backend-ops/{attention,conv,fusion,gemm,recurrent,other,common,main,example}.cpp` — **modify/delete conflict**. Never resurrect the old file and never drop a delivery test/hook: port every delivery `+` line from blocks `0000`/`0004`/`0006` (harness hooks `LLAMA_TEST_SEED`/`LLAMA_TEST_OP_NMSE`/`GDN_DBG_*` in `common.{cpp,h}`; hc/new-op/fusion tests; q8_0/q4_0 K/V FA cases in `attention.cpp`; MMB dense/routed `MUL_MAT`/`MUL_MAT_ID`/`mul_mat_fusion` in `gemm.cpp`; rest in `other.cpp`); follow upstream's new `tests/CMakeLists.txt`; verify T-74 after the split (T-100, D404).
- `775593b4b` cuda: add TQ1_0/TQ2_0 support — 13 shared files, meets delivery block `0009` (whole-cloth PR #358, `gate-tq.sh`, contributor authorship). **D401**: never renumber/replace/narrow delivery TQ types/predicates/instances; union where feasible, classify every hunk; if paths compete for the same dispatch, stop and ask; measure delivery vs upstream TQ at op level/end to end and report before any conditional retirement (`gate-tq.sh`, op matrix).
- `c000059b9` llama: do not share compute buffers with split mode tensor — union with delivery Meta decline r563/issue #562 (`LLAMA_SHARE_COMPUTE_BUFFERS=0` kill switch; T-106); do not let one predicate hide the other; verify `gate-meta-slot.sh` + `graphs reused` census.
- `630552ef9` tests: run `test_share_prompt` without op offload (adapt to new test layout); `87a9305f0` jinja dictsort; `baee2e4c9` ui; `e3f4539a8` metal MUL_MAT_ID rows.
- **Re-cut at the hop end** (`PROCEDURE.md` §6): start from pristine `rebase-261220/up` (`e3f4539a8`), `RDNA_BRANCH=rebase-261220/set bash scripts/apply-all.sh <~/llama.cpp> <this repo>`, re-cut conflicted blocks from the source tree, require `set` tree == `carry` tree, then `scripts/make-patches.sh`, `scripts/make-release.sh`, `scripts/validate-set.sh`, `scripts/check-rung-file-sets.py`, `scripts/check-credit.sh`, `scripts/check-block-closure.py`. Also fold in the accumulated owed work: regenerate generated docs (`llama-gen-docs` + `scripts/check-gen-docs.sh`, options now include HOP-3 `--dkl-probe`/`--probe-chunks` and HOP-4 `--moe-cache-fit`) and `scripts/check-offline-tests.sh`.

## 2. Named risks to keep in front of every session

- **(a) MoE cache:** upstream `src/llama-moe-cache.cpp` engine is separate/dormant vs the delivery CUDA slab cache (D402). Delivery's two edits must stay (`llm_split_mode_is_tensor_like(model.split_mode())` and the `GGML_OP_RESHAPE` `sel` cross-check). Remaining upstream MoE-cache commit: `000778bff` (HOP-8).
- **(b) qwen4exp:** upstream commits `b8cf501a3` (HOP-8), `79513e8fb` (HOP-9); delivery graph wins; measure additions (D403). The r578 PLE validation from HOP-5 (`858a5fe92`) is installed additively; do not drop it.
- **(c) D405 / NextN width (DONE at HOP-6, do not regress):** delivery keeps `n_embd_out_impl` (the `gate-embeddings.sh` row-width non-vacuity: Qwen4 `n_embd=2048`, `n_embd_out=8192`) AND upstream's `n_embd_nextn_impl`/`n_embd_nextn()` in qwen4exp/deepseek4 (`deepseek41`: `out_impl=n_embd`, `nextn_impl=0`). Verified: `gate-embeddings.sh` 4/4 PASS + Qwen4 MTP sidecar decode same `21760620d4ab`.
- **(d) T-114 HIP compression:** `42d85ab2d` (HOP-6) is ON by default; HOP-8 carries the revert `5079a9723`. Keep both commits in order; do not drop either.
- **(e) Structural stops:** HOP-7 required (above); HOP-8 check re-cut (`b8cf501a3` moves `create_memory` into model classes; `a537382b2` server unified-KV full preempt — D406; `000778bff` MoE cache in-graph); HOP-12 final required re-cut.
- **Generated docs + `check-gen-docs.sh` + `check-offline-tests.sh`:** still owed at re-cut/release work (accumulated options: HOP-3 `--dkl-probe`/`--probe-chunks`, HOP-4 `--moe-cache-fit`, HOP-5/HOP-6 no new option).
- **`--moe-cache-fit` is whole/separate/dormant (D402):** default false, `moe_cache_size` default 0; the delivery `--moe-cache-mib`/`--moe-cache-cpu-share` behaviour untouched.

## 3. Decisions

- **D401** (TQ1_0/TQ2_0 vs block `0009`) — maintainer ruling 2026-12-20: measure both; if upstream is at least as performant, retire the delivery version (measurement reported). Owed at **HOP-7**.
- **D405** (NextN hidden width vs `n_embd_out_impl`) — maintainer ruling 2026-12-20: keep both; correctness verified at **HOP-6** (union implemented; `gate-embeddings.sh` + qwen4exp MTP arm green).
- D402/D403/D406 are carried policy rows (see `DECISIONS.md`).

## 4. Notes / traps from HOP-6 (and carried from HOP-3/4/5)

- **HOP-6 carry facts:** `qwen4exp.cpp`/`deepseek4.cpp` set BOTH `n_embd_out_impl` and `n_embd_nextn_impl` to `hc_mult * n_embd`; `deepseek41.cpp` sets `n_embd_out_impl = n_embd` and `n_embd_nextn_impl = 0`. Keeping only upstream's rename would make `gate-embeddings.sh` SKIP (model would declare `n_embd_out == n_embd`); do not narrow it. `common/arg.cpp` keeps delivery's `common_params_moe_cache_total`/`common_params_moe_cache_cpu_share` helpers before upstream's `optnone`/`O0` attribute block. `ggml-hip/CMakeLists.txt` keeps the delivery per-arch variant block then upstream's `--offload-compress` block.
- **`gate-embeddings.sh` model path:** local split file is `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, not the script's default `UD-Q4_K_M-00001-of-00002.gguf` — set `EMBD_MODEL=/llm/models/Qwen4/35B-A3B/Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`.
- **qwen4exp MTP sidecar arm:** `/llm/models/Qwen4/35B-A3B/Q4_K_M/mtp-Qwen4-35B-A3B-Q4_0.gguf` with `--spec-type draft-mtp` on `-sm tensor` 3 GPUs, pin `ROCBLAS_USE_HIPBLASLT=0` and `MOE_EXPERT_HEATMAP=load`; target text no-MTP == draft-mtp `21760620d4ab` (clean up any `(file*).moe-heatmap` in cwd).
- **`test-llama-archs`:** run arch groups separately where possible; one combined run with `deepseek4` before `deepseek41` OOMed on GPU allocation (`deepseek41` passes alone 4/4; pre-existing process-accumulation test-order issue).
- **`gate-park-idle-slots.sh` pre-existing failure (REPORTED, not a regression):** with `ROCBLAS_USE_HIPBLASLT=0`, A–D park==lazyoff and compaction PASS, but the `E == E1` concurrent-prefix guard fails; reproduces identically on HOP-4 `89ada0370` and baseline r578 `fe15904dd`. Reported to maintainer; recorded `REPORTED` on tree `235498e35`.
- **NemoChonk:** upstream `llm_arch_supports_sm_tensor` returns false for `nemochonk`, so use `-sm layer` on 3 GPUs; local Q8_K_XL loads/decodes (`48a3f7167b7e`) and MTP sidecar keeps target text.
- **HOP-5 server union:** `7de71dc21` prompt sharing stays gated on `llama_uses_kv_rows` (delivery kv_rows opt-in default off per r359); delivery parking/admission priority (D406) preserved.
- **`gate-gdn-epi.sh` needs `GPU_MERGED=0,1,2` on this box** (merged Qwen4 Q8_0 ~38 GB OOMs on the default single-card pin).
- **`gate-moe-cache-cli.sh`** arms A-E PASS; arm F SKIPs (no `~/.cache/rdna-boosts/pre-fix-r506/llama-cli`).
- **`gate-mixed-kv.sh`** only when mixed K/V dispatch/instances move (needs `--build`, second build).
- **`gate-lora-fusion.sh` and fresh-process comparison gates need `ROCBLAS_USE_HIPBLASLT=0`** (T-23); pin `MOE_EXPERT_HEATMAP=load` on MoE arms.
- **gfx1201/ROCm 10.2 `gate-kv-residency.sh` needs `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`** (documented r518 fact; `REUSE=1` to regrade).
- **Cross-arch build:** `git bundle create /tmp/hopN-carry.bundle rebase-261220/carry ^<prev>`; scp bundle + script; on remote `git fetch /tmp/hopN-carry.bundle rebase-261220/carry && git reset --hard FETCH_HEAD` (fingon's clone is on branch `rebase-261220/carry`); start remote jobs with `setsid nohup ... < /dev/null &` (T-76) and poll a log file. `fingon` has no 4B Q8_0 model; use `/llm/models/Qwen3.5/9B/Q8_0/Qwen3.5-9B-Q8_0.gguf` for text/width arms (`-sm layer`, text hash `aa6691ba9089`). Note: `--offload-compress` makes the remote build recompile device code from scratch once (~8 min).
- **Generated-model note:** local qwen35moe GGUFs are separate-tensor format; the new merged `wqkv_z`/`ssm_beta_alpha_cat` graph branch is upstream-only and not exercised by a local model.
- **`preserve.py` and T-72/T-74:** always measure the delivery-line multiset/per-line check from `release.json.tip` (`fe15904dd`), never the previous carry tip.

## 5. Temporary files / branches

`~/llama.cpp` on `rebase-261220/carry` @ `b1adb77fc` (clean, build matches tree `bd295c793`);
`rebase-261220/up` @ `3fc1b0741` (move to `e3f4539a8` for HOP-7); `master` @ `18e1bd7e5`; `rdna-boosts` @
`fe15904dd` untouched.  HOP-6 logs are `/tmp/hop6-*` and `/tmp/fingon-hop6-*`; evidence ledger under
`~/.cache/rdna-boosts/evidence/`.  `work/hop-6-conflicts.txt` and `work/hop-7-conflicts.txt` are written.
