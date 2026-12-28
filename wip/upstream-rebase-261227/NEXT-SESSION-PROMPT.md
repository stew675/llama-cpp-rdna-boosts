# Prompt for the fresh session — continue `upstream-rebase-261227`: resolve the HOP-3 blockers, then carry the remaining HOP-3/HOP-4 commits and finish the re-cut

Paste the block below into a fresh agent session working in `/home/stew675/llama-cpp-rdna-boosts` with
`/home/stew675/llama.cpp` available.

---

You are continuing the upstream re-base campaign **`wip/upstream-rebase-261227/`** (delivery branch
`rebase-261227`) of the delivery set onto upstream snapshot `96585a55b`, following the maintainer's ping-pong
ladder.  **All blocking issues below must be resolved and green before this delivery can be promoted.**

Read, in order, before changing anything:

1. `AGENTS.md` (policy: rules 12-16, default-on/numeric policy, WIP/promotion, report-findings-before-shipping,
   never push to upstream, no block create/renumber/retire without approval, no TODO without approval).
2. `wip/upstream-rebase-261227/{README.md,PROCEDURE.md,TRAPS.md,DECISIONS.md,LEDGER.md,HANDOFF.md}` and this
   file (`NEXT-SESSION-PROMPT.md`).  Carried traps: `archive/work/upstream-rebase-261224/{TRAPS.md,PROCEDURE.md,LEDGER.md}`.
3. Verify state first:
   - `git -C ~/llama.cpp status --porcelain` empty; no `CHERRY_PICK_HEAD`/`MERGE_HEAD`.
   - `git -C ~/llama.cpp rev-parse origin/master` must be `96585a55b` (if moved, stop and ask, T-42).
   - Delivery `main` still `v20-9c6a37dab-r674`; campaign branch `rebase-261227` carries the fa786e7e9 re-cut
     (`v20-fa786e7e9-r675`, tree `d3f65ddb27e0be2a851e00b125c5c83cb3a84339`); `rebase-261227/set` is
     `b1af49c60`; `rebase-261227/up` is `fa786e7e9`; `rebase-261227/carry` is still the old c757 union
     (`a2c4435cc`, tree `6fae22ba2`); `rdna-boosts` untouched at `6a7539b8c`.

## Current state (2026-12-27, after D602)

- HOP-1 (`9c6a37dab..e7f360d90`) and HOP-2 (`e7f360d90..3c13a6e30`) are DONE and validated.
- HOP-3 is DONE through `fa786e7e9`: the ping-pong re-cut was built and validated at set tree
  `d3f65ddb27e0be2a851e00b125c5c83cb3a84339` (set tip `b1af49c60`; derived release tip `7fdb4fafd`), and
  `patches/` + `rdna-boosts-all.patch` + `release.json` were re-cut to `v20-fa786e7e9-r675` on branch
  `rebase-261227` (base `fa786e7e9`, base_tree `333dc63d1f9df1617629ee63e9ba4f5a3db38c69`, 20 official + 0300
  = 21 blocks, 0 optional; block structure unchanged; no release/tag/push/containers/main merge).
- BF16 activation union/cleanup (D602) is implemented and recorded (`WORKLOG.md` 261227.039, `INVARIANTS.md`
  r675, `GREEDY-PURITY.md` §137, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §4, `patches/README.md` 261227.039,
  `scripts/numeric-defaults.tsv` row `r675-act-type-bf16`): opt-in `--act-type bf16` / `LLAMA_ARG_ACT_TYPE`;
  default F32 unchanged; tensor/relaxed-tensor splits supported; host-MoE/MoE arena via
  `llm_graph_f32_act()`; two-lane/KV streaming/attendance/MTP carry the resolved type; F32-only delivery BF16
  paths guarded off on BF16 operands (MMB BF16-dense/FP8/I8/NVFP4, BF16 producer/src1 cache, qwen4exp fused
  HC mixer/combine -> upstream BF16 unfused chain); `ggml_cuda_mul_mat_via_type` now also yields MMB
  pool-stack caches (`ggml_cuda_mmb_yield_caches`) after its inner F32 matmul, fixing the
  `Qwen3.8-27B-Q8_0` BF16 prefill `pool free OUT OF ORDER` abort (`GGML_CUDA_MMB=0` isolation).
- Already PASS / recorded on tree `d3f65ddb2`: whole-set `all` build; default coherence `111 chars
  sha=7e6229b260f6` (1 GPU + 3-GPU `-sm tensor`); canonical KLD `0.000000 / 100.000 %`; BF16 candidate
  `0.000783 / 98.696 %`; `FLASH_ATTN_EXT` 8095/8095 ROCm0; `MUL_MAT` 4126/4126; `MUL_MAT_ID` 1805/1805; width
  probe PASS; cross-arch fingon/halo builds + coherence (`0fcee4c7c9cb` / `7e6229b260f6`); `validate-set.sh`
  PASS; `check-rung-file-sets.py` OK (0 unexplained/moved/new); `check-credit.sh` PASS; `check-gen-docs.sh` PASS;
  `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt); `check-gpu-faults.sh` clean;
  `gate-lora-fusion` PASS; `gate-two-lane-prefill` PASS 14/14; `gate-moe-residency-repro --quick` PASS;
  `gate-fusion-alias-copy` PASS.

## BLOCKERS — resolve these first; promotion is blocked until every one is green

1. **`gate-hc-base-copy` FAILS on the current tree (`d3f65ddb2`).**  Logs: run it fresh on this tree (the gate
   is ~1.5 min, model `/llm/models/Qwen3.8/Flash-Next/STEW675-IQ4_NL/Qwen3.8-Flash-Next-MTP4-IQ4_NL-00001-of-00002.gguf`,
   split `0,1,2 -sm layer -ts 33,34,33`).  Observed failures:
   - Arm A default F32 text moved: `153 chars sha=a6aa7c878368` vs anchor `e52f27fb3492`.  The cache-off arm
     (`GGML_CUDA_BF16_SRC1_CACHE=0`) matches the default arm (numerics-neutral), so the move predates the cache.
   - Arms B/C census: `hc=0` and `made>0` are correct, but `dead=40/551.1 MiB`, retained `619.2 MiB` (dev0) /
     `649.6 MiB` (dev1) > the 512 MiB per-device ceiling with `mmb=2/28.1 bf16=1/40.0` live; cache-off still
     `569.2 / 599.6 MiB`.  Expected good signature in the gate header: `hc=0 mmb=4 bf16=1 dead=0` (under ceiling).
   - Arm D (`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16` MUL_MAT_ID f8_e4m3) passes 119/119.
   **Task:** attribute the move rigorously before changing any deliverable code or the gate anchor.  The
   default path is F32 and our BF16-only guards (`x->type == F32`, `residual->type == F32`) and
   `ggml_cuda_mul_mat_via_type` changes should not touch a F32 graph; candidates are (a) an upstream base
   change already in HOP-1/HOP-2/HOP-3 (e.g. HOP-2 `3c13a6e30` strided-batched GEMM, or a fa786e7e9 default
   graph difference), or (b) a genuine union resolution regression in block 0012 (qwen4exp graph, `mm.cu`
   dispatch, `llama-context` graph reserve, `llama-graph` BF16 changes, `delta-net-base` conv path).  Build the
   r674 tree and/or intermediate base trees in a scratch canonical path (ccache is absolute-path keyed;
   `scripts/scratch-tree.sh` exists) and bisect the default F32 text/census against this tree; inspect the
   census to find WHICH pool-stack class holds the dead entries and why they cannot drain (MMB cache evictions
   vs BF16 src1 cache vs slots, `pool_stack_census` / `ggml_cuda_mmb_yield_caches`, whether a new BF16-dst
   matmul or `mmb_yield_caches` call is now reached in a F32 graph).  If it is an upstream-base movement, prove
   it by a same-build comparison and record the attribution + new verified anchor/ceiling in the campaign
   ledger/records (do not silently edit the anchor to clear red).  If it is a real delivery regression, fix it
   in the source tree, fold it into the owning block, rebuild/re-cut and rerun the gate.  If resolving requires
   dropping/narrowing delivery code or choosing between defaults, stop and ask the maintainer with the evidence.
2. **`gate-gdn-epi` FAILS only in its `merged` model arms (`rc=1`).**  The f32 and q4k arms PASS
   (`22bfcf93c0ab` at `-ub 2/4/8/512`, mechanism lines present).  The `merged` model default
   `/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` requires 35,063 MiB on the 32 GiB
   card and aborts in model load (`cudaMalloc failed: out of memory`) in both on/off arms, so the gate's
   merged mechanism cannot fire.  **Task:** resolve the blocker without weakening the gate: find a merged-layout
   GGUF under `/llm/models/` that fits the card (the gate needs the post-#31028 merged
   `hc_*_down_inject` layout, not a separate-tensor file; check available Qwen4/Flash-Next quants, or shard
   appropriately with the gate's supported configuration) and rerun the merged arms to PASS, or if no fitting
   merged file exists locally, record the gate as environment-infeasible with the exact evidence and state
   clearly that it is not a code failure; do not edit the gate to make it vacuous.
3. **Unrun gates owed before promotion:** `gate-hc-fusions` (its model may be large — use a fitting model/args
   if the default does not fit; keep its hard arms non-vacuous), `gate-kv-residency`, `gate-prefill-fairness`
   and `gate-prefill-duty`, and `gate-fast-topk-penalties` once `fd36a77cf` is carried.  Run them sequentially
   (never run GPU gates/benchmarks in parallel), record every PASS with
   `scripts/gate-evidence.sh record --tree <tree> --gate <gate> ...`.

## Then continue the campaign

1. Carry the remaining HOP-3 commits one at a time with the delivery priority (start from the current re-cut
   union tree or rebuild a carry branch from `fa786e7e9` + delivery):
   - `a83f1919f` (CUDA nvcc unroll workaround, 5 shared FA/mmvf files): compiler guard must not change HIP
     codegen; keep every delivery FA instance/band/GQA6 fold (`preserve.py` FA instance count unchanged); run
     FA op matrix, canonical KLD, width probe, cross-arch when reached (T-303).
   - `fd36a77cf` (sampling top-k from logits, 3 shared files): keep the delivery exact top-k fast path and
     penalty arm; run `gate-fast-topk-penalties.sh`, `test-sampling`, `test-backend-sampler`, `test-chat`,
     `check-offline-tests.sh` (T-301).
2. Then HOP-4 `fd36a77cf..96585a55b` (6 SYCL/OpenCL/GDN commits), preserving delivery backend/arch wiring and
   test cases.
3. Final re-cut at `96585a55b`: `scripts/make-patches.sh` / `scripts/make-release.sh` (never hand-edit patches,
   hashes or tip); keep the 21-block structure unless the maintainer explicitly approves a block change;
   regenerate generated docs only when an option changes (`scripts/check-gen-docs.sh`), folded into the last
   official block touching `common/arg.cpp` (never `0300`); run `validate-set.sh`, `check-rung-file-sets.py`,
   `check-credit.sh`, `check-gen-docs.sh`, `check-shlib-symbols.sh`, `check-offline-tests.sh`, the full
   `MANIFESTS.md` release ladder, coherence/cross-arch, and `check-gpu-faults.sh`.  Update `LEDGER.md`,
   `HANDOFF.md`, `DECISIONS.md`, `NEXT-SESSION-PROMPT.md`, `WORKLOG.md`, `INVARIANTS.md`, `GREEDY-PURITY.md`,
   `patches/README.md`, env/diagnostic docs and `scripts/numeric-defaults.tsv` as the changes require.
4. Stop and ask the maintainer before any release/tag/push/fork-branch refresh/container publish/main merge,
   any block create/renumber/retire, any TODO add/change, or any decision that drops/narrows delivery code.
   Never `git push` anything; leave `~/llama.cpp` clean with no in-progress cherry-pick/merge at every stop.
