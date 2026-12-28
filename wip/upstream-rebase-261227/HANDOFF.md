# HANDOFF — campaign `upstream-rebase-261227`

**Updated 2026-12-27 after the D602 ping-pong re-cut at `fa786e7e9`.**  If this file and `LEDGER.md` disagree,
the ledger wins.  Read `README.md`, `PROCEDURE.md`, `TRAPS.md`, `DECISIONS.md` (D602 executed), `LEDGER.md`, then
`NEXT-SESSION-PROMPT.md`.

## 0. One-line state

HOP-0/1/2 are DONE.  **HOP-3 is DONE through `fa786e7e9`**: the ping-pong re-cut was built and validated at set
tree **`d3f65ddb27e0be2a851e00b125c5c83cb3a84339`** (set tip `b1af49c60`; derived release tip `7fdb4fafd`),
`patches/` and `release.json` re-cut on branch `rebase-261227` to **`v20-fa786e7e9-r675`** (base `fa786e7e9`,
base_tree `333dc63d1f9df1617629ee63e9ba4f5a3db38c69`, 20 official + 0300 = 21 blocks, 0 optional).  The carry
branch is still at the c757 union (`a2c4435cc`, tree `6fae22ba2`); the set branch is the union tree for this
point.  `rebase-261227/up` is `fa786e7e9`.  Remaining HOP-3 commits `a83f1919f` and `fd36a77cf` are next, then
HOP-4 and the final re-cut.  No release/tag/push/containers/main merge happened.

| | |
|---|---|
| delivery repo branch | `rebase-261227` (worklog 261227.039 / records committed; not merged) |
| `~/llama.cpp` | `rebase-261227/set` = `b1af49c60` (tree `d3f65ddb2`), clean; `rebase-261227/up` = `fa786e7e9`; `rebase-261227/carry` = `a2c4435cc`; `rdna-boosts` untouched `6a7539b8c` |
| release.json | re-cut `v20-fa786e7e9-r675`; base `fa786e7e9`; tree `d3f65ddb27e0be2a851e00b125c5c83cb3a84339`; tip `7fdb4fafd` |
| BF16 union | `resolve_act_type` supports tensor/relaxed-tensor; host-MoE/MoE arena via `llm_graph_f32_act`; clean WARN declines (arch/LoRA/eval/CPU/host matmul/upstream moe_cache); F32-only delivery BF16 paths guarded off on BF16 operands (qwen4exp fused HC mixer/combine -> upstream BF16 chain); `ggml_cuda_mul_mat_via_type` yields MMB pool-stack caches (fixes Qwen3.8 27B BF16 pool free abort); `GGML_CUDA_MMB_HC16` opt-in OFF; default F32 unchanged |
| BF16 numeric | canonical candidate `--candidate-env "LLAMA_ARG_ACT_TYPE=bf16"` **0.000783 / 98.696 %** vs F32 base PPL 5.9322; row `r675-act-type-bf16` (opt-in); default canonical **0.000000 / 100.000 %** |
| build/gates | whole-set `all` rc 0; coherence `7e6229b260f6` (1 GPU + 3-GPU tensor); canonical KLD PASS; MUL_MAT 4126/4126; MUL_MAT_ID 1805/1805; width probe PASS; validate-set/rung/credit/gen-docs/shlib/offline PASS; FA/gate logs and evidence see LEDGER |

## 0b. Active blockers / not yet green (2026-12-27 checkpoint)

- `gate-hc-base-copy` **FAILED** on `d3f65ddb2`: default text anchor moved (`153 a6aa7c878368` vs `e52f27fb3492`) and
  census retained `619.2 / 649.6 MiB` on dev0/dev1 over the 512 MiB ceiling with `hc=0 mmb=2 bf16=1 dead=40/551.1 MiB`
  (cache-off `569.2 / 599.6 MiB`).  The BF16 opt-in path is not involved in the text arm (default F32), so attribute
  against upstream base commits (candidate: HOP-2 `3c13a6e30` strided-batched GEMM) vs r674 before changing code or
  anchors.  Do not record this gate as PASS until attributed.
- `gate-gdn-epi` **FAILED only in its `merged` arms**: default model `/llm/models/Qwen4/35B-A3B/Q8_0` needs 35 063 MiB
  on a 32 GiB card → cudaMalloc OOM (both on/off).  Its f32 and q4k arms PASS (`22bfcf93c0ab` at ub 2/4/8/512).  Use a
  smaller/sharded merged model or record environment-infeasible; not a code failure.
- `gate-hc-fusions`, `gate-kv-residency`, `gate-prefill-fairness`/`duty` not run before checkpoint;
  `gate-fast-topk-penalties` is owed by the pending `fd36a77cf` carry.
- Evidence already recorded on tree `d3f65ddb2` for coherence, KLD, BF16 candidate, FA 8095/8095, MUL_MAT/MUL_MAT_ID,
  width probe, cross-arch, validate-set, gen-docs, shlib, offline tests, credit, lora-fusion, two-lane, moe-residency-repro,
  gpu-faults, bf16-activation-arms.

## 1. Exact next actions

0. **First:** attribute and resolve the two red gates in §0b (`gate-hc-base-copy` anchor/census, `gate-gdn-epi`
   merged OOM); if `gate-hc-base-copy` turns out to be a delivery default-path regression (not an upstream base
   movement), stop and ask before changing code/anchor.  Run the unrun gates before continuing the ladder.
1. Verify snapshot unchanged (`origin/master` == `96585a55b`) and `~/llama.cpp` clean on `rebase-261227/set`
   (or check out the set tip).  Remember the delivery set is now re-cut at `fa786e7e9`: to continue the hop
   ladder, either carry `a83f1919f`/`fd36a77cf` onto a carry branch rebuilt from `fa786e7e9` + delivery (set
   branch tree `d3f65ddb2`), or follow the ping-pong if a new structural conflict occurs.
2. Carry `a83f1919f` (nvcc unroll workaround, 5 shared FA/mmvf files; compiler guard must not change HIP codegen;
   keep every delivery FA instance/band/GQA6 fold; run FA op matrix, KLD, width probe) and `fd36a77cf` (sampling
   top-k from logits; keep delivery exact top-k fast path/penalty arm; run `gate-fast-topk-penalties.sh`,
   sampler tests).  Generated docs owed only if a new option is added (`--act-type` already documented and
   `check-gen-docs.sh` passes).
3. Then HOP-4 `fd36a77cf..96585a55b` (6 SYCL/OpenCL/GDN commits) and final re-cut at `96585a55b`; full
   MANIFESTS ladder, cross-arch fingon/halo bundle + coherence, evidence on the final tree, records, and stop for
   maintainer approval before any release/tag/push/main merge.
4. Every stop: `~/llama.cpp` clean, no in-progress cherry-pick/merge; no push; no rdna-boosts/container/main
   changes.

## 2. Named risks for next session

- `a83f1919f` compiler guard must be HIP-neutral (T-303); keep delivery FA instances (`preserve.py` FA ~7742).
- `fd36a77cf` sampling top-k must keep the delivery exact top-k fast path/penalty arm and census (T-301);
  run `gate-fast-topk-penalties.sh`, `test-sampling`, `test-backend-sampler`, `test-chat`, `check-offline-tests.sh`.
- HOP-4 SYCL/OpenCL/GDN commits: preserve delivery backend/arch-split wiring and test cases.
- Cross-arch bundle from `6a7539b8c..rebase-261227/set` (or `fa786e7e9..` + set) with `setsid nohup ssh ... &` (T-76).
- BF16 remains opt-in; do not flip any default-on numeric arm without the policy/gate evidence.
