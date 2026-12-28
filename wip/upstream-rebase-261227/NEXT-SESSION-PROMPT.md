# Prompt for the fresh session — continue HOP-3 (`a83f1919f`, `fd36a77cf`) then HOP-4 and final re-cut

Paste the block below into a fresh agent session working in `/home/stew675/llama-cpp-rdna-boosts` with
`/home/stew675/llama.cpp` available.

---

You are continuing the upstream re-base campaign **`wip/upstream-rebase-261227/`** (delivery branch
`rebase-261227`) of the delivery set onto upstream snapshot `96585a55b`, following the maintainer's ping-pong
ladder.  Read, in order, before changing anything:

1. `AGENTS.md` (policy, rules 12-16, default-on/numeric policy, WIP/promotion), then
   `wip/upstream-rebase-261227/{README.md,PROCEDURE.md,TRAPS.md,DECISIONS.md,LEDGER.md,HANDOFF.md}`.
2. `archive/work/upstream-rebase-261224/{TRAPS.md,PROCEDURE.md,LEDGER.md}` (carried traps/style).
3. `git -C ~/llama.cpp status --porcelain` must be empty; `git -C ~/llama.cpp rev-parse origin/master` must be
   `96585a55b` (if moved, stop and ask before re-pinning); no `CHERRY_PICK_HEAD`/`MERGE_HEAD`.

## Current state (2026-12-27, after D602)

- Delivery release on `main` remains `v20-9c6a37dab-r674`; the campaign branch `rebase-261227` now carries a
  re-cut at `fa786e7e9` (`release.json` `v20-fa786e7e9-r675`, base `fa786e7e9`, base_tree
  `333dc63d1f9df1617629ee63e9ba4f5a3db38c69`, tree `d3f65ddb27e0be2a851e00b125c5c83cb3a84339`, derived tip
  `7fdb4fafd`; set branch `rebase-261227/set` tip `b1af49c60`).  No release/tag/push/containers/main merge.
- `rebase-261227/up` is `fa786e7e9`.  `rebase-261227/carry` is still the old c757 union (`a2c4435cc`, tree
  `6fae22ba2`).  `rdna-boosts` untouched at `6a7539b8c`.
- HOP-1 (`9c6a37dab..e7f360d90`) and HOP-2 (`e7f360d90..3c13a6e30`) DONE and validated.  HOP-3 is DONE through
  `fa786e7e9` (BF16 activation union/cleanup, D602 executed, see `LEDGER.md` HOP-3 and `WORKLOG.md`
  261227.039): default F32 canonical KLD **0.000000 / 100.000 %**, coherence `7e6229b260f6`; BF16 opt-in
  candidate **0.000783 / 98.696 %** (row `r675-act-type-bf16`); BF16 cleanup supports `-sm tensor` /
  `-sm relaxed-tensor`, host-MoE/MoE arena via `llm_graph_f32_act()`, two-lane/KV streaming/attendance/MTP;
  F32-only delivery BF16 paths guarded off on BF16 operands (qwen4exp fused HC mixer/combine -> upstream BF16
  chain); `ggml_cuda_mul_mat_via_type` yields MMB pool-stack caches (fixes Qwen3.8 27B BF16 pool-free abort).
- **Remaining HOP-3:** `a83f1919f` (CUDA nvcc unroll workaround, 5 shared FA/mmvf files — compiler guard must
  not change HIP codegen; keep every delivery FA instance/band/GQA6 fold; run FA matrix, KLD, width probe) and
  `fd36a77cf` (sampling top-k from logits, 3 shared files — keep delivery exact top-k fast path/penalty arm;
  run `gate-fast-topk-penalties.sh`, sampler tests).  Then HOP-4 `fd36a77cf..96585a55b` (6 SYCL/OpenCL/GDN
  commits) and the final re-cut at `96585a55b`.

## What to do

1. Start from the campaign state: either reproduce the union tree from the re-cut set
   (`RDNA_BRANCH=... bash scripts/apply-all.sh` on a clone at `fa786e7e9`, or check out the set tip
   `rebase-261227/set` `b1af49c60`) and continue the carry ladder from it; if a new structural conflict
   appears, follow the ping-pong procedure again and record the stop/ask.
2. Carry `a83f1919f` and `fd36a77cf` with `tools/hop.sh` style one-at-a-time; resolve conflicts by union with
   the delivery priority; keep all delivery env vars/defaults and `preserve.py` green; run the per-hop ladder
   (`PROCEDURE.md` §5.1): build `all`, coherence `111 chars sha=7e6229b260f6` (Qwen3.5-4B Q8_0, 1 GPU and
   3-GPU `-sm tensor`, `-c 4096 -n 24`, no `-lv`), canonical `gate-prefill-logits.sh`, `FLASH_ATTN_EXT`
   matrix, touched gates (`gate-fast-topk-penalties.sh`, `test-sampling`, `test-backend-sampler`, `test-chat`,
   `check-offline-tests.sh`), cross-arch fingon/halo when kernels change (bundle `6a7539b8c..` or
   `fa786e7e9..`, `setsid nohup ssh ... &` per T-76), `check-gpu-faults.sh`; record PASSes with
   `scripts/gate-evidence.sh record --tree <tree> --gate <gate>`.
3. Then HOP-4 (`fd36a77cf..96585a55b`) and the final re-cut: `scripts/make-patches.sh` / `scripts/make-release.sh`
   at `96585a55b`, `validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`, `check-gen-docs.sh`,
   `check-shlib-symbols.sh`, full MANIFESTS ladder, cross-arch, records (`LEDGER`, `HANDOFF`, `DECISIONS`,
   `NEXT-SESSION-PROMPT`, `WORKLOG`, `INVARIANTS`, `GREEDY-PURITY`, `patches/README.md`, docs/env registers).
4. Never `git push`; never touch `rdna-boosts`/containers; never merge `rebase-261227` into `main`; stop and ask
   before any release/tag/push or any decision that drops/narrows delivery code, or before creating/renumbering/
   retiring a block.  Leave `~/llama.cpp` clean with no in-progress cherry-pick/merge at every stop.
