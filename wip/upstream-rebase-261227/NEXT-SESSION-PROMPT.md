# Prompt for the fresh session — BF16 activation union at `fa786e7e9` (ping-pong re-cut)

Paste the block below into a fresh agent session working in `/home/stew675/llama-cpp-rdna-boosts` with
`/home/stew675/llama.cpp` available.

---

You are continuing the upstream re-base campaign **`wip/upstream-rebase-261227/`** (delivery branch
`rebase-261227`) of the r674 delivery set onto upstream snapshot `96585a55b`, following the maintainer's
ping-pong ladder.  Read, in this order, before changing anything:

1. `AGENTS.md` (policy, especially rules 12-16, the default-on / numeric-default policy, and the WIP/promotion
   rules), then `wip/upstream-rebase-261227/README.md`, `PROCEDURE.md`, `TRAPS.md` (esp. §B/T-300),
   `DECISIONS.md` (D602 is APPROVED and gives the direction), `LEDGER.md`, `HANDOFF.md`, and
   `NEXT-SESSION-PROMPT.md` (this file).
2. The carried traps in `archive/work/upstream-rebase-261224/TRAPS.md` and `PROCEDURE.md`; the prior campaign's
   resolution style is the reference (`archive/work/upstream-rebase-261224/LEDGER.md`).
3. `git -C ~/llama.cpp status --porcelain` must be empty; `git -C ~/llama.cpp rev-parse origin/master` must be
   `96585a55b` (if it moved, stop and ask before re-pinning).  Confirm no `CHERRY_PICK_HEAD`/`MERGE_HEAD`.

## Current state (2026-12-27)

- Delivery release still `v20-9c6a37dab-r674` (base `9c6a37dab`, tip `6a7539b8c`, tree
  `3a418d240bc807831cc34eeebfbc3a6ee7e140e4`).  Nothing in `patches/`, `release.json`, `main`, the fork branch
  `rdna-boosts` or containers has changed.
- HOP-1 (`9c6a37dab..e7f360d90`) and HOP-2 (`e7f360d90..3c13a6e30`) are **DONE and validated** (trees
  `845307a01204c2a140b8268772b48f7187ae481e` and `f43133ac9...` → full `f43133ac90da80325f5c61878d6f574788cea75a`;
  see `LEDGER.md` for gates/evidence).
- HOP-3: `c75707e2f` (CUDA skinny mul_mat, NVIDIA-only) is resolved by union on branch `rebase-261227/carry`
  (tip `a2c4435cc`, tree `6fae22ba2cf7e8810c18826d17acb8cdbae8cd9a`, guard PASS); it is not yet built/validated.
- **Structural stop:** `fa786e7e9` (`llama : opt-in BF16 activations (--act-type bf16)`, 24 files, 20 shared)
  conflicts on 7 files on the carry path: `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-cparams.h`,
  `src/models/delta-net-base.cpp`, `src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`,
  `src/models/qwen4exp.cpp`.
- `rebase-261227/up` is at `fa786e7e9`.  **D602 is APPROVED**: proceed with the ping-pong re-cut at
  `fa786e7e9` (create `rebase-261227/set` from pristine `rebase-261227/up` via
  `RDNA_BRANCH=rebase-261227/set bash scripts/apply-all.sh ~/llama.cpp ~/llama-cpp-rdna-boosts`, resolve each
  block that refuses to apply in the source tree, then re-cut the delivery patch set at that baseline on the
  campaign branch).  Do not touch `main`, tag, push, publish containers, create/renumber/retire any delivery
  block, or merge into `main` — those still require explicit maintainer approval.

## The task: union BF16 activations with the delivery's activation switches, and clean up activation selection

The maintainer's direction (recorded in `DECISIONS.md` D602): upstream's opt-in BF16 activation capability looks
like it will mesh/union well with the delivery's existing environment variables/switches, and this is a good
opportunity to clean up how those activation knobs are selected and activated — with the corner cases covered.

Upstream (`fa786e7e9`) adds `--act-type f32|bf16` / `LLAMA_ARG_ACT_TYPE`, `llama_context_params::type_act`,
`llama_cparams::{act_type_req,act_type}`, `llama_context::resolve_act_type()` (which currently declines BF16 for
unsupported arch, LoRA, eval callbacks, **tensor split**, un-offloaded KV, **`moe_cache_size > 0`**, CPU layers,
host-memory matmul weights, unsupported ops, or no matmul writing the act type), `graph_build_reserve()`, and
model graph changes (`qwen35`, `qwen35moe`, `qwen4exp`, `delta-net-base`, `llama.cpp`), plus llama-bench
`-at/--act-type` and generated docs.

The delivery already ships a large family of BF16-activation/adjacent knobs and mechanisms (see `ENVIRONMENT.md`,
`DIAGNOSTIC.md`, `scripts/numeric-defaults.tsv`): `GGML_CUDA_MMB_BF16_DENSE` (RDNA4 pinned-exact default),
`GGML_CUDA_MMB_BF16_MIN_T`, `GGML_CUDA_MMB_BF16_LEGACY`, `GGML_CUDA_MMB_TINY_M_BF16`,
`GGML_CUDA_MMB_TINY_BF16_XH`, `GGML_CUDA_BF16_PRODUCER`, `GGML_CUDA_BF16_SRC1_CACHE`,
`GGML_CUDA_MMB_PRODUCER_BF16`, `GGML_CUDA_MMB_HC16` (opt-in numerics, must stay off), `GGML_CUDA_GDN_CHUNKED_BF16`,
`GGML_CUDA_FUSE_GATE_BETA_BF16`, `GGML_CUDA_MOE_KQ_F16` (opt-in; over KLD limits),
`LLAMA_HC_MIX_BF16`, `LLAMA_HC_BLK16`, `LLAMA_HC_RES16`, `LLAMA_HC_GATEMIX=2` (opt-in),
`LLAMA_MOE_AMAX_SKIP`, `LLAMA_SEQPAR_GATHER_BF16` (opt-in lossy), `GGML_CUDA_MMB_NVFP4` (RDNA4 default-on
recorded exception), `GGML_CUDA_MMB_FP8`/`_I8` (opt-in lossy), plus delivery-native BF16 K/V caches and the
FP32/`GGML_PREC_BF16` matmul-precision machinery.  Treat the integration as a **union and a cleanup of how
activation/BF16 activation is selected and gated**, not as a replacement of the delivery's defaults or numeric
arms.  In particular:
- Keep the delivery mechanism as priority in every conflict: the qwen4exp delivery graph (fused HC mixer/
  residual, `build_layer_ffn(cur, il, cur_full, reduce_scatter)`, `build_qsa_sel*`, PLE/sparse/MTP hooks),
  `graph_reserve(..., packed_kq_mask, reserve_injection, lane)` with its node-budget check and two-lane
  scheduler reset, the delta-net conv-window path, the qwen35/qwen35moe MTP logits block, and every delivery
  env var/default.  Add upstream's BF16 activation capability around them (`act_type_req/act_type`,
  `act_type_msg`, `qwen4exp_compute_type`/`to_type` equivalents, BF16 window cast, logits-F32 head) — do not
  drop, temporarily stub or narrow delivery code.  If a resolution would require a choice or drop a delivery
  arm, STOP and ask the maintainer.
- `--act-type bf16` stays an **opt-in**; default/off path must remain F32 and coherence/KLD unchanged.  Do not
  make a lossy BF16 arm default-on; follow the default-on numeric policy and add/record any new row in
  `scripts/numeric-defaults.tsv`.
- Cover the delivery corner cases upstream's `resolve_act_type()` currently declines or does not know about:
  `-sm tensor` / `-sm relaxed-tensor` (0300), host-resident MoE / `--moe-cache-mib` / `moe_cache_size` /
  `-ncmoe` / `--host-experts` / `-lme`, two-lane prefill (`-tlp`), KV window/streaming/attendance, host-memory
  matmul weights, MTP/draft contexts, LoRA (`gate-lora-fusion.sh`), eval callbacks, multi-device `-sm layer`,
  and the delivery's BF16 producer/cache/dense paths.  Decide per corner case by union/guarded support or a
  documented clean decline with a WARN; do not silently narrow a delivery-supported configuration.
  `scripts/gate-prefill-logits.sh`, `gate-hc-fusions.sh`, `gate-gdn-epi.sh`, `gate-lora-fusion.sh`,
  `gate-fusion-alias-copy.sh`, `gate-hc-base-copy.sh`, `gate-moe-residency-repro.sh`,
  `gate-two-lane-prefill.sh`, `gate-kv-residency.sh`, `gate-prefill-fairness.sh`/`gate-prefill-duty.sh`,
  `test-backend-ops`, `test-llama-archs`, and the coherence arm are the relevant oracles.
- Generated docs: `--act-type` adds an option, so `scripts/check-gen-docs.sh` must pass; fold the regenerated
  `tools/{cli,completion,server}/README.md` into the last official block touching `common/arg.cpp` (never
  `0300`).  Document every new/changed variable in `ENVIRONMENT.md` or `DIAGNOSTIC.md` (same section numbers),
  add the D602/BF16-union record to `INVARIANTS.md`, `GREEDY-PURITY.md` if numeric, `patches/README.md`,
  `WORKLOG.md` (dated `YYMMDD.VVV`, today's real date), and `scripts/numeric-defaults.tsv` if a numeric arm is
  added/changed.

## Procedure and checkpoints

1. Create `rebase-261227/set` from pristine `rebase-261227/up` (`fa786e7e9`) with
   `RDNA_BRANCH=rebase-261227/set bash ~/llama-cpp-rdna-boosts/scripts/apply-all.sh ~/llama.cpp ~/llama-cpp-rdna-boosts`
   (do not pre-create the branch).  Work in `~/llama.cpp` (canonical path for ccache); resolve each block that
   refuses to apply in the source tree and re-cut honestly — never hand-edit committed `.patch` files.
   For reference, the carry tree at the same point is on `rebase-261227/carry` (`a2c4435cc` + fa786e7e9 union);
   `rebase-261227/set^{tree}` must equal the final union carry tree at `fa786e7e9` when done.
2. Validate the union tree: whole-set `all` build (`~/bin/build-llama-rocm`), coherence Qwen3.5-4B Q8_0
   `111 chars sha=7e6229b260f6` (3-GPU `-sm tensor`, `-c 4096 -n 24`, no `-lv`; 1-GPU same), canonical
   `gate-prefill-logits.sh` (mean KLD <= 0.005 / same-top-p >= 98 %), `FLASH_ATTN_EXT` matrix,
   `MUL_MAT`/`MUL_MAT_ID`, width probe, relevant gates above, `check-gen-docs.sh`, `check-shlib-symbols.sh`,
   `check-offline-tests.sh`, `check-credit.sh`, `validate-set.sh`, `check-rung-file-sets.py`; cross-arch builds
   and coherence on `fingon` (gfx1100, 9B `0fcee4c7c9cb`) and `halo` (gfx1151, 4B
   `7e6229b260f6`) using the `6a7539b8c..` bundle + `setsid nohup ssh ... &` (T-76); `check-gpu-faults.sh`
   clean.  Record every PASS with `scripts/gate-evidence.sh record --tree <tree> --gate <gate> ...`.
   For BF16 activation evidence, include the on/off arms for dense/FA/GDN/qwen4exp models available under
   `/llm/models/`, `--act-type bf16` vs `LLAMA_ARG_ACT_TYPE` env precedence, and a `-sm tensor` / MoE-cache arm.
3. Re-cut `patches/` + `release.json` at `fa786e7e9` via `scripts/make-patches.sh` / `scripts/make-release.sh`
   (never hand-edit hashes/tip) on the campaign branch; keep the block structure 20 official + `0300`, do not
   create/renumber/retire a block without explicit approval.  Commit the campaign records on the delivery repo
   `rebase-261227` branch, update `LEDGER.md`/`HANDOFF.md`/`DECISIONS.md`/`NEXT-SESSION-PROMPT.md`/`WORKLOG.md`.
4. Then if the session has budget, continue the remaining HOP-3 commits `a83f1919f` (nvcc unroll workaround —
   compiler guard must not change HIP codegen; T-303) and `fd36a77cf` (sampling top-k from logits — keep delivery
   exact top-k fast path/penalty arm, run `gate-fast-topk-penalties.sh` and sampler tests; T-301), then HOP-4
   `fd36a77cf..96585a55b` (6 SYCL/OpenCL/GDN commits) and the final re-cut.  Use `tools/hop.sh` with
   `CARRY_BRANCH=rebase-261227/carry` / `UP_BRANCH=rebase-261227/up`; leave `~/llama.cpp` clean with no
   in-progress cherry-pick/merge at every stop.
5. Never `git push` anything; never touch `rdna-boosts` or containers; never merge `rebase-261227` into `main`;
   stop and ask the maintainer before any release/tag/push or any decision that drops/narrows delivery code.

---
