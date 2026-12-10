# upstream/ — standalone upstream-PR candidates

## Base (2026-10-24 re-base)

**The delivery base moved again at r138 (`v15-6050b467c-r138`, base `6050b467c`, 2026-10-25) and nothing here
has been re-cut for it, except `dflash-draft-reserve/` (cut against `6050b467c` on 2026-10-28).**  The
paragraphs below are the r127-era status and still name `3f03b1772`: treat
"applies cleanly" as *that* base's result and re-check with `git apply --check` against the current
`release.json.base` before handing a candidate to anyone.  Nothing in `upstream/` is part of the delivery.

Every candidate here was cut against `097cf33d9`, except `pr210-server-prompt-cache-lazy/`, which is cut against `3f03b1772`.  After the `v14-3f03b1772-r127` re-base, each
sub-directory's README carries a **Re-base status** line: 9 patches still apply cleanly
(`git apply --check`) to `3f03b1772` but have not been re-validated there, and 8 need a re-cut.  None of
this blocks a release — nothing in `upstream/` is part of the delivery.

Each candidate is a **self-contained change that could be filed as a PR against unadulterated
`ggml-org/llama.cpp`**, in its own sub-directory:

```
<name>/
├── README.md                  # what it is, why, the validation, what was NOT validated
└── UPSTREAM-PR-<name>.patch   # the patch, cut against the master commit named in the README
```

**These are tracked HERE and never as a `TODO.md` row.**  An upstream-PR candidate is a `upstream/` artifact: the row
below records its state (cut against which master commit, what was measured, what is still owed before filing), and a
`TODO` handle that ever pointed at one is closed by that move (`#454`, 2026-12-07, `WORKLOG.md` 261207.010).  A
candidate that a delivery block also carries says so in its own row — the delivery's half shipping does not make the
upstream candidate delivered, and vice versa.

**None of these is a deliverable.**  Every one is either *already inside a delivery block* (here as the
reference and the starting point for a PR branch) or *not in the delivery at all*.  Applying one on top of
the full delivery would double-apply the hunks.

**Filing one:** re-create the branch from current upstream master, re-run the README's own *Validation*
section there (the recorded numbers are from the fork-point tree), and check the README's "what was NOT
validated".  If a hunk is ever accepted upstream, drop it from the delivery at the next regeneration — the
delivery then carries only the fork-local remainder.

| directory | what | in the delivery | status |
|---|---|---|---|
| [`fa-tile-loader-min/`](fa-tile-loader-min/README.md) | ggml-cuda: do not pay the padded-head clamp (`min(k0_stop, DKQ/2)` / `min(i0_stop, DV)`) on an unpadded FA head — a no-op clamp that costs the RDNA4 head-256 prefill instance 12.4 % of its kernel time (108 759 vs 107 342 ISA instructions) | **block 05** (r281, GitHub issue #311) | cut against **`4f9dfa0e3`**, `git apply --check` clean; the padded 40/72 arm keeps upstream's expression verbatim; `FLASH_ATTN_EXT` 6997/6997, prefill-logit 0.000697 / 98.784 % (f16) and 0.000580 / 98.882 % (q8_0), text identical, `pp4096 @ d32768` 839.4 -> 876.0 t/s |
| [`loop-layer-split/`](loop-layer-split/README.md) | model: the layer split must place a cache slot with the weights it reads — `n_layer_all` is a cache-SLOT count, and a model that repeats layers over shared weights (`inkling2_loop`, `nanbeige`, `metis16`) has more slots than weight layers, so a two-card default split put every weight on one card (Inkling 2 Mini: 940 / 18.7 t/s against 1718 / 39.4 on ONE card) | **block `0012`** (r427, issue #420) | cut against **`81a22ceb7`**, `git apply --check` clean; placement, attention-device, text and rate arms in the README; `nanbeige`/`metis16` are code-only (no file on this box) and `-ncmoe`'s own slot-space bound is deliberately NOT carried (it needs a loader arrangement of its own) |
| [`model-scan/`](model-scan/README.md) | gguf + common: refuse a model file holding data its loader never reads (a payload after the data section, non-zero padding, encoded metadata) and a chat template that adds commands or hidden instructions; both scans are on by default with `--no-model-scan` as the escape (the DELIVERY's form is opt-in with two switches and graded template findings since r472, issue #468; this candidate has not been re-cut to it yet) | **block `0018`** (r469, PR #419, author @overdoingism) | cut against **`75d911fff`** (applied tree `c0397e5b`), `git am` clean; `test-model-scan` (the tail cap, the metadata rules, the six template shapes), `test-gguf`, `test-chat`, `test-chat-template` pass and all 85 templates are clean; no GPU code, so no device arm is owed |
| [`mmvq-rdna35-dense-band/`](mmvq-rdna35-dense-band/README.md) | ggml-cuda: the RDNA3_5 dense MMVQ gate must cover the whole decode/verify band — upstream's Q8_0 cap of `ne11 <= 6` splits the matmul family inside the band (`mul_mat_vec_q` up to 6 columns, `mul_mat_q` from 7), so a token's logits depend on the batch width and a speculator's verify batch cannot reproduce plain decode | **block `0003`** (r418, `TODO` #424) | cut against **`81a22ceb7`**, `git apply --check` clean; on gfx1151 the probe goes FAIL **1.01122**/0.188655 -> **PASS 0** (and 2.5443 / 0.796055 on a dense 27B / a MoE 35B-A3B), `MUL_MAT` q8_0 124/124; the throughput side of the row was a **pessimisation** on the delivery's tree (-5.7 % at n=8) but must be re-measured against upstream's own MMVQ launch |
| [`fa-kv-split-width/`](fa-kv-split-width/README.md) | ggml-cuda: make the FA KV-split (`parallel_blocks`) heuristic query-width independent for small batches, so decode and every spec-verify width reduce identically | **block 00** | validated (gfx1201, issue #25), applies clean to its base |
| [`fa-decode-verify-kernel-family/`](fa-decode-verify-kernel-family/README.md) | ggml-cuda: keep the decode/verify band on one FA kernel family (a quantized K/V cache took VEC for `n_q <= 2`, TILE from 3) | **block 05** | validated (3x gfx1201) |
| [`graph-replay-src-type/`](graph-replay-src-type/README.md) | ggml-cuda: the CUDA-graph replay identity must compare each **source's TYPE** -- `iq3_s`/`q3_K` are both 110 B/block and `f16`/`bf16` both 2 B/element, so a capture taken for one type replayed for the other and ran the wrong dequantisation (`test-backend-ops -o MUL_MAT_ID` 1504/1506 with graphs on: NaN, ERR ~0.5) | **blocks `0012` + `0016`** (the delivery re-expresses the same guard as `src_properties`; its half is FIXED, `INVARIANTS.md` r446, `TODO` #453 closed) | cut against **`8e821c729`**, `git apply --check` clean at that commit; the mechanism is MEASURED on the delivery tree (1506/1506 with the type compared, and an unchanged decode census -- `direct=777 replay=26715 capture=390 properties_chg=6` before and after), **the patch itself is not built or run on unadulterated upstream**: that is all it owes before filing.  Not a delivery blocker, and no `TODO` row tracks it |
| [`gguf-header-cache-revalidate/`](gguf-header-cache-revalidate/README.md) | tests: a cached GGUF header must be validated against the repository commit it was downloaded at -- `fetch_or_cached()` reuses `$LLAMA_CACHE/gguf-headers/*.partial` for ever, so a model re-uploaded with a different tensor list leaves a long-lived box comparing an OLD model against a NEW snapshot (`ggml-org/Qwen3.6-27B-GGUF` gained the fused `attn_qkv_gate`/`ssm_beta_alpha` weights and upstream regenerated the snapshot for them on 2026-11-23; every stale cache then read `expected mxfp4, got q8_0` on four tensors and `13/33` sections -- which looked like a quantization-dispatch bug for five weeks) | **not in the delivery** (its gate retries a fetch-based test against an empty cache instead -- `scripts/check-offline-tests.sh`, `TODO` #414, `INVARIANTS.md` r452) | cut against **`8e821c729`**, `git apply --check` clean; **built and run** on the r452 tree's CPU-only test build: the migration arm refetches 14 headers once (`11/11 models`), the invalidation arm (a bogus `.commit` sidecar) prints `changed upstream (deadbeef… -> 2a220fd6…), refreshing the cached header` and reads `33/33` on the binary that reads `13/33` with the stale header, and a second run makes no refetch.  Revalidation costs NO extra request: the commit is `j["sha"]` from the HF API call `detect_gguf_filename()` already makes |
| [`fa-512-rdna-head-cap/`](fa-512-rdna-head-cap/README.md) | ggml-cuda: let RDNA4 use the WMMA FA kernel for head 512 (prefill-only), instead of always falling to the tile kernel | **block 05** (r92, issue #188) | builds and runs on `097cf33d9`; `FLASH_ATTN_EXT` 3993/3993 |
| [`kv-rotation-node-budget/`](kv-rotation-node-budget/README.md) | llama: budget `graph_max_nodes()` for the KV Hadamard rotation's per-layer graph cost (a quantized cache adds 12 nodes + 2 leafs per layer since #31073), and refuse an over-budget graph by name instead of aborting inside ggml | **block 12** (r267, GitHub issue #302) | built and measured on **`a691b2345`** (`all` target, clean tree); phi-4 `q8_0` aborts unpatched (2062 vs 2053 entries) and loads with it, all coherence arms byte-identical |
| [`recurrent-find-slot-rs-max/`](recurrent-find-slot-rs-max/README.md) | llama: `find_slot()` must move `mem_cell::rs_max` with the cell (a rollback after a cell move is refused) | **block 03** (R04) | one line; `git apply --check` clean on **`a691b2345`** (applied tree `bf05f3c47`), validated in the delivery since R04 |
| [`attn-k-null-mask-guard/`](attn-k-null-mask-guard/README.md) | llama: `llm_graph_input_attn_k` tolerates an absent kq mask (guard the fill, let `can_reuse_impl` accept null) | **block 05** | hardening only upstream — no reachable null-mask path there; the delivery reaches it at `-np 1` (hybrid-K, PR #222, r131) |
| [`get-rows-iq4-nl-sub-qk-k/`](get-rows-iq4-nl-sub-qk-k/README.md) | ggml-cuda: `GET_ROWS` on an `iq4_nl` row that is not a whole `QK_K` super-block (keeps the node on the GPU) | **block 08** | validated on gfx1201 (split count 142 → 22, +25-36 % prefill) |
| [`moe-router-tie-break/`](moe-router-tie-break/README.md) | ggml-cuda: make the fused MoE router bit-identical to the generic chain (softmax order, division, stable argsort tie-break) | **block 08** | validated on gfx1201 |
| [`q1-0-amd-perm/`](q1-0-amd-perm/README.md) | ggml-cuda: port the Q1_0 table lookups off HIP's private-memory `__byte_perm` to `__builtin_amdgcn_perm` | **block 07** | bit-identical (16.7M cases); no speed claim |
| [`ggml-alloc-unused-view/`](ggml-alloc-unused-view/README.md) | ggml-alloc: release view sources whose views are never consumed (a real leak; repro included) | **block 00** | repro + `test-alloc`/`test-batch-alloc` verified on master |
| [`meta-offload-op/`](meta-offload-op/README.md) | ggml-backend-meta: let the tensor split op-offload host weights, and let a `MIRRORED` tensor serve an arbitrary byte range | **block 09** | measured standalone on pristine master (505 → 1690 t/s) |
| [`meta-split-unalloc-alias-and-alloc-fail/`](meta-split-unalloc-alias-and-alloc-fail/README.md) | ggml-backend-meta: resolve an alias through its view chain when the allocator never initialised it, and fail an allocation with NULL instead of asserting | **block 00** (+ the `offload_op` gate in **block 09**) | builds on `097cf33d9`; validated at 24 GiB-card parity |
| [`per-device-host-buffers/`](per-device-host-buffers/README.md) | ggml-cuda + llama + ggml-backend: per-device host buffer types and host-expert offload placement | **block 09** | validated on 2x / 3x R9700 |
| [`moe-host-expert-pinning/`](moe-host-expert-pinning/README.md) | llama: keep host-resident MoE expert weights pinned instead of downgrading them to the pageable mapping | **block 09** | +83 % `-sm tensor -ncmoe 99` pp8192, bit-identical text |
| [`sched-cross-device-input-order/`](sched-cross-device-input-order/README.md) | ggml-backend: order a cross-device split-input copy after the destination backend's queued work | **block 09** (issue #103 / PR #104) | fork form validated; upstream form applies clean, not built upstream |
| [`ggml-sched-probe/`](ggml-sched-probe/README.md) | ggml sched: probe the stored layout before the alloc-fallback's full device sync (single-device fast path) | **block 11** (qwen4exp) | single-GPU validated |
| [`kv-cache-keys-only/`](kv-cache-keys-only/README.md) | llama: keys-only KV caches — `llama_kv_cache` gains `v_enabled` (no V tensor, no V-side op) | **block 11** (+ the plumbing in **block 08**) | verified on master: indexer KV 72.00 → 24.00 MiB at ctx 8192 |
| [`lazy-mode-off-resident/`](lazy-mode-off-resident/README.md) | llama: make `--lazy-mode off` keep `TENSOR_READ_LAZY` tensors resident under `--load-mode mmap` (the help text promised it; the mapping won) | **block 00** (r122) | applies clean to `097cf33d9`; validated in the delivery tree |
| [`pr210-server-prompt-cache-lazy/`](pr210-server-prompt-cache-lazy/README.md) | server: keep idle slots resident with a unified KV cache, save-before-clear on the KV-full path, make room before a failed restore, reuse prompt-cache buffers | **block 12** (r130, PR #210) | applies clean to `3f03b1772` (cut there, not on `097cf33d9`); validated on gfx1201 in the delivery tree; needs the server test update that ships with it |
| [`dflash-draft-reserve/`](dflash-draft-reserve/README.md) | llama: reserve a DFlash draft's KV injection at `-ub` and its noise block at `n_seq × block`, instead of the lm_head over the whole ubatch | **block 12** (r162, issue #239) | cut against `6050b467c`; validated in the delivery tree (draft compute −2.18 GiB, greedy text identical) |
| [`backend-sampler-reserve-once/`](backend-sampler-reserve-once/README.md) | llama: remember what the compute buffers were reserved with (per sequence, the backend sampler chain's node count) and reserve again only for a **wider** chain, instead of on every `set_sampler()` set/removal | **block 12** (r169, contributor PR #245) | cut against `6050b467c`; validated in the delivery tree (server TTFT −68.7 ms/request, `test_set_sampler` covers the widening) |
| [`rope-mrope-powf-hoist/`](rope-mrope-powf-hoist/README.md) | ggml-cuda: `rope_multi` computes the M-RoPE section power `powf(theta_scale, iw/2)` once instead of once per section arm (the arms are lane-divergent, so `powf` ran per arm taken) | **block 10** (r174, contributor PR #249) | cut against `6050b467c`; bit-identical, kernel 3.20 → 2.85 µs, +0.65 % decode on gfx1100 |
| [`recurrent-moved-cell-snapshots/`](recurrent-moved-cell-snapshots/README.md) | recurrent memory: a cell `find_slot` moves keeps its rollback snapshots (from 3 cells on, a rollback read another sequence's snapshot) | **block 03** (r195, contributor PR #261) | a deterministic gate (`test-recurrent-state-depth` Phase C) fails 15/15 before and passes 15/15 after, 1 GPU and 3 GPU `-sm tensor`; both patches apply on `6050b467c` and on master `0ec4027a2`; `archive/work/recurrent-moved-cell-snapshots/` |
| [`fusion-range-leaf-copy/`](fusion-range-leaf-copy/README.md) | ggml-cuda: the fusion range check must not skip a **leaf in the compute buffer** (a scheduler copy of a host expert table), which the fused gate+up+GLU could overwrite while reading it | **block 10** (r239, issue #287) | `git apply --check` clean on **`a691b2345`**; validated in the delivery tree (gfx1201, 1 GPU): the degenerate text becomes the unfused chain's byte for byte, production output and speed unchanged |
| [`tool-text/`](tool-text/README.md) | server: special-token strings in tool results and tool-call arguments, and turn-boundary strings in assistant text, are tokenized as text, so data from a tool can no longer forge a turn (`LLAMA_SERVER_TOOL_TEXT`, census) | **not in the delivery** (proposed as `wip/tool-text/`, contributor PR) | cut against **`e6d624b9a`**, `git apply --check` clean, CPU-validated there; the GPU arms ran on the `wip/` form (r353) |

## Backlog (not written up yet)

* **The masked-V / freed-cell kernel fixes** (HIP `fattn-tile.cuh`, HIP `fattn-mma-f16.cuh`, Vulkan
  `flash_attn.comp` / `flash_attn_cm1.comp`) — validated on gfx1151 + Vulkan, folded into the delivery,
  but **not** re-cut against unadulterated master: the HIP halves sit on the fork's native-bf16/WMMA FA
  path, so the upstream form needs a fresh port.

## Note for old paths

Until 2026-10-20 the candidates were flat files here (`UPSTREAM-PR-<name>.md` + `.patch`).  A record
written before then that cites `upstream/UPSTREAM-PR-<name>.md` means
`upstream/<name>/README.md`; the patch is unchanged and lives beside it.
