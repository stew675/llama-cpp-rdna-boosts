# DECISIONS — the open questions this climb must carry, and the ones it inherits

The previous campaign's register is
[`archive/work/upstream-rebase-261216/DECISIONS.md`](../upstream-rebase-261216/DECISIONS.md)
(D201/D203 `0301` retired, D302 MoE cache separate, D303 qwen4exp delivery wins, plus the HOP-1…HOP-12
carry notes). Its rulings carry forward unless this delta changes the facts.

A row marked **OPEN** is a stop-and-ask under `AGENTS.md` rules 12/13/14: do not commit a resolution that
settles it without the maintainer's answer. A row marked **CARRIED** records the inherited policy and the
question this delta asks about it.

---

## D401 — CARRIED / OPEN question: upstream CUDA TQ1_0/TQ2_0 support beside delivery block `0009`

**Context.** `775593b4b` (HOP-7) adds upstream CUDA support for TQ1_0/TQ2_0 (589 lines, 19 files). Delivery
block `0009` is the whole-cloth TQ1_0/TQ2_0 path from contributor PR #358 with its own kernels, authorship
trailer and `gate-tq.sh` (`LLAMA_TEST_OP_NMSE=1` must read exactly 0 on every value, three-arm text identity,
census non-vacuity, non-TQ neutrality).

**Carried policy.** Never replace, renumber or narrow the delivery's TQ types/predicates/instances; keep the
contributor authorship and credit (`CONTRIBUTORS.md`, `scripts/check-credit.sh`).

**Question for the maintainer.** If both support TQ1_0/TQ2_0 on CUDA/HIP and can coexist (e.g. upstream's
new load-path/instance table as an additional route while the delivery's kernel family stays the default),
is the desired outcome the union with a census naming which ran, or should upstream's support be kept
unreachable/inert on the delivery path? Any competing dispatch hunk is a stop-and-ask.

**Maintainer's ruling (2026-12-20).** Measure both implementations. If upstream's TQ path is at least as
performant as the delivery's, retire the delivery's version (the measurement is reported and the drop is
recorded; do not replace on performance parity unattested by an op-level/end-to-end measurement). Until that
measurement exists, keep the delivery's TQ path and its `gate-tq.sh` oracle.
**HOP-7 outcome (tree `7dc8e8b3`, 2026-12-20).** Upstream `775593b4b` is unioned additively and **inert on AMD**:
upstream's own `ggml_cuda_should_use_mmq()` sets `mmq_supported = !GGML_CUDA_CC_IS_AMD(cc)` for TQ1_0/TQ2_0, and
delivery `supports_op` / `ggml_cuda_mul_mat` routes TQ MUL_MAT to `tq.cu` on HIP (upstream's MMQ/MMVQ TQ arms are
not dispatched; GET_ROWS uses the delivery kq path).  No competing dispatch existed to choose between, so **no
delivery TQ code was retired**; block `0009` stays the active path.  Measurement report: delivery TQ
`gate-tq.sh` **PASS 18/18** (NMSE exactly 0 on 61 MUL_MAT + 16 GET_ROWS, three-arm text identity, census
default/fuse-off/CPU-off, dense neutrality); upstream path could not be measured as an arm on this box without a
temporary dispatch switch because its AMD guard and the delivery `supports_op` shadow it.  Keep delivery TQ;
upstream's CUDA TQ support (convert/dequantize/vecdotq/mmq/mmvq/load-tiles/configs/instances) remains as an
additional capability.  **Status:** CARRIED — no retirement; delivery TQ path is the default and is gate-green.

---

## D402 — CARRIED (policy): upstream MoE cache stays separate and dormant

**Ruling (carried from D202/D302, the maintainer's decision recorded in substance 2026-12-16/17).**
Upstream's host-side expert cache (`src/llama-moe-cache.cpp`/`.h`) and the delivery's CUDA slab/expert cache
(`ggml/src/ggml-cuda/moe-expert-cache.{cu,h}`, block `0008`) are **two engines**, kept separate. Upstream's
engine stays whole and dormant (`--moe-cache-mib` default off; the delivery's CUDA cache is the primary
default path). Do not route the delivery's expert access through upstream's cache, share its residency
policy, or let it change `-lme`/`--host-experts` placement.

**This delta adds:** `4fd791031` (Gate/Up/Swiglu hunk in upstream's cache), `0c93da0d7` (`--moe-cache-fit`:
upstream's CLI/fit/context plumbing across 18 shared files), `000778bff` (in-graph lookup after experts
pinned). **Adaptation:** keep the delivery's two edits in `src/llama-moe-cache.cpp`
(`llm_split_mode_is_tensor_like(model.split_mode())` and the `GGML_OP_RESHAPE` `sel` cross-check); union the
CLI/help/fit plumbing without changing delivery defaults; inspect `4fd791031` so it does not leak into the
delivery fusion dispatcher. **Status:** CARRIED (no new approval needed unless a hunk would change the
delivery default or route).

---

## D403 — CARRIED (policy): `qwen4exp` delivery wins; measure genuine additions

**Ruling (carried from D201/D203).** `0301` stays retired (`n_blocks` 20 / `n_temporary` 1 / `n_default` 21,
no `0301` in `patches/`). The delivery's `qwen4exp.cpp` graph is the default: QSA derived visibility, PLE conv
fold, hc fusions, DFlash layer-input taps, MTP head.

**This delta's upstream `qwen4exp.cpp` commits:** `858a5fe92` (reject PLE metadata with overlapping head
ranges — additive validation, keep), `77ea610b2` (NextN width, see D405), `b8cf501a3` (create_memory move, T-102),
`79513e8fb` (attention output gate on strided view, drop `cont` — **measure op-level** against the delivery
graph before adopting; keep both arms and record owed measurement if not measurable now).

**HOP-9 outcome (tree `d8ac284a`, 2026-12-20).** `79513e8fb` (attention output gate on the strided view, drop
`cont`) is carried for upstream-owned `clef`/`clover-moe`/`qwen35`/`qwen35moe`/`qwen3next`; in delivery-owned
`src/models/qwen4exp.cpp` the hunk is **not** adopted — the delivery graph (`ggml_cont_2d` gate + 2-D mul) is
kept as the default per D403.  The op-level A/B measurement of that gate change on qwen4exp remains owed (no
delivery arm/knob removed; no TODO filed without maintainer approval); qwen4exp MTP target text remains
`21760620d4ab` on the target tree.  **Status:** CARRIED — delivery graph wins; measurement owed.

**HOP-11 outcome (tree `11a7203e`, 2026-12-20).** `d2413cefa` (grouped Q heads for indexed bias in MMA FA) is
carried in the shared `fattn-common.cuh`/`fattn-mma-f16.cuh`/`fattn.cu` union; the delivery keeps its RDNA
bias best-kernel fallback (`TILE`/NONE) and `qwen4exp.cpp` is untouched.  `muse-glimmer`/vocab/inkling changes
did not touch qwen4exp; qwen4exp MTP sidecar target text remains `21760620d4ab` (== HOP-9).  The op-level A/B
measurement of the strided-gate addition on qwen4exp from HOP-9 is still owed.  **Status:** CARRIED — delivery
graph wins; measurement owed.

---

## D404 — CARRIED (policy): `test-backend-ops` split — delivery tests are re-homed, none dropped

**Context.** `ef5421c58` deletes `tests/test-backend-ops.cpp` and splits it per op group; the delivery adds
test cases/harness hooks in blocks `0000`, `0004`, `0006`.

**Ruling.** Port every delivery test/hook into the new group file (`common.{cpp,h}`, `fusion.cpp`,
`attention.cpp`, `gemm.cpp`, `other.cpp`) rather than resurrecting the old file or dropping cases. The
re-cut's block attribution of those tests follows the new files. **Status:** CARRIED (a resolution rule, not
a feature choice; the block structure is unchanged).

---

## D405 — CARRIED / OPEN question: NextN hidden-state width vs `n_embd_out` vs `n_embd_out_impl`

**Context.** `77ea610b2` (HOP-6) separates the NextN hidden-state width from `n_embd_out` across 15 files. The
delivery carries `n_embd_out_impl` and the `gate-embeddings.sh` row-width contract (r486).

**Carried policy.** Keep both capabilities: add upstream's field/plumbing without renaming, removing or
narrowing the delivery's `n_embd_out_impl`/embeddings behaviour.

**Question for the maintainer.** If the two widths cannot be represented without a single canonical field
(e.g. upstream renames `n_embd_out` semantics in `llama_hparams` and the delivery's `n_embd_out_impl` is a
runtime graph width), confirm the union shape: keep `n_embd_out_impl` as the graph-produced width and add
upstream's separate NextN width alongside it.

**Maintainer's ruling (2026-12-20).** Keep both capabilities, and verify there are no correctness issues:
run `gate-embeddings.sh`, an MTP/NextN model-load + decode arm, and the prefill-logit/coherence oracles.
**Union shape taken at HOP-6 (tree `bd295c793`).** Both widths are kept: `qwen4exp.cpp`/`deepseek4.cpp` set
`n_embd_out_impl = n_embd_nextn_impl = hc_mult * n_embd`; `deepseek41.cpp` sets `n_embd_out_impl = n_embd` and
`n_embd_nextn_impl = 0`.  `n_embd_nextn()` is the wide NextN width and `n_embd_out()` remains wide, so the
delivery `embd_row`/`gate-embeddings.sh` row-width contract and its non-vacuity hold.  Verification: coherence
`1c5d32ac537d` == HOP-0..5, prefill-logits KLD `0.000000 / 100.000 %`, `gate-embeddings.sh` 4/4 PASS
(`n_embd=2048`, `n_embd_out=8192`), Qwen4-35B-A3B Q4_K_M MTP sidecar decode target text `21760620d4ab` == no-MTP.
**Status:** CARRIED — union implemented and correctness verified at HOP-6.

---

## D406 — CARRIED (policy): server scheduling union has the delivery's priority

**Context.** `7de71dc21` (shared-prefix prompt across slots, HOP-5) and `a537382b2` (pause/recompute when the
unified KV cache is full, HOP-8) land on delivery block `0016`'s admission / KV full-stop / parking /
slot-scheduler code; `bc90d5510`, `3e3b48794`, `075e6c75d` also touch the server surface.

**Ruling.** Make **one** union scheduling site with the delivery's admission, victim rule, `n_batch_fill` cap,
parking and reuse ordering taking priority; add upstream's new capability where it does not displace a
delivery arm. Do not drop a delivery gate arm; run `gate-kv-admit.sh` (and `--self-test`),
`gate-park-idle-slots.sh`, `gate-cache-ram.sh`, `gate-prefill-fairness.sh`, `gate-prefill-duty.sh`,
`gate-server-text-reuse.sh`, `gate-prefill-progress.sh` and `test-server-component`.

**HOP-8 outcome (tree `27ad375e`, 2026-12-20).** One union implemented in `server-context.cpp`/`server-slot-sched.cpp`:
the delivery KV admission verdict still runs first (then upstream's paused-request check); `n_slot_release` and
upstream `pop_deferred_tasks` coexist with delivery fair-share/duty/parking/`n_batch_fill`.  Two integration
fixes: (1) paused recompute tokens are included in `share_prompt_budget` and the PREEMPTED batch branch is capped
by `prompt_budget`/`n_batch_fill` (otherwise the delivery fair-share gate starved a paused slot forever);
(2) upstream preemption is enabled only when both delivery mechanisms are enabled (`kv_admit && kv_full_stop`),
so the delivery kill-switch gate arms (`over0`, `full0`) still reproduce the pre-amendment HTTP 500 paths.  No
delivery gate arm dropped.  Verification: `gate-kv-admit` PASS all arms + `--self-test` PASS (23 failing checks);
`gate-cache-ram`, `gate-prefill-fairness`, `gate-prefill-duty`, `gate-server-text-reuse` 20/20,
`gate-prefill-progress` PASS; `test-server-component` 83/587; `gate-park-idle-slots` A–D + compaction PASS with
E==E1 pre-existing failure (REPORTED).  
**HOP-10 outcome (tree `2c32f9ae`, 2026-12-20).** `3e3b48794` reports the per-request usable slot context as
`/models` (+ `/v1/models`) `context_length` (loaded: child `meta.n_ctx`; unloaded: `resolve_slot_context_length`
from the resolved preset/CLI); `075e6c75d` drops `u8path` from the server.  Union additive; the manual router arm
confirmed 256 unloaded == loaded `meta.n_ctx` == 256 after unload (ctx 512, parallel 2; `n_ctx_train` 262144)
and `test-server-component` 83/587.  `8f3abefc7` (KV cache re-create when auto FA resolves disabled) is carried
in `llama-context.*` with delivery `params_mem`/`create_memory` hooks intact; `gate-kv-residency` PASS.
**Status:** CARRIED — union implemented and verified.

---

## D407 — RESOLVED at r608: upstream sparse-tile FA enablement on RDNA3/4 and CDNA1 ADOPTED on measurement

**Context.** `9eb67f8fe` (HOP-8, #101) optimizes the sparse-tile masking kernel and tunes sparse tile FA for
RDNA3/4 and CDNA1, including removing the GCN-only guard in the kernel body and adding a HIP sparse-tile
dispatch heuristic.  The delivery invariant r401/D109 (INVARIANTS.md) deliberately compiles the sparse tile arm
out of RDNA builds (`#if defined(GGML_USE_HIP) && defined(GCN)` around the dispatch/predicate, `#ifndef GCN`
`NO_DEVICE_CODE` guard, and no `..._tile_shall_use_sparse` symbol in RDNA `.so`).

**HOP-8 outcome.** Kept the delivery GCN-only compile-time gates and wrapped upstream's new sparse-tile
dispatch block in the same `defined(GGML_USE_HIP) && defined(GCN)` guard; carried the shared mask-kernel
compaction optimization, combine-results tuning and MMA sparse changes unaffected by that gate.  No delivery
arm/kernel/knob removed; build/FA matrix green.

**Question for the maintainer.** Whether to fund an op-level/FA-matrix measurement of upstream's RDNA3/4/CDNA
sparse-tile path and (if it wins) change the delivery's GCN-only invariant.  Until answered, the existing
GCN-only invariant is the deliverable default.  **Status:** RESOLVED at r608 — measured and adopted; the RDNA/CDNA
sparse-tile path is the deliverable default and the GCN-only compile-time gates are removed (HIP-only dispatch,
F16 kernel pair only, decode/verify band uniform via decode-width evaluation).  Evidence: `benchmarks/2026-12-23-rdna-sparse-tile-fa.md`,
`WORKLOG.md` 261223.010, `INVARIANTS.md` r608, `GREEDY-PURITY.md` §127.

---

## Open questions to add as the climb discovers them

Append here with the next free `D4xx` number. Each row must name the exact question, the evidence, what a
fix would touch, and the maintainer's answer once given.

---

## HOP-12 / HOP-13 / FINAL RE-CUT outcomes (2026-12-20, final tree `9e8d095f`, snapshot `6a72ead81`)

- **D401 — CARRIED, no retirement.** HOP-12 carried upstream's metal TQ1_0 support (`8f504eec6`) additively;
  delivery block `0009` remains the active CUDA/HIP TQ path and `gate-tq.sh` passed **18/18** on the final
  tree.  `mmvq-moe.cu` gained the missing TQ1_0/TQ2_0 explicit instantiations required by HOP-7's upstream
  CUDA TQ dispatch union (undefined symbols in `libggml-hip.so`); no delivery TQ code retired.
- **D403 — CARRIED; measurement still owed.** qwen4exp delivery graph kept through HOP-12/13; the op-level A/B
  of upstream `79513e8fb` strided attention-output-gate hunk on qwen4exp is still owed (no TODO filed).
- **D406 — CARRIED; unchanged.** HOP-12/13 did not alter the server scheduling union; final-tree evidence
  includes `test-server-component` 83/587 PASS.
- **D407 — OPEN (unchanged).** No maintainer decision/measurement on upstream sparse-tile FA for RDNA.
- **HOP-13 findings fixed in flight (correctness, no decision):** (1) `common-rdna-host.cuh`
  `ggml_cuda_mm_scale_foldable` now declines routed `MUL_MAT_ID` per-tensor NVFP4 scales (pre-existing
  HOP-11 upstream #33745 `gate_up_only` abort in `MUL_MAT_FUSION`; plain `ggml_cuda_op_mul_mat_scale` applies
  it exactly); (2) `mmvq-moe.cu` TQ instantiations above.  Both folded into HOP-13 tip in carry and block
  ownership in the final re-cut; final tree byte-identical to carry.

---

## r579 promotion outcomes (2026-12-21, final tree `075df07d`, snapshot `6a72ead81`)

- **D403 — CARRIED; measurement still owed, now tracked as `TODO` `#483`.** The r579 promotion kept the
  qwen4exp delivery graph; the op-level A/B of upstream `79513e8fb`'s strided attention-output-gate hunk remains
  owed.  The maintainer pre-approved extracting the follow-up into `TODO.md`; no delivery arm changed.
- **D407 — OPEN; tracked as `TODO` `#484`.** The delivery keeps the GCN-only sparse-tile FA gates; the upstream
  RDNA3/4/CDNA measurement and the maintainer's decision remain open.
- **D401 / D402 / D404 / D405 / D406 — unchanged / CARRIED.** r579 added one in-flight correctness fix: the
  multi-ADD/MUL dispatcher (`ggml-cuda-try-fuse.cu`) now calls `ggml_cuda_check_fusion_memory_ranges()` before
  fusing a chain, because a source (e.g. a LoRA adapter operand) overlapping the final output buffer caused a
  read/write race; this is a correctness fix for a fusion replacing node outputs, not a policy change.

---

## r608 outcome (2026-12-23, tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0`, release `v20-6a72ead81-r608` prepared)

- **D407 — RESOLVED by measurement: upstream `9eb67f8fe` sparse-tile FA ENABLED on RDNA3/4 (and CDNA1) with the
  delivery GCN-only compile-time gates removed.**  Op-level `FLASH_ATTN_EXT` matrix green on gfx1201 (8024 cases,
  0 FAIL), gfx1100 (7968, 0 FAIL) and gfx1151 (7968, 0 FAIL).  Sparse-hint perf: F16 sparse tile is flat in `n_kv`
  and wins up to 13.8x (gfx1201), 21.2x (gfx1100) and 20.5x (gfx1151) at `kv=65536, n_kv_max=2048`; 43 matched
  cases per box.  The upstream predicate is kept F16-only (restores `type_K == F16 && type_V == F16`; the
  delivery's widened predicate compiled a BF16 sparse instance that hits a `static_assert` and ran quantized caches
  through a whole-cache F16 conversion that lost 1.2-1.7x at `kv=4096/16384`; its widened V-native loader also
  ignored `use_sparse` and the node scratch missed the forced conversion — both latent defects are unreachable under
  the restored F16-only predicate, the V guard kept as hardening).  The decode/verify band evaluates the heuristic
  at `n_q = 1` so a W=1 decode and its verify width take one arm (`GREEDY-PURITY.md` §127).  No model on this fleet
  sets `n_kv_max > 0`, so all validated models are bit-identical: canonical prefill-logit **0.000000 / 100.000 %**
  (base PPL 5.9322), coherence gfx1201/gfx1151 `111 chars sha=7e6229b260f6`, gfx1100 `116 chars sha=0fcee4c7c9cb`.
  Amended blocks `0000` (fattn-tile.cuh) + `0016` (fattn.cu), no block added/renumbered; numeric register row
  `r608-sparse-tile-fa`; `TODO` #484 retired.  Boundary losses recorded in the benchmark record (one 0.85x case at
  gfx1201 hsk=576/512 kv=4096 and one 0.90x at gfx1100 hsk=256 kv=4096).

## r605 outcome (2026-12-23, tree `022b5305453e587d8095cf1bb26bfac32976ea43`, release `v20-6a72ead81-r605` prepared)

- **D403 — RESOLVED by measurement: upstream `79513e8fb` attention-output-gate hunk ADOPTED on qwen4exp.**  The
  owed op-level A/B swapped only `llama_model_qwen4exp::graph::build_layer_attn`'s gate hunk (no `CONT`;
  `sigmoid` reads the strided gate view; `reshape_3d`/`reshape_2d` around the `mul`) against the delivery graph.
  `GGML_CUDA_OP_TIMING=1` on Qwen4-35B-A3B Q4_K_M (`-ncmoe 44`, 5268-token prompt): delivery 10 `CONT
  gate_reshaped` copies (0.726–0.771 ms each; gate entries 12.456 ms / 690 nodes) vs swapped 6.482 ms / 680
  nodes (-10 launches, -5.974 ms), decode gate fused in both arms (T=1 0.071 vs 0.072 ms, 172 nodes);
  end-to-end `llama-bench` neutral-to-small-win prefill inside noise and flat decode; same-seed greedy text
  `254 chars sha=b1878693a1fe` identical; MTP target arm `88 chars sha=21760620d4ab` identical with/without
  `draft-mtp`; qwen4exp prefill-logit point `-0.000000 / 100.000 %` (base PPL 5.5294, bit-identical).  Folded into
  existing blocks `0007` (no longer adds `ggml_cont_2d`) and `0012` (no longer deletes the reshape lines); no
  block added/renumbered/retired.  `TODO` #483 retired.  Also closed here: `TODO` #485 (`gate-ffn-even-split`
  anchors re-recorded as the r546 re-base re-baseline; the `3784507d3 -> 075df07d` fusion alias fix was ruled
  out by matching pre-fix/fixed texts).

