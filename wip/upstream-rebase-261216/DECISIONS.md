# DECISIONS — the campaign's decision log

Numbering is `D3xx` to keep it distinct from the archived `D2xx` (261206) and `D1xx` (261130) registers.

**A decision row exists because a resolution could not be made mechanically.** The maintainer decides; the line
below records the *substance* of the decision, who made it and when — never a quotation (`AGENTS.md` →
*Editing the docs*). **Until a row is `DECIDED`, the campaign does not proceed past the conflict it describes.**

---

## D301 · `0301` is already retired — this campaign keeps it retired

**Status:** DECIDED — the maintainer's direction, 2026-12-16 (briefing item (a)), reconciled against the repo
state.
**Blocks:** `0301` (already deleted at r444), `0010` (owner of the ported adaptations).

**The situation.** The briefing named `0301` (Qwen4, upstream PR #33626) as a risk for this rebase. It was
**already retired** at the previous re-base (r444): `archive/work/upstream-rebase-261206/DECISIONS.md` **D201**
ported its two `qwen4exp.cpp` adaptations (the dense-branch fall-through to the shared-loop MTP head, and the
`n_ff_exp = std::max<int64_t>(n_expert_used, 1)` guard) into block `0010`, added the
`patches/FILE-SET-RETIREMENTS.tsv` row for the `81a22ceb7 → 8e821c729` transition, and deleted the block.
`release.json` at r545 reads `n_default: 21`, `n_temporary: 1` (only `0300`), and `patches/` contains no
`0301` file.

**Decision.** Confirm `0301` stays retired: no block is created, renumbered or deleted for it in this
campaign. Upstream's new Qwen4 changes are handled under **D303** (delivery's `qwen4exp.cpp` wins; genuine
additions measured). Before the final re-cut, re-verify that block `0010` still carries the two adaptations
above.

**Proof owed at the final re-cut:** `check-rung-file-sets.py` green (no new unexplained loss); a
Qwen4-35B-A3B greedy-text arm on the re-cut tree; `n_default`/`n_temporary` unchanged (21/1) unless a later
decision changes them.

---

## D302 · Upstream's MoE cache stays separate and dormant; the delivery's CUDA cache is primary

**Status:** DECIDED — the maintainer's direction, 2026-12-16 (briefing item (b)); carries
`archive/work/upstream-rebase-261206/DECISIONS.md` **D202** and its amendment.
**Blocks:** `0008` (delivery CUDA expert cache, unchanged), `0015` (host pool/GTT), the delivery's two
adaptations to upstream's `src/llama-moe-cache.cpp`.

**The situation.** Upstream's host-side MoE cache (`src/llama-moe-cache.cpp` + `llama-moe-cache.h`) grew
again in this delta: **10 commits, +1 791/−167**, including pipelined direct I/O, graph-time lookup/fill,
using prefill scratch space as a decode cache, deduplicated banks across looped layers, CPU-share
computation, and per-device binding (`90a6562cd`, `9ffa84fc8`, `e58e01624`, `ade310008`, `4f70dda52`,
`16284da37`, `f8b2ea0be`, `864f14b86`, `d8f2a2a26`, `c4b6890f8`). The delivery's MoE cache is a **different
engine entirely**: the CUDA-side slab/expert cache in `ggml/src/ggml-cuda/moe-expert-cache.{cu,h}` /
`moe-cache*`, with in-place band, gather, take-over promise, used-expert bitmap and host pool (block `0008`).

**Decision (functional, not stylistic).**
1. Keep upstream's engine whole and separate; do **not** route the delivery's expert access through it, share
   a residency policy, share a knob, or let it change `-lme`/`--host-experts` placement.
2. `--moe-cache-mib` stays **default off** (`moe_cache_size == 0`), so upstream's engine remains dormant by
   default and the delivery's CUDA cache is the primary, active default path.
3. Preserve the delivery's two adaptations to upstream's file: `llm_split_mode_is_tensor_like(model.split_mode())`
   in place of `== LLAMA_SPLIT_MODE_TENSOR` (block `0300` `-sm relaxed-tensor`), and the `GGML_OP_RESHAPE`
   cross-check on `sel`.
4. Inspect `b3f8560b5` ("Optimize MUL_MAT_ID for MOE cache") carefully: if it is upstream cache internals,
   keep it on that side; if it reaches the delivery's routed-expert MMQ/MMVF path or moves a band boundary,
   treat it as a delivery-path change and require the width probe/census/gates.

**Gates that prove the primary engine ran:** `scripts/gate-host-pool.sh` (its `MoE expert cache:` /
`takeover=` census must fire), `gate-gather-mask.sh`, `gate-moe-promise.sh`, `gate-prefill-logits.sh` on a
host-expert shape, and same-seed greedy text on the default path.

---

## D303 · `qwen4exp`: the delivery's graph wins; upstream additions adopted only on measurement

**Status:** DECIDED (direction) — the maintainer's direction, 2026-12-16 (briefing item (c)); method follows
`archive/work/upstream-rebase-261206/DECISIONS.md` **D203**.
**Blocks:** `0010` (label owner), `0012`, `0014`, `0016`, `0007`, `0000`.
**Upstream commits to watch:** `218c576c8`, `d820375bd`, `d521ac526`, `60322a5cc`, `e80a04cbb`, `b046a8d2d`,
`6d44fea7e`, `e24105dc9`, `c0c90515a`, `7bc939427`, `b344b48b1`, plus any other commit touching
`src/models/qwen4exp.cpp`.

**The situation.** `src/models/qwen4exp.cpp` is the deepest collision: the delivery rewrote it (+2 757/−403)
and upstream modified it in 7 commits (+370/−58) plus related files. **The default is the delivery's work.**

**Decision.** On each conflict:
1. Keep the delivery's mechanisms, fusions, adaptive-MTP/QSA/streaming-KV/hyper-connection behaviour and
   knobs as the default; union upstream's new *capability* where it can coexist (Q-1/Q-2 of `PROCEDURE.md`).
2. Where upstream changed a *shape* the delivery does not have (e.g. one fused `eh_proj` matmul, a direct PLE
   conv op, K/V row-list QSA attention, a kernel flag), keep both if possible and **measure** the delivery's
   form against upstream's carried form on the delivery's own shape (`Qwen4-35B-A3B`, 3 GPU `-sm tensor`, MTP
   where relevant, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`). Adopt upstream's only on a measured
   win; record a loss in this file and keep the delivery's.
3. Any change that would delete/disable/regress a delivery arm (especially the r441 PLE conv fold, the QSA
   derived visibility/top-k path, the delivery's hc fusions, or MTP) is a **Q3 stop-and-ask**, not a
   resolution.
4. Re-verify the two D201 adaptations in block `0010` survive (dense-branch fall-through to the MTP head;
   `n_ff_exp` max guard).

**Gates to run on qwen4exp hops:** `gate-hc-fusions.sh` (both hc weight classes + up-kernel censuses),
`gate-ple-conv.sh`, `gate-qsa-multiseq-purity.sh`, `gate-qwen4exp-quant-coherence.sh`,
`gate-meta-slot.sh`, `gate-mtp-dev-rows.sh`/`gate-mtp-hnorm.sh` when MTP is touched, plus
`gate-prefill-logits.sh` and same-seed greedy text.

---

## D304 · `ca230f755` (`common.cuh` split) is a structural port, not a replacement

**Status:** OPEN for resolution at HOP-10 — mechanical direction recorded now, decision needed only if a
delivery arm cannot be re-homed.

**The situation.** Upstream #280 moves ~1 384 lines of `ggml/src/ggml-cuda/common.cuh` into new
`common-{arch,context,fastdiv,float,launch,math,reduce}.cuh` and adds `mm.cu/.cuh`, `mmq-config.cuh`
(with #247 adding `quantize-types.cuh`). The delivery owns +1 765 lines in `common.cuh` plus
`common-rdna-host.cuh` and cone headers.

**Direction.** Take upstream's split; re-home every delivery addition into the matching new header; preserve
every delivery symbol (`preserve.py` green) and function body (per-file line check); do not flatten the split
back. If any delivery arm cannot be re-homed cleanly without changing its mechanism, stop and ask.
