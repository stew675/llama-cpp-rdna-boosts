# Correctness-divergence audit campaign

**Status: OPEN (`TODO` #474), one item resolved.**  The campaign records here are `wip/`-only and are
never applied to a checkout; the fixes an item drives ship in `patches/` as ordinary delivery blocks when
they are resolved (A4 at r555).  `AUDIT.md` and `AUDIT-r542.md` are dated snapshots and are not rewritten;
this `README.md` carries the current item status and the active list.

This campaign holds the correctness-divergence audits of the delivery. The scope is **documented
numeric/correctness divergences** against the delivery's own prefill-logit limits (mean KLD <= 0.005,
same-top-p >= 98.0 %) and the default-on policy.  The audits themselves are documentation-only; the
session that resolves an item applies its fix, gates and release record through the normal flow.

## Files

* [`AUDIT.md`](AUDIT.md) -- the original audit, base `4c391996` (`v19-8e821c729-r527`).  It identified
  seven default-on items over the absolute limits (A1-A7), a set of correctly default-off lossy arms, and
  a list of documentation contradictions and policy recommendations.
* [`AUDIT-r542.md`](AUDIT-r542.md) -- the re-audit at `v20-8e821c729-r542` (tree `a345d810…`,
  `r528`-`r542`).  It records the correctness fixes that landed in the period, the unchanged status of
  A1-A7, the new **A8** non-RDNA4 generic BF16 MMB dense divergence (measured FAIL on gfx1100 and
  gfx1151, deferred in `wip/rdna3-mmb-bf16-precision/`), the still-open documentation contradictions, and
  the still-outstanding §6 recommendations.
* [`RESOLUTION-A4.md`](RESOLUTION-A4.md) -- the r555 resolution of A4 (`GGML_CUDA_MOE_KQ_F16` reverted to
  opt-in, exact INT8-WMMA IQ path decoupled; record `benchmarks/2026-12-18-moe-kq-f16-default-revert.md`).
* [`HANDOVER.md`](HANDOVER.md) -- the next-session cold-start prompt and current checkpoint.

## Item status

| ID | Mechanism | Status |
|---|---|---|
| A1 | `LLAMA_HC_MIX_Q6K` | **OPEN** |
| A2 | `LLAMA_FUSED_HC_MIX` | **OPEN** |
| A3 | `LLAMA_FUSED_DSV4_HC_PRE` / `_POST` | **OPEN** |
| A4 | `GGML_CUDA_MOE_KQ_F16` | **RESOLVED at r555** -- reverted to opt-in (`=1`), exact INT8-WMMA IQ path decoupled; confident-point A/B 0.007674 / 97.434 % (Qwen4) and 0.020436 / 97.886 % (Qwen3.6 Q6_K); BF16 direction retained on the opt-in arm (`RESOLUTION-A4.md`) |
| A5 | `LLAMA_SEQPAR` | **OPEN** |
| A6 | `GGML_CUDA_MMB_TINY_BF16_XH` / `MMB_BF16_DENSE` | **OPEN** |
| A7 | `GGML_CUDA_MMB_ROUTED` | **OPEN** |
| A8 | non-RDNA4 generic BF16 MMB dense | **OPEN** (deferred, `wip/rdna3-mmb-bf16-precision/`) |

## What remains (active)

Tracked as `TODO` **#474**:

1. Decide A8 (`wip/rdna3-mmb-bf16-precision/README.md`).
2. Triage A1-A3 and A5-A7: default-off (`=1` opt-in) or a recorded exception with a confident-point KLD/PPL
   table and a visible switch.  (A4 is resolved at r555 -- see the item status table and `RESOLUTION-A4.md`.)
3. Write the default-on numeric policy and resolve the `BF16 never default-on` arch scoping from r536.
4. Reconcile the remaining record contradictions (DSV4 pre/post, Q8_0 mixer, `q8ce` floor wording,
   `MMB_TINY_BF16_XH` vs `MMB_HC16`, `MOE_KQ_F16` reach; the `MOE_KQ_F16` purity-vs-flip contradiction is
   resolved by r555).
5. Add the gate/evidence instrumentation check (recommendation 4).
6. Decide the documented issue-#538 `--kv-unified` prefix residual and close the r541/r542 cross-arch
   validation gaps.

Record: `TODO.md` #474; `wip/CAMPAIGNS.md`; release `v20-c4b6890f8-r555` (A4).
