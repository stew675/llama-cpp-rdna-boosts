# bf16-activation-perf resolution (r685, 2026-12-28)

**Outcome:** promoted and released in `v20-96585a55b-r685` (base `96585a55b`, 20 official + `0300` = 21 default
blocks, 0 optional; tree `0ac6a157766c866bd56583ba288fa3faea4924d6`, derived tip `618f3e75a`).  The 13 campaign
patches were folded into existing layer blocks `0000`, `0003`, `0006`, `0007`, `0010`, `0011`, `0012`, `0014`,
`0016` and `0019` (no block added, renumbered or retired); the campaign directory moved whole here (no stub).

## What the campaign found and implemented

The r675 union of upstream BF16 activations (`--act-type bf16` / `LLAMA_ARG_ACT_TYPE=bf16`) routed every
BF16-result `MUL_MAT`/`MUL_MAT_ID` through an F32 temporary plus conversion (`ggml_cuda_mul_mat_via_type(..., F32)`)
and almost every delivery fast path was F32-result/F32-stream only, making BF16 ~40 % slower than the F32 default
on Qwen4.  The campaign restored native BF16 result stores and fusions across MMVQ/MMVF/MMQ/MMQ-MoE, added BF16
GDN decode/prefill (direct BF16 q/k/v in the RDNA4 chunked kernels), BF16 attention-gate `MUL -> Q8_1`,
F32-weight MMVF/router/topk and MMB tiny-M/f32-split on BF16 activations, a chain-exact BF16 MoE
weighted-reduction/down fold, exact INT8-WMMA routed MoE on BF16 streams, BF16-stream HC mixer/combine and
shared-expert gate folds, and the chain-exact BF16 `hc_gate_mix` fusion on the exact IQ4_NL/Q8_0 INT8-WMMA path
(`LLAMA_HC_GATEMIX_BF16=0` restores the unfused BF16 chain).  Unit 13 fixed `ggml_cuda_mul_mat_id_needs_sync()` to
gate its few-row-MMQ/MMF branches on `dst->type == GGML_TYPE_F32`, caught by `test-backend-ops -o MUL_MAT_ID`.
Default F32 behavior and logits are unchanged.

## Fold placement and delivery polish

Folded by replacing each campaign file with its final version at the last r684 block that touches it, preserving
exact r684 rung ownership for all untouched lines (`convert.cuh` -> `0003`; the two `mwr_fold_bf16_add_fused`
users deferred to `0014` to keep closure at 17).  `scripts/recut-chain.py` was not used (its repair passes are
not idempotent on the already-recuted r684 chain and produced 104 unbalanced / 44 closure).  One whitespace-only
line (`ggml/src/ggml-cuda/hc-mix.cu:2486`) was stripped in the fold, so the release tree
`0ac6a157766c866bd56583ba288fa3faea4924d6` is the campaign tree
`68f5d36a941e9de31a7c35dd5c8220807ea049e1` with that whitespace change (code identical).  No
`FILE-SET-RETIREMENTS.tsv` rows were needed (rung reconciliation 0 unexplained / 0 moved / 17 new).

## Validation and residuals

Campaign gate evidence (code-identical build `2bd12ba70`): `test-backend-ops -o MUL_MAT` **4126/4126** and
`-o MUL_MAT_ID` **1805/1805**; default F32 canonical prefill-logit **0.000000 / 100.000 %**; BF16 candidate
**0.000866 / 98.833 %** (limits 0.005 / 98.0); F32 coherence Qwen3.5-4B Q8_0 `7e6229b260f6` (1 GPU and 3-GPU
tensor); BF16 Qwen4 Q4_K_M greedy hashes `21760620d4ab` / `09983a97bde5` / `54c4744ca136` identical across default /
`LLAMA_HC_GATEMIX=0` / `LLAMA_HC_GATEMIX_BF16=0`; MTP four-axis `none == draft-mtp` on all four axes
(`9f20550520db`/`5d7c8e4f5ae0`/`d76b20260d9b`/`a36b056175c4`), prose acceptance 0.55495, target+draft BF16 0
declines; server target+draft BF16 0 declines with output parity; `llama-bench` Qwen4 Q4_K_M F32 pp512 4155.87 /
tg32 96.46 vs BF16 4196.89 / 97.86.  `validate-set.sh` PASS on the r685 set (closure 17/32, block syntax 73/76,
rung 0 unexplained / 17 new, whitespace OK).  Residuals filed as maintainer-approved `TODO` #507 (cross-arch
builds/tests on `fingon` gfx1100 and `halo` gfx1151), #508 (BF16 server-MTP short-arm regression vs F32: prefill
-3.6 %, decode -11.4 % on Q4_K_M + external MTP head despite identical acceptance/output) and #509 (BF16-weight
`wtype 2` HC gates stay on cuBLAS/`DSV4_HC_PRE`, not fused `hc_gate_mix`; BF16-WMMA deliberately not added because
it is not chain-exact).

**Records.**  `WORKLOG.md` 261228.019-261228.032, `INVARIANTS.md` r685, `GREEDY-PURITY.md` §141,
`patches/README.md` 261228.031, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §76 (extended §10.9/§10.10),
`scripts/numeric-defaults.tsv`, `TODO.md` #507-#509, `wip/CAMPAIGNS.md` archive entry.
