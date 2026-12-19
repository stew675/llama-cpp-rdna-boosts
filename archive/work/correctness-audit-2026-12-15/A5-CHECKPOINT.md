# A5 checkpoint — `LLAMA_SEQPAR` baseline on the r568 tree (pre-change)

**STATUS: RESOLVED at r569 (2026-12-19, local tree ready for maintainer sign-off).**  The exact F32 gather wire
is default ON and bit-identical to `LLAMA_SEQPAR=0` across the full matrix (Flash-Next and Qwen4, 2/3 devices,
ub512..4096, RS=0, relaxed-tensor, ce; 0.000000 / 99.990-100.000 %), the Qwen4 shared-expert MMB floor crossing
is fixed with `ggml_mul_mat_set_full_tokens`, the BF16 wire is opt-in only, `gate-seqpar.sh` is re-cut and PASS,
and `release.json` is `v20-c4b6890f8-r569` (tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`, derived tip
`617e05cec`).  **No delivery commit/tag/push, fork refresh, container publish or issue #558 comment yet.**  See
`RESOLUTION-A5.md`, `A5-final-261219.log`, `A5-matrix-261219.txt`, `benchmarks/2026-12-19-seqpar-f32-exact.md`.
The r568 baseline text below is kept as the historical checkpoint.

**Historical status (r568, pre-change):** **OPEN, prepared for a fresh session.**  This session made no delivery-source change; it recorded
the r568 baseline and the first resolution experiment.  **Base tree** `22c63e23e9cc4595624eac1f8581c36ef3354720`
(derived tip `2601c33a0`, release `v20-c4b6890f8-r568`; delivery tag `v20-c4b6890f8-r568` on `925a8145`,
release-actions commit `d919d324`).

## 1. The item

Item **A5** of `AUDIT.md` / `AUDIT-r542.md`: sequence-parallel prefill (`LLAMA_SEQPAR`) is **default ON** on
Linux/non-Windows (OFF on `_WIN32`), with the **BF16 gather wire** (`LLAMA_SEQPAR_GATHER_BF16` default 1), and
was recorded at 0.014184 / 96.373 % (family-switch point) against the 0.005 / 98.0 % prefill-logit limits —
over limits, accepted as a "batch-width family switch + lossy wire trade".  The target for the resolution is the
campaign's preferred shape: **a performant at-or-near-exact (ideally bit-identical) default-ON path that does not
give up the sequence-parallel speed-up** — not a silent default-off revert.

## 2. Current r568 baseline (measured 2026-12-19, before any A5 change)

Box: `soar`, 2 x R9700 gfx1201, ROCm 10.2.0.  Model:
`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`.
Pins/args: `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0` (exported by the gate), `HIP_VISIBLE_DEVICES=0,1`,
`-sm tensor -ncmoe 47 -ot per_layer_token_embd.*=CPU`.  Gate command:
`./scripts/gate-seqpar.sh --record` → **PASS rc 0**; raw log:
`archive/work/correctness-audit-2026-12-15/A5-baseline-261219.log`.

Key gate values (r568):

| arm | result |
|---|---|
| OFF text anchor (`LLAMA_SEQPAR=0`, `-ub 1024`, n=64) | `91ef8940d66e` |
| ON default (BF16 wire) text | `80e0fa129344` |
| `-sm relaxed-tensor` ON text | `80e0fa129344` == tensor ON |
| `-sm layer` ON vs OFF | both `3205db133b1d` (inert) |
| below-MIN ON vs OFF | both `91ef8940d66e` (inert) |
| OFF logits vs recorded base | **-0.000000 / 100.000 %** |
| same-kernel `-ub 256` control vs OFF base | 0.010572 / 96.863 % |
| **F32 wire** (`LLAMA_SEQPAR_GATHER_BF16=0`) vs OFF base (ub512 gate point) | **-0.000000 / 100.000 %** |
| shipped BF16 wire default vs OFF base | **0.012732 / 96.461 %** |
| BF16 round-only control (`GGML_SEQPAR_GATHER_ROUND=1`) | 0.012732 / 96.461 % (identical) |
| ub2048 / ctx2048 / ch10 point: F32 wire vs OFF base | **0.000000 / 99.990 %** (base uint16 top-tie) |

Census (`-lv 4`, `-ub 1024`): `sequence parallelism engaged: T = 1024, 5 token_scatter nodes (3 fold an
all-reduce, 2 are local slices), 5 all_gather nodes, 9 subgraphs`; executed `reduce-scatter 3 by the comm
backend (copy engine), 0 as all-reduce + slice ...; token all_gather 5 by the comm backend (copy engine), 0 as
generic copies`.

**Important finding (changed from the r291/r485 record):** with the current exact-default chain (`r564-r568`
A1/A2/A3/A4/A6), the **F32 gather wire is bit-identical to `LLAMA_SEQPAR=0`** on the 2-device gate point
(`-0.000000 / 100.000 %`) and at `ub=2048` (`0.000000 / 99.990 %`); the **only** source of the over-limit A5
divergence at these points is the default **BF16 wire rounding** (`0.012732 / 96.461 %`).  The old record's
`F32 wire 0.010644 / 96.833 %` was from the pre-r564 chain and is superseded by the r568 baseline.

**Recorded bases (do NOT re-record on a candidate tree):** in `~/.cache/rdna-boosts/gates/`:
- OFF gate base: `prefill-logit-gfx1201-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002-xncmoe-47-ot-per-layer-token-embd.-CPU-dev0-1-smtensor-rocm-10.2.0-gfx120X.kld`
  (PPL 2.8475, sha256 `c8464a0f...`).
- family-switch base + control-ub256 files (same stem with `-familyswitch-...` and `...-control-ub256.kld`,
  PPL 2.8458, sha256 `e4d70140...`).
- ub2048/ch10 base (same stem with `-ub2048-ch10-...`, PPL 2.5354, sha256 `826b56e7...`).

**Throughput on r568** (`llama-bench -m <model> -sm tensor -ngl 99 -ncmoe 47 -ot per_layer_token_embd.*=CPU
-p N -n 0 -b 4096 -ub 4096`, env pins above, interleaved, never parallel):

| prompt | OFF (`LLAMA_SEQPAR=0`) | F32 wire (`LLAMA_SEQPAR_GATHER_BF16=0`) | BF16 wire default |
|---|---:|---:|---:|
| p8192 (2 runs) | 2424.4 / 2460.2 t/s | 2639.9 / 2666.8 t/s | 2763.9 / 2774.6 t/s |
| p31500 (2 runs) | 2238.2 / 2313.8 t/s | 2441.6 / 2477.5 t/s | 2550.8 / 2554.9 t/s |

Relative: F32 wire is **+8.1 % over OFF** at p31500 (+8.4 % at p8192) and **~3.8-4.3 % below BF16 wire**.
Note the absolute r568 numbers are below the 2026-11-15 record (that box/tree had the old pinned WMMA BF16 path;
r568's exact-order BF16 dense is ~15 % slower prefill).  The F32 wire still pays only ~4 % vs the lossy arm —
that is the performance gap to recover or accept if the default flips.

## 3. Likely resolution (to execute in the fresh session)

1. **Flip the default wire to F32** in `src/models/qwen4exp.cpp` (`sp_wire`, currently block `0012` owns the
   `LLAMA_SEQPAR_GATHER_BF16` line — confirm with `grep -n` in `patches/` and keep block closure):
   `LLAMA_SEQPAR_GATHER_BF16` default **0** (exact F32 wire); `=1` remains the opt-in lossy BF16 wire for A/B
   and its `GGML_SEQPAR_GATHER_ROUND=1` control.  If any gather-path change is needed, the comm/L2 launcher lines
   live in `block 0016` (`ggml-cuda/allreduce-hip.cu`, `ggml-cuda.cu`, `ggml-backend-meta.cpp` in the current
   layer split) — amend the owning block(s), never add a block without maintainer approval.
2. **Verify exactness across the matrix**: 2 devices ub512/ub1024/ub2048/ub4096, 3 devices (`-sm tensor`; the
   2-rank copy-engine reduce-scatter declines at 3 ranks, gathers still run over N peers), `LLAMA_SEQPAR_RS=0`
   vs 3, `-sm relaxed-tensor`, `GGML_CUDA_ALLREDUCE=ce` and `auto`; qwen4exp models (Flash-Next GSQ-IQ3_XXS,
   GSQ-RCO-IQ3_S, IQ4_NL/STEW675-IQ4_NL, Qwen4-35B-A3B UD-Q4_K_XL/IQ4_XS/Q8_0), with `gate-prefill-logits.sh`
   bases recorded from the **pre-change** r568 tree.  `LLAMA_SEQPAR=0` must remain bit-identical to r568.
   If any point shows a residual F32-wire divergence, isolate the T-dependent op (ablate fused HC/DSV4, MMB
   exact paths, shared-expert/norm kernels) and make its arithmetic width-independent or gather before it.
3. **Performance / “do not give up performance”**: re-measure OFF / F32 / BF16 (interleaved, never parallel) at
   p8192 and p31500, ub4096, 2 and 3 devices, `auto` and `ce` chains, plus `llama-batched-bench -npl 1,4,8`
   and MTP if reachable.  F32 is already a clear win over OFF (+8 % on this box); the open question is whether
   the ~4 % BF16-wire gap can be recovered without restoring rounding — e.g. copy-engine chunking/overlap/
   vectorized F32 gather (`GGML_SEQPAR_CE_GATHER`, `GGML_SEQPAR_GATHER_CHUNK`), or a cheaper exact wire if one
   exists.  Report the cost honestly; do not trade exactness back for the 4 %.
4. **Re-cut the gate and records**: `scripts/gate-seqpar.sh` arm 3a/3b currently treats the BF16 wire as the
   shipped default; after the flip make the **default** arm compared against OFF (absolute limits — expected
   0.000000 / 99.990-100.000 %) and keep the BF16 wire as an explicit opt-in control (its own round-only
   `GGML_SEQPAR_GATHER_ROUND=1` check).  Update `MANIFESTS.md` gate 12, `ENVIRONMENT.md`/`DIAGNOSTIC.md` §21,
   `GREEDY-PURITY.md` §92 (+ new entry), `INVARIANTS.md` new r, `patches/README.md`, `TODO.md` #474,
   `WORKLOG.md`, `README.md`, campaign docs (`RESOLUTION-A5.md`, `A5-CHECKPOINT.md`, `HANDOVER.md`, README,
   `wip/CAMPAIGNS.md`), issue #558 summary, container verify, fork refresh and release (r569) after sign-off.
   Keep `LLAMA_SEQPAR` platform default and the floor of 17 untouched.
5. **Gates owed on the final tree**: `scripts/gate-seqpar.sh` (re-cut), `gate-prefill-logits.sh` on the A5
   points, canonical `gate-prefill-logits.sh`, whole-set `all` build, `validate-set.sh`, rung reconciliation
   (`--old v20-c4b6890f8-r568`), `check-block-closure.py`, `check-block-syntax.py`, `check-shlib-symbols.sh`,
   `check-gen-docs.sh`, `check-gpu-faults.sh`; if touching the comm/meta gather path also its gates
   (`gate-q8ce-single.sh` / module checks as applicable).  Do not commit/tag/push or refresh fork/container
   before maintainer sign-off.
