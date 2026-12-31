# archive/work/rdna3-residuals — residual cleanup after the rdna4-to-rdna3 campaign (CLOSED/ARCHIVED 2026-12-31)

**Status: CLOSED/ARCHIVED 2026-12-31 — cleanup/scoping campaign seeded 2026-12-30; `R1` candidate validated (`results/r1-kquant-cublas-gfx1151-shape.md`, not folded); `R2` CLOSED (`results/r2-moe-reach-residuals.md`, R2b candidate validated not folded); `R3b`/`R3d` CLOSED and `R3a`/`R3c` deferred; `R4a` CLOSED and `R4b` candidate validated; `R5`/`R7` CLOSED; `R6` CLOSED; `R8` record work DONE (`TODO` #507 awaiting maintainer confirmation).**  Nothing here is in
`patches/`, nothing is applied to any `llama.cpp` checkout, and no delivery block, renumbering, default flip or
`TODO.md` handle is taken.  Read [`ITEMS.md`](ITEMS.md) for the residual register and
[`HANDOVER.md`](HANDOVER.md) for a fresh-session start prompt.

## 0. What this is, and what it inherits

The `rdna4-to-rdna3` campaign ported/adapted RDNA4-only optimizations to RDNA3_0 (gfx1100, `fingon`) and RDNA3_5
(gfx1151, `halo`).  Its validated work ships in the delivery at r692/r696 and is being promoted into **r702** by
the next session (I2 QSA/indexer parity, I6 MoE plumbing, I7 RDNA3_5 verify-width row-block with kill switch
`GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`, plus the no-code I9 closure).  That campaign then moves whole to
`archive/work/rdna4-to-rdna3/` (it is at `wip/rdna4-to-rdna3/` until the promotion commit).

**This campaign is only the residuals** — reach gaps, unmeasured shapes, gate/instrument hygiene, hardware-bound
verification gaps and record close-outs left behind by the campaign.  Nothing here is a new mechanism for a
shipped feature, and nothing here is pre-approved.  If the r702 promotion session defers any validated patch from
`rdna4-to-rdna3`, register that deferral here as an open item instead of assuming it shipped.

Already shipped before r702 (do not re-open): r692 I1 QSA3 default for RDNA3_0 + I3 IQ/Q2_0 routed exact WMMA;
r696 I5 A+B sparse prefill/derived indexer + RDNA3_0 indexer4 default, I3 routed Q4_K/Q5_K/Q6_K, I4 NemoChonk
exact fusions, I8 Q4KW gfx11 prefill-only opt-in + gfx1151 `MMQ_FEW_MULTI`.  Shipped at r702 by the promotion
session: I2, I6, I7; I9 had no new code.

## 1. Boxes, models, state

| box | arch | memory | access |
|---|---|---|---|
| `fingon` (local) | gfx1100 (RX 7900 XTX, RDNA3_0) | 24 GiB VRAM, 64 GiB RAM, ROCm 10.2 | local |
| `halo` (ssh `halo`) | gfx1151 (Radeon 8060S, RDNA3_5) | 123 GiB unified, ROCm 10.2 | remote |

Model scope (same as the parent campaign):
* **Qwen4-35B-A3B GSQ-RCO-IQ3_S** — `qwen4exp`, 41 blocks, 256 experts, GQA 8, head 256, GDN hybrid, QSA, HC,
  PLE.  On `fingon` use the scratch shard symlinks in `~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/`.
* **NemoChonk Nano-95B-A7B Preview — MXFP4 / GSQ-RCO-IQ3_S** — 40 blocks, 512 experts (10 + 1 shared), indexer
  4x128 top-k 2048, GDN hybrid, HC.  On `fingon` run with `-ncmoe 40 --host-experts auto -lm dio`; on `halo`
  GPU-resident under `/llm/models/NemoChonk-Nano/95B-A7B-Preview/`.
* **Glimmer 1.5 30B Q4_K_XL** — `muse-glimmer`, 52 dense layers, GQA 16, head 128; fits both boxes
  (`/llm/models/Glimmer-1.5/30B/Q4_K_XL/`).
* **Qwen3.8 Flash-Next GSQ-IQ3_XXS** — `qwen4exp`, 48 blocks, GQA 12, head 256, 512 experts (10 used), BF16
  routers, GDN hybrid, QSA, HC, PLE.  `halo` is the normal GPU-resident shape; `fingon` runs with
  `-ngl 99 -ncmoe 48 -ot 'per_layer_token_embd.*=CPU' --load-mode dio --lazy-mode on -ctk/-ctv q8_0 -b/-ub 2048`
  (pinned mirror pool ~40.9 GiB, peak ~46 GiB RAM, no swap).

**Clean-tree rule:** after any scratch experiment restore both `~/llama.cpp` checkouts to the current published
release tree and rebuild `build-rocm`; run `scripts/check-shlib-symbols.sh` and `scripts/check-gpu-faults.sh`
on both.  The campaign branch is `rdna4-to-rdna3` until the r702 promotion archives it; afterwards work from
`main`/the new release.

## 2. Method and oracles (inherited, still mandatory)

* **Declare the oracle before measuring**: same-seed greedy text on/off on both boxes
  (`prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0 --single-turn --no-display-prompt`, no `-lv`), the
  existing census line proving the mechanism fired, prefill-logit KLD where logits can move (family switch +
  same-kernel control where the point is over absolute limits), `test-logits-width-probe` for launch/shape
  rules, `test-backend-ops` for kernels/fusions, MTP four-axis (`benchmarks/mtp-adaptive-methodology.md`) and
  `llama-batched-bench -npl 1,4,8` for decode-side changes.
* **Pins**: `HIP_VISIBLE_DEVICES=0` on `fingon`; `ROCBLAS_USE_HIPBLASLT=0` on every fresh-process A/B;
  `MOE_EXPERT_HEATMAP=load` on every MoE arm.  Never run benchmarks in parallel.  For timing A/Bs use
  interleaved rounds; use long generations on decode timing arms.
* **Default-on policy**: a faster, fidelity-clean mechanism defaults ON with an env kill switch that only turns
  it off.  Every new env needs maintainer approval; every default-on numeric mechanism needs its
  `scripts/numeric-defaults.tsv` row.  No new delivery block, renumbering, default flip or `TODO.md` row without
  the maintainer's explicit approval.
* **Reach/refutation discipline**: a win or a refutation keeps its instrument, numbers and census.  Do not
  re-open a refuted item without new reach/arithmetic evidence (see §5).  Report findings before any commit.
* **Delivery hygiene**: every new experimental patch is backed up under this campaign's `patches/` with a row +
  sha256 in its `README.md`; raw `.log` files stay untracked (summary timing/op-matrix/probe `.txt` records may be
  tracked); update this README / ITEMS / HANDOVER / `results/README.md` / `wip/CAMPAIGNS.md`; at close, archive to
  `archive/work/rdna3-residuals/` with `RESOLUTION.md` and leave no `wip/` stub.

## 3. Where the inherited evidence lives

* Parent campaign records (after r702 promotion): `archive/work/rdna4-to-rdna3/` — start with `README.md`
  (findings §S1-§S14, backlog), `ITEMS.md` (I0-I9 decisions), `results/` (especially `r696-promotion.md`,
  `r696-i2-qsa-indexer-rdna3.md`, `r696-i6-moe-plumbing-rdna3.md`, `r697-i9-flashnext-rdna3.md`,
  `r701-i7-tuning-parity-rdna3.md`, `r701-i7-e9c-env-rpb-*.txt`) and `patches/README.md` (which patches are
  refuted instruments, not candidates).
* Delivery contracts: `AGENTS.md`, `INVARIANTS.md` (append new facts), `GREEDY-PURITY.md` (purity rulebook),
  `MANIFESTS.md` (gates), `ENVIRONMENT.md` / `DIAGNOSTIC.md` (same section numbers), `patches/README.md`.

## 4. Non-goals

* Do not re-port the already-shipped I1/I3/I4/I5/I8 work or re-do the I2/I6/I7 promotion.
* Do not resurrect a refuted candidate without a new measured reach or arithmetic argument.
* Do not create a delivery block, flip a default, or file/close a `TODO` row without maintainer approval.
* Non-AMD backends remain out of scope (shared code consistency only).

## 5. Closed refutations and instruments — do not re-open by accident

These were measured and closed in `rdna4-to-rdna3`; keep the evidence, do not spend a session re-deriving them:
* I5 C Q8_0 sparse-tile decode — instrument only; decode-width KLD gate FAIL `0.001494 / 97.997 %` vs control
  `0.001703 / 98.095 %`, marginal +0.6 % at 32K.
* I7 `mul_mat_vec_f_vb` gfx11 arch relaxation — flat/unreachable (the eligible Flash-Next HC-up shapes are served
  by the fused BF16 HC up kernel).
* I7 `mmvf` F16 band — no F16 MUL_MAT weights in any campaign pack.
* I7 RDNA3_5 single-token `two_rows`, `hc_pipe` RDNA3_5, `exact_nw` RDNA3_0 retune — flat/negative.
* I7 small-M Q8_0 J=128→64, few-row narrow-tile fallback, blanket RDNA3 k-quant hipBLASLt route — refuted as
  blanket ports (the gfx1151 Glimmer shape win is the only residual, `R1`).
* I7 `gdn-conv-store` reach probe — unreachable on r700 (`GDN_CONV_DIRECT T=2` only).
* I7 `--act-type bf16` sequential GDN fallback — works, opt-in only; no gfx11 hi/lo kernel (`R5` tracks it).
* I9 `c.bf16_dense` RDNA4 default on RDNA3 — refuted (-16.5 % pp2048 halo, -6.3 % fingon, -13.5 % with
  hipBLASLt on).
* I9 `mul_mat_vec_f_vb`, I8 Q4KW Path A repacked decode — refuted/superseded by Path B (layout-preserving
  prefill); historical only.
* I4 GDN direct-store, MMB MXFP4 up-act dead mode bits — closed/not justified without a new measured reach.
