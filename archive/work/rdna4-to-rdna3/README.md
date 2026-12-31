# wip/rdna4-to-rdna3 — porting RDNA4-only optimizations to RDNA3 / RDNA3.5

**ARCHIVED 2026-12-30 (r702) — campaign complete.**  The remaining validated work (I2, I6, I7; I9 had no new
code) was folded by last-touch into existing blocks `0000`/`0003`/`0007`/`0012`/`0014`/`0016` and shipped in
release `v20-96585a55b-r702`; I1/I3/I4/I5/I8 had shipped in r692/r696.  This directory is the closed record —
nothing here is applied by the delivery.  Residual cleanup is `wip/rdna3-residuals/` (`R1`-`R8`, archived
separately at its close).  **Close-out reconciliation (R8, 2026-12-30):** the stale "owed" notes in this record
are annotated inline below — the gfx1100 Flash-Next arm owed by I1/I6/I3 was completed in I9 (session 9,
`results/r697-i9-flashnext-rdna3.md`, anchor `7a8734a9f1a6`, load shape `-ncmoe 48 -ot per_layer_token_embd.*=CPU
--load-mode dio --lazy-mode on`, peak 46 GiB/0 swap); the 2-device gfx1100 d64K arm remains hardware-bound on
`fingon` (one served dGPU; `wip/rdna3-residuals/` `R7a`); I8's old "RDNA4 repacked-decode re-measure" is closed
by the r700 Path A retirement (PR #690 declined) with Path B the shipped design (`R3d`); all 41 campaign patch
artifacts have a row and matching sha256 in [`patches/README.md`](patches/README.md) and no refuted instrument is
in the delivery.

**Current state (2026-12-30, session 10 + I7 wrap-up, rebased onto r701):** the campaign branch is rebased onto
**r701** (`v20-96585a55b-r701`, base `96585a55b`, tree `7ed5b6cbe27d723fe8076ea728c25735cc11c617`, derived tip
`4331694f2`; r701 `origin/main` at `865654e1`, campaign branch replayed onto it — the former r700 session-9 anchor
`dcbe0a9a` is now `9a084159`).  **I7 tuning parity is COMPLETE experimentally** (session 10 + wrap-up, §S14, record
[`results/r701-i7-tuning-parity-rdna3.md`](results/r701-i7-tuning-parity-rdna3.md)): one validated RDNA3_5 win
(verify-width row-block rule, patched with the maintainer-approved kill switch `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` —
default ON, `=0` off — and validated default/`=0`; folded-ready, NOT folded); every other I7 sub-item measured and
closed/refuted with numbers and instruments.  I6 / I2 / I9 are COMPLETE experimentally (§S11-§S13) and awaiting
the later promotion step; the r692/r696 shipments below are the published baseline (latest published release is
`r701`).  I7 validation evidence was taken on the r700 tree; the active campaign patches (`I2`, `I6`, `I7`, `I9`)
still pass `git apply --check` on r701.  Both `~/llama.cpp` checkouts are synced to r701 source
(`4331694f2`, tree `7ed5b6cbe27d723fe8076ea728c25735cc11c617`); r700 anchors: Qwen4 fingon `01bd36d716b0` / halo
`705847fd24a5`, NemoChonk `03538c6bf922`, Glimmer `ffae1bf513fd`, Flash-Next `7a8734a9f1a6`.

**Status: OPEN — I5 A+B + indexer4 default, I3 residual routed k-quants, I4 NemoChonk fusions, I8 Q4KW gfx11
opt-in and gfx1151 MMQ_FEW_MULTI are SHIPPED in release `v20-96585a55b-r696`** (on top of the r692 I1 QSA3 /
I3 IQ+Q2_0 shipment).  The r696 release was cut from the campaign branch rebased onto r695 `origin/main`:

* **I5 A+B + indexer flip** — direct head-256 sparse prefill on RDNA3/3.5 + derived-mask dense-parts prefill
  indexer on gfx11 (`GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` default flipped ON for RDNA3_0, `=0` kill switch) →
  blocks `0012`/`0014`/`0016`; family-switch KLD rows `r696-i5-nemochonk-sparse-indexer-rdna3` /
  `r696-i5-indexer4-gfx1100`.  **I5 C** (Q8_0 sparse-tile decode) is **an instrument only, NOT promoted**
  (decode-width KLD gate failed; backup kept in `patches/`).
* **I3 residual** — exact gfx11 routed-expert INT8-WMMA `Q4_K`/`Q5_K`/`Q6_K` (`WTYPE 9..11`) → block `0016`
  (no new env; exact row `r696-routed-kquant-gfx11`).
* **I4** — validated NemoChonk exact-fusion ports on RDNA3/RDNA3.5 → blocks `0007`/`0011`/`0012`/`0014`/`0016`/`0019`
  (all existing kill switches kept; exact row `r696-nemochonk-i4-rdna3`).
* **I8** — Q4KW gfx11 prefill-only port (opt-in default OFF on gfx11, documented in `HIGH-SPEED.md`; RDNA4
  Q4KW stays default ON) + gfx1151 `MMQ_FEW_MULTI` one-line admit + gate 85 expectation → blocks
  `0007`/`0012`/`0016`; rows `r696-q4kw-gfx11` (opt-in) / `r696-mmq-few-multi-gfx1151` (exact); ruuts MIT
  credit/notice extended; multiple-of-16 weighted `MUL_MAT q4_K` fixtures present from r695.

Release `v20-96585a55b-r696`: base `96585a55b`, tree `481d50543e0e91e83045d4ad649e5815958977f1`, derived tip
`a44257902`, 20 official + `0300` = 21 default blocks, 0 optional; no block added, renumbered or retired and no
`TODO` handle taken.  Full evidence: [`results/r696-promotion.md`](results/r696-promotion.md),
`WORKLOG.md` 261229.036, `patches/README.md` 261229.036, `INVARIANTS.md` r696, `GREEDY-PURITY.md` §148.
**The campaign remains open** for the later promotion step (the maintainer's plan: promote all patches after I7
completes; I7 is now complete), plus the recorded I4/I8/I3 residuals — see [`ITEMS.md`](ITEMS.md) and
[`HANDOVER.md`](HANDOVER.md).  **I6 MoE plumbing** (session 7, §S11), **I2 Qwen4/Flash-Next QSA/indexer parity**
(session 8, §S12) and **I9 Flash-Next specifics** (session 9, §S13) are COMPLETE experimentally, not folded;
**I7 tuning parity is COMPLETE experimentally** (session 10 + wrap-up, §S14) — one validated win, env kill switch
approved and wired (`GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`, default ON / `=0` off), folded-ready but NOT folded; the
rest refuted/closed.
Historical/refuted artifacts and the I5 C / `mul_mat_vec_f_vb` instruments stay backed up in
[`patches/`](patches/README.md).

## Already shipped in `v20-96585a55b-r692`

```
I1 — `GGML_CUDA_QSA3` packed-block QSA prefill default ON for RDNA3_0 (block `0012`); `GGML_CUDA_QSA3=0` kill
     switch; numeric row `r692-qsa3-rdna3` (`exception`).
I3 IQ/Q2_0 family — exact gfx11 routed-expert INT8-WMMA for IQ3_S/IQ3_XXS/Q2_0/IQ2_S/IQ2_XS/IQ2_XXS plus the
     required pool-LIFO hoist (block `0016`, last-touch); per-type kill switches `GGML_CUDA_MMB_ROUTED_*`;
     rows `r692-routed-iq-gfx11` / `r692-routed-q20-rdna35` (`exact`).  Validated gfx1100 + gfx1151.
```
Release `v20-96585a55b-r692`: base `96585a55b`, tree `527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip
`e0e7ee1df`.  Details in the archived records / `WORKLOG.md` 261229.019-.022 and
`results/r692-routed-exact-iq-gfx11.md`.

## Why this exists

The recent RDNA4 work (r646, r655, r656, r667, r672, r679/r680, r682, r684, r690) delivered a large set of
optimizations for the model families this campaign covers, and many are gated on `GGML_CUDA_CC_IS_RDNA4` /
`__gfx12__` or tuned only for gfx1201 rather than on a measured hardware requirement.  This campaign inventories
those gates and **ports or adapts** them for **RDNA3** — both **RDNA3_0 (gfx1100)** and **RDNA3_5 (gfx1151)** —
starting with the models the maintainer named:

* **NemoChonk Nano-95B-A7B Preview** — `MXFP4`, `GSQ-RCO-IQ3_S` (and other quants);
* **Qwen4 35B-A3B** — `GSQ-RCO-IQ3_S` and other local quants;
* **Glimmer 1.5 30B** — `/llm/models/Glimmer-1.5/30B/Q4_K_XL/` (dense Q4_K, `muse-glimmer`);
* **Qwen3.8 Flash-Next** — `/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/` (`qwen4exp`, GQA-12, 512 experts).

**Scope includes adapting, not only flipping gates.**  A mechanism that is RDNA4-only because of a gfx12 WMMA
fragment layout, a tile/J table, a hard-coded lane geometry or an architecture-tuned threshold needs a gfx11
implementation or a retune; an RDNA3_5 gap (many gates accept `RDNA3_0 || RDNA4` and silently exclude gfx1151)
is in scope too.  Per the delivery's default-on policy (AGENTS.md): **if a mechanism is faster and does not
hurt fidelity, it is default ON with an env switch that only disables it**; a measured loss/refutation stays
recorded with its instrument.

## Boxes, models, build

| box | arch | memory | build |
|---|---|---|---|
| `fingon` (local) | gfx1100 (RX 7900 XTX, RDNA3_0) | 24 GiB VRAM, 64 GiB RAM, ROCm 10.2 | r701 tip `4331694f2` |
| `halo` | gfx1151 (Radeon 8060S, RDNA3_5) | 123 GiB unified, ROCm 10.2 | r701 tip `4331694f2` |

* **Qwen4-35B-A3B GSQ-RCO-IQ3_S**: `qwen4exp`, 41 blocks, 256 experts, 16 q / 2 KV (GQA 8), head 256, GDN
  hybrid, QSA, HC, PLE.  Shard 1 is 16.6 GiB; the second shard is the shared Q8_0 ngram/PLE file (`--ple` is
  an alias of `--shard`; on `fingon` it is symlinked as `Qwen4-35B-A3B-ngram-Q8_0.gguf`).  `llama-bench` has
  no `--ple`, so measurements use a scratch directory with both shard names:
  `~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/`.
* **NemoChonk Nano-95B-A7B Preview — MXFP4**: 40 blocks, 16 q / 1 KV (head 256), 512 experts (10 used + 1
  shared), indexer 4x128 top-k 2048, GDN hybrid, HC.  53.4 GB single file; on `fingon` runs with
  `-ngl 99 -ncmoe 40 --host-experts auto -lm dio` (`MOE_EXPERT_HEATMAP=load`).
* **NemoChonk Nano-95B-A7B Preview — GSQ-RCO-IQ3_S**: same graph, 40 GB; routed experts IQ3_S / IQ3_XXS /
  IQ2_S / IQ2_XXS / Q4_K; dense Q8_0/IQ*/Q4_K/BF16.
* **Glimmer 1.5 30B — Q4_K_XL**: `muse-glimmer`, 52 dense layers, 32 q / 2 KV (GQA 16), head 128, 27.85 B
  params, all weights Q4_K (418 tensors), F32 norms; 14.60 GiB model, fits `fingon` entirely.
* **Qwen3.8 Flash-Next — GSQ-IQ3_XXS**: `qwen4exp`, 48 blocks, 24 q / 2 KV (GQA 12), head 256, 512 experts
  (10 used), **BF16 routers**, GDN hybrid, QSA, HC, PLE; 70.62 GiB with `per_layer_token_embd.*=CPU` (runme
  shape).  Fits `halo` (123 GiB unified); on `fingon` (64 GiB RAM) it needs a host-pool streaming shape or a
  larger box.

## Seed baseline measurements (exploratory, not release-grade)

All `fingon` gfx1100 measurements: one job at a time, `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`,
`-ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`.  Raw logs in [`results/`](results/) (see
[`results/README.md`](results/README.md)).

| model | box | test | t/s |
|---|---|---|---:|
| Qwen4 GSQ-RCO-IQ3_S | fingon | pp512 | 2558.8 / 2572.6 |
| | | pp4096 | 3447.8 / 3458.6 (later run) |
| | | pp16384 | 3383.9 / 3372.1 |
| | | pp32768 | 3319.6 / 3334.1 |
| | | pp65536 | 3222.7 / 3230.0 |
| | | tg128 | 143.6 |
| NemoChonk MXFP4 | fingon | pp512 | 495.0 |
| | | tg64 | 36.65 |
| NemoChonk GSQ-RCO-IQ3_S | fingon | pp512 | 820.5 |
| | | tg64 | 52.20 |
| Glimmer 1.5 30B Q4_K_XL | fingon | pp512 / pp4096 | 1143.8 / 1148.5 (`-r 2`) |
| | | tg128 | 48.52 (`-r 2`) |
| Flash-Next GSQ-IQ3_XXS | halo | pp4096 (QSA3 on) | 791.1 / 794.6 (`-ot per_layer_token_embd.*=CPU -b/-ub 2048`) |

Single-box seed numbers to anchor port work, not a benchmark record: `-r 1` points carry ~±1 % spread and the
first run of a session reads low while the card clocks up.

## Seed findings

### S1 — `GGML_CUDA_QSA3` default ON for RDNA3 (validated on gfx1100; patch ready)

`fattn-qsa3.cu:801` gated the packed-block QSA prefill path OFF on RDNA3_0 unless `GGML_CUDA_QSA3=1`; the comment
recorded an early 2x RX 7900 XTX / d64K loss.  Re-measured on `fingon` (1x 7900 XTX, r690 tree) the opt-in arm
wins at every tested depth **and at 64K**, with identical greedy text and a passing same-kernel-controlled
family-switch KLD point:

| Qwen4 GSQ-RCO-IQ3_S (fingon, q8_0 KV, ub512) | default | `GGML_CUDA_QSA3=1` | delta |
|---|---:|---:|---:|
| pp512 | 2559.8 | 2560.0 | flat |
| pp4096 | 3447.8 / 3458.6 | 3682.5 / 3679.6 | **+6.6 %** |
| pp16384 | 3383.9 / 3372.1 | 3706.9 / 3719.0 | **+9.9 %** |
| pp32768 | 3319.6 / 3334.1 | 3623.8 / 3624.6 | **+8.9 %** |
| pp65536 | 3222.7 / 3230.0 | 3482.5 / 3484.2 | **+8.0 %** |
| tg128 | 143.6 | 144.1 | flat |
| greedy text (`prompts/prose-rdna-boosts.txt`, `-n 16 --seed 42 --temp 0`, no `-lv`) | `90 chars sha=705847fd24a5` | `97 chars sha=01bd36d716b0` | moved near-tie (see correction below) |

Further investigations (all 2026-12-29, r690 build `62296b893`):

* **Prefill-logit family-switch gate PASS** on gfx1100: `gate-prefill-logits.sh --family-switch --model
  <Qwen4 GSQ-RCO-IQ3_S> --kv q8_0 --ctx 8192 --chunks 10 --pin ROCBLAS_USE_HIPBLASLT=0 --ab
  "GGML_CUDA_QSA3=0" --candidate-env "GGML_CUDA_QSA3=1" --allow-control-pass`: candidate **0.013602 mean KLD /
  94.786 % same-top-p** vs same-kernel control **0.015607 / 94.449 %** (base PPL 5.8650, control PPL 5.8730);
  candidate no worse than the control on both metrics (§46 calibration; over the absolute limits, so the
  `--allow-control-pass` calibration is what passes it).  Re-run on the r691 tree `dc92f5d8` (build `a8e423a6d`)
  with identical numbers: `results/r691-qsa-qsa3-kld-pass.log`.
* **Correction — the greedy-text identity claim did not reproduce.**  On the r691 tree (gfx1100, q8_0 KV,
  `prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0`, no `-lv`, fresh process) default QSA3-on reads
  **97 chars `sha=01bd36d716b0`** (identical to explicit `GGML_CUDA_QSA3=1`), while `GGML_CUDA_QSA3=0` reads
  **90 chars `sha=705847fd24a5`**; repeated fresh processes are identical.  The earlier `text-qsa3.log` reading
  `705847fd24a5` was therefore not an enabled-QSA3 arm (probably an env/command slip).  A family switch over the
  absolute limits can move a greedy near-tie; the KLD gate is the fidelity oracle.  Logs:
  `results/r691-text-*.log`; the folded source comment no longer claims text identity.
* **Why the flip occurs / can it be repaired?**  It is a genuine near-tie, not a mapping bug.  Chat-completion
  logprobs (temperature 0, seed 42, q8_0 KV, `-b 2048 -ub 512`) show the divergence at token 13 after
  `llama.cpp`: VEC `' RD'` -0.6670 vs `' patch'` -0.8079 (gap 0.141 nats), QSA3 `' patch'` -0.4857 vs `' RD'`
  -1.0134; at token 15 VEC `'.'` -0.8862 vs `' for'` -0.8878 (gap 0.0016 nats).  VEC itself at `-ub 1024`
  flips the text to another 89-char hash (`952b74ae6b7b`).  **Repair tested and refuted:** a hi/lo F16
  probability split for the QSA3 PV WMMA (second WMMA on `p - f16(p)`) reduced op-level NMSE to the VEC floor
  (f16 4.31e-8 -> 3.84e-9 vs VEC 3.82e-9; q8_0 7.96e-8 -> 4.15e-8 vs VEC 4.20e-8), proving F16 probability
  rounding was QSA3's extra op error — but model greedy text (`97 chars 01bd36d716b0`) and wikitext KLD
  (`0.013728 / 94.984 %` vs `0.013602 / 94.786 %`) barely moved.  The remaining difference is the WMMA score
  reduction and sorted/16-key block online-softmax order, of the same order as VEC's own ubatch reordering;
  bit-identity with VEC would mean abandoning the WMMA path and its +6.6..+9.9 % prefill win.  Logs:
  `results/r691-qsa-flip-logprobs.txt`; refuted patch backed up as
  `patches/2026-12-29-qsa3-hi-lo-prob-experiment.diff`.
* **Op matrix** `test-backend-ops -o FLASH_ATTN_QSA` default on gfx1100 (r691 tree): **53/53 tests passed**
  (packed F16/BF16/Q8_0 and mixed pair cases included); `results/r691-qsa-opmatrix-gfx1100.txt`.
* **Multi-sequence purity** `gate-qsa-multiseq-purity.sh` on Qwen4 GSQ (gfx1100, q8_0, shapes 4x4 / 2x512 /
  4x256 plus shared): **12 checks PASS, 0 HARD failures**; `results/r691-qsa-multiseq-purity.log`.
* **GQA-12 coverage check on gfx1151** (`halo`, where QSA3 is already default ON): Qwen3.8 Flash-Next
  GSQ-IQ3_XXS pp4096 is **791.1 / 794.6 t/s** with QSA3 on vs **682.7 / 699.9 t/s** with `GGML_CUDA_QSA3=0`
  (**+14..16 %**).  Log: `results/flashnext-gsq-halo-qsa3.md`.
* **Residual / open questions:** the old 2x RX 7900 XTX d64K arm cannot be re-measured on `fingon` (one served
  dGPU; the iGPU is gfx1036 and not built into this library), and a gfx1100 arm of Flash-Next itself is still
  owed (70.62 GiB > 64 GiB host RAM).  The folded candidate's numeric register row used `class=exception`
  naming the maintainer's 2026-12-29 default-on decision (the point is over absolute limits, §46 control
  `0.015607 / 94.449 %`); the general QSA3 fidelity/numeric policy is to be revisited later.
  **Close-out (R8, 2026-12-30):** the gfx1100 Flash-Next arm was completed in I9 (session 9, r697, anchor
  `7a8734a9f1a6`; host-expert load shape `-ncmoe 48 -ot per_layer_token_embd.*=CPU --load-mode dio --lazy-mode
  on`, peak 46 GiB/0 swap) and the 70.62 GiB > 64 GiB bound was refuted; only the 2-device gfx1100 d64K arm
  remains, hardware-bound (`wip/rdna3-residuals/` R7a).

**Folded into block `0012`, SHIPPED in `v20-96585a55b-r692`:** the source diff
[`patches/2026-12-29-qsa3-rdna3-default.diff`](patches/2026-12-29-qsa3-rdna3-default.diff) was corrected and
folded with `scripts/fold-into-blocks.py` onto the r691 release tree
(`1359f80812c4031c73dd35a1143ca085b7c787fe`, tip `e1581863d`) at existing block `0012`, preserving r691's
seqpar blocks `0016`/`0019`; the I3 fold was then layered on block `0016`, yielding the r692 release tree
`527906a1f3115d23c46d4bb12416fec5a020eabd` (derived tip `e0e7ee1df`).  Records: `patches/README.md`
261229.019/.021, `DIAGNOSTIC.md` §8, `ENVIRONMENT.md` §8, `scripts/numeric-defaults.tsv` `r692-qsa3-rdna3`,
`INVARIANTS.md` r692, `WORKLOG.md` 261229.019/.021.

### S2 — one-line Q8_0-key WMMA4 lightning-indexer port on gfx11 is flat on Qwen4 (not promoted)

`lightning-indexer.cu:1231` restricted the Q8_0 key branch (`k_q8`) to RDNA4.  The gfx11 WMMA4 kernel
`qsa_indexer_wmma16_keyreg<K>` already has a `block_q8_0` path, so a one-line pilot
(`patches/2026-12-29-q8-indexer-wmma4.diff`) was built and measured:

| Qwen4 GSQ-RCO-IQ3_S (`LLAMA_QSA_SCORE_WMMA=1 GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=1`) | pp4096 | pp16384 | pp32768 |
|---|---:|---:|---:|
| unpatched (`k_q8` RDNA4 only) | 3404.5 | 3386.0 | 3348.1 |
| patched (`k_q8` RDNA3 \|\| RDNA4) | 3403.8 | 3369.8 | 3341.7 |

Flat within noise; not a Qwen4 candidate.  The Q8_0 key path may still matter for **NemoChonk**'s dense-parts
indexer and **Flash-Next** (q8_0 indexer keys, 512 experts, GQA-12); those are separate measurements.

### S3 — Glimmer 1.5 30B Q4_K_XL (dense Q4_K) baseline and RDNA4-only surface

Glimmer is a dense `muse-glimmer` model whose entire weight set is Q4_K (418 tensors).  `fingon` baseline:
pp512 1143.8, pp4096 1148.5, tg128 48.52 t/s (q8_0 KV, `-b 2048 -ub 512`, `-r 2`).
RDNA4-only items relevant here:

* **Q4KW** (`archive/work/q4kw-rdna4-general/`, snapshot backed up here as
  `patches/2026-12-29-q4kw-prefill-optin.patch`): gfx12 WMMA-only dense Q4_K repack + INT32 decode + FP16-WMMA
  prefill, default OFF opt-in; on gfx1201 it gave Glimmer pp512 **1438-1453 -> 1753 t/s (+21 %)**, pp2048
  +20.8 %, plain tg128 -3.2 %.  Porting/adapting it to gfx11 WMMA is item `I8`.
* **r690 `mmq-few` Q4_K `2xint2` loader**: the promoted branch is the `MMQ_FEW_WMMA_NE == 2` (RDNA4/gfx12
  half-warp) layout — gfx11's mirrored fragment layout has both half-warps holding the same data, so the 2x
  load reduction does not port directly; the generic gfx11 loader remains.  `GGML_CUDA_MMQ_FEW_MULTI` is
  RDNA3_0 + RDNA4 (not RDNA3_5) — a gfx1151 adaptation candidate.
* Already RDNA3-optimized for Glimmer: `fattn-prefill-rdna3` head-128 GQA-16 prefill/decode/short-read path
  (r638/r687, default ON on gfx1100), dense exact Q4_K INT8-WMMA (`MMB_KQUANT_I8`, RDNA3 only since r669),
  and the `MMQ_FEW` few-row WMMA path.

### S4 — Qwen3.8 Flash-Next GSQ-IQ3_XXS (`qwen4exp`, GQA-12, 512 experts)

The GQA-12 / 512-expert qwen4exp pack is the natural second target for both the QSA3 flip (above, measured on
`halo`) and the MoE/indexer ports:

* routed experts: gate/up `IQ2_XS` x10, `IQ2_XXS` x9, `IQ3_S` x13, `IQ2_S` x10, `IQ3_XXS` x6; down
  `IQ4_NL` x18, `Q2_0` x30.  RDNA4's exact `mkqi` routed kernels cover `IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL /
  Q2_0`; RDNA3's routed exact MMB covers only `IQ4_NL` — so most of Flash-Next's routed experts take stock
  MMQ on RDNA3 (`I3`).
* 512 experts / 10 used matches `mm_ids_helper_512_10` (`mmid.cu:489`) which is `RDNA3_5 || RDNA4` only (so
  **gfx1100 lacks it**); the router+shared-expert down co-launch (`try-fuse.cu:6578`) is RDNA4-only and
  requires 512 experts; the BF16 router makes `topk-moe`'s 512-expert verify fold RDNA4-only today (the
  RDNA3_0 verify exception accepts only F32 routers and <= 256 experts) — all `I6`.
* BF16 router / BF16 HC weights / `Q2_0` routed + shared-expert down and the PLE tensors add new type/shape
  coverage checks to the export/port items (`I3`, `I4`, `I6`, `I9`).
* QSA indexer keys are q8_0 at `--cache-type-k q8_0`; the Q8_0-key WMMA4 indexer branch is RDNA4-only
  (`lightning-indexer.cu:1231`) and the `qsa_dense_decode_until` RDNA3_0 policy is "dense always" (`I2`).

### S5 — I3 pilot: exact routed-expert IQ/Q2_0 INT8-WMMA kernels on gfx11 (validated, experimental patch)

The gfx11 routed exact INT8-WMMA harness (`mmb.cu` `mmb_routed_exact_gemm_kernel` / `mmb_routed_exact_glu_kernel`,
today `IQ4_NL`/`IQ4_XS`/`MXFP4`) gains `IQ3_S` (WTYPE 3), `IQ3_XXS` (4), `Q2_0` (5), `IQ2_S` (6), `IQ2_XS` (7)
and `IQ2_XXS` (8), each with a default-ON kill switch (`GGML_CUDA_MMB_ROUTED_{IQ3S,IQ3XXS,Q20,IQ2S,IQ2XS,IQ2XXS}=0`
restores stock MMQ).  The IQ2_S/IQ2_XS loaders reproduce stock MMQ's re-quantised `{8,25,43}->{16,50,86}` /
rounded-min-half LUT and its shared `d*smax/16` per-32 scale; IQ3_XXS/IQ2_XXS cache their grids in LDS.  The
diff also carries a **pool LIFO fix** in `ggml_cuda_mul_mat_id_mmb_glu`: `mmb_q80_i8_activation` is hoisted before
the plain pool temporaries (it may push a long-lived activation cache block; Flash-Next's routed GLU was the
first reader of its gate/up input and hit the VMM pool's OUT OF ORDER assert on gfx1151).

Coverage: Qwen4 GSQ (all routed IQ3_S/IQ3_XXS/IQ2_* except one IQ1_M + one Q4_K layer), NemoChonk GSQ (all
routed tensors), Flash-Next (all 48 gate/up + all 48 down: Q2_0 x30 + IQ4_NL x18).  **Still stock MMQ: routed
Q4_K/Q5_K/Q6_K** (Qwen4 UD-Q4_K_S/M/XL) — needs a routed DS4/k-quant kernel.

Oracles: `test-backend-ops -o MUL_MAT_ID` with `GGML_CUDA_MMB_MIN_T=1` on gfx1100 and gfx1151 — iq3_s 27/27,
iq3_xxs 14/14, q2_0 79/79, iq2_s 14/14, iq2_xs 19/19, iq2_xxs 88/88 (new kernels fire in the census; older
types still 22/42/134); greedy text identical on/off for Qwen4 GSQ (`01bd36d716b0`), Flash-Next
(`7a8734a9f1a6`) and NemoChonk GSQ (`03538c6bf922`); prefill-logit KLD vs all-six-off: Qwen4 gfx1100
`-0.000010 / 100.000 %` (base PPL 5.8642), Flash-Next gfx1151 `-0.000000 / 100.000 %` (base PPL 3.5218);
`llama-batched-bench` Qwen4 S_PP +1.6..+3.9 % with S_TG unchanged; `check-shlib-symbols.sh` clean; no GPU faults.

Performance (`-ctk/-ctv q8_0`, `ROCBLAS_USE_HIPBLASLT=0`, interleaved `-r 1` rounds):

| model (box) | test | stock MMQ | routed exact IQ | delta |
|---|---|---:|---:|---:|
| Qwen4 GSQ (fingon gfx1100, ub512) | pp512 | 2812 / 2908 | 2948 / 3003 | +3.3..+4.8 % |
| | pp4096 | 3619 / 3666 | 3717 / 3823 | +2.7..+4.3 % |
| | pp16384 | 3687 / 3695 | 3816 / 3826 | +3.5 % |
| | pp32768 | 3616 / 3622 | 3747 / 3737 | +3.2..+3.6 % |
| | tg128 | 146.28 | 146.22 | flat (prefill-only) |
| Flash-Next GSQ (halo gfx1151, ub2048) | pp4096 | 795.33 / 789.88 | 918.12 / 918.79 | **+15.4..+16.3 %** |
| NemoChonk GSQ (fingon, host experts) | pp512 | 808 / 823 | 805 / 795 | flat/host-I/O bound, not a kernel verdict |

Patch source diff kept as a campaign backup:
[`patches/2026-12-29-routed-exact-iq-gfx11.diff`](patches/2026-12-29-routed-exact-iq-gfx11.diff)
(sha256 `9ce8322f60afe8036133b3c9dd61bc318680c5a4bc6d9f5157e20f578230adcd`, `mmb.cu` only, applies to r690 and
the r692-I1 candidate tree).  Full record: [`results/r692-routed-exact-iq-gfx11.md`](results/r692-routed-exact-iq-gfx11.md).
**Folded into block `0016` and SHIPPED in `v20-96585a55b-r692`** (last-touch fold via
`scripts/fold-into-blocks.py`; the release patch `patches/0016-*.patch` is the source of truth).  Promotion
records: `DIAGNOSTIC.md` §10.12, `ENVIRONMENT.md` §10.11, `scripts/numeric-defaults.tsv` rows
`r692-routed-iq-gfx11` / `r692-routed-q20-rdna35`, `patches/README.md` 261229.021, `INVARIANTS.md` r692,
`WORKLOG.md` 261229.021.  Remaining I3 work: routed `Q4_K`/`Q5_K`/`Q6_K` (Qwen4 UD-Q4_K_S/M/XL), `IQ1_M`.

### S6 — NemoChonk I0 baseline/census + I4 exact-fusion ports on gfx1100 (`fingon`, experimental)

Fresh r692 baselines on `fingon` (q8_0 KV, ub512, `-ncmoe 40 --host-experts auto -lm dio`, pins):
MXFP4 **pp512 552.40 / tg64 36.91 t/s**, GSQ-RCO-IQ3_S **pp512 801.44 / tg64 52.68 t/s**; both greedy text
`86 chars sha=03538c6bf922` (Qwen4 cross-family `01bd36d716b0`).  Default census: MXFP4 routed exact (504/504),
GSQ IQ exact (225/216/54/9), dense MMB active, sparse/filtered indexer active, `router plain topk` (512
experts), and the RDNA4-gated I4 folds decline/silent (`conv_front decline: device/stream`).  Both NemoChonk
packs are also staged on `halo` under `/llm/models/NemoChonk-Nano/95B-A7B-Preview/`, so the gfx1151 arm was
validated too (below).

Four I4 groups were ported as arch-gate relaxations (`RDNA4` → `RDNA3 || RDNA4`, existing kill switches kept,
no arithmetic change on RDNA4) and validated on gfx1100 (full record
[`results/r692-nemochonk-i4-fusions-fingon.md`](results/r692-nemochonk-i4-fusions-fingon.md); patches in
[`patches/`](patches/README.md)):

| group / patch | census | text on/off (MXFP4 / GSQ / Qwen4) | prefill KLD vs off | timing (host-expert, 2 rounds) |
|---|---|---|---|---|
| GDN front (`...nc-gdn-front-rdna3.diff`) | `gdn_front_fold nt=512/224`, `gdn_front_b128 nt=2`, `nc_gdn_front ... 1/2 tokens` | `03538c6bf922` / `03538c6bf922` / `01bd36d716b0`; MTP draft on/off identical | `-0.000000 / 100.000 %` | MXFP4 pp +3.5..4.3 %, tg +2.8..3.9 %; GSQ flat/noisy |
| GDN tail (`...nc-gdn-tail-rdna3.diff`) | `nc_gdn_tail ... 1/2 tokens`, `STEP6_TAIL_PREFILL calls=320 bf16_writes=320` | same three identical | `-0.000000 / 100.000 %` | tg **+3.2..5.3 %**, prefill flat |
| GDN conv+front (`...nc-gdn-conv-front-rdna3.diff`) | `conv_front_fused C=16896 T=512 nh=24 r=3 nv=64 ...` | same three identical | `-0.000000 / 100.000 %` | prefill flat/noisy (host-read bound, not measurable) |
| HC read/write + RMS-norm + tiny-K (`...nc-hc-norm-tinyk-rdna3.diff`) | `hc_read_norm_q8_1 rows 2 x 3072`, `STEP6_PREFILL_NORM read_norm=1010 bf16_writes=1010`, `tiny_k 1085` (2595 folds-off) | same three identical (folds on/off) | `-0.000000 / 100.000 %` vs pre-patch base (base PPL 5.3940) | tg **+3.4..8.1 %**, prefill flat/noisy |

**RDNA3.5 (`halo`, gfx1151) validation:** the same combined patch builds on gfx1151 and works on both packs
(record [`results/r692-nemochonk-i4-fusions-halo.md`](results/r692-nemochonk-i4-fusions-halo.md)): greedy text
`86 chars sha=03538c6bf922` identical on/off and to the clean r692 baseline for MXFP4 and GSQ; all four group
censuses fire (GDN front/tail/conv+front, `hc_read_norm_q8_1`, `STEP6_PREFILL_NORM read_norm=1010`,
`tiny_k 1385`); GSQ prefill KLD `0.000000 / 100.000 %` vs all-folds-off (base PPL 5.3991) PASS, GPU journal
clean; GPU-resident `llama-bench` combined on vs off: **MXFP4 pp512 +3.5..+4.4 %, tg64 +3.1 %; GSQ pp512
+6.6..+7.6 %, tg64 +6.4..+6.8 %**.  The `write_read_norm=0` reach residual is the same on both arches.

Findings/residuals from that session: (a) **tiny-K vs rocBLAS**: `GGML_CUDA_TINY_K_MM=2` reads 1279/2261 calls
differing by 1–4 ulp from rocBLAS on gfx1100, but the pre-patch gfx1100 baseline for those shapes is
`mm_small_k` (not rocBLAS), and the candidate vs pre-patch baseline KLD is `-0.000000 / 100.000 %`;
`GGML_CUDA_TINY_K_MM=0` also disables `mm_small_k` so it is not a pure tiny-K kill switch (its base reads
0.001945 / 98.235 % vs the ported arm, PASS); (b) **HC write+read fold reach**: `write_read_norm=0` on the
host-expert graph (decode/prefill read-norm folds fire; write+read/write did not match — likely split
boundaries, root-cause owed -> resolved in session 2: MXFP4 BF16 `hc_*_mix` vs F32 on GSQ/Q8_K_XL, see
`results/r692-nemochonk-i4-session2-fingon.md`); (c) **GDN direct store** probe did not reach NemoChonk (`GDN_CONV_DIRECT` served
T=2) and was reverted; (d) FFN-act step-6 xsplit/up-act require the RDNA4 grouped MXFP4 `nmx` path, while the
MMB `ffn_act_f32` path is already active on RDNA3; router+shexp co-launch, mmvq decode folds, MMB MXFP4 tail
tiling, norm narrow, gfx1151 merge gate/beta gap, I5/I6/I7 all remain open (see `ITEMS.md`).  Nothing was folded
or committed; all five diffs are backed up in `patches/` with sha256s.  Prefill timing on the host-expert
stream is I/O-bound in every group.

### S6b — NemoChonk I4 session 2: remaining groups ported/assessed on gfx1100 AND gfx1151

Same campaign, second session (2026-12-29, r692 tree, experimental; full records
[`results/r692-nemochonk-i4-session2-fingon.md`](results/r692-nemochonk-i4-session2-fingon.md) and
[`...-halo.md`](results/r692-nemochonk-i4-session2-halo.md); per-group diffs in
[`patches/README.md`](patches/README.md), session-2 combined `...nc-i4-session2-rdna3.diff` on top of the
session-1 combined, full r692 diff `...nc-i4-all-fusions-rdna3.diff`):

* **HC `write_read_norm=0` root cause (no code):** MXFP4's `hc_*_mix` weights are **BF16**; `tiny_k_ok`
  requires F32 src0, so the fold declines on MXFP4 (720 attempts).  On GSQ and UD-Q8_K_XL (F32 `hc_*_mix`) the
  write / write+read folds fire on RDNA3 (`hc_write_read_norm_q8_1`, `76 fused writes, 76 with the read`).
  This is a pack-type reach gap, identical on RDNA4, not graph order/splits.
* **Norm narrow (`GGML_CUDA_RMS_NORM_NARROW`, no new env):** compiled + admitted for RDNA3 with
  `NEMOCHONK_STEP6_RMS_NORM narrow=... small_wide=...` in the existing STEP6 census.  Qwen4 GSQ `narrow=30`
  default; halo NemoChonk GSQ `narrow=96` default / 128 tail-off; fingon NemoChonk default masked by the GDN
  tail fold.  Text identical (Qwen4 `01bd36d716b0`, NemoChonk `03538c6bf922`), KLD `-0.000009/100 %`
  (fingon Qwen4) and `0.000000/100 %` (halo GSQ); halo pp512 flat (+0.4/−0.2 %).
* **gfx1151 GDN gate/beta + row folds (`...nc-gfx1151-gdn-gb-rows.diff`):** archived GDN gates admit
  `RDNA3`; q8gb row block templated to 2 warps on RDNA3_5 with the ssm row inactive-warp guard.  Halo
  NemoChonk MTP row folds 32/32; Qwen4 Q8_0+dflash2 `gdn_front_gb` 30 folded / 30 gather batches copied;
  text identical across all switches (`711e2772efd3` on Qwen4, `03538c6bf922` NemoChonk).
* **mmvq decode folds (`...nc-mmvq-folds-rdna3.diff`):** GDN epi direct, row-concat cat/verify/cat2
  (RDNA3_5; RDNA3_0 Q6_K nwarps mismatch), GLU→Q8_1 mmid, verify-band arch admit RDNA3; row concat config is
  table-aware.  MXFP4 `gdn_epi: decode q8_0` and GSQ `row_concat_cat` fire on both boxes; text identical
  (NemoChonk/Qwen4/MTP); halo tg1024 **+1.1 % MXFP4** / +0.15..0.23 % GSQ.  cat2 mixed and mmid mark were
  not reached on NemoChonk (recorded reach gap).
* **q/k/v direct store + qkvz reorder (`...nc-qkv-direct-qkvz-rdna3.diff`):** dense types verified — MXFP4
  Q8_0, GSQ IQ3/IQ3_XXS/Q8_0 (inert), Q8_K_XL BF16 (qkv direct reachable), Qwen4 Q4_K_M Q8_0/Q5_K (Q6_K
  reorder inert).  On RDNA3 direct store requires BF16 dense exact MMB active (`GGML_CUDA_MMB_BF16_DENSE=1`,
  T>=512 floor); halo Q8_K_XL census fires at T=512, text identical, KLD `-0.000010/100 %`, pp512
  **+1.6..2.1 %**.  qkvz reorder admits RDNA3 but is unreached on the tested packs.
* **Router + top-k-moe fold / shexp co-launch (`...nc-router-shexp-rdna3.diff`):** added selection-bias
  (`exp_probs_b`) support to the router+topk fold and co-launch kernel, 512 experts/T=1..4 F32 router on
  RDNA3_0+RDNA3_5.  NemoChonk 512 F32 T=1/2/4 now `folded` on both boxes (was `plain topk`), text identical,
  halo tg1024 **+0.26 % MXFP4 / +0.35..0.58 % GSQ**.  Co-launch still unreached on NemoChonk: shared down is
  not adjacent to the router node (graph-order reach gap; arch/bias no longer blockers).
* **FFN-act Q8_1 decode + cross-split xsplit (`...nc-ffn-act-xsplit-rdna3.diff`):** decode-side MMVQ Q8_1
  admits RDNA3 (stands down for MMB-served consumers), fires both packs/boxes, text identical, halo tg1024
  **+0.62 % MXFP4 / +0.96..1.04 % GSQ**.  xsplit admits RDNA3: fingon host-expert MXFP4 prefill 28/28
  producers/consumers, 630 MiB, KLD `-0.000000/100 %` PASS; halo GPU-resident exposes no split pair (0
  producers).  Up-act epilogue remains dead (`(mode & 9) == 9`, mode is 0/1 in r692).
* **MMB MXFP4 tail tiling/compact/up-act (assessed, not ported):** row buckets at T=512 are ~465–497 experts
  `<32` rows, 14–31 in 32–63, only 0–11 in 64–95 and 0–7 in 96–127 per layer; `compact_x` (bit 32) and
  `nmx_act` (`(mode & 9) == 9`) are unreachable even on RDNA4; fixed exact_gfx11 BN=128/32 already covers the
  tails; host-expert prefill is I/O-bound.  Recorded as reach/priority.
* **Timing:** halo GPU-resident `tg1024` (2 rounds) — item4 +1.1 % MXFP4/+0.15..0.23 % GSQ, item6 +0.26 % /
  +0.35..0.58 %, item7 +0.62 % / +0.96..1.04 %; fingon host-expert combined new-groups on/off (`-p 512
  -n 1024 -r 1`, 2 rounds) — tg1024 **MXFP4 +1.7..2.6 %**, **GSQ +1.6..2.5 %**, prefill I/O-bound/noisy
  (MXFP4 +1.3..5.7 %, GSQ -3.0..-1.3 %); Q8_K_XL qkv direct pp512 +1.6..2.1 %; norm narrow halo pp512 flat.
* Validation: `check-shlib-symbols.sh` 16/16 on both boxes, GPU kernel journals clean, Qwen4/NemoChonk text
  anchors identical across all switches.  Nothing folded/committed/pushed.

### S7 — I8: Q4KW gfx11 prefill-only port (Glimmer dense Q4_K) + gfx1151 `MMQ_FEW_MULTI` (experimental, not folded)

Session 3 (2026-12-29, r692 tree `e0e7ee1df`, experimental; full record
[`results/r692-q4kw-gfx11-port.md`](results/r692-q4kw-gfx11-port.md); patches
`../patches/2026-12-29-q4kw-gfx11-prefill-only.diff` and
`../patches/2026-12-29-mmq-few-multi-gfx1151.diff`, sha256s in `patches/README.md`):

* **Q4KW gfx11 prefill-only port** — the first gfx11 port kept the RDNA4 in-place repack + INT32-WMMA decode
  (`../patches/2026-12-29-q4kw-gfx11-port.diff`, kept as instrument); it gave prefill +14.6..16.3 %
  (gfx1100) / +7.0..7.8 % (gfx1151) but **tg128 -13.0 % (gfx1100) / -3.3 % (gfx1151)** because the repacked
  layout forces the Q4KW decode path and its 16x16x16 WMMA wastes 15/16 of the token columns at T=1.  Decode
  tuning on that base (skip invalid-token Y loads, contiguous gfx11 Q8 fragments, `token=2e+hi`, compile-time
  NCOLS=1..8, NWARPS=8, warp quant, multi-entry q8 cache, shared-tile dot kernel) plateaued at 44.96 t/s
  (-7.3 %; skipping quant launches 46.48, -4.1 %; shared-tile dot 41.75).  **Final design: no repack on
  gfx11** — `prepare_graph` only records eligible dense Q4_K weights (`Q4KW: gfx11 prefill-only: 417 Q4_K
  weight tensor(s) eligible (no repack) dev=0`), `T <= 32` goes to the untouched stock exact decode kernels
  (bit-identical logits), and the FP16-WMMA prefill + fused SwiGLU read the original `block_q4_K` layout via
  accessors (`<8,1,1,3>/<8,1,1,4>/<8,1,1,8>` regular, `<4,1,3>/<4,1,4>/<4,2,4>` SwiGLU).  `q4kw_rdna3_
  prefill_weight` guards only the prefill-competing fusions (gate+up GLU pair calls Q4KW GLU; MMQ pair and
  dense SwiGLU-mmq decline); decode/verify fusions are untouched.  RDNA4 repacked arm unchanged (not
  re-measured; no RDNA4 box this session).
  * Text identical off/on on both boxes: Glimmer `65 chars sha=ffae1bf513fd`; Qwen4 GSQ default (Q4KW off)
    `01bd36d716b0` (opt-in Q4KW=1 with 12 eligible dense Q4_K weights flips the near-tie to
    `705847fd24a5`).
  * Prefill family-switch KLD (kv q8_0, ctx 2048, chunks 3, ub 2048): fingon **0.000396 / 99.022 %** (base
    PPL 7.8167), halo **0.000391 / 98.794 %** (base PPL 7.8227) — PASS absolute limits.
  * Decode-width family-switch KLD (`--ub 1`, ctx 512, chunks 4) is now **exact**: fingon **0.000001 /
    100.000 %**, halo **-0.000001 / 100.000 %** (controls 0.000485/98.725 % and 0.000496/99.314 %); ub32
    `0.000000/100.000 %`; ub48 `0.000444/99.020 %`, ub64 `0.000415/99.314 %` — all PASS.
  * Qwen4 GSQ cross-family point (12 dense Q4_K weights): candidate `0.020691 / 94.412 %` vs same-kernel
    control `0.024325 / 93.824 %` (base PPL 5.5220) — PASS under §46 control calibration, over absolute
    limits; family switch stays opt-in default OFF.
  * Timing (2 interleaved rounds, `-r 1`, `-p 512,2048,4096 -n 128`, q8_0 KV ub512): fingon gfx1100 pp512
    **+14.7..+15.0 %**, pp2048 +15.3..15.6 %, pp4096 +15.5 %, **tg128 parity (-0.1..-0.2 %)**; halo gfx1151
    pp512 **+16.4..+16.5 %**, pp2048 +15.3 %, pp4096 +15.4..15.5 %, **tg128 parity**.
  * The op-matrix gap recorded for the first port still stands (`test-backend-ops MUL_MAT q4_K` weighted
    cases have m not multiple of 16, so the path is not exercised).  Credit/licensing (`third_party/ruuts/`,
    `CONTRIBUTORS.md`) is owed before promotion.  Q4KW stays **default OFF**, documented in `HIGH-SPEED.md`
    as an opt-in lossy prefill option (maintainer instruction 2026-12-29).
    **Close-out (R8, 2026-12-30):** both closures happened at r696 — `third_party/ruuts/` + `CONTRIBUTORS.md`
    credit and the multiple-of-16 weighted `MUL_MAT q4_K` fixtures (present from r695, 3/3 both boxes) are in
    `v20-96585a55b-r696` (see `ITEMS.md` I8); the old RDNA4 repacked-decode re-measure is closed by the r700
    Path A retirement / Path B design (`wip/rdna3-residuals/` R3d).
* **gfx1151 `MMQ_FEW_MULTI`** — one-line `RDNA3_0 || RDNA4` → `RDNA3 || RDNA4` admit in
  `ggml_cuda_mul_mat_q_few_multi_supported`: halo W16 census now logs
  `rdna-few-waves: mmq_few_multi type=q4_K n=2 ncols=16` (and `ncols=12`), text identical
  (`ffae1bf513fd`), `test-backend-ops` 229/229, pp16 flat/noise (192-194 off vs 191 on).  `scripts/
  gate-rdna-verify-step.sh` (gate 85) was updated to expect `mmq_few_multi` on gfx1151 as well; the gate
  change is staged with this campaign patch and becomes effective when the one-line admit is folded.
* Validation: `check-shlib-symbols.sh` 16/16 both boxes, GPU journals clean, both boxes restored to clean
  r692 and rebuilt.  Nothing folded/committed/pushed; no block/env/TODO created.

### S8 — I3 residual: routed-expert Q4_K / Q5_K / Q6_K exact INT8-WMMA on gfx11 (experimental, not folded)

Session 4 (2026-12-29, r692 tree `e0e7ee1df`, experimental; record
[`results/r692-routed-kquant-gfx11.md`](results/r692-routed-kquant-gfx11.md); patch
[`../patches/2026-12-29-routed-kquant-gfx11.diff`](patches/2026-12-29-routed-kquant-gfx11.diff), sha256
`44974976…`):

* **Port:** the gfx11 routed-exact INT8-WMMA harness (`mmb_routed_exact_gemm_kernel` /
  `mmb_routed_exact_glu_kernel`) gains `Q4_K` (WTYPE 9), `Q5_K` (10) and `Q6_K` (11), matching the existing
  gfx11 dense `mmb_kquant_exact_gemm_kernel` arithmetic — DS4 `half2(d, sum)` activation for Q4_K/Q5_K
  (weight half2 `d*sc, -dmin*m`, bias correction), D4 float `d` activation with per-16 int8 scales for Q6_K —
  with the routed descriptors/bounds, expert arena slots and big `BM=128/BN=128` + small `BM=64/BN=32` tiles.
  Activation comes from `mmb_kquant_i8_activation<true/false>` (hoisted before plain pool temporaries, same
  pool-LIFO rule as the IQ/Q2_0 routed patch); `mmb_supported_mmid`/`routed_weight_ok`/`supported_glu` admit the
  three types with `K % 256 == 0` and 16-byte/2-byte alignment checks; shared scale arrays are
  `WTYPE >= 9`-sized/zeroed so IQ/MXFP4 instantiations keep their previous footprint.  Census extended:
  `MMB_ROUTED_EXACT_CENSUS ... q4k=(...) q5k=(...) q6k=(...)`.  No new env: existing `GGML_CUDA_MMB_ROUTED=0`
  and `GGML_CUDA_MMB_TYPES=<csv>` are the kill switches (the timing off-arm excluded q4_k/q5_k/q6_k from the
  type mask).
* **Coverage:** Qwen4 UD-Q4_K_S (gate/up Q4_K x32, down Q5_K x41, IQ4_XS x8), UD-Q4_K_M (Q4_K/Q5_K gate/up,
  Q5_K/Q6_K down, IQ4_XS x8), UD-Q4_K_XL (Q4_K/Q5_K gate/up, Q5_K/Q6_K down).  Q4_K_S and Q4_K_M measured;
  Q4_K_XL shares the same kernel types (not separately timed).
* **Oracles (both boxes):** `MUL_MAT_ID` with `GGML_CUDA_MMB_MIN_T=1` q4_K **181/181**, q5_K **24/24**, q6_K
  **24/24**; `MUL_MAT_FUSION -p type=q4_K` **170/170** (routed q4k GLU fires); a temporary routed Q6_K/Q5_K
  fusion case also passed (22/22, 21/21) and was reverted from the test source.  Greedy text identical on/off
  (Qwen4 Q4_K_S fingon `106 chars sha=03b1af935ca0`, Q4_K_M fingon `94 chars sha=6eb2f35ba14d` / halo
  `96 chars sha=711e2772efd3`); shared anchors unchanged (Qwen4 GSQ `01bd36d716b0`/`705847fd24a5`, Flash-Next
  `7a8734a9f1a6`).  Prefill KLD exact vs `ROUTED=0`: Q4_K_S fingon `-0.000010/100.000 %`, Q4_K_M fingon
  `-0.000000/99.993 %`, Q4_K_M halo `0.000000/99.995 %` (all PASS, GPU faults clean).  Censuses: Q4_K_S fingon
  `q4k=(glu 62/62) q5k=(gemm 78/78)`; Q4_K_M both boxes `q4k=(glu 48/48) q5k=(gemm 64/64,glu 14/14)
  q6k=(gemm 14/14) iq4xs=(glu 16/16)`.
* **Timing (3 interleaved rounds, `-r 1`, warmup discarded):** fingon Q4_K_S pp512/2048/4096 **+0.8..+2.4 %**,
  tg128 flat; halo Q4_K_M pp512 **+0.9..+2.8 %**, pp2048 **+0.5..+0.6 %**, pp4096 **neutral/−1 %** (stock
  routed-compact MMQ is already strong there); `llama-batched-bench` Q4_K_S S_PP **+0.5..+3.5 %**, S_TG
  unchanged.  `check-shlib-symbols.sh` 16/16 both boxes; both boxes restored to clean r692 and rebuilt.

### S9 — I5: NemoChonk sparse prefill + derived-mask indexer on gfx11 (session 5, experimental, not folded)

Session 5 (2026-12-29, r692 tree `e0e7ee1df`, experimental; full record
[`results/r692-i5-sparse-and-indexer-rdna3.md`](results/r692-i5-sparse-and-indexer-rdna3.md); patches
`../patches/2026-12-29-i5-*.diff`, sha256s in `patches/README.md`).  Three pieces, two recommended:

* **A — direct sparse prefill (recommended):** the graph's `direct_sparse` gate and `fattn.cu`'s head-256
  sparse MMA (`ncols1=8/ncols2=8`) admission/chooser preference accept RDNA3/3.5 (`gfx>=0x1100`) as well
  as RDNA4; the head-256 GQA-16 sparse MMA kernel already existed and compiles on gfx11.  On NemoChonk GSQ
  the 8K census fires (`sparse FA census: n_kv=8448 n_tokens=8188 ... ncols1=8 ncols2=8 ... mask=0.0 MiB
  derived=1`), 8K/prose greedy text is identical on/off and the campaign anchors are unchanged on both
  boxes.  Prefill-logit family switch vs `LLAMA_NEMOCHONK_SPARSE_ATTN=0` PASS both boxes: fingon
  **0.001271/98.364 %** vs control 0.001412/98.413 %; halo **0.001345/98.266 %** vs control
  0.001377/98.242 %; combined halo **0.001282/98.486 %** vs 0.001377/98.242 %.  Perf (2 interleaved rounds,
  `-r 1`): halo GPU-resident GSQ pp8192/16384/32768 **+9.3..11.1 / +24.3..25.6 / +53.8..54.1 %**, MXFP4
  **+9.7..10.9 / +27.9..29.1 / +58.0..59.0 %**; fingon host-expert GSQ **+2.9..3.0 / +12.2..12.7 /
  +32.6..32.9 %**; combined halo 1 round 935.07/863.96/805.69 vs 842.20/682.75/509.55 (+11.0 / +26.5 /
  +58.1 %).  Decode unchanged.
* **B — derived-mask + dense-parts prefill indexer (recommended; RDNA3_5 default via existing indexer4
  enablement, RDNA3_0 behind existing `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=1`):** the gfx11 WMMA4 keyreg
  kernel gained the derived kq visibility branch, `supports_indexer4` admits derived + Q8_0 keys on RDNA3,
  and `nemochonk.cpp` `dense_parts`/`q8_dense` admit RDNA3.  Census `NemoChonk indexer prefill: derived=1
  tokens=8192 ... parts=16` fires (fingon env-on, halo default), text/anchors identical (Qwen4/Flash-Next
  shared anchors unchanged), family-switch KLD PASS (fingon env-on **0.000583/98.828 %** vs control
  0.001385/98.364 %; halo default **0.001320/98.559 %** vs control 0.001374/98.242 %).  Perf: halo GSQ pp
  **+1.0..1.2 / +1.0..1.3 / +2.2..2.8 %**, fingon env-on **+0.3..0.6 / +0.5..1.2 / +1.8..2.0 %**.
* **C — Q8_0 sparse-tile decode (instrument only, NOT recommended):** decode-width sparse census fires and
  halo `tg256@d32768` is **+0.56..0.77 %** (8K flat +0.14 %), but 8K `-n 64` text moved and the halo
  decode-width family-switch KLD gate **FAILED** (candidate 0.001494/97.997 % vs control
  0.001703/98.095 %, absolute 98.0 % floor missed by 0.003).

Recommended fold candidate: `../patches/2026-12-29-i5-direct-sparse-and-derived-indexer-rdna3.diff`
(A+B, sha256 `84dfdde8…`, applies cleanly to r692); no new env/option/block/TODO.  `LIGHTNING_INDEXER`
op matrix 373/373 (fingon) + 374/374 (halo), `FLASH_ATTN_EXT` 8129/8129 both boxes,
`check-shlib-symbols.sh` 16/16 both, GPU journals clean; both boxes restored to clean r692 and rebuilt.
**Folded into blocks `0012`/`0014`/`0016` (A+B) with the RDNA3_0 indexer4 default flip and SHIPPED in
`v20-96585a55b-r696`** (see §S10 / `results/r696-promotion.md`); I5 C was not folded (instrument only).

### S10 — r696 promotion: I5 A+B + indexer flip, I3 residual, I4, I8 (2026-12-29)

The campaign branch was rebased onto `origin/main` r695 (`c8d95bd6`) and the four validated items were folded
into existing blocks with `scripts/fold-into-blocks.py` (no block added/renumbered/retired; no new env; no
`TODO` change): I5 A+B + `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` default ON for RDNA3_0 (`GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=0`
kill switch) → `0012`/`0014`/`0016`; I3 routed `Q4_K`/`Q5_K`/`Q6_K` → `0016`; I4 NemoChonk exact fusions →
`0007`/`0011`/`0012`/`0014`/`0016`/`0019`; I8 Q4KW gfx11 prefill-only (opt-in default OFF on gfx11, RDNA4
unchanged default ON) → `0007`/`0012`/`0016`, plus gfx1151 `MMQ_FEW_MULTI` + gate 85 → `0016`.  Release
`v20-96585a55b-r696`: base `96585a55b`, tree `481d50543e0e91e83045d4ad649e5815958977f1`, derived tip
`a44257902`.  Re-validation on the final tree: both `fingon`/`halo` whole-set builds rc 0, `check-shlib-symbols.sh`
16/16 both, GPU journals clean; anchors Qwen4 `01bd36d716b0` / NemoChonk `03538c6bf922` / Glimmer `ffae1bf513fd`
/ Flash-Next `7a8734a9f1a6`; I5 gfx1100 `0.001378/98.266 %` vs control `0.001412/98.413 %`, gfx1151
`0.001282/98.486 %` vs `0.001377/98.242 %`; Qwen4 indexer flip `-0.000007/100.000 %` (greedy text unchanged);
I3 exact Q4_K_S `-0.000010/100.000 %` gfx1100, Q4_K_M `-0.000000/99.993 %` gfx1100 / `0.000000/99.995 %` gfx1151;
I4 exact `-0.000000/100.000 %` gfx1100 / `0.000000/100.000 %` gfx1151 vs all-off; I8 Q4KW prefill
`0.000389/99.153 %` gfx1100 / `0.000400/98.892 %` gfx1151, ub1 exact; `LIGHTNING_INDEXER` 374/374,
`FLASH_ATTN_EXT` 8129/8129, `MUL_MAT_ID` q4_K/q5_K/q6_K 181/24/24 both boxes, `MUL_MAT_FUSION q4_K` 170/170,
gate 85 PASS halo.  I5 C stays an instrument only.  Records: `results/r696-promotion.md`, `WORKLOG.md`
261229.036, `patches/README.md` 261229.036, `INVARIANTS.md` r696, `GREEDY-PURITY.md` §148, `scripts/numeric-defaults.tsv`
rows `r696-*`; campaign backup snapshot `patches/2026-12-29-r696-promotion-source.diff`.

### S11 — I6 MoE plumbing on RDNA3_0/RDNA3_5 (session 7, 2026-12-30, experimental)

Record [`results/r696-i6-moe-plumbing-rdna3.md`](results/r696-i6-moe-plumbing-rdna3.md); patch
[`patches/2026-12-30-i6-moe-plumbing-rdna3.diff`](patches/2026-12-30-i6-moe-plumbing-rdna3.diff)
(sha256 `c1c87def…`), against r696; no new env/option/block/TODO.  Three arch-admission ports:

* **routed-compact MMQ** now admits RDNA3_0 (`mmq_routed_compact_arch_ok`); the IQ-type bands
  (`IQ3_XXS`/`IQ2_*`/`Q2_0`) are taken on RDNA3_0 as well (`mmq_rdna3_id_iq_bands`; RDNA3_5 keeps its plain
  path).  Bit-identical tile enumeration change; kill switch `GGML_CUDA_DISABLE_MMQ_ROUTED=1`.
* **`mm_ids_helper_512_10`** now admits RDNA3_0 (512/10 shape: NemoChonk, Flash-Next); kill switch
  `GGML_CUDA_DISABLE_MMID_512=1`.  Called by both the MMB routed path and MMQ `MUL_MAT_ID`.
* **BF16-router 512-expert topk-moe verify fold** now admits RDNA3_0 and RDNA3_5 (previously BF16 only on
  RDNA4; F32 <=512 already admitted by r696 I4); kill switch `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0`.

Oracles: `MUL_MAT_ID` op matrix 1805/1805 both boxes; greedy text anchors identical on/off (Qwen4
`01bd36d716b0`, NemoChonk MXFP4/GSQ `03538c6bf922`, Flash-Next plain+MTP `7a8734a9f1a6`); BF16 router
census `n_experts 512 T 1/2/3/4 bf16: folded` on halo vs `plain topk` under the kill switches; routed-compact
and `mmid_512_10` firing proven on gfx1100 with a temporary scratch census print (removed; logs kept).
Timing: Qwen4 GSQ ub256 (routed-MMQ path) pp512 +0.45 % / pp2048 +0.68 %; `mmid_512_10` helper-cost
isolation on halo GPU-resident +0.28..0.83 % pp (fingon host-expert is I/O-bound/noisy); Flash-Next halo
BF16-router tg128 +0.45 %.  Co-launch reach (graph order on NemoChonk) remains open; nothing folded.

### S12 — I2 Qwen4/Flash-Next QSA/indexer parity (session 8, 2026-12-30, experimental — I2 COMPLETE)

Record [`results/r696-i2-qsa-indexer-rdna3.md`](results/r696-i2-qsa-indexer-rdna3.md); patch
[`patches/2026-12-30-i2-qsa-indexer-rdna3.diff`](patches/2026-12-30-i2-qsa-indexer-rdna3.diff)
(sha256 `a4e94504…`), against r696; no new env/option/block/TODO.

* **gfx1100 dense-shortcut → always-QSA prefill (win):** `qwen4exp.cpp` RDNA3 `LLAMA_QSA_DENSE_SHORTCUT`
  default OFF (RDNA4 keeps shortcut ON); Qwen4 GSQ gfx1100 q8_0 ub512 pp512/2048/4096/8192
  **+2.20 / +4.50 / +2.10 / +1.60 %**; family-switch KLD PASS under control calibration (`0.013591/94.857 %`
  vs control `0.015227/94.554 %`); new Qwen4 GSQ anchor `101 chars sha=0c2176f046ff` (SHORTCUT=1
  `01bd36d716b0`).
* **gfx1100 decode crossover re-measured:** dense always wins (+15.2..17.4 % vs forced sparse at
  8K/16K/32K/64K); `1<<62` policy stands, no change.
* **Qwen4 64 MiB fused-indexer threshold → auto always fused:** `qwen4exp.cpp` threshold default 64 MiB → 0
  (since r696 the indexer4 WMMA is default ON on RDNA3_0); fused vs chain parity at pp512..16K and
  **+0.48 / +0.61 %** at pp32K/64K, bounded score reserve; family-switch KLD PASS under control calibration
  (`0.013430/94.894 %` vs control `0.015209/94.545 %`).
* **`indexer_relu_sum`:** fixed the matcher for the L2a chain (L2a now emits non-view `ggml_relu` before the
  reshape; allocator still reuses the mul_mat buffer) and verified it fires on gfx1100/gfx1151 with
  `LLAMA_QSA_SCORE_WMMA=0`; exact KLD `-0.000011/100.000 %`; RDNA3_0 A/B flat/slightly slower
  (pp512 -0.95 %, pp2048 -0.71 %, pp4096 flat) so the RDNA3_0 arch admission was reverted (RDNA3_5 keeps it);
  closed by the fused-indexer default.
* **RDNA3_5 q8 dense decode indexer:** `nemochonk.cpp` `q8_dense` decode/verify (`tokens <= 8`) now admits
  RDNA3/RDNA3.5 via `nemochonk_dev_rdna_wmma`; halo NemoChonk GSQ decode +0.1..0.7 %; decode-width
  family-switch KLD at ctx 2560 (past top-k) **0.000494/99.531 %** PASS absolute; halo GSQ greedy text
  near-tie moves `03538c6bf922` → `5c2362c3baa6` (documented), MXFP4/fingon anchors unchanged.
* **Closed without code:** Q8_0-key WMMA4 breadth (shipped r696 I5 B), RDNA4 `qsa_indexer_gfx12_*` parity
  (shipped r680), `LLAMA_QSA_PREFILL_POOL` (r462 bit-identical, flat on delivery shapes, stays opt-in).
* Validation: `LIGHTNING_INDEXER` op matrix 374/374 both boxes; shlib 16/16 + GPU faults clean both;
  builds rc 0; both boxes restored clean r696 and rebuilt.  Nothing folded.

### S13 — I9 Qwen3.8 Flash-Next specifics on RDNA3_0/RDNA3_5 (session 9, 2026-12-30, COMPLETE — no new code)

Record [`results/r697-i9-flashnext-rdna3.md`](results/r697-i9-flashnext-rdna3.md); no delivery patch, no new
env/option/block/TODO.  All oracles on clean r696 (tree `481d50543e0e…`); boxes restored clean and rebuilt.

* **gfx1100 arm reachable (I9.5):** Flash-Next loads/runs on `fingon` with `-ngl 99 -ncmoe 48 -ot
  'per_layer_token_embd.*=CPU' --load-mode dio --lazy-mode on -ctk q8_0 -ctv q8_0 -b/-ub 2048 -fa on -t 8`
  (`-lme auto` -> pinned mirror pool 40925.0 MiB 100 % coverage, O_DIRECT fills; arena 17425.1 MiB = 42.6 %
  residency; PLE 26.8 GiB served lazily, never resident; sampled peak 46 GiB RAM used / 0 swap; load ~33 s).
  Greedy anchor **`7a8734a9f1a6`** == halo (plain + MTP-3, draft acceptance 0.47059 both boxes); clean-r696
  baseline fingon pp512 337.1/339.5, pp2048 1030.1/1033.4, tg128 45.70/45.37 t/s (prose `-n 16`: 961.4 t/s
  prompt / 34.7 t/s gen); halo reference pp512 ~525, pp2048 ~881, tg128 ~32.6-33.4.  The seed note
  "70.62 GiB > 64 GiB host RAM" is refuted (the PLE table is never resident).
* **BF16 router/HC/PLE (I9.1):** the RDNA4-only `c.bf16_dense` default is **refuted on RDNA3** with the existing
  env switches (`GGML_CUDA_MMB_BF16_DENSE=1 GGML_CUDA_MMB_BF16_MIN_T=33`, 160 exact-MMB hits/run): halo pp2048
  880.6 -> 735.0 (**-16.5 %**), pp512 -0.9 %, tg128 flat; fingon pp2048 1031.7 -> 965.9 (-6.3 %), pp512 -3.4 %;
  also -13.5 % with hipBLASLt ON -> RDNA3 keeps stock rocBLAS/hipBLASLt/MMVF for BF16 dense (no port).
  BF16 router 512-expert topk-moe verify fold: clean r696 `T 1..4 -: plain topk` on both boxes; the session-7
  I6 patch folds it on `fingon` too (census `bf16: folded`; tg128 +0.3..0.7 %, pp flat; consistent with halo
  +0.45 %).  BF16 HC: `gate-hc-fusions.sh` on Flash-Next (BF16 hc class, lowrank 320) both boxes — all 10 arms
  identical `114 chars 4c3e25f4ca2b`; `[bf16-band320]` up-kernel census fires and stand-down silences; hc_gate_mix
  BF16 opt-in (`LLAMA_HC_GATEMIX=2`) fires 95 calls wtype=bf16=95, default mode=1 silent (policy);
  DSV4_HC_POST->RMS fusion 279 lines; GPU faults clean.  (Gate finding: its pipe-census arm fails on a BF16-hc
  class because that `hc up:` line has no `pipe=` field; its anchors are IQ4_NL-class-specific — `SOFT_EXPECT=""`.
  `gate-ple-conv.sh` passes both boxes (`C=10240 T=2 H=9 K=4`, text `a753000294c9`, both r441 switches inert);
  `gate-ple-advise-once.sh` halo PASS 13/13 (25231/84832 skipped, 2 resets, 1.42x off, decode cut holds); the
  host-gather arm is not reachable on fingon (26.8 GiB resident PLE + 40.9 GiB pinned experts > 57 GiB).
* **q8_0 indexer keys/path (I9.2):** indexer cache takes `-ctk q8_0`; `LIGHTNING_INDEXER` 374/374 (q8 subset
  30/30 both boxes), `INDEXER_FILL` 22/22, `INDEXER_TOPK` 14/14; greedy text identical across default / forced
  fused / forced chain `7a8734a9f1a6` both boxes; halo default-fused vs chain pp8192 +0.6 %, pp16384 +0.7 %,
  pp2048 flat; fingon host-stream noisy/flat.  No remaining RDNA3 gap (gfx1100 fused-indexer threshold is the
  recorded I2 candidate).
* **512-expert / 10-used MoE plumbing (I9.3):** routed exact MMB census identical both boxes (**576 launches**;
  iq4nl 54, q20 90, iq3s 39, iq3xxs 18, iq2s 30, iq2xs 30, iq2xxs 27); `MUL_MAT_ID` per Flash-Next routed type
  19/88/27/14/14/22/79; with the I6 scratch patch on `fingon`: `mmid_512_10` fires (+1.2..1.5 % pp2048),
  routed-compact MMQ fires for all 7 routed types J=16, BF16-router fold fires, and the main-model IQ4_NL
  shared-expert down **co-launches** (`1 co-launched, 0 declined`; clean r696 could not arm it because the BF16
  router was not admitted — the decline was the MTP draft's Q8_0 shexp down via gfx1100 `small_m=1`); shared
  expert tensors are mixed-type (down IQ4_NL 18 / Q2_0 30; gate/up IQ4_XS/IQ3_S/Q4_K/Q5_K/Q6_K).
* **PLE + Q2_0 dense (I9.4):** dense Q2_0 is the shared-expert down of 30 blocks; stock MMQ/MMVQ serve it
  (`MUL_MAT q2_0` 85/85 both, no RDNA4-only dense Q2_0 path); `MUL_MAT bf16` 451/451, HC ops 148/148,
  `FLASH_ATTN_QSA` 53/53 all both boxes.
* **QSA3 GQA-12 (I9.6):** `gate-qsa-multiseq-purity.sh` on halo Flash-Next **GATE PASS 21/21** (6 shapes +
  shared; derived==mask bit-identical; census `derived_vis=1 multiseq=1`; 2x512/4x256 reach qsa3); gfx1100 arm
  of the probe unreachable (no host-expert flags) — covered by Qwen4 gfx1100 12/12 + FLASH_ATTN_QSA 53/53.
* **`mul_mat_vec_f_vb` gfx11 port tested and REFUTED (instrument only):** one-line arch-gate relaxation
  (`patches/2026-12-30-i9-mmvf-vb-gfx11.diff`, sha256 `5ca672e6…`); text byte-identical both boxes; halo
  3 rounds pp512 +0.5 %, pp2048 +0.1 %, tg128 **-0.6 %** (33.43 -> 33.24), fingon tg128 flat; the only eligible
  Flash-Next shapes (the two HC up projections [320,10240]) are served by the fused BF16 HC up kernel by
  default (`hc up: up=bf16-band320`), so the relaxed gate is unreachable on the shipping graph.  Not promoted.

### S14 — I7 tuning parity on RDNA3_0 / RDNA3_5 (session 10 + wrap-up, 2026-12-30, r700 base; branch rebased onto r701, COMPLETE experimentally)

Record [`results/r701-i7-tuning-parity-rdna3.md`](results/r701-i7-tuning-parity-rdna3.md); patch backups in
[`patches/README.md`](patches/README.md); no delivery patch/block/env/TODO touched.  Rebased onto r700
(`dcbe0a9a`; after the r701 release the campaign branch was rebased onto r701 `865654e1` at `9a084159`, and the
active I2/I6/I7/I9 backups still pass `git apply --check` on r701), verified the I2/I6/I9 backups still apply, synced/built both boxes on r700, re-anchored text
(Qwen4 `01bd36d716b0` fingon / `705847fd24a5` halo, NemoChonk `03538c6bf922`, Glimmer `ffae1bf513fd`, Flash-Next
`7a8734a9f1a6`), shlib 16/16 + GPU faults clean both.

* **Validated win (RDNA3_5 verify-width row-block), env-wired and folded-ready (NOT folded):** apply the RDNA4
  multi-row row-block rule on `MMVQ_PARAMETERS_RDNA3_5` for `ncols_dst 5..8` except `Q8_0`
  (`mmvq-rdna-params.cuh` + the `rpb_w` guard in `mmvq.cu`).  **Wrap-up:** maintainer approved the kill-switch
  env name **`GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`** (default ON; `=0` restores the pre-E9c single-row launch for
  those shapes; env-name approval only, not promotion).  The patch reads the env on the host only
  (`calc_rows_per_block_weight_host` + explicit template `rows_per_block=1` in `launch_ksplit`, covering the
  verify-band guard and row-concat matcher; the pure `constexpr __host__ __device__` rule is unchanged for
  device code; RDNA4/RDNA3_0 untouched), sha256 now `8b8518ce…`.  Original E9c halo batched-bench
  `-npp 512 -ntg 128 -npl 1,4,8`: Glimmer `npl=8` TG **65.7 → 89.0 t/s (+35 %)**, total +20 %; NemoChonk GSQ
  `npl=8` **+4.2 %**; Qwen4 flat; NemoChonk MXFP4 flat; Flash-Next +0.8 %; `npl=4` flat everywhere.  **Default
  vs `=0` re-validation (halo, 2 interleaved rounds):** Glimmer npl=8 TG 89.35/89.01 vs 66.10/65.63 t/s (total
  256.66/254.22 vs 212.70/211.00), NemoChonk GSQ 167.47/166.31 vs 160.03/160.32 (+4.5/+3.7 %, total 492.35/
  489.60 vs 478.98/478.48), `npl=4` flat both; width probe Glimmer P4096 ub512 `width_purity=PASS` maxdiff 0 in
  BOTH arms (identical hashes); halo `MUL_MAT` 4132/4132; halo text anchors identical in both arms (Qwen4
  `705847fd24a5`, NemoChonk GSQ `03538c6bf922`, Glimmer `ffae1bf513fd`, Flash-Next `7a8734a9f1a6`); MTP four-axis
  Qwen4 halo `-n 2000` healthy (R/P/C/K acceptance 0.484/0.466/0.582/0.651, MTP > plain all axes); fingon
  Qwen4 GSQ `01bd36d716b0` default/`=0` (RDNA3_0 unchanged).  Patch
  `patches/2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff`; evidence `results/r701-i7-e9c-env-rpb-*.txt`.
* **Refuted / closed (numbers + instruments kept):** `mmvf` `mul_mat_vec_f_vb` pointer (session 9) and F16 band
  no reach (no F16 MUL_MAT weights in the four packs); `mmvq` `MUL_MAT_ID` band already tuned on r700, cat2
  Q6_K already RDNA3_5 (fires Flash-Next) / RDNA3_0 nwarps mismatch, RDNA3_5 single-token `two_rows` flat/negative;
  `mmq` small-M Q8_0 J=64 −1.1 % Qwen4, narrow-tile fallback mixed (Qwen4 −1.3 % vs Nemo MXFP4 +0.8 %),
  k-quant hipBLASLt route blanket RDNA3 port refuted (gfx1100 Glimmer −7 %, gfx1151 Qwen4 −1.5 %, Glimmer
  gfx1151 +14..16 % shape-scoped residual), `mmvq_extended_rows` no quantized reach; GDN bf16/hilo closed
  (opt-in only; `-at bf16` neutral/faster via sequential fallback); `hc_pipe` RDNA3_5 refuted, `exact_nw`
  RDNA3_0 narrow retune −1.5 % decode; `norm` narrow verified default-ON (`narrow=110/150`); `gdn-conv-store`
  unreachable on r700 (only `GDN_CONV_DIRECT T=2`, never `GDN_CONV_STORE`).
* **Carried findings:** `gate-hc-fusions.sh` BF16-hc pipe-census/anchors; `gate-ple-conv.sh` unserved-iGPU arm
  labelling on fingon; gfx1151 dense-Q4_K hipBLASLt shape-scoped route possible future work.  (E9c env approval is
  closed — the switch is wired and validated; E9c is folded-ready awaiting the fold decision.)

## Backlog (full register in [`ITEMS.md`](ITEMS.md))

| id | item | models | status |
|---|---|---|---|
| `I0` | baseline/census harness for the model packs on both RDNA3 boxes | all | seed baselines done for Qwen4, NemoChonk (2 packs), Glimmer; Flash-Next on halo only (gfx1100 arm owed -> completed in I9, r697) |
| `I1` | **QSA3 default ON for RDNA3_0** (`fattn-qsa3.cu:801`) | Qwen4 all quants, Flash-Next (GQA-12) | **SHIPPED in `v20-96585a55b-r692` (block `0012`)**; gates/op-matrix/multiseq PASS; residual: 2-device gfx1100 d64K owed (hardware-bound, R7a); gfx1100 Flash-Next arm completed in I9 |
| `I2` | Qwen4/Flash-Next QSA/indexer parity: decode crossover, fused-indexer policy, Q8_0-key WMMA4, `indexer_relu_sum` fusion, RDNA3_5 q8 dense decode indexer | Qwen4, Flash-Next | **COMPLETE experimentally (session 8, S12): gfx1100 dense-shortcut always-QSA (+2.2..4.5 %), auto fused-indexer threshold 0 (+0.5..0.6 % deep), decode crossover dense-always confirmed, relu_sum exact/flat (admission reverted), RDNA3_5 q8 dense decode indexer (+0.1..0.7 %, KLD PASS absolute)**; patch `patches/2026-12-30-i2-qsa-indexer-rdna3.diff`; not folded |
| `I3` | **exact routed-expert INT8-WMMA IQ / Q2_0 / k-quant kernels for gfx11** (`mmq-moe-kq-f16.cu`, `mmq-moe-kq.cu`) | all MoE packs (Flash-Next Q2_0/IQ*, Qwen4 GSQ/Q4_K_XL, NemoChonk GSQ) | **IQ/Q2_0 family SHIPPED in `v20-96585a55b-r692` (block `0016`, S5)**; **routed `Q4_K`/`Q5_K`/`Q6_K` ported experimentally in S8 (op matrix fusion + KLD exact both boxes; fingon +0.8..2.4 % prefill, halo pp512 +0.9..2.8 % / pp4096 neutral/−1 %; not folded); remaining: fold decision + gfx1151 big-tile tuning, `IQ1_M`, gfx1100 Flash-Next arm** |
| `I4` | NemoChonk/Qwen4/Flash-Next RDNA4-only exact fusions → RDNA3 (GDN front/tail/conv+front/store, FFN-act q8_1/xsplit/up-act, HC read/write norm, mmvq decode folds, router+shexp co-launch, MMB MXFP4 tail tiling) | both families + Flash-Next (BF16 HC) | **SHIPPED in `v20-96585a55b-r696` (blocks `0007`/`0011`/`0012`/`0014`/`0016`/`0019`, S10; exact KLD `-0.000000/100.000 %` gfx1100 and `0.000000/100.000 %` gfx1151 vs all switches off)**; residuals kept: HC write/write+read fold only on F32-mix packs (MXFP4 `hc_*_mix` is BF16), GDN direct-store refuted, shexp co-launch graph-order gap, cat2/mixed + mmid mark unreached, qkvz Q6_K unreached, MMB MXFP4 tail/compact/up-act not justified.  **NemoChonk: session 1 (GDN front/tail/conv+front, HC read-norm/tiny-K) + session 2 (S6b) ported/validated on gfx1100 AND gfx1151 — norm narrow, gfx1151 GDN gate/beta+rows, mmvq folds, qkv direct (Q8_K_XL + BF16 dense opt-in), router+topk bias fold, FFN-act Q8_1/xsplit; text identical, KLD `0.000000/100.000 %` each (qkv `-0.000010`, narrow `-0.000009`), gfx1151 tg1024 +0.15..1.1 % per group, qkv pp512 +1.6..2.1 %; not folded.  Records: `results/r692-nemochonk-i4-fusions-*.md` + `results/r692-nemochonk-i4-session2-*.md`.  Residuals/reach: HC write fold only on F32-mix packs (MXFP4 BF16 mix); GDN direct-store refuted; shexp-down co-launch graph-order gap; MMB MXFP4 tail/compact/up-act dead/not justified; cat2 mixed/mmid mark unreached; qkvz Q6_K unreached; up-act epilogue dead on all arches** |
| `I5` | NemoChonk sparse attention + indexer RDNA4 gates (direct sparse prefill, head-256 sparse WMMA, Q8_0 sparse tile decode, derived kq mask + dense-parts indexer, Q8 indexer WMMA) | NemoChonk + shared indexer paths | **A+B + RDNA3_0 indexer4 default SHIPPED in `v20-96585a55b-r696` (blocks `0012`/`0014`/`0016`, S10; family-switch KLD PASS both boxes, combined gfx1100 `0.001378/98.266 %` vs control `0.001412/98.413 %`, gfx1151 `0.001282/98.486 %` vs `0.001377/98.242 %`; Qwen4 flip `-0.000007/100.000 %`); C Q8_0 sparse-tile decode remains an instrument ONLY, NOT promoted (decode-width KLD gate FAIL 0.001494/97.997 % vs control 0.001703/98.095 %, marginal +0.6 % @32K, backup kept); residuals: sparse thresholds at intermediate depths, RDNA3_5 q8 dense decode indexer, Qwen4 deep-64MiB threshold (I2)** |
| `I6` | MoE plumbing on gfx1100/gfx1151: routed-compact MMQ (`mmq.cuh:967`), 512-expert id helper (`mmid.cu:489`), 512-expert/BF16-router topk-moe verify (`topk-moe.cu:307`), router+shexp co-launch (`try-fuse.cu:6578`) | NemoChonk, Flash-Next, Qwen4 routed | **experimental session 7 (2026-12-30, S11): routed-compact MMQ + IQ bands, `mm_ids_helper_512_10`, BF16-router 512-expert fold all admit RDNA3_0/RDNA3_5** — op matrix 1805/1805 both boxes, anchors identical, census fires, Qwen4 ub256 +0.45/+0.68 %, helper +0.28..0.83 % halo, Flash-Next tg128 +0.45 %; patch `patches/2026-12-30-i6-moe-plumbing-rdna3.diff`; **not folded**; residual: router+shexp co-launch graph-order reach (NemoChonk), gfx1151 Q8_0 down nwarps=2 packing if it arms |
| `I7` | RDNA4 decode/prefill tuning rows → RDNA3 (`mmvf` band/`mul_mat_vec_f_vb`, `mmvq`/`mmq` J rows and shape tables, `norm` narrow, GDN bf16/hilo, HC exact nw / pipe, `gdn-conv-store` reach) | all | **COMPLETE experimentally (session 10 + wrap-up, S14, r700)**: one validated RDNA3_5 win — verify-width row-block at ncols 5..8 non-Q8_0, now with approved env kill switch `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` (default ON; `=0` off) wired and re-validated on halo (Glimmer npl8 89.35/89.01 vs 66.10/65.63 t/s, NemoChonk GSQ +4.5/+3.7 %, npl4 flat, width probe PASS maxdiff 0 both arms, text anchors identical, MUL_MAT 4132/4132) and fingon (Qwen4 `01bd36d716b0`); patch `patches/2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff` sha256 `8b8518ce…`, **folded-ready, NOT folded**; everything else refuted/closed (`mmvf` F16 no reach / `mul_mat_vec_f_vb` session 9; `mmvq` band already tuned, cat2 RDNA3_5 admitted, single-token two_rows refuted; `mmq` small-M J/narrow-tile refuted, k-quant hipBLASLt route refuted, extended_rows no quantized reach; GDN bf16/hilo opt-in only; hc_pipe RDNA3_5 + exact_nw RDNA3_0 refuted; norm narrow verified; gdn-conv-store unreachable). Record `results/r701-i7-tuning-parity-rdna3.md`; not folded |
| `I8` | **Glimmer dense Q4_K**: port/adapt Q4KW (gfx12 WMMA -> gfx11 fragment layouts, pure-INT32 decode + FP16-WMMA prefill), plus gfx1151 `MMQ_FEW_MULTI` and any dense-Q4_K gaps | Glimmer Q4_K quants | **SHIPPED in `v20-96585a55b-r696` (blocks `0007`/`0012`/`0016`, S10)**: Q4KW gfx11 prefill-only over original layout, **opt-in default OFF on gfx11** (`GGML_CUDA_Q4KW=1`; RDNA4 Q4KW default ON since r695), documented in HIGH-SPEED.md; prefill KLD `0.000389/99.153 %` gfx1100 / `0.000400/98.892 %` gfx1151, decode ub1 exact, text identical both boxes; ruuts MIT credit/NOTICE extended; weighted 16-row fixture present from r695 (3/3 with census); gfx1151 `MMQ_FEW_MULTI` admitted (gate 85 PASS). Residual: Q4KW breadth (Q5_K/Q6_K on gfx11, routed/MoE), RDNA4 repacked-decode re-measure, gfx1151 MMQ_FEW Q4_K `2xint2` loader gap** |
| `I9` | **Flash-Next specifics**: Q2_0/IQ routed coverage, BF16 router + 512-expert MoE plumbing, BF16 HC/PLE paths, QSA3 GQA-12 (covered by `I1`), q8_0 indexer keys | Flash-Next | **COMPLETE experimentally (session 9, S13): gfx1100 arm now runs (`-ncmoe 48 -ot per_layer_token_embd.*=CPU --load-mode dio --lazy-mode on`, anchor `7a8734a9f1a6` == halo, peak 46 GiB/0 swap); `c.bf16_dense` RDNA4 default refuted on RDNA3 (-16.5 % pp2048 halo / -6.3 % fingon); BF16 HC gate-hc-fusions all arms identical + `[bf16-band320]` census (both boxes), hc_gate_mix BF16 opt-in fires; PLE lazy manager + advise-once halo PASS 13/13 + ple-conv PASS both; q8_0 indexer path 374/374 + 30/30 + text identical; 512/10 MoE: routed exact 576 launches/op matrix, `mmid_512_10`/routed-compact/BF16-router/shexp co-launch all fire+win with the I6 patch on gfx1100; dense Q2_0 (30 shexp downs) stock MMQ/MMVQ, `MUL_MAT q2_0` 85/85; `gate-qsa-multiseq-purity.sh` halo 21/21 GQA-12; `mul_mat_vec_f_vb` gfx11 port refuted/flat (instrument `patches/2026-12-30-i9-mmvf-vb-gfx11.diff`)**; record `results/r697-i9-flashnext-rdna3.md`; no new code, no open sub-items |

## Reproduce

```bash
# scratch shard links for Qwen4 GSQ-RCO-IQ3_S (once, on fingon)
mkdir -p ~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s
cd ~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s
ln -sf /llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_S/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
       Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
ln -sf /llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_S/Qwen4-35B-A3B-ngram-Q8_0.gguf \
       Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf

# QSA3 A/B and deep points (gfx1100)
M=~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 ~/llama.cpp/build-rocm/bin/llama-bench -m "$M" \
  -ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p 4096,16384,32768,65536 -n 0 -r 1 -o md
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 GGML_CUDA_QSA3=1 ~/llama.cpp/build-rocm/bin/llama-bench -m "$M" \
  -ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p 4096,16384,32768,65536 -n 0 -r 1 -o md

# prefill-logit family switch (gfx1100)
HIP_VISIBLE_DEVICES=0 ./scripts/gate-prefill-logits.sh \
  --base-dir ~/.cache/rdna-boosts/gates/qsa3-rdna3 --model "$M" --kv q8_0 --ctx 8192 --chunks 10 \
  --family-switch --ab "GGML_CUDA_QSA3=0" --candidate-env "GGML_CUDA_QSA3=1" \
  --allow-control-pass --pin "ROCBLAS_USE_HIPBLASLT=0"

# Glimmer Q4_K_XL baseline (gfx1100)
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 ~/llama.cpp/build-rocm/bin/llama-bench \
  -m /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  -ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p 512,4096 -n 128 -r 2 -o md

# Flash-Next (halo / gfx1151; see results/flashnext-gsq-halo-qsa3.md)
ssh halo 'cd /llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS && HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load \
  ROCBLAS_USE_HIPBLASLT=0 ~/llama.cpp/build-rocm/bin/llama-bench \
  -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf -ngl 99 \
  -ot "per_layer_token_embd.*=CPU" -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -p 4096 -n 0 -r 1 -o md'

# NemoChonk (MXFP4 or GSQ-RCO-IQ3_S), gfx1100 with host experts
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0 ~/llama.cpp/build-rocm/bin/llama-bench \
  -m /llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -ngl 99 -ncmoe 40 --host-experts auto -lm dio -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 -p 512 -n 64 -r 1 -o md
```

## Rules

* Experimental only until promotion: no new delivery block, renumbering, default flip or `TODO` item without the
  maintainer's approval; a default flip of an existing feature still follows the delivery gates and the
  report-findings-before-shipping rule.
* Measure first and declare the oracle (text hash, KLD / family-switch with control, op matrix, census) before
  promoting; fresh-process A/B pins `ROCBLAS_USE_HIPBLASLT=0`, a MoE arm pins `MOE_EXPERT_HEATMAP=load`.
* Adapt, don't blindly gate-flip: a gfx12 layout/tile threshold or a gfx1151 exclusion is part of the port.
* An item with a measured refutation keeps its instrument and numbers here (as S2 does).
* See [`ITEMS.md`](ITEMS.md) for per-item file/line references, gates, model coverage and oracle plans, and
  [`HANDOVER.md`](HANDOVER.md) for the fresh-session continuation prompt.
