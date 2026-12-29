# wip/rdna4-to-rdna3 — porting RDNA4-only optimizations to RDNA3 / RDNA3.5

**Status: OPEN — scoping campaign with seed measurements and a validated QSA3 default-flip patch (2026-12-29).**
Nothing here is in delivery `patches/` yet; no delivery block is proposed or renumbered, and no `TODO` handle is
taken.  Every experiment was run in the `~/llama.cpp` working tree, which was restored clean to `rdna-boosts`
r690 (`62296b893`) and rebuilt.  All campaign patches are backed up in [`patches/`](patches/README.md).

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
| `fingon` (local) | gfx1100 (RX 7900 XTX, RDNA3_0) | 24 GiB VRAM, 64 GiB RAM, ROCm 10.2 | r690 tree `62296b893` |
| `halo` | gfx1151 (Radeon 8060S, RDNA3_5) | 123 GiB unified, ROCm 10.2 | r690 tree `62296b893` |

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
| greedy text (`prompts/prose-rdna-boosts.txt`, `-n 16 --seed 42 --temp 0`, no `-lv`) | `90 chars sha=705847fd24a5` | same | exact |

Further investigations (all 2026-12-29, r690 build `62296b893`):

* **Prefill-logit family-switch gate PASS** on gfx1100: `gate-prefill-logits.sh --family-switch --model
  <Qwen4 GSQ-RCO-IQ3_S> --kv q8_0 --ctx 8192 --chunks 10 --pin ROCBLAS_USE_HIPBLASLT=0 --ab
  "GGML_CUDA_QSA3=0" --candidate-env "GGML_CUDA_QSA3=1" --allow-control-pass`: candidate **0.013602 mean KLD /
  94.786 % same-top-p** vs same-kernel control **0.015607 / 94.449 %** (base PPL 5.8650, control PPL 5.8730);
  candidate no worse than the control on both metrics (§46 calibration, same relation as the existing r456
  QSA3 row on RDNA4).  Logs: `results/qwen4-gsq-fingon-qsa3-kld*.log`.
* **Op matrix** `test-backend-ops -o FLASH_ATTN_QSA` with `GGML_CUDA_QSA3=1` on gfx1100: **53/53 tests passed**
  (packed F16/BF16/Q8_0 and mixed pair cases included).
* **GQA-12 coverage check on gfx1151** (`halo`, where QSA3 is already default ON): Qwen3.8 Flash-Next
  GSQ-IQ3_XXS pp4096 is **791.1 / 794.6 t/s** with QSA3 on vs **682.7 / 699.9 t/s** with `GGML_CUDA_QSA3=0`
  (**+14..16 %**).  Log: `results/flashnext-gsq-halo-qsa3.md`.
* **Residual:** the old 2x RX 7900 XTX d64K arm cannot be re-measured on `fingon` (one served dGPU; the iGPU
  is gfx1036 and not built into this library).  The single-GPU evidence is strong; a 2-device gfx1100 arm is
  owed and noted.

**Ready patch:** [`patches/2026-12-29-qsa3-rdna3-default.diff`](patches/2026-12-29-qsa3-rdna3-default.diff)
removes the RDNA3_0 opt-in rejection and keeps `GGML_CUDA_QSA3=0` as the kill switch (and updates the policy
comment).  **It is not yet folded into the delivery patch set** — that is the first action of the next session
(fold into block `0012`, add the `numeric-defaults.tsv` family-switch row, update `DIAGNOSTIC.md`/`ENVIRONMENT.md`
and run the release flow/gates).  The full campaign QA findings are in `WORKLOG.md` 261229.015.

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

* **Q4KW** (`wip/q4kw-rdna4-general/`, snapshot backed up here as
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

## Backlog (full register in [`ITEMS.md`](ITEMS.md))

| id | item | models | status |
|---|---|---|---|
| `I0` | baseline/census harness for the model packs on both RDNA3 boxes | all | seed baselines done for Qwen4, NemoChonk (2 packs), Glimmer; Flash-Next on halo only (gfx1100 arm owed) |
| `I1` | **QSA3 default ON for RDNA3_0** (`fattn-qsa3.cu:801`) | Qwen4 all quants, Flash-Next (GQA-12) | **validated on gfx1100/gfx1151; patch ready**; delivery fold + numeric row + 2-device gfx1100 residual owed (first next-session action) |
| `I2` | Qwen4/Flash-Next QSA/indexer parity: decode crossover, fused-indexer policy, Q8_0-key WMMA4 (Qwen4 flat; Flash-Next/NemoChonk owed), `indexer_relu_sum` fusion (`indexer-score.cu:884`, RDNA3_5 only) | Qwen4, Flash-Next | open (Q8 pilot refuted on Qwen4) |
| `I3` | **exact routed-expert INT8-WMMA IQ / Q2_0 / k-quant kernels for gfx11** (`mmq-moe-kq-f16.cu`, `mmq-moe-kq.cu`) | all MoE packs (Flash-Next Q2_0/IQ*, Qwen4 GSQ/Q4_K_XL, NemoChonk GSQ) | **highest-value open port**; coverage table in `ITEMS.md` |
| `I4` | NemoChonk/Qwen4/Flash-Next RDNA4-only exact fusions → RDNA3 (GDN front/tail/conv+front/store, FFN-act q8_1/xsplit/up-act, HC read/write norm, mmvq decode folds, router+shexp co-launch, MMB MXFP4 tail tiling) | both families + Flash-Next (BF16 HC) | inventory done; per-group A/B owed; includes `RDNA3_0 \|\| RDNA4` gates that exclude gfx1151 |
| `I5` | NemoChonk sparse attention + indexer RDNA4 gates (direct sparse prefill, head-256 sparse WMMA, Q8_0 sparse tile decode, derived kq mask + dense-parts indexer, Q8 indexer WMMA) | NemoChonk + shared indexer paths | inventory done |
| `I6` | MoE plumbing on gfx1100/gfx1151: routed-compact MMQ (`mmq.cuh:967`), 512-expert id helper (`mmid.cu:489`), 512-expert/BF16-router topk-moe verify (`topk-moe.cu:307`), router+shexp co-launch (`try-fuse.cu:6578`) | NemoChonk, Flash-Next, Qwen4 routed | open; Flash-Next BF16 router exposes a gfx1151 gap too |
| `I7` | RDNA4 decode/prefill tuning rows → RDNA3 (FA band fetch-ahead/head-256 rows, `mmvf` band/`mul_mat_vec_f_vb`, `mmvq`/`mmq` J rows, `norm` narrow, GDN bf16/hilo, HC exact nw) | all | open; lower priority until I1-I5 measured |
| `I8` | **Glimmer dense Q4_K**: port/adapt Q4KW (gfx12 WMMA -> gfx11 fragment layouts, pure-INT32 decode + FP16-WMMA prefill), plus gfx1151 `MMQ_FEW_MULTI` and any dense-Q4_K gaps | Glimmer Q4_K quants | open; this is the main Glimmer RDNA4 item |
| `I9` | **Flash-Next specifics**: Q2_0/IQ routed coverage, BF16 router + 512-expert MoE plumbing, BF16 HC/PLE paths, QSA3 GQA-12 (covered by `I1`), q8_0 indexer keys | Flash-Next | open; overlaps I1/I2/I3/I4/I6 |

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
