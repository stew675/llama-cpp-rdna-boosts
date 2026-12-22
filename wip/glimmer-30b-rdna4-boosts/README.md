# wip/glimmer-30b-rdna4-boosts - implementation campaign for Muse-Glimmer 1.5 30B boosts

**Status:** OPEN, seeded 2026-12-22 after r597 (`e1953fa1`).  Nothing is applied to `patches/`
by this campaign.  The implementation plan lives in [`PLAN.md`](PLAN.md); the preliminary
patch is backed up under [`preliminary/`](preliminary/).

Predecessor: [`wip/glimmer-30b-rdna4-opt/`](../glimmer-30b-rdna4-opt/README.md) (investigation
seeded after r584) and [`archive/work/issue-592/`](../../archive/work/issue-592/README.md).

## Goal

Turn the profiling findings for the two local Muse-Glimmer 1.5 30B quantisations into a ranked,
gate-driven implementation campaign:

- `/llm/models/Glimmer-1.5/30B/GSQ-RCO-IQ3_S/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`
  (12.51 GiB IQ3_S-class dynamic quant, BF16 token embedding, Q8_0 K/V weights, IQ4_XS output
  head, 52 dense layers, 6656 hidden, 19968 FFN, 32/2 GQA, head 128, SWA 2048)
- `/llm/models/Glimmer-1.5/30B/Q5_K_XL/Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf`
  (20.27 GiB UD-Q5_K_XL: Q5_K/Q6_K/Q8_0 weights, Q5_K output head, same architecture)

Both directories also carry DFlash2 drafters (GSQ draft Q4_K, Q5 draft Q8_0).

Box: one Radeon AI PRO R9700 (gfx1201 / RDNA4, 32 GiB), ROCm 10.2, LLM models under
`/llm/models/`, delivery fork checkout `~/llama.cpp` on `rdna-boosts`, build `~/llama.cpp/build-rocm`.
All performance arms are serial, `HIP_VISIBLE_DEVICES=0`, with `llama-cli --single-turn`.

## Baseline measurements from the assessment (r595 build)

Kernel-time profiles (`rocprofv3 --kernel-trace`, 1 GPU, q8_0 K/V, FA on):

**GSQ-RCO-IQ3_S (`pp512`, ub 512):** IQ3_XXS MMQ 21.0 %, Q3_K MMQ 15.8 %, IQ3_S exact 15.9 %
+ IQ3_S MMQ 8.2 %, Q2_K MMQ 8.0 %, IQ2_S 5.6 %, IQ2_XS 2.9 %, IQ2_XXS 2.2 %, IQ4_XS 1.9 %,
Q8_0 exact 2.4 %, attention ~2.9 %, norms/rope ~4 %.  Decode (`tg128`): IQ3_S ~25.5 %,
IQ3_XXS ~24 %, Q3_K ~12 %, IQ2_S ~5 %, Q2_K ~5 %, IQ4_XS output head ~4.8 %, norms ~5 %,
attention ~2 %.

**Q5_K_XL (`pp512`, ub 512):** Q6_K MMQ 43.4 %, Q5_K MMQ 38.3 %, Q8_0 exact 6.1 %, attention
2.1 %, norms ~4 %.  Decode (`tg128`): Q5_K ~50.7 %, Q6_K ~39.8 %, Q8_0 ~10 %, rms norms ~3.3 %,
attention ~1.1 %.  Effective decode bandwidth is ~0.55-0.58 TB/s (~90 % of DRAM roof).

Existing arms measured on these files (not new proposals):

- `GGML_CUDA_MMB_FP8=1` on Q5_K_XL: `pp512` 1245 -> 1814 t/s (+45.7 %), `pp2048` 1259 -> 1859 t/s
  (+46 %), lossy opt-in; `MMB_I8=1` +18 % `pp512`.  Both are flat on GSQ-RCO because their weight
  type list (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL) does not cover the GSQ IQ/Q_K mix.
- Generic MMB BF16 dense tile forced on: slower than MMQ on both (Q5_K_XL 1275 -> 1135 t/s,
  GSQ-RCO 1404 -> 1226 t/s).
- Exact IQ3_S dense path on GSQ-RCO: neutral/negative (`pp1024` ub 1024 1505 vs 1513 t/s with
  `GGML_CUDA_MMB=0`; op-level M=4096,N=512,K=14336 83.4 vs 89.3 TFLOPS MMQ).  Q8_0 exact is
  +6 % op-level (96.5 vs 91.1 TFLOPS).
- Q5_K/Q6_K dense VDR4 build escape: Q5_K_XL `tg128` 26.48/25.99 -> 26.71/26.70 t/s (~+1 %),
  not worth moving greedy text for.
- DFlash2 draft on GSQ: plain `llama-cli` n=128 39.4 t/s, `draft-dflash` n_max 15 53.5 t/s
  (+36 %); draft GPU work is ~7-9 % of eval, and the DFlash2 convolution's elementwise kernels
  are ~0.011 s over 19 draft calls (~0.8 % of eval).

## Proposed work items (details in PLAN.md)

| id | item | expected upside | risk / status |
|---|---|---|---|
| **W1** | Q6_K dense RDNA4 hipBLASLt route floor `1536 -> 1024` per type (Q4_K keeps 1536) | **+6.0 %** Qwen3.8-27B Q6_K `pp1024 ub1024`; **+7.8..+9.5 %** Q5_K_XL `pp1024 ub1024`; Q4_K_XL control -2.9 % stays at 1536 | preliminary patch backed up; route change (existing r483 route, no new arithmetic path); needs `gate-prefill-logits.sh --family-switch` and `validate-set.sh` before promotion |
| **W2** | Dense single-expert exact INT8-WMMA prefill reusing the existing routed exact kernels (`mkqk_*` for Q4_K/Q5_K/Q6_K, `mkqi_*` for IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL/Q2_0) | largest GSQ prefill opportunity (~40-50 % of its weight types; all of Q5_K_XL's); target to be measured op-level first | medium/high implementation cost; bit-identical to MMQ by the routed exact design; watch J=64 weight-read amplification on dense T=512/1024 |
| **W3** | Exact pruned LM head for IQ4_XS / Q5_K (backend-sampled greedy/top-k) | ~4-5 % decode head share, target ~2 % end-to-end | medium/high; exactness and sampler-chain contract need careful tests; lower priority than W1/W2 |
| **W4** | DFlash2 draft-side fusions: single-op conv node first, then drafter GEMM+epilogue / device-resident target features | conv fusion ~1 % on GSQ eval; larger drafter fusion ceiling ~3-4 % | low priority measured ceiling here; new ggml op requires maintainer approval and op/API review |
| **W5** | Shape-aware exact IQ3_S dense predicate cleanup | ~0.5-1 % GSQ prefill at best | optional; only if a clean per-shape rule preserves the Qwen3.8-27B IQ3_S win |

## Preliminary patches

- [`preliminary/0001-q6k-dense-cublas-route-min-t-1024.patch`](preliminary/0001-q6k-dense-cublas-route-min-t-1024.patch)
  - the W1 candidate against `ggml/src/ggml-cuda/mmq.cu` (applied uncommitted in the
  `~/llama.cpp` working tree at session end; `build-rocm` was built from it).  The patch was
  generated against the r595 tree; rebase/re-cut onto the current release tree before promotion.
  See `preliminary/README.md`.

## Rules / handoff

- WIP is experimental only: nothing here is applied to `patches/` or the fork without the
  maintainer's promotion decision (new blocks need explicit approval; existing-block amendments
  still need findings reported before commit/release).
- Work in the order W1 -> W2 -> W4a -> W3/W5.  W1 is a small, already-measured route change;
  W2 is the main prefill campaign; W3/W4 are lower-priority decode/draft items.
- Every item must be measurement-first: op-level or kernel-time A/B, same-seed greedy text,
  and the gate named in `PLAN.md`.  Never run benchmarks in parallel; pin `HIP_VISIBLE_DEVICES=0`.
- Do not file a `TODO.md` item without the maintainer's explicit approval.  Record results in
  this directory first; only promote when a work item's exit criteria are met.
