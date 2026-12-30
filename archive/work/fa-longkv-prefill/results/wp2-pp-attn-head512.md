# WP2 — dedicated head-512 / GQA-8 prefill attention kernel (2026-12-30)

Status: **implemented and measured on WIP branch `~/llama.cpp:fa-longkv-exp`, commit
`381bdf0b3`** (on WP1.1 `4635fe3fb`, r697 base `1dce914f4`).  Nothing is in delivery
`patches/`, `release.json`, blocks, `TODO.md`, or docs outside `wip/`.  No new env var / option /
block / TODO.  Patch snapshot: `patches/wp2-pp-attn-head512.patch` (sha256
`f6bba8019816953cc30beded766d23369224f38d0cedf2b2ad55bc131eceabb6`), branch snapshot
`patches/fa-longkv-exp-2026-12-30-wp2.patch` (sha256 `bda0dd9cbf6a844a1fcbc2d61212d38d7268733fdac8fcbd86701bcc81a3feee`).

Files changed: `ggml/src/ggml-cuda/fattn-prefill-rdna4.cu` (+ `fattn-prefill-rdna4.cuh` comment).
The existing `GGML_CUDA_PP_ATTN` kill switch disables both the head-256 GQA-6 and the new head-512
GQA-8 kernels; `GGML_CUDA_PREFILL_CHUNK` (default 6144) still sets the KV part length.

## Design

`ggml/src/ggml-cuda/fattn-prefill-rdna4.cu`, `pp_attn_q512<v_q8>`:

* **Why not A1a (Q in LDS):** the hardware cap is 64 KiB static shared memory per workgroup
  (`hipDeviceAttributeMaxSharedMemoryPerBlock = 65536`).  For head 512, Q alone for 8 tokens × 8
  heads (64 rows) is `64 × 512 × 2 B = 64 KiB`, leaving nothing for the K/V tile; even 4 tokens × 8
  heads (32 KiB) plus the smallest 16-key K+V stage (~41 KiB) exceeds the cap.  Q-in-LDS therefore
  cannot support useful token blocking at D=512.
* **Warp-pair D-split (no extra FLOPs):** 5 row groups × 2 D-half warps was the first working
  geometry (BQ=10, 62 KiB LDS) but spilled 172 B/thread at 256 VGPR.  The final geometry is **4 row
  groups (BQ=8 tokens) × 2 D-half warps = 8 warps / 256 threads**:
  * each warp holds its half of Q (`16 × half8 = 64 VGPR`) and its half of the f16 O accumulator
    (`64 VGPR`) in registers; the two warps of a row group cover the same 16 `(token, head)` rows
    but dims `0..255` and `256..511`;
  * QK computes a partial f32 score per warp; the pair exchanges both partials through
    `sS[4][2][512]` (16 KiB f32), adds them, then both warps run the identical online softmax and
    compute PV for their own 256 dims — **no duplicated QK/PV FLOPs**;
  * 32-key K tile is staged into `sKV` (as `sK`), QK computes both 16-key sub-tiles and writes the
    f32 partials, V then overwrites the same `sKV` buffer (transposed) for PV; K/V are read natively
    from q8_0 / q4_0 cache (`pp2_load_k`, `pp2_load_v`, `pp2_store_k_mask`, `pp2_store_v`);
  * `nbatch_fa`-equivalent rescale frequency is **one f16 O rescale per 32-key tile** (the generic
    r697 row's `nbatch_fa=32`), not per 16-key sub-tile; this slightly reduced KLD vs the first
    cut (0.007249 → 0.007057) at ~2-3 % op cost;
  * KV parts of `GGML_CUDA_PREFILL_CHUNK` (6144 keys) launch sequentially and merge f32
    log-sum-exp, as in the head-256 PP kernel; output is f32.
* **Resources (`rocprofv3 --kernel-trace`, final kernel):** `LDS_Block_Size = 57,856 B`,
  `VGPR_Count = 256`, `Scratch_Size = 0 B/thread`, `Workgroup_Size = 256`, grid `64×2` at nb512
  (fills the 64-CU card with 2 blocks per CU); `__launch_bounds__(256, 4)`.  The earlier BQ=10
  (10 warps, 62,464 B LDS) geometry read 256 VGPR / 172 B scratch and only 22–32 TF.

## Numeric validation (family switch)

Point (`--base-dir ~/.cache/rdna-boosts/gates/fa-longkv`, pin `ROCBLAS_USE_HIPBLASLT=0`):
```
--record --family-switch --ab "GGML_CUDA_PP_ATTN=0" \
  --model /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  --corpus prompts/fa-family-switch-gemma4-26B-A4B.txt \
  --ctx 2048 --chunks 3 --kv q8_0
```
Recorded that day:
* fallback base (r697 generic row): `prefill-logit-gfx1201-gemma-4-26B_q4_0-it-familyswitch-kvq8_0-pROCBLAS-USE-HIPBLASLT-0-ch3-rocm-10.2.0-gfx120X.kld`,
  arm `GGML_CUDA_PP_ATTN=0`, base PPL **2.1436**, sha256 `c80dd34c…` (identical to the WP0 r697
  default base);
* same-kernel control at `-ub 256`: `…-control-ub256.kld`, control PPL **2.1458**.

| arm | mean KLD | same-top-p | verdict |
|---|---:|---:|---|
| candidate final (32-key rescale) | **0.007057** | **98.110 %** | over 0.005 absolute limit, better than control on both metrics (`--allow-control-pass` PASS) |
| same-kernel control (r697 row, -ub 256) | 0.012379 | 97.198 % | floor for a reordering at this point |
| candidate first cut (16-key rescale) | 0.007249 | 98.012 % | same control verdict; replaced by 32-key rescale |

Command for the final compare: same options with `--family-switch --allow-control-pass` (no
`--record`/`--ab`); raw log `results/raw/wp2-kld-family-switch-final.log` (first cut:
`wp2-kld-record-per-mt-rescale.log`).  **Policy decision (maintainer, 2026-12-30):** the maintainer approved the prefill policy
decision for this model — accepting this head-512 prefill family-switch point (0.007057 / 98.110 %
against control 0.012379 / 97.198 %, base PPL 2.1436) despite the 0.005 absolute mean-KLD limit —
for future promotion of these prefill changes.  This is **not** a promotion: the WIP branch keeps
the kernel behind the existing `GGML_CUDA_PP_ATTN` switch, decode work remains, and nothing has
been folded into delivery `patches/`, `release.json`, blocks or `TODO.md`.

Other checks (final kernel):
* **Greedy text:** default == `GGML_CUDA_PP_ATTN=0` on Gemma4, 64 generated tokens, seed 42, temp
  0, `-c 2048 -b 2048 -ub 2048`, q8_0 KV: both exit 0, `586 chars sha=0330134e3821`
  (`results/raw/wp2-greedy-gemma-{default,fallback}.log`).
* **Width probe:** `test-logits-width-probe <Gemma4> prompts/fa-family-switch-gemma4-26B-A4B.txt 256 512`
  → `width_purity=PASS` flat and boundary `worst maxdiff 0` on all widths 1..8 (decode/verify band
  untouched).
* **FA correctness:** head-512 q8_0 model-shaped cases (packed/derived causal, kv 8192/16384, nb
  32/77/512, partial blocks + kv > 6144 parts): **13/13 PASS**;
  head-256 GQA-6 q8_0 prefill path regression filter: **105/105 PASS**
  (`results/raw/wp2-fa-h512-test-final.log`, `wp2-fa-h256-gqa6-test.log`).
* **GPU journal:** `scripts/check-gpu-faults.sh --since "2026-12-30 08:50:00"` clean
  (`results/raw/wp2-gpu-faults.log`).

## Op performance (fullmask / causal / derived, q8_0 KV, model layout)

`test-backend-ops perf -o FLASH_ATTN_EXT -p 'hsk=512.*(causal=1|fullmask=1)'`, raw log
`results/raw/wp2-h512-causal-fullmask-perf.log`:

| point | fullmask | causal packed | causal derived | r697 native | Vulkan ~ |
|---|---:|---:|---:|---:|---:|
| kv=16384, nb=512  | **60.84 TF** / 4518 µs | 60.86 TF | 60.09 TF | 20.62 TF | 49.65 TF |
| kv=16384, nb=2048 | **61.70 TF** / 17822 µs | 61.79 TF | 60.48 TF | 21.66 TF | 51.74 TF |
| kv=65536, nb=512  | **53.64 TF** / 20498 µs | 53.73 TF | 57.15 TF | 19.46 TF | 50.08 TF |
| kv=65536, nb=2048 | **61.40 TF** / 71634 µs | 61.52 TF | 60.58 TF | 20.07 TF | 51.13 TF |

Decode widths (nb=1/4) are unchanged generic/tile results (6.7–7.8 TF).  The op is now ~1.1–1.25×
Vulkan's fullmask reference at kv16K–65K, and ~3× the r697 op.  (The first-cut per-16-key rescale
read 63.6/64.3/61.7/64.0 TF fullmask; the final 32-key rescale trades ~2-3 % op time for the
numeric margin above.)

## End-to-end Gemma4 vs Vulkan (final kernel, direct same-session measurement)

Command (both sequential on idle `radix`, `-r 2`):
```
llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  -d 0,16384,65536 -p 512,8192 -n 128 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 2
```
ROCm `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0` (`results/raw/wp2-gemma-final.log`);
Vulkan `GGML_VK_VISIBLE_DEVICES=1` in `~/vanilla/llama.cpp/build-vulkan` at `96585a55b`
(`results/raw/wp2-gemma-vk-final.log`):

| point | ROCm WP1.1 | ROCm WP2 final | Vulkan | WP2 vs Vulkan | gain vs WP1.1 |
|---|---:|---:|---:|---:|---:|
| pp512 @ d0 | 5335.49 | 5530.10 | 5838.31 | -5.28 % | +3.6 % |
| pp8192 @ d0 | 5841.41 | 6232.22 | 6062.17 | **+2.80 %** | +6.7 % |
| tg128 @ d0 | 151.25 | 152.19 | 175.43 | -13.24 % | +0.6 % |
| pp512 @ d16384 | 3107.39 | 4259.98 | 4002.68 | **+6.43 %** | +37.1 % |
| pp8192 @ d16384 | 3449.10 | 4841.25 | 4458.49 | **+8.58 %** | +40.4 % |
| tg128 @ d16384 | 137.60 | 137.82 | 154.01 | -10.51 % | +0.2 % |
| pp512 @ d65536 | 1402.08 | 2666.71 | 2403.72 | **+10.94 %** | +90.2 % |
| pp8192 @ d65536 | 1515.35 | 2928.67 | 2507.41 | **+16.80 %** | +93.3 % |
| tg128 @ d65536 | 120.01 | 119.72 | 127.90 | -6.39 % | -0.2 % |

The WP2 target (`pp8192 @ d65536` within 2 % of Vulkan) is exceeded — it is **+16.8 % ahead**;
all deep prefill points are ahead of Vulkan, and decode is unchanged.  The remaining gaps are the
shallow d0 prefill (~-5 % on pp512, while pp8192 is +2.8 %) and decode (~-6 to -13 %) — the WP4
fusion/launch census target.

## Cross-model head-256 check (Qwen3.8-27B UD-Q4_K_M, same command except model)

Raw log `results/raw/wp2-qwen27-final.log`.  The existing head-256 GQA-6 PP kernel path is
untouched (only the shape predicate now names both shapes; the launcher calls `pp_attn_q` for
head 256 exactly as before).

| point | WP1.1 recorded (r1) | WP2 final (r2) |
|---|---:|---:|
| pp512 / pp8192 @ d0 | 1696.80 / 1643.79 | 1694.84 / 1628.89 |
| tg128 @ d0 | 33.96 | 33.97 |
| pp512 / pp8192 @ d16384 | 1504.08 / 1461.62 | 1506.76 / 1451.51 |
| tg128 @ d16384 | 32.08 | 32.19 |
| pp512 / pp8192 @ d65536 | 1126.80 / 1107.11 | 1134.68 / 1100.88 |
| tg128 @ d65536 | 29.56 | 29.56 |

Within ~0.6–0.9 % run-to-run noise (the r1-vs-r2 difference is the only delta; no functional
head-256 change); FA head-256 GQA-6 105/105 confirms correctness.

## Auxiliary checks

* `llama-batched-bench -m <Gemma4> -fa 1 -c 4096 -npp 16 -ntg 32 -npl 1,4,8 -ctk/ctv q8_0`
  rc 0 (`results/raw/wp2-gemma-batched-bench.log`): B1/4/8 PP16 S_PP 617/1777/2702 t/s, TG32
  S_TG 107/357/506 t/s.
* Decode/verify path was not modified (width probe PASS, `test-backend-ops` head-512 decode
  nb1/4 numbers unchanged).  No MTP model is present in this campaign's local model set for the
  four-axis protocol; that remains an owed promotion check, not a WP2 code path.

## Next

1. WP4 fusion/launch census for the remaining d0/shallow and decode gap (do not port Vulkan
   epilogue fusions blindly; exact or family-switch-gated only).
2. If the maintainer wants the WP2 kernel in the delivery: decide the policy for a family switch
   over the 0.005 absolute mean-KLD limit (control-pass 0.007057/98.110 % vs 0.012379/97.198 %),
   add the `scripts/numeric-defaults.tsv` row, and run the normal promotion gates.  Nothing has
   been folded into delivery patches or blocks.
