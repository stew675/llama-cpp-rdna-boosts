# rdna3-prefill-270102 — closing the long-prefill gap on RDNA3 / 7900 XTX (gfx1100)

**Status: OPEN — docs-only campaign seed (2027-01-02).**  Nothing here is in `patches/`, nothing is applied by
`scripts/apply-all.sh`, no block is proposed or renumbered, and no `TODO.md` handle has been taken.  This is a
multi-session investigation; each code session works on its own WIP branch in `~/llama.cpp` and backs up its
patch set under this directory (see `PLAN.md`).  Promotion into the delivery is a maintainer decision and happens
only after validation + explicit approval.

| what | value |
|---|---|
| delivery base | `v20-2836c22f3-r745` (base `2836c22f3`, tree `41253b24fa0e30aa77cf01f96af8065b3056202e`, derived tip `f2fc15aaa`) |
| model | `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (49.70 GiB reported; 56 MXFP4 routed tensors + 394 Q8_0 dense + 80 BF16 + 518 F32) |
| reference prompt | `archive/work/nemochonk-prefill/prompts/prompt-32768.txt` (and `-65536.txt`); tokens ~4 x 8192 ubatches |
| target box | `fingon`: RX 7900 XTX (gfx1100, RDNA3_0), 24 GiB, 64 GiB RAM, ROCm 10.2, `~/llama.cpp` `rdna-boosts` @ r745 |
| comparison data | `soar`: 3x R9700 (gfx1201, RDNA4), single-card profile on `HIP_VISIBLE_DEVICES=0`; plus the maintainer's apples-to-apples 24 GiB + PCIe5 x8 measurement (~2,850 t/s) |
| findings / numbers | [`MEASUREMENTS.md`](MEASUREMENTS.md) |
| detailed plan | [`PLAN.md`](PLAN.md) |
| cold-start brief | [`HANDOVER.md`](HANDOVER.md) |
| profiling helper | [`tools/profile_kernel_summary.py`](tools/profile_kernel_summary.py) |
| saved table | [`results/r745-32k-kernel-compare.tsv`](results/r745-32k-kernel-compare.tsv) |

---

## 1. Why this campaign exists

Issue #719 reported that RDNA3 sparse prefill was falling onto the scalar VKQ path for partially masked key
pairs (the r588 gfx11 signed-zero accuracy fix).  r736 replaced the per-element scalar helper with a tiled
helper (`flash_attn_ext_f16_vkq_scalar_tile_h2`), cutting the sparse op-level case 2.20x and lifting the
reporter's 32K number from 2,519 to 3,241 t/s on 2x 7900 XTX.

The follow-up report was that a 7900 XTX still sat around 2,500 t/s on long NemoChonk MXFP4 prefill while an
R9700 read ~3,750 t/s, even with VRAM ballasted down to 24 GiB.  The key clarification is that the R9700 result
was on a PCIe5 x16 host link; an apples-to-apples rerun on RDNA4 limited to 24 GiB and PCIe5 x8 tops out around
**2,850 t/s**.  The 3,750 reading was substantially bought by PCIe bandwidth on the host-expert streaming path.

That leaves a real but much smaller apples-to-apples gap: **7900 XTX ~2,470 t/s vs RDNA4 ~2,826 t/s in our
matched 32K profile (~14 %)**, and the apples-to-apples PCIe5 x8 RDNA4 point at ~2,850 t/s.  This campaign is
for closing that residual gap on RDNA3.  The PCIe/staging finding is still part of the picture: the host-expert
staging term is large enough (~2.3-2.6 s of kernel time here) that reducing bytes or overlapping it helps every
7900 XTX, not only the low-lane link case.

## 2. What we already know (do not re-derive)

The seed profile compared the same 32K prompt command at r745 on `fingon` (gfx1100, 24 GiB) and single-card
`soar` (gfx1201, 32 GiB), both with `MOE_EXPERT_HEATMAP=load`, pinned `--host-experts`, `-lm dio`, `-fa on`, q8_0
K/V, `-b/-ub 8192`, `-c 36864`, and `rocprofv3 --kernel-trace` (ROCm 10.1 profiler, `--output-format csv`):

* **Matched cold-prompt throughput:** `llama-cli` prompt eval **2,469.8 t/s** on gfx1100 vs **2,826.3 t/s** on
  gfx1201 (~14 %).  Profiled kernel totals: **14,690.5 ms** vs **12,769.5 ms** (ratio 1.15).
* **PCIe / host staging explains the old 3,750 vs 2,850 delta.**  `moe_cache_stage_kernel` is 2,628 ms
  (gfx1100) / 2,332 ms (gfx1201); the gfx1100 `-lv 4` prefill log reports **156,672 MiB** of host copies
  across 192 fills, and H2D calibration is ~28.5-28.8 GB/s on these links.  On a PCIe5 x8 link that staging term
  roughly doubles while compute kernels do not, which is exactly the class of delta the maintainer observed.
* **The residual ~15 % is spread across several kernels, not one missing RDNA4 flag.**  RDNA4 is faster on:
  * `mmb_q80_exact_gemm_kernel`: **2,840.5 -> 1,703.4 ms** (1.67x)
  * `flash_attn_ext_f16` sparse head-256: **1,112.7 -> 581.6 ms** (1.91x); this is the r588/r736
    partial-mask scalar VKQ path's remaining cost
  * `gdn_bf16_kkt_cuda` + `gdn_bf16_scan_cuda`: **925.5 -> 496.9 ms** (1.86x aggregate)
  * `mmb_routed_exact_gemm_kernel`: **1,915.8 -> 1,506.0 ms** (1.27x; RDNA4 uses tail tiles 128/96/64/32,
    RDNA3 launches 128/32 only, and RDNA4's INT8-WMMA path is also faster per operation)
  * `mm_ids_helper_512_10`: **1,248.3 -> 867.8 ms** (launch counts 280 vs 224; the 56 extra are likely the
    final one-token decode step, so prefill per-call is ~1.15x)
  * `fwht_cuda<64,float,false>`: **224.7 -> 33.3 ms** (112 calls each; 6.7x)
  * `nc_gdn_tail_prefill_kernel`: **220.4 -> 51.0 ms** (128 calls each; 4.3x; identical source/grid)
  * `qsa_indexer`: **224.2 -> 108.5 ms** (gfx11 `qsa_indexer_wmma16_keyreg` vs gfx12 `qsa_indexer_gfx12_batch`)
* **RDNA3 is already faster on several memory/vector kernels** (`k_bin_bcast`, `concat_cont_vec_dim0`,
  `mmb_ffn_act_q8_1_kernel`, `nmx_hc_read_norm_prefill_f32`, `mul_mat_small_k`, `mul_mat_tiny_k_f32`,
  `mmb_q80_quant_act_kernel`, `quantize_mmq_q8_1`, `fillBufferUnAligned`, `moe_weighted_reduction_f32_vec4`).
  Do not treat the gfx1201 profile as a universal target for those.
* **`GGML_CUDA_MMB_I8=1` does not explain the gap on this shape.**  On gfx1201 the runme I8 arm's dense Q8_0
  work was ~1,848 ms (`mmb_i8_blk256` + conversions) vs ~1,908 ms for exact `mmb_q80` + quantiser, and the
  profile prompt rate was ~2,784 vs ~2,826 t/s.  On gfx1100 the RDNA4-only I8 switch is not supported and
  currently disables the exact Q8_0 path, costing a few percent when inherited from the RDNA4 runme.
* **The PR #722 Q8_0 rewrite does not port by wholesale substitution.**  Running the RDNA4 branch of
  `mmb_q80_exact_gemm_kernel` on gfx1100 (grouped LDS rows, double-buffer, integer-bias trick) regressed the
  32K profile kernel from 2,840 to 3,043 ms (LDS 20,480 -> 38,400 B); it was reverted.  Any gfx11 Q8_0 work must
  be tested incrementally on the gfx11 layout (bias trick, double-buffer, write-back, occupancy).

Full numbers, profile paths, commands and the failed experiment record are in [`MEASUREMENTS.md`](MEASUREMENTS.md).

## 3. Goal and target

* **Primary goal:** close as much as possible of the ~14-15 % matched-prompt gap on gfx1100 (32K NemoChonk MXFP4,
  host-expert `-ncmoe 40` shape), without changing greedy text or prefill-logit purity.  A realistic target from
  the profile budget is **~2,800+ t/s** on `fingon` (from ~2,470), which would match the matched RDNA4 / 24 GiB /
  PCIe5 x8 point.
* **Secondary goal:** reduce the host-expert staging term itself.  Even a 20-30 % cut in `moe_cache_stage_kernel`
  helps every 7900 XTX and is independent of the compute-kernel work; it must stay bit-neutral.
* **Non-goals:** porting RDNA4-only lossy arms (`GGML_CUDA_MMB_I8`, `GGML_CUDA_MMB_FP8`) as defaults; changing
  model quality/numerics without a family-switch KLD row and maintainer decision; touching non-AMD backends'
  behaviour; creating a new delivery block or `TODO` item; claiming a 50 % RDNA4-only win that is actually PCIe
  bandwidth.

## 4. Working rules (read `AGENTS.md` in full before changing code)

1. **WIP is not delivery.**  Code changes live on a campaign branch of `~/llama.cpp` cut from `rdna-boosts` (at the
   current release tree); never fold into `patches/`, never push to upstream `ggml-org/llama.cpp`, never apply from `wip/`.
2. **Measurement first, oracle declared before code.**  Every candidate names its oracle up front: bit-identical
   text/KLD for exact changes; an op-level `test-backend-ops`/model KLD point plus numeric row for any arithmetic
   change; a kernel-time/launch census for a dispatch/fusion.
3. **Default-on only for measured wins, with a `FEATURE=0` kill switch; arithmetic-changing mechanisms need a KLD
   family-switch row and the maintainer's decision.**  No lossy arm is made default.
4. **Text arms have no `-lv`; census/mechanism arms use `-lv 4` separately.**  `llama-cli` uses `--single-turn`
   and `--no-display-prompt` for scripted text.  Pin `ROCBLAS_USE_HIPBLASLT=0` for fresh-process text checks and
   `MOE_EXPERT_HEATMAP=load` for MoE residency reproducibility.  Never run timing arms in parallel; keep the box
   idle; `/tmp` is tmpfs (large KLD/profile artifacts go under `~/.cache/rdna-boosts/`).
5. **Report findings before shipping.**  Ask before any delivery patch/block/TODO/release change.  Promotion and
   block ownership are maintainer decisions.

## 5. Files in this campaign

| file | purpose |
|---|---|
| `README.md` | this overview, status, known findings, rules |
| `MEASUREMENTS.md` | seed baseline, matched kernel profile, findings, failed experiment, budget |
| `PLAN.md` | staged plan: Stage 0 baseline/harness through Stage 7 validation/fold, with files, instruments, oracles and exit criteria |
| `HANDOVER.md` | current state and cold-start brief for the next session |
| `tools/profile_kernel_summary.py` | stdlib parser for `rocprofv3` kernel trace CSV (single or two-file comparison) |
| `results/r745-32k-kernel-compare.tsv` | saved seed comparison table (gfx1100 vs gfx1201) |

Raw profile CSVs at seed time (not committed; machine-local):
`~/.cache/rdna-boosts/profiles/r745-fingon-mxfp4-32k/trace_kernel_trace.csv` and
`~/.cache/rdna-boosts/profiles/r745-soar-mxfp4-32k/trace_kernel_trace.csv`.
