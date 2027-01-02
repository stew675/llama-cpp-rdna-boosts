# MEASUREMENTS — rdna3-prefill-270102

Numbers of record for this campaign.  Dates are local calendar dates; entries are added newest first per session
or section as work lands.  `gfx1100` = `fingon`, RX 7900 XTX 24 GiB; `gfx1201` = single-card profile on `soar`
(R9700, 32 GiB).  ROCm 10.2.0, delivery r745 (`v20-2836c22f3-r745`, tree
`41253b24fa0e30aa77cf01f96af8065b3056202e`, tip `f2fc15aaa`).

## 1. Environment and seed command

Model:
`/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`
(49.70 GiB reported, 53,382,640,032 B, tensor mix from `archive/work/nemochonk-prefill/MEASUREMENTS.md` §27:
56 MXFP4 routed + 394 Q8_0 dense + 80 BF16 + 518 F32).

Prompt: `archive/work/nemochonk-prefill/prompts/prompt-32768.txt` (4 ubatches of 8192; Sparse FA census shows
`n_kv` 8448, 16640, 24832, 33024 across the four chunks).

Seed 32K command (same on both boxes; `-n 1` decodes one token after the prompt):

```bash
M=/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
P=~/llama-cpp-rdna-boosts/archive/work/nemochonk-prefill/prompts/prompt-32768.txt
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load \
  ./build-rocm/bin/llama-cli -m "$M" -f "$P" -n 1 --single-turn --no-display-prompt \
  -ngl 99 -ncmoe 40 --host-experts pinned -lm dio -fa on \
  -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 36864
```

Profile wrapper (ROCm 10.1 `rocprofv3`; the 10.2 profiler aborted on the 53 GB model load on `fingon`, while
10.1 produced a clean trace on both boxes):

```bash
/opt/rocm-10.1.0-gfx1100/bin/rocprofv3 --kernel-trace --output-format csv \
  -d ~/.cache/rdna-boosts/profiles/<name> -o trace -- <llama-cli command above>
```

H2D calibration in the `-lv 4` logs: **28.5 GB/s** (`fingon`, gfx1100) and **28.8 GB/s** (`soar`, gfx1201).
Both profiles were taken on an idle card; no timing arm was run in parallel.

## 2. Baseline throughput (seed, 2027-01-02)

`llama-cli` prompt-eval rate, same command above unless noted.  Cold-prompt numbers include chunk priming and
are not interchangeable with steady-state numbers from a different chunk count.

| arm | gfx1100 (7900 XTX) | gfx1201 (R9700, 1 card) | note |
|---|---:|---:|---|
| 32K prompt, default profile command | **2,469.8 t/s** (profile run) | **2,826.3 t/s** (untraced); 2,749.0 t/s profiled | matched cold-prompt baseline; ~14 % gap |
| 64K prompt (`prompt-65536.txt`, same flags, `-c 67584`) | 2,465.4 t/s | not measured (not needed for seed) | cold prompt |
| 8K prompt (`prompt-8192.txt`) | 2,047.8 t/s | 2,311.9 t/s | first chunk only; cold-chunk effect |
| 16K prompt (first 70 KB of `prompt-32768.txt`) | 2,101.2 t/s | 2,289.0 t/s | first two chunks; cold-chunk effect |
| 32K with runme flags: `-lme mirror --bimodal on` | 2,390.9 t/s | not measured in this arm | local CLI |
| 32K with runme env `GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_MIN_T=1024` + flags | 2,288.1 t/s | 2,436.9 t/s with flags; 2,784.2 t/s I8-only profiled | I8 is RDNA4-only and not the gap; on gfx1100 it disables exact Q8_0 |

Maintainer's apples-to-apples result (reported during this session, not re-run inside this campaign):
RDNA4 with **24 GiB VRAM limit and PCIe5 x8** reads about **2,850 t/s** on long prefill, versus the earlier
R9700 **~3,750 t/s** reading on PCIe5 x16.  The delta is attributable to host-expert streaming bandwidth, not to
a missing RDNA4 kernel.  The 2,826 t/s matched profile and the ~2,850 t/s x8 result agree closely.

## 3. Seed kernel profile (32K prompt, r745, single card)

Source: `trace_kernel_trace.csv` for each box, parsed with `tools/profile_kernel_summary.py`; saved summary is
`results/r745-32k-kernel-compare.tsv`.  Times are summed kernel execution time in ms; count is launches.
`ratio` is gfx1100 / gfx1201 (>1 means gfx1201 is faster).  Profiled totals include the 1-token decode step and
profiler perturbation; use untraced prompt rates for throughput.

| kernel (base name) | gfx1100 ms | gfx1201 ms | ratio | n gfx1100 / gfx1201 | reading |
|---|---:|---:|---:|---:|---|
| `moe_cache_stage_kernel` | 2,628.1 | 2,332.0 | 1.13 | 132 / 156 | host-expert staging; PCIe bandwidth sensitive |
| `mmb_q80_exact_gemm_kernel` | 2,840.5 | 1,703.4 | 1.67 | 1312 / 1312 | dense Q8_0 rank-1 apparent gap |
| `mmb_routed_exact_gemm_kernel` | 1,915.8 | 1,506.0 | 1.27 | 448 / 896 | gfx1100 128+32 fixed; gfx1201 tail tiles 128/96/64/32 |
| `mm_ids_helper_512_10` | 1,248.3 | 867.8 | 1.44 | 280 / 224 | 56 extra local calls likely the final decode step; prefill per-call ~1.15x |
| `flash_attn_ext_f16` (all) | 1,112.7 | 581.6 | 1.91 | 40 / 40 | 32 calls are sparse `use_sparse=true`: 1,112.3 / 581.5 ms |
| `moe_weighted_reduction_f32_vec4` | 585.7 | 715.5 | 0.82 | 224 / 224 | gfx1100 already faster |
| `k_bin_bcast` | 382.6 | 632.0 | 0.61 | 909 / 909 | gfx1100 faster |
| `concat_cont_vec_dim0` | 298.9 | 487.6 | 0.61 | 576 / 320 | gfx1100 faster |
| `mmb_ffn_act_q8_1_kernel` | 297.6 | 453.4 | 0.66 | 240 / 240 | gfx1100 faster |
| `gdn_bf16_kkt_cuda` | 499.8 | 179.5 | 2.78 | 160 / 160 | GDN gfx11 vs gfx12 kernel |
| `nmx_hc_read_norm_prefill_f32` | 228.6 | 395.8 | 0.58 | 404 / 404 | gfx1100 faster |
| `mul_mat_small_k` | 217.5 | 388.5 | 0.56 | 648 / 648 | gfx1100 faster |
| `nc_gdn_conv_front_qk_kernel` | 283.4 | 249.5 | 1.14 | 128 / 128 | near parity |
| `gdn_bf16_scan_cuda` | 425.7 | 317.4 | 1.34 | 160 / 160 | GDN gfx11 vs gfx12 kernel |
| `nc_gdn_conv_front_v_kernel` | 128.9 | 107.4 | 1.20 | 128 / 128 | near parity |
| `mul_mat_tiny_k_f32` | 121.5 | 217.6 | 0.56 | 753 / 753 | gfx1100 faster |
| `mmb_q80_quant_act_kernel` | 97.3 | 203.8 | 0.48 | 816 / 816 | gfx1100 faster |
| `fwht_cuda` (all) | 233.7 | 49.5 | 4.72 | 288 / 288 | `fwht_cuda<64,float,false>` is 224.7 / 33.3 ms over 112 calls |
| `nc_gdn_tail_prefill_kernel` | 220.4 | 51.0 | 4.32 | 128 / 128 | identical source/grid, 4.3x gap |
| `qsa_indexer_wmma16_keyreg` / `qsa_indexer_gfx12_batch` | 224.2 | 108.5 | 2.07 | 528 / 512 | different arch kernels |
| `mmb_build_desc2` / `mmb_build_desc_tail` | 61.4 | 22.8 | 2.69 | 224 / 224 | descriptor helper difference |
| `mmb_q80_quant_act_kernel` / `quantize_mmq_q8_1` | 97.3 / 62.2 | 203.8 / 195.8 | 0.48 / 0.32 | 816/816, 696/576 | gfx1100 faster |
| `__amd_rocclr_fillBufferUnAligned` | 62.9 | 216.6 | 0.29 | 691 / 671 | gfx1100 faster |
| **sum of all kernel rows** | **14,690.5** | **12,769.5** | **1.15** | 21,650 / — | matches ~14 % prompt gap |

Other seed observations:
* RDNA4 also has `mmb_f32split_kernel` 115.2 ms and `Cijk...` 106.8 ms local-only/extra paths; gfx1100 has
  `Cijk` 106.8 ms and no `mmb_f32split` in this profile.  This is not a priority.
* RDNA4 `GGML_CUDA_MMB_I8=1` profile: total kernel 12,608.2 ms (vs 12,769.5 default); dense Q8_0 work =
  `mmb_i8_blk256_gemm_kernel` 1,444.3 + `mmb_i8_cvt_f32_fwht256` 277.1 + `mmb_i8_cvt_w_fwht256` 127.1 =
  1,848.5 ms, versus exact q80 default 1,703.4 + 203.8 = 1,907.2 ms.  The runme I8 switch is not a large lever
  for this NemoChonk MXFP4 shape.
* Local `-lv 4` prefill report at the 32K run: expert cache arena 15,147.0 MiB (heat-prior sizing 13,566 MiB
  initially, settled up), `prefill fills: ok=192 ... host_copies=156672.0 MiB (H2D 100.0% of filled); BULK
  192 calls 156672.0 MiB, 192 host DMAs`; `bimodal on` pinned 4 complete layers (8 tables, 6,544 MiB) and
  released them at the prefill -> decode drop.  `moe_cache_bimodal_enter` is a separate residency config
  (`GREEDY-PURITY.md` §89); any host-staging experiment must keep the heatmap pinned for text comparisons.

## 4. Findings (seed)

### F1 — PCIe bandwidth dominates the old 3,750 vs 2,850 comparison

The matched profile plus the maintainer's 24 GiB / PCIe5 x8 rerun establishes two separate things:
1. The earlier ~3,750 t/s R9700 result was largely a PCIe5 x16 host-expert streaming effect (~32 % over x8),
   not an RDNA4 compute-only win.
2. The remaining matched gap is ~14 % (2,470 vs 2,826 t/s; 14.69 vs 12.77 s kernel sum), and the profile budget
   can account for it across several kernels listed in §3.

Host staging is still ~18 % of the gfx1100 kernel total (2.63 s of 14.69 s) and should be treated as a first-class
target in its own right, especially on realistic 7900 XTX PCIe4 x16 links.

### F2 — Sparse attention partial-mask path is still the biggest RDNA4-specific kernel gap

`flash_attn_ext_f16<256,256,8,8,... use_sparse=true>` takes 1,112.3 ms on gfx1100 vs 581.5 ms on gfx1201 over
32 calls.  r736 reduced the scalar VKQ cost by processing one `T_C_VKQ` tile per key loop, but the scalar branch
is still selected whenever any key pair is half-visible for any query column of the warp tile, and the helper is
called once per VKQ output tile (the tile loop is outside the helper, so each call reloads and re-broadcasts the
probabilities for every key).  This is the direct successor of issue #719 and the best first target after the
cheap shuffle/geometry items.  Any change must preserve `tests/test-fa-causal.cpp` causality (pre-fix/check-off
must fail, fixed must pass) and the sparse op-level oracle:
`test-backend-ops perf -o FLASH_ATTN_EXT` sparse head-256 prefill case (`kv=16384, nb=64, n_kv_max=2048`, f16
KV) was 4,149.60 us before r736, 1,886.80 us after r736, against a non-shipping WMMA-only reference 648.98 us.

### F3 — gfx11 GDN kernels are ~1.9x slower in aggregate

`gdn_bf16_kkt_cuda` 499.8 vs 179.5 ms (2.78x) and `gdn_bf16_scan_cuda` 425.7 vs 317.4 ms (1.34x).  The two
architectures use separate source files (`gated_delta_net_chunked_bf16_gfx11.cu` vs
`gated_delta_net_chunked_bf16.cu`); this is a geometry/occupancy/staging/layout comparison, not a gate flip.
Also `nc_gdn_tail_prefill_kernel` is 220.4 vs 51.0 ms with identical source and grid (see F6).

### F4 — Q8_0 dense exact kernel does not port by branch substitution

The RDNA4 branch of `mmb_q80_exact_gemm_kernel` (PR #722: two LDS buffers, grouped row layout, integer-bias
de-interpretation, scalar loader role, 16-byte write-back) measured 1,703.4 ms on gfx1201.  Applying that branch
to gfx1100 (with the gfx11 fragment shim) regressed the same 32K profile kernel from **2,840.5 to 3,043.0 ms**
(LDS 20,480 -> 38,400 B).  The experiment was reverted; `~/llama.cpp` was rebuilt clean.  The gfx11 layout/bank
behaviour differs; only incremental, individually measured changes are worth trying.

### F5 — Routed MXFP4 / `mm_ids` residual

`mmb_routed_exact_gemm_kernel` is 1,915.8 ms vs 1,506.0 ms.  gfx1201 launches four kernel shapes per routed op
(BN 128/96/64/32 tail-aware descriptors); gfx1100 launches two (BN 128/32 fixed descriptors), and the RDNA4
INT8-WMMA path is also faster per launch.  Enabling the existing tail-aware descriptor path on gfx11 is a small,
contained experiment.  `mm_ids_helper_512_10` is 1,248.3 vs 867.8 ms; the local trace has 280 launches vs 224 on
gfx1201 (the 56 extra are consistent with the one-token decode tail, not prefill), so the prefill per-launch gap
is much smaller.  `mmb_build_desc2` (61.4 ms) is also slower than `mmb_build_desc_tail` (22.8 ms).

### F6 — Cheap bit-identical candidates from the profile

* `fwht_cuda<64,float,false>`: 224.7 ms (112 calls) vs 33.3 ms.  `ggml_cuda_fwht_warp` calls
  `ggml_cuda_shfl_xor` directly; the delivery already has the RDNA DPP XOR butterfly
  (`ggml_cuda_xor_lane<offset>`, `GGML_CUDA_DPP_XOR`) which is documented as the same partner/order as
  `__shfl_xor`.  This is a low-risk, bit-identical candidate to test.
* `nc_gdn_tail_prefill_kernel`: 220.4 vs 51.0 ms with identical code, block `(32,1,1)` and grid
  `(768,8192,1)` (6.29 M tiny blocks).  Grouping rows per block (e.g. 4 rows / 128 threads) while keeping each
  row's warp reduction order should reduce scheduling overhead; verify exactness against the unfused chain and
  profile the kernel.
* `qsa_indexer`: `qsa_indexer_wmma16_keyreg` (gfx11) 224.2 ms vs `qsa_indexer_gfx12_batch` 108.5 ms.  Smaller
  payoff (~1 %), lower priority than sparse attention / GDN / FWHT.

### F7 — RDNA4-only opt-in env should not disable RDNA3 exact kernels

The RDNA4 runme sets `GGML_CUDA_MMB_I8=1 GGML_CUDA_MMB_I8_MIN_T=1024`.  On gfx1100 `mmb_i8_supported_mm` declines
(non-RDNA4), but `mmb_q80_i8_supported_mm` and siblings check `mmb_i8_enabled()` before their own arch check, so
the unsupported opt-in suppresses the exact Q8_0/Q5_0/IQ4_NL/IQ3_S/k-quant dense paths.  Measured cost on the
NemoChonk 32K run was ~2-4 % (2,288 vs 2,391 t/s with the same wrapper flags) — small compared with the 14 %
gap, but a clean correctness/perf-hygiene fix: the opt-in arm should only take precedence on architectures where
it is actually supported.  Not yet changed in the delivery.

## 5. Failed experiments (do not repeat as-is)

| experiment | result | disposition |
|---|---|---|
| Port the RDNA4 PR #722 `mmb_q80_exact_gemm_kernel` branch wholesale to `#if defined(RDNA4) || defined(RDNA3)` | gfx1100 32K profile q80 2,840.5 -> 3,043.0 ms; LDS 20,480 -> 38,400 B; text/op test 189/189 passed but performance regressed | reverted; `~/llama.cpp` rebuilt clean at r745.  Test gfx11 changes incrementally on the old LD=72 layout instead |
| Assume `GGML_CUDA_MMB_I8=1` is the missed RDNA4 speed | gfx1201 I8 profile total 12,608 vs 12,770 ms and prose rate 2,784 vs 2,826 t/s; dense I8 1,848 ms vs exact q80 1,907 ms | not a priority; on gfx1100 it only disables exact Q8 paths (F7) |

## 6. Budget for the 14 % gap (estimates, to be earned by measurement)

The matched kernel gap is 14,690.5 - 12,769.5 = **1,921 ms** on the profiled runs (about 1.8 s on the untraced
prompt time, 2,470 -> ~2,850 t/s).  Rough ceilings from the profile (all are upper bounds if the kernel were made
equal to RDNA4; real gains will be smaller):

| candidate | kernel gap (gfx1100 - gfx1201) | note |
|---|---:|---|
| sparse attention partial-mask path | ~531 ms | direct issue #719 residual |
| dense Q8_0 exact | ~1,137 ms | mostly hardware/fragment-layout + RDNA4 branch; incremental gfx11 wins only |
| GDN kkt + scan | ~429 ms | geometry/WMMA layout; plus ~169 ms tail-prefill in F6 |
| routed MXFP4 exact + desc | ~410 ms + 39 ms | tail tiling and per-op throughput |
| `mm_ids_helper_512_10` | ~380 ms raw | launch-count/detail; prefill per-call gap smaller |
| FWHT | ~184 ms | DPP XOR candidate |
| `nc_gdn_tail_prefill` | ~169 ms | row grouping candidate |
| qsa indexer | ~116 ms | lower priority |

A realistic campaign target is to earn ~1.0-1.5 s of this back on gfx1100, taking the 32K prompt from ~2,470 t/s
to ~2,800+ t/s (the matched RDNA4 / 24 GiB / PCIe5 x8 point).  Host-staging work (Stage 6) is additional and can
move the result above that on any link.

## 7. Raw artifacts and reproduction

* Local `fingon` profile: `~/.cache/rdna-boosts/profiles/r745-fingon-mxfp4-32k/trace_kernel_trace.csv`.
* Local copy of `soar` profile: `~/.cache/rdna-boosts/profiles/r745-soar-mxfp4-32k/trace_kernel_trace.csv`;
  RDNA4 I8 profile local copy: `~/.cache/rdna-boosts/profiles/r745-soar-mxfp4-32k-i8.csv`.
* Summary tool:
  `python3 wip/rdna3-prefill-270102/tools/profile_kernel_summary.py local.csv soar.csv`
* Saved seed table: `results/r745-32k-kernel-compare.tsv` (base-name aggregation; full names are in the CSVs).
* Note on profiling: ROCm 10.2 `rocprofv3` aborted during the 53 GB model load on `fingon`; ROCm 10.1
  `rocprofv3` worked on both boxes.  Use `--kernel-trace --output-format csv`, keep output under
  `~/.cache/rdna-boosts/profiles/`, and treat profiled prompt rates as relative only.
