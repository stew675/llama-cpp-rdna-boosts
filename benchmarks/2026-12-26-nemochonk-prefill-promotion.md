# NemoChonk prefill campaign subset promoted into `v20-9c6a37dab-r656`

**Date:** 2026-12-26.  **Box:** one AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB), Ryzen 7 9800X3D, 93 GiB RAM,
ROCm 10.2, `~/llama.cpp/build-rocm`.  **Model:** `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/`
`NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf` (+ `-00002-of-00002.gguf`, MTP head
`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`).  **Campaign:** `archive/work/nemochonk-prefill/` (stays OPEN).

## What landed

The maintainer-approved subset of the NemoChonk prefill campaign (STEP 1-6 bits 0-12 + the derived causal kq
mask; the refuted STEP 4 bits 2/3 and STEP 5 bit 1 are **not** promoted) was folded into the existing delivery
LAYER blocks by line ownership.  No block added/renumbered, no new CLI option, no `TODO.md` change.

| release | base | derived tip | tree | n_blocks / n_default |
|---|---|---|---|---|
| `v20-9c6a37dab-r656` | `9c6a37dab` | `73de104ef` | `a597a4b88d26eccda3db9ce0f240b45127350ee9` | 20 / 21 |

| block | promoted content |
|---|---|
| `0000` | shared API/op surface: `GGML_OP_LIGHTNING_INDEXER_TOPK` enum, `ggml-ext.h` delivery-only declarations/defines, `ggml.c` op plumbing, RPC protocol 13 / assert 111, CPU dispatch entry, Meta split handler, `test-backend-ops` count 111/group |
| `0004` | direct sparse top-k attention path (`ggml_cuda_flash_attn_ext_sparse_from_topk`), sparse FA census, head-256 MQA sparse op test case |
| `0005` | fused NemoChonk prefill GDN conv + front kernels/matcher and alloc deps, `BV=32` rectangular BF16 chunked-GDN scan, KKT K-row LDS staging |
| `0006` | RDNA4 exact MXFP4 grouped routed experts + tail-aware tiling (`BN=128/96/64/32`), cross-split routed-activation Q8_1 cache, STEP 6 mode/switch helper |
| `0007` | prefill hc read/write + RMS_NORM + BF16 src1 fusion, 128-thread GDN front form, narrow RDNA4 `rms_norm`, prefill GDN tail fusion, top-k helpers |
| `0010` | new `lightning-indexer-topk.cu`/`.cuh` filtered/streamed indexer + exact top-k (masked-key skip, K-tile bound, half2 pre-dequant), CPU reference/dispatch, model wiring |
| `0012` | `LLAMA_NEMOCHONK_SPARSE_ATTN` / `FILTERED_INDEXER` / `STEP3` / `DERIVED_MASK` defaults and switches, derived causal kq visibility state + 2 % host compute-buffer margin, `GGML_SCHED_SPLIT_AFTER_DOWN` |
| `0016` | prefill GDN front-fold matcher, q/k/v direct-store concat matcher, `ffn_act_f32` BF16 producer copy, STEP 5/6 census lines in the fusion pass |

All promoted beneficial mechanisms are **default ON** with a named `FEATURE=0` kill switch (full catalogue:
`DIAGNOSTIC.md` §70; pointer: `ENVIRONMENT.md` §70; numeric register: `scripts/numeric-defaults.tsv` rows
`r656-nemochonk-*`).  The sparse-attention/filtered-indexer path is the one `family-switch`
(`r656-nemochonk-sparse-attn`); the other 17 promoted mechanisms are `exact`.  Re-cut reconciliation rows:
`patches/FILE-SET-RETIREMENTS.tsv` 4 rows for `v20-9c6a37dab-r655` (3 retained-context `env` LOSS rows in block
`0012`, 1 block-`0003` `ggml-cuda.cu` SHRUNK line-ownership re-derivation).  The unreachable refuted STEP 4
`compact_x`/`row_map` and fixed-tiling (mode bits 16/32) code remains compiled in `mmb.cu`/`mmb.cuh`: the mode
helper returns only 0/1, so no environment can reach it; stripping is deferred to keep the validated tree
byte-identical.

## Oracles (exact unless stated)

All deterministic arms pinned `HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`; perf arms
are production default (no pin), one GPU job at a time, `timeout` on every run.  Logs under
`archive/work/nemochonk-prefill/results/step23-promote-*.log`.

| check | result |
|---|---|
| pinned 8K greedy text (`prompt-8192.txt`, `-n 20 --seed 42 --temp 0`, no `-lv`) | **117 chars `sha=77e8cc853f26`** (unchanged from §22 WIP; dense fallback `LLAMA_NEMOCHONK_SPARSE_ATTN=0` -> `113 chars sha=08925572e725`) |
| production-default 8K greedy text | **110 chars `sha=c9756d944848`** |
| 8K/32K final-token logits vs §22 dumps (`-c 12288` / `-c 33792`) | **`mean_KLD=0.000000 same_top1=True maxabs=0.000000`** |
| 32K prefill-logit KLD gate vs r646 dense base `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld` | **`0.000570 / 98.968 % PASS`** (base PPL 6.2072), GPU journal clean |
| §46 family-switch gate (`--ctx 8192 --chunks 1 --ub 8192 --control-ub 4096`, base arm `LLAMA_NEMOCHONK_SPARSE_ATTN=0 LLAMA_NEMOCHONK_FILTERED_INDEXER=0`) | **PASS**: base PPL 6.5213, control PPL 6.5258, candidate **`0.000589 / 98.852 %`**, same-kernel control `0.000558 / 98.999 %`, GPU journal clean |
| MTP 8K (`--spec-type none` vs `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`, `-md` MTP head) | both **117 chars `sha=77e8cc853f26`** |
| `test-recurrent-state-depth -m MODEL ... -c 4096` | **`PASS: total failures = 0`** |
| 299K pinned `sched_reserve` (`-c 300032 -ub 8192 -lv 4`) | ROCm0 compute buffer **4420.72 MiB** (+580.8 MiB held `x_root` from the conv+front alloc deps), ROCm_Host **491.09 MiB**, auto-cache floor **8225.3 MiB**, final `GPU arena_resident` **17502.6 MiB** > floor, prompt eval **1222.9 tok/s** (baseline 1116.79, **+9.5 %**) |
| decode (`llama-bench -p 0 -n 1024 -ub 512 -r 1`, production default, 2 runs) | **47.04 / 47.08 t/s** (unchanged vs §22 ~47.0) |
| non-vacuity censuses (`-lv 4`, 8K pinned, retained census envs) | `NEMOCHONK_STEP6 conv_front_fused C=16896 T=8188 nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`; `NEMOCHONK_STEP5 qkv_direct_store M=3072,9216,4608 dst_rows=16896 tokens=8188`; `sparse FA census ... mask=0.0 MiB derived=1`; `filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9%) k_half_predequant=1`; `gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`; `kkt_stage_k hg=1 H=24 n_tokens=26 chunks=1`; `TAIL_PREFILL dev=0 calls=32 bf16_writes=32`; `ffn_act_bf16 k=24576`; `gdn_front_b128 ... nthreads=128`; `PREFILL_NORM write_read_norm=71 read_norm=29 bf16_writes=100`; `split-after-down prefetch: 28 ... graph has 86 splits`; `STEP3 pass census: n_tok=8188 staged_tables=56 host_bytes=45696.0 MiB rows_per_expert=159.92`; `NEMOCHONK_STEP6_CENSUS dev=0 mode=8191 ... producers=28 consumers=28`; `MXFP4_EXPERT_CENSUS dev=0 mode=1 path=exact_int8_wmma ... tiling=tail_32_64_96_128` |
| all promoted kill switches individually (`<switch>=0`, 8K pinned text) | 17 exact switches and `LLAMA_NEMOCHONK_FILTERED_INDEXER=0` restore **117 chars `sha=77e8cc853f26`**; `LLAMA_NEMOCHONK_SPARSE_ATTN=0` restores the dense family anchor **`113 chars sha=08925572e725`**.  All-off census arm (`-lv 4`) prints **0** promoted census lines. |
| key-census suppress checks | `GGML_CUDA_MMB_ROUTED_RDNA4=0` -> no `MXFP4_EXPERT_CENSUS`; `LLAMA_NEMOCHONK_DERIVED_MASK=0` -> `sparse FA census ... mask=131.9 MiB derived=0`; `GGML_CUDA_GDN_CONV_FRONT_FUSE=0` -> `STEP6_CENSUS mode=4095`, no `conv_front_fused`; `LLAMA_NEMOCHONK_SPARSE_ATTN=0` -> no sparse FA census |

## Performance (shipping default, hipBLASLt enabled, `-b 8192 -ub 8192 --host-experts auto`)

| prompt | promoted default `llama-bench` (tok/s) | §22 WIP reference (tok/s) |
|---|---:|---:|
| 32K (`-r 2`) | **4588.58 ± 13.27** | 4511.5 |
| 64K (`-r 1`) | **3941.25 ± 0.00** | 3976.6 |
| 131K (`-r 1`) | **3216.28 ± 0.00** | 3302.0 |

The promoted default reproduces the §22 shipping-default throughput within the documented run-to-run spread
(32K is +1.7 % above §22 and +4.8 % above the pre-bit-12 STEP6=4095 reference 4379.7; the single-run 64K/131K
points are flat/noisy as recorded in §22 — the clean paired kernel profile there is 7362.1 -> 7164.4 ms,
-2.69 %, conv+front 586.3 -> 371.6 ms).

## Delivery checks

`scripts/validate-set.sh` **PASS** (strict 21/21 on a fresh tarball, tree `a597a4b88d...`, 4 allowed rung rows,
hub churn OK, credit 0 debt, numeric register 62 rows); `scripts/check-gen-docs.sh` **PASS**;
`scripts/check-credit.sh` **PASS**; `scripts/check-rung-file-sets.py` **PASS**; `scripts/check-block-syntax.py`
**73** unbalanced within ratchet 76 (was 74); `scripts/check-block-closure.py` **17** within ratchet 32
(9 at r655; the 8 added are pre-existing delivery-name inversions from the re-cut line-ownership shifts
(`GGML_ENV_STR` x2 in `0000`<-`0001`, `sched_pipe_choose_bufs` `0000`<-`0019`, `batch_has_pos_2d`
`0000`<-`0001`, `ggml_backend_dev_implements_kq_derived` `0000`<-`0013`,
`ggml_backend_dev_moe_cache_preflight` `0008`<-`0013`, `ggml_cuda_low_free_warn` `0012`<-`0015`), no new
NemoChonk symbol, ratchet NOT raised); `scripts/check-hub-header-churn.py` **OK** (5 hub headers with real code
changes; delivery-only declarations moved to `ggml-ext.h`); `scripts/check-numeric-policy.py` **OK** (62 rows);
`scripts/check-offline-tests.sh` **PASS** (`OFFLINE_TESTS=PASS`, 4 environment-exempt, 1 stale-cache refresh; see `WORKLOG.md` 261226.024); `test-backend-ops` selected arms noted in
`WORKLOG.md`; GPU journal clean on every gate.

## Remaining campaign work (OPEN)

The campaign is **not** archived: STEP 6 leftovers (`indexer cap_cols`/radix/sample, `ffn_act_f32` F32-store
elision, MoE output add `k_bin_bcast` epilogue, routed MXFP4/down dense geometry, attention, hc norm) and STEP 7
(long-context residency/prefetch, deep-context decode/MTP, final gate ladder) remain in
`archive/work/nemochonk-prefill/` (`README.md`, `HANDOVER.md`, `MEASUREMENTS.md` §23).  The WIP backups under
`archive/work/nemochonk-prefill/patches/` are historical campaign cuts now that the promoted code lives in the delivery;
the refuted arms (STEP 4 bits 2/3 and STEP 5 bit 1) stay recorded there and are not promoted.  Open points from
§21/§22 stand: the +580.8 MiB 299K compute-buffer growth from the conv+front alloc deps (arena 17502.6 MiB >
8225.3 MiB floor), the noisy 64K A/B, the 131K indexer candidate distribution, and the retained unreachable
STEP 4 dead code / stale campaign-era inline comments.
