# RESOLUTION — `nemochonk-followup` promoted and archived (2026-12-28, r686)

**Status: CLOSED and ARCHIVED (2026-12-28, `v20-96585a55b-r686`).**  The maintainer approved squashing and
promoting all seven WIP patches (`patches/0001`-`0007`) and archiving the campaign.  The campaign directory moved
whole from `wip/nemochonk-followup/` to `archive/work/nemochonk-followup/` (no stub left in `wip/`); this
directory is the preserved record (measurements, profiles, prompts, tools, plan, handover, WIP backup patches).

**What shipped (r686, blocks `0007`/`0011`/`0012`/`0016`, no block added/renumbered, no CLI option changed).**
The seven exact W2 prefill micro-optimisations were folded into the existing layer blocks with
`scripts/fold-into-blocks.py` against the r685 delivery chain (`96585a55b..618f3e75a`):

* **0007** `ggml/src/ggml-cuda/top-k.cu` — coalesced warp-block `top_k_filter_sample` with 4x correlated margin
  (`GGML_CUDA_TOP_K_FILTER_COALESCED=0`), 8-blocks/row gather grid (`GGML_CUDA_TOP_K_FILTER_BLOCKS=64`),
  aligned float4 gather (`GGML_CUDA_TOP_K_FILTER_GATHER_VEC=0`); censuses `GGML_CUDA_TOP_K_FILTER_CENSUS`.
* **0007** `ggml/src/ggml-cuda/concat.cu` — 16-byte `uint4` fast paths for contiguous 4-byte-element `concat_cont`
  dim0/dim1 (`GGML_CUDA_CONCAT_CONT_VEC=0`), census `GGML_CUDA_CONCAT_CONT_CENSUS`.
* **0007** `ggml/src/ggml-cuda/unary.cu`/`unary.cuh` — `ffn_act_f32_kernel` F32-store elision when the BF16
  producer copy serves the only reader (existing `GGML_CUDA_FFN_ACT_BF16_PRODUCER`, extended; census
  `NEMOCHONK_STEP6 ffn_act_bf16_elide_f32 k=` under `LLAMA_NEMOCHONK_STEP6_CENSUS=1`).
* **0011** `ggml/src/ggml-cuda/mm.cuh` + **0012** `mm.cu` — `ggml_cuda_mul_mat_uses_bf16_src1_cache()` predicate
  mirroring the dispatch to `ggml_cuda_mul_mat_cublas` with compute type BF16 (false on the r685 MMB BF16 dense
  path taken under `ROCBLAS_USE_HIPBLASLT=0`).
* **0012** `src/models/nemochonk.cpp` — balanced pairwise concat tree for the dense-parts indexer part lists
  (`LLAMA_NEMOCHONK_INDEXER_CONCAT_TREE=0` restores the linear chain; `LLAMA_NC_TP_CENSUS=1` prints `NemoChonk
  indexer concat: tree=<0|1> parts=<N>`).
* **0012** `ggml/src/ggml-cuda/norm.cu` — `nmx_hc_read_norm_prefill_f32` F32-store elision when every consumer of
  the MUL is a `MUL_MAT` served by the BF16 `bf16_src1_cache` (`GGML_CUDA_HC_NORM_BF16_ELIDE_F32=0` restores it;
  census `elide_f32=` under `LLAMA_NEMOCHONK_STEP6_CENSUS=1`).
* **0016** `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` — the `ffn_act_f32` elision decision + census.

Two census dedup bugs found in flight were fixed in the promotion fold (not in the archived backup patches): the
concat-tree and ffn-act-elide one-shot `static bool logged` censuses were consumed by the `--fit` probe's graph
build, so the delivered code keys them on the changed shape (`tokens`/`parts`/`tree`, `k`).

**Measurements (`MEASUREMENTS.md` §9).**  Top-k filter trio 1270.6 -> 913.4 ms @131K (-28 %, -357 ms), 117.9 ->
95.2 ms @32K (-19 %); indexer `concat_cont<u32,1>` 62.4 -> 22.7 ms @32K (-64 %), 255.2 -> ~87 ms @131K (-66 %);
HC norm 541.7 -> 498.1 ms @32K (-8.0 %), 2181.6 -> 1981.1 ms @131K (-9.2 %); 6B `ffn_act_f32` 86.6 -> 62.0 ms
@32K, 345.9 -> 240.7 ms @131K; paired `llama-bench` A/B (production shape, `MOE_EXPERT_HEATMAP=load`, no
hipBLASLt pin; on = 0001-0007, off = all switches off): pp32768 +3.14 % / +2.77 % (two pairs), pp131072 +3.16 %.
All exact: ctx 16384 q8_0 1 GPU pinned vs the three top-k switches off **0.000000 / 100.000 %** (base PPL 3.6965,
identical logits sha256 `70f4b7f5cf15edc5d7a3f215780b16864d5454e4a43ae0b8960e22ddc95bbf72`), vs all seven W2
switches off **0.000000 / 100.000 %** (same sha256), vs `GGML_CUDA_TOP_K_FILTER=0` **0.000000 / 100.000 %**;
pinned 32K/131K Q8_K_XL anchors default == all-off (`a72574d9fb01` / `8b1fde871b3a`).

**Gates (final tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`, derived tip `8ae973615`, release
`v20-96585a55b-r686`).**  `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK,
closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 8 new envs, hub churn 2 code
headers, credit 66 handles / 262 rows / 0 debt, numeric 81 rows); `check-credit.sh` PASS; `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; `gate-nemochonk-decode.sh` (gate 91) PASS; `gate-nemochonk-prefill.sh` (gate 93)
PASS on the 1-GPU host -- single-GPU census arms, the new W2 censuses (`top_k_filter sample coalesced=1 blocks=8
gather_vec=1` vs off `0/64/0`; `indexer concat tree=1 parts=16` vs off `tree=0`; `concat_cont vec dim=0/1 elem=4`
vs off absent; unpinned `elide_f32=256` of `write_read_norm=284 read_norm=116 bf16_writes=400` and
`ffn_act_bf16_elide_f32` fired, both 0/absent under the switches), and the 1-GPU KLD points (`kld-0001-topk`
0.000000/100.000 %, `kld-w2-all-off` 0.000000/100.000 %, `kld-0007-q8-indexer` 0.001197/98.095 %);
`gate-prefill-logits.sh` PASS (canonical 0.000017 / 99.922 %, decode-width `--ub 1` 0.000518 / 98.925 %, three exact
points 0.000000 / 100.000 %); `gate-host-pool.sh` 64/64 (`83d058e8af9c`); `gate-moe-residency-repro.sh` PASS
(one text `86b796d314e3`); `gate-moe-devremap-partial.sh` PASS 25 checks (`16c01822b96f`); coherence Qwen3.5-4B
Q8_0 `111 chars sha=7e6229b260f6` (1 GPU `-sm layer`); GPU journals clean.  Evidence recorded in
`~/.cache/rdna-boosts/evidence/018ea339f5ad3ca5cbe64a345e356daf2dcb45a5/`.

**Open findings / limitations.**  `gate-nemochonk-prefill.sh`'s 2-device tensor-split arms (`-sm tensor`, count 3
census arms + 5 KLD points) could not run on `radix`: this box has one visible R9700 (`HIP_VISIBLE_DEVICES=0,1`
enumerates one ROCm device), so the gate now prints `SKIP` with the device count and passes the 1-GPU arms/KLD; the
2-device arms remain owed on a 2-GPU box.  Cross-arch builds/coherence: `fingon` (gfx1100) and `halo` (gfx1151) whole-set builds rc 0 at tree
`018ea339`; coherence `fingon` Qwen3.5-9B Q8_0 n24 `116 chars sha=0fcee4c7c9cb` default == all-off and `halo`
Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` default == all-off.  MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU `-n 3000` bf16 KV `draft-mtp n3` vs `none`) `none == draft-mtp` on all four
axes (R `87870767ff66`, P `10f14bdc5bbc`, C `46a0796cda57`, K `b99f18798b64`), prose `-lv 4` draft acceptance
0.75980; `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` default vs all-off flat within noise (TG
29.69/106.42/170.20 vs 30.30/108.44/171.00 t/s).  No new `TODO.md` item was filed; the remaining structural leads (FA sparse ~11 %, GDN scan
3.7 %, routed MXFP4 tail 1.6 %, router F32 1.6 %; decode at HBM roofline; FP4-L2..L6 unmeasured) are recorded here
and in `MEASUREMENTS.md` §9 and `FP4-LEADS.md`, not as open campaign work.

**Records.**  `WORKLOG.md` 261228.035 + 261229.001, `INVARIANTS.md` r686, `GREEDY-PURITY.md` §142, `patches/README.md`
261228.035, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §77, `scripts/numeric-defaults.tsv` rows
`r686-nemochonk-topk-filter-tuning` / `r686-nemochonk-concat-hc-ffn-elide`, `wip/CAMPAIGNS.md` archive banner.
Archived backup patches remain under `patches/` here as the historical WIP state (r684-based); the delivered code
is the r686 folded patch set.
