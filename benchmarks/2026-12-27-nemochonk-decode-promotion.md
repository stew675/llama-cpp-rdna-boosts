# 2026-12-27 — NemoChonk decode-width fused lightning indexer + sparse attention and the covering host-pool partial repair (r667)

**`WORKLOG.md` 261227.020** + [`archive/work/nemochonk-prefill/MEASUREMENTS.md`](../archive/work/nemochonk-prefill/MEASUREMENTS.md)
§30-§32.  Delivery `v20-9c6a37dab-r667`, base `9c6a37dab`, tree
`f4411e9b838023282f743e9da56e413d63f24a4a`, derived tip `65e5a193c`.  Two default-on promotions from the NemoChonk
campaign, both in existing blocks (no block added or renumbered):

- **A. Covering host-pool partial repair** — blocks `0008` + `0012` (`MOE_HOST_POOL_PARTIAL_REPAIR`, default 1,
  `=0` restores the pre-async cold map; `exact` row `r667-host-pool-partial-repair`).  A partial covering host pool
  (`-lme mirror` / `--host-experts pool`, device arena `slots < n_experts`) now takes the sub-mirror current-routing
  miss/repair path, and `devremap_prep_locked()` leaves non-resident map entries at `-1` instead of seeding the
  pool's cold ids.
- **B. Decode-width fused lightning indexer + `kv_rows` sparse decode attention** — blocks `0010` + `0012`
  (`LLAMA_NEMOCHONK_DECODE_INDEXER`, `LLAMA_NEMOCHONK_DECODE_SPARSE`, both default 1).  `tokens <= 7` runs a
  warp-cooperative fused indexer (sample / filter / parallel merge / sorted ballot select; `exact` row
  `r667-nemochonk-decode-indexer`); `n_tokens <= 8` routes the sparse top-k attention through the existing
  `kv_rows` + compact-mask form (family switch, `r667-nemochonk-decode-sparse`, `GREEDY-PURITY.md` §133) and skips
  the 2048-element rows argsort when the fused select already emitted ascending rows.

## Box and pinned state

One Radeon AI PRO R9700 (`gfx1201`, 32 GiB), ROCm 10.2, idle box.  One GPU job at a time,
`HIP_VISIBLE_DEVICES=0`, `timeout` on every arm.  Text/hash arms carry no `-lv` (`-lv 4` only for census arms).
Pinned text arms: `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`.  Production timing arms: `MOE_EXPERT_HEATMAP=load`
(no ROCBLAS pin).  Models: `/llm/models/NemoChonk/Nano-95B-A7B-Preview/{Q4_K_XL,MXFP4,Q8_K_XL}/` plus the
`Q4_K_XL/mtp-...-Q8_0.gguf` draft; prompts `archive/work/nemochonk-prefill/prompts/prompt-{8192,131072}.txt`.

## Numeric / exactness evidence (all on the r667 tree, build `65e5a193c`)

| check | command (abridged) | result |
|---|---|---|
| A exact | `gate-prefill-logits.sh --record --ab "MOE_HOST_POOL_PARTIAL_REPAIR=0" --family-switch` on NemoChonk Q8_K_XL `-ncmoe 40 -lme mirror`, `--kv q8_0 --ctx 8192 --chunks 1 --ub 8192 --control-ub 4096` | base PPL 6.5231, control PPL 6.5277; candidate **-0.000000 / 100.000 %**; same-kernel ub4096 control 0.000580 / 98.755 % |
| B indexer exact | `gate-prefill-logits.sh --record --ab "LLAMA_NEMOCHONK_DECODE_INDEXER=0"` on Q8_K_XL, `--kv q8_0 --ctx 4096 --chunks 1 --ub 1` (4096 scored tokens, `n_kv` past `top_k=2048`) | base PPL 7.2137; candidate **0.000000 / 100.000 %** |
| B sparse family switch | `gate-prefill-logits.sh --record --ab "LLAMA_NEMOCHONK_DECODE_SPARSE=0"` same ub=1 point | base PPL 7.2156; candidate **0.000509 / 98.876 %** (inside the 0.005 / 98.0 % absolute limits; no same-kernel ubatch control exists at ub=1 -- recorded beside the prefill family row `r656-nemochonk-sparse-attn` 0.000589 / 98.852 %) |
| canonical prefill | `gate-prefill-logits.sh` (Qwen3.8-27B Q8_0) | **0.000017 / 99.922 %** PASS (unchanged from r666) |
| op oracle | `archive/work/nemochonk-prefill/tools/indexer-topk-oracle.cpp` (+ r667 decode cases `random-qkw-q8_0-decode-{1,4,8}`) | **ALL PASS** |

## Text anchors (pinned, no `-lv`)

| arm | measured | anchor |
|---|---|---|
| Q4_K_XL 8K plain (`-n 20`) | `110 chars sha=c9756d944848` | preserved |
| Q8_K_XL 8K plain (`-n 20`) | `117 chars sha=77e8cc853f26` | preserved |
| Q4_K_XL short prompt plain (`-n 128`, `-lme mirror`) | `593 chars sha=6ef84c3c8334` | preserved; == `DECODE_INDEXER=0` == `DECODE_SPARSE=0` |
| MXFP4 short prompt MTP-3 (`-n 128`, `-lme mirror`) | `591 chars sha=bf979aeb58c4` | preserved |
| Q4_K_XL 131K `-n 64` pinned (`prompt-131072.txt`) | `329 chars sha=271c568b23d5` | preserved across default / noindexer / nospares / bothoff |
| Q4_K_XL 131K `-n 512` pinned plain | default `efaa7f631349` == noindexer; nospares `09e9ab7224e3` == bothoff | decode indexer exact; sparse switch reaches the arithmetic (near-tie flip) |
| Q4_K_XL 131K `-n 512` pinned MTP-3 | default `f493353e8e60` == noindexer; nospares `09e9ab7224e3` | same relation |

## Performance (pinned text arms; recorded with `-n 128` / `-n 512`, one fresh process per arm, sequential)

| pack / shape | arm | Gen t/s | text |
|---|---|---:|---|
| Q4_K_XL short prompt plain (`-lme mirror`, n=128) | default (A on) | 63.9 | `593 chars sha=6ef84c3c8334` |
| Q4_K_XL short prompt plain | `MOE_HOST_POOL_PARTIAL_REPAIR=0` | 62.6 | `593 chars sha=6ef84c3c8334` |
| Q4_K_XL short prompt MTP-3 | default (A on) | **79.3** | `593 chars sha=6ef84c3c8334` |
| Q4_K_XL short prompt MTP-3 | `MOE_HOST_POOL_PARTIAL_REPAIR=0` | 73.4 | `593 chars sha=6ef84c3c8334` |
| MXFP4 short prompt MTP-3 | default (A on) | 79.5 | `591 chars sha=bf979aeb58c4` |
| Q4_K_XL 131K `n=512` plain pinned | default (B on) | **57.2** | `efaa7f631349` |
| Q4_K_XL 131K `n=512` plain pinned | `DECODE_INDEXER=0` | 57.3 | `efaa7f631349` |
| Q4_K_XL 131K `n=512` plain pinned | `DECODE_SPARSE=0` | 51.8 | `09e9ab7224e3` |
| Q4_K_XL 131K `n=512` MTP-3 pinned | default (B on) | **63.4** | `f493353e8e60` |
| Q4_K_XL 131K `n=512` MTP-3 pinned | `DECODE_INDEXER=0` | 63.1 | `f493353e8e60` |
| Q4_K_XL 131K `n=512` MTP-3 pinned | `DECODE_SPARSE=0` | 52.3 | `09e9ab7224e3` |

So on the r667 tree B's sparse decode attention is **+10.4 %** plain and **+21 %** MTP-3 at 131K `n=512` (pinned),
and A's partial repair is **+8.0 %** MTP-3 on the short prompt (79.3 vs 73.4).  The campaign's production-default
table (`archive/work/nemochonk-prefill/MEASUREMENTS.md` §32.4: 131K plain 59.2 vs 54.9, 262K plain 56.4 vs 47.8, MTP-3 61.4 vs
42.1) was measured on r665 without A; the two are independent and combine cleanly (re-validated on r667 above).

## Mechanism censuses (non-vacuity)

- **A**: covering pool `-lv 4` `host pool layout (RESOLVED, first table): MIRROR 256/256 slots (100.0 % coverage)` and
  `device remap sub-mirror: submirror_hits=45 submirror_repairs=441 submirror_fallbacks=0 (..., enabled=1)` on
  Qwen4-35B-A3B IQ4_XS `-lme mirror --moe-cache-mib 576 -ncmoe 7`; `MOE_HOST_POOL_PARTIAL_REPAIR=0` prints no
  `device remap sub-mirror:` line; `pinned` / `pool` / `=0` greedy text identical (`16c01822b96f`).
- **B indexer**: `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1 GGML_CUDA_DISABLE_GRAPHS=1 -lv 4` on the 8K prompt + 16
  tokens: default logs `indexer-topk census: n_kv=8448 n_tokens=4` / `n_tokens=1` and `rows=8188 rows=4 rows=1`;
  `LLAMA_NEMOCHONK_DECODE_INDEXER=0` logs only the prefill `n_tokens=8188` line.
- **B sparse**: 131K `n=512` default != nospares and nospares == bothoff (the switch reaches the arithmetic).

## Gates and checks run on the r667 tree

`scripts/validate-set.sh` PASS (strict 21/21, tree `f4411e9b...`, rung reconciliation 0 unexplained / 0 new, closure 17
within ratchet 32, hub churn 0, credit 0 debt, numeric register 66 rows); `scripts/gate-moe-devremap-partial.sh`
**PASS** (25 checks incl. the new `pool-*` arms, `submirror_repairs=441`, one greedy hash `16c01822b96f`, journal
clean); `scripts/gate-nemochonk-decode.sh` (gate **91**, new) **PASS** (23 checks); `scripts/gate-host-pool.sh`,
`scripts/gate-moe-residency-repro.sh` PASS; `scripts/gate-prefill-logits.sh` canonical PASS; `scripts/check-shlib-symbols.sh`
16/16; `test-recurrent-state-depth`; cross-arch builds gfx1100 (`fingon`) and gfx1151 (`halo`).  Evidence ledger
rows recorded against tree `f4411e9b838023282f743e9da56e413d63f24a4a`.
