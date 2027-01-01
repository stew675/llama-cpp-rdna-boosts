# MEASUREMENTS — expert-bundles

This file is the campaign's scoreboard.  Every number names the box, tree, branch tip, command and arm.
Raw logs stay local; extracted numbers, commands and hashes are committed here.

## 0. Protocol

* Timing arms: idle box, never in parallel, at least 3 repetitions (use interleaved/A-B-B-A for comparisons).
* Text/hash arms: **no `-lv` at all**; census arms: **`-lv 4` separately** (never in the same arm).
* Fresh-process comparisons: pin `ROCBLAS_USE_HIPBLASLT=0` on both arms; do not add another ROCm to
  `LD_LIBRARY_PATH`.
* MoE arms: pin `MOE_EXPERT_HEATMAP=load` (and record the `.moe-heatmap` file hash) so residency prior is
  deterministic; label cold/warm page cache.
* Multi-device: pin `HIP_VISIBLE_DEVICES`; record device count and split mode (`-sm layer` / `-sm tensor`).
* Model geometry facts for `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4`:
  28 MoE layers, 56 expert tables (`ffn_up_exps`/`ffn_down_exps`), 512 experts/table, top-10, 1,671,168
  bytes (1.59375 MiB) per expert slice, 44.625 GiB expert set; no `ffn_gate_exps`; up and down are separate
  tensors ~855 MiB apart.  No-hit traffic per token = 892.5 MiB; 4-token verify unique experts/table ≈ 38.84
  (≈ 3.39 GiB if all miss).

## 1. Environment and tree (fill in every time it changes)

| field | value |
|---|---|
| date (local) | TBD |
| hostname / box | TBD |
| deliverable branch / tip | `wip/expert-bundles` / TBD |
| code branch / tip | `wip/expert-bundles` / TBD |
| `release.json` release / base / tree | TBD |
| `~/llama.cpp` HEAD / tree | TBD |
| GPU / driver / ROCm | TBD |
| RAM / CPU | TBD |
| model file(s) + sha256 | TBD |
| build | `~/bin/build-llama-rocm` rc TBD |

## 2. Baseline (Stage 0) — NemoChonk MXFP4

Command family (edit exact flags per arm and paste the full command in the log below):
`HIP_VISIBLE_DEVICES=... MOE_EXPERT_HEATMAP=load <env> ~/llama.cpp/build-rocm/bin/<tool> -m ... -ngl 99 -ncmoe 40 -lme mirror --load-mode dio -c ... -b ... -ub ... -fa auto --cache-type-k q8_0 --cache-type-v q8_0 ...`

| id | arm | exact command / settings | result | notes |
|---|---|---|---|---|
| B0 | tree/build | — | TBD | |
| B1a | prefill pp512 | TBD | TBD tok/s | |
| B1b | prefill pp2048 | TBD | TBD tok/s | |
| B1c | prefill pp8192 | TBD | TBD tok/s | |
| B2 | decode plain (`-n 128`) | TBD | TBD tok/s | 3 reps, spread TBD |
| B3 | decode MTP-3 | TBD | TBD tok/s, acceptance TBD | text hash TBD |
| B4 | server-shaped (full runme) | TBD | prompt/gen TBD, hit TBD | |
| B5 | greedy text hashes | TBD | plain TBD / MTP-3 TBD / HEATMAP=load TBD | `extract-generated.py` |
| B6 | prefill-logit base | `gate-prefill-logits.sh --record` | TBD | base PPL / ROCm line TBD |
| B7 | `-lv 4` census | TBD | sizing/hits/fills/spans/waves/dedup/host-pool lines | separate run |
| B8 | routing trace | `MOE_EXPERT_TRACE=/tmp/nemochonk.trace` | TBD | arm shape TBD, analyzer results TBD |

## 3. Stage 1 — existing-knob A/Bs and trace analysis

| arm | baseline | knob / value | prefill | decode plain | decode MTP-3 | text hash | notes |
|---|---|---|---|---|---|---|---|
| dedup | TBD | `MOE_EXPERT_CACHE_DEDUP=1` | TBD | TBD | TBD | TBD | |
| pool sizing | TBD | `MOE_HOST_POOL_SIZING=1` | TBD | TBD | TBD | TBD | host-pool shape |
| arena sizing | TBD | `MOE_EXPERT_CACHE_SIZING=0` | TBD | TBD | TBD | TBD | |
| CPU pool (opt-in, numeric caveat) | TBD | `MOE_CPU_MISS_POOL=auto` | TBD | TBD | TBD | TBD | do not default-on |
| arena/lme sweep | TBD | values: TBD | TBD | TBD | TBD | TBD | |

Trace analysis (Stage 1):
* unique experts per table per token / per 4-token verify: TBD
* adjacent-ID runs among decode misses: TBD
* per-expert row-count distribution: TBD
* up/down residency divergence under current tables: TBD

## 4. Later stages — A/B ledger

| stage / session | tree | change | baseline (prefill / decode / MTP) | candidate (prefill / decode / MTP) | text / KLD | verdict |
|---|---|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 5. Session log

| date | session | stage/step | code tip | tree | outcome / backup manifest |
|---|---|---|---|---|---|
| 2027-01-01 | session 0 | campaign seeded; branches + plan + backup tooling | no code change | `wip/expert-bundles` @ setup commit | docs pushed; baseline next |
