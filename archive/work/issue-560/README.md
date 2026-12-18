# Issue #560 — shared draft compute buffers must not pin a second narrow-2 region

**Status: RESOLVED at r560 (2026-12-18), block `0000`.**

## Symptom

On r551+ a `draft-mtp` server on Qwen3.8-Flash-Next with a host-expert MoE tier pinned a 3.06 GiB
`narrow-2` region taken from the MoE expert arena (r545 pinned 0.75 GiB in unmapped VA spare), shrinking the
arena from about 14.2 GiB to 12.3 GiB and slowing decode by about 12-14 %.  The reporter guessed the draft
compute was being sized at the target's `-ub 8192`; the actual trigger was upstream HOP-11's shared
draft/target compute buffers (`d316259b1`, active by default in r551+).

## Root cause

In `src/llama-context.cpp` (block `0000`), the delivery's narrow-2 path treated every context with
`cparams.ctx_other != nullptr` as a draft that owns a separate compute buffer:

* `graph_reserve()`, `prepare_ubatch()` and the post-reserve `slab_narrow2_floor()` call all keyed on
  `cparams.ctx_other != nullptr`.
* With HOP-11 sharing enabled, the draft context is a child scheduler (`sched_child`): it allocates in the
  target's shared compute-buffer pool, so `backend_buf_exp_size` is the PARENT's wide prefill size, not the
  draft's own graph size.  `sched_reserve()` then pinned narrow-2 from that shared size (3.06 GiB at the
  reporter's `-ub 8192` shape), evicted 1172 MiB of arena tables, and capped the arena at 12.50 GiB.
* The draft never needed a narrow-2 region in this configuration: its graph is allocated in the target's
  shared pool, ordered by the shared scheduler's sync family.  Narrow-2 remains needed only when sharing is
  disabled or refused and the draft owns a separate compute buffer.

## Fix

`src/llama-context.cpp` (block `0000`):

* `sched_reserve()`'s narrow-2 floor re-affirm now requires `!sched_child`; a shared draft does not pin a
  narrow-2 region from the parent's buffer size.
* `graph_reserve()` and `prepare_ubatch()`'s draft narrow-2 routing (and the alt-scheduler plain bypass)
  likewise require `!sched_child`.  An unshared draft (`LLAMA_SHARE_COMPUTE_BUFFERS=0` or a refused share)
  keeps the previous narrow-2 behaviour unchanged.

No new environment variable and no block added, renumbered or removed.

## Reproduction and measurement (gfx1201, local R9700, ROCm 10.2)

Reporter's server shape, local IQ4_XS file:
`HIP_VISIBLE_DEVICES=0 GGML_CUDA_SLAB_HEADROOM_MIB=2048 ROCBLAS_USE_HIPBLASLT=1 GPU_MAX_HW_QUEUES=2`,
`llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf --fit off -ngl all --n-cpu-moe 47
--host-experts pool --load-mode auto --lazy-mode on --override-tensor 'per_layer_token_embd.*=CPU'
-c 262144 -np 2 --kv-unified -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -t 16 --cache-ram 0
--mmproj mmproj-BF16.gguf --no-mmproj-offload --spec-draft-model
mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf --spec-type draft-mtp --spec-draft-n-max 3`.

| arm | narrow-2 | arena after MTP init | arena after first 400-token request | tg t/s (400 tok) |
|---|---:|---:|---:|---:|
| pre-fix (r559 tree) | 3.06 GiB pinned `[15.56, 18.62]`, 1172 MiB evicted | 12399.1 MiB | 12265.9 MiB | 43.09 |
| fixed (r560 tree) | none (shared pool) | 13555.2 MiB | 13407.6 MiB | 47.87 |

The 400-token greedy response is byte-identical across the arms (`1277 chars sha256[:16] 2a4844a9c5299932`,
draft acceptance `0.64059`, `262/409`).  Fix vs pre-fix decode is `47.87 vs 43.09 t/s` (+11.1 %), matching
the reported regression direction.  With `LLAMA_SHARE_COMPUTE_BUFFERS=0` (unshared control) the r559 and r560
trees both retain a small narrow-2 region in unmapped VA spare (0.50 GiB at ctx 32768), with no arena eviction.

## Verification

* `scripts/validate-set.sh`: PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet,
  credit clean, rung 0 unexplained / 0 new).
* `scripts/gate-prefill-logits.sh` canonical: **0.000017 / 99.922 % PASS**.
* `scripts/gate-mtp-dev-rows.sh`: PASS (`ef279d67a708`, acceptance `84/126`).
* `scripts/gate-moe-residency-repro.sh --quick`: PASS (4/4 claim, rows-host, pressure and trigger all
  `86b796d314e3`).
* `scripts/gate-mtp-hnorm.sh`: PASS (one text `b5a372227fa8`, acceptance 0.71076 vs 0.69623).
* `scripts/gate-spec-purity.sh`: PASS (both caches, 3-device `-sm tensor`, width probe 0 diff).
* `scripts/check-shlib-symbols.sh`: 16/16; `scripts/check-gen-docs.sh`: OK; `scripts/check-gpu-faults.sh`: clean.
* Remote builds on `fingon` (gfx1100) and `halo` (gfx1151): clean `all` build of the r560 tree
  `8af158fa5302c9d23fe19d9f2d252fb26d99d6b7`; `Qwen3.6-35B-A3B-Q8_0` with `-ncmoe 24` + `draft-mtp` exits 0
  with no narrow-2 line in either log.

Raw logs: `logs/`.  Record: `WORKLOG.md` 261218.014; `INVARIANTS.md` r560; `patches/README.md` 261218.014;
`benchmarks/2026-12-18-issue-560-draft-shared-compute.md`.
