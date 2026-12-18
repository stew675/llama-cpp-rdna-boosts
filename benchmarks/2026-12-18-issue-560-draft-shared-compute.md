# r560 — issue #560: shared draft compute buffers must not pin narrow-2 from the target's size

Date: 2026-12-18 (r560, tree `8af158fa5302c9d23fe19d9f2d252fb26d99d6b7`, derived tip `7cb3a4b40`).
Block: `0000` (`src/llama-context.cpp`).
Reported by @DanoPTT in issue #560.

## Finding and fix

The r551+ HOP-11 shared draft/target compute-buffer path makes the draft context a child scheduler
(`sched_child`).  The delivery's narrow-2 logic still treated every `cparams.ctx_other != nullptr` context as
an unshared draft and pinned narrow-2 from `backend_buf_exp_size`, which is the parent's shared wide buffer
size.  On the reporter's `-ub 8192` Flash-Next host-expert shape that pinned 3.06 GiB at the top of the slab,
evicted arena tables and shrank the arena by about 1.2 GiB.

r560 gates the narrow-2 floor and routing on `!sched_child`: a shared draft uses the parent's shared compute
pool and pins no narrow-2 region; an unshared draft (sharing disabled or refused) keeps the old narrow-2
behaviour.  No environment variable and no block-number change.

## Baseline vs fixed (gfx1201, local R9700, ROCm 10.2)

Model: `/llm/models/Qwen3.8/Flash-Next/IQ4_XS` UD-IQ4_XS + `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`,
`--mmproj mmproj-BF16.gguf --no-mmproj-offload`, reporter server options (`-c 262144 -np 2 --kv-unified
-ncmoe 47 --host-experts pool -b 8192 -ub 8192 --spec-type draft-mtp --spec-draft-n-max 3`, q8_0 KV,
`GGML_CUDA_SLAB_HEADROOM_MIB=2048`, `ROCBLAS_USE_HIPBLASLT=1`, `GPU_MAX_HW_QUEUES=2`).  Greedy 400-token
`/v1/chat/completions` request (`temperature 0`, `seed 1`), one fresh process per arm.

| arm | narrow-2 pin | arena after MTP init | arena after request | decode t/s |
|---|---:|---:|---:|---:|
| pre-fix r559 tree | 3.06 GiB `[15.56, 18.62]`, 1172 MiB evicted | 12399.1 MiB | 12265.9 MiB | 43.09 |
| fixed r560 tree | none (parent shared pool) | 13555.2 MiB | 13407.6 MiB | 47.87 |

Fixed vs pre-fix decode: **+11.1 %** (`47.87` vs `43.09` t/s).  Greedy text is byte-identical across the
arms: `1277 chars sha256[:16] 2a4844a9c5299932`, draft acceptance `0.64059` (`262/409`).

Unshared control (`LLAMA_SHARE_COMPUTE_BUFFERS=0`): both trees keep a small narrow-2 region in unmapped VA
spare (0.50 GiB at `-c 32768`), with no arena eviction.

## Oracles and delivery checks

* `scripts/validate-set.sh`: PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet,
  credit clean, rung 0 unexplained / 0 new).
* `scripts/gate-prefill-logits.sh`: canonical **0.000017 / 99.922 % PASS**.
* `scripts/gate-mtp-dev-rows.sh`: PASS (`ef279d67a708`, acceptance `84/126`).
* `scripts/gate-moe-residency-repro.sh --quick`: PASS (all arms `86b796d314e3`).
* `scripts/gate-mtp-hnorm.sh`: PASS (`b5a372227fa8`, acceptance 0.71076/0.69623).
* `scripts/gate-spec-purity.sh`: PASS (both caches, 3-device `-sm tensor`, width probe 0 diff).
* `scripts/check-shlib-symbols.sh` 16/16; `scripts/check-gen-docs.sh` OK; `scripts/check-gpu-faults.sh` clean.
* Remote `all` builds on gfx1100 (`fingon`) and gfx1151 (`halo`) both rc 0 on tree
  `8af158fa5302c9d23fe19d9f2d252fb26d99d6b7`; Qwen3.6-35B-A3B Q8_0 `-ncmoe 24` + `draft-mtp` exits 0 with no
  narrow-2 pin on either.

Raw logs: `archive/work/issue-560/logs/`.  Record: `WORKLOG.md` 261218.014; `INVARIANTS.md` r560;
`patches/README.md` 261218.014; `DIAGNOSTIC.md` §1.3.
