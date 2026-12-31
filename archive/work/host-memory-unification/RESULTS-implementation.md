# Implementation results — unified host allocation scope (r712 provisional single-GPU; r715 final)

**Date:** 2026-12-31. **Box:** 1 x Radeon AI PRO R9700 (gfx1201), ROCm 10.2.0 (`/opt/rocm-10.2.0-gfx120X`), 93 GiB RAM, Linux only.
**Tree (provisional single-GPU fold):** fork `rdna-boosts` @ `3fbdec9e1` + campaign fold; provisional release `v20-96585a55b-r712`, derived tip `106b239fa`, tree `b7b3ceaf6bf9881bd1628cac883197fd42748e62`.
**Final integration (r715):** rebased onto r714 (`base` `96585a55b`, old tip `b45b1a552`) and folded into the same blocks; release `v20-96585a55b-r715`, derived tip `3119cddc6`, tree `b6599f4b591c2d27c4bbe70d8f13845c1e24967c`.  The single-GPU measurements below were taken on the provisional fold; the final tree's multi-GPU/APU validation and owed items are in `WORKLOG.md` 261231.020 and `INVARIANTS.md` r715.

## What landed

* `ggml/src/ggml-host-alloc.{h,cpp}` — the unified host-allocation scope (`PAGEABLE`, `LOCKED`,
  `DEVICE`, `DEVICE_RO`) with `GGML_HOST_ALLOC_DRIVER=1` (global diagnostic forcing the driver-pool
  arm), per-site `driver_pool`/`no_lock`/`defer_pin`/`growable`/`readonly`/`noreserve`/`one_address`
  modifiers, range registry (`find`, `is_device_accessible`), and real lock/unlock range helpers
  (`mlock` / `VirtualLock`). CUDA/HIP hooks install in `ggml_backend_cuda_reg()`.
* All census **M** sites migrated: `ROCm_Host` host buffer type + free (1.1, covering the loader ring,
  host tensors, `buf_output`, `state_stage_dev`, `buf_layer_inp`, `moe_cache_reader` slots), loader
  per-tensor staging (1.3; `LLAMA_LOAD_ANON_MLOCK` retired), KV stage mirror (3.3), KV pool mirror
  growable (3.4), host-expert pool deferred pin (4.1/4.2) and the remaining MoE cache rings/bounces
  (4.3–4.9), GTT expert store (5.7), CUDA staging/bounce/rings (2.1–2.8, 2.15), VMM stage/probe (3.2),
  KV spill-read probe (3.5), calibration probes (5.5/5.6), allreduce host mappings (5.1, both TUs),
  doorbell/census/MTP-greedy pages (5.2–5.4), lazy-reader arena (**LOCKED**, no registration, 1.6),
  `emb_scratch` (DEVICE, 1.10).
* Batch 4b: file-backed `moe_cache_pins` registration resolved — `ggml_backend_cuda_register_host_buffer`
  is a real mlock/VirtualLock pin through `ggml_host_alloc_lock_range` (no file-backed
  `cudaHostRegister`; rocm-systems #14771), unregister releases by recorded range. Range probe:
  `VmLck 0 -> 4096 kB -> 0` for a 4 MiB file-backed mapping (`results/u1/batch4b-lock-range-probe.txt`).
* Batch 6/U7: D2H destination-shape policy (`get_tensor_async` and tight/per-row `rows_to_host`):
  unified device-accessible destination direct; pageable destination bounced synchronously through the
  unified pin chunk. `set_tensor_async` stages non-ring-eligible pageable sources (and ring fallbacks)
  through the pin chunk at issue; `ggml_backend_i.set_tensor_async_snapshots` lets the scheduler skip
  the split-backend drain for snapshot-at-issue copies (CUDA implementation; NULL stays conservative).
* Batch 8/U6: `scripts/check-host-alloc.py` (wired into `scripts/validate-set.sh`): scans the CUDA/HIP
  backend and llama host paths for raw host primitives; explicit allowlist for the allocator itself,
  `batch-copy.cu` non-HIP helper, file-backed `llama-mmap`/`llama-kv-cache` mappings, VMM host spill,
  and line markers for the CUDA hooks. Current scan: 571 files, clean.

## U1/U2 deciding gate (all PASS)

* §S3.9 `--load-mode` matrix (Qwen3.8-27B UD-Q4_K_XL, 63 015-token prose12, `--kv-window 8192`,
  `-n 64`, seed 42, one arm at a time, 2 runs each): `auto`, `mmap`, `mmap+mlock`, `buffered`, `mlock`,
  `none`, `dio` all read **24.7 t/s** both runs (within 2 %), same text
  `246 chars sha=b9fb42a81e6f` (current tree's identity hash; the r419 `d9ab…` hash is not this base's).
  Logs: `results/u1/matrix.txt`.
* `overlap.py` decode window (`-n 8`): `-lm none` **86.6 %** copy hidden, `-lm mmap` **86.5 %** (vs
  62.7 % pre-S3.9); copy/kernel busy equal. `results/u1/overlap-none.txt`, `overlap-mmap.txt`.
* Load wall-time (17.5 GB read, `-lv 4`, warm page cache): `-lm none` unified 0.663/0.665/0.702 s vs
  driver pool (`GGML_HOST_ALLOC_DRIVER=1`) 0.720/0.744/0.788/0.833 s vs `-lm mmap` 2.638/2.678 s
  (`results/u1/loadtime.txt`).
* Same-seed greedy text identity across all 14 matrix arms.

## Gates on the final tree

| gate | result |
|---|---|
| `validate-set.sh` | PASS — strict 21/21, tree match, whitespace OK, closure 17 (ratchet 32), block syntax 73 (ratchet 76), rung 0 unexplained/0 moved/1 new env, hub churn code-only (2 headers), credit OK, numeric register 110 rows, host-alloc scan clean |
| `check-shlib-symbols.sh` | 16/16 (`all`); 16/16 (`GGML_HIP_NO_VMM=ON GGML_HIP_RCCL=OFF` alt build `build-rocm-alt`) |
| `check-windows-portability.sh` / `check-system-headers.py` / `check-macro-brace-init.py` | clean on the folded tree |
| `gate-prefill-logits.sh` canonical | PASS 0.000017 / 99.922 % |
| `gate-prefill-logits.sh` host-expert (Qwen4 GSQ Q4_K_S `-ncmoe 40 -lme mirror`) | PASS 0.000076 / 99.609 %; `-lm mmap+mlock` PASS 0.000076 / 99.609 % |
| `gate-prefill-logits.sh --ab "LLAMA_KV_STAGE=0" --extra "--kv-window 256"` | PASS 0.000000 / 100.000 % |
| `gate-state-pipe.sh` | PASS (all arms, 5/5 cycles) |
| `gate-embeddings.sh` | PASS 4/4 |
| `gate-host-pool.sh` | PASS **64/64** (`156 chars sha=83d058e8af9c`) |
| `gate-host-expert-text.sh` | PASS 3/3 (`337 chars sha=bed4f0c88454`) |
| `gate-kv-residency.sh` | window/stage/sstale/restore/single-GPU pool arms PASS; **4 multi-device FAILs are box-limited** (single R9700 → 1 device, wants 2 counter blocks) — owed on multi-GPU box |
| `gate-moe-residency-repro.sh` | PASS (8/8 claim, 4/4 rows-host, pressure/trigger, census) |
| `gate-moe-cache-cli.sh --no-prefix` | single-device arms PASS; **2 multi-device FAILs box-limited** (1 device); F0 skipped (no `PREFIX_BIN` in cache) |
| `gate-graph-replay-width.sh` | PASS |
| `gate-host-read-transport.sh` | PASS 33/33 (including mlock-hole/nohole) |
| `gate-ple-advise-once.sh` (Qwen4 Q4_K_M) | PASS 13/13 |
| `gate-mtp-dev-rows.sh` | PASS |
| `gate-mtp-hnorm.sh` (Qwen4 Q4_K_M) | PASS |
| `gate-qsa-multiseq-purity.sh` (Qwen4 Q4_K_M) | PASS 21/21 |
| `gate-host-read` / lazy reader | `--lazy-mode on --lazy-size 1024` vs `off` same text `181 chars sha=330a69ed41bd`; census `unified PLE manager active … pinned`, 0 errors |
| Batch 4b text (`-lm auto` vs `-lm mmap+mlock`, Flash-Next IQ4_NL `-ncmoe 47`) | both `337 chars sha=bed4f0c88454` |
| Batch 6 rate pair (`llama-bench -ncmoe 8`, Qwen3.6-35B-A3B Q4_K_M) | pp512 ~4.0–5.2k t/s, tg64 ~91–100 t/s (noisy short arm; regression guard only); `llama-batched-bench -npl 1,4,8` rc 0 (TG 92.2/293.3/421.9 t/s; PP 2495/5150/5289 t/s) |

## Findings / owed

* **Single-GPU box limits (addressed at r715):** `gate-kv-residency.sh` multi-device pool arms and
  `gate-moe-cache-cli.sh` 2/3-device arms PASS on the 3-GPU box; allreduce multi-device
  `gate-prefill-logits.sh --device 0,1,2 --sm tensor` PASSES 0.000000 / 100.000 %; `gate-uma-experts.sh --quick --no-ram`
  PASSES 55/0 on gfx1151 (`halo`).  Windows validation (driver-pool fallback) remains owed on a Windows box.
* `gate-moe-cache-cli.sh` F0 skipped: pre-fix `PREFIX_BIN` (`~/.cache/rdna-boosts/pre-fix-r506/llama-cli`)
  is absent on this box.
* File-backed `moe_cache_pins` path is dormant under the CLI since r507 (`cparams.moe_cache_size` is 0);
  the replacement is exercised by the range-lock probe and the `-lm` text/KLD arms; C-API reachability
  retains the real pin.
* The provisional `v20-96585a55b-r712` fold was never tagged/pushed; the final `v20-96585a55b-r715` integration and validation are recorded in `WORKLOG.md` 261231.020 (release actions in the following r715 entry).
