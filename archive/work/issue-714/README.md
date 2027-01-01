# issue #714 — r715 host-allocation fallback leaves DEVICE buffers unpinned when `mlock` fails

**Status: LANDED in r726 (`v20-2836c22f3-r726`, block `0001`, tree `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`), archived from `wip/issue-714/`.**  The proposed patch was adapted to the post-rebase tree: `ggml/src/ggml-host-alloc.{cpp,h}` preflight a finite `RLIMIT_MEMLOCK` for non-growable DEVICE/DEVICE_RO allocations and choose the driver pinned pool up front; a fixed mapping that still cannot lock retries through the driver pool; the deferred-pin path returns false instead of serving an unlocked device-accessible range; CPU-only LOCKED allocations and growable reservations keep the best-effort unlocked arm.  Gate 98 `scripts/gate-host-alloc-mlock.sh` pins the behaviour.  The original diagnosis and measurements below are retained.

Issue: <https://github.com/stew675/llama-cpp-rdna-boosts/issues/714>

## Summary

The reporter compares `v20-96585a55b-r703` with `v20-96585a55b-r722` (gfx1101, 16 GiB, Qwen4-35B-A3B
GSQ-RCO-IQ3_XXS, `-lme auto`, `--lazy-mode on`, q4_0 KV) and sees prefill `cpu_sys` rise 2.0–4.5× while
GPU busy time and decode throughput stay flat. Their strace diff shows two new-in-r722 syscall families:

* `mlock`: 0 → 171 calls, **33 of them failing**; `munlock`: 0 → 135
* `sched_yield`: 153 → 12,422

The `mlock`/`munlock` pair is the r715 unified host allocator (`ggml/src/ggml-host-alloc.cpp`). Its POSIX
`DEVICE`/`DEVICE_RO` scope is `mmap + mlock + HostRegister`; when `mlock` fails it logs a warning and
**continues with the `HostRegister` only** (the warning itself says a registered range alone is not a pin).
The comment in the same file records that rocm-systems #14771 measured this: on ROCm a registered userptr
range is not a pin.

A default Linux `RLIMIT_MEMLOCK` (often 64 KiB–8 MiB, and lower than the reporter's 970 MiB `ROCm_Host`
buffer) makes those `mlock` calls fail. Pre-r715 the same buffers were allocated with `cudaMallocHost` /
`cudaHostAlloc` (the driver pinned pool), which is a real pin and is not subject to `RLIMIT_MEMLOCK`. r715
therefore turned the 970 MiB host `token_embd` buffer and the 2.5 GiB host-expert pool into reclaimable
userptr-backed ranges whenever `RLIMIT_MEMLOCK` is finite. On a memory-tight box the prefill reads of those
host buffers re-fault/revalidate pages; that cost is CPU system time proportional to the prompt tokens, and
the host wait loops spin harder (`sched_yield`). With `ulimit -l unlimited` (the maintainer box used for the
r715 validation) the `mlock` succeeds and the defect is masked.

## Root cause in code

`ggml/src/ggml-host-alloc.cpp` (block `0001`, introduced by r715):

* `lock_extent()` treated an `mlock()` failure as a warning and returned; `map_new_extent()` then registered
  the unlocked range (`HostRegister`) and marked the allocation pinned.
* `ggml_host_alloc_pin()` (the deferred-pin path used by the host-expert pool) did the same.
* `ggml_host_alloc_new()` had no fallback to the backend's driver pinned pool when the POSIX lock failed.

The failure is silent at the API level: callers get a "pinned" `ggml_host_alloc` whose pages are not
actually pinned.

## Fix

`issue-714-host-alloc-mlock-fallback.patch` (against the r722 tree, one file):

1. Add `posix_mlock_limit_insufficient()`: checks the process's finite `RLIMIT_MEMLOCK` against the current
   `VmLck` (Linux `/proc/self/status`) plus the requested allocation. Non-growable `DEVICE`/`DEVICE_RO`
   allocations that cannot be locked by the limit choose the driver pinned pool up front instead of the
   POSIX mmap shape.
2. `lock_extent()` now reports success/failure. For a fixed device-accessible mapping, an `mlock` failure
   fails `map_new_extent()`; `ggml_host_alloc_new()` retries the allocation with the driver pinned pool
   (`desc.driver_pool = true`) rather than keeping an unlocked `HostRegister` range. `ggml_host_alloc_pin()`
   returns false on an `mlock` failure for a device-accessible allocation, so the caller's existing
   fallback handles it instead of silently serving an unpinned buffer.
3. CPU-only `LOCKED` allocations (e.g. the lazy-reader arena) and growable reservations keep the previous
   best-effort unlocked behaviour (a growable reservation cannot be re-backed mid-life); their failure is
   still reported by the warning and `ggml_host_alloc_locked_bytes()`.

No new environment variable, CLI option, numeric path or block. The allocator lives in block `0001`, so on
integration the patch should be folded there (last-touch owner) and the usual `validate-set.sh` run.

## Immediate workaround / recommended configuration for the reporter

Until the fix lands, either of these restores the pre-r715 pinned shape without patching:

```bash
# Option A: force the driver pinned pool for the unified host allocations (documented diagnostic,
# DIAGNOSTIC.md §87 / ENVIRONMENT.md §17.0). This is the closest match to r703's cudaMallocHost shape.
GGML_HOST_ALLOC_DRIVER=1 <llama-server command>

# Option B: make RLIMIT_MEMLOCK high enough that mlock succeeds for the 970 MiB ROCm_Host token_embedding
# plus the host-expert pool (~2.5 GiB) and the smaller rings.  Needs 'ulimit -l unlimited' or a raised
# limits.conf / systemd LimitMEMLOCK, and privilege if the hard limit is not already high enough.
ulimit -l unlimited
<llama-server command>
```

Option A is the recommendation for a quick A/B: `GGML_HOST_ALLOC_DRIVER=1` forces every non-PAGEABLE
unified allocation through `hipHostMalloc`/`cudaHostAlloc` and emits zero `mlock` calls
(`my-server.log` had 0 `warn_mlock` warnings). Option B works too but raises the locked-memory ceiling
for the process; on a box with a cgroup/VM memory cap prefer Option A.

## Local validation (gfx1201 / ROCm 10.2, R9700, 16 GiB GPU ballast)

See [`RESULTS.md`](RESULTS.md). In short:

* r703 and r722 ran the reporter's flags on a 33.5k-token prompt with `gpu-ballast --leave-free 16`; with
  the box's unlimited `RLIMIT_MEMLOCK`, both read ~1.9 s `cpu_sys` (no regression reproduced — the r715
  `mlock` succeeds here, which is the point of the root cause).
* With `ulimit -l 8192` (reporter-like finite limit), r722 emits 37 `warn_mlock` failures, including the
  970 MiB `cuda-host` (`ROCm_Host` token embedding) and all 24 `moe-host-pool` tables; the fixed build
  emits **0** warnings and selects the driver pinned pool for those 39 allocations, rc 0, unchanged
  timing/text path.
* `GGML_HOST_ALLOC_DRIVER=1`, `ulimit -l`, and the patch all keep the allocator's arithmetic out of the
  picture (host backing only), so no KLD/text change is expected; `validate-set.sh` and the standard
  coherence/text arms are still owed on integration.

## Files

* `issue-714-host-alloc-mlock-fallback.patch` — proposed fix (`git apply` on the r722 tree; target
  `ggml/src/ggml-host-alloc.cpp`, block `0001`).
* `RESULTS.md` — commands and local measurements.
