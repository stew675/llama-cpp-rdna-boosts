# issue #714 — local investigation logs and measurements

Host: gfx1201 (R9700, 32 GiB simulated to 16 GiB free with
`utilities/ballast/gpu-ballast --leave-free 16`), ROCm 10.2, Ryzen 7 9800X3D, 93 GiB RAM, Linux 7.3.11.
Model: `/llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`
(same Qwen4-35B-A3B architecture/size class as the reporter's fine-tune). Prompt: first 140 000 bytes of
`prompts/long-context-70k.txt` (~33 500 tokens at `-ub 512`).

Reporter flags (all runs, unless noted):

```text
-c 196608 -ctk q4_0 -ctv q4_0 -fa on -fit off -ngl 99 -ncmoe 8 -lme auto -np 1
--load-mode dio --lazy-mode on --presence-penalty 1.5 --min-p 0.01
--spec-type draft-mtp --spec-draft-n-max 3 --draft-p-min 0.65 --spec-draft-mtp-vocab auto
-ub 512 -b 4096 --spec-draft-n-ubatch 128 --reasoning-effort xhigh
```

Env: `HIP_VISIBLE_DEVICES=0 HIP_FORCE_DEV_KERNARG=1 GPU_MAX_HW_QUEUES=2 GGML_CUDA_SLAB=0
MOE_EXPERT_CACHE_SIZE_AT_PRIME=0 MOE_EXPERT_CACHE_MIB=1344 GGML_CUDA_MMB_I8=1 GGML_CUDA_QSA3=0`.

## Baseline A/B (unlimited RLIMIT_MEMLOCK on this box)

`llama-server /completion` (1 token, fresh prompt, `cache_prompt=false`), CPU ticks from `/proc/<pid>/stat`:

| build | prompt_n | pp t/s | cpu_user ms | cpu_sys ms | minflt | major |
|---|---:|---:|---:|---:|---:|---:|
| r703 (`9073a2c95` tree) | 33 501 | 3006 | 83 760 | 1 930 | 250 245 | 0 |
| r722 (`42ffd8504`) | 33 501 | 2985 | 84 350 | 1 980 | 249 916 | 0 |

No `cpu_sys` regression on this box: `ulimit -l` is `unlimited`, so every r715 `mlock` succeeds and the
POSIX DEVICE allocations are genuinely pinned, exactly like the reporter's r703 shape. This is consistent
with the root cause: the regression requires the `mlock` to fail.

## Finite `RLIMIT_MEMLOCK` (reporter's strace shows `mlock` 171 calls, 33 errors)

With `ulimit -l 8192` (8 MiB, so allocations over the cap fail `mlock`), r722 emits `warn_mlock` for 37
allocations, including:

* `cuda-host: could not mlock 970.00 MiB` — the `ROCm_Host` model buffer
  (`load_tensors: ROCm_Host model buffer size = 970.00 MiB`, the host `token_embd.weight` table read every
  prefill token)
* 24 × `moe-host-pool: could not mlock 82–112 MiB` — the host-expert pool mirror tables
* plus smaller rings (`pin-chunk`, `h2d-calibration`, `async-input-ring`, state/output buffers).

The warning path in r722 is `HostRegister` only; the r715 header/comments and rocm-systems #14771 state
that this is not a pin on ROCm. r703 has no `mlock` calls at all (a `grep -c` on the r703 log is 0).

After the patch (`issue-714-host-alloc-mlock-fallback.patch`), with the same `ulimit -l 8192`:

* 0 `warn_mlock` warnings;
* 39 `using the driver pinned pool` selections (the 970 MiB `cuda-host`, 24 host-pool tables, etc.);
* server rc 0, prompt_n 33 501, pp 2989 t/s, cpu_sys 1 920 ms, minflt 250 025 (same work, driver-pinned
  `ROCm_Host`/host-pool buffers);
* `llama-cli -lv 4` under the same limit: rc 0, 39 driver-fallback messages, 0 warnings.

`GGML_HOST_ALLOC_DRIVER=1` on the unpatched r722 build also gives 0 `warn_mlock` warnings and uses the
driver pool for every unified DEVICE allocation (same shape as r703's `cudaMallocHost`), so it is the
immediate workaround for the reporter.

## Interpretation of the reporter's other symptom

The r722 `sched_yield` 81× increase is a spin-wait symptom: when a device-accessible host buffer is left
unpinned, the GPU/host wait loops spend longer spinning (and the reporter's `VmHWM`/RSS hump is the
reclaimable host buffers moving in and out of residency). The fix restores the real pin; it does not add a
new spin or change any kernel arithmetic.
