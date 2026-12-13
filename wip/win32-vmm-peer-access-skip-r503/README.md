# Windows WDDM: Skip Best-Effort Peer `hipMemSetAccess` in `vmm_map()` (Fix Multi-GPU `--kv-window` Crash)

Split from PR #491 as a standalone 5-line Windows WDDM bugfix (zero FlashAttention or KV cache pairing files touched; zero Linux behavior change).

Target baseline: **`v19-8e821c729-r503`** (`origin/main` `77551e42`, default tree `73c425e5f5b33c489ba6ac6a23f0b16cce900b34`).  
Verified with strict `git apply --check --whitespace=error` and clean `git am --whitespace=error` (`rc=0`) on `v19-8e821c729-r503` (resulting tree `522be44a02d16babaf8071a761418c3736870016`).

---

## Root Cause & Fix

- **Patch**: `0001-vmm-region-skip-best-effort-peer-hipMemSetAccess-on-.patch` (`ggml/src/ggml-cuda/ggml-cuda-vmm-region.cu`, +5 lines)
- **Symptom**: On Windows 11 WDDM (`amdhip64_7.dll`), `hipMemSetAccess(..., &own, 1)` succeeds for the owner device (so 1-GPU `--kv-window` works), but the subsequent best-effort peer loop `hipMemSetAccess(..., &peer, 1)` triggers an immediate **`0xC0000005` access violation** inside `amdhip64_7.dll` on 2+ GPU splits (both `-sm layer` and `-sm tensor`), whereas Linux ROCm returns a recoverable error code.
- **Fix**: Guard the best-effort peer `cuMemSetAccess` loop with `#if !defined(_WIN32) || !defined(GGML_USE_HIP)`. On Windows WDDM, owner access stands and peer copies stage via host anyway; Linux ROCm and CUDA builds are byte-identical.

---

## Verification (`2× AMD Radeon AI PRO R9700`, `gfx1201`, Windows 11)

- **Multi-arch compile on `r503`**: `ggml-cuda-vmm-region.cu` compiled cleanly (`rc=0`) for `gfx1100`, `gfx1151`, and `gfx1201`.
- **Live multi-GPU `--kv-window` (`Qwen3.8-Flash-Next IQ3_S`, 2× R9700, 15,461-tok prompt, rep2)**:
  - Before fix: instant `0xC0000005` crash on `--kv-window` with 2 GPUs (`-sm layer` or `-sm tensor`).
  - After fix (`-sm layer`, `c=32768`, `--kv-window 8192`, `Q8_0`): `pp15461 = 3,360.2 t/s`, `tg48 = 55.43 t/s` (`~7.3K` cells spilled cleanly, zero crash).
  - After fix (`-sm layer`, `c=524288`, `--kv-window 131072`): all 49 layers 100% GPU resident (`-ngl 99`, zero CPU offload), `pp15461 = 3,271.3 t/s`, `tg48 = 57.30 t/s`.
