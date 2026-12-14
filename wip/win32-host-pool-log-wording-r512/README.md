# wip/win32-host-pool-log-wording-r512

Follow-up to PR #484 (`r495` review comment #7653063201): attribute the three host-pool scaling log strings in `ggml/src/ggml-cuda/moe-expert-cache.cu` to `MOE_HOST_POOL_WIN32_SHM_PCT` (or the 30% Windows WDDM fallback) whenever that ceiling is tighter than `MOE_HOST_POOL_RAM_PCT`.

- **Base**: `v19-8e821c729-r512` canonical tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` (single file `ggml/src/ggml-cuda/moe-expert-cache.cu`, blocks `0008`/`0012`; resulting tree `a82965e19aa5aa2fa14e9ecb879b6b45ec7c969a`).
- **Patch SHA256**: `273438cd0a9c0e1495620190d0a366f178a2d1a4801ec138b64c7f80e30ee333` (LF-only, `git apply --check --whitespace=error` & `git am --whitespace=error` verified).
- **Linux neutrality**: `g_pool_ram_cap_src` is always `0` on non-Windows/non-HIP builds, so every log string is byte-identical on Linux.
- **3-arch build** (`gfx1201`, `gfx1100`, `gfx1151`): all `rc=0`, `0` new warnings.
- **Windows live verification** (`Qwen4-35B-A3B Q4_K_M`, `-ncmoe 48`, R9700 `gfx1201`):
  - `MOE_HOST_POOL_WIN32_SHM_PCT=30` tighter (`7152.0 MiB < 37644.5 MiB`): all three strings cite `MOE_HOST_POOL_WIN32_SHM_PCT` / `WDDM non-local reservation` (verified on both `-lme auto` derived budget and `MOE_HOST_POOL_FRAC=100`).
  - `MOE_HOST_POOL_RAM_PCT=15` tighter (`6637.6 MiB < 16688 MiB`): strings continue citing `MOE_HOST_POOL_RAM_PCT 15 % of MemAvailable`.
