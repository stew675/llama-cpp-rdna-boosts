# wip/win32-vmm-region-peer-copy-r512

Follow-up to PR #498 (r511): close the latent `cudaMemcpyPeerAsync` gap where `ggml_cuda_slab_peer_copy_ok()`
scanned only live movable-boundary slabs and did not recognize live `ggml_cuda_vmm_region` VA ranges (used by
`--kv-window` / `LLAMA_KV_REGION`), which are owner-only on Windows WDDM/HIP (and best-effort peer-granted on
Linux).

- **Base**: `v19-8e821c729-r512` (canonical `llama.cpp` tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`)
- **Resulting tree**: `460b718dbe91630c7ada445db4a5b455592d3644`
- **Target patch blocks (as submitted)**: `0001` / `0012` / `0016` (`4 files changed, 141 insertions(+), 12 deletions(-)`)

## Summary
- Tracks live `ggml_cuda_vmm_region` instances and the intersection of per-mapping `cuMemSetAccess` physical device
  grants (`peer_mask`, owner-only on Windows WDDM/HIP; best-effort peer intersection on Linux).
- Adds `ggml_cuda_vmm_region_peer_copy_ok(dst, dst_physical, src, src_physical, nbytes)` with a lock-free
  single-atomic fast path (`g_vmm_region_count == 0`) and one-shot `GGML_LOG_INFO` logging per `(src, dst)`
  physical pair when host staging is forced.
- Calls `ggml_cuda_vmm_region_peer_copy_ok()` from `ggml_cuda_slab_peer_copy_ok()` after releasing `g_slab_mutex`
  (no nested lock ordering), covering all 4 `cudaMemcpyPeerAsync` call sites in `ggml-cuda.cu` with zero edits to
  `ggml-cuda.cu`.
- Exercises the live/freed VMM-region peer-copy guard directly inside `ggml_cuda_vmm_region_selftest()`.

## Verification (Windows 11, 2x Radeon AI PRO R9700 gfx1201, ROCm/HIP)
- 3-arch compile (`gfx1201`, `gfx1100`, `gfx1151`): `rc=0`, 0 new warnings.
- `git apply --check --whitespace=error` & `git am --whitespace=error` on `r512` canonical tree
  `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`: PASS.
- `GGML_CUDA_VMM_REGION_SELFTEST=1 -fit off -lv 4`: `PASS` on device 0; fired one-shot
  `ggml_cuda_vmm_region_peer_copy_ok` staging INFO lines for both `0 -> 1` and `1 -> 0` (`granted 0x1, needed
  0x3`), same-device allowed, freed region unregistered cleanly.
- Deep `--kv-window` host-spill verification (`Qwen4-35B-A3B Q4_K_M`, 2x R9700, `-ctk q8_0 -ctv q8_0 -fa 1`):
  - `-sm layer`, `-c 16384 --kv-window 2048` on 5,246-token `prose-rdna-boosts.txt`: exact text match vs
    `--kv-window 0` (`sha=7a94f031925b095d`), `2941.3 pp / 87.3 tg` vs `3019.3 pp / 95.3 tg`.
  - `-sm tensor`, `-c 4096 --kv-window 1024 --chunks 2` on `prose30k.txt` (3,072 of 4,096 cells spilled to host
    across both GPUs): KLD vs `--kv-window 0` **`Same top p: 100.000 ± 0.000 %`**, `Maximum KLD: 0.000059`,
    `99.9% KLD: 0.000049`, `99.9% Δp: 0.004%`.
