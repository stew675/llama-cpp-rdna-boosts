# wip/win32-vmm-region-peer-copy-r512

Follow-up to PR #496 (r506): close the latent `cudaMemcpyPeerAsync` gap where `ggml_cuda_slab_peer_copy_ok()` only scanned live movable-boundary slabs and did not recognize live `ggml_cuda_vmm_region` VA ranges (e.g. `--kv-window` / `LLAMA_KV_REGION`).

- **Base**: `v19-8e821c729-r512` (canonical `llama.cpp` tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`)
- **Resulting tree**: `460b718dbe91630c7ada445db4a5b455592d3644`
- **Target patch blocks**: `0001` / `0012` / `0016` (`ggml-cuda-vmm-region.h`, `ggml-cuda-vmm-region.cu`, `ggml-cuda-vmm.h`, `ggml-cuda-slab.cu`)

## Summary
- Tracks live `ggml_cuda_vmm_region` instances and the intersection of per-mapping `cuMemSetAccess` physical device grants (`peer_mask`, owner-only on Windows WDDM/HIP; best-effort peer intersection on Linux).
- Adds `ggml_cuda_vmm_region_peer_copy_ok(dst, dst_physical, src, src_physical, nbytes)` with a lock-free single-atomic fast path (`g_vmm_region_count == 0` -> zero overhead when `--kv-window` / VMM regions are unused) and one-shot `GGML_LOG_INFO` logging per `(src_physical, dst_physical)` pair when host staging is forced.
- Calls `ggml_cuda_vmm_region_peer_copy_ok()` from `ggml_cuda_slab_peer_copy_ok()` after releasing `g_slab_mutex` (no nested locking), covering all 4 `cudaMemcpyPeerAsync` call sites in `ggml-cuda.cu` with zero edits to `ggml-cuda.cu`.
- Exercises the live/freed VMM-region peer-copy guard directly inside `ggml_cuda_vmm_region_selftest()`.

## Verification (Windows 11, 2x Radeon AI PRO R9700 gfx1201, ROCm/HIP)
- 3-arch compile (`gfx1201`, `gfx1100`, `gfx1151`): `rc=0`, 0 new warnings.
- `git apply --check --whitespace=error` & `git am --whitespace=error` on `r512` canonical tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2`: PASS.
- `GGML_CUDA_VMM_REGION_SELFTEST=1 -fit off -lv 4`: `PASS` on device 0; fired one-shot `ggml_cuda_vmm_region_peer_copy_ok` staging INFO lines for both `0 -> 1` and `1 -> 0` (`granted 0x1, needed 0x3`), same-device allowed, freed region unregistered cleanly.
- Deep `--kv-window` host-spill verification (`Qwen4-35B-A3B Q4_K_M`, 2x R9700, `-c 16384 --kv-window 2048` on 5,246-token `prose-rdna-boosts.txt`, `-ctk q8_0 -ctv q8_0 -fa 1`):
  - `-sm layer`: baseline (`--kv-window 0`) vs `--kv-window 2048`: exact text match (`sha=7a94f031925b095d`), `2941.3 pp / 87.3 tg` vs `3019.3 pp / 95.3 tg`.
  - `-sm tensor`: deep `--kv-window 1024` KLD (`prose30k.txt`, `-c 4096 --chunks 2`, spilling 3,072 of 4,096 cells to host-backed VMM pages across both GPUs): `Same top p: 100.000 +/- 0.000 %`, `Maximum KLD: 0.000059`, `99.9% KLD: 0.000049`, `99.9% dp: 0.004%`.
