# wip/win32-ar-lru-threshold-r512

Follow-up to PR #473 (`r479` review comment #7620761426): two cleanups to the `#ifdef _WIN32` WDDM single-chunk AR flush heuristic in `ggml/src/ggml-cuda/allreduce-hip.cu` (Block `0002`):

1. **16-slot LRU**: tracks `last_use` per tracked small shape and evicts the least-recently-used slot on miss (counted in the `-lv 4` teardown census as `LRU eviction(s)`), preventing a long-lived server with >16 distinct small shapes from silently reverting to flush-every-call.
2. **Pool-relative, model-independent byte threshold**: replaces the hardcoded `65536` element threshold with `call_bytes <= p->win32_small_bytes`, where `win32_small_bytes = p->buf_bytes / 4` (`256 KiB` at default `GGML_CUDA_AR_MAX_BYTES = 1 MiB` — identical cutoff on F32 activations while scaling cleanly across dtypes and staging sizes).

- **Base**: `v19-8e821c729-r512` canonical tree `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` (single file `ggml/src/ggml-cuda/allreduce-hip.cu`, `+49/-23`, 100% inside `#ifdef _WIN32`; resulting tree `1d6a6c9ad08ba52aea79712a7ee14687f3d7bac3`).
- **Patch SHA256**: `93b1cf77720888ad321a0637f06ab065941d47365ac76a824a0624e4fbd17520` (LF-only, `git apply --check --whitespace=error` & `git am --whitespace=error` verified).
- **3-arch compile** (`gfx1201`, `gfx1100`, `gfx1151`): all `rc=0`, `0` new warnings.
- **Windows verification** (`2x R9700 -sm tensor`, `Qwen4-35B-A3B Q4_K_M + MTP Q8_0`, `-c 8192 -n 256`, graphs active): `graphs reused = 100`, census `497/8481` (main) + `421/719` (draft) with `0 LRU eviction(s)`, clean no-log greedy SHA256 `060f9186146dd16d` (byte-identical to `r512`).
