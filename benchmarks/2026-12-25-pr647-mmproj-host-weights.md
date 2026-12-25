# PR #647 — multimodal-projector host weights (`--mmproj-host-weights`, r641)

Contributor PR #647 (`@Radu0120`, base r636): a scheduler-owner API pair (`ggml_backend_sched_set_stage_min_tokens`,
`ggml_backend_sched_set_offload_all`) and `--mmproj-host-weights` / `LLAMA_ARG_MMPROJ_HOST_WEIGHTS`, which keeps the
multimodal projector's weight tensors >= 256 KiB in the device's pinned host buffer type while the encoder still runs
on the GPU.  Norms and biases stay on the device so layer norms remain fused; the encoder scheduler gets a 64-token
staging gate (no 512 MiB calibration probe) and `offload_all` (small batches stay on the GPU) only when host weights
are active.  Off by default (`--no-mmproj-host-weights` is the off form; `--no-mmproj-offload` makes it a no-op).

## Assessment

The mechanism is sound and is an exact relocation: the same GPU kernels read the same weight bytes, now uploaded on
demand from pinned host memory.  The submission applied cleanly after rebasing its two commits onto r640; the generic
scheduler hunks landed in block `0012` and the mtmd/option/common/docs hunks in block `0018`.  Adaptations made at
integration: the scheduler settings are inert unless host weights are active; `model.buf` is guarded when every
projector tensor is large; `llama-mtmd-debug` and `llama-tts` are wired in addition to `llama-server` and
`llama-mtmd-cli`; host weights count as system memory in `mtmd_get_memory_usage`; two `-lv 4` census lines added
(`load_tensors: ... large weight tensors kept in ...Host` and `mtmd_context: host weights enabled on ...
(integrated|discrete)`); generated CLI/server docs regenerated.  The contributor's Windows ROCm 10.3a / 7900 XTX
arms remain theirs; the `gemma4.cpp:654` abort they noted as out of scope was not evaluated here.

## Measurements — Linux, ROCm 10.2, gate 86

Gate **86** `scripts/gate-mmproj-host-weights.sh` ran on all three delivery arches: same-seed greedy `llama-mtmd-cli`
text (stdout, no `-lv`) was byte-identical across default, `--mmproj-host-weights`, `--no-mmproj-host-weights` and
`LLAMA_ARG_MMPROJ_HOST_WEIGHTS=1`; `--no-mmproj-offload` == `--no-mmproj-offload --mmproj-host-weights`; the default
and explicit-off arms allocated no host buffer and staged no host-weight split; the CPU arm stayed on the CPU backend;
`llama-server --mmproj-host-weights -lv 4` reached `/health` with the host-weights census and mtmd GPU context.

| box / device | model + mmproj | host buffer census | `-lv 4` path | greedy text sha256 |
|---|---|---|---|---|
| gfx1201 (local) | Qwen3.5-4B Q8_0 + mmproj-F16 (641.3 MiB) | 640.00 MiB in 101 large tensors | discrete: `mtmd_context` 290.95 MiB ROCm0 compute buffer (+45.32 vs 245.63 full-off; 2-stage upload buffers), `pipeline staging: 102 host-weight split(s)` | `3eafbf033c41...` all GPU arms |
| gfx1100 (`fingon`) | Qwen3.8-27B Q4_K_M + mmproj-F16 (884.6 MiB) | 883.05 MiB in 113 large tensors | discrete: `pipeline staging: 114 host-weight split(s)`, 2 x 45.0 MiB buffers; CPU text differs as expected, host == default | `dbe591bcbc7f...` all GPU arms |
| gfx1151 (`halo`) | Qwen3.6-35B-A3B Q4_K_M + mmproj-F16 (857.6 MiB) | 856.05 MiB in 113 large tensors | integrated: host buffer read directly (no split staging needed) | `03568950baad...` all arms (CPU identical here) |

`llama-server --mmproj-host-weights` on gfx1201 (Qwen3.5-4B + mmproj-F16): startup host line `640.00 MiB in 101 large
weight tensors kept in ROCm_Host`, mtmd `ROCm0 compute buffer size = 290.95 MiB` (vs 245.63 MiB full offload), and
`[mtmd] estimated worst-case memory usage of mmproj` present (the total moves the 640 MiB weight set to the CPU entry
of the memory map, which is why the total is not the VRAM figure).

Encode timing is nearly flat at the image used (Qwen3.5-4B gfx1201: 257 ms full offload vs 285 ms host; Qwen3.8-27B
gfx1100: 298 vs 299 ms).  A single-R9700 (`gfx1201`) attempt at Glimmer 1.5 30B UD-Q4_K_XL + its 1.58 GiB host line
(1582.78 MiB in 306 large tensors) hit OOM in both the default and host arms at `-c 4096` on this box's model/KV
layout, so the contributor's Glimmer VRAM (1902 -> 329 MiB) and server TTFT numbers are not re-quoted as delivery
measurements beyond the host census line.

## Gate and oracle

`scripts/gate-mmproj-host-weights.sh` (gate **86**): host load census >= 50 % of the mmproj file plus
`host weights enabled on ... (integrated|discrete)`, discrete `pipeline staging: N host-weight split(s)` (or the
integrated direct-read path), text identity across the five flag arms, CPU-inert pair, server `/health` wiring, and
GPU journal clean (`--no-faults` skips).  No numeric register row: the feature is opt-in and exact (same GPU kernels
and uploaded bytes).
