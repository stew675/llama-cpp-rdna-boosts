A flag that keeps the vision projector's weights in system memory while the GPU still does the encoding. For Muse Glimmer 1.5 on a 7900 XTX it needs 329 MiB of VRAM instead of 1902, a 1024 px image takes 538 ms instead of 542, and the output is bit-identical. It is off by default.

Today there are two choices when a card is nearly full: give the projector 1 to 2 GB, or use `--no-mmproj-offload` and encode on the CPU, half a minute per 1024 px image for Glimmer. The scheduler's overlapped weight upload makes a third one possible, and almost all of the work was already there.

Two commits on stock r636 (release `v20-9c6a37dab-r636`, `rdna-boosts-all.patch` sha256 `81842ff6`, tree `449e0810`). They apply with `git am`, and also cleanly to r637, which touches none of these files. 0002 needs 0001.

| | commit | +/- |
|---|---|---|
| 0001 | Two settings for the owner of a scheduler. `ggml_backend_sched_set_stage_min_tokens` sets the staging gate, so the 512 MiB link probe never runs for the projector (Windows does not give that memory back, #97). `ggml_backend_sched_set_offload_all` runs ops with host weights on the GPU at any batch size. Without calling them nothing changes. | +27/-1 |
| 0002 | `--mmproj-host-weights` (`LLAMA_ARG_MMPROJ_HOST_WEIGHTS`) for `llama-server` and `llama-mtmd-cli`, and `host_weights` in `mtmd_context_params`. | +70/-5 |

Weights of 256 KiB and more go to pinned host memory. Norms and biases stay on the GPU: they are tiny, and uploading them in the middle of a layer norm kept it from being fused, which cost time and changed the rounding. `offload_all` is there for the same reason: ops with fewer than 32 rows would otherwise run on the CPU, which happens in Gemma's audio encoder.

**Results.** 7900 XTX (gfx1100), Windows 11, ROCm 10.3.0a nightly, own test program, median of 5 encodes. VRAM is what `mtmd_get_memory_usage` reports.

| projector | VRAM, full GPU | VRAM, host weights | 512 px, ms | 1024 px, ms |
|---|---|---|---|---|
| Glimmer 1.5 | 1902 MiB | **329 MiB** | 180 -> 206 | 542 -> 538 |
| Qwen4 35B | 1147 MiB | **301 MiB** | 29 -> 61 | 143 -> 152 |
| Qwen3.8 27B | 1202 MiB | **326 MiB** | 27 -> 61 | 146 -> 152 |
| Qwen3-VL 8B | 1647 MiB | **540 MiB** | 31 -> 70 | 151 -> 163 |
| Qwen2.5-VL 7B | 1871 MiB | **611 MiB** | 66 -> 111 | 610 -> 610 |
| Ministral 3 3B | 1819 MiB | **211 MiB** | 67 -> 104 | 220 -> 229 |
| Gemma 4 E2B | 1105 MiB | **163 MiB** | 16 -> 35 | 35 -> 48 |
| Gemma 4 12B | 377 MiB | **168 MiB** | 2.6 -> 8.4 | 3.3 -> 9.8 |

- The upload overlaps with the encoding, so large images cost almost nothing extra. The smaller the image, the more of the upload is left to wait for: up to 45 ms at 512 px and up to 100 ms at 64 px.
- Audio, Gemma 4 E2B, 436 tokens: 15 -> 45 ms.
- The upload buffers are not in the table. For Glimmer they are about 160 MiB. The whole test process went from 3244 to 1005 MiB of VRAM.
- The weights take the same amount of pinned system memory, 1.6 GB for Glimmer.

Real use: `llama-server`, Glimmer with its DFlash drafter at 1M context, which leaves no room for the projector on a 24 GB card. Time to the first token, measured on r635 before `offload_all` was added, which does not change these images:

| request | `--no-mmproj-offload` | `--mmproj-host-weights` |
|---|---|---|
| newspaper photo, 404 tokens | 12.4 s | 1.8 s |
| screenshot, 1046 tokens | 33.4 s | 2.0 s |
| photo, 1040 tokens | 34.8 s | 1.7 s |
| screenshot after 26K tokens of text | 34.6 s | 2.1 s |

Text speed is the same (70 t/s, and 61 t/s after 26K tokens). The answers were right in both, including file names and sizes read from the screenshot. The server uses about 600 MiB more VRAM than with the projector on the CPU.

**Exactness.**
- The image embeddings have the same hash with and without the flag, for all 8 projectors above at 64, 512 and 1024 px.
- Audio (Gemma 4 E2B, `test-2.mp3`): same hash and same text.
- Without the flag, Glimmer's hashes on the GPU and on the CPU are the same as with a stock r633 build.
- With `--no-mmproj-offload` the flag does nothing.

**Things to know.**
- Off by default, because full offload is still better when the VRAM is there, and with a very small projector the upload buffers can cost more than the weights.
- `mtmd_context_params` and `ggml-backend.h` get small additions, so everything recompiles once.
- Only one 7900 XTX on Windows was tested. Linux, RDNA4, several GPUs and `--mmproj-device` were not run.
- Not part of this: stock r633 aborts in `gemma4.cpp:654` when Gemma 4 E2B on the GPU gets an image or audio. I ran the audio test with its text model on the CPU for that reason, and can open an issue.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
