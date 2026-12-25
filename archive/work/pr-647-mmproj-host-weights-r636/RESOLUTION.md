# PR #647 -- RESOLUTION (integrated, adapted, r641)

Integrated in release `v20-9c6a37dab-r641`, blocks `0012` + `0018`, not merged as a wip tree.  The two submitted
commits are sound and implement an exact relocation: the multimodal projector's large weight tensors stay in the
device's pinned host buffer type while the GPU runs the same encoder kernels.

**Assessment.**  PR #647 (`@Radu0120`, base r636) adds two scheduler-owner controls (`ggml_backend_sched_set_stage_min_tokens`
and `ggml_backend_sched_set_offload_all`) and `--mmproj-host-weights` / `LLAMA_ARG_MMPROJ_HOST_WEIGHTS`.  Weights
>= 256 KiB go to `ggml_backend_dev_host_buffer_type`; norms/biases stay on the device so layer norms remain fused.
The encoder scheduler gets a 64-token staging gate (no 512 MiB link-calibration probe -- issue #97 on Windows) and
`offload_all` (small host-weight ops stay on GPU so rounding does not mix).  Off by default; `--no-mmproj-offload`
makes it a no-op.  Reproduced on Linux ROCm 10.2 with gate **86** `scripts/gate-mmproj-host-weights.sh` PASS on
gfx1201 (Qwen3.5-4B + mmproj-F16: 640.00 MiB in 101 tensors), gfx1100 (`fingon`, Qwen3.8-27B + mmproj-F16: 883.05 MiB
in 113 tensors) and gfx1151 (`halo`, Qwen3.6-35B-A3B + mmproj-F16: 856.05 MiB in 113 tensors; integrated GPU reads
the host buffer directly).  Greedy text is identical across default / host / explicit-off / env / CPU-inert arms.
The contributor's Windows ROCm 10.3a arms remain theirs.

**Adaptations.**
1. Scheduler settings in `mtmd_backends` are gated on host weights being active (the submission set them
   unconditionally; the default path is now provably inert).
2. `model.buf` is guarded when every projector tensor is large (the host buffer may hold all tensors).
3. Wired `tools/mtmd/debug/mtmd-debug.cpp` and `tools/tts/tts.cpp` in addition to `server-context.cpp` and
   `mtmd-cli.cpp` (the option is accepted for TTS via `mmproj_examples`).
4. Added `-lv 4` censuses: `load_tensors: ... <N> MiB in <K> large weight tensors kept in <...Host> (uploaded by
   the scheduler)` and `mtmd_context: host weights enabled on ... (integrated|discrete): ...`.
5. Renamed the private `mtmd_model::buf_host` to `host_weights_buf` to keep the block-closure checker at 9
   inversions (the name collided with earlier-block locals/params).
6. Hidden buffer allocation switched to `ggml_backend_buffer_is_host(cur->buffer)` in the read loop so both pinned
   and pageable host buffers are read directly; host weights are counted as the CPU device in `mem_weights`.
7. Added gate **86** `scripts/gate-mmproj-host-weights.sh`, regenerated `tools/{cli,server}/README.md`, documented
   in `ENVIRONMENT.md`/`DIAGNOSTIC.md` §68, `patches/README.md` 261225.023, `INVARIANTS.md` r641,
   `benchmarks/2026-12-25-pr647-mmproj-host-weights.md`, `CONTRIBUTORS.md` (`@Radu0120`, PR #647, `register`).
   No block added, renumbered or retired; closure 9 within ratchet 32; block syntax 74 within 76.
