# wip/issue-563-rdna2-image-hang - RDNA2 two-GPU container hang during model load (issue #563)

**Status: OPEN - investigation only. Nothing in `patches/`, no block proposed, no `TODO` handle taken.
This campaign exists so the issue #563 triage is not lost while waiting for the reporter.**

Issue: https://github.com/stew675/llama-cpp-rdna-boosts/issues/563

## What the reporter sees

- Hardware: two discrete RDNA2 cards, `gfx1030` (RX 6800 XT + RX 6800), plus a `gfx1036` iGPU driving the display.
- Failing images: r563, 560, 558, 543, 500, 487. Last known good memory: around r400-420; those tags are pruned.
- Symptom: `llama-server` appears to hang during model load, will not take kill signals, `rocm-smi`/`amd-smi` hang,
  and the host progressively soft-locks until the cards are reset/rebooted.
- Local source build (screenshot in the issue) works on `Qwen3.8-27B`, with:
  `--split-mode tensor --tensor-split 1/1 --load-mode none --override-tensor "per_layer_token_embd=CPU"`.
- Attached container log: `Qwen4-35B-A3B-UD-Q5_K_S` on the two GPUs, model with host experts (11 240 MiB).

## Attached-log facts

From `llama_output.log`:

- Model load reaches context init and prints:
  - `SLAB_INIT dev=0 free=4.88 GiB ... size(VA)=3.88 GiB`
  - `SLAB_INIT dev=1 free=14.10 GiB ... size(VA)=13.06 GiB`
  - `MoE expert cache (auto): arena 11240.0 MiB of 11240.0 MiB host experts`
  - `pool_report_layout_once_locked: host pool layout ... 256/256 slots = 100.0 %`
- Then the card at `0000:09:00.0` wedges:
  - `SMU: No response msg_reg: 29 resp_reg: 0`
  - `Failed to disable gfxoff!`
  - `amdgpu: Failed to evict process queues`
  - `ring sdma3 timeout, signaled seq=262, emitted seq=264`
  - `The cp might be in an unrecoverable state due to an unsuccessful queues preemption`
- There is no gfxhub or mmhub page fault in the supplied window. The failure is a wedged compute/SDMA
  queue plus an SMU communication failure, not a simple illegal memory access.

## Main finding: the split modes differ between the working and failing runs

The local working screenshot uses `--split-mode tensor --tensor-split 1/1`.
The failing container log does **not** contain the warning that a two-device tensor split emits on RDNA2:

```
ggml_cuda_ar_pipeline_init_raw: internal all-reduce is UNVERIFIED on gfx1030 ...
```

That warning appears twice in the local working screenshot, but not once in the container log. The default
`common_params.split_mode` is `LLAMA_SPLIT_MODE_LAYER`. Therefore the failing container run is almost certainly
using **default layer split**, and the source-vs-container comparison is confounded by split mode.

Under `-sm layer`, the warmup graph moves activations between the two GPUs. With host experts present, both
compute buffers are views into the movable-boundary VMM slab, and the cross-device copy is a slab peer copy
(`ggml_cuda_slab_peer_copy_ok` -> `cudaMemcpyPeerAsync`, with a staged fallback on refusal). On the reporter's
two cards on separate PCIe switches, an SDMA peer copy is a plausible cause of the `ring sdma3 timeout` and
the SMU hang. This is not yet proven.

Second consequence of the same point: under default `-sm layer`, a 3 GB model that fits one card is still
split across all visible GPUs. A "single GPU" test that does not pin the device (`HIP_VISIBLE_DEVICES=0` or
`--device ROCm0 -sm none`) is still a two-GPU layer split and can still exercise the cross-device copy path.

## Local reproduction work (2026-12-18)

This host has a real RDNA2 device: the `gfx1036` iGPU (Ryzen 9800X3D, kernel 7.3.8, ROCm 10.2).

Built the current tree twice for `gfx1036`:

1. Normal source build (`build-gfx1036`).
2. Container-equivalent build (`build-gfx1036-dl`):
   - `GGML_HIP=ON`, `GGML_HIP_RCCL=ON`, `GGML_RPC=ON`
   - `GGML_BACKEND_DL=ON`, `GGML_CPU_ALL_VARIANTS=ON`, `GGML_NATIVE=OFF`
   - `AMDGPU_TARGETS=gfx1036` and per-arch `libggml-hip-gfx1036.so` plus `libggml-hip-arch.so`
   - image FA 5-pair set
   - `CMAKE_HIP_FLAGS="-isystem... -mcmodel=large -ftls-model=initial-exec"`

Then exercised the host-expert slab/pool path with `Qwen4-35B-A3B-UD-IQ4_XS` and:

```
HIP_VISIBLE_DEVICES=1 \
GGML_FORCE_NO_INTEGRATED=1 \
GGML_CUDA_SLAB=1 \
GGML_CUDA_SLAB_RESERVE_MIB=30000 \
MOE_EXPERT_CACHE_UNIFIED=1 \
MOE_HOST_POOL_MIB=1024 \
MOE_EXPERT_CACHE_MIB=2048 \
build-gfx1036-dl/bin/llama-cli -m .../Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 99 -ncmoe 20 -c 8192 -b 512 -ub 512 -n 8 --temp 0 --seed 42 \
  -p "The capital of France is" -lv 4
```

Observed and completed without a fault:

- `SLAB_INIT dev=0 ... size(VA)=34.75 GiB mapped=6.94 GiB boundary=0.50 GiB`
- host experts 8 320 MiB
- `pool_report_layout_once_locked ... MIRROR ... 256/256 slots`
- all 60 host-pool tensors mirror-filled, pinned pool active
- MoE expert cache arena 2 047.5 MiB, 60 tables, warmup and generation completed
- no `SLAB_INIT`/peer error, no GPU fault, no hang

This means the container build flags and the host-expert + slab + pinned THP host-pool path are not
inherently broken in a single-device RDNA2 run. Caveats:

- `gfx1036` is a UMA APU, not a discrete `gfx1030`; `GGML_FORCE_NO_INTEGRATED=1` plus
  `MOE_EXPERT_CACHE_UNIFIED=1` was used to force the discrete/host-expert slab path.
- This box has only one RDNA2 device plus one RDNA4 card, so the two-RDNA2-card layer split and its peer
  copy path were not exercised.
- The tested file was `IQ4_XS`, not the reporter's `Q5_K_S`.

## Working hypotheses, in order

1. **Two-GPU `-sm layer` cross-device copy on RDNA2 (leading).** The failing log has no tensor-split
   all-reduce init, has a slab peer copy path, and dies with an SDMA ring timeout. Test tensor split in
   the container and layer split in the source build to confirm the split-mode dependency.
2. **Slab VMM peer grants or too-large VMM mappings on discrete gfx1030.** `GGML_CUDA_SLAB=0` disables the
   movable-boundary slab and its peer-copy path; `MOE_EXPERT_CACHE_MIB=0` disables the expert cache while
   preserving the host-expert tier.
3. **KFD re-arm thread added in r562 (`MOE_HOST_POOL_KFD_REARM`).** This is newer than r487, so it cannot
   explain r487, but it is worth ruling out on r563 with `MOE_HOST_POOL_KFD_REARM=0`.
4. **Host-pool backing type.** `MOE_HOST_POOL_ALLOC=portable` restores `hipHostMalloc` instead of the
   THP + `hipHostRegister` path; a hang that disappears there is a host-pool registration/mapping issue.
5. **Kernel/overdrive interaction.** The reporter's boot log has `amdgpu.ppfeaturemask=0xffffffff`, and
   the kernel prints the "Overdrive is enabled" warning. SMU `No response` is a firmware/power-management
   failure class. Removing overdrive/ppfeaturemask on one boot is a cheap control.
6. **A real hang in a kernel during warmup** rather than a copy. `--no-warmup` plus `-lv 4` separates
   "graph init/startup" from "first decode", and `GGML_CUDA_DISABLE_FUSION=1` / `GGML_CUDA_MOE_ROWS_ABREAST=0`
   are cheap RDNA2 controls if the copy path is ruled out.

## What to ask the reporter for

See `ISSUE-REPLY.md` in this directory (draft reply, no emdashes). In short:

1. Exact full failing command line, container arguments, unit `ExecStart`, and image labels.
2. Container with `--split-mode tensor --tensor-split 1/1`; source build with default `-sm layer`.
3. A truly pinned single-GPU run (`HIP_VISIBLE_DEVICES=0`, or `--device ROCm0 -sm none`).
4. Triage arms: `GGML_CUDA_SLAB=0`, `MOE_EXPERT_CACHE_MIB=0`, `MOE_HOST_POOL_ALLOC=portable`,
   `MOE_HOST_POOL_KFD_REARM=0`, `--no-warmup`, and a `-lv 4` log.
5. Source build with `-DGGML_CUDA_NO_PEER_COPY=ON` and `-sm layer` if possible.
6. Capture `devcoredump` and full `journalctl -b -1 -k` before resetting; note whether ppfeaturemask
   / overdrive was active and whether removing it changes the result.

## Decision / next step

Wait for the reporter's split-mode and triage answers before touching delivery code. If layer split plus
tensor split on the same build reproduces it, the next step is a code-level RDNA2 peer-copy/slab fix, but
that needs the exact failing path confirmed first and is a delivery block amendment (maintainer decision).

## Resolution (r570, 2026-12-19)

**Fixed in release `v20-c4b6890f8-r570`** (blocks `0000` / `0016`):

1. **RDNA2 cross-device copies stage through host memory.**  The reporter's `-DGGML_CUDA_NO_PEER_COPY=ON` build
   reached `server_on_listen: listening` on the same model, while the default build wedged `ring sdma3` and the
   SMU during the first warmup forward.  `ggml_cuda_slab_peer_copy_ok()` was trusting the VMM peer grants and
   issuing raw `cudaMemcpyPeerAsync` into the slab ranges; on RDNA2 that granted mapping does not mean the peer
   SDMA copy can complete.  `ggml_cuda_peer_copy_must_stage()` now returns true when either endpoint is RDNA2
   (`GGML_CUDA_CC_IS_RDNA2`) or the runtime reports bidirectional `cudaDeviceCanAccessPeer` false for the pair,
   so all four copy sites take the existing pinned-host `ggml_cuda_peer_copy_staged()` path.  Same-device and
   invalid ordinals keep the old grant logic (the VMM selftest is unchanged), and RDNA4's validated path is inert
   (`cudaDeviceCanAccessPeer` true on the R9700 pairs, no RDNA2 endpoint).  There is no second RDNA2 card on this
   box, so the hang itself is not reproducible here; the reporter's NO_PEER_COPY build reaching listening is the
   RDNA2 evidence, and the gfx1036 `ggml-cuda-slab.cu` and `ggml-backend.cpp` objects compile (the full target link was not waited for).
2. **`GGML_CUDA_NO_PEER_COPY` also disables events, so the staging pipeline declines.**  That build's
   `caps.events` is false and `event_new` returns null; the pipeline had checked only the slot function pointers
   and passed a NULL event into `ggml_backend_cuda_stage_wait` -> SIGSEGV (the reporter's segfault log).
   `ggml_backend_sched_new()` now also requires `props.caps.events` before `pipe_on` stays true and logs the
   decline at `-lv 4`; the split falls back to the whole-split upload.  Reproduced on the r569 `build-nopeer` on
   Qwen4-35B-A3B UD-Q4_K_XL (exit 139 before, exit 0 and the `pipeline staging off` line after).

**Verification on the r570 tree:** default-build dense 4B text `634 chars sha=56c8c4e51a4c`; Qwen4-35B-A3B
Q4_K_XL 2-GPU `-sm layer` and `-sm tensor` both `593 chars sha=b1d6f73e511b` (all equal the r569 build); fixed
NO_PEER_COPY build completes the previously crashing arm; canonical prefill-logit `0.000017 / 99.922 % PASS`;
release gates in `WORKLOG.md` 261219.011/.012.

**Issue #563 was answered and closed with the r570 release.**
