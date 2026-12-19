Thanks for the detailed report and logs. We have gone through them and reproduced part of the setup on our
RDNA2 device (gfx1036 iGPU, ROCm 10.2). One detail stands out and changes what we need to ask next.

Your local working llama-server command in the screenshot uses:

  --split-mode tensor --tensor-split 1/1

The failing container log does not contain the RDNA2 warning that a two-device tensor split prints during
model load (`ggml_cuda_ar_pipeline_init_raw: internal all-reduce is UNVERIFIED on gfx1030`). That warning
appears twice in the local working screenshot, but not once in the container log. The default split mode is
`layer`, so the failing container run is most likely using default layer split rather than tensor split.

That matters because a layer split between two GPUs inserts cross-device copies between their compute
buffers. With host experts present, those buffers live inside the movable-boundary VMM slab, and the copies
go through the slab peer-copy path (cudaMemcpyPeerAsync or its staged fallback). Your log ends with
`ring sdma3 timeout` and SMU `No response`, with no page fault, which fits a wedged cross-device copy/SDMA
path during the first warmup decode better than a VRAM leak in the bundled ROCm stack.

Also, a small model on a two-card system still uses both cards under default layer split unless the run is
pinned to one device (`HIP_VISIBLE_DEVICES=0`, or `--device ROCm0 -sm none`), so a "3 GB model should fit on
one card" test can still be a two-GPU layer split.

We also tested the container build flags and the host-expert slab + pinned host-pool path here on our RDNA2
device with Qwen4 IQ4_XS, and that single-device path completed cleanly. So we do not think the container
flags alone are the cause.

Could you please provide or test the following so we can narrow this down:

1. The exact full command line for the failing container run (container arguments, systemd unit ExecStart,
   and any environment variables), plus the exact image tag or the labels
   (`org.opencontainers.image.version`, `org.opencontainers.image.revision`). Also the exact command line
   and `--list-devices` output for the local source build that works.

2. Does adding `--split-mode tensor --tensor-split 1/1` to the failing container command avoid the hang?
   And does the source build with the default `-sm layer` reproduce the hang on the same model?

3. A genuinely single-GPU arm, pinned with `HIP_VISIBLE_DEVICES=0` and/or `--device ROCm0 -sm none`, not
   just a small model. Does that still hang?

4. One at a time on the hanging command, which of these change the result:
   - `GGML_CUDA_SLAB=0`
   - `MOE_EXPERT_CACHE_MIB=0`
   - `MOE_HOST_POOL_ALLOC=portable`
   - `MOE_HOST_POOL_KFD_REARM=0` (this only applies to r562 and later, so it cannot explain r487)
   - `--no-warmup` (does the server start and listen, and does the first request then hang?)
   - a `-lv 4` log from the hanging run. The last kernel or copy before the hang, or a
     `peer copy ... staging it through host memory` line, will narrow this down quickly.

5. If you can build from source, a build with `-DGGML_CUDA_NO_PEER_COPY=ON` plus `-sm layer`. If that
   avoids the hang, the peer-copy path is confirmed.

6. On the next hang, please capture before resetting:
   - `sudo cat /sys/class/drm/card*/device/devcoredump/data > devcoredump-cardN.bin` for the card that hung
   - the full unfiltered `journalctl -b -1 -k`
   - the `-lv 4` server log
   - whether `amdgpu.ppfeaturemask=0xffffffff` / overdrive was active on each OS tested, and whether
     removing it changes anything. The kernel itself warns that overdrive is enabled, and SMU `No response`
     is a firmware/power-management symptom.

7. `amd-smi reset -G -g all` can often recover the cards without a reboot, so you do not have to risk the
   LUKS headers on every test.

Once we know whether tensor split works and layer split fails on the same build, we will know whether this
is a layer-split peer-copy bug on RDNA2 or something else.
