Thanks for the return data and the NO_PEER_COPY build. That gave us the two pieces we needed.

1. Your source build with -DGGML_CUDA_NO_PEER_COPY=ON reached "listening on" on the same Qwen4 model while the normal build hung during the first warmup forward. That points at the cross-device copy path on the host-expert slab. The delivery was trusting a successful VMM peer grant and issuing raw peer copies between the two RDNA2 cards even though a granted mapping does not guarantee that the peer DMA can complete on RDNA2 (your kernel log ends with ring sdma3 timeout and SMU No response). In r570 every cross-device copy touching slab or VMM memory stages through pinned host memory when either endpoint is RDNA2, or when the runtime reports no bidirectional peer capability for the pair. Same-device copies and the validated RDNA3/RDNA4 paths are unchanged.

2. The segfault in your NO_PEER_COPY build was real and is fixed too. GGML_CUDA_NO_PEER_COPY also sets the CUDA/HIP device's event capability to false (its event_new returns null), and the staged pipeline did not check that capability before using slot events, so the first staged split passed a null event into stage_wait. The pipeline now declines cleanly when a backend reports no event support, logs that at -lv 4, and uses the whole-split upload instead. We reproduced the exact ggml_backend_cuda_stage_wait crash on the r569 NO_PEER_COPY build and verified the fix.

Both changes are in release v20-c4b6890f8-r570 and the fork rdna-boosts branch is refreshed to that tag. The r570 container image build is queued behind the r569 build on the worker; you can use the r570 patch set or the fork branch now, and pull the r570 image when the worker publishes it. Please try your normal two-card container command again. If anything still hangs, reopen the issue with the -lv 4 log and the tag you ran.

Thanks,
the delivery maintainers
