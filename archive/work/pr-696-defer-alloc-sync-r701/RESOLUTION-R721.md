# PR #696 follow-up -- r721 `TODO` #512 resolution: 3-GPU decode regression fixed, deferral default ON

**Outcome:** the r705 3-GPU `-sm layer` Flash-Next decode regression (-17..-20 %, tg128 48.27 -> 38.43/40.07 t/s)
was caused by the r705 adaptation's full-backend `ggml_backend_synchronize(split_backend)` in the two blocking
`ggml_backend_sched_copy_input()` fallbacks.  A full backend synchronize waits the cross-device event the CURRENT
graph has already queued on that stream, serializing pipeline stages on 3+ devices.  r721 replaces it with a wait
on every recorded copy-slot event of the destination backend (`sched_defer_sync_copy_slots`) -- each event is
recorded after its graph's last split on that backend, so all non-NULL slot events cover every in-flight graph
(the race guard the skip needs when a non-growing re-point moves an input copy onto memory an older graph reads)
without draining the stream.  `GGML_SCHED_DEFER_ALLOC_SYNC` is now **default ON** (`=0` is the kill switch
restoring the pre-r705 full sync); one-device and `-sm tensor` remain inert.

**Measured (gfx1201 `soar`, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`):** 3x R9700
Flash-Next IQ3_XXS `-sm layer -b/-ub 2048 -p 8192 -n 128`: pp8192 `=0` 2362.63/2419.95 -> default ON
**2904.72/2946.88 t/s (+23..+24 %)**, tg128 46.45/48.18 -> **48.18/48.12 t/s (parity)**; 2x R9700 dense 27B Q8_0
pp8192 1909.38/1884.12 -> **2569.53/2550.83 (+35 %)**, tg16 parity; gate 95 3-device 4B tg128 91.97 -> 91.97 t/s.
Text identical and no GPU faults.  Gate 95 `scripts/gate-sched-defer-alloc.sh` extended to default-ON expectations
plus the 3-device tg128 rate threshold (`RATE_MIN_PCT`, default 90 %).  Numeric register row
`r721-sched-defer-alloc-sync` (`exact`, 3-device layer KLD **0.000000 / 100.000 %**, base PPL 5.7876).
`TODO` #512 retired.  Release `v20-96585a55b-r721` (tree `b8594d8cfde5a3914ed617cd6c5157b776e0bc46`, derived tip
`463dca830`).
