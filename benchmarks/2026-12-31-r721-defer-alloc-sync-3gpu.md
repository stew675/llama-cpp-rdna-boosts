# r721 -- `-sm layer` multi-device alloc-sync deferral: 3-GPU regression fixed, default ON (`TODO` #512 retired)

**Change (block `0019`, `ggml/src/ggml-backend.cpp`):** with `GGML_SCHED_DEFER_ALLOC_SYNC` active, the two
blocking split-input copy fallbacks in `ggml_backend_sched_copy_input()` wait for every recorded copy-slot event on
their destination backend (`sched_defer_sync_copy_slots`) instead of calling `ggml_backend_synchronize(split_backend)`.
The full backend drain also waited the cross-device event the CURRENT graph had already queued on that stream,
which serialized 3-GPU pipeline stages; waiting all copy-slot events covers every in-flight graph without draining
the stream.  The switch is **default ON** since r721 (`=0` restores the pre-r705 full sync; unset/empty/`1` = on);
one-device and `-sm tensor` (Meta) remain inert; the one-time `-lv 4` census is
`GGML_SCHED_DEFER_ALLOC_SYNC: skipped the multi-device sync on a non-growing re-point (N async device(s))`.

## Measurements (gfx1201 `soar`, ROCm 10.2, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`, interleaved)

| shape | `=0` | default ON | delta |
|---|---:|---:|---:|
| 3x R9700 Flash-Next IQ3_XXS `-sm layer -b/-ub 2048 -p 8192 -n 128`, pp8192 | 2362.63 / 2419.95 t/s | **2904.72 / 2946.88 t/s** | **+23..+24 %** |
| same, tg128 | 46.45 / 48.18 t/s | **48.18 / 48.12 t/s** | parity (r705 regression was 48.27 -> 38.43/40.07) |
| 2x R9700 dense Qwen3.8-27B Q8_0 `-sm layer -b/-ub 2048`, pp8192 | 1909.38 / 1884.12 t/s | **2569.53 / 2550.83 t/s** | **+35 %** |
| same, tg16 | 18.87 / 18.89 t/s | 18.93 / 18.89 t/s | parity |
| 3x R9700 Qwen3.5-4B Q8_0 `-sm layer`, gate 95 tg128 | 91.97 t/s | 91.97 t/s | parity |

Greedy text identical off/on (`56c8c4e51a4c` on 2-device layer / 4B gate prompt), no GPU faults.  The r705 2-GPU
prefill wins (+21..+32 % across Flash-Next, dense 27B and Qwen4 host experts) are retained.

## Validation on tree `b8594d8cfde5a3914ed617cd6c5157b776e0bc46` (derived tip `463dca830`, release `v20-96585a55b-r721`)

`validate-set.sh` PASS; whole-set builds rc 0 on gfx1201/gfx1100/gfx1151; `check-shlib-symbols.sh` 16/16 all three;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; 3-device `-sm layer` `--ab GGML_SCHED_DEFER_ALLOC_SYNC=0` on Qwen3.8-27B Q8_0
(`--ctx 512 --chunks 4 --device 0,1,2 --sm layer`, base PPL 5.7876) **0.000000 / 100.000 %**;
`gate-sched-defer-alloc.sh` (gate 95) PASS all arms incl. 3-device rate threshold; `gate-sched-prefetch.sh` PASS
(3118 after-compute inputs, 0 with `=0`); `gate-two-lane-prefill.sh` PASS 15/15 (`86b7f9b5aa80`); coherence 4B
`7e6229b260f6` (soar), halo 4B `634 chars sha=56c8c4e51a4c`, fingon 9B `638 chars sha=67df5ccfa819`; GPU journals
clean.  Records: `WORKLOG.md` 261231.032, `INVARIANTS.md` r721,
`archive/work/pr-696-defer-alloc-sync-r701/RESOLUTION-R721.md`.
