# The split-input prefetch's post-compute pass: a CPU split's input copy is queued, not synchronized (r458)

**Date:** 2026-12-08 · **Box:** gfx1201, 1× and 2× R9700 (32 GiB), ROCm 10.2.0 · **Issue:** GitHub #434
(`@Radu0120`, a Windows HIP report) · **Blocks:** `0000` · **Gate:** `scripts/gate-sched-prefetch.sh`

## What was wrong

`ggml_backend_sched_prefetch_inputs` prefetches the NEXT split's host-destined inputs with `get_tensor_async` and
one per-backend event, so the next split waits on a copy already in flight instead of synchronizing the source
device.  It declined every input the CURRENT split produces (`written`), because the copy must be ordered after the
work that fills it.

Under a routed MoE with CPU-resident experts, that declined case IS the CPU split's input: the GPU split before it
produces the routed activation.  So each hosted layer's input copy took `copy_input`'s synchronous fallback --
`ggml_backend_synchronize(source)` (a FULL source-device drain) plus a blocking copy -- once per input.  A
`sched` census (scratch tree instrumentation, issue #434's reproduction) read, per decoded token at `-ncmoe 8`,
`MOE_EXPERT_CACHE_MIB=0 GGML_MOE_HOST_OFFLOAD=0`:

```
xfer census graph: copy_input=30 nowait=0 sync_src_fallback=16 prefetch=0 host_read_sync=9 d2h_bytes=65792
xfer pf reasons: no_async=9 flag_input=0 other_backend=0 not_host=0 usage=0 written=16
```

16 source synchronizes + 16 blocking copies per token; the prefetch declined 16 inputs per graph, all of them via
`written`.

## The fix

A second prefetch pass, after the split's compute is enqueued, takes the inputs the split produces: the same
`get_tensor_async` calls, stream-ordered behind that compute on the same stream, and the prefetch event is recorded
after the second pass so the next split waits on **one** event for both.  The pass also takes the input loop's own
`hv_tensor_requires_copy` rule, and it declines a Meta (`-sm tensor`) backend -- see *Scope* below.

After (same census, same arm):

```
xfer census graph: copy_input=30 nowait=0 sync_src_fallback=0 prefetch=16 host_read_sync=9 d2h_bytes=0
```

## Rates

`llama-bench -p 0 -n 2000 -r 2`, 3 interleaved rounds per arm, `ROCBLAS_USE_HIPBLASLT=0`,
`MOE_EXPERT_HEATMAP=load`; arms are the r457 build and the r458 build (same flags otherwise).

| shape | r457 tg2000 | r458 tg2000 | Δ |
|---|---:|---:|---:|
| Qwen3.6-35B-A3B Q4_K_M, 1 device, `-ncmoe 8`, `MOE_EXPERT_CACHE_MIB=0 GGML_MOE_HOST_OFFLOAD=0` | 82.91 | 92.20 | **+11.2 %** |
| Qwen3.6-35B-A3B Q4_K_M, 1 device, `-ncmoe 0` (no CPU split) | 113.4 | 113.4 | 0.0 % |
| Qwen3.6-35B-A3B Q4_K_M, 1 device, `-ncmoe 8`, expert cache ON (the default path) | 102.5 | 102.2 | −0.3 % (inside the spread) |
| qwen4exp 35B-A3B Q8_0, 2 devices `-sm tensor -ncmoe 8`, cache off | 69.05 | 69.81 | +1.1 % on a build that deferred here; **neutral in the shipped build** (see Scope) |

`pp512` was flat in every arm.  The shape-dependence is the mechanism: the drains are a fixed per-token cost, so
they are a large share of a 82 t/s decode and a small one of a qwen4 decode dominated by the PLE host gather and
the host expert stream.  **A `-ncmoe` rate is only readable at a long generation** (`-n 2000` here): at `-n 128`
the same pair reads +6-10 % with a spread that can swallow the difference.

## Neutrality (the arms a text hash CAN see)

Same-seed greedy, no `-lv`, `scripts/extract-generated.py`:

| arm | r457 | r458 |
|---|---|---|
| Qwen3.5-4B Q8_0, 3 devices `-sm tensor` | `111 7e6229b260f6` | `111 7e6229b260f6` |
| Qwen3.6-35B-A3B Q4_K_M, 2 devices `-sm layer -ncmoe 8`, cache off | `110 461ca8cd0e88` | `110 461ca8cd0e88` |
| Qwen3.6-35B-A3B Q4_K_M, 2 devices `-sm layer -ncmoe 8`, cache ON | `110 461ca8cd0e88` | `110 461ca8cd0e88` |
| qwen4exp 35B-A3B Q8_0, 2 devices `-sm tensor -ncmoe 8`, cache ON | `122 0c07985c4e22` | `122 0c07985c4e22` |
| qwen4exp + `draft-mtp -n 2` (acceptance 12/20, mean 2.20) | `122 0c07985c4e22` | `122 0c07985c4e22` |
| the gate's own hosted arms (`GGML_SCHED_PREFETCH_AFTER` on/off) | — | `1163 dcffcd16611f` both |

`scripts/gate-prefill-logits.sh` on the 27B Q8_0 point: **0.000000 / 100.000 %** (the logits do not move at all).
`scripts/gate-host-pool.sh`: 11/11 arms byte-identical.  `gate-optional-build.sh` PASS on tree `4e17a7278`.

## The tensor split (r459): the same fault, and the planner change that reaches it

`-sm tensor` had the same fault -- the Meta backend's iface has no `cpy_tensor_async`, so a CPU split's input took the
same `ggml_backend_synchronize(source)` plus blocking copy, once per input.  The r458 cut declined the deferred pass
there because `ggml_backend_meta_split_plan` aborted on a VIEW of a just-computed tensor: a split state is established
per graph NODE, and a reshape view of one has none (`GGML_BACKEND_SPLIT_AXIS_UNKNOWN`, axis 99,
`attn_post_norm-39 (reshaped)`, `ne = [2048 1 0 1]`).  r459 plans that window against the base (exact: the planner
already requires a non-MIRRORED tensor to be contiguous) and skips a **zero-byte** input, which the decode arm needed
separately (`ne = [2048 0 1 1]`, a zero-row ubatch that still carries the graph's shape).

| shape | r458 (meta declined) | r459 | Δ |
|---|---:|---:|---:|
| 35B-A3B Q4_K_M, 2 devices, `-sm tensor -ncmoe 8`, cache off, `-n 2000` | 86.73 | **88.06** | **+1.5 %** |
| the same on ONE device (the r458 win, unchanged by r459) | 92.4 | 91.4 | inside the spread |

Neutrality: one same-seed greedy text across `-ncmoe 8` and `-ncmoe 2`, cache on and off, on `-sm tensor`
(`110 461ca8cd0e88`) and for qwen4exp Q8_0 (`122 0c07985c4e22`); `tests/test-backend-meta-plan` **26/26**; the
`-sm tensor` prefill-logit point **0.000000 / 100.000 %** against a base recorded from the r458 build;
`gate-meta-slot.sh`, `gate-seqpar.sh` and `gate-host-pool.sh` PASS.

## Scope at r458 (superseded by r459): a Meta backend was declined (and why)

The post-compute pass is skipped when the SOURCE backend is the Meta (`-sm tensor`) backend.  Its piecewise host
read is planned from the tensor's own split state, and a split state is never established for a **view** of a tensor
the graph has just computed: measured on gfx1201, `-sm tensor -ncmoe 8`, `MOE_EXPERT_CACHE_MIB=0`, a prefill-width
ubatch aborts in `ggml_backend_meta_split_plan`

```
fatal error: split_plan axis=99 ne=[2048 1 0 1] type=0 view=1 name=attn_post_norm-39 (reshaped)
```

(`axis=99` = `GGML_BACKEND_SPLIT_AXIS_UNKNOWN`).  So a tensor split keeps the synchronous fallback -- i.e. r457's
behaviour -- and is neutral here; `-sm layer` and single-device shapes, which is where a CPU split lives on every
configuration this delivery validates, take the deferred pass.  Making the Meta reader handle that view is its own
change, not a side effect of this one.

## Recipe

```bash
# the win (one device, cache off, a real hosted set)
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=0 GGML_MOE_HOST_OFFLOAD=0 ROCBLAS_USE_HIPBLASLT=0 \
  MOE_EXPERT_HEATMAP=load ./build-rocm/bin/llama-bench \
  -m /llm/models/Qwen3.6/35B-A3B/Q4_K_M/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -p 0 -n 2000 -r 2 -fa on -ctk q8_0 -ctv q8_0 -ncmoe 8
# the same with GGML_SCHED_PREFETCH_AFTER=0 is the r457 arm

# the census (needs -lv 4; it is NOT a text arm)
HIP_VISIBLE_DEVICES=0 MOE_EXPERT_CACHE_MIB=0 GGML_MOE_HOST_OFFLOAD=0 GGML_SCHED_PREFETCH_LOG=1 \
  ./build-rocm/bin/llama-cli -m <the same GGUF> -ngl 99 -ncmoe 8 -fa on -f prompts/code-python.txt \
  -n 32 --single-turn --no-display-prompt -lv 4 | grep 'prefetched'
```
