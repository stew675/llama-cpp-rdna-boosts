# MTP host h-rows ingest: why is `LLAMA_MTP_DEV_ROWS=0` not reproducible? (OPEN, post-r473)

**Status: OPEN, non-default arm.** r473 ships the device h-rows ingest by default (block `0013`) because the
host feed is not reproducible under host-expert offload. This campaign is the follow-up: repair the host path
so the kill switch is safe and Windows/HIP users can choose the faster arm without a correctness hazard.
`INVARIANTS.md` r471 item 4 (corrected in r473), `benchmarks/2026-12-10-mtp-host-rows-repro.md`.

## Reproduce

```
MODEL  /llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf
FLAGS  -ngl 99 -sm layer -c 32768 -b 2048 -ub 2048 -ctk f16 -ctv f16 -fa auto
       -ncmoe 24 --limit-host-experts 8 -t 8
       --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0
       -p prompts/prose-rdna-boosts.txt -n 300 --seed 42 --temp 0 --single-turn --no-display-prompt
ENV    HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0
       OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 MOE_EXPERT_CACHE_MIB=8192
       LLAMA_MTP_DEV_ROWS=0          # the arm under test
```

`LLAMA_MTP_DEV_ROWS=0`: 4-8 distinct texts in 4-8 runs. Default (device): 16/16 one text.

## What the r473 pass ruled out (each with its arm)

* **The expert cache.** `MOE_EXPERT_CACHE_MIB=0` spreads (9 distinct/10 at `-ncmoe 24`, 8/8 at `-ncmoe 48`);
  `-ncmoe 8` is stable; `--spec-type none` is stable at 8192; `--spec-type ngram-simple` (verify width > 1,
  the same host experts) is stable.
* **Wrong or stale rows.** An instrument made the target's `h_nextn` device buffer and the host readback
  coexist, then compared every row the host feed uses against the device row the working path uses
  (including `pending_h`, with a mirrored upload). **Zero mismatches.** A wrong/stale row would show
  regardless of timing.
* **The upload.** The state input is written by `ggml_backend_tensor_set` (synchronous) in
  `llm_graph_input_embd_h::set_input` (`src/llama-graph.cpp`), not by an async copy.
* **The async input ring.** `GGML_CUDA_ASYNC_INPUT=0` and `GGML_CUDA_ASYNC_INPUT_BATCH=0` both still spread.
* **The nextn readback skip.** `LLAMA_MTP_TAIL_READBACK=0` still spreads.

**Invalid probe to not repeat:** enabling `llama_set_embeddings_nextn_dev` sets `write_h_nextn`, which
suppresses the host readback in `process_ubatch` (`if (nextn_rows && !write_h_nextn)`), so an arm that enables
the device buffer and still tries to use host rows feeds an unfilled buffer. Any A/B that needs both must
also force the host readback (`LLAMA_MTP_BOTH_ROWS` in the r473 probe branch, not shipped).

## Remaining hypotheses (next instrument)

With the values and the upload cleared, the difference is the **draft graph's host-input lifecycle**, not the
data:

1. The `mtp_h_input` graph input is a compute-buffer tensor written by a blocking `ggml_backend_tensor_set`.
   That is a default-stream copy, not ordered with the non-blocking compute stream. If the previous graph is
   still reading the same compute-buffer tensor when the next graph's `set_input` writes it, the input tears
   (the r473 `set_tensor_async` fixes exist for the same class). The device path reads `h_nextn_src` with
   `get_rows` and has no host input to tear.
2. The target graph's `write_h_nextn`-off path itself (the host readback changes the target's execution)
   rather than the draft state.

Cheap next tests, in order:
* After the ingest, read back the draft graph's `mtp_h_input` and compare it with the source rows. If it
  differs, (1) is confirmed.
* Add a `llama_synchronize(ctx_dft)` immediately before the next draft graph build (or a compute-stream
  synchronize in `set_input`) and re-run the host arm. If it stabilises, (1) is confirmed and the fix is an
  ordering fix, not a data fix.
* `GGML_CUDA_DISABLE_GRAPHS=1` already diverges (r471), so graph capture is not required to reach it.

Do not change the r473 default until the host path passes `scripts/gate-moe-residency-repro.sh` with
`LLAMA_MTP_DEV_ROWS=0`.
