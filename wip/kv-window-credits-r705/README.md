# Windowed KV: a slide keeps the VRAM it releases

Fixes an intermittent abort with `--kv-window` on a full card: `grow_regions` ... `growth refused ... the VRAM mapping
could not be committed (free device memory)`.

`0001-*.patch` applies to r705 (tree `27d7f748d03a`) and gives tree `5b0623e2f223`.

## Cause

A slide moves the oldest cells of the window to system RAM and maps new cells in VRAM. The VRAM of the moved cells went
back to the driver, and a workspace pool could take it before the window needed it again.

## Change

- `ggml-cuda-vmm-region.cu`: the region keeps the released VRAM as credits (plain allocations) and frees them, oldest
  first, right before it creates a device mapping.
- `ggml-cuda.cu`, `ggml_backend_cuda_kv_region_grow_cells`: move the newly spilled cells of every tensor first, then map.

## Test

7900 XTX, ROCm 10.1, built with `GGML_HIP_NO_VMM=ON`.

    LLAMA_SERVER_LAZY_IDLE_SLOTS=0 LLAMA_MTP_SPARSE=0 GGML_CUDA_MOE_KQ_I8_IQ=0 GGML_CUDA_MMB_Q80_I8=0 GPU_MAX_HW_QUEUES=2 \
    llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -fa on -ngl 99 -ctk q8_0 -ctv q8_0 \
      -c 262144 --kv-window 196608 -np 2 --kv-unified --spec-draft-kv-window 16384 --cache-ram 8192 --jinja \
      --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-mtp-vocab 98304 --port 8094

- `logs/rep6.py`: the long test. Aborts: r702 stock 3 of 5, patch 0 of 5; r704 stock 2 of 3, patch 0 of 3
  (`logs/runs.txt`, one abort in `logs/abort-r704.txt`).
- `logs/ex.py`: greedy replies with `-c 24576` or `-c 32768`, `--kv-window 8192`, `LLAMA_KV_STAGE_VERIFY=1` and
  `LLAMA_KV_REGION_TRACE=1`: 5 of 5 equal to stock (`logs/exact.txt`).

Both scripts read their prompts from a llama.cpp source tree in the current directory. The prompt text sets the token
counts, so another tree gives slightly different numbers.

Not tested on RDNA4, on more than one GPU or with the VMM pool.
