# mmproj-mmap: map a CPU-resident multimodal projector from its file instead of reading it into memory

**Upstream PR candidate**, prepared 2026-12-15 in the delivery's r534 promotion of contributor PR #511
(`@ioctlLR`, merged into the delivery and folded into block `0018`).  Cut against plain `ggml-org/llama.cpp`
**`8e821c729`** (the delivery's fork point); `git apply --check` is clean there.  **Not filed.**

`UPSTREAM-PR-mmproj-mmap.patch` is one commit.  Its sha256 is
`76e1954f820c6270dcf345e9cc56ffac6f181636ab366c332e5b35102f49b77b`.  The commit is authored by Andrew Ward
(`1795310+ioctlLR@users.noreply.github.com`) with the submitted `Co-Authored-By: Claude Opus 5.5
<noreply@anthropic.com>`, and carries the delivery's two fold corrections (below).  Note: llama.cpp's own
`AGENTS.md` at this base asks for `Assisted-by:` rather than `Co-authored-by:`; whoever files this should follow
the base's rules of the day.

## What it does

With the multimodal projector on the CPU (`--no-mmproj-offload`), `mtmd` reads the projector's weights into an
anonymous heap buffer: ~641 MiB for a 642 MiB F16 mmproj, ~0.9 GiB for a BF16 one, unreclaimable for the life of
the process.  `mtmd_map_cpu_weights()` maps the file (`mmap(PROT_READ | PROT_WRITE, MAP_PRIVATE)`) and points a
CPU host-pointer buffer (`ggml_backend_dev_buffer_from_host_ptr`) at the tensor span, with one
`ggml_backend_tensor_alloc` per tensor; `mtmd_model::data_map` (a `shared_ptr`, declared before `ctx_data` and
`buf`) unmaps last.  Default ON where it applies; `MTMD_MMAP=0` restores the read path.

Only when the projector's buffer type is the CPU device's default buffer type and that device can wrap a host
pointer; Linux and macOS only; a tensor without a file offset, a GPU-offloaded projector and every other OS keep
the read path.  Every tensor's file offset must sit on the buffer type's alignment.

## The delivery's fold corrections (in this patch)

* **Alignment is checked before the host-pointer buffer is created.**  The submitted form called
  `ggml_backend_dev_buffer_from_host_ptr(dev, base + lo, ...)` before checking any alignment;
  `ggml_backend_cpu_buffer_from_ptr()` asserts `(uintptr_t)ptr % TENSOR_ALIGNMENT == 0` (32), so a legal GGUF
  whose `general.alignment` is 16 (or 8) and whose data section lands 16 mod 32 aborted (SIGABRT, exit 134)
  instead of falling back to the read path.  Reproduced with a rewritten `mmproj-F16` (`general.alignment=16`,
  data offset 18032 = 16 mod 32) on the submitted build.  Every tensor's absolute offset is now rejected
  (`it->second % align != 0`) before the mmap/buffer, and `base + lo` is re-checked after the mmap.
* **The mapped path reports completed load progress.**  The read loop drives `progress_callback` to 1.0; the
  mapped path returned without a call, so the server's mmproj load progress never reached 100 %.  It now calls
  `progress_callback(1.0f, ...)` and honours a `false` return as a cancel, like the read loop.
* A DBG line for the mapped path (the shared `else` printed "no_alloc is set" when the context had in fact
  been mapped).

## Validation on the delivery tree (gfx1201, ROCm 10.2, 2026-12-15)

`scripts/gate-mtmd-mmap.sh` (gate 69, the delivery's gate for this feature) on `Qwen3.5-4B-Q8_0` +
`mmproj-F16` (642 MiB) with `--no-mmproj-offload`:

* default arm logs `641.26 MiB of CPU weights mapped from the file`; `MTMD_MMAP=0` logs none;
* greedy text identical across both arms (`9e2be0712272` at 48 tokens on the gate image), and the misaligned
  fixture loads through the read path with the same text;
* peak RssAnon `1 525 168 kB` (`MTMD_MMAP=0`) -> `868 512 kB` (default) = **-641.3 MiB**, RssFile
  `927 668 kB` -> `1 584 268 kB` (+641.3 MiB); on the server arm with the model loaded: RssAnon 1 490 -> 848 MiB,
  same encode time (8.59 vs 8.57 s);
* the submitted (pre-correction) build on the misaligned fixture aborts (exit 134,
  `ggml_backend_cpu_buffer_from_ptr` <- `load_tensors`) -- the negative control for the fallback arm.

## Not validated here

* Unadulterated upstream: only `git apply --check` clean on `8e821c729`; no CPU build or run was made in an
  upstream tree (the delivery's block `0018` carries the same diff plus the model scan).
* macOS; a GPU-offloaded projector (inert by design); the cold first image after the page cache dropped the
  file (the mapped and read arms both fault it from disk; no timing claim is made).
