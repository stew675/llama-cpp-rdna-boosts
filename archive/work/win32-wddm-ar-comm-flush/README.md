# win32-wddm-ar-comm-flush — PROMOTED at r466 (2026-12-09); this is the campaign record, not a live WIP

> **PROMOTED (r466, 2026-12-09) from contributor PR #465 (`@zhq445078388`)**: the submitted patch is now an
> amendment to three LAYER blocks, with each hunk placed in the block that materialises its region -- `0000`
> (`ggml_backend_comm_flush_t` in `ggml/include/ggml-backend.h`, plus the Meta backend's optional field, registry
> lookup and two call sites), `0002` (the multi-chunk AR queues every rank under `_WIN32`) and `0007`
> (`ggml_backend_cuda_comm_flush` and its `_WIN32 && GGML_USE_HIP` registry entry, beside the comm collectives whose
> region that block owns).  The shipped form is the blocks; `README-submitted.md` below is the PR's own record,
> reproduced unchanged, and the submitted patch file is NOT kept here because nothing in it shipped verbatim (the
> streams moved to `p->compute[i]` at r465 and the interface went from a bare function pointer to a typedef).
>
> **What the review found.**  Every claim that can be checked on this box holds: the patch applied at zero offset
> and zero fuzz on the r465 tree `3a907640`; `ggml/src/ggml-backend-meta.cpp` is byte-identical between r462 and
> r465 (tree-compared); the r462 -> r465 adaptation is a 1:1 substitution (`ggml_cuda_ar_allreduce` fills
> `p->compute[i]` from exactly `cuda_ctx->stream()`); the Windows default chain really is the internal pipeline
> (`comm_init` takes `comm_init_internal` off `__linux__`), so `ar_pipeline != nullptr` is the right key; a
> mixed-architecture set has no internal pipeline, so the flush never reads a foreign backend context; the chunked
> AR flush is inert at the default 1 MB threshold on 2 devices (`use_copy_engine` takes >= 1 MB, `max_chunk_elems`
> is 1 MB/type_size) and fires on 3+ devices, which have no copy engine; and `#if defined(_WIN32) &&
> defined(GGML_USE_HIP)` keeps the whole implementation out of a Linux or CUDA build.
>
> **Two claims were imprecise, and the record says so.**  (a) The PR's "zero Linux/CUDA code movement" is true of
> behaviour, not of text: `ggml-backend-meta.cpp` is shared code, so a Linux build does carry the new field, the
> registry lookup and two null checks.  (b) "1 non-blocking query per GPU per graph" is two sites per graph (the
> end of `graph_compute` and the top of `synchronize`), both needed.  The shipped form also takes a
> `ggml_backend_comm_flush_t` typedef in `ggml/include/ggml-backend.h` beside its three siblings, instead of the
> submitted bare `void (*)(void *)` cast, and the comments are one sentence per line (delivery style).
>
> **Measured here (gfx1201, 2x/3x R9700, Qwen3.8-27B Q4_K_M `prose-rdna-boosts.txt`, `-n 64 --temp 0 --seed 42`).**
> Bit-identical to r465 in all three arms: 312 chars `b7d3240392d5` (2-device `-sm tensor`), 311 chars
> `296683964c94` (3-device `-sm tensor`, the chunked path) and 322 chars `be1638008544` (2-device `-sm layer`).
> Prefill logits `-0.000000 / 99.995 %` on Qwen4-35B-A3B Q8_0 at `-dev 0,1,2 -sm layer -ch10 --ctx 8192` against
> the recorded base, kernel journal clean; `gate-optional-build` (gate 47) PASS on the re-cut optional tree
> `5215b3728`; `-o CONCAT` 253/253; `validate-set`, `check-gen-docs`, `check-windows-portability`,
> `check-windows-paths`, `check-shlib-symbols` (16 libraries) and `check-credit` OK.
>
> **The Windows arms are the contributor's, and only theirs.**  Their box: Windows 11, 2x R9700 gfx1201, driver
> `32.0.32029.2010`; a 2x2 `amdhip64_7.dll` cross-swap (r114 passes on both runtimes, r462 fails on both, so it is
> neither the ROCm line nor the driver), a release bisection (r114/r116/r131/r142 clean; r176/r223/r258/r266 pass a
> short prompt and hang a 16k prefill; r412/r462 fail at 33 tokens), and post-fix runs with 0 internal-AR warnings
> and 4/4 greedy `sha256` parity against a pure copy-engine reference at 61.5K, 1 GiB-chunked 128K/256K/1M prefill,
> and the `draft-mtp` verify arm that used to hang.  Their runtime was r462 plus the 1:1 adaptation; this repo has
> no Windows host, so the WDDM behaviour is their measurement and the neutrality arms above are this box's.  Which
> delivery release moved the behaviour is not identified by the bisection, and the fix deliberately makes the
> host/queue ordering explicit rather than restoring the old one.
>
> Engineering facts: `INVARIANTS.md` r466.  Per-block notes: `patches/README.md` blocks `0000`/`0002`/`0007` and the
> 261209.009 amendment.  Credit: `CONTRIBUTORS.md` (PR #465, `co-author`).  The dated record: `WORKLOG.md`
> 261209.009.

