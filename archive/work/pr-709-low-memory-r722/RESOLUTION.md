# PR #709 resolution -- ggml-cuda out-of-memory fail-soft for QSA3 scratch, graph instantiation and legacy pools (r722, 2026-12-31)

**Submission.**  Contributor PR #709 (`@briansp2020` / Brian, branch `wip/low-memory-r720`), two patches plus
README and logs, cut against r720 (also applying to r721).  Merged into `main` (`db64fab3`) for the formal
merged-PR acknowledgement; the submission directory was moved here whole (no stub), with the contributor's
README, two patches and `logs/r719-runs.log` preserved unedited.

**What it does.**

1. **QSA3 prefill scratch.**  `ggml/src/ggml-cuda/fattn-qsa3.cu` allocated its seven workspace blocks with
   `pool.alloc()`, which aborts on device OOM.  The workspace now probes each allocation through a new
   `ggml_cuda_pool::try_alloc()` (VMM and legacy pools; the debug pool also honours it), returns false without
   launching when a block cannot fit, and `fattn-qsa.cu` falls back to the existing VEC kernel that needs no
   scratch.  The context remembers the failing K/V length (`qsa3_nk_oom`) and retries the packed kernel after
   1024 launches (`qsa3_retry`); the first fallback of an episode logs one WARN, and a fit resets the latch so
   a later fallback warns again.  This is a memory-pressure fallback only: with memory to spare the packed
   path is unchanged and bit-identical.
2. **Graph instantiation OOM.**  `ggml/src/ggml-cuda/ggml-cuda.cu` wraps `cudaGraphInstantiate` in
   `ggml_cuda_graph_instantiate()`: on `cudaErrorMemoryAllocation` it refuses to synchronize if another thread
   is capturing (`ggml_cuda_lock_counter != 1`), otherwise drops the context's other captured graphs, releases
   legacy pool blocks cached by captures other than the current one (`release_idle`), and retries once.  The
   current capture's cached blocks (tagged with its `n_captures` id) are kept because its graph may reference
   them.
3. **Legacy pool cross-context reclaim.**  The legacy pool registers each live instance per device.  When its
   own flush + retry still OOMs, `ggml_cuda_pool_leg_release_others()` releases cached blocks held by other
   legacy pools on the device whose contexts last computed on this thread (a draft context after a long
   prefill is the reported case), then retries.  `compute_thread` is updated at graph compute and cleared in
   the context destructor; `GGML_CUDA_GRAPH_MEM_GEN=0` or an active capture disables the cross-context release,
   and `clear_pool()` bumps the device memory generation so those contexts recapture their graphs.  VMM pools
   are not cached blocks and remain unchanged; `try_alloc` is the VMM side of point 1.

**Assessment -- accepted; sound and verified, with polish and documented limitations.**

* The mechanisms are correct and fail-soft only: the default path with memory to spare is unchanged
  (`gate-prefill-logits.sh` canonical **0.000000 / 100.000 %**; `test-backend-ops -o FLASH_ATTN_QSA` **59/59**;
  coherence unchanged; MTP four-axis and `gate-spec-purity` unchanged; `gate-graph-replay-width` PASS).
* The QSA3 fallback really works on both pool families.  On gfx1201 / ROCm 10.2, Qwen4-35B-A3B Q4_K_M 1 GPU
  (`-c 131072 -b/-ub 4096 -fa on -ctk q8_0 -ctv q8_0 --fit on`, warmed with a 1201-token prefill, then
  `gpu-ballast --leave-free 0.10` and a 40 001-token request):
  * default VMM build: `ggml_cuda_flash_attn_qsa3: device 0: no memory for the scratch at 4096 K/V cells,
    using the slower kernel without scratch for now`, request completes (2889.5 t/s prompt), server alive;
  * legacy (`GGML_HIP_NO_VMM=ON`) build: same warning, request completes (2793.1 t/s prompt), server alive.
* The legacy cross-context reclaim really runs when a second (MTP draft) context has cached blocks: the same
  harness with `-md mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 3` logs
  `ROCm pool[0]: out of memory for 33.65 MiB, released 18.32 MiB cached by the other pools on the device,
  retrying` (and later 266.87 / 17.97 MiB releases), followed by the QSA3 fallback warning.
* **Residual, outside this change.**  At 0.10 GiB free the legacy MTP harness still aborts later in an
  unrelated allocation (`ggml_cuda_try_fuse`), and the contributor's `HSA_NO_SCRATCH_RECLAIM=1` workaround did
  not prevent that on this ROCm 10.2/gfx1201 shape (it was reported on ROCm 10.1; zero-free passes on 10.1).
  The contributor's table records the remaining "both commits" row aborting at the last request without that
  runtime knob.  This is recorded as a limitation and documented as a non-ggml runtime note, not claimed as a
  fix.  The legacy-only scope of points 2/3 (`release_idle` / cross-context reclaim) is also documented.

**Delivery polish.**

* `ggml_cuda_pool_debug::try_alloc()` implemented so every pool honours the new interface's nullptr-on-OOM
  contract.
* `ggml_cuda_pool_leg_release_others()` takes `ggml_cuda_lock` around the capture check, synchronize and
  release, so another thread cannot begin a capture between the check and the synchronize.
* The one-time graph-instantiation warning uses an atomic flag.
* `ENVIRONMENT.md` §12 records the contributor's `HSA_NO_SCRATCH_RECLAIM=1` runtime observation with its
  measured scope/caveat; `DIAGNOSTIC.md` §8/§1.1 notes the QSA3 and pool/graph OOM fallbacks (no new switch,
  no new env var, no new option/`#define`).

**Integration.**  PR #709 merged into `main` (`db64fab3`), submission moved whole to
`archive/work/pr-709-low-memory-r722/`.  Adapted patch committed on the fork (`a7d1c9ca6`, tree
`dde18b77f21fffd1aec52ec9963cb477419cd3c7`) and folded by `scripts/fold-into-blocks.py --fix-whitespace` onto
r721 (`base` `96585a55b`, old tip `463dca830`).  Last-touch owners were `0014` `common-context.cuh`, `0019`
`ggml-cuda.cu`, and the QSA files (`fattn-qsa.cu`, `fattn-qsa.cuh`, `fattn-qsa3.cu`).  The QSA files were
explicitly owned by **`0014`** together with `common-context.cuh` rather than their default last-touch (`0004` /
`0012`): the new `qsa3_nk_oom` / `qsa3_retry` context fields are introduced in `0014`, so placing the QSA
launcher changes in `0012` would have created a block-closure inversion (block `0012` using a field introduced
by `0014`).  No block added/renumbered/retired, `0300` unchanged, closure stayed 17 within ratchet 32, block
syntax 73 within 76.  Release `v20-96585a55b-r722`, tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7`, derived
tip `42ffd8504`.

**Validation (tree `dde18b77f21fffd1aec52ec9963cb477419cd3c7`, derived tip `42ffd8504`).**
`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32,
block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new, hub churn code-only 139 tokens added, credit
67 handles / 284 rows / 0 debt, numeric register 118 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`),
gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK all
three; `check-offline-tests.sh` PASS (4 environment-exempt); `check-windows-paths.sh` and
`check-windows-portability.sh` OK; `test-backend-ops -o FLASH_ATTN_QSA` 59/59 on gfx1201/gfx1100/gfx1151;
`test-thread-safety` (4 contexts on 4 threads) PASS; canonical `gate-prefill-logits.sh` **0.000000 /
100.000 %**; `gate-graph-replay-width.sh` PASS (default band replay reach, kill switch, default untouched,
pre-fill reach, journal clean); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `94d1f9071ec4`, bf16
`9fde951db8b9`); `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`); MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp`
all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`);
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0, 3-GPU tensor, q8_0 KV, TG 32.81 / 144.01 /
237.03 t/s); coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor), fingon 9B
`116 chars sha=0fcee4c7c9cb`, halo 4B `111 chars sha=7e6229b260f6`; low-memory fallback arms on gfx1201 VMM
default and legacy `GGML_HIP_NO_VMM=ON` build (logs and repro scripts in `logs/`); `gate-optional-build.sh` SKIP
(0 optional); `build-containers.sh --check-module --force` 11/11 arches; GPU journals clean on all three boxes.
Not run: NVIDIA/CUDA (no host); full `FLASH_ATTN_EXT` 8165/8165 was the contributor's gfx1100 arm and its
kernel surface is untouched here; the full no-free + `HSA_NO_SCRATCH_RECLAIM=1` pass remains the contributor's
ROCm 10.1 observation.  See `benchmarks/2026-12-31-pr709-low-memory-fallback.md`.

**Contributor follow-up (2027-01-01, PR #709 comment 8281851520).**  2x R9700 (`-sm tensor`, ROCm 10.2, legacy pool,
NemoChonk Nano 384K; local builds r720 + both PR commits and r707 + the legacy-pool commit only): with ~400 MiB
free per card the server passed 4/4 (two more 100K prompts, 15 tool calls, two chats at once); at 24-47 MiB free
per card the next 100K prompt completed and then 4/4 aborted in the first few tool calls with rocBLAS
`CUBLAS_STATUS_ALLOC_FAILED`, an allocation path PR #709 does not cover (`TODO` #515).  `HSA_NO_SCRATCH_RECLAIM=1`
made no difference in either case (consistent with the gfx1201 ROCm 10.2 arm here), and `hipMemGetInfo` reported 0
free while sysfs `mem_info_vram_used` still showed ~400 MiB available.  Recorded as the contributor's arms, not
reproduced here; documented in `ENVIRONMENT.md` §12 and `INVARIANTS.md` r722, with the rocBLAS residual tracked in
`TODO` #515.
