# PR #697 -- windowed KV slide credits, VMM-handle retainer and pool reclaim (r707, 2026-12-30)

**Contributor PR:** [#697](https://github.com/stew675/llama-cpp-rdna-boosts/pull/697) (`@briansp2020`, branch `wip/kv-window-credits-r705`, base r705).  Merged into `main` (`6fc91cb8`) for the formal acknowledgement; submission archived at `archive/work/kv-window-credits-r705/RESOLUTION.md`.

## Claim and verification

With `--kv-window`, a slide's device->host flip released VRAM back to the driver, where workspace pools could take it before the region's next device mapping; on a full card `grow_cells` refused the mapping and aborted (`growth refused ... free device memory`).  The contributor's evidence (7900 XTX, LINUX, ROCm 10.1, `GGML_HIP_NO_VMM=ON`, Qwen4-35B-A3B UD-IQ4_XS + MTP, q8_0 KV, `-c 262144 --kv-window 196608 -np 2 --kv-unified`) is internally consistent: r702 stock 3/5 aborts vs patch 0/5; r704 stock 2/3 vs patch 0/3; greedy replies identical 5/5 at `-c 24576` and `-c 32768` (`--kv-window 8192`, 44 host mappings).  The submitted patch applied cleanly to r706 (`27d7f748` -> `5b0623e2` on r705) and matched its diffstat (+94/-28, 2 files).  It explicitly did not test the VMM pool.

## Integration finding and adaptations

On the delivery default (`GGML_HIP_NO_VMM=OFF`, VMM workspace pool), the submitted plain-`cudaMalloc` credits retained ~52 MiB of the window's precommit/grid-rounding cushion and the `gate-kv-residency.sh --window-only` 64 MiB `rrestore` arm failed deterministically in `ggml_cuda_pool_vmm::alloc` (`cuMemCreate(6 MiB)` at 42 MiB reported free) after a correct 0-refused-write restore.  Adaptations:

* Credits are **VMM physical allocation handles** (`CUmemGenericAllocationHandle`, `cuMemCreate`/`cuMemRelease`) in the same allocator as the region's mappings and slide reserve, not `cudaMalloc` blocks.
* `ggml_cuda_vmm_region_reclaim_credits(device, bytes)` releases oldest credits across live regions on the device; `ggml_cuda_pool_vmm::alloc` calls it when its own `cuMemCreate` fails, retries once, then uses the existing wide-band fallback/abort.  At 64 MiB free the restore arm logs `reclaimed 8.00 MiB of slide credits for a 6.00 MiB request` and completes.
* `LLAMA_KV_REGION_DEBUG` logs `slide credit taken/spent/freed`; the VMM selftest checks a flip credits `u2` bytes and a device mapping spends them; `gate-kv-residency.sh --window-only` asserts `wspill` logs credits taken/freed while `wres` logs none.  Pre-fix r706 fails these assertions and the 64 MiB restore arm.

## Validation (tree `1174918da9fd52e1664c9b64548d4e37985e3d44`, derived tip `41c967993`, release `v20-96585a55b-r707`)

* `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 275 rows / 0 debt, numeric register 109 rows); `check-gen-docs.sh` OK; `check-windows-portability.sh` / `check-windows-paths.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `gate-optional-build.sh` SKIP.
* Whole-set build rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three.
* `gate-kv-residency.sh --window-only` PASS gfx1201: selftest PASS both quarantine states; window `wref == wres == wspill be904e86f248`, 16 flips / 64 MiB host, 16 credits taken and freed, `wres` 0; restore holder 27524 MiB, restored 24392 tokens, ref/restored `605ada875848`, 0 refused writes, reclaim 8 MiB; stage `865b41ce941e`; sstale `10cb3f2e2d08`/`81eb31796938`; faults 0, journal clean.  PASS on gfx1100 `fingon` with `MODEL_WIN=Qwen3.5-9B-Q8_0`: holder 15700 MiB, restored 24392 tokens, ref/restored `6cdf9720a759`, 0 refused writes, 16 credits.  Selftest PASS gfx1151 `halo`.
* `gate-kv-window-split.sh` PASS gfx1201: 3/2/1-device, uneven split, MTP acceptance 0.40476, `-c 1048576` big2, fit arms; `win3 057ea27b1009`, `win2 7a7430617465`, 32 flips/device, journal clean.
* `test-kv-cache` PASS.  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  Coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor, and halo); 9B Q8_0 `116 chars sha=0fcee4c7c9cb` (fingon).
* MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes: R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6` (draft gen 208.1/194.7/231.9/255.8 vs none 114.3/111.5/114.0/114.6 t/s).  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (27B Q8_0, q8_0 KV) rc 0 (TG 19.10 / 72.90 / 131.77 t/s).  `gate-host-pool.sh` 64/64 (`156 chars sha=83d058e8af9c`); GPU journals clean.
