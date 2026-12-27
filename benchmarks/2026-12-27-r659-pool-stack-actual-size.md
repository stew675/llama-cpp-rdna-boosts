# r659: `pool_stack_push` records the pool's `actual_size` -- issue #668 (MMB k-quant dead pool allocations on odd prefill batches)

**Issue:** https://github.com/stew675/llama-cpp-rdna-boosts/issues/668 (reporter `@geekyjackson`, gfx1100).
**Model:** `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (the K-quant MMB activation dimensions are K=6656 and K=19968).
**Tree:** `9dc4b25ed16414e8d4f1988fda0c331a4810b83f` (derived tip `2580f1885`, release `v20-9c6a37dab-r659`).
**Blocks changed:** `0000` (blank line at EOF in `gated_delta_net_chunked_bf16.cu`), `0006`
(`mmb_fp8_act_acquire`), `0012` (`hyperconn.cu` base copy), `0014` (`pool_stack_push` contract comment +
`bf16_src1_cache_put`), `0016` (`mmb_cache_insert` + `ggml_cuda_mmb_slot_reserve`).

## Mechanism

`ggml_backend_cuda_context::pool_stack_push()` stored a requested byte count, while the pool rounds each
allocation to its own extent and returns that extent in `ggml_cuda_pool_alloc::actual_size`:
`ggml_cuda_pool_vmm` rounds to 128 B, the legacy pool rounds `1.05 * size` up to 256 B, and a wide-band block
returns its request.  `is_newest(ptr, size)` compares `ptr + size` with `pool_addr + pool_used`, and
`ggml_cuda_pool_alloc`'s destructor frees with `actual_size`.  If `pool_stack_push` records the requested size
instead of `actual_size`, a killed cached block whose requested size is not the pool extent fails `is_newest`,
never pops, and stays dead until `pool_stack_release_all()` at graph end.

The MMB K-quant activation cache (`mmb_fp8_act_acquire`) computes `total_bytes = scale_off + (K>>6)*T*8` with
`scale_off = align256(T*K)`.  For K=6656 this is `7488*T`: odd `T` leaves 64 B modulo 128, so every odd prefill
batch allocated a block that could not be reclaimed when the cache evicted it.  On `Muse-Glimmer-1.5-30B` an
odd batch left 131 dead allocations in the reporter's gfx1100 runs (1522.6 MiB at batch 923, 3343.7 MiB at
2027), exhausting VRAM at the `q8_1_cache_get` allocation after prefill.  `GGML_CUDA_MMB_KQUANT_I8=0` avoided
the MMB k-quant activation cache, which is why it worked around the OOM.

## Pre-fix reproduction (gfx1201, primary box, r658 build)

`HIP_VISIBLE_DEVICES=1 GGML_CUDA_POOL_STACK_CENSUS=1 llama-cli -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -ngl 99
-f prompt.txt -n 1 -c 4096 -b 2048 -ub 2048 --seed 42 --temp 0 --no-display-prompt --single-turn --no-warmup -lv 4`

The 859-token prompt was split by the CLI server into a 146-token graph and a 709-token graph (odd):

```
task.n_tokens = 859
cached n_tokens = 146
POOL_STACK_CENSUS dev=0 live=2 dead=139/1210.1 bytes=1230.3 MiB | hc=0/0.0 made=0 mmb=2/20.3 bf16=0/0.0
```

An even 960-token prompt (remaining 810-token graph) read `dead=0/0.0`.  This matches the reporter's table:
2048/630 (even) `dead=0`, 923/2027 (odd) `dead=131`.

## Fix and verification

All five `pool_stack_push` call sites now pass the allocation's `buf->actual_size`:
`mmb_fp8_act_acquire` (`0006`), `hyperconn.cu` base copy (`0012`), `bf16_src1_cache_put` (`0014`),
`mmb_cache_insert` and `ggml_cuda_mmb_slot_reserve` (`0016`).  `pool_stack_push`'s parameter and a comment in
`common-context.cuh` state the contract.

After the fix, the identical 859-token/709-token graph reads:

```
POOL_STACK_CENSUS dev=0 live=2 dead=0/0.0 bytes=20.3 MiB | hc=0/0.0 made=0 mmb=2/20.3 bf16=0/0.0
```

`GGML_CUDA_MMB_KQUANT_I8=0` and the default build generate the same greedy text on Glimmer (`72 chars
sha=11feb1a77b52`), and the primary coherence arm is unchanged (`Qwen3.5-4B Q8_0`, `111 chars
sha=7e6229b260f6`).  Canonical prefill-logit gate (`NemoChonk MXFP4 2-device tensor q8_0 --ctx 512 --chunks 2
--ub 2048`, pinned, vs the recorded r656 base): **0.001165 / 99.216 % PASS**, GPU journal clean.

## Cross-arch and checks

- gfx1100 (`fingon`) and gfx1151 (`halo`): whole-set `all` build rc 0 at derived tip `2580f1885`; the same Glimmer 859-token prompt (odd 709-token graph) read `dead=0/0.0 bytes=20.3 MiB` on both; coherence gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`.

- `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree `9dc4b25ed16414e8d4f1988fda0c331a4810b83f`,
  whitespace check 15, closure 17 within ratchet 32, block syntax 73 within 76, hub churn OK, credit 0 debt,
  numeric register 62 rows).
- `scripts/check-patch-whitespace.sh` rejects the old block `0000` commit (`new blank line at EOF`) and passes
  the new chain; `make-patches.sh` and `validate-set.sh` both run it.
- `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt);
  GPU journal clean.
