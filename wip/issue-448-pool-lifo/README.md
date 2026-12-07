# issue-448 — the pool_stack LIFO violation on cross-node bf16_src1 cache misses

> **OPEN — draft PR for [#448](https://github.com/stew675/llama-cpp-rdna-boosts/issues/448).**
> Deterministic first-prefill abort (`pool free OUT OF ORDER`) loading
> `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (IQ3_XXS + Q8_0 ngram table) on the r442
> build. Full analysis, backtrace and repro live in the issue. One commit, 4 files,
> +58/−10, verified on gfx1201 (RDNA4).

## The bug and the fix

`pool_stack_pop_dead` freed a killed bf16_src1 cache block even when plain untracked
temporaries (mul_mat_id's `ids_buf_dev` / `src1_sorted` / `dst_sorted`) sat above it in
the VMM bump pool, tripping the VMM free's own LIFO contract. The r414 in-scope clear
only covers blocks allocated within the same scope — not cross-node cache misses where
the killed block has newer untracked allocations above it.

The fix (single commit, `0001-*.patch`):

- `block_is_at_top(ptr, size)` virtual on `ggml_cuda_pool` (default `true` — leg/debug
  pools are order-free); the VMM override returns `true` for wide-band members and
  otherwise `ptr + size == pool_addr + pool_used`, mirroring the VMM free's own LIFO
  assert.
- `pool_stack_entry` now carries `{pool, block, size}`; `pop_dead` frees a dead entry
  only when it is genuinely at the pool top, otherwise defers it; deferred blocks drain
  via `release_all` at graph end.
- Push sites updated in `mmb.cu` (×2) and `hyperconn.cu` (base copy — its alloc moved
  before the push so the entry records the real block).

## Verification (gfx1201, r442 @ `97fade180` + this patch)

- `test-backend-ops -o MUL_MAT_ID`: 119 cases OK, 0 FAIL, no LIFO abort.
- **Decisive**: crash-shape replay with a 12,493-token prompt (the unpatched build
  aborts 3/3 at 11,089 tokens) **completes**: prefill 5386.88 ms (2319 tok/s), 8 tokens
  generated, real content, zero crash signatures.
- With `GGML_CUDA_POOL_STACK_CENSUS=1`, **25 graphs ended with `dead=1/8.0 MiB bf16=1/8.0`**
  — a killed 8 MiB bf16_src1 block sitting below live allocations at graph end (the exact
  block size in the original assert, `freeing 8388608 bytes at offset 0`), deferred by the
  new logic and drained at graph end without abort. The defer path was exercised 25× under
  the crashing graph shape.
- No regression: UD-Q4_K_XL (same arch class) still loads and generates on the patched
  binary — 0 asserts, live traffic served.

## Applying and where it lands

Base: [stew675/llama.cpp `rdna-boosts` @ `97fade180`](https://github.com/stew675/llama.cpp/commit/97fade180839763408ba369084ecf865a3a33c20) (r442).
Apply on a fully patched tree (the `scripts/apply-all.sh` output / the `rdna-boosts` branch):

```sh
git am 0001-ggml-cuda-fix-pool_stack-LIFO-violation-on-cross-nod.patch
```

`pool_stack_pop_dead` appears in blocks `0001`/`0007`/`0012`; the push sites are in
`mmb.cu` (block `0006`) and `hyperconn.cu` (block `0010`) — on promotion the fix folds
into the owning blocks. The 261206 re-cut (r445: base `8e821c729` + the 19 `patches/`
blocks = tree `ab818602b`) does **not** move the touched lines — `git apply --check`
passes against the reconstructed r445 tree, so no rebase is needed.
