# PR #520 — resolved: ACCEPTED WITH CORRECTIONS, folded into blocks `0004` + `0014` + `0016` at r527

The submission (`wip/mixed-kv-alloc-and-window-r515/` in PR #520, `@zhq445078388`) was assessed and folded into
the delivery at r527 (`v19-8e821c729-r527`, base `8e821c729`, default tree
`11718c9d8415fb70fe3b5f7be407e942ecc3f523`, canonical tip `415f9eaf8`).  The submitted `wip/` campaign was moved
here and deleted from the upstream branch's PR scope; the delivery's blocks carry the code.

## What was submitted

Two patches cut onto `v19-8e821c729-r515`:

1. `0001`: `ggml_cuda_fattn_kv_pair_native_host()` returns true for compiled mixed pairs;
   `ggml_cuda_flash_attn_ext_get_alloc_size()` skips the whole-cache F16 staging scratch for TILE (non-indexed)
   and MMA_F16 when `ggml_cuda_fattn_tile_kv_mixed_ok(K, V)` holds; `ggml_cuda_fattn_band_wmma_applies()` adds
   the compiled-pair guard.
2. `0002`: `src/llama-kv-region.cpp` tracks uniform `cell_k` and `cell_v` separately in `kv_window_setup()` and
   the attendance-pool geometry check (`cell_sum += ck + cv`) so `--kv-window` composes with K=q8_0 /
   V=q4_0|q5_1.

## Assessment

Every checkable claim reproduced on gfx1201 / ROCm 10.2 (and the default path is inert because the mixed pairs are
not in the default `GGML_CUDA_FA_QUANTS`):

- Before the fold, a mixed `q8_0/q4_0` cache declined `--kv-window` with
  `the windowed KV is unavailable for this cache (non-uniform K/V cell geometry across layers)`.
- After the fold, Qwen3.8-27B-Q4_K_M `-ctk q8_0 -ctv q4_0 -c 24576 --kv-window 4096` (long prompt) enabled the
  window at 1088 B K / 576 B V per cell, slid 64 mappings to host with no `refusing to flip`, and read the same
  greedy text as the no-window arm (`52 chars sha=b3de97c70c88`).  Qwen3.6-35B-A3B and
  Qwen4-35B-A3B-UD-Q4_K_XL on 2 devices `-sm layer` also enabled it.
- The mixed-pair build passes `scripts/gate-mixed-kv.sh` **13/13**: `FLASH_ATTN_EXT` 7750/7750 default
  (mixed0/native0 7734/7734), `FLASH_ATTN_QSA` 53/53, width purity `maxdiff 0` on q8_0/q8_0 and both mixed pairs,
  greedy text, non-256 refusal and the qwen4exp QSA arm.

## Correction required (attendance pool)

The submitted attendance-pool geometry relaxation allowed a mixed pair into the pool, but `ggml_kv_pool()`
(`ggml/src/ggml.c:6008`) and `ggml_cuda_kv_pool()` (`ggml/src/ggml-cuda/kv-pool.cu:338`) still asserted that K and V
share a type:

```
GGML_ASSERT(mirror_k->type == mirror_v->type && pool_k->type == pool_v->type) failed
```

so `Qwen4-35B-A3B-UD-Q4_K_XL -ctk q8_0 -ctv q4_0 --kv-attendance-pool on` aborted at graph build.  The fill and
verify kernels already used each operand's own row stride (`mk_row`/`mv_row`, `pk_row`/`pv_row`), so the fold
replaces that assertion with per-operand mirror/pool type agreement and the shared cell-grid check, plus the V-side
`ne[1]`/4-byte-row asserts; it also corrects the `kv_window_setup` comment.  Verified on Qwen4 2-device `-sm layer`
(`LLAMA_QSA_DENSE_DECODE_UNTIL=0 LLAMA_QSA_DENSE_SHORTCUT=0 --kv-attendance-pool on`): pool enabled (675 claims /
62976 ids / 238 resolves), no `KVPOOL_BAD`, greedy text identical to the pool-off arm (`128 chars
sha=46abf3608b8f`).

The contributor's Windows arms (Windows 11 WDDM, gfx1201, mixed-quant build, `Qwen3.8-27B-Q4_K_M` and
`Qwen4-35B-A3B-Q4_K_M`, `--kv-window 4096`, zero CPU fallback) remain theirs.

## Where it landed

| piece | block | why |
|---|---|---|
| `fattn-rdna-policy.cu` host-stage query + band predicate | `0004` | the FA family owns the mixed dispatch |
| `fattn.cu` F16-scratch alloc sizing | `0016` | the rung owning the current `tile_type_op`/alloc-size shape |
| `llama-kv-region.cpp` window/pool geometry + `ggml.c`/`kv-pool.cu` per-operand asserts | `0014` | the streamed-KV layer |

No new block (closure 11, block syntax 76).  Default `GGML_CUDA_FA_QUANTS` unchanged.

## Trees and gates

- Default tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`, canonical tip `415f9eaf8`; optional `0100` re-cut:
  sha256 `668eddf8132c770f04f46d0ad877d8d98828d5b63feb329f28dad54fc9872eac`, tree
  `dd42d89113418b0fa115fb10e028581934a1bbf7`.
- `validate-set.sh` OK; whole-set `all` build clean; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS
  (4 environment-exempt); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6285 paths);
  `gate-mixed-kv.sh` 13/13; `gate-kv-window-split.sh` PASS; `gate-kv-residency.sh --window-only` PASS 19/19 and
  `--pool-only` PASS (with `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`, the documented r518 environment fact);
  coherence `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %;
  `gate-optional-build.sh` gate 47 PASS on the optional tree; GPU-fault scan clean.
