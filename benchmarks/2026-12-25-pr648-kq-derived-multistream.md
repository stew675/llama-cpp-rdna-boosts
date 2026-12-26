# PR #648 -- V3 derived KQ mask for non-unified multi-stream KV caches (r644, 2026-12-25)

**Submission:** contributor PR #648, `@zhq445078388` (`yikuaier <445078388@qq.com>`), staged on r635,
2 patches (11 files core + standalone host test), archived at
`archive/work/pr-648-kq-mask-derived-multistream-r635/`.

## Assessment

The PR's mechanism is sound: non-unified multi-stream KV caches (`-np > 1` without `--kv-unified`)
previously forced V3 derived masks off (`n_stream == 1`), carrying the dense `n_kv x n_tps` F16
kq mask in the compute reserve.  The submission gives each active stream its own compact
`cell_pos`/`tok_lo`/`tok_hi` descriptor, selects it in the MMA/tile FA kernels with
`kq_derived_t::for_sequence()` and a per-stream kq-block bitmap, and gates the predicate on the
contiguous `sinfo` stream range matching `get_n_stream()`, equal tokens per stream with `n_tps > 8`,
one sequence per stream in increasing stream order and degenerate 2-D ext.  The kill switch
`LLAMA_KQ_MASK_DERIVED_MULTISTREAM` (default ON, `=0`) restores the old gate everywhere, and the
`DENSE_ONLY` causal adjustment matches the packed fill.  The submission's Windows R9700 arms
(`-281.03 MiB` compute buffer at 131K `-np 2`, 14/14 SHA parity, `FLASH_ATTN_EXT` 8042/8042) remain
theirs.

## Adaptations made at integration (r644, Linux/gfx1201 ROCm 10.2)

- Combined with r640 PR #644's derived-bitmap reuse (the PR was cut on r635): `ggml_cuda_fattn_kq_derived_reuse()`
  now keys on `n_streams`/`n_d_streams` and sizes the cache by the total per-stream word count; the FA
  launch uses grid `(n_blocks, n_streams, 1)` and a per-stream kernel bitmap.
- Folded by layer/line ownership into blocks `0000` (FA kernel/header/inline predicate helper), `0004`
  (reuse state/function, GQA-6 fold, RDNA4 prefill guard), `0007` (`ggml_flash_attn_ext_add_kq_derived`
  stream-dimension asserts), `0012` (llama-kv-mask predicate/fill, graph/context/resolve wiring, standalone
  host test + CMake entry); no block added, renumbered or retired.
- Registered the standalone host oracle `tests/test-kq-derived-multistream.cpp` in `tests/CMakeLists.txt`
  (closes the submission's `F-6`); added `DIAGNOSTIC.md` §8 row and gate **89**
  `scripts/gate-kq-mask-derived-multistream.sh`.
- Advisory findings kept as documented limitations: `F-1` small `n_tps <= 8` packed fallback relies on
  gallocr slack (same class as the existing single-stream decode fallback); `F-2` pre-existing
  DSpark/DFlash `block_uniform` SWA gap is draft-quality-only; `F-4` CPU derived reference stays 1D
  (derived is gated to CUDA/HIP).

## Measured on gfx1201 / ROCm 10.2

- Prefill-logit A/B (`gate-prefill-logits.sh --record --ab "LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0"
  --model Qwen3.5-4B-Q8_0 --ctx 128 --chunks 4 --ub 128 --extra "-np 2"`): **mean KLD -0.000001 /
  same-top-p 100.000 %** (base PPL 11.0015).
- Gate **89** **PASS**: host oracle PASS + `--falsify` rejected; server `-np 2 --no-kv-unified
  -c 4096 -ub 512 -lv 4` default resolves multi-stream derived and kill switch logs the old multi-stream
  disable; ROCm0 compute buffer **56.16 vs 58.34 MiB**; two concurrent same-seed greedy completions
  byte-identical across default/kill switch; GPU journal clean.
- `test-backend-ops -o FLASH_ATTN_EXT -p derived=1`: PASS.
- Coherence Qwen3.5-4B Q8_0 3-GPU `-sm tensor`: `100 chars sha=1c5d32ac537d`.
