# PR #648 resolution -- V3 derived KQ mask for non-unified multi-stream KV caches (r644, 2026-12-25)

**Outcome:** integrated into existing blocks `0000`, `0004`, `0007` and `0012` (no block added,
renumbered or retired).  Default ON with kill switch `LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0`.

## What shipped

- Multi-stream predicate in `llama_kv_cache::kq_mask_derivable()` / `kq_mask_derivable_seqs()`:
  active contiguous `sinfo` range matching `get_n_stream()`, equal tokens per stream with `n_tps > 8`,
  one sequence per stream in increasing stream order, degenerate 2-D ext; kill switch restores the old
  `n_stream == 1` gate in `resolve_fused_ops()`, `kq_mask_packed_reachable()`, `build_attn_inp_kq_mask()`,
  `can_reuse()`, `kq_mask_derivable_seqs()`, `kq_mask_derivable()` and `decode()`.
- Per-stream `cell_pos`/`tok_lo`/`tok_hi` (`ne[1] = n_stream`) fill and graphs; FA kernels read the
  per-stream descriptor with `kq_derived_t::for_sequence()` and a per-stream kq-block bitmap
  (`flash_attn_kq_derived_blocks`, grid y = Q streams).  Chunked FA and the RDNA3/RDNA4 prefill fast
  paths decline multi-stream derived inputs.  `DENSE_ONLY` causal parity is applied in
  `set_input_kq_derived()`.
- Derived-bitmap reuse key extended with `n_streams`, `n_d_streams` and the total word count (the PR was
  cut on r635, before #644 added reuse; the two had to be combined).
- Standalone host oracle `tests/test-kq-derived-multistream.cpp`, registered in `tests/CMakeLists.txt`.
- Gate **89** `scripts/gate-kq-mask-derived-multistream.sh`; `DIAGNOSTIC.md` §8 row; numeric register row
  `r644-kq-derived-multistream`.

## Validation on Linux / ROCm 10.2 (gfx1201)

- `gate-prefill-logits.sh --record --ab "LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0"` with `-np 2`
  (Qwen3.5-4B Q8_0, ctx128/chunks4/ub128, base PPL 11.0015): mean KLD -0.000001 / same-top-p 100.000 %.
- Gate 89 PASS: host oracle + `--falsify`; server `-np 2 --no-kv-unified -c 4096 -ub 512` default
  resolves multi-stream derived, kill switch logs the old multi-stream disable, ROCm0 compute buffer
  56.16 vs 58.34 MiB, two concurrent same-seed completions byte-identical, GPU journal clean.
- `test-backend-ops -o FLASH_ATTN_EXT -p derived=1` PASS; coherence Qwen3.5-4B Q8_0 3-GPU tensor
  `100 chars sha=1c5d32ac537d`.

## Advisory items kept as documented limitations

`F-1` small `n_tps <= 8` packed fallback relies on gallocr reserve slack (same class as the existing
single-stream decode fallback); `F-2` pre-existing DSpark/DFlash `block_uniform` SWA gap is draft-quality
only (target verifies every token); `F-4` CPU derived reference stays 1D (llama gates derived to CUDA/HIP);
`F-6` was closed by registering the test in ctest.  The contributor's Windows R9700 validation remains theirs.
