# issue #583 — DFlash ingest tail vs a non-M-RoPE image chunk

**Status: fixed at r580 (block `0013` amendment).**  GitHub issue #583, reported by Radu0120
(Muse-Glimmer-1.5-30B Q8_0 + DFlash-2 drafter + mmproj, ROCm/HIP gfx1100).

## Defect

`common_speculative_impl_draft_dflash::process()` in `common/speculative.cpp` called
`spec_draft_align_cache()` only when `has_tokens`.  An embedding batch was skipped on the assumption that the
only embedding batch the drafter sees is an M-RoPE image whose rows all pin to one position.  A non-M-RoPE
vision model (Glimmer 1.5) gives its image rows consecutive positions.  When a reused prompt's first newly
ingested draft batch was that image — for example when the image chunk straddles `n_prompt - n_swa` (2048) or
sits across the prompt-cache reuse gap — the stale draft-cache prefix was never dropped/trimmed and the strict
batch check rejected the batch:

```
the tokens of sequence 0 in the input batch have inconsistent sequence positions:
 - the last position stored in the memory module of the context (i.e. the KV cache) for sequence 0 is X = 3640
 - the tokens for sequence 0 in the input batch have a starting position of Y = 3835
 it is required that the sequence positions remain consecutive: Y = X + 1
process: llama_process(ctx_dft) failed rc=-1 (n_tokens=181, offset=0)
failed to process mtmd chunk   (HTTP 500)
```

The same prompt with `--spec-type none` passes; `LLAMA_DFLASH_INGEST_TAIL=0` avoids the ingest-window gap.

## Reproduction (gfx1201, 3 x R9700 `-sm tensor`, ROCm 10.2)

Muse-Glimmer-1.5-30B-Q8_0 + `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` +
`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, `-fa on -c 16384 -np 1 -b 2048 -ub 2048 --ctx-checkpoints 0`,
`--spec-type draft-dflash --spec-draft-n-max 5`.

Two requests on one slot (`cache_prompt: true`):
1. a ~3500-token text prefix (`prompt_n` 3650);
2. the same prefix + one image (`tools/mtmd/test-1.jpeg`, 374 image tokens) + ~1800-token text tail
   (`prompt_tokens` 5883; cached prefix `3641`).  The image chunk occupies prompt indices `[3642, 4016)` and
   straddles the drafter's ingest-tail boundary `5883 - 2048 = 3835`.

Pre-fix request 2 answered HTTP 500 `failed to process mtmd chunk` with `X = 3640, Y = 3835`; post-fix both
turns answer and tail == no-tail (`LLAMA_DFLASH_INGEST_TAIL=0`) text is byte-identical (92 chars each,
tail on/off).

## Fix (block `0013`, `common/speculative.cpp`)

The per-sequence pinned predicate (`has_embeddings && n_rows > 1 && first_pos == last_pos`) is computed once
and shared by the alignment loop and the ingestion loop.  Every batch that will be ingested — token or
embedding — is passed to `spec_draft_align_cache()`; only a multi-row pinned M-RoPE image keeps its forward
jump and is skipped.  A single embedding row is not treated as pinned (`first == last` trivially).

## Gate

`scripts/gate-spec-reuse-window.sh` gained the `vision` / `vision0` arms (the same two-turn shape above on
Glimmer 1.5 + DFlash, tail on and off) with non-vacuity checks for the decoded image chunk, the reused cached
prefix and the boundary straddle (`img_idx <= boundary < img_idx + n_img`), and tail == no-tail text on both
turns.  `--no-vision` skips them; missing vision files SKIP with a reason.  The four original token arms
(derived non-M-RoPE draft × tail on/off) still run and pass.

## Evidence

- Pre-fix repro: `/home/stew675/.cache/rdna-boosts/issue-583-repro/current3.log` (HTTP 500).
- Post-fix repro: `fixed3.log`; gate PASS: `gate-reuse-fixed.log`.
- `validate-set.sh` PASS (21/21 strict, tree `04d551ac6e93d52387353c3383454b1747de5fc2`), whole-set build
  rc 0, coherence 4B `7e6229b260f6`, prefill-logit `0.000000 / 100.000 %`, `gate-spec-purity` PASS,
  `gate-spec-draft-window` REPORTED (known TODO #487 benign warning), cross-arch builds on gfx1100 (`fingon`)
  and gfx1151 (`halo`) rc 0.
- Release containers: `scripts/build-containers.sh --verify-only` PASS for `v20-6a72ead81-r580` (all 6 tags
  resolve at `sha256:a06fe42cbeaa`, module covers all 11 image arches).
- Records: `WORKLOG.md` 261221.005/.006; `INVARIANTS.md` r580; `patches/README.md` block `0013`;
  `MANIFESTS.md` block-12 r580 row; `CONTRIBUTORS.md` (issue #583).
