# Issue #635 — synchronising the KV stage mirror with spilled-cell writes (r630, block 0014)

## Report

GitHub issue #635 (katalystnord), `--kv-window`: the first long prompt after server start answers correctly; a
different long prompt in the same server can be answered from the first prompt's bytes.  On Qwen3.8-27B
UD-IQ3_S, RX 9070, ROCm 10.2, `-c 62464 --kv-window 16384`, K q8_0 / V q4_0, greedy: whole-KV and
`LLAMA_KV_STAGE=0` answered `willow-57`, `--kv-window 16384` answered `willow-12`.  The report identified the
overlapped stage's pinned mirror as the source: it is filled when the spill boundary advances and never
invalidated when a second prompt overwrites spilled cells, and `ggml_cuda_kv_stage_dirty()` had no caller.

## Reproduction here (pre-fix, Linux gfx1201 / ROCm 10.2, 1 x R9700)

Model: `/llm/models/Qwen3.8/27B/IQ3_S/Qwen3.8-27B-UD-IQ3_S.gguf`.  One `llama-server`, two greedy
`/completion` requests with `cache_prompt: false`, 32 predicted tokens, seed 42:

```bash
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load \
  llama-server -m Qwen3.8-27B-UD-IQ3_S.gguf -ngl 99 -fit off \
  -c 32768 --kv-window 2048 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512
```

Prompt 1 (10 280 tokens) contains `Note: the code for the lighthouse is cedar-41. Remember it.`; prompt 2
(10 261 tokens) is a different ~10k-token text containing `willow-57` and asks for the code.

| arm | request 1 answer | request 2 answer |
|---|---|---|
| `LLAMA_KV_STAGE=0` (in-place spill) | `cedar-41` | `willow-57` |
| pre-fix default | `cedar-41` | `cedar-41` |
| post-fix default | `cedar-41` | `willow-57` |

Post-fix default with `LLAMA_KV_STAGE_DEBUG=1 LLAMA_KV_STAGE_VERIFY=1`: mirror `slides 3, fills 128, bad 0,
faults 0`; ring `staged 654 of 656, faults 0`.

## Fix

Block `0014` only:

* `llama_kv_cache_context::apply()` computes the batch's lowest written cell (`first_written`) and passes it to
  `llama_kv_cache::grow_regions()`.
* `llama_kv_stage_note_write_hook()` resolves a CUDA proc `ggml_backend_cuda_kv_stage_note_write(buffer, first_cell)`;
  the backend compares per region tensor `first_cell * nb1 < lead_bytes`.  A hit marks the mirror `dirty`, bumps
  `gen`, and sets `kv_stage_batch_writes_spill`.
* `grow_cells` skips the mirror fill for that batch.  `ggml_cuda_kv_stage_fill` / `begin` skip (stage declines) so
  the batch reads the region in place.  The next clean batch refreshes the whole mirror through
  `ggml_cuda_kv_stage_mirror_refresh()`, which now grows each segment to the tensor's current `lead_bytes`,
  copies `[0, lead_bytes)`, honours `LLAMA_KV_STAGE_MIRROR_FAULT`, and clears `dirty` only after every tensor
  succeeds (the old loop cleared it after the first).
* Region `set_tensor`, `set_tensor_2d`, `memset_tensor`, `clear`, `cpy_tensor` and the in-place K-shift input
  (`set_input_k_shift` -> `llama_kv_stage_dirty_buffer`) invalidate the mirror.  Meta (row-split) buffers are
  skipped because the stage is declined there.

## Gate (scripts/gate-kv-residency.sh, `--window-only`)

New `sstale_ref` / `sstale_res` arms (`MODEL_STAGE_SERVER`, default Qwen3.8-27B UD-IQ3_S; `SSTALE_PORT`): one
`llama-server`, the two generated ~10k-token prompts above, `--kv-window 2048`, `-c 32768`, q8_0 KV,
`cache_prompt: false`.  Asserts request 1 and 2 hashes equal the `LLAMA_KV_STAGE=0` reference, the two requests
have different answers, both exceed the 2048-cell window, and the default arm has `staged N>0`, `faults 0`,
mirror `bad 0`, clean GPU journal.

## Validation on tree `3c2be40b3f838608a71f650c6da267d0659b1bf7` (derived tip `4d5c4245b`, release `v20-9c6a37dab-r630`)

* `validate-set.sh` PASS: strict 21/21 fresh-tarball apply, tree match, checksums/counts, Windows portability,
  macro brace-init, credit 0 debt, rung 0 unexplained / 0 moved / 0 new, hub churn 0, system headers, tree
  hygiene, closure 9 within ratchet 32, syntax 74 within ratchet 76, numeric policy OK.
* Whole-set `all` build rc 0 (gfx1201); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16;
  `test-kv-cache` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B
  Q8_0 3-GPU tensor `111 chars sha=7e6229b260f6`.
* `gate-kv-residency.sh --window-only` PASS on gfx1201: selftest + window arms (`wref == wres == wspill
  be904e86f248`), stage arms (`sref == shsa == ship 865b41ce941e`, `staged N>0`, `faults 0`), two-request stage
  arms request 1 `10cb3f2e2d08`, request 2 `840dcf2d9f8c` ref == stage, `staged N>0`, `faults 0`, `bad 0`,
  journal clean.
* Cross-arch gfx1100 (`fingon`): build rc 0; `gate-kv-residency.sh --window-only` PASS (same stage 70k hash
  `865b41ce941e`; sstale request 1 `10cb3f2e2d08`, request 2 `81eb31796938` ref == stage; `staged N>0`,
  `faults 0`, `bad 0`; journal clean).
* Cross-arch gfx1151 (`halo`): build rc 0; `test-kv-cache` PASS; coherence Qwen3.5-4B Q8_0
  `111 chars sha=7e6229b260f6` (the reporter's 27B model is not present on `halo`, so the two-request stage
  arm was not run there).
