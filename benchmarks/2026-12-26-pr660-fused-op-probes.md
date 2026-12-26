# PR #660 -- fused-op probe fixes: Gemma 4 packed kq mask and probe n_ubatch cap

Date: 2026-12-26.  Block `0012` (`src/llama-context.cpp`).  Release `v20-9c6a37dab-r653`, tree
`e7c9736c7d2ef6f0f177712317d8572eb8104676`.  No arithmetic change.

## Finding

1. **Gemma 4 with KV-shared layers needs the packed kq mask on the host.**  Upstream #32342's
   `llm_graph_input_gemma4_prune::set_input` reads the packed kq mask to prune token rows before the first
   KV-shared layer.  The delivery's derived kq mask leaves the packed mask with no graph consumer, so it is not
   allocated and `GGML_ASSERT(full->buffer && ggml_backend_buffer_is_host(full->buffer))` at
   `src/models/gemma4.cpp:654` aborts.  Reproduced on gfx1201 / ROCm 10.2 on the r652 tree:
   `test-llama-archs -a gemma4` aborted at the first row (6 rows passed after the fix), and a real Gemma 4 E4B
   UD-Q8_0 (18 shared KV layers) aborted in `llama-bench -p 64,512 -n 0` and in
   `llama-cli --ctx-checkpoints 0` (both complete after the fix).  The submitter reported the same on E2B and
   noted `llama-server` at defaults escapes because it puts the last prompt tokens in a small ubatch.
2. **A fused-op probe graph can exceed the context's own `n_ubatch`.**  The derived-kq-mask probe asks for 64
   tokens a sequence; on the upstream MoE-cache test context (`n_ubatch = 2`, experts outside host memory)
   that exceeded `llama_moe_cache`'s 32-token `max_batch` and failed context creation
   (`test-llama-archs -a deepseek2`, "MoE cache, non-host", pre-fix).  The probe cap is now
   `min(probe.n_tokens_per_seq, cparams.n_ubatch) * n_seqs_probe`; `n_ubatch >= 64` is unchanged.

## Fix (block `0012`)

- `resolve_fused_ops()` disables the derived kq mask for `LLAMA_ARCH_GEMMA4` when
  `0 < n_layer_kv_from_start < n_layer()` and logs the disable reason.  This is TODO #498 option (c): no edit to
  the upstream-owned `src/models/gemma4.cpp`.  Gemma 4 sizes with no shared KV (12B/26B/31B) and every other
  arch keep the derived form (12B logs `derived kq mask flash attention enabled`).
- The probe reserve caps tokens per sequence at `cparams.n_ubatch` for every probe (only the derived-kq-mask
  probe had `n_tokens_per_seq != 1`).
- Gate 35 `scripts/gate-fused-probe-splits.sh` gained a `gemma4` regression fixture (no abort + the disable
  log line); the deepseek2 fixture is not in the gate because its synthetic non-host model buffer fails model
  load with `Bad address` on the gfx1151 APU.

## Validation

Tree `e7c9736c7d2ef6f0f177712317d8572eb8104676`, release `v20-9c6a37dab-r653`:
- `scripts/validate-set.sh` PASS; whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151
  (`halo`); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS
  (4 environment-exempt).
- `test-llama-archs -a gemma4`: 10/10 gfx1201, 6/6 gfx1151, local fixture logs the disable line; `-a deepseek2`
  10/10 gfx1201 and 7/7 gfx1100 (APU non-host fixture fails model load with `Bad address`).
- Gate 35 `gate-fused-probe-splits.sh` PASS both `--fixture-only` and the full 3-device STEW675-IQ4_NL arms
  (DRAFT disabled; default/rows-off `bc37512f6d87`, plain/dense-always `c4744213ee09`); GPU journal clean.
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, GPU journal clean).
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 9B Q8_0
  `116 chars sha=0fcee4c7c9cb`; gfx1151 4B Q8_0 `111 chars sha=7e6229b260f6`.
- Gemma 4 E4B Q8_0 `llama-bench -p 64,512 -n 0` completes (`pp64 659.84`, `pp512 4685.52` t/s) and
  `llama-cli --ctx-checkpoints 0` answers.
