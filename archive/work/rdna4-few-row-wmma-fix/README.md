# wip/rdna4-few-row-wmma-fix — RDNA4 few-row WMMA MMQ returns wrong results on gfx1201

Written by DeepSeek V4.1 Flash (AI) on behalf of tmiland.  One `git am` file made on the applied
`v20-96585a55b-r692` tree (tip `e0e7ee1df`); it is a single commit.

**Status: proposed fix, not validated on the delivery gates beyond the checks below.**  The edit lives in
`ggml/src/ggml-cuda/mmq-few.cu`, which the delivery carries in blocks `0000`, `0007` and `0016`, so folding it
means re-cutting block `0007` (the owner of the few-row WMMA changes) and the `patches/` sha256 set as usual.

## Symptom

On `v20-96585a55b-r691` and `-r692`, a prefill batch of **9..16 tokens** makes the model emit garbage:
repeated punctuation (`>>>>>>...`, `!!!!...`) for the whole generation, on any prompt.

Reproduced on 2x RX 9070 XT (gfx1201) with Qwen4-35B-A3B hybrid REAP (`UD-Q4_K_XL` + engram PLE + LoRA):

* `/v1/chat/completions`, `"What is 2+2? Answer with one number."`: `reasoning_content` = `!!!!...` (64/64 tokens),
  content empty (r692 with `--ctx-checkpoints 12` splits the 34-token prompt into 13 + 17 + 4-token batches).
* `/v1/chat/completions`, `"weather report for Rjukan"`: `>>>>...` for 2048 tokens.
* `/completion`, any plain prompt that tokenizes to a total of 9..16 tokens, with `--ctx-checkpoints 0`
  (single batch, no server split at all): `!!!!!!!!!!`.

The same requests on r513 (older base `8e821c729`) return normal reasoning + text/tool calls.

## Root cause

`ggml_cuda_mmq_few_min_ncols()` sends dense `MUL_MAT` with **9..16 columns** on RDNA4 to the few-row WMMA
kernels (`ggml_cuda_should_use_mmq_few`, types Q4_K/Q5_K/Q6_K/IQ4_NL, `ne00 >= 8*QK_K`), and that kernel
computes wrong results on gfx1201 in the r691/r692 base.  The batch-size cut is exact: with `-ub 2048` the
GDN dispatch only changes at 16/17 tokens, and:

| batch tokens | result |
|---|---|
| 3..8 | ok |
| 9..16 | garbage |
| 17+ (chunked+tail path, dense MMQ/MMVQ) | ok |

This is why chat prompts break only when a server checkpoint split lands on 9..16 tokens (r691/r692's new
message-boundary checkpoint split produces 13/16-token chunks), and why `--ctx-checkpoints 0` "fixed" the
34-token prompt while a 15-token prompt still failed.

## Fix

Decline the few-row path for RDNA4 in `ggml_cuda_mmq_few_min_ncols()`, with
`GGML_CUDA_MMQ_FEW_RDNA4=1` to re-enable it for A/B:

```
+    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
+        static const bool on = [] { const char * e = getenv("GGML_CUDA_MMQ_FEW_RDNA4"); return e != nullptr && atoi(e) != 0; }();
+        if (!on) {
+            return 0;
+        }
+    }
```

RDNA3/RDNA3.5 and the NVIDIA few-row paths are unchanged.

## Validation (r692 tree + this patch, gfx1201, 2x RX 9070 XT, Studio's exact llama-server args)

Default (few-row declined for RDNA4):

* chat `What is 2+2? Answer with one number.` -> reasoning "The user asks a simple question: 2+2..." +
  content `4`, `stop`, 20 tokens; second identical request restores the 30-token checkpoint
  (`cached_tokens=30`) and also answers `4`.
* chat `weather report for Rjukan` (sampling of OpenCode's `low` variant) -> reasoning + a proper
  `<tool_call>` (`stop`, 122 tokens).
* `/completion` plain prompts of 15 and 20 tokens -> normal continuations.

With `GGML_CUDA_MMQ_FEW_RDNA4=1` (few-row re-enabled): every one of the above returns repeated `!` / `>`
again — the switch is the only difference.

## Applying

```bash
# on a clean v20-96585a55b-r692 tree (tip e0e7ee1df)
git am wip/rdna4-few-row-wmma-fix/0001-ggml-cuda-decline-the-RDNA4-few-row-WMMA-MMQ-path.patch
```

Or fold into the block that owns the file (`0007`) and regenerate the release as usual.

## Notes

* Upstream `ggml-org/llama.cpp` `333ab2e26` ("HIP: improve the wmma mmq-few kernel and port it to CDNA mfma",
  2026-12-29) post-dates the `96585a55b` base and rewrites this file substantially; if that rewrite fixes the
  RDNA4 few-row kernel, re-basing on it would let the guard go.
* Disabling only the RDNA4 few-row path costs the 9..16-column dense-MUL_MAT prefill band; plain prefill
  (>=17-token ubatches) and decode (<=8) keep their existing kernels.
