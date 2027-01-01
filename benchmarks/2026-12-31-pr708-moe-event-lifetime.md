# PR #708 -- MoE expert-cache cross-context event lifetime (r718, 2026-12-31)

**PR.**  `@zhq445078388` / `yikuaier <445078388@qq.com>`, branch `wip/fix-moe-cache-event-lifetime-r715`,
`0001-fix-moe-cache-event-lifetime-r715.patch` (8 files, +2696/-360, cut on r715, clean apply on r716/r717).
This is a correctness/lifetime fix: no kernel or arithmetic change, no new env var, option or `#define`.

**Contributor evidence (Windows 11 / ROCm HIP, 2x R9700 gfx1201) -- recorded as theirs.**
- Release unit test (`test-moe-event-lifetime`) PASS under clang++ and MSVC, 12/12 `--legacy*` counterexamples
  exit 1; 3-arch compile audit gfx1100/gfx1151/gfx1201 with 0 new warnings.
- Same-process 3-round `llama_init_from_model -> 96-tok greedy -> llama_free(ctx)` turnover (Qwen4-35B-A3B Q4_K_M,
  `-sm tensor`, `MOE_EXPERT_CACHE_MIB=1024`, `GGML_MOE_STAGE_DEBUG=1`): 7/7 modes, 21/21 rounds rc0, identical text
  and token hashes, 89,136 retired items over 36 retirement lines (bounce/span/pool_slot/cold/sink/split_cold/
  dr_map/gather).
- Unpatched base-r715 control on the identical `split_cold` config crashed `0xC0000005` in round 3
  `llama_init_from_model()`.  Default-stream parity exact on 1-GPU n=16 and 2-GPU n=1; 3-round default
  `llama-bench` rc0 with zero `moe_cache_stream_destroyed:` lines (no `GGML_MOE_STAGE_DEBUG`), pp512 ~509-516 t/s,
  tg256 ~21.8-24.9 t/s (single-run base reference 490.0 / 24.8).

**Linux check (this delivery, gfx1201 / ROCm 10.2, primary box).**
- The specific `0xC0000005` does **not** reproduce on Linux.  A direct HIP probe (`hipStreamCreateWithFlags` ->
  `hipEventRecord` -> `hipStreamDestroy` -> `hipEventQuery` -> `hipEventSynchronize` -> `hipEventDestroy`, four
  rounds) returns success for every call.
- Unpatched r717 build, 3-round turnover with the reporter's cache config (Qwen4-35B-A3B Q4_K_M, 2 devices
  `-sm tensor`, `MOE_EXPERT_CACHE_MIB=1024`, lme 1, ncmoe 24, `MOE_HOST_POOL_SINK=1`,
  `MOE_HOST_POOL_SINK_SPLIT=1`, `MOE_HOST_POOL_SHARED_BOUNCE=1`, `MOE_HOST_POOL_SHARED_SPAN_RING=1`): 3/3 rounds
  rc0, identical 96-token text, no stale-event warnings.
- Patched r718 tree: same turnover 3/3 rounds rc0 identical text; with `GGML_MOE_STAGE_DEBUG=1` the retirement
  summary fires (6 lines, e.g. `total=113 dr_map=72 bounce_shared=14 split_cold=27` and `total=90 ... split_cold=18`)
  and with the variable unset there are zero summary lines.  A two-context probe (context A and B both decoding on
  the same process-wide cache, free A while B survives and keep decoding B) exits 0 with no fault/warning.
- Conclusion: the crash is Windows/HIP runtime behaviour, but the code invariant is violated on every platform
  (process-global event handles outlive their recording stream; the staging order event/sequence was static per
  device; a pending event re-recorded from another stream loses its drain guard).  The fix is a defensive,
  arithmetic-neutral hardening and is text-identical on Linux.

**Linux validation (tree `dcd9d45e22993e887e604f96fd47d02781231639`, derived tip `03bdaed44`, release
`v20-96585a55b-r718`).**
- `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32,
  block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new, hub churn code-only `common-context.cuh`,
  credit 68 handles / 282 rows / 0 debt, numeric register 114 rows).
- Whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`), gfx1151 (`halo`); `check-shlib-symbols.sh`
  16/16 all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt, new
  `test-moe-event-lifetime` required); `test-moe-event-lifetime` PASS + 12/12 `--legacy*` RC=1 on all three boxes.
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` **64/64**
  (`156 chars sha=83d058e8af9c`, tsplit); `gate-moe-promise.sh` PASS; `gate-host-expert-text.sh` 3/3
  (`337 chars sha=bed4f0c88454`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`,
  rows-host 4/4, evictions 9196, acceptance 0.68836); `gate-two-lane-prefill.sh` 15/15 (`86b7f9b5aa80`);
  `gate-fusion-alias-copy.sh` PASS; `gate-moe-cache-cli.sh --no-prefix` PASS.
- MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs
  none): `none == draft-mtp` on all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`,
  C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; plain->draft rates 114.4->209.4 / 112.2->201.1 /
  114.9->233.1 / 115.4->248.6 t/s).
- `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0, 3-GPU tensor, q8_0 KV, TG 31.03 / 130.82 /
  222.58 t/s).
- Coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor), 9B `116 chars sha=0fcee4c7c9cb`
  (primary and fingon), halo 4B `7e6229b260f6`; GPU journals clean on all three boxes.
- Not run: Windows real-silicon arms (the contributor's, no Windows host here); NVIDIA/CUDA compiles the
  `#else` path with the same template (no NVIDIA host).
