# PR #611 — moe-cache hygiene/telemetry and MTP tail-skip (r610)

**PR.**  `stew675/llama-cpp-rdna-boosts#611`, contributor `@zhq445078388`, three standalone commits on
`v20-6a72ead81-r604`, folded into blocks `0012` + `0016` (r610 tree `0727acf0a8ca964a94cf0b335238589054f7489a`,
derived tip `c25678986`).  The contributor's Windows 11 + 2x R9700 arms remain theirs.

## Claims checked on Linux gfx1201 / ROCm 10.2

| claim | arm | result |
|---|---|---|
| decode H2D denominator prefers decode-policy tokens | Qwen3.6-35B-A3B Q8_0 `-ncmoe 40 --limit-host-experts 8 MOE_EXPERT_CACHE_MIB=8192 -lv 4` | `expert H2D traffic: fills=8219.5 MiB cold-reads=2348.1 MiB total=10567.6 MiB over ~38 tokens = 278.10 MiB/token [token source: decode policy; decode calls ~33; dispatch-census estimate ~4 tokens]` |
| read-only heat map does no writes / D2H at exit | same shape with `MOE_EXPERT_HEATMAP=load MOE_EXPERT_HEATMAP_DIR=<empty dir>` | empty dir after run; no `heat map ... updating` line; report still reads loaded/host heat |
| MTP nextn-tail skip reaches server default graph type and is text/acceptance neutral | Qwen4-35B-A3B Q4_K_M + external `mtp-Qwen4-35B-A3B-Q4_0.gguf`, 3-GPU `-sm tensor`, `LLAMA_MTP_INGEST_TAIL=512`, 3k-token prompt, greedy n24 | default fires `LLAMA_QWEN4EXP_MTP_SKIP_TAIL2 active ... (n_tokens=1870, pos=[0..1869])`; `=0` does not; both `87 chars sha=0749c3633d065461`, acceptance `13/28 = 0.46429` |

## Gate ladder (Linux gfx1201 / ROCm 10.2)

Whole-set `all` build rc 0; `test-arg-parser` OK; `test-llama-archs -a qwen4exp` 4/4;
`test-backend-ops -o MUL_MAT_ID` 1793/1793; `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance
84/126 both arms, h_nextn buffer yes/no); `gate-mtp-hnorm.sh` PASS (`d21d66073e43`, acceptance
0.72917 / 0.72002); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host
4/4, evictions 9177, acceptance 0.68836); `gate-moe-promise.sh --seq-only` PASS (`broken=0 repaired=0
stale=2304`); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16
`9fde951db8b9`); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; MTP four-axis Protocol A
on Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU (`-n 3000`, `draft-mtp n3`) `none == draft-mtp` all axes (R
`87870767ff66`, P `83c8ddd5aac7`, C `8a6a5dbf15cb`, K `b99f18798b64`); `llama-batched-bench -npp 16
-ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 32.59 / 138.80 / 235.65 t/s);
coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); host-expert
Qwen3.6-35B-A3B Q8_0 2-GPU layer and 3-GPU tensor `139 chars sha=e2dde701fc04`.
`gate-host-pool.sh` read **59/61** before its pre-existing `pinlate` text-arm vacuity was fixed
(the default shared bounce ring pre-allocated entries in prefill, 0 regrows, reproduced on the r609
baseline build `1498f8c70`); both the text and KLD mixture arms now pin `MOE_HOST_POOL_SHARED_BOUNCE=0` so the
per-table ring reaches the latch deterministically: **61/61**, journal clean.  Cross-arch builds + coherence: gfx1100 `fingon` 9B `0fcee4c7c9cb`, gfx1151 `halo` 4B
`7e6229b260f6`; GPU journal clean over the gate windows.
