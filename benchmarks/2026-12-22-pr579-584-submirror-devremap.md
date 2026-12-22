# PR #579 + PR #584 (r596) -- sub-mirror device-remap fast path and DEDUP wiring on Linux

Linux gfx1201 / ROCm 10.2 validation for tree `8bc179090863b24c9587c5b43caec30d347f0ad6` (derived tip `582a894aa`).

## Scope and defaults

* `GGML_MOE_DEVREMAP_SUBMIRROR` default `1`, kill switch `=0`.  Engages on tables with neither a pinned master nor a
  covering host pool (`!devremap_cold_ok_locked(t)`), single-block decode/verify (`n_used * n_tok <= 256`,
  `t.slots >= n_used * n_tok`); mirror tables are unchanged.  Only the WDDM comm flush / per-ms `hipStreamQuery`
  re-kick are `_WIN32`; the map/miss-bit/repair logic runs on Linux too.
* `MOE_EXPERT_CACHE_DEDUP` remains opt-in `0`; PR #584 (`0001` + `0002`) wires it into `devremap_prep_locked` lag
  replay and `devremap_submirror_miss_repair_locked`.  No new environment variable.

## Linux sub-mirror reachability (Qwen3.6-35B-A3B Q8_0, `-ncmoe 24 -lme 8`)

All six arms (1 GPU `-sm layer` and 3 GPU `-sm tensor` x default / `GGML_MOE_DEVREMAP_SUBMIRROR=0` /
`MOE_EXPERT_CACHE_DEDUP=1`) read `271 chars sha=8d733a56c740`.  Telemetry on 1 GPU default `-lv 4`:
`device remap sub-mirror: submirror_hits=3902 submirror_repairs=847 submirror_fallbacks=0 (hit=82.16%,
sync_free=100.00%, timeouts=0, enabled=1)`.  With `DEDUP=1`: `decode_dedup=on (raw=46296 uniq=42213 skipped=8.8%)`.

## Gates

| gate | result |
|---|---|
| `validate-set.sh` | PASS, strict 21/21, tree match, rung 0 unexplained / 4 new, closure 3/32, syntax 63, hub churn 0 |
| whole-set `all` build | rc 0 |
| `test-moe-cache-plan` | 19/19 Release |
| `test-backend-ops -o MUL_MAT_ID` / SELFTEST ADD | 1793/1793 / 180/180 |
| `check-shlib-symbols.sh`, `check-gen-docs.sh`, `check-credit.sh` | 16/16, OK, PASS |
| coherence 4B Q8_0 (1 GPU, 3 GPU tensor) | `111 chars sha=7e6229b260f6` |
| MoE coherence (1 GPU layer, 3 GPU tensor; default / `SUBMIRROR=0` / `DEDUP=1`) | `271 chars sha=8d733a56c740` |
| `gate-prefill-logits.sh` | 0.000000 / 100.000 % |
| `gate-host-pool.sh` | 61/61 (`ref 156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %) |
| `gate-moe-residency-repro.sh` | PASS 8/8 claim `86b796d314e3`, rows-host 4/4, evictions 9230, acceptance 0.68836 |
| `gate-gather-mask.sh` | 10/10 |
| `gate-fusion-alias-copy.sh` | PASS |
| `gate-moe-promise.sh` | seq PASS (`broken=0 repaired=0 stale=2256`); fault arm aborts identically on r595 tree (pre-existing) |
| MTP four-axis Protocol A (35B-A3B UD-Q4_K_M 1 GPU, `-n 3000`, `draft-mtp n3`) | `none == draft-mtp` all axes: R `9416 9fb18591ceb1`, P `5678 3a40aac83d3b`, C `12771 f8763d74aa88`, K `2173 b99f18798b64`; acc 0.80227 / 0.75637 / 0.88649 / 0.98148; 1.87x / 1.75x / 2.00x / 2.15x plain |
| `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (27B Q8_0, q8_0 KV) | rc 0, TG 19.07 / 71.39 / 130.00 t/s |
| cross-arch | `fingon` gfx1100 build rc 0, unit PASS, 9B coherence `116 chars sha=0fcee4c7c9cb`; `halo` gfx1151 build rc 0, unit PASS, 4B coherence `111 chars sha=7e6229b260f6` |

The contributor's Windows 11 WDDM arms (PR #579: +31.05 % no-MTP / +7.02 % MTP, 100 % sync-free, 0 timeouts,
bit-exact greedy; PR #584: `raw=904830 uniq=582783 skipped=35.6%`, +0.58 % TG) are their evidence.
