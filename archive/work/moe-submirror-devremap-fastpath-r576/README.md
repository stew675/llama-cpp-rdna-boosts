++ b/wip/moe-submirror-devremap-fastpath-r576/README.md
# wip/moe-submirror-devremap-fastpath-r576

> **Status: DRAFT -- user review pending; NOT submitted.**
> **Rebased onto `v20-6a72ead81-r589` (`origin/main` `a683a26d`; delivery tip `9bb833378`, tree `02583055faddabba762c6cfd6025ef18a80206bc`).**  Standalone: the patch was regenerated (hunk line numbers only; every `+`/`-` and context line is byte-identical; it absorbs the `r586`/`r589` `moe-expert-cache.cu` line drift) and applies on clean `r589` with `git apply --check --whitespace=error`, 0 offsets / 0 fuzz.  It also co-applies with `#580` and with `#573-0001` + `#584`: `#573`'s former addendum `0003`, which overlapped this patch in `devremap_prep_locked`, now ships as `#584` patch `0001`.  The silicon numbers below were measured on `r574` and were not re-run on `r589`.
> Build and GPU verification ran on Windows 11 WDDM (`v20-c4b6890f8-r574`, AMD Adrenalin 26.12.1, 1x R9700 IQ3_S +/- MTP);
> rebased cleanly onto latest `v20-c4b6890f8-r576` (`git apply --check --whitespace=error` PASS on both `r574` and `r576`).
> Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.

Enables the GPU-side `moe_cache_remap_dev` decode/verify fast path on **sub-mirror** MoE tables (where neither a
pinned host master nor a covering host pool exists, such as Windows WDDM's pinned-memory-capped host pool where
`t.dr_pool_ok == false`), guarded by the `GGML_MOE_DEVREMAP_SUBMIRROR` kill switch (default `1`; `0` restores exact
pre-change eager behavior).  Mirror tables (`table_cold_ok(t) || t.dr_pool_ok`) remain 100% untouched.

## Target Fold Block

- **Block `0008`** (`ggml/src/ggml-cuda/moe-expert-cache.cu` only; 0 hub headers touched, 0 changes to `ggml-backend.cpp`).
- **Docs**: `DIAGNOSTIC.md` section 1.2 (`GGML_MOE_DEVREMAP_SUBMIRROR`).

## Design & Safety Invariants

1. **Zero invalid GEMM slots**:
   - Sub-mirror tables (`!devremap_cold_ok_locked(t)`, `n_used * n_tok <= 256`, `t.slots >= n_used * n_tok`) populate
     `t.dr_map_host[e]` with L1 slot `sl`, live L2 pool slot `t.slots + ps` (when `pool_cold_geometry_ok`), or `-1`
     miss sentinel.
   - `host_pool_t::gen` is incremented on every `slot_expert`/`slot_state` mutation and tracked per table (`dr_pool_ptr`,
     `dr_pool_gen`) so `t.dr_map_dev` is refreshed whenever L1 or L2 residency changes and never holds a stale L2 slot.
   - `moe_cache_remap_kernel` encodes `MOE_DEVREMAP_MISS_BIT` (valid router id hit `-1`) and `MOE_DEVREMAP_BAD_BIT`
     (negative/OOB router id) into the single-block mapped-host system-scope release completion word (`dr_lag_host[dr_cap]`).
2. **WDDM Queue Flush & Spin-Wait Guard**:
   - On Windows (`_WIN32`), calls `ggml_cuda_win32_flush_active_comm(1)` (multi-GPU safe) and `hipStreamQuery(s)` to
     kick the WDDM user-mode queue before user-space spin-polling `dr_lag_host[dr_cap]` (`YieldProcessor()` / pause),
     with periodic 1 ms re-kick, yield after 5 ms, and a 5 s fallback timeout.
3. **Zero-Sync Hits & Inline Miss Repair**:
   - **Hit (`miss == 0`)**: returns immediately; routed GEMM reads `t.remap_dev` directly with zero D2H `ids` readback,
     zero H2D `remap_dev` upload, and zero `hipStreamSynchronize`.  Lagged LRU/heat runs on the next call while the GPU
     executes attention and router work.
   - **Miss (`miss == 1`, valid ids)**: because `dr_lag_host[0..n-1]` already holds the exact routing fenced in host
     RAM, `devremap_submirror_miss_repair_locked` runs residency admission and overwrites `t.remap_dev` on `stream`
     inline before returning, avoiding the scheduler's redundant D2H `ids` copy and `hipStreamSynchronize`.
   - **Fallback (`BAD_BIT`, `fill_failed`, `!all`, or timeout)**: returns `false` cleanly so `ggml-backend.cpp` falls
     through to the existing eager host path before any GEMM executes.
4. **Non-Vacuous Telemetry**:
   - `report_locked` logs `device remap sub-mirror: submirror_hits=... submirror_repairs=... submirror_fallbacks=... (hit=...%, sync_free=...%, timeouts=..., enabled=...)`.

## Verification Summary (Windows 11 WDDM, Adrenalin 26.12.1, 1x R9700 IQ3_S, `r574`)

### 6 Order-Balanced ABBA Reps (2 Rounds x 3, ~6.33k Prompt, 256 New Tokens)

| Workload | `r574` Base TG (t/s) | PR-3 TG (t/s) | Paired TG Delta | `r574` Base PP (t/s) | PR-3 PP (t/s) | Paired PP Delta |
|---|---|---|---|---|---|---|
| No-MTP (`iq3s_1g`) | 26.41 sd 1.91 `[23.60-28.83]` (R1 27.34 / R2 25.49) | **34.64** sd 3.36 `[30.26-38.07]` (R1 34.80 / R2 34.48) | **+31.05%** `[+20.94..+41.75%]` (**6/6+**) | 59.42 sd 4.66 `[54.18-66.76]` | **60.79** sd 4.52 `[56.15-68.37]` | +2.43% `[-4.49..+10.04%]` (4/6+) |
| MTP (`draft-mtp`, `n_max=4`) | 33.69 sd 2.48 `[30.49-36.44]` (R1 33.56 / R2 33.83) | **36.04** sd 2.45 `[32.57-38.08]` (R1 35.78 / R2 36.30) | **+7.02%** `[+4.49..+9.45%]` (**6/6+**) | 52.99 sd 4.48 `[47.48-59.84]` | **53.52** sd 4.38 `[49.37-59.19]` | +1.32% `[-7.53..+16.75%]` (2/6+) |

- Text SHAs (`4a07c0a1bce773ce`, `9ec344ecd3db93da`, `7b85620ea9afaa80`) and MTP draft acceptance (`890/1480`) were
  100% identical across all 6 reps on both arms.
- **Telemetry (3-request verbose identity runs)**:
  - No-MTP: `submirror_hits=40,572`, `submirror_repairs=14,868`, `submirror_fallbacks=0` (**73.18%** pure GPU hit, **100.00%** sync-free, `0` timeouts; L1 cache hit `91.14%` vs base `91.15%`).
  - MTP: `submirror_hits=6,987`, `submirror_repairs=9,582`, `submirror_fallbacks=0` (**42.17%** pure GPU hit, **100.00%** sync-free, `0` timeouts; L1 cache hit `92.10%` vs base `92.18%`).
  - `GGML_MOE_DEVREMAP_SUBMIRROR=0`: `submirror_hits=0`, `submirror_repairs=0`, `submirror_fallbacks=0`, matching base cache hit rates (`91.15%` / `92.18%`).

### Correctness & Build Gates

- **`test-backend-ops -o MUL_MAT_ID`**: `1617/1617 PASS` on `ROCm0` and `1617/1617 PASS` on `ROCm1`.
- **Greedy SHA-256 + every top-20 logprob (3 requests x 128 tok, No-MTP & MTP)**: **bit-exact PASS** (`meanKLD=0.000000`, `maxKLD=0.000000`, `top1=100.000%`, `probs_bitexact=True`) for both `base vs pr3_on` and `base vs pr3_off`.
- **Prefill-logit KLD (`llama-perplexity --kl-divergence`, `4 x 2048`)**: `base` `PPL = 7.6197`; `pr3_on vs base` `Mean KLD = 0.000000`, `Max KLD = 0.000050`, `Same top p = 100.000%` (identical to `base_r1 vs base` control).
- **3-arch HIP compile check (`gfx1201`, `gfx1100`, `gfx1151`)**: `3/3 PASS`, 0 new warnings (20 vs 20 baseline).
- **Static checks**: `git apply --check --whitespace=error` PASS on both `r574` and `r576`, `scripts/check-windows-portability.sh` PASS (0 violations), `scripts/check-hub-header-churn.py` PASS (0 hub headers touched).
- **Linux ROCm 10.2 delivery gates**: not run (no Linux host).
