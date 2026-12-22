# wip/speculative-ema-hybrid-arbiter-r578

> Standalone patch, **rebased onto `v20-6a72ead81-r589` (`origin/main` `a683a26d`; delivery tip `9bb833378`, tree `02583055faddabba762c6cfd6025ef18a80206bc`)** (fold block `0013`; zero overlap with `moe-expert-cache.cu` / `mmb.cu`).  The patch bytes are unchanged from the `r583` rebase (it was regenerated then to absorb the upstream `common/speculative.cpp` line drift between `r578` and `r583`), and applies on clean `r589` with `git apply --check --whitespace=error`, 0 offsets / 0 fuzz (`common/speculative.cpp` and `docs/speculative.md` did not change between `r583` and `r589`).  The silicon numbers below were measured on `r578` and were not re-run on `r589`.
> Build and GPU verification ran on Windows 11 WDDM (AMD Adrenalin 26.12.1, 1x Radeon AI PRO R9700 `gfx1201`).
> Linux ROCm 10.2 delivery gates: **not run (no Linux host)**.

Adds a lightweight, deterministic EMA hybrid arbiter inside `common/speculative.cpp` (`+386 / -3`; `docs/speculative.md` `+10 / -0`) that activates **only** when both an n-gram speculator (`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, or `ngram-cache`) and `draft-mtp` / `draft-mtp-adaptive` are configured together in `--spec-type`.

## Why

Previously, `common_speculative_draft` unconditionally let any n-gram hit preempt `draft-mtp*` in priority order, causing up to **-21.9% TG regression** when noisy short n-gram matches stole verify steps from high-acceptance `draft-mtp*`.  The arbiter compares the n-gram candidate's expected accepted tokens (bucketed by draft length, with a 1.05x bonus for skipping the MTP draft pass) against `draft-mtp*`'s per-position acceptance EMA (with `dp.n_max` ceiling protection so tail-truncated drafts do not drag down `mtp_eff_k`), periodic exploration probes, and automatic n-gram fallback if MTP produces an empty draft.

## Compliance With `#576` Promotion Red Lines

1. **`n_rs_seq <= 7` untouched**: Zero changes to recurrent-state rollback depth, `llama-context`, target graphs, or GDN/attention kernels (`--spec-ngram-simple-size-m 6` / `--spec-ngram-mod-n-max 7` remain inside the 8-row greedy-exact band).
2. **Zero arithmetic drift**: Pure drafter-selection logic inside `common/speculative.cpp`; zero target-graph edits.
3. **100% greedy bit-exactness**: Verified identical SHA-256 across all 3 arms on every rep of both workloads.
4. **Zero single-drafter impact**: When only one speculator family is active, `arbiter.active == false` (zero overhead, zero extra log lines).
5. **Default-on with kill switch**: `LLAMA_SPEC_HYBRID_ARBITER=0` restores legacy unconditional priority order.
6. **Zero new CLI flags**: Uses existing `--spec-type` flags + `LLAMA_SPEC_HYBRID_ARBITER`; `docs/speculative.md` updated in pure ASCII/LF.
7. **100% original implementation**: Written from scratch for `llama.cpp`'s `common_speculative` architecture.

## Verification (1x R9700, `Qwen3.8-Flash-Next IQ3_S` + `mtp-Q4_0`, `n_predict=256`, greedy `seed=42, temp=0`, 3 reps each)

| Arm (Same Binary) | Prompt A (6.33k) TG (t/s) | Prompt A Acc / Mean Len | Prompt B (C++ Code) TG (t/s) | Prompt B Acc / Mean Len | Greedy Bit-Exact |
|---|---:|---:|---:|---:|---|
| **Arm 1**: Pure `draft-mtp` (`n_max=4`) | `32.07 +/- 2.60` | `0.601 / 3.40` | `23.90 +/- 2.04` | `0.884 / 4.52` | Reference |
| **Arm 2**: `ngram-simple,draft-mtp` (`ARBITER=0`) | `28.71 +/- 1.17` (`-10.5%`) | `0.561 / 3.31` | `18.66 +/- 1.08` (`-21.9%`) | `0.621 / 4.00` | **100% PASS** |
| **Arm 3**: `ngram-simple,draft-mtp` (`ARBITER=1`) | **`30.12 +/- 2.44` (`+4.9%` vs Arm 2)** | **`0.585 / 3.36`** | **`24.09 +/- 0.97` (`+29.1%` vs Arm 2, `+0.8%` vs Arm 1)** | **`0.812 / 4.33`** | **100% PASS** |

- **Build & hygiene**: 0 CR / 0 BOM / pure ASCII, `git diff --check` 0 errors, `git apply --check --whitespace=error` PASS on clean `r578` and 4-PR stack, 0 warnings in `common/speculative.cpp`, `test-arg-parser.exe` PASS.
- **Arm 1 zero-overhead check**: `0` `hybrid_arbiter` log lines.
- **Arm 3 telemetry**: `hybrid_arbiter: ngram_wins=15 mtp_wins=403 ngram_preempt_skipped=88 ngram_probes=3 ngram_fallbacks=0 ema_mtp_p0=0.971 ema_ngram=(0.45,0.62,0.71,0.88)`.
- **Multi-slot `-np 2` concurrent smoke**: PASS (2 concurrent 64-token requests, zero crashes / zero slot cross-talk).
- **Linux ROCm 10.2 delivery gates**: **not run (no Linux host)**.
