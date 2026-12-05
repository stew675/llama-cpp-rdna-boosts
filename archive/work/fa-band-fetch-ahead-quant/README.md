# `fa-band-fetch-ahead-quant` — widening the band's fetch-ahead variant to iq4_nl

**Status: REFUTED (2026-12-05, r433 campaign).**  Not part of the delivery, not applied to any block, and not a
candidate for one: the measurement it existed to make came back at +1.1 %.

## The question

`benchmarks/2026-12-05-kv-type-size-speed-quality.md` measured `iq4_nl` at **equal size to `q4_0`** (4.5 bpw,
6.86 GiB of KV at 98k context on the 27B shape) and **35 % lower mean KLD at 16k depth** (0.0074 against
0.0114, with the gap widening with depth), but **8.1 % slower decode at d98304** (25.22 against 27.43 t/s).
If that deficit were a missing kernel variant rather than the codebook, `iq4_nl` would dominate `q4_0`
outright and the pair set could be reconsidered on quality alone.

The candidate was the RDNA4 band's **`fetch-ahead` variant**: the only variant of the fetch-ahead/window
kernel in the delivery, instantiated for `q8_0-q8_0` only (3 TUs: `fetch-ahead` ncols1 4 and 8,
`wide-fetch-ahead` ncols1 8).  Every other pair compiles just 1 band TU and runs the plain kernel, which is
why `q8_0` -- the *largest* pair -- is the fastest type at depth.

## What the prototype did (48 lines, 3 TUs)

* `ggml_cuda_fattn_mma_band_fetch_ahead_pair<type_K, type_V>()` — a constexpr pair predicate next to
  `ggml_cuda_fattn_mma_band_has_fetch_ahead()`, replacing the hard-coded `type_K == Q8_0 && type_V == Q8_0`.
  The band capability predicate itself never looked at the type (`DKQ/DV/ncols` only), so the restriction was
  an instantiation choice, not a kernel constraint.
* the runtime guard now compares each operand's native type against
  `ggml_cuda_fattn_native_type_from_kernel<type_K>()` instead of spelling `FATTN_KV_NATIVE_Q8_0`, and the
  launch site's `if constexpr` takes the same pair predicate.
* the 3 iq4_nl instantiations and the generator's emission condition (`generate_cu_files.py`).
* both `IQ4_NL` symbols showed up in `libggml-hip.so` (`ggml_type 20`), so the arm was not vacuous.

The patch is `fa-band-fetch-ahead-quant.patch`, sha256
`e43ca64f2f5cb4380def5bcca931d724c91a343d93273cfa6c8e76998ccb8a63`, cut against the **r431** tree
(`97ed70e88fb785471101e1d6ceada2bf51858950`) — it applies with context movement only; line numbers in
`fattn-mma-f16.cuh` have moved since (r432 amended block 0010, not this file).

## The measurement

27B Q4_K_M, 2 x R9700 (x8 pair) `-sm tensor -mg 0 -fa on`, `llama-bench -p 512 -n 128 -d 98304 -r 5`, the arms
interleaved and repeated:

| arm | tg128 d98304 |
|---|---:|
| iq4_nl, fetch-ahead **on** | **25.46 +- 0.01** |
| iq4_nl, fetch-ahead off (`GGML_HIP_FA_BAND_FETCH_AHEAD=0`) | **25.18 +- 0.02** |

+1.1 %, reproduces to 0.01 t/s across two interleaved passes.  Controls in the same session: `q4_0` 27.69,
`q8_0` 27.80.  Greedy text was **byte-identical** between the arms (`sha=db556809f0e6`, 96 chars, 27B iq4_nl
cache) and prefill was flat (687.5 against 686.7 t/s at d98k) — a schedule-only change, as designed.

## Why it cannot work

Fetch-ahead hides **DRAM latency for the raw K/V bytes**, so the payoff scales with bytes per row per head:

| type | bytes per KV row (head 256) | band op time, n_q = 1 (recorded) |
|---|---:|---:|
| q8_0 | 272 B | 148 us |
| q4_0 | 144 B | 156 us |
| iq4_nl | 144 B | **216 us** |

q8_0 has 1.9x the bytes to overlap and is latency-bound (the variant was worth ~13 % at KV 110592 there).
The 4.5-bpw band kernel is **dequant/issue-bound** — iq4_nl is 46 % slower than q8_0 at identical geometry —
so prefetching its loads attacks the wrong bottleneck.  Corollary: `q4_0` (also 144 B rows) would gain the
same ~1 %, which is not worth 3 TUs either.

## What would actually close the gap (not attempted)

A cheaper iq4_nl dequant in the band path: an LDS-resident 16-entry table, or a DPP-friendly nibble unpack.
That is a kernel-optimisation campaign, and it must re-prove the band's width purity (`gate-spec-purity.sh`,
`GREEDY-PURITY.md` §36) and the KLD point — "same values, different scheduling" is no longer the argument.

## Outcome

The r433 decision kept **both** pairs: `q4_0` (fastest 4.5-bpw decode, upstream's default) and `iq4_nl` (the
quality pick, whose advantage grows with depth); `q4_1` and `q5_0` were dropped instead, on the measurement in
`benchmarks/2026-12-05-kv-type-size-speed-quality.md`.  The prototype was reverted from `~/llama.cpp` and the
build re-cut at the delivery tree; only the 3 q8_0 symbols remain in `libggml-hip.so`.

## If this is ever revisited

The three facts to start from: (1) the pair predicate is the only gate
(`ggml_cuda_fattn_mma_band_fetch_ahead_pair`), (2) the band capability predicate is type-agnostic, (3) the
payoff tracks bytes per row — so measure a type's row size against q8_0's 272 B before spending the TUs.
