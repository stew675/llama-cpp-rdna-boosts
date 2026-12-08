# r452 — the `TODO` #412 spread audit: the KLD "spread" is the BASE FILE's uint16 step, and the long-run text basins do not reproduce (2026-12-07)

The instrument record behind `TODO` #412's retirement and the six spread-aware gate conversions.  Box: gfx1201
(3x R9700), ROCm 10.2, build `438bb6c94` = the r451 tree `7412af5d` (`~/llama.cpp/build-rocm`).  Every arm uses
`HIP_VISIBLE_DEVICES` pinned, `--seed 42 --temp 0`, no `-lv` on any text arm, and `timeout` throughout.

## 1. The headline number was the instrument, not the model

`TODO` #412's evidence was "two identical fresh processes, `llama-perplexity --kl-divergence-base` dumped twice
and compared with `--kl-divergence`, read **Max KLD 4.9e-5**".  Run again on the r451 tree, 27B Q8_0,
`-c 512 --chunks 8`, `-t 16`, `-fa on`, 1 GPU (`-sm layer`), **10 consecutive comparisons against a base that was
dumped on that same build**:

| what | reading |
|---|---|
| two dumps, byte-compared | **identical** (1 013 178 324 bytes, 0 differing words) |
| `--kl-divergence` against that base, 10 fresh processes | `Maximum KLD 0.000054` in **10 of 10** |
| the full statistic block | Mean KLD −0.000000, 99.9 % 0.000048, 0.1 % −0.000053, Min −0.000061, RMS Δp 0.001 %, same top p 100.000 % |

A **constant** number in ten processes, against a base those processes reproduce byte for byte, is not a
run-to-run distribution.  It is the resolution of the stored base: `tools/perplexity/perplexity.cpp`'s dump
writer stores each log-prob as a `uint16` between `min_logit` (clamped to `max_logit - 16`) and `max_logit`, i.e.
`scale = (max_logit - min_logit)/65535` = a **2.44e-4** log-prob step, +-1.22e-4 of rounding.  The comparison
statistic is dominated by that rounding, which is why it is symmetric (max +5.4e-5 / min −6.1e-5, mean 0 to six
decimals) and why **every arm of the r400 record read the same magnitude** — 4.9e-5 (3 GPU `tensor`), 5.2e-5
(1 GPU `layer`), 6.4e-5 (`-fa off` + bf16 KV), 5.8e-5 / 5.9e-5 (the GDN switches), 5.4e-5 (BF16 weights), 5.3e-5
(the r385 build).  A real mechanism cannot be invariant across every seam the delivery has; an instrument floor
is.

So: **a `--kl-divergence` MAX is not a spread meter, and the KLD gate's `Mean KLD` criterion is unaffected** (the
mean is the rounding averaged over thousands of positions, which is why the gate reads `0.000000` and a real
change reads 1e-2..1e-3).  The rule is appended to `INVARIANTS.md` (r452).

## 2. Run-to-run dumps: 35 dumps, one difference, and it is not a distribution

Same shape, dumps compared by sha256:

| arm | dumps | distinct texts |
|---|---|---|
| `-c 512 --chunks 8` (the shape of the r400 measurement) | 16 | **1** |
| `-c 512 --chunks 4` | 10 | **1** |
| the first exploratory burst (`chunks 8`, before the meter was built) | 9 | **2** |

The single differing dump was one chunk's worth: **171 of the 2 040 scored positions** (2 421 935 of 506 580 960
uint16 log-prob words), and the positions were the tail of one chunk (84..254) — the signature of one forward
pass taking a slightly different path, not of a per-position noise floor.  It did not reproduce in 26 further
dumps of the same shape.  Recorded as an accepted, low-rate unknown (re-entry: any repeat, or any gate that sees
a real single-run divergence).

## 3. The long-generation text basins do not reproduce on r451

The r400 record's text evidence was `-n 512`, q8_0 KV, reasoning prompt, 3 devices `-sm tensor`: **4 basins over
8 identical runs**, first difference at ~word 435, while `-n 200` read one text 8/8.  Re-run on the r451 tree:

| arm | runs | distinct texts |
|---|---|---|
| `gate-spec-purity`'s manifest shape (`-c 102400 -n 512 -fa 1 -sm tensor`, q8_0 KV, `reasoning.txt`, `--reasoning on`) | 8 | **1** (`9ea0ee843e02`, 2 743 chars) |
| the same at bf16 KV | 8 | **1** (`49e1077c054e`, 2 746 chars) |
| the r400 4-axis record's EXACT command (`--load-mode mlock --batch-size 1024 --ubatch-size 1024 --ctx-checkpoints 64 --top-k 20 --top-p 0.95 --min-p 0.001 --presence-penalty 1.5 ...`), q8_0, **`-n 3000`** | 3 | **1** (`387a9361a6d1`, 12 616 chars) |

19 runs, one basin, at three shapes including the exact one the record used.  So the text oracle at long length
is **not currently a coin flip on this box**, and the r400 observation is either a since-fixed regression
(between r400 and r451: the r444 re-base, the r450 `VKQ_C` fix, the MoE promise lifetime, the F16 staging arena)
or an environmental state that could not be reconstructed.  Either way it is not reproducible evidence today, and
`TODO` #412's *rule* stays: the basin form costs nothing when two arms agree and it is the only form that can
tell "a difference" from "a near tie".

## 4. The gates: six rows, five conversions, one decision

`TODO` #412's audit table names six gates that compared single runs at >= 256 tokens.  Each got the decision the
table asked for:

| gate | `-n` | decision |
|---|---|---|
| `gate-host-read-transport.sh` | 1000 | **converted** — reference (`ref`, the mapping transport) re-runs `--repeats`-style (`REPEATS`, default 3) on a mismatch |
| `gate-spec-gdn-split.sh` | 600 | **converted** — the `plain` arm is the reference and re-runs on a mismatch |
| `gate-spec-align.sh` | 400 | **converted** — the knob-OFF arm re-runs as `REPEATS` FRESH servers carrying only the two single-slot requests |
| `gate-spec-width-band.sh` | 300 | **converted** — the band-OFF arm re-runs as `REPEATS` FRESH server rounds |
| `gate-mwr-exact.sh` | 256 | **converted** — the unfused chain (the oracle) is the reference on arms B/D/F, the dense default on C; its KLD point stays the strong half |
| `gate-graph-replay-width.sh` | 300 (server) / **64** (text) | **no change** — its 300-token server arms gate on a *census* (captures/replays), and its only text comparison (`n_max 7` vs `GGML_CUDA_GRAPH_MAX_TOKENS=8`) runs at `-n 64`, inside the measured-stable `-n <= 200` band |

Measured on the r451 tree with the conversions in place (all recorded in `gate-evidence.sh`):
`gate-host-read-transport` 30/30 (one text `afa4e008ac07`, auto 99.7 % of the best pinned arm);
`gate-spec-gdn-split` PASS (tail 16, one text `02c3e328c0ca`, n-gram mean accepted 53.33 vs 16.00);
`gate-mwr-exact` PASS (fold 123 with the per-expert scale, `default == unfused` on all four arms, anchor held);
`gate-spec-align` PASS (+37 / +21 / +30 % diverging pair, equal-length inert, `ncmoe` 47+1 -> 2+1);
`gate-spec-width-band` PASS (4 slots cut to 3, 323.1 -> 399.2 t/s = x1.235, 1/2 slots inert).

## 5. Two instrument defects found while converting (fixed in the same change)

1. **`gate-spec-align.sh`'s equal-length arm was a coin flip.**  Two co-batched requests are not a reproducible
   *timing* oracle either (`INVARIANTS.md` r377): whether the two slots' preps merge depends on arrival jitter,
   and the SAME arm on this box read `pair_same` **121.8** and **179.9 t/s** in one session — a −12 % "regression"
   that failed the gate.  The fix is r377's own rule: the concurrent pairs are sampled `TIMING_ROUNDS` (2) more
   times in a **separate timing-only server** (a separate process on purpose: the measured arm's log is what the
   split census is graded on, and extra requests in it inflate that census — measured 6 responses -> 2 boundary
   splits, 14 -> 4), and the criteria use the BEST aggregate per arm.  Re-measured: +3.7 / +1.3 / +4.8 % on the
   equal-length arms, i.e. inert and stable.
2. **A same-server repeat is not a basin.**  The first cut of the reference repeats ran inside the reference's
   own server; at 2 slots both slots then "read two basins" — an artifact: a unified cache's KV extent grows
   after the first round, and the FA KV split (hence the arithmetic) follows it.  The reference repeats are
   therefore **fresh server processes**, and with that the same arm reads ONE basin on every round
   (`gate-spec-width-band`, measured).

## 6. `TODO` #414: the failing test was a stale local metadata cache

`test-quant-type-selection` (`check-offline-tests.sh`, gate 49) read `Qwen3.6-27B 13/33 ftype sections` with
`[MXFP4_MOE] override count mismatch: listed 402, matched 306` and `expected mxfp4, got q8_0` on `attn_qkv`,
`attn_gate`, `ssm_alpha`, `ssm_beta`.  It is **not** block `0003`'s dispatch and it is **not** the snapshot:

* upstream regenerated the snapshot on 2026-11-23 (`a8f8294c4`, "update Qwen3.6-27B snapshot") for the FUSED
  tensor names — `attn_qkv_gate`, `ssm_beta_alpha`;
* `tests/gguf-model-data.cpp`'s `fetch_or_cached()` reuses a cached GGUF header **for ever, with no
  revalidation**, and this box's cache held a header downloaded on Sep 16, when the file had the UNFUSED names;
* so the test built its mock model from a five-week-old tensor list and compared it against a fresh snapshot.
  Clearing that one cache file makes the model read `33/33` and the suite `11/11 models passed`.

Fix (in `scripts/check-offline-tests.sh`, no patch artifact moves): a FETCH-BASED test (`test-quant-type-selection`,
`test-gguf-model-data`, `test-export-graph-ops`) that fails is re-run **once against an empty metadata cache**
(`LLAMA_CACHE` -> a fresh tmpdir; nothing of the caller's cache is deleted).  A pass there is reported as a
STALE-CACHE refresh and does not block; a failure there is a real mismatch.  Negative arm run on the real stale
file (restored): the retry reported `passes on a fresh cache -- the failure was a STALE metadata cache, not the
delivery`, and the run ended `OFFLINE_TESTS=PASS (4 environment-exempt test(s); 1 stale-cache refresh(es))`.

The upstream root cause is worth an upstream candidate (revalidate the cached header with the HF blob identity,
which the API call `detect_gguf_filename()` already makes, so it would cost nothing) — not done here, because the
delivery's gate is now self-healing and upstream's own CI sees the same drift on its own.
