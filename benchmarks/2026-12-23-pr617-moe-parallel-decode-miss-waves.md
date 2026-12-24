# PR #617 — parallel qd=12 decode-miss NVMe wave engine and sub-mirror batch repair (r618)

**Change.**  Contributor PR #617 (`@zhq445078388`, base r604 + #614, folded on the r617 tree into block
`0012`).  `moe-expert-cache.cu` gains a parallel decode-miss wave engine over the existing `pf_read_pool`:
when the eager decode path or the sub-mirror inline-repair path has >= 2 unique disk-backed misses it
prefetches up to `MOE_DECODE_MISS_QD` (default 12, clamped 1–16) through `pf_read_pool` with `g_mutex`
released, filling drained L2 pool slots directly (`slot_state == 4`), reserved idle bounce-ring entries or
portable `g_split_cold` slots while keeping at least one spare per ring.  The engine defers transport
re-open/escalation while a wave is in flight (`g_decode_io_inflight` / `pool_transport_flush_pending_locked`),
re-validates table identity and `g_tables_gen` after every relock, is exception-safe (`decode_io_wave_guard_t`
RAII, pre-reserved inflight keys), waits out in-flight waves in `moe_cache_forget_all()`, and falls back to
the serial stream-ordered path under stream capture (`moe_stream_is_capturing`) or an active
`MOE_HOST_POOL_FILL_FAULT`.  `devremap_submirror_repair_batch()` batches up to `MOE_DEVREMAP_MAX_JOBS`
sibling tables of a layer through the same engine, with the existing `MOE_EXPERT_CACHE_DEDUP` switch
reused unchanged.  New default-ON kill switch `MOE_DECODE_MISS_PARALLEL` (`=0` serial); tuning
`MOE_DECODE_MISS_QD` (default 12).  `-lv 4` teardown prints `parallel decode reads (qd=N): W waves, E
experts, X MiB, Y ms (Z MiB/s)`.

**Platform and methodology.**  Linux gfx1201 (2x R9700), ROCm 10.2.0, never run in parallel.  Baseline =
r617 tree `d29c824d681e15d79e8c58552b49c83586ee690f` (`4b4311b61`), patched = r618 tree
`ec98f22db0c683f13a4085b0e85fb6941bcbd368` (`62ae90672`).  Pins `ROCBLAS_USE_HIPBLASLT=0
MOE_EXPERT_HEATMAP=load MOE_HOST_LIMIT_FRAC=40`.  Model: Flash-Next STEW675-IQ4_NL (93.23 GiB), 2 devices
`0,1`, `-sm tensor -ncmoe 48 --load-mode dio --lazy-mode on --lazy-size 512`, `-c 8192 -ctk q8_0 -ctv
q8_0 -fa on -b 2048 -ub 2048 -t 8`, short prompt `The capital of France is`, greedy `--seed 42 --temp 0`.

**Eager decode-miss arm (`GGML_MOE_DEVREMAP=0`, n=64).**

| arm | greedy text | Generation |
|---|---|---:|
| r617 baseline | `156 chars sha=83d058e8af9c` | 30.7 t/s |
| r618 default (`MOE_DECODE_MISS_PARALLEL=1`) | `156 chars sha=83d058e8af9c` | **36.7 t/s (+19.5 %)** |
| r618 `-lv 4` mechanism | `156 chars sha=83d058e8af9c` | `parallel decode reads (qd=12): 177 waves, 851 experts, 714.5 MiB, 168.4 ms (4242.4 MiB/s)` |

**Default devremap arm (n=128, two interleaved rounds).**

| arm | greedy text | Generation (round 1 / round 2) |
|---|---|---:|
| r617 baseline | `156 chars sha=83d058e8af9c` | 33.0 / 32.4 t/s |
| r618 default | `156 chars sha=83d058e8af9c` | **33.9 / 33.3 t/s** |
| r618 `MOE_DECODE_MISS_PARALLEL=0` | `156 chars sha=83d058e8af9c` | 32.5 / 32.4 t/s |

The default arm's `-lv 4` census prints `parallel decode reads (qd=12): 180 waves, 928 experts, 779.7 MiB,
180.7 ms (4315.7 MiB/s)` and `device remap sub-mirror: submirror_hits=... submirror_repairs=...` (the
batch-repair path runs; the baseline prints no parallel-decode line).  `llama-bench -p 16 -n 128 -r 2 -b
2048 -ub 2048` on the same arm reads pp16 100.43 ± 9.00 -> 102.83 ± 1.45 t/s and tg128 51.48 ± 1.35 ->
51.43 ± 2.52 t/s (flat within run noise; the interactive decode-miss-heavy arm above is the instrument that
sees the parallel read).

**Claim accuracy.**  The mechanism reproduces on Linux and is sound; the prefill-logit exact-fallback A/B
against `MOE_DECODE_MISS_PARALLEL=0` is `0.000000 / 100.000 %` (base PPL 3.0101), and all greedy text arms
are byte-identical.  The PR README names block `0008` as the target fold; the delivered tree folds these
lines into block `0012` (the block that owns the `moe-expert-cache.cu` layer changes since r615/r616) with
no block added/renumbered/retired.  The submission's Windows 11 / 2x R9700 arms (up to +25.2 % MTP / +13.9 %
no-MTP) remain theirs; on Linux the eager arm reproduces a clear gain (+19.5 %) while the default devremap
arm is a smaller positive (+2-5 % on the interactive arm, flat on `llama-bench`), so no Windows figure is
claimed here.  One telemetry gap was corrected: the two new repair success paths now call
`decode_tok_note_locked` to match the existing W3-2 decode-token census.

**Gates (r618 tree `ec98f22db0c683f13a4085b0e85fb6941bcbd368`).**  `validate-set.sh` PASS (strict 21/21,
tree match, closure 4 within ratchet 32, rung 0 unexplained / 0 moved / 5 new env, hub churn 0, credit 0
debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`check-windows-portability.sh` clean; `check-offline-tests.sh` PASS (4 environment-exempt); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; host-expert `-sm tensor` exact-fallback point against
`MOE_DECODE_MISS_PARALLEL=0` **0.000000 / 100.000 %** (base PPL 3.0101); `gate-host-pool.sh` **60/60**
(`ref`/`dio`/`nodisk`/`fail`/`late`/`pinlate`/`pin0`/`tsplit`/`tsplitnosink` all `156 chars
sha=83d058e8af9c`); `gate-moe-promise.sh` PASS (seq + fault `595 chars sha=c16ca3874bc2`);
`gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9149,
acceptance 0.68836); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (`7faa30b876f7` /
`9fde951db8b9`); `gate-meta-slot.sh` PASS; `gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh` PASS;
`gate-host-expert-text.sh --quick` PASS (`337 chars sha=bed4f0c88454`); `test-backend-ops -o MUL_MAT_ID`
1793/1793; coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor;
cross-arch carrier builds rc 0 and coherence gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and
gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean over the gate windows.
