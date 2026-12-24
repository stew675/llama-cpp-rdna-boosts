# RESOLUTION — PR #616, two-tier coalesced span ring and cross-device span-ring peer reuse, promoted r616 (paired with #615)

**Status: PROMOTED (2026-12-23, r616).**  Contributor PR #616 (`@zhq445078388`) carries two standalone
commits on r604 + #613 + #614: a split-aware two-tier coalesced span ring (`moe-span-ring-plan.h`; 16 large
+ 64 compact = 80 entries in the same `<= 32 * full_alloc` pinned ceiling; `MOE_HOST_POOL_SPAN_TWO_TIER=1`
default ON, `=0` restores the legacy 32-entry uniform ring) and cross-device portable span-ring peer reuse
(`MOE_HOST_POOL_SPAN_PEER_REUSE=1` default ON, `=0` disables; split span reads leave a read-only full-expert
tag in the shared portal ring and sibling GPUs serve hits with zero storage reads, guarded by per-device
reader events drained before reuse).

**Assessment.**  The mechanisms are sound and reproduce on Linux gfx1201 / ROCm 10.2, with every switch arm
greedy-identical.  On the delivery's partial-pool Flash-Next STEW675-IQ4_NL 2-device `-sm tensor -ncmoe 48`
arm (`MOE_HOST_LIMIT_FRAC=40`, `-ub 2048`, prose 5246 tokens), the integrated default reads **818.1 t/s**
vs the r615 baseline **720.3 t/s** (+13.6 %), `TWO_TIER=0` 770.0, `PEER_REUSE=0` 731.2, both off 726.2, all
text `25 chars sha=6145e62c557a`; the MTP `-ub 6144` arm reads **720.6 t/s** vs the r615 baseline 658.4 t/s
(+9.5 %), both text `82 chars sha=2ef992dd5ec6`.  The `-lv 4` census shows the two-tier ring (80 entries:
64 compact + 16 large, 450.5 MiB pinned) and peer reuse active (3677 hits / 6730 experts / 5685.8 MiB saved
on the `-ub 2048` arm; 3584 hits / 6486 experts / 5493.0 MiB on MTP).  Two submission claims are corrected in
the record: (1) the premise that "#613's split layout was 8L+96c" is false for the delivered tree — #613/#614
shipped the legacy 32-entry uniform ring, and this PR replaces that layout, not an 8L+96c one; (2) the
claimed `387.4 ms -> 0.6 ms` `ring_wait` A/B is not reproduced as an absolute figure on the Linux r615
baseline (our baseline read 17.2 ms in the MTP arm; the integrated default reads 77.5 ms there and 76.0 ms
in `-ub 2048`), yet the combined two-tier + peer-reuse change is a measured prefill gain in both arms and all
switch arms are bit-identical.  The submission's Windows arms remain theirs.

**Integration adaptations.**  Folded into block `0012` (no block added/renumbered/retired): the new pure-C++
`moe-span-ring-plan.h`, all `moe-expert-cache.cu` changes (span-ring layout cache, compact/large tiering,
per-device reader event masks, peer cache tags, `span_ring_forget_locked`, peer-hit service path), and tests
appended to `tests/test-moe-cache-plan.cpp` (constants/budget, reclassification, tier growth, compact
promotion).  Both new kill switches are documented in `DIAGNOSTIC.md` §1.2.1; `MOE_HOST_POOL_SHARED_SPAN_RING`
was updated with the Linux multi-device validation.  The submission's two patch files and README are
preserved verbatim here.

**Validation (r616 tree `574505690d33f305fcf88b351b7f99a1676c91cc`, derived tip `20efca187`, release
`v20-6a72ead81-r616`).**  `validate-set.sh` PASS (closure 4 within ratchet 32, rung 0 unexplained, hub
churn 0, credit 0 debt, check 14 OK); `test-moe-cache-plan` extended PASS; canonical `gate-prefill-logits.sh`
0.000000 / 100.000 %; host-expert `-sm tensor` all-8-switches-off exact-fallback 0.000000 / 100.000 %
(base PPL 3.0101); `gate-host-pool.sh` 60/60 (tsplit/tsplitnosink text `156 chars sha=83d058e8af9c`);
`gate-moe-promise.sh` PASS; `gate-moe-residency-repro.sh --quick` PASS; `gate-spec-purity.sh --no-probe
--no-four-axis` PASS (`7faa30b876f7` / `9fde951db8b9`); `gate-meta-slot.sh` PASS; `gate-gather-mask.sh`
10/10; `gate-fusion-alias-copy.sh` PASS; `gate-host-expert-text.sh --quick` PASS (`337 chars
sha=bed4f0c88454`); `test-backend-ops -o MUL_MAT_ID` 1793/1793; coherence 4B `111 chars sha=7e6229b260f6`
(1 GPU and 3-GPU tensor); cross-arch builds gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) / gfx1151
(`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean.  Full measurement record:
`benchmarks/2026-12-23-pr615-pr616-moe-host-pool-overflow-startup-span-ring.md`.

Submission files: `README.md`, `0001-ggml-cuda-split-aware-two-tier-span-ring-sizing.patch`,
`0002-ggml-cuda-cross-device-portable-span-ring-peer-reuse.patch`.

Record: `WORKLOG.md` 261223.024; `patches/README.md` 261223.024; `INVARIANTS.md` r616; `CONTRIBUTORS.md`;
`ENVIRONMENT.md` §1.2.1; `DIAGNOSTIC.md` §1.2.1; block `0012`; release `v20-6a72ead81-r616`.
