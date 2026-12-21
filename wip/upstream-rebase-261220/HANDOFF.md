# HANDOFF — campaign `upstream-rebase-261220` RELEASED as `v20-6a72ead81-r579`

**Rewritten after the 2026-12-21 promotion session.** If this file and `LEDGER.md`
disagree, the ledger wins.

## 0. The one-line state

**RELEASED.**  Campaign `upstream-rebase-261220` was promoted: final snapshot `6a72ead81`, final delivery
tree `075df07dfd9a080c06ada295992aed934ce84937` (canonical tip `f1b11d0194c16c72946da2136fa3dec71abfa7ec`),
release `v20-6a72ead81-r579`, tag `v20-6a72ead81-r579` on delivery `main` commit
`ffc09dd277a4f274efde5d034ffec34d00cc8051`; personal fork `rdna-boosts` refreshed to `f1b11d019`;
off-host ROCm 10.2 container worker build pushed and verified (`--verify-only` exit 0, 6 tags resolve, full 11-arch module).

| | |
|---|---|
| delivery set | base `6a72ead81`, base_tree `ad1374cb99ebff22069537737abc469c39f47fc1`, canonical tip `f1b11d0194c16c72946da2136fa3dec71abfa7ec`, tree `075df07dfd9a080c06ada295992aed934ce84937`, 21 default blocks (20 official `0000`-`0019` + temporary `0300`), 0 optional |
| release | `v20-6a72ead81-r579` (latest previous numeric tag r578) |
| carry branch | `rebase-261220/carry` @ `f99141965c9c3de3c7d06f1285c29b5582f5440a` (tree `075df07d`), clean; `rebase-261220/set` @ `f1b11d019` (tree `075df07d`) |
| up / master | `rebase-261220/up` = `master` = `6a72ead8115d17ffe8d37bd32d49cd1135548f96`; `rdna-boosts` in `~/llama.cpp` = `f1b11d019` (checkout left on `rdna-boosts` by `fork-refresh.sh`) |
| evidence | tree `075df07dfd9a080c06ada295992aed934ce84937` recorded with `gate-evidence.sh`: full final ladder PASS/REPORTED (see `WORKLOG.md` 261221.001); cross-arch fingon gfx1100 and halo gfx1151 synced/rebuilt/green on `075df07d` |
| remotes | personal fork `rdna-boosts` = `f1b11d0194c16c72946da2136fa3dec71abfa7ec` (tree `075df07d`); fingon and halo at carry `f99141965` / tree `075df07d` |

## 1. What was done in the promotion session

- **One in-flight correctness fix** found by `gate-lora-fusion.sh`: the multi-(ADD/MUL) fusion in
  `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` lacked a memory-range alias check; with a LoRA adapter the adapter
  operand could overlap the final residual output buffer, racing reads/writes across threads (nondeterministic
  text across 12 runs).  Fixed by calling `ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_fuse, out_nodes, 1)`
  before launching the fused chain; folded into block `0011`, carrying the set/release chain forward
  (`6a72ead81` base, set tree == carry tree `075df07d`, tip `f1b11d019`).  Verified 3/3 gate + 12/12 stable
  LoRA decode, no-LoRA unchanged.
- **Final gate ladder on tree `075df07d`** (gfx1201 local): all MANIFESTS release/ladder gates run and recorded,
  including MTP four-axis (`-n 3000` R/P/C/K plain == draft on all four, acceptance 0.52564/0.80888/0.87616/0.99200),
  batched-bench, spec purity/width band, hc-fusions, ple-conv, qsa purity (Qwen4 + Flash-Next), gdn-epi, meta-slot,
  all server gates, host-pool 61/61, kv-residency, gather-mask, inkling-decode, norm-rows-alias, grid-stall-pad,
  glu-inplace, lora-fusion, fusion-alias-copy, embeddings, model-scan, fast-topk, loop-layer, ffn-even and the
  cross-arch boxes.  REPORTED exceptions: `gate-park-idle-slots` E!=E1, `gate-moe-promise` fault-arm intermittent
  HIP capture abort, `gate-moe-cache-cli` F SKIP, `gate-spec-draft-window` benign warning line, and stale
  expectation/positive-control on `gate-loop-layer-split` / `gate-ffn-even-split` (see WORKLOG 261221.001).
- **TODO follow-ups** extracted with maintainer pre-approval: `#483` (D403 qwen4exp strided-gate op-level A/B
  owed) and `#484` (D407 sparse-tile FA on RDNA3/4/CDNA vs GCN-only invariant open); next free handle `#485`.
  `DECISIONS.md` r579 outcomes appended (D403/D407 unchanged; D401 etc CARRIED).
- **Release actions:** merged `rebase-261220` fast-forward into `main`, pushed `main` + `rebase-261220`, pushed
  annotated tag `v20-6a72ead81-r579`, ran `scripts/fork-refresh.sh --push` (personal fork refresh to
  `f1b11d019`), triggered off-host container watcher on `radiance`; `release.json.release` == tag; `validate-set.sh`
  PASS on final tree.

## 2. Open items / notes

- **D403 (`TODO` #483):** qwen4exp delivery graph kept; op-level A/B of upstream `79513e8fb` strided
  attention-output-gate hunk still owed.
- **D407 (`TODO` #484):** delivery keeps GCN-only sparse-tile FA gates; upstream RDNA3/4/CDNA measurement /
  decision still open.
- **Known pre-existing issues (not regressions):** `test-llama-archs gemma4` abort (INVARIANTS r486 item 4);
  `ctest test-tokenizers-ggml-vocabs` git-lfs pointer failure (REPORTED); pytest absent; `gate-park-idle-slots`
  E!=E1; `gate-moe-promise` fault-arm capture abort; `gate-moe-cache-cli` F SKIP; `gate-spec-draft-window`
  benign warning; stale anchors in `gate-loop-layer-split`/`gate-ffn-even-split` (new-base re-record owed).
- **Container images:** ROCm 10.2 only, built/pushed off-host by the `radiance` worker watcher; confirmed with
  `scripts/build-containers.sh --verify-only` on `radiance` (exit 0, 6 tags resolve, full 11-arch module; record WORKLOG 261221.003).
