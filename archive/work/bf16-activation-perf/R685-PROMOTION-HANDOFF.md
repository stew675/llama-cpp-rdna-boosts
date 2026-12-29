# r685 promotion handoff — `bf16-activation-perf`

**Goal:** promote the campaign code into existing delivery blocks (no new/renumbered blocks), cut
`v20-96585a55b-r685` (base `96585a55b`, 20 official + `0300`), archive the campaign, and file the
residual TODO items approved by the maintainer.  Then tag/push/fork-refresh/release per AGENTS.md.

## Verified campaign code state

- Delivery repo `main` clean at `5f5fdb2d` (records 261228.029/.030 pushed); delivery `patches/`,
  `release.json` are still r684 and were restored clean after failed recut experiments.
- `~/llama.cpp`:
  - branch `bf16-act-perf` at `2bd12ba70` (tree `68f5d36a941e9de31a7c35dd5c8220807ea049e1`), built
    in `~/llama.cpp/build-rocm`; local-only, NOT pushed.
  - backup patches `wip/bf16-activation-perf/patches/0001-*.patch` .. `0013-*.patch`.
  - branch `r685-canon` at `adb93acad` (same final tree `68f5d36a...`) = **canonical r684 block
    chain + the 13 campaign patches**.  The canonical r684 block chain is the historical object
    `2b8baa6749321aa20c962276238be03bdfd0df5c` (tree `f4c5770791f208be505f9009efb1f0f67ad87397`),
    whose block commits match the `From` lines in the r684 `patches/*.patch` (`f9e57058b` = block
    0000, etc).  The working `rdna-boosts` branch at `dc4e2bfc4` has the SAME final tree but a
    DIFFERENT per-block rung ownership; use `r685-canon` / `2b8baa674` as the recut source, not
    `dc4e2bfc4`.

## Gate evidence already green (gfx1201, campaign build)

- `test-backend-ops -o MUL_MAT` 4126/4126; `-o MUL_MAT_ID` 1805/1805.
- Default F32 canonical `gate-prefill-logits.sh`: **0.000000 / 100.000 %**.
- BF16 candidate `--candidate-env LLAMA_ARG_ACT_TYPE=bf16`: **0.000866 / 98.833 %** (limits
  0.005 / 98.0; r675 row 0.000783 / 98.696 %).
- F32 coherence Qwen3.5-4B Q8_0: `111 chars sha=7e6229b260f6` (1 GPU `-sm layer` and 3-GPU tensor).
- BF16 Qwen4 Q4_K_M hashes: short `21760620d4ab`, long `09983a97bde5` (`8410e4da2a58` under
  `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`), 600-token `54c4744ca136`, identical across default /
  `LLAMA_HC_GATEMIX=0` / `LLAMA_HC_GATEMIX_BF16=0`.
- MTP four-axis (Qwen4 Q4_K_M BF16 + external `mtp-Qwen4-35B-A3B-Q4_0.gguf`, `-n 2000`):
  `none == draft-mtp` on all four axes (`9f20550520db`, `5d7c8e4f5ae0`, `d76b20260d9b`,
  `a36b056175c4`), prose acceptance 0.55495; target+draft `act_type = bf16` 0 declines.
- Server shape: target+draft `act_type = bf16`, 0 declines, output identical to F32.
- `llama-bench` Qwen4 Q4_K_M: F32 pp512 4155.87 / tg32 96.46; BF16 4196.89 / 97.86.
  Qwen3.5-4B Q8_0: F32 9111.81 / 107.79; BF16 8489.60 / 105.31.
- GPU fault check clean.  Details in `MEASUREMENTS.md` §17–§18.

## Promotion mechanics — attempted and BLOCKED, read this first

`scripts/recut-chain.py` (default repair or minimal/custom repair) was tried on both chains.  On the
canonical chain `r685-canon` (`adb93acad`) it produces the correct final tree (`68f5d36a...`) but
**104 unbalanced rung-file versions** (ratchet 76; old r684 has 73) and **44 closure violations**
(ratchet 32; old r684 has 17, 12 NEW).  The script's repair passes are not idempotent on the
already-recuted r684 chain and redistribute ownership in untouched files (src/llama-context.cpp,
common/arg.cpp, ggml-backend-meta.cpp, etc.).  A wrong ownership map also creates new inversions.

What is needed is a promotion that preserves the r684 rung ownership for untouched lines and inserts
campaign lines only into their owning block, then closes any residual splits minimally.  Do not use
the 104/44 recut output; the delivery working tree was restored to r684 after the failed attempt.

Candidate per-path `--temp-owner` mapping (campaign lines to block; also in `/tmp/r685_owners.txt`):
```
ggml/src/ggml-cpu/ggml-cpu.cpp=0010
ggml/src/ggml-cuda/common-context.cuh=0006
ggml/src/ggml-cuda/convert.cuh=0003
ggml/src/ggml-cuda/fusion-predicates.cuh=0007
ggml/src/ggml-cuda/gated_delta_net.cu=0005
ggml/src/ggml-cuda/gated_delta_net_chunked_bf16.cu=0005
ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu=0011
ggml/src/ggml-cuda/ggml-cuda.cu=0010
ggml/src/ggml-cuda/hc-mix.cu=0010
ggml/src/ggml-cuda/hc-mix.cuh=0010
ggml/src/ggml-cuda/hyperconn.cu=0010
ggml/src/ggml-cuda/hyperconn.cuh=0010
ggml/src/ggml-cuda/mm.cu=0012
ggml/src/ggml-cuda/mm.cuh=0003
ggml/src/ggml-cuda/mmb.cu=0006
ggml/src/ggml-cuda/mmid.cu=0003
ggml/src/ggml-cuda/mmid.cuh=0003
ggml/src/ggml-cuda/mmq-config.cuh=0003
ggml/src/ggml-cuda/mmq-moe-kq-f16.cu=0006
ggml/src/ggml-cuda/mmq.cu=0012
ggml/src/ggml-cuda/mmq.cuh=0016
ggml/src/ggml-cuda/mmvf.cu=0003
ggml/src/ggml-cuda/mmvf.cuh=0003
ggml/src/ggml-cuda/mmvq-ksplit-body.inc=0007
ggml/src/ggml-cuda/mmvq-moe.cu=0006
ggml/src/ggml-cuda/mmvq-moe.cuh=0006
ggml/src/ggml-cuda/mmvq.cu=0003
ggml/src/ggml-cuda/moe-weighted-reduction.cu=0006
ggml/src/ggml-cuda/norm.cu=0007
ggml/src/ggml-cuda/topk-moe-body.inc=0007
ggml/src/ggml-cuda/topk-moe-dev.cuh=0007
ggml/src/ggml-cuda/topk-moe.cu=0007
ggml/src/ggml-cuda/topk-moe.cuh=0007
ggml/src/ggml-cuda/unary.cu=0007
ggml/src/ggml-moe-weighted-reduction.h=0006
ggml/src/ggml.c=0010
src/llama-graph.cpp=0012
src/models/qwen4exp.cpp=0010
```
Adjust any mapping that causes new closure inversions (closure check must be <= 32, ideally 17;
syntax <= 76; `validate-set.sh` enforces both).  A better route may be to take the existing r684
patch rungs as the base ownership and fold only the campaign diff per file (e.g. replay old block
commits with a per-file cherry-pick/fixup), rather than re-deriving all ownership from blame.

After a clean recut:
1. Fix whitespace: intermediate rungs gain blank-at-EOF in `common-rdna-dev.cuh`, `fattn-rdna.cuh`,
   `gated_delta_net_chunked_bf16.cu`, `ggml-cuda-instrument.cuh`, `fattn-tile-gqa6-fold.cuh`,
   `topk-moe.cu`, `src/llama-kv-region.cpp`; `ggml/src/ggml-cuda/hc-mix.cu:2486` has trailing
   whitespace (`    `).  Strip the trailing blank lines in those intermediate rungs and the
   whitespace-only line in hc-mix.cu (matches earlier releases' cleanup pattern).
2. Add 3 `FILE-SET-RETIREMENTS.tsv` rows for transition `v20-96585a55b-r684` if
   `check-rung-file-sets.py` reports them: block 0013 env `LLAMA_DFLASH_DEV` (moved/carried by
   another block), block 0012 file `ggml/src/ggml-cuda/ggml-cuda-vmm.h` (shrunk from 7 to 3 added
   lines, now 0000/0001/0016 carry the rest), block 0012 file `src/llama-context.cpp` (shrunk
   648 -> 219 added lines, now 0000/0001/0013/0019 carry the rest).  Restore instead if the
   final content actually lost them.
3. `scripts/make-patches.sh ~/llama-recut-r685f <base> HEAD` (fork path = the clean recut repo),
   `scripts/make-release.sh --fork <recut> --base 96585a55b --base-tree df62369c... --release
   v20-96585a55b-r685`, `scripts/validate-set.sh` (must PASS all 15 checks).
4. Update `patches/README.md` with the campaign promotion amendment and per-block placement,
   `CONTRIBUTORS.md` unchanged (internal campaign), `WORKLOG.md` new r685 entries, archive
   `wip/bf16-activation-perf/` whole (no stub, like prior campaigns) to
   `archive/work/bf16-activation-perf/` with `RESOLUTION.md`, update `wip/CAMPAIGNS.md` banner,
   and update `NEXT-SESSION-PROMPT.md`/references.
5. Create approved TODO items (next free `#507`): (a) cross-arch builds/tests on fingon (gfx1100)
   and halo (gfx1151) for the released BF16 changes (series applies/tree matches, builds/tests not
   completed in this session); (b) the BF16 server-MTP short-arm regression vs F32 (prefill -3.6%,
   decode -11.4% on Q4_K_M+external MTP head with identical acceptance/output); (c) BF16-weight
   (`wtype 2`) HC gates stay on cuBLAS/`DSV4_HC_PRE` instead of the fused `hc_gate_mix` path (a
   BF16-WMMA path was deliberately not added because it is not chain-exact).  Update the open table
   and detail sections; confirm these are the maintainer-approved follow-ups.
6. Release actions per r684 entry (`WORKLOG.md` 261228.017): commit delivery changes on `main`,
   tag `v20-96585a55b-r685`, push `main` + tag, `scripts/fork-refresh.sh --push --yes` (fork-only,
   never upstream), verify `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
   equals `.tip`, verify container publishing / `--verify-only` (off-host radiance worker), and
   record post-release notes.  Maintainer explicitly approved promoting and archiving the campaign
   and target r685; still avoid editing `patches/`/blocks beyond folding the campaign into existing
   blocks (no new block/renumbering).

## Environment / cleanup notes

- `~/llama.cpp` branch `r685-canon` at `adb93acad` is available and clean; `bf16-act-perf` at
  `2bd12ba70` is the campaign branch (build in `~/llama.cpp/build-rocm`).
- Leftover recut scratch dirs: `~/llama-recut-r685`, `-r685b..-r685f`; the r684 canonical recut
  repo `~/llama-recut` is old and not r684.
- Remote `fingon`/`halo` are clean on `rdna-boosts` at `dc4e2bfc4`; do not leave builds running.
- Campaign is 6h old; the user wants this wrapped up, so prioritize: clean fold + validate-set +
  release metadata/tag, then archive/TODOs.  Report any remaining finding before tag if it blocks.
