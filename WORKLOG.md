# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.

## 261209.010 (r466) -- the release actions: the tag, the workflows, the fork branch, and the worker's apply

**Tagged `v18-8e821c729-r466`** (delivery commit `e5aa3d33`, tag object `48a47055`, both pushed) and pushed `main`.
The tag-triggered workflows are **green**: *Release patch set* published the assets (`patches.tar.gz`, 2 993 524 B,
`rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`) and *Validate delivery set* passed on `main` and on the tag.

**The personal fork carries the release.**  `scripts/fork-refresh.sh --build --gates --push --yes` re-cut
`rdna-boosts` from `patches/` at base `8e821c729`, asserted tree `7532f6fa` == `release.json.tree` and tip
**`aa43975e4d82fdf2054425f1cc729f51cceb96f8`** == `release.json.tip`, built the tree, ran `check-shlib-symbols.sh`
(16 libraries, 8 stale sonames skipped), the coherence arm and `gate-prefill-logits.sh` (PASS), then force-pushed to
the personal fork only.  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same
value.

**The worker's tier-2 run applied the new set on a second machine.**  `radiance`'s clone had an untracked
`tools/ui/` (a build artifact) so its `509d522e` run stopped on `apply-all.sh`'s clean-tree refusal, which was a
worker-state defect and not the set: the directory was removed, and the r466 run's apply step then read
`strict, tree 7532f6fa3f0a0d2bbd97a5ddb8e61a6665711e0e == release.json.tree` before the run was stopped to hand the
box to the image build.

**The PR #465 reply is posted and the PR is closed out** (`@zhq445078388`, comment 7575555798, closed
2026-12-10T04:59:10Z as the other promoted PRs are): what was verified here, that the Windows arms are their
measurement and ours are the neutrality arms, the two wording corrections, the three code corrections, and where the
credit sits.

**The container images are run by the maintainer by hand on `radiance`** (`scripts/build-containers.sh --push
--prune` for the tag, then `--verify-only` for the resolve check), which also covers the r465 line: its build pushed
at 22:22 on 261209 and its own resolve check was still owed.

## 261209.009 (r466, contributor PR #465) -- the Windows WDDM `-sm tensor` all-reduce deadlock promoted into blocks `0000`/`0002`/`0007`

**The PR, and the review.**  `@zhq445078388`'s PR #465 stages a 124-line patch under
`wip/win32-wddm-ar-comm-flush-r465/` that fixes a Windows WDDM deadlock in the internal spin-wait all-reduce: a
2-device `-sm tensor` run deadlocked on prompts as short as 33 tokens, the 20 s hard cap surfaced as
`unspecified launch failure` / a WDDM TDR, every 4-token `draft-mtp` verify step hung on a dense model, and a raised
`GGML_CUDA_AR_COPY_THRESHOLD` hung mid-graph.  **Every claim that can be checked here is accurate**: the patch applies
at zero offset and zero fuzz on the r465 tree `3a907640`; `ggml/src/ggml-backend-meta.cpp` really is byte-identical
between r462 and r465 (tree-compared, `43b0d261` vs `3a907640`); the r462 -> r465 adaptation is a 1:1 substitution
(`ggml_cuda_ar_allreduce` fills `p->compute[i]` from exactly `cuda_ctx->stream()`); the Windows default chain is the
internal pipeline (`comm_init` takes `comm_init_internal` off `__linux__`), which is what makes `ar_pipeline !=
nullptr` the right key; a mixed-architecture set has `ar_pipeline == nullptr`, so the flush never reads a foreign
backend context; and the chunked-AR flush is inert at the default 1 MB threshold on 2 devices while it does fire on
3+ devices, which have no copy engine.  Two claims were imprecise and the record says so: "zero Linux/CUDA code
movement" is true of behaviour, not of text (`ggml-backend-meta.cpp` is shared, so a Linux build carries the field,
the lookup and two null checks), and "1 non-blocking query per GPU per graph" is two sites per graph.  No defect was
found in the mechanism, so the PR was not rejected.

**The shipped form, and the three nits it takes.**  The fix is an amendment to the blocks that materialise each
region: `0000` (`ggml_backend_comm_flush_t` in `ggml/include/ggml-backend.h` beside its three siblings, plus the Meta
backend's optional `comm_flush` field, registry lookup, and the two call sites -- the end of `graph_compute` and the
top of `synchronize`), `0007` (`ggml_backend_cuda_comm_flush`: one non-blocking `hipStreamQuery` per rank's compute
stream, registered under `_WIN32 && GGML_USE_HIP`, returning early on `ar_pipeline == nullptr`) and `0002` (the
chunked AR queues every rank at `last_chunk` under `_WIN32`, single-chunk ARs untouched).  On top of the submitted
series the review took three corrections: the comm proc is a typedef in the public header rather than a bare
`void (*)(void *)` cast, the new comments are one sentence per line (no fixed-column wrapping), and the Meta field
carries the line of context its neighbours have.  No env knob: the fix ships unconditional (maintainer's call,
2026-12-09).

**Measured here (gfx1201, 2x/3x R9700, Qwen3.8-27B Q4_K_M `prompts/prose-rdna-boosts.txt`, `-n 64 --temp 0 --seed
42`, `ROCBLAS_USE_HIPBLASLT=0`).**  r465 vs r466 is byte-identical on all three arms: 2-device `-sm tensor` 312 chars
`b7d3240392d5`, 3-device `-sm tensor` (the chunked path) 311 chars `296683964c94`, 2-device `-sm layer` 322 chars
`be1638008544`.  Prefill logits `-0.000000 / 99.995 %` on Qwen4-35B-A3B Q8_0 at `-dev 0,1,2 -sm layer -ch10 --ctx
8192` against the recorded base, kernel journal clean.  The Windows arms are the contributor's and only theirs (2x
R9700 gfx1201: a 2x2 `amdhip64_7.dll` cross-swap -- r114 passes on both runtimes, r462 fails on both, so neither the
ROCm line nor the driver -- a release bisection that puts the first 16k hang at r176 and the first short-prompt
failure at r412, then 0 internal-AR warnings and 4/4 greedy `sha256` parity against a pure copy-engine reference at
61.5K, 1 GiB-chunked 128K/256K/1M prefill, and the `draft-mtp` verify arm).  Their runtime was r462 plus the 1:1
adaptation; no Windows host is in this repo's validation set.  Which delivery change moved the behaviour is not
identified, and the fix makes the host/queue ordering explicit instead of restoring the old one.

**Checks on the re-cut.**  Tree `7532f6fa`, tip `aa43975e4`, base `8e821c729` unchanged.  `scripts/validate-set.sh`
**OK** (fresh-tarball strict apply of 19 default + 2 optional artifacts, tree matches, `check-credit` OK,
`check-windows-portability` OK, system-header closure OK, block closure **10 = the r465 baseline**, rung file sets
**0 unexplained / 0 lost / 0 shrunk / 0 moved vs v18-8e821c729-r465**).  `check-gen-docs` **OK**; the whole-set build
at the tree plus gate 47's optional `all` target **OK**; `check-shlib-symbols` **OK** (16 libraries);
`test-backend-ops -o CONCAT` **253/253**; `gate-prefill-logits` **PASS**; **gate 47 `gate-optional-build` PASS** on
the re-cut optional trees (`0100` tree `4963f7fd9`, `0101` tree `9e9f90c0c`, cumulative `5215b3728`).  Evidence
recorded with `gate-evidence.sh` against tree `7532f6fa`: `validate-set`, `check-gen-docs`,
`check-windows-portability`, `check-windows-paths`, `check-shlib-symbols`, `gate-prefill-logits`,
`gate-optional-build`, `coherence`, `test-backend-ops`.

**The record.**  `patches/README.md` gains the 261209.009 amendment and a note in blocks `0000`/`0002`/`0007`;
`INVARIANTS.md` r466 carries the five facts; `CONTRIBUTORS.md` credits the PR as `co-author`
(`Co-authored-by: yikuaier <445078388@qq.com>` on all three amended commits); the PR's own record moved whole to
`archive/work/win32-wddm-ar-comm-flush/` with its claims corrected, and `wip/CAMPAIGNS.md` carries the promotion.

## 261209.008 (r465) -- the release actions: the tag, the fork branch, the PR comment, and the image build started on the worker

**Tagged `v18-8e821c729-r465`** (delivery commit `3d7e5b77`, tag object `ce60d8a3`, both pushed) and pushed `main`.
The tag-triggered workflows are **green**: *Release patch set* published the assets (`patches.tar.gz`, 2 988 480 B, and
the rest) and *Validate delivery set* passed on `main` and on the tag.

**The personal fork carries the release.**  `scripts/fork-refresh.sh --build --gates --push --yes` re-cut `rdna-boosts`
from `patches/` at base `8e821c729`, asserted tree `3a907640` == `release.json.tree` and tip
**`73727b06cc6e49c563699cc9b49e391682d05e3a`** == `release.json.tip`, built it, ran `check-shlib-symbols.sh` (16
libraries, 8 stale sonames skipped), the coherence smoke arm and `gate-prefill-logits.sh` (PASS), then force-pushed to
the personal fork only.  `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same value.

**The PR reply is posted** (`@briansp2020`, PR #444, comment 7574692321): what was verified, the one claim that could
not be reproduced here (the Q4_K_M-class percentages, with the reason and the numbers we did measure instead), the two
changes on top of their series (the `GGML_USE_HIP` guard and gate 62), and the alias-copy note.

**The container images are building OFF-HOST, and the resolve check is OWED.**  The `radiance` watcher had fetched the
tag and was idle; it was started by hand (the 10-minute cron watcher then skips on the `flock`) and picked the tag up
at 20:53:58 (`new release v18-8e821c729-r465 (last built: v18-8e821c729-r464); building (attempt 1/3)`), running the
TAG's own `scripts/build-containers.sh --push --prune`.  At 22:00 it had completed the `full` target's compile and was
at 84 % of the next; the push and `scripts/build-containers.sh --verify-only` (6 tags `PRESENT`, every moving tag on
this release) are the remaining release step, and nothing has read a `PRESENT` yet.

**One follow-up is open from the ladder**: `TODO` #464, `gate-fusion-alias-copy.sh` arm A's fused-vs-chain KLD reading
0.002778 / 95.276 % identically on r464 and r465 (a stale r340 oracle at that shape, not a regression).

## 261209.007 (r465, contributor PR #444) -- five Qwen4-35B-A3B GDN decode / verify launch folds promoted into blocks `0007` / `0011` / `0012` / `0013`, and the delivery could not reproduce the Q4_K_M-sized win on its own models

**The review.**  PR #444 (`@briansp2020`) stages five patches under `wip/qwen4-gdn-r443/`, cut against r443, each
bit-identical with a `=0` switch: the GDN conv norm hold, the decode conv + merged `ssm_beta_alpha` gate / beta in one
launch, the output gated norm produced by the GDN launch's last CTA per head, the verify-width norm + gate kernel
taking the merged qkvz `z`'s token stride, and a `concat_non_cont` row split.  Every claim the PR makes is accurate
against this tree: the four patches still apply cleanly at r464, and only the concat hunk needed a re-port (the
non-contiguous dispatch grew the flat 1-D kernel).  The author's launch counts, censuses, exactness argument and
defaults all held up; nothing was found to correct in the mechanism, and the PR was not rejected.

**The port, and the block split.**  Tree `3a907640` on base `8e821c729`.  The hunks land where the chain materialises
each file, which is not where the *feature* label sits: the norm + gate -> Q8_1 kernel and the row-split concat are
block `0007`'s files (`unary.cu`, `unary.cuh`, the new `gdn-norm-gate.cuh`, `concat.cu`); the fusion extension
(`ggml-cuda-try-fuse.cu`, `common.cuh`, `mmvq.cu/.cuh`) is block `0011`, which already carries
`ggml_cuda_gdn_norm_gate_*`; the GDN conv / kernel / alloc-dep work (`gdn-conv.cu/.cuh`, the new `gdn-conv-body.inc`,
`gated_delta_net.cu`, `ggml-cuda.cu`) is block `0012`.  Two consequences to record: block `0013` moves the GDN conv
alloc-dep block from the compute loop into `ggml_backend_cuda_graph_optimize`, so the PR's `until` deps had to land
with the surviving copy there (the compute-loop copy is deleted by `0013`, as it was before); and block `0010` is
**not** touched, because after the r383 layer restructure the norm-gate matcher already lives in `0011`'s file, not
in `0010`.  The `__hip_atomic_store` / `__hip_atomic_load` pair the finisher needs is behind `#if
defined(GGML_USE_HIP)` with a plain-store fallback, so the shared TU still compiles under `nvcc` (`TODO` #460's
class).

**The measurements here (gfx1201, 2x R9700 `-sm tensor`).**  Qwen4-35B-A3B Q8_0, plus a Q8_0 re-quant of it whose
`ssm_beta_alpha` is BF16 (the one model that reaches item 2 on this box; the native Q8_0 carries the merged weight as
Q8_0 and keeps the `mmvq` arm, exactly as the PR says).  Text byte-identical stock vs patched at `-ub 1`, `-ub 4` and
`-ub 512` (one 195-char greedy sha per prompt) and again with each kill switch; the MTP server arm (`--spec-type
draft-mtp -n-max 3`, 128 tokens) returns one content sha across stock / patched / item-2-off / item-4-off.  Launch
counts (rocprofv3): item 3 removes exactly one `unary_gated_q8_1_norm_kernel` per GDN launch (2520 -> 0; session total
78910 -> 76392 with every other kernel count unchanged), item 4 removes three per layer per verify step at `-ub 4`
(33144 -> 31344), item 2 fires only on the BF16 weight (`gdn_epi: conv + gate_beta_merged one launch, C 4096 H 16 K
2048 grid 48`), item 5 is reached only in the draft graph (`concat_non_cont` 420 in a 16-token MTP run) and item 1's
fold stays taken with the hold on.  Throughput: plain decode 126.6 -> 128.3 t/s on the MTP-3 server arm (**+1.3 %**),
and +0.5..0.7 % on plain decode `-ub 1` -- inside that arm's run-to-run spread, so **not** a validated win at that
width.  The PR's own +2.6 % (gfx1100 Q4_K_M) and +3.1 % (2x R9700 Q4_K_M) are on the smaller Q4_K_M class, where a
fixed 30-launch saving is a larger fraction of a shorter token; this box has no Qwen4 Q4_K_M (halo has one) and the
gfx1100 box was offline, so those numbers are owed to a halo arm before the record can call the win reproduced.

**Checks run on the re-cut.**  `scripts/validate-set.sh` **OK** (fresh-tarball strict apply, tree `3a907640`, both
optional artifacts strict on the new tree; `0100` re-cut, its producing tree `b94e1682`, `0101`'s `512eda46`, the
cumulative `12c0fa24`); `check-gen-docs.sh` **OK** on the release tree; `check-windows-portability.sh` **OK** (1354
files); `check-windows-paths.sh` **OK**; `check-shlib-symbols.sh` **OK** (16 libraries); `test-backend-ops -o CONCAT`
**253/253**; `check-credit.sh` **OK**; `check-rung-file-sets.py --old v18-8e821c729-r464` **0 unexplained, 10 new,
0 lost**; `check-block-closure.py` **10 violations, equal to the r464 baseline** (the ratchet is unchanged); `test-logits-width-probe` **byte-identical stock vs patched** at widths 1..8 on a 2300-token prompt at `-ub 512` (`width_purity=PASS`, worst maxdiff 0 -- the arm that reaches the verify band where items 3 and 4 fire); and **gate 47 `gate-optional-build.sh` PASS** on the re-cut optional tree `12c0fa24` (both artifacts strict, the `all` target built, all 16 shipped shared libraries resolve every symbol).  Evidence recorded with `gate-evidence.sh` against tree `3a907640`: `gate-gdn-folds`, `test-logits-width-probe`, `gate-optional-build`, `validate-set`, `check-gen-docs`.

**The new mechanism gate, and what is still owed.**  No existing script exercised the conv + merged gate / beta
launch (item 2) or the GDN-launch-produced norm (item 3), so the promotion adds **`scripts/gate-gdn-folds.sh` (gate
62)**: with the censuses on, the DEFAULT arm must log `gdn_epi: conv + gate_beta_merged one launch` / `gdn_ng:` and
each kill switch must leave its fold off (the two arms are each other's non-vacuity), then the ON text must be
byte-identical to the OFF text at `-ub 2/4/512`; the `convgd` arm SKIPs without a merged-BF16 model rather than
passing vacuously.  **Gate 62 PASS** on this tree (both arms fire, `-ub 2` 99.1 t/s / `-ub 512` 91.0 t/s on the
`convgd` arm, one sha per arm pair, GPU journal clean).

**One ladder row is RED, identically on both trees.**  `gate-fusion-alias-copy.sh` arm A's fused-vs-chain KLD reads
**0.002778 / 95.276 %** (limit 0.001 / 99.9 %) on the r465 build **and on the r464 build** (`~/llama.cpp/build-rocm`,
the same numbers to the digit, the fused text anchor `3fab4da87774` passing on both), so the divergence is a property
of the two graphs, not of this change: the r340 oracle (0.000002) describes a chain that every default-on fold since
r437 has moved, and the value sits close to the gate's own same-kernel control (0.003746 / 93.701 %).  Recorded as
`TODO` #464 (re-derive the oracle at that shape); it does not gate r465 because it cannot distinguish the trees.

The rest of the decode/fusion ladder has NOT been run on this tree: the adaptive-MTP baseline
(`benchmarks/mtp-adaptive-methodology.md`), `gate-gdn-epi.sh`, `gate-gdn-norm-gate.sh`, `gate-lora-fusion.sh`,
`gate-fusion-alias-copy.sh`, `gate-prefill-logits.sh`, and the r464 carry-over `gate-mixed-kv.sh` (whose build now
exists at `~/llama-scratch/build-rocm-optional`, tree `12c0fa24`), plus the halo gfx1151 identity arm and the
Q4_K_M class win (`MODEL_BF16`/`MODEL_Q8` with `GPU`, `DEVS`, `SM`, or `ssh halo` + a build at the release tree).

**The ladder on this tree (2026-12-09, gfx1201 2x/3x R9700 unless named).**  PASS, each recorded with
`scripts/gate-evidence.sh` against tree `3a907640`: `gate-prefill-logits` (Qwen4 Q8_0, `-dev 0,1,2 -sm layer -ch10
--ctx 8192`, `--ab LLAMA_QSA_PREFILL_POOL=0`: mean KLD **-0.000000**, same-top-p **99.995 %**, and the re-recorded
base's sha256 **equals the r464 record's**, so the prefill logits are byte-identical to the previous release;
`gate-gdn-norm-gate` (dense + MoE, census non-vacuous both ways, text identical on/off at `-ub 2/4/8/512`) plus its
owed KLD points (**0.000000 / 100.000 %** at `-ub 1` and `-ub 4`); `gate-gdn-epi` (F32 and merged Q8_0 arms, decode
and verify, identical text at every ubatch); `gate-lora-fusion`; `gate-gdn-folds` (gate 62 -- the new mechanism arm,
both folds fire and both switches restore the stock text, `-ub 2` 99.1 t/s / `-ub 512` 91.0 t/s on the `convgd`
arm); `gate-mixed-kv` **12/12** on the re-cut optional tree (`12c0fa24` build: FLASH_ATTN_EXT 7750/7734/7734, three
width-purity pairs, three text arms, both refusals, journal clean) and `gate-optional-build` (gate 47) before it;
**the adaptive-MTP four-axis gate** (Qwen4 Q8_0, 2x `-sm tensor`, `-n 3000`, seed 42, `n-max 7`): `none` ==
`draft-mtp` on **all four axes** (one sha per axis), pos-1 acceptance **0.584 / 0.804 / 0.942 / 1.000**, MTP
**88.4 / 150.8 / 212.3 / 280.5** t/s against plain **94.0 / 91.1 / 95.6 / 97.4** (the reasoning axis at -6 % is the
documented "within ~10 %" band; the other three gain 66-188 %).

**The gfx1151 arm (halo, Qwen4-35B-A3B UD-Q4_K_M).**  The release tree was fetched as a bundle, built there (gfx1151,
`GGML_HIP_NO_VMM`), and gate 62's `ng` arm PASSes: the GDN-launch norm fires on the Q4_K_M class, the text is
identical on/off at `-ub 2/4/512`, and the journal is clean.  The `convgd` arm SKIPs there because this UD-Q4_K_M
carries `ssm_beta_alpha` as **Q8_0** (checked from the GGUF header), so item 2 still has no second-arch arm; the
PR's own Q4_K_M file is the one with a BF16 merged weight.  Plain decode `-ub 1` `-n 128`, two runs each: default
**54.2 / 54.2** t/s against all five folds off **54.1 / 54.1**, one text sha -- i.e. the folds are **neutral** on
this model/arch at that width (the saves are ~30 launches against an 18.5 ms token), which is consistent with
item 2 never firing there and with the Q4_K_M-class win depending on the BF16 weight.

**Next action, in order, with this tree.**  `BUILD_DIR` is the release tree's build (`~/pr444-check/build-check`,
tree `3a907640`):

```sh
B=~/pr444-check/build-check
for g in gate-gdn-epi gate-gdn-norm-gate gate-lora-fusion gate-fusion-alias-copy gate-prefill-logits; do
    BUILD_DIR=$B scripts/$g.sh            # each records its own PASS/FAIL; then:
    scripts/gate-evidence.sh record --tree 3a907640d81fb36c7f4649fc9abf1782e5371f22 --gate $g --verdict PASS --note "..."
done
BUILD_DIR=/home/stew675/llama-scratch/build-rocm-optional scripts/gate-mixed-kv.sh
# then, only when every row is PASS: scripts/fork-refresh.sh --build --gates --push --yes
#   (tip must read 73727b06cc6e49c563699cc9b49e391682d05e3a), then tag + publish, then the worker image
#   watcher (radiance) and scripts/build-containers.sh --verify-only.
```  No tag, fork
refresh, or image push was made; `release.json` records the re-cut (`v18-8e821c729-r465`, tip `73727b06c`, tree
`3a907640`).

## 261209.006 (r464) -- the release actions: the tag, the fork branch, the speculator purity gate, and the image push started on the worker

**Tagged `v18-8e821c729-r464`** (delivery commit `9151905e`, pushed with the tag) and refreshed the personal fork:
`rdna-boosts` carries **`2c8c3c3db`**, re-cut by `scripts/fork-refresh.sh --push --yes` at base `8e821c729`, tree
`505cf7c2` == `release.json.tree`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the
same value.

**`scripts/gate-spec-purity.sh` PASS** on the release tree: manifests A (q8_0, prose) and B (bf16, reasoning) plus all
eight four-axis arms read one text per manifest (`9fde951db8b9` reasoning, `112b3f5bf155` prose, `af721a42bdc0` code,
`a87c4318b649` recall on q8_0; the same code/recall on bf16 with `c223879d5fb9`/`eb89102cb7d8`), with the probe's
`flat` and `boundary` arms at `width_purity PASS (worst maxdiff 0)` -- the arm that keeps a drafter from choosing the
prefill split.  Evidence recorded with `scripts/gate-evidence.sh` for this tree: `gate-spec-purity`,
`test-mtp-draft-vocab`, `validate-set`, `gate-optional-build` (all PASS).

**The container images are building OFF-HOST.**  The worker watcher was not running on `radiance`, so it was started
there by hand; it picked the tag up at 17:24:56 (`new release v18-8e821c729-r464 (last built: v18-8e821c729-r463);
building (attempt 1/3)`) and runs the TAG's own `scripts/build-containers.sh --push --prune`.  **It pushed at 17:30:50 and the resolve check
PASSED**: `scripts/build-containers.sh --verify-only` reads all **6** tags `PRESENT` and every moving tag
(`latest`, `rocm-10.2`, `full-rocm-10.2`, `rocm-10.2-8e821c729`, `full-rocm-10.2-8e821c729`,
`rocm-10.2-v18-8e821c729-r464`, `full-rocm-10.2-v18-8e821c729-r464` share `sha256:1ef98e4f3b3a`) carrying this release,
so r464 published where the r354-r358 class of failure (issue #364) would have read a stale tag.

**Still owed on this tree: `scripts/gate-mixed-kv.sh` on the gate-47 build.**  Optional `0101` was re-cut (its
`src/llama-context.cpp` hunk shares a file with this release's amendment), and the table's row for a re-cut optional
artifact names the artifact's own gate; gate 47 proves that tree BUILDS, not that `0101` still behaves.  The build it
runs on exists (`/home/stew675/llama-scratch/build-rocm-optional`, tree `f5f7e6c3`), so the follow-up is one command.
Everything else the r464 tree owes is recorded PASS in the evidence ledger.

## 261209.005 (r464, contributor PR #442) -- the MTP draft-vocab subset falls back to the full head per request, on the SUBSET'S OWN MEMBERSHIP, and the option stops carrying a non-Latin cost

**The review first, then the integration.**  PR #442 (`@briansp2020`) proposes a per-request full-head fallback for
`--spec-draft-mtp-vocab`, and its mechanism and numbers reproduce here: on Qwen4-35B-A3B Q8_0, 2x R9700 `-sm tensor`,
MTP-2, `N = 98304`, the subset alone costs **zh -15 %** (97/316 vs 122/266 accepted) and **ru -28 %** (74/361 vs
127/255) and **mixed -19 %** (133/241 vs 156/197), with the text identical in every arm; their `-28 %` R9700 figure and
their "no English/code request switches" both hold.  Three defects stopped it shipping as-is, and all three are in this
entry's blocks:

1. **`n_keep` is not membership.**  The fallback counted `id >= n_keep` as "outside the subset", which is the subset only
   on the non-`d2t` arm (the builder adds exactly `[0, n_keep)` + control/user-defined there).  A `d2t`-trimmed head's
   `N` is a DRAFT ROW COUNT whose rows scatter to the file's MAPPED ids, so the cutoff and the subset are different
   objects: on the r447 fixture (`--rows 65536 --offset 1000`) the subset is ids 1000..33767 at `N = 32768`, and the
   fallback fired on an English prompt with "8 of the last 64 outside ids < 32768".  The builder now publishes the
   membership bitmap of the ids it really carries, `llama_mtp_draft_vocab_contains()` answers a token, and the head
   switch is `llama_set_mtp_draft_full()` (non-zero when a subset exists).  `tests/test-mtp-draft-vocab` grades the
   bitmap against the documented mask (0 mismatches), the full-head arm against the reference decode (**max |diff| 0**)
   and the restored subset exactly.
2. **The decision belongs at `begin()`, and the ratio at any window length.**  A fixed `>= 8 outside` count on a 21-token
   prompt flipped the zh request on its SECOND draft, losing a draft round: 121/268 against the full head's 122/266.
   The trigger is the same **1/8** ratio at any window length, evaluated on the request's own prompt, so the first draft
   is already on the right head (the census now reads `6 of 12` / `8 of 16` / `8 of 19` tokens).
3. **The flip must latch.**  A flip rebuilds the draft graph (reuse compares the subset pointer), so a state machine that
   returns to the subset pays the rebuild again and runs the request on the weaker head for part of it: on the
   Qwen3.5-4B tokenizer, whose Chinese ids sit low, the window went full -> subset -> full and the arm ended at 161/187
   against the full head's 163/183 (ru 154/200 vs 156/196).  Latched, both read the full head's counts exactly.

The patch also no longer applied to the r463 tree (`common/arg.cpp` conflicts -- the r447 relaunch rewrote that help
text), so it was re-ported; nothing else conflicted.

**Measured after the corrections.**  Qwen4-35B-A3B Q8_0, 2x R9700 `-sm tensor`, MTP-2, 256 greedy tokens, 2 rounds,
three arms (`--spec-type draft-mtp` full head / `--spec-draft-mtp-vocab 98304` with `LLAMA_MTP_VOCAB_FALLBACK=0` /
the same subset with the fallback on): zh **97/316 -> 122/266**, ru **74/361 -> 127/255**, mix **133/241 -> 156/197**,
i.e. **exactly the full head's acceptance on every non-Latin prompt**, while en-sky 141/228, en-hash 138/234 and
code-python 169/171 are the same in all three arms; **18/18 text arms read one sha per prompt** (`33980b4dd9bd`,
`305615d1e85a`, `e9848ffa9119`, `e88877bc00aa`, `5f5433d0beb0`, `dccb608da1bb`).  Qwen3.5-4B Q8_0 on one device, where
the subset really pays: zh 159/191 -> **163/183** and ru 142/224 -> **156/196** (both == the full head), mixed
134/241 -> 153/203, English acceptance unchanged, one flip per non-Latin request, text identical in all 18 cells.  The
`d2t` fixture: arm B 78/352 -> **88/332 == arm A** (the file's own trim), so the subset is abandoned exactly when the
text really leaves it.  A `-np 2` run with two concurrent requests (one English, one Chinese) shows the per-seq state
and no assert.  No GPU faults (`check-gpu-faults.sh`, kernel journal included).

**Cut.**  `make-patches.sh` at base `8e821c729`: default tip **`2c8c3c3db`**, tree **`505cf7c2`**; the two optional
artifacts re-cut on the new default tree (0100 tree `b127a88f`, 0101 `ce638816`, cumulative `f5f7e6c3`).
`validate-set.sh` **PASS** (0 unexplained in the rung check -- the three amended blocks only GREW; credit 0 debt;
closure at 10 of the ratchet's 32, none of them new), `check-gen-docs.sh` green, `check-shlib-symbols.sh` OK (two new
public symbols), gate 47 **PASS** on the re-cut optional tree, `test-mtp-draft-vocab` **PASS**, the whole set's `all`
build at the tip.  Release **`v18-8e821c729-r464`**.

**Credit and the follow-up.**  @briansp2020 is registered for PR #442 (blocks `0012`/`0013`/`0017`, form `register`),
and the PR gets a changes-requested review naming the three corrections, because a submitter cannot fix a defect they
cannot see.  The maintainer's own idea -- a load-time ORACLE that analyses the model and picks the vocab size instead
of the user guessing `N` -- is a campaign, not a late addition to a release: [`wip/mtp-vocab-oracle/`](wip/mtp-vocab-oracle/README.md)
(`TODO` #461).

## 261209.004 (r463-wip, issue #453) -- a campaign for the mixed-split boundary, and three measurements that locate its cost

**Opened [`wip/mixed-split-boundary/`](wip/mixed-split-boundary/README.md)**, on the maintainer's instruction that the
outstanding work on a split spanning per-arch backend libraries be ONE campaign rather than a set of `TODO` rows:
the collective's per-call ordering across the boundary, the placement defect a cross-library **layer** split shows,
the module's unverified gfx1100 kernels, the module arm's missing non-vacuity census, a size-routing hedge, four
documentation defects the tester reported, and the absence of any gate that grades a real two-architecture split on
this fleet.  **Nothing in `patches/`, `release.json` untouched, no gate owed (WIP prose only).**

**The reporter's three logs arrived and they settle the transport question.**  On his gfx1100 + gfx1201 box
`transport=multi-ar (libggml-multi-ar.so, ABI 1)` and `transport=mixedce` both appear, four domains each, **zero
declines** and no mixedce censuses on the module arm, so the module serves every collective and never falls back.
His numbers (27B Q5_K_M, 2 devices): module **1403.98 pp / 22.34 tg**, fallback **1419.81 / 23.90**, base's generic
path **349.57 / 32.59**, and his earlier one-library build **1443.68 / 47.67**.  That is the first balanced mixed
pair this project has ever had, and it says the transport is right at prefill (4x the generic path) and half of the
fat library at decode.

**Three measurements locate the decode cost, and none of them is about bytes.**  His censuses give **163,968
collectives for a 256-token generation, each 5,120 elements** (10,240 B staged per rank), so ~640 collectives per
token and ~6.5 MB exchanged, about 0.5 ms of a 30 ms step at PCIe 4.0 x16, i.e. ~2 %.  The per-call deficit is
therefore the whole number: **22 us** per collective for the module and **17 us** for the fallback, against a 0.4 us
transfer.  The mechanism is the foreign-rank ordering bracket in
`ggml_backend_cuda_comm_allreduce_multi_ar` (a record and a wait in, a record and a wait out): a rank this library
owns is launched on its own compute stream and costs nothing to order, which is why the module is at parity on a
homogeneous pair (89.64 against 89.96 tg64) and only a mixed one pays.  Prefill collectives are 10,485,760 elements,
which is why the same design wins there.

**A second defect reproduced on this fleet, not his.**  His `-sm layer` arm carries 170,373 cross-library copies per
tg256 run, ~665 per token, each taking base's blocked path (synchronise both backends, then a host bounce).  Here,
same tree, same model, same flags, only the library count changed: `-sm layer` plans **3 splits** on one library and
**77** across two, with the compute buffers going 176 + 105 -> 1557 + 347 MiB and the 1 GB token embedding moving
from `CPU_Mapped` to a pinned `ROCm_Host` buffer.  A `-sm tensor` split is identical in both shapes (2 splits, same
buffers).  So the layer path has a placement defect of its own and the tensor path's boundary cost is the collective.

**A correction to the previous session's reading of his build.**  His logs' first line is `warning: asserts enabled,
performance may be affected` (`llama-bench` on `#if !defined(NDEBUG)`), and the block's *next* warning, which fires
only when `__OPTIMIZE__` is undefined, is absent.  So his build is optimised with asserts on, not unoptimised: it
costs the debug logging in hot paths (his 344,470 `slow copy` lines, compiled out under NDEBUG) and it does not
explain the ~2x.  The Release re-run is still owed before any of his numbers is quoted as a record.

**The hardware, which is what makes the campaign gradeable: the maintainer moves the RX 7900 XTX from `fingon` into
`radix`**, which holds one R9700, giving this fleet the reporter's architecture pair.  The campaign's S0 is
therefore a prerequisite check, not a measurement: the `radix` ROCm install must carry gfx1100 kernels (this fleet's
trees are named for their arch set, and a listed device whose arch the install cannot serve is the r462/`--fit`
class, `WORKLOG.md` 261209.003), then shape B for both arches plus the module, then a mixed `-sm tensor` arm that
prints its transport.  A balanced **three**-device mixed set stays the reporter's alone.

## 261209.003 (r463, `TODO` #457 RETIRED) -- the `--fit` hang is a host misconfiguration, not a delivery defect: a device listed whose architecture the ROCm install has no kernel for

**What the item was.**  `TODO` #457 recorded that `--fit` (default on) hangs on a mixed-architecture box whose `-dev`
list puts an architecture the ROCm install has no kernel for first: `common_fit_params` builds its trial context, the
device it tries fails with `[FATAL ERROR]: HIP failure: 'invalid device function'`, and the process spins in a kernel
instead of reaching model load.  Reproduced on 2026-12-08 on this box with `-dev ROCm3,ROCm0` (the `gfx1036` iGPU
first) on the 4B Q8_0, while `-dev ROCm0,ROCm3` and `-fit off` were both clean.

**Why it is retired rather than fixed.**  The maintainer's ruling (2026-12-09): this is a misconfiguration of the box,
not a property of the delivery.  The trial has to run on the devices the user named, and the delivery cannot invent a
kernel for an architecture the installed ROCm does not ship.  Naming only the devices the install covers fixes it, and
so does `-fit off`.  The operational fact stays where a user reads it: `BUILDING.md`, *Verify the build*, now says not
to list an uncovered device and gives both ways out.

**The negative reproduction, measured on `fingon` at r463** (the release tree rebuilt there, tip `1de847b36`, tree
`a5518b84`): that box's ROCm 10.2 install covers BOTH of its devices (`gfx1100` 7900 XTX and `gfx1036` Raphael iGPU).
`--fit` is on by default there, the trial is confirmed engaged at `-lv 4` (`common_fit_a: fitting params to device
memory ...`, then per-device projections for `ROCm1 gfx1036` and `ROCm0 gfx1100`), and every order is clean: iGPU first
with `--fit` on (rc 0), iGPU first with `-fit off` (rc 0), dGPU first with `--fit` on (rc 0).  A box whose install
covers its devices therefore cannot reproduce it, which is what "misconfiguration" means here.

**What this does not change.**  `--fit` still builds a trial context, and a device the install cannot serve still fails
that trial loudly.  A user who sees `invalid device function` there should read the `-dev` list first, not the
delivery.  No patch artefact changed; `scripts/validate-set.sh` is not owed.

## 261209.002 (r463, issue #453; `TODO` #456 RETIRED) -- a mixed-architecture `-sm tensor` split is served by a cross-architecture collective module, r454's mixed RCCL branch is deleted, and the module is portable to Windows

**What shipped.**  Block `0016` gains a cross-architecture collective module: `ggml/src/ggml-hip/multi-ar.cu` (the
module's own host helpers, its device-explicit staging allocator and the versioned C ABI), a new
`ggml/src/ggml-cuda/allreduce-module.h` (what the comm layer compiles against, so the backend library has no link
dependency on the module), a new `ggml/src/ggml-cuda/multi-ar-dynlib.{h,cu}` (the platform loader shim), a
`ggml-multi-ar` target in `ggml/src/ggml-hip/CMakeLists.txt` (built by `GGML_BACKEND_DL=ON`), a change to
`allreduce-hip.cu` (ONE core with two callers: the module's raw entry and the delivery's) and the comm layer's open,
version check, latch, census, diagnostic arm and rank table in `ggml-cuda.cu`.  The module holds the collective's
kernels for every architecture and nothing else: **168 KiB for one arch, 700 KiB (479.5 KiB of device code) for
eleven**, against 433-570 MB for one per-arch library, so it links where a fat library cannot (`INVARIANTS.md` r401).
It is not a backend -- its name is outside the loader's `libggml-<backend>-*` pattern -- and the comm layer opens it
privately, from beside the hosting backend library, only when a split spans per-arch libraries.

**What it deleted.**  r454's mixed RCCL branch, in the same change, with no tombstone and no default-off
intermediate: its mixed init, its one-element bootstrap probe, the "an integrated device is not a collective rank"
refusal, the FP32 RCCL wire and `GGML_CUDA_AR_MIXED_ALL_SIZES` (decision row in
`patches/FILE-SET-RETIREMENTS.tsv`).  No mixed path reaches RCCL any more; RCCL keeps its remaining role, the
host-resident-MoE ring on a homogeneous set.

**Why the module and not a faster fallback.**  `mixedce` (the per-rank exchange through the public backend API) is
correct and is **-23 % at decode** (69.4 against 89.5 tg64) because it is three dependent steps per collective where
the fused pipeline is one launch per rank; replacing the steps one at a time keeps the deficit.  So the module serves
the whole collective in one call, from the delivery's own pipeline.

**Numbers of record** (9B Q8_0, `llama-bench`, box idle): 2 x R9700 module-forced **89.64** tg64 against the
delivery chain's **89.96** (**-0.4 %**, inside the 5 % band), prefill **+0.3 %**, same text; the mixed R9700+iGPU pair
**7.99** against `mixedce`'s **7.80**, and the mixed 3-device set **11.14** against **10.16**.  Those two shapes are
iGPU-bound, so they grade correctness and the fallback, not the size of the win.

**Windows (the maintainer's instruction: the code must COMPILE and be ACCESSIBLE on Windows).**  The module is a HIP
artefact on both platforms, so the loader difference moved into one small unit: `<dlfcn.h>` on POSIX, the kernel32
calls on Windows, and `ggml-cuda.cu` names neither (which also keeps `<windows.h>` and its macros out of the largest
TU in the tree).  The five ABI entry points are exported per platform (ELF visibility / `__declspec(dllexport)`, and
the private helpers are hidden on ELF and simply not exported on Windows), the file is `ggml-multi-ar.dll` there, and
the module target states its link contract per platform (`--no-undefined` + `stdc++` versus the Windows linker's own
unresolved-external error and the CRT).  This is what `scripts/check-windows-portability.sh` caught: the first cut
had six unguarded POSIX calls and it failed `validate-set.sh`.  **A Windows build is NOT verified on this box** -- no
MSVC and no HIP SDK in this fleet -- and that is recorded in `INVARIANTS.md` r463 and owned by `TODO` #460.

**The two record-honesty items the campaign had deferred are fixed** (the tree moved for the portability work
anyway): the rank table now records OWNERSHIP (the backend's identity) and STREAM (the comm's decision) separately,
so `GGML_CUDA_AR_COMM_STREAM=1` reports **0** ranks "staged by another library" on a set this library owns (measured:
`2 of 2` -> `0 of 2`), and the ordering bracket is charged only to an arm that does not order itself -- the module
and the per-rank exchange both do, and two host synchronises per rank cost 25 % of decode (the r454 measurement).

**The cut.**  The campaign's diff was folded into `0016` with zero fuzz; `0017` and `0300` replayed with no conflict;
the chain's tip tree asserted **`a5518b84`** (the campaign's graded tree `4cc3de75` plus this session's two changes).
19 default patches regenerated from a canonical `apply-all.sh` chain, so their `From` lines now name the
APPLY-ALL ids rather than the working chain's (every artefact's sha256 moved; the bodies of `0000`-`0015` are
byte-identical).  `release.json` is `v18-8e821c729-r463`, tip **`1de847b36`**, tree **`a5518b84`**, both optional
trees re-derived.  `scripts/validate-set.sh` green; `check-rung-file-sets` needs and has its one decision row;
`check-block-closure` 10 rows (ratchet 32); `check-credit`, `check-windows-paths`, `check-system-headers`,
`check-tree-hygiene` and `check-block-syntax` green.

**Gates on tree `a5518b84`** (all recorded with `scripts/gate-evidence.sh`): `check-shlib-symbols` 33 libs with
RCCL=ON and 30 with `-DGGML_HIP_RCCL=OFF`; coherence **4/4 arms** reading `7972f0185e01`; `gate-prefill-logits`
**five points** -- canonical `0.000000 / 100.0 %`, `0,1` ch10 `0.000474 / 98.471 %`, `0,1` module-forced
`0.000474 / 98.471 %`, `0,1,2` module-forced `0.000436 / 98.078 %`, mixed pair module against butterfly
`0.000531 / 98.529 %`; `gate-host-pool` **61/61** with the GPU-fault journal clean and both `-sm tensor` arms at
`e8e834bc572a`; `gate-arch-variants` **arms 1-10** (arm 8 served by `transport=multi-ar`, arm 9 `mixedce`, arm 10 the
full ladder) plus its **negative control** on the pre-change build, which exits 1 with arms 8 and 9 failing; and the
container build, in which the module step runs (`libggml-multi-ar.so 168K (1 arches)`) and the shipped image shows
`/app/lib/libggml-multi-ar.so`, the loader referencing it **0** times over a real `--list-devices`, **5** exported
ABI calls, **0** exported helpers and **0** RCCL dependencies.

**A tool defect found and fixed in the same session**: `scripts/gate-evidence.sh check --tree <short prefix>` built
the row path from the literal argument, so a prefix that the ledger holds under its full 40-character name answered
OWED for all six gates -- i.e. a session following the runbook would re-buy the whole ladder, the exact cost the
tool exists to remove.  `check` and `show` now resolve a unique prefix and refuse an ambiguous one.

**The release actions (same session, after the sign-off).**  Tag `v18-8e821c729-r463` (annotated, pushed) and
`scripts/fork-refresh.sh --build --gates --push` on a canonical checkout: re-cut tree `a5518b84` == release.json, tip
`1de847b36` == `.tip`, build green, `check-shlib-symbols` green, the coherence arm green and the prefill-logit point
**0.000000 / 100.000 %**; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads
`1de847b363da8a108cb872c7caed7317b4c226c0`.  The images are published and PROVEN, not assumed:
`scripts/build-containers.sh --verify-only` reads **6/6 PRESENT, 0 stale** on one digest (`sha256:32fb4f4e9f56`), and
`skopeo inspect` on `latest`, `full-rocm-10.2-8e821c729`, `full-rocm-10.2-v18-8e821c729-r463` and
`rocm-10.2-v18-8e821c729-r463` reads `release=v18-8e821c729-r463`, `revision=1de847b36`.  GitHub issue #463 ("images
not published") was opened by the worker, then closed with that evidence.

**Three environment failures the image publish cost, all of them the box and none of them the tree** (recorded for
the next release; the fixes below are tooling, and the maintainer owns whether they land):
1. the rootless **pasta** path stalls the apt/pip steps -- the build needs `podman build --network=host` and
   `scripts/build-containers.sh` does not pass it (`podman build` reached the pip step only after it was added by
   hand on the worker);
2. a `security.ubuntu.com` CDN edge served **404** for `libcups2t64_2.4.7-1.2ubuntu7.16_amd64.deb` while other edges
   served 200 (measured from the worker: 200 from 91.189.91.81/.83, 404 from 91.189.92.23), so the unpinned
   `apt-get install` failed on whichever edge it drew -- a retry, not a defect; `-o Acquire::Retries=N` on the
   Dockerfile's apt steps would make it a retry inside the build;
3. the upload then crawled because the worker's uplink was losing ~15 % of segments (cubic collapsed to `cwnd 4`,
   `ssthresh 2`, delivery ~220 Kbps) and **two `podman push` sessions were competing** (one push alone measured
   32 MiB/s).  Recovered by running ONE push uninterrupted under `bbr` temporarily; the congestion control was set
   back to `cubic` afterwards, and the six tags then pushed in seconds each because the blobs were in the registry.
   The window's lesson: a killed push discards the partial upload of the blob it is on, so short timeouts plus retries
   never converge on a 30 GB image.

**The campaign is closed and archived.**  `wip/mixed-ce-allreduce/` moved WHOLE to
`archive/work/mixed-ce-allreduce/` (with a promotion banner and its internal paths rewritten), the `wip/CAMPAIGNS.md`
row became a PROMOTED banner, and `TODO` #456 is retired -- its closing conditions are met except two that this fleet
cannot reach (no balanced 3-device box, and the ten non-gfx1201 arches are a LINK result), which is why issue #453 is
**not** reportable as fixed and is asked of the reporter there.  `TODO` #455's premise was corrected in place: the
iGPU-rank refusal it relied on retired with the RCCL branch.  Docs: `DIAGNOSTIC.md` §46 (rewritten: three transports,
the ladder, the four operator rows), the new `BUILDING.md` (two build shapes, and the module only where
`GGML_BACKEND_DL=ON`), `patches/README.md` block `0016`, `CONTAINERS.md` (the module in the image), `MANIFESTS.md`
(arms 8-10 and the ladder), `INVARIANTS.md` (r454 corrected in place, new r463).

## 261209.001 (r462, issue #459 + PR #458) -- a HIP build without RCCL compiles again, and the fused indexer's rotation stops being contracted so the derived pool is finally bit-identical to the per-op chain (`TODO` #458 and #459 closed)

**What arrived, and that it was one report with three reporters.**  Issue #459 (`@noctrex`, Windows 11 / ROCm 10.2
clang HIP / `gfx1100`): every HIP build with `-DGGML_HIP_RCCL=OFF` stops in `ggml/src/ggml-cuda/ggml-cuda.cu` with 14
errors from `v18-8e821c729-r454` on, and it is not Windows-specific -- `GGML_HIP_RCCL` is the CMake option's DEFAULT
OFF, and `-DGGML_CUDA_NCCL=OFF` reaches the same code.  `@sbmthakur` reproduced it on Linux the same day and posted a
compile-checked variant of the fix plus the mixed-arch arm showing the probe is never even reached on an iGPU pair;
`@zhq445078388` posted the same fix as part 3 of PR #458.  The delivery's own ladder cannot see this class: every
supported configuration pins `-DGGML_HIP_RCCL=1` (`~/bin/build-llama-rocm` does), so the option's default was never
compiled here.

**The defect, measured here first.**  `ggml_cuda_comm_rank_set_device()` -- the helper r454's mixed-rank work added to
make a rank's GPU current -- was DEFINED inside `#ifdef GGML_USE_NCCL` while unguarded code calls it
(`ggml_backend_cuda_comm_bracket_out`, and `ggml_backend_cuda_comm_nccl_probe`, which was itself unguarded and used
`nccl*`, `ncclGroupStart` and `ret->comms`).  Reproduced on this box, `BUILD_DIR=build-rocm-norccl
EXTRA_CMAKE_FLAGS=-DGGML_HIP_RCCL=OFF`: exactly 14 errors in that one TU, at the reported lines (`6296`, `6304`,
`6308-6310`, `6314`, `6323`, `7820`).  This is issue #5's class (a definition behind a guard its caller is not
behind) and issue #353's at link time.

**What changed, per block.**  `0016` moves the helper ABOVE the `#ifdef` (it calls only `cudaSetDevice`) and wraps the
probe's body with an `#else` returning false, so both call sites stay as they are -- `@sbmthakur`'s variant, which is
also what makes the call sites need no guard at all.  `0010` takes `rope.cu`'s `#pragma clang fp contract(off)` into
the IMROPE rotation of `indexer_score_kernel` and `indexer_fill_kernel` and into `indexer_score_rope_yarn()`, and adds
the YaRN term `rope.cu` applies (`mscale *= 1.0f + 0.1f*logf(1.0f/freq_scale)`); `indexer-score.cu` re-derives
`rope.cu`'s rotation, and without the pragma clang contracts `x0*cos - x1*sin` into FMA -- a **1 ULP** drift on ~15 %
of rotated channels against `ggml_rope_multi`, which over the QSA layers' hard `top_k` flips borderline blocks.
`0010` also gains the op's CPU reference and its `test-backend-ops` cases, and `0004` + `0007` give `FLASH_ATTN_QSA`
natural contiguous K/V views so the fused `qsa3` pack kernels have an oracle (PR #458's parts 1 and 2, `TODO` #458 and
#459).  `0012` is a comment-only fix: `LLAMA_QSA_PREFILL_POOL`'s header still said "default ON" and then "DEFAULT OFF"
and gave the (now stale) KLD as the reason.

**The measurements (all on the shipped tree `43b0d26`).**  `test-backend-ops -o INDEXER_FILL` **22/22** on ROCm0 --
every `vs_chain=1` case, a whole-graph `sub(fill, get_rows -> mean -> rms_norm -> mul -> rope_multi)` at a 5e-8
sub-1-ULP limit, passes, so the fill kernel now reproduces the chain -- and **22/22** on the CPU reference;
`-o FLASH_ATTN_QSA` **33/33** (the new packed `Q8_0` GQA-12 and GQA-8 cases included) and **25/25** under
`GGML_CUDA_QSA3=0`, which is the non-vacuity check that the eight packed cases really ran; `-o INDEXER_TOPK` 14/14.
The `TODO` #459 claim itself: `LLAMA_QSA_PREFILL_POOL=1` against `=0` at ctx 4096 / chunks 2 / `-device 0,1,2
-sm tensor -ncmoe 48` on Qwen4-35B-A3B Q8_0 now reads **mean KLD -0.000000 / same-top-p 100.000 % at f16 AND
0.000000 / 100.000 % at q8_0** (`gate-prefill-logits.sh --ab "LLAMA_QSA_PREFILL_POOL=0" --candidate-env
"LLAMA_QSA_PREFILL_POOL=1"`), where the r457 review measured +0.0040 / +0.0055 / +0.0061 and two of the three FAILED
the 0.005 limit.  The default path is unmoved against the **r461 tree**: same point, recorded base, **0.000000 /
100.000 %**, and same-seed greedy text is byte-identical on both arms (`Qwen3.5-4B Q8_0` 3 devices tensor
`196 chars sha=83eec5e9b4f0`; `Qwen4-35B-A3B Q8_0` 3 devices tensor `-ncmoe 48` `187 chars sha=2601205760a3`).  Both
builds are green: the `all` target with RCCL ON, and the same `all` target with `GGML_HIP_RCCL:BOOL=OFF` -- **0
errors** where r454-r461 stopped with 14.

**One more defect found on the way, and fixed: two conflict markers were shipped in the block chain.**
`ggml/src/ggml-cpu/ggml-cpu.cpp` carried the line `||||||| constructed fake ancestor` from block `0001` to block
`0011`, and `tests/test-backend-ops.cpp` carried `||||||| base` from `0004` to `0006`; the blocks that followed them
deleted the lines, so the FINAL tree was always clean and `validate-set.sh` (which applies the whole set before its
per-rung scan) never saw them.  A consumer who applies the first eleven blocks, or a bisect that stops there, gets a
TU that cannot compile.  Both lines are now removed in the block that introduced them and the later blocks lose the
delete-only hunk; the shipped tree is byte-identical to the previous one with the intended changes applied
(`git diff` of the two tips is the release's diff and nothing else).

**And one defect in an instrument: `check-shlib-symbols.sh` reported a stale build artifact as a defect.**  An
incrementally rebuilt `bin/` keeps the PREVIOUS soname (CMake writes the new one and never deletes the old), and a
Dec-6 `libllama-common.so.1.1.0` sitting beside the current 1.1.1 read two `undefined symbol:` lines -- symbols an
older `libllama.so` defined and the current one does not.  It is not shipped and no consumer can reach it (the
unversioned `libfoo.so` link points at the current file).  The check now counts a VERSIONED file as shipped only when
a `libfoo.so` link resolves to it; an unversioned real file (`libllama-bench-impl.so`, which has no link) is always
checked, a tree with no links to judge by is scanned whole, and the negative control (a link pointed at the stale
file instead) still FAILs.  16 shipped libraries resolve, 8 stale sonames are skipped and named.

**Gates (recorded against tree `43b0d26` in the evidence ledger).**  `validate-set.sh` green (19 default + 2 optional,
`optional_tree` re-recorded `1419b807`, the rung reconciliation finds 0 unexplained against r461, the delivery's
closure count is unchanged at 6 within the ratchet, `check-credit` 46 handles / 0 debt); `check-shlib-symbols.sh` PASS;
`check-gen-docs.sh` clean (no option moves); `gate-prefill-logits.sh` **0.000000 / 100.000 %** at the canonical point
AND on the Qwen4 point above; `gate-optional-build.sh` (gate 47) PASS on the cumulative optional tree; the whole-set
`all` build in both RCCL configurations; the op matrices above; the GPU journal clean over every arm.  **Not owed and
said so:** the MTP four-axis protocol (no decode, fusion, attention-tail or draft path is touched -- this release
moves a rotation's contraction, which its own op oracle and the KLD point both grade), `gate-qsa-multiseq-purity.sh`
(the derived-visibility mask path is untouched), and `check-offline-tests.sh` (no option and no upstream-asserted
behaviour changes; the new CPU forward adds an op the delivery never dispatches on CPU, and the CPU arm of the op
matrix passes).  The optional artifacts are re-cut against the new default tree and `validate-set.sh` check 8 proves
both apply strictly.

**The contributor's campaign is closed, not parked.**  `wip/pr457-followup-458-459-r456/` arrived as PR #458 (merged
on GitHub, so the commits are theirs), all three patches are taken, and the directory moved whole to
[`../archive/work/pr457-followup-458-459-r456/`](../archive/work/pr457-followup-458-459-r456/README.md) with its PR
banner.  `TODO` #458 and #459 are closed (their rows and sections are gone from `TODO.md`; those numbers stay retired),
and the basis of each closure is stated here rather than assumed:

* **#459's closure condition** was "the op case exists and the prefill arm reads 0.000000 with the pool ON".  Both were
  re-measured on this box: `INDEXER_FILL`'s `vs_chain` cases at `err = 0` on ROCm and on the CPU reference, and
  `LLAMA_QSA_PREFILL_POOL=1` reading `-0.000000 / 100.000 %` (f16) and `0.000000 / 100.000 %` (q8_0) against `=0` at
  the point above.  Closed on our own numbers.
* **#458's closure condition** was "a packed `Q8_0` case and a confident in-domain point, then a family-switch arm
  passes there".  The two op-matrix items are OURS and green (`-o FLASH_ATTN_QSA` 33/33 with the packed `Q8_0` GQA-12
  and GQA-8 cases, 25/25 with `GGML_CUDA_QSA3=0`).  The confident in-domain point is the CONTRIBUTOR's measurement,
  not re-run here: `prompts/kld-corpus-35b-in-domain.txt`, ctx 8192, Qwen4-35B-A3B, `GGML_CUDA_QSA3=1` reading mean
  KLD 0.005306 / 98.046 % against a same-kernel `-ub 256` control of 0.005503 / 97.937 % (f16), and 0.005170 /
  97.967 % against 0.005511 / 98.034 % (q8_0), i.e. the switch no worse than the control at a point whose base PPL is
  1.54 rather than 5.93.  It is recorded in the archived campaign's `README.md` and it is what closes the item, but it
  is a reported number: if the family switch is ever revisited, re-run it here (`gate-prefill-logits.sh --family-switch
  --ctx 8192 --chunks 10 --ab "GGML_CUDA_QSA3=0"` at the in-domain corpus) instead of citing it.

`INVARIANTS.md` r462 carries the three rules: a non-NCCL build is part of what the set must compile, a kernel that
re-implements a `#pragma clang fp contract(off)` region must carry the pragma, and an oracle for a pack kernel has to
be handed the layout the model hands it.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-08 | 17 | `261208.001-261208.017` | [`WORKLOG-20261208.md`](archive/worklog/WORKLOG-20261208.md) |
| 2026-12-07 | 29 | `261207.001-261207.029` | [`WORKLOG-20261207.md`](archive/worklog/WORKLOG-20261207.md) |
| 2026-12-06 | 22 | `261206.001-261206.022` | [`WORKLOG-20261206.md`](archive/worklog/WORKLOG-20261206.md) |
| 2026-12-05 | 9 | `261205.001-261205.009` | [`WORKLOG-20261205.md`](archive/worklog/WORKLOG-20261205.md) |
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |

**Follow-up the same day (261128.002, docs/CI).**  The release note's block range was hardcoded `0000-0015` in
`.github/workflows/release.yml` and had been wrong since r356 (blocks `0016`/`0017` shipped while every release note
said otherwise); it is DERIVED from `n_blocks` now, and this tag's published body was corrected by hand to
`0000-0017`.  Found while reading the r375 release page.

**And one wording nit in r375's own code comment, for the next cut** (not worth a revision on its own):
`ggml-backend.cpp`'s measured-rule note says "a ratio near 1 on RDMA-class links and on the x8 box, against ~9 on
the reporter's PCIe 3.0 x16 box".  "RDMA-class" is the wrong term for a PCIe link and the ~9 is INFERRED from his
gather being 38 % faster, not measured; the honest form is "a ratio near 1 on our PCIe5 links ... against a value
well above 2 (his gather wins by 38 %, so the fill must move several times what it reads)".  `INVARIANTS.md` and
`ENVIRONMENT.md` already say it that way.
