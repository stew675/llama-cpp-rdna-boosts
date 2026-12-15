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

## 261214.028 (r527) -- the release actions: tag `v19-8e821c729-r527`, delivery push, fork re-cut (tip `415f9eaf8`, tree `11718c9d8415`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r527` (tag object `93030ad55`, pointing at
`eadb83b0`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`11718c9d8415fb70fe3b5f7be407e942ecc3f523`, tip `415f9eaf82eadbd1429e802946dc794e7824b9ea`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100`
tree on the new default is `dd42d89113418b0fa115fb10e028581934a1bbf7` (sha256
`668eddf8132c770f04f46d0ad877d8d98828d5b63feb329f28dad54fc9872eac`).  The `radiance` watcher polls for the tag
and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.027 on the same tree
`11718c9d8415fb70fe3b5f7be407e942ecc3f523` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6285 paths,
`gate-mixed-kv` 13/13 on the mixed-quant build, `gate-kv-window-split` PASS, `gate-kv-residency` window-only
19/19 and pool-only PASS with `SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`, `gate-prefill-logits`
0.000000 / 100.000 %, coherence 111 chars sha=`7e6229b260f6`, `gate-optional-build` gate 47 PASS on optional tree
`dd42d89113418b0fa115fb10e028581934a1bbf7`, GPU-fault scan clean), so the refresh owed the re-cut, the
`.tree`/`.tip` equality and the push: the re-cut applied all 20 patches strictly at `8e821c729`, matched tree
`11718c9d8415fb70fe3b5f7be407e942ecc3f523` / tip `415f9eaf8`, and pushed to the personal fork only.  Gate
evidence recorded on that tree and optional tree in the ledger.  PR #520 was answered with the assessment and the
attendance-pool assert correction, then closed as folded.

## 261214.027 (r527) -- PR #520 folded: mixed-KV FA host/scratch sizing and asymmetric K/V cell geometry in the KV window and attendance pool (blocks `0004` + `0014` + `0016`)

**What landed.**  Contributor PR #520 (`@zhq445078388`, register form in `CONTRIBUTORS.md`, archived at
`archive/work/mixed-kv-alloc-and-window-r515/`) adds the two fixes the r526 mixed-KV fold left open:
`ggml_cuda_fattn_kv_pair_native_host()` answers true for a compiled mixed K=`q8_0` / V=`q4_0|q5_1` pair (no F16
staging arena reserved by `--fit`/memory breakdown); `ggml_cuda_flash_attn_ext_get_alloc_size()` skips the
whole-cache F16 scratch when the TILE (non-indexed) or MMA instance reads both operands natively;
`ggml_cuda_fattn_band_wmma_applies()` carries the compiled-pair guard; and `kv_window_setup()` / the
attendance-pool geometry check track uniform `cell_k` and `cell_v` separately (`cell_sum += ck + cv`), so
`--kv-window` and the pool compose with an asymmetric mixed cache.  Default `GGML_CUDA_FA_QUANTS` unchanged.

**Assessment and corrections.**  The submission applies cleanly at r526 and every checkable claim reproduced on
gfx1201/ROCm 10.2; the contributor's Windows arms remain theirs.  One correction was required: the submitted
attendance-pool geometry relaxation let a mixed pair reach `ggml_kv_pool()`/`ggml_cuda_kv_pool()`, which still
asserted same-type K/V and aborted at graph build (`GGML_ASSERT(mirror_k->type == mirror_v->type && pool_k->type ==
pool_v->type) failed` at `ggml.c:6008`).  The fill/verify kernels already used each operand's own row stride, so
the fold replaces that assert with per-operand mirror/pool type checks plus the shared cell grid (and V-side
`ne[1]`/layout asserts), and corrects the `kv_window_setup` comment.  Verified here: before the fold a mixed
`q8_0/q4_0` cache declined `--kv-window` with the non-uniform geometry warning; after it Qwen3.8-27B Q4_K_M
(`-c 24576 --kv-window 4096`, long prompt) enabled the window at 1088 B K / 576 B V per cell, made 64 host mapping
flips with no `refusing to flip`, and matched the no-window greedy text (`52 chars sha=b3de97c70c88`); Qwen3.6-35B-A3B
and Qwen4-35B-A3B-UD-Q4_K_XL on 2 devices `-sm layer` also enabled it.  The mixed-pair attendance pool on Qwen4
(`-sm layer`, 2 devices, `LLAMA_QSA_DENSE_DECODE_UNTIL=0 LLAMA_QSA_DENSE_SHORTCUT=0 --kv-attendance-pool on`)
enabled with 675 claims / 62976 ids / 238 resolves, no `KVPOOL_BAD`, and matched the pool-off greedy text (`128 chars
sha=46abf3608b8f`).

**Where it landed / trees.**  Block `0004` carries the `fattn-rdna-policy.cu` host query and band guard; block `0016`
the `fattn.cu` scratch sizing (the rung owning its current `tile_type_op`/alloc-size shape); block `0014` the
`llama-kv-region.cpp` geometry, the `ggml.c`/`kv-pool.cu` per-operand asserts and the comment fix.  No new block;
closure 11, block syntax 76.  Optional `0100` re-cut on the new default tree: sha256
`668eddf8132c770f04f46d0ad877d8d98828d5b63feb329f28dad54fc9872eac`, tree
`dd42d89113418b0fa115fb10e028581934a1bbf7`.  `release.json` re-derived to `v19-8e821c729-r527` (deterministic tip
`415f9eaf8`, tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`).

**Gates on tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523` / optional tree
`dd42d89113418b0fa115fb10e028581934a1bbf7`, gfx1201, ROCm 10.2.**  `validate-set.sh` OK (strict apply/tree,
optional strict apply/tree, rung reconciliation 0 unexplained / 0 new, closure 11 = baseline, block syntax 76 =
baseline, credit 0 debt (140 rows), Windows portability/system-header/hygiene OK); whole-set `all` build clean;
`check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` ok;
`check-windows-paths.sh` safe (6285 paths); `gate-mixed-kv.sh` 13/13 (`FLASH_ATTN_EXT` 7750/7750 default,
mixed0/native0 7734/7734, `FLASH_ATTN_QSA` 53/53, width purity, text, refusal, qwen4exp positive); coherence
`111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-kv-window-split.sh`
PASS; `gate-kv-residency.sh --window-only` PASS 19/19 and `--pool-only` PASS (with
`SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"`, the documented r518 gfx1201/ROCm 10.2 quarantine-control
environment fact); `gate-optional-build.sh` gate 47 PASS on optional tree (`all`, 16/16 shlibs); GPU-fault scan
clean.  Record: `patches/README.md` (261214.027 + blocks `0004`/`0014`/`0016`), `INVARIANTS.md` r527,
`CONTRIBUTORS.md` (PR #520), `ENVIRONMENT.md`, `MANIFESTS.md` gate 7, `optional/two-lane-prefill/README.md`,
`archive/work/mixed-kv-alloc-and-window-r515/`.

## 261214.026 (r526) -- the release actions: tag `v19-8e821c729-r526`, delivery push, fork re-cut (tip `ac660891e`, tree `75fa909ec488`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r526` (tag object `c3246bc05`, pointing at
`0aa2138f`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`:
tree `75fa909ec48800e66180fd51a787c78a68a9b6f6`, tip `ac660891e382513b8224eebf74b655d9028466cb`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional
`0100` tree on the new default is `4ccb96c10f287abb0d9de31d50223dc79ad4ed28` (sha256
`f90f4018dd21966a5b7f1ac4989ae65d42ad79bec1d234ac2860687c27577e34`).  The `radiance` watcher polls for
the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once
it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.025 on the same tree
`75fa909ec48800e66180fd51a787c78a68a9b6f6` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, `check-offline-tests` PASS (4 env-exempt), `check-gen-docs`, `check-windows-paths` 6282 paths,
`gate-mixed-kv` 14/14 on the mixed-quant build, `gate-prefill-logits` 0.000000 / 100.000 %,
`gate-qsa-multiseq-purity` 15/15 checks, coherence 111 chars sha=`7e6229b260f6`, `gate-optional-build`
gate 47 PASS on optional tree `4ccb96c1...`, GPU-fault scan clean), so the refresh owed the re-cut, the
`.tree`/`.tip` equality and the push: the re-cut applied all 20 patches strictly at `8e821c729`, matched
tree `75fa909ec48800e66180fd51a787c78a68a9b6f6` / tip `ac660891e`, and pushed to the personal fork only.
Gate evidence recorded on that tree and optional tree in the ledger.  PR #519 was answered with the
assessment and the two fold corrections (K=Q8_0 scope on the V pack path; `-lv 2` on the gate's CPU-fallback
check), then closed as folded.

## 261214.025 (r526) -- PR #519 folded: native mixed K/V in QSA/QSA3, the compiled-pair context gate and the FLASH_ATTN_QSA op oracle (block `0012` + `0300`)

**What landed.**  Contributor PR #519 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) adds native mixed
K=`q8_0` / V=`q4_0|q5_1` support to qwen4exp's QSA/QSA3 path: `flash_attn_qsa` templated on
`<D,type_K,type_V>` with a native K=Q8_0 / V=dequant staging arm, `qsa3_pack_values_{q4_0,q5_1}_kernel` and the
pack-view predicate, `ggml_flash_attn_qsa_set_packed()`'s V-type allowance, separate `type_k`/`type_v` in the
qwen4exp QSA/QSA3 predicates and pack builders, and `llama_kv_mixed_pair_supported()` in `src/llama-context.cpp`
which probes each KV layer's assigned device via `ggml_backend_dev_supports_op()` for FLASH_ATTN_EXT (and
FLASH_ATTN_QSA on qwen4exp) so an uncompiled mixed pair is refused at context creation instead of silently
placed on the CPU (QWEN4EXP exclusion lifted; MLA/DEEPSEEK32/DEEPSEEK4/DEEPSEEK41 retained).
`tests/test-backend-ops.cpp` adds 20 mixed `FLASH_ATTN_QSA` cases (VEC and QSA3 packed, GQA 8/12) — 53/53 on
both default and mixed-quant builds.  `scripts/gate-mixed-kv.sh` adds `FLASH_ATTN_QSA` to arm 1 and turns the
qwen4exp arm into a positive mixed-KV check.  Default `GGML_CUDA_FA_QUANTS` is unchanged (no mixed pair compiled).

**Assessment and corrections.**  Every checkable claim reproduced on gfx1201/ROCm 10.2; the contributor's
Windows arms remain theirs and the README's mixed-model arms were submitted as tested with #520 (QSA support
is self-contained; verified without #520).  Two corrections folded: (1) the direct V `q4_0`/`q5_1` QSA3 pack
is restricted to K=`q8_0` (the mixed pair) in `qwen4exp.cpp`/`fattn-qsa3.cu`/`ggml.c`, matching the test
helper and keeping the diagonal `q4_0/q4_0`/`q5_1/q5_1` paths on their F16-cast V packs; (2) the new
`qsa_mixed` gate arm runs `-lv 2` so its `assigned to device CPU` WARN check is non-vacuous (llama-cli's
default ERROR threshold hides the WARN; confirmed on unpatched r525).  Docs corrected: `DIAGNOSTIC.md` §8's
`GGML_CUDA_FA_KV_MIXED` row (a `=0` arm now makes the pair unsupported and the context refuses, not only an
A/B staging arm), `MANIFESTS.md` gate 7 and `ENVIRONMENT.md`; contributor row, `INVARIANTS.md` r526,
`patches/README.md` 261214.025 + block `0012`; the wip campaign archived at
`archive/work/qsa-mixed-kv-r515/`.

**Where it landed / tree.**  All six code files' current shapes live in block `0012` (the QSA template and
QSA graph/context seams are there) and the mixed-form error line in block `0300`; no new block.  The r526
default tree is `75fa909ec48800e66180fd51a787c78a68a9b6f6` (canonical tip `ac660891e`); optional `0100` was
re-cut on it (`git am` STRICT): sha256 `f90f4018dd21966a5b7f1ac4989ae65d42ad79bec1d234ac2860687c27577e34`, tree
`4ccb96c10f287abb0d9de31d50223dc79ad4ed28`.  Gates run on the tree: `validate-set.sh`, whole-set `all` build,
`check-shlib-symbols.sh`, `check-offline-tests.sh`, `check-gen-docs.sh`, `check-windows-paths.sh`,
`gate-mixed-kv.sh --build`, `gate-prefill-logits.sh`, coherence, optional gate 47 build, GPU-fault scan — see
the release-actions entry for the verdicts.

## 261214.024 (r525) -- the release actions: tag `v19-8e821c729-r525`, delivery push, fork re-cut (tip `4a377288c`, tree `8ad9bbc1a685`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r525` (tag object `906901574`, pointing at
`b488fed8`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`8ad9bbc1a685d71567389c00d7500a07cadcf5c2`, tip `4a377288c7372b6ed4deab8a682a051d8b12c642`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100`
tree on the new default is `a72d03fe3a89b2473856022722e2d2686b917e0f` (sha256
`133b82ec656e68772a782c2bccb1c2fe1a4301c4f5a9aa654b75a23bf297c14f`).  The `radiance` watcher polls for the tag
and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.023 on the same tree
`8ad9bbc1a685d71567389c00d7500a07cadcf5c2` (whole-set `all` build clean, `validate-set` OK, `check-shlib-symbols`
16/16, coherence `71 chars sha=1de99b7e6ee6` == r524 on 2 devices, pinned internal prefill-logit `0.000000`
2 devices and `0.000040` 3 devices, canonical default prefill-logit `0.000000 / 100.000 %` on 1 and 3 devices,
`gate-optional-build` gate 47 PASS on optional tree `a72d03fe...`, `check-gen-docs`, `check-windows-paths` 6279
paths, `check-windows-portability`, `check-credit` 0 debt (139 rows), `build-containers --check-module --force`
covering all 11 image arches, GPU-fault scan clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality
and the push: the re-cut applied all 20 patches strictly at `8e821c729`, matched tree
`8ad9bbc1a685d71567389c00d7500a07cadcf5c2` / tip `4a377288c`, and pushed to the personal fork only.  Gate
evidence recorded on that tree and optional tree in the ledger.  PR #514 was answered with the assessment and
the five fold corrections, then closed as folded.

## 261214.023 (r525) -- PR #514 folded: the host-staged full-duplex N-GPU large-tensor all-reduce (blocks `0002` + `0003` + `0007` + `0012` + `0016`)

**What landed.**  Contributor PR #514 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) adds
`ggml_cuda_ar_large_kernel` for the internal pipeline's large-tensor path (`>= copy_threshold`, `!p2p_large`,
`!fused`): one full-duplex direct-mapped kernel over the existing `host_large` staging ring split into two 16 MiB
planes, ~2 MiB pipeline stages across the lower/upper halves of a 256-thread block, 8 blocks at `<= 6 MiB` wire /
16 above, `float4` at 2 ranks and canonical rank order at 3+ ranks, `dev_tmp` and `bf16_tmp` skipped,
`GGML_CUDA_AR_LARGE_KERNEL=0` kill switch and `GGML_CUDA_AR_LARGE_BLOCKS` override (clamp 64).  The Linux default
`auto` chain routes large tensors to the delivery's own copy-engine arm in `ggml-cuda.cu`, so the kernel is
reached on Windows' default internal chain, `GGML_CUDA_ALLREDUCE=internal`, and the collective module with
`GGML_CUDA_AR_P2P_LARGE=0`.

**Assessment and corrections.**  The submission was cut at r513 and its init-log hunk context is moved by r521's
PR #503 lines (rebased; the scope note's "disjoint" is only file-positional); the rebased change is `+511/-3`
and the final file matches the tested scratch tree.  Every checkable claim reproduced; the Windows WDDM
`llama-bench`/KLD arms and the custom 3/4-rank stress harness remain the contributor's (no Windows host here;
three GPUs cannot exercise 4 ranks).  Five corrections folded: (1) both stages now fence every thread **before**
the block barrier, then publish the arrival token (the submission's `__syncthreads(); __threadfence_system();
signal` let tid 0 publish before other threads' system fences); (2) the upper-half broadcast uses
`ggml_cuda_get_physical_warp_size()` and `ggml_cuda_shfl` (bare `__shfl` with the 32-lane `WARP_SIZE` is not
Wave64-safe); (3) a `-lv 4` teardown census `host-staged large-tensor kernel: N call(s), M chunk(s) served`
gives the path a non-vacuity oracle; (4) the new `_WIN32` queueing branch honours `GGML_CUDA_AR_WIN32_FLUSH=0`
and counts AR calls rather than chunks; (5) wording: `+487/-3` (490 changed lines), ~16 KiB pinned arrival ring
(not literally zero), `LARGE_KERNEL=0` keeps the unused `dev_tmp` skipped on 3+ ranks, and 3+ rank KLD vs the
old association is 0.000040 (bit-identical across ranks, not to the old order).

**Verified here (gfx1201, ROCm 10.2, tree `8ad9bbc1a685d71567389c00d7500a07cadcf5c2` / optional tree
`a72d03fe3a89b2473856022722e2d2686b917e0f`).**  Greedy text identical to the pre-change build on 2 devices in the
default `auto` chain (`71 chars sha=1de99b7e6ee6`) and on 2/3 devices under `GGML_CUDA_ALLREDUCE=internal`
(also with `LARGE_KERNEL=0`, `LARGE_BLOCKS=1`/`64`, `BF16_THRESHOLD=0`); pinned internal prefill-logit points
0.000000 / 100.000 % (2 devices) and 0.000040 / 100.000 % (3 devices); canonical default 1-device and 3-device
`-sm tensor` prefill-logit points 0.000000 / 100.000 %; `llama-bench pp512` Qwen3.8-27B-Q4_K_M under internal
2 devices 1953 -> 2078 t/s (+5.1 % vs copy-engine fallback; 1967 with `COPY_THRESHOLD=0`), 3 devices 1797 ->
1937 t/s (+7.8 % vs chunked fallback); no GPU faults.  `validate-set.sh` **OK** (strict apply/tree, optional
strict apply/tree, rung reconciliation 0 unexplained / 1 new define, closure 11 = baseline, block syntax 76 =
baseline, credit 0 debt (139 rows), Windows portability clean, system-header closure and tree hygiene OK);
whole-set `all` build clean; `check-shlib-symbols.sh` 16/16; `gate-optional-build.sh` (gate 47) PASS on optional
tree `a72d03fe...` (`all` target, 16/16 shlibs); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6279
paths); `build-containers.sh --check-module --force` covers all 11 image arches; gate evidence recorded on both
trees.

**Where it landed.**  Blocks `0002` (pipeline state, init/free, large branch), `0003` (kernel body at this rung's
complete add-kernel anchor), `0007` (`dev_tmp` skip), `0012` (geometry constants + init reads), `0016` (`bf16_tmp`
skip); no new block.  Docs `ENVIRONMENT.md` §6 (`GGML_CUDA_AR_LARGE_BLOCKS`), `DIAGNOSTIC.md` §6
(`GGML_CUDA_AR_LARGE_KERNEL`, plus the `WIN32_FLUSH` note), `CONTRIBUTORS.md` (PR #514), `INVARIANTS.md` r525,
`patches/README.md` 261214.023 + block notes; optional `0100` re-cut (sha256
`133b82ec656e68772a782c2bccb1c2fe1a4301c4f5a9aa654b75a23bf297c14f`, tree `a72d03fe...`, strict `git am`);
campaign archived whole at `archive/work/ar-host-fullduplex-large-r513/` (PR closed as folded).

## 261214.022 (r524) -- the release actions: tag `v19-8e821c729-r524`, delivery push, fork re-cut (tip `2a69f89b6`, tree `a0a279f91dc0`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r524` (tag object `4816e0ae1`, pointing at
`5b6aeb2d`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`a0a279f91dc049d29bfe9e29d13a8cebee98b955`, tip `2a69f89b63d3a6f3a4af15f7db7a5ce95fa19fec`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100`
tree on the new default is `9c81ec319b8cec299f11b00de4d7f4507a89133b` (sha256
`4dd489f489e79f43eb90dfda4ed23533cef56efac091718835cc8ae25d78305b`).  The `radiance` watcher polls for the
tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it
reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.021 on the same tree
`a0a279f91dc049d29bfe9e29d13a8cebee98b955` (whole-set `all` build, `validate-set`, `check-shlib-symbols` 16/16,
coherence, canonical prefill-logit `0.000000 / 100.000 %`, `gate-stage-keepup` PASS A-G, `gate-host-pool`
61/61, `gate-optional-build` gate 47 PASS on tree `9c81ec319b8c`, `check-gen-docs`, `check-windows-paths`,
check-credit 0 debt, GPU-fault scan clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the
push: the re-cut applied all 20 patches strictly at `8e821c729`, matched tree
`a0a279f91dc049d29bfe9e29d13a8cebee98b955` / tip `2a69f89b6`, and pushed to the personal fork only.  Gate
evidence recorded on that tree and optional tree in the ledger.  Issue #523 was answered and closed.

## 261214.021 (r524) -- host-expert MoE mid-size prompt stall with MTP draft: staging/gather gate mismatch and the never-measured gather ratio (GitHub issue #523, block `0012`)

**The defect (reproduced on the reporter's model, gfx1201 single card, 150k cached prefix, MTP draft on).**
Two independent bugs in the scheduler's pool-backed staged-transport selector (both in `ggml/src/ggml-backend.cpp`,
block `0012`).  (1) `sched_input_gatherable`'s mode-1 branch asked the exposure selector before applying the
staging width gate that `sched_pipe_split_set` enforces: a prompt above the cache band (16 tokens) and below the
gate (64 tokens here) was told "do not gather, stage it", then refused by the pipeline width gate, so the split
fell through BOTH transports into the **serial whole-table host upload** (about 46 GiB for a 25-67-token turn;
the server splits a prompt as `prompt_n-4` tokens plus a 4-token tail, so 67 tokens was a 63-token first ubatch).
(2) The issue #368 gather-read sample was taken at the END of the graph that issued the gather, while the async
mirror event behind `moe_cache_gather_read` had not fired, so `tr_gather_bpt` stayed 0 for the whole run and every
>=64-token prefill chose STAGE on the unmeasured per-token exposure fallback regardless of width: a 83/124/331
token append after the big prefill staged whole tables and read 2042/2077/2129 ms.

**The fix.**  Mode 1 now returns GATHER below the staging width gate (matching the pipeline's own refusal), and
the gather sample is taken at the start of the NEXT graph (one-graph delay, when the mirror event is complete)
using the previous graph's widest hosted-set token count; the existing wider-sample/minimum rule is unchanged.
With the measured ratio active (fill 5.93 MB/tok vs measured gather 4.91 MB/tok = 1.21x at 8188 tokens), the
9884-token prefill still stages (6273 ms) while a 150k-prefix 41/83/124/125/331-token append now gathers at
502/705/754/786/1006 ms (was 2042-2129 ms for the >=64 band; <=63 was the serial-upload stall).

**No new env var, no block change.**  Block `0012` amended (message gains r524), blocks `0013`-`0300` replayed
strictly; optional `0100` re-applied onto the new default tree (`git am -3`, conflict in the moved
`compute_splits`/`pipe_begin`/`pipe_end` sample lines resolved to the same delayed-sample design) and re-exported:
sha256 `4dd489f489e79f43eb90dfda4ed23533cef56efac091718835cc8ae25d78305b`, tree
`9c81ec319b8cec299f11b00de4d7f4507a89133b`.  `release.json` re-derived to `v19-8e821c729-r524`: default tree
`a0a279f91dc049d29bfe9e29d13a8cebee98b955`, deterministic tip `2a69f89b6`.

**Gates (tree `a0a279f91dc0` / optional tree `9c81ec319b8c`).**  `validate-set.sh` OK (strict apply/tree, optional
strict apply/tree, rung reconciliation 0 unexplained / 0 new, closure 11, syntax 76, credit 0 debt, Windows
portability clean, system headers clean, hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh` 16/16;
coherence (same-seed greedy text) unchanged; `gate-prefill-logits.sh` canonical **0.000000 / 100.000 %**;
`gate-stage-keepup.sh` PASS (sections A-G, including the 2-device depth-3 event ownership, the per-device floor and
the in-place consume); `gate-host-pool.sh` **61/61** (every pool arm text `83d058e8af9c`, tsplit
`e8e834bc572a`, GPU faults clean); `gate-optional-build.sh` (gate 47) PASS on optional tree `9c81ec319b8c` (all
target, 16/16 shlibs); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6279 paths); GPU-fault scan clean.
Docs: `INVARIANTS.md` r524, `patches/README.md` 261214.021 + block `0012`, `CONTRIBUTORS.md` issue #523
(@DanoPTT), optional `0100` README.

## 261214.020 (r523) -- the release actions: tag `v19-8e821c729-r523`, delivery push, fork re-cut (tip `ab96cba76`, tree `7bf277680f20`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r523` (tag object `8262895f4`, pointing at
`1fb592e1`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`7bf277680f20441042d037f3d9d12f1ab67ddf64`, tip `ab96cba764241269c073599bf04990b188a2a4b1`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional
`0100` tree on the new default is `86992f564d0013f81ad6d87a6e4d7af7251564e2` (sha256
`54b08fa012e338dcfedd4080b6003d1dffbd6fbf1a5020d7368425e6a75c4db0`).  The `radiance` watcher polls for
the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed
once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.019 on the same tree
`7bf277680f20441042d037f3d9d12f1ab67ddf64` (whole-set `all` build, `validate-set`, `check-shlib-symbols`
16/16, coherence `111 chars sha=7e6229b260f6`, canonical prefill-logit `0.000000 / 100.000 %`,
`gate-state-pipe` PASS canonical and `KV_WINDOW=4096` including the new `banded`/`banded0` arms,
`gate-ckpt-reuse` PASS, `gate-optional-build` gate 47 on tree `86992f56`, `check-gen-docs`,
`check-windows-paths` safe 6276 paths, `build-containers.sh --check-module --force` covering all 11
arches, GPU-fault scan clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the push
(release cycle rule 3): the re-cut applied all 20 patches strictly at `8e821c729`, matched tree
`7bf277680f20441042d037f3d9d12f1ab67ddf64` / tip `ab96cba76`, and pushed to the personal fork only.
Gate evidence remains recorded on that tree and optional tree in the ledger.  PR #522 was answered with
the assessment and the three fold corrections, then closed as folded.

## 261214.019 (r523) -- PR #522 folded: bounded banded ping-pong state streaming, compact 2-D host splice and per-device `ROCm_Host` / Win32 VMM fixes (blocks `0012` + `0014`)

**What landed.**  Contributor PR #522 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) is the
follow-up to the state-pipe streaming work: states above `LLAMA_STATE_ASYNC_MAX_MIB` now stream through
the existing per-device packed pinned stage in bounded bands (2-slot ping-pong on the existing 8
per-backend events, oversized slices split on row/64-byte boundaries, `LLAMA_STATE_BANDED=0` kill
switch), the per-row `llama_state_copy_piece` vector becomes compact 2-D slice descriptors with a
scoped per-flush worker pool, the per-device `ROCm_Host` allocator/pin chunk bind their device before
`cudaMallocHost`, and under `_WIN32 && GGML_USE_HIP` foreign-device pinned pointers on owner-only VMM
(`--kv-window`) regions bounce through the owning device's pin chunk in the setter/getter and the
KV-region row helpers including their fallbacks.

**Assessment and corrections.**  Base `v19-8e821c729-r517` tree `8447a0230d2f99b8237ead959406c9b6977eec86`
-> the submission's claimed patched tree `f68bbe932f951cebe61a43f5deb8d06e8dcee577` reproduced exactly
(`+750/-269`, 4 files); it rebased onto r522 with only the block-`0016` `rows_from_host` flush-hook
context moved.  Three corrections were folded: (1) band `dev_cap` floor lowered from 1 MiB to 64 B so
`n_slots * sum_j(max_dev_need[j]) <= max_bytes` holds for every positive MiB-granular cap; (2) the cap
documented as bounding the **staged bytes**, not the pinned allocation (per-region 16 MiB rounding;
their own stress row shows `MAX_MIB=16` -> 32 MiB pinned on 2 devices); (3) the Win32 foreign-pinned
bounce made unconditional in the per-row `rows_to_host` fallback and the `rows_from_host` fallback
(`GGML_CUDA_STAGE_PIN=0`, oversized rows, declined staging), not only the tight/staging branches.  The
contributor's Windows live arms remain theirs (Windows 11 WDDM, 2x R9700, ROCm 10.0: Qwen3.8-27B
36.3K/61K states, Qwen4-35B-A3B resident/windowed, byte-identical greedy vs `LLAMA_STATE_ASYNC=0`,
warm wins, 3-arch compile).

**Linux verification (gfx1201, ROCm 10.2, tree `7bf277680f20441042d037f3d9d12f1ab67ddf64`).**
Canonical 2-device tensor state gate PASS (all seven arms, including `banded` forced multi-band max 28
bands at `MAX_MIB=16` and `banded0` bypass census), `KV_WINDOW=4096` PASS, `-sm layer` and 1-GPU
banded PASS; 27B Q4_K_M 20 350-token state (1 406.5 MiB) streams in 12 bands at `MAX_MIB=256` with save
~97 ms / restore ~97 ms vs synchronous ~197 / ~220 ms, matching unbounded `MAX_MIB=2048` (~95 / ~101
ms) at ~256 MiB staged instead of ~1.4 GiB; Qwen4-35B-A3B `KV_WINDOW=4096` restores a 505.0 MiB state
(5 bands, 11 mirrored slices) byte-identically; `test-backend-meta-plan` 26/26; `test-llama-context`
unchanged (17 pass / 1 skip / 1 known `rf` failure on 2-device tensor).

**Fold and gates.**  Block `0012` carries the state-pipe/context changes, the host buffer/pin device
binding and the Win32 setter/getter guard; block `0014` carries the KV-region row helpers and the
2-D getter call-site signature update; block `0016` replayed with its r522 flush hooks preserved;
no new block (closure 11, syntax 76, rung reconciliation 0 unexplained / 1 new env
`LLAMA_STATE_BANDED`).  `scripts/gate-state-pipe.sh` gained `banded`/`banded0` arms with a log-census
non-vacuity check.  Gates on tree `7bf277680f20` / optional tree `86992f564d0013`: `validate-set.sh` OK
(strict apply/tree, optional strict apply/tree, credit 0 debt (137 rows), Windows portability clean,
system-header closure and tree hygiene OK), whole-set `all` build clean, `check-shlib-symbols.sh`
16/16, coherence `111 chars sha=7e6229b260f6`, canonical `gate-prefill-logits.sh` **0.000000 /
100.000 %**, `gate-state-pipe.sh` PASS canonical and `KV_WINDOW=4096`, `gate-ckpt-reuse.sh` PASS,
`gate-optional-build.sh` (gate 47) PASS on optional tree `86992f56` (all target, 16/16 shlibs),
`check-gen-docs.sh` ok, `check-windows-paths.sh` safe (6276 paths), `build-containers.sh --check-module
--force` covers 11 arches, GPU-fault scan clean.  Docs: `ENVIRONMENT.md` §4, `DIAGNOSTIC.md` §4
(`LLAMA_STATE_BANDED`, `LLAMA_STATE_TIMING` band fields), `patches/README.md` 261214.019 + blocks
`0012`/`0014`, `INVARIANTS.md` r523, `CONTRIBUTORS.md` PR #522, optional `0100` re-cut (sha256
`54b08fa0...`, tree `86992f56...`), archived campaign at
`archive/work/state-pipe-banded-streaming-r517/`.

## 261214.018 (r522) -- the release actions: tag `v19-8e821c729-r522`, delivery push, fork re-cut (tip `4e0edbed6`, tree `4fd669ffb138`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r522` (tag object `439cc9d6f`, pointing at `090bb2f2`) on
delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`4fd669ffb13828ffcdc0a1e661b9409ea3747f0d`, tip `4e0edbed6695a9ac1a2876ff4965c3d9fd8fb587`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100` tree
on the new default is `cd53a4234606416911cbacc626529fee7b412930` (sha256
`cf5b89e0e6c9b25c376e2f55bc458aa38f6c2305cee984de1415fa215e361909`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.017 on the same tree
`4fd669ffb13828ffcdc0a1e661b9409ea3747f0d` (whole-set `all` build, `validate-set`, `check-shlib-symbols` 16/16,
coherence `111 chars sha=7e6229b260f6`, canonical prefill-logit `0.000000 / 100.000 %`, `gate-optional-build`
gate 47 on tree `cd53a4234606`, `check-gen-docs`, `check-windows-paths`, `build-containers.sh --check-module
--force` covering all 11 arches, GPU-fault scan clean, Linux preprocessor neutrality and Windows-target parse,
and gfx1100/gfx1151 single-TU cross-compiles), so the refresh owed the re-cut, the `.tree`/`.tip` equality and
the push (release cycle rule 3): the re-cut applied all 20 patches strictly at `8e821c729`, matched tree
`4fd669ffb13828ffcdc0a1e661b9409ea3747f0d` / tip `4e0edbed6`, and pushed to the personal fork only.  Gate
evidence remains recorded on that tree and optional tree in the ledger.  PR #504 was answered with the
assessment and closed as folded.

## 261214.017 (r522) -- PR #504 folded: the remaining Windows WDDM blocking-site flush hooks (block `0016`)

**What landed.**  Contributor PR #504 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) is the follow-up the
r484 review (comment #7629407754) asked for in `ggml/src/ggml-cuda/ggml-cuda.cu` (`+63/-0`, single file, 18 hunks
carrying **19 hook sites** across 14 functions, 100% inside `#if defined(_WIN32) && defined(GGML_USE_HIP)`):
`buffer_init_tensor`'s padded memset, `async_input_arm_locked`'s ring allocation, `buffer_cpy_tensor`'s and
`buffer_cpy_tensor_n`'s synchronizations, `kv_stage_seg_grow`, `kv_stage_mirror_fill`, `kv_stage_ring_resize`,
`kv_stage_mirror_refresh`, `kv_region_init_tensor`, `kv_region_dev_stage`, the three `rows_from_host`
synchronizations, `ggml_cuda_host_malloc`, `set_tensor_2d_async`'s splice-ring growth and event wait, and the
pre-capture entry immediately before `ggml_cuda_lock_counter.fetch_add(1)` (the wrapper's capture guard is still
false there, so the flush covers `kv_stage_capture_begin` and `graphInstantiate`; hooking inside them would be
vacuous because `lock_counter > 0`).  `GGML_CUDA_WIN32_SITE_FLUSH` and the heuristic
`GGML_CUDA_AR_WIN32_FLUSH` both stay default on.

**Assessment and verification here (tree `4fd669ffb138`, gfx1201, ROCm 10.2).**  Every checkable claim reproduced:
base `v19-8e821c729-r512` tree `bc285e2d6` -> `6d34eed7d9156c13ccd46b9496d7d2b44fd4dacf` exactly, `+63/-0`,
LF-only, sha256 `902963e6276201f0add404da5aed4ec51d7e9097910a58817c9dfd6e487b68d1`, and it applies cleanly at the
block-`0016` rung (`ggml-cuda.cu` is byte-identical from `0016` through `0300`).  Linux neutrality is the
preprocessor instrument: both full-TU passes are byte-identical with source path and diagnostic line numbers
pinned (host `27713c8e...`, device `c578b5a5...`; 6 591 028 / 6 591 924 bytes).  The Windows branch parses
(`clang -D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only`): the same 2 pre-existing `_putenv_s`
errors and 695 warnings before/after, no diagnostic at any added line.  The submission's `3-arch compile` claim
does not exercise the branch on Linux; here gfx1201's whole-set build is clean and gfx1100/gfx1151 single-TU
cross-compiles of `ggml-cuda.cu` are `rc=0` with the same 5 pre-existing warning locations (0 new).  Two wording
corrections recorded (`INVARIANTS.md` r522): the body says `18 hooks`, the patch carries 19 sites across 14
functions in 18 hunks; and "the remaining mid-run host-blocking sites" is the r484 list's set, not a proof of
exhaustiveness (staged `rows_from_host`'s `ggml_cuda_pin_chunk` can allocate before a flush, and
teardown/diagnostic helpers are unhooked), which is why the heuristic stays default on.  The contributor's
Windows live arms remain theirs (Windows 11, 2x R9700, Qwen4-35B-A3B Q4_K_M + MTP Q8_0: census 19269 -> 19622,
`+9 alloc/+344 sync`; `SITE=1, HEUR=0` graphs reused 100, pp 2150.4 / tg 127.9 t/s, clean greedy
`060f9186146dd16d` == r512).

**Gates (tree `4fd669ffb138` / optional tree `cd53a4234606`).**  `validate-set.sh` **OK** (strict apply/tree,
optional strict apply/tree, rung reconciliation **0 unexplained / 0 new** vs r521, closure **11** = baseline,
block syntax **76** = baseline, credit 0 debt (135 rows), Windows portability 1375 files + inserted lines clean,
system-header closure and tree hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**;
coherence `111 chars sha=7e6229b260f6` == r521; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
`gate-optional-build.sh` (gate 47) **PASS** on optional tree `cd53a4234606416911cbacc626529fee7b412930` (`all`
target, 16/16 shlibs); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6273 paths);
`build-containers.sh --check-module --force` covers all 11 image arches (`gfx1030`..`gfx1201`);
`check-gpu-faults.sh --since "30 minutes ago"` clean.  Gate evidence recorded on trees `4fd669ffb138` and
`cd53a4234606`.

**Re-cut and trees.**  Block `0016` amended (blocks `0017`/`0018`/`0300` replayed strictly; folded tip tree equals
the r521 tip with the submission applied); optional `0100` re-cut onto the new default tree (own diff unchanged,
only exported commit id / index lines / hunk offsets / sha256 moved): sha256
`cf5b89e0e6c9b25c376e2f55bc458aa38f6c2305cee984de1415fa215e361909`, tree
`cd53a4234606416911cbacc626529fee7b412930`; `release.json` re-derived to `v19-8e821c729-r522` (deterministic tip
`4e0edbed6`, tree `4fd669ffb13828ffcdc0a1e661b9409ea3747f0d`).  `DIAGNOSTIC.md` §6 updated for the new site groups
and the residual caveat; the submission's record moved whole to `archive/work/win32-site-flush-remaining-r512/`
(README, `.AS-SUBMITTED`, RESOLUTION).

Record: `patches/README.md` (261214.017 amendment + block `0016`), `DIAGNOSTIC.md` §6, `INVARIANTS.md` r522,
`CONTRIBUTORS.md` (PR #504), `optional/two-lane-prefill/README.md`,
`archive/work/win32-site-flush-remaining-r512/`.

## 261214.016 (r521) -- the release actions: tag `v19-8e821c729-r521`, delivery push, fork re-cut (tip `347704a17`, tree `b626ca2b2ebd`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r521` (tag object `e0ecc3227`, pointing at `f54408f2`) on
delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after
`scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree
`b626ca2b2ebd68cba05c70a61b5a12ed2aba2c4d`, tip `347704a1712c7cc3f4ebf9591e1ad331c950566e`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100` tree
on the new default is `65f72b4839cce74659dc9ea10c2550317b8f269f` (sha256
`4e61a7ba497ffd521e4a3960a528f956bc53fdd4ab833cf8c14bfcfc51d9d4c1`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.015 on the same tree
`b626ca2b2ebd68cba05c70a61b5a12ed2aba2c4d` (whole-set `all` build, `validate-set`, `check-shlib-symbols` 16/16,
coherence `111 chars sha=7e6229b260f6`, canonical prefill-logit `0.000000 / 100.000 %`, `gate-optional-build` gate
47 on tree `65f72b4839cce7`, `check-gen-docs`, `check-windows-paths`, `check-module` covering all 11 arches,
GPU-fault scan clean, Windows-target parse and Linux preprocessor neutrality), so the refresh owed the re-cut, the
`.tree`/`.tip` equality and the push (release cycle rule 3): the re-cut applied all 20 patches strictly at
`8e821c729`, matched tree `b626ca2b2ebd68cba05c70a61b5a12ed2aba2c4d` / tip `347704a17`, and pushed to the personal fork
only.  Gate evidence remains recorded on that tree and optional tree in the ledger.  PR #503 was answered with the
assessment and closed as folded.

## 261214.015 (r521) -- PR #503 folded: the Windows WDDM all-reduce heuristic's 16-slot LRU and pool-relative byte threshold (block `0002`)

**What landed.**  Contributor PR #503 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) is the follow-up the r479
review comment #7620761426 asked for in `ggml/src/ggml-cuda/allreduce-hip.cu` (`+49/-23`, single file, 100% inside
`#ifdef _WIN32`): the 16-slot `win32_shape_warm` table gains `last_use` and evicts the least-recently-used slot when
full (counted in the `-lv 4` teardown census as `LRU eviction(s)`), instead of permanently degrading unseen shapes to
flush-every-call; and the hardcoded `65536` element threshold becomes `call_bytes <= buf_bytes/4` (`256 KiB` at the
default `GGML_CUDA_AR_MAX_BYTES = 1 MiB`), the same cutoff for F32 activations and scaling across F16/BF16 and
staging sizes.  The init log names the KiB threshold and the 16-slot LRU; nothing changes on Linux or CUDA.  The fold
needed no code correction; the patch body is the submission's unchanged and block `0002`'s message gains an r521
paragraph.

**Assessment and verification here (tree `b626ca2b2ebd`, gfx1201, ROCm 10.2).**  Every checkable claim reproduced:
base `v19-8e821c729-r512` tree `bc285e2d6` -> `1d6a6c9ad` exactly, `+49/-23`, LF-only, sha256
`93b1cf77720888ad321a0637f06ab065941d47365ac76a824a0624e4fbd17520`, and `allreduce-hip.cu` is byte-identical from
r512 through r520 so the patch applies zero-offset at the r520 tree.  The submission's `3-arch compile` claim does not
exercise the changed lines on Linux; the delivery's evidence is the r479 preprocessor instrument plus a Windows-target
parse: both preprocessed passes are byte-identical with file/line pinned (host `bfd25552...`, device `343ef997...`;
raw diff only `__LINE__` in `ggml_abort`/`ggml_cuda_error`), and `clang -D_WIN32 -U__linux__ -fsyntax-only` reads 0
diagnostics from the file.  The contributor's Windows arms remain theirs (2x R9700, Qwen4-35B-A3B Q4_K_M + MTP Q8_0:
flush counts `497/8481` main + `421/719` draft identical to r512, 4 small shapes tracked, 0 LRU evictions, clean greedy
`060f9186146dd16d` == r512).

**Gates (tree `b626ca2b2ebd` / optional tree `65f72b48`).**  `validate-set.sh` **OK** (strict apply/tree, optional
strict apply/tree, rung reconciliation **0 unexplained, 0 new** vs r520, closure **11** = baseline, block syntax
**76** = baseline, credit 0 debt (135 rows), Windows portability 1375 files + inserted lines clean, system-header
closure and tree hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; coherence
`111 chars sha=7e6229b260f6` == r520; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
`gate-optional-build.sh` (gate 47) **PASS** on optional tree `65f72b4839cce74659dc9ea10c2550317b8f269f` (`all`
target, 16/16 shlibs); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6270 paths);
`build-containers.sh --check-module --force` covers all 11 image arches (`gfx1030`..`gfx1201`);
`check-gpu-faults.sh --since "20 minutes ago"` clean.  Gate evidence recorded on trees `b626ca2b2ebd` and
`65f72b48`.

**Re-cut and trees.**  Block `0002` amended (blocks `0003`-`0300` replayed cleanly); optional `0100` re-cut onto the
new default tree (own diff unchanged, only exported commit id / index lines / sha256 moved): sha256
`4e61a7ba497ffd521e4a3960a528f956bc53fdd4ab833cf8c14bfcfc51d9d4c1`, tree
`65f72b4839cce74659dc9ea10c2550317b8f269f` (also cumulative); `release.json` re-derived to
`v19-8e821c729-r521` (deterministic tip `347704a17`, tree `b626ca2b2ebd68cba05c70a61b5a12ed2aba2c4d`).
`DIAGNOSTIC.md` §6 updated for the byte threshold, LRU and census suffix.  The submission's record moved whole to
`archive/work/win32-ar-lru-threshold-r512/` (README, `.AS-SUBMITTED`, RESOLUTION).

Record: `patches/README.md` (261214.015 amendment + block `0002`), `DIAGNOSTIC.md` §6, `INVARIANTS.md` r521,
`CONTRIBUTORS.md` (PR #503), `optional/two-lane-prefill/README.md`, `archive/work/win32-ar-lru-threshold-r512/`.

## 261214.014 (r520) -- the release actions: tag `v19-8e821c729-r520`, delivery push, fork re-cut (tip `b267e7d39`, tree `b6c30a5c0a7d`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r520` (tag object `1905646dd`, pointing at `cf877587`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree `b6c30a5c0a7d336d2c6a229aa6b4c567ff2433c9`, tip `b267e7d39bb0232f6eda0de3333dea4d46845276` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100` tree on the new default is `5782bcf3e45c14acfecc3b3ec6e78d1de6c4e316` (sha256 `e2398385c1106af30861dd23b60d4e4405e960c7f584510b893ce33064064af6`).  The `radiance` watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.013 on the same tree `b6c30a5c0a7d336d2c6a229aa6b4c567ff2433c9` (whole-set `all` build, `validate-set`, `check-shlib-symbols` 16/16, coherence `111 chars sha=7e6229b260f6`, canonical prefill-logit `0.000000 / 100.000 %`, `gate-host-pool` 61/61, `gate-optional-build` gate 47 on tree `5782bcf3e45c`, `check-gen-docs`, `check-windows-paths`, `check-module` covering all 11 arches, GPU-fault scan clean, 3-arch compile and Linux runtime log neutrality), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the push (release cycle rule 3): the re-cut applied all 20 patches strictly at `8e821c729`, matched tree `b6c30a5c0a7d336d2c6a229aa6b4c567ff2433c9` / tip `b267e7d39`, and pushed to the personal fork only.  Gate evidence remains recorded on that tree and optional tree in the ledger.  PR #502 was answered with the assessment and closed as folded.

## 261214.013 (r520) -- PR #502 folded: the host-pool ceiling logs name the ceiling that actually bound (block `0008`)

**What landed.**  Contributor PR #502 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) is the follow-up the r484 review (comment #7653063201) asked for: when the Windows `MOE_HOST_POOL_WIN32_SHM_PCT` ceiling (or its 30 %-of-`MemAvailable` WDDM query-unavailable fallback) is tighter than `MOE_HOST_POOL_RAM_PCT`, the three host-pool scaling log strings in `ggml/src/ggml-cuda/moe-expert-cache.cu` still attributed the proportional scale to `MOE_HOST_POOL_RAM_PCT %d %% of MemAvailable`.  The fold adds `g_pool_ram_cap_src` (`0` = RAM_PCT, `1` = WIN32_SHM_PCT, `2` = WDDM fallback) and `g_pool_ram_cap_win32_pct`, records them where `pool_ram_cap_locked()` overwrites `g_pool_ram_cap`, adds `pool_ram_cap_desc()`, and uses it in `pool_clamp_slots_to_ram()` and both `pool_report_layout_once_locked()` budget strings; `scaled[96]` -> `[144]` and `budget[256]` -> `[320]` so the longer Windows strings cannot truncate (longest Windows description 76 chars, `scaled` line 84, `budget` line 154).  Nothing functional moves: the cap selection and slot arithmetic are untouched.  Folded into block `0008` only -- the rung owning all three functions -- with closure at `11` and block syntax at `76`; no code correction was needed (`+50/-14`, single file, LF-only, sha256 `273438cd0a9c0e1495620190d0a366f178a2d1a4801ec138b64c7f80e30ee333`, every hunk applies with exact context at the r519 block-`0008` rung after the r515 other-slabs term).

**Assessment and verification here (tree `b6c30a5c0a7d`, gfx1201, ROCm 10.2).**  The PR's claims read true.  Unlike r519's `_WIN32`-only change this adds code visible to the Linux compiler (two globals, the helper and the `src == 1|2` branches), so the preprocessor-equality instrument does not apply; the guarantee is that `g_pool_ram_cap_src` is always `0` on non-Windows/non-HIP, and that was measured at runtime: the r519 and r520 builds run the Flash-Next IQ4_NL `-ncmoe 48` pool arm at `MOE_HOST_POOL_RAM_PCT=15 -lv 4` and print the same three scaling lines (clamp, ceil line and the `-lme auto` derived-budget layout line) with timestamp and MemAvailable/planned values normalised -- an empty diff; `MOE_HOST_POOL_WIN32_SHM_PCT` stays inert on Linux.  The 3-arch compile claim reproduces: whole-set `all` build on gfx1201 clean plus single-TU `moe-expert-cache.cu` cross-compiles for `gfx1100` and `gfx1151` `rc=0` with 0 warnings.  The contributor's Windows live arms remain theirs (Windows 11, Qwen4-35B-A3B Q4_K_M `-ncmoe 48`, R9700 gfx1201: `MOE_HOST_POOL_WIN32_SHM_PCT=30` cites the WDDM reservation in the clamp/layout strings on both `-lme auto` and `MOE_HOST_POOL_FRAC=100`, and `MOE_HOST_POOL_RAM_PCT=15` still cites `RAM_PCT 15 % of MemAvailable`); there is no Windows host in this repo's validation set.

**Gates (tree `b6c30a5c0a7d` / optional tree `5782bcf3e45c`).**  `validate-set.sh` **OK** (strict apply/tree, optional strict apply/tree, rung reconciliation **0 unexplained, 0 new**, closure **11** = baseline, block syntax **76** = baseline, credit 0 debt, Windows portability 1375 files + inserted lines clean, system-header closure and tree hygiene OK); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; coherence `111 chars sha=7e6229b260f6` == r519; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` **61/61** (every pool arm `156 chars sha=83d058e8af9c`, the 2-device `tsplit`/`tsplitnosink` pair `147 chars sha=e8e834bc572a`, GPU faults clean); `gate-optional-build.sh` (gate 47) **PASS** on optional tree `5782bcf3e45c` (`all` target, 16/16 shlibs); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6267 paths); `build-containers.sh --check-module` covers all 11 image arches (`gfx1030`..`gfx1201`); `check-gpu-faults.sh --since "20 minutes ago"` clean.  Gate evidence recorded on tree `b6c30a5c0a7d` and optional tree `5782bcf3e45c`.

**Re-cut and trees.**  Block `0008` amended (blocks `0009`-`0300` replayed strictly); optional `0100` re-applied on the new default tree with strict `git am` (own diff unchanged, only exported commit id / `index` lines / sha256 moved) and re-exported: optional sha256 `e2398385c1106af30861dd23b60d4e4405e960c7f584510b893ce33064064af6`, tree `5782bcf3e45c14acfecc3b3ec6e78d1de6c4e316`; `release.json` re-derived to `v19-8e821c729-r520`, deterministic tip `b267e7d39`, tree `b6c30a5c0a7d336d2c6a229aa6b4c567ff2433c9`.  The submission's record moved whole to `archive/work/win32-host-pool-log-wording-r512/` (README, `.AS-SUBMITTED`, RESOLUTION).

Record: `patches/README.md` (261214.013 amendment + block `0008`), `INVARIANTS.md` r520, `CONTRIBUTORS.md` (PR #502), `optional/two-lane-prefill/README.md`, `archive/work/win32-host-pool-log-wording-r512/`.

## 261214.012 (r519) -- the release actions: tag `v19-8e821c729-r519`, delivery push, fork re-cut (tip `bf8ab1b20`, tree `8d5356723bfe`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r519` (tag object `ec3ca3dcc`, pointing at `65e1537c`) on delivery `main`, pushed to `origin`; the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and checked it against `release.json`: tree `8d5356723bfed15a35cb0148486a1fa8856c2ce6`, tip `bf8ab1b2054602a22e7de0a7ca5be246ed44abcd` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same).  The optional `0100` tree on the new default is `a75ea94962fdbd3ea005f63efd4ea348385e4f3a` (sha256 `e03cc15b28ee34abd7f9779b8ce2a60c45e0a16196d225f2e93b163245df5277`).  The `radiance` watcher polls for the tag and builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.011 on the same tree `8d5356723bfed15a35cb0148486a1fa8856c2ce6` (whole-set `all` build, `validate-set`, `check-shlib-symbols` 16/16, coherence `111 chars sha=7e6229b260f6`, canonical prefill-logit `0.000000 / 100.000 %`, `gate-optional-build` gate 47 on tree `a75ea94962fd`, `check-gen-docs`, `check-windows-paths`, `check-module` covering all 11 arches, GPU-fault scan clean, Windows-target syntax and Linux preprocessor neutrality), so the refresh owed the re-cut, the `.tree`/`.tip` equality and the push (release cycle rule 3): the re-cut applied all 20 patches strictly at `8e821c729`, matched tree `8d5356723bfed15a35cb0148486a1fa8856c2ce6` / tip `bf8ab1b20`, and pushed to the personal fork only.  Gate evidence remains recorded on that tree and optional tree in the ledger.  PR #518 was answered with the assessment and closed as folded.

## 261214.011 (r519) -- PR #518 folded: the Windows/hybrid-CPU gather-split cap, idle-worker poll spin and CPU->GPU handoff pause (block `0012`)

**What landed.**  Contributor PR #518 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) closes the Windows/hybrid-CPU thread cliff on `> 16 MiB` pure-gather CPU splits and the CPU -> GPU split handoff contention.  All three mechanisms are strictly `_WIN32`-only (137 added lines, no deletions): `ggml_backend_cpu_graph_n_threads()` caps pure-gather CPU splits (`GET_ROWS`/empty ops only, `> 16 MiB`) at `min(4, max(1, hardware_concurrency()/2))` threads, independently of `GGML_CPU_MOE_OFFLOAD_THREADS`, honouring only `GGML_CPU_GATHER_THREADS` (`0` = uncapped) with a one-shot `-lv 4` census line; secondary workers poll only if they participated in the previous graph (`was_active`), and a paused `n_threads == 1` graph runs without waking the N-1 paused workers while applying `threadpool->prio` and `workers[0].cpumask`; and `ggml_backend_sched_compute_splits()` pauses the CPU threadpool immediately at a CPU -> non-CPU split handoff after both the direct and `callback_eval` branches (`GGML_SCHED_PAUSE_CPU_SPLIT=0` restores the old path; the pause proc is exported under `_WIN32` and resolved through the CPU backend's proc-address table with cached `GGML_ENV_STR`).  The submission's re-cut onto r515 applies zero-offset at r518 and was folded into block `0012` -- the rung that owns the `max_bytes` threshold and the scheduler's `compute_splits` seam, so the export and its caller stay in one rung and closure/syntax stay at `11` / `76`.  No code correction was needed to the submission; all seven prior review items were addressed.

**Verification here (tree `8d5356723bfe`, gfx1201, ROCm 10.2).**  The whole change compiles out on Linux by construction: full-TU preprocessed token streams with all includes and `__LINE__`/`__FILE__` pinned are byte-identical for all three TUs (`ggml-backend.cpp` `4b7c9a0ee257c6fa`, `ggml-cpu.c` `14a8809ab5e37828`, `ggml-cpu.cpp` `840b981b990be859`), and `clang --target=x86_64-w64-windows-gnu -fsyntax-only` over the modified TUs (mingw-w64 headers, C11 / C++17) reads 0 errors and 0 new warnings.  The contributor's Windows arms remain theirs: non-vacuous `> 16 MiB` census on Qwen3.8-27B (`83 902 464 bytes > 16 777 216`, `4 of 24 threads`) and Qwen4-35B-A3B (`33 570 816 bytes`), `GGML_CPU_MOE_OFFLOAD_THREADS=0` decoupling with no MoE warning, KLD vs unmodified r515 `Mean KLD -0.000000 / Same top p 100.000 %`, greedy parity under `--prio 2 --cpu-mask 0xFF --cpu-strict 1`, and the warm speed/jitter tables.  No Linux gate can see a compiled-out branch; coherence and the prefill-logit point are redundancy checks, not evidence about this change.

**Gates (tree `8d5356723bfe` / optional tree `a75ea94962fd`).**  `validate-set.sh` **OK** (strict apply/tree, optional strict apply/tree, rung reconciliation **0 unexplained, 2 new envs**, closure **11** = baseline, block syntax **76** = baseline, Windows portability 1375 files + inserted lines clean, credit 0 debt); whole-set `all` build clean; `check-shlib-symbols.sh` **16/16**; coherence `111 chars sha=7e6229b260f6` == r518; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-optional-build.sh` (gate 47) **PASS** on optional tree `a75ea94962fd` (5 s, all target, 16/16 shlibs); `check-gen-docs.sh` ok; `check-windows-paths.sh` safe (6264 paths); `build-containers.sh --check-module` covers all 11 image arches (`gfx1030`..`gfx1201`); `check-gpu-faults.sh` clean.  Gate evidence recorded on tree `8d5356723bfe` and optional tree `a75ea94962fd`.

**One checker gap fixed in the fold.**  `scripts/check-rung-file-sets.py`'s `RE_ENV` matched only `getenv(...)`, so env vars read through `GGML_ENV_STR` / `GGML_ENV_INT` / `GGML_ENV_FLAG` (the Windows-safe cached form the review required for `GGML_SCHED_PAUSE_CPU_SPLIT`) were not reconciled; the regex now covers all four forms and validation reports both new vars (688 -> 690, 2 new).

**Re-cut and trees.**  Block `0012` amended (blocks `0013`-`0300` replayed strictly), optional `0100` re-applied onto the new default tree with `git am -3` (auto-merge clean, its `ggml-backend.cpp` hunk context moved beside the new pause block) and re-exported: optional sha256 `e03cc15b28ee34abd7f9779b8ce2a60c45e0a16196d225f2e93b163245df5277`, tree `a75ea94962fdbd3ea005f63efd4ea348385e4f3a`; `release.json` re-derived to `v19-8e821c729-r519`, deterministic tip `bf8ab1b20`, tree `8d5356723bfed15a35cb0148486a1fa8856c2ce6`.

Record: `patches/README.md` (261214.011 amendment + block `0012`), `ENVIRONMENT.md` §5, `DIAGNOSTIC.md` §5, `INVARIANTS.md` r519, `CONTRIBUTORS.md` (PR #518), `optional/two-lane-prefill/README.md`, `archive/work/win32-cpu-gather-handoff-r515/`, `scripts/check-rung-file-sets.py`.

## 261214.010 (r518) -- the release actions: tag `v19-8e821c729-r518`, delivery push, fork re-cut (tip `4fe99850a`, tree `cefc98cedebd`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r518` on delivery `main` at `eb77f8bb` (pushed to
`origin`); the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at
`.base` and checked it against `release.json`: tree `cefc98cedebdebd6ed231569df837cb200e7990e`, tip
`4fe99850ab06da738b4356175d6f4e9f062957cb` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads the same).  The optional `0100` tree on the new default is
`2e3b4fb60c30076a5f61309572765d750e444989` (sha256
`d81c1efcf50ec5a6ee8fa9a3a9d329725f33d4f147bde036d37df858f2c61734`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.  PR #505
was answered with the assessment and the two fold corrections, then closed as folded.

**Gates in the refresh.**  The release tree was already built and gated in 261214.009 on the same tree
`cefc98cedebdebd6ed231569df837cb200e7990e` (whole-set `all` build, `validate-set`, `check-shlib-symbols` 16/16,
coherence `111 chars sha=7e6229b260f6`, canonical prefill-logit `0.000000 / 100.000 %`, VMM selftest, gate 18
`gate-kv-window-split` 44/44, `gate-kv-residency --window-only` 19/19, `gate-host-pool` 57/57, gate 47
`gate-optional-build` on tree `2e3b4fb60c30`, `check-gen-docs`, GPU-fault scan clean, gfx1100/gfx1151 cross-compiles
clean), so the refresh owed the re-cut, the `.tree`/`.tip` equality, the optional tree re-check and the push: the
re-cut applied all 20 patches strictly at `8e821c729`, matched tree `cefc98cedebdebd6ed231569df837cb200e7990e` / tip
`4fe99850a`, and pushed to the personal fork only.  Gate evidence remains recorded on that tree in the ledger.

## 261214.009 (r518) -- PR #505 folded: the peer-copy query also answers for live VMM regions (block `0016`)

**What landed.**  Contributor PR #505 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) closes the gap recorded in
r506 item 3 / r511: `ggml_cuda_slab_peer_copy_ok()` scanned only live movable-boundary slabs, so a cross-device
`cudaMemcpyPeerAsync` touching a live `ggml_cuda_vmm_region` VA range (`--kv-window` / `LLAMA_KV_REGION`) asked no
grant question.  The fold adds `ggml_cuda_vmm_region_peer_copy_ok()` (live-region registry + per-mapping
`cuMemSetAccess` grant intersection: owner-only on Windows WDDM/HIP, best-effort peers on Linux; single-atomic
no-region fast path), calls it from the slab query after releasing the slab mutex (all four `cudaMemcpyPeerAsync`
sites covered, no `ggml-cuda.cu` edit), documents the one-shot `-lv 4` census (`DIAGNOSTIC.md` §1.3), and
exercises the live/freed guard in `ggml_cuda_vmm_region_selftest()`.  The whole change is in block `0016` (the r511
peer-copy contract's rung), leaving closure at 11 and block syntax at 76.

**Assessment and corrections.**  The submission's premise and fix read true; it was based on r512 and its
`ggml-cuda-vmm.h` hunk conflicted at r517 only because r515 inserted `ggml_cuda_slab_mapped_bytes_other()` (comment
context).  Two defects were corrected at the fold: (1) `ggml_cuda_vmm_region_create()` pushed the region into
`g_vmm_regions` before storing `g_vmm_region_count`, so a lock-free fast-path reader could see zero while the region
was live -- the count is now published before the push under the mutex; (2) the submission's selftest negative
checks were `_WIN32`-only, leaving the differing check vacuous on Linux -- the fold adds ungranted physical ordinal
`31` (outside `GGML_CUDA_MAX_DEVICES = 16`) src/dst refusals and makes the freed-region unregister check
unconditional.  The contributor's Windows arms (3-arch compile, selftest `0 -> 1`/`1 -> 0` staging lines, deep
`--kv-window` `-sm layer` text match and `-sm tensor` KLD `100.000 %` same top-p / max KLD `0.000059`) are recorded
as theirs; the Linux record is neutrality.

**Re-cut and trees.**  Block `0016` amended with the four-file change (blocks `0017`/`0018`/`0300` replayed), optional
`0100` re-cut on the new default tree (sha256 `d81c1efc...`, tree `2e3b4fb60c30076a5f61309572765d750e444989`),
`release.json` re-derived to `v19-8e821c729-r518`, tip `4fe99850a`, tree
`cefc98cedebdebd6ed231569df837cb200e7990e`.

**Gates (tree `cefc98cedebd`, gfx1201, ROCm 10.2).**  `validate-set.sh` **OK** (strict apply/tree, optional strict
apply/tree `2e3b4fb60`, rung reconciliation **0 unexplained** vs r517, closure **11** = baseline, block syntax **76**
= baseline, credit 0 debt); whole-set `all` build clean and `check-shlib-symbols` **16/16**; coherence **111 chars
sha=7e6229b260f6** == r517; `gate-prefill-logits` **0.000000 / 100.000 %**; VMM selftest PASS with the new checks
firing (`granted 0x1, needed 0x80000001` on 1 device, `granted 0x3` on 2 devices); `gate-kv-residency.sh
--window-only` **PASS 19/19** (`wref == wres == wspill be904e86f248`, 16 flips, 64 MiB host-backed; run with
`SELFTEST_HOLD_VACUOUS_ARCHS="gfx1151 gfx1201"` because the quarantine-hold control is inert on gfx1201 + ROCm 10.2
-- confirmed on the pre-change r419 build too, a pre-existing gate-environment fact, gate script unchanged);
`gate-kv-window-split.sh` **PASS 44/44** (`win3 == ref3 057ea27b1009`, `win2 == ref2 7a7430617465`, uneven/MTP/1M/fit
arms all pass); `gate-host-pool.sh` **57/57**; `gate-optional-build.sh` (gate 47) **PASS** on tree
`2e3b4fb60c30`; `check-gen-docs.sh` ok; `check-gpu-faults.sh` clean; gfx1100/gfx1151 cross-compiles of the changed
TUs clean (0 warnings).  Gate evidence recorded on tree `cefc98cedebd` and optional tree `2e3b4fb60c30`.

Record: `patches/README.md` (261214.009 amendment + block `0016`), `DIAGNOSTIC.md` §1.3, `INVARIANTS.md` r518,
`CONTRIBUTORS.md` (PR #505), `optional/two-lane-prefill/README.md`,
`archive/work/win32-vmm-region-peer-copy-r512/`.

## 261214.008 (r517) -- the release actions: tag `v19-8e821c729-r517`, delivery push, fork re-cut (tip `73cf3bf6e`, tree `8447a023`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r517` on delivery `main` at `0df46df0` (pushed to `origin`);
the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push --yes` re-cut it at `.base` and
checked it against `release.json`: tree `8447a0230d2f99b8237ead959406c9b6977eec86`, tip
`73cf3bf6ecbfa749bbb351f27f1792922a1a62a3` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads the same).  The optional `0100` tree on the new default is `da1161c8ff77ddd017ec4ddfce1bb0dcafc22232` (sha256
`c1eb4aa7efaa6fcb96d55ff8ff29de027c54d59659b716aaf8b8d725053a0069`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  The release tree was already built and gated in 261214.007 on the same tree
`8447a0230d2f99b8237ead959406c9b6977eec86` (whole-set `all` build, `validate-set`, `check-shlib-symbols` 16/16,
coherence `111 chars sha=7e6229b260f6`, canonical prefill-logit `0.000000 / 100.000 %`, `test-backend-ops`
`MUL_MAT -p type_a=q8_0` 127/127, `gate-mmb-i8` 13/13, `gate-mmb-fp8` PASS, `check-gen-docs`, optional build gate 47
on tree `da1161c8f`, GPU-fault scan clean, `build-containers.sh --check-module` covering every image arch), so the
refresh owed the re-cut, the `.tree`/`.tip` equality and the push (release cycle rule 3): `fork-refresh.sh --push`
re-applied all 20 patches strictly at `8e821c729`, matched tree `8447a0230d2f99b8237ead959406c9b6977eec86` / tip
`73cf3bf6e`, and pushed to the personal fork only.  Gate evidence remains recorded on that tree in the ledger.

## 261214.007 (r517) -- PR #501 folded: the RDNA4 exact per-32 Q8_1 x Q8_0 INT8-WMMA dense prefill becomes the DEFAULT (block `0006`)

**What landed.**  Contributor PR #501 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) adds a native RDNA4
exact per-32 `Q8_1 x Q8_0` INT8-WMMA dense GEMM and fused dense `gate+up+SwiGLU` tile to `ggml/src/ggml-cuda/mmb.cu`
(+648 / −5, block `0006` only; the r511/r516 blob `971085507` is unchanged at that rung, and the PR patch applies
strictly to the r516 file).  It reads the native 68-byte `block_q8_0` pairs directly into bank-conflict-free
`LD = 72` LDS (zero rotation, zero weight-staging buffer), uses `J_MAJOR` `wmma(A, B)` scale reuse and the per-graph
cached exact MMQ D4 per-32 activation quantizer, and accumulates exact per-32 integer products with
`fmaf((float) iacc * dA, dB, acc)`.  **Default ON on RDNA4** (`GGML_CUDA_MMB_Q80_I8=0` restores stock MMQ;
`GGML_CUDA_MMB_Q80_I8_GLU=0` stops only the fused lane; `GGML_CUDA_MMB_Q80_I8_MIN_T=128`), subordinate to
`GGML_CUDA_MMB=0` and to the opt-in `MMB_I8=1` / `MMB_FP8=1` arms.  The fold adds three `test-backend-ops`
`MUL_MAT` Q8_0 cases in block `0006` that reach the arm including partial M/T/K tiles.

**Assessment of the submission, all on this box (gfx1201, 3x R9700, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`).**  Every
checkable claim reproduced; no code correction was needed to the submitted patch.

* Strict apply at the block `0006` rung; block `0006` amended with the payload, the three op cases and a message
  paragraph; blocks `0007`-`0300` replayed strictly; new tip tree `8447a0230d2f99b8237ead959406c9b6977eec86` is
  exactly r516's tree plus the PR's `mmb.cu` (+648 / −5) and the three tests (+5 lines).
* Canonical prefill-logit gate (`Qwen3.8-27B Q8_0`, base recorded from r516): **mean KLD 0.000000 / same-top-p
  100.000 %** (their Windows arm reported max KLD `0.000054` / `99.961 %` top-p — split-K reduction order).
* Greedy text (`scripts/extract-generated.py`, no `-lv`): coherence `Qwen3.5-4B Q8_0` **111 chars sha=7e6229b260f6**
  (identical to r516); 27B prose 5,298 tokens, `-n 32 --top-k 1`, default / `Q80_I8=0` / `Q80_I8_GLU=0` / `MMB=0`
  one hash **153 chars sha=d03d0bc727a8**; 308-token prose same four arms **86 chars sha=58be9129f5c4**.
* `test-backend-ops test -o MUL_MAT -p 'type_a=q8_0'`: **127/127** (the old run's cases never reached the path:
  census `gemms=0`; the three folded cases read `gemms=3 dense=3` and cover `m=193,n=257,k=320` partial tiles,
  `m=128,n=128,k=64` minimum and `m=300,n=500,k=512`).
* Census/kill-switch matrix (308-token prompt, `GGML_CUDA_MMB_LOG=1 -lv 4`): default `gemms=397 dense=271
  glu_pairs=63 act_cvt=254 act_hit=80 fallback=96(m_lt_128=96)`; `GLU=0` `dense=397 glu_pairs=0 glu=0`; `MMB=0`
  `gemms=0 mmb_off=304`; `Q80_I8=0` silent; `I8=1` / `FP8=1` emit their own `MMB_I8_CENSUS` / `MMB_FP8_CENSUS`
  (`gemms=397`) and win over q80 (both -> I8).
* Speed (`llama-bench -ngl 99 -fa 1 -b 2048 -ub 2048 -r 3`): 1 device pp128/pp256/pp512/pp2048/pp4096
  **+28.2 / +12.8 / +8.3 / +7.9 / +7.7 %**, tg32 flat (20.48 vs 20.49); 2 devices `-sm tensor` pp2048/pp4096
  **+9.5 / +9.0 %**; 3 devices `-sm tensor` **+8.1 / +7.5 %**.
* gfx1100 / gfx1151 single-TU cross-compiles of `mmb.cu`: `rc=0`, **0 warnings**.  Runtime inert on both:
  `halo` (gfx1151, Qwen3.5-4B Q8_0 prose) default == `Q80_I8=0` (`108 chars sha=b2db551df1f9`), no q80 census;
  `fingon` (gfx1100, Qwen3.5-9B Q8_0 coherence) default == kill switch (`116 chars sha=0fcee4c7c9cb`), no q80 census
  (the generic non-RDNA4 MMB dense path still serves Q8_0 there).
* **One gate adjustment found by the fold**: `scripts/gate-mmb-fp8.sh` hashed an `FP8=0 MMB_LOG=1` arm as a text
  arm; with the new default-on arm emitting its raw `MMB_Q80_CENSUS` teardown line under `MMB_LOG=1`, that line
  landed inside the extracted text span (329 vs 108 chars).  The gate now runs the `FP8=0` text identity arm and
  the `MMB_LOG=1` census arm **separately** (AGENTS.md Verify: hash and census are two runs); the gate passes.

**The fold.**  Chain re-cut at `~/llama.cpp` (amended block `0006` + strict replay `0007`-`0300`), optional `0100`
re-cut on the new default (sha256 `c1eb4aa7efaa6fcb96d55ff8ff29de027c54d59659b716aaf8b8d725053a0069`, tree
`da1161c8ff77ddd017ec4ddfce1bb0dcafc22232`), `release.json` re-derived (derived tip `73cf3bf6e`, tree
`8447a0230d2f99b8237ead959406c9b6977eec86`); `v19-8e821c729-r517`.  Docs: `patches/README.md` (261214.007
amendment + block `0006`), `DIAGNOSTIC.md` §10.6, `ENVIRONMENT.md` §10.5, `INVARIANTS.md` r517, `CONTRIBUTORS.md`
(PR #501), `benchmarks/2026-12-14-pr501-q80-i8-dense.md`, `scripts/README.md` (the `gate-mmb-fp8` two-run note),
`optional/two-lane-prefill/README.md`, and the archived campaign in `archive/work/rdna4-q80-exact-i8-dense-r511/`.

**Gates (tree `8447a0230d`, gfx1201, ROCm 10.2).**  `validate-set.sh` **OK** (strict apply/tree, optional strict
apply/tree `da1161c8f`, rung reconciliation **0 unexplained, 3 new envs**, closure **11** = baseline, block syntax
**76** = baseline, Windows portability 1375 files, credit 0 debt); `gate-optional-build.sh` (gate 47) **PASS** on
tree `da1161c8f` (all target, 16/16 shlibs); whole-set `all` build clean; `check-shlib-symbols` **16/16**;
coherence `111 chars sha=7e6229b260f6` = r516; canonical prefill-logits **0.000000 / 100.000 %**; `test-backend-ops
MUL_MAT -p type_a=q8_0` **127/127**; `gate-mmb-i8.sh --skip-kld --no-faults` **13 passed / 0 failed**;
`gate-mmb-fp8.sh --skip-kld --no-faults` **PASS** (after the two-run fix); `check-gen-docs.sh` ok;
`check-gpu-faults.sh --since '4 hours ago'` clean; `build-containers.sh --check-module` covers every image arch.
Gate evidence recorded on tree `8447a0230d` (`validate-set`, `check-shlib-symbols`, `coherence`,
`gate-prefill-logits`, `test-backend-ops-mul-mat-q8`, `gate-mmb-i8`, `gate-mmb-fp8`, `check-gen-docs`) and on
optional tree `da1161c8f` (`gate-optional-build`).

Record: `patches/README.md` (261214.007 amendment, block `0006`), `DIAGNOSTIC.md` §10.6, `ENVIRONMENT.md` §10.5,
`INVARIANTS.md` r517, `CONTRIBUTORS.md` (PR #501), `benchmarks/2026-12-14-pr501-q80-i8-dense.md`,
`archive/work/rdna4-q80-exact-i8-dense-r511/`.

## 261214.006 (r516) -- the release actions: tag `v19-8e821c729-r516`, delivery push, fork re-cut (tip `3ff0c4859`, tree `c15d4453`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r516` on delivery `main` at `e5658e00` (pushed to `origin`);
the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --push` re-cut it at `.base` and checked
it against `release.json`: tree `c15d44534190f2fa29e979a7a703a8178c8df771`, tip
`3ff0c485969abc48caa4e67268f5dff050f0d409` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads the same).  The optional `0100` tree on the new default is `58595f8ea03f39660b291f5c098892324490e1bc` (sha256
`292a636d16014c20efa7873d988c74849f990a13d01c18e8fbd3ab318f059b17`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  `fork-refresh.sh --build --gates` PASS on the same tree: shared-library symbols 16/16,
coherence (`Qwen3.5-4B-Q8_0`, seed 42, `111 chars sha=7e6229b260f6`, identical to the r515 build), prefill logits
mean KLD `0.000000` / same-top-p `100.000 %` against the recorded 27B Q8_0 base.  The full r516 promotion gate set
and PR #499 assessment are in `261214.005` above; gate evidence is recorded on tree
`c15d44534190f2fa29e979a7a703a8178c8df771` (`validate-set`, `check-shlib-symbols`, `coherence`, `gate-prefill-logits`,
`test-backend-ops-mul-mat-id`, `test-logits-width-probe`, `mtp-4axis`) and on optional tree `58595f8ea`
(`gate-optional-build`).

## 261214.005 (r516) -- PR #499 folded: the routed-expert IQ/Q2_0 exact INT8-WMMA path becomes the DEFAULT (block `0006`)

**What landed.**  Contributor PR #499 (`@zhq445078388`, register form in `CONTRIBUTORS.md`) adds an exact-integer
`Q8_1 x {IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q2_0}` RDNA4 INT8-WMMA routed-expert path to
`ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` (+1339 / −73, block `0006` only; the file blob is unchanged since r511, so no
other block's hunk moved).  It keeps MMQ's exact Q8_1 activation quantization, exact integer grid/table decode and
MMQ's scale-accumulation order `acc += ((float) iacc * ws) * yda`, with a fused gate+up+SwiGLU and J=32/J=64 tiles.
**Default ON** (`GGML_CUDA_MOE_KQ_I8_IQ=0` restores stock MMQ; `GGML_CUDA_MOE_KQ_F16_IQ=1` still takes precedence and
selects the r505 opt-in FP16 IQ arm; `GGML_CUDA_MOE_KQ_F16=0` remains the master kill switch).  The existing
`f16`/`f16_declined`/`f16_glu` census counters cover the path too.

**Assessment of the submission, all on this box (gfx1201, 3x R9700, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`).**  Every
checkable claim reproduced; **no correction was needed to the patch**.

* Strict apply to the r515 file blob clean; tree c15d44534190f2fa29e979a7a703a8178c8df771 (identical to the submitted
  patch's tree on the r515 default).
* Prefill-logit A/B against `GGML_CUDA_MOE_KQ_I8_IQ=0` on `Qwen3.8-Flash-Next GSQ-RCO-IQ3_S` (3 devices `-sm layer`):
  **mean KLD 0.000000 / same-top-p 100.000 %** at J=32 (`-c 512 --chunks 4 --ub 2048`) and **-0.000000 / 100.000 %**
  at J=64 (`-c 2048 --chunks 2 --ub 2048`), max KLD `0.000049` (their `0.000048` reproduces; the per-layer
  `max_abs=0` probe itself was not supplied as a tool and was not re-run).
* One greedy hash across default / `I8_IQ=0` / `F16_J64=0` / `F16_GLU=0` / `F16=0`: `169 chars sha=f92f706b58d8`
  (5,246-token prose prompt, `-c 8192 -b 2048 -ub 2048 -n 32`).  Census non-vacuous: `f16=94 f16_glu=47` over 3
  devices default vs `f16=0 f16_declined=94` with `I8_IQ=0`.
* `test-backend-ops -o MUL_MAT_ID` over all six IQ/Q2_0 layouts: **255/255**; `test-logits-width-probe RS=0` on the
  IQ3_S model: PASS (flat + 256-cell boundary, worst maxdiff 0) with hashes identical to `I8_IQ=0`.
* Speed (`llama-bench -ngl 99 -sm layer -fa 1 -b 2048 -p 4096 -n 64 -r 3`): pp4096 **1614.32 -> 2011.18 t/s
  (+24.6 %) at `-ub 512`** and **2298.89 -> 2521.90 t/s (+9.7 %) at `-ub 2048`**, tg64 flat (54.72 vs 54.49 /
  54.39 vs 54.12).  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on the IQ3_S file: default >= `I8_IQ=0` at
  B=1/4/8.
* MTP four-axis (Flash-Next IQ3_S + its shared MTP head, 3 devices `-sm layer`, `-n 3000`, f16 KV, f16 prompts
  R/P/C/K): `none == draft-mtp` text on all four axes (`3962b4f798ae`, `e011d2ba2eab`, `5643cd6d6d91`,
  `a87c4318b649`); draft acceptance `0.390 / 0.650 / 0.774 / 0.949`; MTP 71.1 / 102.1 / 122.4 / 148.0 t/s vs plain
  54.5 / 53.7 / 54.5 / 55.4.  This closes the r505 "still owed for anyone promoting the IQ arm to a default" note.
* gfx1100 / gfx1151 single-TU cross-compiles of `mmq-moe-kq-f16.cu`: `rc=0`, **0 warnings**; new kernel bodies are
  `AMD_WMMA_AVAILABLE && RDNA4`-guarded and the caller's RDNA4 gate keeps the path off there.

**The fold.**  Block chain re-cut at `~/llama.cpp` (amend block `0006` + replay `0007`-`0300`; tip tree unchanged vs
the submission on r515), optional `0100` re-cut on the new default (sha256
`292a636d16014c20efa7873d988c74849f990a13d01c18e8fbd3ab318f059b17`, tree `58595f8ea03f39660b291f5c098892324490e1bc`),
`release.json` re-derived: tip `3ff0c4859`, tree `c15d44534190f2fa29e979a7a703a8178c8df771`, optional tree
`58595f8ea03f39660b291f5c098892324490e1bc`; `v19-8e821c729-r516`.  Docs: `patches/README.md` (261214.005 amendment
+ block `0006`), `DIAGNOSTIC.md` §53 (`GGML_CUDA_MOE_KQ_I8_IQ`), `ENVIRONMENT.md` §53, `INVARIANTS.md` r516,
`CONTRIBUTORS.md` (PR #499), `benchmarks/2026-12-14-pr499-iq-moe-i8.md`, and the archived campaign in
`archive/work/rdna4-iq-moe-i8-exact-r511/`.

**Gates (tree `c15d445341`, gfx1201, ROCm 10.2).**  `validate-set.sh` **OK** (strict apply/tree, optional strict
apply/tree, Windows portability 1375 files, credit 0 debt, rung reconciliation **0 unexplained** vs r515 / 1 new env,
closure **11** = baseline, block syntax **76** = baseline, tree hygiene); `gate-optional-build.sh` (gate 47)
**PASS** on tree `58595f8ea` (all target, 16/16 shlibs); `fork-refresh.sh --build --gates` **PASS** (whole-set `all`
build, `check-shlib-symbols` 16/16, coherence `Qwen3.5-4B Q8_0` `111 chars sha=7e6229b260f6` identical to r515,
canonical prefill-logits **0.000000 / 100.000 %** against the recorded 27B Q8_0 base); GPU journal clean since the
run window (`check-gpu-faults.sh --since "2 hours ago"`).  Gate evidence recorded on tree `c15d445341`
(`validate-set`, `check-shlib-symbols`, `coherence`, `gate-prefill-logits`, `test-backend-ops-mul-mat-id`,
`test-logits-width-probe`, `mtp-4axis`) and on optional tree `58595f8ea` (`gate-optional-build`).

Record: `patches/README.md` (261214.005 amendment, block `0006`), `DIAGNOSTIC.md` §53, `ENVIRONMENT.md` §53,
`INVARIANTS.md` r516, `CONTRIBUTORS.md` (PR #499), `benchmarks/2026-12-14-pr499-iq-moe-i8.md`,
`archive/work/rdna4-iq-moe-i8-exact-r511/`.

## 261214.004 (r515) -- the release actions: tag `v19-8e821c729-r515`, delivery push, fork re-cut (tip `86bc68a30`, tree `392cda2c`), images left to the worker

**What was published.**  The annotated tag `v19-8e821c729-r515` on delivery `main` at `fccafd8d` (pushed to
`origin`); the fork's `rdna-boosts` branch force-pushed after `scripts/fork-refresh.sh --build --gates --push`
re-cut it at `.base` and checked it against `release.json`: tree `392cda2ce714d90426ba522d4df1856223cc1d7c`,
tip `86bc68a30b4d587ebdef7529766aa7275fa2981d` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` reads the same).  The optional `0100` tree on the new default is
`2339889df03494eff08882e6c1bb935250de0fdd` (sha256
`5488d1d612addbd4c61a8d6f282315a0504572eae7f31802e98bd84b907ad5be`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; `scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  `fork-refresh.sh --build --gates` PASS: shared-library symbols 16/16, coherence
(`Qwen3.5-4B-Q8_0`, seed 42, `111 chars sha=7e6229b260f6`, identical to the r514 build), prefill logits mean KLD
`0.000000` / same-top-p `100.000 %` against the recorded 27B Q8_0 base.  The full r515 promotion gate set, the fold
correction and the contributor's Windows arms are in `261214.003` below; gate evidence is recorded on tree
`392cda2ce714d90426ba522d4df1856223cc1d7c` (`validate-set`, `check-shlib-symbols`, `gate-prefill-logits`,
`gate-state-pipe`, `coherence`) and on optional tree `2339889df` (`gate-optional-build`).

## 261214.003 (r515) -- PR #500 folded: shared async-copy device selection and the Windows WDDM per-GPU VMM slab budget (blocks `0001` + `0008` + `0012` + `0016`)

**What landed.**  Contributor PR #500 (`@zhq445078388`, PR #498's follow-up; register form in `CONTRIBUTORS.md`)
closes both `-sm tensor` + `GGML_CUDA_SLAB=1` blockers recorded in r511: (a) the shared async copy paths --
`ggml_backend_cuda_get_tensor_async()` (the 2-D `n_copies <= 1` delegation target), `ggml_backend_cuda_set_tensor_async()`
and `ggml_backend_cuda_cpy_tensor_async_impl()`'s same-physical / same-backend D2D branches -- never selected the
owning device before `cudaMemcpyAsync`, so an owner-only WDDM VMM slab copied while another device was current
access-violated (`0xC0000005`); (b) the contributor's direct `amdhip64_7.dll` probe shows `hipMemCreate(S)` costs 1x S
commit and `hipMemMap(S)` another 1x S commit plus 1x S physical host RAM (and 1x S non-local aperture), so on
Windows WDDM the slab is capped per GPU at the remaining devices' fair share of `min(35% TotalPhys - mapped_so_far,
(avail_commit - 4 GiB)/2, avail_phys - 4 GiB)` (block `0012`), `ggml_cuda_slab_mapped_bytes_other()` is added to the
pinned-pool WDDM clamp (blocks `0001` + `0008`), and `GGML_CUDA_SLAB` stays default `0` there with the rationale
updated from the stale `hipMemSetAccess` note to the measured `hipMemMap` cost.  Hunk placement by owning line:
`0001` the slab's `<windows.h>` include/comment/`ggml_cuda_slab_mapped_bytes_other()` + `ggml-cuda-vmm.h` prototype,
`0008` the `pool_ram_cap_locked()` other-slabs term, `0012` the WDDM cap in `ggml_cuda_slab_init_locked()`, `0016`
the four shared `ggml_cuda_set_device()` sites.

**Assessment and correction.**  Every checkable claim reproduced or read true against the r514 tree (the three
missing `set_device` sites, the `get_tensor_2d_async` `n_copies <= 1` delegation, the 2-D twins' existing
set_device, and a clean zero-offset apply to the tip).  One defect was corrected at the fold: the submission passed a
raw `cudaGetDevice()` runtime ordinal to `ggml_cuda_slab_mapped_bytes_other(exclude_device)`, which compares against
the logical `g_slabs[]` index -- r401's per-arch filter renumbers them (the same logical/physical class r511 fixed),
so the fold uses `ggml_cuda_get_device()`, the table-position translator.  The contributor's Windows arms (the
accounting probe, symmetric 11.06 GiB slabs on `-sm tensor`, byte-identical 35B-A3B and Flash-Next IQ3_S greedy
hashes `SLAB=0` vs `SLAB=1`, 3-arch compile of the changed TUs) are recorded as theirs; the shared code is neutral
here.

**Re-cut and trees.**  Blocks `0001`/`0008`/`0012`/`0016` amended, blocks `0002`-`0007`/`0009`-`0011`/`0013`-`0015`/
`0017`/`0018`/`0300` replayed (their deltas are byte-identical to r514); optional `0100` re-cut on the new default
tree (diff unchanged, sha256 `5488d1d612addbd4c61a8d6f282315a0504572eae7f31802e98bd84b907ad5be`, tree
`2339889df03494eff08882e6c1bb935250de0fdd`).  Canonical derived tip `86bc68a30b4d587ebdef7529766aa7275fa2981d`,
tree `392cda2ce714d90426ba522d4df1856223cc1d7c`; the record moved whole to
`archive/work/win32-slab-smtensor-r511/`.

**Gates on this box (gfx1201, ROCm 10.2).**  `validate-set.sh` **OK** (strict apply and tree match, optional strict
apply/tree, Windows portability 1375 files, credit, rung reconciliation **0 unexplained** vs r514, closure **11** =
baseline, block syntax **76** = baseline, tree hygiene); `gate-optional-build.sh` (gate 47) **PASS** (tree
`2339889df`, all target, 16/16 shlibs, 402 s); whole-set `all` build at the tip (clean warnings) and
`check-shlib-symbols.sh` **16/16**; coherence byte-identical to the r514 build on Qwen3.5-4B Q8_0 (`111 chars
sha=7e6229b260f6`) and 9B Q8_0 (`280 chars sha=e695eadd5e3e`); `gate-prefill-logits.sh` **PASS mean KLD 0.000000 /
same-top-p 100.000 %** against the recorded base; `gate-state-pipe.sh` **PASS** (pipe/copy0/pipe1/read1/sync all
5/5 restored byte-identical, save+load 0.38x the sync arm, GPU journal clean).

Record: `patches/README.md` (261214.003 amendments, blocks `0001`/`0008`/`0012`/`0016`), `DIAGNOSTIC.md` §1.3,
`INVARIANTS.md` r515, `CONTRIBUTORS.md` (PR #500), `optional/two-lane-prefill/README.md`,
`archive/work/win32-slab-smtensor-r511/`.

## 261214.002 (r514) -- the release actions: tag `v19-8e821c729-r514`, delivery push, fork re-cut (tip `f6f242392`, tree `d1e989c0`), images owed to the radiance worker

**What was published.**  Delivery `main` at `fbb2d204` with the annotated tag `v19-8e821c729-r514` (pushed to
`origin`); the fork's `rdna-boosts` branch force-pushed after a re-cut at `.base` with `scripts/fork-refresh.sh
--build --gates --push` and checked against `release.json`: tree `d1e989c0195902a39b6f78ebe840dc00d5a181e0`, tip
`f6f242392ba4d7b2a0b5a67b1283a201f4d1949c`, `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`
reads the same.  The optional `0100` tree on the new default is `d7190440ac0e914e6aa83d5d9266f7d230bc00e6` (sha256
`735785ccf25aa384ff2f253fccdd8cd23ab94f49dc55287ecea25566af06e15a`).  The `radiance` watcher polls for the tag and
builds the ROCm 10.2 images off-host; its last poll before the push was 09:30 (`up to date (r513)`), so
`scripts/build-containers.sh --verify-only` is owed once it reports.

**Gates in the refresh.**  `fork-refresh.sh --build --gates` PASS: shared-library symbols 16/16, coherence
(`Qwen3.5-9B-Q8_0`, seed 42, 116 chars `0fcee4c7c9cb`, identical to the r513 build), prefill logits mean KLD
`0.000000` / same-top-p `100.000 %` against the base recorded from r513 at the canonical 27B Q4_K_M point (the
recorded base is `~/.cache/rdna-boosts/gates/prefill-logit-gfx1100-Qwen3.8-27B-UD-Q4_K_M-rocm-10.2.0-gfx1100.kld`,
PPL 5.9311).  The full r514 promotion gate set and measurements are in `261214.001` below.  The release tag's
commit carries the r514 patch set, `release.json`, the docs/credit/archive/benchmark records and the amended
`scripts/gate-hc-fusions.sh`; this entry is the post-tag release record, as at r513.

## 261214.001 (r514) -- PR #516 folded: the Q6_K hc-up fused mixer (a documented numeric arm) and the RDNA3_0 dense Q6_K short-K mmvq block (bit-identical), in blocks `0003` + `0010` + `0012`

**What landed.**  Contributor PR #516 (`@briansp2020`, register form -- `CONTRIBUTORS.md`) adds two independent
commits for Qwen4-35B-A3B `UD-IQ4_XS`, whose `hc_attn_up` / `hc_ffn_up` are Q6_K (256 x 8192) beside a Q8_0
`hc_*_down_inject`, so the fused hc mixer (Q8_0/BF16 up only) was taking the unfused chain for every mixer.

* **block `0003` -- bit-identical.**  RDNA3_0 dense Q6_K with `K <= 512` takes the already-instantiated 1-warp
  `small_m` mmvq block (`mmvq_rdna3_0_q6k_short_k`).  At that K a Q6_K row is at most two super-blocks, so the
  8-warp ksplit block leaves warps 1..7 idle (K=256: lanes 0..15; K=512: lanes 0..31) and they only added `+0.0f`.
  Kill switch `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0`.
* **blocks `0010` + `0012` -- a numeric arm.**  `hc_mix_up_collapse_q8_rows8` gains a `Q6K` template arm
  (`vec_dot_q6_K_q8_1_vdr2` for items 4g + p, the 1-warp mmvq butterfly); `build_hc_mix` admits the pair at low rank
  256 when both hc weights are in a non-host buffer and `w_up` is contiguous at the shape.  The shared op
  constructor (`ggml.c`), `supports_op`, the CUDA op, the **CPU Q6_K-up reference** (`ggml-cpu/ops.cpp`) and the
  combine+mix matcher all carry the same rank-256 predicate.  `LLAMA_HC_MIX_Q6K=0` keeps the chain.

**Corrections at the fold.**  The PR relaxed the shared `ggml_hc_mix` constructor without teaching the CPU
reference the pair, so any CPU fallback would abort; the fold adds the CPU branch (`to_float` per Q6_K block) and
the `test-backend-ops` `HC_MIX` / `HC_COMBINE_MIX` Q6_K-up oracle at nt = 1..8 (`wup_type` on the two test
structs).  The combine+mix matcher and `supports_op` are tightened to the kernel's rank-256 shape, `build_hc_mix`
checks `nb[1] == ggml_row_size(Q6_K, 256)` and `ne[1] == hc_dim`, and the `hc up:` census gains `w_up=<type>` at the
END of its line so the existing `gate-hc-fusions.sh` parsers keep matching.  `gate-hc-fusions.sh` learns the
Q6_K-up class: `census` requires a `w_up=q6_K` line and `census_off` stands down with `LLAMA_HC_MIX_Q6K=0` (the
Q6_K arm has no `UP_PRELOAD` path; UD-IQ4_XS's Q8_0 `output_hc_up` head still prints).

**Measured on the real model (`UD-IQ4_XS`)**, base r513 vs PR default, arms = stock / PR default / 0001-only
(`LLAMA_HC_MIX_Q6K=0`) / both off -- details in `benchmarks/2026-12-14-hc-mix-q6k-up.md` and
`archive/work/hc-mix-q6k-r512/`:

| arch | KLD (ub = 8) / same-top-p | PPL stock -> fused | width probe W=1..8 | tg128 stock -> fused (0001-only) |
|---|---|---|---|---|
| gfx1201 (RDNA4) | 0.022543 / 93.817 % | 7.1738 -> 7.2054 | PASS 0 | 94.17 -> 119.13 (+27 %) (94.10) |
| gfx1100 (RDNA3_0) | 0.023572 / 93.836 % | 7.2054 -> 7.1888 | PASS 0 | 102.94 -> 146.31 (+42 %) (112.84) |
| gfx1151 (RDNA3_5) | 0.023945 / 93.824 % | 7.1932 -> 7.1863 | PASS 0 with `GGML_CUDA_MMQ_FEW_WMMA=0` | 55.26 -> 60.99 (+10 %) (55.25) |

0001-only reads **-0.000000 / 100.000 %** on all three and is byte-identical to stock in the width probe and the
256-token greedy text; the Qwen3.6-35B-A3B `UD-IQ3_S` K=512 control (its dense `ffn_down_shexp` is Q6_K) reads one
probe hash base == PR default == `Q6K_SHORT_K=0`.  On gfx1151 the unpinned width probe fails on the **stock r513**
build too (W 1-2 / 3-5 / 6-8 regimes) -- D112's RDNA3_5-only few-row MMQ WMMA exception (`DIAGNOSTIC.md` §34), not
this change; with the pin base == 0001-only and PR default differs only by the fused mixer.  The fused mixer is
**its own arithmetic**, the same class as the shipped Q8_0 mixer (0.0226 / 93.9 % vs its chain on UD-Q4_K_XL): the
ub <= 8 point on the Q6_K-hc class is re-baselined from r513 (maintainer's decision, 2026-12-14), the canonical
dense-27B prefill point and prefill at ub > 8 stay exact chain (`DIAGNOSTIC.md` §59, `GREEDY-PURITY.md` §123,
`INVARIANTS.md` r514).

**Gates on this box (gfx1100, tip tree `d1e989c0195902a39b6f78ebe840dc00d5a181e0`, derived tip `f6f242392`).**
`scripts/validate-set.sh` **OK** (checksums, strict apply on a fresh tarball, optional 0100 re-cut and tree
`d7190440ac0e914e6aa83d5d9266f7d230bc00e6`, Windows portability, credit 0 debt, rung reconciliation 0 unexplained,
system headers, tree hygiene, block closure 11 = baseline within ratchet, block syntax 76 = baseline); `check-credit`
and `check-rung-file-sets` OK; the whole-set `all` build at the tip (1 m 52 s cold-delta, warnings clean);
`test-backend-ops -o HC_MIX` **62/62**, `-o HC_COMBINE_MIX` **23/23**, `-o HC_COMBINE` **20/20** (with and without
`GGML_CUDA_HC_MIX_PIPE=0` for the Q6_K cases); `gate-hc-fusions.sh` on UD-IQ4_XS **PASS** (true chain 491 chars
`4917e775f314`; `comb_op`/`both_ops`/`cuda_fuse_off`/`defaults` all graded; `census` and `census_off` ok; pipe
`1 2 1 256 1 1`; no GPU fault); `gate-prefill-logits.sh` **PASS 0.000000 / 100.000 %** (base recorded from r513 at
the canonical 27B Q4_K_M point); coherence `Qwen3.5-9B-Q8_0` 116 chars `0fcee4c7c9cb` identical r513 vs r514;
`check-offline-tests.sh` **PASS** (4 environment-exempt); `gate-optional-build.sh` (gate 47) **PASS** (tree
`d7190440ac0e914e6aa83d5d9266f7d230bc00e6`, all target, 16/16 shlibs); `check-shlib-symbols.sh` 16/16;
`check-gpu-faults.sh` clean.  Final-build KLD re-check reproduces 0.023572 / 93.836 % (default) and
-0.000000 / 100.000 % (0001-only).

Record: `patches/README.md` (261214.001 amendment + blocks `0003`/`0010`/`0012`), `DIAGNOSTIC.md` §59,
`ENVIRONMENT.md` §59, `GREEDY-PURITY.md` §123, `INVARIANTS.md` r514, `CONTRIBUTORS.md`, `benchmarks/2026-12-14-hc-mix-q6k-up.md`,
`archive/work/hc-mix-q6k-r512/`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-13 | 25 | `261213.001-261213.025` | [`WORKLOG-20261213.md`](archive/worklog/WORKLOG-20261213.md) |
| 2026-12-12 | 27 | `261212.001-261212.027` | [`WORKLOG-20261212.md`](archive/worklog/WORKLOG-20261212.md) |
| 2026-12-11 | 22 | `261211.001-261211.022` | [`WORKLOG-20261211.md`](archive/worklog/WORKLOG-20261211.md) |
| 2026-12-10 | 25 | `261210.001-261210.025` | [`WORKLOG-20261210.md`](archive/worklog/WORKLOG-20261210.md) |
| 2026-12-09 | 10 | `261209.001-261209.010` | [`WORKLOG-20261209.md`](archive/worklog/WORKLOG-20261209.md) |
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
