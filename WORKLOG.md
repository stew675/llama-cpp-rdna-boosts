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

## 261208.017 (no release) -- issue #453: the mixed-architecture `-sm tensor` split gets a design (`mixedce`, `TODO` #456) recorded as a campaign, and the build we gave the reporter is named for what it is, a workaround

**What this entry is.**  Issue #453 had two failed attempts in it (r453 declined the comm domain across two per-arch
libraries and measured 90.99 t/s against the pre-r401 image's 1493.51; r454 served it with RCCL and the reporter's
box dies at model load with `[FATAL ERROR]: HIP failure: 'the operation cannot be performed in the present state'`,
which is `hipErrorIllegalState` printed by `librccl`'s own `ncclDebugLog`).  This session was a review, and it
settled the design instead of a fourth guess.  No patch artifact changed; nothing was built.

**Three facts that reframed the report, each checked rather than inferred.**  (1) "10.1 works, 10.2 does not" is
confounded twice: 10.1 was retired 2026-11-23 and the per-arch library split is r401 (2026-12-01), so no 10.1 image
can carry it -- the reporter's own `backend` column reads `ROCm` there against `ROCm,ROCm` in r453/r454, one entry per
loaded library.  (2) His fast arm was never RCCL: with one fat library and `GGML_CUDA_ALLREDUCE=ce` the copy-engine
chain returns before `ncclCommInitAll` is ever called (`ggml-cuda.cu:7369`), so 1493.51 t/s is a copy-engine number.
(3) The delivery's own `ggml-cuda.cu:5979` names exactly his error text for the PCIe-atomics/`hidden_hostcall_buffer`
mechanism, and that mechanism is **ruled out on our lines**: `readelf -n` finds zero `hidden_hostcall_buffer` notes
in either the 10.1 or the 10.2 `librccl.so` here.  So the leading candidate is RCCL across two architectures, which
AMD does not validate (rccl#2138) and which has an open report of this shape (rccl#2189: init succeeds, the first
collective fails on the non-primary arch, the co-rank blocks in `ncclGroupEnd`).

**What the code review found.**  The generic per-device path is already correct **and already per-rank** -- each
rank's `ADD` runs as a graph on its own backend, which is why r453 is right at 91 t/s -- and what makes it slow is one
`return false`: the destination backend's `cpy_tensor_async` declines because `ggml_backend_is_cuda` is guid-based and
r453 folded the arch list into that guid, after which base stages the copy through host memory.  The copy-engine arm
itself cannot be armed on a foreign rank at all (every buffer, event and kernel is `dev_ids[i]`, which is `-1` for a
rank another library owns).

**The design (recorded, not written).**  `wip/mixed-ce-allreduce/` is the handover: a **new** arm, `mixedce`,
reachable only when a split spans libraries, keeping CE's *shape* (reduce-scatter then all-gather, bf16 staging) while
every per-rank kernel runs on that rank's own library through the public API (staging via
`ggml_backend_alloc_buffer(backends[i], n)`, conversion via a `CPY` graph -- `supports_op` accepts F32/BF16 both ways
-- local sum via `ADD` graphs) and the chunk exchange becomes a peer `cudaMemcpyPeerAsync` from the comm on
comm-owned streams.  Its two preserving decisions: an `GGML_CUDA_AR_MIXED_CE_WIRE=fp32` arm as the A/B (a
reduce-scatter sums in a different *order*, so it is not bit-identical to the butterfly and must not be claimed to be),
and a bit-identity check of `GGML_OP_CPY`'s f32->bf16 against `to_bf16` before the arm is written.  Its unlock: the
arm needs **no RCCL kernel for the second architecture**, so `gfx1201` + the `gfx1036` iGPU is a real mixed box it can
be graded on -- the coverage r454's path could never have.  Rejected with reasons: compiling RCCL out of the image
(keeps 91 t/s and costs the host-expert ring the numbers already recorded at `ggml-cuda.cu:7460`), pair libraries
(feasible and nearly free in image terms -- 757 MB at two arches against ~790 MB for the two singles -- but a
packaging fan-out), and a DMA'd butterfly (bit-neutral but keeps the worse traffic shape; it stays as the fallback).

**Given to the reporter, and named for what it is.**  A source build with `-DGPU_TARGETS/-DAMDGPU_TARGETS="gfx1030;gfx1100"`,
`-DGGML_HIP_RCCL=OFF`, `-DGGML_BACKEND_DL=OFF` restores the pre-r401 shape for that pair, so the copy-engine arm comes
up and RCCL is never called; **it is a workaround** (source build, one pair at a time) and the issue thread now says so
explicitly, with this campaign named as the fix.  Records: `TODO` #456 (the handle `WORKLOG.md` 261207.029 first named
and that had no row until now), `wip/mixed-ce-allreduce/README.md`, `wip/CAMPAIGNS.md`.  Two decisions left open for the
maintainer: block placement on promotion, and whether r454's mixed RCCL branch is deleted in the campaign's change or
defaulted off first.

## 261208.016 (r461, issue #454) -- the qwen4exp MTP h norm: the grouped per-stream form becomes the DEFAULT and upstream's whole-width form becomes the kill switch, because the form is a property of the HEAD FILE and both heads here prefer grouped

**What arrived.**  Issue #454 (`@briansp2020`): after the r450 re-base their Flash-Next decode at depth dropped
-5.9 % with identical text and lower draft acceptance (0.88 -> 0.81), and the only change in that path was D203's
adoption of upstream's `mtp_hnorm` -- one RMS over the whole `hc*n_embd` row -- over the delivery's grouped form (one
RMS per hyper-connection stream, then the `[hc_dim]` gamma, which is what `build_hc_mix` does).  Their A/B read grouped
ahead **+5.3 %** on the Flash-Next head and **-3.2 %** on the old Qwen4 head, i.e. the better form looked per-model;
their follow-up on the new Unsloth head read Qwen4 neutral.  The maintainer's direction was an environment variable so
either form can be tried, and then, once this box's own four-axis measurement came back grouped-ahead on **both** heads,
the grouped form as the default.

**What the tree does** (block `0012`, `src/models/qwen4exp.cpp`'s `graph_mtp`): `mtp_hnorm` takes the grouped form by
default -- `ggml_rms_norm` on the `[n_embd, hc, n_tokens]` view reduces over `ne[0] = n_embd`, i.e. per stream, and the
`[hc_dim]` gamma then scales the flattened row -- and `LLAMA_MTP_HNORM_GROUPED=0` restores upstream's single
whole-width reduction.  The arm taken is logged once (`qwen4exp_mtp_hnorm_grouped: MTP h norm: the GROUPED per-stream
form ...` / `the WHOLE-WIDTH form`), because **no text can show it**: the norm is on the DRAFT's own hidden input, so a
form can only lose or gain a proposal and never move an accepted token, which is the whole reason this is a default plus
a kill switch and not a fix.

**The measurement** (the four-axis protocol, `-n 3000`, MTP n3, 3 devices `-sm tensor`, one text hash per axis across
BOTH forms; full record `benchmarks/2026-12-08-issue-454-mtp-hnorm.md`): Flash-Next GSQ-RCO-IQ3_S with its shared Q8_0
head **+2.4 %** mean decode (R 93.2 -> 98.0, P 118.3 -> 123.7, C 137.5 -> 139.7, K flat), acceptance 0.486 -> 0.527 /
0.722 -> 0.774 / 0.884 -> 0.911 / 0.992 flat; Qwen4-35B-A3B Q8_0 **+1.9 %** (143.1 -> 147.4, 154.6 -> 160.1, 193.4 ->
196.2, 209.5 -> 210.4), acceptance 0.562 -> 0.582 / 0.664 -> 0.696 / flat on C and K.  Every axis reads ONE hash across
the two forms and across `--spec-type none` (R `c1d34b08ebf8`, P `a45859dfe89e`, C `29b98ee7044c`, K `a87c4318b649` on
Flash-Next; R `0d19e2033537`, P `5e8c4b72151e`, C `f97666600534`, K `a87c4318b649` on Qwen4), so a release that flips the
default moves no target text by construction.  The Qwen4 head here was refreshed on the measurement day and reads
acceptance 0.992 on the recall axis where D203 recorded 0.689 on the same model and shape -- the two records are not
comparable, and a head that prefers whole-width is one `=0` away, which is why the switch stays.

**New instrument: gate 61, `scripts/gate-mtp-hnorm.sh`.**  The default arm's `-lv 4` census must read the GROUPED form
and the `=0` arm's the WHOLE-WIDTH one; `--spec-type none` == the default == the kill switch on one greedy hash per model
(no `-lv` on a text arm); and **the two forms' draft acceptance must differ** -- two dead arms read one text and would
pass every other check, which is the failure mode of a draft-side switch.  It SKIPs a model whose drafter never runs (and
exits 3 if none did) rather than passing vacuously, and its first run immediately earned that: passing the Flash-Next
head to the Qwen4 model made every draft arm fail to load, and the gate now reports SKIP for that model instead of a
form verdict.  `INVARIANTS.md` r461, `DIAGNOSTIC.md` §3 (kill-switch class; the feature is on), `ENVIRONMENT.md` §3
points at it, `AGENTS.md`'s gate map/table, `MANIFESTS.md` gate 61, `scripts/README.md`, `patches/README.md` block
`0012`.

**Release operations.**  Tag `v18-8e821c729-r461` on this commit and pushed; both workflows green (`Validate delivery
set` on `main` and on the tag, `Release patch set` publishing `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`
and `SHA256SUMS`).  `scripts/fork-refresh.sh` re-cut the personal fork's `rdna-boosts` from `patches/` at base
`8e821c729` and it applied to exactly `release.json.tree` `8a8e6e9d2` with tip `7da160b70`, which `gh api
repos/stew675/llama.cpp/branches/rdna-boosts` confirms is the branch head; the fork was force-pushed with
`--force-with-lease` (personal fork only).  The off-host worker on `radiance` picked the tag up at 17:50 and pushed the
ROCm 10.2 images at 17:54; `scripts/build-containers.sh --verify-only` reads all **six** tags present on the one digest
`sha256:3333fb6c37bf`, so the moving tags carry this release.  The issue was answered and closed.

**Gates.**  gate 61 **PASS** on both models (Qwen4-35B-A3B Q8_0 `3304 chars sha=0f1a0999e3a1` across plain / default /
kill switch; Flash-Next GSQ-RCO-IQ3_S with its shared Q8_0 head), GPU journal clean over the gate's window; the whole-set
`all` build at the tip; `check-shlib-symbols.sh` 24/24; `check-gen-docs.sh` clean (no option moves, `cbce90315`);
`validate-set.sh` green (tree `8a8e6e9d2`, both optional artifacts re-applied strictly and their trees re-recorded);
`gate-prefill-logits.sh` at the canonical point (**mean KLD 0.000000, same-top-p 100.000 %**).  Cross-arch: gate 61 **PASS** on gfx1100 (1x 7900 XTX, Qwen4-35B-A3B UD-IQ4_NL, `5902 chars sha=0ea4bb41e70a`) and gfx1151 (1x Strix Halo, `4931 chars sha=5156ecea2052`), same mechanism and same text across the three arms on both; recorded with them, the short single-device arm reads the whole-width form slightly ahead there (0.513 against 0.479 and 0.457 against 0.430 at `-n 300`), which is the sampling window the `-n 3000` four-axis protocol exists to remove, and it is why the switch stays: the default is a 3-device `-sm tensor` answer.  Evidence ledger rows recorded against tree `8a8e6e9d2`.  Not owed and said so: `check-offline-tests.sh` (no option, no upstream
asserted behaviour), gate 47 (neither optional artifact patches `src/models/qwen4exp.cpp`, and check 8 proves both still
apply strictly), `gate-hc-fusions.sh` (the trunk's hc mixers are untouched -- this norm is the MTP head's).

## 261208.015 (no release, r460 untagged, issue #451) -- the CUDA/nvcc portability pass, its scoping: only the two defects that are wrong for ANY second compiler are fixed, and the hybrid HIP+CUDA build stays an unvalidated configuration that the reporter's PR can finish

**What arrived.**  Issue #451 (`gyzod`): a **hybrid HIP+CUDA tree** (`-DGGML_HIP=ON -DGGML_CUDA=ON
-DGGML_BACKEND_DL=ON`, RX 6800 `gfx1030` + RTX 3060 `sm_86`, the only arrangement in which their 30 GB MoE fits).
Both backend targets glob the SAME `ggml/src/ggml-cuda/*.cu`, so nvcc compiles the delivery's whole backend, and it
stopped at three blockers in the order the compiler reached them.

**What the tree actually said, measured here.**  (1) `ggml_cuda_nt_load()` in `common.cuh` called
`__builtin_nontemporal_load` unguarded, and 22+3 sites called the builtins raw.  (2) `fattn-qsa3.cu` has no
top-level portability guard, unlike its correctly gated callers.  (3) the report's own diagnosis of blocker 3 is
WRONG and the correction matters: `fattn-tile.cuh:437`'s `static_assert(cpy_el == GGML_CUDA_FA_Q8_CHUNK)` is not a
"16 vs 32 byte copy contract", it is a **non-dependent** compile-time decision fed by
`ggml_cuda_get_max_cpy_bytes()`, which reads `__CUDA_ARCH__`; that macro is undefined in nvcc's HOST pass, where the
helper therefore answers the pre-Volta 8 bytes and `cpy_el` reads 4.  The assert rejects a good `sm_86` build from the
host pass alone, and would equally reject a clang-CUDA one.  It is the delivery's own defect (added by block `0004`)
and it is a latent trap for any second compiler, not an AMD-vs-NVIDIA arithmetic difference.

**What changed (two classes, both HIP-neutral by construction).**  Block `0001` gains the
`GGML_CUDA_NT_LOAD(p)` / `GGML_CUDA_NT_STORE(v, p)` macro pair: `#if defined(__clang__)` expands to the builtins
exactly as today, `#else` to a plain access (the hint is a cache policy, never a value).  Blocks `0006`, `0007` and
`0010` route their 22 raw load and 3 raw store sites through it (`mmvq-moe.cu`, `topk-moe.cu`,
`moe-weighted-reduction.cu`, `concat.cu`, `dsv4-hc.cu`, `hc-mix.cu`).  Block `0004` makes the `0004` assert
conditional on a pass where the copy width is arch-aware: `#if defined(GGML_USE_HIP) || (defined(__CUDA_ARCH__) &&
__CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA)`, so HIP still asserts and the check stays meaningful in any device pass.

**Verification: the r459 ladder re-run on the new tree, plus a token-level identity proof.**  All nine gates the
r459 tree carried were re-run here and recorded against the new tree `a11e75a68` (`scripts/gate-evidence.sh`):
`validate-set`, `coherence`, `check-shlib-symbols`, `gate-prefill-logits` (mean KLD 0.000000, same top p 100 %),
`gate-optional-build` (PASS at the new `optional_tree` `4200564d`), `gate-sched-prefetch`, `gate-seqpar`,
`gate-host-pool` (13 arms, `takeover=0` under the fill faults) and `gate-meta-slot`.  The stronger statement is a
token-level one: all seven touched TUs preprocess for the HIP configuration (`-E -P`, the build's own `flags.make`) are **byte-identical**
before and after apart from `__LINE__` values, so the AMD device code is unchanged by construction rather than by
measurement.  The whole-set build is green, and the coherence arm (`Qwen3.5-4B Q8_0`, 3 devices `-sm tensor`,
`-n 48`, `ROCBLAS_USE_HIPBLASLT=0` on both, per `INVARIANTS.md` §44) reads **`220 chars sha=6ff72e08d38b`** before
and after.  Both optional artifacts are re-cut against the new default tree (`0100` alone `aa0622ed`, `0101` alone
`1f8c95ff`, cumulative `4200564d`) and `scripts/check-credit.sh` is green.  Nothing here is a kernel change, so no
timing arm was re-bought; the ladder above was re-run because a PASS is a fact about a TREE and the tree moved.

**Untagged, and deliberately so.**  The cut is `v18-8e821c729-r460` in `release.json`; there is no tag, no push and no
container build.  The remaining nvcc blockers are exactly the ones this pass did NOT take, because each would either
re-express delivery code without a measurement (`INVARIANTS.md` r383) or restructure a kernel we cannot compile for
NVIDIA at all: `fattn-qsa3.cu`'s and `mmb.cu`'s clang vector/WMMA constructs, the ~30 new TUs with no top-level
`#if defined(GGML_USE_HIP)`, `moe-weighted-reduction.cu`'s `moe_nt_f4` `ext_vector_type`, and the pre-Volta
`cpy_ne`/`J_padding` question the assert no longer hides.  `TODO` #460 carries them, the scope policy in `AGENTS.md`
now says the CUDA backend is compile-reachable but unvalidated, and the report was answered with the two fixes, the
correction of blocker 3, and an invitation to PR the rest: this fleet has no NVIDIA device and no CUDA toolkit, so
`nvcc` output is the one thing nobody here can produce (`TODO` #380's ruling, 2026-12-01, extended to the backend).

## 261208.014 (r459 ops) -- tagged and pushed, CI green on tag and branch, the fork branch refreshed to the recorded tip, the six container tags verified, and the issue's follow-up comment posted

**Release ops.**  Two block amendments in one cut: block `0000` (drop the r458 Meta declination, skip a zero-byte
prefetch input) and block `0012` (the planner plans a state-less view's window against its base).  Each carries its
own r459 paragraph in the commit message; the block`0012` hunk was confirmed to be in the block that OWNS the
function (`grep '^+static bool ggml_backend_meta_split_plan('`), because r459 is exactly the kind of change that
lands in whichever block happens to be open.  `make-patches.sh` regenerated the 19 default patches plus both optional
artifacts (both re-cut against the new tree: `0100` tree `092b50203`, `0101` `a2f8040f7`, both-applied `ae4e5a49b`),
`make-release.sh` recorded `v18-8e821c729-r459` (tip `4786982a9`, tree `8627496ed`), and `validate-set.sh` went green
with the file-set reconciliation clean against r458 (new gate file + new env vars, nothing lost).

**Gates on the shipped tree**, `gate-evidence.sh` rows: `gate-sched-prefetch` (its section B rewritten to REQUIRE the
pass to fire through the Meta backend at a prefill width, 3118 after-compute inputs, one text across all arms),
`gate-prefill-logits` on the canonical point AND on `--sm tensor --device 0,2` (**0.000000 / 100.000 %** against a
base recorded from the r458 build, which is the arm this cut could have moved), `gate-meta-slot`, `gate-seqpar`,
`gate-host-pool` (11/11 arms), `gate-optional-build` (`ae4e5a49b`), `validate-set`, `check-shlib-symbols`; plus
`test-backend-meta-plan` **26/26**, `check-gen-docs`, `check-windows-portability`, `check-credit`.

**Delivery repo and CI.**  `main` and the tag pushed (`6920d99a` -> `6dd6fca3`), both workflows green on the tag and
on the branch push (`Validate delivery set` 2m30s / 2m4s, `Release patch set` 19s).  `fork-refresh.sh --build --push`
force-with-leased `rdna-boosts` (`11fddc5a7 -> 4786982a9`) and `gh api
repos/stew675/llama.cpp/branches/rdna-boosts` reads that SHA back.

**Containers.**  The worker's 14:40 tick picked the tag up and pushed at **14:46:49**;
`scripts/build-containers.sh --verify-only` reads all **6/6** tags PRESENT with every moving tag (`full-rocm-10.2`,
`rocm-10.2`, `latest`) on `sha256:30f8ab02e21f`, this release's digest.

**Issue #434** got a follow-up comment (both answers with the numbers, the two code pieces and why the zero-byte skip
is its reporter's `FASTXFER` bit 1, the neutrality set, and the note that their single-card Windows configuration is
unaffected by the r459 half).  The issue stays closed: r458 fixed their shape, r459 closes the scope hole the
maintainer's two questions found in it.

## 261208.013 (r459 RELEASED) -- issue #434, follow-up: the tensor split had the same per-input drain, and it needed the Meta planner to serve a state-less VIEW plus a zero-byte skip (+1.5 % tg2000 on a 2-device `-sm tensor` arm)

**Released as `v18-8e821c729-r459`**, tip `4786982a9671243526ffdcceb013c72822414571`, tree
`8627496ed6e4559bb934a6a71baaf6c98f3138c4`, 18 official + 1 temporary default blocks (19 patches) and 2 optional
(re-cut against the new tip).  The r458 cut had **declined** the deferred prefetch under `-sm tensor`, and the
maintainer asked the two questions that exposed it as a scope hole rather than a property: does a tensor split have
the same fault, and can the fix reach it.  Both answers were yes.

**The same fault.**  The Meta backend's iface has no `cpy_tensor_async`, so a CPU split's input under `-sm tensor`
took exactly the same `ggml_backend_synchronize(source)` plus blocking copy, once per input per hosted layer.  What
blocked the fix was not the copy but the READ: `ggml_backend_meta_split_plan` required a split state for the tensor it
was handed, a state is established per graph NODE, and a CPU split's input is a VIEW of the node before it
(`attn_post_norm-39 (reshaped)`, `ne = [2048 1 0 1]`, `GGML_BACKEND_SPLIT_AXIS_UNKNOWN`), so the planner aborted.
**At a prefill width only**, which is why r458's decode-shaped arm passed and the declination shipped.

**The fix, in two blocks.**  Block `0012`: the planner resolves a contiguous view with no split state to its base and
shifts the window by `view->data - base->data` (exact, because the planner already asserts contiguity for every
non-MIRRORED state; a non-contiguous view asserts with a named message).  Block `0000`: the deferred pass drops the
Meta declination and skips a **zero-byte** input, which the decode arm needed separately (`ne = [2048 0 1 1]`, a
zero-row ubatch that still carries the graph's shape) -- issue #434's reporter's `GGML_SCHED_FASTXFER` bit 1 turned
out to be needed after all, in the deferred pass rather than in `copy_input`.

**Numbers** (`benchmarks/2026-12-08-sched-prefetch.md`): 35B-A3B Q4_K_M, 2 devices, `-sm tensor -ncmoe 8`, cache off,
`llama-bench -n 2000`, 3 interleaved rounds -- **86.73 -> 88.06 t/s (+1.5 %)** against r458; the 1-device hosted arm is
unchanged against r458 (92.4 against 91.4, inside the spread), so this cut adds a SHAPE rather than moving the win.
Why so much smaller than +11.2 %: a 2-device split already decodes at ~87 t/s, and the Meta reader serializes part of
the read internally, so only the outer per-input synchronize is removed.

**Gates on the shipped tree** (`gate-evidence.sh show --tree 8627496ed`): `gate-sched-prefetch` PASS with **section B
now requiring the pass to FIRE through the Meta backend** (3118 after-compute inputs, one text across all arms),
`test-backend-meta-plan` **26/26**, the `-sm tensor` prefill-logit point **0.000000 / 100.000 %** against a base
recorded from the r458 build (plus the canonical point at the same 0.000000), `gate-meta-slot` PASS, `gate-seqpar`
PASS, `gate-host-pool` 11/11 arms byte-identical, `gate-optional-build` PASS on `ae4e5a49b` (`0100` tree
`092b50203`, `0101` `a2f8040f7`), `validate-set` green (file-set reconciliation clean against r458), `check-shlib-symbols`,
`check-gen-docs`, `check-windows-portability` and `check-credit` green.

**The r458 records were corrected, not left to contradict the tree**: `INVARIANTS.md` r458 item 4 now points at the
r459 entry and keeps the abort's detail (it is what the fix was derived from), the DIAGNOSTIC/MANIFESTS/scripts-README
gate rows and the benchmark record say the tensor split is covered, and the gate's own B section is the regression
test for the declination.

## 261208.012 (r458 ops) -- tagged and pushed, CI green on tag and branch, the fork branch refreshed to the recorded tip, and issue #434 replied to and closed; the container tags are owed to the worker

**Release ops, in order.**  The block `0000` amendment was cut three times before it shipped, each time because a
measurement killed the previous cut: (1) the two-phase prefetch, which aborted `-sm tensor -ncmoe 8` because the
deferred pass read an input kept in the split only for the allocation's stability (the Meta backend refuses a
piecewise read of it) -- fixed by taking the input loop's own `hv_tensor_requires_copy` rule; (2) that cut still
aborted on a prefill-width ubatch, because a Meta backend has no split state for a VIEW of a just-computed tensor
(`GGML_BACKEND_SPLIT_AXIS_UNKNOWN`, `attn_post_norm-39 (reshaped)`), so the pass now declines a Meta backend by
construction and a tensor split is neutral; (3) the shipped cut.  The lesson belongs in the record: a scheduler
change that queues a copy LATER must be graded on the Meta path as well, and the abort appeared at a prefill width
only, i.e. after the decode-shaped arm had passed.

`scripts/make-patches.sh` regenerated the 19 default patches plus both optional artifacts; `0100` patches the region
this change moves (it split `compute_splits` into `pipe_begin`/`compute_split`), so it was rebased onto the new
default tree in two places (its eager copies first, the deferred prefetch second) and its tree moved to
`0cdfa97c2`; `0101` applies unchanged (`d6c75dba0`); both-applied `4e17a7278`.  `scripts/make-release.sh` recorded
`v18-8e821c729-r458` (tip `11fddc5a7`, tree `c18eabd41`), and `scripts/validate-set.sh` went green on a fresh
tarball (strict 19/19 apply, block closure 0, the syntax ratchet at its 76-row baseline).

**Gates on the shipped tree**, recorded in `scripts/gate-evidence.sh` (`show --tree c18eabd41`):
`gate-sched-prefetch` PASS (census 3122 after-compute inputs, 0 on the kill switch, inert under `-sm tensor` and on
the dense control), `gate-prefill-logits` **0.000000 / 100.000 %**, `gate-host-pool` 11/11 arms byte-identical,
`gate-optional-build` PASS on `4e17a7278`, `validate-set` PASS, `check-shlib-symbols` PASS (16 libraries in the
`all` build), plus `check-gen-docs`, `check-windows-portability` (1347 files) and `check-credit` green.

**Delivery repo and CI.**  `main` and the tag pushed (`734ee621 -> 9bc4cc6c`); both workflows are green on the tag
and on the branch push (`Validate delivery set` 2m26s / 1m33s, `Release patch set` 24s), and the GitHub Release
carries its four assets.

**Fork.**  `scripts/fork-refresh.sh --build --push --yes` re-cut the branch from `release.json.base`, asserted the
tree (`c18eabd41`) and the tip (`11fddc5a7`), built the `all` profile, and force-with-leased
`rdna-boosts` (`91c23d5ed -> 11fddc5a7`) to the personal fork; `gh api repos/stew675/llama.cpp/branches/rdna-boosts`
reads that SHA back.

**Containers (corrected after the fact).**  This entry first recorded them as OWED, because no watcher process was
running when the tag landed.  That was the wrong read: `radiance` runs the watcher from a `*/10` cron, not as a
daemon, and its log shows `13:50:02 new release v18-8e821c729-r458` then `14:01:19 pushed`.  So r458's images WERE
published, and the lesson for the record is that "no process is running" is not evidence about a cron-scheduled
worker: read its log, then `scripts/build-containers.sh --verify-only`.

**Issue #434** was replied to (the mechanism and the census that named it, the rate table, the neutrality, why the
transport half is not shipped, what bit 2 measured, the Meta scope, and the ask for a post-r458 arm on their box)
and closed as completed with `deferred` replaced by `fixed`.

## 261208.011 (r458 RELEASED) -- issue #434: a CPU split's input copy is queued behind its producer and covered by ONE prefetch event instead of a full source-device drain PER INPUT (16 per decoded token at `-ncmoe 8`, +11.2 % tg2000)

**Released as `v18-8e821c729-r458`**, tip `11fddc5a73de083f57db8424fc98963200a742f4`, tree
`c18eabd41b465b821d7d057cf36ad00505b185d4`, 18 official + 1 temporary default blocks (19 patches) and 2 optional
(re-cut against the new tip).  `@Radu0120` reported and measured it (issue #434), so the register row is theirs
(`CONTRIBUTORS.md`, `reported`).

**What the issue was, after its own correction.**  The reporter's Windows HIP micro-bench attributed a ~40-70 us
copy-engine handoff per small host<->device copy, and offered two knobs (`GGML_CUDA_ZC`, `GGML_SCHED_FASTXFER`).
Measured here at r432, the transport half does not transfer (the same round trip is 28.8 us and a copy KERNEL is 4.1
us worse), so the first pass shipped nothing and sent the regime to `wip/host-memory-unification/`.  Their follow-up
comment then retracted the placement of their own arms (a launcher had re-sized `--n-cpu-moe`) and re-measured a win
that **scales with the hosted layer count** (+4.0 % at 0, ~+6.5 % at 2, ~+11 % at 5).  That is the shape that made
the scheduler worth re-reading, and it is where the defect was.

**The defect.**  `ggml_backend_sched_prefetch_inputs` declines any next-split input that the CURRENT split produces
(the copy must follow the work that fills it).  In a routed MoE with host-resident experts the CPU split's input IS
the previous GPU split's output, so the prefetch declined exactly the case it exists for and every hosted layer's
copy took `copy_input`'s synchronous fallback: `ggml_backend_synchronize(source)` + a blocking copy, per input.  A
scratch-tree census read **16 source-device synchronizes and 16 blocking copies per decoded token** at `-ncmoe 8`
(`prefetch=0`, `written=16` per graph) -- the reporter's "two D2H and one H2D per hosted layer" seen from the inside.

**The fix (block `0000`).**  A second prefetch pass after the split's compute is ENQUEUED: the same
`get_tensor_async` calls, stream-ordered behind that compute on the same stream, with the prefetch event recorded
after it so the next split waits on one event for both passes.  It also takes the input loop's own
`hv_tensor_requires_copy` rule (an input kept for the allocation's stability is not read) and it DECLINES a Meta
backend -- `ggml_backend_meta_split_plan` aborts on `GGML_BACKEND_SPLIT_AXIS_UNKNOWN` for a VIEW of a just-computed
tensor (`attn_post_norm-39 (reshaped)`), which is how the first cut broke `-sm tensor -ncmoe 8` and why `-sm tensor`
is neutral in the shipped change.  `GGML_SCHED_PREFETCH_AFTER=0` is the pre-r458 arm, `GGML_SCHED_PREFETCH_LOG=1`
the census.

**Numbers** (`benchmarks/2026-12-08-sched-prefetch.md`, gfx1201, `llama-bench -n 2000`, 3 interleaved rounds):
35B-A3B Q4_K_M, 1 device, `-ncmoe 8`, cache off -- **82.91 -> 92.20 t/s (+11.2 %)**; `-ncmoe 0` 113.4 / 113.4; the
same shape with the expert cache ON 102.5 / 102.2 (inside the spread); qwen4exp Q8_0 2 devices `-sm tensor
-ncmoe 8` +1.1 % on the build that could still defer there; `pp512` flat everywhere.  **A `-ncmoe` rate is only
readable at a long generation**: at `-n 128` the same pair's spread can swallow the difference, which is why this
entry quotes 2000.

**Neutrality.**  One same-seed greedy text per shape pair (dense 4B 3-device `7e6229b260f6`, 35B-A3B `-sm layer`
`-ncmoe 8` cache on/off `461ca8cd0e88`, qwen4exp `-sm tensor` and with `draft-mtp` `0c07985c4e22` at identical
acceptance 12/20 / mean 2.20); `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` 11/11 arms
byte-identical; the new `gate-sched-prefetch.sh` PASS (its census 3122 after-compute inputs in a 192-token run, 0 on
the kill switch, inert on the dense control and under `-sm tensor`); `validate-set.sh` green on a fresh tarball;
`gate-optional-build.sh` PASS on tree `4e17a7278`; `check-shlib-symbols.sh`, `check-gen-docs.sh`,
`check-windows-portability.sh`, `check-windows-paths.sh`, `check-credit.sh` green; the kernel journal clean.

**Re-cut notes.**  The optional `0100` artifact patches `ggml-backend.cpp` in the region this change moves (the
pipeline prologue split its `compute_splits` into `pipe_begin`/`compute_split`), so it was rebased onto the new
default tree in two places -- its own `get_tensor_async` scheduling is the same deferred-prefetch idea for the pair
path, and the two now coexist (its eager copies first, the deferred prefetch second) -- and its recorded tree moved
to `0cdfa97c2`; `0101` applies unchanged (`d6c75dba0`), both-applied `4e17a7278`.  The record also carries the two
corrections the campaign already owed issue #434: the reporter's arm-placement retraction (placement is a variable
to pin and PRINT) and the fact that a qwen4 `-ncmoe 0` arm is not a zero-host-traffic arm.

## 261208.010 (r457 ops) -- tagged and pushed, CI green, the fork branch refreshed, the container tags published and verified, and issue #418 replied to and closed; `fingon` is out of disk space

**Release ops, in order.**  The block amendment was made twice: the corrected comment (the measured node
attribution) was first applied with a `git rebase -i <sha>` that named the commit AFTER `0012`, so the hunk landed in
block `0013` while the tree stayed identical; the second pass put it in `0012`, and the check for that class is a
per-block `git show --stat`.  `scripts/make-patches.sh` regenerated the 19 default patches plus
both optional artifacts cut against the new tip (`0100` tree `d05c7614b`, `0101` tree `82813752b`, both-applied
`5c1570c16`), `scripts/make-release.sh` recorded `v18-8e821c729-r457`, and `scripts/validate-set.sh` went green on a
fresh tarball.  `scripts/fork-refresh.sh --build --gates` re-cut the branch from `release.json.base`, asserted the
tree (`0dd983b6a`) and the tip (`91c23d5ed`), built the `all` profile, and passed `check-shlib-symbols.sh` (24
libraries), the coherence arm and `gate-prefill-logits.sh` (**0.000000 / 100.000 %** on the 27B Q8_0 point, which is
the strongest statement this change can make: the logits do not move at all) with a clean kernel journal.  Then
`--push --yes` force-with-leased `rdna-boosts` to the personal fork only (`0a9602a40 -> 91c23d5ed`) and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads that SHA back.

**Delivery repo and CI.**  `main` and the tag pushed; the tag's workflow pair is green (`Validate delivery set`
1m30s, `Release patch set` 18s, both on the tag and the branch push), and the GitHub Release carries its four assets.
`scripts/gate-evidence.sh` has one row per gate on the shipped tree (`gate-rs-empty-copy`, `check-offline-tests`,
`gate-prefill-logits`, `check-shlib-symbols`, `validate-set`, `test-recurrent-state-depth`).

**Containers.**  The off-host worker's cron picked the tag up on its next tick (`11:20:02 new release
v18-8e821c729-r457; building`) and pushed at `11:24:28`; `scripts/build-containers.sh --verify-only` then read all
six tags `PRESENT` with every moving tag (`full-rocm-10.2`, `rocm-10.2`, `latest`) carrying this release's digest
`sha256:732f52b37015`.  A pushed tag is not proof (issue #364), so that verification is the record.

**Issue #418** was replied to (the mechanism, the node counts against the reporter's own r383/r408 reading, the two
timing arms on their instruments, the null-buffer guard the change owes, the gate and the `--self-test`, and an
explicit note that the delivery has NOT posted to upstream `ggml-org/llama.cpp#33399` and will write it up there if
they want it) and closed as completed with the `deferred` label replaced by `fixed`.

**`fingon` (gfx1100) could not be used: its `/home` is 100 % full** (76 K free of 1007 G), so it cannot check the
set out or write a build, and that is why 261208.009 records gfx1100 as a gap rather than a pending claim.  It is a
box-maintenance item, not a delivery one: the change is arch-neutral (a graph node count and a host-side input fill,
no kernel and no arch conditional), and `scripts/gate-rs-empty-copy.sh` is the arm to re-run there once the box has
room.  `halo` (gfx1151) was left at its r455 tree for the same reason this change needs no cross-arch numerics arm.

## 261208.009 (r457 RELEASED) -- issue #418: the recurrent-state graph stops emitting three no-op copies per state tensor (-288 nodes on the reserve graph, -867 on the in-place decode graph), and the input they were keeping allocated gets its null-buffer guard

**Released as `v18-8e821c729-r457`**, tip `91c23d5ed4ad9e434f17767834a4bafc3e5f490c`, tree
`0dd983b6a18fe6cfbf09ac29cae50c9d47885722`, 18 official + 1 temporary default blocks (19 patches) and 2 optional
(re-cut against the new tip).  `@DanoPTT` reported and diagnosed it (issue #418, and upstream
`ggml-org/llama.cpp#33399`), so the register row is theirs (`CONTRIBUTORS.md`, `register`).

**What shipped** (block `0012`).  `build_rs` emitted a `CPY`/fill per recurrent state tensor even when the set had
no rows: upstream #30139 (`7b74cb92d`) keeps the move's node deliberately, to hold the graph's SHAPE constant under
`GGML_SCHED_NO_REALLOC`, and the `rs_z` fill and the extra-state copy were empty in the same shapes.  All three are
now emitted only when they have rows.  `LLAMA_RS_KEEP_EMPTY_COPY=1` restores upstream's shape (that debug build's
fallback, and this gate's A/B).  The change also OWED a guard: an input tensor no node consumes is never allocated,
so `rs_s_copy`'s host fill met a null buffer and aborted in `ggml_backend_buffer_is_host` on the first in-place
ubatch -- the four hybrid wrappers (`mem_hybrid`, `_k`, `_iswa`, `_iswa_rel`) plus `set_input` each carried their own
copy of that fill and now share `llm_graph_input_rs::set_input_s_copy()`, the same null-buffer guard `s_copy_extra`
already had.

**Measured on gfx1201** (Qwen3.8-27B Q5_K_XL: 64 layers, `full_attention_interval = 4` -> 48 recurrent layers x 2
state tensors = 96 `build_rs` calls per graph; one R9700 pinned; ROCm 10.2).  Reserve graph **4282 -> 3994** nodes
(-288) and steady-state in-place decode graph **4350 -> 3483** (-867) -- the reporter's r383-vs-r408 reading of the
hop (3993 -> 4282 on their box) is cancelled here and the steady state is *below* upstream's shape, because the
empties never did anything there.  A zero-row `CPY` is free on the device, so the cost is the graph BUILD, which a
speculator pays per step (its verify width changes the graph) and plain decode does not (it reuses one): `llama-bench
tg128` at `LLAMA_GRAPH_REUSE_DISABLE=1` (the reporter's instrument) **26.53 -> 26.86 t/s (+1.2 %, ~0.45 ms/token)**
and `llama-server` with `draft-mtp -n 3 -np 2`, two concurrent 128-token requests, **104.8 -> 105.6 t/s (+0.8 %)**;
their Windows/ROCm 10.0 production arms read -1.0 % / -1.1 % for the hop, so the mechanism and the sign agree and
the magnitudes are not the same measurement.

**No number moves.**  Same-seed greedy text is byte-identical across the switch on five gate arms (dense f16 KV and
q8_0 KV `5c335e4b06e6`, the `GGML_FORCE_N_RS_SEQ=4` snapshot engine and `draft-mtp` `be904e86f248`, a 3-device
`-sm tensor` MoE `e9db5cb8db0b`) and on two outside it (Inkling-2-Mini, the iSWA-rel wrapper; Flash-Next
UD-Q4_K_XL at 3-device tensor).  `test-recurrent-state-depth` -- the moved-cell/rollback oracle, the only arm that
reaches `s_copy_extra` -- has a **byte-identical FAIL set** on both sides on CPU, 1 GPU and 3-GPU `-sm tensor`
(65 rows, the documented gfx1201 `n_rs_seq >= 8` Phase-A band), and `test-llama-context` reads 18/19 with the same
single skip both sides.

**The gate is new** (gate 59, `scripts/gate-rs-empty-copy.sh`): a node-count drop `>= 200` on the reserve graph
**and** on the in-place decode graph (the second is the non-vacuity check), one text hash across the switch on the
five arms above, no abort in any arm, a refusal on a model with no recurrent state, and `--self-test` that swaps the
two sides (which IS the pre-fix shape) and must be rejected.  It passed 8/8 here and the self-test rejected.
Records: `benchmarks/2026-12-08-rs-empty-copy.md`, `INVARIANTS.md` r457, `DIAGNOSTIC.md` §35, `patches/README.md`
block `0012`, `CONTRIBUTORS.md`.

**Not verified on gfx1100**: `fingon`'s `/home` is **100 % full** (76 K free of 1007 G), so it cannot check the set
out or write a build.  The change is arch-neutral by construction (a graph node count and a host-side input fill, no
kernel), and its oracles -- the node counts and the five texts -- are the same claim on every arch, so this is
recorded as a gap rather than a pending claim: re-run `scripts/gate-rs-empty-copy.sh` there once the box has room.

**Ops.**  The set was re-cut with `scripts/make-patches.sh` (both optional artifacts re-cut against the new tip),
`release.json` regenerated, `validate-set.sh` green, the fork branch re-cut by `scripts/fork-refresh.sh` and pushed
`--force-with-lease` to the personal fork only, and the tag pushed; the ROCm 10.2 images are the off-host worker's
job (verify with `scripts/build-containers.sh --verify-only` once it reports).

## 261208.008 (no release, `wip/` seed) -- an independent RDNA4 fork read as a source of questions, not code: `wip/rdna4-decode-survey/` opens with a ten-item register

**What was read.** `~/qwen4-decode/llama.cpp`, branch `qwen4-decode`, tip `eb30917a3`: **65 commits, one author
(`Nipuna H Herath`), 2026-11-21..12-08, 43 files, +8348 / -278**, on upstream `aa16847d7`. Two clusters — Inkling 2 (36
commits: 6 new CUDA TUs, a new `GGML_OP_REL_BIAS`, `ssm-conv`/`rope`/`softcap`/`unary`/`mmvf`/`fusion`, the graph
builder) and qwen4exp/QSA/MoE/GDN (29: `dsv4-hc`, `mmvq` +716 lines, the `fattn` dispatch, a per-graph q8_1 cache,
`tests/test-backend-ops.cpp` +1779). It is **independent of the delivery** — it references nothing of ours and we carry
none of it — and it builds for the same two model families, which is what made the reading worth the time. Its
per-commit discipline is close to ours (the replaced chain in ops, the launch count, an exactness claim **with its
failure mode**, a `test-backend-ops` case at real shapes, a kill switch, a census), and several of its commits exist
only to correct an earlier commit in the same series — the `small_k` extension reverted for multi-iteration rows, an
alloc dep dropped because the upstream it re-based onto moved the scale onto the matmul.

**The rule the campaign runs under.** The maintainer's instruction (2026-12-08): use that work as a **source of
inspiration, not a source of code**. So the seed is three documents and no patch: `README.md` (the method — start from
our tree, declare the oracle before the code, bit-exact or gated-and-priced, a census always, a kill switch that only
turns things off — plus the refusals), `SOURCE.md` (the reading itself: the reading index of what it claims, the six
mechanisms we **independently already ship**, and the five things that do not transfer) and `ITEMS.md` (the register).
OPEN, and no `TODO.md` row is taken: the directory is the record, as for `prefill-decode-arms-v2/`.

**The register, in short.** *Instruments:* `I1` a whole-graph CPU-reference **value** oracle per fused pattern — the
delivery adds **5** `test-backend-ops` structs and §116 already says a census proves a fusion *ran*, not what it
*computed*; `I2` a recorded, diffable fusion-liveness census table, because **74** `GGML_CUDA_{FUSE,DISABLE}_*`
switches are 74 matchers that can stop matching invisibly; `I6` one family `_OFF` expression so an A/B or bisect does
not have to name 74; `I8` a long-prompt graph-update robustness arm (the fork faulted inside `libamdhip64` on
`hipGraphExecUpdate` at ROCm 7.2.4 and stopped capturing multi-token graphs — we run 10.2/10.1 and capture them by
design, so the question is whether the class is reachable **here**).  *Fusion/launch:* `I3` Inkling 2 — a ranked
per-token launch census **first** (block `0011` ships three fusions and measured +11.2 % tg128; the fork's cluster goes
~3.6k -> ~1.2k kernels a token, which is where the remaining headroom is); `I7` re-derive the RDNA4 small-K matvec
table at the shapes our own fusions now create (band-uniform, §118); `I9` the Qwen4 QSA k-pool write chain, whose real
oracle is byte-identical **pool contents** and whose trap is hipcc folding the f16 rotation conversion into
`v_fma_mixlo_f16` (~1 in 2.5k keys, one ulp); `I10` a MoE layer census that most likely closes as "already done in a
different shape" by r441's shared-expert fold.  *Decisions:* `I4` the **QSA dense-decode crossover** — the delivery
already ships sparse attention at head 256 on RDNA4 (its own `qwen4exp_qsa_sparse` path, default on, with the fused
`INDEXER_SCORE`/`INDEXER_TOPK` kernels behind it), so the stale thing is the *policy over it*: `qsa_dense_decode_until`
pins gfx1201 to dense at **every** depth (`gfx1151 -> 32K`, else `1<<62`) from a constant measured **2026-09-07**, and
the gfx1151 arm of that same table was already revised 64K -> 32K when the derived indexer cache landed.  Both sides
have been reworked since a flat ~8 % gap was recorded, it was measured on 3x R9700 only, and it reads flat in depth (a
per-step constant — exactly what a per-step kernel win on either side moves), so the item re-runs the crossover in the
original comparable shape on 1/2/3 devices and the change it might produce is **one constant plus its record**.  The
upstream GCN tile-sparse arm's RDNA-inertness is a reachability/purity doctrine (`TODO` #409) and a different
question, not evidence about speed.  `I5` the long-context
relative-position-bias chain's compute-buffer reservation, priced in our own slab model, with an allocator-side saving
preferred over a new ggml op (the fork's op is CUDA/HIP + CPU only with no capability gate, which our scope policy
would not allow as it stands).

**Two deliberate non-actions.** (1) The fork's base is **50 upstream commits ahead of ours** and the survey surfaced an
allocator interaction that will matter whenever the delivery climbs past it; the maintainer's call is that the **next
re-base campaign owns it** (it uses the same reading), and this campaign contributes only `I2`, so that a re-base can
*see* the class at all — no second campaign, no delivery change. (2) No number from the fork is a delivery result: its
base, its box, its arches (RDNA4 only) and its first commit's numerics all differ, and its two numeric-moving fusions
are listed as non-transferable in `SOURCE.md` §5.

**Verification owed: none.** `wip/` prose and `wip/CAMPAIGNS.md` are in the docs exemption — no patch artifact moves,
nothing is built, so neither the coherence gate nor `scripts/validate-set.sh` is owed. What this entry owes is its own:
the id, the index row in `wip/CAMPAIGNS.md`, and every path it names resolving.

## 261208.007 (r456 RELEASED) -- contributor PR #457 lands as blocks `0004` + `0012`: the `-sm layer` compute-buffer skew (-1.35 GiB at 128k ctx), pipeline prefill reuse (+57 % / +86.9 %), the >262k `qsa3` descriptor truncation, `qsa3` at `GQA=8` (op-clean, default-on) with fused `Q8_0`/`BF16` packs; the indexer pool's prefill arm ships OPT-IN

**Released as `v18-8e821c729-r456`**, tip `0a9602a409fb4f8a04cfccf667618db9f942c556`, tree
`801102ee9e227447725af4f3d2e90f80cb23d5e3`, 18 official + 1 temporary default blocks (19 patches) and 2 optional.
`@zhq445078388` (`yikuaier <445078388@qq.com>`) is a **first-time contributor to this repo**, so the credit is the
strongest form the mechanism carries: `Co-authored-by:` on the two block commits that hold their code (the register
row in `CONTRIBUTORS.md` alone would have been the r383 norm), plus their name in `patches/README.md`'s `0004`/`0012`
notes and in the block messages.  The review, the isolating arms and every number are in `WORKLOG.md` 261208.006 and
`benchmarks/2026-12-08-pr457-review.md`.

**What shipped.**  Block `0004` (the FA family): `qsa3_attn_kernel<int HQ>` templated over `{8, 12}` so the `GQA=8`
row map `Qwen4-35B-A3B` uses reaches the packed WMMA prefill (it was rejected by `QSA3_HQ 12` and fell back to the
SIMT VEC kernel on every prefill), the fused pack extended to **BF16** and **Q8_0** (in-kernel dequant from the
natural contiguous KV view, so a `q8_0` cache no longer materialises an F32/F16 cast buffer in the graph), the merged
descriptor `ublk` widened `uint16_t` -> `uint32_t`, and the three `GQA=8` `FLASH_ATTN_QSA` op cases that are the new
row map's oracle.  Block `0012` (the model/loader/graph/context seams): the `score_wmma_mask`/`score_wmma_weights`
tensors keyed by `model.dev_layer(il)` with the no-view fast path (a *view-keying* defect: the scheduler deduplicates
a split input by `hash_id(tensor)`, so a name-shared mask cost `layers x n_copies x mask_bytes` on every other
device), the pipeline-prefill graph-reuse skip (`LLAMA_PIPELINE_PREFILL_REUSE` is its A/B), and the derived indexer
pool's **prefill** arm behind a monotonicity/contiguity guard -- shipped **OPT-IN** (`LLAMA_QSA_PREFILL_POOL=1`,
`ENVIRONMENT.md` §48), because it is not an exact fallback (`TODO` #459).

**Measured on gfx1201 (2-3x R9700, Qwen4-35B-A3B Q8_0, ROCm 10.2).**  `-sm layer`, `-c 131072 -ub 1024`:
`ROCm1` compute buffer **1972.49 -> 625.76 MiB** (`ROCm0` 493.78 -> 484.98); under `-sm tensor` it cannot exist
(273.56 MiB, `sched copies = 1`, both builds).  63k-token prefill, 2 devices: **3173.5 -> 4983.6 (+57.0 %)** with the
reuse skip alone and **5931.5 (+86.9 %)** with everything; a *dense* 27B confirms it is a scheduler fact (+23.5 % at
ub 256/pp8192, flat at pp2048).  `qsa3` at `GQA=8`: **+13.8 %** prefill at 294k tokens and **+10.7 %** at 16k
`-sm tensor`; op matrix **29/29**; family-switch KLD **0.012641 / 95.519 %** against a same-kernel control of
**0.014361 / 95.145 %**; wikitext PPL **5.7876 -> 5.7917** (inside the +-0.071 s.e.); a 294k-token needle retrieved on
both arms.  The >262k truncation is proven by a launcher census (**2,100,133** descriptor entries above 65535 per
launch) rather than by text -- a 16-bit negative-control build answers the same needle, which is the finding recorded
in `INVARIANTS.md` r456 item 3.  The prefill pool reads 0.0040 (f16) / 0.0055 (bf16) / 0.0061 (q8_0) against its own
chain, so it is opt-in and the shipped default reads **-0.000000 / 99.995-100.000 %**.

**The contributor was told and asked to review our corrections** (PR #457 comment, https://github.com/stew675/llama-cpp-rdna-boosts/pull/457#issuecomment-7522236641): the credit above, the reproduction of all five items on this box, the three changes with their numbers, and an explicit invitation to review the opt-in flip and the op cases -- the PR was left **open** for that review rather than closed on their behalf, and the two remaining gaps (`TODO` #458's packed `Q8_0` case, `TODO` #459's fill-kernel exactness) are offered back to them.

**Gates on the released tree** (`gate-evidence.sh`, tree `801102ee9`): `test-backend-ops -o FLASH_ATTN_QSA` 29/29;
`gate-qsa-multiseq-purity.sh` 15/15; `gate-prefill-logits.sh` at both `--ab LLAMA_QSA_PREFILL_POOL=0` points
(0.000000); `validate-set.sh` green on a fresh tarball; `check-credit.sh`, `check-rung-file-sets.py` (one decision row:
`0004`'s `QSA3_HQ` define is a template parameter now), `check-block-syntax.py` at the ratchet (76, no new split
construct), `check-block-closure.py` 6/32, the Windows path/portability scans, `check-gen-docs.sh` and
`check-shlib-symbols.sh` (24 libraries) green; kernel journal clean over the campaign.

**The two review findings, both recorded rather than left in a PR comment:** `TODO` #458 (a qsa3-vs-VEC comparison has
no owner gate -- the op matrix now carries it, the confident in-domain point and a packed `Q8_0` case are still owed,
`GREEDY-PURITY.md` §120) and `TODO` #459 (the derived pool's fill kernel is not the per-op chain's numbers; the prefill
arm is opt-in until it is).  `AGENTS.md` gained the qsa3 gate row.

**Ops.**  The fork branch was re-cut by `scripts/fork-refresh.sh --build` (tree contract checked against `release.json.tree`, build green) and pushed `--force-with-lease` to the personal fork only; the release tag is a lightweight tag on this commit, as every previous one is.  The ROCm 10.2 container images are the off-host worker's job (`scripts/container-watch.sh` on `radiance` polls for the tag); after it reports, run `scripts/build-containers.sh --verify-only` -- a pushed tag is not proof (issue #364).

**Process note.**  The fold used `git rebase -i`-style amending and hit the one thing this repo's tooling already
names: an intermediate rung that does not compile (a dropped `}` at the pack-block boundary) trips
`check-block-syntax.py`, whose message is "re-cut with `scripts/recut-chain.py`" -- the next fold should use that tool
rather than hand-resolving merge markers in a 900-line kernel file.

## 261208.006 (PR #457 review) -- four of five items are sound and ship-sized on gfx1201 (-1.35 GiB at 128k `-sm layer` ctx, +57 % prefill, the >262k-token truncation proven and fixed, `GQA=8` qsa3 op-clean); the fifth moves prefill logits past the gate at the PR's own cache type, so it ships opt-in

**What was reviewed.**  GitHub PR #457 (`@zhq445078388`, branch `wip/qwen4-layer-prefill-qsa3-r454`) as delivered:
one `git format-patch` file against the r454/r451 tree (upstream `8e821c729`, byte-identical to r455 on all seven
files it touches) carrying five items on Qwen4-35B-A3B `-sm layer`: (1) key `score_wmma_mask`/`score_wmma_weights`
by `model.dev_layer(il)` and skip the redundant `ggml_view_4d`, (2) skip graph reuse for prefill ubatches wider
than 65 tokens when `cparams.pipeline_parallel`, (3) widen the `qsa3` row descriptors' `ublk` from `uint16_t` to
`uint32_t`, (4) template `qsa3_attn_kernel<int HQ>` for `HQ = 8` plus fused direct `Q8_0`/`BF16` KV packs, (5) fill
the per-layer `qsa_pool` incrementally during single-stream prefill.  It was applied to the r455 tip in
`~/llama-scratch` (build `5422afa9a`) and measured on 2-3x R9700 `gfx1201`, Qwen4-35B-A3B Q8_0, ROCm 10.2, and on a
dense 27B Q8_0 for the one generic change; every arm below is same-seed/same-prompt, and the timing arms are
exclusive.  **No delivery patch, `release.json`, tag or fork branch has been touched**: this entry records the
assessment and the review's own fix, and the promotion decision is the maintainer's.

**1. The `-sm layer` VRAM skew is real, and it is layer-split-only.**  `-c 131072 -ub 1024 -sm layer`, two devices:
`ROCm1` compute buffer **1972.49 -> 625.76 MiB**, `ROCm0` 493.78 -> 484.98 MiB.  The mechanism reproduces as
described: `sched copies = 4`, and the scheduler deduplicates a split input by `hash_id(tensor)` -- the per-layer
*view pointer* -- so five QSA layers on the second device each carried four copies of a 64 MiB zero mask.  Under
`-sm tensor` it cannot exist (`Meta() compute buffer 273.56 MiB`, `sched copies = 1`, identical on both builds,
and a 16k prefill 4099.5 / 4100.9 base vs 4094.0 / 4108.3 with fixes 1+2 only, i.e. inside the +-1 % noise).

**2. The pipeline-prefill serialization is real and the fix is the win.**  63k-token prefill, two devices,
`-sm layer`: base **3173.5 t/s**, the `LLAMA_PIPELINE_PREFILL_REUSE=1` control 3222.8, fix 2 alone **4983.6
(+57.0 %)**, all items 5931.5 (+86.9 %).  A *dense* 27B Q8_0 was measured because the change lives in
`llama_context::process_ubatch` and not in qwen4exp: `llama-bench -sm layer`, ub 256 pp8192 **1193.24 -> 1473.32**
(+23.5 %), ub 512 pp8192 +15.2 %, ub 256/512/1024 at pp2048 flat (-0.15 / +0.9 / +0.35 %), so it does not tax the
small-ubatch band.  Greedy text is byte-identical with the switch on or off (below).

**3. The `uint16_t` block-index truncation is real and reachable past 262,140 tokens.**  A 294k-token prompt
(56x the shipped prose prompt) with the needle at the very start: the patched build retrieves it at **4238.3
t/s**, the `GGML_CUDA_QSA3=0` VEC reference at 3725.8 (+13.8 % for qsa3 at that depth), and both read the same
408-char answer.  A throwaway census in the launcher (`QSA3_DESC_COUNT=1`, not shipped) then read
**2,100,133** merged descriptor entries above 65535 *per launch* at that context -- so the pre-fix
`ob[o] = (uint16_t) b` really did wrap, and the bug is not hypothetical.  **The text arm is not the oracle for
it**: a 16-bit negative-control build (store truncating to `uint16_t`) produced the identical 408-char answer,
which is exactly the "silent" part of the class.  The census is the evidence, and a gate for this would be a
census at a >262k arm, not a text comparison.

**4. `GQA=8` qsa3 is op-clean; its prefill-logit divergence is the point, not the kernel (`TODO` #458).**  The
text moves (a kernel-family switch), so the instruments were run in order: `test-backend-ops -o FLASH_ATTN_QSA`
is **26/26** on the patched tree (the existing packed `GQA=12` F16/BF16 cases still pass, so the `HQ` templating
did not disturb them) and **29/29** with three local `GQA=8` cases added (packed F16 at 128 tokens, packed BF16
at 192, and the unpacked F16 control) -- the first measurement that clears the kernel itself.  The KLD family
switch reads **0.012641 / 95.519 %** against a **same-kernel control of 0.014361 / 95.145 %** at `--ctx 8192
--chunks 10` (wikitext, base PPL 5.79), i.e. no worse than a `-ub 256` reordering of the fallback arm, so the
absolute limits are missed but the point cannot decide it -- recorded as `TODO` #458 with the two arms owed (a
packed **`Q8_0`** case, which has no oracle at all today, and a confident in-domain corpus point).  The win is
real: 16k prefill `-sm tensor` 2 devices 4099.5 -> **4541.1 t/s** (+10.7 %) and 294k `-sm layer` 4238.3 vs the
VEC 3725.8.

**5. The prefill pool is NOT an exact fallback, and that is the item that had to change (`TODO` #459).**  The PR's
default-on prefill fill reads, against its own `LLAMA_QSA_PREFILL_POOL=0` chain: **f16 0.004038 / 98.325 %**,
**bf16 0.005485 / 97.499 %**, **q8_0 0.006066 / 97.363 %** -- the last two outside the 0.005 / 98 % limits, and
q8_0 is the PR's own headline configuration.  Three isolating arms keep the number (a forced full `[0, n_bid)`
refill each step, `GGML_CUDA_DISABLE_FUSION=1` on both arms, and the hipBLASLt pin), so it is not the increment,
not a delivery fusion and not the lottery: it is the fill kernel's own pass 1-3 replication of
`mean -> rms_norm -> rope_multi`, which no test covers (`INDEXER_FILL` has no `test-backend-ops` case and no CPU
reference).  **Review fix applied in the review tree: the prefill extension is now OPT-IN**
(`LLAMA_QSA_PREFILL_POOL=1`, default off) -- the default then reads **-0.000000 / 100.000 %** against the chain at
f16 *and* q8_0, and nothing measurable is given up, because the extension's throughput value on the delivery's
own shapes is zero: 63k `-sm layer` **5931.5 t/s without** the pool vs 5967.3 with it, 16k `-sm tensor` 4541.1 vs
4510.3 (the author's own ladder has the same sign: 4265.4 without vs 4169.3 with at 54K).  Its real value -- the
-563 MiB compute buffer and `O(ubatch)` indexer work at 1M ctx -- is preserved behind the opt-in.

**Gates actually run on the patched tree** (all on gfx1201; timing arms exclusive, no other load): the
`FLASH_ATTN_QSA` op matrix (26/26, +3 `GQA=8` cases -> 29/29), `gate-qsa-multiseq-purity.sh` **15/15 PASS**
(including its 2x512 and 4x256 prefill-sized arms, every row bit-identical to the uploaded mask, so the pool's
*fallback* ordering is intact), the prefill-logit arms above, same-seed greedy text identical for fixes 1+2+5 on
both `-sm layer` and `-sm tensor`, the 294k needle pair, and a clean kernel journal on every arm
(`check-gpu-faults.sh` window).  Not run: any gfx1100/gfx1151 arm (the review stayed on the primary box) and the
`-sm relaxed-tensor`/mixed-arch shapes.

**What the PR still owes before it can be promoted.**  (a) The `GQA=8` packed cases -- and a packed **`Q8_0`**
one -- committed to `tests/test-backend-ops.cpp` (the `HQ=8` templating and the fused pack kernels otherwise have
no oracle in the delivery); (b) the confident in-domain KLD point for `TODO` #458; (c) `LLAMA_PIPELINE_PREFILL_REUSE`
and `LLAMA_QSA_PREFILL_POOL` in `ENVIRONMENT.md`/`DIAGNOSTIC.md` with their inverted-default semantics, (d) the
prefill pool's default flipped to opt-in per item 5 (this review's own fix, which the PR does not carry), (e) a
`CONTRIBUTORS.md` row and block placement for the code, and (f) the `-sm layer` VRAM/throughput claims re-stated
as the two layered facts they are (a *view-keying* defect and a *pipeline-reuse* defect), so a consumer can tell
which one a future regression belongs to.  The two review findings are `TODO` #458 and #459.

## 261208.005 (r455 post-release) -- halo is set up to produce the floored file itself (gfx1151 file-level pair 61.09 -> 65.91 t/s), and radix's UD-Q4_K_XL needs no conversion because it is already hc-Q8_0

**halo.**  The Q8_0 source there is now complete (`38 232 743 776` + `21 760 487 616` bytes, the same pair as the
primary), its delivery checkout was moved to `v18-8e821c729-r455` and `scripts/fork-refresh.sh --build` re-cut and
rebuilt `~/llama.cpp` (tree `bd241ba3`, tip `fd42caa7`, gfx1151 ROCm 10.2).  Two files were quantized from that
source: `Q4_K_M-stock.gguf` with the pre-r455 quantizer (`hc_` q4_K x147 + q6_K x21, 36 078 191 712 bytes) and
`Q4_K_M-rule.gguf` with the r455 one (`hc_` q8_0 x168, 36 244 164 448 bytes).  The file-level A/B on halo, three
interleaved rounds, `-lzm off`, `ROCBLAS_USE_HIPBLASLT=0`, one device: **61.09 / 61.09 / 61.13 -> 65.91 / 65.87 /
65.91 t/s** (median **61.09 -> 65.91, +7.9 %**), the census silent on the stock file and `lowrank256-rows8` on the
rule file.  That closes the gap the release entry recorded (halo had no space for the pair at the time).

**radix.**  No conversion is owed.  Its `Qwen4/35B-A3B/Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` is an
unsloth UD quant (`general.quantized_by = Unsloth`, imatrix recipe), and 162 of its 168 hc matrices are already
Q8_0; the 6 Q5_K ones are `blk.40`'s (the MTP layer's) `hc_attn_*` / `hc_ffn_*` and `nextn.hc_head_*`.  So its 80
trunk mixers already take the fused paths (census `lowrank256-rows8` in plain and `draft-mtp` arms).  Re-running
`llama-quantize` on that file would double-quantize every tensor and replace the UD recipe with a standard type, for
only those 6 MTP-layer tensors; the honest answer is to leave it alone.  A file that does need the floor is a stock
K/IQ quant, which is re-cut from its Q8_0/BF16 source.  The how-to is in `benchmarks/2026-12-08-qwen4exp-hc-q8-floor.md`
-> *How to use it*.


## 261208.004 (r455 ops) -- tagged and pushed, CI green, the fork branch refreshed, the container tags published and verified, and issue #433 replied to and closed



**Published.**  Tag `v18-8e821c729-r455` on `29d8e690`; `main` and the tag pushed; CI green on all three runs (the tag's
*Release patch set* and *Validate delivery set*, and `main`'s set run).  `scripts/fork-refresh.sh --push --yes` re-cut
the personal fork's `rdna-boosts` from `8e821c729` and pushed it (`fee2fabe4 -> fd42caa7f`):
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`fd42caa7f573dae61b531d5aebb7316aee1a4012` = `release.json.tip`, tree `bd241ba3` matching.  The local pre-release
checks: `check-offline-tests.sh` reads `OFFLINE_TESTS=PASS` with the four environment-exempt tests, `check-gen-docs.sh`
and `check-shlib-symbols.sh` are green, and the five PASS rows are in the evidence ledger on tree `bd241ba3`.

**The images are published and they resolve.**  No watcher was running on `radiance` (its checkout was still at
`7372a488`), so the tag's own build was started there: `./scripts/build-containers.sh --push --prune --force`.  The
`--force` was needed because `/home/stew675/llama-src` still held r454's tree (`6f232c57`); the script re-materialises
the release tree from the tag's patches.  It built in 2m57s, pushed, and its retention run deleted nothing.
`--verify-only` on the primary reads all **6** tags PRESENT at digest `b1db819aa8f4`, and every moving tag
(`full-rocm-10.2`, `rocm-10.2`, `latest`, the `-8e821c729` pair) carries this release.  The r454 images were published
at 12:13, after the r454 ops record was written, so the debt recorded at `261208.002` is cleared:
`rocm-10.2-v18-8e821c729-r454` and its `full-` twin are in the registry's version list.

**The issue.**  #433 was replied to with the r455 numbers and closed as fixed; the follow-up was the only remaining
item, and the reply asks for a reopen if the reporter's W7800 on ROCm 7.14 disagrees.

**A check that lied, written down because it cost time.**  `pgrep -af build-containers` matches the `bash -c` wrapper
that runs the check itself (its own command line contains the string), so the worker looked "RUNNING" for five
minutes after the build had finished.  Match the real process (`pgrep -af "bash ./scripts/build-containers.sh"`) or
read the log's last line instead.

## 261208.003 (r455 RELEASED) -- issue #433's follow-up: a qwen4exp quant keeps the `hc_*` mixer weights at Q8_0, so a stock K/IQ file reaches the fused mixer paths (mean KLD -77 %, tg128 +13.5 % on 2x gfx1201, +22.8 % on gfx1100)

**Why this entry exists.**  r432 shipped the two halves the issue reported (the low-rank-256 up path and the
view-stepping combine matcher) and, in the same review, asked @mrkucuk for the remaining item the report itself
flagged: a stock `llama-quantize` writes the qwen4exp `hc_*` matrices at the quant's K type, and the fused paths
admit Q8_0 only, so every stock Q4_K_M / Q5_K_M / Q6_K / IQ4_XS of Qwen4-35B-A3B runs all 80 trunk mixers on the
unfused chain.  The follow-up arrived as a patch against r439 with a per-file validation (issue #433, comment
7456491343).  This release ships it as a **quantizer floor in block `0012`**, not as runtime code:
`llama_tensor_get_type_impl` returns Q8_0 for a `QWEN4EXP` `hc_` tensor whose target is below Q8_0, leaves a float
target and Q8_0 alone, and keeps the `--pure` / `--tensor-type` bypass every other floor has.  The hc norms are F32
and never reach it.

**Reproduced exactly.**  `llama-quantize --dry-run` on the Q8_0 source reads **34396.35 MiB** on the r454 tree with
the 168 hc matrices at **q4_K x147 + q6_K x21**, and **34554.63 MiB** on the r455 tree with all 168 at **q8_0**.  The
whole type/size table matches the reporter's (`Q2_K` 23821.61 -> 24061.78, `Q3_K_S` 25986.63 -> 26200.88, `Q3_K_M`
27576.67 -> 27779.35, `Q3_K_L` 28935.82 -> 29128.60, `Q4_0` 30464.05 -> 30633.33, `Q4_K_S` 33076.53 -> 33244.54,
`Q5_K_S` 38340.28 -> 38467.24, `Q5_K_M` 39108.29 -> 39229.58, `Q6_K` 48921.35 -> 49003.34, `IQ4_NL` 30717.32 ->
30885.33, `IQ4_XS` 29727.12 -> 29905.40; `MXFP4_MOE` and `Q8_0` unchanged).  The written Q4_K_M pair is
**36 078 191 712 -> 36 244 164 448 bytes (+159.2 MiB, +0.46 %)**.  The two files differ only in the hc types, which
is what makes the rest of this entry a measurement of the rule.

**The fused path is really taken.**  `GGML_CUDA_HC_UP_CENSUS=1` prints nothing on the stock file and
`up=lowrank256-rows8 nt=1/2/4 n_embd=2048 hc_lr=256 rpb_up=8 blocks_up=8 fuse=1` on the rule file.
`scripts/gate-hc-fusions.sh` on the rule file **PASSes**: every HARD arm reads one text (333 chars, `fbcf169a7d57`),
`defaults == all_ops`, the census reads `lowrank256-rows8` and its `GGML_CUDA_HC_UP_PRELOAD=0` control reads
`silu-dot-generic`, and the shared-expert fold arm is green.  The DSV4 pre/post numeric arms differ from the true
chain as documented and had no anchor for this new file/state, so the run passed `SOFT_EXPECT=""`.

**Quality and speed.**  Mean KLD against the Q8_0 source (10 x 512 wikitext, 3x gfx1201 `-sm tensor`; the base's
own self-check reads 0.000000 / 100 %): **0.389487 -> 0.090726 (-77 %)**, same-top-p **75.294 -> 87.098 %**, PPL
**10.422890 -> 8.069020**.  tg128, three interleaved rounds, `-lzm off`, `ROCBLAS_USE_HIPBLASLT=0`: **97.97 ->
111.24 (+13.5 %)** on 2x gfx1201 (0,2; medians) and **113.54 -> 139.48 (+22.8 %)** on gfx1100 (fingon, 7900 XTX,
`-ncmoe 39`).  The **3-device** tensor arm is recorded but is not the clean one: the stock file alone reads 85.77 /
90.00 / 86.95 across the rounds (a 3-device split is unstable for this model), while the rule reads 112.26 / 112.31
/ 112.44.  So the rule's gain is smaller on 3 devices than on 2 because it has fewer launches to amortise the fixed
all-reduce cost over -- not because it loses anything.  gfx1151 (halo) has no spare space for a second 34 GiB pair,
so it got the mechanism arm on its existing UD-IQ4_NL file: `GGML_CUDA_HC_UP_PRELOAD=0
GGML_CUDA_FUSE_HC_COMBINE_MIX=0` is worth 56.72 / 56.71 -> 53.79 / 53.77 t/s (**+5.4 %** for the two fused paths),
the census naming the kernel in each arm.  Full methodology and tables: `benchmarks/2026-12-08-qwen4exp-hc-q8-floor.md`.

**Where it landed, and the cut.**  A quantize-type rule is block `0012`'s (it owns `llama-quant.cpp`'s type floors and
the region is not touched by any other block), so `0012` was amended and `0013`-`0300` replayed: zero conflicts, no
forward reference.  Patches regenerated, `release.json` re-derived (base `8e821c729`, tip `fd42caa7f573dae61b531d5aebb7316aee1a4012`,
tree `bd241ba338c0a9067b0a62ac970578d486f62126`), and the optional artifacts' trees re-derived on the new default
(`0100` 1ac8fed5, `0101` 083ae372, cumulative dfb63214).  `scripts/validate-set.sh` **OK**; the re-cut's own
controls stay where they were (closure 6 against a ratchet of 32, rung syntax 76 unbalanced).  Credit: a new
`CONTRIBUTORS.md` row for @mrkucuk (block `0012`, `register`), and the block `0010` note points at the file-side half.

**Gates.**  `check-gen-docs.sh` **ok** (no option moved, and the generated docs match the tree's `llama-gen-docs`);
`check-shlib-symbols.sh` **OK** on all 24 shared libraries; `scripts/check-offline-tests.sh` (the CPU-only upstream
ctest sweep) **PASS** on the applied set -- see the ops entry for its summary.  A quantize-only change touches no
runtime kernel, so the prefill-logit point and the decode timing ladder are not owed by this tree.

**Not shipped, and why.**  The report's `ssm_beta_alpha` observation (the K-type tensor is not taken by block
`0011`'s gate/beta fold) is a separate kernel-type widening, unmeasured here, so it stays out of a bug-fix tag; the
reporter's per-type quality/speed validation of every produced file is their follow-up scope, and this release
reproduces their size/types table exactly.  A BF16 hc floor was not chosen: their control measured it quality-equal
to Q8_0 and 4.4 % slower on the fused path.

## 261208.002 (r454 ops) -- tagged and pushed, CI green, the fork branch refreshed, the container tags owed the worker, and the two hangs that cost this session's wall time

**Published.**  Tag `v18-8e821c729-r454` on `f6cc7520`; `main` and the tag pushed; CI green on all three runs (the
tag's *Release patch set* and *Validate delivery set*, and `main`'s set run).  `scripts/fork-refresh.sh --push`
re-cut the personal fork's `rdna-boosts` from `8e821c729` and pushed it:
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`fee2fabe476d3f9581f1944d48036ee211d9ab3a` = `release.json.tip`, tree `6f232c57` matching.  The container images are
the worker watcher's step and are **owed**: three `build-containers.sh --verify-only` reads all report 4/6 with both
`-v18-8e821c729-r454` tags `MISSING` and every moving tag (`full-rocm-10.2`, `rocm-10.2`, `latest`) still carrying
r453's digest `b8560667`, and `radiance` shows **no watcher running** and its delivery checkout dated before the r454
tag.  So nothing published this release's images yet, and the honest state is "the tag is pushed, the images are
not".  The command that publishes them, from the tag (never from the worker's copy, `CONTAINERS.md`):

    ssh radiance 'cd ~/llama-cpp-rdna-boosts && git fetch --tags -q && git checkout -q v18-8e821c729-r454 \
        && nohup ./scripts/build-containers.sh --push --prune > /tmp/containers-r454.log 2>&1 &'

then, when it reports, re-read `--verify-only` until all six tags resolve.  This is the issue-#364 shape the
verify-only read exists for: an absent image is not visible in any exit status, only in this read.

**The re-cut path, and why `recut-chain.py` was NOT used (measured, so it is not re-litigated).**  Folding the fix
into an existing block has two routes and this session ran both.  `scripts/recut-chain.py --temp-owner` produced a
verified chain (its tip tree matched byte for byte and every rung passed its syntax scan) but it re-derived line
ownership for the WHOLE chain: `validate-set.sh`'s reconciliation then read **16 unexplained findings, 12 moved and 7
new**, and the per-block totals show what that means (block 0016 lost 5054 lines to 0000; block 0011 gained 4076)
while the set's own totals did not move.  That is churn in the artifacts for a fix that touches two files, so the
amend-and-rebase path was used instead and the reconciliation is clean: **76** unbalanced rung versions, the same
number r453 read (**no ratchet growth**), and `validate-set.sh` ends `OK` on tree `6f232c57`.

**Where the fix landed, and why not where it belongs by layer.**  The r454 hunks are in **block `0016`**, not `0001`
or `0002`.  A block is a layer and the comm layer is `0002`, but `0002`'s rung does not yet carry the code these
hunks edit (later blocks rewrote the comm paths), and a 3-way apply there produced eight real conflicts.  Block
`0016` is the LAST block in the chain that touches both files, so amending it replays only `0017` (neither file) and
`0300` (the meta file, a different region): **zero conflicts**, no forward reference (closure holds, everything the
hunks use exists by `0016`), and no attribution churn anywhere else.  `patches/README.md`'s block `0001` note carries
the engineering record of the change, as the layer note always has.

**The two hangs, written down because each cost an hour.**  (1) A **stale per-arch library**: `build-dl/bin`'s
`libggml-hip-gfx1201.so` is what `gate-arch-variants.sh` hardlinks as the "local" library, so rebuilding only
`build-mixed/` left the gate grading the previous build, and rebuilding only ONE variant left a
`ggml_backend_device_i`-size mismatch that segfaulted inside the Meta constructor.  `mixed-rebuild.sh` now rebuilds
and installs EVERY view in one command (it lives in the scratch tree, not in the delivery).  (2) A **self-deadlock**:
the first version of the device-label helper called `ggml_cuda_get_physical_device()` from inside `ggml_cuda_init()`,
which is the initialiser of the `call_once` that function sits behind, so `--list-devices` hung holding 773 MB; the
label now uses the loop's own `physical_id`.  Neither is a delivery defect -- both were my own scratch state -- but
both looked exactly like one, which is why they are here.
## 261208.001 (r454 RELEASED) -- issue #453's follow-up: a mixed-architecture `-sm tensor` split is SERVED by one library again (RCCL ring, FP32 wire, comm-owned streams), so `-sm tensor` on a mixed pair is fast instead of 16x slow

**Why this entry exists.**  r453 made the reported abort go away by refusing a comm domain across two per-arch
libraries, and the reporter's follow-up measured what that costs: **pp2048 90.99 t/s, tg256 17.82** against the
pre-r401 fat library's **1493.51 / 31.00** on the same three devices.  Correct but 16x slower is not a fix, and
`-sm tensor` is this delivery's standout feature, so r454 serves the split instead.

**The design, in four pieces.**  (1) The library that owns the split's first device is asked to serve the WHOLE
split (the Meta backend no longer inspects registries at all -- the library decides, and returns null if it
cannot).  (2) A rank another library owns is resolved through the PUBLIC device properties only -- the PCI bus id
the device props already carry, mapped to the runtime ordinal HIP and RCCL share -- and never through a foreign
`ggml_backend_cuda_context` (whose `device` is a position in a table that is not ours: that was the r453 abort and
the silently-wrong 2-device arm).  (3) It runs on a **stream the comm creates**, bracketed with
`ggml_backend_synchronize` before and a stream sync after, because a comm cannot order against a foreign compute
stream.  (4) The collective is the **RCCL ring in FP32**: librccl is the only architecture-agnostic arm, since the
internal pipeline, the copy-engine arm and the q8 wire all launch the *hosting* library's kernels, which do not
exist for a foreign architecture -- so `ce`/`q8ce`/`internal` are now reported as unavailable on a mixed set rather
than silently downgraded.

**Two init-time guards, both from a measurement that cost a hang each.**  An **integrated** device is refused as a
collective rank: librccl has no kernel for this delivery's iGPUs (gfx1036 is not in its arch list on either box),
and the failure is asymmetric -- as RCCL rank 1 the dispatch fails and is caught, as the bootstrap master it SPINS
for ever, and a stuck GPU kernel cannot be interrupted (measured: the process wedges with a GPU at 100 % and
`cli_context::shutdown` hangs joining the worker).  And the comm is **probed** with one 1-element collective before
first use: without it the first real collective fails *asynchronously*, after it has already written into the
caller's tensors (that cost 1.7e-4 mean KLD and a different greedy text before the probe existed).  A discrete
second architecture -- the reported configuration -- is unaffected by either guard.

**Measured, and exact.**  On two R9700s, with `GGML_CUDA_AR_COMM_STREAM=1` (`DIAGNOSTIC.md` §46) forcing the
mixed mechanics -- comm-owned streams, the bracket, the FP32 wire -- because neither box here can run a real
cross-architecture RCCL pass (both second arches are gfx1036 iGPUs):

| arm (27B Q8_0, ub 512) | pp512 | tg64 |
|---|---|---|
| single-arch default chain (CE + internal pipeline) | 2141 | 36.1 |
| mixed mechanics, decode-sized tensors declined to the meta path | **1605** | **24.4** |
| mixed mechanics, RCCL for every size (`GGML_CUDA_AR_MIXED_ALL_SIZES=1`) | 1594 | 20.7 |

So a mixed split is ~25 % off prefill and ~32 % off decode versus a single-architecture pair, against **16x**
slower on the r453 fallback.  Exactness: eight arms -- single device, homogeneous 2 and 3 devices, the mixed
mechanics on 2, a mixed (R9700 + iGPU) 2-device split in both device orders, a mixed 3-device split and a mixed
layer split -- all read **one** text hash (`bafc70f53599`, 4B Q8_0, seed 42, 8 tokens).

**Also fixed in passing (the reporter's own observation).**  The device census printed `Device 0` for each
library's table position, so a two-library log read `Device 0: <V620>` beside `Device 0: <7900 XTX>`.  It now
prints the name a device is SELECTED by (`Device ROCm<runtime ordinal>`, issue #413) and the per-library total
names the architecture that library serves.

**Gates.**  `gate-arch-variants.sh` gains **arm 8** (a real cross-library split must read the single-device
reference text, and the census must report EITHER a comm domain OR the reason it was declined -- never a mid-run
`NCCL AllReduce failed`) and **arm 9** (the mixed mechanics on one architecture, which is the only way to grade the
exactness of the cross-library wire on a box with one usable arch).  Gate run here: **OK**, arms 1-9, with arm 5
still SKIPped (it needs a box it can prove).

**Open, and recorded rather than hidden.**  `TODO` #455 (the gfx1100 + iGPU split-prefill fault; r454 does not
touch it -- an iGPU rank is now refused by the comm, so that box takes the generic path the fault was seen on) and
the new `TODO` #457: **`--fit` (default-on) HANGS** when its trial reaches a device this ROCm has no kernel for
(`-dev ROCm3,ROCm0` with the iGPU first spins in a kernel after `invalid device function`); found while validating
this change, pre-existing at r453, `-fit off` avoids it, and both mixed-arch gate arms pass `-fit off` because of it.

## 261207.029 (r453, issue #453 follow-up) -- correct is not the same as usable: the mixed tensor split loses 16x on the generic all-reduce, and `-sm layer` is the stopgap

**The reporter's numbers (r453 image, his own box).**  `-sm tensor -ts 1/2/2` over a V620 + 2x 7900 XTX, 27B Q8_0:
**pp2048 90.99 / tg256 17.82**, against the pre-r401 ROCm 10.1 image's **1493.51 / 31.00** for the same command.
So r453 removed the abort and exposed the cost that the fat library had been hiding: the split's all-reduce.

**Attribution (mechanism plus his numbers; not re-measured here).**  Before r401 one library served every device,
so the split used the comm layer (RCCL / the `ce` pipeline, which is what his `GGML_CUDA_ALLREDUCE=ce` selects).
r453 correctly refuses to build a comm domain across two libraries and falls back to `allreduce_fallback()`: per-
device FILL/ADD graph nodes plus host-staged cross-library copies, several of them per layer, on tensors that are
`hidden x ubatch x 4 B` -- twice per layer at `-ub 2048`.  It is the same regression the issue reported, in its
performance half.

**What was said to him, and what is recorded.**  `-sm layer` (with `-ts` for a proportional layer share) needs no
comm layer, so a mixed pair loses nothing to the library split and runs each device's layers at that device's
rate; it gives up tensor-level load balance.  He was asked for his `-sm layer` numbers to sit beside the
tensor-split ones.  The real fix is `TODO` #456: a comm layer over PHYSICAL device ids (resolved through the public
device props, the PCI bus id) with raw HIP streams, and the Meta backend bracketing the collective with
`ggml_backend_synchronize` on every simple backend -- it can reach them, and it must, because a foreign backend
context is exactly what r453 stopped crossing libraries with.  No code changed in this entry: `TODO` #455 (the
gfx1100 + iGPU split fault) and #456 (this cost) are the two open items, and neither is a patch artifact.

## 261207.028 (r453) -- the second mixed-arch box (fingon, gfx1100 + gfx1036): the reported defect is gone, and a DIFFERENT split fault is exposed there and is open as `TODO` #455

**Setup.**  Builds from the r453 release tree: a `GGML_BACKEND_DL` build for gfx1100 plus a gfx1036 variant
library, both placed in one bin (`ROCm0` = 7900 XTX, `ROCm1` = Radeon 610M iGPU, two registries, two arch
filters).  The box exports `HIP_VISIBLE_DEVICES=0`/`ROCR_VISIBLE_DEVICES=0`, which hides the iGPU -- unset both.

**What passes.**  The reported defect does not reproduce: nothing aborts in `ggml_cuda_set_device`, and the
cross-library census line appears where it should (a `-lv 4` arm shows it; the text arms carry no `-lv`).  A 27B
IQ3_S on the iGPU alone decodes (`-b 64 -ub 32`, 6.5 t/s prompt, 1.2 t/s gen) and `-sm layer -dev ROCm0,ROCm1`
decodes across the pair (10.8 / 1.9).

**What does not, and it is not the reported defect.**  `-sm tensor -ts 1/1 -dev ROCm0,ROCm1` (and the reversed
order) aborts in the split prefill with `HSA_STATUS_ERROR_MEMORY_FAULT`: `GPU node-2` (the iGPU) faults inside
`mul_mat_q<iq3_s, ...>` while the same model and the same two devices are clean under `-sm layer` and on the iGPU
alone.  Three discriminators are written down as the first steps (`TODO` #455): `GGML_CUDA_FORCE_MMQ=1`, a Q8_0
model on the same pair, and a VMM build (fingon's script pins `-DGGML_HIP_NO_VMM`).  It is an EXPOSED defect, not
a regression: before r453 this configuration aborted earlier, at model load, so no arm ever reached the prefill.
Two further details worth having: fingon's ROCm ships no gfx1036 rocBLAS kernel library either (same host gap as
this box, so `-ub 512` prefill aborts in rocBLAS, not in the delivery), and the `dspark-Inkling-2-Mini` GGUF fails
to create a context on both the r453 build AND that box's pre-r453 `build-rocm`, so it is a model/support
question there and was replaced with the 27B.

**The container images are PUBLISHED (the r453 verify-only read is now clean).**  The worker watcher finished on
the tag and `scripts/build-containers.sh --verify-only` reads **all 6 tags present**, every moving tag
(`full-rocm-10.2`, `rocm-10.2`, `latest`) carrying this release's digest (`b8560667`), and both release tags
(`full-rocm-10.2-v18-8e821c729-r453`, `rocm-10.2-v18-8e821c729-r453`) resolving.  The earlier 4/6 read (two
release tags `MISSING`, the moving tags still on the previous digest) was the worker's build window, i.e. exactly
what the verify-only read exists to see.

**The claim this release can and cannot make.**  r453 fixes and gates the two defects issue #453 reported, and the
mixed-split arms are verified on gfx1201 + gfx1036 (4B Q8_0 all arms; 27B Q8_0 at `-ub 32`).  A mixed tensor split
is therefore NOT a validated configuration on gfx1100 + an integrated RDNA2 device yet, and nothing here claims
the reporter's gfx1100 + discrete V620 pair beyond the mechanism (his second device is discrete, which is the one
difference to this box's faulting shape).  That is stated in the issue reply, and `INVARIANTS.md` r453 item 4 is
the rule to read before quoting a mixed-split result from one box.

## 261207.027 (r453 ops) -- the tag, the fork refresh and the CI green, the container tags owed the worker, and a second mixed-arch box (fingon, gfx1100 + iGPU) put on the same arm

**Published.**  Tag `v18-8e821c729-r453` on `3f739ead`; `main` and the tag pushed to this repo; CI green on both
(the tag's and `main`'s *Validate delivery set*, and *Release patch set*, which published
`rdna-boosts-all.patch`, `patches.tar.gz`, `release.json` and `SHA256SUMS`).  `scripts/fork-refresh.sh --push`
re-cut the personal fork's `rdna-boosts` from `8e821c729` and pushed it; `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `1208842f9bdb77d4eeae1e9563c1dd76002444be`
= `release.json.tip`.  One operational note for the next release: the first push named `HEAD:master` while the
repo's branch is `main`, which created a stray `master` ref; it was deleted in the same minute and the tag and
`main` were pushed separately after that.  Check `git branch -vv` for the upstream name before pushing, not the
`git remote -v` output.

**Container images are OWED.**  `scripts/build-containers.sh --verify-only` right after the tag: 4/6 present,
the two `-v18-8e821c729-r453` release tags `MISSING` (manifest unknown) while `full-rocm-10.2`, `rocm-10.2` and
`latest` still carried the previous release's digest -- i.e. the worker watcher had not finished, which is the
r354/r358 shape the verify-only read exists for.  Re-read it after the worker reports; nothing was built on this
box.

**A second mixed-architecture box (fingon: 7900 XTX gfx1100 + Radeon 610M iGPU gfx1036).**  The r453 arms were
re-run there from the release patch set (a `GGML_BACKEND_DL` build for gfx1100 plus a gfx1036 variant library,
both from the release tree), because issue #453's reporter is on gfx1100 and a second mixed box is the only way
to know the fix is not gfx1201-specific.  Their environment exports `HIP_VISIBLE_DEVICES=0` and
`ROCR_VISIBLE_DEVICES=0`, which hides the iGPU and makes a "single GPU" box look like a mixed one cannot be
tested -- unset both for the arm.  Result: recorded in `261207.028` below.

## 261207.026 (r453 RELEASED) -- issue #453: a tensor split across two ARCH libs built its comm domain in the wrong library, and a per-arch guid let a cross-library copy into the other library's device index space

**The report (issue #453, @slavap).**  A 7900 XTX pair plus a Radeon Pro V620 in the published
`rocm-10.2-v18-8e821c729-r450` image: `-sm tensor -ts 1/1 -dev Rocm0/Rocm1` produced numbers, and
`-ts 1/2/2 -dev Rocm2/Rocm0/Rocm1` aborted at model load with `GGML_ASSERT(device >= 0 && device <
info.device_count)` in `ggml_cuda_set_device`, from `ggml_cuda_ar_pipeline_init`, from
`ggml_backend_cuda_comm_init`, from `ggml_backend_meta_context`'s constructor.  Both arms span the two
architectures, i.e. two per-arch variant libraries (r401), and the pre-r401 fat library could not fail this way.

**Reproduced on the gfx1201 box, with the iGPU as the second architecture.**  `build-gfx1036`'s library placed
beside `build-dl`'s gfx1201 one gives a real two-registry box (ROCm0-2 = 3x R9700, ROCm3 = Radeon Graphics
gfx1036; the iGPU is HIP-visible here since r401's table filter).  The exact abort reproduces
(`ggml-cuda.cu:161`), and a **stale-library trap** cost the first hour: `build-dl/bin`'s per-arch copies dated
from Dec 2 while the tree was re-cut on Dec 7, so `ggml_backend_device_i`'s size differed between the libraries
and `ggml_backend_dev_backend_reg()` read a device CONTEXT out of the `reg` slot -- a segfault inside the Meta
constructor that is not the reporter's defect.  Rebuilding BOTH variant libraries from one tree is the
prerequisite for any mixed-arch arm (worth remembering: the delivery's own gate hardlinks the build's bin, so a
stale `libggml-hip-<arch>.so` there makes even arm 1 segfault).

**Two defects, both fixed in block `0001` (`patches/README.md` has the long note).**
1. `ggml_backend_meta_context` asked `ggml_backend_comm_init` of the FIRST simple device's registry and handed
   it the whole split.  A comm domain lives inside ONE library and maps each backend to a position in ITS
   device table, so the ranks were built on the wrong GPUs: the 2-device arm "worked" with both ranks on one
   GPU (silently wrong -- and it is why the report's first command looked fine), the 3-device arm went past the
   one-device table and aborted.  The constructor now collects the split's registries and creates a comm domain
   only when they are all the same one, otherwise it logs
   `the split spans N backend libraries (one per architecture): no comm domain is created across libraries`
   and `allreduce_fallback()` reduces through the generic per-device copies.
2. `ggml_backend_cuda_guid()` was one constant per variant library, but it IS the identity check
   (`ggml_backend_is_cuda`) that base's cross-backend copy dispatch asks from the DESTINATION library.  Two
   libraries therefore "were" the same backend to each other, and the copy-engine path used the source
   backend's `ctx->device` -- a position in the other library's table -- to drain, sync and launch (right by
   luck at position 0, the same abort past a one-device table, a wrong-GPU sync in between).  The guid now
   folds `GGML_CUDA_DEVICE_ARCHES` into its tail bytes, so a cross-library copy declines the fast path and
   takes base's host-staged one.  A library that serves every visible device keeps the historic guid, and a
   homogeneous box is byte-for-byte unchanged (verified: same 3-device `-sm tensor` text as r452).

**The validation matrix (4B Q8_0, greedy, seed 42).**  One text hash per row, 12 tokens:

| arm | devices | result |
|---|---|---|
| iGPU alone | gfx1036 | decodes, text `d480c026` |
| 1 R9700 + iGPU, `-sm layer` | gfx1201 + gfx1036 | decodes, text `d480c026` |
| 1 R9700 + iGPU, `-sm tensor -ts 1/1` | gfx1201 + gfx1036 | decodes, text `d480c026`, comm skipped (census) |
| 2 R9700 + iGPU, `-sm tensor -ts 2/2/1` | 3 devices, 2 libs | decodes, text `bafc70f5` (8 tokens) |
| 3 R9700 + iGPU, `-sm layer` | 4 devices, 2 libs | decodes, text `bafc70f5` |
| 3 R9700 + iGPU, `-sm tensor -ts 2/2/2/1` | 4 devices, 2 libs | decodes, text `bafc70f5` |
| homogeneous 3x R9700 `-sm tensor` | 1 lib | text equal to the r452 build's (no comm-domain change) |

The reporter's own shape (27B Q8_0 over iGPU + 2 cards) loads and decodes at `-ub 32` (pp32 53.76 / tg 4.66);
at `-ub 512` it aborts in **rocBLAS**, because this host's ROCm ships no Tensile kernel library for gfx1036 at
all -- a host install gap, not a delivery defect (the same model runs on that iGPU alone at pp32 13.74 / tg
1.28, and the 4B mixed split never reaches rocBLAS).  Recorded in `INVARIANTS.md` r453 item 3 so it is not
re-diagnosed as ours.

**The instrument.**  `scripts/gate-arch-variants.sh` gains **arm 8 `mixed-split`**: with two libraries that both
serve a visible device it runs `-sm layer` (control) and `-sm tensor -ts 1/1` over one device from each, and
requires both to complete, the cross-library census line, a deterministic repeat **without** `-lv` (the first
draft hashed the `-lv 4` census run and read a false non-determinism -- a `-lv` arm never carries the text), and
it SKIPs (never PASSes) when the box's ROCm has no kernel library for the second arch.  It does **not** claim
text equality against a single-library arm: two architectures' arithmetic is not bit-identical by construction.
On this box it reads text `787406751c1b` twice, the same text as arms 1/2/4/7.

**The release.**  Patch artifacts re-cut: blocks `0000`-`0300` re-exported (the amend gives every later block a
new commit id; the tree is `36b4b3d1`), both optional artifacts re-cut against it (`0100` tree `aa212542`,
`0101` tree `0b096997`, cumulative `fa0b2197`).  `validate-set.sh`: OK, applied tree `36b4b3d1`;
`gate-optional-build.sh` (gate 47): **PASS**, all target, 16 libs resolved; `gate-arch-variants.sh`: OK with
arms 1-8 (arm 5 still SKIPped -- it needs a box it can prove); `fork-refresh.sh` re-cut the branch to tip
`1208842f9` (tree matches); the `all` build at the tip: OK, `check-shlib-symbols.sh` 24/24.
`gate-prefill-logits.sh` is NOT re-run: this change moves no kernel, and the homogeneous prefill path is
byte-identical (the same 3-device text as r452 is the evidence).

## 261207.025 (r452 ops + an upstream candidate) -- the tag and push land, and the metadata-cache defect gets an `upstream/` candidate that is built and run, not just cut

**The upstream candidate (`upstream/gguf-header-cache-revalidate/`).**  `TODO` #414's root cause is upstream's:
`tests/gguf-model-data.cpp`'s `fetch_or_cached()` reuses `$LLAMA_CACHE/gguf-headers/*.partial` for ever, so a model
re-uploaded with a different tensor list leaves a long-lived box comparing an OLD model against a NEW snapshot.
The candidate records the repository commit beside the cached header and only reuses it when it still matches --
and the commit is `j["sha"]` from the HF API call `detect_gguf_filename()` **already makes**, so revalidation costs
no extra request.  Cut against `8e821c729` (`git apply --check` clean there and on this tree), **built and run** in
the r452 tree's CPU-only test build: the migration arm refetches 14 headers once and both tests pass
(`test-gguf-model-data` `ALL TESTS PASSED`, `test-quant-type-selection` 11/11); the invalidation arm (the Qwen3.6-27B
sidecar overwritten with a bogus commit) prints `changed upstream (deadbeef… -> 2a220fd6…), refreshing the cached
header` and reads `Qwen3.6-27B: 33/33` on the binary that reads `13/33` with the stale header; a second run refetches
nothing.  It is **not** in the delivery (the delivery's gate self-heals instead, which covers every consumer), and
per `upstream/README.md`'s rule it is tracked there rather than as a `TODO` row.

**The release operations.**  Tagged `v18-8e821c729-r452` and pushed this repo (delivery + tag) and verified the
personal fork: `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`4e5982efab9c0b04a939c065c357216d7e469f3f` = `release.json.tip`, which is the honest refresh for a release whose
tree did not move (a re-cut would reproduce the same commit ids).  The container images are the worker watcher's
step on the new tag and are owed the `build-containers.sh --verify-only` read once it reports; nothing was built on
this box.

**Also closed by decision (the maintainer, 2026-12-07): `TODO` #412's r400 observation is retired as SUPERSEDED**,
not as an accepted unknown -- the item itself is gone from `TODO.md` together with #414 (both rows and both
sections), and the r452 numbers behind that decision are in `benchmarks/2026-12-07-r452-spread-audit.md` and
`INVARIANTS.md` r452.  The one residual that record keeps is the 1-in-35 one-chunk dump difference, whose re-entry
is written there.

## 261207.024 (r452 RELEASED) -- a scripts-and-records release: `TODO` #412 and #414 both retired, five gates moved onto the basin form and two instrument defects repaired; the patch artifacts do not move

**What this release is.**  Both open items of the session closed (`#412`, `#414`), and everything that changed
lives in `scripts/` + the records + `benchmarks/2026-12-07-r452-spread-audit.md`.  **No patch artifact moved**:
`patches/*.patch`, `rdna-boosts-all.patch` and the two optional artifacts are byte-identical to r451, the tree is
`7412af5d` and the fork tip `4e5982ef`, so `release.json` only carries the new revision string
(`v18-8e821c729-r452`).  `scripts/make-release.sh` was re-run for it (the hashes re-hash to the same values).

**The two retirements in one line each.**  `#412`: the KLD "run-to-run spread" (Max 4.9e-5, Mean 0.000000,
top-p 100 %) is the **base file's uint16 step** (2.44e-4 log-prob resolution) -- ten comparisons against a base
that the same build reproduces byte-for-byte read the same 5.4e-5 ten times -- and the `-n 512` FOUR-BASIN text
reading **does not reproduce** on r451 (19 identical runs, one basin, including the r400 record's exact command at
`-n 3000`).  `#414`: `test-quant-type-selection` was comparing a **five-week-old cached model header** against a
snapshot upstream regenerated when the Qwen3.6-27B GGUF was re-uploaded with fused `attn_qkv_gate`/`ssm_beta_alpha`
weights -- not block `0003`'s dispatch and not the snapshot.  Numbers and arms: `benchmarks/2026-12-07-r452-spread-audit.md`;
rules: `INVARIANTS.md` r452.

**Gates converted to the basin form** (`scripts/textbasin.sh`, `TODO` #412's six rows, five conversions and one
decision): `gate-host-read-transport` (1000), `gate-spec-gdn-split` (600), `gate-spec-align` (400),
`gate-spec-width-band` (300), `gate-mwr-exact` (256, the unfused chain / dense default as the reference); and
**`gate-graph-replay-width` deliberately NOT converted** -- its 300-token server arms gate on a CENSUS
(captures/replays) and its only text comparison runs at `-n 64`, inside the measured-stable `-n <= 200` band.

**Two instrument defects found while converting, fixed in the same change.**  (1) A reference repeat inside the
reference's own live server is **not** a basin: a unified cache's KV extent grows after the first round and the FA
KV split follows it, so at 2 slots both slots "read two basins" spuriously -- the repeats are now FRESH server
processes, and the same arm reads one basin on every round.  (2) `gate-spec-align.sh`'s equal-length arm was a
coin flip: `pair_same` read **121.8 and 179.9 t/s for the same arm and box** (whether the two slots' preps merge
is arrival jitter, `INVARIANTS.md` r377), which is how it read **−12 %** and reddened the gate on the first run.
The concurrent pairs are now sampled `TIMING_ROUNDS` (2) more times in a **separate timing-only server** (separate
on purpose: the measured arm's log is what the split census is graded on, and extra requests inflate that census --
measured 6 responses -> 2 boundary splits, 14 -> 4) and graded on the BEST aggregate per arm; re-measured inert at
+3.7 / +1.3 / +4.8 %.

**Gate 49 self-heals a stale metadata cache.**  `scripts/check-offline-tests.sh` now re-runs a FETCH-BASED test
(`test-quant-type-selection`, `test-gguf-model-data`, `test-export-graph-ops`) that fails **once against an empty
`LLAMA_CACHE`**, and reports a pass there as `STALE-CACHE refresh` rather than a delivery pass.  Negative arm run
on the real stale file: the retry named it and the run ended `OFFLINE_TESTS=PASS (4 environment-exempt test(s);
1 stale-cache refresh(es))`.  With the cache refreshed the suite is `11/11 models passed`.

**The ladder this release owes** (rule 0: a PASS is a fact about a tree, and the tree did not move).  Owed and run
here, recorded in `gate-evidence.sh` for tree `7412af5d`: `check-offline-tests` PASS; `gate-host-read-transport`
PASS 30/30 (one text `afa4e008ac07`, auto 99.7 % of the best pinned arm); `gate-spec-gdn-split` PASS (one GDN
prefill tail 16, one text `02c3e328c0ca`, n-gram mean accepted 53.33 vs 16.00); `gate-mwr-exact` PASS (fold 123
with the per-expert scale, `default == unfused` on all four arms, anchor `d6c6f8229956` held); `gate-spec-align`
PASS (+37 / +21 / +30 % diverging pair, equal-length inert, `ncmoe` splits 47+1 -> 2+1); `gate-spec-width-band` PASS
(4 slots cut to 3, 323.1 -> 399.2 t/s = x1.235, 1/2 slots inert, `n_seq==1` `b8775233a93a`).  `validate-set.sh`
PASS (19 default + 2 optional strict, 0 credit debt, 0 unexplained rung rows).  **Not re-bought** (their evidence is
already on this tree): coherence, `gate-prefill-logits`, `fa-opmatrix`, `indexer-topk-opmatrix`,
`gate-qsa-multiseq-purity`, `gate-optional-build`, `check-gen-docs`, `check-shlib-symbols`, `check-gpu-faults`.
**Cross-arch not owed**: no kernel, dispatch row or shipped byte moved -- the change is the gate instruments and the
records.

**The fork refresh is a no-op and that is the honest record.**  The release tree and tip are r451's, so
`scripts/fork-refresh.sh` would re-cut the same commits to the same ids; the branch is verified at `.tip`
(`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha`) rather than force-pushed with identical
content.  Nothing was tagged and nothing pushed: the tag, the branch and the worker's image publish are the
maintainer's step (`AGENTS.md` -> Pushing policy), and this session stops before them for sign-off.

**Recorded:** `WORKLOG` here, `INVARIANTS.md` r452 (six items), `TODO` #412 + #414 removed (their sections too),
`benchmarks/2026-12-07-r452-spread-audit.md`, `scripts/README.md` (the `textbasin.sh` row + the six gate rows),
`MANIFESTS.md`'s rows for the five converted gates, and `release.json` -> `v18-8e821c729-r452`.

## 261207.023 (`TODO` #414 CLOSED) -- `test-quant-type-selection` was reading a five-week-old model header: the snapshot is right, the dispatch is right, the CACHE was stale

**The row asked for a decision between two theories** -- "those four tensors should be q8_0" (regenerate the
snapshot, document the rule in `patches/README.md` block `0003`) or "the dispatch over-applies an override" (fix the
code).  Both are wrong, and the reading that decided it was upstream's own:

* upstream regenerated `tests/snapshots/qwen3.6-27b.schema` on 2026-11-23 (`a8f8294c4`, "update Qwen3.6-27B
  snapshot") for the model's **FUSED** tensor names -- `blk.N.attn_qkv_gate.weight`, `blk.N.ssm_beta_alpha.weight`;
* `tests/gguf-model-data.cpp`'s `fetch_or_cached()` reuses `$LLAMA_CACHE/gguf-headers/<repo>--<file>.partial` **for
  ever, with no revalidation**, and this box's file dated from Sep 16, i.e. from before the model was re-uploaded
  with the UNFUSED `attn_qkv` + `attn_gate` + `ssm_alpha` + `ssm_beta` weights;
* so the test built its mock model from the OLD tensor list and compared it against the NEW snapshot: every fused
  name was "listed but not matched" (402 -> 306) and every unfused name fell through to the ftype's default
  (`expected mxfp4, got q8_0`).

Fetched live to prove it: `curl -r 0-33554431 https://huggingface.co/ggml-org/Qwen3.6-27B-GGUF/resolve/main/
Qwen3.6-27B-Q8_0.gguf | strings | grep attn_qkv` reads `blk.0.attn_qkv_gate.weight` (the cached Sep 16 header
reads `blk.0.attn_qkv.weight`).  With the stale file moved aside the same binary reads **`Qwen3.6-27B: 33/33 ftype
sections passed`** and the suite **`11/11 models passed`** -- no code change, no snapshot regeneration.

**The fix is in the gate, not in upstream's test file.**  `scripts/check-offline-tests.sh` gained `FETCH_TESTS`
(`test-quant-type-selection`, `test-gguf-model-data`, `test-export-graph-ops`) and a retry: a fetch-based test that
fails is re-run **once** with `LLAMA_CACHE` pointed at an empty tmpdir, and a pass there is reported as
`STALE-CACHE` (`OFFLINE_TESTS=PASS (N stale-cache refresh(es))`) instead of as a delivery pass; a failure there is
reported as a real mismatch with its retry log.  Nothing of the caller's cache is deleted, and a gate run on a warm
cache pays nothing.  Negative-tested by restoring the real stale file: the retry printed `passes on a fresh cache --
the failure was a STALE metadata cache, not the delivery` and the run was green.

**Why not patch `tests/gguf-model-data.cpp`.**  The root cause is upstream's (the cache should revalidate with the
HF blob identity, and `detect_gguf_filename()` already makes the API call that carries it, so it would cost
nothing) -- but it is **not** the delivery's to carry: the delivery's gate is what must not lie, and a consumer of
vanilla llama.cpp hits the same drift against upstream's own snapshot.  Recorded as an upstream candidate worth
filing, not applied here.

**The release-blocker verdict stands** (`TODO` #414's 2026-12-07 note): this red never touched a shipped run, a gate
arm or a model output.  It is now closed with the mechanism named, and gate 49's row in `WORKLOG` 261207.024 is a
real PASS for the first time since r400.

## 261207.022 (`TODO` #412 CLOSED) -- the "run-to-run spread" is the KLD base file's uint16 step, the text basins do not reproduce, and five gates move onto `textbasin.sh`

**The finding.**  `#412` rested on two measurements: a prefill-logit comparison (`Max KLD 4.9e-5, Mean 0.000000,
same-top-p 100 %`) and eight `-n 512` text runs landing in four basins.  Both were re-measured on the r451 tree
(27B Q8_0, gfx1201, ROCm 10.2, `HIP_VISIBLE_DEVICES` pinned, no `-lv` on any text arm):

* **the KLD number is the instrument.**  `llama-perplexity --kl-divergence-base` stores each log-prob as a
  `uint16` between `min_logit` (clamped to `max_logit - 16`) and `max_logit`, a **2.44e-4** step with +-1.22e-4 of
  rounding, and `--kl-divergence` measures that rounding.  Two dumps of the same shape are **byte-identical**
  (1 013 178 324 bytes, 0 differing words) and **ten consecutive comparisons** against that base read
  `Maximum KLD 0.000054` **ten times**, symmetrically distributed (max +5.4e-5, min −6.1e-5, mean −0.000000).  That
  also explains the r400 table: an instrument floor is invariant across the all-reduce arms, 1 GPU, `-fa off`, both
  GDN switches, BF16 weights and the previous release's build, and a mechanism is not.
* **true run-to-run dumps: 35 dumps, one difference.**  16 at `--chunks 8` and 10 at `--chunks 4` read one sha each;
  the one differing dump differed over **one chunk's 171 of 2 040 scored positions** (the tail of one chunk) and did
  not reproduce in 26 further dumps.  That residual is an accepted unknown with a named re-entry, not a spread.
* **the text basins do not reproduce**: 8 runs at the `gate-spec-purity` shape (q8_0, `-n 512`, 3 GPUs), 8 at the
  same shape with bf16 KV, and 3 of the r400 four-axis record's **exact command at `-n 3000`** -- 19 runs, **one
  basin**.  Either r444/r450/r451 fixed whatever it was (the re-base, the `VKQ_C` bound, the MoE-promise lifetime,
  the F16 staging arena all landed in between) or it was an unreconstructible environment.

**The rule stays, because it is free.**  `scripts/textbasin.sh` costs one extra run of the REFERENCE arm only when
the two arms disagree, and it is the only form that can tell a difference from a near tie.  Five gates adopted it
in this change (the audit's six rows, minus one decision): `gate-host-read-transport` (reference `ref`, the
mapping transport), `gate-spec-gdn-split` (reference `plain`), `gate-spec-align` (reference the knob-OFF arm, as
`REPEATS` FRESH servers carrying only the two single-slot requests), `gate-spec-width-band` (reference the
band-OFF arm, FRESH rounds), `gate-mwr-exact` (reference the unfused chain on arms B/D/F and the dense default on
C -- its KLD point stays the strong half).  **`gate-graph-replay-width` was NOT converted**: its 300-token server
arms gate on a census, and its only text comparison is `n_max 7` vs `GGML_CUDA_GRAPH_MAX_TOKENS=8` at `-n 64`,
inside the measured-stable band.  A gate whose `NGEN` is raised later is re-checked against the audit table.

**Two defects found in the instruments while converting (both fixed here).**  A reference repeat must be a FRESH
process: the first cut re-ran the request inside the reference's own server, and at 2 slots both slots then read two
basins -- a unified cache's KV extent grows after the first round and the FA KV split follows it, so the "spread"
was the state, not the model.  And `gate-spec-align.sh`'s equal-length arm was a **timing** coin flip (121.8 vs
179.9 t/s for the same arm, −12 % on the first run): the concurrent pairs are now sampled in a separate
timing-only server and graded on the best aggregate (`INVARIANTS.md` r377's rule), which required keeping the extra
requests OUT of the measured arm's log because the split census is parsed from it.

**Measured after the conversions** (recorded in `gate-evidence.sh` for tree `7412af5d`): `gate-host-read-transport`
30/30, one text; `gate-spec-gdn-split` PASS; `gate-mwr-exact` PASS; `gate-spec-align` PASS (+37 / +21 / +30 %,
equal-length inert); `gate-spec-width-band` PASS (x1.235 at 4 slots).  Numbers, arms and the two instrument
defects: `benchmarks/2026-12-07-r452-spread-audit.md`.

## 261207.021 (issue #445 FIXED, r451 RELEASED) -- the QSA derived visibility gets a per-SEQUENCE column, and the qsa3 mask arm gets its own row

**The report.**  [@overdoingism](https://github.com/overdoingism) filed issue #445: with qwen4exp
(Qwen4-35B-A3B), `--kv-unified`, `--parallel 4` and the model's MTP head, requests served at the same time read
each other's context -- a Chinese summary of *Hong Lou Meng* answered with a summary of a peer request's
*Leavenworth Case* passage, the English request answered in Chinese, the hash-table answer growing a
"三句话摘要" section.  8 of 8 rounds leaked on the stock v18-81a22ceb7-r440 tree, 0 of 8 with
`GGML_QSA_DERIVED_VIS=0`, `LLAMA_QSA_OFF=1`, without `--kv-unified` or without the draft, and the workaround
costs a 489 -> 4 924 MiB compute buffer.  [@mrkucuk](https://github.com/mrkucuk) then reproduced it on gfx1100
and pinned it with an S-sequences-x-W-tokens logits table that does not depend on judging text: it is the
BATCH WIDTH, not the draft -- **any** multi-sequence ubatch wider than the 8-token dense decode band reads the
FIRST sequence's cells (4x2 byte-identical, 10x1 KL 7.4, 16x1 10.2, 2x512 1.4), with sequence 0 at noise level
in every shape, and 0.0005-0.033 under the workaround.

**The defect, confirmed in the code and then measured.**  `cell_vis` answered "which cells may this token read"
with one row per KV **stream**, and a stream is not a sequence: a unified cache holds every sequence of the
ubatch in ONE stream, and `split_equal` concatenates each sequence's tokens into that one ubatch, so
`seq_of_stream = ubatch->seq_id[s*n_tps][0]` was the ubatch's FIRST token's sequence.  Every other sequence's
cells were marked foreign (-1) and the first sequence's cells became visible to all of them.  The probe below
reproduced it exactly on this box: with 4 sequences x 4 tokens, 12 of 16 rows differed from the mask arm and 4
top-1 tokens moved, while **sequence 0's four rows were pure** -- the signature of `seq_of_stream` being
sequence 0.  The r450 re-base did not touch it (`wip/CAMPAIGNS.md` had noted that the re-base keeps the
delivery's derived-visibility selection, and the pre-fix build below is the r450 tree).

**The fix: one cell column per DISTINCT SEQUENCE of the ubatch.**  `cell_vis` is now
`[n_kv, n_col, n_stream]`, `q_vis_col` is the token's column, and both consumers of the derived keys (the fused
indexer top-k and the sparse FA, VEC **and** qsa3) index the cell's row by it.  `n_col == 1` is the
single-sequence case and keeps the pre-fix tensor shapes, kernel arithmetic and the top-k's single-sequence fast
paths **bit-for-bit**; a batch whose token names SEVERAL sequences (a coupled token) has no single column and
keeps the uploaded mask, which carries its own per-token `seq_has`.  The state costs `n_kv*n_col*4` bytes of
pinned host memory per ubatch (1.6 MiB at a 98k window and four slots) and `n_col` passes of the per-cell fill
the fill already did once.  The alternative in the report (only derive when every stream holds one sequence)
was rejected because it hands the common `--parallel N --kv-unified` shape back the 4.9 GiB mask, and the
stride trick block 05's multi-sequence derived mask uses was rejected because it cannot express a cell that two
of the batch's sequences SHARE (`llama_memory_seq_cp`, i.e. exactly a server's prompt reuse) -- a per-sequence
column can.

**The gate is a LOGITS gate, because text undercounts this class.**  `tests/test-qsa-multiseq-purity.cpp` +
`scripts/gate-qsa-multiseq-purity.sh`: each of S sequences prefills its own region of a corpus, then S x W
teacher-forced tokens are decoded as ONE batch, and every row's logits are hashed.  The oracle is the uploaded
mask (`GGML_QSA_DERIVED_VIS=0`) -- the arm both reporters cleared the bug with -- so the requirement is
bit-identity, not a tolerance, and the gate also requires the derived arm's census (`qsa derived visibility:
columns N, ...`, `-lv 4`, once per column count) to prove the derived form really served a batch with more than
one column.  Green on Qwen4-35B-A3B Q8_0 (4x4, 10x1, 16x1, 2x8, 2x512, 4x256, f16 and q8_0, and a
shared-prefix arm) and on Flash-Next GSQ-IQ3_XXS (1x512, 2x512, 4x256, 4x4, shared-prefix; gqa 12, i.e. the
qsa3 packed path).  Negative-tested on the pre-fix tree: it is the 12-of-16 reading above.  End to end on this
box with the reporter's own recipe (`-c 65536 -ub 2048 -b 2048 --parallel 4 --kv-unified -fa on -ctk q8_0 -ctv
q8_0 -ot per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 3 --jinja`, 4 concurrent jobs each
asked for its own passage's unique secret word): **pre-fix 8 of 12 answers wrong, one of them naming another
request's word; post-fix 0 of 12**, three rounds.

**A second defect the same gate found: the qsa3 mask form read row 0 for every query.**
`qsa3_attn_kernel` added `mask[4*block + cc]` at the mask's BASE instead of at the query's own row (the
launcher already carried the row stride, `m1`, and never used it), so a packed-block prefill chunk applied the
first token's visibility to every token of the chunk -- each query saw only query 0's causal prefix.  It is the
mask arm of a kernel whose derived arm is the default, so no text gate could reach it: on Flash-Next at 512
tokens it read 0.33 mean KLD against the derived arm (427/512 top-1 agreeing) while the derived arm agreed with
the VEC kernel's mask arm at 0.0013, i.e. the mask row was the outlier.  It matters beyond the diagnostic arm
now that a coupled-token batch is routed to the mask, so it is fixed in the same change and Flash-Next's two
arms read bit-identical logits after it.

**The op surface.**  `INDEXER_TOPK` and `FLASH_ATTN_QSA` take the column axis (`ggml_flash_attn_qsa_set_vis_col`
-> src[10], `ggml_indexer_top_k_set_vis_col` -> src[8]; absent means column 0).  Updated with them: the
INDEXER_TOPK CPU reference (`ggml/src/ggml-cpu/ops.cpp`, the oracle `test-backend-ops` compares the kernel
against), the meta backend's QSA split-state check, and `test-backend-ops`' `test_indexer_topk_block` (a 3D
cell_pos plus two multi-column cases).  `test-backend-ops -o INDEXER_TOPK` 14/14 and `-o FLASH_ATTN_QSA` 26/26.

**Gates run on the shipped tree `7412af5de` (r451).**  `validate-set.sh` PASS (19 default + 2 optional strict,
credit 0 debt, rung reconciliation 0 unexplained); `gate-qsa-multiseq-purity` PASS (the matrix above);
`test-backend-ops -o INDEXER_TOPK` 14/14 and `-o FLASH_ATTN_QSA` 26/26; the whole set's `all` build at the tip
(exit 0, one build); `check-gen-docs` PASS; `check-shlib-symbols` PASS (24 libraries); coherence text (Qwen4 Q8_0,
128 tokens, seed 42, `temp 0`: `1033c623bb0e` on BOTH the default and the `GGML_QSA_DERIVED_VIS=0` arm -- the
derived/mask equivalence at the text level too); `gate-prefill-logits` PASS at **0.000000 mean KLD / 100.000 %
top-p** on Qwen4-35B-A3B (3 devices `-sm tensor`, `GGML_CUDA_DISABLE_FUSION=1`) **and** on Flash-Next GSQ-IQ3_XXS
(dev 0,2 `-sm tensor`, `--ub 2048`, `GGML_CUDA_DISABLE_CONV_FUSION=1`, i.e. through the qsa3 prefill path).

**The stale base this found, and the re-record.**  The canonical Qwen4 prefill-logit base in
`~/.cache/rdna-boosts/gates` was recorded on 2026-12-06 on build `ebd025ab9`, BEFORE r450's tree moved; both the
r450 and the r451 builds read **0.023012 mean KLD / 93.765 % top-p** against it.  Proved a stale base, not a
regression: a base recorded from the **r450** build on the same point, compared against the r451 build, reads
`0.000000 / 100.000 %` (and r450 against itself, 0.000000).  The canonical base was then re-recorded from the
r451 build.  Flash-Next's base (2026-12-02) needed no such thing -- it PASSes at 0.000000.

**Not re-bought, and why.**  `gate-spec-purity`, `gate-spec-width-band`, `gate-prefill-fairness`,
`gate-prefill-duty`, `gate-mtp-dev-rows`, `gate-hc-fusions`, `gate-ple-conv`, `cross-arch-text` and the
`gate-spec-*` family are qwen4exp-*inert* here: the change only adds a per-sequence select to the derived keys
and the gate above reads bit-identical logits for every shape it covers, single-sequence included (Flash-Next
1x512's derived hash `1af13e19e944870a` is the same on the r450 and the r451 build), so no speculator,
hyper-connection, PLE or prefill-scheduler arm can see it.  `gate-optional-build` (gate 47) is owed only for an
optional re-cut or an amendment to a file an optional artifact patches -- neither applies (nothing in
`optional/` touches the files this change edits) -- but it was run anyway on the pushed release: **PASS**, both
artifacts applied in numeric order on the r451 default tree, the cumulative tree `622d63d7` as recorded, the
`all` target built and 16 shared libraries resolving.

**The release.**  `v18-8e821c729-r451`: 19 default blocks (18 official + `0300`), 2 optional; base
`8e821c729`, tree `7412af5de9258438fc2385bde73d0917278d93d4`, tip
`4e5982efab9c0b04a939c065c357216d7e469f3f`, `optional_tree`
`622d63d7399b3c6077810877cc1fbf3881482c1a` (both optional trees re-derived -- they change with the default tree
they are applied to).  The change is an amendment to block `0012` (the qwen4exp graph seams + the hybrid index
context), message-only for every other block; the re-cut's `From:`/`index` lines move for all of them, as always.

**Release operations.**  `fork-refresh.sh --push --yes`: the fork branch re-cut at `8e821c729` applies strict 19/19,
the applied tree is `7412af5de` and the deterministic tip `4e5982efa`; force-with-lease pushed to the **personal
fork only**, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`4e5982efab9c0b04a939c065c357216d7e469f3f` == `release.json.tip`.  Annotated tag `v18-8e821c729-r451` on the
delivery commit that carries this record, pushed; CI `validate-set` green on both `main` and the tag, and the
Release workflow published the four assets.  The ROCm images are the worker watcher's job on `radiance` (it picked
the tag up on its 20:00 poll and is building).  **`scripts/build-containers.sh --verify-only` is OWED once the
worker reports** -- a push's exit status is not proof (issue #364) -- so the images are not "published" until that
reads clean.

**Not run, and why.**  No cross-arch arm: the only GGUF the gate needs (a qwen4exp model) is on this box, not on
`fingon` (gfx1100) or `halo` (gfx1151), and on RDNA3_0 `qsa3` is off by default, so the kernel set a gfx1100 user
reaches is the VEC path verified here; the issue reply invites @mrkucuk, who has the model on gfx1100 and offered,
to re-run the same gate there as an independent check.

## 261207.020 (policy) -- a local `scripts/validate-set.sh` run is owed only when a delivery patch artifact changes; a file the delivery only READS owes its own check

**The ruling.**  The verification contract treated every file under `patches/` (including `patches/README.md`) and
`CONTRIBUTORS.md` as a code-and-artifact change that owes the set run, which is broader than what the run can
actually observe.  `validate-set.sh` hashes and applies `patches/*.patch`, `rdna-boosts-all.patch`, `release.json`,
`optional/*/*.patch` and `beta/*/*.patch`, and lints their content; the only parts of it that read a
non-artifact are the credit check (`patches/README.md` + `CONTRIBUTORS.md`) and the rung reconciliation
(`patches/FILE-SET-RETIREMENTS.tsv`).  So a register row or a block note was buying a full fresh-tarball apply to
re-prove a tree it could not have moved.  Amended: **`validate-set.sh` is owed when a patch artifact changes**,
and a read-only file owes its own check (`scripts/check-credit.sh`; `scripts/check-rung-file-sets.py` for the
retirement table).  Tier 1 (CI) is unchanged: it still runs the whole thing on every push, which is why the local
obligation can be this narrow.

**Where.**  `AGENTS.md` -> *Verify* (the exemption paragraph) and its *Pick the gate for what you changed* table
(the `validate-set.sh` row split into the artifact row plus two read-only rows), and the same paragraph in
`MANIFESTS.md` -> *Release gates*, so the policy and the contract cannot drift apart.

**Context.**  This session's issue-#448 work touched `patches/README.md` and `CONTRIBUTORS.md` only, and paid a
full `validate-set.sh` for it (PASS, tree `a82e836ba`, 18 official + 1 temporary, both optional strict, credit 0
debt) under the old reading.  The run was harmless and is the last one that reading owes.

## 261207.019 (issue #448 CLOSED, no release) -- the Qwen4/GSQ first-prefill `pool free OUT OF ORDER` abort is r445's pool-lifetime defect seen from a real model: r450 already answers it, PR #449 is superseded and credited, and the tree does not move

**The report.**  [@tmiland](https://github.com/tmiland) filed issue #448 (r442 @ `97fade180`): `Qwen4-35B-A3B-GSQ-RCO`
IQ3_XXS aborts deterministically (3/3) on the FIRST prefill of a ~11k-token prompt, in
`ggml_cuda_pool_vmm::free` -- `freeing 8388608 bytes at offset 0, but the LIFO contract expects the newest allocation
at offset 41975808 (live extent 50364416)` -- reached from `ggml_cuda_mul_mat_id` -> `bf16_src1_buf_del`.  Their
diagnosis is exactly r445's rule, arrived at independently: `pool_stack` tracks only ITS blocks, so top-of-stack is
not top-of-pool, and the r414 in-scope clear covers only a block allocated inside that same fallback; a cross-node
bf16 src1 block (the graph's FIRST allocation) is killed on a later miss/hit while `mul_mat_id`'s three plain pool
temporaries are live above it.  They wrote an equivalent fix (`block_is_at_top(ptr, size)` on the pool iface, the
entry carrying its own pool and `actual_size`, the push sites updated) and published it as draft PR #449.

**Verdict: fixed, and shipped.**  `TODO` #444's repair is in the r450 tree: `pool_stack_pop_dead()` frees a killed
entry only when `is_newest(dev, size)` says the block's END is `pool_addr + pool_used`, otherwise it stays dead and
`pool_stack_release_all()` drains it top-first at graph end; the push sites already record the device pointer and the
`hc_combine_norm` base copy already allocates before its push (`patches/README.md`, `0014` + `0016`; `INVARIANTS.md`
r445).  The reported state is the deferring case by construction: an 8 MiB block at offset 0 against a 48 MiB live
extent cannot satisfy `ptr + size == pool_addr + pool_used`, so the free that aborted cannot be issued.

**Measured on this box (1 x R9700 gfx1201, the reporter's model and serving shape).**  Same GGUF pair (main shard +
`--ple` ngram table), `-ncmoe 39 -lme mirror`, `-b 4096`, f16 K/V, `--spec-type draft-mtp --spec-draft-n-max 3`: a
**16 083-token** prompt prefills in 7 555.74 ms (**2 128 t/s**) and generates 8 tokens, exit 0, with
`GGML_CUDA_POOL_STACK_CENSUS=1` over ~4 000 graphs: **`dead=0` in every one**, the held class is the same
**8.0 MiB bf16_src1 block** as the assert's 8 388 608 bytes, and `grep -c 'OUT OF ORDER|GGML_ASSERT'` reads **0**.
Four arms agree (`-ub 512` and `-ub 2048`; with and without `GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`; `-ot
per_layer_token_embd.weight=CPU`; and a `-ub 4096` `llama-cli` arm at 3 018 t/s).

**The negative control says why the abort does not reproduce here, and that is not a doubt about the fix.**  The same
tree with `pool_stack_pop_dead()`'s `is_newest` check removed (i.e. r442 semantics) rebuilt, and the same arms ran
**clean**: this box has ONE device, so it cannot build the multi-split prefill graph (the reporter's was 6 726 nodes
over 3 splits) in which a stale bf16 block is killed under a live temporary.  The class-level negative test is
`TODO` #444's (`test-llama-archs -a qwen4exp` aborted on the pre-fix build, exits 0 on all nine fixture arches now),
and the reporter's own 3/3 vs 0/3 is the model-level one.

**PR #449 is closed as superseded, not as wrong.**  Its two refinements over the shipped form are recorded in
`INVARIANTS.md` r445 point 6: `is_newest` answers false for a slab wide-band member (theirs: true), which only
defers a wide-served block to the graph-end drain, and `pool_stack_pop_dead` queries the current stream's pool
rather than the entry's (theirs: the entry's own), which can only over-defer across a concurrent-stream boundary.
Neither is reachable on any arm measured here (`dead=0` throughout), so neither justified a re-cut of the tree the
day after r450; the one-line change each is named in that entry if an arm ever shows a deferral that matters.

**No release, nothing published.**  `patches/` is untouched, `release.json` still names `v18-8e821c729-r450`
(tree `a82e836ba`, tip `6e5dcba03`), and nothing was tagged, pushed to the fork or published as an image.  Records
touched: `CONTRIBUTORS.md` (the row), `patches/README.md` (the block note naming the reporter), `INVARIANTS.md` (r445
point 6) and this entry.

## 261207.018 (r450, RELEASED) -- the 261206 re-base is released as `v18-8e821c729-r450`: the four owed gates re-run on the final tree, fork `rdna-boosts` at `6e5dcba03`, the tag pushed, and the campaign retired to `archive/work/`

**The four re-runs (all four PASS on tree `a82e836ba`, recorded with `gate-evidence.sh`).**  They were PASSed on
`dd37bd234` at 14:42-14:56 the same day; the tree moved by one kernel operand, so the ledger asked for them again and
they were paid rather than carried:

* `mtp-four-axis` -- 27B Q8_0, 2 GPU `-sm tensor` (dev 0,2), `draft-mtp-adaptive,ngram-mod --spec-draft-n-max 7`,
  `-n 3000`: none -> draft **34.5/34.0/34.4/35.1 -> 64.5/88.4/105.7/353.8 t/s** = 1.87x/2.60x/3.07x/10.08x, and the
  text is **byte-identical plain == draft on all four axes**.  (The prose hash `5ddc168a77d9` is not the previous
  tree's `b63a09652579`: a `-n 3000` 27B generation is not a cross-run reference -- `TODO` #412 -- and the purity
  claim is WITHIN the run, where it holds 4/4.)
* `gate-spec-width-band` -- 35B-A3B UD-Q4_K_M 3 GPU `-sm tensor`: 4 slots **356.6 -> 392.5 t/s = x1.101** (floor
  1.10), s1/s2 inert, text identical, band fires and cuts to 3.  **Two earlier attempts on the same tree read x1.096
  and x1.022 with every mechanism check green** -- the gate's documented 4-slot spread is +-7 % and the arms swing
  +-12-15 % when a desktop session is open on the primary box; the quiet-box run is the measurement.  A box rule for
  `AGENTS.md` (a timing arm needs an idle box, not just `-t`) follows from it -- the same one the release cycle already
  states for exclusivity, now with a measured instance.
* `gate-prefill-fairness` -- PASS, 0 hard failures; the share criterion's self-check holds all four offline arms (a
  correct capped split passes; the pre-fix ruler, the r373 2:1 bias and `FAIR=0` are all rejected).
* `gate-prefill-duty` -- PASS, 0 hard failures, 0 warnings; duty census 1/16, single-request text identical, all 13
  contended steps capped at the chunk 512, decoder worst gap 92 -> 90 ms, GPU journal clean.

**The release.**  `scripts/fork-refresh.sh --push --yes`: the fork branch re-cut at `8e821c729` from `patches/` applies
strict 19/19, the applied tree == `release.json.tree` (`a82e836ba`) and the deterministic tip is **`6e5dcba03`**;
force-with-lease pushed to the **personal fork only** (`97fade180...6e5dcba03`), and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `6e5dcba036e9d807533fd851ca335fb1a47d760c`
== `release.json.tip`.  Annotated tag **`v18-8e821c729-r450`** on the delivery commit that carries this record, pushed
to the delivery repo.  The ROCm images are the worker watcher's job on `radiance` (it polls for the tag and runs that
tag's `build-containers.sh --push --prune`); `scripts/build-containers.sh --verify-only` is the resolution check and it
must read clean before this is called published.

**The campaign is retired.**  `wip/upstream-rebase-261206/` moved WHOLE to
[`archive/work/upstream-rebase-261206/`](archive/work/upstream-rebase-261206/README.md) (no stub left), its row left
`wip/CAMPAIGNS.md` and a *Closed (r450)* banner took its place, and every record that cited the old `wip/` path now
cites the archive one.  Two items it hands over instead of closing: **lifting the GQA rule's by-name `40`/`72`
exclusion** (now arithmetically unnecessary -- a probe passes -- but a dispatch behaviour change that needs its own
measurement and the maintainer's approval: `DECISIONS.md` D209) and **`TODO` #414**.

### Why the `% 16 == 8` defect cost a day of debugging, in one paragraph

The launch was never upstream's problem: block `0004` had rewritten upstream's `VKQ_C` bound from `DVp` to `DV` while
fixing a *different* row class, and `DV` truncates for exactly the heads `GGML_PAD(hsk, 16) != hsk` -- which were also
the two heads the GQA rule refused by name, so nothing had ever executed the case.  Three things hid it: the wrong
launch is 4.4-4.6x FASTER than the right one, no model on this fleet reaches the shape, and the two arches that broke
were the two whose C tiles take the fp32 arm.  A `static_assert` now ties the accumulator count to the tile span so the
next such row fails the BUILD, and the op matrix carries three mask-less `nb=256` cases (heads 72/40/80) that cross the
dispatch threshold on every arch the release validates.

## 261207.017 (r450) -- `TODO` #446 FIXED: the RDNA3 `VKQ` accumulator count spans the PADDED head (`DVp`), not `DV` -- the mask-less many-query WMMA launch is now numerically correct on gfx1100 and gfx1151 and the op matrix is green on all three arches

**The finding (this session, on the work order in `archive/work/upstream-rebase-261206/HANDOVER-RDNA3-MASKLESS-WMMA.md`).**  The
defect is NOT upstream's #32930 launch and NOT a pad-read or a tail-handling assumption: it is the DELIVERY's own
re-expression of the `VKQ_C` bound in `fattn-mma-f16.cuh`, and it is one operand.  RDNA3's fp32 C tile covers
`T_C_VKQ::J` output columns, so the accumulator count must be `DVp / T_C_VKQ::J` with `DVp = GGML_PAD(DV, 16)` -- which is
exactly the bound the three loops that index `VKQ_C` use (the VKQ mma `i_VKQ_0/T_A_VKQ::I` to `DVp`, the mask rescale
`DVp/T_C_VKQ::J`, the combine `(k00+k1)/(T_C_VKQ::J/2)` to `DVp/T_C_VKQ::J`).  Block `0004` re-expressed upstream's
`DVp % 32 != 0 ? DVp/T_C_VKQ::J : DVp/(2*T_C_VKQ::J)` as a type test on `DV`, to fix the fp32-at-`DV % 32 == 0` rows
(`GREEDY-PURITY.md` §46) -- and `DV` truncates for a `DV % 16 == 8` head: head **72** asked for **5** accumulators of a
**4**-element array and head **40** asked for **3** of a **2**-element one, so the last one landed on whichever registers
the compiler had put next to it.  Upstream's expression was CORRECT for both heads, which is why RDNA4 (whose head-40/72
C tiles are `half2`, i.e. the `DVp/(2*J)` arm) never saw it and every generic RDNA3 row (`DV % 16 == 0`) was unaffected.
That is also why heads 40/72 are exactly the two the delivery's GQA rule had been refusing BY NAME since before anyone
recorded why (`% 16 == 8` is now the measured reason, and it was hiding this same bound).

**The fix** (one line + a `static_assert`, block `0004` which owns `fattn-mma-f16.cuh` -- the handover guessed `0005`; the
re-cut's diff shows the whole MMA kernel is 0004's):

```c
T_C_VKQ VKQ_C[std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]> ? DVp/T_C_VKQ::J : DVp/(2*T_C_VKQ::J)];
static_assert(... ? T_C_VKQ::J == T_A_VKQ::I : 2*T_C_VKQ::J == T_A_VKQ::I, "the VKQ accumulator count must cover DVp ...");
```

`DVp` is a NO-OP for every other row in the set (`DV % 16 == 0`), the dispatch is untouched (no restriction, no head
exclusion, no TILE fallback -- D209's ruling), and the loops were already `DVp`-bounded, so the work per launch is
unchanged: the op-level win is re-measured at **4.39x** (head 72, 4299.24 vs 18888.26 us) and **4.56x** (head 40,
2941.69 vs 13417.59 us) on gfx1201, `test-backend-ops perf -o FLASH_ATTN_EXT`, the perf-list 5776x5776 vision shape.

**Measured (tree `a82e836ba`, the re-cut tree).**  Reproduced first on `fingon`/`halo` (pre-fix: hsk 40 `ERR 0.5710`,
hsk 72 fail, hsk 80 OK -- the magnitude moves run to run because the clobbered register's content is not stable), then:

* **the acceptance**, `test-backend-ops -o FLASH_ATTN_EXT` on ALL THREE ARCHES, `GGML_CUDA_FA_WMMA_256=0` as the control
  and `GGML_CUDA_FA_STAGE_PROBE=1` as the non-vacuity check: gfx1201 **7763/7763**, fingon gfx1100 **7699/7699**, halo
  gfx1151 **7699/7699**, exit 0 / 2-2 backends on each; the three mask-less `nb=256` `hsk=72/40/80` cases pass on both
  RDNA3 arches, the default arm names `MMA_F16` and the control names `TILE` (3/3 pass both arms, all three arches).
* **the localisation sweep** (a temporary 12-case probe on `fingon`, reverted -- T-10): `nb` 128/129/192/256, `kv`
  256/257/5776, `nh` 4/16, `type_K/V` f16/bf16/q8_0 at heads 40 and 72 plus head 96 -> **1826/1826** mask-less cases
  pass.  The failure was never a tail-tile or a pad-read question: it moved with `% 16 == 8` and nothing else.
* **`gate-prefill-logits`** canonical point **0.000000 / 100.000 %** -- bit-identical, the statement a kernel-internal
  array bound owes (no delivery model reaches MMA at head 40/72); the two points still owed from r447 are recorded from
  this green tree: `--ub 4` (budgeted ch16) **-0.000000 / 100.000 %** and `--ub 1` (budgeted ch4) **0.000000**.  The
  `--family-switch` mode is NOT the instrument here and was not re-recorded: the chooser and the instance set are
  byte-identical (the hunk is the accumulator declaration inside the kernel), the box's family-switch base belongs to the
  r444 `GGML_CUDA_FA_RDNA4_GQA_STOCK=0` arm, and a text/KLD arm cannot see this class anyway (r450, D209).
* **`gate-spec-purity`** PASS (27B Q8_0, 3-device `-sm tensor`, `-n 512`): plain == draft-mtp on q8_0 AND bf16, all four
  axes each, width-purity maxdiff **0**.
* **text**: coherence `1c5d32ac537d` (4B 3-GPU) and the 9B `-sm layer` arm **`aa6691ba9089`** on gfx1201 (dev 0/1/2),
  fingon and halo -- both unchanged, as they must be: the fix cannot reach a head a delivery model uses.
* **the mechanism ladder**: `validate-set` PASS (strict 19/19 -> `a82e836ba`, both optional artifacts strict alone
  `c8546ece1`/`e7c66a972` and cumulative `4e861bb6f`, rung file-sets 0 unexplained, credit 0 debt), `gate-optional-build`
  (gate 47) PASS on the cumulative tree, `check-gen-docs`, `check-shlib-symbols` 24/24, `check-credit`,
  `check-rung-file-sets`.

**A follow-up finding, not taken (needs the maintainer's call).**  With this fix, the delivery's GQA rule's
`Q->ne[0] != 40 && Q->ne[0] != 72` name exclusion is no longer required by ARITHMETIC: a temporary probe that lifts it
(head 40/72/80, masked GQA 8 Q heads x 4, `kv=256 nb=64`) names `MMA_F16` and reads **3/3, 2-2 backends** on gfx1100 where
the pre-fix build cannot.  Lifting it moves masked prefill attention at those two heads from TILE to WMMA (a win) and is a
DISPATCH behaviour change, so it is a decision with its own measurement (`gate-gqa6-fold`/prefill-logits/perf on the heads
that reach it), not a rider on this repair.  `archive/work/upstream-rebase-261206/HANDOFF.md` §4 carries it.

**Not re-bought on this tree, and why (the ledger says so).**  The previous tree's `mtp-four-axis`, `gate-spec-width-band`,
`gate-prefill-fairness` and `gate-prefill-duty` rows are NOT re-run here: the delta is one operand in a register-array
bound that is a NO-OP for every row with `DV % 16 == 0` (the band is heads 128/256, the arms are dense 4B/27B and the
MoE 35B, no server or admission code is touched), and the three direct oracles that WOULD see a leak -- the canonical
prefill-logit point (bit-identical), the coherence text and the 9B cross-arch text (both unmoved) -- are green.  They
stand recorded against `dd37bd234`; `scripts/gate-evidence.sh check --tree a82e836ba… --gate <name>` will report them
owed for the release, which is the honest state and the release step's call, not this session's.

**The cut.**  Folded into block `0004` (`git apply --3way` + `--amend`), `git rebase --onto tmpfix b7b9aa753
rebase-261206/set` (14 commits, clean), the same change as its own commit on `rebase-261206/carry` (`95f276678`) so both
chains are ONE tree: **set == carry == `a82e836ba6ee12be3e134320675832df06c355f5`**.  `make-patches.sh` -> optional
artifacts re-cut on the new tree (I re-created the `opt0100`/`opt0101`/`optcum` helper branches on the new tip) -> a fresh
clone at `8e821c729` + `apply-all.sh` gives the deterministic tip **`6e5dcba03`**, and `release.json` is written
`v18-8e821c729-r450`, `tree a82e836ba`, `tip 6e5dcba03`, `optional_tree 4e861bb6f`.  **Nothing tagged, nothing pushed to
the fork, no image published**: the release cut is `HANDOFF.md` §2 and still needs the maintainer's go-ahead.
`INVARIANTS.md` r450 (the repair), `DECISIONS.md` D209 (what shipped), `patches/README.md` (the `0004` note), `TODO.md`
#446 closed.

## 261207.016 (r450 addendum) -- `DECISIONS.md` D209 is DECIDED: fix the mask-less many-query WMMA launch properly for RDNA3_0 AND RDNA3_5 (no restriction, no head exclusion); the work order is `HANDOVER-RDNA3-MASKLESS-WMMA.md`

**The ruling (the maintainer, 2026-12-07).**  The `% 16 == 8` head defect recorded in `.015` is fixed PROPERLY on both
RDNA3 arches -- the mask-less many-query launch must be numerically correct on gfx1201, gfx1100 and gfx1151 and keep
its measured 4.4-4.6x op-level win.  The two "restrict it" options in D209 are ruled OUT; a restriction, a head
exclusion or a TILE fallback for those heads is not the answer, and if the evidence says the wide launch cannot be
made correct on RDNA3 for a `%16 == 8` head, that is a finding to report and ask about, not a decision to take.

**The pattern that scopes it** (a 12-head temporary probe on `fingon`, added next to the shipped mask-less cases and
reverted): the failing heads are exactly **`hsk % 16 == 8`** -- 40 (0.5809/0.6551) and 72 (0.3986/0.4288) fail on
gfx1100 and gfx1151, 64/80/96/112/128 pass, and 48/56/88/104/120 are not supported by the backend at all.  Qwen3-VL's
production head is 72, and 40/72 are exactly the two heads the delivery's GQA rule refuses by name -- which is now a
measured reason instead of folklore, and a lead on the mechanism (the head-padding/tail handling of the wide
`ncols1 = 64, ncols2 = 1` instance on RDNA3).

**The handover** is `archive/work/upstream-rebase-261206/HANDOVER-RDNA3-MASKLESS-WMMA.md`: the repro and its two `-p`/pairing
traps, what is already proved (the tile control is 2/2 green on every arm, RDNA4 is correct, `get_ncols2()` returns 1
for a mask-less op, the pad machinery and the `AMD_WMMA_256B_AVAILABLE` blocks to read first), the instruments that
already exist, the sweep plan (`nb` 128/129/192/256, `kv` 256/257/5776, `nh`/`nr23`, three K/V types), the three
shapes a real fix can take (the pad read, the RDNA3 tail handling, the instance/config selection **within** the MMA
family), the gate ladder (the op matrix on all three arches is the acceptance; a dispatch/instance change also owes
`gate-prefill-logits --family-switch`, `gate-spec-purity`, the coherence and 9B cross-arch text arms, and the
`gate-gqa6-fold` arm if `ncols2` selection moves), the fold/re-cut/regenerate flow with the `opt0100`/`opt0101`/`optcum`
helper branches already in `~/llama.cpp`, and the stop conditions.

**State unchanged and clean at the hand-over:** set == carry on tree `dd37bd234`, tip `67b941181`, both optional
artifacts cut against it, delivery repo pushed (`764c6376` → this entry), `TODO` #446 still OPEN, nothing tagged,
nothing pushed to the fork, no image published.

## 261207.015 (r450) -- the mask-less many-query WMMA numeric arm lands in block `0004` AND IT FINDS A RELEASE BLOCKER: that launch is numerically WRONG on gfx1100 and gfx1151 at head 40 and 72 (`TODO` #446 stays OPEN, `DECISIONS.md` D209 is the stop-and-ask)

**What was owed and what was added.**  `test-backend-ops`' CORRECTNESS list stopped at `nb = 65` for a mask-less
attention, so the launch upstream #32930 newly enables on AMD (`!mask && nb >= 128` with a head <= 256 takes the WMMA
kernel's wide `ncols1 = 64, ncols2 = 1` launch) had no numeric arm -- the vision shapes that reach it live only in the
`perf` list, which validates nothing.  Three mask-less cases at `nb = 256`, `kv = 256`, F16 K/V, `prec = f32`, on
`hsk = 72 / 40 / 80` (Qwen3-VL, and 40/72 -- the two heads the GQA WMMA rule refuses by name) now sit in the
correctness list.  `tests/test-backend-ops.cpp` is block `0004`'s, so the block is amended (tree `dd37bd234`, tip
`67b941181`, both optional artifacts re-cut against it, `validate-set` green: strict 19/19, rung file-sets 0
unexplained, credit 0 debt).

**Gates on gfx1201 (PASS).**  `-o FLASH_ATTN_EXT` exit 0, 2/2 backends, and the census names the mechanism: all three
new cases take `kernel=MMA_F16` with the default and `kernel=TILE` under `GGML_CUDA_FA_WMMA_256=0`, both arms against
the CPU reference.  Cross-arch TEXT is unchanged: the 9B Q8_0 `-sm layer` arm reads **`aa6691ba9089`** on gfx1201,
`fingon` (gfx1100) and `halo` (gfx1151), both boxes rebuilt from this tree **in parallel**.

**THE FINDING (release blocker).**  The same three cases on the two RDNA3 boxes:

| arch | hsk=72 | hsk=40 | hsk=80 |
|---|---|---|---|
| gfx1201 | OK | OK | OK |
| gfx1100 (`fingon`) | **FAIL ERR 0.3986** | **FAIL ERR 0.6551** | OK |
| gfx1151 (`halo`) | **FAIL ERR 0.4288** | **FAIL ERR 0.6154** | OK |

`GGML_CUDA_FA_WMMA_256=0` reads **2/2 backends passed** on every arm on both boxes, so the reference is sound and the
WMMA launch is the defect -- and because RDNA4 is correct and the failing heads are exactly the two the delivery's own
GQA rule excludes (`!= 40 && != 72`, absent from the mask-less rule), the likely mechanism is the head-40/72 pad path
under the wide `ncols1 = 64` launch on the RDNA3 instances, not upstream's arithmetic.

**Why it blocks.**  The rule is NEW in this re-base: before it, no AMD build ever selected this launch (every chooser
rule returning `MMA_F16` on AMD required a mask), so the tile kernel served these shapes correctly.  Shipping this tree
would turn a correct vision-encoder attention into a wrong one on two of the three validated arches.  **Nothing in the
dispatch was changed**: `DECISIONS.md` **D209** records the three candidate fixes (restrict the rule to RDNA4 -- the
D112-option-1 precedent; exclude heads 40/72 on every arch; or fix the RDNA3 pad path) and the maintainer decides.
`TODO` #446 therefore stays OPEN with the measurement attached, which is what the numeric arm existed to produce.

**Re-run on the FINAL tree (`dd37bd234`), so every recorded PASS names it:** `gate-prefill-fairness` **PASS**
(15/15 steps judged, 0 uneven, worst ratio 1.00) and `gate-prefill-duty` **PASS** on all three shapes (dense 4B 1 GPU,
27B + `draft-mtp-adaptive,ngram-mod` 2 GPU `-sm tensor`, 35B-A3B `-ncmoe 40 --host-experts pool` 3 GPU) -- the delta
from `1262468c` is `tests/test-backend-ops.cpp` only, so these confirm rather than re-buy.  Also on this tree: the MTP
four-axis protocol on the dense 27B (none -> draft `35.91/35.56/36.02/36.28` -> `68.79/93.04/116.56/358.56` t/s, i.e.
1.92x/2.62x/3.24x/9.88x, acceptance `0.56194/0.63679/0.73588/0.90112`, prose byte-identical `b63a09652579`),
`gate-spec-width-band` **PASS** (4 slots 330.5 -> 386.5 t/s = x1.169, s1/s2 inert), `check-gen-docs` OK,
`check-shlib-symbols` 24/24, `check-credit` 0 debt and the rung file-sets **0 unexplained**.  Still owed:
`gate-prefill-logits.sh --ub 1` / `--ub 4` (neither point has a base file, so each needs a `--record` first).

## 261207.014 (`TODO` #445 CLOSED, `DECISIONS.md` D205 CONFIRMED BY MEASUREMENT, r451) -- the qwen4exp PLE conv, three arms at op level: the delivery's fold is at prefill parity with the unfused chain and +3.6 % at decode, while upstream's `im2col`+`MUL_MAT` form is a 4.2-4.7 % prefill LOSS

**Why it was owed.**  D205 (the maintainer, 2026-12-06) kept the delivery's 4-tap PLE conv graph and declined
upstream `7dca4a8da` (#33380)'s `im2col` + one `MUL_MAT` form, on the rule that dropping measured code because
upstream reshaped its own is not on the table -- and then owed the measurement that the decline is right, because
only the delivery's form had ever been measured.  All three forms are bit-identical in TEXT by construction, so a
text hash cannot see this class: the oracle has to be op level.

**The arms** (one build each, same long-lived source path; A2 is `8e821c729`'s PLE block -- graph **and** the 3-D
`[kern,1,hc_dim]` weight -- restored into `src/models/qwen4exp.cpp` and reverted after): **A1** the delivery's fold
(`PLE_CONV_DIRECT C=8192 T=512 H=9 K=4 dil=3` in the census), **A2** upstream's `im2col` + `MUL_MAT` + `permute`
(no census line: the matcher cannot fire), **A3** the unfused reference (`GGML_CUDA_DISABLE_CONV_FUSION=1`).
qwen4exp 35B-A3B Q8_0 (55.86 GiB), 3 GPU gfx1201 `-sm tensor`, `llama-bench -p 512,2048 -n 64 -r 6`,
`ROCBLAS_USE_HIPBLASLT=0`.

| arm | pp512 | pp2048 | tg64 |
|---|---|---|---|
| A1 delivery fold | **2881.70 ± 63.95** | **2849.50 ± 35.56** | **95.64 ± 1.89** |
| A2 upstream `im2col`+`MUL_MAT` | 2752.76 ± 35.03 | 2733.85 ± 17.95 | 95.41 ± 1.66 |
| A3 unfused | 2905.24 ± 39.45 | 2848.00 ± 16.45 | 92.30 ± 1.62 |

**Verdict: keep the delivery's fold, adopt nothing, close the row.**  Upstream's form loses **4.2-4.7 %** of
prefill (`pp2048` 2733.85 against 2849.50) because its `im2col` materialises a `[kern, n_tokens, hc_dim]` buffer
and then runs a matmul whose reduction depth is `kern = 4`; the fold is **at parity** with the unfused chain at
prefill (2849.50 vs 2848.00, i.e. inside the noise -- a 512-2048-token pass is 180-750 ms and the saved launches
are a few µs each) and **+3.6 %** at decode (95.64 vs 92.30), where at T=1 the conv IS the launch count (~120
per token for 9 hc layers).  The **hybrid matcher the row offered is not owed**: it would only fire on a graph
this delivery does not build, so it is dead code by construction -- that is the difference between the two
endpoints the row names, and the measurement is what says which one is real.
Text oracle: all three arms read `5ef7fabe32cc` (60 chars, same prompt/seed, `-n 8`), and the census line is the
non-vacuity check.  Record: `benchmarks/2026-12-07-ple-conv-two-form-ab.md`.

## 261207.013 (`TODO` #449 CLOSED, `INVARIANTS.md` r449) -- a `supports_op`/`offload_op`/`supports_buft` narrowing is a CAPABILITY change, so the ladder gains a MODEL-LOAD arm (docs only)

**The gap it closes.**  HOP-6's upstream `3fcb10c06` (#33190) made both backends' `GGML_OP_SSM_CONV` probe reject
the **F16** `blk.1.ple_conv1d.weight`; the loader then had no buft for it and **Qwen4-35B-A3B would not load** until
HOP-7 fixed the placement hint.  `test-backend-ops` builds its own tensors, so no ladder arm up to it saw the break --
the first thing that tried to load the model was `gate-ple-conv.sh` at the NEXT hop.  (The hint fix itself is already
in the set: upstream's own `GGML_OP_MUL_MAT` line arrived with the base.)

**What landed.**  `AGENTS.md` -> *Pick the gate for what you changed* gains the durable row: a `supports_op` /
`offload_op` / `supports_buft` NARROWING is a **capability** change, and the oracle for a capability is a **load /
graph placement** -- one `llama-cli -m <a model whose weight type or op form the narrowing now rejects> -n 1
--single-turn`, plus `GGML_SCHED_DEBUG=2` when the question is which backend a node landed on; an op matrix is not
evidence about it.  `archive/work/upstream-rebase-261206/PROCEDURE.md` §5.1 gains ladder step **5b** for the next re-base (when
the hop's upstream commits narrow a capability).  `INVARIANTS.md` r448 records the fact.  A docs-only change owes no
gate (`AGENTS.md` -> *Verify*).

## 261207.012 (`TODO` #450 CLOSED, `DECISIONS.md` D206 CLOSED, `INVARIANTS.md` r448) -- the `share split` ruler: a capped tail slot and an uneven split print the same NUMBERS and are different FACTS, so the criterion is judged against the split's own fair share and the arrival race is discarded instead of tolerated

**The defect (a ruler that lied, ~40 % of runs).**  `scripts/gate-prefill-fairness.sh`'s HARD `share split` check
required >= 80 % of the two-prompt steps to print two budgets within 1.05 of each other, and failed **4 of 9** full
runs on the HOP-9 tree and **3 of 8** on the HOP-8 tree -- and the same `10/13 = 77 %` (worst 129.00) on the r376
control build a release earlier -- i.e. not a property of the code under test.  The `-lv 5` census names the
mechanism: one request arrives a whole 2048-token window before the other (its first step prints `id0 budget = 2048`
-- ONE active slot holding the window), the pair never re-syncs, and the tail then prints `917/1131`, `516/1532`,
`4/516`.  Every one of those is `min(remaining, share)`: a slot with 916 tokens left is GIVEN 916.  Eleven even
steps of fourteen is 79 %, and the gate was red on a correct max-min split.

**The repair (the maintainer's ruling, option b: fix it properly and remove the drift).**  `scripts/
gate-prefill-fairness.py` only -- no block moves, the tree does not change:
* each step is judged against **the split's own fair share** (the largest budget in that step, which is what an
  uncapped slot receives): every slot whose remaining prompt is >= that share must have received it (one token of
  integer-truncation slack), and a slot BELOW it is a **capped** tail slot that must have received exactly what it
  had left (`budget == left` within one token) -- checked, not excused.  A step that hands EVERY slot (about) the
  whole window is the slot-order fill.  **No step may be uneven**, so the 80 %-of-steps floor is retired: it existed
  only to absorb the capped steps this rule judges exactly;
* `left` is reconstructed gate-side from the census's own `added` counts plus each response's `timings.prompt_n`,
  which is why this is a gate change and not a server change;
* **the arrival race is discarded, not tolerated**: `measure_share` drops a pair whose FIRST step carried one slot
  and re-runs it on fresh texts (up to four attempts).  Six of the ten certification runs hit the race;
* `share_split_pre()` keeps the PRE-fix criterion, used only by `--self-test`, which replays both against three
  synthetic censuses -- the measured tail shape (repaired: 0 uneven of 14), the r373 2:1 order bias (reject 4/4) and
  the FAIR=0 whole-window fill (reject 4/4) -- and REQUIRES the pre-fix criterion to fail the correct run
  (`11/14 = 79 %`).  The live FAIR=0 arm must also fail `share split`, not only `admission`/`fairness`.

**Gates (tree `1262468c`, `gate-evidence.sh` records both).**  `gate-prefill-fairness.sh` **10/10 consecutive full
runs PASS**, every one reading `15/15 step(s) judged, 0 uneven, median 1.00, worst 1.00`; `--self-test` **PASS**,
rejecting the unfixed arm on `admission`, `fairness` AND `share split`.  `gate-prefill-duty.sh` **PASS** on the dense
4B (1 GPU: 15 -> 127 tokens, 8.5x, stretch 2.05x), the 27B Q8_0 + `draft-mtp-adaptive,ngram-mod` (2 GPU
`-sm tensor`: 52 -> 399, 7.7x, stretch 1.76x, acceptance 0.93012 both arms) and the 35B-A3B Q8_0
`-ncmoe 40 --host-experts pool` (3 GPU: 15 -> 138, 9.2x, stretch 2.02x) shapes -- single-request text byte-identical
in every arm, GPU journal clean.

## 261207.011 (campaign closeout prepared) -- the four rows that close the 261206 re-base are written up as `CLOSEOUT.md`, and `HANDOFF.md` §4 points at it

**Scope fixed by the maintainer (2026-12-07):** the campaign is done when **`TODO` #445, #446, #449 and #450 are fixed
and closed**, and **`#454` is closed by policy** (an upstream-PR candidate is a `upstream/` artifact recorded in
`upstream/README.md`, never an open `TODO` row — entry `261207.010` above does that move).

`archive/work/upstream-rebase-261206/CLOSEOUT.md` is the single page the next session works from: per row, the reproducer, the
oracle and its pass criteria, the block that owns the file, the recording obligations and the stop conditions —

* **`#450`** / `DECISIONS.md` D206: the `share split` criterion repaired to the split's own fair share + the tail step
  (with the arrival race closed), `--self-test` rejecting the pre-fix criterion, **10/10** runs and a `FAIR=0` control
  that still fails.
* **`#446`**: mask-less `nb >= 128` cases at `hsk = 72/40/80` added to `test-backend-ops`' **correctness** list (they
  exist only in its `perf` list today, which validates nothing) — block `0004` — then the matrix on gfx1201 and
  cross-arch, with `GGML_CUDA_FA_WMMA_256=0` as the control and the probe line as the non-vacuity check.
* **`#449`**: an `AGENTS.md` -> *Pick the gate* row making a `supports_op`/`offload_op`/`supports_buft` narrowing a
  CAPABILITY change whose oracle is a model load, plus the per-hop ladder line (the HOP-7 hint fix itself is already in
  the set — upstream's own line arrived with the base).
* **`#445`**: a three-arm **op-level** A/B on the qwen4Exp PLE shape (the delivery's fold, upstream's `im2col` +
  `MUL_MAT` graph, and the unfused reference) with a census per arm, then either a hybrid matcher or a retirement —
  and **the retirement is a stop-and-ask**, because it drops measured delivery code.

It also carries the r447 gates still owed on tree `1262468c` (MTP four-axis, the FA matrix and cross-arch, `-ub 1`/`-ub 4`
KLD, `gate-spec-width-band`), and the release stop reminder.  Nothing in this entry changes the tree: `1262468c` /
tip `e87002da4`, nothing tagged or pushed to the fork.

## 261207.010 (`TODO` #454 CLOSED) -- an upstream-PR candidate is recorded in `upstream/`, never as an open `TODO` row

**The policy, made explicit** (the maintainer, 2026-12-07): a `TODO.md` row is delivery work.  An upstream-PR candidate
is a `upstream/<name>/` artifact -- `README.md` + `UPSTREAM-PR-<name>.patch` -- and `upstream/README.md`'s table is its
state record (the master commit it was cut against, what was measured, what is still owed before filing).  So a `TODO`
handle that points at one is **closed by that move**, and `#454` -- the upstream half of the `#453` graph-replay fix --
closes here: the candidate has been in `upstream/graph-replay-src-type/` since r446 (`git apply --check` clean at
`8e821c729`, mechanism measured on the delivery tree, not yet built on unadulterated upstream, which is all it owes
before filing) and its row now says exactly that.  `upstream/README.md`'s header carries the rule, and `TODO.md` carries
no upstream-PR item any more.  The next free handle is `#455`.

## 261207.009 (r447, `DECISIONS.md` D207 AMENDED) -- the delivery's `--spec-draft-mtp-vocab` re-lands BESIDE upstream's `d2t` trim with a three-way precedence, and the series loses its add-then-delete churn

**The ruling.**  D207 retired the delivery's runtime subset on the premise that upstream's data-driven `d2t` table
subsumes it.  It does not: `d2t` needs the file to ship a trimmed head plus the table (and **no GGUF on this box carries
one**, so that arm is inert here), while the flag is a runtime cutoff that works on any file.  The maintainer's decision
(2026-12-07, r447): **both ship, the explicit flag wins, `d2t` is the default on a file that carries it, full vocabulary
otherwise** -- and one graph never runs two scatters.  D207 is AMENDED (the row keeps the retirement's reasoning as the
record of what was decided at HOP-10 and why it changed).

**The series, cleaned.**  The retirement had been spread over `0014` and `0016` (the re-cut attributed each deletion to
the last block that touched the file), which read as add-then-delete and left rungs `0012`-`0015` without the type they
referenced.  Now: `0000` no longer declares an empty `struct llama_mtp_draft_vocab { };`; `0012` defines the real type
and owns the seams (params, context field, graph params/context pointer, mutex+cache, the ctor **precedence and
census**, the qwen4exp and gemma4-assistant scatters); `0013` owns the subset builder, the `common/speculative.cpp`
wiring, the qwen35/qwen35moe graph precedence and the restored `tests/test-mtp-draft-vocab.cpp` (+ its CMakeLists entry
-- the test now lives with its feature instead of being added in `0000` and deleted in `0013`); `0014` keeps the
`common/common.h` field, the `llama-graph.cpp` initialiser and the `--fit` assignment; `0016` carries **no** MTP-vocab
deletion; `0017` adds the option row (env alias `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB`) and the regenerated docs.
`grep mtp_draft|mtp_vocab patches/` now reads **0 deletions** across the whole series.

**The genuinely new piece: a runtime subset of an already-`d2t`-trimmed head.**  On such a file head row *i* is draft
token `d2t[i]`, so the subset is the first `N` DRAFT rows, its scatter ids are the **mapped** token ids (a `<= n_vocab_out`
readback once at context creation -- no per-token cost, no new op), the merge-order guard runs on the mapped ids, and the
trade-off inequality becomes `N * n_devices < d2t->ne[0]`.  A file whose MTP block carries its own
`nextn.shared_head_head` is still declined, with the census naming the `d2t` fallback (`INVARIANTS.md` r447 item 4).

**The `d2t` fixture (arms A/B were unreachable otherwise).**  `wip/spec-draft-mtp-vocab-relaunch/make-d2t-fixture.py`
builds an MTP-ONLY draft GGUF from the stock 4B (metadata verbatim, the whole NextN layer, `token_embd`, `output_norm`)
plus a trimmed `output.weight` (65536 rows of `token_embd` starting at row 1000) and a `d2t` I64 table naming that
mapping -- deliberately **not** the identity, so a consumer that scatters with the ROW index instead of the mapped id
lands every logit on the wrong token.  Fixture: `~/.cache/rdna-boosts/fixtures/qwen35-4b-d2t.gguf`.  It must be
MTP-only because upstream applies the trim only when `nextn_flags().trunk != 0` (a full file's `output` is the TARGET
graph's head too).  Used as `-md <fixture> --spec-type draft-mtp` with the stock 4B as target.

**Acceptance matrix** (build of the folded set at tree `1262468c`; text arms take NO `-lv`, census arms `-lv 4`).

| arm | file / flag | verdict |
|---|---|---|
| A | `d2t` fixture, no flag | **PASS** -- census `mtp_draft_vocab: d2t draft-vocab trim (draft_vocab_size = 65536)` (no `result_output_mtp_vocab` node), draft acceptance **0.14894**, text `b065f37593b3` == the plain arm on the same fixture.  Needs `-sm layer`/one device: under `-sm tensor` upstream's own 3-D `d2t` scatter aborts in the meta backend (`INVARIANTS.md` r447 item 6, reported, not caused here) |
| B | `d2t` fixture, `--spec-draft-mtp-vocab 32768` | **PASS** -- census `runtime subset of 32768 rows, mapped through the file's d2t table`, draft acceptance **0.09259** (the mapping is the oracle: a row-index scatter reads ~0), text `b065f37593b3` == plain.  Also runs under `-sm tensor` with the **same** acceptance, where arm A cannot |
| B-control | same file, `N = 131072` (> the trimmed head's rows) | **PASS** -- `declined; using the file's d2t draft-vocab trim` and the acceptance returns to arm A's **0.14894** exactly (same `-n`), i.e. the documented fallback order |
| C | Qwen3.5-4B (no `d2t`), `--spec-draft-mtp-vocab 98304 --spec-draft-n-max 7` | **PASS** -- census `runtime subset of 98337 rows` (98304 + 33 control ids), acceptance **0.86667**, and `--spec-type none` == `draft-mtp` **byte-identical** (`b065f37593b3`) |
| D | same file, no flag | **PASS** -- census `full vocabulary (no subset requested, no d2t)`; the default path's text is `1c5d32ac537d` on the coherence arm, byte-identical to tree `3f0c644c` |

`tests/test-mtp-draft-vocab` (restored) **PASS** on the 4B: 42 checks, `-inf` exactly outside each context's subset and
finite logits identical to the full head (max |diff| **0**), contexts with different `N` and a concurrent-creation arm.

**Cut.**  `make-patches.sh` -> fresh apply at `8e821c729` -> deterministic tip **`e87002da4`**, tree **`1262468c`**;
both optional artifacts still apply **strictly** with unmoved sha256, producing trees re-anchored (`0100` `fa552ca6`,
`0101` `a4d48fcc`, cumulative `1380282c`).  `validate-set` PASS (0 unexplained in the rung file-set check after
the D207 rows were replaced by three *move* rows for the test file, credit 0 debt, closure/syntax at parity),
`check-gen-docs`, `check-credit`, `check-rung-file-sets` green; coherence `1c5d32ac537d`, `gate-prefill-logits`
0.000000 / 100.000 %, `gate-spec-purity` PASS (plain == draft-mtp on q8_0 **and** bf16, 3-device `-sm tensor`, every axis plus the
width-purity arms at maxdiff 0), gate 47 PASS on the cumulative optional tree `1380282c`, and `check-offline-tests`
back to its pre-existing verdict: the delivery's own tests green, four arms exempt (packages this box lacks) and ONE
red = `TODO` #414.  **Not re-run on this tree:** the FA matrix and the cross-arch text arms ran on the `#453` tree
(`3f0c644c`, recorded there) -- this change only adds a graph branch an MTP draft context reaches, so a plain arm's
graph is byte-identical, but the release owes both on the final tree.

**Owed / open.**  Nothing is tagged, pushed to the fork or published -- the release stop stands.  Two items for the
maintainer: (a) upstream's `d2t` scatter aborts on this delivery's `-sm tensor` split (pre-existing, no `d2t` file on
the box had reached it); (b) a `d2t` file whose MTP block has its own `nextn.shared_head_head` would need the subset
built from that head -- declined today, and the census says so.

## 261207.008 (`TODO` #453 CLOSED, `INVARIANTS.md` r446) -- the graph RESTORE: a captured graph's replay identity did not compare a SOURCE's TYPE, so two types with the same block geometry replayed each other's dequantisation (NaN / ERR ~0.5 in `-o MUL_MAT_ID` with graphs ON)

**The defect, measured.**  `test-backend-ops -o MUL_MAT_ID` reads **1504/1506 with graphs ON** and 1506/1506 with
`GGML_CUDA_DISABLE_VERIFY_GRAPHS=1` or `GGML_CUDA_DISABLE_GRAPHS=1` (the arms the `TODO` row already had).  The
`GGML_CUDA_GRAPH_TRACE` + a per-compute key trace (a temporary instrument, reverted) named the mechanism exactly:
the single-node graph entry keyed `{out, n_tokens=3, as->data, shape_sig}` was **captured** during the `iq3_s`
`n=3 b=1` case and **replayed** for the `q3_K` `n=3` cases — and the guard's own stored-property dump read
`as: type=q3_K nb0=110` against a stored `as: type=iq3_s nb0=110`.  **iq3_s and q3_K are both 110 bytes per
256-element block**, and f16/bf16 are both 2 bytes per element, so `data`, `ne` and `nb` all matched and only the
TYPE differed — and `ggml_cuda_graph::src_properties` did not carry the type.  The replay therefore ran the
captured case's kernel (and its dequantisation) over the other case's bytes: NaN where a signed 6-bit dequant
read a 4-bit block, ~0.5 where an f16 kernel read bf16.  `test-backend-ops` recycles its context and backend
buffer ADDRESSES across cases, which is what makes two unrelated cases collide on one cache entry at all; the
skipped-slot (`skip=1`) cases only STARTED running on CUDA when upstream `d27064223` removed the exclusion (HOP-11),
which is why this state was never reachable before the re-base.

**The fix (capture/replay IDENTITY, no kernel touched).**  `src_properties` gains `enum ggml_type type`;
`ggml_cuda_graph_props_store` records it and `ggml_cuda_graph_props_match` compares it.  `data` + `type` + `ne` +
`nb` is the complete set of source properties a ggml-cuda dispatch reads (`ggml_is_quantized`, `blck_size`,
`ggml_needs_scale` and the dequant family are all functions of the type).  Folded into the last block that touches
each file: **`0012`** (`ggml/src/ggml-cuda/graph.cuh`) and **`0016`** (`ggml-cuda.cu`); `rebase-261206/carry` carries
the same change as its own commit so a future hop cannot revert it.

**Gates (all on the new tree `3f0c644c`).**  `-o MUL_MAT_ID` **1506/1506 on each of the three ROCm backends, exit 0**
(the full matrix WITH graphs on — the gate the `TODO` row named), `-o MUL_MAT_ID -p type_a=f8_e4m3` **111/111 x3**
unchanged and the r414 arm (`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16`) **111/111 x3**; `validate-set.sh` PASS (strict 19/19
on a fresh tarball at `8e821c729` → tree `3f0c644c`, both optional strict, rung file-sets **0 unexplained**, credit
0 debt); coherence **`1c5d32ac537d`** (unchanged); `gate-prefill-logits` **0.000000 / 100.000 %** against the existing
base, journal clean; cross-arch **`aa6691ba9089`** on gfx1100 + gfx1151, both boxes rebuilt from this tree in
parallel; `check-gen-docs`, `check-credit`, `check-shlib-symbols` (24 libraries) green.

**The fix costs nothing in production, measured.**  A 200-token decode (4B Q8_0, 3 GPU, `-sm tensor`) prints the
IDENTICAL graph census before and after: `direct=777 replay=26715 capture=390 properties_changed=6`, i.e. the new
compare adds no recapture on a real graph (a model's weight types are fixed per tensor), and the generated text is
byte-identical.

**The cut moved.**  `make-patches.sh` → fresh apply at `8e821c729` → deterministic tip **`1f72a2987`**, tree
**`3f0c644c`**; the two optional artifacts still apply **strictly** and their sha256 is unchanged, with the producing
trees re-anchored (`0100` `a697355b`, `0101` `6bf5b2f9`, cumulative `524c59fd`).  `release.json` re-written.

**Owed and rowed.**  The same gap exists in unadulterated upstream at `8e821c729` (its `node_properties` records the
same `data`/`ne`/`nb` and memcmps the whole property struct), so `upstream/graph-replay-src-type/` carries the
candidate and `TODO` #454 tracks filing it.  Nothing tagged, nothing pushed to the fork, no container publish.

## 261207.007 (handoff) -- the session's records are committed and `HANDOFF.md` is rewritten for a cold start: the cut is prepared and STOPPED, `TODO` #444 is closed, and two fix orders (`#453`, `#450`/D206) are the next session's work

**Nothing about the cut changed here** -- base `8e821c729`, tree `78c2187e`, tip `5a982b991`, 18 official + `0300`,
2 optional; nothing tagged, nothing pushed to the fork, no container publish (the pause contract).  This entry records
the handoff's shape so the next session starts cold without inference:

* **`HANDOFF.md` rewritten** (§0 state + the tree/tip table, §1 what is done with the tree each verdict was recorded
  against, §2 the release-stop commands, §3 a two-minute state check, §4 the two fix orders with their reproductions
  and gates, §5 verdicts that need no action, §6 the box rules paid for in this session).
* **`archive/work/upstream-rebase-261206/README.md`'s status header** corrected: the climb is complete and the set re-cut;
  `#452`/`#451`/`#444`/D208 are closed; two fix orders remain.
* **`LEDGER.md`** carries *The #444 repair* row (what, fix, fold-in blocks, gates, what it taught).
* **`TODO.md`**: `#444` closed with its handle note, `#414`'s **not-a-release-blocker** verdict recorded, `#450` and
  `#453` carry the maintainer's rulings and their re-entry gates, and `#453` now records that the final tree
  (`78c2187e`, after the pool repair) reproduces the **same four** failing `MUL_MAT_ID` shapes.
* `carry` and `set` are on **one tree** (`78c2187e`) so a future hop cannot silently revert the #444 repair.

## 261207.006 (`TODO` #444 CLOSED, `INVARIANTS.md` r445) -- the `test-llama-archs` fixture abort is a POOL-LIFETIME defect repaired in the code: a cached graph-lived block is released only when the pool itself says it is the newest allocation

**The defect (reproduced, then sourced).**  `test-llama-archs -a qwen4exp` aborted (exit 134) in
`ggml_cuda_pool_vmm::free` freeing **32768 bytes at offset 0** while the pool's top stood 528 KiB above it;
`GGML_CUDA_POOL_TRACE=1` named the reserving site `ggml_cuda_op_dsv4_hc_pre` → `bf16_src1_cache_put`.  So the BF16
src1 cache block was the **graph's first allocation**, and the r414 fix (clear it at `ggml_cuda_mul_mat_id`'s exit)
frees it below that caller's three plain pool blocks.  `pool_stack` owns the cached blocks but cannot see any plain
`ggml_cuda_pool_alloc`, so "top of the stack" was never "top of the pool".

**The fix.**  The pool answers the question: `is_newest(ptr, size)` — the block's **END** is `pool_addr + pool_used`,
and a wide-band block is never eligible (it was never in the bump stack).  `pool_stack_pop_dead()` frees a killed
block only when the pool says so; otherwise it stays dead-but-live and `pool_stack_release_all()` drains it top-first
at graph end.  The stack entry now carries the **device** pointer (the LIFO is about device addresses; handing it the
host wrapper, or comparing the block's start instead of its end, defers everything and *creates* out-of-order frees —
both were paid for in this session's iterations).  Folded into the blocks: `0012` (`hyperconn.cu`), `0014`
(`common.cuh`), `0016` (`mmb.cu`, `ggml-cuda.cu`).

**Gates (all on the new tree `78c2187e`).**  `test-llama-archs` green on **all nine** fixture arches (qwen4exp,
deepseek4/41/32, glm5-next, kimi-k31, dots3note, glm-dsa, mistral-large4 — the nine `TODO` #444 named);
`gate-fused-probe-splits.sh` **RESULT PASS** — the FIXTURE ladder that was REPORTED for this row is green, and its
seven `--kv-unified` server arms are green too, which needs **`NGPU=3`** on this box (the Flash-Next arm is a 94 GiB
model and `NGPU` defaults to 1: a one-card arm dies at load with `unable to allocate ROCm0 buffer`; the gate's header
now carries that box rule).  Neutrality: the r414 arm
(`GGML_CUDA_CUBLAS_COMPUTE_TYPE=bf16 -o MUL_MAT_ID -p f8_e4m3`) **2/2**, `-o MUL_MAT_ID` back to its pre-fix state
(no abort; only `TODO` #453's four value failures), `-p type_a=f8_e4m3` **4/4**, `gate-hc-base-copy.sh` PASS
(`3dcd5b1163→` per-statement release unchanged), coherence **`1c5d32ac537d`**, prefill-logit **0.000000 / 100.000 %**.
`validate-set` PASS on the new tree (strict 19/19, optional strict, rung file-sets 0 unexplained, closure 5 / syntax
74 at r444 parity), both optional artifacts strict with re-anchored producing trees, cross-arch **`aa6691ba9089`** on
gfx1100 and gfx1151 rebuilt from the new tree.  New tip **`5a982b991`**, tree **`78c2187e`**.

**Two process notes for the record.**  (1) The gate's first two runs read as FAIL because I had started two gate
instances that raced for the GPUs — a "server did not come up" verdict is not evidence until the box is idle.
(2) Both `is_newest` variants were wrong before the third: the pointer passed was the host wrapper, then the
comparison used the block's start — and each wrong variant *passed the original archs fixture* while breaking
`test-backend-ops`.  A pool-ordering fix is only verified by the arms on BOTH sides of the invariant.

## 261207.005 (the maintainer's rulings after the pause) -- the retired test file is STRIPPED from the series, D208 is confirmed, the page faults are sourced and proved repaired, and the release-blocker questions are answered

**Rulings applied in this session.**

1. **`tests/test-mtp-draft-vocab.cpp` is stripped from the shipped series** (the `d2t` table is upstream's feature
   now).  The chain was rebuilt so the file is in **no rung**: block `0000` no longer adds it, `0000` no longer adds
   its `tests/CMakeLists.txt` build line, and no later block edits or deletes it -- so the add-then-delete shape the
   first cut of this re-cut had is gone.  Regenerated: `patches/` (19, strict at `8e821c729`), `release.json`
   (**new deterministic tip `3161e4227aabd15a2db8cbe089761319e963f189`**, tree unchanged `ab818602b`),
   `validate-set` PASS, rung file-sets **0 unexplained** with four rows (`0000`, `0007`, `0012`, `0013`) recording the
   retirement on every block the old set had touching that file.
2. **D208 CONFIRMED** by the maintainer: the `dst == nullptr` contract stands as HOP-11 resolved it (`DECISIONS.md`
   D208 now says so, with the re-entry condition as the only thing that re-opens it).
3. **The page faults are SOURCED and PROVED REPAIRED.**  Source: `test-backend-op` pid 2723155 at
   `2026-12-07 08:07:45`, ten `gfxhub page fault` + `GCVM_L2_PROTECTION_FAULT_STATUS 0x0080113B` lines with
   `Faulty UTCL2 client ID: TCP (0x8)` -- HOP-11's FIRST `test-backend-ops -o MUL_MAT_ID` run, i.e. the pre-guard
   `mul_mat_vec_q_moe` reading the expert table at `0xFFFFFFFF` for `id == -1` (the defect `870d4521e` fixes, now
   shipped in block `0006`).  Repair proof: the SAME matrix re-run on the final tree with `GGML_CUDA_GRAPH_TRACE=1`
   (`work/recut/opmatrix-MUL_MAT_ID-graphon-recut.log`) leaves the kernel journal **clean** -- no fault, only the
   value-level failures `TODO` #453 is about.  No code change was owed: the repair was already in the tree.
4. **`TODO` #414 is NOT a release blocker** (assessed, so the release may proceed): the red is an upstream test
   asserting a per-tensor ftype snapshot against the delivery's override POLICY; no shipped run, gate arm or model
   output is affected, and the delivery's own four tests are green.  It stays OPEN for its own session.
5. **Block closure (5, ratchet 32) is LEFT AS IS on the maintainer's ruling** -- the tree is what matters, and the
   item gets **no `TODO` row**.
6. **`TODO` #453, #444 and #450/D206 are FIX orders**, recorded with the maintainer's ruling and the reproduction:
   #453 in the graph-capture/replay identity (reproduced here: four shapes per backend fail, `q3_K n_mats=37
   n_used=2 m=65 n=3` at skip=0 AND skip=1, plus `bf16 n_mats=8 n_used=1 m=512 n=4` at skip=1), #444 as a CODE fix
   (the gate is right; the abort is the r414 LIFO class at a second site), and D206 as option (b) (repair the `share
   split` criterion to the max-min invariant and remove the drift).

**`TODO.md`'s table rendering is fixed too**: the rows an earlier row-removal left blank-separated (444-453) are back
in one table, and the table now ends before `## Handle numbering` with a blank line.

## 261207.004 (r445 PLANNED, the RE-CUT) -- the set is re-cut at 8e821c729 and the block chain reproduces the carry tree exactly (`ab818602b`); D207's retirement and the HOP-11 slot contract are folded into their blocks; the whole-release ladder is green and the release STOPS before the tag

**The re-cut (`TODO` #452, done).**  `patches/` now describes the set cut at the 261206 snapshot: base `8e821c729`
(tree `746e9b3cf3`), default tree **`ab818602b846f4c18f279747140b6833f518f44a`**, deterministic tip
**`b46f15a1ddc2d34147761fa1b0808616e33e6a42`**, 18 official `0000`-`0017` + temporary `0300`, 2 optional.  The chain
was built by replaying the r444 block commits onto the new base (`git rebase --onto 8e821c729 c59af87cb`) and
resolving **every** conflict against the carry tree as the oracle -- the union where both sides survive (the mmvf
restructure, the `!use_mmq_few` verify band, the `common.h` re-alignment, the `server-context` `} else if`), the
**our-side** text where the old hunk's base is a fragment a later decision dropped (D203's verbatim qwen4exp form,
D207's retired branches, `mmvf`'s superseded `ne11_mmvf` header) -- and then folding the residue with one
set->carry delta pass assigned to the block that owns each file.  **Acceptance is the tree, and it holds:
`rebase-261206/set^{tree}` == the carry tree == `ab818602b`**, and the exported series applies **strictly** at
`8e821c729` (`validate-set.sh`, fresh tarball) with the same tree.

**What the fold-in cost (the four lessons of the r444 re-cut held, one is new).**  D207's retirement is five
`FILE-SET-RETIREMENTS.tsv` rows and the surface removed from the blocks that introduced it -- the option, the param,
the context/graph/model plumbing, the four scatter sites, the test and the generated docs; the test file is added by
`0000` and deleted by `0013` in the shipped series, which the decision row states.  The HOP-11 delta (the
`mmvq-moe.cu` skipped-slot guard, `mmb.cu`/`mmq.cu`'s D208 "no dst" call sites, `mmvf.cu`'s pragma-inside-the-
restructure, `mmvq.cu`'s guard, `llama-mmap`'s ONE `path()` accessor) folds to `0003`/`0006`/`0012`.  **The new
lesson: `git diff A B` is not `git diff B A`** -- the first fold pass ran the delta in the wrong direction, applied
"cleanly" and changed nothing, which is exactly the silent no-op class T-75 warns about; the tree check caught it,
a reading would not have.

**The ladder on the FINAL tree (`ab818602b`; every PASS recorded with `gate-evidence.sh`).**  `validate-set` PASS
(strict apply 19/19, both optional artifacts strict on the new tree, rung file-sets **0 unexplained** with 790
explained, credit 0 debt, system-symbol closure, tree hygiene; block closure 5 against a ratchet of 32 and
block-syntax 74 against 76 -- both at r444's own residue, unchanged).  Coherence `1c5d32ac537d` (4B Q8_0 3 GPU
`-sm tensor`, no `-lv`).  Prefill-logit gate **0.000000 / same-top-p 100.000 %** against the existing base.
**MTP four-axis** at `-n 3000` on Qwen3.8-27B Q8_0, 3 GPU `-sm tensor`, `-ctk/-ctv f16`: acceptance
**0.55041 / 0.81569 / 0.90309 / 0.99200** (acc per pos-1 0.748 / 0.921 / 0.968 / 0.992), `draft-mtp` **>= none on
every axis** (67.6/85.3/111.2/121.0 vs 41.1/38.8/41.9/42.3 t/s), and `plain == draft-mtp` byte-identical on the prose
axis without `-lv` (6554 chars, `e0b8d95648be` both).  Gate 47 **PASS** (the cumulative optional tree `359823f1a`
builds, 16/16 libraries resolve).  `check-gen-docs` PASS, `check-shlib-symbols` 24/24 PASS, `check-offline-tests`
**REPORTED**: the delivery's four tests green, 4 upstream arms exempt for packages this box lacks, and exactly one
red -- the pre-existing `test-quant-type-selection` (`TODO` #414).  Cross-arch on the **final tree** (both boxes
rebuilt from a carrier commit whose tree IS `ab818602b`, not the stale `hop11-check`): 9B Q8_0 1 GPU `-sm layer` =
**`aa6691ba9089` on gfx1100 and gfx1151**.  `check-gpu-faults` clean for the session window (the 08:07 page faults
are the previous session's).  `fork-refresh.sh --build --gates` **without `--push`**: tree AND tip confirmed, build
green, KLD green.

**Not re-bought (rule 0: a PASS is a fact about a tree).**  The final tree IS the carry tree, so the thirteen arms
already recorded on `ab818602b` stand: `gate-prefill-logits` (canonical), `fa-opmatrix` 7760/7760, `MUL_MAT`
`f8_e4m3` 132/132, `ADD_ID` 73/73, `MUL_MAT_ID` 1506/1506 on the direct arm, `gate-gather-mask` 10/10,
`gate-host-pool` 61/61, `gate-gdn-epi`, `gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols`,
`check-gpu-faults`.  The `--ub 1` prefill-logit point is not owed and has no recorded base on this ROCm line: no
code moved, the canonical point is the oracle, and recording a base from the tree under test is the one thing the
gate forbids.

**STOPPED before the tag, per the pause contract (`HANDOFF.md` §6).**  Nothing is tagged, `fork-refresh.sh --push`
was not run, and the container publish was not started; the revision number (`r445` by sequence, `r384` by the tags,
which read `v18-919794500-r383`) is the maintainer's to set.  `release.json` carries the planned values with the
`v18-8e821c729-r445` prefix for that cut.

**Recorded:** `patches/README.md` -> *The 261206 re-base re-cut*, `LEDGER.md` -> the re-cut's row, `WORKLOG` here,
and five `FILE-SET-RETIREMENTS.tsv` rows.  `TODO` #452 and #451 are closed by this entry.

## 261207.003 (HOP-11, CARRIED NOT CLOSED) -- the last 12 upstream commits land (tree `ab818602b`): 169 of 169 carried, D202's two engines kept apart, and the `id == -1` slot contract costs one moved-kernel fix; the REQUIRED re-cut was started and cleanly aborted

**The hop.** `7258196bf..8e821c729` (12 commits, `HOP-PLAN.tsv` rows 158-169) onto `rebase-261206/carry` -> tip
**`870d4521e`**, tree **`ab818602b`**.  9 of 12 applied silently; **3 resolved** -- #158 (`common/common.h`,
`src/llama-context.cpp`), #164 (`tests/test-backend-ops.cpp`, pure union of both sides' appended cases), #167
(6 files, 20 hunks: `ggml-cuda.cu`, `mmf.cu`, `mmid.cu` x13, `mmq.cu`, `mmvf.cu` x2, `mmvq.cu` x2).  #169 (HIP dpp)
applied silently: `warp_prefix_inclusive_sum` is upstream's function untouched by the delivery, with the shfl loop kept
as the non-HIP fallback, so the GDN/scan epilogues keep their addition order.  Guard **PASS** (7 709 / 1 167 / 12 /
171 / 529, 0 LOST, 0 added -- the two shrunk columns are D207's retirement, present on both sides; the env column never
moved because the retired name was an argument alias, not an `env` read).  T-3: 21 identical / 13 DIFFERS, **201 raw
"missing" texts reduce to 0 unaccounted** (113 D207, 28 qwen4exp = D207 + D203, 22 the enumerated #167 re-expressions,
the HOP-10 `!use_mmq_few &&`, HOP-9's `} else if`).  Coherence **`1c5d32ac537d`** on the final tree; prefill KLD
**`0.000000` / 100 %**; `gate-gather-mask` **10/10** with **141 of 423 gathers** served by the delivery's bitmap (**D202's
amendment proven ACTIVE**, not asserted); `MUL_MAT_ID` **1506/1506** on the direct arm; gen-docs; shlib **24/24**;
cross-arch **`aa6691ba9089`** on gfx1100 + gfx1151; faults clean.  **`patches/` and `release.json` untouched.**

**Findings, both new.**
1. **A moved kernel is invisible to every name-based check (T-30, second instance).**  `d27064223` gives `MUL_MAT_ID`
   the skipped-slot contract (`id == -1` -> a zero row) in `mul_mat_vec_q_moe`; block `0006` had MOVED that kernel to
   `mmvq-moe.cu`, so the union left the delivery's copy reading `channel_x = (uint32_t) id` and indexing the expert
   table at `0xFFFFFFFF` -- a **GPU memory fault**, caught by `test-backend-ops -o MUL_MAT_ID` (the hop's own oracle,
   and the reason a `mul_mat_id` op matrix is now a hop arm).  Fixed at `870d4521e` (the guard zeroes the slot's dst
   rows and returns; the delivery's fused cascade never emits `-1`).
2. **Two shapes fail ONLY under the multi-token verify-graph capture, and only after the skipped-slot cases have run**
   (`q3_K,...m=65,n=3` reads NaN, `bf16,...m=512,n=4` reads ERR ~0.5).  Attributed, not assumed: `DISABLE_VERIFY_GRAPHS`
   1506/1506, `DISABLE_GRAPHS` 1506/1506, and the same matrix **minus the `skip=1` cases with graphs ON** 1104/1104 --
   so the trigger is those cases having RUN (upstream removed CUDA's exclusion, so they never had before), not the
   hop's arithmetic, and the failing `skip=0` shape holds no `-1` at all.  `TODO` #453, `HANDOFF.md` §2.6.

Also: an auto-merge added a DUPLICATE `llama_file::path()` overload (upstream's `const char *` beside the delivery's
`const std::string &`); the build caught it and the union is one accessor (`5d6301bcb`).  And `mmid.cu`'s
`expert_bounds[]` writer had used `gridDim.x` as a proxy for the expert count, which upstream's launch no longer makes
true -> it reads `n_experts`, and the 512x10 RDNA fast path takes the skipped-slot rule itself (an extra bucket that
sorts last, empty tiles, dst zeroing).

**The re-cut: STARTED and CLEANLY ABORTED.**  `rebase-261206/set` was built from `rebase-261206/up` via
`apply-all.sh`; block `0000` conflicts in `src/models/qwen4exp.cpp`, `tests/test-backend-ops.cpp` and
`tools/server/server-context.cpp`, and the T-75 rung derivation reverse-applies `0300`..`0013` cleanly for
`qwen4exp.cpp` and then **conflicts at `0012`** -- in `h_state`/grouped-RMS, the `mtp_concat` region and the retired
draft-vocab branch, i.e. exactly the hunks **D203 (verbatim)** and **D207 (retirement)** deleted from the carry chain.
A block patch that still carries a retired arm is the fold-in this re-cut exists to perform, and forcing the merge at
the end of a session would either restore a retired arm or misattribute a D203 change into the wrong layer (T-63).  So
the `git am` was aborted, `rebase-261206/set` deleted, `~/llama.cpp` left clean on the carry branch, and the re-cut
handed over as the next session's whole job (`TODO` #452, `HANDOFF.md` §3: the entry point, the per-hunk rule and the
full fold-in table).  **This is HOP-8's precedent: CARRIED, NOT CLOSED.**

**Decided / owed.**  **D208** (the delivery's own `MUL_MAT_ID` consumers -- the two-dst pair fusion and the MMB routed
path -- pass no dst to the compaction helper, so no zeroing blocks, documented with its re-entry condition).
`TODO` #452 (the re-cut) and #453 (the graph-capture finding) opened; #451 stays (D207's rows are owed at the
re-cut).  The handover now also carries **the release stop** (`HANDOFF.md` §6): the next session takes the re-cut and the
whole-release ladder as far as `fork-refresh.sh --build --gates` **without `--push`**, then stops and reports, so the
maintainer can test the prepared tree before the tag, the fork push and the container publish -- those three are an
authorization stop and happen only on an explicit go-ahead.
The op matrices came in green on the final tree: `FLASH_ATTN_EXT` **7760/7760** per ROCm backend (4 more than
HOP-10's 7754 -- upstream's `ADD_ID`/FA and #164's F8 FA cases), `MUL_MAT type_a=f8_e4m3` **132/132**, `ADD_ID`
**73/73** (upstream's skipped-slot cases included), and `MUL_MAT_ID` **1506/1506** with the capture path disarmed.
`gate-host-pool.sh` **PASS 61/61** (10 text arms byte-identical `83d058e8af9c`, `takeover=0` under both fill faults, and
its `cacheoff` arm shows the delivery's expert-cache **arena was allocated** in every other arm -- D202's amendment
proven), and `gate-gdn-epi.sh` **PASS** (#169: every arm fires in decode and in the verify band, bit-identical to its
fused-off chain at ub 1/2/4/8/512 -- it needs `GPU_MERGED=0,1,2`, because the merged arm's 60 GiB Q8_0 file does not fit
one 32 GiB card and the default single-device pin reads `unable to allocate ROCm0 buffer`).  Still owed by the re-cut's
whole-release ladder (the tree changes anyway): the MTP four-axis protocol and `check-offline-tests.sh`.  Recorded evidence for every arm that ran:
`scripts/gate-evidence.sh show --tree ab818602b`.

## 261207.002 (HOP-10, D203 CLOSED, D207, `TODO` #451) -- 20 more upstream commits (tree `77b04eb8`); the D203 question is MEASURED and both qwen4exp changes are adopted, and the delivery's `--spec-draft-mtp-vocab` RETIRES in favour of upstream's `d2t` table

**The hop.** `230c2d5d6..7258196bf` (20 commits, `HOP-PLAN.tsv` rows 138-157) onto `rebase-261206/carry` =
**`3dc6cf975`**, tree **`77b04eb8ab3e656d8aac3400f3795a0865e4b264`**. 16 of 20 applied silently; **4 commits
resolved** — #138 and #139 (D203's two items), #141 (`use_mmq_few` unioned into the delivery's verify-band rule),
#143 (the two draft-vocabulary trims made mutually exclusive, delivery's first). Guard **PASS**; T-3 **1 404
identical / 6 DIFFERS, every line accounted by name, 0 delivery lines lost**; coherence **`1c5d32ac537d`**;
prefill KLD **`0.000000` / 100 %**; FA + F8 `MUL_MAT` **4/4 backends**; `gate-spec-width-band` **x1.252**;
`gate-spec-reuse-window`; `gate-loop-layer-split` (`NGPU=2`); gen-docs; cross-arch **`aa6691ba9089`** on
gfx1100+gfx1151; `check-offline-tests` REPORTED on `TODO` #414 only; faults clean. **No re-cut** — `patches/` and
`release.json` are untouched.

**D203 is CLOSED on the measurement, not on a reading.** Both qwen4exp items were put on ONE tree with only the
two graph fragments differing (Qwen4-35B-A3B Q8_0, 3 GPU `-sm tensor`, `draft-mtp` n_max 3, `-n 3000`, heatmap
pinned, hipBLASLt off, OMP passive): upstream's form (one `eh_proj` matmul over `hc*n_tokens`, one RMS over the
full `hc*n_embd`) measures **162.4 t/s and acceptance 0.68930** against the delivery's form's **159.4 t/s and
0.67071**, with every acceptance position higher and the **target text identical** (`fd21d987906b`). **Both are
adopted** — upstream's win is real and it is in the direction its commits claim. The table is `DECISIONS.md`
D203. Two things the measurement forced, both recorded as traps: the union **compiled and then aborted at model
load** (`ggml_mul`/`ggml_can_repeat`, because upstream's whole-width norm assumes a flat residual and the
delivery's `h_state` is 3-D) — fixed as `3dc6cf975`, which is the second payoff from `TODO` #449's model-load
lesson; and my first #139 pass appended a **duplicate MTP load loop** into `qwen4exp.cpp` (its head is created
inside the trunk loop), which no name-based check can see and the **build** caught.

**D207 — the retirement.** The maintainer's decision: `--spec-draft-mtp-vocab` retires.  The contributor who added
it to the delivery also sent it upstream and upstream has now merged its own form (`04b24aa53`, #29143, carried
here), so one implementation ships and it is upstream's: a **`d2t` tensor in the file** with an already-trimmed
LM head.  Removed: the public `llama_context_params.mtp_draft_vocab` field, `llama_context::mtp_draft`,
`llama_mtp_draft_vocab` + `mtp_draft_vocab_get()` + the BPE-merge-order selector + its cache, the CLI option and
its env alias, the four graph sites (qwen35, qwen35moe, qwen4exp, gemma4-assistant), `tests/test-mtp-draft-vocab.cpp`,
and the generated docs.  **The honest cost, measured before it was accepted:** no GGUF on this box carries a `d2t`
tensor (gguf-py: Qwen3.5-4B and Qwen3.6-35B-A3B are qwen35/qwen35moe with full 248320-row heads), so the trim
capability is **inert here** after the retirement.  The two were never interchangeable — the delivery's was a
runtime token-id cutoff over the full head, upstream's is data-driven and needs the file to carry the table — which
is why this is a decision and not a merge.  `CONTRIBUTORS.md` keeps the contributor's row (form `register`), pointing
at upstream's commit; the re-cut bookkeeping is `TODO` **#451**.

**Also worth the record.** The MTP four-axis protocol is green on the shipped form: R/P/C/K acceptance
0.360/0.501/0.664/0.689 with pos-1 0.678/0.833/0.966/1.000, `draft-mtp` **132.9 vs `none` 95.4 t/s** on prose
(**+39 %**), and `none == draft-mtp` **byte-identical** at `-n 200` and at `-n 3000`.  One phantom regression was
chased and killed first: the long `draft-mtp` arm initially carried `-lv 4` for the acceptance census and
`sched_graph_realloc` lines landed inside the generated span (3669 vs 2738 chars — it reads exactly like a purity
break); the clean arm is identical.  T-20, paid again.

**After the entry above was written, three more carry-chain commits landed on the maintainer's calls, and they
are part of HOP-10's result:**
`8d5ec39b3` — **D203 adopted VERBATIM**, not as a union: the delivery's two qwen4exp fragments (the cb-labelled
`concat` node, the 3-D `h_state` view, the four-line comment) are **dropped** and the file reads exactly as the two
upstream commits wrote it. Verified: the K-axis arm reproduces the measured numbers exactly (acceptance `0.68930`,
335/486, acc per pos (1.000, 0.741, 0.327), mean len 3.07) and the prose text is the same `fd21d987906b` — the
arithmetic was already upstream's, so what went was two debug labels and one identity view. One trap paid: upstream's
form reads `inp->h` and the delivery's graph moves `inp` into the result first, so the tensor is captured into a local
or the MTP graph segfaults (the plain path still loads).
`2c7090679` — the **retirement audit**: the only code either retirement orphaned is `llama-model.cpp`'s
`#include <mutex>` (added by block `0012` for the draft-vocab cache, now with no `std::mutex`/`lock_guard`/
`unique_lock`/`call_once` user at all); removed, `all` build green, MTP draft smoke-verified. Everything else checked
is still live (`get_bpe_merges` is upstream's, used by `llama-model-saver`; `std::map` and
`ggml_backend_buffer_ptr` still used; the delivery's remaining MTP surface has no upstream counterpart in the base
tree).
**Final tip `2c7090679`, tree `38e4586f`.** Coherence and the prefill-logit gate were re-recorded on `f3020c1f` (the
include cannot move a logit); the rest of the ladder's evidence sits on `77b04eb8` and carries on the measured
equivalence above — the HOP-11 re-cut produces a fresh tree where the whole-release ladder re-anchors everything.

**State.** `~/llama.cpp` clean on `rebase-261206/carry` (`2c7090679`, tree `38e4586f`), `build-rocm` at that tree; the remote boxes
on `hop10-check` with `build-rocm` built (tree before the three fixes — the text arms they ran are the coherence
reference and are unaffected).  Next: **HOP-11** (`7258196bf..8e821c729`, 12 commits) = the **REQUIRED final
re-cut**, then the whole-release ladder, the fork refresh and the tag.

## 261207.001 (HOP-9, `TODO` #450, `D206` open) -- 24 more upstream commits carried (tree `0212e704`, guard PASS, ladder green); the ladder's one red arm is a PRE-EXISTING gate defect that the r377 session had recorded as prose and never rowed

**The hop.** `c59af87cb..230c2d5d6` (24 commits, `HOP-PLAN.tsv` rows 114-137) carried onto
`rebase-261206/carry` = **`bdaf8fd18`**, tree **`0212e70457153df734e909131c880326324bc8bf`**. **23 of 24 applied
silently**; one conflict (`8b8de44c2`'s media bitmask in `tools/server/server-context.cpp`) resolved as a **union**
in two hunks: upstream's new `chat_session.has_template()` → `process_mtmd_chat_prompt` branch goes first, then
block `0000`'s `res_type != NONE && prompt.is_string()` branch (its comment verbatim), and in `handle_count_tokens`
upstream's chat-prompt call sits **behind block `0000`'s `!json_is_array_of_numbers(prompt)` guard**.  The only
delivery line that moved is that `if` → `} else if`, and it is the single line the T-74 per-file check reports over
all **1 410** shared files (T-3: 1 409 identical, 1 DIFFERS, **0 delivery lines lost**).  This is a **non-structural
hop**: `patches/` and `release.json` are untouched, no re-cut, no `validate-set` owed.

**Watch items, each answered.** #114 (metal bf16 K/V) is Metal-only plus `tests/test-backend-ops.cpp`, and the HIP
bf16 K/V matrix is green — `FLASH_ATTN_EXT` **23262/23262** across three ROCm backends (9 879 bf16 K/V instance
lines).  #115 (async-signal-safe handlers) landed in `server-common.cpp`/`server.cpp`, **not** in block `0016`'s
`server-context.cpp`, and applied silently.  #116 (batch-limit abort → error) **erode-checked**: no delivery code
treats the abort as an invariant (the delivery's `n_tokens` asserts are kernel-shape, `ggml_nelements`-class), and
the delivery's five offline tests pass on a CPU-only build of the carry tree — `check-offline-tests` is
`REPORTED` only because upstream's `test-quant-type-selection` is the pre-existing, deliberately-unregenerated
`TODO` **#414**.  #128 (vulkan FA flip shader) is a `.comp` file only; **nothing ported into the HIP path**.

**The ladder, on tree `0212e704`** (`gate-evidence.sh` rows): coherence **`1c5d32ac537d`** == HOP-8; prefill-logit
KLD **`0.000000`** / same-top-p **100.000 %** against the EXISTING base; `fa-opmatrix` 23262/23262;
`gate-kv-admit` **PASS** (every arm incl. `full`/`full0`/`fullfit`/`fullstream`/`shut`/`spin`); `gate-park-idle-slots`
**PASS**; `gate-spec-width-band` **PASS** (4 slots cut 16/4-1=3, **+18.7 %** t/s, inert at 1-2); `gate-glu-inplace`
**PASS** (475.37 vs 624.97 MiB, no token moved — run because `e86f02bcd` removes explicit `_inplace` ops in
`deepseek41.cpp`, so the delivery's `ggml_op_can_inplace` rule now governs that aliasing); `check-gen-docs` ok;
faults clean in the session window and in every log.  `gate-fused-probe-splits` **REPORTED** — its 7 real-model arms
pass, the 9 fixture arches still abort (`TODO` **#444**).  **Cross-arch not owed** and not run: no kernel an
RDNA3_0/RDNA3_5 row selects is touched.

**The finding — `gate-prefill-fairness.sh`'s `share split` arm is a FALSE failure, and it is not this hop's.**
The first ladder run failed exactly one arm: `10/13 co-batched step(s) ... worst 129.00`. Attribution, measured:

1. **It is already in the record.** `archive/worklog/WORKLOG-20261128.md` (the r377 session) reads `10/13`,
   `worst 129.00`, reproduces it on the **r376 control build**, and closes with "open finding for the maintainer
   (**not fixed here, not filed as a TODO**)". So it had no handle, and this campaign's per-hop ladder had never run
   that gate (no evidence row on any carry tree before today) — which is why nothing caught it since.
2. **Both trees flip, at the same rate.** 9 full-gate runs on the hop-9 binary: **4 FAIL / 5 PASS**; 8 on the HOP-8
   tree (`c63741289`, built in `~/llama-scratch/build-rocm`): **3 FAIL / 5 PASS**; and a standalone `share`-arm
   probe with the gate's own config (`CHUNK=0 DUTY=16`) reads **1 FAIL / 1 PASS on each**. So this HARD arm is a
   **~40 % coin flip at this shape on this box, on either tree** — not a property of the code under test.
3. **The mechanism is in the `-lv 5` census.** The failing mode's first step prints `id0 budget=2048` — one request
   arrived one whole window before the other, the pair never re-syncs, and the tail splits 917/1131, 516/1532, 4/516.
   The passing mode starts with two `1024/1024` steps and ends 4/4. Every co-batched step in the failing mode is a
   clean **1024/1024**; only the tail — where a share is correctly capped by the tokens one prompt has LEFT — is
   counted "uneven", and 3 tails of 13 is 77 % against the >= 80 % floor. The delivery's max-min split is right; the
   **criterion** mis-reads its tail.

Because it changes a HARD check on a delivery feature (r373, contributor PR #376), it is not a hop's call: **`D206`
OPEN** + **`TODO` #450** record it with two candidate fixes (stop counting a capped step / close the arrival race in
`measure_share`) and the re-entry condition (3/3 PASS over 10 runs, with a `FAIR=0` control that must still fail).
The gate's other six arms passed in **every** run, including the failing ones, and the row is recorded `PASS` with
that note.

**State.** `~/llama.cpp` is clean on `rebase-261206/carry` (`bdaf8fd18`), `rebase-261206/up` = `230c2d5d6`,
`build-rocm` built at `0212e704`; `~/llama-scratch` is left on `c63741289` with the two attribution builds
(`build-rocm`, `build-tests-hop9` + the HOP-9 CPU test build). Next: **HOP-10** (`230c2d5d6..7258196bf`, 20 commits,
the spine hop that decides `D203`).

---

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
