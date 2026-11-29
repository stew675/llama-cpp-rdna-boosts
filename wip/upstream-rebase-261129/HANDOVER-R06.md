# HANDOVER — R06 onward, the r383 upstream re-base — self-contained resume document

> ## ✅ STATUS 2026-11-29 (third session): **R06 and R07 are DONE** — this document's §11 covers R06; R07 is
> `RUNGS.md` §R07 and the resume point for R08 is `COLD-START.md`.  Read §11 first for the R06 decisions.
>
> > ## (original) R06 is **DONE**; both blockers were answered — read §11 first
>
> Block 06's port landed, both decisions were taken, and the amendment is in: `3b9b04d35` (block 06) +
> `f44aedc73` (rung repair) + `9fab4961e` (upstream's AMD few-row MMQ WMMA gated off inside the band), tip of
> `rebase-r383`, snapshot `bin-r06`, default path verified green on gfx1201 (§11.2).  Next rung: **R07**.
> Two items stay open and are recorded, not blocking: `TODO` **#397** (the block-layer / MMB-cache hoist, a
> follow-up campaign — maintainer's decision) and the **residual width-purity probe** (FAIL 0.176501 at R06 with
> the few-row arm off; unattributed — re-run the probe at *every* rung, §11.5).  §1/§10 below are the
> *pre-session* state and are superseded by §11.

**Read this file only.**  It is complete on its own.  Written 2026-11-29 at the end of the session that landed
**R05** (block 05) and, in doing so, changed the campaign's working method — §2 is the part that must not be
skipped.

Campaign directory: `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/`.  The sibling files are the *detail*
for what this document summarises: `RUNGS.md` (the per-rung ledger and the per-rung engineering reasoning —
§R05.8 and §R05.6 are the two sections to read first), `DECISIONS.md` (the decision register D1–D15),
`COLD-START.md` (one screen), `HANDOVER-R05.md` (the *historical* resume document for R05 — do not resume from
it, it is superseded), `probe-*.py` (conflict/overlap maps).  **Where this file and an older one disagree, this
file wins.**

---

## 0. What this campaign is, in one paragraph

The delivery (`~/llama-cpp-rdna-boosts/patches/`, 19 blocks, fork point `919794500`) is being **re-based onto
upstream `db1165480`** (247 upstream commits) as a **ladder: one `git cherry-pick` per block** onto branch
**`rebase-r383`** in `~/llama.cpp`, each rung resolved by hand, built and verified before the next.  Target
revision **r383**.  **R00–R05 are landed and green (blocks 00–05).  The next rung is R06 (block 06, the MMB).**
Nothing in `patches/`, `release.json`, `rdna-boosts-all.patch`, the fork, `optional/` or `beta/` is touched
until the final rung (R18).

---

## 1. Exact state — verify this first

```bash
cd ~/llama.cpp && git status --short && git branch --show-current && git log --oneline -10
ls -d ~/llama.cpp/build-rocm/bin-r0*
cd ~/llama-cpp-rdna-boosts && git status --short && git log --oneline -3
```

Expect: **clean worktree**, branch **`rebase-r383`**, tip **`5a44ce409`** (R05 + three rung repairs),
**nine** commits on `db1165480`, snapshots `bin-r03`, `bin-r04`, `bin-r05`; the delivery repo clean.  The
branches `wip-r05-port` / tag `refs/wip/r05-port` are the *historical* WIP tree R05 was resumed from — they are
no longer needed and may be deleted.

| rung | block | commit | state |
|---|---|---|---|
| R00 | 00 foundation | `c147e520d` | DONE |
| R01 | 01 all-reduce | `7291568bd` | DONE |
| R02 | 02 adaptive MTP | `ab0f471aa` | DONE |
| R03 | 03 chunked GDN | `160543524` | DONE (D4 open at R18) |
| R04 | 04 BF16 KV / native BF16 tile FA | `511b7a360` | DONE |
| R05 | 05 FA band, native quant K/V, derived kq mask, GQA-6 fold | `9ed4ac768` + `329216db3`, `6d2965dff`, `5a44ce409` | DONE |

| item | value |
|---|---|
| build | `cd ~/llama.cpp && ~/bin/build-llama-rocm` → `build-rocm`, ROCm 10.2.0, gfx1201, VMM **on** |
| fast loop | `cmake --build ~/llama.cpp/build-rocm --target llama-cli llama-bench -j 16` (~10 s warm; ccache on) |
| measured build times | cold (FA instance set changed) 8-12 min; header-only change ~4-6 min; warm ~10 s |
| coherence reference | **`1c5d32ac537d`** = `100 chars` (`Qwen3.5-4B-Q8_0`, **1 GPU**, `-sm layer`, `--seed 42 --temp 0 -n 20`) |
| quantized-cache reference | `-ctk iq4_nl -ctv iq4_nl` → **`aa6691ba9089`** (`101 chars`); `q8_0`/`q5_1` → `1c5d32ac537d`, `q4_0` → `aa6691ba9089` |
| model (text/KLD) | `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf` |
| model (gate 50/27B) | `/llm/models/Qwen3.8/27B/IQ3_S/Qwen3.8-27B-UD-IQ3_S.gguf` |
| model (MoE) | `/llm/models/Qwen3.6/35B-A3B/Q8_0/…` |
| KLD corpus | `/llm/models/wikitext-2-raw/wiki.test.raw` (the prefill gate uses it) |
| gate bases | `~/.cache/rdna-boosts/gates` (**never** `/tmp` — tmpfs) |
| GPUs on this box | **one**: R9700, gfx1201 (RDNA4).  There is **no** RDNA3_0 here — see §7 |
| FA instance set in the CMake **cache** | must name `…;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3` (see trap 1) |

---

## 2. THE RULE THIS CAMPAIGN EARNED (read before touching any kernel)

**A re-base must not drop or re-express delivery code without a measured A/B of *that code*, using an
OP-LEVEL instrument, on the shapes it serves.**

Why it exists: at R05 the port replaced block 05's two-instantiation FA K/V loader (dense arm inline and
select-free, `kv_rows` row-list arm a `__noinline__` device function) with upstream's single implementation
plus an unconditional `indices ? indices[k] : k`.  It was **correct**, every gate was **green**, the text was
identical, and `llama-bench pp2048` moved −0.6 % (noise).  It was also **up to 8.0× slower** on
attention-heavy prefill (hsk 128 / GQA 4 / kv 65536 / nb 4096 / f16: 1560 → 196 ms; q8_0 deep prefill 2.15×;
f16 pp4096 1.33×).  With a data-dependent row index the addressing stops being affine and the compiler gives up
the unrolled/prefetched load ladder.

What that means concretely for **every remaining rung** R06–R18:

1. **Before** a delivery kernel/loader/dispatcher is replaced by upstream's, snapshot the current build
   (`cp -a build-rocm/bin build-rocm/bin-ab-<what>`), change the code, and compare the two **op-level**, on the
   shapes the code serves.  Keep whichever is faster; if the delivery's is faster, reproduce the delivery's
   *structure* (including its `__noinline__`-style isolation tricks — they are load-bearing).
2. The instruments (all on `test-backend-ops`, not `llama-bench`):

   ```bash
   # the op matrix, timing mode (this is the audit; correctness mode is `test` = default)
   HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-backend-ops perf -o FLASH_ATTN_EXT \
     -p 'hsk=(128|256),hsv=(128|256),nh=(8|2)' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > /tmp/perf-<arm>.txt
   # other ops: MUL_MAT_ID, MUL_MAT, GATED_DELTA_NET, ROPE, … (`--list-ops` for names)
   ```
   and compare two arms with (this exact snippet was used for R05):

   ```bash
   python3 - <<'EOF'
   import re
   def load(p):
       o={}
       for l in open(p):
           m=re.search(r"\w+\((.*?)\):\s+(\d+) runs -\s+([0-9.]+) us/run", l)
           if m: o[m.group(1)]=float(m.group(3))
       return o
   A,B=load("/tmp/perf-armA.txt"),load("/tmp/perf-armB.txt")
   rows=sorted(((A[k]/B[k],k,A[k],B[k]) for k in set(A)&set(B)))
   for r,k,a,b in rows[:10]+rows[-5:]: print(f"{r:7.3f} {a:10.1f} {b:10.1f} {k[:90]}")
   EOF
   ```
3. Three claims do **not** count as evidence: *"upstream's version is newer/cleaner"*, *"the old code is a
   copy"*, *"it is unreachable"* — the last needs a **reachability proof** (at R05 the `f8_e4m3` tile
   instances could be dropped only *because* `ggml_cuda_fattn_tile_type()` maps that cache type to the F16
   instance; that is why it was allowed).
4. Anything that **cannot** be measured here goes into `RUNGS.md` as **owed**, never assumed.  Anything
   **NVIDIA-only is out of scope** and stays as upstream has it (maintainer, 2026-11-29: "this is an AMD
   focused repo").

This rule is recorded as `AGENTS.md` rule 13 (delivery repo, policy), `INVARIANTS.md` r383 (the numbers and the
three mechanisms), `WORKLOG.md` 261129.015 `(r383, policy)`, and `COLD-START.md` §0.1.  Do not weaken it.

---

## 3. How to run a rung (the recipe)

```bash
cd ~/llama.cpp                                  # branch rebase-r383, clean, at 5a44ce409
git cherry-pick <source commit from the ladder>
#   conflicts: resolve per the delivery's intent (see §4 for what "the delivery's intent" means),
#   `git status --short` for the file set, `grep -n '^<<<<<<<' <file>` to prove zero markers left
git add -A && git status --short                # NEVER add a gpucore.*.gpu (trap 5)
~/bin/build-llama-rocm                          # whole-set build; there is NO per-block build requirement
B=build-rocm/bin; M=/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf
HIP_VISIBLE_DEVICES=0 timeout 300 $B/llama-cli -m $M -ngl 99 -sm layer -p "The capital of France is" \
  -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn > /tmp/rNN-f16.log 2>&1
python3 ~/llama-cpp-rdna-boosts/scripts/extract-generated.py /tmp/rNN-f16.log    # expect 1c5d32ac537d
```

Then, **in this order**:

1. the rung's own gate from the `AGENTS.md` → *Pick the gate for what you changed* table (each rung touches a
   different subsystem: R06/R07 the MMB/MMQ → the MMB prefill curve + `gate-prefill-logits.sh`; R09/R10 the
   fusions → the fusion gates; R11 the FA indexed bias/mask → `gate-prefill-logits.sh`; R14 the KV window →
   `gate-kv-residency.sh`; R16 the server → the server gates; …);
2. `./scripts/gate-prefill-logits.sh` for anything touching a prefill kernel or a default-on approximate path
   (a **base** exists in `~/.cache/rdna-boosts/gates` for the default f16 point, recorded from bin-r04; the
   per-rung convention is: record the base from the *previous* rung's `llama-perplexity`, then compare this
   rung against it);
3. **the §2 op-level A/B** for anything that replaced delivery code;
4. `git cherry-pick --continue`, then **rebuild** so the `--version` stamp names the new commit (trap 2), then
   `cp -a build-rocm/bin build-rocm/bin-rNN`;
5. update `RUNGS.md`'s ledger row **and** a `## RNN` section: conflicts, resolutions, gate numbers, the A/B
   table, findings, and anything owed.  `DECISIONS.md` gains/updates an entry for every judgement call;
6. commit the campaign record in `~/llama-cpp-rdna-boosts` (the delivery repo) — the ladder commits live in
   `~/llama.cpp` and are never pushed anywhere.

**A rung that reaches an OPEN entry in `DECISIONS.md` stops and asks** the maintainer.  A green gate ladder is
not approval, and a *new block*, a *renumbering*, or *moving a feature across blocks* is always asked first.

---

## 4. How to resolve a conflict (what "the delivery's intent" means)

The delivery's block commit is `<source commit>`; its own parent is the delivery's previous block.  So:

```bash
git diff <block's parent> <block> -- <file>     # the block's OWN delta for any file
git show <block>:<file>                          # the delivery's full file at that block
git log --oneline 919794500..db1165480 -- <file> # which upstream commits touched it in the re-base
```

Precedents that hold for the rest of the ladder (each earned by a rung, all in `RUNGS.md`):

* **Union, not choice**, for anything additive on both sides (fields, tests, dispatch arms, parameters).
* **A delivery *model* beats an upstream *mechanism*** when the delivery's was tuned on this hardware — but
  only with the §2 measurement (R05: the delivery's two-instantiation loader beat upstream's single one by 8×;
  the delivery's pre-refactor *tile kernel text* was correctly NOT merged, because upstream's typed-loader
  refactor is the mechanism the delivery re-expresses itself on — D1).
* **Watch for the same slot used for two things.**  R03: `n_rs_batch` and `n_pend` both landed in GDN op
  param 1 and the auto-merge silently read one as the other → `n_rs_batch` moved to param 3.  R05: the derived
  kq mask and upstream's indexed bias both wanted `src[6..8]` → `GGML_MAX_SRC` was bumped to 11 (D12).
* **A delivery load-bearing `__noinline__` / TU isolation is a measurement, not a style choice.**  Do not
  "simplify" it away (R05 §R05.8; `INVARIANTS.md` r376).
* **The delivery's own superseded decisions are decisions**, not accidents: e.g. `#32407`'s FA iteration
  rotation is absent on purpose (block 05's D16, r268).  Check `patches/README.md`'s per-block rows before
  "restoring" anything.

---

## 5. The ladder (the remaining rungs)

| rung | blk | source commit | expected conflicts | open decisions | what it is |
|---|---|---|---|---|---|
| **R06** | 06 | `e36c79674` | 1 | **D8** | the MMB (RDNA MMQ/MMVF/MMB prefill kernels + the per-arch row table) |
| R07 | 07 | `255178d60` | 3 | **D8** | few-row MMQ / RDNA3_5 WMMA |
| R08 | 08 | `388c0b282` | 8 | **D2, D9, D10** | the fusion kernel set (upstream moved the dispatcher to `fusion.cu`) |
| R09 | 09 | `e66f6c5fd` | 11 | **D7** | the MoE host-expert / expert-cache layer + the Meta split-state cache |
| R10 | 10 | `a83d0b580` | 12 | **D2** | the fusion dispatcher (`ggml-cuda-try-fuse.cu`) + TQ ternary |
| R11 | 11 | `3d0e343ec` | 8 | **D3** | QSA / qwen4exp / the FA indexed bias + mask surface |
| R12 | 12 | `c235b3b22` | 6 | **D9** | (top-k MoE norm/bias, transport) |
| R13 | 13 | `d8f1008af` | 3 | — | Meta backend / allocator |
| R14 | 14 | `6a16fbbe1` | 3 | **D4** | the streamed KV: `--kv-window`, `--kv-attendance-pool`, the MTP draft ring |
| R15 | 15 | `03b79645e` | 0 | **D7** | the UMA GTT expert store / `-lme` host-expert budget |
| R16 | 16 | `85881b01b` | 1 | — | the server (admission, KV full stop, fair share, parking) |
| R17 | 17 | `b9a3c9b6e` | 1 | — | the speculator / DFlash |
| R18 | 0300 | `a3ca9de0a` | 1 | **D6** | the temporary `-sm relaxed-tensor` block + **all** the final-rung obligations (§6) |

The conflict counts are *pre-flight estimates* from the last session's probes (`probe-conflicts.py`,
`probe-overlap.py`); trust the probes over the table.

### Decision register — status (`DECISIONS.md` has the reasoning)

| id | status | one line |
|---|---|---|
| D1 / D1a | **DECIDED, LANDED R04** | re-port onto upstream's typed loader; **native BF16 arithmetic is a correctness requirement** |
| D2 | **OPEN (R08/R10)** | upstream moved the fusion dispatcher out of `ggml-cuda.cu` → follow upstream's file layout unless the delivery's arms have no home |
| D3 | **OPEN (R11)** | upstream's FA *indexed bias* vs the delivery's qwen4exp work — same mechanism or additional? |
| D4 | **DECIDED (keep the union), A/B OWED at R18** | upstream's GDN replay now subsumes block 03's snapshot rollback; the A/B rule is written in D4 verbatim — apply it |
| D5 | MERGE at R03 | recurrent states read in place |
| D6 | RECORDED (R00) | `SPLIT_AXIS_UNKNOWN` is the default, `NONE` means "one device"; **re-examine against `0300` at R18** |
| D7 | **OPEN (R09/R15)** | `moe-cache` cross-backend experts / host-weight copy |
| **D8** | **DECIDED 2026-11-29, LANDED R06** | versus block 06's MMB it is **complementary** (≥ 512 tokens vs ≤ 16 columns, dense only), nothing dropped; versus the delivery's decode/verify band it is a **width-dependent arm** (W=1..2 MMVQ, W=3..16 `mmq_few_wmma`) that fails the width probe (0.189196 vs bin-r382's 0).  Three options in `DECISIONS.md` D8 — **the maintainer decides** |
| **D16** | **RECORDED R06; decision taken — leave it, hoist in a follow-up campaign (`TODO` #397)** | the delivery's block layers are not dependency-closed: block 06's files use block 10's `MMVF_MAX_BATCH_SIZE_FLAT` + `bf16_src1_cache` (hoisted), and block 06's `mmb.cu` is the **pre-block-10** activation cache, which aborts on IQ3_S dense prefill (the routed arm too).  Leave it (workaround `GGML_CUDA_MMB=0`, validate at R10) or hoist block 10's cache+`pool_stack` into R06 |
| D9 | **OPEN (R08/R12)** | upstream fuses top-k MoE weight norm + sum bias |
| D10 | **OPEN (R08)** | upstream fuses RMS_NORM + MUL + MROPE/IMROPE |
| D11 | **DECIDED, LANDED R05** | keep the delivery's **untyped mma TU per shape with a runtime K/V-pair dispatch**; the model question is `TODO` #396, after r383 |
| D12 | **DECIDED, LANDED R05** | `GGML_MAX_SRC` 10 → 11; the derived kq mask owns `src[8..10]`, the indexed bias keeps `src[6..7]` |
| D13 | **CLOSED (non-issue)** | BF16 `q_global` is unreachable on RDNA2; the `!use_bf16` guard is a local invariant |
| D14 | **DECIDED, LANDED R05** | the two-instantiation row-list loader, `__noinline__` and all — see §2 |
| D15 | **DONE (R05)** | the GQA-6 fold is a `gqa6_fold` instantiation, not a copy; **its numerics are unverified here** (§7) |

---

## 6. The final rung's obligations (R18) — do not start early

1. **D4 A/B** (GDN replay vs the snapshot fallback) on the delivery's own MTP/rollback shapes + the
   chunked-prefill arms; apply D4's rule verbatim; record it in `RUNGS.md` §R18 **and** `WORKLOG.md`.
2. **D6 / `0300`**: decide whether upstream's single-device TP fix makes `-sm relaxed-tensor` unnecessary.
3. **Re-cut the blocks from the ladder**: squash every rung repair into its owning block, then
   `scripts/make-patches.sh` from a canonical fork at `db1165480`, then `scripts/make-release.sh` (never
   hand-edit hashes); `rdna-boosts-all.patch`.
4. **File-set reconciliation**: `scripts/check-rung-file-sets.py --rung NNNN --new-chain ~/llama.cpp
   --new-base db1165480` per rung and on the whole set; deliberate retirements get a row in
   `patches/FILE-SET-RETIREMENTS.tsv` (R05 changes instance *filenames*, drops the unreachable `f8_e4m3` tile
   instances, and raises `GGML_MAX_SRC` — all need rows/notes).
5. **Re-cut `optional/0100` and `optional/0101`** against the new default tree + `scripts/gate-optional-build.sh`
   (gate 47 — check 8 only proves they apply) + `gate-mixed-kv.sh`.
6. **Regenerate the three generated docs** (`tools/{cli,completion,server}/README.md`) with
   `scripts/check-gen-docs.sh`; block 16 owns the fold.
7. **The full gate ladder** per `MANIFESTS.md`, then `scripts/fork-refresh.sh --build --gates --push` (personal
   fork only) and the off-host container build + `--verify-only`.
8. `WORKLOG.md` entry (top), `INVARIANTS.md` amendments, `patches/README.md` block notes,
   `CONTRIBUTORS.md` rows, `wip/CAMPAIGNS.md`, and **zero-tombstone cleanup** of anything the climb orphaned
   (R05 left one open item: `ggml_cuda_fattn_native_type_from_kernel` was deleted, but re-check for others at
   each rung instead of at the end).
9. `TODO` **#396** (typed vs untyped FA instantiations, and whether the fold stays an instantiation) starts
   *after* the release, not before.

---

## 7. Owed validations (owed ≠ done; these are the only ones R06 must not forget)

| item | where | what |
|---|---|---|
| R05's GQA-6 fold | **`ssh fingon`** (gfx1100, RDNA3_0) — the maintainer's instruction: run **after the last rung, before promotion** | the fold's census must fire on a real launch (it cannot on this box: gfx1201 has no RDNA3_0, so gate 50 here proves only the *refusal*); fold-vs-`GGML_HIP_FA_TILE_GQA6_FOLD=0` text + the decode-width KLD point (`gate-prefill-logits.sh --kv q8_0 --ub 1`); and the `INVARIANTS.md` r376 VGPR claim (the fold is now a `gqa6_fold` instantiation in its own TU rather than the 1233-line copy) |
| R03's D4 | R18 | see §6 item 1 |
| R05's residual six op cells | `TODO` #396, after the release | the row-list arm's call-site cost (2.6-6.7 % on six register-bound shapes) needs a per-rows kernel instantiation |

NVIDIA-only behaviour is **out of scope** (maintainer, 2026-11-29): keep upstream's behaviour, do not
benchmark it, do not chase it.  Other backends must merely not break (compile, no aborts, no uninstantiated
template pairs — `AGENTS.md` *Scope policy*).

---

## 8. Traps that have bitten this campaign (read before typing)

1. **The FA_QUANTS CMake cache does not follow `ggml/CMakeLists.txt`.**  `GGML_CUDA_FA_QUANTS` is a
   `CACHE STRING`, so an older `build-rocm` keeps the old list and configure either fails or silently builds
   the wrong instance set.  Fix `build-rocm/CMakeCache.txt` once (R05 needed `iq4_nl-iq4_nl` added).
2. **The `--version` stamp is the HEAD at configure time.**  Cherry-pick, *then* rebuild, *then* snapshot
   `bin-rNN`, or the snapshot names the previous commit.
3. **Auto-merged hunks can be semantically wrong.**  Read every auto-merged hunk in a file *both* sides
   touched, not only the `<<<<<<<` regions: R03's `n_rs_batch`/`n_pend` collision, R04's `need_f16` on a BF16
   instance, R05's `gqa_ratio_eff`/`ncols2` and the band block that still carried pre-refactor pointer
   arithmetic (it faulted on the GPU), and R05's `build_rs_inp_impl` argument list.  **The build is not the
   proof**: two of R05's five defects compiled fine and produced wrong numbers.
4. **`git checkout --ours/--theirs` during a cherry-pick updates the worktree but not the index** — `git add`
   the file or it stays `UU`.
5. **GPU faults write `gpucore.*.gpu` (~240 MB) into the cwd.**  Always `git status --short` before `git add`,
   and `rm` them.  `test-backend-ops` under a fault aborts with `HSA_STATUS_ERROR_MEMORY_FAULT`; the kernel
   name in the hang analysis names the instance (`flash_attn_tile<128, 128, 2, 1, …>`) — that is the fastest
   way to find which instance broke.
6. **`generate_cu_files.py` is manual and its output is committed.**  Run it from
   `ggml/src/ggml-cuda/template-instances/`; only the intended files may appear in `git status`.
7. **The pristine `db1165480` build hangs** on its first GPU compute (the r328 campaign's VMM base blocker:
   VMM on, an address reserve before `cuMemCreate`).  Block 00's revert is what makes every rung run.  Do not
   use `~/llama-pristine-r383`'s `build-rocm` as a GPU baseline (VMM-on, hangs); a pristine oracle needs its
   own `-DGGML_HIP_NO_VMM=ON` build dir.
8. **`~/llama-scratch` is unrelated WIP** (detached `3a4a96b61`, 23 uncommitted files) — do not touch it.
9. **Pin `HIP_VISIBLE_DEVICES` on every multi-device arm** — the 9950X3D iGPU (gfx1036) is enumerated and the
   gfx1201-only build aborts at load with `ROCm error: invalid kernel file`.  `0,2` = the x8 pair, `0,1,2` =
   all three R9700s (this box currently enumerates **one** card, device 0).
10. **`llama-cli` needs `--single-turn`** (plus `--no-display-prompt`); anything that can block goes inside
    `timeout`; **`-lv` is chosen by the arm** — a **text/hash** arm takes **no `-lv` at all**, a
    **census/mechanism** arm takes **`-lv 4`**.  `-lv 3` corrupts a hash *and* hides the ggml censuses.
11. **Never run benchmarks in parallel**, and size `-t` so the GPU IRQ cores stay free (`-t 8` here).
12. **A fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0`** on that run only (hipBLASLt keeps a
    per-start solution container).  The same rule applies to the expert-cache state on a MoE arm
    (`MOE_EXPERT_HEATMAP=load`).
13. **Throughput is not a correctness signal and text is not a performance signal.**  A uniform prefill shift
    is invisible to text (→ `gate-prefill-logits.sh`); a 8× kernel loss is invisible to both text and
    `llama-bench` (→ §2's op-level A/B).
14. **Large artifacts must not go in `/tmp`** (tmpfs here): KLD bases live in `~/.cache/rdna-boosts/gates`
    (the gate refuses a tmpfs base).  `/tmp` is fine for logs, perf dumps and the `/tmp/*.txt` A/B files.
15. **`test-backend-ops` modes**: default = correctness (`test`), `perf` = timing, `support` = probes.
    `-o <op>` filters ops, `-p <regex>` filters the case list (matched against the case's `vars()` string, e.g.
    `-p 'kv=4096'`, `-p 'hsk=128,hsv=128,nh=8'`).
16. **A `git cherry-pick --continue` needs `GIT_EDITOR=true`** in this harness or it blocks.

---

## 9. Path index

| path | what |
|---|---|
| `~/llama.cpp` | the ladder checkout, branch `rebase-r383` (never commit to its `master`, the pristine snapshot) |
| `~/llama.cpp/build-rocm` | the ladder build; `bin-rNN` snapshots inside `bin/` |
| `~/llama-cpp-rdna-boosts` | the delivery repo (policy `AGENTS.md`, records, `scripts/`, `patches/` — untouched until R18) |
| `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/` | this campaign: this file, `RUNGS.md`, `DECISIONS.md`, `COLD-START.md`, `HANDOVER-R05.md` (historical), `probe-*.py` |
| `~/llama-cpp-rdna-boosts/scripts/` | `extract-generated.py`, `gate-prefill-logits.sh`, `gate-gqa6-fold.sh`, `check-gpu-faults.sh`, `apply-all.sh`, `make-patches.sh`, `make-release.sh`, `validate-set.sh`, `check-rung-file-sets.py`, `check-gen-docs.sh`, `gate-optional-build.sh` (the last six are R18 work) |
| `~/llama-cpp-rdna-boosts/{AGENTS,INVARIANTS,WORKLOG,GREEDY-PURITY,MANIFESTS,BASELINE,TODO,ENVIRONMENT,DIAGNOSTIC,CONTRIBUTORS}.md` | the delivery records — read the one that names what you are about to touch |
| `/llm/models/` | local models (`Qwen3.5/4B/Q8_0/…`, `Qwen3.8/27B/…`, `Qwen3.6/35B-A3B/Q8_0/…`, the Gemma4 tree) |
| `~/.cache/rdna-boosts/gates` | gate bases (never `/tmp`) |

---

## 10. The immediate next action

```bash
cd ~/llama.cpp && git status --short && git log --oneline -1     # expect clean, 5a44ce409
git cherry-pick e36c79674                                        # R06, block 06: the MMB
```

**But first read `DECISIONS.md` D8** (`mmq-few.cu`/`quantize.cu`, upstream `8d19519d4` + `46f4da217`): the rung
reaches an OPEN entry, so the expected shape is *investigate → bring the maintainer the evidence and an
op-level A/B → then resolve*.  The concrete first step that was agreed at the handover: read those two upstream
commits against the delivery's block 06 (the MMB per-arch row table `mmb_arch_defaults` and the MMQ/MMVF
kernels), decide whether upstream's RDNA3.5 few-row MMQ **duplicates, replaces or complements** the delivery's,
and measure the affected op (`test-backend-ops perf -o MUL_MAT` / `MUL_MAT_ID`, plus a `llama-bench` prefill
depth curve in both arms of `GGML_CUDA_MMB_ROUTED`, and `gate-prefill-logits.sh` on the MoE shape since a
routing change is not bit-neutral) **before** changing anything.

---

# 11. STATUS 2026-11-29 (second session) — R06 landed and DONE; both blockers answered

This section supersedes §1 and §10.  The ladder is at `rebase-r383`:

| commit | what |
|---|---|
| `3b9b04d35` | block 06 (the MMB) ported — 11 files, +3216/−17 |
| `f44aedc73` | R06 rung repair: the two block-10 symbols block 06 uses, hoisted (owned by **block 10** at the re-cut) |

`~/llama.cpp` clean, snapshot `build-rocm/bin-r06` (= `commit f44aedc73`), delivery repo unchanged in
`patches/`.  Full detail: `RUNGS.md` §R06; the decisions: `DECISIONS.md` D8 + **D16**.

## 11.1 What was resolved (the rung's own work)

* 4 conflict regions in `ggml-cuda.cu`: the includes, the `ggml_cuda_mul_mat` dispatch (union with upstream's
  new `should_use_mmvf` signature, the delivery's `ne11_mmvf` verify-band rule kept), the **pre-move fusion
  dispatcher** (dropped — it lives in `fusion.cu`; block 06's one real hunk, the MMB fused gate+up+GLU arm, was
  inserted into `fusion.cu`'s `ggml_cuda_try_fuse`), and `graph_optimize` (upstream's `ggml_cuda_fusion_add_alloc_deps`
  structure + block 06's `ggml_cuda_set_device`).
* One **auto-merge defect** found by reading: `ggml_cuda_mul_mat_id` went from `void` to `bool` upstream and
  block 06's MMB-mmid arm merged as `return;` — fixed to `return false;`.
* The block-06 comment claiming upstream's few-row MMQ is "compiled out under HIP" was **wrong** after
  `8d19519d4`; corrected in-rung (the two predicates are disjoint by *shape*, not by backend).

## 11.2 Green (the rung's default configuration on gfx1201)

4B `100 chars sha=1c5d32ac537d`; 35B-A3B Q8_0 2-GPU `-sm tensor` `82 chars sha=923e256a18a4` (== bin-r05);
`MUL_MAT_ID` **1097/1097**; prefill-logit KLD **0.000000 / 100.000 %** against a base recorded from **bin-r05**
(27B Q8_0, wikitext, ctx 512 × 40); MMB census live (`MMB_CFG` + 79 `MMB_DENSE`, F32 router/shexp);
`llama-bench` MMB on→off on the MoE +1.06/+0.73/+1.21 % at pp512/2048/8192.

## 11.3 What the maintainer decided (both answered 2026-11-29)

**B1 / D16 — leave it, and hoist in a follow-up campaign.**  `TODO` **#397** carries it (move block 10's
`pool_stack` + the per-context `mmb_ctx_state` cache ahead of block 06, or split block 10 in two; then re-run the
IQ3_S dense arm, the routed arm and the MMB surfaces).  For the ladder that means: R06-R09 use
`GGML_CUDA_MMB=0` on a UD-quant model, the MMB dense/routed validation is owed at **R10**, and the two hoisted
symbols remain an R06 rung repair owned by block 10 in the re-cut.

**B2 / D8 — upstream's arm is invalid, the delivery's behaviour wins.**  Landed as `9fab4961e`: the whole AMD
few-row MMQ WMMA arm is gated **off** at the two selection sites (`mmq_few_wmma_arm_enabled()`); the launch
dispatch is untouched; `GGML_CUDA_MMQ_FEW_WMMA=1` is the A/B/bisect arm (`DIAGNOSTIC.md` §34, `INVARIANTS.md`
r383 (R06)).  Option 1 of the three was the faithful one; options 2 (adopt as the band's arm) and 3 (amend
invariant 1) both change the delivery.  The cost is measured, not ignored: the arm is worth **2-3x at n = 4..8**
(`test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'`: n=8 164.4 -> 56.2 µs), and `TODO` **#398** asks whether it
can become the band's *single* arm (selected from W=1) — which would satisfy invariant 1 by the uniform choice.
R07's port therefore has **nothing to delete**: the delivery's opt-in `--wmma-verify` stays as it is.

The hunk belongs to **block 07** in the re-cut (no delivery block touches `mmq-few.cu` today) — note it for R18.

## 11.4 Green, re-verified with the final `bin-r06` (`9fab4961e`)

4B `100 chars sha=1c5d32ac537d`; 35B-A3B Q8_0 2-GPU `-sm tensor` `82 chars sha=923e256a18a4` (== bin-r05);
`MUL_MAT_ID` **1097/1097**; prefill-logit KLD **0.000000 / 100.000 %** against the base recorded from bin-r05;
MMB census live; `llama-bench` MMB on→off +1.06/+0.73/+1.21 % at pp512/2048/8192.

## 11.5 Two open items — neither blocks R07

1. **`TODO` #397** (above) — the block-layer hoist.
2. **The residual width impurity.**  `test-logits-width-probe` on 27B UD-Q4_K_M (`P=4096`, `GGML_CUDA_MMB=0`):
   bin-r382 **PASS 0**; R06 **FAIL 0.176501** with the few-row arm off (and 0.189196 with it on, so the switch
   is live).  Something else in the rung tree is width-dependent inside the band — most plausibly the delivery's
   own band-uniformity work (block 07+: the mmvq per-type `calc_nwarps`/VDR and the MMQ `J` selection that make
   W=1..8 one arm).  **Re-run this probe at every rung** and name the rung that restores it; if R18 does not, it
   is a delivery-code loss in the port and rule 13 applies.  Command:
   `HIP_VISIBLE_DEVICES=0 GGML_CUDA_MMB=0 build-rocm/bin/test-logits-width-probe \
      /llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf \
      ~/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt 4096 512`

## 11.6 How to resume — R07

1. `cd ~/llama.cpp && git status --short && git log --oneline -4` → expect clean, `9fab4961e`.
2. `git cherry-pick 255178d60` (block 07, 14 files).  It owns the decode/prefill k-quant band, so it is the
   likely owner of the residual width impurity above — run the probe first, then port, then run it again.
3. Build, coherence (4B + 35B-A3B), `MUL_MAT_ID`, `gate-prefill-logits.sh` (re-record the base from `bin-r06`
   first, since this rung may restore the band), the width probe, and a decode A/B against `bin-r06`.
4. Then the campaign record: `RUNGS.md` §R07, any `DECISIONS.md` entry, a new self-contained handover.
