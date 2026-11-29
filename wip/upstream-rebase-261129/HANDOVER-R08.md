# HANDOVER — R08 onward, the r383 upstream re-base — self-contained resume document

## STANDING DIRECTIVE — how delivery code may be dropped (maintainer, 2026-11-29)

> **This section is MANDATORY in this handover and in EVERY subsequent handover of this campaign.  Copy it
> verbatim into each new `HANDOVER-RNN.md`.  It does not expire, it is not superseded by a later decision,
> and no rung may be closed without it being reproduced.**

**One of the primary features of the delivery repo is OPTIMIZED NATIVE BF16 SUPPORT for all RDNA3 / RDNA3.5 /
RDNA4 architectures** (stated in `AGENTS.md` and `INVARIANTS.md`).  The delivery repo exists to **override
upstream's inefficiencies**.  When rebasing, delivery code may be dropped **only** for something that is
**functionally AND performance-wise identical**.  Almost always, when the delivery repo has something in it,
it is there because it performs **up to 3× faster** than the upstream version.  Blindly dropping a delivery
change without verifying why it exists is precisely the wrong thing to do.

**What this means in practice, every rung:**

1. **A delivery override is presumed load-bearing.**  The burden of proof is on the *removal*, not on the
   code.  "Upstream's is newer / cleaner", "the old code is a copy" and "it is unreachable" are not evidence
   (`AGENTS.md` rule 13 already says this; this directive says the *default* is to keep).
2. **Prefer a union to a choice.**  If both forms can coexist — a second matcher, a second arm, a widened
   signature with defaults, a guarded branch — keep both and let the measurement decide.  Only pick a side
   when the two are mutually exclusive *in the same slot*.
3. **Never resolve a region by "take ours" or "take theirs" wholesale.**  Enumerate the differing lines and
   classify each: *union* / *delivery wins (with a reason)* / *upstream superset (with a proof)*.  A region
   whose sides differ is never "identical by inspection".
4. **Removal needs an op-level read on the shapes the code serves** — `test-backend-ops perf`, a kernel
   census, a VGPR/LDS read — not an end-to-end `llama-bench`, and never a green gate ladder alone
   (`AGENTS.md` rule 13; `RUNGS.md` §R05.8).
5. **If it cannot be measured here, it is OWED — never assumed.**  Keep the code and record the debt.
6. **A delivery arm that cannot fire yet is still kept.**  Its helpers may belong to a later block (the
   delivery's blocks are not dependency-closed — D16); that is a *hoist*, not a deletion.
7. **BF16 is a first-class requirement, not an optimisation to trade away.**  Anything touching the BF16
   path (K/V cache arithmetic, the tile/mma FA instances, the quantize/`type_src1` surface, the compute
   precision policy) is assumed to be there for the delivery's native-BF16 feature.

**Failure mode this directive exists to prevent:** at R08 the explicitly-scale-aware gate/up/GLU family
(`ggml_cuda_get_mul_mat_scale`, `ggml_cuda_get_mul_mat_id_scale`, the scale-aware
`mul_mat_q_fusion_matches`, the 212-line arm, two NVFP4 alloc-dep rules) was taken from upstream and the
delivery's family dropped as "superseded by upstream's tensor-scale mechanism" — with no measurement.  It
was restored after the maintainer's correction.  At R09 the same instinct dropped block 09's DPP-XOR arms
from the `float`/`float2` warp reductions (a documented `ENVIRONMENT.md` speedup) while the auto-merge had
correctly kept them in the `int` variant.  Both are in the record; do not repeat them.


**Read this file only.**  It is complete on its own and it supersedes `HANDOVER-R06.md` (kept as the R06 record),
`COLD-START.md` (a one-screen summary) and `HANDOVER-R05.md` (historical).  Where this file and an older one
disagree, this file wins.

Written 2026-11-29 at the end of the session that landed **R07** (block 07) and, before it, R06 (block 06) plus the
D8 purity amendment.  §7 is the new material: a measured playbook for **R08**, produced by a trial cherry-pick and
a per-hunk classification, so the next session starts with decisions instead of archaeology.

Sibling files in this directory are the *detail*: `RUNGS.md` (per-rung ledger and engineering reasoning — §R05.8,
§R06 and §R07 are the three to read), `DECISIONS.md` (the decision register D1–D17), `README.md` (method),
`probe-conflicts.py` / `probe-overlap.py` (the pre-flight maps), `COLD-START.md` (one screen).

---

> **R08 IS LANDED (2026-11-29)** — see `RUNGS.md` §R08 and `DECISIONS.md` D2/D2a for what actually happened:
> D2 was decided as **one dispatcher in upstream's `fusion.cu`** (maintainer's directive), the 26-hunk port
> was done with `git merge-file` (3 conflicts), and **four of this file's pre-flight claims were corrected by
> measurement** — D10's premise is false, block 08 carries a DS4/D2S6 `s` numerics change, the gate/GLU arm
> is superseded by upstream's tensor-scale form, and the §7.7 width-probe hypothesis is **refuted**.  The next
> rung is **R09** (`e66f6c5fd`).  Read `RUNGS.md` §R08 first; this file remains useful for the ladder table (§5)
> and the traps (§10).

## 0. What this campaign is, in one paragraph

The delivery (`~/llama-cpp-rdna-boosts/patches/`, 19 blocks, fork point `919794500`) is being **re-based onto
upstream `db1165480`** (247 upstream commits) as a **ladder: one `git cherry-pick` per block** onto branch
**`rebase-r383`** in `~/llama.cpp`, each rung resolved by hand, built and verified before the next.  Target
revision **r383**.  **R00–R07 are landed** (blocks 00–07) plus one delivery amendment; **the next rung is R08
(block 08, the fusion kernel set)** — the biggest rung of the climb and the first one whose main work is a
*relocation* rather than a merge (§7).  Nothing in `patches/`, `release.json`, `rdna-boosts-all.patch`, the fork,
`optional/` or `beta/` is touched until the final rung (R18).

## 1. Exact state — verify this first

```bash
cd ~/llama.cpp && git status --short && git branch --show-current && git log --oneline -6
ls -d ~/llama.cpp/build-rocm/bin-r0*
cd ~/llama-cpp-rdna-boosts && git status --short && git log --oneline -3
```

Expect: **clean worktree**, branch **`rebase-r383`**, tip **`6f80f82f9`**, thirteen commits on `db1165480`,
snapshots `bin-r03` … `bin-r07`; the delivery repo clean at `92336aac`.

| rung | block | commit(s) | state |
|---|---|---|---|
| R00 | 00 foundation | `c147e520d` | DONE |
| R01 | 01 all-reduce | `7291568bd` | DONE |
| R02 | 02 adaptive MTP | `ab0f471aa` | DONE |
| R03 | 03 chunked GDN | `160543524` | DONE (D4 open at R18) |
| R04 | 04 BF16 KV / native BF16 tile FA | `511b7a360` | DONE |
| R05 | 05 FA band, native quant K/V, derived kq mask, GQA-6 fold | `9ed4ac768` + repairs `329216db3`, `6d2965dff`, `5a44ce409` | DONE |
| R06 | 06 the MMB | `3b9b04d35` + repair `f44aedc73` | DONE (carries `TODO` #397) |
| — | **block 07 amendment (purity)** | `9fab4961e` | DONE (D8; see §6) |
| R07 | 07 k-quant band (mmvq VDR, Q6_K MMQ, Q1_0, grid pad) | `6f80f82f9` | DONE (carries the width-probe item) |

| item | value |
|---|---|
| build | `cd ~/llama.cpp && ~/bin/build-llama-rocm` → `build-rocm`, ROCm 10.2.0, gfx1201, VMM **on** |
| fast loop | `cmake --build ~/llama.cpp/build-rocm --target llama-cli llama-bench -j 16` (~10 s warm; ccache on) |
| coherence reference | **`100 chars` sha `1c5d32ac537d`** (`Qwen3.5-4B-Q8_0`, 1 GPU, `-sm layer`, `--seed 42 --temp 0 -n 20`) |
| MoE text reference | **`82 chars` sha `923e256a18a4`** (`Qwen3.6-35B-A3B-Q8_0`, **2 GPUs** `-sm tensor`, 5246-token prose prompt, same flags) |
| prefill-logit base | `~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-Qwen3.8-27B-Q8_0-rocm-10.2.0-gfx120X.kld` — recorded from **bin-r05**; bin-r06 and bin-r07 both read **0.000000 / 100.000 %** against it |
| model (text/KLD) | `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf`, `/llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf` |
| model (MoE) | `/llm/models/Qwen3.6/35B-A3B/Q8_0/Qwen3.6-35B-A3B-Q8_0.gguf` |
| model (Q4_K decode A/B) | `/llm/models/Qwen3/30B-A3B/Q4_K_M/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` |
| model (width probe) | `/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf` (Q4_K + IQ3_S tensors) |
| KLD corpus | `/llm/models/wikitext-2-raw/wiki.test.raw` |
| gate bases | `~/.cache/rdna-boosts/gates` (**never** `/tmp` — it is tmpfs) |
| GPUs on this box | **three** R9700 gfx1201 + the 9950X3D iGPU (gfx1036, enumerated as a HIP device — pin `HIP_VISIBLE_DEVICES` on every multi-device arm) |
| shipping reference / A/B baseline | `~/llama.cpp/build-rocm/bin-r382` (the r382 delivery: the ONLY build that passes every delivery gate today) |
| FA instance set in the CMake **cache** | must name `…;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3` (trap 1) |

## 2. THE RULE THIS CAMPAIGN EARNED (read before touching any kernel)

**A re-base must not drop or re-express delivery code without a measured A/B of *that code*, using an OP-LEVEL
instrument, on the shapes it serves.**

Why it exists: at R05 the port replaced block 05's two-instantiation FA K/V loader with upstream's single
implementation plus an unconditional `indices ? indices[k] : k`.  It was correct, every gate was green, the text
was identical, `llama-bench pp2048` moved −0.6 % (noise) — and it was **up to 8.0× slower** on attention-heavy
prefill.  With a data-dependent row index the addressing stops being affine and the compiler gives up the
unrolled/prefetched load ladder.

For every remaining rung:

1. **Before** replacing a delivery kernel/loader/dispatcher with upstream's, snapshot the build
   (`cp -a build-rocm/bin build-rocm/bin-ab-<what>`), change the code, and compare the two **op-level** on the
   shapes the code serves.  Keep whichever is faster; if the delivery's is faster, reproduce the delivery's
   *structure* (including `__noinline__`-style isolation tricks — they are load-bearing).
2. The instrument is `test-backend-ops`, not `llama-bench`:
   ```bash
   HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-backend-ops perf -o FLASH_ATTN_EXT \
     -p 'hsk=(128|256),hsv=(128|256),nh=(8|2)' 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > /tmp/perf-<arm>.txt
   ```
   then compare two arms with (this exact snippet was used at R05):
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
   for r,k,a,b in sorted((A[k]/B[k],k,A[k],B[k]) for k in set(A)&set(B))[:10]: print(f"{r:7.3f} {a:10.1f} {b:10.1f} {k[:90]}")
   EOF
   ```
   (If the two builds differ in the case-string fields, strip the new ones first: `re.sub(r",scale_gran=\d+,scale_view=\d+","",k)`.)
3. Three claims do **not** count as evidence: *"upstream's version is newer/cleaner"*, *"the old code is a
   copy"*, *"it is unreachable"* — the last needs a **reachability proof**.
4. Anything that **cannot** be measured here goes into `RUNGS.md` as **owed**, never assumed.  Anything
   **NVIDIA-only is out of scope** (maintainer, 2026-11-29: "this is an AMD focused repo") — keep upstream's
   behaviour, do not benchmark it, do not chase it.

Recorded as `AGENTS.md` rule 13, `INVARIANTS.md` r383, and `RUNGS.md` §R05.8.  Do not weaken it.

## 3. How to run a rung (the recipe)

```bash
cd ~/llama.cpp                                  # branch rebase-r383, clean
git cherry-pick <source commit from the ladder>
#   conflicts: resolve per the delivery's intent (§4), `grep -n '^<<<<<<<' <file>` to prove zero markers left,
#   and READ every auto-merged hunk in a file BOTH sides touched (trap 3)
git add -A && git status --short                # NEVER add a gpucore.*.gpu (trap 5)
GIT_EDITOR=true git cherry-pick --continue      # (trap 16: without GIT_EDITOR it blocks)
~/bin/build-llama-rocm                          # whole-set build; there is NO per-block build requirement
B=build-rocm/bin; M=/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf
HIP_VISIBLE_DEVICES=0 timeout 300 $B/llama-cli -m $M -ngl 99 -sm layer -p "The capital of France is" \
  -n 20 --seed 42 --temp 0 --no-display-prompt --single-turn > /tmp/rNN-f16.log 2>&1
python3 ~/llama-cpp-rdna-boosts/scripts/extract-generated.py /tmp/rNN-f16.log    # expect 1c5d32ac537d
```

Then, **in this order**:

1. the rung's own gate from `AGENTS.md` → *Pick the gate for what you changed* (R08's set is in §7.6);
2. `./scripts/gate-prefill-logits.sh` for anything touching a prefill kernel or a default-on approximate path
   (reuse the bin-r05 base while the tree is still bit-identical; re-record from the **previous rung's**
   `llama-perplexity` with `--ppl build-rocm/bin-rNN/llama-perplexity --record` when it is not);
3. the §2 op-level A/B for anything that replaced delivery code;
4. **rebuild after `cherry-pick --continue`** so the `--version` stamp names the new commit (trap 2), then
   `rm -rf build-rocm/bin-rNN && cp -a build-rocm/bin build-rocm/bin-rNN`;
5. update `RUNGS.md`'s ledger row **and** a `## RNN` section: conflicts, resolutions, gate numbers, A/B table,
   findings, owed items.  `DECISIONS.md` gains/updates an entry for every judgement call;
6. commit the campaign record in `~/llama-cpp-rdna-boosts` (the ladder commits live in `~/llama.cpp` and are
   never pushed anywhere).

**A rung that reaches an OPEN entry in `DECISIONS.md` stops and asks** the maintainer.  A green gate ladder is not
approval, and a *new block*, a *renumbering*, or *moving a feature across blocks* is always asked first.

Rung repairs are **separate commits** (`rdna-boosts: block N rung repair (RNN): …`); at R18 each is squashed into
the block that owns its symbols.  R06's repair belongs to block 10, R07's amendment to block 07 — keep that
ownership note in the commit message, because the re-cut reads it.

## 4. How to resolve a conflict (what "the delivery's intent" means)

The delivery's block commit is `<source commit>`; its own parent is the delivery's previous block.  So:

```bash
git diff <block>^ <block> -- <file>     # the block's OWN delta for any file
git show <block>:<file>                  # the delivery's full file at that block
git log --oneline 919794500..db1165480 -- <file>   # which upstream commits touched it in the re-base
```

Precedents that hold for the rest of the ladder (each earned by a rung, all in `RUNGS.md`):

* **Union, not choice**, for anything additive on both sides (fields, tests, dispatch arms, parameters).
* **A delivery *model* beats an upstream *mechanism*** when the delivery's was tuned on this hardware — but only
  with the §2 measurement (R05: two-instantiation loader 8×; the delivery's pre-refactor tile text correctly NOT
  merged, because upstream's typed-loader refactor is the mechanism the delivery re-expresses itself on — D1).
* **Watch for the same slot used for two things.**  R03: `n_rs_batch`/`n_pend` both landed in GDN op param 1.
  R05: the derived kq mask and upstream's indexed bias both wanted `src[6..8]` → `GGML_MAX_SRC` 10 → 11 (D12).
* **A delivery load-bearing `__noinline__` / TU isolation is a measurement, not a style choice** (R05 §R05.8).
* **The delivery's own superseded decisions are decisions**, not accidents (block 05's D16 rotation is absent on
  purpose, r268).  Check `patches/README.md`'s per-block rows before "restoring" anything.
* **A changed *signature* on the other side is where the silent bugs live.**  R06: `ggml_cuda_mul_mat_id` became
  `bool` upstream and block 06's arm merged as `return;`.  R07: upstream typed the MMVF src1 (`T_y`) and block
  07's new `mul_mat_vec_f_vb` (F32-activation only) would have read a BF16 src1 as floats — the *compile error*
  caught it, and a compile error is luck.  R07 also needed `warp_reduce_sum<warp_size, false>` in a batched
  reduce because upstream's new `only_lane0_is_used` default leaves only lane 0 correct.

## 5. The ladder (the remaining rungs)

| rung | blk | source commit | pre-flight conflicts | open decisions | what it is |
|---|---|---|---|---|---|
| **R08** | 08 | `388c0b282` | **21 regions / 8 files (measured, §7)** | **D2, D9, D10, D17** | the fusion kernel set (upstream moved the dispatcher to `fusion.cu`) |
| R09 | 09 | `e66f6c5fd` | 11 | D7 | MoE host-expert / expert-cache layer + the Meta split-state cache |
| R10 | 10 | `a83d0b580` | 12 | D2 (second half) | the fusion dispatcher (`ggml-cuda-try-fuse.cu`) + slab + TQ |
| R11 | 11 | `3d0e343ec` | 8 | D3 | QSA / qwen4exp / the FA indexed bias + mask surface |
| R12 | 12 | `c235b3b22` | 6 | D9 (residual) | top-k MoE norm/bias, transport, campaign remainder |
| R13 | 13 | `d8f1008af` | 3 | — | Meta backend / allocator |
| R14 | 14 | `6a16fbbe1` | 3 | D4 | the streamed KV: `--kv-window`, `--kv-attendance-pool`, the MTP draft ring |
| R15 | 15 | `03b79645e` | 0 | D7 (residual) | the UMA GTT expert store / `-lme` host-expert budget |
| R16 | 16 | `85881b01b` | 1 | — | the server (admission, KV full stop, fair share, parking) |
| R17 | 17 | `b9a3c9b6e` | 1 | — | the speculator / DFlash |
| R18 | 0300 | `a3ca9de0a` | 1 | D6 | the temporary `-sm relaxed-tensor` block + **all** the final-rung obligations (§8) |

## 6. Decision register — status (`DECISIONS.md` has the reasoning)

| id | status | one line |
|---|---|---|
| D1 / D1a | **DECIDED, LANDED R04** | re-port onto upstream's typed FA loader; **native BF16 arithmetic is a correctness requirement** |
| **D2** | **OPEN (R08 — the rung's central question)** | the delivery's fusion arms must live in upstream's `fusion.cu`; does the delivery follow that layout, or keep its own TU?  §7.2 |
| D3 | OPEN (R11) | upstream's FA *indexed bias* vs the delivery's qwen4exp work — same mechanism or additional? |
| D4 | **DECIDED (keep the union), A/B OWED at R18** | upstream's GDN replay subsumes block 03's snapshot rollback; apply D4's rule verbatim at R18 |
| D5 | MERGE at R03 | recurrent states read in place |
| D6 | RECORDED (R00) | `SPLIT_AXIS_UNKNOWN` default, `NONE` = "one device"; **re-examine against `0300` at R18** |
| D7 | OPEN (R09/R15) | `moe-cache` cross-backend experts / host-weight copy |
| **D8** | **DECIDED 2026-11-29, LANDED** | upstream's AMD few-row MMQ WMMA is invalid where it breaks the band → gated **off** (`GGML_CUDA_MMQ_FEW_WMMA=1` is the A/B arm, `DIAGNOSTIC.md` §34); the R07 opt-in `--wmma-verify` stays as is; `TODO` #398 asks whether the arm can become the band's *single* arm (it is worth 2–3× at n = 4..8) |
| **D9** | **OPEN (R08/R12) — evidence gathered, §7.3** | upstream's top-k-MoE fusion **is the delivery's + a sum-bias extension**: take upstream's matcher, port the delivery's kill-switch |
| **D10** | **OPEN (R08) — evidence gathered, §7.4** | upstream's `rms_norm_mul_rope` is a **superset** of the delivery's matcher (MROPE/IMROPE + block tuning): take upstream's |
| D11 | DECIDED, LANDED R05 | delivery's untyped mma TU per shape with a runtime K/V-pair dispatch; the model question is `TODO` #396, after r383 |
| D12 | DECIDED, LANDED R05 | `GGML_MAX_SRC` 10 → 11; derived kq mask owns `src[8..10]`, indexed bias keeps `src[6..7]` |
| D13 | CLOSED (non-issue) | BF16 `q_global` is unreachable on RDNA2 |
| D14 | DECIDED, LANDED R05 | the two-instantiation row-list loader, `__noinline__` and all |
| D15 | DONE (R05) | the GQA-6 fold is a `gqa6_fold` instantiation; **its numerics are unverified here** (§9) |
| D16 | **RECORDED + DECIDED (R06)** | the delivery's block layers are not dependency-closed; leave it, hoist in a follow-up campaign (`TODO` #397); R06-R09 use `GGML_CUDA_MMB=0` on UD-quant shapes, MMB dense/routed validation owed at **R10** |
| **D17** | **NEW, OPEN (R08)** | upstream's **Inkling-2 chain fusions** (`0e4e925e8`: `l2_clip_f32` in `norm.cu`, a new `inkling2.cu`, 608 lines of matchers in `fusion.cu`) landed on the delivery's norm/L2/conv territory — same file, same dispatcher region, different mechanism.  §7.5 |

## 7. R08 PLAYBOOK — block 08, the fusion kernel set  ·  `388c0b282`

Landed on measurement, not on the pre-flight estimate.  Everything below was produced by a **trial
`git cherry-pick --no-commit 388c0b282`** (aborted afterwards; the tree is clean at `6f80f82f9`).

### 7.1 The shape of the rung

* 38 files, **+5858 / −461** — the second-biggest block of the set.
* **21 conflict regions across 8 files**:

| file | regions | size (largest) | what it is |
|---|---|---|---|
| `ggml-cuda.cu` | 4 | **2301 lines** (ours = 1) | the **dispatcher move** (D2) + graph capture + alloc deps |
| `quantize.cu` | 5 | 106 lines (ours = 7) | upstream's chunked quantizer API + the few-row WMMA quantizer (D8's file) |
| `mmvq.cu` | 3 | 36 / 28 / 12 | `calc_nwarps` per-type rows (RDNA1 vs the delivery's), the src1 Q8_1 *cache* vs upstream's plain buffer, and a `warp_reduce_sum` lane-0 flag |
| `topk-moe.cu` | 3 | 15 / 14 / 5 | D9 (upstream's `norm_bias` field + the SCALE-bias chain) + the delivery's kill-switch/env |
| `mmq.cu` | 3 | 11 / 5 / 5 | upstream's `quantize_*_cuda(src1->data, src1->type, …, q8_1_chunks)` signature vs the delivery's calls — mechanical |
| `norm.cu` | 1 | 112 (ours = 63) | **D17**: upstream's `l2_clip` vs the delivery's `l2_norm_pair`/`norm_l2_gate` arms |
| `norm.cuh`, `quantize.cuh` | 1 each | 12 / 24 | signatures |

* 13 of block 08's 45 `ggml-cuda.cu` hunks stay in `ggml-cuda.cu` (graph capture ×7, `buffer_get_tensor`,
  `buffer_set_tensor_2d`, `graph_set_enabled`, `graph_optimize`, `device_supports_op`, `kernel_can_use_pdl`).
  **The other 32 target functions that now live in `fusion.cu`** — 25 of them in `ggml_cuda_try_fuse` alone.

### 7.2 D2 — the relocation, and the 12 symbols that have no home yet

The delivery's block-08 arms exist **nowhere** in the re-based tree.  This is the payload that must be
re-expressed into `fusion.cu` (and, for the kernels, into their own files):

| symbol | delivery file | what it fuses |
|---|---|---|
| `ggml_cuda_should_fuse_mul_q8_1` + `ggml_cuda_find_mul_q8_1_matmul` | `ggml-cuda.cu` | MUL → pre-quantised **Q8_1** activation for a following MMVQ (the delivery's "row-generic" band work) |
| `ggml_cuda_should_fuse_mul_mat_vec_q` (**modified**: `verify_band` arg) | `ggml-cuda.cu` | the same fusion extended to the **whole verify band** (`GGML_CUDA_FUSE_Q8_1_VERIFY`) — this is the most likely fix for the width probe (§7.7) |
| `ggml_cuda_scale_unary_try_fuse` | `unary.cu/.cuh` | SCALE → UNARY (→ SCALE) chains |
| `ggml_cuda_add_softplus_mul_try_fuse` + `ggml_cuda_op_add_softplus_mul` | `unary.cu/.cuh` | ADD → SOFTPLUS → MUL (the GDN `dt/ssm_a` chain) |
| `ggml_cuda_op_ssm_conv_l2_gatebeta` | `mmvq.cu/.cuh` | SSM_CONV → L2_NORM → gate/beta |
| `ggml_cuda_op_shexp_down_gate` | `mmvq.cu/.cuh` | shared-expert down + gate |
| `ggml_cuda_op_gate_beta_verify` | `mmvq.cu` | the verify-band gate/beta chain |
| `ggml_cuda_op_rms_norm_q8_1` | `norm.cu/.cuh` | RMS_NORM → Q8_1 (pre-quantise for MMVQ) |
| `ggml_cuda_op_l2_norm_pair` | `norm.cu/.cuh` | the GDN L2-norm pair |
| `ggml_cuda_stage_pin` | `ggml-cuda.cu` | the pinned host staging buffer for `set_tensor_2d` |
| `ggml_cuda_rdna3_5_dense_glu_disabled` | `ggml-cuda.cu` + `mmvq.cu` | **the delivery's own band-uniformity guard** for RDNA3_5 (its comment records W=1 vs W=8 text divergence and that skipping the fusion restores it) |
| `ggml_cuda_topk_moe_fusion_disabled` | `ggml-cuda.cu` | the A/B kill-switch for the fused MoE router |

Four symbols **do** already exist in `fusion.cu`, and the comparison is already done:

| symbol | verdict |
|---|---|
| `ggml_cuda_topk_moe_group_fusion` | **byte-identical** to the delivery's — nothing to do |
| `ggml_cuda_match_moe_weighted_reduction` | **byte-identical** — nothing to do (block 10 deletes it as superseded) |
| `ggml_cuda_topk_moe_fusion` | upstream = **the delivery's + D9's norm-bias extension** (§7.3) |
| `ggml_cuda_should_fuse_rms_norm_mul_rope` | upstream = **a superset** of the delivery's (§7.4) |

**The decision (D2), stated plainly:** upstream's `fusion.cu` is now the ONE dispatcher (`ggml_cuda_try_fuse`,
`ggml_cuda_can_fuse`, the matchers, `ggml_cuda_fusion_add_alloc_deps`), and **block 10 of the delivery plans its
own dispatcher TU** (`ggml-cuda-try-fuse.cu`).  Both cannot be the dispatcher.

* **Option A (recommended): follow upstream's layout.**  Every arm above is re-expressed inside `fusion.cu`, the
  delivery's block-10 plan becomes "add these arms" rather than "own a TU", and `ggml-cuda-try-fuse.cu` is never
  created.  Cost: block 10's rung (R10) is then a smaller, arm-by-arm rung — which is also what its 12 pre-flight
  conflicts suggest it already is.  Benefit: one dispatcher, upstream's ordering and alloc-dep registration, and
  the ladder stops fighting the move at every later rung.
* **Option B: keep the delivery's TU** (`ggml-cuda-try-fuse.cu`) and have upstream's `fusion.cu` delegate to it,
  or vice versa.  Cost: two dispatchers, a hand-off, and the order in which matchers run becomes a delivery
  decision that has to be re-measured; and block 10's `try_fuse_legacy()` history (see its commit message) shows
  how easily the two copies drift (a stale duplicate arm silently fired on qwen35moe).
* **Ask first**: this moves a delivery feature across a block boundary (block 08's arms into block 10's
  territory) — that is the maintainer's call, per `AGENTS.md`.

### 7.3 D9 — upstream's top-k MoE norm+sum-bias fusion  ·  **recommendation: take upstream's**

`51ab45e3c` (+43/−23, 3 files) extends the **existing** `ggml_cuda_topk_moe_fusion` matcher and its kernel:
`args.norm_bias` plus the `SCALE`-with-scale-1 alternative to the `CLAMP` denominator ("DeepSeek-V4.1,
Inkling 2").  A body diff against block 08's version shows upstream's is **the delivery's function plus that
extension** — same arms, same order, no delivery hunk is superseded.

Resolution: **take upstream's matcher wholesale** into `fusion.cu`, port the delivery's
`ggml_cuda_topk_moe_fusion_disabled` kill-switch and block 08's `topk-moe.cu` additions (+234 lines: the sorted /
deterministic tie-break env `GGML_CUDA_TOPK_SORTED`, the score/weight kernels) on top, and re-check that the
delivery's `norm_bias`-less paths still read the same text.  Gate: same-seed text on a MoE (qwen35moe), plus
`gate-prefill-logits.sh` on the MoE shape if any routing arithmetic moved.

### 7.4 D10 — upstream's RMS_NORM+MUL+MROPE/IMROPE fusion  ·  **recommendation: take upstream's**

`922cff91e` extends upstream's own `rms_norm_mul_rope` (which block 04 already adopted, adding the BF16
destination arm) with **MROPE/IMROPE support, a `sections[]` validity test and a 64-thread block tuning for
multi-token ncols ≤ 256**.  The delivery's matcher at block 08 is the *pre-MROPE* version (it refuses any mode
other than NORMAL/NEOX).

Resolution: **take upstream's matcher**, i.e. accept MROPE/IMROPE — the kernel already supports it (block 04 took
upstream's `rope.cu`), and the delivery's own rope fusion (`ggml_cuda_should_fuse_rope_set_rows`, the r328
ROPE→SET_ROWS arm) is a **different** arm that must be relocated, not merged.  Check the BF16 destination arm
survived the `rope.cu` rewrite (that is block 04's D1a correctness requirement).

### 7.5 D17 (new) — upstream's Inkling-2 chain fusions landed on the delivery's norm territory

`0e4e925e8` adds `l2_clip_f32` + `ggml_cuda_op_l2_clip` to `norm.cu/.cuh`, a whole new `inkling2.cu` (396 lines),
608 lines of matchers in `fusion.cu`, and 332 lines of `test-backend-ops` coverage.  That is the region of the
112-line `norm.cu` conflict, next to the delivery's `l2_norm_pair` / `norm_l2_gate` arms.

These are **different ops and different chains**, so the expectation is a plain union (both kernel sets, both
matcher families), with one thing to check: whether any `ggml_cuda_can_fuse(...)` op-sequence **collides** with a
delivery arm (the same node chain matched by two matchers — first match wins, so the order becomes a numerics
decision).  If a collision exists, stop and ask; if not, this is mechanical.  Record it in `DECISIONS.md` as D17
either way.

### 7.6 R08's gate set (from `AGENTS.md` → *Pick the gate for what you changed*)

| what block 08 changes | gate |
|---|---|
| a norm fusion, `norm-gated.cu`, an alloc-dep registration, a fusion that pre-dispatches a node | `scripts/gate-norm-rows-alias.sh` |
| the GDN gate/beta chain (the `add_softplus_mul` / `gate_beta_verify` / `ssm_conv_l2_gatebeta` arms) | `scripts/gate-gdn-epi.sh` + `tests/test-fusion-gate-beta-multiseq` |
| the fusion-window range check / a fusion's out-node set | `scripts/gate-fusion-alias-copy.sh` |
| the allocator's in-place rule | `scripts/gate-glu-inplace.sh` |
| a fusion's reader count | `scripts/gate-lora-fusion.sh` |
| anything prefill (mmq/quantize/norm/ssm) | `scripts/gate-prefill-logits.sh` |
| everything | same-seed text (4B + 35B-A3B), `MUL_MAT_ID` 1097/1097, and the **width probe** (§7.7) |

**Some of these gates will not pass at R08, and that is expected** — they exercise the *assembled* delivery
(e.g. the alloc-dep registration they read is block 10's).  Run them, record the reading, and say which block they
are waiting on; do **not** "fix" a gate to make a rung green.

### 7.7 The width probe — run it before and after R08 (the rung's real chance to explain itself)

```bash
cd ~/llama.cpp
HIP_VISIBLE_DEVICES=0 GGML_CUDA_MMB=0 timeout 900 build-rocm/bin/test-logits-width-probe \
  /llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf \
  ~/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt 4096 512
```

`width_purity=PASS` is the contract (row 0 of a W-token batch must hash identically for W = 1..8).  Current
readings: **bin-r382 PASS (maxdiff 0)**, R06 **FAIL 0.176501**, R07 **FAIL 0.208482**.  The number is *not* a
damage meter — each rung puts a different kernel mix in the band — but PASS/FAIL is the signal.

Already ruled out at R07 (do not re-run these): flash attention (`FA=0` → 0.124605), the MMVQ per-width kernels
(band forced to MMQ → 0.192109), MMQ's `J` selection (`GGML_CUDA_MMQ_J_MAX` 16/32 → unchanged), GDN (a dense 4B
fails too, 0.170814).  A temporary dispatch trace showed the band running `mmvq` (quantized) + `mmvf` (f16) at
n = 1..8.

**Hypothesis, and it is now nameable:** the delivery makes W = 1..8 bit-identical by serving the band through the
**row-generic fused paths that block 08 adds** — `ggml_cuda_should_fuse_mul_mat_vec_q(..., verify_band = true)`
plus `ggml_cuda_should_fuse_mul_q8_1` (both in the D2 payload above), whose own comment says so: *"the verify
band (2..8 tokens) takes them too; the quantized values are the ones `quantize_q8_1` would write, so W = 1..8
stay bit-identical"*.  If R08 turns the probe green, the item is closed **and** it names the block that owns the
band.  If not, carry it forward (R09/R10) and say so in the ledger; if it is still red at R18 it is a
delivery-code loss in the port and rule 13 applies.

## 8. The final rung's obligations (R18) — do not start early

1. **D4 A/B** (GDN replay vs the snapshot fallback) on the delivery's own MTP/rollback shapes + the chunked
   prefill arms; apply D4's rule verbatim; record in `RUNGS.md` §R18 **and** `WORKLOG.md`.
2. **D6 / `0300`**: does upstream's single-device TP fix make `-sm relaxed-tensor` unnecessary?
3. **Re-cut the blocks from the ladder**: squash every rung repair into its owning block **as named in the repair
   commit message** (R06's repair → block 10; R07's `9fab4961e` amendment → block 07; block 08's relocated arms →
   whichever block the D2 answer assigns), then `scripts/make-patches.sh` from a canonical fork at `db1165480`,
   then `scripts/make-release.sh` (never hand-edit hashes), then `rdna-boosts-all.patch`.
4. **File-set reconciliation**: `scripts/check-rung-file-sets.py --rung NNNN --new-chain ~/llama.cpp --new-base
   db1165480` per rung and on the whole set; deliberate retirements get a row in
   `patches/FILE-SET-RETIREMENTS.tsv` (R05 raises `GGML_MAX_SRC`, renames FA instance files and drops the
   unreachable `f8_e4m3` tile instances — all need rows/notes).
5. **Re-cut `optional/0100` and `optional/0101`** against the new default tree + `scripts/gate-optional-build.sh`
   (gate 47) + `gate-mixed-kv.sh`.
6. **Regenerate the three generated docs** (`tools/{cli,completion,server}/README.md`) with
   `scripts/check-gen-docs.sh`; block 16 owns the fold.  **Block 07 adds `--wmma-verify`, so block 07 or 16 must
   carry its regeneration — check who owns `common/arg.cpp` last.**
7. **The full gate ladder** per `MANIFESTS.md`, then `scripts/fork-refresh.sh --build --gates --push` (personal
   fork only) and the off-host container build + `--verify-only`.
8. `WORKLOG.md` entry (top), `INVARIANTS.md` amendments, `patches/README.md` block notes, `CONTRIBUTORS.md` rows,
   `wip/CAMPAIGNS.md`, and **zero-tombstone cleanup** of anything the climb orphaned.
9. `TODO` **#396** (typed vs untyped FA instantiations) and **#397** (the block-layer hoist) and **#398** (the
   few-row MMQ band purity) all start *after* the release, not before.

## 9. Owed validations (owed ≠ done)

| item | where | what |
|---|---|---|
| **R05's GQA-6 fold** | **`ssh fingon`** (gfx1100, RDNA3_0), after the last rung, before promotion | the fold's census on a real launch (impossible here: gfx1201 has no RDNA3_0, so gate 50 proves only the *refusal*); fold-vs-`GGML_HIP_FA_TILE_GQA6_FOLD=0` text + the decode-width KLD point; and the `INVARIANTS.md` r376 VGPR claim |
| **R06's MMB dense/routed arms** | R10 (block 10 lands the fix) | the IQ3_S dense prefill (`TODO` #397; `GGML_CUDA_MMB=0` is the R06-R09 workaround) and the routed-MMB arm on an IQ-family MoE |
| **width purity** | R08 onward | §7.7 — run at every rung until it is green |
| **D8 residual** | `TODO` #398 | whether upstream's few-row MMQ WMMA can be the band's single arm (worth 2–3× at n = 4..8; the op-level curve is in `RUNGS.md` §R06.5) |
| R05's residual six op cells | `TODO` #396, after the release | the row-list arm's call-site cost needs a per-rows kernel instantiation |

NVIDIA-only behaviour is **out of scope**: keep upstream's behaviour, do not benchmark it.  Other backends must
merely not break (compile, no aborts, no uninstantiated template pairs — `AGENTS.md` *Scope policy*).

## 10. Traps that have bitten this campaign (read before typing)

1. **The FA_QUANTS CMake cache does not follow `ggml/CMakeLists.txt`.**  `GGML_CUDA_FA_QUANTS` is a `CACHE
   STRING`, so an older `build-rocm` keeps the old list.  Fix `build-rocm/CMakeCache.txt` once; it must name
   `…;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3`.
2. **The `--version` stamp is the HEAD at build time.**  Cherry-pick → **`--continue`** → rebuild → snapshot
   `bin-rNN`.  (A build made during an in-progress cherry-pick names the *previous* commit.)
3. **Auto-merged hunks can be semantically wrong.**  Read every auto-merged hunk in a file *both* sides touched.
   R03's `n_rs_batch`/`n_pend`; R04's `need_f16` on a BF16 instance; R05's `gqa_ratio_eff`/pointer arithmetic;
   R06's `return;` in a `bool` function; R07's `T_y`-typed src1 in an F32-only kernel and a `warp_reduce_sum`
   lane-0 flag.  **The build is not the proof**: two of R05's five defects compiled fine and produced wrong
   numbers.
4. **`git checkout --ours/--theirs` during a cherry-pick updates the worktree but not the index** — `git add`.
5. **GPU faults write `gpucore.*.gpu` (~240 MB) into the cwd.**  Always `git status --short` before `git add`.
6. **`generate_cu_files.py` is manual and its output is committed.**  Run it from
   `ggml/src/ggml-cuda/template-instances/`; only the intended files may appear in `git status`.
7. **The pristine `db1165480` build hangs** on its first GPU compute (the r328 campaign's VMM base blocker: VMM
   on, an address reserve before `cuMemCreate`).  Block 00's revert is what makes every rung run.  Do not use
   `~/llama-pristine-r383`'s `build-rocm` as a GPU baseline; a pristine oracle needs `-DGGML_HIP_NO_VMM=ON`.
8. **`~/llama-scratch` is unrelated WIP** (detached `3a4a96b61`, 23 uncommitted files) — do not touch it.
9. **Pin `HIP_VISIBLE_DEVICES` on every multi-device arm** — the iGPU is enumerated and the gfx1201-only build
   aborts at load with `ROCm error: invalid kernel file`.  This box enumerates **three** R9700s: `0,1` for the x8
   pair, `0,1,2` for all three, `0` for single-device arms.
10. **`llama-cli` needs `--single-turn`** (plus `--no-display-prompt`); anything that can block goes inside
    `timeout`; **`-lv` is chosen by the arm** — a text/hash arm takes **no `-lv`**, a census/mechanism arm takes
    **`-lv 4`**.  `-lv 3` corrupts a hash *and* hides the ggml censuses.
11. **Never run benchmarks in parallel**; size `-t` so the GPU IRQ cores stay free (`-t 8` here).
12. **A fresh-process comparison needs `ROCBLAS_USE_HIPBLASLT=0`** on that run only.  The same rule applies to a
    MoE arm's expert-cache state (`MOE_EXPERT_HEATMAP=load`).
13. **Throughput is not a correctness signal and text is not a performance signal.**  A uniform prefill shift is
    invisible to text (→ `gate-prefill-logits.sh`); an 8× kernel loss is invisible to both text and `llama-bench`
    (→ §2's op-level A/B).
14. **Large artifacts must not go in `/tmp`** (tmpfs here): KLD bases live in `~/.cache/rdna-boosts/gates`.
15. **`test-backend-ops` modes**: default = correctness, `perf` = timing, `support` = probes; `-o <op>`,
    `-p <regex>` (matched against the case's `vars()` string).
16. **A `git cherry-pick --continue` needs `GIT_EDITOR=true`** in this harness.
17. **`git cherry-pick --no-commit` leaves no sequencer state**, so `git cherry-pick --abort` will refuse; use
    `git reset --hard <tip>` to clean up a trial pick (and never do it with work in the tree).
18. **A trial cherry-pick is the cheapest pre-flight there is** — use it before planning a rung (that is how §7
    was produced), and always `git reset --hard <tip>` afterwards.

## 11. Path index

| path | what |
|---|---|
| `~/llama.cpp` | the ladder checkout, branch `rebase-r383` (never commit to its `master`, the pristine `db1165480` snapshot) |
| `~/llama.cpp/build-rocm` | the ladder build; `bin-rNN` snapshots inside `bin/`; `bin-r382` is the shipping A/B baseline |
| `~/llama-cpp-rdna-boosts` | the delivery repo (policy `AGENTS.md`, records, `scripts/`, `patches/` — untouched until R18) |
| `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/` | this campaign: **this file**, `RUNGS.md`, `DECISIONS.md`, `COLD-START.md`, `HANDOVER-R06.md` (R06 record), `HANDOVER-R05.md` (historical), `README.md`, `probe-*.py` |
| `~/llama-cpp-rdna-boosts/scripts/` | `extract-generated.py`, `gate-prefill-logits.sh`, `gate-norm-rows-alias.sh`, `gate-gdn-epi.sh`, `gate-fusion-alias-copy.sh`, `gate-glu-inplace.sh`, `gate-lora-fusion.sh`, `check-gpu-faults.sh`, `apply-all.sh`, `make-patches.sh`, `make-release.sh`, `validate-set.sh`, `check-rung-file-sets.py`, `check-gen-docs.sh`, `gate-optional-build.sh` (the last six are R18 work) |
| `~/llama-cpp-rdna-boosts/{AGENTS,INVARIANTS,WORKLOG,GREEDY-PURITY,MANIFESTS,BASELINE,TODO,ENVIRONMENT,DIAGNOSTIC,CONTRIBUTORS}.md` | the delivery records — read the one that names what you are about to touch (`DIAGNOSTIC.md` §34 is the R06 amendment's env var) |
| `/llm/models/` | local models (see §1 for the ones this campaign uses) |
| `~/.cache/rdna-boosts/gates` | gate bases (never `/tmp`) |

## 12. The first 30 minutes of the next session

```bash
# 1. state (§1) — expect clean, rebase-r383, 6f80f82f9, bin-r03..bin-r07
cd ~/llama.cpp && git status --short && git log --oneline -3 && ls -d build-rocm/bin-r0*

# 2. the canary, so R08 has a "before" (expect FAIL, ~0.21)
HIP_VISIBLE_DEVICES=0 GGML_CUDA_MMB=0 timeout 900 build-rocm/bin/test-logits-width-probe \
  /llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf \
  ~/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt 4096 512 | tail -2

# 3. read the three sections that decide the rung
sed -n '/^## D2/,/^## D3/p' ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/DECISIONS.md   # D2
sed -n '/^### 7.2/,/^### 7.6/p' ~/llama-cpp-rdna-boosts/wip/upstream-rebase-261129/HANDOVER-R08.md  # this file

# 4. ASK the maintainer D2 (and confirm D9/D10/D17 as recommended in §7.3-§7.5) BEFORE typing code:
#    the answer decides where ~600 lines of the delivery's fusion arms live in the final patch set.

# 5. then: git cherry-pick 388c0b282   (expect 21 regions / 8 files, per §7.1)
```

**Do not** start R08 by resolving conflicts and asking D2 afterwards: the first conflict (`ggml-cuda.cu`, 2301
lines) *is* D2, and its resolution is different under option A and option B.
