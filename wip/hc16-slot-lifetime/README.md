# MMB HC16 — the BF16 producer slot's lifetime on qwen4exp/gfx1151

**Status: ROOT-CAUSED AND FIXED IN THE WORKING TREE (2026-12-04, `r426`), PENDING PROMOTION.  The defect is a
producer that publishes its BF16 producer slot and does not fill it (the plain-UNARY *strided* kernel); the fix is
`ggml/src/ggml-cuda/unary.cu` only, plus a DIAGNOSTIC fault hook so the gate stays a positive oracle.  HC16 stays
**OFF by default** — not because of the defect (which is gone) but by the maintainer's ruling that a
divergent-numerics arm is never a default; see §9.6.  `GGML_CUDA_MMB_HC16=1` is now a coherent opt-in.**

This is a **self-contained handover**: a new session can start from this file.  The defect is real, reproduced, and
already kept out of the shipped default by r425; the work here is the *real* fix that lets the ~6 % prefill win be
re-enabled without corrupting a long prefill.

---

## 0. Read this first — the one-paragraph version

r425 fixed **GitHub issue #431** by disabling **MMB HC16** on gfx1151.  HC16 is an optimisation for the qwen4exp
hyper-connection *gate* GEMM (`K=320, M=10240`): MMB writes a BF16 side copy into a pinned producer slot and the fused
`DSV4_HC_PRE` consumer reads that slot instead of the F32 tensor.  With HC16 on, a **long prefill** returns a run of
ONE character from the first decoded token (the canonical 5.3K-token prose chat reads 64 × `3`; the reporter's ~71K
prompt reads `/`; a ~600-token prompt is coherent).  `GGML_CUDA_MMB=0` **and** `GGML_CUDA_MMB_HC16=0` fix it.  The r425
patch made the two HC16 marking passes read the per-device policy (they had a hardcoded env default of 1) and set the
RDNA3_5 arch row to 0.  The underlying **slot/mark lifetime** is not localised: the first marking block (the gate
producer) does not fire; the activation-slot path does.  This campaign is to find the producer/consumer mismatch, fix
it, and turn `scripts/gate-mmb-hc16.sh` from "default coherent / `=1` corrupt" into "`=1` coherent and equal to `=0`",
then measure the win before asking for the default flip.

## 1. Why this is worth a campaign

- HC16 is a **measured prefill win** on the shape it was built for.  r425 measured +6.1 % prompt eval on a 557-token
  Qwen4-35B-A3B Q8_0 gfx1151 arm (HC16 on 1033.07 / 1033.86 t/s against off 976.03 / 971.47, 2 interleaved pairs).
  The 73K prompt is the user's real workload, so the absolute saving is larger than the 557-token number.
- The feature is **not wrong arithmetic**: the r171/r336 records measured `HC16=1` at **0.000000 / 100.000 %** against
  the F32 path on the pinned prefill-logit point.  The defect is a **stale/unwritten slot** in a graph shape, i.e. a
  lifetime/plumbing bug, not a GEMM correctness bug.
- It is the exact family of `GREEDY-PURITY.md` §69 / `TODO` #115 (r171): *a fusion that preempts a reader must not
  read the buffer a BF16-only mark declared dead; the marking pass must not elide an activation whose consumer a
  fusion may consume.*  This campaign is the next instance of that rule, on a slot rather than a mark.
- The gate already exists and is sensitive: `scripts/gate-mmb-hc16.sh` **PASSes** on r425 by proving the default is
  coherent and `GGML_CUDA_MMB_HC16=1` still corrupts.  No pre-fix binary is needed.

## 2. What is shipped today (the baseline a fix must preserve)

- **Default:** `mmb_arch_cfg.hc16 = 0` for every arch (RDNA4 already had 0; RDNA3_5 is the change).
- **Switch:** `GGML_CUDA_MMB_HC16=1` restores the old arm.  Both HC16 marking passes call `ggml_cuda_mmb_hc16()` (the
  per-device policy, env override first); they used to read `getenv("GGML_CUDA_MMB_HC16")` with a hardcoded default
  of 1, so the arch row alone could not disable the feature.
- **Gate 54:** `scripts/gate-mmb-hc16.sh` — three server arms on the canonical
  `prompts/prose-rdna-boosts.txt` chat (5268 tokens):
  - `default` (HC16 off) must be coherent (no run of 8, non-empty);
  - `GGML_CUDA_MMB_HC16=1` must reproduce the corruption (run >= 32) — the non-vacuity control;
  - a `short` raw `/completion` of the first 1200 bytes with `=1` must be coherent (below `mmb_min_t`).
  It refuses a non-gfx1151 device or a non-qwen4exp file, so it cannot pass vacuously.
- **Records:** issue #431, `TODO` #427, `INVARIANTS.md` r425, `patches/README.md` block `0006`,
  `DIAGNOSTIC.md` §10, `MANIFESTS.md` gate 54, `WORKLOG.md` 261204.008.

## 3. The code map (read these before editing)

All paths are relative to the fork (`~/llama.cpp`, the `rdna-boosts` branch).

| file | what matters |
|---|---|
| `ggml/src/ggml-cuda/ggml-cuda.cu` (~11740-11890) | `ggml_backend_cuda_graph_optimize`: the two HC16 marking passes.  The first handles a **gated `DSV4_HC_PRE`'s gate producer** (`pre->src[1]`, `[K=320,M=10240]`); the second handles **the activation (`src1`) of every MMB dense GEMM**, with `classify_consumers` (a `MUL_MAT_ID` reader does not authorise eliding F32; a `DSV4_HC_PRE` consumer gets `mark_bf16_slot(root, 4)`).  `elide_f32` is false with an eval callback. |
| `ggml/src/ggml-cuda/mmb.cu` | `mmb_hc16()` / `ggml_cuda_mmb_hc16()`; `mmb_arch_cfg` (`hc16` row); `ggml_cuda_mmb_slot_reserve` (slot 1 for the gate, slot 0 generic, slot 4 for the `DSV4_HC_PRE` activation via `ggml_cuda_mmb_bf16_slot`/`reserve_auto`); the dense dispatch's `Dh = ... slot_reserve(ctx, 1, dst, T*M)` when `K==320 && M==10240`; `store_f32 = !(Dh && is_bf16_only(dst))`; `ggml_cuda_mmb_yield_caches` / `begin_graph` / `optimize_begin` / `compute_done` (the mark and slot lifetimes); `ggml_cuda_mmb_cache_lookup` (root/data key). |
| `ggml/src/ggml-cuda/dsv4-hc.cu` | the consumer: `w16 = is_bf16_only(w_root) ? cache_lookup(w_root) : nullptr`; `x16 = is_bf16_only(x_root) ? cache_lookup(x_root) : nullptr`; the `xbf16` / `wbf16` arms.  A lookup that returns null falls back to F32 — so a wrong answer here means the F32 tensor was **elided** and the slot was not the producer's. |
| `ggml/src/ggml-cuda/mmb.cuh` | the exported helpers: `ggml_cuda_mmb_hc16`, `slot_reserve`, `cache_lookup`, `mark_bf16_only`, `mark_bf16_slot`, `reserve_auto`, `yield_caches`. |
| `src/models/qwen4exp.cpp` | `build_hc_mix` / the `DSV4_HC_PRE` graph construction (which tensor is the gate, which is the activation, the view/root chains). |

**Lifetime in one line:** `optimize_begin(opt_key)` clears marks when a new graph starts (or a compute happened);
the marking passes set them; the producer writes the slot during compute; `yield_caches` frees the slot buffers at
the **end of every compute**; the next graph's `begin_graph` also clears the activation cache.  The defect is
somewhere in that crossing — a consumer reading a slot from a graph whose producer did not write it, or a slot that
was freed/reset after the consumer's split was built.

## 4. The measurements of record (r425)

| arm | prompt | result |
|---|---|---|
| **default** (HC16 off) | `prompts/prose-rdna-boosts.txt` chat, 5268 tokens | **226 chars, max run 1 — coherent** |
| `GGML_CUDA_MMB_HC16=1` | same | **77 chars, 64 × `3` — corrupt** (control) |
| `short` raw, `=1` | first 1200 bytes, 408 tokens | **266 chars, max run 1 — coherent** |
| default | 73,458-token raw prompt | coherent |
| `=1` | 73,458-token raw prompt | **64 × `3`** |
| `GGML_CUDA_MMB=0` | 5268 chat / 73,458 raw | coherent (the whole MMB family is off) |
| `GGML_CUDA_MMB_HC16=0` | same | coherent |
| cost | 557-token raw, 2 pairs | on 1033.07 / 1033.86 t/s, off 976.03 / 971.47 — **+6.1 %** for the old arm |

The gate's logs are under `~/.cache/rdna-boosts/gates/mmb-hc16-*`; the r425 run is
`~/.cache/rdna-boosts/gates/mmb-hc16-*` (or `/tmp/gate-mm-hc16-final` on the release box).  The exact failing
`-lv 5` split is `13 / 604 / 4` tokens (system / user / last 4) on the 5268 chat — the same shape the raw templated
prompt takes as `5264 / 4`.

**Bisect facts that save a session's time** (all still corrupt with HC16 on): MTP on/off; `-ub` 512/2048/3072; 1 or 2
slots; `--kv-unified` on/off; f16/q8_0 KV; `LLAMA_FUSED_HC_MIX=0/1`; ctx 8192/262144; `--load-mode none`;
`--lazy-mode off`; `LLAMA_QSA_OFF=1`; forced dense QSA decode; `GGML_CUDA_QSA3=0`; `LLAMA_KQ_MASK_DERIVED=0`;
`GGML_CUDA_GDN_CHUNKED=0`; `GGML_CUDA_FA_KV_NATIVE=0`; `GGML_CUDA_DISABLE_GRAPHS=1`; `GGML_CUDA_MMB_ROUTED=0`;
`GGML_CUDA_MMB_DENSE=0`; `GGML_CUDA_MMB_F32SPLIT=0`; `GGML_CUDA_MMB_TALL=0`; `GGML_CUDA_MMB_CACHE=0`.  A true
no-spec server still corrupts, so the MTP draft context is **not** required.  A long one-shot `/completion` also
corrupts, so this is **not** a chat/continuation-only path.

## 5. The plan (each step has an exit criterion)

### Step 0 — reproduce, and keep the control alive

```sh
cd ~/llama-cpp-rdna-boosts
./scripts/gate-mmb-hc16.sh --keep /tmp/hc16-step0          # PASS on r425: default coherent, =1 corrupt
# the 73K arm (raw, no chat template):
/tmp/run_arm.sh long14_default raw /tmp/long_14.txt --      # needs the helper from the release session, or use
#   llama-server + the same prompt; default must be coherent and =1 must read 3s
```

Exit: the gate PASSes and the `=1` control corrupts on this box.  If the control no longer corrupts, the gate is not
sensitive on the current tree — stop and re-cut the gate before touching code.

### Step 1 — instrument the slot/mark crossing (temporary code; do not ship)

Add a census, behind a temporary env (e.g. `GGML_CUDA_MMB_HC16_TRACE=1`), that prints one line per:
- `mark_bf16_only(t)` / `mark_bf16_copy(t)` / `mark_bf16_slot(t, s)`: tensor name, `data`, `ne`, `root`/view chain;
- `slot_reserve(ctx, slot, t, n)`: graph key, slot, `t->name`/`data`, `n`, the buffer pointer;
- `cache_lookup(t)` hit/miss plus the found entry's `slot`, `n`, `data`, buffer;
- the `DSV4_HC_PRE` consumer's `w16`/`x16` choice (`is_bf16_only`, lookup result, fallback to F32).

Run the **5268 chat** and a **73K raw** with `=1`, and a short coherent arm with `=1` (the control).  Compare the
graph keys (`MMB_OPT` with `GGML_CUDA_MMB_MARK_LOG=2` is already there) and the `clear=` values.  The instrumented
build must be reverted/kept out of `patches/`; this is a temporary diagnostic, not a delivery change.

Exit: one of these is named with evidence:
1. a consumer reads a slot that the producer did not write (slot id, tensor, graph key);
2. a mark from graph A is still present in graph B and elides F32 while B's producer did not write the slot;
3. the `bf16_slot` map (slot 4) is set but the producer's `reserve_auto` picked another slot (or the producer is
   a fusion that never calls it);
4. `yield_caches` frees the slot before a consumer in a later split/backend reads it;
5. the root/view key differs between the producer and the consumer (`cache_lookup` misses, but `is_bf16_only` is
   true, so the consumer reads an unwritten F32).

### Step 2 — localise by graph, not by end-to-end timing

Use the three prefill graphs of the chat (`13`, `604`, `4` tokens) and the 73K chunks; run with and without the MTP
draft; run on one context (no spec) because the defect survives there.  `GGML_CUDA_MMB_MARK_LOG=2` prints
`MMB_OPT ... clear= marks=`; the second backend in the log (`norm-40`) is worth separating from the main one.  The
`GGML_CUDA_MMB_CFG=1` dump names the resolved arch rows (it shows the arch row, not the env override — remember that).

Exit: the failing graph and the exact producer/consumer pair are named, and the short/coherent arm differs in that
line (a census that shows the same thing on both arms is vacuous).

### Step 3 — choose a fix, prefer the narrow one

Candidates in order of preference (cost the first three, do not assume):

1. **Make the consumer's fallback honest**: when `is_bf16_only(t)` is true but `cache_lookup(t)` is null (or the
   entry's `n`/`data` does not describe this graph's tensor), read F32 instead of the slot.  This is a safety net,
   not a win on its own, but it makes a future bug a slowdown rather than an answer.
2. **Fix the producer/consumer slot identity**: make the `DSV4_HC_PRE` activation's producer honour the
   `bf16_slot(root)` (slot 4) in every graph, or make the `classify_consumers` branch keep the F32 output when the
   producer is not one that honours the dedicated slot.  The second form is a known-correct fallback (the r425
   default), the first is the win.
3. **Fix the mark lifetime**: clear/rebuild the marks with the graph key even when `opt_key` is reused, or key the
   marks by the split/backend that will compute them.  The `MMB_OPT` log is the instrument; do not "fix" it by
   clearing marks on every split (that would silently disable the feature).
4. **Do not** simply return `hc16 = 1` and hope.  The gate's `=1` arm must become coherent and equal to `=0` on
   the 5268 chat **and** the 73K raw **and** the short control before any default change.

### Step 4 — verification (the gate must flip to a positive oracle)

When the code fix is in:

- **Update `scripts/gate-mmb-hc16.sh`** so that:
  - `default` (HC16 on after the fix) is coherent;
  - `GGML_CUDA_MMB_HC16=0` is coherent and **byte-identical** to the default on the same prompt (the arm is a
    numeric re-baseline only if the F32/BF16 rounding is visible; the r171/r336 record says it is 0.000000 on the
    pinned point — if it is not, the gate states the numeric delta and the KLD is the oracle, not a hash);
  - the old control (the pre-fix `=1` slot path) is gone — the arm that used to fail now passes, which is the
    **positive** proof.  A gate that still passes by requiring `=1` to corrupt is a gate for the disabled state;
    re-cut it in the same change.
  - keep the 73K / 5268 arms and the short control; keep the refusal for non-RDNA3_5/non-qwen4exp.
- **`gate-prefill-logits.sh`** on a qwen4exp point with `--ab "GGML_CUDA_MMB_HC16=0"` (or `=1` against the new
  default): record the base on the pre-change tree, then compare.  If the arm is bit-identical, the gate must show
  **0.000000 / 100.000 %**; if it is a numeric arm, state the magnitude and the top-p.
- **`gate-hc-fusions.sh`** (the DSV4 HC pre/post are documented numeric arms; the `PRE`/`POST` knobs swap producer
  precision as well as the fusion).
- **`gate-meta-slot.sh`** if the graph/mark change touches a Meta/tensor-split path (it should not on one GPU, but a
  per-split mark/lifetime change can).
- The ordinary ladder: `scripts/validate-set.sh`, the whole-set `all` build, `check-shlib-symbols.sh`, same-seed
  greedy text against the previous build on a non-qwen4exp shape, `check-gpu-faults.sh`.
- Measure the win: `llama-server` prompt eval on the 557-token arm and the 5268/73K shape, 2 interleaved pairs
  against the r425 default.  The expected upper bound is +6.1 % on the 557-token arm; the 73K shape is the one the
  user cares about.

### Step 5 — promote, record, and only then flip the default

If (and only if) Step 4 is green and the win is measured:

- amend **block `0006`** (the `hc16` arch row + the marking passes) with the fix (a block amendment, no new block);
- update `DIAGNOSTIC.md` §10 (default back on, kill switch = 0), `INVARIANTS.md` (the new rNN + the fact), `TODO`
  #427 (close), `patches/README.md` block `0006`, `scripts/README.md` and `MANIFESTS.md` gate 54, `WORKLOG.md`;
- re-cut with `scripts/make-patches.sh`, `scripts/make-release.sh`, `scripts/validate-set.sh`;
- the maintainer's default-on policy applies only after the gate is positive **and** the measurement is recorded;
  the current default (off) is the safe state, not a placeholder to be flipped on a green build alone.

## 6. Guardrails (the traps that already cost time)

- **Do not weaken the gate to the arm that passes.**  The r425 gate passes because `=1` corrupts; after the fix it
  must pass because `=1` is coherent.  A gate that keeps the corrupt control after the fix is testing the wrong
  state.
- **Do not set `hc16 = 1` without the consumer proof.**  The r425 history is exactly this: the arch row alone did
  not control the feature because a pass read its own default.  Every reader must use `ggml_cuda_mmb_hc16()`.
- **Do not read a text hash as the KLD oracle.**  The DSV4 HC pre/post pair is a documented numeric re-baseline
  (`gate-hc-fusions.sh` reports it); a text difference between HC16 on/off is expected if the rounding differs, and
  that is a KLD point, not a corruption.  The corruption is a **run of one character** / an empty answer, not a
  near-tie.
- **The box is gfx1151 only for this arm.**  gfx1201 never runs the HC16 marking passes; gfx1100 has no qwen4exp
  file that fits.  Do not "validate" a fix on gfx1201 and call the RDNA3_5 arm covered.
- `-lv` rules: a hash arm takes no `-lv`; a census arm takes `-lv 4`; `-lv 3` is the trap (`AGENTS.md`).
- `MOE_EXPERT_HEATMAP=load` / `ROCBLAS_USE_HIPBLASLT=0` for any cross-process text comparison (the r306/r284 rules),
  even though this arm's gate uses a repeated-char signature rather than a hash.
- **Do not apply anything from `wip/` to the delivery.**  This campaign's code lands only through a block `0006`
  amendment and the release process.

## 7. Quick start for the new session

```sh
cd ~/llama-cpp-rdna-boosts
git log --oneline -3                                  # r425 release commit + the tip correction
cat wip/hc16-slot-lifetime/README.md                  # this file
./scripts/gate-mmb-hc16.sh --keep /tmp/hc16-step0     # baseline: PASS (default coherent / =1 corrupt)
# build: ~/llama.cpp, branch rdna-boosts at ae9886222 (the r425 canonical tip), build-rocm
# model: /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
# prompt: prompts/prose-rdna-boosts.txt (5268 chat tokens; the 73K arm is 14 copies)
```

The r425 release commit is `c3d56067` (the tip correction) on top of `a81627e6` (the fix); the canonical fork tip is
`ae98862222c49ed57d1e4439ee29ee7d3b45ff7a`, tree `87b7962e5f997cdef4d2fcae4476d905011b7424`.

## 8. Records

- **GitHub issue #431** — the report and the r425 assessment (the workaround `GGML_CUDA_MMB_HC16=0` is in the issue).
- **`TODO.md` #427** — the open forward item; close it only after Step 5.
- **`INVARIANTS.md` r425** — the per-device-policy rule and the defect numbers.
- **`patches/README.md` block `0006`** — the shipped r425 note and the cost.
- **`DIAGNOSTIC.md` §10** — `GGML_CUDA_MMB_HC16` (off on RDNA3_5; `=1` is the old arm).
- **`MANIFESTS.md` gate 54**, **`scripts/README.md`** — the gate and its refusal.
- **`WORKLOG.md` 261204.008** — the release entry; `261204.009` — this campaign opened.

---

# 9 RESULT — the campaign's outcome (2026-12-04, `r426` work session)

## 9.1 What the instrumented build showed (§5 Step 1 was built and run)

A temporary census (`GGML_CUDA_MMB_HC16_TRACE=1`: every mark, every `slot_reserve`/`reserve_auto`, every lookup
miss, every consumer's `w16`/`x16` choice, and a generic "does this node read a BF16-only tensor's F32" sweep over
the dispatch) was run on the canonical 5.3K chat.  **Every consumer HIT its slot; no lookup missed, no marked
tensor was converted from a dead F32, and no node read a marked tensor's F32 through an unknown path.**  So §3's
"consumer reads an unwritten slot" was right, but its stated form — a mark/lifetime mismatch at the *elision* — was
not: the elision was consistent.  The campaign's hypothesis list (Step 1 items 1-5) does not contain the actual
defect, which is why the bisect below, not the trace, localised it.

## 9.2 The bisect that localised it (Step 3, by mark kind and producer op)

Ask the *same* question the trace could not: does the corruption need the F32 elision at all?  A temporary
`GGML_CUDA_MMB_HC16_MARK_OPS=<op>` filter and a `_NOELIDE` / `_NO_ACT` switch answered it on the 5268-token chat:

| arm | text |
|---|---|
| `GGML_CUDA_MMB_HC16=0` | coherent, sha `8e0ebf8cde80` |
| HC16 on, everything marked | **64 x `3`**, sha `32729886f35d` |
| HC16 on, **`_NOELIDE=1`** (BF16 copies written, F32 always kept) | **64 x `3`** — the elision is NOT needed |
| HC16 on, step-3 pass disabled (`_NO_ACT=1`) | coherent, sha `8e0ebf8cde80` |
| `_NOELIDE=1 MARK_OPS=MUL` (xn, `attn_gated`) | coherent |
| `_NOELIDE=1 MARK_OPS=DSV4_HC_PRE` (the mixed stream) | coherent |
| `_NOELIDE=1 MARK_OPS=UNARY` (the silu activation) | **64 x `3`** |

So the defect is in the **copy** path, in the **UNARY producer**.  (The earlier per-arm filter readings that all
corrupted were a bug in the filter: it gated only the `bf16_only` branch, so every arm still marked copies.)

## 9.3 Root cause — a producer that publishes a slot and never fills it

`ggml_cuda_op_unary` reserves the producer slot (`ggml_cuda_mmb_reserve_auto`, which registers `(root, data, n)` in
the slot) and then launches one of two kernels:

* `unary_op_kernel` (contiguous source) — took `dst16`/`store_f32` and wrote the BF16 side copy;
* `unary_op_kernel_strided` (**arbitrary striding**) — took neither, and wrote the F32 output unconditionally.

The strided path therefore published a slot whose buffer was never written, and the consumer GEMM
(`mmb_bf16_activation`, which matches `(root, data, n)`) read that slot instead of converting the F32.  That is
uninitialised memory, and it is answer-changing for the whole layer.

It is not re-base damage to the *marking* code: upstream PR **#29781** (2026-10-08, "support arbitrary striding for
unary ops") split the unary kernels, and the delivery's HC16 producer support — written against the older single
kernel — was only ever wired into the contiguous one.  It became *reachable* when the qwen4exp converter started
emitting the merged `hc_down|hc_inject` tensor (upstream **#31028**): `build_hc_mix` then builds
`lo = ggml_view_2d(lo_inject, n_lo, nt, lo_inject->nb[1], 0)` — a **strided row view** — and `lo = ggml_silu(...)`
is the HC gate GEMM's activation.  On a merged-layout GGUF the silu is strided on **every** prefill, which is why
the r425 arm corrupted for any prompt at or above `mmb_min_t` (512) and not below it.

## 9.4 The fix (working tree, not yet in `patches/`)

`ggml/src/ggml-cuda/unary.cu` only:

* `unary_op_kernel_strided` takes `uint16_t * dst16, bool store_f32` and performs the same
  `if (store_f32) dst[i] = …; if (dst16) dst16[i] = unary_f2bf(v);` as the contiguous kernel — correct because a
  strided *source* still has a **linear** destination, so the copy's element order is the tensor's own;
* `unary_cuda_strided` forwards both, and `ggml_cuda_op_unary`'s strided branch passes them for F16/BF16/F32;
* a DIAGNOSTIC hook `GGML_CUDA_MMB_HC16_SKIP_FILL` (strided path only) passes `dst16 = nullptr` after the slot was
  reserved — the pre-r426 behaviour on purpose — so the gate keeps a non-vacuity control on a fixed build
  (`DIAGNOSTIC.md` §10; the precedent is `MOE_EXPERT_TAKEOVER_FAULT`).

**Neutral when HC16 is off**: with no mark, `dst16 == nullptr` and `store_f32 == true`, so the kernel stores exactly
what it stored before.  Verified: Qwen3.5-4B Q8_0, greedy 32 tokens, pre-fix binary vs fixed binary → identical
text.

**Sibling audit (the same "publish but do not fill" class).**  Every other slot/cache producer was read:
`norm.cu` fused rms_norm+mul (writes `dst16c`, honours `store_f32`), `norm.cu`'s `dsv4_hc_post_rms_f32` (writes,
honours), `unary.cu`'s fused unary+mul (`unary_gated_op_kernel`, writes), `unary.cu`'s fused scale+unary (asserts a
contiguous source, writes), `hyperconn.cu`'s combine+norm (both kernel variants write `xh`), `dsv4-hc.cu`'s pre
(writes), and the `bf16_src1_cache` producers `ggml-cuda.cu:8567` (filled when `src1_bf16_new`), `norm.cu` and
`hyperconn.cu` (same kernels).  No second hole.  **`ggml_cuda_op_unary`'s strided branch was the only one.**

## 9.5 Verification (all on gfx1151, the fixed build)

| check | result |
|---|---|
| `gate-mmb-hc16.sh` re-cut (`wip/hc16-slot-lifetime/gate-mmb-hc16.recut.sh`) | **PASS** — default 226 chars coherent; `=1` 226 chars coherent, sha `8e0ebf8cde80` **identical to default**; fault arm 64 x `3` (non-vacuity); short raw 408 tokens coherent |
| 73,466-token raw prompt | coherent with `=1` (was 64 x `3`); text differs from `=0` — the numeric arm, see §9.6 |
| prefill-logit KLD, pinned qwen4exp point (ctx 512, wikitext, base PPL 6.49) | HC16 vs `=0`: mean KLD **0.019428**, same-top-p **94.382 %**; the same-point `-ub 256` control reads 0.029113 / 93.176 % |
| prefill-logit KLD, ctx 1024 (PPL 6.97) | HC16 vs `=0`: **0.015575 / 95.259 %**; a **genuine** same-kernel control (`-ub 1024` vs `-ub 512`, MMB on in both) reads **0.012270 / 95.886 %** |
| **the oracle**: HC16 vs the F32 stream rounded to BF16 *in-register* with the same RNE helper | **mean KLD 0.000000, same-top-p 100.000 %** |
| neutrality with HC16 off (Qwen3.5-4B, greedy 32, pre-fix vs fixed binary) | identical text |

The oracle is the load-bearing one: the pre op was temporarily made to read the F32 `xn` and round it with
`dsv4_f2bf` (the same RNE helper the producers use, and all four producer helpers — `norm_f2bf`, `unary_f2bf`,
`hc_f2bf32`, `dsv4_f2bf` — are byte-identical to `mmb_f2bf`).  Reading the producer's pre-rounded copy is
**bit-identical** to that.  So the machinery (buffer, index order, rounding, consumer arithmetic) is exact and
HC16's whole numerical effect is **one RNE BF16 rounding of the `xn` stream** — nothing else.

## 9.6 Numerics verdict and the standing decision

* The divergence is **not larger than the rounding implies**: 0.000000 against the in-register-rounding oracle.
* Its *magnitude at a point* is the point's: at ctx 1024 a benign same-kernel ubatch change (1024 vs 512) reads
  0.012270 / 95.886 %, i.e. HC16 is +0.0033 in mean KLD and *better* on top-p; at ctx 512 the `-ub 256` control is
  contaminated (256 < `mmb_min_t` drops MMB entirely) and cannot calibrate anything.
* **Maintainer's ruling (2026-12-04): a feature whose numerics are strongly divergent is never a default**, however
  good the speed-up.  So `mmb_arch_cfg.hc16` **stays 0 on every arch**; the fix ships so that the *opt-in* arm is
  coherent, and consumers who choose it get the documented numeric cost.

Measured cost of the opt-in (gfx1151, Qwen4-35B-A3B Q8_0, prompt eval, interleaved pairs):

| arm | 557 tok | ~2100 tok | 5268 tok | 73,466 tok |
|---|---|---|---|---|
| HC16 `=0` (shipped) | 1002.2 / 998.4 | 1234.4 / 1065.8 | 1315.0 / 1260.0 | 1392.0 / 1392.3 |
| HC16 `=1` (fixed, full) | 1000.3 / 1019.1 | 1243.0 / 1259.9 | 1404.0 / 1388.7 | 1456.6 / 1450.9 |
| delta | +0.9 % (noise) | noisy | **+8.5 %** | **+4.4 %** |

and, at 73K, the split of that +4.4 %: the **bit-identical** variant (BF16 copies kept, `dsv4_hc_pre` reads the F32
`xn`) is 1402.6 / 1404.9 → **+0.8 % over `=0`**, so the pre op's BF16 read is worth **+3.6 %**.  A consumer who
wants coherence-with-`=0` numerics rather than speed has no shipped switch for that split today; if it is ever
wanted, `GGML_CUDA_MMB_HC16_PRE_F32` (the measurement knob this session used) is the shape of it.

## 9.7 RDNA3 / other arches

The hole is in **arch-neutral code** (the shared unary producer), but no non-RDNA3_5 configuration reaches it today:
every marking pass that can mark a **UNARY** tensor is gated on
`GGML_CUDA_MMB_HC16 && GGML_CUDA_CC_IS_RDNA3_5`, and `hc16` is 0 on RDNA4 and on RDNA3_0.  `BLK16`/`RES16`/`DOWN16`
mark MUL/reduction/GEMM outputs, never a unary.  So the same *class* could only appear on another arch if a future
pass marks a unary (or another producer gains a fallback path like the strided one) — the sibling audit in §9.4 is
the list to re-run at that point.  **No gfx1100 is present on this box**, so an RDNA3_0 arm could not be run here;
the fix itself needs no arch validation (with HC16 off it is bit-identical by construction, and verified).

## 9.8 What remains (Step 5, needs the maintainer's go-ahead)

1. amend the block that owns `unary.cu`'s HC16 producer support with §9.4 (a block amendment, **no new block**);
2. install `wip/hc16-slot-lifetime/gate-mmb-hc16.recut.sh` as `scripts/gate-mmb-hc16.sh` **in the same change**
   (the current gate would fail on the fixed tree, because it still requires `=1` to corrupt);
3. `DIAGNOSTIC.md` §10 (`GGML_CUDA_MMB_HC16_SKIP_FILL`), `MANIFESTS.md` gate 54, `scripts/README.md`,
   `patches/README.md` block note, `INVARIANTS.md` (the fact), `TODO.md` #427 (close), `WORKLOG.md`;
4. `scripts/make-patches.sh`, `scripts/make-release.sh`, `scripts/validate-set.sh`.

## 9.9 Three gate/coverage findings from this session (record them at promotion)

1. **`gate-prefill-logits.sh` cannot see the F32 elision.**  It runs `llama-perplexity` with `--kl-divergence`, so
   the scheduler passes an eval callback and `elide_f32` is false (`ggml-cuda.cu`: `params == nullptr ||
   !params->has_eval_callback`): every HC16 mark downgrades to the *copy* form.  The gate therefore measures the
   copy path only.  That is fine for a precision question (the copies are exact, §9.5) but it means a future
   *elision* defect would pass the prefill-logit gate — the coherence/text gates are the only ones that reach it.
   Worth a `TODO` row rather than a gate change: an elision oracle needs a build without an eval callback.
2. **A `--control-ub 256` control is not a same-kernel control for an MMB change.**  `mmb_min_t` is 512, so
   `-ub 256` runs a *different kernel family* (rocBLAS/MMVF): at ctx 512 the "control" reads 0.029113 / 93.176 %,
   which is MMB-off's divergence (0.029115 / 93.422 %), not a reordering.  A genuine control for an MMB arm must
   keep `T >= mmb_min_t` in both arms — `--ctx 1024 --control-ub 512` is the shape that works here.
3. **`GGML_CUDA_MMB_HC16=1` on a non-RDNA3_5 device is inert**, by two independent gates (the marking passes
   require `GGML_CUDA_CC_IS_RDNA3_5`), so the only cross-arch effect of `hc16` there is a wasted slot-1
   allocation in the `K == 320 && M == 10240` branch.  That is why the r431 corruption cannot be an RDNA3_0/RDNA4
   report, and why an RDNA3 report must be a different mechanism.
