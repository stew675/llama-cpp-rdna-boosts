# MMB HC16 — the BF16 producer slot's lifetime on qwen4exp/gfx1151

**Status: OPEN — opened 2026-12-04, after r425.  Nothing here is implemented.  HC16 is OFF by default on RDNA3_5
(`GGML_CUDA_MMB_HC16=1` opts into the old arm) and must stay off until this campaign turns the gate into a positive
oracle.**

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
