# `gdn-arming-boundary` — arming a rollback depth must not move the model's own logits

**Status: ROOT-CAUSED AND FIXED in the fork tree (block `0012`, 11 lines, no new knob). The re-cut that folds it into
`patches/`, the optional-artifact re-cut and the tag remain. `TODO` #423 is closed (`WORKLOG.md` 261203.008); the
outcome is §11 below, and `GREEDY-PURITY.md` §117 is the rule. Two findings this campaign uncovered are open as their
own rows: `TODO` #424 (gfx1151 fails the UNARMED width probe) and #425 (a flaky REQUIRED offline test). Read §11
first if you are here for the result; §1-§10 are the original handover, kept because they are the repro and the
code map.**

**One-paragraph claim.**  In the current delivery (r417 tree and, identically, the r416 tree) a delta-net/hybrid
model's own **row-0 logits change when a rollback depth is armed** — `n_rs_seq = 0 -> 1` — while every depth
`1..7` agrees with every other.  The unarmed configuration is *perfectly* pure (worst diff 0 across widths 1..8).
This is a `GREEDY-PURITY.md` violation of the invariant 1 / §27 / §88 family: *whether rollback is armed is not part
of the model's math*, so it must not move the model's output.  The `scripts/gate-spec-gdn-split.sh` gate catches the
same thing one level up (a speculator set changes the greedy text).  **The delivery has been shipping this
defect for several releases** — r416, the current published build, fails the same instrument with byte-identical
numbers — and it must be fixed in this campaign regardless of which release introduced it.

**Why this campaign exists at all.**  The r417 session ported the delivery's GDN rollback engine to upstream's
**replay** form (`TODO` #401, `WORKLOG.md` 261203.007).  While validating it, `gate-spec-gdn-split.sh` failed its
HARD cross-arm text check.  The port was proved innocent (it is *logits-identical* to r416 — see §2), and the failure
was localised to the arming boundary.  The r417 release was **held** rather than tagged with a red gate.  This
campaign owns the fix, and r417 (or r418) is tagged when it is green.

---

## 1. The rule being violated, and why this is not a tuning trade

`GREEDY-PURITY.md`:

* **Invariant 1** — inside the decode/verify band one arm is chosen from the `n_tokens` band and `n_kv`, never from
  the exact width; a W=1 decode and a W=(`--spec-draft-n-max` + 1) verify of the same state must take the same
  kernels.
* **Invariant 2** — a batch you can roll back into must be written by the kernel whose snapshots you read; *the
  rollback bound is a purity bound, not a tuning knob* (§27).
* **§27** — "A rollback bound is a purity bound"; *Rules:* every batch that can be rolled back into must run the
  kernel that writes the snapshots it will read; derive the bound from the speculator, not from the snapshot depth.
* **§88** (r282, issue #309) — the speculator set must not change the model's own greedy output; the *kernel
  selection* may not depend on a draft width.

The measurements in §2 show more than that: **the bare existence of a rollback depth** (no speculator at all —
`GGML_FORCE_N_RS_SEQ=1`, or the probe's `RS=` knob) moves the logits.  That is the same defect class, one step
further upstream, and it is the *root* of the gate's failure: the gate's arms differ in `n_rs_seq` (0 vs 4) before
they differ in anything a speculator does.

**Not acceptable as an answer:** "the replay engine is a different arithmetic order".  Upstream's own kernel says the
opposite in two places (`gated_delta_net.cu`: *"same arithmetic as the replay loop, so that a replayed state matches
bit for bit"*, and the KDA branch's duplicate of that comment).  Bit-identity between the plain path and the armed
path is the *intent* of the code; the measurement says it does not hold, so it is a defect to find, not a trade to
document.

## 2. The measurement (reproduce these before anything else)

### 2.1 The primary instrument: the delivery's own width probe

`tests/test-logits-width-probe.cpp` pins `llama_context_params.n_rs_seq` through the environment (`RS=0|<n>|from_w`,
default 0), prefills `P` tokens as ONE batch, then decodes a W-token batch for W = 1..8, and requires **row 0 to hash
the same for every W** (every row shared with W=8 must match it bit for bit).

```bash
cd ~/llama.cpp
# fast loop (~5 min per arm on the 4B; P=1024/ub=512 is enough for THIS question,
# P>=4096 is only needed to reach the RDNA4 FA band, which is not what we are testing)
RS=0 HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-logits-width-probe \
    /llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf /llm/models/wikitext-2-raw/wiki.test.raw 4096 512
RS=1 HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-logits-width-probe ...   # same, depth pinned to 1
RS=from_w HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-logits-width-probe ...  # n_rs_seq = W-1 (the MTP relation)
```

Measured 2026-12-03, gfx1201, ROCm 10.2, `Qwen3.5-4B-Q8_0`, `wiki.test.raw`, P=4096 and the 4348 boundary. **The
r417 tree and the r416 tree print the same numbers, digit for digit:**

| arm | row-0 hash, W=1 | row-0 hash, W=2..8 | width purity |
|---|---|---|---|
| `RS=0` (unarmed at every width) | `fcd38af9dad173b6` (flat), `1c972eb7b5591b02` (boundary) | the same hash at every width | **PASS**, worst maxdiff **0** |
| `RS=from_w` (W=1 unarmed; W=2..8 = depth 1..7) | `fcd38af9dad173b6` / `1c972eb7b5591b02` | `ba1b48558e434822` (flat) / `46da65dd73809eb7` (boundary), **all seven identical** | **FAIL**, worst maxdiff **6.40198** (flat) / **3.80741** (boundary) |

Read twice, because both readings matter:

1. **Depth is irrelevant.** W=2 (depth 1) and W=8 (depth 7) hash identically.  So `RS=1` vs `RS=0` is the *minimal*
   repro (a fixed depth of 1, all widths) — use that in the fast loop.
2. **The boundary is `0 vs >= 1`.** The only thing that changes there is *which code path the graph and the kernel
   take*, not any parameter of the model.

The second row's W=1 hash equals the unarmed hash (`fcd38af9dad173b6`) — a useful self-check: `from_w` gives W=1 a
depth of 0, so it *is* the unarmed case.

### 2.2 The gate (the user-visible claim)

```bash
cd ~/llama-cpp-rdna-boosts && ./scripts/gate-spec-gdn-split.sh
```

Measured on the r417 tree, 27B `Qwen3.8-27B-Q8_0`, `-sm tensor -ts 1,2,2`, `NGEN=600`:

```
text         : plain=02c3e328c0ca mtp=c424371538fc ngram-narrow=080a9e2bd815 ngram-default=1897791fa27f
prefill tail : plain=16 mtp=16 ngram-narrow=16 ngram-default=16
rollback bnd : plain=n_rs_seq=0 mtp=n_rs_seq=4 ngram-narrow=n_rs_seq=4 ngram-default=n_rs_seq=4
PASS: one GDN prefill tail for every speculator set (16)
FAIL: a speculator set changed the model's own greedy text
```

So the issue-#309 mechanism check (one prefill tail) **still holds**; what fails is byte-identity of the text.

### 2.3 The cheapest text-level repro (no speculator)

```bash
GGML_FORCE_N_RS_SEQ=4 HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-cli \
  -m /llm/models/Qwen3.8/27B/Q8_0/Qwen3.8-27B-Q8_0.gguf -ngl 99 -c 8192 \
  -f ~/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt -n 100 --seed 42 --temp 0 \
  --no-display-prompt --single-turn
# -> sha ce62f0663a2c   (unarmed: aede554ff266;  same two hashes on r416 and on r417)
# -ub 2048 instead of the default: armed 6fd9b6265974, unarmed aede554ff266 -- still differs
```

`GGML_FORCE_N_RS_SEQ` is a TEMP diagnostic in `src/llama-context.cpp`; it pins `cparams.n_rs_seq` and nothing else.
Its existence is why the defect could be found without a speculator.

## 3. What is already ruled out (do not re-derive these)

| claim | evidence |
|---|---|
| **Ruled out: this is a r417 regression.** | The **r416 tree** (`git -C ~/llama.cpp tag r416-before-401`, the published snapshot engine) prints the same two text hashes and the *same* probe numbers (same row-0 hashes, same 6.40198 / 3.80741). The port is logits-identical to r416 in *both* configurations. |
| **Ruled out: the replay engine vs the snapshot engine.** | Both trees fail identically with *different* code in the armed path (snapshot planes vs pending columns). So the cause is something the two armed paths share, or a class of cause (see §4/H1). |
| **Ruled out: the rollback depth / a K-snapshot effect.** | Depth 1 and depth 7 are bit-identical (probe, W=2 vs W=8). |
| **Ruled out: the prefill ubatch split.** | `split_equal(..., n_rs_seq + 1)` moves a boundary when a depth is armed, but `-ub 2048` (one ubatch, no boundary to move) still differs. |
| **Ruled out: the fused-cpy / GDN-cache fusion only.** | `GGML_CUDA_DISABLE_GDN_CPY=1` on the r417 tree still fails the text arm (63.0 vs 64.2 t/s, same text split). Not conclusive for the *purity* question — re-run the probe with it (§6) before resting on this. |
| **Ruled out: `n_rs_batch`.** | The bound is deleted at r417; the defect is present at r416 where it exists and at r417 where it does not. |

## 4. The code map — exactly what differs between "armed" and "unarmed"

Line numbers are the r417 tree (`~/llama.cpp`, branch `rdna-boosts` @ `ee5a781d7`); the r416 counterparts are in the
same files at tag `r416-before-401`.

**A. The GDN op's launch instantiation (the prime suspect).**
`ggml/src/ggml-cuda/gated_delta_net.cu`

* kernel template: `gated_delta_net_cuda<S_v, KDA, keep_rs_t, replay = false, cols_per_warp>` (line 28).
  Its `if constexpr` blocks: the replay pending loop (104), the fused input store (174), the per-token snapshot write
  (261), and the "keep" early return + final state write (276).
* launcher: `launch_gated_delta_net<KDA, keep_rs_t, replay>` (288) — grid/block selection and the `cols_per_warp`
  shrink rule (298-306), then a switch on S_v (317-345) that *names a different template instantiation per arm*.
* dispatch (787-800):
  * r417: `GDN_LAUNCH(false,false,false)` unarmed, `GDN_LAUNCH(false,false,true)` replay-armed,
    `GDN_LAUNCH(false,true,false)` the K>1 upstream form (tests only).
  * r416: the same six lines, with `keep_rs = K > 1` (477-478) — so *armed was `keep_rs_t = true`*.
* **The two arms are separate compilations of the same source.** That is a plausible way to get a last-bit
  difference: different register pressure selects different instruction sequences, so `a*b + c` may contract to an
  FMA in one instantiation and not in the other (or a different `expf`/reduction unroll). This is the *cheapest*
  hypothesis to test and, if true, the fix is "one instantiation for both arms" (see S3).

**B. The conv step.**
`src/models/delta-net-base.cpp`

* `build_conv_state(...)` (54): armed → `build_conv_state_replay(...)` (66); unarmed → `build_rs` view + `transpose`
  + `ggml_concat(dim 0)` + `build_conv_state_store(...)` (81).
* `build_conv_state_replay(...)` (140): `ggml_get_rows(hist, win_cols)` → `conv_input = concat(cont(transpose(win)),
  transpose(x), 0)` → the pending/committed tail store.
* `build_recurrent_attn_replay(...)` (226) vs `build_recurrent_attn(...)` (321).
* `src/llama-graph.cpp`: `build_conv_state_store(...)` (4450) — at r417 the depth-0 single-copy form only; at r416 it
  also carried the per-slot `Kw` window writes with `SET_ROWS` and the per-graph `s_slot_rev` constant.
* The delivery's conv fusions (`ggml/src/ggml-cuda/gdn-conv.cu`, `gdn-conv-store.cu`) match the **unarmed**
  `[window | x]` graph; the armed graph's `[window | pending]` row does **not** match, so the armed arm runs
  `ssm_conv` + `concat` + a transpose instead of `gdn_conv_direct_kernel` (measured r417: ~232 ms/run vs ~106 ms/run
  on pp2048).  Different kernels for the same arithmetic is exactly the shape of this defect class.

**C. The state read path.**
* `src/llama-memory-recurrent.cpp`: `get_rs_snapshots()` = `n_rs_seq != 0 && !rs_replay`; `get_rs_in_place()`;
  `s_copy()` (the plane-indexed row in the snapshot form); `prepare()`/`find_slot()` (`rs_pend`, `rs_rep`).
* `build_rs` (`src/llama-graph.cpp` ~4415): `from_cache = !gathered` picks `s_copy_rows` (in place, no gather) vs the
  gathered copy.  The *values* must be identical; a gather/copy is exact.

## 5. Hypotheses, ranked, each with its discriminating experiment

**H1 — the GDN kernel instantiation (top).** The armed and unarmed arms compile to different instruction sequences.
*Experiment (S3):* add a temporary diagnostic env (name it in `DIAGNOSTIC.md` while it lives, delete it with the fix)
that forces **one instantiation** for both arms, e.g. always `replay=true` with `rep.n_rep = 0` and `st[] = nullptr`
for the unarmed case (`n_rep = 0` makes the pending loop a no-op; `st[0] == nullptr` skips the input store), or at
r416 always `keep_rs_t=true` with `K = 1` (a K=1 armed op writes slot 0 only — semantically the plain path).
*Signature:* the probe goes `PASS, worst 0` in every arm and the gate's four texts collapse to one.
*If true:* the fix is the single instantiation — not a knob. Delete the env afterwards (`AGENTS.md`: no tombstones).

**H2 — the conv step (second).** The armed arm runs a different conv kernel (or a different concat/transpose chain)
and the two do not agree bit for bit.
*Experiment (S1):* `rocprofv3 --kernel-trace -f csv` over the probe with `RS=0` and `RS=1`, aggregate by kernel name,
and diff.  The kernel that only one arm runs names the suspect.  Then `GGML_CUDA_DISABLE_CONV_FUSION=1`
(`gdn-conv.cu`'s switch, which also stands the store kernel down) on both arms: if the two arms become equal, the
arithmetic difference is inside the fusion family.
*If true:* either extend the matcher to the armed row layout (`gdn-conv.cu`'s `gdn_conv_check` requires
`st->ne[0] == 3`, `x->ne[2] == 1`, and the tail view of the concat as the next node — the armed graph's shape is
close but its store node is not a view of the concat), or make the armed conv input reach the *same* kernel the
unarmed one reaches.

**H3 — a real value difference in the conv row / state, not rounding.**  The store writes a different column offset
and the next step reads a different history.
*Experiment (S2):* after an identical prefill, dump the sequence state in both arms and `cmp` the bytes:
`llama_state_seq_get_data(ctx, buf, size, 0)` (see `src/llama-context.cpp`), or extend the probe with `DUMP=1`.  Also
dump the conv row (`llama_memory_recurrent::get_r_l(il)` is internal — a debug hook in the probe is simplest).
*Signature:* the state bytes differ *before* any decode row is computed, and the difference is large (not 1 ULP).
*If true:* it is a plain bug in the armed store/window selection (`build_conv_state_replay`'s `n_dst`/`rep_cols`, or
`build_conv_state_store`'s slot form at r416) — fix it and the purity follows.

**H4 — graph-shape side effects (low).** Extra nodes (the pending store, the gather) change the scheduler's buffer
assignment and hence an aliasing/padding decision.  *Experiment:* `GGML_CUDA_DISABLE_GRAPHS=1` and `GGML_SCHED_DEBUG`
on both arms; a difference that survives graph-disabled is not this.

## 6. The instrument box (how to read each one)

| instrument | command | what it can and cannot see |
|---|---|---|
| width probe (primary) | `RS=<0\|1\|from_w> test-logits-width-probe MODEL TEXT 4096 512` | row-0 logit equality across W **and** across depths; the only tool that sees this at the logits level. `RS=from_w` is the MTP relation (n_rs_seq = W-1). |
| the gate (user-visible) | `./scripts/gate-spec-gdn-split.sh` | four speculator sets on a hybrid target: one prefill tail (mechanism) **and** byte-identical text (purity). Slow (~10 min, 27B, 3 GPUs). |
| text A/B without a speculator | `GGML_FORCE_N_RS_SEQ=<n>` + `llama-cli` `--seed 42 --temp 0` | the cheapest text-level repro; hash with `scripts/extract-generated.py` (no `-lv` in the hash arm). |
| kernel census | `rocprofv3 --kernel-trace -f csv -o DIR -- <cmd>` | names the kernel whose arithmetic differs (S1). Aggregate by `Kernel_Name`, compare counts *and* durations. |
| op oracle | `test-backend-ops -o GATED_DELTA_NET -b ROCm0` | 114/114 is the current baseline (5 chunked-replay cases bounded by the bf16 kernel's documented 1e-4, `INVARIANTS.md` r417 item 3). |
| rollback oracle | `test-recurrent-state-depth -m /llm/models/Qwen3.5/4B/...` | Phase B/C must pass; **Phase A's 64 failures at `n_rs_seq >= 8` are pre-existing** — a fix must leave that set byte-identical, not "improve" it silently. |
| prefill KLD | `./scripts/gate-prefill-logits.sh` | a uniform prefill shift; must read ~0. |
| purity switch family | `GGML_CUDA_GDN_CHUNKED`, `GGML_CUDA_GDN_CHUNKED_BF16`, `GGML_CUDA_DISABLE_CONV_FUSION`, `GGML_CUDA_FUSE_GDN_CONV_STORE`, `GGML_CUDA_DISABLE_GDN_CPY`, `GGML_CUDA_FUSE_GDN_STATE_GATHER` | bisect the armed path. **Run the probe with each, and write down which one changes the answer** — a switch that "fixes" it names the mechanism; a switch that does not must be recorded too. |

House rules that cost runs if forgotten: pin `HIP_VISIBLE_DEVICES`; never run two benchmarks at once; a hash arm takes
**no** `-lv`, a census arm takes `-lv 4`; `-lv 3` is a trap; a fresh-process comparison needs
`ROCBLAS_USE_HIPBLASLT=0`.

## 7. The plan (staged, cheapest first — do not skip S0)

* **S0 (10 min).** Reproduce: probe `RS=0` vs `RS=1` on the 4B at P=1024/ub=512. Record the two row-0 hashes and
  the worst maxdiff in this file. Confirm at P=4096 + the 4348 boundary.
* **S1 (20 min).** Kernel-trace both arms (probe, P=1024, `RS=0` vs `RS=1`) and diff the kernel lists. Write the
  diff here. **This is the step most likely to end the investigation.**
* **S2 (30 min).** State-byte diff after an identical prefill (§5/H3). This separates "the store writes the wrong
  values" (a bug in the armed graph) from "the same values through different kernels" (H1/H2).
* **S3 (30 min).** The instantiation A/B (§5/H1). If it passes, that is the fix.
* **S4 (open-ended).** If the answer is H2: make both arms reach the same conv kernel. Read `gdn-conv.cu`'s
  `gdn_conv_check` first — it is a 250-line layout matcher with hard shape requirements, and the armed graph's row
  is *not* the shape it matches. **Any change there owes `GGML_CUDA_DISABLE_CONV_FUSION=1` as the purity control** and
  `test-logits-width-probe` in both arms.
* **S5 (verification).** §8. Then re-cut and tag (§9).

If S1/S2/S3 leave the mechanism unnamed, the fallback is a **tensor-level binary search**: instrument the probe to
dump each layer's `conv_output`/`attn_output`/state row for the two arms and `cmp` layer 0 first. The first layer
that differs tells you whether it is the conv (before the GDN op) or the op.

## 8. Definition of done

1. `RS=0`, `RS=1` and `RS=from_w` all read `width_purity=PASS` with worst maxdiff **0**, and row 0 hashes the same
   for every width *and* every depth. (That is stronger than the failure needs; it is what "pure" means.)
2. `scripts/gate-spec-gdn-split.sh` **PASS** — one prefill tail **and** byte-identical text in all four arms, on the
   Unsloth Q8_0 and (as the gate's own `MODEL_ALT` arm) the Bartowski Q8_0.
3. The r416-vs-r417 equality is re-stated: the fix changes the delivery's own text *once* (expected — the pure arm
   moves), so re-record every text reference it touches (`MANIFESTS.md` gate rows, `benchmarks/`, the WORKLOG) and say
   which arm's text is now the reference.  Do not silently absorb it.
4. `test-backend-ops -o GATED_DELTA_NET` 114/114; `test-recurrent-state-depth` Phase B/C pass and Phase A's 64
   failures are byte-identical to the pre-fix set; prefill-logit KLD `~0.000000 / 100 %`.
5. The full release ladder (`MANIFESTS.md` → Release gates): whole-set build at the tip, `validate-set.sh`,
   `check-shlib-symbols.sh`, `check-gpu-faults.sh`, `check-offline-tests.sh`, `gate-prefill-logits.sh`, and the
   "you changed" rows the fix touches.
6. Records: `GREEDY-PURITY.md` (a new `§`, next free number — the rule is "arming a rollback depth must not move the
   model's own logits; the plain and armed arms must be bit-identical"), `INVARIANTS.md` (`rNNN`), `WORKLOG.md`
   (dated entry), `patches/README.md` (the block note for `0012`/`0016`), `DIAGNOSTIC.md` **only if** a new switch is
   added — and that switch must be deleted with the fix if the fix makes the impure path unreachable.

## 9. The release state (what is waiting, and how to resume)

**The delivery repo `~/llama-cpp-rdna-boosts` (working tree clean):**

* `a4d80780` — **the r417 port** (`TODO` #401): the GDN rollback is upstream's replay, the snapshot form +
  `n_rs_batch` + `LLAMA_RS_REPLAY` deleted; patches re-cut; `release.json` = `v18-81a22ceb7-r417`, tip
  `f0c40af8`, tree `2f4c28f4`; optional artifacts re-verified on the new default tree (`0100` alone `58979c9ac`,
  `0101` alone `c44a47806`, both `6e023d6ee`); `validate-set.sh` **green**.
* `a5d35656`, `2c8588cc` — the WORKLOG hold + the localisation (§2).
* **NOT tagged. NOT pushed. No container build started.** The next release revision is `r417` if the port ships as
  it stands, `r418` if this campaign's fix lands after an r417 tag — decide at the tag.

**The fork checkout `~/llama.cpp`:** branch `rdna-boosts` @ `ee5a781d7` (the re-cut chain, = what
`apply-all.sh` produces on a fresh `81a22ceb7` checkout); `build-rocm` built from it; **local, disposable tag
`r416-before-401`** = the pre-port tree (never pushed — delete it when it stops being useful).  A pristine r416 build
is a `git checkout r416-before-401 && cmake --build build-rocm --target llama-cli test-logits-width-probe -j 16`
away (~2-3 min with ccache) — **do that before claiming any behaviour is new.**

**To resume after the fix:** re-run §8, then
`./scripts/make-patches.sh ~/llama.cpp 81a22ceb7 <new-chain-tip>`, `./scripts/make-release.sh --tip <apply-all tip>
--tree <applied tree>`, `./scripts/validate-set.sh`, then the release steps in `AGENTS.md` (tag, push,
`scripts/fork-refresh.sh --build --gates --push`, `scripts/build-containers.sh --verify-only`).

## 10. Do not

* **Do not relax the gate, and do not re-base its claim.**  An earlier session (this one) floated that option before
  the logits evidence existed; it is wrong.  The rule holds, the delivery violates it, fix the delivery.
* **Do not make the pure arm the impure one.**  The fix is "both arms bit-identical", never "pin `n_rs_seq = 0` when
  no speculator is used" — the gate compares configurations on purpose, and a user who enables a speculator is
  entitled to the same model output.
* **Do not add a knob that leaves the impure path reachable by default.**  A diagnostic switch during the
  investigation is fine (`DIAGNOSTIC.md`, its own `§`); delete it with the fix unless it is a real kill switch.
* **Do not delete the probe's `RS` arm** (it is the only instrument that sees this), and do not "simplify"
  `gate-spec-gdn-split.sh`'s four-arm text check.
* **Do not blame replay, `n_rs_batch`, the depth or the prefill split** — §3 has the evidence against each.
* **Do not ship with the gate red**, and do not tag while `test-logits-width-probe RS=from_w` fails: that is the
  same defect one level down, and a green gate on top of a red probe would be luck, not a fix.
* **Do not "fix" the 64 pre-existing `test-recurrent-state-depth` Phase-A failures as part of this** — a different
  defect (`n_rs_seq >= 8`, present on r416 in both engines); it must stay byte-identical so the two are not
  conflated, and it is worth its own row.

---

## 11. Outcome (2026-12-03) — root cause, the fix, and the verification matrix

**Root cause.**  `build_conv_state_replay` (`src/models/delta-net-base.cpp`) reads the conv history through
`build_rs`'s **from-cache form, which returns a live view of the cache row** — its own declaration states the
contract: *"the returned states can be a view of the cache, so callers must ... expand every reader of the returned
tensor before the store into `s`"* — and then stores the new window into that same row **in the same pass**.  This
function returns before the caller builds the conv node, so it cannot honour that order; the store is expanded first
and the conv reads the post-store row.

Two details turn that into the exact signature §2 measured:

* **`keep` hides it.**  A `keep=true` ubatch stores `[old_window | x]`, so columns `0..n_conv-1` still hold the OLD
  window and the aliased read gives the right window.  A committed ubatch (`keep=false`, `n_seq_tokens >= n_conv`)
  takes the `n_from_w == 0` fast path, whose source is a **bare view of `x`** — that removes the only dependency which
  ordered the store after the window gather — and stores the last three tokens of `x` into the window columns.  The
  conv then convolves its own output window.
* **A 1- or 2-token prefill** takes the concat branch, whose source depends on the window gather, so it is ordered
  correctly and is pure.  That is why the defect reads as a **`0 vs >= 1` boundary with no depth dependence**, and why
  `RS=1` at P=8 also showed a third, width-dependent answer for `W > depth+1` (same cause: the committed prefill).

**How it was named** (in order, each step cheap): the kernel census showed the arms differ only in the conv chain and
the GDN instantiation; `GGML_CUDA_DISABLE_CONV_FUSION=1` moved **no hash in either arm**, so the conv fusion (and the
generic `ssm_conv_*` chain) is bit-identical and the GDN instantiation was exonerated by the `keep=true` arms being
bit-perfect; `SSMDUMP` on the conv input showed the armed window as `[-0.07720416 -0.7061971 -0.0440487 | 0.09537488
…]` = `x[5],x[6],x[7]` against the unarmed `[0 0 0 | 0.09537488 …]`.  (`GGML_CUDA_GDN_CHUNKED=0`,
`GGML_CUDA_DISABLE_GDN_CPY=1`, `GGML_CUDA_FUSE_GDN_STATE_GATHER=0` and `GGML_CUDA_FUSE_GDN_BETA_SIGMOID=0` all moved no
number — see §3/H2/H4 and the §6 table; they were ruled out in that order.)

**The fix** (block `0012`, `src/models/delta-net-base.cpp`): read the history as a **copy** — `gathered = true` for the
built history, `ggml_cont` for a caller-supplied view.  This is the same remedy `build_recurrent_attn_replay`'s
k/v/g/beta gathers already used, and it needs no switch.  The unarmed path needs nothing: its store's source is
`conv_input`, so the store depends on the window's materialisation, and the fused conv does the read and the write in
one kernel.

**Verification**

| instrument | result |
|---|---|
| `test-logits-width-probe RS=0/RS=1/RS=from_w` | **PASS, worst maxdiff 0** at P=1/8/32/1024 and at the 256-cell boundary (before: 6.65 flat / 10.48 boundary at P=1024) |
| `gate-spec-gdn-split.sh` (Unsloth **and** Bartowski Q8_0) | **PASS** — one tail (16), `plain == mtp == ngram-narrow == ngram-default`; `02c3e328c0ca` / `90476b7aec22`, **plain unchanged** |
| `gate-spec-purity.sh` | PASS — both KV types, four axes, 3-device `-sm tensor`, width probe PASS at both |
| adaptive MTP, `n_max 7` (the `GREEDY-PURITY` ceiling), 4 axes, `-n 3000` | byte-identical on every axis: `5ae5f7fc9846` / `d6be36a440d0` / `7c7bdb51a486` / `a87c4318b649`; 37.1→69.1 / 36.7→101.5 / 36.9→114.4 / 37.1→138.2 t/s; acceptance pos-1 0.823/0.902/0.971/0.986 |
| qwen35moe 35B-A3B Q8_0 (MoE hybrid) | PASS both arms |
| `test-backend-ops -o GATED_DELTA_NET` | 112/112 (gfx1201 and gfx1100) |
| `test-recurrent-state-depth` | Phase B/C pass; Phase A's pre-existing band **unchanged** (gfx1201 64, gfx1100 80 — same `n_rs_seq >= 8` boundary) |
| `gate-prefill-logits.sh` | mean KLD **0.000000**, same-top-p **100.000 %** |
| `validate-set.sh` / `check-gen-docs.sh` / `check-shlib-symbols.sh` / GPU faults | green / ok / OK (16 libs) / clean in today's window |
| whole-set build | gfx1201, gfx1151, gfx1100 all `all`-profile clean |
| gfx1100 A/B (fingon, r418 candidate in a scratch worktree) | `RS=from_w` **FAIL without the fix**, **PASS worst 0 with it**; `plain == draft-mtp n_max 7` (`acbdff298230`), 85.5→147.1 t/s, acceptance 0.550 |
| gfx1151 (halo) | arming boundary **pure** (`RS=0` and `RS=from_w` read the same row-0 hashes); the FAIL there is the pre-existing **unarmed** defect (`TODO` #424); decode healthy, 42.5→75.9 t/s, acceptance 0.511 |

**Two things this campaign did not fix, and one it corrected in the record.**

* `TODO` #424 — **gfx1151 fails the unarmed probe** (`RS=0`: `W=1..6` vs `W=7..8`, worst 1.011, byte-identical on the
  r415 tree).  So `n_max <= 7` byte-identity does not hold on gfx1151 today, and a speculator text diff there is this
  defect, not an arming boundary.  Its own campaign is owed.
* `TODO` #425 — `test-llama-context` **flaked once** inside gate 49's parallel model walk and then passed 9/9
  standalone; gate 49's only expected failure stays `test-quant-type-selection` (`TODO` #414).  A/B'd: unrelated to
  this fix (it reproduces with the fix reverted, i.e. it is not a fix effect at all).
* The DoD (§8) expected the fix to move the delivery's own text once.  It did **not**: every `plain` arm is
  byte-identical to its pre-fix value, so no text reference needed re-recording — the armed arms moved onto the
  unarmed reference, which is the direction the rule wants.

**The fix as a patch** (applied and verified on gfx1201, gfx1100 and gfx1151, and on the offline CPU test tree): `archive/work/gdn-arming-boundary/gdn-conv-history-read-isolation.patch` — 11 lines against `src/models/delta-net-base.cpp` on the r417 tree.

**Re-cut (done 2026-12-03, `WORKLOG.md` 261203.009).**  The fix was folded into block `0012` (`git commit --fixup` +
`rebase --autosquash`), the patches regenerated, and the canonical chain reads tip `16ab8bc9f` / tree `1d8d3901f`.
Both optional artifacts were re-cut (`0100` `6ad388d29`, `0101` `d55854055`, both `a7104a4ef`), `validate-set.sh` is
green, `gate-optional-build.sh` PASS and `gate-mixed-kv.sh` 5/5 on that build.  The Flash-Next host-expert shape was
confirmed pure with its external MTP head (`plain == draft-mtp n_max 7`, `31f47b48364f`, 58.6 -> 77.7 t/s) — the one
arm §8's DoD did not name.  **Only the release itself remains:** tag `v18-81a22ceb7-r417`, push this repo,
`scripts/fork-refresh.sh --build --gates --push`, then `scripts/build-containers.sh --verify-only` once the worker has
published from the tag.  This campaign is promoted; the gfx1151 finding it uncovered is `wip/gfx1151-width-purity/`.